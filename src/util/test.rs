//! Shared test infrastructure: global stores, builders and guards.
//!
//! One temp root per process, removed at exit on unix; the [`OnceCell`] stores init at most once.
//!
//! Also here: [`TicketBuilder`] and [`TicketFixture`], [`create_test_workspace`],
//! [`ProbeFile`], [`drain_http_request`], and [`rs_files_under`] with [`rel_source_path`] for the
//! source-scanning tripwires.

#![cfg(test)]

use crate::db;
use crate::pipeline::board::{
    BoardStore, Ticket, TicketComment, TicketLabel, TicketParams, TicketPhase,
};
use crate::util::UnwrapPoison;
use crate::workspace::test_ws_named;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

/// Shared test root: created once per process, removed at exit on unix.
static TEST_ROOT: OnceLock<PathBuf> = OnceLock::new();

/// Creator pid of [`TEST_ROOT`]: `atexit` handlers run in a `fork()` child too, which must never
/// remove its parent's root.
#[cfg(unix)]
static TEST_ROOT_CREATOR_PID: OnceLock<libc::pid_t> = OnceLock::new();

/// Serializes env-var tests: `set_var` is `unsafe` in edition 2024, so every test touching the
/// environment takes this lock.
pub fn env_lock() -> &'static std::sync::Mutex<()> {
    static ENV_LOCK: OnceLock<std::sync::Mutex<()>> = OnceLock::new();
    ENV_LOCK.get_or_init(|| std::sync::Mutex::new(()))
}

pub(crate) struct ProbeFile(pub PathBuf);

impl Drop for ProbeFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// One tracing event captured by [`EventCapture`].
#[derive(Debug, Clone)]
pub(crate) struct CapturedEvent {
    pub level: tracing::Level,
    pub message: String,
    pub fields: String,
}

/// A thread-local tracing subscriber capturing events emitted while its guard is held.
#[derive(Clone, Default)]
pub(crate) struct EventCapture {
    events: Arc<std::sync::Mutex<Vec<CapturedEvent>>>,
}

impl EventCapture {
    /// Install this capture as the current thread's default subscriber until the guard drops.
    #[must_use]
    pub(crate) fn install(&self) -> tracing::subscriber::DefaultGuard {
        use tracing_subscriber::layer::SubscriberExt as _;
        tracing::subscriber::set_default(tracing_subscriber::registry().with(self.clone()))
    }

    /// The events captured so far.
    #[must_use]
    pub(crate) fn events(&self) -> Vec<CapturedEvent> {
        self.events.lock().unwrap_poison().clone()
    }
}

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for EventCapture {
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        let mut visitor = CapturedFieldVisitor::default();
        event.record(&mut visitor);
        self.events.lock().unwrap_poison().push(CapturedEvent {
            level: *event.metadata().level(),
            message: visitor.message,
            fields: visitor.fields.join(" "),
        });
    }
}

#[derive(Default)]
struct CapturedFieldVisitor {
    message: String,
    fields: Vec<String>,
}

impl CapturedFieldVisitor {
    fn push(&mut self, field: &tracing::field::Field, value: String) {
        if field.name() == "message" {
            self.message = value;
        } else {
            self.fields.push(format!("{}={value}", field.name()));
        }
    }
}

impl tracing::field::Visit for CapturedFieldVisitor {
    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        self.push(field, value.to_string());
    }

    fn record_i64(&mut self, field: &tracing::field::Field, value: i64) {
        self.push(field, value.to_string());
    }

    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        self.push(field, format!("{value:?}"));
    }
}

/// Owns one test's scratch areas, reclaiming the artifacts a tool registers under the calling agent
/// — otherwise they land in the shared diagnostics bucket, which the pipeline may drain mid-test.
pub(crate) struct SpillOwner(String);

impl SpillOwner {
    pub(crate) fn new(prefix: &str) -> Self {
        Self(format!("{prefix}-{:016x}", rand::random::<u64>()))
    }

    pub(crate) async fn scope<T>(&self, future: impl std::future::Future<Output = T>) -> T {
        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some(self.0.clone()), future)
            .await
    }
}

impl Drop for SpillOwner {
    fn drop(&mut self) {
        crate::tools::shell::cleanup_agent_spills(&self.0);
    }
}

fn fixture_dir(files: &[(&str, &[u8])]) -> tempfile::TempDir {
    let dir = tempfile::TempDir::new().expect("tempdir");
    for (name, bytes) in files {
        let full = dir.path().join(name);
        if let Some(parent) = full.parent() {
            std::fs::create_dir_all(parent).expect("create fixture dir");
        }
        std::fs::write(full, bytes).expect("write fixture");
    }
    dir
}

/// A temp workspace holding `files` — hold the `TempDir` to keep it alive.
pub(crate) fn temp_workspace(files: &[(&str, &[u8])]) -> (tempfile::TempDir, crate::Workspace) {
    let dir = fixture_dir(files);
    let ws = crate::workspace::test_ws(dir.path());
    (dir, ws)
}

pub(crate) fn temp_workspace_path(files: &[(&str, &[u8])]) -> (tempfile::TempDir, PathBuf) {
    let dir = fixture_dir(files);
    let path = dir.path().to_path_buf();
    (dir, path)
}

pub(crate) fn docx_with_images(body: &[u8], count: usize) -> Vec<u8> {
    let png = noisy_png(16, 16);
    let names: Vec<String> = (1..=count)
        .map(|page| format!("word/media/page_{page}.png"))
        .collect();
    let mut entries: Vec<(&str, &[u8])> = vec![("word/document.xml", body)];
    entries.extend(names.iter().map(|name| (name.as_str(), png.as_slice())));
    crate::document::test_fixtures::zip_fixture(&entries)
}

// Test-global exclusion is via [`serial_test`] keys: `provider` guards the fake-provider and
// retry-policy globals, `drain` the shutdown drain flag. A reader needs the key as much as a
// mutator — routing skips the live route while draining, so its wait would never resolve.

/// The process-global store lock: a test writing the shared `OnceCell` stores holds it for its
/// whole body. Async-aware, so a guard may be held across `.await`.
pub(crate) static STORE_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Per-probe count of upcoming injected store failures, armed by [`fail_next_store_ops`].
static STORE_FAILURES: OnceLock<std::sync::Mutex<std::collections::HashMap<&'static str, usize>>> =
    OnceLock::new();

/// Make the next `count` calls of the store probe named `probe` fail.
pub(crate) fn fail_next_store_ops(probe: &'static str, count: usize) {
    let mut failures = STORE_FAILURES
        .get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
        .lock()
        .unwrap_poison();
    *failures.entry(probe).or_insert(0) += count;
}

/// Whether a call of `probe` should fail now, consuming one armed failure.
pub(crate) fn take_store_failure(probe: &'static str) -> bool {
    let Some(failures) = STORE_FAILURES.get() else {
        return false;
    };
    let mut failures = failures.lock().unwrap_poison();
    let Some(count) = failures.get_mut(probe) else {
        return false;
    };
    if *count == 0 {
        return false;
    }
    *count -= 1;
    true
}

#[must_use]
pub(crate) struct RetryPolicyGuard {
    previous: Option<crate::retry::RetryPolicy>,
}

impl Drop for RetryPolicyGuard {
    fn drop(&mut self) {
        crate::retry::restore_test_retry_policy(self.previous.take());
    }
}

/// Install a test retry-policy override until the guard drops; caller needs `serial(provider)`.
pub(crate) fn install_test_retry_policy(policy: crate::retry::RetryPolicy) -> RetryPolicyGuard {
    let previous = crate::retry::swap_test_retry_policy(policy);
    RetryPolicyGuard { previous }
}

/// Ends the drain it began on drop, panic included, and puts the exit trigger back.
///
/// Hand-bracketing `drain_begin`/`drain_clear` leaves the process draining when an assertion
/// between them panics, and every later test waiting for a routed envelope waits for ever.
#[must_use]
pub(crate) struct DrainGuard {
    trigger: Option<&'static str>,
}

impl DrainGuard {
    pub(crate) fn begin() -> Self {
        let guard = Self::clear_on_drop();
        crate::shutdown::drain_begin();
        guard
    }

    /// Clears the drain now and again on drop without beginning one, restoring the exit trigger on
    /// drop — for a test whose code under test begins the drain itself.
    pub(crate) fn clear_on_drop() -> Self {
        let trigger = crate::shutdown::exit_trigger();
        crate::shutdown::drain_clear();
        Self { trigger }
    }
}

impl Drop for DrainGuard {
    fn drop(&mut self) {
        crate::shutdown::drain_clear();
        crate::shutdown::restore_exit_trigger(self.trigger);
    }
}

/// Scripted [`crate::Provider`] double: each [`chat_scoped`](crate::Provider::chat_scoped) call
/// pops the next outcome, `Ok` or an error carrying an explicit [`FailureClass`] — no HTTP needed.
pub(crate) struct FakeProvider {
    script: std::sync::Mutex<
        std::collections::VecDeque<Result<crate::ChatResponse, crate::providers::ScopedCallError>>,
    >,
    pub request_fingerprints: std::sync::Mutex<Vec<String>>,
    /// Per-message `Debug` joined with NUL (which cannot appear in `Debug` output), so a plain
    /// `starts_with` check holds for appended-only growth.
    pub request_messages: std::sync::Mutex<Vec<String>>,
    /// One scripted call waits for its gate: the 1-based request number and the gate.
    gate: std::sync::Mutex<Option<(usize, std::sync::Arc<tokio::sync::Notify>)>>,
    /// Every call refused with this class, whatever the script holds — see [`Self::refusing`].
    refusal: std::sync::Mutex<Option<(crate::retry::FailureClass, String)>>,
}

impl FakeProvider {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            script: std::sync::Mutex::new(std::collections::VecDeque::new()),
            request_fingerprints: std::sync::Mutex::new(Vec::new()),
            request_messages: std::sync::Mutex::new(Vec::new()),
            gate: std::sync::Mutex::new(None),
            refusal: std::sync::Mutex::new(None),
        }
    }

    #[must_use]
    pub(crate) fn response(self, response: crate::ChatResponse) -> Self {
        self.script.lock().unwrap().push_back(Ok(response));
        self
    }

    /// Hold the given 1-based scripted call until `gate` is notified.
    #[must_use]
    pub(crate) fn hold_call(self, call: usize, gate: std::sync::Arc<tokio::sync::Notify>) -> Self {
        *self.gate.lock().unwrap() = Some((call, gate));
        self
    }

    #[must_use]
    pub(crate) fn ok(self, text: &str) -> Self {
        self.ok_with_finish(text, None)
    }

    #[must_use]
    pub(crate) fn ok_with_finish(self, text: &str, finish_reason: Option<&str>) -> Self {
        self.script
            .lock()
            .unwrap()
            .push_back(Ok(crate::ChatResponse {
                text: Some(text.to_string()),
                finish_reason: finish_reason.map(str::to_string),
                ..crate::ChatResponse::default()
            }));
        self
    }

    /// Reasoning-only response (empty content, no tool calls); `reasoning` fills both fields, the
    /// DeepSeek wire shape.
    #[must_use]
    pub(crate) fn ok_reasoning_only(self, reasoning: &str, finish_reason: Option<&str>) -> Self {
        self.script
            .lock()
            .unwrap()
            .push_back(Ok(crate::ChatResponse {
                text: None,
                reasoning: Some(crate::Reasoning {
                    reasoning: Some(reasoning.to_string()),
                    reasoning_content: Some(reasoning.to_string()),
                    reasoning_details: None,
                }),
                finish_reason: finish_reason.map(str::to_string),
                ..crate::ChatResponse::default()
            }));
        self
    }

    #[must_use]
    pub(crate) fn ok_with_usage(self, text: &str, input_tokens: u64, output_tokens: u64) -> Self {
        self.script
            .lock()
            .unwrap()
            .push_back(Ok(crate::ChatResponse {
                text: Some(text.to_string()),
                usage: Some(crate::ProviderUsage {
                    input_tokens: Some(input_tokens),
                    output_tokens: Some(output_tokens),
                    ..crate::ProviderUsage::default()
                }),
                ..crate::ChatResponse::default()
            }));
        self
    }

    #[must_use]
    pub(crate) fn err(self, class: crate::retry::FailureClass, msg: &str) -> Self {
        let inner = anyhow::anyhow!("{msg}");
        let record = crate::retry::RetryFailureRecord::new_simple(class, &inner, None);
        self.script
            .lock()
            .unwrap()
            .push_back(Err(crate::providers::ScopedCallError::new(
                inner, record, class,
            )));
        self
    }
}

#[async_trait::async_trait]
impl crate::Provider for FakeProvider {
    // `ScopedCallError` is deliberately large; the scripted-Result shape is the point of this
    // double.
    async fn chat_scoped(
        &self,
        request: crate::ChatRequest,
    ) -> Result<crate::ChatResponse, crate::providers::ScopedCallError> {
        self.request_fingerprints
            .lock()
            .unwrap()
            .push(format!("{request:?}"));
        self.request_messages.lock().unwrap().push(
            request
                .messages
                .iter()
                .map(|m| format!("{m:?}"))
                .collect::<Vec<_>>()
                .join("\u{0}"),
        );
        let hold = self.gate.lock().unwrap().clone();
        if let Some((call, gate)) = hold
            && call == self.request_fingerprints.lock().unwrap().len()
        {
            gate.notified().await;
        }
        if let Some((class, msg)) = self.refusal.lock().unwrap().clone() {
            let inner = anyhow::anyhow!("{msg}");
            let record = crate::retry::RetryFailureRecord::new_simple(class, &inner, None);
            return Err(crate::providers::ScopedCallError::new(inner, record, class));
        }
        self.script.lock().unwrap().pop_front().unwrap_or_else(|| {
            Ok(crate::ChatResponse {
                text: Some("unscripted default".to_string()),
                ..crate::ChatResponse::default()
            })
        })
    }

    async fn warmup(&self) -> anyhow::Result<()> {
        Ok(())
    }
}

/// Restores the previous global provider on drop, panic included, unless it was replaced meanwhile
/// ([`restore_provider_for_test_if`]) — so it never clobbers a newer fake.
#[must_use]
pub(crate) struct FakeProviderGuard {
    previous: Option<Arc<dyn crate::Provider>>,
    installed: Arc<dyn crate::Provider>,
}

impl Drop for FakeProviderGuard {
    fn drop(&mut self) {
        crate::providers::restore_provider_for_test_if(&self.installed, self.previous.take());
    }
}

/// Install a [`FakeProvider`] as the global provider; caller needs `serial(provider)` + the guard.
pub(crate) fn install_fake_provider(provider: Arc<dyn crate::Provider>) -> FakeProviderGuard {
    let previous = crate::providers::swap_provider_for_test(provider.clone());
    FakeProviderGuard {
        previous,
        installed: provider,
    }
}

/// Restores the provider a production path ([`crate::providers::recreate_all`]) replaced, panic
/// included, so a real provider never outlives the test that made it. Caller needs
/// `serial(provider)`.
#[must_use]
pub(crate) struct ProviderSnapshot(Option<Arc<dyn crate::Provider>>);

impl ProviderSnapshot {
    pub(crate) fn take() -> Self {
        Self(crate::providers::snapshot_provider_for_test())
    }
}

impl Drop for ProviderSnapshot {
    fn drop(&mut self) {
        crate::providers::restore_provider_for_test(self.0.take());
    }
}

/// Recording [`crate::channels::Channel`] double. `name` must be distinct per call site — the
/// registry keys channels by name and silently drops duplicates.
pub(crate) struct SpyChannel {
    name: &'static str,
    sent: Arc<std::sync::Mutex<Vec<crate::channels::SendMessage>>>,
}

impl SpyChannel {
    #[must_use]
    pub(crate) fn new(
        name: &'static str,
    ) -> (
        Self,
        Arc<std::sync::Mutex<Vec<crate::channels::SendMessage>>>,
    ) {
        let sent = Arc::new(std::sync::Mutex::new(Vec::new()));
        (
            Self {
                name,
                sent: Arc::clone(&sent),
            },
            sent,
        )
    }
}

#[async_trait::async_trait]
impl crate::channels::Channel for SpyChannel {
    async fn send(
        &self,
        message: &crate::channels::SendMessage,
    ) -> Result<crate::channels::SendOutcome, crate::channels::SendFailure> {
        self.sent.lock().unwrap_poison().push(message.clone());
        Ok(crate::channels::SendOutcome::default())
    }

    async fn listen(
        &self,
        _tx: tokio::sync::mpsc::Sender<crate::channels::ChannelMessage>,
    ) -> anyhow::Result<()> {
        Ok(())
    }

    fn name(&self) -> &'static str {
        self.name
    }

    /// Resolves the reply target it was handed: a double answering `None` would never be sent to.
    fn resolve_recipient(&self, _user_name: &str, reply_target: &str) -> Option<String> {
        Some(reply_target.to_string())
    }
}

/// Redirect the telemetry queue's writes to a caller-owned logs store until the guard drops.
///
/// The boot `LOG_STORE` is a `OnceCell` set by `init_tracing`, which tests never run, so recording
/// is otherwise a silent no-op. The redirect is PROCESS-GLOBAL: callers hold the `log_surface`
/// serial key (plus any other global their test touches) and filter by a test-unique identifier,
/// awaiting [`crate::telemetry::drain_for_test`] before reading the rows.
pub(crate) fn install_test_log_store(store: crate::logs::LogStore) -> TestLogStoreGuard {
    let previous = crate::telemetry::swap_test_log_store(Some(store));
    TestLogStoreGuard { previous }
}

#[must_use]
pub(crate) struct TestLogStoreGuard {
    previous: Option<crate::logs::LogStore>,
}

impl Drop for TestLogStoreGuard {
    fn drop(&mut self) {
        crate::telemetry::swap_test_log_store(self.previous.take());
    }
}

/// Set `key` to `value`, or remove it when `value` is `None`, restoring it on drop, panic included;
/// holds [`env_lock()`] for its lifetime.
pub struct EnvVarGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
    key: String,
    original: Option<std::ffi::OsString>,
}

impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        // SAFETY: We hold the env_lock, so no other test thread writes the environment.
        unsafe {
            match &self.original {
                Some(val) => std::env::set_var(&self.key, val),
                None => std::env::remove_var(&self.key),
            }
        }
    }
}

/// Set `key` to `value` (or remove it when `None`) until the guard drops, panic included.
#[must_use]
pub fn set_env_var(key: &str, value: Option<&str>) -> EnvVarGuard {
    let guard = env_lock().lock().unwrap_poison();
    let original = std::env::var_os(key);
    // SAFETY: Protected by the env_lock acquired above.
    unsafe {
        match value {
            Some(val) => std::env::set_var(key, val),
            None => std::env::remove_var(key),
        }
    }
    EnvVarGuard {
        _lock: guard,
        key: key.to_owned(),
        original,
    }
}

/// Restores the global config on drop, so a panic mid-test cannot leave later tests running on it.
pub struct ConfigFixture(crate::config::ConfigData);

impl ConfigFixture {
    #[must_use]
    pub fn snapshot() -> Self {
        Self(crate::config::CONFIG.snapshot())
    }
}

impl Drop for ConfigFixture {
    fn drop(&mut self) {
        crate::config::CONFIG.swap(std::mem::replace(
            &mut self.0,
            crate::config::ConfigData::STRUCT_FIELDS_DEFAULT,
        ));
    }
}

/// Run `body` with the `config_kv` `keys` restored afterwards, on panic too, so a failed assertion
/// cannot leak an account key or a model slot into the store every test shares. The restore sits
/// outside `body`: a cleanup at its end never runs when an assertion panics.
pub async fn with_config_rows<T>(keys: &[&'static str], body: impl Future<Output = T>) -> T {
    let store = crate::config_db::store();
    let mut saved = Vec::with_capacity(keys.len());
    for key in keys {
        saved.push((*key, store.get_kv(key).await.unwrap()));
    }
    let outcome = futures_util::FutureExt::catch_unwind(std::panic::AssertUnwindSafe(body)).await;
    for (key, value) in saved {
        match value {
            Some(value) => store.set_kv(key, &value).await.unwrap(),
            None => store.delete_kv(key).await.unwrap(),
        }
    }
    match outcome {
        Ok(value) => value,
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

/// Clear every `config_model_routing` field for `model` (deleting an all-null row).
async fn clear_model_routing(model: &str) {
    let store = crate::config_db::store();
    store.save_media_routing(model, None).await.unwrap();
    store
        .save_slot_routing(crate::config::ModelSlot::Manager, model, None)
        .await
        .unwrap();
    store
        .save_slot_routing(crate::config::ModelSlot::Worker, model, None)
        .await
        .unwrap();
}

/// Run `body` with the `config_model_routing` rows for `models` restored afterwards, on panic too,
/// so a failed assertion cannot leak a routing row into the store every test shares.
pub async fn with_model_routing_rows<T>(models: &[&str], body: impl Future<Output = T>) -> T {
    let store = crate::config_db::store();
    let saved: Vec<_> = store
        .get_all_model_routings()
        .await
        .unwrap()
        .into_iter()
        .filter(|row| models.contains(&row.model.as_str()))
        .collect();
    for model in models {
        clear_model_routing(model).await;
    }
    let outcome = futures_util::FutureExt::catch_unwind(std::panic::AssertUnwindSafe(body)).await;
    for model in models {
        clear_model_routing(model).await;
    }
    for row in saved {
        if let Some(order) = row.provider_order {
            store
                .save_media_routing(&row.model, Some(&order))
                .await
                .unwrap();
        }
        if let Some(order) = row.manager_provider_order {
            store
                .save_slot_routing(crate::config::ModelSlot::Manager, &row.model, Some(&order))
                .await
                .unwrap();
        }
        if let Some(order) = row.worker_provider_order {
            store
                .save_slot_routing(crate::config::ModelSlot::Worker, &row.model, Some(&order))
                .await
                .unwrap();
        }
    }
    match outcome {
        Ok(value) => value,
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

/// Make a file executable (0o755). Unix only: the `sh` stubs the tests drive need the mode.
#[cfg(unix)]
pub fn make_executable(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, PermissionsExt::from_mode(0o755)).unwrap();
}

/// Wait, briefly, for a pid to stop existing.
#[cfg(unix)]
pub async fn wait_for_death(pid: i32) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    let Ok(pid) = u32::try_from(pid) else {
        return;
    };
    while std::time::Instant::now() < deadline {
        if !crate::util::process_alive(pid) {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    panic!("pid {pid} is still alive");
}

/// A 1×1 PNG as a data-URI: survives the media gate's base64 and bounded raster decode.
pub(crate) fn tiny_png_data_uri() -> String {
    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD;
    let png = solid_png(1, 1);
    format!("data:image/png;base64,{}", STANDARD.encode(&png))
}

/// The one process-level test temp root: every test-owned global temp path (the CONFIG storage
/// root: stores, user workspaces, models) resolves under it.
pub(crate) fn test_root() -> &'static PathBuf {
    TEST_ROOT.get_or_init(|| {
        let tmp = tempfile::TempDir::new().expect("failed to create test temp dir");
        let path = tmp.path().to_path_buf();
        // Deliberately leaked: a TempDir guard would race with the exit-time removal below.
        std::mem::forget(tmp);
        #[cfg(unix)]
        register_test_root_cleanup();
        path
    })
}

/// Register exit-time removal of the shared test root (unix).
///
/// Runs on normal exit — pass, failure and harness-caught panics alike; killed processes skip
/// atexit handlers. Panic-free, and guarded by the creator PID so a `fork()` child never removes
/// its parent's root.
#[cfg(unix)]
fn register_test_root_cleanup() {
    TEST_ROOT_CREATOR_PID.get_or_init(|| unsafe { libc::getpid() });
    // Registration failure only leaks the directory to the OS temp sweep.
    unsafe {
        libc::atexit(cleanup_test_root);
    }
}

#[cfg(unix)]
extern "C" fn cleanup_test_root() {
    // SAFETY: getpid is safe to call from an atexit handler.
    let current_pid = unsafe { libc::getpid() };
    if TEST_ROOT_CREATOR_PID.get().copied() != Some(current_pid) {
        return;
    }
    if let Some(path) = TEST_ROOT.get() {
        // Panic-free: remove_dir_all returns a Result, and anything left is the OS temp sweep's.
        let _ = std::fs::remove_dir_all(path);
    }
}

/// Open a temporary store: `(store, TempDir)`, and the `TempDir` MUST be held for the store's
/// lifetime.
///
/// A macro, not a generic function: the lifetime tie between a closure argument and the future of
/// `async fn open(path: &Path) -> Result<T>` needs boxing under `FnOnce` / `AsyncFnOnce`. Panics if
/// the directory cannot be created or the store fails to open.
#[macro_export]
macro_rules! open_test_store {
    ($store:ty, $store_name:expr) => {{
        // A standalone store still answers through the process globals — `set_paused`'s resume
        // replays the process's own session store — so the test brings them up.
        $crate::util::test::init_test_stores().await;
        let tmp = ::tempfile::TempDir::new().expect("temp dir for test store");
        let store = <$store>::open(tmp.path()).await.unwrap_or_else(|e| {
            ::std::panic!(
                "failed to open test {store_name} store: {e:?}",
                store_name = $store_name
            )
        });
        (store, tmp)
    }};
}

/// Create a test ticket with just a title and phase; use [`TicketBuilder`] directly for `.desc()`.
/// Panics if the ticket cannot be created, naming the title and phase.
pub(crate) async fn make_ticket(
    store: &BoardStore,
    ws: &crate::Workspace,
    title: &str,
    phase: TicketPhase,
) -> String {
    TicketBuilder::new(store, ws)
        .title(title)
        .phase(phase)
        .create()
        .await
        .unwrap_or_else(|e| panic!("make_ticket({title}, {phase}) failed: {e}"))
}

pub async fn expect_ticket(store: &BoardStore, id: &str) -> Ticket {
    store
        .get_ticket(id)
        .await
        .expect("BoardStore::get_ticket query failed")
        .expect("expected ticket to exist")
}

pub async fn expect_ticket_phase(store: &BoardStore, id: &str) -> TicketPhase {
    store
        .get_ticket_phase(id)
        .await
        .expect("BoardStore::get_ticket_phase query failed")
        .expect("expected ticket phase to exist")
}

/// Builder for test tickets: `desc="desc"`, `phase=Backlog`, `prerequisites=[]`, `reporter="test"`,
/// with the title required via `.title()`.
pub(crate) struct TicketBuilder<'a> {
    store: &'a BoardStore,
    ws: crate::Workspace,
    title: String,
    desc: String,
    phase: TicketPhase,
    reporter: String,
}

impl<'a> TicketBuilder<'a> {
    pub(crate) fn new(store: &'a BoardStore, ws: &crate::Workspace) -> Self {
        Self {
            store,
            ws: ws.clone(),
            title: String::new(),
            desc: "desc".into(),
            phase: TicketPhase::Backlog,
            reporter: "test".into(),
        }
    }

    pub(crate) fn title(mut self, title: impl Into<String>) -> Self {
        self.title = title.into();
        self
    }

    pub(crate) fn desc(mut self, desc: impl Into<String>) -> Self {
        self.desc = desc.into();
        self
    }

    pub(crate) fn phase(mut self, phase: TicketPhase) -> Self {
        self.phase = phase;
        self
    }

    pub(crate) async fn create(self) -> anyhow::Result<String> {
        let (store, params) = self.into_parts();
        store.create_ticket(&params).await
    }

    fn into_parts(self) -> (&'a BoardStore, TicketParams) {
        (
            self.store,
            TicketParams {
                title: self.title,
                description: self.desc,
                workspace_name: self.ws.name,
                phase: self.phase,
                prerequisites: Vec::new(),
                reporter: self.reporter,
                priority: 1,
                label: TicketLabel::Feat,
            },
        )
    }
}

/// In-memory [`Ticket`] fixture, distinct from the DB-insert [`TicketBuilder`].
pub(crate) struct TicketFixture(Ticket);

impl TicketFixture {
    pub(crate) fn new(id: &str, phase: TicketPhase) -> Self {
        Self(Ticket {
            id: id.into(),
            title: "Test ticket".into(),
            description: String::new(),
            phase,
            last_transition_actor: String::new(),
            workspace_name: "test_ws".into(),
            created_at: "2026-01-01T00:00:00Z".into(),
            updated_at: "2026-01-01T00:00:00Z".into(),
            comments: Vec::new(),
            prerequisites: Vec::new(),
            supersedes: None,
            superseded_by: None,
            commit_hash: None,
            lines_added: None,
            lines_removed: None,
            reporter: "test".into(),
            is_archived: false,
            priority: 0,
            label: TicketLabel::Feat,
            reviewed_head: None,
            reviewed_tree: None,
            done_at: None,
            bounce_count: 0,
        })
    }

    pub(crate) fn title(mut self, title: &str) -> Self {
        self.0.title = title.into();
        self
    }

    pub(crate) fn workspace(mut self, workspace: &str) -> Self {
        self.0.workspace_name = workspace.into();
        self
    }

    pub(crate) fn bounce_count(mut self, count: i64) -> Self {
        self.0.bounce_count = count;
        self
    }

    pub(crate) fn last_transition_actor(mut self, actor: &str) -> Self {
        self.0.last_transition_actor = actor.into();
        self
    }

    pub(crate) fn comments(mut self, comments: Vec<TicketComment>) -> Self {
        self.0.comments = comments;
        self
    }

    pub(crate) fn build(self) -> Ticket {
        self.0
    }
}

/// Initialize all global test stores over the shared temp root, via [`db::init_all_stores`], plus
/// the search engine registry (the workspace store needs it) and the CONFIG storage root.
/// Idempotent.
pub async fn init_test_stores() {
    static INIT: tokio::sync::OnceCell<()> = tokio::sync::OnceCell::const_new();
    INIT.get_or_init(|| async {
        let _ = crate::config::CONFIG.try_set_storage_root(test_root().clone());

        // workspace_index is sync — must be initialized before workspace
        crate::workspace_index::init_global();

        crate::pipeline::chronicle::init_global();

        crate::db::init_all_stores()
            .await
            .expect("failed to initialize test stores (see chained error for per-store details)");

        // The CDC subscriber too: a ticket's timeline is materialized from change events in tests.
        crate::pipeline::chronicle::start_subscriber();
    })
    .await;
}

/// Acquire [`STORE_LOCK`] and initialise the test stores, holding the lock for the guard's lifetime.
pub async fn lock_and_init_test_stores() -> tokio::sync::MutexGuard<'static, ()> {
    let guard = STORE_LOCK.lock().await;
    init_test_stores().await;
    guard
}

/// Insert a test workspace into the test DB and return it; `(path, name)` matches
/// [`test_ws_named`](crate::workspace::test_ws_named). Requires [`init_test_stores`]: the workspace
/// store's [`OnceCell`](tokio::sync::OnceCell) panics if accessed before initialization.
pub async fn create_test_workspace(path: &str, name: &str) -> crate::Workspace {
    let now = crate::db::now();
    crate::workspace::store()
        .conn
        .execute(
            "INSERT INTO workspaces (name, path, created_at, updated_at, paused, profile_confirmed) \
             VALUES (?1, ?2, ?3, ?4, ?5, 1)",
            db::params![name, path, now.clone(), now, 0],
        )
        .await
        .expect("insert test workspace");
    // A test workspace stands in for one the migration already confirmed: its pipeline runs.
    let mut ws = test_ws_named(path, name);
    ws.profile_confirmed = true;
    ws
}

/// Leave a test workspace's profile unconfirmed, as one added after the profile shipped is.
pub async fn unconfirm_test_workspace(name: &str) {
    crate::workspace::store()
        .conn
        .execute(
            "UPDATE workspaces SET profile_confirmed = 0 WHERE name = ?1",
            db::params![name],
        )
        .await
        .expect("unconfirm test workspace");
}

/// A running agent registered by [`RunningAgent::register`] and deregistered when the guard drops,
/// so a panicking test never leaves its run in the shared registry for the next one to see.
pub struct RunningAgent(String, u64);

impl RunningAgent {
    pub fn register(
        agent_id: &str,
        role: crate::Role,
        ws: &crate::Workspace,
        work: crate::work_unit::WorkUnit,
    ) -> Self {
        let (generation, _transcript) = crate::agent::registry::AGENT_REGISTRY.register(
            agent_id.to_string(),
            role.to_string(),
            None,
            crate::users::ADMIN_USER_NAME.to_string(),
            ws,
            Arc::new(crate::stop::Stop::default()),
            work,
            Arc::new(tokio::sync::Notify::new()),
        );
        Self(agent_id.to_string(), generation)
    }
}

impl Drop for RunningAgent {
    fn drop(&mut self) {
        crate::agent::registry::AGENT_REGISTRY.deregister(&self.0, self.1);
    }
}

pub(crate) fn init_git_repo(dir: &Path) {
    let status = std::process::Command::new("git")
        .args(["init", "-q"])
        .current_dir(dir)
        .status()
        .expect("git init");
    assert!(status.success());
}

/// The commit identity every fixture repository commits with, as `-c` flags: a repository that
/// stores none ([`init_temp_repo_unstored`]) still commits with these, at no extra `git` process.
pub(crate) const GIT_IDENTITY: [&str; 4] =
    ["-c", "user.name=Test", "-c", "user.email=test@test.com"];

/// A temp dir initialized as a git repository with a committed `test.txt` and one commit, the
/// commit identity stored — for a caller that commits without flags ([`crate::git::commands`]'s
/// `run_git_commit`). The [`TempDir`](tempfile::TempDir) MUST be kept alive for the [`PathBuf`] to
/// stay valid.
pub(crate) fn init_temp_repo() -> (tempfile::TempDir, std::path::PathBuf) {
    let (dir, repo_path) = init_repo_staged();
    for (key, value) in [("user.name", "Test"), ("user.email", "test@test.com")] {
        let status = std::process::Command::new("git")
            .args(["config", key, value])
            .current_dir(&repo_path)
            .status()
            .expect("git config");
        assert!(status.success());
    }
    commit_initial(&repo_path, &[]);
    (dir, repo_path)
}

/// [`init_temp_repo`] with no identity stored: each commit passes [`GIT_IDENTITY`], two `git`
/// processes cheaper — git processes are the whole cost of a fixture here.
pub(crate) fn init_temp_repo_unstored() -> (tempfile::TempDir, std::path::PathBuf) {
    let (dir, repo_path) = init_repo_staged();
    commit_initial(&repo_path, &GIT_IDENTITY);
    (dir, repo_path)
}

fn init_repo_staged() -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::tempdir().expect("create temp dir");
    let repo_path = dir.path().to_path_buf();
    init_git_repo(&repo_path);
    std::fs::write(repo_path.join("test.txt"), b"line1\nline2\nline3\n").expect("write test file");
    let status = std::process::Command::new("git")
        .args(["add", "-A"])
        .current_dir(&repo_path)
        .status()
        .expect("git add");
    assert!(status.success());
    (dir, repo_path)
}

fn commit_initial(repo_path: &Path, identity: &[&str]) {
    let status = std::process::Command::new("git")
        .args(identity)
        .args(["commit", "-q", "-m", "Initial commit"])
        .current_dir(repo_path)
        .status()
        .expect("git commit");
    assert!(status.success());
}

/// Every `.rs` file under `dir`, recursively, in walk order — what the source-scanning tripwires
/// walk (`db`'s store-handle guard, `tools::shell::tree`'s window guarantee).
pub(crate) fn rs_files_under(dir: &Path) -> Vec<PathBuf> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).expect("read source directory") {
            let path = entry.expect("read directory entry").path();
            if path.is_dir() {
                walk(&path, out);
            } else if path.extension().is_some_and(|e| e == "rs") {
                out.push(path);
            }
        }
    }

    let mut files = Vec::new();
    walk(dir, &mut files);
    files
}

/// Where `file` sits relative to `manifest_dir`, spelled with `/` separators, so the tripwires'
/// comparison does not depend on the host's.
pub(crate) fn rel_source_path(manifest_dir: &Path, file: &Path) -> String {
    file.strip_prefix(manifest_dir)
        .expect("source files live under the manifest dir")
        .components()
        .map(|c| c.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

/// Every `contains` needle present and every `not_contains` needle absent, naming the case whose
/// row broke.
pub(crate) fn assert_contains_not_contains(
    name: &str,
    result: &str,
    contains: &[&str],
    not_contains: &[&str],
) {
    for needle in contains {
        assert!(
            result.contains(needle),
            "[{name}] expected contains {needle:?}\n  got: {result:?}",
        );
    }
    for needle in not_contains {
        assert!(
            !result.contains(needle),
            "[{name}] expected NOT contains {needle:?}\n  got: {result:?}",
        );
    }
}

/// Split a command line the way a POSIX shell does: `'…'` and `"…"` group literally, and a
/// backslash outside quotes escapes the next character.
pub(crate) fn shell_words(line: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    let mut in_word = false;
    let mut characters = line.chars();
    while let Some(character) = characters.next() {
        match quote {
            Some(open) if character == open => quote = None,
            Some(_) => current.push(character),
            None if character == '\'' || character == '"' => {
                quote = Some(character);
                in_word = true;
            }
            None if character == '\\' => {
                if let Some(escaped) = characters.next() {
                    current.push(escaped);
                }
                in_word = true;
            }
            None if character.is_whitespace() => {
                if in_word {
                    words.push(std::mem::take(&mut current));
                    in_word = false;
                }
            }
            None => {
                current.push(character);
                in_word = true;
            }
        }
    }
    if in_word {
        words.push(current);
    }
    words
}

/// Deterministic per-pixel noise that defeats image compression, for reliably large files.
fn noisy_image(width: u32, height: u32) -> image::RgbImage {
    use image::{ImageBuffer, Rgb};
    ImageBuffer::from_fn(width, height, |x, y| {
        let mut v = x.wrapping_mul(0x9E37_79B9) ^ y.wrapping_mul(0x85EB_CA6B);
        v ^= v >> 13;
        v ^= v << 17;
        v ^= v >> 5;
        Rgb([
            (v & 0xFF) as u8,
            ((v >> 8) & 0xFF) as u8,
            ((v >> 16) & 0xFF) as u8,
        ])
    })
}

fn png_of(img: image::RgbImage) -> Vec<u8> {
    let mut out = Vec::new();
    image::DynamicImage::ImageRgb8(img)
        .write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
        .unwrap();
    out
}

pub fn noisy_png(width: u32, height: u32) -> Vec<u8> {
    png_of(noisy_image(width, height))
}

/// A single-colour PNG: many pixels, few bytes, for tests about dimensions rather than file size.
pub fn solid_png(width: u32, height: u32) -> Vec<u8> {
    png_of(image::RgbImage::from_pixel(
        width,
        height,
        image::Rgb([40, 90, 160]),
    ))
}

/// A gzipped tar holding `entries` in order, each a regular 0644 file.
pub(crate) fn write_tar_gz<S: AsRef<str>, C: AsRef<[u8]>>(path: &Path, entries: &[(S, C)]) {
    let encoder = flate2::write::GzEncoder::new(
        std::fs::File::create(path).expect("create archive"),
        flate2::Compression::default(),
    );
    let mut builder = tar::Builder::new(encoder);
    for (name, contents) in entries {
        let mut header = tar::Header::new_gnu();
        header.set_size(contents.as_ref().len() as u64);
        header.set_mode(0o644);
        header.set_entry_type(tar::EntryType::Regular);
        builder
            .append_data(&mut header, name.as_ref(), contents.as_ref())
            .expect("append entry");
    }
    builder
        .into_inner()
        .expect("finish archive")
        .finish()
        .expect("finish gzip");
}

/// A deflated zip holding `entries` in order.
pub(crate) fn zip_bytes<S: AsRef<str>, C: AsRef<[u8]>>(entries: &[(S, C)]) -> Vec<u8> {
    use std::io::Write as _;
    let mut writer = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    let options = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);
    for (name, contents) in entries {
        writer
            .start_file(name.as_ref(), options)
            .expect("start entry");
        writer.write_all(contents.as_ref()).expect("write entry");
    }
    writer.finish().expect("finish zip").into_inner()
}

/// [`std::fs::canonicalize`] with the Windows verbatim prefix stripped, as the resolvers hand it
/// on.
pub fn canonical_without_verbatim_prefix(path: &Path) -> PathBuf {
    crate::util::strip_verbatim_prefix(&std::fs::canonicalize(path).expect("canonicalize"))
}

/// Drain one HTTP request (headers and declared body) from `stream`, so a reply never overtakes the
/// client's write.
pub(crate) async fn drain_http_request(stream: &mut tokio::net::TcpStream) {
    use tokio::io::AsyncReadExt as _;
    let mut request = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut complete_at = usize::MAX;
    while let Ok(read) = stream.read(&mut chunk).await {
        if read == 0 {
            break;
        }
        request.extend_from_slice(&chunk[..read]);
        if complete_at == usize::MAX
            && let Some(head) = request.windows(4).position(|window| window == b"\r\n\r\n")
        {
            let headers = String::from_utf8_lossy(&request[..head]).to_ascii_lowercase();
            let length = headers
                .lines()
                .find_map(|line| line.strip_prefix("content-length:"))
                .and_then(|value| value.trim().parse::<usize>().ok())
                .unwrap_or(0);
            complete_at = head + 4 + length;
        }
        if request.len() >= complete_at {
            break;
        }
    }
}
