//! Chrome automation tool.

use crate::chrome::contract::{
    ChromeResponse, ERROR_PAGE_PROBE_JS, EXPECT_TIMEOUT_NOTE, Reader, chrome_leftover_pipe_note,
    chrome_session_stop_command, chrome_use_warning, classify_call_failure, eval_count,
    expect_outcome, extract_output, extract_snapshot_text, is_daemon_unavailable_code,
    is_daemon_unavailable_error, is_self_launched_browser_error, is_session_unresponsive_error,
    is_unreachable_tab_error, net_error_phrase, never_dispatched_error, parse_first,
    self_launched_browser_error, self_launched_browser_note, truncated_output_error,
    unreachable_tab_message, unreached_browser_error, with_condition_timeout_note,
};
use crate::chrome::escape_js_single_quoted;
use crate::chrome::files::{
    OneFileTarget, judge_one_file_target, one_file_probe, single_file_input, upload_argv,
};
use crate::chrome::forms::{
    ExpectCond, ExtractGate, count_eval_js, expect_args, extract_gate, parse_count_op,
    parse_predicate, parse_state, validate_extract_getters, wait_args, wait_target,
};
use crate::chrome::spawn::{CliOutput, CliRun, CliSpawn, ProfileWindow, spawn_cli};
use crate::chrome::{ChromeCallClocks, CliRecovery, clocks};
use crate::util::{UnwrapPoison, is_http_url};
use crate::{Tool, Workspace};
use anyhow::Context;
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, HashMap};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};

use std::sync::Arc;
use std::time::{Duration, Instant};
use tracing::debug;

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ChromeAction {
    Open {
        url: String,
    },
    /// Accessibility snapshot with element refs (`@e1`, …); take a fresh one before using refs.
    Snapshot {
        #[serde(default)]
        interactive_only: bool,
        #[serde(default = "true_val")]
        compact: bool,
        depth: Option<u32>,
    },
    Click {
        selector: String,
    },
    /// `get text`: rendered text, except an element with none, where `textContent` adds
    /// rendered-out script/style.
    GetText {
        selector: String,
    },
    /// The `innerText` eval, falling back to `get text` (the helper's own reader, not page-world
    /// JS).
    #[serde(alias = "get_innertext", alias = "innertext")]
    GetInnerText {
        selector: String,
    },
    GetUrl {},
    /// Press a key at the current focus, e.g. after filling inputs. `selector` focuses the element
    /// first, but only if it is focusable (input, textarea, button, …); for a non-focusable one
    /// (e.g. `body`) the key lands wherever focus already is.
    Press {
        key: String,
        #[serde(default)]
        selector: Option<String>,
    },
    /// Clear the field and fill it, reading the value back to verify.
    Fill {
        selector: String,
        text: String,
    },
    /// Appends without clearing; newlines press Enter — use fill for multiline.
    Type {
        selector: String,
        text: String,
        #[serde(default)]
        key_events: bool,
    },
    Eval {
        js: String,
    },
    /// Wait until a selector matches, the URL matches or text appears; bounded mahbot-side.
    Wait {
        #[serde(default)]
        selector: Option<String>,
        #[serde(default)]
        url: Option<String>,
        #[serde(default)]
        text: Option<String>,
    },
    /// Assert a page condition with a bounded wait — PASS/FAIL.
    Expect {
        condition: String,
        /// CSS selector (all but url).
        #[serde(default)]
        selector: Option<String>,
        /// count comparison: == != > < >= <= (default ==).
        #[serde(default)]
        op: Option<String>,
        #[serde(default)]
        count: Option<u64>,
        /// equals | contains | matches (default equals).
        #[serde(default)]
        predicate: Option<String>,
        #[serde(default)]
        name: Option<String>,
        /// Expected value, or the URL pattern.
        #[serde(default)]
        expected: Option<String>,
    },
    /// An empty region is reported honestly; `limit` trims rows, `total` stays honest.
    Extract {
        /// A "rows" CSS selector plus one field per selector.
        schema: Value,
        #[serde(default)]
        limit: Option<usize>,
    },
    Find {
        /// text, role (`name` filtering the accessible name), label, placeholder/alt/title, testid,
        /// first/last/nth (CSS selector).
        by: String,
        /// For `text` the substring, for `role` the role name, for `first`/`last`/`nth` a selector.
        value: String,
        action: String,
        text: Option<String>,
        /// Accessible-name filter for role finding; when it fails where the snapshot shows a match,
        /// retry with `by: "text"` or `by: "first"` with CSS.
        name: Option<String>,
        exact: Option<bool>,
        index: Option<u32>,
    },
    /// A PNG on disk, injected as a native image part; the path is the tool's, never the model's.
    Screenshot {},
    /// Attach local files to the page's file input; the answer names the absolute file each
    /// resolved to.
    Upload {
        selector: String,
        /// Local paths; a single string becomes a one-element list.
        #[serde(deserialize_with = "one_or_many_paths")]
        files: Vec<String>,
    },
}

const fn true_val() -> bool {
    true
}

fn one_or_many_paths<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum OneOrMany {
        One(String),
        Many(Vec<String>),
    }
    Ok(match OneOrMany::deserialize(deserializer)? {
        OneOrMany::One(path) => vec![path],
        OneOrMany::Many(paths) => paths,
    })
}

/// Root session namespace of the chrome tool: `agent-tab-` keeps an agent run out of the daemon
/// orphan sweep and inside `mahbot chrome`'s protected set, which refuses a bare `session stop`
/// without `--force` — so the prefix must not change: the run that opened it is its only closer.
pub(crate) const AGENT_TAB_PREFIX: &str = "agent-tab-";

/// The tab a call works in when it names none; a read uses it too.
pub(crate) const DEFAULT_TAB: &str = "default";

/// The Issues row an un-settled tab group is filed under; the view dedupes on `(message, reason)`.
const SETTLE_ISSUE_MESSAGE: &str = "the agent's browser tab group was not left named and collapsed";

/// The failure texts minted for a call that never left mahbot — consts, so the classifiers cannot
/// drift.
const CLI_UNAVAILABLE: &str = "chrome-use CLI is not available";
const CLI_SPAWN_FAILED: &str = "Failed to execute chrome-use CLI";
const CLI_BOUND_EXCEEDED: &str = "chrome-use did not answer within";

/// The one wording for an unusable helper, shared by the gate, the dispatch and the profile bail.
const HELPER_MISSING: &str = "chrome-use CLI is not available: the product's own copy of the \
                              helper is absent or unusable, so nothing can reach the browser.";

/// The workspace recorded when the surface has none: link enrichment summarizes a message.
const NO_WORKSPACE: &str = "";

/// Physical session namespace of one agent run: `agent-tab-<key>-`, `key` a hex digest of the agent
/// id, so every segment resolves the same names and a resumed run re-attaches; a digest is stable
/// across binary versions, which the namespace must be. A sanitizer-renamed tab's `DefaultHasher`
/// suffix has no cross-release guarantee (its group is still closed at run end).
pub(crate) fn run_session_namespace(agent_id: &str) -> String {
    let hex = crate::util::hex_string(&Sha256::digest(agent_id.as_bytes()));
    format!("{AGENT_TAB_PREFIX}{}-", &hex[..12])
}

/// The namespace a physical name carries back; any other name names only itself.
pub(crate) fn session_namespace(name: &str) -> &str {
    let Some(key) = name
        .strip_prefix(AGENT_TAB_PREFIX)
        .and_then(|rest| rest.split_once('-'))
        .map(|(key, _)| key)
    else {
        return name;
    };
    if key.is_empty() {
        name
    } else {
        let namespace_len = AGENT_TAB_PREFIX.len() + key.len() + 1;
        &name[..namespace_len]
    }
}

/// Every session name one run's tooling opened, so its release addresses exactly those.
#[derive(Default)]
pub(crate) struct ChromeRunSessions {
    /// Namespace of this run (empty for the shared instance, which passes names through).
    namespace: String,
    /// Opened by a caller with no run: the tracker stops them and drops their records.
    ephemeral: bool,
    names: std::sync::Mutex<BTreeSet<String>>,
    /// Per-tab locks shared by every tool of the run, so two calls on one page serialise.
    tab_locks: std::sync::Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
}

impl ChromeRunSessions {
    /// Tracker for one agent run, so the live-namespace guard keeps an earlier release off it.
    pub(crate) fn for_run(agent_id: &str) -> std::sync::Arc<Self> {
        let namespace = run_session_namespace(agent_id);
        super::chrome_release::register_run_namespace(&namespace);
        std::sync::Arc::new(Self {
            namespace,
            ephemeral: false,
            names: std::sync::Mutex::new(BTreeSet::new()),
            tab_locks: std::sync::Mutex::new(HashMap::new()),
        })
    }

    pub(crate) fn namespace(&self) -> &str {
        &self.namespace
    }

    pub(crate) fn track(&self, name: &str) {
        let added = self.names.lock().unwrap_poison().insert(name.to_string());
        if added && self.ephemeral {
            // Record the session as in flight: the watchdog's sweep closes any unrecorded
            // mahbot-owned session.
            let _ = crate::chrome::cli_sessions::note_use(name, false);
        }
    }

    pub(crate) fn snapshot(&self) -> Vec<String> {
        self.names.lock().unwrap_poison().iter().cloned().collect()
    }

    fn tab_lock(&self, tab: &str) -> Arc<tokio::sync::Mutex<()>> {
        self.tab_locks
            .lock()
            .unwrap_poison()
            .entry(tab.to_string())
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
            .clone()
    }

    /// Held across a caller's whole operation, so two calls naming one page never interleave.
    pub(crate) async fn lock(&self, tab: &str) -> tokio::sync::OwnedMutexGuard<()> {
        self.tab_lock(tab).lock_owned().await
    }

    /// The tracker a caller with no run opens its sessions under: ephemeral, so the orphan sweep
    /// reclaims it.
    pub(crate) fn ephemeral() -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            namespace: format!(
                "{}cli-{:016x}-",
                crate::chrome::CLI_EPHEMERAL_PREFIX,
                rand::random::<u64>()
            ),
            ephemeral: true,
            names: std::sync::Mutex::new(BTreeSet::new()),
            tab_locks: std::sync::Mutex::new(HashMap::new()),
        })
    }

    /// Stop every session this tracker opened and drop the records naming it, so a later [`Drop`]
    /// does not stop them twice.
    pub(crate) async fn stop_sessions(&self) {
        for name in self.take_names() {
            let _ = super::chrome_daemon::stop_session_by_name(&name).await;
            crate::chrome::cli_sessions::forget(&name);
        }
        super::chrome_tab_ledger::forget_namespace(&self.namespace);
    }

    fn take_names(&self) -> Vec<String> {
        let mut names = self.names.lock().unwrap_poison();
        std::mem::take(&mut *names).into_iter().collect()
    }
}

impl Drop for ChromeRunSessions {
    fn drop(&mut self) {
        super::chrome_release::unregister_run_namespace(&self.namespace);
        // An ephemeral tracker has no run end: stop what it opened and drop its records.
        if self.ephemeral {
            super::chrome_tab_ledger::forget_namespace(&self.namespace);
            let names = self.take_names();
            if names.is_empty() {
                return;
            }
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn(async move {
                    for name in names {
                        let _ = super::chrome_daemon::stop_session_by_name(&name).await;
                        crate::chrome::cli_sessions::forget(&name);
                    }
                });
            }
        }
    }
}

/// One action's output plus the leftover fact of every chrome-use call: `true` when a call finished
/// while a process it left behind still held that call's output channel. A NOTE on the answer,
/// never a failure — which is why it travels beside the output instead of turning into an `Err`.
pub(super) struct ActionOutput<T> {
    pub(super) output: T,
    pub(super) leftover_pipes: bool,
}

/// `tab` names the page in this run's private session; empty means the default ([`TAB_ARG`]).
/// Sessions resolve into the run's own namespace, and same-tab calls serialise on its per-tab lock.
#[derive(Default)]
pub struct ChromeTool {
    /// Path of the latest `screenshot` PNG, read by `image_payload`; only a `Screenshot` sets it.
    last_screenshot: std::sync::Mutex<Option<String>>,
    /// Session namespace prefix; empty for the shared instance.
    session_prefix: String,
    chrome_sessions: std::sync::Arc<ChromeRunSessions>,
}

/// Which readiness gate a call runs: the blind gate may refuse a working named profile, so a pinned
/// call skips it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Gate {
    ProfileBlind,
    ProfileReady,
}

impl ChromeTool {
    /// A chrome tool for one agent run, sharing its session tracker.
    pub(crate) fn new(chrome_sessions: std::sync::Arc<ChromeRunSessions>) -> Self {
        Self {
            session_prefix: chrome_sessions.namespace().to_string(),
            chrome_sessions,
            ..Default::default()
        }
    }

    /// Resolve a logical tab name to the physical session name: this run's prefix plus the
    /// sanitized tab, an already-prefixed name kept, so an echoed-back one cannot double-prefix.
    pub(super) fn resolve_session(&self, tab: &str) -> String {
        if let Some(tail) = tab.strip_prefix(&self.session_prefix) {
            return format!(
                "{}{}",
                self.session_prefix,
                sanitize_filename_component(tail)
            );
        }
        let clean = sanitize_filename_component(tab);
        if clean == tab {
            return format!("{}{clean}", self.session_prefix);
        }
        // The sanitizer collapses distinct names, so a raw-name hash suffix keeps tabs apart;
        // `DefaultHasher` has no cross-release guarantee.
        let mut hasher = DefaultHasher::new();
        tab.hash(&mut hasher);
        format!(
            "{}{clean}-{:08x}",
            self.session_prefix,
            hasher.finish() & 0xffff_ffff
        )
    }

    async fn acquire_tab_lock(&self, tab: &str) -> tokio::sync::OwnedMutexGuard<()> {
        self.chrome_sessions.tab_lock(tab).lock_owned().await
    }

    /// Open a URL, wait for network idle, extract clean visible text via `innerText`: no markup,
    /// hidden content or `<script>`/`<style>` noise. Falls back to the `get text` verb when the
    /// eval fails or answers empty, and the text then says so — that `textContent` side can
    /// surface script/style for an element with no text of its own. The tab stays open, and the
    /// per-tab lock spans navigate + extract.
    pub async fn fetch_page_text(&self, url: &str, tab: &str) -> anyhow::Result<String> {
        crate::util::http::validate_url(url)?;

        Self::require_browser(Gate::ProfileBlind).await?;

        let _guard = self.acquire_tab_lock(tab).await;
        let started = Instant::now();
        let mut leftover_pipes = false;

        let opened = self.run_command(&["open", url], tab, NO_WORKSPACE).await?;
        leftover_pipes |= opened.leftover_pipes;
        let opened = opened.output;

        // A navigation ending on `about:blank` or Chrome's error page never loaded.
        self.bail_on_failed_navigation(tab, url, &opened, NO_WORKSPACE)
            .await?;

        if let Ok(call) = self
            .run_command(&["wait", "--load", "networkidle"], tab, NO_WORKSPACE)
            .await
        {
            leftover_pipes |= call.leftover_pipes;
        }

        let text = self.get_inner_text("body", tab, NO_WORKSPACE).await?;
        leftover_pipes |= text.leftover_pipes;

        // The leftover gets its one durable record, as in the dispatch path.
        if leftover_pipes {
            Self::record_leftover(&self.resolve_session(tab), NO_WORKSPACE, started.elapsed());
        }

        Ok(text.output)
    }

    /// Close a session tab by name, verified (enumerate → close → re-enumerate), so a kill-based
    /// close cannot orphan silently.
    pub async fn close_session(&self, tab: &str) {
        if self.session_prefix.is_empty() {
            super::chrome_daemon::sweep_session(tab).await;
        }
    }

    /// Fail with a cause when the navigation failed: the tab never left `about:blank`, or Chrome
    /// committed to its error page.
    async fn bail_on_failed_navigation(
        &self,
        tab: &str,
        url: &str,
        response: &ChromeResponse,
        workspace: &str,
    ) -> anyhow::Result<()> {
        match crate::chrome::navigation_failure(response) {
            Some(crate::chrome::NavigationFailure::ErrorPage) => {
                let code = self
                    .run_command(&["eval", ERROR_PAGE_PROBE_JS], tab, workspace)
                    .await
                    .ok()
                    .and_then(|call| crate::chrome::error_page_code(&call.output));
                match code {
                    Some(code) => anyhow::bail!(
                        "Navigation to {url} failed — Chrome rendered its error page: {code} ({}). \
                         Verify the URL and network.",
                        net_error_phrase(&code)
                    ),
                    None => anyhow::bail!(
                        "Navigation to {url} failed — Chrome landed on its error page \
                         (chrome-error://chromewebdata/), meaning the site is unreachable (DNS failure, \
                         refused connection, or a blocked/unsafe port). Verify the URL and network."
                    ),
                }
            }
            Some(crate::chrome::NavigationFailure::Blank) => {
                self.close_session(tab).await;
                anyhow::bail!(
                    "Navigation failed: the tab is still on a blank page after opening {url} — the \
                     page never loaded. This usually means the site is unreachable or blocks \
                     automated navigation, or the chrome-use extension relay is down."
                );
            }
            None => Ok(()),
        }
    }

    /// Fail with an actionable error when the CLI is missing or the browser is not connected, never
    /// reporting a transient probe failure (spawn EAGAIN/EMFILE, timeout) as "not installed". The
    /// cached gate must never short-circuit: it RE-ESTABLISHES the connection, so bailing on a
    /// cached Down verdict would leave it down for 10 s. The texts are audience-neutral (the
    /// rasteriser shares this gate); the tool's own actions add the agent's sentence.
    pub(super) async fn ensure_available(gate: Gate) -> anyhow::Result<()> {
        match super::chrome_daemon::cli_probe().await {
            super::chrome_daemon::CliStatus::Available => {}
            super::chrome_daemon::CliStatus::Missing => {
                anyhow::bail!(HELPER_MISSING);
            }
            super::chrome_daemon::CliStatus::Transient(failure) => {
                use super::chrome_daemon::CliProbeFailure;
                let cause = match failure {
                    CliProbeFailure::Spawn(reason) => format!(
                        "the helper could not be started ({reason}) — a host failure rather \
                         than a missing install; retry shortly."
                    ),
                    CliProbeFailure::BadVersion(status) => format!(
                        "the product's own copy of the helper is unusable — its `--version` \
                         check failed ({status})."
                    ),
                    CliProbeFailure::Timeout => "the helper probe timed out — the binary is \
                         present but unresponsive; retry shortly."
                        .to_string(),
                };
                anyhow::bail!(cause);
            }
        }
        if gate == Gate::ProfileBlind
            && let Err(refusal) = super::chrome_daemon::ensure_ready_for_actions().await
        {
            anyhow::bail!("{}", super::chrome_daemon::refusal_message(&refusal));
        }
        Ok(())
    }

    async fn require_browser(gate: Gate) -> anyhow::Result<()> {
        Self::ensure_available(gate)
            .await
            .map_err(|error| anyhow::anyhow!("{error}{}", super::chrome_daemon::REPORT_AS_IT_CAME))
    }

    /// [`HELPER_MISSING`] with the agent's sentence, for the bail before the readiness probe.
    fn helper_missing_for_agent() -> anyhow::Error {
        anyhow::anyhow!(
            "{HELPER_MISSING}{}",
            super::chrome_daemon::REPORT_AS_IT_CAME
        )
    }

    /// A profile refusal as the tool reports it: its kind, then the product-terms text.
    fn profile_refusal_error(refused: &crate::chrome::profile::Refusal) -> anyhow::Error {
        anyhow::anyhow!("{}: {}", refused.kind().as_str(), refused.message())
    }

    /// Condition-wait deadlines forwarded as `--timeout`, so chrome-use's own reason reaches the
    /// agent.
    const WAIT_DEADLINE: Duration = Duration::from_secs(10);
    const EXPECT_DEADLINE: Duration = Duration::from_secs(20);

    /// The recovery policy of every action: each is agent work, so relay self-heal is always
    /// allowed.
    const ACTION_RECOVERY: CliRecovery = CliRecovery::Allowed;

    /// The two clocks of one dispatch, derived in ONE place ([`crate::chrome::clocks`]).
    /// `wait`/`expect` forward their deadline as `--timeout`; every other verb's is
    /// [`crate::chrome::CHROME_USE_DECLARED_BUDGET`], one kill margin under the client tolerance.
    fn call_clocks(args: &[&str]) -> ChromeCallClocks {
        match args.first() {
            Some(&"wait") => clocks(Some(Self::WAIT_DEADLINE), Self::ACTION_RECOVERY),
            Some(&"expect") => clocks(Some(Self::EXPECT_DEADLINE), Self::ACTION_RECOVERY),
            _ => clocks(None, Self::ACTION_RECOVERY),
        }
    }

    /// Run one chrome-use command, parse the JSON, then record the call on this run's tab record.
    async fn run_command(
        &self,
        args: &[&str],
        tab: &str,
        workspace: &str,
    ) -> anyhow::Result<ActionOutput<ChromeResponse>> {
        let outcome = self.dispatch_command(args, tab, workspace).await;
        self.record_addressed(tab, outcome.as_ref().err());
        outcome
    }

    /// Note one dispatched call on this run's tab record: the tab's recency (the agent's own
    /// addresses, never the browser's stamp) and, when the browser answered, its appearance — over
    /// the cap it names the tab to close. A call that left no page (see [`Self::left_no_page`])
    /// moves nothing.
    pub(crate) fn record_addressed(&self, tab: &str, error: Option<&anyhow::Error>) {
        // The shared instance keeps no record: no run, and its sessions are the sweep family.
        if self.session_prefix.is_empty() {
            return;
        }
        let reached = error.is_none_or(|error| !Self::left_no_page(error));
        let Some(eviction) = super::chrome_tab_ledger::note_addressed(
            &self.session_prefix,
            self.logical_tab(tab),
            reached,
        ) else {
            return;
        };
        self.evict_over_cap_tab(&eviction);
    }

    /// The record's own name for `tab`: the namespace is a transport detail, so a name carrying it
    /// is the same tab.
    fn logical_tab<'a>(&'a self, tab: &'a str) -> &'a str {
        tab.strip_prefix(&self.session_prefix).unwrap_or(tab)
    }

    /// Whether a failed dispatch never reached the owner's browser: no CLI, a daemon or relay that
    /// never took the call.
    fn never_reached_the_owner_browser(message: &str) -> bool {
        never_dispatched_error(message)
            || message.contains(CLI_UNAVAILABLE)
            || message.contains(CLI_SPAWN_FAILED)
            || is_self_launched_browser_error(message)
    }

    /// Whether a failed dispatch left the page nowhere in the browser — the class that must not
    /// create a tab.
    fn left_no_page(error: &anyhow::Error) -> bool {
        let message = error.to_string();
        // The no-page classes: the browser's structural ones, this module's texts, and a
        // mahbot-bound cut-off.
        unreached_browser_error(&message)
            || Self::never_reached_the_owner_browser(&message)
            || message.contains(CLI_BOUND_EXCEEDED)
            || is_unreachable_tab_error(&message)
    }

    /// Close the tab the cap picked, off the agent's path: the over-cap call answers without
    /// waiting, and the tab counts as open until the browser confirms. Residual: an in-flight call
    /// answers with the unreachable-tab failure.
    fn evict_over_cap_tab(&self, eviction: &super::chrome_tab_ledger::Eviction) {
        let namespace = self.session_prefix.clone();
        let session = self.resolve_session(&eviction.name);
        let eviction = eviction.clone();
        tokio::spawn(async move {
            if !super::chrome_tab_ledger::take_eviction(&namespace, &eviction) {
                return;
            }
            let gone = super::chrome_release::evict_agent_tab(&namespace, &session).await;
            super::chrome_tab_ledger::settle_eviction(&namespace, &eviction, gone);
        });
    }

    /// Closed by the cap: the page is gone until an `open` mints one.
    fn tab_was_closed_by_cap(&self, tab: &str) -> bool {
        !self.session_prefix.is_empty()
            && super::chrome_tab_ledger::is_closed(&self.session_prefix, self.logical_tab(tab))
    }

    /// The refusal for a cap-closed tab: never phrased as a browser problem.
    fn cap_closed_tab_message(tab: &str) -> String {
        format!(
            "Tab \"{tab}\" no longer exists: the tab limit closed it — a run keeps at most {} \
             tabs open, and the one it has addressed least recently is closed when a new one \
             appears. Use another `tab` name, or `open` a URL under this name to create the tab \
             again.",
            super::chrome_tab_ledger::MAX_AGENT_TABS
        )
    }

    /// Run one chrome-use command in this run's session and parse the response, the session
    /// resolved here.
    async fn dispatch_command(
        &self,
        args: &[&str],
        tab: &str,
        workspace: &str,
    ) -> anyhow::Result<ActionOutput<ChromeResponse>> {
        let cli = super::chrome_daemon::cli_path().ok_or_else(Self::helper_missing_for_agent)?;
        let session = self.resolve_session(tab);
        self.chrome_sessions.track(&session);

        Self::dispatch_call(
            &cli,
            &session,
            args,
            Self::call_clocks(args),
            ProfileWindow::Caller,
            workspace,
        )
        .await
    }

    /// One chrome-use call in `session`: the child's EXIT decides; a success carrying chrome-use's
    /// browser-replacement note is a failure; a leftover process is a NOTE.
    pub(super) async fn dispatch_call(
        cli: &Path,
        session: &str,
        args: &[&str],
        clocks: crate::chrome::ChromeCallClocks,
        window: ProfileWindow,
        workspace: &str,
    ) -> anyhow::Result<ActionOutput<ChromeResponse>> {
        let started = Instant::now();
        // The profile this call carries, read once: the spawn's `--browser` and the "a profile is
        // in force" classification.
        let browser = crate::chrome::profile::browser_arg(args, Some(session));
        let profile = browser.is_some().then_some(Reader::Tool);
        let output =
            Self::spawn_call(cli, args, session, browser.as_deref(), clocks, window).await?;
        let elapsed = started.elapsed();

        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let leftover = output.leftover_pipes;
        // Every failure leaves through `failed`, so the leftover is named and recorded alike.
        let failed = match parse_run_output(
            args.first().copied(),
            output.truncated,
            output.status.success(),
            &stdout,
            &stderr,
        ) {
            ParsedRun::Ok(response) => {
                // Deliberately NOT the daemon-down path: the browser connection is what was lost.
                if let Some(note) = self_launched_browser_note(&response) {
                    anyhow::anyhow!("{}", self_launched_browser_error(&note))
                } else {
                    return Ok(ActionOutput {
                        output: response,
                        leftover_pipes: leftover,
                    });
                }
            }
            ParsedRun::Unparseable => {
                if output.truncated {
                    anyhow::anyhow!("{}", truncated_output_error())
                } else {
                    anyhow::anyhow!("Failed to parse chrome-use JSON response")
                }
            }
            ParsedRun::Failed {
                error,
                code,
                retryable,
            } => {
                Self::failed_run_message(
                    error,
                    output.status,
                    code.as_deref(),
                    retryable,
                    args.first().copied().unwrap_or(""),
                    session,
                    profile,
                )
                .await
            }
        };
        if leftover {
            // A helper left running is a fact beside the failure: recorded and appended to the
            // text.
            Self::record_leftover(session, workspace, elapsed);
            return Err(anyhow::anyhow!(
                "{}",
                crate::tools::with_note(&failed.to_string(), &chrome_leftover_pipe_note(session))
            ));
        }
        Err(failed)
    }

    /// Spawn one call under `clocks` and collect its output. The timeout path probes the RESOLVED
    /// session first, so a wedged daemon is recovered while a slow page keeps the product-bound
    /// text.
    async fn spawn_call(
        cli: &Path,
        args: &[&str],
        session: &str,
        browser: Option<&str>,
        clocks: crate::chrome::ChromeCallClocks,
        window: ProfileWindow,
    ) -> anyhow::Result<CliOutput> {
        let mut logged_args: Vec<&str> = args.to_vec();
        logged_args.extend(["--json", "--session", session]);
        if let Some(dir) = browser {
            logged_args.extend(["--browser", dir]);
        }
        debug!("chrome-use args: {:?}", logged_args);
        match spawn_cli(CliSpawn {
            path: cli,
            args,
            session: Some(session),
            browser,
            profile_window: window,
            json: true,
            capture_stderr: true,
            timeout: clocks.kill,
            // A timed-out call must not leave the child running its retry loop.
            cancel_kills: true,
            input: None,
            chrome_side: clocks.chrome_side,
            recovery: Self::ACTION_RECOVERY,
        })
        .await
        {
            CliRun::Output(output) => Ok(output),
            CliRun::SpawnFailure => anyhow::bail!("{CLI_SPAWN_FAILED}"),
            CliRun::TimedOut => {
                // Distinguish a wedged daemon (fail fast, wake the watchdog) from a slow call.
                if let Some(down_message) =
                    super::chrome_daemon::health_after_call_timeout(session).await
                {
                    anyhow::bail!("{down_message}");
                }
                anyhow::bail!(
                    "{CLI_BOUND_EXCEEDED} {}s for `{}` — that is mahbot's own bound, \
                     which rides above the {}s deadline chrome-use itself was working to (plus its \
                     relay self-heal window), so the call was aborted before chrome-use could \
                     report its own reason. The daemon looked healthy, so this is usually a slow \
                     page or a wedged CLI; retry once before trying another approach.",
                    clocks.kill.as_secs(),
                    args.join(" "),
                    clocks.chrome_side.as_secs()
                );
            }
        }
    }

    /// The durable record (Logs → Issues) of the helper a FINISHED call left behind, with the
    /// recipe that stops it as its detail, so the agent's note and the record cannot drift. One
    /// record per reported fact: the failure branches write it for their call, the two success
    /// paths that keep no failure text write it once. `elapsed` is the time that call took.
    pub(super) fn record_leftover(session: &str, workspace: &str, elapsed: Duration) {
        crate::logs::record_stray_event(&crate::logs::StrayEvent {
            source: crate::logs::STRAY_SOURCE_CHROME_TOOL,
            message: "chrome-use exited while a helper it had started still held the call's output \
                      channel, so no more of its output could be collected",
            recipe: &chrome_session_stop_command(session),
            scope: session,
            session,
            workspace,
            duration_ms: Some(crate::util::millis_i64(elapsed)),
        });
    }

    /// The text of a `ParsedRun::Failed` call: the error or exit status, the retry hint, and the
    /// daemon-down guidance.
    async fn failed_run_message(
        error: String,
        exit: std::process::ExitStatus,
        code: Option<&str>,
        retryable: Option<bool>,
        verb: &str,
        session: &str,
        profile: Option<Reader>,
    ) -> anyhow::Error {
        let error_msg = if error.is_empty() {
            format!("chrome-use exited with code {exit}")
        } else {
            enhance_chrome_error(error)
        };
        // Classify once: a profile refusal is rewritten in product terms and the stale-relay hint
        // stripped.
        let (kind, error_msg) = classify_call_failure(code, &error_msg, profile);
        let mut error_msg = with_retry_hint(error_msg, retryable);
        with_condition_timeout_note(verb, kind, &mut error_msg);
        // The daemon-down guidance REPLACES the classification when it fires.
        match Self::fail_fast_if_daemon_down(&error_msg, code, session).await {
            Err(guidance) => guidance,
            Ok(()) => anyhow::anyhow!("{}: {error_msg}", kind.as_str()),
        }
    }

    /// Daemon-unavailable signature: mark the daemon unhealthy (waking the watchdog) and return the
    /// guidance. Unreachable-tab errors: fail fast, health untouched. A SESSION-unresponsive
    /// signature is recovered, its daemon stopped.
    async fn fail_fast_if_daemon_down(
        error: &str,
        code: Option<&str>,
        session: &str,
    ) -> anyhow::Result<()> {
        if is_unreachable_tab_error(error) {
            anyhow::bail!("{}", unreachable_tab_message(error));
        }
        if is_daemon_unavailable_error(error) || is_daemon_unavailable_code(code) {
            if is_session_unresponsive_error(error) {
                let recovery = super::chrome_daemon::recover_unresponsive_session(session).await;
                anyhow::bail!(
                    "{} {}",
                    super::chrome_daemon::daemon_down_message(),
                    recovery.summary()
                );
            }
            super::chrome_daemon::note_unhealthy(error);
            anyhow::bail!("{}", super::chrome_daemon::daemon_down_message());
        }
        Ok(())
    }

    /// Visible rendered text via `innerText`, falling back to `get text`; the note says which
    /// answered.
    async fn get_inner_text(
        &self,
        selector: &str,
        tab: &str,
        workspace: &str,
    ) -> anyhow::Result<ActionOutput<String>> {
        const FALLBACK_NOTE: &str = "(answered by the get text fallback, not the innerText eval)";

        let js = inner_text_eval_js(selector);
        let mut leftover_pipes = false;
        if let Ok(call) = self.run_command(&["eval", &js], tab, workspace).await {
            leftover_pipes |= call.leftover_pipes;
            if let Some(data) = call.output.data.as_ref()
                && let Some(text) = extract_snapshot_text(data)
                && !text.trim().is_empty()
            {
                return Ok(ActionOutput {
                    output: text,
                    leftover_pipes,
                });
            }
        }

        let call = self
            .run_command(&["get", "text", selector], tab, workspace)
            .await?;
        leftover_pipes |= call.leftover_pipes;
        let mut text = call
            .output
            .data
            .as_ref()
            .and_then(extract_snapshot_text)
            .unwrap_or_default();
        if !text.is_empty() {
            text.push('\n');
            text.push_str(FALLBACK_NOTE);
        }
        Ok(ActionOutput {
            output: text,
            leftover_pipes,
        })
    }

    /// chrome-use takes a different argument shape per action; this builds each one's list.
    #[expect(clippy::too_many_lines)] // the per-action argv shapes are one cohesive dispatch
    fn build_args(action: &ChromeAction) -> anyhow::Result<Vec<String>> {
        match action {
            ChromeAction::Open { url } => {
                crate::util::http::validate_url(url)?;
                Ok(vec!["open".into(), url.clone()])
            }
            ChromeAction::Snapshot {
                interactive_only,
                compact,
                depth,
            } => {
                let mut args = vec!["snapshot".into()];
                if *interactive_only {
                    args.push("-i".into());
                }
                if *compact {
                    args.push("-c".into());
                }
                if let Some(d) = depth {
                    args.push("-d".into());
                    args.push(d.to_string());
                }
                Ok(args)
            }
            ChromeAction::Click { selector } => Ok(vec!["click".into(), selector.clone()]),
            ChromeAction::GetText { selector } => {
                Ok(vec!["get".into(), "text".into(), selector.clone()])
            }
            ChromeAction::GetInnerText { .. } => {
                anyhow::bail!("GetInnerText is handled in execute(), not build_args")
            }
            ChromeAction::GetUrl { .. } => Ok(vec!["get".into(), "url".into()]),
            ChromeAction::Press { key, selector } => {
                let mut args = vec!["press".into(), key.clone()];
                if let Some(sel) = selector {
                    args.extend(["--selector".into(), sel.clone()]);
                }
                Ok(args)
            }
            ChromeAction::Fill { selector, text } => {
                let mut args = vec!["fill".into(), selector.clone()];
                args.extend(crate::chrome::forms::text_value_argv(text));
                Ok(args)
            }
            ChromeAction::Type {
                selector,
                text,
                key_events,
            } => {
                let mut args = vec!["type".into(), selector.clone()];
                if *key_events {
                    // Action flags BEFORE the `--` shield.
                    args.push("--key-events".into());
                }
                args.extend(crate::chrome::forms::text_value_argv(text));
                Ok(args)
            }
            ChromeAction::Eval { js } => Ok(vec!["eval".into(), js.clone()]),
            ChromeAction::Find {
                by,
                value,
                action,
                text,
                name,
                exact,
                index,
            } => {
                let mut args = vec!["find".into(), by.clone()];
                if by == "nth" {
                    let idx = index.map_or_else(|| "0".into(), |i| i.to_string());
                    args.push(idx);
                }
                args.push(value.clone());
                args.push(action.clone());
                if let Some(t) = text {
                    args.push(t.clone());
                }
                if let Some(n) = name {
                    args.push("--name".into());
                    args.push(n.clone());
                }
                if *exact == Some(true) {
                    args.push("--exact".into());
                }
                Ok(args)
            }
            ChromeAction::Screenshot { .. } => {
                anyhow::bail!("Screenshot is handled in execute(), not build_args")
            }
            ChromeAction::Upload { .. } => {
                anyhow::bail!("Upload is handled in execute(), not build_args")
            }
            ChromeAction::Wait {
                selector,
                url,
                text,
            } => {
                let target = wait_target(selector.as_deref(), url.as_deref(), text.as_deref())
                    .map_err(anyhow::Error::msg)?;
                Ok(wait_args(&target, Self::WAIT_DEADLINE.as_millis()))
            }
            ChromeAction::Expect {
                condition,
                selector,
                op,
                count,
                predicate,
                name,
                expected,
            } => {
                let cond = Self::build_expect_cond(
                    condition,
                    selector.as_ref(),
                    op.as_ref(),
                    count.as_ref(),
                    predicate.as_ref(),
                    name.as_ref(),
                    expected.as_ref(),
                )?;
                Ok(expect_args(&cond, Self::EXPECT_DEADLINE.as_millis()))
            }
            ChromeAction::Extract { .. } => {
                anyhow::bail!("Extract is handled in execute(), not build_args")
            }
        }
    }

    /// Map the expect fields into a validated [`ExpectCond`]; errors name the allowed values.
    fn build_expect_cond(
        condition: &str,
        selector: Option<&String>,
        op: Option<&String>,
        count: Option<&u64>,
        predicate: Option<&String>,
        name: Option<&String>,
        expected: Option<&String>,
    ) -> anyhow::Result<ExpectCond> {
        let require_selector = |what: &str| {
            selector.cloned().ok_or_else(|| {
                anyhow::anyhow!("expect condition \"{condition}\" requires \"selector\" ({what})")
            })
        };
        // Only the comparison conditions take a predicate; a stray one is ignored, not an error.
        let require_predicate = || {
            parse_predicate(predicate.map_or("equals", String::as_str)).ok_or_else(|| {
                anyhow::anyhow!(
                    "invalid predicate '{predicate:?}' — use equals | contains | matches"
                )
            })
        };
        Ok(match condition {
            "visible" | "hidden" | "present" => ExpectCond::State {
                selector: require_selector("a CSS selector to check")?,
                state: parse_state(condition).expect("condition matched the state allowlist"),
            },
            "count" => ExpectCond::Count {
                selector: require_selector("the CSS selector to count")?,
                op: parse_count_op(op.map_or("==", String::as_str)).ok_or_else(|| {
                    anyhow::anyhow!("invalid count op '{op:?}' — use == != > < >= <=")
                })?,
                n: count.copied().ok_or_else(|| {
                    anyhow::anyhow!(
                        "expect condition \"count\" requires \"count\" (the expected number)"
                    )
                })?,
            },
            "text" | "value" => {
                let predicate = require_predicate()?;
                let selector = require_selector("the element to read")?;
                let value = expected.cloned().ok_or_else(|| {
                    anyhow::anyhow!("expect condition \"{condition}\" requires \"expected\"")
                })?;
                if condition == "text" {
                    ExpectCond::Text {
                        selector,
                        predicate,
                        value,
                    }
                } else {
                    ExpectCond::Value {
                        selector,
                        predicate,
                        value,
                    }
                }
            }
            "attr" => {
                let predicate = require_predicate()?;
                ExpectCond::Attr {
                    selector: require_selector("the element holding the attribute")?,
                    name: name.cloned().ok_or_else(|| {
                        anyhow::anyhow!(
                            "expect condition \"attr\" requires \"name\" (the attribute name)"
                        )
                    })?,
                    predicate,
                    value: expected.cloned().ok_or_else(|| {
                        anyhow::anyhow!("expect condition \"attr\" requires \"expected\"")
                    })?,
                }
            }
            "url" => {
                let predicate = require_predicate()?;
                ExpectCond::Url {
                    predicate,
                    pattern: expected.cloned().ok_or_else(|| {
                        anyhow::anyhow!(
                            "expect condition \"url\" requires \"expected\" (the URL pattern)"
                        )
                    })?,
                }
            }
            other => anyhow::bail!(
                "invalid expect condition '{other}' — use visible | hidden | present | count | text | value | attr | url"
            ),
        })
    }
}

#[async_trait]
impl Tool for ChromeTool {
    fn name(&self) -> &'static str {
        "chrome"
    }

    fn is_advertised(&self) -> bool {
        super::chrome_daemon::is_advertised()
    }

    fn parameters_schema(&self) -> Value {
        // oneOf order follows the shared registry (ordered for the CLI help); the set is its `tool`
        // entries.
        let entries: Vec<Value> = crate::chrome::actions::ACTIONS
            .iter()
            .filter_map(|a| {
                a.tool.as_ref().map(|t| {
                    super::action_entry_schema(a.name, a.purpose, t.required, &t.properties)
                })
            })
            .collect();
        json!({
            "type": "object",
            "properties": {
                "action": { "oneOf": entries },
                "tab": {
                    "type": "string",
                    "description": TAB_ARG
                },
                "profile": {
                    "type": "string",
                    "description": PROFILE_ARG
                }
            },
            "required": ["action"]
        })
    }

    async fn execute(&self, ws: &Workspace, args: Value) -> anyhow::Result<String> {
        let (tab, action, requested_profile, normalized_notes) = Self::normalize_call(&args)?;
        for note in &normalized_notes {
            super::log_normalization_note("chrome", note);
        }

        debug!(tab, action = ?action, "chrome action");

        // A cap-closed tab is gone until an `open` mints a page; decided from the record.
        if self.tab_was_closed_by_cap(&tab) && !matches!(action, ChromeAction::Open { .. }) {
            anyhow::bail!("{}", Self::cap_closed_tab_message(&tab));
        }

        // The profile is resolved, refused and brought up before any readiness check: a bad name
        // opens nothing, and a named profile is never refused by the profile-blind gate. The pin is
        // read once and handed to `prepare`, so the call reads the store a single time.
        let session = self.resolve_session(&tab);
        let pinned_before = crate::chrome::profile::pinned(&session);
        // `prepare` returns a profile exactly when one is in force; a damaged pin record is not
        // one.
        let named = requested_profile.is_some()
            || matches!(pinned_before, crate::chrome::profile::PinState::Pinned(_));
        if named {
            // Before the bring-up: an invalid `find` must not start a browser.
            Self::validate_find(&action)?;
        }
        let cli = super::chrome_daemon::cli_path().ok_or_else(Self::helper_missing_for_agent)?;
        let pinned = match crate::chrome::profile::prepare(
            &cli,
            &session,
            self.logical_tab(&tab),
            requested_profile.as_deref(),
            pinned_before,
            Reader::Tool,
        )
        .await
        {
            Ok(profile) => profile,
            Err(refused) => return Err(Self::profile_refusal_error(&refused)),
        };
        // Only a pinned session needs tracking here: `prepare` may have recorded a profile for a
        // call that never dispatches, and the run's own release is what must forget that pin. A
        // profile-blind call that never dispatches registers nothing.
        if named {
            self.chrome_sessions.track(&session);
            Self::require_browser(Gate::ProfileReady).await?;
        } else {
            Self::require_browser(Gate::ProfileBlind).await?;
            Self::validate_find(&action)?;
        }

        let _guard = self.acquire_tab_lock(&tab).await;

        let workspace = ws.as_path().to_string_lossy().into_owned();

        let mut outcome = self.run_step(&tab, action, &workspace).await;
        // The profile that ACTUALLY served the call, from the helper's own report — never echoed
        // from the request. Another one than the pinned profile is the conflict refusal, returned
        // after the group settles so the tab this step opened still leaves chrome-use's group.
        let mut conflict = None;
        let step_reached = outcome
            .as_ref()
            .err()
            .is_none_or(|error| !Self::never_reached_the_owner_browser(&error.to_string()));
        if let Some(pinned) = pinned.as_ref()
            && step_reached
        {
            match crate::chrome::profile::served(
                &cli,
                &session,
                self.logical_tab(&tab),
                pinned,
                Reader::Tool,
            )
            .await
            {
                Ok(Some(actual)) => {
                    // The serving profile rides the answer, success and failure alike.
                    let note = format!("[browser profile: {} ({})]", actual.display, actual.dir);
                    match &mut outcome {
                        Ok(text) => {
                            use std::fmt::Write as _;
                            let _ = write!(text, "\n{note}");
                        }
                        Err(error) => *error = anyhow::anyhow!("{error}\n{note}"),
                    }
                }
                Ok(None) => {}
                Err(refused) => conflict = Some(Self::profile_refusal_error(&refused)),
            }
        }
        // The cosmetic tail rides the step inside the same lock.
        self.settle_step_group(&tab, conflict.as_ref().or(outcome.as_ref().err()))
            .await;
        if let Some(conflict) = conflict {
            return Err(conflict);
        }
        outcome
    }

    async fn image_payload(
        &self,
        _ws: &Workspace,
        args: &serde_json::Value,
    ) -> Option<crate::tools::ImagePayload> {
        // Only a successful `screenshot` produces a payload, so a stale path is never re-attached.
        let action_value = args.get("action")?.clone();
        let (action_value, _) = normalize_action(action_value, args).ok()?;
        let action: ChromeAction = serde_json::from_value(action_value).ok()?;
        if !matches!(action, ChromeAction::Screenshot { .. }) {
            return None;
        }
        let path = self.last_screenshot.lock().unwrap_poison().clone()?;
        let p = PathBuf::from(&path);
        // Only a real PNG/JPEG/WebP raster opens the decode. Residual: a PNG corrupt past its IHDR
        // passes the header gate.
        let meta = crate::util::local_image_to_compressed_data_uri_with_meta(&p)
            .await
            .ok()?;
        Some(crate::tools::ImagePayload::from_compressed_meta(
            &p,
            meta,
            None,
            crate::tools::ImagePayloadSource::Chrome,
        ))
    }
}

impl ChromeTool {
    /// One browser step with the per-tab lock held: the dispatch and its output formatting.
    async fn run_step(
        &self,
        tab: &str,
        action: ChromeAction,
        workspace: &str,
    ) -> anyhow::Result<String> {
        let started = Instant::now();

        // Whether a process the call left behind still held its output channel — a note, never an
        // error.
        let ActionOutput {
            output: body,
            leftover_pipes,
        } = if let ChromeAction::GetInnerText { selector } = &action {
            let ActionOutput {
                output,
                leftover_pipes,
            } = self.get_inner_text(selector, tab, workspace).await?;
            let body = if output.is_empty() {
                format!("[Tab: {tab}] (no output)")
            } else {
                format!("[Tab: {tab}] {output}")
            };
            ActionOutput {
                output: body,
                leftover_pipes,
            }
        } else if let ChromeAction::Screenshot { .. } = &action {
            let ActionOutput {
                output,
                leftover_pipes,
            } = self.capture_screenshot(tab, workspace).await?;
            ActionOutput {
                output,
                leftover_pipes,
            }
        } else if let ChromeAction::Upload { selector, files } = &action {
            let ActionOutput {
                output,
                leftover_pipes,
            } = self.upload(selector, files, tab, workspace).await?;
            ActionOutput {
                output,
                leftover_pipes,
            }
        } else if let ChromeAction::Extract { schema, limit } = &action {
            let (schema, schema_note) = Self::normalize_extract_schema(schema)?;
            if let Some(note) = &schema_note {
                super::log_normalization_note("chrome", note);
            }
            self.run_extract(&schema, *limit, tab, workspace).await?
        } else {
            let ActionOutput {
                output: (response, snapshot),
                leftover_pipes,
            } = self.run_action(&action, tab, workspace).await?;
            let body = Self::format_action_output(&action, tab, response, &snapshot);
            ActionOutput {
                output: body,
                leftover_pipes,
            }
        };
        if leftover_pipes {
            let session = self.resolve_session(tab);
            Self::record_leftover(&session, workspace, started.elapsed());
            return Ok(crate::tools::with_note(
                &body,
                &chrome_leftover_pipe_note(&session),
            ));
        }
        Ok(body)
    }

    /// Leave this step's tab group as the agent's own — named `✦ agents`, collapsed. Cosmetic and
    /// best-effort: a failed tail can never fail the step.
    async fn settle_step_group(&self, tab: &str, step: Option<&anyhow::Error>) {
        if self.session_prefix.is_empty()
            || step.is_some_and(|error| Self::never_reached_the_owner_browser(&error.to_string()))
        {
            return;
        }
        let Some(cli) = super::chrome_daemon::cli_path() else {
            return;
        };
        let session = self.resolve_session(tab);
        if let Some(note) = super::chrome_groups::settle(&cli, &session).await {
            crate::logs::record_issue_once(
                SETTLE_ISSUE_MESSAGE,
                note.reason,
                super::chrome_release::ISSUE_TARGET,
                json!({ "detail": note.detail, "session": session }),
            )
            .await;
        }
    }

    /// A non-empty tab passes through as the logical name; empty falls back to the per-run default.
    fn normalize_tab(args: &Value) -> (String, Option<String>) {
        if let Some(tab) = super::get_opt_str(args, "tab").filter(|s| !s.is_empty()) {
            (tab.to_string(), None)
        } else {
            let note = format!("missing/empty tab defaulted to \"{DEFAULT_TAB}\"");
            (DEFAULT_TAB.to_string(), Some(note))
        }
    }

    /// Capture the current tab to a PNG under the temp root, record its path and describe it.
    async fn capture_screenshot(
        &self,
        tab: &str,
        workspace: &str,
    ) -> anyhow::Result<ActionOutput<String>> {
        let path = Self::screenshot_output_path(tab)?;
        let path_str = path.to_string_lossy().into_owned();
        let str_args = ["screenshot", path_str.as_str()];
        let call = self.run_command(&str_args, tab, workspace).await?;
        // The CLI may report success yet write nothing — fail loudly rather than chase a phantom
        // image.
        if !path.is_file() {
            anyhow::bail!(
                "Chrome screenshot reported success but no PNG was written at {}",
                path.display()
            );
        }
        // A corrupt PNG would emit a phantom `[IMAGE:…]` marker the payload path fails open on.
        let (width, height) = crate::chrome::files::validate_png(&path)?;
        *self.last_screenshot.lock().unwrap_poison() = Some(path_str.clone());
        let mut output = format!(
            "[Tab: {tab}] Captured a chrome screenshot: {path_str} ({width}x{height}). \
             [IMAGE:{path_str}]"
        );
        // Pixels from another page still make a picture: the capture stands, warning repeated.
        if let Some(warning) = chrome_use_warning(&call.output) {
            use std::fmt::Write as _;
            let _ = write!(
                output,
                "\n\n⚠ chrome-use warning: {} — the picture was still written; check it \
                 shows the page you meant",
                crate::chrome::contract::warning_text(&warning)
            );
        }
        Ok(ActionOutput {
            output,
            leftover_pipes: call.leftover_pipes,
        })
    }

    /// A path under the pinned temp root: a sanitized tab plus a nonce, so a model-supplied `tab`
    /// cannot traverse out.
    fn screenshot_output_path(tab: &str) -> anyhow::Result<PathBuf> {
        let dir = std::env::temp_dir().join("chrome-screenshots");
        std::fs::create_dir_all(&dir).with_context(|| {
            format!(
                "Failed to create chrome screenshot directory {}",
                dir.display()
            )
        })?;
        let slug = sanitize_filename_component(tab);
        let nonce = rand::random::<u64>();
        Ok(dir.join(format!("{slug}_{nonce:016x}.png")))
    }

    /// Attach local files to the page's file input — the input, a hidden one, its label, or a
    /// container. chrome-use's warning means an unconfirmed attach: a degraded SUCCESS, the files
    /// having reached the page.
    async fn upload(
        &self,
        selector: &str,
        files: &[String],
        tab: &str,
        workspace: &str,
    ) -> anyhow::Result<ActionOutput<String>> {
        if files.is_empty() {
            anyhow::bail!("Not delivered — no local files were named for the attach");
        }
        let mut resolved = Vec::with_capacity(files.len());
        for raw in files {
            resolved.push(
                crate::chrome::files::resolve_local_file(raw, Path::new(workspace))
                    .map_err(|reason| anyhow::anyhow!("Not delivered — {reason}"))?,
            );
        }
        let mut leftover_pipes = false;
        // Several files at a one-file input: the files module owns the verdict, and a probe that
        // cannot answer never refuses the attach.
        let mut unchecked = false;
        if let Some(probe) = one_file_probe(selector, resolved.len()) {
            match self.run_command(&["eval", &probe], tab, workspace).await {
                Ok(call) => {
                    leftover_pipes |= call.leftover_pipes;
                    match judge_one_file_target(selector, single_file_input(&call.output)) {
                        OneFileTarget::Refused(reason) => {
                            anyhow::bail!("Not delivered — {reason}");
                        }
                        OneFileTarget::Unjudged => unchecked = true,
                        OneFileTarget::Proceed => {}
                    }
                }
                Err(error) => {
                    debug!("upload one-file probe did not run: {error}");
                    unchecked = true;
                }
            }
        }
        let argv = upload_argv(selector, &resolved);
        let refs: Vec<&str> = argv.iter().map(String::as_str).collect();
        let call = match self.run_command(&refs, tab, workspace).await {
            Ok(call) => call,
            // A step the product's clock ended never learned what reached the page: delivery
            // unknown.
            Err(error) if Self::upload_delivery_unknown(&error) => {
                return Err(anyhow::anyhow!(
                    "Delivery is not confirmed — treat the files as not attached, and check the \
                     page before attaching them again: {error}"
                ));
            }
            // Any other failure may have streamed part of a file, so it never claims delivery.
            Err(error) => return Err(anyhow::anyhow!("Attach did not complete — {error}")),
        };
        leftover_pipes |= call.leftover_pipes;
        // Zero files uploaded is not delivery: the call fails, keeping counts and the browser's
        // words.
        if crate::chrome::files::upload_counts(&call.output).0 == Some(0) {
            return Err(anyhow::anyhow!(
                "Not delivered — {}",
                Self::upload_output(tab, selector, &resolved, &call.output, unchecked)
            ));
        }
        Ok(ActionOutput {
            output: Self::upload_output(tab, selector, &resolved, &call.output, unchecked),
            leftover_pipes,
        })
    }

    /// Delivery unknown: our own clock ended the step, or the health probe found the helper
    /// unreachable.
    fn upload_delivery_unknown(error: &anyhow::Error) -> bool {
        let text = error.to_string();
        text.contains(CLI_BOUND_EXCEEDED) || is_daemon_unavailable_error(&text)
    }

    /// chrome-use's counts, the absolute file each path came from, and its warning; a zero upload
    /// means nothing reached the page.
    fn upload_output(
        tab: &str,
        selector: &str,
        resolved: &[PathBuf],
        response: &ChromeResponse,
        unchecked: bool,
    ) -> String {
        use std::fmt::Write as _;
        let (uploaded, attached) = crate::chrome::files::upload_counts(response);
        let paths = resolved
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", ");
        // Never invent a count chrome-use did not state.
        let mut output = match uploaded {
            Some(0) => format!(
                "[Tab: {tab}] Nothing reached the page for \"{selector}\": {paths} — the browser \
                 side reported 0 of {} file(s) uploaded",
                resolved.len()
            ),
            Some(uploaded) => format!(
                "[Tab: {tab}] Delivered {uploaded} of {} file(s) to \"{selector}\": {paths}",
                resolved.len()
            ),
            None => format!(
                "[Tab: {tab}] Delivered the {} file(s) it was given for \"{selector}\": {paths}",
                resolved.len()
            ),
        };
        if let Some(warning) = chrome_use_warning(response) {
            let text = crate::chrome::contract::warning_text(&warning);
            if uploaded == Some(0) {
                let _ = write!(output, "\n\n⚠ chrome-use warning: {text}");
            } else {
                let _ = write!(
                    output,
                    "\n\n⚠ chrome-use warning: {text} — the files did reach the page, so this is \
                     not a failed attach; it is not a claim that the page's own validation \
                     accepted them"
                );
            }
        } else if let (Some(uploaded), Some(attached)) = (uploaded, attached) {
            // Only an upload that reached the page has a count to report.
            if uploaded > 0 {
                if attached == uploaded {
                    output.push_str(" — the file input still holds them");
                } else {
                    // The input disagrees with what was sent: report what it holds.
                    let _ = write!(output, " — the file input holds {attached} of them");
                }
            }
        }
        if unchecked {
            let _ = write!(
                output,
                "\n\nNote: {}",
                crate::chrome::files::unchecked_several_files_note()
            );
        }
        output
    }

    fn normalize_call(
        args: &Value,
    ) -> anyhow::Result<(String, ChromeAction, Option<String>, Vec<String>)> {
        let mut normalized_notes: Vec<String> = Vec::new();
        let (tab, tab_note) = Self::normalize_tab(args);
        if let Some(note) = tab_note {
            normalized_notes.push(note);
        }
        let action_value = args
            .get("action")
            .cloned()
            .ok_or_else(|| anyhow::anyhow!(corrective_action_error(args)))?;
        let profile = match args.get("profile") {
            None | Some(Value::Null) => None,
            // An empty name is a request like any other: the profile module refuses it and lists
            // the names.
            Some(Value::String(name)) => Some(name.trim().to_string()),
            Some(other) => anyhow::bail!(
                "Invalid chrome 'profile' argument: expected a profile name string, got {other}"
            ),
        };
        let (action_value, normalized_note) =
            normalize_action(action_value, args).map_err(|e| anyhow::anyhow!(e))?;
        // The schema puts `profile` beside `action`; nested in the action object it would be
        // dropped and the helper's own profile used.
        if action_value
            .as_object()
            .is_some_and(|map| map.values().any(|inner| inner.get("profile").is_some()))
        {
            anyhow::bail!(
                "Invalid chrome 'profile' placement: `profile` is a top-level argument, beside \
                 `action` and `tab`, not a field of the action. Pass it as \
                 {{\"action\": {{...}}, \"profile\": \"<name>\"}}."
            );
        }
        // The note names the reshaping, never the reshaped action: a `fill` carries text the owner
        // typed.
        normalized_notes.extend(normalized_note);

        let action: ChromeAction = serde_json::from_value(action_value.clone()).map_err(|e| {
            // Name the expected shape so the model can self-correct in one round-trip.
            let hint = match &action_value {
                Value::Object(map) if map.contains_key("find") => {
                    " 'find' requires 'by', 'value', and 'action' fields (use 'value' not 'name' for the locator text). Valid 'action' values: click, fill, hover, check, text (use 'text' param only for fill)".to_string()
                }
                _ => String::new(),
            };
            anyhow::anyhow!(
                "Invalid chrome action arguments{hint}. Expected action to be {EXPECTED_ACTION_SHAPE}. \
                 {TAB_ARG}. Serde error: {e}"
            )
        })?;

        Ok((tab, action, profile, normalized_notes))
    }

    fn validate_find(action: &ChromeAction) -> anyhow::Result<()> {
        if let ChromeAction::Find {
            by,
            action: find_action,
            name,
            exact,
            index,
            ..
        } = action
        {
            let valid = [
                "role",
                "text",
                "label",
                "placeholder",
                "alt",
                "title",
                "testid",
                "first",
                "last",
                "nth",
            ];
            if !valid.contains(&by.as_str()) {
                anyhow::bail!(
                    "Invalid 'find' locator type '{by}'. Must be one of: {}",
                    valid.join(", ")
                );
            }
            // mahbot's allowlist: a helper-side sub-action this tool does not model is refused
            // here.
            let valid_actions = ["click", "hover", "fill", "check", "text"];
            if !valid_actions.contains(&find_action.as_str()) {
                anyhow::bail!(
                    "Invalid 'find' action '{find_action}'. Must be one of: {}",
                    valid_actions.join(", ")
                );
            }
            if by == "nth" && index.is_none() {
                anyhow::bail!(
                    "'index' is required when 'by' is \"nth\". \
                     Provide the zero-based index of the element to select."
                );
            }
            // chrome-use's parser takes everything after the action as the fill value, so
            // `--name`/`--exact` would be eaten.
            if (name.is_some() || *exact == Some(true))
                && matches!(by.as_str(), "nth" | "first" | "last" | "testid")
            {
                anyhow::bail!(
                    "`name`/`exact` are not honored for the '{by}' locator — chrome-use's parser \
                     treats everything after the action as fill text, so they would be consumed \
                     as the fill value. Drop `name`/`exact` when using '{by}' (they only apply \
                     to role/text-style locators) and match by `value` instead."
                );
            }
        }
        Ok(())
    }

    /// Build the args, dispatch, and (for `Open`) the blank-navigation guard, the idle wait and the
    /// auto-snapshot; returns the RAW response, the snapshot text and the leftover fact.
    async fn run_action(
        &self,
        action: &ChromeAction,
        tab: &str,
        workspace: &str,
    ) -> anyhow::Result<ActionOutput<(ChromeResponse, String)>> {
        let cli_args = Self::build_args(action)?;
        let str_args: Vec<&str> = cli_args.iter().map(String::as_str).collect();
        let call = self.run_command(&str_args, tab, workspace).await?;
        let mut leftover_pipes = call.leftover_pipes;
        let response = call.output;

        // A navigation ending on `about:blank` or the error page never loaded — fail loudly.
        if let ChromeAction::Open { url } = action {
            self.bail_on_failed_navigation(tab, url, &response, workspace)
                .await?;
        }

        // After open, wait for network idle, then auto-snapshot so the LLM sees content at once.
        let snapshot = if matches!(action, ChromeAction::Open { .. }) {
            let wait_args = ["wait", "--load", "networkidle"];
            if let Ok(call) = self.run_command(&wait_args, tab, workspace).await {
                leftover_pipes |= call.leftover_pipes;
            }

            // An empty snapshot (canvas/PDF/SPA shells) falls back to visible text.
            let snap = self
                .run_command(&["snapshot", "-c"], tab, workspace)
                .await
                .ok()
                .and_then(|call| {
                    leftover_pipes |= call.leftover_pipes;
                    call.output.data.as_ref().and_then(extract_snapshot_text)
                })
                .unwrap_or_default();
            if snap.trim().is_empty() {
                self.get_inner_text("body", tab, workspace)
                    .await
                    .map(|out| {
                        leftover_pipes |= out.leftover_pipes;
                        out.output
                    })
                    .unwrap_or_default()
            } else {
                snap
            }
        } else {
            String::new()
        };

        Ok(ActionOutput {
            output: (response, snapshot),
            leftover_pipes,
        })
    }

    fn format_action_output(
        action: &ChromeAction,
        tab: &str,
        response: ChromeResponse,
        snapshot: &str,
    ) -> String {
        use std::fmt::Write as _;
        // This shared path renders the text-input warnings only; `upload` and `screenshot` carry
        // their own.
        let warning = if matches!(
            action,
            ChromeAction::Fill { .. } | ChromeAction::Type { .. } | ChromeAction::Press { .. }
        ) {
            chrome_use_warning(&response)
        } else {
            None
        };
        let output = match response.data {
            Some(data) => match action {
                ChromeAction::Snapshot { .. } | ChromeAction::GetText { .. } => {
                    extract_snapshot_text(&data)
                        .or_else(|| serde_json::to_string_pretty(&data).ok())
                        .unwrap_or_default()
                }
                ChromeAction::Open { .. } => {
                    let mut s = format!(
                        "Opened {}",
                        data.get("url").and_then(|v| v.as_str()).unwrap_or("?")
                    );
                    if snapshot.trim().is_empty() {
                        s.push_str("\n\n(no page content captured)");
                    } else {
                        let _ = write!(s, "\n\n--- Page content ---\n{snapshot}");
                    }
                    s
                }
                ChromeAction::GetUrl { .. } => data
                    .get("url")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                ChromeAction::Eval { .. } => data.get("result").map_or_else(
                    || serde_json::to_string_pretty(&data).unwrap_or_else(|_| data.to_string()),
                    |v| v.as_str().map_or_else(|| v.to_string(), str::to_string),
                ),
                ChromeAction::Wait { .. } => "wait complete".to_string(),
                ChromeAction::Expect { .. } => match expect_outcome(&data) {
                    Some(outcome) if outcome.pass => "expect: PASS (condition holds)".to_string(),
                    Some(outcome) => {
                        let actual = outcome.actual.map_or("n/a".to_string(), |v| v.to_string());
                        let mut s = format!(
                            "expect: FAIL — condition did not hold (timed out: {}); actual: {actual}",
                            outcome.timed_out
                        );
                        if outcome.timed_out {
                            s.push_str(EXPECT_TIMEOUT_NOTE);
                        }
                        s
                    }
                    None => {
                        serde_json::to_string_pretty(&data).unwrap_or_else(|_| data.to_string())
                    }
                },
                _ => serde_json::to_string_pretty(&data).unwrap_or_else(|_| data.to_string()),
            },
            None => String::new(),
        };

        let mut output = if output.is_empty() {
            format!("[Tab: {tab}] (no output)")
        } else {
            format!("[Tab: {tab}] {output}")
        };

        if let Some(warning) = warning {
            let _ = write!(
                output,
                "\n\n⚠ chrome-use warning: {} — treat the action as NOT applied and choose another approach",
                crate::chrome::contract::warning_text(&warning)
            );
        }

        output
    }

    /// Accept the model-facing extract schema: an object or a string holding JSON (models
    /// double-encode) — an optional `"rows"` selector and a `"fields"` object, synthesized when
    /// absent. Array-shaped objects are rejected.
    fn normalize_extract_schema(schema: &Value) -> anyhow::Result<(Value, Option<String>)> {
        let parsed = match schema {
            Value::Object(_) => schema.clone(),
            Value::String(s) => serde_json::from_str::<Value>(s).map_err(|_| {
                anyhow::anyhow!(
                    "extract schema string is not valid JSON — pass the schema as a JSON object"
                )
            })?,
            _ => anyhow::bail!(
                "extract schema must be a JSON object with a \"fields\" object (field name → CSS selector)"
            ),
        };
        let Some(map) = parsed.as_object() else {
            anyhow::bail!(
                "extract schema must be a JSON object with a \"fields\" object (field name → CSS selector)"
            )
        };
        let field_shape = "field name → CSS selector string or {sel, get, all} object";
        if let Some(rows) = map.get("rows") {
            anyhow::ensure!(
                rows.is_string(),
                "extract schema \"rows\" must be a CSS selector string"
            );
        }
        let (out, note) = if let Some(fields) = map.get("fields") {
            anyhow::ensure!(
                fields.is_object(),
                "extract schema \"fields\" must be an object ({field_shape})"
            );
            (parsed, None)
        } else {
            let mut fields = serde_json::Map::new();
            for (k, v) in map.iter().filter(|(k, _)| k.as_str() != "rows") {
                anyhow::ensure!(
                    v.is_string() || v.is_object(),
                    "extract schema field '{k}' must be a {field_shape} — \
                     chrome-use requires a \"fields\" object"
                );
                fields.insert(k.clone(), v.clone());
            }
            let mut out = serde_json::Map::new();
            if let Some(r) = map.get("rows") {
                out.insert("rows".into(), r.clone());
            }
            out.insert("fields".into(), Value::Object(fields));
            (
                Value::Object(out),
                Some(
                    "flat extract schema normalized: field keys moved under \"fields\" \
                     (chrome-use requires a fields object)"
                        .to_string(),
                ),
            )
        };
        // Validate getters once on the normalized schema, so a bad one is rejected instead of
        // silently falling back.
        validate_extract_getters(&out).map_err(anyhow::Error::msg)?;
        Ok((out, note))
    }

    /// Schema-driven extraction with the honest-empty gate: a rows selector matching 0 elements
    /// reports the empty region without chrome-use's phantom-row extract. `limit` is mahbot-side
    /// filtering; `total` stays honest.
    async fn run_extract(
        &self,
        schema: &Value,
        limit: Option<usize>,
        tab: &str,
        workspace: &str,
    ) -> anyhow::Result<ActionOutput<String>> {
        let mut leftover_pipes = false;
        let rows_sel = schema.get("rows").and_then(Value::as_str);
        if let Some(sel) = rows_sel {
            let js = count_eval_js(sel);
            let call = self.run_command(&["eval", &js], tab, workspace).await?;
            leftover_pipes |= call.leftover_pipes;
            let count = eval_count(&call.output).ok_or_else(|| {
                anyhow::anyhow!(
                    "count eval for the rows selector '{sel}' returned a non-numeric result"
                )
            });
            match extract_gate(count) {
                ExtractGate::Empty => {
                    return Ok(ActionOutput {
                        output: serde_json::to_string_pretty(&extract_output(
                            &Value::Array(vec![]),
                            limit,
                        ))
                        .context("serialize extract output")?,
                        leftover_pipes,
                    });
                }
                ExtractGate::Proceed => {}
                ExtractGate::Fail(e) => return Err(e),
            }
        }
        let schema_str = serde_json::to_string(schema)?;
        let call = self
            .run_command(&["extract", "--schema", &schema_str], tab, workspace)
            .await?;
        leftover_pipes |= call.leftover_pipes;
        let Some(data) = call.output.data.as_ref() else {
            anyhow::bail!("extract returned no data");
        };
        Ok(ActionOutput {
            output: serde_json::to_string_pretty(&extract_output(data, limit))
                .context("serialize extract output")?,
            leftover_pipes,
        })
    }
}

// Reduce a name to a single safe filename component (ASCII alphanumerics, `-`, `_`), so a
// model-supplied value (e.g. a chrome `tab`) can never inject separators or `..` into a tool path.

fn sanitize_filename_component(name: &str) -> String {
    let mut out: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if out.is_empty() {
        out.push_str("default");
    }
    if out.len() > 40 {
        out.truncate(40);
    }
    out
}

/// Outcome of parsing one chrome-use CLI output ([`parse_run_output`]).
#[derive(Debug)]
enum ParsedRun {
    Ok(ChromeResponse),
    /// Failure envelope: raw error text, code, retryable flag.
    Failed {
        error: String,
        code: Option<String>,
        retryable: Option<bool>,
    },
    Unparseable,
}

/// Parse one chrome-use CLI output. `expect` is the one action whose `--json` envelope can succeed
/// on a non-zero exit (verdict in `data.pass`), so envelope-success is trusted there and nowhere
/// else. `truncated` names a product cut-off rather than malformed output, and the tolerant parse
/// ignores trailing bytes a leftover wrote. Pure so tests pin it.
fn parse_run_output(
    action: Option<&str>,
    truncated: bool,
    status_success: bool,
    stdout: &str,
    stderr: &str,
) -> ParsedRun {
    let parsed: Option<ChromeResponse> = parse_first::<ChromeResponse>(stdout.as_bytes());
    let Some(resp) = parsed else {
        return if status_success || truncated {
            ParsedRun::Unparseable
        } else {
            ParsedRun::Failed {
                error: stderr.trim().to_string(),
                code: None,
                retryable: None,
            }
        };
    };
    if resp.is_success() && (status_success || action == Some("expect")) {
        return ParsedRun::Ok(resp);
    }
    // The unusable success-on-non-zero-exit combination for non-expect actions.
    ParsedRun::Failed {
        error: resp.error.unwrap_or_default(),
        code: resp.code,
        retryable: resp.retryable,
    }
}

/// chrome-use's own answer already says to re-check with `get url`/`snapshot` and recommends a flag
/// this tool lacks; the agent gets the wait it can make.
fn enhance_chrome_error(msg: String) -> String {
    let lower = msg.to_ascii_lowercase();
    if lower.contains("unknown ref")
        || lower.contains("node with given id does not belong to the document")
    {
        format!(
            "{msg}. Hint: refs become stale after any navigation or DOM change. \
             Take a fresh snapshot before using refs again."
        )
    } else if lower.contains("navigation_incomplete") {
        format!(
            "{msg}. Hint: this tool has no `--wait-until` — wait for what you need with `wait` \
             (`url`, `text` or a CSS selector) or `expect` rather than opening the URL again."
        )
    } else {
        msg
    }
}

/// Append the retry hint when chrome-use marked the error `retryable`.
fn with_retry_hint(error: String, retryable: Option<bool>) -> String {
    if retryable == Some(true) {
        format!("{error} (chrome-use marked this error retryable — a retry may succeed)")
    } else {
        error
    }
}

// Known chrome action names (must match `ChromeAction` serde names).

const KNOWN_ACTIONS: &[&str] = &[
    "open",
    "snapshot",
    "click",
    "get_text",
    "get_inner_text",
    "get_innertext",
    "innertext",
    "get_url",
    "press",
    "fill",
    "type",
    "eval",
    "find",
    "screenshot",
    "upload",
    "wait",
    "expect",
    "extract",
];

const EXPECTED_ACTION_SHAPE: &str = "one of: {\"open\":{\"url\":\"https://...\"}}, \
    {\"snapshot\":{\"interactive_only\":bool,\"compact\":bool,\"depth\":int}}, \
    {\"click\":{\"selector\":\"...\"}}, {\"get_text\":{\"selector\":\"...\"}}, \
    {\"get_innertext\":{\"selector\":\"...\"}}, {\"get_url\":{}}, \
    {\"press\":{\"key\":\"...\",\"selector\":\"...\"}}, \
    {\"fill\":{\"selector\":\"...\",\"text\":\"...\"}}, \
    {\"type\":{\"selector\":\"...\",\"text\":\"...\",\"key_events\":bool}}, \
    {\"eval\":{\"js\":\"...\"}}, \
    {\"find\":{\"by\":\"text|role|label|placeholder|alt|title|testid|first|last|nth\",\
    \"value\":\"...\",\"action\":\"click|fill|hover|check|text\"}}, \
    {\"screenshot\":{}}, {\"upload\":{\"selector\":\"...\",\"files\":[\"...\"]}}, \
    {\"wait\":{\"selector\":\"...\"}}, \
    {\"expect\":{\"condition\":\"visible|hidden|present|count|text|value|attr|url\",\
    \"selector\":\"...\",\"count\":int,\"op\":\"==\",\"predicate\":\"equals|contains|matches\",\"name\":\"...\",\"expected\":\"...\"}}, \
    {\"extract\":{\"schema\":{...},\"limit\":int}}";

/// The one statement of what `tab` is: optional; empty or missing means the default page.
const TAB_ARG: &str = "`tab` names the page in this run's session; omit it for the default page";

/// The schema's line for `profile`: the reference (`src/prompt/reference/chrome.md`) carries the
/// names and refusals.
const PROFILE_ARG: &str = "`profile` pins this tab to one Chrome profile";

fn corrective_action_error(received: &Value) -> String {
    format!(
        "Invalid chrome action arguments. Expected action to be {EXPECTED_ACTION_SHAPE}. {TAB_ARG}. \
         Received: {received}"
    )
}

/// Normalize a model-supplied `action` into the canonical `{"variant": {...}}` form, with a note
/// for any recoverable correction.
fn normalize_action(action: Value, args: &Value) -> Result<(Value, Option<String>), String> {
    match action {
        Value::Object(map) if map.len() == 1 => {
            let (name, inner) = map.into_iter().next().expect("len == 1");
            if !KNOWN_ACTIONS.contains(&name.as_str()) {
                return Err(corrective_action_error(&json!({name: inner})));
            }
            match inner {
                Value::String(s) if name == "open" => Ok((
                    json!({"open": {"url": s}}),
                    Some("bare-string value for open action treated as url".to_string()),
                )),
                Value::Object(o) => {
                    require_find_action(&name, &o)?;
                    Ok((json!({name: o}), None))
                }
                _ => Err(corrective_action_error(&json!({name: inner}))),
            }
        }
        Value::String(s) => {
            let s = s.trim();
            if s.starts_with('{') {
                return parse_embedded_json(s, args, "stringified JSON");
            }
            if let Some(inner) = s.strip_circumfix("<![CDATA[", "]]>") {
                return parse_embedded_json(inner.trim(), args, "CDATA-wrapped JSON");
            }
            // XML-wrapped action (exact observed patterns only).
            if s.starts_with('<') {
                if let Some((v, note)) = parse_xml_action(s) {
                    return Ok((v, Some(note.to_string())));
                }
                return Err(corrective_action_error(&Value::String(s.to_string())));
            }
            if is_http_url(s) {
                return Ok((
                    json!({"open": {"url": s}}),
                    Some("bare URL treated as open action".to_string()),
                ));
            }
            if KNOWN_ACTIONS.contains(&s) {
                return build_action_from_siblings(s, args);
            }
            Err(corrective_action_error(&Value::String(s.to_string())))
        }
        other => Err(corrective_action_error(&other)),
    }
}

fn parse_embedded_json(
    s: &str,
    args: &Value,
    wrapper: &str,
) -> Result<(Value, Option<String>), String> {
    let parsed: Value = serde_json::from_str(s)
        .map_err(|_| corrective_action_error(&Value::String(s.to_string())))?;
    let (normalized, note) = normalize_action(parsed, args)?;
    Ok((
        normalized,
        Some(match note {
            Some(inner) => format!("{wrapper} action; {inner}"),
            None => format!("{wrapper} action parsed"),
        }),
    ))
}

/// A `find` without its own `action` is refused: click vs fill vs text would be a side-effecting
/// guess.
fn require_find_action(name: &str, o: &serde_json::Map<String, Value>) -> Result<(), String> {
    if name == "find" && !o.contains_key("action") {
        return Err(corrective_action_error(&json!({name: o})));
    }
    Ok(())
}

fn build_action_from_siblings(name: &str, args: &Value) -> Result<(Value, Option<String>), String> {
    let Some(obj) = args.as_object() else {
        return Err(corrective_action_error(args));
    };
    let mut siblings = serde_json::Map::new();
    for (k, v) in obj {
        if k == "action" || k == "tab" || k == "profile" {
            continue;
        }
        siblings.insert(k.clone(), v.clone());
    }

    if let Some(payload) = siblings.remove(name) {
        let note = format!("sibling '{name}' object used as action payload");
        match payload {
            Value::Object(o) => {
                require_find_action(name, &o)?;
                Ok((json!({name: o}), Some(note)))
            }
            Value::String(s) if name == "open" => Ok((json!({"open": {"url": s}}), Some(note))),
            Value::String(s) if name == "find" => {
                let parsed: Value = serde_json::from_str(&s)
                    .map_err(|_| corrective_action_error(&Value::String(s.clone())))?;
                let Value::Object(o) = parsed else {
                    return Err(corrective_action_error(&Value::String(s)));
                };
                require_find_action(name, &o)?;
                Ok((json!({"find": o}), Some(note)))
            }
            _ => Err(corrective_action_error(&Value::Object(siblings))),
        }
    } else {
        match name {
            "open" => {
                let url = siblings
                    .remove("url")
                    .ok_or_else(|| corrective_action_error(&Value::Object(siblings.clone())))?;
                Ok((
                    json!({"open": {"url": url}}),
                    Some("flattened 'url' wrapped into open action".to_string()),
                ))
            }
            "find" => {
                if !siblings.contains_key("action") {
                    return Err(corrective_action_error(&Value::Object(siblings)));
                }
                Ok((
                    json!({"find": siblings}),
                    Some("flattened find fields wrapped into find action".to_string()),
                ))
            }
            _ => Ok((
                json!({name: siblings}),
                Some(format!("flattened fields wrapped into {name} action")),
            )),
        }
    }
}

/// The XML-wrapped shapes observed in production.
fn parse_xml_action(s: &str) -> Option<(Value, &'static str)> {
    let s = s.trim();
    // `<open><url>URL</url></open>` or `<open>URL</open>`, whitespace tolerated, stray `</action>`
    // too.
    let s = s.strip_suffix("</action>").map_or(s, str::trim);
    if let Some(inner) = s.strip_circumfix("<open>", "</open>") {
        let inner = inner.trim();
        if inner.is_empty() {
            return None; // <open></open> — open requires a url.
        }
        if let Some(url) = inner.strip_circumfix("<url>", "</url>") {
            return Some((
                json!({"open": {"url": url.trim()}}),
                "XML <open><url>…</url></open>",
            ));
        }
        return Some((json!({"open": {"url": inner}}), "XML <open>URL</open>"));
    }
    if let Some(inner) = s.strip_circumfix("<find>", "</find>") {
        let mut fields = serde_json::Map::new();
        for (tag, key) in [
            ("by", "by"),
            ("value", "value"),
            ("action", "action"),
            ("text", "text"),
            ("name", "name"),
            ("exact", "exact"),
            ("index", "index"),
        ] {
            if let Some(v) = extract_xml_field(inner, tag) {
                fields.insert(key.to_string(), json!(v));
            }
        }
        // exact/index arrive as XML text ("true", "3") — decode them to the JSON types serde
        // expects.
        if let Some(v) = fields
            .get("exact")
            .and_then(|v| v.as_str())
            .and_then(|v| v.parse::<bool>().ok())
        {
            fields.insert("exact".to_string(), json!(v));
        }
        if let Some(v) = fields
            .get("index")
            .and_then(|v| v.as_str())
            .and_then(|v| v.parse::<u32>().ok())
        {
            fields.insert("index".to_string(), json!(v));
        }
        if !fields.is_empty() {
            return Some((json!({"find": fields}), "XML <find>…</find>"));
        }
    }
    // Mangled `<parameter name="open" ...>` serializations observed in production.
    if let Some(rest) = s.strip_prefix("<parameter name=\"open\"") {
        let content = rest.split_once('>').map_or(rest, |(_, r)| r).trim();
        if content.starts_with('{') {
            if let Ok(parsed) = serde_json::from_str::<Value>(content) {
                return Some((
                    json!({"open": parsed}),
                    "XML <parameter name=\"open\"> JSON",
                ));
            }
        } else if let Some(url) = content
            .strip_prefix("<parameter name=\"url\"")
            .and_then(|r| r.split_once('>').map(|(_, r)| r))
        {
            let url = url.trim().trim_end_matches("</parameter>").trim();
            if !url.is_empty() {
                return Some((
                    json!({"open": {"url": url}}),
                    "XML <parameter name=\"open\"> URL",
                ));
            }
        } else if !content.is_empty() {
            return Some((
                json!({"open": {"url": content}}),
                "XML <parameter name=\"open\"> URL",
            ));
        }
    }
    None
}

fn extract_xml_field(inner: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = inner.find(&open)? + open.len();
    let end = inner[start..].find(&close)? + start;
    let v = inner[start..end].trim();
    if v.is_empty() {
        None
    } else {
        Some(v.to_string())
    }
}

fn inner_text_eval_js(selector: &str) -> String {
    let escaped = escape_js_single_quoted(selector);
    format!(
        "(() => {{ const el = document.querySelector('{escaped}'); return el ? el.innerText : ''; }})()"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn call_clocks_declare_the_verb_clock_and_kill_above_it() {
        // The kill's arithmetic has ONE home ([`crate::chrome::clocks`]); these pin WHICH clock
        // each verb declares.
        let call_clocks = ChromeTool::call_clocks;
        assert_eq!(
            call_clocks(&["wait", "--load", "networkidle"]),
            crate::chrome::clocks(Some(ChromeTool::WAIT_DEADLINE), CliRecovery::Allowed)
        );
        assert_eq!(
            call_clocks(&["expect", "visible", "#x"]),
            crate::chrome::clocks(Some(ChromeTool::EXPECT_DEADLINE), CliRecovery::Allowed)
        );
        // Every other verb has no command-level deadline, so mahbot's declared clock IS its clock.
        for args in [
            &["open", "https://example.com"][..],
            &["click", "@e1"][..],
            &["eval", "1+1"][..],
            &["snapshot", "-c"][..],
            &["extract", "--schema", "{}"][..],
        ] {
            assert_eq!(
                call_clocks(args),
                crate::chrome::clocks(None, CliRecovery::Allowed),
                "args: {args:?}"
            );
        }
    }

    fn assert_rejects(action: serde_json::Value, args: &serde_json::Value) {
        let err = normalize_action(action, args).unwrap_err();
        assert!(
            err.contains("Expected action to be"),
            "expected corrective shape error, got: {err}"
        );
    }

    struct NormalizedActionCase {
        name: &'static str,
        action: serde_json::Value,
        args: serde_json::Value,
        expected: serde_json::Value,
    }

    fn check_normalized_actions(cases: &[NormalizedActionCase]) {
        for case in cases {
            let (normalized, note) = normalize_action(case.action.clone(), &case.args)
                .unwrap_or_else(|e| {
                    panic!("{}: expected normalization to succeed, got: {e}", case.name)
                });
            assert_eq!(
                normalized, case.expected,
                "{}: normalized action mismatch",
                case.name
            );
            assert!(
                note.is_some(),
                "{}: recoverable shape should report a normalization note",
                case.name
            );
        }
    }

    #[test]
    fn normalize_reads_the_profile_top_level() {
        let (_, _, profile, _) = ChromeTool::normalize_call(&json!({
            "action": "open",
            "url": "https://example.com",
            "profile": "Profile 8"
        }))
        .expect("top-level profile");
        assert_eq!(profile.as_deref(), Some("Profile 8"));

        let (_, _, profile, _) =
            ChromeTool::normalize_call(&json!({"action": "open", "url": "https://example.com"}))
                .expect("no profile");
        assert_eq!(profile, None);

        // An empty name is refused by the profile module, which lists the names.
        let (_, _, profile, _) = ChromeTool::normalize_call(&json!({
            "action": "open",
            "url": "https://example.com",
            "profile": ""
        }))
        .expect("an empty profile is carried to the resolver");
        assert_eq!(profile.as_deref(), Some(""));

        let error = ChromeTool::normalize_call(&json!({
            "action": "open",
            "url": "https://example.com",
            "profile": 8
        }))
        .expect_err("a non-string profile is refused");
        assert!(error.to_string().contains("profile"), "{error}");

        // Nested in the action object it would be dropped, and the helper's own profile used.
        let error = ChromeTool::normalize_call(&json!({
            "action": {"open": {"url": "https://example.com", "profile": "Profile 8"}}
        }))
        .expect_err("a nested profile is refused");
        assert!(error.to_string().contains("top-level argument"), "{error}");
    }

    #[test]
    fn normalize_accepts_json_action_shapes() {
        check_normalized_actions(&[
            NormalizedActionCase {
                name: "flat open with a url sibling",
                action: json!("open"),
                args: json!({"action":"open","url":"https://example.com","tab":"t"}),
                expected: json!({"open":{"url":"https://example.com"}}),
            },
            NormalizedActionCase {
                name: "flat open with a nested open",
                action: json!("open"),
                args: json!({"action":"open","open":{"url":"https://example.com"},"tab":"t"}),
                expected: json!({"open":{"url":"https://example.com"}}),
            },
            NormalizedActionCase {
                name: "flat open with a url string under open",
                action: json!("open"),
                args: json!({"action":"open","open":"https://example.com","tab":"t"}),
                expected: json!({"open":{"url":"https://example.com"}}),
            },
            NormalizedActionCase {
                name: "snapshot with no args",
                action: json!("snapshot"),
                args: json!({"action":"snapshot","tab":"t"}),
                expected: json!({"snapshot":{}}),
            },
            NormalizedActionCase {
                name: "get_text with a flattened selector",
                action: json!("get_text"),
                args: json!({"action":"get_text","selector":"body","tab":"t"}),
                expected: json!({"get_text":{"selector":"body"}}),
            },
            NormalizedActionCase {
                name: "stringified json action",
                action: json!("{\"open\": {\"url\": \"https://example.com\"}}"),
                args: json!({"action":"{\"open\": {\"url\": \"https://example.com\"}}","tab":"t"}),
                expected: json!({"open":{"url":"https://example.com"}}),
            },
            NormalizedActionCase {
                name: "cdata-wrapped json action",
                action: json!("<![CDATA[{\"open\": {\"url\": \"https://example.com\"}}]]>"),
                args: json!({"action":"<![CDATA[{\"open\": {\"url\": \"https://example.com\"}}]]>","tab":"t"}),
                expected: json!({"open":{"url":"https://example.com"}}),
            },
            NormalizedActionCase {
                name: "bare open value",
                action: json!({"open":"https://example.com"}),
                args: json!({"action":{"open":"https://example.com"},"tab":"t"}),
                expected: json!({"open":{"url":"https://example.com"}}),
            },
            NormalizedActionCase {
                name: "bare url string as the whole action",
                action: json!("https://example.com"),
                args: json!({"action":"https://example.com","tab":"t"}),
                expected: json!({"open":{"url":"https://example.com"}}),
            },
        ]);
    }

    #[test]
    fn missing_or_empty_tab_defaults_to_logical_default() {
        // Missing tab → the stable logical default, reported as a note. (Per-run uniqueness:
        // session_resolution_namespaces_per_agent_run.)
        let (tab, note) =
            ChromeTool::normalize_tab(&json!({"action":{"open":{"url":"https://example.com"}}}));
        assert_eq!(tab, DEFAULT_TAB);
        assert!(note.is_some(), "defaulting should be reported as a note");
        let (tab2, note) =
            ChromeTool::normalize_tab(&json!({"tab":"","action":{"open":{"url":"x"}}}));
        assert_eq!(tab, tab2);
        assert!(note.is_some());
        let (tab, note) =
            ChromeTool::normalize_tab(&json!({"tab":"docs","action":{"open":{"url":"x"}}}));
        assert_eq!(tab, "docs");
        assert!(note.is_none());
    }

    /// A caller with no run opens its sessions under an ephemeral namespace the product sweeps.
    #[test]
    fn an_ephemeral_tracker_owns_sweepable_sessions() {
        let tracker = ChromeRunSessions::ephemeral();
        assert!(tracker.ephemeral);
        let session = ChromeTool::new(std::sync::Arc::clone(&tracker)).resolve_session(DEFAULT_TAB);
        assert!(
            crate::tools::chrome_daemon::is_mahbot_session_name(&session),
            "an ephemeral session must be one the orphan sweep reclaims: {session}"
        );
        tracker.track(&session);
        assert!(
            crate::chrome::cli_sessions::recorded_names().contains(&session),
            "an ephemeral session is recorded while in use, so a sweep cannot close it mid-read"
        );
        assert_eq!(tracker.take_names(), vec![session.clone()]);
        assert!(
            tracker.snapshot().is_empty(),
            "a stopped tracker holds no name"
        );
        crate::chrome::cli_sessions::forget(&session);
        assert!(!ChromeRunSessions::for_run("test-ephemeral").ephemeral);
    }

    #[test]
    fn session_resolution_namespaces_per_agent_run() {
        let a = ChromeTool::new(ChromeRunSessions::for_run("run-a"));
        let b = ChromeTool::new(ChromeRunSessions::for_run("run-b"));
        for tab in [DEFAULT_TAB, "docs"] {
            let (sa, sb) = (a.resolve_session(tab), b.resolve_session(tab));
            assert_ne!(sa, sb, "each run needs its own session for tab {tab}");
            assert!(sa.starts_with(AGENT_TAB_PREFIX) && sb.starts_with(AGENT_TAB_PREFIX));
            assert!(sa.ends_with(tab) && sb.ends_with(tab));
        }
        // A pure function of the run's agent id, so a re-derived run re-attaches.
        let resumed = ChromeTool::new(ChromeRunSessions::for_run("run-a"));
        assert_eq!(resumed.resolve_session("docs"), a.resolve_session("docs"));
        let physical = a.resolve_session("docs");
        assert_eq!(a.resolve_session(&physical), physical);
        // Another run's physical name still lands in THIS run's namespace.
        let other_physical = b.resolve_session("docs");
        assert_ne!(a.resolve_session(&other_physical), other_physical);
        assert_eq!(
            ChromeTool::default().resolve_session("link-enricher-3"),
            "link-enricher-3"
        );
        let s = a.resolve_session("my tab/../x");
        assert!(
            s.chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_'),
            "physical session must be charset-safe, got {s}"
        );
        // Distinct logical names never collapse into one session.
        assert_ne!(a.resolve_session("a b"), a.resolve_session("a/b"));
        assert_eq!(session_namespace(&physical), run_session_namespace("run-a"));
        assert_eq!(session_namespace("link-enricher-3"), "link-enricher-3");
    }

    #[test]
    fn agent_sessions_are_never_orphan_swept() {
        let tool = ChromeTool::new(ChromeRunSessions::for_run("run-namespace"));
        for tab in [DEFAULT_TAB, "docs"] {
            assert!(!crate::tools::chrome_daemon::is_mahbot_session_name(
                &tool.resolve_session(tab)
            ));
        }
    }

    #[test]
    fn normalize_rejects_unrecoverable_shapes() {
        assert_rejects(json!(null), &json!({}));
        assert_rejects(
            json!({"expand":15}),
            &json!({"action":{"expand":15},"tab":"t"}),
        );
        assert_rejects(
            json!({"__raw":"{\"open\":{...}}"}),
            &json!({"action":{"__raw":"x"},"tab":"t"}),
        );
        assert_rejects(json!("navigate"), &json!({"action":"navigate","tab":"t"}));
        assert_rejects(
            json!({"find":{"by":"text","value":"x"}}),
            &json!({"action":{"find":{"by":"text","value":"x"}},"tab":"t"}),
        );
        assert_rejects(json!("open"), &json!({"action":"open","tab":"t"}));
    }

    #[tokio::test]
    async fn fail_fast_returns_guidance_without_retrying() {
        let _guard = crate::tools::chrome_daemon::with_health_test_lock().await;
        // Pristine start (a sibling health test may have left a Down fixture).
        crate::tools::chrome_daemon::reset_health();
        // An orphaned-tab error fails fast and does NOT mark the daemon unhealthy: the relay is up.
        let err = ChromeTool::fail_fast_if_daemon_down(
            "Auto-launch failed: Could not drive your Chrome through the ab-connect extension. \
             The tab this session was driving can no longer be resolved (it was closed, or a \
             flaky relay dropped it)",
            Some("browser_not_launched"),
            "agent-tab-x-default",
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("the product closes a session's tabs itself"),
            "expected the tabs left to the product, got: {err}"
        );
        assert!(crate::tools::chrome_daemon::is_advertised());
        let err = ChromeTool::fail_fast_if_daemon_down(
            "Failed to read: Resource temporarily unavailable (os error 35) (after 5 retries - daemon may be busy or unresponsive)",
            None,
            "agent-tab-x-default",
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("chrome daemon is down"),
            "expected guidance message, got: {err}"
        );
        assert!(!crate::tools::chrome_daemon::is_advertised());
        let err = ChromeTool::fail_fast_if_daemon_down(
            "chrome-use error: browser not launched",
            Some("browser_not_launched"),
            "agent-tab-x-default",
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("chrome daemon is down"),
            "expected guidance message, got: {err}"
        );
        // Site-level `connection_failed` errors stay truthful navigation failures and leave the
        // daemon healthy.
        assert!(
            ChromeTool::fail_fast_if_daemon_down(
                "chrome-use error: Navigation failed: net::ERR_CONNECTION_REFUSED",
                Some("connection_failed"),
                "agent-tab-x-default",
            )
            .await
            .is_ok()
        );
        assert!(
            ChromeTool::fail_fast_if_daemon_down(
                "chrome-use error: Element not found",
                None,
                "agent-tab-x-default",
            )
            .await
            .is_ok()
        );
        assert!(
            ChromeTool::fail_fast_if_daemon_down(
                "chrome-use error: timed out",
                Some("timeout"),
                "agent-tab-x-default",
            )
            .await
            .is_ok()
        );
        // Restore the global health singleton so later tests don't inherit a hidden chrome tool.
        crate::tools::chrome_daemon::reset_health();
    }

    /// Direct pin of the classification: a failed assertion arrives as `success:true`, exit 1.
    #[test]
    fn parse_run_output_pins_envelope_over_exit_code() {
        let body = json!({"success": true, "data": {"pass": false, "actual": 3, "timedOut": true}});
        let resp = match parse_run_output(Some("expect"), false, false, &body.to_string(), "") {
            ParsedRun::Ok(resp) => resp,
            other => panic!("expected Ok, got {other:?}"),
        };
        let outcome = expect_outcome(resp.data.as_ref().expect("data present")).expect("verdict");
        assert!(!outcome.pass && outcome.timed_out);
        assert_eq!(outcome.actual, Some(json!(3)));

        assert!(matches!(
            parse_run_output(Some("open"), false, false, &body.to_string(), ""),
            ParsedRun::Failed { .. }
        ));

        let err_body = json!({"success": false, "error": "Browser not launched", "code": "browser_not_launched"});
        match parse_run_output(Some("expect"), false, false, &err_body.to_string(), "") {
            ParsedRun::Failed { error, code, .. } => {
                assert_eq!(error, "Browser not launched");
                assert_eq!(code.as_deref(), Some("browser_not_launched"));
            }
            other => panic!("expected Failed, got {other:?}"),
        }

        assert!(matches!(
            parse_run_output(None, false, true, "garbage", ""),
            ParsedRun::Unparseable
        ));
        match parse_run_output(None, false, false, "garbage", "relay is down\n") {
            ParsedRun::Failed {
                error,
                code,
                retryable,
            } => {
                assert_eq!(error, "relay is down");
                assert!(code.is_none() && retryable.is_none());
            }
            other => panic!("expected Failed, got {other:?}"),
        }

        // Trailing bytes a leftover wrote after the envelope are ignored.
        let with_leftover = format!(
            "{}\nsomeone the command left behind is still writing\n",
            json!({"ok": true, "data": {"text": "hi"}})
        );
        assert!(matches!(
            parse_run_output(None, false, true, &with_leftover, ""),
            ParsedRun::Ok(_)
        ));

        // An answer cut off at the cap names itself whatever the exit status.
        assert!(matches!(
            parse_run_output(None, true, false, "garbage", "relay is down\n"),
            ParsedRun::Unparseable
        ));

        assert!(matches!(
            parse_run_output(
                Some("open"),
                false,
                true,
                &json!({"success": true}).to_string(),
                ""
            ),
            ParsedRun::Ok(_)
        ));
    }

    #[test]
    #[expect(clippy::case_sensitive_file_extension_comparisons)] // the tool itself always emits a lowercase .png name
    fn screenshot_output_path_is_safe_and_unique() {
        // A hostile tab name must not escape the temp dir.
        let p = ChromeTool::screenshot_output_path("../../etc/cron.d").unwrap();
        let file_name = p.file_name().unwrap().to_string_lossy().into_owned();
        assert!(!file_name.contains('/') && !file_name.contains('\\'));
        assert!(file_name.ends_with(".png"));
        let p2 = ChromeTool::screenshot_output_path("default").unwrap();
        assert_ne!(p, p2);
    }

    #[tokio::test]
    async fn image_payload_attaches_chrome_screenshot() {
        let img = image::RgbaImage::from_pixel(2, 2, image::Rgba([255, 0, 0, 255]));
        let dir = std::env::temp_dir().join("mahbot-chrome-test");
        std::fs::create_dir_all(&dir).unwrap();
        let png_path = dir.join("shot.png");
        let mut buf = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
            .unwrap();
        std::fs::write(&png_path, &buf).unwrap();

        let tool = ChromeTool::default();
        *tool.last_screenshot.lock().unwrap_poison() =
            Some(png_path.to_string_lossy().into_owned());

        let payload = tool
            .image_payload(
                &crate::Workspace::default(),
                &serde_json::json!({"action": "screenshot", "tab": "default"}),
            )
            .await
            .expect("screenshot must produce an image payload");
        assert_eq!(payload.source, crate::tools::ImagePayloadSource::Chrome);
        assert_eq!(payload.format, "PNG");
        assert!(payload.data_uri.starts_with("data:image/jpeg;base64,"));
        assert!(
            payload
                .attached_annotation()
                .starts_with("Chrome screenshot"),
            "annotation must describe it as a chrome screenshot: {}",
            payload.attached_annotation()
        );

        // A stale path must not become a non-screenshot action's image payload.
        *tool.last_screenshot.lock().unwrap_poison() = Some("/tmp/stale.png".to_string());
        let non_screenshot = tool
            .image_payload(
                &crate::Workspace::default(),
                &serde_json::json!({"action": "open", "url": "https://example.com", "tab": "default"}),
            )
            .await;
        assert!(
            non_screenshot.is_none(),
            "non-screenshot action must yield no payload"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn upload_output_reports_delivery_and_keeps_the_warning_a_success() {
        let resolved = vec![PathBuf::from("/tmp/a.txt"), PathBuf::from("/tmp/b.txt")];
        let kept = ChromeResponse {
            success: Some(true),
            data: Some(json!({ "uploaded": 2, "attached": 2 })),
            ..ChromeResponse::default()
        };
        let out = ChromeTool::upload_output("default", "#f", &resolved, &kept, false);
        assert!(out.contains("/tmp/a.txt, /tmp/b.txt"), "{out}");
        assert!(out.contains("still holds them"), "{out}");
        assert!(!out.contains("⚠"), "{out}");

        // A consumed input warns on an exit-0 success: the files did reach the page.
        let consumed = ChromeResponse {
            success: Some(true),
            data: Some(json!({
                "uploaded": 2, "attached": 0,
                "warning": "the file input is now empty",
            })),
            ..ChromeResponse::default()
        };
        let out = ChromeTool::upload_output("default", "#f", &resolved, &consumed, false);
        assert!(out.contains("the file input is now empty"), "{out}");
        assert!(out.contains("not a failed attach"), "{out}");
        assert!(!out.contains("still holds them"), "{out}");

        let nothing = ChromeResponse {
            success: Some(true),
            data: Some(json!({
                "uploaded": 0, "attached": 0,
                "warning": "the files could not be streamed",
            })),
            ..ChromeResponse::default()
        };
        let out = ChromeTool::upload_output("default", "#f", &resolved, &nothing, false);
        assert!(out.contains("Nothing reached the page"), "{out}");
        assert!(out.contains("the files could not be streamed"), "{out}");
        assert!(!out.contains("Delivered"), "{out}");
        assert!(!out.contains("still holds them"), "{out}");
        assert!(!out.contains("did reach the page"), "{out}");

        // The check the browser could not run is a note, not a failure.
        let out = ChromeTool::upload_output("default", "#f", &resolved, &kept, true);
        assert!(out.contains("Note:"), "{out}");
        assert!(
            out.contains(crate::chrome::files::unchecked_several_files_note()),
            "{out}"
        );
    }

    #[test]
    fn a_call_that_left_no_page_creates_no_tab() {
        for message in [
            "relay isn't connected to the extension",
            "daemon may be busy or unresponsive",
            "chrome-use CLI is not available. install it",
            "Failed to execute chrome-use CLI",
            "chrome-use did not answer within 45s for `open`",
            self_launched_browser_error(
                "This session's previous browser is gone; a fresh one was launched instead.",
            )
            .as_str(),
            // The browser says the session owns no page under this name — no tab.
            "session owns no resolvable tab. The chrome-use extension lost its debugger attach",
        ] {
            assert!(
                ChromeTool::left_no_page(&anyhow::anyhow!("{message}")),
                "no page can exist for: {message}"
            );
        }
        for message in [
            "element not found: #missing",
            "Navigation to https://example.com failed — Chrome rendered its error page: \
             ERR_NAME_NOT_RESOLVED (name not resolved). Verify the URL and network.",
            "Wait timed out after 10000ms",
            "Navigation failed: the tab is still on a blank page after opening https://x",
        ] {
            assert!(
                !ChromeTool::left_no_page(&anyhow::anyhow!("{message}")),
                "the session really has this page: {message}"
            );
        }
    }

    #[test]
    fn a_cut_off_step_still_owes_its_group_a_settle() {
        for message in [
            "chrome-use did not answer within 45s for `open`",
            "command timed out after 30000ms",
            "event stream closed before the call was answered",
            "session owns no resolvable tab. The chrome-use extension lost its debugger attach",
            "Navigation to https://example.com failed — Chrome rendered its error page: \
             ERR_NAME_NOT_RESOLVED (name not resolved). Verify the URL and network.",
        ] {
            assert!(
                !ChromeTool::never_reached_the_owner_browser(message),
                "the step may have opened its tab before this failure: {message}"
            );
        }
    }

    #[tokio::test]
    #[serial_test::serial(chrome_tabs)]
    async fn a_tab_the_cap_closed_is_refused_before_the_browser_is_asked() {
        let _ledger = crate::tools::chrome_tab_ledger::TestLedgerGuard::install();
        let tool = ChromeTool::new(ChromeRunSessions::for_run("run-cap-refusal"));
        let namespace = tool.session_prefix.clone();
        for tab in ["docs", "a", "b", "c", "d"] {
            assert!(
                crate::tools::chrome_tab_ledger::note_addressed(&namespace, tab, true).is_none()
            );
        }
        let eviction = crate::tools::chrome_tab_ledger::note_addressed(&namespace, "e", true)
            .expect("the cap was crossed");
        assert_eq!(eviction.name, "docs");
        crate::tools::chrome_tab_ledger::settle_eviction(&namespace, &eviction, true);
        assert!(crate::tools::chrome_tab_ledger::is_closed(
            &namespace, "docs"
        ));

        let error = tool
            .execute(
                &crate::Workspace::default(),
                json!({"action": "snapshot", "tab": "docs"}),
            )
            .await
            .expect_err("a tab the cap closed is refused");
        let message = error.to_string();
        assert!(
            message.contains("docs") && message.contains("no longer exists"),
            "the refusal names the tab and says it is gone: {message}"
        );
        assert!(
            !message.contains("extension") && !message.contains("debugger"),
            "the refusal is the tool's own record, never a lost extension attach: {message}"
        );
        assert!(!tool.tab_was_closed_by_cap("a"));
        assert!(tool.tab_was_closed_by_cap(&format!("{namespace}docs")));
    }
}
