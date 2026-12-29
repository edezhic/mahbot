//! Self-update: single-instance guarding, obtaining the new version, putting it in place, restart.
//!
//! Two modes ([`update_mode`]): a downloaded copy fetches this system's release file, extracts it,
//! puts it at the standard per-user location and restarts; a source tree runs `cargo install --path
//! <tree>` into a temp root, swaps and restarts. A downloaded copy also updates itself while the
//! Autoupdate switch is on ([`auto_update_target`]).
//!
//! Both converge on one tail ([`finalize_update_and_restart`]): drain, checkpoint the databases,
//! remove the temp roots, release the lock, start a replacement from the new file, `exit(0)`.
//! Windows cannot replace a running executable in place, so a source build is swapped in via
//! `self_replace`; under the installer's systemd unit the update execs the new binary in place
//! instead, keeping the PID so the unit and its cgroup survive ([`exec_in_place`]).
//!
//! A downloaded update takes the release's text — hand-written release notes, when there are any,
//! then the changelog — down with itself ([`capture_update_announcement`]), and the new version's
//! first start hands it to the admin's assistant as one tagged message
//! ([`announce_update_to_assistant`]); the text is kept until a notice has actually been handed
//! over, so a start that does not announce still announces it later, while a first install and a
//! restart with nothing owed say nothing.
//!
//! Release contract, mirrored by the workflow and the install scripts:
//! `{base}/releases/latest/download/version.txt` holds `<version>\n`, and a version's archive is
//! `{base}/releases/download/v{version}/mahbot-<version>-<os>-<arch>.<ext>` (`tar.gz` on
//! macOS/Linux, `zip` on Windows, one file at its root) with `changelog.txt` beside it — the
//! release's own text.
//! [`RELEASE_BASE_URL_ENV`] and [`UPDATE_TO_VERSION_ENV`] drive a whole update with no window from
//! another release host, for tests only.
//!
//! Single-instance enforcement is an exclusive whole-file lock on `mahbot.lock`, released before
//! the hand-off spawn. The WAL checkpoint before `exit(0)` is a clean store handoff: `exit(0)`
//! bypasses destructors, so TRUNCATE leaves an empty WAL and committed data is already durable.
//! Deleting the spawn target during code-signing validation makes macOS `syspolicyd` SIGKILL the
//! child, so the target is always the working file, never a temp root.

use crate::util::UnwrapPoison;
use anyhow::{Context, Result, anyhow};
use std::ffi::OsStr;
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tokio::sync::Mutex;
use tracing::{debug, error, info, warn};

/// The embedded package version (`CARGO_PKG_VERSION`): authoritative for the running binary and
/// what a downloaded copy compares the release host's version against.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Env marker the updating parent sets on the instance it spawns; [`acquire_lock`] waits on it and
/// [`take_handoff_marker`] reads and clears it as `main`'s first instruction, so it describes this
/// launch alone — a `mahbot` a spawned instance started from a shell is refused at once.
const HANDOFF_ENV: &str = "MAHBOT_UPDATE_HANDOFF";

/// Env marker the updating parent sets on the replacement: `"1"` when the window it replaces was
/// hidden. Written on every spawn, never inherited — the parent may itself have come back hidden.
const START_HIDDEN_ENV: &str = "MAHBOT_START_HIDDEN";

#[must_use]
pub fn starts_hidden() -> bool {
    std::env::var(START_HIDDEN_ENV).is_ok_and(|value| value == "1")
}

const HANDOFF_LOCK_WAIT: Duration = Duration::from_secs(10);

const HANDOFF_POLL_INTERVAL: Duration = Duration::from_millis(100);

/// How long a takeover launch waits for the old instance to release the lock: the product's own
/// drain cap plus the closing allowance, so the wait outlasts any graceful shutdown and still ends.
pub(crate) const TAKEOVER_LOCK_WAIT: Duration =
    Duration::from_secs(crate::agent::DRAIN_CAP_SECS + crate::agent::CLOSING_ALLOWANCE_SECS);

/// Acquire the whole-file lock on `mahbot.lock` in `storage_root`, refusing if another instance
/// holds it; the guard lives in `INSTANCE_LOCK` for the process lifetime (`util::lock` owns that).
///
/// A hand-off-marked instance *waits*: the parent releases the lock before spawning, but the child
/// can arrive before that release is visible, and refusing would abandon a completed update's
/// restart. The wait is bounded by [`HANDOFF_LOCK_WAIT`] and then falls through to the ordinary
/// refusal; an unmarked process is refused at once, with no sleeps. Panics if called more than once
/// (only `main` at startup calls it).
pub fn acquire_lock(storage_root: &Path) -> Result<()> {
    let lock_path = crate::util::lock::lock_file_path(storage_root);

    if let Some(parent) = lock_path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }

    let file = match try_acquire_lock(&lock_path)? {
        Some(file) => file,
        None if is_handoff() => {
            crate::boot::boot_diagnostic(format!(
                "update hand-off: the instance lock is still held — waiting up to {}s for the \
                 previous instance to release it",
                HANDOFF_LOCK_WAIT.as_secs()
            ));
            wait_for_handoff(&lock_path)?
        }
        None => return Err(second_instance_refusal(&lock_path)),
    };

    hold_lock(file, lock_path);
    Ok(())
}

/// Take the instance lock after a windowless instance agreed to shut down for this launch
/// ([`crate::db::ipc::RaiseOutcome::Takeover`]): the old instance exits as on a quit, so the lock
/// is waited for like the update hand-off's, bounded by [`TAKEOVER_LOCK_WAIT`]. Panics if the lock
/// was already taken by this process.
pub fn acquire_lock_after_takeover(storage_root: &Path) -> Result<()> {
    let lock_path = crate::util::lock::lock_file_path(storage_root);
    let file = wait_for_lock(&lock_path, TAKEOVER_LOCK_WAIT)?
        .ok_or_else(|| anyhow!(takeover_timeout_line()))?;
    hold_lock(file, lock_path);
    Ok(())
}

/// Hold the taken lock for the process lifetime, so the update flow can release and re-acquire it.
fn hold_lock(file: File, lock_path: PathBuf) {
    info!(path = %lock_path.display(), "Acquired instance lock");

    let guard = FlockGuard {
        file: Some(file),
        lock_path,
    };
    INSTANCE_LOCK
        .set(Mutex::new(guard))
        .expect("the instance lock is already held by this process");
}

/// Poll for the lock until it is free, `wait` passes, or the lock cannot be opened.
fn wait_for_lock(lock_path: &Path, wait: Duration) -> Result<Option<File>> {
    let deadline = std::time::Instant::now() + wait;
    loop {
        if let Some(file) = try_acquire_lock(lock_path)? {
            return Ok(Some(file));
        }
        if std::time::Instant::now() >= deadline {
            return Ok(None);
        }
        std::thread::sleep(HANDOFF_POLL_INTERVAL);
    }
}

/// Poll for the previous instance's release until [`HANDOFF_LOCK_WAIT`] expires, then refuse.
fn wait_for_handoff(lock_path: &Path) -> Result<File> {
    wait_for_lock(lock_path, HANDOFF_LOCK_WAIT)?.ok_or_else(|| second_instance_refusal(lock_path))
}

/// The launch's sentence when the old instance never released the lock within
/// [`TAKEOVER_LOCK_WAIT`].
fn takeover_timeout_line() -> String {
    format!(
        "MahBot is already running without a window and did not stop within {} minutes to \
         restart into a windowed instance — it may need to be ended manually.",
        TAKEOVER_LOCK_WAIT.as_secs() / 60
    )
}

/// Whether this launch is the updater's replacement ([`HANDOFF_ENV`]) — this launch's alone.
#[must_use]
pub fn is_handoff() -> bool {
    *HANDOFF.get().unwrap_or(&false)
}

static HANDOFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Read the hand-off marker and clear it, so nothing this instance starts inherits it; called as
/// `main`'s first instruction, where there is one thread.
pub fn take_handoff_marker() {
    let _ = HANDOFF.set(read_and_clear_handoff_marker());
}

fn read_and_clear_handoff_marker() -> bool {
    let set = std::env::var(HANDOFF_ENV).is_ok_and(|value| value == "1");
    // SAFETY: the caller is `main`'s first instruction, before any thread or runtime exists.
    unsafe { std::env::remove_var(HANDOFF_ENV) };
    set
}

/// The wording every instance refusal carries — a matched surface
/// (`shell::grep_engine::STALE_BINARY_LOCK_MSG`), so it must not change.
pub(crate) const INSTANCE_REFUSAL_PREFIX: &str = "Another instance of mahbot is already running";

fn second_instance_refusal(lock_path: &Path) -> anyhow::Error {
    anyhow!(
        "{INSTANCE_REFUSAL_PREFIX} (lock file: {}). \
         The lock is a kernel flock released automatically when that instance exits.",
        lock_path.display()
    )
}

/// Whether `error` is [`acquire_lock`]'s refusal rather than a lock failure.
#[must_use]
pub fn is_instance_refusal(error: &anyhow::Error) -> bool {
    error.to_string().starts_with(INSTANCE_REFUSAL_PREFIX)
}

/// Open the file (creating it) and take an exclusive whole-file lock without blocking; `Ok(None)`
/// means another handle holds it — keep the `File` alive.
fn try_acquire_lock(path: &Path) -> Result<Option<File>> {
    let file = open_lock_file(path)
        .with_context(|| format!("failed to open lock file {}", path.display()))?;

    if crate::util::lock::try_flock(&file)
        .with_context(|| format!("failed to lock {}", path.display()))?
    {
        Ok(Some(file))
    } else {
        Ok(None)
    }
}

fn open_lock_file(path: &Path) -> std::io::Result<File> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
}

/// A guard holding the instance lock file: [`release`](FlockGuard::release) unlocks explicitly then
/// closes; drop does the same.
struct FlockGuard {
    file: Option<File>,
    lock_path: PathBuf,
}

impl std::fmt::Debug for FlockGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FlockGuard")
            .field("held", &self.file.is_some())
            .field("lock_path", &self.lock_path)
            .finish()
    }
}

impl FlockGuard {
    /// Release the lock: unlock explicitly, then close. Idempotent — the explicit unlock is what
    /// the update hand-off relies on.
    fn release(&mut self) {
        if let Some(file) = self.file.take() {
            if let Err(e) = file.unlock() {
                warn!(
                    error = %e,
                    path = %self.lock_path.display(),
                    "Failed to unlock instance lock file — the close still releases it"
                );
            }
            info!(path = %self.lock_path.display(), "Released instance lock");
        }
    }
}

/// Global instance lock, held for the process lifetime so [`execute_update`] can release and
/// re-acquire it.
static INSTANCE_LOCK: OnceLock<Mutex<FlockGuard>> = OnceLock::new();

/// Release the instance lock so the child can acquire it: called just before spawning.
async fn release_instance_lock() {
    if let Some(mutex) = INSTANCE_LOCK.get() {
        let mut guard = mutex.lock().await;
        guard.release();
    }
}

/// Re-acquire the instance lock after a failed spawn: the process stays alive and must re-claim the
/// location.
async fn reacquire_instance_lock() -> Result<()> {
    let mutex = INSTANCE_LOCK
        .get()
        .context("Instance lock not initialized")?;

    let lock_path = {
        let guard = mutex.lock().await;
        if guard.file.is_some() {
            return Ok(()); // Already held.
        }
        guard.lock_path.clone()
    };

    let file = try_acquire_lock(&lock_path)?;

    let mut guard = mutex.lock().await;
    match file {
        Some(file) => {
            info!(path = %guard.lock_path.display(), "Re-acquired instance lock");
            guard.file = Some(file);
            Ok(())
        }
        None => Err(anyhow!(
            "Failed to re-acquire instance lock — another instance may have started"
        )),
    }
}

/// Where the product's releases live: this crate's repository, one release per version — the single
/// source of truth.
pub(crate) const RELEASE_REPO: &str = env!("CARGO_PKG_REPOSITORY");

const RELEASE_BASE_URL_ENV: &str = "MAHBOT_RELEASE_BASE_URL";

const UPDATE_TO_VERSION_ENV: &str = "MAHBOT_UPDATE_TO_VERSION";

/// How long downloading this system's archive may take — generous, but a hard deadline so a stalled
/// transfer cannot hang the update.
const DOWNLOAD_TIMEOUT: Duration = Duration::from_mins(30);
/// How long the host's `sw_vers`/`getconf` answer may take; a probe still running counts as one
/// that answered nothing, which refuses nothing.
const HOST_PROBE_TIMEOUT: Duration = Duration::from_secs(15);

fn release_base_url() -> String {
    std::env::var(RELEASE_BASE_URL_ENV).unwrap_or_else(|_| RELEASE_REPO.to_string())
}

fn latest_version_url(base: &str) -> String {
    format!("{base}/releases/latest/download/version.txt")
}

/// The name of this system's archive: `mahbot-<version>-<os>-<arch>.<ext>`, `zip` on Windows and
/// `tar.gz` elsewhere.
fn asset_name(version: &semver::Version, os: &str, arch: &str) -> String {
    let extension = if os == "windows" { "zip" } else { "tar.gz" };
    format!("mahbot-{version}-{os}-{arch}.{extension}")
}

fn asset_url(base: &str, version: &semver::Version, os: &str, arch: &str) -> String {
    format!(
        "{base}/releases/download/v{version}/{}",
        asset_name(version, os, arch)
    )
}

/// The floors the published files are built against: the macOS deployment target, the Linux base's
/// glibc, and the Windows build each file is for (1809 on x86_64, Windows 11 on ARM — every
/// Windows 10 on ARM is below the ARM64 file). Below its floor a system is refused like an os/arch
/// with none.
pub(crate) const MACOS_FLOOR: (u32, u32) = (14, 0);
pub(crate) const GLIBC_FLOOR: (u32, u32) = (2, 35);
const WINDOWS_X86_64_FLOOR: u32 = 17_763;
const WINDOWS_ARM64_FLOOR: u32 = 22_000;

/// The opening of every refusal for a system with no published file — the words both install
/// scripts begin theirs with.
const NO_RELEASE_FILE: &str = "MahBot has no file for this system";

/// The refusal for a Linux host with no glibc at all; `install.sh` prints these words too.
const NO_GLIBC_FOUND: &str =
    "the released Linux files are built for glibc, and no glibc was found on this system";

/// The plain reason this system has no published release file, or `None` when it has one: the
/// floors above and, on Linux, the musl loader.
async fn absent_release_file() -> Option<String> {
    if cfg!(target_os = "linux") {
        let report = host_probe("getconf", &["GNU_LIBC_VERSION"]).await;
        let musl_loader = crate::util::managed_bin::linux_host_is_musl();
        if let Some(refusal) = linux_refusal(report.as_deref(), musl_loader) {
            return Some(match refusal {
                LinuxRefusal::GlibcBelowFloor => format!(
                    "{NO_RELEASE_FILE}: Linux with glibc {}.{} or newer is required",
                    GLIBC_FLOOR.0, GLIBC_FLOOR.1
                ),
                LinuxRefusal::NoGlibc => format!("{NO_RELEASE_FILE}: {NO_GLIBC_FOUND}"),
            });
        }
    }
    if cfg!(target_os = "macos") {
        let version = host_probe("sw_vers", &["-productVersion"]).await?;
        if version_below_floor(&version, MACOS_FLOOR) {
            return Some(format!(
                "{NO_RELEASE_FILE}: macOS {}.{} or newer is required",
                MACOS_FLOOR.0, MACOS_FLOOR.1
            ));
        }
    }
    if cfg!(target_os = "windows") {
        let (floor, requirement) = if cfg!(target_arch = "aarch64") {
            (WINDOWS_ARM64_FLOOR, "Windows 11 on ARM")
        } else {
            (WINDOWS_X86_64_FLOOR, "Windows 10 version 1809")
        };
        if windows_build()? < floor {
            return Some(format!(
                "{NO_RELEASE_FILE}: {requirement} (build {floor}) or newer is required"
            ));
        }
    }
    None
}

/// The Windows build this host runs, when readable: `RtlGetVersion`, not `GetVersionExW`, which
/// reports Windows 8 for an image with no manifest.
#[cfg(windows)]
fn windows_build() -> Option<u32> {
    use windows_sys::Wdk::System::SystemServices::RtlGetVersion;
    use windows_sys::Win32::System::SystemInformation::OSVERSIONINFOW;

    // SAFETY: every field is an integer or a fixed array of them, so all-zero is valid.
    let mut info = unsafe { std::mem::zeroed::<OSVERSIONINFOW>() };
    info.dwOSVersionInfoSize =
        u32::try_from(std::mem::size_of_val(&info)).expect("a struct of a few words");
    // SAFETY: `info` is a live, zeroed, correctly sized `OSVERSIONINFOW`, and the call fills
    // exactly the words its size field describes.
    let status = unsafe { RtlGetVersion(&raw mut info) };
    (status == 0 && info.dwBuildNumber != 0).then_some(info.dwBuildNumber)
}

#[cfg(not(windows))]
fn windows_build() -> Option<u32> {
    None
}

/// Ask the host what it is the way the install scripts do (`sw_vers`, `getconf`): the trimmed
/// stdout, or nothing — including on timeout.
async fn host_probe(program: &str, args: &[&str]) -> Option<String> {
    let mut cmd = tokio::process::Command::new(program);
    #[cfg(windows)]
    cmd.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
    let output = tokio::time::timeout(HOST_PROBE_TIMEOUT, cmd.args(args).output())
        .await
        .ok()?
        .ok()?;
    let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
    (output.status.success() && !text.is_empty()).then_some(text)
}

/// Whether `version` is below `floor`: whole-number parts, a missing minor is zero, a non-numeric
/// part is below.
fn version_below_floor(version: &str, floor: (u32, u32)) -> bool {
    let mut parts = version.trim().split('.');
    let major = parts.next().and_then(|part| part.parse::<u32>().ok());
    let minor = match parts.next() {
        Some(part) => part.parse::<u32>().ok(),
        None => Some(0),
    };
    match (major, minor) {
        (Some(major), Some(minor)) => (major, minor) < floor,
        _ => true,
    }
}

/// Whether a `getconf GNU_LIBC_VERSION` report names glibc at all.
fn names_glibc(report: &str) -> bool {
    report.starts_with("glibc ")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LinuxRefusal {
    GlibcBelowFloor,
    NoGlibc,
}

/// The refusal a Linux host's answers amount to, or `None` when the file can load: glibc at or
/// above [`GLIBC_FLOOR`] loads; no glibc is judged by musl's loader.
fn linux_refusal(report: Option<&str>, musl_loader: bool) -> Option<LinuxRefusal> {
    if report.is_some_and(glibc_below_floor) {
        return Some(LinuxRefusal::GlibcBelowFloor);
    }
    (!report.is_some_and(names_glibc) && musl_loader).then_some(LinuxRefusal::NoGlibc)
}

/// Whether a report names a glibc below the floor. An unrecognised report is not a refusal.
fn glibc_below_floor(report: &str) -> bool {
    report
        .strip_prefix("glibc ")
        .is_some_and(|version| version_below_floor(version, GLIBC_FLOOR))
}

fn current_version() -> Result<semver::Version> {
    semver::Version::parse(VERSION)
        .with_context(|| format!("embedded version {VERSION} is not valid semver"))
}

/// The version a driven update was told to move to. Both the check and the update read it, so a
/// driven update cannot be shown one version and given another; either spelling, with or without
/// the `v`.
#[must_use]
fn update_target_override() -> Option<semver::Version> {
    let named = std::env::var(UPDATE_TO_VERSION_ENV).ok()?;
    let named = named.trim();
    let named = semver::Version::parse(named.strip_prefix('v').unwrap_or(named)).ok()?;
    let current = semver::Version::parse(VERSION).ok()?;
    (named != current).then_some(named)
}

/// HTTP client for the release check: a descriptive User-Agent and a short timeout so a hung
/// network never stalls the refresh loop.
fn release_http_client() -> Result<&'static reqwest::Client> {
    /// Short: this is a check, and the tick retries anyway.
    const CHECK_TIMEOUT: Duration = Duration::from_secs(15);
    static CLIENT: OnceLock<Result<reqwest::Client, String>> = OnceLock::new();
    CLIENT
        .get_or_init(|| {
            crate::util::http::install_crypto_provider();
            reqwest::Client::builder()
                .user_agent(format!(
                    "{} (self-update check)",
                    crate::util::http::USER_AGENT
                ))
                .timeout(CHECK_TIMEOUT)
                .build()
                .map_err(|e| format!("failed to build the release-check HTTP client: {e}"))
        })
        .as_ref()
        .map_err(|e| anyhow!("{e}"))
}

/// The newest published version held by the release host's version file; a pre-release part is
/// ignored (`Ok(None)`), so a test release is never discovered. A malformed body and a network
/// failure are `Err`, which callers tolerate silently.
async fn fetch_latest_release_version() -> Result<Option<semver::Version>> {
    let url = latest_version_url(&release_base_url());
    let response = release_http_client()?
        .get(&url)
        .send()
        .await
        .context("failed to read the newest release version")?;
    if !response.status().is_success() {
        anyhow::bail!(
            "the newest release version request returned HTTP {}",
            response.status()
        );
    }
    let body = response
        .text()
        .await
        .context("failed to read the newest release version")?;
    discoverable_version(&body)
}

/// The version a version file's body names, or `None` when it names a test release — never offered
/// to an ordinary copy.
fn discoverable_version(body: &str) -> Result<Option<semver::Version>> {
    let version = semver::Version::parse(body.trim())
        .context("the newest release version file does not hold a version")?;
    Ok(version.pre.is_empty().then_some(version))
}

/// Check the release host for a newer version: `Ok(Some)` when one is published, `Ok(None)` when up
/// to date, `Err` on a failed check.
async fn check_download_update() -> Result<Option<semver::Version>> {
    if let Some(named) = update_target_override() {
        return Ok(Some(named));
    }
    let Some(latest) = fetch_latest_release_version().await? else {
        return Ok(None);
    };
    Ok((latest > current_version()?).then_some(latest))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UpdateMode {
    SourceTree,
    Downloaded,
}

/// Classify the update mode from a manifest-directory probe: it cannot just look for `Cargo.toml`,
/// which the registry's `$CARGO_HOME/registry/src` and `git/checkouts` also hold — so the
/// source-cache layout means a downloaded copy, checked *first* because those entries are full
/// clones with a real `.git`.
fn classify_update_mode(manifest_dir: &Path) -> UpdateMode {
    if is_registry_source_cache(manifest_dir) {
        return UpdateMode::Downloaded;
    }
    if manifest_dir.join(".git").exists() {
        return UpdateMode::SourceTree;
    }
    if manifest_dir.join("Cargo.toml").is_file() {
        UpdateMode::SourceTree
    } else {
        UpdateMode::Downloaded
    }
}

/// Whether `manifest_dir` is the package registry's source cache — a source build whose strategy is
/// nonetheless "download".
fn is_registry_source_cache(manifest_dir: &Path) -> bool {
    let mut prev: Option<&std::ffi::OsStr> = None;
    for component in manifest_dir.components() {
        if let (Some(a), std::path::Component::Normal(b)) = (prev, component)
            && ((a == "registry" && b == "src") || (a == "git" && b == "checkouts"))
        {
            return true;
        }
        prev = match component {
            std::path::Component::Normal(os) => Some(os),
            _ => None,
        };
    }
    false
}

/// Whether this binary is one of the product's published files. A checkout, a source-tarball
/// extract and the registry's cache all keep a build source. Bound once: the Settings page asks
/// every frame.
pub(crate) fn is_published_copy() -> bool {
    static PUBLISHED: OnceLock<bool> = OnceLock::new();
    *PUBLISHED.get_or_init(|| is_published_copy_at(Path::new(env!("CARGO_MANIFEST_DIR"))))
}

fn is_published_copy_at(manifest_dir: &Path) -> bool {
    classify_update_mode(manifest_dir) == UpdateMode::Downloaded
        && !is_registry_source_cache(manifest_dir)
}

/// Determine how the binary was installed — see [`UpdateMode`]. Bound once, like
/// [`is_published_copy`].
#[must_use]
pub(crate) fn update_mode() -> UpdateMode {
    static MODE: OnceLock<UpdateMode> = OnceLock::new();
    *MODE.get_or_init(|| classify_update_mode(Path::new(env!("CARGO_MANIFEST_DIR"))))
}

/// A point-in-time snapshot of the availability cache, passed by value so pure predicates read a
/// consistent view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct UpdateAvailability {
    /// Mode-aware: always true for a source copy, else true only once a newer release exists.
    pub(crate) available: bool,
    pub(crate) in_progress: bool,
}

/// Process-local cache of availability and progress, read by the GUI and the chat menu so the
/// surfaces cannot diverge; reset on boot.
struct UpdateCache {
    /// Seeded by [`update_cache`]; only [`refresh_update_cache`] writes it.
    available: AtomicBool,
    /// The newest published version a downloaded copy found — the GUI's tooltip. `None` for a
    /// source copy or an up-to-date one.
    latest: std::sync::Mutex<Option<semver::Version>>,
    /// Claimed atomically by the triggers, kept set by [`execute_update`] and cleared by it on
    /// failure.
    in_progress: AtomicBool,
    /// The release whose own unattended attempt failed: no later check attempts it, so a release
    /// that downloads but does not install cannot re-drain the product every tick.
    auto_failed: std::sync::Mutex<Option<semver::Version>>,
}

static UPDATE_CACHE: OnceLock<UpdateCache> = OnceLock::new();

fn update_cache() -> &'static UpdateCache {
    UPDATE_CACHE.get_or_init(|| UpdateCache {
        available: AtomicBool::new(update_mode() == UpdateMode::SourceTree),
        latest: std::sync::Mutex::new(None),
        in_progress: AtomicBool::new(false),
        auto_failed: std::sync::Mutex::new(None),
    })
}

#[must_use]
pub(crate) fn update_availability() -> UpdateAvailability {
    let cache = update_cache();
    UpdateAvailability {
        available: cache.available.load(Ordering::SeqCst),
        in_progress: cache.in_progress.load(Ordering::SeqCst),
    }
}

#[must_use]
pub(crate) fn update_latest() -> Option<semver::Version> {
    update_cache().latest.lock().unwrap_poison().clone()
}

#[must_use]
pub(crate) fn update_in_progress() -> bool {
    update_availability().in_progress
}

#[must_use]
fn auto_failed_version() -> Option<semver::Version> {
    update_cache().auto_failed.lock().unwrap_poison().clone()
}

fn record_auto_update_failure(version: &semver::Version) {
    *update_cache().auto_failed.lock().unwrap_poison() = Some(version.clone());
}

/// Claim the shared in-progress flag, `false` when an update already runs: every trigger claims
/// here, so an update never starts twice.
pub(crate) fn claim_update_start() -> bool {
    update_cache()
        .in_progress
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_ok()
}

/// Pure visibility predicate for the `/update` menu entry: offered when the cached availability
/// says so.
#[must_use]
pub(crate) fn should_show_update(availability: UpdateAvailability) -> bool {
    availability.available
}

/// Write the check's finding into the shared cache and tell the GUI when it changed — the button
/// must appear at once, not at the next repaint.
fn set_availability(latest: Option<semver::Version>) {
    let cache = update_cache();
    let available = latest.is_some();
    let changed = {
        let mut current = cache.latest.lock().unwrap_poison();
        let changed = *current != latest;
        if changed {
            *current = latest;
        }
        changed
    };
    if changed {
        cache.available.store(available, Ordering::SeqCst);
        crate::runtime_events::publish();
    }
}

/// Refresh the availability cache once: a source copy seeds `available = true`; a downloaded one
/// runs the check, keeping the last-known value on a transient failure. In-flight updates skip it,
/// and `in_progress` is re-checked after the await.
async fn refresh_update_cache() {
    let cache = update_cache();
    match update_mode() {
        UpdateMode::SourceTree => {
            cache.available.store(true, Ordering::SeqCst);
        }
        UpdateMode::Downloaded => {
            if cache.in_progress.load(Ordering::SeqCst) {
                return;
            }
            let result = check_download_update().await;
            if cache.in_progress.load(Ordering::SeqCst) {
                return;
            }
            match result {
                Ok(Some(latest)) => set_availability(Some(latest)),
                Ok(None) => set_availability(None),
                Err(_) => {
                    // Transient failure — preserve last-known availability.
                }
            }
        }
    }
}

/// Wakes [`run_update_availability_refresh`] for a tick now; a nudge arriving before the loop waits
/// is kept.
static TICK_NOW: tokio::sync::Notify = tokio::sync::Notify::const_new();

/// Run an availability tick now: what re-enabling the Autoupdate switch does.
pub(crate) fn nudge_update_tick() {
    TICK_NOW.notify_one();
}

/// Periodic refresh of the availability cache, and the unattended update of a downloaded copy: at
/// once (so a fresh copy does not wait an interval for its first answer), then every 10 minutes or
/// on a nudge.
pub async fn run_update_availability_refresh() {
    loop {
        refresh_update_cache().await;
        start_automatic_update_if_found().await;
        tokio::select! {
            () = TICK_NOW.notified() => {}
            alive = crate::shutdown::sleep_or_shutdown_or_drain(Duration::from_mins(10)) => {
                if !alive {
                    return;
                }
            }
        }
    }
}

/// How long an unattended update waits for the product to come fully up, so an early failure is
/// reportable.
const UNATTENDED_SETTLE: Duration = Duration::from_secs(15);

/// The release this copy must move to by itself, if any: never a working tree (installing rebuilds
/// it), a version named through [`UPDATE_TO_VERSION_ENV`], or one not newer than the running
/// version or than a failed attempt.
fn auto_update_target(
    mode: UpdateMode,
    named: bool,
    latest: Option<&semver::Version>,
    current: &semver::Version,
    failed: Option<&semver::Version>,
) -> Option<semver::Version> {
    if mode != UpdateMode::Downloaded || named {
        return None;
    }
    let latest = latest.filter(|&latest| latest > current)?;
    (failed.is_none_or(|failed| latest > failed)).then(|| latest.clone())
}

/// The owner's Autoupdate switch (see `crate::config`): absence of the row means on.
fn autoupdate_enabled() -> bool {
    crate::config::flag_on(crate::config::CONFIG.autoupdate().as_deref())
}

/// The unattended trigger: run the check's finding after every availability refresh; the update it
/// starts is the ordinary one in full.
async fn start_automatic_update_if_found() {
    // Off means nothing installs itself; the check keeps running, so the button still reports the
    // release.
    if !autoupdate_enabled() {
        return;
    }
    if update_in_progress() {
        return;
    }
    let Ok(current) = current_version() else {
        return;
    };
    let Some(target) = auto_update_target(
        update_mode(),
        update_target_override().is_some(),
        update_latest().as_ref(),
        &current,
        auto_failed_version().as_ref(),
    ) else {
        return;
    };

    // The product must be fully up before an unattended attempt starts, so an early failure is
    // reportable.
    if !crate::shutdown::sleep_or_shutdown_or_drain(UNATTENDED_SETTLE).await {
        return;
    }
    // Losing the claim to an update that started meanwhile is not a failure: nothing is reported
    // and the release is not remembered.
    if !claim_update_start() {
        return;
    }
    // Detached, like the environment hook: the update owns the drain hand-off and must outlive the
    // shutdown token it triggers. The attempt is pinned to `target`.
    tokio::spawn(async move {
        if let Err(e) = execute_update(Some(&target)).await {
            error!(error = %e, "The automatic update did not complete");
            report_update_failure(&e).await;
        }
    });
}

/// Global mutex ensuring only one update runs at a time: a second trigger gets an immediate error.
static UPDATE_MUTEX: Mutex<()> = Mutex::const_new(());

pub(crate) const UPDATE_BUILD_COMPLETE_MSG: &str = "✅ Build complete.";

pub(crate) const UPDATE_DOWNLOAD_COMPLETE_MSG: &str = "✅ Update downloaded and put in place.";

pub(crate) const UPDATE_RESTART_MSG: &str =
    "🔄 Waiting for work in progress to finish before the restart…";

/// `config_kv` keys of the update notice's durable state, preserved by the config store's orphan
/// purge.
pub(crate) const UPDATE_LAST_RUN_VERSION_KV_KEY: &str = "update_last_run_version";
pub(crate) const UPDATE_PENDING_CHANGELOG_KV_KEY: &str = "update_pending_changelog";

#[derive(Debug, serde::Serialize, serde::Deserialize)]
struct PendingChangelog {
    version: String,
    changes: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UpdateNotice {
    Unchanged,
    RecordSilently,
    Announce,
}

/// Which starts produce an update notice. A restart of the same version says nothing — unless the
/// update left a list for it, so a start that stopped between composing and handing over is
/// repeated rather than silenced. A source build never announces; an unfinished setup records a
/// first install but an update it was *given* waits; a published copy with finished setup
/// announces.
fn update_notice_action(
    last_run: Option<&str>,
    current: &str,
    published: bool,
    onboarding_finished: bool,
    owed_list: bool,
) -> UpdateNotice {
    if !published {
        return if last_run == Some(current) {
            UpdateNotice::Unchanged
        } else {
            UpdateNotice::RecordSilently
        };
    }
    if owed_list {
        return if onboarding_finished {
            UpdateNotice::Announce
        } else {
            UpdateNotice::Unchanged
        };
    }
    if last_run == Some(current) {
        UpdateNotice::Unchanged
    } else if onboarding_finished {
        UpdateNotice::Announce
    } else {
        UpdateNotice::RecordSilently
    }
}

async fn record_notice_state(store: &crate::config_db::ConfigStore, version: &str) -> bool {
    match store.set_kv(UPDATE_LAST_RUN_VERSION_KV_KEY, version).await {
        Ok(()) => true,
        Err(e) => {
            warn!(error = %e, "Could not record the update notice state");
            false
        }
    }
}

fn pending_changelog_from_str(raw: &str, version: &str) -> Option<PendingChangelog> {
    let pending: PendingChangelog = match serde_json::from_str(raw) {
        Ok(pending) => pending,
        Err(e) => {
            warn!(error = %e, "The captured update text could not be read");
            return None;
        }
    };
    (pending.version == version).then_some(pending)
}

/// The release text captured for `version`, when the record belongs to it; one of another version is
/// left for a release that may still start.
async fn pending_changelog(
    store: &crate::config_db::ConfigStore,
    version: &str,
) -> Result<Option<PendingChangelog>> {
    let Some(raw) = store.get_kv(UPDATE_PENDING_CHANGELOG_KV_KEY).await? else {
        return Ok(None);
    };
    Ok(pending_changelog_from_str(&raw, version))
}

/// The notice itself: one self-contained, tagged block carrying the version and the release text,
/// or — with no text — the statement that it is unavailable and the release page.
fn update_notice_text(version: &str, changes: Option<&str>, release_page: &str) -> String {
    match changes {
        Some(changes) => crate::prompt::substitute(
            &crate::prompt::load_prompt("update_notice.md"),
            &[("{{version}}", version), ("{{changes}}", changes)],
        ),
        None => crate::prompt::substitute(
            &crate::prompt::load_prompt("update_notice_unavailable.md"),
            &[("{{version}}", version), ("{{release_page}}", release_page)],
        ),
    }
}

/// Tell the admin's assistant once that the product was updated, carrying that release's text;
/// called after the pipeline is up.
pub async fn announce_update_to_assistant() {
    settle_update_notice(
        crate::config_db::store(),
        VERSION,
        is_published_copy(),
        crate::config::CONFIG.onboarding_stage() == crate::config::OnboardingState::Finished,
        changelog_at_notice_time,
        |content| async move {
            let store = crate::config_db::store();
            let tx = match store.conn.begin_tx().await {
                Ok(tx) => tx,
                Err(e) => {
                    warn!(error = %e, "Could not record the update notice — the next start repeats it");
                    return false;
                }
            };
            let result = async {
                let (conv_id, _) = crate::agent_messages::insert_notice_tx(
                    &tx,
                    crate::users::ADMIN_USER_NAME,
                    content,
                )
                .await?;
                crate::config_db::set_kv_in_tx(&tx, UPDATE_LAST_RUN_VERSION_KV_KEY, VERSION)
                    .await?;
                crate::config_db::delete_kv_in_tx(&tx, UPDATE_PENDING_CHANGELOG_KV_KEY).await?;
                tx.commit().await?;
                Ok::<_, anyhow::Error>(conv_id)
            }
            .await;
            match result {
                Ok(conv_id) => {
                    crate::agent_messages::wake(&conv_id);
                    true
                }
                Err(e) => {
                    warn!(
                        error = %e,
                        "Could not record the update notice — the next start repeats it"
                    );
                    false
                }
            }
        },
    )
    .await;
}

/// One start's whole notice flow: read the durable state, decide what this start owes, obtain the
/// list the update did not bring, and hand the notice over — the closure commits the notice and
/// the marker together, and returns `false` when nothing was committed.
async fn settle_update_notice(
    store: &crate::config_db::ConfigStore,
    version: &str,
    published: bool,
    onboarding_finished: bool,
    fetch_changes: impl AsyncFnOnce(&str) -> Option<String>,
    deliver: impl AsyncFnOnce(String) -> bool,
) {
    // Both reads settle what this start owes, so a failed one settles nothing.
    let last_run = match store.get_kv(UPDATE_LAST_RUN_VERSION_KV_KEY).await {
        Ok(last_run) => last_run,
        Err(e) => {
            warn!(error = %e, "Could not read the update notice state — no notice is produced");
            return;
        }
    };
    let pending = match pending_changelog(store, version).await {
        Ok(pending) => pending,
        Err(e) => {
            warn!(
                error = %e,
                "Could not read the captured update text — no notice is produced"
            );
            return;
        }
    };
    match update_notice_action(
        last_run.as_deref(),
        version,
        published,
        onboarding_finished,
        pending.is_some(),
    ) {
        UpdateNotice::Unchanged => {}
        UpdateNotice::RecordSilently => {
            record_notice_state(store, version).await;
        }
        UpdateNotice::Announce => {
            let release_page = release_page_url(&release_base_url(), version);
            let changes = match pending.and_then(|pending| pending.changes) {
                Some(changes) => Some(changes),
                None => fetch_changes(version).await,
            };
            if changes.is_none() {
                warn!(
                    version,
                    release_page,
                    "The release's text could not be obtained — the notice points at the release page"
                );
            }
            if !deliver(update_notice_text(
                version,
                changes.as_deref(),
                &release_page,
            ))
            .await
            {
                return;
            }
            info!(version, "Told the admin assistant about the update");
        }
    }
}

/// The release's text, read while the notice is composed: a fetch that failed before the restart
/// does not decide what it says.
async fn changelog_at_notice_time(version: &str) -> Option<String> {
    // The client's own deadline is the update transport's generous one; what bounds this read is
    // [`CHANGELOG_TIMEOUT`] inside the fetch.
    let client = match crate::util::http::build_download_client(DOWNLOAD_TIMEOUT) {
        Ok(client) => client,
        Err(e) => {
            warn!(error = %e, "Could not build the client that reads the release's text");
            return None;
        }
    };
    fetch_release_changelog(&client, version).await
}

/// The URL of a release's text — the release body's own text, published as an asset so an update
/// can take it down before the restart and a start without one can still read it.
fn changelog_url(base: &str, version: &str) -> String {
    format!("{base}/releases/download/v{version}/changelog.txt")
}

/// The release page of `version` — what the notice names when it cannot carry the text.
fn release_page_url(base: &str, version: &str) -> String {
    format!("{base}/releases/tag/v{version}")
}

/// How long the release text may take before the update or the notice goes on without it.
const CHANGELOG_TIMEOUT: Duration = Duration::from_secs(5);

/// Read a release's text, if it carries one. A missing asset and an empty one are both `None`, and
/// nothing but `None` is remembered.
async fn fetch_release_changelog(client: &reqwest::Client, version: &str) -> Option<String> {
    let url = changelog_url(&release_base_url(), version);
    let fetch = async {
        let response = match client.get(&url).send().await {
            Ok(response) => response,
            Err(e) => {
                info!(url = %url, error = %e, "The release's text could not be fetched");
                return None;
            }
        };
        if !response.status().is_success() {
            info!(url = %url, status = %response.status(), "The release carries no text");
            return None;
        }
        let body = match response.text().await {
            Ok(body) => body,
            Err(e) => {
                info!(url = %url, error = %e, "The release's text could not be read");
                return None;
            }
        };
        let body = body.trim();
        (!body.is_empty()).then(|| body.to_string())
    };
    if let Ok(changes) = tokio::time::timeout(CHANGELOG_TIMEOUT, fetch).await {
        changes
    } else {
        info!(url = %url, "The release's text took too long to fetch");
        None
    }
}

/// Record the release's text for the first start of `version`, while the update still runs:
/// that start may be offline.
async fn capture_update_announcement(
    store: &crate::config_db::ConfigStore,
    version: &str,
    changes: Option<String>,
) {
    // A list already recorded for this version is never replaced, and an unreadable record is never
    // written over: a list that came down must not be lost to a later empty fetch.
    match pending_changelog(store, version).await {
        Ok(Some(pending)) if pending.changes.is_some() => {
            debug!(version, "The release's text is already captured");
            return;
        }
        Ok(_) => {}
        Err(e) => {
            warn!(error = %e, "Could not read the captured update text — it is left alone");
            return;
        }
    }
    let pending = PendingChangelog {
        version: version.to_string(),
        changes,
    };
    let value = match serde_json::to_string(&pending) {
        Ok(value) => value,
        Err(e) => {
            warn!(error = %e, "Could not encode the update text");
            return;
        }
    };
    if let Err(e) = store.set_kv(UPDATE_PENDING_CHANGELOG_KV_KEY, &value).await {
        warn!(error = %e, "Could not record the update text");
    }
}

/// The target every partly-finished update is recorded under: durable, since the process restarts
/// moments later, one row per reason.
const UPDATE_UNFINISHED_TARGET: &str = "mahbot::self_update";
const UPDATE_UNFINISHED_MESSAGE: &str = "the update could not be completed in full";

struct UnfinishedStep {
    /// The whole of what is recorded — never a path or anything from the owner's environment.
    reason: &'static str,
    /// A step that stops the update is already reported by the ordinary failure line; a step the
    /// update goes on past would otherwise be told nowhere.
    stops_update: bool,
}

/// The standard per-user programs directory could not be written to. The copy already there keeps
/// working.
const STANDARD_DIR_UNUSABLE: UnfinishedStep = UnfinishedStep {
    reason: "the standard per-user programs directory could not be written to",
    stops_update: true,
};

/// A second copy of the product — the one this instance came from — could not be removed.
const SECOND_COPY_REMAINS: UnfinishedStep = UnfinishedStep {
    reason: "a second copy of the product could not be taken away",
    stops_update: false,
};

/// Record a partly-finished update durably and tell the admin once; it writes into the logs store
/// because the path calls `exit(0)`. The notice goes out only for a row this call wrote, and not
/// when the ordinary failure line already names the same step ([`UnfinishedStep::stops_update`]).
async fn record_update_unfinished(step: UnfinishedStep) {
    let recorded = crate::logs::record_issue_once(
        UPDATE_UNFINISHED_MESSAGE,
        step.reason,
        UPDATE_UNFINISHED_TARGET,
        serde_json::json!({}),
    )
    .await;
    match recorded {
        crate::logs::IssueWrite::Written => {}
        crate::logs::IssueWrite::AlreadyRecorded => return,
        // This path exits right after, so this line names the loss the shared writer does not.
        crate::logs::IssueWrite::NotRecorded => {
            warn!(
                reason = step.reason,
                "an unfinished update could not be recorded in the Issues view"
            );
            return;
        }
    }
    if step.stops_update {
        return;
    }
    let message = format!("⚠️ {UPDATE_UNFINISHED_MESSAGE}: {}.", step.reason);
    notify_admin(&message).await;
}

/// Set while [`execute_update`] runs its finalizing window (drain through `exit(0)`). The GUI exit
/// path waits ([`update_is_finalizing`]) instead, so a quit or SIGINT cannot abort the checkpoint
/// and leave the instance down.
static UPDATE_FINALIZING: AtomicBool = AtomicBool::new(false);

#[must_use]
pub fn update_is_finalizing() -> bool {
    UPDATE_FINALIZING.load(Ordering::SeqCst)
}

/// Verify `cargo` is on PATH, with an error naming what it was needed for. The build-from-sources
/// path only.
async fn verify_cargo_on_path(action: &str) -> Result<()> {
    let mut cmd = tokio::process::Command::new("cargo");
    #[cfg(windows)]
    cmd.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
    let status = cmd
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .await;
    match status {
        Ok(status) if status.success() => Ok(()),
        _ => anyhow::bail!("cargo not found on PATH — cannot {action}"),
    }
}

/// Execute a self-update, dispatching on the update mode. Callers claim the in-progress flag first,
/// except the environment hook, which `UPDATE_MUTEX` alone serializes. `auto_target` is the
/// unattended release, remembered as failed *before* the flag is cleared so no check can start
/// another attempt for it in between. On success this never returns.
pub(crate) async fn execute_update(auto_target: Option<&semver::Version>) -> Result<()> {
    let Some(_guard) = UPDATE_MUTEX.try_lock().ok() else {
        anyhow::bail!("{UPDATE_IN_PROGRESS_MSG}");
    };
    update_cache().in_progress.store(true, Ordering::SeqCst);
    let result = match update_mode() {
        UpdateMode::SourceTree => execute_source_tree_update().await,
        UpdateMode::Downloaded => execute_downloaded_update(auto_target).await,
    };
    if result.is_err() {
        if let Some(target) = auto_target {
            record_auto_update_failure(target);
        }
        update_cache().in_progress.store(false, Ordering::SeqCst);
    }
    result
}

/// Drive a whole update with no window, when a version was named through [`UPDATE_TO_VERSION_ENV`]:
/// returns unless it differs from the running one *and* this copy downloads updates. The hook
/// terminates by itself: the replacement sees the named version as its own and does nothing.
pub async fn run_env_named_update() {
    if update_target_override().is_none() || update_mode() != UpdateMode::Downloaded {
        return;
    }
    if !crate::shutdown::sleep_or_shutdown_or_drain(UNATTENDED_SETTLE).await {
        return;
    }
    if let Err(e) = execute_update(None).await {
        error!(error = %e, "The update to the version named in the environment did not complete");
    }
}

async fn execute_source_tree_update() -> Result<()> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let cargo_toml = manifest_dir.join("Cargo.toml");
    if !cargo_toml.is_file() {
        anyhow::bail!(
            "Self-update is not available on this installation. \
             Cargo.toml not found at {}. \
             Self-update only works when running from the original build checkout directory.",
            cargo_toml.display()
        );
    }

    verify_cargo_on_path("build from source").await?;

    notify_admin("🔄 Update started — building from source…").await;

    // Held in scope so a failure RAII-cleans them; `exit(0)` bypasses RAII, so the finalize tail
    // removes them before the lock release.
    let temp_install_root =
        tempfile::tempdir().context("Failed to create temp install root for self-update")?;
    let temp_build_dir =
        tempfile::tempdir().context("Failed to create temp build dir for self-update")?;
    let install_root = temp_install_root.path().to_path_buf();
    let build_dir = temp_build_dir.path().to_path_buf();

    // The build never touches the repo's `target/` (which would overwrite a running
    // `target/release` artifact), and cwd is the storage root — guaranteed writable, unlike the
    // launch dir.
    run_cargo_with_timeout(
        &[
            OsStr::new("install"),
            OsStr::new("--path"),
            manifest_dir.as_os_str(),
            OsStr::new("--root"),
            install_root.as_os_str(),
            OsStr::new("--locked"),
            OsStr::new("--target-dir"),
            build_dir.as_os_str(),
        ],
        &crate::config::CONFIG.global_storage_root(),
        Duration::from_hours(1),
        "cargo install --path --locked",
        &CargoStep {
            toast_head: "Build failed",
            admin_head: "Failed to build from source",
        },
    )
    .await?;

    let fresh_binary = temp_bin_path(&install_root);
    finalize_source_tree_update(&fresh_binary, vec![install_root, build_dir]).await
}

/// The downloaded-copy self-update: fetch this system's release file, extract it, install it,
/// restart. `pinned` is the unattended release.
async fn execute_downloaded_update(pinned: Option<&semver::Version>) -> Result<()> {
    if let Some(reason) = absent_release_file().await {
        anyhow::bail!("{reason} — no update was made.");
    }

    // The pinned release is taken outright, as is one named through [`UPDATE_TO_VERSION_ENV`]; the
    // ordinary path only moves forward.
    let target = if let Some(pinned) = pinned {
        pinned.clone()
    } else if let Some(named) = update_target_override() {
        named
    } else {
        let latest = fetch_latest_release_version().await?.ok_or_else(|| {
            anyhow!("The newest published MahBot version could not be determined.")
        })?;
        let current = current_version()?;
        anyhow::ensure!(
            latest > current,
            "The newest published MahBot version {latest} is not newer than the running \
             {current} — no update was made."
        );
        latest
    };

    // The file the new version goes in place of — or is placed at: the standard per-user programs
    // location the install scripts use. A location that cannot be resolved is the same failing step
    // as a failed placement.
    let Some(dest) = crate::util::managed_bin::mahbot_install_dir()
        .map(|dir| dir.join(crate::util::managed_bin::product_file_name()))
    else {
        record_update_unfinished(STANDARD_DIR_UNUSABLE).await;
        anyhow::bail!("The standard install location could not be resolved — no update was made.");
    };

    notify_admin("🔄 Update started — downloading the new version…").await;

    let temp_dir = tempfile::tempdir().context("Failed to create temp dir for self-update")?;
    let (os, arch) = crate::util::managed_bin::host_os_arch().map_err(|e| anyhow!("{e}"))?;
    let name = asset_name(&target, os, arch);
    let url = asset_url(&release_base_url(), &target, os, arch);
    let version = target.to_string();
    let client = crate::util::http::build_download_client(DOWNLOAD_TIMEOUT)
        .context("Failed to build the download client for self-update")?;
    let archive = temp_dir.path().join(&name);
    // The release text comes down with the archive so the start after the restart, which may be
    // offline, still has it.
    let (downloaded, changes) = tokio::join!(
        crate::util::http::download_verified(
            &client,
            &url,
            &archive,
            "",
            Some(DOWNLOAD_TIMEOUT),
            crate::util::http::DownloadSizeCheck::Exact,
            |_, _| {},
        ),
        fetch_release_changelog(&client, &version),
    );
    downloaded.with_context(|| format!("Failed to download {name}"))?;
    let extract = if os == "windows" {
        crate::util::managed_bin::extract_single_file_zip
    } else {
        crate::util::managed_bin::extract_single_file_tar_gz
    };
    let fresh = extract(
        &archive,
        temp_dir.path(),
        crate::util::managed_bin::product_file_name(),
    )
    .map_err(|e| anyhow!("Failed to extract {name}: {e}"))?;

    // When the running file IS the standard location the swap rewrites it in place; otherwise this
    // copy "moves itself" there.
    let current_exe = std::env::current_exe().context("Failed to resolve current_exe()")?;
    let (spawn_path, relocated) = if crate::util::canonical_or_self(&current_exe)
        == crate::util::canonical_or_self(&dest)
    {
        if let Err(e) = self_replace::self_replace(&fresh) {
            record_update_unfinished(STANDARD_DIR_UNUSABLE).await;
            return Err(e).with_context(|| format!("Failed to swap binary at {}", fresh.display()));
        }
        (current_exe, false)
    } else {
        if let Err(reason) = crate::util::managed_bin::place_extracted(&fresh, &dest) {
            record_update_unfinished(STANDARD_DIR_UNUSABLE).await;
            anyhow::bail!("Could not put the new version at the standard location: {reason}");
        }
        (dest.clone(), true)
    };

    // Remove the copy a working installation must not leave behind — this instance's own — retried
    // every update. The running image needs `self_delete`; a leftover is recorded durably, never
    // fatal.
    if relocated && let Err(e) = self_replace::self_delete() {
        debug!(error = %e, "Could not remove the copy this instance came from");
        record_update_unfinished(SECOND_COPY_REMAINS).await;
    }

    capture_update_announcement(crate::config_db::store(), &version, changes).await;

    notify_admin(UPDATE_DOWNLOAD_COMPLETE_MSG).await;
    notify_admin(UPDATE_RESTART_MSG).await;

    // The temp dir is never the spawn target: that is always the file the update left in place.
    finalize_update_and_restart(&spawn_path, vec![temp_dir.path().to_path_buf()]).await
}

fn temp_bin_path(install_root: &Path) -> PathBuf {
    install_root
        .join("bin")
        .join(crate::util::managed_bin::product_file_name())
}

/// The build-from-sources tail: validate the fresh binary is non-empty (an empty swap would strand
/// the instance), capture `current_exe()` BEFORE the swap — it is the restart target — swap via
/// `self_replace` (the fresh file must differ from the running exe, as Windows requires), notify,
/// then hand off to [`finalize_update_and_restart`], which removes `cleanup_paths` (`exit(0)`
/// bypasses RAII).
async fn finalize_source_tree_update(
    fresh_binary: &Path,
    cleanup_paths: Vec<PathBuf>,
) -> Result<()> {
    let len = fs::metadata(fresh_binary)
        .with_context(|| format!("Freshly built binary missing at {}", fresh_binary.display()))?
        .len();
    if len == 0 {
        anyhow::bail!(
            "Freshly built binary at {} is empty",
            fresh_binary.display()
        );
    }

    let current_exe = std::env::current_exe().context("Failed to resolve current_exe()")?;

    self_replace::self_replace(fresh_binary)
        .with_context(|| format!("Failed to swap binary at {}", fresh_binary.display()))?;

    // Both before the shutdown in [`finalize_update_and_restart`]: the owner's channels must still
    // be live.
    notify_admin(UPDATE_BUILD_COMPLETE_MSG).await;
    notify_admin(UPDATE_RESTART_MSG).await;

    finalize_update_and_restart(&current_exe, cleanup_paths).await
}

/// Shared finalize tail for both update paths: graceful drain, the final checkpoint, temp-dir
/// removal, instance-lock release, spawn of the replacement, and `exit(0)`. `spawn_path` is the
/// working file the update left in place. The ordering is load-bearing and MUST NOT be rearranged:
///
/// 1. The FULL drain (like the tray's quit, not fast-cancel): in-flight agents finish their round
///    and the drain-watch fires the global token. The GUI stays up with input disabled and its exit
///    path waits ([`update_is_finalizing`]), so nothing can abort this at the checkpoint; agents
///    that cannot finish stay `status='launched'` and boot-resume, and
///    `chrome_release::flush_ended_run_chrome_releases` releases what ended runs left queued.
/// 2. Checkpoint all databases BEFORE releasing the lock or spawning: `exit(0)` bypasses
///    destructors, so the writing connections are never formally closed. A detached statement can
///    answer the TRUNCATE blocked — a warn, and the replacement replays the journal.
/// 3. Remove the temp update roots BEFORE releasing the lock or spawning: the (potentially
///    multi-GB) deletion completes while the old process still holds Turso's open-time fcntl locks,
///    which a booting child would trip over. Safe before the spawn because the target is ALWAYS the
///    working file (macOS `syspolicyd` SIGKILLs a child whose binary is deleted).
/// 4. Release the instance lock so the child can acquire it.
/// 5. Under the installer's systemd unit, exec the new binary in place ([`exec_in_place`]) and
///    never return: the unit's main process is this one, so the service survives only if the PID
///    does. A failed exec keeps the old image and returns `Err` — no detached replacement is
///    spawned then, since it would run outside the unit the old process left.
/// 6. Otherwise spawn the new instance marked as the update hand-off ([`HANDOFF_ENV`]).
/// 7. `exit(0)`.
///
/// On spawn failure the process stays alive and returns `Err`, its temp roots already gone.
async fn finalize_update_and_restart(spawn_path: &Path, cleanup_paths: Vec<PathBuf>) -> Result<()> {
    UPDATE_FINALIZING.store(true, Ordering::SeqCst);
    crate::shutdown::drain_begin();
    let token = crate::shutdown::shutdown_token();
    token.cancelled().await;
    crate::tools::chrome_release::flush_ended_run_chrome_releases().await;

    crate::db::checkpoint::checkpoint_all_databases().await;

    for path in &cleanup_paths {
        if let Err(e) = fs::remove_dir_all(path) {
            warn!(
                error = %e,
                path = %path.display(),
                "Could not remove temp update root"
            );
        }
    }

    // The local Bot API server is a child and this exit runs no destructors: stop it BEFORE the
    // lock is released, so no replacement adopts it.
    crate::telegram_bot_api::stop_for_exit().await;

    // Same for every local MCP server: this exit runs no destructors, so stop them before the lock.
    crate::mcp::supervisor::stop_for_update().await;

    release_instance_lock().await;

    // Under the installer's system unit the replacement has to be this very process: a detached
    // child would leave the unit inactive.
    #[cfg(unix)]
    {
        if crate::autostart::system_unit_installed() {
            crate::channels::chat_draft::flush_global();
            let e = exec_in_place(spawn_path);
            error!(error = %e, "The new binary could not be executed in place — keeping the current image");
            UPDATE_FINALIZING.store(false, Ordering::SeqCst);
            if let Err(lock_err) = reacquire_instance_lock().await {
                error!(%lock_err, "Failed to re-acquire instance lock after a failed exec");
            }
            return Err(
                anyhow::Error::from(e).context("Failed to exec the new binary after update")
            );
        }
    }

    if let Err(e) = spawn_new_instance_from(spawn_path) {
        // The process stays alive unless an exit request arrived during the finalizing window, so
        // the flag is cleared and the lock re-acquired.
        UPDATE_FINALIZING.store(false, Ordering::SeqCst);
        if let Err(lock_err) = reacquire_instance_lock().await {
            error!(%lock_err, "Failed to re-acquire instance lock after spawn failure");
        }
        return Err(e);
    }

    // `exit(0)` runs no destructors, and a notification-area icon its owner never removed stays
    // behind as a stale one; the removal is bounded.
    crate::channels::chat_draft::flush_global();
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    crate::tray::remove();
    std::process::exit(0);
}

struct CargoStep {
    toast_head: &'static str,
    admin_head: &'static str,
}

impl CargoStep {
    /// The failure for a step that reported `body` — the text after the head, separator included.
    fn failure(&self, body: String) -> anyhow::Error {
        anyhow::Error::new(CargoStepFailure {
            toast_head: self.toast_head,
            admin_head: self.admin_head,
            body,
        })
    }
}

/// A failed cargo step: one `body` under two heads — `Display` for the desktop toast,
/// [`update_failure_notification`] for the chat.
#[derive(Debug)]
struct CargoStepFailure {
    toast_head: &'static str,
    admin_head: &'static str,
    body: String,
}

impl std::fmt::Display for CargoStepFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}{}", self.toast_head, self.body)
    }
}

impl std::error::Error for CargoStepFailure {}

/// Run a long-running cargo subcommand with a timeout — the build-from-sources path's only cargo
/// runner. `args` are `&OsStr` so paths and flags pass without a Unicode assumption; `label` names
/// the step in logs and error messages, `step` the heads a failure is reported under. The caller
/// passes `--target-dir` explicitly and inherited `CARGO_TARGET_DIR` is stripped anyway, so no
/// stray value can redirect the build; `CARGO_HOME` is NOT stripped — the child needs it for the
/// toolchain. On failure the error returns with no admin notification.
async fn run_cargo_with_timeout(
    args: &[&OsStr],
    cwd: &Path,
    timeout: Duration,
    label: &str,
    step: &CargoStep,
) -> Result<()> {
    info!("Starting {label} in {}", cwd.display());
    let mut cmd = tokio::process::Command::new("cargo");
    #[cfg(windows)]
    cmd.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);

    let cargo_result = tokio::time::timeout(
        timeout,
        cmd.args(args)
            .current_dir(cwd)
            // Strip any inherited CARGO_TARGET_DIR so a stray value can never redirect the build.
            .env_remove("CARGO_TARGET_DIR")
            // kill_on_drop: a timed-out cargo child must die rather than keep compiling, and an
            // orphaned `cargo install` could even swap the binary after the instance reported
            // "timed out".
            .kill_on_drop(true)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output(),
    )
    .await;

    match cargo_result {
        Err(_elapsed) => Err(step.failure(format!(
            ": {label} timed out after {} minutes",
            timeout.as_secs() / 60
        ))),
        Ok(Err(e)) => Err(step.failure(format!(": could not start cargo: {e}"))),
        Ok(Ok(output)) if !output.status.success() => {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let stdout = String::from_utf8_lossy(&output.stdout);
            let combined = format!("stdout:\n{stdout}\nstderr:\n{stderr}");
            let truncated = truncate_to_last_64k_chars(&combined);
            Err(step.failure(format!(":\n```\n{truncated}\n```")))
        }
        Ok(Ok(_)) => {
            info!("{label} completed successfully");
            Ok(())
        }
    }
}

/// Send a notification to the admin on every bound channel. A failed send is logged and left alone,
/// and this never waits.
pub async fn notify_admin(message: &str) {
    if let Err(e) = crate::channels::notify_user(message).await {
        error!(error = %e, "Failed to send update notification to admin");
    }
}

/// Compose the update-failure text: the marker plus one plain statement of what failed. A failed
/// cargo step names itself. Shared by the three user-facing entry points, so the `/update` command,
/// the button and the unattended trigger report the same line.
pub(crate) fn update_failure_notification(err: &anyhow::Error) -> String {
    let statement = match err.downcast_ref::<CargoStepFailure>() {
        Some(failure) => format!("{}{}", failure.admin_head, failure.body),
        None => format!("{err:#}"),
    };
    format!("❌ {statement}")
}

/// Report a failed update to the admin: the shared failure line as a durable chat notice row and to
/// every bound admin channel, so a dashboard-only instance still keeps a visible trace.
pub(crate) async fn report_update_failure(err: &anyhow::Error) {
    announce_update_failure(&update_failure_notification(err)).await;
}

/// Persist an update-failure line as a chat notice row and send it to every bound admin channel.
async fn announce_update_failure(failure: &str) {
    crate::channels::post_notice(crate::users::ADMIN_USER_NAME, "gui", failure, None).await;
    notify_admin(failure).await;
}

/// The ordinary "back online" start-up line, naming the running version's build — what says the
/// version that came up is the new one.
#[must_use]
pub fn back_online_message(started_paused: bool) -> String {
    let message = format!("✅ MahBot is back online — running v{VERSION}");
    if started_paused {
        format!("{message}\nStarted paused — every managed workspace is on pause.")
    } else {
        message
    }
}

/// Tell the owner this process is up. The notice waits for the owner's channels first: a listener
/// prepares what it needs — the self-hosted server installs and starts before the channel registers
/// — so such a start opens a window in which nothing can be sent. That wait is this notice's own
/// ([`notify_admin`] must not wait), and it ends with the process or with a channel reporting
/// itself not ready, which is sent to anyway.
pub async fn announce_startup(started_paused: bool) {
    if !crate::channels::wait_for_user_delivery().await {
        return;
    }
    notify_admin(&back_online_message(started_paused)).await;
}

/// Reply when a command needs the admin, shared by the bin's dispatch and `/update` to agree.
pub const ADMIN_ONLY_CMD_MSG: &str = "This command is only available to the admin.";

/// Reply when an update is already running.
pub const UPDATE_IN_PROGRESS_MSG: &str =
    "An update is already in progress. Please wait for it to complete.";

/// Reply when no update is available.
pub const UPDATE_UNAVAILABLE_MSG: &str = "No update is available at the moment.";

/// Reply when an update was claimed and started.
pub const UPDATE_TRIGGERED_MSG: &str =
    "✅ Update triggered — it will run in the background and restart the daemon when complete.";

/// Request an update: refuse when one is in progress or none is available; else claim and run it
/// in the background. `origin` is the invoking channel and target for a post-spawn failure
/// fallback. NO confirmation modal — invoking the operation is sufficient. The caller has already
/// checked the requester is the admin.
pub(crate) async fn request_update(origin: Option<(&str, &str)>) -> crate::surface::UpdateOutcome {
    use crate::surface::UpdateOutcome;
    let availability = update_availability();
    if availability.in_progress {
        return UpdateOutcome::InProgress;
    }
    if !should_show_update(availability) {
        return UpdateOutcome::Unavailable;
    }
    // Synchronous pre-check so the early-failure answer is guaranteed before the update is
    // spawned. Only a source copy needs cargo.
    if update_mode() == UpdateMode::SourceTree
        && let Err(e) = verify_cargo_on_path("perform the update").await
    {
        return UpdateOutcome::CargoMissing {
            reason: format!("{e}"),
        };
    }
    // Claimed before spawning, closing the TOCTOU with `UPDATE_MUTEX.try_lock` inside
    // `execute_update`.
    if !claim_update_start() {
        return UpdateOutcome::InProgress;
    }
    let origin = origin.map(|(channel, target)| (channel.to_string(), target.to_string()));
    tokio::spawn(async move {
        if let Err(e) = execute_update(None).await {
            error!(error = %e, "The requested update did not complete");
            let failure = update_failure_notification(&e);
            announce_update_failure(&failure).await;
            if let Some((channel, target)) = origin {
                let reached = crate::users::store()
                    .get_user_channels(crate::users::ADMIN_USER_NAME)
                    .await
                    .unwrap_or_default()
                    .iter()
                    .any(|binding| {
                        binding.channel == channel
                            && binding.reply_target.as_deref() == Some(target.as_str())
                    });
                if !reached {
                    let _ = crate::channels::send_text(&channel, &target, &failure).await;
                }
            }
        }
    });
    UpdateOutcome::Requested
}

/// The argv a replacement is started with: the launcher's mode, never the old argv — a word with no
/// entry point would be refused.
fn handoff_args() -> Vec<std::ffi::OsString> {
    let launch = std::env::args_os().nth(1);
    match crate::cli::entry_point(launch.as_deref().and_then(std::ffi::OsStr::to_str)) {
        Some(crate::cli::EntryPoint::Paused) => vec!["paused".into()],
        _ => Vec::new(),
    }
}

/// Mark a replacement command as the update hand-off ([`HANDOFF_ENV`]) and as the replacement of
/// a hidden window when the one it replaces was hidden ([`START_HIDDEN_ENV`]) — the environment
/// both hand-off paths share.
fn mark_handoff(cmd: &mut std::process::Command) {
    cmd.env(HANDOFF_ENV, "1");
    cmd.env(
        START_HIDDEN_ENV,
        if crate::gui::app_window::hidden() {
            "1"
        } else {
            "0"
        },
    );
}

/// Hand this process over to the new binary, keeping the PID — how an update restarts a service
/// under a systemd unit: a unit tracks its main process by PID, so handing over to a detached child
/// would see the unit go inactive and a later `systemctl start` refused by the lock just released.
/// `exec` swaps the image under the same PID — hence no `setsid` and no redirection, unlike
/// [`spawn_new_instance_from`]. Returns only on failure.
#[cfg(unix)]
fn exec_in_place(binary_path: &Path) -> std::io::Error {
    use std::os::unix::process::CommandExt as _;

    let args = handoff_args();
    info!(
        program = %binary_path.display(),
        args = ?args,
        "Executing the new binary in place"
    );

    let mut cmd = std::process::Command::new(binary_path);
    cmd.args(&args);
    mark_handoff(&mut cmd);
    // `exec` closes nothing it was not told to: the new image inherits the store connections, the
    // CDC writer and the IPC listener.
    #[cfg(target_os = "linux")]
    close_inherited_descriptors_on_exec();
    // The standard streams are the capture pipe, whose reading end belongs to this image: the
    // replacement must start with the streams this launch had. The capture is only suspended — an
    // `exec` that fails puts it back.
    let held = crate::trace::suspend_capture();
    let error = cmd.exec();
    if let Some(held) = held {
        crate::trace::resume_capture(&held);
    }
    error
}

/// Mark every descriptor above stderr close-on-exec, so the replacement starts with a fresh
/// process's descriptor table. A flag rather than a close: a failed `exec` leaves the old image
/// running with everything it needs.
#[cfg(target_os = "linux")]
fn close_inherited_descriptors_on_exec() {
    let Ok(entries) = std::fs::read_dir("/proc/self/fd") else {
        return;
    };
    for entry in entries.flatten() {
        let Some(fd) = entry
            .file_name()
            .to_str()
            .and_then(|name| name.parse::<libc::c_int>().ok())
        else {
            continue;
        };
        if fd <= 2 {
            continue;
        }
        // SAFETY: `fcntl` on this process's own descriptor table; nothing changes until an `exec`
        // runs.
        unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) };
    }
}

/// Spawn the new mahbot instance as an independent child from `binary_path` — always the working
/// file the update left in place, never a temp root. The child is marked as the update hand-off
/// ([`HANDOFF_ENV`]) and as the replacement of a hidden window when the one it replaces was hidden
/// ([`START_HIDDEN_ENV`]). It inherits the launcher's mode — `paused` when the old process was
/// started paused — and never the old argv: a word this binary has no entry point for would be
/// refused and the service would not come back.
///
/// Both platforms get null stdin/stdout/stderr — the replacement installs its own capture into
/// `<root>/trace.log`; Unix adds `setsid`, so a hangup aimed at the replaced instance's session
/// cannot reach the replacement, and Windows adds `CREATE_NO_WINDOW`.
///
/// `CREATE_NO_WINDOW` is inert here (the binary is built windowed), but stays because the shell
/// module's spawn tripwire requires it at every production spawn site. `DETACHED_PROCESS` is
/// deliberately *not* set: a windowed image has no console to inherit and none would be created,
/// so the flag would change nothing.
fn spawn_new_instance_from(binary_path: &Path) -> Result<()> {
    let args = handoff_args();

    info!(
        program = %binary_path.display(),
        args = ?args,
        "Spawning new mahbot instance"
    );

    let mut cmd = std::process::Command::new(binary_path);
    cmd.args(&args);
    mark_handoff(&mut cmd);

    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
    }

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // A session of its own, so a hangup aimed at the replaced instance's session cannot reach
        // the replacement (the Bot API server child has one for the same reason).
        //
        // SAFETY: `setsid_in_child` is async-signal-safe and the only call between fork and exec.
        unsafe {
            cmd.pre_exec(crate::util::setsid_in_child);
        }
    }

    match cmd.spawn() {
        Ok(child) => {
            info!(pid = child.id(), "Spawned new mahbot instance");
            Ok(())
        }
        Err(e) => {
            warn!(
                error = %e,
                "New instance spawn failed — keeping current instance alive"
            );
            Err(anyhow::Error::from(e).context("Failed to spawn new instance after update"))
        }
    }
}

/// The most failure output kept, in characters.
const TAIL_CHARS: usize = 64 * 1024;

/// Hard byte guard for the kept tail: UTF-8 takes at most four bytes per character, so a tail
/// within [`TAIL_CHARS`] always fits.
const TAIL_BYTES: usize = TAIL_CHARS * 4;

/// Keep the last [`TAIL_CHARS`] characters of a failing command's output, marking the cut.
fn truncate_to_last_64k_chars(s: &str) -> String {
    let total = s.chars().count();
    if total <= TAIL_CHARS {
        return s.to_string();
    }
    let start = s
        .char_indices()
        .nth(total - TAIL_CHARS)
        .map_or(s.len(), |(index, _)| index);
    let mut tail = &s[start..];
    // Hard byte guard: a tail within TAIL_CHARS characters always fits.
    if tail.len() > TAIL_BYTES {
        tail = crate::util::truncate_bytes(tail, TAIL_BYTES);
    }
    format!("[…output truncated; showing last {TAIL_CHARS} characters…]\n{tail}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::lock::{lock_file_path, try_flock};

    #[test]
    fn the_failure_tail_is_budgeted_in_characters() {
        let at_budget = "😀".repeat(TAIL_CHARS);
        assert_eq!(
            truncate_to_last_64k_chars(&at_budget),
            at_budget,
            "a tail at the character budget is kept whole"
        );
        let over = format!("{}tail", "😀".repeat(TAIL_CHARS));
        let truncated = truncate_to_last_64k_chars(&over);
        assert!(
            truncated.contains(&format!("showing last {TAIL_CHARS} characters")),
            "the marker states characters: {truncated}"
        );
        let tail = truncated.rsplit_once('\n').expect("marker and tail").1;
        assert_eq!(tail.chars().count(), TAIL_CHARS);
        assert!(tail.ends_with("tail"), "the last characters are kept");
        assert!(tail.len() <= TAIL_BYTES, "the byte guard holds");
    }

    #[test]
    fn test_try_acquire_lock_held_free() {
        let dir = tempfile::tempdir().unwrap();
        let lock_path = lock_file_path(dir.path());

        let holder = open_lock_file(&lock_path).unwrap();
        assert!(try_flock(&holder).unwrap(), "First flock should succeed");
        let contender = open_lock_file(&lock_path).unwrap();
        assert!(
            !try_flock(&contender).unwrap(),
            "Second flock should fail (already locked)"
        );

        assert!(
            try_acquire_lock(&lock_path).unwrap().is_none(),
            "Should return None when lock is held"
        );

        // The explicit release the update hand-off relies on frees the lock while the holder's
        // handle is still open.
        holder.unlock().expect("unlock the held lock file");
        assert!(
            try_flock(&contender).unwrap(),
            "After the explicit unlock, the contender must acquire the lock"
        );

        drop(holder);
        drop(contender);
        assert!(
            lock_becomes_free(&lock_path).expect("lock the released lock file"),
            "After release, the lock must be acquirable again"
        );
    }

    /// Tripwire: the window comes up on a user's gesture or a second launch, and nothing else. It
    /// is a source scan, not a proof: line comments are skipped and block comments are not, and the
    /// patterns are spelled split so the table cannot match itself.
    #[test]
    fn only_a_gesture_or_a_launch_raises_the_window() {
        const WINDOW: &[&str] = &["src/gui/app_window.rs"];
        let patterns = [
            (concat!("window_requests::", "show()"), &["src/tray.rs"][..]),
            (
                concat!("window_requests::", "raise()"),
                &["src/db/ipc.rs"][..],
            ),
            (concat!("app_window::", "raise()"), &["src/gui/mod.rs"][..]),
            (concat!("Mode::", "Windowed"), WINDOW),
            (concat!("gain_", "focus"), WINDOW),
        ];
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut violations: Vec<String> = Vec::new();
        for file in crate::util::test::rs_files_under(&root.join("src")) {
            let rel = crate::util::test::rel_source_path(root, &file);
            let content = std::fs::read_to_string(&file).expect("read source file");
            let code_only: String = content
                .lines()
                .filter(|line| !line.trim_start().starts_with("//"))
                .collect::<Vec<_>>()
                .join("\n");
            for (pattern, allowed) in patterns {
                if !allowed.contains(&rel.as_str()) && code_only.contains(pattern) {
                    violations.push(format!("{rel}: {pattern}"));
                }
            }
        }
        assert!(
            violations.is_empty(),
            "the window comes up on a user's gesture or on a second launch of the product, and \
             nothing else: the tray icon's click, the dashboard's boot rescue when a hidden window \
             has no tray to bring it back, and a launch asking the running copy — which raises it \
             through the instance's own dashboard, never from the launching process. A reopen of \
             the application must not raise it, and neither must a message on the channel bus.\n{}",
            violations.join("\n")
        );
    }

    /// The hand-off wait takes the location on the explicit `unlock` with the handle still open —
    /// what [`FlockGuard::release`] does, and why it does not rely on the close.
    #[test]
    fn wait_for_handoff_takes_the_released_location() {
        let dir = tempfile::tempdir().unwrap();
        let path = lock_file_path(dir.path());
        let holder = open_lock_file(&path).unwrap();
        assert!(
            try_flock(&holder).unwrap(),
            "the outgoing instance must hold the location"
        );

        let releaser = std::thread::spawn(move || {
            std::thread::sleep(HANDOFF_POLL_INTERVAL * 2);
            holder.unlock().expect("release the location");
            holder
        });

        let taken =
            wait_for_handoff(&path).expect("a marked instance must take the released location");
        assert!(
            location_is_held(&path),
            "the wait must leave the location held"
        );

        // The outgoing handle is closed only now: the wait's own handle holds the lock.
        drop(releaser.join().unwrap());
        assert!(
            location_is_held(&path),
            "the lock taken by the wait must survive the outgoing handle's close"
        );
        drop(taken);
    }

    /// A takeover wait takes the lock when the old instance releases it in time, and gives up after
    /// its bound with a sentence naming that the instance did not stop.
    #[test]
    fn a_takeover_wait_outlasts_the_release_and_gives_up_after_its_bound() {
        let dir = tempfile::tempdir().unwrap();
        let path = lock_file_path(dir.path());
        let holder = open_lock_file(&path).unwrap();
        assert!(
            try_flock(&holder).unwrap(),
            "the old instance must hold the location"
        );

        assert!(
            wait_for_lock(&path, Duration::ZERO).unwrap().is_none(),
            "a held lock is not taken before the bound"
        );
        let sentence = takeover_timeout_line();
        assert!(
            sentence.contains("did not stop") && sentence.contains("ended manually"),
            "the timeout sentence says the instance did not stop: {sentence}"
        );

        let releaser = std::thread::spawn(move || {
            std::thread::sleep(HANDOFF_POLL_INTERVAL * 2);
            holder.unlock().expect("release the location");
            holder
        });
        let taken = wait_for_lock(&path, Duration::from_secs(5))
            .expect("the wait must not error")
            .expect("the wait takes the released location");
        assert!(
            location_is_held(&path),
            "the wait must leave the location held"
        );
        drop(releaser.join().unwrap());
        assert!(
            location_is_held(&path),
            "the lock taken by the wait must survive the outgoing handle's close"
        );
        drop(taken);
    }

    fn location_is_held(path: &Path) -> bool {
        !try_flock(&open_lock_file(path).unwrap()).unwrap()
    }

    /// Poll for `path` to become lockable again, for up to ~2s: every `Command::spawn` in the suite
    /// forks and carries this process's open file description until the child execs.
    fn lock_becomes_free(path: &Path) -> Result<bool> {
        for _ in 0..100 {
            match try_acquire_lock(path) {
                Ok(Some(_)) => return Ok(true),
                Ok(None) => std::thread::sleep(Duration::from_millis(20)),
                Err(e) => return Err(e),
            }
        }
        Ok(false)
    }

    #[tokio::test]
    async fn test_a_captured_list_is_never_replaced_by_an_empty_one() {
        let (store, _dir) = crate::open_test_store!(crate::config_db::ConfigStore, "config");
        capture_update_announcement(&store, "1.2.3", Some("* a change".to_string())).await;
        capture_update_announcement(&store, "1.2.3", None).await;
        let raw = store
            .get_kv(UPDATE_PENDING_CHANGELOG_KV_KEY)
            .await
            .unwrap()
            .unwrap();
        let pending = pending_changelog_from_str(&raw, "1.2.3").expect("the record holds");
        assert_eq!(pending.changes.as_deref(), Some("* a change"));

        capture_update_announcement(&store, "1.2.4", None).await;
        capture_update_announcement(&store, "1.2.4", Some("* filled in".to_string())).await;
        let raw = store
            .get_kv(UPDATE_PENDING_CHANGELOG_KV_KEY)
            .await
            .unwrap()
            .unwrap();
        let pending = pending_changelog_from_str(&raw, "1.2.4").expect("the record holds");
        assert_eq!(pending.changes.as_deref(), Some("* filled in"));
    }

    #[tokio::test]
    async fn test_a_start_that_does_not_announce_keeps_the_captured_list() {
        let (store, _dir) = crate::open_test_store!(crate::config_db::ConfigStore, "config");
        store
            .set_kv(UPDATE_LAST_RUN_VERSION_KV_KEY, "1.2.2")
            .await
            .unwrap();
        let captured = r#"{"version":"1.2.3","changes":"* a change"}"#;
        store
            .set_kv(UPDATE_PENDING_CHANGELOG_KV_KEY, captured)
            .await
            .unwrap();

        let mut delivered = Vec::new();
        settle_update_notice(
            &store,
            "1.2.3",
            true,
            false,
            async |_| None,
            async |_| false,
        )
        .await;
        assert!(delivered.is_empty(), "an unfinished setup tells no one");
        assert_eq!(
            store
                .get_kv(UPDATE_LAST_RUN_VERSION_KV_KEY)
                .await
                .unwrap()
                .as_deref(),
            Some("1.2.2")
        );
        assert_eq!(
            store
                .get_kv(UPDATE_PENDING_CHANGELOG_KV_KEY)
                .await
                .unwrap()
                .as_deref(),
            Some(captured)
        );

        settle_update_notice(
            &store,
            "1.2.3",
            true,
            true,
            async |_| None,
            async |content: String| {
                delivered.push(content);
                let tx = store.conn.begin_tx().await.expect("begin the notice tx");
                crate::config_db::set_kv_in_tx(&tx, UPDATE_LAST_RUN_VERSION_KV_KEY, "1.2.3")
                    .await
                    .expect("record the version");
                crate::config_db::delete_kv_in_tx(&tx, UPDATE_PENDING_CHANGELOG_KV_KEY)
                    .await
                    .expect("clear the captured list");
                tx.commit().await.expect("commit the notice tx");
                true
            },
        )
        .await;
        assert_eq!(delivered.len(), 1);
        assert!(delivered[0].contains("* a change"));
        assert_eq!(
            store
                .get_kv(UPDATE_LAST_RUN_VERSION_KV_KEY)
                .await
                .unwrap()
                .as_deref(),
            Some("1.2.3")
        );
        assert!(
            store
                .get_kv(UPDATE_PENDING_CHANGELOG_KV_KEY)
                .await
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn test_a_test_release_is_never_discovered() {
        let stable = semver::Version::new(1, 2, 3);
        assert_eq!(discoverable_version("1.2.3\n").unwrap(), Some(stable));
        assert_eq!(discoverable_version("1.2.3-rc.1\n").unwrap(), None);
        assert_eq!(discoverable_version("  1.2.3-rc.1  ").unwrap(), None);
        assert!(discoverable_version("").is_err());
        assert!(discoverable_version("version 1.2.3").is_err());
    }

    /// The install scripts download what this file publishes and the release workflow builds it, so
    /// one contract is spelled in four files that nothing else reads — drift would be invisible.
    /// Pinned: the repository, the two URL shapes, the asset name [`asset_name`] builds against the
    /// workflow's list of six files, the shared install location, the version file's location, and
    /// the compiler both release jobs install against `rust-toolchain.toml`.
    #[test]
    fn test_the_release_contract_is_spelled_the_same_everywhere() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let read = |name: &str| std::fs::read_to_string(root.join(name)).expect("part of the tree");
        let (sh, ps1) = (read("install.sh"), read("install.ps1"));

        for (name, script, base_var, version_var) in [
            ("install.sh", &sh, "$RELEASE_BASE", "$VERSION"),
            ("install.ps1", &ps1, "$ReleaseBase", "$Version"),
        ] {
            assert!(script.contains(RELEASE_REPO), "{name} names {RELEASE_REPO}");
            let pointer = latest_version_url(RELEASE_REPO).replace(RELEASE_REPO, base_var);
            assert!(
                script.contains(&pointer),
                "{name} must look the newest release up at {pointer}"
            );
            let download = asset_url(
                RELEASE_REPO,
                &semver::Version::new(1, 0, 0),
                "linux",
                "x86_64",
            )
            .replace(RELEASE_REPO, base_var)
            .replace("1.0.0", version_var);
            let version_dir = download.rsplit_once('/').expect("an asset name").0;
            assert!(
                script.contains(version_dir),
                "{name} must download a version from {version_dir}"
            );
        }
        assert!(sh.contains(r#"ASSET="mahbot-$VERSION-$OS-$ARCH.tar.gz""#));
        assert!(ps1.contains(r#"$Asset = "mahbot-$Version-windows-$Arch.zip""#));

        // One install location for all three — the scripts put the file there, the product moves
        // itself there when its working file is elsewhere, and its search-path edit points at it —
        // since a drift would leave exactly the second copy the arrangement prevents.
        assert!(sh.contains(r#"INSTALL_DIR="$HOME/.local/bin""#));
        assert!(ps1.contains(r"'Programs\MahBot'"));
        let install = crate::util::managed_bin::mahbot_install_dir().expect("a home directory");
        #[cfg(unix)]
        assert!(
            install.ends_with(".local/bin"),
            "the product's own install directory is {}",
            install.display()
        );
        #[cfg(windows)]
        assert!(
            install.ends_with(r"Programs\MahBot"),
            "the product's own install directory is {}",
            install.display()
        );

        let workflow = read(".github/workflows/release.yml");
        floors_are_spelled_the_same(&sh, &ps1, &workflow);
        assert!(
            workflow.contains("assets+=(\"$RUNNER_TEMP/release/changelog.txt\")"),
            "release.yml must attach the release text the updater takes down"
        );

        // The refusal words are one fact too: both scripts begin with this file's own opening and
        // name the same glibc requirement.
        assert!(sh.contains(&format!("NO_FILE_PREFIX='{NO_RELEASE_FILE}'")));
        assert!(ps1.contains(&format!("$NoFilePrefix = '{NO_RELEASE_FILE}'")));
        assert!(sh.contains(NO_GLIBC_FOUND));

        for (os, arch) in [
            ("macos", "x86_64"),
            ("macos", "aarch64"),
            ("linux", "x86_64"),
            ("linux", "aarch64"),
            ("windows", "x86_64"),
            ("windows", "aarch64"),
        ] {
            let spelled =
                asset_name(&semver::Version::new(1, 0, 0), os, arch).replace("1.0.0", "${VERSION}");
            assert!(
                workflow.contains(&format!("\"{spelled}\"")),
                "release.yml must publish {spelled}"
            );
        }

        // The compiler is one fact in four places: the workflow's two installation points, the
        // toolchain file every local build resolves, and the manifest's declared minimum. The
        // toolchain file is not published, so only a run from a packaged crate may lack it.
        match std::fs::read_to_string(root.join("rust-toolchain.toml")) {
            Ok(toolchain) => {
                let channel = toml_string_value(&toolchain, "channel");
                let installs: Vec<&str> = workflow
                    .lines()
                    .filter_map(|line| line.trim().strip_prefix("uses: dtolnay/rust-toolchain@"))
                    .collect();
                assert!(
                    installs.len() >= 2,
                    "both release jobs install the toolchain"
                );
                for installed in installs {
                    assert_eq!(
                        installed, channel,
                        "the release legs must build with the pinned compiler"
                    );
                }
                assert_eq!(
                    toml_string_value(&read("Cargo.toml"), "rust-version"),
                    channel,
                    "the package's minimum must be the pinned compiler"
                );
            }
            Err(error) => assert!(
                root.join("Cargo.toml.orig").exists(),
                "rust-toolchain.toml is part of the tree: {error}"
            ),
        }
    }

    /// MahBot's bundle identifier is one fact across the embedded plist, its Rust constant and the
    /// release workflow's ad-hoc signing step; drift would split TCC grants from the product.
    #[test]
    fn the_macos_identity_is_spelled_the_same_everywhere() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let read = |name: &str| std::fs::read_to_string(root.join(name)).expect("part of the tree");
        let bundle_id = "com.mahbot.app";
        let plist = read("assets/MahBot-Info.plist");
        assert!(
            plist.contains(&format!("<string>{bundle_id}</string>")),
            "the embedded Info.plist must carry CFBundleIdentifier {bundle_id}"
        );
        let identity = read("src/macos_identity.rs");
        assert!(
            identity.contains(&format!("pub const BUNDLE_ID: &str = \"{bundle_id}\";")),
            "macos_identity::BUNDLE_ID must be {bundle_id}"
        );
        let workflow = read(".github/workflows/release.yml");
        assert!(
            workflow.contains(&format!("--identifier {bundle_id}")),
            "release.yml must sign macOS binaries as {bundle_id}"
        );
        assert!(
            workflow.contains(&format!("-r='designated => identifier \"{bundle_id}\"'")),
            "release.yml must pin {bundle_id} as the designated requirement"
        );
    }

    /// The installer's acceptance harness is a release step, not an optional script: the only place
    /// the shipped registration meets a real systemd, so a workflow that stopped naming it would
    /// drop the gate silently. The name is read in the workflow's header.
    #[test]
    fn the_installer_acceptance_harness_is_a_named_release_step() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let harness = root.join("scripts/install-acceptance.sh");
        let Ok(script) = std::fs::read_to_string(&harness) else {
            assert!(
                root.join("Cargo.toml.orig").exists(),
                "scripts/install-acceptance.sh is part of the tree"
            );
            return;
        };
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&harness)
                .expect("the harness is readable")
                .permissions()
                .mode();
            assert!(
                mode & 0o111 != 0,
                "the harness must be executable to be the gate the release names"
            );
        }
        // One list, so a leg cannot be run by the gate and unknown to `--only`, or the other way
        // round: the harness names its legs once and the run walks that list.
        let legs = script
            .lines()
            .find_map(|line| line.trim().strip_circumfix("LEGS='", '\''))
            .expect("the harness names its legs once");
        for leg in [
            "clean-server",
            "reboot",
            "re-run",
            "broken-unit",
            "masked",
            "switch",
            "leftover",
            "no-sudo",
            "no-systemd",
            "dying-service",
            "root",
            "bad-unit",
            "graphical",
            "dry-run",
        ] {
            assert!(
                legs.split_whitespace().any(|named| named == leg),
                "the harness must run the {leg} leg"
            );
        }
        let workflow = std::fs::read_to_string(root.join(".github/workflows/release.yml"))
            .expect("release.yml is part of the tree");
        assert!(
            workflow.contains("scripts/install-acceptance.sh"),
            "release.yml must name the installer's acceptance gate as a manual release step"
        );
    }

    /// The quoted value a line-oriented TOML file gives `key` — the shape both `Cargo.toml` and
    /// `rust-toolchain.toml` spell — read by hand so the check adds no dependency.
    fn toml_string_value<'a>(file: &'a str, key: &str) -> &'a str {
        file.lines()
            .filter_map(|line| line.split_once('='))
            .find(|(name, _)| name.trim() == key)
            .and_then(|(_, value)| value.trim().strip_circumfix('"', '"'))
            .unwrap_or_else(|| panic!("the file names no {key}"))
    }

    /// The floors are one fact told by machinery that must agree: the install command, the update
    /// path and the workflow.
    fn floors_are_spelled_the_same(sh: &str, ps1: &str, workflow: &str) {
        assert!(sh.contains(&format!("MACOS_FLOOR_MAJOR={}", MACOS_FLOOR.0)));
        assert!(sh.contains(&format!("MACOS_FLOOR_MINOR={}", MACOS_FLOOR.1)));
        assert!(sh.contains(&format!("GLIBC_FLOOR_MAJOR={}", GLIBC_FLOOR.0)));
        assert!(sh.contains(&format!("GLIBC_FLOOR_MINOR={}", GLIBC_FLOOR.1)));
        assert!(
            workflow.contains(&format!(
                "MACOSX_DEPLOYMENT_TARGET: ${{{{ matrix.target_os == 'macos' && '{}.{}' || '' }}}}",
                MACOS_FLOOR.0, MACOS_FLOOR.1
            )),
            "the macOS files must be built against {}.{}",
            MACOS_FLOOR.0,
            MACOS_FLOOR.1
        );
        assert!(
            workflow.contains(&format!("glibc {}.{}", GLIBC_FLOOR.0, GLIBC_FLOOR.1)),
            "the Linux files must be built on a base whose glibc is the floor"
        );
        // The Windows floors are the systems the files exist for, by build number: 10 1809 on
        // x86_64, 11 on ARM (all 10-on-ARM is below it).
        assert!(ps1.contains(&format!("$Build -lt {WINDOWS_X86_64_FLOOR}")));
        assert!(ps1.contains(&format!("$Build -lt {WINDOWS_ARM64_FLOOR}")));
        assert!(ps1.contains(&format!("Windows 11 (build {WINDOWS_ARM64_FLOOR})")));
        assert!(ps1.contains(&format!(
            "Windows 10 version 1809 (build {WINDOWS_X86_64_FLOOR})"
        )));
    }

    #[test]
    fn a_linux_host_is_refused_by_its_own_evidence() {
        use LinuxRefusal::{GlibcBelowFloor, NoGlibc};
        assert_eq!(
            linux_refusal(Some("glibc 2.31"), false),
            Some(GlibcBelowFloor)
        );
        assert_eq!(
            linux_refusal(Some("glibc 2.31"), true),
            Some(GlibcBelowFloor)
        );
        // At or above the floor there is a file to load: musl's loader being there as well — under
        // a symlinked `/lib` on Debian, musl installs beside glibc — is no refusal.
        assert_eq!(linux_refusal(Some("glibc 2.35"), true), None);
        assert_eq!(linux_refusal(Some("glibc 2.39"), true), None);
        assert_eq!(linux_refusal(None, true), Some(NoGlibc));
        assert_eq!(
            linux_refusal(Some("musl libc (x86_64)"), true),
            Some(NoGlibc)
        );
        assert_eq!(linux_refusal(None, false), None);
        assert_eq!(linux_refusal(Some("musl libc (x86_64)"), false), None);
    }

    #[tokio::test]
    #[serial_test::serial(update_availability)]
    async fn request_update_refuses_when_no_update_is_available() {
        let cache = update_cache();
        let available = cache.available.swap(false, Ordering::SeqCst);
        let in_progress = cache.in_progress.swap(false, Ordering::SeqCst);
        let outcome = request_update(None).await;
        cache.available.store(available, Ordering::SeqCst);
        cache.in_progress.store(in_progress, Ordering::SeqCst);
        assert_eq!(outcome, crate::surface::UpdateOutcome::Unavailable);
    }

    #[tokio::test]
    async fn a_failed_update_leaves_a_chat_notice_for_a_dashboard_only_admin() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        crate::users::store()
            .add_user(crate::users::ADMIN_USER_NAME)
            .await
            .expect("add admin");
        report_update_failure(&anyhow::anyhow!("the build failed")).await;
        let rows = crate::session::store()
            .conn
            .query(
                "SELECT text FROM messages WHERE addressee = ?1 AND channel = 'gui'",
                crate::db::params![crate::agent_messages::user_sender(
                    crate::users::ADMIN_USER_NAME
                )],
            )
            .await
            .expect("query notices");
        assert_eq!(rows.len(), 1, "the failure leaves one chat notice row");
        let text: String = rows[0].get(0).expect("text");
        assert!(text.contains("the build failed"), "{text}");
    }
}
