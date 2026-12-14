//! chrome-use daemon health monitoring and bounded auto-recovery.
//!
//! The chrome-use CLI hangs inside its own 5-retry loop (~152 s) when the daemon or relay dies, so
//! this module classifies health from a daemon-free `status` snapshot and auto-restarts with
//! bounded backoff and thrash protection. A command failing with the daemon-unavailable signature
//! marks the daemon unhealthy and wakes the watchdog, which recovers from that stored
//! classification (the snapshot cannot see a wedge).
//!
//! Chrome is the owner's real, logged-in browser through that relay — no `--launch` mode, no
//! profile copies, no CDP. A down relay usually means Chrome is closed, so the watchdog
//! auto-launches the real Chrome (approved: a window may appear unasked) under its own launch
//! budget, separate from restarts. An absent extension is unfixable and pauses auto-recovery.
//!
//! Tab sweep: mahbot-owned groups (`link-enricher-*`) are closed through the CLI and verified by
//! re-enumeration, because a bare `session stop` never closes nor reports tabs the session ADOPTED,
//! and [`stop_session_daemon`] is bounded by [`CLI_TIMEOUT`].
//!
//! [`readiness`] reports what was ESTABLISHED from daemon-free snapshots plus the Chrome-process
//! and display facts: every fact tri-state, a missing one never defaulted to "fine".
//! [`ensure_ready_for_actions`] dispatches what is not blocked, runs one bounded recovery pass on
//! an established cause and re-probes, and refuses only while a cause stands — refusing on a
//! reporting gap would make both chrome surfaces unavailable. An `Unknown` verdict is neither
//! health nor a cause: no restart destroys session state on it. [`recover_unresponsive_session`]
//! records the wedge and stops that session's daemon within the product's bound, bounded and
//! thrash-proof.
//!
//! Trade-offs: a genuine wedge surfaces on the first real call, which runs to the full clock before
//! the wedge probe classifies it. The auto-launch may open a window unasked and pauses on
//! display-less hosts.

use crate::chrome::contract::{
    ChromeResponse, is_daemon_unavailable_error, is_relay_unavailable_error,
    is_session_unresponsive_error, is_unreachable_tab_error, parse_first,
};
use crate::chrome::spawn::{CliOutput, CliRun, CliSpawn, ensure_chrome_env, spawn_cli};
use crate::chrome::{CliRecovery, SESSION_STOP_TIMEOUT, probe_clocks};
use crate::util::UnwrapPoison;
use serde_json::Value;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use tokio::process::Command;
use tracing::{debug, error, info, warn};

/// How long a CLI health/sweep command may take before it counts as wedged: a healthy daemon
/// answers in milliseconds, a wedged one hangs for the CLI's internal 45 s read timeouts × 5
/// retries.
const CLI_TIMEOUT: Duration = Duration::from_secs(8);
const HEALTH_TTL: Duration = Duration::from_secs(10);
const WATCHDOG_INTERVAL: Duration = Duration::from_secs(30);
/// Re-check a found CLI this often — it can vanish mid-run, but a spawn every tick is waste.
const CLI_RECHECK: Duration = Duration::from_mins(5);
const CLI_MISSING_THRESHOLD: u32 = 2;
/// Consecutive failed restarts before auto-recovery halts (thrash protection).
const MAX_RESTART_ATTEMPTS: u32 = 3;
/// Auto-launch budget, separate from restarts: a closed browser is not a wedged daemon.
const MAX_LAUNCH_ATTEMPTS: u32 = 3;
/// Sustained-health window: budgets reset only after health has held this long (≥2 intervals), so a
/// transient healthy right after a restart cannot reopen a cycle. A wedge is invisible here.
const SUSTAINED_HEALTHY_WINDOW: Duration = Duration::from_mins(1);
const RESTART_BACKOFF: [Duration; 3] = [
    Duration::from_secs(30),
    Duration::from_mins(2),
    Duration::from_mins(10),
];
/// Backoff between auto-launch attempts; mirrors the restart backoff to prevent launch spam.
const LAUNCH_BACKOFF: [Duration; 3] = [
    Duration::from_secs(30),
    Duration::from_mins(2),
    Duration::from_mins(10),
];
const HALT_COOLDOWN: Duration = Duration::from_mins(30);
/// How long recovery waits for the relay to republish after a relay-drop `daemon restart`: the MV3
/// service worker revives on its ~30 s keepalive and only then writes the endpoint back.
const RELAY_REVIVE_WAIT: Duration = Duration::from_secs(40);
/// Bound on how long recovery's CALLER waits for `session stop`, whose legitimate cost is ≈28 s
/// (the shutdown grace plus the tab reclaim): 45 s covers it, so a working stop confirms instead of
/// being cut off. The stop itself is never killed ([`session_stop_via`]).
pub(crate) const SESSION_RECOVERY_TIMEOUT: Duration = Duration::from_secs(45);

/// Total budget for one sweep. The deadline is checked before each CLI call, so one in-flight call
/// overshoots by at most [`CLI_TIMEOUT`], except a wedge recovery. On expiry leftover tabs are
/// retried by the next sweep or startup.
const SWEEP_TOTAL_BUDGET: Duration = Duration::from_secs(15);
/// Convergence rounds per sweep: the deadline decides when it stops, this bounds the
/// enumerate/close/stop cycles.
const SWEEP_MAX_ROUNDS: u32 = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProbeFailure {
    NotInstalled,
    HostBroken,
    ExtensionDisabled,
    /// Absent from Chrome entirely — unfixable by any launch or restart; the user must install it
    /// from the store.
    ExtensionAbsent,
    RelayDown,
    /// No browser process is running — NOT unfixable: the fix is launching the owner's real Chrome.
    ChromeNotRunning,
    /// The session's tab lost its debugger attach while daemon and relay are up; the session cannot
    /// drive it again.
    UnreachableTab,
    DaemonWedge,
}

/// Result of a health evaluation. `Unknown` — nothing decisive established — is neither health nor
/// a down cause: it fails [`ProbeOutcome::is_healthy`] and never drives a recovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProbeOutcome {
    Healthy,
    Down(ProbeFailure),
    Unknown,
}

impl ProbeOutcome {
    fn is_healthy(self) -> bool {
        matches!(self, ProbeOutcome::Healthy)
    }

    /// The cause a fact ESTABLISHED, or `None` when none was, so a recovery reading this never
    /// spends the state-destroying restart on "could not find out".
    fn failure(self) -> Option<ProbeFailure> {
        match self {
            ProbeOutcome::Healthy | ProbeOutcome::Unknown => None,
            ProbeOutcome::Down(f) => Some(f),
        }
    }
}

impl ProbeFailure {
    /// Causes a restart cannot fix: reported with their concrete fix and never consuming restart
    /// attempts. `ChromeNotRunning` is deliberately not here — a closed browser is fixed by
    /// launching it.
    fn is_unfixable(self) -> bool {
        matches!(
            self,
            ProbeFailure::NotInstalled
                | ProbeFailure::HostBroken
                | ProbeFailure::ExtensionDisabled
                | ProbeFailure::ExtensionAbsent
                | ProbeFailure::UnreachableTab
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChromeLaunchOutcome {
    Launched,
    Failed,
    NoDisplay,
}

/// One bounded attempt budget: backoff between attempts, halt plus cooldown after `max` failures.
#[derive(Default)]
struct AttemptBudget {
    attempts: u32,
    next_at: Option<Instant>,
    halted: bool,
    halted_until: Option<Instant>,
}

impl AttemptBudget {
    /// Decide whether an attempt is allowed, updating the bookkeeping. Backoff is checked before
    /// the attempt cap, so the final grace after the last attempt is honored before the halt fires.
    fn gate(
        &mut self,
        max: u32,
        backoff: &[Duration],
        cooldown: Duration,
        now: Instant,
    ) -> RecoveryGate {
        if self.halted {
            if self.halted_until.is_some_and(|until| now < until) {
                return RecoveryGate::Cooldown;
            }
            self.halted = false;
            self.attempts = 0;
            self.halted_until = None;
            self.next_at = None;
        }
        if self.next_at.is_some_and(|next| now < next) {
            return RecoveryGate::Backoff;
        }
        if self.attempts >= max {
            self.halted = true;
            self.halted_until = Some(now + cooldown);
            return RecoveryGate::Halted;
        }
        let attempt = self.attempts + 1;
        self.attempts = attempt;
        self.next_at = Some(now + backoff[(attempt as usize - 1).min(backoff.len() - 1)]);
        RecoveryGate::Allowed(attempt)
    }

    /// Whether a recovery timer is currently pending — when it is, the timer IS the wait (callers
    /// must not stack their own relay-revive polls on top of it).
    fn is_waiting(&self, now: Instant) -> bool {
        self.halted_until.is_some_and(|until| now < until)
            || self.next_at.is_some_and(|next| now < next)
    }

    fn reset(&mut self) {
        self.attempts = 0;
        self.next_at = None;
        self.halted = false;
        self.halted_until = None;
    }
}

#[derive(Default)]
struct DaemonHealth {
    /// Last verdict; `None` before any probe, which advertises optimistically rather than down.
    verdict: Option<ProbeOutcome>,
    last_probe: Option<Instant>,
    /// The readiness snapshot behind the verdict and when it was taken — the one record
    /// [`probe_and_record`] writes, so the gate's cache and [`daemon_down_message`] read the same
    /// probe.
    readiness: Option<(Instant, Readiness)>,
    restart_budget: AttemptBudget,
    launch_budget: AttemptBudget,
    /// Last launch outcome; health alone clears it, so down messaging can say what was tried.
    launch_outcome: Option<ChromeLaunchOutcome>,
    last_cause_reported: Option<ProbeFailure>,
    healthy_since: Option<Instant>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RecoveryGate {
    Allowed(u32),
    Backoff,
    Cooldown,
    Halted,
}

impl DaemonHealth {
    fn gate_restart(&mut self, now: Instant) -> RecoveryGate {
        self.restart_budget
            .gate(MAX_RESTART_ATTEMPTS, &RESTART_BACKOFF, HALT_COOLDOWN, now)
    }

    fn gate_launch(&mut self, now: Instant) -> RecoveryGate {
        self.launch_budget
            .gate(MAX_LAUNCH_ATTEMPTS, &LAUNCH_BACKOFF, HALT_COOLDOWN, now)
    }

    /// Apply a health observation. Both budgets reset only once a healthy verdict has held for
    /// [`SUSTAINED_HEALTHY_WINDOW`]. Any failure, and any `Unknown`, aborts the window.
    fn apply_outcome(&mut self, outcome: ProbeOutcome, now: Instant, seed_window: bool) {
        let healthy = outcome.is_healthy();
        if healthy {
            if self
                .healthy_since
                .is_some_and(|since| now.duration_since(since) >= SUSTAINED_HEALTHY_WINDOW)
            {
                self.restart_budget.reset();
                self.launch_budget.reset();
                self.last_cause_reported = None;
            }
            if seed_window && self.healthy_since.is_none() {
                self.healthy_since = Some(now);
            }
            self.launch_outcome = None;
        } else {
            self.healthy_since = None;
        }
        // A cause change never resets the restart budget — flapping causes (e.g. RelayDown ↔
        // DaemonWedge) must not evade the attempt halt; only sustained health or the cooldown
        // expiry opens a fresh cycle.
        self.verdict = Some(outcome);
        self.last_probe = Some(now);
    }

    fn failure(&self) -> Option<ProbeFailure> {
        self.verdict.and_then(ProbeOutcome::failure)
    }
}

static HEALTH: OnceLock<Mutex<DaemonHealth>> = OnceLock::new();
static WAKE: OnceLock<tokio::sync::Notify> = OnceLock::new();

fn health() -> &'static Mutex<DaemonHealth> {
    HEALTH.get_or_init(|| Mutex::new(DaemonHealth::default()))
}

fn wake() -> &'static tokio::sync::Notify {
    WAKE.get_or_init(tokio::sync::Notify::new)
}

fn record_launch_outcome(outcome: ChromeLaunchOutcome) {
    health().lock().unwrap_poison().launch_outcome = Some(outcome);
}

/// Classify a fast CLI failure text into a health cause. Unreachable-tab is its own state — daemon
/// and relay are up — and its signature wins over the wrappers it may sit in; the relay signature
/// likewise beats the daemon wrapper, and both paths must agree.
fn classify_failure_text(msg: &str) -> Option<ProbeFailure> {
    if is_unreachable_tab_error(msg) {
        Some(ProbeFailure::UnreachableTab)
    } else if is_relay_unavailable_error(msg) {
        Some(ProbeFailure::RelayDown)
    } else if is_daemon_unavailable_error(msg) {
        Some(ProbeFailure::DaemonWedge)
    } else {
        None
    }
}

pub(crate) const fn chrome_bin() -> &'static str {
    if cfg!(target_os = "windows") {
        "chrome-use.exe"
    } else {
        "chrome-use"
    }
}

/// Result of a CLI availability probe — definitive absence is never reported for a transient
/// failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CliStatus {
    Available,
    Missing,
    Transient(CliProbeFailure),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CliProbeFailure {
    Spawn(String),
    BadVersion(String),
    Timeout,
}

impl std::fmt::Display for CliProbeFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CliProbeFailure::Spawn(reason) => write!(f, "spawn failed ({reason})"),
            CliProbeFailure::BadVersion(status) => write!(f, "--version check failed ({status})"),
            CliProbeFailure::Timeout => write!(f, "probe timed out"),
        }
    }
}

const CHROME_USE_RELEASE_REPO: &str = "leeguooooo/chrome-use";

/// Timeout for a chrome-use release download (archives are ~9 MB).
const CHROME_USE_DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(300);

const CHROME_USE_RELEASE_TIMEOUT: Duration = Duration::from_secs(30);

/// Bound on the `extension install` subprocess, so a hung registration cannot block the task.
const CHROME_USE_INSTALL_TIMEOUT: Duration = Duration::from_secs(120);

/// Install hint for the definitive not-found failure, on the surface that shows a person the
/// install path (the page rasteriser); the chrome tool's agent-facing copy carries no repair steps.
pub(crate) const CHROME_USE_INSTALL_HINT: &str = "It is checked automatically every time the \
     product starts and updated when a newer release exists — if it is still \
     missing or broken the automatic install failed; check the logs and it will \
     retry on the next start.";

static CLI_PATH: OnceLock<Mutex<Option<PathBuf>>> = OnceLock::new();

/// Absolute path of the chrome-use binary, or `None` when definitively not installed. Spawns must
/// go through this, never the bare name.
pub(crate) fn cli_path() -> Option<PathBuf> {
    let mut cache = CLI_PATH
        .get_or_init(|| Mutex::new(None))
        .lock()
        .unwrap_poison();
    // Same executability predicate as the resolver, so a binary that loses its execute bit mid-run
    // is re-resolved instead of pinning every probe in PermissionDenied.
    if let Some(path) = cache.as_ref().filter(|p| crate::util::is_executable(p)) {
        return Some(path.clone());
    }
    let found = find_cli_binary();
    cache.clone_from(&found);
    found
}

fn invalidate_cli_path() {
    *CLI_PATH
        .get_or_init(|| Mutex::new(None))
        .lock()
        .unwrap_poison() = None;
}

/// Locate the product's own copy at [`crate::util::managed_bin::chrome_use_bin_path`] and nothing
/// else: the search path is never consulted, so a leftover copy can never be preferred.
fn find_cli_binary() -> Option<PathBuf> {
    let candidate = crate::util::managed_bin::chrome_use_bin_path(chrome_bin())?;
    crate::util::is_executable(&candidate).then_some(candidate)
}

fn classify_spawn_error(e: &std::io::Error) -> CliStatus {
    if e.kind() == std::io::ErrorKind::NotFound {
        CliStatus::Missing
    } else {
        debug!("chrome-use CLI probe spawn failed: {e}");
        CliStatus::Transient(CliProbeFailure::Spawn(e.to_string()))
    }
}

/// Probe the CLI by running `--version` through the resolved absolute path, bounded by
/// [`CLI_TIMEOUT`], kill-on-drop. Only definitive absence reports [`CliStatus::Missing`].
pub(crate) async fn cli_probe() -> CliStatus {
    let Some(path) = cli_path() else {
        return CliStatus::Missing;
    };
    let mut cmd = Command::new(&path);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
    ensure_chrome_env(&mut cmd);
    cmd.arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    let status = match tokio::time::timeout(CLI_TIMEOUT, cmd.status()).await {
        Ok(Ok(status)) => status,
        Ok(Err(e)) => return classify_spawn_error(&e),
        Err(_) => {
            debug!("chrome-use CLI probe timed out");
            return CliStatus::Transient(CliProbeFailure::Timeout);
        }
    };
    if status.success() {
        CliStatus::Available
    } else {
        debug!("chrome-use CLI probe failed: --version exited with {status}");
        CliStatus::Transient(CliProbeFailure::BadVersion(status.to_string()))
    }
}

/// Extract the chrome-use version from `--version` stdout: scan every token for the first parseable
/// semver rather than assuming a position.
fn parse_cli_version(stdout: &str) -> Option<semver::Version> {
    stdout
        .split_whitespace()
        .find_map(crate::util::managed_bin::parse_version_token)
}

/// Release-asset platform tag for chrome-use archives, e.g. `darwin-arm64`; `None` on combos the
/// vendor does not publish.
#[must_use]
fn release_asset_platform(os: &str, arch: &str, musl: bool) -> Option<String> {
    let asset = match (os, arch, musl) {
        ("macos", "x86_64", _) => "darwin-x64",
        ("macos", "aarch64", _) => "darwin-arm64",
        ("linux", "x86_64", false) => "linux-x64",
        ("linux", "aarch64", false) => "linux-arm64",
        ("linux", "x86_64", true) => "linux-musl-x64",
        ("linux", "aarch64", true) => "linux-musl-arm64",
        // Windows on ARM takes the ordinary x64 asset: the vendor publishes no ARM Windows build,
        // and its own installer takes `chrome-use-win32-x64` with a note rather than a refusal.
        ("windows", "x86_64" | "aarch64", _) => "win32-x64",
        _ => return None,
    };
    Some(asset.to_string())
}

/// Asset platform tag for THIS build, or `Err` naming the unsupported platform. On Linux it detects
/// musl by a musl loader in `/lib`, mirroring the vendor installer.
fn release_asset_name() -> Result<String, String> {
    let (os, arch) = crate::util::managed_bin::host_os_arch()?;
    let musl = os == "linux" && crate::util::managed_bin::linux_host_is_musl();
    release_asset_platform(os, arch, musl)
        .ok_or_else(|| format!("chrome-use has no release asset for {os}-{arch}"))
}

/// The local chrome-use version, read from `--version`. `None` when the CLI is missing, the probe
/// fails, or the banner holds no parseable semver.
///
/// Deliberately not memoized: the product replaces its own copy in-process
/// ([`install_chrome_use`]), so a cached version would keep every named-profile call refusing "too
/// old" until restart.
pub(crate) async fn cli_version() -> Option<semver::Version> {
    let path = cli_path()?;
    let mut cmd = Command::new(&path);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
    ensure_chrome_env(&mut cmd);
    cmd.arg("--version")
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    let out = tokio::time::timeout(CLI_TIMEOUT, cmd.output())
        .await
        .ok()?
        .ok()?;
    if !out.status.success() {
        return None;
    }
    parse_cli_version(&String::from_utf8_lossy(&out.stdout))
}

/// A bounded CLI call through [`crate::chrome::spawn::spawn_cli`] (shared env, `--json`, optional
/// `--session`) against an already-resolved binary, with clocks from [`probe_clocks`]. Relay
/// self-heal is suppressed and the kill armed before the child can apply its own clock, so a silent
/// probe ends at the product's bound (the "no answer at all" reading the wedge checks rest on).
pub(crate) async fn run_cli_bounded_at(
    path: &Path,
    args: &[&str],
    session: Option<&str>,
    timeout: Duration,
) -> CliRun {
    let clocks = probe_clocks(timeout);
    let browser = crate::chrome::profile::browser_arg(args, session);
    spawn_cli(CliSpawn {
        path,
        args,
        session,
        browser: browser.as_deref(),
        profile_window: crate::chrome::spawn::ProfileWindow::Internal,
        json: true,
        capture_stderr: false,
        timeout: clocks.kill,
        cancel_kills: true,
        input: None,
        chrome_side: clocks.chrome_side,
        recovery: CliRecovery::Suppressed,
    })
    .await
}

/// The probed-path variant of [`run_cli_json_at`], keeping the `Option<String>` error vocabulary:
/// the verdict chrome-use reported, or `None` for every leg that carries no text.
async fn run_cli_json_opt(args: &[&str], session: Option<&str>) -> Result<Value, Option<String>> {
    let Some(path) = cli_path() else {
        return Err(None);
    };
    run_cli_json_at(&path, args, session, CLI_TIMEOUT)
        .await
        .map_err(|verdict| match verdict {
            NoVerdict::Reported(msg) => Some(msg),
            NoVerdict::TimedOut | NoVerdict::SpawnFailure | NoVerdict::Unreadable => None,
        })
}

#[derive(Debug)]
pub(crate) enum NoVerdict {
    Reported(String),
    TimedOut,
    SpawnFailure,
    Unreadable,
}

impl NoVerdict {
    pub(crate) fn text(&self) -> &str {
        match self {
            Self::Reported(msg) => msg,
            Self::TimedOut => "no answer within the attempt bound",
            Self::SpawnFailure => "no chrome-use child could be run",
            Self::Unreadable => "no readable envelope in the answer",
        }
    }
}

pub(crate) async fn run_cli_json_at(
    path: &Path,
    args: &[&str],
    session: Option<&str>,
    timeout: Duration,
) -> Result<Value, NoVerdict> {
    match run_cli_bounded_at(path, args, session, timeout).await {
        CliRun::Output(out) => match json_outcome(&out) {
            Ok(v) => Ok(v),
            Err(Some(msg)) => Err(NoVerdict::Reported(msg)),
            Err(None) => Err(NoVerdict::Unreadable),
        },
        CliRun::TimedOut => Err(NoVerdict::TimedOut),
        CliRun::SpawnFailure => Err(NoVerdict::SpawnFailure),
    }
}

fn json_outcome(out: &CliOutput) -> Result<Value, Option<String>> {
    envelope_outcome(out.status.success(), &out.stdout)
}

fn envelope_outcome(status_success: bool, stdout: &[u8]) -> Result<Value, Option<String>> {
    let Some(v) = parse_first::<Value>(stdout) else {
        return Err(None);
    };
    let env = ChromeResponse::from_value(&v);
    if !status_success || env.verdict() != Some(true) {
        return Err(env.error.filter(|e| !e.is_empty()));
    }
    Ok(v)
}

/// Non-session variant for daemon-free commands (`status`, `browsers`): a structured error is
/// dropped and the caller's fact stays `None` — an unanswered snapshot establishes NOTHING.
async fn run_cli_json(args: &[&str]) -> Option<Value> {
    run_cli_json_opt(args, None).await.ok()
}

/// What was established about the connection at one moment, from the daemon-free snapshots plus the
/// Chrome-process fact. Every fact is tri-state and a missing one is never defaulted to "fine".
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Readiness {
    pub(crate) answered: bool,
    pub(crate) cli_version: Option<String>,
    pub(crate) host_installed: Option<bool>,
    pub(crate) host_healthy: Option<bool>,
    pub(crate) extension: Option<ExtensionState>,
    pub(crate) relay_up: Option<bool>,
    pub(crate) profile_email: Option<String>,
    pub(crate) profile_id: Option<String>,
    pub(crate) real_browser: Option<bool>,
    pub(crate) chrome_running: Option<bool>,
    pub(crate) display: Option<bool>,
}

pub(crate) fn real_browser_list(browsers: &Value) -> Option<&[Value]> {
    browsers
        .get("data")
        .and_then(|data| data.get("browsers"))
        .or_else(|| browsers.get("browsers"))
        .and_then(Value::as_array)
        .map(Vec::as_slice)
}

impl Readiness {
    /// Whether the connection is PROVEN — every decisive fact established and positive.
    /// [`Self::outcome`] reports `Healthy` for this alone, so an unanswered decisive fact is never
    /// health. Not the gate's rule: the gate dispatches what is neither proven nor blocked.
    #[must_use]
    pub(crate) fn ready_for_actions(&self) -> bool {
        self.host_installed == Some(true)
            && self.host_healthy == Some(true)
            && self.relay_up == Some(true)
            && self.real_browser == Some(true)
    }

    fn from_status(status: Option<&Value>) -> Self {
        let mut r = Self::default();
        let Some(status) = status else {
            return r;
        };
        r.answered = true;
        let data = status.get("data");
        r.cli_version = data
            .and_then(|d| d.get("cliVersion"))
            .and_then(Value::as_str)
            .filter(|v| !v.is_empty())
            .map(str::to_string);
        let ext = data.and_then(|d| d.get("extension"));
        r.host_installed = ext
            .and_then(|e| e.get("hostInstalled"))
            .and_then(Value::as_bool);
        r.host_healthy = ext
            .and_then(|e| e.get("hostHealthy"))
            .and_then(Value::as_bool);
        r.relay_up = ext.and_then(|e| e.get("relayUp")).and_then(Value::as_bool);
        r.profile_email = ext
            .and_then(|e| e.get("profileEmail"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        r.profile_id = ext
            .and_then(|e| e.get("profileId"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        r
    }

    fn real_browser_from(browsers: Option<&Value>) -> Option<bool> {
        Some(!real_browser_list(browsers?)?.is_empty())
    }

    /// The cause a fact ESTABLISHES, or `None` when none established anything wrong — nothing may
    /// be invented from a fact the probe never obtained.
    fn down_cause(&self) -> Option<ProbeFailure> {
        if self.host_installed == Some(false) {
            return Some(ProbeFailure::NotInstalled);
        }
        if self.host_healthy == Some(false) {
            return Some(ProbeFailure::HostBroken);
        }
        if self.relay_up == Some(false) {
            return Some(classify_relay_down(
                self.extension.unwrap_or(ExtensionState::Unknown),
                self.chrome_running,
            ));
        }
        match self.extension {
            Some(ExtensionState::Disabled) => return Some(ProbeFailure::ExtensionDisabled),
            Some(ExtensionState::Absent) => return Some(ProbeFailure::ExtensionAbsent),
            _ => {}
        }
        if self.real_browser == Some(false) {
            // The relay answers but no browser profile is connected through it — the relay's
            // browser side dropped, and the extension republishes on its own keepalive.
            return Some(ProbeFailure::RelayDown);
        }
        None
    }

    /// Whether a fact ESTABLISHED that the connection cannot work — the gate's blocking condition,
    /// narrower than "not proven": an unanswered snapshot neither blocks an action nor spends a
    /// restart.
    #[must_use]
    pub(crate) fn blocked(&self) -> bool {
        self.down_cause().is_some()
    }

    fn outcome(&self) -> ProbeOutcome {
        if self.ready_for_actions() {
            ProbeOutcome::Healthy
        } else {
            self.down_cause()
                .map_or(ProbeOutcome::Unknown, ProbeOutcome::Down)
        }
    }

    /// The report's three lists from ONE derivation, so the report and the refusal can never
    /// disagree. An established negative counts as knowledge, not as a gap.
    fn facts(&self) -> (Vec<String>, Vec<String>, Vec<String>) {
        let mut held: Vec<String> = Vec::new();
        let mut negated: Vec<String> = Vec::new();
        let mut unknown: Vec<String> = Vec::new();
        if self.answered {
            held.push(match &self.cli_version {
                Some(v) => format!("the tool answered `status` (chrome-use {v})"),
                None => "the tool answered `status`".to_string(),
            });
        } else {
            unknown.push("whether the tool answers `status` at all".to_string());
        }
        tri_state(
            &mut held,
            &mut negated,
            &mut unknown,
            self.host_installed,
            "the native host is installed",
            "the native host is NOT installed",
            "whether the native host is installed",
        );
        tri_state(
            &mut held,
            &mut negated,
            &mut unknown,
            self.host_healthy,
            "the native host is healthy",
            "the native host is NOT healthy (broken launcher)",
            "whether the native host is healthy",
        );
        match self.extension {
            Some(ExtensionState::Present) => {
                held.push("the chrome-use extension is installed and enabled".to_string());
            }
            Some(ExtensionState::Disabled) => {
                negated.push("the chrome-use extension is installed but DISABLED".to_string());
            }
            Some(ExtensionState::Absent) => {
                negated.push("the chrome-use extension is NOT installed in Chrome".to_string());
            }
            Some(ExtensionState::Unknown) => {
                unknown.push("whether the chrome-use extension is installed".to_string());
            }
            None => {}
        }
        tri_state(
            &mut held,
            &mut negated,
            &mut unknown,
            self.relay_up,
            "the extension relay is up",
            "the extension relay is down",
            "whether the extension relay is up",
        );
        match (&self.profile_email, &self.profile_id) {
            (Some(email), Some(id)) => {
                held.push(format!("driving the real profile {email} ({id})"));
            }
            (Some(email), None) => held.push(format!("driving the real profile {email}")),
            (None, Some(id)) => held.push(format!("driving the real profile {id}")),
            (None, None) => unknown.push("which real profile is being driven".to_string()),
        }
        tri_state(
            &mut held,
            &mut negated,
            &mut unknown,
            self.real_browser,
            "a real browser is reachable through the relay",
            "no real browser profile is reachable through the relay",
            "whether a real browser is reachable through the relay",
        );
        match self.chrome_running {
            Some(true) => held.push(
                "a Chrome-family process is running (process presence is not by itself health)"
                    .to_string(),
            ),
            Some(false) => negated.push("no Chrome-family process is running".to_string()),
            None => unknown.push("whether a Chrome-family process is running".to_string()),
        }
        tri_state(
            &mut held,
            &mut negated,
            &mut unknown,
            self.display,
            "this host has a usable display (what chrome-use needs to launch the owner's Chrome)",
            "this host has NO usable display (chrome-use cannot launch the owner's Chrome here; a \
             browser already running is still reachable)",
            "whether this host has a usable display",
        );
        (held, negated, unknown)
    }

    /// The factual report: what was established, what was established as not holding, and the
    /// verdict.
    #[must_use]
    pub(crate) fn report(&self) -> String {
        let (held, negated, unknown) = self.facts();
        let mut out = String::from("what was established about the owner's real browser:\n");
        out.push_str("  established:\n");
        push_fact_list(&mut out, &held);
        out.push_str("  established as NOT holding:\n");
        push_fact_list(&mut out, &negated);
        out.push_str("  not established:\n");
        push_fact_list(&mut out, &unknown);
        out.push_str("  verdict: ");
        if self.ready_for_actions() {
            out.push_str(
                "ready for actions — a page action goes to the owner's own logged-in browser\n",
            );
        } else if self.blocked() {
            out.push_str(
                "NOT ready for actions — the facts above rule out a connection to the owner's own \
                 browser, so an action is refused instead of running in a browser chrome-use would \
                 launch itself\n",
            );
        } else {
            out.push_str(
                "NOT proven ready for actions — nothing above rules the connection out, but every \
                 fact listed as not established could not be checked, so an action would still be \
                 attempted and a browser chrome-use launches itself is reported as a failure\n",
            );
        }
        out
    }

    #[must_use]
    pub(crate) fn refusal(&self) -> String {
        let (_, negated, unknown) = self.facts();
        let missing: Vec<String> = negated.into_iter().chain(unknown).collect();
        let missing = if missing.is_empty() {
            "the connection to the owner's real browser".to_string()
        } else {
            missing.join("; ")
        };
        format!(
            "cannot establish a connection to the owner's real browser: {missing}. Without it the \
             work would have gone to a browser chrome-use launches itself — not the owner's own \
             logged-in Chrome — so the page state an action assumed would not be there and nothing \
             it read or wrote would land in the owner's session."
        )
    }
}

fn push_fact_list(out: &mut String, facts: &[String]) {
    if facts.is_empty() {
        out.push_str("    - nothing\n");
    }
    for line in facts {
        let _ = writeln!(out, "    - {line}");
    }
}

fn tri_state(
    held: &mut Vec<String>,
    negated: &mut Vec<String>,
    unknown: &mut Vec<String>,
    value: Option<bool>,
    held_text: &str,
    negated_text: &str,
    unknown_text: &str,
) {
    match value {
        Some(true) => held.push(held_text.to_string()),
        Some(false) => negated.push(negated_text.to_string()),
        None => unknown.push(unknown_text.to_string()),
    }
}

/// Probe readiness now (uncached) from the daemon-free snapshots: `status --json` carries the
/// version, native-host facts, relay state and driven profile, and `browsers --json`'s non-empty
/// profile list proves the owner's browser is reachable. A snapshot that does not answer leaves its
/// facts `None`.
async fn probe_readiness() -> Readiness {
    let status = run_cli_json_opt(&["status"], None).await;
    let mut readiness = match &status {
        Ok(value) => Readiness::from_status(Some(value)),
        Err(Some(_)) => Readiness {
            answered: true,
            ..Readiness::default()
        },
        Err(None) => Readiness::default(),
    };
    if readiness.relay_up != Some(true) {
        readiness.extension = Some(extension_state().await);
    }
    readiness.chrome_running = chrome_running().await;
    readiness.real_browser =
        Readiness::real_browser_from(run_cli_json(&["browsers"]).await.as_ref());
    readiness.display = Some(display_available());
    if let Ok(status) = status.as_ref() {
        advise_extension_skew(status);
    }
    readiness
}

/// The last readiness snapshot while it is still fresh — the cache that keeps a burst of per-call
/// gates from re-probing.
fn cached_readiness() -> Option<Readiness> {
    health()
        .lock()
        .unwrap_poison()
        .readiness
        .as_ref()
        .filter(|(at, _)| at.elapsed() < HEALTH_TTL)
        .map(|(_, readiness)| readiness.clone())
}

pub(crate) async fn readiness() -> Readiness {
    if let Some(cached) = cached_readiness() {
        return cached;
    }
    probe_and_record(true).await
}

fn last_readiness() -> Option<Readiness> {
    health()
        .lock()
        .unwrap_poison()
        .readiness
        .as_ref()
        .map(|(_, readiness)| readiness.clone())
}

/// The ONE place a probe's result is recorded: probe, store the snapshot and apply the verdict to
/// the same record. `seeding` decides whether a healthy result opens the sustained-healthy window —
/// a verification right after a recovery must not. The watchdog is not woken: the caller's recovery
/// already acted.
async fn probe_and_record(seeding: bool) -> Readiness {
    let readiness = probe_readiness().await;
    let outcome = readiness.outcome();
    let now = Instant::now();
    let mut h = health().lock().unwrap_poison();
    h.readiness = Some((now, readiness.clone()));
    h.apply_outcome(outcome, now, seeding);
    readiness
}

/// The pre-action gate. A PROVEN snapshot returns without probing. An established cause runs ONE
/// bounded, cause-aware recovery pass, re-probes, and refuses only while a cause still stands.
/// Anything else dispatches: refusing on a reporting gap would make both chrome surfaces
/// unavailable.
pub(crate) async fn ensure_ready_for_actions() -> Result<(), String> {
    let readiness = readiness().await;
    if readiness.ready_for_actions() {
        return Ok(());
    }
    let Some(cause) = readiness.down_cause() else {
        return Ok(());
    };
    attempt_recovery(cause).await;
    let readiness = probe_and_record(true).await;
    if readiness.blocked() {
        Err(readiness.refusal())
    } else {
        Ok(())
    }
}

async fn service_state() -> Option<ProbeFailure> {
    readiness().await.down_cause()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExtensionState {
    Present,
    Disabled,
    Absent,
    Unknown,
}

/// Parse extension presence from an `extension status --json` value. An explicit null
/// `chromeExtension` means the extension is not installed at all. A MISSING key on a successful
/// envelope is shape-uncertain (old CLI), so it never claims the unfixable absent cause; it fails
/// open as `Unknown`.
pub(crate) fn extension_state_from(status: &Value) -> ExtensionState {
    match status.get("data").and_then(|d| d.get("chromeExtension")) {
        None => ExtensionState::Unknown,
        Some(c) if c.is_null() => ExtensionState::Absent,
        Some(c) => {
            if c.get("disableReasons")
                .and_then(Value::as_array)
                .is_some_and(|r| !r.is_empty())
            {
                ExtensionState::Disabled
            } else {
                ExtensionState::Present
            }
        }
    }
}

/// Whether the extension is present, disabled or absent, from `extension status --json`. A failed
/// command is never "absent": unknown fails open to the transient-relay path.
async fn extension_state() -> ExtensionState {
    run_cli_json_opt(&["extension", "status"], None)
        .await
        .map_or(ExtensionState::Unknown, |v| extension_state_from(&v))
}

/// Relay-down cause with deterministic precedence: unfixable Chrome-side causes first, then the
/// browser-running probe, then the transient relay drop.
fn classify_relay_down(ext: ExtensionState, chrome_running: Option<bool>) -> ProbeFailure {
    match ext {
        ExtensionState::Disabled => ProbeFailure::ExtensionDisabled,
        ExtensionState::Absent => ProbeFailure::ExtensionAbsent,
        ExtensionState::Present | ExtensionState::Unknown => {
            if chrome_running == Some(false) {
                ProbeFailure::ChromeNotRunning
            } else {
                ProbeFailure::RelayDown
            }
        }
    }
}

#[cfg(not(target_os = "windows"))]
const CHROME_PROCESS_NAMES: [&str; 6] = [
    "Google Chrome",
    "Chromium",
    "Brave Browser",
    "chrome",
    "chromium",
    "brave",
];
#[cfg(target_os = "windows")]
const WINDOWS_CHROME_PROCESS_NAMES: [&str; 3] = ["chrome.exe", "chromium.exe", "brave.exe"];

/// Whether a Chrome/Chromium-family browser is running: one `pgrep -x` spawn on Unix, `tasklist` on
/// Windows. A match → `Some(true)`, no match → `Some(false)`, anything else → `None`, which the
/// classifier degrades to RelayDown.
pub(crate) async fn chrome_running() -> Option<bool> {
    #[cfg(not(target_os = "windows"))]
    {
        pgrep_running(&CHROME_PROCESS_NAMES.join("|")).await
    }
    #[cfg(target_os = "windows")]
    {
        for name in WINDOWS_CHROME_PROCESS_NAMES {
            if tasklist_has(name).await? {
                return Some(true);
            }
        }
        Some(false)
    }
}

#[cfg(not(target_os = "windows"))]
async fn pgrep_running(pattern: &str) -> Option<bool> {
    let mut cmd = Command::new("pgrep");
    cmd.args(["-x", pattern])
        // Only the exit code matters — a piped-but-undrained stdout kills a matching pgrep with
        // SIGPIPE before it can report its status.
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    let status = tokio::time::timeout(CLI_TIMEOUT, cmd.status())
        .await
        .ok()?
        .ok()?;
    match status.code() {
        Some(0) => Some(true),
        Some(1) => Some(false), // no process matched
        _ => None,
    }
}

#[cfg(target_os = "windows")]
async fn tasklist_has(name: &str) -> Option<bool> {
    let mut cmd = Command::new("tasklist");
    cmd.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
    cmd.args(["/FI", &format!("IMAGENAME eq {name}"), "/NH", "/FO", "CSV"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    let out = tokio::time::timeout(CLI_TIMEOUT, cmd.output())
        .await
        .ok()?
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).contains(name))
}

/// One tab in a session's tab group, from `tab list --json`. Identity is `target_id`, the stable
/// CDP id that survives daemon restarts, while `tab_id` (`t<N>`) is the ref `close` resolves.
struct SweepTab {
    tab_id: String,
    target_id: String,
}

// chrome-use CLI behaviors this sweep relies on (live-verified against 1.5.100):
// - `tab list --session <name>` enumerates only that session's group; with no daemon it spawns one:
//   an empty group gets a fresh scratch tab, a non-empty one is ADOPTED unmarked, and both are
//   pinned — so the sweep tracks its scratch by stable `targetId`.
// - `close <ref>` refuses to close the last tab of a session, so the sweep creates its scratch
//   first. The daemon discards the closeTarget result, so only re-enumeration proves closure.
// - `session stop` SIGTERMs the daemon (its shutdown handler closes created tabs best-effort),
//   waits out the shutdown grace, then SIGKILLs, and reclaims the session's PERSISTED created-tab
//   record — ≈28 s end to end. It proves every CREATED tab gone and nothing about an ADOPTED one:
//   hence the re-enumeration, not the exit code.
//
// Residual limits (accepted): the extension never re-attaches `about:` URLs, so an orphan that lost
// its attach while the daemon kept a stale binding fails every command with the unreachable-tab
// signatures, and one the extension fully dropped is invisible to every CLI path. An `agent-tab-*`
// orphan of that shape is still reached by the run-end release; a link-enricher orphan stays until
// closed by hand.

/// Close every tab in a mahbot-owned session's group except the sweep's own scratch, verifying by
/// re-enumeration.
pub(crate) async fn sweep_session(name: &str) {
    if !is_mahbot_session_name(name) {
        warn!(
            session = name,
            "tab sweep refused: not a mahbot-owned session (user/default/other-agent sessions are never touched)"
        );
        return;
    }
    // No close is possible while the relay is down and every CLI call would cost the full step
    // timeout, so skip; the deadline starts here so the gate counts against the budget.
    let deadline = Instant::now() + SWEEP_TOTAL_BUDGET;
    if let Some(failure) = service_state().await {
        debug!(
            session = name,
            ?failure,
            "tab sweep skipped — chrome service unavailable"
        );
        return;
    }
    // The ONE tab the sweep creates via `tab new`, tracked by stable targetId; everything else in
    // the group is a leftover. `stopped` marks the round after a stop: enumeration then spawned a
    // fresh daemon, so a lone tab is provably that daemon's own scratch unless it is our tracked
    // scratch.
    let mut scratch: Option<String> = None;
    let mut stopped = false;
    for _round in 1..=SWEEP_MAX_ROUNDS {
        if Instant::now() >= deadline {
            break;
        }
        let Some(tabs) = session_tab_list(name, deadline).await else {
            return; // warning already emitted by the enumerator
        };
        if tabs.is_empty() {
            let _ = stop_session_daemon(name, deadline).await;
            stopped = true;
            scratch = None;
            continue;
        }
        if stopped {
            if tabs.len() == 1 && scratch.as_deref() != Some(tabs[0].target_id.as_str()) {
                clear_sweep_warn();
                let _ = stop_session_daemon(name, deadline).await;
                // Proven gone, so its profile pin has no owner; a failed sweep keeps it.
                crate::chrome::profile::forget(name);
                return;
            }
            stopped = false;
            scratch = None; // adopted by the fresh daemon — no longer owned
        }
        if tabs.len() == 1 && scratch.as_deref() == Some(tabs[0].target_id.as_str()) {
            let _ = stop_session_daemon(name, deadline).await;
            stopped = true;
            continue;
        }
        if scratch.is_none() {
            let Some(target_id) = session_tab_new_scratch(name, deadline).await else {
                return; // every None path already emitted its SweepWarn
            };
            scratch = Some(target_id);
        }
        for tab in &tabs {
            if tab.target_id == *scratch.as_deref().unwrap_or_default() {
                continue; // never close our own scratch (last-tab rule)
            }
            if Instant::now() >= deadline {
                break;
            }
            let _ = session_close_tab(name, &tab.tab_id, deadline).await;
        }
    }
    sweep_warn_transition(SweepWarn::Deferred);
}

/// Only mahbot-owned session names may be swept — `link-enricher-*` and `mahbot-chrome-ephemeral-*`
/// sessions. `mahbot-chrome-<name>`, user, default and `agent-tab` sessions are never touched.
pub(crate) fn is_mahbot_session_name(name: &str) -> bool {
    name.starts_with("link-enricher-")
        || name.starts_with(crate::chrome::CLI_EPHEMERAL_PREFIX)
        || name.starts_with("mahbot-browser-ephemeral-")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SweepWarn {
    /// Leftover tab the daemon can no longer re-drive; the session's own tab, closed by the product
    /// at run end or session stop.
    UnreachableTab,
    CannotEnumerate,
    Deferred,
}

/// Last-cause anti-spam state, global across sessions: a clean sweep in one session clears it for
/// all — an accepted trade for not keeping a per-session map.
static LAST_SWEEP_WARN: OnceLock<Mutex<Option<SweepWarn>>> = OnceLock::new();

fn sweep_warn_transition(cause: SweepWarn) {
    let mut last = LAST_SWEEP_WARN
        .get_or_init(|| Mutex::new(None))
        .lock()
        .unwrap_poison();
    if *last == Some(cause) {
        return;
    }
    *last = Some(cause);
    match cause {
        SweepWarn::UnreachableTab => warn!(
            "tab sweep: a leftover tab is unreachable (the extension lost its debugger attach; \
             about:blank tabs are never re-attached) — the tab belongs to the session and the \
             product closes the session's tabs itself when the run ends (or the session is \
             stopped); the sweep keeps retrying meanwhile"
        ),
        SweepWarn::CannotEnumerate => warn!(
            "tab sweep: cannot enumerate session tabs (relay/daemon unreachable or malformed \
             response) — deferring to the next sweep"
        ),
        SweepWarn::Deferred => {
            warn!("tab sweep: group not clean within budget — deferring to the next sweep");
        }
    }
}

fn clear_sweep_warn() {
    *LAST_SWEEP_WARN
        .get_or_init(|| Mutex::new(None))
        .lock()
        .unwrap_poison() = None;
}

/// Map a session-CLI error to its [`SweepWarn`] and return `None` for the caller's `Option<T>`; the
/// Ok type is generic so `tab list` and `tab new` share it. A session-unresponsive error is
/// RECOVERED here through the same shared helper as every other path, then deferred — the one step
/// that may take the sweep past [`SWEEP_TOTAL_BUDGET`].
async fn sweep_none_on_cli_error<T>(name: &str, err: Option<&str>) -> Option<T> {
    let msg = err.unwrap_or_default();
    if is_unreachable_tab_error(msg) {
        tracing::debug!(
            session = name,
            error = msg,
            "tab sweep: unreachable-tab detail"
        );
        sweep_warn_transition(SweepWarn::UnreachableTab);
    } else {
        if is_session_unresponsive_error(msg) {
            let recovery = recover_unresponsive_session(name).await;
            info!(
                session = name,
                recovery = recovery.summary(),
                "tab sweep: wedged session recovered"
            );
        }
        sweep_warn_transition(SweepWarn::CannotEnumerate);
    }
    None
}

/// Bounded `tab list --json` on a session. `None` on timeout, CLI failure, an error response, or a
/// malformed entry (a missing id makes the count unreliable — defer rather than risk a false
/// clean).
async fn session_tab_list(name: &str, deadline: Instant) -> Option<Vec<SweepTab>> {
    if Instant::now() >= deadline {
        sweep_warn_transition(SweepWarn::Deferred);
        return None;
    }
    let v = match run_session_cli_json(&["tab", "list"], name).await {
        Ok(v) => v,
        Err(err) => return sweep_none_on_cli_error(name, err.as_deref()).await,
    };
    let Some(tabs) = v
        .get("data")
        .and_then(|d| d.get("tabs"))
        .and_then(Value::as_array)
    else {
        sweep_warn_transition(SweepWarn::CannotEnumerate);
        return None;
    };
    let parsed: Option<Vec<SweepTab>> = tabs
        .iter()
        .map(|t| {
            Some(SweepTab {
                tab_id: t.get("tabId")?.as_str()?.to_string(),
                target_id: t.get("targetId")?.as_str()?.to_string(),
            })
        })
        .collect();
    parsed.or_else(|| {
        sweep_warn_transition(SweepWarn::CannotEnumerate);
        None
    })
}

/// Create a scratch tab and return its stable targetId, matched through the `t<N>` ref from the
/// `tab new` response in the next enumeration. Every `None` path emits its [`SweepWarn`].
async fn session_tab_new_scratch(name: &str, deadline: Instant) -> Option<String> {
    if Instant::now() >= deadline {
        sweep_warn_transition(SweepWarn::Deferred);
        return None;
    }
    let resp = match run_session_cli_json(&["tab", "new"], name).await {
        Ok(v) => v,
        Err(err) => return sweep_none_on_cli_error(name, err.as_deref()).await,
    };
    let Some(tab_id) = resp
        .get("data")
        .and_then(|d| d.get("tabId"))
        .and_then(Value::as_str)
        .map(String::from)
    else {
        sweep_warn_transition(SweepWarn::CannotEnumerate);
        return None;
    };
    let after = session_tab_list(name, deadline).await?; // warns on None
    after
        .iter()
        .find(|t| t.tab_id == tab_id)
        .map(|t| t.target_id.clone())
        .or_else(|| {
            sweep_warn_transition(SweepWarn::CannotEnumerate);
            None
        })
}

async fn session_close_tab(name: &str, tab_id: &str, deadline: Instant) -> Option<()> {
    if Instant::now() >= deadline {
        return None;
    }
    run_session_cli_json(&["close", tab_id], name)
        .await
        .ok()
        .map(|_| ())
}

/// Bounded `session stop` — its outcome is deliberately ignored, since the sweep proves closure by
/// re-enumeration.
async fn stop_session_daemon(name: &str, deadline: Instant) -> Option<()> {
    if Instant::now() >= deadline {
        return None;
    }
    run_session_cli_json(&["session", "stop"], name)
        .await
        .ok()
        .map(|_| ())
}

async fn run_session_cli_json(args: &[&str], session: &str) -> Result<Value, Option<String>> {
    run_cli_json_opt(args, Some(session)).await
}

/// What the bounded session recovery did, for the caller's error text: the enum lets a caller with
/// a manual recovery of its own name that flow only when the automatic one could not run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SessionRecovery {
    Stopped,
    /// The stop was ISSUED but had not confirmed within the bound; it keeps running (it reclaims
    /// the session's tabs), so only a session that still does not answer needs the manual flow.
    Unanswered,
    /// No `session stop` could be STARTED (no binary, a spent bound, a spawn failure), so the
    /// session is in whatever state it was found in.
    NotStarted,
}

impl SessionRecovery {
    #[must_use]
    pub(crate) fn summary(self) -> &'static str {
        match self {
            Self::Stopped => {
                "The wedged session's daemon was stopped, so the next call starts a fresh one \
                 (cookies persist in the profile; open tabs do not)."
            }
            Self::Unanswered => {
                "The `session stop` for the wedged session was issued and had not confirmed \
                 within the bound — the stop itself keeps running and reclaims the session's \
                 tabs, so the session answers again once it lands."
            }
            Self::NotStarted => {
                "No `session stop` could be started for the wedged session, so the session is in \
                 whatever state you found it in."
            }
        }
    }
}

/// Record a session wedge under the same `DaemonWedge` classification the fail-fast path uses, and
/// wake the watchdog so the background health path recovers too.
fn note_session_wedge() {
    set_health(ProbeOutcome::Down(ProbeFailure::DaemonWedge));
    wake().notify_one();
}

/// Bounded `session stop` through an already-resolved binary, under [`SESSION_RECOVERY_TIMEOUT`].
/// The stop is UNINTERRUPTIBLE: the tail the bound would cut off is exactly the tab reclaim, so the
/// bound decides only when THIS CALLER stops waiting and reports [`SessionRecovery::Unanswered`].
async fn session_stop_via(path: &Path, session: &str, bound: Duration) -> SessionRecovery {
    if bound.is_zero() {
        return SessionRecovery::NotStarted;
    }
    let recovered = session_stop_outcome(path, session, bound).await;
    match recovered {
        SessionRecovery::Stopped => debug!(
            session,
            "chrome daemon: wedged session recovered (its daemon was stopped)"
        ),
        SessionRecovery::Unanswered => warn!(
            session,
            "chrome daemon: the `session stop` for a wedged session had not confirmed within the \
             bound (the stop keeps running and reclaims its tabs)"
        ),
        SessionRecovery::NotStarted => {}
    }
    recovered
}

/// The bounded, never-killed `session stop` spawn the session-level paths use:
/// [`run_cli_json_at`]'s judgement on the same clocks, spawned so the call is never killed — only
/// [`CliSpawn::cancel_kills`] differs. The answer distinguishes a confirmed stop from one issued
/// but not confirmed and from one that never started.
pub(super) async fn session_stop_outcome(
    path: &Path,
    session: &str,
    bound: Duration,
) -> SessionRecovery {
    let clocks = probe_clocks(bound);
    // `session stop` is name-addressed and profile-agnostic: the session's own binding decides
    // which profile's tabs it closes, so a `--browser` here could only refuse the stop.
    match spawn_cli(CliSpawn {
        path,
        args: &["session", "stop"],
        session: Some(session),
        browser: None,
        profile_window: crate::chrome::spawn::ProfileWindow::Internal,
        json: true,
        capture_stderr: false,
        timeout: clocks.kill,
        cancel_kills: false,
        input: None,
        chrome_side: clocks.chrome_side,
        recovery: CliRecovery::Suppressed,
    })
    .await
    {
        CliRun::Output(out) if json_outcome(&out).is_ok() => SessionRecovery::Stopped,
        CliRun::Output(_) | CliRun::TimedOut => SessionRecovery::Unanswered,
        CliRun::SpawnFailure => SessionRecovery::NotStarted,
    }
}

/// Close one session this product's command line created, for the CLI session lifetime
/// ([`crate::chrome::cli_sessions`]): [`session_stop_outcome`] with the product's own stop bound.
pub(crate) async fn stop_session_by_name(session: &str) -> SessionRecovery {
    let Some(path) = cli_path() else {
        return SessionRecovery::NotStarted;
    };
    let recovered = session_stop_outcome(&path, session, SESSION_STOP_TIMEOUT).await;
    if recovered == SessionRecovery::Stopped {
        crate::chrome::profile::forget(session);
    }
    recovered
}

/// The shared recovery for a session that stopped answering: record the wedge (which wakes the
/// watchdog), then stop that session's daemon within [`SESSION_RECOVERY_TIMEOUT`]. The wedge is
/// recorded even when no binary resolves.
pub(crate) async fn recover_unresponsive_session(session: &str) -> SessionRecovery {
    note_session_wedge();
    match cli_path() {
        Some(path) => session_stop_via(&path, session, SESSION_RECOVERY_TIMEOUT).await,
        None => SessionRecovery::NotStarted,
    }
}

fn set_health(outcome: ProbeOutcome) {
    let mut h = health().lock().unwrap_poison();
    h.apply_outcome(outcome, Instant::now(), true);
}

/// Sync availability for tool advertisement, from the last known state. Only a confirmed-down
/// verdict hides the tool: `Unknown` is advertised optimistically.
pub(crate) fn is_advertised() -> bool {
    !matches!(
        health().lock().unwrap_poison().verdict,
        Some(ProbeOutcome::Down(_))
    )
}

/// Mark the daemon unhealthy immediately with the cause the error text points to, and wake the
/// watchdog. Unreachable-tab errors never reach here — recovery cannot fix a Chrome-side orphan.
pub(crate) fn note_unhealthy(error: &str) {
    set_health(ProbeOutcome::Down(
        classify_failure_text(error).unwrap_or(ProbeFailure::DaemonWedge),
    ));
    wake().notify_one();
}

/// Appended to every integration-level failure the agent reads: report it as it came, leave the
/// repair to the owner, and try the browser-free workaround. No install/enable/launch steps.
pub(crate) const REPORT_AS_IT_CAME: &str = " Report it as it came rather than paraphrased, and leave the \
     repair to the owner — it is not something an agent can fix. Meanwhile `web_search` or \
     `shell` with `curl` can fetch a page instead.";

pub(crate) fn daemon_down_message() -> String {
    format!("{}{REPORT_AS_IT_CAME}", daemon_down_cause())
}

fn daemon_down_cause() -> String {
    let answered = last_readiness().filter(|r| r.answered);
    let h = health().lock().unwrap_poison();
    if h.verdict == Some(ProbeOutcome::Unknown) {
        return unknown_down_cause(answered.as_ref());
    }
    let failure = h.failure();
    let cause = match failure {
        Some(ProbeFailure::NotInstalled) => {
            "The chrome-use extension or its native host is not installed, so the browser \
             daemon cannot run."
        }
        Some(ProbeFailure::HostBroken) => {
            "The chrome-use native host launcher is broken, so the browser daemon cannot run."
        }
        Some(ProbeFailure::ExtensionDisabled) => {
            "The chrome-use extension is disabled in Chrome, so nothing can reach the browser. \
             No daemon restart fixes a Chrome-side disable."
        }
        Some(ProbeFailure::ExtensionAbsent) => {
            "The chrome-use extension is not installed in Chrome, so nothing can reach the \
             browser. Daemon restarts and launches cannot fix an absent extension."
        }
        Some(ProbeFailure::RelayDown)
            if h.launch_outcome == Some(ChromeLaunchOutcome::Launched) =>
        {
            "Chrome is running, but the extension is not republishing its relay — the usual \
             cause is the extension being installed only in a non-default profile."
        }
        Some(ProbeFailure::RelayDown) => {
            "The chrome-use extension is enabled but its relay is down, so nothing reaches the \
             browser."
        }
        Some(ProbeFailure::ChromeNotRunning) => match h.launch_outcome {
            None | Some(ChromeLaunchOutcome::Launched) => "Chrome is not running.",
            Some(ChromeLaunchOutcome::Failed) => {
                "Chrome is not running and the auto-launch failed on this host (no browser \
                 binary, or it could not start)."
            }
            Some(ChromeLaunchOutcome::NoDisplay) => {
                "Chrome is not running and this host has no display."
            }
        },
        Some(ProbeFailure::UnreachableTab) => {
            "A browser tab the session was driving is unreachable (the extension lost its \
             debugger attach; about:blank tabs are never re-attached). The tab belongs to the \
             session and the product closes the session's tabs itself when the run ends (or \
             the session is stopped/recovered), so no manual step is needed."
        }
        Some(ProbeFailure::DaemonWedge) | None => "The chrome daemon is down or unresponsive.",
    };
    let recovery = if matches!(failure, Some(ProbeFailure::ChromeNotRunning)) {
        match h.launch_outcome {
            Some(ChromeLaunchOutcome::NoDisplay) => {
                " Auto-recovery is paused on this host until a display is available."
            }
            _ if h.launch_budget.halted => {
                " Launch attempts are paused in a 30-minute cooldown after repeated failures; \
                 they resume automatically after it."
            }
            Some(ChromeLaunchOutcome::Failed) => " Auto-recovery retries the launch with backoff.",
            None | Some(ChromeLaunchOutcome::Launched) => {
                " Auto-recovery launches Chrome and keeps retrying, so a retry in a moment can \
                 work."
            }
        }
    } else if h.restart_budget.halted {
        " Restart attempts are paused in a 30-minute cooldown after repeated failures; they \
         resume automatically after it."
    } else if failure.is_some_and(ProbeFailure::is_unfixable) {
        " Auto-recovery is paused for this cause and resumes once it is resolved."
    } else {
        " Auto-recovery restarts it automatically and retries (the restart resets chrome \
         sessions), so retry once after that."
    };
    format!("{cause}{recovery}")
}

/// The down cause for an `Unknown` verdict: nothing is named as a cause and nothing is restarted.
/// When the tool DID answer, the snapshot's refusal names what could not be established.
fn unknown_down_cause(answered: Option<&Readiness>) -> String {
    const TAIL: &str = " No cause was established, so nothing is restarted and re-checking \
                        continues automatically.";
    answered.map_or_else(
        || {
            format!(
                "The chrome-use CLI did not answer, so nothing could be established about the \
                 browser daemon — neither a working connection nor a classified failure.{TAIL}"
            )
        },
        |snapshot| format!("{}{TAIL}", snapshot.refusal()),
    )
}

/// The gate's refusal as a caller should see it: the readiness refusal, plus [`daemon_down_cause`]
/// when the stored verdict classified a failure. No report tail.
#[must_use]
pub(crate) fn refusal_message(refusal: &str) -> String {
    let classified = health().lock().unwrap_poison().failure().is_some();
    if classified {
        format!("{refusal} {}", daemon_down_cause())
    } else {
        refusal.to_string()
    }
}

/// Bounded post-timeout health evaluation. `status` cannot see a wedged session daemon, and
/// mahbot's per-call bound cuts the CLI off before its ~152 s retry loop can surface the signature
/// — so after a healthy `status` the session's daemon is probed with a trivial bounded command. A
/// second consecutive hang is the wedge signature, and the session is recovered. `None` = healthy.
pub(crate) async fn health_after_call_timeout(session: &str) -> Option<String> {
    let readiness = readiness().await;
    if !readiness.answered || readiness.blocked() {
        return Some(daemon_down_message());
    }
    // Silence is the wedge signature: our bound cuts the CLI off before its retry loop can surface
    // the daemon-unavailable text.
    let probe = match cli_path() {
        Some(path) => run_cli_bounded_at(&path, &["get", "url"], Some(session), CLI_TIMEOUT).await,
        None => CliRun::SpawnFailure,
    };
    if !matches!(probe, CliRun::Output(_)) {
        let recovery = recover_unresponsive_session(session).await;
        return Some(format!("{} {}", daemon_down_message(), recovery.summary()));
    }
    None
}

/// Background watchdog: evaluate health from the daemon-free status, auto-restart with bounded
/// backoff, and halt after repeated crashes. Stands down on hosts without the CLI only after
/// [`CLI_MISSING_THRESHOLD`] definitive-missing probes; a transient never takes it out of service.
pub async fn run_watchdog() {
    let mut cli_present: Option<bool> = None;
    let mut last_cli_check = Instant::now();
    let mut cli_missing: u32 = 0;
    let mut last_transient: Option<CliProbeFailure> = None;
    let mut cleaned = false;
    // Whether the last wait ended in an early wake from the fail-fast path: recovery then consumes
    // the stored classification instead of re-evaluating, which the daemon-free status cannot see.
    let mut woken = false;
    loop {
        let mut sleep = WATCHDOG_INTERVAL;
        let mut skip_health = false;
        let cli_due = last_cli_check.elapsed() >= CLI_RECHECK;
        if cli_present != Some(true) || cli_due {
            last_cli_check = Instant::now();
            match cli_probe().await {
                CliStatus::Available => {
                    cli_present = Some(true);
                    cli_missing = 0;
                    last_transient = None;
                }
                CliStatus::Transient(failure) => {
                    if last_transient.as_ref() != Some(&failure) {
                        warn!("chrome-use CLI probe transient: {failure}");
                        last_transient = Some(failure);
                    }
                    cli_missing = 0;
                }
                CliStatus::Missing => {
                    cli_missing += 1;
                    last_transient = None;
                    if cli_missing < CLI_MISSING_THRESHOLD {
                        // First miss — confirm on the next interval, re-probing since the cached
                        // verdict is no longer trustworthy.
                        cli_present = None;
                        skip_health = true;
                    } else {
                        if cli_present != Some(false) {
                            cli_present = Some(false);
                            warn!(
                                "chrome-use CLI not found — chrome daemon watchdog standing down"
                            );
                        }
                        sleep = CLI_RECHECK;
                        skip_health = true;
                    }
                }
            }
        }
        if !skip_health {
            if !cleaned {
                cleaned = true;
                cleanup_stale_sessions().await;
            }
            // A fail-fast classification from a real call is the freshest signal, so recover from
            // it directly; on interval ticks run the daemon-free evaluation and recover from a
            // service-level failure only.
            let failure = if woken {
                health().lock().unwrap_poison().failure()
            } else {
                None
            };
            if let Some(failure) = failure {
                attempt_recovery(failure).await;
            } else {
                let outcome = probe_and_record(true).await.outcome();
                if let Some(failure) = outcome.failure() {
                    attempt_recovery(failure).await;
                }
            }
            // The command-line sessions' lifetime tick: one session nobody used for its lifetime is
            // closed per pass. It rides the health pass, so a stood-down host runs no tick.
            crate::chrome::cli_sessions::sweep_expired().await;
        }
        // Wait for the next interval or an early wake from the fail-fast path. `woken` resets on
        // every timeout, so a wake not consumed before a CLI stand-down is dropped instead of
        // replayed after reinstall.
        let shutdown = crate::shutdown::shutdown_token();
        woken = tokio::select! {
            () = tokio::time::sleep(sleep) => false,
            () = wake().notified() => true,
            () = shutdown.cancelled() => break,
        };
    }
}

/// Last (expected, live) extension-version pair advised on, logged only on a transition.
static LAST_EXTENSION_SKEW: OnceLock<Mutex<Option<(String, String)>>> = OnceLock::new();

/// Extension-skew advisory from an already-fetched `status --json`: the Store extension is NEVER
/// force-updated, so a `liveVersion` behind the expected one only logs once per transition.
fn advise_extension_skew(status: &Value) {
    let ext = status.get("data").and_then(|d| d.get("extension"));
    let (Some(expected), Some(live)) = (
        ext.and_then(|e| e.get("expectedVersion"))
            .and_then(Value::as_str),
        ext.and_then(|e| e.get("liveVersion"))
            .and_then(Value::as_str),
    ) else {
        return;
    };
    if expected.is_empty() || live.is_empty() {
        return;
    }
    let mut last = LAST_EXTENSION_SKEW
        .get_or_init(|| Mutex::new(None))
        .lock()
        .unwrap_poison();
    if expected == live {
        *last = None;
        return;
    }
    if *last == Some((expected.to_string(), live.to_string())) {
        return;
    }
    *last = Some((expected.to_string(), live.to_string()));
    info!(
        "chrome-use browser extension version mismatch: installed {live}, CLI expects {expected} — \
         Chrome updates Web Store extensions automatically in the background; reloading the \
         extension at chrome://extensions (or waiting for the Store auto-update) clears this"
    );
}

/// Download the chrome-use release archive for `tag`, verify it against the published `.sha256`
/// sidecar (missing, unreadable or mismatching is a HARD failure), and extract the binary into a
/// temp dir. The caller must keep the guard alive until the binary is in place.
async fn download_chrome_use_binary(tag: &str) -> Result<(tempfile::TempDir, PathBuf), String> {
    use crate::util::http::{DownloadSizeCheck, build_download_client, download_verified};

    let platform = release_asset_name()?;
    let asset = format!("chrome-use-{platform}.tar.gz");
    let base = format!("https://github.com/{CHROME_USE_RELEASE_REPO}/releases/download/{tag}");
    let tgz_url = format!("{base}/{asset}");
    let sha_url = format!("{tgz_url}.sha256");

    let client = build_download_client(CHROME_USE_DOWNLOAD_TIMEOUT)
        .map_err(|_| "the download client could not be built".to_string())?;

    // A missing, unreadable or mismatching sidecar is a hard failure, so a tampered or partial
    // release is never installed.
    let sidecar = client.get(&sha_url).send().await.map_err(|e| {
        format!(
            "the sha256 sidecar could not be fetched: {}",
            crate::util::managed_bin::request_reason(&e)
        )
    })?;
    if !sidecar.status().is_success() {
        return Err(format!(
            "the sha256 sidecar could not be fetched: HTTP {}",
            sidecar.status()
        ));
    }
    let body = sidecar.text().await.map_err(|e| {
        format!(
            "the sha256 sidecar could not be read: {}",
            crate::util::managed_bin::request_reason(&e)
        )
    })?;
    let (hash, sidecar_name) =
        crate::util::managed_bin::parse_sha256_sidecar(&body).ok_or_else(|| {
            "the sha256 sidecar is malformed (no `64-hex-hash  filename` pair)".to_string()
        })?;
    // The sidecar names the archive it was published for — a valid hash from a cross-paired sidecar
    // must not verify a different asset.
    if sidecar_name != asset {
        return Err(format!(
            "the sha256 sidecar names '{sidecar_name}', expected '{asset}'"
        ));
    }

    let dir = tempfile::tempdir().map_err(|e| {
        format!(
            "the download's temporary directory could not be created ({})",
            e.kind()
        )
    })?;
    let archive_path = dir.path().join("archive.tar.gz");
    download_verified(
        &client,
        &tgz_url,
        &archive_path,
        &hash,
        None,
        DownloadSizeCheck::None,
        |_, _| {},
    )
    .await
    .map_err(|e| {
        format!(
            "the release archive could not be downloaded: {}",
            crate::util::managed_bin::download_reason(&e)
        )
    })?;

    let out_path = crate::util::managed_bin::extract_single_file_tar_gz(
        &archive_path,
        dir.path(),
        chrome_bin(),
    )?;
    Ok((dir, out_path))
}

/// Install the newest chrome-use release over whatever sits at the destination — reached only when
/// that copy differs from the newest release, or is missing. `Err` names the failing step with no
/// local path and no value read from the owner's environment, and never removes the copy already
/// there.
async fn install_chrome_use(
    release: Option<crate::util::managed_bin::Release>,
) -> Result<PathBuf, String> {
    let dest = crate::util::managed_bin::chrome_use_bin_path(chrome_bin()).ok_or_else(|| {
        "the helper's install directory is unavailable (the owner's home could not be resolved)"
            .to_string()
    })?;
    let tag = match release {
        Some(release) => release.tag,
        None => {
            crate::util::managed_bin::fetch_latest_tag(
                CHROME_USE_RELEASE_REPO,
                CHROME_USE_RELEASE_TIMEOUT,
            )
            .await?
        }
    };
    let (_temp, fresh) = download_chrome_use_binary(&tag).await?;
    let placed = crate::util::managed_bin::place_extracted(&fresh, &dest);
    invalidate_cli_path();
    placed.map(|()| dest)
}

/// Register the installed binary as the native-messaging host: the bound path is the same for every
/// install, so it runs on every start and repairs one that did not land. `--no-profile` is REQUIRED
/// on macOS: without it chrome-use writes the `ab-connect.mobileconfig` managed profile, flipping
/// Chrome into "managed by your organization" mode. The flag needs chrome-use v1.5.93+; an older
/// copy can only have had its update not land, so the registration fails with its own reason and is
/// retried next start. A failure never removes the binary.
async fn register_native_host(dest: &Path) -> Result<(), String> {
    let mut host = Command::new(dest);
    #[cfg(target_os = "windows")]
    host.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
    host.args(["extension", "install", "--no-profile"]);
    run_install_step("`chrome-use extension install --no-profile`", host)
        .await
        .map_err(|e| format!("{e}\nThe installed copy is left in place."))
}

/// Run one install subprocess bounded by [`CHROME_USE_INSTALL_TIMEOUT`]. The helper's output is
/// dropped (it can name the owner's browser profile).
async fn run_install_step(label: &str, mut cmd: Command) -> Result<(), String> {
    let out = tokio::time::timeout(CHROME_USE_INSTALL_TIMEOUT, cmd.kill_on_drop(true).output())
        .await
        .map_err(|_| format!("{label} timed out"))?
        .map_err(|e| format!("{label} failed to spawn: {}", e.kind()))?;
    if out.status.success() {
        return Ok(());
    }
    Err(format!("{label} failed ({})", out.status))
}

/// Spawned one-shot task: install the product's own copy of chrome-use straight away when it is
/// absent or not executable, else update it once boot has settled if the version differs.
/// Native-host registration follows on every start; failures are recorded at WARN and retried next
/// start.
pub async fn run_chrome_use_management() {
    crate::util::managed_bin::install_on_start(
        "chrome-use",
        || cli_path().is_some(),
        async || cli_version().await,
        async || {
            crate::util::managed_bin::latest_release(
                CHROME_USE_RELEASE_REPO,
                CHROME_USE_RELEASE_TIMEOUT,
            )
            .await
        },
        async |release| install_chrome_use(release).await,
        crate::util::managed_bin::WhenMissing::Install,
    )
    .await;
    let Some(dest) = cli_path() else {
        return;
    };
    if let Err(reason) = register_native_host(&dest).await {
        let reason = crate::util::truncate(&reason, 1024);
        tracing::warn!(
            "chrome-use's native-host registration could not be refreshed (retried on the next \
             start): {reason}"
        );
    }
}

/// One-time cleanup of stale mahbot-owned chrome-session artifacts at watchdog start, so leftover
/// link-enricher tab groups do not accumulate. Each sweep is verified and only ever closes the
/// target session's own tabs; a NAMED command-line session never reaches here, and the in-flight
/// record guard is read per candidate.
async fn cleanup_stale_sessions() {
    let Some(sessions) = registered_sessions().await else {
        return;
    };
    for name in sessions {
        if is_mahbot_session_name(&name)
            && !crate::chrome::cli_sessions::recorded_names().contains(&name)
        {
            sweep_session(&name).await;
        }
    }
}

async fn registered_sessions() -> Option<Vec<String>> {
    let status = run_cli_json(&["status"]).await?;
    Some(
        status
            .get("data")?
            .get("sessions")?
            .as_array()?
            .iter()
            .filter_map(|s| s.get("name").and_then(Value::as_str).map(String::from))
            .collect(),
    )
}

async fn wait_for_relay(budget: Duration) {
    let deadline = Instant::now() + budget;
    while Instant::now() < deadline {
        if relay_up().await == Some(true) {
            return;
        }
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
}

pub(crate) async fn relay_up() -> Option<bool> {
    let status = run_cli_json(&["status"]).await?;
    status
        .get("data")?
        .get("extension")?
        .get("relayUp")
        .and_then(Value::as_bool)
}

/// Chrome launch flags for auto-launch: deliberately minimal, no daemon or home overrides, since
/// the launch inherits the user's real profile and environment.
const CHROME_LAUNCH_FLAGS: [&str; 3] = [
    "--no-first-run",
    "--no-default-browser-check",
    "--silent-debugger-extension-api",
];

/// The liveness half of the launch-target decision: a pin belongs to a live agent run when its
/// session sits under that run's namespace. A command-line session is owned by the CLI record.
fn live_pin_owner() -> impl Fn(&str) -> bool {
    let live: Vec<String> = crate::agent::registry::AGENT_REGISTRY
        .list()
        .iter()
        .map(|handle| crate::tools::chrome::run_session_namespace(&handle.agent_id))
        .collect();
    move |session| {
        live.iter()
            .any(|namespace| session.starts_with(namespace.as_str()))
    }
}

/// Launch the user's real Chrome when [`ProbeFailure::ChromeNotRunning`], under its own bounded
/// launch budget. Display-less hosts are paused with no budget consumed. The launch inherits
/// mahbot's real environment (NOT `ensure_chrome_env`) and waits for the relay.
async fn attempt_chrome_launch() {
    if !display_available() {
        record_launch_outcome(ChromeLaunchOutcome::NoDisplay);
        debug!("chrome daemon: headless host — Chrome launch skipped; start Chrome manually");
        return;
    }
    // A session-less launch must never start a browser in a profile other than the named one: with
    // pinned sessions that disagree it does not launch at all. Decided BEFORE the gate, so a launch
    // that never happens does not spend the budget.
    let profile_dir = match crate::chrome::profile::launch_target(live_pin_owner()) {
        crate::chrome::profile::LaunchTarget::None => None,
        crate::chrome::profile::LaunchTarget::Single(profile) => Some(profile.dir),
        crate::chrome::profile::LaunchTarget::Mixed => {
            debug!(
                "chrome daemon: pinned sessions want different Chrome profiles — no session-less \
                 launch; a named session brings its own browser up"
            );
            return;
        }
    };
    let gate = { health().lock().unwrap_poison().gate_launch(Instant::now()) };
    let RecoveryGate::Allowed(attempt) = gate else {
        log_gate_denied(gate, "chrome launch", MAX_LAUNCH_ATTEMPTS);
        return;
    };
    let Some(binary) = chrome_binary() else {
        record_launch_outcome(ChromeLaunchOutcome::Failed);
        warn!("no Chrome/Chromium binary found — start Chrome manually");
        return;
    };
    if let Err(e) = spawn_chrome_detached(&binary, profile_dir.as_deref()) {
        record_launch_outcome(ChromeLaunchOutcome::Failed);
        warn!(error = %e, "failed to launch Chrome — start Chrome manually");
        return;
    }
    info!(
        attempt,
        max = MAX_LAUNCH_ATTEMPTS,
        "launched the user's Chrome; waiting for the extension relay to come up"
    );
    wait_for_relay(RELAY_REVIVE_WAIT).await;
    // The post-launch verification must not seed the sustained-healthy window (same rationale as
    // the restart path): the launch budget resets only on sustained health.
    let outcome = probe_and_record(false).await.outcome();
    if outcome.is_healthy() {
        info!("chrome daemon: relay recovered after Chrome launch");
    } else {
        record_launch_outcome(ChromeLaunchOutcome::Launched);
        warn!(
            "Chrome launched but the extension relay is still down — if the ab-connect \
             extension is only installed in a non-default profile, install it in Chrome's \
             default profile"
        );
    }
}

pub(crate) fn display_available() -> bool {
    #[cfg(target_os = "linux")]
    {
        std::env::var_os("DISPLAY").is_some() || std::env::var_os("WAYLAND_DISPLAY").is_some()
    }
    #[cfg(not(target_os = "linux"))]
    {
        true
    }
}

fn chrome_binary() -> Option<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        let home = directories::UserDirs::new().map(|d| d.home_dir().to_path_buf());
        let mut candidates = Vec::new();
        for app in ["Google Chrome", "Chromium", "Brave Browser"] {
            candidates.push(PathBuf::from(format!(
                "/Applications/{app}.app/Contents/MacOS/{app}"
            )));
            if let Some(home) = home.as_deref() {
                candidates.push(home.join(format!("Applications/{app}.app/Contents/MacOS/{app}")));
            }
        }
        candidates
            .into_iter()
            .find(|p| crate::util::is_executable(p))
    }
    #[cfg(target_os = "linux")]
    {
        let names = [
            "google-chrome",
            "google-chrome-stable",
            "chromium",
            "chromium-browser",
            "brave-browser",
            "brave",
        ];
        let mut dirs: Vec<PathBuf> = Vec::new();
        if let Some(paths) = std::env::var_os("PATH") {
            dirs.extend(std::env::split_paths(&paths));
        }
        dirs.extend([
            PathBuf::from("/usr/bin"),
            PathBuf::from("/usr/local/bin"),
            PathBuf::from("/snap/bin"),
        ]);
        for dir in dirs {
            for name in names {
                let candidate = dir.join(name);
                if crate::util::is_executable(&candidate) {
                    return Some(candidate);
                }
            }
        }
        None
    }
    #[cfg(target_os = "windows")]
    {
        let mut candidates = Vec::new();
        for base in ["ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"] {
            let Some(base) = std::env::var_os(base) else {
                continue;
            };
            let base = PathBuf::from(base);
            for rel in [
                Path::new("Google/Chrome/Application/chrome.exe"),
                Path::new("Chromium/Application/chrome.exe"),
                Path::new("BraveSoftware/Brave-Browser/Application/brave.exe"),
            ] {
                candidates.push(base.join(rel));
            }
        }
        candidates
            .into_iter()
            .find(|p| crate::util::is_executable(p))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        None
    }
}

/// Spawn Chrome independent of mahbot: the child leads its own process group on Unix, so terminal
/// signals to mahbot's group must not kill the browser, and on Windows it gets the same
/// windowless-console flag as every other spawn (inert for this GUI image — see the window
/// guarantee in `tools::shell::tree`). It is dropped without wait or kill_on_drop, so Chrome
/// survives mahbot restarts. `profile_dir` pins the launch to the profile every pinned session
/// wants.
fn spawn_chrome_detached(binary: &Path, profile_dir: Option<&str>) -> std::io::Result<()> {
    let mut cmd = std::process::Command::new(binary);
    cmd.args(CHROME_LAUNCH_FLAGS)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    if let Some(dir) = profile_dir {
        cmd.arg(format!("--profile-directory={dir}"));
    }
    // Inherit the real env — do NOT touch HOME or add AGENT_BROWSER_*/CHROMIUM_FLAGS.
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
    }
    cmd.spawn().map(|_| ())
}

/// Report the cause once per transition — an ongoing failure does not spam every interval. The
/// wedge record is informational; every other cause warns.
fn report_cause(failure: ProbeFailure) {
    let mut h = health().lock().unwrap_poison();
    if h.last_cause_reported == Some(failure) {
        return;
    }
    h.last_cause_reported = Some(failure);
    match failure {
        ProbeFailure::NotInstalled => warn!(
            "chrome-use extension or native host is not installed — the browser \
             daemon cannot run. Enable the chrome-use extension at \
             chrome://extensions (the CLI is installed at the start of every run \
             of the product). Auto-recovery paused until it is installed."
        ),
        ProbeFailure::HostBroken => warn!(
            "chrome-use native host launcher is broken — run `chrome-use doctor` (the copy the \
             product installed; spell its full path when the bare name is not on this shell's \
             own search path). Auto-recovery paused until it is fixed."
        ),
        ProbeFailure::ExtensionDisabled => warn!(
            "chrome-use extension is disabled — enable it at chrome://extensions. \
             Daemon restarts cannot fix a Chrome-side disable; auto-recovery paused \
             until it is enabled."
        ),
        ProbeFailure::ExtensionAbsent => warn!(
            "chrome-use extension is not installed in Chrome — install/enable it from \
             the Chrome Web Store. Auto-recovery paused until it is installed."
        ),
        ProbeFailure::RelayDown => warn!(
            "chrome-use extension relay is down (the extension is enabled) — waiting \
             for the extension to reconnect and restarting session daemons to clear \
             stale relay bindings."
        ),
        ProbeFailure::ChromeNotRunning => {
            if !display_available() {
                warn!(
                    "Chrome is not running and no display is available (headless host) — \
                       start Chrome manually; auto-recovery paused."
                );
            } else if h.launch_budget.halted {
                warn!(
                    "Chrome is not running — launch attempts are paused in a thrash-protection \
                     cooldown; start Chrome manually."
                );
            } else {
                warn!(
                    "Chrome is not running — auto-recovery will launch it (bounded launch budget)."
                );
            }
        }
        ProbeFailure::UnreachableTab => warn!(
            "a browser tab the session was driving is unreachable (the extension lost its \
             debugger attach; about:blank tabs are never re-attached). The tab belongs to the \
             session and the product closes the session's tabs itself when the run ends (or \
             the session is stopped)"
        ),
        ProbeFailure::DaemonWedge => {
            info!("chrome daemon is unresponsive — restarting it (bounded backoff).");
        }
    }
}

fn log_gate_denied(gate: RecoveryGate, noun: &str, max: u32) {
    match gate {
        RecoveryGate::Halted => error!(
            attempts = max,
            "chrome daemon: {max} consecutive failed {noun} attempts; \
             auto-recovery halted for 30 min (thrash protection)"
        ),
        RecoveryGate::Backoff => {
            debug!("chrome daemon: still down; waiting out {noun} backoff");
        }
        RecoveryGate::Cooldown => {
            debug!("chrome daemon: still down; {noun} cooldown in progress (thrash protection)");
        }
        RecoveryGate::Allowed(_) => unreachable!(),
    }
}

/// Bounded auto-recovery for a cause a fact ESTABLISHED. `ChromeNotRunning` funnels into a bounded
/// Chrome launch — never a daemon restart. Restart causes restart session daemons with backoff and
/// a halt after [`MAX_RESTART_ATTEMPTS`]; unfixable causes are reported and consume nothing.
async fn attempt_recovery(mut failure: ProbeFailure) {
    report_cause(failure);
    if failure.is_unfixable() {
        return;
    }
    if failure == ProbeFailure::ChromeNotRunning {
        attempt_chrome_launch().await;
        return;
    }
    // While a recovery timer is pending, that timer IS the wait — don't poll the relay on top of
    // it; the next watchdog cycle re-enters recovery.
    let now = Instant::now();
    let throttled = health()
        .lock()
        .unwrap_poison()
        .restart_budget
        .is_waiting(now);
    if throttled {
        return;
    }
    // A relay drop is waited out before any session-disrupting restart, and a drop that self-heals
    // consumes no restart attempt.
    if failure == ProbeFailure::RelayDown {
        wait_for_relay(RELAY_REVIVE_WAIT).await;
        let outcome = probe_and_record(true).await.outcome();
        match outcome {
            ProbeOutcome::Healthy => {
                info!("chrome daemon: relay recovered without a restart");
                return;
            }
            ProbeOutcome::Down(f) => {
                report_cause(f);
                if f.is_unfixable() {
                    return;
                }
                if f == ProbeFailure::ChromeNotRunning {
                    attempt_chrome_launch().await;
                    return;
                }
                failure = f;
            }
            ProbeOutcome::Unknown => {
                // The wait ended with nothing established: a restart destroys session state, so it
                // is not justified by "could not find out".
                warn!(
                    "chrome daemon: nothing could be established after waiting for the relay — no \
                     restart attempted"
                );
                return;
            }
        }
    }

    // Decide the restart within a scoped lock, so the guard is never held across an await point.
    let gate = {
        let mut h = health().lock().unwrap_poison();
        h.gate_restart(Instant::now())
    };
    let RecoveryGate::Allowed(attempt) = gate else {
        log_gate_denied(gate, "restart", MAX_RESTART_ATTEMPTS);
        return;
    };

    info!(
        attempt,
        max = MAX_RESTART_ATTEMPTS,
        "chrome daemon: attempting auto-recovery"
    );
    // Restart session daemons (session-less; closes their tabs, relay survives). No `reconnect` —
    // it can cold-restart the user's Chrome or open the Web Store.
    let _ = run_cli(&["daemon", "restart"]).await;
    if failure == ProbeFailure::RelayDown {
        wait_for_relay(RELAY_REVIVE_WAIT).await;
    }

    // Post-restart verification must not seed the sustained-healthy window: the budget resets only
    // after a sustained health spell, so a failing run cannot reopen it.
    let outcome = probe_and_record(false).await.outcome();
    if outcome.is_healthy() {
        info!("chrome daemon: recovered after restart");
    } else {
        warn!(
            attempt,
            "chrome daemon: restart attempt did not restore health"
        );
    }
}

async fn run_cli(args: &[&str]) -> bool {
    let Some(path) = cli_path() else {
        return false;
    };
    let mut cmd = Command::new(path);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
    ensure_chrome_env(&mut cmd);
    cmd.args(args)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    cmd.kill_on_drop(true);
    tokio::time::timeout(Duration::from_mins(1), cmd.status())
        .await
        .is_ok_and(|r| r.is_ok_and(|st| st.success()))
}

#[cfg(test)]
pub(crate) async fn with_health_test_lock() -> tokio::sync::MutexGuard<'static, ()> {
    static LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
        .lock()
        .await
}

#[cfg(test)]
pub(crate) fn reset_health() {
    *health().lock().unwrap_poison() = DaemonHealth::default();
}

#[cfg(test)]
pub(crate) fn set_readiness_snapshot(readiness: Option<Readiness>) {
    health().lock().unwrap_poison().readiness = readiness.map(|r| (Instant::now(), r));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chrome::contract::is_daemon_unavailable_code;

    #[tokio::test]
    async fn a_reporting_gap_is_neither_health_nor_a_cause() {
        {
            let case = "unknown is not health but is not a classified cause";
            let _guard = with_health_test_lock().await;
            reset_health();
            set_readiness_snapshot(None);
            set_health(ProbeOutcome::Unknown);
            let msg = daemon_down_message();
            assert!(msg.contains("did not answer"), "case {case}: got: {msg}");
            assert!(
                msg.contains("nothing could be established"),
                "case {case}: got: {msg}"
            );
            assert!(!msg.contains("relay is down"), "case {case}: got: {msg}");
            assert!(!msg.contains("not installed"), "case {case}: got: {msg}");
            let refusal = refusal_message("the facts");
            assert_eq!(refusal, "the facts", "case {case}");

            // The tool DID answer and a fact inside its answer was missing: the snapshot's own
            // refusal is accurate — never the false claim that the CLI stayed silent.
            let answered = Readiness {
                answered: true,
                relay_up: None,
                ..Readiness::default()
            };
            set_readiness_snapshot(Some(answered));
            let msg = daemon_down_message();
            assert!(!msg.contains("did not answer"), "case {case}: got: {msg}");
            assert!(
                msg.contains("whether the extension relay is up"),
                "case {case}: got: {msg}"
            );
            assert!(
                msg.contains("re-checking continues"),
                "case {case}: got: {msg}"
            );
            set_health(ProbeOutcome::Down(ProbeFailure::RelayDown));
            let msg = refusal_message("the facts");
            assert!(msg.starts_with("the facts "), "case {case}: got: {msg}");
            assert!(msg.contains("relay is down"), "case {case}: got: {msg}");
            assert!(
                !msg.contains("Report it as it came"),
                "case {case}: got: {msg}"
            );
            set_readiness_snapshot(None);
            reset_health();
        }
        {
            let case = "an unestablished snapshot dispatches and spends no restart";
            let _guard = with_health_test_lock().await;
            reset_health();
            set_readiness_snapshot(Some(Readiness {
                answered: true,
                chrome_running: Some(true),
                display: Some(true),
                ..Readiness::default()
            }));
            assert!(ensure_ready_for_actions().await.is_ok(), "case {case}");
            let h = health().lock().unwrap_poison();
            assert_eq!(h.verdict, None, "case {case}");
            assert_eq!(h.restart_budget.attempts, 0, "case {case}");
            drop(h);
            set_readiness_snapshot(None);
            reset_health();
        }
    }

    #[tokio::test]
    async fn only_sustained_health_resets_the_restart_budget() {
        {
            let case = "sustained health resets restart attempts";
            let now = Instant::now();
            let mut h = DaemonHealth {
                restart_budget: AttemptBudget {
                    attempts: 2,
                    next_at: Some(now),
                    halted: true,
                    halted_until: Some(now),
                },
                ..DaemonHealth::default()
            };
            h.apply_outcome(ProbeOutcome::Healthy, now, false);
            assert_eq!(h.restart_budget.attempts, 2, "case {case}");
            assert!(h.restart_budget.halted, "case {case}");
            h.apply_outcome(ProbeOutcome::Healthy, now + WATCHDOG_INTERVAL, true);
            assert_eq!(h.restart_budget.attempts, 2, "case {case}");
            assert!(h.healthy_since.is_some(), "case {case}");
            h.apply_outcome(ProbeOutcome::Healthy, now + WATCHDOG_INTERVAL * 2, true);
            assert_eq!(h.restart_budget.attempts, 2, "case {case}");
            assert!(h.restart_budget.halted, "case {case}");
            h.apply_outcome(ProbeOutcome::Healthy, now + WATCHDOG_INTERVAL * 3, true);
            assert_eq!(h.restart_budget.attempts, 0, "case {case}");
            assert_eq!(h.restart_budget.next_at, None, "case {case}");
            assert!(!h.restart_budget.halted, "case {case}");
            assert!(h.restart_budget.halted_until.is_none(), "case {case}");
            assert_eq!(h.failure(), None, "case {case}");
        }
        {
            let case = "cause flapping and transient health do not reset restart budget";
            let now = Instant::now();
            let mut h = DaemonHealth {
                restart_budget: AttemptBudget {
                    attempts: 2,
                    next_at: Some(now),
                    ..AttemptBudget::default()
                },
                verdict: Some(ProbeOutcome::Down(ProbeFailure::DaemonWedge)),
                ..DaemonHealth::default()
            };
            h.apply_outcome(ProbeOutcome::Down(ProbeFailure::RelayDown), now, true);
            assert_eq!(h.failure(), Some(ProbeFailure::RelayDown), "case {case}");
            assert_eq!(h.restart_budget.attempts, 2, "case {case}");
            assert!(h.restart_budget.next_at.is_some(), "case {case}");
            h.apply_outcome(ProbeOutcome::Down(ProbeFailure::DaemonWedge), now, true);
            h.apply_outcome(ProbeOutcome::Down(ProbeFailure::RelayDown), now, true);
            assert_eq!(h.failure(), Some(ProbeFailure::RelayDown), "case {case}");
            assert_eq!(h.restart_budget.attempts, 2, "case {case}");
            h.apply_outcome(ProbeOutcome::Healthy, now, true);
            assert_eq!(h.restart_budget.attempts, 2, "case {case}");
            assert!(h.restart_budget.next_at.is_some(), "case {case}");
            h.apply_outcome(ProbeOutcome::Healthy, now + SUSTAINED_HEALTHY_WINDOW, true);
            assert_eq!(h.failure(), None, "case {case}");
            assert_eq!(h.restart_budget.attempts, 0, "case {case}");
            assert_eq!(h.restart_budget.next_at, None, "case {case}");
            assert!(!h.restart_budget.halted, "case {case}");
        }
    }

    #[test]
    fn the_gates_bound_restarts_and_launches_independently() {
        {
            let case = "gate honors backoff before halt";
            let now = Instant::now();
            let mut h = DaemonHealth::default();
            assert_eq!(h.gate_restart(now), RecoveryGate::Allowed(1), "case {case}");
            assert_eq!(h.gate_restart(now), RecoveryGate::Backoff, "case {case}");
            assert_eq!(
                h.gate_restart(now + RESTART_BACKOFF[0]),
                RecoveryGate::Allowed(2),
                "case {case}"
            );
            let t2 = now + RESTART_BACKOFF[0] + RESTART_BACKOFF[1];
            assert_eq!(h.gate_restart(t2), RecoveryGate::Allowed(3), "case {case}");
            assert_eq!(h.gate_restart(t2), RecoveryGate::Backoff, "case {case}");
            let t3 = t2 + RESTART_BACKOFF[2];
            assert_eq!(h.gate_restart(t3), RecoveryGate::Halted, "case {case}");
            assert!(h.restart_budget.halted, "case {case}");
            assert_eq!(h.gate_restart(t3), RecoveryGate::Cooldown, "case {case}");
            assert_eq!(
                h.gate_restart(t3 + HALT_COOLDOWN),
                RecoveryGate::Allowed(1),
                "case {case}"
            );
            assert_eq!(h.restart_budget.attempts, 1, "case {case}");
            assert!(!h.restart_budget.halted, "case {case}");
        }
        {
            let case = "launch budget is independent of restart budget";
            let now = Instant::now();
            let mut h = DaemonHealth {
                restart_budget: AttemptBudget {
                    attempts: MAX_RESTART_ATTEMPTS,
                    halted: true,
                    halted_until: Some(now),
                    ..AttemptBudget::default()
                },
                ..DaemonHealth::default()
            };
            assert!(
                matches!(h.gate_launch(now), RecoveryGate::Allowed(_)),
                "case {case}"
            );
            assert_eq!(h.launch_budget.attempts, 1, "case {case}");
            let mut h2 = DaemonHealth {
                launch_budget: AttemptBudget {
                    attempts: MAX_LAUNCH_ATTEMPTS,
                    ..AttemptBudget::default()
                },
                ..DaemonHealth::default()
            };
            assert!(
                !matches!(h2.gate_launch(now), RecoveryGate::Allowed(_)),
                "case {case}"
            );
            assert!(
                matches!(h2.gate_restart(now), RecoveryGate::Allowed(_)),
                "case {case}"
            );
            let mut h3 = DaemonHealth {
                restart_budget: AttemptBudget {
                    attempts: 2,
                    next_at: Some(now),
                    halted: true,
                    halted_until: Some(now),
                },
                launch_budget: AttemptBudget {
                    attempts: 2,
                    next_at: Some(now),
                    halted: true,
                    halted_until: Some(now),
                },
                launch_outcome: Some(ChromeLaunchOutcome::Failed),
                ..DaemonHealth::default()
            };
            h3.apply_outcome(ProbeOutcome::Healthy, now + WATCHDOG_INTERVAL, true);
            assert_eq!(h3.restart_budget.attempts, 2, "case {case}");
            assert_eq!(h3.launch_budget.attempts, 2, "case {case}");
            assert!(h3.restart_budget.halted, "case {case}");
            assert!(h3.launch_budget.halted, "case {case}");
            assert_eq!(h3.launch_outcome, None, "case {case}");
            h3.apply_outcome(ProbeOutcome::Healthy, now + WATCHDOG_INTERVAL * 3, true);
            assert_eq!(h3.restart_budget.attempts, 0, "case {case}");
            assert_eq!(h3.launch_budget.attempts, 0, "case {case}");
            assert!(!h3.restart_budget.halted, "case {case}");
            assert!(!h3.launch_budget.halted, "case {case}");
        }
    }

    #[test]
    fn the_extension_state_and_the_cause_it_classifies() {
        {
            let case = "relay down classification precedence";
            assert_eq!(
                classify_relay_down(ExtensionState::Disabled, Some(true)),
                ProbeFailure::ExtensionDisabled,
                "case {case}"
            );
            assert_eq!(
                classify_relay_down(ExtensionState::Disabled, Some(false)),
                ProbeFailure::ExtensionDisabled,
                "case {case}"
            );
            assert_eq!(
                classify_relay_down(ExtensionState::Disabled, None),
                ProbeFailure::ExtensionDisabled,
                "case {case}"
            );
            assert_eq!(
                classify_relay_down(ExtensionState::Absent, Some(false)),
                ProbeFailure::ExtensionAbsent,
                "case {case}"
            );
            assert_eq!(
                classify_relay_down(ExtensionState::Absent, None),
                ProbeFailure::ExtensionAbsent,
                "case {case}"
            );
            assert_eq!(
                classify_relay_down(ExtensionState::Present, Some(false)),
                ProbeFailure::ChromeNotRunning,
                "case {case}"
            );
            assert_eq!(
                classify_relay_down(ExtensionState::Present, Some(true)),
                ProbeFailure::RelayDown,
                "case {case}"
            );
            assert_eq!(
                classify_relay_down(ExtensionState::Present, None),
                ProbeFailure::RelayDown,
                "case {case}"
            );
            assert_eq!(
                classify_relay_down(ExtensionState::Unknown, Some(false)),
                ProbeFailure::ChromeNotRunning,
                "case {case}"
            );
            assert_eq!(
                classify_relay_down(ExtensionState::Unknown, None),
                ProbeFailure::RelayDown,
                "case {case}"
            );
            assert!(
                !ProbeFailure::ChromeNotRunning.is_unfixable(),
                "case {case}"
            );
            assert!(ProbeFailure::ExtensionAbsent.is_unfixable(), "case {case}");
        }
        {
            let case = "extension state parsing";
            // No `data`, or no `chromeExtension` in it → shape-uncertain, never the absent cause
            // (fails open as unknown).
            assert_eq!(
                extension_state_from(&serde_json::json!({})),
                ExtensionState::Unknown,
                "case {case}"
            );
            assert_eq!(
                extension_state_from(&serde_json::json!({ "data": {} })),
                ExtensionState::Unknown,
                "case {case}"
            );
            assert_eq!(
                extension_state_from(&serde_json::json!({ "data": { "chromeExtension": null } })),
                ExtensionState::Absent,
                "case {case}"
            );
            assert_eq!(
                extension_state_from(&serde_json::json!({
                    "data": { "chromeExtension": { "disableReasons": [] } }
                })),
                ExtensionState::Present,
                "case {case}"
            );
            assert_eq!(
                extension_state_from(&serde_json::json!({
                    "data": { "chromeExtension": { "enabled": true } }
                })),
                ExtensionState::Present,
                "case {case}"
            );
            assert_eq!(
                extension_state_from(&serde_json::json!({
                    "data": { "chromeExtension": { "disableReasons": ["user"] } }
                })),
                ExtensionState::Disabled,
                "case {case}"
            );
        }
    }

    #[tokio::test]
    async fn a_daemon_or_relay_outage_is_recognised_by_code_or_signature() {
        {
            let case = "daemon unavailable error signature detected";
            for msg in [
                "Failed to read: Resource temporarily unavailable (os error 35) (after 5 retries - daemon may be busy or unresponsive)",
                "Failed to connect: No such file or directory (os error 2) (after 5 retries - daemon may be busy or unresponsive)",
                "session unresponsive: no response within 45s",
                "Daemon failed to start (socket: /tmp/x.sock)",
                "session unresponsive: the stuck '__mahbot_probe' daemon was stopped automatically",
                "Failed to connect: the daemon endpoint for session '__mahbot_probe' disappeared (/tmp/x.sock).",
                "CDP session is unresponsive after attaching (Connection reset).",
                "Auto-launch failed: Could not drive your Chrome through the ab-connect extension.",
            ] {
                assert!(
                    is_daemon_unavailable_error(msg),
                    "case {case}: should detect: {msg}"
                );
            }
            for msg in [
                "chrome-use error: Element not found",
                "chrome-use error: Evaluation error: ReferenceError",
                "chrome-use error: Navigation failed",
                "Failed to connect to example.com: Connection timed out",
            ] {
                assert!(
                    !is_daemon_unavailable_error(msg),
                    "case {case}: should NOT detect: {msg}"
                );
            }
        }
        {
            let case = "relay unavailable signature detected";
            for msg in [
                "The chrome-use extension is installed, but its relay isn't connected.",
                "Could not drive your Chrome through the ab-connect extension.",
                "Chrome relay dropped — reconnecting…",
            ] {
                assert!(
                    is_relay_unavailable_error(msg),
                    "case {case}: should detect: {msg}"
                );
            }
            for msg in [
                "chrome-use error: Element not found",
                "Failed to read: Resource temporarily unavailable (os error 35)",
            ] {
                assert!(
                    !is_relay_unavailable_error(msg),
                    "case {case}: should NOT detect: {msg}"
                );
            }
        }
        {
            let case = "daemon unavailable code detected";
            assert!(
                is_daemon_unavailable_code(Some("browser_not_launched")),
                "case {case}"
            );
            assert!(
                !is_daemon_unavailable_code(Some("connection_failed")),
                "case {case}"
            );
            assert!(!is_daemon_unavailable_code(Some("timeout")), "case {case}");
            assert!(
                !is_daemon_unavailable_code(Some("element_not_found")),
                "case {case}"
            );
            assert!(!is_daemon_unavailable_code(None), "case {case}");
        }
        {
            let case = "failure text classification is shared between detection paths";
            assert_eq!(
                classify_failure_text(
                    "Auto-launch failed: Could not drive your Chrome through the ab-connect \
                     extension. The tab this session was driving can no longer be resolved (it \
                     was closed, or a flaky relay dropped it)"
                ),
                Some(ProbeFailure::UnreachableTab),
                "case {case}"
            );
            assert_eq!(
                classify_failure_text(
                    "Auto-launch failed: Could not drive your Chrome through the ab-connect extension."
                ),
                Some(ProbeFailure::RelayDown),
                "case {case}"
            );
            assert_eq!(
                classify_failure_text(
                    "Failed to connect: the daemon endpoint for session '__mahbot_probe' \
                     disappeared (/tmp/x.sock)."
                ),
                Some(ProbeFailure::DaemonWedge),
                "case {case}"
            );
            assert_eq!(
                classify_failure_text("chrome-use error: Element not found"),
                None,
                "case {case}"
            );
        }
    }

    #[test]
    fn spawn_error_classification_distinguishes_missing_from_transient() {
        let not_found = std::io::Error::from(std::io::ErrorKind::NotFound);
        assert_eq!(classify_spawn_error(&not_found), CliStatus::Missing);
        for kind in [
            std::io::ErrorKind::WouldBlock,  // EAGAIN — process-table exhaustion
            std::io::ErrorKind::OutOfMemory, // ENOMEM
            std::io::ErrorKind::PermissionDenied, // EACCES
            std::io::ErrorKind::StorageFull, // ENOSPC
            std::io::ErrorKind::TimedOut,
        ] {
            let err = std::io::Error::from(kind);
            assert!(
                matches!(
                    classify_spawn_error(&err),
                    CliStatus::Transient(CliProbeFailure::Spawn(_))
                ),
                "kind {kind:?} must classify as transient, not missing"
            );
        }
    }
}
