//! The single chrome-use CLI spawn path.
//!
//! A wedged daemon hangs inside the CLI's own ~152 s retry loop, so every call is deadline-bounded.
//! One helper, [`spawn_cli`], plus the per-call timeout and cancellation policies; the two clocks
//! and the relay-recovery policy ride every call, stated once in [`crate::chrome`].
//!
//! The environment is pinned so nothing the service was started with can divert the call onto a
//! browser chrome-use launches itself.
//!
//! The child's EXIT decides the call, never pipe EOF: on Windows a leftover program keeps the
//! output channel open. A pipe held past [`PIPE_DRAIN_GRACE`] is reported
//! ([`CliOutput::leftover_pipes`]); the deadline bounds the CHILD's lifetime only.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::process::Command;
use tracing::debug;

use crate::chrome::{CliRecovery, RELAY_RECOVERY_BUDGET};
use crate::util::UnwrapPoison;

/// Everything one CLI invocation needs; the binary path is the caller's. Argument order is the
/// caller's: global flags fold in last, or before a `--` marker.
pub(crate) struct CliSpawn<'a> {
    pub(crate) path: &'a Path,
    pub(crate) args: &'a [&'a str],
    pub(crate) session: Option<&'a str>,
    /// Add `--json` and pipe stdout; otherwise stdout is nulled.
    pub(crate) json: bool,
    /// Pipe stderr (for failure details); otherwise null it.
    pub(crate) capture_stderr: bool,
    /// Kill the child when the future is dropped. Only the session-recovery stop passes `false`, so
    /// a stop nothing waits on still reclaims the session's tabs.
    pub(crate) cancel_kills: bool,
    /// Optional stdin payload, written concurrently with output collection.
    pub(crate) input: Option<Vec<u8>>,
    /// The product's kill for this call; it bounds the CHILD's lifetime only, collection being a
    /// separate step.
    pub(crate) timeout: Duration,
    /// The chrome-side deadline this call declares to chrome-use (`AGENT_BROWSER_DEFAULT_TIMEOUT`,
    /// ms).
    pub(crate) chrome_side: Duration,
    /// The Chrome profile directory this call is pinned to, so the helper never re-binds the
    /// session behind the caller's back; `None` for a session-less call or one that never named
    /// one.
    pub(crate) browser: Option<&'a str>,
    /// Whether this call may open an unfocused window for a connected profile with no window.
    pub(crate) profile_window: ProfileWindow,
    pub(crate) recovery: CliRecovery,
}

/// Only the caller's own action may open an unfocused window: an internal probe or recovery read
/// must never open one as a cleanup side effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProfileWindow {
    Caller,
    Internal,
}

impl ProfileWindow {
    const fn allows(self) -> bool {
        matches!(self, Self::Caller)
    }
}

/// One invocation's result: `status` decides the call; `stdout`/`stderr` are the bytes its pipes
/// delivered within that one [`PIPE_DRAIN_MAX`] window; `leftover_pipes` is set when a process the
/// child left behind held a pipe past it.
pub(crate) struct CliOutput {
    pub(crate) status: std::process::ExitStatus,
    pub(crate) stdout: Vec<u8>,
    pub(crate) stderr: Vec<u8>,
    pub(crate) leftover_pipes: bool,
    /// The product cut off the output, so what the caller parses may be a truncated envelope.
    pub(crate) truncated: bool,
}

pub(crate) enum CliRun {
    Output(CliOutput),
    /// Nothing came back: the child could not be spawned or its exit waited on.
    SpawnFailure,
    /// Bounded call exceeded its deadline (child killed).
    TimedOut,
}

/// Set HOME, `CHROMIUM_FLAGS` and the fixed knobs so Chromium works in service/docker environments,
/// and pin the call to the owner's real browser. The whole inherited browser-control namespace is
/// cleared FIRST. Every call carries the leave-page guard, so no page asks for the confirmation
/// that would raise the owner's window.
pub(crate) fn ensure_chrome_env(cmd: &mut Command) {
    clear_browser_env(cmd);
    crate::chrome::leave_guard::apply(cmd);
    if std::env::var_os("HOME").is_none() {
        cmd.env("HOME", "/tmp");
    }
    // Suppress Chromium's crash-dialog and GPU flags, which misbehave headless.
    if std::env::var_os("CHROMIUM_FLAGS").is_none() {
        cmd.env(
            "CHROMIUM_FLAGS",
            "--no-first-run --no-default-browser-check --disable-gpu",
        );
    }
    // 5-minute idle timeout; mahbot closes the sessions a run opened (`chrome_release`).
    cmd.env("AGENT_BROWSER_IDLE_TIMEOUT_MS", "300000");
    // Human-like interaction speed for bot-detection avoidance.
    cmd.env("AGENT_BROWSER_HUMANIZE", "human");
    // Keep the upgrade banner out of stderr.
    cmd.env("CHROME_USE_NO_UPDATE_CHECK", "1");
    cmd.env("AGENT_BROWSER_NO_UPDATE_CHECK", "1");
    pin_real_browser_env(cmd);
    if let Some(ms) = group_cleanup_backstop() {
        cmd.env("AGENT_BROWSER_GROUP_CLEANUP_MS", ms.to_string());
    }
}

/// The helper's group-cleanup backstop (`AGENT_BROWSER_GROUP_CLEANUP_MS`), in ms. [`NOT_SET`]
/// leaves chrome-use's default in place; only the `mahbot chrome` CLI sets a value, and `0` means
/// no idle cleanup at all.
static GROUP_CLEANUP_MS: AtomicU64 = AtomicU64::new(NOT_SET);

const NOT_SET: u64 = u64::MAX;

pub(crate) fn set_group_cleanup_backstop(ms: u64) {
    GROUP_CLEANUP_MS.store(ms, Ordering::Relaxed);
}

/// Re-entry reset for [`crate::chrome::cli::run_cli`]: a second invocation must not inherit the
/// first's backstop.
pub(crate) fn clear_group_cleanup_backstop() {
    GROUP_CLEANUP_MS.store(NOT_SET, Ordering::Relaxed);
}

fn group_cleanup_backstop() -> Option<u64> {
    match GROUP_CLEANUP_MS.load(Ordering::Relaxed) {
        NOT_SET => None,
        ms => Some(ms),
    }
}

/// Clear the WHOLE inherited browser-control namespace (`AGENT_BROWSER_*`, `CHROME_USE_*`): an
/// enumerated list would miss a switch nobody listed. Case-insensitive, as Windows' environment is.
/// Names only — values are never read or logged. The relay-dir name is spared — it must agree
/// with the registered native host.
fn clear_browser_env(cmd: &mut Command) {
    for (name, _) in std::env::vars_os() {
        if let Some(name) = name.to_str() {
            let upper = name.to_ascii_uppercase();
            if (upper.starts_with("AGENT_BROWSER_") || upper.starts_with("CHROME_USE_"))
                && !matches!(
                    upper.as_str(),
                    "AGENT_BROWSER_RELAY_DIR" | "CHROME_USE_RELAY_DIR"
                )
            {
                cmd.env_remove(name);
            }
        }
    }
}

/// Pin the call to the OWNER'S REAL browser whatever the service's environment says. `CI` presents
/// the throwaway-profile case, and `AGENT_BROWSER_AUTO_CONNECT` is pinned on. The relay dir is
/// deliberately untouched; proof of the real browser is established higher up.
fn pin_real_browser_env(cmd: &mut Command) {
    cmd.env_remove("CI");
    cmd.env("AGENT_BROWSER_AUTO_CONNECT", "1");
}

/// Apply the relay-recovery policy: `Allowed` keeps self-heal on and pins its revive budget;
/// `Suppressed` disables it (`0` seconds, no auto-reconnect), so a probe reports "the tool did not
/// answer" instead of spending the recovery window.
fn apply_recovery_env(cmd: &mut Command, recovery: CliRecovery) {
    match recovery {
        CliRecovery::Allowed => {
            cmd.env(
                "AGENT_BROWSER_RELAY_REVIVE_SECS",
                RELAY_RECOVERY_BUDGET.as_secs().to_string(),
            );
        }
        CliRecovery::Suppressed => {
            cmd.env("AGENT_BROWSER_NO_AUTO_RECONNECT", "1");
            cmd.env("AGENT_BROWSER_RELAY_REVIVE_SECS", "0");
        }
    }
}

/// Let the extension open an UNFOCUSED window for a connected profile that has none; an internal
/// step passes [`ProfileWindow::Internal`].
fn apply_profile_window_env(
    cmd: &mut Command,
    browser: Option<&str>,
    profile_window: ProfileWindow,
) {
    if browser.is_some() && profile_window.allows() {
        cmd.env("AGENT_BROWSER_OPEN_PROFILE_WINDOW", "1");
    }
}

/// Declare `chrome_side` as the call's chrome-use-side deadline; applied to every call, so
/// chrome-use's own verdict normally reaches the caller.
pub(crate) fn apply_chrome_side(cmd: &mut Command, chrome_side: Duration) {
    cmd.env(
        "AGENT_BROWSER_DEFAULT_TIMEOUT",
        chrome_side.as_millis().to_string(),
    );
}

/// Caller args with the global flags folded in, before a `--` marker (chrome-use would swallow them
/// into the text value), else last. `browser` is the profile DIRECTORY, not `--profile`.
fn build_argv(
    args: &[&str],
    json: bool,
    session: Option<&str>,
    browser: Option<&str>,
) -> Vec<String> {
    let mut global: Vec<String> = Vec::new();
    if json {
        global.push("--json".to_string());
    }
    if let Some(s) = session {
        global.extend(["--session".to_string(), s.to_string()]);
    }
    if let Some(profile) = browser {
        global.extend(["--browser".to_string(), profile.to_string()]);
    }
    if global.is_empty() {
        return args.iter().map(|a| (*a).to_string()).collect();
    }
    let insert_at = args.iter().position(|a| *a == "--").unwrap_or(args.len());
    let mut folded: Vec<String> = args[..insert_at].iter().map(|a| (*a).to_string()).collect();
    folded.extend(global);
    folded.extend(args[insert_at..].iter().map(|a| (*a).to_string()));
    folded
}

/// Spawn one invocation per [`CliSpawn`]: env, deadline, recovery, folded args, pipes,
/// kill-on-drop. A deadline reports [`CliRun::TimedOut`]; a spawn error [`CliRun::SpawnFailure`].
pub(crate) async fn spawn_cli(spec: CliSpawn<'_>) -> CliRun {
    spawn_cli_with_drain_grace(spec, PIPE_DRAIN_GRACE).await
}

/// [`spawn_cli`] with the grace as a parameter, so the test runs in a fraction of a second. Nothing
/// else may choose it: it bounds how long a leftover holder can hold a call.
async fn spawn_cli_with_drain_grace(spec: CliSpawn<'_>, drain_grace: Duration) -> CliRun {
    let mut cmd = Command::new(spec.path);
    #[cfg(windows)]
    cmd.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
    ensure_chrome_env(&mut cmd);
    apply_chrome_side(&mut cmd, spec.chrome_side);
    apply_recovery_env(&mut cmd, spec.recovery);
    // A named-profile call may open an unfocused window; `--browser` alone would fail
    // `profile_not_open`.
    apply_profile_window_env(&mut cmd, spec.browser, spec.profile_window);
    cmd.args(build_argv(spec.args, spec.json, spec.session, spec.browser));
    if spec.json {
        cmd.stdout(std::process::Stdio::piped());
    } else {
        cmd.stdout(std::process::Stdio::null());
    }
    if spec.capture_stderr {
        cmd.stderr(std::process::Stdio::piped());
    } else {
        cmd.stderr(std::process::Stdio::null());
    }
    // Null stdin unless a payload is coming: a child must never read the service's stdin.
    if spec.input.is_some() {
        cmd.stdin(std::process::Stdio::piped());
    } else {
        cmd.stdin(std::process::Stdio::null());
    }
    cmd.kill_on_drop(spec.cancel_kills);

    run_child(&mut cmd, spec.input, spec.timeout, drain_grace).await
}

/// Spawn `cmd`, wait for its exit under `timeout`, and collect its output; the EXIT decides the
/// call. Each reader gets `drain_grace` after the exit — with both readers already running, so
/// the grace measures a genuinely pending pipe — renewed while bytes arrive and capped by
/// [`PIPE_DRAIN_MAX`]; both streams share ONE window.
///
/// Each reader is handed to the retained-channel set when the call ends, so it is never blocked by
/// a full pipe nor faulted by a closed read end.
async fn run_child(
    cmd: &mut Command,
    input: Option<Vec<u8>>,
    deadline: Duration,
    drain_grace: Duration,
) -> CliRun {
    let Ok(mut child) = cmd.spawn() else {
        return CliRun::SpawnFailure;
    };
    // A stdin payload is written concurrently: a full write must not deadlock against a full stdout
    // pipe.
    if let (Some(data), Some(mut stdin)) = (input, child.stdin.take()) {
        tokio::task::spawn(async move {
            use tokio::io::AsyncWriteExt;
            let _ = stdin.write_all(&data).await;
            let _ = stdin.shutdown().await;
        });
    }
    let stdout = child.stdout.take().map(PipeDrain::start);
    let stderr = child.stderr.take().map(PipeDrain::start);
    // The grace must measure a genuinely pending pipe, never a reader not yet polled.
    if let Some(drain) = stdout.as_ref() {
        drain.started(drain_grace).await;
    }
    if let Some(drain) = stderr.as_ref() {
        drain.started(drain_grace).await;
    }

    // The deadline bounds the CHILD only: bytes it wrote are already in its pipes, so charging
    // collection would discard a just-in-time answer.
    let status = match tokio::time::timeout(deadline, child.wait()).await {
        Ok(Ok(status)) => status,
        Ok(Err(_)) => return CliRun::SpawnFailure,
        // The child is dropped here (`kill_on_drop`), and the drains with it.
        Err(_) => return CliRun::TimedOut,
    };
    // The answer is written by exit, so this wait covers only the last bytes; a pipe a leftover
    // holds is reported, not waited for.
    let (stdout_held, stderr_held) = tokio::join!(
        held_after_exit(stdout.as_ref(), drain_grace),
        held_after_exit(stderr.as_ref(), drain_grace)
    );
    let leftover_pipes = stdout_held || stderr_held;
    let truncated = [stdout.as_ref(), stderr.as_ref()]
        .into_iter()
        .flatten()
        .any(PipeDrain::truncated);
    let output = CliOutput {
        status,
        stdout: stdout.map_or_else(Vec::new, |drain| drain.buf.take()),
        stderr: stderr.map_or_else(Vec::new, |drain| drain.buf.take()),
        leftover_pipes,
        truncated,
    };
    if output.leftover_pipes {
        debug!(
            "chrome-use exited but a process it left behind still holds its output channel — \
             the exit status and the bytes drained so far are this call's result"
        );
    }
    CliRun::Output(output)
}

/// Whether `drain`'s pipe is still held after the child exited; `false` for a nulled stream. Free
/// so both can be awaited in one [`tokio::join!`].
async fn held_after_exit(drain: Option<&PipeDrain>, drain_grace: Duration) -> bool {
    match drain {
        Some(drain) => drain.held_after_exit(drain_grace).await,
        None => false,
    }
}

/// How long a finished call's pipes get to deliver their last bytes before a leftover is reported,
/// and the bound on waiting for a reader to be polled.
const PIPE_DRAIN_GRACE: Duration = Duration::from_secs(2);

/// Ceiling on the post-exit collection: ONE window over BOTH pipes, renewed while bytes arrive —
/// long enough for a multi-megabyte answer, short enough that a leftover cannot hold the call.
const PIPE_DRAIN_MAX: Duration = Duration::from_secs(10);

const PIPE_DRAIN_CHUNK_BYTES: usize = 8 * 1024;

/// Bytes one stream may keep — a memory bound, not a policy: far above any envelope a chrome-use
/// command returns, small enough that a leftover writing at full speed cannot grow memory. The
/// reader keeps draining past it, so the writer is never blocked; dropped bytes mark the drain
/// truncated, so a frontend names the truncation rather than reading a cut-off envelope as
/// malformed output.
pub(crate) const PIPE_READ_CAP: usize = 64 * 1024 * 1024;

/// A drain of one output pipe: the buffer plus the signals that mark the reader polled and done.
///
/// The reader is handed to the retained-channel set when this drain is dropped — when the CALL
/// ends, so the cap never truncates a call in flight.
struct PipeDrain {
    buf: Arc<PipeBuf>,
    /// Signalled before the read loop, so [`Self::started`] can tell a pending pipe from an
    /// unpolled reader.
    started: Arc<tokio::sync::Notify>,
    finished: Arc<tokio::sync::Notify>,
    /// Bytes read so far, for [`Self::held_after_exit`]: progress separates a slow drain from a
    /// leftover.
    progress: Arc<std::sync::atomic::AtomicU64>,
    truncated: Arc<std::sync::atomic::AtomicBool>,
    /// The reader task, handed to the retained-channel set when this drain is dropped.
    task: Option<tokio::task::JoinHandle<()>>,
}

impl PipeDrain {
    fn start<R>(mut pipe: R) -> Self
    where
        R: tokio::io::AsyncRead + Unpin + Send + 'static,
    {
        let buf = Arc::new(PipeBuf(Mutex::new(Some(Vec::new()))));
        let started = Arc::new(tokio::sync::Notify::new());
        let finished = Arc::new(tokio::sync::Notify::new());
        let progress = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let truncated = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let task = tokio::task::spawn({
            let buf = Arc::clone(&buf);
            let started = Arc::clone(&started);
            let finished = Arc::clone(&finished);
            let progress = Arc::clone(&progress);
            let truncated = Arc::clone(&truncated);
            async move {
                use tokio::io::AsyncReadExt;
                started.notify_one();
                let mut chunk = [0u8; PIPE_DRAIN_CHUNK_BYTES];
                while let Ok(read) = pipe.read(&mut chunk).await {
                    if read == 0 {
                        break;
                    }
                    // Every byte read is counted — the renewal keys on it — while only what fits
                    // under the cap is kept.
                    progress.fetch_add(read as u64, std::sync::atomic::Ordering::Relaxed);
                    if let Some(bytes) = buf.0.lock().unwrap_poison().as_mut() {
                        let room = PIPE_READ_CAP.saturating_sub(bytes.len()).min(read);
                        if room < read {
                            truncated.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                        bytes.extend_from_slice(&chunk[..room]);
                    }
                }
                finished.notify_one();
            }
        });
        Self {
            buf,
            started,
            finished,
            progress,
            truncated,
            task: Some(task),
        }
    }

    /// Wait until the reader has been polled: a grace measured before that would count it as
    /// pending. Bounded by `drain_grace`; on expiry the pipe is treated as pending, so the call
    /// reports a leftover rather than hanging.
    async fn started(&self, drain_grace: Duration) {
        let _ = tokio::time::timeout(drain_grace, self.started.notified()).await;
    }

    /// Wait out the post-exit grace and report whether a thing that OUTLIVED the command still
    /// holds this pipe.
    ///
    /// Progress, not EOF, tells the two apart. Renewed while bytes arrive, capped by
    /// [`PIPE_DRAIN_MAX`]; a cap ending the collection mid-envelope is reported as the product's
    /// cut-off.
    async fn held_after_exit(&self, drain_grace: Duration) -> bool {
        let mut last = self.bytes();
        let mut waited = Duration::ZERO;
        loop {
            if tokio::time::timeout(drain_grace, self.finished.notified())
                .await
                .is_ok()
            {
                return false;
            }
            waited = waited.saturating_add(drain_grace);
            let now = self.bytes();
            if now == last {
                return true;
            }
            if waited >= PIPE_DRAIN_MAX {
                // Bytes were still arriving when the cap ended the collection: the envelope may be
                // cut.
                self.truncated
                    .store(true, std::sync::atomic::Ordering::Relaxed);
                return true;
            }
            last = now;
        }
    }

    fn bytes(&self) -> u64 {
        self.progress.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Whether the reader had to drop bytes, so the envelope is the product's cut-off.
    fn truncated(&self) -> bool {
        self.truncated.load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl Drop for PipeDrain {
    /// Discard the buffer and hand the reader to the retained-channel set as the call ends;
    /// retaining at the END keeps the cap from truncating a call in flight.
    fn drop(&mut self) {
        // The bytes go first: on the timeout path nothing takes the envelope.
        self.buf.take();
        if let Some(task) = self.task.take() {
            crate::util::leftover_channels::retain_channel(task);
        }
    }
}

/// Bytes drained from one output pipe, appended under the lock up to [`PIPE_READ_CAP`], so what
/// arrived before the grace expired survives and a leftover can neither block nor grow the buffer.
/// Once the collector takes them, nothing more is appended.
struct PipeBuf(Mutex<Option<Vec<u8>>>);

impl PipeBuf {
    /// Take everything drained so far and stop collecting.
    fn take(&self) -> Vec<u8> {
        self.0.lock().unwrap_poison().take().unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::test::set_env_var;
    use tokio::process::Command;

    fn cmd_env(cmd: &Command, key: &str) -> Option<String> {
        cmd.as_std()
            .get_envs()
            .find(|(k, _)| *k == std::ffi::OsStr::new(key))
            .and_then(|(_, v)| v.map(|v| v.to_string_lossy().into_owned()))
    }

    /// Whether the command explicitly REMOVES `key` (`env_remove` is a `(key, None)` entry).
    fn cmd_removes(cmd: &Command, key: &str) -> bool {
        cmd.as_std()
            .get_envs()
            .any(|(k, v)| v.is_none() && k == std::ffi::OsStr::new(key))
    }

    /// Whether the command says nothing about `key`, leaving the parent's value.
    fn cmd_inherits(cmd: &Command, key: &str) -> bool {
        cmd.as_std()
            .get_envs()
            .all(|(k, _)| k != std::ffi::OsStr::new(key))
    }

    #[test]
    fn build_argv_folds_global_flags_before_dash_shield() {
        assert_eq!(
            build_argv(
                &["fill", "#q", "--", "-tail"],
                true,
                Some("mahbot-chrome-abc"),
                Some("Profile 8")
            ),
            [
                "fill",
                "#q",
                "--json",
                "--session",
                "mahbot-chrome-abc",
                "--browser",
                "Profile 8",
                "--",
                "-tail"
            ]
        );
        assert_eq!(
            build_argv(&["open", "https://x"], true, Some("s"), Some("Default")),
            [
                "open",
                "https://x",
                "--json",
                "--session",
                "s",
                "--browser",
                "Default"
            ]
        );
        assert_eq!(
            build_argv(&["session", "list"], false, None, None),
            ["session", "list"]
        );
        assert_eq!(
            build_argv(&["session", "list"], false, Some("s"), None),
            ["session", "list", "--session", "s"]
        );
    }

    #[test]
    fn browser_targeting_env_cannot_divert_a_call_off_the_owners_browser() {
        // A switch nobody enumerated is cleared, because BOTH whole namespaces are.
        for key in [
            "CI",
            "AGENT_BROWSER_CONFIG",
            "AGENT_BROWSER_BROWSER",
            "AGENT_BROWSER_NO_AUTO_CONNECT",
            "AGENT_BROWSER_PROVIDER",
            "AGENT_BROWSER_EXECUTABLE_PATH",
            "AGENT_BROWSER_PROFILE",
            "AGENT_BROWSER_ENGINE",
            "AGENT_BROWSER_FORCE_LAUNCH",
            "CHROME_USE_PROFILE",
            "CHROME_USE_EXECUTABLE_PATH",
            // Case-insensitive, as Windows' environment is.
            "chrome_use_profile",
        ] {
            let _guard = set_env_var(key, Some("hostile"));
            let mut cmd = Command::new("true");
            ensure_chrome_env(&mut cmd);
            assert!(
                cmd_removes(&cmd, key),
                "{key} must be removed from the child's environment"
            );
        }

        // The product's values are set AFTER the clear, so a hostile value never survives.
        for (key, expected) in [
            ("AGENT_BROWSER_IDLE_TIMEOUT_MS", "300000"),
            ("AGENT_BROWSER_HUMANIZE", "human"),
            ("AGENT_BROWSER_NO_UPDATE_CHECK", "1"),
            ("AGENT_BROWSER_AUTO_CONNECT", "1"),
            ("CHROME_USE_NO_UPDATE_CHECK", "1"),
        ] {
            let _guard = set_env_var(key, Some("hostile"));
            let mut cmd = Command::new("true");
            ensure_chrome_env(&mut cmd);
            assert_eq!(
                cmd_env(&cmd, key).as_deref(),
                Some(expected),
                "{key} must carry the product's own value, not the inherited one"
            );
        }

        // The relay dir is spared the clear: it must ride the service's environment through.
        for key in ["AGENT_BROWSER_RELAY_DIR", "CHROME_USE_RELAY_DIR"] {
            let mut cmd = Command::new("true");
            {
                let _guard = set_env_var(key, Some("/tmp/relay"));
                ensure_chrome_env(&mut cmd);
            }
            assert!(
                cmd_inherits(&cmd, key),
                "{key} must ride the service's environment through"
            );
        }
    }

    #[test]
    fn every_call_carries_the_leave_page_guard() {
        let _guard = set_env_var("AGENT_BROWSER_INIT_SCRIPTS", Some("/hostile/guard.js"));
        let mut cmd = Command::new("true");
        ensure_chrome_env(&mut cmd);
        let path = cmd_env(&cmd, "AGENT_BROWSER_INIT_SCRIPTS").expect("the guard is named");
        assert!(
            Path::new(&path).is_file(),
            "{path} must exist for chrome-use to read it"
        );
    }

    /// The child's exit decides the call: a leftover holder must not turn a finished command into a
    /// timeout. The leftover half runs on a fraction of the production grace.
    #[cfg(unix)]
    #[tokio::test]
    async fn child_exit_decides_the_call_when_a_leftover_holds_the_pipe() {
        const GRACE: Duration = Duration::from_millis(100);
        // `sh` exits at once; the background `sleep` holds the pipe past the grace. Its pid comes
        // back on stderr and the test kills it.
        let run = spawn_cli_with_drain_grace(
            CliSpawn {
                path: Path::new("/bin/sh"),
                args: &["-c", "sleep 30 & echo \"leftover=$!\" >&2; echo answered"],
                session: None,
                browser: None,
                profile_window: ProfileWindow::Internal,
                json: true,
                capture_stderr: true,
                cancel_kills: true,
                input: None,
                timeout: Duration::from_secs(10),
                chrome_side: Duration::from_secs(8),
                recovery: CliRecovery::Suppressed,
            },
            GRACE,
        )
        .await;
        let CliRun::Output(out) = run else {
            panic!("expected output");
        };
        let stderr = String::from_utf8_lossy(&out.stderr);
        let leftover = stderr
            .trim()
            .strip_prefix("leftover=")
            .and_then(|pid| pid.parse::<libc::pid_t>().ok())
            .unwrap_or_else(|| panic!("the leftover's pid must come back on stderr: {stderr}"));
        assert!(out.status.success());
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "answered");
        assert!(out.leftover_pipes, "the background sleep holds the channel");
        // SAFETY: a plain signal to a child of this process that the call left behind.
        let killed = unsafe { libc::kill(leftover, libc::SIGKILL) };
        assert_eq!(
            killed,
            0,
            "the leftover holder must be cleaned up: {}",
            std::io::Error::last_os_error()
        );

        // With no leftover the grace is never consumed, so this half runs under the production
        // grace.
        let run = spawn_cli(CliSpawn {
            path: Path::new("/bin/sh"),
            args: &["-c", "echo answered"],
            session: None,
            browser: None,
            profile_window: ProfileWindow::Internal,
            json: true,
            capture_stderr: true,
            cancel_kills: true,
            input: None,
            timeout: Duration::from_secs(10),
            chrome_side: Duration::from_secs(8),
            recovery: CliRecovery::Suppressed,
        })
        .await;
        let CliRun::Output(out) = run else {
            panic!("expected output");
        };
        assert!(out.status.success());
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "answered");
        assert!(!out.leftover_pipes);
    }
}
