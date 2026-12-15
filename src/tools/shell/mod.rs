//! The shell tool: a command string run by the platform's shell, its output captured, its process
//! tree contained, its bounds enforced. Two modes ([`ShellMode`]) share everything below: `Full` is
//! an agent's own shell, `ReadOnly` lets through what the guard ([`readonly`]) allows; [`bg`] is
//! how a `Full` agent starts a command meant to outlive the call. The command's own EXIT STATUS
//! decides a call, never the fate of the pipe readers: a leftover holding a capture pipe open past
//! the drain bound is abandoned work, its tree ended on detection ([`stop_leftover`]) and the
//! command's own result kept. `leftovers` decides what is reported ([`LeftoverPolicy`]): an agent's
//! command keeps its own status and names what it could not stop, while a program the product runs
//! for itself has its leftover ended first ([`ShellRunResult::EndedWithLeftovers`]). Only a stop
//! that does not take is reported: the channel is retained on our side (past the retained-channel
//! cap that guarantee ends, [`crate::util::leftover_channels`]) and named with how to stop it. The
//! Windows runner ([`plan`]) and the grep engine ([`grep_engine`]) share the capture ([`Readers`]),
//! the containment ([`tree`]) and the bounds ([`Watchdog`]).

use crate::{Tool, Workspace};
use async_trait::async_trait;
use directories::UserDirs;
use futures_util::stream::{FuturesUnordered, StreamExt};
use regex::RegexSet;
use serde_json::json;
use std::collections::HashSet;
use std::ffi::{OsStr, OsString};
use std::fmt::Write;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Stdio;
#[cfg(windows)]
use std::sync::OnceLock;
use std::time::Duration;

use super::listing::{ListingEntry, format_listing, human_readable_size};
use super::with_note;
use crate::util::TOOL_OUTPUT_BUDGET_BYTES;
use crate::util::TRUNCATED_MIDDLE;
use crate::util::UnwrapPoison;
use crate::util::excerpt::failure_excerpt;
use crate::util::omitted_lines;
use crate::util::push_line;
use crate::util::strip_ansi_escapes;

mod bg;
pub(crate) mod grep_engine;
mod mem;
mod plan;
mod profiles;
mod readonly;
mod scan;
mod tree;
mod windows_line;
mod windows_text;

pub(crate) use self::bg::BackgroundSessions;
use self::profiles::{CARGO_COMPILE_PREFIXES, GEN_FALLBACK, PROFILES, Profile};
pub use self::readonly::ShellMode;
use self::readonly::check_command;
use self::tree::{RunOwner, Tree};

/// The shell a validated command string runs through (`sh -c`, or `cmd.exe` with
/// [`WINDOWS_COMMAND_SWITCHES`]); platform rules read this value, not a `cfg` branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ShellPlatform {
    Unix,
    Windows,
}

/// The running process's [`ShellPlatform`]; its spawn side ([`build_shell_command`]) must not
/// drift.
pub(super) const SHELL_PLATFORM: ShellPlatform = if cfg!(windows) {
    ShellPlatform::Windows
} else {
    ShellPlatform::Unix
};

/// Whether this build's `mktemp` is BSD's (macOS) or GNU's: they disagree about `-t` and about
/// where a bare call lands.
pub(super) const BSD_MKTEMP: bool = cfg!(target_os = "macos");

/// The interpreter a Windows shell run starts, named once for [`build_shell_command`].
#[cfg(windows)]
const WINDOWS_COMMAND_INTERPRETER: &str = "cmd.exe";

/// The switches the Windows interpreter always starts with, ahead of `/C`: `/D` disables AutoRun,
/// `/E:ON` and `/V:OFF` pin extensions on and delayed expansion off — all otherwise read from the
/// machine's registry. Only this shell is pinned: a `cmd` or `powershell` a command starts for
/// itself keeps the machine's settings.
const WINDOWS_COMMAND_SWITCHES: &str = "/D /E:ON /V:OFF";

/// The frame every refusal opens with, then the cause; spelled once so its four renderers cannot
/// drift.
pub(super) const REFUSAL_FRAME: &str = "Command not run: ";

pub(super) fn framed_refusal(frame: &str, cmd: &str, why: &str, suggestion: &str) -> String {
    format!("{frame}{why}\nCommand: `{cmd}`\nSuggestion: {suggestion}")
}

/// Shell builtins/prefixes to skip when extracting the primary command; `su` is absent on purpose —
/// it would bypass read-only validation.
pub(super) const SHELL_PREFIXES: &[&str] = &[
    "cd",
    "pushd",
    "popd",
    "export",
    "source",
    ".",
    "sudo",
    "time",
    // `!` negation: the first-command-word scan must skip it (`time ! rm -rf ./x` dispatches `rm`).
    "!",
    "command",
    "builtin",
    "env",
    "nohup",
    "exec",
    "nice",
    "noglob",
    "nocorrect",
    "eval",
    "npx",
];

#[cfg(test)]
pub(super) const NON_DELEGATING_PREFIXES: &[&str] =
    &["cd", "pushd", "popd", "export", "source", "."];

/// Git global flags between `git` and its subcommand, space-separated values only. Never a boolean
/// flag like `--bare`: `find_first_non_flag_index` skips two words per entry, swallowing the
/// subcommand.
const GIT_GLOBAL_FLAGS: &[&str] = &["-C", "--git-dir", "--work-tree", "-c"];

pub(crate) const DEFAULT_SHELL_TIMEOUT: Duration = Duration::from_secs(600);
/// Absolute maximum shell timeout (1 hour), so agents cannot set absurd ones.
const MAX_SHELL_TIMEOUT_SECS: u64 = 3600;
/// Default post-exit drain bound (seconds): no EOF past it means a leftover holds a capture pipe.
const DEFAULT_OUTPUT_DRAIN_TIMEOUT_SECS: u64 = 10;
/// [`output_drain_timeout`]'s knob: an operator's drain-bound override, in whole seconds.
const DRAIN_ENV: &str = "MAHBOT_SHELL_DRAIN_TIMEOUT_SECS";
/// Grace for readers to return buffered output after a group kill, and the bound within which a
/// stopped leftover's pipes must close ([`stop_leftover`]).
const DRAIN_CANCEL_GRACE: Duration = Duration::from_secs(2);
/// How often a running command's tree is sampled for resident memory ([`mem`]), a walk per sample.
const MEMORY_SAMPLE_INTERVAL: Duration = Duration::from_millis(250);
/// Head bytes each stream's capture collects during the run ([`CaptureBudget`]): this head, the
/// [`SHELL_PIPE_TAIL_CAP`] end and the [`TRUNCATED_MIDDLE`] join — 288 KB, which a lossy decode can
/// expand threefold, so both stay below 1 MB and no truncation is needed.
const SHELL_PIPE_READ_CAP: usize = 256 * 1024;
/// Bytes kept from the *end* of a stream the head had no room for: the verdict is written last.
const SHELL_PIPE_TAIL_CAP: usize = 32 * 1024;
const TIMEOUT_OUTPUT_TAIL_CHARS: usize = 2_000;
const ENGINE_FAILURE_DETAIL_CHARS: usize = 200;

/// The reduced environment for the product's own work and an agent's fallback — never secrets. Temp
/// variables come from [`crate::temp::shell_temp_vars`].
#[cfg(not(target_os = "windows"))]
const FALLBACK_ENV_VARS: &[&str] = &[
    "PATH", "HOME", "TERM", "LANG", "LC_ALL", "LC_CTYPE", "USER", "SHELL",
];

/// [`FALLBACK_ENV_VARS`] plus the Windows names program resolution and cmd.exe need.
#[cfg(target_os = "windows")]
const FALLBACK_ENV_VARS: &[&str] = &[
    "PATH",
    "PATHEXT",
    "HOME",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "COMSPEC",
    "TERM",
    "LANG",
    "USERNAME",
];

/// The environment the product's own work runs in, and an agent's command's fallback
/// ([`agent_env_pairs`]): [`FALLBACK_ENV_VARS`] at their baseline values, then the temp variables
/// from [`crate::temp::shell_temp_vars`], the pair the read-only guard's temp model reads, so a
/// child's temp location cannot drift.
#[must_use]
pub(crate) fn internal_env_pairs() -> Vec<(OsString, OsString)> {
    let mut pairs = Vec::new();
    for &name in FALLBACK_ENV_VARS {
        if let Some(value) = baseline_env_value(name) {
            pairs.push((OsString::from(name), OsString::from(value)));
        }
    }
    for (name, value) in crate::temp::shell_temp_vars() {
        pairs.push((OsString::from(name), OsString::from(value)));
    }
    pairs
}

/// The environment an agent's command runs in: the owner's own ([`crate::shell_env::snapshot`])
/// once a read has succeeded, with the data-location home and the pinned temp names applied last,
/// so a command cannot write into his real home or temp area; the reduced [`internal_env_pairs`]
/// otherwise.
#[must_use]
pub(crate) fn agent_env_pairs() -> Vec<(OsString, OsString)> {
    crate::shell_env::snapshot()
        .map_or_else(internal_env_pairs, |owner| agent_env_pairs_from(&owner))
}

/// [`agent_env_pairs`] for a read not yet published: what commands *will* get.
#[must_use]
pub(crate) fn agent_env_pairs_from(
    owner: &crate::shell_env::OwnerEnv,
) -> Vec<(OsString, OsString)> {
    let mut pairs = owner.vars().to_vec();
    let mut overrides: Vec<(OsString, OsString)> = Vec::new();
    if let Some(home) = baseline_env_value("HOME") {
        overrides.push((OsString::from("HOME"), OsString::from(home)));
    }
    for (name, value) in crate::temp::shell_temp_vars() {
        overrides.push((OsString::from(name), OsString::from(value)));
    }
    // Replace the owner's values in place, so the list is exactly what the child sees.
    for (name, value) in overrides {
        match pairs.iter().position(|(existing, _)| *existing == name) {
            Some(index) => pairs[index].1 = value,
            None => pairs.push((name, value)),
        }
    }
    pairs
}

/// Apply `pairs` to a child's environment from nothing: the one clear-and-fill spawn environment.
fn apply_env_pairs(cmd: &mut std::process::Command, pairs: &[(OsString, OsString)]) {
    cmd.env_clear();
    cmd.envs(pairs.iter().map(|(name, value)| (name, value)));
}

pub(crate) fn apply_agent_env(cmd: &mut tokio::process::Command) {
    apply_env_pairs(cmd.as_std_mut(), &agent_env_pairs());
}

/// Start `program` with `env` as the child's whole environment and `dir` as its directory.
///
/// On macOS the program is named by the absolute path its search list resolves to
/// ([`resolve_program_path`]) so `std` takes its non-forking start — it forks for a bare name
/// whenever the command sets `PATH`, and a forked child makes macOS print a memory-tooling line per
/// command; `argv[0]` keeps the bare name. Environment, directory, streams, process group and exit
/// status stay the caller's.
#[must_use]
pub(crate) fn program_command(
    program: &str,
    env: &[(OsString, OsString)],
    dir: Option<&Path>,
) -> std::process::Command {
    // macOS only: elsewhere every name is left as given.
    #[cfg(target_os = "macos")]
    let resolved = if program.contains('/') {
        None
    } else {
        resolve_program_path(program, env, dir).filter(|path| is_mach_o(path))
    };
    #[cfg(not(target_os = "macos"))]
    let resolved: Option<PathBuf> = None;
    let mut cmd =
        std::process::Command::new(resolved.as_deref().unwrap_or_else(|| Path::new(program)));
    if resolved.is_some() {
        // The resolved path is only the spelling: `argv[0]` stays as it would be.
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.arg0(program);
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
    }
    if let Some(dir) = dir {
        cmd.current_dir(dir);
    }
    apply_env_pairs(&mut cmd, env);
    cmd
}

/// `/usr/bin:/bin` — Darwin's `_PATH_DEFPATH`, `execvp`'s fallback when there is no `PATH`.
#[cfg(target_os = "macos")]
const DEFAULT_SEARCH_PATH: &str = "/usr/bin:/bin";

/// The path [`program_command`] names `program` by: the first entry of `env`'s search list holding
/// an executable regular file by that name ([`DEFAULT_SEARCH_PATH`] without `PATH`), with
/// `execvp`'s rules — entries in order, a relative entry against the child's directory — the result
/// made absolute. Residues: the permission test happens once here where `execvp` repeats it in the
/// child, so a permission changing in between fails the start.
#[cfg(target_os = "macos")]
fn resolve_program_path(
    program: &str,
    env: &[(OsString, OsString)],
    base_dir: Option<&Path>,
) -> Option<PathBuf> {
    let search = env.iter().find(|(name, _)| name == "PATH").map_or_else(
        || OsString::from(DEFAULT_SEARCH_PATH),
        |(_, value)| value.clone(),
    );
    // Resolved only if a relative or empty entry needs it: the product's own entries are absolute.
    let mut search_dir: Option<PathBuf> = base_dir.map(Path::to_path_buf);
    std::env::split_paths(&search)
        .map(|entry| {
            if entry.is_absolute() {
                entry.join(program)
            } else {
                search_dir
                    .get_or_insert_with(|| std::env::current_dir().unwrap_or_default())
                    .join(&entry)
                    .join(program)
            }
        })
        .find(|candidate| is_executable_file(candidate))
        .and_then(|candidate| std::path::absolute(candidate).ok())
}

/// Whether `path` is a regular file the effective user may execute — `execvp`'s own test,
/// `access(X_OK)` included.
#[cfg(target_os = "macos")]
fn is_executable_file(path: &Path) -> bool {
    use std::os::unix::ffi::OsStrExt;
    if !path.is_file() {
        return false;
    }
    let Ok(c_path) = std::ffi::CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    // SAFETY: `c_path` is a valid NUL-terminated path and `access` only reads it.
    unsafe { libc::access(c_path.as_ptr(), libc::X_OK) == 0 }
}

/// Whether `path` begins with a Mach-O header — thin (`MH_MAGIC`/`MH_MAGIC_64`) or universal
/// (`FAT_MAGIC`/`FAT_MAGIC_64`), both byte orders: the images the kernel starts directly.
/// (`CAFEBABE` also heads a Java class file, accepted here.) Anything else with an execute bit
/// keeps the bare name and forks, the conservative direction twice over: naming a script here would
/// turn a search that moves on into a start that fails.
#[cfg(target_os = "macos")]
fn is_mach_o(path: &Path) -> bool {
    use std::io::Read;
    let Ok(mut file) = std::fs::File::open(path) else {
        return false;
    };
    let mut head = [0u8; 4];
    if file.read_exact(&mut head).is_err() {
        return false;
    }
    matches!(
        &head,
        b"\xCF\xFA\xED\xFE"
            | b"\xFE\xED\xFA\xCF"
            | b"\xCE\xFA\xED\xFE"
            | b"\xFE\xED\xFA\xCE"
            | b"\xCA\xFE\xBA\xBE"
            | b"\xBE\xBA\xFE\xCA"
            | b"\xCA\xFE\xBA\xBF"
            | b"\xBF\xBA\xFE\xCA"
    )
}

/// Build a [`tokio::process::Command`] running `command` in the workspace root under
/// [`agent_env_pairs`]. On Unix the child leads its own process group, so the timeout handler kills
/// the whole tree with one PGID signal; the interpreter is named by the path its search list
/// resolves to. Windows keeps the bare `cmd.exe` name under [`WINDOWS_COMMAND_SWITCHES`], its child
/// put under a job object right after the spawn.
fn build_shell_command(command: &str, workspace_root: &Path) -> tokio::process::Command {
    // The interpreter is named under the very environment the child is handed.
    let env = agent_env_pairs();

    #[cfg(not(target_os = "windows"))]
    let process = {
        let mut p: tokio::process::Command =
            program_command("sh", &env, Some(workspace_root)).into();
        p.arg("-c").arg(command);
        // Lead a new process group so grandchildren inherit the PGID and die together on timeout.
        #[cfg(unix)]
        {
            p.process_group(0);
        }
        p
    };

    #[cfg(target_os = "windows")]
    let process = {
        let mut p: tokio::process::Command =
            program_command(WINDOWS_COMMAND_INTERPRETER, &env, Some(workspace_root)).into();
        // `raw_arg`, not `arg`: std's escaping belongs to `CommandLineToArgvW`, which `cmd.exe`
        // does not follow, and would re-escape the command's quotes to `\"` — cmd.exe keeps those
        // literally, so a quoted first word (an install under `C:\Program Files\…`) would not
        // resolve.
        p.raw_arg(format!("{WINDOWS_COMMAND_SWITCHES} /C \"{command}\""));
        p
    };

    process
}

/// The shared setup of a direct program run: argv, cwd, its own process group or the runner's job,
/// and `apply_env` last. `cwd` is the caller's choice, not necessarily a workspace.
fn program_command_with(
    program: &Path,
    args: &[String],
    cwd: &Path,
    apply_env: impl FnOnce(&mut tokio::process::Command),
) -> tokio::process::Command {
    let mut process = tokio::process::Command::new(program);
    process.args(args);
    #[cfg(unix)]
    {
        process.process_group(0);
    }
    #[cfg(target_os = "windows")]
    process.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
    process.current_dir(cwd);
    apply_env(&mut process);
    process
}

/// Run `program` with `args` as argv — no shell in between, so no argument can be reinterpreted as
/// shell syntax. Containment as a shell run's: `cwd`, the OWNER's environment (his own once a read
/// has succeeded, the reduced fallback until then) and its own process group. These are the owner's
/// commands doing his work, so his environment goes over whole; the product's own work goes through
/// [`internal_program_command`] instead.
fn build_program_command(program: &Path, args: &[String], cwd: &Path) -> tokio::process::Command {
    program_command_with(program, args, cwd, apply_agent_env)
}

/// [`build_program_command`] with `extra` variables applied last — the product's own facts.
fn build_program_command_with(
    program: &Path,
    args: &[String],
    cwd: &Path,
    extra: &[(OsString, OsString)],
) -> tokio::process::Command {
    program_command_with(program, args, cwd, |process| {
        let mut env = agent_env_pairs();
        env.extend_from_slice(extra);
        apply_env_pairs(process.as_std_mut(), &env);
    })
}

/// The one product-owned command: `extra` over the reduced [`internal_env_pairs`], and end-of-file
/// on stdin, so a program that asks a question never reads the daemon's own. On Windows its run
/// gets the job object: a product program starts descendants of its own and none may outlive the
/// product.
fn internal_program_command(
    cwd: &Path,
    program: &Path,
    args: &[String],
    extra: &[(OsString, OsString)],
) -> tokio::process::Command {
    let mut env = internal_env_pairs();
    env.extend_from_slice(extra);
    program_command_with(program, args, cwd, |process| {
        process.stdin(Stdio::null());
        apply_env_pairs(process.as_std_mut(), &env);
    })
}

#[derive(Debug)]
enum ShellRunResult {
    Completed {
        stdout: Vec<u8>,
        stderr: Vec<u8>,
        status: std::process::ExitStatus,
        elapsed: Duration,
    },
    /// The main process exited; its OWN status and the output up to the drain bound are the result,
    /// though a leftover still holds a capture pipe open ([`stop_leftover`]'s residual case). Only
    /// [`LeftoverPolicy::Command`] produces it. `scope` is the live process group id (unix) or the
    /// reaped root pid (Windows): the note offers `kill -TERM -<pgid>` or lists the tree by parent
    /// with `tasklist /FI "PPID eq <pid>"`.
    ExitedWithLeftovers {
        stdout: Vec<u8>,
        stderr: Vec<u8>,
        status: std::process::ExitStatus,
        scope: Option<u32>,
        elapsed: Duration,
    },
    /// The main process exited but a leftover held a capture pipe open past the drain bound, so the
    /// tree was ended ([`LeftoverPolicy::Program`]). Its own status is the verdict.
    EndedWithLeftovers {
        stdout: Vec<u8>,
        stderr: Vec<u8>,
        status: std::process::ExitStatus,
        elapsed: Duration,
    },
    TimedOut {
        stdout: Vec<u8>,
        stderr: Vec<u8>,
        pid: Option<u32>,
        elapsed: Duration,
    },
    /// The run's tree grew past the memory ceiling and was ended like a timeout; `used` is the
    /// sample that tripped the watchdog, `limit` the ceiling. A variant of its own, never a
    /// timeout.
    MemoryExceeded {
        stdout: Vec<u8>,
        stderr: Vec<u8>,
        pid: Option<u32>,
        elapsed: Duration,
        used: u64,
        limit: u64,
    },
    SpawnFailed(std::io::Error),
}

/// What a run does when its main process exited but a leftover still holds a capture pipe past the
/// drain bound — one policy per run, so the two behaviours cannot drift ([`leftover_result`]).
///
/// `Command` stops the leftover and keeps the command's own status and output; `Program` ends the
/// whole tree at once and keeps the status already produced.
#[derive(Clone, Copy)]
pub(super) enum LeftoverPolicy {
    /// An agent's command: stop the leftover, then report the run's own status.
    Command,
    /// A program this product runs for itself: end the run's tree, then report the status produced.
    Program,
}

enum WaitOutcome {
    /// The child exited, or the wait failed: `child.wait()`'s result is handed on.
    Exited(std::io::Result<std::process::ExitStatus>),
    /// The timeout expired — a stop.
    TimedOut,
    /// A memory sample crossed the ceiling: a stop, carrying both figures so the failure reports
    /// them.
    MemoryExceeded { used: u64, limit: u64 },
}

struct MemorySample {
    used: u64,
    limit: u64,
}

/// The bounds every runner watches over the tree it spawned: one deadline, one memory cadence, the
/// warn-once flag.
struct Watchdog {
    deadline: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>,
    sample: tokio::time::Interval,
    measure_failed: bool,
}

impl Watchdog {
    /// `timeout` is the whole-run deadline; `None` leaves a future pending forever, so the other
    /// bounds still fire. The memory cadence is [`MEMORY_SAMPLE_INTERVAL`] for every run.
    pub(in crate::tools::shell) fn new(timeout: Option<Duration>) -> Self {
        let mut sample = tokio::time::interval(MEMORY_SAMPLE_INTERVAL);
        sample.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let deadline: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>> =
            match timeout {
                Some(timeout) => Box::pin(tokio::time::sleep(timeout)),
                None => Box::pin(std::future::pending()),
            };
        Self {
            deadline,
            sample,
            measure_failed: false,
        }
    }

    /// Sample the trees of the run's live members and report the first total over `limit`. Fail
    /// open, loudly once: a watchdog that killed a command it could not measure would be worse than
    /// the unbounded command it exists to stop. A pid that does not answer is left out of the sum.
    pub(in crate::tools::shell) fn measure(
        &mut self,
        pids: &[u32],
        limit: u64,
    ) -> Option<MemorySample> {
        if pids.is_empty() {
            return None;
        }
        let mut used = 0_u64;
        let mut measured = false;
        for pid in pids {
            if let Some(rss) = mem::tree_rss(*pid) {
                measured = true;
                used = used.saturating_add(rss);
            }
        }
        if !measured {
            if !self.measure_failed {
                self.measure_failed = true;
                tracing::warn!(
                    pid = pids[0],
                    "memory watchdog cannot measure the command's tree; the run continues \
                     without a memory bound"
                );
            }
            return None;
        }
        (used > limit).then_some(MemorySample { used, limit })
    }
}

/// The three standard streams of a run, as a member's redirect spelling names them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stream {
    Stdin,
    Stdout,
    Stderr,
}

/// How many bytes one stream of a run's capture may keep ([`SHELL_PIPE_READ_CAP`]). The
/// single-child runner has one per pipe; a plan one per *stream*, so a member flooding stdout
/// cannot truncate a later member's stderr. What the cap refuses is kept as the stream's *end*.
#[derive(Clone)]
struct CaptureBudget {
    head: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    tail: std::sync::Arc<std::sync::Mutex<Vec<u8>>>,
}

impl CaptureBudget {
    fn new(cap: usize) -> Self {
        Self {
            head: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(cap)),
            tail: std::sync::Arc::new(std::sync::Mutex::new(Vec::new())),
        }
    }

    /// Charge `bytes` against the budget, returning how many the reader may keep. A spent budget
    /// keeps nothing and the reader keeps reading: the cap is a capture bound, never back-pressure.
    fn claim(&self, bytes: usize) -> usize {
        use std::sync::atomic::Ordering;

        let mut remaining = self.head.load(Ordering::Relaxed);
        loop {
            let take = bytes.min(remaining);
            if take == 0 {
                return 0;
            }
            match self.head.compare_exchange_weak(
                remaining,
                remaining - take,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return take,
                Err(actual) => remaining = actual,
            }
        }
    }

    /// Keep what the head refused — where a run says how it ended — up to [`SHELL_PIPE_TAIL_CAP`].
    fn keep_end(&self, refused: &[u8]) {
        let mut tail = self.tail.lock().unwrap_poison();
        tail.extend_from_slice(refused);
        let excess = tail.len().saturating_sub(SHELL_PIPE_TAIL_CAP);
        tail.drain(..excess);
    }

    /// The end the head had no room for, taken: empty when the stream fitted.
    fn take_end(&self) -> Vec<u8> {
        std::mem::take(&mut *self.tail.lock().unwrap_poison())
    }
}

/// Read an async stream up to what `budget` still allows, appending what is kept to `buf` and
/// draining the rest so a full pipe never back-pressures the child. Returns on `cancel` or EOF —
/// the timeout path still collects partial output when grandchildren hold the write end open.
async fn read_stream_limited(
    reader: &mut (impl tokio::io::AsyncRead + Unpin),
    budget: &CaptureBudget,
    cancel: tokio_util::sync::CancellationToken,
    buf: &std::sync::Mutex<Vec<u8>>,
) {
    use tokio::io::AsyncReadExt;

    let mut chunk = [0u8; 8192];
    loop {
        tokio::select! {
            biased;
            result = reader.read(&mut chunk) => {
                match result {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        // Keep what the budget allows, the rest as the stream's end: never stalls,
                        // never loses the verdict.
                        let keep = budget.claim(n);
                        if keep > 0 {
                            buf.lock().unwrap_poison().extend_from_slice(&chunk[..keep]);
                        }
                        budget.keep_end(&chunk[keep..n]);
                    }
                }
            }
            () = cancel.cancelled() => break,
        }
    }
}

/// Spawn a task that reads a pipe into `buf`, stopping on `cancel` and running to EOF otherwise.
fn spawn_pipe_reader(
    pipe: impl tokio::io::AsyncRead + Unpin + Send + 'static,
    budget: CaptureBudget,
    cancel: tokio_util::sync::CancellationToken,
    buf: std::sync::Arc<std::sync::Mutex<Vec<u8>>>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut pipe = pipe;
        read_stream_limited(&mut pipe, &budget, cancel, &buf).await;
    })
}

/// A capture pipe that also hands every byte to the run's [`CompleteOutput`]: the budget decides
/// what stays inline, never what is kept at all.
struct TeeReader<R> {
    pipe: R,
    output: Option<CompleteOutput>,
}

impl<R: tokio::io::AsyncRead + Unpin> tokio::io::AsyncRead for TeeReader<R> {
    fn poll_read(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &mut tokio::io::ReadBuf<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        let this = self.get_mut();
        let filled = buf.filled().len();
        let result = std::pin::Pin::new(&mut this.pipe).poll_read(cx, buf);
        if result.is_ready()
            && let Some(output) = &this.output
        {
            output.write(&buf.filled()[filled..]);
        }
        result
    }
}

/// Where a direct run's complete output goes once it outgrows the inline budget
/// ([`TOOL_OUTPUT_BUDGET_BYTES`]): a file in the caller's directory holding every byte both streams
/// delivered, recorded in [`SPILL_OWNERS`] and deleted when the run ends.
#[derive(Clone)]
struct CompleteOutput(std::sync::Arc<CompleteOutputInner>);

struct CompleteOutputInner {
    dir: PathBuf,
    /// The [`SPILL_OWNERS`] key, resolved at run creation: reader tasks carry no tool identity.
    owner: String,
    state: std::sync::Mutex<SpillState>,
}

enum SpillState {
    /// Below the budget: held in memory, no file yet.
    Buffered(Vec<u8>),
    /// Past it: the file holds the run's output from its first byte.
    Spilling(Spilled),
    /// No file could be kept, so the run falls back to the captured streams — the truncation this
    /// file exists to avoid.
    Unavailable,
}

impl CompleteOutput {
    fn new(dir: &Path) -> Self {
        Self(std::sync::Arc::new(CompleteOutputInner {
            dir: dir.to_path_buf(),
            owner: spill_owner_key(),
            state: std::sync::Mutex::new(SpillState::Buffered(Vec::new())),
        }))
    }

    /// Take bytes the readers have just read, before the budget charges them: the program's output
    /// whether or not they are kept inline.
    fn write(&self, bytes: &[u8]) {
        let mut state = self.0.state.lock().unwrap_poison();
        let mut next = None;
        match &mut *state {
            SpillState::Unavailable => {}
            SpillState::Spilling(spilled) => {
                if !spilled.append(bytes) {
                    tracing::warn!(
                        path = %spilled.path.display(),
                        "complete-output file stopped taking the run's output",
                    );
                    let _ = std::fs::remove_file(&spilled.path);
                    next = Some(SpillState::Unavailable);
                }
            }
            SpillState::Buffered(buffered) => {
                buffered.extend_from_slice(bytes);
                if buffered.len() > TOOL_OUTPUT_BUDGET_BYTES {
                    next = Some(
                        if let Some(spilled) = Self::start_file(&self.0.dir, buffered) {
                            record_spill_owner_as(&self.0.owner, spilled.path.clone());
                            SpillState::Spilling(spilled)
                        } else {
                            tracing::warn!(
                                dir = %self.0.dir.display(),
                                "could not keep the run's complete output in a file",
                            );
                            SpillState::Unavailable
                        },
                    );
                }
            }
        }
        if let Some(next) = next {
            *state = next;
        }
    }

    fn start_file(dir: &Path, buffered: &[u8]) -> Option<Spilled> {
        let mut spilled = Spilled::create(dir)?;
        if spilled.append(buffered) {
            return Some(spilled);
        }
        let _ = std::fs::remove_file(&spilled.path);
        None
    }

    /// The caller's answer: the spill summary naming the file that holds the output whole. Takes
    /// the state, so bytes a straggling reader delivers afterwards are dropped.
    fn finish(&self, output: String) -> String {
        let state = std::mem::replace(
            &mut *self.0.state.lock().unwrap_poison(),
            SpillState::Unavailable,
        );
        match state {
            SpillState::Spilling(spilled) => file_spill_preview(&spilled),
            _ => output,
        }
    }
}

struct Spilled {
    path: PathBuf,
    file: std::fs::File,
    bytes: usize,
    newlines: usize,
    last_newline: bool,
}

impl Spilled {
    /// Reserve a fresh file in `dir`: create-new, so a caller's file is never overwritten.
    fn create(dir: &Path) -> Option<Self> {
        std::fs::create_dir_all(dir).ok()?;
        for _ in 0..SPILL_NAME_ATTEMPTS {
            let path = dir.join(crate::tools::path::format_spill_filename());
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
            {
                Ok(file) => {
                    return Some(Self {
                        path,
                        file,
                        bytes: 0,
                        newlines: 0,
                        last_newline: true,
                    });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(_) => return None,
            }
        }
        None
    }

    /// Append to the file; `false` when it can no longer take the run's output.
    fn append(&mut self, bytes: &[u8]) -> bool {
        use std::io::Write as _;

        if bytes.is_empty() {
            return true;
        }
        if self.file.write_all(bytes).is_err() {
            return false;
        }
        self.bytes += bytes.len();
        self.newlines += bytes
            .iter()
            .fold(0, |lines, byte| lines + usize::from(*byte == b'\n'));
        self.last_newline = bytes.last() == Some(&b'\n');
        true
    }

    /// The line count `str::lines` would report for the file.
    fn lines(&self) -> usize {
        self.newlines + usize::from(!self.last_newline)
    }
}

/// Attempts a fresh complete-output name gets: the retries only cover a random 16-bit collision.
const SPILL_NAME_ATTEMPTS: usize = 16;

/// One capture reader of a run. A completed [`tokio::task::JoinHandle`] must never be awaited again
/// (tokio panics).
struct Reader {
    stream: Captured,
    /// The live buffer this reader fills, bounded by its [`CaptureBudget`].
    buf: std::sync::Arc<std::sync::Mutex<Vec<u8>>>,
    /// The same budget, kept so the collector can take the stream's end.
    budget: CaptureBudget,
    task: ReaderTask,
}

/// The two streams a run captures: a member's stdin is never a capture pipe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Captured {
    Stdout,
    Stderr,
}

impl Captured {
    fn label(self) -> &'static str {
        match self {
            Captured::Stdout => "stdout",
            Captured::Stderr => "stderr",
        }
    }
}

enum ReaderTask {
    Reading(tokio::task::JoinHandle<()>),
    Done,
}

/// The capture readers of one run, in output order: drain under the output bound, collect after a
/// cancel, and on a leftover take what arrived and either let the pipes close or keep the pending
/// readers draining.
#[derive(Default)]
struct Readers {
    readers: Vec<Reader>,
}

impl Readers {
    fn push(
        &mut self,
        stream: Captured,
        pipe: impl tokio::io::AsyncRead + Unpin + Send + 'static,
        budget: CaptureBudget,
        cancel: tokio_util::sync::CancellationToken,
    ) {
        let buf = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        self.readers.push(Reader {
            stream,
            buf: std::sync::Arc::clone(&buf),
            task: ReaderTask::Reading(spawn_pipe_reader(pipe, budget.clone(), cancel, buf)),
            budget,
        });
    }

    /// Drain every reader within `drain_limit`. `false` when the bound expired with a reader still
    /// pending — a leftover holds a pipe open.
    async fn drain(&mut self, drain_limit: Duration) -> bool {
        let limit = tokio::time::sleep(drain_limit);
        tokio::pin!(limit);
        loop {
            if self
                .readers
                .iter()
                .all(|reader| matches!(reader.task, ReaderTask::Done))
            {
                return true;
            }
            // One poll of the reading handles per round: `pending` borrows them.
            let finished = {
                let mut pending = FuturesUnordered::new();
                for (index, reader) in self.readers.iter_mut().enumerate() {
                    if let ReaderTask::Reading(handle) = &mut reader.task {
                        pending.push(async move { (index, handle.await) });
                    }
                }
                tokio::select! {
                    biased;
                    next = pending.next() => next,
                    () = &mut limit => None,
                }
            };
            let Some((index, result)) = finished else {
                return false;
            };
            self.readers[index].store(result);
        }
    }

    /// The run's output: every reader's bytes, in reader order, with `grace` for one still reading.
    async fn collect(&mut self, grace: Duration) -> (Vec<u8>, Vec<u8>) {
        futures_util::future::join_all(self.readers.iter_mut().map(|reader| reader.finish(grace)))
            .await;
        self.take()
    }

    /// Hand every still-pending reader to [`crate::util::leftover_channels`] rather than dropping
    /// it: it keeps draining to EOF, so the leftover holding it is neither blocked by a full pipe
    /// nor killed by a closed read end. Past that set's shared cap of 16 the OLDEST is released.
    fn retain_pending(&mut self) {
        // A pending handle is retained rather than dropped, so its task keeps draining.
        for reader in &mut self.readers {
            if let ReaderTask::Reading(handle) =
                std::mem::replace(&mut reader.task, ReaderTask::Done)
            {
                crate::util::leftover_channels::retain_channel(handle);
            }
        }
    }

    /// Every reader's kept bytes, in reader order, separated by stream, then the ends the heads had
    /// no room for — per stream, since a plan's members share one budget per stream. This is the
    /// leftover path's snapshot: what was collected at detection, never what arrives after.
    fn take(&mut self) -> (Vec<u8>, Vec<u8>) {
        let mut streams = [Vec::new(), Vec::new()];
        let mut ends: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
        for reader in &mut self.readers {
            let bytes = std::mem::take(&mut *reader.buf.lock().unwrap_poison());
            let index = match reader.stream {
                Captured::Stdout => 0,
                Captured::Stderr => 1,
            };
            streams[index].extend_from_slice(&bytes);
            // A shared budget answers the second reader with nothing: its tail was taken.
            ends[index].extend_from_slice(&reader.budget.take_end());
        }
        // A stream longer than the head held says so, then ends where it really did: the verdict a
        // run prints last is never the part that is lost.
        for (stream, end) in streams.iter_mut().zip(ends) {
            if !end.is_empty() {
                stream.push(b'\n');
                stream.extend_from_slice(TRUNCATED_MIDDLE.as_bytes());
                stream.push(b'\n');
                stream.extend_from_slice(&end);
            }
        }
        let [stdout, stderr] = streams;
        (stdout, stderr)
    }
}

impl Reader {
    /// Fold a finished task's outcome in: the reader is done, whatever it kept is in its buffer.
    fn store(&mut self, result: std::result::Result<(), tokio::task::JoinError>) {
        if let Err(e) = result {
            tracing::warn!(%e, "{} reader task panicked", self.stream.label());
        }
        self.task = ReaderTask::Done;
    }

    /// Wait for whatever the reader still holds: immediately when finished, else the cancellation
    /// grace.
    async fn finish(&mut self, grace: Duration) {
        match std::mem::replace(&mut self.task, ReaderTask::Done) {
            ReaderTask::Done => {}
            ReaderTask::Reading(handle) => {
                await_pipe_reader_with_cancellation_timeout(handle, self.stream.label(), grace)
                    .await;
            }
        }
    }
}

/// Await a pipe reader with a grace timeout after a child was killed. One that misses the grace is
/// handed to [`crate::util::leftover_channels`] rather than dropped: it keeps draining to EOF, so
/// nothing it belongs to stalls on a full pipe — until the shared cap of 16, oldest released first.
async fn await_pipe_reader_with_cancellation_timeout(
    mut handle: tokio::task::JoinHandle<()>,
    label: &str,
    cancellation_timeout: Duration,
) {
    if tokio::time::timeout(cancellation_timeout, &mut handle)
        .await
        .is_err()
    {
        tracing::warn!(
            "{label} reader did not respond to cancellation within {cancellation_timeout:?} — \
             it stays detached and keeps draining its pipe"
        );
        crate::util::leftover_channels::retain_channel(handle);
    }
}

/// The two windows a run spends on a leftover: the post-exit drain and the grace a stopped
/// leftover's pipes get to close.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DrainWindows {
    drain: Duration,
    cancel: Duration,
}

impl DrainWindows {
    /// What production spends: the drain bound the env tunes, and the fixed cancel grace.
    fn production() -> Self {
        Self {
            drain: output_drain_timeout(),
            cancel: DRAIN_CANCEL_GRACE,
        }
    }

    /// Production's cancel grace with a shortened drain bound, for a test whose subject is the
    /// drain.
    #[cfg(all(test, unix))]
    fn with_drain(drain: Duration) -> Self {
        Self {
            drain,
            cancel: DRAIN_CANCEL_GRACE,
        }
    }
}

/// Output-drain bound for [`run_command_with_timeout`], overridable via env; tests pass explicit
/// durations.
fn output_drain_timeout() -> Duration {
    crate::util::env_duration_secs(DRAIN_ENV, DEFAULT_OUTPUT_DRAIN_TIMEOUT_SECS)
}

/// Signal the process group of a spawned shell (PGID == the child PID after `process_group(0)`) to
/// end the run's whole tree on a stop. Ordering: the timeout path kills before reaping to avoid a
/// PID-reuse race, the drain path after `child.wait()` — an accepted risk.
#[cfg(unix)]
fn kill_process_group(pid: u32, signal: libc::c_int) {
    let pid_signed: libc::pid_t = pid.try_into().expect("PID fits in pid_t");
    // SAFETY: kill(-pgid, sig) signals an entire process group; the PGID is our own child's PID
    // (its PGID after process_group(0)), so we own every process in it.
    let ret = unsafe { libc::kill(-pid_signed, signal) };
    if ret != 0 {
        let err = std::io::Error::last_os_error();
        // ESRCH: the group is already gone — the ordinary leftover case, not a stray to report.
        if err.raw_os_error() != Some(libc::ESRCH) {
            tracing::warn!(
                pid = pid,
                signal,
                err = %err,
                "kill(-pgid) failed — leftover processes may survive"
            );
        }
    }
}

/// The lifecycle point of the grep engine's scratch spec files: Windows serves a member's spec
/// through a file, and every exit path must clean it up. The removal is the engine's
/// ([`grep_engine::discard_spec_files`]); this guard owns only the point.
struct SpecFiles(Vec<PathBuf>);

impl Drop for SpecFiles {
    fn drop(&mut self) {
        grep_engine::discard_spec_files(&self.0);
    }
}

/// The refusal this call must fail with, if any: the serve decision's own or a rewrite the
/// read-only guard rejected. Only Windows refuses: on unix the original command runs and its `grep`
/// is the real one. `applied` is whether the rewrite reached the shell (the platform's own reading
/// of the line); the agent-facing message is rendered from the cause at the bail site.
fn unserved_refusal(
    platform: ShellPlatform,
    grep_serve: &grep_engine::GrepServe,
    applied: bool,
) -> Option<String> {
    if platform != ShellPlatform::Windows {
        return None;
    }
    grep_serve.refusal.clone().or_else(|| {
        (!applied && grep_serve.rewritten.is_some()).then(|| GUARD_REJECTED_REASON.to_string())
    })
}

/// The telemetry cause for a rewrite produced but never applied, spelled once so the refusal's
/// cause and the stored row's reason cannot drift apart.
const GUARD_REJECTED_REASON: &str = "read-only guard rejected rewrite";

/// What a completed run's engine failure means to this platform.
enum EngineFailure {
    /// The engine reported no account to render: the original command is re-run for the real
    /// `grep`.
    ReRun,
    /// The engine's own short account of the failure (the platform that refuses instead).
    Refused(String),
}

/// Classify a completed run: `Some` when it is the engine failing to serve — the sentinel exit
/// code, the stale-binary lock message, or the refusal marker on a line of its own (matched by line
/// equality, never as a substring: a served run's stderr may echo it inside a matched line).
fn engine_failure(
    status_code: Option<i32>,
    stderr: &[u8],
    platform: ShellPlatform,
) -> Option<EngineFailure> {
    // The engine child is a program this product started and on one path it re-execs the platform's
    // real `grep`, so this stream is read as a program's output, not as UTF-8.
    let text = windows_text::decode(stderr);
    let marked = platform == ShellPlatform::Windows
        && text
            .lines()
            .any(|line| line.trim() == grep_engine::ENGINE_REFUSAL_MARKER);
    if status_code != Some(grep_engine::ENGINE_FAILED_EXIT)
        && !text.contains(grep_engine::STALE_BINARY_LOCK_MSG)
        && !marked
    {
        return None;
    }
    if platform != ShellPlatform::Windows {
        return Some(EngineFailure::ReRun);
    }
    Some(EngineFailure::Refused(engine_cause(&text, marked)))
}

/// The engine's own short account of a failure it reported: the detail after the refusal marker,
/// which it emits first, else the line carrying the stale-binary lock message, else the first
/// non-blank line. The lock message is found by its text because the build that reports it puts it
/// below an error chain.
fn engine_cause(text: &str, marked: bool) -> String {
    // The marked branch is one forward scan; only the other needs the lines materialised.
    let detail = if marked {
        text.lines()
            .map(str::trim)
            .skip_while(|line| *line != grep_engine::ENGINE_REFUSAL_MARKER)
            .nth(1)
    } else {
        let lines: Vec<&str> = text.lines().map(str::trim).collect();
        lines
            .iter()
            .find(|line| line.contains(grep_engine::STALE_BINARY_LOCK_MSG))
            .or_else(|| lines.iter().find(|line| !line.is_empty()))
            .copied()
    };
    detail.map_or_else(
        || "engine could not serve the search".to_string(),
        |line| crate::util::truncate(line, ENGINE_FAILURE_DETAIL_CHARS),
    )
}

/// Ends a run's whole process tree if the run is dropped before a stop or the successful-completion
/// path took responsibility. It must be disarmed wherever the child is reaped or the tree is handed
/// on.
struct KillOnDrop {
    tree: Tree,
    armed: bool,
}

impl KillOnDrop {
    fn new(tree: Tree) -> Self {
        Self { tree, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for KillOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.tree.terminate();
        }
    }
}

/// Wire the child's two pipes to the run's two capture readers: one budget per stream, each read up
/// to [`SHELL_PIPE_READ_CAP`]. `spill` keeps the complete output when the caller needs it.
fn capture_streams(
    child: &mut tokio::process::Child,
    spill: Option<CompleteOutput>,
    cancel: &tokio_util::sync::CancellationToken,
) -> Readers {
    // The caller set `Stdio::piped()`, so the handles are always present.
    let stdout_pipe = child.stdout.take().expect("stdout piped");
    let stderr_pipe = child.stderr.take().expect("stderr piped");
    let mut readers = Readers::default();
    readers.push(
        Captured::Stdout,
        TeeReader {
            pipe: stdout_pipe,
            output: spill.clone(),
        },
        CaptureBudget::new(SHELL_PIPE_READ_CAP),
        cancel.clone(),
    );
    readers.push(
        Captured::Stderr,
        TeeReader {
            pipe: stderr_pipe,
            output: spill,
        },
        CaptureBudget::new(SHELL_PIPE_READ_CAP),
        cancel.clone(),
    );
    readers
}

/// Spawn `cmd`, read stdout/stderr concurrently, and enforce `timeout` when the run has one. After
/// the main process exits, remaining output must drain within [`DrainWindows::drain`]; a leftover
/// holding the pipes open would block EOF forever, so it is abandoned work and `leftovers` decides
/// the rest.
async fn run_command_with_timeout(
    cmd: &mut tokio::process::Command,
    timeout: Option<Duration>,
    drain_windows: DrainWindows,
    memory_limit: Option<u64>,
    owner: RunOwner,
    leftovers: LeftoverPolicy,
    spill: Option<CompleteOutput>,
) -> ShellRunResult {
    let start = std::time::Instant::now();

    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());

    // Created before the spawn so the child goes under it at once; the window between is the
    // accepted limitation `tree` documents.
    let mut tree = Tree::new(owner);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return ShellRunResult::SpawnFailed(e),
    };

    let pid = child.id();
    tree.attach(&child);
    // Kill-on-drop: an aborted task (force-cancel, panic, runtime teardown) must not orphan the
    // tree. Disarmed wherever the child is reaped or the tree is handed on.
    let mut kill_guard = KillOnDrop::new(tree.clone());
    let cancel = tokio_util::sync::CancellationToken::new();
    let mut readers = capture_streams(&mut child, spill, &cancel);

    match await_run_end(&mut child, timeout, memory_limit, pid).await {
        WaitOutcome::Exited(Ok(status)) => {
            // Child reaped — the guard must not fire: a post-reap kill would risk PID reuse, and a
            // Windows job retained for the process lifetime must not be ended here.
            kill_guard.disarm();
            // Child exited naturally — drain the rest with a bound: a leftover that inherited the
            // pipes prevents EOF, and without the bound the drain would hang the tool forever.
            if readers.drain(drain_windows.drain).await {
                // The run ended on its own — not a stop, so nothing is killed here and the job is
                // kept.
                tree.retain_after_completion();
                let (stdout, stderr) = readers.collect(drain_windows.cancel).await;
                ShellRunResult::Completed {
                    stdout,
                    stderr,
                    status,
                    elapsed: start.elapsed(),
                }
            } else {
                leftover_result(
                    leftovers,
                    tree,
                    &mut readers,
                    &cancel,
                    drain_windows,
                    RunEnd {
                        status,
                        scope: pid,
                        start,
                    },
                )
                .await
            }
        }
        WaitOutcome::Exited(Err(e)) => ShellRunResult::SpawnFailed(e),
        WaitOutcome::TimedOut => {
            let (stdout, stderr) = stop_and_collect(
                &mut child,
                &tree,
                &mut kill_guard,
                &cancel,
                &mut readers,
                drain_windows.cancel,
            )
            .await;
            ShellRunResult::TimedOut {
                stdout,
                stderr,
                pid,
                elapsed: start.elapsed(),
            }
        }
        WaitOutcome::MemoryExceeded { used, limit } => {
            let (stdout, stderr) = stop_and_collect(
                &mut child,
                &tree,
                &mut kill_guard,
                &cancel,
                &mut readers,
                drain_windows.cancel,
            )
            .await;
            ShellRunResult::MemoryExceeded {
                stdout,
                stderr,
                pid,
                elapsed: start.elapsed(),
                used,
                limit,
            }
        }
    }
}

/// Wait for the run to end on the first of its bounds — the child exiting, `timeout`, or the tree's
/// resident memory past `memory_limit` — and say which fired. Sampling rides the runtime's own
/// timer.
async fn await_run_end(
    child: &mut tokio::process::Child,
    timeout: Option<Duration>,
    memory_limit: Option<u64>,
    pid: Option<u32>,
) -> WaitOutcome {
    let wait = child.wait();
    tokio::pin!(wait);
    let mut watchdog = Watchdog::new(timeout);
    loop {
        tokio::select! {
            biased;
            status = &mut wait => return WaitOutcome::Exited(status),
            () = &mut watchdog.deadline => return WaitOutcome::TimedOut,
            _ = watchdog.sample.tick() => {
                if let Some(limit) = memory_limit
                    && let Some(sample) = watchdog.measure(pid.as_slice(), limit)
                {
                    return WaitOutcome::MemoryExceeded {
                        used: sample.used,
                        limit: sample.limit,
                    };
                }
            }
        }
    }
}

/// End a run's tree the way the timeout does and collect what the readers still hold. The direct
/// child is signalled first, then the containment: on unix `start_kill` must precede the group
/// kill, because `child.kill().await` includes `wait()` and would let the pid be reused.
async fn stop_and_collect(
    child: &mut tokio::process::Child,
    tree: &Tree,
    kill_guard: &mut KillOnDrop,
    cancel: &tokio_util::sync::CancellationToken,
    readers: &mut Readers,
    cancel_grace: Duration,
) -> (Vec<u8>, Vec<u8>) {
    let _ = child.start_kill();
    tree.terminate();
    let _ = child.wait().await;
    // Reaped — disarm the guard (the explicit kill already ran).
    kill_guard.disarm();
    cancel.cancel();

    // A reader that misses the grace (a grandchild keeps the pipe open) still reports its buffer.
    readers.collect(cancel_grace).await
}

/// End the process a finished run left holding its output channel, and say whether that took.
///
/// The pending readers get `grace` to reach EOF, and `true` means they all did. `false` is the
/// residual case, keeping the channel and, on Windows, the job handle alive. Success is the channel
/// closing, never [`Tree::terminate`]'s return value.
async fn stop_leftover(tree: Tree, readers: &mut Readers, grace: Duration) -> bool {
    tree.terminate();
    if readers.drain(grace).await {
        return true;
    }
    tree.retain_after_completion();
    readers.retain_pending();
    false
}

/// What a run had already produced when a leftover was detected: its status, the process-group id a
/// residual report names (`None` for a plan run), and when it started.
struct RunEnd {
    status: std::process::ExitStatus,
    scope: Option<u32>,
    start: std::time::Instant,
}

/// What a finished run reports when a leftover held a capture pipe past the drain bound — the
/// single shaping both runners end on. An agent's command is stopped and its own status is the
/// result; a program run ends its tree and carries the partial output.
async fn leftover_result(
    leftovers: LeftoverPolicy,
    tree: Tree,
    readers: &mut Readers,
    cancel: &tokio_util::sync::CancellationToken,
    windows: DrainWindows,
    end: RunEnd,
) -> ShellRunResult {
    match leftovers {
        LeftoverPolicy::Command => {
            let (stdout, stderr) = readers.take();
            if stop_leftover(tree, readers, windows.cancel).await {
                tracing::debug!(
                    ?end.scope,
                    "stopped a process the command left holding its output channel"
                );
                ShellRunResult::Completed {
                    stdout,
                    stderr,
                    status: end.status,
                    elapsed: end.start.elapsed(),
                }
            } else {
                ShellRunResult::ExitedWithLeftovers {
                    stdout,
                    stderr,
                    status: end.status,
                    scope: end.scope,
                    elapsed: end.start.elapsed(),
                }
            }
        }
        LeftoverPolicy::Program => {
            tree.terminate();
            cancel.cancel();
            let (stdout, stderr) = readers.collect(windows.cancel).await;
            ShellRunResult::EndedWithLeftovers {
                stdout,
                stderr,
                status: end.status,
                elapsed: end.start.elapsed(),
            }
        }
    }
}

/// Outcome of a direct program run, used by trigger-armed automations to decide whether a check
/// reported anything. `output` is stdout+stderr after ANSI stripping, without the pipeline's
/// annotations. `has_output` reads the streams themselves: whitespace alone is still output.
pub(crate) struct ProgramOutcome {
    pub success: bool,
    /// How the run ended, e.g. `exit status 2` or `timed out after 600s`.
    pub detail: String,
    /// Combined stdout+stderr, ANSI-stripped.
    pub output: String,
    pub has_output: bool,
    /// How the product intervened: it never started, its ceiling, or its watchdog.
    pub stop: Option<Stop>,
}

/// How the product intervened before the program's own verdict could be read. A run whose own
/// process exited carries no stop: a leftover that kept our pipe open did not change its verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stop {
    /// The program could not be started at all: the machine's verdict, so the call is worth
    /// retrying.
    Spawn,
    Timeout,
    /// The memory watchdog: the run's tree crossed the machine's share.
    Memory,
}

impl ProgramOutcome {
    pub(crate) fn timed_out(&self) -> bool {
        self.stop == Some(Stop::Timeout)
    }

    pub(crate) fn stopped(&self) -> bool {
        self.stop.is_some()
    }

    /// What ended the run, without the watchdog's `terminated: ` prefix, for a caller that already
    /// says the run was stopped.
    pub(crate) fn stop_reason(&self) -> &str {
        self.detail
            .strip_prefix(mem::TERMINATED)
            .unwrap_or(&self.detail)
    }
}

pub(crate) fn timeout_sentence(label: &str, ceiling: Duration) -> String {
    format!(
        "timeout: {label} did not finish within {}s and was killed",
        ceiling.as_secs()
    )
}

/// A finished run's own verdict: the one reading every consumer takes, so a leftover cannot change
/// it.
#[derive(Clone, Copy)]
enum ExitVerdict {
    Clean,
    Failed(i32),
    Signalled,
}

impl ExitVerdict {
    fn clean(self) -> bool {
        matches!(self, Self::Clean)
    }

    /// `exit status 0`, `exit status 2`, or `terminated by signal`.
    fn detail(self) -> String {
        match self {
            Self::Clean => "exit status 0".to_string(),
            Self::Failed(code) => format!("exit status {code}"),
            Self::Signalled => "terminated by signal".to_string(),
        }
    }

    /// The `[exit status: …]` note a failed run's output carries, `None` for a clean exit.
    fn note(self) -> Option<String> {
        match self {
            Self::Clean => None,
            Self::Failed(code) => Some(format_exit_status_note(Some(code))),
            Self::Signalled => Some(format_exit_status_note(None)),
        }
    }
}

fn exit_verdict(status: std::process::ExitStatus) -> ExitVerdict {
    match status.code() {
        Some(0) => ExitVerdict::Clean,
        Some(code) => ExitVerdict::Failed(code),
        None => ExitVerdict::Signalled,
    }
}

/// Build the outcome for a run that produced (possibly partial) raw streams; a spawn failure yields
/// empty, no-output.
fn program_outcome(success: bool, detail: String, stdout: &[u8], stderr: &[u8]) -> ProgramOutcome {
    ProgramOutcome {
        success,
        detail,
        output: decode_raw_streams(stdout, stderr),
        // The raw streams decide: only a run that emitted nothing at all reported nothing.
        has_output: !stdout.is_empty() || !stderr.is_empty(),
        stop: None,
    }
}

/// Run `program` with `args` in `cwd` under the OWNER's environment and return the raw run result;
/// the bounds live in [`run_bounded`]. A direct run's leftover is ended
/// ([`LeftoverPolicy::Program`]).
async fn run_program(
    cwd: &Path,
    program: &Path,
    args: &[String],
    env: &[(OsString, OsString)],
    owner: RunOwner,
    spill: Option<CompleteOutput>,
) -> ShellRunResult {
    run_bounded(
        build_program_command_with(program, args, cwd, env),
        owner,
        spill,
    )
    .await
}

/// One [`run_command_with_timeout`] call with the bounds every direct run is held to: `timeout` as
/// the whole-run ceiling, the per-pipe output cap and the post-exit drain bound. `owner` decides
/// the containment.
async fn run_bounded_within(
    mut cmd: tokio::process::Command,
    owner: RunOwner,
    timeout: Option<Duration>,
    spill: Option<CompleteOutput>,
) -> ShellRunResult {
    run_command_with_timeout(
        &mut cmd,
        timeout,
        DrainWindows::production(),
        mem::default_limit(),
        owner,
        LeftoverPolicy::Program,
        spill,
    )
    .await
}

async fn run_bounded(
    cmd: tokio::process::Command,
    owner: RunOwner,
    spill: Option<CompleteOutput>,
) -> ShellRunResult {
    run_bounded_within(cmd, owner, Some(DEFAULT_SHELL_TIMEOUT), spill).await
}

/// Run `program` with `args` in `cwd` and report the run as an outcome: a non-zero exit is a failed
/// outcome, never an `Err`, because the caller's rule is about what the run reported. A service
/// launch, so Windows gives it no job ([`RunOwner::Service`]).
pub(crate) async fn run_program_outcome(
    cwd: &Path,
    program: &Path,
    args: &[String],
    env: &[(OsString, OsString)],
) -> ProgramOutcome {
    run_program_outcome_within(cwd, program, args, env, DEFAULT_SHELL_TIMEOUT).await
}

/// [`run_program_outcome`] under an explicit wall-clock ceiling. A run stopped by it is marked
/// [`ProgramOutcome::timed_out`] — a stop, not a verdict, so the automation layer retries.
pub(crate) async fn run_program_outcome_within(
    cwd: &Path,
    program: &Path,
    args: &[String],
    env: &[(OsString, OsString)],
    timeout: Duration,
) -> ProgramOutcome {
    let result = run_bounded_within(
        build_program_command_with(program, args, cwd, env),
        RunOwner::Service,
        Some(timeout),
        None,
    )
    .await;
    program_outcome_from(result, Some(timeout))
}

/// [`run_program_outcome_within`] for the product's own program: `extra` over the reduced
/// [`internal_env_pairs`] environment ([`internal_program_command`]), so no owner variable reaches
/// it.
///
/// Contained as an agent's command ([`RunOwner::Agent`]): a product program starts descendants of
/// its own and none may outlive the product.
pub(crate) async fn run_internal_program_outcome(
    cwd: &Path,
    program: &Path,
    args: &[String],
    extra: &[(OsString, OsString)],
    timeout: Option<Duration>,
) -> ProgramOutcome {
    let result = run_bounded_within(
        internal_program_command(cwd, program, args, extra),
        RunOwner::Agent,
        timeout,
        None,
    )
    .await;
    program_outcome_from(result, timeout)
}

/// The outcome a direct run reports; `ceiling` is the wall clock a stop names. A run whose own
/// process exited is judged by the status it gave: the leftover variants are the same answer, since
/// only our capture of what it printed afterwards was lost, never its verdict.
fn program_outcome_from(result: ShellRunResult, ceiling: Option<Duration>) -> ProgramOutcome {
    match result {
        ShellRunResult::Completed {
            stdout,
            stderr,
            status,
            ..
        }
        | ShellRunResult::ExitedWithLeftovers {
            stdout,
            stderr,
            status,
            ..
        }
        | ShellRunResult::EndedWithLeftovers {
            stdout,
            stderr,
            status,
            ..
        } => {
            let verdict = exit_verdict(status);
            program_outcome(verdict.clean(), verdict.detail(), &stdout, &stderr)
        }
        // A stop means the run had a deadline: `unwrap_or` stands in for a ceiling that cannot
        // exist.
        ShellRunResult::TimedOut {
            stdout,
            stderr,
            elapsed,
            ..
        } => ProgramOutcome {
            stop: Some(Stop::Timeout),
            ..program_outcome(
                false,
                format!("timed out after {}s", ceiling.unwrap_or(elapsed).as_secs()),
                &stdout,
                &stderr,
            )
        },
        ShellRunResult::MemoryExceeded {
            stdout,
            stderr,
            used,
            limit,
            ..
        } => ProgramOutcome {
            stop: Some(Stop::Memory),
            ..program_outcome(false, mem::exceeded_failure(used, limit), &stdout, &stderr)
        },
        // The machine would not start it: a stop, not a failure of what the program does.
        ShellRunResult::SpawnFailed(e) => ProgramOutcome {
            stop: Some(Stop::Spawn),
            ..program_outcome(false, format!("failed to start: {e}"), &[], &[])
        },
    }
}

/// Run `program` with `args` in `cwd` under a direct run's bounds, contained as an agent's command,
/// with the OWNER's environment. `label` names what the caller asked to run, so the model reads
/// back what it called. Returns the combined output with the `[exit status: …]` note as its own
/// paragraph for anything but a clean exit; `spill_in` is where the complete-output file goes, the
/// captured streams staying the answer if none can be written. `Err` is a run that could not
/// complete.
pub(crate) async fn run_program_with_timeout(
    cwd: &Path,
    program: &Path,
    args: &[String],
    env: &[(OsString, OsString)],
    label: &str,
    spill_in: &Path,
) -> anyhow::Result<String> {
    let spill = CompleteOutput::new(spill_in);
    annotate_run(
        run_program(
            cwd,
            program,
            args,
            env,
            RunOwner::Agent,
            Some(spill.clone()),
        )
        .await,
        label,
        Some(&spill),
    )
}

/// A finished run turned into the caller's answer. `spill` keeps a run that outgrows the inline
/// budget in its file. A run whose own process exited is answered with its output and the note its
/// status earns, even with a leftover holding our pipe.
fn annotate_run(
    run: ShellRunResult,
    label: &str,
    spill: Option<&CompleteOutput>,
) -> anyhow::Result<String> {
    match run {
        ShellRunResult::Completed {
            stdout,
            stderr,
            status,
            ..
        }
        | ShellRunResult::ExitedWithLeftovers {
            stdout,
            stderr,
            status,
            ..
        }
        | ShellRunResult::EndedWithLeftovers {
            stdout,
            stderr,
            status,
            ..
        } => {
            let verdict = exit_verdict(status);
            let output = decode_raw_streams(&stdout, &stderr);
            let output = match spill {
                Some(spill) => spill.finish(output),
                None => output,
            };
            Ok(match verdict.note() {
                Some(note) => with_note(&output, &note),
                None => output,
            })
        }
        // The tool's own timeout error class, but a one-liner: a direct run has no per-call knob to
        // raise, so nothing here may advertise the `timeout_secs` escape hatch.
        ShellRunResult::TimedOut {
            stdout,
            stderr,
            elapsed,
            ..
        } => Err(anyhow::anyhow!(
            "{}\n{}",
            timeout_sentence(label, DEFAULT_SHELL_TIMEOUT),
            program_error_tail(elapsed, &stdout, &stderr),
        )),
        ShellRunResult::MemoryExceeded {
            stdout,
            stderr,
            elapsed,
            used,
            limit,
            ..
        } => Err(anyhow::anyhow!(
            "{label} {}\n{}",
            mem::exceeded_failure(used, limit),
            program_error_tail(elapsed, &stdout, &stderr),
        )),
        ShellRunResult::SpawnFailed(e) => Err(anyhow::anyhow!(
            "io: cannot run {label}: {e} — hint: the program must exist and be executable"
        )),
    }
}

/// Elapsed time plus the tails of both streams, for a program run that did not complete.
fn program_error_tail(elapsed: Duration, stdout: &[u8], stderr: &[u8]) -> String {
    let mut msg = format!("elapsed: {:.1}s", elapsed.as_secs_f64());
    msg.push_str(&captured_tails(stdout, stderr));
    msg
}

/// The tails of both streams, each under its own label.
fn captured_tails(stdout: &[u8], stderr: &[u8]) -> String {
    let mut section = String::new();
    append_output_tail(&mut section, "stdout", stdout);
    append_output_tail(&mut section, "stderr", stderr);
    section
}

/// Both streams as captured: stdout, then stderr on the next line when both are non-blank.
fn raw_streams(stdout: &str, stderr: &str) -> String {
    if stderr.trim().is_empty() {
        stdout.to_string()
    } else if stdout.trim().is_empty() {
        stderr.to_string()
    } else {
        format!("{stdout}\n{stderr}")
    }
}

/// Decode both raw streams into [`raw_streams`]' reading: a custom tool and an automation's trigger
/// show a check exactly as the check produced it.
fn decode_raw_streams(stdout: &[u8], stderr: &[u8]) -> String {
    raw_streams(
        &decode_and_strip_ansi(stdout),
        &decode_and_strip_ansi(stderr),
    )
}

fn tail_chars(s: &str, max_chars: usize) -> String {
    let char_count = s.chars().count();
    if char_count <= max_chars {
        return s.to_string();
    }
    s.chars().skip(char_count - max_chars).collect()
}

/// Append the last [`TIMEOUT_OUTPUT_TAIL_CHARS`] characters of one stream to `msg`, under `label`.
fn append_output_tail(msg: &mut String, label: &str, data: &[u8]) {
    if !data.is_empty() {
        let decoded = decode_and_strip_ansi(data);
        let tail = tail_chars(&decoded, TIMEOUT_OUTPUT_TAIL_CHARS);
        let _ = write!(
            msg,
            "\n{label} (last {} chars): {tail}",
            tail.chars().count()
        );
    }
}

/// The timeout failure's structured block: command, elapsed, limit, and the caller-built captured
/// output section.
fn format_timeout_error(
    command: &str,
    elapsed: Duration,
    timeout_limit: Duration,
    pid: Option<u32>,
    output: &str,
) -> String {
    let mut msg = format!(
        "Shell command timed out.\n\
         command: {command}\n\
         elapsed: {:.1}s\n\
         timeout_limit: {:.0}s",
        elapsed.as_secs_f64(),
        timeout_limit.as_secs_f64(),
    );
    if let Some(p) = pid {
        let _ = write!(msg, "\npid: {p}");
    }
    msg.push_str("\nreason: command was killed after exceeding the timeout");
    msg.push_str(
        "\nhint: for known-long commands, pass a larger per-call timeout via the `timeout_secs` tool argument (max 3600s).",
    );

    msg.push_str(output);
    msg
}

/// The memory failure's structured block, in [`format_timeout_error`]'s shape and never saying
/// "timed out", so a memory stop cannot be mistaken for a timeout.
fn format_memory_error(
    command: &str,
    elapsed: Duration,
    used: u64,
    limit: u64,
    pid: Option<u32>,
    output: &str,
) -> String {
    let mut msg = format!(
        "Shell command {}.\n\
         command: {command}\n\
         elapsed: {:.1}s\n\
         memory_limit: {}",
        mem::exceeded_failure(used, limit),
        elapsed.as_secs_f64(),
        mem::gib(limit),
    );
    if let Some(p) = pid {
        let _ = write!(msg, "\npid: {p}");
    }
    msg.push_str("\nreason: command was killed after exceeding the memory limit");
    msg.push_str(
        "\nhint: the command's whole process tree grew past the ceiling — bound the \
         input it reads or split it into smaller commands.",
    );

    msg.push_str(output);
    msg
}

/// The block appended to a completed command's output in the residual case: the command exited, its
/// tree was ended ([`stop_leftover`]), and something still holds an output channel. It is a NOTE,
/// never an error: the exit status and the output above it are the result. Its lead is the second
/// section of `tool/shell_leftover.md`, and the mode's sentence is the SAME fragment
/// [`render_leftover_notes`] renders into the description: Full emits recipe then sentence,
/// ReadOnly the sentence alone.
fn format_leftover_note(mode: ShellMode, platform: ShellPlatform, scope: Option<u32>) -> String {
    let mut msg = crate::prompt::load_prompt_sections("tool/shell_leftover.md")
        .into_iter()
        .nth(1)
        .expect("tool/shell_leftover.md carries the note's lead as its second section");
    // Only Full can stop what it names; ReadOnly's guard rejects those commands.
    if matches!(mode, ShellMode::Full) {
        let _ = write!(msg, "\n{}", leftover_stop_recipe(platform, scope));
    }
    let _ = write!(msg, "\n{}", leftover_mode_sentence(mode));
    msg
}

/// The mode's leftover fragment, shared by [`render_leftover_notes`] and [`format_leftover_note`].
fn leftover_mode_sentence(mode: ShellMode) -> String {
    crate::prompt::load_prompt(match mode {
        ShellMode::Full => "tool/shell_leftover_full.md",
        ShellMode::ReadOnly => "tool/shell_leftover_read_only.md",
    })
    .trim()
    .to_owned()
}

/// A leftover's containment and the way to stop it, in the exact words Full mode's note embeds and
/// the durable record's `detail` carries. `scope` is the live process group id (unix) or the
/// already-reaped root pid (Windows), so the recipe lists the tree by parent.
fn leftover_stop_recipe(platform: ShellPlatform, scope: Option<u32>) -> String {
    match (scope, platform) {
        (Some(pid), ShellPlatform::Unix) => {
            format!("leftover process group: {pid}\nstop it with: kill -TERM -{pid}")
        }
        (Some(pid), ShellPlatform::Windows) => format!(
            "leftover process tree: started by pid {pid}, which has already exited\n\
             list what it left: tasklist /FI \"PPID eq {pid}\"\n\
             stop each one: taskkill /PID <listed pid> /T /F\n\
             a mahbot service among them refuses the kill: the command ends its children and \
             leaves it running — end it through its own quit, or stop the run that started it"
        ),
        (None, _) => "the leftover could not be identified, so it cannot be named for a stop — \
                      remember it is still running."
            .to_string(),
    }
}

pub struct ShellTool {
    pub mode: ShellMode,
    /// Return the command's own output instead of the formatted reading — see [`Self::unfiltered`].
    unfiltered: bool,
    /// A test's short stand-in for the two leftover windows ([`DrainWindows::production`]
    /// otherwise).
    windows: Option<DrainWindows>,
}

impl ShellTool {
    #[must_use]
    pub const fn new(mode: ShellMode) -> Self {
        Self {
            mode,
            unfiltered: false,
            windows: None,
        }
    }

    /// This instance with both leftover windows shortened, for a test that stages a leftover
    /// without waiting out the production bounds.
    #[cfg(all(test, unix))]
    #[must_use]
    fn with_windows(mut self, windows: DrainWindows) -> Self {
        self.windows = Some(windows);
        self
    }

    /// The two windows a run of this instance spends on a leftover.
    fn leftover_windows(&self) -> DrainWindows {
        self.windows.unwrap_or_else(DrainWindows::production)
    }

    /// Return the command's own output instead of the profile's formatted reading: both streams as
    /// captured (still bounded by the pipe caps), with no filter, line cap or spill, for a caller
    /// that decides what part to keep. The one addition is the residual-leftover note, since
    /// nothing else would report a process that outlived the stop. Not for an agent-facing toolset:
    /// it reaches the capture caps (~288 KB).
    #[must_use]
    pub(crate) const fn unfiltered(mut self) -> Self {
        self.unfiltered = true;
        self
    }

    /// The captured output a stopped run's message carries: the positional tails by default, or for
    /// an [`Self::unfiltered`] run the excerpt that names the failure.
    fn stopped_output(&self, stdout: &[u8], stderr: &[u8]) -> String {
        if !self.unfiltered {
            return captured_tails(stdout, stderr);
        }
        let output = raw_streams(
            &decode_and_strip_ansi(stdout),
            &decode_and_strip_ansi(stderr),
        );
        if output.trim().is_empty() {
            return String::new();
        }
        format!("\noutput:\n{}", failure_excerpt(&output))
    }

    /// Launch a command in the background (Full mode only): it keeps running after this call
    /// returns, its raw output going to a file in the temp area's `.agent` directory. `executed` is
    /// the platform's reading of `written`; the newtypes keep a call from swapping them.
    async fn launch_background(
        &self,
        ws: &Workspace,
        executed: windows_line::Executed<'_>,
        written: windows_line::Written<'_>,
    ) -> anyhow::Result<(String, Option<i32>)> {
        let sessions = Self::background_sessions_handle()?;
        let path = sessions
            .launch(executed, written, ws.as_path(), self.mode)
            .await
            .map_err(anyhow::Error::msg)?;
        Ok((
            format!(
                "Background session started.\n\
                 output file: {}\n\
                 command: {}\n\
                 The command is running detached from this tool call — its raw output \
                 is written to the output file. Read the file with the read tool to follow \
                 progress. When the command exits, the line `[exit status: N]` is appended \
                 to the end of the file (including for exit 0) — its presence means the \
                 command finished. Stop the session with the shell tool's `stop` argument \
                 set to this output-file path.",
                path.display(),
                written.0
            ),
            Some(0),
        ))
    }

    /// Stop a background session by its output-file path (Full mode only): two-stage SIGTERM →
    /// grace → SIGKILL on unix, the whole tree ended at once on Windows ([`self::bg`]); stopping a
    /// finished session is a no-op.
    async fn stop_background(&self, stop_path: &str) -> anyhow::Result<(String, Option<i32>)> {
        let sessions = Self::background_sessions_handle()?;
        let path = PathBuf::from(stop_path);
        match sessions.stop(&path).await {
            Ok(self::bg::StopResult::Stopped) => Ok((
                format!(
                    "Background session stopped.\noutput file: {}",
                    path.display()
                ),
                Some(0),
            )),
            Ok(self::bg::StopResult::AlreadyFinished) => Ok((
                format!(
                    "Background session already finished — no action taken.\noutput file: {}",
                    path.display()
                ),
                Some(0),
            )),
            Err(e) => anyhow::bail!("{e}"),
        }
    }

    /// The agent-scoped background-session registry, from the tool-batch context. `None` outside an
    /// agent run, where background mode is unavailable.
    fn background_sessions_handle()
    -> anyhow::Result<std::sync::Arc<crate::tools::shell::BackgroundSessions>> {
        crate::agent::CURRENT_TOOL_BACKGROUND_SESSIONS
            .try_with(std::clone::Clone::clone)
            .unwrap_or(None)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Background shell mode is not available in this context \
                     (no agent session registry)."
                )
            })
    }

    /// Execute a command and return `(formatted_output, exit_code)`: `Some(0)` for success,
    /// `Some(n)` for a non-zero exit, `None` when a signal terminated it. The output carries the
    /// `[exit status: N]` annotation except for an [`Self::unfiltered`] run.
    #[expect(clippy::too_many_lines)] // orchestration: validation, engine hook, containment
    pub(crate) async fn execute_with_status(
        &self,
        ws: &Workspace,
        args: serde_json::Value,
    ) -> anyhow::Result<(String, Option<i32>)> {
        // `stop`/`background` are checked before `command` is required, so a stop-only invocation
        // works. ReadOnly mode never reads these arguments.
        if self.mode == ShellMode::Full {
            let stop_path = super::get_opt_str(&args, "stop").filter(|s| !s.is_empty());
            let background = super::get_opt_bool(&args, "background")?.unwrap_or(false);
            if let Some(stop_path) = stop_path {
                if background {
                    anyhow::bail!(
                        "The `stop` and `background` arguments cannot be combined — \
                         pass only `stop` with the output-file path of a background session."
                    );
                }
                return self.stop_background(stop_path).await;
            }
            if background {
                let command_str = super::get_str(&args, "command")?;
                // The foreground's own reading, so a background command loses no line either.
                let exec_str = windows_line::executable(command_str, SHELL_PLATFORM, self.mode)
                    .map_err(anyhow::Error::msg)?;
                // The one whole-line rule both modes share, keyed on the agent's own text.
                readonly::check_line_divergences(command_str, SHELL_PLATFORM)
                    .map_err(anyhow::Error::msg)?;
                return self
                    .launch_background(
                        ws,
                        windows_line::Executed(&exec_str),
                        windows_line::Written(command_str),
                    )
                    .await;
            }
        }

        let command_str = super::get_str(&args, "command")?;

        // Read-only mode validates the command before execution; the grep engine runs in both
        // modes. `base` is the platform's reading — what will execute, and what the serve decision
        // is taken on — while `command_str` stays the agent's original: what the guard checks and
        // messages quote.
        let base = windows_line::executable(command_str, SHELL_PLATFORM, self.mode)
            .map_err(anyhow::Error::msg)?;
        let mut exec_str = base.as_ref().to_owned();

        // Captured before the mode branch; reused by both branches and by the telemetry write.
        let mut grep_serve = grep_engine::try_serve_command(&exec_str, ws.as_path());
        // The rewrite may name scratch spec files; this guard removes them on every exit path.
        let _spec_files = SpecFiles(std::mem::take(&mut grep_serve.spec_files));

        if self.mode == ShellMode::ReadOnly {
            let ctx = self::readonly::CheckContext::for_workspace(ws.as_path());
            if let Err(rejection) = check_command(command_str, &ctx) {
                anyhow::bail!("{rejection}");
            }
            if let Some(rewritten) = grep_serve.rewritten.as_deref() {
                // The engine verb is a read-only form of the product binary, so the rewrite passes
                // validation; one that does not keeps `exec_str` as it was seeded.
                if check_command(rewritten, &ctx).is_ok() {
                    exec_str = rewritten.to_string();
                }
            }
        } else {
            // Full mode: no read-only validation, but the whole-line divergences (`;`, `#`, a
            // heredoc) are the one guard rule both modes decide — keyed on the agent's own text.
            readonly::check_line_divergences(command_str, SHELL_PLATFORM)
                .map_err(anyhow::Error::msg)?;
            // The engine is read-only and preserves mutating segments verbatim; background greps
            // are never handed to it.
            if let Some(rewritten) = grep_serve.rewritten.as_deref() {
                exec_str = rewritten.to_string();
            }
        }

        // The documented exception to "a completed command is never a tool error": an unserved grep
        // member would otherwise reach the agent as noise under a status it cannot tell from "no
        // match".
        if let Some(cause) =
            unserved_refusal(SHELL_PLATFORM, &grep_serve, exec_str != base.as_ref())
        {
            self.write_grep_telemetry(ws, command_str, &grep_serve, false, &cause, None);
            // The remedy follows the text that would run, not the cause: a text still carrying a
            // line break is the one shape only a file can run ([`windows_line::remedy`]).
            let remedy = exec_str
                .contains('\n')
                .then(|| windows_line::remedy(self.mode));
            anyhow::bail!(
                "{}",
                grep_engine::unserved_failure(&cause, remedy.as_deref())
            );
        }

        // `timeout_secs` overrides the default, capped against absurd runs.
        let timeout_secs = super::get_opt_u64(&args, "timeout_secs")?
            .map_or(DEFAULT_SHELL_TIMEOUT.as_secs(), |s| {
                s.min(MAX_SHELL_TIMEOUT_SECS)
            });
        let timeout = Duration::from_secs(timeout_secs);
        let drain_windows = self.leftover_windows();

        // A produced rewrite runs through the plan its analysis was rendered with, because a call
        // of this service's own image is the runner's to make ([`plan`]).
        let mut plan_run = grep_serve.plan.take();
        if plan_run.is_none() {
            // A line the serve decision did not plan can still be an own-image call (`mahbot -V`):
            // run by the runner when it can be a single step, refused otherwise.
            match plan::plan_for_command(
                windows_line::Executed(&exec_str),
                windows_line::Written(command_str),
                ws.as_path(),
            ) {
                plan::OwnImage::None => {}
                plan::OwnImage::Direct(direct) => plan_run = Some(direct),
                plan::OwnImage::Refused(cause) => {
                    anyhow::bail!("{}", plan::refusal_message(&cause));
                }
            }
        }

        // Measured at each hand-off, as [`windows_line::check_command_line`] states.
        match &plan_run {
            Some(plan_run) => plan_run
                .steps
                .iter()
                .try_for_each(|step| match &step.run {
                    plan::Run::Shell { text } => {
                        windows_line::check_command_line(text, SHELL_PLATFORM, self.mode)
                    }
                    plan::Run::Own { .. } => Ok(()),
                })
                .map_err(anyhow::Error::msg)?,
            None => windows_line::check_command_line(&exec_str, SHELL_PLATFORM, self.mode)
                .map_err(anyhow::Error::msg)?,
        }

        // Execute with a timeout to prevent hanging commands. The ORIGINAL `command_str` is what
        // `process_shell_output` sees, so the grep profile keeps matching and `cd … &&` still
        // navigates.
        let mut result = if let Some(plan_run) = &plan_run {
            plan::run(
                plan_run,
                timeout,
                drain_windows,
                mem::default_limit(),
                RunOwner::Agent,
            )
            .await
        } else {
            let mut cmd = build_shell_command(&exec_str, ws.as_path());
            run_command_with_timeout(
                &mut cmd,
                Some(timeout),
                drain_windows,
                mem::default_limit(),
                RunOwner::Agent,
                LeftoverPolicy::Command,
                None,
            )
            .await
        };

        // Stream-size marker: the engine reports stdin-fed bytes consumed via a stderr marker,
        // stripped here. The pre-flight `exec` check misses env-prefixed and escaped-verb
        // redirects.
        match &mut result {
            ShellRunResult::Completed { stderr, .. }
            | ShellRunResult::ExitedWithLeftovers { stderr, .. }
            | ShellRunResult::EndedWithLeftovers { stderr, .. }
            | ShellRunResult::TimedOut { stderr, .. }
            | ShellRunResult::MemoryExceeded { stderr, .. } => {
                if exec_str != base.as_ref() {
                    grep_engine::strip_stream_size_marker(stderr);
                }
            }
            ShellRunResult::SpawnFailed(_) => {}
        }

        // Grep-engine failure containment: the sentinel exit code means the engine could neither
        // serve nor exec the real grep, and a stale self-update binary dies at instance-lock with
        // exit 1, also a legitimate no-match code. On unix the original command is re-run; on
        // Windows it is refused.
        let engine_failure = match &result {
            ShellRunResult::Completed { status, stderr, .. }
            | ShellRunResult::ExitedWithLeftovers { status, stderr, .. }
                if exec_str != base.as_ref() =>
            {
                engine_failure(status.code(), stderr, SHELL_PLATFORM)
            }
            _ => None,
        };
        let mut sentinel_rerun = false;
        let result = match engine_failure {
            Some(EngineFailure::Refused(cause)) => {
                self.write_grep_telemetry(
                    ws,
                    command_str,
                    &grep_serve,
                    false,
                    &cause,
                    Some(&result),
                );
                // No remedy: a served text carries no break, so the serve decision above offers
                // none.
                anyhow::bail!("{}", grep_engine::unserved_failure(&cause, None));
            }
            Some(EngineFailure::ReRun) => {
                sentinel_rerun = true;
                // This platform's interpreter reads the whole text itself, so the re-executed line
                // has no single-line limit to check.
                let mut original = build_shell_command(base.as_ref(), ws.as_path());
                run_command_with_timeout(
                    &mut original,
                    Some(timeout),
                    drain_windows,
                    mem::default_limit(),
                    RunOwner::Agent,
                    LeftoverPolicy::Command,
                    None,
                )
                .await
            }
            None => result,
        };

        // The served invocation's exit code at DEBUG: the `grep_telemetry` table is the source of
        // truth, so this line is observability only.
        if exec_str != base.as_ref() {
            let exit_code = match &result {
                ShellRunResult::Completed { status, .. }
                | ShellRunResult::ExitedWithLeftovers { status, .. } => status.code(),
                _ => None,
            };
            tracing::debug!(
                command = command_str,
                ?exit_code,
                "grep engine: served exit"
            );
        }

        // Grep-engine telemetry: one best-effort row per greppable call, keeping the `logs` stream
        // clean. `applied` is the ground truth of whether the shell was rewritten — the analysis
        // can report served when no engine ran.
        let applied = exec_str != base.as_ref();
        let served = applied && !sentinel_rerun;
        let reason = if sentinel_rerun {
            "engine sentinel re-run (real grep)"
        } else if !applied && grep_serve.rewritten.is_some() {
            // The rewrite was produced but ReadOnly validation rejected it, so the whole command
            // ran real grep. (On Windows this never reaches the row — it is refused above.)
            GUARD_REJECTED_REASON
        } else if applied {
            grep_serve
                .outcomes
                .iter()
                .find(|o| !o.served)
                .map(|o| o.reason.as_str())
                .unwrap_or_default()
        } else {
            // No rewrite at all (engine unavailable, spec too large, only skipped members): the
            // outcomes carry the concrete reason.
            grep_serve
                .outcomes
                .iter()
                .find(|o| !o.reason.is_empty())
                .map_or("no rewrite produced", |o| o.reason.as_str())
        };
        self.write_grep_telemetry(ws, command_str, &grep_serve, served, reason, Some(&result));

        // A completed run and one whose leftover survived its stop are the same result; only the
        // latter reports the leftover, so its scope is read before the match consumes it.
        let leftover_scope = match &result {
            ShellRunResult::ExitedWithLeftovers { scope, .. } => Some(*scope),
            _ => None,
        };

        match result {
            ShellRunResult::Completed {
                stdout,
                stderr,
                status,
                elapsed,
            }
            | ShellRunResult::ExitedWithLeftovers {
                stdout,
                stderr,
                status,
                elapsed,
                ..
            }
            | ShellRunResult::EndedWithLeftovers {
                stdout,
                stderr,
                status,
                elapsed,
            } => {
                let stdout = decode_and_strip_ansi(&stdout);
                let stderr = decode_and_strip_ansi(&stderr);

                let exit_code = status.code(); // Option<i32> — None means signal
                let exit_note = format_exit_status_note(exit_code);

                // All completed commands return output with exit info, whatever the code. Only
                // execution failures (timeout, launch failure) are tool errors, plus the Windows
                // unserved search.
                let processed = if self.unfiltered {
                    // The caller reads the command's own output: both streams as captured, nothing
                    // filtered.
                    raw_streams(&stdout, &stderr)
                } else {
                    process_shell_output(
                        command_str,
                        &stdout,
                        &stderr,
                        exit_code.unwrap_or(-1),
                        elapsed,
                    )
                };
                // An unfiltered caller reads the status from the tuple, so the annotation would
                // only repeat it inside the text it keeps.
                let combined = if exit_code == Some(0) || self.unfiltered {
                    processed
                } else {
                    with_note(&processed, &exit_note)
                };

                // The residual case adds a leftover note and one durable record (Logs → Issues),
                // both only for something that survived [`stop_leftover`]. The note is applied once
                // below, so the call has a single return.
                let leftover_note = match leftover_scope {
                    Some(scope) => {
                        // The durable record of what outlived the call — the stop recipe (shown to
                        // the agent only in Full mode), the containment it names, the elapsed time
                        // and the calling agent's attribution.
                        let scope_text = scope.map_or_else(String::new, |pid| pid.to_string());
                        crate::logs::record_stray_event(&crate::logs::StrayEvent {
                            source: crate::logs::STRAY_SOURCE_SHELL,
                            message: "the command exited while a process it left running still held \
                                      its output channel, so no more of that output could be \
                                      collected",
                            recipe: &leftover_stop_recipe(SHELL_PLATFORM, scope),
                            scope: &scope_text,
                            session: "",
                            workspace: &ws.name,
                            duration_ms: Some(crate::util::millis_i64(elapsed)),
                        });
                        Some(format_leftover_note(self.mode, SHELL_PLATFORM, scope))
                    }
                    None => None,
                };
                let combined = if let Some(note) = leftover_note {
                    with_note(&combined, &note)
                } else {
                    combined
                };
                Ok((combined, exit_code))
            }
            ShellRunResult::TimedOut {
                stdout,
                stderr,
                pid,
                elapsed,
            } => {
                tracing::debug!(
                    command = command_str,
                    elapsed_secs = elapsed.as_secs_f64(),
                    ?pid,
                    stdout_bytes = stdout.len(),
                    stderr_bytes = stderr.len(),
                    "Shell command timed out"
                );
                let msg = format_timeout_error(
                    command_str,
                    elapsed,
                    timeout,
                    pid,
                    &self.stopped_output(&stdout, &stderr),
                );
                anyhow::bail!("{msg}");
            }
            ShellRunResult::MemoryExceeded {
                stdout,
                stderr,
                pid,
                elapsed,
                used,
                limit,
            } => {
                tracing::info!(
                    command = command_str,
                    elapsed_secs = elapsed.as_secs_f64(),
                    ?pid,
                    used = used,
                    limit = limit,
                    stdout_bytes = stdout.len(),
                    stderr_bytes = stderr.len(),
                    "Shell command terminated: exceeded memory limit"
                );
                let msg = format_memory_error(
                    command_str,
                    elapsed,
                    used,
                    limit,
                    pid,
                    &self.stopped_output(&stdout, &stderr),
                );
                anyhow::bail!("{msg}");
            }
            ShellRunResult::SpawnFailed(e) => anyhow::bail!(
                "Failed to start shell command.\n\
                 command: {command_str}\n\
                 reason: {e}"
            ),
        }
    }

    /// Queue one grep-engine telemetry row, on every platform and every outcome. `served` is the
    /// ground truth of the execution, `reason` its cause, `result` the run (`None` for a call that
    /// bailed).
    fn write_grep_telemetry(
        &self,
        ws: &Workspace,
        command: &str,
        grep_serve: &grep_engine::GrepServe,
        served: bool,
        reason: &str,
        result: Option<&ShellRunResult>,
    ) {
        if grep_serve.outcomes.is_empty() && grep_serve.refusal.is_none() {
            return;
        }
        if !crate::telemetry::recording() {
            return;
        }
        let shape = grep_serve.telemetry_shape(served);
        let mode = match self.mode {
            ShellMode::ReadOnly => "ReadOnly",
            ShellMode::Full => "Full",
        };
        let workspace = ws.as_path().to_string_lossy().into_owned();
        let (duration_ms, exit_code) = match result {
            Some(
                ShellRunResult::Completed {
                    elapsed, status, ..
                }
                | ShellRunResult::ExitedWithLeftovers {
                    elapsed, status, ..
                }
                | ShellRunResult::EndedWithLeftovers {
                    elapsed, status, ..
                },
            ) => (Some(crate::util::millis_i64(*elapsed)), status.code()),
            Some(
                ShellRunResult::TimedOut { elapsed, .. }
                | ShellRunResult::MemoryExceeded { elapsed, .. },
            ) => (Some(crate::util::millis_i64(*elapsed)), None),
            // An attempt behind it but no clock to read: zero duration, the absent exit status
            // marks the row.
            Some(ShellRunResult::SpawnFailed(_)) => (Some(0), None),
            None => (None, None),
        };
        crate::telemetry::enqueue(crate::telemetry::TelemetryRecord::GrepTelemetry(
            crate::logs::GrepTelemetryRow {
                command: command.to_string(),
                served,
                reason: reason.to_string(),
                recursive: shape.recursive,
                piped: shape.piped,
                operand_count: shape.operand_count,
                flags: shape.flags.clone(),
                mode: mode.to_string(),
                workspace,
                grep_count: shape.grep_count,
                served_count: shape.served_count,
                skipped_count: shape.skipped_count,
                duration_ms,
                exit_code,
                recorded_at: crate::db::now(),
            },
        ));
    }
}

/// Extra `PATH` entries prepended to the fallback `PATH` so developer tools resolve even in the
/// product's own internal work, which never reads a parent `PATH`. When `$CARGO_HOME` is set,
/// `~/.cargo/bin` is added too. Managed bun is LAST, so a user-installed bun keeps precedence.
fn extra_shell_path_prefixes() -> Vec<PathBuf> {
    let mut v = Vec::new();

    // `$CARGO_HOME/bin` if set, else `~/.cargo/bin`.
    if let Some(dir) = crate::util::cargo_bin_dir() {
        v.push(dir);
    }

    if let Ok(cargo_home) = std::env::var("CARGO_HOME")
        && !cargo_home.is_empty()
        && let Some(dirs) = UserDirs::new()
    {
        v.push(dirs.home_dir().join(".cargo").join("bin"));
    }

    if let Some(dir) = crate::util::managed_bin::mahbot_install_dir() {
        v.push(dir);
    }

    #[cfg(unix)]
    if let Some(dirs) = UserDirs::new() {
        v.push(dirs.home_dir().join(".npm-global").join("bin"));
    }
    #[cfg(target_os = "macos")]
    {
        v.push(PathBuf::from("/opt/homebrew/bin"));
        v.push(PathBuf::from("/usr/local/bin"));
    }

    // Managed bun (~/.bun/bin) LAST, so a user-installed bun keeps precedence.
    if let Some(dir) = crate::util::managed_bin::bun_bin_dir() {
        v.push(dir);
    }
    v
}

#[cfg(unix)]
const fn default_search_path_without_parent_env() -> &'static str {
    "/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
}

/// The system root (normally `C:\Windows`) from the system's own values — the drive is never
/// assumed. Order: [`GetWindowsDirectoryW`], then `%SystemRoot%`, then `%WINDIR%`; the empty string
/// when all three fail, in which case callers refuse a fabricated root.
///
/// [`GetWindowsDirectoryW`]: windows_sys::Win32::System::SystemInformation::GetWindowsDirectoryW
#[cfg(windows)]
#[must_use]
fn windows_system_root() -> &'static str {
    static ROOT: OnceLock<String> = OnceLock::new();
    ROOT.get_or_init(|| {
        system_root_from_api()
            .or_else(|| env_system_root("SystemRoot"))
            .or_else(|| env_system_root("WINDIR"))
            .unwrap_or_else(|| {
                tracing::error!(
                    "Windows system root unavailable: GetWindowsDirectoryW failed and \
                     %SystemRoot%/%WINDIR% are unset"
                );
                String::new()
            })
    })
}

/// The system root as the OS reports it, through `GetWindowsDirectoryW`'s two-pass protocol: probe
/// the required length, then read into a buffer of that length. Trailing separators are trimmed.
#[cfg(windows)]
#[must_use]
fn system_root_from_api() -> Option<String> {
    use windows_sys::Win32::System::SystemInformation::GetWindowsDirectoryW;

    // SAFETY: a null buffer with a zero size is the documented length probe.
    let needed = unsafe { GetWindowsDirectoryW(std::ptr::null_mut(), 0) };
    if needed == 0 {
        return None;
    }
    let mut buf = vec![0u16; needed as usize];
    // SAFETY: `buf` has room for the `needed` UTF-16 units the probe asked for.
    let written = unsafe { GetWindowsDirectoryW(buf.as_mut_ptr(), needed) };
    if written == 0 {
        return None;
    }
    // `written` excludes the terminator, but a root that grew between the probe and the read
    // returns the larger required size instead — clamp it.
    let root = String::from_utf16_lossy(&buf[..(written as usize).min(buf.len())]);
    let root = root.trim_end_matches(['\\', '/', '\0']);
    if root.is_empty() {
        return None;
    }
    Some(root.to_string())
}

#[cfg(windows)]
#[must_use]
fn env_system_root(name: &str) -> Option<String> {
    let value = std::env::var(name).ok()?;
    let trimmed = value.trim_end_matches(['\\', '/']);
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

#[cfg(windows)]
fn default_search_path_without_parent_env() -> String {
    let root = windows_system_root();
    if root.is_empty() {
        return String::new();
    }
    format!(r"{root}\System32;{root};{root}\System32\Wbem;{root}\System32\WindowsPowerShell\v1.0")
}

fn prepend_path_entries(base: impl AsRef<str>, extras: &[PathBuf]) -> String {
    let base = base.as_ref();
    let sep = if cfg!(windows) { ";" } else { ":" };

    let mut seen = HashSet::<String>::new();
    let mut parts = Vec::new();

    let normalize = |s: &str| -> String {
        if cfg!(windows) {
            s.to_lowercase()
        } else {
            s.to_string()
        }
    };

    for p in extras {
        let s = p.to_string_lossy().to_string();
        if s.is_empty() {
            continue;
        }
        if seen.insert(normalize(&s)) {
            parts.push(s);
        }
    }

    for part in base.split(sep) {
        if part.is_empty() {
            continue;
        }
        if seen.insert(normalize(part)) {
            parts.push(part.to_string());
        }
    }

    parts.join(sep)
}

/// The `PATH` of the reduced fallback environment ([`internal_env_pairs`]): a portable system
/// baseline plus [`extra_shell_path_prefixes`], not the owner's `PATH` — an agent's commands get
/// his own ([`agent_env_pairs`]). This list serves the product's internal work.
fn resolved_shell_path() -> String {
    prepend_path_entries(
        default_search_path_without_parent_env(),
        &extra_shell_path_prefixes(),
    )
}

/// Baseline value of a [`FALLBACK_ENV_VARS`] entry. Temp variables come from
/// [`crate::temp::shell_temp_vars`] instead ([`internal_env_pairs`]).
fn baseline_env_value(name: &str) -> Option<String> {
    match name {
        "PATH" => Some(resolved_shell_path()),
        "HOME" | "USERPROFILE" => {
            UserDirs::new().map(|d| d.home_dir().to_string_lossy().into_owned())
        }
        "USER" | "USERNAME" => std::env::var("USER")
            .or_else(|_| std::env::var("USERNAME"))
            .ok()
            .or_else(|| Some("user".into())),
        "TERM" => Some("dumb".into()),
        "LANG" | "LC_ALL" | "LC_CTYPE" => Some("C.UTF-8".into()),
        "SHELL" => Some("/bin/sh".into()),
        _ => {
            #[cfg(windows)]
            if let Some(val) = windows_baseline_env_value(name) {
                return Some(val);
            }
            None
        }
    }
}

/// Baseline values for Windows-specific variables. Where the parent knows the value its own is
/// preferred; the rest come from the OS-reported system root rather than a hard-coded `C:`.
#[cfg(windows)]
fn windows_baseline_env_value(name: &str) -> Option<String> {
    match name {
        "PATHEXT" => Some(".COM;.EXE;.BAT;.CMD;.VBS;.JS".into()),
        "HOMEDRIVE" | "HOMEPATH" => UserDirs::new().and_then(|d| {
            let s = d.home_dir().to_string_lossy().into_owned();
            // Windows home paths start with a drive letter, so slicing at 0..2 is safe once the
            // second byte is `:`; both bytes are ASCII.
            if s.len() >= 2 && s.as_bytes().get(1) == Some(&b':') {
                match name {
                    "HOMEDRIVE" => Some(s[..2].to_string()),
                    _ => Some(s[2..].to_string()),
                }
            } else {
                None
            }
        }),
        "SYSTEMROOT" | "WINDIR" => {
            let root = windows_system_root();
            (!root.is_empty()).then(|| root.to_string())
        }
        "SYSTEMDRIVE" => inherited_env_value("SystemDrive").or_else(|| {
            let root = windows_system_root();
            (root.as_bytes().get(1) == Some(&b':')).then(|| root[..2].to_string())
        }),
        "COMSPEC" => inherited_env_value("ComSpec").or_else(|| {
            let root = windows_system_root();
            (!root.is_empty()).then(|| format!(r"{root}\System32\cmd.exe"))
        }),
        _ => None,
    }
}

#[cfg(windows)]
#[must_use]
fn inherited_env_value(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|value| !value.is_empty())
}

/// The read-only banner: the shared skeleton with the daemon's temp root and the session platform's
/// check bullets substituted in — one platform's spellings are never pushed at the other's
/// sessions.
fn render_readonly_banner() -> String {
    let platform_checks = crate::prompt::load_prompt(match SHELL_PLATFORM {
        ShellPlatform::Windows => "tool/shell_readonly_banner_windows.md",
        ShellPlatform::Unix => "tool/shell_readonly_banner_unix.md",
    })
    .trim()
    .to_owned();
    crate::prompt::substitute(
        &crate::prompt::load_prompt("tool/shell_readonly_banner.md"),
        &[
            ("{{temp_root}}", &crate::temp::shell_tmpdir()),
            ("{{platform_checks}}", &platform_checks),
            ("{{producing_families}}", &crate::cli::producing_families()),
        ],
    )
}

/// The grep-engine disclosure: the shared skeleton with the session platform's fragment substituted
/// in — what a platform does with the searches it cannot serve differs.
fn render_grep_notes() -> String {
    let platform_notes = crate::prompt::load_prompt(match SHELL_PLATFORM {
        ShellPlatform::Windows => "tool/shell_grep_notes_windows.md",
        ShellPlatform::Unix => "tool/shell_grep_notes_unix.md",
    })
    .trim()
    .to_owned();
    crate::prompt::substitute(
        &crate::prompt::load_prompt("tool/shell_grep_notes.md"),
        &[("{{platform_notes}}", &platform_notes)],
    )
}

/// The command-line reading: this platform's rules for a command text's line breaks, applied before
/// the guard looks at anything. One skeleton for both modes, with the mode's own sentences
/// substituted in. `None` on the platform whose interpreter already separates commands at a break.
fn render_command_line_notes(platform: ShellPlatform, mode: ShellMode) -> Option<String> {
    if platform != ShellPlatform::Windows {
        return None;
    }
    // Each of the mode's fragments is written once in the skeleton, and
    // [`crate::prompt::substitute`] replaces every occurrence.
    let escaped_target = crate::prompt::load_prompt(match mode {
        ShellMode::Full => "tool/shell_command_lines_escaped_full.md",
        ShellMode::ReadOnly => "tool/shell_command_lines_escaped_read_only.md",
    })
    .trim()
    .to_owned();
    let remedy = windows_line::remedy(mode);
    let cap = windows_line::COMMAND_LINE_CAP.to_string();
    let limit = windows_line::TEXT_UNIT_LIMIT.to_string();
    let overhead = (windows_line::COMMAND_LINE_CAP - windows_line::TEXT_UNIT_LIMIT).to_string();
    let mut notes = crate::prompt::substitute(
        &crate::prompt::load_prompt("tool/shell_command_lines.md"),
        &[
            ("{{escaped_target}}", &escaped_target),
            ("{{remedy}}", &remedy),
            ("{{cap}}", &cap),
            ("{{limit}}", &limit),
            ("{{overhead}}", &overhead),
        ],
    );
    if mode == ShellMode::ReadOnly {
        notes = format!(
            "{}\n\n{}",
            notes.trim_end(),
            crate::prompt::load_prompt("tool/shell_command_lines_read_only_aside.md").trim()
        );
    }
    Some(notes)
}

/// The full-mode notes: the shared skeleton with this platform's answers substituted in.
fn render_full_mode_notes() -> String {
    let stop = stop_semantics();
    let trailing = crate::prompt::load_prompt(match SHELL_PLATFORM {
        ShellPlatform::Windows => "tool/shell_full_trailing_windows.md",
        ShellPlatform::Unix => "tool/shell_full_trailing_unix.md",
    })
    .trim()
    .to_owned();
    crate::prompt::substitute(
        &crate::prompt::load_prompt("tool/shell_full.md"),
        &[
            ("{{stop_semantics}}", &stop),
            ("{{trailing_separator}}", &trailing),
        ],
    )
}

/// The leftover-process section, rendered in **both** modes: what the agent is handed when a
/// command exits while a process it started still holds the output channel. It renders ONLY the
/// first section of `tool/shell_leftover.md`.
fn render_leftover_notes(mode: ShellMode) -> String {
    let mode_sentence = leftover_mode_sentence(mode);
    let skeleton = crate::prompt::load_prompt_sections("tool/shell_leftover.md")
        .into_iter()
        .next()
        .expect("tool/shell_leftover.md carries the description skeleton as its first section");
    crate::prompt::substitute(&skeleton, &[("{{mode_sentence}}", &mode_sentence)])
}

/// This platform's own section, rendered in **both** modes. `None` where these notes would not
/// hold.
fn render_platform_notes(platform: ShellPlatform) -> Option<String> {
    match platform {
        ShellPlatform::Windows => Some(
            crate::prompt::load_prompt("tool/shell_platform_windows.md")
                .trim()
                .to_owned(),
        ),
        ShellPlatform::Unix => None,
    }
}

fn stop_semantics() -> String {
    crate::prompt::load_prompt(match SHELL_PLATFORM {
        ShellPlatform::Windows => "tool/shell_full_stop_windows.md",
        ShellPlatform::Unix => "tool/shell_full_stop_unix.md",
    })
    .trim()
    .to_owned()
}

#[async_trait]
impl Tool for ShellTool {
    fn name(&self) -> &'static str {
        "shell"
    }

    fn description(&self) -> String {
        let base = crate::prompt::load_prompt("tool/shell.md");
        let mut sections: Vec<String> = match self.mode {
            ShellMode::ReadOnly => vec![render_readonly_banner(), base],
            ShellMode::Full => vec![base, render_full_mode_notes()],
        };
        sections.push(render_leftover_notes(self.mode));
        if let Some(platform_notes) = render_platform_notes(SHELL_PLATFORM) {
            sections.push(platform_notes);
        }
        sections.push(render_grep_notes());
        if let Some(command_lines) = render_command_line_notes(SHELL_PLATFORM, self.mode) {
            sections.push(command_lines);
        }
        crate::tools::tool_reference::standing(
            self.name(),
            &sections
                .iter()
                .map(|s| s.trim_end())
                .collect::<Vec<_>>()
                .join("\n\n"),
        )
    }

    fn parameters_schema(&self) -> serde_json::Value {
        let background_note = if self.mode == ShellMode::Full {
            "; ignored in background mode"
        } else {
            ""
        };
        let timeout_secs = json!({
            "type": "integer",
            "description": format!("Timeout in seconds (default 600, max 3600){background_note}."),
            "minimum": 1,
            "maximum": 3600
        });
        match self.mode {
            ShellMode::ReadOnly => super::tool_params_schema(
                &json!({
                    "command": {
                        "type": "string",
                        "description": "The shell command to execute"
                    },
                    "timeout_secs": timeout_secs,
                }),
                &["command"],
            ),
            // Full: the background/stop arguments on top of the same literal. `command` is
            // intentionally NOT `required`: a stop-only invocation passes just `stop`, and
            // requiring it would push a schema-following model into inventing a dummy command for
            // stop calls.
            ShellMode::Full => super::tool_params_schema(
                &json!({
                    "command": {
                        "type": "string",
                        "description": "The shell command to execute; ignored when `stop` is set."
                    },
                    "timeout_secs": timeout_secs,
                    "background": {
                        "type": "boolean",
                        "description": "Run in the background; returns the path of its raw output file. Default: false.",
                        "default": false
                    },
                    "stop": {
                        "type": "string",
                        // The platform's own stop text — the same text the description's stop
                        // bullet carries.
                        "description": format!(
                            "Output-file path of a background session to stop; pass it alone. {}",
                            stop_semantics()
                        )
                    },
                }),
                &[],
            ),
        }
    }

    fn side_effects(&self, _args: &serde_json::Value) -> bool {
        // ReadOnly validates against a mutating-command blocklist — best-effort, not a sandbox.
        self.mode != ShellMode::ReadOnly
    }

    async fn execute(&self, ws: &Workspace, args: serde_json::Value) -> anyhow::Result<String> {
        self.execute_with_status(ws, args)
            .await
            .map(|(output, _)| output)
    }
}

/// The shared temp directory for spill/full output logs. NO startup purge: crash-leftover `.agent`
/// files fall to the periodic temp cleaner ([`crate::temp`]) or the OS temp sweep.
pub(crate) fn agent_temp_dir() -> Option<std::path::PathBuf> {
    let dir = std::env::temp_dir().join(".agent");
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir)
}

/// Spill paths created during agent runs, keyed by the owning agent id. Owner-deletes-at-end
/// ([`cleanup_agent_spills`]); [`is_live_spill_name`] spares a live run's file.
static SPILL_OWNERS: std::sync::LazyLock<
    std::sync::Mutex<std::collections::HashMap<String, Vec<std::path::PathBuf>>>,
> = std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::HashMap::new()));

pub(crate) fn record_spill_owner(path: std::path::PathBuf) {
    record_spill_owner_as(&spill_owner_key(), path);
}

/// The [`SPILL_OWNERS`] key of the current tool call — its owning agent id, or
/// [`crate::agent::role::DIAGNOSTICS_ROLE`] outside an agent run.
fn spill_owner_key() -> String {
    let agent = crate::agent::CURRENT_TOOL_AGENT_ID
        .try_with(Clone::clone)
        .unwrap_or(None);
    if let Some(ref agent_id) = agent {
        debug_assert_ne!(
            agent_id,
            crate::agent::role::DIAGNOSTICS_ROLE,
            "agent id must not collide with diagnostics spill owner"
        );
    }
    agent.unwrap_or_else(|| crate::agent::role::DIAGNOSTICS_ROLE.to_string())
}

/// [`record_spill_owner`] with an owner key resolved earlier — the path is made in a reader thread.
fn record_spill_owner_as(owner: &str, path: std::path::PathBuf) {
    let mut map = SPILL_OWNERS.lock().unwrap_poison();
    map.entry(owner.to_string()).or_default().push(path);
}

/// Whether a live run owns a file named `name`. The media sweep keeps only what stored session
/// content mentions, and a running turn's file reaches that content only after its result is
/// recorded.
pub(crate) fn is_live_spill_name(name: &OsStr) -> bool {
    SPILL_OWNERS
        .lock()
        .unwrap_poison()
        .values()
        .flatten()
        .any(|owned| owned.file_name() == Some(name))
}

/// Delete the spill paths recorded for `agent_id`, clearing the registry entry.
pub(crate) fn cleanup_agent_spills(agent_id: &str) {
    let mut map = SPILL_OWNERS.lock().unwrap_poison();
    let Some(paths) = map.remove(agent_id) else {
        return;
    };
    for p in paths {
        let removed = if p.is_dir() {
            std::fs::remove_dir_all(&p)
        } else {
            std::fs::remove_file(&p)
        };
        if let Err(e) = removed
            && e.kind() != std::io::ErrorKind::NotFound
        {
            tracing::debug!("spill cleanup could not remove {}: {e}", p.display());
        }
    }
}

/// Quote-tracking state machine: `true` when `c` is outside quotes.
const fn check_outside_quotes(c: char, in_single: &mut bool, in_double: &mut bool) -> bool {
    match c {
        '\'' if !*in_double => {
            *in_single = !*in_single;
            false
        }
        '"' if !*in_single => {
            *in_double = !*in_double;
            false
        }
        _ => !*in_single && !*in_double,
    }
}

/// Combined escape and quote tracking through [`check_outside_quotes`]: `true` when `c` is an
/// ordinary unescaped character outside quotes; `false` for an escaped or escaping backslash, a
/// quote, or anything inside quotes, and the caller may still push such a character to its output
/// buffer.
///
/// Known limitation: a real shell lets `\` escape only `\`, `$`, backtick and newline inside double
/// quotes; treating any backslash there as an escape is harmless for redirect detection.
const fn track_char_context(
    c: char,
    in_single: &mut bool,
    in_double: &mut bool,
    escaped: &mut bool,
) -> bool {
    if *escaped {
        *escaped = false;
        return false;
    }
    if c == '\\' && !*in_single {
        *escaped = true;
        return false;
    }
    check_outside_quotes(c, in_single, in_double)
}

/// Consume a `$(...)` or backtick substitution into `current` when `c` starts one, returning
/// whether one was consumed. Separators inside the body are content, not command separators —
/// mis-splitting flips `is_chained` in [`process_shell_output`] — and paren depth mirrors
/// `scan::find_paren_close`.
fn consume_substitution(
    c: char,
    chars: &mut std::iter::Peekable<std::str::Chars<'_>>,
    current: &mut String,
) -> bool {
    if c == '$' && chars.peek() == Some(&'(') {
        current.push(c);
        current.push(chars.next().expect("peeked '('"));
        let mut depth = 1usize;
        let mut sub_single = false;
        let mut sub_double = false;
        let mut sub_escaped = false;
        for c2 in chars.by_ref() {
            current.push(c2);
            if !track_char_context(c2, &mut sub_single, &mut sub_double, &mut sub_escaped) {
                continue;
            }
            if c2 == '(' {
                depth += 1;
            } else if c2 == ')' {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
        }
        return true;
    }
    if c == '`' {
        current.push(c);
        let mut sub_escaped = false;
        for c2 in chars.by_ref() {
            current.push(c2);
            if sub_escaped {
                sub_escaped = false;
            } else if c2 == '\\' {
                sub_escaped = true;
            } else if c2 == '`' {
                break;
            }
        }
        return true;
    }
    false
}

/// Split a shell command into logical segments at shell operators (quote- and substitution-aware,
/// newlines separate, heredoc bodies stripped first). Mis-splitting flips `is_chained` in
/// [`process_shell_output`] and disables standalone-only output transforms.
fn extract_command_segments(command: &str) -> Vec<String> {
    // Heredoc bodies are excluded (the read-only guard's contract): body text must never be
    // segmented as commands, and redirects inside bodies must not be scanned.
    let scan = scan::strip_heredoc_bodies(command);
    segment_command(&scan, SegmentMode::Profile)
        .expect("profile segmentation never errors")
        .into_iter()
        .map(|(seg, _)| seg)
        .collect()
}

/// Splitting policy of the shared segmenter core ([`segment_command`]): the profile-selection and
/// grep-interception splitters ran this core with these policies, plus, in grep mode, `sh`'s
/// bare-`&` separator and its unquoted-`#` comment.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SegmentMode {
    /// Empty segments silently skipped; backslash dropped before ordinary chars.
    Profile,
    /// Empty segments before a connector are syntax errors, except blank lines and `;;`; backslash
    /// always preserved; an unquoted `#` comments out the rest of its line.
    Grep,
}

#[derive(Clone, Copy)]
enum EmptySegPolicy {
    Skip,
    Error,
}

const fn is_escape_sensitive(c: char) -> bool {
    matches!(
        c,
        '\\' | '\'' | '"' | '>' | '<' | '&' | '|' | ';' | '$' | '`'
    )
}

/// True when the current segment ends where a word could open — nothing yet, or an unescaped
/// whitespace.
fn at_word_start(segment: &str) -> bool {
    match segment.chars().next_back() {
        None => true,
        Some(c) if !c.is_whitespace() => false,
        Some(_) => segment
            .chars()
            .rev()
            .skip(1)
            .take_while(|c| *c == '\\')
            .count()
            .is_multiple_of(2),
    }
}

/// True when `keyword` (`case`, `esac`) appears in command position.
fn segment_command_word(segment: &str, keyword: &str) -> bool {
    let mut words = segment.split_whitespace();
    match words.next() {
        Some(w) if w == keyword => true,
        Some("do" | "then" | "else" | "elif" | "if") => words.next() == Some(keyword),
        _ => false,
    }
}

/// Shared segmenter core: split an already-heredoc-stripped command into (segment, connector)
/// pairs. Grep mode also reads `sh`'s bare `&` as a separator and its unquoted `#` as a comment;
/// the profile splitter sees both as ordinary text. `None` when a connector follows an empty
/// segment that errors.
#[expect(clippy::too_many_lines)] // quote/substitution state machine
pub(super) fn segment_command(command: &str, mode: SegmentMode) -> Option<Vec<(String, String)>> {
    let mut out: Vec<(String, String)> = Vec::new();
    let mut current = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut in_case = false;
    let mut chars = command.chars().peekable();

    let flush = |current: &mut String,
                 out: &mut Vec<(String, String)>,
                 conn: &str,
                 policy: EmptySegPolicy,
                 in_case: &mut bool|
     -> bool {
        let t = current.trim();
        let pushed = !t.is_empty();
        if pushed {
            out.push((t.to_string(), conn.to_string()));
            *in_case =
                segment_command_word(t, "case") || (*in_case && !segment_command_word(t, "esac"));
        }
        current.clear();
        pushed || matches!(policy, EmptySegPolicy::Skip)
    };

    let base = match mode {
        SegmentMode::Profile => EmptySegPolicy::Skip,
        SegmentMode::Grep => EmptySegPolicy::Error,
    };

    while let Some(c) = chars.next() {
        if c == '\\' && !in_single {
            match chars.next() {
                Some('\n') => continue,
                Some(next) if mode == SegmentMode::Profile && !is_escape_sensitive(next) => {
                    current.push(next);
                }
                Some(next) => {
                    current.push('\\');
                    current.push(next);
                }
                None => current.push('\\'),
            }
            continue;
        }

        if check_outside_quotes(c, &mut in_single, &mut in_double) {
            if consume_substitution(c, &mut chars, &mut current) {
                continue;
            }
            match c {
                '&' if chars.peek() == Some(&'&') => {
                    chars.next();
                    if !flush(&mut current, &mut out, "&&", base, &mut in_case) {
                        return None;
                    }
                    continue;
                }
                // An unquoted `<`/`>` keeps a glued `&` inside its token: `>&` and `<&` are one
                // fd-dup operator each (`2>&1`), and only that `&` is consumed.
                '<' | '>' if mode == SegmentMode::Grep => {
                    current.push(c);
                    if chars.peek() == Some(&'&') {
                        current.push(chars.next().expect("peeked `&`"));
                    }
                    continue;
                }
                // A bare `&` backgrounds the command before it, `sh`'s own asynchronous separator:
                // what follows belongs to the next command and must survive verbatim. `&>` is a
                // redirect, not a backgrounding, and stays in its token.
                '&' if mode == SegmentMode::Grep && chars.peek() != Some(&'>') => {
                    if !flush(&mut current, &mut out, "&", base, &mut in_case) {
                        return None;
                    }
                    continue;
                }
                // `>|` is one compound redirect, not a pipe (bare `>` misread).
                '|' if current.trim_end().ends_with('>') => {
                    current.push(c);
                    continue;
                }
                '|' => {
                    // `|&` is one connector in grep mode; profile splits at `|`.
                    if mode == SegmentMode::Grep && chars.peek() == Some(&'&') {
                        chars.next();
                        if !flush(&mut current, &mut out, "|&", base, &mut in_case) {
                            return None;
                        }
                    } else if chars.peek() == Some(&'|') {
                        chars.next();
                        if !flush(&mut current, &mut out, "||", base, &mut in_case) {
                            return None;
                        }
                    } else if !flush(&mut current, &mut out, "|", base, &mut in_case) {
                        return None;
                    }
                    continue;
                }
                // Newlines separate commands; blank lines stay valid sh (grep's exception: skip).
                '\n' => {
                    flush(
                        &mut current,
                        &mut out,
                        "\n",
                        EmptySegPolicy::Skip,
                        &mut in_case,
                    );
                    continue;
                }
                ';' => {
                    if !flush(&mut current, &mut out, ";", base, &mut in_case) {
                        return None;
                    }
                    if mode == SegmentMode::Grep && in_case && chars.peek() == Some(&';') {
                        chars.next();
                    }
                    continue;
                }
                // An unquoted `#` opening a word starts `sh`'s comment, which ends at the newline.
                '#' if mode == SegmentMode::Grep && at_word_start(&current) => {
                    let _ = chars.find(|c| *c == '\n');
                    if !flush(
                        &mut current,
                        &mut out,
                        "\n",
                        EmptySegPolicy::Skip,
                        &mut in_case,
                    ) {
                        return None;
                    }
                    continue;
                }
                _ => {}
            }
        }
        current.push(c);
    }
    flush(
        &mut current,
        &mut out,
        "",
        EmptySegPolicy::Skip,
        &mut in_case,
    );
    // A trailing pipe/`&&`/`||` would silently drop an empty member into a VALID executed pipeline
    // — fail closed (grep policy only).
    if mode == SegmentMode::Grep
        && matches!(
            out.last().map(|(_, c)| c.as_str()),
            Some("|" | "|&" | "||" | "&&")
        )
    {
        return None;
    }
    Some(out)
}

/// Index of the first non-flag word, skipping git global flags and their values (`is_git`), cargo
/// toolchain specifiers (`+nightly`), stderr-capture suffixes (`2>&1`) and any word starting with
/// `-`.
pub(super) fn find_first_non_flag_index(words: &[&str], is_git: bool) -> Option<usize> {
    let mut i = 0;
    while i < words.len() {
        let w = words[i];
        if is_git && GIT_GLOBAL_FLAGS.contains(&w) {
            i += 2; // skip flag and its value (safe: loop condition checks len)
            continue;
        }
        // Toolchain specifiers (`+nightly`, `+stable`) — cargo only.
        if !is_git && w.starts_with('+') {
            i += 1;
            continue;
        }
        if w == "2>&1" || w == "1>&2" {
            i += 1;
            continue;
        }
        if w.starts_with('-') {
            i += 1;
            continue;
        }
        return Some(i);
    }
    None
}

/// Index of the first word that is a command — not a shell prefix, flag or environment assignment —
/// shared by [`first_command_word`] and [`canonical_command`]. A balanced-quoted word (`"env"`) is
/// normalized before the prefix match, so `"env" "t"ouch` resolves to `touch`.
pub(super) fn find_first_command_word_index(words: &[&str]) -> Option<usize> {
    words.iter().position(|w| {
        let u = scan::strip_quoted_word(w);
        !SHELL_PREFIXES.contains(&u) && !w.starts_with('-') && !is_env_assignment(u)
    })
}

/// The first command word of a shell segment: its index, basename and the split words, keeping
/// `$(...)`/backtick substitutions whole (bash treats them as ONE word).
fn command_word_from_segment(segment: &str) -> Option<(usize, &str, Vec<&str>)> {
    let trimmed = segment.trim();
    let words = scan::split_words_keeping_substitutions(trimmed);
    let idx = find_first_command_word_index(&words)?;
    Some((idx, command_word_basename(words[idx]), words))
}

/// Basename of a command word for the blocklist/git/profile dispatch, split on the literal spelling
/// so a stray quote is not left in the name; an unprovable word keeps its raw spelling.
pub(super) fn command_word_basename(word: &str) -> &str {
    #[cfg(unix)]
    let word = match readonly::classify_verb_word(word) {
        readonly::VerbClass::Literal(content) => content,
        readonly::VerbClass::Unprovable => word,
    };
    word.rsplit('/')
        .next()
        .expect("rsplit always yields at least one element")
}

/// Just the first command word (basename) of a shell segment, for the read-only guard's verb
/// dispatch.
pub(super) fn first_command_word(segment: &str) -> &str {
    let Some((_, cmd, _)) = command_word_from_segment(segment) else {
        return "";
    };
    cmd
}

/// A canonical command key for profile matching: prefixes, assignments, absolute paths and the
/// flags between command and subcommand stripped. For git, flag *values* are skipped too; elsewhere
/// a value-taking flag has its value misread as the subcommand — a known limitation.
fn canonical_command(segment: &str) -> String {
    let Some((cmd_idx, cmd, words)) = command_word_from_segment(segment) else {
        return String::new();
    };

    let remaining = &words[cmd_idx + 1..];
    if remaining.is_empty() {
        return cmd.to_string();
    }

    let is_git = cmd == "git";
    if let Some(sub_idx) = find_first_non_flag_index(remaining, is_git) {
        format!("{} {}", cmd, remaining[sub_idx])
    } else {
        cmd.to_string()
    }
}

/// Whether a word is a POSIX shell variable assignment (`VAR=value`): it must start with
/// `[A-Za-z_]`, contain at least one `=`, and its name part be `[A-Za-z0-9_]` only.
fn is_env_assignment(word: &str) -> bool {
    if let Some(eq_pos) = word.find('=')
        && eq_pos > 0
    {
        let prefix = &word[..eq_pos];
        return prefix
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            && prefix
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_');
    }
    false
}

/// The first matching profile, or `GEN_FALLBACK`. `standalone_only` profiles are skipped when
/// `is_chained`, so a transform assuming homogeneous output is not applied to a chained command.
fn select_profile(segments: &[String], is_chained: bool) -> &'static Profile {
    for segment in segments {
        let canonical = canonical_command(segment);
        if canonical.is_empty() {
            continue;
        }
        for p in PROFILES.iter() {
            if is_chained && p.standalone_only {
                continue;
            }
            if p.match_command.is_match(&canonical) {
                return p;
            }
        }
    }
    &GEN_FALLBACK
}

/// Combine stdout with (filtered) stderr. With `keep_stderr` patterns only matching lines are
/// appended, on success and failure alike (avoiding cargo's progress noise); a failure without
/// patterns appends all of stderr.
fn combine_output(
    stdout: &str,
    stderr: &str,
    exit_code: i32,
    keep_stderr: Option<&RegexSet>,
) -> String {
    let stderr_trimmed = stderr.trim();
    if stderr_trimmed.is_empty() {
        return stdout.to_string();
    }
    let filtered = keep_stderr.and_then(|patterns| filter_keep_stderr(stderr, patterns));
    let with_stderr_section = |body: &str| {
        if stdout.is_empty() {
            format!("stderr:\n{body}")
        } else {
            format!("{stdout}\nstderr:\n{body}")
        }
    };
    match (exit_code == 0, filtered) {
        (_, Some(relevant)) => with_stderr_section(&relevant),
        (false, None) if keep_stderr.is_none() => with_stderr_section(stderr_trimmed),
        _ => stdout.to_string(),
    }
}

fn filter_keep_stderr<'a>(stderr: &'a str, patterns: &RegexSet) -> Option<String> {
    let relevant: Vec<&'a str> = stderr.lines().filter(|l| patterns.is_match(l)).collect();
    if relevant.is_empty() {
        return None;
    }
    Some(relevant.join("\n"))
}

/// Shared tail: append elapsed timing (if ≥1s), then spill to file. `full_output_for_spill` is the
/// output *before* head/tail truncation: past the threshold that version is saved, so the agent can
/// read the complete output where trimming left a snippet.
fn finish_shell_output(
    mut combined: String,
    elapsed: Duration,
    full_output_for_spill: Option<&str>,
) -> String {
    if elapsed.as_secs_f64() >= 1.0 {
        let _ = write!(combined, "\n[took {:.1}s]", elapsed.as_secs_f64());
    }

    if let Some(pre) = full_output_for_spill {
        debug_assert!(
            pre.len() > TOOL_OUTPUT_BUDGET_BYTES,
            "invariant: pre-truncation output ({}) must exceed threshold ({})",
            pre.len(),
            TOOL_OUTPUT_BUDGET_BYTES,
        );
        let byte_count = pre.len();
        let line_count = pre.lines().count();
        if let Some(path) = spill_output(pre) {
            let hint = format_spill_header(&path, byte_count, line_count);
            combined.push('\n');
            combined.push_str(&hint);
        }
        return combined;
    }

    try_spill_to_file(combined, TOOL_OUTPUT_BUDGET_BYTES)
}

fn collapse_blank_lines(input: &str) -> String {
    let mut result = String::with_capacity(input.len());
    let mut blank_run = 0usize;
    for line in input.lines() {
        if line.trim().is_empty() {
            blank_run += 1;
            if blank_run > 2 {
                continue; // skip excess blank lines
            }
        } else {
            blank_run = 0;
        }
        push_line(&mut result, line);
    }
    result
}

/// Drop passing test lines from cargo test output, keeping only failure blocks and the summary.
pub(super) fn filter_cargo_test_output(output: &str, exit_code: i32) -> String {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Section {
        Normal,
        InFailures,
    }

    struct CargoTestFilter {
        section: Section,
        has_failures: bool,
        has_compile_errors: bool,
        summary_lines: Vec<String>,
        output_lines: Vec<String>,
    }

    let exit_ok = exit_code == 0;

    let mut f = CargoTestFilter {
        section: Section::Normal,
        has_failures: false,
        has_compile_errors: false,
        summary_lines: Vec::new(),
        output_lines: Vec::new(),
    };

    for line in output.lines() {
        let trimmed = line.trim_start();

        if CARGO_COMPILE_PREFIXES
            .iter()
            .any(|p| *p != "Running" && trimmed.starts_with(p))
        {
            continue;
        }

        if trimmed.starts_with("test ") && trimmed.contains("... ok") {
            continue;
        }

        if trimmed.starts_with("running ") {
            continue;
        }

        if trimmed.starts_with("error[") || trimmed.starts_with("error:") {
            f.has_compile_errors = true;
        }

        if trimmed == "failures:" {
            f.section = Section::InFailures;
            continue;
        }

        if trimmed.starts_with("test result:") {
            f.summary_lines.push(line.to_string());
            f.section = Section::Normal;
            continue;
        }

        if f.section != Section::Normal {
            f.has_failures = true;
            f.output_lines.push(line.to_string());
            continue;
        }

        f.output_lines.push(line.to_string());
    }

    if f.has_failures {
        let mut result = f.output_lines.join("\n");
        if !f.summary_lines.is_empty() {
            push_line(&mut result, &f.summary_lines.join("\n"));
        }
        return result;
    }

    if f.has_compile_errors && !exit_ok {
        let lines: Vec<&str> = f
            .output_lines
            .iter()
            .map(String::as_str)
            .filter(|l| !l.trim().is_empty())
            .collect();
        let last = lines
            .iter()
            .rev()
            .take(15)
            .rev()
            .copied()
            .collect::<Vec<_>>();
        return last.join("\n");
    }

    if !f.summary_lines.is_empty() {
        return f.summary_lines.join("\n");
    }

    let result = output.to_string();
    if exit_ok && result.trim().is_empty() {
        "[cargo test: ok]".to_string()
    } else {
        result
    }
}

/// An `ls -l` line as a listing entry; `None` for anything else.
fn parse_ls_line(line: &str) -> Option<ListingEntry> {
    if line.starts_with("total ") || line.trim().is_empty() {
        return None;
    }
    let mut parts = line.split_whitespace();
    let permissions = parts.next()?;
    if permissions.len() < 10
        || !(permissions.starts_with('-')
            || permissions.starts_with('d')
            || permissions.starts_with('l'))
    {
        return None;
    }
    let is_dir = permissions.starts_with('d');
    parts.next(); // link count
    parts.next(); // owner
    parts.next(); // group
    // `ls -l` prints bytes, rendered human-readable. A `-h` listing's `1.0K` and the `?` of an
    // entry `ls` could not stat pass through unchanged.
    let size = parts.next()?;
    let size = size
        .parse::<u64>()
        .ok()
        .map_or_else(|| size.to_string(), human_readable_size);
    parts.next(); // month
    parts.next(); // day
    parts.next(); // time or year
    let name = parts.collect::<Vec<_>>().join(" ").trim().to_string();
    if name.is_empty() || name == "." || name == ".." {
        return None;
    }
    let name = name
        .split(" -> ")
        .next()
        .expect("split always yields at least one element")
        .to_string();
    if name.is_empty() {
        return None;
    }
    Some(ListingEntry {
        name,
        is_dir,
        size: if is_dir { None } else { Some(size) },
    })
}

pub(super) fn compact_ls(output: &str, _exit_code: i32) -> String {
    if !output.lines().any(|line| line.starts_with("total ")) {
        return output.to_string();
    }

    let mut entries: Vec<ListingEntry> = Vec::new();
    let mut lines_seen = 0usize;

    for line in output.lines() {
        if line.starts_with("total ") || line.trim().is_empty() {
            continue;
        }
        lines_seen += 1;
        if let Some(entry) = parse_ls_line(line) {
            entries.push(entry);
        }
    }

    if lines_seen == 0 {
        // Only the header of an empty `-A` listing: it stays as printed.
        return output.to_string();
    }

    format_listing(&entries)
}

/// Main entry point for shell output processing: select profile → apply pipeline → combine →
/// finish. Per-command transforms hang off the profile's `output_transform`, not hardcoded cases.
fn process_shell_output(
    command: &str,
    stdout: &str,
    stderr: &str,
    exit_code: i32,
    elapsed: Duration,
) -> String {
    let segments = extract_command_segments(command);
    let is_chained = segments.len() > 1;
    let profile = select_profile(&segments, is_chained);
    apply_profile_pipeline(profile, stdout, stderr, exit_code, elapsed)
}

fn apply_strip_lines(output: &str, profile: &Profile) -> String {
    output
        .lines()
        .filter(|l| {
            if let Some(ref set) = profile.strip_lines
                && set.is_match(l)
            {
                return false;
            }
            true
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// A head/tail sandwich with an omission marker in the middle. `marker_verb` is the verb in the
/// marker line — "omitted" for head/tail, "truncated" for the `max_lines`-only cap.
///
/// `head=0` (tail-only) emits no leading newline before the marker; `tail=0` (head-only, `git log`)
/// emits no trailing newline after it.
fn format_sandwich(output: &str, head: usize, tail: usize, marker_verb: &str) -> String {
    let lines: Vec<&str> = output.lines().collect();
    let total = lines.len();
    if total <= head + tail {
        return output.to_string();
    }
    let omitted = total - head - tail;

    let mut result = lines[..head].join("\n");
    if !result.is_empty() {
        result.push('\n');
    }
    result.push_str(&omitted_lines(omitted, marker_verb));
    if tail > 0 {
        let _ = write!(result, "\n{}", lines[total - tail..].join("\n"));
    }
    result
}

/// Head/tail sandwich (byte-gated), `max_lines`-only cap, or passthrough. Returns
/// `(truncated_output, pre_truncation_copy)` for `finish_shell_output`'s spill.
fn apply_line_truncation(output: &str, profile: &Profile) -> (String, Option<String>) {
    let head = profile.head_lines.unwrap_or(0);
    let tail = profile.tail_lines.unwrap_or(0);
    let max = profile.max_lines;

    if head == 0 && tail == 0 && max.is_none() {
        return (output.to_string(), None);
    }

    let line_count = output.lines().count();

    let should_sandwich = (head > 0 || tail > 0)
        && line_count > head + tail
        && output.len() > TOOL_OUTPUT_BUDGET_BYTES;

    let pre_truncation = if should_sandwich {
        Some(output.to_string())
    } else {
        None
    };

    let result = if should_sandwich {
        format_sandwich(output, head, tail, "omitted")
    } else if let Some(max) = max {
        format_sandwich(output, max, 0, "truncated")
    } else {
        output.to_string()
    };

    debug_assert!(
        !should_sandwich || max.is_none_or(|m| result.lines().count() <= m),
        "sandwich result ({}) exceeds max_lines ({:?}) — profile invariant violated",
        result.lines().count(),
        max,
    );

    (result, pre_truncation)
}

/// The full profile-based pipeline on pre-processed output: line filters, collapse, truncate,
/// line_truncation, on_empty, output_transform.
fn apply_profile_pipeline(
    profile: &Profile,
    output: &str,
    stderr: &str,
    exit_code: i32,
    elapsed: Duration,
) -> String {
    let combine =
        |output: &str| combine_output(output, stderr, exit_code, profile.keep_stderr.as_ref());

    let mut processed = apply_strip_lines(output, profile);

    processed = collapse_blank_lines(&processed);

    if let Some(max) = profile.max_line_len {
        processed = truncate_line_width(&processed, max);
    }

    let (truncated, pre_head_tail) = apply_line_truncation(&processed, profile);
    processed = truncated;

    if processed.trim().is_empty()
        && let Some(msg) = profile.on_empty
    {
        if exit_code != 0
            && let Some(fail_msg) = profile.on_fail_msg
        {
            let secs = elapsed.as_secs_f64();
            return combine(&format!("{fail_msg} ({secs:.1}s)"));
        }
        let exit_note = if exit_code == 0 { "" } else { " (failed)" };
        let secs = elapsed.as_secs_f64();
        return combine(&format!("{msg}{exit_note} ({secs:.1}s)"));
    }

    if let Some(transform) = profile.output_transform {
        processed = transform(&processed, exit_code);
    }

    let combined = combine(&processed);
    finish_shell_output(combined, elapsed, pre_head_tail.as_deref())
}

/// Decode raw shell output bytes into text ([`windows_text::decode`]) and strip ANSI escape
/// sequences.
fn decode_and_strip_ansi(data: &[u8]) -> String {
    strip_ansi_escapes(&windows_text::decode(data))
}

/// Read a file the product itself had a program write — a background session's output file — the
/// way the shell reads a program's output. `None` for every other path, so the read tool keeps its
/// own reading.
pub(crate) fn decode_session_output(path: &Path, bytes: &[u8]) -> Option<String> {
    bg::is_output_file(path).then(|| windows_text::decode(bytes))
}

pub(super) fn format_exit_status_note(exit_code: Option<i32>) -> String {
    match exit_code {
        Some(c) => format!("[exit status: {c}]"),
        None => "[exit status: terminated by signal]".to_string(),
    }
}

fn truncate_line_width(input: &str, max_line_len: usize) -> String {
    let mut result = String::with_capacity(input.len());
    for line in input.lines() {
        if line.len() > max_line_len {
            let cut = line.floor_char_boundary(max_line_len);
            push_line(&mut result, &line[..cut]);
            let _ = write!(
                result,
                "\n... ({} more chars on this line)",
                line[cut..].chars().count()
            );
        } else {
            push_line(&mut result, line);
        }
    }
    result
}

fn format_spill_header(path: &Path, byte_count: usize, line_count: usize) -> String {
    format!(
        "[Output saved to {} ({} bytes, {} lines)]\n\
         [view with: read {}]\n",
        path.display(),
        byte_count,
        line_count,
        path.display(),
    )
}

const SPILL_PREVIEW_LINES: usize = 5;

const SPILL_PREVIEW_EDGE_BYTES: u64 = 8 * 1024;

/// Widest line a summarised body keeps: ten of them plus their notes and the marker stay inside
/// [`TOOL_OUTPUT_BUDGET_BYTES`], so the summary is not truncated again — which would cut away its
/// own omitted-lines marker. The header is not counted: a clipped path would stop resolving.
const SPILL_PREVIEW_LINE_BYTES: usize = 380;

/// A spill summary: the header for `bytes`/`lines`, then `body` with each line kept to
/// [`SPILL_PREVIEW_LINE_BYTES`]. The header is exempt, so a deep path still resolves.
fn bounded_body(path: &Path, bytes: usize, lines: usize, body: &str) -> String {
    format!(
        "{}{}",
        format_spill_header(path, bytes, lines),
        truncate_line_width(body, SPILL_PREVIEW_LINE_BYTES),
    )
}

/// A head/tail preview for large output that was spilled to a file, counted as the output itself.
fn format_spill_preview(output: &str, path: &Path) -> String {
    bounded_body(
        path,
        output.len(),
        output.lines().count(),
        &format_sandwich(output, SPILL_PREVIEW_LINES, SPILL_PREVIEW_LINES, "omitted"),
    )
}

/// The inline summary for a run whose complete output is in [`Spilled`]: the header every spill
/// uses, then the file's own first and last lines. Read from the file, not the captured streams —
/// their tail stops at the capture cap. Both branches count the file's own bytes and lines.
fn file_spill_preview(spilled: &Spilled) -> String {
    let bytes = spilled.bytes as u64;
    if bytes <= SPILL_PREVIEW_EDGE_BYTES * 2 {
        let Some(whole) = read_window(&spilled.path, 0, bytes) else {
            return format_spill_header(&spilled.path, spilled.bytes, spilled.lines());
        };
        return bounded_body(
            &spilled.path,
            spilled.bytes,
            spilled.lines(),
            &format_sandwich(&whole, SPILL_PREVIEW_LINES, SPILL_PREVIEW_LINES, "omitted"),
        );
    }
    let head = read_window(&spilled.path, 0, SPILL_PREVIEW_EDGE_BYTES).unwrap_or_default();
    let tail = read_window(
        &spilled.path,
        bytes - SPILL_PREVIEW_EDGE_BYTES,
        SPILL_PREVIEW_EDGE_BYTES,
    )
    .unwrap_or_default();
    let head: String = head
        .lines()
        .take(SPILL_PREVIEW_LINES)
        .collect::<Vec<_>>()
        .join("\n");
    let tail_lines: Vec<&str> = tail.lines().collect();
    let tail = tail_lines[tail_lines.len().saturating_sub(SPILL_PREVIEW_LINES)..].join("\n");
    // The edges are byte windows, so a line can arrive partial at either seam: it then counts as
    // shown, and its "more chars" note counts only what the window holds.
    let omitted = spilled
        .lines()
        .saturating_sub(head.lines().count() + tail.lines().count());
    let marker = if omitted == 0 {
        "...".to_string()
    } else {
        omitted_lines(omitted, "omitted")
    };
    bounded_body(
        &spilled.path,
        spilled.bytes,
        spilled.lines(),
        &format!("{head}\n{marker}\n{tail}"),
    )
}

fn read_window(path: &Path, start: u64, len: u64) -> Option<String> {
    use std::io::{Read as _, Seek as _};

    let mut file = std::fs::File::open(path).ok()?;
    file.seek(std::io::SeekFrom::Start(start)).ok()?;
    let mut bytes = Vec::new();
    file.take(len).read_to_end(&mut bytes).ok()?;
    Some(decode_and_strip_ansi(&bytes))
}

/// Write `bytes` to a spill file and register the path as the current call's the instant the file
/// exists, so a part-written file is removed too ([`cleanup_agent_spills`]).
pub(crate) fn write_owned_spill(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut file = std::fs::File::create(path)?;
    record_spill_owner(path.to_path_buf());
    if let Err(e) = file.write_all(bytes) {
        drop(file);
        let _ = std::fs::remove_file(path);
        return Err(e);
    }
    Ok(())
}

fn write_to_spill(content: &str, filename: &str) -> Option<std::path::PathBuf> {
    let dir = agent_temp_dir()?;
    let path = dir.join(filename);
    if let Err(e) = write_owned_spill(&path, content.as_bytes()) {
        tracing::debug!("spill write to {} failed: {e}", path.display());
        return None;
    }
    Some(path)
}

fn spill_output(output: &str) -> Option<std::path::PathBuf> {
    let filename = crate::tools::path::format_spill_filename();
    write_to_spill(output, &filename)
}

/// Spill output past `threshold_bytes` to a temp file and return a short preview.
pub(crate) fn try_spill_to_file(output: String, threshold_bytes: usize) -> String {
    if output.len() <= threshold_bytes {
        return output;
    }

    match spill_output(&output) {
        Some(path) => format_spill_preview(&output, &path),
        None => crate::util::truncate_tool_output(&output),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workspace::test_ws;
    use tempfile::TempDir;

    use crate::util::test::assert_contains_not_contains;
    #[cfg(unix)]
    use crate::util::test::env_lock;
    #[cfg(unix)]
    use crate::util::test::set_env_var;
    #[cfg(unix)]
    use crate::util::test::wait_for_death;

    /// The leftover windows a tool-level case stages a detected-and-stopped leftover under: long
    /// enough for the readers to take what the command wrote, short enough to cost milliseconds.
    #[cfg(unix)]
    fn short_leftover_windows() -> DrainWindows {
        DrainWindows {
            drain: Duration::from_millis(250),
            cancel: Duration::from_millis(250),
        }
    }

    #[test]
    fn mahbot_surface_lines_bypass_the_line_cap() {
        let envelope = format!(
            r#"{{"schema":1,"action":"open","ok":true,"kind":"ok","content":"{}","url":"https://example.com/"}}"#,
            "x".repeat(600)
        );
        let result = process_shell_output(
            "mahbot chrome open https://example.com",
            &envelope,
            "",
            0,
            Duration::from_secs_f64(1.0),
        );
        assert_contains_not_contains(
            "mahbot chrome envelope",
            &result,
            &[r#""content":""#],
            &["more chars on this line"],
        );
        assert!(
            result.contains(&envelope),
            "envelope line must survive intact"
        );

        // `mahbot audio transcribe` prints the transcript as ONE line, so the same cap would cut it
        // off after 500 bytes — the harm the chrome case exists to prevent.
        let transcript = "x".repeat(600);
        let result = process_shell_output(
            "mahbot audio transcribe --input voice.wav",
            &transcript,
            "",
            0,
            Duration::from_secs_f64(1.0),
        );
        assert_contains_not_contains(
            "mahbot audio transcript",
            &result,
            &[&transcript],
            &["more chars on this line"],
        );

        // The one profile covers the CLI's other prose families too, whose answers can be as long a
        // single line (a role or key listing): it must come through intact as well.
        let prose = format!("custom-role `{}`: write, read, verify", "x".repeat(600));
        let result = process_shell_output(
            "mahbot config list-custom-roles",
            &prose,
            "",
            0,
            Duration::from_secs_f64(1.0),
        );
        assert_contains_not_contains(
            "mahbot config answer",
            &result,
            &["custom-role"],
            &["more chars on this line"],
        );
        assert!(
            result.contains(&prose),
            "config answer line must survive intact"
        );

        // `mahbot agents result` prints a record's answer whole — head/tail would cut it and the
        // line cap would shred it, which is the one thing that command promises not to do. Kept
        // under the tool budget so the answer itself (not the spill hint) is what the agent
        // receives.
        let answer = (1..=25)
            .map(|line| {
                if line == 13 {
                    format!("line {line}: {}", "x".repeat(600))
                } else {
                    format!("line {line}: short")
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(answer.len() < TOOL_OUTPUT_BUDGET_BYTES);
        let result = process_shell_output(
            "mahbot agents result --job-id abcdefghij",
            &answer,
            "",
            0,
            Duration::from_secs_f64(1.0),
        );
        assert!(
            result.contains(&answer),
            "a job's stored answer must survive intact"
        );
    }

    /// Run `env` through [`build_shell_command`] and key its variables by name, so an assertion
    /// about a name cannot be fooled by the same text inside another value.
    #[cfg(unix)]
    async fn shell_env_vars(workspace: &Path) -> std::collections::HashMap<String, String> {
        // Building the command reads `$CARGO_HOME` in the fallback branch; the shared lock keeps
        // that from racing another test's env write.
        let mut cmd = {
            let _guard = env_lock().lock().unwrap_poison();
            build_shell_command("env", workspace)
        };
        let output = cmd.output().await.expect("env should run");
        String::from_utf8_lossy(&output.stdout)
            .lines()
            .filter_map(|line| line.split_once('='))
            .map(|(name, value)| (name.to_string(), value.to_string()))
            .collect()
    }

    /// Once the owner's environment is read, the child runs in it: a variable existing only there
    /// reaches it — credential-shaped names included, nothing filtered — and nothing the reduced
    /// fallback would add is merged in (`TERM=dumb` is the tell). The private temp root still wins.
    ///
    /// `#[serial]`: the snapshot is process-global, so a command another lane spawns during this
    /// window runs in the fixture too — which is why it carries the `PATH` a real owner's
    /// environment has.
    #[cfg(unix)]
    #[serial_test::serial(shell_env)]
    #[tokio::test]
    async fn build_shell_command_uses_the_owner_environment_once_read() {
        crate::shell_env::set_snapshot(Some(crate::shell_env::OwnerEnv::new(vec![
            (
                OsString::from("OWNER_ONLY"),
                OsString::from("from-the-snapshot"),
            ),
            // The owner's own environment is his to expose: a token in it is handed over as it is,
            // because the command is his own work.
            (
                OsString::from("AWS_SECRET_ACCESS_KEY"),
                OsString::from("owner-secret-value"),
            ),
            (
                OsString::from("PATH"),
                OsString::from("/usr/local/bin:/usr/bin:/bin"),
            ),
        ])));

        let tmp = TempDir::new().expect("tempdir");
        let vars = shell_env_vars(tmp.path()).await;
        crate::shell_env::set_snapshot(None);

        assert_eq!(
            vars.get("OWNER_ONLY").map(String::as_str),
            Some("from-the-snapshot"),
            "a snapshot variable must reach the child: {vars:?}"
        );
        assert_eq!(
            vars.get("AWS_SECRET_ACCESS_KEY").map(String::as_str),
            Some("owner-secret-value"),
            "the owner's own environment is unfiltered: {vars:?}"
        );
        assert!(
            !vars.contains_key("TERM"),
            "the fallback must not be merged into the owner's environment: {vars:?}"
        );
        // The data-location home is imposed even though the snapshot carried none: that is the
        // exception the scratch-instance workflow relies on.
        match std::env::var("HOME") {
            Ok(home) => assert_eq!(vars.get("HOME"), Some(&home), "{vars:?}"),
            Err(_) => assert!(vars.contains_key("HOME"), "{vars:?}"),
        }
        // `sh` adds `PWD` and friends of its own; the pinned temp names are the product's and must
        // survive them.
        for (name, value) in crate::temp::shell_temp_vars() {
            assert_eq!(
                vars.get(&name).map(String::as_str),
                Some(value.as_str()),
                "{name} must stay the private temp root: {vars:?}"
            );
        }
    }

    /// A direct program run takes its arguments as argv: nothing is parsed as shell syntax, a
    /// non-zero exit is a completed run (reported with the standard note), and output is decoded
    /// like the shell's.
    #[cfg(unix)]
    #[tokio::test]
    async fn run_program_with_timeout_passes_argv_and_annotates_exit() {
        let tmp = TempDir::new().expect("tempdir");
        let ws = crate::workspace::test_ws(tmp.path());
        let spill_dir = ws.as_path().join("generated");
        let output = run_program_with_timeout(
            ws.as_path(),
            Path::new("/bin/sh"),
            &[
                "-c".to_string(),
                // `$0` is the placeholder below; `$1` is the hostile-looking value, which must
                // arrive verbatim rather than be executed.
                "printf '%s' \"$1\"; exit 3".to_string(),
                "sh".to_string(),
                "a; echo pwned".to_string(),
            ],
            &[],
            "the test program",
            &spill_dir,
        )
        .await
        .expect("a completed run");

        // The hostile-looking argument arrives verbatim as the only output line; the status note
        // follows as its own paragraph.
        assert_eq!(
            output.lines().collect::<Vec<_>>(),
            ["a; echo pwned", "", "[exit status: 3]"]
        );
        // An output that fits creates nothing.
        assert_eq!(std::fs::read_dir(&spill_dir).map_or(0, Iterator::count), 0);
    }

    /// A direct program run reported as an outcome: output is raw and un-annotated, and only the
    /// raw streams decide whether anything was reported.
    #[cfg(unix)]
    #[tokio::test]
    async fn run_program_outcome_reports_output_and_status_without_annotations() {
        let tmp = TempDir::new().expect("tempdir");
        let ws = crate::workspace::test_ws(tmp.path());

        // Success with stdout — raw, un-annotated output.
        let out = run_program_outcome(
            ws.as_path(),
            Path::new("/bin/sh"),
            &sh_args("echo hello-prog-out"),
            &[],
        )
        .await;
        assert!(out.success);
        assert!(out.has_output);
        assert!(out.output.contains("hello-prog-out"), "got: {}", out.output);
        assert!(!out.output.contains("[exit status"), "got: {}", out.output);
        assert_eq!(out.detail, "exit status 0");

        // A non-zero exit is a failed outcome whose output is still the program's own text.
        let out = run_program_outcome(
            ws.as_path(),
            Path::new("/bin/sh"),
            &sh_args("echo bad; exit 3"),
            &[],
        )
        .await;
        assert!(!out.success);
        assert!(out.has_output);
        assert!(out.output.contains("bad"), "got: {}", out.output);
        assert!(!out.output.contains("[exit status"), "got: {}", out.output);
        assert_eq!(out.detail, "exit status 3");

        // No output at all: nothing was reported.
        let out = run_program_outcome(
            ws.as_path(),
            Path::new("/bin/sh"),
            &sh_args("printf ''"),
            &[],
        )
        .await;
        assert!(out.success);
        assert!(!out.has_output);
        assert!(out.output.is_empty());

        let out = run_program_outcome(
            ws.as_path(),
            Path::new("/bin/sh"),
            &sh_args("printf '\\n'"),
            &[],
        )
        .await;
        assert!(out.has_output);

        let out = run_program_outcome(
            ws.as_path(),
            Path::new("/bin/sh"),
            &sh_args("printf '\\033[32m\\033[0m'"),
            &[],
        )
        .await;
        assert!(out.has_output);
        assert!(out.output.is_empty(), "got: {}", out.output);

        let out = run_program_outcome(
            ws.as_path(),
            Path::new("/bin/sh"),
            &sh_args("echo hi >&2"),
            &[],
        )
        .await;
        assert!(out.has_output);
        assert!(out.output.contains("hi"), "got: {}", out.output);

        let raw = concat!("API_KEY=", "abcd1234");
        let out = run_program_outcome(
            ws.as_path(),
            Path::new("/bin/sh"),
            &sh_args(&format!("echo {raw}")),
            &[],
        )
        .await;
        assert!(out.has_output);
        assert_eq!(
            out.output.trim(),
            raw,
            "the check's output must reach the automation verbatim"
        );
    }

    /// A run stopped by its ceiling is marked as such — the automation's verdict on an unfinished
    /// check, not another way of failing. The ceiling is passed in, so the stop is reachable in
    /// milliseconds.
    #[cfg(unix)]
    #[tokio::test]
    async fn run_program_outcome_marks_a_run_stopped_by_its_ceiling() {
        let tmp = TempDir::new().expect("tempdir");
        let ws = crate::workspace::test_ws(tmp.path());

        let out = run_program_outcome_within(
            ws.as_path(),
            Path::new("/bin/sh"),
            &sh_args("echo started; sleep 30"),
            &[],
            Duration::from_secs(1),
        )
        .await;
        assert!(
            out.timed_out(),
            "the stop must be visible to the automation"
        );
        assert!(!out.success);
        assert_eq!(out.detail, "timed out after 1s");
        assert!(
            out.output.contains("started"),
            "partial output is still carried: {}",
            out.output
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_flooded_stream_keeps_the_end_it_ended_with() {
        let tmp = TempDir::new().expect("tempdir");
        let ws = crate::workspace::test_ws(tmp.path());

        let out = run_program_outcome(
            ws.as_path(),
            Path::new("/bin/sh"),
            &sh_args("head -c 1048576 /dev/zero | tr '\\0' x; echo; echo the verdict"),
            &[],
        )
        .await;
        assert!(
            out.output.len() > SHELL_PIPE_READ_CAP,
            "the head is kept and the end follows it: {}",
            out.output.len()
        );
        assert!(
            out.output.trim_end().ends_with("the verdict"),
            "the last line is what the head had to drop"
        );
        assert!(
            out.output.contains(TRUNCATED_MIDDLE),
            "the gap is marked: {}",
            &out.output[out.output.len() - 200..]
        );
    }

    #[cfg(unix)]
    fn sh_args(script: &str) -> Vec<String> {
        vec!["-c".to_string(), script.to_string()]
    }

    /// The unfiltered reading is the command's own output: every captured line, in order, and no
    /// exit-status note.
    #[cfg(unix)]
    #[tokio::test]
    async fn unfiltered_output_is_the_commands_own_capture() {
        let tmp = TempDir::new().expect("tempdir");
        let ws = test_ws(tmp.path());
        std::fs::write(
            tmp.path().join("noisy.sh"),
            "for i in $(seq 1 800); do echo \"checking item $i of the suite\"; done\n\
             echo '---- test_add stdout ----'\n\
             echo \"thread 'test_add' panicked at src/lib.rs:10:5:\"\n\
             for i in $(seq 1 400); do echo \"cleanup note $i\"; done\n\
             exit 101\n",
        )
        .expect("write the script");
        let (output, code) = ShellTool::new(ShellMode::Full)
            .unfiltered()
            .execute_with_status(&ws, json!({"command": "sh noisy.sh"}))
            .await
            .expect("the command runs");
        assert_eq!(code, Some(101));
        for needle in [
            "checking item 1 of the suite",
            "checking item 800 of the suite",
            "---- test_add stdout ----",
            "thread 'test_add' panicked at src/lib.rs:10:5:",
            "cleanup note 400",
        ] {
            assert!(output.contains(needle), "the capture lacks {needle:?}");
        }
        assert!(
            !output.contains("[exit status:"),
            "the caller reads the status from the tuple: {output}"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn an_unfiltered_timeout_carries_the_failure_excerpt() {
        let tmp = TempDir::new().expect("tempdir");
        let ws = test_ws(tmp.path());
        std::fs::write(
            tmp.path().join("slow.sh"),
            "echo 'error: the build is broken at src/lib.rs:10:5'\n\
             for i in $(seq 1 200); do echo \"noise noise noise noise noise $i\"; done\n\
             sleep 30\n",
        )
        .expect("write the script");
        let message = ShellTool::new(ShellMode::Full)
            .unfiltered()
            .execute_with_status(&ws, json!({"command": "sh slow.sh", "timeout_secs": 1}))
            .await
            .expect_err("a timeout is a tool error")
            .to_string();
        assert!(
            message.contains("error: the build is broken"),
            "the excerpt names the failure: {message}"
        );
    }

    /// Run `shell_tool.execute(...)` inside the agent tool-batch context with a background-session
    /// registry, so the background/stop arguments resolve.
    async fn execute_with_bg_registry(
        shell_tool: &ShellTool,
        ws: &crate::Workspace,
        args: serde_json::Value,
        sessions: &std::sync::Arc<crate::tools::shell::BackgroundSessions>,
    ) -> anyhow::Result<String> {
        crate::agent::CURRENT_TOOL_BACKGROUND_SESSIONS
            .scope(Some(sessions.clone()), async {
                shell_tool.execute(ws, args).await
            })
            .await
    }

    #[tokio::test]
    async fn background_launch_via_tool_registers_session_and_read_tool_reads_output() {
        let tmp = TempDir::new().expect("tempdir");
        let ws = test_ws(tmp.path());
        let sessions = BackgroundSessions::with_short_probe();

        let output = execute_with_bg_registry(
            &ShellTool::new(ShellMode::Full),
            &ws,
            json!({"command": "echo bg-via-tool", "background": true}),
            &sessions,
        )
        .await
        .expect("background launch succeeds");

        let path_line = output
            .lines()
            .find(|l| l.starts_with("output file:"))
            .expect("launch message must name the output file");
        let path = PathBuf::from(path_line.trim_start_matches("output file:").trim());
        assert!(
            bg::is_output_file(&path),
            "the launch message must name the product's own output file: {path:?}"
        );

        assert!(sessions.contains(&path), "session must be registered");

        let content = crate::tools::ReadTool::general()
            .execute(&ws, json!({"path": path.to_string_lossy().to_string()}))
            .await
            .expect("read tool must read the bg output file");
        assert!(
            content.contains("bg-via-tool"),
            "raw output must be in the file: {content}"
        );

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !sessions.is_finished(&path) && std::time::Instant::now() < deadline {
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        }
        assert!(sessions.is_finished(&path), "session should finish");
        let content = std::fs::read_to_string(&path).expect("bg output file readable");
        assert!(
            content.contains("[exit status: 0]"),
            "annotation must be appended: {content}"
        );
    }

    #[tokio::test]
    async fn background_stop_via_tool() {
        let tmp = TempDir::new().expect("tempdir");
        let ws = test_ws(tmp.path());
        let sessions = std::sync::Arc::new(BackgroundSessions::with_timings(bg::Timings {
            launch_probe: Duration::from_millis(50),
            stop_grace: Duration::ZERO,
        }));
        let tool = ShellTool::new(ShellMode::Full);

        let launch_out = execute_with_bg_registry(
            &tool,
            &ws,
            json!({"command": "sleep 30", "background": true}),
            &sessions,
        )
        .await
        .expect("launch");
        let path = launch_out
            .lines()
            .find(|l| l.starts_with("output file:"))
            .expect("output file line")
            .trim_start_matches("output file:")
            .trim();

        let stop_out = execute_with_bg_registry(&tool, &ws, json!({"stop": path}), &sessions)
            .await
            .expect("stop succeeds");
        assert!(
            stop_out.contains("Background session stopped"),
            "stop message: {stop_out}"
        );
        assert!(
            sessions.is_finished(Path::new(path)),
            "stopped session must be finished"
        );
    }

    #[tokio::test]
    async fn background_unavailable_without_agent_context() {
        // No task-local registry: background mode must fail loudly instead of leaking a process.
        let tmp = TempDir::new().expect("tempdir");
        let err = ShellTool::new(ShellMode::Full)
            .execute(
                &test_ws(tmp.path()),
                json!({"command": "sleep 30", "background": true}),
            )
            .await
            .expect_err("background without an agent registry must error");
        assert!(
            err.to_string().contains("not available in this context"),
            "error message: {err}"
        );
    }

    /// A run that can only end by being stopped: `sh` backgrounds a long sleep (which inherits its
    /// process group) and waits, writing the sleep's pid to `grandchild.pid` in `dir`.
    #[cfg(unix)]
    fn run_with_backgrounded_sleep(dir: &TempDir) -> (std::path::PathBuf, tokio::process::Command) {
        let pid_path = dir.path().join("grandchild.pid");
        let cmd_str = format!(
            "sleep 999 & echo $! > {}; wait",
            pid_path.to_str().expect("valid utf-8 path")
        );
        (pid_path, build_shell_command(&cmd_str, dir.path()))
    }

    #[cfg(unix)]
    fn stopped_grandchild(pid_path: &std::path::Path) -> i32 {
        std::fs::read_to_string(pid_path)
            .expect("grandchild PID file must exist — grandchild was launched")
            .trim()
            .parse()
            .expect("valid PID from file")
    }

    /// A run whose tree outgrows the memory ceiling is ended like a stop and reported as a memory
    /// failure, never as a timeout. The memory lives in a backgrounded *subshell*, so the sample
    /// must reach a descendant.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_run_over_the_memory_ceiling_is_killed_and_reported() {
        /// Ceiling: small enough that the command below crosses it before the machine's 80%.
        const CEILING: u64 = 16 * 1024 * 1024;
        /// Subshell payload: 64 MiB, four times the ceiling; `x`, not NUL, which the shell drops.
        const PAYLOAD: usize = 64 * 1024 * 1024;

        let dir = TempDir::new().expect("tempdir");
        let mut cmd = build_shell_command(
            &format!("(x=$(yes x | head -c {PAYLOAD}); sleep 30) & wait"),
            dir.path(),
        );

        let result = run_command_with_timeout(
            &mut cmd,
            Some(Duration::from_secs(30)),
            DrainWindows::with_drain(Duration::from_secs(5)),
            Some(CEILING),
            RunOwner::Agent,
            LeftoverPolicy::Command,
            None,
        )
        .await;

        let ShellRunResult::MemoryExceeded {
            used,
            limit,
            elapsed,
            ..
        } = result
        else {
            panic!("expected MemoryExceeded, got {result:?}");
        };
        assert_eq!(limit, CEILING);
        assert!(
            used > limit,
            "the sample that tripped the watchdog must exceed the ceiling: {used} > {limit}"
        );
        assert!(
            elapsed < Duration::from_secs(20),
            "the watchdog must not wait out the command: {elapsed:?}"
        );

        let msg = format_memory_error("test", elapsed, used, limit, None, "");
        assert!(
            msg.starts_with("Shell command terminated: exceeded memory limit (used ~"),
            "msg: {msg}"
        );
        assert!(msg.contains("\ncommand: test"), "msg: {msg}");
        assert!(msg.contains("\nelapsed: "), "msg: {msg}");
        assert!(msg.contains("\nmemory_limit: "), "msg: {msg}");
        assert!(
            msg.contains("\nreason: command was killed after exceeding the memory limit"),
            "msg: {msg}"
        );
        assert!(!msg.contains("timed out"), "msg: {msg}");
    }

    /// A stop ends the command's whole tree, not only its direct child: a backgrounded grandchild
    /// dies with it.
    #[cfg(unix)]
    #[tokio::test]
    async fn timeout_kills_the_command_process_tree() {
        let dir = TempDir::new().expect("tempdir");
        let (pid_path, mut cmd) = run_with_backgrounded_sleep(&dir);

        let result = run_command_with_timeout(
            &mut cmd,
            Some(Duration::from_millis(500)),
            DrainWindows::with_drain(Duration::from_secs(5)),
            mem::default_limit(),
            RunOwner::Agent,
            LeftoverPolicy::Command,
            None,
        )
        .await;
        assert!(
            matches!(result, ShellRunResult::TimedOut { .. }),
            "expected TimedOut, got {result:?}"
        );

        wait_for_death(stopped_grandchild(&pid_path)).await;
    }

    /// A run torn down (its future dropped — an abandoned call, a force-cancelled drain) takes its
    /// whole process tree with it: the kill-on-drop guard fires.
    #[cfg(unix)]
    #[tokio::test]
    async fn dropping_the_run_kills_the_command_process_tree() {
        let dir = TempDir::new().expect("tempdir");
        let (pid_path, mut cmd) = run_with_backgrounded_sleep(&dir);

        let dropped = tokio::time::timeout(
            Duration::from_millis(300),
            run_command_with_timeout(
                &mut cmd,
                Some(Duration::from_secs(30)),
                DrainWindows::with_drain(Duration::from_secs(5)),
                mem::default_limit(),
                RunOwner::Agent,
                LeftoverPolicy::Command,
                None,
            ),
        )
        .await;
        assert!(
            dropped.is_err(),
            "the run must still be live when it is dropped"
        );

        wait_for_death(stopped_grandchild(&pid_path)).await;
    }

    /// A leftover holding the output pipes open past the drain bound is stopped with everything the
    /// run started: the call is a plain completed command.
    #[cfg(unix)]
    #[tokio::test]
    async fn output_drain_stops_the_leftover_it_detects() {
        let dir = TempDir::new().expect("tempdir");
        let pid_path = dir.path().join("bg.pid");
        let pid_path_str = pid_path.to_str().expect("valid utf-8 path");

        let cmd_str = format!("echo before-drain; sleep 5 & echo $! > {pid_path_str}");
        let mut cmd = build_shell_command(&cmd_str, dir.path());

        let result = run_command_with_timeout(
            &mut cmd,
            Some(Duration::from_secs(30)),
            DrainWindows::with_drain(Duration::from_millis(150)),
            mem::default_limit(),
            RunOwner::Agent,
            LeftoverPolicy::Command,
            None,
        )
        .await;
        let ShellRunResult::Completed {
            stdout,
            status,
            elapsed,
            ..
        } = result
        else {
            panic!("expected Completed, got {result:?}");
        };
        let out = String::from_utf8_lossy(&stdout);
        assert!(out.contains("before-drain"), "partial stdout: {out}");
        assert_eq!(status.code(), Some(0), "the command's own status");
        assert!(
            elapsed < Duration::from_secs(5),
            "the run must return within the bound: {elapsed:?}"
        );

        let pid_content = std::fs::read_to_string(&pid_path)
            .expect("grandchild PID file must exist — grandchild was launched");
        let pid: i32 = pid_content.trim().parse().expect("valid PID from file");
        wait_for_death(pid).await;
    }

    /// A leftover holding only ONE pipe (stdout EOFs, stderr hangs) still reports the completed
    /// side and the command's own status. Which arm the stop lands in depends on a wall-clock race,
    /// so the assertions are on what the run reports, never on that arm.
    #[cfg(unix)]
    #[tokio::test]
    async fn output_drain_keeps_the_completed_side_of_a_stopped_leftover() {
        let dir = TempDir::new().expect("tempdir");
        let pid_path = dir.path().join("bg.pid");
        let pid_path_str = pid_path.to_str().expect("valid utf-8 path");
        let mut cmd = build_shell_command(
            &format!("echo out; sleep 5 >/dev/null & echo $! > {pid_path_str}"),
            dir.path(),
        );
        let result = run_command_with_timeout(
            &mut cmd,
            Some(Duration::from_secs(30)),
            DrainWindows::with_drain(Duration::from_millis(150)),
            mem::default_limit(),
            RunOwner::Agent,
            LeftoverPolicy::Command,
            None,
        )
        .await;
        let (stdout, status, elapsed) = match result {
            ShellRunResult::Completed {
                stdout,
                status,
                elapsed,
                ..
            }
            | ShellRunResult::ExitedWithLeftovers {
                stdout,
                status,
                elapsed,
                ..
            } => (stdout, status, elapsed),
            other => panic!("a stopped leftover must report the command's own run, got {other:?}"),
        };
        assert_eq!(status.code(), Some(0));
        assert!(
            String::from_utf8_lossy(&stdout).contains("out"),
            "completed stdout side must be preserved: {stdout:?}"
        );
        assert!(
            elapsed < Duration::from_secs(5),
            "the run must not wait for the leftover: {elapsed:?}"
        );
        let pid: i32 = std::fs::read_to_string(&pid_path)
            .expect("the leftover's PID file must exist — it was launched")
            .trim()
            .parse()
            .expect("valid PID from file");
        wait_for_death(pid).await;
    }

    /// The [`LeftoverPolicy::Program`] path ends the run's tree at the drain bound: the holder is
    /// killed, and the result carries the output collected up to it and the status the run had
    /// already produced.
    #[cfg(unix)]
    #[tokio::test]
    async fn the_end_policy_kills_the_leftover_holder() {
        let dir = TempDir::new().expect("tempdir");
        let pid_path = dir.path().join("bg.pid");
        let pid_path_str = pid_path.to_str().expect("valid utf-8 path");
        let cmd_str = format!("echo before-end; sleep 5 & echo $! > {pid_path_str}");
        let mut cmd = build_shell_command(&cmd_str, dir.path());

        let result = run_command_with_timeout(
            &mut cmd,
            Some(Duration::from_secs(30)),
            DrainWindows::with_drain(Duration::from_millis(150)),
            mem::default_limit(),
            RunOwner::Agent,
            LeftoverPolicy::Program,
            None,
        )
        .await;
        let ShellRunResult::EndedWithLeftovers { stdout, status, .. } = result else {
            panic!("expected EndedWithLeftovers, got {result:?}");
        };
        assert!(
            status.success(),
            "the command's own exit status is the run's verdict: {status:?}"
        );
        assert!(
            String::from_utf8_lossy(&stdout).contains("before-end"),
            "the output collected up to the bound is the run's to report: {stdout:?}"
        );

        let pid_content = std::fs::read_to_string(&pid_path)
            .expect("grandchild PID file must exist — grandchild was launched");
        let pid: i32 = pid_content.trim().parse().expect("valid PID from file");
        wait_for_death(pid).await;
    }

    /// A finished run whose leftover held its pipes is judged by its own exit status in both
    /// shapers: the program outcome automations read and the annotated answer a custom tool reads.
    #[cfg(unix)]
    #[test]
    fn a_finished_run_is_judged_by_its_own_status_whatever_held_the_pipes() {
        use std::os::unix::process::ExitStatusExt;

        let drained = |code: i32| ShellRunResult::EndedWithLeftovers {
            stdout: b"the report\n".to_vec(),
            stderr: Vec::new(),
            status: std::process::ExitStatus::from_raw(code << 8),
            elapsed: Duration::from_secs(1),
        };

        let clean = program_outcome_from(drained(0), None);
        assert!(
            clean.success,
            "a run whose own process exited clean is not a failure"
        );
        assert_eq!(
            clean.stop, None,
            "the product stopped nothing: the run exited on its own"
        );
        assert_eq!(clean.output, "the report\n");

        let failed = program_outcome_from(drained(3), None);
        assert!(!failed.success);
        assert_eq!(failed.detail, "exit status 3");
        assert_eq!(failed.stop, None);

        assert_eq!(
            annotate_run(drained(0), "the test program", None).unwrap(),
            "the report\n"
        );
        let noted = annotate_run(drained(3), "the test program", None).unwrap();
        assert!(noted.starts_with("the report"), "got: {noted}");
        assert!(noted.contains("[exit status: 3]"), "got: {noted}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_command_whose_leftover_was_stopped_is_a_plain_success() {
        let tmp = TempDir::new().expect("tempdir");
        let ws = test_ws(tmp.path());

        let (output, code) = ShellTool::new(ShellMode::Full)
            .with_windows(short_leftover_windows())
            .execute_with_status(&ws, json!({"command": "echo out; sleep 5 &"}))
            .await
            .expect("a completed command is not a tool error");

        assert_eq!(code, Some(0), "the command's own status: {output}");
        assert!(output.contains("out"), "output: {output}");
        assert!(
            !output.contains("[leftover process]"),
            "a stopped leftover is not reported: {output}"
        );
        assert!(
            !output.contains("drain"),
            "never the drain error on a finished command: {output}"
        );
    }

    /// The residual case end to end: a leftover that left the run's tree survives the stop, so the
    /// call keeps its note plus the command's own status and output.
    #[cfg(target_os = "macos")]
    #[tokio::test]
    async fn a_leftover_that_escaped_the_tree_keeps_the_note() {
        let tmp = TempDir::new().expect("tempdir");
        let ws = test_ws(tmp.path());
        let pid_path = tmp.path().join("leftover.pid");

        let result = ShellTool::new(ShellMode::Full)
            .with_windows(short_leftover_windows())
            .execute_with_status(
                &ws,
                json!({"command": format!(
                    "set -m; echo out; sleep 30 & echo $! > {}",
                    pid_path.display()
                )}),
            )
            .await;

        let pid = std::fs::read_to_string(&pid_path)
            .ok()
            .and_then(|pid| pid.trim().parse::<i32>().ok());
        if let Some(pid) = pid {
            // SAFETY: an unconditional kill of the pid the run reported.
            unsafe { libc::kill(pid, libc::SIGKILL) };
            wait_for_death(pid).await;
        }
        assert!(pid.is_some(), "the run must have written the escapee's pid");

        let (output, code) = result.expect("a completed command is not a tool error");
        assert_eq!(code, Some(0), "the command's own status: {output}");
        assert!(output.contains("out"), "output: {output}");
        assert!(
            output.contains("[leftover process]"),
            "a leftover that survived the stop is still reported: {output}"
        );
    }

    /// A stop that took is not an incident: only the residual case writes the durable warning row,
    /// so a stopped leftover leaves the log store as it found it.
    #[cfg(unix)]
    #[serial_test::serial(provider)] // the telemetry store seam is process-global
    #[tokio::test]
    async fn a_stopped_leftover_writes_no_warning_row() {
        let (store, _store_tmp) = crate::open_test_store!(crate::logs::LogStore, "log");
        let _seam = crate::util::test::install_test_log_store(store.clone());
        crate::logs::record_stray_event(&crate::logs::StrayEvent {
            source: crate::logs::STRAY_SOURCE_SHELL,
            message: "seam probe",
            recipe: "",
            scope: "",
            session: "",
            workspace: "seam-probe",
            duration_ms: None,
        });
        crate::telemetry::drain_for_test().await;
        assert_eq!(
            stray_rows(&store, "seam-probe").await,
            1,
            "the seam records a shell row"
        );

        let tmp = TempDir::new().expect("tempdir");
        let ws = test_ws(tmp.path());
        ShellTool::new(ShellMode::Full)
            .with_windows(short_leftover_windows())
            .execute_with_status(&ws, json!({"command": "echo out; sleep 5 &"}))
            .await
            .expect("a completed command is not a tool error");

        crate::telemetry::drain_for_test().await;
        assert_eq!(
            stray_rows(&store, &ws.name).await,
            0,
            "a stopped leftover is not an incident"
        );
    }

    #[cfg(unix)]
    async fn stray_rows(store: &crate::logs::LogStore, workspace: &str) -> i64 {
        store
            .conn
            .query_row(
                "SELECT COUNT(*) FROM logs WHERE target = ?1 AND workspace = ?2",
                crate::db::params![crate::logs::STRAY_SOURCE_SHELL, workspace],
                |row| row.get::<i64>(0),
            )
            .await
            .expect("count the leftover rows")
    }

    /// A stop is judged by the channel closing, not by the containment: a pipe reaching EOF within
    /// the grace is a stop that took, one still held is the residual case.
    #[tokio::test]
    async fn a_stop_takes_only_when_the_channel_closes() {
        let grace = Duration::from_millis(250);
        let cancel = tokio_util::sync::CancellationToken::new();

        let mut closed = Readers::default();
        let (pipe, mut write_end) = tokio::io::duplex(64);
        closed.push(
            Captured::Stdout,
            pipe,
            CaptureBudget::new(SHELL_PIPE_READ_CAP),
            cancel.clone(),
        );
        tokio::spawn(async move {
            use tokio::io::AsyncWriteExt as _;
            let _ = write_end.write_all(b"late").await;
            tokio::time::sleep(Duration::from_millis(50)).await;
        });
        assert!(
            stop_leftover(Tree::new(RunOwner::Agent), &mut closed, grace).await,
            "a channel that closed is a stop"
        );

        let mut held = Readers::default();
        let (pipe, _write_end) = tokio::io::duplex(64);
        held.push(
            Captured::Stdout,
            pipe,
            CaptureBudget::new(SHELL_PIPE_READ_CAP),
            cancel,
        );
        assert!(
            !stop_leftover(Tree::new(RunOwner::Agent), &mut held, grace).await,
            "a channel nothing closed is the residual case"
        );
    }

    /// The reduced fallback `PATH` covers the directories a developer expects (`~/.cargo/bin`,
    /// `~/.npm-global/bin`, Homebrew on macOS) and honors `$CARGO_HOME`.
    #[test]
    fn resolved_shell_path_covers_tool_dirs() {
        #[cfg(unix)]
        {
            let path = resolved_shell_path();
            assert!(
                path.contains(".npm-global/bin"),
                "PATH should include ~/.npm-global/bin for globally installed npm tools: {path}"
            );
            assert!(
                path.contains(".cargo/bin"),
                "PATH should include ~/.cargo/bin: {path}"
            );
            assert!(
                path.contains(".local/bin"),
                "PATH should include the per-user programs directory ~/.local/bin, where the product installs itself: {path}"
            );
            let cargo = path
                .find(".cargo/bin")
                .expect("the cargo bin directory is in PATH");
            let system = path
                .find("/usr/bin")
                .expect("the system baseline is in PATH");
            assert!(
                cargo < system,
                "the tool directories must precede the system baseline: {path}"
            );
            {
                let _guard = set_env_var("CARGO_HOME", Some("/custom/cargo"));
                let path = resolved_shell_path();
                assert!(
                    path.contains("/custom/cargo/bin"),
                    "PATH should include $CARGO_HOME/bin when CARGO_HOME is set: {path}"
                );
                assert!(
                    path.contains(".cargo/bin"),
                    "PATH should still include ~/.cargo/bin when CARGO_HOME is set (belt-and-suspenders): {path}"
                );
            }
            if let Some(dirs) = UserDirs::new() {
                let default_cargo_home = dirs
                    .home_dir()
                    .join(".cargo")
                    .to_string_lossy()
                    .into_owned();
                let _guard = set_env_var("CARGO_HOME", Some(&default_cargo_home));
                let path = resolved_shell_path();
                let count = path
                    .split(':')
                    .filter(|part| *part == format!("{default_cargo_home}/bin"))
                    .count();
                assert_eq!(
                    count, 1,
                    "$CARGO_HOME/bin and ~/.cargo/bin should deduplicate when they point to the same directory: {path}"
                );
            }
        }
        #[cfg(target_os = "macos")]
        {
            let path = resolved_shell_path();
            assert!(
                path.contains("/opt/homebrew/bin"),
                "PATH should include Homebrew bin on macOS: {path}"
            );
        }
    }

    #[test]
    fn truncate_head_tail_triggers_sandwich_large_output() {
        let p = Profile::new("test").head(2).tail(2);
        let lines: Vec<String> = (0..100)
            .map(|i| {
                format!(
                    "line {i} aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
                )
            })
            .collect();
        let output = lines.join("\n");
        assert!(
            output.len() > TOOL_OUTPUT_BUDGET_BYTES,
            "test output must exceed threshold (got {} bytes)",
            output.len()
        );

        let (result, pre) = apply_line_truncation(&output, &p);
        assert!(pre.is_some(), "should capture pre-truncation output");
        assert!(
            result.contains("... (96 lines omitted)"),
            "should have omission marker"
        );
        assert!(
            result.starts_with("line 0 aaaaaaaa"),
            "should start with head"
        );
        assert!(
            result.ends_with("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
            "should end with tail"
        );
        let p2 = Profile::new("test").head(2).tail(2).max(100);
        let (result2, pre2) = apply_line_truncation(&output, &p2);
        assert!(pre2.is_some(), "should capture pre-truncation output");
        assert!(
            result2.contains("... (96 lines omitted)"),
            "should have sandwich omission marker"
        );
        assert!(
            !result2.contains("lines truncated"),
            "sandwich should not be additionally truncated when head+tail+1 <= max"
        );
    }

    /// An engine failure must be recognised from a completed run, and on Windows from the refusal
    /// marker alone: a pipeline tail masks the sentinel code.
    #[test]
    fn engine_failure_covers_the_masked_windows_sentinel() {
        let marker = grep_engine::ENGINE_REFUSAL_MARKER;
        let reason = "grep: engine: working directory diverged from the analyzed command";
        let masked = format!("{marker}\n{reason}\n");

        let Some(EngineFailure::Refused(cause)) =
            engine_failure(Some(0), masked.as_bytes(), ShellPlatform::Windows)
        else {
            panic!("the marker refuses the Windows call");
        };
        assert!(cause.contains("diverged"), "{cause}");
        assert!(
            !cause.contains(marker),
            "the marker is not agent-facing: {cause}"
        );
        assert!(
            engine_failure(Some(0), masked.as_bytes(), ShellPlatform::Unix).is_none(),
            "unix re-runs the original command instead of refusing"
        );

        let echoed = format!("f.txt:{marker}\n");
        assert!(
            engine_failure(Some(0), echoed.as_bytes(), ShellPlatform::Windows).is_none(),
            "a matched line carrying the token is not a refusal: {echoed:?}"
        );

        let noisy = format!("f.txt: a line mentioning {reason}\n{marker}\nengine detail\n");
        assert!(
            matches!(
                engine_failure(Some(0), noisy.as_bytes(), ShellPlatform::Windows),
                Some(EngineFailure::Refused(cause)) if cause == "engine detail"
            ),
            "the marker's own detail line is the cause"
        );

        assert!(matches!(
            engine_failure(
                Some(grep_engine::ENGINE_FAILED_EXIT),
                reason.as_bytes(),
                ShellPlatform::Unix
            ),
            Some(EngineFailure::ReRun)
        ));
        let bare = engine_failure(
            Some(0),
            format!("{marker}\n").as_bytes(),
            ShellPlatform::Windows,
        );
        let Some(EngineFailure::Refused(bare)) = bare else {
            panic!("a marker alone is a refusal");
        };
        assert!(bare.contains("could not serve"), "{bare}");

        assert!(matches!(
            engine_failure(
                Some(1),
                grep_engine::STALE_BINARY_LOCK_MSG.as_bytes(),
                ShellPlatform::Unix
            ),
            Some(EngineFailure::ReRun)
        ));
        assert!(matches!(
            engine_failure(
                Some(1),
                grep_engine::STALE_BINARY_LOCK_MSG.as_bytes(),
                ShellPlatform::Windows
            ),
            Some(EngineFailure::Refused(cause)) if cause.contains(grep_engine::STALE_BINARY_LOCK_MSG)
        ));
        // The lock message is the cause wherever it sits in the stream, not the first line: a
        // launch that meets the lock files its durable record first, so the boot channel's pointer
        // line precedes it.
        let recorded = format!(
            "start-up failure recorded in C:\\Users\\owner\\.mahbot\\trace.log\n\
             Error: {} (the instance lock is held)\n",
            grep_engine::STALE_BINARY_LOCK_MSG
        );
        assert!(
            matches!(
                engine_failure(Some(1), recorded.as_bytes(), ShellPlatform::Windows),
                Some(EngineFailure::Refused(cause)) if cause.contains(grep_engine::STALE_BINARY_LOCK_MSG)
            ),
            "the lock line is the cause, not the pointer line before it: {recorded:?}"
        );
        // A served run is not a refusal: exit 0/1 with no engine complaint.
        for code in [0, 1] {
            assert!(engine_failure(Some(code), b"", ShellPlatform::Windows).is_none());
        }
    }

    /// macOS only, the platform [`program_command`] acts on: the resolution it performs and the
    /// non-forking start it buys.
    #[cfg(target_os = "macos")]
    mod program_command_tests {
        use super::*;
        use std::os::unix::fs::PermissionsExt;
        use std::path::PathBuf;
        use tempfile::TempDir;

        /// An executable program named `name` under `dir`: a copy of a real Mach-O binary, the only
        /// kind of file [`program_command`] names by its path — so the fixture is one the kernel
        /// starts directly, and its permissions can be narrowed where a case needs that.
        fn program(dir: &Path, name: &str) -> PathBuf {
            let path = dir.join(name);
            std::fs::copy("/bin/echo", &path).expect("copy a real program");
            path
        }

        /// `value` as the single-`PATH` search list a spawn would be handed.
        fn search_path(value: &str) -> Vec<(OsString, OsString)> {
            vec![(OsString::from("PATH"), OsString::from(value))]
        }

        /// The bare word is resolved by the search list's own rules — the first entry naming a
        /// program this user may start, the default list where the environment carries none — and
        /// every file the kernel does not start by itself keeps the bare name. A name carrying a
        /// separator is the caller's own program.
        #[test]
        #[expect(clippy::too_many_lines)] // one straight-line case per resolution rule, each with its own fixture
        fn a_bare_name_is_the_program_its_own_search_list_names() {
            let root = TempDir::new().expect("tempdir");
            let prog = program(root.path(), "prog");
            let search = root.path().to_string_lossy().into_owned();
            let cmd = program_command("prog", &search_path(&search), Some(root.path()));
            assert_eq!(
                cmd.get_program(),
                prog.as_os_str(),
                "the search list finds the program"
            );

            // An empty entry stands for the commands directory, which the caller passes as the
            // child's own working directory.
            let root = TempDir::new().expect("tempdir");
            let prog = program(root.path(), "prog");
            let cmd = program_command("prog", &search_path(""), Some(root.path()));
            assert_eq!(
                cmd.get_program(),
                prog.as_os_str(),
                "an empty entry resolves against the commands directory"
            );

            let root = TempDir::new().expect("tempdir");
            let cmd = program_command("true", &[], Some(root.path()));
            assert_eq!(
                cmd.get_program(),
                Path::new("/usr/bin/true").as_os_str(),
                "an environment with no PATH gets the default search path"
            );

            // A directory named like the program and a file without its execute bits are passed
            // over; the program under the last entry is the one named.
            let root = TempDir::new().expect("tempdir");
            std::fs::create_dir_all(root.path().join("as-dir").join("prog"))
                .expect("directory named like the program");
            let no_exec = root.path().join("no-exec");
            std::fs::create_dir(&no_exec).expect("tempdir");
            std::fs::write(no_exec.join("prog"), "#!/bin/sh\n").expect("non-executable fixture");
            std::fs::create_dir(root.path().join("good")).expect("tempdir");
            let good = program(&root.path().join("good"), "prog");
            let search = std::env::join_paths([
                root.path().join("as-dir"),
                root.path().join("no-exec"),
                root.path().join("good"),
            ])
            .expect("join the search list");
            let cmd = program_command(
                "prog",
                &search_path(&search.to_string_lossy()),
                Some(root.path()),
            );
            assert_eq!(
                cmd.get_program(),
                good.as_os_str(),
                "a directory and a non-executable file are skipped"
            );

            // `execvp` asks whether *this* user may execute the file, not whether the mode's
            // execute bits are set: someone else's executable is passed over and the search goes
            // on, while root may start it and stops at the first entry.
            let root = TempDir::new().expect("tempdir");
            let not_ours = root.path().join("not-ours");
            std::fs::create_dir(&not_ours).expect("tempdir");
            let foreign = program(&not_ours, "prog");
            std::fs::set_permissions(&foreign, std::fs::Permissions::from_mode(0o001))
                .expect("executable for someone else only");
            let good_dir = root.path().join("good");
            std::fs::create_dir(&good_dir).expect("tempdir");
            let good = program(&good_dir, "prog");
            let search = std::env::join_paths([not_ours.as_path(), good_dir.as_path()])
                .expect("join the search list");
            let cmd = program_command(
                "prog",
                &search_path(&search.to_string_lossy()),
                Some(root.path()),
            );
            let expected = if unsafe { libc::geteuid() } == 0 {
                foreign
            } else {
                good
            };
            assert_eq!(
                cmd.get_program(),
                expected.as_os_str(),
                "a file only someone else may execute is not the program"
            );

            let root = TempDir::new().expect("tempdir");
            let search = root.path().to_string_lossy().into_owned();
            let cmd = program_command("prog", &search_path(&search), Some(root.path()));
            assert_eq!(
                cmd.get_program(),
                Path::new("prog").as_os_str(),
                "nothing resolving leaves the bare name"
            );

            // An executable the kernel cannot start: `execvp` re-runs it under `/bin/sh`, so it is
            // not a program this path may name.
            let root = TempDir::new().expect("tempdir");
            let empty = root.path().join("prog");
            std::fs::write(&empty, "").expect("write an empty fixture");
            std::fs::set_permissions(&empty, std::fs::Permissions::from_mode(0o755))
                .expect("make the fixture executable");
            let search = root.path().to_string_lossy().into_owned();
            let cmd = program_command("prog", &search_path(&search), Some(root.path()));
            assert_eq!(
                cmd.get_program(),
                Path::new("prog").as_os_str(),
                "an executable the kernel cannot start keeps the bare name"
            );

            // A script with a valid interpreter line is exactly what the naming rule leaves to the
            // forking start.
            let root = TempDir::new().expect("tempdir");
            let script = root.path().join("prog");
            std::fs::write(&script, "#!/bin/sh\nprintf '%s' \"$0\"\n").expect("write fixture");
            std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))
                .expect("make the fixture executable");
            let search = root.path().to_string_lossy().into_owned();
            let cmd = program_command("prog", &search_path(&search), Some(root.path()));
            assert_eq!(
                cmd.get_program(),
                Path::new("prog").as_os_str(),
                "a script keeps the bare name"
            );

            let root = TempDir::new().expect("tempdir");
            let prog = program(root.path(), "prog");
            let search = root.path().to_string_lossy().into_owned();
            let asked = prog.to_string_lossy().into_owned();
            let cmd = program_command(&asked, &search_path(&search), Some(root.path()));
            assert_eq!(
                cmd.get_program(),
                prog.as_os_str(),
                "a name carrying its own separator is the caller's program"
            );
        }

        /// The actual regression guard, and the one thing `Command`'s own getters cannot show:
        /// `argv[0]`. A shell script cannot say — the kernel hands its interpreter the script's own
        /// path as that — so the product's own shell start prints what it was called: named by an
        /// absolute path, and still bare `sh`.
        #[tokio::test]
        async fn build_shell_command_names_sh_by_path_without_changing_its_argv0() {
            let dir = TempDir::new().expect("tempdir");
            let mut cmd = build_shell_command("printf '%s' \"$0\"", dir.path());

            let program = cmd.as_std().get_program().to_owned();
            assert!(
                Path::new(&program).is_absolute(),
                "the interpreter is still named bare: {program:?}"
            );
            let ran = cmd.output().await.expect("the interpreter runs");
            assert_eq!(ran.stdout, b"sh");
        }
    }
}
