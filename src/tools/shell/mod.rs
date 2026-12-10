//! The shell tool: a command string run by the platform's shell, its output captured, its process
//! tree contained, its bounds enforced.
//!
//! Two modes ([`ShellMode`]) share everything below: `Full` is an agent's own shell, `ReadOnly`
//! lets through what the guard ([`readonly`]) allows; the background session ([`bg`]) is how a
//! `Full` agent starts a command meant to outlive the call.
//!
//! What decides a call: the command's own EXIT STATUS, never the fate of the pipe readers. Two
//! bounds frame its output — the per-stream capture ([`SHELL_PIPE_READ_CAP`] head,
//! [`SHELL_PIPE_TAIL_CAP`] end) and the post-exit drain ([`DEFAULT_OUTPUT_DRAIN_TIMEOUT_SECS`]) —
//! and neither turns a finished command into an error.
//!
//! A leftover can keep a capture pipe open past the drain bound, so EOF never arrives. It is
//! abandoned work: the run's whole tree is ended the moment it is detected ([`stop_leftover`]) and
//! the call keeps the command's own result. Only a stop that does not take is reported — the
//! residual case, where the channel is RETAINED on our side (past the retained-channel cap that
//! guarantee ends, [`crate::util::leftover_channels`]) and named with how to stop it
//! ([`format_leftover_note`]).
//!
//! `leftovers` decides what the call reports ([`LeftoverPolicy`]): an agent's command keeps its own
//! exit status and output and names what it could not stop, while a program this product runs for
//! itself (automation, custom tool, document kit, renderer, browser probes) has its leftover ended
//! first and is judged by the status it had already produced
//! ([`ShellRunResult::EndedWithLeftovers`]).
//!
//! The runner's own steps: on Windows a line that runs this product's image is decomposed by the
//! runner ([`plan`]), and the grep engine ([`grep_engine`]) rewrites searches the same way. Both
//! share the capture ([`Readers`]), the containment ([`tree`]) and the bounds ([`Watchdog`]), so a
//! change to any of them is a change to both.
//!
//! [`tree`]: self::tree
//! [`bg`]: self::bg
//! [`readonly`]: self::readonly
//! [`plan`]: self::plan
//! [`grep_engine`]: self::grep_engine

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

/// The shell a validated command string runs through (`sh -c`, or `cmd.exe` with its own settings
/// pinned, [`WINDOWS_COMMAND_SWITCHES`]). Every platform rule in this module tree reads this value
/// rather than a `cfg` branch, so both platforms' behaviour is drivable from any host's unit-test
/// lane; only its own definition branches on the target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ShellPlatform {
    Unix,
    Windows,
}

/// The running process's [`ShellPlatform`]; its spawn side is [`build_shell_command`] — the two
/// must not drift.
pub(super) const SHELL_PLATFORM: ShellPlatform = if cfg!(windows) {
    ShellPlatform::Windows
} else {
    ShellPlatform::Unix
};

/// Whether the `mktemp` this build runs against is BSD's (macOS) or GNU's: they disagree about
/// `-t` (a prefix vs no value) and about where a bare call lands. Read as a value by
/// `readonly::CheckContext`, like [`SHELL_PLATFORM`].
pub(super) const BSD_MKTEMP: bool = cfg!(target_os = "macos");

/// The command interpreter a Windows shell run starts: named once so the spawn side
/// ([`build_shell_command`]) names the program in one place.
#[cfg(windows)]
const WINDOWS_COMMAND_INTERPRETER: &str = "cmd.exe";

/// The switches the Windows interpreter always starts with, ahead of `/C`: `/D` disables AutoRun
/// scripts, `/E:ON` fixes command extensions on and `/V:OFF` fixes delayed expansion off — all
/// three otherwise read from the machine's registry, where any would make the same command text
/// behave differently. AutoRun scripts therefore no longer run for this shell's commands, while a
/// `cmd` or `powershell` a command starts for itself keeps the machine's settings: only this one is
/// pinned.
const WINDOWS_COMMAND_SWITCHES: &str = "/D /E:ON /V:OFF";

/// The frame every refusal opens with — the cause follows, then the consequence the refusing entry
/// point owns. Spelled once so its four renderers ([`grep_engine::unserved_failure`],
/// [`plan::refusal_message`], [`windows_line::refusal`], [`readonly::windows::refusal`]) cannot
/// drift.
pub(super) const REFUSAL_FRAME: &str = "Command not run: ";

pub(super) fn framed_refusal(frame: &str, cmd: &str, why: &str, suggestion: &str) -> String {
    format!("{frame}{why}\nCommand: `{cmd}`\nSuggestion: {suggestion}")
}

/// Shell builtins/prefixes to skip when extracting the primary command. `su` is deliberately
/// absent: it runs commands as another user (`su -c "rm -rf /"`) and would bypass read-only
/// validation — an accepted gap, a half-measure against the countless other escalation vectors.
pub(super) const SHELL_PREFIXES: &[&str] = &[
    "cd",
    "pushd",
    "popd",
    "export",
    "source",
    ".",
    "sudo",
    "time",
    // `!` negation: the raw first-command-word scan must skip it (`time ! rm -rf ./x` dispatches
    // `rm`). Side effect: `canonical_command` routes `! ls` to the ls profile.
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

/// Git global flags that may appear between `git` and its subcommand, space-separated values only.
/// Never a boolean flag like `--bare`: `find_first_non_flag_index` skips two words per entry, so it
/// would swallow the subcommand and bypass read-only validation.
const GIT_GLOBAL_FLAGS: &[&str] = &["-C", "--git-dir", "--work-tree", "-c"];

pub(crate) const DEFAULT_SHELL_TIMEOUT: Duration = Duration::from_secs(600);
/// Absolute maximum shell command timeout (1 hour), so agents cannot set absurd ones.
const MAX_SHELL_TIMEOUT_SECS: u64 = 3600;
/// Default bound on the post-exit output drain (seconds). Output still not at EOF past it means a
/// leftover process holds a capture pipe — [`leftover_result`]'s case to end and report.
const DEFAULT_OUTPUT_DRAIN_TIMEOUT_SECS: u64 = 10;
/// The knob [`output_drain_timeout`] reads — an operator's override of the drain bound, in whole
/// seconds ([`crate::util::env_duration_secs`]'s rule). Named once so a rename cannot leave the
/// override silently unread.
const DRAIN_ENV: &str = "MAHBOT_SHELL_DRAIN_TIMEOUT_SECS";
/// Grace for pipe readers to return buffered partial output after a process-group kill, and the
/// bound within which a stopped leftover's pipes must close ([`stop_leftover`]): past it the stop
/// is taken not to have happened.
const DRAIN_CANCEL_GRACE: Duration = Duration::from_secs(2);
/// How often a running command's tree is sampled for resident memory ([`mem`]); every sample walks
/// the tree. The first tick is immediate, so a run always takes one.
const MEMORY_SAMPLE_INTERVAL: Duration = Duration::from_millis(250);
/// Cap bytes collected from a run's pipes during command execution (timeouts included): the head
/// each stream's capture gets ([`CaptureBudget`]).
///
/// One stream delivers this head, the [`SHELL_PIPE_TAIL_CAP`] end and the [`TRUNCATED_MIDDLE`] join
/// — 288 KB, which a lossy decode can expand threefold. Both stay below 1 MB, so
/// [`decode_and_strip_ansi`] output never reaches a size needing truncation; raise either cap past
/// that and truncation safeguards must come back.
const SHELL_PIPE_READ_CAP: usize = 256 * 1024;
/// Bytes kept from the *end* of a stream the head had no room for: a run's verdict, its last error
/// line and its exit summary are written last, so the end is what a reader needs most and what an
/// unbounded run's own progress noise would otherwise push out.
const SHELL_PIPE_TAIL_CAP: usize = 32 * 1024;
const TIMEOUT_OUTPUT_TAIL_CHARS: usize = 2_000;
const ENGINE_FAILURE_DETAIL_CHARS: usize = 200;

/// The reduced environment for the product's own work and the fallback for an agent's commands
/// until the owner's environment is read ([`crate::shell_env`]). Functional variables only — never
/// API keys or secrets. Temp variables are not listed: they are bound to the daemon's private temp
/// root by [`crate::temp::shell_temp_vars`].
#[cfg(not(target_os = "windows"))]
const FALLBACK_ENV_VARS: &[&str] = &[
    "PATH", "HOME", "TERM", "LANG", "LC_ALL", "LC_CTYPE", "USER", "SHELL",
];

/// [`FALLBACK_ENV_VARS`] plus the Windows names program resolution and cmd.exe need; the temp
/// variables are bound to the private temp root here too.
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

/// The environment the product's own work runs in — git ([`crate::git::commands::git_command`]) and
/// the document kit — and the one an agent's command falls back to until the owner's is read
/// ([`agent_env_pairs`]): every [`FALLBACK_ENV_VARS`] name with its baseline value, then the temp
/// variables bound to the daemon's private temp root. Those come from
/// [`crate::temp::shell_temp_vars`] — the pair the read-only guard's temp model reads — so the
/// location a child writes to and the one the guard accepts cannot drift. A child is cleared and
/// re-populated from this list ([`program_command`]): no owner environment, no credential leaks.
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
/// once a read has succeeded, with the data-location home and the pinned temp names applied last;
/// the reduced [`internal_env_pairs`] otherwise.
///
/// Nothing read from the owner is filtered — his secrets and tokens go over as they are, by design.
/// The two overrides keep winning, which the documented "test instance from another folder"
/// workflow relies on: `HOME` stays the data-location home and the temp names stay the private temp
/// root, so a command cannot write into the owner's real home or temp area. On Windows the home
/// that wins is the profile the OS reports for the owner, not `$HOME`.
#[must_use]
pub(crate) fn agent_env_pairs() -> Vec<(OsString, OsString)> {
    crate::shell_env::snapshot()
        .map_or_else(internal_env_pairs, |owner| agent_env_pairs_from(&owner))
}

/// [`agent_env_pairs`] for a read that is not yet published: the same application, so a caller can
/// ask what commands *will* get before the read is in place.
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
    // The product's own values replace the owner's, so the list is exactly the environment a
    // command gets — nothing in it the child will not see — and the parity key moves only when that
    // changes.
    for (name, value) in overrides {
        match pairs.iter().position(|(existing, _)| *existing == name) {
            Some(index) => pairs[index].1 = value,
            None => pairs.push((name, value)),
        }
    }
    pairs
}

/// Apply `pairs` to a child's environment, from nothing: the one definition of a clear-and-fill
/// spawn environment, used by [`program_command`] and by the async builders [`apply_agent_env`] and
/// [`program_command_with`].
fn apply_env_pairs(cmd: &mut std::process::Command, pairs: &[(OsString, OsString)]) {
    cmd.env_clear();
    cmd.envs(pairs.iter().map(|(name, value)| (name, value)));
}

/// Clear the child's environment and re-populate it from [`agent_env_pairs`].
pub(crate) fn apply_agent_env(cmd: &mut tokio::process::Command) {
    apply_env_pairs(cmd.as_std_mut(), &agent_env_pairs());
}

/// Start `program` with `env` as the child's whole environment and `dir` as its directory.
///
/// On macOS the program is named by the absolute path its search list resolves to
/// ([`resolve_program_path`]) so [`std`](std::process::Command) takes its non-forking start — it
/// forks for a bare name whenever the command sets `PATH`, and a forked child makes macOS print a
/// memory-tooling line per command. `argv[0]` keeps the bare name; environment, directory, streams,
/// process group and exit status stay the caller's, and `env` is applied here ([`apply_env_pairs`])
/// because the list naming the program and the one the child gets must be one. Elsewhere the name
/// goes through as given (Windows spawns carry `CREATE_NO_WINDOW`); starts needing a session of
/// their own are deliberately not served here, `std` being unable to spare them the fork.
#[must_use]
pub(crate) fn program_command(
    program: &str,
    env: &[(OsString, OsString)],
    dir: Option<&Path>,
) -> std::process::Command {
    // macOS only: otherwise every name is left as it was given, and `None` is the answer.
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

/// `/usr/bin:/bin` — Darwin's `_PATH_DEFPATH`, the list `execvp` falls back to when the child's
/// environment carries no `PATH`.
#[cfg(target_os = "macos")]
const DEFAULT_SEARCH_PATH: &str = "/usr/bin:/bin";

/// The path [`program_command`] names `program` by: the first entry of `env`'s search list holding
/// an executable regular file by that name ([`DEFAULT_SEARCH_PATH`] when the environment carries
/// none). The rules are `execvp`'s, because the point is to name the program that call would have
/// started: entries in order, an empty or relative entry resolved against the child's own directory
/// (`None`: the daemon's), an absolute one joined directly, a directory or a nonexecutable file
/// skipped with the search going on, and the result made absolute. Residues: the permission test
/// happens once here where `execvp` repeats it in the child, so a permission changing in between
/// fails the start; and the look is a few `stat`s on the caller's own thread.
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
    // Resolved only if a relative or empty entry needs it: an absolute entry — every entry of the
    // product's own list — never asks. A directory that cannot be read leaves the candidate
    // relative, and the absolute step below then gives up and leaves the bare name, as before.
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
/// `access(X_OK)` included: mode bits alone would name a file executable for someone else and then
/// fail the start, where the search should have continued.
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
/// (`CAFEBABE` also heads a Java class file, accepted here.)
/// Anything else with an execute bit keeps the bare name and forks, the conservative direction
/// twice over: a text file with no interpreter line is what `execvp` re-runs under `/bin/sh`, and a
/// script *with* one is reached through its interpreter under rules this does not model, so naming
/// it here would turn a search that moves on into a start that fails. Any read error answers
/// `false`.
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

/// Build a [`tokio::process::Command`] running `command` in the workspace root.
///
/// The environment is [`agent_env_pairs`] (the reduced [`internal_env_pairs`] until the owner's is
/// read), the data-location home and private temp root always winning. On Unix the child leads its
/// own process group, so the timeout handler ([`run_command_with_timeout`]) kills the whole tree
/// with one PGID signal. The interpreter is whichever the child's search list resolves to, named by
/// its path ([`program_command`]) so macOS takes its non-forking start; Windows keeps the bare
/// `cmd.exe` name under [`WINDOWS_COMMAND_SWITCHES`], its child put under a job object right after
/// the spawn.
fn build_shell_command(command: &str, workspace_root: &Path) -> tokio::process::Command {
    // The interpreter is named under the very environment the child is handed, so the pairs are the
    // ones [`program_command`] applies.
    let env = agent_env_pairs();

    #[cfg(not(target_os = "windows"))]
    let process = {
        let mut p: tokio::process::Command =
            program_command("sh", &env, Some(workspace_root)).into();
        p.arg("-c").arg(command);
        // Make this child a process group leader so grandchildren inherit the PGID and can be
        // killed together on timeout (see run_command_with_timeout).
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
        // literally, so a first word that is a quoted path (every engine rewrite, an install under
        // `C:\Program Files\…`) would not resolve. The extra quote pair cmd.exe documents for this
        // hand-off keeps the command verbatim, under the pinned settings. What arrives is the
        // platform's reading of the command ([`windows_line`]): plain breaks are already `&`, and a
        // line the reader would swallow at such a break — a comment or a label, a statement running
        // to the line's end — is refused.
        p.raw_arg(format!("{WINDOWS_COMMAND_SWITCHES} /C \"{command}\""));
        p
    };

    process
}

/// The shared setup of a direct program run: argv, the working directory, the child leading its own
/// process group (Unix) or running under the runner's job (Windows), and `apply_env` as the last
/// word on the child's environment. Nothing here resolves a name: `program` is already absolute.
///
/// `cwd` is the caller's choice, not necessarily a workspace: the document kit runs inside its own
/// materialized directory and the renderer inside the product's package directory, so bun cannot
/// load a config from a workspace ([`crate::docgen`], [`crate::hyperframes`]).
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
/// shell syntax (unlike [`build_shell_command`], whose string `sh -c` parses). Containment as a
/// shell run's: `cwd`, the OWNER's environment — his own once a read has succeeded, the reduced
/// fallback until then ([`agent_env_pairs`]) — and, on Unix, its own process group; on Windows the
/// runner's job ([`tree`]). These are the owner's commands doing his work, so his environment goes
/// over whole; the product's own work goes through [`internal_program_command`] instead.
fn build_program_command(program: &Path, args: &[String], cwd: &Path) -> tokio::process::Command {
    program_command_with(program, args, cwd, apply_agent_env)
}

/// [`build_program_command`] with `extra` variables applied last — the product's own facts a
/// program must know, which its environment does not carry (a custom tool's caller identity).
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

/// The one product-owned command: `extra` variables over the reduced [`internal_env_pairs`], and
/// end-of-file on stdin, so a program that asks a question never reads the daemon's own. Contained
/// as an agent's command is ([`program_command_with`]); on Windows its [`RunOwner`] run gets the
/// job object — a product program starts descendants of its own (a render's browser workers) and
/// none may outlive the product.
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
    /// The main process exited, and its OWN exit status and the output collected up to the drain
    /// bound are the run's result; a leftover still holds a capture pipe open, so EOF never arrived
    /// — and still held it after the run's tree was ended ([`stop_leftover`]), the residual case.
    /// Only [`LeftoverPolicy::Command`] produces it; the capture readers are detached so the
    /// channel stays open. `scope` names the containment: on unix the process group id, live while
    /// any member lives, so the note offers `kill -TERM -<pgid>`; on Windows the run's root pid,
    /// already reaped, so the note lists the tree by parent (`tasklist /FI "PPID eq <pid>"`).
    /// `None` when unidentifiable.
    ExitedWithLeftovers {
        stdout: Vec<u8>,
        stderr: Vec<u8>,
        status: std::process::ExitStatus,
        scope: Option<u32>,
        elapsed: Duration,
    },
    /// The main process exited but a leftover held a capture pipe open past the drain bound, so the
    /// run's tree was ended ([`LeftoverPolicy::Program`] — the program paths,
    /// [`run_program_outcome`] and [`run_program_with_timeout`]). The status it had already
    /// produced is the verdict: a run whose own process exited finished, whatever kept writing.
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
    /// The run's whole tree grew past the memory ceiling and was ended like a timeout — `used` is
    /// the sample that tripped the watchdog, `limit` the ceiling it crossed. A variant of its own
    /// so a run ended for memory cannot be mistaken for one that ran out of time.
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
/// drain bound — one policy per run, so the two behaviours cannot drift ([`leftover_result`] shapes
/// each). Its own exit status answers either way.
///
/// `Command` is the agent-facing behaviour (the shell tool's commands in both modes, the
/// rewritten-line plan runner): the leftover is stopped and the command's own status and output are
/// the result. `Program` is the program paths' (automation, custom tool, document kit, renderer):
/// the whole tree is ended at once and the result is the status already produced.
#[derive(Clone, Copy)]
pub(super) enum LeftoverPolicy {
    /// An agent's command: stop the leftover, then report the run's own status.
    Command,
    /// A program this product runs for itself: end the run's tree, then report the status the run
    /// had already produced.
    Program,
}

enum WaitOutcome {
    /// The child exited (or the wait failed): the result is handed on as `child.wait()` produced
    /// it.
    Exited(std::io::Result<std::process::ExitStatus>),
    /// The timeout expired — a stop.
    TimedOut,
    /// A memory sample crossed the ceiling — a stop, carrying the sample and the ceiling so the
    /// failure can report both.
    MemoryExceeded { used: u64, limit: u64 },
}

struct MemorySample {
    used: u64,
    limit: u64,
}

/// The bounds every runner watches over the tree it spawned: one deadline, one memory cadence, and
/// the warn-once flag for a watchdog that cannot measure. Shared by [`run_command_with_timeout`]
/// and the plan runner ([`plan::run`]) so the two cannot drift.
struct Watchdog {
    deadline: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>,
    sample: tokio::time::Interval,
    measure_failed: bool,
}

impl Watchdog {
    /// `timeout` is the whole-run deadline; `None` for a run with no ceiling of its own, where the
    /// deadline future is pending forever so the other bounds still fire and the select arms stay
    /// as they are. The memory cadence is [`MEMORY_SAMPLE_INTERVAL`] for every run.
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

    /// Sample the trees of the run's live members (`pids`, empty for a reaped one) and report the
    /// first total over `limit`. A run with no live pid has nothing to sample, which is not a
    /// failure to measure. Fail open, loudly once: a watchdog that killed a command it could not
    /// measure would be worse than the unbounded command it exists to stop. A pid that does not
    /// answer is left out of the sum — the next cadence reads it again — so the warning stands for
    /// a tree nothing could be read from at all.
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

/// The three standard streams of a run: what a member's redirect spelling names, and what
/// [`AppliedRedirects::streams`] reports back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stream {
    Stdin,
    Stdout,
    Stderr,
}

/// How many bytes one stream of a run's capture may keep: the cap each pipe was always read up to
/// ([`SHELL_PIPE_READ_CAP`]). The single-child runner has one per pipe; a plan one per *stream*,
/// shared by every member that writes it ([`plan`]), so a member flooding stdout cannot truncate a
/// later member's stderr, where per-member budgets would keep more than the shell ever did — the
/// unsafe direction. The readers draw on it concurrently, so which of two gets the bytes is decided
/// by who reads first; what is guaranteed is the total. What the cap refuses is kept as the
/// stream's *end*, up to [`SHELL_PIPE_TAIL_CAP`]: a run's verdict is written after everything else
/// it printed.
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

    /// Charge `bytes` kept bytes against the budget, returning how many the reader may keep: a
    /// spent budget keeps nothing and the reader keeps reading — a full pipe must never stall the
    /// member it belongs to, so the cap is a capture bound, never back-pressure.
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

    /// Keep what the head refused — the part of the stream it had no room for, which is where a run
    /// says how it ended — bounded by [`SHELL_PIPE_TAIL_CAP`].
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
/// draining the rest so a full pipe never back-pressures the child. `buf` is the stream's live
/// buffer, so a run can snapshot a still-reading stream without cancelling its reader
/// ([`Readers::take`]); the budget is the same one that caps a finished reader, so it cannot grow
/// past [`SHELL_PIPE_READ_CAP`]. Returns on `cancel` or EOF — the timeout path still collects
/// partial output when grandchildren hold the pipe's write end open.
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
                        // What the budget allows is kept, the rest kept as the stream's end: a
                        // spent budget never stalls the member and never loses the verdict.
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

/// Spawn a task that reads a pipe into `buf`, stopping early on `cancel` and running to EOF
/// otherwise. A reader is never what decides a run: one still holding a pipe at the drain bound
/// makes the run a leftover one and nothing more (see [`Readers`]).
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

/// A capture pipe that hands every byte it delivers to the run's [`CompleteOutput`] as well: the
/// budget decides what stays inline, never what is kept at all.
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
/// delivered, rather than the prefix [`CaptureBudget`] keeps inline. It sits where the caller's
/// file tools can read it, is recorded in [`SPILL_OWNERS`] as it is created, and is deleted when
/// the run ends.
///
/// Nothing is created until the budget is crossed: it counts raw pipe bytes while the inline result
/// is decoded, so escape-heavy output can spill although its decoded form would have fitted, the
/// safe direction. The file holds the raw streams, byte-for-byte as the pipes delivered them,
/// because that is the point. Bytes are written from the reader's own task under one lock both
/// streams share, so a run printing faster than the disk takes it slows its own pipes.
#[derive(Clone)]
struct CompleteOutput(std::sync::Arc<CompleteOutputInner>);

struct CompleteOutputInner {
    dir: PathBuf,
    /// The [`SPILL_OWNERS`] key, resolved where the run is created: the file is written from reader
    /// tasks of their own, where the tool's task-local identity is not set.
    owner: String,
    state: std::sync::Mutex<SpillState>,
}

enum SpillState {
    /// Below the budget: held in memory, no file yet.
    Buffered(Vec<u8>),
    /// Past it: the file holds the run's output from its first byte.
    Spilling(Spilled),
    /// No file: one could not be kept — the run falls back to the captured streams, which is the
    /// truncation this file exists to avoid — or [`CompleteOutput::finish`] built the answer.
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

    /// Take bytes a run's readers have just read, before the capture budget charges them: they are
    /// the program's output whether or not they are kept inline.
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

    /// The caller's answer: once the run outgrew the budget, the spill summary naming the file that
    /// holds the output whole. Takes the state, so bytes a straggling reader delivers after the
    /// summary is built are dropped rather than appended to a file nobody will mention again.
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
    /// Reserve a fresh file in `dir`: create-new, so a name the caller already has is never
    /// overwritten and two runs never share one.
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

/// Attempts a fresh complete-output name gets: `create_new` guarantees the successful one is new,
/// so the retries only cover a random 16-bit identifier colliding with a file already there.
const SPILL_NAME_ATTEMPTS: usize = 16;

/// One capture reader of a run: the live buffer it fills, and the reading task or its end once
/// finished. A completed [`tokio::task::JoinHandle`] must never be awaited again (tokio panics on a
/// re-poll), so its state is recorded in its place. The bytes live in [`Reader::buf`], not in the
/// task's return value, which is what lets the leftover path take what has arrived without
/// cancelling the reader ([`Readers::take`]).
struct Reader {
    stream: Captured,
    /// The live buffer this reader fills, bounded by its [`CaptureBudget`]: appended under the lock
    /// as it reads and drained by the collector, so a leftover cannot grow it past the cap.
    buf: std::sync::Arc<std::sync::Mutex<Vec<u8>>>,
    /// The same budget, kept so the collector can take the stream's end
    /// ([`CaptureBudget::take_end`]).
    budget: CaptureBudget,
    task: ReaderTask,
}

/// The two streams a run captures: a reader exists for each of a run's output streams and for
/// nothing else — a member's stdin is never a capture pipe, so the plumbing cannot name it.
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

/// The capture readers of one run, in the order their bytes belong in its output: one home for the
/// three things every run shape does with them — drain them under the output bound
/// ([`Readers::drain`]), collect what they hold after a cancel ([`Readers::collect`]), and, when a
/// leftover kept a pipe open past the bound, take what has arrived ([`Readers::take`]) and either
/// let the pipes close once it is stopped (over the grace [`stop_leftover`] is given) or keep the
/// pending readers draining ([`Readers::retain_pending`]). The single-child runner has one reader
/// per stream; the plan runner one per captured member stream ([`plan`]), all those of one stream
/// on its budget.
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

    /// Drain every reader within `drain_limit`, taking the bytes of each that finishes in time.
    /// `true` when they all did; `false` when the bound expired with a reader still pending — a
    /// leftover process still holds a capture pipe open, and [`leftover_result`] is what the caller
    /// does next.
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
            // One poll of the reading handles per round: `pending` borrows them, so the round's
            // outcome is stored only after it is dropped.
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

    /// The run's output: every reader's bytes, in reader order. A reader that has not finished gets
    /// `grace` ([`DRAIN_CANCEL_GRACE`]): the run's processes are gone by now, so the bound is for
    /// whatever leftover holder still has a pipe.
    async fn collect(&mut self, grace: Duration) -> (Vec<u8>, Vec<u8>) {
        futures_util::future::join_all(self.readers.iter_mut().map(|reader| reader.finish(grace)))
            .await;
        self.take()
    }

    /// Hand every still-pending reader to [`crate::util::leftover_channels`] rather than dropping
    /// it: it keeps draining to EOF, so the leftover holding it is neither blocked by a full pipe
    /// nor killed by a closed read end (on unix the next write becomes SIGPIPE/EPIPE). Past that
    /// set's shared cap of 16 channels the OLDEST is released and its leftover faults on its next
    /// write. The residual case's alone: a leftover that survived the stop ([`stop_leftover`])
    /// keeps its channel, which is what makes the note's "left running" true.
    fn retain_pending(&mut self) {
        // A completed handle is already `Done`; a pending one is retained (not dropped) so its task
        // keeps draining within the shared bound.
        for reader in &mut self.readers {
            if let ReaderTask::Reading(handle) =
                std::mem::replace(&mut reader.task, ReaderTask::Done)
            {
                crate::util::leftover_channels::retain_channel(handle);
            }
        }
    }

    /// Every reader's kept bytes, in reader order, separated by stream, then the ends the streams'
    /// heads had no room for — gathered per stream and placed after everything that stream kept,
    /// because a plan's members share one budget per stream and a tail belongs to the stream, not
    /// to whichever reader met it first. Each buffer and tail is emptied by the take.
    ///
    /// This is the leftover path's snapshot: what was collected when the leftover was detected,
    /// never what arrives after ([`leftover_result`] takes it before the stop for that reason).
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
    /// Fold a finished task's outcome in: the reader is done, and whatever it kept is in its live
    /// buffer.
    fn store(&mut self, result: std::result::Result<(), tokio::task::JoinError>) {
        if let Err(e) = result {
            tracing::warn!(%e, "{} reader task panicked", self.stream.label());
        }
        self.task = ReaderTask::Done;
    }

    /// Wait for whatever the reader still holds — immediately when it already finished, else the
    /// cancellation grace for one whose pipe a leftover process still keeps open.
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

/// Await a pipe reader with a grace timeout after a child was killed — the reader is given
/// `cancellation_timeout` to notice and stop. One that misses the grace is handed to
/// [`crate::util::leftover_channels`] rather than dropped: it keeps draining to EOF, so nothing it
/// belongs to stalls on a full pipe — until the shared cap of 16 channels is reached, past which
/// the OLDEST is released and its leftover faults on its next write.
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

/// The two windows a run spends on a leftover: how long output must reach EOF after the command
/// exits ([`output_drain_timeout`]), and how long a stopped leftover's capture pipes get to close
/// ([`DRAIN_CANCEL_GRACE`]).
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

    /// Production's cancel grace with a shortened drain bound — what a test staging a detected
    /// leftover spends when the drain bound is its subject.
    #[cfg(all(test, unix))]
    fn with_drain(drain: Duration) -> Self {
        Self {
            drain,
            cancel: DRAIN_CANCEL_GRACE,
        }
    }
}

/// Output-drain bound for [`run_command_with_timeout`]: after the main command exits, remaining
/// output must drain within this bound. Overridable via env for tuning; tests pass explicit
/// durations.
fn output_drain_timeout() -> Duration {
    crate::util::env_duration_secs(DRAIN_ENV, DEFAULT_OUTPUT_DRAIN_TIMEOUT_SECS)
}

/// Signal the process group of a spawned shell (PGID == the child PID after `process_group(0)` in
/// [`build_shell_command`]), to end the run's whole tree when a stop ends it — the timeout, the
/// memory ceiling, or either [`LeftoverPolicy`]'s drain bound ([`stop_leftover`]) — so orphaned
/// strays cannot accumulate. [`self::bg`] uses it for the two-stage session stop and the teardown
/// kill, where the target is the watcher's PID (the group leader) and the group always exists; the
/// unix arm of [`tree`]'s containment is this same call.
///
/// Ordering: the timeout path kills before reaping to avoid a PID-reuse race, the drain path after
/// `child.wait()` — a recycled PID there is an accepted risk, the kill being best-effort.
#[cfg(unix)]
fn kill_process_group(pid: u32, signal: libc::c_int) {
    let pid_signed: libc::pid_t = pid.try_into().expect("PID fits in pid_t");
    // SAFETY: kill(-pgid, sig) is the standard POSIX way to signal an entire process group. The
    // target PGID is our own child's PID (also its PGID after process_group(0)), so we own every
    // process in the group.
    let ret = unsafe { libc::kill(-pid_signed, signal) };
    if ret != 0 {
        let err = std::io::Error::last_os_error();
        // ESRCH: the group is already gone, so nothing in it can survive — the outcome this call is
        // for, not a failure to report. It is the leftover path's ordinary case for a member that
        // exited first or a holder that left the group, and a warning there would claim a stray
        // that does not exist.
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
/// through a file (cmd.exe cannot carry the payload on its command line), and every exit path from
/// the serve decision — the validation `bail!`s and a cancellation drop included — must clean it
/// up. The removal and its best-effort policy are the engine's
/// ([`grep_engine::discard_spec_files`]); this guard owns only the point. A killed daemon still
/// leaves a file behind; the temp cleaner is the backstop.
struct SpecFiles(Vec<PathBuf>);

impl Drop for SpecFiles {
    fn drop(&mut self) {
        grep_engine::discard_spec_files(&self.0);
    }
}

/// The refusal this shell call must fail with, if any: the serve decision's own refusal
/// ([`grep_engine::GrepServe::refusal`] — a Windows-only value), or a produced-but-unapplied
/// rewrite, i.e. one the read-only guard rejected. Returns the short cause; the agent-facing
/// message is rendered from it by [`grep_engine::unserved_failure`] at the bail site.
///
/// `applied` is whether the rewrite reached the shell (`exec_str` against the platform's own
/// reading of the line, [`windows_line::executable`]). The platform is tested first: on unix
/// neither case refuses — the original command runs and its `grep` is the real one — while on
/// Windows an unserved search must not come back looking like an empty result.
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

/// The grep telemetry cause for a rewrite that was produced but never applied (the read-only guard
/// rejected it), spelled once so the refusal's cause and the stored row's reason cannot drift
/// apart.
const GUARD_REJECTED_REASON: &str = "read-only guard rejected rewrite";

/// What a completed run's engine failure means to this platform.
enum EngineFailure {
    /// The engine could not serve and reported no account to render: the original command is
    /// re-run, so the agent gets the authentic answer (the platform with a real `grep` to re-run).
    ReRun,
    /// The engine's own short account of the failure (the platform that refuses the call instead of
    /// re-running it).
    Refused(String),
}

/// Classify a completed run: `Some` when it is the engine failing to serve — the sentinel exit
/// code, the stale-binary lock message, or, on the platform that refuses rather than re-runs, the
/// engine's refusal marker on a line of its own, which survives a pipeline tail masking the exit
/// status. The marker is recognised by line equality, never as a substring: a served run's stderr
/// may echo the token inside a matched line. Only the refusing platform carries a cause; on unix
/// the marker is not even scanned and [`EngineFailure::ReRun`] says all that caller needs.
fn engine_failure(
    status_code: Option<i32>,
    stderr: &[u8],
    platform: ShellPlatform,
) -> Option<EngineFailure> {
    // The engine child is a program this product started, and on one path it re-execs the
    // platform's real `grep` in place, whose own stderr reaches this same stream — so it is read
    // the way a program's output is read here, not as UTF-8 ([`windows_text::decode`]). The markers
    // matched below are this product's own ASCII lines, which every code page agrees on.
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
/// which it emits first — so this is the engine's own line, never a served member's stderr earlier
/// in the stream — else the line carrying the stale-binary lock message
/// ([`grep_engine::STALE_BINARY_LOCK_MSG`]), else the first non-blank line, else a generic cause.
/// Trimmed and length-capped; [`grep_engine::unserved_failure`] renders the agent-facing message.
///
/// The lock message is looked up by its text because it is not always the first line: the build
/// that produces it reports the lock failure as an error chain, so the message can sit below the
/// chain's head. Only a previous build produces it — a current one serves the search, and a
/// second launch files nothing.
fn engine_cause(text: &str, marked: bool) -> String {
    // The marked branch is one forward scan; only the two-scan branch below needs the lines
    // materialised.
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

/// Ends a run's whole process tree if the run is dropped before a stop path or the
/// successful-completion path took responsibility — its tool call's future dropped, a panic in a
/// sibling tool. The tree is the platform's ([`Tree`]). It must be disarmed wherever the child is
/// reaped or the tree is handed on: a group kill after a unix reap risks PID reuse, a Windows job
/// retained for the process lifetime must not be ended here, and the leftover path
/// ([`stop_leftover`]) has ended or retained the tree itself.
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

/// Wire the child's two pipes to the run's two capture readers: one budget per stream, each pipe
/// read up to [`SHELL_PIPE_READ_CAP`] — the cap it always had, and the split a plan run gives its
/// two streams too ([`CaptureBudget`]). `spill` keeps the complete output when the caller needs it.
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

/// Spawn `cmd`, read stdout/stderr concurrently, and enforce `timeout` when the run has one (`None`
/// for an operation whose length is its own). After the main process exits, remaining output must
/// drain within `drain_windows`' post-exit bound ([`DrainWindows::drain`]) — a leftover holding the
/// pipes open would block EOF forever — so a leftover is abandoned work: the tree is ended at the
/// detection, given [`DrainWindows::cancel`] to close its pipes, and `leftovers` decides the rest
/// (an agent's command stopped and judged by its own status, a program run ended at once and judged
/// by the status it had). The tree is sampled for resident memory ([`mem`]), and `spill` keeps the
/// complete output when a caller needs it.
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

    // The run's containment, created before the spawn so the child can be put under it the moment
    // it exists; the window between the two is the accepted limitation `tree` documents.
    let mut tree = Tree::new(owner);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return ShellRunResult::SpawnFailed(e),
    };

    let pid = child.id();
    tree.attach(&child);
    // Kill-on-drop: an aborted task (drain-cap force-cancel, panic, runtime teardown) must not
    // orphan the run's tree. Disarmed on every path where the child is reaped or the tree is handed
    // on.
    let mut kill_guard = KillOnDrop::new(tree.clone());
    let cancel = tokio_util::sync::CancellationToken::new();
    let mut readers = capture_streams(&mut child, spill, &cancel);

    match await_run_end(&mut child, timeout, memory_limit, pid).await {
        WaitOutcome::Exited(Ok(status)) => {
            // Child reaped — the guard must not fire: on unix the group leader is gone and a
            // post-reap kill would risk PID reuse, while a Windows job retained for the process
            // lifetime must not be ended here.
            kill_guard.disarm();
            // Child exited naturally — drain the rest with a bound: a leftover that inherited the
            // pipes prevents EOF, and without the bound the drain would hang the tool forever.
            if readers.drain(drain_windows.drain).await {
                // The run ended on its own — not a stop, so nothing is killed here and the job is
                // kept rather than closed (`tree`).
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

/// Wait for the run to end on the first of its three bounds — the child exiting, `timeout` (when
/// the run has one), or the resident memory its whole tree grew past `memory_limit` — and say which
/// fired. The memory sample rides the runtime path the wait already occupies: no thread of its own.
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

/// End a run's tree the way the timeout does and collect what the pipe readers still hold — the one
/// stop path the timeout and the memory watchdog share, so the watchdog cannot grow a second kill
/// mechanism. The direct child is signalled first, then the containment: on unix `start_kill`
/// (fire-and-forget SIGKILL) precedes the group kill, because `child.kill().await` — which includes
/// `wait()` — would let the child's pid be reused before the group it leads could be signalled. On
/// Windows the direct kill is the fallback for a run with no containment and for a failed job
/// termination; the plan runner's stop path does the same per member ([`plan::run`]'s `end_group`).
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

    // Give readers the grace window to notice cancellation and return their buffers; a reader that
    // misses it (a grandchild keeping the pipe open) still reports what it had buffered.
    readers.collect(cancel_grace).await
}

/// End the process a finished run left holding its output channel, and say whether that took.
///
/// The run's whole tree is ended — the process group on unix, the job on Windows — and the pending
/// readers get `grace` to reach EOF. `true` means they all did; `false` is the
/// residual case, keeping both the channel and, on Windows, the job handle alive
/// ([`Readers::retain_pending`], [`Tree::retain_after_completion`]). Success is the channel
/// closing, never [`Tree::terminate`]'s return value. The caller snapshots the output before the
/// stop ([`Readers::take`]), so the run reports what the channel held then, never bytes read during
/// the grace.
async fn stop_leftover(tree: Tree, readers: &mut Readers, grace: Duration) -> bool {
    tree.terminate();
    if readers.drain(grace).await {
        return true;
    }
    tree.retain_after_completion();
    readers.retain_pending();
    false
}

/// What a run had already produced when a leftover was detected: the status it exited with, the
/// process-group id a residual report names (`None` for a plan run, whose members are one group
/// each), and when the run started.
struct RunEnd {
    status: std::process::ExitStatus,
    scope: Option<u32>,
    start: std::time::Instant,
}

/// What a finished run reports when a leftover held a capture pipe past the drain bound
/// ([`LeftoverPolicy`]) — the single shaping both runners (the single-child one and [`plan`]) end
/// on, so the two cannot drift apart.
///
/// An agent's command is stopped ([`stop_leftover`]) and its own exit status and the output up to
/// the detection are the result: a stop that took leaves a plain completed command, and only the
/// residual case keeps its note and log-store record. A program run ends its tree, cancels its
/// readers and carries the partial output (finished readers keep theirs — a completed JoinHandle
/// must not be re-awaited) with the status the run had already produced — never a verdict the
/// leftover invented. `windows.cancel` is what a stopped command's pipes get to close.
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

/// Outcome of a direct program run (argv, never a shell command string), used by trigger-armed
/// automations to decide whether a check reported anything. `output` is stdout+stderr AFTER ANSI
/// stripping, WITHOUT the shell pipeline's annotations (the
/// exit-status note, timing, spill hints). `has_output` is the wake/no-wake signal and reads the
/// streams themselves: output that is nothing but whitespace or escape sequences is still output.
pub(crate) struct ProgramOutcome {
    pub success: bool,
    /// How the run ended, e.g. `exit status 2` or `timed out after 600s`.
    pub detail: String,
    /// Combined stdout+stderr, ANSI-stripped.
    pub output: String,
    pub has_output: bool,
    /// How the product intervened in this run: it never started it, its wall-clock ceiling, or its
    /// memory watchdog. A stop is a verdict about the machine, never about the program.
    pub stop: Option<Stop>,
}

/// How the product intervened in a run before the program's own verdict could be read: it never
/// started, its ceiling, or its watchdog. A run whose own process exited carries no stop — a
/// leftover that kept our capture pipe open did not change its verdict
/// ([`ShellRunResult::EndedWithLeftovers`]).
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

    /// What ended the run, without the memory watchdog's `terminated: ` prefix — the reason a
    /// caller that already says the run was stopped needs, where `terminated: exceeded memory limit
    /// (…)` would read twice.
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

/// Build the outcome for a run that produced (possibly partial) raw streams. A run with no streams
/// at all (spawn failure) yields empty, no-output.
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

/// Run `program` with `args` (argv, never a shell command string) in `cwd` under the OWNER's
/// environment — his own commands doing his work — and return the raw run result; the bounds a
/// direct run is held to live in [`run_bounded`]. A direct run is never an agent's own command, so
/// a leftover it leaves behind is ended rather than kept ([`LeftoverPolicy::Program`]).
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
/// the whole-run ceiling (`None` for a run with no ceiling of its own), the per-pipe output cap and
/// the post-exit drain bound. `owner` decides the containment.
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

/// Run `program` with `args` in `cwd` and report the run as an outcome instead of folding a
/// non-zero exit into an error: a run that did not complete is a failed outcome, never an `Err`,
/// because the caller's rule is about what the run reported. A service launch rather than an
/// agent's work, so Windows gives it no job ([`RunOwner::Service`], [`tree`]). `env` is applied
/// last, over the owner's environment.
pub(crate) async fn run_program_outcome(
    cwd: &Path,
    program: &Path,
    args: &[String],
    env: &[(OsString, OsString)],
) -> ProgramOutcome {
    run_program_outcome_within(cwd, program, args, env, DEFAULT_SHELL_TIMEOUT).await
}

/// [`run_program_outcome`] under an explicit wall-clock ceiling. A run stopped by it is marked
/// [`ProgramOutcome::timed_out`] — a stop rather than a verdict about the program, so the
/// automation layer retries the check instead of treating it as broken.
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

/// [`run_program_outcome_within`] for a program that is the product's own: `extra` over the reduced
/// [`internal_env_pairs`] environment ([`internal_program_command`]), so none of the owner's
/// variables reach it. `timeout` is the whole-run ceiling, `None` for a run with no ceiling.
///
/// Contained as an agent's command ([`RunOwner::Agent`]) rather than as a service's: a product
/// program starts descendants of its own and none may outlive the product. The output cap, drain
/// bound, memory watchdog and leftover policy are every other direct run's.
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

/// The outcome a direct run reports; `ceiling` is the wall clock it was held to, the number a stop
/// names.
///
/// A run whose own process exited is judged by the status it gave, wherever it sits in this match:
/// `Completed` is the ordinary case, and the two leftover variants are the same answer — the
/// process had exited before a leftover took the pipes, so only our capture of what it printed
/// after that was lost, never its verdict. `EndedWithLeftovers` is the only one a direct run
/// reaches ([`LeftoverPolicy::Program`]); the other is shaped alike rather than left uncovered.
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
        // A stop always means the run had a deadline: its wall clock, the only one that ends a run
        // from here. `unwrap_or` stands in for a ceiling that cannot exist — a run given none has
        // no deadline to fire.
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
        // A program the machine would not start is the machine's verdict, not the program's: it
        // never ran, so it is a stop rather than a failure of what it does.
        ShellRunResult::SpawnFailed(e) => ProgramOutcome {
            stop: Some(Stop::Spawn),
            ..program_outcome(false, format!("failed to start: {e}"), &[], &[])
        },
    }
}

/// Run `program` with `args` (argv, never a shell command string) in `cwd` under the bounds a
/// direct run is held to ([`run_bounded`]), contained as an agent's command ([`RunOwner::Agent`]),
/// with the OWNER's environment: his own command doing his work.
///
/// `label` names what the caller asked to run, so the model reads back the thing it called rather
/// than the interpreter's path. Returns the combined output with the `[exit status: …]` note as its
/// own paragraph for anything but a clean exit; `Err` is a run that could not complete, never a
/// non-zero exit. `spill_in` is where the complete-output file goes ([`CompleteOutput`]); the
/// captured streams stay the answer if none could be written. `env` is applied last, over the
/// owner's environment: the product's own facts a program must know.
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

/// [`run_program_with_timeout`] for the product's OWN work: the run gets the reduced
/// [`internal_env_pairs`] environment, which holds none of the owner's secrets. The entry point is
/// separate so no caller has to name an environment to say whose work a run is.
pub(crate) async fn run_internal_program_with_timeout(
    cwd: &Path,
    program: &Path,
    args: &[String],
    label: &str,
) -> anyhow::Result<String> {
    annotate_run(
        run_bounded(
            internal_program_command(cwd, program, args, &[]),
            RunOwner::Agent,
            None,
        )
        .await,
        label,
        None,
    )
}

/// The one mapping behind both entry points above: a finished run turned into the caller's answer.
/// `spill` keeps a run that outgrows the inline budget in its file — applied to the output alone,
/// so the `[exit status: …]` note still follows a spilled result as it follows an inline one.
///
/// A run whose own process exited is a finished run, answered with its output and the note its own
/// status earns — including one a leftover kept our capture pipe open past the drain bound: that is
/// our bookkeeping, not the caller's failure.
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
        // The same error class as the tool's own timeout, but a typed one-liner carrying the output
        // tail rather than the structured block: a direct run has no per-call knob to raise, so
        // nothing here may advertise the `timeout_secs` escape hatch.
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

/// The positional tails of both streams, each under its own label — what a stopped run's message
/// carries when its caller reads the formatted output rather than recording the failure.
fn captured_tails(stdout: &[u8], stderr: &[u8]) -> String {
    let mut section = String::new();
    append_output_tail(&mut section, "stdout", stdout);
    append_output_tail(&mut section, "stderr", stderr);
    section
}

/// Both streams as captured — stdout first, then stderr on the next line when both are non-blank
/// (never a leading blank line when one is empty).
fn raw_streams(stdout: &str, stderr: &str) -> String {
    if stderr.trim().is_empty() {
        stdout.to_string()
    } else if stdout.trim().is_empty() {
        stderr.to_string()
    } else {
        format!("{stdout}\n{stderr}")
    }
}

/// Decode both raw streams ([`decode_and_strip_ansi`]) into [`raw_streams`]' reading — the two call
/// sites are the `custom` tool and an automation's trigger, which deliberately shows a check exactly
/// as the check produced it.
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

/// Append the tail of an output buffer to `msg` with a label: this platform's reading of a
/// program's output ([`decode_and_strip_ansi`]) → strip ANSI escapes → truncate to
/// [`TIMEOUT_OUTPUT_TAIL_CHARS`] characters.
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

/// The timeout failure's structured block: the command, its elapsed time and limit, and the
/// caller-built captured-output section (`output` — its own lines, a leading newline, or empty when
/// nothing was captured; see [`ShellTool::stopped_output`]).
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

/// The memory failure's structured block, in the shape of [`format_timeout_error`]: the same fields
/// and captured-output section, a reason naming the memory ceiling rather than the timeout, and a
/// hint at the one thing an agent can do. It never says "timed out" — a run ended for memory must be
/// impossible to mistake for one that ran out of time. The amount is weighed against the machine's
/// RAM in the first line, and the crossed ceiling is its own field, as `timeout_limit` is for a
/// timeout.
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

/// The block appended to a completed command's output in the residual case: the command exited, the
/// run's whole tree was ended for the process it left behind ([`stop_leftover`]), and something
/// still holds an output channel ([`ShellRunResult::ExitedWithLeftovers`],
/// [`LeftoverPolicy::Command`]).
///
/// It is a NOTE, never an error: the command's exit status and the output above it are the result.
/// Its lead is the second section of `tool/shell_leftover.md`, the stop recipe is the platform's
/// own ([`leftover_stop_recipe`]), and the mode's sentence is the SAME fragment
/// [`render_leftover_notes`] renders into the description; Full emits recipe then sentence,
/// ReadOnly the sentence alone.
fn format_leftover_note(mode: ShellMode, platform: ShellPlatform, scope: Option<u32>) -> String {
    let mut msg = crate::prompt::load_prompt_sections("tool/shell_leftover.md")
        .into_iter()
        .nth(1)
        .expect("tool/shell_leftover.md carries the note's lead as its second section");
    // Full mode can stop what it names, so only there does the note carry this platform's stop
    // recipe; ReadOnly's guard rejects the commands it names.
    if matches!(mode, ShellMode::Full) {
        let _ = write!(msg, "\n{}", leftover_stop_recipe(platform, scope));
    }
    let _ = write!(msg, "\n{}", leftover_mode_sentence(mode));
    msg
}

/// The mode's own leftover fragment — [`render_leftover_notes`] renders it into the tool
/// description and [`format_leftover_note`] appends it to the per-call note, so one asset serves
/// both.
fn leftover_mode_sentence(mode: ShellMode) -> String {
    crate::prompt::load_prompt(match mode {
        ShellMode::Full => "tool/shell_leftover_full.md",
        ShellMode::ReadOnly => "tool/shell_leftover_read_only.md",
    })
    .trim()
    .to_owned()
}

/// A leftover's containment and the way to stop it, in the exact words Full mode's note embeds and
/// the durable record's `detail` carries — identification line plus the platform's stop command,
/// or the honest unnamed case. Extracted so the agent's note and the record cannot drift.
///
/// `scope` names different things per platform: on unix the leftover's process group id, still live
/// while any member lives, so `kill -TERM -<pgid>` is actionable; on Windows the pid of the
/// run's root, already reaped by `child.wait()`, so addressing it would hit a released pid. Windows
/// records the parent pid on each child, so the recipe lists the tree with
/// `tasklist /FI "PPID eq <pid>"` and stops each listed process instead — and says that a mahbot
/// service in that tree refuses termination from this context, so the recipe never reads as a
/// completed cleanup where it would leave the service alive while ending its children.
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
    /// Return the command's own output instead of the profile-formatted reading — see
    /// [`Self::unfiltered`].
    unfiltered: bool,
    /// A test's short stand-in for the two windows a run spends on a leftover
    /// ([`DrainWindows::production`] otherwise) — [`Self::with_windows`] is the only way to set
    /// one, so production always spends the real windows.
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

    /// This instance with both leftover windows shortened — a test that stages a leftover the run
    /// detects and stops, without waiting out the production bounds.
    #[cfg(all(test, unix))]
    #[must_use]
    fn with_windows(mut self, windows: DrainWindows) -> Self {
        self.windows = Some(windows);
        self
    }

    /// The two windows a run of this instance spends on a leftover — production's unless a test
    /// shortened them.
    fn leftover_windows(&self) -> DrainWindows {
        self.windows.unwrap_or_else(DrainWindows::production)
    }

    /// Return the command's own output instead of the profile's formatted, budget-bounded reading:
    /// both streams as captured (still bounded by the pipe caps), with no
    /// profile filter, line cap or spill — for a caller that decides for itself what part of the
    /// output to keep, such as the verification round's record of a failing project command
    /// ([`crate::util::excerpt`]). A timeout or a memory stop of such a run carries the
    /// failure-identifying excerpt of the captured output for the same reason, where the formatted
    /// reading carries only its positional tail. The one addition is the residual-leftover note: a
    /// process the command left running and that outlived the stop is still named, because nothing
    /// else would report it.
    ///
    /// Not for an agent-facing toolset: the output reaches the capture caps (~288 KB), so the
    /// caller must bound what it keeps.
    #[must_use]
    pub(crate) const fn unfiltered(mut self) -> Self {
        self.unfiltered = true;
        self
    }

    /// The captured output a stopped run's message carries: the positional tails by default, or —
    /// for an [`Self::unfiltered`] run, whose caller records the failure — the excerpt that names
    /// it, so a failure printed before the last [`TIMEOUT_OUTPUT_TAIL_CHARS`] characters is not
    /// lost.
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
    /// returns, its raw output going to a file in the temp area's `.agent` directory whose path the
    /// message carries; the agent follows it with the read tool and stops the session via
    /// [`Self::stop_background`].
    ///
    /// `executed` is the platform's reading of `written` ([`windows_line::executable`]), which is
    /// what actually runs, while `written` is the line the agent wrote — the one the message shows
    /// and a launch failure names. The newtypes keep a call from swapping them, and the whole
    /// reading is what the shell is handed ([`self::bg`]), so no line is lost after the first.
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
    /// grace → SIGKILL on unix, the session's whole tree ended at once on Windows ([`self::bg`]);
    /// stopping an already-finished session is a no-op.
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

    /// The agent-scoped background-session registry, read from the tool-batch context (set once per
    /// batch by the agent's `execute_tool_group`). `None` outside an agent run — diagnostics, tests
    /// — where background mode is unavailable.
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
    /// `Some(n)` for a non-zero exit, `None` when a signal terminated the process. The output
    /// carries the `[exit status: N]` annotation for non-zero exits and signal termination — except
    /// for an [`Self::unfiltered`] run, whose caller reads the status from the returned code.
    #[expect(clippy::too_many_lines)] // orchestration: validation, engine hook, containment
    pub(crate) async fn execute_with_status(
        &self,
        ws: &Workspace,
        args: serde_json::Value,
    ) -> anyhow::Result<(String, Option<i32>)> {
        // `stop`/`background` are checked before `command` is required, so a stop-only invocation
        // (no command) works. ReadOnly mode never reads these arguments — its behavior is
        // byte-identical to before.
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
                // The foreground's own reading (see [`Self::launch_background`]), so a background
                // command loses no line either.
                let exec_str = windows_line::executable(command_str, SHELL_PLATFORM, self.mode)
                    .map_err(anyhow::Error::msg)?;
                // The one whole-line rule both modes share: read-only mode reaches it through
                // `check_command`'s walk, this mode through its own entry — keyed on the agent's
                // own text, not on the platform's respelt reading the spawn is handed.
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

        // Read-only mode: validate command before execution. The grep engine interception runs in
        // BOTH modes (read-only for the validation path, full for the inherent read-only engine) —
        // see below.
        //
        // `base` is the platform's reading of the command — the text that will be executed, and the
        // text the serve decision below is taken on (a rewrite's members are that reading's, not
        // the agent's spelling of it). `command_str` stays the original: it is what the read-only
        // check validates, what the grep telemetry records, what profiles the output and what every
        // error message quotes.
        let base = windows_line::executable(command_str, SHELL_PLATFORM, self.mode)
            .map_err(anyhow::Error::msg)?;
        let mut exec_str = base.as_ref().to_owned();

        // Capture the grep-engine serve decision once, before the mode branch; reused by both
        // branches for the rewrite and by the telemetry write after execution.
        let mut grep_serve = grep_engine::try_serve_command(&exec_str, ws.as_path());
        // The rewrite may name scratch spec files (the Windows hand-off); the guard removes them on
        // every exit path below, `bail!`s included.
        let _spec_files = SpecFiles(std::mem::take(&mut grep_serve.spec_files));

        if self.mode == ShellMode::ReadOnly {
            let ctx = self::readonly::CheckContext::for_workspace(ws.as_path());
            if let Err(rejection) = check_command(command_str, &ctx) {
                anyhow::bail!("{rejection}");
            }
            if let Some(rewritten) = grep_serve.rewritten.as_deref() {
                // The engine verb is one of the product binary's read-only forms
                // (`readonly::PRODUCT_READ_ONLY`), so the rewrite passes validation; on
                // the off chance one does not (an argument spelling the rule refuses), `exec_str`
                // keeps the reading it was seeded with, and on Windows the refusal below reports
                // it.
                if check_command(rewritten, &ctx).is_ok() {
                    exec_str = rewritten.to_string();
                }
            }
        } else {
            // Full mode: no read-only validation, but the whole-line divergences (`;`, `#`, a
            // heredoc) are the one guard rule both modes decide — and it runs before the engine's
            // refusal below, so a `;`-line carrying a grep word still gets the guard's message.
            // Keyed on the agent's own text, not the platform's respelt reading. Like every guard
            // refusal it files no grep telemetry: a refused line is not a search outcome.
            readonly::check_line_divergences(command_str, SHELL_PLATFORM)
                .map_err(anyhow::Error::msg)?;
            // The engine is inherently read-only and preserves non-grep (mutating) segments
            // verbatim. Background-mode Full greps are deliberately NOT served: they returned
            // above, and a background command is never handed to the engine.
            if let Some(rewritten) = grep_serve.rewritten.as_deref() {
                exec_str = rewritten.to_string();
            }
        }

        // The deliberate, documented exception to "a completed command is never a tool error" (the
        // engine module header states why): an unserved grep member, or a rewrite the read-only
        // guard rejected, would otherwise reach the agent as interpreter noise under a status it
        // cannot tell from "no match". On unix `unserved_refusal` is `None` and the original
        // command runs.
        if let Some(cause) =
            unserved_refusal(SHELL_PLATFORM, &grep_serve, exec_str != base.as_ref())
        {
            self.write_grep_telemetry(ws, command_str, &grep_serve, false, &cause, None);
            // The remedy follows the text that would run, not the cause: a text still carrying a
            // line break is the one shape only a file can run, whatever cause the refusal carries
            // ([`windows_line::remedy`]). Only this refusal can offer one — the text it refuses is
            // a reading this module kept a break in, while the engine's post-run failure is about a
            // text it served, which carries none.
            let remedy = exec_str
                .contains('\n')
                .then(|| windows_line::remedy(self.mode));
            anyhow::bail!(
                "{}",
                grep_engine::unserved_failure(&cause, remedy.as_deref())
            );
        }

        // `timeout_secs` overrides the default, capped at MAX_SHELL_TIMEOUT_SECS against absurd
        // runs.
        let timeout_secs = super::get_opt_u64(&args, "timeout_secs")?
            .map_or(DEFAULT_SHELL_TIMEOUT.as_secs(), |s| {
                s.min(MAX_SHELL_TIMEOUT_SECS)
            });
        let timeout = Duration::from_secs(timeout_secs);
        let drain_windows = self.leftover_windows();

        // A produced rewrite is executed by the plan its analysis was rendered with, because a call
        // of this service's own image is the runner's to make ([`plan`]): the members it spawns are
        // waited for by the runner, and the status the tool reports is theirs. A rewrite that was
        // never applied bailed out above, so a plan here is always the applied line's.
        let mut plan_run = grep_serve.plan.take();
        if plan_run.is_none() {
            // A line the serve decision did not plan can still be an own-image call of its own
            // (`mahbot debug …`, `mahbot -V`): one the runner can run as a single step is run by
            // the runner, one it cannot is refused rather than run.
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

        // Measured at each hand-off — a planned fold, or the text the shell is spawned with when no
        // plan serves it — as [`windows_line::check_command_line`] states.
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

        // Execute with timeout to prevent hanging commands. `exec_str` may be the grep-engine
        // rewrite — run through its plan when one was built, and through the shell otherwise. The
        // ORIGINAL `command_str` is what `process_shell_output` sees below, so the grep output
        // profile keeps matching and `cd … &&` chains still navigate.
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

        // Stream-size marker: the engine reports stdin-fed stream bytes consumed via a stderr
        // marker; strip every line carrying it from the agent-visible stderr. The pre-flight `exec`
        // check misses env-prefixed (`FOO=1 exec 2>&1`) and escaped-verb (`\exec 2>&1`) redirects,
        // so the marker can leak into stdout or a file beyond this reach. Runs on timeout output
        // too: the marker is flushed before the engine exits.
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

        // // Grep-engine failure containment: the sentinel exit code means the engine could neither
        // serve nor // exec the real grep, and a stale self-update binary runs full main() and dies
        // at instance-lock — // its exit 1 is a legitimate grep no-match code, so the message is
        // treated the same. On unix the // original command is re-run, mutation segments included,
        // so a mid-command failure may repeat // them; a mid-search panic after streaming exits
        // sentinel-3 but a pipe member's status masks it. // // On Windows the same signatures are
        // a search the platform cannot serve: telemetry is recorded and // the call is refused, the
        // engine's own stderr line being the cause. Accepted limit: a SERVED // command whose last
        // verbatim member legitimately exits 3 is refused on Windows, re-run on unix.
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
                // The platform that re-runs here is the one whose interpreter reads the whole text
                // itself, so the re-executed line has no single-line limit to check — the refusal
                // arm above is the other platform's.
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

        // Record the served invocation's exit code at DEBUG (filtered from the general log stream).
        // The dedicated `grep_telemetry` table is the source of truth for grep decisions; this line
        // is observability only.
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

        // Grep-engine telemetry: one row per greppable call lands in `grep_telemetry`, keeping the
        // `logs` stream clean of grep detail, and is best-effort — a failure never affects the
        // shell result. `applied` is the ground truth of whether the shell was rewritten: the
        // analysis can report served when no engine ran (engine unavailable, spec too large,
        // ReadOnly rejection) and a sentinel re-run replaced it, so the row's flag reflects the
        // ACTUAL execution. The engine-internal `exec_grep` re-exec is invisible here; accepted.
        let applied = exec_str != base.as_ref();
        let served = applied && !sentinel_rerun;
        let reason = if sentinel_rerun {
            "engine sentinel re-run (real grep)"
        } else if !applied && grep_serve.rewritten.is_some() {
            // The rewrite was produced but ReadOnly validation rejected it, so the whole command
            // ran real grep: per-member skip reasons describe the analysis, not why grep ran. (On
            // Windows this never reaches the row — it is refused above, under the same cause.)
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

        // A completed run and one whose leftover survived its stop are the same result — the
        // command's own exit status and the output above it; only the latter reports the leftover,
        // so its scope is read before the match consumes it. `Some(None)` is a leftover whose
        // containment could not be identified (a rewritten plan's members are separate process
        // groups).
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
                // actual execution failures (timeout, launch failure) are tool errors — plus the
                // Windows unserved search refused above.
                let processed = if self.unfiltered {
                    // The caller reads the command's own output: both streams as captured, nothing
                    // filtered out of them.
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
                // An unfiltered caller reads the status from the tuple and records it itself, so the
                // annotation would only repeat it inside the text it keeps.
                let combined = if exit_code == Some(0) || self.unfiltered {
                    processed
                } else {
                    with_note(&processed, &exit_note)
                };

                // The residual case adds a leftover note on top of this completed result, and one
                // durable record in the log store (Logs → Issues): the tool already tried to stop
                // the leftover ([`stop_leftover`]), so both are only produced for something that
                // survived it. The note is built as its own step and applied once below, so the
                // call has a single return.
                let leftover_note = match leftover_scope {
                    Some(scope) => {
                        // The durable record of what outlived the call — the one record of the
                        // occurrence, shown on Logs → Issues: the stop recipe (shown to the agent
                        // only in Full mode), the containment it names, the run's elapsed time and
                        // the calling agent's own attribution (see
                        // [`crate::logs::record_warn_row`]).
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

    /// Queue one grep-engine telemetry row: required on every platform and every outcome — the
    /// post-execution decision and the two Windows failure paths, which bail with the row's
    /// `reason` before a command runs. `served` is the ground truth of the actual execution,
    /// `reason` its cause, and `result` the run described (`None` for a call that bailed, so
    /// elapsed and exit code are empty). A command with no grep member writes no row — except a
    /// refused Windows search, which is recorded precisely because it must not be invisible.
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
        // Nothing will take the row with no log store to reach, so none is built.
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
            // A stopped run reports a clock and no exit status: it never produced one.
            Some(
                ShellRunResult::TimedOut { elapsed, .. }
                | ShellRunResult::MemoryExceeded { elapsed, .. },
            ) => (Some(crate::util::millis_i64(*elapsed)), None),
            // A spawn failure has an attempt behind it but no clock to read: the duration is the
            // placeholder zero, and the absent exit status is what marks the row.
            Some(ShellRunResult::SpawnFailed(_)) => (Some(0), None),
            // A call that bailed before running has nothing to measure: no timing at all, rather
            // than a zero that would read as a genuine zero-duration run.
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

/// Extra `PATH` entries prepended to the fallback `PATH` ([`resolved_shell_path`]) so developer
/// tools (`cargo`, Homebrew, npm global bins, the managed bun runtime) resolve even in the
/// product's own internal work, which never reads a parent `PATH`: the cargo bin directory, common
/// system tool directories, and the per-user programs directory
/// ([`crate::util::managed_bin::mahbot_install_dir`]) where the product's own command lives. When
/// `$CARGO_HOME` is set, `~/.cargo/bin` is added too ([`prepend_path_entries`] dedups); managed bun
/// is LAST, so a user-installed bun keeps precedence.
fn extra_shell_path_prefixes() -> Vec<PathBuf> {
    let mut v = Vec::new();

    // `$CARGO_HOME/bin` if set, else `~/.cargo/bin`.
    if let Some(dir) = crate::util::cargo_bin_dir() {
        v.push(dir);
    }

    // Both paths covered when CARGO_HOME is set; `prepend_path_entries` dedups.
    if let Ok(cargo_home) = std::env::var("CARGO_HOME")
        && !cargo_home.is_empty()
        && let Some(dirs) = UserDirs::new()
    {
        v.push(dirs.home_dir().join(".cargo").join("bin"));
    }

    // The product's own installed command.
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
/// assumed, since Windows may be installed on another one. Resolution order:
/// [`GetWindowsDirectoryW`] (authoritative — what the OS itself uses), then `%SystemRoot%`, then
/// `%WINDIR%`. Cached, as it is read several times per spawned command. The empty string when all
/// three fail, in which case callers refuse to hand out a fabricated root.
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
/// the required length with a null buffer, then read into one of that length. Trailing separators
/// are trimmed so callers can append `\System32`.
#[cfg(windows)]
#[must_use]
fn system_root_from_api() -> Option<String> {
    use windows_sys::Win32::System::SystemInformation::GetWindowsDirectoryW;

    // SAFETY: a null buffer with a zero size is the documented length probe — with no room to
    // write, the API only reports the required size.
    let needed = unsafe { GetWindowsDirectoryW(std::ptr::null_mut(), 0) };
    if needed == 0 {
        return None;
    }
    let mut buf = vec![0u16; needed as usize];
    // SAFETY: `buf` has room for exactly the `needed` UTF-16 units the probe asked for; the API
    // writes at most that many and reports how many.
    let written = unsafe { GetWindowsDirectoryW(buf.as_mut_ptr(), needed) };
    if written == 0 {
        return None;
    }
    // `written` excludes the terminator, but a root that grew between the probe and the read
    // returns the (larger) required size instead — clamp it.
    let root = String::from_utf16_lossy(&buf[..(written as usize).min(buf.len())]);
    let root = root.trim_end_matches(['\\', '/', '\0']);
    if root.is_empty() {
        return None;
    }
    Some(root.to_string())
}

/// A root from the named variable: unset, empty or separator-only values count as absent, and a
/// trailing separator is trimmed so the value joins natively.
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
        // An empty baseline beats one fabricated around an unconfirmed drive; prefixes still go on
        // it.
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
/// baseline plus [`extra_shell_path_prefixes`], not the owner's `PATH`. It is *not* what an agent's
/// commands get once the owner's environment has been read — those run with the owner's own `PATH`
/// ([`agent_env_pairs`]); this list serves the product's internal work and stands in whenever no
/// read has succeeded.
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
        // Read from this process rather than derived: usernames are not secrets, and the fallback
        // has no other source for one.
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

/// Baseline values for Windows-specific environment variables. Where the parent process knows the
/// value (`%SystemDrive%`, `%ComSpec%`), its own is preferred; the rest are derived from the
/// OS-reported system root rather than a hard-coded `C:`, so an install on another drive still gets
/// a usable environment.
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
                    // HOMEPATH: slice from byte 2 onward to skip "C:"
                    _ => Some(s[2..].to_string()),
                }
            } else {
                None
            }
        }),
        // Never fabricated around a `C:` assumption: an absent system root leaves the variable
        // unset rather than pointing a child at a plausible-but-wrong drive.
        "SYSTEMROOT" | "WINDIR" => {
            let root = windows_system_root();
            (!root.is_empty()).then(|| root.to_string())
        }
        "SYSTEMDRIVE" => inherited_env_value("SystemDrive").or_else(|| {
            // Drive prefix of the system root (`C:`), derived rather than assumed: a `:` as the
            // second byte proves the `X:` shape, and both bytes are ASCII.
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

/// The parent's value for a Windows variable that is not a secret, when non-empty.
#[cfg(windows)]
#[must_use]
fn inherited_env_value(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|value| !value.is_empty())
}

/// The read-only banner: the shared skeleton with the daemon's temp root and the session platform's
/// check bullets substituted in — a literal path is the one spelling every shell resolves the same
/// way, so the skeleton carries it, while the platform's own tools and temp variables are named
/// only in the selected fragment, so one platform's spellings are never pushed at the other's
/// sessions. The producing families come from the CLI registry
/// ([`crate::cli::producing_families`]), so the banner cannot name a family it does not carry or
/// miss one it does.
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
/// in — the engine serves the same searches everywhere, but what a platform does with the ones it
/// cannot serve, and what it falls back on, differs. Both renderers read [`SHELL_PLATFORM`], so a
/// Windows session is never told about a system `grep` and a unix one never about its absence.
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

/// The command-line reading: this platform's rules for a command text's line breaks, the reading
/// the shell applies before the guard looks at anything. One skeleton for both modes — the reading
/// is the same in either — with the sentences the mode decides substituted in from its own
/// fragment: which characters a caret's escape reaches, whether the guard's reader reads that text
/// too, and the answer to every shape the reading refuses (a file, which the read-only mode does
/// not run). The read-only aside is the one sentence the skeleton carries no place for, so it is
/// added to the rendered text. `platform` and `mode` are arguments rather than the process globals,
/// so a host of either kind renders — and tests — both. `None` on the platform whose interpreter
/// already separates commands at a break.
fn render_command_line_notes(platform: ShellPlatform, mode: ShellMode) -> Option<String> {
    if platform != ShellPlatform::Windows {
        return None;
    }
    // Each of the mode's fragments is written exactly once in the skeleton, and
    // [`crate::prompt::substitute`] replaces every occurrence it finds.
    let escaped_target = crate::prompt::load_prompt(match mode {
        ShellMode::Full => "tool/shell_command_lines_escaped_full.md",
        ShellMode::ReadOnly => "tool/shell_command_lines_escaped_read_only.md",
    })
    .trim()
    .to_owned();
    let remedy = windows_line::remedy(mode);
    // Built from the same constants the refusal names, so the numbers cannot drift apart.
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
    // Added one blank line after the last paragraph; the skeleton's trailing break goes with the
    // join.
    if mode == ShellMode::ReadOnly {
        notes = format!(
            "{}\n\n{}",
            notes.trim_end(),
            crate::prompt::load_prompt("tool/shell_command_lines_read_only_aside.md").trim()
        );
    }
    Some(notes)
}

/// The full-mode notes: the shared skeleton with this platform's answers substituted in. What
/// stopping a session does and what a trailing separator is are the two things the platforms do
/// differently — a session must never be promised a mechanism its platform does not have. [`tree`]
/// is where the stop mechanisms themselves are.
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
/// command exits while a process it started still holds the output channel and could not be stopped
/// ([`format_leftover_note`]). It renders ONLY the first section of `tool/shell_leftover.md` — the
/// shared skeleton (a FINISHED call whose result is the command's own output and exit status, the
/// leftover killed with no further output collected) — so the description does not grow the
/// per-call note's lead, which is the asset's second section. The mode's own sentence closes it.
fn render_leftover_notes(mode: ShellMode) -> String {
    let mode_sentence = leftover_mode_sentence(mode);
    let skeleton = crate::prompt::load_prompt_sections("tool/shell_leftover.md")
        .into_iter()
        .next()
        .expect("tool/shell_leftover.md carries the description skeleton as its first section");
    crate::prompt::substitute(&skeleton, &[("{{mode_sentence}}", &mode_sentence)])
}

/// This platform's own section — its tool set, what its two readers read differently, how its
/// interpreter is started and how its programs' output is read back — rendered in **both** modes,
/// as none of it is a mode's rule. `None` on the platform these notes would not be true of.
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

/// What stopping a run does on this platform — one text for the description's stop bullet and the
/// `stop` argument's schema entry, so the two cannot promise different mechanisms.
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
        // The base description and the grep-engine disclosure are shared verbatim between the modes
        // (one copy each, so they cannot drift); the read-only banner, the full-mode sections, the
        // leftover section and the platform-selected texts are mode- and platform-specific.
        let base = crate::prompt::load_prompt("tool/shell.md");
        let mut sections: Vec<String> = match self.mode {
            ShellMode::ReadOnly => vec![render_readonly_banner(), base],
            ShellMode::Full => vec![base, render_full_mode_notes()],
        };
        sections.push(render_leftover_notes(self.mode));
        // A platform with nothing to add is handed the sections it had before this one existed,
        // with no blank line where it would have been.
        if let Some(platform_notes) = render_platform_notes(SHELL_PLATFORM) {
            sections.push(platform_notes);
        }
        sections.push(render_grep_notes());
        if let Some(command_lines) = render_command_line_notes(SHELL_PLATFORM, self.mode) {
            sections.push(command_lines);
        }
        // The standing text ends with one pointer to the on-demand reference, whatever mode
        // and platform assembled the sections above.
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
        // One literal for both modes, so the two schemas cannot drift; only Full declares
        // `background`, so only Full's text names it.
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
            // ReadOnly: byte-identical to the pre-background literal.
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
            // Full: the background/stop arguments on top of the same command/timeout_secs literal.
            // `command` is intentionally NOT `required` here: a stop-only invocation passes just
            // `stop`, and requiring it would push a schema-following model into inventing a dummy
            // command for stop calls.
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
                        // The platform's own stop text (`stop_semantics`) — the same text the
                        // description's stop bullet carries.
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

    fn side_effects(&self) -> bool {
        // ReadOnly mode validates commands against a mutating-command blocklist — best-effort
        // guard, not a sandbox, but sufficient for grouping.
        self.mode != ShellMode::ReadOnly
    }

    async fn execute(&self, ws: &Workspace, args: serde_json::Value) -> anyhow::Result<String> {
        self.execute_with_status(ws, args)
            .await
            .map(|(output, _)| output)
    }
}

/// The shared temp directory for spill/full output logs. NO startup purge: crash-leftover `.agent`
/// files are reclaimed by the periodic temp cleaner ([`crate::temp`]) or the OS temp sweep, and
/// within a run owner-deletes-at-end removes what the agent created.
pub(crate) fn agent_temp_dir() -> Option<std::path::PathBuf> {
    let dir = std::env::temp_dir().join(".agent");
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir)
}

/// Spill paths created during agent runs, keyed by the owning agent id: spill files, a direct run's
/// complete-output file and the read tool's per-call conversion directories. Owner-deletes-at-end
/// ([`cleanup_agent_spills`]); a file created after that, or left by a crash, falls to the OS temp
/// sweep and the periodic temp cleaner — and, inside a user's `generated/` folder, to the media
/// sweep once it is a day old and no stored session mentions it. [`is_live_spill_name`] spares a
/// live run's file.
static SPILL_OWNERS: std::sync::LazyLock<
    std::sync::Mutex<std::collections::HashMap<String, Vec<std::path::PathBuf>>>,
> = std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::HashMap::new()));

pub(crate) fn record_spill_owner(path: std::path::PathBuf) {
    record_spill_owner_as(&spill_owner_key(), path);
}

/// The [`SPILL_OWNERS`] key of the current tool call — its owning agent id, or
/// [`crate::agent::role::DIAGNOSTICS_ROLE`] outside an agent run. Resolved where the caller still
/// sees the tool's task-local identity: a complete-output run reads it before handing bytes to
/// reader tasks, which are scopes of their own.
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

/// [`record_spill_owner`] under an owner key resolved earlier, for a path that only exists inside a
/// spawned reader.
fn record_spill_owner_as(owner: &str, path: std::path::PathBuf) {
    let mut map = SPILL_OWNERS.lock().unwrap_poison();
    map.entry(owner.to_string()).or_default().push(path);
}

/// Whether a live run owns a file named `name`. The media sweep keeps only what stored session
/// content mentions, but a running turn's file reaches that content only after its result is
/// recorded — and a run outliving the sweep's day-long age floor must still not lose it. The check
/// matches by file name (paths differ in canonicalization), may spare another user's same-named
/// file for a tick — the safe direction — and is asked only for files about to be deleted.
pub(crate) fn is_live_spill_name(name: &OsStr) -> bool {
    SPILL_OWNERS
        .lock()
        .unwrap_poison()
        .values()
        .flatten()
        .any(|owned| owned.file_name() == Some(name))
}

/// Delete the spill paths recorded for `agent_id` (owner-deletes-at-end): a directory (the read
/// tool's conversion artifacts) whole, a file with [`std::fs::remove_file`], and the registry entry
/// cleared so a later run of the same id starts fresh. The caller is the run-end cleanup guard
/// (`RunEndCleanup`, which fires on every unwinding exit path).
pub(crate) fn cleanup_agent_spills(agent_id: &str) {
    let mut map = SPILL_OWNERS.lock().unwrap_poison();
    let Some(paths) = map.remove(agent_id) else {
        return;
    };
    for p in paths {
        // Only the recorded path goes: its parent may be a directory other runs share (`uploads/`,
        // the agent temp area), and removing one this run did not create would race them.
        let removed = if p.is_dir() {
            std::fs::remove_dir_all(&p)
        } else {
            std::fs::remove_file(&p)
        };
        // Already gone is the normal case (a call that cleaned up after its own failure); anything
        // else is worth a line, because the alternative is a file nothing will report again.
        if let Err(e) = removed
            && e.kind() != std::io::ErrorKind::NotFound
        {
            tracing::debug!("spill cleanup could not remove {}: {e}", p.display());
        }
    }
}

/// Quote-tracking state machine: `true` when `c` is outside quotes and should be examined for shell
/// operators or redirect patterns. Tracks ONLY quote state — escape handling is the caller's job;
/// most callers want [`track_char_context`], which combines both.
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

/// Combined escape and quote tracking for shell command scanning, through [`check_outside_quotes`]:
/// `true` when `c` is an ordinary unescaped character outside quotes that the caller should examine
/// for operators or redirects; `false` when it was preceded by an escape backslash, is a backslash
/// starting one, or is a quote or inside quotes. After a `false` the caller may still push the
/// character to an output buffer ([`super::scan::strip_heredoc_bodies`] does).
///
/// Known limitation: a real shell lets `\` escape only `\`, `$`, `` ` ``, `"` and newline inside
/// double quotes; treating any backslash there as an escape is harmless for redirect detection.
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

/// Consume a `$(...)` or backtick substitution (delimiters included) into `current` when `c` starts
/// one; returns whether one was consumed. Escape- and quote-aware via [`track_char_context`]:
/// separators inside the body are content, not command separators — mis-splitting flips
/// `is_chained` in [`process_shell_output`] and disables standalone-only output transforms. Paren
/// depth mirrors `scan::find_paren_close`.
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
            // Every unquoted paren nests — mirrors scan::find_paren_close.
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

/// Split a shell command string into logical segments at shell operators (quote- and
/// substitution-aware, newlines separate, heredoc bodies stripped first). Mis-splitting flips
/// `is_chained` in [`process_shell_output`] and disables standalone-only output transforms.
fn extract_command_segments(command: &str) -> Vec<String> {
    // Heredoc bodies are excluded (the read-only guard's contract): body text must never be
    // segmented as commands, and redirect operators inside bodies must not be scanned.
    let scan = scan::strip_heredoc_bodies(command);
    segment_command(&scan, SegmentMode::Profile)
        .expect("profile segmentation never errors")
        .into_iter()
        .map(|(seg, _)| seg)
        .collect()
}

/// Splitting policy of the shared segmenter core ([`segment_command`]): the profile-selection and
/// grep-interception splitters had drifted apart silently (backslash handling), and both now run
/// this core — the divergence being these policies plus, in grep mode, `sh`'s bare-`&` separator
/// and its unquoted-`#` comment. Unifying them is a separate decision.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SegmentMode {
    /// Empty segments silently skipped; backslash dropped before ordinary chars.
    Profile,
    /// Empty segments before a connector are syntax errors, except blank lines and `;;` case-arm
    /// terminators; backslash always preserved; an unquoted `#` opening a word comments out the
    /// rest of its line (see the arm).
    Grep,
}

/// Empty-segment handling at a flush: skip (profile) or hard error (grep). Grep's blank-line and
/// case-`;;` allowances are structural, not policy variants.
#[derive(Clone, Copy)]
enum EmptySegPolicy {
    Skip,
    Error,
}

/// Preserved under the profile backslash policy so downstream scans see escaped operators, not
/// real.
const fn is_escape_sensitive(c: char) -> bool {
    matches!(
        c,
        '\\' | '\'' | '"' | '>' | '<' | '&' | '|' | ';' | '$' | '`'
    )
}

/// True when the raw text of the current segment ends where a word could open — nothing yet, or an
/// unescaped whitespace: `\ ` is an escaped space, so the backslash run before it decides. Quotes
/// need no handling (a closing quote is not whitespace, so `f" "#c` counts as mid-word, as `sh`
/// reads it).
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

/// True when `keyword` (`case` opening, `esac` closing) appears in command position: first word of
/// the segment, or second after a block keyword that introduces commands.
fn segment_command_word(segment: &str, keyword: &str) -> bool {
    let mut words = segment.split_whitespace();
    match words.next() {
        Some(w) if w == keyword => true,
        Some("do" | "then" | "else" | "elif" | "if") => words.next() == Some(keyword),
        _ => false,
    }
}

/// Shared quote/substitution-aware segmenter core: split an already-heredoc-stripped command into
/// (segment, connector) pairs. Grep mode also reads `sh`'s bare `&` as the separator it is (`&>`
/// and a `>&` dup stay inside their token) and its unquoted `#` as the comment it is (dropped to
/// the end of its line); the profile splitter sees both as ordinary text. `None` when a connector
/// follows an empty segment in a mode that errors on it (grep; blank-line and case-arm `;;`
/// exceptions apply).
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
                // Profile drops the backslash before ordinary chars; grep always preserves both
                // (dropping `\*` makes a shell glob).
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
                // fd-dup operator each (`2>&1`, `<&2`, `2<&1`) and must not split at that `&`. Only
                // that `&` is consumed: every other character — a second `<`/`>`, a pipe — still
                // takes the path it took before.
                '<' | '>' if mode == SegmentMode::Grep => {
                    current.push(c);
                    if chars.peek() == Some(&'&') {
                        current.push(chars.next().expect("peeked `&`"));
                    }
                    continue;
                }
                // A bare `&` backgrounds the command before it — `sh`'s own asynchronous separator:
                // what follows belongs to the next command and must survive the rewrite verbatim.
                // `&>` is a redirect, not a backgrounding, and stays in its token.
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
                // Newlines separate commands; blank lines stay valid sh (grep's blank-line
                // exception: this flush always skips).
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
                    // Case-arm `;;` (grep): consume the second `;` so no empty flush happens.
                    // Outside a case, `;;` errors in grep mode and is skipped in profile mode.
                    if mode == SegmentMode::Grep && in_case && chars.peek() == Some(&';') {
                        chars.next();
                    }
                    continue;
                }
                // An unquoted `#` opening a word starts `sh`'s comment, which ends at the newline:
                // its text is dropped with everything inside it (`&`, `;` and `|` are ordinary
                // there), and the line's own connector is that newline, so the lines below are
                // still segmented — and served.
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
    // Trailing pipe/`&&`/`||` would silently drop an empty member into a VALID executed pipeline —
    // fail closed (grep policy only).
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

/// Index of the first non-flag word in a slice, skipping git global flags and their values
/// (`is_git`), cargo toolchain specifiers (`+nightly`), stderr-capture suffixes (`2>&1`, `1>&2`) —
/// never a subcommand — and any word starting with `-`. Shared by [`canonical_command`] and
/// `extract_git_subcommand`; the toolchain/suffix skipping fixes the bugs where `cargo +nightly
/// build` or `git --version 2>&1` parsed the specifier as the subcommand.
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
        // Stderr-capture suffixes (`2>&1`, `1>&2`) are not subcommands.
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
/// shared by [`first_command_word`] and [`canonical_command`]. A balanced-quoted word (`"env"`,
/// `'sudo'`) names the same program and is normalized before the prefix match, so `"env" "t"ouch`
/// resolves to `touch` instead of masking an unknown quoted `env` (fail-closed blocklist dispatch).
/// Env assignments match the same way, so `export "TMPDIR=/tmp"` has no command word. This also
/// feeds profile selection (`"env" ls` classifies as the ls profile).
pub(super) fn find_first_command_word_index(words: &[&str]) -> Option<usize> {
    words.iter().position(|w| {
        let u = scan::strip_quoted_word(w);
        !SHELL_PREFIXES.contains(&u) && !w.starts_with('-') && !is_env_assignment(u)
    })
}

/// The first command word of a shell segment: its index, basename and the split words. Splits on
/// whitespace keeping `$(...)`/backtick substitutions whole (bash treats them as ONE word — a plain
/// split would shift the command word onto a substitution's inner word and skip the
/// mutator/git/cargo dispatch), then takes the first non-prefix/non-flag/non-env word
/// ([`find_first_command_word_index`], [`command_word_basename`]). `None` when there is no command
/// word — only prefixes, flags or assignments.
fn command_word_from_segment(segment: &str) -> Option<(usize, &str, Vec<&str>)> {
    let trimmed = segment.trim();
    let words = scan::split_words_keeping_substitutions(trimmed);
    let idx = find_first_command_word_index(&words)?;
    Some((idx, command_word_basename(words[idx]), words))
}

/// Basename of a command word for the blocklist/git/profile dispatch. Balanced quotes are not part
/// of the name, so the split runs on the literal spelling — otherwise it leaves a stray quote in
/// the basename (`'/opt/mahbot/bin/mahbot'` → `mahbot'`) and the verb classifiers read it as
/// unprovable. An unprovable word keeps its raw spelling: the guard resolves a variable command
/// word by exact spelling (`"$BIN"` must stay `"$BIN"`).
pub(super) fn command_word_basename(word: &str) -> &str {
    // Unix-only, like the classifier arm this consumes (see `classify_verb_word`): elsewhere the
    // raw spelling is split, as before.
    #[cfg(unix)]
    let word = match readonly::classify_verb_word(word) {
        readonly::VerbClass::Literal(content) => content,
        readonly::VerbClass::Unprovable => word,
    };
    word.rsplit('/')
        .next()
        .expect("rsplit always yields at least one element")
}

/// Just the first command word (basename) of a shell segment, prefixes, assignments and absolute
/// paths stripped: what the read-only guard's verb dispatch needs.
pub(super) fn first_command_word(segment: &str) -> &str {
    let Some((_, cmd, _)) = command_word_from_segment(segment) else {
        return "";
    };
    cmd
}

/// A canonical command key from a shell segment for profile matching: prefixes, assignments,
/// absolute paths and the flags between command and subcommand stripped. For git, flag *values* of
/// `-C` and `-c` are skipped too; for other commands only the flag token is, so a value-taking flag
/// (`cargo --profile release build`) has its value misread as the subcommand — a known limitation
/// that leaves the key matching no profile and falling through to generic filtering.
fn canonical_command(segment: &str) -> String {
    let Some((cmd_idx, cmd, words)) = command_word_from_segment(segment) else {
        return String::new();
    };

    let remaining = &words[cmd_idx + 1..];
    if remaining.is_empty() {
        return cmd.to_string();
    }

    // Skip flags between command and subcommand using shared helper cmd is the bare basename
    // (quotes stripped, then rsplit('/').next()), so == comparison is safe.
    let is_git = cmd == "git";
    if let Some(sub_idx) = find_first_non_flag_index(remaining, is_git) {
        format!("{} {}", cmd, remaining[sub_idx])
    } else {
        cmd.to_string()
    }
}

/// Check if a word is a POSIX shell variable assignment (`VAR=value`). The word must start with
/// `[A-Za-z_]`, contain at least one `=`, and have a name portion of `[A-Za-z0-9_]` only.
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

/// The first matching profile for a command string: the first match in the first matching segment,
/// or `GEN_FALLBACK`. Profiles with `standalone_only` are skipped when `is_chained` is true, so
/// transforms that assume homogeneous output (e.g., `compact_ls`) are not applied to chained
/// commands.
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

/// Combine stdout with (filtered) stderr. Empty stderr returns stdout as-is, whatever the exit
/// code. With `keep_stderr` patterns only matching lines are appended — on success and on failure
/// alike, avoiding progress noise like `Checking mahbot ...` from cargo — and the section is
/// omitted when nothing matches; on failure without patterns all stderr is appended.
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

/// Stderr lines matching `keep_stderr`, joined; `None` when none match.
fn filter_keep_stderr<'a>(stderr: &'a str, patterns: &RegexSet) -> Option<String> {
    let relevant: Vec<&'a str> = stderr.lines().filter(|l| patterns.is_match(l)).collect();
    if relevant.is_empty() {
        return None;
    }
    Some(relevant.join("\n"))
}

/// Shared tail: append elapsed timing (if ≥1s), then spill to file. `full_output_for_spill` is the
/// output *before* head/tail truncation: past the spill threshold that version is saved and a spill
/// header appended to `combined`, preserving the complete content for agent review where trimming
/// left a small snippet. Without it (or when it is too small), `combined` itself is checked and
/// replaced by a preview if large enough.
fn finish_shell_output(
    mut combined: String,
    elapsed: Duration,
    full_output_for_spill: Option<&str>,
) -> String {
    if elapsed.as_secs_f64() >= 1.0 {
        let _ = write!(combined, "\n[took {:.1}s]", elapsed.as_secs_f64());
    }

    // When pre-head/tail output is available and large enough, spill the fuller version so agents
    // can `read` the complete output despite the head/tail truncation reducing inline content to a
    // snippet. The `pre` value is only
    // provided when output exceeds `TOOL_OUTPUT_BUDGET_BYTES` (guaranteed by
    // `apply_line_truncation`), so no length re-check is needed here.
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

/// Collapse runs of blank lines to at most 2 consecutive.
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

/// Drop passing test lines from cargo test output, capturing only failure blocks and the summary.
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

        // Skip compilation/download noise (Running is useful context in test output)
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

        // Must remain unconditional by section: the second "failures:" stays in InFailures (no
        // InFailureNames state), so "test result:" after a failure-name list is caught here, not by
        // the InFailures block below. A section guard here would break the output.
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

    // If there were compile errors but no test failures, show build error summary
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
        // NOTE: this runs before combine_output, so it only sees stdout. The cargo test profile has
        // keep_stderr: None, so combine_output appends nothing on success. Were keep_stderr ever
        // added to it, this would say [cargo test: ok] (and combine_output would append the
        // warnings after) — arguably better, but the coupling should be intentional.
        "[cargo test: ok]".to_string()
    } else {
        result
    }
}

/// An `ls -l` line as a listing entry; `None` for the `total` header, blank lines, the `.`/`..`
/// entries and anything that is not an `ls -l` row.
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
    // `l` (a link) is a file entry: a link is never grouped with directories.
    let is_dir = permissions.starts_with('d');
    parts.next(); // link count
    parts.next(); // owner
    parts.next(); // group
    // `ls -l` prints bytes, rendered human-readable. A `-h` listing's `1.0K` and the `?` of an
    // entry `ls` could not stat are display text already and pass through unchanged.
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
        // A directory never carries a size (see `ListingEntry::size`).
        size: if is_dir { None } else { Some(size) },
    })
}

/// Compress `ls -l` output into the compact listing ([`format_listing`]); non-`-l` output passes
/// through unchanged.
pub(super) fn compact_ls(output: &str, _exit_code: i32) -> String {
    // Without a "total N" header it is not `-l` format, and `parse_ls_line` could only produce the
    // "(empty)" false positive from it.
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

/// Main entry point for shell output processing: select profile → apply profile pipeline → combine
/// → finish. Per-command transforms (`cargo test`'s state machine, `ls` compaction) hang off the
/// profile's `output_transform` rather than being hardcoded cases here.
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
/// marker line — "omitted" for head/tail sandwiches, "truncated" for the `max_lines`-only cap —
/// kept a plain string rather than an enum for the fixed call sites.
///
/// `head=0` (tail-only: `ping`, `gh`, `helm`, and the `max_lines`-only cap) emits no leading
/// newline before the marker; a future `max_lines = 0` profile would take that path too
/// (unreachable today — profiles.rs minimum is 20). `tail=0` (head-only, `git log`) emits no
/// trailing newline after it.
fn format_sandwich(output: &str, head: usize, tail: usize, marker_verb: &str) -> String {
    let lines: Vec<&str> = output.lines().collect();
    let total = lines.len();
    if total <= head + tail {
        return output.to_string();
    }
    let omitted = total - head - tail;

    // Build the result directly from &str slices, avoiding intermediate Vec<String> copies.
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

/// Head/tail sandwich (byte-gated), `max_lines`-only absolute cap, or passthrough. Returns
/// `(truncated_output, pre_truncation_copy)`, the copy holding the full output for
/// `finish_shell_output`'s spill. Head/tail is gated on `TOOL_OUTPUT_BUDGET_BYTES`, so small
/// outputs show in full whatever the configured line counts.
fn apply_line_truncation(output: &str, profile: &Profile) -> (String, Option<String>) {
    let head = profile.head_lines.unwrap_or(0);
    let tail = profile.tail_lines.unwrap_or(0);
    let max = profile.max_lines;

    // Fast path: no truncation configured at all
    if head == 0 && tail == 0 && max.is_none() {
        return (output.to_string(), None);
    }

    let line_count = output.lines().count();

    // Capture pre-truncation output for spilling — only when head/tail actually truncates (byte
    // threshold exceeded and line count would drop).
    let should_sandwich = (head > 0 || tail > 0)
        && line_count > head + tail
        && output.len() > TOOL_OUTPUT_BUDGET_BYTES;

    let pre_truncation = if should_sandwich {
        Some(output.to_string())
    } else {
        None
    };

    // Single pass: head/tail sandwich (byte-gated), else the max_lines-only cap (a head-only
    // sandwich with the "truncated" verb), else passthrough.
    let result = if should_sandwich {
        format_sandwich(output, head, tail, "omitted")
    } else if let Some(max) = max {
        format_sandwich(output, max, 0, "truncated")
    } else {
        output.to_string()
    };

    // Invariant: head+tail+1 <= max_lines — guaranteed by profile configs.
    debug_assert!(
        !should_sandwich || max.is_none_or(|m| result.lines().count() <= m),
        "sandwich result ({}) exceeds max_lines ({:?}) — profile invariant violated",
        result.lines().count(),
        max,
    );

    (result, pre_truncation)
}

/// The full profile-based pipeline on pre-processed output. Upstream (`execute()`) has already
/// stripped ANSI, and the pipe read cap ([`SHELL_PIPE_READ_CAP`]) bounded what was collected.
/// Early-return stages (`on_empty`) call `combine_output` only; the main path continues through
/// `combine_output` → `finish_shell_output` (timing, spill-to-file). [`TOOL_OUTPUT_BUDGET_BYTES`]
/// gates the head/tail truncation and the spill preview — a trigger, not a cutoff — and
/// `try_spill_to_file`'s `crate::util::truncate_tool_output` is the final net. Stages: line
/// filters, collapse, truncate, line_truncation, on_empty, output_transform.
fn apply_profile_pipeline(
    profile: &Profile,
    output: &str,
    stderr: &str,
    exit_code: i32,
    elapsed: Duration,
) -> String {
    // The trailing combine_output arguments, captured once.
    let combine =
        |output: &str| combine_output(output, stderr, exit_code, profile.keep_stderr.as_ref());

    // Stage 1: strip lines
    let mut processed = apply_strip_lines(output, profile);

    // Stage 2: collapse blank lines (runs >2 → 2).
    processed = collapse_blank_lines(&processed);

    // Stage 3: truncate long lines
    if let Some(max) = profile.max_line_len {
        processed = truncate_line_width(&processed, max);
    }

    // Stage 4: line truncation (head/tail + max_lines), returning the pre-truncation output so the
    // complete content stays reachable through the spill.
    let (truncated, pre_head_tail) = apply_line_truncation(&processed, profile);
    processed = truncated;

    // Stage 5: on_empty — fallback when all output stripped
    if processed.trim().is_empty()
        && let Some(msg) = profile.on_empty
    {
        // When on_fail_msg is set, use it (fully replacing the message including the "(failed)"
        // suffix) to avoid contradictory output like "[cargo clippy: ok] (failed)".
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

    // Stage 6: output transform — replaces processed output before combine/finish. This allows
    // profiles to apply custom transformations (e.g., cargo test state machine, ls compaction) that
    // operate on the full output after standard line-level processing has been applied.
    // `standalone_only` profiles are already skipped at profile-selection time for chained
    // commands, so the transform here is always applicable.
    if let Some(transform) = profile.output_transform {
        processed = transform(&processed, exit_code);
    }

    let combined = combine(&processed);
    finish_shell_output(combined, elapsed, pre_head_tail.as_deref())
}

/// Decode raw shell output bytes into text ([`windows_text::decode`]: this platform's own reading
/// of a program's output) and strip ANSI escape sequences.
fn decode_and_strip_ansi(data: &[u8]) -> String {
    strip_ansi_escapes(&windows_text::decode(data))
}

/// Read a file the product itself had a program write — a background session's output file, the one
/// such file an agent reads back — the way the shell reads a program's output
/// ([`windows_text::decode`]). `None` for every other path, so the read tool keeps its own reading
/// of the files an agent or the owner points it at ([`bg::is_output_file`]).
pub(crate) fn decode_session_output(path: &Path, bytes: &[u8]) -> Option<String> {
    bg::is_output_file(path).then(|| windows_text::decode(bytes))
}

/// The tool-facing exit-status note: `[exit status: N]`, or `[exit status: terminated by signal]`
/// for a signal death (code `None`). Shared by the foreground and background paths.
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

/// Widest line a summarised body keeps: ten of them plus their per-line notes and the marker stay
/// inside [`TOOL_OUTPUT_BUDGET_BYTES`] with a normal workspace path in the header, so the summary
/// is not truncated again downstream — which would cut away its own omitted-lines marker. The
/// header is not counted: a clipped path would stop resolving.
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
/// their tail stops at the capture cap, so a run that outgrew it would preview a middle as its end.
/// The header counts are the file's own bytes and lines in both branches, so one file never reports
/// two sizes.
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
    // The edges are byte windows, so a line can arrive partial at either seam: the count then
    // treats that line as shown, and a seam line's "more chars" note counts only what the window
    // holds. The file the header names is exact.
    let omitted = spilled
        .lines()
        .saturating_sub(head.lines().count() + tail.lines().count());
    // A file of a few very long lines has no whole line between the two edges, so there is no count
    // to report — the gap is inside a line.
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

/// Up to `len` bytes of `path` from `start`, read as the shell reads a program's output, since the
/// file is raw bytes off the same pipes. The file stays byte-complete.
fn read_window(path: &Path, start: u64, len: u64) -> Option<String> {
    use std::io::{Read as _, Seek as _};

    let mut file = std::fs::File::open(path).ok()?;
    file.seek(std::io::SeekFrom::Start(start)).ok()?;
    let mut bytes = Vec::new();
    file.take(len).read_to_end(&mut bytes).ok()?;
    Some(decode_and_strip_ansi(&bytes))
}

/// Write `bytes` to a spill file and register the path as the current call's the instant the file
/// exists, before a byte is written: a part-written file (a full disk, a killed write) is then the
/// run's spill too, so [`cleanup_agent_spills`] removes it. A failed write removes the partial file
/// here.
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

/// Write output to a random spill file. No filtering: the bytes are written as given.
fn spill_output(output: &str) -> Option<std::path::PathBuf> {
    let filename = crate::tools::path::format_spill_filename();
    write_to_spill(output, &filename)
}

/// Spill output past `threshold_bytes` to a temp file and return a short preview of it, the full
/// text staying available through the read path. Reused by read-only tools
/// ([`crate::tools::mahbot_debug`]) to keep large result sets out of the LLM context.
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
    /// enough for the readers to take what the command wrote and for a stopped tree's pipes to
    /// close, short enough that the case costs milliseconds rather than the production bounds.
    #[cfg(unix)]
    fn short_leftover_windows() -> DrainWindows {
        DrainWindows {
            drain: Duration::from_millis(250),
            cancel: Duration::from_millis(250),
        }
    }

    /// The two windows production spends on a leftover, and the knob the drain bound reads: an
    /// operator's override of it, pinned by name so a rename cannot leave it silently unread.
    #[test]
    fn the_leftover_windows_are_the_ones_production_spends() {
        assert_eq!(
            DrainWindows::production(),
            DrainWindows {
                drain: Duration::from_secs(10),
                cancel: Duration::from_secs(2),
            }
        );
        assert_eq!(DRAIN_ENV, "MAHBOT_SHELL_DRAIN_TIMEOUT_SECS");
    }

    // Table-driven helper: a case carries its own assertions (contains, not_contains, eq) and a
    // descriptive name, so a failure shows exactly which scenario broke.

    #[derive(Default)]
    struct ShellOutputCase {
        name: &'static str,
        command: &'static str,
        stdout: &'static str,
        stderr: &'static str,
        exit_code: i32,
        elapsed_secs: f64,
        contains: &'static [&'static str],
        not_contains: &'static [&'static str],
        /// `eq`, if set, asserts `result.trim() == eq`.
        eq: Option<&'static str>,
    }

    #[derive(Default)]
    struct CargoTestFilterCase {
        name: &'static str,
        output: &'static str,
        exit_code: i32,
        contains: &'static [&'static str],
        not_contains: &'static [&'static str],
    }

    /// Run [`process_shell_output`] per case and assert its expectations: `contains` and
    /// `not_contains` against the raw result, `eq` against `result.trim()`.
    fn check_shell_output(cases: &[ShellOutputCase]) {
        for case in cases {
            let result = process_shell_output(
                case.command,
                case.stdout,
                case.stderr,
                case.exit_code,
                Duration::from_secs_f64(case.elapsed_secs),
            );
            assert_contains_not_contains(case.name, &result, case.contains, case.not_contains);
            if let Some(expected) = case.eq {
                assert_eq!(
                    result.trim(),
                    expected,
                    "[{}] expected eq {expected:?}",
                    case.name,
                );
            }
        }
    }

    // One row per command shape `process_shell_output` is asked about: the command, the raw output
    // a run would hand it, and what the formatted result must (and must not) carry.

    #[test]
    fn cargo_test_filter_cases() {
        // Cargo test output filter: the raw output a run hands it and the lines the result must
        // carry.
        let cases: &[CargoTestFilterCase] = &[
            CargoTestFilterCase {
                name: "failure block captures failures and panic message",
                output: "\n\
                    Compiling foo v1.0.0\n\
                    test test1 ... ok\n\
                    test test2 ... FAILED\n\
                    \n\
                    failures:\n\
                    \n\
                    ---- test2 stdout ----\n\
                    thread 'test2' panicked at src/lib.rs:42:\n\
                    assertion failed\n\
                    \n\
                    \n\
                    failures:\n\
                    test2\n\
                    \n\
                    test result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out\n\
                ",
                exit_code: 1,
                contains: &["test2 ... FAILED", "assertion failed", "test result:"],
                not_contains: &["Compiling", "test1 ... ok"],
            },
            CargoTestFilterCase {
                name: "all pass returns summary",
                output: "\
                    Compiling foo v1.0.0\n\
                    Checking bar v2.0.0\n\
                    test test1 ... ok\n\
                    test test2 ... ok\n\
                    \n\
                    test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n\
                ",
                exit_code: 0,
                contains: &["test result:"],
                not_contains: &["Compiling", "Checking", "test1 ... ok", "test2 ... ok"],
            },
            CargoTestFilterCase {
                name: "compile error fallback preserves errors",
                output: "\
                    Compiling foo v1.0.0\n\
                    error[E0425]: cannot find value `bar` in this scope\n\
                     --> src/lib.rs:1:5\n\
                    \n\
                    error: could not compile `foo` due to 1 previous error\n\
                ",
                exit_code: 1,
                contains: &["error[E0425]", "could not compile"],
                not_contains: &["Compiling"],
            },
            CargoTestFilterCase {
                name: "Running preserved in test output",
                output: "\
                    Compiling foo v1.0.0\n\
                    Running unittests src/lib.rs\n\
                    test test1 ... ok\n\
                    test test2 ... FAILED\n\
                    \n\
                    failures:\n\
                    \n\
                    ---- test2 stdout ----\n\
                    assertion failed\n\
                    \n\
                    failures:\n\
                    test2\n\
                    \n\
                    test result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out\n\
                ",
                exit_code: 1,
                contains: &["Running unittests", "test2 ... FAILED", "test result:"],
                not_contains: &["Compiling"],
            },
        ];
        for case in cases {
            let result = filter_cargo_test_output(case.output, case.exit_code);
            assert_contains_not_contains(case.name, &result, case.contains, case.not_contains);
        }
    }

    #[expect(clippy::too_many_lines)]
    #[test]
    fn profile_selection_cases() {
        // Profile selection and dispatch: the profile a canonical command selects, the fallback for
        // an unknown or builtin-only one, and chained commands dispatching on their first matching
        // segment.
        let cases: &[ShellOutputCase] = &[
            ShellOutputCase {
                name: "cargo --release test triggers state machine",
                command: "cargo --release test",
                eq: Some("[cargo test: ok]"),
                ..Default::default()
            },
            ShellOutputCase {
                name: "git -C /repo diff triggers git diff on_empty",
                command: "git -C /repo diff",
                contains: &["no changes"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "unknown tool falls through to generic",
                command: "some_obscure_tool --flag",
                stdout: "some\nrandom\noutput\n",
                contains: &["some", "output"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "empty command uses fallback",
                command: "",
                stdout: "hello world",
                contains: &["hello"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "builtins-only falls through to generic",
                command: "cd .. && cd /tmp",
                stdout: "some output",
                contains: &["some output"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "chained command selects first matching profile (pnpm install)",
                command: "cd frontend && pnpm install && pnpm build",
                stdout: "Already up to date\nsome output\n",
                not_contains: &["Already up to date"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "chained cargo test falls through to GEN_FALLBACK",
                command: "cd project && cargo test",
                stdout: "Compiling foo v1.0.0\ntest test1 ... ok\ntest test2 ... FAILED\n\nfailures:\n\n---- test2 stdout ----\npanic!\n\nfailures:\n    test2\n\ntest result: FAILED. 1 passed; 1 failed\n",
                exit_code: 1,
                contains: &["test2 ... FAILED", "Compiling", "test1 ... ok"],
                ..Default::default()
            },
            // Regression: a chained cargo test with compile errors and exit_code=0 must NOT produce
            // the misleading "[cargo test: ok]".
            ShellOutputCase {
                name: "chained cargo test compile error regression",
                command: "cargo test --lib || true",
                stdout: "",
                stderr: "error[E0425]: cannot find value `x` in this scope\n  --> src/lib.rs:2:21\n   |\n2 |     let y = x + 1;\n   |             ^ not found in this scope\n",
                exit_code: 0,
                not_contains: &["[cargo test: ok]"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "chained git log preserves content",
                command: "cd repo && git log --oneline",
                stdout: "commit abc123\nAuthor: test\nDate:   Mon Jan 1\n\n    initial commit\n",
                contains: &["commit", "Author"],
                ..Default::default()
            },
            // Regression: newline splitting changes `is_chained`, which disables standalone_only
            // transforms (compact_ls, the cargo test machine) for multi-line commands — raw output
            // must pass through.
            ShellOutputCase {
                name: "multi-line ls skips compact_ls (newline = chained)",
                command: "ls -la\ncat README.md",
                stdout: "total 8\n-rw-r--r--  1 user  group  2048 May 21 10:00 file.txt\n",
                contains: &["total 8", "file.txt"],
                not_contains: &["Summary:"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "multi-line cargo test skips state machine",
                command: "cargo test --lib\ncat notes.txt",
                stdout: "Compiling foo v1.0.0\ntest test1 ... ok\ntest result: ok. 1 passed; 1 failed\n",
                contains: &["Compiling foo", "test1 ... ok", "test result:"],
                not_contains: &["[cargo test: ok]"],
                ..Default::default()
            },
            // Heredoc bodies are removed before segmentation, so a heredoc command stays a single
            // segment and keeps its profile (the cargo test machine still applies).
            ShellOutputCase {
                name: "heredoc command stays single segment for profile selection",
                command: "cargo test --lib <<EOF\nbody\nEOF",
                stdout: "test test1 ... ok\ntest result: ok. 1 passed; 0 failed\n",
                eq: Some("test result: ok. 1 passed; 0 failed"),
                ..Default::default()
            },
            // Regression: a heredoc whose UNQUOTED body contains a command substitution emits it as
            // its own segment (bash executes `$()` in unquoted bodies), so the command becomes
            // chained and standalone-only profiles are skipped.
            ShellOutputCase {
                name: "heredoc with substitution body becomes chained",
                command: "cargo test --lib <<EOF\n$(echo hi)\nEOF",
                stdout: "Compiling foo v1.0.0\ntest test1 ... ok\ntest result: ok. 1 passed; 0 failed\n",
                contains: &["Compiling foo", "test1 ... ok", "test result:"],
                not_contains: &["[cargo test: ok]"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "npx eslint selects eslint profile",
                command: "npx eslint .",
                contains: &["[eslint: ok]"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "npx prettier selects prettier profile",
                command: "npx prettier --check file.js",
                stdout: "unchanged",
                contains: &["unchanged"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "npx tsc selects tsc profile",
                command: "npx tsc --noEmit",
                contains: &["[tsc: ok]"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "npx vitest selects vitest profile",
                command: "npx vitest --run",
                stdout: "stdout: Tests passed\nPASS src/test.ts\n",
                // Vitest profile strips "PASS" prefixed lines but keeps "stdout:" lines
                not_contains: &["PASS"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "npx with flags before subcommand selects eslint profile",
                command: "npx --yes eslint .",
                contains: &["[eslint: ok]"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "unknown npx tool falls through to generic",
                command: "npx some_obscure_tool --flag",
                stdout: "some\nrandom\noutput\n",
                contains: &["some", "output"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "git diff no changes via on_empty",
                command: "git diff",
                contains: &["no changes"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "docker build success via on_empty",
                command: "docker build -t myimage .",
                stdout: "Step 1/3 : FROM alpine\n ---> abc123\nStep 2/3 : RUN echo hi\n ---> Using cache\nStep 3/3 : CMD [\"sh\"]\n ---> def456\nSuccessfully built abc123\nSuccessfully tagged myimage:latest\n",
                contains: &["[docker"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "git log preserves content",
                command: "git log --oneline",
                stdout: "commit abc123\nAuthor: test\nDate:   Mon Jan 1\n\n    initial commit\n\ncommit def456\nAuthor: test\nDate:   Tue Jan 2\n\n    second commit\n\n",
                contains: &["commit", "Author"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "generic pipeline: strips ANSI, preserves content",
                command: "unknown",
                stdout: "Compiling foo v1.0.0 (/tmp)\nCompiling bar v2.0.0 (/tmp)\nresult: ok\nline1\nline2\nline3\nline3\nline3\nline3\nline3\nline3\nline3\n",
                contains: &["Compiling", "result: ok"],
                not_contains: &["\x1B["],
                ..Default::default()
            },
            ShellOutputCase {
                name: "du strips blank lines",
                command: "du -sh",
                stdout: "1.0K\t./file1\n\n2.0K\t./file2\n\n\n3.0K\t./file3",
                not_contains: &["\n\n"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "make strips directory noise",
                command: "make",
                stdout: "make[1]: Entering directory `/tmp'\nmake[1]: Leaving directory `/tmp'\ncc -c file.c\nNothing to be done",
                not_contains: &["Entering directory", "Nothing to be done"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "rsync success shows transfer summary",
                command: "rsync -avz source/ dest/",
                stdout: "building file list ... done\nsent 100 bytes  received 50 bytes\n\ntotal size is 98765  speedup is 658.43\n",
                contains: &["building file list", "total size is", "98765"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "tsc on empty returns ok",
                command: "tsc --noEmit",
                eq: Some("[tsc: ok] (0.0s)"),
                ..Default::default()
            },
            ShellOutputCase {
                name: "tsc on empty shows timing",
                command: "tsc --noEmit",
                elapsed_secs: 3.2,
                contains: &["(3.2s)"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "docker strips build steps and shows on_empty",
                command: "docker build -t myapp .",
                stdout: "Step 1/10 : FROM node:18\nStep 2/10 : WORKDIR /app\n ---> Using cache\nSuccessfully built abc123\nSuccessfully tagged myapp:latest\n",
                contains: &["[docker: ok]"],
                not_contains: &["Step "],
                ..Default::default()
            },
            ShellOutputCase {
                name: "gh strips warning noise, preserves output",
                command: "gh pr create --fill",
                stdout: "  \n - some detail\nwarning: consider updating gh\n✓ Created pull request\n",
                contains: &["Created pull request"],
                not_contains: &["warning:"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "terraform shows no changes message",
                command: "terraform plan",
                stdout: "data.aws_region.current: Refreshing state...\nNo changes. Your infrastructure matches the configuration.\n",
                contains: &["No changes", "infrastructure matches"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "pytest strips collected count",
                command: "pytest",
                stdout: "============================= test session starts ==============================\ncollected 5 items\n\n.test..\n\n============================== 5 passed ==============================\n",
                not_contains: &["collected"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "python -m pytest falls through to generic (collected preserved)",
                command: "python -m pytest tests/",
                stdout: "============================= test session starts ==============================\ncollected 5 items\n\n.test..\n\n============================== 5 passed ==============================\n",
                contains: &["collected"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "poetry run pytest falls through to generic (collected preserved)",
                command: "poetry run pytest tests/",
                stdout: "============================= test session starts ==============================\ncollected 5 items\n\n.test..\n\n============================== 5 passed ==============================\n",
                contains: &["collected"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "empty directory shows (empty)",
                command: "ls -la",
                stdout: "total 0\ndrwxr-xr-x  2 user  group  64 May 21 10:00 .\ndrwxr-xr-x  3 user  group  96 May 21 10:00 ..\n",
                eq: Some("(empty)"),
                ..Default::default()
            },
            ShellOutputCase {
                name: "mixed files and dirs shows summary",
                command: "ls -la",
                stdout: "total 32\ndrwxr-xr-x  5 user  group   160 May 21 10:00 .\ndrwxr-xr-x  3 user  group    96 May 21 10:00 ..\n-rw-r--r--  1 user  group  2048 May 21 10:00 main.rs\n-rw-r--r--  1 user  group  4096 May 21 10:00 lib.rs\ndrwxr-xr-x  2 user  group    64 May 21 10:00 src\nlrwxr-xr-x  1 user  group     5 May 21 10:00 link -> target\n",
                contains: &["src/", "main.rs", "lib.rs", "Summary:"],
                not_contains: &["link -> target"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "dotless files classified as no ext",
                command: "ls -la",
                stdout: "total 16\n-rw-r--r--  1 user  group  1024 May 21 10:00 Makefile\n-rw-r--r--  1 user  group  2048 May 21 10:00 README\n-rw-r--r--  1 user  group   512 May 21 10:00 .gitignore\n-rw-r--r--  1 user  group  1024 May 21 10:00 main.rs\n",
                contains: &["Makefile", "README", "no ext", ".rs"],
                not_contains: &[".Makefile", ".README"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "plain ls passes through without compaction",
                command: "ls",
                stdout: "Cargo.toml\nCargo.lock\nsrc\ntarget\nREADME.md\n",
                contains: &["Cargo.toml", "src"],
                not_contains: &["(empty)", "Summary:"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "chained ls skips compact_ls",
                command: "ls -l && echo done",
                stdout: "total 8\n-rw-r--r--  1 user  group  1024 May 21 10:00 foo\n-rw-r--r--  1 user  group  2048 May 21 10:00 bar\ndone\n",
                contains: &["done"],
                not_contains: &["Summary:"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "piped ls skips compact_ls",
                command: "ls -l | head -5",
                stdout: "total 8\n-rw-r--r--  1 user  group  1024 May 21 10:00 foo\n-rw-r--r--  1 user  group  2048 May 21 10:00 bar\n",
                contains: &["total 8"],
                not_contains: &["Summary:"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "cargo build strips Compiling, preserves errors",
                command: "cargo build",
                stdout: "Compiling foo v1.0.0 (/tmp)\nCompiling bar v2.0.0 (/tmp)\n   Compiling baz v3.0.0 (/tmp)\nerror[E0425]: cannot find value\n\nFor more information about this error, try `rustc --explain E0425`.\nerror: could not compile `foo` due to 1 previous error",
                exit_code: 1,
                contains: &["error[E0425]", "could not compile"],
                not_contains: &["Compiling foo"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "cargo check strips Checking lines",
                command: "cargo check",
                stdout: "    Checking foo v1.0.0\n    Checking bar v2.0.0\n    warning: unused import\n\nwarning: 1 warning emitted\n\n    Finished `dev` profile [unoptimized] target\n",
                not_contains: &["Checking"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "cargo build strips Compiling and Finished on success",
                command: "cargo build",
                stdout: "   Compiling foo v1.0.0\n   Compiling bar v2.0.0\n    Finished dev [unoptimized]\n",
                not_contains: &["Compiling", "Finished"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "absolute cargo check strips Compiling",
                command: "/usr/local/bin/cargo check",
                stdout: "   Compiling foo v1.0.0\nwarning: unused import\n",
                not_contains: &["Compiling"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "chained cargo build strips Compiling, preserves errors",
                command: "cd project && cargo build",
                stdout: "   Compiling foo v1.0.0\n   Compiling bar v2.0.0\nerror[E0425]: cannot find value\n",
                exit_code: 1,
                contains: &["error[E0425]"],
                not_contains: &["Compiling"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "cargo build keeps stderr warnings on success",
                command: "cargo build",
                stdout: "   Compiling foo v1.0.0\n    Finished\n",
                stderr: "warning: unused import: `std::fs`\n  --> src/main.rs:1:5\n",
                contains: &["warning:"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "cargo clippy failure shows on_fail_msg (no (failed) suffix)",
                command: "cargo clippy",
                exit_code: 1,
                eq: Some("[cargo clippy: failed] (0.0s)"),
                ..Default::default()
            },
            ShellOutputCase {
                name: "cargo clippy failure filters progress lines from stderr",
                command: "cargo clippy",
                stderr: "    Checking mahbot v0.1.0 (/Users/user/mahbot)\nwarning: unused import: `std::fs`\n  --> src/main.rs:1:5\n",
                exit_code: 1,
                contains: &["warning:", "[cargo clippy: failed]"],
                not_contains: &["Checking mahbot"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "cargo clippy failure omits stderr when no keep_stderr match",
                command: "cargo clippy",
                stderr: "    Checking mahbot v0.1.0\n    Finished dev [unoptimized]\n",
                exit_code: 1,
                eq: Some("[cargo clippy: failed] (0.0s)"),
                not_contains: &["Checking", "stderr:"],
                ..Default::default()
            },
            ShellOutputCase {
                name: "cargo build failure shows on_fail_msg (no (failed) suffix)",
                command: "cargo build",
                exit_code: 1,
                eq: Some("[cargo: failed] (0.0s)"),
                ..Default::default()
            },
            ShellOutputCase {
                name: "cargo build success still shows ok (backward compat)",
                command: "cargo build",
                eq: Some("[cargo: ok] (0.0s)"),
                ..Default::default()
            },
            ShellOutputCase {
                name: "a credential-shaped line reaches the agent exactly as printed",
                command: "echo test",
                stdout: "API_KEY=sk-1234567890\n",
                contains: &["API_KEY=sk-1234567890"],
                ..Default::default()
            },
        ];
        check_shell_output(cases);
    }

    #[test]
    fn mahbot_surface_lines_bypass_the_line_cap() {
        // The chrome CLI emits ONE line of JSON; its profile must not apply GEN_FALLBACK's 500-byte
        // line cap, which would truncate the envelope mid-JSON and drop the page content.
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

        // `mahbot jobs status` prints a record's answer whole — head/tail would cut it and the line
        // cap would shred it, which is the one thing that command promises not to do. Kept under
        // the tool budget so the answer itself (not the spill hint) is what the agent receives.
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
            "mahbot jobs status --id abcdefghij",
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

    /// The reduced fallback still carries no credential-looking name: it is what the product's own
    /// internal work runs in, and the stand-in for an agent's command until the owner's environment
    /// is read.
    #[test]
    fn fallback_env_vars_carry_the_essentials_and_no_credentials() {
        for var in FALLBACK_ENV_VARS {
            let lower = var.to_lowercase();
            assert!(
                !lower.contains("key") && !lower.contains("secret") && !lower.contains("token")
            );
        }
        assert!(FALLBACK_ENV_VARS.contains(&"PATH"));
        assert!(FALLBACK_ENV_VARS.contains(&"HOME") || FALLBACK_ENV_VARS.contains(&"USERPROFILE"));
        assert!(FALLBACK_ENV_VARS.contains(&"TERM"));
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

    /// With no snapshot the child gets exactly the reduced fallback: baseline values for its names
    /// and nothing from this process's environment.
    ///
    /// `#[serial]`: another lane's snapshot is process-global, and this lane asserts its absence.
    #[cfg(unix)]
    #[serial_test::serial(shell_env)]
    #[tokio::test]
    async fn build_shell_command_falls_back_until_the_owner_environment_is_read() {
        crate::shell_env::set_snapshot(None);

        let tmp = TempDir::new().expect("tempdir");
        let vars = shell_env_vars(tmp.path()).await;

        assert!(
            vars.contains_key("HOME"),
            "HOME must be in the fallback env"
        );
        assert!(
            vars.contains_key("PATH"),
            "PATH must be in the fallback env"
        );

        // Parent-process env vars outside the fallback list must NOT leak. CARGO_HOME is commonly
        // set but is not in the list.
        assert!(
            !vars.contains_key("CARGO_HOME"),
            "CARGO_HOME must not leak into the child env: {vars:?}"
        );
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
        // follows it as its own paragraph.
        assert_eq!(
            output.lines().collect::<Vec<_>>(),
            ["a; echo pwned", "", "[exit status: 3]"]
        );
        // An output that fits creates nothing.
        assert_eq!(std::fs::read_dir(&spill_dir).map_or(0, Iterator::count), 0);
    }

    /// A direct run past the inline budget keeps every byte it printed — output beyond the capture
    /// cap included — in a file under the directory its caller named, and shows only the spill
    /// summary; two runs never share a file, and the run-end cleanup leaves nothing behind.
    #[cfg(unix)]
    #[tokio::test]
    async fn run_program_with_timeout_spills_complete_output() {
        /// A unique spill owner, so the run-end cleanup this test calls itself can only reach files
        /// this test made.
        const OWNER: &str = "test_spill_owner";

        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some(OWNER.to_string()), async {
                let tmp = TempDir::new().expect("tempdir");
                let ws = crate::workspace::test_ws(tmp.path());
                let spill_dir = ws.as_path().join("generated");

                let mut paths: Vec<String> = Vec::new();
                for _ in 0..2 {
                    // More than the per-stream capture cap, so the captured streams alone could not
                    // hold it.
                    let output = run_program_with_timeout(
                        ws.as_path(),
                        Path::new("/bin/sh"),
                        &sh_args("seq 1 120000; exit 3"),
                        &[],
                        "the test program",
                        &spill_dir,
                    )
                    .await
                    .expect("a completed run");
                    assert!(output.contains("[Output saved to "));
                    // The run's status still follows a spilled result, as it follows an inline one.
                    assert_eq!(output.lines().last(), Some("[exit status: 3]"));
                    let path = output
                        .lines()
                        .find_map(|line| line.strip_circumfix("[view with: read ", ']'))
                        .expect("a view hint naming the file");
                    assert!(Path::new(path).starts_with(&spill_dir));
                    paths.push(path.to_string());
                }

                // One run's file never lands on another's path.
                assert_ne!(paths[0], paths[1]);
                for path in &paths {
                    let file = std::fs::read_to_string(path).expect("the complete output");
                    assert!(file.len() > SHELL_PIPE_READ_CAP);
                    assert_eq!(file.lines().count(), 120_000);
                    assert_eq!(file.lines().next(), Some("1"));
                    assert_eq!(file.lines().last(), Some("120000"));
                }

                // A file of very long lines: the preview stays inside the inline budget it mirrors,
                // so a later truncation cannot cut away its own omitted-lines marker.
                let long = TempDir::new().expect("tempdir");
                let long_ws = crate::workspace::test_ws(long.path());
                let long_dir = long_ws.as_path().join("generated");
                let output = run_program_with_timeout(
                    long_ws.as_path(),
                    Path::new("/bin/sh"),
                    &sh_args(
                        "awk 'BEGIN { line = \"\"; while (length(line) < 2000) line = line \"x\"; \
                         for (i = 0; i < 20; i++) print line }'",
                    ),
                    &[],
                    "the test program",
                    &long_dir,
                )
                .await
                .expect("a completed run");
                assert!(output.len() <= TOOL_OUTPUT_BUDGET_BYTES, "{}", output.len());
                assert!(output.contains("10 lines omitted"), "{output}");
                assert!(output.contains("more chars on this line"));
                let path = output
                    .lines()
                    .find_map(|line| line.strip_circumfix("[view with: read ", ']'))
                    .expect("a view hint naming the file");
                assert!(Path::new(path).starts_with(&long_dir));
                let file = std::fs::read_to_string(path).expect("the complete output");
                assert_eq!(file.lines().count(), 20);
                assert_eq!(file.lines().next().map(str::len), Some(2000));
                paths.push(path.to_string());

                // Owner-deletes-at-end: the caller's workspace keeps no file (the product's own
                // `generated/` folder stays, as it does for media).
                cleanup_agent_spills(OWNER);
                for path in &paths {
                    assert!(!Path::new(path).exists());
                }
                for dir in [&spill_dir, &long_dir] {
                    assert_eq!(std::fs::read_dir(dir).map_or(0, Iterator::count), 0);
                }
            })
            .await;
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

        // A non-zero exit is a failed outcome whose output is still just the program's own text.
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

        // Whitespace-only output still counts as reported — the raw streams decide, not the trimmed
        // text.
        let out = run_program_outcome(
            ws.as_path(),
            Path::new("/bin/sh"),
            &sh_args("printf '\\n'"),
            &[],
        )
        .await;
        assert!(out.has_output);

        // ... and so does escape-sequence-only output, even though the ANSI strip leaves nothing
        // readable.
        let out = run_program_outcome(
            ws.as_path(),
            Path::new("/bin/sh"),
            &sh_args("printf '\\033[32m\\033[0m'"),
            &[],
        )
        .await;
        assert!(out.has_output);
        assert!(out.output.is_empty(), "got: {}", out.output);

        // stderr alone counts as output.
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

    /// A stream longer than the head holds keeps its end: a run's verdict is written last, so it
    /// may not lose to its own progress where it says how it ended.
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

    /// One invocation of the shell tool and what its answer must carry.
    struct ShellInvocationCase {
        name: &'static str,
        command: &'static str,
        contains: &'static [&'static str],
    }

    /// The shell tool's answer for a command: the call is `Ok`, the output is the command's, and a
    /// non-zero exit still reaches the model as its own status note — one table over the
    /// invocations.
    #[tokio::test]
    async fn shell_tool_reports_output_and_status_cases() {
        let cases: &[ShellInvocationCase] = &[
            ShellInvocationCase {
                name: "an allowed command prints its output",
                command: "echo hello",
                contains: &["hello"],
            },
            // `test -f` exits 1 when the file does not exist and prints nothing; with `echo` this
            // is stdout plus a non-zero exit without triggering a command-specific filter profile.
            #[cfg(unix)]
            ShellInvocationCase {
                name: "stdout with a non-zero exit is a success",
                command: "echo partial; test -f nonexistent_file_xyz",
                contains: &["partial", "[exit status: 1]"],
            },
            ShellInvocationCase {
                name: "a failing command reports its exit and its error",
                command: "ls nonexistent_dir_xyz",
                contains: &["[exit status: 1]", "nonexistent_dir_xyz"],
            },
        ];
        for case in cases {
            let tmp = TempDir::new().expect("tempdir");
            let result = ShellTool::new(ShellMode::Full)
                .execute(&test_ws(tmp.path()), json!({"command": case.command}))
                .await;
            assert!(result.is_ok(), "{}: {result:?}", case.name);
            let output = result.unwrap();
            for needle in case.contains {
                assert!(
                    output.contains(needle),
                    "{}: {output:?} lacks {needle:?}",
                    case.name
                );
            }
        }
    }

    /// The unfiltered reading is the command's own output: every captured line, in order, and no
    /// exit-status note — the caller reads the status from the returned code and builds its own
    /// record from the text.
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

    /// A stopped unfiltered run's message carries the excerpt, so a failure printed early survives.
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

        // The read tool can read the output file (temp-area allowlist covers the .agent directory)
        // — no allowlist changes were needed.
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
        // Grace 0: SIGTERM and SIGKILL land back-to-back — the tool's stop is what is under test,
        // not the grace it spends.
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
    async fn background_stop_and_background_conflict_errors() {
        let tmp = TempDir::new().expect("tempdir");
        let ws = test_ws(tmp.path());
        let sessions = std::sync::Arc::new(BackgroundSessions::default());

        let err = execute_with_bg_registry(
            &ShellTool::new(ShellMode::Full),
            &ws,
            json!({"command": "echo hi", "background": true, "stop": "/tmp/.agent/bg_0000.out"}),
            &sessions,
        )
        .await
        .expect_err("stop + background must be rejected");
        assert!(
            err.to_string().contains("cannot be combined"),
            "error message: {err}"
        );
    }

    #[tokio::test]
    async fn background_unavailable_without_agent_context() {
        // No task-local registry (management diagnostics / tests context): background mode must
        // fail loudly instead of leaking a process.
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
    /// process group) and waits, writing the sleep's pid to `grandchild.pid` in `dir`. Returns that
    /// file and the command.
    #[cfg(unix)]
    fn run_with_backgrounded_sleep(dir: &TempDir) -> (std::path::PathBuf, tokio::process::Command) {
        let pid_path = dir.path().join("grandchild.pid");
        let cmd_str = format!(
            "sleep 999 & echo $! > {}; wait",
            pid_path.to_str().expect("valid utf-8 path")
        );
        (pid_path, build_shell_command(&cmd_str, dir.path()))
    }

    /// The pid the shell wrote for that sleep, once the run has been stopped.
    #[cfg(unix)]
    fn stopped_grandchild(pid_path: &std::path::Path) -> i32 {
        std::fs::read_to_string(pid_path)
            .expect("grandchild PID file must exist — grandchild was launched")
            .trim()
            .parse()
            .expect("valid PID from file")
    }

    /// A run whose tree outgrows the memory ceiling is ended like a stop and reported as a memory
    /// failure, never as a timeout. The ceiling is a tiny injected value, never the real 80%, and
    /// the memory is allocated inside the command, so the test process itself allocates nothing
    /// near RAM.
    ///
    /// The memory lives in a backgrounded *subshell*, not the direct child, so the sample must
    /// reach a descendant.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_run_over_the_memory_ceiling_is_killed_and_reported() {
        /// The injected ceiling: small enough that the command below crosses it long before the
        /// machine's 80%.
        const CEILING: u64 = 16 * 1024 * 1024;
        /// What the subshell holds: 64 MiB, four times the ceiling and nothing against physical
        /// RAM. Non-NUL bytes matter — a NUL is dropped by the shell and would never be counted.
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

        // The reported failure's shape: the memory sentence first, then the timeout block's fields,
        // never a timeout's wording.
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

    /// A stop ends the command's whole tree, not only its direct child: the timeout path ends the
    /// run's containment, so a backgrounded grandchild dies with it (the unix arm of
    /// [`Tree::terminate`]).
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

    /// A run that is torn down (its future dropped — an abandoned call, a force-cancelled drain)
    /// takes its whole process tree with it: the kill-on-drop guard fires.
    #[cfg(unix)]
    #[tokio::test]
    async fn dropping_the_run_kills_the_command_process_tree() {
        let dir = TempDir::new().expect("tempdir");
        let (pid_path, mut cmd) = run_with_backgrounded_sleep(&dir);

        // The timeout drops the run's future, exactly as an aborted task does. The run cannot have
        // ended by then: its drain bound is 5 s and a backgrounded sleep holds the pipe.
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
    /// run started, at the detection: the call is a plain completed command — its own exit status
    /// and the output collected up to then — and nothing is left behind.
    #[cfg(unix)]
    #[tokio::test]
    async fn output_drain_stops_the_leftover_it_detects() {
        let dir = TempDir::new().expect("tempdir");
        let pid_path = dir.path().join("bg.pid");
        let pid_path_str = pid_path.to_str().expect("valid utf-8 path");

        // The command exits immediately; the backgrounded subshell inherits stdout/stderr, so EOF
        // never arrives.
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

    /// Short-lived backgrounded jobs that finish within the drain bound keep working: the drain
    /// completes.
    #[cfg(unix)]
    #[tokio::test]
    async fn output_drain_completes_for_short_lived_background_job() {
        let dir = TempDir::new().expect("tempdir");
        let mut cmd = build_shell_command("echo done; sleep 0.2 &", dir.path());
        let result = run_command_with_timeout(
            &mut cmd,
            Some(Duration::from_secs(30)),
            DrainWindows::with_drain(Duration::from_secs(5)),
            mem::default_limit(),
            RunOwner::Agent,
            LeftoverPolicy::Command,
            None,
        )
        .await;
        let ShellRunResult::Completed { stdout, .. } = result else {
            panic!("expected Completed, got {result:?}");
        };
        assert!(String::from_utf8_lossy(&stdout).contains("done"));
    }

    /// A leftover holding only ONE pipe (stdout EOFs, stderr hangs) still reports the completed
    /// side and the command's own status, and the run does not wait for the leftover. Which arm the
    /// stop lands in depends on whether the killed holder's pipe closed inside the grace — a
    /// wall-clock race under load — so the assertions are on what the run reports and on the holder
    /// actually dying, never on that arm.
    #[cfg(unix)]
    #[tokio::test]
    async fn output_drain_keeps_the_completed_side_of_a_stopped_leftover() {
        let dir = TempDir::new().expect("tempdir");
        let pid_path = dir.path().join("bg.pid");
        let pid_path_str = pid_path.to_str().expect("valid utf-8 path");
        // The backgrounded sleep redirects stdout (releasing that pipe → EOF) but inherits stderr
        // past the bound.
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
    /// A clean run is not retroactively a failure, and a non-zero one keeps its own verdict.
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

    /// A command that exited 0 while a leftover held its output is a plain SUCCESS through the
    /// tool: the leftover is stopped at the detection, so the call is the command's own output and
    /// status.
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
    /// call keeps its note plus the command's own status and output. `set -m` puts the job in its
    /// own process group, which the group kill cannot reach; only a host whose `sh` honours job
    /// control in `-c` can stage it.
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

        // Nothing outlives the test: the escapee is killed by its own pid before anything can
        // panic.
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

    /// A stop that took is not an incident: only the residual case writes the durable warning row
    /// ([`crate::logs::record_stray_event`]), so a stopped leftover leaves the log store as it
    /// found it.
    #[cfg(unix)]
    #[serial_test::serial(provider)] // the telemetry store seam is process-global
    #[tokio::test]
    async fn a_stopped_leftover_writes_no_warning_row() {
        let (store, _store_tmp) = crate::open_test_store!(crate::logs::LogStore, "log");
        let _seam = crate::util::test::install_test_log_store(store.clone());
        // The seam is live: one row of our own reaches the store by the very path a leftover's
        // warning takes.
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

    /// The shell-sourced warning rows the log store holds for one workspace name — what a reported
    /// leftover leaves behind ([`crate::logs::record_stray_event`]).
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
    /// the grace is a stop that took, and one still held is the residual case
    /// ([`Readers::retain_pending`]).
    #[tokio::test]
    async fn a_stop_takes_only_when_the_channel_closes() {
        // Both cases below pay the grace — one waiting for it to pass — and how long it is is not
        // what either asserts: 250 ms is far past the 50 ms the closing writer needs.
        let grace = Duration::from_millis(250);
        let cancel = tokio_util::sync::CancellationToken::new();

        // Nothing holds this pipe's write end past the grace: EOF arrives, so the stop took.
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

        // This one's write end stays open for the whole grace: the residual case, which keeps the
        // reader draining for the leftover that holds it.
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
    /// `~/.npm-global/bin`, Homebrew on macOS) and honors `$CARGO_HOME`. It is the fallback — for
    /// internal work and an unread owner environment — not the owner's own `PATH`, which replaces
    /// it once read.
    #[test]
    fn resolved_shell_path_covers_tool_dirs() {
        #[cfg(unix)]
        {
            let path = resolved_shell_path();
            assert!(
                path.contains(".npm-global/bin"),
                "PATH should include ~/.npm-global/bin for globally installed npm tools: {path}"
            );
            // Belt-and-suspenders: ~/.cargo/bin is always added regardless of $CARGO_HOME, so it
            // appears in both cases.
            assert!(
                path.contains(".cargo/bin"),
                "PATH should include ~/.cargo/bin: {path}"
            );
            assert!(
                path.contains(".local/bin"),
                "PATH should include the per-user programs directory ~/.local/bin, where the product installs itself: {path}"
            );
            // The extra tool directories are prepended to the portable baseline, so a developer
            // tool resolves first.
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
            // $CARGO_HOME/bin and ~/.cargo/bin must deduplicate when they are the same directory.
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
    fn canonical_command_cases() {
        // Each case is (input, expected_output), grouped by theme; adding one is a line, with a
        // comment why.
        let cases: &[(&str, &str)] = &[
            ("/usr/local/bin/cargo build", "cargo build"),
            ("git -C /repo diff", "git diff"),
            ("git -c user.name=me log", "git log"),
            ("git -- diff", "git diff"), // -- is treated as a flag and skipped
            ("sudo cargo build", "cargo build"),
            ("sudo -E cargo build", "cargo build"), // -E flag between prefix and command
            ("sudo --preserve-env cargo build", "cargo build"), // --preserve-env flag
            ("sudo -E git -C /repo diff", "git diff"), // compound: multiple flags + subcommand
            ("time -v cargo test", "cargo test"),   // -v flag skipped
            ("cd", ""),                             // all shell prefixes, no command → empty
            ("cd ..", ".."), // path segment only — won't match anything but shouldn't crash
            ("pnpm install", "pnpm install"),
            ("yarn add foo", "yarn add"),
            ("cargo test --lib", "cargo test"),
            ("cargo --release build", "cargo build"),
            // Only flags without values are skipped for non-git commands: --release and --verbose
            // take none.
            ("cargo --release --verbose build", "cargo build"),
            // `+nightly`-style toolchain specifiers and `2>&1`/`1>&2` suffixes must never become
            // the subcommand.
            ("cargo +nightly build", "cargo build"),
            ("cargo +stable check", "cargo check"),
            ("cargo build 2>&1", "cargo build"),
            ("cargo --version 2>&1", "cargo"),
            ("git --version 2>&1", "git"),
            ("git status 2>&1", "git status"),
            ("CC=gcc make", "make"), // env assignment before command
            ("VAR=val cargo check", "cargo check"),
            ("CC=gcc CXX=g++ make -j4", "make"), // multiple env assignments
            ("CC=gcc", ""),                      // only env assignments, no command
            ("sudo CC=gcc make", "make"),        // prefix + env assignment + command
            // These cases document why `python -m pytest` and `poetry run pytest` cannot match the
            // pytest profile: `-m` is stripped, leaving "python pytest", and `run` is read as
            // poetry's subcommand, leaving "poetry run".
            ("python -m pytest tests/", "python pytest"),
            ("poetry run pytest tests/", "poetry run"),
            // npx is a shell prefix, stripped before extraction, so tool-specific profiles (eslint,
            // prettier, vitest) match instead of the generic npx catch-all.
            ("npx eslint", "eslint"),
            ("npx eslint .", "eslint ."),
            ("npx eslint --fix .", "eslint ."),
            ("npx --yes eslint .", "eslint ."),
            ("npx prettier --check file.js", "prettier file.js"),
            ("npx vitest --run", "vitest"),
            ("npx tsc --noEmit", "tsc"),
            (
                "npx --yes create-react-app my-app",
                "create-react-app my-app",
            ),
        ];
        for &(input, expected) in cases {
            assert_eq!(
                canonical_command(input),
                expected,
                "canonical_command({input:?})",
            );
        }
    }

    // Pure quote-tracking state machine — escape handling is caller's concern.

    type QuoteStep = (char, bool, bool, bool);

    #[test]
    fn check_outside_quotes_cases() {
        // Each case: (name, &[(char, expected_return, in_single, in_double)])
        let cases: &[(&str, &[QuoteStep])] = &[
            ("normal char outside", &[('a', true, false, false)]),
            (
                "single quote blocks",
                &[
                    ('\'', false, true, false),
                    ('>', false, true, false),
                    ('\'', false, false, false),
                    ('>', true, false, false),
                ],
            ),
            (
                "double quote blocks",
                &[
                    ('"', false, false, true),
                    ('>', false, false, true),
                    ('"', false, false, false),
                    ('>', true, false, false),
                ],
            ),
            (
                "single inside double",
                &[('"', false, false, true), ('\'', false, false, true)],
            ),
            (
                "double inside single",
                &[('\'', false, true, false), ('"', false, true, false)],
            ),
        ];

        for (name, steps) in cases {
            let (mut s, mut d) = (false, false);
            for (i, &(ch, exp_out, exp_s, exp_d)) in steps.iter().enumerate() {
                let result = check_outside_quotes(ch, &mut s, &mut d);
                assert_eq!(
                    result, exp_out,
                    "{name} step {i}: check_outside_quotes({ch:?}) returned {result}, expected {exp_out}",
                );
                assert_eq!(
                    s, exp_s,
                    "{name} step {i}: after {ch:?}, in_single={s}, expected {exp_s}",
                );
                assert_eq!(
                    d, exp_d,
                    "{name} step {i}: after {ch:?}, in_double={d}, expected {exp_d}",
                );
            }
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

    struct FinishCase {
        name: &'static str,
        combined: &'static str,
        elapsed: Duration,
        pre: Option<&'static str>,
        check: &'static [&'static str], // all must be contained in result
        eq: Option<&'static str>,
    }

    #[test]
    fn finish_shell_output_cases() {
        let cases: &[FinishCase] = &[
            FinishCase {
                name: "passes input through",
                combined: "plain output",
                elapsed: Duration::ZERO,
                pre: None,
                check: &[],
                eq: Some("plain output"),
            },
            FinishCase {
                name: "spills the pre-truncation output",
                combined: "plain output",
                elapsed: Duration::ZERO,
                pre: Some("x"),
                check: &["[Output saved to"],
                eq: None,
            },
            FinishCase {
                name: "appends elapsed timing",
                combined: "plain output",
                elapsed: Duration::from_secs(5),
                pre: None,
                check: &["[took 5.0s]", "plain output"],
                eq: None,
            },
        ];
        for case in cases {
            // For the pre-truncation spill path: repeat the string past TOOL_OUTPUT_BUDGET_BYTES to
            // trigger the spill in `finish_shell_output`, and verify the spill hint is appended.
            let pre_owned = case.pre.map(|s| s.repeat(TOOL_OUTPUT_BUDGET_BYTES + 1));
            let result = finish_shell_output(
                case.combined.to_string(),
                case.elapsed,
                pre_owned.as_deref(),
            );
            assert_contains_not_contains(case.name, &result, case.check, &[]);
            if let Some(expected) = case.eq {
                assert_eq!(result.trim(), expected, "[{}] expected eq", case.name);
            }
        }
    }

    /// The Windows-only refusal decision, driven directly: the serve decision's own refusal, a
    /// rewrite the read-only guard rejected, and `None` everywhere else — on unix in particular.
    #[test]
    fn unserved_refusal_is_windows_only_and_covers_both_cases() {
        let produced = grep_engine::GrepServe {
            rewritten: Some("engine".into()),
            outcomes: Vec::new(),
            spec_files: Vec::new(),
            plan: None,
            refusal: None,
        };
        // An applied rewrite is never a refusal; on unix neither case refuses.
        assert!(unserved_refusal(ShellPlatform::Unix, &produced, true).is_none());
        assert!(unserved_refusal(ShellPlatform::Unix, &produced, false).is_none());
        assert!(unserved_refusal(ShellPlatform::Windows, &produced, true).is_none());

        // Produced but not applied (the guard rejected it): refused on Windows, with the rejection
        // as the cause.
        let guard = unserved_refusal(ShellPlatform::Windows, &produced, false)
            .expect("a rejected rewrite is refused on Windows");
        assert!(guard.contains("read-only guard"), "{guard}");

        // A serve decision that carries its own refusal reports that cause.
        let refused = grep_engine::GrepServe {
            rewritten: None,
            outcomes: Vec::new(),
            spec_files: Vec::new(),
            plan: None,
            refusal: Some("nested grep".into()),
        };
        assert_eq!(
            unserved_refusal(ShellPlatform::Windows, &refused, false).as_deref(),
            Some("nested grep")
        );
    }

    /// An engine failure must be recognised from a completed run, and on Windows from the refusal
    /// marker alone: a pipeline tail carries the tail's exit status, masking the sentinel code, so
    /// the run would otherwise look like an empty match set. On unix the same run re-runs the
    /// original command.
    #[test]
    fn engine_failure_covers_the_masked_windows_sentinel() {
        let marker = grep_engine::ENGINE_REFUSAL_MARKER;
        let reason = "grep: engine: working directory diverged from the analyzed command";
        // The engine's own emission order: the marker first, then the detail.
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

        // Only a line that IS the marker counts: a served run whose matched line echoes the token
        // is a result.
        let echoed = format!("f.txt:{marker}\n");
        assert!(
            engine_failure(Some(0), echoed.as_bytes(), ShellPlatform::Windows).is_none(),
            "a matched line carrying the token is not a refusal: {echoed:?}"
        );

        // The cause is the line after the marker, never a served member's stderr line that happens
        // to come first.
        let noisy = format!("f.txt: a line mentioning {reason}\n{marker}\nengine detail\n");
        assert!(
            matches!(
                engine_failure(Some(0), noisy.as_bytes(), ShellPlatform::Windows),
                Some(EngineFailure::Refused(cause)) if cause == "engine detail"
            ),
            "the marker's own detail line is the cause"
        );

        // A sentinel exit needs no marker, and a marker with no detail line still yields a refusal
        // with a generic cause.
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

        // A stale self-update binary is recognised by its own message on both platforms (its exit 1
        // is a legitimate grep no-match code) — with its message as the cause where the platform
        // renders one.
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
        /// program this user may start, an empty entry as the commands directory, the default list
        /// where the environment carries none — and every file the kernel does not start by itself
        /// keeps the bare name. A name that already carries a separator is the caller's own
        /// program, not one to look up.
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
        /// path as that — so the product's own shell start is asked to print what it was called:
        /// the interpreter is named by an absolute path, and still sees itself as bare `sh`.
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
