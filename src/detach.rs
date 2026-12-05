//! Detaching the service from the terminal it was started from.
//!
//! A launch whose standard output is a terminal — a bare `mahbot`, `mahbot paused`, the
//! installer's final `exec` — is not the service itself: it opens a readiness pipe, starts this
//! same image again in a session of its own (`setsid`: no controlling terminal, none of the
//! shell's streams, not a child of its session), prints one line and exits. The prompt comes back
//! once the service says how the launch went.
//!
//! The child inherits no stream at all: it installs its own capture and writes its life into
//! `<storage root>/trace.log` ([`crate::trace`]), so the launcher's messages only name that file.
//! The launcher itself writes to it only the line for a service that never reported starting: a
//! service that ended before that has no process left to say so.
//!
//! The child's first word comes when it has taken the instance lock and captured its own output:
//! the word `started`, with the pipe left open. Its outcome follows once the service is actually
//! up — its boot finished and command-line operations are being served. A boot that fails sends
//! its reason and the launcher exits non-zero; a child that dies before then closes the pipe, and
//! the launcher points at the record either way. A start that takes longer than the launcher's
//! bound says so plainly ("starting", never "running"), and the record holds the rest.
//!
//! The bound is [`READY_TIMEOUT`], a boot's own length rather than a lock acquisition: a first
//! start has stores to create and migrations to run. The installer ends with this same launch, so
//! a slow first install holds the installer's terminal for up to that long before saying how the
//! launch went — the honest cost of never reporting success before the service is up.
//!
//! A launch that is not from a terminal is never detached.
//!
//! A second launch — one the instance lock turned away — says its one line the same way: the
//! running copy's window came forward (`raised`), or it did not, with the sentence naming why
//! (`not-raised: …`). A launch that failed says its reason (`failed: …`). A launch that never
//! detached has no launcher to print it: on Unix it says it on the streams it still has, and on
//! Windows, a windowed image with no console at all, the window coming forward is the whole answer
//! and a refusal or a failed start is a message box.

use std::path::Path;

/// Hand the terminal back when this launch came from one: the service is started again in a session
/// of its own, the launcher prints one line and exits, and this returns only in that service. What
/// it returns is the failure that leaves no child to report for itself — no pipe, no resolvable
/// image, no child — printed by main's error path, non-zero, never silently. A child that fails in
/// its own start-up says so through the pipe instead. Windows is a no-op: that launch is built
/// windowed and already starts console-free.
pub fn detach_from_terminal(root: &Path, ready_fd: Option<i32>) -> anyhow::Result<()> {
    #[cfg(unix)]
    {
        // Standard output on a terminal is the launcher itself: it starts the service again and
        // exits, and this process never goes on as the service.
        if std::io::stdout().is_terminal() {
            return relaunch(root);
        }
        // Otherwise this is the service the launcher started — no terminal, no streams — and it
        // keeps the pipe it reports through.
        if let Some(pipe) = adopted_pipe(ready_fd) {
            *READY.lock().unwrap_poison() = Some(pipe);
        }
        Ok(())
    }

    #[cfg(not(unix))]
    {
        let _ = (root, ready_fd);
        Ok(())
    }
}

/// Tell the waiting launcher the service is up — its boot finished and it is serving operations.
pub fn report_running() {
    send(RUNNING);
}

/// Tell the waiting launcher the service took the instance lock and captured its own output, and
/// that its outcome is still to come. The pipe stays open: the final word closes it.
pub fn report_started() {
    send_keep(STARTED);
}

/// Tell the waiting launcher the product is already running — this launch started nothing and
/// changed nothing. The login start's answer alone: a second launch of the product asks the running
/// copy to bring its window forward instead ([`report_raised`] / [`report_not_raised`]).
pub fn report_already_running() {
    send(ALREADY_RUNNING);
}

/// Say the running instance's window came forward.
pub fn report_raised() {
    say(RAISED);
}

/// Say it did not, in the complete sentence the caller already has (one line).
pub fn report_not_raised(sentence: &str) {
    say(&format!("{NOT_RAISED_PREFIX}{sentence}"));
}

/// Say how the launch went, in one line — down the readiness pipe when this process has one (the
/// launcher prints it), and here when it has none: a launch that never detached, which is a
/// non-terminal Unix launch and every Windows launch, the windowed one having no console at all.
fn say(word: &str) {
    if !send(word) {
        announce_here(word);
    }
}

/// Tell the waiting launcher the launch failed, naming the reason it prints. The reason is the
/// text the caller already has — one line, so the launcher's read stays one line. A launch that
/// never detached has no launcher to print it, so the sentence goes to the stream the launch had:
/// the caller is still waiting for an answer.
pub fn report_failure(reason: &str) {
    say(&format!(
        "{FAILED_PREFIX}{}",
        reason.replace('\n', " ").trim_end()
    ));
}

const RUNNING: &str = "running";

const ALREADY_RUNNING: &str = "already running";

/// The first word, sent without closing the pipe: the service is alive and writing its record.
const STARTED: &str = "started";

/// The word that says the running instance's window came forward.
const RAISED: &str = "raised";

/// The prefix of the word that carries the sentence a failed raise prints.
const NOT_RAISED_PREFIX: &str = "not-raised: ";

/// The prefix of the word that carries a launch failure's reason.
const FAILED_PREFIX: &str = "failed: ";

/// The one line [`RAISED`] stands for, shared by the launcher's [`announce`] and by
/// [`announce_here`] so the two cannot drift apart. Windows needs no line: a window coming forward
/// is its own answer there.
#[cfg(unix)]
const RAISED_LINE: &str = "MahBot is already running — its window has been brought forward.";

/// The sentence a refusal word carries, or `None` for any other word — the success word included,
/// which says itself on Unix and needs no line on Windows. One reading for the launcher and for a
/// launch that never detached, so the two cannot say different things.
#[cfg(any(unix, windows))]
fn refusal(word: &str) -> Option<&str> {
    word.strip_prefix(NOT_RAISED_PREFIX)
}

/// Say a raise's outcome in one line — the success line on stdout, the refusal on stderr — and
/// answer whether the window came forward. `None` for a word that is not a raise's.
#[cfg(unix)]
fn say_raise(word: &str) -> Option<bool> {
    if word == RAISED {
        print_stdout(RAISED_LINE);
        return Some(true);
    }
    print_stderr(refusal(word)?);
    Some(false)
}

#[cfg(unix)]
use std::io::{IsTerminal as _, Read as _, Write as _};
#[cfg(unix)]
use std::os::fd::{AsRawFd as _, FromRawFd as _, RawFd};
#[cfg(unix)]
use std::os::unix::process::CommandExt as _;

#[cfg(unix)]
use anyhow::{Context as _, anyhow};

#[cfg(unix)]
use crate::util::{UnwrapPoison as _, print_stderr, print_stdout};

/// The environment variable carrying the readiness pipe's descriptor into the service.
#[cfg(unix)]
const READY_FD_ENV: &str = "MAHBOT_LAUNCH_READY_FD";

/// The launcher's marker for how the service it started was launched.
pub(crate) const LAUNCH_VIA_ENV: &str = "MAHBOT_LAUNCH_VIA";

/// Take the launcher's launch marker out of the environment. Must run before any thread exists: a
/// `mahbot` started from a shell this instance spawns must never inherit its parent's origin.
#[must_use]
pub fn take_launch_marker() -> Option<String> {
    let marker = std::env::var(LAUNCH_VIA_ENV).ok();
    // SAFETY: the caller runs this as one of `main`'s first instructions, before any thread.
    unsafe { std::env::remove_var(LAUNCH_VIA_ENV) };
    marker
}

/// Take the readiness pipe's descriptor out of the environment. Must run before any thread exists.
#[must_use]
pub fn take_ready_fd() -> Option<i32> {
    #[cfg(unix)]
    {
        let value = std::env::var(READY_FD_ENV).ok()?;
        // SAFETY: the caller runs this as one of `main`'s first instructions, before any thread.
        unsafe { std::env::remove_var(READY_FD_ENV) };
        value.parse().ok()
    }
    #[cfg(not(unix))]
    {
        None
    }
}

/// How long the launcher waits for the service's word: it arrives when the boot has finished, and
/// the bound only keeps a start that never gets that far from holding the terminal forever.
#[cfg(unix)]
const READY_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

/// The readiness pipe's writing end, held by the service until it says how the launch went.
/// `None` in a launch that was never detached.
#[cfg(unix)]
static READY: std::sync::Mutex<Option<std::fs::File>> = std::sync::Mutex::new(None);

/// What the launcher heard from the service.
#[cfg(unix)]
struct Ready {
    /// The service reported it had taken the lock and started writing its own record.
    started: bool,
    /// The word that ended the reading.
    outcome: ReadyOutcome,
}

/// How the launcher's reading ended.
#[cfg(unix)]
enum ReadyOutcome {
    /// A terminal word: the launch's answer.
    Said(String),
    /// Nothing, with the pipe still open: it is alive but its boot has not finished within
    /// [`READY_TIMEOUT`].
    Silent,
    /// Nothing, and the pipe closed: it ended before it said anything final.
    Gone,
}

/// The readiness pipe this process was handed by its launcher.
#[cfg(unix)]
fn adopted_pipe(fd: Option<i32>) -> Option<std::fs::File> {
    let fd: RawFd = fd?;
    // A descriptor the launcher did not hand over has no business being adopted: a closed one
    // must not be written to, and a number something else now holds is not ours.
    // SAFETY: `fstat` on an open descriptor only fills the struct, and `fcntl` with F_GETFD
    // only asks whether it is open.
    let mut stat: libc::stat = unsafe { std::mem::zeroed() };
    if fd < 3
        || unsafe { libc::fcntl(fd, libc::F_GETFD) } == -1
        || unsafe { libc::fstat(fd, &raw mut stat) } == -1
        || stat.st_mode & libc::S_IFMT != libc::S_IFIFO
    {
        return None;
    }
    // Close-on-exec from here on, so a child of this process can never be handed the
    // launcher's pipe.
    // SAFETY: `fcntl` with F_SETFD on an open descriptor.
    unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) };
    // SAFETY: the descriptor is open, is a pipe and nothing else owns it; the `File` closes
    // it once.
    Some(unsafe { std::fs::File::from_raw_fd(fd) })
}

/// Start the service as a detached child, wait for its words, say how the launch went and
/// exit. Never returns.
#[cfg(unix)]
fn relaunch(root: &Path) -> anyhow::Result<()> {
    let (reader, writer) = ready_pipe()?;
    let exe = std::env::current_exe().context("could not resolve the product's own path")?;
    let mut command = std::process::Command::new(&exe);
    command
        .args(std::env::args_os().skip(1))
        .env(READY_FD_ENV, writer.as_raw_fd().to_string())
        .env(LAUNCH_VIA_ENV, "terminal")
        // No stream is inherited: the service captures its own output into the trace file, and a
        // pipe or the launcher's terminal would only split the record.
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    // SAFETY: `setsid` is async-signal-safe and is the only thing run between the fork and
    // the exec — the service leaves the shell's session and process group here, so it
    // holds no controlling terminal and no hangup aimed at the shell reaches it.
    unsafe {
        command.pre_exec(|| {
            if libc::setsid() == -1 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    // Nothing waits on it: this process's exit is what makes the service nobody's child. The pid
    // is kept for the one record the launcher may have to write on its behalf.
    let pid = command
        .spawn()
        .with_context(|| format!("could not start the service from {}", exe.display()))?
        .id();
    // The writing end lives in the service now; this copy would keep the launcher from ever
    // reading the end of the pipe.
    drop(writer);
    announce(read_ready(reader), root, pid)
}

/// A pipe whose writing end survives the exec into the service and whose reading end does not.
#[cfg(unix)]
fn ready_pipe() -> anyhow::Result<(std::fs::File, std::fs::File)> {
    let mut fds = [0; 2];
    // SAFETY: `pipe` writes two open descriptors into the array.
    if unsafe { libc::pipe(fds.as_mut_ptr()) } == -1 {
        return Err(anyhow!(
            "could not create the readiness pipe: {}",
            std::io::Error::last_os_error()
        ));
    }
    // SAFETY: both descriptors are open and owned by this process from here on.
    let (reader, writer) = unsafe {
        (
            std::fs::File::from_raw_fd(fds[0]),
            std::fs::File::from_raw_fd(fds[1]),
        )
    };
    // SAFETY: `fcntl` with F_SETFD on an open descriptor.
    unsafe { libc::fcntl(fds[0], libc::F_SETFD, libc::FD_CLOEXEC) };
    Ok((reader, writer))
}

/// The service's words, read within [`READY_TIMEOUT`]: the non-terminal `started` (which sets the
/// flag) and then the first terminal word, or the end of the pipe, or the bound.
#[cfg(unix)]
fn read_ready(mut reader: std::fs::File) -> Ready {
    let deadline = std::time::Instant::now() + READY_TIMEOUT;
    let mut buffer = [0_u8; 1024];
    let mut pending = String::new();
    let mut started = false;
    loop {
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        let mut poll = libc::pollfd {
            fd: reader.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: one valid descriptor, and the array outlives the call.
        let ready = unsafe { libc::poll(&raw mut poll, 1, remaining_ms(remaining)) };
        if ready == 0 {
            return Ready {
                started,
                outcome: ReadyOutcome::Silent,
            };
        }
        if ready < 0 {
            // A hangup or a suspend landing mid-wait interrupts the call, and is neither an
            // answer nor a reason to give up while the bound lasts.
            let interrupted =
                std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted;
            if interrupted && std::time::Instant::now() < deadline {
                continue;
            }
            return Ready {
                started,
                outcome: ReadyOutcome::Silent,
            };
        }
        match reader.read(&mut buffer) {
            // The pipe's end: whatever complete lines arrived are the answer; a partial line is
            // not, since the service writes a word and its newline in one call.
            Ok(0) => {
                return Ready {
                    started,
                    outcome: ReadyOutcome::Gone,
                };
            }
            Ok(read) => {
                pending.push_str(&String::from_utf8_lossy(&buffer[..read]));
                while let Some(newline) = pending.find('\n') {
                    let word = pending[..newline].trim().to_string();
                    pending.drain(..=newline);
                    if word == STARTED {
                        started = true;
                    } else if is_terminal(&word) {
                        return Ready {
                            started,
                            outcome: ReadyOutcome::Said(word),
                        };
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => {
                return Ready {
                    started,
                    outcome: ReadyOutcome::Gone,
                };
            }
        }
    }
}

/// Whether a word ends the launcher's reading: every answer the service can give after `started`.
#[cfg(unix)]
fn is_terminal(word: &str) -> bool {
    word == RUNNING
        || word == ALREADY_RUNNING
        || word == RAISED
        || word.starts_with(NOT_RAISED_PREFIX)
        || word.starts_with(FAILED_PREFIX)
}

/// A remaining time as `poll`'s millisecond argument, never past its range.
#[cfg(unix)]
fn remaining_ms(remaining: std::time::Duration) -> libc::c_int {
    libc::c_int::try_from(remaining.as_millis()).unwrap_or(libc::c_int::MAX)
}

/// Say how the launch went, in one line on the terminal the launcher held, and end it. Every
/// message names the trace file, which is where the service writes its own record; the launcher
/// writes into it only when the service never reported starting and so cannot speak for itself.
#[cfg(unix)]
fn announce(ready: Ready, root: &Path, pid: u32) -> ! {
    let record = crate::trace::path(root);
    let path = record.display();
    let Ready { started, outcome } = ready;
    match outcome {
        ReadyOutcome::Said(word) if word == RUNNING => {
            print_stdout(&format!("MahBot is running — its record is {path}"));
        }
        ReadyOutcome::Said(word) if word == ALREADY_RUNNING => {
            print_stdout("MahBot is already running.");
        }
        ReadyOutcome::Said(word) => {
            if let Some(came_forward) = say_raise(&word) {
                std::process::exit(i32::from(!came_forward));
            }
            // The service already filed its failure block (or will, from the reason it sent), so
            // the launcher adds no record of its own — it only names the file the block is in.
            let reason = word.strip_prefix(FAILED_PREFIX).unwrap_or(word.as_str());
            print_stderr(&format!(
                "MahBot could not start — its record is {path}: {reason}"
            ));
            std::process::exit(1);
        }
        // The bound passed with the pipe still open: it is alive but has not finished its boot,
        // so "starting" is all a launcher can honestly say, and what it does next is in the record.
        ReadyOutcome::Silent => {
            print_stdout(&format!("MahBot is starting — its record is {path}"));
        }
        ReadyOutcome::Gone if !started => {
            // The service writes its start line before it acknowledges. A service that wrote the
            // line and died before the word reached us has spoken for itself, so the launcher adds
            // no second start line.
            if crate::trace::start_recorded(root, pid) {
                print_stderr(&format!(
                    "MahBot started and then ended — its record is {path}"
                ));
                std::process::exit(1);
            }
            let _ = crate::trace::record_launch_failed(
                root,
                pid,
                "the service ended before it reported starting",
            );
            print_stderr(&format!("MahBot could not start — its record is {path}"));
            std::process::exit(1);
        }
        // It reported starting and then ended: its own record already says how far it got, and a
        // second line from the launcher would only repeat it.
        ReadyOutcome::Gone => {
            print_stderr(&format!(
                "MahBot started and then ended — its record is {path}"
            ));
            std::process::exit(1);
        }
    }
    std::process::exit(0);
}

/// The sentence for a launch that never started, naming the record its failure block was filed in:
/// there is no launcher here to add that.
#[cfg(any(unix, windows))]
fn failed_sentence(reason: &str) -> String {
    let record = crate::config::default_config_dir().map_or_else(
        |_| String::new(),
        |root| format!(" — its record is {}", crate::trace::path(&root).display()),
    );
    format!("MahBot could not start{record}: {reason}")
}

/// Say how the launch went when there is no launcher to say it: this process is the launch, so the
/// line is its own. It goes to the stream the launch originally had, not to the captured standard
/// streams — a refusal that only reached `trace.log` would leave the caller with no answer at all.
#[cfg(unix)]
fn announce_here(word: &str) {
    if word == RAISED {
        crate::trace::fallback_write_stdout(RAISED_LINE);
    } else if let Some(sentence) = refusal(word) {
        crate::trace::fallback_write(sentence);
    } else if let Some(reason) = word.strip_prefix(FAILED_PREFIX) {
        crate::trace::fallback_write(&failed_sentence(reason));
    }
}

/// Say how the launch went when there is no launcher to say it. A Windows launch is the windowed
/// image with no console at all: a window coming forward is its own answer, and a refusal or a
/// failed start is a box, because saying nothing is what makes the shortcut look broken.
#[cfg(windows)]
fn announce_here(word: &str) {
    use windows::Win32::UI::WindowsAndMessaging::{
        MB_ICONINFORMATION, MB_OK, MB_SETFOREGROUND, MessageBoxW,
    };
    use windows::core::HSTRING;

    let sentence = match refusal(word) {
        Some(sentence) => sentence.to_string(),
        None => match word.strip_prefix(FAILED_PREFIX) {
            Some(reason) => failed_sentence(reason),
            None => return,
        },
    };
    // SAFETY: both strings outlive the call, and the box is the user's to dismiss.
    unsafe {
        MessageBoxW(
            None,
            &HSTRING::from(sentence),
            &HSTRING::from("MahBot"),
            MB_OK | MB_ICONINFORMATION | MB_SETFOREGROUND,
        );
    }
}

/// Nothing to say: no launch reaches this platform.
#[cfg(not(any(unix, windows)))]
fn announce_here(_word: &str) {}

/// Write the word and close the pipe: the launcher reads one line and then its end. `false` when
/// this process holds no pipe — a launch that never detached.
#[cfg(unix)]
fn send(word: &str) -> bool {
    let mut held = READY.lock().unwrap_poison();
    let Some(mut pipe) = held.take() else {
        return false;
    };
    let _ = pipe.write_all(format!("{word}\n").as_bytes());
    true
}

/// Write a word and keep the pipe: the launch's outcome follows down the same pipe. `false` when
/// this process holds no pipe.
#[cfg(unix)]
fn send_keep(word: &str) -> bool {
    let mut held = READY.lock().unwrap_poison();
    let Some(pipe) = held.as_mut() else {
        return false;
    };
    pipe.write_all(format!("{word}\n").as_bytes()).is_ok()
}

/// Nothing to say down a pipe: no launch detaches from a terminal on this platform.
#[cfg(not(unix))]
fn send(_word: &str) -> bool {
    false
}

/// Nothing to say down a pipe: no launch detaches from a terminal on this platform.
#[cfg(not(unix))]
fn send_keep(_word: &str) -> bool {
    false
}
