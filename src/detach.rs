//! Detaching the service from the terminal it was started from.
//!
//! A launch whose standard output is a terminal — a bare `mahbot`, the installer's final `exec` —
//! is not the service itself: it opens a readiness pipe, starts this image again in a session of
//! its own (`setsid`), prints one line and exits. The child inherits no stream and captures its own
//! output into `<storage root>/trace.log` ([`crate::trace`]); the launcher writes there only the
//! line for a service that never reported starting, since one gone before that cannot say so.
//!
//! The child's first word comes when it has taken the instance lock: `started`, with the pipe left
//! open. Its outcome follows once the service is up; a boot that fails sends its reason and the
//! launcher exits non-zero, and a child that dies closes the pipe. A start longer than
//! [`READY_TIMEOUT`] says "starting", never "running" — the bound is a boot's own length, since a
//! first start has stores to create and migrations to run; a takeover wait stretches it to the
//! lock wait's own. A launch not from a terminal is never detached.
//!
//! A second launch the instance lock turned away says its one line the same way: `raised`, or
//! `not-raised: …`; a failed launch says `failed: …`. A launch that never detached says it on the
//! streams it still has — on Windows, a windowed image with no console, a message box.

use std::path::Path;

/// Hand the terminal back when this launch came from one: the service starts again in a session of
/// its own, the launcher prints one line and exits, and this returns only in that service. What it
/// returns is the failure leaving no child to report for itself — printed by main's error path,
/// non-zero. Windows is a no-op.
pub fn detach_from_terminal(root: &Path, ready_fd: Option<i32>) -> anyhow::Result<()> {
    #[cfg(unix)]
    {
        if std::io::stdout().is_terminal() {
            return relaunch(root);
        }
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

pub fn report_running() {
    send(RUNNING);
}

/// Tell the waiting launcher the service took the lock and captured its own output; its outcome is
/// still to come. The pipe stays open: the final word closes it.
pub fn report_started() {
    send_keep(STARTED);
}

/// Tell the waiting launcher the product is already running — this launch changed nothing. The
/// login start's answer alone; a second launch asks the running copy to raise its window.
pub fn report_already_running() {
    send(ALREADY_RUNNING);
}

/// Tell the waiting launcher the service is waiting for a windowless instance to release the lock
/// so it can start as the windowed one; the launcher's readiness bound stretches to that wait's
/// own, so its outcome still reaches the terminal.
pub fn report_takeover() {
    #[cfg(unix)]
    let _ = send_keep(TAKEOVER);
}

pub fn report_raised() {
    say(RAISED);
}

pub fn report_not_raised(sentence: &str) {
    say(&format!("{NOT_RAISED_PREFIX}{sentence}"));
}

fn say(word: &str) {
    if !send(word) {
        announce_here(word);
    }
}

/// Tell the waiting launcher the launch failed, naming the reason it prints. The reason is the text
/// the caller already has, one line, so the launcher's read stays one line; a launch that never
/// detached says it on the stream it had.
pub fn report_failure(reason: &str) {
    say(&format!(
        "{FAILED_PREFIX}{}",
        reason.replace('\n', " ").trim_end()
    ));
}

const RUNNING: &str = "running";

const ALREADY_RUNNING: &str = "already running";

const STARTED: &str = "started";

const RAISED: &str = "raised";

const NOT_RAISED_PREFIX: &str = "not-raised: ";

const FAILED_PREFIX: &str = "failed: ";

/// The one line [`RAISED`] stands for, shared by [`announce`] and [`announce_here`] so the two
/// cannot drift apart; Windows needs no line.
#[cfg(unix)]
const RAISED_LINE: &str = "MahBot is already running — its window has been brought forward.";

#[cfg(any(unix, windows))]
fn refusal(word: &str) -> Option<&str> {
    word.strip_prefix(NOT_RAISED_PREFIX)
}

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

#[cfg(unix)]
const READY_FD_ENV: &str = "MAHBOT_LAUNCH_READY_FD";

pub(crate) const LAUNCH_VIA_ENV: &str = "MAHBOT_LAUNCH_VIA";

/// Take the launcher's launch marker out of the environment, before any thread exists: a `mahbot`
/// started from a shell this instance spawns must not inherit its parent's origin.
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
/// the bound keeps a start that never gets there from holding the terminal forever.
#[cfg(unix)]
const READY_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

/// The non-terminal word a service sends while it waits for a windowless instance to release the
/// lock: the launcher stretches its bound to that wait's own.
#[cfg(unix)]
const TAKEOVER: &str = "takeover";

#[cfg(unix)]
static READY: std::sync::Mutex<Option<std::fs::File>> = std::sync::Mutex::new(None);

#[cfg(unix)]
struct Ready {
    started: bool,
    outcome: ReadyOutcome,
}

#[cfg(unix)]
enum ReadyOutcome {
    Said(String),
    Silent,
    Gone,
}

#[cfg(unix)]
fn adopted_pipe(fd: Option<i32>) -> Option<std::fs::File> {
    let fd: RawFd = fd?;
    // A descriptor the launcher did not hand over is not ours: a closed one must not be written to.
    // SAFETY: `fstat` only fills the struct, and `fcntl` with F_GETFD only asks whether it is open.
    let mut stat: libc::stat = unsafe { std::mem::zeroed() };
    if fd < 3
        || unsafe { libc::fcntl(fd, libc::F_GETFD) } == -1
        || unsafe { libc::fstat(fd, &raw mut stat) } == -1
        || stat.st_mode & libc::S_IFMT != libc::S_IFIFO
    {
        return None;
    }
    // Close-on-exec, so a child of this process can never be handed the launcher's pipe.
    // SAFETY: `fcntl` with F_SETFD on an open descriptor.
    unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) };
    // SAFETY: the descriptor is open, is a pipe and nothing else owns it; the `File` closes it
    // once.
    Some(unsafe { std::fs::File::from_raw_fd(fd) })
}

#[cfg(unix)]
fn relaunch(root: &Path) -> anyhow::Result<()> {
    let (reader, writer) = ready_pipe()?;
    let exe = std::env::current_exe().context("could not resolve the product's own path")?;
    let mut command = std::process::Command::new(&exe);
    command
        .args(std::env::args_os().skip(1))
        .env(READY_FD_ENV, writer.as_raw_fd().to_string())
        .env(LAUNCH_VIA_ENV, "terminal")
        // No stream is inherited: the service captures its own output, and the launcher's terminal
        // would only split the record.
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    // SAFETY: `setsid_in_child` is async-signal-safe and the only call between fork and exec — the
    // service leaves the shell's session and process group, so no hangup aimed at the shell
    // reaches it.
    unsafe {
        command.pre_exec(crate::util::setsid_in_child);
    }
    // Nothing waits on it: this process's exit makes the service nobody's child. The pid is kept
    // for the record the launcher may write.
    let pid = command
        .spawn()
        .with_context(|| format!("could not start the service from {}", exe.display()))?
        .id();
    // The writing end lives in the service now; this copy would keep the launcher from its end.
    drop(writer);
    announce(read_ready(reader, root), root, pid)
}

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

/// The service's words within [`READY_TIMEOUT`]: the non-terminal `started` (setting the flag) and
/// `takeover` (stretching the bound to the lock wait's own), then the first terminal word, the
/// pipe's end, or the bound.
#[cfg(unix)]
fn read_ready(mut reader: std::fs::File, root: &Path) -> Ready {
    let mut deadline = std::time::Instant::now() + READY_TIMEOUT;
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
            // A hangup or suspend landing mid-wait interrupts the call: not an answer, and no
            // reason to give up.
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
            // The pipe's end: complete lines are the answer, a partial one is not — a word and its
            // newline go in one call.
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
                    } else if word == TAKEOVER {
                        // The service is waiting for a windowless instance to release the lock:
                        // wait as long as that can take, so its outcome still reaches this
                        // terminal.
                        let extended = std::time::Instant::now()
                            + crate::self_update::TAKEOVER_LOCK_WAIT
                            + READY_TIMEOUT;
                        if extended > deadline {
                            deadline = extended;
                        }
                        print_stdout(&format!(
                            "MahBot is restarting the running instance into a windowed one — its \
                             record is {}",
                            crate::trace::path(root).display()
                        ));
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

#[cfg(unix)]
fn is_terminal(word: &str) -> bool {
    word == RUNNING
        || word == ALREADY_RUNNING
        || word == RAISED
        || word.starts_with(NOT_RAISED_PREFIX)
        || word.starts_with(FAILED_PREFIX)
}

#[cfg(unix)]
fn remaining_ms(remaining: std::time::Duration) -> libc::c_int {
    libc::c_int::try_from(remaining.as_millis()).unwrap_or(libc::c_int::MAX)
}

/// Say how the launch went, in one line on the terminal the launcher held. Every message names the
/// trace file; the launcher writes into it only when the service never reported starting.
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
            // The service already filed its failure block, so the launcher adds no record — it
            // names the file.
            let reason = word.strip_prefix(FAILED_PREFIX).unwrap_or(word.as_str());
            print_stderr(&format!(
                "MahBot could not start — its record is {path}: {reason}"
            ));
            std::process::exit(1);
        }
        // The bound passed with the pipe still open: alive but booting, so "starting" is all a
        // launcher can honestly say.
        ReadyOutcome::Silent => {
            print_stdout(&format!("MahBot is starting — its record is {path}"));
        }
        ReadyOutcome::Gone if !started => {
            // The service writes its start line before it acknowledges, so one that wrote it and
            // died has spoken for itself.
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
        // It reported starting and then ended: its own record says how far it got.
        ReadyOutcome::Gone => {
            print_stderr(&format!(
                "MahBot started and then ended — its record is {path}"
            ));
            std::process::exit(1);
        }
    }
    std::process::exit(0);
}

#[cfg(any(unix, windows))]
fn failed_sentence(reason: &str) -> String {
    let record = crate::config::default_config_dir().map_or_else(
        |_| String::new(),
        |root| format!(" — its record is {}", crate::trace::path(&root).display()),
    );
    format!("MahBot could not start{record}: {reason}")
}

/// Say how the launch went when there is no launcher: this process is the launch. The line goes to
/// the stream the launch originally had — a refusal only reaching `trace.log` would leave the
/// caller with no answer.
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

/// Say how the launch went when there is no launcher. A Windows launch is a windowed image with no
/// console: a raised window is its own answer, and a refusal or failed start is a box.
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

#[cfg(not(any(unix, windows)))]
fn announce_here(_word: &str) {}

/// Write the word and close the pipe: the launcher reads one line and then its end. `false` when
/// this process holds no pipe.
#[cfg(unix)]
fn send(word: &str) -> bool {
    let mut held = READY.lock().unwrap_poison();
    let Some(mut pipe) = held.take() else {
        return false;
    };
    let _ = pipe.write_all(format!("{word}\n").as_bytes());
    true
}

/// Write a word and keep the pipe: the outcome follows down it. `false` when this process holds no
/// pipe.
#[cfg(unix)]
fn send_keep(word: &str) -> bool {
    let mut held = READY.lock().unwrap_poison();
    let Some(pipe) = held.as_mut() else {
        return false;
    };
    pipe.write_all(format!("{word}\n").as_bytes()).is_ok()
}

#[cfg(not(unix))]
fn send(_word: &str) -> bool {
    false
}

#[cfg(not(unix))]
fn send_keep(_word: &str) -> bool {
    false
}
