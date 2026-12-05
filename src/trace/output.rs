//! Capturing the service's own standard output and error into the trace file.
//!
//! The service replaces its standard streams with a pipe and forwards every line as one `output`
//! event. Forwarding never blocks the writing thread: the reader drains the pipe into a bounded
//! queue and drops (and counts) lines when the file writer falls behind. Drops are reported through
//! the ordinary activity log, never through the same sink. A normal exit hands over what is still
//! queued before the process goes on unix, so the last lines are not lost with the forwarding
//! threads; a Windows process exits without running that drain.
//!
//! The original standard streams are saved before the swap so [`super::fallback_write`] and
//! [`super::fallback_write_stdout`] still have a stream the launch originally had when the file
//! itself cannot be written.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::TrySendError;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};

use super::Event;

/// How many lines wait between the pipe reader and the file writer. With [`MAX_LINE`] this bounds
/// the queue at two megabytes: enough for a burst, never a growing one.
const QUEUE_LINES: usize = 256;

/// A line longer than this is forwarded cut: a progress bar must not grow one event without bound.
const MAX_LINE: usize = 8 * 1024;

/// How many forwarded lines were dropped because the file writer fell behind.
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Install the capture. Called once, before anything is printed: a second call would install a
/// second pipe, so there is no idempotence to keep.
#[cfg(unix)]
pub(super) fn install_platform(root: &Path) -> std::io::Result<()> {
    use std::os::fd::{AsRawFd as _, FromRawFd as _};

    let mut fds = [0_i32; 2];
    // SAFETY: `pipe` writes two open descriptors into the array.
    if unsafe { libc::pipe(fds.as_mut_ptr()) } == -1 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: both descriptors are open and owned by this process.
    let (reader, writer) = unsafe {
        (
            std::fs::File::from_raw_fd(fds[0]),
            std::fs::File::from_raw_fd(fds[1]),
        )
    };
    // The reading end must not leak into a child; the writing end becomes fds 1 and 2, which
    // cannot be marked close-on-exec (every spawn site must therefore set its own stdio).
    // SAFETY: `fcntl` with F_SETFD on an open descriptor.
    unsafe { libc::fcntl(reader.as_raw_fd(), libc::F_SETFD, libc::FD_CLOEXEC) };

    // The streams the launch originally had, for a report or a launcher's line that cannot reach the
    // file. A failed `dup` leaves that fallback pointed at what is about to become the capture pipe;
    // `-1` makes the write nothing instead of blocking a dying process on a pipe.
    // SAFETY: `dup` on an open descriptor returns a new one owned by this process.
    let original_err = unsafe { libc::dup(libc::STDERR_FILENO) };
    // SAFETY: as above.
    let original_out = unsafe { libc::dup(libc::STDOUT_FILENO) };
    for original in [original_err, original_out] {
        if original >= 0 {
            // SAFETY: `fcntl` with F_SETFD on an open descriptor.
            unsafe { libc::fcntl(original, libc::F_SETFD, libc::FD_CLOEXEC) };
        }
    }
    super::save_fallback_fds(original_out, original_err);

    // The reader must exist before the standard streams become a pipe nobody drains: a failed
    // spawn here leaves the process's own output untouched.
    let capture_fd = reader.as_raw_fd();
    super::CAPTURE_STATE.store(super::CaptureState::Arming);
    if let Err(error) = spawn_threads(reader, root.to_path_buf()) {
        super::CAPTURE_STATE.store(super::CaptureState::Idle);
        return Err(error);
    }
    let _ = std::io::Write::flush(&mut std::io::stdout());
    // The reader may already have ended — a read error before the streams became the pipe. Then the
    // capture is not installed and the launch's own streams stay in place, but it is a failure: a
    // detached launch's own streams are discarded, so nothing else would ever say it.
    if super::CAPTURE_STATE.load() == super::CaptureState::Abandoned {
        return Err(std::io::Error::other(
            "the output capture's reader ended before the standard streams became its pipe",
        ));
    }
    let writer_fd = writer.as_raw_fd();
    // SAFETY: `dup2` onto the standard descriptors with an open source is well-defined.
    let (out, err) = unsafe {
        (
            libc::dup2(writer_fd, libc::STDOUT_FILENO),
            libc::dup2(writer_fd, libc::STDERR_FILENO),
        )
    };
    // A capture that never took effect must not leave a stream on a pipe nobody drains, and must
    // not be silenced later as though it had: the launch's own streams go back and the failure is
    // reported. The state stays `Arming`, so the reader's end is not read and not silenced.
    if out == -1 || err == -1 {
        let error = std::io::Error::last_os_error();
        super::restore_launch_streams();
        return Err(error);
    }
    // Only fds 1 and 2 hold the writing end from here on.
    drop(writer);
    // The descriptor is published before the state that arms it, because the state is what gates
    // it: `capture_read_fd` answers nothing until it is `Live`, so a fault in between reads nothing
    // rather than a descriptor the reader may have closed. A reader that ended first is seen here:
    // the pipe it left is silenced, and the capture is reported as the failure it is.
    super::set_capture_read_fd(capture_fd);
    if !super::CAPTURE_STATE
        .compare_exchange(super::CaptureState::Arming, super::CaptureState::Live)
    {
        silence_standard_streams();
        return Err(std::io::Error::other(
            "the output capture's reader ended as its pipe was installed",
        ));
    }
    register_exit_flush();
    Ok(())
}

#[cfg(windows)]
pub(super) fn install_platform(root: &Path) -> std::io::Result<()> {
    use std::os::windows::io::{AsRawHandle as _, FromRawHandle as _, IntoRawHandle as _};
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::Console::{
        GetStdHandle, STD_ERROR_HANDLE, STD_OUTPUT_HANDLE, SetStdHandle,
    };
    use windows_sys::Win32::System::Pipes::CreatePipe;

    let mut read: HANDLE = std::ptr::null_mut();
    let mut write: HANDLE = std::ptr::null_mut();
    // Non-inheritable: a child is given the pipe only when a spawn site says so, never by default.
    let attributes = windows_sys::Win32::Security::SECURITY_ATTRIBUTES {
        nLength: u32::try_from(std::mem::size_of::<
            windows_sys::Win32::Security::SECURITY_ATTRIBUTES,
        >())
        .unwrap_or(0),
        lpSecurityDescriptor: std::ptr::null_mut(),
        bInheritHandle: 0,
    };
    // SAFETY: the attributes outlive the call and the two handles are written into the locals.
    if unsafe { CreatePipe(&raw mut read, &raw mut write, &raw const attributes, 0) } == 0 {
        return Err(std::io::Error::last_os_error());
    }
    // The original standard handles, for a report that cannot reach the file and for a reader that
    // ends: the launch's own, or none where it never had one.
    // SAFETY: `GetStdHandle` only returns the current handles.
    let (original_out, original_err) = unsafe {
        (
            GetStdHandle(STD_OUTPUT_HANDLE),
            GetStdHandle(STD_ERROR_HANDLE),
        )
    };
    save_fallback_handles(original_out, original_err);
    // SAFETY: both handles are open and owned by this process.
    let (reader, writer) = unsafe {
        (
            std::fs::File::from_raw_handle(read),
            std::fs::File::from_raw_handle(write),
        )
    };
    // The reader must exist before the standard handles become a pipe nobody drains. It must also
    // precede the first write: Rust's standard streams cache the handle on first use, so the
    // capture has to be installed before anything prints at all.
    super::CAPTURE_STATE.store(super::CaptureState::Arming);
    if let Err(error) = spawn_threads(reader, root.to_path_buf()) {
        super::CAPTURE_STATE.store(super::CaptureState::Idle);
        return Err(error);
    }
    // SAFETY: `SetStdHandle` stores the handle the standard streams will read on first use.
    unsafe {
        SetStdHandle(STD_OUTPUT_HANDLE, writer.as_raw_handle());
        SetStdHandle(STD_ERROR_HANDLE, writer.as_raw_handle());
    }
    // A reader that ended before the handles became the pipe leaves no drainer: the launch's own
    // handles go back, the write end closes with the failure, and the capture is reported.
    if !super::CAPTURE_STATE
        .compare_exchange(super::CaptureState::Arming, super::CaptureState::Live)
    {
        silence_standard_streams();
        drop(writer);
        return Err(std::io::Error::other(
            "the output capture's reader ended before the standard handles became its pipe",
        ));
    }
    // The handle stays open for the life of the process: leak it rather than close it.
    let _ = writer.into_raw_handle();
    Ok(())
}

#[cfg(not(any(unix, windows)))]
pub(super) fn install_platform(_root: &Path) -> std::io::Result<()> {
    Ok(())
}

/// Start the two forwarding threads. The reader is the load-bearing one: if either cannot be
/// started the caller keeps its own streams, because a pipe nobody drains would block the printing
/// thread once its buffer filled.
fn spawn_threads(reader: std::fs::File, root: PathBuf) -> std::io::Result<()> {
    let (tx, rx) = sync_channel::<Vec<u8>>(QUEUE_LINES);
    std::thread::Builder::new()
        .name("trace-output-reader".to_string())
        .spawn(move || reader_loop(reader, &tx))?;
    std::thread::Builder::new()
        .name("trace-output-writer".to_string())
        .spawn(move || writer_loop(&rx, &root))?;
    Ok(())
}

/// Drain the pipe into the queue. Never blocks on the file: a full queue drops the line.
fn reader_loop(mut reader: std::fs::File, tx: &SyncSender<Vec<u8>>) {
    let mut buffer = [0_u8; 8192];
    let mut lines = Lines::new();
    while let Some(read) = read_chunk(&mut reader, &mut buffer) {
        for line in lines.push(&buffer[..read]) {
            send(tx, line);
        }
    }
    if let Some(line) = lines.finish() {
        send(tx, line);
    }
    // Nothing will drain the pipe again — end of stream, or an error that is not a signal. The
    // standard streams must not stay a pipe nobody reads (a printing thread would block once its
    // buffer filled), and the fault recorder must stop reading it. Two things make a number it has
    // already loaded harmless: the state gate refuses it from here on, and this end stays open for
    // the process's life, so the number can only ever be the pipe and never a descriptor the
    // process has since reused.
    abandon_capture();
    #[cfg(unix)]
    std::mem::forget(reader);
}

/// Point the standard streams at a sink that cannot block, and stop the fault recorder reading the
/// capture pipe. Called once the drain has ended for good — and only when the capture was installed:
/// a capture that failed to start left the launch's own streams in place. The capture state is what
/// tells a drain that ended before the `dup2` apart from one that ended after it, and it is what
/// makes the descriptor unreadable from here on.
#[cfg(any(unix, windows))]
fn abandon_capture() {
    if super::CAPTURE_STATE.swap(super::CaptureState::Abandoned) == super::CaptureState::Live {
        silence_standard_streams();
    }
}

#[cfg(not(any(unix, windows)))]
fn abandon_capture() {}

/// Put the launch's own standard handles back once the capture is given up: the install's failure
/// window, where nothing has printed yet, and any handle a child is given later. A handle the
/// launch never had is cleared. The running service's own prints are not redirected — the standard
/// streams cache their handle at first use — but the pipe's reader has closed its end by then, so a
/// write fails rather than waits.
#[cfg(windows)]
fn silence_standard_streams() {
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::Console::{STD_ERROR_HANDLE, STD_OUTPUT_HANDLE, SetStdHandle};
    for (saved, standard) in [
        (
            FALLBACK_OUT_HANDLE.load(Ordering::Relaxed),
            STD_OUTPUT_HANDLE,
        ),
        (FALLBACK_HANDLE.load(Ordering::Relaxed), STD_ERROR_HANDLE),
    ] {
        let handle: HANDLE = if saved > 0 {
            saved as HANDLE
        } else {
            std::ptr::null_mut()
        };
        // SAFETY: `SetStdHandle` stores the handle the standard stream reads on next use.
        unsafe { SetStdHandle(standard, handle) };
    }
}

/// Point the standard streams at `/dev/null`, so a print after the capture's drain has ended cannot
/// block on a pipe nobody reads. The launch's own streams are not wanted here — the capture was in
/// force — so this is the restore with no preferred stream.
#[cfg(unix)]
fn silence_standard_streams() {
    super::point_standard_streams(-1, -1);
}

/// One read that a signal cannot end: `Interrupted` is retried, because std's `read` does not, and a
/// drain thread that stopped would let the printing thread block on a full pipe. `None` at the end
/// of the stream or on a real error.
fn read_chunk(reader: &mut impl std::io::Read, buffer: &mut [u8]) -> Option<usize> {
    loop {
        match reader.read(buffer) {
            Ok(0) => return None,
            Ok(read) => return Some(read),
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return None,
        }
    }
}

/// The lines a chunk of the pipe completed, in order. The framing lives in one place so the CRLF
/// rule and the length cut are testable without a pipe.
struct Lines {
    partial: Vec<u8>,
}

impl Lines {
    const fn new() -> Self {
        Self {
            partial: Vec::new(),
        }
    }

    /// Feed one chunk; return every line it completed.
    fn push(&mut self, chunk: &[u8]) -> Vec<Vec<u8>> {
        let mut done = Vec::new();
        let mut start = 0;
        for (index, byte) in chunk.iter().enumerate() {
            if *byte != b'\n' {
                continue;
            }
            append(&mut self.partial, &chunk[start..index]);
            let mut line = std::mem::take(&mut self.partial);
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            done.push(line);
            start = index + 1;
        }
        append(&mut self.partial, &chunk[start..]);
        done
    }

    /// The last line, which the stream never terminated.
    fn finish(self) -> Option<Vec<u8>> {
        (!self.partial.is_empty()).then_some(self.partial)
    }
}

/// Keep at most [`MAX_LINE`] bytes: a progress bar must not grow one event without bound.
fn append(line: &mut Vec<u8>, bytes: &[u8]) {
    let room = MAX_LINE.saturating_sub(line.len());
    line.extend_from_slice(&bytes[..bytes.len().min(room)]);
}

fn send(tx: &SyncSender<Vec<u8>>, line: Vec<u8>) {
    match tx.try_send(line) {
        Ok(()) => {}
        // A full queue or a writer that has gone both mean the line was not forwarded: count it.
        Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => {
            DROPPED.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// How long the writer waits for a line before reporting the drops it has not yet mentioned: a sink
/// that fell behind and then went quiet must still say so.
const REPORT_INTERVAL: std::time::Duration = std::time::Duration::from_secs(5);

/// Write the queued lines into the file, one event each, and report drops through the log — on the
/// line that follows them, and on an idle interval, so a burst that stopped does not hide them.
fn writer_loop(rx: &Receiver<Vec<u8>>, root: &Path) {
    let mut reported = 0_u64;
    loop {
        match rx.recv_timeout(REPORT_INTERVAL) {
            Ok(line) => {
                let text = String::from_utf8_lossy(&line).into_owned();
                let _ = super::record(root, Event::new(super::KIND_OUTPUT).body(text));
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        }
        reported = report_dropped_lines(reported);
    }
    report_dropped_lines(reported);
    DRAINED.store(true, Ordering::Release);
}

/// Say how many lines were dropped since the last report, through the ordinary activity log — never
/// through the sink that is falling behind. Returns the running total it has reported up to; a
/// warning raised before records can be written is not counted as said.
fn report_dropped_lines(reported: u64) -> u64 {
    let dropped = DROPPED.load(Ordering::Relaxed);
    if dropped <= reported || !crate::boot::tracing_initialized() {
        return reported;
    }
    tracing::warn!(
        dropped = dropped - reported,
        "trace output lines dropped: the forwarding sink fell behind"
    );
    dropped
}

/// How long a process exit waits for the forwarding threads to hand over what is still queued.
#[cfg(unix)]
const FLUSH_MS: u64 = 500;

/// Set by [`writer_loop`] once the queue is empty and the pipe is closed.
static DRAINED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// At exit, close the pipe's writing ends and wait (bounded) for the writer to hand over what is
/// still queued. `std::process::exit` kills the forwarding threads, and the last lines — the reason
/// a launch was refused, the runtime's own last words — must still reach the file.
#[cfg(unix)]
fn register_exit_flush() {
    // SAFETY: `atexit` stores the function; it runs in ordinary context on `exit`.
    unsafe { libc::atexit(flush_at_exit) };
}

#[cfg(unix)]
extern "C" fn flush_at_exit() {
    // Closing the writing ends makes the reader see end-of-stream once it has drained the buffer.
    silence_standard_streams();
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(FLUSH_MS);
    while !DRAINED.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// The standard handles as they were before the capture: `0` while no capture is installed (the
/// standard stream itself is then the original), `-1` once it is and there was no original to keep.
#[cfg(windows)]
static FALLBACK_HANDLE: std::sync::atomic::AtomicIsize = std::sync::atomic::AtomicIsize::new(0);
#[cfg(windows)]
static FALLBACK_OUT_HANDLE: std::sync::atomic::AtomicIsize = std::sync::atomic::AtomicIsize::new(0);

#[cfg(windows)]
fn save_fallback_handles(
    out: windows_sys::Win32::Foundation::HANDLE,
    err: windows_sys::Win32::Foundation::HANDLE,
) {
    FALLBACK_OUT_HANDLE.store(handle_value(out), Ordering::Relaxed);
    FALLBACK_HANDLE.store(handle_value(err), Ordering::Relaxed);
}

/// A handle as the statics above keep it: its address, or `-1` for a stream the launch never had.
#[cfg(windows)]
fn handle_value(handle: windows_sys::Win32::Foundation::HANDLE) -> isize {
    if handle.is_null() {
        -1
    } else {
        handle as isize
    }
}

/// Write a line to the original standard error, bypassing the captured streams. Never re-reads the
/// current standard handle: once the capture is installed that is the pipe, and a dying process must
/// not write into one.
#[cfg(windows)]
pub(super) fn write_fallback(bytes: &[u8]) {
    use std::io::Write as _;
    use std::os::windows::io::FromRawHandle as _;
    use windows_sys::Win32::Foundation::HANDLE;
    let handle = match FALLBACK_HANDLE.load(Ordering::Relaxed) {
        -1 => return,
        0 => {
            // SAFETY: `GetStdHandle` only returns the current handle, and no capture has replaced
            // it yet.
            unsafe {
                windows_sys::Win32::System::Console::GetStdHandle(
                    windows_sys::Win32::System::Console::STD_ERROR_HANDLE,
                )
            }
        }
        saved => saved as HANDLE,
    };
    if handle.is_null() {
        return;
    }
    // SAFETY: the handle is open and belongs to the process; forgetting the `File` keeps it open.
    let mut file = unsafe { std::fs::File::from_raw_handle(handle) };
    let _ = file.write_all(bytes);
    std::mem::forget(file);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_split_across_two_chunks_is_one_line() {
        let mut lines = Lines::new();
        assert!(lines.push(b"hel").is_empty());
        assert_eq!(lines.push(b"lo\nwor"), vec![b"hello".to_vec()]);
        assert_eq!(lines.finish(), Some(b"wor".to_vec()));
    }

    #[test]
    fn a_long_line_is_cut_and_the_rest_dropped() {
        let mut lines = Lines::new();
        let mut chunk = vec![b'x'; MAX_LINE + 100];
        chunk.push(b'\n');
        let done = lines.push(&chunk);
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].len(), MAX_LINE);
        assert_eq!(lines.finish(), None);
    }

    #[test]
    fn a_carriage_return_before_the_newline_is_dropped() {
        let mut lines = Lines::new();
        assert_eq!(
            lines.push(b"one\r\ntwo\r\n"),
            vec![b"one".to_vec(), b"two".to_vec()]
        );
    }

    #[test]
    fn a_line_the_queue_cannot_take_is_counted() {
        let (tx, rx) = sync_channel::<Vec<u8>>(1);
        tx.try_send(b"first".to_vec()).expect("the queue holds one");
        let before = DROPPED.load(Ordering::Relaxed);
        send(&tx, b"second".to_vec());
        assert_eq!(DROPPED.load(Ordering::Relaxed), before + 1);
        drop(rx);
    }

    #[test]
    fn a_signal_on_the_drain_thread_does_not_end_it() {
        struct SignalThenData(usize);

        impl std::io::Read for SignalThenData {
            fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
                match self.0 {
                    0 => {
                        self.0 = 1;
                        Err(std::io::Error::from(std::io::ErrorKind::Interrupted))
                    }
                    1 => {
                        self.0 = 2;
                        buffer[..3].copy_from_slice(b"abc");
                        Ok(3)
                    }
                    _ => Ok(0),
                }
            }
        }

        let mut reader = SignalThenData(0);
        let mut buffer = [0_u8; 8];
        assert_eq!(read_chunk(&mut reader, &mut buffer), Some(3));
        assert_eq!(&buffer[..3], b"abc");
        assert_eq!(read_chunk(&mut reader, &mut buffer), None);
    }
}
