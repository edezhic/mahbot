//! Capturing the service's own standard output and error into the trace file: a pipe drained into a
//! bounded queue, so forwarding never blocks, and every line becomes one `output` event. Drops are
//! counted and reported through the ordinary activity log, never the same sink. A normal exit hands
//! over what is queued before the process goes on unix; a Windows process exits without that drain.
//!
//! The original streams are saved before the swap, so a fallback write still has the stream the
//! launch originally had when the file itself cannot be written.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::TrySendError;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};

use super::Event;

/// Bounds the queue at two megabytes with [`MAX_LINE`].
const QUEUE_LINES: usize = 256;

/// Longer lines are forwarded cut: a progress bar must not grow one event.
const MAX_LINE: usize = 8 * 1024;

/// Forwarded lines dropped when the writer fell behind.
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Install the capture, once, before anything prints.
#[cfg(unix)]
pub(super) fn install_platform(root: &Path) -> std::io::Result<()> {
    use std::os::fd::{AsRawFd as _, FromRawFd as _};

    let mut fds = [0_i32; 2];
    // SAFETY: `pipe` writes two open descriptors into the array.
    if unsafe { libc::pipe(fds.as_mut_ptr()) } == -1 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: both descriptors are open and ours.
    let (reader, writer) = unsafe {
        (
            std::fs::File::from_raw_fd(fds[0]),
            std::fs::File::from_raw_fd(fds[1]),
        )
    };
    // The reading end must not leak into a child; fds 1 and 2 cannot be close-on-exec, so spawn
    // sites set their own stdio.
    // SAFETY: `fcntl` with F_SETFD on an open descriptor.
    unsafe { libc::fcntl(reader.as_raw_fd(), libc::F_SETFD, libc::FD_CLOEXEC) };

    // The launch's original streams, for a report that cannot reach the file; `-1` makes the write
    // nothing rather than block a dying process.
    // SAFETY: `dup` on an open descriptor returns a new
    // one owned by this process.
    let original_err = unsafe { libc::dup(libc::STDERR_FILENO) };
    // SAFETY: `dup` on an open descriptor returns a new one owned by this process.
    let original_out = unsafe { libc::dup(libc::STDOUT_FILENO) };
    for original in [original_err, original_out] {
        if original >= 0 {
            // SAFETY: `fcntl` with F_SETFD on an open descriptor.
            unsafe { libc::fcntl(original, libc::F_SETFD, libc::FD_CLOEXEC) };
        }
    }
    super::save_fallback_fds(original_out, original_err);

    // The reader must exist before the streams become a pipe nobody drains. Its read end is
    // non-blocking because the fault recorder shares it: a blocking read there would hang a dying
    // process.
    let capture_fd = reader.as_raw_fd();
    // SAFETY: `fcntl` on an open descriptor.
    let flags = unsafe { libc::fcntl(capture_fd, libc::F_GETFL) };
    if flags == -1
        // SAFETY: `fcntl` on an open descriptor.
        || unsafe { libc::fcntl(capture_fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } == -1
    {
        return Err(std::io::Error::last_os_error());
    }
    super::CAPTURE_STATE.store(super::CaptureState::Arming);
    if let Err(error) = spawn_threads(reader, root.to_path_buf()) {
        super::CAPTURE_STATE.store(super::CaptureState::Idle);
        return Err(error);
    }
    let _ = std::io::Write::flush(&mut std::io::stdout());
    // A reader that ended first is still a failure: a detached launch discards its streams.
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
    // A capture that never took effect must not leave a stream on a pipe nobody drains.
    if out == -1 || err == -1 {
        let error = std::io::Error::last_os_error();
        super::restore_launch_streams();
        return Err(error);
    }
    drop(writer);
    // Published before the state that arms it: `capture_read_fd` answers nothing until `Live`.
    super::set_capture_read_fd(capture_fd);
    if !super::CAPTURE_STATE
        .compare_exchange(super::CaptureState::Arming, super::CaptureState::Live)
    {
        detach_standard_streams();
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
    // Non-inheritable: a child gets the pipe only when a spawn site says so.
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
    // The launch's original handles, for a report that cannot reach the file.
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
    // The reader must exist before the handles become the pipe, and before the first write: the
    // streams cache their handle on first use.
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
    // A reader that ended first leaves no drainer: the launch's handles go back.
    if !super::CAPTURE_STATE
        .compare_exchange(super::CaptureState::Arming, super::CaptureState::Live)
    {
        detach_standard_streams();
        drop(writer);
        return Err(std::io::Error::other(
            "the output capture's reader ended before the standard handles became its pipe",
        ));
    }
    // Leaked on purpose: it must stay open for the process's life.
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

/// Drain the pipe into the queue; a full queue drops the line.
fn reader_loop(mut reader: std::fs::File, tx: &SyncSender<Vec<u8>>) {
    let mut buffer = [0_u8; 8192];
    let mut lines = Lines::new();
    while let Some(read) = next_chunk(&mut reader, &mut buffer) {
        for line in lines.push(&buffer[..read]) {
            send(tx, line);
        }
    }
    if let Some(line) = lines.finish() {
        send(tx, line);
    }
    // Nothing will drain the pipe again: the streams must not stay a pipe nobody reads (a printing
    // thread would block once its buffer filled), and the state gate refuses this number from here
    // on. This end stays open for the process's life, so the number can only ever be the pipe,
    // never a descriptor the process has since reused.
    abandon_capture();
    #[cfg(unix)]
    std::mem::forget(reader);
}

/// Take the standard streams off the capture pipe for good, and on Unix stop the fault recorder
/// reading it. Called once the drain has ended for good — and only when the capture was installed,
/// since a capture that failed to start left the launch's own streams in place.
#[cfg(any(unix, windows))]
fn abandon_capture() {
    if super::CAPTURE_STATE.swap(super::CaptureState::Abandoned) == super::CaptureState::Live {
        detach_standard_streams();
    }
}

#[cfg(not(any(unix, windows)))]
fn abandon_capture() {}

/// Put the launch's own handles back once the capture is given up; a handle it never had is
/// cleared.
#[cfg(windows)]
fn detach_standard_streams() {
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

/// Point the standard streams at `/dev/null`: a later print must not block.
#[cfg(unix)]
fn detach_standard_streams() {
    super::point_standard_streams(-1, -1);
}

/// The outcome of one read from the capture.
#[derive(Debug, PartialEq, Eq)]
enum Chunk {
    Read(usize),
    WouldBlock,
    Eof,
}

/// One read a signal cannot end: `Interrupted` is retried, because std's `read` does not.
fn read_chunk(reader: &mut impl std::io::Read, buffer: &mut [u8]) -> Chunk {
    loop {
        match reader.read(buffer) {
            Ok(0) => return Chunk::Eof,
            Ok(read) => return Chunk::Read(read),
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                return Chunk::WouldBlock;
            }
            Err(_) => return Chunk::Eof,
        }
    }
}

/// Wait until the non-blocking capture has bytes or hangs up; `false` when the wait itself failed.
#[cfg(unix)]
fn wait_readable(reader: &std::fs::File) -> bool {
    use std::os::fd::AsRawFd as _;
    loop {
        let mut poll = libc::pollfd {
            fd: reader.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: one valid descriptor, and the struct outlives the call.
        let ready = unsafe { libc::poll(&raw mut poll, 1, -1) };
        if ready > 0 {
            return true;
        }
        if ready < 0 && std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
            return false;
        }
    }
}

/// The next chunk from the capture, or `None` at its end.
#[cfg(unix)]
fn next_chunk(reader: &mut std::fs::File, buffer: &mut [u8]) -> Option<usize> {
    loop {
        if !wait_readable(reader) {
            return None;
        }
        match read_chunk(reader, buffer) {
            Chunk::Read(read) => return Some(read),
            // Another reader took the bytes first: wait again rather than end the capture.
            Chunk::WouldBlock => {}
            Chunk::Eof => return None,
        }
    }
}

/// The next chunk from the capture, or `None` at its end.
#[cfg(not(unix))]
fn next_chunk(reader: &mut std::fs::File, buffer: &mut [u8]) -> Option<usize> {
    match read_chunk(reader, buffer) {
        Chunk::Read(read) => Some(read),
        Chunk::WouldBlock | Chunk::Eof => None,
    }
}

/// The lines a chunk completed, in order; framing lives here so it is testable without a pipe.
struct Lines {
    partial: Vec<u8>,
}

impl Lines {
    const fn new() -> Self {
        Self {
            partial: Vec::new(),
        }
    }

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

    fn finish(self) -> Option<Vec<u8>> {
        (!self.partial.is_empty()).then_some(self.partial)
    }
}

/// Keep at most [`MAX_LINE`] bytes.
fn append(line: &mut Vec<u8>, bytes: &[u8]) {
    let room = MAX_LINE.saturating_sub(line.len());
    line.extend_from_slice(&bytes[..bytes.len().min(room)]);
}

fn send(tx: &SyncSender<Vec<u8>>, line: Vec<u8>) {
    match tx.try_send(line) {
        Ok(()) => {}
        // Full or gone: the line was not forwarded.
        Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => {
            DROPPED.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// How long the writer waits before reporting drops it has not mentioned.
const REPORT_INTERVAL: std::time::Duration = std::time::Duration::from_secs(5);

/// Write queued lines into the file, one event each, reporting drops through the log.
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
    WRITER_EXITED.store(true, Ordering::Release);
}

/// Report the drops since the last report through the ordinary activity log, never the sinking one;
/// returns the total reported.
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

/// How long an exit waits for the queued lines.
#[cfg(unix)]
const FLUSH_MS: u64 = 500;

static WRITER_EXITED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// At exit, close the pipe's writing ends and wait (bounded) for the writer: `exit` kills the
/// forwarding threads, and the last lines — the reason a launch was refused — must still reach the
/// file.
#[cfg(unix)]
fn register_exit_flush() {
    // SAFETY: `atexit` stores the function; it runs in ordinary context on `exit`.
    unsafe { libc::atexit(flush_at_exit) };
}

#[cfg(unix)]
extern "C" fn flush_at_exit() {
    detach_standard_streams();
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(FLUSH_MS);
    while !WRITER_EXITED.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// The handles as before the capture: `0` while none is installed, `-1` with no original kept.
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

/// A handle as the statics keep it: its address, or `-1` when there was none.
#[cfg(windows)]
fn handle_value(handle: windows_sys::Win32::Foundation::HANDLE) -> isize {
    if handle.is_null() {
        -1
    } else {
        handle as isize
    }
}

/// Write to the original standard error, bypassing the capture. Never re-reads the current handle:
/// once the capture is installed that is the pipe, and a dying process must not write into one.
#[cfg(windows)]
pub(super) fn write_fallback(bytes: &[u8]) {
    use std::io::Write as _;
    use std::os::windows::io::FromRawHandle as _;
    use windows_sys::Win32::Foundation::HANDLE;
    let handle = match FALLBACK_HANDLE.load(Ordering::Relaxed) {
        -1 => return,
        0 => {
            // SAFETY: no capture has replaced the handle yet.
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
    // SAFETY: the handle is open and ours; forgetting the `File` keeps it open.
    let mut file = unsafe { std::fs::File::from_raw_handle(handle) };
    let _ = file.write_all(bytes);
    std::mem::forget(file);
}

#[cfg(test)]
mod tests {
    use super::*;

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
        struct Scripted(usize);

        impl std::io::Read for Scripted {
            fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
                match self.0 {
                    0 => {
                        self.0 = 1;
                        Err(std::io::Error::from(std::io::ErrorKind::Interrupted))
                    }
                    1 => {
                        self.0 = 2;
                        Err(std::io::Error::from(std::io::ErrorKind::WouldBlock))
                    }
                    2 => {
                        self.0 = 3;
                        buffer[..3].copy_from_slice(b"abc");
                        Ok(3)
                    }
                    _ => Ok(0),
                }
            }
        }

        let mut reader = Scripted(0);
        let mut buffer = [0_u8; 8];
        assert_eq!(read_chunk(&mut reader, &mut buffer), Chunk::WouldBlock);
        assert_eq!(read_chunk(&mut reader, &mut buffer), Chunk::Read(3));
        assert_eq!(&buffer[..3], b"abc");
        assert_eq!(read_chunk(&mut reader, &mut buffer), Chunk::Eof);
    }

    #[cfg(unix)]
    #[test]
    #[serial_test::serial(trace_crash)] // the capture state is global
    fn the_reader_waits_on_a_nonblocking_pipe_and_ends_on_eof() {
        use std::io::Write as _;
        use std::os::fd::FromRawFd as _;

        let mut fds = [0_i32; 2];
        // SAFETY: `pipe` writes two open descriptors into the array.
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        // SAFETY: `fcntl` on an open descriptor.
        let flags = unsafe { libc::fcntl(fds[0], libc::F_GETFL) };
        assert_ne!(flags, -1);
        // SAFETY: `fcntl` on an open descriptor.
        assert_ne!(
            unsafe { libc::fcntl(fds[0], libc::F_SETFL, flags | libc::O_NONBLOCK) },
            -1
        );
        // SAFETY: both descriptors are open and owned here.
        let (reader, mut writer) = unsafe {
            (
                std::fs::File::from_raw_fd(fds[0]),
                std::fs::File::from_raw_fd(fds[1]),
            )
        };
        let (tx, rx) = sync_channel::<Vec<u8>>(4);
        let tx_ref = &tx;
        std::thread::scope(|scope| {
            let handle = scope.spawn(move || reader_loop(reader, tx_ref));
            // The reader polls an empty pipe instead of ending on the would-block.
            std::thread::sleep(std::time::Duration::from_millis(20));
            writer.write_all(b"one\ntwo\n").unwrap();
            drop(writer);
            handle.join().unwrap();
        });
        let lines: Vec<Vec<u8>> = rx.try_iter().collect();
        assert_eq!(lines, [b"one".to_vec(), b"two".to_vec()]);
        super::super::disarm_capture_for_test();
    }
}
