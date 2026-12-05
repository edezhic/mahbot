//! The product's own record of its life and deaths: `<storage root>/trace.log`.
//!
//! It is not a log. Ordinary diagnostics keep going to the log store; this file holds the events
//! that explain a process: how it started, what panicked, what faulted, which failure blocks it
//! filed, and what the service itself wrote to its standard streams.
//!
//! # Shape
//!
//! The file is append-only and unbounded. Every event is one tagged header line followed by
//! exactly `lines=<n>` continuation lines, written with one `write(2)` call so a block is never
//! interleaved with another writer's:
//!
//! ```text
//! [mahbot-trace v1] 2026-12-05T07:37:00.123456789+00:00 panic lines=1 pid=1234 thread=main
//! thread 'main' panicked at src/foo.rs:1:2: boom
//! ```
//!
//! The header carries the event's UTC timestamp with its offset, the format version (`v1`) and the
//! kind. Continuation lines carry no stamp of their own: they belong to the header above them. A
//! reader uses `lines=<n>` to find the event's end; a line that looks like a header where a
//! continuation was expected is how a block cut short by a full disk is recognised.
//!
//! A continuation line that begins with a backslash is escaped: the writer prefixes one backslash
//! to any line that begins with a backslash or with the tag, and the reader strips it. That is what
//! lets forwarded output — which may itself begin with the tag — stay part of its `output` event
//! instead of reading as the start of a new one. Every timestamp is one spelling: UTC with its
//! offset and a fixed nine-digit fraction ([`timestamp`]), so two records of one instant are equal
//! as strings.
//!
//! # Guarantees and their limits
//!
//! - Nothing ever removes, truncates or rewrites what is already there. Growth is unbounded by
//!   design; a restart loop adds one block per start, and a repeating condition is collapsed
//!   per run ([`record_once`]).
//! - A write that fails is reported through [`report_write_failure`] — into the file when it can
//!   be, else on the stream the launch originally had ([`fallback_write`]). Held records the bound
//!   drops are counted and said through the activity log, never through the failing sink.
//! - An event whose file cannot be opened, or whose write fails, is held in a bounded in-memory
//!   buffer and retried by the next write. The window in which a record can be lost is that
//!   buffer overflowing, and a panic raised before the hook is installed.
//! - The panic hook never waits for a lock — not the sink, not the dedupe map, not the tracing
//!   subscriber: the thread that panics may hold any of them (a panic inside the writer itself), so
//!   it takes them only when free and otherwise appends straight to the file ([`record_now`],
//!   [`record_once_now`]), reporting a failure through the file and the launch's own stream.
//! - If the owner rotates or truncates the file, the reader notices and starts again from the
//!   beginning; the running service keeps writing to the file it opened until it restarts.
//!
//! Death records live in [`crash`]; delivery into the issues view lives in [`delivery`]; the
//! service's own output is captured by [`install_output_capture`].

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::sync::atomic::AtomicI32;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};

use crate::util::UnwrapPoison;

pub mod crash;
pub mod delivery;
mod output;
pub(crate) mod read;

pub(crate) use read::Range;

/// The file's name under the storage root.
const FILE_NAME: &str = "trace.log";

/// Every header line starts with this tag, which carries the durable format's version. A reader
/// refuses a header it does not know.
pub(crate) const HEADER_PREFIX: &str = "[mahbot-trace v1] ";

/// The kind of the line that says how the process started.
pub(crate) const KIND_START: &str = "start";
/// The kind of the launcher's line for a launch that died before it reported starting: it never
/// started, so it must not read as a start ([`KIND_START`]) to anything matching on one. Only a unix
/// launch has a launcher to write it.
#[cfg(unix)]
pub(crate) const KIND_START_FAILED: &str = "start-failed";
/// The kind of a panic record.
pub(crate) const KIND_PANIC: &str = "panic";
/// The kind of a fatal-signal record.
pub(crate) const KIND_CRASH: &str = "crash";
/// The kind of a failure block.
pub(crate) const KIND_FAILURE: &str = "failure";
/// The kind of one line the service wrote to its own standard output or error.
pub(crate) const KIND_OUTPUT: &str = "output";
/// The kind of the event that follows a crash record: the mapping and the frames.
#[cfg(unix)]
pub(crate) const KIND_BACKTRACE: &str = "backtrace";
/// The kind of the event that reports how often a condition was suppressed.
pub(crate) const KIND_SUPPRESSED: &str = "suppressed";

/// The one timestamp spelling the format uses: UTC with its offset and a fixed nine-digit fraction,
/// so two records of one instant compare equal as strings.
#[must_use]
pub(crate) fn timestamp(now: chrono::DateTime<chrono::Utc>) -> String {
    now.to_rfc3339_opts(chrono::SecondsFormat::Nanos, false)
}

/// How many unwritten events are held when the file cannot be written.
const MAX_PENDING_EVENTS: usize = 256;
/// How many bytes of unwritten events are held when the file cannot be written.
const MAX_PENDING_BYTES: usize = 1 << 20;

/// How many distinct conditions a run remembers for [`record_once`]. Past this a new condition is
/// still written but not remembered, so a storm of distinct panics cannot grow the map for the
/// process's lifetime — and never at the cost of dropping a record.
const MAX_ONCE: usize = 4096;

/// A field value longer than this is cut: the header is one line and must stay readable.
const MAX_FIELD_VALUE: usize = 200;

/// The file's path under `root`.
#[must_use]
pub(crate) fn path(root: &Path) -> PathBuf {
    root.join(FILE_NAME)
}

/// One event: a tagged header line and its continuation lines.
#[derive(Debug)]
pub(crate) struct Event {
    kind: &'static str,
    fields: Vec<(&'static str, String)>,
    body: String,
    timestamp: Option<String>,
}

impl Event {
    #[must_use]
    pub(crate) fn new(kind: &'static str) -> Self {
        Self {
            kind,
            fields: Vec::new(),
            body: String::new(),
            timestamp: None,
        }
    }

    #[must_use]
    pub(crate) fn field(mut self, key: &'static str, value: impl Into<String>) -> Self {
        self.fields.push((key, value.into()));
        self
    }

    #[must_use]
    pub(crate) fn body(mut self, body: impl Into<String>) -> Self {
        self.body = body.into();
        self
    }

    /// Use an already captured timestamp instead of reading the clock at render time, so a panic
    /// event and the crash record beside it name exactly the same moment.
    #[must_use]
    pub(crate) fn timestamp(mut self, timestamp: impl Into<String>) -> Self {
        self.timestamp = Some(timestamp.into());
        self
    }

    /// The event as the bytes appended to the file: the header, then every body line, each with
    /// its own newline. A body that ends in a newline contributes no trailing empty line.
    #[must_use]
    pub(crate) fn render(&self) -> Vec<u8> {
        let lines: Vec<&str> = if self.body.is_empty() {
            Vec::new()
        } else {
            let mut lines: Vec<&str> = self.body.split('\n').collect();
            if self.body.ends_with('\n') {
                lines.pop();
            }
            lines
        };
        let timestamp = self
            .timestamp
            .clone()
            .unwrap_or_else(|| timestamp(chrono::Utc::now()));
        let mut header = format!(
            "{HEADER_PREFIX}{timestamp} {} lines={}",
            self.kind,
            lines.len()
        );
        for (key, value) in &self.fields {
            header.push(' ');
            header.push_str(key);
            header.push('=');
            header.push_str(&escape_field(value));
        }
        header.push('\n');
        let mut bytes = header.into_bytes();
        for line in lines {
            if needs_escape(line.as_bytes()) {
                bytes.push(b'\\');
            }
            bytes.extend_from_slice(line.as_bytes());
            bytes.push(b'\n');
        }
        bytes
    }
}

/// Whether a body line must be escaped so it cannot read as the tag, or as an already-escaped line.
/// The one predicate the writer applies and the reader reverses: a forwarded line that happens to
/// begin with the tag therefore stays part of its `output` event. The dying path applies it too
/// ([`crash`]), from the same rule.
#[must_use]
pub(crate) fn needs_escape(line: &[u8]) -> bool {
    line.starts_with(HEADER_PREFIX.as_bytes()) || line.starts_with(b"\\")
}

/// Escape a header field value: the header is one line of `key=value` pairs.
fn escape_field(value: &str) -> String {
    let mut out = String::with_capacity(value.len().min(MAX_FIELD_VALUE));
    for ch in value.chars() {
        if out.len() >= MAX_FIELD_VALUE {
            break;
        }
        match ch {
            '%' => out.push_str("%25"),
            ' ' => out.push_str("%20"),
            '\n' => out.push_str("%0A"),
            '\r' => out.push_str("%0D"),
            '\t' => out.push_str("%09"),
            '=' => out.push_str("%3D"),
            c if c.is_control() => out.push_str("%3F"),
            c => out.push(c),
        }
    }
    out
}

/// Reverse [`escape_field`]. Unknown or truncated escapes are kept as they are; a byte sequence
/// that is not valid UTF-8 is replaced rather than re-encoded byte by byte.
#[must_use]
pub(crate) fn unescape_field(value: &str) -> String {
    let bytes = value.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && let Some(hex) = value.get(i + 1..i + 3)
            && let Ok(code) = u8::from_str_radix(hex, 16)
        {
            out.push(code);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// One open sink: the file for a root and the events that could not be written yet.
struct Sink {
    file: Option<std::fs::File>,
    pending: Vec<Vec<u8>>,
    pending_bytes: usize,
}

impl Sink {
    const fn new() -> Self {
        Self {
            file: None,
            pending: Vec::new(),
            pending_bytes: 0,
        }
    }

    /// Open the file if it is not open yet. The file is created owner-only and never truncated.
    fn ensure_open(&mut self, root: &Path) -> std::io::Result<()> {
        if self.file.is_none() {
            self.file = Some(open_append(root)?);
        }
        Ok(())
    }

    /// Append one rendered event with one write call, flushing anything held first. An event that
    /// cannot be written — because the file cannot even be opened — is held for the next attempt.
    fn write(&mut self, root: &Path, bytes: &[u8]) -> std::io::Result<()> {
        let mut local = None;
        // The running service keeps writing to the file it opened until it restarts. Any other root
        // is opened per event, so no descriptor is held for a file the process does not own.
        let file = if PROCESS_ROOT.get().is_some_and(|own| own.as_path() == root) {
            if let Err(error) = self.ensure_open(root) {
                self.hold(bytes);
                return Err(error);
            }
            self.file.as_mut().expect("opened above")
        } else {
            match open_append(root) {
                Ok(opened) => local.insert(opened),
                Err(error) => {
                    self.hold(bytes);
                    return Err(error);
                }
            }
        };
        let held = std::mem::take(&mut self.pending);
        self.pending_bytes = 0;
        let mut remaining: Vec<Vec<u8>> = Vec::new();
        let mut failure = None;
        for event in held {
            if failure.is_none()
                && let Err(e) = write_once(file, &event)
            {
                failure = Some(e);
            }
            if failure.is_some() {
                remaining.push(event);
            }
        }
        if failure.is_none()
            && let Err(e) = write_once(file, bytes)
        {
            failure = Some(e);
        }
        for event in remaining {
            self.hold(&event);
        }
        if failure.is_some() {
            self.hold(bytes);
        }
        match failure {
            None => Ok(()),
            Some(error) => Err(error),
        }
    }

    /// Keep an unwritten event, dropping the oldest until the buffer's bound holds. A record lost
    /// here is counted and said by [`report_dropped_records`], never written back to the file that
    /// is failing.
    fn hold(&mut self, bytes: &[u8]) {
        if bytes.len() > MAX_PENDING_BYTES {
            // Larger than the whole buffer: holding it would break the bound this exists to keep.
            DROPPED_RECORDS.fetch_add(1, Ordering::Relaxed);
            return;
        }
        // Only entered with a non-empty buffer: an event that cannot fit on its own was refused
        // above, so `pending_bytes` starts at zero when `pending` does.
        while self.pending.len() >= MAX_PENDING_EVENTS
            || self.pending_bytes + bytes.len() > MAX_PENDING_BYTES
        {
            let oldest = self.pending.remove(0);
            self.pending_bytes = self.pending_bytes.saturating_sub(oldest.len());
            DROPPED_RECORDS.fetch_add(1, Ordering::Relaxed);
        }
        self.pending_bytes += bytes.len();
        self.pending.push(bytes.to_vec());
    }
}

/// One write call. A short write leaves a torn event, which the reader treats as unreadable.
fn write_once(file: &mut std::fs::File, bytes: &[u8]) -> std::io::Result<()> {
    let written = file.write(bytes)?;
    if written == bytes.len() {
        Ok(())
    } else {
        Err(std::io::Error::new(
            std::io::ErrorKind::WriteZero,
            "the trace file accepted only part of the event",
        ))
    }
}

/// Open the file for appending, creating it owner-only and never truncating it.
fn open_append(root: &Path) -> std::io::Result<std::fs::File> {
    std::fs::create_dir_all(root)?;
    let path = path(root);
    let mut options = std::fs::OpenOptions::new();
    options.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    let file = options.open(&path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(file)
}

/// The sinks, one per root. Production resolves exactly one storage root, so this holds one entry
/// for the process's whole life; a test case that records into its own temporary root adds one.
static SINKS: LazyLock<Mutex<HashMap<PathBuf, Sink>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// The descriptor a write that cannot reach the file falls back to: the stream the launch
/// originally had, saved before [`install_output_capture`] replaced the standard streams. The two
/// streams are kept apart so a line the launcher would have printed on one keeps that stream.
#[cfg(unix)]
static FALLBACK_FD: AtomicI32 = AtomicI32::new(2);
#[cfg(unix)]
static FALLBACK_OUT_FD: AtomicI32 = AtomicI32::new(1);

/// How many held events have been dropped by the bound.
static DROPPED_RECORDS: AtomicU64 = AtomicU64::new(0);

/// How many dropped held events have already been reported, so a permanently failing sink cannot
/// turn its own backlog into a flood of log rows.
static DROPS_REPORTED: AtomicU64 = AtomicU64::new(0);

/// How many further drops pass between two log reports of the running total.
const DROP_REPORT_STEP: u64 = 64;

/// The reading end of the output capture's pipe, so the fault recorder can take what is still
/// unread in it into the file before the process dies. `-1` when no capture is installed.
#[cfg(unix)]
static CAPTURE_READ_FD: AtomicI32 = AtomicI32::new(-1);

/// Where the output capture is in its install. A reader that ends on either side of the install's
/// `dup2` must neither leave the standard streams on a pipe nobody drains nor leave the fault
/// recorder reading a descriptor the reader has closed.
#[cfg(any(unix, windows))]
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CaptureState {
    /// No capture was ever installed.
    Idle = 0,
    /// The reader is started; the standard streams are not the pipe yet.
    Arming = 1,
    /// The streams are the pipe and the reader is draining it.
    Live = 2,
    /// The reader has ended for good.
    Abandoned = 3,
    /// The capture is set aside for an `exec`: its reader is still alive, but nothing may read the
    /// pipe and a reader that ends now must not silence the launch's own streams.
    Suspended = 4,
}

#[cfg(any(unix, windows))]
impl CaptureState {
    const fn from_u8(state: u8) -> Self {
        match state {
            1 => Self::Arming,
            2 => Self::Live,
            3 => Self::Abandoned,
            4 => Self::Suspended,
            _ => Self::Idle,
        }
    }
}

/// [`CaptureState`] as one atomic. `SeqCst` throughout: the install and the reader are a Dekker
/// pair, and each transition happens once per install.
#[cfg(any(unix, windows))]
struct AtomicCaptureState(std::sync::atomic::AtomicU8);

#[cfg(any(unix, windows))]
impl AtomicCaptureState {
    const fn new(state: CaptureState) -> Self {
        Self(std::sync::atomic::AtomicU8::new(state as u8))
    }

    /// Only the unix fault recorder reads the state back; the installs compare-and-exchange.
    #[cfg(unix)]
    fn load(&self) -> CaptureState {
        CaptureState::from_u8(self.0.load(Ordering::SeqCst))
    }

    fn store(&self, state: CaptureState) {
        self.0.store(state as u8, Ordering::SeqCst);
    }

    fn swap(&self, state: CaptureState) -> CaptureState {
        CaptureState::from_u8(self.0.swap(state as u8, Ordering::SeqCst))
    }

    /// Move `current` to `new`, saying whether it was still `current`.
    fn compare_exchange(&self, current: CaptureState, new: CaptureState) -> bool {
        self.0
            .compare_exchange(current as u8, new as u8, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
    }
}

/// The capture's state, set by [`install_output_capture`] and by the capture's reader thread.
#[cfg(any(unix, windows))]
static CAPTURE_STATE: AtomicCaptureState = AtomicCaptureState::new(CaptureState::Idle);

/// Record the capture pipe's reading end for [`crate::trace::crash`].
#[cfg(unix)]
pub(crate) fn set_capture_read_fd(fd: i32) {
    CAPTURE_READ_FD.store(fd, Ordering::Release);
}

/// Arm the capture for a test that drives the fault recorder's drain by hand: nothing was installed,
/// so the descriptor given here is the only one the state has to vouch for.
#[cfg(all(test, unix))]
pub(crate) fn arm_capture_for_test(fd: i32) {
    set_capture_read_fd(fd);
    CAPTURE_STATE.store(CaptureState::Live);
}

/// Undo [`arm_capture_for_test`], leaving no global behind.
#[cfg(all(test, unix))]
pub(crate) fn disarm_capture_for_test() {
    set_capture_read_fd(-1);
    CAPTURE_STATE.store(CaptureState::Idle);
}

/// The capture pipe's reading end, or `-1` when the service's output is not captured. The state
/// gates the descriptor: one published in the install's last instant is never answered once the
/// reader has ended, so the fault recorder cannot read a closed — or reused — descriptor.
#[cfg(unix)]
pub(crate) fn capture_read_fd() -> i32 {
    if CAPTURE_STATE.load() == CaptureState::Live {
        CAPTURE_READ_FD.load(Ordering::Acquire)
    } else {
        -1
    }
}

/// How many times an identical condition was suppressed in this run.
static SUPPRESSED: AtomicU64 = AtomicU64::new(0);

/// The failures reported in this run, as the root and the kind of error: one line per condition,
/// never one per captured output line — and never nothing when the failure itself changed.
static REPORTED_WRITE_FAILURE: LazyLock<Mutex<HashSet<(PathBuf, std::io::ErrorKind)>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

/// Lines the activity log could not take yet — a report made before the log store existed, or one
/// made on the panic hook's path, which may not touch the subscriber. Said at the first moment that
/// can hold them ([`report_owed_failures`]).
static OWED: LazyLock<Mutex<Vec<String>>> = LazyLock::new(|| Mutex::new(Vec::new()));

/// Whether [`OWED`] holds a line, so the check costs one load rather than a lock on every write that
/// reaches the file.
static OWED_REPORT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Per-run dedupe: the conditions already claimed and how many repeats were suppressed since.
static ONCE: LazyLock<Mutex<HashMap<(PathBuf, String), u64>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Append one event to `root`'s file. Returns whether it reached the file.
#[must_use]
#[expect(clippy::needless_pass_by_value)] // the caller builds the event and hands it over whole
pub(crate) fn record(root: &Path, event: Event) -> bool {
    record_bytes(root, &event.render())
}

/// What [`record_once`] did with one occurrence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Once {
    /// The first occurrence of this condition in this run was written.
    Written,
    /// A repeat was counted instead of written.
    Suppressed,
    /// The first occurrence could not be written; the failure has been reported.
    Failed,
}

/// Append one event, suppressing a repeat of the same condition within this run. The first
/// occurrence is written; every repeat is counted and reported by [`flush_suppressed`] or by the
/// next crash record. Nothing already written is removed or rewritten. A first occurrence that
/// could not be written is not claimed, so the next one is retried rather than counted as a repeat
/// of a block that never landed.
pub(crate) fn record_once(root: &Path, key: &str, event: Event) -> Once {
    let key = (root.to_path_buf(), key.to_string());
    // The map's guard is dropped before the write: `finish` takes it again on a failed write, and
    // the mutex is not reentrant.
    let claimed = claim(&mut ONCE.lock().unwrap_poison(), &key);
    finish(root, &key, claimed, event, true)
}

/// [`record_once`] without waiting for a lock. The panic hook uses it: the thread that panics may
/// already hold the dedupe map or the sink — a panic inside the writer itself — and waiting there
/// would deadlock the hook. A condition that cannot be claimed is still written, because a record
/// beats a dedupe.
pub(crate) fn record_once_now(root: &Path, key: &str, event: Event) -> Once {
    let key = (root.to_path_buf(), key.to_string());
    let claimed = match ONCE.try_lock() {
        Ok(mut once) => claim(&mut once, &key),
        Err(std::sync::TryLockError::Poisoned(poisoned)) => claim(&mut poisoned.into_inner(), &key),
        Err(std::sync::TryLockError::WouldBlock) => Some(false),
    };
    finish(root, &key, claimed, event, false)
}

/// Claim a condition for writing, so two threads cannot both write its first block. `None` means
/// it is a repeat (counted, not written); `Some(false)` means it is written but not remembered
/// because the map is full.
fn claim(once: &mut HashMap<(PathBuf, String), u64>, key: &(PathBuf, String)) -> Option<bool> {
    if let Some(count) = once.get_mut(key) {
        *count += 1;
        SUPPRESSED.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    if once.len() < MAX_ONCE {
        once.insert(key.clone(), 0);
        Some(true)
    } else {
        Some(false)
    }
}

fn finish(
    root: &Path,
    key: &(PathBuf, String),
    claimed: Option<bool>,
    event: Event,
    may_wait: bool,
) -> Once {
    let Some(remembered) = claimed else {
        return Once::Suppressed;
    };
    let written = if may_wait {
        record(root, event)
    } else {
        record_now(root, event)
    };
    if written {
        return Once::Written;
    }
    if remembered {
        // The block never landed, so its condition is not claimed: the next occurrence is retried
        // rather than counted as a repeat of something that was never written. The panic hook's
        // path must not wait for the map either.
        if may_wait {
            ONCE.lock().unwrap_poison().remove(key);
        } else if let Ok(mut once) = ONCE.try_lock() {
            once.remove(key);
        }
    }
    Once::Failed
}

/// Append the counts of conditions suppressed since they were last reported, as one event. Called
/// after the first block of a condition is written and on a graceful stop, so the file never lies
/// about how often something happened without ever rewriting an earlier line — and a repeat never
/// makes the file grow.
pub fn flush_suppressed(root: &Path) {
    let pending: Vec<(String, u64)> = {
        let mut once = ONCE.lock().unwrap_poison();
        let mut pending = Vec::new();
        for ((held_root, key), count) in once.iter_mut() {
            if held_root == root && *count > 0 {
                pending.push((key.clone(), std::mem::take(count)));
            }
        }
        pending
    };
    if pending.is_empty() {
        return;
    }
    let mut body = String::new();
    for (key, count) in pending {
        // A condition's identity lines are joined by newlines; one line per condition keeps the
        // suppressed-count event readable.
        let _ = writeln!(
            body,
            "condition: {} suppressed: {count}",
            key.replace('\n', "; ")
        );
    }
    let _ = record(root, Event::new(KIND_SUPPRESSED).body(body));
}

/// The count of suppressed repeats in this run, for a crash record written without the lock.
#[cfg(unix)]
#[must_use]
pub(crate) fn suppressed_total() -> u64 {
    SUPPRESSED.load(Ordering::Relaxed)
}

/// Append one rendered event to `root`'s sink, without reporting the failure.
fn write_event(root: &Path, bytes: &[u8]) -> std::io::Result<()> {
    write_locked(&mut SINKS.lock().unwrap_poison(), root, bytes)
}

/// The one place a root's sink is found — or made — and written through.
fn write_locked(
    sinks: &mut HashMap<PathBuf, Sink>,
    root: &Path,
    bytes: &[u8],
) -> std::io::Result<()> {
    sinks
        .entry(root.to_path_buf())
        .or_insert_with(Sink::new)
        .write(root, bytes)
}

/// Append one event to `root`'s file without waiting for another writer. The panic hook runs on a
/// thread that may already hold the sink — a panic inside the writer itself — so it takes the lock
/// only if it is free and otherwise appends straight to the file, with one write call.
#[must_use]
#[expect(clippy::needless_pass_by_value)] // the caller builds the event and hands it over whole
fn record_now(root: &Path, event: Event) -> bool {
    let bytes = event.render();
    let failure = match SINKS.try_lock() {
        Ok(mut sinks) => write_locked(&mut sinks, root, &bytes).err(),
        Err(_) => append_directly(root, &bytes).err(),
    };
    match failure {
        None => true,
        Some(error) => {
            report_write_failure(root, &error, false);
            false
        }
    }
}

/// Open, append one event and close, without the sink's lock or its held buffer.
fn append_directly(root: &Path, bytes: &[u8]) -> std::io::Result<()> {
    write_once(&mut open_append(root)?, bytes)
}

fn record_bytes(root: &Path, bytes: &[u8]) -> bool {
    match write_event(root, bytes) {
        Ok(()) => {
            // The sink is writing again: whatever its bound dropped while it was failing is said
            // now, and so is any failure report the activity log could not take yet — because
            // nothing else may ever fail again.
            report_dropped_records();
            if OWED_REPORT.load(Ordering::Acquire) {
                report_owed_failures();
            }
            true
        }
        Err(error) => {
            report_write_failure(root, &error, true);
            false
        }
    }
}

/// Report that a record could not be written: into the file when it can be, on the stream the launch
/// originally had, and — once per root and kind of error per run — through the ordinary activity log.
/// A permanently unwritable file must not write one fallback line per captured output line, and the
/// report's own write failure is not reported again.
///
/// `may_wait` is false on the panic hook's path, which found the sink held and must not wait for it
/// — nor touch the tracing subscriber, whose lock the panicking thread may hold. That path reports
/// through the file and the launch's own stream only.
fn report_write_failure(root: &Path, error: &std::io::Error, may_wait: bool) {
    if may_wait {
        // Counted here rather than in the once-per-run report below: the first drop is said at
        // once and the running total once per step, so a sink that never recovers still says them.
        report_dropped_records();
    }
    let line = format!("mahbot: could not write {}: {error}", path(root).display());
    let first = {
        let mut reported = if may_wait {
            REPORTED_WRITE_FAILURE.lock().unwrap_poison()
        } else {
            // The hook path must not wait for another thread's report.
            let Ok(reported) = REPORTED_WRITE_FAILURE.try_lock() else {
                return;
            };
            reported
        };
        reported.insert((root.to_path_buf(), error.kind()))
    };
    if !first {
        return;
    }
    fallback_write(&line);
    // The launch may have no stream of its own — a detached launch's are discarded — so the report
    // is owed to the activity log as well: it is said there as soon as the store can hold it, and
    // that is the owner's last surface when the file itself cannot be written.
    owe_to_activity_log(&line, may_wait);
    // The file is the sink that just failed, so this usually lands in the held buffer; it is still
    // worth attempting, because a full disk or a short write may be transient. A failure of this
    // write is swallowed by the once-per-root guard above rather than reported again.
    let _ = if may_wait {
        record_bytes(root, &Event::new(KIND_FAILURE).body(line.clone()).render())
    } else {
        record_now(root, Event::new(KIND_FAILURE).body(line))
    };
}

/// Owe a line to the ordinary activity log: said by the next write that reaches the file, or as soon
/// as the log store is up, and kept until then. Never through the file that just failed, and never
/// through the captured streams — a detached launch's are discarded.
///
/// `may_wait` is false on the panic hook's path: a line that cannot be queued without waiting is
/// still in the file and on the launch's own stream.
pub fn owe_to_activity_log(line: &str, may_wait: bool) {
    let queued = if may_wait {
        OWED.lock().unwrap_poison().push(line.to_string());
        true
    } else if let Ok(mut owed) = OWED.try_lock() {
        owed.push(line.to_string());
        true
    } else {
        false
    };
    if queued {
        OWED_REPORT.store(true, Ordering::Release);
        // The activity log may already be up — a failure after boot must be said now, not at the
        // next start. The hook path may not touch the subscriber, so it waits for the delivery loop.
        if may_wait {
            report_owed_failures();
        }
    }
}

/// Say the lines the activity log could not take yet — a report made before the subscriber existed,
/// or one made on the panic hook's path. Called once records can be written, by every failure after
/// that, and by the delivery loop: without it such a report would reach neither the file, nor the
/// launch's stream when the launch has none, and would never be said again in that run.
pub(crate) fn report_owed_failures() {
    if !crate::boot::tracing_initialized() {
        return;
    }
    let owed = {
        let mut owed = OWED.lock().unwrap_poison();
        OWED_REPORT.store(false, Ordering::Release);
        std::mem::take(&mut *owed)
    };
    for line in owed {
        tracing::error!("{line}");
    }
}

/// Say how many held records the sink's bound has dropped, through the ordinary activity log — never
/// through the sink that dropped them. Called whenever a write reaches the file, on every failure
/// the writer may wait on, and once records can be written: a drop is therefore always surfaced — the
/// first at once, then once per [`DROP_REPORT_STEP`] of the running total, so a permanently failing
/// sink cannot flood the log it is written to.
pub(crate) fn report_dropped_records() {
    // A warning raised before the subscriber exists goes nowhere, so the count is kept for the first
    // moment it can be said rather than spent on a no-op.
    if !crate::boot::tracing_initialized() {
        return;
    }
    let dropped = DROPPED_RECORDS.swap(0, Ordering::Relaxed);
    if dropped == 0 {
        return;
    }
    let before = DROPS_REPORTED.fetch_add(dropped, Ordering::Relaxed);
    let total = before + dropped;
    if before == 0 || before / DROP_REPORT_STEP != total / DROP_REPORT_STEP {
        tracing::warn!(
            dropped = total,
            "trace records were dropped: the trace file could not be written"
        );
    }
}

/// Write a line to the stream the launch originally had — the terminal, the service manager's
/// journal, or the standard error a short-lived command was started with. Bypasses the captured
/// standard streams so a failure report is never fed back into the sink that failed.
pub fn fallback_write(line: &str) {
    let bytes = line_bytes(line);
    #[cfg(unix)]
    write_line(FALLBACK_FD.load(Ordering::Relaxed), &bytes);
    #[cfg(windows)]
    output::write_fallback(&bytes);
    #[cfg(not(any(unix, windows)))]
    {
        let _ = std::io::stderr().write_all(&bytes);
    }
}

/// Write a line to the launch's original standard output: a launcher's own line keeps the stream it
/// has always used, and only a failure report goes to the error stream.
#[cfg(unix)]
pub(crate) fn fallback_write_stdout(line: &str) {
    write_line(FALLBACK_OUT_FD.load(Ordering::Relaxed), &line_bytes(line));
}

/// The line as bytes, terminated, so a write is one call on a stream that may be a terminal.
fn line_bytes(line: &str) -> Vec<u8> {
    let mut bytes = line.as_bytes().to_vec();
    if !bytes.ends_with(b"\n") {
        bytes.push(b'\n');
    }
    bytes
}

/// One write loop on a descriptor the process may still hold open: true when every byte went out.
/// Async-signal-safe, because the crash handler writes through it; nothing is reported here — there
/// is nothing left to report it to.
#[cfg(unix)]
fn write_line(fd: i32, bytes: &[u8]) -> bool {
    let mut offset = 0;
    while offset < bytes.len() {
        // SAFETY: `write` on an open descriptor is async-signal-safe.
        let written = unsafe {
            libc::write(
                fd,
                bytes[offset..].as_ptr().cast::<libc::c_void>(),
                bytes.len() - offset,
            )
        };
        if written <= 0 {
            return false;
        }
        offset += usize::try_from(written).unwrap_or(bytes.len());
    }
    true
}

/// The descriptor [`fallback_write`] uses. The crash handler writes through it too.
#[cfg(unix)]
pub(crate) fn fallback_fd() -> i32 {
    FALLBACK_FD.load(Ordering::Relaxed)
}

/// The capture pipe's write ends, held while the standard streams are restored for an `exec`.
#[cfg(unix)]
pub(crate) struct HeldStreams([std::os::fd::OwnedFd; 2]);

/// Put the launch's original standard streams back in place of the capture, holding the capture
/// pipe's write ends first so a failed `exec` can put them back. An in-place update hand-off `exec`s
/// with the descriptor table as it is, and the capture's read end belongs to the image that is going
/// away: the replacement must start with the streams its launch had rather than a pipe nobody
/// drains. A stream the launch never had becomes `/dev/null`, which cannot block; a `/dev/null` that
/// cannot be opened leaves the descriptor closed, so a write fails rather than blocks.
///
/// The capture is set aside before the streams leave it, so a reader that ends while the `exec` is
/// being attempted cannot silence the launch's streams — the very streams the replacement needs.
/// `None` when the capture was not live, or a descriptor could not be held: the restore still
/// happens, because a hand-off must not inherit a pipe nobody drains, and only a failed `exec` then
/// loses the capture.
#[cfg(unix)]
pub(crate) fn suspend_capture() -> Option<HeldStreams> {
    use std::os::fd::FromRawFd as _;
    let mut held: [Option<std::os::fd::OwnedFd>; 2] = [None, None];
    for (slot, standard) in held
        .iter_mut()
        .zip([libc::STDOUT_FILENO, libc::STDERR_FILENO])
    {
        // SAFETY: `fcntl` with `F_DUPFD_CLOEXEC` returns a new descriptor owned here, or `-1`.
        let duplicate = unsafe { libc::fcntl(standard, libc::F_DUPFD_CLOEXEC, 0) };
        if duplicate >= 0 {
            // SAFETY: the descriptor is fresh and owned by the value that now holds it.
            *slot = Some(unsafe { std::os::fd::OwnedFd::from_raw_fd(duplicate) });
        }
    }
    // The capture is out of the way before the streams leave it. The restore happens whatever the
    // hold did: a hand-off must never inherit a pipe nobody drains.
    let suspended = CAPTURE_STATE.compare_exchange(CaptureState::Live, CaptureState::Suspended);
    restore_launch_streams();
    let [Some(out), Some(err)] = held else {
        return None;
    };
    suspended.then_some(HeldStreams([out, err]))
}

/// Put the launch's own standard streams back where a capture never took effect or is being given up
/// for an `exec`.
#[cfg(unix)]
fn restore_launch_streams() {
    point_standard_streams(
        FALLBACK_OUT_FD.load(Ordering::Relaxed),
        FALLBACK_FD.load(Ordering::Relaxed),
    );
}

/// Point both standard descriptors at a stream that cannot block: `out`/`err` where they are open,
/// else `/dev/null`, and a closed descriptor when neither is available. The one place the standard
/// streams are re-pointed.
#[cfg(unix)]
fn point_standard_streams(out: i32, err: i32) {
    // SAFETY: `open` on a fixed path is well-defined.
    let null = unsafe { libc::open(c"/dev/null".as_ptr(), libc::O_WRONLY) };
    point_at_sink(libc::STDOUT_FILENO, out, null);
    point_at_sink(libc::STDERR_FILENO, err, null);
    if null >= 0 {
        // SAFETY: the descriptor was opened just above and is not used again.
        unsafe { libc::close(null) };
    }
}

/// Point a standard descriptor at a stream that cannot block: `preferred` when the launch had one,
/// else `/dev/null` (`null`). Where neither can be pointed at — or the redirect itself fails — the
/// descriptor is closed, so a write fails rather than blocks on a pipe nobody drains.
#[cfg(unix)]
fn point_at_sink(standard: i32, preferred: i32, null: i32) {
    // SAFETY: `dup2` and `close` on these descriptors are well-defined.
    unsafe {
        let sink = if preferred >= 0 { preferred } else { null };
        if sink >= 0 && libc::dup2(sink, standard) != -1 {
            return;
        }
        // A redirect that failed leaves the descriptor on whatever it held — the capture pipe, whose
        // reader is gone — so it is closed instead: a write then fails rather than blocks.
        libc::close(standard);
    }
}

/// Put the held capture write ends back onto the standard streams: the hand-off's `exec` failed, and
/// the image that is still running keeps writing to its record — as long as that record's reader is
/// still there to take it.
#[cfg(unix)]
pub(crate) fn resume_capture(held: &HeldStreams) {
    use std::os::fd::AsRawFd as _;
    // Only a capture still set aside can be resumed: a reader that ended in the meantime has left a
    // pipe nobody drains, and putting that back would block the surviving service on a print.
    if !CAPTURE_STATE.compare_exchange(CaptureState::Suspended, CaptureState::Live) {
        return;
    }
    // SAFETY: `dup2` with the descriptors held above is well-defined.
    unsafe {
        libc::dup2(held.0[0].as_raw_fd(), libc::STDOUT_FILENO);
        libc::dup2(held.0[1].as_raw_fd(), libc::STDERR_FILENO);
    }
}

/// How a launch came to exist, for the trace file's one start line.
#[derive(Clone)]
pub struct Launch {
    /// The word the header carries: `terminal`, `desktop`, `update-handoff`, `login`,
    /// `service-manager`, `foreground`, or `unknown` for a marker this build does not know.
    pub via: &'static str,
    /// Whether every managed workspace was paused before the poll loop started — a fact of its own,
    /// not a launch way, so a paused launch from a terminal records both.
    pub paused: bool,
    /// The service manager's own invocation id, when it set one.
    pub invocation: Option<String>,
}

/// How this launch came to exist, recorded once before the first record can be written: a failure
/// that happens before the start line — a lock refusal, an unresolvable storage root — has no start
/// line of its own, so its block must still say how the launch happened.
static LAUNCH: std::sync::OnceLock<Launch> = std::sync::OnceLock::new();

/// Remember how this launch came to exist. The first call wins: one process, one launch.
pub fn set_launch(launch: Launch) {
    let _ = LAUNCH.set(launch);
}

/// The launch's provenance as one line of a failure block, or `None` before [`set_launch`].
#[must_use]
pub(crate) fn launch_line() -> Option<String> {
    let launch = LAUNCH.get()?;
    let paused = if launch.paused { " paused" } else { "" };
    let invocation = launch
        .invocation
        .as_ref()
        .map_or(String::new(), |id| format!(" invocation={id}"));
    Some(format!("launch: via={}{paused}{invocation}", launch.via))
}

/// Record how this launch started: exactly one line per start, with the process id and the time.
/// Called after the instance lock is taken, so a launch the lock turned away writes nothing. The
/// header carries everything; the body is empty because a start has nothing else to say.
#[must_use]
pub fn record_start(root: &Path, launch: &Launch) -> bool {
    let mut event = Event::new(KIND_START)
        .field("pid", std::process::id().to_string())
        .field("via", launch.via)
        .field("version", env!("CARGO_PKG_VERSION"));
    if launch.paused {
        event = event.field("paused", "1");
    }
    if let Some(invocation) = &launch.invocation {
        event = event.field("invocation", invocation.clone());
    }
    record(root, event)
}

/// Whether `root`'s file already holds a `start` event for `pid` — the launcher's check before it
/// writes a line for a service that wrote its own and died before acknowledging. The start line is
/// written immediately before the acknowledgement, so nothing but concurrent output can follow it;
/// the scan is bounded by bytes rather than lines, so a newline-sparse file is never read whole.
/// Only a burst of more than [`START_SCAN_BYTES`] written by another thread inside that one-write
/// window could hide it — and reading the whole unbounded file is the price that would rule out.
/// Unix-only: only a terminal launch detaches and has a launcher.
#[cfg(unix)]
#[must_use]
pub(crate) fn start_recorded(root: &Path, pid: u32) -> bool {
    let path = path(root);
    let Ok(length) = std::fs::metadata(&path).map(|meta| meta.len()) else {
        return false;
    };
    // The scan's own window, not a command-line range: the two bounds are separate rules, so a
    // change to either can never make this scan silently answer `false` and hand the launcher a
    // second start line for one start.
    let Ok(tail) = read::window(
        &path,
        length.saturating_sub(START_SCAN_BYTES),
        START_SCAN_BYTES,
    ) else {
        return false;
    };
    let pid = pid.to_string();
    tail.split(|byte| *byte == b'\n')
        .filter_map(read::parse_header)
        .any(|header| header.kind == KIND_START && header.field("pid") == Some(pid.as_str()))
}

/// How much of the file's end the launcher's start-line check reads: a megabyte is thousands of
/// lines, far more than the start line can be behind.
#[cfg(unix)]
const START_SCAN_BYTES: u64 = 1 << 20;

/// The launcher's one line when the service died before it ever wrote its own: the service never
/// got far enough to report, so the launcher says so instead. Its kind is not [`KIND_START`]: this
/// process never started.
#[cfg(unix)]
#[must_use]
pub(crate) fn record_launch_failed(root: &Path, pid: u32, reason: &str) -> bool {
    record(
        root,
        Event::new(KIND_START_FAILED)
            .field("pid", pid.to_string())
            .field("via", "launcher")
            .body(reason),
    )
}

/// Install the capture that sends the service's own standard output and error into the file, one
/// event per line. Called once, before anything is printed: a second call would install a second
/// pipe, so there is no idempotence to keep.
pub fn install_output_capture(root: &Path) -> std::io::Result<()> {
    // Recorded before the capture so the service's sink keeps its file open for the life of the
    // process even when the capture itself fails.
    let _ = PROCESS_ROOT.set(root.to_path_buf());
    output::install_platform(root)
}

/// The root the process opened for itself — the service's own. Its file stays open for the life of
/// the process, as the record requires; a root the process only writes a diagnostic into is opened
/// per event, so no descriptor is held for a file the process does not own.
static PROCESS_ROOT: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// Capture the launch's original standard output and error for [`fallback_write`] before the capture
/// replaces them. A stream that could not be duplicated is `-1`: nothing to fall back to.
#[cfg(unix)]
pub(crate) fn save_fallback_fds(out: i32, err: i32) {
    FALLBACK_OUT_FD.store(out, Ordering::Relaxed);
    FALLBACK_FD.store(err, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(bytes: &[u8]) -> Vec<&str> {
        std::str::from_utf8(bytes).unwrap().lines().collect()
    }

    #[test]
    fn an_event_declares_its_line_count_and_ends_at_it() {
        let bytes = Event::new("panic")
            .field("pid", "7")
            .field("thread", "main worker")
            .body("first\nsecond\n")
            .render();
        let lines = lines(&bytes);
        assert_eq!(lines.len(), 3, "header plus two continuation lines");
        assert!(lines[0].starts_with(HEADER_PREFIX));
        assert!(lines[0].contains(" lines=2"), "{}", lines[0]);
        assert!(lines[0].contains("pid=7"), "{}", lines[0]);
        assert!(
            lines[0].contains("thread=main%20worker"),
            "a space is escaped so the header stays one line: {}",
            lines[0]
        );
        assert_eq!(&lines[1..], ["first", "second"]);
        assert_eq!(unescape_field("main%20worker"), "main worker");
    }

    #[test]
    fn unescaping_a_field_never_splits_a_multibyte_character() {
        // `%` followed by a three-byte character is not an escape: it is kept, not sliced.
        assert_eq!(unescape_field("%€"), "%€");
        assert_eq!(unescape_field("%25"), "%");
        assert_eq!(unescape_field("%E2%82%AC"), "€");
    }

    #[test]
    fn a_body_line_that_looks_like_a_header_stays_in_its_event() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        let spoof = format!("{HEADER_PREFIX}2026-01-01T00:00:00.000000000+00:00 panic lines=1");
        // A line that is already escaped-looking must survive as itself too.
        let escaped = "\\not an escape";
        assert!(record(
            root,
            Event::new(KIND_OUTPUT).body(format!("ok\n{spoof}\n{escaped}\n"))
        ));
        assert!(record(root, Event::new(KIND_PANIC).body("real")));
        // The reader sees two events, not three, and the forwarded line is still its own text.
        let mut reader = read::Reader::open(&path(root), 0).unwrap();
        let mut kinds = Vec::new();
        while let Some(piece) = reader.next_piece().unwrap() {
            if let read::Piece::Event { header, body, .. } = piece {
                kinds.push(header.kind.clone());
                if header.kind == KIND_OUTPUT {
                    assert_eq!(body, format!("ok\n{spoof}\n{escaped}"));
                }
            }
        }
        assert_eq!(kinds, [KIND_OUTPUT, KIND_PANIC]);
    }

    #[test]
    fn an_empty_body_declares_zero_lines() {
        let bytes = Event::new("start").field("pid", "1").render();
        let lines = lines(&bytes);
        assert_eq!(lines.len(), 1);
        assert!(lines[0].contains(" lines=0"), "{}", lines[0]);
    }

    #[test]
    fn the_header_carries_one_utc_timestamp_with_its_offset() {
        let bytes = Event::new("note").body("x").render();
        let header = lines(&bytes)[0];
        let stamp = header
            .strip_prefix(HEADER_PREFIX)
            .and_then(|rest| rest.split(' ').next())
            .expect("a timestamp after the tag");
        assert!(stamp.ends_with("+00:00"), "UTC with its offset: {stamp}");
        assert!(crate::db::parse_utc_timestamp(stamp).is_ok(), "{stamp}");
    }

    #[test]
    fn an_event_is_appended_and_nothing_already_written_is_touched() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        assert!(record(root, Event::new("note").body("one")));
        let first = std::fs::read(path(root)).unwrap();
        assert!(record(root, Event::new("note").body("two")));
        let all = std::fs::read(path(root)).unwrap();
        assert!(all.starts_with(&first), "the earlier event is untouched");
        assert!(std::str::from_utf8(&all).unwrap().contains("one"));
        assert!(std::str::from_utf8(&all).unwrap().contains("two"));
    }

    #[cfg(unix)]
    #[test]
    fn the_file_is_owner_only() {
        use std::os::unix::fs::PermissionsExt as _;
        let tmp = tempfile::TempDir::new().unwrap();
        assert!(record(tmp.path(), Event::new("note").body("x")));
        let mode = std::fs::metadata(path(tmp.path()))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);
    }

    #[test]
    fn a_repeat_of_one_condition_is_counted_not_written_again() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        assert_eq!(
            record_once(root, "same", Event::new("panic").body("boom")),
            Once::Written
        );
        assert_eq!(
            record_once(root, "same", Event::new("panic").body("boom")),
            Once::Suppressed
        );
        assert_eq!(
            record_once(root, "same", Event::new("panic").body("boom")),
            Once::Suppressed
        );
        let body = std::fs::read_to_string(path(root)).unwrap();
        assert_eq!(body.matches("panic lines=1").count(), 1);
        flush_suppressed(root);
        let body = std::fs::read_to_string(path(root)).unwrap();
        assert!(body.contains("suppressed: 2"), "{body}");
    }

    #[test]
    fn an_event_that_cannot_be_opened_is_held_and_written_by_the_next() {
        let tmp = tempfile::TempDir::new().unwrap();
        // The root path is a file, so the trace file cannot be opened: the event is held, the
        // caller is told, nothing panics.
        let root = tmp.path().join("trace-root");
        std::fs::write(&root, b"not a directory").unwrap();
        assert!(!record(&root, Event::new("note").body("held")));
        // Once the file is writable the held event is flushed ahead of the new one.
        std::fs::remove_file(&root).unwrap();
        assert!(record(&root, Event::new("note").body("next")));
        let body = std::fs::read_to_string(path(&root)).unwrap();
        assert!(body.contains("held"), "{body}");
        assert!(body.contains("next"), "{body}");
    }

    /// The pending buffer's bound is hard: an event larger than the whole buffer is counted as
    /// dropped rather than held, and holding a large one evicts as many of the oldest as it takes.
    #[test]
    #[serial_test::serial(trace_drops)] // the counter is process-global
    fn the_pending_buffer_never_holds_more_than_its_bound() {
        let _globals = GlobalsGuard::capture(None);
        let mut sink = Sink::new();
        let before = DROPPED_RECORDS.load(Ordering::Relaxed);
        sink.hold(&vec![0_u8; MAX_PENDING_BYTES + 1]);
        assert!(sink.pending.is_empty(), "an oversized event is not held");
        assert_eq!(DROPPED_RECORDS.load(Ordering::Relaxed), before + 1);
        // A quarter of the buffer plus a byte each time: the fourth would pass the bound, so the
        // first goes.
        for _ in 0..4 {
            sink.hold(&vec![0_u8; MAX_PENDING_BYTES / 4 + 1]);
        }
        assert_eq!(sink.pending.len(), 3);
        assert!(sink.pending_bytes <= MAX_PENDING_BYTES);
    }

    /// The panic hook must never wait: a panic raised inside the writer holds the sink, and a hook
    /// that waited for it would deadlock. The record lands anyway.
    #[test]
    fn a_record_is_written_without_waiting_for_the_sink() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        let held = SINKS.lock().unwrap_poison();
        assert!(record_now(root, Event::new(KIND_PANIC).body("boom")));
        assert_eq!(
            record_once_now(root, "condition", Event::new(KIND_PANIC).body("boom")),
            Once::Written
        );
        drop(held);
        let body = std::fs::read_to_string(path(root)).unwrap();
        assert_eq!(body.matches("panic lines=1").count(), 2, "{body}");
    }

    #[test]
    fn a_repeat_is_counted_only_after_its_first_block_lands() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path().join("trace-root");
        std::fs::write(&root, b"not a directory").unwrap();
        // The first occurrence cannot be written, so it is not claimed: the next one retries.
        assert_eq!(
            record_once(&root, "condition", Event::new("failure").body("first")),
            Once::Failed
        );
        std::fs::remove_file(&root).unwrap();
        assert_eq!(
            record_once(&root, "condition", Event::new("failure").body("second")),
            Once::Written
        );
        assert_eq!(
            record_once(&root, "condition", Event::new("failure").body("third")),
            Once::Suppressed
        );
        let body = std::fs::read_to_string(path(&root)).unwrap();
        assert_eq!(body.matches("\nsecond\n").count(), 1, "{body}");
        assert!(!body.contains("third"), "{body}");
    }

    /// Puts the process-global counters and the report map back when a test ends, panic included.
    struct GlobalsGuard {
        dropped: u64,
        reported: u64,
        owed_flag: bool,
        owed: Vec<String>,
        root: Option<PathBuf>,
    }

    impl GlobalsGuard {
        fn capture(root: Option<PathBuf>) -> Self {
            Self {
                dropped: DROPPED_RECORDS.load(Ordering::Relaxed),
                reported: DROPS_REPORTED.load(Ordering::Relaxed),
                owed_flag: OWED_REPORT.load(Ordering::Acquire),
                owed: OWED.lock().unwrap_poison().clone(),
                root,
            }
        }
    }

    impl Drop for GlobalsGuard {
        fn drop(&mut self) {
            DROPPED_RECORDS.store(self.dropped, Ordering::Relaxed);
            DROPS_REPORTED.store(self.reported, Ordering::Relaxed);
            OWED_REPORT.store(self.owed_flag, Ordering::Release);
            *OWED.lock().unwrap_poison() = std::mem::take(&mut self.owed);
            if let Some(root) = &self.root {
                REPORTED_WRITE_FAILURE
                    .lock()
                    .unwrap_poison()
                    .retain(|(reported, _)| reported != root);
            }
        }
    }

    #[test]
    #[cfg(unix)]
    fn a_launch_that_never_started_is_not_read_as_a_start() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        let launch = Launch {
            via: "terminal",
            paused: false,
            invocation: None,
        };
        assert!(record_start(root, &launch));
        assert!(
            start_recorded(root, std::process::id()),
            "the service's own start line is found"
        );
        assert!(
            !start_recorded(root, 4242),
            "another process's start line is not this launch's"
        );
        assert!(record_launch_failed(
            root,
            4242,
            "the service ended before it reported starting"
        ));
        assert!(
            !start_recorded(root, 4242),
            "the launcher's line for a launch that never started must not read as a start"
        );
    }

    #[test]
    #[serial_test::serial(trace_drops)] // the counters are process-global
    fn a_dropped_record_is_kept_until_the_log_store_can_hold_it() {
        let _globals = GlobalsGuard::capture(None);
        let tmp = tempfile::TempDir::new().unwrap();
        DROPPED_RECORDS.store(3, Ordering::Relaxed);
        let before = DROPS_REPORTED.load(Ordering::Relaxed);
        assert!(record(tmp.path(), Event::new(KIND_OUTPUT).body("line")));
        // A unit test has no log store, so a warning would go nowhere: the count is kept for the
        // first moment it can be said rather than spent on a no-op.
        assert_eq!(DROPPED_RECORDS.load(Ordering::Relaxed), 3);
        assert_eq!(DROPS_REPORTED.load(Ordering::Relaxed), before);
    }

    #[test]
    #[serial_test::serial(trace_drops)] // the owed list is process-global
    fn an_owed_report_is_kept_until_it_can_be_said() {
        let _globals = GlobalsGuard::capture(None);
        OWED.lock().unwrap_poison().clear();
        OWED_REPORT.store(false, Ordering::Release);
        let line = "mahbot: could not write trace.log";
        owe_to_activity_log(line, true);
        // A unit test runs without an installed subscriber: the line must stay owed rather than be
        // spent on a warning that goes nowhere.
        report_owed_failures();
        assert_eq!(
            OWED.lock().unwrap_poison().as_slice(),
            [line.to_string()],
            "the report is kept until it can be said"
        );
        assert!(
            OWED_REPORT.load(Ordering::Acquire),
            "it is still owed, so the next write tries again"
        );
    }
}
