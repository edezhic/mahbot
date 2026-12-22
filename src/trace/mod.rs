//! The product's own record of its life and deaths: `<storage root>/trace.log`.
//!
//! Not a log — ordinary diagnostics go to the log store. Here live the events that explain a
//! process: how it started, what panicked or faulted, which failure blocks it filed, and what it
//! wrote to its standard streams.
//!
//! # Shape
//!
//! Append-only and unbounded. An event is one tagged header line plus exactly `lines=<n>`
//! continuation lines, written with one `write(2)` so blocks never interleave:
//!
//! ```text
//! [mahbot-trace v1] 2026-12-05T07:37:00.123456789+00:00 panic lines=1 pid=1234 thread=main
//! thread 'main' panicked at src/foo.rs:1:2: boom
//! ```
//!
//! The header carries the UTC timestamp with offset, the version (`v1`) and the kind;
//! continuation lines carry no stamp, and `lines=<n>` finds the event's end — a header where a
//! continuation was expected marks a block cut short by a full disk. Every timestamp is one
//! spelling — UTC with its offset and a fixed nine-digit fraction ([`timestamp`]) — so two
//! records of one instant compare equal as strings.
//!
//! A continuation line beginning with a backslash is escaped — the writer prefixes one, the reader
//! strips it — so forwarded output that itself begins with the tag stays part of its `output`
//! event.
//!
//! # Guarantees
//!
//! Nothing removes or rewrites what is there, and a repeating condition is collapsed per run
//! ([`record_once`]). A failed write is reported through [`report_write_failure`], into the file
//! when it can be, else on the launch's original stream ([`fallback_write`]), though the panic
//! hook's path skips the report when its lock is busy; the hook never waits for a lock and appends
//! straight to the file when the sink is locked ([`record_now`], [`record_once_now`]). An event
//! that cannot be written is held in a bounded buffer and retried by the next write, except on
//! that lock-busy path, which drops it; a record is lost when the buffer overflows, on such a drop,
//! when the process dies with events still held, or for a panic before the hook is installed.
//!
//! Death records live in [`crash`], issues delivery in [`delivery`], output capture in
//! [`install_output_capture`].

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

const FILE_NAME: &str = "trace.log";

/// Every header line's tag; an unknown version is refused.
pub(crate) const HEADER_PREFIX: &str = "[mahbot-trace v1] ";

pub(crate) const KIND_START: &str = "start";
/// A launch that died before reporting starting — not a start ([`KIND_START`]). Unix only.
#[cfg(unix)]
pub(crate) const KIND_START_FAILED: &str = "start-failed";
pub(crate) const KIND_PANIC: &str = "panic";
pub(crate) const KIND_CRASH: &str = "crash";
pub(crate) const KIND_FAILURE: &str = "failure";
pub(crate) const KIND_OUTPUT: &str = "output";
/// The mapping and frames that follow a crash record.
#[cfg(unix)]
pub(crate) const KIND_BACKTRACE: &str = "backtrace";
pub(crate) const KIND_SUPPRESSED: &str = "suppressed";

/// The one timestamp spelling: UTC with offset and nine digits.
#[must_use]
pub(crate) fn timestamp(now: chrono::DateTime<chrono::Utc>) -> String {
    now.to_rfc3339_opts(chrono::SecondsFormat::Nanos, false)
}

/// How many unwritten events are held when the file cannot be written.
const MAX_PENDING_EVENTS: usize = 256;
/// How many bytes of unwritten events are held when the file cannot be written.
const MAX_PENDING_BYTES: usize = 1 << 20;

/// Conditions remembered per run ([`record_once`]); later ones are not remembered.
const MAX_ONCE: usize = 4096;

/// A longer field value is cut: the header stays one readable line.
const MAX_FIELD_VALUE: usize = 200;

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

    /// Use a captured timestamp, so a panic and its crash record name one moment.
    #[must_use]
    pub(crate) fn timestamp(mut self, timestamp: impl Into<String>) -> Self {
        self.timestamp = Some(timestamp.into());
        self
    }

    /// The bytes appended: header, then each body line with its newline.
    #[must_use]
    pub(crate) fn render(&self) -> Vec<u8> {
        let lines: Vec<&str> = self.body.split_terminator('\n').collect();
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

/// Whether a body line must be escaped so it cannot read as the tag.
#[must_use]
pub(crate) fn needs_escape(line: &[u8]) -> bool {
    line.starts_with(HEADER_PREFIX.as_bytes()) || line.starts_with(b"\\")
}

/// Escape a header field: the header is one line of `key=value` pairs.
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

/// Reverse [`escape_field`]; unknown escapes stay, invalid UTF-8 is replaced.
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

/// One open sink: the file for a root and its unwritten events.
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

    /// Open the file if not open; created owner-only, never truncated.
    fn ensure_open(&mut self, root: &Path) -> std::io::Result<()> {
        if self.file.is_none() {
            self.file = Some(open_append(root)?);
        }
        Ok(())
    }

    /// Append one rendered event with one write call, flushing anything held.
    fn write(&mut self, root: &Path, bytes: &[u8]) -> std::io::Result<()> {
        let mut local = None;
        // The service keeps its file open until it restarts; other roots open per event.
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
        let mut failure = None;
        for event in held {
            if failure.is_none()
                && let Err(e) = write_once(file, &event)
            {
                failure = Some(e);
            }
            if failure.is_some() {
                hold_event(&mut self.pending, &mut self.pending_bytes, &event);
            }
        }
        if failure.is_none()
            && let Err(e) = write_once(file, bytes)
        {
            failure = Some(e);
        }
        if failure.is_some() {
            hold_event(&mut self.pending, &mut self.pending_bytes, bytes);
        }
        match failure {
            None => Ok(()),
            Some(error) => Err(error),
        }
    }

    /// Hold an unwritten event, dropping the oldest to keep the bound. A record lost here is
    /// counted and said by [`report_dropped_records`], never written back to the failing file.
    fn hold(&mut self, bytes: &[u8]) {
        hold_event(&mut self.pending, &mut self.pending_bytes, bytes);
    }
}

/// Hold one unwritten event, dropping the oldest to keep the bound.
fn hold_event(pending: &mut Vec<Vec<u8>>, pending_bytes: &mut usize, bytes: &[u8]) {
    if bytes.len() > MAX_PENDING_BYTES {
        // Larger than the whole buffer: holding it would break the bound.
        DROPPED_RECORDS.fetch_add(1, Ordering::Relaxed);
        return;
    }
    // Only with a non-empty buffer: one that cannot fit alone was refused.
    while pending.len() >= MAX_PENDING_EVENTS || *pending_bytes + bytes.len() > MAX_PENDING_BYTES {
        let oldest = pending.remove(0);
        *pending_bytes = pending_bytes.saturating_sub(oldest.len());
        DROPPED_RECORDS.fetch_add(1, Ordering::Relaxed);
    }
    *pending_bytes += bytes.len();
    pending.push(bytes.to_vec());
}

/// One write call; a short write leaves a torn event.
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

/// Open for appending, created owner-only and never truncated.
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

/// The sinks, one per root; production resolves one root for the process.
static SINKS: LazyLock<Mutex<HashMap<PathBuf, Sink>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// The descriptor a failed write falls back to: the launch's stream.
#[cfg(unix)]
static FALLBACK_FD: AtomicI32 = AtomicI32::new(2);
#[cfg(unix)]
static FALLBACK_OUT_FD: AtomicI32 = AtomicI32::new(1);

static DROPPED_RECORDS: AtomicU64 = AtomicU64::new(0);

/// How many drops were reported, so a failing sink cannot flood the log.
static DROPS_REPORTED: AtomicU64 = AtomicU64::new(0);

/// How many further drops pass between two log reports.
const DROP_REPORT_STEP: u64 = 64;

/// The capture pipe's reading end, drained by the fault recorder; `-1` if none.
#[cfg(unix)]
static CAPTURE_READ_FD: AtomicI32 = AtomicI32::new(-1);

/// Where the capture is in its install; a reader ending around the `dup2` strands no pipe.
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
    /// Set aside for an `exec`: the reader lives, but the pipe must not be read.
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

/// [`CaptureState`] as one atomic; `SeqCst` — install and reader are a Dekker pair.
#[cfg(any(unix, windows))]
struct AtomicCaptureState(std::sync::atomic::AtomicU8);

#[cfg(any(unix, windows))]
impl AtomicCaptureState {
    const fn new(state: CaptureState) -> Self {
        Self(std::sync::atomic::AtomicU8::new(state as u8))
    }

    /// Only the unix fault recorder reads the state back.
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

/// The capture's state, set by [`install_output_capture`] and its reader thread.
#[cfg(any(unix, windows))]
static CAPTURE_STATE: AtomicCaptureState = AtomicCaptureState::new(CaptureState::Idle);

/// Record the capture pipe's reading end for [`crate::trace::crash`].
#[cfg(unix)]
pub(crate) fn set_capture_read_fd(fd: i32) {
    CAPTURE_READ_FD.store(fd, Ordering::Release);
}

/// Arm the capture for a test draining the recorder by hand.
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

/// The capture pipe's reading end, or `-1`; the state gates it against a closed descriptor.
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

/// The failures reported this run, by root and kind: one line per condition.
static REPORTED_WRITE_FAILURE: LazyLock<Mutex<HashSet<(PathBuf, std::io::ErrorKind)>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

/// Lines the activity log could not take yet ([`report_owed_failures`]).
static OWED: LazyLock<Mutex<Vec<String>>> = LazyLock::new(|| Mutex::new(Vec::new()));

/// Whether [`OWED`] holds a line, so a check costs a load rather than a lock.
static OWED_REPORT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Per-run dedupe: the conditions claimed and the repeats suppressed since.
static ONCE: LazyLock<Mutex<HashMap<(PathBuf, String), u64>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Append one event to `root`'s file; whether it reached it.
#[must_use]
#[expect(clippy::needless_pass_by_value)] // the caller builds the event and hands it over whole
pub(crate) fn record(root: &Path, event: Event) -> bool {
    record_bytes(root, &event.render())
}

/// What [`record_once`] did with one occurrence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Once {
    /// First occurrence, written.
    Written,
    /// A repeat was counted instead of written.
    Suppressed,
    /// First occurrence unwritten; the failure was reported.
    Failed,
}

/// Append one event, collapsing a repeat of the same condition in this run: the first is written,
/// repeats counted by [`flush_suppressed`]; an unwritten first is not claimed.
pub(crate) fn record_once(root: &Path, key: &str, event: Event) -> Once {
    let key = (root.to_path_buf(), key.to_string());
    // The guard is dropped before the write: `finish` takes it again on failure.
    let claimed = claim(&mut ONCE.lock().unwrap_poison(), &key);
    finish(root, &key, claimed, event, true)
}

/// [`record_once`] without a lock — the hook's path. An unclaimable condition is still written: a
/// record beats a dedupe.
pub(crate) fn record_once_now(root: &Path, key: &str, event: Event) -> Once {
    let key = (root.to_path_buf(), key.to_string());
    let claimed = match ONCE.try_lock() {
        Ok(mut once) => claim(&mut once, &key),
        Err(std::sync::TryLockError::Poisoned(poisoned)) => claim(&mut poisoned.into_inner(), &key),
        Err(std::sync::TryLockError::WouldBlock) => Some(false),
    };
    finish(root, &key, claimed, event, false)
}

/// Claim a condition so two threads cannot both write its first block; `None` is a counted repeat,
/// `Some(false)` written but unremembered.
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
        // The block never landed, so the next occurrence is retried; the hook waits for no map.
        if may_wait {
            ONCE.lock().unwrap_poison().remove(key);
        } else if let Ok(mut once) = ONCE.try_lock() {
            once.remove(key);
        }
    }
    Once::Failed
}

/// Append the counts of conditions suppressed since the last report.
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
        // A condition's identity lines are joined by newlines; one line per condition.
        let _ = writeln!(
            body,
            "condition: {} suppressed: {count}",
            key.replace('\n', "; ")
        );
    }
    let _ = record(root, Event::new(KIND_SUPPRESSED).body(body));
}

/// Suppressed repeats this run, for a crash record written without the lock.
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

/// Append one event without waiting: the hook takes the lock only if free.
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
            // The sink writes again: its dropped count and owed report are said now.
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

/// Report an unwritten record: into the file when it can be, on the launch's original stream, and
/// once per root and kind per run through the activity log. `may_wait` is false on the hook's path.
fn report_write_failure(root: &Path, error: &std::io::Error, may_wait: bool) {
    if may_wait {
        // Counted here, not in the once-per-run report: the first drop is said at once.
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
    // A detached launch has no stream, so the report is owed to the activity log.
    owe_to_activity_log(&line, may_wait);
    // The file is the sink that just failed, so this usually lands in the held buffer.
    let _ = if may_wait {
        record_bytes(root, &Event::new(KIND_FAILURE).body(line.clone()).render())
    } else {
        record_now(root, Event::new(KIND_FAILURE).body(line))
    };
}

/// Owe a line to the activity log, said by the next write that reaches the file or once the store
/// is up. `may_wait` is false on the hook's path.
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
        // The log may already be up; the hook path may not touch the subscriber.
        if may_wait {
            report_owed_failures();
        }
    }
}

/// Say the lines the activity log could not take yet, once records can be written.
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

/// Say how many held records the bound dropped, through the activity log — never through the sink
/// that dropped them: the first at once, then once per [`DROP_REPORT_STEP`] of the running total,
/// so a permanently failing sink cannot flood the log it is written to.
pub(crate) fn report_dropped_records() {
    // A warning before the subscriber exists goes nowhere, so the count waits.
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

/// Write a line to the launch's original stream — terminal, journal or a command's stderr.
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

/// Write a line to the launch's original output: a launcher's line keeps its stream.
#[cfg(unix)]
pub(crate) fn fallback_write_stdout(line: &str) {
    write_line(FALLBACK_OUT_FD.load(Ordering::Relaxed), &line_bytes(line));
}

/// The line as terminated bytes, so a write is one call on a stream.
fn line_bytes(line: &str) -> Vec<u8> {
    let mut bytes = line.as_bytes().to_vec();
    if !bytes.ends_with(b"\n") {
        bytes.push(b'\n');
    }
    bytes
}

/// One write loop on a descriptor the process may hold: true when every byte went out.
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

/// The capture pipe's write ends, held while the streams are restored for an `exec`.
#[cfg(unix)]
pub(crate) struct HeldStreams([std::os::fd::OwnedFd; 2]);

/// Put the launch's original streams back, holding the capture pipe's write ends first so a failed
/// `exec` can restore them: a hand-off `exec`s with the descriptor table as it is, and the
/// capture's read end belongs to the image going away. A stream the launch never had becomes
/// `/dev/null`; one that cannot be opened is closed, so a write fails rather than blocks. The
/// capture is set aside first, so a reader ending during the `exec` cannot silence them; `None`
/// when it was not live.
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
    // The capture is out of the way before the streams leave it; the restore happens regardless.
    let suspended = CAPTURE_STATE.compare_exchange(CaptureState::Live, CaptureState::Suspended);
    restore_launch_streams();
    let [Some(out), Some(err)] = held else {
        return None;
    };
    suspended.then_some(HeldStreams([out, err]))
}

/// Put the launch's own streams back where no capture took effect or one is given up.
#[cfg(unix)]
fn restore_launch_streams() {
    point_standard_streams(
        FALLBACK_OUT_FD.load(Ordering::Relaxed),
        FALLBACK_FD.load(Ordering::Relaxed),
    );
}

/// Point both standard descriptors at a stream that cannot block: `out`/`err`, else `/dev/null`.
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

/// Point a standard descriptor at a stream that cannot block: `preferred`, else `/dev/null`, else
/// closed.
#[cfg(unix)]
fn point_at_sink(standard: i32, preferred: i32, null: i32) {
    // SAFETY: `dup2` and `close` on these descriptors are well-defined.
    unsafe {
        let sink = if preferred >= 0 { preferred } else { null };
        if sink >= 0 && libc::dup2(sink, standard) != -1 {
            return;
        }
        // A failed redirect leaves it on the capture pipe, so it is closed instead.
        libc::close(standard);
    }
}

/// Put the held capture write ends back: the `exec` failed and the image keeps its record.
#[cfg(unix)]
pub(crate) fn resume_capture(held: &HeldStreams) {
    use std::os::fd::AsRawFd as _;
    // Only a capture still set aside can be resumed: an ended reader leaves a pipe nobody drains.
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
    /// The header's word: `terminal`, `desktop`, `update-handoff`, `login`, `service-manager`,
    /// `foreground`.
    pub via: &'static str,
    /// Whether every managed workspace was paused before the poll loop — a fact of its own.
    pub paused: bool,
    /// The service manager's own invocation id, when it set one.
    pub invocation: Option<String>,
}

/// How this launch came to exist, recorded once before the first record.
static LAUNCH: std::sync::OnceLock<Launch> = std::sync::OnceLock::new();

/// Remember how this launch came to exist; the first call wins.
pub fn set_launch(launch: Launch) {
    let _ = LAUNCH.set(launch);
}

/// The launch's provenance as one failure-block line, or `None` before [`set_launch`].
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

/// Record how this launch started: one line per start, with pid and time.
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

/// Whether `root`'s file already holds a `start` event for `pid`, read over a bounded byte window
/// ([`START_SCAN_BYTES`]). Unix-only.
#[cfg(unix)]
#[must_use]
pub(crate) fn start_recorded(root: &Path, pid: u32) -> bool {
    let path = path(root);
    let Ok(length) = std::fs::metadata(&path).map(|meta| meta.len()) else {
        return false;
    };
    // The scan's own window, not a command-line range: a change to either bound cannot make it lie.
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
/// lines.
#[cfg(unix)]
const START_SCAN_BYTES: u64 = 1 << 20;

/// The launcher's line when the service died before writing its own; not [`KIND_START`].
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

/// Install the capture of the service's own output into the file, one event per line.
pub fn install_output_capture(root: &Path) -> std::io::Result<()> {
    // Recorded before the capture so the sink keeps its file open even if the capture fails.
    let _ = PROCESS_ROOT.set(root.to_path_buf());
    output::install_platform(root)
}

/// The root the process opened for itself, its file kept open for its life.
static PROCESS_ROOT: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// Capture the launch's original output and error for [`fallback_write`]; `-1` if unduplicable.
#[cfg(unix)]
pub(crate) fn save_fallback_fds(out: i32, err: i32) {
    FALLBACK_OUT_FD.store(out, Ordering::Relaxed);
    FALLBACK_FD.store(err, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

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
        // The root path is a file, so the trace file cannot be opened: the event is held.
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

    /// Puts the counters and report map back when a test ends, panic included.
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

    /// The bound is hard: an event larger than the whole buffer is counted as dropped.
    #[test]
    #[serial_test::serial(trace_drops)] // the counter is process-global
    fn the_pending_buffer_never_holds_more_than_its_bound() {
        let _globals = GlobalsGuard::capture(None);
        let mut sink = Sink::new();
        let before = DROPPED_RECORDS.load(Ordering::Relaxed);
        sink.hold(&vec![0_u8; MAX_PENDING_BYTES + 1]);
        assert!(sink.pending.is_empty(), "an oversized event is not held");
        assert_eq!(DROPPED_RECORDS.load(Ordering::Relaxed), before + 1);
        // A quarter of the buffer plus a byte each time: the fourth would pass the bound.
        for _ in 0..4 {
            sink.hold(&vec![0_u8; MAX_PENDING_BYTES / 4 + 1]);
        }
        assert_eq!(sink.pending.len(), 3);
        assert!(sink.pending_bytes <= MAX_PENDING_BYTES);
    }

    /// The hook must never wait: a panic inside the writer holds the sink.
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
}
