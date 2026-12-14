//! Delivering the trace file's panic and crash records into the issues view.
//!
//! The file is append-only, so the read position is a row of `logs.db` beside the delivered rows,
//! never in them: clearing the issues view deletes rows and cannot move it. A lost store loses the
//! position, and the next read collapses the repeats it sees — a duplicate row is visible where a
//! missing one is not.
//!
//! An unparseable record is stepped over and reported once; a block cut short by a full disk is
//! left alone while it is last in the file. Memory is bounded: one line at a time, batched rows, a
//! capped fingerprint set, a bounded slice per pass.
//!
//! A file rotated or truncated outside the product is re-read from the beginning, repeats within a
//! pass collapsing; a record already delivered and still in the new file is delivered a second
//! time. A reset is recognised from the file's head, not only its length. The position is a byte
//! offset, not a record identity.
//!
//! The old `panic.log` and any `panic.log.drain-*` are imported once, each file's progress being
//! its own row; the old files stay on disk untouched.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};

use crate::logs::{LogEntry, LogStore};
use crate::util::UnwrapPoison;

use super::read::{Piece, Reader};

const DELIVERY_INTERVAL: std::time::Duration = std::time::Duration::from_secs(5);

const POSITION_KEY: &str = "position";

/// The head when the position was stored, so a rewrite from the beginning is caught.
const ANCHOR_KEY: &str = "anchor";

const ANCHOR_BYTES: usize = 128;

/// Row-key prefix for how far into one old file the import reached, keyed by name: a path is not
/// durable across an upgrade.
const LEGACY_KEY: &str = "legacy_imported";

const LEGACY_PANIC: &str = "panic.log";

const LEGACY_DRAIN_PREFIX: &str = "panic.log.drain-";

/// The target a delivered panic record carries.
const PANIC_TARGET: &str = "mahbot::panic";

const CRASH_TARGET: &str = "mahbot::crash";

const MAX_COLLAPSED: usize = 4096;

const MAX_LEGACY_LINE: usize = 1 << 20;

/// Bytes of an old file held before collapse: the bound is bytes plus one line, never the file.
const LEGACY_CHUNK_BYTES: u64 = 1 << 20;

type LogKey = u64;

/// How many unreadable offsets are remembered for the once-only report.
const MAX_REPORTED: usize = 256;

/// Rows one pass hands the store before advancing the position.
const DELIVERY_BATCH: usize = 256;

/// Bytes one pass reads before the next tick: the file is read on the delivery task, so a reset or
/// a backlog must not make one pass a whole-file read.
const PASS_BYTES: u64 = 4 << 20;

/// The last failure said, so an identical repeat is not said again — cleared by a pass that got
/// through.
static REPORTED_FAILURE: LazyLock<Mutex<Option<String>>> = LazyLock::new(|| Mutex::new(None));
static REPORTED_UNREADABLE: LazyLock<Mutex<HashSet<u64>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

pub(crate) async fn deliver_after_boot(store: &LogStore, root: &Path) -> anyhow::Result<u64> {
    // The old files are separate: one that cannot be read is said on its own, and records written
    // since still reach the issues view.
    if let Err(error) = import_legacy(store, root).await {
        tracing::warn!(
            "old panic records were not all imported; they are imported again next start: {error:#}"
        );
    }
    deliver(store, root).await
}

/// The delivery loop: a panic the service survives reaches the issues view within seconds.
pub async fn run_delivery_loop(store: std::sync::Arc<LogStore>) {
    let Some(root) = crate::config::storage_root() else {
        return;
    };
    loop {
        if !crate::shutdown::sleep_or_shutdown_or_drain(DELIVERY_INTERVAL).await {
            return;
        }
        // A report owed from the panic hook — which may not touch the subscriber — is said here, on
        // a task that may.
        super::report_owed_failures();
        if let Err(e) = deliver(&store, &root).await {
            report_failure(&e);
        }
    }
}

/// Deliver every complete record since the stored position, returning rows inserted. Each batch
/// commits rows and position together, so a failed commit re-reads rather than skipping.
async fn deliver(store: &LogStore, root: &Path) -> anyhow::Result<u64> {
    let path = super::path(root);
    let stored = stored_position(store).await?;
    let stored_anchor = stored_value(store, ANCHOR_KEY).await?;
    // One open serves both the head check and the bounded pass, on the blocking pool: only the head
    // shows a rewrite that left the file LONGER, and the delivery task must not do file I/O.
    let pass =
        tokio::task::spawn_blocking(move || read_pass(&path, stored, stored_anchor.as_deref()))
            .await??;
    // No file yet is not a failure; a tick that got through clears the last failure.
    let Some(pass) = pass else {
        *REPORTED_FAILURE.lock().unwrap_poison() = None;
        return Ok(0);
    };
    let Pass {
        pieces,
        start,
        anchor,
        anchor_changed,
        reset,
    } = pass;
    // The head is written only when the store does not hold it, so the first commit consumes it.
    let mut new_anchor = anchor_changed.then_some(anchor);
    // A missing position or a reset is read from the beginning, collapsing repeats within this pass
    // only: a set carried between passes could silently drop a record that was never filed.
    let mut collapse: Option<HashSet<u64>> = (stored.is_none() || reset).then(HashSet::new);
    let mut rows = Vec::new();
    let mut position = start;
    let mut complete = start;
    let mut delivered = 0_u64;
    for piece in pieces {
        match piece {
            Piece::Unreadable { start, next } => {
                report_unreadable(start);
                complete = next;
            }
            Piece::Event {
                header, body, end, ..
            } => {
                complete = end;
                if let Some(entry) = deliverable(&header, &body, collapse.as_mut()) {
                    rows.push(entry);
                }
            }
            Piece::Tail => {}
        }
        if rows.len() >= DELIVERY_BATCH {
            commit(
                store,
                &rows,
                &[(POSITION_KEY, complete.to_string())],
                new_anchor.take().as_deref(),
            )
            .await?;
            delivered += rows.len() as u64;
            rows.clear();
            position = complete;
        }
    }
    // An idle tick writes nothing, or the store's single writing connection churns every five
    // seconds; a reset must still be written, or every later tick re-detects it.
    if !rows.is_empty() || complete != position || reset {
        commit(
            store,
            &rows,
            &[(POSITION_KEY, complete.to_string())],
            new_anchor.take().as_deref(),
        )
        .await?;
        delivered += rows.len() as u64;
    }
    *REPORTED_FAILURE.lock().unwrap_poison() = None;
    Ok(delivered)
}

/// One bounded pass over the file, blocking.
struct Pass {
    pieces: Vec<Piece>,
    start: u64,
    anchor: String,
    anchor_changed: bool,
    reset: bool,
}

/// Read the head and collect one bounded pass from where delivery resumes, so a backlog spans
/// ticks. `None` when the file does not exist yet.
fn read_pass(
    path: &Path,
    stored: Option<u64>,
    stored_anchor: Option<&str>,
) -> anyhow::Result<Option<Pass>> {
    let mut file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let length = file
        .metadata()
        .map_err(|error| anyhow::anyhow!("the trace file's length could not be read: {error}"))?
        .len();
    let anchor = head_of(&mut file)
        .map_err(|error| anyhow::anyhow!("the trace file's head could not be read: {error}"))?;
    let reset =
        stored.is_some_and(|position| position > length) || head_changed(stored_anchor, &anchor);
    let start = if reset { 0 } else { stored.unwrap_or(0) };
    let mut reader = Reader::with_file(file, start, length)?;
    let mut pieces = Vec::new();
    while let Some(piece) = reader.next_piece()? {
        let end = match &piece {
            Piece::Tail => break,
            Piece::Unreadable { next, .. } => *next,
            Piece::Event { end, .. } => *end,
        };
        pieces.push(piece);
        if end.saturating_sub(start) >= PASS_BYTES {
            break;
        }
    }
    let anchor_changed = stored_anchor != Some(anchor.as_str());
    Ok(Some(Pass {
        pieces,
        start,
        anchor,
        anchor_changed,
        reset,
    }))
}

/// The first [`ANCHOR_BYTES`] bytes as text — every event begins with the tag, so it is valid UTF-8
/// — leaving the cursor where it stopped.
fn head_of(file: &mut std::fs::File) -> std::io::Result<String> {
    use std::io::Read as _;
    let mut buffer = [0_u8; ANCHOR_BYTES];
    let mut filled = 0;
    while filled < buffer.len() {
        let read = file.read(&mut buffer[filled..])?;
        if read == 0 {
            break;
        }
        filled += read;
    }
    Ok(String::from_utf8_lossy(&buffer[..filled]).into_owned())
}

/// Whether the head is no longer what it was when the position was stored: shorter or different
/// means reset.
fn head_changed(stored: Option<&str>, current: &str) -> bool {
    stored.is_some_and(|stored| !current.starts_with(stored))
}

/// The row one complete event contributes, or `None` for a non-death record or a collapsed repeat.
fn deliverable(
    header: &super::read::Header,
    body: &str,
    collapse: Option<&mut HashSet<u64>>,
) -> Option<LogEntry> {
    let target = match header.kind.as_str() {
        super::KIND_PANIC => PANIC_TARGET,
        super::KIND_CRASH => CRASH_TARGET,
        _ => return None,
    };
    let message = if body.trim().is_empty() {
        format!("{} record", header.kind)
    } else {
        body.trim_end().to_string()
    };
    if let Some(seen) = collapse
        && seen.len() < MAX_COLLAPSED
        && !seen.insert(fingerprint(header, target, &message))
    {
        return None;
    }
    Some(row(header, target, message))
}

/// What makes two records the same: target, message and place, so two panics sharing a message stay
/// two rows.
fn fingerprint(header: &super::read::Header, target: &str, message: &str) -> u64 {
    use std::hash::{Hash as _, Hasher as _};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    target.hash(&mut hasher);
    message.hash(&mut hasher);
    header
        .field("location")
        .unwrap_or_default()
        .hash(&mut hasher);
    hasher.finish()
}

fn row(header: &super::read::Header, target: &str, message: String) -> LogEntry {
    // Every fact the header carries: a field this list forgot would silently stop reaching the
    // issues view.
    let fields: serde_json::Map<String, serde_json::Value> = header
        .fields
        .iter()
        .map(|(key, value)| (key.clone(), serde_json::Value::from(value.as_str())))
        .collect();
    LogEntry {
        timestamp: header.timestamp.clone(),
        level: "WARN".to_string(),
        target: target.to_string(),
        message,
        fields: serde_json::Value::Object(fields),
        ..LogEntry::default()
    }
}

async fn stored_value(store: &LogStore, key: &str) -> anyhow::Result<Option<String>> {
    let value: Option<String> = store
        .conn
        .query_optional(
            "SELECT value FROM trace_delivery WHERE key = ?1",
            crate::db::params![key],
            |row| row.get::<String>(0),
        )
        .await?;
    Ok(value)
}

async fn stored_position(store: &LogStore) -> anyhow::Result<Option<u64>> {
    Ok(stored_value(store, POSITION_KEY)
        .await?
        .and_then(|value| value.parse().ok()))
}

/// Insert `rows` and the bookkeeping rows in one transaction, so a failure leaves them where they
/// were and the next pass re-reads rather than skipping.
async fn commit(
    store: &LogStore,
    rows: &[LogEntry],
    values: &[(&str, String)],
    anchor: Option<&str>,
) -> anyhow::Result<()> {
    let tx = store.conn.begin_tx().await?;
    LogStore::insert_batch_in(&tx, rows).await?;
    for (key, value) in values {
        upsert_in(&tx, key, value).await?;
    }
    if let Some(anchor) = anchor {
        upsert_in(&tx, ANCHOR_KEY, anchor).await?;
    }
    tx.commit().await?;
    Ok(())
}

/// Update-then-insert one `trace_delivery` row through the canonical helper, so a row another
/// writer created is not an error.
async fn upsert_in(tx: &crate::db::TxGuard<'_>, key: &str, value: &str) -> anyhow::Result<()> {
    tx.upsert_row(
        "UPDATE trace_delivery SET value = ?2 WHERE key = ?1",
        || crate::db::params![key, value],
        "INSERT INTO trace_delivery (key, value) VALUES (?1, ?2) ON CONFLICT (key) DO NOTHING",
        crate::db::params![key, value],
    )
    .await?;
    Ok(())
}

/// Deliver the panic records a previous version left in `panic.log` and its drain files, reading
/// them, never renaming or removing. Each file's progress is its own row, so an unreadable one
/// resumes where it stopped.
async fn import_legacy(store: &LogStore, root: &Path) -> anyhow::Result<()> {
    // The listing and one stat per file are blocking: the boot task must not do them. A file that
    // cannot be stat'ed joins the unreadable ones and the import stays open.
    let owned = root.to_path_buf();
    let (listed, mut unreadable) = tokio::task::spawn_blocking(move || {
        let mut listed = Vec::new();
        let mut failed = Vec::new();
        for file in legacy_files(&owned) {
            match std::fs::metadata(&file) {
                Ok(metadata) => listed.push((file, metadata.len())),
                Err(error) => failed.push(format!("{}: {error}", file.display())),
            }
        }
        (listed, failed)
    })
    .await?;
    let mut files = Vec::new();
    for (file, length) in listed {
        let marker = marker_key(&file);
        let offset: u64 = stored_value(store, &marker)
            .await?
            .and_then(|value| value.parse().ok())
            .unwrap_or(0);
        files.push((file, marker, offset, offset >= length));
    }
    if unreadable.is_empty() && files.iter().all(|(_, _, _, done)| *done) {
        return Ok(());
    }
    // One condition is one row however many old files hold it — a drain file repeats the live
    // file's records, and an earlier import repeats them too — so the index takes every record
    // already delivered. An unreadable file makes the import fail, so the next start retries with a
    // whole one.
    let mut imported = HashSet::new();
    let prefixes: Vec<(PathBuf, u64)> = files
        .iter()
        .filter(|(_, _, offset, _)| *offset > 0)
        .map(|(file, _, offset, _)| (file.clone(), *offset))
        .collect();
    if !prefixes.is_empty() {
        imported = tokio::task::spawn_blocking(move || {
            let mut imported = HashSet::new();
            for (file, end) in prefixes {
                note_imported(&file, end, &mut imported)?;
            }
            Ok::<_, anyhow::Error>(imported)
        })
        .await??;
    }
    for (file, marker, offset, done) in files {
        if done {
            continue;
        }
        if let Err(error) = import_legacy_file(store, &file, &marker, offset, &mut imported).await {
            unreadable.push(format!("{}: {error}", file.display()));
        }
    }
    if unreadable.is_empty() {
        Ok(())
    } else {
        Err(anyhow::anyhow!("{}", unreadable.join("; ")))
    }
}

/// The row recording how far into one old file the import reached, keyed by name.
fn marker_key(file: &Path) -> String {
    format!("{LEGACY_KEY}:{}", file_name(file))
}

/// An old file's own name, which keys its progress row.
fn file_name(file: &Path) -> String {
    file.file_name().map_or_else(
        || file.display().to_string(),
        |name| name.to_string_lossy().into_owned(),
    )
}

/// One old file from where the import stopped, a bounded chunk at a time: a leftover drain file has
/// no size bound. Each chunk's rows and position commit together, so a death resumes. The chunk is
/// read on the blocking pool.
async fn import_legacy_file(
    store: &LogStore,
    file: &Path,
    marker: &str,
    from: u64,
    imported: &mut HashSet<LogKey>,
) -> anyhow::Result<()> {
    let mut from = from;
    loop {
        let chunk = {
            let file = file.to_path_buf();
            tokio::task::spawn_blocking(move || {
                let mut records = LegacyRecords::open(&file, from, u64::MAX)?;
                let chunk = records.next_chunk()?;
                Ok::<_, std::io::Error>((chunk, records.consumed(), records.at_end()))
            })
            .await??
        };
        let (chunk, consumed, at_end) = chunk;
        let rows = collapse(chunk, imported);
        commit(store, &rows, &[(marker, consumed.to_string())], None).await?;
        if at_end {
            return Ok(());
        }
        from = consumed;
    }
}

/// Note what one old file has already delivered, so its records are not filed again from a sibling.
fn note_imported(file: &Path, end: u64, imported: &mut HashSet<LogKey>) -> anyhow::Result<()> {
    let mut records = LegacyRecords::open(file, 0, end)?;
    while !records.at_end() {
        note(&records.next_chunk()?, imported);
    }
    Ok(())
}

/// One old file's records, [`LEGACY_CHUNK_BYTES`] at a time. `consumed` is always a whole-line end,
/// so the import can resume from it; `end` is where reading stops.
struct LegacyRecords {
    reader: std::io::BufReader<std::fs::File>,
    line: Vec<u8>,
    consumed: u64,
    end: u64,
    at_end: bool,
}

impl LegacyRecords {
    fn open(file: &Path, from: u64, end: u64) -> std::io::Result<Self> {
        use std::io::Seek as _;
        let mut file = std::fs::File::open(file)?;
        file.seek(std::io::SeekFrom::Start(from))?;
        Ok(Self {
            reader: std::io::BufReader::new(file),
            line: Vec::new(),
            consumed: from,
            end,
            at_end: false,
        })
    }

    fn next_chunk(&mut self) -> std::io::Result<Vec<LogEntry>> {
        let mut records = Vec::new();
        let start = self.consumed;
        while self.consumed - start < LEGACY_CHUNK_BYTES {
            if !self.next_line()? {
                self.at_end = true;
                break;
            }
            if let Ok(record) = serde_json::from_slice::<LogEntry>(&self.line) {
                records.push(record);
            }
        }
        Ok(records)
    }

    const fn consumed(&self) -> u64 {
        self.consumed
    }

    const fn at_end(&self) -> bool {
        self.at_end
    }

    /// Read one line, keeping at most [`MAX_LEGACY_LINE`] bytes; `false` at the end.
    fn next_line(&mut self) -> std::io::Result<bool> {
        if self.consumed >= self.end {
            return Ok(false);
        }
        self.line.clear();
        let Some((_, consumed)) =
            super::read::read_capped_line(&mut self.reader, &mut self.line, MAX_LEGACY_LINE)?
        else {
            return Ok(false);
        };
        self.consumed += consumed;
        Ok(true)
    }
}

fn legacy_files(root: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let live = root.join(LEGACY_PANIC);
    if live.exists() {
        files.push(live);
    }
    if let Ok(dir) = std::fs::read_dir(root) {
        for entry in dir.flatten() {
            let name = entry.file_name();
            if name.to_string_lossy().starts_with(LEGACY_DRAIN_PREFIX) {
                files.push(entry.path());
            }
        }
    }
    files
}

fn note(records: &[LogEntry], imported: &mut HashSet<LogKey>) {
    for record in records {
        if imported.len() >= MAX_COLLAPSED {
            return;
        }
        imported.insert(log_key(record));
    }
}

/// The identity of one condition in an old panic file, hashed rather than held.
fn log_key(record: &LogEntry) -> LogKey {
    use std::hash::{Hash as _, Hasher as _};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    record.target.hash(&mut hasher);
    record.message.hash(&mut hasher);
    record.fields.hash(&mut hasher);
    hasher.finish()
}

/// One row per distinct condition: a document whose every page panics files one row carrying how
/// many it was, stamped at the last.
fn collapse(records: Vec<LogEntry>, imported: &mut HashSet<LogKey>) -> Vec<LogEntry> {
    let mut rows: Vec<LogEntry> = Vec::new();
    let mut seen: std::collections::HashMap<LogKey, usize> = std::collections::HashMap::new();
    for record in records {
        let key = log_key(&record);
        match seen.entry(key) {
            std::collections::hash_map::Entry::Occupied(slot) => {
                let row = &mut rows[*slot.get()];
                row.timestamp = record.timestamp;
                if let Some(fields) = row.fields.as_object_mut() {
                    let occurrences = fields
                        .get("occurrences")
                        .and_then(serde_json::Value::as_u64);
                    fields.insert(
                        "occurrences".to_string(),
                        (occurrences.unwrap_or(1) + 1).into(),
                    );
                }
            }
            std::collections::hash_map::Entry::Vacant(slot) => {
                if imported.contains(&key) {
                    continue;
                }
                // The index is capped: past it a repeat costs a duplicate row rather than unbounded
                // memory.
                if imported.len() < MAX_COLLAPSED {
                    imported.insert(key);
                }
                slot.insert(rows.len());
                rows.push(record);
            }
        }
    }
    rows
}

fn report_unreadable(offset: u64) {
    let mut reported = REPORTED_UNREADABLE.lock().unwrap_poison();
    if reported.len() >= MAX_REPORTED || !reported.insert(offset) {
        return;
    }
    drop(reported);
    tracing::warn!(
        offset,
        "trace.log holds a record that cannot be parsed; it was stepped over"
    );
}

/// Say a delivery failure through the activity log, once while it stays the same; the records stay
/// in the file for the next attempt.
pub(crate) fn report_failure(error: &anyhow::Error) {
    let text = format!("{error:#}");
    let mut reported = REPORTED_FAILURE.lock().unwrap_poison();
    if reported.as_deref() == Some(text.as_str()) {
        return;
    }
    *reported = Some(text.clone());
    drop(reported);
    tracing::warn!("trace records not yet delivered to the issues view: {text}");
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn store() -> (LogStore, tempfile::TempDir) {
        let dir = tempfile::TempDir::new().unwrap();
        let store = LogStore::open(dir.path()).await.unwrap();
        (store, dir)
    }

    fn write(root: &Path, event: super::super::Event) -> u64 {
        assert!(super::super::record(root, event));
        std::fs::metadata(super::super::path(root)).unwrap().len()
    }

    #[tokio::test]
    async fn a_panic_record_is_delivered_once_and_the_position_survives() {
        let (store, dir) = store().await;
        let root = dir.path();
        write(
            root,
            super::super::Event::new("panic")
                .field("pid", "1")
                .field("location", "src/x.rs:1:1")
                .body("boom"),
        );
        assert_eq!(deliver(&store, root).await.unwrap(), 1);
        assert_eq!(deliver(&store, root).await.unwrap(), 0, "already delivered");
        let count: i64 = store
            .conn
            .query_row(
                "SELECT COUNT(*) FROM logs WHERE target = ?1",
                crate::db::params![PANIC_TARGET],
                |row| row.get(0),
            )
            .await
            .unwrap();
        assert_eq!(count, 1);
    }

    #[tokio::test]
    async fn the_position_is_its_own_row_not_a_log_row() {
        let (store, dir) = store().await;
        let root = dir.path();
        write(root, super::super::Event::new("panic").body("boom"));
        deliver(&store, root).await.unwrap();
        store
            .conn
            .execute("DELETE FROM logs WHERE level IN ('ERROR','WARN')", ())
            .await
            .unwrap();
        assert_eq!(deliver(&store, root).await.unwrap(), 0);
    }

    #[tokio::test]
    async fn a_rotated_file_is_read_from_the_beginning_and_its_repeats_collapse() {
        let (store, dir) = store().await;
        let root = dir.path();
        write(root, super::super::Event::new("panic").body("first"));
        assert_eq!(deliver(&store, root).await.unwrap(), 1);
        // Truncated outside the product: the position is past the end, so the reader starts again
        // and repeats collapse.
        std::fs::write(super::super::path(root), b"").unwrap();
        write(root, super::super::Event::new("panic").body("again"));
        write(root, super::super::Event::new("panic").body("again"));
        assert_eq!(deliver(&store, root).await.unwrap(), 1);
    }

    #[tokio::test]
    async fn a_rewrite_that_leaves_the_file_longer_is_still_a_reset() {
        let (store, dir) = store().await;
        let root = dir.path();
        write(root, super::super::Event::new("panic").body("first"));
        assert_eq!(deliver(&store, root).await.unwrap(), 1);
        // Rewritten and left LONGER: only the head shows that everything before it is new.
        std::fs::write(
            super::super::path(root),
            b"[mahbot-trace v1] 2026-01-01T00:00:00.000000000+00:00 panic lines=1 pid=9\nsecond\n",
        )
        .unwrap();
        assert_eq!(deliver(&store, root).await.unwrap(), 1);
    }

    #[tokio::test]
    async fn the_old_panic_file_is_imported_once_and_left_untouched() {
        let (store, dir) = store().await;
        let root = dir.path();
        let record = serde_json::json!({
            "timestamp": "2026-01-01T00:00:00+00:00",
            "level": "WARN",
            "target": PANIC_TARGET,
            "message": "old",
            "fields": {},
        });
        let legacy = root.join(LEGACY_PANIC);
        std::fs::write(&legacy, format!("{record}\n")).unwrap();
        let claimed = root.join(format!("{LEGACY_DRAIN_PREFIX}1-0"));
        std::fs::write(&claimed, format!("{record}\n")).unwrap();
        deliver_after_boot(&store, root).await.unwrap();
        assert!(legacy.exists(), "the old file stays on disk");
        assert!(claimed.exists(), "a claimed file stays on disk");
        let count: i64 = store
            .conn
            .query_row(
                "SELECT COUNT(*) FROM logs WHERE message = 'old'",
                (),
                |row| row.get(0),
            )
            .await
            .unwrap();
        assert_eq!(count, 1, "repeats across the old files collapse");
        deliver_after_boot(&store, root).await.unwrap();
        let again: i64 = store
            .conn
            .query_row(
                "SELECT COUNT(*) FROM logs WHERE message = 'old'",
                (),
                |row| row.get(0),
            )
            .await
            .unwrap();
        assert_eq!(again, 1, "imported once");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_torn_block_followed_by_an_event_is_stepped_over_and_the_event_delivered() {
        let (store, dir) = store().await;
        let root = dir.path();
        let mut bytes =
            b"[mahbot-trace v1] 2026-01-01T00:00:00+00:00 panic lines=2 pid=1\ntorn\n".to_vec();
        bytes.extend_from_slice(
            &super::super::Event::new("panic")
                .field("pid", "2")
                .body("after")
                .render(),
        );
        std::fs::write(super::super::path(root), bytes).unwrap();
        assert_eq!(
            deliver(&store, root).await.unwrap(),
            1,
            "the later event survives"
        );
        let message: String = store
            .conn
            .query_row(
                "SELECT message FROM logs WHERE target = ?1",
                crate::db::params![PANIC_TARGET],
                |row| row.get(0),
            )
            .await
            .unwrap();
        assert_eq!(message, "after");
    }

    #[tokio::test]
    async fn a_torn_tail_is_left_for_the_next_pass() {
        let (store, dir) = store().await;
        let root = dir.path();
        let path = super::super::path(root);
        std::fs::write(
            &path,
            b"[mahbot-trace v1] 2026-01-01T00:00:00+00:00 panic lines=2 pid=1\nonly one\n",
        )
        .unwrap();
        assert_eq!(deliver(&store, root).await.unwrap(), 0);
        assert_eq!(
            stored_position(&store).await.unwrap(),
            None,
            "the torn block is not passed"
        );
    }
}
