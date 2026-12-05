//! Delivering the trace file's panic and crash records into the issues view.
//!
//! The file is append-only, so delivery keeps its own read position as a row of the store that
//! holds the delivered rows (`logs.db`), never in the rows themselves: clearing the issues view
//! deletes `logs` rows and cannot move the position. Losing that store loses the position too, and
//! the next read starts from the beginning and collapses the repeats it sees: a condition re-filed
//! after a position loss is accepted, because a duplicate row is visible where a missing one is not.
//!
//! A record that cannot be parsed is stepped over and reported once. A block cut short by a full
//! disk is left alone while it is the last thing in the file and treated as unreadable once
//! something follows it. Memory is bounded whatever the file's size: one line at a time, rows
//! handed to the store in batches, a capped fingerprint set, and one pass reading a bounded slice of
//! the file so a long backlog is delivered over several ticks.
//!
//! A file rotated or truncated outside the product is read from the beginning again, and repeats
//! within one pass collapse; a record that was already delivered and is still in the new file is
//! delivered a second time, and so is a repeat that a later pass of the same re-read reaches. The
//! reset is recognised from the file's head, not only from its length, so a truncate-and-rewrite
//! that leaves the file longer is caught too. The position is a byte offset, not a record identity,
//! and the file is meant never to be touched — the consequence is stated rather than engineered
//! around.
//!
//! The old `panic.log` (and any `panic.log.drain-*` a previous version left behind) is imported
//! once, at the first start after the upgrade: each file's progress is its own row, so a start that
//! dies mid-file resumes where it stopped and a file that cannot be read is retried without the
//! readable ones being filed again. A file is read a bounded chunk of bytes at a time, and the
//! conditions its siblings already delivered are indexed from each file's own prefix, so a record is
//! never filed twice. The old files stay on disk untouched.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};

use crate::logs::{LogEntry, LogStore};
use crate::util::UnwrapPoison;

use super::read::{Piece, Reader};

/// How often the running service delivers new records.
const DELIVERY_INTERVAL: std::time::Duration = std::time::Duration::from_secs(5);

/// The row key holding the byte position delivery has reached.
const POSITION_KEY: &str = "position";

/// The row key holding the head of the file as it was when the position was stored, so a file
/// rewritten from the beginning — even one that grew — is recognised as reset.
const ANCHOR_KEY: &str = "anchor";

/// How many bytes of the file's head the anchor covers.
const ANCHOR_BYTES: usize = 128;

/// The prefix of a row that records how far into one old file the import reached: `LEGACY_KEY:<file>`,
/// keyed by the file's own name because its path is not durable across an upgrade.
const LEGACY_KEY: &str = "legacy_imported";

/// The old file a previous version wrote panic records to.
const LEGACY_PANIC: &str = "panic.log";

/// The prefix of a file a previous version's drain claimed.
const LEGACY_DRAIN_PREFIX: &str = "panic.log.drain-";

/// The target a delivered panic record carries — the same one the issues view has always shown.
const PANIC_TARGET: &str = "mahbot::panic";

/// The target a delivered crash record carries.
const CRASH_TARGET: &str = "mahbot::crash";

/// How many distinct conditions a from-the-beginning read collapses.
const MAX_COLLAPSED: usize = 4096;

/// The longest line of an old panic file that is still parsed as a record.
const MAX_LEGACY_LINE: usize = 1 << 20;

/// How many bytes of an old file are held before they are collapsed and written. A record may be as
/// long as [`MAX_LEGACY_LINE`], so the bound is bytes rather than records: the import holds this much
/// plus one line, never the file.
const LEGACY_CHUNK_BYTES: u64 = 1 << 20;

/// One old record's identity, as [`log_key`] hashes it.
type LogKey = u64;

/// How many unreadable offsets are remembered for the once-only report.
const MAX_REPORTED: usize = 256;

/// How many rows one delivery pass hands the store before it advances the position, so an
/// unbounded file's backlog never becomes one unbounded batch.
const DELIVERY_BATCH: usize = 256;

/// How many bytes of the file one pass reads before it leaves the rest to the next tick. The file is
/// read on the delivery task, and a reset or a long backlog must not turn one pass into a read of
/// the whole file: the position advances per batch, so the next tick carries on from there.
const PASS_BYTES: u64 = 4 << 20;

/// The last delivery failure said, so an identical repeat is not said again — and cleared by a pass
/// that got through, so a failure after a recovery is said afresh.
static REPORTED_FAILURE: LazyLock<Mutex<Option<String>>> = LazyLock::new(|| Mutex::new(None));
static REPORTED_UNREADABLE: LazyLock<Mutex<HashSet<u64>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

/// Import the old panic files once and deliver everything new. Called at boot after the logs store
/// is open.
pub(crate) async fn deliver_after_boot(store: &LogStore, root: &Path) -> anyhow::Result<u64> {
    // The old files are a separate matter from delivery: one that cannot be read is said on its own,
    // and the records written since the last delivery still reach the issues view below.
    if let Err(error) = import_legacy(store, root).await {
        tracing::warn!(
            "old panic records were not all imported; they are imported again next start: {error:#}"
        );
    }
    deliver(store, root).await
}

/// The running service's delivery loop: a panic the service survives reaches the issues view
/// within seconds, not only at the next start.
pub async fn run_delivery_loop(store: std::sync::Arc<LogStore>) {
    let Some(root) = crate::config::storage_root() else {
        return;
    };
    loop {
        // The boot delivery has just run: sleeping first keeps a failure it reported from being
        // said again a second later.
        if !crate::shutdown::sleep_or_shutdown_or_drain(DELIVERY_INTERVAL).await {
            return;
        }
        // A failure report owed from the panic hook — which may not touch the subscriber — is said
        // here, on a task that may.
        super::report_owed_failures();
        if let Err(e) = deliver(&store, &root).await {
            report_failure(&e);
        }
    }
}

/// Deliver every complete panic or crash record written since the stored position. Returns how
/// many rows were inserted. Rows are inserted in bounded batches, each committing its rows and the
/// position together, so a long backlog never becomes one unbounded allocation and a failed commit
/// re-reads the same records rather than filing them twice.
async fn deliver(store: &LogStore, root: &Path) -> anyhow::Result<u64> {
    let path = super::path(root);
    let stored = stored_position(store).await?;
    let stored_anchor = stored_value(store, ANCHOR_KEY).await?;
    // The file is opened, its head is read — the only way a truncate-and-rewrite that leaves the
    // file LONGER is visible, and resuming mid-file would skip everything before the old offset —
    // and one bounded pass is collected, all on the blocking pool: the delivery task must not do
    // file I/O, and one open serves both the head check and the read.
    let pass =
        tokio::task::spawn_blocking(move || read_pass(&path, stored, stored_anchor.as_deref()))
            .await??;
    // No file yet: nothing was ever recorded, which is not a failure — and a tick that got through
    // clears the last failure, so the next one is said rather than swallowed as a repeat.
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
    // The head is written only when it is not already what the store holds: a tick that delivers
    // records must not re-state it every batch, so the value is consumed by the first commit.
    let mut new_anchor = anchor_changed.then_some(anchor);
    // A position that is not there yet, or a file that was reset, is read from the beginning: what
    // it holds may have been delivered before, so a repeat within this pass is collapsed. Collapse
    // reaches no further on purpose — a repeat a later pass files again is a duplicate row, which is
    // visible, where a set carried between passes could silently drop a record that was never filed.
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
    // An idle tick has nothing new to record: writing the same position back would churn the
    // store's single writing connection every five seconds for no reason. A reset is the one case
    // where an unchanged position must still be written, or every later tick re-detects it.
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
    // A pass that got through clears the last failure, so the next one is said rather than being
    // swallowed as a repeat for the rest of the process.
    *REPORTED_FAILURE.lock().unwrap_poison() = None;
    Ok(delivered)
}

/// One bounded pass over the file, blocking, so [`deliver`] hands it to the blocking pool.
struct Pass {
    /// The complete pieces the pass found.
    pieces: Vec<Piece>,
    /// The byte the pass started at.
    start: u64,
    /// The file's head, and whether the store does not already hold it.
    anchor: String,
    anchor_changed: bool,
    /// The stored position is past the end, or the head moved: the file was reset.
    reset: bool,
}

/// Open the file, read its head, and collect one bounded pass from where delivery resumes: a long
/// backlog is delivered over several ticks, each advancing the position, rather than holding the
/// delivery task for the whole file. `None` when the file does not exist yet.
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

/// The first [`ANCHOR_BYTES`] bytes of the file, as text. Every event begins with the tag, so the
/// head of any file this product wrote is valid UTF-8. The reader that follows seeks to its own
/// position, so this leaves the cursor where it stopped.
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

/// Whether the file's head is no longer what it was when the position was stored. A stored head the
/// file no longer begins with — because it is shorter now, or different — means the file was reset.
fn head_changed(stored: Option<&str>, current: &str) -> bool {
    stored.is_some_and(|stored| !current.starts_with(stored))
}

/// The issues-view row one complete event contributes, or `None` when it is not a death record or
/// a repeat the from-the-beginning read already collapsed.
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
    // The whole payload: a multi-line panic message reached the issues view whole before, and its
    // later lines are usually the part that explains it.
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

/// What makes two records the same one: the target, the message and where it happened. The location
/// is in the header, so two panics that share a message but not a place stay two rows.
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
    // Every fact the header carries: the issues view renders whatever is there, and a field this
    // list forgot would silently stop reaching it. `lines` is structural and never a field.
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

/// Insert `rows` and the bookkeeping rows (`key`/`value` pairs) — the position, an old file's
/// progress, the file's head — in one transaction: a failure leaves all of them where they were, so
/// the next pass re-reads the same records instead of delivering them a second time.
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

/// Update-then-insert one `trace_delivery` row through the product's canonical helper: the update
/// runs first, and the insert is the `ON CONFLICT DO NOTHING` form, so a row another writer created
/// in between is not an error.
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

/// Deliver the panic records a previous version left in `panic.log` and its claimed drain files.
/// The files are read, never renamed or removed. Each file's progress is its own row, so a file that
/// cannot be read — or a start that dies mid-file — resumes where it stopped rather than delivering
/// the records again.
async fn import_legacy(store: &LogStore, root: &Path) -> anyhow::Result<()> {
    // The listing and one stat per file are blocking: the boot task must not do them. A file that
    // cannot be stat'ed joins the unreadable ones below rather than stopping its siblings: what can
    // be read is delivered, and the import stays open so the next start retries.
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
    // One condition is one row however many old files hold it: a drain file repeats the live file's
    // records, and a file imported on an earlier start — or earlier in this one — repeats them too,
    // so the index takes every record already delivered, up to each file's own position. A file that
    // cannot be read here leaves the index incomplete, which would file a sibling's copies again, so
    // the import fails and the next start retries with a whole one.
    let mut imported = HashSet::new();
    let prefixes: Vec<(PathBuf, u64)> = files
        .iter()
        .filter(|(_, _, offset, _)| *offset > 0)
        .map(|(file, _, offset, _)| (file.clone(), *offset))
        .collect();
    if !prefixes.is_empty() {
        // Reading the old files' delivered prefixes is blocking: the boot task must not do it.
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

/// The row that records how far into one old file the import reached. The name is the file's own,
/// because its path is not durable across an upgrade.
fn marker_key(file: &Path) -> String {
    format!("{LEGACY_KEY}:{}", file_name(file))
}

/// An old file's own name, which is what its progress row is keyed by: its path is not durable
/// across an upgrade.
fn file_name(file: &Path) -> String {
    file.file_name().map_or_else(
        || file.display().to_string(),
        |name| name.to_string_lossy().into_owned(),
    )
}

/// One old file from where the import stopped, a bounded chunk at a time: a leftover a previous
/// version's drain claimed has no size bound of its own, so the import never holds it whole. Each
/// chunk's rows and the position they reach commit together, so a death between two chunks resumes
/// rather than repeating. The chunk itself is read on the blocking pool: the boot task must not do
/// blocking file I/O, and the marker already resumes from a byte offset, so a chunk is one open.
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
/// Only the conditions are kept — no rows are built for records that were delivered on an earlier
/// start.
fn note_imported(file: &Path, end: u64, imported: &mut HashSet<LogKey>) -> anyhow::Result<()> {
    let mut records = LegacyRecords::open(file, 0, end)?;
    while !records.at_end() {
        note(&records.next_chunk()?, imported);
    }
    Ok(())
}

/// One old file's records, [`LEGACY_CHUNK_BYTES`] at a time, each line kept to at most
/// [`MAX_LEGACY_LINE`] bytes. `consumed` is the byte position the reader has reached, always the end
/// of a whole line, so the import can resume from it; `end` is where reading stops.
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

    /// The next chunk of parsed records; empty once the file is exhausted.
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

    /// The byte position the reader has reached, for the import's progress row.
    const fn consumed(&self) -> u64 {
        self.consumed
    }

    /// Whether [`next_chunk`](Self::next_chunk) read the file to its end.
    const fn at_end(&self) -> bool {
        self.at_end
    }

    /// Read one line, keeping at most [`MAX_LEGACY_LINE`] bytes of it. `false` at the end of the
    /// file or at `end`.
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

/// Note the conditions these records carry, without building rows: the index of what an old file has
/// already delivered.
fn note(records: &[LogEntry], imported: &mut HashSet<LogKey>) {
    for record in records {
        if imported.len() >= MAX_COLLAPSED {
            return;
        }
        imported.insert(log_key(record));
    }
}

/// The identity of one condition in an old panic file: its target, its message and the fields that
/// came with it. Hashed rather than held, so the index costs one number per condition.
fn log_key(record: &LogEntry) -> LogKey {
    use std::hash::{Hash as _, Hasher as _};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    record.target.hash(&mut hasher);
    record.message.hash(&mut hasher);
    record.fields.hash(&mut hasher);
    hasher.finish()
}

/// One row per distinct panic condition: a document whose every page panics files one row carrying
/// how many it was, stamped at the last. `imported` holds the conditions earlier chunks and files
/// already delivered, so a repeat of one of those is dropped rather than filed again.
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
                // The index is capped: past it a repeat costs one duplicate row rather than
                // unbounded memory.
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

/// Say an unreadable record once per offset, through the ordinary activity log.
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

/// Say a delivery failure through the ordinary activity log, once for as long as it stays the same.
/// The records stay in the file for the next attempt.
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

    /// One line of an old `panic.log`, as the record format wrote it.
    fn old_panic_line(message: &str) -> String {
        format!(
            "{}\n",
            serde_json::json!({
                "timestamp": "2026-01-01T00:00:00+00:00",
                "level": "WARN",
                "target": PANIC_TARGET,
                "message": message,
                "fields": {},
            })
        )
    }

    /// What the issues view holds, in filing order.
    async fn delivered(store: &LogStore) -> Vec<String> {
        store
            .conn
            .query_map_strict("SELECT message FROM logs ORDER BY rowid", (), |row| {
                row.get::<String>(0)
            })
            .await
            .unwrap()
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
        // Clearing the issues view removes the rows, not the position.
        store
            .conn
            .execute("DELETE FROM logs WHERE level IN ('ERROR','WARN')", ())
            .await
            .unwrap();
        assert_eq!(deliver(&store, root).await.unwrap(), 0);
    }

    #[tokio::test]
    async fn a_backlog_larger_than_one_batch_is_delivered_and_the_position_advances() {
        let (store, dir) = store().await;
        let root = dir.path();
        let total = DELIVERY_BATCH + 5;
        for index in 0..total {
            write(
                root,
                super::super::Event::new("panic").body(format!("boom {index}")),
            );
        }
        assert_eq!(deliver(&store, root).await.unwrap(), total as u64);
        let count: i64 = store
            .conn
            .query_row(
                "SELECT COUNT(*) FROM logs WHERE target = ?1",
                crate::db::params![PANIC_TARGET],
                |row| row.get(0),
            )
            .await
            .unwrap();
        assert_eq!(count, i64::try_from(total).expect("a small batch count"));
        assert_eq!(deliver(&store, root).await.unwrap(), 0, "nothing new");
    }

    #[tokio::test]
    async fn a_rotated_file_is_read_from_the_beginning_and_its_repeats_collapse() {
        let (store, dir) = store().await;
        let root = dir.path();
        write(root, super::super::Event::new("panic").body("first"));
        assert_eq!(deliver(&store, root).await.unwrap(), 1);
        // Truncated outside the product: the stored position is past the end, so the reader starts
        // again from the beginning. Repeats within that re-read collapse to one row.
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
        // Rewritten from the beginning and left LONGER than before: the stored position is not past
        // the end, so only the head shows that everything before it is new.
        std::fs::write(
            super::super::path(root),
            b"[mahbot-trace v1] 2026-01-01T00:00:00.000000000+00:00 panic lines=1 pid=9\nsecond\n",
        )
        .unwrap();
        assert_eq!(deliver(&store, root).await.unwrap(), 1);
    }

    #[tokio::test]
    async fn a_rotation_that_leaves_the_file_empty_advances_the_position() {
        let (store, dir) = store().await;
        let root = dir.path();
        write(root, super::super::Event::new("panic").body("first"));
        assert_eq!(deliver(&store, root).await.unwrap(), 1);
        std::fs::write(super::super::path(root), b"").unwrap();
        assert_eq!(deliver(&store, root).await.unwrap(), 0);
        // The position is written back even though it did not move, so the rotation is not
        // re-detected on every later tick.
        assert_eq!(stored_position(&store).await.unwrap(), Some(0));
    }

    #[tokio::test]
    async fn a_delivered_row_carries_only_the_fields_its_header_has() {
        let (store, dir) = store().await;
        let root = dir.path();
        write(
            root,
            super::super::Event::new("panic")
                .field("pid", "7")
                .field("contained", "true")
                .body("boom"),
        );
        deliver(&store, root).await.unwrap();
        let fields: String = store
            .conn
            .query_row(
                "SELECT fields FROM logs WHERE target = ?1",
                crate::db::params![PANIC_TARGET],
                |row| row.get(0),
            )
            .await
            .unwrap();
        let fields: serde_json::Value = serde_json::from_str(&fields).unwrap();
        assert_eq!(fields["pid"], "7");
        assert_eq!(fields["contained"], "true");
        assert!(
            fields.get("signal").is_none(),
            "an absent fact is omitted rather than written as null: {fields}"
        );
    }

    #[tokio::test]
    async fn a_lost_position_reads_from_the_beginning_and_collapses_repeats() {
        let (store, dir) = store().await;
        let root = dir.path();
        write(root, super::super::Event::new("panic").body("same"));
        write(root, super::super::Event::new("panic").body("same"));
        write(root, super::super::Event::new("panic").body("other"));
        assert_eq!(deliver(&store, root).await.unwrap(), 2);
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

    #[tokio::test]
    async fn an_unreadable_old_file_does_not_re_deliver_the_readable_one() {
        let (store, dir) = store().await;
        let root = dir.path();
        std::fs::write(root.join(LEGACY_PANIC), old_panic_line("old")).unwrap();
        // A directory with the drain prefix reads as an error, so the import is retried next start —
        // without filing the readable file's records a second time, and without failing delivery.
        std::fs::create_dir(root.join(format!("{LEGACY_DRAIN_PREFIX}broken"))).unwrap();
        deliver_after_boot(&store, root).await.unwrap();
        deliver_after_boot(&store, root).await.unwrap();
        let count: i64 = store
            .conn
            .query_row(
                "SELECT COUNT(*) FROM logs WHERE message = 'old'",
                (),
                |row| row.get(0),
            )
            .await
            .unwrap();
        assert_eq!(
            count, 1,
            "the readable file is imported once, not once per boot"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn an_old_file_that_cannot_be_statted_does_not_hold_back_the_others() {
        let (store, dir) = store().await;
        let root = dir.path();
        std::fs::write(root.join(LEGACY_PANIC), old_panic_line("old")).unwrap();
        // A claimed drain file whose target is gone cannot be stat'ed: the readable file is still
        // delivered, and the import stays open for the next start to retry.
        std::os::unix::fs::symlink(
            root.join("missing"),
            root.join(format!("{LEGACY_DRAIN_PREFIX}dangling")),
        )
        .unwrap();
        deliver_after_boot(&store, root).await.unwrap();
        assert_eq!(delivered(&store).await, ["old"]);
        deliver_after_boot(&store, root).await.unwrap();
        assert_eq!(
            delivered(&store).await,
            ["old"],
            "delivered once, not once per start"
        );
    }

    #[tokio::test]
    async fn a_resumed_old_file_indexes_what_it_already_delivered() {
        let (store, dir) = store().await;
        let root = dir.path();
        let first = old_panic_line("first");
        let legacy = root.join(LEGACY_PANIC);
        std::fs::write(&legacy, format!("{first}{}", old_panic_line("second"))).unwrap();
        // A start that died after the first record: the marker holds the byte it reached, so the
        // next import continues from there instead of filing the first record again.
        commit(
            &store,
            &[],
            &[(&marker_key(&legacy), first.len().to_string())],
            None,
        )
        .await
        .unwrap();
        // A drain file repeats both records. The one already delivered is recognised from the
        // resumed file's own prefix — the part it delivered on the earlier start — and is not filed
        // a second time.
        std::fs::write(
            root.join(format!("{LEGACY_DRAIN_PREFIX}1-0")),
            format!("{first}{}", old_panic_line("second")),
        )
        .unwrap();
        deliver_after_boot(&store, root).await.unwrap();
        assert_eq!(delivered(&store).await, ["second"]);
    }

    #[tokio::test]
    async fn a_resumed_single_old_file_indexes_what_it_already_delivered() {
        let (store, dir) = store().await;
        let root = dir.path();
        let first = old_panic_line("first");
        let legacy = root.join(LEGACY_PANIC);
        // The same condition on both sides of the position an earlier start reached.
        std::fs::write(
            &legacy,
            format!("{first}{}{first}", old_panic_line("second")),
        )
        .unwrap();
        commit(
            &store,
            &[],
            &[(&marker_key(&legacy), first.len().to_string())],
            None,
        )
        .await
        .unwrap();
        deliver_after_boot(&store, root).await.unwrap();
        assert_eq!(
            delivered(&store).await,
            ["second"],
            "the delivered prefix is indexed"
        );
    }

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
