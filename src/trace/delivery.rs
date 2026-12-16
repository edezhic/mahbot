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

use std::collections::HashSet;
use std::path::Path;
use std::sync::{LazyLock, Mutex};

use crate::logs::{LogEntry, LogStore};
use crate::util::UnwrapPoison;

use super::read::{Piece, Reader};

const DELIVERY_INTERVAL: std::time::Duration = std::time::Duration::from_secs(5);

const POSITION_KEY: &str = "position";

/// The head when the position was stored, so a rewrite from the beginning is caught.
const ANCHOR_KEY: &str = "anchor";

const ANCHOR_BYTES: usize = 128;

/// The target a delivered panic record carries.
const PANIC_TARGET: &str = "mahbot::panic";

const CRASH_TARGET: &str = "mahbot::crash";

const MAX_COLLAPSED: usize = 4096;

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
