//! The records the product writes about its own work: produced on the path that earned them,
//! written by a task of their own, never awaited by that path.
//!
//! Every record here is one nobody on the performing path consumes — a model call's row, a failed
//! attempt's, a search's usage row, a session's tool-call batch, a command-line row, a warning row.
//! They all land in the log store, whose ONE connection also serves its periodic pass, its log-line
//! writer and its views: awaiting such a write parks the work that merely reported on itself. So
//! producing one is an [`enqueue`] and never a wait, with the facts read where they happen —
//! including the instant the record describes — and one drain task writing what the queue holds.
//!
//! # The bound
//!
//! At most [`MAX_QUEUED_ITEMS`] records and [`MAX_QUEUED_BYTES`] bytes of their own text; a record
//! that does not fit is DROPPED as a whole and counted in ROWS on the log store's write-failure
//! surface. The condition is the queue being FULL, never the store being unhealthy: a failed write
//! is noted under its class and dropped with no retry, a storage-layer panic absorbed the same way.
//! A record produced while no log store exists — during boot, or a command-line dispatch without
//! tracing — is neither written nor counted.
//!
//! # Ending the process, and wipes
//!
//! Whatever is still queued when the process ends is lost: the drain task is never awaited, while
//! the closing path's own writes go straight to the store. A view that empties a class of records
//! must not be followed by that class landing again ([`wipe`]): the delete and the queue's purge
//! both happen with the drain's writes held off ([`WIPE_GATE`]), and a delete that failed purges
//! nothing.

use crate::logs::{GrepTelemetryRow, LOG_STORE, LogEntry, LogStore};
use crate::stats::{CallSource, LlmFailureRow, LlmRequestRecord};
use crate::util::UnwrapPoison;
use futures_util::FutureExt;
use std::collections::VecDeque;
use std::panic::AssertUnwindSafe;
use std::sync::OnceLock;

const MAX_QUEUED_ITEMS: usize = 4_096;

const MAX_QUEUED_BYTES: usize = 1 << 20;

const ROW_OVERHEAD: usize = 64;

pub(crate) struct ToolCallBatch {
    pub source: CallSource,
    /// `"cli"`/`"cli"` for a command-line operation; the session's agent id and role otherwise.
    pub agent_id: String,
    pub role: String,
    pub workspace: String,
    pub recorded_at: String,
    pub records: Vec<crate::ToolCallRecord>,
}

pub(crate) enum TelemetryRecord {
    LlmRequest(LlmRequestRecord),
    LlmFailure(LlmFailureRow),
    GrepTelemetry(GrepTelemetryRow),
    ToolCalls(ToolCallBatch),
    WarningRow(LogEntry),
}

impl TelemetryRecord {
    /// Every string a record carries is counted here, so a new field must be added to its arm.
    fn estimated_bytes(&self) -> usize {
        fn optional(text: Option<&String>) -> usize {
            text.map_or(0, String::len)
        }

        /// Counted without building it, since `fields` hold unbounded text; a lower bound.
        fn json_len(value: &serde_json::Value) -> usize {
            match value {
                serde_json::Value::Null => 4,
                serde_json::Value::Bool(_) | serde_json::Value::Number(_) => 8,
                serde_json::Value::String(text) => text.len(),
                serde_json::Value::Array(items) => items.iter().map(json_len).sum(),
                serde_json::Value::Object(fields) => fields
                    .iter()
                    .map(|(key, value)| key.len() + json_len(value))
                    .sum(),
            }
        }
        let text = match self {
            Self::LlmRequest(rec) => {
                rec.agent_id.len()
                    + rec.role.len()
                    + rec.workspace.len()
                    + rec.model.len()
                    + rec.routing.len()
                    + rec.recorded_at.len()
                    + rec.purpose.len()
                    + optional(rec.ticket_id.as_ref())
                    + optional(rec.cost_details.as_ref())
                    + optional(rec.upstream_provider.as_ref())
                    + optional(rec.system_fingerprint.as_ref())
                    + optional(rec.finish_reason.as_ref())
                    + optional(rec.failure_class.as_ref())
            }
            Self::LlmFailure(rec) => {
                rec.operation_id.len()
                    + rec.agent_id.len()
                    + rec.role.len()
                    + rec.workspace.len()
                    + rec.model.len()
                    + rec.routing.len()
                    + rec.recorded_at.len()
                    + rec.purpose.len()
                    + rec.failure_class.len()
                    + rec.error_chain.len()
                    + optional(rec.ticket_id.as_ref())
                    + optional(rec.finish_reason.as_ref())
            }
            Self::GrepTelemetry(row) => {
                row.command.len()
                    + row.reason.len()
                    + row.flags.len()
                    + row.mode.len()
                    + row.workspace.len()
                    + row.recorded_at.len()
            }
            Self::ToolCalls(batch) => {
                batch.agent_id.len()
                    + batch.role.len()
                    + batch.workspace.len()
                    + batch.recorded_at.len()
                    + batch
                        .records
                        .iter()
                        .map(|call| {
                            call.tool_name.len()
                                + call.arguments.len()
                                + optional(call.error_message.as_ref())
                                + ROW_OVERHEAD
                        })
                        .sum::<usize>()
            }
            Self::WarningRow(entry) => {
                entry.timestamp.len()
                    + entry.level.len()
                    + entry.target.len()
                    + entry.message.len()
                    + entry.agent_id.len()
                    + entry.agent_role.len()
                    + entry.workspace.len()
                    + entry.ticket.len()
                    + json_len(&entry.fields)
            }
        };
        text + ROW_OVERHEAD
    }

    fn lost_rows(&self) -> u64 {
        match self {
            Self::ToolCalls(batch) => batch.records.len() as u64,
            _ => 1,
        }
    }
}

struct Queued {
    record: TelemetryRecord,
    bytes: usize,
}

#[derive(Default)]
struct QueueState {
    items: VecDeque<Queued>,
    bytes: usize,
}

struct Queue {
    state: std::sync::Mutex<QueueState>,
    /// A push after the drain found the queue empty leaves a permit behind, so nothing is missed.
    wake: tokio::sync::Notify,
}

/// The product's telemetry queue: created once by [`start`], or by a test's own store install.
static QUEUE: OnceLock<Queue> = OnceLock::new();

static DRAIN_STARTED: OnceLock<()> = OnceLock::new();

/// Held across the drain's take-and-write and a wipe's delete and purge, so a wipe can neither miss
/// a record mid-write nor be overtaken by one.
static WIPE_GATE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

pub(crate) fn start() {
    let queue = QUEUE.get_or_init(Queue::new);
    if DRAIN_STARTED.set(()).is_ok() {
        tokio::spawn(drain(queue));
    }
}

pub(crate) fn enqueue(record: TelemetryRecord) {
    if let Some(queue) = sink() {
        queue.push(record);
    }
}

/// What a caller asks before building a record that is not free to build.
pub(crate) fn recording() -> bool {
    sink().is_some()
}

/// `None` when nothing would take it: no queue, or no store for it to reach ([`has_store`]).
fn sink() -> Option<&'static Queue> {
    let queue = QUEUE.get()?;
    has_store().then_some(queue)
}

/// `strip` trims the covered parts out of a record the delete only partly covers — a covered row
/// left in a record that still lands would reappear behind the wipe.
pub(crate) async fn wipe<S, D>(strip: S, delete: D) -> anyhow::Result<u64>
where
    S: FnMut(&mut TelemetryRecord) -> bool,
    D: std::future::Future<Output = anyhow::Result<u64>>,
{
    let _gate = WIPE_GATE.lock().await;
    let deleted = delete.await?;
    if let Some(queue) = QUEUE.get() {
        queue.purge(strip);
    }
    Ok(deleted)
}

impl Queue {
    fn new() -> Self {
        Self {
            state: std::sync::Mutex::new(QueueState::default()),
            wake: tokio::sync::Notify::new(),
        }
    }

    /// The producing path's whole cost and its overflow outcome
    /// ([`crate::logs::record_telemetry_drop`]).
    fn push(&self, record: TelemetryRecord) {
        let bytes = record.estimated_bytes();
        let mut state = self.state.lock().unwrap_poison();
        if state.items.len() >= MAX_QUEUED_ITEMS || state.bytes + bytes > MAX_QUEUED_BYTES {
            drop(state);
            crate::logs::record_telemetry_drop(record.lost_rows());
            // A drop wakes the drain the way a push does, so the line about it is printed.
            self.wake.notify_one();
            return;
        }
        state.bytes += bytes;
        state.items.push_back(Queued { record, bytes });
        drop(state);
        self.wake.notify_one();
    }

    fn take(&self) -> Option<Queued> {
        let mut state = self.state.lock().unwrap_poison();
        let queued = state.items.pop_front()?;
        state.bytes -= queued.bytes;
        Some(queued)
    }

    #[cfg(test)]
    fn clear(&self) {
        *self.state.lock().unwrap_poison() = QueueState::default();
    }

    /// Take the records `strip` drops out of the queue, charging the bytes the survivors gave up.
    fn purge(&self, mut strip: impl FnMut(&mut TelemetryRecord) -> bool) {
        let mut state = self.state.lock().unwrap_poison();
        let mut freed = 0;
        state.items.retain_mut(|queued| {
            if !strip(&mut queued.record) {
                freed += queued.bytes;
                return false;
            }
            // A trimmed record holds less; one left whole keeps the count it was admitted with.
            let bytes = queued.record.estimated_bytes().min(queued.bytes);
            freed += queued.bytes - bytes;
            queued.bytes = bytes;
            true
        });
        state.bytes -= freed;
    }
}

/// Never awaited on the way out, so whatever is queued when the process ends is lost.
async fn drain(queue: &'static Queue) {
    loop {
        write_queued(queue).await;
        queue.wake.notified().await;
    }
}

/// A failed write counts: the record is gone either way.
async fn write_queued(queue: &Queue) -> bool {
    let mut wrote = false;
    loop {
        // Drops a producing path only counted are reported here, never by the worker itself.
        crate::logs::report_telemetry_drops();
        // A wipe either runs before this take or after this write, never in between.
        let _gate = WIPE_GATE.lock().await;
        let Some(queued) = queue.take() else {
            return wrote;
        };
        let Some(store) = log_store() else {
            // The store went away under us: nothing is written and nothing is counted.
            continue;
        };
        // The record is dropped like a failed write and the next one is still attempted.
        if let Err(payload) = AssertUnwindSafe(write(&store, queued.record))
            .catch_unwind()
            .await
        {
            crate::logs::record_telemetry_write_panic(&format!(
                "telemetry record write panic: {}",
                crate::util::panic_message(&*payload)
            ));
        }
        wrote = true;
    }
}

/// Write one record; a failure is noted by [`note_write_failure`] and never retried.
async fn write(store: &LogStore, record: TelemetryRecord) {
    let outcome = match &record {
        TelemetryRecord::LlmRequest(rec) => store.record_llm_request(rec).await,
        TelemetryRecord::LlmFailure(rec) => store.record_llm_failure_row(rec).await,
        TelemetryRecord::GrepTelemetry(row) => store.record_grep_telemetry(row).await,
        TelemetryRecord::ToolCalls(batch) => {
            store
                .flush_batch(
                    &batch.agent_id,
                    &batch.role,
                    &batch.workspace,
                    batch.source,
                    &batch.recorded_at,
                    &batch.records,
                )
                .await
        }
        TelemetryRecord::WarningRow(entry) => store.insert_batch(std::slice::from_ref(entry)).await,
    };
    if let Err(error) = outcome {
        note_write_failure(&record, &error);
    }
}

fn note_write_failure(record: &TelemetryRecord, error: &anyhow::Error) {
    match record {
        TelemetryRecord::LlmRequest(_) => {
            tracing::debug!(error = %error, "Failed to persist LLM request stat");
        }
        TelemetryRecord::LlmFailure(_) => {
            tracing::debug!(error = %error, "Failed to persist LLM attempt failure row");
        }
        TelemetryRecord::GrepTelemetry(_) => {
            tracing::debug!(error = %error, "Failed to persist grep telemetry");
        }
        TelemetryRecord::ToolCalls(batch) => match batch.source {
            CallSource::Agent => tracing::warn!(
                agent_id = %batch.agent_id,
                role = %batch.role,
                error = %error,
                "Failed to flush tool usage stats"
            ),
            CallSource::CommandLine => tracing::warn!(
                error = %error,
                tool = %batch.records.first().map_or("", |call| call.tool_name.as_str()),
                "cli: failed to record the command-line operation"
            ),
        },
        TelemetryRecord::WarningRow(entry) => tracing::debug!(
            error = %error,
            target = %entry.target,
            "could not persist the warning row"
        ),
    }
}

/// In the product they appear together, so a record produced with no store finds no queue either;
/// only the test seam ([`swap_test_log_store`]) can separate them.
fn has_store() -> bool {
    #[cfg(test)]
    if TEST_LOG_STORE.read().unwrap_poison().is_some() {
        return true;
    }
    LOG_STORE.get().is_some()
}

/// The active log store: the boot store, or a test's override. Shared with the durable usage
/// accounting writes, so both see the same store (and the same test seam).
pub(crate) fn log_store() -> Option<LogStore> {
    #[cfg(test)]
    if let Some(store) = TEST_LOG_STORE.read().unwrap_poison().as_ref() {
        return Some(store.clone());
    }
    LOG_STORE.get().cloned()
}

#[cfg(test)]
static TEST_LOG_STORE: std::sync::RwLock<Option<LogStore>> = std::sync::RwLock::new(None);

/// Returns the previous override so a guard can restore it. The redirect is PROCESS-GLOBAL while
/// set, so a test must hold the serial keys covering every global it touches and filter its queries
/// by a test-unique identifier.
#[cfg(test)]
pub(crate) fn swap_test_log_store(store: Option<LogStore>) -> Option<LogStore> {
    QUEUE.get_or_init(Queue::new).clear();
    let mut guard = TEST_LOG_STORE.write().unwrap_poison();
    let previous = guard.take();
    *guard = store;
    previous
}

#[cfg(test)]
pub(crate) async fn drain_for_test() {
    let Some(queue) = QUEUE.get() else {
        return;
    };
    while write_queued(queue).await {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::params;

    /// Marks the rows these tests write: the seam's store is process-global while installed.
    const MARKER: &str = "telemetry-test";

    /// One intercepted shell call's usage row.
    fn telemetry_row(command: &str) -> GrepTelemetryRow {
        GrepTelemetryRow {
            command: command.to_string(),
            served: true,
            reason: String::new(),
            recursive: true,
            piped: false,
            operand_count: 2,
            flags: "-rn".to_string(),
            mode: "Full".to_string(),
            workspace: "/tmp/ws".to_string(),
            grep_count: 1,
            served_count: 1,
            skipped_count: 0,
            duration_ms: Some(3),
            exit_code: Some(0),
            recorded_at: crate::db::now(),
        }
    }

    /// A log row the Logs views' clear can cover, at `level`, naming `message`.
    fn log_row(level: &str, message: &str) -> TelemetryRecord {
        TelemetryRecord::WarningRow(LogEntry {
            timestamp: crate::db::now(),
            level: level.to_string(),
            target: "shell".to_string(),
            message: message.to_string(),
            ..LogEntry::default()
        })
    }

    /// A log row whose message is large enough to matter to the queue's budget.
    fn large_log_row(message_length: usize) -> TelemetryRecord {
        log_row("WARN", &format!("{MARKER}{}", "x".repeat(message_length)))
    }

    /// How many rows of `table` carry the marker in `column`.
    async fn count_marked(store: &LogStore, table: &str, column: &str) -> i64 {
        store
            .conn
            .query_row(
                &format!("SELECT COUNT(*) FROM {table} WHERE {column} LIKE ?1"),
                params![format!("{MARKER}%")],
                |row| row.get::<i64>(0),
            )
            .await
            .expect("count marked rows")
    }

    /// The messages of the marker's log rows, oldest first.
    async fn marked_messages(store: &LogStore) -> Vec<String> {
        store
            .conn
            .query(
                "SELECT message FROM logs WHERE message LIKE ?1 ORDER BY id",
                params![format!("{MARKER}%")],
            )
            .await
            .expect("read the remaining rows")
            .iter()
            .map(|row| row.get::<String>(0).unwrap())
            .collect()
    }

    /// A full queue drops a record instead of waiting, and the drop is counted on its own number.
    #[tokio::test]
    // the seam is process-global, and so are the failure counters this asserts on
    #[serial_test::serial(provider, log_surface)]
    async fn a_full_queue_drops_records_and_counts_them_apart_from_write_failures() {
        let (store, _tmp) = crate::open_test_store!(crate::logs::LogStore, "log");
        let _seam = crate::util::test::install_test_log_store(store.clone());
        let queue = Queue::new();
        let before = crate::logs::log_write_error_info();

        // Six records at a sixth of the byte budget each: five fit, the sixth is dropped.
        for _ in 0..=5 {
            queue.push(large_log_row(MAX_QUEUED_BYTES / 6));
        }

        let after = crate::logs::log_write_error_info();
        assert!(
            after.dropped > before.dropped,
            "the record that did not fit must be counted as a drop"
        );
        assert_eq!(
            after.count, before.count,
            "a drop is the queue being full, not a store write failure"
        );

        write_queued(&queue).await;
        assert_eq!(
            count_marked(&store, "logs", "message").await,
            5,
            "the queue held only what its byte cap allows, and everything it held \
             must still be written"
        );
    }

    /// With the log store's one connection held, the path that produced a record still finishes,
    /// and the record lands once the connection is free.
    #[tokio::test]
    #[serial_test::serial(provider)] // the telemetry store seam is process-global
    async fn producing_a_record_never_waits_for_a_stalled_store() {
        let (store, _tmp) = crate::open_test_store!(crate::logs::LogStore, "log");
        let _seam = crate::util::test::install_test_log_store(store.clone());
        // Wedge the store as a stalled write does: its one writing connection is held.
        let held = store
            .conn
            .begin_tx()
            .await
            .expect("hold the store's connection");
        // The wedge is real: a write does wait for that connection.
        assert!(
            tokio::time::timeout(
                std::time::Duration::from_millis(200),
                store.record_grep_telemetry(&telemetry_row("wedged")),
            )
            .await
            .is_err(),
            "a store write must wait for the held connection"
        );

        let message = format!("{MARKER} stalled store");
        let event = crate::logs::StrayEvent {
            source: crate::logs::STRAY_SOURCE_SHELL,
            message: &message,
            recipe: "",
            scope: "",
            session: "",
            workspace: "/tmp/ws",
            duration_ms: Some(1),
        };
        // A write on this path would park this call for as long as the store is held.
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            crate::logs::record_stray_event(&event);
        })
        .await
        .expect("producing a record must not wait for the store");

        drop(held);
        tokio::time::timeout(std::time::Duration::from_secs(10), drain_for_test())
            .await
            .expect("the drain must write the record once the store is free");
        assert_eq!(
            count_marked(&store, "logs", "message").await,
            1,
            "the record the wedged store could not take must land once it is free"
        );
    }

    /// What the clear's scope reaches never lands after it, and what the scope leaves still does.
    #[tokio::test]
    #[serial_test::serial(provider)] // the telemetry store seam is process-global
    async fn a_wipe_leaves_no_queued_row_of_the_log_scope_behind() {
        let (store, _tmp) = crate::open_test_store!(crate::logs::LogStore, "log");
        let _seam = crate::util::test::install_test_log_store(store.clone());

        // One covered row already written, and one row the Issues scope never covers.
        enqueue(log_row("ERROR", &format!("{MARKER} written error")));
        enqueue(log_row("INFO", &format!("{MARKER} written info")));
        drain_for_test().await;
        // Three still queued when the wipe runs: two the scope covers, one it leaves.
        enqueue(log_row("ERROR", &format!("{MARKER} queued error")));
        enqueue(log_row("WARN", &format!("{MARKER} queued warning")));
        enqueue(log_row("INFO", &format!("{MARKER} queued info")));

        let deleted = store
            .clear_logs(Some("ERROR,WARN"))
            .await
            .expect("wipe the Issues scope");
        assert!(deleted >= 1, "the written error row is there to delete");

        drain_for_test().await;
        assert_eq!(
            marked_messages(&store).await,
            vec![
                format!("{MARKER} written info"),
                format!("{MARKER} queued info"),
            ],
            "the queued rows the scope covers must not land after the wipe, and the \
             rows it leaves must"
        );
    }
}
