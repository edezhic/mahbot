//! Persistent per-ticket phase history (`ticket_chronicle`), the Manager's source for grouped
//! `<ticket-updates>` notifications.
//!
//! [`start_subscriber`] is the main write path: a synchronous callback the drainer runs before
//! broadcasting, not a lossy channel, so a transition is materialized by the time a [`drain`]
//! returns. A transition that wakes the Manager also records its own hop inside the transition
//! transaction ([`record_transition_tx`]), so the notification's `<ticket-updates>` block includes
//! it; the CDC materializer ignores the duplicate through the unique index.
//!
//! Delivery is at-most-once: `drain` advances the cursor and prunes the workspace's acknowledged
//! rows before the caller persists or routes the block, so a crash in between loses it. The cursor
//! is the monotonic AUTOINCREMENT `id`, seeded at service start; `INSERT OR IGNORE` against the
//! unique transition index absorbs a re-materialized change. Pruning is per-workspace and only for
//! a seeded cursor, so one lagging workspace cannot drop another's history. Consecutive hops of one
//! ticket share a `• {ticket_id}:` header.

use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::sync::{Mutex, OnceLock};

use crate::agent::role::SYSTEM_ROLE;
use crate::db::{Connection, Row, TxGuard, params};
use crate::pipeline::board::{TicketPhase, store as board};
use crate::util::UnwrapPoison;

/// Absent or blank actor falls back to [`SYSTEM_ROLE`], shared by both paths so the fallbacks
/// cannot drift.
fn attributed_actor(raw: Option<&str>) -> &str {
    raw.filter(|s| !s.trim().is_empty()).unwrap_or(SYSTEM_ROLE)
}

fn text_cell(row: &Row, idx: usize) -> String {
    row.get_value(idx)
        .ok()
        .and_then(|v| v.as_text().cloned())
        .unwrap_or_default()
}

/// Last delivered chronicle row id per workspace; `-1` means not yet seeded.
type Cursor = i64;

static CURSORS: OnceLock<Mutex<HashMap<String, Cursor>>> = OnceLock::new();

/// Serializes [`drain`]'s cursor read + advance; without it two concurrent drains deliver the same
/// `<ticket-updates>` block twice.
static CURSOR_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// RFC 3339 service start, captured once at boot; only later rows are delivered.
static SERVICE_START: OnceLock<String> = OnceLock::new();

/// Hops a notifying transition recorded synchronously inside its transaction, keyed by their
/// dedup identity. The CDC materializer removes the key and skips the hop even if its row was
/// already pruned, so the same transition is never materialized twice.
static SYNCHRONOUS_HOPS: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();

fn hop_key(ticket_id: &str, workspace_name: &str, source: &str, target: &str, at: &str) -> String {
    format!("{ticket_id}\0{workspace_name}\0{source}\0{target}\0{at}")
}

/// Idempotent; must run during startup before any [`drain`].
pub fn init_global() {
    let _ = SERVICE_START.get_or_init(crate::db::now);
    CURSORS.get_or_init(|| Mutex::new(HashMap::new()));
}

/// Run `f` over the workspace cursor map, panicking if [`init_global`] has not run.
fn with_cursors<R>(f: impl FnOnce(&mut HashMap<String, Cursor>) -> R) -> R {
    let mut map = CURSORS
        .get()
        .expect("chronicle not initialized — call init_global() first")
        .lock()
        .unwrap_poison();
    f(&mut map)
}

fn cursor_for(workspace_name: &str) -> Cursor {
    with_cursors(|map| *map.entry(workspace_name.to_string()).or_insert(-1))
}

fn advance_cursor(workspace_name: &str, last_id: i64) {
    with_cursors(|map| {
        map.insert(workspace_name.to_string(), last_id);
    });
}

/// Serialize a transition notification's chronicle read with a Manager turn's drain, so the same
/// buffered hops cannot be delivered twice.
pub(crate) async fn drain_lock() -> tokio::sync::MutexGuard<'static, ()> {
    CURSOR_LOCK.lock().await
}

/// Record a transition's own hop inside its transaction so a notification that wakes the Manager
/// carries it. The CDC materializer later ignores the same hop through the dedup index (the
/// `at` matches the transition's `updated_at`).
pub(crate) async fn record_transition_tx(
    tx: &TxGuard<'_>,
    ticket_id: &str,
    workspace_name: &str,
    source: TicketPhase,
    target: TicketPhase,
    at: &str,
    actor: &str,
) -> anyhow::Result<()> {
    tx.execute(
        "INSERT OR IGNORE INTO ticket_chronicle (ticket_id, workspace_name, source_phase, \
         target_phase, at, actor) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        params![
            ticket_id,
            workspace_name,
            source.as_ref(),
            target.as_ref(),
            at,
            attributed_actor(Some(actor))
        ],
    )
    .await?;
    SYNCHRONOUS_HOPS
        .get_or_init(|| Mutex::new(HashSet::new()))
        .lock()
        .unwrap_poison()
        .insert(hop_key(
            ticket_id,
            workspace_name,
            source.as_ref(),
            target.as_ref(),
            at,
        ));
    Ok(())
}

/// Read the workspace's pending hops inside a transition transaction, including the hop recorded
/// there, and return the `<ticket-updates>` block with the cursor to advance to after commit. The
/// caller holds [`drain_lock`].
pub(crate) async fn pending_tx(
    tx: &TxGuard<'_>,
    workspace_name: &str,
) -> anyhow::Result<(String, i64)> {
    let mut cursor = cursor_for(workspace_name);
    if cursor < 0 {
        let service_start = SERVICE_START.get().cloned().unwrap_or_else(crate::db::now);
        cursor = tx
            .execute_one(
                "SELECT COALESCE(MAX(id), 0) FROM ticket_chronicle \
                 WHERE workspace_name = ?1 AND at <= ?2",
                params![workspace_name, service_start],
                |row| row.get::<i64>(0),
            )
            .await?;
    }
    let rows = tx
        .query(
            "SELECT id, ticket_id, source_phase, target_phase, at, actor \
             FROM ticket_chronicle \
             WHERE workspace_name = ?1 AND id > ?2 ORDER BY id",
            params![workspace_name, cursor],
        )
        .await?;
    if rows.is_empty() {
        return Ok((String::new(), cursor));
    }
    let hops = hops_from_rows(&rows);
    let last_id = rows
        .iter()
        .filter_map(|row| row.get_value(0).ok())
        .filter_map(|value| value.as_integer().copied())
        .max()
        .unwrap_or(cursor);
    Ok((format_chronicle(&hops), last_id))
}

/// Advance the workspace cursor after a transition notification committed and prune the acked
/// rows. The caller holds [`drain_lock`].
pub(crate) async fn finish_drain(workspace_name: &str, last_id: i64) {
    advance_cursor(workspace_name, last_id);
    if let Err(e) = prune_acked(&board().conn).await {
        tracing::warn!(error = %e, "chronicle prune after notification failed");
    }
}

/// Register the CDC subscriber once per process. Synchronous, so a transition is materialized by
/// the time the drainer's flush returns.
pub fn start_subscriber() {
    static STARTED: OnceLock<()> = OnceLock::new();
    if STARTED.get().is_some() {
        return;
    }
    let _ = STARTED.set(());
    let conn = board().conn.clone();
    crate::db::cdc::register_ticket_materializer(move |event| {
        let conn = conn.clone();
        Box::pin(async move {
            // Prune only when a row was inserted, so no-op updates skip the DELETE.
            if apply_change(&conn, event).await? {
                prune_acked(&conn).await?;
            }
            Ok(())
        })
    });
}

/// A text column from the event's after-record, or `None` when absent or non-text.
fn after_text<'a>(event: &'a crate::db::cdc::ChangeEvent, column: &str) -> Option<&'a str> {
    event
        .after
        .as_ref()
        .and_then(|r| r.get(column))
        .and_then(crate::db::cdc::CdcValue::as_text)
}

/// Materialize one phase change into a `ticket_chronicle` row. Returns whether a row was actually
/// inserted.
async fn apply_change(
    conn: &Connection,
    event: &crate::db::cdc::ChangeEvent,
) -> anyhow::Result<bool> {
    if event.table != "tickets" || event.change_type != crate::db::cdc::ChangeType::Update {
        return Ok(false);
    }
    let before_phase = event
        .before
        .as_ref()
        .and_then(|r| r.get("phase"))
        .and_then(crate::db::cdc::CdcValue::as_text);
    let after_phase = after_text(event, "phase");
    let (Some(before), Some(after)) = (before_phase, after_phase) else {
        return Ok(false);
    };
    if before == after {
        return Ok(false);
    }
    let ticket_id = event.ticket_id().unwrap_or_default();
    let source: TicketPhase = before.parse()?;
    let target: TicketPhase = after.parse()?;
    let workspace = after_text(event, "workspace_name").unwrap_or_default();
    // The transition's own RFC 3339 `updated_at` (microsecond precision, stable across a re-drain)
    // keeps two same-second hops apart; falls back to the CDC commit time.
    let at = after_text(event, "updated_at").map_or_else(
        || {
            chrono::DateTime::<chrono::Utc>::from_timestamp(event.change_time, 0)
                .map_or_else(crate::db::now, |dt| dt.to_rfc3339())
        },
        str::to_string,
    );
    let actor = attributed_actor(after_text(event, "last_transition_actor"));
    let key = hop_key(ticket_id, workspace, source.as_ref(), target.as_ref(), &at);
    if let Some(hops) = SYNCHRONOUS_HOPS.get() {
        let mut guard = hops.lock().unwrap_poison();
        if guard.remove(&key) {
            return Ok(false);
        }
    }
    let rows = conn
        .execute(
            "INSERT OR IGNORE INTO ticket_chronicle (ticket_id, workspace_name, source_phase, \
             target_phase, at, actor) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                ticket_id,
                workspace,
                source.as_ref(),
                target.as_ref(),
                at,
                actor
            ],
        )
        .await?;
    Ok(rows > 0)
}

/// Delete acked rows strictly per-workspace; an unseeded cursor keeps its whole table, since
/// deleting would drop entries the manager never saw.
async fn prune_acked(conn: &Connection) -> anyhow::Result<()> {
    let pairs: Vec<(String, i64)> = with_cursors(|map| {
        map.iter()
            .filter(|(_, c)| **c >= 0)
            .map(|(ws, c)| (ws.clone(), *c))
            .collect()
    });
    for (workspace, last_id) in pairs {
        conn.execute(
            "DELETE FROM ticket_chronicle WHERE workspace_name = ?1 AND id <= ?2",
            params![workspace, last_id],
        )
        .await?;
    }
    Ok(())
}

/// Drain a workspace's un-delivered rows and advance its watermark, returning the
/// `<ticket-updates>` block (empty when nothing is pending). The first drain seeds the cursor from
/// the service-start baseline.
///
/// # Panics
///
/// If [`init_global`] has not run, or the board store is uninitialized.
#[must_use]
pub(crate) async fn drain(workspace_name: &str) -> String {
    let conn = &board().conn;
    // Held across the read + advance, so a concurrent drain cannot deliver the same block twice
    // (see [`CURSOR_LOCK`]). The block is built after release.
    let cursor_guard = CURSOR_LOCK.lock().await;
    let mut cursor = cursor_for(workspace_name);
    if cursor < 0 {
        let service_start = SERVICE_START.get().cloned().unwrap_or_else(crate::db::now);
        match conn
            .query_row(
                "SELECT COALESCE(MAX(id), 0) FROM ticket_chronicle \
                 WHERE workspace_name = ?1 AND at <= ?2",
                params![workspace_name, service_start],
                |row| row.get(0),
            )
            .await
        {
            Ok(seed) => {
                cursor = seed;
                advance_cursor(workspace_name, seed);
            }
            Err(e) => {
                tracing::warn!(workspace = workspace_name, error = %e, "chronicle seed query failed");
                return String::new();
            }
        }
    }
    let rows = match conn
        .query(
            "SELECT id, ticket_id, source_phase, target_phase, at, actor \
             FROM ticket_chronicle \
             WHERE workspace_name = ?1 AND id > ?2 ORDER BY id",
            params![workspace_name, cursor],
        )
        .await
    {
        Ok(rows) => rows,
        Err(e) => {
            tracing::warn!(workspace = workspace_name, error = %e, "chronicle drain failed");
            return String::new();
        }
    };
    if rows.is_empty() {
        return String::new();
    }
    let hops = hops_from_rows(&rows);
    let last_id = rows
        .iter()
        .filter_map(|row| row.get_value(0).ok())
        .filter_map(|v| v.as_integer().copied())
        .max()
        .unwrap_or(cursor);
    advance_cursor(workspace_name, last_id);
    drop(cursor_guard);
    if let Err(e) = prune_acked(conn).await {
        tracing::warn!(error = %e, "chronicle prune after drain failed");
    }
    format_chronicle(&hops)
}

#[derive(Debug, Clone)]
struct Hop {
    ticket_id: String,
    source: String,
    target: String,
    at: String,
    actor: String,
}

fn hops_from_rows(rows: &[Row]) -> Vec<Hop> {
    rows.iter()
        .map(|row| {
            let actor = text_cell(row, 5);
            Hop {
                ticket_id: text_cell(row, 1),
                source: text_cell(row, 2),
                target: text_cell(row, 3),
                at: text_cell(row, 4),
                actor: attributed_actor(Some(&actor)).to_string(),
            }
        })
        .collect()
}

/// Render hops grouped by ticket run, each keeping its full timestamp and actor.
fn format_chronicle(hops: &[Hop]) -> String {
    if hops.is_empty() {
        return String::new();
    }
    let mut out = String::from("<ticket-updates>\n");
    let mut current: Option<&str> = None;
    for hop in hops {
        if current != Some(hop.ticket_id.as_str()) {
            let _ = writeln!(out, "• {}:", hop.ticket_id);
            current = Some(&hop.ticket_id);
        }
        let _ = writeln!(
            out,
            "    {} → {} ({}) [{}]",
            hop.source, hop.target, hop.at, hop.actor
        );
    }
    let _ = writeln!(out, "</ticket-updates>");
    out
}

#[cfg(test)]
pub fn reset() {
    init_global();
    with_cursors(HashMap::clear);
    if let Some(hops) = SYNCHRONOUS_HOPS.get() {
        hops.lock().unwrap_poison().clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Scoped to the ticket: the store is shared, so an unfiltered count races other tests' writes.
    async fn chronicle_rows_for(board: &crate::pipeline::BoardStore, ticket_id: &str) -> i64 {
        board
            .conn
            .query(
                "SELECT COUNT(*) FROM ticket_chronicle WHERE ticket_id = ?1",
                crate::db::params![ticket_id],
            )
            .await
            .unwrap()[0]
            .get_value(0)
            .unwrap()
            .as_integer()
            .copied()
            .unwrap_or(0)
    }

    /// A hop a notifying transition recorded inside its transaction is delivered once: the CDC
    /// replay after commit must not insert it again even though the delivered row was pruned.
    #[tokio::test]
    async fn a_synchronously_recorded_hop_is_not_materialized_again_by_cdc() {
        crate::util::test::init_test_stores().await;
        let tmp = tempfile::tempdir().unwrap();
        let ws =
            crate::util::test::create_test_workspace(tmp.path().to_str().unwrap(), "sync-hop-ws")
                .await;
        let board = crate::pipeline::board::store();
        let ticket_id =
            crate::util::test::make_ticket(board, &ws, "Sync hop", TicketPhase::InDevelopment)
                .await;
        let ws_name = ws.name.clone();
        let ticket_id_owned = ticket_id.clone();
        let now = crate::db::now();
        let _lock = drain_lock().await;
        let (block, last_id) = crate::db::write_tx(&board.conn, move |tx| {
            let ticket_id = ticket_id_owned.clone();
            let ws_name = ws_name.clone();
            let now = now.clone();
            Box::pin(async move {
                crate::pipeline::board::BoardStore::transition_to_tx_at(
                    tx,
                    &ticket_id,
                    Some(TicketPhase::InDevelopment),
                    TicketPhase::Verification,
                    "engineer",
                    &now,
                )
                .await?;
                record_transition_tx(
                    tx,
                    &ticket_id,
                    &ws_name,
                    TicketPhase::InDevelopment,
                    TicketPhase::Verification,
                    &now,
                    "engineer",
                )
                .await?;
                pending_tx(tx, &ws_name).await
            })
        })
        .await
        .unwrap();
        assert!(block.contains("in_development → verification"), "{block}");
        finish_drain(&ws.name, last_id).await;
        drop(_lock);

        crate::db::cdc::drain_once(&board.conn).await.unwrap();
        assert_eq!(
            chronicle_rows_for(board, &ticket_id).await,
            0,
            "the CDC replay must not re-insert the delivered hop"
        );
        assert!(
            drain(&ws.name).await.is_empty(),
            "the hop is not delivered twice"
        );
    }

    /// End-to-end: a phase change is captured, the drainer materializes it via the synchronous
    /// subscriber, and `drain` delivers the grouped block.
    #[tokio::test]
    async fn cdc_materializes_chronicle_and_drain_delivers_grouped_block() {
        crate::util::test::init_test_stores().await;
        let tmp = tempfile::tempdir().unwrap();
        let ws =
            crate::util::test::create_test_workspace(tmp.path().to_str().unwrap(), "cdc-ws").await;
        let board = crate::pipeline::board::store();
        let ticket_id =
            crate::util::test::make_ticket(board, &ws, "CDC ticket", TicketPhase::Backlog).await;
        board
            .transition_to(&ticket_id, TicketPhase::Analysis, "pipeline")
            .await
            .unwrap();

        let mut count = 0;
        for _ in 0..20 {
            crate::db::cdc::drain_once(&board.conn).await.unwrap();
            count = chronicle_rows_for(board, &ticket_id).await;
            if count > 0 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert_eq!(
            count, 1,
            "a phase change materializes exactly one chronicle row"
        );

        // Clear the actor (no phase change, so no row), then move phase in a raw UPDATE that never
        // touches the column: the row falls back to `[system]`.
        board
            .conn
            .execute(
                "UPDATE tickets SET last_transition_actor = '' WHERE id = ?1",
                crate::db::params![ticket_id.as_str()],
            )
            .await
            .unwrap();
        board
            .conn
            .execute(
                "UPDATE tickets SET phase = ?1 WHERE id = ?2",
                crate::db::params![TicketPhase::Planning.as_ref(), ticket_id.as_str()],
            )
            .await
            .unwrap();
        for _ in 0..20 {
            crate::db::cdc::drain_once(&board.conn).await.unwrap();
            count = chronicle_rows_for(board, &ticket_id).await;
            if count >= 2 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert_eq!(
            count, 2,
            "both transitions materialize one chronicle row each"
        );

        let block = drain(ws.name.as_str()).await;
        assert!(block.contains("<ticket-updates>"));
        assert!(block.contains(&format!("• {ticket_id}:")));
        assert!(block.contains("backlog → analysis"));
        assert!(block.contains("[pipeline]"));
        assert!(block.contains("analysis → planning"));
        assert!(block.contains("[system]"));
    }
}
