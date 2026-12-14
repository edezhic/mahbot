//! Persistent per-ticket phase history (`ticket_chronicle`), the Manager's source for grouped
//! `<ticket-updates>` notifications.
//!
//! [`start_subscriber`] is the ONLY write path: a synchronous callback the drainer runs before
//! broadcasting, not a lossy channel, so a transition is materialized by the time a [`drain`]
//! returns.
//!
//! Delivery is at-least-once + idempotent: the cursor is the monotonic AUTOINCREMENT `id`, seeded
//! at service start, and `INSERT OR IGNORE` absorbs a re-drain. Pruning is per-workspace and only
//! for a seeded cursor, so one lagging workspace cannot drop another's history. Consecutive hops of
//! one ticket share a `• {id}:` header.

use std::collections::HashMap;
use std::fmt::Write;
use std::sync::{Mutex, OnceLock};

use crate::agent::role::SYSTEM_ROLE;
use crate::db::{Connection, Row, params};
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

/// Idempotent; must run during startup before any [`drain`].
pub fn init_global() {
    let _ = SERVICE_START.get_or_init(crate::db::now);
    CURSORS.get_or_init(|| Mutex::new(HashMap::new()));
}

fn cursor_for(workspace_name: &str) -> Cursor {
    let mut map = CURSORS
        .get()
        .expect("chronicle not initialized — call init_global() first")
        .lock()
        .unwrap_poison();
    *map.entry(workspace_name.to_string()).or_insert(-1)
}

fn advance_cursor(workspace_name: &str, last_id: i64) {
    let mut map = CURSORS
        .get()
        .expect("chronicle not initialized — call init_global() first")
        .lock()
        .unwrap_poison();
    if let Some(cursor) = map.get_mut(workspace_name) {
        *cursor = last_id;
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

/// Materialize one phase change into a `ticket_chronicle` row — the only write path. Returns
/// whether a row was actually inserted.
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
    let after_phase = event
        .after
        .as_ref()
        .and_then(|r| r.get("phase"))
        .and_then(crate::db::cdc::CdcValue::as_text);
    let (Some(before), Some(after)) = (before_phase, after_phase) else {
        return Ok(false);
    };
    if before == after {
        return Ok(false);
    }
    let ticket_id = event.ticket_id().unwrap_or_default();
    // A retired stage name left in a pending CDC image by an older build: drop the row rather than
    // retry forever — the parse never succeeds and the drainer leaves a failed row un-pruned,
    // stalling the whole ticket transport.
    let (Ok(source), Ok(target)) = (before.parse::<TicketPhase>(), after.parse::<TicketPhase>())
    else {
        tracing::warn!(
            ticket = %ticket_id,
            before = %before,
            after = %after,
            "ticket chronicle: unreadable phase pair — skipping the hop",
        );
        return Ok(false);
    };
    let workspace = event
        .after
        .as_ref()
        .and_then(|r| r.get("workspace_name"))
        .and_then(crate::db::cdc::CdcValue::as_text)
        .unwrap_or_default();
    // The transition's own RFC 3339 `updated_at` (microsecond precision, stable across a re-drain)
    // keeps two same-second hops apart; falls back to the CDC commit time.
    let at = event
        .after
        .as_ref()
        .and_then(|r| r.get("updated_at"))
        .and_then(crate::db::cdc::CdcValue::as_text)
        .map_or_else(
            || {
                chrono::DateTime::<chrono::Utc>::from_timestamp(event.change_time, 0)
                    .map_or_else(crate::db::now, |dt| dt.to_rfc3339())
            },
            str::to_string,
        );
    let actor = attributed_actor(
        event
            .after
            .as_ref()
            .and_then(|r| r.get("last_transition_actor"))
            .and_then(crate::db::cdc::CdcValue::as_text),
    );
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
    let pairs: Vec<(String, i64)> = {
        let map = CURSORS
            .get()
            .expect("chronicle not initialized — call init_global() first")
            .lock()
            .unwrap_poison();
        map.iter()
            .filter(|(_, c)| **c >= 0)
            .map(|(ws, c)| (ws.clone(), *c))
            .collect()
    };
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
        let seed: i64 = conn
            .query_row(
                "SELECT COALESCE(MAX(id), 0) FROM ticket_chronicle \
                 WHERE workspace_name = ?1 AND at <= ?2",
                params![workspace_name, service_start],
                |row| row.get(0),
            )
            .await
            .unwrap_or(0);
        cursor = seed;
        advance_cursor(workspace_name, seed);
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
    let hops: Vec<Hop> = rows
        .iter()
        .map(|row| {
            let actor = text_cell(row, 5);
            Hop {
                id: text_cell(row, 1),
                source: text_cell(row, 2),
                target: text_cell(row, 3),
                at: text_cell(row, 4),
                actor: attributed_actor(Some(&actor)).to_string(),
            }
        })
        .collect();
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
    id: String,
    source: String,
    target: String,
    at: String,
    actor: String,
}

/// Render hops grouped by ticket run, each keeping its full timestamp and actor.
fn format_chronicle(hops: &[Hop]) -> String {
    if hops.is_empty() {
        return String::new();
    }
    let mut out = String::from("<ticket-updates>\n");
    let mut current: Option<&str> = None;
    for hop in hops {
        if current != Some(hop.id.as_str()) {
            let _ = writeln!(out, "• {}:", hop.id);
            current = Some(&hop.id);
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
    CURSORS.get().unwrap().lock().unwrap_poison().clear();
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
            .transition_to(
                &ticket_id,
                Some(TicketPhase::Backlog),
                TicketPhase::Analysis,
                "pipeline",
            )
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

        // An unreadable phase string must neither materialize a hop nor wedge the drainer: skipped
        // AND pruned, so the next readable hop still lands.
        for phase in ["in_review", TicketPhase::Cancelled.as_ref()] {
            board
                .conn
                .execute(
                    "UPDATE tickets SET phase = ?1 WHERE id = ?2",
                    crate::db::params![phase, ticket_id.as_str()],
                )
                .await
                .unwrap();
        }
        board
            .conn
            .execute(
                "UPDATE tickets SET phase = ?1 WHERE id = ?2",
                crate::db::params![TicketPhase::Done.as_ref(), ticket_id.as_str()],
            )
            .await
            .unwrap();
        for _ in 0..20 {
            crate::db::cdc::drain_once(&board.conn).await.unwrap();
            count = chronicle_rows_for(board, &ticket_id).await;
            if count >= 3 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert_eq!(
            count, 3,
            "unreadable phase pairs are skipped and pruned without wedging the drainer"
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
