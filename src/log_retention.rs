//! Retention for the log store: the by-product record classes, and the paced sweep that removes the
//! expired ones.
//!
//! The engine rejects `DELETE … LIMIT`, so each statement bounds itself with a `LIMIT`ed id
//! subquery and the sweep pauses after each round of every rule: the log store serves the log
//! writer, the telemetry drain, the GUI and the debug IPC from ONE connection, which a backlog
//! must not hold. Expiry is a predicate over the data, not a cursor, so a shutdown between batches
//! loses nothing. This bounds live data, not the file: the engine cannot compact in place.

use crate::db::params;
use crate::logs::LogStore;
use anyhow::Context;
use chrono::{Duration as ChronoDuration, Utc};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tracing::{debug, warn};

const TELEMETRY_HOURS: i64 = 8;

/// Failed tool calls are what `mahbot debug` reads back, so they are kept far longer.
const FAILED_TOOL_CALL_HOURS: i64 = 24 * 7;

const BATCH_ROWS: u64 = 1_000;

const BATCH_PAUSE: Duration = Duration::from_millis(50);

/// How long one sweep may delete before yielding to the next.
const SWEEP_BUDGET: Duration = Duration::from_secs(30);

const SWEEP_INTERVAL: Duration = Duration::from_mins(10);

struct RetentionRule {
    table: &'static str,
    /// The `WHERE` body selecting this class's expired records, `?1` the cutoff.
    expired: &'static str,
    window_hours: i64,
}

/// The whole policy, one entry per accumulating class.
///
/// Deliberately absent: `llm_failures`, `usage_daily` and the DEBUG/TRACE/WARN/ERROR rows of
/// `logs` — small, permanent accounting or diagnostic classes that must not be pruned.
const RETENTION_RULES: &[RetentionRule] = &[
    // Successful tool calls — a fact of a run that is over.
    RetentionRule {
        table: "tool_calls",
        expired: "success = 1 AND error_message IS NULL AND recorded_at < ?1",
        window_hours: TELEMETRY_HOURS,
    },
    // Failed tool calls — the two rules on this table must partition it.
    RetentionRule {
        table: "tool_calls",
        expired: "(success = 0 OR error_message IS NOT NULL) AND recorded_at < ?1",
        window_hours: FAILED_TOOL_CALL_HOURS,
    },
    RetentionRule {
        table: "llm_requests",
        expired: "recorded_at < ?1",
        window_hours: TELEMETRY_HOURS,
    },
    // Nothing in the product reads grep telemetry; it is by-product.
    RetentionRule {
        table: "grep_telemetry",
        expired: "recorded_at < ?1",
        window_hours: TELEMETRY_HOURS,
    },
    // INFO rows only: WARN/ERROR are the Issues history and DEBUG/TRACE need a `RUST_LOG`
    // override, so no other level is ever pruned.
    RetentionRule {
        table: "logs",
        expired: "level = 'INFO' AND timestamp < ?1",
        window_hours: TELEMETRY_HOURS,
    },
];

impl RetentionRule {
    async fn delete_batch(&self, store: &LogStore) -> anyhow::Result<u64> {
        let cutoff = (Utc::now() - ChronoDuration::hours(self.window_hours)).to_rfc3339();
        let sql = format!(
            "DELETE FROM {table} WHERE id IN (SELECT id FROM {table} WHERE {expired} LIMIT ?2)",
            table = self.table,
            expired = self.expired,
        );
        store
            .conn
            .execute(&sql, params![cutoff, BATCH_ROWS])
            .await
            .with_context(|| format!("Failed to delete expired rows from {}", self.table))
    }
}

/// One sweep, until every rule is satisfied, [`SWEEP_BUDGET`] is spent or the drain begins.
async fn sweep_expired(store: &LogStore) -> u64 {
    let deadline = Instant::now() + SWEEP_BUDGET;
    let mut removed = 0;
    let mut failed = vec![false; RETENTION_RULES.len()];
    loop {
        // A round takes a batch from every rule, so a large backlog cannot starve the others; the
        // sweep ends when no rule returned a full batch.
        let mut saturated = false;
        for (index, rule) in RETENTION_RULES.iter().enumerate() {
            if failed[index] {
                continue;
            }
            match rule.delete_batch(store).await {
                Ok(n) => {
                    removed += n;
                    saturated |= n == BATCH_ROWS;
                }
                // Logged and dropped for the rest of this sweep: a rule that cannot delete must not
                // stop the rules after it. The next sweep tries it again.
                Err(e) => {
                    warn!("Log retention: could not remove expired records: {e:#}");
                    failed[index] = true;
                }
            }
        }
        if !saturated || Instant::now() >= deadline {
            return removed;
        }
        if !crate::shutdown::sleep_or_shutdown_or_drain(BATCH_PAUSE).await {
            return removed;
        }
    }
}

/// One paced sweep every [`SWEEP_INTERVAL`], the first a whole interval after start.
pub async fn run_retention_loop(store: Arc<LogStore>) {
    loop {
        if !crate::shutdown::sleep_or_shutdown_or_drain(SWEEP_INTERVAL).await {
            break;
        }
        match sweep_expired(&store).await {
            0 => debug!("Log retention: nothing to remove"),
            removed => debug!(removed, "Log retention: removed expired records"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn seed(store: &LogStore, sql: &str, age_hours: i64) {
        let at = (Utc::now() - ChronoDuration::hours(age_hours)).to_rfc3339();
        store.conn.execute(sql, params![at]).await.unwrap();
    }

    async fn count(store: &LogStore, table: &str, predicate: &str) -> i64 {
        store
            .conn
            .query_row(
                &format!("SELECT COUNT(*) FROM {table} WHERE {predicate}"),
                params![],
                |row| row.get::<i64>(0),
            )
            .await
            .unwrap()
    }

    /// Every rule cuts at its own window and nothing else; the classes kept on purpose are
    /// untouched at any age.
    #[tokio::test]
    #[expect(clippy::too_many_lines)]
    async fn only_records_past_their_window_are_removed() {
        let (store, _dir) = crate::open_test_store!(LogStore, "log");
        for age in [1, 9] {
            seed(
                &store,
                "INSERT INTO tool_calls (agent_id, role, tool_name, recorded_at) \
                 VALUES ('a', 'Worker', 'read', ?1)",
                age,
            )
            .await;
            seed(
                &store,
                "INSERT INTO tool_calls (agent_id, role, tool_name, error_message, recorded_at) \
                 VALUES ('a', 'Worker', 'read', 'boom', ?1)",
                age,
            )
            .await;
            seed(
                &store,
                "INSERT INTO tool_calls (agent_id, role, tool_name, success, recorded_at) \
                 VALUES ('a', 'Worker', 'read', 0, ?1)",
                age,
            )
            .await;
            seed(
                &store,
                "INSERT INTO llm_requests (recorded_at, purpose, model, duration_ms, retry_attempts) \
                 VALUES (?1, 'p', 'm', 1, 0)",
                age,
            )
            .await;
            seed(
                &store,
                "INSERT INTO grep_telemetry (recorded_at, command) VALUES (?1, 'grep x')",
                age,
            )
            .await;
            for level in ["INFO", "DEBUG"] {
                seed(
                    &store,
                    &format!(
                        "INSERT INTO logs (timestamp, level, target, message) VALUES (?1, '{level}', 't', 'm')"
                    ),
                    age,
                )
                .await;
            }
        }

        // Both shapes of failed call past their 7 days, plus the classes kept on purpose.
        seed(
            &store,
            "INSERT INTO tool_calls (agent_id, role, tool_name, error_message, recorded_at) \
             VALUES ('a', 'Worker', 'read', 'boom', ?1)",
            24 * 8,
        )
        .await;
        seed(
            &store,
            "INSERT INTO tool_calls (agent_id, role, tool_name, success, recorded_at) \
             VALUES ('a', 'Worker', 'read', 0, ?1)",
            24 * 8,
        )
        .await;
        seed(
            &store,
            "INSERT INTO logs (timestamp, level, target, message) VALUES (?1, 'WARN', 't', 'm')",
            24 * 30,
        )
        .await;
        seed(
            &store,
            "INSERT INTO llm_failures (operation_id, recorded_at, purpose, model, attempt, failure_class) \
             VALUES ('op', ?1, 'p', 'm', 1, 'c')",
            24 * 30,
        )
        .await;
        seed(
            &store,
            "INSERT INTO usage_daily (day, model, role, user_name, input_tokens) \
             VALUES (?1, 'm', 'assistant', 'owner', 5)",
            24 * 30,
        )
        .await;

        sweep_expired(&store).await;

        assert_eq!(
            count(
                &store,
                "tool_calls",
                "success = 1 AND error_message IS NULL"
            )
            .await,
            1
        );
        assert_eq!(
            count(
                &store,
                "tool_calls",
                "success = 0 OR error_message IS NOT NULL"
            )
            .await,
            4
        );
        assert_eq!(count(&store, "llm_requests", "1 = 1").await, 1);
        assert_eq!(count(&store, "grep_telemetry", "1 = 1").await, 1);
        assert_eq!(count(&store, "logs", "level = 'INFO'").await, 1);
        assert_eq!(count(&store, "logs", "level = 'DEBUG'").await, 2);
        assert_eq!(count(&store, "logs", "level = 'WARN'").await, 1);
        assert_eq!(count(&store, "llm_failures", "1 = 1").await, 1);
        assert_eq!(count(&store, "usage_daily", "1 = 1").await, 1);
    }
}
