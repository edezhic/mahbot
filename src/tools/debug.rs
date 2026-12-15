//! Read-only SQL tool for the admin's Assistant over the daemon's own live stores (`core.db`,
//! `logs.db`), with no subprocess.

use crate::db::debug;
use crate::db::ipc;
use crate::util::TOOL_OUTPUT_BUDGET_BYTES;
use crate::{Tool, Workspace};
use anyhow::anyhow;

pub(crate) struct DebugTool;

#[async_trait::async_trait]
impl Tool for DebugTool {
    fn name(&self) -> &'static str {
        "debug"
    }

    fn parameters_schema(&self) -> serde_json::Value {
        super::tool_params_schema(
            &serde_json::json!({
                "query": {
                    "type": "string",
                    "description": "A single read-only SQL statement."
                },
                "db": {
                    "type": "string",
                    "description": format!(
                        "One of: {}. Defaults to core.",
                        crate::db::debug_db_names().join(", ")
                    )
                }
            }),
            &["query"],
        )
    }

    fn side_effects(&self, _args: &serde_json::Value) -> bool {
        false // read-only
    }

    async fn execute(&self, _ws: &Workspace, args: serde_json::Value) -> anyhow::Result<String> {
        let db = super::get_opt_str(&args, "db").unwrap_or("core");
        let query = super::get_str(&args, "query")?;

        debug::validate_store_name(db, false)?;
        let conn = if db == crate::db::LOG_DB_NAME {
            crate::logs::LOG_STORE.get().map(|s| &s.conn)
        } else {
            crate::db::DOMAIN_CONN.get()
        }
        .ok_or_else(|| anyhow!("the requested store '{db}' is not initialized"))?;

        let output = run_read_only_query(conn, query).await?;
        // Spilled past the budget so the agent reads the full output on demand.
        Ok(crate::tools::shell::try_spill_to_file(
            output,
            TOOL_OUTPUT_BUDGET_BYTES,
        ))
    }
}

/// Rejects a mutating statement first; pipe-delimited text, as `mahbot debug` prints.
async fn run_read_only_query(conn: &crate::db::Connection, sql: &str) -> anyhow::Result<String> {
    debug::validate_read_only(sql)?;
    let rows = conn
        .query_readonly(sql, (), ipc::IPC_ROW_LIMIT)
        .await
        .map_err(|e| anyhow!("query failed: {e}"))?;
    Ok(format_readonly_rows(&rows))
}

/// Header line, one row per line, and a sentinel when the limit was hit.
fn format_readonly_rows(rows: &crate::db::ReadonlyRows) -> String {
    debug::render_pipe_table(
        &rows.columns,
        rows.rows
            .iter()
            .map(|row| row.iter().map(crate::db::format_cell).collect::<Vec<_>>())
            .collect(),
        rows.truncated,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn runs_a_read_only_query_on_a_real_store() {
        let (store, _dir) = crate::open_test_store!(crate::logs::LogStore, "log");
        let out = run_read_only_query(&store.conn, "SELECT 1 AS n, 'x' AS s")
            .await
            .expect("read-only query must succeed");
        assert_eq!(out, "n|s\n1|x\n");

        let rejected = run_read_only_query(&store.conn, "DROP TABLE logs").await;
        assert!(rejected.is_err(), "mutating query must be rejected");
    }
}
