//! Turso-backed log storage.
//!
//! Entries are inserted asynchronously by a background channel task; a broadcast channel feeds live
//! entries to the Iced dashboard.
//!
//! # Row scope
//!
//! A row's *scope* — the agent, its role, the workspace and the ticket — is a column, never a field
//! of the record: [`parse_tracing_json`] promotes those values out of the record and its span chain
//! and drops the record's own copy. `workspace` is the workspace's own name — `personal:<user>` for
//! an account's folder — never a path; warnings are never pruned.

use crate::db;
use crate::util::UnwrapPoison;
use crate::util::json;
use anyhow::Context;
use db::{Row, Value, params};
use futures_util::FutureExt;
use serde::{Deserialize, Serialize};
use std::io;
use std::panic::AssertUnwindSafe;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use tokio::sync::OnceCell;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};
use tracing::level_filters::LevelFilter;
use tracing_subscriber::fmt::MakeWriter;
use tracing_subscriber::{EnvFilter, Layer, fmt, layer::SubscriberExt};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LogEntry {
    pub timestamp: String,
    pub level: String,
    pub target: String,
    pub message: String,
    #[serde(default)]
    pub fields: serde_json::Value,
    #[serde(default)]
    pub agent_id: String,
    #[serde(default)]
    pub agent_role: String,
    #[serde(default)]
    pub workspace: String,
    #[serde(default)]
    pub ticket: String,
}

crate::columns! {
    LOGS_COLUMNS [LOGS] {
        TIMESTAMP   => "timestamp",
        LEVEL       => "level",
        TARGET      => "target",
        MESSAGE     => "message",
        FIELDS      => "fields",
        AGENT_ID    => "agent_id",
        AGENT_ROLE  => "agent_role",
        WORKSPACE   => "workspace",
        TICKET      => "ticket",
    }
}

/// The level filter behind the Logs page's "Only Issues" view and the `/errors` command.
pub const ISSUES_LEVEL_FILTER: &str = "ERROR,WARN";

/// Strings verbatim, everything else via serde_json's Display. The row renderer truncates; the
/// full-entry format must not.
#[must_use]
pub(crate) fn field_value_str(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

impl LogEntry {
    /// Whether this row matches the Logs page's search text.
    ///
    /// Case-insensitive **ASCII only**, on purpose: it mirrors the stored query's `LIKE`
    /// (`build_where_clause`), which Turso folds ASCII-case only. A non-ASCII case pair such as
    /// `É`/`é` therefore does not match, live or stored.
    #[must_use]
    pub fn matches_search(&self, query: &str) -> bool {
        let query = query.to_ascii_lowercase();
        query.is_empty()
            || SEARCH_PARTS
                .iter()
                .any(|(_, value)| value(self).to_ascii_lowercase().contains(&query))
    }

    /// Format the entry in full: the raw RFC 3339 timestamp and level, a header line with the
    /// available role/agent/target/ticket/workspace parts (omitted when none is present), the
    /// complete untruncated message, then each remaining field as a `key: value`.
    ///
    /// Field lines iterate in **sorted key order** (explicitly, whatever serde_json's
    /// `preserve_order` state is) and skip only `message`; the row's scope is promoted out of the
    /// record at write time. Shared by the GUI clipboard and the `/errors` reply.
    #[must_use]
    pub fn format_full(&self) -> String {
        let mut out = String::new();
        out.push_str(&self.timestamp);
        out.push_str("  ");
        out.push_str(&self.level);

        let mut header: Vec<String> = Vec::new();
        if !self.agent_role.is_empty() {
            header.push(format!("role: {}", self.agent_role));
        }
        if !self.agent_id.is_empty() {
            header.push(format!("agent: {}", self.agent_id));
        }
        if !self.target.is_empty() {
            header.push(format!("target: {}", self.target));
        }
        if !self.ticket.is_empty() {
            header.push(format!("ticket: {}", self.ticket));
        }
        if !self.workspace.is_empty() {
            header.push(format!("workspace: {}", self.workspace));
        }
        if !header.is_empty() {
            out.push('\n');
            out.push_str(&header.join("  "));
        }

        out.push_str("\n\n");
        out.push_str(&self.message);

        if let Some(obj) = self.fields.as_object() {
            // Sorted explicitly: `preserve_order` is unified in by `document-engine`, so keys
            // arrive in insertion order.
            let mut keys: Vec<&String> = obj.keys().collect();
            keys.sort();
            for key in keys {
                if key == "message" {
                    continue;
                }
                out.push('\n');
                out.push_str(key);
                out.push_str(": ");
                out.push_str(&field_value_str(&obj[key]));
            }
        }
        out
    }
}

/// Turso-backed log store, opened manually in [`init_tracing()`] because boot needs logs first.
#[derive(Clone, Debug)]
pub struct LogStore {
    pub(crate) conn: crate::db::Connection,
}

/// Global log store, set during [`init_tracing()`]. It has no `init_global()` and must not get one:
/// a store file is opened once per process, since closing ANY descriptor drops its record locks.
pub static LOG_STORE: OnceCell<LogStore> = OnceCell::const_new();

/// One greppable shell call's grep-engine decision, in the self-contained `grep_telemetry` table.
#[derive(Debug)]
pub(crate) struct GrepTelemetryRow {
    pub command: String,
    pub served: bool,
    pub reason: String,
    pub recursive: bool,
    pub piped: bool,
    pub operand_count: usize,
    pub flags: String,
    pub mode: String,
    pub workspace: String,
    pub grep_count: usize,
    pub served_count: usize,
    pub skipped_count: usize,
    pub duration_ms: Option<i64>,
    pub exit_code: Option<i32>,
    /// The instant the search ran — stamped where it ran, not where the row is written.
    pub recorded_at: String,
}

/// One event that outlived its call — a process a command or chrome-use call left running — as one
/// row.
pub(crate) struct StrayEvent<'a> {
    /// The surface that reported it ([`STRAY_SOURCE_SHELL`], [`STRAY_SOURCE_CHROME_TOOL`]).
    pub source: &'a str,
    /// What outlived the call, as the row's `message`: metadata only, no command lines.
    pub message: &'a str,
    /// The stop recipe, carried verbatim into `fields` as `detail`.
    pub recipe: &'a str,
    /// What must be addressed to stop it (a process group root, or the session); empty if unknown.
    pub scope: &'a str,
    /// The physical chrome-use session driven; empty for the shell.
    pub session: &'a str,
    /// The workspace the call ran in; a path is normalised to the workspace's name.
    pub workspace: &'a str,
    /// How long the recorded call took, when the surface measured it.
    pub duration_ms: Option<i64>,
}

/// The durable record's `target` — the surface that reported the event.
pub(crate) const STRAY_SOURCE_SHELL: &str = "shell";
pub(crate) const STRAY_SOURCE_CHROME_TOOL: &str = "chrome-tool";

impl LogStore {
    /// Open (or create) the log database at `root/db/logs.db`; `pub(crate)` for tests. An existing
    /// store must be usable ([`crate::db::open_store`] refuses otherwise); a missing file is a
    /// first launch.
    pub(crate) async fn open(root: &Path) -> anyhow::Result<Self> {
        let conn = crate::db::open_store(root, "logs").await?;
        // The catalog owns the logs schema; a catalog failure is a hard boot failure.
        crate::db::migrations::run_migrations(&conn, crate::db::migrations::TargetDb::Logs).await?;
        Ok(Self { conn })
    }

    /// Insert a batch in one transaction: a per-entry commit would fsync the WAL once each. A
    /// failed batch is dropped — log entries are diagnostics.
    pub(crate) async fn insert_batch(&self, entries: &[LogEntry]) -> anyhow::Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        let tx = self
            .conn
            .begin_tx()
            .await
            .context("Failed to begin log insert transaction")?;
        Self::insert_batch_in(&tx, entries).await?;
        tx.commit()
            .await
            .context("Failed to commit log insert transaction")?;
        Ok(())
    }

    /// [`insert_batch`]'s statements in a transaction the caller already holds.
    pub(crate) async fn insert_batch_in(
        tx: &crate::db::TxGuard<'_>,
        entries: &[LogEntry],
    ) -> anyhow::Result<()> {
        for entry in entries {
            tx.execute(
                "INSERT INTO logs (timestamp, level, target, message, fields, agent_id, agent_role, workspace, ticket) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                params![
                    entry.timestamp.clone(),
                    entry.level.clone(),
                    entry.target.clone(),
                    entry.message.clone(),
                    serde_json::to_string(&entry.fields)
                        .expect("log entry fields serialization failed; this should not happen"),
                    entry.agent_id.clone(),
                    entry.agent_role.clone(),
                    entry.workspace.clone(),
                    entry.ticket.clone(),
                ],
            )
            .await
            .context("Failed to insert log entry in batch")?;
        }
        Ok(())
    }

    /// Delete stored records in one Logs view's scope, returning the number of rows deleted.
    /// `level_filter` uses [`LogQuery::level`] syntax, `None` meaning every level. The predicate
    /// holds the level filter alone — the search text is never part of it, since the button empties
    /// the whole view rather than the searched subset. A line the tracing writer produced around
    /// the wipe can still land after it.
    pub(crate) async fn clear_logs(&self, level_filter: Option<&str>) -> anyhow::Result<u64> {
        let filters = LogQuery {
            level: level_filter.map(str::to_owned),
            ..LogQuery::default()
        };
        let (where_sql, values) = build_where_clause(&filters);
        let levels = level_filter.map_or_else(Vec::new, level_names);
        crate::telemetry::wipe(
            |record| match record {
                crate::telemetry::TelemetryRecord::WarningRow(entry) => {
                    // Keep only a row this scope leaves in the store.
                    !level_in_scope(&levels, &entry.level)
                }
                _ => true,
            },
            async {
                self.conn
                    .execute(&format!("DELETE FROM logs {where_sql}"), values)
                    .await
                    .context("Failed to clear log entries")
            },
        )
        .await
    }

    /// Whether any row carrying `message` holds `reason`; the rows are parsed here, not in SQL.
    pub(crate) async fn has_reason(&self, message: &str, reason: &str) -> anyhow::Result<bool> {
        fn reason_of(fields: &str) -> Option<String> {
            serde_json::from_str::<serde_json::Value>(fields)
                .ok()?
                .get("reason")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
        }
        let rows = self
            .conn
            .query(
                "SELECT fields FROM logs WHERE message = ?1",
                params![message],
            )
            .await
            .context("Failed to read the log rows carrying a message")?;
        for row in &rows {
            // The one selected column, so its position is its own.
            if reason_of(&row.get::<String>(0)?).as_deref() == Some(reason) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Query entries with optional filters; search is a substring match over the readable parts.
    pub async fn query(&self, filters: &LogQuery) -> anyhow::Result<(Vec<LogEntry>, usize)> {
        let (where_sql, values) = build_where_clause(filters);

        let count_sql = format!("SELECT COUNT(*) FROM logs {where_sql}");
        let total = self
            .conn
            .query_row(&count_sql, values.clone(), |row| row.get::<i64>(0))
            .await
            .map(|n| usize::try_from(n).unwrap_or(0))?;
        if total == 0 {
            return Ok((vec![], 0));
        }

        let limit: i64 = i64::try_from(filters.limit.unwrap_or(100).min(1000))
            .expect("log query limit overflowed i64; limit must be <= i64::MAX");
        let offset: i64 = i64::try_from(filters.offset.unwrap_or(0))
            .expect("log query offset overflowed i64; offset must be <= i64::MAX");
        let mut data_values = values;
        data_values.push(Value::Integer(limit));
        data_values.push(Value::Integer(offset));

        let data_sql = format!(
            "SELECT {LOGS_COLUMNS} FROM logs {where_sql} ORDER BY id DESC LIMIT ? OFFSET ?",
        );
        let rows = self
            .conn
            .query(&data_sql, data_values)
            .await
            .context("Data query failed")?;

        let mut entries = Vec::new();
        for row in rows {
            entries.push(log_entry_from_row(&row)?);
        }

        Ok((entries, total))
    }

    /// Persist one grep-engine decision; the drain calls this and drops the row on failure.
    pub(crate) async fn record_grep_telemetry(&self, row: &GrepTelemetryRow) -> anyhow::Result<()> {
        self.conn
            .execute(
                "INSERT INTO grep_telemetry \
                 (recorded_at, command, served, reason, recursive, piped, operand_count, flags, \
                  mode, workspace, grep_count, served_count, skipped_count, duration_ms, exit_code) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)",
                params![
                    row.recorded_at.clone(),
                    row.command.clone(),
                    i64::from(row.served),
                    row.reason.clone(),
                    i64::from(row.recursive),
                    i64::from(row.piped),
                    i64::try_from(row.operand_count)?,
                    row.flags.clone(),
                    row.mode.clone(),
                    row.workspace.clone(),
                    i64::try_from(row.grep_count)?,
                    i64::try_from(row.served_count)?,
                    i64::try_from(row.skipped_count)?,
                    row.duration_ms,
                    row.exit_code.map(i64::from),
                ],
            )
            .await?;
        Ok(())
    }
}

/// Record one event that outlived its call as ONE `WARN` row, which the Issues view keeps and
/// retention never reaps. Filed through [`record_warn_row`], so a process with no logs store — the
/// `mahbot chrome` CLI dispatches before [`init_tracing`] runs — records nothing.
pub(crate) fn record_stray_event(event: &StrayEvent<'_>) {
    record_warn_row(
        event.source,
        event.message,
        serde_json::json!({
            "detail": event.recipe,
            "scope": event.scope,
            "session": event.session,
            "duration_ms": event.duration_ms,
        }),
        event.workspace,
    );
}

/// File ONE durable `WARN` row of its own in the Issues view, through the telemetry queue, never
/// the batching tracing writer. The row is attributed to the calling agent here
/// ([`crate::agent::tool_record_attribution`]), never by the caller. Never deduped, unlike
/// [`record_issue_once`]: each call is one occurrence. A process with no logs store files nothing.
pub(crate) fn record_warn_row(
    target: &str,
    message: &str,
    fields: serde_json::Value,
    workspace: &str,
) {
    if !crate::telemetry::recording() {
        return;
    }
    let attribution = crate::agent::tool_record_attribution();
    crate::telemetry::enqueue(crate::telemetry::TelemetryRecord::WarningRow(LogEntry {
        timestamp: crate::db::now(),
        level: "WARN".to_string(),
        target: target.to_string(),
        message: message.to_string(),
        fields,
        workspace: workspace_name(workspace),
        agent_id: attribution.agent_id,
        agent_role: attribution.agent_role,
        ticket: attribution.ticket,
    }));
}

/// What became of one fact the Issues view is owed ([`record_issue_once`]).
pub(crate) enum IssueWrite {
    /// This call is what put the row in the store.
    Written,
    /// The store already held the fact: nothing was written now.
    AlreadyRecorded,
    /// No row carries the fact: no logs store, or the write was attempted and failed.
    NotRecorded,
}

/// Write one durable `WARN` row straight to the logs store, never through the tracing writer.
/// `Ok(())` when this call put the row in the store, `Err` with the store's own error text when the
/// write was attempted and failed.
async fn write_warn_row(store: &LogStore, entry: LogEntry) -> Result<(), String> {
    let entry = LogEntry {
        timestamp: crate::db::now(),
        level: "WARN".to_string(),
        ..entry
    };
    store
        .insert_batch(&[entry])
        .await
        .map_err(|e| e.to_string())
}

/// Record one durable row for the product's own Issues view, at most once per `(message, reason)`
/// pair, at `WARN`: the Issues view shows it and retention never reaps it. `reason` is written into
/// `fields` here, so the dedupe key and the stored row cannot disagree; a process with no store
/// gets [`IssueWrite::NotRecorded`].
pub(crate) async fn record_issue_once(
    message: &str,
    reason: &str,
    target: &str,
    fields: serde_json::Value,
) -> IssueWrite {
    let Some(store) = LOG_STORE.get() else {
        return IssueWrite::NotRecorded;
    };
    match store.has_reason(message, reason).await {
        // This reason is already in the Issues view: one fact, told once.
        Ok(true) => return IssueWrite::AlreadyRecorded,
        Ok(false) => {}
        Err(e) => tracing::warn!(
            error = %e,
            "could not read whether this issue was already recorded — recording it again"
        ),
    }
    // `reason` goes into the row's `fields` here, so the dedupe key and the row cannot disagree.
    let mut fields = fields;
    if let Some(object) = fields.as_object_mut() {
        object.insert(
            "reason".to_string(),
            serde_json::Value::String(reason.to_string()),
        );
    }
    match write_warn_row(
        store,
        LogEntry {
            target: target.to_string(),
            message: message.to_string(),
            fields,
            ..LogEntry::default()
        },
    )
    .await
    {
        Ok(()) => IssueWrite::Written,
        Err(error) => {
            tracing::warn!(%error, "could not record an issue for the Issues view");
            IssueWrite::NotRecorded
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct LogQuery {
    pub level: Option<String>,
    pub target: Option<String>,
    pub search: Option<String>,
    pub since: Option<String>,
    pub limit: Option<usize>,
    pub offset: Option<usize>,
}

/// The level names a [`LogQuery::level`] filter holds.
fn level_names(level_filter: &str) -> Vec<String> {
    level_filter
        .split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
        .collect()
}

/// Whether a row at `level` is inside a clear scope.
fn level_in_scope(levels: &[String], level: &str) -> bool {
    levels.is_empty() || levels.iter().any(|covered| covered == level)
}

/// One part of the Logs page's search: its column, and where the entry holds it.
type SearchPart = (&'static str, fn(&LogEntry) -> &str);

/// The row's parts the search covers: module, message, workspace and ticket.
const SEARCH_PARTS: [SearchPart; 4] = [
    ("target", |entry| &entry.target),
    ("message", |entry| &entry.message),
    ("workspace", |entry| &entry.workspace),
    ("ticket", |entry| &entry.ticket),
];

/// A `LIKE` pattern matching `text` literally, wildcards escaped.
fn like_contains(text: &str) -> String {
    let mut pattern = String::with_capacity(text.len() + 2);
    pattern.push('%');
    for ch in text.chars() {
        if matches!(ch, '%' | '_' | '\\') {
            pattern.push('\\');
        }
        pattern.push(ch);
    }
    pattern.push('%');
    pattern
}

/// Build WHERE clause and bind values from `LogQuery`.
fn build_where_clause(filters: &LogQuery) -> (String, Vec<Value>) {
    let mut conditions: Vec<String> = Vec::new();
    let mut values: Vec<Value> = Vec::new();

    if let Some(ref levels_str) = filters.level
        && !levels_str.is_empty()
    {
        let levels: Vec<Value> = level_names(levels_str)
            .into_iter()
            .map(Value::Text)
            .collect();
        if !levels.is_empty() {
            conditions.push(format!(
                "level IN ({})",
                db::sql_in_placeholders(levels.len()),
            ));
            values.extend(levels);
        }
    }

    if let Some(ref target) = filters.target {
        conditions.push("target LIKE ?".into());
        values.push(Value::Text(format!("{target}%")));
    }

    if let Some(ref search) = filters.search
        && !search.is_empty()
    {
        let predicate = SEARCH_PARTS
            .iter()
            .map(|(column, _)| format!("{column} LIKE ? ESCAPE '\\'"))
            .collect::<Vec<_>>()
            .join(" OR ");
        conditions.push(format!("({predicate})"));
        values.extend(std::iter::repeat_n(
            Value::Text(like_contains(search)),
            SEARCH_PARTS.len(),
        ));
    }

    if let Some(ref since) = filters.since {
        conditions.push("timestamp >= ?".into());
        values.push(Value::Text(since.clone()));
    }

    if conditions.is_empty() {
        (String::new(), values)
    } else {
        (format!("WHERE {}", conditions.join(" AND ")), values)
    }
}

fn log_entry_from_row(row: &Row) -> anyhow::Result<LogEntry> {
    let timestamp = row.get::<String>(COL_LOGS_TIMESTAMP)?;
    let level = row.get::<String>(COL_LOGS_LEVEL)?;
    let target = row.get::<String>(COL_LOGS_TARGET)?;
    let message = row.get::<String>(COL_LOGS_MESSAGE)?;
    let fields_str = row.get::<String>(COL_LOGS_FIELDS)?;
    let fields: serde_json::Value =
        serde_json::from_str(&fields_str).unwrap_or(serde_json::Value::Null);

    let agent_id = row.get::<String>(COL_LOGS_AGENT_ID)?;
    let agent_role = row.get::<String>(COL_LOGS_AGENT_ROLE)?;
    let workspace = row.get::<String>(COL_LOGS_WORKSPACE)?;
    let ticket = row.get::<String>(COL_LOGS_TICKET)?;

    Ok(LogEntry {
        timestamp,
        level,
        target,
        message,
        fields,
        agent_id,
        agent_role,
        workspace,
        ticket,
    })
}

/// The default filter, applied as a LAYER filter on the JSON log layer — see [`log_layers`] for why
/// it must not be a global subscriber filter. `tantivy` reports through `log`, so its directive
/// only matches records over the bridge [`install_log_bridge`] installs.
///
/// `fff` mutes the file-search library, every module of the family: EnvFilter matches a target as a
/// raw prefix and the most specific directive wins, so it stays `off` with no narrower one — a
/// level cut is not enough, as `fff_search=error` once wrote 24 473 identical ERROR rows in two
/// seconds.
///
/// `pdf_extract`, `usvg`/`resvg` and `iced` are held to ERROR: each warns per input about a
/// caller's file or about progress the product never produces. `rmcp::service` is held to WARN:
/// its client lifecycle events (initialization, serve finished, task cancelled) are INFO noise on
/// every call, while its real warnings and errors stay visible.
pub(crate) const DEFAULT_LOG_FILTER: &str = "info,turso_core=warn,tantivy=warn,fff=off,pdf_extract=error,usvg=off,resvg=off,iced=error,\
     rmcp::service=warn";

/// The production layer stack: the JSON log layer, with the log filter applied PER LAYER, plus the
/// engine-cause capture layer ([`crate::db::checkpoint_cause`]), which a global filter would
/// starve.
pub(crate) fn log_layers<W>(
    writer: W,
    env_filter: EnvFilter,
) -> impl tracing::Subscriber + Send + Sync + 'static
where
    W: for<'a> fmt::MakeWriter<'a> + Send + Sync + 'static,
{
    tracing_subscriber::registry()
        .with(
            fmt::Layer::new()
                .json()
                .with_writer(writer)
                .with_ansi(false)
                .with_filter(env_filter),
        )
        .with(
            crate::db::checkpoint_cause::CauseCaptureLayer
                .with_filter(crate::db::checkpoint_cause::filter()),
        )
}

/// Install the `log` → `tracing` bridge: the dependencies report through `log`, and without it
/// their records never reach the store. A failed install is a boot failure: silently losing every
/// dependency's records is the regression the bridge exists to prevent. `level` must be the log
/// layer's own filter level, never [`LevelFilter::current`].
fn install_log_bridge(level: LevelFilter) -> anyhow::Result<()> {
    use tracing_log::AsLog;

    tracing_log::LogTracer::builder()
        .with_max_level(level.as_log())
        .init()
        .map_err(|e| anyhow::anyhow!("failed to install the log→tracing bridge: {e}"))
}

/// The level the `log` bridge gates on: the log layer's own filter level. A filter with no level
/// hint leaves the bridge at `TRACE`; the layers still decide what is written.
fn log_bridge_level(env_filter: &EnvFilter) -> LevelFilter {
    env_filter.max_level_hint().unwrap_or(LevelFilter::TRACE)
}

/// Initialize tracing: JSON to the Turso store only.
pub async fn init_tracing(
    storage_root: &Path,
) -> anyhow::Result<(Arc<LogStore>, tokio::sync::broadcast::Sender<String>)> {
    let store = match LogStore::open(storage_root).await {
        Ok(store) => store,
        Err(e) => {
            // The pre-tracing diagnostics already went to stderr; the replay can never run.
            crate::boot::clear_boot_diagnostics();
            return Err(e);
        }
    };
    LOG_STORE
        .set(store.clone())
        .map_err(|_| anyhow::anyhow!("LOG_STORE already initialized"))?;
    // The telemetry queue and its drain start with the store they write to.
    crate::telemetry::start();
    let log_store = Arc::new(store);
    let (log_tx, log_rx) = tokio::sync::mpsc::unbounded_channel();
    let (broadcast_tx, _) = tokio::sync::broadcast::channel(256);

    spawn_log_writer(Arc::clone(&log_store), log_rx, broadcast_tx.clone());

    let env_filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(DEFAULT_LOG_FILTER));
    let bridge_level = log_bridge_level(&env_filter);
    tracing::subscriber::set_global_default(log_layers(make_log_writer(log_tx), env_filter))
        .expect("Unable to install the global tracing subscriber");
    install_log_bridge(bridge_level)?;
    crate::boot::mark_tracing_initialized();

    // Surface the pre-tracing boot diagnostics in the logs store for the GUI boot log.
    crate::boot::replay_boot_diagnostics();

    Ok((log_store, broadcast_tx))
}

/// A [`MakeWriter`] that sends JSON log lines over an unbounded channel.
const fn make_log_writer(tx: UnboundedSender<String>) -> LogWriter {
    LogWriter { tx }
}

#[derive(Clone)]
struct LogWriter {
    tx: UnboundedSender<String>,
}

impl io::Write for LogWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let line = String::from_utf8_lossy(buf).to_string();
        let _ = self.tx.send(line);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl MakeWriter<'_> for LogWriter {
    type Writer = Self;

    fn make_writer(&self) -> Self::Writer {
        self.clone()
    }
}

/// Most entries accumulated before a forced flush.
const LOG_BATCH_MAX: usize = 50;

/// Maximum age of a batch before a timer flush.
const LOG_FLUSH_INTERVAL: std::time::Duration = std::time::Duration::from_millis(500);

/// Spawn the task that receives JSON log lines, writes them to Turso and broadcasts them to the
/// dashboard; only the DB-insert path batches ([`LOG_BATCH_MAX`]-sized or on the timer).
///
/// A storage-layer panic is absorbed with bounded restarts and backoff, recorded on the visible
/// failure surface, then the writer stops with a terminal banner instead of spinning on a broken
/// connection. In the stopped state it keeps draining (broadcast + drop).
fn spawn_log_writer(
    store: Arc<LogStore>,
    rx: UnboundedReceiver<String>,
    broadcast: tokio::sync::broadcast::Sender<String>,
) {
    let flush = spawn_log_writer_with_interval(store, rx, broadcast, LOG_FLUSH_INTERVAL);
    *FLUSH_REQUESTS.lock().unwrap_poison() = Some(flush);
}

/// [`spawn_log_writer`] with an explicit flush interval, for tests; the sender is the handover.
fn spawn_log_writer_with_interval(
    store: Arc<LogStore>,
    mut rx: UnboundedReceiver<String>,
    broadcast: tokio::sync::broadcast::Sender<String>,
    flush_interval: std::time::Duration,
) -> tokio::sync::mpsc::UnboundedSender<tokio::sync::oneshot::Sender<()>> {
    let (flush_tx, mut flush_rx) =
        tokio::sync::mpsc::unbounded_channel::<tokio::sync::oneshot::Sender<()>>();
    tokio::spawn(async move {
        let mut batch: Vec<LogEntry> = Vec::new();
        let mut flush_timer = tokio::time::interval(flush_interval);
        flush_timer.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        // The first interval tick fires immediately — consume it so the timer waits a full
        // interval.
        flush_timer.tick().await;

        let mut flush_requests_open = true;
        loop {
            tokio::select! {
                // A handover from `flush_log_writer`: write what is held and say it is in.
                maybe_flush = flush_rx.recv(), if flush_requests_open => {
                    let Some(done) = maybe_flush else {
                        // The handovers moved to a newer writer: this one keeps only its timer.
                        flush_requests_open = false;
                        continue;
                    };
                    // Everything sent before the handover is already in the channel, and a
                    // `select!` arm may be served before the lines beside it: take it all, so
                    // "written" means the store holds it.
                    while let Ok(line) = rx.try_recv() {
                        absorb_line(&mut batch, &broadcast, &line);
                        if batch.len() >= LOG_BATCH_MAX {
                            absorb_flush(&store, &mut batch).await;
                        }
                    }
                    if !log_writer_stopped() {
                        absorb_flush(&store, &mut batch).await;
                    }
                    let _ = done.send(());
                }
                maybe_line = rx.recv() => {
                    let Some(line) = maybe_line else {
                        // Channel closed (tracing teardown on shutdown) — flush and exit.
                        if !log_writer_stopped() {
                            absorb_flush(&store, &mut batch).await;
                        }
                        break;
                    };

                    absorb_line(&mut batch, &broadcast, &line);
                    if batch.len() >= LOG_BATCH_MAX {
                        absorb_flush(&store, &mut batch).await;
                    }
                }
                _ = flush_timer.tick() => {
                    if !batch.is_empty() && !log_writer_stopped() {
                        absorb_flush(&store, &mut batch).await;
                    }
                }
            }
        }
    });
    flush_tx
}

/// Take one line into the batch, broadcasting it first.
fn absorb_line(
    batch: &mut Vec<LogEntry>,
    broadcast: &tokio::sync::broadcast::Sender<String>,
    line: &str,
) {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return;
    }
    let Some(entry) = parse_tracing_json(trimmed) else {
        return;
    };
    let _ = broadcast
        .send(serde_json::to_string(&entry).expect("log entry broadcast serialization failed"));
    if !log_writer_stopped() {
        batch.push(entry);
    }
}

/// Flush the batch, absorbing storage-layer panics: a broken connection is recorded on the failure
/// surface, the batch dropped and the writer backed off past [`LOG_WRITER_MAX_CONSECUTIVE_PANICS`].
async fn absorb_flush(store: &LogStore, batch: &mut Vec<LogEntry>) {
    let result = AssertUnwindSafe(flush_log_batch(store, batch))
        .catch_unwind()
        .await;
    match result {
        Ok(()) => reset_log_writer_panic_state(),
        Err(payload) => {
            batch.clear();
            let message = format!(
                "log writer storage panic: {}",
                crate::util::panic_message(&*payload)
            );
            let consecutive = record_log_writer_panic(&message);
            if log_writer_stopped() {
                crate::util::print_stderr(&format!(
                    "log store writer stopped after {consecutive} consecutive storage \
                     panics: {message}"
                ));
            } else {
                tokio::time::sleep(log_writer_panic_backoff(consecutive)).await;
            }
        }
    }
}

/// Insert the batch in one transaction and clear it; on persistent failure it is still cleared.
/// Failures are **not** swallowed: they go to [`log_write_error_info`] and stderr, and no
/// `tracing!` call is made here — the writer consumes that channel.
async fn flush_log_batch(store: &LogStore, batch: &mut Vec<LogEntry>) {
    if batch.is_empty() {
        return;
    }

    let mut last_error: Option<anyhow::Error> = None;
    for attempt in 0..LOG_INSERT_MAX_ATTEMPTS {
        match store.insert_batch(batch).await {
            Ok(()) => {
                batch.clear();
                return;
            }
            Err(e) => {
                last_error = Some(e);
                if attempt + 1 < LOG_INSERT_MAX_ATTEMPTS {
                    tokio::time::sleep(LOG_INSERT_RETRY_BACKOFF).await;
                }
            }
        }
    }

    record_log_write_failure(last_error);
    batch.clear();
}

/// Insert attempts (including the first) for one batch; it is dropped only after all fail.
const LOG_INSERT_MAX_ATTEMPTS: usize = 3;

const LOG_INSERT_RETRY_BACKOFF: std::time::Duration = std::time::Duration::from_millis(250);

const LOG_WRITE_STDERR_WARN_INTERVAL_MS: u64 = 60_000;

/// Consecutive storage-panic restarts before the writer stops; past it, retrying would spin.
const LOG_WRITER_MAX_CONSECUTIVE_PANICS: u32 = 5;

/// Base backoff after a storage panic (doubles per consecutive panic, capped).
const LOG_WRITER_PANIC_BACKOFF_MS: u64 = 500;

/// Consecutive-panic restart state machine for the writer; [`LOG_WRITE_LAST_ERROR`] mirrors it.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LogWriterPanicState {
    /// Consecutive storage-panic restarts in progress (0 when the last flush succeeded).
    consecutive_panics: u32,
    /// True once the writer stopped flushing permanently — the terminal banner state.
    pub writer_stopped: bool,
}

impl LogWriterPanicState {
    /// Record a storage panic; returns the updated consecutive-panic count.
    #[must_use]
    fn record_panic(&mut self) -> u32 {
        self.consecutive_panics += 1;
        if self.consecutive_panics >= LOG_WRITER_MAX_CONSECUTIVE_PANICS {
            self.writer_stopped = true;
        }
        self.consecutive_panics
    }

    /// Reset the counter after a successful flush; the terminal stopped state is sticky.
    fn reset(&mut self) {
        self.consecutive_panics = 0;
    }
}

/// Snapshot of the log-writer failure surface, for display and tests.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct LogWriteErrorInfo {
    /// Total failures since startup — insert failures, writer panics, telemetry-record panics.
    pub count: u64,
    /// Rows the telemetry queue dropped for want of room, apart from write failures.
    pub dropped: u64,
    pub last_timestamp: Option<String>,
    pub last_message: Option<String>,
    pub panic_state: LogWriterPanicState,
}

/// Most recent insert failure: count, time and message behind one mutex, never a torn pair.
static LOG_WRITE_LAST_ERROR: std::sync::Mutex<LogWriteErrorInfo> =
    std::sync::Mutex::new(LogWriteErrorInfo {
        count: 0,
        dropped: 0,
        last_timestamp: None,
        last_message: None,
        panic_state: LogWriterPanicState {
            consecutive_panics: 0,
            writer_stopped: false,
        },
    });

/// Rate-limited stderr reporting for this surface; stderr is not routed through tracing. One
/// reporter per kind of line, so a burst of one kind cannot hide the other; stderr delivery is
/// best-effort, which is why [`log_write_error_info`] is the surface a user can always read.
struct StderrReporter {
    last_ms: AtomicU64,
}

impl StderrReporter {
    const fn new() -> Self {
        Self {
            last_ms: AtomicU64::new(0),
        }
    }

    /// Print `line`'s output unless the last one went out within the warn interval.
    fn emit(&self, line: impl FnOnce() -> String) {
        let now_ms = crate::util::unix_millis();
        if now_ms.saturating_sub(self.last_ms.load(Ordering::SeqCst))
            >= LOG_WRITE_STDERR_WARN_INTERVAL_MS
        {
            self.last_ms.store(now_ms, Ordering::SeqCst);
            crate::util::print_stderr(&line());
        }
    }
}

static LOG_WRITE_STDERR: StderrReporter = StderrReporter::new();

static TELEMETRY_DROP_STDERR: StderrReporter = StderrReporter::new();

/// Telemetry rows dropped that no line has reported yet; the producing path only adds.
static TELEMETRY_DROPS_UNREPORTED: AtomicU64 = AtomicU64::new(0);

/// Read the log-writer failure surface the Logs page renders a banner from.
#[must_use]
pub(crate) fn log_write_error_info() -> LogWriteErrorInfo {
    LOG_WRITE_LAST_ERROR.lock().unwrap_poison().clone()
}

fn record_log_write_failure(error: Option<anyhow::Error>) {
    let message = error.map_or_else(
        || "unknown log insert failure".to_string(),
        |e| format!("{e:#}"),
    );
    record_log_write_failure_impl(&message, LogFailureKind::Insert);
}

/// Record a storage-layer panic absorbed by the writer; returns the consecutive count.
fn record_log_writer_panic(message: &str) -> u32 {
    record_log_write_failure_impl(message, LogFailureKind::WriterPanic)
}

/// Record a panic absorbed by the telemetry drain's own write: the record is dropped, the next
/// tried.
pub(crate) fn record_telemetry_write_panic(message: &str) {
    record_log_write_failure_impl(message, LogFailureKind::RecordPanic);
}

/// Which failure kind is being recorded — the stderr label and whether the counter bumps.
#[derive(Clone, Copy)]
enum LogFailureKind {
    Insert,
    WriterPanic,
    /// A panic out of one telemetry record's own write — the drain's, so the counter is untouched.
    RecordPanic,
}

impl LogFailureKind {
    fn label(self) -> &'static str {
        match self {
            Self::Insert => "insert failure",
            Self::WriterPanic => "writer panic",
            Self::RecordPanic => "record write panic",
        }
    }

    fn records_panic(self) -> bool {
        matches!(self, Self::WriterPanic)
    }
}

/// Record rows the telemetry queue dropped: not a write failure, as a healthy store can also drop.
pub(crate) fn record_telemetry_drop(rows: u64) {
    LOG_WRITE_LAST_ERROR.lock().unwrap_poison().dropped += rows;
    TELEMETRY_DROPS_UNREPORTED.fetch_add(rows, Ordering::Relaxed);
}

/// Print the line about drops the producing path only counted — the drain task's job.
pub(crate) fn report_telemetry_drops() {
    let rows = TELEMETRY_DROPS_UNREPORTED.swap(0, Ordering::Relaxed);
    if rows == 0 {
        return;
    }
    let total = LOG_WRITE_LAST_ERROR.lock().unwrap_poison().dropped;
    TELEMETRY_DROP_STDERR
        .emit(|| format!("telemetry queue full: {rows} row(s) dropped, {total} in total"));
}

/// Shared failure-recording core: bumps the counter, stamps time and message, warns on stderr.
fn record_log_write_failure_impl(message: &str, kind: LogFailureKind) -> u32 {
    let (count, consecutive) = {
        let mut guard = LOG_WRITE_LAST_ERROR.lock().unwrap_poison();
        guard.count += 1;
        guard.last_timestamp = Some(db::now());
        guard.last_message = Some(message.to_string());
        let consecutive = if kind.records_panic() {
            guard.panic_state.record_panic()
        } else {
            guard.panic_state.consecutive_panics
        };
        (guard.count, consecutive)
    };
    LOG_WRITE_STDERR.emit(|| format!("log store {} #{count}: {message}", kind.label()));
    consecutive
}

/// Reset the counter after a successful flush; a stopped writer never flushes again.
fn reset_log_writer_panic_state() {
    let mut guard = LOG_WRITE_LAST_ERROR.lock().unwrap_poison();
    guard.panic_state.reset();
}

/// The live log writer's flush handover. One writer per process; set by [`spawn_log_writer`].
static FLUSH_REQUESTS: std::sync::Mutex<
    Option<tokio::sync::mpsc::UnboundedSender<tokio::sync::oneshot::Sender<()>>>,
> = std::sync::Mutex::new(None);

/// How long a flush on the way out may take: a stuck writer must not hold the exit.
const FLUSH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

/// Write every log line produced so far, returning once the store holds them; called on the way out
/// (`main::shutdown_service`), where the writer's timer would otherwise strand the last lines.
pub async fn flush_log_writer() {
    let Some(tx) = FLUSH_REQUESTS.lock().unwrap_poison().clone() else {
        return;
    };
    flush_writer(&tx).await;
}

/// Ask one writer to write what it holds and wait for it, bounded by [`FLUSH_TIMEOUT`].
async fn flush_writer(tx: &tokio::sync::mpsc::UnboundedSender<tokio::sync::oneshot::Sender<()>>) {
    let (done_tx, done_rx) = tokio::sync::oneshot::channel();
    if tx.send(done_tx).is_ok() {
        let _ = tokio::time::timeout(FLUSH_TIMEOUT, done_rx).await;
    }
}

fn log_writer_stopped() -> bool {
    LOG_WRITE_LAST_ERROR
        .lock()
        .unwrap_poison()
        .panic_state
        .writer_stopped
}

/// Backoff after the `n`-th panic: 500ms, 1s, 2s, … capped at 30s.
fn log_writer_panic_backoff(consecutive: u32) -> std::time::Duration {
    let shift = consecutive.saturating_sub(1).min(6);
    let ms = LOG_WRITER_PANIC_BACKOFF_MS.saturating_mul(1 << shift);
    std::time::Duration::from_millis(ms.min(30_000))
}

fn get_str_or_empty(val: &serde_json::Value, key: &str) -> String {
    json::get_opt_str(val, key).unwrap_or("").to_string()
}

/// Parse a tracing-subscriber JSON line into a `LogEntry`, promoting the row's scope out of both.
fn parse_tracing_json(line: &str) -> Option<LogEntry> {
    let val: serde_json::Value = serde_json::from_str(line).ok()?;

    let timestamp = get_str_or_empty(&val, "timestamp");
    let level = get_str_or_empty(&val, "level");
    let target = get_str_or_empty(&val, "target");

    let scope = extract_scope(&val);

    let mut fields = val
        .get("fields")
        .cloned()
        .unwrap_or(serde_json::Value::Null);

    let message = get_str_or_empty(&fields, "message");

    if let Some(obj) = fields.as_object_mut() {
        obj.remove("message");
        strip_scope_fields(obj);
    }
    let fields = if fields.as_object().is_some_and(serde_json::Map::is_empty) {
        serde_json::Value::Null
    } else {
        fields
    };

    Some(LogEntry {
        timestamp,
        level,
        target,
        message,
        fields,
        agent_id: scope.agent_id,
        agent_role: scope.agent_role,
        workspace: scope.workspace,
        ticket: scope.ticket,
    })
}

/// The field names each scope value may be carried under, most specific first.
const AGENT_ID_KEYS: &[&str] = &["agent_id"];
const AGENT_ROLE_KEYS: &[&str] = &["role", "agent_role"];
const WORKSPACE_KEYS: &[&str] = &["workspace", "workspace_name", "workspace_path"];
const TICKET_KEYS: &[&str] = &["ticket", "ticket_id"];

/// A row's scope: the agent, its role, the workspace and the ticket.
#[derive(Default)]
struct LogScope {
    agent_id: String,
    agent_role: String,
    workspace: String,
    ticket: String,
}

impl LogScope {
    /// Fill whatever this scope does not hold yet from one source, leaving the rest alone.
    fn promote(&mut self, source: &serde_json::Value) {
        fill(&mut self.agent_id, source, AGENT_ID_KEYS);
        fill(&mut self.agent_role, source, AGENT_ROLE_KEYS);
        fill(&mut self.ticket, source, TICKET_KEYS);
        if self.workspace.is_empty()
            && let Some(value) = first_value(source, WORKSPACE_KEYS)
        {
            self.workspace = workspace_name(value);
        }
    }
}

/// Fill `slot` from the first non-empty value `source` holds under `keys`.
fn fill(slot: &mut String, source: &serde_json::Value, keys: &[&str]) {
    if slot.is_empty() {
        *slot = first_value(source, keys).unwrap_or_default().to_string();
    }
}

/// The first non-empty string `source` holds under `keys`.
fn first_value<'a>(source: &'a serde_json::Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter()
        .find_map(|key| json::get_opt_str(source, key).filter(|value| !value.is_empty()))
}

/// Promote the row's scope out of the record's fields and its span chain, innermost span first; the
/// JSON formatter writes both `span` and `spans` (root to leaf).
fn extract_scope(val: &serde_json::Value) -> LogScope {
    let spans = val
        .get("spans")
        .and_then(serde_json::Value::as_array)
        .map_or(&[][..], Vec::as_slice);
    let mut scope = LogScope::default();
    for source in std::iter::once(val.get("fields"))
        .chain(spans.iter().rev().map(Some))
        .chain(std::iter::once(val.get("span")))
        .flatten()
    {
        scope.promote(source);
    }
    scope
}

/// Whether `key` is one of the names a scope value is carried under — never a field of the record.
fn is_scope_key(key: &str) -> bool {
    [AGENT_ID_KEYS, AGENT_ROLE_KEYS, WORKSPACE_KEYS, TICKET_KEYS]
        .iter()
        .any(|keys| keys.contains(&key))
}

/// Drop the record's own copy of every scope value: the row carries it now, never both.
fn strip_scope_fields(fields: &mut serde_json::Map<String, serde_json::Value>) {
    fields.retain(|key, _| !is_scope_key(key));
}

/// The row's `workspace` value: the workspace's name, never a path. A folder in the userspaces
/// directory ([`crate::users::userspaces_root`]) is an account's personal workspace; any other
/// path's last component is the folder it points at.
fn workspace_name(value: &str) -> String {
    let mut parts = value.rsplit(['/', '\\']).filter(|part| !part.is_empty());
    let Some(last) = parts.next() else {
        return String::new();
    };
    let userspaces = crate::users::userspaces_root();
    if parts.next() == userspaces.file_name().and_then(std::ffi::OsStr::to_str) {
        return crate::users::personal_workspace_name(last);
    }
    last.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Create a temporary LogStore for tests. Returns the store and a TempDir that must be held.
    async fn test_store() -> (Arc<LogStore>, tempfile::TempDir) {
        let (store, dir) = crate::open_test_store!(LogStore, "log");
        (Arc::new(store), dir)
    }

    async fn seed_entries(store: &LogStore, entries: &[LogEntry]) {
        store.insert_batch(entries).await.unwrap();
    }

    /// The full-entry format keeps every scope part, the whole untruncated message and every
    /// structured field in sorted key order.
    #[test]
    fn full_entry_format_keeps_every_field_untruncated() {
        let long = "x".repeat(500);
        let entry = LogEntry {
            timestamp: "2026-01-01T00:00:00Z".into(),
            level: "ERROR".into(),
            target: "src/agent".into(),
            message: format!("boom {long}"),
            fields: serde_json::json!({
                "zeta": "last",
                "alpha": 7,
                "message": "duplicate",
            }),
            agent_id: "engineer_1".into(),
            agent_role: "engineer".into(),
            workspace: "proj".into(),
            ticket: "mahbot-1".into(),
        };
        assert_eq!(
            entry.format_full(),
            format!(
                "2026-01-01T00:00:00Z  ERROR\n\
                 role: engineer  agent: engineer_1  target: src/agent  ticket: mahbot-1  \
                 workspace: proj\n\n\
                 boom {long}\n\
                 alpha: 7\n\
                 zeta: last"
            )
        );
    }

    #[test]
    fn matches_search_folds_ascii_case_only() {
        let entry = LogEntry {
            target: "Target À".into(),
            message: "Message É".into(),
            workspace: "Workspace Î".into(),
            ticket: "Ticket Ô".into(),
            ..Default::default()
        };
        // ASCII casing matches in every searched column.
        for query in ["target", "message", "workspace", "ticket"] {
            assert!(entry.matches_search(query), "query {query:?} should match");
        }
        // Non-ASCII case pairs do not match, mirroring Turso's LIKE.
        for query in ["à", "é", "î", "ô"] {
            assert!(
                !entry.matches_search(query),
                "query {query:?} must not match"
            );
        }
    }

    /// Open a healthy store in a fresh temp dir, seed one entry, checkpoint, then close.
    async fn seeded_closed_store() -> tempfile::TempDir {
        let tmp = tempfile::TempDir::new().expect("temp dir for test");
        {
            let store = LogStore::open(tmp.path())
                .await
                .expect("open healthy store");
            seed_entries(
                &store,
                &[LogEntry {
                    timestamp: "2025-01-01T00:00:00Z".into(),
                    level: "INFO".into(),
                    target: "test".into(),
                    message: "pre-corruption".into(),
                    ..Default::default()
                }],
            )
            .await;
            store
                .conn
                .checkpoint_ungated()
                .await
                .expect("checkpoint so pages land in the main DB file");
        }
        tmp
    }

    /// The last lines of a run are the drain's own and the writer batches on a timer.
    #[tokio::test]
    #[serial_test::serial(log_surface)] // the writer's stopped flag is a process-global
    async fn a_flush_handover_writes_the_batch_the_timer_has_not_reached() {
        let (store, _dir) = test_store().await;
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let (broadcast_tx, _) = tokio::sync::broadcast::channel(256);
        let flush = spawn_log_writer_with_interval(
            store.clone(),
            rx,
            broadcast_tx,
            std::time::Duration::from_mins(1),
        );
        tx.send(
            r#"{"timestamp":"2025-01-01T00:00:05Z","level":"INFO","target":"test","fields":{"message":"last line"}}"#
                .to_string(),
        )
        .unwrap();
        // No wait: the handover is asked for while the line is still unread in the channel — the
        // flush must take it rather than answer over it; the timer cannot fire for a minute.
        flush_writer(&flush).await;
        let (entries, total) = store.query(&LogQuery::default()).await.unwrap();
        assert_eq!(total, 1);
        assert_eq!(entries[0].message, "last line");
    }

    /// The writer's panic-restart bound: past it the writer stops (banner); a flush resets the
    /// count.
    #[test]
    fn test_log_writer_panic_state_machine() {
        let mut state = LogWriterPanicState::default();
        assert!(!state.writer_stopped);
        for i in 1..=LOG_WRITER_MAX_CONSECUTIVE_PANICS {
            let _ = state.record_panic();
            assert_eq!(state.consecutive_panics, i);
        }
        assert!(
            state.writer_stopped,
            "writer must stop after the consecutive-panic bound"
        );
        state.reset();
        assert_eq!(state.consecutive_panics, 0);
        assert!(
            state.writer_stopped,
            "terminal stopped state is sticky across reset"
        );
    }

    /// Boot-time refusal: a corrupt logs store is never quarantined or recreated. `LogStore::open`
    /// errors with a `StoreRefusal` naming its integrity check and leaves the file as it was; a
    /// fully migrated store still owes and runs the scan rather than being blocked by an earlier
    /// gate.
    #[tokio::test]
    async fn test_log_store_open_refuses_corrupt_store() {
        let tmp = seeded_closed_store().await;
        let root = tmp.path();

        let db_path = db::store_db_path(root, "logs");
        crate::db::wal_guard::note_integrity_scan_owed(&db_path);

        let bytes = std::fs::read(&db_path).expect("read db file");
        assert!(bytes.len() > 8192, "test needs a multi-page db file");
        let mut corrupted = bytes.clone();
        corrupted[4096..8192].fill(0);
        std::fs::write(&db_path, &corrupted).expect("corrupt db file");

        let err = LogStore::open(root)
            .await
            .expect_err("a corrupt store must be refused, not recreated");
        let refusal = err
            .downcast_ref::<crate::db::StoreRefusal>()
            .unwrap_or_else(|| panic!("expected a StoreRefusal, got: {err:#}"));
        assert!(
            refusal
                .reason
                .contains("integrity check cannot read a table"),
            "the warranted scan, not an earlier gate, must be what refuses: {}",
            refusal.reason
        );
        assert_eq!(
            std::fs::read(&db_path).expect("read db file"),
            corrupted,
            "the refused store's main file must be unchanged"
        );
        crate::db::test_support::assert_not_quarantined(&root.join("db"), "a refused logs store");
    }

    /// A record over the standard `log` interface reaches the log layer under its real target; the
    /// bridge's global logger is why [`install_log_bridge`] refuses an existing one.
    #[test]
    fn dependency_log_records_reach_the_log_store() {
        const MESSAGE: &str = "a dependency record through the standard logging interface";

        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let env_filter = EnvFilter::new(DEFAULT_LOG_FILTER);
        let bridge_level = log_bridge_level(&env_filter);
        let _guard = tracing::subscriber::set_default(log_layers(make_log_writer(tx), env_filter));
        install_log_bridge(bridge_level).expect("install the log→tracing bridge");

        tracing_log::log::warn!("{MESSAGE}");

        let mut written = String::new();
        while let Ok(line) = rx.try_recv() {
            written.push_str(&line);
        }
        let record = written
            .lines()
            .find(|line| line.contains(MESSAGE))
            .unwrap_or_else(|| {
                panic!(
                    "a record written through the standard `log` interface must reach the log \
                     layer: {written}"
                )
            });
        let entry = parse_tracing_json(record).expect("the log store must parse the written line");
        assert_eq!(
            entry.message, MESSAGE,
            "the store row must carry the record's message",
        );
        assert_eq!(
            entry.target,
            module_path!(),
            "the record's real target must survive the bridge, not become the literal `log`",
        );
    }

    /// The line the layer writes carries the row's scope: agent, role, workspace and ticket.
    #[test]
    fn a_record_inside_the_agent_span_carries_the_rows_scope() {
        const WRITING: &str = "writing code";
        const FINISHED: &str = "project commands finished";

        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let _guard = tracing::subscriber::set_default(log_layers(
            make_log_writer(tx),
            EnvFilter::new(DEFAULT_LOG_FILTER),
        ));
        let phase = tracing::info_span!("ticket", ticket = %"mahbot-42", workspace = %"mahbot");
        let agent = tracing::info_span!(
            parent: &phase,
            "agent",
            agent_id = %"ticket_mahbot-42_engineer",
            role = %"engineer",
            workspace = %"mahbot",
            ticket = Some("mahbot-42")
        );
        agent.in_scope(|| {
            tracing::warn!(ticket = %"mahbot-42", path = "src/a.rs", "{}", WRITING);
        });
        phase.in_scope(|| {
            tracing::info!(
                workspace = %"/Users/x/.mahbot/userspaces/lyuba",
                passed = 3,
                "{}",
                FINISHED
            );
        });

        let mut written = String::new();
        while let Ok(line) = rx.try_recv() {
            written.push_str(&line);
        }
        let row = |message: &str| {
            let line = written
                .lines()
                .find(|line| line.contains(message))
                .unwrap_or_else(|| panic!("no written line carries {message:?}: {written}"));
            parse_tracing_json(line).expect("the log store must parse the written line")
        };

        let scoped = row(WRITING);
        assert_eq!(scoped.agent_id, "ticket_mahbot-42_engineer");
        assert_eq!(scoped.agent_role, "engineer");
        assert_eq!(scoped.workspace, "mahbot");
        assert_eq!(scoped.ticket, "mahbot-42");
        assert_eq!(
            scoped.fields,
            serde_json::json!({ "path": "src/a.rs" }),
            "a promoted value is not repeated as a field of the same record"
        );

        let stage = row(FINISHED);
        assert_eq!(stage.agent_id, "", "a stage line has no agent of its own");
        assert_eq!(stage.agent_role, "");
        assert_eq!(
            stage.workspace, "personal:lyuba",
            "an account's folder keeps its own spelling, never the path"
        );
        assert_eq!(stage.ticket, "mahbot-42");
        assert_eq!(stage.fields, serde_json::json!({ "passed": 3 }));
    }

    /// The level cut [`DEFAULT_LOG_FILTER`] applies to the PDF text layer: warnings dropped, errors
    /// kept.
    #[test]
    fn the_default_filter_holds_the_pdf_dependency_to_error() {
        const TARGET: &str = "pdf_extract";
        const DROPPED: &str = "a warning the dependency emits once per page";
        const KEPT: &str = "the dependency's own error";
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let _guard = tracing::subscriber::set_default(log_layers(
            make_log_writer(tx),
            EnvFilter::new(DEFAULT_LOG_FILTER),
        ));
        tracing::warn!(target: TARGET, "{DROPPED}");
        tracing::error!(target: TARGET, "{KEPT}");
        let mut written = String::new();
        while let Ok(line) = rx.try_recv() {
            written.push_str(&line);
        }
        assert!(
            !written.contains(DROPPED),
            "the dependency's warnings must not reach the log layer: {written}"
        );
        assert!(
            written.contains(KEPT),
            "the dependency's errors must still reach the log layer: {written}"
        );
    }

    /// `rmcp::service` lifecycle INFO is held to WARN: its initialization/serve/cancel events are
    /// noise on every MCP call, while its warnings still reach the store.
    #[test]
    fn the_default_filter_holds_rmcp_service_to_warn() {
        const TARGET: &str = "rmcp::service";
        const DROPPED: &str = "Service initialized as client";
        const KEPT: &str = "an rmcp warning";
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let _guard = tracing::subscriber::set_default(log_layers(
            make_log_writer(tx),
            EnvFilter::new(DEFAULT_LOG_FILTER),
        ));
        tracing::info!(target: TARGET, "{DROPPED}");
        tracing::warn!(target: TARGET, "{KEPT}");
        let mut written = String::new();
        while let Ok(line) = rx.try_recv() {
            written.push_str(&line);
        }
        assert!(
            !written.contains(DROPPED),
            "rmcp::service lifecycle INFO must not reach the log layer: {written}"
        );
        assert!(
            written.contains(KEPT),
            "rmcp::service warnings must still reach the log layer: {written}"
        );
    }
}
