//! The store layer: `core.db` (every domain store) and `logs.db`, the shared connection discipline
//! (`Connection`, `TxGuard`, `ReaderPool`, `Maintenance`), the transaction helpers, the timestamp
//! and column conventions, [`format_cell`]. Schema in `migrations`, change stream in `cdc`. Never
//! build a store handle here: an open outside `store` lacks the experimental flags and the
//! per-statement timeout, silently disarmed.

use anyhow::Context;
use chrono::{DateTime, Utc};
use futures_util::FutureExt;
use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tracing::{debug, error, info, warn};

use crate::util::UnwrapPoison;

pub use crate::db::store::Row;
pub(crate) use turso::{IntoParams, Value, params};

pub(crate) mod cdc;
pub mod checkpoint;
pub(crate) mod checkpoint_cause;
pub mod debug;
pub(crate) mod failure_record;
pub mod ipc;
pub(crate) mod migrations;
pub(crate) mod read_limit;
pub(crate) mod shrink_gate;
pub(crate) mod store;
#[cfg(all(unix, test))]
mod store_lock_check;
pub mod wal_guard;

#[must_use]
pub fn now() -> String {
    Utc::now().to_rfc3339()
}

/// Parse an RFC 3339 timestamp into [`DateTime<Utc>`], normalising the offset.
///
/// # Errors
///
/// [`chrono::ParseError`] when the input is not a valid RFC 3339 timestamp.
pub(crate) fn parse_utc_timestamp(s: &str) -> Result<DateTime<Utc>, chrono::ParseError> {
    DateTime::parse_from_rfc3339(s).map(|dt| dt.with_timezone(&Utc))
}

/// The **single source** of the active experimental Turso features: `store` turns it into the SDK
/// feature string, [`experimental_database_opts`] is the typed form the debug path opens with, and
/// a test asserts they agree (also catching a typo — the SDK ignores an unknown name).
///
/// A feature needs the `with_*()` call there and the name here; the spellings differ
/// (`with_views()` is `"views"`), and `autovacuum`/`unsafe_testing` are typed-only.
pub(crate) const EXPERIMENTAL_FEATURES: &[&str] = &["index_method"];

/// The one consolidated domain database file. Its stores share it and one [`Connection`] — one
/// writing connection, one transaction domain — so cross-store foreign keys hold. Logs stay
/// separate.
pub(crate) const CONSOLIDATED_DB_NAME: &str = "core";

/// Logical store names in [`CONSOLIDATED_DB_NAME`]; a subset of what `mahbot debug --db` accepts
/// ([`debug_db_names`] adds the physical `core`). Logs are NOT here.
const DOMAIN_STORE_NAMES: &[&str] = &[
    "board",
    "sessions",
    "workspaces",
    "users",
    "config",
    "chat_history",
    "automations",
    "custom_roles",
    // Keeps its historical name, tables included: renaming would rewrite every install's store for
    // no behaviour (see [`crate::intake_ledger`]).
    "telegram_intake",
];

/// The logs store — the one that stays a separate file/connection, opened in
/// [`crate::logs::init_tracing`] before the others. Schema: [`crate::db::migrations`].
pub(crate) const LOG_DB_NAME: &str = "logs";

/// The shared domain connection, set once by [`init_all_stores`]; every domain store holds a clone.
/// Logs do NOT use it.
pub(crate) static DOMAIN_CONN: tokio::sync::OnceCell<Connection> =
    tokio::sync::OnceCell::const_new();

/// An iterator over all **physical, checkpointable** stores: `(name, connection or `None` while
/// uninitialized)`. The single source of truth for which files exist — after consolidation exactly
/// two ([`CONSOLIDATED_DB_NAME`] and [`LOG_DB_NAME`]). Deliberately not [`store_names`], which
/// lists logical names several of which share one physical file.
pub(crate) fn iter_checkpoint_stores()
-> impl Iterator<Item = (&'static str, Option<&'static crate::db::Connection>)> {
    [
        (CONSOLIDATED_DB_NAME, DOMAIN_CONN.get()),
        (LOG_DB_NAME, crate::logs::LOG_STORE.get().map(|s| &s.conn)),
    ]
    .into_iter()
}

/// Every **logical** store name `mahbot debug --db` accepts: the domain names plus `logs`, each
/// mapped to a file by [`store_db_path`]. A new domain store extends [`DOMAIN_STORE_NAMES`] alone.
pub(crate) fn store_names() -> Vec<&'static str> {
    let mut names: Vec<&'static str> = DOMAIN_STORE_NAMES.to_vec();
    names.push(LOG_DB_NAME);
    names
}

/// Every accepted `--db` selector (the CLI argument and the `debug` tool's `db`):
/// [`store_names`] plus the physical [`CONSOLIDATED_DB_NAME`]. The single derivation, so the
/// validator, CLI usage text and tool schema cannot drift.
pub(crate) fn debug_db_names() -> Vec<&'static str> {
    let mut names = store_names();
    names.push(CONSOLIDATED_DB_NAME);
    names
}

/// Initialize all domain stores.
///
/// `logs` is **not** here: [`crate::logs::init_tracing`] does it earlier. All domain stores share
/// ONE file and ONE [`Connection`] ([`DOMAIN_CONN`]), so `begin_tx` on any takes the same mutex.
/// The schema is applied once by [`open_consolidated_store`]; the idempotent post-open hooks
/// (tickets FTS index, admin-user seed) run in a defined order first.
pub async fn init_all_stores() -> anyhow::Result<()> {
    // Idempotent: re-entry (a test calling init twice) must not re-open or re-migrate.
    if DOMAIN_CONN.get().is_some() {
        return Ok(());
    }

    let root = crate::config::CONFIG.global_storage_root();
    let conn = open_consolidated_store(&root).await?;

    // Post-open hooks run in a defined order before the cells are exposed.
    let board = crate::pipeline::board::BoardStore { conn: conn.clone() };
    board.after_open().await?;
    let users = crate::users::UserStore { conn: conn.clone() };
    users.ensure_admin_user().await?;

    let session = crate::session::SessionStore { conn: conn.clone() };
    let workspace = crate::workspace::WorkspaceStore { conn: conn.clone() };
    let config = crate::config_db::ConfigStore { conn: conn.clone() };
    let chat_history = crate::channels::chat_history::ChatHistoryStore { conn: conn.clone() };
    let intake_ledger = crate::intake_ledger::IntakeLedgerStore { conn: conn.clone() };
    let automations = crate::automations::AutomationStore { conn: conn.clone() };
    let custom_roles = crate::custom_role::CustomRoleStore { conn: conn.clone() };
    let mcp_servers = crate::mcp::store::McpServerStore { conn: conn.clone() };

    // Set before the cells so a concurrent re-entry short-circuits.
    let _ = DOMAIN_CONN.set(conn.clone());

    // Once: it broadcasts ticket changes to the GUI and chronicle.
    crate::db::cdc::spawn_drainer(conn.clone());

    init_cell(&crate::pipeline::board::BOARD, board, "BOARD")?;
    init_cell(&crate::session::SESSIONS, session, "SESSIONS")?;
    init_cell(&crate::workspace::WORKSPACES, workspace, "WORKSPACES")?;
    init_cell(&crate::users::USER_STORE, users, "USER_STORE")?;
    init_cell(&crate::config_db::CONFIG_STORE, config, "CONFIG_STORE")?;
    init_cell(
        &crate::channels::chat_history::CHAT_HISTORY,
        chat_history,
        "CHAT_HISTORY",
    )?;
    init_cell(
        &crate::intake_ledger::INTAKE_LEDGER,
        intake_ledger,
        "INTAKE_LEDGER",
    )?;
    init_cell(&crate::automations::AUTOMATIONS, automations, "AUTOMATIONS")?;
    init_cell(
        &crate::custom_role::CUSTOM_ROLES,
        custom_roles,
        "CUSTOM_ROLES",
    )?;
    init_cell(&crate::mcp::store::MCP_SERVERS, mcp_servers, "MCP_SERVERS")?;

    Ok(())
}

/// Set a store's global cell once, else the canonical "already initialized" error.
fn init_cell<T>(cell: &tokio::sync::OnceCell<T>, value: T, name: &str) -> anyhow::Result<()> {
    cell.set(value)
        .map_err(|_| anyhow::anyhow!("{name} already initialized"))
}

/// The typed form of [`EXPERIMENTAL_FEATURES`] for the read-only debug path.
///
/// Every field is a deliberate decision — one the engine adds later defaults off, and a field is
/// only active if its name is also in [`EXPERIMENTAL_FEATURES`]. Default single-process mode (no
/// `multiprocess_wal`). Adding a feature: the `with_*()` call here plus the name there.
#[must_use]
pub(crate) fn experimental_database_opts() -> turso::core::DatabaseOpts {
    turso::core::DatabaseOpts::new().with_index_method(true)
}

/// Characters Tantivy's query grammar treats as operators, so FTS queries must strip them; other
/// punctuation (`.`, `@`, `_`, `/`, …) is a word character and stays. Source: `query_grammar.rs`.
static TANTIVY_SPECIAL: &[char] = &[
    '+', // Must (term must be present)
    '^', // Boost modifier
    '~', // Proximity / fuzzy — stripping it anywhere is harmless
    ':', // Field specifier
    '{', '}', // Exclusive range
    '"', '\'', // Phrase query delimiters
    '`',  // ESCAPE_IN_WORD — strict parser rejects backtick at any position
    '[', ']', // Inclusive range
    '(', ')',  // Grouping / sub-query
    '\\', // Escape character
    '*',  // Wildcard / prefix operator
    '-',  // MustNot (negation) at word start; word boundary elsewhere
];

/// Strip Tantivy syntax operators from a user query.
///
/// Required because turso's FTS parses with Tantivy, whose parser errors on user text — a Tantivy
/// design decision, not a turso bug, so an upgrade will not remove the need. The `ngram` tokenizer
/// indexes character substrings, so nothing searchable is lost. A leading `/` goes too; an
/// all-specials query yields an empty string for callers to short-circuit on.
#[must_use]
pub(crate) fn sanitize_fts_query(query: &str) -> String {
    query
        .split(|c: char| c.is_whitespace() || TANTIVY_SPECIAL.contains(&c))
        .map(|word| word.trim_start_matches('/'))
        .filter(|word| !word.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// `?` placeholders for an IN-clause; empty for `count == 0`, so callers MUST guard an empty list
/// (`IN ()` is invalid SQL). Turso binds `Vec<Value>` positionally for `?` and `?N` alike, so
/// numbered placeholders are never needed — use this everywhere.
#[must_use]
pub(crate) fn sql_in_placeholders(count: usize) -> String {
    vec!["?"; count].join(", ")
}

/// One store's connections: the **writing connection** every change and upkeep run on, under a
/// mutex; the [`ReaderPool`] serving reads beside it; [`Maintenance`] for the periodic round.
///
/// The engine takes many reads per connection but does **not** queue a second *write*: one starting
/// while another is in progress is rejected (busy), a write being able to suspend for async I/O.
/// The one-at-a-time sequencing is therefore our own queue. An open transaction is rolled back
/// before the connection is reused, and the mutex is NOT reentrant across a clone: a path holding a
/// [`TxGuard`] MUST use its own entries, and a read from the very task holding it is refused
/// ([`Connection::run_read`]).
#[derive(Clone, Debug)]
pub struct Connection {
    conn: Arc<tokio::sync::Mutex<store::Connection>>,
    has_dangling_tx: Arc<AtomicBool>,
    /// The task that opened the transaction, cleared on commit or rollback: its own reads are
    /// refused (see [`Self::run_read`]).
    tx_task: Arc<std::sync::Mutex<Option<tokio::task::Id>>>,
    /// The main-file path, stamped at open: the pre-shrink gate's stat source, never opened —
    /// wal_guard's lock rule.
    db_path: Arc<std::path::Path>,
    /// The open store every connection here is made from — the writing one, the readers and
    /// [`Maintenance`] — never a second open of its file (wal_guard's lock rule).
    db: Arc<store::Database>,
    /// Readers, made from the already-open store only once it is final and a read needs one (see
    /// [`Connection::enable_readers`]).
    readers: Arc<ReaderPool>,
}

pub(crate) struct ReadonlyRows {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<Value>>,
    pub truncated: bool,
}

/// A cell as the debug pipe tables print it — display only: NULL empty, integer decimal, real in
/// the default float spelling, text verbatim (unescaped), blob lowercase hex. Text is not escaped,
/// so a pipe or a newline inside a value breaks the row shape.
///
/// Model control tokens are masked out of text: a refusal body recorded before the mask existed
/// still carries a token that kills the session reading it, and masking on read is the only cure
/// that does not rewrite the live store.
pub(crate) fn format_cell(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::Integer(i) => i.to_string(),
        Value::Real(f) => f.to_string(),
        Value::Text(t) => crate::util::control_token::neutralize_owned(t.clone()),
        Value::Blob(b) => crate::util::hex_string(b),
    }
}

/// Message prefix of a Turso quick_check false positive (tursodatabase/turso#7611). Since 0.8.0 the
/// row is not emitted, so the mask is a no-op; it stays exact and one-directional — other rows
/// naming that index mean real corruption and stay reported.
const KNOWN_FTS_DIR_COUNT_FALSE_POSITIVE: &str =
    "wrong # of entries in index __turso_internal_fts_dir_";

/// Name prefix of the internal FTS backing index — never a repair target (FTS rebuild is out of
/// scope); the guard matches this, not the message.
const FTS_INTERNAL_INDEX_PREFIX: &str = "__turso_internal_fts_dir_";

/// `sqlite_master` filter for user-owned objects: not `sqlite_%`, not turso's protected
/// `__turso_internal_%`, not the engine-managed CDC tables (they reject user writes and the DDL
/// replay recreates them). Shared by the rebuild counts, the DDL replay and the schema dump.
pub(crate) const USER_OBJECT_FILTER: &str = "name NOT LIKE 'sqlite_%' AND name NOT LIKE '__turso_internal_%' \
     AND name NOT IN ('turso_cdc', 'turso_cdc_version')";

/// Best-effort removal of a rebuild temp family (main + `-wal`, paths built by [`wal_path`]).
fn remove_rebuild_temp(temp: &Path) {
    let _ = std::fs::remove_file(temp);
    let _ = std::fs::remove_file(wal_path(temp));
}

/// RAII cleanup of the rebuild temp family: every exit, a turso panic mid-copy included, removes
/// the temp main + `-wal`. `open_store` absorbs the panic as a refusal, so the data goes either
/// way.
struct TempCleanup<'a>(&'a Path);
impl Drop for TempCleanup<'_> {
    fn drop(&mut self) {
        remove_rebuild_temp(self.0);
    }
}

/// True when a `quick_check` message names the internal FTS backing index — the broader
/// never-REINDEX-the-FTS guard.
#[must_use]
fn known_fts_dir_false_positive(message: &str) -> bool {
    message.contains(FTS_INTERNAL_INDEX_PREFIX)
}

/// Map each row through a fallible closure into a `Vec<turso::Result<T>>`; shared by
/// [`Connection::query_map`], `query_map_strict`, `query_map_strict_cached`, [`Upkeep::query_map`]
/// and [`TxGuard::query_map_strict`].
fn map_rows<T, E>(
    rows: &[Row],
    mut map: impl FnMut(&Row) -> std::result::Result<T, E>,
) -> Vec<turso::Result<T>>
where
    E: std::fmt::Display,
{
    rows.iter()
        .map(|row| map(row).map_err(|e| turso::Error::Error(e.to_string())))
        .collect()
}

/// Fold [`turso::Error::QueryReturnedNoRows`] into `Ok(None)` and any other error into
/// `anyhow::Error`.
fn optional_row<T>(r: turso::Result<T>) -> anyhow::Result<Option<T>> {
    match r {
        Ok(val) => Ok(Some(val)),
        Err(::turso::Error::QueryReturnedNoRows) => Ok(None),
        Err(e) => Err(e.into()),
    }
}
async fn map_first_row<T, E>(
    mut rows: store::Rows,
    map: impl FnOnce(&Row) -> std::result::Result<T, E>,
) -> turso::Result<T>
where
    E: std::fmt::Display,
{
    let row = rows
        .next()
        .await?
        .ok_or(turso::Error::QueryReturnedNoRows)?;
    map(&row).map_err(|e| turso::Error::Error(e.to_string()))
}

fn strict_collect<T>(rows: Vec<turso::Result<T>>) -> anyhow::Result<Vec<T>> {
    rows.into_iter()
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(Into::into)
}

async fn drain_rows(mut rows: store::Rows) -> turso::Result<Vec<Row>> {
    let mut result = Vec::new();
    while let Some(row) = rows.next().await? {
        result.push(row);
    }
    Ok(result)
}

fn join_detached<T>(
    joined: std::result::Result<turso::Result<T>, tokio::task::JoinError>,
) -> turso::Result<T> {
    match joined {
        Ok(inner) => inner,
        Err(joined) => match joined.try_into_panic() {
            Ok(payload) => std::panic::resume_unwind(payload),
            Err(_) => Err(turso::Error::Error(
                "database op cancelled (runtime shutdown)".to_string(),
            )),
        },
    }
}

async fn spawn_detached<T: Send + 'static>(
    task: impl Future<Output = turso::Result<T>> + Send + 'static,
    cause: Option<checkpoint_cause::CauseSink>,
) -> turso::Result<T> {
    let joined = match cause {
        Some(cause) => tokio::spawn(cause.scoped(task)).await,
        None => tokio::spawn(task).await,
    };
    join_detached(joined)
}

async fn run_readonly_query(
    conn: &store::Connection,
    sql: &str,
    params: impl IntoParams + Send + 'static,
    row_limit: usize,
) -> turso::Result<ReadonlyRows> {
    let mut rows = conn.query(sql, params)?;
    let columns = rows.column_names();
    let col_count = columns.len();
    let mut result_rows = Vec::new();
    let mut count = 0usize;
    let mut truncated = false;
    while let Some(row) = rows.next().await? {
        if count >= row_limit {
            truncated = true;
            break;
        }
        let mut values = Vec::with_capacity(col_count);
        for idx in 0..col_count {
            values.push(row.get_value(idx)?);
        }
        result_rows.push(values);
        count += 1;
    }
    Ok(ReadonlyRows {
        columns,
        rows: result_rows,
        truncated,
    })
}

const OPEN_LOCK_RETRY_ATTEMPTS: usize = 10;

const OPEN_LOCK_RETRY_DELAY: Duration = Duration::from_millis(500);

/// The open-time store lock policy: ten retries half a second apart, five seconds of absorbing a
/// previous process's lock.
///
/// Only a test binary may shorten it, through [`ENV_OPEN_LOCK_RETRIES`] and
/// [`ENV_OPEN_LOCK_RETRY_MS`] together, so `db::store_lock_check`'s held-store test need not wait
/// out the production five seconds.
fn open_lock_retry_policy() -> (usize, Duration) {
    #[cfg(test)]
    if let Some(policy) = test_open_lock_retry_policy() {
        return policy;
    }
    (OPEN_LOCK_RETRY_ATTEMPTS, OPEN_LOCK_RETRY_DELAY)
}

/// Retries after the first try, for a test binary's child — see [`open_lock_retry_policy`].
#[cfg(test)]
pub(crate) const ENV_OPEN_LOCK_RETRIES: &str = "MAHBOT_OPEN_LOCK_RETRIES";

/// Delay between those retries, in milliseconds — see [`open_lock_retry_policy`].
#[cfg(test)]
pub(crate) const ENV_OPEN_LOCK_RETRY_MS: &str = "MAHBOT_OPEN_LOCK_RETRY_MS";

/// The test-binary override of [`open_lock_retry_policy`]: both halves or neither, since the one
/// caller shortens the whole wait rather than one side of it.
#[cfg(test)]
fn test_open_lock_retry_policy() -> Option<(usize, Duration)> {
    let attempts = std::env::var(ENV_OPEN_LOCK_RETRIES).ok()?.parse().ok()?;
    let delay = std::env::var(ENV_OPEN_LOCK_RETRY_MS).ok()?.parse().ok()?;
    Some((attempts, Duration::from_millis(delay)))
}

/// Step prefix of [turso_core]'s locking-error variant as it survives into the message: the
/// variant's `Display` prefix plus the failing step, covering the two steps that take the open-time
/// lock. `turso_sdk_kit` collapses the variant into a plain string, so a step prefix is the most a
/// predicate can key on. [turso_core]: https://github.com/tursodatabase/turso
const LOCK_STEP_PREFIX: &str = "Locking error: Failed locking";

/// The engine's wording for a lock contended by another process (`F_SETLK` → `EAGAIN`).
const LOCK_CONTENTION_MARKER: &str = "File is locked by another process";

/// Windows' contention code as it reaches us inside the engine's message. `LockFileEx` reports
/// `ERROR_LOCK_VIOLATION` (33), which std maps to `Uncategorized` rather than `WouldBlock`, so the
/// engine echoes the localised OS text — the text is localised, the code is not.
const WINDOWS_LOCK_VIOLATION_CODE: &str = "(os error 33)";

/// Whether an error is the transient open-time store lock from
/// [turso_core](https://github.com/tursodatabase/turso).
///
/// [`store::Database::open`] takes a whole-file fcntl `F_SETLK` `F_WRLCK` record lock on the files
/// it opens read-write — main and `-wal` (wal_guard's lock rule) — which `busy_timeout` does
/// **not** cover; that governs per-statement waits only. Both halves of the conjunction are
/// load-bearing: the step alone would retry uncontended failures, the `WouldBlock` wording alone
/// would never match on Windows, and only `db::store_lock_check` witnesses the Unix half.
/// `Busy("database is locked")` and table-level locks are never this.
fn is_open_time_lock_error(err: &turso::Error) -> bool {
    let turso::Error::Error(msg) = err else {
        return false;
    };
    msg.contains(LOCK_STEP_PREFIX)
        && (msg.contains(LOCK_CONTENTION_MARKER) || msg.contains(WINDOWS_LOCK_VIOLATION_CODE))
}

pub(crate) fn is_store_lock_error(e: &anyhow::Error) -> bool {
    e.chain().any(|cause| {
        cause
            .downcast_ref::<turso::Error>()
            .is_some_and(is_open_time_lock_error)
    })
}

/// True when `e` or any cause beneath it is a store (Turso) failure — the database itself could not
/// serve the operation, as opposed to a verdict about the data.
pub(crate) fn is_store_error(e: &anyhow::Error) -> bool {
    e.chain()
        .any(|cause| cause.downcast_ref::<turso::Error>().is_some())
}

/// True when the engine reported a stale snapshot (`BusySnapshot`) that must be rolled back and
/// retried.
pub(crate) fn is_busy_snapshot_error(err: &turso::Error) -> bool {
    matches!(err, turso::Error::BusySnapshot(_))
}

/// True when `e` or any cause beneath it is the engine's stale-snapshot conflict
/// ([`turso::Error::BusySnapshot`]): a concurrent WAL checkpoint invalidated the transaction's
/// snapshot, and the engine leaves the transaction open.
pub(crate) fn is_busy_snapshot(e: &anyhow::Error) -> bool {
    e.chain().any(|cause| {
        cause
            .downcast_ref::<turso::Error>()
            .is_some_and(is_busy_snapshot_error)
    })
}

/// A store that exists but is not positively recognised as usable: the service refuses to start and
/// leaves its files exactly as they are — nothing created, modified, renamed or deleted, no schema,
/// migration or admin account built.
#[derive(Debug)]
pub(crate) struct StoreRefusal {
    pub store: &'static str,
    pub db_path: std::path::PathBuf,
    pub reason: String,
    /// True when the refusal is an environment condition (unreadable file, resource exhaustion,
    /// permissions), recorded as environment-caused, never as damage.
    pub environment: bool,
}

impl StoreRefusal {
    #[must_use]
    pub(crate) fn new(store: &'static str, db_path: &Path, reason: impl Into<String>) -> Self {
        Self {
            store,
            db_path: db_path.to_path_buf(),
            reason: reason.into(),
            environment: false,
        }
    }

    #[must_use]
    pub(crate) fn with_environment(mut self, environment: bool) -> Self {
        self.environment = environment;
        self
    }
}

impl std::fmt::Display for StoreRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "refusing to start: store '{}' is not usable — {}",
            self.store, self.reason
        )
    }
}

impl std::error::Error for StoreRefusal {}

/// Retries `attempt` only for the transient open-time store lock ([`is_open_time_lock_error`] is
/// the sole test): a previous process holds the locks briefly during a self-update restart, and a
/// bounded retry absorbs that race without masking any other failure. `attempts` counts retries
/// *after* the first try.
async fn with_open_lock_retry<T, F, Fut>(
    attempts: usize,
    delay: Duration,
    mut attempt: F,
) -> Result<T, turso::Error>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T, turso::Error>>,
{
    let mut remaining = attempts;
    loop {
        match attempt().await {
            Ok(value) => return Ok(value),
            Err(err) if is_open_time_lock_error(&err) => {
                warn!(
                    attempt = attempts - remaining + 1,
                    total_attempts = attempts + 1,
                    error = ?err,
                    "database open blocked by another process (open-time store lock)"
                );
                if remaining == 0 {
                    return Err(err);
                }
                tokio::time::sleep(delay).await;
                remaining -= 1;
            }
            Err(err) => return Err(err),
        }
    }
}

enum Place {
    Read,
    Writer,
}

impl Connection {
    pub async fn open(path: &Path) -> anyhow::Result<Self> {
        let path_str = path
            .to_str()
            .with_context(|| format!("database path must be UTF-8: {}", path.display()))?;
        // The store handle comes from the connection layer, which opens with the string form of
        // EXPERIMENTAL_FEATURES (see `experimental_database_opts`).
        let (attempts, delay) = open_lock_retry_policy();
        let db = with_open_lock_retry(attempts, delay, || async {
            store::Database::open(path_str).await
        })
        .await
        .context("failed to open local database")?;
        let db = Arc::new(db);
        let conn = db.connect()?;
        conn.busy_timeout();
        // In-memory temp storage: every intermediate query structure stays in RAM. turso_core's
        // tempdir creation has no parent-creation and no fallback and resolves through $TMPDIR,
        // which the instance pins to its private root, so a missing root fails every eager-temp
        // statement. An engine that rejects the PRAGMA fails this open loudly rather than
        // regressing to disk-backed temp.
        conn.execute("PRAGMA temp_store = MEMORY;", ())
            .await
            .context("failed to set in-memory temp storage (PRAGMA temp_store = MEMORY)")?;
        Ok(Self {
            conn: Arc::new(tokio::sync::Mutex::new(conn)),
            has_dangling_tx: Arc::new(AtomicBool::new(false)),
            tx_task: Arc::new(std::sync::Mutex::new(None)),
            db_path: Arc::from(path),
            // Every connection of this store is made from this one open store — never a second open
            // of its file (wal_guard's rule).
            db: Arc::clone(&db),
            readers: Arc::new(ReaderPool::new(db)),
        })
    }

    #[must_use]
    pub fn db_path(&self) -> &std::path::Path {
        &self.db_path
    }

    pub(crate) async fn maintenance(&self) -> anyhow::Result<Maintenance> {
        let conn = read_only_connection(&self.db, "the store's maintenance connection")
            .await
            .map_err(anyhow::Error::msg)?;
        Ok(Maintenance {
            conn: Arc::new(conn),
            db_path: Arc::clone(&self.db_path),
        })
    }

    /// Let this store's connections serve reads: called once the store is final — after anything
    /// that can replace or rebuild its file — and never for a store a reader must not be made from
    /// (the log store has no reader pool). Later maintenance that rebuilds a schema object takes
    /// the readers out of service itself ([`Self::quiet_readers`]).
    fn enable_readers(&self) {
        self.readers.enable();
    }

    /// Take the readers out of service for work that must not run while one is in use (a schema
    /// object dropped and recreated under a reader's snapshot), returning `None` when they did not
    /// fall idle within [`READERS_IDLE_WAIT`] so the caller leaves that work for a later round.
    /// While the guard is held reads go through the writing connection. Dropping it puts them back,
    /// unless the store released them for good ([`Self::release_readers`]).
    async fn quiet_readers(&self) -> Option<QuietReaders> {
        self.readers.quiet().await
    }

    /// Release the readers for good before the exit round's checkpoint runs on the writing
    /// connection, which is never dropped: this keeps a reader from holding a reading position when
    /// that checkpoint truncates the WAL. A reader that misses [`READERS_IDLE_WAIT`] is left to the
    /// runtime, and the checkpoint answers "blocked" — expected, not a failure.
    pub(crate) async fn release_readers(&self) {
        self.readers.release().await;
    }

    async fn lock_and_cleanup(&self) -> tokio::sync::MutexGuard<'_, store::Connection> {
        Self::lock_and_cleanup_owned(&self.conn, &self.has_dangling_tx, &self.tx_task).await
    }

    /// Owned-handle variant of [`Self::lock_and_cleanup`] for [`Self::run_detached`].
    ///
    /// A transaction left open MUST be rolled back before the connection is reused: the engine
    /// keeps its written pages in that connection's page cache, and a WAL checkpoint refuses to
    /// clear a cache with dirty pages (`Failed to clear page cache: Dirty { pgno: … }`), after
    /// which every later write fails. Both sources are covered: the deferred arm
    /// ([`TxGuard::drop`], [`Self::begin_tx`]) and the connection's autocommit state. A failed
    /// rollback keeps the arm set so the next access retries; `tx_task` is cleared whenever
    /// nothing is left open.
    async fn lock_and_cleanup_owned<'a>(
        conn: &'a tokio::sync::Mutex<store::Connection>,
        has_dangling_tx: &'a AtomicBool,
        tx_task: &'a std::sync::Mutex<Option<tokio::task::Id>>,
    ) -> tokio::sync::MutexGuard<'a, store::Connection> {
        let guard = conn.lock().await;
        let armed = has_dangling_tx.swap(false, Ordering::SeqCst);
        // The engine's autocommit state decides: `true` means nothing is open, so a stale arm is
        // only cleared — a doomed ROLLBACK would keep the arm set for every later access. The same
        // rule the `query_only` reset in `query_readonly` uses.
        if guard.is_autocommit() {
            *tx_task.lock().unwrap_poison() = None;
        } else {
            match guard.execute("ROLLBACK", ()).await {
                Ok(_) => {
                    *tx_task.lock().unwrap_poison() = None;
                    tracing::warn!(
                        armed,
                        "rolled back a transaction left open on the writing connection"
                    );
                }
                Err(e) => {
                    // Keep the arm: one failed rollback must not lose the orphan.
                    has_dangling_tx.store(true, Ordering::SeqCst);
                    tracing::warn!(
                        error = %e,
                        armed,
                        "failed to roll back a transaction left open on the writing connection — \
                         the next access retries it"
                    );
                }
            }
        }
        guard
    }

    /// Drive a statement op to completion in a DETACHED task even if the caller's future is dropped
    /// mid-await: a dropped caller abandons only the RESULT.
    ///
    /// Mandatory: dropping a future mid-statement leaves the pager state inconsistent — a
    /// cache-published page whose read never completes makes every later read of it wait on a yield
    /// nothing will wake (turso's yields assume a fiber scheduler), hanging every later op.
    async fn run_detached<T, F>(&self, op: F) -> turso::Result<T>
    where
        T: Send + 'static,
        F: for<'a> FnOnce(
                &'a store::Connection,
            ) -> std::pin::Pin<
                Box<dyn std::future::Future<Output = turso::Result<T>> + Send + 'a>,
            > + Send
            + 'static,
    {
        self.run_detached_capturing(op, None).await
    }

    /// [`Self::run_detached`] with a cause sink armed for the op's own polls (see
    /// [`checkpoint_cause`]), so the captured reason belongs to this call alone.
    async fn run_detached_capturing<T, F>(
        &self,
        op: F,
        cause: Option<&checkpoint_cause::CauseSink>,
    ) -> turso::Result<T>
    where
        T: Send + 'static,
        F: for<'a> FnOnce(
                &'a store::Connection,
            ) -> std::pin::Pin<
                Box<dyn std::future::Future<Output = turso::Result<T>> + Send + 'a>,
            > + Send
            + 'static,
    {
        let conn = self.conn.clone();
        let dangling = self.has_dangling_tx.clone();
        let tx_task = self.tx_task.clone();
        let task = async move {
            let guard = Self::lock_and_cleanup_owned(&conn, &dangling, &tx_task).await;
            op(&guard).await
        };
        spawn_detached(task, cause.cloned()).await
    }

    /// Upsert one row: `update_sql` runs first, and when it matched no row `insert_sql` creates
    /// one.
    ///
    /// `insert_sql` must be `INSERT ... ON CONFLICT ... DO NOTHING`, so a row created by another
    /// writer in between is not an error; it then reports zero rows and the update runs once more —
    /// hence `update_params` is a closure. For an atomic pair use [`TxGuard::upsert_row`], never
    /// this.
    ///
    /// The engine's own upsert form is unusable under change capture
    /// (`PRAGMA capture_data_changes_conn`): its `DO UPDATE` branch aborts with a record-decode
    /// error, and the precise condition is not isolated. A caller wrapping this error must render
    /// the whole `anyhow` chain (`?e`, `{:#}`) — `%e` hides it.
    pub async fn upsert_row<U, I>(
        &self,
        update_sql: &str,
        update_params: impl Fn() -> U,
        insert_sql: &str,
        insert_params: I,
    ) -> turso::Result<()>
    where
        U: IntoParams + Send + 'static,
        I: IntoParams + Send + 'static,
    {
        if self.execute(update_sql, update_params()).await? > 0 {
            return Ok(());
        }
        if self.execute(insert_sql, insert_params).await? == 0 {
            self.execute(update_sql, update_params()).await?;
        }
        Ok(())
    }

    pub async fn execute(
        &self,
        sql: &str,
        params: impl IntoParams + Send + 'static,
    ) -> turso::Result<u64> {
        let sql = sql.to_owned();
        self.run_detached(move |conn| Box::pin(async move { conn.execute(&sql, params).await }))
            .await
    }

    /// Execute a write through the engine's prepared-statement cache (turso re-parses SQL per
    /// call); see [`Self::query_cached`] for the cache contract.
    pub async fn execute_cached(
        &self,
        sql: &str,
        params: impl IntoParams + Send + 'static,
    ) -> turso::Result<u64> {
        let sql = sql.to_owned();
        self.run_detached(move |conn| {
            Box::pin(async move {
                let mut stmt = conn.prepare_cached(&sql)?;
                stmt.execute(params).await
            })
        })
        .await
    }

    pub async fn execute_batch(&self, sql: &str) -> turso::Result<()> {
        let sql = sql.to_owned();
        self.run_detached(move |conn| Box::pin(async move { conn.execute_batch(&sql).await }))
            .await
    }

    /// Execute a **change** that reads its own result back — an `INSERT` or `UPDATE ... RETURNING`
    /// — which settles a read-then-act sequence in one statement; the engine's `execute` discards
    /// rows. A change through [`Self::query`] is a bug (a reader refuses it loudly), while a read
    /// through this one takes the writing connection. Prepared per call;
    /// [`Self::execute_rows_cached`] is for invariant SQL text.
    pub async fn execute_rows(
        &self,
        sql: &str,
        params: impl IntoParams + Send + 'static,
    ) -> turso::Result<Vec<Row>> {
        self.query_at(Place::Writer, sql, params).await
    }

    pub async fn execute_rows_cached(
        &self,
        sql: &str,
        params: impl IntoParams + Send + 'static,
    ) -> turso::Result<Vec<Row>> {
        self.query_cached_at(Place::Writer, sql, params).await
    }

    /// Execute a **change** that reads its own result back and must produce exactly one row —
    /// [`Self::execute_rows`] with [`Self::query_row`]'s no-row semantics.
    pub async fn execute_one<T, E>(
        &self,
        sql: &str,
        params: impl IntoParams + Send + 'static,
        map: impl FnOnce(&Row) -> std::result::Result<T, E> + Send + 'static,
    ) -> turso::Result<T>
    where
        T: Send + 'static,
        E: std::fmt::Display + Send + Sync + 'static,
    {
        self.query_row_at(Place::Writer, sql, params, map).await
    }

    /// Execute a **change** that reads its own result back and may produce no row —
    /// [`Self::execute_one`] with [`Self::query_optional`]'s `Ok(None)` semantics.
    pub async fn execute_optional<T, E>(
        &self,
        sql: &str,
        params: impl IntoParams + Send + 'static,
        map: impl FnOnce(&Row) -> std::result::Result<T, E> + Send + 'static,
    ) -> anyhow::Result<Option<T>>
    where
        T: Send + 'static,
        E: std::fmt::Display + Send + Sync + 'static,
    {
        optional_row(self.execute_one(sql, params, map).await)
    }

    /// Begin a transaction; the guard keeps the writing connection locked until it ends.
    pub async fn begin_tx(&self) -> turso::Result<TxGuard<'_>> {
        let conn = self.lock_and_cleanup().await;
        // Arm the flag BEFORE `BEGIN` is awaited: this statement runs in the caller's future, so an
        // error, a dropped future or a panic would otherwise leave a transaction unarmed.
        self.has_dangling_tx.store(true, Ordering::SeqCst);
        conn.execute("BEGIN", ()).await?;
        // No await separates the successful `BEGIN` from this store, so nothing before it can
        // record a task as the holder. Set until the guard clears it: this task's reads are refused
        // while the transaction is open instead of being served by a reader behind its back.
        *self.tx_task.lock().unwrap_poison() = tokio::task::try_id();
        self.has_dangling_tx.store(false, Ordering::SeqCst);
        Ok(TxGuard {
            conn,
            has_dangling_tx: Some(self.has_dangling_tx.clone()),
            tx_task: Some(self.tx_task.clone()),
        })
    }

    pub async fn query(
        &self,
        sql: &str,
        params: impl IntoParams + Send + 'static,
    ) -> turso::Result<Vec<Row>> {
        self.query_at(Place::Read, sql, params).await
    }

    async fn query_at(
        &self,
        place: Place,
        sql: &str,
        params: impl IntoParams + Send + 'static,
    ) -> turso::Result<Vec<Row>> {
        let owned = sql.to_owned();
        self.run_at(place, sql, move |conn| {
            Box::pin(async move { Self::query_impl(conn, &owned, params).await })
        })
        .await
    }

    /// Run an op on the connection `place` names: [`Self::run_read`] or the writing connection.
    /// Everything else — detached task, panic propagation, cancelled-task handling — is shared, so
    /// the two cannot drift. `sql` is the statement as written: the read entry needs it for its
    /// guard ([`reader_refusal`]), the writing connection does not look at it.
    async fn run_at<T, F>(&self, place: Place, sql: &str, op: F) -> turso::Result<T>
    where
        T: Send + 'static,
        F: for<'a> FnOnce(
                &'a store::Connection,
            ) -> std::pin::Pin<
                Box<dyn std::future::Future<Output = turso::Result<T>> + Send + 'a>,
            > + Send
            + 'static,
    {
        match place {
            Place::Read => self.run_read(sql, op).await,
            Place::Writer => self.run_detached(op).await,
        }
    }

    /// Run a read on whichever connection serves reads: a reader when one is free, else the writing
    /// connection — no readers, none creatable, or out of service. The fallback is deliberate,
    /// readers being a latency optimisation and never a new failure mode. A read from the task
    /// holding the open transaction is refused ([`TRANSACTION_READ_REFUSAL`]).
    async fn run_read<T, F>(&self, sql: &str, op: F) -> turso::Result<T>
    where
        T: Send + 'static,
        F: for<'a> FnOnce(
                &'a store::Connection,
            ) -> std::pin::Pin<
                Box<dyn std::future::Future<Output = turso::Result<T>> + Send + 'a>,
            > + Send
            + 'static,
    {
        self.refuse_transaction_read()?;
        if let Some(lease) = self.readers.lease().await {
            return lease.run(sql, op).await;
        }
        self.run_detached(op).await
    }

    /// Refuse a read issued by the task holding the open transaction: that is the transaction's own
    /// work and must be read through its [`TxGuard`], its uncommitted writes being visible only
    /// there. A read from a task it *spawned* is served as an unrelated read (committed state
    /// only).
    fn refuse_transaction_read(&self) -> turso::Result<()> {
        // `try_id`: a caller outside a task (`block_on` — the debug CLI, a test body) has no id,
        // and its reads are not the transaction's own work.
        let holder = *self.tx_task.lock().unwrap_poison();
        if holder.is_some() && holder == tokio::task::try_id() {
            return Err(turso::Error::Error(TRANSACTION_READ_REFUSAL.to_string()));
        }
        Ok(())
    }

    /// Execute a read-only query with engine-level write enforcement.
    ///
    /// On a reader that is its own `PRAGMA query_only = 1`, held for life. On the writing
    /// connection the pragma is set and reset under one hold of the mutex, panic-guarded; a panic
    /// there or a failed rollback flags `has_dangling_tx` so the next access retries. Either way
    /// the connection keeps `query_only=1` — loud, never auto-recovered.
    ///
    /// The result is bounded to `row_limit` rows (exactly `row_limit` is NOT truncated). Forms are
    /// refused identically on either connection ([`reader_refusal`]).
    pub(crate) async fn query_readonly(
        &self,
        sql: &str,
        params: impl IntoParams + Send + 'static,
        row_limit: usize,
    ) -> turso::Result<ReadonlyRows> {
        self.refuse_transaction_read()?;
        // Checked before the path is chosen, so a refused statement is refused at once; the reader
        // entry applies the same guard for reads not coming through here ([`ReaderLease::run`]).
        if let Some(refusal) = reader_refusal(sql) {
            return Err(turso::Error::Error(refusal));
        }
        if let Some(lease) = self.readers.lease().await {
            let owned = sql.to_owned();
            return lease
                .run(sql, move |conn| {
                    Box::pin(
                        async move { run_readonly_query(conn, &owned, params, row_limit).await },
                    )
                })
                .await;
        }
        let owned = sql.to_owned();
        let dangling = self.has_dangling_tx.clone();
        self.run_detached(move |conn| {
            Box::pin(async move {
                conn.execute("PRAGMA query_only = 1;", ()).await?;
                let result =
                    AssertUnwindSafe(run_readonly_query(conn, &owned, params, row_limit))
                        .catch_unwind()
                        .await;
                // Always restore the writing connection (query_only off, autocommit) so writes are
                // never left disabled: the reset first, then a transaction-control statement a raw
                // IPC client could send — an open transaction here would poison later writes.
                // Panic-guarded: an engine panic must not unwind leaving query_only=1.
                let (reset, tx_reset) = match AssertUnwindSafe(async {
                    let reset = conn.execute("PRAGMA query_only = 0;", ()).await;
                    let tx_reset = if conn.is_autocommit() {
                        Ok(())
                    } else {
                        conn.execute("ROLLBACK;", ()).await.map(|_| ())
                    };
                    (reset, tx_reset)
                })
                .catch_unwind()
                .await
                {
                    Ok(ok) => ok,
                    Err(payload) => {
                        // The reset panicked: connection state unknown. Flag it so the next
                        // `lock_and_cleanup` attempts a rollback, and surface the error rather than
                        // leaving writes silently blocked.
                        dangling.store(true, Ordering::SeqCst);
                        return Err(turso::Error::Error(format!(
                            "the database engine panicked while resetting the read-only query state: {}",
                            crate::util::panic_message(&*payload)
                        )));
                    }
                };
                if let Err(e) = &reset {
                    tracing::error!(
                        error = %e,
                        "query_readonly: failed to reset PRAGMA query_only on the writing \
                         connection — instance writes may be left disabled"
                    );
                }
                if let Err(e) = &tx_reset {
                    // Flag the leaked transaction so the next `lock_and_cleanup` retries the
                    // rollback before an instance write reuses the connection.
                    dangling.store(true, Ordering::SeqCst);
                    tracing::error!(
                        error = %e,
                        "query_readonly: failed to roll back a leaked transaction — instance writes \
                         may be left disabled on the writing connection"
                    );
                }
                reset?;
                tx_reset?;
                match result {
                    Ok(Ok(rows)) => Ok(rows),
                    Ok(Err(e)) => Err(e),
                    Err(payload) => Err(turso::Error::Error(format!(
                        "the database engine panicked while executing the query: {}",
                        crate::util::panic_message(&*payload)
                    ))),
                }
            })
        })
        .await
    }

    async fn query_impl(
        conn: &store::Connection,
        sql: &str,
        params: impl IntoParams + Send + 'static,
    ) -> turso::Result<Vec<Row>> {
        let rows = conn.query(sql, params)?;
        drain_rows(rows).await
    }

    /// Execute a read-only query, mapping each row: a `Vec` of results, so callers handle per-row
    /// errors individually. Operates on an already-locked connection.
    pub async fn query_map<T, E>(
        &self,
        sql: &str,
        params: impl IntoParams + Send + 'static,
        map: impl FnMut(&Row) -> std::result::Result<T, E> + Send + 'static,
    ) -> turso::Result<Vec<turso::Result<T>>>
    where
        T: Send + 'static,
        E: std::fmt::Display + Send + Sync + 'static,
    {
        let rows = self.query(sql, params).await?;
        Ok(map_rows(&rows, map))
    }

    /// Map every row, failing on the first per-row error (unlike [`Self::query_map`], which returns
    /// per-row results).
    pub async fn query_map_strict<T, E>(
        &self,
        sql: &str,
        params: impl IntoParams + Send + 'static,
        map: impl FnMut(&Row) -> std::result::Result<T, E> + Send + 'static,
    ) -> anyhow::Result<Vec<T>>
    where
        T: Send + 'static,
        E: std::fmt::Display + Send + Sync + 'static,
    {
        strict_collect(self.query_map(sql, params, map).await?)
    }

    pub async fn query_row<T, E>(
        &self,
        sql: &str,
        params: impl IntoParams + Send + 'static,
        map: impl FnOnce(&Row) -> std::result::Result<T, E> + Send + 'static,
    ) -> turso::Result<T>
    where
        T: Send + 'static,
        E: std::fmt::Display + Send + Sync + 'static,
    {
        self.query_row_at(Place::Read, sql, params, map).await
    }

    async fn query_row_at<T, E>(
        &self,
        place: Place,
        sql: &str,
        params: impl IntoParams + Send + 'static,
        map: impl FnOnce(&Row) -> std::result::Result<T, E> + Send + 'static,
    ) -> turso::Result<T>
    where
        T: Send + 'static,
        E: std::fmt::Display + Send + Sync + 'static,
    {
        let owned = sql.to_owned();
        self.run_at(place, sql, move |conn| {
            Box::pin(async move { Self::query_row_impl(conn, &owned, params, map).await })
        })
        .await
    }

    /// Execute a query that returns zero or one row: `Ok(None)` when nothing matched (folded by
    /// [`optional_row`]), `Err` otherwise.
    pub async fn query_optional<T, E>(
        &self,
        sql: &str,
        params: impl IntoParams + Send + 'static,
        map: impl FnOnce(&Row) -> std::result::Result<T, E> + Send + 'static,
    ) -> anyhow::Result<Option<T>>
    where
        T: Send + 'static,
        E: std::fmt::Display + Send + Sync + 'static,
    {
        optional_row(self.query_row(sql, params, map).await)
    }

    /// Core row-mapping logic shared by [`Connection::query_row`], [`Connection::execute_one`] and
    /// [`TxGuard::execute_one`], on an already-locked connection;
    /// [`turso::Error::QueryReturnedNoRows`] when nothing matches.
    async fn query_row_impl<T, E>(
        conn: &store::Connection,
        sql: &str,
        params: impl IntoParams + Send + 'static,
        map: impl FnOnce(&Row) -> std::result::Result<T, E> + Send + 'static,
    ) -> turso::Result<T>
    where
        T: Send + 'static,
        E: std::fmt::Display + Send + Sync + 'static,
    {
        let rows = conn.query(sql, params)?;
        map_first_row(rows, map).await
    }

    /// Read all matching rows through the prepared-statement cache.
    ///
    /// # Cache contract
    ///
    /// Only SQL whose full text is invariant across calls may be routed here. turso caches compiled
    /// programs per connection keyed by the exact text and never evicts them, so per-call-composed
    /// fragments (dynamic IN-lists, interpolated limits, user SQL) keep the plain prepare-per-call
    /// path.
    pub async fn query_cached(
        &self,
        sql: &str,
        params: impl IntoParams + Send + 'static,
    ) -> turso::Result<Vec<Row>> {
        self.query_cached_at(Place::Read, sql, params).await
    }

    async fn query_cached_at(
        &self,
        place: Place,
        sql: &str,
        params: impl IntoParams + Send + 'static,
    ) -> turso::Result<Vec<Row>> {
        let owned = sql.to_owned();
        self.run_at(place, sql, move |conn| {
            Box::pin(async move { Self::query_cached_impl(conn, &owned, params).await })
        })
        .await
    }

    async fn query_cached_impl(
        conn: &store::Connection,
        sql: &str,
        params: impl IntoParams + Send + 'static,
    ) -> turso::Result<Vec<Row>> {
        let mut stmt = conn.prepare_cached(sql)?;
        let rows = stmt.query(params)?;
        drain_rows(rows).await
    }

    pub async fn query_map_strict_cached<T, E>(
        &self,
        sql: &str,
        params: impl IntoParams + Send + 'static,
        map: impl FnMut(&Row) -> std::result::Result<T, E> + Send + 'static,
    ) -> anyhow::Result<Vec<T>>
    where
        T: Send + 'static,
        E: std::fmt::Display + Send + Sync + 'static,
    {
        let rows = self.query_cached(sql, params).await?;
        strict_collect(map_rows(&rows, map))
    }

    async fn query_row_cached<T, E>(
        &self,
        sql: &str,
        params: impl IntoParams + Send + 'static,
        map: impl FnOnce(&Row) -> std::result::Result<T, E> + Send + 'static,
    ) -> turso::Result<T>
    where
        T: Send + 'static,
        E: std::fmt::Display + Send + Sync + 'static,
    {
        let owned = sql.to_owned();
        self.run_at(Place::Read, sql, move |conn| {
            Box::pin(async move {
                let mut stmt = conn.prepare_cached(&owned)?;
                map_first_row(stmt.query(params)?, map).await
            })
        })
        .await
    }

    pub async fn query_optional_cached<T, E>(
        &self,
        sql: &str,
        params: impl IntoParams + Send + 'static,
        map: impl FnOnce(&Row) -> std::result::Result<T, E> + Send + 'static,
    ) -> anyhow::Result<Option<T>>
    where
        T: Send + 'static,
        E: std::fmt::Display + Send + Sync + 'static,
    {
        optional_row(self.query_row_cached(sql, params, map).await)
    }

    /// Force a WAL checkpoint with TRUNCATE mode — the raw, UNGATED engine call. Folds the WAL into
    /// the main file for a clean handoff before a hard exit; committed data is already durable. On
    /// a non-WAL database it is a no-op (the row reports `log == checkpointed == -1`).
    ///
    /// A partial checkpoint shows as `log > checkpointed`; an attempt the engine could not run
    /// returns an error carrying the captured reason. A reclaiming checkpoint must pass
    /// [`crate::db::shrink_gate::shrink_allowed`] first.
    pub(crate) async fn checkpoint_ungated(&self) -> anyhow::Result<CheckpointOutcome> {
        self.run_checkpoint(CheckpointMode::Truncate).await
    }

    async fn run_checkpoint(&self, mode: CheckpointMode) -> anyhow::Result<CheckpointOutcome> {
        // Upkeep on the writing connection, never on a reader: the periodic round issues its own
        // through [`Maintenance`], and both share this body via [`wal_checkpoint`].
        wal_checkpoint(mode, |sql, cause| async move {
            self.upkeep().query_with_cause(&sql, (), Some(&cause)).await
        })
        .await
    }

    /// Run PRAGMA quick_check: b-tree structure, NOT NULL and CHECK constraints, index cardinality.
    /// `Ok(())` or the first corruption message.
    ///
    /// Read-only but a full b-tree scan, so its cost scales with the store: it is upkeep, run on
    /// whichever of the store's own connections ([`OwnConnection`]), never on a reader.
    pub async fn quick_check(&self) -> anyhow::Result<()> {
        if let Some(problem) = self.quick_check_problems().await?.into_iter().next() {
            anyhow::bail!("Database integrity check failed: {problem}");
        }
        Ok(())
    }
}

/// The reads the store issues to itself: CDC, the compaction, the search-index repair and its
/// probes, the pre-shrink probe. They judge or maintain the store rather than serve a caller, and
/// must not run against a reader's reading position; the periodic round's compaction and
/// verification run on [`Maintenance`] instead. Upkeep is **not** atomic with the change that
/// follows it.
#[derive(Clone, Copy)]
pub(crate) struct Upkeep<'a>(&'a Connection);

impl Connection {
    #[must_use]
    pub(crate) fn upkeep(&self) -> Upkeep<'_> {
        Upkeep(self)
    }
}

impl Upkeep<'_> {
    pub(crate) async fn query(
        &self,
        sql: &str,
        params: impl IntoParams + Send + 'static,
    ) -> turso::Result<Vec<Row>> {
        self.0.query_at(Place::Writer, sql, params).await
    }

    /// [`Self::query`] cached (see [`Connection::query_cached`] for the contract).
    pub(crate) async fn query_cached(
        &self,
        sql: &str,
        params: impl IntoParams + Send + 'static,
    ) -> turso::Result<Vec<Row>> {
        self.0.query_cached_at(Place::Writer, sql, params).await
    }

    async fn query_optional<T, E>(
        &self,
        sql: &str,
        params: impl IntoParams + Send + 'static,
        map: impl FnOnce(&Row) -> std::result::Result<T, E> + Send + 'static,
    ) -> anyhow::Result<Option<T>>
    where
        T: Send + 'static,
        E: std::fmt::Display + Send + Sync + 'static,
    {
        optional_row(self.query_row(sql, params, map).await)
    }

    async fn query_row<T, E>(
        &self,
        sql: &str,
        params: impl IntoParams + Send + 'static,
        map: impl FnOnce(&Row) -> std::result::Result<T, E> + Send + 'static,
    ) -> turso::Result<T>
    where
        T: Send + 'static,
        E: std::fmt::Display + Send + Sync + 'static,
    {
        self.0.query_row_at(Place::Writer, sql, params, map).await
    }

    async fn query_map<T, E>(
        &self,
        sql: &str,
        params: impl IntoParams + Send + 'static,
        map: impl FnMut(&Row) -> std::result::Result<T, E> + Send + 'static,
    ) -> turso::Result<Vec<turso::Result<T>>>
    where
        T: Send + 'static,
        E: std::fmt::Display + Send + Sync + 'static,
    {
        let rows = self.query(sql, params).await?;
        Ok(map_rows(&rows, map))
    }

    /// [`Self::query`] with an optional cause sink (see [`checkpoint_cause`]) — the checkpoint's
    /// failure row cannot carry the engine's reason.
    async fn query_with_cause(
        &self,
        sql: &str,
        params: impl IntoParams + Send + 'static,
        cause: Option<&checkpoint_cause::CauseSink>,
    ) -> turso::Result<Vec<Row>> {
        let sql = sql.to_owned();
        self.0
            .run_detached_capturing(
                move |conn| {
                    Box::pin(async move { Connection::query_impl(conn, &sql, params).await })
                },
                cause,
            )
            .await
    }
}

/// The store's maintenance connection — a second connection of the store this handle has open
/// (never a second open of its file) for upkeep that judges or compacts it without making ordinary
/// work wait: the periodic round's checkpoint and integrity verification.
///
/// Made for the round that uses it and dropped when it ends, and `query_only` for its whole life,
/// which keeps "only the writing connection may change the store" structural. Its three statements
/// are unaffected: `PRAGMA page_count`, the compaction (`PRAGMA wal_checkpoint`, which writes no
/// new logical content but does write the database file) and `PRAGMA quick_check`.
pub(crate) struct Maintenance {
    conn: Arc<store::Connection>,
    db_path: Arc<Path>,
}

impl Maintenance {
    /// Run one statement the store issues to itself on this connection: a DETACHED task, exactly as
    /// [`Connection::run_detached`] runs the writing connection's. The connection is this round's
    /// alone and carries no transaction to clean up, so the run needs neither a lock nor the
    /// dangling-transaction step.
    async fn run_statement(
        &self,
        sql: String,
        cause: Option<checkpoint_cause::CauseSink>,
    ) -> turso::Result<Vec<Row>> {
        let conn = Arc::clone(&self.conn);
        spawn_detached(
            async move { Connection::query_impl(&conn, &sql, ()).await },
            cause,
        )
        .await
    }
}

/// A connection the store itself owns — the writing one or [`Maintenance`] — so one body serves the
/// exit round and the periodic round. A reader is deliberately not one of these: its snapshot could
/// lag the frames the very next statement tries to fold. The `Send + Sync` supertrait and the `+
/// Send` futures follow from the connection being shared across a round's spawned awaits.
pub(crate) trait OwnConnection: Send + Sync {
    fn own_query(&self, sql: &str) -> impl Future<Output = turso::Result<Vec<Row>>> + Send;

    fn checkpoint(
        &self,
        truncate: bool,
    ) -> impl Future<Output = anyhow::Result<CheckpointOutcome>> + Send;

    fn db_path(&self) -> &Path;

    /// `PRAGMA quick_check`'s problem rows. The class-B repair needs the full list: an
    /// overflow-aliasing row anywhere vetoes the REINDEX even when an earlier row names a desync.
    fn quick_check_problems(&self) -> impl Future<Output = anyhow::Result<Vec<String>>> + Send {
        async move {
            let rows = self
                .own_query("PRAGMA quick_check;")
                .await
                .context("Failed to execute PRAGMA quick_check")?;
            scan_integrity_rows(&rows)
        }
    }
}

impl OwnConnection for Connection {
    async fn own_query(&self, sql: &str) -> turso::Result<Vec<Row>> {
        self.upkeep().query(sql, ()).await
    }

    async fn checkpoint(&self, truncate: bool) -> anyhow::Result<CheckpointOutcome> {
        self.run_checkpoint(CheckpointMode::from_truncate(truncate))
            .await
    }

    fn db_path(&self) -> &Path {
        self.db_path()
    }
}

impl OwnConnection for Maintenance {
    async fn own_query(&self, sql: &str) -> turso::Result<Vec<Row>> {
        self.run_statement(sql.to_owned(), None).await
    }

    async fn checkpoint(&self, truncate: bool) -> anyhow::Result<CheckpointOutcome> {
        wal_checkpoint(CheckpointMode::from_truncate(truncate), |sql, cause| {
            self.run_statement(sql, Some(cause))
        })
        .await
    }

    fn db_path(&self) -> &Path {
        &self.db_path
    }
}

/// How many reader connections one store keeps.
///
/// The floor is two: one slow read, or one whose caller gave up, must never by itself make the next
/// read wait. The engine settles the ceiling by giving a reader the highest read mark at or below
/// its snapshot rather than one position per reader. A reader denied a position surfaces as that
/// one read's engine error after the engine's own retry — never as a store failure. Cost per
/// reader: its own page cache (2000 pages, ~8 MiB), statement cache and blocking connect — the
/// price of reads that do not wait.
const READER_CONNECTIONS: usize = 3;

/// How long a connection waits on a lock another process holds before a busy error: the writing
/// connection and every read-only one alike.
const BUSY_TIMEOUT: Duration = Duration::from_mins(1);

/// Connect one read-only connection of the open store — a reader or [`Maintenance`] — with the
/// settings they all get: the busy timeout, in-memory temp storage and the read-only switch, set
/// before any statement is prepared and never reset. The engine's connect is blocking, so it runs
/// off the async worker pool. `what` names the connection in the failure text.
async fn read_only_connection(
    db: &store::Database,
    what: &str,
) -> Result<store::Connection, String> {
    let conn = crate::util::with_block_in_place(|| db.connect())
        .map_err(|e| format!("could not connect {what}: {e}"))?;
    conn.busy_timeout();
    conn.execute("PRAGMA temp_store = MEMORY;", ())
        .await
        .map_err(|e| format!("failed to set in-memory temp storage for {what}: {e}"))?;
    conn.execute("PRAGMA query_only = 1;", ())
        .await
        .map_err(|e| format!("failed to make {what} read-only: {e}"))?;
    Ok(conn)
}

/// A reader serves one read at a time, so they fall idle in the time a read takes; a long wait
/// means a read was abandoned, and giving up on the wait is what keeps a repair, and the exit
/// round's checkpoint, from hanging behind it.
const READERS_IDLE_WAIT: Duration = Duration::from_secs(5);

const TRANSACTION_READ_REFUSAL: &str = "a read issued while this task holds an open \
     transaction on the connection must be served by the transaction itself \
     (TxGuard::query): a reader connection cannot see what the transaction has \
     written";

/// PRAGMA names a **read-only** connection may run: the read-shaped pragmas of the inspection path,
/// shared by the reader guard ([`reader_refusal`]) and the debug validator so the two cannot drift.
/// A mutating PRAGMA is not on the list, and a bracketed or quoted name is the name inside it
/// ([`pragma_form`]).
///
/// On a reader this covers the pragmas the engine's read-only switch leaves unclassified (`PRAGMA
/// wal_checkpoint` compacts the store file, `PRAGMA journal_mode` rewrites its header).
/// `foreign_key_check` is listed because the product issues it as a read; the engine answers it
/// with no rows, so it changes nothing.
pub(crate) const READER_PRAGMAS: &[&str] = &[
    "quick_check",
    "integrity_check",
    "table_info",
    "table_xinfo",
    "index_info",
    "index_list",
    "index_xinfo",
    "foreign_key_check",
    "foreign_key_list",
    "database_list",
    "compile_options",
    "page_count",
    "freelist_count",
    "page_size",
    "encoding",
    "user_version",
    "schema_version",
    "collation_list",
    "function_list",
    "module_list",
    "pragma_list",
    "table_list",
    "stats",
];

/// The listed pragmas whose body is a **query** whatever it looks like: the names the engine routes
/// to its query path for both the call form and the `=` form. That is why `PRAGMA table_info =
/// tickets` reads rather than assigns, and why [`reader_refusal`] lets their assignment form
/// through; every other listed name takes a value as a setter only, and a reader refuses that.
const QUERY_BODY_PRAGMAS: &[&str] = &[
    "quick_check",
    "integrity_check",
    "table_info",
    "table_xinfo",
    "index_info",
    "index_xinfo",
    "index_list",
    "foreign_key_list",
    "database_list",
    "table_list",
];

/// The statement forms a reader connection refuses, as the reason to show, or `None` when the
/// statement may run.
///
/// A reader is created `PRAGMA query_only = 1` for life, so the engine refuses every write it
/// classifies at prepare time. This covers what the switch does **not**: transaction control,
/// `ATTACH`/`DETACH`, and the pragmas that write without being classified as writes.
///
/// It is an allowlist ([`READER_PRAGMAS`]) plus a bounded prefix look at the leading form and at
/// whether a pragma's body assigns to it ([`QUERY_BODY_PRAGMAS`]), not a classification pass, so it
/// refuses some reads it need not — refusing costs an error message, never a guarantee. One verdict
/// per statement, whichever connection serves it.
///
/// It prevents a change that succeeds on a reader and is never recorded: change capture runs on the
/// writing connection only, and the ticket chronicle is materialized from that record.
pub(crate) fn reader_refusal(sql: &str) -> Option<String> {
    let (keyword, rest) = leading_form(sql);
    let upper = keyword.to_ascii_uppercase();
    if matches!(
        upper.as_str(),
        "BEGIN" | "COMMIT" | "END" | "ROLLBACK" | "SAVEPOINT" | "RELEASE" | "ATTACH" | "DETACH"
    ) {
        return Some(format!(
            "refused on a read-only connection: '{upper}' can change state, and the store's \
             readers never change state"
        ));
    }
    if upper == "PRAGMA" {
        let (name, args) = pragma_form(rest);
        let lower = name.to_ascii_lowercase();
        if !READER_PRAGMAS.contains(&lower.as_str()) {
            // A name that resolved to nothing: show what was written, not an empty pragma.
            let shown = if name.is_empty() {
                rest.trim().trim_end_matches(';').trim_end()
            } else {
                name
            };
            return Some(format!(
                "refused on a read-only connection: PRAGMA '{shown}' is not one of the pragmas \
                 a reader may run"
            ));
        }
        // An assignment is the `=` as the first thing after the name: an argument (`PRAGMA
        // table_info('a=b')`) is not one, whatever it holds.
        if skip_leading(args).starts_with('=') && !QUERY_BODY_PRAGMAS.contains(&lower.as_str()) {
            return Some(format!(
                "refused on a read-only connection: PRAGMA '{name}' may be read, never assigned — \
                 a reader's own state never changes"
            ));
        }
    }
    None
}

/// The name a `PRAGMA …` statement runs and the text after it: a quoted or bracketed name
/// (`[table_info]`, `"table_info"`, `` `table_info` ``) is the name inside, which is how the engine
/// reads it and how the debug validator's tokenizer hands it over. An unterminated quoting resolves
/// to no name, and the allowlist then refuses the statement — as does the engine.
fn pragma_form(rest: &str) -> (&str, &str) {
    let rest = skip_leading(rest);
    let Some(open) = rest.chars().next().filter(|c| matches!(c, '[' | '"' | '`')) else {
        return leading_form(rest);
    };
    let close = if open == '[' { ']' } else { open };
    match rest[open.len_utf8()..].split_once(close) {
        Some((name, tail)) => (name, tail),
        None => ("", rest),
    }
}

/// Split a statement's leading form: the leading word and the rest after it, with whitespace,
/// statement separators and `--` / `/* */` comments skipped.
fn leading_form(sql: &str) -> (&str, &str) {
    let rest = skip_leading(sql);
    match rest.find(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
        Some(end) => (&rest[..end], &rest[end..]),
        None => (rest, ""),
    }
}

/// Skip what the engine's parser skips before a statement: whitespace, separators and comments. The
/// separators matter — the engine runs the statement after a leading `;`, so a guard that stopped
/// at one would be bypassed by a single character.
fn skip_leading(sql: &str) -> &str {
    let mut rest = sql;
    loop {
        rest = rest.trim_start_matches(|c: char| c.is_whitespace() || c == ';');
        if let Some(after) = rest.strip_prefix("--") {
            rest = after.split_once('\n').map_or("", |(_, tail)| tail);
        } else if let Some(after) = rest.strip_prefix("/*") {
            rest = after.split_once("*/").map_or("", |(_, tail)| tail);
        } else {
            return rest;
        }
    }
}

/// A small fixed set of read-only connections to the same open store, each serving one read at a
/// time, so reads no longer queue behind upkeep on the writing one.
///
/// Every connection comes from the already-open store ([`store::Database::connect`]): a store file
/// is never opened a second time, the engine holding a whole-file lock on it for the process's life
/// and closing ANY descriptor for that file dropping every record lock on it (see
/// [`crate::db::wal_guard`]). Each reader is read-only for life ([`reader_refusal`]) with change
/// capture never enabled on one: the record is complete exactly because no change may be committed
/// anywhere but the writing connection. Readers are created on the first read that needs one, and
/// only after [`Connection::enable_readers`], so opening a store pays nothing for readers it never
/// uses.
struct ReaderPool {
    db: Arc<store::Database>,
    inner: tokio::sync::Mutex<ReaderPoolInner>,
    freed: tokio::sync::Notify,
    /// Whether the readers are in service; reads go to the writing connection while `false` —
    /// before [`Connection::enable_readers`], while a repair holds the store quiet, and once the
    /// store is on its way down.
    in_service: tokio::sync::watch::Sender<bool>,
    /// Set by [`ReaderPool::release`], never cleared: a late [`QuietReaders`] drop must not put
    /// readers back in service during the exit sequence.
    released: AtomicBool,
}

struct ReaderPoolInner {
    idle: Vec<store::Connection>,
    state: Readers,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Readers {
    Uncreated,
    Created,
    Failed,
}

impl std::fmt::Debug for ReaderPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReaderPool")
            .field("connections", &READER_CONNECTIONS)
            .finish()
    }
}

impl ReaderPool {
    fn new(db: Arc<store::Database>) -> Self {
        Self {
            db,
            inner: tokio::sync::Mutex::new(ReaderPoolInner {
                idle: Vec::new(),
                state: Readers::Uncreated,
            }),
            freed: tokio::sync::Notify::new(),
            in_service: tokio::sync::watch::channel(false).0,
            released: AtomicBool::new(false),
        }
    }

    /// Put the readers in service. `send_replace` rather than `send`: the pool holds no receiver,
    /// and a `watch` sender refuses to send while none exists.
    fn enable(&self) {
        self.in_service.send_replace(true);
    }

    /// Hand out a reader for one read, creating them on first use, or `None` when no reader can
    /// serve it (not in service, creation failed, or they went out of service meanwhile).
    async fn lease(self: &Arc<Self>) -> Option<ReaderLease> {
        let mut in_service = self.in_service.subscribe();
        loop {
            if !*in_service.borrow() {
                return None;
            }
            {
                let mut inner = self.inner.lock().await;
                // Re-checked under the lock: the check above is stale by now, and a read past it
                // after a quiet() drained the pool would create readers and run on one.
                if !*in_service.borrow() {
                    return None;
                }
                match inner.state {
                    Readers::Created => {}
                    // Not retried: a failed creation stays failed, its reads served as before.
                    Readers::Failed => return None,
                    Readers::Uncreated => match self.create_readers().await {
                        Ok(made) => {
                            debug!(
                                connections = made.len(),
                                "reader connections created — this store's reads are served by \
                                 them from now on"
                            );
                            inner.idle = made;
                            inner.state = Readers::Created;
                        }
                        Err(reason) => {
                            error!(
                                reason,
                                "could not create the store's reader connections — reads stay \
                                 on the writing connection"
                            );
                            inner.state = Readers::Failed;
                            return None;
                        }
                    },
                }
                if let Some(conn) = inner.idle.pop() {
                    return Some(ReaderLease {
                        pool: Arc::clone(self),
                        conn,
                    });
                }
            }
            tokio::select! {
                () = self.freed.notified() => {}
                changed = in_service.changed() => {
                    if changed.is_err() || !*in_service.borrow() {
                        return None;
                    }
                }
            }
        }
    }

    /// Take the readers out of service and wait for them to fall idle, closing them so nothing they
    /// hold predates the caller's work. `None` when they did not within [`READERS_IDLE_WAIT`].
    async fn quiet(self: &Arc<Self>) -> Option<QuietReaders> {
        if !*self.in_service.borrow() || self.released.load(Ordering::SeqCst) {
            return Some(QuietReaders { pool: None });
        }
        self.in_service.send_replace(false);
        if self.drain_idle().await {
            Some(QuietReaders {
                pool: Some(Arc::clone(self)),
            })
        } else {
            // Back in service — unless the store was released meanwhile: the release is final.
            if !self.released.load(Ordering::SeqCst) {
                self.in_service.send_replace(true);
            }
            None
        }
    }

    async fn release(self: &Arc<Self>) {
        self.released.store(true, Ordering::SeqCst);
        self.in_service.send_replace(false);
        let _ = self.drain_idle().await;
    }

    /// Close the readers once every one is idle; `false` when they did not all within
    /// [`READERS_IDLE_WAIT`]. A reader still out keeps its connection until the runtime drops it.
    async fn drain_idle(&self) -> bool {
        let deadline = tokio::time::Instant::now() + READERS_IDLE_WAIT;
        loop {
            {
                let mut inner = self.inner.lock().await;
                let all_idle = match inner.state {
                    Readers::Uncreated | Readers::Failed => true,
                    Readers::Created => inner.idle.len() == READER_CONNECTIONS,
                };
                if all_idle {
                    // Back to having none: the next read creates them again.
                    inner.idle.clear();
                    if inner.state == Readers::Created {
                        inner.state = Readers::Uncreated;
                    }
                    return true;
                }
            }
            if tokio::time::timeout_at(deadline, self.freed.notified())
                .await
                .is_err()
            {
                return false;
            }
        }
    }

    /// Return a reader after a read; one given back after a drain is closed instead of kept.
    async fn give_back(&self, conn: store::Connection) {
        {
            let mut inner = self.inner.lock().await;
            if inner.state == Readers::Created {
                inner.idle.push(conn);
            }
        }
        self.freed.notify_one();
    }

    /// Create the readers through [`read_only_connection`], which carries the shared settings.
    async fn create_readers(&self) -> Result<Vec<store::Connection>, String> {
        let mut made = Vec::with_capacity(READER_CONNECTIONS);
        for _ in 0..READER_CONNECTIONS {
            made.push(read_only_connection(&self.db, "a reader").await?);
        }
        Ok(made)
    }
}

struct QuietReaders {
    pool: Option<Arc<ReaderPool>>,
}

impl Drop for QuietReaders {
    fn drop(&mut self) {
        if let Some(pool) = &self.pool
            && !pool.released.load(Ordering::SeqCst)
        {
            pool.in_service.send_replace(true);
        }
    }
}

struct ReaderLease {
    pool: Arc<ReaderPool>,
    conn: store::Connection,
}

impl ReaderLease {
    /// Run one read on this reader, in a DETACHED task: a caller that gave up ends only its own
    /// wait, and the reader returns to the pool when the statement finishes. The per-statement
    /// limit ([`crate::db::store::statement_limit`]) bounds it as the engine steps.
    ///
    /// The statement is checked against [`reader_refusal`] first, so a change routed here fails
    /// loudly instead of committing unrecorded.
    async fn run<T, F>(self, sql: &str, op: F) -> turso::Result<T>
    where
        T: Send + 'static,
        F: for<'a> FnOnce(
                &'a store::Connection,
            ) -> std::pin::Pin<
                Box<dyn std::future::Future<Output = turso::Result<T>> + Send + 'a>,
            > + Send
            + 'static,
    {
        let Self { pool, conn } = self;
        let sql = sql.to_owned();
        let task = async move {
            let outcome = AssertUnwindSafe(async {
                if let Some(refusal) = reader_refusal(&sql) {
                    return Err(turso::Error::Error(refusal));
                }
                op(&conn).await
            })
            .catch_unwind()
            .await;
            pool.give_back(conn).await;
            match outcome {
                Ok(inner) => inner,
                Err(payload) => std::panic::resume_unwind(payload),
            }
        };
        join_detached(tokio::spawn(task).await)
    }
}

/// Collect `quick_check` problem rows, skipping `"ok"` and the known FTS cardinality false
/// positive.
fn scan_integrity_rows(rows: &[Row]) -> anyhow::Result<Vec<String>> {
    let mut problems: Vec<String> = Vec::new();
    for row in rows {
        match row.get_value(0)? {
            Value::Text(s) if s == "ok" => {}
            Value::Text(s) if s.contains(KNOWN_FTS_DIR_COUNT_FALSE_POSITIVE) => {}
            Value::Text(s) => problems.push(s),
            _ => anyhow::bail!("Unexpected result from PRAGMA quick_check"),
        }
    }
    Ok(problems)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CheckpointOutcome {
    pub busy: bool,
    /// WAL frame high-water mark after the checkpoint (`-1` for non-WAL); after a complete TRUNCATE
    /// it equals `checkpointed_frames`.
    pub log_frames: i64,
    pub checkpointed_frames: i64,
}

impl CheckpointOutcome {
    #[must_use]
    pub fn is_complete(&self) -> bool {
        !self.busy && self.log_frames <= self.checkpointed_frames
    }
}

fn int_column(row: &Row, idx: usize) -> anyhow::Result<i64> {
    match row.get_value(idx)? {
        Value::Integer(n) => Ok(n),
        _ => anyhow::bail!("Unexpected result from PRAGMA wal_checkpoint"),
    }
}

/// `PRAGMA wal_checkpoint`'s three columns as a [`CheckpointOutcome`].
///
/// An attempt the engine could not run comes back as a *successful* statement whose row has `busy`
/// set and the frame columns NULL — the NULLs are what refuses it here. The captured reason then
/// tells a blocked attempt from a failure ([`crate::db::checkpoint_cause::is_blocked_checkpoint`]).
fn parse_checkpoint_row(row: &Row) -> anyhow::Result<CheckpointOutcome> {
    Ok(CheckpointOutcome {
        busy: int_column(row, 0)? != 0,
        log_frames: int_column(row, 1)?,
        checkpointed_frames: int_column(row, 2)?,
    })
}

/// One `PRAGMA wal_checkpoint(<mode>)` over whichever of the store's own connections runs it. `run`
/// issues the statement with the cause sink armed for its polls (see [`checkpoint_cause`]) — the
/// reason is only available there — and returns that statement's rows.
async fn wal_checkpoint<F, Fut>(mode: CheckpointMode, run: F) -> anyhow::Result<CheckpointOutcome>
where
    F: FnOnce(String, checkpoint_cause::CauseSink) -> Fut,
    Fut: Future<Output = turso::Result<Vec<Row>>>,
{
    let cause = checkpoint_cause::CauseSink::new();
    let sql = format!("PRAGMA wal_checkpoint({});", mode.label());
    let rows = run(sql, cause.clone())
        .await
        .map_err(|e| cause.attach(anyhow::Error::from(e)))
        .context("Failed to checkpoint WAL")?;
    let row = rows
        .first()
        .context("PRAGMA wal_checkpoint returned no result row")?;
    parse_checkpoint_row(row).map_err(|e| cause.attach(e))
}

/// A locked handle on the writing connection, scoped to one transaction: the mutex guard is held
/// for its whole duration, and a dropped guard triggers a rollback on the next write. The
/// transaction's own work goes through this guard (`query`, `execute`, `upsert_row`,
/// `execute_batch`, `execute_one`); the [`Connection`] entry points would re-lock the mutex on a
/// detached task and wait forever, and a read is refused outright. It is the only place a read sees
/// the transaction's own uncommitted writes: a read from the task holding the guard is refused
/// ([`Connection::refuse_transaction_read`]).
pub struct TxGuard<'a> {
    conn: tokio::sync::MutexGuard<'a, store::Connection>,
    /// Set in Drop to signal a deferred rollback on the next write; `None` once the transaction is
    /// explicitly committed or rolled back, so Drop cannot flag a dangling one.
    has_dangling_tx: Option<Arc<AtomicBool>>,
    /// The parent's owning-task record, cleared with the flag above so its reads are served again.
    tx_task: Option<Arc<std::sync::Mutex<Option<tokio::task::Id>>>>,
}

impl TxGuard<'_> {
    /// Upsert one row inside the held transaction: the update-then-insert contract of
    /// [`Connection::upsert_row`] — including why the engine's own form is unusable under change
    /// capture and how a wrapping caller must render the chain — run on the connection this guard
    /// holds.
    pub async fn upsert_row<U, I>(
        &self,
        update_sql: &str,
        update_params: impl Fn() -> U,
        insert_sql: &str,
        insert_params: I,
    ) -> turso::Result<()>
    where
        U: IntoParams + Send + 'static,
        I: IntoParams + Send + 'static,
    {
        if self.execute(update_sql, update_params()).await? > 0 {
            return Ok(());
        }
        if self.execute(insert_sql, insert_params).await? == 0 {
            self.execute(update_sql, update_params()).await?;
        }
        Ok(())
    }

    pub async fn execute(
        &self,
        sql: &str,
        params: impl IntoParams + Send + 'static,
    ) -> turso::Result<u64> {
        self.conn.execute(sql, params).await
    }

    pub async fn execute_batch(&self, sql: &str) -> turso::Result<()> {
        self.conn.execute_batch(sql).await
    }

    pub async fn query(
        &self,
        sql: &str,
        params: impl IntoParams + Send + 'static,
    ) -> turso::Result<Vec<Row>> {
        Connection::query_impl(&self.conn, sql, params).await
    }

    pub async fn execute_one<T, E>(
        &self,
        sql: &str,
        params: impl IntoParams + Send + 'static,
        map: impl FnOnce(&Row) -> std::result::Result<T, E> + Send + 'static,
    ) -> turso::Result<T>
    where
        T: Send + 'static,
        E: std::fmt::Display + Send + Sync + 'static,
    {
        Connection::query_row_impl(&self.conn, sql, params, map).await
    }

    pub async fn query_map_strict<T, E>(
        &self,
        sql: &str,
        params: impl IntoParams + Send + 'static,
        map: impl FnMut(&Row) -> std::result::Result<T, E> + Send + 'static,
    ) -> anyhow::Result<Vec<T>>
    where
        T: Send + 'static,
        E: std::fmt::Display + Send + Sync + 'static,
    {
        let rows = self.query(sql, params).await?;
        strict_collect(map_rows(&rows, map))
    }

    pub async fn commit(mut self) -> turso::Result<()> {
        let result = self.conn.execute("COMMIT", ()).await;
        // A failed COMMIT can leave the transaction open (`BusySnapshot`): roll it back while the
        // connection is still held so Drop does not arm the deferred-rollback warning. The engine
        // can report autocommit while the transaction is still open, so attempt ROLLBACK
        // unconditionally. A failed rollback keeps the arm for the next access to retry.
        let closed = result.is_ok() || self.conn.execute("ROLLBACK", ()).await.is_ok();
        if closed {
            // Clear the flags so Drop does not roll back a committed tx, and the read entry stops
            // refusing this task's reads.
            self.has_dangling_tx = None;
        }
        self.release_task_record();
        result.map(|_| ())
    }

    pub async fn rollback(mut self) -> turso::Result<()> {
        self.conn.execute("ROLLBACK", ()).await?;
        // Clear the flags so Drop does not roll back again
        self.has_dangling_tx = None;
        self.release_task_record();
        Ok(())
    }

    /// End this guard's hold on the transaction record, so the task's reads are ordinary again. The
    /// parent's flag belongs to the write path ([`Connection::lock_and_cleanup`]).
    fn release_task_record(&mut self) {
        if let Some(task) = self.tx_task.take() {
            *task.lock().unwrap_poison() = None;
        }
    }
}

impl Drop for TxGuard<'_> {
    fn drop(&mut self) {
        // Flag the parent so the next write issues a ROLLBACK first. Deferred because Drop cannot
        // await; the lock is not released yet, so no other task can write before the flag is set.
        if let Some(flag) = &self.has_dangling_tx {
            flag.store(true, Ordering::SeqCst);
        }
        // The hold ends with the guard even when the rollback is deferred: a task that dropped its
        // guard has no transaction work left to read.
        self.release_task_record();
    }
}

/// Ensure a full-text search index exists with the correct tokenizer, dropping and recreating it
/// when the existing one differs. Index maintenance: its shape probe reads through [`Upkeep`].
pub(crate) async fn ensure_fts_index(
    conn: &Connection,
    index_name: &str,
    tokenizer: &str,
    ddl: &str,
) -> anyhow::Result<()> {
    let existing_sql: Option<String> = conn
        .upkeep()
        .query_optional(
            "SELECT sql FROM sqlite_master WHERE type='index' AND name=?1 LIMIT 1",
            params![index_name],
            |row| match row.get_value(0)? {
                Value::Text(s) => Ok::<_, ::turso::Error>(s),
                _ => Ok::<_, ::turso::Error>(String::new()),
            },
        )
        .await?
        .filter(|s| !s.is_empty());

    let needs_rebuild = existing_sql
        .as_deref()
        .is_none_or(|sql| !sql.to_lowercase().contains(&tokenizer.to_lowercase()));

    if needs_rebuild {
        // Dropping and recreating the index holds the readers off as the corruption rebuilds do. At
        // open time they do not exist yet, but the guard is what the code rests on: a reader that
        // does not fall idle in time leaves the index as it is and the next open retries.
        let Some(_quiet) = conn.quiet_readers().await else {
            warn!(
                index = index_name,
                "the store's readers did not fall idle — leaving the FTS index unchanged for \
                 this open; the next open retries the tokenizer migration"
            );
            return Ok(());
        };
        conn.execute(&format!("DROP INDEX IF EXISTS {index_name}"), ())
            .await?;
        // Race-safe: `IF NOT EXISTS` survives concurrent schema init.
        conn.execute(ddl, ()).await?;
    }

    Ok(())
}

/// Probe term for the MATCH smoke probe: a plain alphanumeric token valid for any ngram width; zero
/// rows still prove the index is queryable end-to-end.
const FTS_PROBE_TERM: &str = "mahbot";

fn names_ticket_title_fts(problem: &str, index: &str) -> bool {
    problem.contains(index) || problem.contains(FTS_INTERNAL_INDEX_PREFIX)
}

/// True when the named index is a turso `USING fts` index (its `sqlite_master` DDL carries the
/// index-method clause). Upkeep, like the repair's other probes.
async fn is_fts_index(conn: &Connection, index: &str) -> bool {
    conn.upkeep()
        .query_optional(
            "SELECT sql FROM sqlite_master WHERE type = 'index' AND name = ?",
            (index.to_string(),),
            |row| row.get::<String>(0),
        )
        .await
        .ok()
        .flatten()
        .is_some_and(|sql| sql.to_lowercase().contains("using fts"))
}

pub(crate) const TICKETS_FTS_INDEX_NAME: &str = "idx_tickets_title_fts";

/// Known-good DDL shared by ensure and the repair; the migrations catalog carries its own copy.
pub(crate) const TICKETS_FTS_INDEX_DDL: &str = "CREATE INDEX IF NOT EXISTS idx_tickets_title_fts ON tickets \
USING fts (title) WITH (tokenizer = 'ngram')";

async fn title_fts_match_probe(conn: &Connection) -> anyhow::Result<()> {
    conn.upkeep()
        .query_optional(
            "SELECT id FROM tickets WHERE title MATCH ?1 LIMIT 1",
            params![FTS_PROBE_TERM.to_string()],
            |_| Ok::<_, ::turso::Error>(()),
        )
        .await
        .map(|_: Option<()>| ())
}

/// Corruption evidence for the ticket-title FTS index from `quick_check` rows already read plus the
/// MATCH probe: the probe reaches MATCH-level breakage `quick_check` cannot see.
async fn ticket_title_fts_evidence(
    conn: &Connection,
    problems: &[String],
) -> anyhow::Result<Option<String>> {
    let fts_problems: Vec<&str> = problems
        .iter()
        .map(String::as_str)
        .filter(|p| names_ticket_title_fts(p, TICKETS_FTS_INDEX_NAME))
        .collect();
    if !fts_problems.is_empty() {
        return Ok(Some(fts_problems.join("; ")));
    }
    if let Err(e) = title_fts_match_probe(conn).await {
        return Ok(Some(format!("MATCH probe failed: {e}")));
    }
    Ok(None)
}

/// Post-rebuild verification: filtered quick_check, index presence, MATCH smoke on a sampled title.
async fn verify_rebuilt_ticket_title_fts(conn: &Connection, index: &str) -> anyhow::Result<()> {
    let problems = conn.quick_check_problems().await?;
    if !problems.is_empty() {
        warn!(
            index,
            ?problems,
            "ticket-title FTS post-rebuild quick_check still reports problems"
        );
    }
    let present = conn
        .upkeep()
        .query_optional(
            "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = ?1",
            params![index.to_string()],
            |_| Ok::<_, ::turso::Error>(()),
        )
        .await?;
    anyhow::ensure!(
        present.is_some(),
        "rebuilt index '{index}' not found in sqlite_master"
    );
    // MATCH-smoke on a single ngram-matchable token (>= 3 chars) from a sampled title: robust
    // against multi-token titles and sanitized forms too short to tokenize.
    let titles: Vec<String> = conn
        .upkeep()
        .query_map(
            "SELECT title FROM tickets WHERE title IS NOT NULL AND title != '' LIMIT 16",
            (),
            |row| row.get::<String>(0),
        )
        .await?
        .into_iter()
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let Some((title, term)) = titles.iter().find_map(|title| {
        let sanitized = sanitize_fts_query(title);
        let term = sanitized.split(' ').find(|tok| tok.chars().count() >= 3)?;
        Some((title.clone(), term.to_string()))
    }) else {
        debug!(
            index,
            "no ticket title with an ngram-matchable token — MATCH smoke skipped"
        );
        return Ok(());
    };
    let hit = conn
        .upkeep()
        .query_optional(
            "SELECT id FROM tickets WHERE title MATCH ?1 LIMIT 1",
            params![term.clone()],
            |_| Ok::<_, ::turso::Error>(()),
        )
        .await?;
    anyhow::ensure!(
        hit.is_some(),
        "MATCH smoke failed: token '{term}' from title '{title}' not found via MATCH"
    );
    info!(
        index,
        title, "ticket-title FTS MATCH smoke assertion passed"
    );
    Ok(())
}

struct TicketTitleFtsRebuildOutcome {
    drop_create: anyhow::Result<()>,
    verified: anyhow::Result<()>,
}

/// Rebuild the ticket-title FTS index from the KNOWN-GOOD DDL threaded in by the caller, never from
/// `sqlite_master` (untrusted for a corrupt index). Transactional DROP+CREATE: a failed CREATE
/// rolls the DROP back, leaving the original for operator review; ticket rows are untouched.
/// Outcomes are logged, never propagated, and no reclaiming checkpoint is issued: a rebuild from a
/// live round must not TRUNCATE under the writers the periodic loop keeps it away from.
async fn rebuild_ticket_title_fts(
    conn: &Connection,
    index: &str,
    ddl: &str,
) -> TicketTitleFtsRebuildOutcome {
    let quoted = index.replace('"', "\"\"");
    // A failed CREATE rolls the DROP back via the dropped TxGuard, preserving the original index.
    let drop_create = async {
        let tx = conn.begin_tx().await?;
        tx.execute_batch(&format!("DROP INDEX IF EXISTS \"{quoted}\"; {ddl};"))
            .await?;
        tx.commit().await
    }
    .await
    .map_err(anyhow::Error::from);
    let verified = verify_rebuilt_ticket_title_fts(conn, index).await;
    match (&drop_create, &verified) {
        (Ok(()), Ok(())) => {
            info!(index, "ticket-title FTS index rebuilt and verified");
        }
        (drop_create, verified) => {
            warn!(
                index,
                repair_error = ?drop_create.as_ref().err(),
                verify_error = ?verified.as_ref().err(),
                "ticket-title FTS rebuild finished with warnings — check earlier log lines"
            );
        }
    }
    TicketTitleFtsRebuildOutcome {
        drop_create,
        verified,
    }
}

#[derive(Debug)]
pub(crate) enum TicketTitleFtsRuntimeRepair {
    NotApplicable,
    Healthy,
    Rebuilt(String),
    Deferred(String),
    Failed(String),
}

impl TicketTitleFtsRuntimeRepair {
    /// A compact human-readable summary for the failure report, payload variants surfaced.
    #[must_use]
    pub(crate) fn summary(&self) -> String {
        match self {
            Self::NotApplicable => "not applicable (no ticket-title FTS index)".to_string(),
            Self::Healthy => "healthy (index present, probe clean)".to_string(),
            Self::Rebuilt(evidence) => format!("rebuilt after detection — {evidence}"),
            Self::Deferred(reason) => format!("deferred — {reason}"),
            Self::Failed(reason) => format!("failed — {reason}"),
        }
    }
}

/// The ticket-title FTS repair as the periodic round reaches it — the recovery step after a
/// checkpoint attempt failed or was answered busy.
///
/// The rebuild drops and recreates the index in one transaction, on the premise that nothing else
/// is in flight: the writing mutex covers the writers, and the readers are quieted first
/// ([`Connection::quiet_readers`]). A reader that does not fall idle in time defers the repair.
/// The `sqlite_master` presence check makes stores without the index (e.g. logs.db) no-ops, and
/// panics are caught per probe.
pub(crate) async fn repair_ticket_title_fts_runtime(
    conn: &Connection,
) -> TicketTitleFtsRuntimeRepair {
    // Quiet the readers before the scan: a repair deferred here costs no scan.
    let Some(_quiet) = conn.quiet_readers().await else {
        return TicketTitleFtsRuntimeRepair::Deferred(
            "reader connections did not fall idle".to_string(),
        );
    };
    // Panic-guarded: a panicking probe is itself corruption evidence, so the rebuild is attempted
    // on it rather than the panic escaping.
    match AssertUnwindSafe(conn.quick_check_problems())
        .catch_unwind()
        .await
    {
        Ok(Ok(problems)) => {
            repair_ticket_title_fts_from_scan(conn, FtsScan::Problems(problems)).await
        }
        Ok(Err(e)) => TicketTitleFtsRuntimeRepair::Failed(format!("detection probe failed: {e}")),
        Err(panic) => {
            repair_ticket_title_fts_from_scan(
                conn,
                FtsScan::Panicked(format!(
                    "detection probe panicked: {}",
                    crate::util::panic_message(&panic)
                )),
            )
            .await
        }
    }
}

/// What FTS detection reads besides its MATCH probe.
enum FtsScan {
    /// The `quick_check` rows the caller read — the open's one scan, shared.
    Problems(Vec<String>),
    Panicked(String),
}

/// The repair body from a scan the caller owns: the presence check, detection from `scan` plus the
/// MATCH probe, and the drop+recreate rebuild when the evidence says so. The open's warranted scan
/// passes the rows it already read, so that start never scans twice. The callers own the readers:
/// [`repair_ticket_title_fts_runtime`] takes them out first, and the open's call site runs before
/// any reader exists.
async fn repair_ticket_title_fts_from_scan(
    conn: &Connection,
    scan: FtsScan,
) -> TicketTitleFtsRuntimeRepair {
    // Absent index → nothing to repair. Panic-guarded like every probe here: a turso panic must
    // become this repair's `Failed` outcome, never escape to the outer per-store catch.
    let present = AssertUnwindSafe(conn.upkeep().query_optional(
        "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = ?",
        params![TICKETS_FTS_INDEX_NAME.to_string()],
        |_| Ok::<_, ::turso::Error>(()),
    ))
    .catch_unwind()
    .await;
    let present = match present {
        Ok(Ok(present)) => present,
        Ok(Err(e)) => {
            return TicketTitleFtsRuntimeRepair::Failed(format!(
                "index presence probe failed: {e}"
            ));
        }
        Err(panic) => {
            return TicketTitleFtsRuntimeRepair::Failed(format!(
                "index presence probe panicked: {}",
                crate::util::panic_message(&panic)
            ));
        }
    };
    if present.is_none() {
        return TicketTitleFtsRuntimeRepair::NotApplicable;
    }

    let evidence = match scan {
        FtsScan::Panicked(evidence) => evidence,
        FtsScan::Problems(problems) => {
            let detected = AssertUnwindSafe(ticket_title_fts_evidence(conn, &problems))
                .catch_unwind()
                .await;
            match detected {
                Ok(Ok(None)) => return TicketTitleFtsRuntimeRepair::Healthy,
                Ok(Ok(Some(evidence))) => evidence,
                Ok(Err(e)) => {
                    return TicketTitleFtsRuntimeRepair::Failed(format!(
                        "detection probe failed: {e}"
                    ));
                }
                Err(panic) => format!(
                    "detection probe panicked: {}",
                    crate::util::panic_message(&panic)
                ),
            }
        }
    };

    let rebuilt = AssertUnwindSafe(rebuild_ticket_title_fts(
        conn,
        TICKETS_FTS_INDEX_NAME,
        TICKETS_FTS_INDEX_DDL,
    ))
    .catch_unwind()
    .await;
    let TicketTitleFtsRebuildOutcome {
        drop_create,
        verified,
    } = match rebuilt {
        Ok(outcome) => outcome,
        Err(panic) => {
            return TicketTitleFtsRuntimeRepair::Failed(format!(
                "rebuild panicked: {}; evidence: {evidence}",
                crate::util::panic_message(&panic)
            ));
        }
    };
    if drop_create.is_err() || verified.is_err() {
        return TicketTitleFtsRuntimeRepair::Failed(format!(
            "rebuild incomplete: drop_create error: {:?}; verify error: {:?}; evidence: {evidence}",
            drop_create.as_ref().err(),
            verified.as_ref().err(),
        ));
    }
    // The rebuild logs its own verification and the caller's report runs its own quick_check.
    TicketTitleFtsRuntimeRepair::Rebuilt(format!("corruption detected: {evidence}"))
}

// Any schema creation, change or removal is an entry in the append-only catalog
// ([`crate::db::migrations`]), tracked by the id-based applied check in `run_migrations`.

/// Open a database, create parent directories, and run schema init (`schema` is a DDL batch).
pub(crate) async fn open_with_schema(db_path: &Path, schema: &str) -> anyhow::Result<Connection> {
    if let Some(parent) = db_path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create directory: {}", parent.display()))?;
    }

    let conn = Connection::open(db_path)
        .await
        .with_context(|| format!("Failed to open database: {}", db_path.display()))?;

    conn.execute("PRAGMA foreign_keys = ON;", ())
        .await
        .context("Failed to enable foreign key enforcement")?;

    // Never embed the DDL in the error: a multi-kilobyte schema string hides the engine's actual
    // reason, which once hid a schema failure.
    execute_schema_ddl(&conn, schema).await?;

    Ok(conn)
}

/// Run a schema batch. The Turso error is the context's cause — never interpolate `sql` into it.
async fn execute_schema_ddl(conn: &Connection, sql: &str) -> anyhow::Result<()> {
    if sql.trim().is_empty() {
        return Ok(());
    }
    conn.execute_batch(sql)
        .await
        .context("Failed to run schema DDL")?;
    Ok(())
}

#[must_use]
pub(crate) fn store_db_path(root: &Path, name: &str) -> std::path::PathBuf {
    store_dir(root).join(format!("{}.db", store_stem(name)))
}

/// The stem of the physical store file a logical name lives in: only the logs store is a file of
/// its own, every other name is consolidated into core.
#[must_use]
fn store_stem(name: &str) -> &str {
    if name == LOG_DB_NAME {
        LOG_DB_NAME
    } else {
        CONSOLIDATED_DB_NAME
    }
}

/// The migration catalog target of the physical store a logical name lives in — [`store_stem`]'s
/// rule read one step on, so the layout decides the catalog.
#[must_use]
fn store_target(name: &str) -> migrations::TargetDb {
    if store_stem(name) == LOG_DB_NAME {
        migrations::TargetDb::Logs
    } else {
        migrations::TargetDb::Core
    }
}

#[must_use]
pub(crate) fn store_dir(root: &Path) -> std::path::PathBuf {
    root.join("db")
}

/// Marks a rebuild's temp copy (`{store}.db.rebuild-{stamp}`); the tool guard knows copies by it.
pub(crate) const REBUILD_TEMP_MARKER: &str = ".rebuild-";

#[must_use]
pub(crate) fn wal_path(db_path: &Path) -> std::path::PathBuf {
    std::path::PathBuf::from(format!("{}-wal", db_path.display()))
}

/// Resource/permission keywords: actionable conditions, never reported as a repair finding.
const RESOURCE_SIGNAL_KEYWORDS: [&str; 4] = [
    "no space left on device",
    "too many open files",
    "out of memory",
    "permission denied",
];

fn has_resource_signal(lower: &str) -> bool {
    RESOURCE_SIGNAL_KEYWORDS.iter().any(|k| lower.contains(k))
}

/// Lock/busy contention keywords for [`is_actionable_signal`]: another process holding a store (the
/// `Locking error:` step marker, whatever the platform's contention wording — see
/// [`is_open_time_lock_error`]), a locked table, or a busy database. One external condition, never
/// damage and never silently ignored.
const LOCK_SIGNAL_KEYWORDS: [&str; 3] = ["locking", "locked", "busy"];

fn has_lock_signal(lower: &str) -> bool {
    LOCK_SIGNAL_KEYWORDS.iter().any(|k| lower.contains(k))
}

/// True when a failure is an actionable signal: a resource/permission condition or lock contention.
/// Neither is damage, so the repair path propagates them loud and the record marks them
/// environment-caused.
pub(crate) fn is_actionable_signal(e: &anyhow::Error) -> bool {
    text_is_actionable_signal(&format!("{e:#}"))
}

/// [`is_actionable_signal`] over an already-rendered message.
pub(crate) fn text_is_actionable_signal(text: &str) -> bool {
    let lower = text.to_lowercase();
    has_resource_signal(&lower) || has_lock_signal(&lower)
}

/// Open a store database under `<root>/db/<name>.db` — the bring-up gate.
///
/// An absent data file is a genuine first launch and the only path that builds a schema from
/// nothing. An existing file must pass the shape check
/// ([`crate::db::wal_guard::classify_store_shape`]) and open AND carry the product's own schema,
/// else the call refuses with a [`StoreRefusal`] and leaves the file exactly as it is. The repairs
/// run only when [`open_present_store`] finds a reason for them, and only a repair that *fails*
/// refuses — a report-only condition opens the store as it does today.
pub(crate) async fn open_store(root: &Path, name: &'static str) -> anyhow::Result<Connection> {
    let db_path = store_db_path(root, name);
    match crate::db::wal_guard::classify_store_shape(&db_path) {
        // No data file: a genuine first launch, the only path that builds a schema from nothing.
        crate::db::wal_guard::StoreShape::Absent => open_with_schema(&db_path, "").await,
        crate::db::wal_guard::StoreShape::Unusable(defect) => {
            Err(StoreRefusal::new(name, &db_path, defect.reason())
                .with_environment(defect.is_environment_caused())
                .into())
        }
        crate::db::wal_guard::StoreShape::Present => {
            let opened = AssertUnwindSafe(open_present_store(root, &db_path, name, ""))
                .catch_unwind()
                .await;
            match opened {
                Ok(result) => result,
                // turso's reopen of a damaged store can panic; a panic is a refusal, not a reason
                // to replace the file.
                Err(payload) => Err(StoreRefusal::new(
                    name,
                    &db_path,
                    format!("open panicked: {}", crate::util::panic_message(&*payload)),
                )
                .into()),
            }
        }
    }
}

/// Open an existing, shape-valid store: require it to open and carry the product's own schema, then
/// run the data-preserving repairs **when this start has a reason for them**. Every failure is a
/// refusal — the store is never quarantined, recreated or emptied.
///
/// The scan costs a full pass, so it is off the ordinary path. Three facts warrant it: the previous
/// run did not end cleanly (a clean exit leaves the `-wal` at zero bytes); a runtime check failed
/// and marked the store as owing a scan; or the catalog still has entries to apply.
async fn open_present_store(
    root: &Path,
    db_path: &Path,
    name: &'static str,
    schema: &str,
) -> anyhow::Result<Connection> {
    // Stat-only, and taken BEFORE the store is opened (the module's lock rule): the size of the
    // journal the previous run left. Its header alone holds no frames — only a larger one carries
    // work the previous run never checkpointed.
    let uncheckpointed_journal =
        crate::db::wal_guard::wal_size(db_path) > crate::db::wal_guard::WAL_HEADER_BYTES;
    // Stat-only too: the marker a failed runtime integrity check left behind.
    let scan_owed = crate::db::wal_guard::integrity_scan_owed(db_path);
    let conn = match open_with_schema(db_path, schema).await {
        Ok(conn) => conn,
        // Environmental, never store damage: propagate unwrapped so the boot recorder names it and
        // records it with the environment note.
        Err(e) if is_actionable_signal(&e) => return Err(e),
        Err(e) => {
            return Err(
                StoreRefusal::new(name, db_path, format!("it could not be opened: {e:#}")).into(),
            );
        }
    };
    match has_product_schema(&conn).await {
        Ok(true) => {}
        Ok(false) => {
            return Err(StoreRefusal::new(
                name,
                db_path,
                "it opens but does not carry the product's own schema",
            )
            .into());
        }
        // Environmental, like an open failure — never recorded as damage.
        Err(e) if is_actionable_signal(&e) => return Err(e),
        Err(e) => {
            return Err(StoreRefusal::new(
                name,
                db_path,
                format!("the schema probe failed: {e:#}"),
            )
            .into());
        }
    }
    // The ledger was read successfully just above, so a failure here is the engine's and propagates
    // as the open's own error — never as damage.
    if !uncheckpointed_journal
        && !scan_owed
        && !migrations::has_pending(&conn, store_target(name)).await?
    {
        return Ok(conn);
    }
    run_repairs(conn, root, db_path, name, schema).await
}

/// True when an opened store carries the product's own schema — the ledger every install writes
/// ([`crate::db::migrations::MIGRATIONS_TABLE`]). A present store without it was never built by the
/// product (an empty file, a foreign SQLite file, or one left before its first catalog run) and
/// must not have a schema built inside it. An older install carries the ledger and migrates as
/// usual.
async fn has_product_schema(conn: &Connection) -> anyhow::Result<bool> {
    let table = crate::db::migrations::MIGRATIONS_TABLE;
    let ledger: Option<i64> = conn
        .query_optional(
            &format!(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = '{table}'"
            ),
            (),
            |row| row.get::<i64>(0),
        )
        .await?;
    if ledger.unwrap_or(0) == 0 {
        return Ok(false);
    }
    let recorded: i64 = conn
        .query_row(&format!("SELECT COUNT(*) FROM {table}"), (), |row| {
            row.get::<i64>(0)
        })
        .await?;
    Ok(recorded > 0)
}

/// Run the data-preserving repairs on an opened store — the one integrity scan the open performs,
/// and only when [`open_present_store`] found a reason for it.
///
/// The scan is taken once and shared: the btree repair classifies its rows and the FTS repair
/// detects from the same ones. It also settles the integrity-scan marker: cleared once every repair
/// completed, re-armed when the FTS rebuild reported `Failed`.
async fn run_repairs(
    conn: Connection,
    root: &Path,
    db_path: &Path,
    name: &'static str,
    schema: &str,
) -> anyhow::Result<Connection> {
    // All problem rows, not just the first: a desync and overflow-aliasing can surface in separate
    // rows, and the veto must hold regardless of row order.
    let problems = match conn.quick_check_problems().await {
        Ok(problems) => problems,
        Err(e) => {
            // The quick_check itself failed: an actionable signal is never a repair finding.
            if is_actionable_signal(&e) {
                return Err(e);
            }
            crate::boot::boot_diagnostic(format!(
                "store '{name}' quick_check could not run: {e} — unreadable table; the \
                 store is refused",
            ));
            return Err(StoreRefusal::new(
                name,
                db_path,
                "its integrity check cannot read a table",
            )
            .into());
        }
    };
    let (outcome, conn) =
        match repair_desynced_btree_index(conn, &problems, root, db_path, name, schema).await {
            Ok((RepairOutcome::Unreadable, _conn)) => {
                return Err(StoreRefusal::new(
                    name,
                    db_path,
                    "its integrity check cannot read a table",
                )
                .into());
            }
            Ok((outcome, conn)) => (outcome, conn),
            // Environmental, never store damage: propagate unwrapped so it is recorded as what it
            // is.
            Err(e) if is_actionable_signal(&e) => return Err(e),
            // Only a rebuild that could not complete reaches here: the original family is preserved
            // or quarantined and the store refused, never replaced with an empty one.
            Err(e) => {
                return Err(StoreRefusal::new(
                    name,
                    db_path,
                    format!("the data-preserving rebuild could not be completed: {e:#}"),
                )
                .into());
            }
        };
    // A rebuilt store was verified by its own quick_check, so the FTS half has nothing to detect.
    if matches!(outcome, RepairOutcome::Migrated) {
        crate::db::wal_guard::clear_integrity_scan_owed(db_path);
        return Ok(conn);
    }
    // The same scan owns the ticket-title FTS index: its detection reaches a MATCH-only breakage
    // quick_check cannot see, so the repair runs here from the rows already read, before any reader
    // exists.
    let fts = repair_ticket_title_fts_from_scan(&conn, FtsScan::Problems(problems)).await;
    match &fts {
        // Silent. `Deferred` belongs to the runtime entry point and cannot occur here.
        TicketTitleFtsRuntimeRepair::NotApplicable
        | TicketTitleFtsRuntimeRepair::Healthy
        | TicketTitleFtsRuntimeRepair::Deferred(_) => {}
        // Rebuilt and verified: INFO, the level the log store's retention keeps.
        TicketTitleFtsRuntimeRepair::Rebuilt(_) => info!(
            db = %name,
            outcome = %fts.summary(),
            "ticket-title FTS index rebuilt by the open's integrity scan",
        ),
        // A repair that did not complete leaves a broken index: a finding, not an INFO line.
        TicketTitleFtsRuntimeRepair::Failed(_) => error!(
            db = %name,
            outcome = %fts.summary(),
            "ticket-title FTS repair failed during the open's integrity scan",
        ),
    }
    // The scan settled every repair it owns, so the store stops owing one — except a failed FTS
    // rebuild, which quick_check cannot see: the next start retries it.
    if matches!(&fts, TicketTitleFtsRuntimeRepair::Failed(_)) {
        crate::db::wal_guard::note_integrity_scan_owed(db_path);
    } else {
        crate::db::wal_guard::clear_integrity_scan_owed(db_path);
    }
    Ok(conn)
}

/// Open (or create) the single consolidated domain database file.
///
/// It applies the append-only catalog ([`crate::db::migrations`]) — the single owner of every
/// schema change for core.db — and does NOT run the per-store post-open hooks, which are idempotent
/// and run in [`init_all_stores`] and each store's `open`. The catalog is a current-shape baseline
/// (every statement `IF NOT EXISTS`), so a fresh install converges in one pass; a failure is a hard
/// boot failure. Its order is load-bearing: SCHEMA once gained a unique index on a column a later
/// ALTER added, and the store was rebuilt empty.
///
/// Returns a **fresh** connection: production shares it via [`DOMAIN_CONN`].
pub(crate) async fn open_consolidated_store(root: &Path) -> anyhow::Result<Connection> {
    // The catalog owns the ENTIRE schema: open the raw connection (no DDL) and run it.
    let conn = open_store(root, CONSOLIDATED_DB_NAME).await?;
    migrations::run_migrations(&conn, migrations::TargetDb::Core).await?;

    // CDC on the FINAL connection, after all migrations, so boot-time schema writes are not
    // captured. This single chokepoint covers the boot open and the test-store opens.
    cdc::enable_capture(&conn).await?;

    // The store is final now — nothing past this point replaces its file — so readers may serve it.
    conn.enable_readers();

    Ok(conn)
}

enum RepairOutcome {
    NoRepair,
    Repaired,
    /// Overflow-aliasing: rebuilt in a fresh file and swapped in (an in-file DROP would double-free
    /// the shared overflow page). The connection is the reopened, verified store.
    Migrated,
    Unreadable,
}

/// Open a fixture store and run the repair half of the existing-store open, unconditionally. (The
/// boot path also requires the product-schema ledger, which raw-DDL fixtures lack.)
#[cfg(test)]
async fn open_and_repair_for_test(
    root: &Path,
    db_path: &Path,
    name: &'static str,
    schema: &str,
) -> anyhow::Result<Connection> {
    let conn = open_with_schema(db_path, schema).await?;
    run_repairs(conn, root, db_path, name, schema).await
}

/// The baked overflow-aliasing signature: a prior REINDEX/DROP+CREATE over index leaves sharing an
/// overflow page left it doubly on the freelist, so a later allocation reuses it as both a b-tree
/// page and an overflow chain. The table stays readable — the store is rebuilt, never recreated
/// empty.
const BAKED_OVERFLOW_ALIASING_READ: &str = "short read on page 167772160";

/// What the class-B repair should do given the full quick_check problem list.
enum RepairTarget {
    Unreadable,
    /// Shared overflow pages between index leaves — never REINDEX (bakes a worse error); rebuild.
    OverflowAliasing,
    Index(String),
    Unknown,
}

/// Classify the full quick_check problem list for the class-B repair.
///
/// Ordering is structural: unreadable-table signatures win, and overflow-aliasing anywhere vetoes
/// the REINDEX even when an earlier row names a desync — the veto must not depend on row order. The
/// baked short-read is an aliasing marker, so the generic short-read check comes after it.
fn classify_repair_target(problems: &[String]) -> RepairTarget {
    if problems.iter().any(|p| p.contains("Invalid page type")) {
        RepairTarget::Unreadable
    } else if problems.iter().any(|p| {
        p.contains("referenced multiple times") || p.contains(BAKED_OVERFLOW_ALIASING_READ)
    }) {
        RepairTarget::OverflowAliasing
    } else if problems.iter().any(|p| p.contains("short read")) {
        RepairTarget::Unreadable
    } else {
        match problems.iter().find_map(|p| desynced_index_name(p)) {
            Some(index) => RepairTarget::Index(index.to_string()),
            None => RepairTarget::Unknown,
        }
    }
}

/// True when a filtered `quick_check` list names only conditions the boot path deliberately leaves
/// report-only (an unrecognised signature) rather than damage it acts on. The runtime integrity
/// record uses this so a tolerated finding is never filed as damage.
#[must_use]
pub(crate) fn is_tolerated_integrity_report(problems: &[String]) -> bool {
    matches!(classify_repair_target(problems), RepairTarget::Unknown)
}

/// Pre-repair forensic snapshot path (engine-produced): `{db}.pre-reindex-{stamp}-{pid}`. The base
/// name must stay parseable by `debug::parse_family_name` — the writer round-trip test locks it.
#[must_use]
fn pre_reindex_snapshot_path(db_path: &Path) -> std::path::PathBuf {
    std::path::PathBuf::from(format!(
        "{}.pre-reindex-{}",
        db_path.display(),
        family_stamp()
    ))
}

/// Forensic pre-repair snapshot, produced BY THE ENGINE (`VACUUM INTO`) rather than `fs::copy`:
/// copying opens the store's main file, which wal_guard's lock rule forbids in the running service.
/// A store the engine cannot vacuum gets no snapshot and the caller only warns.
///
/// Panic-absorbed: the vacuum walks every btree of an already-damaged store, where the engine can
/// panic, and that must not unwind boot for missing evidence.
async fn snapshot_store_via_engine(
    conn: &Connection,
    db_path: &Path,
) -> anyhow::Result<std::path::PathBuf> {
    let dest = pre_reindex_snapshot_path(db_path);
    // `VACUUM INTO` takes a SQL string literal (no bind parameter), so the path is single-quote
    // escaped.
    let escaped = dest.display().to_string().replace('\'', "''");
    match AssertUnwindSafe(conn.execute(&format!("VACUUM INTO '{escaped}'"), ()))
        .catch_unwind()
        .await
    {
        Ok(Ok(_)) => Ok(dest),
        Ok(Err(e)) => {
            Err(anyhow::Error::from(e).context(format!("VACUUM INTO {}", dest.display())))
        }
        Err(payload) => Err(anyhow::anyhow!(
            "VACUUM INTO {} panicked: {}",
            dest.display(),
            crate::util::panic_message(&*payload)
        )),
    }
}

/// Class-B btree-index desync repair, from the rows the open's single integrity scan produced: a
/// named non-FTS index → REINDEX in place, DROP+CREATE as the fallback; a row naming the
/// ticket-title FTS index is left report-only. Preconditions hold at boot: single-writer, exclusive
/// access, a snapshot before the REINDEX. The overflow-aliasing signature is **never** REINDEXed —
/// that bakes a worse error — the store is rebuilt instead.
async fn repair_desynced_btree_index(
    conn: Connection,
    problems: &[String],
    root: &Path,
    db_path: &Path,
    name: &'static str,
    schema: &str,
) -> anyhow::Result<(RepairOutcome, Connection)> {
    if problems.is_empty() {
        return Ok((RepairOutcome::NoRepair, conn));
    }
    let index = match classify_repair_target(problems) {
        RepairTarget::Unreadable => {
            crate::boot::boot_diagnostic(format!(
                "store '{name}' quick_check cannot scan a table ({}) — unreadable table; \
                 the store is refused",
                problems.join("; "),
            ));
            return Ok((RepairOutcome::Unreadable, conn));
        }
        // Overflow-aliasing must NEVER be REINDEXed — that bakes a worse error. Structural veto:
        // checked across the whole problem list.
        RepairTarget::OverflowAliasing => {
            crate::boot::boot_diagnostic(format!(
                "store '{name}' quick_check reports overflow-aliasing ({}) — rebuilding \
                 the store data-preservingly in a fresh file",
                problems.join("; "),
            ));
            return migrate_overflow_aliased_store(conn, root, db_path, name, schema).await;
        }
        // Report-only: an unrecognised signature is not proof the data is unusable — never a
        // refusal, never a rebuild over the operator's data.
        RepairTarget::Unknown => {
            crate::boot::boot_diagnostic(format!(
                "store '{name}' quick_check flagged an unknown condition: {}",
                problems.join("; "),
            ));
            return Ok((RepairOutcome::NoRepair, conn));
        }
        RepairTarget::Index(index) => {
            // Belt-and-braces: unreachable today, but never REINDEX the out-of-scope FTS internal
            // index if a future filter change lets it through.
            if known_fts_dir_false_positive(&index) {
                crate::boot::boot_diagnostic(format!(
                    "store '{name}' quick_check flagged the known FTS false positive — \
                     not repairing",
                ));
                return Ok((RepairOutcome::NoRepair, conn));
            }
            // FTS indexes are never REINDEXed or DROP+CREATEd here — that is the documented "FTS
            // Drop" panic class. The index is left to the one FTS repair this scan runs after;
            // report the finding either way.
            if is_fts_index(&conn, &index).await {
                crate::boot::boot_diagnostic(format!(
                    "store '{name}' quick_check flagged FTS index '{index}' — its own repair \
                     owns the rebuild",
                ));
                return Ok((RepairOutcome::NoRepair, conn));
            }
            index
        }
    };
    // Forensic snapshot before the in-place repair, engine-produced (see
    // [`snapshot_store_via_engine`] for why). Best effort: evidence, not a precondition.
    if let Err(e) = snapshot_store_via_engine(&conn, db_path).await {
        warn!("Failed to write pre-reindex snapshot: {e:#}");
    }
    // REINDEX rewrites the index btree in place. Quoting: identifiers may contain special
    // characters.
    let quoted = index.replace('"', "\"\"");
    if conn
        .execute_batch(&format!("REINDEX \"{quoted}\";"))
        .await
        .is_ok()
        && conn.quick_check().await.is_ok()
    {
        info!(
            db = %name,
            index = %index,
            "class-B btree index desync repaired in place (REINDEX)",
        );
        return Ok((RepairOutcome::Repaired, conn));
    }
    crate::boot::boot_diagnostic(format!(
        "store '{name}' REINDEX of '{index}' did not clear the quick_check desync — \
         falling back to DROP+CREATE",
    ));
    Ok((
        drop_create_index_fallback(&conn, name, &index, &quoted).await,
        conn,
    ))
}

/// Row count of a table by name (the identifier is quoted inside); callers own their own error
/// classification.
async fn count_table_rows(conn: &Connection, table: &str) -> turso::Result<i64> {
    let quoted = table.replace('"', "\"\"");
    conn.query_row(&format!("SELECT COUNT(*) FROM \"{quoted}\""), (), |r| {
        r.get::<i64>(0)
    })
    .await
}

/// Overflow-aliasing repair: rebuild the data in a fresh sibling file, verify it, then swap it in.
/// The in-file alternative (DROP the aliased b-trees and recreate) double-frees the shared overflow
/// page — the free-walk frees it once per referencing leaf — corrupting the freelist, so a fresh
/// file is the only path that verifies clean.
///
/// The original family is quarantined (renamed aside, never deleted) before the swap. A constraint
/// violation during the copy leaves it untouched and reports `NoRepair`; an unreadable table or a
/// failed swap refuses the store rather than replacing it with an empty one.
#[expect(clippy::too_many_lines)] // one linear boot-repair flow, split across helpers
async fn migrate_overflow_aliased_store(
    conn: Connection,
    root: &Path,
    db_path: &Path,
    name: &'static str,
    schema: &str,
) -> anyhow::Result<(RepairOutcome, Connection)> {
    let mut counts: Vec<(String, i64)> = Vec::new();
    let tables = match conn
        .query(
            &format!(
                "SELECT name FROM sqlite_master WHERE type='table' \
                 AND {USER_OBJECT_FILTER} ORDER BY rowid"
            ),
            (),
        )
        .await
    {
        Ok(t) => t,
        // An enumeration failure is an engine-level read problem, not proof the data is unreadable
        // — report-only, unlike the per-table read below.
        Err(e) => {
            let err = anyhow::anyhow!(e);
            if is_actionable_signal(&err) {
                return Err(err);
            }
            crate::boot::boot_diagnostic(format!(
                "store '{name}' cannot enumerate tables for the rebuild: {err} — left \
                 for operator review",
            ));
            return Ok((RepairOutcome::NoRepair, conn));
        }
    };
    for t in &tables {
        let tbl = match t.get::<String>(0) {
            Ok(tbl) => tbl,
            // sqlite_master.name is always TEXT; a non-string is an engine anomaly, so fail closed
            // rather than drop the table from the copy and verification.
            Err(e) => {
                crate::boot::boot_diagnostic(format!(
                    "store '{name}' table name is not text ({e}) — rebuild aborted; \
                     left for operator review",
                ));
                return Ok((RepairOutcome::NoRepair, conn));
            }
        };
        match count_table_rows(&conn, &tbl).await {
            Ok(count) => counts.push((tbl, count)),
            Err(e) => {
                // The data cannot be read, so the rebuild cannot preserve it: the store is refused,
                // never replaced. An actionable condition is the environment.
                let err = anyhow::anyhow!(e);
                return Err(if is_actionable_signal(&err) {
                    err
                } else {
                    err.context(format!("table '{tbl}' cannot be read"))
                });
            }
        }
    }

    let temp = std::path::PathBuf::from(format!(
        "{}{REBUILD_TEMP_MARKER}{}",
        db_path.display(),
        family_stamp()
    ));
    // Guard removes the temp family on every exit, including a turso panic mid-copy (absorbed by
    // open_store's catch_unwind).
    let _temp_guard = TempCleanup(&temp);
    let fresh = match Connection::open(&temp).await {
        Ok(f) => f,
        Err(e) if is_actionable_signal(&e) => return Err(e),
        Err(e) => {
            crate::boot::boot_diagnostic(format!(
                "store '{name}' rebuild store open failed: {e} — left for operator review",
            ));
            return Ok((RepairOutcome::NoRepair, conn));
        }
    };
    let migrated = migrate_schema_and_data(&conn, &fresh, &counts).await;
    let outcome = match migrated {
        Ok(()) => match fresh.quick_check().await {
            Ok(()) => checkpoint_rebuilt_before_swap(&fresh, name, root).await,
            Err(e) => Err(classify_migrate(e)),
        },
        Err(f) => Err(f),
    };
    drop(fresh); // release the fds before the temp cleanup / family swap
    if let Err(failure) = outcome {
        return match failure {
            MigrateFailure::Actionable(e) => Err(e),
            // The aliasing persists: the boot repair is the only path that acts on it, so a later
            // warranted start re-runs this rebuild before falling back to NoRepair — the signal to
            // intervene.
            MigrateFailure::Finding(msg) => {
                crate::boot::boot_diagnostic(format!(
                    "store '{name}' rebuild aborted: {msg} — original store preserved \
                     for operator review (no data changed)",
                ));
                Ok((RepairOutcome::NoRepair, conn))
            }
        };
    }

    drop(conn); // release the fds before the family rename
    if !quarantine_store_artifacts(db_path) {
        // A clobbering swap would destroy part of the original family without a forensic record —
        // never swap onto a partial quarantine. The temp guard cleans the migrated family. The main
        // renames first; main-in-place means the original main is preserved, main-moved means the
        // data is not at its path.
        crate::boot::boot_diagnostic(format!(
            "store '{name}' original family could not be fully quarantined — the \
             rebuild swap would clobber it without a forensic record; rebuild aborted, \
             migrated data discarded",
        ));
        return if db_path.exists() {
            crate::boot::boot_diagnostic(format!(
                "store '{name}' original family remains in place — left for operator \
                 review",
            ));
            open_with_schema(db_path, schema)
                .await
                .map(|reopened| (RepairOutcome::NoRepair, reopened))
        } else {
            crate::boot::boot_diagnostic(format!(
                "store '{name}' original family is in the quarantine and the store \
                 path is empty — boot aborted; recover from the quarantine and retry",
            ));
            Err(anyhow::anyhow!(
                "the rebuild aborted with the original family partially quarantined and the \
                 main file already moved — the store path was not rebuilt"
            ))
        };
    }
    // Main-file rename first; the `-wal` moves only when it succeeds. The fresh store is normally
    // TRUNCATE-checkpointed first, so its main file alone holds every row; when the pre-shrink gate
    // refused that, these two renames are the crash window that refusal accepts.
    let wal = wal_path(db_path);
    let temp_wal = wal_path(&temp);
    if let Err(e) = std::fs::rename(&temp, db_path) {
        // The swap cannot proceed: the store path is absent and the original family is in
        // quarantine. Bail loudly (the store's boot fails) instead of opening an empty store over
        // the abandoned migrated data; the temp guard discards it.
        return Err(anyhow::anyhow!(e).context(
            "the rebuild swap could not move the rebuilt store into place — migrated temp \
             family discarded; original family quarantined for recovery",
        ));
    }
    if temp_wal.exists()
        && let Err(e) = std::fs::rename(&temp_wal, &wal)
    {
        warn!(
            error = %e,
            from = %temp_wal.display(),
            to = %wal.display(),
            "rebuild swap sidecar rename failed",
        );
    }
    let reopened = match open_with_schema(db_path, schema).await {
        Ok(reopened) => reopened,
        Err(e) if is_actionable_signal(&e) => return Err(e),
        Err(e) => {
            // The reopened store failed — the quarantine holds the original.
            crate::boot::boot_diagnostic(format!(
                "store '{name}' rebuilt store reopen failed: {e} — original family is \
                 quarantined for recovery",
            ));
            return Err(e);
        }
    };
    // Post-swap verification: a genuine finding (integrity message or count mismatch) reports
    // loudly with its own diagnostic; a transient read error on the healthy swapped store stays at
    // warn level — "lost data" must not fire on the latter (it could prompt restoring the corrupt
    // original).
    let mut verified = true;
    let mut finding_reported = false;
    match reopened.quick_check().await {
        Ok(()) => {}
        Err(e) if is_actionable_signal(&e) => {
            warn!(error = %e, db = %name, "post-swap verification quick_check hit an actionable signal");
            verified = false;
        }
        Err(e) => {
            crate::boot::boot_diagnostic(format!(
                "store '{name}' rebuilt store failed post-swap quick_check ({e}) — \
                 original family is quarantined for recovery",
            ));
            verified = false;
            finding_reported = true;
        }
    }
    for (tbl, expected) in &counts {
        match count_table_rows(&reopened, tbl).await {
            // A read error is not proof of data loss — actionable signals warn transiently,
            // anything else is a genuine finding.
            Err(e) => {
                let err = anyhow::anyhow!(e);
                if is_actionable_signal(&err) {
                    verified = false;
                    warn!(
                        error = %err,
                        db = %name,
                        table = %tbl,
                        "post-swap counts verification query hit an actionable signal",
                    );
                } else {
                    crate::boot::boot_diagnostic(format!(
                        "store '{name}' post-swap verification counts query for table \
                         '{tbl}' failed ({err}) — verification incomplete; original \
                         family is quarantined for recovery",
                    ));
                    verified = false;
                    finding_reported = true;
                }
            }
            Ok(c) if c != *expected => {
                crate::boot::boot_diagnostic(format!(
                    "store '{name}' post-swap verification failed for table '{tbl}' \
                     (expected {expected} rows, found {c}) — the swap lost data; \
                     original family is quarantined for recovery",
                ));
                verified = false;
                finding_reported = true;
            }
            Ok(_) => {}
        }
    }
    if verified {
        info!(db = %name, "overflow-aliasing repaired: store rebuilt data-preservingly");
        Ok((RepairOutcome::Migrated, reopened))
    } else {
        // Transient read errors only (no finding above): the swap succeeded and the store is in
        // place — the periodic integrity round re-verifies it from here.
        if !finding_reported {
            warn!(db = %name, "post-swap verification incomplete (transient read errors) — store is in place; the periodic integrity round verifies it from here");
        }
        Ok((RepairOutcome::NoRepair, reopened))
    }
}

/// Fold the rebuilt store's WAL into the temp main file before the swap, so a crash between the
/// main and `-wal` renames cannot leave a valid-but-empty store (turso does not checkpoint on
/// close). The checkpoint is reclaiming, so it passes the pre-shrink gate first; a refused gate
/// skips it and those two renames remain the crash window. The gate checks the rebuilt TEMP file,
/// not the live store's.
async fn checkpoint_rebuilt_before_swap(
    conn: &Connection,
    name: &'static str,
    root: &Path,
) -> Result<(), MigrateFailure> {
    if !crate::db::shrink_gate::shrink_allowed(conn, name, Some(root)).await {
        return Ok(());
    }
    match conn.checkpoint_ungated().await {
        Ok(o) if o.is_complete() => Ok(()),
        Ok(o) => Err(MigrateFailure::Finding(format!(
            "rebuilt store checkpoint incomplete (busy={}, {} of {} frames)",
            o.busy, o.checkpointed_frames, o.log_frames,
        ))),
        Err(e) => Err(classify_migrate(e)),
    }
}

/// Failures of the overflow-aliasing rebuild, classified for the caller.
enum MigrateFailure {
    Actionable(anyhow::Error),
    /// Data-integrity finding (constraint violation) or any other non-actionable failure — report
    /// only; the original store is preserved.
    Finding(String),
}

/// Classify a rebuild-path error: actionable signals propagate, everything else is a report-only
/// finding (covers both `turso::Error` from the wrapper's query/execute and `anyhow::Error` from
/// checkpoint/quick_check).
fn classify_migrate<E: Into<anyhow::Error>>(e: E) -> MigrateFailure {
    let err = e.into();
    if is_actionable_signal(&err) {
        MigrateFailure::Actionable(err)
    } else {
        MigrateFailure::Finding(format!("{err:#}"))
    }
}

/// Build `INSERT INTO "…" VALUES (…)` for a row copy using positional placeholders
/// ([`sql_in_placeholders`]); `table_ref` is a bare identifier — the quotes are added here.
fn row_insert_sql(table_ref: &str, row: &Row) -> Result<(String, Vec<Value>), MigrateFailure> {
    let ncols = row.column_count();
    let mut vals = Vec::with_capacity(ncols);
    for c in 0..ncols {
        vals.push(row.get_value(c).map_err(classify_migrate)?);
    }
    Ok((
        format!(
            "INSERT INTO \"{table_ref}\" VALUES ({})",
            sql_in_placeholders(ncols)
        ),
        vals,
    ))
}

/// Replay the old store's schema (tables + indexes, creation order) into the fresh store and copy
/// every table's data row by row — two connections, the SQL engine being unable to reference the
/// old store from the fresh one. Counts are verified per table; a mismatch or constraint violation
/// is a data-integrity finding, not corruption.
async fn migrate_schema_and_data(
    old: &Connection,
    fresh: &Connection,
    counts: &[(String, i64)],
) -> Result<(), MigrateFailure> {
    let ddl_rows = old
        .query(
            &format!(
                "SELECT sql FROM sqlite_master \
                 WHERE sql IS NOT NULL \
                   AND {USER_OBJECT_FILTER} \
                 ORDER BY rowid"
            ),
            (),
        )
        .await
        .map_err(classify_migrate)?;
    for row in &ddl_rows {
        // sqlite_master.sql is always TEXT — a non-string is an engine anomaly; fail closed rather
        // than silently skipping the object (mirrors the counts loop's name handling).
        let ddl = row
            .get::<String>(0)
            .map_err(|e| MigrateFailure::Finding(format!("DDL replay row is not text ({e})")))?;
        fresh.execute(&ddl, ()).await.map_err(classify_migrate)?;
    }
    // sqlite_sequence (AUTOINCREMENT bookkeeping) is auto-created by the replayed DDLs; copying its
    // rows keeps the old watermark across the explicit-id copy, so deleted high ids are not
    // re-issued (surviving-rows tables; a fully-purged table restarts at 1, harmless).
    let has_sequence: i64 = old
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='sqlite_sequence'",
            (),
            |r| r.get::<i64>(0),
        )
        .await
        .map_err(classify_migrate)?;
    if has_sequence > 0 {
        let seq_rows = old
            .query("SELECT * FROM sqlite_sequence", ())
            .await
            .map_err(classify_migrate)?;
        for row in &seq_rows {
            let (sql, vals) = row_insert_sql("sqlite_sequence", row)?;
            fresh.execute(&sql, vals).await.map_err(classify_migrate)?;
        }
    }
    for (tbl, expected) in counts {
        let quoted = tbl.replace('"', "\"\"");
        // Full-table materialization: `SELECT *` collects every row before the copy loop — a
        // boot-time memory spike on large stores, accepted for this rare repair path.
        let rows = old
            .query(&format!("SELECT * FROM \"{quoted}\""), ())
            .await
            .map_err(classify_migrate)?;
        let tx = fresh.begin_tx().await.map_err(classify_migrate)?;
        let mut copied = 0i64;
        for row in &rows {
            let (sql, vals) = row_insert_sql(&quoted, row)?;
            tx.execute(&sql, vals).await.map_err(classify_migrate)?;
            copied += 1;
        }
        tx.commit().await.map_err(classify_migrate)?;
        if copied != *expected {
            return Err(MigrateFailure::Finding(format!(
                "table '{tbl}' copy count {copied} != pre-migration {expected}",
            )));
        }
    }
    Ok(())
}

/// DROP+CREATE fallback for a REINDEX that could not clear the desync: reproduce the index's
/// original DDL from `sqlite_master` (validated on the prod copy; clears desyncs REINDEX cannot).
async fn drop_create_index_fallback(
    conn: &Connection,
    name: &str,
    index: &str,
    quoted: &str,
) -> RepairOutcome {
    let ddl = conn
        .query_optional(
            "SELECT sql FROM sqlite_master WHERE type = 'index' AND name = ?",
            (index.to_string(),),
            |row| row.get::<String>(0),
        )
        .await
        .ok()
        .flatten();
    let Some(ddl) = ddl else {
        crate::boot::boot_diagnostic(format!(
            "store '{name}' index '{index}' DDL not found in sqlite_master — cannot \
             DROP+CREATE; left for operator review",
        ));
        return RepairOutcome::NoRepair;
    };
    // Transactional: `execute_batch` is autocommit per statement, so a failed rebuild would leave
    // the index permanently dropped. DROP+CREATE inside a tx rolls the DROP back when the CREATE
    // fails. The rollback is deferred: the dropped guard flags the connection and it fires at the
    // next detached access.
    let outcome = async {
        let tx = conn.begin_tx().await?;
        tx.execute_batch(&format!("DROP INDEX \"{quoted}\"; {ddl};"))
            .await?;
        tx.commit().await
    }
    .await;
    match outcome {
        Ok(()) if conn.quick_check().await.is_ok() => {
            info!(
                db = %name,
                index = %index,
                "class-B btree index desync repaired in place (DROP+CREATE)",
            );
            RepairOutcome::Repaired
        }
        Ok(()) => {
            // The batch committed but the post-rebuild quick_check is not clean (desync report or
            // the scan itself failed to run) — reported only; the store opens normally either way.
            crate::boot::boot_diagnostic(format!(
                "store '{name}' DROP+CREATE of '{index}' post-rebuild quick_check \
                 not clean — left for operator review",
            ));
            RepairOutcome::NoRepair
        }
        Err(repair_err) => {
            // The DROP is rolled back on the next connection operation (deferred) — the original
            // index is preserved, not dropped.
            crate::boot::boot_diagnostic(format!(
                "store '{name}' DROP+CREATE of '{index}' failed: {repair_err} — DROP \
                 rolled back on the next connection op, original index preserved; left \
                 for operator review",
            ));
            RepairOutcome::NoRepair
        }
    }
}

/// Extract the specific btree index name from a quick_check desync message (`wrong # of entries in
/// index <name>`). `None` for any other shape (overflow-aliasing, unreadable table — the FTS false
/// positive is already filtered).
fn desynced_index_name(msg: &str) -> Option<&str> {
    const PREFIX: &str = "wrong # of entries in index ";
    let rest = msg.strip_prefix(PREFIX)?;
    let end = rest.find(['\n', ';', '\r']).unwrap_or(rest.len());
    let name = &rest[..end];
    (!name.is_empty()).then_some(name)
}

/// WAL checkpoint mode — the engine's two compaction levels.
///
/// PASSIVE backfills frames without blocking readers or writers and never resets the shared frame
/// index, so the WAL keeps growing until a TRUNCATE runs (callers cap that growth). TRUNCATE resets
/// the frame index — the live-writer corruption vector — so it must pass the pre-shrink gate
/// ([`crate::db::shrink_gate`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CheckpointMode {
    Passive,
    Truncate,
}

impl CheckpointMode {
    fn from_truncate(truncate: bool) -> Self {
        if truncate {
            Self::Truncate
        } else {
            Self::Passive
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Passive => "PASSIVE",
            Self::Truncate => "TRUNCATE",
        }
    }
}

/// Move a store's whole artifact family (`db` + `-wal`) aside to a timestamped quarantine name.
/// Best-effort: a rename failure is logged, never fatal, and the quarantine copy is never deleted —
/// it is the forensic record. `false` when any existing file could not be moved, so a partial
/// quarantine aborts the migration with the un-moved files in place.
#[must_use]
pub(crate) fn quarantine_store_artifacts(db_path: &Path) -> bool {
    quarantine_family(db_path, &[(db_path, ""), (&wal_path(db_path), "-wal")])
}

/// Shared quarantine-family rename (timestamped, PID + seq-suffixed so it never clobbers an earlier
/// quarantine: the seq counter is process-local, so the PID disambiguates same-second renames from
/// other processes, where POSIX rename would silently overwrite the earlier forensic copy).
///
/// True when every existing source was moved aside: a partial quarantine means a later clobbering
/// rename would destroy part of the forensic record.
#[must_use]
fn quarantine_family(db_path: &Path, sources: &[(&Path, &str)]) -> bool {
    static QUARANTINE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let stamp = family_stamp();
    let seq = QUARANTINE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let base = if seq == 0 {
        format!(
            "{}.quarantine-{stamp}",
            db_path.file_name().unwrap_or_default().to_string_lossy()
        )
    } else {
        format!(
            "{}.quarantine-{stamp}-{seq}",
            db_path.file_name().unwrap_or_default().to_string_lossy()
        )
    };
    let mut complete = true;
    for (src, suffix) in sources {
        if !src.exists() {
            continue;
        }
        let dst = db_path.with_file_name(format!("{base}{suffix}"));
        if let Err(e) = std::fs::rename(src, &dst) {
            warn!(
                error = %e,
                from = %src.display(),
                to = %dst.display(),
                "Failed to quarantine store artifact",
            );
            complete = false;
        }
    }
    complete
}

/// Execute `work` within a transaction on `conn`, committing on success.
///
/// `action_label` is `&str` rather than `&'static str` so callers can include dynamic context;
/// `ticket_id` and `action_label` feed the structured warn-level logging on failure. Thin adapter
/// over [`with_tx_outcome`], committing whenever `work` returns `Ok`.
pub(crate) async fn with_tx(
    conn: &Connection,
    ticket_id: &str,
    action_label: &str,
    work: impl AsyncFnOnce(&TxGuard<'_>) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    with_tx_outcome(conn, ticket_id, action_label, async |tx| {
        work(tx).await?;
        Ok(true)
    })
    .await
    .map(|_| ())
}

/// Execute `work` within a transaction, letting the work choose the outcome via its return value.
///
/// `Ok(true)` commits. `Ok(false)` rolls back **without** a warning: the work deliberately aborted
/// and nothing must be written (the board layer's claim convention for expected no-ops, e.g. a CAS
/// phase-guard miss). `Err(e)` rolls back and logs the standard warn-level messages, including
/// `"{action_label}: transaction rolled back"`.
pub(crate) async fn with_tx_outcome(
    conn: &Connection,
    ticket_id: &str,
    action_label: &str,
    work: impl AsyncFnOnce(&TxGuard<'_>) -> anyhow::Result<bool>,
) -> anyhow::Result<bool> {
    let tx = conn
        .begin_tx()
        .await
        .map_err(|e| {
            warn!(
                ticket = %ticket_id,
                error = %e,
                "Failed to begin transaction for {action_label}",
            );
            e
        })
        .with_context(|| format!("Failed to begin transaction for {action_label}"))?;

    match work(&tx).await {
        Ok(true) => {
            tx.commit()
                .await
                .map_err(|e| {
                    warn!(
                        ticket = %ticket_id,
                        error = %e,
                        "Failed to commit transaction for {action_label}",
                    );
                    e
                })
                .with_context(|| format!("Failed to commit transaction for {action_label}"))?;
            Ok(true)
        }
        Ok(false) => {
            tx.rollback()
                .await
                .map_err(|e| {
                    warn!(
                        ticket = %ticket_id,
                        error = %e,
                        "Transaction rollback also failed for {action_label}",
                    );
                    e
                })
                .with_context(|| format!("Failed to roll back transaction for {action_label}"))?;
            Ok(false)
        }
        Err(e) => {
            if let Err(rollback_err) = tx.rollback().await {
                warn!(
                    ticket = %ticket_id,
                    error = %rollback_err,
                    "Transaction rollback also failed for {action_label}",
                );
            }
            warn!(
                ticket = %ticket_id,
                error = %e,
                "{action_label}: transaction rolled back",
            );
            Err(e.context(format!("{action_label}: transaction rolled back")))
        }
    }
}

/// Retries a transaction that lost its snapshot to the periodic WAL checkpoint
/// ([`turso::Error::BusySnapshot`]); the checkpoint is quick, so a short bounded backoff absorbs
/// the race.
const BUSY_SNAPSHOT_RETRIES: usize = 4;
const BUSY_SNAPSHOT_RETRY_DELAY: Duration = Duration::from_millis(100);

/// Run `work` in a transaction on `conn`, retrying the whole transaction on the engine's
/// stale-snapshot conflict ([`turso::Error::BusySnapshot`]). Each failed attempt is rolled back
/// explicitly — the engine leaves the transaction open on that error — so the deferred-rollback
/// warning is never armed by a retry. Any other error returns immediately.
///
/// `work` returns a boxed future because async closures cannot be higher-ranked over the
/// transaction guard while remaining `Send`.
pub(crate) async fn with_busy_snapshot_retry<T, F>(
    conn: &Connection,
    mut work: F,
) -> anyhow::Result<T>
where
    T: Send + 'static,
    F: for<'a, 'b> FnMut(
        &'a TxGuard<'b>,
    )
        -> std::pin::Pin<Box<dyn Future<Output = anyhow::Result<T>> + Send + 'a>>,
{
    let mut remaining = BUSY_SNAPSHOT_RETRIES;
    loop {
        let tx = match conn.begin_tx().await {
            Ok(tx) => tx,
            Err(e) if is_busy_snapshot_error(&e) && remaining > 0 => {
                remaining -= 1;
                tokio::time::sleep(BUSY_SNAPSHOT_RETRY_DELAY).await;
                continue;
            }
            Err(e) => return Err(e.into()),
        };
        let outcome = match work(&tx).await {
            Ok(value) => tx
                .commit()
                .await
                .map(|()| value)
                .map_err(anyhow::Error::from),
            Err(e) => {
                if let Err(rollback_err) = tx.rollback().await {
                    return Err(
                        e.context(format!("transaction rollback also failed: {rollback_err}"))
                    );
                }
                Err(e)
            }
        };
        match outcome {
            Ok(value) => return Ok(value),
            Err(e) if is_busy_snapshot(&e) && remaining > 0 => {
                remaining -= 1;
                tracing::debug!(
                    attempt = BUSY_SNAPSHOT_RETRIES - remaining,
                    error = %format!("{e:#}"),
                    "Transaction hit BusySnapshot — rolled back, retrying"
                );
                tokio::time::sleep(BUSY_SNAPSHOT_RETRY_DELAY).await;
            }
            Err(e) => return Err(e),
        }
    }
}

#[must_use]
fn family_stamp() -> String {
    format!(
        "{}-{}",
        Utc::now().format("%Y%m%dT%H%M%SZ"),
        std::process::id()
    )
}

#[cfg(test)]
pub(crate) mod test_support {
    use std::path::Path;
    use std::process::Command;

    use anyhow::{Context, Result, ensure};

    use super::wal_guard::WAL_HEADER_BYTES;
    use super::{Connection, TICKETS_FTS_INDEX_NAME, now, params};

    pub(crate) async fn insert_fts_ticket(conn: &Connection, id: &str, title: &str) {
        conn.execute(
            "INSERT INTO tickets (id, title, description, workspace_name, created_at, updated_at) \
             VALUES (?1, ?2, 'desc', 'ws', ?3, ?3)",
            params![id.to_string(), title.to_string(), now()],
        )
        .await
        .unwrap();
    }

    pub(crate) fn fts_corruption_ddl() -> String {
        format!(
            "DROP INDEX {TICKETS_FTS_INDEX_NAME}; \
             CREATE INDEX {TICKETS_FTS_INDEX_NAME} ON tickets(title);"
        )
    }

    pub(crate) fn assert_not_quarantined(dir: &std::path::Path, what: &str) {
        let quarantined: Vec<String> = std::fs::read_dir(dir)
            .expect("read the store dir")
            .filter_map(std::result::Result::ok)
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.contains("quarantine-"))
            .collect();
        assert!(
            quarantined.is_empty(),
            "{what} must not be quarantined, found: {quarantined:?}"
        );
    }

    const PAGE_1_DATABASE_SIZE_OFFSET: u64 = 28;

    /// A real page and one row that must survive: a checkpoint shrinking to nothing destroys data.
    const FIXTURE_SCHEMA: &str = "CREATE TABLE fixture (id INTEGER PRIMARY KEY, v TEXT);";
    const FIXTURE_ROW: &str = "INSERT INTO fixture (v) VALUES ('data')";

    /// Schema plus one row; turso checkpoints nothing on drop, so the frames stay in the `-wal`.
    async fn create_fixture_store(db_path: &Path) {
        let conn = super::open_with_schema(db_path, FIXTURE_SCHEMA)
            .await
            .expect("create the shrink-gate fixture store");
        conn.execute(FIXTURE_ROW, ())
            .await
            .expect("insert the shrink-gate fixture row");
        drop(conn);
    }

    /// Page-1 header declares no pages, so `PRAGMA page_count` is 0 while the rows still read.
    pub(crate) async fn build_zero_page_count_store(db_path: &Path) {
        use std::io::{Seek, SeekFrom, Write};

        let conn = super::open_with_schema(db_path, FIXTURE_SCHEMA)
            .await
            .expect("create the shrink-gate fixture store");
        conn.execute(FIXTURE_ROW, ())
            .await
            .expect("insert the shrink-gate fixture row");
        conn.checkpoint_ungated()
            .await
            .expect("truncate-checkpoint the shrink-gate fixture store");
        drop(conn);

        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .open(db_path)
            .expect("open the shrink-gate fixture store to patch its page-1 header");
        file.seek(SeekFrom::Start(PAGE_1_DATABASE_SIZE_OFFSET))
            .expect("seek to the page-1 database-size field");
        file.write_all(&0u32.to_be_bytes())
            .expect("zero the page-1 database-size field");
    }

    pub(crate) async fn build_empty_main_file_store(db_path: &Path) {
        create_fixture_store(db_path).await;
        let wal = super::wal_path(db_path);
        let wal_bytes = std::fs::metadata(&wal)
            .expect("the fixture store must leave a journal")
            .len();
        assert!(
            wal_bytes > WAL_HEADER_BYTES,
            "the fixture must leave committed frames in its journal, found {wal_bytes} bytes",
        );
        std::fs::OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(db_path)
            .expect("truncate the fixture's main file");
    }

    pub(crate) async fn page_count(conn: &Connection) -> i64 {
        conn.query_row("PRAGMA page_count;", (), |r| r.get::<i64>(0))
            .await
            .expect("ask the fixture store for its page count")
    }

    pub(crate) const PROBES: [(&str, &str); 2] = [
        ("read", "SELECT count(*) FROM sqlite_schema;"),
        (
            "write",
            "CREATE TABLE lock_probe (x); INSERT INTO lock_probe VALUES (1);",
        ),
    ];

    pub(crate) fn sqlite3_available() -> bool {
        Command::new("sqlite3")
            .arg("--version")
            .output()
            .is_ok_and(|output| output.status.success())
    }

    /// Require a lock/busy refusal: a lost lock also exits non-zero, on unparseable FTS DDL.
    pub(crate) fn probe_store(store: &Path, sql: &str) -> Result<String> {
        let output = Command::new("sqlite3")
            .arg(store)
            .arg(sql)
            .output()
            .with_context(|| format!("spawning sqlite3 to probe {}", store.display()))?;
        let refusal = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        ensure!(
            !output.status.success(),
            "sqlite3 was NOT refused by {} (exit {}) — the store is unlocked: {}",
            store.display(),
            output.status,
            refusal.trim(),
        );
        let lower = refusal.to_lowercase();
        ensure!(
            lower.contains("locked") || lower.contains("busy"),
            "sqlite3 was refused by {} without a lock/busy error — the failure is not the lock: {}",
            store.display(),
            refusal.trim(),
        );
        Ok(refusal
            .lines()
            .next()
            .unwrap_or_default()
            .trim()
            .to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_support::{assert_not_quarantined, fts_corruption_ddl, insert_fts_ticket};

    /// Guard: only [`crate::db::store`] may construct a store handle, and only it and the read-only
    /// debug CLI may arm the per-statement limit.
    ///
    /// [`crate::db::Connection`] centralises the experimental flags, the per-connection settings,
    /// the per-statement limit, the writing connection's serialization, the reader pool and
    /// dangling-transaction handling; a handle built elsewhere has none of them and the limit would
    /// be silently disarmed. The debug CLI (`src/db/debug.rs`) is the documented exception, and
    /// only for the limit: it opens read-only with no lock
    /// (`OpenFlags::ReadOnly | OpenFlags::NoLock`) and steps statements synchronously. A
    /// source-scanning tripwire, not a security boundary.
    #[test]
    fn store_handle_creation_and_the_statement_limit_are_confined() {
        // Spelled in halves: this file is scanned too, so a literal must not match itself.
        const PATTERNS: [(&str, &[&str]); 4] = [
            (concat!("TursoDatabase", "::new("), &["src/db/store.rs"]),
            (concat!("Builder", "::new_local", "("), &[]),
            (concat!("core::Database", "::open"), &["src/db/debug.rs"]),
            (
                concat!("set_query_timeout", "("),
                &["src/db/store.rs", "src/db/debug.rs"],
            ),
        ];

        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let files = crate::util::test::rs_files_under(&manifest_dir.join("src"));

        let mut violations: Vec<(String, &'static str)> = Vec::new();
        for file in files {
            let rel = crate::util::test::rel_source_path(manifest_dir, &file);
            let content = std::fs::read_to_string(&file).expect("read source file");
            let code_only: String = content
                .lines()
                .filter(|line| !line.trim_start().starts_with("//"))
                .collect::<Vec<_>>()
                .join("\n");
            for (pattern, allowed) in PATTERNS {
                if !allowed.contains(&rel.as_str()) && code_only.contains(pattern) {
                    violations.push((rel.clone(), pattern));
                }
            }
        }

        assert!(
            violations.is_empty(),
            "a store handle was built, or the per-statement limit armed, outside the \
             connection layer and the debug CLI.\n\
             All database access must go through crate::db::Connection (db/mod.rs), whose \
             handles come from db/store.rs — the only place a store handle is built and the \
             limit armed;\n\
             the debug CLI (db/debug.rs) is the only documented exception, and only for the \
             limit on the connection it opens itself.\n\
             Violations: {violations:#?}"
        );
    }

    /// Guard: no runtime statement uses the engine's `INSERT … ON CONFLICT … DO UPDATE` form.
    ///
    /// On turso 0.8.3 it aborts under change capture with a record-decode error once the target row
    /// sits on a page with free space, and the failure is layout-dependent — a densely written row
    /// will not reproduce it. The migration catalog is the one exception: it runs before capture.
    #[test]
    fn the_engine_upsert_form_is_confined_to_the_migration_catalog() {
        let form = concat!("DO ", "UPDATE");
        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut violations: Vec<String> = Vec::new();
        for file in crate::util::test::rs_files_under(&manifest_dir.join("src")) {
            let rel = crate::util::test::rel_source_path(manifest_dir, &file);
            if rel == "src/db/migrations.rs" {
                continue;
            }
            let content = std::fs::read_to_string(&file).expect("read source file");
            if content
                .lines()
                .any(|line| !line.trim_start().starts_with("//") && line.contains(form))
            {
                violations.push(rel);
            }
        }
        assert!(
            violations.is_empty(),
            "a statement outside the migration catalog uses `ON CONFLICT … {form}`.\n\
             Use Connection::upsert_row (db/mod.rs) — update first, insert only to create — \
             which is the form that works under change capture.\n\
             Violations: {violations:#?}"
        );
    }

    /// Guard: the in-memory temp-store setting is applied on EVERY turso connection the application
    /// opens.
    ///
    /// P0 incident (2026-08-17): a missing pinned temp root failed every statement whose plan has
    /// eager temp-file opcodes and every sorter spill with "I/O error (tempdir): entity not found".
    /// The carriers do NOT share one opening path, so this tripwire reads each one's body.
    #[test]
    fn in_memory_temp_store_applied_on_every_opening_path() {
        const PRAGMA: &str = "PRAGMA temp_store = MEMORY";
        const CARRIERS: [(&str, &str); 3] = [
            ("src/db/mod.rs", "pub async fn open(path: &Path)"),
            ("src/db/mod.rs", "async fn read_only_connection("),
            ("src/db/debug.rs", "pub(crate) fn connect_readonly("),
        ];

        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut violations: Vec<String> = Vec::new();
        for (file, header) in CARRIERS {
            let path = manifest_dir.join(file);
            let content =
                std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {file}: {e}"));
            let code_only: String = content
                .lines()
                .filter(|line| !line.trim_start().starts_with("//"))
                .collect::<Vec<_>>()
                .join("\n");
            let body = function_body(&code_only, header).unwrap_or_else(|| {
                panic!("{file}: no function body found at `{header}` — the carrier moved")
            });
            if !body.contains(PRAGMA) {
                violations.push(format!(
                    "{file}: `{header}…` no longer applies the in-memory temp-store \
                     setting (missing `{PRAGMA}` in its own body).\n\
                     The missing-temp-root guarantee requires the writing connection \
                     to set it itself and every read-only connection of a store — the \
                     readers and the maintenance connection — to be made by \
                     `read_only_connection`, which sets it; the debug CLI's own \
                     opening path sets it too."
                ));
            }
        }

        assert!(
            violations.is_empty(),
            "in-memory temp-store regression guard failed:\n{}",
            violations.join("\n\n")
        );
    }

    fn function_body<'a>(code: &'a str, header: &str) -> Option<&'a str> {
        let start = code.find(header)?;
        let line_start = code[..start].rfind('\n').map_or(0, |i| i + 1);
        let indent = code[line_start..].chars().take_while(|c| *c == ' ').count();
        let close = format!("\n{}}}", " ".repeat(indent));
        let rest = &code[start..];
        Some(&rest[..rest.find(&close)?])
    }

    /// A plausible-shaped real store with content damage must refuse, never be quarantined or
    /// recreated: the scan errors with a `StoreRefusal` and leaves the main file as it was.
    #[tokio::test]
    async fn existing_corrupt_store_is_refused_not_recreated() {
        let tmp = tempfile::TempDir::new().expect("temp dir for test");
        let root = tmp.path();
        {
            let conn = open_consolidated_store(root)
                .await
                .expect("build a real product store");
            conn.checkpoint_ungated()
                .await
                .expect("checkpoint the fixture store");
        }
        let db_path = store_db_path(root, CONSOLIDATED_DB_NAME);
        let bytes = std::fs::read(&db_path).unwrap();
        assert!(bytes.len() > 8192, "fixture needs a multi-page core.db");
        let mut corrupted = bytes.clone();
        corrupted[4096..8192].fill(0); // zero the page-2 b-tree page
        std::fs::write(&db_path, &corrupted).unwrap();

        let err = open_and_repair_for_test(root, &db_path, CONSOLIDATED_DB_NAME, "")
            .await
            .expect_err("a content-damaged store must be refused");
        assert!(
            err.downcast_ref::<StoreRefusal>().is_some(),
            "expected a StoreRefusal, got: {err:#}"
        );
        assert_eq!(
            std::fs::read(&db_path).unwrap(),
            corrupted,
            "the refused store's main file must be unchanged"
        );
        assert_not_quarantined(db_path.parent().unwrap(), "a refused store");
    }

    #[tokio::test]
    async fn uncheckpointed_journal_warrants_the_open_scan() {
        let tmp = tempfile::TempDir::new().expect("temp dir for test");
        let root = tmp.path();
        let db_path = store_db_path(root, CONSOLIDATED_DB_NAME);
        {
            let conn = open_consolidated_store(root)
                .await
                .expect("build a real product store");
            insert_fts_ticket(&conn, "t-1", "Important bug fix one").await;
            conn.execute_batch(&fts_corruption_ddl()).await.unwrap();
        }
        assert!(
            wal_guard::wal_size(&db_path) > wal_guard::WAL_HEADER_BYTES,
            "the fixture must leave frames in the journal, not just its header"
        );

        let conn = open_store(root, CONSOLIDATED_DB_NAME)
            .await
            .expect("the store opens");
        assert!(
            is_fts_index(&conn, TICKETS_FTS_INDEX_NAME).await,
            "an unclean previous end must reach the scan that repairs the index"
        );

        conn.execute_batch(&fts_corruption_ddl()).await.unwrap();
        conn.checkpoint_ungated()
            .await
            .expect("truncate the journal");
        drop(conn);
        assert_eq!(
            wal_guard::wal_size(&db_path),
            0,
            "a clean exit leaves no journal behind"
        );

        let conn = open_store(root, CONSOLIDATED_DB_NAME)
            .await
            .expect("the store opens");
        assert!(
            !is_fts_index(&conn, TICKETS_FTS_INDEX_NAME).await,
            "a clean start runs no scan, so nothing repairs an index it was not told to"
        );
    }

    /// The runtime integrity record must not file an unknown (report-only) quick_check signature as
    /// damage, but must file every signature the boot path acts on.
    #[test]
    fn only_unrecognised_integrity_signatures_are_tolerated() {
        assert!(is_tolerated_integrity_report(&[
            "row 5 missing from index idx_x".to_string(),
        ]));
        assert!(!is_tolerated_integrity_report(&[
            "wrong # of entries in index idx_phase".to_string(),
        ]));
        assert!(!is_tolerated_integrity_report(&[
            "Invalid page type: page 7".to_string(),
        ]));
        assert!(is_tolerated_integrity_report(&[]));
    }

    /// turso rolls back DDL: the class-B DROP+CREATE fallback wraps the pair in a transaction
    /// because `execute_batch` is autocommit per statement — a failed rebuild must leave the
    /// original index in place. Covers both rollback paths: the explicit one and the production
    /// failure path (guard dropped without commit → deferred ROLLBACK on the next connection op).
    #[tokio::test]
    async fn transactional_ddl_rollback_preserves_dropped_index() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = open_with_schema(
            &tmp.path().join("t.db"),
            "CREATE TABLE t (a TEXT, b TEXT); \
             INSERT INTO t VALUES ('1', 'x'), ('1', 'y'); \
             CREATE UNIQUE INDEX u ON t(b);",
        )
        .await
        .expect("open test store");
        let tx = conn.begin_tx().await.expect("begin tx");
        let err = tx
            .execute_batch("DROP INDEX u; CREATE UNIQUE INDEX u2 ON t(a);")
            .await
            .expect_err("CREATE UNIQUE on duplicated data must fail");
        assert!(
            format!("{err}").to_lowercase().contains("unique"),
            "expected a constraint violation, got: {err}"
        );
        tx.rollback().await.expect("rollback");
        {
            let tx = conn.begin_tx().await.expect("begin tx");
            let err = tx
                .execute_batch("DROP INDEX u; CREATE UNIQUE INDEX u2 ON t(a);")
                .await
                .expect_err("CREATE UNIQUE on duplicated data must fail");
            assert!(
                format!("{err}").to_lowercase().contains("unique"),
                "expected a constraint violation, got: {err}"
            );
        }
        let names: Vec<String> = conn
            .query_map_strict(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND name IN ('u', 'u2')",
                (),
                |row| row.get::<String>(0),
            )
            .await
            .expect("query sqlite_master");
        assert_eq!(names, vec!["u".to_string()], "original index must survive");
        conn.quick_check()
            .await
            .expect("store must be consistent after the rollback");
        let n: i64 = conn
            .query_row("SELECT COUNT(*) FROM t INDEXED BY u", (), |row| {
                row.get::<i64>(0)
            })
            .await
            .expect("INDEXED BY must resolve");
        assert_eq!(n, 2);
    }

    async fn open_orphan_tx_store() -> (tempfile::TempDir, Connection) {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = open_with_schema(&tmp.path().join("t.db"), "CREATE TABLE t (a INTEGER);")
            .await
            .expect("open test store");
        (tmp, conn)
    }

    async fn orphan_tx_rows(conn: &Connection) -> Vec<i64> {
        conn.query_map_strict("SELECT a FROM t ORDER BY a", (), |row| row.get::<i64>(0))
            .await
            .expect("query t")
    }

    /// Autocommit read on the raw connection: a public access would roll the dangling tx back.
    async fn orphan_tx_autocommit(conn: &Connection) -> bool {
        conn.conn.lock().await.is_autocommit()
    }

    #[tokio::test]
    async fn an_abandoned_transaction_is_rolled_back_before_the_connection_is_reused() {
        let (_tmp, conn) = open_orphan_tx_store().await;

        {
            let tx = conn.begin_tx().await.expect("begin tx");
            tx.execute("INSERT INTO t VALUES (1)", ())
                .await
                .expect("insert in the abandoned tx");
        }
        assert!(
            conn.has_dangling_tx.load(Ordering::SeqCst),
            "an abandoned transaction must leave the deferred arm set"
        );

        conn.execute("INSERT INTO t VALUES (2)", ())
            .await
            .expect("write after the abandon");
        assert_eq!(
            orphan_tx_rows(&conn).await,
            vec![2],
            "the abandoned insert must be rolled back, not committed into the new one"
        );
        assert!(
            orphan_tx_autocommit(&conn).await,
            "the connection must be in autocommit before it is reused"
        );
    }

    /// A transaction that loses its snapshot to a concurrent WAL checkpoint is retried after an
    /// explicit rollback: the first attempt's writes are gone, the retry commits, and the
    /// deferred-rollback arm is never set.
    #[tokio::test]
    async fn busy_snapshot_transaction_is_rolled_back_and_retried() {
        let (_tmp, conn) = open_orphan_tx_store().await;
        let mut attempts = 0;
        let committed = with_busy_snapshot_retry(&conn, |tx| {
            attempts += 1;
            let attempt = attempts;
            Box::pin(async move {
                tx.execute("INSERT INTO t VALUES (1)", ()).await?;
                if attempt == 1 {
                    return Err(anyhow::Error::new(turso::Error::BusySnapshot(
                        "snapshot stale".to_string(),
                    )));
                }
                Ok(attempt)
            })
        })
        .await
        .expect("the retry must succeed");
        assert_eq!(committed, 2);
        assert_eq!(
            orphan_tx_rows(&conn).await,
            vec![1],
            "the first attempt's insert must have been rolled back"
        );
        assert!(
            !conn.has_dangling_tx.load(Ordering::SeqCst),
            "a retried transaction must not arm the deferred rollback"
        );
        assert!(
            orphan_tx_autocommit(&conn).await,
            "the connection must be back in autocommit"
        );
    }

    #[test]
    fn nothing_a_reader_refuses_survives_the_debug_validator() {
        for sql in [
            "BEGIN",
            "COMMIT",
            "SAVEPOINT s",
            "RELEASE s",
            "ATTACH DATABASE 'other.db' AS other",
            "DETACH other",
            "PRAGMA wal_checkpoint(TRUNCATE)",
            "PRAGMA [wal_checkpoint]",
            "PRAGMA journal_mode=WAL",
            "PRAGMA query_only = 0",
            "PRAGMA user_version = 5",
            "PRAGMA [user_version] = 5",
            ";;  PRAGMA [wal_checkpoint]",
            "PRAGMA not_a_pragma",
        ] {
            let reason =
                reader_refusal(sql).unwrap_or_else(|| panic!("a reader must refuse '{sql}'"));
            assert!(
                crate::db::debug::validate_read_only(sql).is_err(),
                "the validator must refuse what a reader refuses: '{sql}' ({reason})"
            );
        }
        for sql in [
            "SELECT 1",
            "SELECT * FROM tickets",
            "SELECT 'DROP TABLE tickets'",
            "PRAGMA quick_check",
            "PRAGMA integrity_check(1)",
            "PRAGMA table_info(tickets)",
            "PRAGMA [table_info](tickets)",
            "PRAGMA table_info = tickets",
            "PRAGMA table_info('a=b')",
            "PRAGMA \"quick_check\"",
            "PRAGMA `stats`",
            "PRAGMA foreign_key_list(tickets)",
            "PRAGMA page_size(8192)",
            "SELECT \"PRAGMA\" FROM t",
            ";;SELECT 1",
        ] {
            assert!(
                reader_refusal(sql).is_none(),
                "'{sql}' is a read a reader must serve"
            );
            assert!(
                crate::db::debug::validate_read_only(sql).is_ok(),
                "'{sql}' must pass the validator"
            );
        }
    }

    async fn open_reader_store() -> (tempfile::TempDir, Connection) {
        let tmp = tempfile::TempDir::new().expect("temp dir for test");
        let conn = open_consolidated_store(tmp.path())
            .await
            .expect("open a store with reader connections");
        (tmp, conn)
    }

    #[tokio::test]
    async fn a_change_routed_to_a_reader_is_refused_loudly() {
        let (_tmp, conn) = open_reader_store().await;
        conn.execute_batch("CREATE TABLE reader_probe (id INTEGER)")
            .await
            .expect("create the probe table");
        for sql in [
            "BEGIN",
            "COMMIT",
            "SAVEPOINT s",
            "RELEASE s",
            "ATTACH DATABASE 'other.db' AS other",
            "PRAGMA wal_checkpoint(TRUNCATE);",
            "PRAGMA query_only = 0;",
            ";;PRAGMA wal_checkpoint(TRUNCATE);",
            ";;PRAGMA query_only = 0;",
        ] {
            let err = conn
                .query(sql, ())
                .await
                .expect_err("a change must not be served by a reader");
            assert!(
                err.to_string()
                    .contains("refused on a read-only connection"),
                "'{sql}' must be refused by the reader entry, got: {err}"
            );
        }
        assert!(
            conn.query("INSERT INTO reader_probe VALUES (1)", ())
                .await
                .is_err(),
            "a write statement must be refused on a reader"
        );
        let bracketed = conn
            .query("PRAGMA [wal_checkpoint];", ())
            .await
            .expect_err("a bracketed pragma name must not slip past the guard");
        assert!(
            bracketed.to_string().contains("wal_checkpoint"),
            "the refusal must name the pragma it runs, got: {bracketed}"
        );
        assert!(
            !conn
                .query("PRAGMA [table_info](tickets);", ())
                .await
                .expect("a bracketed read pragma must be served")
                .is_empty(),
            "the bracketed form of a listed pragma is that pragma"
        );
        assert_eq!(conn.query("SELECT 1", ()).await.expect("a read").len(), 1);
        assert!(
            conn.query("SELECT count(*) FROM reader_probe", ())
                .await
                .expect("a read")
                .first()
                .is_some_and(|row| {
                    row.get_value(0)
                        .is_ok_and(|v| v.as_integer().copied() == Some(0))
                }),
            "no refused statement may have changed the store"
        );
        conn.execute("INSERT INTO reader_probe VALUES (1)", ())
            .await
            .expect("a change on the writing connection still lands");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_read_inside_a_transaction_goes_through_the_transaction() {
        let (_tmp, conn) = open_reader_store().await;
        conn.execute_batch("CREATE TABLE reader_probe (id INTEGER)")
            .await
            .expect("create the probe table");
        let (tx_open, opened) = tokio::sync::oneshot::channel::<()>();
        let (release, released) = tokio::sync::oneshot::channel::<()>();
        let holder = conn.clone();
        let holder_task = tokio::spawn(async move {
            let tx = holder.begin_tx().await.expect("begin tx");
            tx.execute("INSERT INTO reader_probe VALUES (7)", ())
                .await
                .expect("write in the transaction");
            let own = tx
                .query("SELECT id FROM reader_probe", ())
                .await
                .expect("the transaction's own read")
                .len();
            let refused = holder
                .query("SELECT id FROM reader_probe", ())
                .await
                .expect_err("a read of the transaction's own work must go through it");
            tx_open.send(()).expect("the test is still listening");
            released.await.expect("the test releases the transaction");
            tx.commit().await.expect("commit");
            (own, refused.to_string())
        });
        opened.await.expect("the transaction must open");
        let elsewhere = tokio::spawn({
            let conn = conn.clone();
            async move { conn.query("SELECT id FROM reader_probe", ()).await }
        })
        .await
        .expect("the other task must read")
        .expect("the unrelated read must be served");
        assert!(
            elsewhere.is_empty(),
            "an unrelated read sees committed state, never the transaction's own write"
        );
        release.send(()).expect("the holder is still listening");
        let (own, refusal) = holder_task.await.expect("the holder must finish");
        assert_eq!(
            own, 1,
            "the transaction must read its own uncommitted write"
        );
        assert!(
            refusal.contains("must be served by the transaction itself"),
            "got: {refusal}"
        );
        assert_eq!(
            conn.query("SELECT id FROM reader_probe", ())
                .await
                .expect("read after the commit")
                .len(),
            1
        );
    }

    #[tokio::test]
    async fn a_checkpoint_blocked_by_a_reader_is_a_deferral() {
        let (_tmp, conn) = open_reader_store().await;
        conn.execute_batch("CREATE TABLE reader_probe (id INTEGER)")
            .await
            .expect("create the probe table");
        for id in 0..8i64 {
            conn.execute("INSERT INTO reader_probe VALUES (?1)", params![id])
                .await
                .expect("write a frame");
        }
        let reader = crate::util::with_block_in_place(|| conn.readers.db.connect())
            .expect("connect a held reader");
        let mut rows = reader
            .query("SELECT id FROM reader_probe ORDER BY id LIMIT 1", ())
            .expect("a held read must be admitted");
        assert!(
            rows.next().await.expect("step the held read").is_some(),
            "the held read must produce a row"
        );
        let blocked = conn.checkpoint_ungated().await;
        assert!(
            blocked.is_err(),
            "a compaction blocked by a reading position must not look like a completed one: {blocked:?}"
        );
        drop(rows);
        let retried = conn
            .checkpoint_ungated()
            .await
            .expect("the compaction must go through once the reader is done");
        assert!(retried.is_complete());
    }

    /// Synthesize overflow-aliasing corruption on a closed store: patch one index leaf cell's
    /// overflow pointer to another cell's overflow page so two entries share a chain (turso's "Page
    /// N referenced multiple times"). The 4-byte pointer sits `local - 4` bytes after the value
    /// prefix, `local` being turso's spill threshold `((usable-12)*32/255)-23`.
    fn synthesize_overflow_aliasing(db_path: &Path) -> u32 {
        let file = std::fs::read(db_path).unwrap();
        let page_size = u16::from_be_bytes([file[16], file[17]]) as usize;
        let local = ((page_size - 12) * 32 / 255) - 23;
        let find = |file: &[u8], prefix: &[u8], rowid_serial: u8| -> (usize, u32) {
            for i in 0..file.len().saturating_sub(prefix.len() + 12) {
                if &file[i..i + prefix.len()] == prefix
                    && file[i - 4..i] == [0x04, 0x9f, 0x3b, rowid_serial]
                {
                    let ptr =
                        u32::from_be_bytes(file[i + local - 4..i + local].try_into().unwrap());
                    return (i, ptr);
                }
            }
            panic!(
                "index cell for {:?} not found",
                String::from_utf8_lossy(prefix)
            );
        };
        let (_, shared) = find(&file, b"v04000-", 0x02); // rowid 4001 → 16-bit serial
        let (patch_at, _) = find(&file, b"v00000-", 0x09); // rowid 1 → constant serial 9
        let mut file = file;
        file[patch_at + local - 4..patch_at + local].copy_from_slice(&shared.to_be_bytes());
        std::fs::write(db_path, &file).unwrap();
        shared
    }

    /// Overflow-page index, checkpointed afresh: a writer's own checkpoint leaves its last frames.
    async fn build_aliasing_candidate(
        db_path: &Path,
        schema: &str,
        extra_row: Option<(&str, i64)>,
    ) {
        {
            let conn = open_with_schema(db_path, schema).await.unwrap();
            for i in 0..5000i32 {
                let mut big = format!("v{i:05}-");
                big.push_str(&"q".repeat(2000));
                conn.execute(
                    "INSERT INTO t (v, n) VALUES (?1, 1);",
                    turso::params![big.clone()],
                )
                .await
                .unwrap();
            }
            if let Some((v, n)) = extra_row {
                conn.execute("PRAGMA ignore_check_constraints = ON;", ())
                    .await
                    .unwrap();
                conn.execute(
                    "INSERT INTO t (v, n) VALUES (?1, ?2);",
                    turso::params![v, n],
                )
                .await
                .unwrap();
                conn.execute("PRAGMA ignore_check_constraints = OFF;", ())
                    .await
                    .unwrap();
            }
            drop(conn);
        }
        {
            let conn = Connection::open(db_path).await.unwrap();
            conn.checkpoint_ungated().await.unwrap();
            drop(conn);
        }
    }

    /// A constraint violation during the data copy is a data-integrity finding, not corruption: the
    /// rebuild aborts report-only and the original store is preserved for operator review.
    ///
    /// `#[ignore]` by default (real page surgery on a multi-MB fixture).
    #[ignore = "performs real overflow-page DB surgery on a multi-MB fixture (~4 s); runs only when explicitly invoked"]
    #[tokio::test]
    async fn overflow_aliasing_rebuild_constraint_finding_aborts() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        let db_path = store_db_path(root, "board");
        std::fs::create_dir_all(db_path.parent().unwrap()).unwrap();
        let schema = "CREATE TABLE IF NOT EXISTS t (id INTEGER PRIMARY KEY, v TEXT NOT NULL, \
                      n INTEGER NOT NULL CHECK (n < 50)); \
                      CREATE INDEX IF NOT EXISTS idx_t_v ON t(v);";
        build_aliasing_candidate(&db_path, schema, Some(("v09999x", 99))).await;
        synthesize_overflow_aliasing(&db_path);

        let conn = open_and_repair_for_test(root, &db_path, "board", schema)
            .await
            .expect("aborted rebuild must still open the store (report-only)");
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM t", (), |r| r.get::<i64>(0))
            .await
            .unwrap();
        assert_eq!(
            count, 5001,
            "original data must be preserved, not recreated"
        );
        assert_not_quarantined(
            db_path.parent().unwrap(),
            "a constraint finding (the rebuild abort)",
        );
    }

    #[test]
    fn format_cell_masks_model_control_tokens_in_text_cells() {
        let placeholder = crate::util::control_token::PLACEHOLDER;
        assert_eq!(
            format_cell(&Value::Text("a body with <|image|> inside".to_string())),
            format!("a body with {placeholder} inside")
        );
        assert_eq!(format_cell(&Value::Integer(7)), "7");
        assert_eq!(format_cell(&Value::Null), "");
        assert_eq!(
            format_cell(&Value::Text("[IMAGE:/tmp/a.png]".to_string())),
            "[IMAGE:/tmp/a.png]"
        );
    }
}
