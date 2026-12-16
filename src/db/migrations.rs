//! The single, strictly-linear, append-only schema catalog for all Turso stores (core.db and
//! logs.db).
//!
//! # Core principle
//!
//! Every schema creation, change and removal is an entry in [`MIGRATIONS`]; **no other place**
//! defines or alters a table schema. `schema_migrations` records which ids have run per database,
//! and an entry is applied exactly once because the only control flow is the id-based applied check
//! — there are **no runner guards** (no environment checks, no fresh-vs-upgrade branching).
//! Idempotent DDL (`IF NOT EXISTS`) lives in the SQL text, and per-body idempotency (the
//! [`add_column_if_missing`] probe, needed because Turso has no `ADD COLUMN IF NOT EXISTS`) is part
//! of a migration body, never a conditional in the runner.
//!
//! Entry `24` builds the whole core schema and entry `26` the whole logs schema, every statement
//! `IF NOT EXISTS`: a fresh install converges in one pass, and on an existing store both are strict
//! no-ops, since a baseline cannot upfill a file that already exists.
//!
//! # What stays in the catalog
//!
//! An entry stays only if it changes the end state of a brand-new database, or if it can still be
//! pending on a database that has run a 0.10.x build. Confusing the two halves is how a column,
//! table or default disappears from an installation that has not reached the newest release, so
//! `24`/`26` always stay and of the upgrade half only `79`–`83`, `85` and `87`–`100`,
//! `102`–`105`.
//!
//! # The id → release record, and the retired ids
//!
//! Nothing in the source records which release added which id, so it is written here — the next
//! prune depends on it, and only a tag a release was cut from counts as evidence.
//!
//! - `24`–`78` — recorded by 0.10.0 (0.10.1–0.10.3 shipped the same catalog); `79` — added by
//!   0.10.4; `80`, `81` — added by 0.10.5; `82`–`85` — recorded by 0.11.0–0.11.2, added after the
//!   `0.10.6` tag, which released nothing; `87` — the `pause_notices` table, recorded by 0.11.3.
//! - `84` — retired: the `send` chain's nullable `jobs.chain` and `session_metadata.chain`
//!   columns, read by nothing; a store that applied it keeps them, and the baseline never declares
//!   them.
//! - `86` — retired: the `send_outcomes` table, shipped in 0.11.2, so a store that applied it may
//!   hold a receipt written on that build. **Never reuse this id**; entry `88` carries those rows
//!   onto their `turn` records and drops the table.
//! - `101` — retired: the drop of `llm_failures`, shipped in 0.12.2. The table is not dead
//!   weight: it is read through the product's read-only debug access (`mahbot debug` SQL) when
//!   diagnosing LLM failures. **Never reuse this id**; entry `105` restores the table on a store
//!   that applied it.
//! - `88`–`103` — recorded by 0.12.2 (`101` retired above); `104`, `105` — no shipped build
//!   records them. Next id: `106`.
//!
//! Retired, and never to be reused: the 0.4.2→0.5.x chain (`1`–`23`, with its named `00x_*` and
//! `consolidate_*` entries); `25`, `27`–`68`, `70`–`78` (the collapse to the current-shape
//! baseline); `69` — the seed that wrote `audio_transcription_use_local = "false"`, an orphan
//! setting nothing reads, and every 0.10.x store recorded it; `84`, `86` and `101` above. None is
//! still needed on a supported store: a store a 0.10.0 release created is built by the baselines,
//! and a store that ran the chain recorded whichever parts it ran.
//!
//! Retired ids are retired, not recycled: the runner skips a recorded id, so a reused id would mean
//! different things on different installations, and a brand-new database would execute it. A new id
//! is no better: it would be pending on every existing database, costing each install a full
//! integrity scan on the next boot.
//!
//! # Support floor
//!
//! A store is supported when it has run a 0.10.x build at least once — not when it was created at
//! 0.10 or later, because an older install updates straight forward and skips the window. Accepted:
//! a store created before 0.10.0 still opens (its ledger is non-empty, all the boot gate asks) and
//! then fails at the first query needing a column it never received; an entry whose body ran but
//! whose ledger row was lost to a crash is never re-run; a downgrade to a 0.10.x binary is not
//! supported, since the retired entries would run again. The v0.10.0 fixture in the tests pins the
//! upgrade end state, and must be regenerated whenever the floor moves. The retired entries that
//! rewrote or moved stored data are gone with no test standing in for them, which is accepted: they
//! can never run again on a supported store.
//!
//! # Failure semantics
//!
//! A catalog/logic error is a hard boot failure — never a repair finding, never a reason to replace
//! the store.

use anyhow::Context;
use futures_util::future::BoxFuture;
use std::collections::HashSet;

use crate::db::{Connection, TxGuard, params};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TargetDb {
    Core,
    Logs,
}

/// Runs without a surrounding transaction: the body owns its transactional/FK semantics.
type RustFn = for<'a> fn(&'a Connection) -> BoxFuture<'a, anyhow::Result<()>>;

#[derive(Debug, Clone, Copy)]
pub(crate) enum MigrationBody {
    Sql(&'static str),
    Rust(RustFn),
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Migration {
    pub(crate) id: &'static str,
    pub(crate) target: TargetDb,
    pub(crate) body: MigrationBody,
}

/// Entry `24`: the full current-shape core schema — every domain table in its final shape and every
/// core index a product query's plan reaches. Every statement is `IF NOT EXISTS`, so on an existing
/// store the batch is a no-op.
///
/// `jobs` is created WITH `caller_agent_id`, `exec_dir` and `custom_launch` as its trailing
/// columns, and `session_metadata` WITH `provider`/`provider_model`, so `idx_jobs_phase_ticket`
/// (which references `jobs.ticket_id`) is safe to create in the same batch.
///
/// # The kept-index audit
///
/// Every production statement was planned through the debug surface's `EXPLAIN QUERY PLAN`, and the
/// declared indexes are the ones a predicate or an ordering was planned onto; the remaining core
/// tables carry no product index beyond their primary key's. Four indexes are deliberately not
/// declared, because no statement reaches them: `idx_jobs_caller_agent` (the planner does not
/// derive the partial index's predicate), `idx_jobs_updated_at` (`updated_at` is only a SET
/// target), `idx_chat_history_user` (a prefix of the composite) and `idx_chat_history_workspace`.
/// An index that enforces a guarantee is kept whatever the plans say: `idx_jobs_phase_ticket` and
/// `idx_ticket_chronicle_dedup`. The engine's own indexes are not the product's to drop.
///
/// The ticket-title FTS index is declared in the engine's current on-disk layout: no supported
/// store carries the older segment layout, which Turso 0.8.0's FTS rewrite broke without bumping
/// the storage format number. The personal-workspace change baseline has a table of its own
/// (`session_personal_changes`), since the engine rewrites a row whole on any update.
const BASELINE_CORE_SCHEMA: &str = "\
-- ── Board (tickets, comments, counters) ────────────────────────────────
CREATE TABLE IF NOT EXISTS tickets (
    id               TEXT PRIMARY KEY,
    title            TEXT NOT NULL,
    description      TEXT NOT NULL,
    phase            TEXT NOT NULL DEFAULT 'backlog',
    workspace_name   TEXT NOT NULL,
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL,
    prerequisites    TEXT NOT NULL DEFAULT '[]',
    supersedes       TEXT,
    superseded_by    TEXT,
    commit_hash      TEXT,
    lines_added      INTEGER,
    lines_removed    INTEGER,
    reporter         TEXT NOT NULL DEFAULT '',
    is_archived      INTEGER NOT NULL DEFAULT 0,
    priority         INTEGER NOT NULL DEFAULT 1,
    label            TEXT NOT NULL DEFAULT 'feat',
    reviewed_head    TEXT,
    reviewed_tree    TEXT,
    done_at          TEXT,
    bounce_count     INTEGER NOT NULL DEFAULT 0,
    last_transition_actor TEXT
);
CREATE TABLE IF NOT EXISTS ticket_comments (
    id          TEXT PRIMARY KEY,
    ticket_id   TEXT NOT NULL,
    role        TEXT NOT NULL,
    content     TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    role_name   TEXT,
    FOREIGN KEY (ticket_id) REFERENCES tickets(id)
);
CREATE TABLE IF NOT EXISTS ticket_counters (
    workspace_name TEXT PRIMARY KEY,
    next_id        INTEGER NOT NULL DEFAULT 1
);
-- ── Sessions / jobs / agents ───────────────────────────────────────────
CREATE TABLE IF NOT EXISTS sessions (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    agent_id       TEXT NOT NULL,
    role           TEXT NOT NULL,
    content        TEXT NOT NULL,
    created_at     TEXT NOT NULL,
    turn_id        TEXT,
    pending_job_id TEXT
);
CREATE TABLE IF NOT EXISTS session_metadata (
    agent_id      TEXT PRIMARY KEY,
    last_activity TEXT NOT NULL,
    channel       TEXT,
    user_name     TEXT,
    workspace_name TEXT,
    role          TEXT,
    active_models TEXT,
    token_length  INTEGER,
    message_count INTEGER NOT NULL DEFAULT 0,
    sleep_ended   TEXT,
    custom_role   TEXT,
    custom_identifier TEXT,
    launch_stopped TEXT,
    reply_to       TEXT,
    context_block_len INTEGER,
    user_activity  TEXT,
    provider       TEXT,
    provider_model TEXT,
    extract        TEXT
);
CREATE TABLE IF NOT EXISTS session_personal_changes (
    agent_id TEXT PRIMARY KEY REFERENCES session_metadata(agent_id) ON DELETE CASCADE,
    baseline TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id             TEXT PRIMARY KEY,
    kind           TEXT NOT NULL,
    status         TEXT NOT NULL DEFAULT 'launched',
    task           TEXT NOT NULL DEFAULT '',
    workspace_name TEXT NOT NULL,
    user_name      TEXT NOT NULL DEFAULT '',
    channel        TEXT NOT NULL DEFAULT '',
    role           TEXT NOT NULL,
    retry_count    INTEGER NOT NULL DEFAULT 0,
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL,
    ticket_id      TEXT REFERENCES tickets(id),
    caller_agent_id TEXT,
    exec_dir       TEXT,
    custom_launch  TEXT,
    extract        TEXT,
    round_profile  TEXT,
    reason         TEXT,
    chain_steps    INTEGER,
    target_agent_id TEXT,
    conversation_agent_id TEXT,
    answer         TEXT,
    suppressed     INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS agents (
    job_id     TEXT REFERENCES jobs(id) ON DELETE CASCADE,
    agent_id   TEXT NOT NULL,
    kind       TEXT NOT NULL,
    idx        INTEGER,
    status     TEXT NOT NULL DEFAULT 'launched',
    outcome    TEXT,
    task       TEXT NOT NULL,
    role_name  TEXT,
    PRIMARY KEY (job_id, agent_id)
);
CREATE TABLE IF NOT EXISTS pending_jobs (
    id              TEXT PRIMARY KEY,
    target_agent_id TEXT NOT NULL,
    envelope        TEXT NOT NULL,
    created_at      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS research_jobs (
    id    TEXT PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
    state TEXT NOT NULL
);
-- ── Workspaces / editor ───────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS workspaces (
    name       TEXT PRIMARY KEY,
    path       TEXT NOT NULL UNIQUE,
    status     TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    maintenance INTEGER NOT NULL DEFAULT 0,
    paused      INTEGER NOT NULL DEFAULT 1,
    maintainer_last_run_at TEXT,
    maintainer_recommendations TEXT,
    diagnostics TEXT,
    diagnostics_generation INTEGER NOT NULL DEFAULT 0,
    last_analyzed_commit TEXT,
    discovery_generation INTEGER NOT NULL DEFAULT 0,
    profile_confirmed INTEGER NOT NULL DEFAULT 0,
    profile TEXT
);
CREATE TABLE IF NOT EXISTS workspace_contexts (
    workspace_name TEXT NOT NULL REFERENCES workspaces(name) ON DELETE CASCADE,
    role           TEXT,
    content        TEXT NOT NULL,
    UNIQUE(workspace_name, role)
);
CREATE TABLE IF NOT EXISTS editor_tabs (
    workspace_name TEXT NOT NULL REFERENCES workspaces(name) ON DELETE CASCADE,
    file_path      TEXT NOT NULL,
    tab_order      INTEGER NOT NULL DEFAULT 0,
    is_active      INTEGER NOT NULL DEFAULT 0,
    is_dirty       INTEGER NOT NULL DEFAULT 0,
    dirty_content  TEXT,
    PRIMARY KEY (workspace_name, file_path)
);
-- ── Users / channels ───────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS users (
    name                TEXT PRIMARY KEY,
    selected_workspace  TEXT,
    image_gen_model     TEXT,
    video_model         TEXT,
    granted_tools       TEXT,
    memory_inventory_day TEXT
);
CREATE TABLE IF NOT EXISTS user_channels (
    user_name   TEXT NOT NULL REFERENCES users(name),
    channel     TEXT NOT NULL,
    identifier  TEXT NOT NULL,
    reply_target TEXT,
    UNIQUE(channel, identifier)
);
CREATE TABLE IF NOT EXISTS guest_reports (
    user_name TEXT NOT NULL,
    day       TEXT NOT NULL,
    digest    TEXT NOT NULL,
    PRIMARY KEY (user_name, day, digest)
);
-- ── Config ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS config_kv (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS config_model_routing (
    model              TEXT PRIMARY KEY,
    provider_order     TEXT
);
-- ── Chat history ───────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS chat_history (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id    TEXT NOT NULL UNIQUE,
    user_name     TEXT NOT NULL,
    direction     TEXT NOT NULL,
    content       TEXT NOT NULL,
    agent_role    TEXT,
    workspace     TEXT NOT NULL,
    timestamp     TEXT,
    reply_author  TEXT,
    reply_snippet TEXT
);
-- ── Telegram intake ────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS telegram_intake (
    account_id TEXT NOT NULL,
    update_id  INTEGER NOT NULL,
    state      TEXT NOT NULL,
    payload    TEXT,
    created_at TEXT NOT NULL,
    decided_at TEXT,
    claimed_by TEXT,
    PRIMARY KEY (account_id, update_id)
);
CREATE TABLE IF NOT EXISTS telegram_bursts (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id   TEXT NOT NULL,
    user_name    TEXT NOT NULL,
    reply_target TEXT NOT NULL,
    parts        INTEGER NOT NULL,
    released_by  TEXT NOT NULL,
    released_at  TEXT NOT NULL,
    part_times   TEXT NOT NULL
);
-- ── Ticket chronicle / automations ─────────────────────────────────────
CREATE TABLE IF NOT EXISTS ticket_chronicle (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id      TEXT NOT NULL,
    workspace_name TEXT NOT NULL,
    source_phase   TEXT NOT NULL,
    target_phase   TEXT NOT NULL,
    at             TEXT NOT NULL,
    actor          TEXT
);
CREATE TABLE IF NOT EXISTS automations (
    id                  TEXT PRIMARY KEY,
    session_id          TEXT NOT NULL,
    user_name           TEXT NOT NULL,
    kind                TEXT NOT NULL,
    text                TEXT NOT NULL,
    interval_seconds    INTEGER,
    next_fire_at        TEXT NOT NULL,
    status              TEXT NOT NULL DEFAULT 'active',
    created_at          TEXT NOT NULL,
    trigger             TEXT,
    role                TEXT,
    identifier          TEXT,
    workspace           TEXT,
    retry_at            TEXT,
    unfinished_attempts INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS pause_notices (
    id                TEXT PRIMARY KEY,
    workspace_name    TEXT NOT NULL,
    ticket_id         TEXT NOT NULL,
    ticket_title      TEXT NOT NULL,
    stage             TEXT NOT NULL,
    cause             TEXT NOT NULL,
    stopped_workspace INTEGER NOT NULL,
    job_id            TEXT NOT NULL,
    created_at        TEXT NOT NULL,
    attempted_at      TEXT,
    delivery_attempts INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS custom_roles (
    name       TEXT PRIMARY KEY,
    prompt     TEXT NOT NULL,
    tools      TEXT NOT NULL,
    behavior   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS mcp_servers (
    name            TEXT PRIMARY KEY,
    kind            TEXT NOT NULL,
    target          TEXT NOT NULL,
    args            TEXT NOT NULL DEFAULT '[]',
    env_keys        TEXT NOT NULL DEFAULT '[]',
    state           TEXT NOT NULL,
    last_error      TEXT,
    tools           TEXT NOT NULL DEFAULT '[]',
    resources       TEXT NOT NULL DEFAULT '[]',
    prompts         TEXT NOT NULL DEFAULT '[]',
    disabled_tools  TEXT NOT NULL DEFAULT '[]',
    era             TEXT,
    last_started_at TEXT,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);
-- ── Indexes ────────────────────────────────────────────────────────────
-- Only the indexes a product query's plan reaches, plus the uniqueness ones.
-- The audit of what is kept and what is deliberately absent is this
-- constant's doc comment.
CREATE INDEX IF NOT EXISTS idx_ticket_comments_ticket_id ON ticket_comments(ticket_id);
CREATE INDEX IF NOT EXISTS idx_sessions_agent_id ON sessions(agent_id, id);
CREATE INDEX IF NOT EXISTS idx_sessions_pending_job ON sessions(agent_id, pending_job_id);
CREATE INDEX IF NOT EXISTS idx_sessions_turn ON sessions(agent_id, turn_id, id);
CREATE INDEX IF NOT EXISTS idx_jobs_kind_status ON jobs(kind, status);
CREATE INDEX IF NOT EXISTS idx_jobs_target_agent ON jobs(target_agent_id);
CREATE INDEX IF NOT EXISTS idx_jobs_conversation_agent ON jobs(conversation_agent_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_agents_anchor ON agents(agent_id) WHERE job_id IS NULL;
CREATE INDEX IF NOT EXISTS idx_pending_jobs_agent_created ON pending_jobs(target_agent_id, created_at);
CREATE UNIQUE INDEX IF NOT EXISTS workspace_contexts_null_role ON workspace_contexts(workspace_name) WHERE role IS NULL;
CREATE INDEX IF NOT EXISTS idx_chat_history_user_ws_id ON chat_history(user_name, workspace, id);
CREATE INDEX IF NOT EXISTS idx_tickets_title_fts ON tickets USING fts (title) WITH (tokenizer = 'ngram');
CREATE INDEX IF NOT EXISTS idx_tickets_board_active ON tickets (is_archived, priority ASC, created_at DESC);
CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_phase_ticket ON jobs(kind, ticket_id) WHERE ticket_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_ticket_chronicle_ws_id ON ticket_chronicle(workspace_name, id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_ticket_chronicle_dedup ON ticket_chronicle(ticket_id, workspace_name, source_phase, target_phase, at);
CREATE INDEX IF NOT EXISTS idx_automations_due ON automations(status, next_fire_at);
CREATE INDEX IF NOT EXISTS idx_tickets_workspace_phase ON tickets (workspace_name, phase, is_archived, priority ASC, created_at DESC);
CREATE UNIQUE INDEX IF NOT EXISTS idx_pause_notices_job ON pause_notices(job_id);";

/// Entry `26`: the full current-shape logs schema — `logs`, `tool_calls`, `llm_requests`,
/// `llm_failures` and `grep_telemetry` with only the indexes a product query's plan reaches.
/// Every statement is `IF NOT EXISTS`, so on an existing logs store the batch is a no-op.
///
/// `llm_failures` only APPEARS write-only: it is read through the product's read-only debug
/// access (`mahbot debug` SQL) when diagnosing LLM failures (retry storms, repeated 429s,
/// transport flaps, parse-failure loops, elevated per-agent/role failure rates), and must not be
/// removed as dead weight.
///
/// # The kept-index audit
///
/// - `logs` — the Issues view's count/list and the INFO retention plan on `idx_logs_level`; the
///   search predicate is `LIKE '%…%'`, unplannable.
/// - `tool_calls` — both retention rules cut on `recorded_at`; `idx_tool_calls_error_message`
///   serves the ad-hoc debug surface.
/// - `llm_requests` and `grep_telemetry` — retention plans on their `recorded_at` indexes.
/// - `llm_failures` — carries no index; it is read through the read-only debug access (`mahbot
///   debug` SQL), never by a production query.
///
/// A filterless `COUNT(*)` (the All Logs total, `mahbot debug`'s schema dump) plans onto whichever
/// index it picks as a covering scan — any index or the table itself serves it, so that pick is not
/// a dependency.
const BASELINE_LOGS_SCHEMA: &str = "\
-- ── Logs / tool calls / LLM requests ───────────────────────────────────
CREATE TABLE IF NOT EXISTS logs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   TEXT NOT NULL,
    level       TEXT NOT NULL,
    target      TEXT NOT NULL,
    message     TEXT NOT NULL,
    fields      TEXT NOT NULL DEFAULT '{}',
    agent_id    TEXT NOT NULL DEFAULT '',
    agent_role  TEXT NOT NULL DEFAULT '',
    workspace   TEXT NOT NULL DEFAULT '',
    ticket      TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS tool_calls (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    agent_id       TEXT NOT NULL,
    role           TEXT NOT NULL,
    source         TEXT NOT NULL DEFAULT 'agent',
    tool_name      TEXT NOT NULL,
    arguments      TEXT NOT NULL DEFAULT '{}',
    duration_ms    INTEGER NOT NULL DEFAULT 0,
    success        INTEGER NOT NULL DEFAULT 1,
    error_message  TEXT,
    workspace      TEXT NOT NULL DEFAULT '',
    recorded_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS llm_requests (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    recorded_at         TEXT NOT NULL,
    purpose             TEXT NOT NULL,
    agent_id            TEXT NOT NULL DEFAULT '',
    role                TEXT NOT NULL DEFAULT '',
    workspace           TEXT NOT NULL DEFAULT '',
    ticket_id           TEXT,
    model               TEXT NOT NULL,
    routing             TEXT NOT NULL DEFAULT '',
    input_tokens        INTEGER,
    output_tokens       INTEGER,
    cached_input_tokens INTEGER,
    cache_miss_tokens   INTEGER,
    duration_ms         INTEGER NOT NULL,
    retry_attempts      INTEGER NOT NULL,
    finish_reason       TEXT,
    failure_class       TEXT,
    success             INTEGER NOT NULL DEFAULT 1,
    cost                REAL,
    cost_details        TEXT,
    upstream_provider   TEXT,
    system_fingerprint  TEXT
);
-- ── Grep telemetry ─────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS grep_telemetry (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    recorded_at   TEXT NOT NULL,
    command       TEXT NOT NULL,
    served        INTEGER NOT NULL DEFAULT 0,
    reason        TEXT NOT NULL DEFAULT '',
    recursive     INTEGER NOT NULL DEFAULT 0,
    piped         INTEGER NOT NULL DEFAULT 0,
    operand_count INTEGER NOT NULL DEFAULT 0,
    flags         TEXT NOT NULL DEFAULT '',
    mode          TEXT NOT NULL DEFAULT '',
    workspace     TEXT NOT NULL DEFAULT '',
    grep_count    INTEGER NOT NULL DEFAULT 0,
    served_count  INTEGER NOT NULL DEFAULT 0,
    skipped_count INTEGER NOT NULL DEFAULT 0,
    duration_ms   INTEGER,
    exit_code     INTEGER
);
-- ── Indexes ────────────────────────────────────────────────────────────
-- Only the indexes a product query's plan reaches; the audit of what is
-- kept and what is deliberately absent is this constant's doc comment.
CREATE INDEX IF NOT EXISTS idx_logs_level ON logs(level);
CREATE INDEX IF NOT EXISTS idx_tool_calls_recorded_at ON tool_calls(recorded_at);
CREATE INDEX IF NOT EXISTS idx_tool_calls_error_message ON tool_calls(error_message);
CREATE INDEX IF NOT EXISTS idx_llm_requests_recorded_at ON llm_requests(recorded_at);
CREATE INDEX IF NOT EXISTS idx_grep_telemetry_recorded_at ON grep_telemetry(recorded_at);
-- ── Trace delivery position ────────────────────────────────────────────
-- Where delivery into the issues view has read the product's trace file to.
-- Its own table, so clearing the issues view cannot move it (see [`TRACE_DELIVERY_TABLE`]).
CREATE TABLE IF NOT EXISTS trace_delivery (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
-- ── Per-attempt LLM failure trail ──────────────────────────────────────
-- APPEARS write-only, but is read through the product's read-only debug access
-- (`mahbot debug` SQL) when diagnosing LLM failures (retry storms, repeated
-- 429s, transport flaps, parse-failure loops, elevated per-agent/role failure
-- rates). Do not remove as dead weight. Carries no index by design.
CREATE TABLE IF NOT EXISTS llm_failures (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    operation_id        TEXT NOT NULL,
    recorded_at         TEXT NOT NULL,
    purpose             TEXT NOT NULL,
    agent_id            TEXT NOT NULL DEFAULT '',
    role                TEXT NOT NULL DEFAULT '',
    workspace           TEXT NOT NULL DEFAULT '',
    ticket_id           TEXT,
    model               TEXT NOT NULL,
    routing             TEXT NOT NULL DEFAULT '',
    attempt             INTEGER NOT NULL,
    attempt_duration_ms INTEGER,
    failure_class       TEXT NOT NULL,
    finish_reason       TEXT,
    retry_after_ms      INTEGER,
    error_chain         TEXT NOT NULL DEFAULT ''
);";

/// Entry `81`: drop the stored provider priority list of `deepseek/deepseek-v4.1-flash-1017`, which
/// now has a built-in one — the owner's earlier value is discarded by design. Matched on the exact
/// model id.
const DROP_DEEPSEEK_V41_FLASH_1017_ROUTING: &str =
    "DELETE FROM config_model_routing WHERE model = 'deepseek/deepseek-v4.1-flash-1017';";

/// Entry `79` (existing installs): the `guest_reports` table — the one-day ledger behind a guest
/// assistant's `report_gap` daily cap and duplicate check. It holds no report text, only the
/// account, the local day and a digest of what was filed, pruned as it writes.
const GUEST_REPORTS_TABLE: &str = "CREATE TABLE IF NOT EXISTS guest_reports (
    user_name TEXT NOT NULL,
    day       TEXT NOT NULL,
    digest    TEXT NOT NULL,
    PRIMARY KEY (user_name, day, digest)
);";

/// Entry `87` (existing installs): the `pause_notices` table behind the workspace-stop notice a
/// stage's technical death sends to the workspace's Manager (see [`crate::pipeline::notice`]). One
/// row per death holds the DEATH — the stage, the ticket it happened on and what failed — not its
/// text: the notice states the workspace's pause state as it is when it is delivered, so the row is
/// rendered per attempt and deleted once a Manager turn completes with it. `job_id` is the dying
/// attempt's phase job, unique so one attempt records one notice.
const PAUSE_NOTICES_TABLE: &str = "CREATE TABLE IF NOT EXISTS pause_notices (
    id                TEXT PRIMARY KEY,
    workspace_name    TEXT NOT NULL,
    ticket_id         TEXT NOT NULL,
    ticket_title      TEXT NOT NULL,
    stage             TEXT NOT NULL,
    cause             TEXT NOT NULL,
    stopped_workspace INTEGER NOT NULL,
    job_id            TEXT NOT NULL,
    created_at        TEXT NOT NULL,
    attempted_at      TEXT,
    delivery_attempts INTEGER NOT NULL DEFAULT 0
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_pause_notices_job ON pause_notices(job_id);";

/// The delivery position for the trace file's panic and crash records: its own rows in the logs
/// store, so clearing the issues view cannot move them. `key` is `position` or `anchor` (the
/// file's head, so a rewrite is a reset).
const TRACE_DELIVERY_TABLE: &str = "CREATE TABLE IF NOT EXISTS trace_delivery (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);";

/// Entry `92`: the index a waiting stage's round count reads through (`outstanding_rounds`, polled
/// once a second per stage) — `jobs` otherwise offers only `idx_jobs_kind_status`, whose leading
/// column a target-address filter does not use.
const JOBS_TARGET_AGENT_INDEX: &str =
    "CREATE INDEX IF NOT EXISTS idx_jobs_target_agent ON jobs(target_agent_id);";
/// Entry `93` (existing installs): the MCP connection records; the baseline (`24`) declares them.
const MCP_SERVERS_TABLE: &str = "CREATE TABLE IF NOT EXISTS mcp_servers (
    name            TEXT PRIMARY KEY,
    kind            TEXT NOT NULL,
    target          TEXT NOT NULL,
    args            TEXT NOT NULL DEFAULT '[]',
    env_keys        TEXT NOT NULL DEFAULT '[]',
    state           TEXT NOT NULL,
    last_error      TEXT,
    tools           TEXT NOT NULL DEFAULT '[]',
    resources       TEXT NOT NULL DEFAULT '[]',
    prompts         TEXT NOT NULL DEFAULT '[]',
    disabled_tools  TEXT NOT NULL DEFAULT '[]',
    era             TEXT,
    last_started_at TEXT,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);";

/// Entry `105` (existing installs and stores that applied the retired `101`): the per-attempt LLM
/// failure trail, guarded by `IF NOT EXISTS` so an existing table and its rows are untouched. The
/// table only APPEARS write-only: it is read through the product's read-only debug access (`mahbot
/// debug` SQL) when diagnosing LLM failures (retry storms, repeated 429s, transport flaps,
/// parse-failure loops, elevated per-agent/role failure rates), and must not be removed as dead
/// weight. It carries no index by design, matching the baseline.
const LLM_FAILURES_TABLE: &str = "\
-- ── Per-attempt LLM failure trail ──────────────────────────────────────
-- APPEARS write-only, but is read through the product's read-only debug access
-- (`mahbot debug` SQL) when diagnosing LLM failures (retry storms, repeated
-- 429s, transport flaps, parse-failure loops, elevated per-agent/role failure
-- rates). Do not remove as dead weight. Carries no index by design.
CREATE TABLE IF NOT EXISTS llm_failures (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    operation_id        TEXT NOT NULL,
    recorded_at         TEXT NOT NULL,
    purpose             TEXT NOT NULL,
    agent_id            TEXT NOT NULL DEFAULT '',
    role                TEXT NOT NULL DEFAULT '',
    workspace           TEXT NOT NULL DEFAULT '',
    ticket_id           TEXT,
    model               TEXT NOT NULL,
    routing             TEXT NOT NULL DEFAULT '',
    attempt             INTEGER NOT NULL,
    attempt_duration_ms INTEGER,
    failure_class       TEXT NOT NULL,
    finish_reason       TEXT,
    retry_after_ms      INTEGER,
    error_chain         TEXT NOT NULL DEFAULT ''
);";

/// The complete, strictly-linear catalog. **Order is application order.**
///
/// The fresh-install half is `24` and `26`; the upgrade half is `79`–`83`, `85` and
/// `87`–`100`, `102`–`105`, the entries that can still be pending on a store that has run a 0.10.x
/// build. `69`, `84`, `86` and `101` are retired and never reused; each entry's own doc says what
/// it does.
///
/// - `24` builds the core schema and `26` the logs schema — strict no-ops on an existing store.
/// - `79` creates `guest_reports`; `80` adds the conversation-pin columns; `81` deletes one stored
///   routing row; `82`/`83` overwrite the image/video model lists.
/// - `85` adds the `send` schema's columns.
/// - `87` creates `pause_notices`; `88` adds the workspace profile's columns and the receipt's
///   `jobs.reason` / `jobs.chain_steps`, and drops `send_outcomes`.
/// - `89` adds the custom-role snapshots; `90` creates `trace_delivery`; `91` adds
///   `jobs.target_agent_id`; `92` indexes it.
/// - `93` creates `mcp_servers`; `94` adds a record's stored answer and its delivery choice.
/// - `95` moves every trace of the retired image-generation model onto its successor.
/// - `96` drops `workspaces.notes`, the free-text rules field the markdown files replaced.
/// - `97` repoints stored grants, custom-role tool lists and automation triggers to the surviving
///   tool names.
/// - `98` removes stored records the strict decoders no longer read.
/// - `99` adds the turn and pending-job identity columns to session messages.
/// - `100` drops the four write-only columns from core; `102` drops the stored duplicate
///   `session_metadata.image_count`.
/// - `103` drops a stored routing row for the current default chat model so its built-in list
///   takes over.
/// - `104` adds `jobs.conversation_agent_id`, backfills it from the synthetic `agents` turn rows,
///   drops those rows and `jobs.mode`, and indexes the pointer.
/// - `105` restores the per-attempt LLM failure trail (`llm_failures`) to logs stores whose
///   baseline predates it or that applied the retired `101` drop, leaving existing rows untouched.
pub(crate) const MIGRATIONS: &[Migration] = &[
    Migration {
        id: "24",
        target: TargetDb::Core,
        body: MigrationBody::Sql(BASELINE_CORE_SCHEMA),
    },
    Migration {
        id: "26",
        target: TargetDb::Logs,
        body: MigrationBody::Sql(BASELINE_LOGS_SCHEMA),
    },
    Migration {
        id: "79",
        target: TargetDb::Core,
        body: MigrationBody::Sql(GUEST_REPORTS_TABLE),
    },
    Migration {
        id: "80",
        target: TargetDb::Core,
        body: MigrationBody::Rust(add_session_metadata_provider),
    },
    Migration {
        id: "81",
        target: TargetDb::Core,
        body: MigrationBody::Sql(DROP_DEEPSEEK_V41_FLASH_1017_ROUTING),
    },
    Migration {
        id: "82",
        target: TargetDb::Core,
        body: MigrationBody::Rust(set_media_model_lists),
    },
    Migration {
        id: "83",
        target: TargetDb::Core,
        body: MigrationBody::Rust(set_media_model_lists),
    },
    Migration {
        id: "85",
        target: TargetDb::Core,
        body: MigrationBody::Rust(add_extract_columns),
    },
    Migration {
        id: "87",
        target: TargetDb::Core,
        body: MigrationBody::Sql(PAUSE_NOTICES_TABLE),
    },
    Migration {
        id: "88",
        target: TargetDb::Core,
        body: MigrationBody::Rust(add_workspace_profile),
    },
    Migration {
        id: "89",
        target: TargetDb::Core,
        body: MigrationBody::Rust(add_role_snapshots),
    },
    Migration {
        id: "90",
        target: TargetDb::Logs,
        body: MigrationBody::Sql(TRACE_DELIVERY_TABLE),
    },
    Migration {
        id: "91",
        target: TargetDb::Core,
        body: MigrationBody::Rust(add_jobs_target_agent_id),
    },
    Migration {
        id: "92",
        target: TargetDb::Core,
        body: MigrationBody::Sql(JOBS_TARGET_AGENT_INDEX),
    },
    Migration {
        id: "93",
        target: TargetDb::Core,
        body: MigrationBody::Sql(MCP_SERVERS_TABLE),
    },
    Migration {
        id: "94",
        target: TargetDb::Core,
        body: MigrationBody::Rust(add_record_answer),
    },
    Migration {
        id: "95",
        target: TargetDb::Core,
        body: MigrationBody::Rust(retire_image_gen_model),
    },
    Migration {
        id: "96",
        target: TargetDb::Core,
        body: MigrationBody::Rust(drop_workspace_notes),
    },
    Migration {
        id: "97",
        target: TargetDb::Core,
        body: MigrationBody::Rust(migrate_tool_names),
    },
    Migration {
        id: "98",
        target: TargetDb::Core,
        body: MigrationBody::Rust(clean_stored_records),
    },
    Migration {
        id: "99",
        target: TargetDb::Core,
        body: MigrationBody::Rust(add_session_message_identity),
    },
    Migration {
        id: "100",
        target: TargetDb::Core,
        body: MigrationBody::Rust(drop_write_only_columns),
    },
    Migration {
        id: "102",
        target: TargetDb::Core,
        body: MigrationBody::Rust(drop_session_metadata_image_count),
    },
    Migration {
        id: "103",
        target: TargetDb::Core,
        body: MigrationBody::Rust(drop_default_chat_model_routing),
    },
    Migration {
        id: "104",
        target: TargetDb::Core,
        body: MigrationBody::Rust(add_record_conversation_pointer),
    },
    Migration {
        id: "105",
        target: TargetDb::Logs,
        body: MigrationBody::Sql(LLM_FAILURES_TABLE),
    },
];

/// Apply the catalog to `conn` for one physical database. Each SQL entry's schema change and
/// tracking row commit in one transaction; a Rust entry runs outside one.
pub(crate) async fn run_migrations(conn: &Connection, db: TargetDb) -> anyhow::Result<()> {
    run_catalog(conn, db, MIGRATIONS).await
}

/// The applied-id ledger, and the boot usability gate's "built by this product" marker.
pub(crate) const MIGRATIONS_TABLE: &str = "schema_migrations";

/// True when entries remain for `db`. Boot asks before writing schema DDL, so an unreadable store
/// is refused first.
pub(crate) async fn has_pending(conn: &Connection, db: TargetDb) -> anyhow::Result<bool> {
    let applied = applied_ids(conn).await?;
    Ok(MIGRATIONS
        .iter()
        .any(|migration| migration.target == db && !applied.contains(migration.id)))
}

/// The ids already recorded in [`MIGRATIONS_TABLE`].
async fn applied_ids(conn: &Connection) -> anyhow::Result<HashSet<String>> {
    Ok(conn
        .query(&format!("SELECT id FROM {MIGRATIONS_TABLE}"), ())
        .await
        .context("Failed to read applied migrations")?
        .into_iter()
        .filter_map(|row| row.get::<String>(0).ok())
        .collect())
}

/// The migration loop, catalog-parameterized so a test can apply the baseline prefix or one entry.
async fn run_catalog(conn: &Connection, db: TargetDb, catalog: &[Migration]) -> anyhow::Result<()> {
    conn.execute(
        &format!(
            "CREATE TABLE IF NOT EXISTS {MIGRATIONS_TABLE} (\
             id         TEXT PRIMARY KEY,\
             applied_at TEXT NOT NULL\
         )"
        ),
        (),
    )
    .await
    .context("Failed to create schema_migrations tracking table")?;

    let applied = applied_ids(conn).await?;

    for migration in catalog {
        if migration.target != db {
            continue;
        }
        if applied.contains(migration.id) {
            continue;
        }
        match migration.body {
            MigrationBody::Sql(sql) => {
                let tx = conn.begin_tx().await.with_context(|| {
                    format!("Migration '{}': failed to begin transaction", migration.id)
                })?;
                tx.execute_batch(sql)
                    .await
                    .with_context(|| format!("Migration '{}' failed", migration.id))?;
                tx.execute(
                    &format!("INSERT INTO {MIGRATIONS_TABLE} (id, applied_at) VALUES (?1, ?2)"),
                    params![migration.id, crate::db::now()],
                )
                .await
                .with_context(|| {
                    format!("Migration '{}': failed to record as applied", migration.id)
                })?;
                tx.commit()
                    .await
                    .with_context(|| format!("Migration '{}': failed to commit", migration.id))?;
            }
            MigrationBody::Rust(run) => {
                // Not atomic with its tracking row: every Rust body is idempotent, so a crash
                // re-runs it safely.
                run(conn)
                    .await
                    .with_context(|| format!("Migration '{}' failed", migration.id))?;
                conn.execute(
                    &format!("INSERT INTO {MIGRATIONS_TABLE} (id, applied_at) VALUES (?1, ?2)"),
                    params![migration.id, crate::db::now()],
                )
                .await
                .with_context(|| {
                    format!("Migration '{}': failed to record as applied", migration.id)
                })?;
            }
        }
    }
    Ok(())
}

/// Whether `column` exists in `table` (via `PRAGMA table_info`). The idempotency probe of the Rust
/// bodies, since Turso has no `ADD COLUMN IF NOT EXISTS`.
async fn column_exists(conn: &Connection, table: &str, column: &str) -> anyhow::Result<bool> {
    let found = conn
        .query(&format!("PRAGMA table_info({table})"), ())
        .await
        .with_context(|| format!("Failed to probe {table}.{column}"))?
        .into_iter()
        .any(|row| row.get::<String>(1).ok().as_deref() == Some(column));
    Ok(found)
}

/// Whether `table` exists (via `sqlite_master`). The idempotency probe of Rust bodies that drop a
/// table.
async fn table_exists(conn: &Connection, table: &str) -> anyhow::Result<bool> {
    Ok(conn
        .query_optional(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1",
            params![table],
            |_| Ok::<(), anyhow::Error>(()),
        )
        .await
        .with_context(|| format!("Failed to look for table {table}"))?
        .is_some())
}

/// Idempotently add a column of SQL type `ty`: probe with [`column_exists`], then `ALTER TABLE`.
async fn add_column_if_missing(
    conn: &Connection,
    table: &str,
    column: &str,
    ty: &str,
) -> anyhow::Result<()> {
    if !column_exists(conn, table, column).await? {
        conn.execute(&format!("ALTER TABLE {table} ADD COLUMN {column} {ty}"), ())
            .await
            .with_context(|| format!("Failed to add {table}.{column}"))?;
    }
    Ok(())
}

/// Idempotently drop a column: probe with [`column_exists`], then `ALTER TABLE`.
async fn drop_column_if_exists(conn: &Connection, table: &str, column: &str) -> anyhow::Result<()> {
    if column_exists(conn, table, column).await? {
        conn.execute(&format!("ALTER TABLE {table} DROP COLUMN {column}"), ())
            .await
            .with_context(|| format!("Failed to drop {table}.{column}"))?;
    }
    Ok(())
}

fn add_extract_columns(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(run_add_extract_columns(conn))
}

fn add_record_answer(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(run_add_record_answer(conn))
}

/// Entry `94`: the answer a handover's record keeps and whether its result may be delivered at all.
/// `answer` is the bare text the addressee's recipient would have received — after extraction,
/// before any envelope — stored when the record settles so `mahbot agents result` can read it back: a
/// script that started a job has no other addressable place for its outcome. A DELIBERATE reversal
/// of keeping answers out of the record (see [`crate::jobs::settle_where`]). `suppressed` records
/// that the caller asked for no delivery, so no restart path can deliver what it refused.
async fn run_add_record_answer(conn: &Connection) -> anyhow::Result<()> {
    add_column_if_missing(conn, "jobs", "answer", "TEXT").await?;
    add_column_if_missing(conn, "jobs", "suppressed", "INTEGER NOT NULL DEFAULT 0").await
}

fn add_jobs_target_agent_id(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(run_add_jobs_target_agent_id(conn))
}

/// Entry `91`: the dispatching session a round's result is delivered into, so a stage finds the
/// rounds it started. NULL for every other round.
async fn run_add_jobs_target_agent_id(conn: &Connection) -> anyhow::Result<()> {
    add_column_if_missing(conn, "jobs", "target_agent_id", "TEXT").await
}

/// Entry `85`: the nullable `jobs.extract` and `session_metadata.extract` columns — the JSON schema
/// a `send` asked its answer to match, carried by the record the delegation already has. A build
/// that predates the columns never selects them. Guarded, so idempotent.
async fn run_add_extract_columns(conn: &Connection) -> anyhow::Result<()> {
    add_column_if_missing(conn, "jobs", "extract", "TEXT").await?;
    add_column_if_missing(conn, "session_metadata", "extract", "TEXT").await
}

fn add_workspace_profile(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(run_add_workspace_profile(conn))
}

/// Entry `88`: the workspace profile's columns, the confirmation of every workspace that predates
/// them, and the round-profile snapshot. `profile` holds only what the owner customised and
/// `profile_confirmed` his acceptance; every existing workspace is confirmed so nothing stops after
/// the upgrade, and nothing is copied into `profile`, so an unpinned field keeps following the
/// shipped default. `jobs.round_profile` is the profile a verification round started on. It also
/// adds `jobs.reason` / `jobs.chain_steps` for the receipt, and drops `send_outcomes`.
async fn run_add_workspace_profile(conn: &Connection) -> anyhow::Result<()> {
    add_column_if_missing(
        conn,
        "workspaces",
        "profile_confirmed",
        "INTEGER NOT NULL DEFAULT 0",
    )
    .await?;
    add_column_if_missing(conn, "workspaces", "profile", "TEXT").await?;
    add_column_if_missing(conn, "jobs", "round_profile", "TEXT").await?;
    add_column_if_missing(conn, "jobs", "reason", "TEXT").await?;
    add_column_if_missing(conn, "jobs", "chain_steps", "INTEGER").await?;
    // The command line's receipt is the dispatch row itself, so the second record goes — after its
    // rows are carried over, never dropped under them. A store that applied the retired entry `86`
    // may have written a receipt on that build; each becomes the `turn` record row it would be
    // today, so an id a script still holds keeps answering.
    let carried = table_exists(conn, "send_outcomes")
        .await
        .context("Failed to look for the retired send_outcomes table")?;
    if carried {
        conn.execute(
            "INSERT INTO jobs (id, kind, status, task, workspace_name, user_name, channel, role, \
             retry_count, created_at, updated_at, reason, chain_steps) \
             SELECT id, 'turn', CASE state WHEN 'running' THEN 'launched' ELSE state END, '', '', \
             '', '', 'assistant', 0, created_at, COALESCE(finished_at, created_at), reason, \
             chain_steps FROM send_outcomes \
             ON CONFLICT (id) DO NOTHING",
            (),
        )
        .await
        .context("Failed to carry the retired send_outcomes rows onto their dispatch rows")?;
        conn.execute("DROP TABLE send_outcomes", ())
            .await
            .context("Failed to drop the retired send_outcomes table")?;
    }
    conn.execute("UPDATE workspaces SET profile_confirmed = 1", ())
        .await
        .context("Failed to confirm the profile of every existing workspace")?;
    // The retired "born paused" latch: a pause that reached `ready` is deliberate, and a pause on a
    // row that is not `ready` is that latch. Clearing it keeps the upgrade from stranding a
    // workspace.
    conn.execute(
        "UPDATE workspaces SET paused = 0 WHERE status <> 'ready'",
        (),
    )
    .await
    .context("Failed to retire the born-paused latch")?;
    Ok(())
}

fn add_role_snapshots(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(run_add_role_snapshots(conn))
}

/// Entry `89`: the custom role that did the work, snapshotted where the work was recorded —
/// `agents.role_name` on the roster row a stage agent runs under, `ticket_comments.role_name` on
/// the comment it left. NULL is the shipped role, and the name is a snapshot, not a reference.
/// Fresh installs get both from `24`; guarded by [`add_column_if_missing`], so the body is
/// idempotent.
async fn run_add_role_snapshots(conn: &Connection) -> anyhow::Result<()> {
    add_column_if_missing(conn, "agents", "role_name", "TEXT").await?;
    add_column_if_missing(conn, "ticket_comments", "role_name", "TEXT").await
}

fn add_session_metadata_provider(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(run_add_session_metadata_provider(conn))
}

/// Entry `80`: the nullable `session_metadata.provider` and `provider_model` columns — the provider
/// slug a conversation is pinned to, and the model it was chosen for (a model change re-selects,
/// since the previous provider may not serve the new one). Both nullable with no backfill: an
/// unpinned conversation selects on its next run. Fresh installs get them from `24`; guarded by
/// [`add_column_if_missing`], so the body is idempotent — non-transactional like every Rust body,
/// re-runnable until recorded.
async fn run_add_session_metadata_provider(conn: &Connection) -> anyhow::Result<()> {
    add_column_if_missing(conn, "session_metadata", "provider", "TEXT").await?;
    add_column_if_missing(conn, "session_metadata", "provider_model", "TEXT").await
}

/// Entries `82` and `83`: bring every installation to the shipped image/video model lists,
/// discarding hand-edited ones — intended, because otherwise the new defaults never reach an
/// existing install. `DO UPDATE` reaches installs with no `config_kv` row for either key, and the
/// fresh-install seed writes the same constants. Entry `83` re-runs the body because the shipped
/// video list changed after `82` was recorded.
async fn run_set_media_model_lists(conn: &Connection) -> anyhow::Result<()> {
    for (key, list) in [
        (
            crate::config::CONFIG_KEY_IMAGE_GEN_MODELS,
            crate::config::SHIPPED_IMAGE_GEN_MODELS,
        ),
        (
            crate::config::CONFIG_KEY_VIDEO_MODELS,
            crate::config::SHIPPED_VIDEO_MODELS,
        ),
    ] {
        conn.execute(
            "INSERT INTO config_kv (key, value) VALUES (?1, ?2) \
             ON CONFLICT (key) DO UPDATE SET value = excluded.value",
            params![key, list],
        )
        .await?;
    }
    Ok(())
}

fn set_media_model_lists(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(run_set_media_model_lists(conn))
}

/// Entry `95`: the image-generation model the shipped list no longer offers.
const RETIRED_IMAGE_GEN_MODEL: &str = "google/gemini-nano-banana-2.1";

fn retire_image_gen_model(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(run_retire_image_gen_model(conn))
}

/// Entry `95`: move every trace of [`RETIRED_IMAGE_GEN_MODEL`] onto its successor on the three
/// surfaces that can name it — the owner-edited picker list, every account's stored pick, and the
/// per-model routing table. The picker list is free text, so only the exact id is replaced and the
/// successor joins the front when absent; the row is written only when it changed. An account pick
/// is rewritten in place, so the ordinary model-change notice reports the switch. The routing row
/// keyed by the retired id goes.
async fn run_retire_image_gen_model(conn: &Connection) -> anyhow::Result<()> {
    let successor = crate::config::DEFAULT_IMAGE_GEN_MODEL;
    let key = crate::config::CONFIG_KEY_IMAGE_GEN_MODELS;
    let rows = conn
        .query("SELECT value FROM config_kv WHERE key = ?1", params![key])
        .await
        .context("Failed to read the stored image-generation picker list")?;
    if let Some(row) = rows.into_iter().next() {
        let stored = row
            .get::<String>(0)
            .context("Failed to read config_kv.value")?;
        let mut models = crate::config::parse_newline_list(&stored);
        for model in &mut models {
            if model == RETIRED_IMAGE_GEN_MODEL {
                *model = successor.to_string();
            }
        }
        if !models.iter().any(|model| model == successor) {
            models.insert(0, successor.to_string());
        }
        let rewritten = models.join("\n");
        if rewritten != stored {
            conn.execute(
                "UPDATE config_kv SET value = ?1 WHERE key = ?2",
                params![rewritten, key],
            )
            .await
            .context("Failed to rewrite the stored image-generation picker list")?;
        }
    }

    conn.execute(
        "UPDATE users SET image_gen_model = ?1 WHERE trim(image_gen_model) = ?2",
        params![successor, RETIRED_IMAGE_GEN_MODEL],
    )
    .await
    .context("Failed to move a stored image-generation pick onto its successor")?;

    conn.execute(
        "DELETE FROM config_model_routing WHERE model = ?1",
        params![RETIRED_IMAGE_GEN_MODEL],
    )
    .await
    .context("Failed to drop the retired image-generation model's routing row")?;
    Ok(())
}

fn drop_default_chat_model_routing(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(run_drop_default_chat_model_routing(conn))
}

/// Entry `103`: drop the stored priority list of the current default chat model so its built-in
/// list takes over — the owner's earlier value is discarded by design. Exact model id only.
async fn run_drop_default_chat_model_routing(conn: &Connection) -> anyhow::Result<()> {
    conn.execute(
        "DELETE FROM config_model_routing WHERE model = ?1",
        params![crate::config::DEFAULT_CHAT_MODEL],
    )
    .await
    .context("Failed to drop the default chat model's stored routing row")?;
    Ok(())
}

fn add_record_conversation_pointer(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(run_add_record_conversation_pointer(conn))
}

/// Entry `104`: add `jobs.conversation_agent_id`, carry each record's answering conversation out
/// of the synthetic `agents` turn rows (newest row wins; records with none stay NULL), delete those
/// rows, index the pointer, and drop the retired `jobs.mode` column so the upgraded row matches a
/// fresh store's. Idempotent: a re-run after the delete leaves existing pointers alone.
async fn run_add_record_conversation_pointer(conn: &Connection) -> anyhow::Result<()> {
    add_column_if_missing(conn, "jobs", "conversation_agent_id", "TEXT").await?;
    drop_column_if_exists(conn, "jobs", "mode").await?;
    conn.execute(
        "UPDATE jobs SET conversation_agent_id = (SELECT a.agent_id FROM agents a \
         WHERE a.job_id = jobs.id AND a.kind = 'turn' ORDER BY a.rowid DESC LIMIT 1) \
         WHERE kind IN ('turn', 'chain') AND conversation_agent_id IS NULL \
         AND EXISTS (SELECT 1 FROM agents a WHERE a.job_id = jobs.id AND a.kind = 'turn')",
        (),
    )
    .await
    .context("Failed to backfill record conversation pointers")?;
    conn.execute("DELETE FROM agents WHERE kind = 'turn'", ())
        .await
        .context("Failed to delete the synthetic record roster rows")?;
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_jobs_conversation_agent ON jobs(conversation_agent_id)",
        (),
    )
    .await
    .context("Failed to index jobs.conversation_agent_id")?;
    Ok(())
}

fn drop_workspace_notes(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(run_drop_workspace_notes(conn))
}

/// Entry `96`: drop `workspaces.notes`, the per-workspace free-text rules field that used to be
/// appended to every session's prompt. The workspace's markdown files replaced it, and no stored
/// text is copied out. Guarded by [`column_exists`], so a store that never had the column is a
/// no-op.
async fn run_drop_workspace_notes(conn: &Connection) -> anyhow::Result<()> {
    drop_column_if_exists(conn, "workspaces", "notes").await
}

fn drop_write_only_columns(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(run_drop_write_only_columns(conn))
}

/// The write-only columns entry `100` drops: written and never read by any production statement.
const WRITE_ONLY_COLUMNS: &[(&str, &str)] = &[
    ("session_metadata", "created_at"),
    ("chat_history", "broadcast_id"),
    ("custom_roles", "created_at"),
    ("workspace_contexts", "created_at"),
];

/// Entry `100`: drop the write-only columns no production statement reads. Each drop is guarded by
/// [`column_exists`], so a fresh store (whose baseline no longer declares them) is a no-op.
async fn run_drop_write_only_columns(conn: &Connection) -> anyhow::Result<()> {
    for (table, column) in WRITE_ONLY_COLUMNS {
        drop_column_if_exists(conn, table, column).await?;
    }
    Ok(())
}

fn drop_session_metadata_image_count(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(run_drop_session_metadata_image_count(conn))
}

/// Entry `102`: drop `session_metadata.image_count`, a durable duplicate of the picture count the
/// transcript already holds. Guarded by [`column_exists`], so a store whose baseline no longer
/// declares it is a no-op.
async fn run_drop_session_metadata_image_count(conn: &Connection) -> anyhow::Result<()> {
    drop_column_if_exists(conn, "session_metadata", "image_count").await
}

/// Entry `98`: remove the stored records this build's strict decoders no longer read — retired
/// workspace-profile settings/slots are stripped (a profile left empty returns to the default), jobs
/// of removed kinds and jobs with unreadable JSON fields are deleted, unreadable `pending_jobs`
/// envelopes and unreadable `research_jobs` checkpoints are deleted with their job rows, accounts
/// with unreadable stored grants have their grants cleared, and unreadable optional stored JSON in
/// `session_metadata`/`jobs.extract` is cleared. Nothing is tolerated in code after this one pass.
fn clean_stored_records(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(run_clean_stored_records(conn))
}

async fn run_clean_stored_records(conn: &Connection) -> anyhow::Result<()> {
    let tx = conn.begin_tx().await?;
    sanitize_workspace_profiles(&tx).await?;
    delete_removed_kind_jobs(&tx).await?;
    clean_job_json_fields(&tx).await?;
    clean_pending_jobs(&tx).await?;
    clean_research_jobs(&tx).await?;
    clean_users_grants(&tx).await?;
    clean_session_metadata_json(&tx).await?;
    tx.commit().await?;
    Ok(())
}

/// Entry `99`: add the turn and pending-job identity columns to session messages so a pending
/// launch, its message and its answer are bound by identity rather than content or arrival time.
/// Every pending envelope written before this entry has no message binding, so it cannot be
/// recognised as appended; delete those old envelopes once here instead of re-running them.
fn add_session_message_identity(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(run_add_session_message_identity(conn))
}

async fn run_add_session_message_identity(conn: &Connection) -> anyhow::Result<()> {
    add_column_if_missing(conn, "sessions", "turn_id", "TEXT").await?;
    add_column_if_missing(conn, "sessions", "pending_job_id", "TEXT").await?;
    conn.execute_batch(
        "CREATE INDEX IF NOT EXISTS idx_sessions_pending_job ON sessions(agent_id, pending_job_id); \
         CREATE INDEX IF NOT EXISTS idx_sessions_turn ON sessions(agent_id, turn_id, id);",
    )
    .await
    .context("index the session messages' turn and pending-envelope identity")?;
    let tx = conn.begin_tx().await?;
    let rows = tx
        .query("SELECT id FROM pending_jobs", ())
        .await
        .context("read pre-identity pending envelopes")?;
    let mut ids = Vec::with_capacity(rows.len());
    for row in rows {
        ids.push(row.get::<String>(0)?);
    }
    for id in &ids {
        delete_job_completely(&tx, id).await?;
    }
    tx.commit().await?;
    Ok(())
}

async fn sanitize_workspace_profiles(tx: &TxGuard<'_>) -> anyhow::Result<()> {
    let rows = tx
        .query("SELECT name, profile FROM workspaces", ())
        .await
        .context("read workspace profiles")?;
    for row in rows {
        let Ok(name) = row.get::<String>(0) else {
            continue;
        };
        let Ok(Some(raw)) = row.get::<Option<String>>(1) else {
            continue;
        };
        let sanitized = sanitize_profile(&raw);
        if sanitized.as_deref() == Some(raw.as_str()) {
            continue;
        }
        tx.execute(
            "UPDATE workspaces SET profile = ?1 WHERE name = ?2",
            params![sanitized, name.as_str()],
        )
        .await
        .with_context(|| format!("sanitize the profile of workspace {name}"))?;
    }
    Ok(())
}

/// Keep only this build's profile settings/slots; `None` when nothing remains.
fn sanitize_profile(raw: &str) -> Option<String> {
    let Ok(serde_json::Value::Object(object)) = serde_json::from_str(raw) else {
        return None;
    };
    let mut document = crate::workspace_profile::StoredProfile::default();
    if let Some(serde_json::Value::Object(roles)) = object.get("roles") {
        for (key, value) in roles {
            let Some(slot) = crate::workspace_profile::Slot::parse(key) else {
                continue;
            };
            let Some(text) = value.as_str() else {
                continue;
            };
            if crate::workspace_profile::Staffing::parse(text)
                == crate::workspace_profile::Staffing::Dropped
                && !slot.droppable()
            {
                continue;
            }
            document
                .roles
                .insert(slot.token().to_string(), value.clone());
        }
    }
    if let Some(serde_json::Value::Object(criteria)) = object.get("criteria") {
        for (key, value) in criteria {
            let Some(slot) = crate::workspace_profile::Slot::parse(key) else {
                continue;
            };
            if slot.judges_by_criteria() && value.is_string() {
                document
                    .criteria
                    .insert(slot.token().to_string(), value.clone());
            }
        }
    }
    if document.is_empty() {
        None
    } else {
        Some(document.to_json())
    }
}

async fn delete_removed_kind_jobs(tx: &TxGuard<'_>) -> anyhow::Result<()> {
    let rows = tx
        .query("SELECT id, kind FROM jobs", ())
        .await
        .context("read job kinds")?;
    for row in rows {
        let Ok(id) = row.get::<String>(0) else {
            continue;
        };
        let Ok(kind) = row.get::<String>(1) else {
            continue;
        };
        if crate::jobs::is_known_kind(&kind) {
            continue;
        }
        delete_job_completely(tx, &id).await?;
    }
    Ok(())
}

async fn clean_job_json_fields(tx: &TxGuard<'_>) -> anyhow::Result<()> {
    let rows = tx
        .query(
            "SELECT id, custom_launch, extract, round_profile FROM jobs",
            (),
        )
        .await
        .context("read job JSON fields")?;
    for row in rows {
        let Ok(id) = row.get::<String>(0) else {
            continue;
        };
        let custom_launch = row.get::<Option<String>>(1).ok().flatten();
        if custom_launch
            .as_deref()
            .is_some_and(|raw| serde_json::from_str::<crate::Launch>(raw).is_err())
        {
            delete_job_completely(tx, &id).await?;
            continue;
        }
        let extract = row.get::<Option<String>>(2).ok().flatten();
        if extract
            .as_deref()
            .is_some_and(|raw| serde_json::from_str::<crate::extract::Extract>(raw).is_err())
        {
            tx.execute(
                "UPDATE jobs SET extract = NULL WHERE id = ?1",
                params![id.as_str()],
            )
            .await
            .with_context(|| format!("clear an unreadable extract on job {id}"))?;
        }
        let round_profile = row.get::<Option<String>>(3).ok().flatten();
        if let Some(raw) = round_profile {
            let sanitized = sanitize_profile(&raw);
            if sanitized.as_deref() != Some(raw.as_str()) {
                tx.execute(
                    "UPDATE jobs SET round_profile = ?1 WHERE id = ?2",
                    params![sanitized, id.as_str()],
                )
                .await
                .with_context(|| format!("sanitize the round profile of job {id}"))?;
            }
        }
    }
    Ok(())
}

async fn clean_pending_jobs(tx: &TxGuard<'_>) -> anyhow::Result<()> {
    let rows = tx
        .query("SELECT id, envelope FROM pending_jobs", ())
        .await
        .context("read pending jobs")?;
    for row in rows {
        let Ok(id) = row.get::<String>(0) else {
            continue;
        };
        let Ok(envelope) = row.get::<String>(1) else {
            continue;
        };
        if serde_json::from_str::<crate::agent::message_router::AgentJob>(&envelope).is_ok() {
            continue;
        }
        delete_job_completely(tx, &id).await?;
    }
    Ok(())
}

async fn clean_research_jobs(tx: &TxGuard<'_>) -> anyhow::Result<()> {
    let rows = tx
        .query("SELECT id, state FROM research_jobs", ())
        .await
        .context("read research checkpoints")?;
    for row in rows {
        let Ok(id) = row.get::<String>(0) else {
            continue;
        };
        let Ok(state) = row.get::<String>(1) else {
            continue;
        };
        if crate::tools::research::checkpoint_is_readable(&state) {
            continue;
        }
        delete_job_completely(tx, &id).await?;
    }
    Ok(())
}

async fn clean_users_grants(tx: &TxGuard<'_>) -> anyhow::Result<()> {
    let rows = tx
        .query("SELECT name, granted_tools FROM users", ())
        .await
        .context("read stored account grants")?;
    for row in rows {
        let Ok(name) = row.get::<String>(0) else {
            continue;
        };
        let Ok(Some(raw)) = row.get::<Option<String>>(1) else {
            continue;
        };
        if serde_json::from_str::<Vec<String>>(&raw).is_ok() {
            continue;
        }
        tx.execute(
            "UPDATE users SET granted_tools = NULL WHERE name = ?1",
            params![name.as_str()],
        )
        .await
        .with_context(|| format!("clear unreadable grants on account {name}"))?;
    }
    Ok(())
}

async fn clean_session_metadata_json(tx: &TxGuard<'_>) -> anyhow::Result<()> {
    let rows = tx
        .query(
            "SELECT agent_id, reply_to, extract FROM session_metadata",
            (),
        )
        .await
        .context("read session metadata JSON fields")?;
    for row in rows {
        let Ok(agent_id) = row.get::<String>(0) else {
            continue;
        };
        let reply_to = row.get::<Option<String>>(1).ok().flatten();
        if reply_to.as_deref().is_some_and(|raw| {
            serde_json::from_str::<crate::agent::message_router::Asker>(raw).is_err()
        }) {
            tx.execute(
                "UPDATE session_metadata SET reply_to = NULL WHERE agent_id = ?1",
                params![agent_id.as_str()],
            )
            .await
            .with_context(|| format!("clear an unreadable reply_to on session {agent_id}"))?;
        }
        let extract = row.get::<Option<String>>(2).ok().flatten();
        if extract
            .as_deref()
            .is_some_and(|raw| serde_json::from_str::<crate::extract::Extract>(raw).is_err())
        {
            tx.execute(
                "UPDATE session_metadata SET extract = NULL WHERE agent_id = ?1",
                params![agent_id.as_str()],
            )
            .await
            .with_context(|| format!("clear an unreadable extract on session {agent_id}"))?;
        }
    }
    Ok(())
}

async fn delete_job_completely(tx: &TxGuard<'_>, id: &str) -> anyhow::Result<()> {
    tx.execute("DELETE FROM pending_jobs WHERE id = ?1", params![id])
        .await
        .with_context(|| format!("delete pending job {id}"))?;
    tx.execute("DELETE FROM jobs WHERE id = ?1", params![id])
        .await
        .with_context(|| format!("delete job {id}"))?;
    Ok(())
}

/// Entry `97`: the tool surface was cut to one door per capability. Stored grants, custom-role tool
/// lists and automation triggers are repointed to the surviving names, preserving each entry's
/// reach. A `custom:<script>` entry is a script, never a tool, and is left alone — including one
/// whose script happens to share a retired tool's name.
fn migrate_tool_names(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(run_migrate_tool_names(conn))
}

async fn run_migrate_tool_names(conn: &Connection) -> anyhow::Result<()> {
    for table in ["users", "custom_roles"] {
        let (column, surface) = if table == "users" {
            ("granted_tools", GrantSurface::Account)
        } else {
            ("tools", GrantSurface::Role)
        };
        let rows = conn
            .query(&format!("SELECT name, {column} FROM {table}"), ())
            .await
            .with_context(|| format!("read {table}.{column}"))?;
        for row in rows {
            let Ok(name) = row.get::<String>(0) else {
                continue;
            };
            let Ok(Some(raw)) = row.get::<Option<String>>(1) else {
                continue;
            };
            let Ok(entries) = serde_json::from_str::<Vec<String>>(&raw) else {
                continue;
            };
            let migrated = merge_entries(
                entries
                    .iter()
                    .flat_map(|entry| migrate_entry(entry, surface))
                    .collect(),
            );
            if migrated == entries {
                continue;
            }
            let encoded = serde_json::to_string(&migrated).expect("a string list serializes");
            conn.execute(
                &format!("UPDATE {table} SET {column} = ?1 WHERE name = ?2"),
                crate::db::params![encoded.as_str(), name.as_str()],
            )
            .await
            .with_context(|| format!("rewrite {table}.{column} for {name}"))?;
        }
    }
    let rows = conn
        .query(
            "SELECT id, trigger FROM automations WHERE trigger IS NOT NULL",
            (),
        )
        .await
        .context("read automations.trigger")?;
    for row in rows {
        let Ok(id) = row.get::<String>(0) else {
            continue;
        };
        let Ok(Some(raw)) = row.get::<Option<String>>(1) else {
            continue;
        };
        let Ok(mut trigger) = serde_json::from_str::<serde_json::Value>(&raw) else {
            continue;
        };
        // Only an explicit `builtin: true` names a tool: a row written before the bit was recorded
        // decodes as a script, which is what a trigger could name then, and is never repointed.
        if trigger.get("builtin").and_then(serde_json::Value::as_bool) != Some(true) {
            continue;
        }
        let Some(tool) = trigger.get("tool").and_then(serde_json::Value::as_str) else {
            continue;
        };
        let args = trigger
            .get("args")
            .cloned()
            .unwrap_or(serde_json::Value::Null);
        let action = args
            .get("action")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string);
        let Some((replacement, change)) = migrate_trigger_tool(tool, action.as_deref(), &args)
        else {
            continue;
        };
        trigger["tool"] = serde_json::Value::String(replacement.to_string());
        apply_trigger_change(&mut trigger, change);
        let encoded = serde_json::to_string(&trigger).expect("a trigger serializes");
        conn.execute(
            "UPDATE automations SET trigger = ?1 WHERE id = ?2",
            crate::db::params![encoded.as_str(), id.as_str()],
        )
        .await
        .with_context(|| format!("rewrite the trigger of automation {id}"))?;
    }
    Ok(())
}

/// One entry per tool: two old entries that both map onto `agents` become one entry carrying both
/// kinds — the grammar refuses the same tool named twice. A script or a connection names one thing
/// each and only loses exact repeats.
fn merge_entries(entries: Vec<String>) -> Vec<String> {
    let mut merged: Vec<String> = Vec::with_capacity(entries.len());
    for entry in entries {
        let named_thing = crate::tools::grants::is_script_entry(&entry)
            || crate::tools::grants::connection_of(&entry).is_some();
        let parts = if named_thing {
            None
        } else {
            entry
                .split_once(':')
                .map(|(base, kinds)| (base.to_string(), kinds.to_string()))
        };
        let Some((base, kinds)) = parts else {
            if !merged.contains(&entry) {
                merged.push(entry);
            }
            continue;
        };
        let position = merged
            .iter()
            .position(|held| crate::tools::grants::tool_name(held) == base);
        let Some(index) = position else {
            merged.push(entry);
            continue;
        };
        let mut all: Vec<String> = merged[index]
            .split_once(':')
            .map_or("", |(_, held)| held)
            .split(',')
            .filter(|kind| !kind.is_empty())
            .map(str::to_string)
            .collect();
        for kind in kinds.split(',').filter(|kind| !kind.is_empty()) {
            if !all.iter().any(|held| held == kind) {
                all.push(kind.to_string());
            }
        }
        merged[index] = format!("{base}:{}", all.join(","));
    }
    merged
}

/// Which list an entry was stored in: an account's grants name whole tools, a custom role's list
/// names tool and kinds.
#[derive(Clone, Copy, PartialEq, Eq)]
enum GrantSurface {
    Account,
    Role,
}

/// The `prefix:kind` entries a stored kind list still names, once each, in order. A kind the
/// surviving grammar does not know (`send:guest`, `analyze:wide`) granted nothing, so it is dropped
/// rather than written as an entry the grammar would refuse.
fn surviving_kinds(kinds: &str, prefix: &str) -> Vec<String> {
    let mut surviving: Vec<String> = Vec::new();
    for kind in kinds.split(',') {
        let entry = format!("{prefix}:{}", kind.trim());
        if crate::tools::agents::AgentsKind::parse(&entry).is_some() && !surviving.contains(&entry)
        {
            surviving.push(entry);
        }
    }
    surviving
}

/// The surviving entries a stored grant entry becomes: one, except a role's `document`, which keeps
/// both the document tool (`edit`) and page drawing (`read`). An empty list drops an entry that
/// never granted anything and names a tool that is gone.
fn migrate_entry(entry: &str, surface: GrantSurface) -> Vec<String> {
    let (base, kinds) = match entry.split_once(':') {
        Some((base, kinds)) => (base, Some(kinds)),
        None => (entry, None),
    };
    // Only `send` and `analyze` carried kinds before this migration, and the surviving kind-carrying
    // tools (`agents`, `automations`) are written by it — a re-run must keep them. A suffix on any
    // other tool was refused outright, and an account matched its grants whole, so such an entry
    // granted nothing on either surface: it is dropped rather than repointed into a reach it never
    // had. A script or a connection is not a kind.
    let kind_taking =
        matches!(base, "send" | "analyze") || crate::tools::grants::kinds_of(base).is_some();
    if kinds.is_some()
        && !kind_taking
        && crate::tools::grants::script_of(entry).is_none()
        && crate::tools::grants::connection_of(entry).is_none()
    {
        return Vec::new();
    }
    // An account matched its grants whole, so only the bare `analyze` becomes a guest's `agents` —
    // the quick round it granted, plus `list`, `result` and `stop` over that guest's own work.
    // Every other retired name granted an account nothing and is dropped.
    if surface == GrantSurface::Account {
        return match base {
            "analyze" if kinds.is_none() => vec!["agents".to_string()],
            "analyze" | "send" | "document" | "add_automation" | "list_automations"
            | "remove_automation" | "mahbot_config" | "mahbot_debug" => Vec::new(),
            _ => vec![entry.to_string()],
        };
    }
    let migrated = match base {
        "send" => {
            let mapped = surviving_kinds(kinds.unwrap_or("worker"), "dispatch");
            if mapped.is_empty() {
                return Vec::new();
            }
            format!("agents:{}", mapped.join(","))
        }
        "analyze" => {
            // A bare `analyze` was the quick depth and carried the cancel action; `research` alone
            // would grant both depths, and the cancel door is `stop` now.
            let kinds = kinds.unwrap_or("quick");
            let mut mapped = surviving_kinds(kinds, "research");
            if mapped.is_empty() {
                return Vec::new();
            }
            if kinds.split(',').any(|kind| kind.trim() == "quick") {
                mapped.push("stop".to_string());
            }
            format!("agents:{}", mapped.join(","))
        }
        "document" => {
            // Page drawing moved to `read`: a role that held `document` keeps both.
            return vec!["edit".to_string(), "read".to_string()];
        }
        "mahbot_config" => "config".to_string(),
        "mahbot_debug" => "debug".to_string(),
        "add_automation" => "automations:add".to_string(),
        "list_automations" => "automations:list".to_string(),
        "remove_automation" => "automations:remove".to_string(),
        // A script (`custom:<name>`), a connection (`mcp:<server>`), or a tool that kept its name.
        _ => entry.to_string(),
    };
    vec![migrated]
}

/// What a repointed trigger's `args.action` becomes.
#[derive(Clone, Copy)]
enum TriggerAction {
    /// The new tool needs the action the old one implied.
    Set(&'static str),
    /// `create` moved to a tool that names the file it writes: the action stays `create`, and the
    /// old `file_name` becomes the `path` that action now needs.
    Create,
    /// The old action named a door the new tool has no action for.
    Drop,
    /// The stored action means the same on the new tool.
    Keep,
}

/// A built-in trigger's surviving tool, with what becomes of the action it carries.
fn migrate_trigger_tool(
    tool: &str,
    action: Option<&str>,
    args: &serde_json::Value,
) -> Option<(&'static str, TriggerAction)> {
    match tool {
        // A round's cancel left for `stop`, which takes the same `job_id`.
        "analyze" => Some(match action {
            Some("cancel") => ("agents", TriggerAction::Set("stop")),
            _ => ("agents", TriggerAction::Set("research")),
        }),
        "send" => Some(("agents", TriggerAction::Set("dispatch"))),
        // Drawing a page left `document` for `read`, which takes the same `path` and `page` and has
        // no action; a created document moved to `edit`, whose `create` names the file it writes.
        "document" => Some(match action {
            Some("render") => ("read", TriggerAction::Drop),
            Some("create") => ("edit", TriggerAction::Create),
            _ => ("edit", TriggerAction::Keep),
        }),
        // `edit` gained the action envelope it did not have: the old call was `create` or
        // `replace`, told apart by whether it named a string to find. A call that already carries
        // one was armed by a build that had the envelope, and is left as it is.
        "edit" => Some(match action {
            Some(_) => ("edit", TriggerAction::Keep),
            None => (
                "edit",
                TriggerAction::Set(if args.get("old_string").is_some() {
                    "replace"
                } else {
                    "create"
                }),
            ),
        }),
        "add_automation" => Some(("automations", TriggerAction::Set("add"))),
        "list_automations" => Some(("automations", TriggerAction::Set("list"))),
        "remove_automation" => Some(("automations", TriggerAction::Set("remove"))),
        // The four profile actions left `config` for `workspace`; every other action stayed.
        "mahbot_config" => Some(match action {
            Some("profile" | "confirm_profile" | "set_profile" | "reset_profile") => {
                ("workspace", TriggerAction::Keep)
            }
            _ => ("config", TriggerAction::Keep),
        }),
        "mahbot_debug" => Some(("debug", TriggerAction::Keep)),
        _ => None,
    }
}

/// Apply a trigger's repointing once its tool name is set: the action and the arguments the new
/// action needs.
fn apply_trigger_change(trigger: &mut serde_json::Value, change: TriggerAction) {
    match change {
        TriggerAction::Set(action) => {
            trigger["args"]["action"] = serde_json::Value::String(action.to_string());
        }
        TriggerAction::Create => {
            if let Some(args) = trigger
                .get_mut("args")
                .and_then(serde_json::Value::as_object_mut)
            {
                repoint_created_document(args);
            }
        }
        TriggerAction::Drop => {
            if let Some(args) = trigger
                .get_mut("args")
                .and_then(serde_json::Value::as_object_mut)
            {
                args.remove("action");
            }
        }
        TriggerAction::Keep => {}
    }
}

/// Rewrite a moved `document` `create`'s arguments into the new `edit create` shape: the action
/// stays `create`, and the old `file_name` becomes the `path` it now names.
fn repoint_created_document(args: &mut serde_json::Map<String, serde_json::Value>) {
    args.insert(
        "action".to_string(),
        serde_json::Value::String("create".to_string()),
    );
    let format = args
        .get("format")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("docx")
        .to_string();
    let file_name = args
        .remove("file_name")
        .and_then(|name| name.as_str().map(str::to_string));
    args.insert(
        "path".to_string(),
        serde_json::Value::String(document_create_path(file_name.as_deref(), &format)),
    );
}

/// The `path` a moved `document` `create` names: the old `file_name` (or the format's default
/// base), with the format's extension, since the new `create` reads the format from the name. A
/// document extension the old base already carried is replaced, exactly as the old `create` did.
fn document_create_path(file_name: Option<&str>, format: &str) -> String {
    let base = file_name
        .filter(|name| !name.trim().is_empty())
        .unwrap_or(match format {
            "xlsx" => "spreadsheet",
            "pptx" => "presentation",
            _ => "document",
        });
    let stem = match base.rsplit_once('.') {
        Some((stem, extension))
            if !stem.is_empty()
                && ["docx", "docm", "xlsx", "xlsm", "pptx", "pptm", "pdf"]
                    .iter()
                    .any(|known| known.eq_ignore_ascii_case(extension)) =>
        {
            stem
        }
        _ => base,
    };
    format!("{stem}.{format}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::Connection;

    async fn recorded_ids(conn: &Connection) -> Vec<String> {
        conn.query("SELECT id FROM schema_migrations", ())
            .await
            .expect("read schema_migrations")
            .into_iter()
            .map(|row| row.get::<String>(0).expect("id"))
            .collect()
    }

    /// Every `config_kv` row as (key, value), sorted so comparisons are stable.
    async fn config_kv_rows(conn: &Connection) -> Vec<(String, String)> {
        let mut rows: Vec<(String, String)> = conn
            .query("SELECT key, value FROM config_kv", ())
            .await
            .expect("read config_kv")
            .into_iter()
            .map(|row| {
                (
                    row.get::<String>(0).expect("key"),
                    row.get::<String>(1).expect("value"),
                )
            })
            .collect();
        rows.sort();
        rows
    }

    /// Strip SQL `--` line comments (respecting single-quoted literals) and all whitespace, so
    /// identical DDL compares equal without being brittle to `--` inside a string.
    fn normalize_ddl(sql: &str) -> String {
        let mut out = String::new();
        let mut in_string = false;
        let mut chars = sql.chars().peekable();
        while let Some(c) = chars.next() {
            if in_string {
                if c == '\'' {
                    in_string = false;
                }
                out.push(c);
            } else if c == '\'' {
                in_string = true;
                out.push(c);
            } else if c == '-' && chars.peek() == Some(&'-') {
                // Consume the rest of the line comment.
                for c2 in chars.by_ref() {
                    if c2 == '\n' {
                        break;
                    }
                }
            } else if !c.is_whitespace() {
                out.push(c);
            }
        }
        out
    }

    /// Explicitly-created indexes: name → normalized SQL, excluding constraint autoindexes.
    async fn index_defs(conn: &Connection) -> std::collections::BTreeMap<String, String> {
        conn.query(
            "SELECT name, sql FROM sqlite_master \
             WHERE type = 'index' AND name NOT LIKE 'sqlite_autoindex_%' \
             AND name NOT LIKE '__turso_internal_%' AND name NOT LIKE 'turso_cdc%'",
            (),
        )
        .await
        .expect("read index definitions")
        .into_iter()
        .map(|row| {
            let name = row.get::<String>(0).expect("index name");
            let sql = row
                .get::<Option<String>>(1)
                .expect("index sql")
                .unwrap_or_default();
            (name, normalize_ddl(&sql))
        })
        .collect()
    }

    /// User table names (excluding `sqlite_*` internal tables and Turso runtime artifacts).
    async fn table_names(conn: &Connection) -> Vec<String> {
        conn.query(
            "SELECT name FROM sqlite_master \
             WHERE type = 'table' AND name NOT LIKE 'sqlite_%' \
             AND name NOT LIKE '__turso_internal_%' AND name NOT LIKE 'turso_cdc%'",
            (),
        )
        .await
        .expect("read tables")
        .into_iter()
        .map(|row| row.get::<String>(0).expect("table name"))
        .collect()
    }

    // Expected-shape fixtures, typed out literally and NOT derived from the baseline DDL constants,
    // so a wrong baseline cannot validate itself.

    /// Hand-maintained expected current core shape: table → its full column set, compared
    /// order-insensitively so an ALTER-produced shape equals the baseline's.
    const EXPECTED_CORE_TABLE_COLUMNS: &[(&str, &[&str])] = &[
        (
            "agents",
            &[
                "job_id",
                "agent_id",
                "kind",
                "idx",
                "status",
                "outcome",
                "task",
                "role_name",
            ],
        ),
        (
            "automations",
            &[
                "id",
                "session_id",
                "user_name",
                "kind",
                "text",
                "interval_seconds",
                "next_fire_at",
                "status",
                "created_at",
                "trigger",
                "role",
                "identifier",
                "workspace",
                "retry_at",
                "unfinished_attempts",
            ],
        ),
        (
            "chat_history",
            &[
                "id",
                "message_id",
                "user_name",
                "direction",
                "content",
                "agent_role",
                "workspace",
                "timestamp",
                "reply_author",
                "reply_snippet",
            ],
        ),
        ("config_kv", &["key", "value"]),
        ("config_model_routing", &["model", "provider_order"]),
        ("custom_roles", &["name", "prompt", "tools", "behavior"]),
        (
            "editor_tabs",
            &[
                "workspace_name",
                "file_path",
                "tab_order",
                "is_active",
                "is_dirty",
                "dirty_content",
            ],
        ),
        ("guest_reports", &["user_name", "day", "digest"]),
        (
            "jobs",
            &[
                "id",
                "kind",
                "status",
                "task",
                "workspace_name",
                "user_name",
                "channel",
                "role",
                "retry_count",
                "created_at",
                "updated_at",
                "ticket_id",
                "caller_agent_id",
                "exec_dir",
                "custom_launch",
                "extract",
                "round_profile",
                "reason",
                "chain_steps",
                "target_agent_id",
                "conversation_agent_id",
                "answer",
                "suppressed",
            ],
        ),
        (
            "mcp_servers",
            &[
                "name",
                "kind",
                "target",
                "args",
                "env_keys",
                "state",
                "last_error",
                "tools",
                "resources",
                "prompts",
                "disabled_tools",
                "era",
                "last_started_at",
                "created_at",
                "updated_at",
            ],
        ),
        (
            "pause_notices",
            &[
                "id",
                "workspace_name",
                "ticket_id",
                "ticket_title",
                "stage",
                "cause",
                "stopped_workspace",
                "job_id",
                "created_at",
                "attempted_at",
                "delivery_attempts",
            ],
        ),
        (
            "pending_jobs",
            &["id", "target_agent_id", "envelope", "created_at"],
        ),
        ("research_jobs", &["id", "state"]),
        ("schema_migrations", &["id", "applied_at"]),
        (
            "session_metadata",
            &[
                "agent_id",
                "last_activity",
                "channel",
                "user_name",
                "workspace_name",
                "role",
                "active_models",
                "token_length",
                "message_count",
                "sleep_ended",
                "custom_role",
                "custom_identifier",
                "launch_stopped",
                "reply_to",
                "context_block_len",
                "user_activity",
                "provider",
                "provider_model",
                "extract",
            ],
        ),
        ("session_personal_changes", &["agent_id", "baseline"]),
        (
            "sessions",
            &[
                "id",
                "agent_id",
                "role",
                "content",
                "created_at",
                "turn_id",
                "pending_job_id",
            ],
        ),
        (
            "telegram_bursts",
            &[
                "id",
                "account_id",
                "user_name",
                "reply_target",
                "parts",
                "released_by",
                "released_at",
                "part_times",
            ],
        ),
        (
            "telegram_intake",
            &[
                "account_id",
                "update_id",
                "state",
                "payload",
                "created_at",
                "decided_at",
                "claimed_by",
            ],
        ),
        (
            "ticket_chronicle",
            &[
                "id",
                "ticket_id",
                "workspace_name",
                "source_phase",
                "target_phase",
                "at",
                "actor",
            ],
        ),
        (
            "ticket_comments",
            &[
                "id",
                "ticket_id",
                "role",
                "content",
                "created_at",
                "role_name",
            ],
        ),
        ("ticket_counters", &["workspace_name", "next_id"]),
        (
            "tickets",
            &[
                "id",
                "title",
                "description",
                "phase",
                "workspace_name",
                "created_at",
                "updated_at",
                "prerequisites",
                "supersedes",
                "superseded_by",
                "commit_hash",
                "lines_added",
                "lines_removed",
                "reporter",
                "is_archived",
                "priority",
                "label",
                "reviewed_head",
                "reviewed_tree",
                "done_at",
                "bounce_count",
                "last_transition_actor",
            ],
        ),
        (
            "user_channels",
            &["user_name", "channel", "identifier", "reply_target"],
        ),
        (
            "users",
            &[
                "name",
                "selected_workspace",
                "image_gen_model",
                "video_model",
                "granted_tools",
                "memory_inventory_day",
            ],
        ),
        ("workspace_contexts", &["workspace_name", "role", "content"]),
        (
            "workspaces",
            &[
                "name",
                "path",
                "status",
                "created_at",
                "updated_at",
                "maintenance",
                "paused",
                "maintainer_last_run_at",
                "maintainer_recommendations",
                "diagnostics",
                "diagnostics_generation",
                "last_analyzed_commit",
                "discovery_generation",
                "profile_confirmed",
                "profile",
            ],
        ),
    ];

    /// Hand-maintained expected current core index set — the independent authority for today's
    /// fresh shape, so never derive it from the baseline.
    const EXPECTED_CORE_INDEXES: &[&str] = &[
        "idx_ticket_comments_ticket_id",
        "idx_sessions_agent_id",
        "idx_sessions_pending_job",
        "idx_sessions_turn",
        "idx_jobs_kind_status",
        "idx_jobs_target_agent",
        "idx_jobs_conversation_agent",
        "idx_agents_anchor",
        "idx_pending_jobs_agent_created",
        "workspace_contexts_null_role",
        "idx_chat_history_user_ws_id",
        "idx_tickets_title_fts",
        "idx_tickets_board_active",
        "idx_jobs_phase_ticket",
        "idx_ticket_chronicle_ws_id",
        "idx_ticket_chronicle_dedup",
        "idx_automations_due",
        "idx_tickets_workspace_phase",
        "idx_pause_notices_job",
    ];

    /// Assert `conn`'s table and column name sets, plus its explicit index names, against the
    /// expected ones.
    async fn assert_schema_matches(
        conn: &Connection,
        expected_tables: &[(&str, &[&str])],
        expected_indexes: &[&str],
        context: &str,
    ) {
        let actual_names: Vec<String> = table_names(conn).await;
        let actual_set: std::collections::HashSet<&str> =
            actual_names.iter().map(String::as_str).collect();
        let expected_set: std::collections::HashSet<&str> =
            expected_tables.iter().map(|(n, _)| *n).collect();
        let missing: Vec<&str> = expected_set.difference(&actual_set).copied().collect();
        let extra: Vec<&str> = actual_set.difference(&expected_set).copied().collect();
        assert!(missing.is_empty(), "{context}: missing tables {missing:?}");
        assert!(extra.is_empty(), "{context}: unexpected tables {extra:?}");

        for (table, expected_cols) in expected_tables {
            let actual = column_shapes(conn, table).await;
            let actual_set: std::collections::HashSet<&str> =
                actual.keys().map(String::as_str).collect();
            let expected_set: std::collections::HashSet<&str> =
                expected_cols.iter().copied().collect();
            let miss: Vec<&str> = expected_set.difference(&actual_set).copied().collect();
            let ex: Vec<&str> = actual_set.difference(&expected_set).copied().collect();
            assert!(
                miss.is_empty(),
                "{context}: table '{table}' missing columns {miss:?}"
            );
            assert!(
                ex.is_empty(),
                "{context}: table '{table}' has extra columns {ex:?}"
            );
        }

        assert_index_set(conn, expected_indexes, context).await;
    }

    /// Assert that `conn`'s explicit index name set is exactly `expected`.
    async fn assert_index_set(conn: &Connection, expected: &[&str], context: &str) {
        let names: Vec<String> = index_defs(conn).await.into_keys().collect();
        let actual: std::collections::HashSet<&str> = names.iter().map(String::as_str).collect();
        let expected: std::collections::HashSet<&str> = expected.iter().copied().collect();
        let missing: Vec<&str> = expected.difference(&actual).copied().collect();
        let extra: Vec<&str> = actual.difference(&expected).copied().collect();
        assert!(missing.is_empty(), "{context}: missing indexes {missing:?}");
        assert!(extra.is_empty(), "{context}: unexpected indexes {extra:?}");
    }

    /// A fresh install converges to the exact current core shape: the table set and the per-table
    /// column sets, so retired tables and columns are proven absent.
    #[tokio::test]
    async fn fresh_install_converges_to_expected_shape() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = crate::db::open_consolidated_store(tmp.path())
            .await
            .expect("fresh consolidated store");

        assert_schema_matches(
            &conn,
            EXPECTED_CORE_TABLE_COLUMNS,
            EXPECTED_CORE_INDEXES,
            "fresh core",
        )
        .await;

        let mut applied = recorded_ids(&conn).await;
        applied.sort();
        assert_eq!(
            applied,
            [
                "100", "102", "103", "104", "24", "79", "80", "81", "82", "83", "85", "87", "88",
                "89", "91", "92", "93", "94", "95", "96", "97", "98", "99"
            ]
            .map(String::from),
            "fresh core applies the baseline and every upgrade entry exactly, with the retired \
             transcription seed absent"
        );
    }

    /// Model → provider order for every routing row, ordered by model.
    async fn model_routing_orders(conn: &Connection) -> Vec<(String, String)> {
        conn.query(
            "SELECT model, provider_order FROM config_model_routing ORDER BY model",
            (),
        )
        .await
        .expect("read config_model_routing")
        .into_iter()
        .map(|row| {
            (
                row.get::<String>(0).expect("model"),
                row.get::<String>(1).expect("provider_order"),
            )
        })
        .collect()
    }

    /// Behavioral pin for entry `81`: the stored priority list of the model that now has a built-in
    /// one is deleted, while every other routing row survives verbatim. A second execution matches
    /// no rows.
    #[tokio::test]
    async fn drop_deepseek_v41_flash_1017_routing_deletes_only_that_model() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = crate::db::open_with_schema(
            &crate::db::store_db_path(tmp.path(), crate::db::CONSOLIDATED_DB_NAME),
            "",
        )
        .await
        .expect("open core");
        // Catalog front entry 24 (baseline core schema) creates `config_model_routing`.
        run_catalog(&conn, TargetDb::Core, &MIGRATIONS[..1])
            .await
            .expect("baseline catalog");
        for (model, order) in [
            ("deepseek/deepseek-v4.1-flash-1017", "deepinfra/fp8/flex"),
            ("deepseek/deepseek-v4.1-flash", "deepseek"),
            ("deepseek/deepseek-v4.1-flash-1017-preview", "deepseek"),
            ("qwen/qwen3.8-flash", "GMICloud"),
        ] {
            conn.execute(
                "INSERT INTO config_model_routing (model, provider_order) VALUES (?1, ?2)",
                params![model, order],
            )
            .await
            .unwrap();
        }

        let entry = MIGRATIONS
            .iter()
            .find(|m| m.id == "81")
            .expect("entry 81 in the catalog");
        run_catalog(&conn, TargetDb::Core, std::slice::from_ref(entry))
            .await
            .expect("apply entry 81");
        let remaining = model_routing_orders(&conn).await;
        assert_eq!(
            remaining,
            vec![
                (
                    "deepseek/deepseek-v4.1-flash".to_string(),
                    "deepseek".to_string()
                ),
                (
                    "deepseek/deepseek-v4.1-flash-1017-preview".to_string(),
                    "deepseek".to_string()
                ),
                ("qwen/qwen3.8-flash".to_string(), "GMICloud".to_string()),
            ],
            "only the exact model id may be dropped — prefix and family neighbours keep their row"
        );

        // The ledger records `81` after the first application, so re-run the SQL body directly.
        conn.execute(DROP_DEEPSEEK_V41_FLASH_1017_ROUTING, ())
            .await
            .expect("re-run entry 81 body");
        assert_eq!(model_routing_orders(&conn).await, remaining);
    }

    /// Behavioral pin for entry `103`: the stored priority list of the default chat model is
    /// deleted, while every other routing row survives verbatim.
    #[tokio::test]
    async fn drop_default_chat_model_routing_deletes_only_that_model() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = crate::db::open_with_schema(
            &crate::db::store_db_path(tmp.path(), crate::db::CONSOLIDATED_DB_NAME),
            "",
        )
        .await
        .expect("open core");
        run_catalog(&conn, TargetDb::Core, &MIGRATIONS[..1])
            .await
            .expect("baseline catalog");
        for (model, order) in [
            (crate::config::DEFAULT_CHAT_MODEL, "user/pick"),
            ("deepseek/deepseek-v4.1-flash-1017", "deepseek"),
            ("qwen/qwen3.8-flash", "GMICloud"),
        ] {
            conn.execute(
                "INSERT INTO config_model_routing (model, provider_order) VALUES (?1, ?2)",
                params![model, order],
            )
            .await
            .unwrap();
        }

        let entry = MIGRATIONS
            .iter()
            .find(|m| m.id == "103")
            .expect("entry 103 in the catalog");
        run_catalog(&conn, TargetDb::Core, std::slice::from_ref(entry))
            .await
            .expect("apply entry 103");
        assert_eq!(
            model_routing_orders(&conn).await,
            vec![
                (
                    "deepseek/deepseek-v4.1-flash-1017".to_string(),
                    "deepseek".to_string()
                ),
                ("qwen/qwen3.8-flash".to_string(), "GMICloud".to_string()),
            ],
            "only the exact default chat model id may be dropped"
        );
    }

    /// The boot open's schema reason to run its integrity scan: a catalog entry the store does not
    /// carry.
    #[tokio::test]
    async fn has_pending_reads_the_catalog_against_the_ledger() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = crate::db::open_with_schema(
            &crate::db::store_db_path(tmp.path(), crate::db::CONSOLIDATED_DB_NAME),
            "",
        )
        .await
        .expect("open core");
        run_migrations(&conn, TargetDb::Core).await.unwrap();
        assert!(
            !has_pending(&conn, TargetDb::Core).await.unwrap(),
            "a store at the catalog's head has nothing pending"
        );
        let newest = MIGRATIONS
            .iter()
            .rev()
            .find(|migration| migration.target == TargetDb::Core)
            .expect("the core catalog has entries")
            .id;
        conn.execute(
            &format!("DELETE FROM schema_migrations WHERE id = '{newest}'"),
            (),
        )
        .await
        .unwrap();
        assert!(
            has_pending(&conn, TargetDb::Core).await.unwrap(),
            "an entry the ledger no longer records is pending again"
        );
    }

    /// Entry `104`: a record's answering conversation moves from its synthetic `agents` turn rows
    /// onto the record row (newest row wins; a record with none stays NULL), every turn row goes,
    /// a round's analyst row stays, the body is idempotent, and the upgraded `jobs` shape matches a
    /// fresh store's.
    #[tokio::test]
    async fn record_conversation_pointers_backfill_from_turn_rows_and_match_a_fresh_store() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = v0_10_0_store(
            &crate::db::store_db_path(&tmp.path().join("upgrade"), crate::db::CONSOLIDATED_DB_NAME),
            V0_10_0_CORE_SCHEMA,
            V0_10_0_CORE_IDS,
        )
        .await;
        let now = crate::db::now();
        for (id, kind) in [
            ("turn_one", "turn"),
            ("turn_empty", "turn"),
            ("chain_two", "chain"),
            ("round_analyst", "analyze"),
        ] {
            conn.execute(
                "INSERT INTO jobs (id, kind, status, workspace_name, role, created_at, updated_at) \
                 VALUES (?1, ?2, 'launched', 'ws104', 'assistant', ?3, ?3)",
                params![id, kind, now.as_str()],
            )
            .await
            .expect("seed a pre-104 job");
        }
        for (job_id, agent_id, kind) in [
            ("turn_one", "turn_conv", "turn"),
            ("chain_two", "older_conv", "turn"),
            ("chain_two", "newer_conv", "turn"),
            ("round_analyst", "analyst_conv", "analyst"),
        ] {
            conn.execute(
                "INSERT INTO agents (job_id, agent_id, kind, idx, status, task) \
                 VALUES (?1, ?2, ?3, 0, 'launched', '')",
                params![job_id, agent_id, kind],
            )
            .await
            .expect("seed a pre-104 roster row");
        }

        run_migrations(&conn, TargetDb::Core)
            .await
            .expect("upgrade the store");

        for (id, expected) in [
            ("turn_one", Some("turn_conv")),
            ("turn_empty", None),
            ("chain_two", Some("newer_conv")),
            ("round_analyst", None),
        ] {
            let pointer = conn
                .query(
                    "SELECT conversation_agent_id FROM jobs WHERE id = ?1",
                    params![id],
                )
                .await
                .expect("read the record's pointer")
                .first()
                .and_then(|row| row.get::<Option<String>>(0).ok())
                .flatten();
            assert_eq!(pointer.as_deref(), expected, "{id}");
        }
        let turn_left = conn
            .query("SELECT count(*) FROM agents WHERE kind = 'turn'", ())
            .await
            .expect("count the remaining turn rows")
            .first()
            .and_then(|row| row.get::<i64>(0).ok())
            .unwrap_or_default();
        assert_eq!(turn_left, 0, "every synthetic turn roster row is gone");
        let analyst_kept = conn
            .query(
                "SELECT agent_id FROM agents WHERE job_id = 'round_analyst'",
                (),
            )
            .await
            .expect("read the round's roster")
            .len();
        assert_eq!(analyst_kept, 1, "a round's real roster row survives");

        run_add_record_conversation_pointer(&conn)
            .await
            .expect("a second run is a no-op");
        for (id, expected) in [
            ("turn_one", Some("turn_conv")),
            ("turn_empty", None),
            ("chain_two", Some("newer_conv")),
            ("round_analyst", None),
        ] {
            let pointer = conn
                .query(
                    "SELECT conversation_agent_id FROM jobs WHERE id = ?1",
                    params![id],
                )
                .await
                .expect("read the record's pointer again")
                .first()
                .and_then(|row| row.get::<Option<String>>(0).ok())
                .flatten();
            assert_eq!(pointer.as_deref(), expected, "{id} after re-run");
        }

        let fresh = crate::db::open_consolidated_store(&tmp.path().join("fresh"))
            .await
            .expect("fresh store");
        assert_eq!(
            column_shapes(&conn, "jobs").await,
            column_shapes(&fresh, "jobs").await,
            "the upgraded jobs shape equals a fresh store's"
        );
    }

    // ── Frozen v0.10.0 fixture ─────────────────────────────────────────────
    //
    // `V0_10_0_CORE_SCHEMA` is tag `v0.10.0`'s `BASELINE_CORE_SCHEMA`, copied verbatim, and
    // `V0_10_0_CORE_IDS` the id list that release recorded. Never derive it from today's BASELINE_*
    // constants, which would agree with themselves; regenerate it from the new floor's tag when the
    // support floor moves.
    //
    // It coheres as an upgrade fixture only because 0.10.0's baseline already declared every column
    // the retired upfills add, and a baseline cannot upfill an existing file. The one survivor that
    // adds columns (`80`, the provider pin) is the one the fixture exercises.
    const V0_10_0_CORE_SCHEMA: &str = "\
-- ── Board (tickets, comments, counters) ────────────────────────────────
CREATE TABLE IF NOT EXISTS tickets (
    id               TEXT PRIMARY KEY,
    title            TEXT NOT NULL,
    description      TEXT NOT NULL,
    phase            TEXT NOT NULL DEFAULT 'backlog',
    workspace_name   TEXT NOT NULL,
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL,
    prerequisites    TEXT NOT NULL DEFAULT '[]',
    supersedes       TEXT,
    superseded_by    TEXT,
    commit_hash      TEXT,
    lines_added      INTEGER,
    lines_removed    INTEGER,
    reporter         TEXT NOT NULL DEFAULT '',
    is_archived      INTEGER NOT NULL DEFAULT 0,
    priority         INTEGER NOT NULL DEFAULT 1,
    label            TEXT NOT NULL DEFAULT 'feat',
    reviewed_head    TEXT,
    reviewed_tree    TEXT,
    done_at          TEXT,
    bounce_count     INTEGER NOT NULL DEFAULT 0,
    last_transition_actor TEXT
);
CREATE TABLE IF NOT EXISTS ticket_comments (
    id          TEXT PRIMARY KEY,
    ticket_id   TEXT NOT NULL,
    role        TEXT NOT NULL,
    content     TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    FOREIGN KEY (ticket_id) REFERENCES tickets(id)
);
CREATE TABLE IF NOT EXISTS ticket_counters (
    workspace_name TEXT PRIMARY KEY,
    next_id        INTEGER NOT NULL DEFAULT 1
);
-- ── Sessions / jobs / agents ───────────────────────────────────────────
CREATE TABLE IF NOT EXISTS sessions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    agent_id    TEXT NOT NULL,
    role        TEXT NOT NULL,
    content     TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS session_metadata (
    agent_id      TEXT PRIMARY KEY,
    last_activity TEXT NOT NULL,
    channel       TEXT,
    user_name     TEXT,
    workspace_name TEXT,
    role          TEXT,
    active_models TEXT,
    token_length  INTEGER,
    message_count INTEGER NOT NULL DEFAULT 0,
    created_at    TEXT,
    sleep_ended   TEXT,
    custom_role   TEXT,
    custom_identifier TEXT,
    launch_stopped TEXT,
    reply_to       TEXT,
    context_block_len INTEGER,
    user_activity  TEXT,
    image_count    INTEGER
);
CREATE TABLE IF NOT EXISTS session_personal_changes (
    agent_id TEXT PRIMARY KEY REFERENCES session_metadata(agent_id) ON DELETE CASCADE,
    baseline TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id             TEXT PRIMARY KEY,
    kind           TEXT NOT NULL,
    status         TEXT NOT NULL DEFAULT 'launched',
    task           TEXT NOT NULL DEFAULT '',
    workspace_name TEXT NOT NULL,
    user_name      TEXT NOT NULL DEFAULT '',
    channel        TEXT NOT NULL DEFAULT '',
    role           TEXT NOT NULL,
    retry_count    INTEGER NOT NULL DEFAULT 0,
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL,
    ticket_id      TEXT REFERENCES tickets(id),
    caller_agent_id TEXT,
    mode           TEXT,
    exec_dir       TEXT,
    custom_launch  TEXT
);
CREATE TABLE IF NOT EXISTS agents (
    job_id     TEXT REFERENCES jobs(id) ON DELETE CASCADE,
    agent_id   TEXT NOT NULL,
    kind       TEXT NOT NULL,
    idx        INTEGER,
    status     TEXT NOT NULL DEFAULT 'launched',
    outcome    TEXT,
    task       TEXT NOT NULL,
    PRIMARY KEY (job_id, agent_id)
);
CREATE TABLE IF NOT EXISTS pending_jobs (
    id              TEXT PRIMARY KEY,
    target_agent_id TEXT NOT NULL,
    envelope        TEXT NOT NULL,
    created_at      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS research_jobs (
    id    TEXT PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
    state TEXT NOT NULL
);
-- ── Workspaces / editor ───────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS workspaces (
    name       TEXT PRIMARY KEY,
    path       TEXT NOT NULL UNIQUE,
    status     TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    maintenance INTEGER NOT NULL DEFAULT 0,
    paused      INTEGER NOT NULL DEFAULT 1,
    maintainer_debounce_mins INTEGER NOT NULL DEFAULT 5,
    maintainer_last_run_at TEXT,
    maintainer_recommendations TEXT,
    diagnostics TEXT,
    diagnostics_generation INTEGER NOT NULL DEFAULT 0,
    notes TEXT NOT NULL DEFAULT '',
    last_analyzed_commit TEXT,
    discovery_generation INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS workspace_contexts (
    workspace_name TEXT NOT NULL REFERENCES workspaces(name) ON DELETE CASCADE,
    role           TEXT,
    content        TEXT NOT NULL,
    created_at     TEXT NOT NULL,
    UNIQUE(workspace_name, role)
);
CREATE TABLE IF NOT EXISTS editor_tabs (
    workspace_name TEXT NOT NULL REFERENCES workspaces(name) ON DELETE CASCADE,
    file_path      TEXT NOT NULL,
    tab_order      INTEGER NOT NULL DEFAULT 0,
    is_active      INTEGER NOT NULL DEFAULT 0,
    is_dirty       INTEGER NOT NULL DEFAULT 0,
    dirty_content  TEXT,
    PRIMARY KEY (workspace_name, file_path)
);
-- ── Users / channels ───────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS users (
    name                TEXT PRIMARY KEY,
    selected_workspace  TEXT,
    image_gen_model     TEXT,
    video_model         TEXT,
    granted_tools       TEXT,
    memory_inventory_day TEXT
);
CREATE TABLE IF NOT EXISTS user_channels (
    user_name   TEXT NOT NULL REFERENCES users(name),
    channel     TEXT NOT NULL,
    identifier  TEXT NOT NULL,
    reply_target TEXT,
    UNIQUE(channel, identifier)
);
-- ── Config ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS config_kv (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS config_model_routing (
    model              TEXT PRIMARY KEY,
    provider_order     TEXT,
    allow_fallbacks    INTEGER
);
-- ── Chat history ───────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS chat_history (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id    TEXT NOT NULL UNIQUE,
    user_name     TEXT NOT NULL,
    direction     TEXT NOT NULL,
    content       TEXT NOT NULL,
    agent_role    TEXT,
    broadcast_id  TEXT,
    workspace     TEXT NOT NULL,
    timestamp     TEXT,
    reply_author  TEXT,
    reply_snippet TEXT
);
-- ── Telegram intake ────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS telegram_intake (
    account_id TEXT NOT NULL,
    update_id  INTEGER NOT NULL,
    state      TEXT NOT NULL,
    payload    TEXT,
    created_at TEXT NOT NULL,
    decided_at TEXT,
    claimed_by TEXT,
    PRIMARY KEY (account_id, update_id)
);
CREATE TABLE IF NOT EXISTS telegram_bursts (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id   TEXT NOT NULL,
    user_name    TEXT NOT NULL,
    reply_target TEXT NOT NULL,
    parts        INTEGER NOT NULL,
    released_by  TEXT NOT NULL,
    released_at  TEXT NOT NULL,
    part_times   TEXT NOT NULL
);
-- ── Ticket chronicle / automations ─────────────────────────────────────
CREATE TABLE IF NOT EXISTS ticket_chronicle (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id      TEXT NOT NULL,
    workspace_name TEXT NOT NULL,
    source_phase   TEXT NOT NULL,
    target_phase   TEXT NOT NULL,
    at             TEXT NOT NULL,
    actor          TEXT
);
CREATE TABLE IF NOT EXISTS automations (
    id                  TEXT PRIMARY KEY,
    session_id          TEXT NOT NULL,
    user_name           TEXT NOT NULL,
    kind                TEXT NOT NULL,
    text                TEXT NOT NULL,
    fire_at             TEXT,
    interval_seconds    INTEGER,
    next_fire_at        TEXT NOT NULL,
    status              TEXT NOT NULL DEFAULT 'active',
    created_at          TEXT NOT NULL,
    trigger             TEXT,
    role                TEXT,
    identifier          TEXT,
    workspace           TEXT,
    retry_at            TEXT,
    unfinished_attempts INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS custom_roles (
    name       TEXT PRIMARY KEY,
    prompt     TEXT NOT NULL,
    tools      TEXT NOT NULL,
    behavior   TEXT NOT NULL,
    created_at TEXT NOT NULL
);
-- ── Indexes ────────────────────────────────────────────────────────────
-- Only the indexes a product query's plan reaches, plus the uniqueness ones.
-- The unreached rest are dropped by [`DROP_UNUSED_CORE_INDEXES`], which
-- carries the audit.
CREATE INDEX IF NOT EXISTS idx_ticket_comments_ticket_id ON ticket_comments(ticket_id);
CREATE INDEX IF NOT EXISTS idx_sessions_agent_id ON sessions(agent_id, id);
CREATE INDEX IF NOT EXISTS idx_jobs_kind_status ON jobs(kind, status);
CREATE UNIQUE INDEX IF NOT EXISTS idx_agents_anchor ON agents(agent_id) WHERE job_id IS NULL;
CREATE INDEX IF NOT EXISTS idx_pending_jobs_agent_created ON pending_jobs(target_agent_id, created_at);
CREATE UNIQUE INDEX IF NOT EXISTS workspace_contexts_null_role ON workspace_contexts(workspace_name) WHERE role IS NULL;
CREATE INDEX IF NOT EXISTS idx_chat_history_user_ws_id ON chat_history(user_name, workspace, id);
CREATE INDEX IF NOT EXISTS idx_tickets_title_fts ON tickets USING fts (title) WITH (tokenizer = 'ngram');
CREATE INDEX IF NOT EXISTS idx_tickets_board_active ON tickets (is_archived, priority ASC, created_at DESC);
CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_phase_ticket ON jobs(kind, ticket_id) WHERE ticket_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_ticket_chronicle_ws_id ON ticket_chronicle(workspace_name, id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_ticket_chronicle_dedup ON ticket_chronicle(ticket_id, workspace_name, source_phase, target_phase, at);
CREATE INDEX IF NOT EXISTS idx_automations_due ON automations(status, next_fire_at);
CREATE INDEX IF NOT EXISTS idx_tickets_workspace_phase ON tickets (workspace_name, phase, is_archived, priority ASC, created_at DESC);";
    /// The core ids 0.10.0 recorded: 24–78 minus the logs-target entries.
    const V0_10_0_CORE_IDS: &[&str] = &[
        "24", "25", "27", "28", "29", "30", "31", "32", "33", "34", "36", "37", "38", "39", "40",
        "41", "42", "43", "44", "45", "46", "47", "48", "49", "50", "51", "52", "53", "54", "55",
        "56", "57", "59", "60", "61", "62", "63", "65", "66", "67", "68", "69", "70", "72", "73",
        "74", "75", "76", "77", "78",
    ];
    /// One column's declared shape from `PRAGMA table_info`.
    #[derive(Debug, PartialEq, Eq)]
    struct ColumnShape {
        declared: String,
        not_null: i64,
        default: Option<String>,
        pk: i64,
    }

    /// Table → column name → that column's declared shape.
    async fn column_shapes(
        conn: &Connection,
        table: &str,
    ) -> std::collections::BTreeMap<String, ColumnShape> {
        conn.query(&format!("PRAGMA table_info({table})"), ())
            .await
            .expect("read table_info")
            .into_iter()
            .map(|row| {
                (
                    row.get::<String>(1).expect("column name"),
                    ColumnShape {
                        declared: row.get::<String>(2).expect("declared type"),
                        not_null: row.get::<i64>(3).expect("notnull"),
                        default: row.get::<Option<String>>(4).expect("default"),
                        pk: row.get::<i64>(5).expect("pk"),
                    },
                )
            })
            .collect()
    }

    /// Every user table with its column names and declared shapes, sorted for parity comparison.
    async fn schema_shape(conn: &Connection) -> Vec<(String, Vec<(String, String)>)> {
        let mut tables = table_names(conn).await;
        tables.sort();
        let mut shape = Vec::with_capacity(tables.len());
        for table in tables {
            let columns = column_shapes(conn, &table)
                .await
                .into_iter()
                .map(|(name, declared)| {
                    let shape = format!(
                        "{} notnull={} default={:?} pk={}",
                        declared.declared, declared.not_null, declared.default, declared.pk
                    );
                    (name, shape)
                })
                .collect();
            shape.push((table, columns));
        }
        shape
    }

    /// A store in the v0.10.0 shape: that release's baseline text, its recorded ids, and nothing
    /// else.
    async fn v0_10_0_store(db_path: &std::path::Path, schema: &str, ids: &[&str]) -> Connection {
        let conn = crate::db::open_with_schema(db_path, "")
            .await
            .expect("open the v0.10.0 fixture store");
        conn.execute_batch(schema).await.expect("v0.10.0 baseline");
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations (\
             id TEXT PRIMARY KEY, applied_at TEXT NOT NULL)",
            (),
        )
        .await
        .expect("create the fixture ledger");
        for id in ids {
            conn.execute(
                "INSERT INTO schema_migrations (id, applied_at) VALUES (?1, ?2)",
                params![*id, crate::db::now()],
            )
            .await
            .expect("record a v0.10.0 id");
        }
        conn
    }

    /// Entry `88` carries a retired `send_outcomes` row onto the dispatch row before dropping the
    /// table, so an id a script still holds keeps answering; a store without entry `86` is
    /// unaffected.
    #[tokio::test]
    async fn the_retired_send_outcomes_rows_become_their_dispatch_rows() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = v0_10_0_store(
            &crate::db::store_db_path(&tmp.path().join("upgrade"), crate::db::CONSOLIDATED_DB_NAME),
            V0_10_0_CORE_SCHEMA,
            V0_10_0_CORE_IDS,
        )
        .await;
        // The retired entry `86`'s table, with one finished and one still-running receipt.
        conn.execute(
            "CREATE TABLE send_outcomes (id TEXT PRIMARY KEY, state TEXT NOT NULL, answer TEXT, \
             reason TEXT, shape TEXT, chain_steps INTEGER, created_at TEXT NOT NULL, \
             finished_at TEXT)",
            (),
        )
        .await
        .expect("the retired table");
        for (id, state, finished) in [
            ("retired_done", "done", Some("2024-01-01T00:00:01+00:00")),
            ("retired_running", "running", None),
        ] {
            conn.execute(
                "INSERT INTO send_outcomes (id, state, answer, shape, created_at, finished_at) \
                 VALUES (?1, ?2, 'the answer', 'none', '2024-01-01T00:00:00+00:00', ?3)",
                params![id, state, finished],
            )
            .await
            .expect("a receipt on the retired table");
        }

        run_migrations(&conn, TargetDb::Core)
            .await
            .expect("upgrade the store");

        for (id, expected) in [("retired_done", "done"), ("retired_running", "launched")] {
            let (kind, status) = conn
                .query("SELECT kind, status FROM jobs WHERE id = ?1", params![id])
                .await
                .expect("read the carried record")
                .first()
                .map(|row| {
                    (
                        row.get::<String>(0).unwrap_or_default(),
                        row.get::<String>(1).unwrap_or_default(),
                    )
                })
                .expect("the receipt survives as a dispatch row");
            assert_eq!(kind, "turn", "{id}: a command-line handover's record");
            assert_eq!(status, expected, "{id}");
        }
        let table_left: i64 = conn
            .query(
                "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name = 'send_outcomes'",
                (),
            )
            .await
            .expect("look for the retired table")
            .first()
            .and_then(|row| row.get::<i64>(0).ok())
            .unwrap_or_default();
        assert_eq!(table_left, 0, "the second record is gone, not kept beside");
    }

    /// Entry `96`: a store that carries the retired free-text rules column loses it; the workspace
    /// rows survive.
    #[tokio::test]
    async fn dropping_the_workspace_rules_column_keeps_the_rows() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = v0_10_0_store(
            &crate::db::store_db_path(&tmp.path().join("upgrade"), crate::db::CONSOLIDATED_DB_NAME),
            V0_10_0_CORE_SCHEMA,
            V0_10_0_CORE_IDS,
        )
        .await;
        conn.execute(
            "INSERT INTO workspaces (name, path, created_at, updated_at, notes) \
             VALUES ('retired_rules', '/tmp/retired_rules', ?1, ?1, 'never touch the live store')",
            params![crate::db::now()],
        )
        .await
        .expect("seed a workspace carrying the retired field");
        assert!(
            column_exists(&conn, "workspaces", "notes").await.unwrap(),
            "the fixture predates the drop"
        );

        run_migrations(&conn, TargetDb::Core)
            .await
            .expect("upgrade the store");

        assert!(
            !column_exists(&conn, "workspaces", "notes").await.unwrap(),
            "the retired field is gone, not left behind"
        );
        let kept = conn
            .query(
                "SELECT name FROM workspaces WHERE name = 'retired_rules'",
                (),
            )
            .await
            .expect("read the workspace row");
        assert_eq!(kept.len(), 1, "the row survives its column");

        // The body's own guard: a store without the column is a no-op, never a failed read.
        run_drop_workspace_notes(&conn)
            .await
            .expect("a second run is a no-op");
    }

    /// Entry `100`: an existing store loses the four write-only columns, its rows survive, the
    /// body's own guard makes a re-run a no-op, and the upgraded shape matches a fresh store's.
    #[tokio::test]
    async fn dropping_the_write_only_columns_keeps_the_rows_and_matches_a_fresh_store() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = v0_10_0_store(
            &crate::db::store_db_path(&tmp.path().join("upgrade"), crate::db::CONSOLIDATED_DB_NAME),
            V0_10_0_CORE_SCHEMA,
            V0_10_0_CORE_IDS,
        )
        .await;
        conn.execute_batch(
            "INSERT INTO workspaces (name, path, created_at, updated_at) \
                 VALUES ('ws', '/tmp/ws', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z'); \
             INSERT INTO session_metadata (agent_id, last_activity, created_at) \
                 VALUES ('a', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z'); \
             INSERT INTO chat_history (message_id, user_name, direction, content, workspace, broadcast_id) \
                 VALUES ('m', 'user', 'user', 'hi', 'ws', 'b-1'); \
             INSERT INTO custom_roles (name, prompt, tools, behavior, created_at) \
                 VALUES ('r', 'p', '[]', 'continuous', '2026-01-01T00:00:00Z'); \
             INSERT INTO workspace_contexts (workspace_name, role, content, created_at) \
                 VALUES ('ws', 'engineer', 'ctx', '2026-01-01T00:00:00Z');",
        )
        .await
        .expect("seed the write-only column values");
        for (table, column) in WRITE_ONLY_COLUMNS {
            assert!(
                column_exists(&conn, table, column).await.unwrap(),
                "the fixture predates the drop of {table}.{column}"
            );
        }

        run_migrations(&conn, TargetDb::Core)
            .await
            .expect("upgrade the store");

        for (table, column) in WRITE_ONLY_COLUMNS {
            assert!(
                !column_exists(&conn, table, column).await.unwrap(),
                "{table}.{column} is dropped"
            );
            let kept = conn
                .query(&format!("SELECT COUNT(*) FROM {table}"), ())
                .await
                .unwrap()[0]
                .get::<i64>(0)
                .unwrap();
            assert_eq!(kept, 1, "{table} keeps its row");
        }

        run_drop_write_only_columns(&conn)
            .await
            .expect("a second run is a no-op");

        let fresh = crate::db::open_consolidated_store(&tmp.path().join("fresh"))
            .await
            .expect("fresh store");
        for table in [
            "session_metadata",
            "chat_history",
            "custom_roles",
            "workspace_contexts",
        ] {
            assert_eq!(
                column_shapes(&conn, table).await,
                column_shapes(&fresh, table).await,
                "the upgraded {table} shape equals a fresh store's"
            );
        }
    }

    /// Entry `102`: a store carrying the durable duplicate picture count loses the column, its
    /// session row survives, the body's own guard makes a re-run a no-op, and the upgraded shape
    /// matches a fresh store's.
    #[tokio::test]
    async fn dropping_the_stored_picture_count_keeps_the_session_row_and_matches_a_fresh_store() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = v0_10_0_store(
            &crate::db::store_db_path(&tmp.path().join("upgrade"), crate::db::CONSOLIDATED_DB_NAME),
            V0_10_0_CORE_SCHEMA,
            V0_10_0_CORE_IDS,
        )
        .await;
        conn.execute(
            "INSERT INTO session_metadata (agent_id, last_activity, image_count) \
             VALUES ('retired_count', ?1, 7)",
            params![crate::db::now()],
        )
        .await
        .expect("seed a session carrying the duplicate count");
        assert!(
            column_exists(&conn, "session_metadata", "image_count")
                .await
                .unwrap(),
            "the fixture predates the drop"
        );

        run_migrations(&conn, TargetDb::Core)
            .await
            .expect("upgrade the store");

        assert!(
            !column_exists(&conn, "session_metadata", "image_count")
                .await
                .unwrap(),
            "the duplicate column is gone, not left behind"
        );
        let kept = conn
            .query(
                "SELECT agent_id FROM session_metadata WHERE agent_id = 'retired_count'",
                (),
            )
            .await
            .expect("read the session row");
        assert_eq!(kept.len(), 1, "the row survives its column");

        run_drop_session_metadata_image_count(&conn)
            .await
            .expect("a second run is a no-op");

        let fresh = crate::db::open_consolidated_store(&tmp.path().join("fresh"))
            .await
            .expect("fresh store");
        assert_eq!(
            column_shapes(&conn, "session_metadata").await,
            column_shapes(&fresh, "session_metadata").await,
            "the upgraded session_metadata shape equals a fresh store's"
        );
    }

    /// Entry `105` and the restored baseline: a fresh logs store declares `llm_failures` with its
    /// 16 columns and no index, and its ledger holds the baseline, `90` and `105` only (`101` stays
    /// retired).
    #[tokio::test]
    async fn fresh_logs_store_declares_the_failure_trail_without_an_index() {
        let tmp = tempfile::TempDir::new().unwrap();
        let fresh = crate::db::open_with_schema(
            &crate::db::store_db_path(&tmp.path().join("fresh"), crate::db::LOG_DB_NAME),
            "",
        )
        .await
        .expect("open the fresh logs store");
        run_migrations(&fresh, TargetDb::Logs)
            .await
            .expect("fresh logs catalog");

        let tables = table_names(&fresh).await;
        assert!(
            tables.iter().any(|table| table == "llm_failures"),
            "a fresh logs store declares llm_failures"
        );
        let columns = column_shapes(&fresh, "llm_failures").await;
        let mut names: Vec<&str> = columns.keys().map(String::as_str).collect();
        names.sort_unstable();
        assert_eq!(
            names,
            [
                "agent_id",
                "attempt",
                "attempt_duration_ms",
                "error_chain",
                "failure_class",
                "finish_reason",
                "id",
                "model",
                "operation_id",
                "purpose",
                "recorded_at",
                "retry_after_ms",
                "role",
                "routing",
                "ticket_id",
                "workspace",
            ],
            "llm_failures has its exact 16 columns"
        );
        assert!(
            index_defs(&fresh)
                .await
                .values()
                .all(|sql| !sql.contains("llm_failures")),
            "llm_failures carries no index"
        );
        let mut applied = recorded_ids(&fresh).await;
        applied.sort();
        assert_eq!(
            applied,
            ["105", "26", "90"].map(String::from),
            "fresh logs applies the baseline, entry 90 and entry 105 only"
        );
    }

    /// Entry `105`: a store that applied the retired `101` drop gets `llm_failures` back, its
    /// request stats survive, and its schema and indexes match a fresh logs store's.
    #[tokio::test]
    async fn restoring_the_failure_trail_matches_a_fresh_logs_store() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = crate::db::open_with_schema(
            &crate::db::store_db_path(&tmp.path().join("upgrade"), crate::db::LOG_DB_NAME),
            "",
        )
        .await
        .expect("open the existing logs store");
        let before_105: Vec<Migration> = MIGRATIONS
            .iter()
            .copied()
            .filter(|migration| migration.id != "105")
            .collect();
        run_catalog(&conn, TargetDb::Logs, &before_105)
            .await
            .expect("seed the pre-105 logs catalog");
        conn.execute_batch(
            "DROP TABLE llm_failures; \
             INSERT INTO schema_migrations (id, applied_at) \
                 VALUES ('101', '2026-01-01T00:00:00Z'); \
             INSERT INTO llm_requests (recorded_at, purpose, model, duration_ms, retry_attempts) \
                 VALUES ('2026-01-01T00:00:00Z', 'p', 'm', 1, 0);",
        )
        .await
        .expect("simulate a store that applied the retired 101 drop");
        assert!(
            !table_names(&conn)
                .await
                .iter()
                .any(|table| table == "llm_failures"),
            "the pre-105 store has no failure table"
        );

        run_migrations(&conn, TargetDb::Logs)
            .await
            .expect("upgrade the logs store");

        assert!(
            table_names(&conn)
                .await
                .iter()
                .any(|table| table == "llm_failures"),
            "entry 105 restores the failure table"
        );
        let kept = conn
            .query("SELECT COUNT(*) FROM llm_requests", ())
            .await
            .unwrap()[0]
            .get::<i64>(0)
            .unwrap();
        assert_eq!(kept, 1, "the aggregate request statistics survive");

        let fresh = crate::db::open_with_schema(
            &crate::db::store_db_path(&tmp.path().join("fresh"), crate::db::LOG_DB_NAME),
            "",
        )
        .await
        .expect("open the fresh logs store");
        run_migrations(&fresh, TargetDb::Logs)
            .await
            .expect("fresh logs catalog");
        assert_eq!(
            schema_shape(&conn).await,
            schema_shape(&fresh).await,
            "the upgraded logs schema equals a fresh store's"
        );
        assert_eq!(
            index_defs(&conn).await,
            index_defs(&fresh).await,
            "the upgraded logs indexes equal a fresh store's"
        );
    }

    /// Entry `105`: a pre-105 store that still carries `llm_failures` rows keeps them untouched,
    /// and re-running the body is a no-op.
    #[tokio::test]
    async fn restoring_the_failure_trail_keeps_existing_rows_and_is_idempotent() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = crate::db::open_with_schema(
            &crate::db::store_db_path(&tmp.path().join("upgrade"), crate::db::LOG_DB_NAME),
            "",
        )
        .await
        .expect("open the existing logs store");
        let before_105: Vec<Migration> = MIGRATIONS
            .iter()
            .copied()
            .filter(|migration| migration.id != "105")
            .collect();
        run_catalog(&conn, TargetDb::Logs, &before_105)
            .await
            .expect("seed the pre-105 logs catalog");
        conn.execute(
            "INSERT INTO llm_failures (operation_id, recorded_at, purpose, model, attempt, \
             failure_class) VALUES ('op', '2026-01-01T00:00:00Z', 'p', 'm', 1, 'c')",
            (),
        )
        .await
        .expect("seed an existing failure row");

        run_migrations(&conn, TargetDb::Logs)
            .await
            .expect("apply entry 105");

        let rows = conn
            .query("SELECT COUNT(*) FROM llm_failures", ())
            .await
            .unwrap()[0]
            .get::<i64>(0)
            .unwrap();
        assert_eq!(rows, 1, "the row survives entry 105");

        conn.execute_batch(LLM_FAILURES_TABLE)
            .await
            .expect("re-run the 105 DDL once");
        conn.execute_batch(LLM_FAILURES_TABLE)
            .await
            .expect("re-run the 105 DDL twice");
        let rows = conn
            .query("SELECT COUNT(*) FROM llm_failures", ())
            .await
            .unwrap()[0]
            .get::<i64>(0)
            .unwrap();
        assert_eq!(
            rows, 1,
            "re-running the DDL leaves the existing rows untouched"
        );
    }

    /// Entry `82` puts every install on the shipped image/video model lists: a hand-edited list is
    /// overwritten by design.
    #[tokio::test]
    async fn set_media_model_lists_overwrites_hand_edited_lists() {
        let image_key = crate::config::CONFIG_KEY_IMAGE_GEN_MODELS;
        let video_key = crate::config::CONFIG_KEY_VIDEO_MODELS;
        let shipped = vec![
            (
                image_key.to_string(),
                crate::config::SHIPPED_IMAGE_GEN_MODELS.to_string(),
            ),
            (
                video_key.to_string(),
                crate::config::SHIPPED_VIDEO_MODELS.to_string(),
            ),
        ];
        let lists = |rows: Vec<(String, String)>| {
            rows.into_iter()
                .filter(|(key, _)| key == image_key || key == video_key)
                .collect::<Vec<_>>()
        };

        let tmp = tempfile::TempDir::new().unwrap();
        let conn = crate::db::open_consolidated_store(tmp.path())
            .await
            .expect("fresh store");
        assert_eq!(
            lists(config_kv_rows(&conn).await),
            shipped,
            "a fresh store must run the catalog onto the shipped lists"
        );

        conn.execute(
            "UPDATE config_kv SET value = 'hand/pick' WHERE key IN (?1, ?2)",
            params![image_key, video_key],
        )
        .await
        .unwrap();
        run_set_media_model_lists(&conn)
            .await
            .expect("re-run entry 82");
        assert_eq!(
            lists(config_kv_rows(&conn).await),
            shipped,
            "a hand-edited list is replaced, otherwise the new defaults never reach the install"
        );

        conn.execute(
            "DELETE FROM config_kv WHERE key IN (?1, ?2)",
            params![image_key, video_key],
        )
        .await
        .unwrap();
        run_set_media_model_lists(&conn)
            .await
            .expect("re-run entry 82 with no rows");
        assert_eq!(
            lists(config_kv_rows(&conn).await),
            shipped,
            "an install predating the rows must receive them too"
        );
    }

    /// One `TEXT` column of one row, decoded as a string list.
    async fn string_list(conn: &Connection, table: &str, column: &str, name: &str) -> Vec<String> {
        let raw: String = conn
            .query(
                &format!("SELECT {column} FROM {table} WHERE name = ?1"),
                params![name],
            )
            .await
            .expect("read the row")[0]
            .get(0)
            .expect("the column");
        serde_json::from_str(&raw).expect("a stored list")
    }

    /// One automation's trigger, decoded.
    async fn trigger_of(conn: &Connection, id: &str) -> serde_json::Value {
        let raw: String = conn
            .query("SELECT trigger FROM automations WHERE id = ?1", params![id])
            .await
            .expect("read the row")[0]
            .get(0)
            .expect("the trigger");
        serde_json::from_str(&raw).expect("a stored trigger")
    }

    /// Entry `97` on the account and custom-role surfaces: every stored entry moves to the
    /// surviving tool name, preserving its reach; a script entry sharing an old name is left alone.
    #[tokio::test]
    async fn migrate_tool_names_repoints_stored_grants() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = crate::db::open_consolidated_store(tmp.path())
            .await
            .expect("fresh store");
        conn.execute(
            "INSERT INTO users (name, granted_tools) VALUES ('guest', ?1)",
            params![
                r#"["analyze","analyze:quick","image_gen:x","document","custom:send","mahbot_config"]"#
            ],
        )
        .await
        .unwrap();
        conn.execute(
            "INSERT INTO custom_roles (name, prompt, tools, behavior) VALUES ('r', 'p', ?1, 'continuous')",
            params![r#"["send:worker","send:worker,worker","send:guest","analyze","analyze:deep","document","document:render","add_automation","remove_automation"]"#],
        )
        .await
        .unwrap();

        run_migrate_tool_names(&conn).await.expect("entry 97");

        assert_eq!(
            string_list(&conn, "users", "granted_tools", "guest").await,
            ["agents", "custom:send"],
            "a script named after an old tool stays a script; a retired name and a kind suffix on a \
             whole-tool grant both granted nothing and are dropped"
        );
        let tools = string_list(&conn, "custom_roles", "tools", "r").await;
        // A role that held `document` and not `read` keeps page drawing: the entry becomes both
        // `edit` and `read`, in the position `document` held and ahead of the automations. A
        // hand-written `send:guest` and a `document:render` both granted nothing — no grammar
        // accepted them — so they become no entry at all, and a repeated kind is written once.
        assert_eq!(
            tools,
            [
                "agents:dispatch:worker,research:quick,stop,research:deep",
                "edit",
                "read",
                "automations:add,remove"
            ],
            "each old tool's entries merge into one; a bare `analyze` stays quick-only and its \
             cancel is the `stop` kind"
        );
        crate::tools::grants::parse(&tools).expect("the grammar accepts the migrated list");

        // A crash before the ledger recorded entry 97 runs its body again: a migrated list — the
        // kind-carrying `agents` and `automations` entries included — comes back unchanged.
        run_migrate_tool_names(&conn)
            .await
            .expect("entry 97 re-run");
        assert_eq!(
            string_list(&conn, "users", "granted_tools", "guest").await,
            ["agents", "custom:send"],
            "a re-run of the migration loses no granted tool"
        );
        assert_eq!(
            string_list(&conn, "custom_roles", "tools", "r").await,
            tools,
            "a re-run of the migration loses no granted kind"
        );
    }

    /// Entry `97` on automation triggers: a built-in's tool and action move to the surviving door,
    /// and a row that never recorded the bit names a script, which is never repointed.
    #[tokio::test]
    async fn migrate_tool_names_repoints_automation_triggers() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = crate::db::open_consolidated_store(tmp.path())
            .await
            .expect("fresh store");
        for (id, trigger) in [
            (
                "a",
                r#"{"tool":"analyze","args":{"message":"x"},"builtin":true}"#,
            ),
            (
                "b",
                r#"{"tool":"send","args":{"message":"x"},"builtin":false}"#,
            ),
            (
                "c",
                r#"{"tool":"document","args":{"action":"render","path":"a.pdf","page":2},"builtin":true}"#,
            ),
            (
                "d",
                r#"{"tool":"document","args":{"action":"docx_edit"},"builtin":true}"#,
            ),
            (
                "e",
                r#"{"tool":"mahbot_config","args":{"action":"profile","workspace":"w"},"builtin":true}"#,
            ),
            (
                "f",
                r#"{"tool":"edit","args":{"path":"a.txt","content":"x"},"builtin":true}"#,
            ),
            (
                "g",
                r#"{"tool":"edit","args":{"path":"a.txt","old_string":"a","new_string":"b"},"builtin":true}"#,
            ),
            (
                "i",
                r#"{"tool":"analyze","args":{"action":"cancel","job_id":"j"},"builtin":true}"#,
            ),
            (
                "h",
                r#"{"tool":"document","args":{"action":"create","format":"docx","file_name":"report","content":[{"type":"paragraph","text":"x"}]},"builtin":true}"#,
            ),
            // No bit at all: a row written before the bit names a script, never a tool.
            ("j", r#"{"tool":"analyze","args":{"message":"x"}}"#),
        ] {
            conn.execute(
                "INSERT INTO automations (id, session_id, user_name, kind, text, next_fire_at, created_at, trigger) \
                 VALUES (?1, 's', 'admin', 'one-shot', 't', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', ?2)",
                params![id, trigger],
            )
            .await
            .unwrap();
        }

        run_migrate_tool_names(&conn).await.expect("entry 97");

        let research = trigger_of(&conn, "a").await;
        assert_eq!(research["tool"], "agents");
        assert_eq!(research["args"]["action"], "research");
        assert_eq!(
            trigger_of(&conn, "b").await["tool"],
            "send",
            "a custom script is never repointed"
        );
        let rendered = trigger_of(&conn, "c").await;
        assert_eq!(rendered["tool"], "read", "a page drawing is a reading now");
        assert!(
            rendered["args"].get("action").is_none(),
            "`read` has no action: {rendered}"
        );
        assert_eq!(rendered["args"]["page"], 2, "the arguments mean the same");
        let edited = trigger_of(&conn, "d").await;
        assert_eq!(edited["tool"], "edit");
        assert_eq!(edited["args"]["action"], "docx_edit", "the action stays");
        let profiled = trigger_of(&conn, "e").await;
        assert_eq!(profiled["tool"], "workspace", "the profile lives there now");
        assert_eq!(profiled["args"]["action"], "profile");
        assert_eq!(
            trigger_of(&conn, "f").await["args"]["action"],
            "create",
            "the old `edit` had no action: a call with no string to find is a create"
        );
        assert_eq!(trigger_of(&conn, "g").await["args"]["action"], "replace");
        let created = trigger_of(&conn, "h").await;
        assert_eq!(created["tool"], "edit", "a created document is `edit`'s");
        assert_eq!(created["args"]["action"], "create");
        assert_eq!(
            created["args"]["path"], "report.docx",
            "the old `file_name` becomes the `path` the new action needs, with its format's \
             extension"
        );
        assert!(
            created["args"].get("file_name").is_none(),
            "the old name does not travel beside the path: {created}"
        );
        assert_eq!(
            created["args"]["format"], "docx",
            "every other argument is kept"
        );
        assert_eq!(created["args"]["content"][0]["text"], "x");
        let cancelled = trigger_of(&conn, "i").await;
        assert_eq!(cancelled["tool"], "agents");
        assert_eq!(
            cancelled["args"]["action"], "stop",
            "ending a round is `stop`, which takes the same `job_id`"
        );
        assert_eq!(cancelled["args"]["job_id"], "j");
        assert_eq!(
            trigger_of(&conn, "j").await["tool"],
            "analyze",
            "a row without the bit names a script"
        );
    }

    #[tokio::test]
    async fn entry_98_strips_old_profiles_and_deletes_unreadable_rows() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = crate::db::open_consolidated_store(tmp.path())
            .await
            .expect("fresh store");
        conn.execute(
            "INSERT INTO workspaces (name, path, status, created_at, updated_at, profile_confirmed, profile) \
             VALUES ('ws98', '/tmp/ws98', 'ready', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', 1, ?1)",
            params![
                r#"{"stages":{"planning":["manager"]},"roles":{" analysis ":"builtin"," reviewer ":"mine"},"criteria":{" reviewer ":"only diff","analysis":"old","in_development":"ignored"}}"#
            ],
        )
        .await
        .unwrap();
        let insert_job = |id: &str, kind: &str, custom_launch: Option<&str>| {
            let conn = &conn;
            let id = id.to_string();
            let kind = kind.to_string();
            let custom_launch = custom_launch.map(str::to_string);
            async move {
                conn.execute(
                    "INSERT INTO jobs (id, kind, status, workspace_name, role, created_at, updated_at, custom_launch) \
                     VALUES (?1, ?2, 'launched', 'ws98', 'engineer', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', ?3)",
                    params![id.as_str(), kind.as_str(), custom_launch],
                )
                .await
                .unwrap();
            }
        };
        insert_job("removed_kind", "implement", None).await;
        insert_job("bad_launch", "turn", Some("{not json")).await;
        insert_job("bad_research", "research", None).await;
        insert_job("empty_research", "research", None).await;
        insert_job("bad_pending", "turn", None).await;
        conn.execute(
            "INSERT INTO research_jobs (id, state) VALUES ('bad_research', 'not-json')",
            (),
        )
        .await
        .unwrap();
        conn.execute(
            "INSERT INTO research_jobs (id, state) VALUES ('empty_research', '   ')",
            (),
        )
        .await
        .unwrap();
        conn.execute(
            "INSERT INTO pending_jobs (id, target_agent_id, envelope, created_at) \
             VALUES ('bad_pending', 'target', '{not json', '2026-01-01T00:00:00Z')",
            (),
        )
        .await
        .unwrap();
        conn.execute(
            "INSERT INTO session_metadata (agent_id, last_activity, reply_to, extract) \
             VALUES ('bad_session', '2026-01-01T00:00:00Z', '{not json', '{not json')",
            (),
        )
        .await
        .unwrap();
        conn.execute(
            "INSERT INTO users (name, granted_tools) \
             VALUES ('bad_grants', '{not json'), ('good_grants', '[\"alpha\"]')",
            (),
        )
        .await
        .unwrap();
        conn.execute(
            "INSERT INTO user_channels (user_name, channel, identifier) \
             VALUES ('bad_grants', 'gui', 'bad')",
            (),
        )
        .await
        .unwrap();

        run_clean_stored_records(&conn).await.expect("entry 98");

        let rows = conn
            .query("SELECT profile FROM workspaces WHERE name = 'ws98'", ())
            .await
            .unwrap();
        let profile = rows[0].get::<Option<String>>(0).unwrap().unwrap();
        assert!(profile.contains(r#""reviewer":"mine""#), "{profile}");
        assert!(profile.contains(r#""reviewer":"only diff""#), "{profile}");
        assert!(!profile.contains("analysis"), "{profile}");
        assert!(!profile.contains("stages"), "{profile}");
        assert!(!profile.contains("in_development"), "{profile}");

        for id in [
            "removed_kind",
            "bad_launch",
            "bad_research",
            "empty_research",
            "bad_pending",
        ] {
            let left = conn
                .query("SELECT 1 FROM jobs WHERE id = ?1", params![id])
                .await
                .unwrap();
            assert!(left.is_empty(), "job {id} is gone");
        }
        let pending = conn
            .query("SELECT 1 FROM pending_jobs WHERE id = 'bad_pending'", ())
            .await
            .unwrap();
        assert!(pending.is_empty(), "the unreadable pending row is gone");
        for id in ["bad_research", "empty_research"] {
            let research = conn
                .query("SELECT 1 FROM research_jobs WHERE id = ?1", params![id])
                .await
                .unwrap();
            assert!(research.is_empty(), "research row {id} is gone");
        }
        let meta = conn
            .query(
                "SELECT reply_to, extract FROM session_metadata WHERE agent_id = 'bad_session'",
                (),
            )
            .await
            .unwrap();
        assert!(meta[0].get::<Option<String>>(0).unwrap().is_none());
        assert!(meta[0].get::<Option<String>>(1).unwrap().is_none());
        let bad_user = conn
            .query(
                "SELECT granted_tools FROM users WHERE name = 'bad_grants'",
                (),
            )
            .await
            .unwrap();
        assert_eq!(
            bad_user[0].get::<Option<String>>(0).unwrap(),
            None,
            "the account survives with its unreadable grants cleared"
        );
        let bad_channels = conn
            .query(
                "SELECT 1 FROM user_channels WHERE user_name = 'bad_grants'",
                (),
            )
            .await
            .unwrap();
        assert!(!bad_channels.is_empty(), "its channel bindings survive");
        let good_user = conn
            .query(
                "SELECT granted_tools FROM users WHERE name = 'good_grants'",
                (),
            )
            .await
            .unwrap();
        assert_eq!(
            good_user[0].get::<Option<String>>(0).unwrap().as_deref(),
            Some(r#"["alpha"]"#),
            "a readable account keeps its grants"
        );
    }

    #[tokio::test]
    async fn entry_99_drops_pre_identity_pending_envelopes() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = v0_10_0_store(
            &crate::db::store_db_path(
                &tmp.path().join("identity"),
                crate::db::CONSOLIDATED_DB_NAME,
            ),
            V0_10_0_CORE_SCHEMA,
            V0_10_0_CORE_IDS,
        )
        .await;
        let before_99: Vec<Migration> = MIGRATIONS
            .iter()
            .copied()
            .filter(|migration| migration.id.parse::<u32>().is_ok_and(|id| id < 99))
            .collect();
        run_catalog(&conn, TargetDb::Core, &before_99)
            .await
            .expect("upgrade the store to entry 98");
        assert!(
            !column_exists(&conn, "sessions", "turn_id").await.unwrap(),
            "the pre-99 store predates the identity columns"
        );
        conn.execute(
            "INSERT INTO jobs (id, kind, status, workspace_name, role, created_at, updated_at) \
             VALUES ('old_pending', 'turn', 'launched', 'ws99', 'worker', \
                     '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')",
            (),
        )
        .await
        .unwrap();
        conn.execute(
            "INSERT INTO pending_jobs (id, target_agent_id, envelope, created_at) \
             VALUES ('old_pending', 'target', '{\"kind\":\"ImplementResult\"}', \
                     '2026-01-01T00:00:00Z')",
            (),
        )
        .await
        .unwrap();
        conn.execute(
            "INSERT INTO sessions (agent_id, role, content, created_at) \
             VALUES ('target', 'user', 'already landed before the update', \
                     '2026-01-01T00:00:00Z')",
            (),
        )
        .await
        .unwrap();

        run_migrations(&conn, TargetDb::Core)
            .await
            .expect("apply entry 99 through the catalog");

        assert!(
            column_exists(&conn, "sessions", "turn_id").await.unwrap()
                && column_exists(&conn, "sessions", "pending_job_id")
                    .await
                    .unwrap(),
            "entry 99 adds the identity columns"
        );
        for table in ["pending_jobs", "jobs"] {
            let left = conn
                .query(
                    &format!("SELECT 1 FROM {table} WHERE id = 'old_pending'"),
                    (),
                )
                .await
                .unwrap();
            assert!(left.is_empty(), "the pre-identity row is gone from {table}");
        }
        let rows = conn
            .query("SELECT content FROM sessions WHERE agent_id = 'target'", ())
            .await
            .unwrap();
        assert_eq!(
            rows[0].get::<String>(0).unwrap(),
            "already landed before the update",
            "the delivered message stays in the conversation"
        );
    }
}
