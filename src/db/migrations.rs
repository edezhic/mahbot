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
//! Entry `24` builds the whole current-shape core schema (including the `launches` table and its
//! indexes through the single shared [`launches_table_sql!`] definition) and entry `26` the whole
//! logs schema, every statement `IF NOT EXISTS`: a fresh install converges in one pass, and on an
//! existing store both are strict no-ops, since a baseline cannot upfill a file that already
//! exists. Entry `106` backfills launch records and applies the same shared launch DDL idempotently
//! on upgrades.
//!
//! # What stays in the catalog
//!
//! An entry stays only if it changes the end state of a brand-new database, or if it can still be
//! pending on a database that has run a 0.10.x build. Confusing the two halves is how a column,
//! table or default disappears from an installation that has not reached the newest release, so
//! `24`/`26` always stay and of the upgrade half only `79`–`83`, `85` and `87`–`100`,
//! `102`–`124`.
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
//! - `88`–`103` — recorded by 0.12.2 (`101` retired above); `104`–`124` — no shipped build
//!   records them. `106` is the durable launch record (`launches`), the single home of launch
//!   facts; `107` deletes the session-pin rows and their partial index; `108` replaces the
//!   per-user and list-shaped media model settings with one global model each; `109` adds the
//!   per-slot provider priority columns to `config_model_routing`; `110` moves each active
//!   account's legacy `.compaction/` dumps into its personal workspace's `compactions/` folder;
//!   `111` adds the durable inbound acceptance ledger (`inbound_messages`); `112` and `113` were
//!   cut before shipping, so on a store at or below 0.12.2 they simply do not apply; `114` adds
//!   the permanent daily usage aggregates table (`usage_daily`); `115` adds
//!   `automations.daily_time` and seeds the admin's three default daily reminders; `116` retires
//!   the shared chat provider priority list, moving a chat row's `provider_order` into its empty
//!   slot columns and leaving media rows untouched; `117` adds
//!   `session_metadata.context_version`, the version of the cached Manager context block; `118`
//!   drops the `editor_tabs` table and the `users.selected_workspace` column, retiring the
//!   active-workspace picker; `119` replaces the legacy agent/session/job model with
//!   `conversations` and `agent_messages`, migrating surviving conversations, sessions, metadata,
//!   pending work and pause notices, rewriting custom-role grants and references, and dropping
//!   the legacy job/launch tables; `120` renames `agent_messages` to `messages` (adding `reply_to`
//!   and `channel_refs`), moves the GUI `chat_history` bubbles into it and drops `chat_history`,
//!   and renames the old `cli` channel to `agents_api`; `122` adds the structured failure details
//!   (`failure_class`, `failure_attempts`, `failure_error`) to `messages`; `123` adds
//!   `media_objects`, the head's id-addressed media registry; `124` rewrites a legacy bare account
//!   script grant as `custom:<script>`; `125` adds `messages.resumed`, marking a row returned to
//!   `queued` after its work had already started; `126` adds the peer layer's tables
//!   (`peer_storage`, `peers`, `peer_outgoing`, `peer_outcomes`, `peer_attempts`); `127` adds
//!   `peer_outgoing.attachments`, the JSON of a queued message's durable attachment paths and kinds;
//!   `128` defuses markers in peer messages stored before ingress defusing; `129` indexes the
//!   account/workspace lookups of a guest's own tasks on `conversations` and `messages`; `130` adds
//!   `peer_outgoing.peer`, the peer each queued outbound message belongs to; `131` adds
//!   `peer_forget_cleanup`, the forget cleanup each peer still owes across restarts. Next id: `132`.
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
use std::collections::{HashMap, HashSet};
use std::path::Path;

use crate::db::{Connection, TxGuard, Value, params};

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

/// The single `launches` table + index DDL — the single home of every launch fact — shared by the
/// core baseline and entry `106`.
macro_rules! launches_table_sql {
    () => {
        "\
CREATE TABLE IF NOT EXISTS launches (
    id             TEXT PRIMARY KEY,
    role           TEXT NOT NULL,
    name           TEXT NOT NULL DEFAULT '',
    identifier     TEXT,
    prompt         TEXT NOT NULL DEFAULT '',
    tools          TEXT NOT NULL DEFAULT '[]',
    agent_id       TEXT NOT NULL,
    asker          TEXT,
    asker_agent_id TEXT,
    asker_launch_id TEXT,
    workspace_name TEXT NOT NULL DEFAULT '',
    user_name      TEXT NOT NULL DEFAULT '',
    channel        TEXT NOT NULL DEFAULT '',
    extract        TEXT,
    chain          TEXT,
    chain_id       TEXT,
    suppressed     INTEGER NOT NULL DEFAULT 0,
    created_at     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_launches_agent ON launches(agent_id);
CREATE INDEX IF NOT EXISTS idx_launches_asker ON launches(asker_agent_id);
CREATE INDEX IF NOT EXISTS idx_launches_asker_launch ON launches(asker_launch_id);
CREATE INDEX IF NOT EXISTS idx_launches_role_name ON launches(role, name);
CREATE INDEX IF NOT EXISTS idx_launches_chain ON launches(chain_id);"
    };
}

/// The one `launches` DDL definition: shared by the baseline schema and entry `106`.
const LAUNCHES_TABLE_SQL: &str = launches_table_sql!();

/// The indexes the launch-reference probes read: one shared macro definition for the baseline
/// schema, entry `106`'s upgrade path and the kept-index audit.
macro_rules! launch_reference_indexes_sql {
    () => {
        "\
CREATE INDEX IF NOT EXISTS idx_pending_jobs_launch ON pending_jobs(launch_id);
CREATE INDEX IF NOT EXISTS idx_pending_jobs_pinned_launch ON pending_jobs(pinned_launch_id);
CREATE INDEX IF NOT EXISTS idx_jobs_launch ON jobs(launch_id);
CREATE INDEX IF NOT EXISTS idx_session_metadata_launch ON session_metadata(launch_id);
CREATE INDEX IF NOT EXISTS idx_sessions_pending_job_id ON sessions(pending_job_id);"
    };
}

const LAUNCH_REFERENCE_INDEXES_SQL: &str = launch_reference_indexes_sql!();

/// Entry `24`: the full current-shape core schema — every domain table in its final shape and every
/// core index a product query's plan reaches. Every statement is `IF NOT EXISTS`, so on an existing
/// store the batch is a no-op.
///
/// `jobs` is created WITH `caller_agent_id`, `exec_dir` and `launch_id` declared, and
/// `session_metadata` WITH `provider`/`provider_model`, so `idx_jobs_phase_ticket` (which references
/// `jobs.ticket_id`) is safe to create in the same batch. The `launches` table and its five lookup
/// indexes are concatenated from [`launches_table_sql!`], and the launch-reference probe indexes
/// from [`LAUNCH_REFERENCE_INDEXES_SQL`] — the one definitions entry `106` also executes on
/// upgrades.
///
/// # The kept-index audit
///
/// Every production statement was planned through the debug surface's `EXPLAIN QUERY PLAN`, and the
/// declared indexes are the ones a predicate or an ordering was planned onto; the remaining core
/// tables carry no product index beyond their primary key's. The five launch-reference indexes
/// (`pending_jobs.launch_id`, `pending_jobs.pinned_launch_id`, `jobs.launch_id`,
/// `session_metadata.launch_id`, `sessions.pending_job_id`) serve the per-launch reference probes
/// run after every launch turn.
/// Four indexes are deliberately not declared, because no statement reaches them:
/// `idx_jobs_caller_agent` (the planner does not derive the partial index's predicate),
/// `idx_jobs_updated_at` (`updated_at` is only a SET target), `idx_chat_history_user` (a prefix of
/// the composite) and `idx_chat_history_workspace`. An index that enforces a guarantee is kept
/// whatever the plans say: `idx_jobs_phase_ticket` and `idx_ticket_chronicle_dedup`. The engine's
/// own indexes are not the product's to drop.
///
/// The ticket-title FTS index is declared in the engine's current on-disk layout: no supported
/// store carries the older segment layout, which Turso 0.8.0's FTS rewrite broke without bumping
/// the storage format number. The personal-workspace change baseline has a table of its own
/// (`session_personal_changes`), since the engine rewrites a row whole on any update.
const BASELINE_CORE_SCHEMA: &str = concat!(
    "\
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
    launch_stopped TEXT,
    launch_id      TEXT,
    context_block_len INTEGER,
    user_activity  TEXT,
    provider       TEXT,
    provider_model TEXT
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
    launch_id      TEXT,
    round_profile  TEXT,
    reason         TEXT,
    chain_steps    INTEGER,
    target_agent_id TEXT,
    conversation_agent_id TEXT,
    answer         TEXT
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
    launch_id       TEXT,
    pinned_launch_id TEXT,
    envelope        TEXT NOT NULL,
    created_at      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS research_jobs (
    id    TEXT PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
    state TEXT NOT NULL
);
-- ── Workspaces ─────────────────────────────────────────────────────────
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
    context_collected_at TEXT,
    context_collected_commit TEXT,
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
-- ── Users / channels ───────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS users (
    name                TEXT PRIMARY KEY,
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
    daily_time          TEXT,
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
CREATE UNIQUE INDEX IF NOT EXISTS idx_pause_notices_job ON pause_notices(job_id);
",
    launches_table_sql!(),
    launch_reference_indexes_sql!()
);

/// Entry `26`: the full current-shape logs schema — `logs`, `tool_calls`, `llm_requests`,
/// `llm_failures`, `usage_daily` and `grep_telemetry` with only the indexes a product query's plan
/// reaches. Every statement is `IF NOT EXISTS`, so on an existing logs store the batch is a no-op.
///
/// `llm_failures` and `usage_daily` only APPEAR write-only: both are read through the product's
/// read-only debug access (`mahbot debug` SQL). `llm_failures` explains retry storms, repeated
/// 429s, transport flaps and parse-failure loops; `usage_daily` is the permanent per-day usage
/// ledger (LLM tokens and paid media output), never pruned by log retention.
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
/// - `usage_daily` — its composite primary key `(day, model, role, user_name)` is the only index;
///   read through the read-only debug access.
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
);
-- ── Daily usage aggregates ─────────────────────────────────────────────
-- APPEARS write-only, but is read through the product's read-only debug
-- access (`mahbot debug` SQL). Kept forever: never pruned by log retention.
-- Keyed by host-local day, model, role and user account (user only for the
-- Assistant role; custom roles by their own name; `cli` for command-line calls).
CREATE TABLE IF NOT EXISTS usage_daily (
    day                  TEXT NOT NULL,
    model                TEXT NOT NULL,
    role                 TEXT NOT NULL,
    user_name            TEXT NOT NULL DEFAULT '',
    input_tokens         INTEGER NOT NULL DEFAULT 0,
    output_tokens        INTEGER NOT NULL DEFAULT 0,
    cached_input_tokens  INTEGER NOT NULL DEFAULT 0,
    image_count          INTEGER NOT NULL DEFAULT 0,
    video_seconds        REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (day, model, role, user_name)
);";

/// Entry `81`: drop the stored provider priority list of `deepseek/deepseek-v4.1-flash-1017`, which
/// now has a built-in one — the owner's earlier value is discarded by design. Matched on the exact
/// model id.
const DROP_DEEPSEEK_V41_FLASH_1017_ROUTING: &str =
    "DELETE FROM config_model_routing WHERE model = 'deepseek/deepseek-v4.1-flash-1017';";

/// Entry `107`: delete the session-pin rows from the `agents` roster (every `job_id IS NULL` row;
/// entry `104` already removed the synthetic turn rows) and drop the pin-only partial index.
/// Idempotent: a re-run matches no rows and `DROP INDEX IF EXISTS` is a no-op.
const DROP_SESSION_PIN_ROWS: &str = "\
DELETE FROM agents WHERE job_id IS NULL;
DROP INDEX IF EXISTS idx_agents_anchor;";

/// Entry `79` (existing installs): the `guest_reports` table — the one-day ledger behind the
/// retired `report_gap` tool's daily cap and duplicate check. Nothing writes it now; it stays in
/// the append-only migration history. It holds no report text, only the account, the local day
/// and a digest of what was filed, pruned as it writes.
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

/// Entry `123`: the head's media objects — an id addressing a head file, with its kind, display
/// name, mime and size. A client uploads and fetches bytes by the id and never sees the path.
const MEDIA_OBJECTS_TABLE: &str = "CREATE TABLE IF NOT EXISTS media_objects (
    id         TEXT PRIMARY KEY,
    path       TEXT NOT NULL,
    kind       TEXT NOT NULL,
    name       TEXT NOT NULL,
    mime       TEXT,
    size       INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_media_objects_path ON media_objects(path);";

/// Entry `126`: the peer-to-peer layer's records. `peer_storage` holds the library's own records
/// (encrypted at rest by the product); `peers` the product-side contact data (local name,
/// description, mirror of the messaging right); `peer_outgoing` the text of queued outbound
/// messages by the reference the library carries; `peer_outcomes` the terminal delivery outcomes
/// still owing the owner a notice; `peer_attempts` the last peer a pairing attempt touched, so an
/// owner can clear a failure lock after a restart.
const PEER_TABLES: &str = "CREATE TABLE IF NOT EXISTS peer_storage (
    key   TEXT PRIMARY KEY NOT NULL,
    value BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS peers (
    fingerprint TEXT PRIMARY KEY NOT NULL,
    name        TEXT UNIQUE,
    description TEXT NOT NULL DEFAULT '',
    messaging   INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS peer_outgoing (
    id          TEXT PRIMARY KEY NOT NULL,
    text        TEXT NOT NULL,
    envelope_id TEXT,
    state       TEXT NOT NULL DEFAULT 'queued',
    created_at  TEXT NOT NULL,
    settled_at  TEXT
);
CREATE TABLE IF NOT EXISTS peer_outcomes (
    peer       TEXT NOT NULL,
    wire_id    TEXT NOT NULL,
    reference  TEXT NOT NULL,
    reason     TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (peer, wire_id)
);
CREATE TABLE IF NOT EXISTS peer_attempts (
    peer    TEXT PRIMARY KEY NOT NULL,
    last_at TEXT NOT NULL
);";

/// Entry `131`: the product-side cleanup a forgotten peer still owes, kept durably so a failed
/// stale-pair erase or interrupted product cleanup is retried after a restart and the forgotten
/// peer is never reconciled back into existence.
const PEER_FORGET_CLEANUP_TABLE: &str = "CREATE TABLE IF NOT EXISTS peer_forget_cleanup (
    fingerprint TEXT PRIMARY KEY NOT NULL,
    cleanup     TEXT NOT NULL
);";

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

/// Entry `111` (existing installs): the durable acceptance record for a channel with no intake
/// ledger — the message payload is written before the channel hands it on and removed only once
/// the pipeline has durably accepted it, so a stop between the two replays it at boot.
const INBOUND_MESSAGES_TABLE: &str = "CREATE TABLE IF NOT EXISTS inbound_messages (
    id         TEXT PRIMARY KEY,
    channel    TEXT NOT NULL,
    payload    TEXT NOT NULL,
    created_at TEXT NOT NULL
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

/// Entry `114` (existing installs): the permanent daily usage aggregates table, guarded by
/// `IF NOT EXISTS` so an existing table and its rows are untouched. Read only through `mahbot
/// debug --db logs` SQL; never pruned by log retention.
const USAGE_DAILY_TABLE: &str = "\
-- ── Daily usage aggregates ─────────────────────────────────────────────
-- APPEARS write-only, but is read through the product's read-only debug
-- access (`mahbot debug` SQL). Kept forever: never pruned by log retention.
-- Keyed by host-local day, model, role and user account (user only for the
-- Assistant role; custom roles by their own name; `cli` for command-line calls).
CREATE TABLE IF NOT EXISTS usage_daily (
    day                  TEXT NOT NULL,
    model                TEXT NOT NULL,
    role                 TEXT NOT NULL,
    user_name            TEXT NOT NULL DEFAULT '',
    input_tokens         INTEGER NOT NULL DEFAULT 0,
    output_tokens        INTEGER NOT NULL DEFAULT 0,
    cached_input_tokens  INTEGER NOT NULL DEFAULT 0,
    image_count          INTEGER NOT NULL DEFAULT 0,
    video_seconds        REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (day, model, role, user_name)
);";

/// The complete, strictly-linear catalog. **Order is application order.**
///
/// The fresh-install half is `24` and `26`; the upgrade half is `79`–`83`, `85` and
/// `87`–`100`, `102`–`124`, the entries that can still be pending on a store that has run a 0.10.x
/// build. `69`, `84`, `86` and `101` are retired and never reused; `112` and `113` were cut before
/// shipping and never recorded by a shipped build. Each entry's own doc says what it does.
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
/// - `106` adds the durable launch record (`launches`) and its reference-probe indexes, backfills
///   branch launches from pending envelopes, job snapshots and session metadata (internal rounds
///   get no record), points carriers at it and drops the duplicated columns.
/// - `107` deletes the session-pin rows (`agents` rows without a job) and drops their partial index.
/// - `108` drops the retired image/video model lists and per-user model columns, and seeds the two
///   global media model settings with their defaults when absent.
/// - `109` adds the manager-side and worker-side provider priority columns to
///   `config_model_routing`; existing rows keep the shared fallback.
/// - `110` moves each active account's legacy `.compaction/` dumps into its personal workspace's
///   `compactions/` folder, leaving existing destination files untouched.
/// - `111` creates `inbound_messages`, the durable acceptance record for channels without an
///   intake ledger.
/// - `114` creates the permanent daily usage aggregates table (`usage_daily`) in logs.
/// - `115` adds `automations.daily_time` and seeds the admin's three default daily reminders.
/// - `116` retires the shared chat provider priority list, moving a chat row's `provider_order`
///   into its empty slot columns and leaving media rows untouched.
/// - `117` adds `session_metadata.context_version`, the version of the cached Manager context block.
/// - `118` drops the retired editor-tab persistence (`editor_tabs`) and the active-workspace
///   picker's per-user selection (`users.selected_workspace`).
/// - `119` replaces the legacy agent/session/job model with `conversations` and `agent_messages`:
///   it migrates surviving conversations, sessions, metadata, pending work and pause notices,
///   rewrites custom-role grants and references, and drops the retired job/launch tables.
/// - `120` renames `agent_messages` to `messages` (adding `reply_to` and `channel_refs`), moves
///   the GUI `chat_history` bubbles into it and drops `chat_history`, and renames the old `cli`
///   channel to `agents_api`.
/// - `122` adds the structured failure details a failed message row carries (`failure_class`,
///   `failure_attempts`, `failure_error`).
/// - `123` adds `media_objects`, the head's id-addressed media registry.
/// - `124` rewrites a legacy bare account script grant as `custom:<script>`.
/// - `125` adds `messages.resumed`, marking a row returned to `queued` after its work had already
///   started.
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
    Migration {
        id: "106",
        target: TargetDb::Core,
        body: MigrationBody::Rust(add_launch_records),
    },
    Migration {
        id: "107",
        target: TargetDb::Core,
        body: MigrationBody::Sql(DROP_SESSION_PIN_ROWS),
    },
    Migration {
        id: "108",
        target: TargetDb::Core,
        body: MigrationBody::Rust(single_media_models),
    },
    Migration {
        id: "109",
        target: TargetDb::Core,
        body: MigrationBody::Rust(add_slot_provider_orders),
    },
    Migration {
        id: "110",
        target: TargetDb::Core,
        body: MigrationBody::Rust(migrate_compaction_dumps),
    },
    Migration {
        id: "111",
        target: TargetDb::Core,
        body: MigrationBody::Sql(INBOUND_MESSAGES_TABLE),
    },
    Migration {
        id: "114",
        target: TargetDb::Logs,
        body: MigrationBody::Sql(USAGE_DAILY_TABLE),
    },
    Migration {
        id: "115",
        target: TargetDb::Core,
        body: MigrationBody::Rust(add_daily_automation_schedule),
    },
    Migration {
        id: "116",
        target: TargetDb::Core,
        body: MigrationBody::Rust(retire_shared_chat_provider_order),
    },
    Migration {
        id: "117",
        target: TargetDb::Core,
        body: MigrationBody::Rust(add_session_context_version),
    },
    Migration {
        id: "118",
        target: TargetDb::Core,
        body: MigrationBody::Rust(drop_editor_tabs_and_workspace_selection),
    },
    Migration {
        id: "119",
        target: TargetDb::Core,
        body: MigrationBody::Rust(migrate_agent_messages),
    },
    Migration {
        id: "120",
        target: TargetDb::Core,
        body: MigrationBody::Rust(migrate_chat_messages),
    },
    Migration {
        id: "121",
        target: TargetDb::Core,
        body: MigrationBody::Rust(add_context_provenance),
    },
    Migration {
        id: "122",
        target: TargetDb::Core,
        body: MigrationBody::Rust(add_message_failure_details),
    },
    Migration {
        id: "123",
        target: TargetDb::Core,
        body: MigrationBody::Sql(MEDIA_OBJECTS_TABLE),
    },
    Migration {
        id: "124",
        target: TargetDb::Core,
        body: MigrationBody::Rust(unify_account_grants),
    },
    Migration {
        id: "125",
        target: TargetDb::Core,
        body: MigrationBody::Rust(add_message_resumed),
    },
    Migration {
        id: "126",
        target: TargetDb::Core,
        body: MigrationBody::Sql(PEER_TABLES),
    },
    Migration {
        id: "127",
        target: TargetDb::Core,
        body: MigrationBody::Rust(add_peer_outgoing_attachments),
    },
    Migration {
        id: "128",
        target: TargetDb::Core,
        body: MigrationBody::Rust(defuse_legacy_peer_messages),
    },
    Migration {
        id: "129",
        target: TargetDb::Core,
        body: MigrationBody::Sql(ACCOUNT_WORKSPACE_INDEXES),
    },
    Migration {
        id: "130",
        target: TargetDb::Core,
        body: MigrationBody::Rust(add_peer_outgoing_peer),
    },
    Migration {
        id: "131",
        target: TargetDb::Core,
        body: MigrationBody::Sql(PEER_FORGET_CLEANUP_TABLE),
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
/// of keeping answers out of the record (the removed `settle_where` helper). `suppressed` records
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

fn add_context_provenance(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(run_add_context_provenance(conn))
}
/// Entry `122`: the structured failure details a failed message row carries, when known.
fn add_message_failure_details(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(async move {
        add_column_if_missing(conn, "messages", "failure_class", "TEXT").await?;
        add_column_if_missing(conn, "messages", "failure_attempts", "INTEGER").await?;
        add_column_if_missing(conn, "messages", "failure_error", "TEXT").await
    })
}
/// Entry `125`: whether a message row was returned to `queued` after its work had already
/// started — an interrupted row resumed, not a genuinely new incoming message.
fn add_message_resumed(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(add_column_if_missing(
        conn,
        "messages",
        "resumed",
        "INTEGER NOT NULL DEFAULT 0",
    ))
}
/// Entry `127`: the durable attachment paths and kinds of a queued outgoing message, as one JSON
/// array; NULL on legacy text-only rows.
fn add_peer_outgoing_attachments(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(add_column_if_missing(
        conn,
        "peer_outgoing",
        "attachments",
        "TEXT",
    ))
}

/// Entry `129`: the account/workspace lookups a guest's own task roots read.
const ACCOUNT_WORKSPACE_INDEXES: &str =
    "CREATE INDEX IF NOT EXISTS idx_conversations_account_workspace \
ON conversations(account, workspace);
CREATE INDEX IF NOT EXISTS idx_messages_account_workspace ON messages(account, workspace);";

/// Entry `130`: the peer a queued outgoing message belongs to, so forgetting a peer drops its
/// queued rows; NULL on legacy rows.
fn add_peer_outgoing_peer(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(add_column_if_missing(conn, "peer_outgoing", "peer", "TEXT"))
}

/// Entry `128`: markers in peer messages stored before ingress defusing are broken in place in
/// `messages.text` and the untrusted parts of `messages.work`, so no surface reads them as
/// attachments or file reveals while the display still shows the peer's text as written.
fn defuse_legacy_peer_messages(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(run_defuse_legacy_peer_messages(conn))
}

async fn run_defuse_legacy_peer_messages(conn: &Connection) -> anyhow::Result<()> {
    let tx = conn
        .begin_tx()
        .await
        .context("Migration 128: failed to begin transaction")?;
    let rows = tx
        .query(
            "SELECT id, text, work FROM messages WHERE sender LIKE 'peer:%'",
            (),
        )
        .await
        .context("Migration 128: read legacy peer messages")?;
    let mut updates = Vec::new();
    for row in rows {
        let id = row.get::<i64>(0)?;
        let text = row
            .get::<Option<String>>(1)
            .ok()
            .flatten()
            .unwrap_or_default();
        let work = row.get::<Option<String>>(2).ok().flatten();
        if let Some((text, work)) = defuse_peer_record(&text, work.as_deref()) {
            updates.push((id, text, work));
        }
    }
    for (id, text, work) in updates {
        tx.execute(
            "UPDATE messages SET text = ?1, work = ?2 WHERE id = ?3",
            params![text, work, id],
        )
        .await
        .with_context(|| format!("Migration 128: defuse legacy peer message {id}"))?;
    }
    tx.commit()
        .await
        .context("Migration 128: failed to commit")?;
    Ok(())
}

/// The changed untrusted `(original, defused)` fragments, the trusted segments, and whether the
/// model carried any untrusted segment, of one work part.
struct PartDefuse {
    fragments: Vec<(String, String)>,
    trusted: Vec<String>,
    has_untrusted: bool,
}

/// The defused `(text, work)` of one legacy peer row, or `None` when nothing changes. Every
/// untrusted model segment is defused, and each changed segment is replaced where it appears in
/// its part display and the row text, so trusted product markers and annotations stay live.
fn defuse_peer_record(text: &str, work: Option<&str>) -> Option<(String, Option<String>)> {
    use crate::channels::marker_rule::defuse_markers as defuse;
    let Some(work_raw) = work else {
        let defused = defuse(text);
        return (defused != text).then_some((defused, None));
    };
    let Ok(mut work_value) = serde_json::from_str::<serde_json::Value>(work_raw) else {
        let defused = defuse(text);
        return (defused != text).then_some((defused, Some(work_raw.to_string())));
    };
    let Some(parts) = work_value
        .get_mut("parts")
        .and_then(serde_json::Value::as_array_mut)
    else {
        let defused = defuse(text);
        return (defused != text).then_some((defused, Some(work_raw.to_string())));
    };
    let (part_defuses, work_changed) = defuse_work_parts(parts);
    let fragments: Vec<(String, String)> = part_defuses
        .iter()
        .flat_map(|part| part.fragments.iter().cloned())
        .collect();
    let trusted: Vec<String> = part_defuses
        .iter()
        .flat_map(|part| part.trusted.iter().cloned())
        .collect();
    let any_untrusted = part_defuses.iter().any(|part| part.has_untrusted);
    let defused_text = defuse_fragments(text, &fragments, &trusted, !any_untrusted);
    if defused_text == text && !work_changed {
        return None;
    }
    let work_json = if work_changed {
        Some(serde_json::to_string(&work_value).expect("a parsed work document serializes"))
    } else {
        Some(work_raw.to_string())
    };
    Some((defused_text, work_json))
}

/// Defuse every untrusted segment of every work part's model and display. Returns each part's
/// defusing record, in part order, and whether the work document changed. A part that carries no
/// untrusted model segment still has its display defused around the trusted spans, so a legacy
/// shape with no untrusted fragment cannot keep a live marker; a part with an untrusted segment is
/// rewritten through its fragments, falling back to breaking what remains when a fragment is
/// missing.
fn defuse_work_parts(parts: &mut [serde_json::Value]) -> (Vec<PartDefuse>, bool) {
    let mut outcomes = Vec::with_capacity(parts.len());
    let mut work_changed = false;
    for part in parts.iter_mut() {
        let mut fragments = Vec::new();
        let mut trusted = Vec::new();
        let Some(object) = part.as_object_mut() else {
            outcomes.push(PartDefuse {
                fragments,
                trusted,
                has_untrusted: false,
            });
            continue;
        };
        let (model_changed, has_untrusted) =
            object.get_mut("model").map_or((false, false), |model| {
                defuse_model_untrusted(model, &mut fragments, &mut trusted)
            });
        if model_changed {
            work_changed = true;
        }
        if let Some(display) = object
            .get("display")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string)
        {
            let defused_display = defuse_fragments(&display, &fragments, &trusted, !has_untrusted);
            if defused_display != display {
                object.insert(
                    "display".to_string(),
                    serde_json::Value::String(defused_display),
                );
                work_changed = true;
            }
        }
        outcomes.push(PartDefuse {
            fragments,
            trusted,
            has_untrusted,
        });
    }
    (outcomes, work_changed)
}

/// Replace each changed untrusted fragment in `text`: a suffix match first (the peer text appended
/// last), else its last occurrence, leaving any trusted text around it untouched. When a fragment
/// is missing, or `defuse_rest` says the text has no untrusted source segment, break every live
/// construct left around the trusted spans and already-defused regions.
fn defuse_fragments(
    text: &str,
    fragments: &[(String, String)],
    trusted: &[String],
    defuse_rest: bool,
) -> String {
    let mut out = text.to_string();
    let mut missing = false;
    for (original, defused) in fragments.iter().rev() {
        if original.is_empty() {
            continue;
        }
        if let Some(prefix) = out.strip_suffix(original.as_str()) {
            out = format!("{prefix}{defused}");
        } else if let Some(at) = out.rfind(original.as_str()) {
            out.replace_range(at..at + original.len(), defused);
        } else {
            missing = true;
            break;
        }
    }
    if missing || defuse_rest {
        defuse_markers_around(&out, trusted)
    } else {
        out
    }
}

/// Break every live marker, picture and annotation in `text` while leaving the `trusted` spans and
/// already-defused regions as written, for a stored shape that cannot be split into its segments.
/// A span that would split a live construct is not protected, so no live marker survives around a
/// short trusted fragment.
fn defuse_markers_around(text: &str, trusted: &[String]) -> String {
    use crate::channels::marker_rule::{self, LiveConstruct};
    let live = marker_rule::live_constructs(text);
    let splits = |range: &std::ops::Range<usize>| {
        live.iter().any(|construct: &LiveConstruct| {
            construct.range.start < range.end
                && range.start < construct.range.end
                && !(range.start <= construct.range.start && construct.range.end <= range.end)
        })
    };
    let mut protected: Vec<std::ops::Range<usize>> = marker_rule::defused_regions(text)
        .into_iter()
        .filter(|range| !splits(range))
        .collect();
    for trusted in trusted {
        if trusted.is_empty() {
            continue;
        }
        protected.extend(
            text.match_indices(trusted.as_str())
                .map(|(start, _)| start..start + trusted.len())
                .filter(|range| !splits(range)),
        );
    }
    protected.sort_by_key(|range| range.start);
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0;
    for range in protected {
        if range.start < cursor {
            continue;
        }
        out.push_str(&marker_rule::defuse_markers(&text[cursor..range.start]));
        out.push_str(&text[range.clone()]);
        cursor = range.end;
    }
    out.push_str(&marker_rule::defuse_markers(&text[cursor..]));
    out
}

/// Defuse every untrusted segment of one part's `model`, collecting the changed `(original,
/// defused)` fragments and the trusted segments the product wrote. Returns whether the model
/// changed and whether it carried any untrusted segment.
fn defuse_model_untrusted(
    model: &mut serde_json::Value,
    fragments: &mut Vec<(String, String)>,
    trusted: &mut Vec<String>,
) -> (bool, bool) {
    use crate::channels::marker_rule::defuse_markers as defuse;
    match model {
        serde_json::Value::String(text) => {
            let defused = defuse(text);
            let changed = defused != *text;
            if changed {
                fragments.push((text.clone(), defused.clone()));
                *text = defused;
            }
            (changed, true)
        }
        serde_json::Value::Array(items) => {
            let mut changed = false;
            let mut has_untrusted = false;
            for item in items {
                let Some(object) = item.as_object_mut() else {
                    continue;
                };
                let trust = object
                    .get("trust")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("untrusted");
                let Some(text) = object
                    .get("text")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_string)
                else {
                    continue;
                };
                if matches!(trust, "trusted" | "verbatim") {
                    trusted.push(text);
                    continue;
                }
                has_untrusted = true;
                let defused = defuse(&text);
                if defused != text {
                    fragments.push((text, defused.clone()));
                    object.insert("text".to_string(), serde_json::Value::String(defused));
                    changed = true;
                }
            }
            (changed, has_untrusted)
        }
        _ => (false, false),
    }
}

/// Entry `121`: when and on which commit the last successful discovery collected the workspace
/// context, rendered as the `<workspace-context>` tag's attributes. NULL on rows that predate the
/// columns until their next discovery pass.
async fn run_add_context_provenance(conn: &Connection) -> anyhow::Result<()> {
    add_column_if_missing(conn, "workspaces", "context_collected_at", "TEXT").await?;
    add_column_if_missing(conn, "workspaces", "context_collected_commit", "TEXT").await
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

fn add_slot_provider_orders(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(run_add_slot_provider_orders(conn))
}

fn add_daily_automation_schedule(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(run_add_daily_automation_schedule(conn))
}

/// Entry `115`: the `daily_time` column plus the admin's three default daily reminders, seeded
/// once and only for the admin (not guests). Idempotent by fixed id, so a re-run never resurrects
/// a removed default or duplicates one.
async fn run_add_daily_automation_schedule(conn: &Connection) -> anyhow::Result<()> {
    add_column_if_missing(conn, "automations", "daily_time", "TEXT").await?;
    let session_id = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
    let now = crate::db::now();
    for (id, time, period) in [
        ("default-daily-0900", "09:00", "morning"),
        ("default-daily-1300", "13:00", "afternoon"),
        ("default-daily-1800", "18:00", "evening"),
    ] {
        let existing = conn
            .query("SELECT 1 FROM automations WHERE id = ?1", params![id])
            .await
            .context("probe a default daily reminder")?;
        if !existing.is_empty() {
            continue;
        }
        let text = crate::prompt::substitute(
            &crate::prompt::load_prompt("automation_default_reminder.md"),
            &[("{{period}}", period)],
        );
        let next_fire_at = crate::automations::next_daily_fire(&now, time)?;
        conn.execute(
            "INSERT INTO automations \
             (id, session_id, user_name, kind, text, daily_time, next_fire_at, status, created_at) \
             VALUES (?1, ?2, ?3, 'daily', ?4, ?5, ?6, 'active', ?7)",
            params![
                id,
                session_id.as_str(),
                crate::users::ADMIN_USER_NAME,
                text,
                time,
                next_fire_at,
                now.as_str(),
            ],
        )
        .await
        .context("seed a default daily reminder")?;
    }
    Ok(())
}

fn retire_shared_chat_provider_order(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(run_retire_shared_chat_provider_order(conn))
}

/// Entry `116`: retire the shared chat provider priority list. A chat routing row's non-empty
/// `provider_order` is copied into each slot column that holds no list, then cleared; media rows
/// (the built-in media pins, the shipped media catalogue snapshot and the configured image/video
/// models) keep theirs untouched. A row left with no list is deleted. Idempotent.
async fn run_retire_shared_chat_provider_order(conn: &Connection) -> anyhow::Result<()> {
    let image_model = media_model_setting(
        conn,
        crate::config::CONFIG_KEY_IMAGE_GEN_MODEL,
        crate::config::DEFAULT_IMAGE_GEN_MODEL,
    )
    .await?;
    let video_model = media_model_setting(
        conn,
        crate::config::CONFIG_KEY_VIDEO_MODEL,
        crate::config::DEFAULT_VIDEO_MODEL,
    )
    .await?;

    let rows = conn
        .query(
            "SELECT model, provider_order, manager_provider_order, worker_provider_order \
             FROM config_model_routing",
            (),
        )
        .await
        .context("Failed to read config_model_routing for the shared chat order migration")?;
    for row in rows {
        let model: String = row.get(0)?;
        if crate::config::is_media_model(&model, &image_model, &video_model) {
            continue;
        }
        let shared: Option<String> = row.get(1)?;
        let manager: Option<String> = row.get(2)?;
        let worker: Option<String> = row.get(3)?;
        let shared = shared.filter(|order| !crate::config::parse_provider_order(order).is_empty());
        let manager =
            manager.filter(|order| !crate::config::parse_provider_order(order).is_empty());
        let worker = worker.filter(|order| !crate::config::parse_provider_order(order).is_empty());
        let manager = manager.or_else(|| shared.clone());
        let worker = worker.or_else(|| shared.clone());
        if manager.is_none() && worker.is_none() {
            conn.execute(
                "DELETE FROM config_model_routing WHERE model = ?1",
                params![model],
            )
            .await
            .context("Failed to delete an emptied chat routing row")?;
        } else {
            conn.execute(
                "UPDATE config_model_routing SET provider_order = NULL, \
                 manager_provider_order = ?1, worker_provider_order = ?2 WHERE model = ?3",
                params![manager.as_deref(), worker.as_deref(), model],
            )
            .await
            .context("Failed to clear a chat routing row's shared order")?;
        }
    }
    Ok(())
}

/// A configured media model setting, or its compiled default when absent or blank.
async fn media_model_setting(
    conn: &Connection,
    key: &str,
    default: &str,
) -> anyhow::Result<String> {
    let stored = conn
        .query_optional(
            "SELECT value FROM config_kv WHERE key = ?1",
            params![key],
            |row| row.get::<String>(0),
        )
        .await
        .with_context(|| format!("Failed to read the media model setting {key}"))?;
    Ok(stored
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or(default)
        .to_string())
}

/// Entry `117`: the cached Manager context block's version, so an existing session whose block
/// predates a Manager context change rebuilds its leading system block on the next turn.
fn add_session_context_version(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(async move {
        add_column_if_missing(conn, "session_metadata", "context_version", "INTEGER").await
    })
}

/// Entry `118`: drop the retired editor-tab persistence (`editor_tabs`) and the active-workspace
/// picker's per-user selection (`users.selected_workspace`). Both are probed first, so a fresh
/// store whose baseline no longer declares them is a no-op.
fn drop_editor_tabs_and_workspace_selection(
    conn: &Connection,
) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(async move {
        if table_exists(conn, "editor_tabs").await? {
            conn.execute("DROP TABLE editor_tabs", ())
                .await
                .context("Failed to drop editor_tabs")?;
        }
        drop_column_if_exists(conn, "users", "selected_workspace").await
    })
}

/// The new conversation/message schema entry `119` installs. The baseline is not rewritten, so a
/// fresh install gets it from this entry after `24` and the entries that shape the legacy tables
/// it migrates.
const CONVERSATIONS_AND_MESSAGES_SCHEMA: &str = "\
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT '',
    name TEXT NOT NULL DEFAULT '',
    workspace TEXT NOT NULL DEFAULT '',
    scope TEXT NOT NULL DEFAULT '',
    account TEXT NOT NULL,
    ticket TEXT NOT NULL DEFAULT '',
    activity_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS conversations_named ON conversations(kind, account, scope, name, role, ticket)
  WHERE kind IN ('assistant','manager','branch','role','role-branch','stage','maintainer','discovery');
CREATE UNIQUE INDEX IF NOT EXISTS conversations_branch_names ON conversations(name)
  WHERE kind IN ('branch','role-branch');
CREATE INDEX IF NOT EXISTS idx_conversations_kind ON conversations(kind);

CREATE TABLE IF NOT EXISTS agent_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    parent INTEGER,
    step INTEGER,
    addressee TEXT NOT NULL,
    sender TEXT NOT NULL,
    text TEXT NOT NULL,
    workspace TEXT NOT NULL DEFAULT '',
    account TEXT NOT NULL DEFAULT '',
    channel TEXT NOT NULL DEFAULT '',
    is_request INTEGER NOT NULL DEFAULT 1,
    work TEXT,
    inbound_id TEXT,
    status TEXT NOT NULL DEFAULT 'queued',
    answer TEXT,
    reason TEXT,
    retry_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_agent_messages_addressee_status_id ON agent_messages(addressee, status, id);
CREATE INDEX IF NOT EXISTS idx_agent_messages_parent ON agent_messages(parent);
CREATE UNIQUE INDEX IF NOT EXISTS idx_agent_messages_inbound ON agent_messages(inbound_id);
CREATE INDEX IF NOT EXISTS idx_agent_messages_status_finished ON agent_messages(status, finished_at);";

/// The old indexes entry `119` drops before the columns and tables they cover disappear.
const LEGACY_INDEXES_TO_DROP: &[&str] = &[
    "idx_sessions_pending_job",
    "idx_sessions_turn",
    "idx_sessions_round_job",
    "idx_session_metadata_launch",
    "idx_pending_jobs_launch",
    "idx_pending_jobs_pinned_launch",
    "idx_jobs_launch",
    "idx_sessions_pending_job_id",
];

/// The built-in role names a custom role may not shadow after entry `119` (the conversation kinds
/// and the role grammar name them).
const BUILTIN_ROLE_NAMES: &[&str] = &[
    "qa",
    "engineer",
    "analyst",
    "worker",
    "reviewer",
    "sanitation",
    "assistant",
    "manager",
    "discovery",
    "maintainer",
    "custom",
];

/// One old `session_metadata` row's transcript columns and conversation identity hints, read before
/// entry `119` drops the columns that carried them.
struct OldSessionMetadata {
    last_activity: String,
    active_models: Option<String>,
    token_length: Option<i64>,
    message_count: i64,
    context_block_len: Option<i64>,
    user_activity: Option<String>,
    provider: Option<String>,
    provider_model: Option<String>,
    context_version: Option<i64>,
    user_name: Option<String>,
    workspace_name: Option<String>,
}

/// One old `launches` row, reduced to what a migrated pending job needs.
struct PendingLaunch {
    agent_id: String,
    asker_agent_id: Option<String>,
    extract: Option<String>,
}

/// One old `pending_jobs` row.
struct PendingJobRow {
    id: String,
    target_agent_id: String,
    envelope: String,
    created_at: String,
}

/// The legacy `AgentJob` envelope, decoded defensively: every field defaults, so an older or newer
/// envelope's missing or extra fields never fail the migration.
#[derive(Default, serde::Deserialize)]
#[expect(
    dead_code,
    reason = "the envelope's remaining fields are accepted for decoding, not read"
)]
struct PendingEnvelope {
    #[serde(default)]
    content: String,
    #[serde(default)]
    workspace_name: String,
    #[serde(default)]
    user_name: String,
    #[serde(default)]
    channel: String,
    #[serde(default)]
    kind: String,
    #[serde(default)]
    role: String,
    #[serde(default)]
    reply_target: Option<String>,
    #[serde(default)]
    pending_job_id: Option<String>,
    #[serde(default)]
    pause_notice_id: Option<String>,
    #[serde(default)]
    originating_workspace: Option<String>,
    #[serde(default)]
    launch_id: Option<String>,
    #[serde(default)]
    launch_own: bool,
    #[serde(default)]
    delivered_bindings: Vec<String>,
    #[serde(default, rename = "urgent")]
    legacy_urgent: bool,
}

/// The old agent id's conversation kind and key parts, before its conversation row is created.
enum OldAgentKind {
    Assistant { account: String },
    Manager { workspace: String },
    Branch { name: String },
    Role { role: String },
    RoleBranch { role: String, name: String },
}

/// One old agent id mapped to the conversation row it becomes.
struct OldAgentMapping {
    kind: &'static str,
    role: String,
    name: String,
    workspace: String,
    scope: String,
    account: String,
    activity_at: String,
}

/// Entry `119`: replace the legacy agent/session/job model with durable `conversations` and
/// `agent_messages`. The body owns its transaction and is idempotent: once `agent_messages` exists
/// and `pending_jobs` is gone the migration already committed.
fn migrate_agent_messages(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(run_migrate_agent_messages(conn))
}

async fn run_migrate_agent_messages(conn: &Connection) -> anyhow::Result<()> {
    if (table_exists(conn, "agent_messages").await? || table_exists(conn, "messages").await?)
        && !table_exists(conn, "pending_jobs").await?
    {
        return Ok(());
    }
    let tx = conn
        .begin_tx()
        .await
        .context("Migration 119: failed to begin transaction")?;
    migrate_agent_messages_tx(&tx).await?;
    tx.commit()
        .await
        .context("Migration 119: failed to commit")?;
    Ok(())
}

async fn migrate_agent_messages_tx(tx: &TxGuard<'_>) -> anyhow::Result<()> {
    tx.execute_batch(CONVERSATIONS_AND_MESSAGES_SCHEMA)
        .await
        .context("create conversations and messages")?;
    tx_add_column_if_missing(tx, "ticket_comments", "delivered_at", "TEXT").await?;
    tx.execute(
        "UPDATE ticket_comments SET delivered_at = created_at WHERE delivered_at IS NULL",
        (),
    )
    .await
    .context("backfill ticket_comments.delivered_at")?;
    tx_add_column_if_missing(tx, "sessions", "message_id", "INTEGER").await?;

    let old_ids = load_old_agent_ids(tx).await?;
    let metadata = load_old_session_metadata(tx).await?;
    let launches = load_old_launches(tx).await?;
    let (by_old_id, conversation_info, mut manager_conversations) =
        create_migrated_conversations(tx, &old_ids, &metadata).await?;
    delete_untracked_agent_rows(tx, &old_ids, &by_old_id).await?;
    move_surviving_session_metadata(tx, &by_old_id, &metadata).await?;

    let custom_roles = load_custom_roles(tx).await?;
    let renames = rewrite_custom_roles(tx, &custom_roles).await?;
    let automations = load_automations(tx).await?;
    let profiles = load_workspace_profiles(tx).await?;
    rewrite_role_references(tx, &renames, &automations, &profiles, &by_old_id).await?;

    let work_ids = migrate_pending_jobs(tx, &by_old_id, &conversation_info, &launches).await?;
    migrate_pause_notices(tx, &mut manager_conversations).await?;
    assign_session_message_ids(tx, &work_ids).await?;
    delete_empty_session_metadata(tx, &by_old_id, &metadata).await?;
    drop_legacy_schema(tx).await?;
    Ok(())
}

/// `PRAGMA table_info` inside the migration transaction.
async fn tx_column_exists(tx: &TxGuard<'_>, table: &str, column: &str) -> anyhow::Result<bool> {
    Ok(tx
        .query(&format!("PRAGMA table_info({table})"), ())
        .await
        .with_context(|| format!("probe {table}.{column}"))?
        .iter()
        .any(|row| row.get::<String>(1).ok().as_deref() == Some(column)))
}

async fn tx_add_column_if_missing(
    tx: &TxGuard<'_>,
    table: &str,
    column: &str,
    ty: &str,
) -> anyhow::Result<()> {
    if !tx_column_exists(tx, table, column).await? {
        tx.execute(&format!("ALTER TABLE {table} ADD COLUMN {column} {ty}"), ())
            .await
            .with_context(|| format!("add {table}.{column}"))?;
    }
    Ok(())
}

async fn tx_drop_column_if_exists(
    tx: &TxGuard<'_>,
    table: &str,
    column: &str,
) -> anyhow::Result<()> {
    if tx_column_exists(tx, table, column).await? {
        tx.execute(&format!("ALTER TABLE {table} DROP COLUMN {column}"), ())
            .await
            .with_context(|| format!("drop {table}.{column}"))?;
    }
    Ok(())
}

async fn tx_drop_index_if_exists(tx: &TxGuard<'_>, index: &str) -> anyhow::Result<()> {
    let exists = !tx
        .query(
            "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = ?1",
            params![index],
        )
        .await
        .with_context(|| format!("probe index {index}"))?
        .is_empty();
    if exists {
        tx.execute(&format!("DROP INDEX IF EXISTS {index}"), ())
            .await
            .with_context(|| format!("drop index {index}"))?;
    }
    Ok(())
}

/// Every old agent id named by any legacy carrier, sorted for deterministic conversation ids.
async fn load_old_agent_ids(tx: &TxGuard<'_>) -> anyhow::Result<Vec<String>> {
    let mut ids = HashSet::new();
    for sql in [
        "SELECT agent_id FROM sessions",
        "SELECT agent_id FROM session_metadata",
        "SELECT target_agent_id FROM pending_jobs",
        "SELECT target_agent_id FROM jobs",
        "SELECT conversation_agent_id FROM jobs",
        "SELECT agent_id FROM launches",
        "SELECT asker_agent_id FROM launches",
        "SELECT session_id FROM automations",
    ] {
        let rows = tx
            .query(sql, ())
            .await
            .with_context(|| format!("read old agent ids: {sql}"))?;
        for row in rows {
            let Some(id) = row.get::<Option<String>>(0).ok().flatten() else {
                continue;
            };
            if !id.is_empty() {
                ids.insert(id);
            }
        }
    }
    let mut ids: Vec<String> = ids.into_iter().collect();
    ids.sort();
    Ok(ids)
}

async fn load_old_session_metadata(
    tx: &TxGuard<'_>,
) -> anyhow::Result<HashMap<String, OldSessionMetadata>> {
    let rows = tx
        .query(
            "SELECT agent_id, last_activity, active_models, token_length, message_count, \
                    context_block_len, user_activity, provider, provider_model, context_version, \
                    user_name, workspace_name FROM session_metadata",
            (),
        )
        .await
        .context("read old session metadata")?;
    let mut metadata = HashMap::new();
    for row in rows {
        let agent_id: String = row.get(0)?;
        metadata.insert(
            agent_id,
            OldSessionMetadata {
                last_activity: row.get(1)?,
                active_models: row.get(2)?,
                token_length: row.get(3)?,
                message_count: row.get(4)?,
                context_block_len: row.get(5)?,
                user_activity: row.get(6)?,
                provider: row.get(7)?,
                provider_model: row.get(8)?,
                context_version: row.get(9)?,
                user_name: row.get(10)?,
                workspace_name: row.get(11)?,
            },
        );
    }
    Ok(metadata)
}

async fn load_old_launches(tx: &TxGuard<'_>) -> anyhow::Result<HashMap<String, PendingLaunch>> {
    let rows = tx
        .query(
            "SELECT id, agent_id, asker_agent_id, extract FROM launches",
            (),
        )
        .await
        .context("read old launches")?;
    let mut launches = HashMap::new();
    for row in rows {
        let id: String = row.get(0)?;
        launches.insert(
            id,
            PendingLaunch {
                agent_id: row.get(1)?,
                asker_agent_id: row.get(2)?,
                extract: row.get(3)?,
            },
        );
    }
    Ok(launches)
}

async fn load_old_pending_jobs(tx: &TxGuard<'_>) -> anyhow::Result<Vec<PendingJobRow>> {
    let rows = tx
        .query(
            "SELECT id, target_agent_id, envelope, created_at FROM pending_jobs \
             ORDER BY created_at, id",
            (),
        )
        .await
        .context("read old pending jobs")?;
    let mut pending = Vec::with_capacity(rows.len());
    for row in rows {
        pending.push(PendingJobRow {
            id: row.get(0)?,
            target_agent_id: row.get(1)?,
            envelope: row.get(2)?,
            created_at: row.get(3)?,
        });
    }
    Ok(pending)
}

async fn load_custom_roles(tx: &TxGuard<'_>) -> anyhow::Result<Vec<(String, String)>> {
    let rows = tx
        .query("SELECT name, tools FROM custom_roles", ())
        .await
        .context("read custom roles")?;
    let mut roles = Vec::with_capacity(rows.len());
    for row in rows {
        roles.push((row.get(0)?, row.get(1)?));
    }
    Ok(roles)
}

/// One automation row as entry `119` reads it.
struct OldAutomation {
    id: String,
    session_id: String,
    user_name: String,
    workspace: Option<String>,
    role: Option<String>,
    trigger: Option<String>,
}

async fn load_automations(tx: &TxGuard<'_>) -> anyhow::Result<Vec<OldAutomation>> {
    let rows = tx
        .query(
            "SELECT id, session_id, user_name, workspace, role, trigger FROM automations",
            (),
        )
        .await
        .context("read automations")?;
    let mut automations = Vec::with_capacity(rows.len());
    for row in rows {
        automations.push(OldAutomation {
            id: row.get(0)?,
            session_id: row.get(1)?,
            user_name: row.get(2)?,
            workspace: row.get(3)?,
            role: row.get(4)?,
            trigger: row.get(5)?,
        });
    }
    Ok(automations)
}

async fn load_workspace_profiles(tx: &TxGuard<'_>) -> anyhow::Result<Vec<(String, String)>> {
    let rows = tx
        .query(
            "SELECT name, profile FROM workspaces WHERE profile IS NOT NULL",
            (),
        )
        .await
        .context("read workspace profiles")?;
    let mut profiles = Vec::with_capacity(rows.len());
    for row in rows {
        profiles.push((row.get(0)?, row.get(1)?));
    }
    Ok(profiles)
}

/// Parse an old agent id into the conversation kind it survives as; `None` means a transient or
/// other direct id that is not transferred.
fn parse_old_agent_id(id: &str) -> Option<OldAgentKind> {
    if let Some(segment) = id.strip_suffix("_personal:assistant") {
        let account = segment.strip_prefix("user_").unwrap_or(segment);
        return Some(OldAgentKind::Assistant {
            account: account.to_string(),
        });
    }
    if let Some(workspace) = id.strip_prefix("manager_") {
        return Some(OldAgentKind::Manager {
            workspace: workspace.to_string(),
        });
    }
    if let Some(branch) = id.strip_prefix("worker_") {
        return Some(OldAgentKind::Branch {
            name: branch.to_string(),
        });
    }
    if let Some(rest) = id.strip_prefix("role_") {
        return match rest.split_once(':') {
            Some((role, identifier)) => Some(OldAgentKind::RoleBranch {
                role: role.to_string(),
                name: identifier.to_string(),
            }),
            None => Some(OldAgentKind::Role {
                role: rest.to_string(),
            }),
        };
    }
    None
}

fn branch_priority(kind: &OldAgentKind) -> u8 {
    match kind {
        OldAgentKind::Branch { .. } => 0,
        _ => 1,
    }
}

/// Give every branch and custom-role branch a globally unique name: a worker branch keeps the
/// name, a colliding role-branch takes the first free numeric suffix, and same-name role-branches
/// resolve in `session_metadata.agent_id` order.
fn assign_branch_names(mut parsed: Vec<(String, OldAgentKind)>) -> Vec<(String, OldAgentKind)> {
    let mut branch_indices: Vec<usize> = parsed
        .iter()
        .enumerate()
        .filter(|(_, (_, kind))| {
            matches!(
                kind,
                OldAgentKind::Branch { .. } | OldAgentKind::RoleBranch { .. }
            )
        })
        .map(|(index, _)| index)
        .collect();
    branch_indices.sort_by(|&left, &right| {
        branch_priority(&parsed[left].1)
            .cmp(&branch_priority(&parsed[right].1))
            .then_with(|| parsed[left].0.cmp(&parsed[right].0))
    });
    let mut taken = HashSet::new();
    for index in branch_indices {
        let candidate = match &parsed[index].1 {
            OldAgentKind::Branch { name } | OldAgentKind::RoleBranch { name, .. } => name.clone(),
            _ => continue,
        };
        let mut chosen = candidate.clone();
        let mut suffix = 2u32;
        while taken.contains(&chosen) {
            chosen = format!("{candidate}{suffix}");
            suffix += 1;
        }
        taken.insert(chosen.clone());
        match &mut parsed[index].1 {
            OldAgentKind::Branch { name } | OldAgentKind::RoleBranch { name, .. } => *name = chosen,
            _ => {}
        }
    }
    parsed
}

fn build_old_agent_mapping(
    kind: OldAgentKind,
    metadata: Option<&OldSessionMetadata>,
    now: &str,
) -> OldAgentMapping {
    let activity_at = metadata
        .map(|meta| meta.last_activity.clone())
        .filter(|activity| !activity.is_empty())
        .unwrap_or_else(|| now.to_string());
    let account = metadata
        .and_then(|meta| meta.user_name.clone())
        .filter(|name| !name.trim().is_empty())
        .unwrap_or_else(|| crate::users::ADMIN_USER_NAME.to_string());
    let workspace = metadata
        .and_then(|meta| meta.workspace_name.clone())
        .unwrap_or_default();
    match kind {
        OldAgentKind::Assistant { account: user } => OldAgentMapping {
            kind: "assistant",
            role: String::new(),
            name: String::new(),
            workspace: String::new(),
            scope: String::new(),
            account: user,
            activity_at,
        },
        OldAgentKind::Manager { workspace: ws } => OldAgentMapping {
            kind: "manager",
            role: String::new(),
            name: String::new(),
            workspace: ws.clone(),
            scope: ws,
            account: crate::users::ADMIN_USER_NAME.to_string(),
            activity_at,
        },
        OldAgentKind::Branch { name } => OldAgentMapping {
            kind: "branch",
            role: String::new(),
            name,
            workspace,
            scope: String::new(),
            account,
            activity_at,
        },
        OldAgentKind::Role { role } => OldAgentMapping {
            kind: "role",
            role,
            name: String::new(),
            workspace,
            scope: String::new(),
            account,
            activity_at,
        },
        OldAgentKind::RoleBranch { role, name } => OldAgentMapping {
            kind: "role-branch",
            role,
            name,
            workspace,
            scope: String::new(),
            account,
            activity_at,
        },
    }
}

/// Create the conversations of every surviving old agent id. Returns old id → new id, new id →
/// (kind, account), and workspace → manager conversation id.
async fn create_migrated_conversations(
    tx: &TxGuard<'_>,
    old_ids: &[String],
    metadata: &HashMap<String, OldSessionMetadata>,
) -> anyhow::Result<(
    HashMap<String, String>,
    HashMap<String, (String, String)>,
    HashMap<String, String>,
)> {
    let now = crate::db::now();
    let mut parsed: Vec<(String, OldAgentKind)> = old_ids
        .iter()
        .filter_map(|id| parse_old_agent_id(id).map(|kind| (id.clone(), kind)))
        .collect();
    parsed.sort_by(|left, right| left.0.cmp(&right.0));
    let parsed = assign_branch_names(parsed);
    let mut by_old_id = HashMap::new();
    let mut info = HashMap::new();
    let mut managers = HashMap::new();
    for (old_id, kind) in parsed {
        let mapping = build_old_agent_mapping(kind, metadata.get(&old_id), &now);
        let id = crate::generate_id();
        tx.execute(
            "INSERT INTO conversations \
             (id, kind, role, name, workspace, scope, account, ticket, activity_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, '', ?8)",
            params![
                id.as_str(),
                mapping.kind,
                mapping.role.as_str(),
                mapping.name.as_str(),
                mapping.workspace.as_str(),
                mapping.scope.as_str(),
                mapping.account.as_str(),
                mapping.activity_at.as_str(),
            ],
        )
        .await
        .with_context(|| format!("create conversation for '{old_id}'"))?;
        if mapping.kind == "manager" {
            managers.insert(mapping.workspace.clone(), id.clone());
        }
        info.insert(
            id.clone(),
            (mapping.kind.to_string(), mapping.account.clone()),
        );
        by_old_id.insert(old_id, id);
    }
    Ok((by_old_id, info, managers))
}

/// Delete every row of a non-transferred old agent id.
async fn delete_untracked_agent_rows(
    tx: &TxGuard<'_>,
    old_ids: &[String],
    by_old_id: &HashMap<String, String>,
) -> anyhow::Result<()> {
    for old_id in old_ids {
        if by_old_id.contains_key(old_id) {
            continue;
        }
        tx.execute(
            "DELETE FROM sessions WHERE agent_id = ?1",
            params![old_id.as_str()],
        )
        .await?;
        tx.execute(
            "DELETE FROM session_personal_changes WHERE agent_id = ?1",
            params![old_id.as_str()],
        )
        .await?;
        tx.execute(
            "DELETE FROM session_metadata WHERE agent_id = ?1",
            params![old_id.as_str()],
        )
        .await?;
    }
    Ok(())
}

/// Move each surviving conversation's transcript metadata and its personal-change baseline onto
/// its new id, and repoint its session rows.
async fn move_surviving_session_metadata(
    tx: &TxGuard<'_>,
    by_old_id: &HashMap<String, String>,
    metadata: &HashMap<String, OldSessionMetadata>,
) -> anyhow::Result<()> {
    for (old_id, new_id) in by_old_id {
        if let Some(meta) = metadata.get(old_id) {
            tx.execute(
                "INSERT INTO session_metadata \
                 (agent_id, last_activity, active_models, token_length, message_count, \
                  context_block_len, user_activity, provider, provider_model, context_version) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                params![
                    new_id.as_str(),
                    meta.last_activity.as_str(),
                    meta.active_models.as_deref(),
                    meta.token_length,
                    meta.message_count,
                    meta.context_block_len,
                    meta.user_activity.as_deref(),
                    meta.provider.as_deref(),
                    meta.provider_model.as_deref(),
                    meta.context_version,
                ],
            )
            .await
            .with_context(|| format!("move session metadata for '{old_id}'"))?;
            tx.execute(
                "UPDATE session_personal_changes SET agent_id = ?1 WHERE agent_id = ?2",
                params![new_id.as_str(), old_id.as_str()],
            )
            .await?;
            tx.execute(
                "DELETE FROM session_metadata WHERE agent_id = ?1",
                params![old_id.as_str()],
            )
            .await?;
        }
        tx.execute(
            "UPDATE sessions SET agent_id = ?1 WHERE agent_id = ?2",
            params![new_id.as_str(), old_id.as_str()],
        )
        .await?;
    }
    Ok(())
}

/// Case-insensitive rename map for custom roles whose names shadow a built-in role.
fn custom_role_renames(names: &[String]) -> HashMap<String, String> {
    let mut taken: HashSet<String> = names.iter().map(|name| name.to_lowercase()).collect();
    let mut sorted: Vec<&String> = names.iter().collect();
    sorted.sort();
    let mut renames = HashMap::new();
    for name in sorted {
        let lowered = name.to_lowercase();
        if !BUILTIN_ROLE_NAMES.contains(&lowered.as_str()) {
            continue;
        }
        let mut suffix = 2u32;
        let chosen = loop {
            let candidate = format!("{name}{suffix}");
            if !taken.contains(&candidate.to_lowercase()) {
                break candidate;
            }
            suffix += 1;
        };
        taken.insert(chosen.to_lowercase());
        renames.insert(name.clone(), chosen);
    }
    renames
}

/// Repoint a stored custom-role tool grant list: the `agents:dispatch:*` and `agents:message`
/// names become the surviving `agents:send:*` names, other dispatch names drop, and the result is
/// sorted and deduplicated. Unreadable JSON returns `None` and is left untouched.
fn rewrite_custom_role_tools(raw: &str) -> Option<String> {
    let Ok(tools) = serde_json::from_str::<Vec<String>>(raw) else {
        return None;
    };
    let mut rewritten = Vec::new();
    for tool in tools {
        if tool == "agents:dispatch:worker" || tool == "agents:dispatch:worker_branch" {
            rewritten.push("agents:send:branch".to_string());
        } else if tool == "agents:dispatch:manager" {
            rewritten.push("agents:send:manager".to_string());
        } else if tool == "agents:dispatch:role" {
            rewritten.push("agents:send:role".to_string());
        } else if tool == "agents:message" {
            rewritten.push("agents:send:branch".to_string());
            rewritten.push("agents:send:role".to_string());
        } else if !tool.starts_with("agents:dispatch:") {
            rewritten.push(tool);
        }
    }
    rewritten.sort();
    rewritten.dedup();
    serde_json::to_string(&rewritten).ok()
}

/// Rename colliding custom roles and rewrite their stored grant lists. Returns old → new names.
async fn rewrite_custom_roles(
    tx: &TxGuard<'_>,
    roles: &[(String, String)],
) -> anyhow::Result<HashMap<String, String>> {
    let names: Vec<String> = roles.iter().map(|(name, _)| name.clone()).collect();
    let renames = custom_role_renames(&names);
    for (name, tools) in roles {
        let new_name = renames.get(name).cloned().unwrap_or_else(|| name.clone());
        let new_tools = rewrite_custom_role_tools(tools).unwrap_or_else(|| tools.clone());
        if new_name == *name && new_tools == *tools {
            continue;
        }
        tx.execute(
            "UPDATE custom_roles SET name = ?1, tools = ?2 WHERE name = ?3",
            params![new_name.as_str(), new_tools.as_str(), name.as_str()],
        )
        .await
        .with_context(|| format!("rewrite custom role '{name}'"))?;
    }
    Ok(renames)
}

/// Rewrite a custom role's name wherever a stored reference names it: the role and role-branch
/// conversations, the automation's role target and trigger JSON, a workspace profile's staffing
/// values, and ticket-comment role snapshots.
async fn rewrite_role_references(
    tx: &TxGuard<'_>,
    renames: &HashMap<String, String>,
    automations: &[OldAutomation],
    profiles: &[(String, String)],
    by_old_id: &HashMap<String, String>,
) -> anyhow::Result<()> {
    for (old, new) in renames {
        tx.execute(
            "UPDATE conversations SET role = ?1 \
             WHERE kind IN ('role', 'role-branch') AND role = ?2",
            params![new.as_str(), old.as_str()],
        )
        .await?;
        tx.execute(
            "UPDATE ticket_comments SET role_name = ?1 WHERE role_name = ?2",
            params![new.as_str(), old.as_str()],
        )
        .await?;
    }
    let migration_now = crate::db::now();
    for automation in automations {
        let new_role = automation
            .role
            .as_ref()
            .map(|name| renames.get(name).cloned().unwrap_or_else(|| name.clone()));
        let new_session = match by_old_id.get(&automation.session_id) {
            Some(survived) => survived.clone(),
            None => {
                ensure_automation_session_tx(
                    tx,
                    &automation.user_name,
                    automation.workspace.as_deref(),
                    new_role.as_deref(),
                    &migration_now,
                )
                .await?
            }
        };
        let new_trigger = automation
            .trigger
            .clone()
            .map(|raw| rewrite_trigger_role_refs(&raw, renames).unwrap_or(raw));
        if new_session == automation.session_id
            && new_role == automation.role
            && new_trigger == automation.trigger
        {
            continue;
        }
        tx.execute(
            "UPDATE automations SET session_id = ?1, role = ?2, trigger = ?3 WHERE id = ?4",
            params![
                new_session.as_str(),
                new_role.as_deref(),
                new_trigger.as_deref(),
                automation.id.as_str(),
            ],
        )
        .await
        .with_context(|| format!("rewrite automation '{}'", automation.id))?;
    }
    for (name, profile) in profiles {
        if let Some(rewritten) = rewrite_profile_role_refs(profile, renames) {
            tx.execute(
                "UPDATE workspaces SET profile = ?1 WHERE name = ?2",
                params![rewritten.as_str(), name.as_str()],
            )
            .await
            .with_context(|| format!("rewrite workspace profile '{name}'"))?;
        }
    }
    Ok(())
}

/// The conversation an automation owns when its stored `session_id` did not survive entry `119`:
/// the role conversation for a role-addressed automation, otherwise the account's Assistant,
/// created when absent.
async fn ensure_automation_session_tx(
    tx: &TxGuard<'_>,
    user_name: &str,
    workspace: Option<&str>,
    role: Option<&str>,
    now: &str,
) -> anyhow::Result<String> {
    if let Some(role) = role {
        // A OneOff role resolves every firing into a fresh `role-run`, so its automation's owner
        // conversation is the account's Assistant; a Continuous role's own conversation is the
        // firing target.
        let one_off = tx
            .query(
                "SELECT behavior FROM custom_roles WHERE name = ?1",
                params![role],
            )
            .await?
            .first()
            .and_then(|row| row.get::<String>(0).ok())
            .is_some_and(|behavior| behavior == "one_off");
        if !one_off {
            let existing = tx
                .query(
                    "SELECT id FROM conversations \
                     WHERE kind = 'role' AND role = ?1 AND account = ?2 LIMIT 1",
                    params![role, user_name],
                )
                .await?;
            if let Some(row) = existing.first() {
                return Ok(row.get(0)?);
            }
            let id = crate::generate_id();
            let workspace = workspace
                .map(str::trim)
                .filter(|workspace| !workspace.is_empty())
                .map_or_else(
                    || crate::users::personal_workspace_name(user_name),
                    str::to_string,
                );
            tx.execute(
                "INSERT INTO conversations (id, kind, role, workspace, account, activity_at) \
                 VALUES (?1, 'role', ?2, ?3, ?4, ?5)",
                params![id.as_str(), role, workspace.as_str(), user_name, now],
            )
            .await?;
            return Ok(id);
        }
    }
    let existing = tx
        .query(
            "SELECT id FROM conversations WHERE kind = 'assistant' AND account = ?1 LIMIT 1",
            params![user_name],
        )
        .await?;
    if let Some(row) = existing.first() {
        return Ok(row.get(0)?);
    }
    let id = crate::generate_id();
    tx.execute(
        "INSERT INTO conversations (id, kind, workspace, account, activity_at) \
         VALUES (?1, 'assistant', '', ?2, ?3)",
        params![id.as_str(), user_name, now],
    )
    .await?;
    Ok(id)
}

/// Replace a role name under a role-bearing key anywhere in a stored trigger's JSON. Unreadable
/// JSON returns `None` and is left untouched.
fn rewrite_trigger_role_refs(raw: &str, renames: &HashMap<String, String>) -> Option<String> {
    if renames.is_empty() {
        return None;
    }
    let mut value: serde_json::Value = serde_json::from_str(raw).ok()?;
    if !rewrite_role_refs_in_value(&mut value, renames) {
        return None;
    }
    serde_json::to_string(&value).ok()
}

fn rewrite_role_refs_in_value(
    value: &mut serde_json::Value,
    renames: &HashMap<String, String>,
) -> bool {
    let mut changed = false;
    match value {
        serde_json::Value::Object(map) => {
            for (key, item) in map.iter_mut() {
                if matches!(key.as_str(), "role" | "entitled_by_role" | "role_name")
                    && let Some(name) = item.as_str()
                    && let Some(new_name) = renames.get(name)
                {
                    *item = serde_json::Value::String(new_name.clone());
                    changed = true;
                    continue;
                }
                if rewrite_role_refs_in_value(item, renames) {
                    changed = true;
                }
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                if rewrite_role_refs_in_value(item, renames) {
                    changed = true;
                }
            }
        }
        _ => {}
    }
    changed
}

/// Rewrite only custom-role staffing values in a workspace profile's JSON, leaving `builtin` and
/// `none` alone. Unreadable or unchanged profiles return `None`.
fn rewrite_profile_role_refs(raw: &str, renames: &HashMap<String, String>) -> Option<String> {
    if renames.is_empty() {
        return None;
    }
    let mut value: serde_json::Value = serde_json::from_str(raw).ok()?;
    let roles = value.get_mut("roles")?.as_object_mut()?;
    let mut changed = false;
    for staffing in roles.values_mut() {
        let Some(name) = staffing.as_str() else {
            continue;
        };
        if matches!(name, "builtin" | "none") {
            continue;
        }
        if let Some(new_name) = renames.get(name) {
            *staffing = serde_json::Value::String(new_name.clone());
            changed = true;
        }
    }
    if !changed {
        return None;
    }
    serde_json::to_string(&value).ok()
}

fn reply_target_present(job: &PendingEnvelope) -> bool {
    job.reply_target
        .as_deref()
        .is_some_and(|target| !target.trim().is_empty())
}

fn pending_sender_and_request(
    job: &PendingEnvelope,
    launch: Option<&PendingLaunch>,
    by_old_id: &HashMap<String, String>,
) -> (String, bool) {
    let mapped_asker = launch
        .and_then(|launch| launch.asker_agent_id.as_deref())
        .and_then(|asker| by_old_id.get(asker))
        .cloned()
        .unwrap_or_else(|| crate::agent_messages::SYSTEM.to_string());
    match job.kind.as_str() {
        "AgentMessage" => (mapped_asker, true),
        "UserMessage" if job.launch_id.is_some() => {
            if job.channel == "cli" {
                (format!("user:{}", job.user_name), true)
            } else {
                (mapped_asker, true)
            }
        }
        "UserMessage" if reply_target_present(job) => (format!("user:{}", job.user_name), true),
        _ => (crate::agent_messages::SYSTEM.to_string(), false),
    }
}

fn pending_inbound_id(job: &PendingEnvelope, pending_id: &str) -> Option<String> {
    if job.kind == "UserMessage"
        && job.launch_id.is_none()
        && reply_target_present(job)
        && job.channel != "cli"
    {
        Some(pending_id.to_string())
    } else {
        None
    }
}

fn sender_account(sender: &str, conversation_info: &HashMap<String, (String, String)>) -> String {
    if let Some(user) = sender.strip_prefix("user:") {
        return user.to_string();
    }
    if let Some((kind, account)) = conversation_info.get(sender)
        && kind == "assistant"
    {
        return account.clone();
    }
    crate::users::ADMIN_USER_NAME.to_string()
}

fn pending_account(
    addressee: &str,
    sender: &str,
    conversation_info: &HashMap<String, (String, String)>,
) -> String {
    if let Some((kind, account)) = conversation_info.get(addressee)
        && kind == "assistant"
    {
        return account.clone();
    }
    sender_account(sender, conversation_info)
}

/// The `work` of a migrated row: the launch's extract schema when the launch belongs to the same
/// conversation. A chain in flight is not transferred (its old plan is not the new `ChainPlan`), so
/// the row migrates as a plain request.
fn pending_work(
    launch: Option<&PendingLaunch>,
    addressee: &str,
    by_old_id: &HashMap<String, String>,
) -> Option<serde_json::Value> {
    let launch = launch?;
    if by_old_id.get(&launch.agent_id).map(String::as_str) != Some(addressee) {
        return None;
    }
    let raw = launch.extract.as_deref()?;
    let value = serde_json::from_str::<serde_json::Value>(raw).ok()?;
    Some(serde_json::json!({ "schema": value }))
}

/// Move unfinished pending jobs into `agent_messages` and return the old work id → new message id
/// map (`pending_jobs.id` and the pointed-at `launches.id`).
async fn migrate_pending_jobs(
    tx: &TxGuard<'_>,
    by_old_id: &HashMap<String, String>,
    conversation_info: &HashMap<String, (String, String)>,
    launches: &HashMap<String, PendingLaunch>,
) -> anyhow::Result<HashMap<String, i64>> {
    let pending = load_old_pending_jobs(tx).await?;
    let old_jobs: HashMap<String, String> = tx
        .query("SELECT id, kind FROM jobs", ())
        .await
        .context("read old jobs")?
        .into_iter()
        .filter_map(|row| Some((row.get::<String>(0).ok()?, row.get::<String>(1).ok()?)))
        .collect();
    let now = crate::db::now();
    let cutoff = chrono::Utc::now() - chrono::Duration::days(30);
    let mut work_ids = HashMap::new();
    let mut inbound_ids = HashSet::new();
    for row in pending {
        // Chain step records/reports and non-turn job rows are transient work owned by their
        // parent chain/analyze/research job; they are not standalone requests.
        let base = row.id.strip_suffix("#report").unwrap_or(&row.id);
        if base.starts_with("chain_") || old_jobs.get(base).is_some_and(|kind| kind != "turn") {
            continue;
        }
        let Ok(job) = serde_json::from_str::<PendingEnvelope>(&row.envelope) else {
            continue;
        };
        let launch = job.launch_id.as_deref().and_then(|id| launches.get(id));
        // A launch handover keeps its destination only in the launch record; a non-launch outbox
        // row names its target directly.
        let target = if row.target_agent_id.is_empty() {
            launch.map(|launch| launch.agent_id.as_str())
        } else {
            Some(row.target_agent_id.as_str())
        };
        let Some(addressee) = target.and_then(|target| by_old_id.get(target)) else {
            continue;
        };
        let created_at = if row.created_at.trim().is_empty() {
            now.clone()
        } else {
            row.created_at.clone()
        };
        if let Ok(timestamp) = crate::db::parse_utc_timestamp(&created_at)
            && timestamp < cutoff
        {
            continue;
        }
        let (sender, is_request) = pending_sender_and_request(&job, launch, by_old_id);
        let account = pending_account(addressee, &sender, conversation_info);
        let work_json = pending_work(launch, addressee, by_old_id)
            .map(|value| serde_json::to_string(&value))
            .transpose()
            .context("serialize migrated work")?;
        let inbound_id = pending_inbound_id(&job, &row.id);
        if let Some(inbound) = inbound_id.as_deref()
            && !inbound_ids.insert(inbound.to_string())
        {
            continue;
        }
        let id: i64 = tx
            .execute_one(
                "INSERT INTO agent_messages \
                 (parent, step, addressee, sender, text, workspace, account, channel, is_request, \
                  work, inbound_id, status, retry_count, created_at, updated_at) \
                 VALUES (NULL, NULL, ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, 'queued', 0, ?10, ?10) \
                 RETURNING id",
                params![
                    addressee.as_str(),
                    sender.as_str(),
                    job.content.as_str(),
                    job.workspace_name.as_str(),
                    account.as_str(),
                    job.channel.as_str(),
                    i64::from(is_request),
                    work_json.as_deref(),
                    inbound_id.as_deref(),
                    created_at.as_str(),
                ],
                |row| row.get::<i64>(0),
            )
            .await
            .with_context(|| format!("migrate pending job '{}'", row.id))?;
        work_ids.insert(row.id.clone(), id);
        if let Some(launch_id) = job.launch_id.as_deref()
            && launches.contains_key(launch_id)
        {
            work_ids.insert(launch_id.to_string(), id);
        }
    }
    Ok(work_ids)
}

/// Turn each pause notice into a note row addressed to its workspace's Manager conversation.
async fn migrate_pause_notices(
    tx: &TxGuard<'_>,
    manager_conversations: &mut HashMap<String, String>,
) -> anyhow::Result<()> {
    let rows = tx
        .query(
            "SELECT workspace_name, ticket_id, ticket_title, stage, cause, created_at \
             FROM pause_notices",
            (),
        )
        .await
        .context("read old pause notices")?;
    let now = crate::db::now();
    for row in rows {
        let workspace: String = row.get(0)?;
        let ticket_id: String = row.get(1)?;
        let ticket_title: String = row.get(2)?;
        let stage: String = row.get(3)?;
        let cause: String = row.get(4)?;
        let created_at: String = row.get(5)?;
        let created_at = if created_at.trim().is_empty() {
            now.clone()
        } else {
            created_at
        };
        let conversation = if let Some(id) = manager_conversations.get(&workspace) {
            id.clone()
        } else {
            let id = crate::generate_id();
            tx.execute(
                "INSERT INTO conversations \
                 (id, kind, role, name, workspace, scope, account, ticket, activity_at) \
                 VALUES (?1, 'manager', '', '', ?2, ?2, ?3, '', ?4)",
                params![
                    id.as_str(),
                    workspace.as_str(),
                    crate::users::ADMIN_USER_NAME,
                    created_at.as_str(),
                ],
            )
            .await
            .with_context(|| format!("create manager conversation for '{workspace}'"))?;
            manager_conversations.insert(workspace.clone(), id.clone());
            id
        };
        let paused: bool = tx
            .query(
                "SELECT paused FROM workspaces WHERE name = ?1",
                params![workspace.as_str()],
            )
            .await
            .context("read a workspace's paused state for a pause notice")?
            .first()
            .and_then(|row| row.get::<i64>(0).ok())
            .is_some_and(|paused| paused != 0);
        let stage = stage
            .parse::<crate::pipeline::board::TicketPhase>()
            .ok()
            .and_then(crate::pipeline::notice::Stage::of_phase)
            .unwrap_or(crate::pipeline::notice::Stage::Development);
        let text = crate::pipeline::notice::render_workspace_stop(
            &workspace,
            &ticket_id,
            &ticket_title,
            stage,
            &cause,
            paused,
        );
        tx.execute(
            "INSERT INTO agent_messages \
             (parent, step, addressee, sender, text, workspace, account, channel, is_request, \
              work, inbound_id, status, retry_count, created_at, updated_at) \
             VALUES (NULL, NULL, ?1, 'system', ?2, ?3, ?4, '', 0, NULL, NULL, 'queued', 0, ?5, ?5)",
            params![
                conversation.as_str(),
                text.as_str(),
                workspace.as_str(),
                crate::users::ADMIN_USER_NAME,
                created_at.as_str(),
            ],
        )
        .await
        .context("migrate a pause notice into a manager note")?;
    }
    Ok(())
}

/// Bind each session row's `message_id` to the migrated message its `pending_job_id` names.
async fn assign_session_message_ids(
    tx: &TxGuard<'_>,
    work_ids: &HashMap<String, i64>,
) -> anyhow::Result<()> {
    let rows = tx
        .query("SELECT id, pending_job_id FROM sessions", ())
        .await
        .context("read old session pending ids")?;
    for row in rows {
        let id: i64 = row.get(0)?;
        let pending_job_id: Option<String> = row.get(1)?;
        let message_id = pending_job_id
            .as_deref()
            .and_then(|pending| work_ids.get(pending))
            .copied();
        tx.execute(
            "UPDATE sessions SET message_id = ?1 WHERE id = ?2",
            params![message_id, id],
        )
        .await
        .context("bind a session row to its migrated message")?;
    }
    Ok(())
}

/// Drop the transcript metadata of a surviving conversation that has neither sessions nor messages.
async fn delete_empty_session_metadata(
    tx: &TxGuard<'_>,
    by_old_id: &HashMap<String, String>,
    metadata: &HashMap<String, OldSessionMetadata>,
) -> anyhow::Result<()> {
    for (old_id, new_id) in by_old_id {
        if !metadata.contains_key(old_id) {
            continue;
        }
        let has_session = !tx
            .query(
                "SELECT 1 FROM sessions WHERE agent_id = ?1 LIMIT 1",
                params![new_id.as_str()],
            )
            .await
            .context("probe a migrated conversation's sessions")?
            .is_empty();
        if has_session {
            continue;
        }
        let has_message = !tx
            .query(
                "SELECT 1 FROM agent_messages WHERE addressee = ?1 OR sender = ?1 LIMIT 1",
                params![new_id.as_str()],
            )
            .await
            .context("probe a migrated conversation's messages")?
            .is_empty();
        if has_message {
            continue;
        }
        tx.execute(
            "DELETE FROM session_personal_changes WHERE agent_id = ?1",
            params![new_id.as_str()],
        )
        .await?;
        tx.execute(
            "DELETE FROM session_metadata WHERE agent_id = ?1",
            params![new_id.as_str()],
        )
        .await?;
    }
    Ok(())
}

/// Drop the legacy indexes, columns and tables entry `119` replaces.
async fn drop_legacy_schema(tx: &TxGuard<'_>) -> anyhow::Result<()> {
    for &index in LEGACY_INDEXES_TO_DROP {
        tx_drop_index_if_exists(tx, index).await?;
    }
    for column in ["turn_id", "pending_job_id", "round_job_id", "note"] {
        tx_drop_column_if_exists(tx, "sessions", column).await?;
    }
    for column in [
        "launch_id",
        "launch_stopped",
        "sleep_ended",
        "role",
        "channel",
        "user_name",
        "workspace_name",
    ] {
        tx_drop_column_if_exists(tx, "session_metadata", column).await?;
    }
    tx.execute(
        "CREATE INDEX IF NOT EXISTS idx_sessions_message_id ON sessions(agent_id, message_id)",
        (),
    )
    .await
    .context("index sessions.message_id")?;
    tx.execute_batch(
        "DROP TABLE IF EXISTS agents; \
         DROP TABLE IF EXISTS research_jobs; \
         DROP TABLE IF EXISTS pending_jobs; \
         DROP TABLE IF EXISTS pause_notices; \
         DROP TABLE IF EXISTS launches; \
         DROP TABLE IF EXISTS jobs;",
    )
    .await
    .context("drop the legacy job/launch tables")?;
    Ok(())
}

/// The message table entry `120` installs: the old `agent_messages` indexes dropped before the
/// new names are created (Turso keeps the old index names across a rename).
const OLD_MESSAGE_INDEXES: &[&str] = &[
    "idx_agent_messages_addressee_status_id",
    "idx_agent_messages_parent",
    "idx_agent_messages_inbound",
    "idx_agent_messages_status_finished",
];

/// Entry `120`: rename `agent_messages` to `messages`, add the thread link (`reply_to`) and channel
/// delivery list (`channel_refs`) columns, move the GUI's `chat_history` bubbles into the same
/// table, drop `chat_history`, and rename the old `cli` channel to `agents_api`.
///
/// One transaction with a guard on the final state (`messages` exists, `chat_history` is gone):
/// a retry after a recorded-but-uncommitted failure is a no-op, and a failure rolls the whole
/// change back so the retry starts from the old shape.
fn migrate_chat_messages(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(run_migrate_chat_messages(conn))
}

async fn run_migrate_chat_messages(conn: &Connection) -> anyhow::Result<()> {
    if table_exists(conn, "messages").await?
        && !table_exists(conn, "chat_history").await?
        && column_exists(conn, "messages", "reply_to").await?
        && column_exists(conn, "messages", "channel_refs").await?
    {
        return Ok(());
    }
    let tx = conn
        .begin_tx()
        .await
        .context("Migration 120: failed to begin transaction")?;
    migrate_chat_messages_tx(&tx).await?;
    tx.commit()
        .await
        .context("Migration 120: failed to commit")?;
    Ok(())
}

async fn migrate_chat_messages_tx(tx: &TxGuard<'_>) -> anyhow::Result<()> {
    if tx_table_exists(tx, "agent_messages").await? && !tx_table_exists(tx, "messages").await? {
        tx.execute("ALTER TABLE agent_messages RENAME TO messages", ())
            .await
            .context("rename agent_messages to messages")?;
    }
    if !tx_table_exists(tx, "messages").await? {
        anyhow::bail!("Migration 120: neither agent_messages nor messages exists");
    }
    for &index in OLD_MESSAGE_INDEXES {
        tx_drop_index_if_exists(tx, index).await?;
    }
    tx_add_column_if_missing(tx, "messages", "reply_to", "INTEGER").await?;
    tx_add_column_if_missing(tx, "messages", "channel_refs", "TEXT").await?;
    tx.execute_batch(
        "CREATE INDEX IF NOT EXISTS idx_messages_addressee_status_id ON messages(addressee, status, id);
         CREATE INDEX IF NOT EXISTS idx_messages_parent ON messages(parent);
         CREATE INDEX IF NOT EXISTS idx_messages_reply_to ON messages(reply_to);
         CREATE UNIQUE INDEX IF NOT EXISTS idx_messages_inbound ON messages(inbound_id);
         CREATE INDEX IF NOT EXISTS idx_messages_status_finished ON messages(status, finished_at);
         CREATE INDEX IF NOT EXISTS idx_messages_addressee_created ON messages(addressee, created_at);
         CREATE INDEX IF NOT EXISTS idx_messages_sender_created ON messages(sender, created_at);",
    )
    .await
    .context("create the messages indexes")?;

    if tx_table_exists(tx, "chat_history").await? {
        transfer_chat_history_tx(tx).await?;
        tx.execute("DROP TABLE chat_history", ())
            .await
            .context("drop chat_history")?;
    }
    // The old CLI family's channel becomes the silent agents API.
    tx.execute(
        "UPDATE messages SET channel = 'agents_api' WHERE channel = 'cli'",
        (),
    )
    .await
    .context("rename the cli channel to agents_api")?;
    Ok(())
}

/// Whether `table` exists inside the caller's transaction.
async fn tx_table_exists(tx: &TxGuard<'_>, table: &str) -> anyhow::Result<bool> {
    Ok(!tx
        .query(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1",
            params![table],
        )
        .await
        .with_context(|| format!("probe table {table}"))?
        .is_empty())
}

/// One `chat_history` row as entry `120` reads it.
struct ChatHistoryRow {
    user_name: String,
    direction: String,
    content: String,
    workspace: String,
    timestamp: Option<String>,
}

/// Move the GUI's `chat_history` bubbles into `messages`: only personal chats of an existing
/// account are transferred; a user row older than migration 119's `applied_at` (or without a
/// readable time, or with no 119 record) is transferred as the user's request, a newer user row is
/// skipped (its row is already in `messages`), and an answer row is transferred as a row to the
/// user. Every NOT NULL column is written explicitly, and the migrated rows are terminal (`done`)
/// with `finished_at` = the migration time so the 30-day sweep keeps them for a full window.
async fn transfer_chat_history_tx(tx: &TxGuard<'_>) -> anyhow::Result<()> {
    let boundary = tx
        .query(
            "SELECT applied_at FROM schema_migrations WHERE id = '119' LIMIT 1",
            (),
        )
        .await
        .context("read migration 119's applied_at")?
        .first()
        .and_then(|row| row.get::<String>(0).ok())
        .and_then(|raw| chrono::DateTime::parse_from_rfc3339(&raw).ok())
        .map(|t| t.with_timezone(&chrono::Utc));
    let rows: Vec<ChatHistoryRow> = tx
        .query(
            "SELECT user_name, direction, content, workspace, timestamp \
             FROM chat_history ORDER BY id ASC",
            (),
        )
        .await
        .context("read chat_history")?
        .iter()
        .map(|row| -> anyhow::Result<ChatHistoryRow> {
            Ok(ChatHistoryRow {
                user_name: row.get(0)?,
                direction: row.get(1)?,
                content: row.get(2)?,
                workspace: row.get(3)?,
                timestamp: row.get(4)?,
            })
        })
        .collect::<anyhow::Result<_>>()?;
    let now = crate::db::now();
    for row in rows {
        if row.direction == "divider" {
            continue;
        }
        let is_user = match row.direction.as_str() {
            "user" => true,
            "agent" => false,
            _ => continue,
        };
        // Only personal chats move; a managed workspace's rows are not part of a user's chat.
        if row.workspace != format!("personal:{}", row.user_name) {
            continue;
        }
        // A deleted account's rows are dropped: there is nobody to address.
        let exists = tx
            .query(
                "SELECT 1 FROM users WHERE name = ?1 LIMIT 1",
                params![row.user_name.as_str()],
            )
            .await
            .context("probe the chat_history account")?;
        if exists.is_empty() {
            continue;
        }
        let parsed = row
            .timestamp
            .as_deref()
            .and_then(|raw| chrono::DateTime::parse_from_rfc3339(raw).ok())
            .map(|t| t.with_timezone(&chrono::Utc));
        let old = match (boundary, parsed) {
            (Some(boundary), Some(ts)) => ts < boundary,
            _ => true,
        };
        if is_user && !old {
            continue;
        }
        let assistant = ensure_assistant_conversation_tx(tx, &row.user_name, &now).await?;
        let user_addr = crate::agent_messages::user_sender(&row.user_name);
        let (addressee, sender): (String, String) = if is_user {
            (assistant.clone(), user_addr)
        } else {
            (user_addr, assistant)
        };
        let created_at = parsed.and(row.timestamp.as_deref()).unwrap_or(now.as_str());
        tx.execute(
            "INSERT INTO messages \
             (parent, step, addressee, sender, text, workspace, account, channel, is_request, \
              work, inbound_id, status, answer, reason, retry_count, created_at, updated_at, \
              finished_at, reply_to, channel_refs) \
             VALUES (NULL, NULL, ?1, ?2, ?3, ?4, ?5, 'gui', ?6, NULL, NULL, 'done', NULL, NULL, \
                     0, ?7, ?8, ?8, NULL, NULL)",
            params![
                addressee.as_str(),
                sender.as_str(),
                row.content.as_str(),
                row.workspace.as_str(),
                row.user_name.as_str(),
                i64::from(is_user),
                created_at,
                now.as_str(),
            ],
        )
        .await
        .context("transfer a chat_history row into messages")?;
    }
    Ok(())
}

/// Return `account`'s Assistant conversation id inside `tx`, creating it when absent.
async fn ensure_assistant_conversation_tx(
    tx: &TxGuard<'_>,
    account: &str,
    now: &str,
) -> anyhow::Result<String> {
    let existing = tx
        .query(
            "SELECT id FROM conversations \
             WHERE kind = 'assistant' AND account = ?1 AND scope = '' AND name = '' \
               AND role = '' AND ticket = '' LIMIT 1",
            params![account],
        )
        .await
        .context("look up the assistant conversation")?;
    if let Some(row) = existing.first() {
        return row.get::<String>(0).map_err(Into::into);
    }
    let id = crate::generate_id();
    tx.execute(
        "INSERT INTO conversations \
         (id, kind, role, name, workspace, scope, account, ticket, activity_at) \
         VALUES (?1, 'assistant', '', '', '', '', ?2, '', ?3)",
        params![id.as_str(), account, now],
    )
    .await
    .context("create the assistant conversation")?;
    Ok(id)
}

/// Entry `109`: per-slot provider priority lists on the routing row — the manager-side and
/// worker-side roles' own lists for a model, replacing the shared `provider_order` while non-empty.
/// NULL keeps today's shared fallback; guarded by [`add_column_if_missing`], so the body is
/// idempotent.
async fn run_add_slot_provider_orders(conn: &Connection) -> anyhow::Result<()> {
    add_column_if_missing(
        conn,
        "config_model_routing",
        "manager_provider_order",
        "TEXT",
    )
    .await?;
    add_column_if_missing(
        conn,
        "config_model_routing",
        "worker_provider_order",
        "TEXT",
    )
    .await
}

fn migrate_compaction_dumps(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(run_migrate_compaction_dumps(conn))
}

/// The hidden dump folder entry `110` migrates away from.
const LEGACY_COMPACTION_DIR: &str = ".compaction";

/// Entry `110`: move each active account's legacy `<personal_workspace>/.compaction/` dumps into
/// the non-hidden `compactions/` folder beside it, creating that folder on the first move and
/// removing `.compaction/` once empty. Destination files are never overwritten and a symlinked or
/// non-directory leg is skipped; per-account filesystem failures are logged and skipped, never
/// failing boot. Idempotent: a second run finds no legacy folder.
async fn run_migrate_compaction_dumps(conn: &Connection) -> anyhow::Result<()> {
    migrate_compaction_dumps_under(conn, &crate::users::userspaces_root()).await
}

/// Account names come from the migration's own connection: boot globals are not initialised yet.
async fn migrate_compaction_dumps_under(
    conn: &Connection,
    userspaces_root: &Path,
) -> anyhow::Result<()> {
    let rows = conn
        .query("SELECT name FROM users", ())
        .await
        .context("Failed to read account names for the compaction dump migration")?;
    for row in rows {
        let name = row.get::<String>(0)?;
        move_account_compaction_dumps(userspaces_root, &name).await;
    }
    Ok(())
}

fn compaction_migration_warn(
    account: &str,
    action: &str,
    path: &Path,
    error: Option<&std::io::Error>,
) {
    tracing::warn!(
        account = %account,
        path = %path.display(),
        error = error.map(ToString::to_string),
        "Compaction dump migration: {action}"
    );
}

async fn move_account_compaction_dumps(userspaces_root: &Path, user_name: &str) {
    if !crate::users::is_valid_personal_user_name(user_name) {
        compaction_migration_warn(
            user_name,
            "skipped an invalid account name",
            userspaces_root,
            None,
        );
        return;
    }
    let workspace = userspaces_root.join(user_name);
    let old_dir = workspace.join(LEGACY_COMPACTION_DIR);
    let new_dir = workspace.join(crate::users::COMPACTIONS_DIR);
    if !tokio::fs::symlink_metadata(&workspace)
        .await
        .is_ok_and(|meta| meta.file_type().is_dir())
    {
        return;
    }
    match tokio::fs::symlink_metadata(&old_dir).await {
        Ok(meta) if meta.file_type().is_dir() => {}
        Ok(_) => {
            compaction_migration_warn(
                user_name,
                "skipped a symlinked or non-directory legacy folder",
                &old_dir,
                None,
            );
            return;
        }
        Err(_) => return,
    }
    let destination_ready = match tokio::fs::symlink_metadata(&new_dir).await {
        Ok(meta) if meta.file_type().is_dir() => true,
        Ok(_) => {
            compaction_migration_warn(
                user_name,
                "skipped a symlinked or non-directory destination folder",
                &new_dir,
                None,
            );
            return;
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
        Err(e) => {
            compaction_migration_warn(
                user_name,
                "failed to inspect the destination folder",
                &new_dir,
                Some(&e),
            );
            return;
        }
    };
    if move_legacy_compaction_dumps(&old_dir, &new_dir, user_name, destination_ready).await {
        remove_legacy_compaction_dir(&old_dir, user_name).await;
    }
}

async fn remove_legacy_compaction_dir(old_dir: &Path, user_name: &str) {
    if let Err(e) = tokio::fs::remove_dir(old_dir).await
        && e.kind() != std::io::ErrorKind::DirectoryNotEmpty
    {
        compaction_migration_warn(
            user_name,
            "failed to remove the emptied legacy folder",
            old_dir,
            Some(&e),
        );
    }
}

/// Move every entry of `old_dir` into `new_dir`, never overwriting an existing destination; `false`
/// when listing the legacy folder failed.
async fn move_legacy_compaction_dumps(
    old_dir: &Path,
    new_dir: &Path,
    user_name: &str,
    mut destination_ready: bool,
) -> bool {
    let mut entries = match tokio::fs::read_dir(old_dir).await {
        Ok(entries) => entries,
        Err(e) => {
            compaction_migration_warn(
                user_name,
                "failed to read the legacy folder",
                old_dir,
                Some(&e),
            );
            return false;
        }
    };
    loop {
        let entry = match entries.next_entry().await {
            Ok(Some(entry)) => entry,
            Ok(None) => return true,
            Err(e) => {
                compaction_migration_warn(
                    user_name,
                    "failed to list the legacy folder",
                    old_dir,
                    Some(&e),
                );
                return false;
            }
        };
        let destination = new_dir.join(entry.file_name());
        match tokio::fs::symlink_metadata(&destination).await {
            Ok(_) => {
                compaction_migration_warn(
                    user_name,
                    "destination already exists, left untouched",
                    &destination,
                    None,
                );
                continue;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                compaction_migration_warn(
                    user_name,
                    "failed to inspect a destination file",
                    &destination,
                    Some(&e),
                );
                continue;
            }
        }
        if !destination_ready {
            if let Err(e) = tokio::fs::create_dir_all(new_dir).await {
                compaction_migration_warn(
                    user_name,
                    "failed to create the destination folder",
                    new_dir,
                    Some(&e),
                );
                return false;
            }
            destination_ready = true;
        }
        if let Err(e) = tokio::fs::rename(entry.path(), &destination).await {
            compaction_migration_warn(user_name, "failed to move a dump", &destination, Some(&e));
        }
    }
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

/// The retired image/video model list keys and shipped lists entries `82`/`83` wrote, frozen as
/// history so later config changes never alter what a historical entry did.
const RETIRED_IMAGE_GEN_MODELS_KEY: &str = "image_gen_models";
const RETIRED_VIDEO_MODELS_KEY: &str = "video_models";
const HISTORICAL_IMAGE_GEN_MODELS: &str =
    "google/gemini-nano-banana-3\nmicrosoft/mai-image-2.7\nopenai/gpt-image-2.6-sunburst";
const HISTORICAL_VIDEO_MODELS: &str = "google/gemini-omni-1.2-flash\nminimax/hailuo-3";

/// Entries `82` and `83`: bring every installation to the shipped image/video model lists,
/// discarding hand-edited ones — intended, because otherwise the new defaults never reach an
/// existing install. `DO UPDATE` reaches installs with no `config_kv` row for either key. Entry
/// `83` re-runs the body because the shipped video list changed after `82` was recorded.
async fn run_set_media_model_lists(conn: &Connection) -> anyhow::Result<()> {
    for (key, list) in [
        (RETIRED_IMAGE_GEN_MODELS_KEY, HISTORICAL_IMAGE_GEN_MODELS),
        (RETIRED_VIDEO_MODELS_KEY, HISTORICAL_VIDEO_MODELS),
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

/// Entry `95`: the image-generation model the shipped list no longer offers, and the successor the
/// list named then.
const RETIRED_IMAGE_GEN_MODEL: &str = "google/gemini-nano-banana-2.1";
const HISTORICAL_IMAGE_GEN_SUCCESSOR: &str = "google/gemini-nano-banana-3";

fn retire_image_gen_model(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(run_retire_image_gen_model(conn))
}

/// Entry `95`: move every trace of [`RETIRED_IMAGE_GEN_MODEL`] onto its successor on the three
/// surfaces that can name it — the owner-edited picker list, every account's stored pick, and the
/// per-model routing table. The picker list is free text, so only the exact id is replaced and the
/// successor joins the front when absent; the row is written only when it changed. An account pick
/// is rewritten in place when the column still exists (a fresh store's baseline no longer declares
/// it). The routing row keyed by the retired id goes.
async fn run_retire_image_gen_model(conn: &Connection) -> anyhow::Result<()> {
    let successor = HISTORICAL_IMAGE_GEN_SUCCESSOR;
    let key = RETIRED_IMAGE_GEN_MODELS_KEY;
    let rows = conn
        .query("SELECT value FROM config_kv WHERE key = ?1", params![key])
        .await
        .context("Failed to read the stored image-generation picker list")?;
    if let Some(row) = rows.into_iter().next() {
        let stored = row
            .get::<String>(0)
            .context("Failed to read config_kv.value")?;
        let mut models: Vec<String> = stored
            .split('\n')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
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

    if column_exists(conn, "users", "image_gen_model").await? {
        conn.execute(
            "UPDATE users SET image_gen_model = ?1 WHERE trim(image_gen_model) = ?2",
            params![successor, RETIRED_IMAGE_GEN_MODEL],
        )
        .await
        .context("Failed to move a stored image-generation pick onto its successor")?;
    }

    conn.execute(
        "DELETE FROM config_model_routing WHERE model = ?1",
        params![RETIRED_IMAGE_GEN_MODEL],
    )
    .await
    .context("Failed to drop the retired image-generation model's routing row")?;
    Ok(())
}

/// Entry `108`: drop the retired image/video model lists and per-user model columns, and seed the
/// two global media model settings with their defaults when absent. Idempotent: existing global
/// values are never overwritten.
async fn run_single_media_models(conn: &Connection) -> anyhow::Result<()> {
    conn.execute(
        "DELETE FROM config_kv WHERE key IN (?1, ?2)",
        params![RETIRED_IMAGE_GEN_MODELS_KEY, RETIRED_VIDEO_MODELS_KEY],
    )
    .await
    .context("Failed to drop the retired media model lists")?;
    drop_column_if_exists(conn, "users", "image_gen_model").await?;
    drop_column_if_exists(conn, "users", "video_model").await?;
    for (key, model) in [
        (
            crate::config::CONFIG_KEY_IMAGE_GEN_MODEL,
            crate::config::DEFAULT_IMAGE_GEN_MODEL,
        ),
        (
            crate::config::CONFIG_KEY_VIDEO_MODEL,
            crate::config::DEFAULT_VIDEO_MODEL,
        ),
    ] {
        conn.execute(
            "INSERT INTO config_kv (key, value) VALUES (?1, ?2) ON CONFLICT (key) DO NOTHING",
            params![key, model],
        )
        .await
        .context("Failed to seed a global media model setting")?;
    }
    Ok(())
}

fn single_media_models(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(run_single_media_models(conn))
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
    let jobs_has_custom_launch = column_exists(conn, "jobs", "custom_launch").await?;
    let jobs_has_extract = column_exists(conn, "jobs", "extract").await?;
    let session_has_reply_to = column_exists(conn, "session_metadata", "reply_to").await?;
    let session_has_extract = column_exists(conn, "session_metadata", "extract").await?;
    let tx = conn.begin_tx().await?;
    sanitize_workspace_profiles(&tx).await?;
    delete_removed_kind_jobs(&tx).await?;
    clean_job_json_fields(&tx, jobs_has_custom_launch, jobs_has_extract).await?;
    clean_pending_jobs(&tx).await?;
    clean_research_jobs(&tx).await?;
    clean_users_grants(&tx).await?;
    clean_session_metadata_json(&tx, session_has_reply_to, session_has_extract).await?;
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
        if is_known_kind(&kind) {
            continue;
        }
        delete_job_completely(tx, &id).await?;
    }
    Ok(())
}

async fn clean_job_json_fields(
    tx: &TxGuard<'_>,
    has_custom_launch: bool,
    has_extract: bool,
) -> anyhow::Result<()> {
    let custom_launch_col = if has_custom_launch {
        "custom_launch"
    } else {
        "NULL"
    };
    let extract_col = if has_extract { "extract" } else { "NULL" };
    let rows = tx
        .query(
            &format!("SELECT id, {custom_launch_col}, {extract_col}, round_profile FROM jobs"),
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
            .is_some_and(|raw| serde_json::from_str::<LegacyLaunch>(raw).is_err())
        {
            delete_job_completely(tx, &id).await?;
            continue;
        }
        let extract = row.get::<Option<String>>(2).ok().flatten();
        if has_extract
            && extract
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
        if serde_json::from_str::<LegacyAgentJob>(&envelope).is_ok()
            || serde_json::from_str::<AgentJob>(&envelope).is_ok()
        {
            continue;
        }
        delete_job_completely(tx, &id).await?;
    }
    Ok(())
}

/// The legacy `research_jobs.state` checkpoint shape entry `98` decodes to judge readability; the
/// old deep-research module is gone, so the mirror lives beside the historical entry.
#[expect(
    dead_code,
    reason = "the legacy checkpoint shape is decoded only to judge readability"
)]
#[derive(serde::Deserialize)]
struct LegacyResearchState {
    stage: LegacyResearchStage,
    plan: Option<serde_json::Value>,
    gap_list: Option<serde_json::Value>,
    acc: serde_json::Value,
    ledger: serde_json::Value,
    markers: Vec<String>,
    gap_outcome: serde_json::Value,
    budget_spent: usize,
    round_index: usize,
    verification: Vec<serde_json::Value>,
    worker_rounds_done: Vec<usize>,
    examined: Vec<usize>,
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum LegacyResearchStage {
    Decompose,
    Round1,
    GapRounds,
    Synthesis,
}

fn checkpoint_is_readable(raw: &str) -> bool {
    let trimmed = raw.trim();
    !trimmed.is_empty() && serde_json::from_str::<LegacyResearchState>(trimmed).is_ok()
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
        if checkpoint_is_readable(&state) {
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

async fn clean_session_metadata_json(
    tx: &TxGuard<'_>,
    has_reply_to: bool,
    has_extract: bool,
) -> anyhow::Result<()> {
    let reply_col = if has_reply_to { "reply_to" } else { "NULL" };
    let extract_col = if has_extract { "extract" } else { "NULL" };
    let rows = tx
        .query(
            &format!("SELECT agent_id, {reply_col}, {extract_col} FROM session_metadata"),
            (),
        )
        .await
        .context("read session metadata JSON fields")?;
    for row in rows {
        let Ok(agent_id) = row.get::<String>(0) else {
            continue;
        };
        let reply_to = row.get::<Option<String>>(1).ok().flatten();
        if has_reply_to
            && reply_to
                .as_deref()
                .is_some_and(|raw| serde_json::from_str::<LegacyAsker>(raw).is_err())
        {
            tx.execute(
                "UPDATE session_metadata SET reply_to = NULL WHERE agent_id = ?1",
                params![agent_id.as_str()],
            )
            .await
            .with_context(|| format!("clear an unreadable reply_to on session {agent_id}"))?;
        }
        let extract = row.get::<Option<String>>(2).ok().flatten();
        if has_extract
            && extract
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

/// Entry `106`: the durable launch record. One `launches` row per launch becomes the single home
/// of the role-definition snapshot, destination, asker, extract schema, chain membership/state,
/// launch-time context and suppression; pending envelopes, job rows and branch sessions point at
/// it by id. Backfills branch launches from pending envelopes, then job-row snapshots, then
/// session metadata (reconstructing a missing role definition from the live custom role);
/// internal pipeline rounds are not launches and get no record. Also creates the indexes
/// launch-reference probes read, rewrites stored envelopes to the pure outbox shape, and drops the
/// duplicated columns. Idempotent: every step is guarded so a re-run is a no-op.
fn add_launch_records(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(run_add_launch_records(conn))
}

// The legacy shapes the historical entries read. The modules that owned them (`jobs`, `launch`,
// `launch_record`, `agent::message_router`) were removed with the conversation rewrite; the
// migrations still decode and write their stored shapes verbatim, so the mirrors live here.

const TURN_KIND: &str = "turn";
const CHAIN_KIND: &str = "chain";
const ANALYZE_KIND: &str = "analyze";
const RESEARCH_KIND: &str = "research";
const RESEARCH_CLEANUP_KIND: &str = "research_cleanup";
const TEMP_CLEANUP_KIND: &str = "temp_cleanup";

fn is_dispatch_kind(kind: &str) -> bool {
    matches!(
        kind,
        TURN_KIND | CHAIN_KIND | ANALYZE_KIND | RESEARCH_KIND | RESEARCH_CLEANUP_KIND
    )
}

fn is_known_kind(kind: &str) -> bool {
    is_dispatch_kind(kind)
        || kind == TEMP_CLEANUP_KIND
        || crate::pipeline::board::WORKING_PHASES
            .iter()
            .any(|phase| <&str>::from(*phase) == kind)
}

fn target_agent_id(
    custom: Option<&LaunchRecord>,
    user_name: &str,
    role: &str,
    workspace_name: &str,
) -> String {
    if let Some(custom) = custom {
        return custom.agent_id.clone();
    }
    crate::address::AgentAddress::routed(user_name, role, workspace_name).id()
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct AgentJob {
    content: String,
    workspace_name: String,
    user_name: String,
    channel: String,
    kind: MessageKind,
    role: crate::Role,
    reply_target: Option<String>,
    pending_job_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pause_notice_id: Option<String>,
    originating_workspace: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    launch_id: Option<String>,
    #[serde(default)]
    launch_own: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    delivered_bindings: Vec<String>,
}

impl AgentJob {
    fn new(
        content: impl Into<String>,
        workspace_name: impl Into<String>,
        user_name: impl Into<String>,
        channel: impl Into<String>,
        kind: MessageKind,
        role: crate::Role,
    ) -> Self {
        Self {
            content: content.into(),
            workspace_name: workspace_name.into(),
            user_name: user_name.into(),
            channel: channel.into(),
            kind,
            role,
            reply_target: None,
            pending_job_id: None,
            pause_notice_id: None,
            originating_workspace: None,
            launch_id: None,
            launch_own: false,
            delivered_bindings: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
enum MessageKind {
    UserMessage,
    TicketNotify,
    AnalyzeToolResult,
    ImplementResult,
    ResearchResult,
    TicketComment,
    RecoveryRetry,
    AgentMessage,
    ManagerNotify,
    CustomRoleNotify,
    GuestMessage,
    GuestReport,
    AgentNote,
}

/// The removed `tools::send::Addressee` wire spellings, as stored inside a chain step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum ChainAddressee {
    Assistant,
    Worker,
    WorkerBranch,
    Manager,
    Role,
    Guest,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct LaunchChainStep {
    addressee: ChainAddressee,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    place: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    branch: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    extract: Option<crate::extract::Extract>,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct LaunchChain {
    id: String,
    task: String,
    user: String,
    channel: String,
    workspace: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    inherited: Option<String>,
    current: LaunchChainStep,
    step: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    next: Vec<LaunchChainStep>,
    suppressed: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct LaunchAsker {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    launch_id: Option<String>,
    agent_id: String,
    role: crate::Role,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    identifier: Option<String>,
    workspace: String,
}

#[derive(Debug, Clone)]
struct LaunchRecord {
    id: Option<String>,
    role: crate::Role,
    name: String,
    identifier: Option<String>,
    prompt: String,
    tools: Vec<String>,
    agent_id: String,
    reply_to: Option<Box<LaunchAsker>>,
    chain: Option<Box<LaunchChain>>,
    extract: Option<crate::extract::Extract>,
    workspace_name: String,
    user_name: String,
    channel: String,
    suppressed: bool,
}

#[cfg(test)]
const LEGACY_LAUNCH_COLUMNS: &str = "l.id, l.role, l.name, l.identifier, l.prompt, l.tools, \
     l.agent_id, l.asker, l.workspace_name, l.user_name, l.channel, l.extract, l.chain, \
     l.suppressed";

const LEGACY_LAUNCH_INSERT_SQL: &str = "INSERT INTO launches \
     (id, role, name, identifier, prompt, tools, agent_id, asker, asker_agent_id, \
      asker_launch_id, workspace_name, user_name, channel, extract, chain, chain_id, \
      suppressed, created_at) \
     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, \
      ?17, ?18) \
     ON CONFLICT(id) DO NOTHING";

fn launch_text_or_null(value: Option<String>) -> Value {
    value.map_or(Value::Null, Value::Text)
}

fn launch_insert_values(launch: &LaunchRecord) -> anyhow::Result<Vec<Value>> {
    let id = launch
        .id
        .as_deref()
        .context("a launch record needs a durable id")?;
    let tools = serde_json::to_string(&launch.tools).context("serialize launches.tools")?;
    let asker = launch
        .reply_to
        .as_ref()
        .map(serde_json::to_string)
        .transpose()
        .context("serialize launches.asker")?;
    let asker_agent_id = launch.reply_to.as_ref().map(|asker| asker.agent_id.clone());
    let asker_launch_id = launch
        .reply_to
        .as_ref()
        .and_then(|asker| asker.launch_id.clone());
    let extract = launch
        .extract
        .as_ref()
        .map(crate::extract::Extract::canonical);
    let chain = launch
        .chain
        .as_ref()
        .map(serde_json::to_string)
        .transpose()
        .context("serialize launches.chain")?;
    let chain_id = launch.chain.as_ref().map(|chain| chain.id.clone());
    Ok(vec![
        Value::Text(id.to_string()),
        Value::Text(launch.role.as_str().to_string()),
        Value::Text(launch.name.clone()),
        launch_text_or_null(launch.identifier.clone()),
        Value::Text(launch.prompt.clone()),
        Value::Text(tools),
        Value::Text(launch.agent_id.clone()),
        launch_text_or_null(asker),
        launch_text_or_null(asker_agent_id),
        launch_text_or_null(asker_launch_id),
        Value::Text(launch.workspace_name.clone()),
        Value::Text(launch.user_name.clone()),
        Value::Text(launch.channel.clone()),
        launch_text_or_null(extract),
        launch_text_or_null(chain),
        launch_text_or_null(chain_id),
        Value::Integer(i64::from(launch.suppressed)),
        Value::Text(crate::db::now()),
    ])
}

async fn launch_record_save(conn: &Connection, launch: &LaunchRecord) -> anyhow::Result<()> {
    let id = launch.id.as_deref().unwrap_or("<missing>");
    conn.execute(LEGACY_LAUNCH_INSERT_SQL, launch_insert_values(launch)?)
        .await
        .with_context(|| format!("save launch record {id}"))?;
    Ok(())
}

async fn launch_record_exists(conn: &Connection, id: &str) -> anyhow::Result<bool> {
    Ok(conn
        .query_optional("SELECT 1 FROM launches WHERE id = ?1", params![id], |_| {
            Ok::<(), anyhow::Error>(())
        })
        .await
        .context("check a launch record")?
        .is_some())
}

#[cfg(test)]
async fn launch_record_get(conn: &Connection, id: &str) -> anyhow::Result<Option<LaunchRecord>> {
    let rows = conn
        .query(
            &format!("SELECT {LEGACY_LAUNCH_COLUMNS} FROM launches l WHERE l.id = ?1"),
            params![id],
        )
        .await
        .context("read a launch record")?;
    rows.first().map(decode_launch_record).transpose()
}

#[cfg(test)]
fn decode_launch_record(row: &crate::db::Row) -> anyhow::Result<LaunchRecord> {
    let role_text: String = row.get(1)?;
    let role = role_text
        .parse::<crate::Role>()
        .with_context(|| format!("unknown launch role '{role_text}'"))?;
    let tools_raw: String = row.get(5)?;
    let tools: Vec<String> =
        serde_json::from_str(&tools_raw).context("launches.tools is unreadable")?;
    let asker = row
        .get::<Option<String>>(7)?
        .map(|raw| serde_json::from_str::<LaunchAsker>(&raw))
        .transpose()
        .context("launches.asker is unreadable")?
        .map(Box::new);
    let extract = crate::extract::Extract::from_stored(row.get::<Option<String>>(11)?)?;
    let chain = row
        .get::<Option<String>>(12)?
        .map(|raw| {
            serde_json::from_str::<LaunchChain>(&raw).context("launches.chain is unreadable")
        })
        .transpose()?
        .map(Box::new);
    Ok(LaunchRecord {
        id: Some(row.get(0)?),
        role,
        name: row.get(2)?,
        identifier: row.get(3)?,
        prompt: row.get(4)?,
        tools,
        agent_id: row.get(6)?,
        reply_to: asker,
        chain,
        extract,
        workspace_name: row.get(8)?,
        user_name: row.get(9)?,
        channel: row.get(10)?,
        suppressed: row.get::<i64>(13)? != 0,
    })
}

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct LegacyLaunch {
    role: crate::Role,
    name: String,
    identifier: Option<String>,
    prompt: String,
    tools: Vec<String>,
    agent_id: String,
    reply_to: Option<Box<LegacyAsker>>,
    chain: Option<Box<LaunchChain>>,
    extract: Option<crate::extract::Extract>,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct LegacyAsker {
    launch: Box<LegacyLaunch>,
    workspace: String,
}

struct LegacyCarrier<'a> {
    id: String,
    agent_id: String,
    workspace_name: &'a str,
    user_name: &'a str,
    channel: &'a str,
    fallback_asker: Option<&'a LegacyAsker>,
    fallback_extract: Option<crate::extract::Extract>,
    suppressed: bool,
}

impl LegacyLaunch {
    /// The one legacy-shape → durable-launch conversion: the role snapshot and chain/extract come
    /// from the serialized launch, context and suppression from the carrier, and the asker is
    /// deferred for the final resolution pass instead of being copied into the snapshot.
    fn to_launch(&self, carrier: LegacyCarrier<'_>) -> (LaunchRecord, Option<LegacyAsker>) {
        let asker = self.reply_to.as_deref().or(carrier.fallback_asker).cloned();
        let launch = LaunchRecord {
            id: Some(carrier.id),
            role: self.role,
            name: self.name.clone(),
            identifier: self.identifier.clone(),
            prompt: self.prompt.clone(),
            tools: self.tools.clone(),
            agent_id: carrier.agent_id,
            reply_to: None,
            chain: self.chain.clone(),
            extract: self.extract.clone().or(carrier.fallback_extract),
            workspace_name: carrier.workspace_name.to_string(),
            user_name: carrier.user_name.to_string(),
            channel: carrier.channel.to_string(),
            suppressed: carrier.suppressed,
        };
        (launch, asker)
    }
}

fn migrated_launch(
    id: String,
    role: crate::Role,
    agent_id: String,
    workspace_name: String,
    user_name: String,
    channel: String,
) -> LaunchRecord {
    LaunchRecord {
        id: Some(id),
        role,
        name: String::new(),
        identifier: None,
        prompt: String::new(),
        tools: Vec::new(),
        agent_id,
        reply_to: None,
        chain: None,
        extract: None,
        workspace_name,
        user_name,
        channel,
        suppressed: false,
    }
}

#[derive(Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct LegacyAgentJob {
    content: String,
    workspace_name: String,
    user_name: String,
    channel: String,
    kind: MessageKind,
    role: crate::Role,
    reply_target: Option<String>,
    pending_job_id: Option<String>,
    pause_notice_id: Option<String>,
    originating_workspace: Option<String>,
    custom_role: Option<LegacyLaunch>,
    reply_to_custom: Option<LegacyAsker>,
    #[serde(default, rename = "urgent")]
    _urgent: bool,
    extract: Option<crate::extract::Extract>,
    #[serde(default)]
    suppressed: bool,
}

async fn run_add_launch_records(conn: &Connection) -> anyhow::Result<()> {
    conn.execute_batch(LAUNCHES_TABLE_SQL)
        .await
        .context("create the launches table")?;
    add_column_if_missing(conn, "pending_jobs", "launch_id", "TEXT").await?;
    add_column_if_missing(conn, "pending_jobs", "pinned_launch_id", "TEXT").await?;
    add_column_if_missing(conn, "jobs", "launch_id", "TEXT").await?;
    add_column_if_missing(conn, "session_metadata", "launch_id", "TEXT").await?;
    conn.execute_batch(LAUNCH_REFERENCE_INDEXES_SQL)
        .await
        .context("index the launch-reference columns")?;
    let mut deferred_askers: Vec<(String, LegacyAsker)> = Vec::new();
    let mut links: Vec<CarrierLink> = Vec::new();
    migrate_pending_launch_envelopes(conn, &mut deferred_askers, &mut links).await?;
    let mut job_fallback_launches = HashSet::new();
    migrate_job_launches(
        conn,
        &mut deferred_askers,
        &mut links,
        &mut job_fallback_launches,
    )
    .await?;
    migrate_session_launches(
        conn,
        &mut deferred_askers,
        &mut links,
        &job_fallback_launches,
    )
    .await?;
    resolve_legacy_askers(conn, &deferred_askers).await?;
    apply_carrier_links(conn, &links).await?;
    for (table, column) in [
        ("jobs", "custom_launch"),
        ("jobs", "extract"),
        ("jobs", "suppressed"),
        ("session_metadata", "custom_role"),
        ("session_metadata", "custom_identifier"),
        ("session_metadata", "reply_to"),
        ("session_metadata", "extract"),
    ] {
        drop_column_if_exists(conn, table, column).await?;
    }
    Ok(())
}

enum CarrierLink {
    Pending {
        id: String,
        launch_id: Option<String>,
        pinned_launch_id: Option<String>,
        envelope: String,
        created_at: String,
    },
    Job {
        id: String,
        launch_id: String,
    },
    Session {
        agent_id: String,
        launch_id: String,
    },
}

/// Apply carrier pointer/envelope updates only after every launch row exists and all legacy
/// askers are resolved. A crash before this pass leaves the legacy carriers intact for a clean
/// re-run, so no asker or launch can be lost between steps.
async fn apply_carrier_links(conn: &Connection, links: &[CarrierLink]) -> anyhow::Result<()> {
    for link in links {
        match link {
            CarrierLink::Pending {
                id,
                launch_id,
                pinned_launch_id,
                envelope,
                ..
            } => {
                if let Some(launch_id) = launch_id {
                    conn.execute(
                        "UPDATE pending_jobs SET target_agent_id = '', launch_id = ?1, \
                         pinned_launch_id = NULL, envelope = ?2 \
                         WHERE id = ?3 AND launch_id IS NULL",
                        params![launch_id.as_str(), envelope.as_str(), id.as_str()],
                    )
                    .await
                    .context("point a pending envelope at its launch record")?;
                } else if let Some(pinned) = pinned_launch_id {
                    conn.execute(
                        "UPDATE pending_jobs SET pinned_launch_id = ?1, envelope = ?2 \
                         WHERE id = ?3 AND launch_id IS NULL",
                        params![pinned.as_str(), envelope.as_str(), id.as_str()],
                    )
                    .await
                    .context("pin a queued reply to its branch's launch record")?;
                } else {
                    conn.execute(
                        "UPDATE pending_jobs SET envelope = ?1 WHERE id = ?2 AND launch_id IS NULL",
                        params![envelope.as_str(), id.as_str()],
                    )
                    .await
                    .context("rewrite a pending outbox envelope to the pure outbox shape")?;
                }
            }
            CarrierLink::Job { id, launch_id } => {
                conn.execute(
                    "UPDATE jobs SET launch_id = ?1 WHERE id = ?2 AND launch_id IS NULL",
                    params![launch_id.as_str(), id.as_str()],
                )
                .await
                .context("point a job row at its launch record")?;
            }
            CarrierLink::Session {
                agent_id,
                launch_id,
            } => {
                conn.execute(
                    "UPDATE session_metadata SET launch_id = ?1 \
                     WHERE agent_id = ?2 AND launch_id IS NULL",
                    params![launch_id.as_str(), agent_id.as_str()],
                )
                .await
                .context("point a branch session at its current launch")?;
            }
        }
    }
    Ok(())
}

fn migrated_agent_job(legacy: &LegacyAgentJob, role: crate::Role) -> AgentJob {
    let mut job = AgentJob::new(
        legacy.content.clone(),
        legacy.workspace_name.clone(),
        legacy.user_name.clone(),
        legacy.channel.clone(),
        legacy.kind,
        role,
    );
    job.reply_target.clone_from(&legacy.reply_target);
    job.pending_job_id.clone_from(&legacy.pending_job_id);
    job.pause_notice_id.clone_from(&legacy.pause_notice_id);
    job.originating_workspace
        .clone_from(&legacy.originating_workspace);
    job
}

async fn migrate_pending_launch_envelopes(
    conn: &Connection,
    deferred_askers: &mut Vec<(String, LegacyAsker)>,
    links: &mut Vec<CarrierLink>,
) -> anyhow::Result<()> {
    let rows = conn
        .query(
            "SELECT id, target_agent_id, envelope, created_at FROM pending_jobs \
             WHERE launch_id IS NULL ORDER BY created_at, id",
            (),
        )
        .await
        .context("read pending envelopes for launch backfill")?;
    for row in rows {
        let Ok(id) = row.get::<String>(0) else {
            continue;
        };
        let target = row.get::<String>(1).unwrap_or_default();
        let Ok(raw) = row.get::<String>(2) else {
            continue;
        };
        let created_at = row.get::<String>(3).unwrap_or_default();
        if serde_json::from_str::<AgentJob>(&raw).is_ok() {
            continue;
        }
        let legacy = match serde_json::from_str::<LegacyAgentJob>(&raw) {
            Ok(legacy) => legacy,
            Err(e) => {
                tracing::warn!(
                    pending_job = %id,
                    error = %e,
                    "launch backfill: dropping an unreadable pending envelope",
                );
                // Drop only the unreadable envelope: its job row may still carry a decodable
                // launch snapshot that the next backfill phase must recover.
                conn.execute(
                    "DELETE FROM pending_jobs WHERE id = ?1",
                    params![id.as_str()],
                )
                .await
                .context("drop an unreadable pending envelope")?;
                continue;
            }
        };
        let carries_dispatch = matches!(
            legacy.kind,
            MessageKind::UserMessage
                | MessageKind::AgentMessage
                | MessageKind::GuestMessage
                | MessageKind::RecoveryRetry
        );
        let is_launch = carries_dispatch
            && (legacy.custom_role.is_some()
                || legacy.reply_to_custom.is_some()
                || legacy.extract.is_some()
                || legacy.suppressed);
        let launch_destination = crate::address::is_launch_branch_id(&legacy_launch_agent_id(
            &target,
            legacy.custom_role.as_ref(),
            &legacy,
        ));
        // A queued reply/notice carrying a branch snapshot preserves it; an outbox result to a
        // non-branch target keeps its own target and stays launch-less.
        let branch_reply = !carries_dispatch
            && legacy.custom_role.is_some()
            && launch_destination
            && (crate::address::is_launch_branch_id(&target)
                || matches!(
                    legacy.kind,
                    MessageKind::CustomRoleNotify
                        | MessageKind::ManagerNotify
                        | MessageKind::ImplementResult
                ));
        let (resolved_role, launch_id, pinned_launch_id, launch_own) = if is_launch
            && launch_destination
        {
            match launch_from_legacy_pending(conn, &id, &target, &legacy, deferred_askers).await? {
                Some(launch) => (launch.role, launch.id, None, true),
                None => (legacy.role, None, None, false),
            }
        } else if branch_reply {
            match branch_launch_from_legacy_snapshot(conn, &target, &legacy, deferred_askers)
                .await?
            {
                Some(launch) => (launch.role, None, launch.id, false),
                None => (legacy.role, None, None, false),
            }
        } else {
            (legacy.role, None, None, false)
        };
        let mut job = migrated_agent_job(&legacy, resolved_role);
        job.launch_id = launch_id.clone().or_else(|| pinned_launch_id.clone());
        job.launch_own = launch_own;
        let envelope = serde_json::to_string(&job)?;
        links.push(CarrierLink::Pending {
            id,
            launch_id,
            pinned_launch_id,
            envelope,
            created_at,
        });
    }
    Ok(())
}

/// The destination a legacy launch names: its own snapshot's address, else the carrier target,
/// else the address derived from the job's identity.
fn legacy_launch_agent_id(
    target: &str,
    custom: Option<&LegacyLaunch>,
    legacy: &LegacyAgentJob,
) -> String {
    if let Some(custom) = custom
        && !custom.agent_id.is_empty()
    {
        return custom.agent_id.clone();
    }
    if target.is_empty() {
        target_agent_id(
            None,
            &legacy.user_name,
            legacy.role.as_str(),
            &legacy.workspace_name,
        )
    } else {
        target.to_string()
    }
}

/// Convert a legacy custom-role snapshot on a carrier into the durable launch shape. Only a
/// launch branch is a launch destination; internal pipeline rounds and other addresses get no
/// launch record.
fn legacy_custom_snapshot_launch(
    id: String,
    target: &str,
    legacy: &LegacyAgentJob,
    suppressed: bool,
) -> anyhow::Result<Option<(LaunchRecord, Option<LegacyAsker>)>> {
    let custom = legacy
        .custom_role
        .as_ref()
        .context("a legacy custom-role snapshot is required")?;
    let agent_id = legacy_launch_agent_id(target, Some(custom), legacy);
    if !crate::address::is_launch_branch_id(&agent_id) {
        return Ok(None);
    }
    Ok(Some(custom.to_launch(LegacyCarrier {
        id,
        agent_id,
        workspace_name: &legacy.workspace_name,
        user_name: &legacy.user_name,
        channel: &legacy.channel,
        fallback_asker: legacy.reply_to_custom.as_ref(),
        fallback_extract: legacy.extract.clone(),
        suppressed,
    })))
}

async fn launch_from_legacy_pending(
    conn: &Connection,
    id: &str,
    target: &str,
    legacy: &LegacyAgentJob,
    deferred_askers: &mut Vec<(String, LegacyAsker)>,
) -> anyhow::Result<Option<LaunchRecord>> {
    let (launch, asker) = if legacy.custom_role.is_some() {
        let Some(converted) =
            legacy_custom_snapshot_launch(id.to_string(), target, legacy, legacy.suppressed)?
        else {
            return Ok(None);
        };
        converted
    } else {
        let agent_id = legacy_launch_agent_id(target, None, legacy);
        if !crate::address::is_launch_branch_id(&agent_id) {
            return Ok(None);
        }
        let mut launch = migrated_launch(
            id.to_string(),
            legacy.role,
            agent_id,
            legacy.workspace_name.clone(),
            legacy.user_name.clone(),
            legacy.channel.clone(),
        );
        launch.extract.clone_from(&legacy.extract);
        launch.suppressed = legacy.suppressed;
        (launch, legacy.reply_to_custom.clone())
    };
    if let Some(asker) = asker {
        deferred_askers.push((id.to_string(), asker));
    }
    launch_record_save(conn, &launch).await?;
    Ok(Some(launch))
}

async fn find_snapshot_launch(
    conn: &Connection,
    inner: &LegacyLaunch,
    agent_id: &str,
) -> anyhow::Result<Option<String>> {
    let tools =
        serde_json::to_string(&inner.tools).context("serialize a legacy snapshot's tools")?;
    conn.query_optional(
        "SELECT id FROM launches WHERE agent_id = ?1 AND role = ?2 AND name = ?3 \
         AND COALESCE(identifier, '') = ?4 AND prompt = ?5 AND tools = ?6 \
         ORDER BY created_at DESC, rowid DESC LIMIT 1",
        params![
            agent_id,
            inner.role.as_str(),
            inner.name.as_str(),
            inner.identifier.as_deref().unwrap_or(""),
            inner.prompt.as_str(),
            tools.as_str(),
        ],
        |row| row.get::<String>(0),
    )
    .await
    .context("find a migrated launch snapshot")
}

/// A queued reply/notice targeting a branch carries the branch's legacy launch snapshot; preserve
/// it as the branch's launch record (or reuse the exact snapshot already migrated) and pin the
/// envelope to it, so envelope > job > session precedence still holds and the reply stays pinned.
async fn branch_launch_from_legacy_snapshot(
    conn: &Connection,
    target: &str,
    legacy: &LegacyAgentJob,
    deferred_askers: &mut Vec<(String, LegacyAsker)>,
) -> anyhow::Result<Option<LaunchRecord>> {
    let custom = legacy
        .custom_role
        .as_ref()
        .context("a branch reply carries a legacy launch snapshot")?;
    let agent_id = legacy_launch_agent_id(target, Some(custom), legacy);
    if !crate::address::is_launch_branch_id(&agent_id) {
        return Ok(None);
    }
    let existing = find_snapshot_launch(conn, custom, &agent_id).await?;
    let existed = existing.is_some();
    let launch_id = existing.unwrap_or_else(|| format!("migrated_{}", crate::generate_id()));
    let Some((launch, asker)) =
        legacy_custom_snapshot_launch(launch_id.clone(), target, legacy, legacy.suppressed)?
    else {
        return Ok(None);
    };
    if !existed {
        launch_record_save(conn, &launch).await?;
    }
    if let Some(asker) = asker {
        deferred_askers.push((launch_id, asker));
    }
    Ok(Some(launch))
}

async fn map_legacy_asker(conn: &Connection, legacy: &LegacyAsker) -> anyhow::Result<LaunchAsker> {
    let inner: &LegacyLaunch = &legacy.launch;
    let launch_id = find_snapshot_launch(conn, inner, &inner.agent_id).await?;
    Ok(LaunchAsker {
        launch_id,
        agent_id: inner.agent_id.clone(),
        role: inner.role,
        name: inner.name.clone(),
        identifier: inner.identifier.clone(),
        workspace: legacy.workspace.clone(),
    })
}

/// Resolve every deferred legacy asker after all launch carriers have been backfilled, so an
/// asker sees launches inserted from envelopes, jobs and sessions alike. The first carrier to set
/// a launch's asker wins, preserving envelope > job > session precedence.
async fn resolve_legacy_askers(
    conn: &Connection,
    deferred: &[(String, LegacyAsker)],
) -> anyhow::Result<()> {
    for (launch_id, legacy) in deferred {
        let asker = map_legacy_asker(conn, legacy).await?;
        let raw = serde_json::to_string(&asker).context("serialize a migrated asker")?;
        conn.execute(
            "UPDATE launches SET asker = ?1, asker_agent_id = ?2, asker_launch_id = ?3 \
             WHERE id = ?4 AND asker IS NULL",
            params![
                raw.as_str(),
                asker.agent_id.as_str(),
                asker.launch_id.as_deref(),
                launch_id.as_str(),
            ],
        )
        .await
        .context("apply a migrated launch asker")?;
    }
    Ok(())
}

enum LiveCustomRole {
    Missing,
    Corrupt,
    Found { prompt: String, tools: Vec<String> },
}

async fn live_custom_role(conn: &Connection, name: &str) -> anyhow::Result<LiveCustomRole> {
    let raw = conn
        .query_optional(
            "SELECT prompt, tools FROM custom_roles WHERE name = ?1",
            params![name],
            |row| Ok::<_, anyhow::Error>((row.get::<String>(0)?, row.get::<String>(1)?)),
        )
        .await
        .context("read a live custom role for launch reconstruction")?;
    match raw {
        None => Ok(LiveCustomRole::Missing),
        Some((prompt, tools)) => match serde_json::from_str::<Vec<String>>(&tools) {
            Ok(tools) => Ok(LiveCustomRole::Found { prompt, tools }),
            Err(e) => {
                tracing::warn!(
                    role = %name,
                    error = %e,
                    "launch backfill: live custom role has unreadable tools — skipping reconstruction",
                );
                Ok(LiveCustomRole::Corrupt)
            }
        },
    }
}

async fn column_or_null(
    conn: &Connection,
    table: &str,
    column: &'static str,
) -> anyhow::Result<&'static str> {
    if column_exists(conn, table, column).await? {
        Ok(column)
    } else {
        Ok("NULL")
    }
}

struct JobBackfill {
    id: String,
    kind: String,
    workspace_name: String,
    user_name: String,
    channel: String,
    role: crate::Role,
    custom_launch: Option<String>,
    extract: Option<crate::extract::Extract>,
    target: Option<String>,
    suppressed: bool,
    conversation: Option<String>,
}

impl JobBackfill {
    fn snapshot_launch(
        &self,
        deferred_askers: &mut Vec<(String, LegacyAsker)>,
        existing: bool,
    ) -> Option<LaunchRecord> {
        let raw = self.custom_launch.as_deref()?;
        let legacy = match serde_json::from_str::<LegacyLaunch>(raw) {
            Ok(legacy) => legacy,
            Err(e) => {
                tracing::warn!(
                    job = %self.id,
                    error = %e,
                    "launch backfill: unreadable jobs.custom_launch — falling through to the job row",
                );
                return None;
            }
        };
        let agent_id = if legacy.agent_id.is_empty() {
            self.target
                .clone()
                .or_else(|| self.conversation.clone())
                .unwrap_or_else(|| self.derived_agent_id())
        } else {
            legacy.agent_id.clone()
        };
        if !crate::address::is_launch_branch_id(&agent_id) {
            return None;
        }
        if let Some(asker) = legacy.reply_to.as_deref() {
            deferred_askers.push((self.id.clone(), asker.clone()));
        }
        if existing {
            return None;
        }
        let (launch, _) = legacy.to_launch(LegacyCarrier {
            id: self.id.clone(),
            agent_id,
            workspace_name: &self.workspace_name,
            user_name: &self.user_name,
            channel: &self.channel,
            fallback_asker: None,
            fallback_extract: self.extract.clone(),
            suppressed: self.suppressed,
        });
        Some(launch)
    }

    async fn extract_fallback_launch(
        &self,
        conn: &Connection,
    ) -> anyhow::Result<Option<LaunchRecord>> {
        if self.kind != TURN_KIND || (self.extract.is_none() && !self.suppressed) {
            return Ok(None);
        }
        let agent_id = self
            .conversation
            .clone()
            .or_else(|| self.target.clone())
            .unwrap_or_else(|| self.derived_agent_id());
        if !crate::address::is_launch_branch_id(&agent_id) {
            return Ok(None);
        }
        let mut launch = migrated_launch(
            self.id.clone(),
            self.role,
            agent_id.clone(),
            self.workspace_name.clone(),
            self.user_name.clone(),
            self.channel.clone(),
        );
        if let Some(address) = crate::address::AgentAddress::parse(&agent_id) {
            if let Some(name) = address.custom_role_name() {
                launch.role = crate::Role::Custom;
                launch.name = name.to_string();
                launch.identifier = address.branch_identifier().map(str::to_string);
                match live_custom_role(conn, name).await? {
                    LiveCustomRole::Found { prompt, tools } => {
                        launch.prompt = prompt;
                        launch.tools = tools;
                    }
                    LiveCustomRole::Missing => {}
                    LiveCustomRole::Corrupt => return Ok(None),
                }
            } else if let Some(branch) = address.branch_identifier() {
                launch.role = crate::Role::Worker;
                launch.identifier = Some(branch.to_string());
            }
        }
        launch.extract.clone_from(&self.extract);
        launch.suppressed = self.suppressed;
        Ok(Some(launch))
    }

    fn derived_agent_id(&self) -> String {
        target_agent_id(
            None,
            &self.user_name,
            self.role.as_str(),
            &self.workspace_name,
        )
    }
}

async fn migrate_job_launches(
    conn: &Connection,
    deferred_askers: &mut Vec<(String, LegacyAsker)>,
    links: &mut Vec<CarrierLink>,
    job_fallback_launches: &mut HashSet<String>,
) -> anyhow::Result<()> {
    let custom_col = if column_exists(conn, "jobs", "custom_launch").await? {
        "custom_launch"
    } else {
        "NULL"
    };
    let extract_col = if column_exists(conn, "jobs", "extract").await? {
        "extract"
    } else {
        "NULL"
    };
    let suppressed_col = if column_exists(conn, "jobs", "suppressed").await? {
        "suppressed"
    } else {
        "0"
    };
    let rows = conn
        .query(
            &format!(
                "SELECT id, kind, workspace_name, user_name, channel, role, {custom_col}, \
                 {extract_col}, target_agent_id, {suppressed_col}, conversation_agent_id \
                 FROM jobs WHERE launch_id IS NULL ORDER BY created_at, id"
            ),
            (),
        )
        .await
        .context("read job rows for launch backfill")?;
    for row in rows {
        let Ok(id) = row.get::<String>(0) else {
            continue;
        };
        let kind = row.get::<String>(1).unwrap_or_default();
        // Phase jobs, analyze/research rounds and maintenance rows are internal work, not launches:
        // they get no launch record even when the legacy row carried the caller's snapshot.
        if kind != TURN_KIND && kind != CHAIN_KIND {
            continue;
        }
        let Ok(role) = row
            .get::<String>(5)
            .unwrap_or_default()
            .parse::<crate::Role>()
        else {
            continue;
        };
        let job = JobBackfill {
            id,
            kind,
            workspace_name: row.get::<String>(2).unwrap_or_default(),
            user_name: row.get::<String>(3).unwrap_or_default(),
            channel: row.get::<String>(4).unwrap_or_default(),
            role,
            custom_launch: row.get::<Option<String>>(6).unwrap_or(None),
            extract: row
                .get::<Option<String>>(7)
                .unwrap_or(None)
                .and_then(|raw| serde_json::from_str::<crate::extract::Extract>(&raw).ok()),
            target: row.get::<Option<String>>(8).unwrap_or(None),
            suppressed: row.get::<Option<i64>>(9).unwrap_or(None).unwrap_or(0) != 0,
            conversation: row.get::<Option<String>>(10).unwrap_or(None),
        };
        let existing = launch_record_exists(conn, &job.id).await?;
        // The job snapshot's asker may still fill an envelope launch's missing asker; only a new
        // record is saved, so the envelope snapshot itself stays authoritative.
        let mut created = job.snapshot_launch(deferred_askers, existing);
        if created.is_none()
            && !existing
            && let Some(launch) = job.extract_fallback_launch(conn).await?
        {
            job_fallback_launches.insert(job.id.clone());
            created = Some(launch);
        }
        if let Some(launch) = created {
            launch_record_save(conn, &launch).await?;
            links.push(CarrierLink::Job {
                id: job.id.clone(),
                launch_id: job.id,
            });
        } else if existing {
            links.push(CarrierLink::Job {
                id: job.id.clone(),
                launch_id: job.id,
            });
        }
    }
    Ok(())
}

/// The carrier-precedence ordering key for one branch-launch candidate: a pending-carried launch
/// first, then a job-carried one, then the newest carrier timestamp and deterministic rowid among
/// the same carrier class. A launch's job row never outranks its own pending envelope, so one
/// pending launch does not beat a newer pending launch merely because it also has a job row.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct BranchLaunchRank {
    carrier: u8,
    at: String,
    rowid: i64,
}

/// Pick a branch session's launch record by carrier precedence: one carried by a pending envelope
/// (including a branch reply's preserved snapshot), then one from a job-row snapshot, then the
/// newest remaining record. Only the launch's own carrier counts — another row merely referencing
/// the launch by `launch_id` does not outrank it.
async fn find_branch_launch(
    conn: &Connection,
    pending_carried: &HashMap<String, String>,
    agent_id: &str,
    role: crate::Role,
    name: &str,
    identifier: &str,
) -> anyhow::Result<Option<String>> {
    let rows = conn
        .query(
            "SELECT l.id, \
                    COALESCE( \
                        (SELECT MAX(p.created_at) FROM pending_jobs p \
                         WHERE p.id = l.id OR p.launch_id = l.id), \
                        (SELECT MAX(p.created_at) FROM pending_jobs p \
                         WHERE p.pinned_launch_id = l.id)), \
                    (SELECT MAX(j.created_at) FROM jobs j WHERE j.id = l.id), \
                    l.created_at, l.rowid \
             FROM launches l \
             WHERE l.agent_id = ?1 AND l.role = ?2 AND l.name = ?3 \
             AND COALESCE(l.identifier, '') = ?4 ORDER BY l.id",
            params![agent_id, role.as_str(), name, identifier],
        )
        .await
        .context("find a branch session's launch")?;
    let mut best: Option<(BranchLaunchRank, String)> = None;
    for row in rows {
        let id = row.get::<String>(0)?;
        let own_pending_at = row.get::<Option<String>>(1)?;
        let own_job_at = row.get::<Option<String>>(2)?;
        let created_at = row.get::<String>(3)?;
        let rowid = row.get::<i64>(4)?;
        let pending_at = own_pending_at.or_else(|| pending_carried.get(&id).cloned());
        let (carrier, at) = if let Some(at) = pending_at {
            (2, at)
        } else if let Some(at) = own_job_at {
            (1, at)
        } else {
            (0, created_at)
        };
        let rank = BranchLaunchRank { carrier, at, rowid };
        if best.as_ref().is_none_or(|(best_rank, _)| rank > *best_rank) {
            best = Some((rank, id));
        }
    }
    Ok(best.map(|(_, id)| id))
}

/// A job row whose extract/suppressed carriers made its launch in the migration fallback arm. A
/// pending-carried launch is never such a fallback, even when a same-id job row also exists.
async fn launch_is_job_fallback(conn: &Connection, id: &str) -> anyhow::Result<bool> {
    // The discriminator only exists before the partial-drop loop removes `custom_launch`; after
    // that there is no stored evidence to distinguish a fallback launch from a snapshot one.
    if !column_exists(conn, "jobs", "custom_launch").await? {
        return Ok(false);
    }
    Ok(conn
        .query_optional(
            "SELECT 1 FROM jobs j WHERE j.id = ?1 AND j.kind = ?2 AND j.custom_launch IS NULL \
             AND NOT EXISTS (SELECT 1 FROM pending_jobs p \
                             WHERE p.launch_id = j.id OR p.pinned_launch_id = j.id) LIMIT 1",
            params![id, TURN_KIND],
            |_| Ok::<(), anyhow::Error>(()),
        )
        .await?
        .is_some())
}

#[expect(clippy::too_many_arguments)]
async fn save_session_launch(
    conn: &Connection,
    role: crate::Role,
    name: &str,
    identifier: Option<&str>,
    prompt: &str,
    tools: &[String],
    agent_id: &str,
    workspace_name: &str,
    user_name: &str,
    channel: &str,
    extract: Option<crate::extract::Extract>,
) -> anyhow::Result<String> {
    let new_id = format!("migrated_{}", crate::generate_id());
    let mut launch = migrated_launch(
        new_id.clone(),
        role,
        agent_id.to_string(),
        workspace_name.to_string(),
        user_name.to_string(),
        channel.to_string(),
    );
    launch.name = name.to_string();
    launch.identifier = identifier.map(str::to_string);
    launch.prompt = prompt.to_string();
    launch.tools = tools.to_vec();
    launch.extract = extract;
    launch_record_save(conn, &launch).await?;
    Ok(new_id)
}

/// Find or reconstruct the launch a legacy branch session points at. Returns `(id, use_asker)`;
/// the session asker is used only for a launch whose own carriers left none (a session-reconstructed
/// launch or the job-row extract/suppressed fallback), never for a pending-carried launch.
#[expect(clippy::too_many_arguments)]
async fn session_branch_launch(
    conn: &Connection,
    pending_carried: &HashMap<String, String>,
    job_fallback_launches: &HashSet<String>,
    agent_id: &str,
    role: crate::Role,
    name: &str,
    identifier: Option<&str>,
    workspace_name: &str,
    user_name: &str,
    channel: &str,
    extract: Option<crate::extract::Extract>,
) -> anyhow::Result<Option<(String, bool)>> {
    if let Some(id) = find_branch_launch(
        conn,
        pending_carried,
        agent_id,
        role,
        name,
        identifier.unwrap_or(""),
    )
    .await?
    {
        let session_asker = job_fallback_launches.contains(&id)
            || (!pending_carried.contains_key(&id) && launch_is_job_fallback(conn, &id).await?);
        return Ok(Some((id, session_asker)));
    }
    let (prompt, tools) = if role == crate::Role::Custom {
        match live_custom_role(conn, name).await? {
            LiveCustomRole::Found { prompt, tools } => (prompt, tools),
            LiveCustomRole::Missing => (String::new(), Vec::new()),
            LiveCustomRole::Corrupt => {
                tracing::warn!(
                    role = %name,
                    "launch backfill: live custom role has unreadable tools — dropping its reconstructed session launch",
                );
                return Ok(None);
            }
        }
    } else {
        (String::new(), Vec::new())
    };
    let id = save_session_launch(
        conn,
        role,
        name,
        identifier,
        &prompt,
        &tools,
        agent_id,
        workspace_name,
        user_name,
        channel,
        extract,
    )
    .await?;
    Ok(Some((id, true)))
}

fn record_pending_carrier_pair(
    own: &mut HashMap<String, String>,
    pinned: &mut HashMap<String, String>,
    launch_id: Option<&str>,
    pinned_launch_id: Option<&str>,
    created_at: &str,
) {
    if let Some(id) = launch_id {
        record_pending_carrier(own, id, created_at);
    } else if let Some(id) = pinned_launch_id {
        record_pending_carrier(pinned, id, created_at);
    }
}

fn record_pending_carrier(map: &mut HashMap<String, String>, id: &str, created_at: &str) {
    match map.entry(id.to_string()) {
        std::collections::hash_map::Entry::Occupied(mut entry) => {
            if created_at > entry.get().as_str() {
                *entry.get_mut() = created_at.to_string();
            }
        }
        std::collections::hash_map::Entry::Vacant(entry) => {
            entry.insert(created_at.to_string());
        }
    }
}

/// The pending-carried launches of this migration run, keyed by launch id with their pending
/// envelope timestamp; a branch reply's preserved snapshot counts from the start, but only when
/// the launch has no pending carrier of its own. Rows already rewritten by an interrupted run are
/// read from the store too, so a re-run keeps their pending precedence.
async fn pending_carried_launches(
    conn: &Connection,
    links: &[CarrierLink],
) -> anyhow::Result<HashMap<String, String>> {
    let mut own = HashMap::new();
    let mut pinned = HashMap::new();
    let rows = conn
        .query(
            "SELECT launch_id, pinned_launch_id, created_at FROM pending_jobs \
             WHERE launch_id IS NOT NULL OR pinned_launch_id IS NOT NULL",
            (),
        )
        .await
        .context("read applied pending launch carriers")?;
    for row in &rows {
        let created_at = row.get::<String>(2).unwrap_or_default();
        let launch_id = row.get::<Option<String>>(0)?;
        let pinned_launch_id = row.get::<Option<String>>(1)?;
        record_pending_carrier_pair(
            &mut own,
            &mut pinned,
            launch_id.as_deref(),
            pinned_launch_id.as_deref(),
            &created_at,
        );
    }
    for link in links {
        let CarrierLink::Pending {
            launch_id,
            pinned_launch_id,
            created_at,
            ..
        } = link
        else {
            continue;
        };
        record_pending_carrier_pair(
            &mut own,
            &mut pinned,
            launch_id.as_deref(),
            pinned_launch_id.as_deref(),
            created_at,
        );
    }
    for (id, at) in pinned {
        own.entry(id).or_insert(at);
    }
    Ok(own)
}

async fn migrate_session_launches(
    conn: &Connection,
    deferred_askers: &mut Vec<(String, LegacyAsker)>,
    links: &mut Vec<CarrierLink>,
    job_fallback_launches: &HashSet<String>,
) -> anyhow::Result<()> {
    let custom_col = column_or_null(conn, "session_metadata", "custom_role").await?;
    let identifier_col = column_or_null(conn, "session_metadata", "custom_identifier").await?;
    let reply_col = column_or_null(conn, "session_metadata", "reply_to").await?;
    let extract_col = column_or_null(conn, "session_metadata", "extract").await?;
    let pending_carried = pending_carried_launches(conn, links).await?;
    let rows = conn
        .query(
            &format!(
                "SELECT agent_id, channel, user_name, workspace_name, {custom_col}, \
                 {identifier_col}, {reply_col}, {extract_col} \
                 FROM session_metadata WHERE launch_id IS NULL ORDER BY agent_id"
            ),
            (),
        )
        .await
        .context("read session metadata for launch backfill")?;
    for row in rows {
        let Ok(agent_id) = row.get::<String>(0) else {
            continue;
        };
        let channel = row
            .get::<Option<String>>(1)
            .ok()
            .flatten()
            .unwrap_or_default();
        let user_name = row
            .get::<Option<String>>(2)
            .ok()
            .flatten()
            .unwrap_or_default();
        let workspace_name = row
            .get::<Option<String>>(3)
            .ok()
            .flatten()
            .unwrap_or_default();
        let parsed_address = crate::address::AgentAddress::parse(&agent_id);
        if !crate::address::is_launch_branch_id(&agent_id) {
            // Only a launch branch is a launch destination; internal pipeline stages and other
            // conversations are not launches and get no record.
            continue;
        }
        let custom_role = row.get::<Option<String>>(4).ok().flatten().or_else(|| {
            parsed_address
                .as_ref()
                .and_then(|address| address.custom_role_name())
                .map(str::to_string)
        });
        let identifier = row.get::<Option<String>>(5).ok().flatten().or_else(|| {
            parsed_address
                .as_ref()
                .and_then(|address| address.branch_identifier())
                .map(str::to_string)
        });
        let legacy_reply = row
            .get::<Option<String>>(6)
            .ok()
            .flatten()
            .and_then(|raw| serde_json::from_str::<LegacyAsker>(&raw).ok());
        let extract = row
            .get::<Option<String>>(7)
            .ok()
            .flatten()
            .and_then(|raw| serde_json::from_str::<crate::extract::Extract>(&raw).ok());
        let branch = if let Some(name) = custom_role {
            Some((crate::Role::Custom, name, identifier))
        } else {
            identifier.map(|branch| (crate::Role::Worker, String::new(), Some(branch)))
        };
        let Some((role, name, identifier)) = branch else {
            continue;
        };
        let Some((launch_id, session_asker)) = session_branch_launch(
            conn,
            &pending_carried,
            job_fallback_launches,
            &agent_id,
            role,
            &name,
            identifier.as_deref(),
            &workspace_name,
            &user_name,
            &channel,
            extract,
        )
        .await?
        else {
            continue;
        };
        if session_asker && let Some(asker) = &legacy_reply {
            deferred_askers.push((launch_id.clone(), (*asker).clone()));
        }
        links.push(CarrierLink::Session {
            agent_id,
            launch_id,
        });
    }
    Ok(())
}

/// Entry `124`: account grants and custom-role grants share one shape — a bare legacy script name
/// becomes its canonical `custom:<script>` entry.
fn unify_account_grants(conn: &Connection) -> BoxFuture<'_, anyhow::Result<()>> {
    Box::pin(run_unify_account_grants(conn))
}

async fn run_unify_account_grants(conn: &Connection) -> anyhow::Result<()> {
    let rows = conn
        .query("SELECT name, granted_tools FROM users", ())
        .await
        .context("read users.granted_tools")?;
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
        let mut migrated: Vec<String> = Vec::with_capacity(entries.len());
        let mut changed = false;
        for entry in entries {
            let canonical = canonical_account_grant(&entry);
            if canonical != entry {
                changed = true;
            }
            if migrated.contains(&canonical) {
                changed = true;
            } else {
                migrated.push(canonical);
            }
        }
        if !changed {
            continue;
        }
        let encoded = serde_json::to_string(&migrated).expect("a string list serializes");
        conn.execute(
            "UPDATE users SET granted_tools = ?1 WHERE name = ?2",
            crate::db::params![encoded.as_str(), name.as_str()],
        )
        .await
        .with_context(|| format!("rewrite users.granted_tools for {name}"))?;
    }
    Ok(())
}

/// The built-in tool names when entry 124 was written. Pinned here so a later tool rename or
/// removal never changes how an old store migrates.
const ENTRY_124_BUILTIN_TOOLS: &[&str] = &[
    "automations",
    "agents",
    "shell",
    "edit",
    "search",
    "stray_processes",
    "sleep",
    "image_gen",
    "video_gen",
    "hyperframes",
    "photocraft",
    "files",
    "custom",
    "computer",
    "show_tab",
    "config",
    "users",
    "debug",
    "workspace",
    "say",
    "search_archived_tickets",
    "read",
    "chrome",
    "reference",
    "web_search",
    "create_ticket",
    "update_ticket",
    "list_tickets",
    "get_ticket",
    "add_comment",
    "mcp",
];

/// A bare legacy script grant becomes `custom:<script>`; built-in tool names, entries with kinds,
/// scripts and connections are already canonical and left as they are.
fn canonical_account_grant(entry: &str) -> String {
    let bare = !entry.contains(':');
    let script_shape = !entry.is_empty() && !entry.starts_with('.') && !entry.contains(['/', '\\']);
    if bare && script_shape && !ENTRY_124_BUILTIN_TOOLS.contains(&entry) {
        crate::tools::grants::script_entry(entry)
    } else {
        entry.to_string()
    }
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
    let kind_taking = matches!(base, "send" | "analyze")
        || crate::tools::grants::kinds_of(crate::tools::grants::Holder::Role, base).is_some();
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

    /// The core catalog up to (but excluding) `id`, for tests of entries whose tables or columns a
    /// later entry replaces.
    fn catalog_before(id: u32) -> Vec<Migration> {
        MIGRATIONS
            .iter()
            .copied()
            .filter(|migration| migration.id.parse::<u32>().is_ok_and(|entry| entry < id))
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
            "messages",
            &[
                "id",
                "parent",
                "step",
                "addressee",
                "sender",
                "text",
                "workspace",
                "account",
                "channel",
                "is_request",
                "work",
                "inbound_id",
                "status",
                "answer",
                "reason",
                "retry_count",
                "resumed",
                "created_at",
                "updated_at",
                "finished_at",
                "reply_to",
                "channel_refs",
                "failure_class",
                "failure_attempts",
                "failure_error",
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
                "daily_time",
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
        ("config_kv", &["key", "value"]),
        (
            "config_model_routing",
            &[
                "model",
                "provider_order",
                "manager_provider_order",
                "worker_provider_order",
            ],
        ),
        (
            "conversations",
            &[
                "id",
                "kind",
                "role",
                "name",
                "workspace",
                "scope",
                "account",
                "ticket",
                "activity_at",
            ],
        ),
        ("custom_roles", &["name", "prompt", "tools", "behavior"]),
        ("guest_reports", &["user_name", "day", "digest"]),
        (
            "inbound_messages",
            &["id", "channel", "payload", "created_at"],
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
            "media_objects",
            &["id", "path", "kind", "name", "mime", "size", "created_at"],
        ),
        ("schema_migrations", &["id", "applied_at"]),
        (
            "session_metadata",
            &[
                "agent_id",
                "last_activity",
                "active_models",
                "token_length",
                "message_count",
                "context_block_len",
                "user_activity",
                "provider",
                "provider_model",
                "context_version",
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
                "message_id",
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
                "delivered_at",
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
        ("peer_attempts", &["peer", "last_at"]),
        ("peer_forget_cleanup", &["fingerprint", "cleanup"]),
        (
            "peer_outgoing",
            &[
                "id",
                "text",
                "envelope_id",
                "state",
                "created_at",
                "settled_at",
                "attachments",
                "peer",
            ],
        ),
        (
            "peer_outcomes",
            &["peer", "wire_id", "reference", "reason", "created_at"],
        ),
        ("peer_storage", &["key", "value"]),
        (
            "peers",
            &[
                "fingerprint",
                "name",
                "description",
                "messaging",
                "created_at",
                "updated_at",
            ],
        ),
        (
            "user_channels",
            &["user_name", "channel", "identifier", "reply_target"],
        ),
        ("users", &["name", "granted_tools", "memory_inventory_day"]),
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
                "context_collected_at",
                "context_collected_commit",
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
        "idx_sessions_message_id",
        "conversations_named",
        "conversations_branch_names",
        "idx_conversations_kind",
        "idx_messages_addressee_status_id",
        "idx_messages_parent",
        "idx_messages_reply_to",
        "idx_messages_inbound",
        "idx_messages_status_finished",
        "idx_messages_addressee_created",
        "idx_messages_sender_created",
        "workspace_contexts_null_role",
        "idx_tickets_title_fts",
        "idx_tickets_board_active",
        "idx_ticket_chronicle_ws_id",
        "idx_ticket_chronicle_dedup",
        "idx_automations_due",
        "idx_tickets_workspace_phase",
        "idx_media_objects_path",
        "idx_conversations_account_workspace",
        "idx_messages_account_workspace",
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
                "100", "102", "103", "104", "106", "107", "108", "109", "110", "111", "115", "116",
                "117", "118", "119", "120", "121", "122", "123", "124", "125", "126", "127", "128",
                "129", "130", "131", "24", "79", "80", "81", "82", "83", "85", "87", "88", "89",
                "91", "92", "93", "94", "95", "96", "97", "98", "99"
            ]
            .map(String::from),
            "fresh core applies the baseline and every upgrade entry exactly, with the retired \
             transcription seed absent"
        );
        let rows = config_kv_rows(&conn).await;
        for (key, model) in [
            (
                crate::config::CONFIG_KEY_IMAGE_GEN_MODEL,
                crate::config::DEFAULT_IMAGE_GEN_MODEL,
            ),
            (
                crate::config::CONFIG_KEY_VIDEO_MODEL,
                crate::config::DEFAULT_VIDEO_MODEL,
            ),
        ] {
            assert!(
                rows.iter().any(|(k, v)| k == key && v == model),
                "a fresh store carries the global media model `{key}`"
            );
        }
        assert!(
            rows.iter()
                .all(|(key, _)| key != RETIRED_IMAGE_GEN_MODELS_KEY
                    && key != RETIRED_VIDEO_MODELS_KEY),
            "a fresh store carries no retired media model list"
        );
    }

    /// Entry `107`: the session-pin rows (NULL job_id) are deleted, a job-bound roster row
    /// survives, the pin-only partial index is dropped, and a re-run is a no-op.
    #[tokio::test]
    async fn entry_107_deletes_session_pin_rows_and_their_index() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = crate::db::open_with_schema(
            &crate::db::store_db_path(&tmp.path().join("pins"), crate::db::CONSOLIDATED_DB_NAME),
            "",
        )
        .await
        .expect("open core");
        let before_107: Vec<Migration> = MIGRATIONS
            .iter()
            .copied()
            .filter(|migration| migration.id.parse::<u32>().is_ok_and(|id| id < 107))
            .collect();
        run_catalog(&conn, TargetDb::Core, &before_107)
            .await
            .expect("seed the pre-107 catalog");
        // The baseline no longer declares the pin index; recreate it as a shipped store has it.
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_agents_anchor ON agents(agent_id) WHERE job_id IS NULL",
            (),
        )
        .await
        .expect("seed the pin index");
        let now = crate::db::now();
        conn.execute(
            "INSERT INTO jobs (id, kind, status, workspace_name, role, created_at, updated_at) \
             VALUES ('pin_job', 'turn', 'done', 'ws', 'engineer', ?1, ?1)",
            params![now.as_str()],
        )
        .await
        .expect("seed the job");
        for (job_id, agent_id, kind) in [
            (None, "ticket_ws-0_engineer", "engineer"),
            (None, "ticket_ws-0_sanitation", "sanitation"),
            (Some("pin_job"), "ticket_ws-0_engineer~custom", "engineer"),
        ] {
            conn.execute(
                "INSERT INTO agents (job_id, agent_id, kind, status, task) \
                 VALUES (?1, ?2, ?3, 'launched', '')",
                params![job_id, agent_id, kind],
            )
            .await
            .expect("seed a roster row");
        }

        run_catalog(&conn, TargetDb::Core, &catalog_before(119))
            .await
            .expect("apply entry 107");

        let pins = conn
            .query("SELECT COUNT(*) FROM agents WHERE job_id IS NULL", ())
            .await
            .unwrap()[0]
            .get::<i64>(0)
            .unwrap();
        assert_eq!(pins, 0, "every session-pin row is gone");
        let bound = conn
            .query("SELECT agent_id FROM agents WHERE job_id = 'pin_job'", ())
            .await
            .unwrap();
        assert_eq!(bound.len(), 1, "a job-bound roster row survives");
        assert!(
            !index_defs(&conn).await.contains_key("idx_agents_anchor"),
            "the pin-only index is dropped"
        );

        conn.execute("DELETE FROM schema_migrations WHERE id = '107'", ())
            .await
            .unwrap();
        conn.execute(
            "INSERT INTO agents (job_id, agent_id, kind, status, task) \
             VALUES (NULL, 'ticket_ws-0_engineer', 'engineer', 'launched', '')",
            (),
        )
        .await
        .unwrap();
        run_catalog(&conn, TargetDb::Core, &catalog_before(119))
            .await
            .expect("a re-run is a no-op");
        let pins = conn
            .query("SELECT COUNT(*) FROM agents WHERE job_id IS NULL", ())
            .await
            .unwrap()[0]
            .get::<i64>(0)
            .unwrap();
        assert_eq!(pins, 0, "a re-run deletes any pin row again");
        assert!(
            !index_defs(&conn).await.contains_key("idx_agents_anchor"),
            "a re-run keeps the index dropped"
        );
    }

    /// Entry `109`: per-slot provider lists are added to the routing row without disturbing the
    /// existing shared list, and a re-run is a no-op.
    #[tokio::test]
    async fn entry_109_adds_slot_provider_orders_and_keeps_existing_rows() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = crate::db::open_with_schema(
            &crate::db::store_db_path(tmp.path(), crate::db::CONSOLIDATED_DB_NAME),
            "",
        )
        .await
        .expect("open core");
        let before_109: Vec<Migration> = MIGRATIONS
            .iter()
            .copied()
            .filter(|migration| migration.id.parse::<u32>().is_ok_and(|id| id < 109))
            .collect();
        let through_109: Vec<Migration> = MIGRATIONS
            .iter()
            .copied()
            .filter(|migration| migration.id.parse::<u32>().is_ok_and(|id| id <= 109))
            .collect();
        run_catalog(&conn, TargetDb::Core, &before_109)
            .await
            .expect("seed the pre-109 catalog");
        conn.execute(
            "INSERT INTO config_model_routing (model, provider_order) \
             VALUES ('vendor/model', 'shared')",
            (),
        )
        .await
        .unwrap();

        run_catalog(&conn, TargetDb::Core, &through_109)
            .await
            .expect("entry 109 applies");
        assert!(
            column_exists(&conn, "config_model_routing", "manager_provider_order")
                .await
                .unwrap()
        );
        assert!(
            column_exists(&conn, "config_model_routing", "worker_provider_order")
                .await
                .unwrap()
        );
        assert_eq!(
            model_routing_orders(&conn).await,
            vec![("vendor/model".to_string(), "shared".to_string())],
            "the existing shared list survives the migration"
        );

        conn.execute("DELETE FROM schema_migrations WHERE id = '109'", ())
            .await
            .unwrap();
        run_catalog(&conn, TargetDb::Core, &through_109)
            .await
            .expect("a re-run is a no-op");
    }

    /// Entry `116`: a chat row's shared list moves into its empty slot columns and is cleared;
    /// existing slot lists stay, media rows (built-in pin, configured media model or shipped
    /// catalogue model) keep their override, an emptied row is deleted, and a re-run is a no-op.
    #[tokio::test]
    async fn entry_116_moves_shared_chat_orders_to_slots_and_keeps_media_rows() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = crate::db::open_with_schema(
            &crate::db::store_db_path(tmp.path(), crate::db::CONSOLIDATED_DB_NAME),
            "",
        )
        .await
        .expect("open core");
        let before_116: Vec<Migration> = MIGRATIONS
            .iter()
            .copied()
            .filter(|migration| migration.id.parse::<u32>().is_ok_and(|id| id < 116))
            .collect();
        run_catalog(&conn, TargetDb::Core, &before_116)
            .await
            .expect("seed the pre-116 catalog");
        conn.execute(
            "UPDATE config_kv SET value = 'acme/image-model' WHERE key = ?1",
            params![crate::config::CONFIG_KEY_IMAGE_GEN_MODEL],
        )
        .await
        .unwrap();
        conn.execute_batch(
            "INSERT INTO config_model_routing \
                 (model, provider_order, manager_provider_order, worker_provider_order) VALUES \
                 ('acme/image-model', 'image-override', NULL, NULL), \
                 ('chat/empty-slots', 'shared-a, shared-b', NULL, NULL), \
                 ('chat/keeps-manager', 'shared', 'manager-only', ' '), \
                 ('chat/blank-shared', ' , ', NULL, NULL), \
                 ('google/gemini-nano-banana-3', 'pin-override', NULL, NULL), \
                 ('qwen/qwen-image-3-pro', 'catalogue-override', NULL, NULL)",
        )
        .await
        .unwrap();

        run_migrations(&conn, TargetDb::Core)
            .await
            .expect("entry 116 applies");

        let rows = routing_rows(&conn).await;
        assert_eq!(
            rows,
            vec![
                (
                    "acme/image-model".to_string(),
                    Some("image-override".to_string()),
                    None,
                    None,
                ),
                (
                    "chat/empty-slots".to_string(),
                    None,
                    Some("shared-a, shared-b".to_string()),
                    Some("shared-a, shared-b".to_string()),
                ),
                (
                    "chat/keeps-manager".to_string(),
                    None,
                    Some("manager-only".to_string()),
                    Some("shared".to_string()),
                ),
                (
                    "google/gemini-nano-banana-3".to_string(),
                    Some("pin-override".to_string()),
                    None,
                    None,
                ),
                (
                    "qwen/qwen-image-3-pro".to_string(),
                    Some("catalogue-override".to_string()),
                    None,
                    None,
                ),
            ],
            "chat rows move the shared list into empty slots and media rows stay untouched"
        );

        conn.execute("DELETE FROM schema_migrations WHERE id = '116'", ())
            .await
            .unwrap();
        run_migrations(&conn, TargetDb::Core)
            .await
            .expect("a re-run is a no-op");
        assert_eq!(routing_rows(&conn).await, rows);
    }

    /// Every routing row's four columns, ordered by model.
    async fn routing_rows(
        conn: &Connection,
    ) -> Vec<(String, Option<String>, Option<String>, Option<String>)> {
        conn.query(
            "SELECT model, provider_order, manager_provider_order, worker_provider_order \
             FROM config_model_routing ORDER BY model",
            (),
        )
        .await
        .expect("read config_model_routing")
        .into_iter()
        .map(|row| {
            (
                row.get(0).expect("model"),
                row.get(1).expect("provider_order"),
                row.get(2).expect("manager_provider_order"),
                row.get(3).expect("worker_provider_order"),
            )
        })
        .collect()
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
    #[expect(clippy::too_many_lines)]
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

        run_catalog(&conn, TargetDb::Core, &catalog_before(119))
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

        let fresh = crate::db::open_with_schema(
            &crate::db::store_db_path(&tmp.path().join("fresh"), crate::db::CONSOLIDATED_DB_NAME),
            "",
        )
        .await
        .expect("fresh store");
        run_catalog(&fresh, TargetDb::Core, &catalog_before(119))
            .await
            .expect("fresh pre-119 store");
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

        run_catalog(&conn, TargetDb::Core, &catalog_before(119))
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
            "INSERT INTO users (name) VALUES ('user'); \
             INSERT INTO workspaces (name, path, created_at, updated_at) \
                 VALUES ('ws', '/tmp/ws', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z'); \
             INSERT INTO chat_history (message_id, user_name, direction, content, workspace, timestamp, broadcast_id) \
                 VALUES ('m', 'user', 'user', 'hi', 'personal:user', '2026-01-01T00:00:00Z', 'b-1'); \
             INSERT INTO custom_roles (name, prompt, tools, behavior, created_at) \
                 VALUES ('r', 'p', '[]', 'continuous', '2026-01-01T00:00:00Z'); \
             INSERT INTO workspace_contexts (workspace_name, role, content, created_at) \
                 VALUES ('ws', 'engineer', 'ctx', '2026-01-01T00:00:00Z');",
        )
        .await
        .expect("seed the write-only column values");
        let assistant = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        conn.execute(
            "INSERT INTO session_metadata (agent_id, last_activity, created_at) \
             VALUES (?1, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')",
            params![assistant.as_str()],
        )
        .await
        .expect("seed a surviving session metadata row");
        conn.execute(
            "INSERT INTO sessions (agent_id, role, content, created_at) \
             VALUES (?1, 'user', 'hi', '2026-01-01T00:00:00Z')",
            params![assistant.as_str()],
        )
        .await
        .expect("seed a session for the surviving metadata row");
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
            if *table == "chat_history" {
                // Entry 120 moves the bubbles into `messages` and drops the table.
                assert!(!table_exists(&conn, table).await.unwrap());
                continue;
            }
            let kept = conn
                .query(&format!("SELECT COUNT(*) FROM {table}"), ())
                .await
                .unwrap()[0]
                .get::<i64>(0)
                .unwrap();
            assert_eq!(kept, 1, "{table} keeps its row");
        }
        let migrated = conn
            .query(
                "SELECT sender, is_request, channel, status FROM messages WHERE text = 'hi'",
                (),
            )
            .await
            .unwrap();
        assert_eq!(
            migrated.len(),
            1,
            "the chat_history bubble moved into messages"
        );
        assert_eq!(migrated[0].get::<String>(0).unwrap(), "user:user");
        assert_eq!(migrated[0].get::<i64>(1).unwrap(), 1);
        assert_eq!(migrated[0].get::<String>(2).unwrap(), "gui");
        assert_eq!(migrated[0].get::<String>(3).unwrap(), "done");

        run_drop_write_only_columns(&conn)
            .await
            .expect("a second run is a no-op");

        let fresh = crate::db::open_consolidated_store(&tmp.path().join("fresh"))
            .await
            .expect("fresh store");
        for table in [
            "session_metadata",
            "custom_roles",
            "workspace_contexts",
            "messages",
        ] {
            assert_eq!(
                column_shapes(&conn, table).await,
                column_shapes(&fresh, table).await,
                "the upgraded {table} shape equals a fresh store's"
            );
        }
    }

    /// Entry `118`: an existing store loses the `editor_tabs` table and the
    /// `users.selected_workspace` column, the user row survives, and a re-run is a no-op.
    #[tokio::test]
    async fn entry_118_drops_editor_tabs_and_selected_workspace() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = v0_10_0_store(
            &crate::db::store_db_path(&tmp.path().join("upgrade"), crate::db::CONSOLIDATED_DB_NAME),
            V0_10_0_CORE_SCHEMA,
            V0_10_0_CORE_IDS,
        )
        .await;
        let now = crate::db::now();
        conn.execute(
            "INSERT INTO workspaces (name, path, created_at, updated_at) \
             VALUES ('ws118', '/tmp/ws118', ?1, ?1)",
            params![now.as_str()],
        )
        .await
        .expect("seed a workspace");
        conn.execute(
            "INSERT INTO users (name, selected_workspace) VALUES ('u118', 'ws118')",
            (),
        )
        .await
        .expect("seed a user carrying the selection");
        conn.execute(
            "INSERT INTO editor_tabs (workspace_name, file_path, tab_order, is_active, is_dirty) \
             VALUES ('ws118', 'src/main.rs', 0, 1, 0)",
            (),
        )
        .await
        .expect("seed an editor tab");
        assert!(table_exists(&conn, "editor_tabs").await.unwrap());
        assert!(
            column_exists(&conn, "users", "selected_workspace")
                .await
                .unwrap()
        );

        run_migrations(&conn, TargetDb::Core)
            .await
            .expect("upgrade the store");

        assert!(
            !table_exists(&conn, "editor_tabs").await.unwrap(),
            "the retired editor-tab table is gone"
        );
        assert!(
            !column_exists(&conn, "users", "selected_workspace")
                .await
                .unwrap(),
            "the retired selection column is gone"
        );
        let kept = conn
            .query("SELECT name FROM users WHERE name = 'u118'", ())
            .await
            .expect("read the user row");
        assert_eq!(kept.len(), 1, "the user row survives its column");

        drop_editor_tabs_and_workspace_selection(&conn)
            .await
            .expect("a second run is a no-op");
        assert!(!table_exists(&conn, "editor_tabs").await.unwrap());
        assert!(
            !column_exists(&conn, "users", "selected_workspace")
                .await
                .unwrap()
        );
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
        let assistant = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        conn.execute(
            "INSERT INTO session_metadata (agent_id, last_activity, image_count) \
             VALUES (?1, ?2, 7)",
            params![assistant.as_str(), crate::db::now()],
        )
        .await
        .expect("seed a session carrying the duplicate count");
        conn.execute(
            "INSERT INTO sessions (agent_id, role, content, created_at) \
             VALUES (?1, 'user', 'hi', '2026-01-01T00:00:00Z')",
            params![assistant.as_str()],
        )
        .await
        .expect("seed a session for the surviving metadata row");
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
            .query("SELECT COUNT(*) FROM session_metadata", ())
            .await
            .expect("read the session row");
        assert_eq!(
            kept[0].get::<i64>(0).unwrap(),
            1,
            "the row survives its column"
        );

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
    /// 16 columns and no index, plus `usage_daily`, and its ledger holds the baseline, `90`, `105`
    /// and `114` only (`101` stays retired).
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
        assert!(
            tables.iter().any(|table| table == "usage_daily"),
            "a fresh logs store declares usage_daily"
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
        let columns = column_shapes(&fresh, "usage_daily").await;
        let mut names: Vec<&str> = columns.keys().map(String::as_str).collect();
        names.sort_unstable();
        assert_eq!(
            names,
            [
                "cached_input_tokens",
                "day",
                "image_count",
                "input_tokens",
                "model",
                "output_tokens",
                "role",
                "user_name",
                "video_seconds",
            ],
            "usage_daily has its exact 9 columns"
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
            ["105", "114", "26", "90"].map(String::from),
            "fresh logs applies the baseline, entries 90, 105 and 114 only"
        );
    }

    /// Entry `114`: an existing logs store gets `usage_daily`, matching a fresh store's shape, and
    /// a re-run leaves its rows untouched.
    #[tokio::test]
    async fn usage_daily_upgrade_matches_a_fresh_logs_store() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = crate::db::open_with_schema(
            &crate::db::store_db_path(&tmp.path().join("upgrade"), crate::db::LOG_DB_NAME),
            "",
        )
        .await
        .expect("open the existing logs store");
        let before_114: Vec<Migration> = MIGRATIONS
            .iter()
            .copied()
            .filter(|migration| migration.id != "114")
            .collect();
        run_catalog(&conn, TargetDb::Logs, &before_114)
            .await
            .expect("seed the pre-114 logs catalog");
        // The current baseline declares the table; a store built before entry 114 lacks it.
        conn.execute_batch("DROP TABLE usage_daily;")
            .await
            .expect("drop the pre-114 table");
        assert!(
            !table_names(&conn).await.iter().any(|t| t == "usage_daily"),
            "the pre-114 store has no usage_daily"
        );

        run_migrations(&conn, TargetDb::Logs)
            .await
            .expect("upgrade the logs store");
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

        conn.execute(
            "INSERT INTO usage_daily (day, model, role, user_name, input_tokens) \
             VALUES ('2026-01-01', 'm', 'assistant', 'owner', 42)",
            (),
        )
        .await
        .expect("seed a usage row");
        conn.execute_batch(USAGE_DAILY_TABLE)
            .await
            .expect("re-run entry 114's DDL");
        let rows = conn
            .query("SELECT COUNT(*) FROM usage_daily", ())
            .await
            .unwrap()[0]
            .get::<i64>(0)
            .unwrap();
        assert_eq!(rows, 1, "re-running the DDL leaves the row untouched");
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

    /// Entry `108` drops the retired model lists and per-user model columns, seeds the two global
    /// model settings to their defaults, keeps an existing global value, and re-runs as a no-op.
    #[tokio::test]
    async fn single_media_models_drops_lists_and_columns_and_seeds_defaults() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = v0_10_0_store(
            &crate::db::store_db_path(&tmp.path().join("upgrade"), crate::db::CONSOLIDATED_DB_NAME),
            V0_10_0_CORE_SCHEMA,
            V0_10_0_CORE_IDS,
        )
        .await;
        conn.execute(
            "INSERT INTO config_kv (key, value) VALUES (?1, 'hand/pick'), (?2, 'hand/clip')",
            params![RETIRED_IMAGE_GEN_MODELS_KEY, RETIRED_VIDEO_MODELS_KEY],
        )
        .await
        .unwrap();
        conn.execute(
            "INSERT INTO users (name, image_gen_model, video_model) VALUES ('alice', 'a/img', 'a/vid')",
            (),
        )
        .await
        .unwrap();

        run_migrations(&conn, TargetDb::Core)
            .await
            .expect("upgrade the store");

        let rows = config_kv_rows(&conn).await;
        assert!(
            rows.iter()
                .all(|(key, _)| key != RETIRED_IMAGE_GEN_MODELS_KEY
                    && key != RETIRED_VIDEO_MODELS_KEY),
            "the retired model lists are dropped"
        );
        for (key, model) in [
            (
                crate::config::CONFIG_KEY_IMAGE_GEN_MODEL,
                crate::config::DEFAULT_IMAGE_GEN_MODEL,
            ),
            (
                crate::config::CONFIG_KEY_VIDEO_MODEL,
                crate::config::DEFAULT_VIDEO_MODEL,
            ),
        ] {
            assert!(
                rows.iter().any(|(k, v)| k == key && v == model),
                "the global media model `{key}` is seeded with its default"
            );
        }
        assert!(
            !column_exists(&conn, "users", "image_gen_model")
                .await
                .unwrap(),
            "the per-user image model column is dropped"
        );
        assert!(
            !column_exists(&conn, "users", "video_model").await.unwrap(),
            "the per-user video model column is dropped"
        );

        conn.execute(
            "UPDATE config_kv SET value = 'acme/pick' WHERE key = ?1",
            params![crate::config::CONFIG_KEY_IMAGE_GEN_MODEL],
        )
        .await
        .unwrap();
        conn.execute(
            "INSERT INTO config_kv (key, value) VALUES (?1, 'old')",
            params![RETIRED_IMAGE_GEN_MODELS_KEY],
        )
        .await
        .unwrap();
        run_single_media_models(&conn)
            .await
            .expect("re-run entry 108");
        let rows = config_kv_rows(&conn).await;
        assert!(
            rows.iter().any(
                |(key, value)| key == crate::config::CONFIG_KEY_IMAGE_GEN_MODEL
                    && value == "acme/pick"
            ),
            "an existing global value is never overwritten"
        );
        assert!(
            rows.iter()
                .all(|(key, _)| key != RETIRED_IMAGE_GEN_MODELS_KEY),
            "a re-added list key is dropped again"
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
        crate::tools::grants::parse(crate::tools::grants::Holder::Role, &tools)
            .expect("the grammar accepts the migrated list");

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
    #[expect(clippy::too_many_lines)]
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
    #[expect(clippy::too_many_lines)]
    async fn entry_98_strips_old_profiles_and_deletes_unreadable_rows() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = v0_10_0_store(
            &crate::db::store_db_path(&tmp.path().join("clean98"), crate::db::CONSOLIDATED_DB_NAME),
            V0_10_0_CORE_SCHEMA,
            V0_10_0_CORE_IDS,
        )
        .await;
        let before_98: Vec<Migration> = MIGRATIONS
            .iter()
            .copied()
            .filter(|migration| migration.id.parse::<u32>().is_ok_and(|id| id < 98))
            .collect();
        run_catalog(&conn, TargetDb::Core, &before_98)
            .await
            .expect("upgrade the store to entry 97");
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

        run_catalog(&conn, TargetDb::Core, &catalog_before(119))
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

    /// Entry `106`: launch facts move into the single `launches` record from the pending envelope
    /// (highest precedence), the job-row snapshot, then session metadata (reconstructed from the
    /// live role when present and marked); the duplicated columns go, plain non-launch outbox
    /// envelopes and plain turns keep no launch (a branch reply preserves and pins its branch's
    /// snapshot), askers reference only existing launches, an unreadable envelope is dropped, and
    /// a re-run is a no-op.
    #[tokio::test]
    #[expect(clippy::too_many_lines)]
    async fn launch_records_backfill_from_every_carrier_and_drop_the_copies() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = v0_10_0_store(
            &crate::db::store_db_path(
                &tmp.path().join("launches106"),
                crate::db::CONSOLIDATED_DB_NAME,
            ),
            V0_10_0_CORE_SCHEMA,
            V0_10_0_CORE_IDS,
        )
        .await;
        let before_106: Vec<Migration> = MIGRATIONS
            .iter()
            .copied()
            .filter(|migration| migration.id.parse::<u32>().is_ok_and(|id| id < 106))
            .collect();
        run_catalog(&conn, TargetDb::Core, &before_106)
            .await
            .expect("upgrade the store to entry 105");
        conn.execute(
            "INSERT INTO custom_roles (name, prompt, tools, behavior) \
             VALUES ('briefer', 'the live prompt', '[\"edit\"]', 'continuous')",
            (),
        )
        .await
        .unwrap();
        let branch = crate::address::AgentAddress::custom_role("briefer", Some("night")).id();
        let asking = crate::address::AgentAddress::custom_role("writer", Some("dawn")).id();
        let legacy_launch = |name: &str, identifier: &str, prompt: &str| {
            serde_json::json!({
                "role": "Custom",
                "name": name,
                "identifier": identifier,
                "prompt": prompt,
                "tools": ["edit"],
                "agent_id": crate::address::AgentAddress::custom_role(name, Some(identifier)).id(),
                "reply_to": null,
                "chain": null,
                "extract": null,
            })
        };
        let asker_launch = legacy_launch("writer", "dawn", "asker prompt");
        let mut branch_launch = legacy_launch("briefer", "night", "the launch prompt");
        branch_launch["reply_to"] = serde_json::json!({
            "launch": asker_launch.clone(),
            "workspace": "asker_ws",
        });
        let envelope = |kind: &str,
                        custom_role: serde_json::Value,
                        extract: serde_json::Value,
                        suppressed: bool| {
            serde_json::json!({
                "content": "brief it",
                "workspace_name": "ws106",
                "user_name": "admin",
                "channel": "gui",
                "kind": kind,
                "role": "Custom",
                "reply_target": null,
                "pending_job_id": null,
                "originating_workspace": null,
                "custom_role": custom_role,
                "reply_to_custom": null,
                "urgent": false,
                "extract": extract,
                "suppressed": suppressed,
            })
        };
        let asker_env = envelope("UserMessage", asker_launch, serde_json::Value::Null, false);
        conn.execute(
            "INSERT INTO pending_jobs (id, target_agent_id, envelope, created_at) \
             VALUES ('asker_env', ?1, ?2, '2025-12-31T00:00:00Z')",
            params![asking.as_str(), asker_env.to_string().as_str()],
        )
        .await
        .unwrap();
        let launch_env = envelope(
            "UserMessage",
            branch_launch.clone(),
            serde_json::Value::Null,
            false,
        );
        conn.execute(
            "INSERT INTO pending_jobs (id, target_agent_id, envelope, created_at) \
             VALUES ('launch_env', ?1, ?2, '2026-01-01T00:00:00Z')",
            params![branch.as_str(), launch_env.to_string().as_str()],
        )
        .await
        .unwrap();
        // Legacy non-launch outbox envelopes embedded launch fields; they stay target-addressed
        // outbox rows and never become launches.
        let outbox_env = envelope(
            "AnalyzeToolResult",
            branch_launch,
            serde_json::Value::Null,
            false,
        );
        conn.execute(
            "INSERT INTO pending_jobs (id, target_agent_id, envelope, created_at) \
             VALUES ('outbox_env', 'outbox_owner', ?1, '2026-01-01T00:00:00Z')",
            params![outbox_env.to_string().as_str()],
        )
        .await
        .unwrap();
        let notify_env = envelope(
            "CustomRoleNotify",
            serde_json::Value::Null,
            serde_json::json!({"type": "object"}),
            true,
        );
        conn.execute(
            "INSERT INTO pending_jobs (id, target_agent_id, envelope, created_at) \
             VALUES ('notify_env', 'notify_owner', ?1, '2026-01-01T00:00:00Z')",
            params![notify_env.to_string().as_str()],
        )
        .await
        .unwrap();
        // A queued reply targeting a branch carries that branch's snapshot as its legacy
        // `custom_role`; it must preserve that snapshot as a launch record and pin the reply to it.
        let reply_branch = crate::address::AgentAddress::custom_role("replier", Some("night")).id();
        let reply_snapshot = legacy_launch("replier", "night", "reply snapshot prompt");
        let reply_env = envelope(
            "CustomRoleNotify",
            reply_snapshot,
            serde_json::Value::Null,
            false,
        );
        conn.execute(
            "INSERT INTO pending_jobs (id, target_agent_id, envelope, created_at) \
             VALUES ('reply_env', ?1, ?2, '2026-01-01T00:00:00Z')",
            params![reply_branch.as_str(), reply_env.to_string().as_str()],
        )
        .await
        .unwrap();
        conn.execute(
            "INSERT INTO session_metadata (agent_id, last_activity, message_count, channel, \
             user_name, workspace_name, role, custom_role, custom_identifier) \
             VALUES (?1, '2026-01-01T00:00:00Z', 1, 'gui', 'admin', 'ws106', 'custom', \
             'replier', 'night')",
            params![reply_branch.as_str()],
        )
        .await
        .unwrap();
        let reply_job_snapshot = legacy_launch("replier", "night", "job snapshot later");
        conn.execute(
            "INSERT INTO jobs (id, kind, status, workspace_name, role, created_at, updated_at, \
             custom_launch, suppressed) \
             VALUES ('reply_job_snapshot', 'turn', 'launched', 'ws106', 'custom', \
             '2026-01-02T00:00:00Z', '2026-01-02T00:00:00Z', ?1, 0)",
            params![reply_job_snapshot.to_string().as_str()],
        )
        .await
        .unwrap();
        conn.execute(
            "INSERT INTO pending_jobs (id, target_agent_id, envelope, created_at) \
             VALUES ('bad_env', 'someone', '{not json', '2026-01-01T00:00:00Z')",
            (),
        )
        .await
        .unwrap();
        let bad_job_snapshot =
            legacy_launch("survivor", "kept", "job snapshot survives bad envelope");
        conn.execute(
            "INSERT INTO jobs (id, kind, status, workspace_name, role, created_at, updated_at, \
             custom_launch, suppressed) \
             VALUES ('bad_env', 'turn', 'launched', 'ws106', 'custom', \
             '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', ?1, 0)",
            params![bad_job_snapshot.to_string().as_str()],
        )
        .await
        .unwrap();
        // A pending-carried launch whose same-id turn job has only the extract/suppressed carrier:
        // the session's stale reply_to must not overwrite the pending carrier's absent asker.
        let noasker_branch =
            crate::address::AgentAddress::custom_role("briefer", Some("dark")).id();
        let noasker_env = envelope(
            "UserMessage",
            legacy_launch("briefer", "dark", "pending no asker"),
            serde_json::Value::Null,
            false,
        );
        conn.execute(
            "INSERT INTO pending_jobs (id, target_agent_id, envelope, created_at) \
             VALUES ('noasker_env', ?1, ?2, '2026-01-01T00:00:00Z')",
            params![noasker_branch.as_str(), noasker_env.to_string().as_str()],
        )
        .await
        .unwrap();
        conn.execute(
            "INSERT INTO jobs (id, kind, status, workspace_name, role, created_at, updated_at, \
             suppressed) VALUES ('noasker_env', 'turn', 'launched', 'ws106', 'custom', \
             '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', 1)",
            (),
        )
        .await
        .unwrap();
        let stale_reply = serde_json::json!({
            "launch": legacy_launch("writer", "dawn", "stale session asker"),
            "workspace": "stale_ws",
        });
        conn.execute(
            "INSERT INTO session_metadata (agent_id, last_activity, message_count, channel, \
             user_name, workspace_name, role, custom_role, custom_identifier, reply_to) \
             VALUES (?1, '2026-01-01T00:00:00Z', 1, 'gui', 'admin', 'ws106', 'custom', \
             'briefer', 'dark', ?2)",
            params![noasker_branch.as_str(), stale_reply.to_string().as_str()],
        )
        .await
        .unwrap();
        let ghost_launch = legacy_launch("ghost", "nowhere", "ghost prompt");
        let mut round_launch = legacy_launch("briefer", "night", "the job snapshot prompt");
        round_launch["reply_to"] = serde_json::json!({
            "launch": ghost_launch,
            "workspace": "ghost_ws",
        });
        conn.execute(
            "INSERT INTO jobs (id, kind, status, workspace_name, role, created_at, updated_at, \
             custom_launch, suppressed) \
             VALUES ('round_job', 'turn', 'launched', 'ws106', 'custom', \
             '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', ?1, 0)",
            params![round_launch.to_string().as_str()],
        )
        .await
        .unwrap();
        let internal_launch = legacy_launch("briefer", "night", "internal round prompt");
        conn.execute(
            "INSERT INTO jobs (id, kind, status, workspace_name, role, created_at, updated_at, \
             custom_launch, suppressed) \
             VALUES ('internal_round', 'research', 'launched', 'ws106', 'custom', \
             '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', ?1, 0)",
            params![internal_launch.to_string().as_str()],
        )
        .await
        .unwrap();
        for (id, kind) in [("plain_turn", "turn"), ("plain_chain", "chain")] {
            conn.execute(
                "INSERT INTO jobs (id, kind, status, workspace_name, role, created_at, updated_at) \
                 VALUES (?1, ?2, 'launched', 'ws106', 'custom', \
                 '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')",
                params![id, kind],
            )
            .await
            .unwrap();
        }
        for (id, kind) in [("launch_env", "turn"), ("asker_env", "chain")] {
            conn.execute(
                "INSERT INTO jobs (id, kind, status, workspace_name, role, created_at, updated_at) \
                 VALUES (?1, ?2, 'launched', 'ws106', 'custom', \
                 '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')",
                params![id, kind],
            )
            .await
            .unwrap();
        }
        conn.execute(
            "INSERT INTO session_metadata (agent_id, last_activity, message_count, channel, \
             user_name, workspace_name, role, custom_role, custom_identifier) \
             VALUES (?1, '2026-01-01T00:00:00Z', 1, 'gui', 'admin', 'ws106', 'custom', \
             'briefer', 'night')",
            params![branch.as_str()],
        )
        .await
        .unwrap();
        let reconstructed_branch =
            crate::address::AgentAddress::custom_role("briefer", Some("old")).id();
        conn.execute(
            "INSERT INTO session_metadata (agent_id, last_activity, message_count, channel, \
             user_name, workspace_name, role, custom_role, custom_identifier) \
             VALUES (?1, '2026-01-01T00:00:00Z', 1, 'gui', 'admin', 'ws106', 'custom', \
             'briefer', 'old')",
            params![reconstructed_branch.as_str()],
        )
        .await
        .unwrap();
        let deleted_branch =
            crate::address::AgentAddress::custom_role("deleted", Some("erased")).id();
        conn.execute(
            "INSERT INTO session_metadata (agent_id, last_activity, message_count, channel, \
             user_name, workspace_name, role, custom_role, custom_identifier) \
             VALUES (?1, '2026-01-01T00:00:00Z', 1, 'gui', 'admin', 'ws106', 'custom', \
             'deleted', 'erased')",
            params![deleted_branch.as_str()],
        )
        .await
        .unwrap();

        run_catalog(&conn, TargetDb::Core, &catalog_before(119))
            .await
            .expect("apply entry 106");

        let launch = launch_record_get(&conn, "launch_env")
            .await
            .unwrap()
            .expect("the envelope's launch record");
        assert_eq!(
            launch.prompt, "the launch prompt",
            "the envelope snapshot wins"
        );
        assert_eq!(launch.identifier.as_deref(), Some("night"));
        let asker = launch.reply_to.as_deref().expect("the asker reference");
        assert_eq!(asker.agent_id, asking);
        assert_eq!(
            asker.launch_id.as_deref(),
            Some("asker_env"),
            "an asker references the matching existing launch"
        );
        let asker_launch_record = launch_record_get(&conn, "asker_env")
            .await
            .unwrap()
            .expect("the asker's own launch record");
        assert_eq!(asker_launch_record.prompt, "asker prompt");
        let pending = conn
            .query(
                "SELECT target_agent_id, launch_id, envelope FROM pending_jobs WHERE id = 'launch_env'",
                (),
            )
            .await
            .unwrap();
        assert_eq!(
            pending[0].get::<String>(0).unwrap(),
            "",
            "launch rows keep no target copy"
        );
        assert_eq!(
            pending[0].get::<Option<String>>(1).unwrap().as_deref(),
            Some("launch_env")
        );
        let stored_envelope: serde_json::Value =
            serde_json::from_str(&pending[0].get::<String>(2).unwrap()).unwrap();
        assert!(stored_envelope.get("custom_role").is_none());
        assert!(stored_envelope.get("extract").is_none());
        assert!(stored_envelope.get("suppressed").is_none());
        assert_eq!(stored_envelope["launch_id"], "launch_env");
        let dropped = conn
            .query("SELECT 1 FROM pending_jobs WHERE id = 'bad_env'", ())
            .await
            .unwrap();
        assert!(
            dropped.is_empty(),
            "an unreadable envelope is dropped, not boot-fatal"
        );
        let survivor = launch_record_get(&conn, "bad_env")
            .await
            .unwrap()
            .expect("the decodable job-row snapshot survives an unreadable pending envelope");
        assert_eq!(survivor.prompt, "job snapshot survives bad envelope");
        assert_eq!(survivor.name, "survivor");
        let noasker = launch_record_get(&conn, "noasker_env")
            .await
            .unwrap()
            .expect("the pending-carried launch");
        assert!(
            noasker.reply_to.is_none(),
            "a pending-carried launch never inherits a stale session asker"
        );

        for (id, target) in [
            ("outbox_env", "outbox_owner"),
            ("notify_env", "notify_owner"),
        ] {
            let row = conn
                .query(
                    "SELECT target_agent_id, launch_id, envelope FROM pending_jobs WHERE id = ?1",
                    params![id],
                )
                .await
                .unwrap();
            assert_eq!(row[0].get::<String>(0).unwrap(), target);
            assert_eq!(
                row[0].get::<Option<String>>(1).unwrap(),
                None,
                "a non-launch outbox envelope stays launch-less"
            );
            let stored: AgentJob = serde_json::from_str(&row[0].get::<String>(2).unwrap())
                .expect("rewritten to the pure outbox envelope");
            assert!(stored.launch_id.is_none());
            assert!(
                launch_record_get(&conn, id).await.unwrap().is_none(),
                "no launch is fabricated for a non-launch outbox envelope"
            );
        }

        let reply_row = conn
            .query(
                "SELECT target_agent_id, launch_id, pinned_launch_id, envelope \
                 FROM pending_jobs WHERE id = 'reply_env'",
                (),
            )
            .await
            .unwrap();
        assert_eq!(
            reply_row[0].get::<String>(0).unwrap(),
            reply_branch,
            "a branch reply keeps its own target"
        );
        assert_eq!(
            reply_row[0].get::<Option<String>>(1).unwrap(),
            None,
            "a branch reply is not a launch outbox row"
        );
        let pinned = reply_row[0]
            .get::<Option<String>>(2)
            .unwrap()
            .expect("the branch reply pins its branch's launch");
        let reply_stored: AgentJob = serde_json::from_str(&reply_row[0].get::<String>(3).unwrap())
            .expect("rewritten branch reply envelope");
        assert_eq!(reply_stored.launch_id.as_deref(), Some(pinned.as_str()));
        assert!(!reply_stored.launch_own);
        let reply_launch = launch_record_get(&conn, &pinned)
            .await
            .unwrap()
            .expect("the snapshot preserved from the queued branch reply");
        assert_eq!(reply_launch.prompt, "reply snapshot prompt");
        assert_eq!(reply_launch.name, "replier");
        assert_eq!(reply_launch.identifier.as_deref(), Some("night"));
        assert_eq!(reply_launch.agent_id, reply_branch);
        let reply_ptr = conn
            .query(
                "SELECT launch_id FROM session_metadata WHERE agent_id = ?1",
                params![reply_branch.as_str()],
            )
            .await
            .unwrap();
        assert_eq!(
            reply_ptr[0].get::<Option<String>>(0).unwrap().as_deref(),
            Some(pinned.as_str()),
            "the queued reply snapshot outranks a later job-row snapshot"
        );

        let round = launch_record_get(&conn, "round_job")
            .await
            .unwrap()
            .expect("the job snapshot's launch record");
        assert_eq!(round.prompt, "the job snapshot prompt");
        let ghost = round.reply_to.as_deref().expect("the preserved asker");
        assert_eq!(
            ghost.launch_id, None,
            "an unmatched asker gets no ghost launch"
        );
        assert_eq!(ghost.workspace, "ghost_ws");
        let ghost_rows = conn
            .query("SELECT id FROM launches WHERE prompt = 'ghost prompt'", ())
            .await
            .unwrap();
        assert!(
            ghost_rows.is_empty(),
            "mapping an asker never inserts a launch record"
        );
        for (id, expected) in [
            ("round_job", Some("round_job")),
            ("internal_round", None),
            ("launch_env", Some("launch_env")),
            ("asker_env", Some("asker_env")),
            ("plain_turn", None),
            ("plain_chain", None),
        ] {
            let row = conn
                .query("SELECT launch_id FROM jobs WHERE id = ?1", params![id])
                .await
                .unwrap();
            assert_eq!(
                row[0].get::<Option<String>>(0).unwrap().as_deref(),
                expected,
                "job {id} launch link"
            );
        }
        for id in ["plain_turn", "plain_chain", "internal_round"] {
            assert!(
                launch_record_get(&conn, id).await.unwrap().is_none(),
                "a plain {id} row gets no fabricated launch record"
            );
        }

        let branch_ptr = conn
            .query(
                "SELECT launch_id FROM session_metadata WHERE agent_id = ?1",
                params![branch.as_str()],
            )
            .await
            .unwrap();
        assert_eq!(
            branch_ptr[0].get::<Option<String>>(0).unwrap().as_deref(),
            Some("launch_env"),
            "the envelope's launch outranks a later job-row snapshot"
        );
        let rebuilt_ptr = conn
            .query(
                "SELECT launch_id FROM session_metadata WHERE agent_id = ?1",
                params![reconstructed_branch.as_str()],
            )
            .await
            .unwrap();
        let rebuilt_id = rebuilt_ptr[0]
            .get::<Option<String>>(0)
            .unwrap()
            .expect("the reconstructed launch");
        let rebuilt = launch_record_get(&conn, &rebuilt_id)
            .await
            .unwrap()
            .expect("the reconstructed record");
        assert_eq!(
            rebuilt.prompt, "the live prompt",
            "reconstructed from the live role"
        );
        assert_eq!(rebuilt.tools, vec!["edit".to_string()]);
        let deleted_ptr = conn
            .query(
                "SELECT launch_id FROM session_metadata WHERE agent_id = ?1",
                params![deleted_branch.as_str()],
            )
            .await
            .unwrap();
        let deleted_id = deleted_ptr[0]
            .get::<Option<String>>(0)
            .unwrap()
            .expect("a deleted live role still reconstructs");
        let deleted = launch_record_get(&conn, &deleted_id)
            .await
            .unwrap()
            .expect("the deleted-role record");
        assert_eq!(deleted.name, "deleted");
        assert_eq!(deleted.identifier.as_deref(), Some("erased"));
        assert!(deleted.prompt.is_empty());
        assert!(deleted.tools.is_empty());

        for (table, column) in [
            ("jobs", "custom_launch"),
            ("jobs", "extract"),
            ("jobs", "suppressed"),
            ("session_metadata", "custom_role"),
            ("session_metadata", "custom_identifier"),
            ("session_metadata", "reply_to"),
            ("session_metadata", "extract"),
        ] {
            assert!(
                !column_exists(&conn, table, column).await.unwrap(),
                "{table}.{column} is dropped"
            );
        }
        let launch_rows = conn
            .query("SELECT id FROM launches", ())
            .await
            .unwrap()
            .len();
        run_add_launch_records(&conn)
            .await
            .expect("a re-run is a no-op");
        assert_eq!(
            conn.query("SELECT id FROM launches", ())
                .await
                .unwrap()
                .len(),
            launch_rows,
            "re-running the migration duplicates nothing"
        );
        let fresh = crate::db::open_with_schema(
            &crate::db::store_db_path(
                &tmp.path().join("fresh106"),
                crate::db::CONSOLIDATED_DB_NAME,
            ),
            "",
        )
        .await
        .expect("fresh store");
        run_catalog(&fresh, TargetDb::Core, &catalog_before(119))
            .await
            .expect("fresh pre-119 store");
        for table in ["launches", "jobs", "pending_jobs", "session_metadata"] {
            assert_eq!(
                column_shapes(&conn, table).await,
                column_shapes(&fresh, table).await,
                "the upgraded {table} shape equals a fresh store's"
            );
        }
    }

    /// Entry `106` after a crashed drop that already removed `jobs.custom_launch` while
    /// `extract`/`suppressed` remain: a re-run still reconstructs the launch from the surviving
    /// carrier instead of skipping every job row.
    #[tokio::test]
    #[expect(clippy::too_many_lines)]
    async fn launch_records_rerun_after_partial_drop_backfills_from_extract_and_suppressed() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = v0_10_0_store(
            &crate::db::store_db_path(
                &tmp.path().join("launches106_partial"),
                crate::db::CONSOLIDATED_DB_NAME,
            ),
            V0_10_0_CORE_SCHEMA,
            V0_10_0_CORE_IDS,
        )
        .await;
        let before_106: Vec<Migration> = MIGRATIONS
            .iter()
            .copied()
            .filter(|migration| migration.id.parse::<u32>().is_ok_and(|id| id < 106))
            .collect();
        run_catalog(&conn, TargetDb::Core, &before_106)
            .await
            .expect("upgrade the store to entry 105");
        let legacy = serde_json::json!({
            "role": "Custom",
            "name": "extract_role",
            "identifier": "x",
            "prompt": "a dropped snapshot",
            "tools": ["edit"],
            "agent_id": crate::address::AgentAddress::custom_role("extract_role", Some("x")).id(),
            "reply_to": null,
            "chain": null,
            "extract": null,
        });
        let extract = serde_json::json!({"type": "object"});
        let extract_agent = crate::address::AgentAddress::worker_branch("extract_branch").id();
        let suppressed_agent =
            crate::address::AgentAddress::worker_branch("suppressed_branch").id();
        conn.execute(
            "INSERT INTO jobs (id, kind, status, workspace_name, role, created_at, updated_at, \
             target_agent_id, custom_launch, extract, suppressed) \
             VALUES ('extract_job', 'turn', 'launched', 'ws106', 'custom', \
             '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', ?1, ?2, ?3, 0)",
            params![
                extract_agent.as_str(),
                legacy.to_string().as_str(),
                extract.to_string().as_str()
            ],
        )
        .await
        .unwrap();
        conn.execute(
            "INSERT INTO jobs (id, kind, status, workspace_name, role, created_at, updated_at, \
             target_agent_id, custom_launch, suppressed) \
             VALUES ('suppressed_job', 'turn', 'launched', 'ws106', 'custom', \
             '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', ?1, ?2, 1)",
            params![suppressed_agent.as_str(), legacy.to_string().as_str()],
        )
        .await
        .unwrap();
        let worker_branch = crate::address::AgentAddress::worker_branch("erased_branch").id();
        let reply_to = serde_json::json!({
            "launch": legacy,
            "workspace": "asker_ws",
        });
        conn.execute(
            "INSERT INTO session_metadata (agent_id, last_activity, message_count, channel, \
             user_name, workspace_name, role, custom_role, custom_identifier, reply_to, extract) \
             VALUES (?1, '2026-01-01T00:00:00Z', 1, 'gui', 'admin', 'ws106', 'worker', \
             NULL, 'erased_branch', ?2, ?3)",
            params![
                worker_branch.as_str(),
                reply_to.to_string().as_str(),
                extract.to_string().as_str()
            ],
        )
        .await
        .unwrap();
        conn.execute(
            "INSERT INTO custom_roles (name, prompt, tools, behavior) \
             VALUES ('extract_role', 'a dropped snapshot', '[\"edit\"]', 'continuous')",
            (),
        )
        .await
        .unwrap();
        let partial_custom =
            crate::address::AgentAddress::custom_role("extract_role", Some("x")).id();
        conn.execute(
            "INSERT INTO session_metadata (agent_id, last_activity, message_count, channel, \
             user_name, workspace_name, role, custom_role, custom_identifier, reply_to, extract) \
             VALUES (?1, '2026-01-01T00:00:00Z', 1, 'gui', 'admin', 'ws106', 'custom', \
             'extract_role', 'x', NULL, ?2)",
            params![partial_custom.as_str(), extract.to_string().as_str()],
        )
        .await
        .unwrap();
        conn.execute(
            "INSERT INTO jobs (id, kind, status, workspace_name, role, created_at, updated_at, \
             target_agent_id, extract, suppressed) \
             VALUES ('custom_extract_job', 'turn', 'launched', 'ws106', 'custom', \
             '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', ?1, ?2, 0)",
            params![partial_custom.as_str(), extract.to_string().as_str()],
        )
        .await
        .unwrap();
        conn.execute(
            "INSERT INTO jobs (id, kind, status, workspace_name, role, created_at, updated_at, \
             custom_launch, suppressed) \
             VALUES ('suppressed_chain', 'chain', 'launched', 'ws106', 'assistant', \
             '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', NULL, 1)",
            (),
        )
        .await
        .unwrap();
        drop_column_if_exists(&conn, "jobs", "custom_launch")
            .await
            .unwrap();
        drop_column_if_exists(&conn, "session_metadata", "custom_role")
            .await
            .unwrap();
        assert!(!column_exists(&conn, "jobs", "custom_launch").await.unwrap());
        assert!(column_exists(&conn, "jobs", "extract").await.unwrap());
        assert!(column_exists(&conn, "jobs", "suppressed").await.unwrap());
        assert!(
            !column_exists(&conn, "session_metadata", "custom_role")
                .await
                .unwrap()
        );
        assert!(
            column_exists(&conn, "session_metadata", "custom_identifier")
                .await
                .unwrap()
        );
        assert!(
            column_exists(&conn, "session_metadata", "reply_to")
                .await
                .unwrap()
        );
        assert!(
            column_exists(&conn, "session_metadata", "extract")
                .await
                .unwrap()
        );

        run_add_launch_records(&conn)
            .await
            .expect("entry 106 re-run finishes the backfill");

        let extract_launch = launch_record_get(&conn, "extract_job")
            .await
            .unwrap()
            .expect("backfilled from the extract carrier");
        assert!(extract_launch.extract.is_some());
        assert!(!extract_launch.suppressed);
        assert_eq!(extract_launch.agent_id, extract_agent);
        let suppressed_launch = launch_record_get(&conn, "suppressed_job")
            .await
            .unwrap()
            .expect("backfilled from the suppressed carrier");
        assert!(suppressed_launch.suppressed);
        assert!(suppressed_launch.extract.is_none());
        assert_eq!(suppressed_launch.agent_id, suppressed_agent);
        let custom_extract_launch = launch_record_get(&conn, "custom_extract_job")
            .await
            .unwrap()
            .expect("backfilled from the custom-role job carrier");
        assert_eq!(custom_extract_launch.name, "extract_role");
        assert_eq!(custom_extract_launch.prompt, "a dropped snapshot");
        assert_eq!(custom_extract_launch.tools, vec!["edit".to_string()]);
        for id in ["extract_job", "suppressed_job"] {
            let row = conn
                .query("SELECT launch_id FROM jobs WHERE id = ?1", params![id])
                .await
                .unwrap();
            assert_eq!(
                row[0].get::<Option<String>>(0).unwrap().as_deref(),
                Some(id)
            );
        }
        let worker_ptr = conn
            .query(
                "SELECT launch_id FROM session_metadata WHERE agent_id = ?1",
                params![worker_branch.as_str()],
            )
            .await
            .unwrap();
        let worker_launch_id = worker_ptr[0]
            .get::<Option<String>>(0)
            .unwrap()
            .expect("a worker branch reconstructs without custom_role");
        let worker_launch = launch_record_get(&conn, &worker_launch_id)
            .await
            .unwrap()
            .expect("the reconstructed worker launch");
        assert_eq!(worker_launch.role, crate::Role::Worker);
        assert_eq!(worker_launch.identifier.as_deref(), Some("erased_branch"));
        assert!(worker_launch.extract.is_some());
        let worker_asker = worker_launch
            .reply_to
            .as_deref()
            .expect("the reply_to column was backfilled");
        assert_eq!(worker_asker.workspace, "asker_ws");
        let custom_ptr = conn
            .query(
                "SELECT launch_id FROM session_metadata WHERE agent_id = ?1",
                params![partial_custom.as_str()],
            )
            .await
            .unwrap();
        let custom_launch_id = custom_ptr[0]
            .get::<Option<String>>(0)
            .unwrap()
            .expect("a custom-role branch reconstructs without custom_role");
        let custom_launch = launch_record_get(&conn, &custom_launch_id)
            .await
            .unwrap()
            .expect("the reconstructed custom launch");
        assert_eq!(custom_launch.role, crate::Role::Custom);
        assert_eq!(custom_launch.name, "extract_role");
        assert_eq!(custom_launch.identifier.as_deref(), Some("x"));
        assert_eq!(custom_launch.prompt, "a dropped snapshot");
        assert_eq!(custom_launch.tools, vec!["edit".to_string()]);
        assert!(custom_launch.extract.is_some());
        assert_eq!(
            worker_asker.launch_id.as_deref(),
            Some(custom_launch_id.as_str()),
            "an asker resolves against a launch backfilled from a later carrier"
        );
        let custom_worker_rows = conn
            .query(
                "SELECT id FROM launches WHERE agent_id = ?1 AND role = 'worker'",
                params![partial_custom.as_str()],
            )
            .await
            .unwrap();
        assert!(
            custom_worker_rows.is_empty(),
            "a partial drop never misclassifies a custom branch as a worker branch"
        );
        assert!(
            launch_record_get(&conn, "suppressed_chain")
                .await
                .unwrap()
                .is_none(),
            "a suppressed legacy chain record is not a launch"
        );
        for (table, column) in [
            ("jobs", "custom_launch"),
            ("jobs", "extract"),
            ("jobs", "suppressed"),
            ("session_metadata", "custom_role"),
            ("session_metadata", "custom_identifier"),
            ("session_metadata", "reply_to"),
            ("session_metadata", "extract"),
        ] {
            assert!(
                !column_exists(&conn, table, column).await.unwrap(),
                "{table}.{column} is dropped"
            );
        }
        let launch_rows = conn
            .query("SELECT id FROM launches", ())
            .await
            .unwrap()
            .len();
        run_add_launch_records(&conn)
            .await
            .expect("a further re-run is a no-op");
        assert_eq!(
            conn.query("SELECT id FROM launches", ())
                .await
                .unwrap()
                .len(),
            launch_rows
        );
    }

    /// Entry `110`: legacy `.compaction/` dumps move into `compactions/` for active accounts only;
    /// existing destination files are never overwritten, the emptied legacy folder is removed,
    /// leftovers stay in place, and a re-run changes nothing.
    #[tokio::test]
    async fn entry_110_moves_active_account_dumps_without_overwriting() {
        let tmp = tempfile::TempDir::new().unwrap();
        let userspaces = tmp.path().join("userspaces");
        let conn = crate::db::open_consolidated_store(&tmp.path().join("db"))
            .await
            .expect("fresh store");
        conn.execute("INSERT INTO users (name) VALUES ('alice'), ('guest')", ())
            .await
            .unwrap();

        let alice = userspaces.join("alice");
        std::fs::create_dir_all(alice.join(".compaction")).unwrap();
        std::fs::write(alice.join(".compaction/compaction-a-000-1.md"), "one").unwrap();
        std::fs::write(alice.join(".compaction/compaction-a-001-2.md"), "two").unwrap();

        let guest = userspaces.join("guest");
        std::fs::create_dir_all(guest.join("compactions")).unwrap();
        std::fs::create_dir_all(guest.join(".compaction")).unwrap();
        std::fs::write(guest.join("compactions/compaction-g-000-1.md"), "existing").unwrap();
        std::fs::write(guest.join(".compaction/compaction-g-000-1.md"), "legacy").unwrap();
        std::fs::write(guest.join(".compaction/keep.md"), "keep").unwrap();

        let deleted = userspaces.join("deleted");
        std::fs::create_dir_all(deleted.join(".compaction")).unwrap();
        std::fs::write(deleted.join(".compaction/old.md"), "old").unwrap();

        migrate_compaction_dumps_under(&conn, &userspaces)
            .await
            .expect("entry 110");

        assert_eq!(
            std::fs::read_to_string(alice.join("compactions/compaction-a-000-1.md")).unwrap(),
            "one"
        );
        assert_eq!(
            std::fs::read_to_string(alice.join("compactions/compaction-a-001-2.md")).unwrap(),
            "two"
        );
        assert!(!alice.join(".compaction").exists());

        assert_eq!(
            std::fs::read_to_string(guest.join("compactions/compaction-g-000-1.md")).unwrap(),
            "existing"
        );
        assert_eq!(
            std::fs::read_to_string(guest.join("compactions/keep.md")).unwrap(),
            "keep"
        );
        assert_eq!(
            std::fs::read_to_string(guest.join(".compaction/compaction-g-000-1.md")).unwrap(),
            "legacy"
        );
        assert!(!guest.join(".compaction/keep.md").exists());
        assert_eq!(
            std::fs::read_to_string(deleted.join(".compaction/old.md")).unwrap(),
            "old"
        );
        assert!(!deleted.join("compactions").exists());

        migrate_compaction_dumps_under(&conn, &userspaces)
            .await
            .expect("a re-run is a no-op");
        assert_eq!(
            std::fs::read_to_string(guest.join("compactions/compaction-g-000-1.md")).unwrap(),
            "existing"
        );
        assert!(guest.join(".compaction/compaction-g-000-1.md").exists());
        assert_eq!(
            std::fs::read_to_string(deleted.join(".compaction/old.md")).unwrap(),
            "old"
        );
    }

    /// Entry `110`: an invalid account name and a symlinked legacy or destination folder are
    /// skipped, leaving the linked targets untouched.
    #[tokio::test]
    async fn entry_110_skips_invalid_names_and_symlinked_folders() {
        let tmp = tempfile::TempDir::new().unwrap();
        let userspaces = tmp.path().join("userspaces");
        let outside = tmp.path().join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("dumped.md"), "outside").unwrap();

        let escaped = tmp.path().join("escape");
        std::fs::create_dir_all(escaped.join(".compaction")).unwrap();
        std::fs::write(escaped.join(".compaction/dump.md"), "escaped").unwrap();
        move_account_compaction_dumps(&userspaces, "../escape").await;
        assert!(escaped.join(".compaction/dump.md").exists());
        assert!(!escaped.join("compactions").exists());

        #[cfg(unix)]
        {
            let linked_old = userspaces.join("linked_old");
            std::fs::create_dir_all(&linked_old).unwrap();
            std::os::unix::fs::symlink(&outside, linked_old.join(".compaction")).unwrap();
            move_account_compaction_dumps(&userspaces, "linked_old").await;
            assert!(outside.join("dumped.md").exists());
            assert!(!linked_old.join("compactions").exists());

            let linked_new = userspaces.join("linked_new");
            std::fs::create_dir_all(linked_new.join(".compaction")).unwrap();
            std::fs::write(linked_new.join(".compaction/dump.md"), "legacy").unwrap();
            std::os::unix::fs::symlink(&outside, linked_new.join("compactions")).unwrap();
            move_account_compaction_dumps(&userspaces, "linked_new").await;
            assert!(linked_new.join(".compaction/dump.md").exists());
            assert!(!outside.join("dump.md").exists());
        }
    }

    #[tokio::test]
    async fn entry_115_seeds_three_admin_daily_reminders_and_is_idempotent() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = crate::db::open_consolidated_store(tmp.path())
            .await
            .expect("fresh consolidated store");
        let session_id: String = conn
            .query(
                "SELECT id FROM conversations WHERE kind = 'assistant' AND account = ?1",
                params![crate::users::ADMIN_USER_NAME],
            )
            .await
            .unwrap()
            .first()
            .map(|row| row.get::<String>(0).unwrap())
            .expect("the admin assistant conversation");
        let rows = conn
            .query(
                "SELECT id, session_id, user_name, kind, daily_time, text, status \
                 FROM automations ORDER BY daily_time",
                (),
            )
            .await
            .unwrap();
        assert_eq!(rows.len(), 3, "exactly the three seeded reminders");
        let expected = [
            ("default-daily-0900", "09:00", "morning"),
            ("default-daily-1300", "13:00", "afternoon"),
            ("default-daily-1800", "18:00", "evening"),
        ];
        for (row, (id, time, period)) in rows.iter().zip(expected) {
            assert_eq!(row.get::<String>(0).unwrap(), id);
            assert_eq!(row.get::<String>(1).unwrap(), session_id);
            assert_eq!(row.get::<String>(2).unwrap(), crate::users::ADMIN_USER_NAME);
            assert_eq!(row.get::<String>(3).unwrap(), "daily");
            assert_eq!(row.get::<Option<String>>(4).unwrap().as_deref(), Some(time));
            let text = row.get::<String>(5).unwrap();
            assert!(text.contains(period), "{id}: {text}");
            assert_eq!(row.get::<String>(6).unwrap(), "active");
        }

        conn.execute(
            "UPDATE automations SET status = 'removed' WHERE id = 'default-daily-1300'",
            (),
        )
        .await
        .unwrap();
        run_add_daily_automation_schedule(&conn)
            .await
            .expect("re-run entry 115");
        let count: i64 = conn
            .query("SELECT COUNT(*) FROM automations", ())
            .await
            .unwrap()
            .first()
            .map(|row| row.get(0))
            .transpose()
            .unwrap()
            .unwrap();
        assert_eq!(
            count, 3,
            "re-run neither duplicates nor resurrects a removed default"
        );
        let status: String = conn
            .query(
                "SELECT status FROM automations WHERE id = 'default-daily-1300'",
                (),
            )
            .await
            .unwrap()
            .first()
            .map(|row| row.get(0))
            .transpose()
            .unwrap()
            .unwrap();
        assert_eq!(status, "removed");
    }

    /// Entry `119`: legacy agent/session/job rows become `conversations` and `agent_messages`,
    /// sessions and metadata move to the new ids, custom-role grants and references are rewritten,
    /// transient and stale rows are dropped, and the legacy tables disappear.
    #[tokio::test]
    #[expect(clippy::too_many_lines)]
    async fn entry_119_migrates_agents_sessions_and_messages_into_conversations() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = crate::db::open_with_schema(
            &crate::db::store_db_path(
                &tmp.path().join("migrate119"),
                crate::db::CONSOLIDATED_DB_NAME,
            ),
            "",
        )
        .await
        .expect("open the old-shape store");
        run_catalog(&conn, TargetDb::Core, &catalog_before(119))
            .await
            .expect("seed the pre-119 catalog");
        // The cut entries' optional columns, as an older store could still carry them.
        conn.execute_batch(
            "ALTER TABLE sessions ADD COLUMN note INTEGER NOT NULL DEFAULT 0; \
             ALTER TABLE sessions ADD COLUMN round_job_id TEXT; \
             CREATE INDEX IF NOT EXISTS idx_sessions_round_job ON sessions(agent_id, round_job_id);",
        )
        .await
        .expect("seed the optional legacy columns");

        let assistant = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        let manager = "manager_ws";
        let branch = crate::address::AgentAddress::worker_branch("feature").id();
        let role_branch = crate::address::AgentAddress::custom_role("qa", Some("feature")).id();
        let role = crate::address::AgentAddress::custom_role("writer", None).id();
        let empty_role = crate::address::AgentAddress::custom_role("empty", None).id();
        let transient = "research_ws_1_worker";
        let now = crate::db::now();

        for (agent_id, user_name, workspace) in [
            (assistant.as_str(), "admin", "personal"),
            (manager, "admin", "ws"),
            (branch.as_str(), "alice", "ws"),
            (role_branch.as_str(), "alice", "ws"),
            (role.as_str(), "admin", ""),
            (transient, "admin", "ws"),
        ] {
            conn.execute(
                "INSERT INTO session_metadata \
                 (agent_id, last_activity, message_count, user_name, workspace_name) \
                 VALUES (?1, '2026-01-01T00:00:00Z', 1, ?2, ?3)",
                params![agent_id, user_name, workspace],
            )
            .await
            .expect("seed old session metadata");
        }
        conn.execute(
            "INSERT INTO session_metadata (agent_id, last_activity, message_count) \
             VALUES (?1, '2026-01-01T00:00:00Z', 0)",
            params![empty_role.as_str()],
        )
        .await
        .expect("seed an empty metadata claim");
        conn.execute(
            "INSERT INTO session_personal_changes (agent_id, baseline) VALUES (?1, '{}')",
            params![assistant.as_str()],
        )
        .await
        .expect("seed the assistant baseline");

        conn.execute(
            "INSERT INTO launches \
             (id, role, agent_id, asker_agent_id, extract, chain, created_at) \
             VALUES ('launch_branch', 'worker', ?1, ?2, '{\"type\":\"object\"}', NULL, ?3), \
                    ('launch_manager', 'manager', ?4, ?1, NULL, '{\"id\":\"c\"}', ?3)",
            params![branch.as_str(), assistant.as_str(), now.as_str(), manager],
        )
        .await
        .expect("seed old launches");

        let branch_job = serde_json::json!({
            "content": "do the branch work",
            "workspace_name": "ws",
            "user_name": "alice",
            "channel": "gui",
            "kind": "UserMessage",
            "role": "Worker",
            "reply_target": "telegram:1",
            "launch_id": "launch_branch",
        });
        let assistant_job = serde_json::json!({
            "content": "hello",
            "workspace_name": "personal",
            "user_name": "admin",
            "channel": "telegram",
            "kind": "UserMessage",
            "role": "Assistant",
            "reply_target": "telegram:2",
        });
        let manager_job = serde_json::json!({
            "content": "manager update",
            "workspace_name": "ws",
            "user_name": "admin",
            "channel": "gui",
            "kind": "AgentMessage",
            "role": "Manager",
            "reply_target": null,
            "launch_id": "launch_manager",
        });
        let stale_job = serde_json::json!({
            "content": "stale",
            "workspace_name": "ws",
            "user_name": "admin",
            "channel": "gui",
            "kind": "UserMessage",
            "role": "Worker",
            "reply_target": null,
        });
        let untracked_job = serde_json::json!({
            "content": "untracked",
            "workspace_name": "ws",
            "user_name": "admin",
            "channel": "gui",
            "kind": "UserMessage",
            "role": "Worker",
            "reply_target": null,
        });
        let chain_report_job = serde_json::json!({
            "content": "chain report",
            "workspace_name": "ws",
            "user_name": "alice",
            "channel": "gui",
            "kind": "AgentMessage",
            "role": "Worker",
            "reply_target": null,
        });
        let analyze_job = serde_json::json!({
            "content": "analyze step",
            "workspace_name": "ws",
            "user_name": "admin",
            "channel": "gui",
            "kind": "AgentMessage",
            "role": "Worker",
            "reply_target": null,
        });
        for (id, target, envelope, created) in [
            ("pending_branch", "", branch_job.to_string(), now.as_str()),
            (
                "pending_assistant",
                assistant.as_str(),
                assistant_job.to_string(),
                now.as_str(),
            ),
            (
                "pending_manager",
                manager,
                manager_job.to_string(),
                now.as_str(),
            ),
            (
                "pending_stale",
                branch.as_str(),
                stale_job.to_string(),
                "2000-01-01T00:00:00Z",
            ),
            (
                "pending_untracked",
                transient,
                untracked_job.to_string(),
                now.as_str(),
            ),
            (
                "chain_rec#report",
                branch.as_str(),
                chain_report_job.to_string(),
                now.as_str(),
            ),
            (
                "analyze_rec",
                branch.as_str(),
                analyze_job.to_string(),
                now.as_str(),
            ),
        ] {
            conn.execute(
                "INSERT INTO pending_jobs (id, target_agent_id, envelope, created_at) \
                 VALUES (?1, ?2, ?3, ?4)",
                params![id, target, envelope.as_str(), created],
            )
            .await
            .expect("seed an old pending job");
        }
        conn.execute(
            "INSERT INTO sessions (agent_id, role, content, created_at, pending_job_id) \
             VALUES (?1, 'user', 'branch turn', ?2, 'pending_branch'), \
                    (?3, 'user', 'assistant turn', ?2, 'pending_assistant'), \
                    (?4, 'user', 'transient turn', ?2, NULL)",
            params![branch.as_str(), now.as_str(), assistant.as_str(), transient],
        )
        .await
        .expect("seed old sessions");
        conn.execute(
            "INSERT INTO jobs (id, kind, workspace_name, role, created_at, updated_at) \
             VALUES ('job_1', 'turn', 'ws', 'worker', ?1, ?1)",
            params![now.as_str()],
        )
        .await
        .expect("seed an old job");
        conn.execute(
            "INSERT INTO jobs (id, kind, workspace_name, role, created_at, updated_at) \
             VALUES ('chain_rec', 'chain', 'ws', 'worker', ?1, ?1), \
                    ('analyze_rec', 'analyze', 'ws', 'worker', ?1, ?1)",
            params![now.as_str()],
        )
        .await
        .expect("seed transient old jobs");
        conn.execute(
            "INSERT INTO agents (job_id, agent_id, kind, task) \
             VALUES ('job_1', ?1, 'worker', '')",
            params![branch.as_str()],
        )
        .await
        .expect("seed an old roster row");
        conn.execute(
            "INSERT INTO pause_notices \
             (id, workspace_name, ticket_id, ticket_title, stage, cause, stopped_workspace, \
              job_id, created_at) \
             VALUES ('notice_1', 'ws', '42', 'Fix it', 'development', 'panic', 1, 'job_1', ?1)",
            params![now.as_str()],
        )
        .await
        .expect("seed an old pause notice");
        conn.execute(
            "INSERT INTO tickets (id, title, description, workspace_name, created_at, updated_at) \
             VALUES ('42', 'Fix it', 'desc', 'ws', ?1, ?1)",
            params![now.as_str()],
        )
        .await
        .expect("seed the comment's ticket");
        conn.execute(
            "INSERT INTO ticket_comments (id, ticket_id, role, content, created_at, role_name) \
             VALUES ('comment_1', '42', 'custom', 'looks good', ?1, 'qa')",
            params![now.as_str()],
        )
        .await
        .expect("seed a custom-role comment");
        conn.execute(
            "INSERT INTO custom_roles (name, prompt, tools, behavior) \
             VALUES ('qa', 'prompt', ?1, 'continuous'), ('writer', 'p', '[]', 'continuous')",
            params![
                r#"["agents:dispatch:worker","agents:message","agents:research:deep","agents:dispatch:other","edit"]"#
            ],
        )
        .await
        .expect("seed custom roles");
        conn.execute(
            "INSERT INTO workspaces (name, path, created_at, updated_at, profile) \
             VALUES ('ws', '/tmp/ws119', ?1, ?1, ?2)",
            params![
                now.as_str(),
                r#"{"roles":{"engineer":"qa","reviewer":"builtin","analyst":"none"},"criteria":{}}"#
            ],
        )
        .await
        .expect("seed a workspace profile");
        conn.execute(
            "INSERT INTO automations \
             (id, session_id, user_name, kind, text, next_fire_at, created_at, trigger, role) \
             VALUES ('auto_1', ?1, 'admin', 'one-shot', 't', ?2, ?2, ?3, 'qa')",
            params![
                assistant.as_str(),
                now.as_str(),
                r#"{"tool":"agents","args":{"role":"qa"},"builtin":true,"entitled_by_role":"qa"}"#
            ],
        )
        .await
        .expect("seed an automation");
        conn.execute(
            "INSERT INTO automations \
             (id, session_id, user_name, kind, text, next_fire_at, created_at, trigger, role, workspace) \
             VALUES \
             ('auto_2', 'rolerun_qa_transient', 'admin', 'one-shot', 't2', ?1, ?1, NULL, 'qa', 'ws'), \
             ('auto_3', 'assistant_guest_transient', 'guest', 'periodic', 't3', ?1, ?1, NULL, NULL, NULL)",
            params![now.as_str()],
        )
        .await
        .expect("seed automations with dead session ids");
        conn.execute(
            "INSERT INTO users (name, granted_tools) VALUES ('guest', ?1)",
            params![r#"["agents:message","agents:dispatch:worker"]"#],
        )
        .await
        .expect("seed a user's grants");

        run_migrations(&conn, TargetDb::Core)
            .await
            .expect("apply entry 119");

        for table in [
            "agents",
            "jobs",
            "launches",
            "pause_notices",
            "pending_jobs",
            "research_jobs",
        ] {
            assert!(
                !table_exists(&conn, table).await.unwrap(),
                "{table} is dropped"
            );
        }
        for column in ["turn_id", "pending_job_id", "round_job_id", "note"] {
            assert!(
                !column_exists(&conn, "sessions", column).await.unwrap(),
                "sessions.{column} is dropped"
            );
        }
        assert!(
            column_exists(&conn, "sessions", "message_id")
                .await
                .unwrap()
        );
        assert!(
            !column_exists(&conn, "session_metadata", "user_name")
                .await
                .unwrap()
        );
        assert!(
            column_exists(&conn, "session_metadata", "context_version")
                .await
                .unwrap()
        );

        let assistant_conv: String = conn
            .query(
                "SELECT id FROM conversations WHERE kind = 'assistant' AND account = 'admin'",
                (),
            )
            .await
            .unwrap()[0]
            .get(0)
            .unwrap();
        let manager_conv: String = conn
            .query(
                "SELECT id FROM conversations \
                 WHERE kind = 'manager' AND scope = 'ws' AND workspace = 'ws' \
                   AND account = 'admin'",
                (),
            )
            .await
            .unwrap()[0]
            .get(0)
            .unwrap();
        let branch_rows = conn
            .query(
                "SELECT id, account, workspace FROM conversations \
                 WHERE kind = 'branch' AND name = 'feature'",
                (),
            )
            .await
            .unwrap();
        let branch_row = &branch_rows[0];
        let branch_conv: String = branch_row.get(0).unwrap();
        assert_eq!(branch_row.get::<String>(1).unwrap(), "alice");
        assert_eq!(branch_row.get::<String>(2).unwrap(), "ws");
        let role_branch_rows = conn
            .query(
                "SELECT id, role, name, account, workspace FROM conversations \
                 WHERE kind = 'role-branch'",
                (),
            )
            .await
            .unwrap();
        let role_branch_row = &role_branch_rows[0];
        assert_eq!(role_branch_row.get::<String>(1).unwrap(), "qa2");
        assert_eq!(role_branch_row.get::<String>(2).unwrap(), "feature2");
        assert_eq!(role_branch_row.get::<String>(3).unwrap(), "alice");
        assert_eq!(role_branch_row.get::<String>(4).unwrap(), "ws");
        let writer_conv: String = conn
            .query(
                "SELECT id FROM conversations WHERE kind = 'role' AND role = 'writer'",
                (),
            )
            .await
            .unwrap()[0]
            .get(0)
            .unwrap();
        assert!(!writer_conv.is_empty());
        let empty_conv: String = conn
            .query(
                "SELECT id FROM conversations WHERE kind = 'role' AND role = 'empty'",
                (),
            )
            .await
            .unwrap()[0]
            .get(0)
            .unwrap();
        let conversation_count: i64 = conn
            .query("SELECT COUNT(*) FROM conversations", ())
            .await
            .unwrap()[0]
            .get(0)
            .unwrap();
        assert_eq!(
            conversation_count, 8,
            "the surviving agents plus the conversations automations with dead session ids own"
        );
        let auto_2 = conn
            .query(
                "SELECT a.session_id, c.kind, c.role, c.workspace, c.account \
                 FROM automations a JOIN conversations c ON c.id = a.session_id \
                 WHERE a.id = 'auto_2'",
                (),
            )
            .await
            .unwrap();
        assert_eq!(
            auto_2.len(),
            1,
            "auto_2's session_id points at a conversation"
        );
        assert_eq!(auto_2[0].get::<String>(1).unwrap(), "role");
        assert_eq!(auto_2[0].get::<String>(2).unwrap(), "qa2");
        assert_eq!(auto_2[0].get::<String>(3).unwrap(), "ws");
        assert_eq!(auto_2[0].get::<String>(4).unwrap(), "admin");
        let auto_3 = conn
            .query(
                "SELECT a.session_id, c.kind, c.workspace, c.account \
                 FROM automations a JOIN conversations c ON c.id = a.session_id \
                 WHERE a.id = 'auto_3'",
                (),
            )
            .await
            .unwrap();
        assert_eq!(
            auto_3.len(),
            1,
            "auto_3's session_id points at a conversation"
        );
        assert_eq!(auto_3[0].get::<String>(1).unwrap(), "assistant");
        assert_eq!(
            auto_3[0].get::<String>(2).unwrap(),
            "",
            "an assistant conversation's workspace is empty"
        );
        assert_eq!(auto_3[0].get::<String>(3).unwrap(), "guest");

        let branch_msgs = conn
            .query(
                "SELECT id, addressee, sender, account, is_request, work, inbound_id \
                 FROM messages WHERE text = 'do the branch work'",
                (),
            )
            .await
            .unwrap();
        let branch_msg = &branch_msgs[0];
        assert_eq!(branch_msg.get::<String>(1).unwrap(), branch_conv);
        assert_eq!(branch_msg.get::<String>(2).unwrap(), assistant_conv);
        assert_eq!(branch_msg.get::<String>(3).unwrap(), "admin");
        assert_eq!(branch_msg.get::<i64>(4).unwrap(), 1);
        let branch_work: serde_json::Value =
            serde_json::from_str(&branch_msg.get::<String>(5).unwrap()).unwrap();
        assert_eq!(branch_work["schema"]["type"], "object");
        assert!(branch_work.get("chain").is_none());
        assert_eq!(
            branch_msg.get::<Option<String>>(6).unwrap(),
            None,
            "a launch-backed user message carries no inbound id"
        );
        let assistant_msgs = conn
            .query(
                "SELECT id, sender, account, is_request, inbound_id \
                 FROM messages WHERE text = 'hello'",
                (),
            )
            .await
            .unwrap();
        let assistant_msg = &assistant_msgs[0];
        assert_eq!(assistant_msg.get::<String>(1).unwrap(), "user:admin");
        assert_eq!(assistant_msg.get::<String>(2).unwrap(), "admin");
        assert_eq!(assistant_msg.get::<i64>(3).unwrap(), 1);
        assert_eq!(
            assistant_msg.get::<Option<String>>(4).unwrap().as_deref(),
            Some("pending_assistant")
        );
        let manager_msgs = conn
            .query(
                "SELECT sender, is_request, work FROM messages \
                 WHERE text = 'manager update'",
                (),
            )
            .await
            .unwrap();
        let manager_msg = &manager_msgs[0];
        assert_eq!(manager_msg.get::<String>(0).unwrap(), branch_conv);
        assert_eq!(manager_msg.get::<i64>(1).unwrap(), 1);
        assert_eq!(
            manager_msg.get::<Option<String>>(2).unwrap(),
            None,
            "an old chain plan is not transferred into work"
        );
        let notices = conn
            .query(
                "SELECT addressee, sender, is_request, text FROM messages \
                 WHERE sender = 'system' AND is_request = 0",
                (),
            )
            .await
            .unwrap();
        let notice = &notices[0];
        assert_eq!(notice.get::<String>(0).unwrap(), manager_conv);
        let notice_text = notice.get::<String>(3).unwrap();
        assert!(notice_text.contains("Development stage"), "{notice_text}");
        assert!(notice_text.contains("Workspace: ws"), "{notice_text}");
        assert!(notice_text.contains("Ticket: 42 — Fix it"), "{notice_text}");
        assert!(notice_text.contains("panic"), "{notice_text}");
        assert!(
            notice_text.contains("paused right now"),
            "the seeded workspace is paused: {notice_text}"
        );
        let message_count: i64 = conn
            .query("SELECT COUNT(*) FROM messages", ())
            .await
            .unwrap()[0]
            .get(0)
            .unwrap();
        assert_eq!(
            message_count, 4,
            "stale and untracked pending jobs are not migrated"
        );
        let transient_msgs: i64 = conn
            .query(
                "SELECT COUNT(*) FROM messages \
                 WHERE text IN ('chain report', 'analyze step')",
                (),
            )
            .await
            .unwrap()[0]
            .get(0)
            .unwrap();
        assert_eq!(
            transient_msgs, 0,
            "chain and analyze child rows are not migrated"
        );

        let sessions = conn
            .query(
                "SELECT agent_id, message_id, content FROM sessions ORDER BY id",
                (),
            )
            .await
            .unwrap();
        assert_eq!(sessions.len(), 2, "the transient session is deleted");
        let branch_session = sessions
            .iter()
            .find(|row| row.get::<String>(2).unwrap() == "branch turn")
            .unwrap();
        assert_eq!(branch_session.get::<String>(0).unwrap(), branch_conv);
        assert_eq!(
            branch_session.get::<Option<i64>>(1).unwrap(),
            Some(branch_msg.get::<i64>(0).unwrap())
        );
        let assistant_session = sessions
            .iter()
            .find(|row| row.get::<String>(2).unwrap() == "assistant turn")
            .unwrap();
        assert_eq!(assistant_session.get::<String>(0).unwrap(), assistant_conv);
        assert_eq!(
            assistant_session.get::<Option<i64>>(1).unwrap(),
            Some(assistant_msg.get::<i64>(0).unwrap())
        );

        let moved_metadata: i64 = conn
            .query(
                "SELECT COUNT(*) FROM session_metadata WHERE agent_id = ?1",
                params![assistant_conv.as_str()],
            )
            .await
            .unwrap()[0]
            .get(0)
            .unwrap();
        assert_eq!(moved_metadata, 1);
        let empty_metadata: i64 = conn
            .query(
                "SELECT COUNT(*) FROM session_metadata WHERE agent_id = ?1",
                params![empty_conv.as_str()],
            )
            .await
            .unwrap()[0]
            .get(0)
            .unwrap();
        assert_eq!(empty_metadata, 0, "an empty metadata claim is dropped");
        let moved_baseline: i64 = conn
            .query(
                "SELECT COUNT(*) FROM session_personal_changes WHERE agent_id = ?1",
                params![assistant_conv.as_str()],
            )
            .await
            .unwrap()[0]
            .get(0)
            .unwrap();
        assert_eq!(moved_baseline, 1);
        let transient_metadata: i64 = conn
            .query(
                "SELECT COUNT(*) FROM session_metadata WHERE agent_id = ?1",
                params![transient],
            )
            .await
            .unwrap()[0]
            .get(0)
            .unwrap();
        assert_eq!(transient_metadata, 0);

        let tools: String = conn
            .query("SELECT tools FROM custom_roles WHERE name = 'qa2'", ())
            .await
            .unwrap()[0]
            .get(0)
            .unwrap();
        assert_eq!(
            tools,
            r#"["agents:research:deep","agents:send:branch","agents:send:role","edit"]"#
        );
        let old_role: i64 = conn
            .query("SELECT COUNT(*) FROM custom_roles WHERE name = 'qa'", ())
            .await
            .unwrap()[0]
            .get(0)
            .unwrap();
        assert_eq!(old_role, 0);
        let grants: String = conn
            .query("SELECT granted_tools FROM users WHERE name = 'guest'", ())
            .await
            .unwrap()[0]
            .get(0)
            .unwrap();
        assert_eq!(
            grants, r#"["agents:message","agents:dispatch:worker"]"#,
            "users.granted_tools is untouched"
        );
        let profile: String = conn
            .query("SELECT profile FROM workspaces WHERE name = 'ws'", ())
            .await
            .unwrap()[0]
            .get(0)
            .unwrap();
        let profile: serde_json::Value = serde_json::from_str(&profile).unwrap();
        assert_eq!(profile["roles"]["engineer"], "qa2");
        assert_eq!(profile["roles"]["reviewer"], "builtin");
        assert_eq!(profile["roles"]["analyst"], "none");

        let automations = conn
            .query(
                "SELECT session_id, role, trigger FROM automations WHERE id = 'auto_1'",
                (),
            )
            .await
            .unwrap();
        let automation = &automations[0];
        assert_eq!(automation.get::<String>(0).unwrap(), assistant_conv);
        assert_eq!(
            automation.get::<Option<String>>(1).unwrap().as_deref(),
            Some("qa2")
        );
        let trigger: serde_json::Value =
            serde_json::from_str(&automation.get::<String>(2).unwrap()).unwrap();
        assert_eq!(trigger["entitled_by_role"], "qa2");
        assert_eq!(trigger["args"]["role"], "qa2");

        let comments = conn
            .query(
                "SELECT delivered_at, created_at, role_name \
                 FROM ticket_comments WHERE id = 'comment_1'",
                (),
            )
            .await
            .unwrap();
        let comment = &comments[0];
        let delivered: Option<String> = comment.get(0).unwrap();
        let created: String = comment.get(1).unwrap();
        assert_eq!(delivered.as_deref(), Some(created.as_str()));
        assert_eq!(
            comment.get::<Option<String>>(2).unwrap().as_deref(),
            Some("qa2")
        );

        run_migrate_agent_messages(&conn)
            .await
            .expect("a re-run is a no-op");
        let message_count_after: i64 = conn
            .query("SELECT COUNT(*) FROM messages", ())
            .await
            .unwrap()[0]
            .get(0)
            .unwrap();
        assert_eq!(message_count_after, message_count);
    }

    /// Entry `120`: `agent_messages` becomes `messages` with the new columns and indexes, the GUI
    /// `chat_history` bubbles move into it by the 119 boundary, `chat_history` is dropped and the
    /// old `cli` channel becomes `agents_api`; a re-run is a no-op.
    #[tokio::test]
    async fn entry_120_moves_chat_history_into_messages() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = crate::db::open_with_schema(
            &crate::db::store_db_path(
                &tmp.path().join("migrate120"),
                crate::db::CONSOLIDATED_DB_NAME,
            ),
            "",
        )
        .await
        .expect("open the pre-120 store");
        run_catalog(&conn, TargetDb::Core, &catalog_before(120))
            .await
            .expect("seed the pre-120 catalog");
        let boundary: String = conn
            .query(
                "SELECT applied_at FROM schema_migrations WHERE id = '119'",
                (),
            )
            .await
            .unwrap()[0]
            .get(0)
            .unwrap();
        let boundary_time =
            chrono::DateTime::parse_from_rfc3339(&boundary).expect("boundary timestamp");
        let old_time = (boundary_time - chrono::Duration::hours(2)).to_rfc3339();
        let new_time = (boundary_time + chrono::Duration::hours(2)).to_rfc3339();
        conn.execute_batch("INSERT INTO users (name) VALUES ('alice');")
            .await
            .unwrap();
        for (user, direction, content, workspace, timestamp) in [
            (
                "alice",
                "user",
                "old question",
                "personal:alice",
                old_time.as_str(),
            ),
            (
                "alice",
                "agent",
                "old answer",
                "personal:alice",
                old_time.as_str(),
            ),
            (
                "alice",
                "user",
                "new question",
                "personal:alice",
                new_time.as_str(),
            ),
            (
                "alice",
                "agent",
                "new answer",
                "personal:alice",
                new_time.as_str(),
            ),
            (
                "alice",
                "divider",
                "divider",
                "personal:alice",
                old_time.as_str(),
            ),
            ("alice", "user", "managed row", "ws", old_time.as_str()),
            (
                "ghost",
                "user",
                "ghost row",
                "personal:ghost",
                old_time.as_str(),
            ),
        ] {
            conn.execute(
                "INSERT INTO chat_history \
                 (message_id, user_name, direction, content, workspace, timestamp) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![
                    crate::generate_id().as_str(),
                    user,
                    direction,
                    content,
                    workspace,
                    timestamp
                ],
            )
            .await
            .unwrap();
        }
        conn.execute(
            "INSERT INTO conversations (id, kind, account, activity_at) \
             VALUES ('conv_branch', 'branch', 'alice', ?1)",
            params![boundary.as_str()],
        )
        .await
        .unwrap();
        conn.execute(
            "INSERT INTO agent_messages (addressee, sender, text, channel, created_at, updated_at) \
             VALUES ('conv_branch', 'user:alice', 'old cli row', 'cli', ?1, ?1)",
            params![old_time.as_str()],
        )
        .await
        .unwrap();

        run_migrations(&conn, TargetDb::Core)
            .await
            .expect("apply entry 120");

        assert!(!table_exists(&conn, "chat_history").await.unwrap());
        assert!(table_exists(&conn, "messages").await.unwrap());
        assert!(column_exists(&conn, "messages", "reply_to").await.unwrap());
        assert!(
            column_exists(&conn, "messages", "channel_refs")
                .await
                .unwrap()
        );
        let indexes = index_defs(&conn).await;
        assert!(
            !indexes
                .keys()
                .any(|name| name.starts_with("idx_agent_messages_"))
        );
        assert!(indexes.contains_key("idx_messages_addressee_status_id"));

        let assistant: String = conn
            .query(
                "SELECT id FROM conversations WHERE kind = 'assistant' AND account = 'alice'",
                (),
            )
            .await
            .unwrap()[0]
            .get(0)
            .unwrap();
        let rows = conn
            .query(
                "SELECT addressee, sender, is_request, status, channel, created_at, finished_at, \
                        account, workspace, text \
                 FROM messages WHERE text <> 'old cli row' ORDER BY id",
                (),
            )
            .await
            .unwrap();
        let texts: Vec<String> = rows.iter().map(|row| row.get(9).unwrap()).collect();
        assert_eq!(
            texts,
            ["old question", "old answer", "new answer"],
            "old user and answer rows and a new answer move; a new user row, a divider, a managed \
             row and a deleted account's row do not"
        );
        for row in &rows {
            assert_eq!(row.get::<String>(3).unwrap(), "done");
            assert_eq!(row.get::<String>(4).unwrap(), "gui");
            assert_eq!(row.get::<String>(7).unwrap(), "alice");
            assert_eq!(row.get::<String>(8).unwrap(), "personal:alice");
            assert!(
                row.get::<Option<String>>(6).unwrap().is_some(),
                "finished_at is the migration time"
            );
        }
        let question = &rows[0];
        assert_eq!(question.get::<String>(0).unwrap(), assistant);
        assert_eq!(question.get::<String>(1).unwrap(), "user:alice");
        assert_eq!(question.get::<i64>(2).unwrap(), 1);
        assert_eq!(question.get::<String>(5).unwrap(), old_time);
        for answer in [&rows[1], &rows[2]] {
            assert_eq!(answer.get::<String>(0).unwrap(), "user:alice");
            assert_eq!(answer.get::<String>(1).unwrap(), assistant);
            assert_eq!(answer.get::<i64>(2).unwrap(), 0);
        }
        let cli_channel: String = conn
            .query(
                "SELECT channel FROM messages WHERE text = 'old cli row'",
                (),
            )
            .await
            .unwrap()[0]
            .get(0)
            .unwrap();
        assert_eq!(cli_channel, "agents_api");

        let count: i64 = conn
            .query("SELECT COUNT(*) FROM messages", ())
            .await
            .unwrap()[0]
            .get(0)
            .unwrap();
        run_migrate_chat_messages(&conn)
            .await
            .expect("a re-run is a no-op");
        let after: i64 = conn
            .query("SELECT COUNT(*) FROM messages", ())
            .await
            .unwrap()[0]
            .get(0)
            .unwrap();
        assert_eq!(after, count, "a re-run duplicates nothing");
    }

    /// Entry `122`: the three failure-detail columns land nullable, pre-existing rows read NULL,
    /// a re-run is a no-op, and the upgraded shape matches a fresh store's.
    #[tokio::test]
    async fn entry_122_adds_message_failure_details_and_keeps_existing_rows_null() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = crate::db::open_with_schema(
            &crate::db::store_db_path(
                &tmp.path().join("migrate122"),
                crate::db::CONSOLIDATED_DB_NAME,
            ),
            "",
        )
        .await
        .expect("open the pre-122 store");
        run_catalog(&conn, TargetDb::Core, &catalog_before(122))
            .await
            .expect("seed the pre-122 catalog");
        let now = crate::db::now();
        conn.execute(
            "INSERT INTO messages (addressee, sender, text, created_at, updated_at) \
             VALUES ('conv', 'system', 'old', ?1, ?1)",
            params![now.as_str()],
        )
        .await
        .expect("seed a pre-122 message row");

        run_catalog(&conn, TargetDb::Core, &catalog_before(126))
            .await
            .expect("apply entry 122 and the entries after it");

        for column in ["failure_class", "failure_attempts", "failure_error"] {
            assert!(
                column_exists(&conn, "messages", column).await.unwrap(),
                "entry 122 adds messages.{column}"
            );
        }
        let row = &conn
            .query(
                "SELECT failure_class, failure_attempts, failure_error FROM messages WHERE text = 'old'",
                (),
            )
            .await
            .unwrap()[0];
        assert!(row.get::<Option<String>>(0).unwrap().is_none());
        assert!(row.get::<Option<i64>>(1).unwrap().is_none());
        assert!(row.get::<Option<String>>(2).unwrap().is_none());

        conn.execute("DELETE FROM schema_migrations WHERE id = '122'", ())
            .await
            .unwrap();
        run_catalog(&conn, TargetDb::Core, &catalog_before(126))
            .await
            .expect("a re-run is a no-op");
        let after = &conn
            .query(
                "SELECT failure_class, failure_attempts, failure_error FROM messages WHERE text = 'old'",
                (),
            )
            .await
            .unwrap()[0];
        assert!(after.get::<Option<String>>(0).unwrap().is_none());
        assert!(after.get::<Option<i64>>(1).unwrap().is_none());
        assert!(after.get::<Option<String>>(2).unwrap().is_none());

        let fresh = crate::db::open_with_schema(
            &crate::db::store_db_path(&tmp.path().join("fresh"), crate::db::CONSOLIDATED_DB_NAME),
            "",
        )
        .await
        .expect("fresh store");
        run_catalog(&fresh, TargetDb::Core, MIGRATIONS)
            .await
            .expect("fresh catalog");
        assert_eq!(
            column_shapes(&conn, "messages").await,
            column_shapes(&fresh, "messages").await,
            "the upgraded messages shape equals a fresh store's"
        );
    }

    /// Entry `125`: `messages.resumed` defaults to zero on pre-existing rows, a re-run is a no-op,
    /// and the upgraded shape matches a fresh store's.
    #[tokio::test]
    async fn entry_125_adds_message_resumed_defaulting_to_zero() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = crate::db::open_with_schema(
            &crate::db::store_db_path(
                &tmp.path().join("migrate125"),
                crate::db::CONSOLIDATED_DB_NAME,
            ),
            "",
        )
        .await
        .expect("open the pre-125 store");
        run_catalog(&conn, TargetDb::Core, &catalog_before(125))
            .await
            .expect("seed the pre-125 catalog");
        let now = crate::db::now();
        conn.execute(
            "INSERT INTO messages (addressee, sender, text, created_at, updated_at) \
             VALUES ('conv', 'system', 'old', ?1, ?1)",
            params![now.as_str()],
        )
        .await
        .expect("seed a pre-125 message row");

        run_catalog(&conn, TargetDb::Core, &catalog_before(126))
            .await
            .expect("apply entry 125");

        assert!(column_exists(&conn, "messages", "resumed").await.unwrap());
        let resumed = &conn
            .query("SELECT resumed FROM messages WHERE text = 'old'", ())
            .await
            .unwrap()[0]
            .get::<i64>(0)
            .unwrap();
        assert_eq!(*resumed, 0, "a pre-existing row is not resumed");

        conn.execute("DELETE FROM schema_migrations WHERE id = '125'", ())
            .await
            .unwrap();
        run_catalog(&conn, TargetDb::Core, &catalog_before(126))
            .await
            .expect("a re-run is a no-op");
        let after = conn
            .query("SELECT resumed FROM messages WHERE text = 'old'", ())
            .await
            .unwrap()[0]
            .get::<i64>(0)
            .unwrap();
        assert_eq!(after, 0);

        let fresh = crate::db::open_with_schema(
            &crate::db::store_db_path(&tmp.path().join("fresh"), crate::db::CONSOLIDATED_DB_NAME),
            "",
        )
        .await
        .expect("fresh store");
        run_catalog(&fresh, TargetDb::Core, MIGRATIONS)
            .await
            .expect("fresh catalog");
        assert_eq!(
            column_shapes(&conn, "messages").await,
            column_shapes(&fresh, "messages").await,
            "the upgraded messages shape equals a fresh store's"
        );
    }

    /// Entry `124`: a legacy bare account script grant becomes its canonical `custom:<script>`
    /// entry, leaving built-ins, scripts and connections alone; a re-run is a no-op.
    #[tokio::test]
    async fn entry_124_canonicalises_account_script_grants() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = crate::db::open_with_schema(
            &crate::db::store_db_path(
                &tmp.path().join("migrate124"),
                crate::db::CONSOLIDATED_DB_NAME,
            ),
            "",
        )
        .await
        .expect("open the pre-124 store");
        run_catalog(&conn, TargetDb::Core, &catalog_before(124))
            .await
            .expect("seed the pre-124 catalog");
        conn.execute(
            "INSERT INTO users (name, granted_tools) VALUES ('guest', ?1)",
            params![
                serde_json::to_string(&[
                    "agents",
                    "weather",
                    "read",
                    "custom:known",
                    "mcp:files",
                    "agents:list,send:admin"
                ])
                .unwrap()
            ],
        )
        .await
        .expect("seed a pre-124 account");

        run_catalog(&conn, TargetDb::Core, &catalog_before(125))
            .await
            .expect("apply entry 124");
        async fn grants(conn: &Connection) -> Vec<String> {
            let rows = conn
                .query("SELECT granted_tools FROM users WHERE name = 'guest'", ())
                .await
                .unwrap();
            serde_json::from_str::<Vec<String>>(&rows[0].get::<String>(0).unwrap()).unwrap()
        }
        let expected = vec![
            "agents".to_string(),
            "custom:weather".to_string(),
            "read".to_string(),
            "custom:known".to_string(),
            "mcp:files".to_string(),
            "agents:list,send:admin".to_string(),
        ];
        assert_eq!(grants(&conn).await, expected);

        conn.execute("DELETE FROM schema_migrations WHERE id = '124'", ())
            .await
            .unwrap();
        run_catalog(&conn, TargetDb::Core, &catalog_before(125))
            .await
            .expect("a re-run is a no-op");
        assert_eq!(grants(&conn).await, expected);
    }

    /// Entry `126`: an upgraded store matches a fresh one's full peer schema (tables, declared
    /// column shapes and indexes), and a re-run is a no-op.
    #[tokio::test]
    async fn entry_126_upgrades_the_peer_schema_to_the_fresh_shape() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = crate::db::open_with_schema(
            &crate::db::store_db_path(
                &tmp.path().join("migrate126"),
                crate::db::CONSOLIDATED_DB_NAME,
            ),
            "",
        )
        .await
        .expect("open the pre-126 store");
        run_catalog(&conn, TargetDb::Core, &catalog_before(126))
            .await
            .expect("seed the pre-126 catalog");
        assert!(
            !table_names(&conn)
                .await
                .iter()
                .any(|table| table == "peer_storage")
        );
        run_catalog(&conn, TargetDb::Core, MIGRATIONS)
            .await
            .expect("apply entry 126");
        let fresh_root = tempfile::TempDir::new().unwrap();
        let fresh = crate::db::open_consolidated_store(fresh_root.path())
            .await
            .expect("open a fresh store");
        assert_eq!(
            schema_shape(&conn).await,
            schema_shape(&fresh).await,
            "the upgraded core schema equals a fresh store's"
        );
        assert_eq!(
            index_defs(&conn).await,
            index_defs(&fresh).await,
            "the upgraded core indexes equal a fresh store's"
        );
        conn.execute("DELETE FROM schema_migrations WHERE id = '126'", ())
            .await
            .unwrap();
        run_catalog(&conn, TargetDb::Core, MIGRATIONS)
            .await
            .expect("a re-run is a no-op");
        assert_eq!(
            schema_shape(&conn).await,
            schema_shape(&fresh).await,
            "a re-run keeps the schema unchanged"
        );
    }

    /// Entry `127`: an upgraded store matches a fresh one's full core schema (tables, declared
    /// column shapes and indexes) once `peer_outgoing.attachments` is added, and a re-run is a
    /// no-op.
    #[tokio::test]
    async fn entry_127_adds_peer_outgoing_attachments_matching_the_fresh_shape() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = crate::db::open_with_schema(
            &crate::db::store_db_path(
                &tmp.path().join("migrate127"),
                crate::db::CONSOLIDATED_DB_NAME,
            ),
            "",
        )
        .await
        .expect("open the pre-127 store");
        run_catalog(&conn, TargetDb::Core, &catalog_before(127))
            .await
            .expect("seed the pre-127 catalog");
        assert!(
            !column_exists(&conn, "peer_outgoing", "attachments")
                .await
                .unwrap(),
            "the pre-127 peer_outgoing table has no attachments column"
        );
        run_catalog(&conn, TargetDb::Core, MIGRATIONS)
            .await
            .expect("apply entry 127");
        assert!(
            column_exists(&conn, "peer_outgoing", "attachments")
                .await
                .unwrap(),
            "entry 127 adds peer_outgoing.attachments"
        );
        let fresh_root = tempfile::TempDir::new().unwrap();
        let fresh = crate::db::open_consolidated_store(fresh_root.path())
            .await
            .expect("open a fresh store");
        assert_eq!(
            schema_shape(&conn).await,
            schema_shape(&fresh).await,
            "the upgraded core schema equals a fresh store's"
        );
        assert_eq!(
            index_defs(&conn).await,
            index_defs(&fresh).await,
            "the upgraded core indexes equal a fresh store's"
        );
        conn.execute("DELETE FROM schema_migrations WHERE id = '127'", ())
            .await
            .unwrap();
        run_catalog(&conn, TargetDb::Core, MIGRATIONS)
            .await
            .expect("a re-run is a no-op");
        assert_eq!(
            schema_shape(&conn).await,
            schema_shape(&fresh).await,
            "a re-run keeps the schema unchanged"
        );
    }

    /// The written text without the invisible separators a decoded defuse break leaves.
    fn written(text: &str) -> String {
        text.replace('\u{2061}', "")
    }

    /// Entry `128`: legacy peer rows have their peer-authored markers defused in the text and the
    /// untrusted work segments, while trusted product markers stay live and a re-run is a no-op.
    #[tokio::test]
    async fn entry_128_defuses_legacy_peer_messages() {
        let tmp = tempfile::TempDir::new().unwrap();
        let conn = crate::db::open_with_schema(
            &crate::db::store_db_path(
                &tmp.path().join("migrate128"),
                crate::db::CONSOLIDATED_DB_NAME,
            ),
            "",
        )
        .await
        .expect("open the pre-128 store");
        run_catalog(&conn, TargetDb::Core, &catalog_before(128))
            .await
            .expect("seed the pre-128 catalog");
        let plain_peer = "peer [FILE:/etc/passwd] and ![x](/etc/passwd)";
        let peer = "peer text [FILE:/etc/passwd]";
        let raw_text = format!("[VIDEO:/uploads/clip.mp4]\n\n{peer}");
        let media = r#"[VIDEO:/uploads/clip.mp4]"#;
        let display = format!("[Saved video: /uploads/clip.mp4]\n\n{peer}");
        let work = serde_json::json!({
            "parts": [{
                "model": [
                    {"text": media, "trust": "trusted"},
                    {"text": "\n\n", "trust": "trusted"},
                    {"text": peer, "trust": "untrusted"}
                ],
                "display": display
            }]
        })
        .to_string();
        conn.execute(
            "INSERT INTO messages (addressee, sender, text, work, created_at, updated_at) \
             VALUES ('assistant', 'peer:ab', ?1, NULL, '2027-01-01T00:00:00Z', \
             '2027-01-01T00:00:00Z')",
            params![plain_peer],
        )
        .await
        .expect("insert a plain legacy peer row");
        conn.execute(
            "INSERT INTO messages (addressee, sender, text, work, created_at, updated_at) \
             VALUES ('assistant', 'peer:ab', ?1, ?2, '2027-01-01T00:00:00Z', \
             '2027-01-01T00:00:00Z')",
            params![raw_text.clone(), work],
        )
        .await
        .expect("insert a legacy peer row with attachments");
        conn.execute(
            "INSERT INTO messages (addressee, sender, text, created_at, updated_at) \
             VALUES ('assistant', 'user:admin', ?1, '2027-01-01T00:00:00Z', \
             '2027-01-01T00:00:00Z')",
            params![plain_peer],
        )
        .await
        .expect("insert an admin row");
        run_catalog(&conn, TargetDb::Core, MIGRATIONS)
            .await
            .expect("apply entry 128");
        let rows = conn
            .query("SELECT sender, text, work FROM messages ORDER BY id", ())
            .await
            .expect("read messages");
        let unescape = crate::channels::marker_rule::unescape_markers;
        let defused_plain = rows[0].get::<String>(1).expect("plain peer text");
        assert!(
            crate::channels::marker_rule::markers_in_text(&defused_plain).is_empty(),
            "{defused_plain}"
        );
        assert_eq!(written(&unescape(&defused_plain)), plain_peer);
        assert!(
            crate::util::markdown::scan(&defused_plain)
                .pictures
                .is_empty()
        );
        let defused_text = rows[1].get::<String>(1).expect("peer text");
        assert!(
            crate::channels::marker_rule::markers_in_text(&defused_text)
                .iter()
                .all(|marker| marker.kind == crate::channels::MediaMarkerKind::Video),
            "{defused_text}"
        );
        assert_eq!(written(&unescape(&defused_text)), raw_text);
        let work_raw = rows[1].get::<String>(2).expect("peer work");
        let work: serde_json::Value = serde_json::from_str(&work_raw).expect("work JSON");
        let segments = work["parts"][0]["model"]
            .as_array()
            .expect("model segments");
        assert_eq!(segments[0]["text"], media, "trusted marker stays live");
        assert_eq!(segments[1]["text"], "\n\n");
        let defused_peer = segments[2]["text"].as_str().expect("untrusted text");
        assert!(
            crate::channels::marker_rule::markers_in_text(defused_peer).is_empty(),
            "{defused_peer}"
        );
        assert_eq!(written(&unescape(defused_peer)), peer);
        let defused_display = work["parts"][0]["display"].as_str().expect("display");
        assert!(defused_display.starts_with("[Saved video: /uploads/clip.mp4]"));
        assert_eq!(written(&unescape(defused_display)), display);
        assert_eq!(rows[2].get::<String>(1).unwrap(), plain_peer);
        conn.execute("DELETE FROM schema_migrations WHERE id = '128'", ())
            .await
            .unwrap();
        run_catalog(&conn, TargetDb::Core, MIGRATIONS)
            .await
            .expect("a re-run is a no-op");
        let rerun = conn
            .query("SELECT text, work FROM messages ORDER BY id", ())
            .await
            .expect("read messages after re-run");
        assert_eq!(rerun[0].get::<String>(0).unwrap(), defused_plain);
        assert_eq!(rerun[1].get::<String>(0).unwrap(), defused_text);
        assert_eq!(rerun[1].get::<String>(1).unwrap(), work_raw);
    }

    /// `(fragments, trusted)` of every part's defusing outcome, flattened in part order.
    fn flat_defuse(parts: &[PartDefuse]) -> (Vec<(String, String)>, Vec<String>, bool) {
        (
            parts
                .iter()
                .flat_map(|part| part.fragments.iter().cloned())
                .collect(),
            parts
                .iter()
                .flat_map(|part| part.trusted.iter().cloned())
                .collect(),
            parts.iter().any(|part| part.has_untrusted),
        )
    }

    /// Entry `128` work shape: every untrusted segment is defused in the model and its display,
    /// the row text's trusted marker prefix stays live, and a part with no untrusted model text
    /// still defuses live constructs in its display around the trusted spans.
    #[test]
    fn migration_128_defuses_untrusted_segments_and_keeps_trusted_annotations() {
        use serde_json::json;
        let decode = crate::channels::marker_rule::unescape_markers;
        let peer = "peer [FILE:/etc/passwd]";
        let quote = "[FILE:/etc/hosts] extracted";
        let trusted_annotation = "[Saved video: /uploads/clip.mp4]";
        let display = format!("{trusted_annotation}\n\n{quote}\n\n{peer}");
        let row_text = format!("[VIDEO:/uploads/clip.mp4]\n\n{peer}");
        let mut parts = vec![json!({
            "model": [
                {"text": format!("{trusted_annotation}\n\n"), "trust": "trusted"},
                {"text": quote, "trust": "untrusted"},
                {"text": "\n\n", "trust": "trusted"},
                {"text": peer, "trust": "untrusted"}
            ],
            "display": display
        })];
        let (defuses, changed) = defuse_work_parts(&mut parts);
        assert!(changed);
        let (fragments, trusted, has_untrusted) = flat_defuse(&defuses);
        let defused_text = defuse_fragments(&row_text, &fragments, &trusted, !has_untrusted);
        assert!(
            crate::channels::marker_rule::markers_in_text(&defused_text)
                .iter()
                .all(|marker| marker.kind == crate::channels::MediaMarkerKind::Video),
            "the trusted row marker stays live: {defused_text}"
        );
        assert_eq!(written(&decode(&defused_text)), row_text);
        let model = parts[0]["model"].as_array().expect("model segments");
        assert_eq!(model[0]["text"], format!("{trusted_annotation}\n\n"));
        for segment in [&model[1], &model[3]] {
            let text = segment["text"].as_str().expect("segment text");
            assert!(
                crate::channels::marker_rule::markers_in_text(text).is_empty(),
                "{text}"
            );
        }
        assert_eq!(written(&decode(model[1]["text"].as_str().unwrap())), quote);
        assert_eq!(written(&decode(model[3]["text"].as_str().unwrap())), peer);
        let defused_display = parts[0]["display"].as_str().expect("display");
        assert!(
            defused_display.starts_with(trusted_annotation),
            "the trusted annotation stays live: {defused_display}"
        );
        assert!(
            crate::channels::marker_rule::markers_in_text(defused_display).is_empty(),
            "{defused_display}"
        );
        assert_eq!(written(&decode(defused_display)), display);

        // A display that no longer carries the untrusted fragment keeps its trusted annotation
        // live while its remaining marker is still broken.
        let untrusted = "[FILE:/etc/passwd]";
        let shape = format!("{trusted_annotation}\n\npeer rewrote {untrusted}");
        let mut parts = vec![json!({
            "model": [
                {"text": trusted_annotation, "trust": "trusted"},
                {"text": peer, "trust": "untrusted"}
            ],
            "display": shape
        })];
        let (defuses, changed) = defuse_work_parts(&mut parts);
        assert!(changed);
        let (fragments, trusted, has_untrusted) = flat_defuse(&defuses);
        let defused_shape = defuse_fragments(&shape, &fragments, &trusted, !has_untrusted);
        assert!(defused_shape.starts_with(trusted_annotation));
        assert!(crate::channels::marker_rule::markers_in_text(&defused_shape).is_empty());
        assert_eq!(written(&decode(&defused_shape)), shape);

        // A part with no untrusted model text still breaks a live marker in its display around
        // the trusted spans.
        let trusted_only_display = format!("{trusted_annotation}\n\n[IMAGE:/uploads/a.png]");
        let mut parts = vec![json!({
            "model": [{"text": trusted_annotation, "trust": "trusted"}],
            "display": trusted_only_display
        })];
        let (defuses, changed) = defuse_work_parts(&mut parts);
        assert!(changed);
        let (fragments, trusted, has_untrusted) = flat_defuse(&defuses);
        assert!(!has_untrusted);
        assert!(fragments.is_empty());
        let defused = parts[0]["display"].as_str().expect("display");
        assert!(defused.starts_with(trusted_annotation));
        assert!(crate::channels::marker_rule::markers_in_text(defused).is_empty());
        assert_eq!(
            defuse_fragments(&trusted_only_display, &fragments, &trusted, true),
            defused
        );
        assert_eq!(written(&decode(defused)), trusted_only_display);

        // A legacy string model is one untrusted segment.
        let mut parts = vec![json!({"model": peer, "display": peer})];
        let (defuses, changed) = defuse_work_parts(&mut parts);
        assert!(changed);
        let (fragments, trusted, has_untrusted) = flat_defuse(&defuses);
        let defused = parts[0]["model"].as_str().expect("string model");
        assert!(crate::channels::marker_rule::markers_in_text(defused).is_empty());
        assert_eq!(written(&decode(defused)), peer);
        assert_eq!(parts[0]["display"].as_str().expect("display"), defused);
        assert_eq!(
            defuse_fragments(peer, &fragments, &trusted, !has_untrusted),
            defused
        );
    }

    /// Trusted spans protect their own construct from the migration fallback but cannot split
    /// another live marker so that it survives, and each part's trusted text applies only to that
    /// part.
    #[test]
    fn migration_128_trusted_spans_never_split_a_live_construct() {
        use serde_json::json;
        let decode = crate::channels::marker_rule::unescape_markers;

        // A short trusted fragment occurring inside a live marker must not hide the marker.
        let live = "[FILE:/etc/passwd]";
        for trusted in ["]", ": ", "FILE:", "/etc"] {
            let defused = defuse_markers_around(live, &[trusted.to_string()]);
            assert!(
                crate::channels::marker_rule::markers_in_text(&defused).is_empty(),
                "trusted {trusted:?} hid the marker: {defused}"
            );
            assert_eq!(written(&decode(&defused)), live);
        }
        let annotation = "[Saved video: /uploads/clip.mp4]";
        for trusted in [": ", "]"] {
            let defused = defuse_markers_around(annotation, &[trusted.to_string()]);
            assert!(
                crate::channels::marker_rule::saved_annotations(&defused).is_empty(),
                "trusted {trusted:?} hid the annotation: {defused}"
            );
            assert_eq!(written(&decode(&defused)), annotation);
        }
        // A trusted span that contains the whole construct keeps it live.
        let trusted = "[Saved video: /uploads/clip.mp4]";
        let text = format!("{trusted}\n\npeer [FILE:/etc/passwd]");
        let defused = defuse_markers_around(&text, &[trusted.to_string()]);
        assert!(defused.starts_with(trusted), "{defused:?}");
        assert!(
            crate::channels::marker_rule::markers_in_text(&defused)
                .iter()
                .all(|marker| marker.kind == crate::channels::MediaMarkerKind::Video),
            "{defused:?}"
        );
        assert_eq!(written(&decode(&defused)), text);
        assert_eq!(
            defuse_markers_around(&defused, &[trusted.to_string()]),
            defused,
            "a re-run leaves an already-defused display alone"
        );

        // Part 0's trusted text does not protect the same span in part 1.
        let mut parts = vec![
            json!({
                "model": [{"text": live, "trust": "trusted"}],
                "display": live
            }),
            json!({
                "model": [{"text": "[Saved image: /uploads/a.png]", "trust": "trusted"}],
                "display": format!("[Saved image: /uploads/a.png]\n\n{live}")
            }),
        ];
        defuse_work_parts(&mut parts);
        assert_eq!(
            parts[0]["display"], live,
            "part 0's trusted marker stays live"
        );
        let part_one = parts[1]["display"].as_str().expect("display");
        assert!(
            crate::channels::marker_rule::markers_in_text(part_one).is_empty(),
            "part 1's copy of part 0's trusted marker is not trusted: {part_one}"
        );
    }
}
