//! Durable jobs layer: jobs/agents/pending_jobs lifecycle, boot recovery and the phase-only stale
//! purge. Phase jobs are re-creatable from `tickets.phase`, so they are time-deleted; non-phase
//! jobs and pending envelopes go by explicit abandon only — except a record row
//! ([`RECORD_KINDS_SQL`]), kept [`RECORD_RETENTION_HOURS`] and then purged by
//! [`purge_expired_records`].

use crate::Role;
use crate::agent::message_router::{AgentJob, MessageKind};
use crate::db::{self, Connection, IntoParams, Row, TxGuard, Value, params};
use crate::outcome::Outcome;
use crate::pipeline::board::{TicketPhase, WORKING_PHASES};
use anyhow::{Context, Result};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::time::Duration;
use tracing::{debug, error, info, warn};

// `jobs.kind` comes from the child row; [`MessageKind`] rides in the pending envelope.

/// Explicit dispatch mode — replaces the NULL-sentinel overload of `caller_agent_id`; `Sync` jobs
/// belong to the caller session pin, `Async` ones resume at boot. `as_str()` is SQL-coupled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JobMode {
    Sync,
    Async,
}

impl JobMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sync => "sync",
            Self::Async => "async",
        }
    }
}

impl std::str::FromStr for JobMode {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "sync" => Ok(Self::Sync),
            "async" => Ok(Self::Async),
            _ => Err(anyhow::anyhow!(
                "Invalid job mode '{s}'. Valid modes: sync, async"
            )),
        }
    }
}

/// Values of `agents.kind` — dispatch-slot kinds; the label is the cohort identity resume reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AgentKind {
    Analyst,
    BlockerVerifier,
    Reviewer,
    Tester,
    Engineer,
    /// Single worker sub-agent for `agents` `dispatch`'s worker round.
    Worker,
    Sanitation,
    /// A handover's answering turn: the roster row naming the conversation holding its answer.
    Turn,
}

impl AgentKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Analyst => "analyst",
            Self::BlockerVerifier => "blocker_verifier",
            Self::Reviewer => "reviewer",
            Self::Tester => "tester",
            Self::Engineer => "engineer",
            Self::Worker => "worker",
            Self::Sanitation => "sanitation",
            Self::Turn => "turn",
        }
    }
}

/// Drain cap before stragglers are force-cancelled; a quit-armed exit bound must outlast it
/// (`shutdown::macos_quit`).
pub(crate) const DRAIN_CAP_SECS: u64 = 10 * 60;

/// Stale-purge cutoff (hours), ticket-phase rows only — recoverable from `tickets.phase`. Non-phase
/// jobs and pending envelopes are never time-purged (at-least-once).
pub const PURGE_CUTOFF_HOURS: i64 = 8;

// Only the columns the scan paths read are copied; caller identity is re-queried.

#[derive(Debug, Clone)]
pub(crate) struct JobRow {
    pub id: String,
    pub kind: String,
    pub workspace_name: String,
    pub retry_count: i64,
    pub ticket_id: Option<String>,
    /// The caller's session pin for a sync implement job; NULL when async.
    pub caller_agent_id: Option<String>,
    mode: JobMode,
    /// The absolute folder a delegated round runs in; `None` = the caller's workspace.
    pub exec_dir: Option<String>,
    /// `created_at` — compared with the caller's frame row to tell its round from a leftover.
    pub created_at: String,
    pub updated_at: String,
    pub status: String,
    pub user_name: String,
    /// The conversation a round reports to; empty for a handover record, which names its
    /// conversations through the roster instead.
    pub target_agent_id: String,
}

/// A row of the `agents` table, with the slot `idx` so resume can rebuild a round in place.
#[derive(Debug, Clone)]
pub(crate) struct AgentRow {
    pub idx: Option<i64>,
    pub agent_id: String,
    pub kind: String,
    pub status: String,
    pub outcome: Option<String>,
    pub task: String,
    /// Custom role that ran the slot; `None` = shipped role.
    pub role_name: Option<String>,
}

#[derive(Debug, Clone)]
pub(crate) struct PendingJobRow {
    pub id: String,
    pub target_agent_id: String,
    pub envelope: String,
    pub created_at: String,
}

crate::columns! {
    JOB_COLUMNS [JOB] {
        ID              => "id",
        KIND            => "kind",
        WORKSPACE_NAME  => "workspace_name",
        RETRY_COUNT     => "retry_count",
        TICKET_ID       => "ticket_id",
        CALLER_AGENT_ID => "caller_agent_id",
        MODE            => "mode",
        EXEC_DIR        => "exec_dir",
        CREATED_AT      => "created_at",
        STATUS          => "status",
        USER_NAME       => "user_name",
        TARGET_AGENT_ID => "COALESCE(target_agent_id, '')",
        UPDATED_AT      => "updated_at",
    }
}

fn job_row_from(row: &Row) -> anyhow::Result<JobRow> {
    Ok(JobRow {
        id: row.get(COL_JOB_ID)?,
        kind: row.get(COL_JOB_KIND)?,
        workspace_name: row.get(COL_JOB_WORKSPACE_NAME)?,
        retry_count: row.get(COL_JOB_RETRY_COUNT)?,
        ticket_id: row.get(COL_JOB_TICKET_ID)?,
        caller_agent_id: row.get(COL_JOB_CALLER_AGENT_ID)?,
        exec_dir: row.get(COL_JOB_EXEC_DIR)?,
        created_at: row.get(COL_JOB_CREATED_AT)?,
        status: row.get(COL_JOB_STATUS)?,
        user_name: row.get(COL_JOB_USER_NAME)?,
        target_agent_id: row.get(COL_JOB_TARGET_AGENT_ID)?,
        updated_at: row.get(COL_JOB_UPDATED_AT)?,
        // A NULL or bogus `jobs.mode` (nothing backfills it any more) reads as async, never a drop.
        mode: match row.get::<Option<String>>(COL_JOB_MODE)? {
            Some(s) => s.parse().unwrap_or_else(|e| {
                warn!(mode = %s, error = %e, "Invalid jobs.mode — falling back to async");
                JobMode::Async
            }),
            None => JobMode::Async,
        },
    })
}

/// One job's row, or `None` when no job is recorded under `id`. The answer and the reason stay out
/// of [`JOB_COLUMNS`], which the 1 Hz listing shares; a caller that reports them reads
/// [`job_with_payload`].
pub(crate) async fn job_row(conn: &Connection, id: &str) -> Result<Option<JobRow>> {
    conn.query_optional(
        &format!("SELECT {JOB_COLUMNS} FROM jobs WHERE id = ?1"),
        params![id],
        job_row_from,
    )
    .await
    .context("read a job's own row")
}

/// `reason` and `answer` are read by [`job_with_payload`] alone, appended after the shared list
/// rather than widening the 1 Hz listing: `updated_at` is that list's last column, which
/// `one_read_returns_the_row_its_reason_and_its_answer` catches if it moves.
const COL_JOB_REASON: usize = COL_JOB_UPDATED_AT + 1;
const COL_JOB_ANSWER: usize = COL_JOB_REASON + 1;

/// A record's row with the reason it settled by and the answer it produced.
pub(crate) struct JobWithPayload {
    pub row: JobRow,
    pub reason: Option<String>,
    pub answer: Option<String>,
}

/// One job's row and payload in one read, for the caller that reports both.
pub(crate) async fn job_with_payload(
    conn: &Connection,
    id: &str,
) -> Result<Option<JobWithPayload>> {
    conn.query_optional(
        &format!("SELECT {JOB_COLUMNS}, reason, answer FROM jobs WHERE id = ?1"),
        params![id],
        |row| {
            Ok::<_, anyhow::Error>(JobWithPayload {
                row: job_row_from(row)?,
                reason: row.get::<Option<String>>(COL_JOB_REASON)?,
                answer: row.get::<Option<String>>(COL_JOB_ANSWER)?,
            })
        },
    )
    .await
    .context("read a job's row and answer")
}

crate::columns! {
    AGENT_COLUMNS [AGENT] {
        IDX       => "idx",
        AGENT_ID  => "agent_id",
        KIND      => "kind",
        STATUS    => "status",
        OUTCOME   => "outcome",
        TASK      => "task",
        ROLE_NAME => "role_name",
    }
}

fn agent_row_from(row: &Row) -> anyhow::Result<AgentRow> {
    Ok(AgentRow {
        idx: row.get(COL_AGENT_IDX)?,
        agent_id: row.get(COL_AGENT_AGENT_ID)?,
        kind: row.get(COL_AGENT_KIND)?,
        status: row.get(COL_AGENT_STATUS)?,
        outcome: row.get(COL_AGENT_OUTCOME)?,
        task: row.get(COL_AGENT_TASK)?,
        role_name: row.get(COL_AGENT_ROLE_NAME)?,
    })
}

fn pending_row_from(row: &Row) -> anyhow::Result<PendingJobRow> {
    Ok(PendingJobRow {
        id: row.get(0)?,
        target_agent_id: row.get(1)?,
        envelope: row.get(2)?,
        created_at: row.get(3)?,
    })
}

// Two producers per INSERT — conn (lock-acquiring) and TxGuard (lock-held): never delegate a
// TxGuard call to `conn.execute`.

/// pending_jobs INSERT — producers: `message_router::persist_pending`,
/// `complete_job_with_envelope`.
pub(crate) const PENDING_JOB_INSERT_SQL: &str = "INSERT INTO pending_jobs \
     (id, target_agent_id, envelope, created_at) \
     VALUES (?1, ?2, ?3, ?4)";

/// INSERT params from an envelope addressed by [`delivery_target`] — one derivation.
pub(crate) fn pending_job_params(
    id: &str,
    envelope: &AgentJob,
    recorded: Option<&str>,
    now: &str,
) -> Result<[Value; 4]> {
    let envelope_json = serde_json::to_string(envelope)?;
    let target = delivery_target(envelope, recorded);
    Ok([id.into(), target.into(), envelope_json.into(), now.into()])
}

/// agents roster INSERT; the SQL fixes status = 'launched'.
pub(crate) const AGENT_INSERT_SQL: &str = "INSERT INTO agents \
     (job_id, agent_id, kind, idx, status, task, role_name) \
     VALUES (?1, ?2, ?3, ?4, 'launched', ?5, ?6)";

pub(crate) fn agent_params(
    job_id: &str,
    agent_id: &str,
    kind: AgentKind,
    idx: Option<i64>,
    task: &str,
    role_name: Option<&str>,
) -> [Value; 6] {
    [
        job_id.into(),
        agent_id.into(),
        kind.as_str().into(),
        idx.into(),
        task.into(),
        role_name.into(),
    ]
}

/// Kind-specific child row in the SAME tx as the job row — a crash between would leave a resumable
/// job without its child.
#[derive(Debug, Clone)]
pub(crate) enum SpawnChild {
    /// Pure kind marker — no child row.
    Analyze,
    /// Pure kind marker — no child row; the roster row holds the dispatched task.
    Implement,
    /// research_jobs (id, state).
    Research,
    /// Cleanup agent: no child row, and the row id == the run id holds the folder until done —
    /// folder first, row last, so the row's presence proves the folder is there.
    ResearchCleanup,
    /// A periodic temp cleaner (see `crate::temp`); leftovers are terminalized at boot, never
    /// resumed.
    TempCleanup,
    /// A per-phase ticket job, deleted when the phase completes or resets.
    Phase {
        phase: TicketPhase,
        ticket_id: String,
    },
}

impl SpawnChild {
    /// The `jobs.kind` value — one per child row (Analyze is the pure-marker exception).
    #[must_use]
    pub fn kind_str(&self) -> &'static str {
        match self {
            Self::Analyze => ANALYZE_KIND,
            Self::Implement => IMPLEMENT_KIND,
            Self::Research => RESEARCH_KIND,
            Self::ResearchCleanup => RESEARCH_CLEANUP_KIND,
            Self::TempCleanup => TEMP_CLEANUP_KIND,
            // Only working phases are spawnable, so anything else is a caller bug.
            Self::Phase { phase, .. } => {
                assert!(
                    crate::pipeline::board::WORKING_PHASES.contains(phase),
                    "non-working phase as a job kind: {}",
                    phase.as_ref(),
                );
                <&'static str>::from(*phase)
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Dispatch<'a> {
    /// Makes `mode = 'sync'`.
    pub caller: Option<&'a str>,
    /// The session that dispatched an ASYNC job, recorded as `caller_agent_id` for provenance (the
    /// confined `agents` holder sees the work it started) — never as a sync marker.
    pub dispatcher: Option<&'a str>,
    /// The session a waiting stage records for its round's result (see [`is_awaited_session`]).
    pub target: Option<&'a str>,
    /// The round's execution directory, so a restart resumes there.
    pub exec_dir: Option<&'a str>,
    /// The custom role's launch, so a resume rebuilds its branch envelope.
    pub custom: Option<&'a crate::Launch>,
    pub chain: Option<&'a crate::launch::Chain>,
    /// The schema the answer must come back as, re-run by a resume.
    pub extract: Option<&'a crate::extract::Extract>,
    /// The caller asked for no delivery — durable, so no restart can deliver it.
    pub suppressed: bool,
}

/// `jobs.ticket_id` — `Some` only for ticket phase jobs.
#[must_use]
fn child_ticket_id(child: &SpawnChild) -> Option<&str> {
    match child {
        SpawnChild::Phase { ticket_id, .. } => Some(ticket_id.as_str()),
        _ => None,
    }
}

/// Spawn a job with its pre-generated roster in ONE transaction, committed before the agent's first
/// session write. A cancelled analyze round commits no row.
#[expect(clippy::too_many_arguments)]
pub(crate) async fn spawn_job(
    conn: &Connection,
    id: &str,
    task: &str,
    workspace_name: &str,
    user_name: &str,
    channel: &str,
    role: Role,
    agents: &[NewAgent],
    child: &SpawnChild,
    dispatch: Dispatch<'_>,
) -> Result<()> {
    let tx = conn.begin_tx().await?;
    insert_job_tx(
        &tx,
        id,
        task,
        workspace_name,
        user_name,
        channel,
        role,
        agents,
        child,
        dispatch,
    )
    .await?;
    // Manual-cancel gate INSIDE the tx, scoped to the child a cancel can name: the tx holds the
    // single-writer lock, so a racing cancel either fires here (nothing committed) or its sweep
    // DELETE serializes behind this tx — both can never stand. Every other child is unbounded by
    // cancel signals: a research run's id, for one, is reused by the cleanup row its cancelled-run
    // handoff still has to write.
    if matches!(child, SpawnChild::Analyze) && crate::stop::cancelled(id) {
        // Rolled back HERE, not left to the guard's drop: no deferred-cleanup WARN, no dangling tx.
        tracing::info!(job = %id, "Job dispatch rolled back — round cancelled");
        tx.rollback().await?;
        return Ok(());
    }
    tx.commit().await?;
    Ok(())
}

/// The jobs INSERT + roster loop + child match inside a live tx; does NOT commit.
#[expect(clippy::too_many_arguments)]
async fn insert_job_tx(
    tx: &TxGuard<'_>,
    id: &str,
    task: &str,
    workspace_name: &str,
    user_name: &str,
    channel: &str,
    role: Role,
    agents: &[NewAgent],
    child: &SpawnChild,
    dispatch: Dispatch<'_>,
) -> Result<()> {
    let kind = child.kind_str();
    let ticket_id = child_ticket_id(child);
    // Mode derives from the caller pin (sync ⇔ pin present).
    let mode = if dispatch.caller.is_some() {
        JobMode::Sync
    } else {
        JobMode::Async
    };
    // JSON of the custom-role launch (`NULL` for built-in callers), read back by `job_caller`.
    let custom_launch_json = dispatch
        .custom
        .map(serde_json::to_string)
        .transpose()
        .context("serialize jobs.custom_launch")?;
    // The chain this round is a step of, so a resume hands the answer on instead of delivering.
    let chain_json = dispatch
        .chain
        .map(serde_json::to_string)
        .transpose()
        .context("serialize jobs.chain")?;
    // The answer's schema, so a resume runs the transformation again (fail-open).
    let extract_json = dispatch
        .extract
        .map(serde_json::to_string)
        .transpose()
        .context("serialize jobs.extract")?;
    let now = db::now();
    tx.execute(
        "INSERT INTO jobs (id, kind, status, task, workspace_name, user_name, channel, role, \
         ticket_id, retry_count, created_at, updated_at, caller_agent_id, mode, exec_dir, \
         custom_launch, chain, extract, target_agent_id, suppressed) \
         VALUES (?1, ?2, 'launched', ?3, ?4, ?5, ?6, ?7, ?8, 0, ?9, ?9, ?10, ?11, ?12, ?13, ?14, \
         ?15, ?16, ?17)",
        params![
            id,
            kind,
            task,
            workspace_name,
            user_name,
            channel,
            role.as_str(),
            ticket_id,
            now.clone(),
            dispatch.caller.or(dispatch.dispatcher),
            mode.as_str(),
            dispatch.exec_dir,
            custom_launch_json,
            chain_json,
            extract_json,
            dispatch.target,
            i64::from(dispatch.suppressed),
        ],
    )
    .await
    .with_context(|| format!("failed to spawn job {id}"))?;
    for a in agents {
        tx.execute(
            AGENT_INSERT_SQL,
            agent_params(id, &a.agent_id, a.kind, a.idx, &a.task, None),
        )
        .await
        .with_context(|| format!("failed to insert agent roster for job {id}"))?;
    }
    match child {
        SpawnChild::Analyze
        | SpawnChild::Implement
        | SpawnChild::ResearchCleanup
        | SpawnChild::TempCleanup
        | SpawnChild::Phase { .. } => {}
        SpawnChild::Research => {
            tx.execute(
                "INSERT INTO research_jobs (id, state) VALUES (?1, '{}')",
                params![id],
            )
            .await
            .with_context(|| format!("failed to insert research_jobs row for job {id}"))?;
        }
    }
    Ok(())
}

pub(crate) struct NewAgent {
    pub agent_id: String,
    pub kind: AgentKind,
    pub idx: Option<i64>,
    pub task: String,
}

/// The `jobs.kind` of a handover's record row: the one turn that answers it.
pub(crate) const TURN_KIND: &str = "turn";

pub(crate) const CHAIN_KIND: &str = "chain";

/// A worker round's row: work a boot resume re-drives, and once settled the record.
pub(crate) const IMPLEMENT_KIND: &str = "implement";

/// A quick research round's row: deleted when its result is queued.
pub(crate) const ANALYZE_KIND: &str = "analyze";

/// A deep research run's row: deleted when its report is queued.
pub(crate) const RESEARCH_KIND: &str = "research";

/// A finished deep run's cleanup row. It reuses the run's id, so the run's report can wait under
/// that id while the cleanup runs.
pub(crate) const RESEARCH_CLEANUP_KIND: &str = "research_cleanup";

/// A periodic temp cleaner's row (see `crate::temp`); a leftover is terminalized, never resumed.
pub(crate) const TEMP_CLEANUP_KIND: &str = "temp_cleanup";

/// The suffix of the id a record's produced report is queued under. Deriving it from the record
/// is what lets `stop` withdraw a report with the same id it ends the work by.
const REPORT_SUFFIX: &str = "#report";

/// The `pending_jobs` id of the report `record` produced.
#[must_use]
pub(crate) fn report_id(record: &str) -> String {
    format!("{record}{REPORT_SUFFIX}")
}

/// Kinds whose row is the durable record of one handover; the SQL list every read and write
/// carries.
const RECORD_KINDS_SQL: &str = "'turn', 'chain', 'implement'";

/// Receipt-only kinds: no work hangs off the row, so the sweep and the purge own it.
const RECEIPT_KINDS_SQL: &str = "'turn', 'chain'";

/// The `WHERE` fragment keeping only work still able to move — a settled record is not work.
const ACTIVE_STATUSES_SQL: &str = "status NOT IN ('done', 'done_no_answer', 'stopped', 'failed')";

/// Open the record row a handover's id answers: the `jobs` row (kind `turn`) plus the roster row
/// naming the conversation that will hold its answer, written after the handover is durable and
/// before its work leaves, so a completion that arrives first cannot be missed.
pub(crate) async fn open_handover_record(
    id: &str,
    job: &AgentJob,
    target_agent_id: &str,
) -> Result<()> {
    let conn = &crate::session::store().conn;
    let now = db::now();
    // The schema the handover asked for, so the answer's shape derives from the ask.
    let extract_json = job
        .answer_extract()
        .map(serde_json::to_string)
        .transpose()
        .context("serialize the handover's jobs.extract")?;
    let tx = conn.begin_tx().await?;
    tx.execute(
        "INSERT INTO jobs (id, kind, status, task, workspace_name, user_name, channel, role, \
         retry_count, extract, suppressed, created_at, updated_at) \
         VALUES (?1, ?2, 'launched', ?3, ?4, ?5, ?6, ?7, 0, ?8, ?9, ?10, ?10) \
         ON CONFLICT (id) DO NOTHING",
        params![
            id,
            TURN_KIND,
            "",
            job.workspace_name.as_str(),
            job.user_name.as_str(),
            job.channel.as_str(),
            job.role.as_str(),
            extract_json,
            i64::from(job.suppressed),
            now,
        ],
    )
    .await
    .with_context(|| format!("failed to open the handover record {id}"))?;
    tx.execute(
        &format!("{AGENT_INSERT_SQL} ON CONFLICT DO NOTHING"),
        agent_params(id, target_agent_id, AgentKind::Turn, None, "", None),
    )
    .await
    .with_context(|| format!("failed to record the handover's conversation for {id}"))?;
    tx.commit().await?;
    Ok(())
}

/// Open a chain's record row: kind `chain`, keyed by the chain's id, with its length. A re-issued
/// identical chain re-arms the row it has. Only a chain re-arms its creation time.
pub(crate) async fn open_chain_record(chain: &crate::launch::Chain) -> Result<()> {
    let chain_steps = i64::try_from(chain.total()).ok();
    let now = db::now();
    let tx = crate::session::store().conn.begin_tx().await?;
    tx.execute(
        "INSERT INTO jobs (id, kind, status, task, workspace_name, user_name, channel, role, \
         retry_count, chain_steps, suppressed, created_at, updated_at) \
         VALUES (?1, ?2, 'launched', ?3, ?4, ?5, ?6, ?7, 0, ?8, ?9, ?10, ?10) \
         ON CONFLICT (id) DO NOTHING",
        params![
            chain.id.as_str(),
            CHAIN_KIND,
            chain.task.as_str(),
            chain.workspace.as_str(),
            chain.user.as_str(),
            chain.channel.as_str(),
            Role::Assistant.as_str(),
            chain_steps,
            i64::from(chain.suppressed),
            now.clone(),
        ],
    )
    .await
    .with_context(|| format!("failed to open the chain record {}", chain.id))?;
    // The re-arm, in the same tx: a run in flight must never show the previous run's answer, and
    // its roster row must claim the work is running again — `attach_conversation` is `ON CONFLICT
    // DO NOTHING`.
    tx.execute(
        "UPDATE jobs SET status = ?2, reason = NULL, answer = NULL, chain_steps = ?3, \
         suppressed = ?4, created_at = ?5, updated_at = ?5 WHERE id = ?1",
        params![
            chain.id.as_str(),
            Outcome::Running.as_str(),
            chain_steps,
            i64::from(chain.suppressed),
            now
        ],
    )
    .await
    .with_context(|| format!("failed to re-arm the chain record {}", chain.id))?;
    tx.execute(
        "UPDATE agents SET status = 'launched' WHERE job_id = ?1 AND kind = 'turn'",
        params![chain.id.as_str()],
    )
    .await
    .with_context(|| format!("failed to re-arm the chain's roster row {}", chain.id))?;
    tx.commit().await?;
    Ok(())
}

/// Name the conversation holding a record's answer — the chain's final step — and its schema. One
/// roster row per conversation, so a replayed finish is a no-op.
pub(crate) async fn attach_conversation(
    job_id: &str,
    agent_id: &str,
    extract: Option<&crate::extract::Extract>,
) -> Result<()> {
    let conn = &crate::session::store().conn;
    let tx = conn.begin_tx().await?;
    tx.execute(
        &format!("{AGENT_INSERT_SQL} ON CONFLICT DO NOTHING"),
        agent_params(job_id, agent_id, AgentKind::Turn, None, "", None),
    )
    .await
    .with_context(|| format!("failed to record the answer's conversation for {job_id}"))?;
    if let Some(extract) = extract {
        let extract_json =
            serde_json::to_string(extract).context("serialize the chain's jobs.extract")?;
        tx.execute(
            "UPDATE jobs SET extract = ?2 WHERE id = ?1",
            params![job_id, extract_json],
        )
        .await
        .with_context(|| format!("failed to record the answer's schema for {job_id}"))?;
    }
    tx.commit().await?;
    Ok(())
}

/// How long a settled record is kept after it settles, or after it was opened.
pub const RECORD_RETENTION_HOURS: i64 = 24;

/// What a record left `launched` by a stopped process is told.
const STOPPED_MID_FLIGHT: &str = "the product stopped before this handover's answer was delivered";

/// Records one delete removes: the store is one shared writer, so the sweep bounds itself.
const RECORD_PURGE_BATCH: i64 = 500;

/// The pause between batches, so a backlog cannot monopolise the connection.
const RECORD_PURGE_PAUSE: std::time::Duration = std::time::Duration::from_millis(50);

/// How long one sweep may keep deleting before yielding, checked between batches.
const RECORD_PURGE_BUDGET: std::time::Duration = std::time::Duration::from_secs(30);

/// A handover's acknowledgement: its own words plus the id it printed. An agent's own `dispatch` and
/// the `guest` address open no record, so they print no id.
#[must_use]
pub(crate) fn acknowledged(answer: String, id: Option<&str>) -> String {
    match id {
        Some(id) => format!("{answer} (job {id})"),
        None => answer,
    }
}

/// The clause an acknowledgement closes with: what becomes of the answer. A suppressed handover
/// promises nothing and points at the record's id instead.
#[must_use]
pub(crate) fn arrival(suppressed: bool, answer: &str, delivering: Option<&str>) -> String {
    match (suppressed, delivering) {
        (true, _) => format!("; nothing is delivered, and {answer} is readable by this job's id."),
        (false, Some(delivering)) => format!("; {delivering}."),
        (false, None) => ".".to_string(),
    }
}

/// Settle a `launched` record: what became of the handover, the reason when there is one, and the
/// answer it produced. Only a `launched` row moves, so a later turn under the same id cannot
/// overwrite a report already made.
///
/// The answer IS stored here because a script has no other addressable place to read its outcome;
/// it is the bare text the recipient would have received, never the conversation's payload with its
/// reasoning and replay frame. `selector` names the row — its id, or the conversation whose
/// roster names it — and the roster row naming the answering conversation is settled in the same
/// transaction, so a finished turn never claims the work is still running.
async fn settle_where(
    selector: &str,
    key: &str,
    state: Outcome,
    reason: Option<&str>,
    answer: Option<&str>,
) {
    let conn = &crate::session::store().conn;
    let tx = match conn.begin_tx().await {
        Ok(tx) => tx,
        Err(e) => return warn!(key, error = %e, "Failed to settle a handover's record"),
    };
    let settled = async {
        let moved = tx
            .execute(
                &format!(
                    "UPDATE jobs SET status = ?2, reason = ?3, answer = ?4, updated_at = ?5 \
                     WHERE {selector} AND status = 'launched' AND kind IN ({RECORD_KINDS_SQL})"
                ),
                params![key, state.as_str(), reason, answer, db::now()],
            )
            .await?;
        // Only a row that moved has a roster row to settle: an ordinary turn's id names no record,
        // and a settled record never moves twice.
        if moved > 0 {
            tx.execute(
                &format!(
                    "UPDATE agents SET status = ?2 WHERE kind = 'turn' AND status = 'launched' \
                     AND job_id IN (SELECT id FROM jobs WHERE {selector} \
                     AND kind IN ({RECORD_KINDS_SQL}))"
                ),
                params![key, state.as_str()],
            )
            .await?;
        }
        Ok::<(), anyhow::Error>(())
    }
    .await;
    if let Err(e) = settled {
        return warn!(key, error = %e, "Failed to settle a handover's record");
    }
    if let Err(e) = tx.commit().await {
        warn!(key, error = %e, "Failed to settle a handover's record");
    }
}

/// Settle the record row a handover's id names.
pub(crate) async fn settle_record(id: &str, state: Outcome, reason: Option<&str>) {
    settle_where("id = ?1", id, state, reason, None).await;
}

/// End a record a holder deliberately stopped: settle the row and its roster as stopped — whatever
/// a stop path already wrote, because a deliberate stop is the truth and a record that reads
/// `failed` after one lies. The stopped status is what refuses a report queued after the stop and a
/// handover never started; the caller withdraws the queued envelopes once this has succeeded
/// ([`withdraw_pending`]), so a failure here leaves the queue as it was.
pub(crate) async fn stop_record(id: &str, reason: &str) -> Result<()> {
    let conn = &crate::session::store().conn;
    let tx = conn.begin_tx().await?;
    tx.execute(
        "UPDATE jobs SET status = ?2, reason = ?3, updated_at = ?4 WHERE id = ?1",
        params![id, Outcome::Stopped.as_str(), reason, db::now()],
    )
    .await?;
    tx.execute(
        "UPDATE agents SET status = ?2 WHERE job_id = ?1 AND status = 'launched'",
        params![id, Outcome::Stopped.as_str()],
    )
    .await?;
    tx.commit().await?;
    Ok(())
}

/// Settle a record with the answer it produced; `None` means it finished with nothing to say.
pub(crate) async fn settle_record_answered(id: &str, state: Outcome, answer: Option<&str>) {
    settle_where("id = ?1", id, state, None, answer).await;
}

/// Settle the record whose conversation is `agent_id` — how a recovery settles its handover. Only a
/// recovery retry turn calls this, and only for a record whose envelope is already gone: settling
/// by conversation would end the handovers queued behind it.
pub(crate) async fn settle_conversation(
    agent_id: &str,
    state: Outcome,
    reason: Option<&str>,
    answer: Option<&str>,
) {
    settle_where(
        "id IN (SELECT job_id FROM agents WHERE agent_id = ?1) \
         AND id NOT IN (SELECT id FROM pending_jobs)",
        agent_id,
        state,
        reason,
        answer,
    )
    .await;
}

/// A refused handover has no answer coming, so its record must not read as launched.
pub(crate) async fn settle_dropped(pending_job_id: Option<&str>, reason: &str) {
    if let Some(id) = pending_job_id {
        settle_record(id, Outcome::Failed, Some(reason)).await;
    }
}

/// Whether the handover whose answering conversation is `agent_id` asked for no delivery — how the
/// caller's choice survives into a recovery retry. The record is the newest one naming this
/// conversation whose message has landed and which is still running.
pub(crate) async fn suppressed_for_conversation(agent_id: &str) -> Result<bool> {
    let suppressed = crate::session::store()
        .conn
        .query_optional(
            "SELECT suppressed FROM jobs WHERE id = (SELECT job_id FROM agents WHERE \
             agent_id = ?1 AND kind = 'turn' AND job_id NOT IN (SELECT id FROM pending_jobs) \
             ORDER BY rowid DESC LIMIT 1) AND status = 'launched'",
            params![agent_id],
            |row| row.get::<i64>(0),
        )
        .await
        .context("read a record's delivery choice by its conversation")?;
    Ok(suppressed.is_some_and(|suppressed| suppressed != 0))
}

/// The last assistant message of the conversations this record dispatched, created after it was
/// opened. COMPLETION PROBE only: a record keeps the bare text, not the payload.
async fn record_answer(id: &str, created_at: &str) -> Result<Option<String>> {
    let answer = crate::session::store()
        .conn
        .query_optional(
            "SELECT content FROM sessions WHERE role = 'assistant' AND created_at > ?2 AND agent_id \
             IN (SELECT agent_id FROM agents WHERE job_id = ?1) ORDER BY id DESC LIMIT 1",
            params![id, created_at],
            |row| row.get::<String>(0),
        )
        .await
        .context("read a record's answer from its conversation")?;
    Ok(answer.filter(|answer| !answer.trim().is_empty()))
}

/// The one existence probe: does the row answering `question` still exist? `None` is a read that
/// failed, which proves nothing — the caller decides which side to take.
async fn row_answers(
    question: &str,
    sql: &str,
    params: impl IntoParams + Send + 'static,
) -> Option<bool> {
    match crate::session::store()
        .conn
        .query_optional(sql, params, |_| Ok::<(), anyhow::Error>(()))
        .await
    {
        Ok(found) => Some(found.is_some()),
        Err(e) => {
            warn!(error = %e, question, "Could not read a record's row while settling it");
            None
        }
    }
}

/// The question [`row_answers`] asks about a queued envelope, and the statement answering it.
const QUEUED_ENVELOPE_QUESTION: &str = "does a queued envelope still stand";
const QUEUED_ENVELOPE_SQL: &str = "SELECT 1 FROM pending_jobs WHERE id = ?1 LIMIT 1";

/// Settle every record a previous process left `launched`: done when the conversation holds the
/// answer, failed when it never got one, left alone while its work still stands. Runs BEFORE the
/// boot replay, so a drained handover is completed by it.
pub async fn settle_interrupted_records() {
    // Only the receipt kinds: an `implement` row is work, and the boot scan after this sweep
    // resumes it.
    let rows = match crate::session::store()
        .conn
        .query(
            &format!(
                "SELECT id, chain_steps, created_at FROM jobs WHERE status = 'launched' AND \
                 kind IN ({RECEIPT_KINDS_SQL})"
            ),
            params![],
        )
        .await
    {
        Ok(rows) => rows,
        Err(e) => {
            warn!(error = %e, "Failed to read interrupted command-line dispatch records");
            return;
        }
    };
    for row in rows {
        let Ok(id) = row.get::<String>(0) else {
            continue;
        };
        let chain_steps = row
            .get::<Option<i64>>(1)
            .ok()
            .flatten()
            .and_then(|steps| usize::try_from(steps).ok());
        let created_at = row.get::<String>(2).unwrap_or_default();
        match record_answer(&id, &created_at).await {
            Ok(Some(_)) => {
                settle_record(&id, Outcome::Done, None).await;
                continue;
            }
            Ok(None) => {}
            Err(_) => continue,
        }
        let in_flight = match chain_steps {
            Some(steps) => chain_has_records(&id, 1..=steps).await != Some(false),
            // A message that landed unanswered is dead-session recovery's to answer, and its answer
            // settles this record; failing a record either will answer would contradict the
            // conversation.
            None => {
                match row_answers(
                    "does a handover's conversation still stand",
                    "SELECT 1 FROM sessions WHERE role = 'user' AND created_at > ?2 AND agent_id \
                     IN (SELECT agent_id FROM agents WHERE job_id = ?1) LIMIT 1",
                    params![id.as_str(), created_at.as_str()],
                )
                .await
                {
                    // The message never landed: only its queued envelope can still answer it, and a
                    // failed read proves nothing — both leave the record alone.
                    Some(false) => row_answers(
                        QUEUED_ENVELOPE_QUESTION,
                        QUEUED_ENVELOPE_SQL,
                        params![id.as_str()],
                    )
                    .await
                    .unwrap_or(true),
                    Some(true) | None => true,
                }
            }
        };
        if !in_flight {
            settle_record(&id, Outcome::Failed, Some(STOPPED_MID_FLIGHT)).await;
        }
    }
}

/// Delete records past their retention: settled before `cutoff`, or opened before it and never
/// settled — `updated_at` moves on both, so one bound covers each. A launched [`IMPLEMENT_KIND`]
/// row is work, so it stays. `cutoff` is an RFC 3339 timestamp, the shape `db::now()` writes.
pub async fn purge_expired_records(cutoff: String) -> Result<u64> {
    let conn = &crate::session::store().conn;
    let deadline = std::time::Instant::now() + RECORD_PURGE_BUDGET;
    let mut total = 0u64;
    loop {
        // Turso 0.8.3 cannot parse `DELETE … LIMIT`, so the bound is an id subquery. `agents` rows
        // go with the job's own (the schema's cascade).
        let deleted = conn
            .execute(
                &format!(
                    "DELETE FROM jobs WHERE id IN (SELECT id FROM jobs WHERE \
                     (kind IN ({RECEIPT_KINDS_SQL}) OR status <> 'launched') AND \
                     kind IN ({RECORD_KINDS_SQL}) AND updated_at < ?1 LIMIT ?2)"
                ),
                params![cutoff.as_str(), RECORD_PURGE_BATCH],
            )
            .await
            .context("delete expired command-line dispatch records")?;
        total += deleted;
        if deleted == 0 || std::time::Instant::now() >= deadline {
            break;
        }
        // A drain or a stop ends the sweep between batches rather than through cancellation: the
        // next one starts where this left off.
        if !crate::shutdown::sleep_or_shutdown_or_drain(RECORD_PURGE_PAUSE).await {
            break;
        }
    }
    Ok(total)
}

/// Checkpoint a job row: bump retry_count and touch `updated_at`, the purge's recency key.
async fn checkpoint_job(conn: &Connection, id: &str, retry_count: i64) -> Result<()> {
    let status = Outcome::Running;
    let now = db::now();
    conn.execute(
        "UPDATE jobs SET status = ?1, retry_count = ?2, updated_at = ?3 WHERE id = ?4",
        params![status.as_str(), retry_count, now, id],
    )
    .await
    .with_context(|| format!("failed to checkpoint job {id}"))?;
    Ok(())
}

/// Write one agent's terminal outcome per-agent at round collection — no read-modify-write.
pub(crate) async fn write_agent_outcome(
    conn: &Connection,
    job_id: &str,
    agent_id: &str,
    status: Outcome,
    outcome: Option<&str>,
) -> Result<()> {
    conn.execute(
        "UPDATE agents SET status = ?1, outcome = ?2 WHERE job_id = ?3 AND agent_id = ?4",
        params![status.as_str(), outcome, job_id, agent_id],
    )
    .await
    .with_context(|| format!("failed to write agent outcome for {agent_id}"))?;
    Ok(())
}

/// What a round's completion decided about its result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QueueOutcome {
    /// The envelope is queued (a record kind keeps its row as the record).
    Queued,
    /// The round's own row was already gone, so nothing was queued and the result is dropped.
    RoundGone,
    /// The round's cancel fired while its result was written: the row stays for the sweep, the
    /// result is dropped.
    Cancelled,
}

/// Complete a job whose result is a durable envelope in ONE tx: INSERT pending_jobs (id = source
/// jobs.id), settle a record kind with the round's verdict, DELETE other kinds' rows. A failed
/// INSERT rolls back and keeps the round's row, so a boot resume delivers again — a caller that
/// waits for the result releases that row instead (it is the wait's proof of work), and
/// [`QueueOutcome`] says what became of the result.
pub(crate) async fn complete_job_with_envelope(
    conn: &Connection,
    job_id: &str,
    envelope: &AgentJob,
    recorded: Option<&str>,
    answer: Option<&str>,
) -> Result<QueueOutcome> {
    let now = db::now();
    let tx = conn.begin_tx().await?;
    // The round's row is what keeps its result wanted: an envelope that outlived it would reach
    // whatever run holds the address next. Both writers serialize on the one connection, so a
    // missing row is a decision already taken.
    if tx
        .query("SELECT 1 FROM jobs WHERE id = ?1", params![job_id])
        .await
        .with_context(|| format!("read the round {job_id} before queueing its result"))?
        .is_empty()
    {
        tx.rollback().await?;
        return Ok(QueueOutcome::RoundGone);
    }
    // A caller that asked for no delivery gets none: nothing is queued, so no restart can deliver
    // it. The record still settles — suppressing delivery is not a failure.
    if !envelope.suppressed {
        tx.execute(
            PENDING_JOB_INSERT_SQL,
            pending_job_params(job_id, envelope, recorded, &now).context("serialize envelope")?,
        )
        .await
        .with_context(|| format!("failed to persist envelope for job {job_id}"))?;
    }
    // The pending row is the durable record for an envelope kind, so the job row goes with it; a
    // record kind stays, settled with the round's verdict and its answer, and is purged later.
    tx.execute(
        &format!(
            "UPDATE jobs SET status = COALESCE((SELECT status FROM agents WHERE job_id = ?1 \
             AND status <> 'launched' LIMIT 1), ?2), reason = (SELECT outcome FROM agents WHERE \
             job_id = ?1 AND status IN ('failed', 'stopped') LIMIT 1), answer = ?4, updated_at = ?3 \
             WHERE id = ?1 AND kind IN ({RECORD_KINDS_SQL})"
        ),
        params![job_id, Outcome::Done.as_str(), now, answer],
    )
    .await
    .with_context(|| format!("failed to settle job {job_id}"))?;
    // This path settles the record from the roster, so it also settles the roster row.
    tx.execute(
        "UPDATE agents SET status = (SELECT status FROM jobs WHERE id = ?1) \
         WHERE job_id = ?1 AND kind = 'turn' AND status = 'launched'",
        params![job_id],
    )
    .await
    .with_context(|| format!("failed to settle the roster row of job {job_id}"))?;
    tx.execute(
        &format!("DELETE FROM jobs WHERE id = ?1 AND kind NOT IN ({RECORD_KINDS_SQL})"),
        params![job_id],
    )
    .await
    .with_context(|| format!("failed to terminalize job {job_id}"))?;
    // Manual-cancel gate INSIDE the tx: the tx holds the single-writer lock, so a cancel that fired
    // after the caller's pre-completion check is still seen here and rolls back. Kinds with no
    // cancel signal (a worker round) complete unbounded.
    if crate::stop::cancelled(job_id) {
        tracing::info!(job = %job_id, "Job completion rolled back — run manually cancelled");
        tx.rollback().await?;
        return Ok(QueueOutcome::Cancelled);
    }
    tx.commit().await?;
    Ok(QueueOutcome::Queued)
}

/// COMPLETE a durable analyze/research job in one tx: INSERT the pending_jobs envelope (id = job
/// id) and DELETE the jobs row. `custom` is the calling role's launch, `target` the dispatching
/// session, `answer` the bare answer stored on a record kind. The returned envelope carries
/// `pending_job_id` when the row persisted and none when nothing was queued, so the caller routes
/// it or not at all.
#[expect(clippy::too_many_arguments)]
pub(crate) async fn complete_durable_job(
    job_id: &str,
    content: String,
    kind: MessageKind,
    caller_role: Role,
    user_name: &str,
    channel: &str,
    workspace_name: &str,
    custom: Option<crate::Launch>,
    target: Option<&str>,
    answer: Option<&str>,
    suppressed: bool,
) -> AgentJob {
    let mut envelope = AgentJob {
        content,
        workspace_name: workspace_name.to_string(),
        user_name: user_name.to_string(),
        channel: channel.to_string(),
        kind,
        role: caller_role,
        reply_target: None,
        pending_job_id: Some(job_id.to_string()),
        pause_notice_id: None,
        originating_workspace: None,
        custom_role: custom,
        reply_to_custom: None,
        urgent: false,
        extract: None,
        suppressed,
    };
    // A round that ended first queues nothing. A failed INSERT keeps the round's row so the boot
    // resume delivers again — except for a waiting session, whose row is released here.
    let address = delivery_target(&envelope, target);
    match complete_job_with_envelope(
        &crate::session::store().conn,
        job_id,
        &envelope,
        target,
        answer,
    )
    .await
    {
        Ok(QueueOutcome::Queued) => {}
        Ok(QueueOutcome::RoundGone) => {
            envelope.pending_job_id = None;
            tracing::info!(
                job = %job_id,
                "Round ended before its result was queued — dropped",
            );
        }
        Ok(QueueOutcome::Cancelled) => {
            envelope.pending_job_id = None;
            tracing::info!(
                job = %job_id,
                "Round cancelled while its result was written — dropped",
            );
        }
        Err(e) => {
            envelope.pending_job_id = None;
            tracing::warn!(job = %job_id, error = %e, "Could not queue a round's result");
            if is_awaited_result(&envelope, &address)
                && let Err(e) = terminalize_job(&crate::session::store().conn, job_id).await
            {
                tracing::warn!(job = %job_id, error = %e, "Failed to release the round");
            }
        }
    }
    envelope
}

/// Terminalize a job: DELETE the row — CASCADE removes the roster and child rows. Envelope kinds
/// are terminal only when the row is gone; the pending row IS the durable record.
pub(crate) async fn terminalize_job(conn: &Connection, job_id: &str) -> Result<()> {
    conn.execute("DELETE FROM jobs WHERE id = ?1", params![job_id])
        .await
        .context("terminalize job")?;
    Ok(())
}

/// Delete the queued envelopes under `ids`, answering how many there were. A record's produced and
/// undelivered result and report are withdrawn with it, so a consumer refuses the copy already in
/// an inbox ([`envelope_wanted`]).
pub(crate) async fn withdraw_pending(conn: &Connection, ids: &[String]) -> Result<u64> {
    if ids.is_empty() {
        return Ok(0);
    }
    let values: Vec<Value> = ids.iter().map(|id| Value::from(id.as_str())).collect();
    conn.execute(
        &format!(
            "DELETE FROM pending_jobs WHERE id IN ({})",
            db::sql_in_placeholders(values.len())
        ),
        values,
    )
    .await
    .context("withdraw queued envelopes")
}

/// The ids a chain's steps' reports are queued under — every step it could have run.
#[must_use]
pub(crate) fn chain_report_ids(chain_id: &str) -> Vec<String> {
    (1..=crate::launch::MAX_STEPS)
        .map(|step| report_id(&crate::launch::record_id(chain_id, step)))
        .collect()
}

/// Whether an envelope still wants delivering: one made durable under a row is delivered only while
/// that row exists, so a `stop` that deleted it withdraws the copy already sitting in an inbox. A
/// record's own handover — the envelope made durable under the record's id — and the reports that
/// name it are refused too once the record reads `stopped`, so one that outlives the withdrawal (a
/// report queued after the stop, a handover that raced it) never arrives either. An envelope never
/// made durable has no row to ask. A store read fault is a broken database, not a verdict: it is
/// logged and the envelope is let through.
pub(crate) async fn envelope_wanted(job: &AgentJob) -> bool {
    let Some(id) = job.pending_job_id.as_deref() else {
        return true;
    };
    let record = report_of(id).unwrap_or(id);
    let record = crate::launch::record_parts(record).map_or(record, |(chain_id, _)| chain_id);
    match crate::session::store()
        .conn
        .query_optional(
            "SELECT EXISTS(SELECT 1 FROM pending_jobs WHERE id = ?1) \
             AND NOT EXISTS(SELECT 1 FROM jobs WHERE id = ?2 AND status = ?3)",
            params![id, record, Outcome::Stopped.as_str()],
            |row| row.get::<i64>(0),
        )
        .await
    {
        Ok(wanted) => wanted.is_some_and(|wanted| wanted != 0),
        Err(e) => {
            error!(pending_job = %id, error = %e, "could not read a queued envelope — delivering it");
            true
        }
    }
}

/// The record a report envelope reports on — the id [`report_id`] derived it from.
#[must_use]
fn report_of(id: &str) -> Option<&str> {
    id.strip_suffix(REPORT_SUFFIX)
}

/// Where [`cleanup_asker`] reads a run's stored asker: the connection, or the guard inside the
/// cancel handoff's own transaction, so the read is atomic with the handoff's delete and insert.
pub(crate) enum AskSource<'a, 'b> {
    Conn(&'a Connection),
    Tx(&'a TxGuard<'b>),
}

impl AskSource<'_, '_> {
    /// The stored asker of `run_id`: the target of a result still queued under its id, else the
    /// run's own caller while its row stands.
    async fn stored(&self, run_id: &str) -> anyhow::Result<Option<String>> {
        const SQL: &str = "SELECT COALESCE((SELECT target_agent_id FROM pending_jobs WHERE id = ?1), \
                           (SELECT caller_agent_id FROM jobs WHERE id = ?1))";
        match self {
            Self::Conn(conn) => conn
                .query_optional(SQL, params![run_id], |row| row.get::<Option<String>>(0))
                .await
                .map(Option::flatten),
            Self::Tx(tx) => tx
                .query_map_strict(SQL, params![run_id], |row| row.get::<Option<String>>(0))
                .await
                .map(|mut rows| rows.pop().flatten()),
        }
    }
}

/// The asker a run's cleanup row inherits, so the same id stays the same holder's when the run's
/// row gives way to its cleanup pass: `known` — the delivery target the caller already computed —
/// else the run's stored asker ([`AskSource`]).
pub(crate) async fn cleanup_asker(
    source: AskSource<'_, '_>,
    run_id: &str,
    known: Option<&str>,
) -> Option<String> {
    if let Some(known) = known {
        return Some(known.to_string());
    }
    match source.stored(run_id).await {
        Ok(asker) => asker,
        Err(e) => {
            error!(job = %run_id, error = %e, "could not read a run's asker — its cleanup row names none");
            None
        }
    }
}

/// The envelope queued for `id` with its address. An unparsable envelope answers `None`.
pub(crate) async fn pending_envelope(
    conn: &Connection,
    id: &str,
) -> Result<Option<(AgentJob, String)>> {
    let raw = conn
        .query_optional(
            "SELECT envelope, target_agent_id FROM pending_jobs WHERE id = ?1",
            params![id],
            |r| Ok::<_, anyhow::Error>((r.get::<String>(0)?, r.get::<String>(1)?)),
        )
        .await
        .context("read a queued result")?;
    let Some((raw, target)) = raw else {
        return Ok(None);
    };
    match serde_json::from_str(&raw) {
        Ok(job) => Ok(Some((job, target))),
        Err(e) => {
            tracing::debug!(
                pending_job = %id,
                error = %e,
                "Queued envelope unreadable — nothing to honour",
            );
            Ok(None)
        }
    }
}

/// The analysis results queued for a waiting session, oldest first, as `(row id, content)`.
pub(crate) async fn pending_analysis_results(
    target_agent_id: &str,
) -> Result<Vec<(String, String)>> {
    let rows = crate::session::store()
        .conn
        .query(
            "SELECT id, target_agent_id, envelope, created_at FROM pending_jobs \
             WHERE target_agent_id = ?1 ORDER BY created_at, id",
            params![target_agent_id],
        )
        .await
        .context("list a session's queued results")?;
    let rows: Vec<PendingJobRow> = rows.iter().map(pending_row_from).collect::<Result<_>>()?;
    Ok(rows
        .into_iter()
        .filter_map(|row| {
            let job: AgentJob = serde_json::from_str(&row.envelope).ok()?;
            is_awaited_result(&job, target_agent_id).then_some((row.id, job.content))
        })
        .collect())
}

/// The rounds a waiting session dispatched that have not ended yet.
pub(crate) async fn outstanding_rounds(target_agent_id: &str) -> Result<usize> {
    let count = crate::session::store()
        .conn
        .query_optional(
            "SELECT COUNT(*) FROM jobs WHERE target_agent_id = ?1 AND status = 'launched'",
            params![target_agent_id],
            |r| r.get::<i64>(0),
        )
        .await
        .context("count a session's outstanding rounds")?;
    Ok(count
        .and_then(|count| usize::try_from(count).ok())
        .unwrap_or(0))
}

/// End every round a session dispatched: fire its cancel, stop its agents, remove its rows.
async fn cancel_rounds_for_session(target_agent_id: &str) -> Result<usize> {
    let conn = &crate::session::store().conn;
    let rows: Vec<(String, String)> = conn
        .query(
            "SELECT id, kind FROM jobs WHERE target_agent_id = ?1 AND status = 'launched'",
            params![target_agent_id],
        )
        .await
        .context("list a session's rounds to cancel")?
        .iter()
        .filter_map(|row| Some((row.get::<String>(0).ok()?, row.get::<String>(1).ok()?)))
        .collect();
    for (id, kind) in &rows {
        // A deep run owns its folder until its own cancelled-exit handoff.
        if kind == RESEARCH_KIND {
            crate::research_cancel::cancel_research_run(id).await;
            continue;
        }
        crate::stop::fire(id);
        crate::agent::registry::AGENT_REGISTRY
            .cancel_by_parent_key(&crate::agent::registry::ParentKey::AnalyzeRound(id.clone()));
        crate::agent::registry::NON_AGENT_CALLS
            .remove_by_parent_key(&crate::agent::registry::ParentKey::AnalyzeRound(id.clone()));
        if let Err(e) = delete_round_rows(conn, id).await {
            warn!(round = %id, error = %e, "Failed to delete a cancelled round's rows — ending the rest");
        }
    }
    Ok(rows.len())
}

/// The one delete of a durable record, by exact id, in the caller's transaction: the envelope
/// queued under its own id first (the boot replay would otherwise deliver it), then its `jobs` row.
/// A report queued for the record's asker is NOT dropped here — a chain deletes each step's row the
/// moment that step's answer is handed on, so dropping reports here would withdraw the answer it
/// just delivered. `stop` withdraws a report by its own id.
pub(crate) async fn delete_records_tx(tx: &crate::db::TxGuard<'_>, ids: &[Value]) -> Result<()> {
    tx.execute(
        &format!(
            "DELETE FROM pending_jobs WHERE id IN ({})",
            db::sql_in_placeholders(ids.len())
        ),
        ids.to_vec(),
    )
    .await
    .context("delete the durable record's queued envelope")?;
    tx.execute(
        &format!(
            "DELETE FROM jobs WHERE id IN ({})",
            db::sql_in_placeholders(ids.len())
        ),
        ids.to_vec(),
    )
    .await
    .context("delete the durable record from jobs")?;
    Ok(())
}

pub(crate) async fn delete_records(conn: &Connection, ids: &[Value]) -> Result<()> {
    let tx = conn.begin_tx().await?;
    delete_records_tx(&tx, ids).await?;
    tx.commit().await?;
    Ok(())
}

pub(crate) async fn delete_round_rows(conn: &Connection, job_id: &str) -> Result<()> {
    delete_records(conn, &[Value::from(job_id)]).await
}

// Sync caller-owned jobs are never purged by time — only /clear or workspace deletion.

/// /clear or a session-row delete abandons the session's unfinished sync jobs first.
#[expect(clippy::cast_possible_truncation)] // u64 row count fits usize on all supported targets
pub(crate) async fn abandon_session_jobs(caller_agent_id: &str) -> Result<usize> {
    let conn = &crate::session::store().conn;
    let deleted = conn
        .execute(
            "DELETE FROM jobs WHERE mode = 'sync' AND caller_agent_id = ?1",
            params![caller_agent_id],
        )
        .await
        .context("abandon session sync jobs")?;
    info!(
        caller_agent_id,
        count = deleted,
        "abandoned session sync jobs"
    );
    Ok(deleted as usize)
}

/// Atomic cancel handoff: DELETE the research job row and its pending envelope, INSERT the
/// `research_cleanup` row reusing id == run_id, in ONE tx — the folder cannot be orphaned. The pass
/// inherits the run's asker the way [`crate::research_cleanup::create_cleanup_job_row`] does
/// ([`cleanup_asker`]), read inside that same tx, so the same id is the same holder's before and
/// after the handoff.
pub(crate) async fn transition_research_to_cleanup(
    conn: &Connection,
    run_id: &str,
    cleanup_task: &str,
    workspace_name: &str,
    known_asker: Option<&str>,
) -> Result<()> {
    let tx = conn.begin_tx().await?;
    let asker = cleanup_asker(AskSource::Tx(&tx), run_id, known_asker).await;
    delete_records_tx(&tx, &[Value::from(run_id)]).await?;
    insert_job_tx(
        &tx,
        run_id,
        cleanup_task,
        workspace_name,
        "",
        "",
        Role::Sanitation,
        &[NewAgent {
            agent_id: crate::address::AgentAddress::cleanup(run_id).id(),
            kind: AgentKind::Sanitation,
            idx: None,
            task: cleanup_task.to_string(),
        }],
        &SpawnChild::ResearchCleanup,
        Dispatch {
            dispatcher: asker.as_deref(),
            ..Default::default()
        },
    )
    .await?;
    tx.commit().await?;
    Ok(())
}

/// Cancel the workspace's research runs before its workspace row goes: fire each cancel signal,
/// cancel its agents, hand off the cleanup; remaining rows go with the CALLER's tx. Known race: the
/// async handoff still uses the in-memory [`Workspace`], so the folder is freed.
pub(crate) async fn abandon_workspace_research_runs(workspace_name: &str) -> Result<usize> {
    let conn = &crate::session::store().conn;
    let research_rows = conn
        .query(
            "SELECT id FROM jobs WHERE workspace_name = ?1 AND kind IN (?2, ?3)",
            params![workspace_name, RESEARCH_KIND, RESEARCH_CLEANUP_KIND],
        )
        .await
        .context("list research jobs for workspace abandon")?;
    let mut cancelled = 0usize;
    for row in &research_rows {
        let id: String = row.get(0)?;
        crate::research_cancel::cancel_research_run(&id).await;
        cancelled += 1;
    }
    Ok(cancelled)
}

// A sync implement job is owned by the caller session that launched it (`caller_agent_id` = its
// session pin); the JOBS ROW is the truth.

/// Launched sync implement jobs owned by `caller_agent_id`, newest first, awaiting the caller's
/// resume step. No freshness gate: only explicit abandon drops one, and the caller scopes its
/// BINDING to its own dangling frame ([`JobRow::created_at`]).
pub(crate) async fn find_owned_launched_jobs(
    conn: &Connection,
    caller_agent_id: &str,
) -> Result<Vec<JobRow>> {
    let rows = conn
        .query(
            &format!(
                "SELECT {JOB_COLUMNS} FROM jobs j \
                 WHERE j.caller_agent_id = ?1 AND j.kind = '{IMPLEMENT_KIND}' \
                   AND j.status = 'launched' AND j.mode = 'sync' \
                 ORDER BY j.created_at DESC"
            ),
            params![caller_agent_id],
        )
        .await
        .context("find owned launched jobs")?;
    rows.iter().map(job_row_from).collect()
}

// A phase job's `kind` is the ticket's current phase; `tickets.phase` is the sole running truth.

/// A phase job id (kind = phase, ticket_id set).
#[derive(Debug, Clone)]
pub(crate) struct TicketJobRow {
    pub id: String,
}

fn ticket_job_row_from(row: &Row) -> anyhow::Result<TicketJobRow> {
    Ok(TicketJobRow { id: row.get(0)? })
}

pub(crate) async fn find_phase_job(
    conn: &Connection,
    ticket_id: &str,
    phase: TicketPhase,
) -> Result<Option<TicketJobRow>> {
    conn.query_optional_cached(
        "SELECT id FROM jobs \
         WHERE ticket_id = ?1 AND kind = ?2 AND status = 'launched' LIMIT 1",
        params![ticket_id, phase.as_ref()],
        ticket_job_row_from,
    )
    .await
    .context("find ticket phase job")
}

/// Terminalize every launched phase job for a ticket (idempotent), ending its stages too.
pub(crate) async fn complete_ticket_phase_jobs(conn: &Connection, ticket_id: &str) -> Result<()> {
    // Read the stage sessions before the rows go (a roster cascades with its job); a failed read
    // costs the cleanup only.
    let stages = match stage_sessions(conn, ticket_id).await {
        Ok(stages) => stages,
        Err(e) => {
            warn!(ticket = %ticket_id, error = %e, "Failed to read a ticket's stage sessions");
            Vec::new()
        }
    };
    let rows = conn
        .query(
            "SELECT id FROM jobs WHERE ticket_id = ?1 AND status = 'launched'",
            params![ticket_id],
        )
        .await
        .context("find ticket phase jobs for completion")?;
    for row in rows {
        terminalize_job(conn, &row.get::<String>(0)?).await?;
    }
    end_sessions(stages).await;
    Ok(())
}

/// Every session of `ticket_id`'s stages: its phase jobs' roster members plus rounds and results
/// addressed to it.
async fn stage_sessions(conn: &Connection, ticket_id: &str) -> Result<Vec<String>> {
    let mut sessions: Vec<String> = conn
        .query(
            "SELECT DISTINCT a.agent_id FROM agents a JOIN jobs j ON j.id = a.job_id \
             WHERE j.ticket_id = ?1",
            params![ticket_id],
        )
        .await
        .context("read a ticket's stage sessions")?
        .iter()
        .filter_map(|row| row.get::<String>(0).ok())
        .collect();
    // A round or a queued result outlives its phase job, and only the parsed address proves the
    // ticket (an id may carry `_`).
    let rows = conn
        .query(
            "SELECT target_agent_id FROM jobs WHERE target_agent_id IS NOT NULL \
             UNION SELECT target_agent_id FROM pending_jobs \
             WHERE target_agent_id IS NOT NULL",
            params![],
        )
        .await
        .context("list the sessions holding durable work")?;
    for row in &rows {
        let Ok(id) = row.get::<String>(0) else {
            continue;
        };
        if let Some(crate::address::AgentAddress::Ticket { ticket, .. }) =
            crate::address::AgentAddress::parse(&id)
            && ticket == ticket_id
        {
            sessions.push(id);
        }
    }
    sessions.sort_unstable();
    sessions.dedup();
    Ok(sessions)
}

/// End one stage session: cancel its rounds and remove its queued results.
pub(crate) async fn end_stage_session(agent_id: &str) {
    match cancel_rounds_for_session(agent_id).await {
        Ok(0) => {}
        Ok(cancelled) => info!(
            agent_id = %agent_id,
            cancelled,
            "Stage ended — its analysis rounds were cancelled",
        ),
        Err(e) => warn!(
            agent_id = %agent_id,
            error = %e,
            "Failed to cancel a finished stage's analysis rounds",
        ),
    }
    if let Err(e) = delete_pending_jobs_for(agent_id).await {
        warn!(
            agent_id = %agent_id,
            error = %e,
            "Failed to remove a finished stage's queued results",
        );
    }
}

/// End every stage of `ticket_id`: a stage that ended with no live observer leaves rounds and
/// results a later run would consume as fresh findings.
pub(crate) async fn end_ticket_stages(conn: &Connection, ticket_id: &str) -> Result<()> {
    end_sessions(stage_sessions(conn, ticket_id).await?).await;
    Ok(())
}

async fn end_sessions(sessions: Vec<String>) {
    for session in sessions {
        end_stage_session(&session).await;
    }
}

/// Update the phase job's stored `task`; dispatch re-derives its prompt from live state.
pub(crate) async fn update_phase_job_task(
    conn: &Connection,
    job_id: &str,
    task: &str,
) -> Result<()> {
    conn.execute(
        "UPDATE jobs SET task = ?2, updated_at = ?3 WHERE id = ?1",
        params![job_id, task, db::now()],
    )
    .await
    .context("update ticket phase job task")?;
    Ok(())
}

/// Record the profile a verification round started on, so a resumed round keeps its settings.
pub(crate) async fn set_round_profile(job_id: &str, profile: &str) -> Result<()> {
    let conn = &crate::session::store().conn;
    conn.execute(
        "UPDATE jobs SET round_profile = ?2, updated_at = ?3 WHERE id = ?1",
        params![job_id, profile, db::now()],
    )
    .await
    .context("record the round's profile")?;
    Ok(())
}

/// The profile a verification round started on; `None` means the caller reads the live one.
pub(crate) async fn round_profile(job_id: &str) -> Result<Option<String>> {
    let conn = &crate::session::store().conn;
    let stored = conn
        .query_optional(
            "SELECT round_profile FROM jobs WHERE id = ?1",
            params![job_id],
            |row| row.get::<Option<String>>(0),
        )
        .await
        .context("read the round's profile")?;
    Ok(stored.flatten())
}

/// Upsert a job-bound roster row for a running stage agent — the active-agent marker that replaces
/// `tickets.assigned_to`. Keyed on (job_id, agent_id), so the NULL-seat engineer anchor stays
/// distinct. The insert half is [`AGENT_INSERT_SQL`], which creates `launched`.
pub(crate) async fn upsert_job_agent(
    conn: &Connection,
    job_id: &str,
    agent_id: &str,
    kind: AgentKind,
    role_name: Option<&str>,
    status: Outcome,
) -> Result<()> {
    let insert = format!("{AGENT_INSERT_SQL} ON CONFLICT(job_id, agent_id) DO NOTHING");
    conn.upsert_row(
        "UPDATE agents SET status = ?1, role_name = ?4 WHERE job_id = ?2 AND agent_id = ?3",
        || params![status.as_str(), job_id, agent_id, role_name],
        &insert,
        agent_params(job_id, agent_id, kind, None, "", role_name),
    )
    .await
    .with_context(|| format!("failed to upsert job agent {agent_id} for job {job_id}"))?;
    Ok(())
}

/// List the running agent ids for a ticket — drives comment routing.
pub(crate) async fn list_running_agents_for_ticket(
    conn: &Connection,
    ticket_id: &str,
) -> Result<Vec<String>> {
    let rows = conn
        .query(
            "SELECT a.agent_id FROM agents a \
             JOIN jobs j ON j.id = a.job_id \
             WHERE j.ticket_id = ?1 AND a.status = 'launched'",
            params![ticket_id],
        )
        .await
        .context("list running agents for ticket")?;
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        out.push(row.get::<String>(0)?);
    }
    Ok(out)
}

/// True when a job has a currently-running agent — the re-dispatch guard.
pub(crate) async fn job_has_launched_agents(conn: &Connection, job_id: &str) -> Result<bool> {
    Ok(conn
        .query_optional_cached(
            "SELECT 1 FROM agents WHERE job_id = ?1 AND status = 'launched' LIMIT 1",
            params![job_id],
            |_| Ok::<_, anyhow::Error>(1_i64),
        )
        .await?
        .is_some())
}

// An interrupted parallel round is resumable from its roster: not-Done slots re-run with their
// stored `task`.

/// Mark a phase job's stale `launched` rows `failed` so the re-dispatch guard sees no running
/// agents, keeping them and their tasks for a slot-resume (unlike
/// [`clear_launched_agents_for_job`]).
pub(crate) async fn interrupt_phase_job_roster(conn: &Connection, job_id: &str) -> Result<()> {
    conn.execute(
        "UPDATE agents SET status = 'failed' WHERE job_id = ?1 AND status = 'launched'",
        params![job_id],
    )
    .await
    .context("mark interrupted phase roster rows failed")?;
    Ok(())
}

/// Re-arm a resumed round's not-Done slots as `launched`: the running signal blocks a concurrent
/// re-drive. Touches `updated_at`, which the purge keys off.
pub(crate) async fn rearm_roster_launched(
    conn: &Connection,
    job_id: &str,
    agent_ids: &[String],
) -> Result<()> {
    if agent_ids.is_empty() {
        return Ok(());
    }
    let placeholders = db::sql_in_placeholders(agent_ids.len());
    let mut params: Vec<Value> = vec![job_id.into()];
    params.extend(agent_ids.iter().map(|id| Value::from(id.as_str())));
    conn.execute(
        &format!(
            "UPDATE agents SET status = 'launched' WHERE job_id = ?1 AND agent_id IN ({placeholders})"
        ),
        params,
    )
    .await
    .context("re-arm resumed roster slots as launched")?;
    conn.execute(
        "UPDATE jobs SET updated_at = ?2 WHERE id = ?1",
        params![job_id, db::now()],
    )
    .await
    .context("touch job updated_at on slot resume")?;
    Ok(())
}

/// Clear a job's stale 'launched' roster rows after a stage-completion handoff. For an interrupted
/// PARALLEL round use [`interrupt_phase_job_roster`].
pub(crate) async fn clear_launched_agents_for_job(conn: &Connection, job_id: &str) -> Result<()> {
    conn.execute(
        "DELETE FROM agents WHERE job_id = ?1 AND status = 'launched'",
        params![job_id],
    )
    .await
    .context("clear launched agents for job")?;
    Ok(())
}

/// Delete the jobs row (CASCADE destroys children and the roster) in an existing tx.
async fn delete_job_tx(tx: &TxGuard<'_>, job_id: &str) -> Result<()> {
    tx.execute("DELETE FROM jobs WHERE id = ?1", params![job_id])
        .await
        .with_context(|| format!("failed to delete job {job_id}"))?;
    Ok(())
}

/// The delivery address a round's result is routed to, from its identity parts — the ONE derivation
/// shared by [`envelope_target`] and the analyze cancel's ownership check.
pub(crate) fn target_agent_id(
    custom: Option<&crate::Launch>,
    user_name: &str,
    role: &str,
    workspace_name: &str,
) -> String {
    if let Some(custom) = custom {
        return custom.agent_id.clone();
    }
    crate::address::AgentAddress::routed(user_name, role, workspace_name).id()
}

/// The address a round's result is delivered to, before its envelope exists: `recorded` when the
/// run names one, otherwise the address the caller's role and workspace derive — the asker its
/// cleanup row inherits even when a stop deletes the queued result before that row is opened.
#[must_use]
pub(crate) fn delivery_asker(
    recorded: Option<&str>,
    custom: Option<&crate::Launch>,
    user_name: &str,
    role: Role,
    workspace_name: &str,
) -> String {
    recorded.map_or_else(
        || target_agent_id(custom, user_name, role.as_str(), workspace_name),
        str::to_string,
    )
}

/// Resolve the consumer-loop agent id for an envelope. A custom-role launch's address rides in the
/// envelope's `custom_role`, and boot replay uses the STORED `target_agent_id`.
pub(crate) fn envelope_target(job: &AgentJob) -> String {
    delivery_asker(
        None,
        job.custom_role.as_ref(),
        &job.user_name,
        job.role,
        &job.workspace_name,
    )
}

/// Whether `agent_id` waits for the rounds it dispatches (a ticket stage, the maintainer).
#[must_use]
pub(crate) fn is_awaited_session(agent_id: &str) -> bool {
    matches!(
        crate::address::AgentAddress::parse(agent_id),
        Some(
            crate::address::AgentAddress::Ticket { .. }
                | crate::address::AgentAddress::Maintainer { .. }
        )
    )
}

/// Whether a completed round's result is consumed by the session that dispatched it.
#[must_use]
pub(crate) fn is_awaited_result(envelope: &AgentJob, target: &str) -> bool {
    is_awaited_session(target)
        && matches!(
            envelope.kind,
            MessageKind::AnalyzeToolResult | MessageKind::ResearchResult
        )
}

/// The address a completed round's result is delivered to.
#[must_use]
pub(crate) fn delivery_target(envelope: &AgentJob, recorded: Option<&str>) -> String {
    delivery_asker(
        recorded,
        envelope.custom_role.as_ref(),
        &envelope.user_name,
        envelope.role,
        &envelope.workspace_name,
    )
}

/// Hand a completed round's result over: a session that waits keeps the queued envelope, every
/// other result is routed. A waiting session that is gone is dropped here.
pub(crate) async fn deliver_result(envelope: AgentJob, recorded: Option<&str>) {
    // The caller asked for no delivery: the record keeps the answer, and no notice is produced.
    if envelope.suppressed {
        return;
    }
    let target = delivery_target(&envelope, recorded);
    if is_awaited_result(&envelope, &target) {
        // Nothing was queued: the completion that decided so logged it, and there is no address.
        if let Some(id) = &envelope.pending_job_id {
            drop_result_if_session_gone(&crate::session::store().conn, id, &target).await;
        }
        return;
    }
    crate::agent::message_router::route(&target, envelope);
}

/// Drop a queued result whose session is gone: nothing will consume it, and a later run of the same
/// address must not. A read fault keeps the row.
async fn drop_result_if_session_gone(conn: &Connection, id: &str, target: &str) -> bool {
    match crate::session::store().session_exists(target).await {
        Ok(true) => false,
        Ok(false) => {
            info!(
                pending_job = %id,
                target = %target,
                "Queued result dropped — its session is gone",
            );
            if let Err(e) = delete_pending_job(conn, id).await {
                warn!(pending_job = %id, error = %e, "Failed to drop a result whose session is gone");
            }
            true
        }
        Err(e) => {
            warn!(
                pending_job = %id,
                target = %target,
                error = %e,
                "Failed to read the result's session — keeping it",
            );
            false
        }
    }
}

/// Caller identity + task of a job, read from the `jobs` row ALONE — a job whose child row is
/// missing still resumes.
pub(crate) struct JobCaller {
    pub task: String,
    pub role: String,
    pub user_name: String,
    pub channel: String,
    /// The custom-role launch; `None` for built-in callers and for an unreadable value, so a resume
    /// never addresses a fabricated built-in address.
    pub custom_launch: Option<Box<crate::Launch>>,
    /// The chain this round is a step of, `None` for an ordinary round. An unreadable value is its
    /// own state, never "no chain".
    pub chain: crate::launch::Stored,
    /// The answer's schema, re-run by a resume — fail-open, so a replay can forward it unchanged.
    /// An unreadable value is logged and treated as absent.
    pub extract: Option<crate::extract::Extract>,
    /// The dispatching session a waiting stage (or the maintainer) records.
    pub target_agent_id: Option<String>,
    pub suppressed: bool,
}

/// Discriminated resume preamble: a gone job is never mistaken for a drain-cut, nor a DB error for
/// an abandon.
pub(crate) enum ResumePreamble {
    /// Caller identity + parsed role. Boxed: the caller record carries a [`serde_json::Value`].
    Proceed(Box<JobCaller>, Role),
    /// Drain/shutdown active — quiet abort, the job row is untouched.
    DrainCut,
    /// The jobs row is absent — an explicit abandon or a racing cancel; nothing to terminalize.
    Gone,
    /// The job row could not be READ (transient DB error) — NOT an abandon; the error is carried.
    Unreadable(anyhow::Error),
}

pub(crate) enum SyncResumeOutcome {
    /// The round reached a terminal result; the caller owns delivery and terminalization.
    Terminal(Role, Box<JobCaller>, anyhow::Result<String>),
    /// Drain-cut mid-resume — outcomes checkpointed, the job stays launched.
    DrainCut,
    /// The job row was gone between the ownership lookup and the resume.
    Gone,
}

/// Parse a `jobs.custom_launch` value — the ONE policy: NULL and a corrupted value both mean "no
/// launch", and downstream both readers refuse the fabricated address.
pub(crate) fn parse_custom_launch(raw: Option<String>) -> Option<crate::Launch> {
    match raw {
        None => None,
        Some(raw) => match serde_json::from_str(&raw) {
            Ok(launch) => Some(launch),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "jobs.custom_launch is unreadable — treating as absent",
                );
                None
            }
        },
    }
}

/// The steps that still have a live record (a worker row, a queued envelope, or a branch step's
/// conversation), and whether the conversations could be read too; `None` when the rows themselves
/// could not be read.
async fn live_chain_steps(
    chain_id: &str,
    steps: impl IntoIterator<Item = usize>,
) -> Option<(BTreeSet<usize>, bool)> {
    let steps: BTreeSet<usize> = steps.into_iter().collect();
    if steps.is_empty() {
        return Some((steps, true));
    }
    let ids: Vec<Value> = steps
        .iter()
        .map(|step| Value::from(crate::launch::record_id(chain_id, *step)))
        .collect();
    let placeholders = db::sql_in_placeholders(ids.len());
    // The same ids bind twice: a worker row and a queued envelope are both a step's record.
    let mut bound = ids.clone();
    bound.extend(ids);
    let rows = crate::session::store()
        .conn
        .query(
            &format!(
                "SELECT id FROM jobs WHERE id IN ({placeholders}) \
                 UNION SELECT id FROM pending_jobs WHERE id IN ({placeholders})"
            ),
            bound,
        )
        .await;
    let mut live = BTreeSet::new();
    match rows {
        Ok(rows) => {
            for row in rows {
                let step = row
                    .get::<String>(0)
                    .ok()
                    .and_then(|id| crate::launch::record_parts(&id).map(|(_, step)| step));
                if let Some(step) = step
                    && steps.contains(&step)
                {
                    live.insert(step);
                }
            }
        }
        Err(e) => {
            tracing::warn!(chain = %chain_id, error = %e, "Failed to read a chain's records");
            return None;
        }
    }
    match chain_sessions(chain_id).await {
        Ok(sessions) => {
            live.extend(
                sessions
                    .into_iter()
                    .map(|(_, step)| step)
                    .filter(|step| steps.contains(step)),
            );
            Some((live, true))
        }
        Err(e) => {
            tracing::warn!(chain = %chain_id, error = %e, "Failed to read a chain's conversations");
            Some((live, false))
        }
    }
}

/// Whether any of `steps` still has its durable record: `Some(false)` only when a complete read
/// proved them gone.
pub(crate) async fn chain_has_records(
    chain_id: &str,
    steps: impl IntoIterator<Item = usize>,
) -> Option<bool> {
    let (live, conversations_read) = live_chain_steps(chain_id, steps).await?;
    if !live.is_empty() {
        // A durable row is proof on its own: a failed conversation read cannot take it back.
        return Some(true);
    }
    conversations_read.then_some(false)
}

/// The conversations a chain's steps are running in, with each one's step number.
pub(crate) async fn chain_sessions(chain_id: &str) -> Result<Vec<(String, usize)>> {
    let conn = &crate::session::store().conn;
    let rows = conn
        .query(
            "SELECT agent_id, chain FROM session_metadata WHERE chain IS NOT NULL",
            db::params![],
        )
        .await
        .context("read the conversations of a chain")?;
    Ok(rows
        .into_iter()
        .filter_map(|row| {
            let agent_id = row.get::<String>(0).ok()?;
            let chain = crate::launch::Stored::parse(row.get::<Option<String>>(1).ok().flatten());
            match chain {
                crate::launch::Stored::Step(chain) if chain.id == chain_id => {
                    Some((agent_id, chain.step))
                }
                _ => None,
            }
        })
        .collect())
}

pub(crate) async fn delete_chain_step(id: &str) -> Result<()> {
    delete_records(&crate::session::store().conn, &[Value::from(id)]).await
}

/// Remove every durable record of one chain, so no step replays; the ids are exact, one per step.
pub(crate) async fn delete_chain_rows(chain_id: &str) -> Result<()> {
    let ids: Vec<Value> = (1..=crate::launch::MAX_STEPS)
        .map(|step| Value::from(crate::launch::record_id(chain_id, step)))
        .collect();
    delete_records(&crate::session::store().conn, &ids).await
}

/// Drop the chain pointer from one step's conversation: a later turn there is ordinary again.
pub(crate) async fn clear_chain_step(chain_id: &str, step: usize) -> Result<()> {
    for (agent_id, _) in chain_sessions(chain_id)
        .await?
        .into_iter()
        .filter(|(_, at)| *at == step)
    {
        crate::session::store()
            .set_chain(&agent_id, None)
            .await
            .context("clear a chain step's conversation mark")?;
    }
    Ok(())
}

/// Repair of the window between a step's message landing and its conversation recording the chain:
/// the pointer tells the dead-session poller the step is in flight.
async fn repair_chain_step(row: &PendingJobRow, job: &AgentJob) {
    let Some(chain) = job
        .custom_role
        .as_ref()
        .and_then(|launch| launch.chain.as_deref())
    else {
        return;
    };
    if let Err(e) = record_chain_step(&row.target_agent_id, chain).await {
        warn!(
            pending_job = %row.id,
            error = %e,
            "Failed to record a chain step's conversation mark",
        );
    }
    crate::tools::chain::keep_visible(chain);
}

/// Record on a conversation that it is a step of `chain`, so a restart resumes it as a chain step.
pub(crate) async fn record_chain_step(agent_id: &str, chain: &crate::launch::Chain) -> Result<()> {
    crate::session::store()
        .set_chain(agent_id, Some(chain))
        .await
        .context("record a chain step's conversation mark")
}

/// Retire every conversation of a chain: its dangling turn must never resume as an ordinary
/// delegation.
pub(crate) async fn retire_chain_sessions(chain_id: &str) -> Result<()> {
    for (agent_id, _) in chain_sessions(chain_id).await? {
        retire_chain_session(&agent_id).await?;
    }
    Ok(())
}

/// Retire ONE conversation from its chain step: the deliberate-stop mark keeps recovery away and
/// the pointer goes.
pub(crate) async fn retire_chain_session(agent_id: &str) -> Result<()> {
    crate::session::store()
        .set_launch_stopped(agent_id, true)
        .await?;
    crate::session::store()
        .set_chain(agent_id, None)
        .await
        .context("clear a retired chain step's conversation mark")
}

async fn job_caller(conn: &Connection, job_id: &str) -> Result<Option<JobCaller>> {
    conn.query_optional(
        "SELECT task, role, user_name, channel, custom_launch, chain, extract, target_agent_id, \
         suppressed FROM jobs WHERE id = ?1",
        params![job_id],
        |r| {
            Ok::<_, anyhow::Error>(JobCaller {
                task: r.get::<String>(0)?,
                role: r.get::<String>(1)?,
                user_name: r.get::<String>(2)?,
                channel: r.get::<String>(3)?,
                custom_launch: parse_custom_launch(r.get::<Option<String>>(4)?).map(Box::new),
                chain: crate::launch::Stored::parse(r.get::<Option<String>>(5)?),
                extract: crate::extract::Extract::from_stored(r.get::<Option<String>>(6)?),
                target_agent_id: r.get::<Option<String>>(7)?,
                suppressed: r.get::<Option<i64>>(8)?.unwrap_or_default() != 0,
            })
        },
    )
    .await
    .context("load job caller")
}

/// A live analyze round of the caller's: the cancel action needs its ownership AND the execution
/// directory its synthetic search engine is named after — both from one read.
pub(crate) struct CallerAnalyzeRound {
    /// Its `place`, when dispatched with one.
    pub(crate) exec_dir: Option<String>,
}

/// The analyze round named by `job_id` when it is `caller`'s to stop: its delivery address
/// ([`target_agent_id`]) must be the caller's session. The `kind = 'analyze'` filter is
/// load-bearing: it refuses the `deep` depth's `research` job and every worker round.
pub(crate) async fn analyze_round_owned_by(
    conn: &Connection,
    job_id: &str,
    caller: &str,
) -> Result<Option<CallerAnalyzeRound>> {
    let row = conn
        .query_optional(
            "SELECT role, user_name, workspace_name, custom_launch, exec_dir, target_agent_id \
             FROM jobs WHERE id = ?1 AND kind = ?2",
            params![job_id, ANALYZE_KIND],
            |r| {
                Ok::<_, anyhow::Error>((
                    r.get::<String>(0)?,
                    r.get::<String>(1)?,
                    r.get::<String>(2)?,
                    parse_custom_launch(r.get::<Option<String>>(3)?),
                    r.get::<Option<String>>(4)?,
                    r.get::<Option<String>>(5)?,
                ))
            },
        )
        .await
        .context("read the round's own row")?;
    Ok(
        row.and_then(|(role, user, workspace, custom, exec_dir, recorded)| {
            let target = recorded
                .unwrap_or_else(|| target_agent_id(custom.as_ref(), &user, &role, &workspace));
            (target == caller).then_some(CallerAnalyzeRound { exec_dir })
        }),
    )
}

/// Boot-resume preamble shared by the analyze/research paths. Order is load-bearing: aborting-guard
/// FIRST (quiet return, the row stays for the next boot), then job_caller, then the gone-missing
/// note.
pub(crate) async fn resume_job_preamble(
    conn: &Connection,
    job_id: &str,
    abort_site: &str,
    missing_site: &str,
) -> Option<(JobCaller, Role)> {
    match resume_job_preamble_discrete(conn, job_id, abort_site, missing_site).await {
        ResumePreamble::Proceed(caller, caller_role) => Some((*caller, caller_role)),
        // Quiet abort for boot-resume paths: the row is untouched (drain), gone (abandon), or
        // unreadable.
        ResumePreamble::DrainCut | ResumePreamble::Gone | ResumePreamble::Unreadable(_) => None,
    }
}

/// Discriminating core of [`resume_job_preamble`]: an explicit [`ResumePreamble`] tells a gone job
/// from a drain-cut.
pub(crate) async fn resume_job_preamble_discrete(
    conn: &Connection,
    job_id: &str,
    abort_site: &str,
    missing_site: &str,
) -> ResumePreamble {
    if crate::shutdown::aborting() {
        tracing::info!(job = %job_id, "{abort_site} aborted — drain/shutdown in progress");
        return ResumePreamble::DrainCut;
    }
    match job_caller(conn, job_id).await {
        Ok(Some(caller)) => {
            let mut caller_role =
                std::str::FromStr::from_str(&caller.role).unwrap_or(Role::Manager);
            // A row that carries a launch resumes as its custom branch: the persisted launch is the
            // address authority.
            caller_role = caller_role.for_launch(caller.custom_launch.as_deref());
            ResumePreamble::Proceed(Box::new(caller), caller_role)
        }
        Ok(None) => {
            tracing::info!(job = %job_id, "{missing_site}: job row gone (abandoned or cancelled) — skipping resume");
            ResumePreamble::Gone
        }
        // A transient DB read error is NOT an abandon: warn it as an infra failure, delete nothing.
        Err(e) => {
            tracing::warn!(job = %job_id, error = %e, "{missing_site}: failed to read job row — skipping resume");
            ResumePreamble::Unreadable(e)
        }
    }
}

/// Read a job's boot-resume retry count (0 = never boot-resumed) — the resume telemetry gate.
pub(crate) async fn job_retry_count(conn: &Connection, job_id: &str) -> i64 {
    match conn
        .query_optional(
            "SELECT retry_count FROM jobs WHERE id = ?1",
            params![job_id],
            |r| r.get::<i64>(0),
        )
        .await
    {
        Ok(Some(n)) => n,
        Ok(None) => 0,
        Err(e) => {
            warn!(job = %job_id, error = %e, "Failed to read job retry_count — assuming 0");
            0
        }
    }
}

/// `Outcome::Done` as this module's SQL spells it — one spelling, so it cannot drift.
const DONE_STATUS: &str = Outcome::Done.as_str();

/// Load every job that can still move — the boot scan's, the unpause re-drive's and the `agents`
/// listing's one set.
pub(crate) async fn list_active_jobs(conn: &Connection) -> Result<Vec<JobRow>> {
    let rows = conn
        .query(
            &format!(
                "SELECT {JOB_COLUMNS} FROM jobs WHERE {ACTIVE_STATUSES_SQL} ORDER BY created_at"
            ),
            (),
        )
        .await
        .context("list active jobs")?;
    rows.iter().map(job_row_from).collect()
}

/// The conversations a holder dispatched: every branch a record under its own caller id targets, in
/// one read for a whole listing.
pub(crate) async fn dispatched_to(conn: &Connection, caller_agent_id: &str) -> Result<Vec<String>> {
    let rows = conn
        .query(
            "SELECT DISTINCT target_agent_id FROM jobs WHERE caller_agent_id = ?1",
            params![caller_agent_id],
        )
        .await
        .context("list the conversations a holder dispatched")?;
    Ok(rows
        .iter()
        .filter_map(|row| row.get::<String>(0).ok())
        .filter(|id| !id.is_empty())
        .collect())
}

/// One active job as the running list shows it: the record's own row, the conversations it names,
/// and the latest tool call recorded for them.
#[derive(Debug, Clone)]
pub(crate) struct ActiveJob {
    pub row: JobRow,
    /// The conversation the round reports to plus every one its roster names.
    pub conversations: Vec<String>,
    /// The latest recorded tool call, empty when the record names no conversation.
    pub latest: String,
    /// What the record stands for, in words — set where the record was chosen, so no caller
    /// re-derives it from `jobs.kind`.
    pub label: &'static str,
}

impl ActiveJob {
    /// Whether a live agent *is* this record rather than a participant of it: a `turn` dispatch runs
    /// in the conversation its roster names, which the listing already shows as that agent. A
    /// round's analysts and a chain's steps are participants — the record keeps its own row, since
    /// its id is how `stop` and `result` reach it.
    pub(crate) fn is_live_agent(&self, live: &HashSet<String>) -> bool {
        self.row.kind == TURN_KIND && self.conversations.iter().any(|id| live.contains(id))
    }
}

/// The kind of dispatched work a record stands for, in words a reader understands; `None` for the
/// kinds that are not a dispatch — the product's own maintenance, the engineer's synchronous worker
/// round and a ticket stage, whose life the board owns. The one place `jobs.kind` is spelled for a
/// reader, so `list`, `stop` and `result` cannot disagree about what is a dispatch.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum DispatchKind {
    /// A message handed to a conversation.
    Message,
    /// A chain of steps.
    Chain,
    /// A quick research round.
    QuickRound,
    /// A deep research round.
    DeepRound,
    /// The cleanup pass a finished deep run's record moved on to under the same id: `stop` and
    /// `result` still answer for the round, and the listing says what is really running.
    Cleanup,
}

impl DispatchKind {
    #[must_use]
    pub(crate) fn of(kind: &str) -> Option<Self> {
        Some(match kind {
            TURN_KIND => Self::Message,
            CHAIN_KIND => Self::Chain,
            ANALYZE_KIND => Self::QuickRound,
            RESEARCH_KIND => Self::DeepRound,
            RESEARCH_CLEANUP_KIND => Self::Cleanup,
            _ => return None,
        })
    }

    #[must_use]
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Message => "dispatched message",
            Self::Chain => "chain",
            Self::QuickRound => "quick research round",
            Self::DeepRound => "deep research round",
            Self::Cleanup => "cleanup pass",
        }
    }
}

/// Every dispatched job that can still move, each with the conversations it names and the latest
/// action of every row the listing shows — its own and `also`, the live agents beside it. One logs
/// read covers them all, whatever the length of the list: the page polls it every second.
pub(crate) struct ActiveJobs {
    pub jobs: Vec<ActiveJob>,
    /// The latest action of every conversation read, keyed by agent id — the live rows' half of the
    /// same read, which the caller shows beside the jobs.
    pub latest: HashMap<String, (i64, String)>,
}

pub(crate) async fn active_jobs(also: &[String]) -> Result<ActiveJobs> {
    let conn = &crate::session::store().conn;
    let rows = list_active_jobs(conn).await?;
    let ids: Vec<String> = rows.iter().map(|job| job.id.clone()).collect();
    let mut rosters = rosters_of(conn, &ids).await?;
    let mut jobs: Vec<ActiveJob> = rows
        .into_iter()
        .filter_map(|row| {
            let label = DispatchKind::of(&row.kind)?.label();
            let conversations = conversations(&row, rosters.remove(&row.id).unwrap_or_default());
            Some(ActiveJob {
                row,
                conversations,
                latest: String::new(),
                label,
            })
        })
        .collect();
    let conversations: Vec<String> = jobs
        .iter()
        .flat_map(|job| job.conversations.iter().cloned())
        .chain(also.iter().cloned())
        .collect();
    let latest = latest_calls(&conversations).await;
    for job in &mut jobs {
        job.latest = job
            .conversations
            .iter()
            .filter_map(|id| latest.get(id.as_str()))
            .max_by_key(|(id, _)| *id)
            .map(|(_, line)| line.clone())
            .unwrap_or_default();
    }
    Ok(ActiveJobs { jobs, latest })
}

/// Every conversation a record names: the one a round reports to, and every one its roster carries.
pub(crate) async fn conversations_of(conn: &Connection, job: &JobRow) -> Result<Vec<String>> {
    let roster = list_agents_for_job(conn, &job.id)
        .await?
        .into_iter()
        .map(|row| row.agent_id)
        .collect();
    Ok(conversations(job, roster))
}

/// The conversations one record names, each once: a conversation can be both the target and a
/// roster row. Sorted, so a caller that walks them does so in one stable order.
fn conversations(job: &JobRow, roster: Vec<String>) -> Vec<String> {
    let mut ids: Vec<String> = roster;
    if !job.target_agent_id.is_empty() {
        ids.push(job.target_agent_id.clone());
    }
    ids.retain(|id| !id.is_empty());
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// The roster agent ids of many jobs at once, keyed by job id.
async fn rosters_of(conn: &Connection, job_ids: &[String]) -> Result<HashMap<String, Vec<String>>> {
    let mut rosters: HashMap<String, Vec<String>> = HashMap::new();
    if job_ids.is_empty() {
        return Ok(rosters);
    }
    let params = job_ids.iter().cloned().map(Value::Text).collect::<Vec<_>>();
    let placeholders = db::sql_in_placeholders(params.len());
    let rows = conn
        .query(
            &format!(
                "SELECT job_id, agent_id FROM agents WHERE job_id IN ({placeholders}) \
                 ORDER BY job_id, idx"
            ),
            params,
        )
        .await
        .context("list the roster of many jobs")?;
    for row in &rows {
        let (Ok(job_id), Ok(agent_id)) = (row.get::<String>(0), row.get::<String>(1)) else {
            continue;
        };
        rosters.entry(job_id).or_default().push(agent_id);
    }
    Ok(rosters)
}

/// The newest tool call recorded for each of `ids`: its log row id and one line a reader
/// understands. Empty when the logs store cannot be read — a listing is never refused for its least
/// important column.
pub(crate) async fn latest_calls(ids: &[String]) -> HashMap<String, (i64, String)> {
    let Some(store) = crate::logs::LOG_STORE.get() else {
        return HashMap::new();
    };
    if ids.is_empty() {
        return HashMap::new();
    }
    let params = ids.iter().cloned().map(Value::Text).collect::<Vec<_>>();
    let placeholders = db::sql_in_placeholders(params.len());
    // The newest call of every conversation in one read, whatever the number of conversations.
    let Ok(rows) = store
        .conn
        .query_readonly(
            &format!(
                "SELECT id, agent_id, tool_name, recorded_at FROM tool_calls WHERE id IN \
                 (SELECT MAX(id) FROM tool_calls WHERE agent_id IN ({placeholders}) GROUP BY agent_id)"
            ),
            params,
            ids.len(),
        )
        .await
    else {
        return HashMap::new();
    };
    let mut newest: HashMap<String, (i64, String)> = HashMap::new();
    for row in &rows.rows {
        let (Some(Value::Integer(id)), Some(agent_id)) =
            (row.first(), row.get(1).map(db::format_cell))
        else {
            continue;
        };
        let line = format!(
            "{} at {}",
            row.get(2).map(db::format_cell).unwrap_or_default(),
            row.get(3).map(db::format_cell).unwrap_or_default()
        );
        newest.insert(agent_id, (*id, line));
    }
    newest
}

pub(crate) async fn list_agents_for_job(conn: &Connection, job_id: &str) -> Result<Vec<AgentRow>> {
    let rows = conn
        .query(
            &format!("SELECT {AGENT_COLUMNS} FROM agents WHERE job_id = ?1 ORDER BY idx"),
            params![job_id],
        )
        .await
        .context("list agents for job")?;
    rows.iter().map(agent_row_from).collect()
}

/// The roster agent ids of every job that can still move, minus the finished slots: the ids a cut
/// round resumes IN PLACE from.
pub(crate) async fn resumable_roster_agent_ids(conn: &Connection) -> Result<Vec<String>> {
    let rows = conn
        .query(
            &format!(
                "SELECT DISTINCT a.agent_id FROM agents a \
                 WHERE a.job_id IN (SELECT id FROM jobs WHERE {ACTIVE_STATUSES_SQL}) \
                 AND a.status != '{DONE_STATUS}'"
            ),
            (),
        )
        .await
        .context("list the roster agent ids of non-terminal jobs")?;
    Ok(rows
        .iter()
        .filter_map(|row| row.get::<String>(0).ok())
        .collect())
}

/// Waits for the drain flag, then polls the agent registry AND the non-agent call registry: both
/// must be empty, since orchestrator-only LLM calls run with no registered agents. The jobs table
/// is NOT polled: drain-cut rounds stay status='launched' for boot resume.
pub async fn run_drain_watch() {
    use crate::shutdown::{force_cancel, shutdown, shutdown_token};
    use std::time::Instant;

    let token = shutdown_token();
    tokio::select! {
        () = crate::shutdown::drain_wait() => {}
        () = token.cancelled() => return,
    }
    if shutdown_token().is_cancelled() {
        return;
    }

    let start = Instant::now();
    loop {
        // Clean-exit requires BOTH registries empty: orchestrator-only LLM calls run with no
        // registered agents, and firing on the agent registry alone would abort an in-flight call
        // via the provider token race.
        if crate::agent::registry::AGENT_REGISTRY.list().is_empty()
            && crate::agent::registry::NON_AGENT_CALLS.list().is_empty()
        {
            info!("Drain complete — no in-flight agents or orchestrator calls; exiting");
            shutdown();
            return;
        }
        if start.elapsed() >= Duration::from_secs(DRAIN_CAP_SECS) {
            warn!("Drain cap ({DRAIN_CAP_SECS}s) reached — force-cancelling in-flight work");
            crate::agent::registry::AGENT_REGISTRY.shutdown_all();
            force_cancel();
            return;
        }
        if shutdown_token().is_cancelled() {
            return;
        }
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
}

/// Load all outstanding pending_jobs rows (boot replay + drain-recovery).
pub(crate) async fn list_pending_jobs(conn: &Connection) -> Result<Vec<PendingJobRow>> {
    let rows = conn
        .query(
            "SELECT id, target_agent_id, envelope, created_at \
             FROM pending_jobs ORDER BY created_at",
            (),
        )
        .await
        .context("list pending jobs")?;
    rows.iter().map(pending_row_from).collect()
}

/// Delete a delivered pending_jobs row (consumer-confirmed).
pub(crate) async fn delete_pending_job(conn: &Connection, id: &str) -> Result<()> {
    conn.execute("DELETE FROM pending_jobs WHERE id = ?1", params![id])
        .await
        .context("delete pending job")?;
    Ok(())
}

/// What a handover dropped with its stopped launch is told.
const DROPPED_BY_STOPPED_LAUNCH: &str = "the handover was dropped when its launch stopped";

/// Delete every deferred envelope addressed to `target_agent_id`, returning the count. Two
/// deliberate stops use it, and both waive at-least-once: what is dropped must not be replayed at
/// boot. A dropped envelope is work nobody will answer, so its outcome record is settled.
#[expect(clippy::cast_possible_truncation)] // u64 row count fits usize on all supported targets
pub(crate) async fn delete_pending_jobs_for(target_agent_id: &str) -> Result<usize> {
    let conn = &crate::session::store().conn;
    // One transaction: an envelope persisted into the gap would vanish without its record settled.
    let tx = conn.begin_tx().await?;
    let dropped: Vec<(String, String)> = tx
        .query(
            "SELECT id, envelope FROM pending_jobs WHERE target_agent_id = ?1",
            params![target_agent_id],
        )
        .await
        .context("list pending jobs for agent")?
        .iter()
        .filter_map(|row| Some((row.get::<String>(0).ok()?, row.get::<String>(1).ok()?)))
        .collect();
    let deleted = tx
        .execute(
            "DELETE FROM pending_jobs WHERE target_agent_id = ?1",
            params![target_agent_id],
        )
        .await
        .context("delete pending jobs for agent")?;
    tx.commit().await?;
    // After the delete: a crash in between leaves no row, and the boot sweep fails the record.
    for (id, envelope) in &dropped {
        // A chain step's record is the chain's own, so dropping the step ends the chain.
        let chain = serde_json::from_str::<AgentJob>(envelope)
            .ok()
            .and_then(|job| job.chain().cloned());
        match chain {
            Some(chain) => crate::tools::chain::fail(&chain, DROPPED_BY_STOPPED_LAUNCH).await,
            // A deliberate stop is not a failure: the record reads `stopped`, as it does when the
            // same launch is stopped by its job id.
            None => {
                settle_record(id, Outcome::Stopped, Some(DROPPED_BY_STOPPED_LAUNCH)).await;
            }
        }
    }
    info!(
        target_agent_id,
        count = deleted,
        "dropped deferred envelopes for a stopped launch"
    );
    Ok(deleted as usize)
}

/// Outcome of a boot recovery scan: jobs selected for resume. Ticket phase jobs are NOT resumed —
/// the puller re-drives them.
pub(crate) enum ResumableJob {
    Research {
        job_id: String,
        workspace_name: String,
    },
    Analyze {
        job_id: String,
        workspace_name: String,
        /// The absolute folder a delegated round runs in; `None` = the caller's own workspace.
        exec_dir: Option<String>,
    },
    Implement {
        job_id: String,
        workspace_name: String,
        /// The absolute folder a delegated round runs in; `None` = the caller's own workspace.
        exec_dir: Option<String>,
    },
    /// A cleanup agent interrupted by a crash; the row id == the run id holds the folder until
    /// done.
    ResearchCleanup {
        job_id: String,
        workspace_name: String,
    },
}

/// Strip the `<timestamp>…</timestamp>` wrapper from a persisted user message, in both the legacy
/// prefix and suffix formats. The body is validated against [`crate::session::render_timestamp`],
/// so mimicking content is never mis-stripped.
fn strip_timestamp_wrapper(content: &str) -> &str {
    // Suffix format — only for non-legacy-prefixed messages, so a legacy message ending in a
    // timestamp block is never stripped from the tail.
    if !content.starts_with("<timestamp>")
        && let Some(body) = content.strip_suffix("</timestamp>")
        && let Some(start) = body.rfind("\n\n<timestamp>")
        && is_timestamp_body(&body[start + "\n\n<timestamp>".len()..])
    {
        return &body[..start];
    }
    // Legacy prefix format — requires the exact `\n\n` separator so a suffix message merely
    // STARTING with a timestamp block is never mis-stripped.
    if let Some(body) = content.strip_prefix("<timestamp>")
        && let Some(end) = body.find("</timestamp>")
        && is_timestamp_body(&body[..end])
        && let Some(after) = body[end..].strip_prefix("</timestamp>\n\n")
    {
        return after;
    }
    content
}

/// Whether `s` matches the `%Y-%m-%d %H:%M:%S (%Z)` shape of [`crate::session::render_timestamp`];
/// an empty tz would degrade dedup to duplicate delivery.
fn is_timestamp_body(s: &str) -> bool {
    let Some((datetime, tz)) = s.strip_suffix(')').and_then(|rest| rest.rsplit_once(" (")) else {
        return false;
    };
    !tz.is_empty() && chrono::NaiveDateTime::parse_from_str(datetime, "%Y-%m-%d %H:%M:%S").is_ok()
}

/// Dedup check: was the pending envelope already appended to the target session? Every user message
/// persists with a `<timestamp>` block, so a SUFFIX match after stripping is required, plus a
/// created_at tiebreaker that closes the at-most-once hole for identical messages.
async fn pending_already_appended(conn: &Connection, row: &PendingJobRow) -> bool {
    let Ok(Some((last_content, last_created))) = conn
        .query_optional(
            "SELECT content, created_at FROM sessions \
             WHERE agent_id = ?1 AND role = 'user' ORDER BY id DESC LIMIT 1",
            params![row.target_agent_id.clone()],
            |r| Ok::<_, anyhow::Error>((r.get::<String>(0)?, r.get::<String>(1)?)),
        )
        .await
    else {
        return false;
    };
    let Ok(envelope) = serde_json::from_str::<AgentJob>(&row.envelope) else {
        return false;
    };
    // chrono parse beats lexical comparison (AutoSi trailing-zero trimming can misorder
    // sub-microsecond timestamps).
    let appended_before = match (
        crate::db::parse_utc_timestamp(&row.created_at).ok(),
        crate::db::parse_utc_timestamp(&last_created).ok(),
    ) {
        (Some(row_ts), Some(last_ts)) => row_ts <= last_ts,
        _ => row.created_at <= last_created,
    };
    strip_timestamp_wrapper(&last_content).ends_with(&envelope.content) && appended_before
}

/// Whether the queued result `id` is already in `target`'s conversation. Its envelope names the
/// round (`Job: <id>`, a nanoid no other message carries), so this searches the whole conversation,
/// not just the last message: a pause-cut turn leaves later messages after the result.
pub(crate) async fn queued_result_appended(target: &str, id: &str) -> bool {
    match crate::session::store()
        .conn
        .query(
            "SELECT 1 FROM sessions WHERE agent_id = ?1 AND role = 'user' AND content LIKE ?2 \
             LIMIT 1",
            params![target, format!("%Job: {id}%")],
        )
        .await
    {
        Ok(rows) => !rows.is_empty(),
        Err(e) => {
            warn!(
                pending_job = %id,
                target = %target,
                error = %e,
                "Failed to check whether a result is already in its session — injecting it",
            );
            false
        }
    }
}

/// Deliver the envelopes one workspace kept across a freeze: the turns a pause cut short.
pub(crate) async fn replay_pending_for_workspace(name: &str) -> Result<usize> {
    replay_pending_jobs(&crate::session::store().conn, Some(name)).await
}

/// (0) Replay outstanding pending_jobs — the boot reclaim path for durable envelopes
/// (at-least-once), before anything that could purge. Dedup uses the suffix + created_at
/// tiebreaker, which closes the listener-interleaving race.
///
/// A paused workspace's envelopes are kept, never delivered: resuming the workspace answers them,
/// and `only_workspace` delivers a freeze-cut message again rather than deduping it.
async fn replay_pending_jobs(conn: &Connection, only_workspace: Option<&str>) -> Result<usize> {
    let rows = list_pending_jobs(conn).await?;
    let mut replayed = 0usize;
    for row in &rows {
        let Ok(mut job) = serde_json::from_str::<AgentJob>(&row.envelope) else {
            // A scoped replay cannot tell whose row this is, and settling it would reach into
            // another workspace's work.
            if only_workspace.is_some() {
                continue;
            }
            warn!(pending_job = %row.id, "Pending job envelope unreadable — skipping");
            // The row is never replayed, so a record under its id must not read as running.
            crate::jobs::settle_dropped(
                Some(&row.id),
                "the handover's stored envelope could not be read",
            )
            .await;
            continue;
        };
        job.pending_job_id = Some(row.id.clone());
        if only_workspace.is_some_and(|workspace| job.workspace_name != workspace) {
            continue;
        }
        // Crash-window cleanup dispatch: an undelivered research-completion envelope whose run has
        // NO `research_cleanup` row means the daemon died before dispatching it. Create the durable
        // row NOW (dedup marker + folder-hold); the boot-scan arm is the SOLE dispatcher.
        // RUN-FOLDER EXISTENCE classifies the window: present → cleanup never ran, gone → it
        // COMPLETED before.
        if job.kind == MessageKind::ResearchResult
            && !crate::research_cleanup::research_cleanup_row_exists(conn, &row.id)
                .await
                .unwrap_or(true)
        {
            crate::research_cleanup::dispatch_cleanup_for_pending_envelope(
                &row.id,
                &job,
                &row.target_agent_id,
            )
            .await;
        }
        if is_awaited_result(&job, &row.target_agent_id) {
            settle_awaited_result(conn, row).await;
            continue;
        }
        // Kept unless the workspace is proven running: a pause that cannot be read is no reason to
        // deliver blind.
        if !crate::workspace::paused_now(&job.workspace_name)
            .await
            .is_ok_and(|paused| !paused)
        {
            debug!(
                pending_job = %row.id,
                workspace = %job.workspace_name,
                "Pending job kept — the workspace is frozen or its pause could not be read",
            );
            continue;
        }
        if pending_already_appended(conn, row).await {
            if only_workspace.is_some() {
                // A freeze cut this turn mid-flight: the message landed, no answer came. Deliver it
                // again — a second answer is better than none.
                crate::agent::message_router::route(&row.target_agent_id, job);
                replayed += 1;
                continue;
            }
            // The message already reached the session; the row is reclaimed here.
            repair_chain_step(row, &job).await;
            debug!(pending_job = %row.id, "Pending job already appended — skipping");
            if let Err(e) = delete_pending_job(conn, &row.id).await {
                warn!(pending_job = %row.id, error = %e, "Failed to delete deduped pending job");
            }
            // The message landed, so the answer is still coming: the answering turn settles the
            // record.
            continue;
        }
        // A pinned role with an empty user is refused and its envelope deleted, not replayed
        // forever.
        let Some(workspace_name) =
            crate::users::enforce_personal_pinning(job.role, &job.workspace_name, &job.user_name)
        else {
            error!(
                pending_job = %row.id,
                role = %job.role.as_str(),
                workspace = %job.workspace_name,
                "Pending job replay: pinned role with empty user — dropping poisoned envelope"
            );
            if let Err(e) = delete_pending_job(conn, &row.id).await {
                warn!(pending_job = %row.id, error = %e, "Failed to delete refused pending job");
            }
            crate::jobs::settle_dropped(
                Some(&row.id),
                "the handover names no user it could run as",
            )
            .await;
            continue;
        };
        job.workspace_name = workspace_name;
        // The last look this path can take: a removal committing between the read and the route is
        // the one window this replay cannot close. A failed read proves nothing, so deliver.
        if row_answers(
            QUEUED_ENVELOPE_QUESTION,
            QUEUED_ENVELOPE_SQL,
            params![row.id.as_str()],
        )
        .await
            == Some(false)
        {
            debug!(
                pending_job = %row.id,
                "Pending job discarded by a cancel — not replayed",
            );
            continue;
        }
        // The dedup above is the authoritative "in session" check: a row whose content is NOT there
        // was never appended, so route the FULL content.
        crate::agent::message_router::route(&row.target_agent_id, job);
        replayed += 1;
    }
    Ok(replayed)
}

/// The boot replay's rule for a waiting session's result: kept while its address holds a session,
/// reclaimed when the session already has it, dropped when the session is gone.
async fn settle_awaited_result(conn: &Connection, row: &PendingJobRow) {
    if pending_already_appended(conn, row).await {
        debug!(pending_job = %row.id, "Queued result already delivered — reclaimed");
        if let Err(e) = delete_pending_job(conn, &row.id).await {
            warn!(pending_job = %row.id, error = %e, "Failed to reclaim a delivered result");
        }
    } else if !drop_result_if_session_gone(conn, &row.id, &row.target_agent_id).await {
        debug!(
            pending_job = %row.id,
            target = %row.target_agent_id,
            "Queued result kept — its session consumes it",
        );
    }
}

/// Stale-job purge: cutoff = 8h, TICKET-PHASE jobs only, whose roster agents' sessions are all
/// stale too (a live session is NEVER purged — the agents table IS the marker).
pub async fn purge_stale_jobs(cutoff: &str) -> Result<u64> {
    let conn = &crate::session::store().conn;

    // A paused (frozen) phase job is purge-immune: it holds the workspace's running slot.
    let phase_kinds = WORKING_PHASES
        .iter()
        .map(|phase| format!("'{}'", phase.as_ref()))
        .collect::<Vec<_>>()
        .join(", ");
    // A job with a live agent is not stale, however quiet its session.
    let (live_in, live_params) = crate::agent::registry::AgentRegistry::live_agent_in("a.agent_id");
    let live_predicate = live_in.map_or_else(String::new, |p| format!(" OR {p}"));
    let mut query_params: Vec<Value> = vec![Value::Text(cutoff.to_string())];
    query_params.extend(live_params);
    let rows = conn
        .query(
            &format!(
                "SELECT j.id, j.workspace_name \
                 FROM jobs j \
                 WHERE j.updated_at < ?1 \
                   AND j.kind IN ({phase_kinds}) \
                   AND NOT EXISTS ( \
                     SELECT 1 FROM agents a \
                     JOIN session_metadata sm ON sm.agent_id = a.agent_id \
                     WHERE a.job_id = j.id AND (sm.last_activity >= ?1{live_predicate}))"
            ),
            query_params,
        )
        .await
        .context("select stale jobs for purge")?;
    if rows.is_empty() {
        return Ok(0);
    }
    // Paused workspace names: a frozen phase job must survive. A `workspaces` read failure falls
    // back to purging.
    let paused_ws: HashSet<String> = match crate::workspace::store().list().await {
        Ok(list) => list
            .into_iter()
            .filter(|w| w.paused)
            .map(|w| w.name)
            .collect(),
        Err(_) => HashSet::new(),
    };
    let mut purge_ids: Vec<String> = Vec::with_capacity(rows.len());
    for row in &rows {
        let id: String = row.get(0)?;
        let workspace_name: String = row.get(1)?;
        if paused_ws.contains(&workspace_name) {
            continue;
        }
        purge_ids.push(id);
    }
    if purge_ids.is_empty() {
        return Ok(0);
    }

    // DELETE FROM jobs (CASCADE removes roster rows; the engineer anchor survives — NULL FK).
    let tx = conn.begin_tx().await?;
    let mut deleted = 0usize;
    for id in &purge_ids {
        delete_job_tx(&tx, id).await?;
        deleted += 1;
    }
    tx.commit().await?;
    if deleted > 0 {
        tracing::debug!(deleted, "Purged stale jobs");
    }
    Ok(deleted as u64)
}

/// Is this `jobs.kind` one of the ticket working-phase kinds? A phase job is named after its phase,
/// so this checks the phase set.
#[must_use]
fn is_ticket_phase_kind(kind: &str) -> bool {
    WORKING_PHASES.iter().any(|phase| phase.as_ref() == kind)
}

/// Sync jobs are settled by the owner's live resume step ([`find_owned_launched_jobs`]) — boot
/// resume must never race it.
fn skip_sync_job(job: &JobRow) -> bool {
    if job.mode == JobMode::Sync {
        info!(
            job = %job.id,
            caller = ?job.caller_agent_id,
            "sync job — caller resumes it; skipping boot resume",
        );
        true
    } else {
        false
    }
}

/// Binding 3: a resume-eligible job whose workspace cannot be resolved is left in place, not
/// terminalized; a merely unmounted workspace resumes on a later boot.
async fn workspace_unresolvable(job: &JobRow) -> bool {
    if crate::users::resolve_workspace(&job.workspace_name)
        .await
        .is_ok_and(|ws| ws.is_some())
    {
        return false;
    }
    warn!(
        job = %job.id,
        workspace = %job.workspace_name,
        "workspace unresolvable — job stays launched, skipped (no boot resume, no checkpoint)",
    );
    true
}

enum ResumeDecision {
    Resume(ResumableJob),
    /// The row is not this pass's to resume, and why is reported: work a pause deferred, a sync job
    /// its caller owns, an unresolvable workspace, an unreadable pause.
    Skip,
    Unknown,
}

/// Whether one active job row is a resume target, checkpointed as it is classified — the one
/// classification the boot scan and a workspace's unpause share.
async fn resumable_of(conn: &Connection, job: &JobRow) -> ResumeDecision {
    // The freeze reaches the boot resume: a paused workspace's work waits for the unpause.
    match crate::workspace::paused_now(&job.workspace_name).await {
        Ok(false) => {}
        Ok(true) => {
            debug!(
                job = %job.id,
                workspace = %job.workspace_name,
                "workspace paused — its work waits for the unpause",
            );
            return ResumeDecision::Skip;
        }
        // A pause that cannot be read is not one: the row is left alone.
        Err(_) => return ResumeDecision::Skip,
    }
    match job.kind.as_str() {
        // Resume at the roster/state level; always bump retry_count.
        RESEARCH_KIND | ANALYZE_KIND => {
            // A round the previous build dispatched synchronously is settled once, here, never
            // resumed.
            if job.kind == ANALYZE_KIND && job.mode == JobMode::Sync {
                info!(
                    job = %job.id,
                    "Settling an analyze round left by a previous build — never resumed",
                );
                if let Err(e) = delete_round_rows(conn, &job.id).await {
                    warn!(job = %job.id, error = %e, "Failed to settle a previous build's analyze round");
                }
                return ResumeDecision::Skip;
            }
            if skip_sync_job(job) || workspace_unresolvable(job).await {
                return ResumeDecision::Skip;
            }
            let _ = checkpoint_job(conn, &job.id, job.retry_count + 1).await;
            ResumeDecision::Resume(if job.kind == RESEARCH_KIND {
                ResumableJob::Research {
                    job_id: job.id.clone(),
                    workspace_name: job.workspace_name.clone(),
                }
            } else {
                ResumableJob::Analyze {
                    job_id: job.id.clone(),
                    workspace_name: job.workspace_name.clone(),
                    exec_dir: job.exec_dir.clone(),
                }
            })
        }
        // A single-worker implement round: resume it like any other envelope kind; its row is both
        // the work row and, once settled, the record.
        IMPLEMENT_KIND => {
            if skip_sync_job(job) || workspace_unresolvable(job).await {
                return ResumeDecision::Skip;
            }
            let _ = checkpoint_job(conn, &job.id, job.retry_count + 1).await;
            ResumeDecision::Resume(ResumableJob::Implement {
                job_id: job.id.clone(),
                workspace_name: job.workspace_name.clone(),
                exec_dir: job.exec_dir.clone(),
            })
        }
        // A cleanup agent: the folder stays held until the resumed tail releases it.
        RESEARCH_CLEANUP_KIND => {
            if workspace_unresolvable(job).await {
                return ResumeDecision::Skip;
            }
            let _ = checkpoint_job(conn, &job.id, job.retry_count + 1).await;
            ResumeDecision::Resume(ResumableJob::ResearchCleanup {
                job_id: job.id.clone(),
                workspace_name: job.workspace_name.clone(),
            })
        }
        // Nothing else has a resume path: every other kind ends terminalized or deleted.
        _ => ResumeDecision::Unknown,
    }
}

/// The resume targets of one workspace — what a freeze stopped mid-round. A run that registers
/// itself as live is not one: resuming would start a second copy under the same job id.
pub(crate) async fn resumable_for_workspace(name: &str) -> Result<Vec<ResumableJob>> {
    let conn = &crate::session::store().conn;
    let mut resumable = Vec::new();
    for job in list_active_jobs(conn)
        .await?
        .iter()
        .filter(|job| job.workspace_name == name)
    {
        if crate::stop::is_registered(&job.id) {
            debug!(job = %job.id, "run is live — not re-driven by the resume");
            continue;
        }
        if let ResumeDecision::Resume(stage) = resumable_of(conn, job).await {
            resumable.push(stage);
        }
    }
    Ok(resumable)
}

/// Boot recovery scan, first statement of run_management: (0) replay pending_jobs, then (1) one
/// scan over the active jobs — phase jobs only get their stale roster cleared. Every resumed job
/// gets updated_at = now (the ONLY pre-first-commit protection) and retry_count + 1.
pub(crate) async fn recover_from_restart() -> Result<Vec<ResumableJob>> {
    let start = std::time::Instant::now();
    let conn = &crate::session::store().conn;

    let replayed = replay_pending_jobs(conn, None).await?;

    // (1) Scan over the active jobs: phase jobs are NOT resume targets — the puller re-drives them,
    // we only clear their stale launched rows.
    let jobs = list_active_jobs(conn).await?;
    let mut resumable: Vec<ResumableJob> = Vec::new();
    let mut resumed_other = 0usize;
    for job in &jobs {
        if is_ticket_phase_kind(&job.kind) {
            // A phase job interrupted by a crash: previous 'launched' rows are marked 'failed' (NOT
            // deleted) so the puller re-dispatches a slot-resume.
            if let Err(e) = interrupt_phase_job_roster(conn, &job.id).await {
                warn!(
                    job = %job.id,
                    ticket = %job.ticket_id.as_deref().unwrap_or("?"),
                    error = %e,
                    "Failed to mark stale launched agents on ticket phase boot scan",
                );
            }
        } else if job.kind == TEMP_CLEANUP_KIND {
            // A temp cleaner interrupted by a crash: the next due pass re-runs it, so a leftover
            // row is terminalized — its synthetic workspace has no `workspaces` row.
            info!(
                job = %job.id,
                "Temp cleaner row left over from a previous lifetime — terminalizing (no resume)",
            );
            let _ = terminalize_job(conn, &job.id).await;
        } else if matches!(job.kind.as_str(), TURN_KIND | CHAIN_KIND) {
            // A record is not work: still `launched` means the answer is still coming, which the
            // sweep left for its conversation.
        } else {
            match resumable_of(conn, job).await {
                ResumeDecision::Resume(stage) => {
                    resumable.push(stage);
                    resumed_other += 1;
                }
                ResumeDecision::Skip => {}
                ResumeDecision::Unknown => {
                    warn!(job = %job.id, kind = %job.kind, "Unknown job kind — skipping");
                }
            }
        }
    }

    let elapsed = start.elapsed();
    info!(
        duration_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
        resumed_other,
        replayed_pending = replayed,
        "Boot recovery scan complete",
    );

    // Boot sweep for session pins: downtime must not leave a pin protecting nothing.
    let _ = purge_terminal_session_pins().await;

    Ok(resumable)
}

/// Deterministic session-pin agent id: `ticket_{ticket_id}_{role}`, permanently job_id = NULL.
/// `role` is the pin role token, so a changed assignment starts a fresh session.
#[must_use]
pub(crate) fn session_pin_id(ticket_id: &str, role: &str) -> String {
    crate::address::AgentAddress::ticket(ticket_id.to_owned(), role.to_owned()).id()
}

/// Upsert the session pin for a stage slot. NEVER sets job_id (that removes the row from the
/// partial-index scope, so a later NULL insert no longer conflicts → duplicate anchor); the DDL and
/// this write use the IDENTICAL `job_id IS NULL` form.
pub(crate) async fn upsert_session_pin(
    conn: &Connection,
    ticket_id: &str,
    task: &str,
    status: Outcome,
    kind: AgentKind,
    role_token: &str,
    role_name: Option<&str>,
) -> Result<()> {
    let pin_id = session_pin_id(ticket_id, role_token);
    conn.upsert_row(
        "UPDATE agents SET status = ?1, task = ?2, outcome = NULL, role_name = ?4 \
         WHERE agent_id = ?3 AND job_id IS NULL",
        || params![status.as_str(), task, pin_id.as_str(), role_name],
        "INSERT INTO agents (job_id, agent_id, kind, idx, status, outcome, task, role_name) \
         VALUES (NULL, ?1, ?4, NULL, ?2, NULL, ?3, ?5) \
         ON CONFLICT(agent_id) WHERE job_id IS NULL DO NOTHING",
        params![
            pin_id.as_str(),
            status.as_str(),
            task,
            kind.as_str(),
            role_name
        ],
    )
    .await
    .with_context(|| {
        format!(
            "failed to upsert {} session pin for ticket {ticket_id}",
            kind.as_str()
        )
    })?;
    Ok(())
}

/// The ticket a pin protects, read out of its agent id; a ticket id may carry `_`, so the address
/// module's split is the parse.
fn pin_ticket(agent_id: &str) -> Option<String> {
    let crate::address::AgentAddress::Ticket { ticket, .. } =
        crate::address::AgentAddress::parse(agent_id)?
    else {
        return None;
    };
    (!ticket.is_empty()).then_some(ticket)
}

/// Terminal deletion of session pins: pins protect the accumulated session across bounce rounds,
/// and once the ticket is terminal the pin goes so the TTL guard stops protecting it.
pub(crate) async fn purge_terminal_session_pins() -> usize {
    // Guarded access — the purge may run before BOARD is initialized.
    if crate::pipeline::board::BOARD.get().is_none() {
        return 0;
    }
    let conn = &crate::session::store().conn;
    let Ok(rows) = conn
        .query(
            "SELECT agent_id FROM agents WHERE job_id IS NULL \
             AND kind IN ('engineer', 'sanitation')",
            (),
        )
        .await
    else {
        return 0;
    };
    let mut deleted = 0usize;
    for agent_id in rows.iter().filter_map(|row| row.get::<String>(0).ok()) {
        let Some(ticket_id) = pin_ticket(&agent_id) else {
            continue;
        };
        let terminal = crate::pipeline::board::store()
            .get_ticket_phase(&ticket_id)
            .await
            .is_ok_and(|p| p.is_some_and(|ph| ph.is_terminal()));
        if !terminal {
            continue;
        }
        match conn
            .execute(
                "DELETE FROM agents WHERE agent_id = ?1 AND job_id IS NULL",
                params![agent_id.as_str()],
            )
            .await
        {
            Ok(_) => deleted += 1,
            Err(e) => warn!(
                ticket = %ticket_id,
                agent = %agent_id,
                error = %e,
                "Failed to delete a session pin for a terminal ticket",
            ),
        }
    }
    if deleted > 0 {
        debug!(deleted, "Removed session pins for terminal tickets");
    }
    deleted
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::test::{job_row_exists, pending_row_exists};

    /// The boot replay repairs a step whose conversation never recorded the chain, so a restart
    /// does not resume it as an ordinary delegation.
    #[serial_test::serial(recover_from_restart)]
    #[tokio::test]
    async fn the_boot_replay_records_a_chain_step_on_its_conversation() {
        crate::util::test::init_management_test_stores().await;
        let agent_id = crate::address::AgentAddress::worker_branch("replayed".to_owned()).id();
        let chain = crate::launch::Chain {
            id: "replayed_step".to_string(),
            task: "draft it".to_string(),
            user: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "gui".to_string(),
            workspace: "replayed_ws".to_string(),
            inherited: None,
            current: crate::launch::Step {
                addressee: crate::tools::send::Addressee::WorkerBranch,
                place: None,
                branch: Some("replayed".to_string()),
                name: None,
                extract: None,
            },
            step: 1,
            next: Vec::new(),
            suppressed: false,
        };
        let job = AgentJob {
            content: "draft it".to_string(),
            workspace_name: "replayed_ws".to_string(),
            user_name: chain.user.clone(),
            channel: chain.channel.clone(),
            kind: MessageKind::UserMessage,
            role: crate::Role::Worker,
            reply_target: None,
            pending_job_id: None,
            pause_notice_id: None,
            originating_workspace: None,
            custom_role: Some(crate::Launch {
                role: crate::Role::Worker,
                name: String::new(),
                identifier: Some("replayed".to_string()),
                prompt: String::new(),
                tools: Vec::new(),
                agent_id: agent_id.clone(),
                reply_to: None,
                chain: Some(Box::new(chain.clone())),
                extract: None,
            }),
            reply_to_custom: None,
            urgent: false,
            extract: None,
            suppressed: false,
        };
        let row = PendingJobRow {
            id: crate::launch::record_id(&chain.id, 1),
            target_agent_id: agent_id.clone(),
            envelope: serde_json::to_string(&job).expect("encode the envelope"),
            created_at: db::now(),
        };
        // The crash window: the step's message landed, its conversation never recorded the chain.
        crate::util::test::seed_session_row(
            &crate::session::store().conn,
            &agent_id,
            "user",
            "draft it",
        )
        .await;

        repair_chain_step(&row, &job).await;
        repair_chain_step(&row, &job).await;

        assert_eq!(
            chain_sessions(&chain.id)
                .await
                .expect("read the chain's conversations"),
            vec![(agent_id.clone(), 1)],
            "the replay recorded the chain on the step's conversation, once"
        );
        // The chain's Running Agents group is back before anything is dispatched again.
        assert!(
            crate::agent::registry::NON_AGENT_CALLS
                .list()
                .iter()
                .any(|call| call.parent_key
                    == Some(crate::agent::registry::ParentKey::Chain(chain.id.clone()))),
            "the resumed chain is one group in Running Agents"
        );
        crate::jobs::retire_chain_session(&agent_id)
            .await
            .expect("retire the test's conversation");
        crate::tools::chain::stop(&chain.id)
            .await
            .expect("drop the test's chain group");
    }

    /// The crash window between the message being appended and the answer leaving: the replay
    /// reclaims the row without re-running it, and dead-session recovery answers the message.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn the_boot_replay_leaves_a_record_whose_message_already_landed_running() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let job = AgentJob {
            content: "do it".to_string(),
            workspace_name: "appended_ws".to_string(),
            user_name: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "cli".to_string(),
            kind: MessageKind::UserMessage,
            role: crate::Role::Assistant,
            reply_target: None,
            pending_job_id: None,
            pause_notice_id: None,
            originating_workspace: None,
            custom_role: None,
            reply_to_custom: None,
            urgent: false,
            extract: None,
            suppressed: false,
        };
        let agent_id = envelope_target(&job);
        let id = "appended_handover";
        let created_at = db::now();
        conn.execute(
            PENDING_JOB_INSERT_SQL,
            pending_job_params(id, &job, None, &created_at).expect("encode the envelope"),
        )
        .await
        .expect("seed the envelope");
        open_handover_record(id, &job, &agent_id)
            .await
            .expect("the handover's record row");
        // The crash window: the message landed, the answer never left.
        crate::util::test::seed_session_row(conn, &agent_id, "user", "do it").await;

        replay_pending_jobs(conn, None)
            .await
            .expect("the replay runs");

        let (status, _, _) = crate::util::test::record_row(id)
            .await
            .expect("the handover opened one");
        assert_eq!(
            status,
            Outcome::Running.as_str(),
            "the message landed, so the answer is still coming: the record must not read as a \
             failure the conversation will contradict",
        );
        assert!(
            !row_answers(QUEUED_ENVELOPE_QUESTION, QUEUED_ENVELOPE_SQL, params![id])
                .await
                .unwrap_or(true),
            "the deduped row is reclaimed"
        );
        // The answer arrives afterwards, and the boot sweep settles the record from it.
        crate::util::test::seed_session_row(conn, &agent_id, "assistant", "done").await;
        settle_interrupted_records().await;
        let (status, _, _) = crate::util::test::record_row(id)
            .await
            .expect("the handover's record stands");
        assert_eq!(status, Outcome::Done.as_str());
    }

    /// A stopped launch's waiting envelopes are dropped unanswered, so every handover is settled —
    /// as stopped, because a deliberate stop is not a failure.
    #[serial_test::serial(handover_records)]
    #[tokio::test]
    async fn a_stopped_launch_settles_the_handovers_it_drops() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let target = "dropped_handover_agent";
        let job = AgentJob {
            content: "wait for me".to_string(),
            workspace_name: "dropped_ws".to_string(),
            user_name: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "cli".to_string(),
            kind: MessageKind::UserMessage,
            role: crate::Role::Worker,
            reply_target: None,
            pending_job_id: None,
            pause_notice_id: None,
            originating_workspace: None,
            custom_role: None,
            reply_to_custom: None,
            urgent: false,
            extract: None,
            suppressed: false,
        };
        let id = "dropped_handover";
        let envelope = serde_json::to_string(&job).expect("encode the envelope");
        conn.execute(
            PENDING_JOB_INSERT_SQL,
            params![id, target, envelope, db::now()],
        )
        .await
        .expect("seed the envelope");
        open_handover_record(id, &job, target)
            .await
            .expect("the handover's record row");

        assert_eq!(
            delete_pending_jobs_for(target)
                .await
                .expect("drop the envelopes"),
            1
        );

        let (status, reason, _) = crate::util::test::record_row(id)
            .await
            .expect("the handover opened one");
        assert_eq!(status, Outcome::Stopped.as_str());
        assert!(
            reason
                .as_deref()
                .is_some_and(|reason| reason.contains("dropped when its launch stopped")),
            "the record names the discard: {reason:?}"
        );
        assert!(
            !row_answers(QUEUED_ENVELOPE_QUESTION, QUEUED_ENVELOPE_SQL, params![id])
                .await
                .unwrap_or(true),
            "the row is gone"
        );
    }

    /// A paused workspace's envelopes are kept — no second delivery, no second notice.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn a_resume_delivers_only_its_own_workspaces_kept_messages() {
        crate::util::test::init_management_test_stores().await;
        let _ = crate::agent::message_router::init_global();
        let conn = &crate::session::store().conn;
        let mut names = Vec::new();
        let mut inboxes = Vec::new();
        for name in ["resume_kept_ws", "resume_other_ws"] {
            crate::util::test::create_test_workspace(&format!("/tmp/{name}"), name).await;
            crate::workspace::store()
                .set_paused(name, true)
                .await
                .expect("freeze the workspace");
            let job = handover_job(name);
            inboxes.push(crate::agent::message_router::register_agent(
                &envelope_target(&job),
            ));
            let id = format!("{name}_kept_handover");
            conn.execute(
                PENDING_JOB_INSERT_SQL,
                pending_job_params(&id, &job, None, &db::now()).expect("serialize the envelope"),
            )
            .await
            .expect("seed the envelope");
            names.push(name);
        }

        assert_eq!(
            replay_pending_for_workspace(names[0])
                .await
                .expect("the scoped replay"),
            0,
            "a frozen workspace's envelope waits for its resume",
        );

        conn.execute("UPDATE workspaces SET paused = 0", ())
            .await
            .expect("resume both workspaces");
        assert_eq!(
            replay_pending_for_workspace(names[0])
                .await
                .expect("the scoped replay"),
            1,
            "the resumed workspace's message is delivered",
        );
        assert!(
            row_answers(
                QUEUED_ENVELOPE_QUESTION,
                QUEUED_ENVELOPE_SQL,
                params![format!("{}_kept_handover", names[1])],
            )
            .await
            .unwrap_or(false),
            "the other workspace's message is untouched",
        );
        assert_eq!(
            replay_pending_for_workspace(names[1])
                .await
                .expect("the scoped replay"),
            1,
            "and its own resume delivers it",
        );
        drop(inboxes);
    }

    /// The re-drive is scoped to one workspace, and it re-drives only what a freeze stopped: a
    /// round whose run is still live is left to finish.
    #[serial_test::serial(recover_from_restart)]
    #[tokio::test]
    async fn a_resume_re_drives_only_its_own_workspaces_stopped_rounds() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        for workspace in ["resume_scoped_ws", "resume_foreign_ws"] {
            crate::util::test::create_test_workspace(&format!("/tmp/{workspace}"), workspace).await;
        }
        for (id, workspace) in [
            ("resume_scoped_analyze", "resume_scoped_ws"),
            ("resume_foreign_analyze", "resume_foreign_ws"),
            ("resume_live_analyze", "resume_scoped_ws"),
        ] {
            crate::jobs::spawn_job(
                conn,
                id,
                "the round's question",
                workspace,
                crate::users::ADMIN_USER_NAME,
                "gui",
                Role::Assistant,
                &[],
                &SpawnChild::Analyze,
                Dispatch::default(),
            )
            .await
            .expect("the round's row");
        }
        // The live round's registration is the guard: it drops, and unregisters, at scope end.
        let _live = crate::stop::register("resume_live_analyze");

        let resumable = resumable_for_workspace("resume_scoped_ws")
            .await
            .expect("the scoped re-drive");
        assert!(
            resumable
                .iter()
                .any(|job| matches!(job, ResumableJob::Analyze { job_id, .. } if job_id == "resume_scoped_analyze")),
            "the resumed workspace's own stopped round is re-driven",
        );
        assert!(
            !resumable
                .iter()
                .any(|job| matches!(job, ResumableJob::Analyze { job_id, .. } if job_id == "resume_live_analyze")),
            "a round that is still running is not started twice",
        );
        assert!(
            !resumable
                .iter()
                .any(|job| matches!(job, ResumableJob::Analyze { job_id, .. } if job_id == "resume_foreign_analyze")),
            "another workspace's round is left alone",
        );
    }

    /// A dispatch whose id is already cancelled commits no row: `spawn_job`'s cancel gate refuses
    /// it, roster included.
    #[serial_test::serial(recover_from_restart)]
    #[tokio::test]
    async fn spawn_job_refuses_a_cancelled_rounds_row() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let job_id = "spawn_gate_cancelled_round";
        let _cancel_guard = crate::stop::register(job_id);
        crate::stop::fire(job_id);

        spawn_job(
            conn,
            job_id,
            "task",
            "spawn_gate_ws",
            "caller",
            "telegram",
            crate::Role::Engineer,
            &[NewAgent {
                agent_id: "spawn_gate_agent".to_string(),
                kind: AgentKind::Analyst,
                idx: Some(0),
                task: "task".to_string(),
            }],
            &SpawnChild::Analyze,
            Dispatch::default(),
        )
        .await
        .unwrap();

        let row = conn
            .query(
                "SELECT 1 FROM jobs WHERE id = ?1",
                crate::db::params![job_id],
            )
            .await
            .unwrap();
        assert!(
            row.is_empty(),
            "a cancelled round must not commit its jobs row"
        );
        let roster = conn
            .query(
                "SELECT 1 FROM agents WHERE job_id = ?1",
                crate::db::params![job_id],
            )
            .await
            .unwrap();
        assert!(
            roster.is_empty(),
            "the roster is written in the same transaction, so it goes with it"
        );

        // The gate is scoped to the analyze child: a research run's id is reused by the cleanup row
        // its handoff must still write.
        let cleanup_id = "spawn_gate_cleanup_round";
        let _cleanup_guard = crate::stop::register(cleanup_id);
        crate::stop::fire(cleanup_id);
        spawn_job(
            conn,
            cleanup_id,
            "cleanup task",
            "spawn_gate_ws",
            "",
            "",
            crate::Role::Sanitation,
            &[],
            &SpawnChild::ResearchCleanup,
            Dispatch::default(),
        )
        .await
        .unwrap();
        let cleanup_row = conn
            .query(
                "SELECT 1 FROM jobs WHERE id = ?1",
                crate::db::params![cleanup_id],
            )
            .await
            .unwrap();
        assert_eq!(
            cleanup_row.len(),
            1,
            "a cancelled run's cleanup row is still written"
        );
        conn.execute(
            "DELETE FROM jobs WHERE id IN (?1, ?2)",
            crate::db::params![job_id, cleanup_id],
        )
        .await
        .unwrap();
    }

    /// Insert a minimal ticket row so a [`SpawnChild::Phase`] job's `ticket_id` FK resolves.
    async fn seed_ticket(conn: &crate::db::Connection, ticket_id: &str, ws_name: &str) {
        let now = crate::db::now();
        conn.execute(
            "INSERT INTO tickets (id, title, description, workspace_name, created_at, updated_at) \
             VALUES (?1, 'title', 'desc', ?2, ?3, ?3)",
            crate::db::params![ticket_id, ws_name, now],
        )
        .await
        .unwrap();
    }

    /// Workspace deletion abandons every job uniformly: run folders are released via the run cancel
    /// and rosters cascade.
    #[tokio::test]
    async fn workspace_delete_abandons_all_jobs() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let ws_name = "ws_abandon_test";
        seed_ticket(conn, "t_abandon", ws_name).await;

        for (job_id, child, caller) in [
            ("abandon_sync", SpawnChild::Analyze, Some("pin_abandon")),
            (
                "abandon_phase",
                SpawnChild::Phase {
                    phase: crate::pipeline::board::TicketPhase::Analysis,
                    ticket_id: "t_abandon".to_string(),
                },
                None,
            ),
            ("abandon_research", SpawnChild::Research, None),
            ("abandon_cleanup", SpawnChild::ResearchCleanup, None),
        ] {
            spawn_job(
                conn,
                job_id,
                "task",
                ws_name,
                "caller",
                "telegram",
                crate::Role::Engineer,
                &[NewAgent {
                    agent_id: format!("{job_id}_agent"),
                    kind: AgentKind::Analyst,
                    idx: Some(0),
                    task: "task".to_string(),
                }],
                &child,
                Dispatch {
                    caller,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        }

        // Full integration: the WorkspaceStore over the shared test conn runs the research-run
        // sweep fail-closed, then deletes the job rows with the workspace row.
        let ws_store = crate::workspace::WorkspaceStore { conn: conn.clone() };
        ws_store.delete(ws_name).await.unwrap();

        let jobs = conn
            .query(
                "SELECT id FROM jobs WHERE workspace_name = ?1",
                crate::db::params![ws_name],
            )
            .await
            .unwrap();
        assert!(jobs.is_empty(), "every job row for the workspace is gone");

        let research = conn
            .query(
                "SELECT id FROM research_jobs WHERE id IN ('abandon_research','abandon_cleanup')",
                (),
            )
            .await
            .unwrap();
        assert!(
            research.is_empty(),
            "research_jobs child rows cascaded away"
        );

        let roster = conn
            .query(
                "SELECT agent_id FROM agents WHERE job_id IN ('abandon_sync','abandon_phase','abandon_research','abandon_cleanup')",
                (),
            )
            .await
            .unwrap();
        assert!(roster.is_empty(), "every seeded agent roster cascaded away");
    }

    fn handover_job(workspace: &str) -> crate::agent::message_router::AgentJob {
        crate::agent::message_router::AgentJob {
            content: "draft it".to_string(),
            workspace_name: workspace.to_string(),
            user_name: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "cli".to_string(),
            kind: crate::agent::message_router::MessageKind::UserMessage,
            role: crate::Role::Assistant,
            reply_target: None,
            pending_job_id: None,
            pause_notice_id: None,
            originating_workspace: None,
            custom_role: None,
            reply_to_custom: None,
            urgent: false,
            extract: None,
            suppressed: false,
        }
    }

    async fn answering_roster_status(job_id: &str) -> Option<String> {
        crate::session::store()
            .conn
            .query_optional(
                "SELECT status FROM agents WHERE job_id = ?1 AND kind = 'turn'",
                params![job_id],
                |row| row.get::<String>(0),
            )
            .await
            .expect("read the roster row")
    }

    /// A settled record stores the answer its id names — the bare text a script reads — and settles
    /// the roster row naming the answering conversation with it.
    #[tokio::test]
    #[serial_test::serial(handover_records)]
    async fn a_settled_record_keeps_the_answer_its_id_names() {
        crate::util::test::init_management_test_stores().await;
        let job = handover_job("answer_ws");
        open_handover_record("answered_record", &job, "answered_record_agent")
            .await
            .expect("the handover's record row");

        settle_record_answered("answered_record", Outcome::Done, Some("the answer")).await;

        let (status, _, answer) = crate::util::test::record_row("answered_record")
            .await
            .expect("the record row stands");
        assert_eq!(status, Outcome::Done.as_str());
        assert_eq!(
            answer.as_deref(),
            Some("the answer"),
            "the record holds the answer its id names"
        );
        assert_eq!(
            answering_roster_status("answered_record").await.as_deref(),
            Some(Outcome::Done.as_str()),
            "the answering conversation's roster row stops claiming the work is running"
        );

        // A second ending under the same id overwrites neither the answer nor the verdict.
        settle_record_answered("answered_record", Outcome::Failed, None).await;
        let (status, _, answer) = crate::util::test::record_row("answered_record")
            .await
            .expect("the record row stands");
        assert_eq!(status, Outcome::Done.as_str(), "a report made stands");
        assert_eq!(answer.as_deref(), Some("the answer"));
    }

    /// A re-issued identical chain re-arms the row it has — launched again, with no reason and none
    /// of the previous answer.
    #[tokio::test]
    #[serial_test::serial(handover_records)]
    async fn a_reissued_chain_re_arms_its_record() {
        crate::util::test::init_management_test_stores().await;
        let chain = crate::launch::Chain {
            id: "re_armed_chain".to_string(),
            task: "draft it".to_string(),
            user: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "cli".to_string(),
            workspace: "re_armed_ws".to_string(),
            inherited: None,
            current: crate::launch::Step::worker(),
            step: 1,
            next: Vec::new(),
            suppressed: false,
        };
        open_chain_record(&chain).await.expect("the chain's row");
        attach_conversation(&chain.id, "re_armed_agent", None)
            .await
            .expect("the conversation that answered");
        settle_record_answered(&chain.id, Outcome::Done, Some("the answer")).await;
        let (status, _, answer) = crate::util::test::record_row(&chain.id)
            .await
            .expect("the chain's record stands");
        assert_eq!(status, Outcome::Done.as_str());
        assert_eq!(answer.as_deref(), Some("the answer"));
        assert_eq!(
            answering_roster_status(&chain.id).await.as_deref(),
            Some(Outcome::Done.as_str()),
            "the first run's roster row is settled with its record"
        );
        let opened = "2020-01-01T00:00:00+00:00";
        crate::session::store()
            .conn
            .execute(
                "UPDATE jobs SET created_at = ?1 WHERE id = ?2",
                params![opened, chain.id.as_str()],
            )
            .await
            .expect("backdate the first run");

        open_chain_record(&chain).await.expect("the re-issued row");

        let (status, reason, answer) = crate::util::test::record_row(&chain.id)
            .await
            .expect("the chain's record stands");
        assert_eq!(status, Outcome::Running.as_str());
        assert_eq!(reason, None, "the previous run's reason is gone");
        assert_eq!(
            answer, None,
            "a run in flight never shows the previous run's answer"
        );
        assert_eq!(
            answering_roster_status(&chain.id).await.as_deref(),
            Some(Outcome::Running.as_str()),
            "the answering conversation's roster row claims the work is running again"
        );
        let created = crate::session::store()
            .conn
            .query_optional(
                "SELECT created_at FROM jobs WHERE id = ?1",
                params![chain.id.as_str()],
                |row| row.get::<String>(0),
            )
            .await
            .expect("read the row")
            .expect("the row stands");
        assert_ne!(created, opened, "the answer window starts again");
    }

    /// The boot sweep settles what a stopped process left: work gone → failed, envelope still
    /// standing → left for the replay, conversation answered → done.
    #[tokio::test]
    #[serial_test::serial(handover_records)]
    async fn the_boot_sweep_settles_what_a_stopped_process_left() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        for id in [
            "sweep_gone",
            "sweep_live",
            "sweep_answered",
            "sweep_unanswered",
            "sweep_chain",
            "sweep_chain_gone",
        ] {
            crate::util::test::JobRowBuilder::new(conn, id, TURN_KIND, "assistant", "sweep_ws")
                .timestamps(db::now())
                .insert()
                .await
                .expect("the record row");
        }
        conn.execute(
            "INSERT INTO pending_jobs (id, target_agent_id, envelope, created_at) \
             VALUES ('sweep_live', 'sweep_agent', '{}', ?1)",
            params![db::now()],
        )
        .await
        .expect("the queued envelope");
        attach_conversation("sweep_answered", "sweep_answered_agent", None)
            .await
            .expect("the conversation");
        crate::util::test::seed_session_row(conn, "sweep_answered_agent", "assistant", "done")
            .await;
        // The fourth record's message landed and nothing answered it: dead-session recovery will,
        // so the sweep must not call it a failure first.
        attach_conversation("sweep_unanswered", "sweep_unanswered_agent", None)
            .await
            .expect("the conversation");
        crate::util::test::seed_session_row(conn, "sweep_unanswered_agent", "user", "draft it")
            .await;
        // A chain's row is the chain's while its first step stands; another chain's step is gone.
        for id in ["sweep_chain", "sweep_chain_gone"] {
            conn.execute(
                "UPDATE jobs SET kind = ?1, chain_steps = 1 WHERE id = ?2",
                params![CHAIN_KIND, id],
            )
            .await
            .expect("the chain's row");
        }
        crate::util::test::JobRowBuilder::new(
            conn,
            crate::launch::record_id("sweep_chain", 1),
            "worker",
            "worker",
            "sweep_ws",
        )
        .timestamps(db::now())
        .insert()
        .await
        .expect("the chain's first step");

        settle_interrupted_records().await;

        let (gone, reason, _) = crate::util::test::record_row("sweep_gone")
            .await
            .expect("the record row stands");
        assert_eq!(gone, Outcome::Failed.as_str());
        assert_eq!(reason.as_deref(), Some(STOPPED_MID_FLIGHT));
        let (chain_gone, _, _) = crate::util::test::record_row("sweep_chain_gone")
            .await
            .expect("the chain's record row stands");
        assert_eq!(chain_gone, Outcome::Failed.as_str());
        for (id, expected) in [
            ("sweep_live", Outcome::Running),
            ("sweep_answered", Outcome::Done),
            ("sweep_unanswered", Outcome::Running),
            ("sweep_chain", Outcome::Running),
        ] {
            let (status, _, _) = crate::util::test::record_row(id)
                .await
                .expect("the record row stands");
            assert_eq!(status, expected.as_str(), "{id}");
        }
    }

    #[tokio::test]
    #[serial_test::serial(handover_records)]
    async fn the_purge_removes_only_records_past_their_retention() {
        crate::util::test::init_management_test_stores().await;
        for id in ["purge_done", "purge_running", "purge_never_settled"] {
            crate::util::test::JobRowBuilder::new(
                &crate::session::store().conn,
                id,
                TURN_KIND,
                "assistant",
                "purge_ws",
            )
            .timestamps(db::now())
            .insert()
            .await
            .expect("the record row");
        }
        settle_record("purge_done", Outcome::Done, None).await;
        // Backdate only the settled record, so one cutoff removes it and keeps the running one.
        crate::session::store()
            .conn
            .execute(
                "UPDATE jobs SET updated_at = '2020-01-01T00:00:00+00:00' \
                 WHERE id IN ('purge_done', 'purge_never_settled')",
                params![],
            )
            .await
            .expect("backdate the expired records");

        assert_eq!(
            purge_expired_records("2021-01-01T00:00:00+00:00".to_string())
                .await
                .expect("purge once"),
            2,
            "a settled record and one that never settled are both past their retention"
        );
        assert!(
            crate::util::test::record_row("purge_done").await.is_none(),
            "the settled record is gone"
        );
        assert!(
            crate::util::test::record_row("purge_never_settled")
                .await
                .is_none(),
            "a record that never settled is not kept forever"
        );
        assert!(
            crate::util::test::record_row("purge_running")
                .await
                .is_some(),
            "a running record inside its retention is kept"
        );
    }

    /// A result for a waiting session is left in the outbox for it to consume; every other result
    /// keeps its routed delivery.
    #[tokio::test]
    async fn deliver_result_queues_an_awaited_result_and_routes_the_rest() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;

        let awaited = "ticket_deliver_awaited_engineer";
        append_waiting_session(awaited, "ask").await;
        seed_round("deliver_awaited_result", Some(awaited)).await;
        let queued = complete_durable_job(
            "deliver_awaited_result",
            "the round's findings".to_string(),
            MessageKind::AnalyzeToolResult,
            Role::Engineer,
            "caller-user",
            "gui",
            "deliver_result_ws",
            None,
            Some(awaited),
            None,
            false,
        )
        .await;
        let queued_target = envelope_target(&queued);
        let mut inbox = crate::agent::message_router::register_agent(&queued_target);
        deliver_result(queued, Some(awaited)).await;
        assert!(
            pending_row_exists("deliver_awaited_result").await,
            "a waiting session's result stays queued for it"
        );
        assert!(
            inbox.try_recv().is_err(),
            "nothing is routed for a result the session itself consumes"
        );
        crate::agent::message_router::unregister_agent(&queued_target);

        // The address holds no session: the result is dropped here, not left for a later run.
        let gone = "ticket_deliver_gone_engineer";
        seed_round("deliver_gone_result", Some(gone)).await;
        let orphaned = complete_durable_job(
            "deliver_gone_result",
            "orphan findings".to_string(),
            MessageKind::AnalyzeToolResult,
            Role::Engineer,
            "caller-user",
            "gui",
            "deliver_result_ws",
            None,
            Some(gone),
            None,
            false,
        )
        .await;
        deliver_result(orphaned, Some(gone)).await;
        assert!(
            !pending_row_exists("deliver_gone_result").await,
            "a result whose session is gone is dropped at delivery"
        );

        let manager = "manager_deliver_ws";
        let mut manager_inbox = crate::agent::message_router::register_agent(manager);
        seed_round("deliver_routed_result", Some(manager)).await;
        let routed = complete_durable_job(
            "deliver_routed_result",
            "the round's findings".to_string(),
            MessageKind::AnalyzeToolResult,
            Role::Engineer,
            "caller-user",
            "gui",
            "deliver_result_ws",
            None,
            Some(manager),
            None,
            false,
        )
        .await;
        deliver_result(routed, Some(manager)).await;
        let received = manager_inbox
            .try_recv()
            .expect("a result nobody waits for is routed to its target");
        assert_eq!(received.kind, MessageKind::AnalyzeToolResult);
        crate::agent::message_router::unregister_agent(manager);

        for id in [
            "deliver_awaited_result",
            "deliver_gone_result",
            "deliver_routed_result",
        ] {
            conn.execute("DELETE FROM pending_jobs WHERE id = ?1", params![id])
                .await
                .expect("clean up this test's outbox rows");
        }
    }

    /// The boot replay keeps an awaited result for the session that will consume it, drops it when
    /// that session is gone, and reclaims one already appended.
    #[serial_test::serial(recover_from_restart)]
    #[tokio::test]
    async fn the_boot_replay_keeps_only_a_queued_result_its_session_can_consume() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;

        let kept = "ticket_replay_kept_engineer";
        append_waiting_session(kept, "ask").await;
        seed_round("replay_kept_result", Some(kept)).await;
        let kept_envelope = complete_durable_job(
            "replay_kept_result",
            "kept findings".to_string(),
            MessageKind::AnalyzeToolResult,
            Role::Engineer,
            "caller-user",
            "gui",
            "replay_ws",
            None,
            Some(kept),
            None,
            false,
        )
        .await;
        assert_eq!(
            kept_envelope.pending_job_id.as_deref(),
            Some("replay_kept_result")
        );

        let gone = "ticket_replay_gone_engineer";
        seed_round("replay_gone_result", Some(gone)).await;
        complete_durable_job(
            "replay_gone_result",
            "orphan findings".to_string(),
            MessageKind::AnalyzeToolResult,
            Role::Engineer,
            "caller-user",
            "gui",
            "replay_ws",
            None,
            Some(gone),
            None,
            false,
        )
        .await;

        // Already appended to the conversation: reclaimed, never delivered again.
        let appended = "ticket_replay_appended_engineer";
        seed_round("replay_appended_result", Some(appended)).await;
        complete_durable_job(
            "replay_appended_result",
            "appended findings".to_string(),
            MessageKind::AnalyzeToolResult,
            Role::Engineer,
            "caller-user",
            "gui",
            "replay_ws",
            None,
            Some(appended),
            None,
            false,
        )
        .await;
        append_waiting_session(appended, "appended findings").await;
        replay_pending_jobs(conn, None)
            .await
            .expect("the boot replay runs");

        assert!(
            pending_row_exists("replay_kept_result").await,
            "a result its session will consume is kept"
        );
        assert!(
            !pending_row_exists("replay_gone_result").await,
            "a result whose session is gone is dropped"
        );
        assert!(
            !pending_row_exists("replay_appended_result").await,
            "a result already appended to the conversation is reclaimed"
        );
    }

    /// Ending a stage ends exactly the rounds that stage dispatched.
    #[tokio::test]
    async fn cancel_rounds_for_session_ends_only_that_sessions_rounds() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        for (job_id, target) in [
            ("stage_round_one", "ticket_stage_a_engineer"),
            ("stage_round_two", "ticket_stage_a_engineer"),
            ("other_stage_round", "ticket_stage_b_engineer"),
        ] {
            spawn_job(
                conn,
                job_id,
                "task",
                "cancel_rounds_ws",
                "caller-user",
                "gui",
                Role::Engineer,
                &[NewAgent {
                    agent_id: format!("{job_id}_analyst"),
                    kind: AgentKind::Analyst,
                    idx: Some(0),
                    task: "task".to_string(),
                }],
                &SpawnChild::Analyze,
                Dispatch {
                    target: Some(target),
                    ..Default::default()
                },
            )
            .await
            .expect("seed the round");
        }

        assert_eq!(
            cancel_rounds_for_session("ticket_stage_a_engineer")
                .await
                .expect("the stage's rounds end"),
            2
        );
        assert!(
            !job_row_exists("stage_round_one").await && !job_row_exists("stage_round_two").await,
            "the ended stage's rounds are gone"
        );
        assert!(
            job_row_exists("other_stage_round").await,
            "another session's round is left running"
        );
        conn.execute("DELETE FROM jobs WHERE id = 'other_stage_round'", params![])
            .await
            .expect("clean up this test's other round");
    }

    /// A ticket's stages are ended with it: a suspended one's rounds and queued results go.
    #[tokio::test]
    async fn ending_a_ticket_ends_the_work_its_stages_left_behind() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let ticket = "end_stages_1";
        let stage = format!("ticket_{ticket}_engineer");
        let other = "ticket_end_stages_2_engineer";
        for (job_id, target) in [
            ("end_stages_running", stage.as_str()),
            ("end_stages_queued", stage.as_str()),
            ("end_stages_other_running", other),
            ("end_stages_other_queued", other),
        ] {
            spawn_job(
                conn,
                job_id,
                "task",
                "end_stages_ws",
                "caller-user",
                "gui",
                Role::Engineer,
                &[],
                &SpawnChild::Analyze,
                Dispatch {
                    target: Some(target),
                    ..Default::default()
                },
            )
            .await
            .expect("seed the round");
        }
        for (job_id, target) in [
            ("end_stages_queued", stage.as_str()),
            ("end_stages_other_queued", other),
        ] {
            complete_durable_job(
                job_id,
                "the round's findings".to_string(),
                MessageKind::AnalyzeToolResult,
                Role::Engineer,
                "caller-user",
                "gui",
                "end_stages_ws",
                None,
                Some(target),
                None,
                false,
            )
            .await;
        }

        end_ticket_stages(conn, ticket)
            .await
            .expect("the stages end");

        assert!(
            !job_row_exists("end_stages_running").await,
            "the ended stage's running round is cancelled with it"
        );
        assert!(
            !pending_row_exists("end_stages_queued").await,
            "the ended stage's undelivered result goes with it"
        );
        assert!(
            job_row_exists("end_stages_other_running").await
                && pending_row_exists("end_stages_other_queued").await,
            "another ticket's stages are left alone"
        );
        conn.execute(
            "DELETE FROM jobs WHERE id = 'end_stages_other_running'",
            params![],
        )
        .await
        .expect("clean up this test's other round");
        conn.execute(
            "DELETE FROM pending_jobs WHERE id = 'end_stages_other_queued'",
            params![],
        )
        .await
        .expect("clean up this test's other result");
    }

    /// A phase job's attempt-scoped roster sessions end with it: a verification member's id does
    /// not spell the ticket, so only the roster names it.
    #[tokio::test]
    async fn a_finished_phase_job_ends_its_attempt_scoped_members() {
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let ws = crate::util::test::create_test_workspace("/tmp/test_ws_phase_end", "phase_end_ws")
            .await;
        let store = crate::pipeline::board::store();
        let ticket_id = crate::util::test::make_ticket(
            store,
            &ws,
            "PhaseEnd",
            crate::pipeline::board::TicketPhase::Verification,
        )
        .await;
        let conn = &crate::session::store().conn;
        let job_id = "phase_end_job";
        let member = format!("ticket_{ticket_id}_0_abc_reviewer");
        spawn_job(
            conn,
            job_id,
            "verify it",
            &ws.name,
            "caller-user",
            "gui",
            Role::Reviewer,
            &[NewAgent {
                agent_id: member.clone(),
                kind: AgentKind::Reviewer,
                idx: Some(0),
                task: "verify it".to_string(),
            }],
            &SpawnChild::Phase {
                phase: crate::pipeline::board::TicketPhase::Verification,
                ticket_id: ticket_id.clone(),
            },
            Dispatch::default(),
        )
        .await
        .expect("seed the phase job");
        spawn_job(
            conn,
            "phase_member_round",
            "task",
            &ws.name,
            "caller-user",
            "gui",
            Role::Reviewer,
            &[],
            &SpawnChild::Analyze,
            Dispatch {
                target: Some(&member),
                ..Default::default()
            },
        )
        .await
        .expect("seed the member's round");

        complete_ticket_phase_jobs(conn, &ticket_id)
            .await
            .expect("the phase ends");

        assert!(
            !job_row_exists(job_id).await,
            "the phase job is terminalized"
        );
        assert!(
            !job_row_exists("phase_member_round").await,
            "the member's round ends with the stage its roster named"
        );
    }

    /// A session with its metadata row — the existence check a queued result's delivery rests on.
    async fn append_waiting_session(agent_id: &str, message: &str) {
        let conn = &crate::session::store().conn;
        crate::util::test::seed_session_row(conn, agent_id, "user", message).await;
        let now = db::now();
        conn.execute(
            "INSERT INTO session_metadata (agent_id, last_activity, message_count, image_count, \
             channel, user_name, workspace_name, role, created_at) \
             VALUES (?1, ?2, 1, 0, 'gui', 'caller-user', 'replay_ws', 'engineer', ?2)",
            params![agent_id, now],
        )
        .await
        .expect("seed the session's metadata row");
    }

    /// A launched round addressed to `target`: the row its result must have behind it.
    async fn seed_round(job_id: &str, target: Option<&str>) {
        spawn_job(
            &crate::session::store().conn,
            job_id,
            "the round's task",
            "deliver_result_ws",
            "caller-user",
            "gui",
            Role::Engineer,
            &[NewAgent {
                agent_id: format!("{job_id}_analyst"),
                kind: AgentKind::Analyst,
                idx: Some(0),
                task: "the round's task".to_string(),
            }],
            &SpawnChild::Analyze,
            Dispatch {
                target,
                ..Default::default()
            },
        )
        .await
        .expect("the round's row");
    }

    /// A report is withdrawn by deleting the row it was made durable under: the copy already in an
    /// inbox is refused by the same fact, so a stop never claims a drop that still arrives.
    #[tokio::test]
    async fn a_withdrawn_report_is_refused_by_the_copy_in_an_inbox() {
        crate::util::test::init_management_test_stores().await;
        let id = report_id("withdrawn_record");
        let mut job = crate::agent::message_router::admin_assistant_job(
            "<worker-report>the answer</worker-report>".to_string(),
            MessageKind::ImplementResult,
            None,
        );
        crate::agent::message_router::persist_and_stamp(&mut job, id.clone())
            .await
            .expect("the queued report");
        assert!(
            envelope_wanted(&job).await,
            "a queued report is delivered while its row stands"
        );

        let dropped = withdraw_pending(&crate::session::store().conn, std::slice::from_ref(&id))
            .await
            .expect("withdraw the report");
        assert_eq!(dropped, 1, "the row was there to withdraw");
        assert!(
            !envelope_wanted(&job).await,
            "the copy already routed is refused, so the report really does not arrive"
        );

        // An envelope never made durable has no row to ask: it is delivered best-effort.
        let unpersisted = AgentJob {
            pending_job_id: None,
            ..job
        };
        assert!(envelope_wanted(&unpersisted).await);
    }

    /// The record's stop is the durable truth, so a report queued after it — the window between a
    /// settled turn and its report — is refused too.
    #[tokio::test]
    async fn a_report_queued_after_its_record_was_stopped_is_refused() {
        crate::util::test::init_management_test_stores().await;
        let record = crate::generate_id();
        let branch = crate::address::AgentAddress::worker_branch("asking").id();
        crate::util::test::seed_handover_record(
            &record,
            Role::Worker,
            &branch,
            "agents_ws",
            Outcome::Running,
        )
        .await;
        stop_record(&record, "its holder stopped it")
            .await
            .expect("stop the record");

        let mut job = crate::agent::message_router::admin_assistant_job(
            "<worker-report>the answer</worker-report>".to_string(),
            MessageKind::ImplementResult,
            None,
        );
        crate::agent::message_router::persist_and_stamp(&mut job, report_id(&record))
            .await
            .expect("the queued report");
        assert!(
            !envelope_wanted(&job).await,
            "a report queued after the stop is refused, so the stop's word holds"
        );
    }

    /// A record's own handover is refused at delivery once the record reads `stopped`: the envelope
    /// made durable under the record's id never starts the work a stop has ended.
    #[tokio::test]
    async fn a_handover_of_a_stopped_record_is_refused() {
        crate::util::test::init_management_test_stores().await;
        let record = crate::generate_id();
        let branch = crate::address::AgentAddress::worker_branch("handed_over").id();
        let dispatch = crate::util::test::seed_handover_record(
            &record,
            Role::Worker,
            &branch,
            "agents_ws",
            Outcome::Running,
        )
        .await;
        let job = crate::util::test::queue_handover(&record, &dispatch).await;
        assert!(
            envelope_wanted(&job).await,
            "the handover is delivered while its record runs"
        );
        stop_record(&record, "its holder stopped it")
            .await
            .expect("stop the record");
        assert!(
            !envelope_wanted(&job).await,
            "a handover that outlives the stop does not start the work it would have"
        );
    }

    /// A branch stopped by name marks no record, so the report it already queued still arrives: the
    /// job id is the handle for withdrawing, the name for ending.
    #[tokio::test]
    async fn a_branch_stop_leaves_its_queued_report_to_arrive() {
        crate::util::test::init_management_test_stores().await;
        let branch = crate::address::AgentAddress::worker_branch("branch_report").id();
        let record = crate::generate_id();
        crate::util::test::seed_handover_record(
            &record,
            Role::Worker,
            &branch,
            "agents_ws",
            Outcome::Done,
        )
        .await;
        crate::session::store()
            .set_launch_stopped(&branch, true)
            .await
            .expect("the branch's stopped mark");
        let mut report = crate::agent::message_router::admin_assistant_job(
            "<worker-report>the branch's answer</worker-report>".to_string(),
            MessageKind::ImplementResult,
            None,
        );
        crate::agent::message_router::persist_and_stamp(&mut report, report_id(&record))
            .await
            .expect("the branch's queued report");
        assert!(
            envelope_wanted(&report).await,
            "the branch's own report is not the name's to withdraw"
        );
    }

    /// The one read `result` makes carries the row, the reason it settled by and the answer it
    /// produced — never a neighbouring column.
    #[tokio::test]
    async fn one_read_returns_the_row_its_reason_and_its_answer() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let id = "payload_columns_round_trip";
        let branch = crate::address::AgentAddress::worker_branch("payload").id();
        // The handover record as the dispatch opens it, then settled with its answer and stopped by
        // its holder — the two writers that leave both columns behind.
        crate::util::test::seed_handover_record(
            id,
            Role::Worker,
            &branch,
            "agents_ws",
            Outcome::Running,
        )
        .await;
        settle_record_answered(id, Outcome::Done, Some("the answer")).await;
        stop_record(id, "the reason").await.expect("the reason");

        let read = job_with_payload(conn, id)
            .await
            .expect("the one read")
            .expect("the record");
        assert_eq!(read.row.id, id);
        assert_eq!(read.reason.as_deref(), Some("the reason"));
        assert_eq!(read.answer.as_deref(), Some("the answer"));
    }

    /// A chain consumes each step's row the moment that step's answer is handed on, so the answer
    /// it queued for its asker must survive the delete: withdrawing reports with the row would drop
    /// the very answer the chain just produced.
    #[tokio::test]
    async fn consuming_a_chain_step_leaves_the_answer_it_queued() {
        crate::util::test::init_management_test_stores().await;
        let step = crate::launch::record_id("consumed_chain", 1);
        spawn_job(
            &crate::session::store().conn,
            &step,
            "the step's task",
            "report_ws",
            "admin",
            "gui",
            Role::Worker,
            &[],
            &SpawnChild::Implement,
            Dispatch::default(),
        )
        .await
        .expect("the step's row");
        let mut answer = crate::agent::message_router::admin_assistant_job(
            "<worker-report>the chain's final answer</worker-report>".to_string(),
            MessageKind::ImplementResult,
            None,
        );
        crate::agent::message_router::persist_and_stamp(&mut answer, report_id(&step))
            .await
            .expect("the queued answer");

        delete_chain_step(&step).await.expect("consume the step");

        assert!(
            envelope_wanted(&answer).await,
            "the step's row is gone and its answer is still the asker's"
        );
    }
}
