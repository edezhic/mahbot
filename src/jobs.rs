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

/// Values of `agents.kind` — dispatch-slot kinds; the label is the cohort identity resume reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AgentKind {
    Analyst,
    BlockerVerifier,
    Reviewer,
    Tester,
    Engineer,
    Sanitation,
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
            Self::Sanitation => "sanitation",
        }
    }
}

/// Drain cap before stragglers are force-cancelled; a quit-armed exit bound must outlast it
/// (`shutdown::macos_quit`).
pub(crate) const DRAIN_CAP_SECS: u64 = 10 * 60;

/// Allowance after the drain cap for the closing steps (browser release, joins, checkpoint): the
/// quit-armed exit bound and a takeover launch's wait for the lock both outlast the drain by this.
pub(crate) const CLOSING_ALLOWANCE_SECS: u64 = 300;

/// Stale-purge cutoff (hours), ticket-phase rows only — recoverable from `tickets.phase`. Non-phase
/// jobs and pending envelopes are never time-purged (at-least-once).
pub const PURGE_CUTOFF_HOURS: i64 = 8;

// Only the columns the scan paths read are copied; caller identity is re-queried.

#[derive(Debug, Clone)]
pub(crate) struct JobRow {
    pub id: String,
    pub kind: String,
    /// The job's task text; a chain's original task labels its Running Agents group.
    pub task: String,
    pub workspace_name: String,
    pub retry_count: i64,
    pub ticket_id: Option<String>,
    /// The session that dispatched the job, for provenance.
    pub caller_agent_id: Option<String>,
    /// The absolute folder a delegated round runs in; `None` = the caller's workspace.
    pub exec_dir: Option<String>,
    /// `created_at` — compared with the caller's frame row to tell its round from a leftover.
    pub created_at: String,
    pub updated_at: String,
    pub status: String,
    pub user_name: String,
    /// The conversation a round reports to; empty for a handover record, which names its
    /// answering conversation through [`Self::conversation_agent_id`] instead.
    pub target_agent_id: String,
    /// The conversation holding a record's answer, or empty for a round.
    pub conversation_agent_id: String,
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

/// One outbox row. A launch row (`launch_id` set) keeps `target_agent_id` empty: its destination
/// lives only in the launch record, so there is no second copy to disagree with it. A non-launch
/// result or notice keeps its own target here.
#[derive(Debug, Clone)]
pub(crate) struct PendingJobRow {
    pub id: String,
    pub target_agent_id: String,
    pub launch_id: Option<String>,
    pub envelope: String,
}

crate::columns! {
    JOB_COLUMNS [JOB] {
        ID              => "id",
        KIND            => "kind",
        TASK            => "task",
        WORKSPACE_NAME  => "workspace_name",
        RETRY_COUNT     => "retry_count",
        TICKET_ID       => "ticket_id",
        CALLER_AGENT_ID => "caller_agent_id",
        EXEC_DIR        => "exec_dir",
        CREATED_AT      => "created_at",
        STATUS          => "status",
        USER_NAME       => "user_name",
        TARGET_AGENT_ID => "COALESCE(target_agent_id, '')",
        CONVERSATION_AGENT_ID => "COALESCE(conversation_agent_id, '')",
        UPDATED_AT      => "updated_at",
    }
}

fn job_row_from(row: &Row) -> anyhow::Result<JobRow> {
    Ok(JobRow {
        id: row.get(COL_JOB_ID)?,
        kind: row.get(COL_JOB_KIND)?,
        task: row.get(COL_JOB_TASK)?,
        workspace_name: row.get(COL_JOB_WORKSPACE_NAME)?,
        retry_count: row.get(COL_JOB_RETRY_COUNT)?,
        ticket_id: row.get(COL_JOB_TICKET_ID)?,
        caller_agent_id: row.get(COL_JOB_CALLER_AGENT_ID)?,
        exec_dir: row.get(COL_JOB_EXEC_DIR)?,
        created_at: row.get(COL_JOB_CREATED_AT)?,
        status: row.get(COL_JOB_STATUS)?,
        user_name: row.get(COL_JOB_USER_NAME)?,
        target_agent_id: row.get(COL_JOB_TARGET_AGENT_ID)?,
        conversation_agent_id: row.get(COL_JOB_CONVERSATION_AGENT_ID)?,
        updated_at: row.get(COL_JOB_UPDATED_AT)?,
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
        launch_id: row.get(2)?,
        envelope: row.get(3)?,
    })
}

// Two producers per INSERT — conn (lock-acquiring) and TxGuard (lock-held): never delegate a
// TxGuard call to `conn.execute`.

/// pending_jobs INSERT — producers: `message_router::persist_pending`,
/// `complete_job_with_envelope`.
pub(crate) const PENDING_JOB_INSERT_SQL: &str = "INSERT INTO pending_jobs \
     (id, target_agent_id, launch_id, pinned_launch_id, envelope, created_at) \
     VALUES (?1, ?2, ?3, ?4, ?5, ?6)";

/// INSERT params from an envelope with its explicit destination and launch reference. A non-launch
/// envelope pinned to a launch keeps that launch as its `pinned_launch_id` reference.
pub(crate) fn pending_job_params(
    id: &str,
    envelope: &AgentJob,
    target: &str,
    launch_id: Option<&str>,
    now: &str,
) -> Result<[Value; 6]> {
    let envelope_json = serde_json::to_string(envelope)?;
    let pinned_launch_id = if launch_id.is_none() {
        envelope.launch_id.as_deref()
    } else {
        None
    };
    Ok([
        id.into(),
        target.into(),
        launch_id.into(),
        pinned_launch_id.into(),
        envelope_json.into(),
        now.into(),
    ])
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
    /// The session that dispatched a job, recorded as `caller_agent_id` for provenance (the
    /// confined `agents` holder sees the work it started).
    pub dispatcher: Option<&'a str>,
    /// The session a waiting stage records for its round's result (see [`is_awaited_session`]).
    pub target: Option<&'a str>,
    /// The round's execution directory, so a restart resumes there.
    pub exec_dir: Option<&'a str>,
    /// The launch record the job points at; a resume reloads it as a delegation view rather than
    /// carrying a snapshot copy.
    pub launch_id: Option<&'a str>,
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
    // The launch record is the single home of the launch facts; the job row only points at an
    // existing record. An internal round dispatched by a staffed stage carries no durable launch.
    let launch_id = dispatch.launch_id.map(str::to_string);
    let now = db::now();
    tx.execute(
        "INSERT INTO jobs (id, kind, status, task, workspace_name, user_name, channel, role, \
         ticket_id, retry_count, created_at, updated_at, caller_agent_id, exec_dir, launch_id, \
         target_agent_id) \
         VALUES (?1, ?2, 'launched', ?3, ?4, ?5, ?6, ?7, ?8, 0, ?9, ?9, ?10, ?11, ?12, ?13)",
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
            dispatch.dispatcher,
            dispatch.exec_dir,
            launch_id,
            dispatch.target,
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
        | SpawnChild::ResearchCleanup
        | SpawnChild::TempCleanup
        | SpawnChild::Phase { .. } => {}
        SpawnChild::Research => {
            tx.execute(
                "INSERT INTO research_jobs (id, state) VALUES (?1, ?2)",
                params![id, crate::tools::research::initial_checkpoint()],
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

/// A quick research round's row: deleted when its result is queued.
pub(crate) const ANALYZE_KIND: &str = "analyze";

/// A deep research run's row: deleted when its report is queued.
pub(crate) const RESEARCH_KIND: &str = "research";

/// A finished deep run's cleanup row. It reuses the run's id, so the run's report can wait under
/// that id while the cleanup runs.
pub(crate) const RESEARCH_CLEANUP_KIND: &str = "research_cleanup";

/// A periodic temp cleaner's row (see `crate::temp`); a leftover is terminalized, never resumed.
pub(crate) const TEMP_CLEANUP_KIND: &str = "temp_cleanup";

/// Whether `kind` is a job kind this build still knows: a removed kind is an old record, deleted by
/// migration rather than tolerated here.
#[must_use]
pub(crate) fn is_known_kind(kind: &str) -> bool {
    is_dispatch_kind(kind)
        || kind == TEMP_CLEANUP_KIND
        || crate::pipeline::board::WORKING_PHASES
            .iter()
            .any(|phase| <&str>::from(*phase) == kind)
}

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
const RECORD_KINDS_SQL: &str = "'turn', 'chain'";

/// The `WHERE` fragment keeping only work still able to move — a settled record is not work.
const ACTIVE_STATUSES_SQL: &str = "status NOT IN ('done', 'done_no_answer', 'stopped', 'failed')";

/// Open the record row a handover's id answers: the `jobs` row (kind `turn`) naming the
/// conversation that will hold its answer, written after the handover is durable and before its
/// work leaves, so a completion that arrives first cannot be missed.
pub(crate) async fn open_handover_record(
    id: &str,
    job: &AgentJob,
    target_agent_id: &str,
    launch_id: Option<&str>,
) -> Result<()> {
    let tx = crate::session::store().conn.begin_tx().await?;
    open_handover_record_tx(&tx, id, job, target_agent_id, launch_id).await?;
    tx.commit().await?;
    Ok(())
}

/// [`open_handover_record`] inside a caller-owned transaction.
pub(crate) async fn open_handover_record_tx(
    tx: &TxGuard<'_>,
    id: &str,
    job: &AgentJob,
    target_agent_id: &str,
    launch_id: Option<&str>,
) -> Result<()> {
    let now = db::now();
    tx.execute(
        "INSERT INTO jobs (id, kind, status, task, workspace_name, user_name, channel, role, \
         retry_count, created_at, updated_at, conversation_agent_id, launch_id) \
         VALUES (?1, ?2, 'launched', ?3, ?4, ?5, ?6, ?7, 0, ?8, ?8, ?9, ?10) \
         ON CONFLICT (id) DO NOTHING",
        params![
            id,
            TURN_KIND,
            "",
            job.workspace_name.as_str(),
            job.user_name.as_str(),
            job.channel.as_str(),
            job.role.as_str(),
            now,
            target_agent_id,
            launch_id,
        ],
    )
    .await
    .with_context(|| format!("failed to open the handover record {id}"))?;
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
         retry_count, chain_steps, created_at, updated_at) \
         VALUES (?1, ?2, 'launched', ?3, ?4, ?5, ?6, ?7, 0, ?8, ?9, ?9) \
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
            now.clone(),
        ],
    )
    .await
    .with_context(|| format!("failed to open the chain record {}", chain.id))?;
    // A re-issued chain starts with fresh launch snapshots: detach the previous run's records. A
    // launch still pinned by a session or queued envelope survives the sweep; unreferenced
    // previous snapshots are reclaimed by the launch-record sweep.
    crate::launch_record::detach_chain_launches_tx(&tx, &chain.id)
        .await
        .with_context(|| {
            format!(
                "failed to detach the previous launches of chain {}",
                chain.id
            )
        })?;
    // The previous run's step messages and notices keep their pending ids in the sessions; clear
    // those bindings so a re-issued step that has not appended its message yet cannot be matched
    // to the old run's answer or notice by the deterministic record id.
    let step_ids: Vec<Value> = (1..=crate::launch::MAX_STEPS)
        .flat_map(|step| {
            let id = crate::launch::record_id(&chain.id, step);
            [Value::from(report_id(&id)), Value::from(id)]
        })
        .collect();
    tx.execute(
        &format!(
            "UPDATE sessions SET pending_job_id = NULL WHERE pending_job_id IN ({})",
            db::sql_in_placeholders(step_ids.len())
        ),
        step_ids.clone(),
    )
    .await
    .context("clear a re-issued chain's previous step bindings")?;
    // The previous run's still-queued step and notice envelopes share the deterministic ids the
    // new run reuses: drop them so the new handovers do not collide and an old notice cannot stand
    // for the new run's.
    tx.execute(
        &format!(
            "DELETE FROM pending_jobs WHERE id IN ({})",
            db::sql_in_placeholders(step_ids.len())
        ),
        step_ids,
    )
    .await
    .context("clear a re-issued chain's previous pending rows")?;
    // The re-arm, in the same tx: a run in flight must never show the previous run's answer, and
    // its conversation pointer resets so the new run names its answering conversation afresh.
    tx.execute(
        "UPDATE jobs SET status = ?2, reason = NULL, answer = NULL, chain_steps = ?3, \
         created_at = ?4, updated_at = ?4, conversation_agent_id = NULL \
         WHERE id = ?1",
        params![
            chain.id.as_str(),
            Outcome::Running.as_str(),
            chain_steps,
            now
        ],
    )
    .await
    .with_context(|| format!("failed to re-arm the chain record {}", chain.id))?;
    tx.commit().await?;
    Ok(())
}

/// Name the conversation holding a record's answer — the chain's final step. The pointer rewrite
/// is idempotent, so a replayed finish is a no-op.
pub(crate) async fn attach_conversation(job_id: &str, agent_id: &str) -> Result<()> {
    let conn = &crate::session::store().conn;
    conn.execute(
        "UPDATE jobs SET conversation_agent_id = ?2 WHERE id = ?1",
        params![job_id, agent_id],
    )
    .await
    .with_context(|| format!("failed to record the answer's conversation for {job_id}"))?;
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
/// reasoning and replay frame. `selector` names the row — its id, or its conversation pointer.
async fn settle_where(
    selector: &str,
    key: &str,
    state: Outcome,
    reason: Option<&str>,
    answer: Option<&str>,
) {
    let conn = &crate::session::store().conn;
    if let Err(e) = conn
        .execute(
            &format!(
                "UPDATE jobs SET status = ?2, reason = ?3, answer = ?4, updated_at = ?5 \
                 WHERE {selector} AND status = 'launched' AND kind IN ({RECORD_KINDS_SQL})"
            ),
            params![key, state.as_str(), reason, answer, db::now()],
        )
        .await
    {
        warn!(key, error = %e, "Failed to settle a handover's record");
    }
}

/// Settle the record row a handover's id names.
pub(crate) async fn settle_record(id: &str, state: Outcome, reason: Option<&str>) {
    settle_where("id = ?1", id, state, reason, None).await;
}

/// End a record a holder deliberately stopped: settle the row as stopped — whatever a stop path
/// already wrote, because a deliberate stop is the truth and a record that reads `failed` after one
/// lies. The stopped status is what refuses a report queued after the stop and a handover never
/// started; the caller withdraws the queued envelopes once this has succeeded
/// ([`withdraw_pending`]), so a failure here leaves the queue as it was.
pub(crate) async fn stop_record(id: &str, reason: &str) -> Result<()> {
    crate::session::store()
        .conn
        .execute(
            "UPDATE jobs SET status = ?2, reason = ?3, updated_at = ?4 WHERE id = ?1",
            params![id, Outcome::Stopped.as_str(), reason, db::now()],
        )
        .await?;
    Ok(())
}

/// Record a deliberate chain stop in the chain's own durable row: only a `launched` row moves, so a
/// missing or already-settled row is a no-op — nothing is running to record. A failed write is
/// returned rather than swallowed: a stop must not report success the row does not hold.
pub(crate) async fn stop_chain_record(chain_id: &str, reason: &str) -> Result<()> {
    crate::session::store()
        .conn
        .execute(
            "UPDATE jobs SET status = ?2, reason = ?3, updated_at = ?4 \
             WHERE id = ?1 AND kind = ?5 AND status = ?6",
            params![
                chain_id,
                Outcome::Stopped.as_str(),
                reason,
                db::now(),
                CHAIN_KIND,
                Outcome::Running.as_str(),
            ],
        )
        .await
        .with_context(|| format!("failed to stop the chain record {chain_id}"))?;
    Ok(())
}

/// Settle a record with the answer it produced; `None` means it finished with nothing to say. A
/// `done` record always carries a non-empty answer — an empty one is `done_no_answer`.
pub(crate) async fn settle_record_answered(id: &str, mut state: Outcome, mut answer: Option<&str>) {
    if state == Outcome::Done && answer.is_none_or(|answer| answer.trim().is_empty()) {
        state = Outcome::Empty;
        answer = None;
    }
    settle_where("id = ?1", id, state, None, answer).await;
}

/// A refused handover has no answer coming, so its record must not read as launched.
pub(crate) async fn settle_dropped(pending_job_id: Option<&str>, reason: &str) {
    if let Some(id) = pending_job_id {
        settle_record(id, Outcome::Failed, Some(reason)).await;
    }
}

/// Whether the record's own turn message is bound in `agent_id`'s conversation; `None` when the
/// read failed.
async fn session_message_bound(agent_id: &str, pending_job_id: &str) -> Option<bool> {
    row_answers(
        "does a handover's own message stand in its conversation",
        "SELECT 1 FROM sessions WHERE agent_id = ?1 AND role = 'user' \
         AND pending_job_id = ?2 LIMIT 1",
        params![agent_id, pending_job_id],
    )
    .await
}

/// The final answer of a legacy record with no message binding: the newest row of the conversation
/// created after the record was opened must be an assistant answer, decoded (a tool-call frame or
/// a row the turn continued past is not an answer).
async fn legacy_record_answer(agent_id: &str, created_at: &str) -> Result<Option<String>> {
    let rows = crate::session::store()
        .conn
        .query(
            "SELECT role, content FROM sessions WHERE created_at > ?2 AND agent_id = ?1 \
             ORDER BY id DESC LIMIT 1",
            params![agent_id, created_at],
        )
        .await
        .context("read a record's answer from its conversation")?;
    let Some(row) = rows.first() else {
        return Ok(None);
    };
    let role: String = row.get(0)?;
    let Ok(role) = role.parse::<crate::ChatRole>() else {
        return Ok(None);
    };
    let content: String = row.get(1)?;
    Ok(crate::session::SessionStore::assistant_answer_text(
        role, &content,
    ))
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

/// Whether the queued envelope `id` still stands; `None` when the read failed (which proves
/// nothing, so the caller decides).
pub(crate) async fn pending_envelope_stands(id: &str) -> Option<bool> {
    row_answers(QUEUED_ENVELOPE_QUESTION, QUEUED_ENVELOPE_SQL, params![id]).await
}

/// Settle every record a previous process left `launched`: done (with the answer its own turn
/// produced) when that turn finalized before the stop, failed when the conversation and its
/// envelope are both gone, left alone while its work still stands for replay or recovery. A chain
/// record is settled by the chain's own hand-off ([`crate::tools::chain`]) and only fails here when
/// none of its step records is left. Runs BEFORE the boot replay, so a drained handover is
/// completed by it.
pub async fn settle_interrupted_records() {
    // Only the record kinds: a work row is left for the boot scan after this sweep.
    let rows = match crate::session::store()
        .conn
        .query(
            &format!(
                "SELECT id, chain_steps, created_at, COALESCE(conversation_agent_id, ''), \
                 EXISTS(SELECT 1 FROM launches l WHERE l.id = jobs.launch_id AND l.extract IS NOT NULL) \
                 FROM jobs WHERE status = 'launched' AND kind IN ({RECORD_KINDS_SQL})"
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
        let conversation = row.get::<String>(3).unwrap_or_default();
        let has_extract = row
            .get::<Option<i64>>(4)
            .ok()
            .flatten()
            .is_some_and(|flag| flag != 0);
        if let Some(steps) = chain_steps {
            // A chain's row is the chain's own: its hand-off settles it with the final answer. Here
            // it fails only when no step record is left to hand anything on.
            if chain_has_records(&id, 1..=steps).await == Some(false) {
                settle_record(&id, Outcome::Failed, Some(STOPPED_MID_FLIGHT)).await;
            }
            continue;
        }
        if conversation.is_empty() {
            if pending_envelope_stands(&id).await == Some(false) {
                settle_record(&id, Outcome::Failed, Some(STOPPED_MID_FLIGHT)).await;
            }
            continue;
        }
        // An extract launch's stored answer must be the transformed JSON, which only the replay
        // path can produce; leave the record for it while its envelope still stands.
        if has_extract && pending_envelope_stands(&id).await != Some(false) {
            continue;
        }
        // The record's own turn produced its final answer before the stop: store that answer, never
        // an empty `done`. A tool-call frame is not an answer.
        match crate::session::store()
            .completed_answer_for(&conversation, &id)
            .await
        {
            Ok(Some(answer)) => {
                settle_record_answered(&id, Outcome::Done, Some(&answer)).await;
                continue;
            }
            Ok(None) => {}
            Err(e) => {
                warn!(record = %id, error = %e, "Failed to read an interrupted record's answer");
                continue;
            }
        }
        // A turn ended by `sleep` said nothing on purpose: that is `done_no_answer`.
        if crate::session::store().get_sleep_ended(&conversation).await {
            settle_record_answered(&id, Outcome::Empty, None).await;
            continue;
        }
        let bound = session_message_bound(&conversation, &id).await;
        let envelope_stands = match bound {
            Some(false) => pending_envelope_stands(&id).await,
            _ => None,
        };
        // A legacy record (no message binding, no queued envelope) still settles from the newest
        // assistant row after it was opened, when that row is a final answer.
        if bound == Some(false)
            && envelope_stands == Some(false)
            && let Ok(Some(answer)) = legacy_record_answer(&conversation, &created_at).await
        {
            settle_record_answered(&id, Outcome::Done, Some(&answer)).await;
            continue;
        }
        // A message that landed unanswered is recovery's to answer, and its answer settles this
        // record; failing a record either will answer would contradict the conversation.
        let in_flight = match bound {
            Some(false) => match row_answers(
                "does a handover's conversation still stand",
                "SELECT 1 FROM sessions WHERE role = 'user' AND created_at > ?2 AND agent_id = ?1 \
                 LIMIT 1",
                params![conversation.as_str(), created_at.as_str()],
            )
            .await
            {
                // The message never landed: only its queued envelope can still answer it, and a
                // failed read proves nothing — both leave the record alone.
                Some(false) => envelope_stands.unwrap_or(true),
                Some(true) | None => true,
            },
            // A landed message, or a failed read that proves nothing — leave the record alone.
            Some(true) | None => true,
        };
        if !in_flight {
            settle_record(&id, Outcome::Failed, Some(STOPPED_MID_FLIGHT)).await;
        }
    }
}

/// Delete records past their retention: settled before `cutoff`, or opened before it and never
/// settled — `updated_at` moves on both, so one bound covers each. `cutoff` is an RFC 3339
/// timestamp, the shape `db::now()` writes. Also reclaims launch records nothing refers to any
/// more.
pub async fn purge_expired_records(cutoff: String) -> Result<u64> {
    let conn = &crate::session::store().conn;
    let deadline = std::time::Instant::now() + RECORD_PURGE_BUDGET;
    let mut total = 0u64;
    loop {
        // Turso 0.8.3 cannot parse `DELETE … LIMIT`, so the bound is an id subquery. Records no
        // longer have roster rows; a round's roster still cascades with the job's own.
        let batch = format!(
            "id IN (SELECT id FROM jobs WHERE kind IN ({RECORD_KINDS_SQL}) \
             AND updated_at < ?1 LIMIT ?2)"
        );
        let deleted = conn
            .execute(
                &format!("DELETE FROM jobs WHERE {batch}"),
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
    crate::launch_record::purge_orphans(conn).await?;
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
    /// The envelope is queued.
    Queued,
    /// The round's own row was already gone, so nothing was queued and the result is dropped.
    RoundGone,
    /// The round's cancel fired while its result was written: the row stays for the sweep, the
    /// result is dropped.
    Cancelled,
}

/// Complete a job whose result is a durable envelope in ONE tx: INSERT pending_jobs (id = source
/// jobs.id) and DELETE the round's row. A failed
/// INSERT rolls back and keeps the round's row, so a boot resume delivers again — a caller that
/// waits for the result releases that row instead (it is the wait's proof of work), and
/// [`QueueOutcome`] says what became of the result.
pub(crate) async fn complete_job_with_envelope(
    conn: &Connection,
    job_id: &str,
    envelope: &AgentJob,
    target: &str,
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
    tx.execute(
        PENDING_JOB_INSERT_SQL,
        pending_job_params(job_id, envelope, target, None, &now).context("serialize envelope")?,
    )
    .await
    .with_context(|| format!("failed to persist envelope for job {job_id}"))?;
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
/// session. The returned envelope carries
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
) -> AgentJob {
    let mut envelope = AgentJob::new(
        content,
        workspace_name.to_string(),
        user_name.to_string(),
        channel.to_string(),
        kind,
        caller_role,
    );
    envelope.pending_job_id = Some(job_id.to_string());
    // A result pins the launch that dispatched the round, not whichever launch later moved the
    // branch's session pointer.
    envelope.launch_id = custom.as_ref().and_then(|launch| launch.id.clone());
    // A round that ended first queues nothing. A failed INSERT keeps the round's row so the boot
    // resume delivers again — except for a waiting session, whose row is released here.
    let address = delivery_asker(
        target,
        custom.as_ref(),
        user_name,
        caller_role,
        workspace_name,
    );
    match complete_job_with_envelope(&crate::session::store().conn, job_id, &envelope, &address)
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
    let placeholders = db::sql_in_placeholders(values.len());
    let deleted = conn
        .execute(
            &format!("DELETE FROM pending_jobs WHERE id IN ({placeholders})"),
            values,
        )
        .await
        .context("withdraw queued envelopes")?;
    Ok(deleted)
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
    // A recovery retry whose envelope was reclaimed after its message landed has no pending row to
    // ask: only its record's own stop withdraws it.
    let sql = if job.kind == MessageKind::RecoveryRetry {
        "SELECT NOT EXISTS(SELECT 1 FROM jobs WHERE id = ?2 AND status = ?3)"
    } else {
        "SELECT EXISTS(SELECT 1 FROM pending_jobs WHERE id = ?1) \
         AND NOT EXISTS(SELECT 1 FROM jobs WHERE id = ?2 AND status = ?3)"
    };
    match crate::session::store()
        .conn
        .query_optional(sql, params![id, record, Outcome::Stopped.as_str()], |row| {
            row.get::<i64>(0)
        })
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
    /// targeted recipient of the job row while it stands. The dispatcher column is provenance,
    /// never the stored asker.
    async fn stored(&self, run_id: &str) -> anyhow::Result<Option<String>> {
        let pending_address = crate::launch_record::address_or_launch_sql("p", "target_agent_id");
        let job_address = crate::launch_record::address_or_launch_sql("j", "target_agent_id");
        let sql = format!(
            "SELECT COALESCE(\
             (SELECT {pending_address} \
              FROM pending_jobs p LEFT JOIN launches l ON l.id = p.launch_id WHERE p.id = ?1), \
             (SELECT {job_address} \
              FROM jobs j LEFT JOIN launches l ON l.id = j.launch_id WHERE j.id = ?1))"
        );
        match self {
            Self::Conn(conn) => conn
                .query_optional(sql.as_str(), params![run_id], |row| {
                    row.get::<Option<String>>(0)
                })
                .await
                .map(Option::flatten),
            Self::Tx(tx) => tx
                .query_map_strict(sql.as_str(), params![run_id], |row| {
                    row.get::<Option<String>>(0)
                })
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
    let address = crate::launch_record::address_or_launch_sql("p", "target_agent_id");
    let raw = conn
        .query_optional(
            &format!(
                "SELECT {address}, p.envelope \
                 FROM pending_jobs p LEFT JOIN launches l ON l.id = p.launch_id WHERE p.id = ?1"
            ),
            params![id],
            |r| Ok::<_, anyhow::Error>((r.get::<String>(0)?, r.get::<String>(1)?)),
        )
        .await
        .context("read a queued result")?;
    let Some((target, raw)) = raw else {
        return Ok(None);
    };
    let job = serde_json::from_str(&raw)
        .with_context(|| format!("pending job {id} envelope is unreadable"))?;
    Ok(Some((job, target)))
}

/// The results queued for a waiting session, oldest first, as `(row id, content)`.
#[cfg(test)]
pub(crate) async fn pending_results(target_agent_id: &str) -> Result<Vec<(String, String)>> {
    Ok(pending_result_jobs(target_agent_id)
        .await?
        .into_iter()
        .map(|(id, job)| (id, job.content))
        .collect())
}

/// The queued result envelopes of a waiting session, oldest first.
pub(crate) async fn pending_result_jobs(target_agent_id: &str) -> Result<Vec<(String, AgentJob)>> {
    let rows = crate::session::store()
        .conn
        .query(
            "SELECT id, target_agent_id, launch_id, envelope FROM pending_jobs \
             WHERE target_agent_id = ?1 ORDER BY created_at, id",
            params![target_agent_id],
        )
        .await
        .context("list a session's queued results")?;
    let rows: Vec<PendingJobRow> = rows.iter().map(pending_row_from).collect::<Result<_>>()?;
    let mut results = Vec::new();
    for row in rows {
        let job: AgentJob = match serde_json::from_str(&row.envelope) {
            Ok(job) => job,
            Err(e) => {
                warn!(
                    pending_job = %row.id,
                    target = %target_agent_id,
                    error = %e,
                    "Skipping an unreadable queued result",
                );
                continue;
            }
        };
        if is_awaited_result(&job, target_agent_id) {
            results.push((row.id, job));
        }
    }
    Ok(results)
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
            if let Err(e) = crate::cancel::cancel_research_run(id).await {
                warn!(round = %id, error = %e, "Failed to cancel a session's deep research run");
            }
            continue;
        }
        if let Err(e) = crate::cancel::clear_quick_round(conn, id, None).await {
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
    let placeholders = db::sql_in_placeholders(ids.len());
    tx.execute(
        &format!("DELETE FROM pending_jobs WHERE id IN ({placeholders})"),
        ids.to_vec(),
    )
    .await
    .context("delete the durable record's queued envelope")?;
    tx.execute(
        &format!("DELETE FROM jobs WHERE id IN ({placeholders})"),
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

/// Delete every record in `ids` from the durable tables.
pub(crate) async fn delete_round_rows(conn: &Connection, job_id: &str) -> Result<()> {
    delete_records(conn, &[Value::from(job_id)]).await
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
        if let Err(e) = crate::cancel::cancel_research_run(&id).await {
            warn!(round = %id, error = %e, "Failed to cancel a research run of the abandoned workspace");
        }
        cancelled += 1;
    }
    Ok(cancelled)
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
    let pending_address = crate::launch_record::address_or_launch_sql("p", "target_agent_id");
    let rows = conn
        .query(
            &format!(
                "SELECT target_agent_id FROM jobs WHERE target_agent_id IS NOT NULL \
                 UNION SELECT {pending_address} FROM pending_jobs p \
                 LEFT JOIN launches l ON l.id = p.launch_id \
                 WHERE {pending_address} IS NOT NULL"
            ),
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
    match cancel_dispatched_branches(agent_id).await {
        Ok(0) => {}
        Ok(cancelled) => info!(
            agent_id = %agent_id,
            cancelled,
            "Stage ended — its worker branches were cancelled",
        ),
        Err(e) => warn!(
            agent_id = %agent_id,
            error = %e,
            "Failed to cancel a finished stage's worker branches",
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
/// `tickets.assigned_to`. Keyed on (job_id, agent_id). The insert half is [`AGENT_INSERT_SQL`],
/// which creates `launched`.
pub(crate) async fn upsert_job_agent(
    conn: &Connection,
    job_id: &str,
    agent_id: &str,
    kind: AgentKind,
    task: &str,
    role_name: Option<&str>,
) -> Result<()> {
    let insert = format!("{AGENT_INSERT_SQL} ON CONFLICT(job_id, agent_id) DO NOTHING");
    conn.upsert_row(
        "UPDATE agents SET status = ?1, task = ?5, role_name = ?4 \
         WHERE job_id = ?2 AND agent_id = ?3",
        || params![Outcome::Running.as_str(), job_id, agent_id, role_name, task],
        &insert,
        agent_params(job_id, agent_id, kind, None, task, role_name),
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
/// shared by the result address and the analyze cancel's ownership check.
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

/// Whether a completed dispatch's result is consumed by the session that dispatched it.
#[must_use]
pub(crate) fn is_awaited_result(envelope: &AgentJob, target: &str) -> bool {
    is_awaited_session(target)
        && matches!(
            envelope.kind,
            MessageKind::AnalyzeToolResult
                | MessageKind::ResearchResult
                | MessageKind::ImplementResult
        )
}

/// Whether `launch` is a stage-dispatched worker branch: a worker launch whose report returns to
/// an awaited session. Its pending launch row is the stage's only durable marker that the worker
/// is out, and its report is an `ImplementResult` the wait loop consumes.
#[must_use]
fn is_stage_worker_dispatch_launch(launch: &crate::Launch) -> bool {
    launch.role == Role::Worker
        && launch
            .reply_to
            .as_ref()
            .is_some_and(|asker| is_awaited_session(&asker.agent_id))
}

/// Every pending stage-dispatched worker launch: all branches for `None`, one branch otherwise.
/// The one scan shared by identity lookup, periodic reconciliation and branch selection.
async fn stage_worker_launch_rows(
    conn: &Connection,
    agent_id: Option<&str>,
) -> Result<Vec<(String, crate::Launch)>> {
    let launches = match agent_id {
        Some(agent_id) => crate::launch_record::pending_launches_for(conn, agent_id).await?,
        None => crate::launch_record::all_pending_launches(conn).await?,
    };
    Ok(launches
        .into_iter()
        .filter(|launch| {
            is_stage_worker_dispatch_launch(launch)
                && agent_id.is_none_or(|agent_id| launch.agent_id.as_str() == agent_id)
        })
        .filter_map(|launch| launch.id.clone().map(|id| (id, launch)))
        .collect())
}

/// Every pending launch envelope of a stage-dispatched worker branch: one per dispatch still out.
pub(crate) async fn stage_worker_launch_ids(agent_id: &str) -> Result<Vec<String>> {
    let conn = &crate::session::store().conn;
    Ok(stage_worker_launch_rows(conn, Some(agent_id))
        .await?
        .into_iter()
        .map(|(record, _)| record)
        .collect())
}

/// Worker branches with a pending stage-dispatched launch, one scan per dead-session poll.
pub(crate) async fn pending_stage_worker_branches() -> Result<HashSet<String>> {
    let conn = &crate::session::store().conn;
    Ok(stage_worker_launch_rows(conn, None)
        .await?
        .into_iter()
        .map(|(_, launch)| launch.agent_id)
        .collect())
}

/// The worker launch a pending record carries, for report routing; `None` when the row is gone or
/// is not a worker launch.
pub(crate) async fn pending_worker_launch(id: &str) -> Result<Option<crate::Launch>> {
    let conn = &crate::session::store().conn;
    Ok(crate::launch_record::pending_launch(conn, id)
        .await?
        .filter(|launch| launch.role == Role::Worker))
}

/// Drop a stage-dispatched worker branch's pending launches after recovery gave up, so its stage
/// stops waiting, and mark the branch stopped so a restart does not revive it. The deletes and the
/// stop mark commit in one transaction: the first failure rolls the whole abandon back; returns
/// whether every launch and the stop mark were written.
pub(crate) async fn abandon_stage_worker_launch(agent_id: &str) -> bool {
    let records = match stage_worker_launch_ids(agent_id).await {
        Ok(records) => records,
        Err(e) => {
            warn!(
                branch = %agent_id,
                error = %e,
                "Failed to list an abandoned worker branch's launch records",
            );
            return false;
        }
    };
    let conn = &crate::session::store().conn;
    // Nothing was launched by this branch: do not stamp a stale stop mark where a fresh launch
    // could later land before its own turn clears it.
    if records.is_empty() {
        return true;
    }
    let tx = match conn.begin_tx().await {
        Ok(tx) => tx,
        Err(e) => {
            warn!(branch = %agent_id, error = %e, "Failed to begin abandoning a worker branch");
            return false;
        }
    };
    for record in &records {
        if let Err(e) = tx
            .execute(
                "DELETE FROM pending_jobs WHERE id = ?1",
                params![record.as_str()],
            )
            .await
        {
            warn!(
                branch = %agent_id,
                pending_job = %record,
                error = %e,
                "Failed to drop an abandoned worker branch's launch record",
            );
            let _ = tx.rollback().await;
            return false;
        }
    }
    if let Err(e) = crate::session::SessionStore::set_launch_stopped_in_tx(&tx, agent_id).await {
        warn!(
            branch = %agent_id,
            error = %e,
            "Failed to mark an abandoned worker branch stopped",
        );
        let _ = tx.rollback().await;
        return false;
    }
    if let Err(e) = tx.commit().await {
        warn!(
            branch = %agent_id,
            error = %e,
            "Failed to commit abandoning a worker branch",
        );
        return false;
    }
    true
}

/// One pending launch envelope whose launch asked to report back to a session: its target and
/// whether the report is a worker branch's awaited result.
struct PendingDispatch {
    target: String,
    awaited: bool,
}

/// Every pending envelope whose launch asked to report back to `target_agent_id`. One read serves
/// both the outstanding count and the branch cancellation.
async fn pending_dispatches_for(target_agent_id: &str) -> Result<Vec<PendingDispatch>> {
    let conn = &crate::session::store().conn;
    let launches = crate::launch_record::pending_dispatches_asked_by(conn, target_agent_id).await?;
    Ok(launches
        .into_iter()
        .map(|launch| PendingDispatch {
            awaited: is_stage_worker_dispatch_launch(&launch),
            target: launch.agent_id,
        })
        .collect())
}

/// Worker branches a waiting stage dispatched and whose report has not yet arrived: the pending
/// launch envelopes the stage's own launch asked to report back to it, restricted to worker
/// branches whose `ImplementResult` the wait loop consumes.
pub(crate) async fn outstanding_dispatches(target_agent_id: &str) -> Result<usize> {
    Ok(pending_dispatches_for(target_agent_id)
        .await?
        .iter()
        .filter(|dispatch| dispatch.awaited)
        .count())
}

/// Cancel the worker branches a stage dispatched: a branch whose launch asked to report back to
/// this stage is stopped and withdrawn.
pub(crate) async fn cancel_dispatched_branches(target_agent_id: &str) -> Result<usize> {
    let branches: HashSet<String> = pending_dispatches_for(target_agent_id)
        .await?
        .into_iter()
        .map(|dispatch| dispatch.target)
        .collect();
    for branch in &branches {
        if let Err(e) = crate::launch::stop(branch).await {
            warn!(branch = %branch, error = %e, "Failed to cancel a stage-dispatched worker branch");
        }
    }
    Ok(branches.len())
}

/// Hand a completed round's result over: a session that waits keeps the queued envelope, every
/// other result is routed. A waiting session that is gone is dropped here.
pub(crate) async fn deliver_result(envelope: AgentJob, target: &str) {
    if is_awaited_result(&envelope, target) {
        // Nothing was queued: the completion that decided so logged it, and there is no address.
        if let Some(id) = &envelope.pending_job_id {
            drop_result_if_session_gone(&crate::session::store().conn, id, target).await;
        }
        return;
    }
    crate::agent::message_router::route(target, envelope);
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
            if let Err(e) = delete_delivered_result(conn, id).await {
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
    /// The launch snapshot; `None` for built-in callers.
    pub custom_launch: Option<Box<crate::Launch>>,
    /// The dispatching session a waiting stage (or the maintainer) records.
    pub target_agent_id: Option<String>,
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

/// A chain's durable record: its stored status token, reason and final answer.
pub(crate) struct ChainRecordState {
    pub status: String,
    pub reason: Option<String>,
    pub answer: Option<String>,
    /// When the current run of this chain opened; notices older than this belong to a previous
    /// run of the same deterministic chain identity.
    pub created_at: String,
}

/// The stored state of a chain's durable record: `Ok(Some(state))` when the row exists, `Ok(None)`
/// when it does not, and `Err` when the read failed — a read failure proves nothing, so every chain
/// gate treats it as stopped.
pub(crate) async fn chain_record_state(chain_id: &str) -> Result<Option<ChainRecordState>> {
    let row = crate::session::store()
        .conn
        .query_optional(
            "SELECT status, reason, answer, created_at FROM jobs WHERE id = ?1 AND kind = ?2",
            params![chain_id, CHAIN_KIND],
            |row| {
                Ok::<_, anyhow::Error>(ChainRecordState {
                    status: row.get::<String>(0)?,
                    reason: row.get::<Option<String>>(1)?,
                    answer: row.get::<Option<String>>(2)?,
                    created_at: row.get::<String>(3)?,
                })
            },
        )
        .await
        .context("read a chain's record state")?;
    Ok(row)
}

/// Whether the chain's durable record reads `stopped` — the one stop fact, so a stop survives a
/// restart. A missing or settled (not `stopped`) row answers `Some(false)`; a read that failed
/// answers `None`, and every chain gate treats that as stopped.
pub(crate) async fn chain_stopped(chain_id: &str) -> Option<bool> {
    match chain_record_state(chain_id).await {
        Ok(Some(state)) => Some(state.status == Outcome::Stopped.as_str()),
        Ok(None) => Some(false),
        Err(_) => None,
    }
}

/// Every chain step still queued in a pending launch, with its conversation.
async fn pending_chains() -> Result<Vec<(String, crate::launch::Chain)>> {
    let conn = &crate::session::store().conn;
    let launches = crate::launch_record::all_pending_launches(conn).await?;
    Ok(launches
        .into_iter()
        .filter_map(|launch| {
            launch
                .chain
                .as_ref()
                .map(|chain| (launch.agent_id.clone(), chain.as_ref().clone()))
        })
        .collect())
}

/// The chain step a conversation's pending launch carries, if one does.
#[cfg(test)]
pub(crate) async fn pending_chain_for(agent_id: &str) -> Result<Option<crate::launch::Chain>> {
    let conn = &crate::session::store().conn;
    let launches = crate::launch_record::pending_launches_for(conn, agent_id).await?;
    Ok(launches
        .into_iter()
        .find_map(|launch| launch.chain.as_deref().cloned()))
}

/// The conversations addressed by pending envelopes that carry a chain step.
pub(crate) async fn pending_chain_targets() -> Result<Vec<String>> {
    let mut targets = BTreeSet::new();
    for (target, _) in pending_chains().await? {
        targets.insert(target);
    }
    Ok(targets.into_iter().collect())
}

/// The conversations a chain's steps are running in, with each one's step number: the pending
/// envelopes carrying the chain — the one source for a step's record.
pub(crate) async fn chain_sessions(chain_id: &str) -> Result<Vec<(String, usize)>> {
    let mut sessions = Vec::new();
    let mut seen = HashSet::new();
    for (agent_id, chain) in pending_chains().await? {
        if chain.id == chain_id && seen.insert(agent_id.clone()) {
            sessions.push((agent_id, chain.step));
        }
    }
    Ok(sessions)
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

/// Retire every conversation of a chain: its dangling turn must never resume as an ordinary
/// delegation.
pub(crate) async fn retire_chain_sessions(chain_id: &str) -> Result<()> {
    for (agent_id, _) in chain_sessions(chain_id).await? {
        retire_chain_session(&agent_id).await?;
    }
    Ok(())
}

/// Retire ONE conversation from its chain step: the deliberate-stop mark keeps recovery away. Its
/// pending envelope is dropped by the chain's record cleanup.
pub(crate) async fn retire_chain_session(agent_id: &str) -> Result<()> {
    crate::session::store()
        .set_launch_stopped(agent_id, true)
        .await
        .context("mark a retired chain step's conversation stopped")
}

async fn job_caller(conn: &Connection, job_id: &str) -> Result<Option<JobCaller>> {
    let row = conn
        .query_optional(
            "SELECT task, role, user_name, channel, launch_id, target_agent_id \
             FROM jobs WHERE id = ?1",
            params![job_id],
            |r| {
                Ok::<_, anyhow::Error>((
                    r.get::<String>(0)?,
                    r.get::<String>(1)?,
                    r.get::<String>(2)?,
                    r.get::<String>(3)?,
                    r.get::<Option<String>>(4)?,
                    r.get::<Option<String>>(5)?,
                ))
            },
        )
        .await
        .context("load job caller")?;
    let Some((task, role, user_name, channel, launch_id, target_agent_id)) = row else {
        return Ok(None);
    };
    let custom_launch = match launch_id {
        Some(id) => crate::launch_record::get(conn, &id)
            .await?
            .map(|launch| Box::new(launch.delegation_snapshot())),
        None => None,
    };
    Ok(Some(JobCaller {
        task,
        role,
        user_name,
        channel,
        custom_launch,
        target_agent_id,
    }))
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
    let Some(exec_dir) = conn
        .query_optional(
            "SELECT exec_dir FROM jobs WHERE id = ?1 AND kind = ?2 AND target_agent_id = ?3",
            params![job_id, ANALYZE_KIND, caller],
            |r| r.get::<Option<String>>(0),
        )
        .await
        .context("read the round's own row")?
    else {
        return Ok(None);
    };
    Ok(Some(CallerAnalyzeRound { exec_dir }))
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

/// The newest tool call recorded for one conversation: its log row id, tool name and timestamp.
#[derive(Debug, Clone)]
pub(crate) struct LatestCall {
    id: i64,
    pub tool: String,
    pub recorded_at: String,
}

impl LatestCall {
    /// The line the Running Agents page shows: the tool and its recorded timestamp.
    #[must_use]
    pub(crate) fn display(&self) -> String {
        format!("{} at {}", self.tool, self.recorded_at)
    }
}

/// One active job as the running list shows it: the record's own row, the conversations it names,
/// and the latest tool call recorded for them.
#[derive(Debug, Clone)]
pub(crate) struct ActiveJob {
    pub row: JobRow,
    /// The conversation the round reports to, a record's answering conversation pointer, plus
    /// every one its roster names.
    pub conversations: Vec<String>,
    /// The latest recorded tool call, when the record names a conversation with one.
    pub latest: Option<LatestCall>,
    /// What the record stands for, in words — set where the record was chosen, so no caller
    /// re-derives it from `jobs.kind`.
    pub label: &'static str,
}

impl ActiveJob {
    /// Whether a live agent *is* this record rather than a participant of it: a `turn` dispatch runs
    /// in the conversation its pointer names, which the listing already shows as that agent. A
    /// round's analysts and a chain's steps are participants — the record keeps its own row, since
    /// its id is how `stop` and `result` reach it.
    pub(crate) fn is_live_agent(&self, live: &HashSet<String>) -> bool {
        self.row.kind == TURN_KIND && self.conversations.iter().any(|id| live.contains(id))
    }
}

/// The label a stored dispatched-job kind reads as, in words a reader understands; `None` for the
/// kinds that are not a dispatch — maintenance and a ticket stage. The one place the stored kind is
/// spelled for a reader, so `list`, `stop` and `result` cannot disagree about what is a dispatch.
#[must_use]
pub(crate) fn dispatch_label(kind: &str) -> Option<&'static str> {
    match kind {
        TURN_KIND => Some("dispatched message"),
        CHAIN_KIND => Some("chain"),
        ANALYZE_KIND => Some("quick research round"),
        RESEARCH_KIND => Some("deep research round"),
        RESEARCH_CLEANUP_KIND => Some("cleanup pass"),
        _ => None,
    }
}

/// Whether a stored kind is one a dispatch record stands for.
#[must_use]
pub(crate) fn is_dispatch_kind(kind: &str) -> bool {
    dispatch_label(kind).is_some()
}

/// Every dispatched job that can still move, each with the conversations it names and its latest
/// recorded action. One logs read covers them all, whatever the length of the list: the page polls
/// it every second.
pub(crate) async fn active_jobs() -> Result<Vec<ActiveJob>> {
    let conn = &crate::session::store().conn;
    let rows = list_active_jobs(conn).await?;
    let ids: Vec<String> = rows.iter().map(|job| job.id.clone()).collect();
    let mut rosters = rosters_of(conn, &ids).await?;
    let mut jobs: Vec<ActiveJob> = rows
        .into_iter()
        .filter_map(|row| {
            let label = dispatch_label(&row.kind)?;
            let conversations = conversations(&row, rosters.remove(&row.id).unwrap_or_default());
            Some(ActiveJob {
                row,
                conversations,
                latest: None,
                label,
            })
        })
        .collect();
    let conversations: Vec<String> = jobs
        .iter()
        .flat_map(|job| job.conversations.iter().cloned())
        .collect();
    let latest = latest_calls(&conversations).await;
    for job in &mut jobs {
        job.latest = job
            .conversations
            .iter()
            .filter_map(|id| latest.get(id.as_str()))
            .max_by_key(|call| call.id)
            .cloned();
    }
    Ok(jobs)
}

/// Every conversation a record names: the one a round reports to, a record's answering conversation
/// pointer, and every one its roster carries.
pub(crate) async fn conversations_of(conn: &Connection, job: &JobRow) -> Result<Vec<String>> {
    let roster = list_agents_for_job(conn, &job.id)
        .await?
        .into_iter()
        .map(|row| row.agent_id)
        .collect();
    Ok(conversations(job, roster))
}

/// The conversations one record names, each once: a conversation can be the target, the answering
/// pointer and a roster row. Sorted, so a caller that walks them does so in one stable order.
fn conversations(job: &JobRow, roster: Vec<String>) -> Vec<String> {
    let mut ids: Vec<String> = roster;
    if !job.target_agent_id.is_empty() {
        ids.push(job.target_agent_id.clone());
    }
    if !job.conversation_agent_id.is_empty() {
        ids.push(job.conversation_agent_id.clone());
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

/// The newest tool call recorded for each of `ids`: its log row id, tool name and timestamp. Empty
/// when the logs store cannot be read — a listing is never refused for its least important column.
pub(crate) async fn latest_calls(ids: &[String]) -> HashMap<String, LatestCall> {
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
    let mut newest: HashMap<String, LatestCall> = HashMap::new();
    for row in &rows.rows {
        let (Some(Value::Integer(id)), Some(agent_id)) =
            (row.first(), row.get(1).map(db::format_cell))
        else {
            continue;
        };
        newest.insert(
            agent_id,
            LatestCall {
                id: *id,
                tool: row.get(2).map(db::format_cell).unwrap_or_default(),
                recorded_at: row.get(3).map(db::format_cell).unwrap_or_default(),
            },
        );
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

/// The roster and answering-conversation agent ids of every job that can still move, minus the
/// finished slots: the ids a cut round resumes IN PLACE from.
pub(crate) async fn resumable_roster_agent_ids(conn: &Connection) -> Result<Vec<String>> {
    let rows = conn
        .query(
            &format!(
                "SELECT DISTINCT a.agent_id FROM agents a \
                 WHERE a.job_id IN (SELECT id FROM jobs WHERE {ACTIVE_STATUSES_SQL}) \
                 AND a.status != '{DONE_STATUS}' \
                 UNION \
                 SELECT conversation_agent_id FROM jobs \
                 WHERE {ACTIVE_STATUSES_SQL} AND conversation_agent_id IS NOT NULL"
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
    use crate::shutdown::{force_cancel, shutdown_token};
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
            force_cancel();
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
            "SELECT id, target_agent_id, launch_id, envelope FROM pending_jobs \
             ORDER BY created_at",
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

/// Delete a consumed result row and, when it is a report on a pending worker launch, the launch
/// record it replaced.
pub(crate) async fn settle_delivered_result(id: &str) -> Result<()> {
    delete_delivered_result(&crate::session::store().conn, id).await
}

async fn delete_delivered_result(conn: &Connection, id: &str) -> Result<()> {
    let tx = conn.begin_tx().await?;
    let report = report_of(id);
    if let Some(record) = report {
        let rows = tx
            .query(
                "SELECT launch_id FROM pending_jobs WHERE id = ?1",
                params![record],
            )
            .await?;
        let launch_id = rows
            .first()
            .map(|row| row.get::<Option<String>>(0))
            .transpose()?
            .flatten();
        let is_worker_launch = match launch_id {
            Some(launch_id) => crate::launch_record::get_tx(&tx, &launch_id)
                .await?
                .is_some_and(|launch| launch.role == Role::Worker),
            None => false,
        };
        if is_worker_launch {
            tx.execute("DELETE FROM pending_jobs WHERE id = ?1", params![record])
                .await?;
        }
    }
    tx.execute("DELETE FROM pending_jobs WHERE id = ?1", params![id])
        .await?;
    tx.commit().await?;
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
    let mut dropped = Vec::new();
    for row in tx
        .query(
            "SELECT id, launch_id, pinned_launch_id, envelope FROM pending_jobs \
             WHERE target_agent_id = ?1 \
                OR launch_id IN (SELECT id FROM launches WHERE agent_id = ?1)",
            params![target_agent_id],
        )
        .await
        .context("list pending jobs for agent")?
    {
        let id: String = row.get(0)?;
        let launch_id: Option<String> = row.get(1)?;
        let envelope: String = row.get(3)?;
        let launch = match launch_id {
            Some(launch_id) => crate::launch_record::get_tx(&tx, &launch_id).await?,
            None => None,
        };
        dropped.push((id, envelope, launch));
    }
    let deleted = tx
        .execute(
            "DELETE FROM pending_jobs WHERE target_agent_id = ?1 \
             OR launch_id IN (SELECT id FROM launches WHERE agent_id = ?1)",
            params![target_agent_id],
        )
        .await
        .context("delete pending jobs for agent")?;
    tx.commit().await?;
    // After the delete: a crash in between leaves no row, and the boot sweep fails the record.
    for (id, envelope, launch) in &dropped {
        // A chain step's record is the chain's own, so dropping the step ends the chain.
        if let Err(e) = serde_json::from_str::<AgentJob>(envelope) {
            warn!(
                pending_job = %id,
                error = %e,
                "Dropped an unreadable pending envelope — settling its record",
            );
            settle_dropped(Some(id), DROPPED_BY_STOPPED_LAUNCH).await;
            continue;
        }
        match launch.as_ref().and_then(|l| l.chain.as_deref()).cloned() {
            Some(chain) => {
                crate::tools::chain::fail(&chain, DROPPED_BY_STOPPED_LAUNCH).await;
            }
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
    /// A cleanup agent interrupted by a crash; the row id == the run id holds the folder until
    /// done.
    ResearchCleanup {
        job_id: String,
        workspace_name: String,
    },
}

/// Dedup check: the pending envelope's own message landed in its target session. The binding is
/// the envelope row id recorded on the message — never content or arrival time, so two identical
/// dispatches stay two launches.
async fn pending_already_appended_for(
    conn: &Connection,
    row: &PendingJobRow,
    target: &str,
) -> bool {
    if row.id.is_empty() {
        return false;
    }
    match conn
        .query(
            "SELECT 1 FROM sessions \
             WHERE agent_id = ?1 AND role = 'user' AND pending_job_id = ?2 LIMIT 1",
            params![target, row.id.clone()],
        )
        .await
    {
        Ok(rows) => !rows.is_empty(),
        Err(e) => {
            warn!(
                pending_job = %row.id,
                error = %e,
                "Failed to check whether a pending envelope is already appended — routing it",
            );
            false
        }
    }
}

/// Whether the queued result `id` is already in `target`'s conversation: its message carries the
/// result row's pending-envelope identity.
pub(crate) async fn queued_result_appended(target: &str, id: &str) -> bool {
    match crate::session::store()
        .conn
        .query(
            "SELECT 1 FROM sessions \
             WHERE agent_id = ?1 AND role = 'user' AND pending_job_id = ?2 LIMIT 1",
            params![target, id],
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
/// (at-least-once), before anything that could purge. Dedup is by the message's pending-envelope
/// binding, never by content or arrival time. A chain step's envelope whose message already landed
/// is kept: it is the conversation's derived chain record until the step settles.
///
/// A paused workspace's envelopes are kept, never delivered: resuming the workspace answers them,
/// and `only_workspace` delivers a freeze-cut message again rather than deduping it.
async fn replay_pending_jobs(conn: &Connection, only_workspace: Option<&str>) -> Result<usize> {
    let rows = list_pending_jobs(conn).await?;
    replay_pending_jobs_inner(conn, rows, only_workspace).await
}

/// Whether a job's workspace resolves to `scope`'s pause name.
fn in_workspace_scope(managed: &[crate::Workspace], workspace_name: &str, scope: &str) -> bool {
    crate::launch::pause_name_in(
        managed,
        workspace_name,
        std::path::Path::new(workspace_name),
    ) == scope
}

/// Test-only scope narrowing: run boot replay over one workspace's rows without its freeze-replay
/// re-delivery meaning.
#[cfg(test)]
async fn replay_pending_jobs_scoped(conn: &Connection, workspace: &str) -> Result<usize> {
    let managed = crate::launch::managed_workspaces().await?;
    let scope = crate::launch::pause_name_in(&managed, workspace, std::path::Path::new(workspace));
    let rows = list_pending_jobs(conn)
        .await?
        .into_iter()
        .filter(|row| {
            serde_json::from_str::<AgentJob>(&row.envelope).map_or(true, |job| {
                in_workspace_scope(&managed, &job.workspace_name, &scope)
            })
        })
        .collect();
    replay_pending_jobs_inner(conn, rows, None).await
}

/// Whether the pending envelope `id` is a mid-turn note: it joins a running turn but owns none of
/// that turn's answer or delivery.
fn pending_is_note(kinds: &HashMap<String, MessageKind>, id: &str) -> bool {
    kinds
        .get(id)
        .is_some_and(|kind| *kind == MessageKind::AgentNote)
}

/// Whether a turn binding is a note: its persisted note mark (or note frame for a legacy row), or
/// its pending envelope's kind for rows written before the mark existed.
fn turn_entry_is_note(
    kinds: &HashMap<String, MessageKind>,
    entry: &crate::session::TurnEnvelope,
) -> bool {
    entry.note || pending_is_note(kinds, &entry.id)
}

/// What one of a turn's envelope bindings is for answer ownership.
#[derive(Clone, Copy)]
pub(crate) enum EnvelopeRole {
    /// A mid-turn note: owns the turn only when nothing else does.
    Note,
    /// A non-note pending envelope that owns the turn's answer.
    Owner,
    /// A non-note binding that owns nothing and does not block a note (a reclaimed envelope in
    /// boot replay).
    Passive,
    /// A stage round marker (`round_job_id`) or a launch that absorbs nothing (a contract launch):
    /// blocks the note fallback and never owns the answer.
    Blocker,
}

/// Classify one turn binding for answer ownership. `kinds` holds the live pending envelopes'
/// kinds and `launch_contracts` each live launch envelope's contract flag. A pending binding whose
/// envelope is gone is `Passive` in boot replay; `reclaimed_owns` keeps it an `Owner` in recovery,
/// where its id remains the turn's settlement and report identity.
pub(crate) fn envelope_role(
    kinds: &HashMap<String, MessageKind>,
    launch_contracts: &HashMap<String, bool>,
    entry: &crate::session::TurnEnvelope,
    reclaimed_owns: bool,
) -> EnvelopeRole {
    if turn_entry_is_note(kinds, entry) {
        EnvelopeRole::Note
    } else if !entry.pending || launch_contracts.get(&entry.id).copied().unwrap_or(false) {
        EnvelopeRole::Blocker
    } else if !kinds.contains_key(&entry.id) {
        if reclaimed_owns {
            EnvelopeRole::Owner
        } else {
            EnvelopeRole::Passive
        }
    } else {
        EnvelopeRole::Owner
    }
}

/// The envelope that owns a turn's answer: the last non-note owner; when the turn has no owner
/// and no blocker, the last note. A reclaimed normal envelope never blocks the note fallback.
pub(crate) fn owning_envelope<'a>(
    entries: impl Iterator<Item = (&'a str, EnvelopeRole)>,
) -> Option<&'a str> {
    let mut owner = None;
    let mut last_note = None;
    let mut blocked = false;
    for (id, role) in entries {
        match role {
            EnvelopeRole::Note => last_note = Some(id),
            EnvelopeRole::Owner => owner = Some(id),
            EnvelopeRole::Blocker => blocked = true,
            EnvelopeRole::Passive => {}
        }
    }
    if owner.is_some() || blocked {
        owner
    } else {
        last_note
    }
}

/// The pending envelope that owns a turn's answer, and whether a launch envelope still stands in
/// the turn (a launch delivers its own answer). A stage round marker or a contract launch is a
/// blocker that never owns the answer itself.
fn turn_owner(
    kinds: &HashMap<String, MessageKind>,
    launch_contracts: &HashMap<String, bool>,
    envelopes: &[crate::session::TurnEnvelope],
) -> (Option<String>, bool) {
    let has_launch = envelopes.iter().any(|entry| {
        entry.pending
            && !turn_entry_is_note(kinds, entry)
            && launch_contracts.contains_key(entry.id.as_str())
    });
    let owner = owning_envelope(envelopes.iter().map(|entry| {
        (
            entry.id.as_str(),
            envelope_role(kinds, launch_contracts, entry, false),
        )
    }))
    .map(str::to_string);
    (owner, has_launch)
}

/// Attach a pending mid-turn note to the interrupted unanswered turn it belongs to instead of
/// routing it as a standalone job: its message joins that turn and the resumed owning envelope
/// delivers and settles the turn's answer. Returns whether the note was attached.
async fn attach_pending_note(
    conn: &Connection,
    target: &str,
    note_id: &str,
    job: &AgentJob,
    kinds: &HashMap<String, MessageKind>,
    launch_contracts: &HashMap<String, bool>,
) -> bool {
    let Ok((Some(turn_id), envelopes)) =
        crate::session::newest_turn_pending_ids(conn, target).await
    else {
        return false;
    };
    let owner = owning_envelope(envelopes.iter().map(|entry| {
        (
            entry.id.as_str(),
            envelope_role(kinds, launch_contracts, entry, false),
        )
    }))
    .map(str::to_string);
    let stage_marker = envelopes
        .iter()
        .find(|entry| !turn_entry_is_note(kinds, entry) && !entry.pending)
        .map(|entry| entry.id.clone());
    let Some(answer_target) = owner.as_deref().or(stage_marker.as_deref()) else {
        return false;
    };
    if !matches!(
        crate::session::store()
            .completed_answer_for(target, answer_target)
            .await,
        Ok(None)
    ) {
        return false;
    }
    let content = crate::agent::message_router::incoming_content(job).await;
    if let Err(e) = crate::session::store()
        .append_note_to_turn(target, &turn_id, note_id, &content)
        .await
    {
        warn!(
            pending_job = %note_id,
            agent_id = target,
            error = %e,
            "Failed to attach a pending note to its interrupted turn — routing it"
        );
        return false;
    }
    if let Err(e) = delete_pending_job(conn, note_id).await {
        warn!(
            pending_job = %note_id,
            error = %e,
            "Attached a note to its interrupted turn but could not delete its envelope"
        );
    }
    debug!(
        pending_job = %note_id,
        owner = %answer_target,
        "Pending mid-turn note attached to its interrupted turn"
    );
    true
}

/// Re-drive an unanswered message when an unpause replay reaches it; a second answer is better
/// than none. `false` on boot replay or when routing failed, so the envelope stays for recovery.
fn redrive_on_unpause(target: &str, job: AgentJob, only_workspace: Option<&str>) -> bool {
    if only_workspace.is_none() {
        return false;
    }
    crate::agent::message_router::route(target, job)
}

/// Handle one launch reconciliation's outcome during replay: `true` when an unpause re-drove the
/// launch, `false` when it was settled or kept for a later recovery.
fn replay_launch_reconcile(
    reconcile: LaunchReconcile,
    target: &str,
    job: AgentJob,
    only_workspace: Option<&str>,
    row_id: &str,
) -> bool {
    match reconcile {
        LaunchReconcile::Settled => {
            debug!(pending_job = %row_id, "Launch already settled");
            false
        }
        LaunchReconcile::Kept => {
            debug!(pending_job = %row_id, "Launch kept for a later reconciliation");
            false
        }
        LaunchReconcile::Unanswered => {
            if redrive_on_unpause(target, job, only_workspace) {
                true
            } else {
                debug!(pending_job = %row_id, "Unanswered launch kept for recovery");
                false
            }
        }
    }
}

/// Reconcile a pending launch envelope whose message already reached the session.
async fn reconcile_appended_launch(
    conn: &Connection,
    row: &PendingJobRow,
    target: &str,
    mut job: AgentJob,
    launch: &crate::Launch,
    only_workspace: Option<&str>,
) -> bool {
    let reconcile = if is_stage_worker_dispatch_launch(launch) {
        Some(reconcile_stage_worker_launch(conn, &row.id, launch).await)
    } else if let Some(chain) = launch.chain.as_deref() {
        // A step whose turn answered before the stop advances the chain from its persisted
        // answer; otherwise the envelope stays the chain's derived mark.
        Some(reconcile_answered_chain_step(target, &row.id, chain).await)
    } else if matches!(launch.role, Role::Worker | Role::Custom) {
        Some(reconcile_answered_launch(conn, target, &row.id, launch).await)
    } else {
        None
    };
    if let Some(reconcile) = reconcile {
        return replay_launch_reconcile(reconcile, target, job, only_workspace, &row.id);
    }
    // Other launch roles (Manager, Assistant): the answer goes to the envelope's own
    // destination; while unanswered the envelope stays for recovery with its launch.
    match crate::session::store()
        .completed_answer_for(target, &row.id)
        .await
    {
        Ok(Some(answer)) => {
            let answer = recovered_answer_with_schema(launch, target, answer).await;
            settle_record_answered(&row.id, Outcome::Done, Some(&answer)).await;
            if launch.suppressed {
                finish_deduped_pending(conn, &row.id).await;
                return false;
            }
            let kept = crate::agent::message_router::deliver_recovered_answer(
                &mut job,
                target,
                Some(launch),
                &answer,
            )
            .await;
            if kept.iter().any(|id| id == &row.id) {
                debug!(
                    pending_job = %row.id,
                    "Recovered launch answer kept for a later delivery retry"
                );
                return false;
            }
        }
        Ok(None) => {
            if crate::session::store().get_sleep_ended(target).await {
                let _ = settle_sleep_ended_pending(conn, &row.id).await;
                return false;
            }
            if redrive_on_unpause(target, job, only_workspace) {
                return true;
            }
            debug!(
                pending_job = %row.id,
                "Launch unanswered — keeping envelope for recovery"
            );
            return false;
        }
        Err(e) => {
            warn!(
                pending_job = %row.id,
                error = %e,
                "Failed to read a recovered launch's answer — keeping envelope"
            );
            return false;
        }
    }
    finish_deduped_pending(conn, &row.id).await;
    false
}

/// Reconcile a non-launch pending message or note whose message already reached the session.
async fn reconcile_appended_message(
    conn: &Connection,
    row: &PendingJobRow,
    target: &str,
    mut job: AgentJob,
    kinds: &HashMap<String, MessageKind>,
    launch_contracts: &HashMap<String, bool>,
    only_workspace: Option<&str>,
) -> bool {
    let envelopes = match crate::session::store()
        .turn_envelopes(target, &row.id)
        .await
    {
        Ok(envelopes) => envelopes,
        Err(e) => {
            warn!(
                pending_job = %row.id,
                error = %e,
                "Failed to read a recovered message's turn bindings — keeping envelope"
            );
            return false;
        }
    };
    let stage_turn = envelopes.iter().any(|entry| !entry.pending);
    let mut turn_ids = Vec::new();
    for entry in &envelopes {
        if entry.pending && !turn_ids.contains(&entry.id) {
            turn_ids.push(entry.id.clone());
        }
    }
    if turn_ids.is_empty() {
        turn_ids.push(row.id.clone());
    }
    // A non-launch envelope: the answer belongs to the turn's owning envelope and is delivered
    // once; an unanswered turn is re-driven on unpause or left to the session's own recovery.
    match crate::session::store()
        .completed_answer_for(target, &row.id)
        .await
    {
        Ok(Some(answer)) => {
            let (owner, has_launch) = turn_owner(kinds, launch_contracts, &envelopes);
            if owner.as_deref() == Some(row.id.as_str()) && !has_launch {
                for id in &turn_ids {
                    settle_record_answered(id, Outcome::Done, Some(&answer)).await;
                }
                let kept = crate::agent::message_router::deliver_recovered_answer(
                    &mut job, target, None, &answer,
                )
                .await;
                if kept.iter().any(|id| id == &row.id) {
                    debug!(
                        pending_job = %row.id,
                        "Recovered turn answer kept for a later delivery retry"
                    );
                    return false;
                }
                for id in &turn_ids {
                    if let Err(e) = delete_pending_job(conn, id).await {
                        warn!(
                            pending_job = %id,
                            error = %e,
                            "Failed to delete a settled turn's pending job"
                        );
                    }
                }
                return false;
            }
            settle_record_answered(&row.id, Outcome::Done, Some(&answer)).await;
        }
        Ok(None) => {
            if stage_turn {
                // The message is already in a stage turn; the pipeline re-drive resumes it.
                finish_deduped_pending(conn, &row.id).await;
                return false;
            }
            if crate::session::store().get_sleep_ended(target).await {
                let _ = settle_sleep_ended_pending(conn, &row.id).await;
                return false;
            }
            if only_workspace.is_some() {
                // A freeze cut this turn mid-flight: the message landed, no answer came. Deliver
                // it again — a second answer is better than none.
                if redrive_on_unpause(target, job, only_workspace) {
                    return true;
                }
                debug!(
                    pending_job = %row.id,
                    "Frozen message kept for a later recovery"
                );
                return false;
            }
        }
        Err(e) => {
            warn!(
                pending_job = %row.id,
                error = %e,
                "Failed to read a recovered message's answer — keeping envelope"
            );
            return false;
        }
    }
    finish_deduped_pending(conn, &row.id).await;
    false
}

/// Reclaim an already-appended pending envelope after its answer was delivered (or none is due).
async fn finish_deduped_pending(conn: &Connection, row_id: &str) {
    debug!(pending_job = %row_id, "Pending job already appended — skipping");
    if let Err(e) = delete_pending_job(conn, row_id).await {
        warn!(pending_job = %row_id, error = %e, "Failed to delete deduped pending job");
    }
}

#[expect(clippy::too_many_lines)] // the boot replay's ordered dedup, pause, pinning and queue steps
async fn replay_pending_jobs_inner(
    conn: &Connection,
    rows: Vec<PendingJobRow>,
    only_workspace: Option<&str>,
) -> Result<usize> {
    let managed = crate::launch::managed_workspaces().await;
    let mut kinds: HashMap<String, MessageKind> = HashMap::with_capacity(rows.len());
    let mut launch_contracts: HashMap<String, bool> = HashMap::new();
    let mut envelopes: Vec<(PendingJobRow, AgentJob, Option<crate::Launch>)> =
        Vec::with_capacity(rows.len());
    for row in rows {
        let job = match serde_json::from_str::<AgentJob>(&row.envelope) {
            Ok(job) => job,
            Err(e) => {
                warn!(
                    pending_job = %row.id,
                    error = %e,
                    "Skipping an unreadable pending job during boot replay",
                );
                if row.launch_id.is_some() {
                    launch_contracts.insert(row.id.clone(), false);
                }
                continue;
            }
        };
        kinds.insert(row.id.clone(), job.kind);
        let launch = match row.launch_id.as_deref() {
            Some(launch_id) => match crate::launch_record::get(conn, launch_id).await {
                Ok(Some(launch)) => Some(launch),
                Ok(None) => {
                    warn!(
                        pending_job = %row.id,
                        launch = %launch_id,
                        "Skipping a pending job whose launch record is missing",
                    );
                    launch_contracts.insert(row.id.clone(), false);
                    continue;
                }
                Err(e) => {
                    warn!(
                        pending_job = %row.id,
                        launch = %launch_id,
                        error = %e,
                        "Skipping a pending job whose launch record could not be read",
                    );
                    launch_contracts.insert(row.id.clone(), false);
                    continue;
                }
            },
            None => None,
        };
        if row.launch_id.is_some() {
            launch_contracts.insert(
                row.id.clone(),
                crate::agent::message_router::is_contract_launch(launch.as_ref(), job.launch_own),
            );
        }
        envelopes.push((row, job, launch));
    }
    let mut replayed = 0usize;
    for (row, mut job, launch) in envelopes {
        job.pending_job_id = Some(row.id.clone());
        let target = launch.as_ref().map_or_else(
            || row.target_agent_id.clone(),
            |launch| launch.agent_id.clone(),
        );
        if let Some(workspace) = only_workspace {
            let list = match &managed {
                Ok(list) => list,
                Err(e) => {
                    warn!(
                        pending_job = %row.id,
                        workspace = %job.workspace_name,
                        error = %e,
                        "Pending job kept — its workspace scope could not be read",
                    );
                    continue;
                }
            };
            if !in_workspace_scope(list, &job.workspace_name, workspace) {
                continue;
            }
        }
        // Crash-window cleanup dispatch: an undelivered research-completion envelope whose run has
        // NO `research_cleanup` row means the daemon died before dispatching it. Create the durable
        // row NOW (dedup marker); the boot-scan arm is the SOLE dispatcher.
        // RUN-FOLDER EXISTENCE classifies the window: present → cleanup never ran, gone → it
        // COMPLETED before.
        if job.kind == MessageKind::ResearchResult
            && !crate::research_cleanup::research_cleanup_row_exists(conn, &row.id)
                .await
                .unwrap_or(true)
        {
            crate::research_cleanup::dispatch_cleanup_for_pending_envelope(&row.id, &job, &target)
                .await;
        }
        if is_awaited_result(&job, &target) {
            settle_awaited_result(conn, &row, &target).await;
            continue;
        }
        // Kept unless the workspace is proven running: a pause that cannot be read is no reason to
        // deliver blind.
        let paused = match &managed {
            Ok(list) => crate::launch::paused_in(list, &job.workspace_name),
            Err(e) => {
                warn!(
                    pending_job = %row.id,
                    workspace = %job.workspace_name,
                    error = %e,
                    "Pending job kept — its workspace pause could not be read",
                );
                continue;
            }
        };
        if paused {
            debug!(
                pending_job = %row.id,
                workspace = %job.workspace_name,
                "Pending job kept — the workspace is frozen",
            );
            continue;
        }
        if pending_already_appended_for(conn, &row, &target).await {
            let redriven = if let Some(launch) = launch.as_ref() {
                reconcile_appended_launch(conn, &row, &target, job, launch, only_workspace).await
            } else {
                reconcile_appended_message(
                    conn,
                    &row,
                    &target,
                    job,
                    &kinds,
                    &launch_contracts,
                    only_workspace,
                )
                .await
            };
            if redriven {
                replayed += 1;
            }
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
            settle_dropped(Some(&row.id), "the handover names no user it could run as").await;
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
        // A pending mid-turn note joins the interrupted turn it belongs to instead of running as a
        // standalone job that would own the owning envelope's answer.
        if job.kind == MessageKind::AgentNote
            && attach_pending_note(conn, &target, &row.id, &job, &kinds, &launch_contracts).await
        {
            continue;
        }
        // No bound message exists for this envelope, so route the full content.
        crate::agent::message_router::route(&target, job);
        replayed += 1;
    }
    Ok(replayed)
}

/// How a kept launch reconciled against its branch or chain: settled, still unanswered, or kept for
/// a later retry (read/persistence failure).
#[derive(Clone, Copy)]
pub(crate) enum LaunchReconcile {
    Settled,
    Unanswered,
    Kept,
}

/// A recovered worker launch's persisted answer.
pub(crate) enum RecoveredAnswer {
    Completed(String),
    Missing,
    Unreadable,
}

/// The persisted final answer of a recovered worker branch's launch `record`; a read fault is
/// logged and kept apart from a launch that has not answered.
pub(crate) async fn recovered_worker_answer(branch: &str, record: &str) -> RecoveredAnswer {
    match crate::session::store()
        .completed_answer_for(branch, record)
        .await
    {
        Ok(Some(answer)) => RecoveredAnswer::Completed(answer),
        Ok(None) => RecoveredAnswer::Missing,
        Err(e) => {
            warn!(
                pending_job = %record,
                branch = %branch,
                error = %e,
                "Failed to read a recovered worker launch's answer",
            );
            RecoveredAnswer::Unreadable
        }
    }
}

/// Whether the record `record_id` already settled as failed: its failure notice is owed even when
/// no answer will ever come. A read error proves nothing, so the caller keeps the envelope.
async fn record_failed(conn: &Connection, record_id: &str) -> Result<bool> {
    Ok(job_row(conn, record_id)
        .await?
        .is_some_and(|row| row.status == Outcome::Failed.as_str()))
}

/// The answer a recovered non-chain launch delivers: its schema's JSON when the launch asked for
/// one, else the persisted answer unchanged — matching the live `answer_to_deliver` path.
async fn recovered_answer_with_schema(
    launch: &crate::Launch,
    target: &str,
    answer: String,
) -> String {
    crate::extract::answer_as_json(
        launch.extract.as_ref(),
        &crate::extract::StepContext {
            role: launch.role,
            usage_role: launch.custom_role_name(),
            usage_user: (launch.role == crate::Role::Assistant)
                .then_some(launch.user_name.as_str()),
            workspace: &launch.workspace_name,
            conversation: Some(target),
            parent: None,
        },
        &answer,
    )
    .await
}

/// A pending turn ended by `sleep`: settle its record as no-answer and reclaim its envelope.
async fn settle_sleep_ended_pending(conn: &Connection, record_id: &str) -> LaunchReconcile {
    settle_record_answered(record_id, Outcome::Empty, None).await;
    delete_reconciled_launch(conn, record_id).await
}

/// A kept stage-worker launch whose branch finalized before the report row was written: build the
/// report from the persisted answer and settle the launch, so a waiting stage never hangs on work
/// that already finished. An empty answer settles `done_no_answer` without a report; an
/// unrecoverable branch or a failed record whose notice was never delivered reports a failure. A
/// read or persistence failure keeps the launch for the recovery scan to retry.
async fn reconcile_stage_worker_launch(
    conn: &Connection,
    record_id: &str,
    launch: &crate::Launch,
) -> LaunchReconcile {
    let report = report_id(record_id);
    if row_answers(
        QUEUED_ENVELOPE_QUESTION,
        QUEUED_ENVELOPE_SQL,
        params![report.as_str()],
    )
    .await
    .unwrap_or(false)
    {
        return delete_reconciled_launch(conn, record_id).await;
    }
    let failure = || crate::agent::message_router::worker_failure_text();
    let answer = match recovered_worker_answer(&launch.agent_id, record_id).await {
        RecoveredAnswer::Completed(raw) => {
            let answer = recovered_answer_with_schema(launch, &launch.agent_id, raw).await;
            if launch.suppressed || answer.trim().is_empty() {
                settle_record_answered(record_id, Outcome::Done, Some(&answer)).await;
                return delete_reconciled_launch(conn, record_id).await;
            }
            answer
        }
        RecoveredAnswer::Missing => match crate::session::store()
            .session_exists(&launch.agent_id)
            .await
        {
            Ok(true) => match record_failed(conn, record_id).await {
                Ok(true) => failure(),
                Ok(false) => return LaunchReconcile::Unanswered,
                Err(e) => {
                    warn!(
                        pending_job = %record_id,
                        error = %e,
                        "Failed to read a stage worker's record — keeping its launch record",
                    );
                    return LaunchReconcile::Kept;
                }
            },
            Ok(false) => {
                warn!(
                    pending_job = %record_id,
                    branch = %launch.agent_id,
                    "Stage worker's session is gone — reporting its launch as failed",
                );
                failure()
            }
            Err(e) => {
                warn!(
                    pending_job = %record_id,
                    branch = %launch.agent_id,
                    error = %e,
                    "Failed to read a stage worker's session — keeping its launch record",
                );
                return LaunchReconcile::Kept;
            }
        },
        RecoveredAnswer::Unreadable => return LaunchReconcile::Kept,
    };
    if launch.suppressed {
        return delete_reconciled_launch(conn, record_id).await;
    }
    let Some(folder) = crate::users::resolve_workspace(&launch.workspace_name)
        .await
        .ok()
        .flatten()
        .map(|ws| ws.path)
    else {
        warn!(
            pending_job = %record_id,
            workspace = %launch.workspace_name,
            "Recovered worker branch's workspace is gone — keeping its launch record",
        );
        return LaunchReconcile::Kept;
    };
    match crate::agent::message_router::recover_worker_report(launch, record_id, &folder, &answer)
        .await
    {
        Ok(()) => delete_reconciled_launch(conn, record_id).await,
        Err(e) => {
            warn!(
                pending_job = %record_id,
                error = %e,
                "Failed to queue a recovered worker branch's report — keeping its launch record",
            );
            LaunchReconcile::Kept
        }
    }
}

/// Consume a launch envelope whose recovered report was queued, keeping it on a failed durable
/// write or delete so a later replay retries.
async fn finish_recovered_launch_report(
    conn: &Connection,
    record_id: &str,
    report: anyhow::Result<()>,
    failure: &'static str,
) -> LaunchReconcile {
    match report {
        Ok(()) => delete_reconciled_launch(conn, record_id).await,
        Err(e) => {
            warn!(pending_job = %record_id, error = %e, "{failure}");
            LaunchReconcile::Kept
        }
    }
}

/// Delete a launch envelope whose recovered work needs no further delivery.
async fn delete_reconciled_launch(conn: &Connection, record_id: &str) -> LaunchReconcile {
    match delete_pending_job(conn, record_id).await {
        Ok(()) => LaunchReconcile::Settled,
        Err(e) => {
            warn!(
                pending_job = %record_id,
                error = %e,
                "Failed to delete a reconciled launch envelope"
            );
            LaunchReconcile::Kept
        }
    }
}

/// Reconcile a non-stage branch launch whose turn already answered before the stop: queue its
/// report from the persisted answer (never re-running the turn), then reclaim the launch envelope.
/// A failed record whose failure notice was never delivered is delivered here instead.
async fn reconcile_answered_launch(
    conn: &Connection,
    target: &str,
    record_id: &str,
    launch: &crate::Launch,
) -> LaunchReconcile {
    match crate::session::store()
        .completed_answer_for(target, record_id)
        .await
    {
        Ok(Some(raw)) => {
            let answer = recovered_answer_with_schema(launch, target, raw).await;
            settle_record_answered(record_id, Outcome::Done, Some(&answer)).await;
            if launch.suppressed || answer.trim().is_empty() {
                return delete_reconciled_launch(conn, record_id).await;
            }
            let report =
                crate::agent::message_router::recover_launch_report(launch, record_id, &answer)
                    .await;
            finish_recovered_launch_report(
                conn,
                record_id,
                report,
                "Failed to queue a recovered launch's report — keeping its envelope",
            )
            .await
        }
        Ok(None) => match record_failed(conn, record_id).await {
            Ok(true) if launch.suppressed => delete_reconciled_launch(conn, record_id).await,
            Ok(true) if matches!(launch.role, Role::Worker | Role::Custom) => {
                let report =
                    crate::agent::message_router::recover_launch_report(launch, record_id, "")
                        .await;
                finish_recovered_launch_report(
                    conn,
                    record_id,
                    report,
                    "Failed to queue a failed launch's notice — keeping its envelope",
                )
                .await
            }
            Ok(true) => LaunchReconcile::Unanswered,
            Ok(false) => {
                if crate::session::store().get_sleep_ended(target).await {
                    settle_sleep_ended_pending(conn, record_id).await
                } else {
                    LaunchReconcile::Unanswered
                }
            }
            Err(e) => {
                warn!(
                    pending_job = %record_id,
                    error = %e,
                    "Failed to read a recovered launch's record — keeping its envelope"
                );
                LaunchReconcile::Kept
            }
        },
        Err(e) => {
            warn!(
                pending_job = %record_id,
                error = %e,
                "Failed to read a recovered launch's answer — keeping its envelope"
            );
            LaunchReconcile::Kept
        }
    }
}

/// Advance a chain step whose turn answered before the stop from its persisted answer. The chain
/// record's terminal state is owned by [`crate::tools::chain::reconcile_settled`]; a still-running
/// chain settles from the step's own persisted answer.
async fn reconcile_answered_chain_step(
    target: &str,
    record_id: &str,
    chain: &crate::launch::Chain,
) -> LaunchReconcile {
    match crate::tools::chain::reconcile_settled(chain, record_id, Some(target)).await {
        LaunchReconcile::Unanswered => {}
        other => return other,
    }
    match crate::session::store()
        .completed_answer_for(target, record_id)
        .await
    {
        Ok(Some(answer)) => {
            let settled = crate::tools::chain::settle(
                chain,
                Some(target),
                Some(&answer),
                "the step ended without an answer",
            )
            .await;
            if settled {
                LaunchReconcile::Settled
            } else {
                LaunchReconcile::Kept
            }
        }
        Ok(None) => {
            if crate::session::store().get_sleep_ended(target).await {
                let settled = crate::tools::chain::settle(
                    chain,
                    Some(target),
                    None,
                    "the step ended without an answer",
                )
                .await;
                if settled {
                    LaunchReconcile::Settled
                } else {
                    LaunchReconcile::Kept
                }
            } else {
                LaunchReconcile::Unanswered
            }
        }
        Err(e) => {
            warn!(
                pending_job = %record_id,
                error = %e,
                "Failed to read a recovered chain step's answer"
            );
            LaunchReconcile::Kept
        }
    }
}

/// Reconcile every still-kept stage-worker launch of one branch: the periodic retry behind boot
/// replay for launches whose report could not be persisted then.
pub(crate) async fn reconcile_stage_worker_launches(agent_id: &str) -> Result<()> {
    let conn = &crate::session::store().conn;
    for (record_id, launch) in stage_worker_launch_rows(conn, Some(agent_id)).await? {
        let _ = reconcile_stage_worker_launch(conn, &record_id, &launch).await;
    }
    Ok(())
}

/// The boot replay's rule for a waiting session's result: kept while its address holds a session,
/// reclaimed when the session already has it, dropped when the session is gone.
async fn settle_awaited_result(conn: &Connection, row: &PendingJobRow, target: &str) {
    if pending_already_appended_for(conn, row, target).await {
        debug!(pending_job = %row.id, "Queued result already delivered — reclaimed");
        if let Err(e) = delete_delivered_result(conn, &row.id).await {
            warn!(pending_job = %row.id, error = %e, "Failed to reclaim a delivered result");
        }
    } else if !drop_result_if_session_gone(conn, &row.id, target).await {
        debug!(
            pending_job = %row.id,
            target = %target,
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

    // DELETE FROM jobs (CASCADE removes the job's roster rows).
    let deleted = db::with_busy_snapshot_retry(conn, |tx| {
        let purge_ids = purge_ids.clone();
        Box::pin(async move {
            let mut deleted = 0usize;
            for id in &purge_ids {
                delete_job_tx(tx, id).await?;
                deleted += 1;
            }
            Ok(deleted)
        })
    })
    .await?;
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
    /// The row is not this pass's to resume, and why is reported: work a pause deferred, an
    /// unresolvable workspace, an unreadable pause.
    Skip,
    Unknown,
}

/// Whether one active job row is a resume target, checkpointed as it is classified — the one
/// classification the boot scan and a workspace's unpause share.
async fn resumable_of(
    conn: &Connection,
    job: &JobRow,
    managed: Option<&[crate::Workspace]>,
) -> ResumeDecision {
    // The freeze reaches the boot resume: a paused workspace's work waits for the unpause. A scope
    // that cannot be read is no proof the workspace runs.
    let Some(managed) = managed else {
        debug!(
            job = %job.id,
            workspace = %job.workspace_name,
            "workspace scope could not be read — its work waits",
        );
        return ResumeDecision::Skip;
    };
    if crate::launch::paused_in(managed, &job.workspace_name) {
        debug!(
            job = %job.id,
            workspace = %job.workspace_name,
            "workspace paused — its work waits for the unpause",
        );
        return ResumeDecision::Skip;
    }
    match job.kind.as_str() {
        // Resume at the roster/state level; always bump retry_count.
        RESEARCH_KIND | ANALYZE_KIND => {
            if workspace_unresolvable(job).await {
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
        // A cleanup agent: its run id names the folder it cleans, resumed to finish the sweep.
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
    let managed = match crate::launch::managed_workspaces().await {
        Ok(managed) => managed,
        Err(e) => {
            warn!(
                workspace = name,
                error = %e,
                "Jobs kept — their workspace scopes could not be read",
            );
            return Ok(Vec::new());
        }
    };
    let mut resumable = Vec::new();
    for job in list_active_jobs(conn).await? {
        if crate::launch::pause_name_in(
            &managed,
            &job.workspace_name,
            std::path::Path::new(&job.workspace_name),
        ) != name
        {
            continue;
        }
        if crate::stop::is_registered(&job.id) {
            debug!(job = %job.id, "run is live — not re-driven by the resume");
            continue;
        }
        if let ResumeDecision::Resume(stage) = resumable_of(conn, &job, Some(&managed)).await {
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
    let managed = match crate::launch::managed_workspaces().await {
        Ok(managed) => Some(managed),
        Err(e) => {
            warn!(
                error = %e,
                "Workspace scopes could not be read — boot-resumed work waits",
            );
            None
        }
    };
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
            // sweep left for its conversation or the chain's replay reconciliation.
        } else {
            match resumable_of(conn, job, managed.as_deref()).await {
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

    Ok(resumable)
}

/// Deterministic stage-session agent id: `ticket_{ticket_id}_{role}`, where `role` is the stage
/// role token, so a changed assignment starts a fresh session.
#[must_use]
pub(crate) fn stage_session_id(ticket_id: &str, role: &str) -> String {
    crate::address::AgentAddress::ticket(ticket_id.to_owned(), role.to_owned()).id()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::test::{job_row_exists, pending_row_exists};

    /// Seed one stage-dispatched worker launch and its branch metadata.
    async fn seed_stage_worker_launch(
        suffix: &str,
        content: &str,
    ) -> (crate::Workspace, String, String, AgentJob) {
        let conn = &crate::session::store().conn;
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join(format!("worker_launch_{suffix}"))
                .to_string_lossy(),
            &format!("worker_launch_ws_{suffix}"),
        )
        .await;
        let stage_id = crate::address::AgentAddress::ticket(
            format!("launch_stage_{suffix}"),
            Role::Engineer.as_str(),
        )
        .id();
        let branch = crate::address::AgentAddress::worker_branch(format!("launch_{suffix}")).id();
        let launch_id = format!("worker_launch_{suffix}");
        let mut launch = crate::util::test::worker_launch(
            &branch,
            &format!("launch_{suffix}"),
            Some(crate::util::test::stage_asker(&stage_id, &ws.name)),
        );
        launch.id = Some(launch_id.clone());
        launch.workspace_name.clone_from(&ws.name);
        launch.user_name = crate::users::ADMIN_USER_NAME.to_string();
        launch.channel = "gui".to_string();
        let mut job = AgentJob::new(
            content,
            &ws.name,
            crate::users::ADMIN_USER_NAME,
            "gui",
            MessageKind::UserMessage,
            Role::Worker,
        );
        job.launch_id = Some(launch_id.clone());
        job.launch_own = true;
        crate::util::test::save_launch_with_pending(
            &launch,
            &launch_id,
            "",
            &job,
            Some(&launch_id),
        )
        .await;
        crate::util::test::seed_session_metadata(conn, &branch, "worker", &ws.name).await;
        (ws, stage_id, branch, job)
    }

    /// The crash window between the message being appended and the answer leaving: the replay
    /// reclaims the row without re-running it, and dead-session recovery answers the message.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn the_boot_replay_leaves_a_record_whose_message_already_landed_running() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let workspace = format!("appended_ws_{suffix}");
        let job = AgentJob {
            delivered_bindings: Vec::new(),
            legacy_urgent: false,
            content: "do it".to_string(),
            workspace_name: workspace.clone(),
            user_name: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "cli".to_string(),
            kind: MessageKind::UserMessage,
            role: crate::Role::Assistant,
            reply_target: None,
            pending_job_id: None,
            pause_notice_id: None,
            originating_workspace: None,
            launch_id: None,
            launch_own: false,
        };
        let agent_id = crate::agent::message_router::user_message_agent_id(
            crate::users::ADMIN_USER_NAME,
            Role::Assistant,
            &workspace,
        );
        let id = "appended_handover";
        let created_at = db::now();
        conn.execute(
            PENDING_JOB_INSERT_SQL,
            pending_job_params(id, &job, &agent_id, None, &created_at)
                .expect("encode the envelope"),
        )
        .await
        .expect("seed the envelope");
        open_handover_record(id, &job, &agent_id, None)
            .await
            .expect("the handover's record row");
        // The crash window: the message landed, the answer never left.
        crate::util::test::seed_session_row_with_identity(
            conn,
            &agent_id,
            "user",
            "do it",
            Some("turn_appended"),
            Some(id),
        )
        .await;

        replay_pending_jobs_scoped(conn, &workspace)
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
        crate::util::test::seed_session_row_with_identity(
            conn,
            &agent_id,
            "assistant",
            "done",
            Some("turn_appended"),
            None,
        )
        .await;
        settle_interrupted_records().await;
        let (status, _, _) = crate::util::test::record_row(id)
            .await
            .expect("the handover's record stands");
        assert_eq!(status, Outcome::Done.as_str());
    }

    /// A stage-dispatched worker branch's pending launch envelope is the stage's only durable
    /// marker that the worker is out: boot replay keeps it even after its message already landed.
    /// An unanswered plain launch envelope is kept too — recovery resumes the turn with its launch.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn the_boot_replay_keeps_stage_worker_and_plain_launch_envelopes() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("stage_worker_replay")
                .to_string_lossy(),
            &format!("stage_worker_replay_ws_{suffix}"),
        )
        .await;
        let stage_id = crate::address::AgentAddress::ticket(
            format!("replay_{suffix}"),
            Role::Engineer.as_str(),
        )
        .id();
        let stage_branch =
            crate::address::AgentAddress::worker_branch(format!("kept_{suffix}")).id();
        let content = "implement the stage's task".to_string();
        let stage_job = crate::util::test::worker_launch_job(
            &content,
            &ws.name,
            &stage_branch,
            &format!("kept_{suffix}"),
            Some(crate::util::test::stage_asker(&stage_id, &ws.name)),
        )
        .await;
        let kept_id = stage_job
            .launch_id
            .clone()
            .expect("the stage worker carries a launch id");
        crate::util::test::seed_session_metadata(conn, &stage_branch, "worker", &ws.name).await;
        crate::util::test::seed_session_row_with_identity(
            conn,
            &stage_branch,
            "user",
            &content,
            Some("turn_kept"),
            Some(&kept_id),
        )
        .await;

        let plain_branch =
            crate::address::AgentAddress::worker_branch(format!("plain_{suffix}")).id();
        let plain_job = crate::util::test::worker_launch_job(
            "plain launch",
            &ws.name,
            &plain_branch,
            &format!("plain_{suffix}"),
            None,
        )
        .await;
        let plain_id = plain_job
            .launch_id
            .clone()
            .expect("the plain launch carries a launch id");
        crate::util::test::seed_session_row_with_identity(
            conn,
            &plain_branch,
            "user",
            "plain launch",
            Some("turn_plain"),
            Some(&plain_id),
        )
        .await;

        replay_pending_jobs_scoped(conn, &ws.name)
            .await
            .expect("the boot replay runs");

        assert!(
            pending_row_exists(&kept_id).await,
            "a stage-dispatched worker launch stays as the stage's durable marker"
        );
        assert!(
            pending_row_exists(&plain_id).await,
            "an unanswered plain launch stays for recovery, which needs its launch snapshot"
        );

        for id in [&kept_id, &plain_id] {
            conn.execute(
                "DELETE FROM pending_jobs WHERE id = ?1",
                params![id.as_str()],
            )
            .await
            .expect("clean up this test's pending envelopes");
        }
    }

    /// A worker branch that finalized its answer before the report row was written: boot replay
    /// completes the report from the persisted answer and settles the kept launch.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn the_boot_replay_completes_a_finished_worker_branchs_report() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join(format!("worker_report_{suffix}"))
                .to_string_lossy(),
            &format!("worker_report_ws_{suffix}"),
        )
        .await;
        let stage_id = crate::address::AgentAddress::ticket(
            format!("stage_{suffix}"),
            Role::Engineer.as_str(),
        )
        .id();
        let branch = crate::address::AgentAddress::worker_branch(format!("done_{suffix}")).id();
        let content = "finish the task".to_string();
        let launch = crate::util::test::worker_launch_job(
            &content,
            &ws.name,
            &branch,
            &format!("done_{suffix}"),
            Some(crate::util::test::stage_asker(&stage_id, &ws.name)),
        )
        .await;
        let launch_id = launch
            .launch_id
            .clone()
            .expect("the worker launch carries a launch id");
        crate::util::test::seed_session_metadata(conn, &branch, "worker", &ws.name).await;
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "assistant",
            "a previous answer",
            Some("turn_earlier"),
            None,
        )
        .await;
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "user",
            &content,
            Some("turn_launch"),
            Some(&launch_id),
        )
        .await;
        // A later note in the worker session must not hide the launch or its completed answer.
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "user",
            "a later note",
            Some("turn_launch"),
            None,
        )
        .await;

        replay_pending_jobs_scoped(conn, &ws.name)
            .await
            .expect("the boot replay runs");
        let report = report_id(&launch_id);
        assert!(
            pending_row_exists(&launch_id).await,
            "an answer from before the launch does not settle it"
        );
        assert!(
            !pending_row_exists(&report).await,
            "no report is completed from a stale answer"
        );

        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "assistant",
            "the finished answer",
            Some("turn_launch"),
            None,
        )
        .await;
        replay_pending_jobs_scoped(conn, &ws.name)
            .await
            .expect("the second boot replay runs");

        assert!(
            !pending_row_exists(&launch_id).await,
            "the finished worker's launch is settled"
        );
        assert!(
            pending_row_exists(&report).await,
            "the report completed from the persisted answer is queued for the stage"
        );
        let queued = pending_results(&stage_id)
            .await
            .expect("read the stage's queued results");
        assert_eq!(queued.len(), 1, "the stage has one report to consume");
        assert!(
            queued[0].1.contains("the finished answer"),
            "{:?}",
            queued[0].1
        );
        conn.execute(
            "DELETE FROM pending_jobs WHERE id = ?1",
            params![report.as_str()],
        )
        .await
        .expect("clean up the reconciled report");
    }

    /// A launch re-delivered after a freeze keeps its pending-envelope id in a newer turn: boot
    /// reconciliation reads that latest completed turn, never the cut one.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn a_redelivered_launch_settles_from_its_latest_turn() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let (ws, stage_id, branch, _) = seed_stage_worker_launch(&suffix, "task").await;
        let launch_id = format!("worker_launch_{suffix}");
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "user",
            "task",
            Some("turn_cut"),
            Some(&launch_id),
        )
        .await;
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "user",
            "task",
            Some("turn_redelivered"),
            Some(&launch_id),
        )
        .await;
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "assistant",
            "the latest answer",
            Some("turn_redelivered"),
            None,
        )
        .await;

        replay_pending_jobs_scoped(conn, &ws.name)
            .await
            .expect("the boot replay runs");

        assert!(!pending_row_exists(&launch_id).await);
        let report = report_id(&launch_id);
        let queued = pending_results(&stage_id)
            .await
            .expect("read the stage's queued results");
        assert_eq!(queued.len(), 1);
        assert!(queued[0].1.contains("the latest answer"), "{:?}", queued[0]);
        conn.execute(
            "DELETE FROM pending_jobs WHERE id = ?1",
            params![report.as_str()],
        )
        .await
        .expect("clean up the report");
    }

    /// Unpause replay settles an already-answered stage worker launch instead of re-delivering it
    /// and queueing a second report.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn an_unpause_settles_an_answered_stage_worker_launch_without_rerunning_it() {
        crate::util::test::init_management_test_stores().await;
        let _ = crate::agent::message_router::init_global();
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let (ws, stage_id, branch, _) = seed_stage_worker_launch(&suffix, "task").await;
        crate::util::test::seed_session_metadata(conn, &stage_id, "engineer", &ws.name).await;
        let launch_id = format!("worker_launch_{suffix}");
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "user",
            "task",
            Some("turn_unpause"),
            Some(&launch_id),
        )
        .await;
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "assistant",
            "the unpause answer",
            Some("turn_unpause"),
            None,
        )
        .await;
        let mut branch_inbox = crate::agent::message_router::register_agent(&branch);
        crate::workspace::store()
            .set_paused(&ws.name, true)
            .await
            .expect("freeze the workspace");
        assert_eq!(
            replay_pending_for_workspace(&ws.name)
                .await
                .expect("the paused replay"),
            0
        );
        crate::workspace::store()
            .set_paused(&ws.name, false)
            .await
            .expect("resume the workspace");
        assert_eq!(
            replay_pending_for_workspace(&ws.name)
                .await
                .expect("the unpause replay"),
            0,
            "an answered launch is settled, never re-delivered"
        );
        assert!(!pending_row_exists(&launch_id).await);
        assert!(
            branch_inbox.try_recv().is_err(),
            "the worker is not re-run on unpause"
        );
        let report = report_id(&launch_id);
        let queued = pending_results(&stage_id)
            .await
            .expect("read the stage's queued results");
        assert_eq!(queued.len(), 1, "exactly one report is queued");
        assert!(
            queued[0].1.contains("the unpause answer"),
            "{:?}",
            queued[0]
        );
        conn.execute(
            "DELETE FROM pending_jobs WHERE id = ?1",
            params![report.as_str()],
        )
        .await
        .expect("clean up the report");
        crate::agent::message_router::unregister_agent(&branch);
    }

    /// An empty final answer is reported as a failure rather than silent settlement.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn an_empty_worker_answer_settles_done_no_answer_without_a_report() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let (ws, stage_id, branch, job) = seed_stage_worker_launch(&suffix, "task").await;
        let launch_id = format!("worker_launch_{suffix}");
        open_handover_record(&launch_id, &job, &branch, Some(&launch_id))
            .await
            .expect("open the launch's record");
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "user",
            "task",
            Some("turn_empty"),
            Some(&launch_id),
        )
        .await;
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "assistant",
            "",
            Some("turn_empty"),
            None,
        )
        .await;

        replay_pending_jobs_scoped(conn, &ws.name)
            .await
            .expect("the boot replay runs");

        assert!(!pending_row_exists(&launch_id).await);
        let report = report_id(&launch_id);
        assert!(
            !pending_row_exists(&report).await,
            "an empty answer is not turned into a failure notice"
        );
        let queued = pending_results(&stage_id)
            .await
            .expect("read the stage's queued results");
        assert!(
            queued.is_empty(),
            "the stage gets no failure report: {queued:?}"
        );
        let (status, _, stored) = crate::util::test::record_row(&launch_id)
            .await
            .expect("the launch record stands");
        assert_eq!(status, Outcome::Empty.as_str());
        assert_eq!(stored, None);
    }

    /// Abandoning a branch with no pending launches leaves no stale stopped mark behind.
    #[tokio::test]
    async fn abandoning_a_branch_without_launches_leaves_no_stop_mark() {
        crate::util::test::init_management_test_stores().await;
        let branch = crate::address::AgentAddress::worker_branch(format!(
            "no_launch_{}",
            crate::generate_suffix()
        ))
        .id();
        assert!(abandon_stage_worker_launch(&branch).await);
        assert!(
            !crate::session::store().get_launch_stopped(&branch).await,
            "no pending launch means no reason to mark the branch stopped"
        );
    }

    /// A pending envelope is bound only to the message persisted under its row id: identical
    /// content in another row, or without a binding, is never its message.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn a_pending_envelope_matches_only_its_own_message() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let target = format!("pending_own_target_{suffix}");
        let content = "do it";
        let first_id = format!("pending_own_first_{suffix}");
        let second_id = format!("pending_own_second_{suffix}");
        let job = AgentJob::new(
            content.to_string(),
            "pending_own_ws".to_string(),
            crate::users::ADMIN_USER_NAME.to_string(),
            "gui".to_string(),
            MessageKind::UserMessage,
            Role::Assistant,
        );
        let envelope = serde_json::to_string(&job).expect("encode the envelope");
        for id in [&first_id, &second_id] {
            conn.execute(
                PENDING_JOB_INSERT_SQL,
                params![
                    id.as_str(),
                    target.as_str(),
                    Option::<&str>::None,
                    Option::<&str>::None,
                    envelope.as_str(),
                    "2026-01-01T00:00:00Z"
                ],
            )
            .await
            .expect("seed the pending envelope");
        }
        crate::util::test::seed_session_row(conn, &target, "user", content).await;
        let rows = list_pending_jobs(conn).await.expect("list pending jobs");
        let first = rows
            .iter()
            .find(|row| row.id == first_id)
            .expect("the first pending row is listed");
        let second = rows
            .iter()
            .find(|row| row.id == second_id)
            .expect("the second pending row is listed");
        assert!(
            !pending_already_appended_for(conn, first, &target).await,
            "identical content without the envelope's binding is not its message"
        );
        crate::util::test::seed_session_row_with_identity(
            conn,
            &target,
            "user",
            content,
            Some("turn_first"),
            Some(&first_id),
        )
        .await;
        assert!(pending_already_appended_for(conn, first, &target).await);
        assert!(
            !pending_already_appended_for(conn, second, &target).await,
            "a second identical dispatch owns its own message, not the first's"
        );
        for id in [&first_id, &second_id] {
            delete_pending_job(conn, id)
                .await
                .expect("clean up the pending envelope");
        }
    }

    /// A launch's completed answer is found by its turn identity: never an earlier answer, never
    /// a later turn's, and a note written mid-turn does not close the turn.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn a_launchs_completed_answer_is_bounded_to_its_own_turn() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let branch = format!("answer_bound_branch_{suffix}");
        let first = format!("launch_first_{suffix}");
        let second = format!("launch_second_{suffix}");
        let third = format!("launch_third_{suffix}");
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "user",
            "same content",
            Some("turn_first"),
            Some(&first),
        )
        .await;
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "assistant",
            "first answer",
            Some("turn_first"),
            None,
        )
        .await;
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "user",
            "same content",
            Some("turn_second"),
            Some(&second),
        )
        .await;
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "assistant",
            "second answer",
            Some("turn_second"),
            None,
        )
        .await;
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "user",
            "same content",
            Some("turn_third"),
            Some(&third),
        )
        .await;

        let store = crate::session::store();
        assert_eq!(
            store
                .completed_answer_for(&branch, &first)
                .await
                .expect("read the first answer")
                .as_deref(),
            Some("first answer")
        );
        assert_eq!(
            store
                .completed_answer_for(&branch, &second)
                .await
                .expect("read the second answer")
                .as_deref(),
            Some("second answer")
        );
        assert!(
            store
                .completed_answer_for(&branch, &third)
                .await
                .expect("no answer for the pending third turn")
                .is_none(),
            "a later turn does not borrow the previous turn's answer"
        );

        // Two launches batched into one turn share its answer; the mid-turn note does not end it.
        let batched = format!("answer_batch_branch_{suffix}");
        let batch_one = format!("batch_one_{suffix}");
        let batch_two = format!("batch_two_{suffix}");
        crate::util::test::seed_session_row_with_identity(
            conn,
            &batched,
            "user",
            "batch one",
            Some("turn_batch"),
            Some(&batch_one),
        )
        .await;
        crate::util::test::seed_session_row_with_identity(
            conn,
            &batched,
            "user",
            "batch two",
            Some("turn_batch"),
            Some(&batch_two),
        )
        .await;
        crate::util::test::seed_session_row_with_identity(
            conn,
            &batched,
            "user",
            "a note mid-turn",
            Some("turn_batch"),
            None,
        )
        .await;
        crate::util::test::seed_session_row_with_identity(
            conn,
            &batched,
            "assistant",
            "batch answer",
            Some("turn_batch"),
            None,
        )
        .await;
        for launch in [&batch_one, &batch_two] {
            assert_eq!(
                store
                    .completed_answer_for(&batched, launch)
                    .await
                    .expect("read the batched turn's answer")
                    .as_deref(),
                Some("batch answer")
            );
        }
    }

    /// One unreadable pending row is reported and skipped: boot replay continues with the rest and
    /// a stage's scans neither fail nor stall.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn an_unreadable_pending_row_does_not_stop_the_scan() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let bad_id = format!("bad_pending_scan_{suffix}");
        conn.execute(
            PENDING_JOB_INSERT_SQL,
            params![
                bad_id.as_str(),
                "bad_target",
                Option::<&str>::None,
                Option::<&str>::None,
                "{not json",
                "2000-01-01T00:00:00Z"
            ],
        )
        .await
        .expect("seed the unreadable pending envelope");

        let target = format!("ticket_{suffix}_engineer");
        assert_eq!(
            outstanding_dispatches(&target)
                .await
                .expect("the dispatch scan skips the bad row"),
            0
        );
        assert!(
            pending_results(&target)
                .await
                .expect("the result scan skips the bad row")
                .is_empty()
        );

        let workspace = format!("pending_scan_ws_{suffix}");
        let job = AgentJob::new(
            "already landed".to_string(),
            workspace.clone(),
            crate::users::ADMIN_USER_NAME.to_string(),
            "gui".to_string(),
            MessageKind::UserMessage,
            Role::Assistant,
        );
        let plain_target = crate::agent::message_router::user_message_agent_id(
            &job.user_name,
            job.role,
            &job.workspace_name,
        );
        let plain_id = format!("plain_pending_scan_{suffix}");
        conn.execute(
            PENDING_JOB_INSERT_SQL,
            pending_job_params(&plain_id, &job, &plain_target, None, &db::now())
                .expect("encode the plain envelope"),
        )
        .await
        .expect("seed the plain envelope");
        crate::util::test::seed_session_row_with_identity(
            conn,
            &plain_target,
            "user",
            "already landed",
            Some("turn_plain_scan"),
            Some(&plain_id),
        )
        .await;

        replay_pending_jobs_scoped(conn, &workspace)
            .await
            .expect("the boot replay skips the bad row and continues");
        assert!(
            !pending_row_exists(&plain_id).await,
            "the valid pending envelope after the bad row is still replayed"
        );
        delete_pending_job(conn, &bad_id)
            .await
            .expect("clean up the unreadable pending envelope");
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
            delivered_bindings: Vec::new(),
            legacy_urgent: false,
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
            launch_id: None,
            launch_own: false,
        };
        let id = "dropped_handover";
        let envelope = serde_json::to_string(&job).expect("encode the envelope");
        conn.execute(
            PENDING_JOB_INSERT_SQL,
            params![
                id,
                target,
                Option::<&str>::None,
                Option::<&str>::None,
                envelope,
                db::now()
            ],
        )
        .await
        .expect("seed the envelope");
        open_handover_record(id, &job, target, None)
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

    /// A pending envelope for a directory inside a paused managed workspace inherits the pause and
    /// is kept for the resume, not delivered at boot.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn a_pending_envelope_for_a_paused_subdirectory_is_kept() {
        crate::util::test::init_management_test_stores().await;
        let _ = crate::agent::message_router::init_global();
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let dir = tempfile::TempDir::new().unwrap();
        let ws = crate::util::test::create_test_workspace(
            dir.path().to_str().unwrap(),
            &format!("paused_subdir_replay_ws_{suffix}"),
        )
        .await;
        let nested = std::path::Path::new(&ws.path).join("inner");
        std::fs::create_dir_all(&nested).unwrap();
        let nested_path = crate::stored_workspace_path(&nested)
            .to_string_lossy()
            .into_owned();
        crate::workspace::store()
            .set_paused(&ws.name, true)
            .await
            .expect("freeze the workspace");
        let target = format!("paused_subdir_target_{suffix}");
        let mut inbox = crate::agent::message_router::register_agent(&target);
        let job = handover_job(&nested_path);
        let id = format!("paused_subdir_pending_{suffix}");
        conn.execute(
            PENDING_JOB_INSERT_SQL,
            params![
                id.as_str(),
                target.as_str(),
                Option::<&str>::None,
                Option::<&str>::None,
                serde_json::to_string(&job).expect("encode the envelope"),
                db::now()
            ],
        )
        .await
        .expect("seed the envelope");

        replay_pending_jobs_scoped(conn, &ws.path)
            .await
            .expect("the boot replay runs");
        assert!(
            pending_row_exists(&id).await,
            "the paused managed workspace's subdirectory keeps its envelope"
        );
        assert!(
            inbox.try_recv().is_err(),
            "nothing is delivered into a paused managed workspace's subdirectory"
        );

        crate::agent::message_router::unregister_agent(&target);
        conn.execute(
            "DELETE FROM pending_jobs WHERE id = ?1",
            params![id.as_str()],
        )
        .await
        .expect("clean up this test's pending envelope");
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
            let target = crate::agent::message_router::user_message_agent_id(
                &job.user_name,
                job.role,
                &job.workspace_name,
            );
            inboxes.push(crate::agent::message_router::register_agent(&target));
            let id = format!("{name}_kept_handover");
            conn.execute(
                PENDING_JOB_INSERT_SQL,
                pending_job_params(&id, &job, &target, None, &db::now())
                    .expect("serialize the envelope"),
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

    /// A path-recorded pending envelope inside a managed workspace is subject to that workspace's
    /// pause and delivered by its unpause replay.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn an_unpause_delivers_its_path_recorded_subdirectory_envelope() {
        crate::util::test::init_management_test_stores().await;
        let _ = crate::agent::message_router::init_global();
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let dir = tempfile::TempDir::new().unwrap();
        let ws = crate::util::test::create_test_workspace(
            dir.path().to_str().unwrap(),
            &format!("unpause_subdir_ws_{suffix}"),
        )
        .await;
        let nested = std::path::Path::new(&ws.path).join("inner");
        std::fs::create_dir_all(&nested).unwrap();
        let nested_path = crate::stored_workspace_path(&nested)
            .to_string_lossy()
            .into_owned();
        let target = format!("unpause_subdir_target_{suffix}");
        let mut inbox = crate::agent::message_router::register_agent(&target);
        let job = handover_job(&nested_path);
        let id = format!("unpause_subdir_pending_{suffix}");
        conn.execute(
            PENDING_JOB_INSERT_SQL,
            params![
                id.as_str(),
                target.as_str(),
                Option::<&str>::None,
                Option::<&str>::None,
                serde_json::to_string(&job).expect("encode the envelope"),
                db::now()
            ],
        )
        .await
        .expect("seed the envelope");

        crate::workspace::store()
            .set_paused(&ws.name, true)
            .await
            .expect("freeze the workspace");
        assert_eq!(
            replay_pending_for_workspace(&ws.name)
                .await
                .expect("the scoped replay"),
            0,
            "the paused managed workspace keeps its path-recorded envelope"
        );
        crate::workspace::store()
            .set_paused(&ws.name, false)
            .await
            .expect("resume the workspace");
        assert_eq!(
            replay_pending_for_workspace(&ws.name)
                .await
                .expect("the scoped replay"),
            1,
            "the resumed workspace resolves the path back to its managed name"
        );
        assert!(inbox.try_recv().is_ok(), "the message is delivered");

        crate::agent::message_router::unregister_agent(&target);
        conn.execute(
            "DELETE FROM pending_jobs WHERE id = ?1",
            params![id.as_str()],
        )
        .await
        .expect("clean up this test's pending envelope");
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
                    dispatcher: caller,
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
            delivered_bindings: Vec::new(),
            legacy_urgent: false,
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
            launch_id: None,
            launch_own: false,
        }
    }

    async fn answering_conversation(job_id: &str) -> Option<String> {
        crate::session::store()
            .conn
            .query_optional(
                "SELECT conversation_agent_id FROM jobs WHERE id = ?1",
                params![job_id],
                |row| row.get::<Option<String>>(0),
            )
            .await
            .expect("read the record's conversation pointer")
            .flatten()
    }

    async fn record_roster_rows(job_id: &str) -> usize {
        crate::session::store()
            .conn
            .query("SELECT 1 FROM agents WHERE job_id = ?1", params![job_id])
            .await
            .expect("read the record's roster rows")
            .len()
    }

    /// A settled record stores the answer its id names — the bare text a script reads — keeps its
    /// answering conversation pointer, and has no synthetic roster row.
    #[tokio::test]
    #[serial_test::serial(handover_records)]
    async fn a_settled_record_keeps_the_answer_its_id_names() {
        crate::util::test::init_management_test_stores().await;
        let job = handover_job("answer_ws");
        open_handover_record("answered_record", &job, "answered_record_agent", None)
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
            answering_conversation("answered_record").await.as_deref(),
            Some("answered_record_agent"),
            "the record still names the conversation holding its answer"
        );
        assert_eq!(
            record_roster_rows("answered_record").await,
            0,
            "a record has no synthetic roster row"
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
        attach_conversation(&chain.id, "re_armed_agent")
            .await
            .expect("the conversation that answered");
        settle_record_answered(&chain.id, Outcome::Done, Some("the answer")).await;
        let (status, _, answer) = crate::util::test::record_row(&chain.id)
            .await
            .expect("the chain's record stands");
        assert_eq!(status, Outcome::Done.as_str());
        assert_eq!(answer.as_deref(), Some("the answer"));
        assert_eq!(
            answering_conversation(&chain.id).await.as_deref(),
            Some("re_armed_agent"),
            "the record names the conversation that answered"
        );
        assert_eq!(
            record_roster_rows(&chain.id).await,
            0,
            "a record has no synthetic roster row"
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
        assert_eq!(
            job_row(&crate::session::store().conn, &chain.id)
                .await
                .expect("read the row")
                .expect("the row stands")
                .task,
            "draft it",
            "the row projection carries the chain's task"
        );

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
            answering_conversation(&chain.id).await,
            None,
            "a re-issued chain's pointer resets for its new run"
        );
        assert_eq!(
            record_roster_rows(&chain.id).await,
            0,
            "a record never gains a synthetic roster row"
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

    /// Re-issuing a chain clears its previous launch records so the deterministic step ids are
    /// re-inserted with fresh snapshots.
    #[tokio::test]
    #[serial_test::serial(handover_records)]
    async fn a_reissued_chain_clears_its_previous_launch_records() {
        crate::util::test::init_management_test_stores().await;
        let chain = crate::launch::Chain {
            id: format!("reissue_launches_{}", crate::generate_suffix()),
            task: "draft it".to_string(),
            user: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "cli".to_string(),
            workspace: "reissue_ws".to_string(),
            inherited: None,
            current: crate::launch::Step::worker(),
            step: 1,
            next: Vec::new(),
            suppressed: false,
        };
        let step_id = crate::launch::record_id(&chain.id, 1);
        let agent = format!("reissue_agent_{}", crate::generate_suffix());
        let mut old = crate::util::test::launch(Role::Custom, &agent);
        old.id = Some(step_id.clone());
        old.prompt = "old".to_string();
        old.chain = Some(Box::new(chain.clone()));
        let conn = &crate::session::store().conn;
        let tx = conn.begin_tx().await.expect("begin the previous chain run");
        crate::launch_record::save_tx(&tx, &old)
            .await
            .expect("save the previous run's launch");
        let kept_step_id = crate::launch::record_id(&chain.id, 2);
        let mut kept = crate::util::test::launch(
            Role::Custom,
            &format!("reissue_kept_{}", crate::generate_suffix()),
        );
        kept.id = Some(kept_step_id.clone());
        kept.chain = Some(Box::new(chain.clone()));
        crate::launch_record::save_tx(&tx, &kept)
            .await
            .expect("save the previous run's referenced launch");
        let now = db::now();
        tx.execute(
            "INSERT INTO session_metadata (agent_id, last_activity, message_count, launch_id) \
             VALUES (?1, ?2, 0, ?3)",
            params![kept.agent_id.as_str(), now.as_str(), kept_step_id.as_str()],
        )
        .await
        .expect("point a session at the previous run's launch");
        tx.execute(
            "INSERT INTO jobs (id, kind, status, task, workspace_name, user_name, channel, role, \
             retry_count, chain_steps, created_at, updated_at) \
             VALUES (?1, ?2, 'launched', ?3, ?4, ?5, ?6, ?7, 0, 1, ?8, ?8)",
            params![
                chain.id.as_str(),
                CHAIN_KIND,
                chain.task.as_str(),
                chain.workspace.as_str(),
                chain.user.as_str(),
                chain.channel.as_str(),
                Role::Assistant.as_str(),
                now.as_str(),
            ],
        )
        .await
        .expect("open the previous chain run");
        tx.commit().await.expect("commit the previous chain run");

        open_chain_record(&chain).await.expect("re-issue the chain");
        crate::launch_record::purge_orphans(conn).await.unwrap();

        assert!(
            crate::launch_record::get(conn, &step_id)
                .await
                .expect("read the launch")
                .is_none(),
            "the sweep clears the previous run's unreferenced launch"
        );
        assert!(
            crate::launch_record::get(conn, &kept_step_id)
                .await
                .expect("read the launch")
                .is_some(),
            "a previous-run launch still referenced by a session survives the sweep"
        );
        old.prompt = "new".to_string();
        crate::launch_record::save(conn, &old)
            .await
            .expect("save the new run's launch");
        assert_eq!(
            crate::launch_record::get(conn, &step_id)
                .await
                .expect("read the launch")
                .expect("the new launch stands")
                .prompt,
            "new",
            "the deterministic id carries the fresh snapshot"
        );
    }

    /// Stopping an already settled record still writes stopped into its own row, with no roster row
    /// to settle beside it.
    #[tokio::test]
    #[serial_test::serial(handover_records)]
    async fn stopping_a_settled_record_leaves_it_stopped_with_no_roster_row() {
        crate::util::test::init_management_test_stores().await;
        let suffix = crate::generate_suffix();
        let id = format!("stopped_settled_{suffix}");
        let conversation = format!("stopped_settled_conv_{suffix}");
        open_handover_record(&id, &handover_job("stop_ws"), &conversation, None)
            .await
            .expect("the record");
        settle_record_answered(&id, Outcome::Done, Some("the answer")).await;

        stop_record(&id, "its holder stopped it")
            .await
            .expect("stop the settled record");

        let (status, reason, answer) = crate::util::test::record_row(&id)
            .await
            .expect("the record row stands");
        assert_eq!(status, Outcome::Stopped.as_str());
        assert_eq!(reason.as_deref(), Some("its holder stopped it"));
        assert_eq!(answer.as_deref(), Some("the answer"));
        assert_eq!(record_roster_rows(&id).await, 0);
    }

    /// A chain's durable stop moves only a `launched` chain row: a missing or already-settled row is
    /// a no-op, and `chain_stopped` reads the row's status.
    #[tokio::test]
    #[serial_test::serial(handover_records)]
    async fn stopping_a_chain_record_moves_only_a_launched_chain_row() {
        crate::util::test::init_management_test_stores().await;
        let suffix = crate::generate_suffix();
        let chain = crate::launch::Chain {
            id: format!("chain_stop_record_{suffix}"),
            task: "draft it".to_string(),
            user: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "cli".to_string(),
            workspace: "chain_stop_ws".to_string(),
            inherited: None,
            current: crate::launch::Step::worker(),
            step: 1,
            next: Vec::new(),
            suppressed: false,
        };
        assert_eq!(
            chain_stopped(&chain.id).await,
            Some(false),
            "a missing chain row is not stopped"
        );
        stop_chain_record(&chain.id, "the chain was stopped")
            .await
            .expect("stopping a missing chain row is a no-op");

        open_chain_record(&chain).await.expect("the chain's row");
        assert_eq!(
            chain_stopped(&chain.id).await,
            Some(false),
            "a launched chain row is not stopped"
        );
        stop_chain_record(&chain.id, "the chain was stopped")
            .await
            .expect("stop the launched chain row");
        assert_eq!(
            chain_stopped(&chain.id).await,
            Some(true),
            "the chain's row says stopped"
        );
        let (status, reason, _) = crate::util::test::record_row(&chain.id)
            .await
            .expect("the chain's record stands");
        assert_eq!(status, Outcome::Stopped.as_str());
        assert_eq!(reason.as_deref(), Some("the chain was stopped"));

        let settled = format!("chain_stop_settled_{suffix}");
        let settled_chain = crate::launch::Chain {
            id: settled.clone(),
            ..chain.clone()
        };
        open_chain_record(&settled_chain)
            .await
            .expect("the settled chain's row");
        settle_record_answered(&settled, Outcome::Done, Some("the answer")).await;
        stop_chain_record(&settled, "the chain was stopped")
            .await
            .expect("stopping a settled chain row is a no-op");
        let (status, reason, answer) = crate::util::test::record_row(&settled)
            .await
            .expect("the settled chain's record stands");
        assert_eq!(status, Outcome::Done.as_str(), "the settled status stands");
        assert_eq!(reason, None);
        assert_eq!(answer.as_deref(), Some("the answer"));
        assert_eq!(
            chain_stopped(&settled).await,
            Some(false),
            "a settled chain row is not stopped"
        );
    }

    /// The resumable ids include an active record's conversation pointer, exclude a settled
    /// record's, and keep the round-slot rule (finished slots excluded, running ones kept).
    #[tokio::test]
    #[serial_test::serial(handover_records)]
    async fn resumable_ids_carry_active_record_pointers_and_round_slots() {
        crate::util::test::init_management_test_stores().await;
        let suffix = crate::generate_suffix();
        let conn = &crate::session::store().conn;
        let active = format!("resumable_active_{suffix}");
        let active_conversation = format!("resumable_active_conv_{suffix}");
        open_handover_record(
            &active,
            &handover_job("resumable_ws"),
            &active_conversation,
            None,
        )
        .await
        .expect("the active record");
        let settled = format!("resumable_settled_{suffix}");
        let settled_conversation = format!("resumable_settled_conv_{suffix}");
        open_handover_record(
            &settled,
            &handover_job("resumable_ws"),
            &settled_conversation,
            None,
        )
        .await
        .expect("the settled record");
        settle_record(&settled, Outcome::Done, None).await;

        let round = format!("resumable_round_{suffix}");
        let live_slot = format!("resumable_live_slot_{suffix}");
        let done_slot = format!("resumable_done_slot_{suffix}");
        spawn_job(
            conn,
            &round,
            "task",
            "resumable_ws",
            "",
            "",
            Role::Assistant,
            &[
                NewAgent {
                    agent_id: live_slot.clone(),
                    kind: AgentKind::Analyst,
                    idx: Some(0),
                    task: "a".to_string(),
                },
                NewAgent {
                    agent_id: done_slot.clone(),
                    kind: AgentKind::Analyst,
                    idx: Some(1),
                    task: "b".to_string(),
                },
            ],
            &SpawnChild::Analyze,
            Dispatch::default(),
        )
        .await
        .expect("the round");
        write_agent_outcome(conn, &round, &done_slot, Outcome::Done, None)
            .await
            .expect("the finished slot");

        let ids = resumable_roster_agent_ids(conn)
            .await
            .expect("read the resumable ids");
        assert!(
            ids.contains(&active_conversation),
            "an active record's pointer"
        );
        assert!(
            !ids.contains(&settled_conversation),
            "a settled record's pointer is not resumable work"
        );
        assert!(ids.contains(&live_slot), "a running round slot");
        assert!(!ids.contains(&done_slot), "a finished round slot");
    }

    /// A boot sweep never closes an interrupted record on a tool-call frame: it stays launched
    /// until the turn's real answer is persisted, which the sweep then stores as the bare text.
    #[tokio::test]
    #[serial_test::serial(handover_records)]
    async fn the_boot_sweep_never_settles_a_tool_frame_as_done() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let record = "tool_frame_record";
        let conversation = "tool_frame_conversation";
        let job = handover_job("tool_frame_ws");
        open_handover_record(record, &job, conversation, None)
            .await
            .expect("the handover's record row");
        crate::util::test::seed_session_row_with_identity(
            conn,
            conversation,
            "user",
            "do it",
            Some("turn_tool_frame"),
            Some(record),
        )
        .await;
        let frame = crate::providers::reasoning::assistant_replay_payload(
            Some("working on it"),
            &[crate::ToolCall {
                id: "call_1".to_string(),
                name: "read".to_string(),
                arguments: serde_json::json!({"path": "a"}),
            }],
            None,
        )
        .to_string();
        crate::util::test::seed_session_row_with_identity(
            conn,
            conversation,
            "assistant",
            &frame,
            Some("turn_tool_frame"),
            None,
        )
        .await;

        settle_interrupted_records().await;
        let (status, _, answer) = crate::util::test::record_row(record)
            .await
            .expect("the record stands");
        assert_eq!(
            status,
            Outcome::Running.as_str(),
            "a tool-call frame is not an answer"
        );
        assert_eq!(answer, None);

        crate::util::test::seed_session_row_with_identity(
            conn,
            conversation,
            "assistant",
            "the real answer",
            Some("turn_tool_frame"),
            None,
        )
        .await;
        settle_interrupted_records().await;
        let (status, _, answer) = crate::util::test::record_row(record)
            .await
            .expect("the record stands");
        assert_eq!(status, Outcome::Done.as_str());
        assert_eq!(
            answer.as_deref(),
            Some("the real answer"),
            "the sweep stores the turn's bare answer"
        );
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
        let standing = serde_json::to_string(&handover_job("sweep_ws")).expect("envelope");
        conn.execute(
            "INSERT INTO pending_jobs (id, target_agent_id, launch_id, envelope, created_at) \
             VALUES ('sweep_live', 'sweep_agent', NULL, ?1, ?2)",
            params![standing, db::now()],
        )
        .await
        .expect("the queued envelope");
        attach_conversation("sweep_answered", "sweep_answered_agent")
            .await
            .expect("the conversation");
        crate::util::test::seed_session_row(conn, "sweep_answered_agent", "assistant", "done")
            .await;
        // The fourth record's message landed and nothing answered it: dead-session recovery will,
        // so the sweep must not call it a failure first.
        attach_conversation("sweep_unanswered", "sweep_unanswered_agent")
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

    /// A waiting stage counts only the worker-branch launches whose report the wait loop awaits; a
    /// custom-role launch reporting back to the stage's inbox is not a waiting round.
    #[tokio::test]
    async fn outstanding_dispatches_counts_only_awaited_worker_branches() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let stage_id = crate::address::AgentAddress::ticket(
            format!("outstanding_{suffix}"),
            Role::Engineer.as_str(),
        )
        .id();
        let asker = crate::util::test::stage_asker(&stage_id, "stage_ws");
        let worker_branch =
            crate::address::AgentAddress::worker_branch(format!("worker_{suffix}")).id();
        let worker_job = crate::util::test::worker_launch_job(
            "do the work",
            "stage_ws",
            &worker_branch,
            &format!("worker_{suffix}"),
            Some(asker.clone()),
        )
        .await;
        let worker_id = worker_job
            .launch_id
            .clone()
            .expect("the worker launch carries an id");

        let custom_agent =
            crate::address::AgentAddress::custom_role("briefer", Some(&format!("out_{suffix}")))
                .id();
        let mut custom_job = AgentJob::new(
            "brief it".to_string(),
            "stage_ws",
            crate::users::ADMIN_USER_NAME.to_string(),
            "gui".to_string(),
            MessageKind::UserMessage,
            Role::Custom,
        );
        let mut custom_launch = crate::util::test::launch(Role::Custom, &custom_agent);
        custom_launch.id = Some(crate::generate_id());
        custom_launch.name = "briefer".to_string();
        custom_launch.identifier = Some(format!("out_{suffix}"));
        custom_launch.reply_to = Some(Box::new(asker));
        let custom_id = custom_launch.id.clone().expect("custom launch id");
        custom_job.launch_id = Some(custom_id.clone());
        custom_job.launch_own = true;
        crate::util::test::save_launch_with_pending(
            &custom_launch,
            &custom_id,
            "",
            &custom_job,
            Some(&custom_id),
        )
        .await;

        assert_eq!(
            outstanding_dispatches(&stage_id)
                .await
                .expect("count the outstanding dispatches"),
            1,
            "only the worker branch's awaited report holds the stage's wait open"
        );

        for id in [&worker_id, &custom_id] {
            conn.execute(
                "DELETE FROM pending_jobs WHERE id = ?1",
                params![id.as_str()],
            )
            .await
            .expect("clean up this test's pending envelopes");
        }
    }

    /// A dispatch target id carrying characters JSON escapes is still found by the pending-dispatch
    /// scan — the prefilter matches its encoded form, never raw text.
    #[tokio::test]
    async fn an_escaped_dispatch_target_is_still_counted() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let stage_id = format!("stage\"quote\\slash_{suffix}");
        let asker = crate::util::test::stage_asker(&stage_id, "stage_ws");
        let branch = crate::address::AgentAddress::worker_branch(format!("escaped_{suffix}")).id();
        let job = crate::util::test::worker_launch_job(
            "do the work",
            "stage_ws",
            &branch,
            &format!("escaped_{suffix}"),
            Some(asker),
        )
        .await;
        let id = job
            .launch_id
            .clone()
            .expect("the worker launch carries an id");
        assert_eq!(
            pending_dispatches_for(&stage_id)
                .await
                .expect("list the escaped target's dispatch")
                .len(),
            1
        );
        conn.execute(
            "DELETE FROM pending_jobs WHERE id = ?1",
            params![id.as_str()],
        )
        .await
        .expect("clean up the launch");
    }

    /// Settling a consumed worker report releases the pending launch record the recovered stage was
    /// waiting on, so the wait ends even after a crash kept both rows.
    #[tokio::test]
    async fn settling_a_worker_report_releases_its_kept_launch() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let stage_id = crate::address::AgentAddress::ticket(
            format!("settle_report_{suffix}"),
            Role::Engineer.as_str(),
        )
        .id();
        let asker = crate::util::test::stage_asker(&stage_id, "settle_ws");
        let branch = crate::address::AgentAddress::worker_branch(format!("settle_{suffix}")).id();
        let launch_job = crate::util::test::worker_launch_job(
            "do the work",
            "settle_ws",
            &branch,
            &format!("settle_{suffix}"),
            Some(asker.clone()),
        )
        .await;
        let launch_id = launch_job
            .launch_id
            .clone()
            .expect("the worker launch carries an id");
        let second_launch_job = crate::util::test::worker_launch_job(
            "do more work",
            "settle_ws",
            &branch,
            &format!("settle_{suffix}"),
            Some(asker),
        )
        .await;
        let second_launch_id = second_launch_job
            .launch_id
            .clone()
            .expect("the second worker launch carries an id");
        let report = report_id(&launch_id);
        let report_job = AgentJob::new(
            "the worker's report",
            "settle_ws",
            crate::users::ADMIN_USER_NAME.to_string(),
            "gui".to_string(),
            MessageKind::ImplementResult,
            Role::Worker,
        );
        conn.execute(
            PENDING_JOB_INSERT_SQL,
            pending_job_params(&report, &report_job, stage_id.as_str(), None, &db::now())
                .expect("encode the queued report"),
        )
        .await
        .expect("seed the queued report");

        settle_delivered_result(&report)
            .await
            .expect("settle the report");
        assert!(
            !pending_row_exists(&report).await,
            "the consumed report row is gone"
        );
        assert!(
            !pending_row_exists(&launch_id).await,
            "the kept launch record settles with its report"
        );
        assert!(
            pending_row_exists(&second_launch_id).await,
            "another dispatch for the same branch keeps its own launch"
        );

        let second_report = report_id(&second_launch_id);
        conn.execute(
            PENDING_JOB_INSERT_SQL,
            pending_job_params(
                &second_report,
                &report_job,
                stage_id.as_str(),
                None,
                &db::now(),
            )
            .expect("encode the second queued report"),
        )
        .await
        .expect("seed the second queued report");
        settle_delivered_result(&second_report)
            .await
            .expect("settle the second report");
        assert!(
            !pending_row_exists(&second_launch_id).await,
            "the second launch settles with its own report"
        );
    }

    /// A result for a waiting session is left in the outbox for it to consume; every other result
    /// keeps its routed delivery.
    #[tokio::test]
    async fn deliver_result_queues_an_awaited_result_and_routes_the_rest() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;

        let awaited = "ticket_deliver_awaited_engineer";
        append_waiting_session(awaited, "ask", None).await;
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
        )
        .await;
        let queued_target = crate::agent::message_router::user_message_agent_id(
            "caller-user",
            Role::Engineer,
            "deliver_result_ws",
        );
        let mut inbox = crate::agent::message_router::register_agent(&queued_target);
        deliver_result(queued, awaited).await;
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
        )
        .await;
        deliver_result(orphaned, gone).await;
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
        )
        .await;
        deliver_result(routed, manager).await;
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
        let suffix = crate::generate_suffix();
        let workspace = format!("replay_ws_{suffix}");

        let kept = format!("ticket_replay_kept_engineer_{suffix}");
        append_waiting_session(&kept, "ask", None).await;
        seed_round("replay_kept_result", Some(&kept)).await;
        let kept_envelope = complete_durable_job(
            "replay_kept_result",
            "kept findings".to_string(),
            MessageKind::AnalyzeToolResult,
            Role::Engineer,
            "caller-user",
            "gui",
            &workspace,
            None,
            Some(&kept),
        )
        .await;
        assert_eq!(
            kept_envelope.pending_job_id.as_deref(),
            Some("replay_kept_result")
        );

        let gone = format!("ticket_replay_gone_engineer_{suffix}");
        seed_round("replay_gone_result", Some(&gone)).await;
        complete_durable_job(
            "replay_gone_result",
            "orphan findings".to_string(),
            MessageKind::AnalyzeToolResult,
            Role::Engineer,
            "caller-user",
            "gui",
            &workspace,
            None,
            Some(&gone),
        )
        .await;

        // Already appended to the conversation: reclaimed, never delivered again.
        let appended = format!("ticket_replay_appended_engineer_{suffix}");
        seed_round("replay_appended_result", Some(&appended)).await;
        complete_durable_job(
            "replay_appended_result",
            "appended findings".to_string(),
            MessageKind::AnalyzeToolResult,
            Role::Engineer,
            "caller-user",
            "gui",
            &workspace,
            None,
            Some(&appended),
        )
        .await;
        append_waiting_session(
            &appended,
            "appended findings",
            Some("replay_appended_result"),
        )
        .await;
        replay_pending_jobs_scoped(conn, &workspace)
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
    async fn append_waiting_session(agent_id: &str, message: &str, pending_job_id: Option<&str>) {
        let conn = &crate::session::store().conn;
        crate::util::test::seed_session_row_with_identity(
            conn,
            agent_id,
            "user",
            message,
            Some("turn_waiting"),
            pending_job_id,
        )
        .await;
        let now = db::now();
        conn.execute(
            "INSERT INTO session_metadata (agent_id, last_activity, message_count, \
             channel, user_name, workspace_name, role) \
             VALUES (?1, ?2, 1, 'gui', 'caller-user', 'replay_ws', 'engineer')",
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
        let target = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        crate::agent::message_router::persist_and_stamp(&mut job, id.clone(), &target)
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
            delivered_bindings: Vec::new(),
            legacy_urgent: false,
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
        let target = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        crate::agent::message_router::persist_and_stamp(&mut job, report_id(&record), &target)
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
        let target = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        crate::agent::message_router::persist_and_stamp(&mut report, report_id(&record), &target)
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

    /// A crash between a chain step's message landing and its answer: the boot replay keeps the
    /// step's envelope (the conversation's derived chain mark), recovery sees the chain step, and
    /// consuming the step clears it.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn the_boot_replay_keeps_a_chain_step_envelope_for_recovery() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("chain_replay")
                .to_string_lossy(),
            &format!("chain_replay_ws_{suffix}"),
        )
        .await;
        let branch_name = format!("chain_step_{suffix}");
        let branch = crate::address::AgentAddress::worker_branch(branch_name.clone()).id();
        let chain = crate::launch::Chain {
            id: format!("replay_chain_{suffix}"),
            task: "do the chain".to_string(),
            user: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "gui".to_string(),
            workspace: ws.name.clone(),
            inherited: None,
            current: crate::launch::Step {
                addressee: crate::tools::send::Addressee::WorkerBranch,
                place: None,
                branch: Some(branch_name.clone()),
                name: None,
                extract: None,
            },
            step: 1,
            next: Vec::new(),
            suppressed: false,
        };
        let content = "the chain step's task".to_string();
        let record = crate::launch::record_id(&chain.id, chain.step);
        let mut launch = crate::util::test::worker_launch(&branch, &branch_name, None);
        launch.id = Some(record.clone());
        launch.workspace_name.clone_from(&ws.name);
        launch.user_name = crate::users::ADMIN_USER_NAME.to_string();
        launch.channel = "gui".to_string();
        launch.chain = Some(Box::new(chain.clone()));
        let mut job = AgentJob::new(
            content.clone(),
            ws.name.clone(),
            crate::users::ADMIN_USER_NAME,
            "gui",
            MessageKind::UserMessage,
            Role::Worker,
        );
        job.launch_id = Some(record.clone());
        let created_at = db::now();
        job.launch_own = true;
        let tx = conn.begin_tx().await.expect("begin the chain step seed");
        crate::launch_record::save_tx(&tx, &launch)
            .await
            .expect("save the chain step's launch");
        tx.execute(
            PENDING_JOB_INSERT_SQL,
            pending_job_params(&record, &job, "", Some(record.as_str()), &created_at)
                .expect("encode the envelope"),
        )
        .await
        .expect("seed the chain step's envelope");
        tx.commit().await.expect("commit the chain step seed");
        conn.execute(
            "INSERT INTO session_metadata (agent_id, last_activity, channel, user_name, \
             workspace_name, role, message_count) \
             VALUES (?1, ?2, 'gui', ?3, ?4, 'worker', 1)",
            params![
                branch.as_str(),
                created_at.as_str(),
                crate::users::ADMIN_USER_NAME,
                ws.name.as_str()
            ],
        )
        .await
        .expect("seed the conversation without a chain mark");
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "user",
            &content,
            Some("turn_chain"),
            Some(&record),
        )
        .await;

        replay_pending_jobs_scoped(conn, &ws.name)
            .await
            .expect("the boot replay runs");

        assert!(
            pending_row_exists(&record).await,
            "the chain step's envelope is the conversation's derived chain mark and is kept"
        );
        let seen = pending_chain_for(&branch)
            .await
            .expect("the conversation's launch reads back")
            .expect("the chain step from the pending envelope");
        assert_eq!(seen.id, chain.id);
        assert_eq!(seen.step, chain.step);
        assert_eq!(
            chain_sessions(&chain.id)
                .await
                .expect("chain conversations"),
            vec![(branch.clone(), chain.step)],
            "chain_sessions derives the step's conversation from the envelope"
        );

        delete_chain_step(&record).await.expect("consume the step");
        assert!(
            !pending_row_exists(&record).await,
            "consuming the step deletes its envelope"
        );
        assert!(
            chain_sessions(&chain.id)
                .await
                .expect("chain conversations")
                .is_empty(),
            "and the derived chain mark is gone"
        );
        assert!(
            pending_chain_for(&branch)
                .await
                .expect("the conversation's launch reads back")
                .is_none(),
            "the conversation is ordinary again"
        );
    }

    /// A chain step whose turn answered before the stop advances the chain from its persisted
    /// answer on boot replay, delivers the final answer once, and never delivers it twice on a
    /// replay of a settled chain.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn an_answered_chain_step_advances_on_boot_replay() {
        crate::util::test::init_management_test_stores().await;
        let _ = crate::agent::message_router::init_global();
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("chain_advance")
                .to_string_lossy(),
            &format!("chain_advance_ws_{suffix}"),
        )
        .await;
        let branch_name = format!("chain_advance_step_{suffix}");
        let branch = crate::address::AgentAddress::worker_branch(branch_name.clone()).id();
        let chain = crate::launch::Chain {
            id: format!("advance_chain_{suffix}"),
            task: "do the chain".to_string(),
            user: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "gui".to_string(),
            workspace: ws.name.clone(),
            inherited: None,
            current: crate::launch::Step {
                addressee: crate::tools::send::Addressee::WorkerBranch,
                place: None,
                branch: Some(branch_name.clone()),
                name: None,
                extract: None,
            },
            step: 1,
            next: Vec::new(),
            suppressed: false,
        };
        let record = crate::launch::record_id(&chain.id, chain.step);
        let content = "the chain step's task".to_string();
        let mut launch = crate::util::test::worker_launch(&branch, &branch_name, None);
        launch.id = Some(record.clone());
        launch.workspace_name.clone_from(&ws.name);
        launch.user_name = crate::users::ADMIN_USER_NAME.to_string();
        launch.channel = "gui".to_string();
        launch.chain = Some(Box::new(chain.clone()));
        let mut job = AgentJob::new(
            content.clone(),
            ws.name.clone(),
            crate::users::ADMIN_USER_NAME,
            "gui",
            MessageKind::UserMessage,
            Role::Worker,
        );
        job.launch_id = Some(record.clone());
        job.launch_own = true;
        crate::jobs::open_chain_record(&chain)
            .await
            .expect("the chain's record row");
        let tx = conn.begin_tx().await.expect("begin the chain step seed");
        crate::launch_record::save_tx(&tx, &launch)
            .await
            .expect("save the chain step's launch");
        tx.execute(
            PENDING_JOB_INSERT_SQL,
            pending_job_params(&record, &job, "", Some(record.as_str()), &db::now())
                .expect("encode the envelope"),
        )
        .await
        .expect("seed the chain step's envelope");
        tx.commit().await.expect("commit the chain step seed");
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "user",
            &content,
            Some("turn_chain_answer"),
            Some(&record),
        )
        .await;
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "assistant",
            "the chain's final answer",
            Some("turn_chain_answer"),
            None,
        )
        .await;
        let admin = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        let mut admin_rx = crate::agent::message_router::register_agent(&admin);

        replay_pending_jobs_scoped(conn, &ws.name)
            .await
            .expect("the boot replay runs");

        let (status, _, answer) = crate::util::test::record_row(&chain.id)
            .await
            .expect("the chain's record stands");
        assert_eq!(status, Outcome::Done.as_str());
        assert_eq!(answer.as_deref(), Some("the chain's final answer"));
        assert!(
            !pending_row_exists(&record).await,
            "the answered step is consumed"
        );
        let delivered = admin_rx
            .try_recv()
            .expect("the final answer reaches the owner");
        assert!(
            delivered.content.contains("the chain's final answer"),
            "{:?}",
            delivered.content
        );

        // Replaying a settled chain only consumes the leftover step record: no second delivery.
        conn.execute(
            PENDING_JOB_INSERT_SQL,
            pending_job_params(&record, &job, "", Some(record.as_str()), &db::now())
                .expect("encode the envelope"),
        )
        .await
        .expect("re-seed the step envelope");
        replay_pending_jobs_scoped(conn, &ws.name)
            .await
            .expect("the second boot replay runs");
        assert!(
            !pending_row_exists(&record).await,
            "the settled chain's leftover step record is consumed"
        );
        assert!(
            admin_rx.try_recv().is_err(),
            "a settled chain never delivers its final answer twice"
        );
        crate::agent::message_router::unregister_agent(&admin);
        for id in [record.as_str(), crate::jobs::report_id(&record).as_str()] {
            let _ = delete_pending_job(conn, id).await;
        }
        conn.execute("DELETE FROM jobs WHERE id = ?1", params![chain.id.as_str()])
            .await
            .expect("clean up the chain record");
    }

    /// A chain step whose turn ended by `sleep` without an answer is reconciled as a failed chain
    /// on boot replay: the chain record settles failed, the step envelope is consumed, and the
    /// failure notice reaches the owner.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn a_sleep_ended_chain_step_fails_the_chain_on_boot_replay() {
        crate::util::test::init_management_test_stores().await;
        let _ = crate::agent::message_router::init_global();
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("chain_sleep")
                .to_string_lossy(),
            &format!("chain_sleep_ws_{suffix}"),
        )
        .await;
        let branch_name = format!("chain_sleep_step_{suffix}");
        let branch = crate::address::AgentAddress::worker_branch(branch_name.clone()).id();
        let chain = crate::launch::Chain {
            id: format!("sleep_chain_{suffix}"),
            task: "do the chain".to_string(),
            user: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "gui".to_string(),
            workspace: ws.name.clone(),
            inherited: None,
            current: crate::launch::Step {
                addressee: crate::tools::send::Addressee::WorkerBranch,
                place: None,
                branch: Some(branch_name.clone()),
                name: None,
                extract: None,
            },
            step: 1,
            next: Vec::new(),
            suppressed: false,
        };
        let record = crate::launch::record_id(&chain.id, chain.step);
        let content = "the chain step's task".to_string();
        let mut launch = crate::util::test::worker_launch(&branch, &branch_name, None);
        launch.id = Some(record.clone());
        launch.workspace_name.clone_from(&ws.name);
        launch.user_name = crate::users::ADMIN_USER_NAME.to_string();
        launch.channel = "gui".to_string();
        launch.chain = Some(Box::new(chain.clone()));
        let mut job = AgentJob::new(
            content.clone(),
            ws.name.clone(),
            crate::users::ADMIN_USER_NAME,
            "gui",
            MessageKind::UserMessage,
            Role::Worker,
        );
        job.launch_id = Some(record.clone());
        job.launch_own = true;
        crate::jobs::open_chain_record(&chain)
            .await
            .expect("the chain's record row");
        let tx = conn.begin_tx().await.expect("begin the chain step seed");
        crate::launch_record::save_tx(&tx, &launch)
            .await
            .expect("save the chain step's launch");
        tx.execute(
            PENDING_JOB_INSERT_SQL,
            pending_job_params(&record, &job, "", Some(record.as_str()), &db::now())
                .expect("encode the envelope"),
        )
        .await
        .expect("seed the chain step's envelope");
        tx.commit().await.expect("commit the chain step seed");
        crate::util::test::seed_session_metadata(conn, &branch, "worker", &ws.name).await;
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "user",
            &content,
            Some("turn_chain_slept"),
            Some(&record),
        )
        .await;
        crate::session::store()
            .set_sleep_ended(&branch, true)
            .await
            .expect("mark the turn sleep-ended");
        let admin = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        let mut admin_rx = crate::agent::message_router::register_agent(&admin);

        replay_pending_jobs_scoped(conn, &ws.name)
            .await
            .expect("the boot replay runs");

        let (status, reason, answer) = crate::util::test::record_row(&chain.id)
            .await
            .expect("the chain's record stands");
        assert_eq!(status, Outcome::Failed.as_str());
        assert_eq!(answer, None);
        assert_eq!(
            reason.as_deref(),
            Some("the step ended without an answer"),
            "the chain records why its step failed"
        );
        assert!(
            !pending_row_exists(&record).await,
            "the sleep-ended step's envelope is consumed"
        );
        let delivered = admin_rx
            .try_recv()
            .expect("the failure notice reaches the owner");
        assert!(
            delivered
                .content
                .contains("the step ended without an answer"),
            "{:?}",
            delivered.content
        );
        crate::agent::message_router::unregister_agent(&admin);
        for id in [record.as_str(), crate::jobs::report_id(&record).as_str()] {
            let _ = delete_pending_job(conn, id).await;
        }
        conn.execute("DELETE FROM jobs WHERE id = ?1", params![chain.id.as_str()])
            .await
            .expect("clean up the chain record");
    }

    /// A chain whose final answer was settled before the stop but never delivered: boot replay
    /// delivers it from the chain record once and consumes the leftover step record.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn a_chain_settled_before_delivery_redelivers_its_final_answer() {
        crate::util::test::init_management_test_stores().await;
        let _ = crate::agent::message_router::init_global();
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("chain_redeliver")
                .to_string_lossy(),
            &format!("chain_redeliver_ws_{suffix}"),
        )
        .await;
        let branch_name = format!("chain_redeliver_step_{suffix}");
        let branch = crate::address::AgentAddress::worker_branch(branch_name.clone()).id();
        let chain = crate::launch::Chain {
            id: format!("redeliver_chain_{suffix}"),
            task: "do the chain".to_string(),
            user: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "gui".to_string(),
            workspace: ws.name.clone(),
            inherited: None,
            current: crate::launch::Step {
                addressee: crate::tools::send::Addressee::WorkerBranch,
                place: None,
                branch: Some(branch_name.clone()),
                name: None,
                extract: None,
            },
            step: 1,
            next: Vec::new(),
            suppressed: false,
        };
        let record = crate::launch::record_id(&chain.id, chain.step);
        let content = "the chain step's task".to_string();
        let mut launch = crate::util::test::worker_launch(&branch, &branch_name, None);
        launch.id = Some(record.clone());
        launch.workspace_name.clone_from(&ws.name);
        launch.user_name = crate::users::ADMIN_USER_NAME.to_string();
        launch.channel = "gui".to_string();
        launch.chain = Some(Box::new(chain.clone()));
        let mut job = AgentJob::new(
            content.clone(),
            ws.name.clone(),
            crate::users::ADMIN_USER_NAME,
            "gui",
            MessageKind::UserMessage,
            Role::Worker,
        );
        job.launch_id = Some(record.clone());
        job.launch_own = true;
        crate::jobs::open_chain_record(&chain)
            .await
            .expect("the chain's record row");
        // The step settled the chain and stopped before delivering its final answer.
        settle_record_answered(&chain.id, Outcome::Done, Some("the settled final answer")).await;
        let tx = conn.begin_tx().await.expect("begin the chain step seed");
        crate::launch_record::save_tx(&tx, &launch)
            .await
            .expect("save the chain step's launch");
        tx.execute(
            PENDING_JOB_INSERT_SQL,
            pending_job_params(&record, &job, "", Some(record.as_str()), &db::now())
                .expect("encode the envelope"),
        )
        .await
        .expect("seed the chain step's envelope");
        tx.commit().await.expect("commit the chain step seed");
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "user",
            &content,
            Some("turn_chain_redeliver"),
            Some(&record),
        )
        .await;
        let admin = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        let mut admin_rx = crate::agent::message_router::register_agent(&admin);

        replay_pending_jobs_scoped(conn, &ws.name)
            .await
            .expect("the boot replay runs");

        assert!(
            !pending_row_exists(&record).await,
            "the settled step's leftover record is consumed"
        );
        let delivered = admin_rx
            .try_recv()
            .expect("the final answer reaches the owner");
        assert!(
            delivered.content.contains("the settled final answer"),
            "{:?}",
            delivered.content
        );
        assert!(
            admin_rx.try_recv().is_err(),
            "the final answer is delivered once"
        );
        crate::agent::message_router::unregister_agent(&admin);
        let report = crate::jobs::report_id(&record);
        for id in [record.as_str(), report.as_str()] {
            let _ = delete_pending_job(conn, id).await;
        }
        conn.execute("DELETE FROM jobs WHERE id = ?1", params![chain.id.as_str()])
            .await
            .expect("clean up the chain record");
    }

    /// A worker branch whose answer was produced before its report was queued: boot replay builds
    /// the report from the persisted answer and settles the launch envelope.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn the_boot_replay_completes_a_finished_plain_worker_branchs_report() {
        crate::util::test::init_management_test_stores().await;
        let _ = crate::agent::message_router::init_global();
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("plain_worker_report")
                .to_string_lossy(),
            &format!("plain_worker_report_ws_{suffix}"),
        )
        .await;
        let branch = crate::address::AgentAddress::worker_branch(format!("plain_{suffix}")).id();
        let content = "finish the plain task".to_string();
        let launch = crate::util::test::worker_launch_job(
            &content,
            &ws.name,
            &branch,
            &format!("plain_{suffix}"),
            None,
        )
        .await;
        let launch_id = launch
            .launch_id
            .clone()
            .expect("the worker launch carries a launch id");
        crate::util::test::seed_session_metadata(conn, &branch, "worker", &ws.name).await;
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "user",
            &content,
            Some("turn_plain_report"),
            Some(&launch_id),
        )
        .await;
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "assistant",
            "the plain answer",
            Some("turn_plain_report"),
            None,
        )
        .await;
        let admin = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        let mut admin_rx = crate::agent::message_router::register_agent(&admin);

        replay_pending_jobs_scoped(conn, &ws.name)
            .await
            .expect("the boot replay runs");

        assert!(
            !pending_row_exists(&launch_id).await,
            "the finished launch envelope is settled"
        );
        let report = crate::jobs::report_id(&launch_id);
        assert!(
            pending_row_exists(&report).await,
            "the report is queued under the launch's record"
        );
        let delivered = admin_rx
            .try_recv()
            .expect("the report reaches the owner's assistant");
        assert!(delivered.content.contains("the plain answer"));
        crate::agent::message_router::unregister_agent(&admin);
        delete_pending_job(conn, &report).await.expect("clean up");
    }

    /// A custom-role launch whose turn failed before its failure notice was persisted: boot replay
    /// delivers the failure notice from the kept launch envelope without re-running the turn.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn the_boot_replay_delivers_a_failed_custom_roles_notice_from_its_kept_launch() {
        crate::util::test::init_management_test_stores().await;
        let _ = crate::agent::message_router::init_global();
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("failed_custom_notice")
                .to_string_lossy(),
            &format!("failed_custom_ws_{suffix}"),
        )
        .await;
        let custom_agent =
            crate::address::AgentAddress::custom_role("briefer", Some(&format!("out_{suffix}")))
                .id();
        let mut job = AgentJob::new(
            "brief it".to_string(),
            ws.name.clone(),
            crate::users::ADMIN_USER_NAME.to_string(),
            "gui".to_string(),
            MessageKind::UserMessage,
            Role::Custom,
        );
        let mut launch = crate::util::test::launch(Role::Custom, &custom_agent);
        launch.id = Some(crate::generate_id());
        launch.name = "briefer".to_string();
        launch.identifier = Some(format!("out_{suffix}"));
        launch.workspace_name.clone_from(&ws.name);
        let record = launch.id.clone().expect("custom launch id");
        job.launch_id = Some(record.clone());
        job.launch_own = true;
        crate::util::test::save_launch_with_pending(&launch, &record, "", &job, Some(&record))
            .await;
        open_handover_record(&record, &job, &custom_agent, Some(&record))
            .await
            .expect("open the launch's record");
        settle_record(
            &record,
            Outcome::Failed,
            Some("the turn ended without an answer"),
        )
        .await;
        crate::util::test::seed_session_row_with_identity(
            conn,
            &custom_agent,
            "user",
            "brief it",
            Some("turn_failed_custom"),
            Some(&record),
        )
        .await;
        let admin = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        let mut admin_rx = crate::agent::message_router::register_agent(&admin);

        replay_pending_jobs_scoped(conn, &ws.name)
            .await
            .expect("the boot replay runs");

        assert!(
            !pending_row_exists(&record).await,
            "the failed launch envelope is consumed once its notice is delivered"
        );
        let report = report_id(&record);
        assert!(
            pending_row_exists(&report).await,
            "the failure notice is queued under the launch's record"
        );
        let delivered = admin_rx
            .try_recv()
            .expect("the failure notice reaches the owner's assistant");
        assert!(!delivered.content.trim().is_empty());
        crate::agent::message_router::unregister_agent(&admin);
        delete_pending_job(conn, &report).await.expect("clean up");
    }

    /// A replayed launch answers like the live path: a suppressed launch delivers nothing, and an
    /// empty final answer settles `done_no_answer` without turning into a failure notice.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn a_replayed_launch_does_not_deliver_a_suppressed_or_empty_answer() {
        crate::util::test::init_management_test_stores().await;
        let _ = crate::agent::message_router::init_global();
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("suppressed_empty_launch")
                .to_string_lossy(),
            &format!("suppressed_empty_ws_{suffix}"),
        )
        .await;
        let admin = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        let mut admin_rx = crate::agent::message_router::register_agent(&admin);
        for (label, suppressed, answer, expected_status) in [
            (
                "suppressed",
                true,
                "the hidden answer",
                Outcome::Done.as_str(),
            ),
            ("empty", false, "", Outcome::Empty.as_str()),
        ] {
            let custom_agent = crate::address::AgentAddress::custom_role(
                "briefer",
                Some(&format!("{label}_{suffix}")),
            )
            .id();
            let mut job = AgentJob::new(
                "brief it".to_string(),
                ws.name.clone(),
                crate::users::ADMIN_USER_NAME.to_string(),
                "gui".to_string(),
                MessageKind::UserMessage,
                Role::Custom,
            );
            let mut launch = crate::util::test::launch(Role::Custom, &custom_agent);
            launch.id = Some(crate::generate_id());
            launch.name = "briefer".to_string();
            launch.identifier = Some(format!("{label}_{suffix}"));
            launch.workspace_name.clone_from(&ws.name);
            launch.suppressed = suppressed;
            let record = launch.id.clone().expect("custom launch id");
            job.launch_id = Some(record.clone());
            job.launch_own = true;
            crate::util::test::save_launch_with_pending(&launch, &record, "", &job, Some(&record))
                .await;
            open_handover_record(&record, &job, &custom_agent, Some(&record))
                .await
                .expect("open the launch's record");
            let turn = format!("turn_{label}_{suffix}");
            crate::util::test::seed_session_row_with_identity(
                conn,
                &custom_agent,
                "user",
                "brief it",
                Some(&turn),
                Some(&record),
            )
            .await;
            crate::util::test::seed_session_row_with_identity(
                conn,
                &custom_agent,
                "assistant",
                answer,
                Some(&turn),
                None,
            )
            .await;

            replay_pending_jobs_scoped(conn, &ws.name)
                .await
                .expect("the boot replay runs");

            assert!(
                !pending_row_exists(&record).await,
                "{label}: the launch envelope is consumed"
            );
            assert!(
                !pending_row_exists(&report_id(&record)).await,
                "{label}: no report is queued"
            );
            assert!(
                admin_rx.try_recv().is_err(),
                "{label}: nothing is delivered"
            );
            let (status, _, stored) = crate::util::test::record_row(&record)
                .await
                .expect("the record stands");
            assert_eq!(status, expected_status, "{label}: record outcome");
            if suppressed {
                assert_eq!(stored.as_deref(), Some("the hidden answer"));
            } else {
                assert_eq!(stored, None);
            }
            conn.execute("DELETE FROM jobs WHERE id = ?1", params![record.as_str()])
                .await
                .expect("clean up the record");
        }
        crate::agent::message_router::unregister_agent(&admin);
    }

    /// A launch ended by `sleep` is consumed as `done_no_answer` on replay instead of keeping its
    /// envelope for every later boot.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn a_sleep_ended_launch_is_consumed_on_replay() {
        crate::util::test::init_management_test_stores().await;
        let _ = crate::agent::message_router::init_global();
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("sleep_ended_launch")
                .to_string_lossy(),
            &format!("sleep_ended_launch_ws_{suffix}"),
        )
        .await;
        let custom_agent =
            crate::address::AgentAddress::custom_role("briefer", Some(&format!("sleep_{suffix}")))
                .id();
        let mut job = AgentJob::new(
            "brief it".to_string(),
            ws.name.clone(),
            crate::users::ADMIN_USER_NAME.to_string(),
            "gui".to_string(),
            MessageKind::UserMessage,
            Role::Custom,
        );
        let mut launch = crate::util::test::launch(Role::Custom, &custom_agent);
        launch.id = Some(crate::generate_id());
        launch.name = "briefer".to_string();
        launch.identifier = Some(format!("sleep_{suffix}"));
        launch.workspace_name.clone_from(&ws.name);
        let record = launch.id.clone().expect("custom launch id");
        job.launch_id = Some(record.clone());
        job.launch_own = true;
        crate::util::test::save_launch_with_pending(&launch, &record, "", &job, Some(&record))
            .await;
        open_handover_record(&record, &job, &custom_agent, Some(&record))
            .await
            .expect("open the launch's record");
        crate::util::test::seed_session_metadata(conn, &custom_agent, "custom", &ws.name).await;
        crate::util::test::seed_session_row_with_identity(
            conn,
            &custom_agent,
            "user",
            "brief it",
            Some("turn_slept"),
            Some(&record),
        )
        .await;
        crate::session::store()
            .set_sleep_ended(&custom_agent, true)
            .await
            .expect("mark the turn sleep-ended");
        let admin = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        let mut admin_rx = crate::agent::message_router::register_agent(&admin);

        replay_pending_jobs_scoped(conn, &ws.name)
            .await
            .expect("the boot replay runs");

        assert!(
            !pending_row_exists(&record).await,
            "the sleep-ended launch envelope is consumed"
        );
        assert!(!pending_row_exists(&report_id(&record)).await);
        assert!(
            admin_rx.try_recv().is_err(),
            "a sleep-ended turn delivers nothing"
        );
        let (status, _, answer) = crate::util::test::record_row(&record)
            .await
            .expect("the record stands");
        assert_eq!(status, Outcome::Empty.as_str());
        assert_eq!(answer, None);
        crate::agent::message_router::unregister_agent(&admin);
        conn.execute("DELETE FROM jobs WHERE id = ?1", params![record.as_str()])
            .await
            .expect("clean up the record");
    }

    /// A note that owned its turn delivers the turn's answer on replay once, and a freeze-cut
    /// note-only turn is re-driven on unpause.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn a_note_only_turn_delivers_its_answer_and_unpause_redrives_it() {
        crate::util::test::init_management_test_stores().await;
        let _ = crate::channels::CHANNEL_REGISTRY.set(crate::channels::ChannelRegistry::default());
        let _ = crate::agent::message_router::init_global();
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let user = format!("note_only_{suffix}");
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("note_only_turn")
                .to_string_lossy(),
            &format!("note_only_ws_{suffix}"),
        )
        .await;
        let target =
            crate::agent::message_router::user_message_agent_id(&user, Role::Assistant, &ws.name);
        let content = crate::agent::format_note_message("analyst", "remember the ticket");
        let answered_id = format!("note_answered_{suffix}");
        let frozen_id = format!("note_frozen_{suffix}");
        for (id, turn) in [
            (&answered_id, "turn_note_answered"),
            (&frozen_id, "turn_note_frozen"),
        ] {
            let job = AgentJob::new(
                content.clone(),
                ws.name.clone(),
                user.clone(),
                "gui",
                MessageKind::AgentNote,
                Role::Assistant,
            );
            conn.execute(
                PENDING_JOB_INSERT_SQL,
                pending_job_params(id, &job, &target, None, &db::now())
                    .expect("encode the note envelope"),
            )
            .await
            .expect("seed the note envelope");
            open_handover_record(id, &job, &target, None)
                .await
                .expect("open the note's record");
            crate::util::test::seed_session_row_with_identity(
                conn,
                &target,
                "user",
                &content,
                Some(turn),
                Some(id),
            )
            .await;
        }
        crate::util::test::seed_session_row_with_identity(
            conn,
            &target,
            "assistant",
            "the note's answer",
            Some("turn_note_answered"),
            None,
        )
        .await;
        let mut inbox = crate::agent::message_router::register_agent(&target);
        crate::workspace::store()
            .set_paused(&ws.name, true)
            .await
            .expect("freeze the workspace");
        assert_eq!(
            replay_pending_for_workspace(&ws.name)
                .await
                .expect("the paused replay"),
            0,
            "the frozen workspace keeps both note envelopes"
        );
        crate::workspace::store()
            .set_paused(&ws.name, false)
            .await
            .expect("resume the workspace");
        assert_eq!(
            replay_pending_for_workspace(&ws.name)
                .await
                .expect("the unpause replay"),
            1,
            "only the unanswered note is re-driven"
        );

        assert!(
            !pending_row_exists(&answered_id).await,
            "the answered note's envelope is reclaimed"
        );
        let (status, _, answer) = crate::util::test::record_row(&answered_id)
            .await
            .expect("the note's record stands");
        assert_eq!(status, crate::outcome::Outcome::Done.as_str());
        assert_eq!(answer.as_deref(), Some("the note's answer"));
        let delivered: i64 = conn
            .query_optional(
                "SELECT COUNT(*) FROM chat_history WHERE user_name = ?1 \
                 AND direction = 'agent' AND content = ?2",
                params![user.as_str(), "the note's answer"],
                |row| row.get::<i64>(0),
            )
            .await
            .expect("count the delivered answers")
            .unwrap_or(0);
        assert_eq!(
            delivered, 1,
            "the note-owned turn's answer is delivered exactly once"
        );
        let replayed = inbox
            .try_recv()
            .expect("the unanswered note is routed again on unpause");
        assert_eq!(replayed.kind, MessageKind::AgentNote);
        assert_eq!(replayed.pending_job_id.as_deref(), Some(frozen_id.as_str()));
        crate::agent::message_router::unregister_agent(&target);
        delete_pending_job(conn, &frozen_id)
            .await
            .expect("clean up");
        for id in [&answered_id, &frozen_id] {
            conn.execute("DELETE FROM jobs WHERE id = ?1", params![id.as_str()])
                .await
                .expect("clean up the note's record");
        }
    }

    /// A stopped chain's leftover step envelope is consumed on replay instead of lingering for
    /// ever.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn a_stopped_chain_step_is_consumed_on_replay() {
        crate::util::test::init_management_test_stores().await;
        let _ = crate::agent::message_router::init_global();
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("chain_stopped")
                .to_string_lossy(),
            &format!("chain_stopped_ws_{suffix}"),
        )
        .await;
        let branch_name = format!("stopped_step_{suffix}");
        let branch = crate::address::AgentAddress::worker_branch(branch_name.clone()).id();
        let chain = crate::launch::Chain {
            id: format!("stopped_chain_{suffix}"),
            task: "do the chain".to_string(),
            user: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "gui".to_string(),
            workspace: ws.name.clone(),
            inherited: None,
            current: crate::launch::Step {
                addressee: crate::tools::send::Addressee::WorkerBranch,
                place: None,
                branch: Some(branch_name.clone()),
                name: None,
                extract: None,
            },
            step: 1,
            next: Vec::new(),
            suppressed: false,
        };
        let record = crate::launch::record_id(&chain.id, chain.step);
        let content = "the stopped step's task".to_string();
        let mut launch = crate::util::test::worker_launch(&branch, &branch_name, None);
        launch.id = Some(record.clone());
        launch.workspace_name.clone_from(&ws.name);
        launch.user_name = crate::users::ADMIN_USER_NAME.to_string();
        launch.channel = "gui".to_string();
        launch.chain = Some(Box::new(chain.clone()));
        let mut job = AgentJob::new(
            content.clone(),
            ws.name.clone(),
            crate::users::ADMIN_USER_NAME,
            "gui",
            MessageKind::UserMessage,
            Role::Worker,
        );
        job.launch_id = Some(record.clone());
        job.launch_own = true;
        open_chain_record(&chain)
            .await
            .expect("the chain's record row");
        stop_chain_record(&chain.id, crate::agent::PAUSED_REASON)
            .await
            .expect("record the stop");
        let tx = conn.begin_tx().await.expect("begin the chain step seed");
        crate::launch_record::save_tx(&tx, &launch)
            .await
            .expect("save the chain step's launch");
        tx.execute(
            PENDING_JOB_INSERT_SQL,
            pending_job_params(&record, &job, "", Some(record.as_str()), &db::now())
                .expect("encode the envelope"),
        )
        .await
        .expect("seed the chain step's envelope");
        tx.commit().await.expect("commit the chain step seed");
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "user",
            &content,
            Some("turn_chain_stopped"),
            Some(&record),
        )
        .await;

        replay_pending_jobs_scoped(conn, &ws.name)
            .await
            .expect("the boot replay runs");

        assert!(
            !pending_row_exists(&record).await,
            "a stopped chain's step envelope is consumed"
        );
    }

    /// A message queued for the Assistant before its turn started survives a restart: boot replay
    /// hands the durable envelope to a fresh consumer.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn a_queued_assistant_message_survives_a_restart() {
        crate::util::test::init_management_test_stores().await;
        let _ = crate::agent::message_router::init_global();
        let conn = &crate::session::store().conn;
        let user = format!("restart_probe_{}", crate::generate_suffix());
        let workspace = crate::users::personal_workspace_name(&user);
        let target =
            crate::agent::message_router::user_message_agent_id(&user, Role::Assistant, &workspace);
        let mut first_rx = crate::agent::message_router::register_agent(&target);
        crate::agent::message_router::route_user_message_with_id(
            "hello after restart".to_string(),
            workspace.clone(),
            user.clone(),
            "gui".to_string(),
            Role::Assistant,
            Some("gui_target".to_string()),
            None,
        )
        .await
        .expect("route the user message");
        let queued = first_rx.try_recv().expect("the message is queued");
        let id = queued
            .pending_job_id
            .clone()
            .expect("the message has a durable envelope");
        assert!(
            pending_row_exists(&id).await,
            "the message is durable before its turn starts"
        );
        crate::agent::message_router::unregister_agent(&target);

        let mut second_rx = crate::agent::message_router::register_agent(&target);
        replay_pending_jobs_scoped(conn, &workspace)
            .await
            .expect("the boot replay runs");
        let replayed = second_rx
            .try_recv()
            .expect("the queued message is replayed");
        assert_eq!(replayed.content, "hello after restart");
        assert_eq!(replayed.pending_job_id.as_deref(), Some(id.as_str()));
        assert!(
            pending_row_exists(&id).await,
            "the envelope stays until the turn consumes it"
        );
        crate::agent::message_router::unregister_agent(&target);
        delete_pending_job(conn, &id).await.expect("clean up");
    }

    /// A note accepted for a running agent survives a restart: boot replay delivers it after the
    /// in-memory copy is gone.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn a_note_to_a_running_agent_survives_a_restart() {
        crate::util::test::init_management_test_stores().await;
        let _ = crate::agent::message_router::init_global();
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        // A folder outside the managed workspaces: a note to a branch inside one needs its pipeline.
        let ws = crate::workspace::test_ws(format!("/tmp/note_restart_{suffix}"));
        let branch = crate::address::AgentAddress::worker_branch(format!("noted_{suffix}")).id();
        crate::util::test::seed_session_metadata(conn, &branch, "worker", &ws.name).await;
        let running = crate::util::test::RunningAgent::register(
            &branch,
            Role::Worker,
            &ws,
            crate::work_unit::WorkUnit::Turn,
        );
        let mut inbox = crate::agent::message_router::register_agent(&branch);
        assert!(
            crate::agent::message_router::route_note(
                &branch,
                "analyst",
                "remember the ticket",
                None
            )
            .await
            .expect("the note is taken")
        );
        let note = inbox.try_recv().expect("the note is queued");
        let id = note
            .pending_job_id
            .clone()
            .expect("the note has a durable envelope");
        assert!(pending_row_exists(&id).await);
        drop(inbox);
        crate::agent::message_router::unregister_agent(&branch);
        drop(running);

        let mut restarted = crate::agent::message_router::register_agent(&branch);
        replay_pending_jobs_scoped(conn, &ws.name)
            .await
            .expect("the boot replay runs");
        let replayed = restarted.try_recv().expect("the note is replayed");
        assert_eq!(replayed.kind, MessageKind::AgentNote);
        assert!(replayed.content.contains("remember the ticket"));
        assert_eq!(replayed.pending_job_id.as_deref(), Some(id.as_str()));
        crate::agent::message_router::unregister_agent(&branch);
        delete_pending_job(conn, &id).await.expect("clean up");
    }

    /// A batched turn of queued messages and a mid-turn note delivers its answer once, through the
    /// turn's last owning message; the note never owns the answer and every envelope is reclaimed.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn a_batched_turn_delivers_its_answer_once_and_a_note_never_owns_it() {
        crate::util::test::init_management_test_stores().await;
        let _ = crate::channels::CHANNEL_REGISTRY.set(crate::channels::ChannelRegistry::default());
        let _ = crate::agent::message_router::init_global();
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let user = format!("batch_probe_{suffix}");
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("batch_turn")
                .to_string_lossy(),
            &format!("batch_turn_ws_{suffix}"),
        )
        .await;
        let target =
            crate::agent::message_router::user_message_agent_id(&user, Role::Assistant, &ws.name);
        let first_id = format!("batch_first_{suffix}");
        let second_id = format!("batch_second_{suffix}");
        let note_id = format!("batch_note_{suffix}");
        for (id, content, kind) in [
            (&first_id, "first queued message", MessageKind::UserMessage),
            (
                &second_id,
                "second queued message",
                MessageKind::UserMessage,
            ),
            (&note_id, "a mid-turn note", MessageKind::AgentNote),
        ] {
            let job = AgentJob::new(
                content,
                ws.name.clone(),
                user.clone(),
                "gui",
                kind,
                Role::Assistant,
            );
            conn.execute(
                PENDING_JOB_INSERT_SQL,
                pending_job_params(id, &job, &target, None, &db::now())
                    .expect("encode the envelope"),
            )
            .await
            .expect("seed the pending envelope");
            crate::util::test::seed_session_row_with_identity(
                conn,
                &target,
                "user",
                content,
                Some("turn_batch"),
                Some(id),
            )
            .await;
        }
        crate::util::test::seed_session_row_with_identity(
            conn,
            &target,
            "assistant",
            "the batched answer",
            Some("turn_batch"),
            None,
        )
        .await;

        replay_pending_jobs_scoped(conn, &ws.name)
            .await
            .expect("the boot replay runs");

        for id in [&first_id, &second_id, &note_id] {
            assert!(
                !pending_row_exists(id).await,
                "the turn's envelope {id} is reclaimed"
            );
        }
        let delivered: i64 = conn
            .query_optional(
                "SELECT COUNT(*) FROM chat_history WHERE user_name = ?1 \
                 AND direction = 'agent' AND content = ?2",
                params![user.as_str(), "the batched answer"],
                |row| row.get::<i64>(0),
            )
            .await
            .expect("count the delivered answers")
            .unwrap_or(0);
        assert_eq!(
            delivered, 1,
            "the batched turn's answer is delivered exactly once"
        );
    }

    /// A turn that continued past an intermediate answer keeps only its mid-turn note pending once
    /// the owning envelope was reclaimed; boot replay delivers the turn's final answer through
    /// that note exactly once.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn a_reclaimed_owner_does_not_block_a_mid_turn_notes_final_answer() {
        crate::util::test::init_management_test_stores().await;
        let _ = crate::channels::CHANNEL_REGISTRY.set(crate::channels::ChannelRegistry::default());
        let _ = crate::agent::message_router::init_global();
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let user = format!("reclaimed_owner_{suffix}");
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("reclaimed_owner")
                .to_string_lossy(),
            &format!("reclaimed_owner_ws_{suffix}"),
        )
        .await;
        let target =
            crate::agent::message_router::user_message_agent_id(&user, Role::Assistant, &ws.name);
        let owner_id = format!("reclaimed_owner_env_{suffix}");
        let note_id = format!("reclaimed_owner_note_{suffix}");
        let note = AgentJob::new(
            "a mid-turn note",
            ws.name.clone(),
            user.clone(),
            "gui",
            MessageKind::AgentNote,
            Role::Assistant,
        );
        conn.execute(
            PENDING_JOB_INSERT_SQL,
            pending_job_params(&note_id, &note, &target, None, &db::now())
                .expect("encode the note envelope"),
        )
        .await
        .expect("seed the note envelope");
        for (content, pending, note_flag) in [
            ("the first message", Some(owner_id.as_str()), 0_i64),
            ("a mid-turn note", Some(note_id.as_str()), 1_i64),
        ] {
            conn.execute(
                "INSERT INTO sessions (agent_id, role, content, created_at, turn_id, \
                 pending_job_id, note) VALUES (?1, 'user', ?2, ?3, 'turn_reclaimed', ?4, ?5)",
                params![
                    target.as_str(),
                    content,
                    db::now().as_str(),
                    pending,
                    note_flag
                ],
            )
            .await
            .expect("seed the turn's user row");
        }
        crate::util::test::seed_session_row_with_identity(
            conn,
            &target,
            "assistant",
            "the final answer",
            Some("turn_reclaimed"),
            None,
        )
        .await;

        replay_pending_jobs_scoped(conn, &ws.name)
            .await
            .expect("the boot replay runs");

        assert!(
            !pending_row_exists(&note_id).await,
            "the note envelope is reclaimed"
        );
        let delivered: i64 = conn
            .query_optional(
                "SELECT COUNT(*) FROM chat_history WHERE user_name = ?1 \
                 AND direction = 'agent' AND content = ?2",
                params![user.as_str(), "the final answer"],
                |row| row.get::<i64>(0),
            )
            .await
            .expect("count the delivered answer")
            .unwrap_or(0);
        assert_eq!(
            delivered, 1,
            "the final answer is delivered exactly once through the surviving note"
        );
    }

    /// A pending mid-turn note whose owning launch turn already landed is attached to that turn
    /// instead of routed as a standalone job.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn a_pending_mid_turn_note_attaches_to_its_interrupted_launch_turn() {
        crate::util::test::init_management_test_stores().await;
        let _ = crate::agent::message_router::init_global();
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("note_attach_turn")
                .to_string_lossy(),
            &format!("note_attach_turn_ws_{suffix}"),
        )
        .await;
        let branch_name = format!("attached_{suffix}");
        let branch = crate::address::AgentAddress::worker_branch(branch_name.clone()).id();
        let launch = crate::util::test::worker_launch_job(
            "do the branch's work",
            &ws.name,
            &branch,
            &branch_name,
            None,
        )
        .await;
        let launch_id = launch
            .launch_id
            .clone()
            .expect("the worker launch carries a launch id");
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "user",
            "do the branch's work",
            Some("turn_attach"),
            Some(&launch_id),
        )
        .await;
        let note_id = format!("attach_note_{suffix}");
        let note = AgentJob::new(
            "a mid-turn note",
            ws.name.clone(),
            crate::users::ADMIN_USER_NAME,
            "gui",
            MessageKind::AgentNote,
            Role::Worker,
        );
        conn.execute(
            PENDING_JOB_INSERT_SQL,
            pending_job_params(&note_id, &note, &branch, None, &db::now())
                .expect("encode the note envelope"),
        )
        .await
        .expect("seed the note envelope");
        let mut rx = crate::agent::message_router::register_agent(&branch);

        replay_pending_jobs_scoped(conn, &ws.name)
            .await
            .expect("the boot replay runs");

        assert!(
            !pending_row_exists(&note_id).await,
            "the attached note's envelope is reclaimed"
        );
        assert!(
            pending_row_exists(&launch_id).await,
            "the unanswered launch envelope stays for recovery"
        );
        assert!(
            rx.try_recv().is_err(),
            "the note is attached to its turn, never routed as a standalone job"
        );
        let attached: i64 = conn
            .query_optional(
                "SELECT COUNT(*) FROM sessions WHERE agent_id = ?1 AND role = 'user' \
                 AND pending_job_id = ?2 AND turn_id = 'turn_attach' AND note = 1",
                params![branch.as_str(), note_id.as_str()],
                |row| row.get::<i64>(0),
            )
            .await
            .expect("count the attached note row")
            .unwrap_or(0);
        assert_eq!(attached, 1, "the note joins the interrupted launch turn");
        crate::agent::message_router::unregister_agent(&branch);
        delete_pending_job(conn, &launch_id)
            .await
            .expect("clean up the launch envelope");
    }

    /// A mid-turn note in a worker branch's turn never queues a report of its own: the launch owns
    /// the turn's answer and its report is queued once, under the launch's record.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn a_mid_turn_note_never_queues_a_worker_report() {
        crate::util::test::init_management_test_stores().await;
        let _ = crate::agent::message_router::init_global();
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("note_worker_turn")
                .to_string_lossy(),
            &format!("note_worker_turn_ws_{suffix}"),
        )
        .await;
        let branch_name = format!("noted_{suffix}");
        let branch = crate::address::AgentAddress::worker_branch(branch_name.clone()).id();
        let content = "do the branch's work".to_string();
        let launch =
            crate::util::test::worker_launch_job(&content, &ws.name, &branch, &branch_name, None)
                .await;
        let launch_id = launch
            .launch_id
            .clone()
            .expect("the worker launch carries a launch id");
        let note_id = format!("worker_note_{suffix}");
        let note = AgentJob::new(
            "a mid-turn note",
            ws.name.clone(),
            crate::users::ADMIN_USER_NAME,
            "gui",
            MessageKind::AgentNote,
            Role::Worker,
        );
        conn.execute(
            PENDING_JOB_INSERT_SQL,
            pending_job_params(&note_id, &note, &branch, None, &db::now())
                .expect("encode the note envelope"),
        )
        .await
        .expect("seed the note envelope");
        crate::util::test::seed_session_metadata(conn, &branch, "worker", &ws.name).await;
        for (role, text, pending) in [
            ("user", content.as_str(), Some(launch_id.as_str())),
            ("user", "a mid-turn note", Some(note_id.as_str())),
            ("assistant", "the branch's answer", None),
        ] {
            crate::util::test::seed_session_row_with_identity(
                conn,
                &branch,
                role,
                text,
                Some("turn_worker_note"),
                pending,
            )
            .await;
        }
        let admin = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        let mut admin_rx = crate::agent::message_router::register_agent(&admin);

        replay_pending_jobs_scoped(conn, &ws.name)
            .await
            .expect("the boot replay runs");

        assert!(
            !pending_row_exists(&launch_id).await,
            "the answered launch is settled"
        );
        assert!(
            !pending_row_exists(&note_id).await,
            "the note's envelope is reclaimed"
        );
        assert!(
            !pending_row_exists(&crate::jobs::report_id(&note_id)).await,
            "a mid-turn note never queues a report of its own"
        );
        let report = crate::jobs::report_id(&launch_id);
        assert!(
            pending_row_exists(&report).await,
            "the launch's own report is queued"
        );
        let delivered = admin_rx.try_recv().expect("the report reaches the owner");
        assert!(delivered.content.contains("the branch's answer"));
        assert!(admin_rx.try_recv().is_err(), "the report is queued once");
        crate::agent::message_router::unregister_agent(&admin);
        delete_pending_job(conn, &report).await.expect("clean up");
    }

    /// A note-only worker turn recovered without its launch envelope reports under the note's own
    /// deterministic record, so a crash between delivery and confirmation cannot duplicate it.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn a_recovered_note_only_worker_turn_reports_under_its_deterministic_record() {
        crate::util::test::init_management_test_stores().await;
        let _ = crate::agent::message_router::init_global();
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("note_only_worker")
                .to_string_lossy(),
            &format!("note_only_worker_ws_{suffix}"),
        )
        .await;
        let branch_name = format!("noted_only_{suffix}");
        let branch = crate::address::AgentAddress::worker_branch(branch_name.clone()).id();
        let launch =
            crate::util::test::worker_launch_job("the work", &ws.name, &branch, &branch_name, None)
                .await;
        let launch_id = launch
            .launch_id
            .clone()
            .expect("the worker launch carries a launch id");
        crate::util::test::seed_session_metadata(conn, &branch, "worker", &ws.name).await;
        conn.execute(
            "UPDATE session_metadata SET launch_id = ?2 WHERE agent_id = ?1",
            params![branch.as_str(), launch_id.as_str()],
        )
        .await
        .expect("point the branch session at its launch");
        delete_pending_job(conn, &launch_id)
            .await
            .expect("the launch envelope is already gone");
        let note_id = format!("note_only_worker_note_{suffix}");
        let note = AgentJob::new(
            "a note that owns the turn",
            ws.name.clone(),
            crate::users::ADMIN_USER_NAME,
            "gui",
            MessageKind::AgentNote,
            Role::Worker,
        );
        conn.execute(
            PENDING_JOB_INSERT_SQL,
            pending_job_params(&note_id, &note, &branch, None, &db::now())
                .expect("encode the note envelope"),
        )
        .await
        .expect("seed the note envelope");
        conn.execute(
            "INSERT INTO sessions \
             (agent_id, role, content, created_at, turn_id, pending_job_id, note) \
             VALUES (?1, 'user', 'a note that owns the turn', ?2, 'turn_note_only', ?3, 1)",
            params![branch.as_str(), db::now(), note_id.as_str()],
        )
        .await
        .expect("seed the note row");
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "assistant",
            "the note-only answer",
            Some("turn_note_only"),
            None,
        )
        .await;
        let admin = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        let mut admin_rx = crate::agent::message_router::register_agent(&admin);

        replay_pending_jobs_scoped(conn, &ws.name)
            .await
            .expect("the boot replay runs");

        assert!(
            !pending_row_exists(&note_id).await,
            "the note envelope is settled once its report is queued"
        );
        let report = report_id(&note_id);
        assert!(
            pending_row_exists(&report).await,
            "the report is queued under the note's deterministic record"
        );
        let delivered = admin_rx.try_recv().expect("the report reaches the owner");
        assert!(delivered.content.contains("the note-only answer"));
        crate::agent::message_router::unregister_agent(&admin);
        delete_pending_job(conn, &report).await.expect("clean up");
    }

    /// An unanswered branch launch cut by a workspace freeze is re-routed when the workspace is
    /// unpaused, instead of waiting for dead-session recovery.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn an_unpause_re_routes_an_unanswered_branch_launch() {
        crate::util::test::init_management_test_stores().await;
        let _ = crate::agent::message_router::init_global();
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("unpause_branch")
                .to_string_lossy(),
            &format!("unpause_branch_ws_{suffix}"),
        )
        .await;
        let branch_name = format!("unpaused_{suffix}");
        let branch = crate::address::AgentAddress::worker_branch(branch_name.clone()).id();
        let content = "finish the frozen work".to_string();
        let launch =
            crate::util::test::worker_launch_job(&content, &ws.name, &branch, &branch_name, None)
                .await;
        let launch_id = launch
            .launch_id
            .clone()
            .expect("the worker launch carries a launch id");
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "user",
            &content,
            Some("turn_unpaused_branch"),
            Some(&launch_id),
        )
        .await;
        let mut inbox = crate::agent::message_router::register_agent(&branch);

        crate::workspace::store()
            .set_paused(&ws.name, true)
            .await
            .expect("freeze the workspace");
        assert_eq!(
            replay_pending_for_workspace(&ws.name)
                .await
                .expect("the paused replay"),
            0,
            "the paused workspace keeps its launch envelope"
        );
        crate::workspace::store()
            .set_paused(&ws.name, false)
            .await
            .expect("resume the workspace");
        assert_eq!(
            replay_pending_for_workspace(&ws.name)
                .await
                .expect("the resumed replay"),
            1,
            "the unpaused workspace re-routes the unanswered launch"
        );
        assert!(
            inbox.try_recv().is_ok(),
            "the unanswered launch is routed again"
        );

        crate::agent::message_router::unregister_agent(&branch);
        delete_pending_job(conn, &launch_id)
            .await
            .expect("clean up the launch envelope");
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
            &SpawnChild::Analyze,
            Dispatch::default(),
        )
        .await
        .expect("the step's row");
        let mut answer = crate::agent::message_router::admin_assistant_job(
            "<worker-report>the chain's final answer</worker-report>".to_string(),
            MessageKind::ImplementResult,
            None,
        );
        let target = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        crate::agent::message_router::persist_and_stamp(&mut answer, report_id(&step), &target)
            .await
            .expect("the queued answer");

        delete_chain_step(&step).await.expect("consume the step");

        assert!(
            envelope_wanted(&answer).await,
            "the step's row is gone and its answer is still the asker's"
        );
    }

    #[serial_test::serial(handover_records)]
    #[tokio::test]
    async fn a_delegated_round_does_not_inherit_the_branch_suppression() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let launch_id = format!("suppressed_round_launch_{suffix}");
        let mut launch = crate::util::test::launch(Role::Custom, &format!("role_writer:{suffix}"));
        launch.id = Some(launch_id.clone());
        launch.suppressed = true;
        let job_id = format!("suppressed_round_job_{suffix}");
        spawn_job(
            conn,
            &job_id,
            "analyze it",
            "ws",
            "admin",
            "gui",
            Role::Custom,
            &[],
            &SpawnChild::Analyze,
            Dispatch {
                launch_id: launch.id.as_deref(),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        crate::launch_record::save(conn, &launch).await.unwrap();
        let caller = job_caller(conn, &job_id)
            .await
            .unwrap()
            .expect("the job caller");
        assert!(
            !caller.custom_launch.expect("the caller launch").suppressed,
            "the delegated round keeps its own non-suppressed delivery"
        );
        conn.execute("DELETE FROM jobs WHERE id = ?1", params![job_id.as_str()])
            .await
            .unwrap();
        crate::launch_record::purge_orphans(conn).await.unwrap();
    }

    #[serial_test::serial(handover_records, drain)]
    #[tokio::test]
    async fn a_legacy_urgent_pending_envelope_replays_and_delivers() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let workspace = format!("legacy_urgent_ws_{suffix}");
        let target = crate::agent::message_router::user_message_agent_id(
            crate::users::ADMIN_USER_NAME,
            Role::Engineer,
            &workspace,
        );
        let mut rx = crate::agent::message_router::register_agent(&target);
        let job = AgentJob::new(
            "legacy urgent message",
            &workspace,
            crate::users::ADMIN_USER_NAME,
            "gui",
            MessageKind::UserMessage,
            Role::Engineer,
        );
        let mut envelope = serde_json::to_value(&job).expect("encode the envelope");
        envelope["urgent"] = serde_json::json!(true);
        let id = format!("legacy_urgent_{suffix}");
        let now = db::now();
        conn.execute(
            PENDING_JOB_INSERT_SQL,
            crate::db::params![
                id.as_str(),
                target.as_str(),
                Option::<String>::None,
                Option::<String>::None,
                envelope.to_string(),
                now.as_str()
            ],
        )
        .await
        .expect("seed the legacy envelope");

        let replayed = replay_pending_jobs_scoped(conn, &workspace)
            .await
            .expect("the replay runs");

        assert_eq!(replayed, 1, "the legacy envelope is replayed");
        let received = rx.try_recv().expect("the legacy message is delivered");
        assert_eq!(received.content, "legacy urgent message");
        assert_eq!(received.pending_job_id.as_deref(), Some(id.as_str()));
        assert!(
            !serde_json::to_string(&received)
                .expect("encode")
                .contains("\"urgent\""),
            "the removed urgent mark is never written again"
        );
        crate::agent::message_router::unregister_agent(&target);
        delete_pending_job(conn, &id)
            .await
            .expect("clean up the replayed row");
    }

    /// A stage turn's mid-turn note neither owns nor delivers the stage's internal answer, and an
    /// unanswered stage turn takes its pending note into the same turn instead of routing it
    /// standalone.
    #[serial_test::serial(recover_from_restart, handover_records)]
    #[tokio::test]
    async fn a_stage_turns_note_never_delivers_the_stage_answer_and_attaches_when_unanswered() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("stage_note_turn")
                .to_string_lossy(),
            &format!("stage_note_ws_{suffix}"),
        )
        .await;
        let stage =
            crate::jobs::stage_session_id(&format!("ticket_{suffix}"), Role::Engineer.as_str());
        let user = format!("stage_note_user_{suffix}");
        let round = format!("stage_round_{suffix}");
        crate::util::test::seed_session_row_with_round(
            conn,
            &stage,
            "user",
            "stage task",
            Some("turn_stage_answered"),
            Some(&round),
        )
        .await;
        let answered_note = format!("stage_note_answered_{suffix}");
        let note_job = AgentJob::new(
            "a mid-turn note",
            &ws.name,
            user.clone(),
            "gui",
            MessageKind::AgentNote,
            Role::Assistant,
        );
        conn.execute(
            PENDING_JOB_INSERT_SQL,
            pending_job_params(&answered_note, &note_job, &stage, None, &db::now())
                .expect("encode the note envelope"),
        )
        .await
        .expect("seed the note envelope");
        crate::util::test::seed_session_row_with_identity(
            conn,
            &stage,
            "user",
            "a mid-turn note",
            Some("turn_stage_answered"),
            Some(&answered_note),
        )
        .await;
        crate::util::test::seed_session_row_with_identity(
            conn,
            &stage,
            "assistant",
            "stage internal answer",
            Some("turn_stage_answered"),
            None,
        )
        .await;

        replay_pending_jobs_scoped(conn, &ws.name)
            .await
            .expect("the boot replay runs");
        assert!(
            !pending_row_exists(&answered_note).await,
            "the note envelope is reclaimed"
        );
        let delivered: i64 = conn
            .query_optional(
                "SELECT COUNT(*) FROM chat_history WHERE content = ?1",
                params!["stage internal answer"],
                |row| row.get::<i64>(0),
            )
            .await
            .expect("count the delivered answers")
            .unwrap_or(0);
        assert_eq!(
            delivered, 0,
            "the stage's internal answer is never delivered through its mid-turn note"
        );

        crate::util::test::seed_session_row_with_round(
            conn,
            &stage,
            "user",
            "second stage task",
            Some("turn_stage_unanswered"),
            Some(&format!("stage_round2_{suffix}")),
        )
        .await;
        let pending_note = format!("stage_note_pending_{suffix}");
        let pending_job = AgentJob::new(
            "a pending note",
            &ws.name,
            user,
            "gui",
            MessageKind::AgentNote,
            Role::Assistant,
        );
        conn.execute(
            PENDING_JOB_INSERT_SQL,
            pending_job_params(&pending_note, &pending_job, &stage, None, &db::now())
                .expect("encode the note envelope"),
        )
        .await
        .expect("seed the pending note");
        replay_pending_jobs_scoped(conn, &ws.name)
            .await
            .expect("the second boot replay runs");
        assert!(
            !pending_row_exists(&pending_note).await,
            "the attached note envelope is reclaimed"
        );
        let rows = conn
            .query(
                "SELECT content FROM sessions WHERE agent_id = ?1 AND role = 'user' ORDER BY id",
                params![stage.as_str()],
            )
            .await
            .expect("read the stage session");
        let contents: Vec<String> = rows
            .iter()
            .filter_map(|row| row.get::<String>(0).ok())
            .collect();
        assert!(
            contents
                .iter()
                .any(|content| content.contains("a pending note")),
            "the pending note joins the unanswered stage turn: {contents:?}"
        );
    }

    /// A recovered extract launch delivers the schema's JSON and stores that same transformed
    /// answer on its record, not the raw persisted text.
    #[serial_test::serial(recover_from_restart, handover_records, provider)]
    #[tokio::test]
    async fn a_recovered_extract_launch_delivers_and_stores_the_json_answer() {
        crate::util::test::init_management_test_stores().await;
        let _ = crate::agent::message_router::init_global();
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("extract_replay")
                .to_string_lossy(),
            &format!("extract_replay_ws_{suffix}"),
        )
        .await;
        let admin = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        let mut admin_rx = crate::agent::message_router::register_agent(&admin);
        let branch = crate::address::AgentAddress::worker_branch(format!("extract_{suffix}")).id();
        let record = format!("extract_record_{suffix}");
        let mut job = AgentJob::new(
            "extract task",
            &ws.name,
            crate::users::ADMIN_USER_NAME,
            "gui",
            MessageKind::UserMessage,
            Role::Worker,
        );
        let mut launch = crate::util::test::launch(Role::Worker, &branch);
        launch.id = Some(record.clone());
        launch.identifier = Some(format!("extract_{suffix}"));
        launch.workspace_name.clone_from(&ws.name);
        launch.user_name = crate::users::ADMIN_USER_NAME.to_string();
        launch.channel = "gui".to_string();
        launch.extract = Some(
            crate::extract::Extract::from_text(
                r#"{"type":"object","properties":{"a":{"type":"string"}}}"#,
            )
            .expect("the schema is accepted"),
        );
        job.launch_id = Some(record.clone());
        job.launch_own = true;
        crate::util::test::save_launch_with_pending(&launch, &record, "", &job, Some(&record))
            .await;
        crate::util::test::seed_session_metadata(conn, &branch, "worker", &ws.name).await;
        open_handover_record(&record, &job, &branch, Some(&record))
            .await
            .expect("open the launch's record");
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "user",
            "extract task",
            Some("turn_extract"),
            Some(&record),
        )
        .await;
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "assistant",
            "the raw answer",
            Some("turn_extract"),
            None,
        )
        .await;
        let fake = std::sync::Arc::new(crate::util::test::FakeProvider::new().ok(r#"{"a":"one"}"#));
        let _provider_guard = crate::util::test::install_fake_provider(fake);

        settle_interrupted_records().await;
        replay_pending_jobs_scoped(conn, &ws.name)
            .await
            .expect("the boot replay runs");

        assert!(!pending_row_exists(&record).await);
        let report = report_id(&record);
        assert!(pending_row_exists(&report).await);
        let delivered = admin_rx.try_recv().expect("the report reaches the owner");
        assert!(
            delivered.content.contains(r#"{"a":"one"}"#),
            "the report carries the transformed JSON: {}",
            delivered.content
        );
        let (status, _, stored) = crate::util::test::record_row(&record)
            .await
            .expect("the launch record stands");
        assert_eq!(status, Outcome::Done.as_str());
        assert_eq!(
            stored.as_deref(),
            Some(r#"{"a":"one"}"#),
            "the record stores the delivered JSON, not the raw answer"
        );
        crate::agent::message_router::unregister_agent(&admin);
        delete_pending_job(conn, &report).await.expect("clean up");
    }

    /// A suppressed extract launch still stores the schema's transformed JSON on recovery, like
    /// the live path, while delivering nothing to the asker.
    #[serial_test::serial(recover_from_restart, handover_records, provider)]
    #[tokio::test]
    async fn a_suppressed_extract_launch_stores_the_transformed_answer_on_recovery() {
        crate::util::test::init_management_test_stores().await;
        let _ = crate::agent::message_router::init_global();
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let branch =
            crate::address::AgentAddress::worker_branch(format!("suppressed_extract_{suffix}"))
                .id();
        let record = format!("suppressed_extract_record_{suffix}");
        let job = AgentJob::new(
            "extract task",
            "ws",
            crate::users::ADMIN_USER_NAME,
            "gui",
            MessageKind::UserMessage,
            Role::Worker,
        );
        let mut launch = crate::util::test::launch(Role::Worker, &branch);
        launch.id = Some(record.clone());
        launch.workspace_name = "ws".to_string();
        launch.user_name = crate::users::ADMIN_USER_NAME.to_string();
        launch.channel = "gui".to_string();
        launch.suppressed = true;
        launch.extract = Some(
            crate::extract::Extract::from_text(
                r#"{"type":"object","properties":{"a":{"type":"string"}}}"#,
            )
            .expect("the schema is accepted"),
        );
        open_handover_record(&record, &job, &branch, Some(&record))
            .await
            .expect("open the launch's record");
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "user",
            "extract task",
            Some("turn_suppressed_extract"),
            Some(&record),
        )
        .await;
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "assistant",
            "the raw answer",
            Some("turn_suppressed_extract"),
            None,
        )
        .await;
        let fake = std::sync::Arc::new(crate::util::test::FakeProvider::new().ok(r#"{"a":"one"}"#));
        let _provider_guard = crate::util::test::install_fake_provider(fake);

        let outcome = reconcile_answered_launch(conn, &branch, &record, &launch).await;
        assert!(matches!(outcome, LaunchReconcile::Settled));
        let (status, _, stored) = crate::util::test::record_row(&record)
            .await
            .expect("the launch record stands");
        assert_eq!(status, Outcome::Done.as_str());
        assert_eq!(
            stored.as_deref(),
            Some(r#"{"a":"one"}"#),
            "the suppressed record stores the transformed JSON, not the raw answer"
        );
        assert!(
            !pending_row_exists(&report_id(&record)).await,
            "a suppressed launch delivers no report"
        );
    }
}
