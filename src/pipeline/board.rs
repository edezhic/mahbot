//! Ticket/board system — Turso-backed task management.

use crate::db::{self, IntoParams, TxGuard, Value};
use anyhow::{Context, Result};
use chrono::{Duration, Utc};
use futures_util::future::join_all;
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::sync::LazyLock;
use tracing::{debug, info, warn};

crate::define_store! {
    pub static BOARD: BoardStore,
    post_open = after_open,
    expect = "BOARD not initialized — call init_all_stores() first",
}

/// Background task: auto-archive cancelled tickets older than 1 hour.
pub async fn run_archive_cancelled_loop() {
    let interval = std::time::Duration::from_mins(5);

    loop {
        if !crate::shutdown::sleep_or_shutdown_or_drain(interval).await {
            break;
        }

        let Some(board) = BOARD.get() else {
            warn!("Archive cancelled loop: board not initialized");
            continue;
        };

        match board.archive_stale_cancelled(CANCELLED_ARCHIVE_HOURS).await {
            Ok(n) if n > 0 => info!(count = n, "Archived stale cancelled tickets"),
            Ok(_) => debug!("Archive cancelled loop: no stale tickets"),
            Err(e) => warn!(error = %e, "Archive cancelled loop failed"),
        }
    }
}

/// Stale-cancelled archival window (hours), used by [`run_archive_cancelled_loop`].
const CANCELLED_ARCHIVE_HOURS: i64 = 1;

/// The acting identity for pipeline-driven phase transitions; stage finalizations, supersede
/// cancels and the manual tool/GUI paths write role labels or `"user"` instead.
///
/// Invariant: every phase-changing UPDATE on `tickets` writes `last_transition_actor` in the same
/// statement — the chronicle materializer reads the CDC after-row, so a stale column misattributes
/// the *previous* actor.
///
/// Invariant: a finished (`done`) ticket's phase is immutable: every phase statement whose source
/// could be `done` carries `phase <> 'done'` (writing `done` onto a `done` ticket is not a
/// transition and stays allowed). Keep any new phase writer inside this rule.
pub(crate) const PIPELINE_ACTOR: &str = "pipeline";

// Column definitions for ticket SELECT/RETURNING queries.
crate::columns! {
    TICKET_COLUMNS [TICKET] {
        ID                     => "id",
        TITLE                  => "title",
        DESCRIPTION            => "description",
        PHASE                  => "phase",
        WORKSPACE_NAME         => "workspace_name",
        CREATED_AT             => "created_at",
        UPDATED_AT             => "updated_at",
        PREREQUISITES          => "prerequisites",
        SUPERSEDES             => "supersedes",
        SUPERSEDED_BY          => "superseded_by",
        COMMIT_HASH            => "commit_hash",
        LINES_ADDED            => "lines_added",
        LINES_REMOVED          => "lines_removed",
        REPORTER               => "reporter",
        IS_ARCHIVED            => "is_archived",
        PRIORITY               => "priority",
        LABEL                  => "label",
        REVIEWED_HEAD          => "reviewed_head",
        REVIEWED_TREE          => "reviewed_tree",
        DONE_AT                => "done_at",
        BOUNCE_COUNT           => "bounce_count",
    }
}

// Comment SELECT columns: `id` and `ticket_id` are excluded because no consumer reads them.
crate::columns! {
    COMMENT_COLUMNS [COMMENT] {
        ROLE       => "role",
        ROLE_NAME  => "role_name",
        CONTENT    => "content",
        CREATED_AT => "created_at",
    }
}

/// Phases holding exclusive pipeline occupancy per workspace — one ticket at a time through
/// development, verification and sanitation. [`TicketPhase::Analysis`] is deliberately excluded
/// because analysis rounds run in parallel with the development pipeline; [`TicketPhase::Failed`]
/// is excluded too and parks claims through its own predicate in [`claim_candidate_where`].
const PIPELINE_OCCUPIED_PHASES: &[TicketPhase] = &[
    TicketPhase::InDevelopment,
    TicketPhase::Verification,
    TicketPhase::InSanitation,
];

/// The four phases the poll loop drives with phase jobs, in dispatch order.
pub(crate) const WORKING_PHASES: &[TicketPhase] = &[
    TicketPhase::Analysis,
    TicketPhase::InDevelopment,
    TicketPhase::Verification,
    TicketPhase::InSanitation,
];

/// Phases that unblock dependent tickets: on entering one, dependents become claimable;
/// [`TicketPhase::Failed`] is deliberately excluded — a failure blocks its dependents until
/// manual intervention. [`TicketPhase::is_unblocking`] delegates here, so a phase added to this
/// set is picked up automatically.
const UNBLOCKING_PHASES: &[TicketPhase] = &[TicketPhase::Done, TicketPhase::Cancelled];

/// Terminal phases — a ticket in one of these can no longer be claimed.
const TERMINAL_PHASES: &[TicketPhase] = &[
    TicketPhase::Done,
    TicketPhase::Cancelled,
    TicketPhase::Failed,
];

/// Produces an SQL fragment listing phases as quoted, comma-separated strings.
///
/// # Precondition
///
/// The slice must be non-empty: an empty one yields `WHERE phase IN ()`, invalid SQL.
fn phase_list_sql_fragment(phases: &[TicketPhase]) -> String {
    phases
        .iter()
        .map(|p| format!("'{}'", p.as_ref()))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The claim-candidate eligibility predicate, shared by the claim UPDATE and its probe. Only
/// Backlog→Analysis applies the [`BACKLOG_CLAIM_GRACE`] cutoff, only Queued→InDevelopment the
/// occupancy and failed-sibling gates. `?{base}` source phase, `?{base+1}` workspace, `?{base+2}`
/// grace cutoff.
fn claim_candidate_where(base: usize, source: TicketPhase) -> String {
    let mut parts = vec![
        format!("t1.phase = ?{base}"),
        format!("t1.workspace_name = ?{}", base + 1),
        "t1.is_archived = 0".to_string(),
    ];
    if source == TicketPhase::Backlog {
        parts.push(format!("t1.created_at <= ?{}", base + 2));
    }
    if source == TicketPhase::Queued {
        parts.push(format!(
            "NOT EXISTS (SELECT 1 FROM tickets t2 \
                WHERE t2.workspace_name = t1.workspace_name \
                AND t2.phase IN ({}) \
                AND t2.is_archived = 0 \
                AND t2.id != t1.id)",
            phase_list_sql_fragment(PIPELINE_OCCUPIED_PHASES),
        ));
        // A failed ticket awaiting triage parks the workspace until it is cancelled or superseded;
        // Failed is deliberately NOT in [`PIPELINE_OCCUPIED_PHASES`], so the gate lives here.
        parts.push(format!(
            "NOT EXISTS (SELECT 1 FROM tickets t2 WHERE {})",
            failed_sibling_rows_where("t1.workspace_name", "t1.id"),
        ));
    }
    parts.push(format!(
        "NOT EXISTS ( \
            SELECT 1 FROM json_each(t1.prerequisites) AS je \
            JOIN tickets t_pre ON t_pre.id = je.value \
            WHERE t_pre.phase NOT IN ({}) \
         )",
        phase_list_sql_fragment(UNBLOCKING_PHASES),
    ));
    parts.join(" AND ")
}

/// The rows that park a workspace's queue: its non-archived `failed` tickets other than
/// `candidate`. One builder feeds both the claim's gate and the advisory.
fn failed_sibling_rows_where(workspace: &str, candidate: &str) -> String {
    format!(
        "workspace_name = {workspace} \
         AND phase = '{}' \
         AND is_archived = 0 \
         AND id != {candidate}",
        TicketPhase::Failed.as_ref(),
    )
}

fn parse_prereqs(raw: &str) -> Result<Vec<String>> {
    serde_json::from_str(raw).with_context(|| {
        let preview = crate::util::truncate(raw, 200);
        format!("Corrupt prerequisites JSON in database: {preview}")
    })
}

/// Bundled parameters for ticket creation, avoiding parameter explosion across its three callers.
#[derive(Debug, Clone)]
pub(crate) struct TicketParams {
    pub title: String,
    pub description: String,
    pub workspace_name: String,
    pub phase: TicketPhase,
    pub prerequisites: Vec<String>,
    pub reporter: String,
    pub priority: i64,
    pub label: TicketLabel,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TicketComment {
    pub role: String,
    /// The custom role that left the comment, snapshotted at work time; `None` is the shipped role.
    pub role_name: Option<String>,
    pub content: String,
    pub created_at: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Ticket {
    pub id: String,
    pub title: String,
    pub description: String,
    pub phase: TicketPhase,
    pub workspace_name: String,
    pub created_at: String,
    pub updated_at: String,
    pub comments: Vec<TicketComment>,
    /// IDs of tickets that must be completed before this one can be claimed.
    pub prerequisites: Vec<String>,
    /// ID of the ticket this one supersedes; the superseded ticket is cancelled atomically at
    /// creation.
    pub supersedes: Option<String>,
    /// ID of the ticket that supersedes this one. Purely informational — never drives logic.
    pub superseded_by: Option<String>,
    /// Full commit SHA (40 hex chars), `None` if no commit recorded.
    pub commit_hash: Option<String>,
    pub lines_added: Option<i64>,
    pub lines_removed: Option<i64>,
    /// Creator/tool identity, set at construction; the GUI renders a role name as its label.
    pub reporter: String,
    /// Whether this ticket has been archived (hidden from normal listings).
    pub is_archived: bool,
    pub priority: i64,
    /// Classification label, fixed at creation; prefixes every pipeline commit.
    pub label: TicketLabel,
    /// HEAD hash of the content the reviewers were handed (`verification::record_reviewed_base`);
    /// the skip-gate uses it to detect brand-new content.
    pub reviewed_head: Option<String>,
    /// The working tree identity of the same content: what a `git add -A` would have staged.
    pub reviewed_tree: Option<String>,
    /// Exact completion timestamp: set on transition to Done and never cleared. `None` for tickets
    /// that never reached Done.
    pub done_at: Option<String>,
    /// Bounces back into development; drives the circuit breaker (max 10). Engineer hard failures
    /// are pause-only.
    pub bounce_count: i64,
}

/// Limits for the shortened ticket view: description, each comment, and newest comments kept whole.
const DETAILED_DESC_MAX_CHARS: usize = 500;
const DETAILED_COMMENT_MAX_CHARS: usize = 200;
const DETAILED_LAST_N_FULL: usize = 3;

impl Ticket {
    /// Whether the maintainer filed this ticket — the workspace-cleanup tickets only it creates.
    #[must_use]
    pub(crate) fn filed_by_maintainer(&self) -> bool {
        self.reporter == crate::Role::Maintainer.as_str()
    }

    /// Short single-line display for agent-facing listings: `" [{reporter}] [{phase}] {id}:
    /// {title}"`, no trailing newline.
    #[must_use]
    pub fn short_display(&self) -> String {
        format!(
            "  [{}] [{}] {}: {}",
            self.reporter, self.phase, self.id, self.title
        )
    }

    /// Detailed multi-line display for [`GetTicketTool`](crate::tools::ticket::GetTicketTool):
    /// every field plus [`Self::format_comments`], with `commit_hash` and the line counts omitted.
    ///
    /// The result can be arbitrarily large; `GetTicketTool` uses
    /// [`Self::detailed_display_limited`], and `preserve_full_output` disables the default ~5 KB
    /// tool-output truncation for it. Agent tool calls depend on this exact format.
    #[must_use]
    pub fn detailed_display(&self) -> String {
        let mut out = self.header(&self.description);
        out.push_str(&self.format_comments());
        out
    }

    /// A truncated [`Self::detailed_display`]: description and comments capped (with a trailing
    /// ellipsis), except the newest [`DETAILED_LAST_N_FULL`]. Header metadata is never truncated.
    #[must_use]
    pub(crate) fn detailed_display_limited(&self) -> String {
        let description = crate::util::truncate(&self.description, DETAILED_DESC_MAX_CHARS);
        let mut out = self.header(&description);
        out.push_str(
            &self.format_comments_limited(DETAILED_COMMENT_MAX_CHARS, DETAILED_LAST_N_FULL),
        );
        out
    }

    #[must_use]
    fn header(&self, description: &str) -> String {
        let mut out = format!(
            "Ticket: {id}\n\
             Title: {title}\n\
             Description: {description}\n\
             Phase: {phase}\n\
             Reporter: {reporter}\n\
             Workspace: {workspace}\n\
             Created: {created}\n\
             Updated: {updated}\n\
             Priority: P{priority}\n",
            id = self.id,
            title = self.title,
            description = description,
            phase = self.phase,
            reporter = self.reporter,
            workspace = self.workspace_name,
            created = self.created_at,
            updated = self.updated_at,
            priority = self.priority,
        );
        if let Some(ref s) = self.supersedes {
            let _ = writeln!(out, "Supersedes: {s}");
        }
        if let Some(ref s) = self.superseded_by {
            let _ = writeln!(out, "Superseded by: {s}");
        }
        if !self.prerequisites.is_empty() {
            let _ = writeln!(out, "Prerequisites: {}", self.prerequisites.join(", "));
        }
        if self.is_archived {
            out.push_str("Archived: yes\n");
        }
        out
    }

    /// Comments as a `"Comments:"` block for [`crate::tools::ticket::GetTicketTool`], or
    /// `"Comments:\n (no comments)"`.
    #[must_use]
    fn format_comments(&self) -> String {
        self.format_comments_limited(usize::MAX, self.comments.len())
    }

    /// Like [`Self::format_comments`], but caps each comment at `max_chars` except the newest
    /// `last_n_full`.
    #[must_use]
    fn format_comments_limited(&self, max_chars: usize, last_n_full: usize) -> String {
        let mut s = String::from("Comments:");
        if self.comments.is_empty() {
            s.push_str("\n  (no comments)");
        } else {
            let n = self.comments.len();
            for (i, c) in self.comments.iter().enumerate() {
                let content = if i + last_n_full < n {
                    crate::util::truncate(&c.content, max_chars)
                } else {
                    c.content.clone()
                };
                s.push_str(&Self::comment_line(c, &content));
            }
        }
        s
    }

    /// A single comment line: `"\n  [{author}] ({timestamp}): {content}"`. Timestamps are cut to
    /// seconds (`[..19]`), with a `min()` guard for abnormally short strings.
    #[must_use]
    fn comment_line(c: &TicketComment, content: &str) -> String {
        let end = 19.min(c.created_at.len());
        let ts = &c.created_at[..end];
        let author = c.role_name.as_deref().unwrap_or(&c.role);
        format!("\n  [{author}] ({ts}): {content}")
    }
}

/// The single classification label every ticket carries: `feat` for a new capability, `fix` for a
/// repair, `maint` for everything else.
///
/// Stated once at creation and never updated. Prefixed to every pipeline commit subject and stored
/// as lowercase snake_case matching the DB column values.
#[derive(Debug, Clone, Copy, PartialEq, strum::Display, strum::AsRefStr, strum::EnumIter)]
#[strum(serialize_all = "snake_case")]
pub enum TicketLabel {
    Feat,
    Fix,
    Maint,
}

impl TicketLabel {
    /// The tag every pipeline commit subject starts with — `[feat] `, `[fix] ` or `[maint] `,
    /// before the title.
    #[must_use]
    pub(crate) fn commit_prefix(self) -> String {
        format!("[{self}] ")
    }
}

/// Valid label names, pre-computed once for the refusal message.
static ALL_TICKET_LABEL_NAMES: LazyLock<String> = LazyLock::new(|| {
    <TicketLabel as strum::IntoEnumIterator>::iter()
        .map(|label| label.to_string())
        .collect::<Vec<_>>()
        .join(", ")
});

impl std::str::FromStr for TicketLabel {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        <TicketLabel as strum::IntoEnumIterator>::iter()
            .find(|label| label.as_ref() == s)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Invalid ticket label '{s}'. Valid labels: {}",
                    *ALL_TICKET_LABEL_NAMES
                )
            })
    }
}

/// Lowercase snake_case strings matching the DB column values. `strum` derives Display, `AsRefStr`
/// (the borrow-side token), `IntoStaticStr` (the same strings with a `'static` lifetime — the
/// `jobs.kind` vocabulary) and `EnumIter`; `FromStr` is manual for user-friendly error messages.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Serialize,
    strum::Display,
    strum::AsRefStr,
    strum::IntoStaticStr,
    strum::EnumIter,
)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub enum TicketPhase {
    Backlog,
    Analysis,
    /// Waiting for Manager review; no agent picks it up.
    Planning,
    Queued,
    InDevelopment,
    InSanitation,
    /// Reviewers and the single functional tester run concurrently on one phase job, alongside the
    /// workspace's own project commands.
    Verification,
    /// Finished for good: the phase is immutable — only archiving remains.
    Done,
    Cancelled,
    Failed,
}

impl TicketPhase {
    /// Whether the phase unblocks dependent tickets (`Done`, `Cancelled`); [`TicketPhase::Failed`]
    /// is deliberately excluded.
    #[must_use]
    pub fn is_unblocking(&self) -> bool {
        UNBLOCKING_PHASES.contains(self)
    }

    /// Whether the phase is terminal — such a ticket can no longer be claimed.
    #[must_use]
    pub fn is_terminal(&self) -> bool {
        TERMINAL_PHASES.contains(self)
    }

    #[must_use]
    pub fn is_pipeline_occupied(&self) -> bool {
        PIPELINE_OCCUPIED_PHASES.contains(self)
    }

    #[must_use]
    pub fn display_name(&self) -> String {
        let token = self.as_ref();
        match self {
            Self::Verification => format!("in {token}"),
            _ => token.replace('_', " "),
        }
    }
}

/// Valid phase names, pre-computed once to avoid re-iteration in error paths.
static ALL_TICKET_PHASE_NAMES: LazyLock<String> = LazyLock::new(|| {
    <TicketPhase as strum::IntoEnumIterator>::iter()
        .map(|p| p.to_string())
        .collect::<Vec<_>>()
        .join(", ")
});

impl std::str::FromStr for TicketPhase {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        // Case-sensitive.
        <TicketPhase as strum::IntoEnumIterator>::iter()
            .find(|p| p.as_ref() == s)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Invalid phase '{s}'. Valid phases: {}",
                    *ALL_TICKET_PHASE_NAMES
                )
            })
    }
}

/// Bundles an `UPDATE tickets` statement with its bound parameters and the ticket id it targets.
/// Phase transitions execute the SQL directly (their zero-row outcome needs its own explanation);
/// the other producers go through [`PreparedUpdate::execute_no_cancel`],
/// [`PreparedUpdate::execute_tx`] or [`PreparedUpdate::execute_and_cancel`], which use `ticket_id`
/// for the not-found check.
struct PreparedUpdate {
    sql: String,
    params: Vec<db::Value>,
    ticket_id: String,
}

impl PreparedUpdate {
    /// Execute within an existing transaction, verifying a row was affected. Does NOT cancel
    /// agents.
    async fn execute_tx(self, tx: &db::TxGuard<'_>) -> Result<()> {
        let rows = tx.execute(&self.sql, self.params).await?;
        BoardStore::ensure_ticket_found(rows, &self.ticket_id)?;
        Ok(())
    }

    /// Execute without cancelling any agent — for post-agent operations.
    async fn execute_no_cancel(self, conn: &db::Connection) -> Result<()> {
        let rows = conn.execute(&self.sql, self.params).await?;
        BoardStore::ensure_ticket_found(rows, &self.ticket_id)?;
        Ok(())
    }

    async fn execute_and_cancel(self, conn: &db::Connection) -> Result<()> {
        let rows = conn.execute(&self.sql, self.params).await?;
        BoardStore::ensure_ticket_found(rows, &self.ticket_id)?;
        crate::agent::registry::AGENT_REGISTRY.cancel_by_ticket_id(&self.ticket_id);
        Ok(())
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum LoadComments {
    Yes,
    No,
}

impl BoardStore {
    /// Post-open setup: ensure the FTS index exists with the correct tokenizer.
    pub(crate) async fn after_open(&self) -> anyhow::Result<()> {
        crate::db::ensure_fts_index(
            &self.conn,
            crate::db::TICKETS_FTS_INDEX_NAME,
            "ngram",
            crate::db::TICKETS_FTS_INDEX_DDL,
        )
        .await?;
        Ok(())
    }

    /// Shared INSERT logic for both creation paths. Does NOT commit.
    async fn insert_ticket_tx(
        tx: &TxGuard<'_>,
        ticket_id: &str,
        params: &TicketParams,
        supersedes: Option<&str>,
    ) -> Result<()> {
        let now = db::now();
        let prereqs_json = serde_json::to_string(&params.prerequisites)?;
        // Control tokens are masked at the one insert every ticket passes through.
        let title = crate::util::control_token::neutralize(&params.title);
        let description = crate::util::control_token::neutralize(&params.description);
        tx.execute(
            "INSERT INTO tickets (id, title, description, phase, workspace_name, \
             created_at, updated_at, prerequisites, supersedes, reporter, priority, label) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
            db::params![
                ticket_id,
                title.as_ref(),
                description.as_ref(),
                params.phase.as_ref(),
                params.workspace_name.as_str(),
                now.as_str(),
                now.as_str(),
                prereqs_json.as_str(),
                supersedes,
                params.reporter.as_str(),
                params.priority,
                params.label.as_ref(),
            ],
        )
        .await?;
        Ok(())
    }

    /// Rewire dependents after supersede: prerequisites naming `supersede_id` now point to
    /// `new_id`, in one transaction — no TOCTOU window.
    async fn rewire_dependents_tx(
        tx: &TxGuard<'_>,
        supersede_id: &str,
        new_id: &str,
        workspace_name: &str,
    ) -> Result<()> {
        let dep_rows = tx
            .query(
                "SELECT DISTINCT t.id, t.prerequisites \
                 FROM tickets t, json_each(t.prerequisites) AS je \
                 WHERE je.value = ?1 AND t.workspace_name = ?2",
                db::params![supersede_id, workspace_name],
            )
            .await?;

        for row in &dep_rows {
            let dep_id: String = row.get(0)?;
            let raw: String = row.get(1)?;
            let mut prereqs: Vec<String> = parse_prereqs(&raw)
                .with_context(|| format!("Failed to parse prerequisites for ticket {dep_id}"))?;
            let mut changed = false;
            for p in &mut prereqs {
                if *p == supersede_id {
                    *p = new_id.to_string();
                    changed = true;
                }
            }
            if changed {
                let new_json = serde_json::to_string(&prereqs)?;
                tx.execute(
                    "UPDATE tickets SET prerequisites = ?1, updated_at = ?2 WHERE id = ?3",
                    db::params![new_json, db::now(), dep_id],
                )
                .await?;
            }
        }
        Ok(())
    }

    /// Begin a transaction, generate a ticket ID, and validate prerequisites: the new id must not
    /// appear in its own prerequisites, and every prerequisite must exist in the same workspace.
    ///
    /// Callers must not call `self.conn` methods until the guard is dropped or committed —
    /// `TxGuard` holds a tokio mutex, and that mutex plus the Turso transaction closes the TOCTOU
    /// window. Validation runs inside the transaction through its own guard; see [`TxGuard::query`]
    /// for why that is the only read the transaction's work may use.
    async fn begin_tx_and_validate_prerequisites(
        &self,
        workspace_name: &str,
        prerequisites: &[String],
    ) -> Result<(TxGuard<'_>, String)> {
        let tx = self.conn.begin_tx().await?;
        // Seed-then-bump, not the engine's unusable `ON CONFLICT ... DO UPDATE` form: the new id
        // has to be read back. A fresh workspace seeds `next_id` at 0, then the bump stores 1 and
        // returns `next_id - 1` — the first ticket is still `<workspace>-0`.
        tx.execute(
            "INSERT INTO ticket_counters (workspace_name, next_id) VALUES (?1, 0) \
             ON CONFLICT(workspace_name) DO NOTHING",
            db::params![workspace_name],
        )
        .await?;
        let seq: i64 = tx
            .execute_one(
                "UPDATE ticket_counters SET next_id = next_id + 1 WHERE workspace_name = ?1 \
                 RETURNING next_id - 1",
                db::params![workspace_name],
                |row| row.get(0),
            )
            .await?;
        let id = format!("{workspace_name}-{seq}");
        anyhow::ensure!(
            !prerequisites.contains(&id),
            "Ticket cannot depend on itself: {id}"
        );
        // Validate prerequisites inside the transaction — see [`TxGuard::query`].
        Self::validate_prerequisites(&tx, prerequisites, workspace_name).await?;
        Ok((tx, id))
    }

    pub(crate) async fn create_ticket(&self, params: &TicketParams) -> Result<String> {
        let (tx, id) = self
            .begin_tx_and_validate_prerequisites(&params.workspace_name, &params.prerequisites)
            .await?;

        Self::insert_ticket_tx(&tx, &id, params, None).await?;

        tx.commit().await?;
        Ok(id)
    }

    pub(crate) async fn supersede_and_create(
        &self,
        supersede_id: &str,
        params: &TicketParams,
        actor: &str,
    ) -> Result<String> {
        anyhow::ensure!(
            !params.prerequisites.iter().any(|p| p == supersede_id),
            "Ticket cannot supersede and depend on the same ticket: {supersede_id}"
        );

        let (tx, new_id) = self
            .begin_tx_and_validate_prerequisites(&params.workspace_name, &params.prerequisites)
            .await?;

        // Verify the superseded ticket exists, is in the same workspace and is not finished.
        let rows = tx
            .query(
                "SELECT workspace_name, phase FROM tickets WHERE id = ?1",
                db::params![supersede_id],
            )
            .await?;
        let row = rows
            .into_iter()
            .next()
            .ok_or_else(|| anyhow::anyhow!("Superseded ticket not found: {supersede_id}"))?;
        let old_ws: String = row.get(0)?;
        let old_phase: String = row.get(1)?;
        anyhow::ensure!(
            old_ws == params.workspace_name,
            "Superseded ticket {supersede_id} belongs to workspace '{old_ws}', \
             not the current workspace '{}'. \
             Cross-workspace supersede is not allowed.",
            params.workspace_name,
        );
        if old_phase == TicketPhase::Done.as_ref() {
            return Err(Self::finished_ticket_error(supersede_id, "superseded"));
        }

        let now = db::now();
        let cancelled_rows = tx
            .execute(
                "UPDATE tickets SET phase = ?1, updated_at = ?2, \
                 superseded_by = ?4, is_archived = 1, \
                 last_transition_actor = ?5 \
                 WHERE id = ?3 AND phase <> 'done'",
                db::params![
                    TicketPhase::Cancelled.as_ref(),
                    now,
                    supersede_id,
                    new_id.as_str(),
                    actor,
                ],
            )
            .await?;
        Self::ensure_ticket_found(cancelled_rows, supersede_id)?;

        Self::insert_ticket_tx(&tx, &new_id, params, Some(supersede_id)).await?;

        Self::rewire_dependents_tx(&tx, supersede_id, &new_id, &params.workspace_name).await?;

        // Cancel agents BEFORE the commit: a crash between commit and cancellation would leave a
        // Cancelled ticket with agents still running.
        crate::agent::registry::AGENT_REGISTRY.cancel_by_ticket_id(supersede_id);

        // No chronicle push: supersede is only reachable through agent tools, which are silent.
        tx.commit().await?;

        Ok(new_id)
    }

    async fn ticket_from_row(&self, row: &db::Row, load_comments: LoadComments) -> Result<Ticket> {
        let id: String = row.get(COL_TICKET_ID)?;
        let comments = if load_comments == LoadComments::Yes {
            self.get_comments(&id).await?
        } else {
            Vec::new()
        };
        let prerequisites_raw: String = row.get(COL_TICKET_PREREQUISITES)?;
        let prerequisites = parse_prereqs(&prerequisites_raw)
            .with_context(|| format!("Failed to parse prerequisites for ticket {id}"))?;
        // Every ticket read goes through here and is rendered into every phase prompt, so a control
        // token recorded before the write-side mask existed is masked here.
        let title = crate::util::control_token::neutralize_owned(row.get(COL_TICKET_TITLE)?);
        let description =
            crate::util::control_token::neutralize_owned(row.get(COL_TICKET_DESCRIPTION)?);
        Ok(Ticket {
            id,
            title,
            description,
            phase: row
                .get::<String>(COL_TICKET_PHASE)?
                .parse::<TicketPhase>()?,
            workspace_name: row.get(COL_TICKET_WORKSPACE_NAME)?,
            created_at: row.get(COL_TICKET_CREATED_AT)?,
            updated_at: row.get(COL_TICKET_UPDATED_AT)?,
            comments,
            prerequisites,
            supersedes: row.get(COL_TICKET_SUPERSEDES)?,
            superseded_by: row.get(COL_TICKET_SUPERSEDED_BY)?,
            commit_hash: row.get(COL_TICKET_COMMIT_HASH)?,
            lines_added: row.get(COL_TICKET_LINES_ADDED)?,
            lines_removed: row.get(COL_TICKET_LINES_REMOVED)?,
            reporter: row.get::<String>(COL_TICKET_REPORTER)?,
            is_archived: row.get::<bool>(COL_TICKET_IS_ARCHIVED)?,
            priority: row.get::<i64>(COL_TICKET_PRIORITY)?,
            label: row
                .get::<String>(COL_TICKET_LABEL)?
                .parse::<TicketLabel>()?,
            reviewed_head: row.get(COL_TICKET_REVIEWED_HEAD)?,
            reviewed_tree: row.get(COL_TICKET_REVIEWED_TREE)?,
            done_at: row.get(COL_TICKET_DONE_AT)?,
            bounce_count: row.get(COL_TICKET_BOUNCE_COUNT)?,
        })
    }

    /// Grace window for Backlog→Analysis claims.
    pub(crate) const BACKLOG_CLAIM_GRACE: Duration = Duration::seconds(5);

    /// Claim a workspace's oldest eligible [`TicketPhase::Backlog`] ticket and transition it to
    /// Analysis; see [`claim_for_phase`]. The `created_at <= ?6` cutoff keeps a fresh ticket in
    /// Backlog ~5s so the Manager can move it on before analysts spawn.
    pub(crate) async fn claim_backlog_for_analysis(
        &self,
        workspace_name: &str,
        now: String,
        grace_cutoff: String,
    ) -> Result<Option<Ticket>> {
        self.claim_for_phase(
            workspace_name,
            now,
            TicketPhase::Backlog,
            TicketPhase::Analysis,
            Some(&grace_cutoff),
        )
        .await
    }

    /// Claim a workspace's oldest eligible [`TicketPhase::Queued`] ticket and transition it to
    /// InDevelopment; see [`claim_for_phase`]. Two checks reject the claim:
    ///
    /// - any pipeline-occupied ticket ([`PIPELINE_OCCUPIED_PHASES`]) in the same workspace — one
    ///   ticket at a time in the dev/verification pipeline;
    /// - any non-archived [`TicketPhase::Failed`] ticket — a failure awaiting triage parks the
    ///   workspace until it is cancelled or superseded. The `t2.is_archived = 0` guard is a
    ///   deliberate no-op for the pipeline phases but load-bearing for `Failed`, which stays
    ///   non-archived until triage.
    pub(crate) async fn claim_queued_for_development(
        &self,
        workspace_name: &str,
        now: String,
    ) -> Result<Option<Ticket>> {
        self.claim_for_phase(
            workspace_name,
            now,
            TicketPhase::Queued,
            TicketPhase::InDevelopment,
            None,
        )
        .await
    }

    /// Core claim: atomically transition a workspace's oldest eligible ticket from `source` to
    /// `target` in one `UPDATE..RETURNING`; `t1.phase = ?4` gives CAS-style atomicity.
    ///
    /// The WHERE predicate comes from [`claim_candidate_where`] with base offset 4 — the same
    /// builder the probe uses. `now` and `grace_cutoff` come from the caller, computed once per
    /// poll round and shared with the probe, so the two never disagree about clock or cutoff. The
    /// prereq filter is part of the same atomic UPDATE: `NOT EXISTS` over
    /// `json_each(t1.prerequisites)` requires every prerequisite in an unblocking phase.
    /// Ordering is `priority ASC, created_at ASC`, and the SQL text per (source, grace_cutoff) is
    /// invariant, as the [`Connection::execute_rows_cached`] cache contract requires.
    async fn claim_for_phase(
        &self,
        workspace_name: &str,
        now: String,
        source: TicketPhase,
        target: TicketPhase,
        grace_cutoff: Option<&str>,
    ) -> Result<Option<Ticket>> {
        let sql = format!(
            "UPDATE tickets SET phase = ?1, updated_at = ?2, \
             last_transition_actor = ?3 \
             WHERE id = (SELECT t1.id FROM tickets t1 \
             WHERE {} \
             ORDER BY t1.priority ASC, t1.created_at ASC LIMIT 1) \
             RETURNING {TICKET_COLUMNS}",
            claim_candidate_where(4, source),
        );
        let rows = match grace_cutoff {
            Some(cutoff) => {
                self.conn
                    .execute_rows_cached(
                        &sql,
                        db::params![
                            target.as_ref(),
                            now,
                            PIPELINE_ACTOR,
                            source.as_ref(),
                            workspace_name,
                            cutoff
                        ],
                    )
                    .await?
            }
            None => {
                self.conn
                    .execute_rows_cached(
                        &sql,
                        db::params![
                            target.as_ref(),
                            now,
                            PIPELINE_ACTOR,
                            source.as_ref(),
                            workspace_name
                        ],
                    )
                    .await?
            }
        };
        match rows.into_iter().next() {
            Some(row) => Ok(Some(self.ticket_from_row(&row, LoadComments::Yes).await?)),
            None => Ok(None),
        }
    }

    /// Read-only existence probe for the Backlog→Analysis claim: `true` when a ticket satisfies the
    /// exact claim predicate — same builder, same cutoff.
    pub(crate) async fn backlog_claim_candidate_exists(
        &self,
        workspace_name: &str,
        grace_cutoff: &str,
    ) -> Result<bool> {
        self.claim_candidate_exists(TicketPhase::Backlog, workspace_name, Some(grace_cutoff))
            .await
    }

    /// Read-only existence probe for the Queued→InDevelopment claim.
    pub(crate) async fn queued_claim_candidate_exists(&self, workspace_name: &str) -> Result<bool> {
        self.claim_candidate_exists(TicketPhase::Queued, workspace_name, None)
            .await
    }

    /// Core probe: `SELECT 1 FROM tickets t1 WHERE {claim_candidate_where} LIMIT 1` through the
    /// prepared-cached path. `query_cached` does not check the SQL itself, so the statement being a
    /// plain read-only SELECT is what keeps the read where it belongs.
    async fn claim_candidate_exists(
        &self,
        source: TicketPhase,
        workspace_name: &str,
        grace_cutoff: Option<&str>,
    ) -> Result<bool> {
        let sql = format!(
            "SELECT 1 FROM tickets t1 WHERE {} LIMIT 1",
            claim_candidate_where(1, source),
        );
        let rows = match grace_cutoff {
            Some(cutoff) => {
                self.conn
                    .query_cached(&sql, db::params![source.as_ref(), workspace_name, cutoff])
                    .await?
            }
            None => {
                self.conn
                    .query_cached(&sql, db::params![source.as_ref(), workspace_name])
                    .await?
            }
        };
        Ok(!rows.is_empty())
    }

    /// Select tickets matching a SQL suffix (everything after `FROM tickets`), parsing each row via
    /// [`ticket_from_row`](Self::ticket_from_row). `suffix` typically starts with `WHERE` and may
    /// include `ORDER BY`, `LIMIT`, …; `params` is forwarded to the query unchanged.
    pub(crate) async fn select_tickets(
        &self,
        suffix: &str,
        params: impl IntoParams + Send + 'static,
        load_comments: LoadComments,
    ) -> Result<Vec<Ticket>> {
        let sql = format!("SELECT {TICKET_COLUMNS} FROM tickets {suffix}");
        let rows = self.conn.query(&sql, params).await?;
        let mut tickets = Vec::with_capacity(rows.len());
        for row in rows {
            tickets.push(self.ticket_from_row(&row, load_comments).await?);
        }
        Ok(tickets)
    }

    pub async fn get_ticket(&self, ticket_id: &str) -> Result<Option<Ticket>> {
        Ok(self
            .select_tickets("WHERE id = ?1", db::params![ticket_id], LoadComments::Yes)
            .await?
            .into_iter()
            .next())
    }

    /// Fetch multiple tickets by their IDs; an empty `ids` skips the round trip. The order is
    /// **arbitrary**.
    pub(crate) async fn get_tickets_by_ids(&self, ids: &[String]) -> Result<Vec<Ticket>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let (suffix, params) = Self::in_clause_for_ids(ids);
        self.select_tickets(&suffix, params, LoadComments::No).await
    }

    /// Build a `WHERE id IN (?, …)` suffix and params. `ids` must be non-empty — Turso rejects an
    /// empty IN list.
    fn in_clause_for_ids(ids: &[String]) -> (String, Vec<Value>) {
        let suffix = format!("WHERE id IN ({})", db::sql_in_placeholders(ids.len()));
        let params: Vec<Value> = ids.iter().map(|id| Value::Text(id.clone())).collect();
        (suffix, params)
    }

    pub async fn get_ticket_phase(&self, ticket_id: &str) -> Result<Option<TicketPhase>> {
        self.conn
            .query_optional(
                "SELECT phase FROM tickets WHERE id = ?1",
                db::params![ticket_id],
                |row| {
                    let phase: String = row.get(0)?;
                    phase.parse()
                },
            )
            .await
    }

    /// Get a ticket's priority by id, without loading comments; priority is immutable after
    /// creation, so this read outside the supersede transaction is safe.
    pub(crate) async fn get_ticket_priority(&self, ticket_id: &str) -> Result<Option<i64>> {
        let sql = "SELECT priority FROM tickets WHERE id = ?1";
        self.conn
            .query_optional(sql, db::params![ticket_id], |row| row.get::<i64>(0))
            .await
    }

    /// Build a [`PreparedUpdate`] for an `UPDATE tickets` statement, appending `updated_at = ?`
    /// and `WHERE id = ?` as the last two parameters.
    fn build_ticket_update_with_updated_at(
        set_clause: &str,
        set_params: Vec<db::Value>,
        ticket_id: &str,
    ) -> PreparedUpdate {
        let now = db::now();
        let sql = format!("UPDATE tickets SET {set_clause}, updated_at = ? WHERE id = ?");
        let mut params = set_params;
        params.push(Value::from(now));
        params.push(Value::from(ticket_id));
        PreparedUpdate {
            sql,
            params,
            ticket_id: ticket_id.to_string(),
        }
    }

    /// Build the SQL and params for a ticket phase transition, shared by both transition paths. It
    /// cannot use [`Self::build_ticket_update_with_updated_at`]: extra SET columns and extra WHERE
    /// conditions do not fit that pattern.
    ///
    /// `done_at` is set when the target is `done` and never cleared. `AND (phase <> 'done' OR ?1 =
    /// 'done')` puts the finished-ticket rule in the statement: moving a `done` ticket elsewhere
    /// matches zero rows.
    fn build_transition_sql(
        ticket_id: &str,
        expected_phase: Option<TicketPhase>,
        target_phase: TicketPhase,
        actor: &str,
    ) -> PreparedUpdate {
        let now = db::now();
        let guard: Option<&str> = expected_phase.as_ref().map(TicketPhase::as_ref);
        let sql = "UPDATE tickets SET phase = ?1, updated_at = ?2, \
                    last_transition_actor = ?3, \
                    done_at = CASE WHEN ?1 = 'done' THEN ?2 ELSE done_at END \
                    WHERE id = ?4 AND (?5 IS NULL OR phase = ?5) \
                    AND (phase <> 'done' OR ?1 = 'done')";
        let params: Vec<db::Value> = vec![
            Value::from(target_phase.as_ref()),
            Value::from(now),
            Value::from(actor),
            Value::from(ticket_id),
            Value::from(guard),
        ];
        PreparedUpdate {
            sql: sql.to_string(),
            params,
            ticket_id: ticket_id.to_string(),
        }
    }

    /// Update ticket phase. Always cancels running agents.
    pub async fn transition_to(
        &self,
        ticket_id: &str,
        target_phase: TicketPhase,
        actor: &str,
    ) -> Result<()> {
        let prepared = Self::build_transition_sql(ticket_id, None, target_phase, actor);
        let rows = self.conn.execute(&prepared.sql, prepared.params).await?;
        if rows == 0 {
            let current = self.get_ticket_phase(ticket_id).await?;
            if Self::is_finished_phase_refusal(current, target_phase) {
                return Err(Self::finished_transition_error(ticket_id, target_phase));
            }
            return Err(match current {
                Some(current) => anyhow::anyhow!(
                    "Ticket {ticket_id} is in phase '{current}', so the change to '{}' \
                     did not apply",
                    target_phase.as_ref(),
                ),
                None => anyhow::anyhow!("Ticket {ticket_id} not found"),
            });
        }
        crate::agent::registry::AGENT_REGISTRY.cancel_by_ticket_id(ticket_id);
        // A move ends the ticket's stages: a terminal transition completes its phase jobs
        // (idempotent), so a manual Done/Cancelled leaves no lingering 'launched' job. Any move
        // also drops a wait suspended by a pause — its rounds and queued result would be consumed
        // as findings by a later run.
        if let Some(session) = crate::session::SESSIONS.get() {
            if target_phase.is_terminal() {
                let _ = crate::jobs::complete_ticket_phase_jobs(&session.conn, ticket_id).await;
            } else if let Err(e) = crate::jobs::end_ticket_stages(&session.conn, ticket_id).await {
                warn!(ticket = %ticket_id, error = %e, "Failed to end a moved ticket's stages");
            }
        }
        Ok(())
    }

    /// Transactional variant of [`transition_to`](Self::transition_to). Does NOT cancel registered
    /// agents — the caller cancels them before `tx.commit()`.
    ///
    /// `Ok(true)` when the guard matched and the row was updated; `Ok(false)` when no row matched,
    /// the board layer's expected no-op. A `done` ticket asked to move elsewhere is the exception:
    /// it returns the finished-ticket refusal as an error.
    pub(crate) async fn transition_to_tx(
        tx: &TxGuard<'_>,
        ticket_id: &str,
        expected_phase: Option<TicketPhase>,
        target_phase: TicketPhase,
        actor: &str,
    ) -> Result<bool> {
        let prepared = Self::build_transition_sql(ticket_id, expected_phase, target_phase, actor);
        if tx.execute(&prepared.sql, prepared.params).await? > 0 {
            return Ok(true);
        }
        let current = tx
            .query_map_strict(
                "SELECT phase FROM tickets WHERE id = ?1",
                db::params![ticket_id],
                |row| {
                    let phase: String = row.get(0)?;
                    phase.parse()
                },
            )
            .await?
            .into_iter()
            .next();
        if Self::is_finished_phase_refusal(current, target_phase) {
            return Err(Self::finished_transition_error(ticket_id, target_phase));
        }
        Ok(false)
    }

    /// Whether a zero-row phase write was refused by the finished-ticket rule: the ticket is `done`
    /// and the target is not.
    fn is_finished_phase_refusal(current: Option<TicketPhase>, target: TicketPhase) -> bool {
        current == Some(TicketPhase::Done) && target != TicketPhase::Done
    }

    /// The one refusal for a phase write on a finished ticket: names the ticket, the attempted
    /// action and what still works, so no caller mistakes it for "not found".
    fn finished_ticket_error(ticket_id: &str, action: &str) -> anyhow::Error {
        anyhow::anyhow!(
            "Ticket {ticket_id} is finished (phase 'done') — a finished ticket's phase is \
             immutable, so it cannot be {action}. The ticket can still be read and commented \
             on; anything further is a new ticket.",
        )
    }

    /// The refusal for a phase transition on a finished ticket — the shared action wording for both
    /// transition paths.
    fn finished_transition_error(ticket_id: &str, target: TicketPhase) -> anyhow::Error {
        Self::finished_ticket_error(ticket_id, &format!("moved to '{}'", target.as_ref()))
    }

    fn ensure_ticket_found(rows: u64, ticket_id: &str) -> Result<()> {
        anyhow::ensure!(rows > 0, "Ticket {ticket_id} not found");
        Ok(())
    }

    pub(crate) async fn set_commit_info_tx(
        tx: &TxGuard<'_>,
        ticket_id: &str,
        hash: &str,
        lines_added: i64,
        lines_removed: i64,
    ) -> Result<()> {
        debug_assert!(
            lines_added >= 0,
            "lines_added must be non-negative: {lines_added}"
        );
        debug_assert!(
            lines_removed >= 0,
            "lines_removed must be non-negative: {lines_removed}"
        );
        let prepared = Self::build_ticket_update_with_updated_at(
            "commit_hash = ?, lines_added = ?, lines_removed = ?",
            vec![
                Value::from(hash),
                Value::from(lines_added),
                Value::from(lines_removed),
            ],
            ticket_id,
        );
        prepared.execute_tx(tx).await
    }

    /// Record the reviewed content base — what the code reviewers were handed, read before the
    /// round's participants ran. `None` clears it, making the ticket never-reviewed.
    pub(crate) async fn set_reviewed_base(
        &self,
        ticket_id: &str,
        head: Option<&str>,
        tree: Option<&str>,
    ) -> Result<()> {
        let prepared = Self::build_ticket_update_with_updated_at(
            "reviewed_head = ?, reviewed_tree = ?",
            vec![Value::from(head), Value::from(tree)],
            ticket_id,
        );
        prepared.execute_no_cancel(&self.conn).await
    }

    /// Increment the return-to-development counter atomically with the bounce-back transition.
    /// Returns the post-increment count.
    pub(crate) async fn increment_bounce_count_tx(
        tx: &TxGuard<'_>,
        ticket_id: &str,
    ) -> Result<i64> {
        tx.execute_one(
            "UPDATE tickets SET bounce_count = bounce_count + 1, updated_at = ?1 \
             WHERE id = ?2 RETURNING bounce_count",
            db::params![db::now(), ticket_id],
            |row| row.get::<i64>(0),
        )
        .await
        .map_err(|e| match e {
            turso::Error::QueryReturnedNoRows => {
                anyhow::anyhow!("ticket {ticket_id} not found — bounce counter not incremented")
            }
            other => anyhow::Error::from(other),
        })
    }

    /// Add a comment to a ticket (append-only).
    ///
    /// After persisting it, the comment is routed to any running agents on this ticket as a SOFT
    /// DEFERRED message consumed at the start of the agent's next tool round — it never cancels the
    /// agent. With no agent registered, the next one working the ticket surfaces it: a resumed
    /// deterministic stage session injects outstanding comments at the empty-message resume point.
    pub async fn add_comment(
        &self,
        ticket_id: &str,
        role: &str,
        role_name: Option<&str>,
        content: &str,
    ) -> Result<()> {
        // Masked once, here: the same text is persisted AND routed into the context of every
        // running agent on the ticket.
        let content = crate::util::control_token::neutralize(content);
        crate::db::with_tx(&self.conn, ticket_id, "add comment", async |tx| {
            Self::add_comment_tx(tx, ticket_id, role, role_name, content.as_ref()).await
        })
        .await?;

        self.route_comment_to_agents(ticket_id, role, content.as_ref())
            .await;

        Ok(())
    }

    /// Route a newly-persisted comment to any running agents assigned to the ticket, through the
    /// message router. Best-effort — failures are logged.
    async fn route_comment_to_agents(&self, ticket_id: &str, role: &str, content: &str) {
        // Best-effort: with no sessions store (e.g. a board-only test) there are no agents to route
        // to.
        let Some(sessions) = crate::session::SESSIONS.get() else {
            return;
        };
        let ticket = match self.get_ticket(ticket_id).await {
            Ok(Some(t)) => t,
            Ok(None) => {
                warn!(ticket = %ticket_id, "Comment routing: ticket not found");
                return;
            }
            Err(e) => {
                warn!(ticket = %ticket_id, error = %e, "Comment routing: failed to fetch ticket");
                return;
            }
        };

        let active =
            match crate::jobs::list_running_agents_for_ticket(&sessions.conn, ticket_id).await {
                Ok(agents) if !agents.is_empty() => agents,
                Ok(_) => return, // No running agents
                Err(e) => {
                    warn!(
                        ticket = %ticket_id,
                        error = %e,
                        "Comment routing: failed to read running agents",
                    );
                    return;
                }
            };

        for agent_id in active {
            if agent_id.is_empty() {
                continue;
            }

            // The commenter's role, falling back to Manager when it does not parse as a standard
            // Role (e.g. "engineer_1" from parallel verdicts) — pipeline agents get comments by
            // direct inbox delivery, so `AgentJob.role` never matters.
            let commenter_role = role.parse::<crate::Role>().unwrap_or(crate::Role::Manager);

            let job = crate::agent::message_router::AgentJob::new(
                content.to_string(),
                ticket.workspace_name.clone(),
                role.to_string(),
                String::new(),
                crate::agent::message_router::MessageKind::TicketComment,
                commenter_role,
            );

            if crate::agent::message_router::try_route(&agent_id, job) {
                debug!(
                    ticket = %ticket_id,
                    agent = %agent_id,
                    "Routed comment to running agent",
                );
            }
        }
    }

    /// Transactional [`add_comment`](Self::add_comment): masks `content` and inserts the comment,
    /// without committing, routing or rollback. It does NOT route to running agents — every current
    /// caller is a post-agent phase; a mid-execution caller must use `add_comment` or call
    /// [`route_comment_to_agents`](Self::route_comment_to_agents) after the commit.
    ///
    /// Masking here is the write half of the ticket-comment rule: a comment is read back into other
    /// agents' prompts and the GUI.
    pub(crate) async fn add_comment_tx(
        tx: &TxGuard<'_>,
        ticket_id: &str,
        role: &str,
        role_name: Option<&str>,
        content: &str,
    ) -> Result<()> {
        let content = crate::util::control_token::neutralize(content);
        let comment_id = crate::generate_id();
        let now = db::now();
        tx.execute(
            "INSERT INTO ticket_comments (id, ticket_id, role, role_name, content, created_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            db::params![
                comment_id,
                ticket_id,
                role,
                role_name,
                content.as_ref(),
                now.as_str()
            ],
        )
        .await?;
        tx.execute(
            "UPDATE tickets SET updated_at = ?1 WHERE id = ?2",
            db::params![now.as_str(), ticket_id],
        )
        .await?;
        Ok(())
    }

    /// Every comment on a ticket, oldest first, with control tokens masked on READ too: a comment
    /// recorded before the mask existed is still poisoned.
    pub async fn get_comments(&self, ticket_id: &str) -> Result<Vec<TicketComment>> {
        let sql = format!(
            "SELECT {COMMENT_COLUMNS} FROM ticket_comments WHERE ticket_id = ?1 ORDER BY created_at ASC"
        );
        let rows = self.conn.query(&sql, db::params![ticket_id]).await?;
        let mut comments = Vec::new();
        for row in rows {
            comments.push(TicketComment {
                role: row.get(COL_COMMENT_ROLE)?,
                role_name: row.get(COL_COMMENT_ROLE_NAME)?,
                content: crate::util::control_token::neutralize_owned(
                    row.get::<String>(COL_COMMENT_CONTENT)?,
                ),
                created_at: row.get(COL_COMMENT_CREATED_AT)?,
            });
        }
        Ok(comments)
    }

    async fn validate_prerequisites(
        tx: &TxGuard<'_>,
        prerequisite_ids: &[String],
        workspace_name: &str,
    ) -> Result<()> {
        // Guard against empty list — Turso rejects `WHERE id IN ()`.
        if prerequisite_ids.is_empty() {
            return Ok(());
        }

        let (suffix, params) = Self::in_clause_for_ids(prerequisite_ids);
        let sql = format!("SELECT id, workspace_name FROM tickets {suffix}");
        let rows = tx.query(&sql, params).await?;

        let mut found: HashMap<String, String> = HashMap::new();
        for row in rows {
            let id: String = row.get(0)?;
            let ws_name: String = row.get(1)?;
            found.insert(id, ws_name);
        }

        for pid in prerequisite_ids {
            let ws_name = found
                .get(pid)
                .ok_or_else(|| anyhow::anyhow!("Prerequisite ticket not found: {pid}"))?;
            anyhow::ensure!(
                ws_name == workspace_name,
                "Prerequisite {pid} belongs to workspace '{ws_name}', \
                 not the ticket's workspace '{workspace_name}'. \
                 Cross-workspace prerequisites are not allowed.",
            );
        }

        Ok(())
    }

    /// List all tickets, optionally filtered by workspace and/or phase. `is_archived = 0` means a
    /// ticket appears here iff it is live.
    pub async fn list_all_tickets(
        &self,
        workspace_name: Option<&str>,
        phase_filter: Option<TicketPhase>,
    ) -> Result<Vec<Ticket>> {
        let phase_str: Option<&str> = phase_filter.as_ref().map(TicketPhase::as_ref);
        self.select_tickets(
            "WHERE (?1 IS NULL OR workspace_name = ?1) \
             AND (?2 IS NULL OR phase = ?2) \
             AND is_archived = 0 \
             ORDER BY priority ASC, created_at DESC",
            db::params![workspace_name, phase_str],
            LoadComments::No,
        )
        .await
    }

    /// The live tickets of a workspace across [`WORKING_PHASES`] in one snapshot, grouped
    /// phase-major in dispatch order with `priority ASC, created_at DESC` inside each phase.
    pub(crate) async fn list_working_tickets(
        &self,
        workspace_name: &str,
    ) -> Result<Vec<(TicketPhase, Ticket)>> {
        // The IN-list placeholders derive from WORKING_PHASES, and the text stays invariant,
        // keeping the statement-cache contract.
        let phase_placeholders = (2..=WORKING_PHASES.len() + 1)
            .map(|i| format!("?{i}"))
            .collect::<Vec<_>>()
            .join(", ");
        let sql = format!(
            "SELECT {TICKET_COLUMNS} FROM tickets \
             WHERE workspace_name = ?1 \
             AND phase IN ({phase_placeholders}) \
             AND is_archived = 0 \
             ORDER BY priority ASC, created_at DESC"
        );
        let mut params: Vec<Value> = vec![Value::from(workspace_name)];
        params.extend(WORKING_PHASES.iter().map(|p| Value::from(p.as_ref())));
        let rows = self.conn.query_cached(&sql, params).await?;
        let mut buckets: Vec<Vec<Ticket>> = vec![Vec::new(); WORKING_PHASES.len()];
        for row in rows {
            let ticket = self.ticket_from_row(&row, LoadComments::No).await?;
            let idx = WORKING_PHASES
                .iter()
                .position(|p| *p == ticket.phase)
                .expect("the IN filter admits only WORKING_PHASES");
            buckets[idx].push(ticket);
        }
        let mut out = Vec::with_capacity(buckets.iter().map(Vec::len).sum());
        for (idx, phase) in WORKING_PHASES.iter().enumerate() {
            out.extend(buckets[idx].drain(..).map(|ticket| (*phase, ticket)));
        }
        Ok(out)
    }

    /// The maintainer's pre-development ticket count (Analysis + Planning + Queued) for one
    /// workspace in a single snapshot — the ticket-creation throttle reading. `is_archived = 0`
    /// is a defensive guard: archived rows must not throttle, and while no current path archives
    /// a pre-dev ticket (a superseded one is cancelled before being archived, and
    /// [`Self::set_archived`] itself does not enforce a terminal phase), archived work is still
    /// excluded. Callers treat `Err` as fail-open.
    pub(crate) async fn count_pre_dev_tickets(&self, workspace_name: &str) -> Result<i64> {
        self.conn
            .query_row(
                "SELECT COUNT(*) FROM tickets \
                 WHERE workspace_name = ?1 \
                 AND phase IN (?2, ?3, ?4) \
                 AND is_archived = 0",
                db::params![
                    workspace_name,
                    TicketPhase::Analysis.as_ref(),
                    TicketPhase::Planning.as_ref(),
                    TicketPhase::Queued.as_ref(),
                ],
                |row| row.get(0),
            )
            .await
            .map_err(Into::into)
    }

    /// The non-archived [`TicketPhase::Failed`] tickets that park a workspace's queue, oldest first
    /// — the same predicate as the claim's failed-sibling gate. `ticket_id` is excluded as the
    /// gate does: a ticket never parks its own claim.
    pub(crate) async fn failed_siblings(
        &self,
        workspace_name: &str,
        ticket_id: &str,
    ) -> Result<Vec<String>> {
        self.conn
            .query_map_strict(
                &format!(
                    "SELECT id FROM tickets WHERE {} ORDER BY created_at ASC",
                    failed_sibling_rows_where("?1", "?2"),
                ),
                db::params![workspace_name, ticket_id],
                |row| row.get::<String>(0),
            )
            .await
    }

    /// Archive a single ticket by ID. The caller must transition it to a terminal state *before*
    /// calling this.
    pub async fn set_archived(&self, ticket_id: &str) -> Result<()> {
        let prepared =
            Self::build_ticket_update_with_updated_at("is_archived = 1", vec![], ticket_id);
        prepared.execute_and_cancel(&self.conn).await
    }

    /// Move all non-archived Queued tickets in the workspace to Planning — the circuit breaker's
    /// drain. Returns how many moved.
    pub(crate) async fn drain_queued_to_planning(
        &self,
        workspace_name: &str,
        actor: &str,
    ) -> Result<u64> {
        let now = db::now();
        let updated = self
            .conn
            .execute(
                "UPDATE tickets SET phase = ?1, updated_at = ?2, \
                 last_transition_actor = ?3 \
                 WHERE phase = ?4 AND workspace_name = ?5 AND is_archived = 0",
                db::params![
                    TicketPhase::Planning.as_ref(),
                    now,
                    actor,
                    TicketPhase::Queued.as_ref(),
                    workspace_name,
                ],
            )
            .await?;
        Ok(updated)
    }

    async fn archive_stale_cancelled(&self, hours: i64) -> Result<u64> {
        let now = db::now();
        let cutoff = (Utc::now() - Duration::hours(hours)).to_rfc3339();
        let updated = self
            .conn
            .execute(
                "UPDATE tickets SET is_archived = 1, updated_at = ?1 \
                 WHERE phase = ?2 AND updated_at < ?3 \
                 AND is_archived = 0",
                db::params![now, TicketPhase::Cancelled.as_ref(), cutoff],
            )
            .await
            .context("Failed to archive stale cancelled tickets")?;
        Ok(updated)
    }

    /// Archive every non-archived done/cancelled ticket in the installation, including rows whose
    /// workspace is gone.
    pub async fn archive_all_done_and_cancelled(&self) -> Result<u64> {
        let now = db::now();
        let sql = format!(
            "UPDATE tickets SET is_archived = 1, updated_at = ?1 \
             WHERE phase IN ({}) AND is_archived = 0",
            phase_list_sql_fragment(UNBLOCKING_PHASES),
        );
        let updated = self
            .conn
            .execute(&sql, db::params![now])
            .await
            .context("Failed to archive done/cancelled tickets")?;
        Ok(updated)
    }

    // The GUI board and the chat `/board` command must show tickets in the same order: these
    // helpers are the single source of truth.

    /// Partition tickets into the three kanban columns in GUI board order: completed, pipeline
    /// (occupied plus `Queued`), pending (everything else). Non-completed sort by priority then
    /// created_at ASC; completed Done-first by done timestamp DESC, then Cancelled newest-first.
    #[must_use]
    fn partition_board_tickets(tickets: &[Ticket]) -> (Vec<&Ticket>, Vec<&Ticket>, Vec<&Ticket>) {
        let mut pending = Vec::new();
        let mut pipeline = Vec::new();
        let mut completed = Vec::new();

        for ticket in tickets {
            if ticket.is_archived {
                continue; // hidden from board
            }
            if ticket.phase.is_unblocking() {
                completed.push(ticket);
            } else if ticket.phase.is_pipeline_occupied() || ticket.phase == TicketPhase::Queued {
                pipeline.push(ticket);
            } else {
                // Unknown future phases silently default to pending — the safe bucket.
                pending.push(ticket);
            }
        }

        for column in [&mut pending, &mut pipeline] {
            column.sort_by(|a, b| {
                a.priority
                    .cmp(&b.priority)
                    .then(a.created_at.cmp(&b.created_at))
            });
        }
        completed.sort_by(|a, b| {
            let (a_done, b_done) = (a.phase == TicketPhase::Done, b.phase == TicketPhase::Done);
            match (a_done, b_done) {
                // Done first, newest completion on top.
                (true, true) => Self::board_done_sort_key(b).cmp(Self::board_done_sort_key(a)),
                (true, false) => std::cmp::Ordering::Less,
                (false, true) => std::cmp::Ordering::Greater,
                (false, false) => b.created_at.cmp(&a.created_at),
            }
        });

        (pending, pipeline, completed)
    }

    /// The four board sections in display order: In Progress, Queued, Pending, Completed — shared
    /// by the GUI columns and the chat `/board` listing.
    #[must_use]
    pub fn board_sections(tickets: &[Ticket]) -> [Vec<&Ticket>; 4] {
        let (pending, pipeline, completed) = Self::partition_board_tickets(tickets);
        let in_progress = pipeline
            .iter()
            .filter(|t| t.phase != TicketPhase::Queued)
            .copied()
            .collect();
        let queued = pipeline
            .iter()
            .filter(|t| t.phase == TicketPhase::Queued)
            .copied()
            .collect();
        [in_progress, queued, pending, completed]
    }

    /// Flatten [`Self::board_sections`] into one display-order list, so `/board` cannot diverge
    /// from the GUI.
    #[must_use]
    pub fn board_display_order(tickets: &[Ticket]) -> Vec<&Ticket> {
        Self::board_sections(tickets)
            .into_iter()
            .flatten()
            .collect()
    }

    /// Completion ordering key: the done timestamp, falling back to creation time.
    fn board_done_sort_key(ticket: &Ticket) -> &str {
        ticket.done_at.as_deref().unwrap_or(&ticket.created_at)
    }

    /// Search archived tickets by FTS keyword match, installation-wide: up to `limit` ticket ids,
    /// highest score first, across every workspace's archived tickets.
    pub(crate) async fn search_archived_by_fts(
        &self,
        query: &str,
        limit: usize,
    ) -> Result<Vec<String>> {
        let sanitized = crate::db::sanitize_fts_query(query);
        if sanitized.is_empty() {
            return Ok(Vec::new());
        }

        let sql = format!(
            "SELECT id FROM (SELECT t.id AS id, t.is_archived AS archived, \
             fts_score(t.title, ?1) AS score FROM tickets t WHERE t.title MATCH ?1) \
             WHERE archived = 1 ORDER BY score DESC LIMIT {limit}"
        );
        match self
            .conn
            .query_map(&sql, db::params![sanitized.clone()], |row| {
                let id: String = row.get(0)?;
                Ok::<_, anyhow::Error>(id)
            })
            .await
        {
            Ok(items) => Ok(items
                .into_iter()
                .collect::<std::result::Result<Vec<_>, _>>()?),
            Err(e) => {
                tracing::warn!(
                    query = %sanitized,
                    error = %e,
                    "FTS search for archived tickets failed"
                );
                Ok(Vec::new())
            }
        }
    }

    /// Search tickets (active and archived) by FTS match across every workspace: full [`Ticket`]
    /// objects without comments, by relevance.
    pub async fn search_by_fts(&self, query: &str, limit: usize) -> Result<Vec<Ticket>> {
        let sanitized = crate::db::sanitize_fts_query(query);
        if sanitized.is_empty() {
            return Ok(Vec::new());
        }

        // An explicit `FROM tickets t` alias lets `fts_score(t.title, ?1)` resolve.
        let sql = format!(
            "SELECT {TICKET_COLUMNS} \
             FROM tickets t \
             WHERE t.title MATCH ?1 \
             ORDER BY fts_score(t.title, ?1) DESC \
             LIMIT {limit}"
        );
        let rows = self
            .conn
            .query(&sql, db::params![sanitized])
            .await
            .inspect_err(|e| warn!(error = %e, "Ticket FTS search failed"))?;
        let mut tickets = Vec::with_capacity(rows.len());
        for row in rows {
            tickets.push(
                self.ticket_from_row(&row, LoadComments::No)
                    .await
                    .inspect_err(
                        |e| warn!(error = %e, "Ticket row failed to parse in FTS search"),
                    )?,
            );
        }
        Ok(tickets)
    }
}

/// The phase glyph on one `/board` line. Keyed by the phase with no fallback arm, so a new phase is
/// a compile error.
#[must_use]
fn phase_emoji(phase: TicketPhase) -> &'static str {
    match phase {
        TicketPhase::Backlog => "📥",
        TicketPhase::Analysis => "🔍",
        TicketPhase::Planning => "🧭",
        TicketPhase::Queued => "⏳",
        TicketPhase::InDevelopment => "🔨",
        TicketPhase::InSanitation => "🧹",
        TicketPhase::Verification => "🎯",
        TicketPhase::Done => "✅",
        TicketPhase::Cancelled => "🚫",
        TicketPhase::Failed => "❌",
    }
}

/// Whether a ticket's `/board` line carries its workspace's uncommitted working-tree diff stat.
fn is_wip_phase(phase: TicketPhase) -> bool {
    matches!(
        phase,
        TicketPhase::InDevelopment | TicketPhase::Verification | TicketPhase::InSanitation
    )
}

/// The recorded commit stats of a Done ticket, or `None` when the ticket has no recorded commit or
/// line counts.
fn done_commit_stats(ticket: &Ticket) -> Option<(i64, i64)> {
    match (
        ticket.commit_hash.as_ref(),
        ticket.lines_added,
        ticket.lines_removed,
    ) {
        (Some(_), Some(added), Some(removed)) => Some((added, removed)),
        _ => None,
    }
}

/// The diff stat shown after a ticket's title: a Done ticket's recorded commit counts, or a WIP
/// ticket's workspace working-tree counts.
fn board_diff_stat(ticket: &Ticket, wip_stats: &HashMap<String, (i64, i64)>) -> Option<(i64, i64)> {
    if ticket.phase == TicketPhase::Done {
        done_commit_stats(ticket)
    } else if is_wip_phase(ticket.phase) {
        wip_stats.get(&ticket.workspace_name).copied()
    } else {
        None
    }
}

/// The uncommitted working-tree diff stat for every workspace that holds a WIP ticket, computed at
/// most once per workspace. A workspace that cannot be looked up or read is absent, so its tickets
/// get no suffix.
pub(crate) async fn wip_workspace_stats(tickets: &[&Ticket]) -> HashMap<String, (i64, i64)> {
    let names: HashSet<&str> = tickets
        .iter()
        .filter(|ticket| is_wip_phase(ticket.phase))
        .map(|ticket| ticket.workspace_name.as_str())
        .collect();
    if names.is_empty() {
        return HashMap::new();
    }
    let workspaces = match crate::workspace::store().list().await {
        Ok(workspaces) => workspaces,
        Err(e) => {
            warn!(error = %e, "Failed to load workspaces for /board diff stats");
            return HashMap::new();
        }
    };
    let snapshots = join_all(
        workspaces
            .into_iter()
            .filter(|ws| names.contains(ws.name.as_str()))
            .map(|ws| async move {
                let path = std::path::Path::new(&ws.path);
                match crate::git::commands::run_git_worktree_snapshot(path).await {
                    Ok(snapshot) => Some((ws.name, (snapshot.stats.added, snapshot.stats.removed))),
                    Err(e) => {
                        warn!(
                            workspace = %ws.name,
                            error = %e,
                            "Failed to read working-tree diff stats for /board"
                        );
                        None
                    }
                }
            }),
    )
    .await;
    snapshots.into_iter().flatten().collect()
}

/// One `/board` line: the phase emoji, monospace ticket id, title, and an optional diff stat suffix
/// ` (+added/-removed)`. No `•`/`*` bullet — a leading `*` would pair with one in a title and
/// swallow the id into italics.
#[must_use]
pub(crate) fn format_board_line(
    phase: TicketPhase,
    id: &str,
    title: &str,
    diff_stat: Option<(i64, i64)>,
) -> String {
    let mut line = format!("{} `{}` {}", phase_emoji(phase), id, title);
    if let Some((added, removed)) = diff_stat {
        let _ = write!(line, " (+{added}/-{removed})");
    }
    line
}

/// The complete `/board` reply: an all-workspaces header, then one [`format_board_line`] per
/// ticket. `wip_stats` maps each workspace name to its uncommitted working-tree diff stat.
#[must_use]
pub(crate) fn board_listing_text(
    tickets: &[&Ticket],
    wip_stats: &HashMap<String, (i64, i64)>,
) -> String {
    if tickets.is_empty() {
        return "All workspaces — no tickets".to_string();
    }
    let listing = tickets
        .iter()
        .map(|t| format_board_line(t.phase, &t.id, &t.title, board_diff_stat(t, wip_stats)))
        .collect::<Vec<_>>()
        .join("\n");
    let noun = if tickets.len() == 1 {
        "ticket"
    } else {
        "tickets"
    };
    format!("All workspaces — {} {noun}\n{listing}", tickets.len())
}

/// The refusal of `/archive` written with extra text: `command` is echoed as typed.
#[must_use]
pub(crate) fn archive_stray_refusal(command: &str) -> String {
    format!(
        "`{command}` takes no other text. \
         It has no target — it archives done and cancelled tickets across all workspaces."
    )
}

/// The reply to `/archive`: how many tickets were archived, or why it failed.
#[must_use]
pub(crate) fn archive_reply(result: Result<u64>) -> String {
    match result {
        Ok(n) => format!(
            "Archived {n} ticket{} across all workspaces.",
            if n == 1 { "" } else { "s" }
        ),
        Err(e) => format!("Failed to archive tickets: {e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::test::TicketFixture;

    /// The `/board` line format is pinned: the channel's HTML conversion relies on it.
    #[test]
    fn board_line_is_pinned() {
        assert_eq!(
            format_board_line(TicketPhase::InDevelopment, "mahbot-123", "Title", None),
            "🔨 `mahbot-123` Title"
        );
        assert_eq!(
            format_board_line(
                TicketPhase::InDevelopment,
                "mahbot-123",
                "Title",
                Some((12, 3))
            ),
            "🔨 `mahbot-123` Title (+12/-3)"
        );
        assert_eq!(
            format_board_line(TicketPhase::Done, "mahbot-1234", "Some title", Some((0, 0))),
            "✅ `mahbot-1234` Some title (+0/-0)"
        );
    }

    /// Done tickets show their recorded commit stats; WIP tickets show their workspace's
    /// working-tree stats; every other ticket keeps its bare line.
    #[test]
    fn board_listing_appends_diff_stats_only_to_done_and_wip_tickets() {
        let mut done = TicketFixture::new("mahbot-1", TicketPhase::Done)
            .title("Done")
            .build();
        done.commit_hash = Some("abc123".into());
        done.lines_added = Some(12);
        done.lines_removed = Some(3);

        let mut done_without_counts = TicketFixture::new("mahbot-2", TicketPhase::Done)
            .title("No counts")
            .build();
        done_without_counts.commit_hash = Some("abc123".into());

        let wip = TicketFixture::new("mahbot-3", TicketPhase::InDevelopment)
            .title("Developing")
            .workspace("wip_ws")
            .build();
        let clean = TicketFixture::new("mahbot-4", TicketPhase::InSanitation)
            .title("Clean")
            .workspace("clean_ws")
            .build();
        let unreadable = TicketFixture::new("mahbot-5", TicketPhase::Verification)
            .title("Unreadable")
            .workspace("gone_ws")
            .build();
        let queued = TicketFixture::new("mahbot-6", TicketPhase::Queued)
            .title("Queued")
            .workspace("wip_ws")
            .build();

        let tickets = [
            &done,
            &done_without_counts,
            &wip,
            &clean,
            &unreadable,
            &queued,
        ];
        let wip_stats = HashMap::from([
            ("wip_ws".to_string(), (7, 2)),
            ("clean_ws".to_string(), (0, 0)),
        ]);

        assert_eq!(
            board_listing_text(&tickets, &wip_stats),
            "All workspaces — 6 tickets\n\
             ✅ `mahbot-1` Done (+12/-3)\n\
             ✅ `mahbot-2` No counts\n\
             🔨 `mahbot-3` Developing (+7/-2)\n\
             🧹 `mahbot-4` Clean (+0/-0)\n\
             🎯 `mahbot-5` Unreadable\n\
             ⏳ `mahbot-6` Queued"
        );
    }

    /// WIP stats are read once from each workspace's working tree, including untracked files; a
    /// workspace that is not a readable repository simply has no entry.
    #[tokio::test]
    async fn wip_workspace_stats_reads_the_working_tree() {
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_test_stores().await;
        let (repo_dir, repo_path) = crate::util::test::init_temp_repo();
        let ws = crate::util::test::create_test_workspace(
            repo_path.to_str().unwrap(),
            "board_wip_stats_ws",
        )
        .await;
        std::fs::write(
            repo_path.join("test.txt"),
            b"line1\nline2\nchanged\nline4\n",
        )
        .unwrap();
        std::fs::write(repo_path.join("new.txt"), b"a\nb\n").unwrap();

        let wip = TicketFixture::new("mahbot-wip", TicketPhase::InDevelopment)
            .workspace(&ws.name)
            .build();
        let unreadable = TicketFixture::new("mahbot-gone", TicketPhase::Verification)
            .workspace("board_missing_ws")
            .build();
        let stats = wip_workspace_stats(&[&wip, &unreadable]).await;

        assert_eq!(stats.get(&ws.name), Some(&(4, 1)));
        assert!(!stats.contains_key("board_missing_ws"));
        drop(repo_dir);
    }
}
