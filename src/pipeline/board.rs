//! Ticket/board system — Turso-backed task management.

use crate::agent_messages::{MAX_SLOT_ROWS, Status};
use crate::db::{self, IntoParams, TxGuard, Value};
use anyhow::{Context, Result};
use chrono::{Duration, Utc};
use futures_util::future::join_all;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::sync::LazyLock;
use tracing::{debug, error, info, warn};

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

/// Every [`BOUNCE_NOTICE_INTERVAL`]-th return to development the Manager gets a bounce warning.
const BOUNCE_NOTICE_INTERVAL: i64 = 2;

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
        LAST_TRANSITION_ACTOR  => "last_transition_actor",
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TicketComment {
    pub role: String,
    /// The custom role that left the comment, snapshotted at work time; `None` is the shipped role.
    pub role_name: Option<String>,
    pub content: String,
    pub created_at: String,
}

impl TicketComment {
    /// The author label used when listing comments as feedback: the stage word for a stage
    /// comment, `manager`/`user`/`assistant` for the rest, with the custom role name appended
    /// when one staffed the comment.
    #[must_use]
    pub(crate) fn author_label(&self) -> String {
        let base = if self.role.starts_with("user:") {
            "user"
        } else if self.role == crate::Role::Manager.as_str() {
            "manager"
        } else if self.role == crate::Role::Assistant.as_str() {
            "assistant"
        } else if self.role == crate::pipeline::analysis::STAGE {
            "analysis"
        } else if self.role == crate::pipeline::verification::STAGE {
            "verification"
        } else if self.role == crate::pipeline::sanitation::STAGE {
            "sanitation"
        } else if self.role == crate::Role::Engineer.as_str() {
            "engineer"
        } else {
            self.role.as_str()
        };
        match self
            .role_name
            .as_deref()
            .map(str::trim)
            .filter(|name| !name.is_empty())
        {
            Some(name) if name != base => format!("{base} ({name})"),
            _ => base.to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ticket {
    pub id: String,
    pub title: String,
    pub description: String,
    pub phase: TicketPhase,
    /// The identity that made the last phase change; on a bounce back to development it names the
    /// stage the ticket came from.
    pub last_transition_actor: String,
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
    /// [`Self::detailed_display_limited`], and `preserve_full_output` disables the default
    /// ~5000-character tool-output truncation for it. Agent tool calls depend on this exact format.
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
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Serialize,
    Deserialize,
    strum::Display,
    strum::AsRefStr,
    strum::EnumIter,
)]
#[serde(rename_all = "snake_case")]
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

/// The board output's character budget: `board` and the shortened `ticket` view bound themselves,
/// alongside [`BOARD_LINE_LIMIT`] since a title, a description and a comment are all unbounded.
/// `ticket` with `full: true` is exempt.
const OUTPUT_CHAR_LIMIT: usize = 24_000;
const BOARD_LINE_LIMIT: usize = 100;

/// Parse a board `--phase` value: `archived` is refused, any other word must be a phase token.
pub(crate) fn parse_board_phase(phase: Option<&str>) -> Result<Option<TicketPhase>> {
    match phase {
        Some(s) if s.eq_ignore_ascii_case("archived") => {
            anyhow::bail!(
                "Archived tickets are never listed — archiving is a one-way visibility switch that hides a ticket from every listing, and a single archived ticket stays readable with `ticket` by its id."
            );
        }
        // `TicketPhase::from_str`'s error already lists the valid phases.
        Some(s) => Ok(Some(s.parse::<TicketPhase>()?)),
        None => Ok(None),
    }
}

/// Render the board listing from the tickets the head returned.
pub(crate) fn render_board_listing(tickets: &[Ticket]) -> String {
    if tickets.is_empty() {
        return "No tickets found.".to_string();
    }
    let total = tickets.len();
    let mut lines = Vec::new();
    let mut chars = 0;
    for t in tickets {
        let mut line = t.short_display();
        let line_chars = line.chars().count();
        if !lines.is_empty()
            && (lines.len() == BOARD_LINE_LIMIT || chars + line_chars > OUTPUT_CHAR_LIMIT)
        {
            break;
        }
        // The first line is always shown — never "the first 0 of N tickets" — so a line over the
        // whole budget is cut.
        if line_chars > OUTPUT_CHAR_LIMIT {
            line = crate::util::cut_chars(&line, OUTPUT_CHAR_LIMIT);
            chars += OUTPUT_CHAR_LIMIT + 1;
        } else {
            chars += line_chars + 1;
        }
        lines.push(line);
    }
    let shown = lines.len();
    let mut out = String::from("Tickets:\n");
    for line in &lines {
        let _ = writeln!(out, "{line}");
    }
    if shown < total {
        let _ = write!(
            out,
            "\n(partial listing: showing the first {shown} of {total} tickets — \
             narrow it with `phase`, name a single `workspace`, or read one ticket with `ticket`.)"
        );
    }
    out
}

/// Render one ticket in the CLI's `ticket` form.
pub(crate) fn render_ticket(ticket: &Ticket, full: bool) -> String {
    if full {
        return ticket.detailed_display();
    }
    let shortened = ticket.detailed_display_limited();
    // The newest comments come back in full, so this still bounds a huge one; `full: true` is the
    // unbounded read.
    if shortened.chars().count() <= OUTPUT_CHAR_LIMIT {
        return shortened;
    }
    format!(
        "{}\n(shortened view cut short — pass `full: true` for the ticket whole and unclipped.)",
        crate::util::cut_chars(&shortened, OUTPUT_CHAR_LIMIT)
    )
}

/// Comma-joined display names of every enum variant, for `FromStr` refusal messages.
fn enum_names<T: strum::IntoEnumIterator + std::fmt::Display>() -> String {
    T::iter()
        .map(|value| value.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

/// Parse an enum variant by its string token, with a refusal message naming the kind and the valid
/// tokens.
fn parse_enum<T: strum::IntoEnumIterator + AsRef<str>>(
    s: &str,
    kind: &str,
    valid: &str,
    names: &str,
) -> anyhow::Result<T> {
    T::iter()
        .find(|value| value.as_ref() == s)
        .ok_or_else(|| anyhow::anyhow!("Invalid {kind} '{s}'. Valid {valid}: {names}"))
}

/// Valid label names, pre-computed once for the refusal message.
static ALL_TICKET_LABEL_NAMES: LazyLock<String> = LazyLock::new(enum_names::<TicketLabel>);

impl std::str::FromStr for TicketLabel {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        parse_enum(s, "ticket label", "labels", &ALL_TICKET_LABEL_NAMES)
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
    Deserialize,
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
static ALL_TICKET_PHASE_NAMES: LazyLock<String> = LazyLock::new(enum_names::<TicketPhase>);

impl std::str::FromStr for TicketPhase {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        // Case-sensitive.
        parse_enum(s, "phase", "phases", &ALL_TICKET_PHASE_NAMES)
    }
}

/// Bundles an `UPDATE tickets` statement with its bound parameters and the ticket id it targets.
/// Phase transitions execute the SQL directly (their zero-row outcome needs its own explanation);
/// the other producers go through [`PreparedUpdate::execute_and_cancel`], which uses `ticket_id`
/// for the not-found check.
struct PreparedUpdate {
    sql: String,
    params: Vec<db::Value>,
    ticket_id: String,
}

impl PreparedUpdate {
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

    /// Allocate the next ticket id and validate prerequisites inside `tx`: the new id must not
    /// appear in its own prerequisites, and every prerequisite must exist in the same workspace.
    ///
    /// Validation runs inside the transaction through its own guard; see [`TxGuard::query`] for why
    /// that is the only read the transaction's work may use.
    async fn allocate_ticket_id_tx(
        tx: &TxGuard<'_>,
        workspace_name: &str,
        prerequisites: &[String],
    ) -> Result<String> {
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
        Self::validate_prerequisites(tx, prerequisites, workspace_name).await?;
        Ok(id)
    }

    pub(crate) async fn create_ticket(&self, params: &TicketParams) -> Result<String> {
        let params = params.clone();
        crate::db::write_tx(&self.conn, move |tx| {
            let params = params.clone();
            Box::pin(async move {
                let id =
                    Self::allocate_ticket_id_tx(tx, &params.workspace_name, &params.prerequisites)
                        .await?;
                Self::insert_ticket_tx(tx, &id, &params, None).await?;
                Ok(id)
            })
        })
        .await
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
        let supersede_id = supersede_id.to_string();
        let params = params.clone();
        let actor = actor.to_string();
        let cancel_id = supersede_id.clone();
        let (new_id, stopped) = crate::db::write_tx(&self.conn, move |tx| {
            let supersede_id = supersede_id.clone();
            let params = params.clone();
            let actor = actor.clone();
            Box::pin(async move {
                let new_id =
                    Self::allocate_ticket_id_tx(tx, &params.workspace_name, &params.prerequisites)
                        .await?;

                // Verify the superseded ticket exists, is in the same workspace and is not
                // finished.
                let rows = tx
                    .query(
                        "SELECT workspace_name, phase FROM tickets WHERE id = ?1",
                        db::params![supersede_id.as_str()],
                    )
                    .await?;
                let row = rows.into_iter().next().ok_or_else(|| {
                    anyhow::anyhow!("Superseded ticket not found: {supersede_id}")
                })?;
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
                    return Err(Self::finished_ticket_error(&supersede_id, "superseded"));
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
                            supersede_id.as_str(),
                            new_id.as_str(),
                            actor.as_str(),
                        ],
                    )
                    .await?;
                Self::ensure_ticket_found(cancelled_rows, &supersede_id)?;
                let stopped = stop_ticket_stage_tx(tx, &supersede_id).await?;

                Self::insert_ticket_tx(tx, &new_id, &params, Some(&supersede_id)).await?;

                Self::rewire_dependents_tx(tx, &supersede_id, &new_id, &params.workspace_name)
                    .await?;

                // No chronicle push: supersede is only reachable through agent tools, which are
                // silent.
                Ok((new_id, stopped))
            })
        })
        .await?;
        // The stage rows are already stopped in the transaction; cancel the ticket's live agents
        // after it commits (never inside a retried transaction).
        crate::agent_messages::signal_stopped(&stopped);
        crate::agent::registry::AGENT_REGISTRY.cancel_by_ticket_id(&cancel_id);
        crate::agent_messages::settle_cleanups().await;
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
            last_transition_actor: row
                .get::<Option<String>>(COL_TICKET_LAST_TRANSITION_ACTOR)?
                .unwrap_or_default(),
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
        now: &str,
    ) -> PreparedUpdate {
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

    /// Update ticket phase. Stops the ticket's stage inside the transition transaction and cancels
    /// its live agents after commit; the pipeline's own transitions notify the workspace Manager
    /// separately.
    pub async fn transition_to(
        &self,
        ticket_id: &str,
        target_phase: TicketPhase,
        actor: &str,
    ) -> Result<()> {
        let ticket_id_owned = ticket_id.to_string();
        let actor_owned = actor.to_string();
        let stopped = crate::db::write_tx(&self.conn, move |tx| {
            let ticket_id = ticket_id_owned.clone();
            let actor = actor_owned.clone();
            Box::pin(async move {
                Self::transition_to_tx(tx, &ticket_id, None, target_phase, &actor).await
            })
        })
        .await?;
        let Some(stopped) = stopped else {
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
        };
        crate::agent_messages::signal_stopped(&stopped);
        finish_transition(ticket_id).await;
        Ok(())
    }

    /// Record the commit a sanitation pass produced. Not a phase change, so no transition actor.
    pub(crate) async fn set_commit_info(
        &self,
        ticket_id: &str,
        hash: &str,
        lines_added: i64,
        lines_removed: i64,
    ) -> Result<()> {
        self.conn
            .execute(
                "UPDATE tickets SET commit_hash = ?1, lines_added = ?2, lines_removed = ?3, \
                 updated_at = ?4 WHERE id = ?5",
                db::params![hash, lines_added, lines_removed, db::now(), ticket_id],
            )
            .await?;
        Ok(())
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
        let rows = self.conn.execute(&prepared.sql, prepared.params).await?;
        Self::ensure_ticket_found(rows, ticket_id)
    }

    /// Transactional variant of [`transition_to`](Self::transition_to). Stops the ticket's stage
    /// rows in the transaction and returns the conversations whose rows were stopped (the caller
    /// signals their live turns after commit); it does NOT cancel registered agents inside the
    /// transaction.
    ///
    /// `Some(stopped)` when the guard matched and the row was updated; `None` when no row matched,
    /// the board layer's expected no-op. A `done` ticket asked to move elsewhere is the exception:
    /// it returns the finished-ticket refusal as an error.
    pub(crate) async fn transition_to_tx(
        tx: &TxGuard<'_>,
        ticket_id: &str,
        expected_phase: Option<TicketPhase>,
        target_phase: TicketPhase,
        actor: &str,
    ) -> Result<Option<Vec<String>>> {
        let now = db::now();
        Self::transition_to_tx_at(tx, ticket_id, expected_phase, target_phase, actor, &now).await
    }

    /// [`transition_to_tx`] with the transition timestamp supplied, so a synchronous chronicle row
    /// can share the exact `updated_at` the CDC materializer later reads from the change event.
    pub(crate) async fn transition_to_tx_at(
        tx: &TxGuard<'_>,
        ticket_id: &str,
        expected_phase: Option<TicketPhase>,
        target_phase: TicketPhase,
        actor: &str,
        now: &str,
    ) -> Result<Option<Vec<String>>> {
        let prepared =
            Self::build_transition_sql(ticket_id, expected_phase, target_phase, actor, now);
        if tx.execute(&prepared.sql, prepared.params).await? > 0 {
            return Ok(Some(stop_ticket_stage_tx(tx, ticket_id).await?));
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
        Ok(None)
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
    /// A comment from a user, Manager, Assistant or system is delivered as a note row to every
    /// live stage-slot conversation; a stage's own comment is marked delivered immediately. With
    /// no live slot, the comment waits until a slot's first row renders the ticket snapshot, or is
    /// marked immediately when no stage pass is active.
    pub async fn add_comment(
        &self,
        ticket_id: &str,
        role: &str,
        role_name: Option<&str>,
        content: &str,
    ) -> Result<()> {
        let conn = &self.conn;
        let ticket_id = ticket_id.to_string();
        let role = role.to_string();
        let role_name = role_name.map(str::to_string);
        let content = content.to_string();
        let slots = crate::db::write_tx(conn, move |tx| {
            let ticket_id = ticket_id.clone();
            let role = role.clone();
            let role_name = role_name.clone();
            let content = content.clone();
            Box::pin(async move {
                Self::add_comment_tx(tx, &ticket_id, &role, role_name.as_deref(), &content).await
            })
        })
        .await?;
        for slot in slots {
            crate::agent_messages::wake(&slot);
        }
        Ok(())
    }

    /// Transactional [`add_comment`](Self::add_comment): masks `content`, inserts the comment, and
    /// delivers it to every live stage-slot conversation in the same transaction. Returns the slot
    /// conversations that received a note row so the caller can wake them after commit.
    pub(crate) async fn add_comment_tx(
        tx: &TxGuard<'_>,
        ticket_id: &str,
        role: &str,
        role_name: Option<&str>,
        content: &str,
    ) -> Result<Vec<String>> {
        let content = crate::util::control_token::neutralize(content);
        let comment_id = crate::generate_id();
        let now = db::now();
        let stage_comment = is_stage_comment_role(role);
        let delivered_at: Option<&str> = stage_comment.then_some(now.as_str());
        tx.execute(
            "INSERT INTO ticket_comments \
             (id, ticket_id, role, role_name, content, created_at, delivered_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            db::params![
                comment_id.as_str(),
                ticket_id,
                role,
                role_name,
                content.as_ref(),
                now.as_str(),
                delivered_at
            ],
        )
        .await?;
        tx.execute(
            "UPDATE tickets SET updated_at = ?1 WHERE id = ?2",
            db::params![now.as_str(), ticket_id],
        )
        .await?;

        if stage_comment {
            return Ok(Vec::new());
        }
        let slots = live_slot_conversations_tx(tx, ticket_id).await?;
        if slots.is_empty() {
            // With no live slot a comment waits for the pass's first slot (a fresh slot
            // conversation renders the whole ticket); once the stage finished there is no more
            // slot to wait for.
            if active_stage_row_tx(tx, ticket_id).await?.is_none() {
                mark_comment_delivered_tx(tx, &comment_id).await?;
            }
            return Ok(Vec::new());
        }
        let workspace: String = tx
            .query(
                "SELECT workspace_name FROM tickets WHERE id = ?1",
                db::params![ticket_id],
            )
            .await?
            .first()
            .and_then(|row| row.get::<String>(0).ok())
            .unwrap_or_default();
        let sender = Self::comment_sender_tx(tx, ticket_id, &workspace, role).await?;
        for slot in &slots {
            let note = crate::agent_messages::NewMessage::new(
                slot.clone(),
                sender.clone(),
                content.as_ref(),
            )
            .request(false)
            .workspace(workspace.clone())
            .work(Some(comment_work(&comment_id)));
            crate::agent_messages::insert_tx(tx, &note).await?;
        }
        // A slot conversation between rows receives the comment with its next row; only when none
        // is waiting is this the last delivery.
        if !awaiting_slot_conversations_tx(tx, ticket_id).await? {
            mark_comment_delivered_tx(tx, &comment_id).await?;
        }
        Ok(slots)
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
        // The IN-list placeholders derive from WORKING_PHASES via `sql_in_placeholders`, and the
        // text stays invariant, keeping the statement-cache contract.
        let phase_placeholders = db::sql_in_placeholders(WORKING_PHASES.len());
        let sql = format!(
            "SELECT {TICKET_COLUMNS} FROM tickets \
             WHERE workspace_name = ? \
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

    /// Move all non-archived Queued tickets in the workspace to Planning inside the caller's
    /// transaction — the circuit breaker's drain, atomic with the trip. Returns how many moved.
    pub(crate) async fn drain_queued_to_planning_tx(
        tx: &TxGuard<'_>,
        workspace_name: &str,
        actor: &str,
    ) -> Result<u64> {
        let now = db::now();
        let updated = tx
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
                // Backlog, Analysis, Planning, Failed, and any future phase fall to pending.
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
            .query_map_strict(&sql, db::params![sanitized.clone()], |row| {
                let id: String = row.get(0)?;
                Ok::<_, anyhow::Error>(id)
            })
            .await
        {
            Ok(items) => Ok(items),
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
/// ticket's workspace working-tree counts. WIP means the phase occupies the pipeline.
fn board_diff_stat(ticket: &Ticket, wip_stats: &HashMap<String, (i64, i64)>) -> Option<(i64, i64)> {
    if ticket.phase == TicketPhase::Done {
        done_commit_stats(ticket)
    } else if ticket.phase.is_pipeline_occupied() {
        wip_stats.get(&ticket.workspace_name).copied()
    } else {
        None
    }
}

/// `None` for a bare number, `Some(prefix)` for `{prefix}-{seq}`; the shape mirrors
/// `workspace::validate_name`. The second element is always the digit sequence; a prefixed id's
/// full form is the trimmed raw text.
pub(crate) fn parse_ticket_id(raw: &str) -> Result<(Option<&str>, &str)> {
    let id = raw.trim();
    anyhow::ensure!(!id.is_empty(), "Ticket ID must not be empty");
    let seq_ok = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    if seq_ok(id) {
        return Ok((None, id));
    }
    if let Some((prefix, seq)) = id.rsplit_once('-') {
        let prefix_ok = prefix.starts_with(|c: char| c.is_ascii_alphabetic())
            && prefix.chars().all(|c| c.is_ascii_alphabetic() || c == '_');
        if prefix_ok && seq_ok(seq) {
            return Ok((Some(prefix), seq));
        }
    }
    anyhow::bail!("Invalid ticket ID '{id}' — expected a bare number or '<workspace>-<number>'")
}

/// Resolve `name` to a managed workspace — never a personal or `personal:*` row. A miss names the
/// live set, since the admin's context block may predate an add or a delete.
pub(crate) async fn managed_workspace(name: &str) -> Result<crate::Workspace> {
    let name = name.trim();
    let workspaces = crate::users::managed_workspaces().await?;
    if let Some(ws) = workspaces.iter().find(|ws| ws.name == name) {
        return Ok(ws.clone());
    }
    let managed = if workspaces.is_empty() {
        "none".to_string()
    } else {
        workspaces
            .iter()
            .map(|ws| ws.name.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    };
    Err(if crate::users::is_personal_workspace(name) {
        anyhow::anyhow!(
            "'{name}' is a personal space, not a managed workspace — personal spaces have \
             no pipeline and no board; managed workspaces: {managed}"
        )
    } else {
        anyhow::anyhow!(
            "No managed workspace exists under the name '{name}' — managed workspaces: {managed}"
        )
    })
}

/// Resolve a full `<workspace>-<number>` ticket id, refusing other spellings with the expected
/// form.
pub(crate) async fn managed_ticket_id(raw: &str) -> Result<String> {
    let id = raw.trim();
    let Ok((Some(prefix), _)) = parse_ticket_id(id) else {
        return Err(anyhow::anyhow!(
            "Ticket id '{id}' is not a full '<workspace>-<number>' id — `ticket` and `comment` \
             are addressed by a ticket's full id, which already carries its workspace."
        ));
    };
    managed_workspace(prefix).await?;
    Ok(id.to_string())
}

/// The live tickets of the managed workspaces, optionally narrowed to one workspace and/or phase.
pub(crate) async fn managed_board_tickets(
    only: Option<&str>,
    phase: Option<TicketPhase>,
) -> Result<Vec<Ticket>> {
    let workspaces = crate::users::managed_workspaces().await?;
    let only = match only {
        Some(name) => Some(managed_workspace(name).await?.name),
        None => None,
    };
    let mut tickets = store().list_all_tickets(None, phase).await?;
    tickets.retain(|t| {
        workspaces.iter().any(|ws| ws.name == t.workspace_name)
            && only.as_ref().is_none_or(|name| name == &t.workspace_name)
    });
    Ok(tickets)
}

/// Resolve a full managed ticket id and read the ticket.
pub(crate) async fn managed_board_ticket(raw: &str) -> Result<(String, Option<Ticket>)> {
    let id = managed_ticket_id(raw).await?;
    let ticket = store().get_ticket(&id).await?;
    Ok((id, ticket))
}

/// Leave a comment on a ticket after validating its content and existence; returns the resolved
/// ticket id. `author` is the stored role label (`user:<account>` for the CLI/GUI surface,
/// `assistant` for the agent-facing workspace tool).
pub(crate) async fn add_ticket_comment(
    raw_ticket_id: &str,
    content: &str,
    author: &str,
    managed_only: bool,
) -> Result<String> {
    anyhow::ensure!(
        !content.trim().is_empty(),
        "usage: \"content\" is empty — hint: pass the note's text to leave on the ticket"
    );
    let ticket_id = if managed_only {
        managed_ticket_id(raw_ticket_id).await?
    } else {
        raw_ticket_id.trim().to_string()
    };
    if store().get_ticket_phase(&ticket_id).await?.is_none() {
        anyhow::bail!("Ticket {ticket_id} not found — no note was left.");
    }
    store()
        .add_comment(&ticket_id, author, None, content)
        .await?;
    Ok(ticket_id)
}

/// The uncommitted working-tree diff stat for every workspace that holds a WIP ticket, computed at
/// most once per workspace. A workspace that cannot be looked up or read is absent, so its tickets
/// get no suffix.
pub(crate) async fn wip_workspace_stats(tickets: &[&Ticket]) -> HashMap<String, (i64, i64)> {
    let names: HashSet<&str> = tickets
        .iter()
        .filter(|ticket| ticket.phase.is_pipeline_occupied())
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

/// Whether a comment's author is the stage itself (anything other than a user, Manager,
/// Assistant or the system): a stage's own comment is marked delivered immediately and never
/// routed back into its own live slots.
fn is_stage_comment_role(role: &str) -> bool {
    !role.starts_with("user:")
        && role != crate::Role::Manager.as_str()
        && role != crate::Role::Assistant.as_str()
        && role != crate::agent::role::SYSTEM_ROLE
}

/// The four stage-authored comment roles that route to the ticket's stage conversation.
fn is_known_stage_role(role: &str) -> bool {
    role == crate::pipeline::analysis::STAGE
        || role == crate::pipeline::verification::STAGE
        || role == crate::pipeline::sanitation::STAGE
        || role == crate::Role::Engineer.as_str()
}

impl BoardStore {
    /// The `messages.sender` a ticket comment's note row carries: the user itself, the workspace's
    /// Manager or the admin Assistant conversation, the ticket's stage conversation for a known
    /// stage role, or `system` when the role has no conversation to name.
    pub(crate) async fn comment_sender_tx(
        tx: &TxGuard<'_>,
        ticket_id: &str,
        workspace: &str,
        role: &str,
    ) -> Result<String> {
        if role.starts_with("user:") {
            return Ok(role.to_string());
        }
        let conv = if role == crate::Role::Manager.as_str() {
            crate::conversations::find_named_tx(
                tx,
                &crate::conversations::NewConversation::new(crate::conversations::Kind::Manager)
                    .scope(workspace)
                    .workspace(workspace)
                    .account(crate::users::ADMIN_USER_NAME),
            )
            .await?
        } else if role == crate::Role::Assistant.as_str() {
            crate::conversations::find_named_tx(
                tx,
                &crate::conversations::NewConversation::new(crate::conversations::Kind::Assistant)
                    .account(crate::users::ADMIN_USER_NAME),
            )
            .await?
        } else if is_known_stage_role(role) {
            crate::conversations::find_stage_tx(tx, ticket_id).await?
        } else {
            None
        };
        Ok(conv.map_or_else(|| crate::agent_messages::SYSTEM.to_string(), |conv| conv.id))
    }
}

/// Mark one comment delivered inside the caller's transaction.
async fn mark_comment_delivered_tx(tx: &TxGuard<'_>, comment_id: &str) -> Result<()> {
    tx.execute(
        "UPDATE ticket_comments SET delivered_at = ?1 WHERE id = ?2 AND delivered_at IS NULL",
        db::params![db::now(), comment_id],
    )
    .await?;
    Ok(())
}

/// The `work` JSON a comment note carries: the comment it delivers, so a retry row placed in the
/// same slot conversation does not deliver the same comment twice.
#[must_use]
pub(crate) fn comment_work(comment_id: &str) -> serde_json::Value {
    serde_json::json!({ "comment_id": comment_id })
}

/// The undelivered comments of a ticket, oldest first, as `(comment id, role, content)`. Called
/// when a slot row is placed: a fresh slot conversation renders the whole ticket in its snapshot,
/// and a retry row carries the comments the slot conversation has not seen yet under their author's
/// sender.
pub(crate) async fn undelivered_comments_tx(
    tx: &TxGuard<'_>,
    ticket_id: &str,
) -> Result<Vec<(String, String, String)>> {
    let rows = tx
        .query(
            "SELECT id, role, content FROM ticket_comments \
             WHERE ticket_id = ?1 AND delivered_at IS NULL ORDER BY created_at ASC",
            db::params![ticket_id],
        )
        .await?;
    let mut out = Vec::with_capacity(rows.len());
    for row in &rows {
        out.push((
            row.get::<String>(0)?,
            row.get::<String>(1)?,
            crate::util::control_token::neutralize_owned(row.get::<String>(2)?),
        ));
    }
    Ok(out)
}

/// Whether a comment note already went to `slot`: a live slot received the comment as a note row
/// when it was added, so its retry row must not deliver it again.
pub(crate) async fn comment_noted_to_tx(
    tx: &TxGuard<'_>,
    slot: &str,
    comment_id: &str,
) -> Result<bool> {
    let rows = tx
        .query(
            "SELECT work FROM messages WHERE addressee = ?1 AND work IS NOT NULL",
            db::params![slot],
        )
        .await?;
    for row in &rows {
        let raw: Option<String> = row.get(0).ok().flatten();
        let Some(work) = raw
            .as_deref()
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(raw).ok())
        else {
            continue;
        };
        if work.get("comment_id").and_then(serde_json::Value::as_str) == Some(comment_id) {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(crate) async fn mark_comments_delivered_tx(tx: &TxGuard<'_>, ticket_id: &str) -> Result<()> {
    tx.execute(
        "UPDATE ticket_comments SET delivered_at = ?1 \
         WHERE ticket_id = ?2 AND delivered_at IS NULL",
        db::params![db::now(), ticket_id],
    )
    .await?;
    Ok(())
}

/// The ticket's active stage row: the unfinished top-level row of its stage conversation.
pub(crate) async fn active_stage_row_tx(tx: &TxGuard<'_>, ticket_id: &str) -> Result<Option<i64>> {
    let rows = tx
        .query(
            "SELECT m.id FROM messages m \
             JOIN conversations c ON c.id = m.addressee \
             WHERE c.kind = 'stage' AND c.ticket = ?1 AND m.parent IS NULL \
               AND m.status IN ('queued', 'running') ORDER BY m.id DESC LIMIT 1",
            db::params![ticket_id],
        )
        .await?;
    Ok(rows.first().and_then(|row| row.get::<i64>(0).ok()))
}

/// The active pass's live slot conversations: the slot conversations of the ticket's active stage
/// row that have an unfinished (`queued`/`running`) row. A slot conversation carries the ticket
/// through `(parent, step)`, not its own `ticket` column.
async fn live_slot_conversations_tx(tx: &TxGuard<'_>, ticket_id: &str) -> Result<Vec<String>> {
    let Some(stage_row_id) = active_stage_row_tx(tx, ticket_id).await? else {
        return Ok(Vec::new());
    };
    let rows = tx
        .query(
            "SELECT DISTINCT s.addressee FROM messages s \
             JOIN conversations c ON c.id = s.addressee \
             WHERE s.parent = ?1 AND c.kind = 'stage-slot' \
               AND EXISTS (SELECT 1 FROM messages m \
                           WHERE m.addressee = s.addressee \
                             AND m.status IN ('queued', 'running'))",
            db::params![stage_row_id],
        )
        .await?;
    let mut slots = Vec::with_capacity(rows.len());
    for row in &rows {
        slots.push(row.get::<String>(0)?);
    }
    Ok(slots)
}

/// Whether the ticket's active stage pass has an existing slot conversation that is between rows
/// and will receive another row: its latest row failed or its answer did not parse, and the slot
/// still has rows left. Such a slot receives an undelivered comment with its next row, so the
/// comment must not be marked delivered yet. A settled slot, a slot of an earlier pass and a
/// stopped slot do not count.
pub(crate) async fn awaiting_slot_conversations_tx(
    tx: &TxGuard<'_>,
    ticket_id: &str,
) -> Result<bool> {
    let Some(stage_row_id) = active_stage_row_tx(tx, ticket_id).await? else {
        return Ok(false);
    };
    let Some(work) = stage_row_work_tx(tx, stage_row_id).await? else {
        return Ok(false);
    };
    let Some(phase) = phase_from_work(&work) else {
        return Ok(false);
    };
    let rules = crate::pipeline::stage_engine::slot_parse_rules(Some(&work));
    let rows = tx
        .query(
            "SELECT step, status, answer FROM messages \
             WHERE parent = ?1 AND step IS NOT NULL ORDER BY id DESC",
            db::params![stage_row_id],
        )
        .await?;
    let mut per_step: std::collections::HashMap<i64, (i64, Status, Option<String>)> =
        std::collections::HashMap::new();
    for row in &rows {
        let step: i64 = row.get(0)?;
        let status_raw: String = row.get(1)?;
        let Some(status) = Status::parse(&status_raw) else {
            continue;
        };
        let entry = per_step.entry(step).or_insert((0, status, None));
        entry.0 += 1;
        if entry.0 == 1 {
            entry.1 = status;
            entry.2 = row.get::<Option<String>>(2).ok().flatten();
        }
    }
    Ok(per_step.iter().any(|(step, (count, status, answer))| {
        if status.is_unfinished() || *count >= i64::try_from(MAX_SLOT_ROWS).unwrap_or(i64::MAX) {
            return false;
        }
        match status {
            Status::Failed => true,
            Status::Done => {
                let rule = rules.get(step);
                !crate::pipeline::stage_engine::slot_answer_parses(
                    phase,
                    rule.map_or("", |rule| rule.cohort.as_str()),
                    answer.as_deref().unwrap_or_default(),
                    rule.and_then(|rule| rule.expected_blockers),
                )
            }
            _ => false,
        }
    }))
}

/// The phase a stage row's `work` plan names.
fn phase_from_work(work: &serde_json::Value) -> Option<TicketPhase> {
    work.get("phase")
        .and_then(serde_json::Value::as_str)
        .and_then(|phase| phase.parse().ok())
}

/// The `work` JSON of a stage row.
async fn stage_row_work_tx(tx: &TxGuard<'_>, row_id: i64) -> Result<Option<serde_json::Value>> {
    let rows = tx
        .query(
            "SELECT work FROM messages WHERE id = ?1",
            db::params![row_id],
        )
        .await?;
    Ok(rows
        .first()
        .and_then(|row| row.get::<Option<String>>(0).ok().flatten())
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok()))
}

/// Stop a ticket's stage conversations inside the caller's transaction: every unfinished row
/// addressed to a `stage` conversation of the ticket is stopped.
async fn stop_ticket_stage_tx(tx: &TxGuard<'_>, ticket_id: &str) -> Result<Vec<String>> {
    let rows = tx
        .query(
            "SELECT id FROM conversations WHERE kind = 'stage' AND ticket = ?1",
            db::params![ticket_id],
        )
        .await?;
    let mut stopped = Vec::new();
    for row in &rows {
        let stage_id: String = row.get(0)?;
        for conv in
            crate::agent_messages::stop_for_addressee_tx(tx, &stage_id, Some("the ticket moved"))
                .await?
        {
            crate::agent_messages::push_distinct(&mut stopped, conv);
        }
    }
    Ok(stopped)
}

/// The post-transition side effects: cancel the ticket's live agents after the transition
/// committed. The ticket's stage rows are stopped in the transition transaction itself.
pub(crate) async fn finish_transition(ticket_id: &str) {
    crate::agent::registry::AGENT_REGISTRY.cancel_by_ticket_id(ticket_id);
    crate::agent_messages::settle_cleanups().await;
}

/// Run a transition's post-commit side effects: cancel the ticket's live agents, then wake the
/// slot conversations and the Manager conversation that received notes.
pub(crate) async fn after_transition(ticket_id: &str, slots: &[String], manager_id: Option<&str>) {
    finish_transition(ticket_id).await;
    for slot in slots {
        crate::agent_messages::wake(slot);
    }
    if let Some(manager_id) = manager_id {
        crate::agent_messages::wake(manager_id);
    }
}

/// Flush CDC and drain the workspace's buffered transitions for the Manager's next turn, so
/// routine hops wake nobody yet still reach him when any message does.
pub(crate) async fn drain_manager_updates(workspace_name: &str) -> String {
    if let Err(e) = crate::db::cdc::drain_once(&store().conn).await {
        warn!(
            workspace = workspace_name,
            error = %e,
            "CDC flush before Manager turn failed",
        );
    }
    crate::pipeline::chronicle::drain(workspace_name).await
}

/// The Manager conversation a notifying transition wrote to, and the chronicle cursor to advance
/// once the transition commits.
pub(crate) struct ManagerNotice {
    pub conversation_id: String,
    pub workspace_name: String,
    pub chronicle_last_id: i64,
}

/// Apply a ticket transition, its comments, the optional bounce increment and — when `notice` is
/// `Some` — the Manager's note inside the caller's transaction. `notice` carries the non-chronicle
/// context blocks ([`transition_notice_blocks`]); the `<ticket-updates>` block is read inside this
/// transaction after the transition's own hop is recorded, so it includes it. Returns
/// `Some((stopped, slots, manager))` when the transition applied: the conversations whose rows the
/// transition stopped, the live slot conversations that received a comment note and the Manager
/// note (the caller advances the chronicle cursor and wakes after commit via
/// [`after_transition`]). `None` when the guard matched no row.
#[expect(clippy::too_many_arguments)]
pub(crate) async fn transition_with_notice_tx(
    tx: &TxGuard<'_>,
    ticket: &Ticket,
    source: TicketPhase,
    target: TicketPhase,
    actor: &str,
    comments: &[(&str, Option<&str>, &str)],
    increment_bounce: bool,
    notice: Option<&[String]>,
) -> Result<Option<(Vec<String>, Vec<String>, Option<ManagerNotice>)>> {
    let now = db::now();
    let Some(stopped) =
        BoardStore::transition_to_tx_at(tx, &ticket.id, Some(source), target, actor, &now).await?
    else {
        return Ok(None);
    };
    if increment_bounce {
        BoardStore::increment_bounce_count_tx(tx, &ticket.id).await?;
    }
    let mut slots = Vec::new();
    for (role, role_name, content) in comments {
        slots.extend(BoardStore::add_comment_tx(tx, &ticket.id, role, *role_name, content).await?);
    }
    let manager = match notice {
        Some(extra_blocks) => {
            crate::pipeline::chronicle::record_transition_tx(
                tx,
                &ticket.id,
                &ticket.workspace_name,
                source,
                target,
                &now,
                actor,
            )
            .await?;
            let (drained, chronicle_last_id) =
                crate::pipeline::chronicle::pending_tx(tx, &ticket.workspace_name).await?;
            let mut blocks = vec![drained];
            blocks.extend(extra_blocks.iter().cloned());
            notify_transition_tx(tx, ticket, source, target, actor, &blocks)
                .await?
                .map(|conversation_id| ManagerNotice {
                    conversation_id,
                    workspace_name: ticket.workspace_name.clone(),
                    chronicle_last_id,
                })
        }
        None => None,
    };
    Ok(Some((stopped, slots, manager)))
}

/// The context blocks a transition's Manager note carries besides `<ticket-updates>`, and whether
/// the Manager is woken at all. `None` for a routine transition (no note, no wake): the hop is
/// only buffered in the chronicle for the next notification or Manager turn. `Some(blocks)` when
/// the Manager is needed — the ticket reached `planning`, `done` or `failed`, or a bounce landed
/// on the warning grid (every [`BOUNCE_NOTICE_INTERVAL`]-th return). CDC is flushed here so
/// buffered hops are materialized before the transition transaction reads them.
pub(crate) async fn transition_notice_blocks(
    ticket: &Ticket,
    source: TicketPhase,
    target: TicketPhase,
    increment_bounce: bool,
    failure_comment: Option<&str>,
    breaker_trip: bool,
) -> Option<Vec<String>> {
    let bounce_count = bounce_warning_mark(ticket.bounce_count, increment_bounce);
    let notify = matches!(
        target,
        TicketPhase::Planning | TicketPhase::Done | TicketPhase::Failed
    ) || bounce_count.is_some();
    if !notify || crate::session::SESSIONS.get().is_none() {
        return None;
    }
    let Ok(Some(ws)) = crate::workspace::store()
        .get_by_name(&ticket.workspace_name)
        .await
    else {
        error!(
            ticket = %ticket.id,
            workspace_name = %ticket.workspace_name,
            "Workspace resolution failed — notification skipped"
        );
        return Some(Vec::new());
    };
    if let Err(e) = crate::db::cdc::drain_once(&store().conn).await {
        warn!(
            ticket = %ticket.id,
            error = %e,
            "CDC flush before Manager notification failed",
        );
    }
    let mut blocks = Vec::new();
    if target == TicketPhase::Failed {
        let failure_details = failure_comment
            .map(str::trim)
            .filter(|comment| !comment.is_empty())
            .map_or_else(
                || {
                    crate::prompt::load_prompt("pipeline/unknown_failure_reason.md")
                        .trim()
                        .to_owned()
                },
                str::to_owned,
            );
        let mut workspace_status = pause_status_sentence(ws.paused);
        if breaker_trip {
            workspace_status = format!(
                "{} {workspace_status}",
                crate::prompt::load_prompt("pipeline/breaker_budget_exhausted.md").trim()
            );
        }
        blocks.push(crate::prompt::substitute(
            &crate::prompt::load_prompt("pipeline/failure_notification.md"),
            &[
                ("{{failure_details}}", &failure_details),
                ("{{workspace_status}}", &workspace_status),
            ],
        ));
    }
    if let Some(next) = bounce_count {
        let stage = stage_word(source);
        let feedback = failure_comment
            .map(str::trim)
            .filter(|comment| !comment.is_empty())
            .map_or_else(
                || {
                    crate::prompt::load_prompt("pipeline/bounce_warning_no_feedback.md")
                        .trim()
                        .to_owned()
                },
                |comment| format!("[{stage}]\n{comment}"),
            );
        let engineer_summary = ticket
            .comments
            .iter()
            .rev()
            .find(|comment| comment.role == crate::Role::Engineer.as_str())
            .map(|comment| comment.content.trim().to_owned())
            .filter(|summary| !summary.is_empty())
            .unwrap_or_else(|| {
                crate::prompt::load_prompt("pipeline/bounce_warning_no_engineer_summary.md")
                    .trim()
                    .to_owned()
            });
        blocks.push(crate::prompt::substitute(
            &crate::prompt::load_prompt("pipeline/bounce_warning.md"),
            &[
                ("{{ticket_id}}", &ticket.id),
                ("{{ticket_title}}", &ticket.title),
                ("{{bounce_count}}", &next.to_string()),
                ("{{stage}}", stage),
                ("{{feedback}}", &feedback),
                ("{{engineer_summary}}", &engineer_summary),
            ],
        ));
    }
    Some(blocks)
}

/// The return-to-development count for the bounce warning when this bounce lands on the notice
/// grid: `bounce_count` is the count before the increment, so matching exactly (never `>=`) keeps
/// each warning once per ticket.
fn bounce_warning_mark(bounce_count: i64, increment_bounce: bool) -> Option<i64> {
    if !increment_bounce {
        return None;
    }
    let next = bounce_count.checked_add(1)?;
    (next % BOUNCE_NOTICE_INTERVAL == 0).then_some(next)
}

/// The lowercase stage word a bounce came from, for the return-round prompt and bounce warning.
fn stage_word(source: TicketPhase) -> &'static str {
    match source {
        TicketPhase::Verification => "verification",
        TicketPhase::InSanitation => "sanitation",
        other => other.into(),
    }
}

/// Hand the workspace Manager a note row about a ticket transition inside the caller's
/// transaction, with the transition digest and the context blocks. Returns the Manager
/// conversation id to wake after commit.
async fn notify_transition_tx(
    tx: &TxGuard<'_>,
    ticket: &Ticket,
    source: TicketPhase,
    target: TicketPhase,
    actor: &str,
    blocks: &[String],
) -> Result<Option<String>> {
    if crate::session::SESSIONS.get().is_none() {
        return Ok(None);
    }
    let transition_log = format!(
        "[{actor}] {}: {} → {}",
        ticket.id,
        source.as_ref(),
        target.as_ref(),
    );
    let template = if carries_header(target) {
        "pipeline/notification.md"
    } else {
        "pipeline/notification_no_header.md"
    };
    let message = crate::prompt::substitute(
        &crate::prompt::load_prompt(template),
        &[
            ("{{ticket_id}}", &ticket.id),
            ("{{ticket_title}}", &ticket.title),
            ("{{ticket_phase}}", target.as_ref()),
            ("{{transition_log}}", &transition_log),
            ("{{body}}", &envelope_body(blocks)),
        ],
    );
    let admin = crate::users::ADMIN_USER_NAME;
    let manager = crate::conversations::ensure_named_tx(
        tx,
        &crate::conversations::NewConversation::new(crate::conversations::Kind::Manager)
            .scope(ticket.workspace_name.clone())
            .workspace(ticket.workspace_name.clone())
            .account(admin),
    )
    .await?;
    let note = crate::agent_messages::NewMessage::new(
        manager.id.clone(),
        crate::agent_messages::SYSTEM,
        message,
    )
    .request(false)
    .workspace(ticket.workspace_name.clone())
    .account(admin);
    crate::agent_messages::insert_tx(tx, &note).await?;
    Ok(Some(manager.id))
}

fn envelope_body(blocks: &[String]) -> String {
    blocks
        .iter()
        .map(|block| block.trim())
        .filter(|block| !block.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// Whether a transition's notification carries the ticket header — the transition line, separator
/// and the ticket's id, title and new phase. Keyed on the target phase.
fn carries_header(target: TicketPhase) -> bool {
    matches!(
        target,
        TicketPhase::Planning | TicketPhase::Done | TicketPhase::Failed
    )
}

/// The `{{workspace_status}}` fragment of the failed-ticket notice: whether the workspace is
/// paused.
fn pause_status_sentence(paused: bool) -> String {
    if paused {
        "The workspace is paused — every round on a ticket stops and no pipeline stage advances          until the workspace is resumed."
            .to_string()
    } else {
        "The workspace was not paused.".to_string()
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
        let _guard = crate::util::test::lock_and_init_test_stores().await;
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

    #[test]
    fn bounce_warning_marks_every_second_bounce_only() {
        assert_eq!(bounce_warning_mark(0, true), None);
        assert_eq!(bounce_warning_mark(1, true), Some(2));
        assert_eq!(bounce_warning_mark(2, true), None);
        assert_eq!(bounce_warning_mark(3, true), Some(4));
        assert_eq!(bounce_warning_mark(9, true), Some(10));
        assert_eq!(bounce_warning_mark(1, false), None);
    }
}
