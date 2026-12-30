//! The stage engine: the code body of a `Kind::Stage` conversation.
//!
//! One stage conversation per ticket owns one pass at a time: a top-level stage row is the pass,
//! its `work` JSON holds the plan (the phase, the staffed slots and each slot's full task), and
//! each slot is a child row addressed to a fresh `Kind::StageSlot` conversation. The engine places
//! the plan once, retries failed slots up to three rows, and consolidates the terminal outcomes
//! into the ticket's next transition. A slot that fails after three rows is a stage death: the
//! workspace pauses and the Manager receives one notice row in the same transaction. A phase whose
//! slot names a custom role the store could not read waits: a fresh pass returns its row to queued
//! without spending an attempt and never runs the shipped role in the owner's name.

use std::collections::HashMap;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tracing::warn;

use crate::Workspace;
use crate::agent_messages::{self, AgentMessage, MAX_SLOT_ROWS, NewMessage, Status};
use crate::conversations::{self, Conversation, Kind, NewConversation};
use crate::db::{self, Connection, TxGuard, params};
use crate::pipeline::board::{self, Ticket, TicketPhase};
use crate::pipeline::{analysis, development, notice, sanitation, verdict, verification};
use crate::prompt::{load_prompt_sections, substitute};
use crate::workspace_profile::{Slot, SlotRole, Staffed, StageStaffing};

/// An Analysis pass is retried once when no analyst answer parses; a further unparseable pass is
/// a stage death (pause + Manager notice).
const MAX_ANALYSIS_PASSES: i64 = 2;

/// The plan persisted on a pass's stage row `work` JSON.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct StagePlan {
    phase: String,
    pass: i64,
    staffing: serde_json::Value,
    slots: Vec<SlotPlan>,
    /// The verification pass's project-commands result, recorded when the concurrent run
    /// finishes; `None` while it is pending or when the workspace configures no commands.
    #[serde(default)]
    commands: Option<PlanCommands>,
    /// Whether the verification pass's project commands have not finished yet: the run is in
    /// flight, or the pass was interrupted before recording it and must run it again on resume.
    #[serde(default)]
    commands_pending: bool,
    /// Whether the code reviewers were dispatched this round.
    #[serde(default)]
    review_ran: bool,
    /// Whether the code review was skipped because the content is identical to the last reviewed
    /// base.
    #[serde(default)]
    review_skipped: bool,
    /// The content identity (`HEAD`) the reviewers were handed, read before the slots ran.
    #[serde(default)]
    review_head: Option<String>,
    /// The tree identity the reviewers were handed, read before the slots ran.
    #[serde(default)]
    review_tree: Option<String>,
    /// The analysis pass's consolidation result and escalation entries, once computed; absent on
    /// plans created before blocker escalation existed (the pass computes it on resume).
    #[serde(default)]
    escalation: Option<PlanEscalation>,
}

/// The analysis pass's consolidation state: the base comment and the whole deduplicated blocker
/// groups handed to the escalation cohort (empty when no group flagged a blocker).
#[derive(Debug, Clone, Serialize, Deserialize)]
struct PlanEscalation {
    base_comment: String,
    entries: Vec<String>,
}

/// The project-commands result persisted in a verification pass's plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct PlanCommands {
    section: String,
    passed: bool,
}

/// The verification pass's in-flight project-commands run: a future owned by the pass, so dropping
/// it (a pause, stop, drain or error) cancels the commands with the pass.
type ProjectCommandsRun = std::pin::Pin<
    Box<
        dyn std::future::Future<Output = anyhow::Result<Option<verification::ProjectCommands>>>
            + Send,
    >,
>;

/// What starting a pass's pending project-commands run hands back.
enum ProjectCommandsStart {
    /// No run is owed (or the workspace configures no commands any more).
    Idle,
    /// The run is in flight; the future is owned by the pass.
    Run(ProjectCommandsRun),
    /// The workspace is gone; the pass was stopped and must return.
    Stopped,
}

/// One slot of a pass: its index, the role the slot conversation runs as, the full task prompt and
/// the cohort label that names it in the consolidated outcome.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct SlotPlan {
    idx: i64,
    role: String,
    task: String,
    cohort: String,
}

/// What one slot produced once it is terminal.
#[derive(Debug, Clone)]
enum ParsedOutcome {
    Analysis(crate::AnalysisVerdict),
    BlockerVerification(analysis::BlockerVerificationVerdict),
    Engineer(String),
    Verdict(crate::Verdict),
    Sanitation(crate::SanitationVerdict),
}

/// A failed slot's reason, its plain response when one was produced, and the details the notice
/// reports for it.
#[derive(Debug, Clone)]
struct SlotFailure {
    reason: String,
    response: Option<String>,
    outcome: notice::Outcome,
    class: Option<String>,
    attempts: Option<usize>,
    error: String,
}

impl SlotFailure {
    /// A slot row that failed: the row's structured details when it carried them, else its reason.
    fn from_failed_row(row: &AgentMessage, reason: String) -> Self {
        let response = row.answer.clone();
        let has_text = response
            .as_deref()
            .is_some_and(|text| !text.trim().is_empty());
        let outcome = if has_text {
            notice::Outcome::VerdictUnreadable
        } else if row.failure_class.is_some() || reason == "no_response" {
            notice::Outcome::NoAnswer
        } else {
            notice::Outcome::DidNotFinish
        };
        let error = row
            .failure_error
            .clone()
            .unwrap_or_else(|| crate::util::failure_detail(&reason, "workspace stop"));
        Self {
            reason,
            response,
            outcome,
            class: row.failure_class.clone(),
            attempts: row.failure_attempts,
            error,
        }
    }

    /// A done row whose answer could not be parsed into a verdict.
    fn unreadable_verdict(reason: String, response: Option<String>) -> Self {
        let outcome = if response
            .as_deref()
            .is_some_and(|text| !text.trim().is_empty())
        {
            notice::Outcome::VerdictUnreadable
        } else {
            notice::Outcome::NoAnswer
        };
        let error = crate::util::failure_detail(&reason, "workspace stop");
        Self {
            reason,
            response,
            outcome,
            class: None,
            attempts: None,
            error,
        }
    }
    /// The non-empty response text of a failed slot, when one was produced.
    fn parse_text(&self) -> Option<&str> {
        self.response
            .as_deref()
            .filter(|text| !text.trim().is_empty())
    }

    /// Whether the slot produced an answer that could not be parsed into a verdict (fail-open:
    /// its plain response goes into the comment appendix). A failure without an answer is a
    /// technical failure and stays a stage death.
    fn is_parse_failed(&self) -> bool {
        self.parse_text().is_some()
    }

    /// The failed participant's plain response for the comment appendix.
    fn plain_response(&self) -> Option<String> {
        let text = self.parse_text()?;
        Some(format!(
            "Raw agent response (last attempt):\n```\n{}\n```",
            crate::util::truncate_sandwich(
                text,
                crate::util::FAILURE_DETAIL_CAP,
                "verdict response"
            )
        ))
    }
}

/// One slot's state on a tick.
enum SlotState {
    Pending,
    Done(ParsedOutcome),
    Failed(SlotFailure),
    /// The slot row was deliberately stopped: the pass ends without a death.
    Ended,
}

/// Run the stage pass for `conv`; called by the conversation loop when a `stage` conversation is
/// woken. A failure is logged and leaves the row for the sweep to requeue.
pub(crate) async fn run(conv: &Conversation) {
    if let Err(e) = run_inner(conv).await {
        warn!(
            conversation = %conv.id,
            ticket = %conv.ticket,
            error = %e,
            "Stage engine failed"
        );
    }
}

#[expect(clippy::too_many_lines)]
async fn run_inner(conv: &Conversation) -> anyhow::Result<()> {
    let connection = &crate::session::store().conn;
    let Some(row) = agent_messages::top_level_row(connection, &conv.id).await? else {
        return Ok(());
    };
    match agent_messages::code_step(conv, &row, false).await {
        agent_messages::CodeStep::Proceed => {}
        // A concurrent stop already ended the pass; the next tick re-reads a settled row.
        agent_messages::CodeStep::Exit | agent_messages::CodeStep::ReRead => return Ok(()),
        agent_messages::CodeStep::Stopped => {
            stop_pass(row.id, "the stage pass ended").await?;
            return Ok(());
        }
    }
    let row_id = row.id;
    let ticket_id = conv.ticket.clone();
    if ticket_id.is_empty() {
        stop_pass(row_id, "the stage conversation has no ticket").await?;
        return Ok(());
    }

    let ws_name = if conv.workspace.is_empty() {
        row.workspace.clone()
    } else {
        conv.workspace.clone()
    };

    let mut plan = if let Some(plan) = row
        .work
        .as_ref()
        .and_then(|work| serde_json::from_value::<StagePlan>(work.clone()).ok())
    {
        plan
    } else {
        // A paused workspace never begins a fresh pass.
        if workspace_paused(&ws_name).await {
            agent_messages::requeue_running(&conv.id).await?;
            return Ok(());
        }
        let phase = match board::store().get_ticket_phase(&ticket_id).await? {
            Some(phase) if board::WORKING_PHASES.contains(&phase) => phase,
            _ => {
                stop_pass(row_id, "the ticket left the stage phase").await?;
                return Ok(());
            }
        };
        let Some(ticket) = board::store().get_ticket(&ticket_id).await? else {
            stop_pass(row_id, "the ticket no longer exists").await?;
            return Ok(());
        };
        let Some(ws) = crate::workspace::get_by_name(&ws_name).await? else {
            stop_pass(row_id, "the workspace no longer exists").await?;
            return Ok(());
        };
        let pass: i64 = connection
            .query_map_strict(
                "SELECT COUNT(*) FROM messages WHERE addressee = ?1 AND parent IS NULL",
                params![conv.id.as_str()],
                |row| row.get::<i64>(0),
            )
            .await?
            .into_iter()
            .next()
            .unwrap_or(1);
        let commands = if phase == TicketPhase::Verification {
            crate::workspace::store()
                .get_diagnostics(&ws.name)
                .await
                .ok()
                .flatten()
        } else {
            None
        };
        let Some(mut plan) = build_plan(&ticket, &ws, phase, pass, commands.as_ref()).await else {
            // A slot of this phase names a custom role the store could not read: the pass waits
            // rather than run the shipped role in the owner's name. `code_step` already marked the
            // row running, so return it to queued without spending an attempt — otherwise the
            // sweep would count the wait as a stage death. Waiting for the sweep's once-a-minute
            // wake instead of the old 100 ms poll is the trade-off for a transient read failure.
            agent_messages::requeue_running(&conv.id).await?;
            return Ok(());
        };
        // The project commands run concurrently with the verification slots; the plan is
        // persisted first and the run starts right after, so a resumed pass knows the run is
        // still owed.
        plan.commands_pending = phase == TicketPhase::Verification;
        save_plan(row_id, &plan).await?;
        plan
    };

    let plan_phase: TicketPhase = plan
        .phase
        .parse()
        .map_err(|e| anyhow::anyhow!("stage plan has an unknown phase '{}': {e}", plan.phase))?;
    let mut commands_run = match start_project_commands(row_id, &ws_name, &mut plan).await? {
        ProjectCommandsStart::Run(run) => Some(run),
        ProjectCommandsStart::Idle => None,
        ProjectCommandsStart::Stopped => return Ok(()),
    };
    if plan_phase == TicketPhase::InSanitation && plan.slots.is_empty() {
        if workspace_paused(&ws_name).await {
            agent_messages::code_handover(&conv.id, row_id, true).await;
            return Ok(());
        }
        // No sanitation slot: the workspace has no new/untracked files, or no git repository to
        // audit. Commit and go straight to Done without a comment.
        if let Some(ticket) = board::store().get_ticket(&ticket_id).await? {
            complete_sanitation(row_id, &ticket, &ws_name, &[], "").await?;
        }
        return Ok(());
    }

    loop {
        let Some(current) = agent_messages::get(connection, row_id).await? else {
            return Ok(());
        };
        let pause = agent_messages::stops_on_pause(conv, Some(&current))
            && workspace_paused(&ws_name).await;
        match agent_messages::code_step(conv, &current, pause).await {
            agent_messages::CodeStep::Proceed => {}
            agent_messages::CodeStep::Exit => return Ok(()),
            agent_messages::CodeStep::ReRead => continue,
            agent_messages::CodeStep::Stopped => {
                stop_pass(row_id, "the stage pass ended").await?;
                return Ok(());
            }
        }

        match board::store().get_ticket_phase(&ticket_id).await {
            Ok(Some(phase)) if phase == plan_phase => {}
            Ok(_) => {
                stop_pass(row_id, "the ticket left the stage phase").await?;
                return Ok(());
            }
            Err(e) => warn!(
                ticket = %ticket_id,
                error = %e,
                "Stage engine: failed to check the ticket phase"
            ),
        }

        let expected_blockers = plan.escalation.as_ref().map(|e| e.entries.len());
        let mut states = Vec::with_capacity(plan.slots.len());
        let mut any_pending = false;
        let mut ended = false;
        for slot in &plan.slots {
            if workspace_paused(&ws_name).await {
                agent_messages::code_handover(&conv.id, row_id, true).await;
                return Ok(());
            }
            match evaluate_slot(
                connection,
                conv,
                &current,
                slot,
                plan_phase,
                &ws_name,
                &ticket_id,
                expected_blockers,
            )
            .await?
            {
                SlotState::Pending => {
                    any_pending = true;
                    states.push(None);
                }
                SlotState::Done(outcome) => states.push(Some(Ok(outcome))),
                SlotState::Failed(failure) => states.push(Some(Err(failure))),
                SlotState::Ended => ended = true,
            }
        }
        if ended {
            // A deliberately stopped slot ends the pass; the board places a new pass when the
            // ticket is still in the phase.
            stop_pass(row_id, "a slot was stopped").await?;
            return Ok(());
        }
        if any_pending || plan.commands_pending {
            // One 500 ms tick while the round still waits on slots or on its project commands; the
            // tick keeps pause, stop and drain responsive during a long command run.
            let tick = if let Some(fut) = commands_run.as_mut() {
                let sleep = crate::shutdown::sleep_or_shutdown_or_drain(Duration::from_millis(500));
                tokio::pin!(sleep);
                tokio::select! {
                    result = fut.as_mut() => Ok(result),
                    alive = &mut sleep => Err(alive),
                }
            } else {
                Err(crate::shutdown::sleep_or_shutdown_or_drain(Duration::from_millis(500)).await)
            };
            match tick {
                Ok(result) => {
                    commands_run = None;
                    if let Some(result) = result? {
                        plan.commands = Some(PlanCommands {
                            section: result.section,
                            passed: result.passed,
                        });
                        plan.commands_pending = false;
                        save_plan(row_id, &plan).await?;
                    } else {
                        // The workspace paused before the next command started: the pass hands
                        // over and re-runs the commands on resume.
                        agent_messages::code_handover(&conv.id, row_id, true).await;
                        return Ok(());
                    }
                }
                Err(false) => {
                    // A forced cut leaves the row `running` so the sweep counts a death; a
                    // graceful drain returns it to `queued` without spending an attempt.
                    agent_messages::code_handover(&conv.id, row_id, false).await;
                    return Ok(());
                }
                Err(true) => {}
            }
            continue;
        }
        if workspace_paused(&ws_name).await {
            agent_messages::code_handover(&conv.id, row_id, true).await;
            return Ok(());
        }
        let mut outcomes = Vec::new();
        let mut failures: Vec<(usize, SlotFailure)> = Vec::new();
        for (i, state) in states.into_iter().enumerate() {
            match state {
                Some(Ok(outcome)) => outcomes.push(outcome),
                Some(Err(failure)) => failures.push((i, failure)),
                None => {}
            }
        }
        // A technical participant failure stays a stage death; only an answer that arrived but
        // could not be parsed into a verdict fails open into the comment appendix.
        let fatal_failure = failures.iter().find(|(_, failure)| {
            !failure.is_parse_failed()
                || !matches!(
                    plan_phase,
                    TicketPhase::Analysis | TicketPhase::Verification
                )
        });
        if let Some((_, failure)) = fatal_failure {
            let blocks = participant_blocks(&plan, &failures);
            stage_death(
                &ticket_id,
                &ws_name,
                plan_phase,
                row_id,
                &failure.reason,
                blocks,
            )
            .await?;
            return Ok(());
        }
        if plan_phase == TicketPhase::Analysis {
            if advance_analysis(
                row_id, &ticket_id, &ws_name, &mut plan, &outcomes, &failures,
            )
            .await?
                == AnalysisAdvance::Continue
            {
                continue;
            }
            return Ok(());
        }
        consolidate_and_advance(
            row_id, &ticket_id, &ws_name, plan_phase, &plan, &outcomes, &failures,
        )
        .await?;
        return Ok(());
    }
}

/// The `extract` schema a slot row of `phase` carries: the answer is transformed into the phase's
/// verdict before the row settles. Every working phase's answer is extracted after the round, so
/// no slot prompt ever asks for JSON. A blocker-verification slot carries its own schema.
fn slot_schema(phase: TicketPhase, cohort: &str) -> Option<serde_json::Value> {
    if cohort == analysis::BLOCKER_VERIFIER_COHORT {
        return Some(analysis::blocker_schema());
    }
    match phase {
        TicketPhase::Analysis => Some(analysis::schema()),
        TicketPhase::InDevelopment => Some(development::schema()),
        TicketPhase::Verification => Some(verdict::schema()),
        TicketPhase::InSanitation => Some(sanitation::schema()),
        _ => None,
    }
}

/// The row's `work`: the phase's schema, the extraction instruction of the slot's cohort, and for
/// the engineer's summary — which fails open — the flag that leaves the raw answer when the
/// extraction cannot be read.
fn slot_work(phase: TicketPhase, cohort: &str) -> Option<serde_json::Value> {
    slot_schema(phase, cohort).map(|schema| {
        let mut work = serde_json::json!({ "schema": schema });
        if let Some(guidance) = extraction_guidance(cohort) {
            work["guidance"] = serde_json::Value::String(guidance);
        }
        if phase == TicketPhase::InDevelopment {
            work["fail_open"] = serde_json::Value::Bool(true);
        }
        work
    })
}

/// The extraction instruction of a slot's cohort: what its answer means and how the verdict is
/// graded, handed to the extraction call after the round — never to the working prompt.
fn extraction_guidance(cohort: &str) -> Option<String> {
    let prompt = match cohort {
        analysis::ANALYST_COHORT => "extraction/analyst.md",
        analysis::BLOCKER_VERIFIER_COHORT => "extraction/blocker_verification.md",
        "engineer" => "extraction/engineer.md",
        "reviewer" => "extraction/reviewer.md",
        "tester" => "extraction/qa.md",
        "sanitation" => "extraction/sanitation.md",
        _ => return None,
    };
    Some(crate::prompt::load_prompt(prompt))
}

/// Build a fresh pass's plan: the phase's slots from the workspace profile and the ticket's live
/// comments. `None` while a slot of `phase` names a custom role the store could not read: the
/// stage waits for a later tick rather than run the shipped role in the owner's name.
async fn build_plan(
    ticket: &Ticket,
    ws: &Workspace,
    phase: TicketPhase,
    pass: i64,
    commands: Option<&crate::DiagnosticsCommands>,
) -> Option<StagePlan> {
    let profile = crate::workspace_profile::read(ws).profile;
    let resolved = StageStaffing::resolve(&profile).await;
    if !resolved.runnable(phase) {
        return None;
    }

    let mut review_ran = false;
    let mut review_skipped = false;
    let mut review_head = None;
    let mut review_tree = None;
    let mut staffing = serde_json::json!({
        "analyst": crate::Role::Analyst.as_str(),
        "sanitation": crate::Role::Sanitation.as_str(),
    });
    let specs: Vec<super::SlotSpec> = match phase {
        TicketPhase::Analysis => analysis::slots(ticket),
        TicketPhase::InDevelopment => {
            let engineer = required_role(&resolved, Slot::InDevelopment)?;
            staffing["engineer"] = serde_json::Value::String(super::staffed_role_name(engineer));
            let custom = engineer.name().is_some();
            vec![development::slot(
                super::staffed_role_name(engineer),
                custom,
                ticket,
            )]
        }
        TicketPhase::Verification => {
            let reviewer = match resolved.role(Slot::Reviewer) {
                Some(SlotRole::Run(reviewer)) => Some(reviewer),
                Some(SlotRole::Dropped) => None,
                Some(SlotRole::Waiting(_)) | None => return None,
            };
            let tester = required_role(&resolved, Slot::Tester)?;
            staffing["reviewer"] = serde_json::json!(reviewer.map(super::staffed_role_name));
            staffing["tester"] = serde_json::json!(super::staffed_role_name(tester));
            let brief = verification::commands_brief(commands);
            let mut slots = Vec::new();
            if let Some(reviewer) = reviewer {
                if verification::skip_review_for_identical_content(ticket, ws).await {
                    review_skipped = true;
                } else {
                    let count = verification::compute_reviewer_count(ticket, ws.as_path()).await;
                    for k in 0..count {
                        slots.push(verification::reviewer_slot(
                            ticket, &profile, reviewer, &brief, k, count,
                        ));
                    }
                    review_ran = true;
                    if let Some(base) = verification::read_review_base(ws).await {
                        review_head = Some(base.head);
                        review_tree = Some(base.tree);
                    }
                }
            }
            slots.push(verification::tester_slot(ticket, &profile, tester, &brief));
            slots
        }
        TicketPhase::InSanitation => sanitation::slots(ws, ticket).await,
        _ => Vec::new(),
    };
    let slots = specs
        .into_iter()
        .enumerate()
        .map(|(i, spec)| SlotPlan {
            idx: i64::try_from(i).unwrap_or(i64::MAX),
            role: spec.role,
            task: spec.task,
            cohort: spec.cohort,
        })
        .collect();
    Some(StagePlan {
        phase: phase.as_ref().to_string(),
        pass,
        staffing,
        slots,
        commands: None,
        commands_pending: false,
        review_ran,
        review_skipped,
        review_head,
        review_tree,
        escalation: None,
    })
}

/// A required slot's role; `None` while it waits on an unreadable role (or, defensively, a
/// dropped non-droppable slot — only the reviewer may be dropped).
fn required_role(staffing: &StageStaffing, slot: Slot) -> Option<&Staffed> {
    match staffing.role(slot) {
        Some(SlotRole::Run(staffed)) => Some(staffed),
        Some(SlotRole::Dropped | SlotRole::Waiting(_)) | None => None,
    }
}

/// Persist a pass's updated plan on its stage row.
async fn save_plan(row_id: i64, plan: &StagePlan) -> anyhow::Result<()> {
    let plan_json = serde_json::to_string(plan)?;
    db::write_tx(&crate::session::store().conn, move |tx| {
        let plan_json = plan_json.clone();
        Box::pin(async move {
            tx.execute(
                "UPDATE messages SET work = ?1 WHERE id = ?2",
                params![plan_json.as_str(), row_id],
            )
            .await?;
            agent_messages::touch_addressee_tx(tx, row_id).await?;
            Ok(())
        })
    })
    .await?;
    Ok(())
}

/// Start the pass's pending project-commands run. A resumed pass whose workspace no longer
/// configures commands clears the debt; a missing workspace stops the pass.
async fn start_project_commands(
    row_id: i64,
    ws_name: &str,
    plan: &mut StagePlan,
) -> anyhow::Result<ProjectCommandsStart> {
    if !plan.commands_pending {
        return Ok(ProjectCommandsStart::Idle);
    }
    let Some(ws) = crate::workspace::get_by_name(ws_name).await? else {
        stop_pass(row_id, "the workspace no longer exists").await?;
        return Ok(ProjectCommandsStart::Stopped);
    };
    let commands = crate::workspace::store()
        .get_diagnostics(&ws.name)
        .await
        .ok()
        .flatten();
    if commands
        .as_ref()
        .is_none_or(crate::DiagnosticsCommands::is_empty)
    {
        plan.commands_pending = false;
        save_plan(row_id, plan).await?;
        return Ok(ProjectCommandsStart::Idle);
    }
    Ok(ProjectCommandsStart::Run(Box::pin(async move {
        verification::run_project_commands(commands.as_ref(), &ws).await
    })))
}

/// The custom role name recorded beside a comment when the plan's staffing names a role other than
/// the shipped one; `None` for the shipped role (or a dropped reviewer).
fn staffing_role_name(plan: &StagePlan, slot: &str, shipped: &str) -> Option<String> {
    plan.staffing
        .get(slot)
        .and_then(serde_json::Value::as_str)
        .filter(|name| *name != shipped)
        .map(str::to_string)
}

/// Evaluate one slot: place its first row when it has none, retry a failed row while fewer than
/// three rows exist for it, parse a done row, and wait on a queued/running row. A stopped row ends
/// the pass without a death.
#[expect(clippy::too_many_arguments)]
async fn evaluate_slot(
    conn: &Connection,
    stage_conv: &Conversation,
    stage_row: &AgentMessage,
    slot: &SlotPlan,
    plan_phase: TicketPhase,
    ws_name: &str,
    ticket_id: &str,
    expected_blockers: Option<usize>,
) -> anyhow::Result<SlotState> {
    let rows = agent_messages::slot_rows(conn, stage_row.id, slot.idx).await?;
    let Some(newest) = rows.first() else {
        place_slot_row(
            stage_conv,
            stage_row.id,
            &stage_row.channel,
            slot,
            plan_phase,
            ws_name,
            ticket_id,
            None,
        )
        .await?;
        return Ok(SlotState::Pending);
    };
    match newest.status {
        Status::Queued | Status::Running => Ok(SlotState::Pending),
        Status::Stopped => Ok(SlotState::Ended),
        Status::Done => {
            let answer = newest.answer.clone().unwrap_or_default();
            match parse_outcome(plan_phase, &slot.cohort, &answer, expected_blockers) {
                Ok(outcome) => Ok(SlotState::Done(outcome)),
                Err(reason) => {
                    let reason = format!("parse_failed: {reason}");
                    // The verdict is unreadable: the done row fails and the slot retries while
                    // fewer than three rows exist — both in one transaction.
                    retry_or_fail(
                        conn,
                        stage_conv,
                        stage_row,
                        slot,
                        plan_phase,
                        ws_name,
                        ticket_id,
                        Some(newest),
                        SlotFailure::unreadable_verdict(reason, newest.answer.clone()),
                    )
                    .await
                }
            }
        }
        Status::Failed => {
            // A provider-class failure (the verdict extraction call could not be served): the same
            // row is retried instead of burning a slot row, counted in its `retry_count`.
            if agent_messages::row_transient(newest)
                && agent_messages::requeue_failed_row(newest.id).await?
            {
                agent_messages::wake(&newest.addressee);
                return Ok(SlotState::Pending);
            }
            let reason = newest
                .reason
                .clone()
                .unwrap_or_else(|| "the slot failed".to_string());
            retry_or_fail(
                conn,
                stage_conv,
                stage_row,
                slot,
                plan_phase,
                ws_name,
                ticket_id,
                None,
                SlotFailure::from_failed_row(newest, reason),
            )
            .await
        }
    }
}

/// Retry a failed slot in the same slot conversation while fewer than three rows exist for it;
/// otherwise the slot is failed. `failed_done` is a done row whose answer failed parsing: it is
/// marked failed in the same transaction as the retry placement, and the row count that decides
/// retry-vs-failed is read inside that transaction too. `failure` carries the failed participant's
/// reason, plain response and structured details.
#[expect(clippy::too_many_arguments)]
async fn retry_or_fail(
    conn: &Connection,
    stage_conv: &Conversation,
    stage_row: &AgentMessage,
    slot: &SlotPlan,
    plan_phase: TicketPhase,
    ws_name: &str,
    ticket_id: &str,
    failed_done: Option<&AgentMessage>,
    failure: SlotFailure,
) -> anyhow::Result<SlotState> {
    let stage_conv = stage_conv.clone();
    let stage_row_id = stage_row.id;
    let channel = stage_row.channel.clone();
    let slot = slot.clone();
    let ws_name = ws_name.to_string();
    let ticket_id = ticket_id.to_string();
    let failed_done_id = failed_done.map(|row| row.id);
    let reason_for_tx = failure.reason.clone();
    let placed = db::write_tx(conn, move |tx| {
        let stage_conv = stage_conv.clone();
        let channel = channel.clone();
        let slot = slot.clone();
        let ws_name = ws_name.clone();
        let ticket_id = ticket_id.clone();
        let reason = reason_for_tx.clone();
        Box::pin(async move {
            if let Some(id) = failed_done_id {
                agent_messages::fail_done_row_tx(tx, id, &reason).await?;
            }
            let count: i64 = tx
                .query(
                    "SELECT COUNT(*) FROM messages WHERE parent = ?1 AND step = ?2",
                    params![stage_row_id, slot.idx],
                )
                .await?
                .first()
                .and_then(|row| row.get::<i64>(0).ok())
                .unwrap_or(0);
            if usize::try_from(count).unwrap_or(usize::MAX) >= MAX_SLOT_ROWS {
                return Ok::<Option<String>, anyhow::Error>(None);
            }
            let existing: Option<String> = tx
                .query(
                    "SELECT addressee FROM messages WHERE parent = ?1 AND step = ?2 \
                     ORDER BY id DESC LIMIT 1",
                    params![stage_row_id, slot.idx],
                )
                .await?
                .first()
                .and_then(|row| row.get::<String>(0).ok());
            let addressee = place_slot_row_tx(
                tx,
                &stage_conv,
                stage_row_id,
                &channel,
                &slot,
                plan_phase,
                &ws_name,
                &ticket_id,
                existing.as_deref(),
            )
            .await?;
            Ok(Some(addressee))
        })
    })
    .await?;
    if let Some(addressee) = placed {
        agent_messages::wake(&addressee);
        Ok(SlotState::Pending)
    } else {
        Ok(SlotState::Failed(failure))
    }
}

/// Parse a slot's `done` answer as the phase's verdict — the one definition of which phase's
/// answer must parse. A blocker-verification slot parses as its own verdict.
fn parse_outcome(
    phase: TicketPhase,
    cohort: &str,
    answer: &str,
    expected_blockers: Option<usize>,
) -> Result<ParsedOutcome, String> {
    if cohort == analysis::BLOCKER_VERIFIER_COHORT {
        return analysis::parse_blocker_verdict(answer, expected_blockers)
            .map(ParsedOutcome::BlockerVerification);
    }
    match phase {
        TicketPhase::Analysis => verdict::parse_json(answer).map(ParsedOutcome::Analysis),
        TicketPhase::InDevelopment => {
            Ok(ParsedOutcome::Engineer(development::comment_text(answer)))
        }
        TicketPhase::Verification => verdict::parse_verdict(answer).map(ParsedOutcome::Verdict),
        TicketPhase::InSanitation => {
            sanitation::parse_verdict(answer).map(ParsedOutcome::Sanitation)
        }
        _ => Err("the slot's phase is not a working phase".to_string()),
    }
}

/// Whether a slot's `done` answer parses as `phase`'s verdict — the board's comment-delivery rule
/// reads the same definition [`parse_outcome`] applies.
pub(crate) fn slot_answer_parses(
    phase: TicketPhase,
    cohort: &str,
    answer: &str,
    expected_blockers: Option<usize>,
) -> bool {
    parse_outcome(phase, cohort, answer, expected_blockers).is_ok()
}

/// The per-slot parsing rule a stage plan's `work` JSON names: the slot's cohort and the blocker
/// count an escalation pass expects.
#[derive(Clone, Debug, Default)]
pub(crate) struct SlotParseRule {
    pub cohort: String,
    pub expected_blockers: Option<usize>,
}

/// The parse rules of a stage plan, keyed by slot index; empty when the plan is absent or
/// unreadable.
pub(crate) fn slot_parse_rules(work: Option<&serde_json::Value>) -> HashMap<i64, SlotParseRule> {
    let Some(plan) = work.and_then(|work| serde_json::from_value::<StagePlan>(work.clone()).ok())
    else {
        return HashMap::new();
    };
    let expected_blockers = plan.escalation.as_ref().map(|e| e.entries.len());
    plan.slots
        .into_iter()
        .map(|slot| {
            (
                slot.idx,
                SlotParseRule {
                    cohort: slot.cohort,
                    expected_blockers,
                },
            )
        })
        .collect()
}

/// Place one slot row: a new slot conversation for a fresh pass, or the same conversation for a
/// retry. The slot row carries the phase's verdict schema. A fresh conversation renders the whole
/// ticket (all comments) at context assembly; a retry in an existing conversation has history and
/// never rebuilds it, so the undelivered comments arrive as note rows in the same transaction.
#[expect(clippy::too_many_arguments)]
async fn place_slot_row(
    stage_conv: &Conversation,
    stage_row_id: i64,
    channel: &str,
    slot: &SlotPlan,
    phase: TicketPhase,
    ws_name: &str,
    ticket_id: &str,
    existing_slot_conv: Option<&str>,
) -> anyhow::Result<String> {
    let conn = &crate::session::store().conn;
    let stage_conv = stage_conv.clone();
    let channel = channel.to_string();
    let slot = slot.clone();
    let ws_name = ws_name.to_string();
    let ticket_id = ticket_id.to_string();
    let existing_slot_conv = existing_slot_conv.map(str::to_string);
    let addressee = db::write_tx(conn, move |tx| {
        let stage_conv = stage_conv.clone();
        let channel = channel.clone();
        let slot = slot.clone();
        let ws_name = ws_name.clone();
        let ticket_id = ticket_id.clone();
        let existing_slot_conv = existing_slot_conv.clone();
        Box::pin(async move {
            place_slot_row_tx(
                tx,
                &stage_conv,
                stage_row_id,
                &channel,
                &slot,
                phase,
                &ws_name,
                &ticket_id,
                existing_slot_conv.as_deref(),
            )
            .await
        })
    })
    .await?;
    agent_messages::wake(&addressee);
    Ok(addressee)
}

/// [`place_slot_row`] inside the caller's transaction: creates the slot conversation when
/// `existing_slot_conv` is `None`, otherwise reuses it for a retry. Returns the slot conversation
/// id to wake after commit.
#[expect(clippy::too_many_arguments)]
async fn place_slot_row_tx(
    tx: &TxGuard<'_>,
    stage_conv: &Conversation,
    stage_row_id: i64,
    channel: &str,
    slot: &SlotPlan,
    phase: TicketPhase,
    ws_name: &str,
    ticket_id: &str,
    existing_slot_conv: Option<&str>,
) -> anyhow::Result<String> {
    let retry = existing_slot_conv.is_some();
    let addressee = if let Some(id) = existing_slot_conv {
        id.to_string()
    } else {
        let spec = NewConversation::new(Kind::StageSlot)
            .role(slot.role.clone())
            .workspace(ws_name.to_string())
            .account(stage_conv.account.clone());
        conversations::create_tx(tx, &spec).await?.id
    };
    let work = slot_work(phase, &slot.cohort);
    let msg = NewMessage::new(addressee.clone(), stage_conv.id.clone(), slot.task.clone())
        .parent(Some(stage_row_id))
        .step(Some(slot.idx))
        .request(true)
        .workspace(ws_name.to_string())
        .channel(channel.to_string())
        .work(work);
    agent_messages::insert_tx(tx, &msg).await?;
    if retry {
        for (comment_id, role, content) in board::undelivered_comments_tx(tx, ticket_id).await? {
            if board::comment_noted_to_tx(tx, &addressee, &comment_id).await? {
                continue;
            }
            let sender =
                board::BoardStore::comment_sender_tx(tx, ticket_id, ws_name, &role).await?;
            let note = NewMessage::new(addressee.clone(), sender, content)
                .request(false)
                .workspace(ws_name.to_string())
                .work(Some(board::comment_work(&comment_id)));
            agent_messages::insert_tx(tx, &note).await?;
        }
    }
    if !board::awaiting_slot_conversations_tx(tx, ticket_id).await? {
        board::mark_comments_delivered_tx(tx, ticket_id).await?;
    }
    Ok(addressee)
}

/// End a pass without a transition: stop the stage row, its slots and everything they ordered, and
/// mark the ticket's comments delivered (there is no more slot to wait for). The live turns of the
/// stopped conversations get the cooperative cancel after commit.
async fn stop_pass(stage_row_id: i64, reason: &str) -> anyhow::Result<()> {
    let conn = &crate::session::store().conn;
    let Some(row) = agent_messages::get(conn, stage_row_id).await? else {
        return Ok(());
    };
    let ticket_id = conversations::get(conn, &row.addressee)
        .await?
        .map(|conv| conv.ticket)
        .unwrap_or_default();
    let addressee = row.addressee.clone();
    let reason = reason.to_string();
    let stopped = crate::db::write_tx(conn, move |tx| {
        let addressee = addressee.clone();
        let reason = reason.clone();
        let ticket_id = ticket_id.clone();
        Box::pin(async move {
            let stopped =
                agent_messages::stop_for_addressee_tx(tx, &addressee, Some(&reason)).await?;
            if !ticket_id.is_empty() {
                board::mark_comments_delivered_tx(tx, &ticket_id).await?;
            }
            Ok::<Vec<String>, anyhow::Error>(stopped)
        })
    })
    .await?;
    agent_messages::signal_stopped(&stopped);
    agent_messages::settle_cleanups().await;
    Ok(())
}

async fn workspace_paused(name: &str) -> bool {
    crate::workspace::paused_now(name).await.unwrap_or(false)
}

/// A stage death: pause the workspace, fail the pass, stop its work tree and leave one notice row
/// in the Manager's conversation — all in one transaction (the pause and its record). The live
/// turns of the stopped conversations get the cooperative cancel after commit.
async fn stage_death(
    ticket_id: &str,
    ws_name: &str,
    phase: TicketPhase,
    stage_row_id: i64,
    reason: &str,
    blocks: Vec<notice::FailureBlock>,
) -> anyhow::Result<()> {
    let conn = &crate::session::store().conn;
    let Some(ticket) = board::store().get_ticket(ticket_id).await? else {
        return Ok(());
    };
    let (outcome, mut stopped) = crate::workspace::store()
        .pause_with_record(ws_name, |tx| {
            let ticket = ticket.clone();
            let ws_name = ws_name.to_string();
            let reason = reason.to_string();
            let blocks = blocks.clone();
            Box::pin(async move {
                let (applied, stopped_now) = stage_death_tx(
                    tx,
                    &ticket,
                    &ws_name,
                    phase,
                    stage_row_id,
                    &reason,
                    &blocks,
                    true,
                )
                .await?;
                Ok(crate::workspace::PauseRecordOutcome {
                    apply: applied,
                    stopped: stopped_now,
                })
            })
        })
        .await?;
    match outcome {
        crate::workspace::PauseOutcome::Declined => {
            // The row was concurrently stopped or completed: no pause, no notice, no wake.
            return Ok(());
        }
        crate::workspace::PauseOutcome::Missing => {
            // The workspace no longer exists: fail the row and stop its tree without a pause.
            let ticket = ticket.clone();
            let ws_name = ws_name.to_string();
            let reason = reason.to_string();
            stopped = db::write_tx(conn, move |tx| {
                let ticket = ticket.clone();
                let ws_name = ws_name.clone();
                let reason = reason.clone();
                let blocks = blocks.clone();
                Box::pin(async move {
                    let (_, stopped_now) = stage_death_tx(
                        tx,
                        &ticket,
                        &ws_name,
                        phase,
                        stage_row_id,
                        &reason,
                        &blocks,
                        false,
                    )
                    .await?;
                    Ok::<Vec<String>, anyhow::Error>(stopped_now)
                })
            })
            .await?;
        }
        crate::workspace::PauseOutcome::Paused | crate::workspace::PauseOutcome::AlreadyPaused => {}
    }
    agent_messages::signal_stopped(&stopped);
    agent_messages::settle_cleanups().await;
    if let Ok(Some(manager)) = conversations::find_named(
        conn,
        &NewConversation::new(Kind::Manager)
            .scope(ws_name.to_string())
            .workspace(ws_name.to_string())
            .account(crate::users::ADMIN_USER_NAME),
    )
    .await
    {
        agent_messages::wake(&manager.id);
    }
    Ok(())
}

/// The sweep found a top-level stage row that died three times: a stage death — the workspace
/// pauses and the Manager gets its notice in the same transaction as the failure.
pub(crate) async fn sweep_death(row: &AgentMessage, reason: &str) -> anyhow::Result<()> {
    let conn = &crate::session::store().conn;
    let Some(conversation) = conversations::get(conn, &row.addressee).await? else {
        return Ok(());
    };
    let ticket = board::store().get_ticket(&conversation.ticket).await?;
    if ticket.is_none() {
        // No ticket to pause for: fail the row and stop its tree directly.
        let row_id = row.id;
        let addressee = row.addressee.clone();
        let reason = reason.to_string();
        let stopped = db::write_tx(conn, move |tx| {
            let addressee = addressee.clone();
            let reason = reason.clone();
            Box::pin(async move {
                let now = db::now();
                if !agent_messages::fail_row_tx(tx, row_id, &reason).await? {
                    return Ok::<Vec<String>, anyhow::Error>(Vec::new());
                }
                agent_messages::stop_code_tree_tx(
                    tx,
                    row_id,
                    &addressee,
                    Some(reason.as_str()),
                    &now,
                )
                .await
            })
        })
        .await?;
        agent_messages::signal_stopped(&stopped);
        agent_messages::settle_cleanups().await;
        return Ok(());
    }
    let phase: TicketPhase = row
        .work
        .as_ref()
        .and_then(|work| work.get("phase"))
        .and_then(serde_json::Value::as_str)
        .and_then(|phase| phase.parse().ok())
        .unwrap_or(TicketPhase::InDevelopment);
    let ws_name = if conversation.workspace.is_empty() {
        row.workspace.clone()
    } else {
        conversation.workspace.clone()
    };
    let blocks = vec![notice::FailureBlock::stage(
        notice::Stage::of_phase(phase).unwrap_or(notice::Stage::Development),
        notice::Outcome::DidNotFinish,
        reason,
    )];
    stage_death(
        &conversation.ticket,
        &ws_name,
        phase,
        row.id,
        reason,
        blocks,
    )
    .await?;
    agent_messages::settle_cleanups().await;
    Ok(())
}

#[expect(clippy::too_many_arguments)]
async fn stage_death_tx(
    tx: &TxGuard<'_>,
    ticket: &Ticket,
    ws_name: &str,
    phase: TicketPhase,
    stage_row_id: i64,
    reason: &str,
    blocks: &[notice::FailureBlock],
    paused: bool,
) -> anyhow::Result<(bool, Vec<String>)> {
    let now = db::now();
    let stage_conv: Option<String> = tx
        .query(
            "SELECT addressee FROM messages WHERE id = ?1",
            params![stage_row_id],
        )
        .await?
        .first()
        .and_then(|row| row.get::<String>(0).ok());
    if !agent_messages::fail_row_tx(tx, stage_row_id, reason).await? {
        // A concurrent sweep tick already recorded the death.
        return Ok((false, Vec::new()));
    }
    let mut stopped = Vec::new();
    if let Some(stage_conv) = &stage_conv {
        stopped = agent_messages::stop_code_tree_tx(
            tx,
            stage_row_id,
            stage_conv,
            Some("the stage failed"),
            &now,
        )
        .await?;
    }
    board::mark_comments_delivered_tx(tx, &ticket.id).await?;
    let admin = crate::users::ADMIN_USER_NAME;
    let manager = conversations::ensure_named_tx(
        tx,
        &NewConversation::new(Kind::Manager)
            .scope(ws_name.to_string())
            .workspace(ws_name.to_string())
            .account(admin),
    )
    .await?;
    let stage = notice::Stage::of_phase(phase).unwrap_or(notice::Stage::Development);
    let text = notice::render_workspace_stop_blocks(
        ws_name,
        &ticket.id,
        &ticket.title,
        stage,
        blocks,
        paused,
    );
    let notice_msg = NewMessage::new(manager.id.clone(), agent_messages::SYSTEM, text)
        .request(true)
        .workspace(ws_name.to_string())
        .account(admin);
    agent_messages::insert_tx(tx, &notice_msg).await?;
    Ok((true, stopped))
}

/// Complete the stage row and apply the ticket transition in ONE transaction: a crash cannot
/// leave the row `done` while the ticket stays in its phase. The transition's Manager-notice
/// blocks are read before the transaction; after commit the row's sender deliveries are performed,
/// the transition's side effects run, and the conversations the transition notified are woken.
/// Returns whether the transition was applied.
#[expect(clippy::too_many_arguments, clippy::too_many_lines)]
async fn settle_and_transition(
    stage_row_id: i64,
    ticket: &Ticket,
    source: TicketPhase,
    target: TicketPhase,
    actor: &str,
    comments: &[(&str, Option<&str>, &str)],
    increment_bounce: bool,
    failure_comment: Option<&str>,
    breaker_trip: bool,
    answer: &str,
) -> anyhow::Result<bool> {
    let conn = &crate::session::store().conn;
    let Some(row) = agent_messages::get(conn, stage_row_id).await? else {
        return Ok(false);
    };
    let role_label = match conversations::get(conn, &row.addressee).await? {
        Some(stage_conv) => stage_conv.role_label(),
        None => String::new(),
    };
    let notice = board::transition_notice_blocks(
        ticket,
        source,
        target,
        increment_bounce,
        failure_comment,
        breaker_trip,
    )
    .await;
    let drain_guard = if notice.is_some() {
        Some(crate::pipeline::chronicle::drain_lock().await)
    } else {
        None
    };
    let ticket_id = ticket.id.clone();
    let ticket = ticket.clone();
    let actor = actor.to_string();
    let answer = answer.to_string();
    let comments: Vec<(String, Option<String>, String)> = comments
        .iter()
        .map(|(role, role_name, content)| {
            (
                (*role).to_string(),
                role_name.map(str::to_string),
                (*content).to_string(),
            )
        })
        .collect();
    let Some((deliveries, stopped, slots, manager)) = db::write_tx(conn, move |tx| {
        let row = row.clone();
        let ticket = ticket.clone();
        let actor = actor.clone();
        let answer = answer.clone();
        let comments = comments.clone();
        let notice = notice.clone();
        let role_label = role_label.clone();
        Box::pin(async move {
            let Some(deliveries) = agent_messages::settle_code_row_tx(
                tx,
                &row,
                Status::Done,
                Some(answer.as_str()),
                None,
                None,
                role_label.as_str(),
            )
            .await?
            else {
                // The row was concurrently stopped or settled: the pass ends, the ticket stays in
                // the phase.
                return Ok::<_, anyhow::Error>(None);
            };
            let comment_refs: Vec<(&str, Option<&str>, &str)> = comments
                .iter()
                .map(|(role, role_name, content)| {
                    (role.as_str(), role_name.as_deref(), content.as_str())
                })
                .collect();
            let Some((stopped, slots, manager)) = board::transition_with_notice_tx(
                tx,
                &ticket,
                source,
                target,
                actor.as_str(),
                &comment_refs,
                increment_bounce,
                notice.as_deref(),
            )
            .await?
            else {
                return Ok::<_, anyhow::Error>(None);
            };
            if breaker_trip {
                board::BoardStore::drain_queued_to_planning_tx(
                    tx,
                    &ticket.workspace_name,
                    actor.as_str(),
                )
                .await?;
            }
            board::mark_comments_delivered_tx(tx, &ticket.id).await?;
            Ok(Some((deliveries, stopped, slots, manager)))
        })
    })
    .await?
    else {
        return Ok(false);
    };
    if let Some(manager) = &manager {
        crate::pipeline::chronicle::finish_drain(
            &manager.workspace_name,
            manager.chronicle_last_id,
        )
        .await;
    }
    drop(drain_guard);
    agent_messages::signal_stopped(&stopped);
    agent_messages::deliver_code_deliveries(deliveries).await;
    board::after_transition(
        &ticket_id,
        &slots,
        manager
            .as_ref()
            .map(|notice| notice.conversation_id.as_str()),
    )
    .await;
    Ok(board::store().get_ticket_phase(&ticket_id).await? == Some(target))
}

/// What an analysis pass's terminal step asks the engine to do next.
#[derive(PartialEq, Eq)]
enum AnalysisAdvance {
    /// The escalation cohort was appended — the engine evaluates its slots next.
    Continue,
    /// The pass settled.
    Finished,
}

/// The cohort of a plan slot by index, when the index names a slot.
fn slot_cohort(plan: &StagePlan, index: usize) -> Option<&str> {
    plan.slots.get(index).map(|slot| slot.cohort.as_str())
}

/// The notice label of a plan slot: its cohort's human label, numbered per cohort by the slot's
/// position among its same-cohort peers.
fn slot_label(plan: &StagePlan, index: usize) -> String {
    let Some(slot) = plan.slots.get(index) else {
        return String::new();
    };
    let section = match slot.cohort.as_str() {
        analysis::ANALYST_COHORT => Some(0),
        analysis::BLOCKER_VERIFIER_COHORT => Some(1),
        "reviewer" => Some(2),
        "tester" => Some(3),
        "engineer" => Some(4),
        "sanitation" => Some(5),
        _ => None,
    };
    let Some(section) = section else {
        return slot.cohort.clone();
    };
    let template = load_prompt_sections("pipeline/workspace_stop_participant_labels.md")
        .get(section)
        .cloned()
        .unwrap_or_default();
    if !template.contains("{{n}}") {
        return template;
    }
    let ordinal = plan.slots[..=index]
        .iter()
        .filter(|peer| peer.cohort == slot.cohort)
        .count();
    substitute(&template, &[("{{n}}", &ordinal.to_string())])
}

/// One notice failure block per failed participant, in the plan's slot order.
fn participant_blocks(
    plan: &StagePlan,
    failures: &[(usize, SlotFailure)],
) -> Vec<notice::FailureBlock> {
    failures
        .iter()
        .map(|(index, failure)| notice::FailureBlock {
            label: slot_label(plan, *index),
            outcome: failure.outcome,
            class: failure.class.clone(),
            attempts: failure.attempts,
            error: failure.error.clone(),
        })
        .collect()
}

/// Build the analysis pass's grouped comment and escalation entries once, append the verifier
/// slots, and persist the plan before the slots are placed (so a resume never duplicates them).
/// Returns whether the escalation cohort was appended.
async fn compute_analysis_escalation(
    stage_row_id: i64,
    ws_name: &str,
    plan: &mut StagePlan,
    base_verdicts: &[crate::AnalysisVerdict],
    failures: &[(usize, SlotFailure)],
) -> anyhow::Result<bool> {
    let base_failures: Vec<String> = failures
        .iter()
        .filter(|(i, _)| slot_cohort(plan, *i) == Some(analysis::ANALYST_COHORT))
        .filter_map(|(_, failure)| failure.plain_response())
        .collect();
    let ws = crate::workspace::get_by_name(ws_name).await.ok().flatten();
    let round = verdict::build_analysis_round(analysis::STAGE, base_verdicts, base_failures);
    let outcome = match ws.as_ref() {
        Some(ws) => verdict::group_round(&round, crate::Role::Analyst, None, ws).await,
        None => crate::consensus::RepairOutcome::Fallback,
    };
    let base_comment = if round.has_no_issues() && round.failures.is_empty() {
        String::new()
    } else {
        verdict::render_joint_comment(&round, &outcome)
    };
    let entries = analysis::escalation_groups(&round, &outcome);
    let escalate = !entries.is_empty();
    if escalate {
        let next_idx = plan.slots.iter().map(|slot| slot.idx).max().unwrap_or(-1) + 1;
        let task = analysis::blocker_verification_task(&entries);
        for k in 0..analysis::ESCALATION_ANALYST_COUNT {
            plan.slots.push(SlotPlan {
                idx: next_idx + i64::try_from(k).unwrap_or(i64::MAX),
                role: crate::Role::Analyst.as_str().to_string(),
                task: task.clone(),
                cohort: analysis::BLOCKER_VERIFIER_COHORT.to_string(),
            });
        }
    }
    plan.escalation = Some(PlanEscalation {
        base_comment,
        entries,
    });
    save_plan(stage_row_id, plan).await?;
    Ok(escalate)
}

/// Consolidate an analysis pass: build the graded round, group it through the shared consensus
/// pass, escalate whole blocker groups to fresh verifier analysts (persisting the plan before the
/// slots are placed, so a resume never duplicates them), then settle into Planning.
async fn advance_analysis(
    stage_row_id: i64,
    ticket_id: &str,
    ws_name: &str,
    plan: &mut StagePlan,
    outcomes: &[ParsedOutcome],
    failures: &[(usize, SlotFailure)],
) -> anyhow::Result<AnalysisAdvance> {
    let Some(ticket) = board::store().get_ticket(ticket_id).await? else {
        return Ok(AnalysisAdvance::Finished);
    };
    let base_verdicts: Vec<crate::AnalysisVerdict> = outcomes
        .iter()
        .filter_map(|outcome| match outcome {
            ParsedOutcome::Analysis(verdict) => Some(verdict.clone()),
            _ => None,
        })
        .collect();
    if base_verdicts.is_empty() {
        if plan.pass >= MAX_ANALYSIS_PASSES {
            let reason = "the analysis round produced no parseable verdict";
            let blocks = if failures.is_empty() {
                vec![notice::FailureBlock::stage(
                    notice::Stage::Analysis,
                    notice::Outcome::NoAnswer,
                    reason,
                )]
            } else {
                participant_blocks(plan, failures)
            };
            stage_death(
                ticket_id,
                ws_name,
                TicketPhase::Analysis,
                stage_row_id,
                reason,
                blocks,
            )
            .await?;
        } else {
            stop_pass(
                stage_row_id,
                "the analysis round produced no parseable verdict",
            )
            .await?;
        }
        return Ok(AnalysisAdvance::Finished);
    }
    if plan.escalation.is_none() {
        let escalate =
            compute_analysis_escalation(stage_row_id, ws_name, plan, &base_verdicts, failures)
                .await?;
        if escalate {
            return Ok(AnalysisAdvance::Continue);
        }
    }
    let escalation = plan
        .escalation
        .as_ref()
        .expect("analysis escalation is computed above");
    let mut comment = escalation.base_comment.clone();
    let blocker_failures: Vec<String> = failures
        .iter()
        .filter(|(i, _)| slot_cohort(plan, *i) == Some(analysis::BLOCKER_VERIFIER_COHORT))
        .filter_map(|(_, failure)| failure.plain_response())
        .collect();
    let base_failures_present = failures
        .iter()
        .any(|(i, _)| slot_cohort(plan, *i) == Some(analysis::ANALYST_COHORT));
    verdict::append_plain_responses(&mut comment, &blocker_failures, base_failures_present);
    if !escalation.entries.is_empty() {
        let blocker_verdicts: Vec<analysis::BlockerVerificationVerdict> = outcomes
            .iter()
            .filter_map(|outcome| match outcome {
                ParsedOutcome::BlockerVerification(verdict) => Some(verdict.clone()),
                _ => None,
            })
            .collect();
        analysis::append_escalation_report(&mut comment, &escalation.entries, &blocker_verdicts);
    }
    let answer = if comment.is_empty() {
        serde_json::to_string(&base_verdicts)?
    } else {
        comment.clone()
    };
    let comments: Vec<(&str, Option<&str>, &str)> = if comment.is_empty() {
        Vec::new()
    } else {
        vec![(analysis::STAGE, None, comment.as_str())]
    };
    settle_and_transition(
        stage_row_id,
        &ticket,
        TicketPhase::Analysis,
        TicketPhase::Planning,
        "analysis",
        &comments,
        false,
        None,
        false,
        &answer,
    )
    .await?;
    Ok(AnalysisAdvance::Finished)
}

/// Consolidate the terminal outcomes into the ticket's next transition and complete the pass.
#[expect(clippy::too_many_lines)]
async fn consolidate_and_advance(
    stage_row_id: i64,
    ticket_id: &str,
    ws_name: &str,
    phase: TicketPhase,
    plan: &StagePlan,
    outcomes: &[ParsedOutcome],
    failures: &[(usize, SlotFailure)],
) -> anyhow::Result<()> {
    let Some(ticket) = board::store().get_ticket(ticket_id).await? else {
        return Ok(());
    };
    match phase {
        TicketPhase::InDevelopment => {
            let comment = outcomes
                .iter()
                .filter_map(|outcome| match outcome {
                    ParsedOutcome::Engineer(text) => Some(text.clone()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n\n");
            let role_name = staffing_role_name(plan, "engineer", crate::Role::Engineer.as_str());
            let comments: Vec<(&str, Option<&str>, &str)> = if comment.is_empty() {
                Vec::new()
            } else {
                vec![(
                    crate::Role::Engineer.as_str(),
                    role_name.as_deref(),
                    comment.as_str(),
                )]
            };
            settle_and_transition(
                stage_row_id,
                &ticket,
                TicketPhase::InDevelopment,
                TicketPhase::Verification,
                "engineer",
                &comments,
                false,
                None,
                false,
                &comment,
            )
            .await?;
        }
        TicketPhase::Verification => {
            let reviewer_name =
                staffing_role_name(plan, "reviewer", crate::Role::Reviewer.as_str());
            let tester_name = staffing_role_name(plan, "tester", crate::Role::Qa.as_str());
            let (role_name, staff_line) = match (reviewer_name, tester_name.as_deref()) {
                (Some(reviewed), Some(tested)) if reviewed != tested => (
                    None,
                    Some(format!(
                        "Reviewed by `{reviewed}` · Tested by `{tested}`\n\n"
                    )),
                ),
                (reviewed, tested) => (reviewed.or_else(|| tested.map(str::to_string)), None),
            };
            let verdicts: Vec<crate::Verdict> = outcomes
                .iter()
                .filter_map(|outcome| match outcome {
                    ParsedOutcome::Verdict(verdict) => Some(verdict.clone()),
                    _ => None,
                })
                .collect();
            let all_pass = !verdicts.is_empty() && verdicts.iter().all(verdict::verdict_passes);
            // The synthesis runs as the staffed tester: a custom tester's model and usage role.
            let (synth_role, synth_role_name) = match tester_name.as_deref() {
                Some(custom) => (crate::Role::Custom, Some(custom)),
                None => (crate::Role::Qa, None),
            };
            let ws = crate::workspace::get_by_name(ws_name).await.ok().flatten();
            let (mut round, outcome) = match ws.as_ref() {
                Some(ws) => {
                    verdict::build_round_grouping(
                        verification::STAGE,
                        &verdicts,
                        synth_role,
                        synth_role_name,
                        !plan.review_ran,
                        ws,
                    )
                    .await
                }
                None => (
                    verdict::build_joint_round(verification::STAGE, &verdicts),
                    crate::consensus::RepairOutcome::Fallback,
                ),
            };
            round.failures = failures
                .iter()
                .filter_map(|(_, failure)| failure.plain_response())
                .collect();
            let mut verdict_comment = verdict::render_joint_comment(&round, &outcome);
            if plan.review_skipped {
                verdict_comment.insert_str(0, verification::SKIPPED_REVIEW_NOTE);
            }
            // The loop only consolidates after the pending run has recorded its result.
            let commands_passed = plan.commands.as_ref().is_none_or(|c| c.passed);
            let mut comment = match plan.commands.as_ref().map(|c| c.section.as_str()) {
                Some(section) if !section.is_empty() => {
                    format!("{section}\n\n{verdict_comment}")
                }
                _ => verdict_comment,
            };
            if let Some(line) = staff_line {
                comment.insert_str(0, &line);
            }
            let staged = match &ws {
                Some(ws) => {
                    verification::stage_reviewed_tree(ws, &ticket.id, plan.review_ran).await
                }
                None => false,
            };
            let applied = if all_pass && commands_passed {
                let comments: Vec<(&str, Option<&str>, &str)> = if comment.is_empty() {
                    Vec::new()
                } else {
                    vec![(verification::STAGE, role_name.as_deref(), comment.as_str())]
                };
                settle_and_transition(
                    stage_row_id,
                    &ticket,
                    TicketPhase::Verification,
                    TicketPhase::InSanitation,
                    "verification",
                    &comments,
                    false,
                    None,
                    false,
                    &comment,
                )
                .await?
            } else {
                bounce(
                    stage_row_id,
                    &ticket,
                    phase,
                    "verification",
                    verification::STAGE,
                    role_name.as_deref(),
                    &comment,
                    &comment,
                )
                .await?
            };
            if plan.review_ran {
                let base = plan
                    .review_head
                    .as_deref()
                    .zip(plan.review_tree.as_deref())
                    .map(|(head, tree)| verification::ReviewBase {
                        head: head.to_string(),
                        tree: tree.to_string(),
                    });
                verification::record_reviewed_base(&ticket.id, base.as_ref(), applied && staged)
                    .await;
            }
        }
        TicketPhase::InSanitation => {
            let Some(verdict) = outcomes.iter().find_map(|outcome| match outcome {
                ParsedOutcome::Sanitation(verdict) => Some(verdict.clone()),
                _ => None,
            }) else {
                let reason = "the sanitation verdict was missing";
                stage_death(
                    ticket_id,
                    ws_name,
                    phase,
                    stage_row_id,
                    reason,
                    vec![notice::FailureBlock::stage(
                        notice::Stage::Sanitation,
                        notice::Outcome::NoAnswer,
                        reason,
                    )],
                )
                .await?;
                return Ok(());
            };
            if verdict.pass {
                let comment = sanitation::pass_comment(&verdict);
                let comments: Vec<(&str, Option<&str>, &str)> = if comment.is_empty() {
                    Vec::new()
                } else {
                    vec![(sanitation::STAGE, None, comment.as_str())]
                };
                complete_sanitation(stage_row_id, &ticket, ws_name, &comments, &comment).await?;
            } else {
                let comment = sanitation::failed_comment(&verdict);
                bounce(
                    stage_row_id,
                    &ticket,
                    phase,
                    "sanitation",
                    sanitation::STAGE,
                    None,
                    &comment,
                    &comment,
                )
                .await?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Complete a passing sanitation pass: settle the stage row and move the ticket to Done in one
/// transaction, then — only when the transition applied — commit the working tree and record the
/// commit metadata. The commit is an external effect, so it runs after the commit of the
/// transaction; a concurrently stopped or settled row never commits the tree.
async fn complete_sanitation(
    stage_row_id: i64,
    ticket: &Ticket,
    ws_name: &str,
    comments: &[(&str, Option<&str>, &str)],
    comment: &str,
) -> anyhow::Result<()> {
    let applied = settle_and_transition(
        stage_row_id,
        ticket,
        TicketPhase::InSanitation,
        TicketPhase::Done,
        "sanitation",
        comments,
        false,
        None,
        false,
        comment,
    )
    .await?;
    if !applied {
        return Ok(());
    }
    let Some(info) = commit_workspace_change(ticket, ws_name).await else {
        return Ok(());
    };
    if let Err(e) = board::store()
        .set_commit_info(&ticket.id, &info.hash, info.lines_added, info.lines_removed)
        .await
    {
        warn!(
            ticket = %ticket.id,
            error = %e,
            "Sanitation: could not record the commit metadata"
        );
    }
    Ok(())
}

/// Attempt the sanitation git commit; `None` when there is no repository, no change, or the commit
/// failed (the ticket still moves to Done without commit metadata).
async fn commit_workspace_change(
    ticket: &Ticket,
    ws_name: &str,
) -> Option<crate::git::commands::CommitInfo> {
    let ws = crate::workspace::get_by_name(ws_name)
        .await
        .ok()
        .flatten()?;
    if !super::git_usable(&ws).await {
        return None;
    }
    let status = crate::git::commands::run_git_status(ws.as_path())
        .await
        .unwrap_or_default();
    if status.trim().is_empty() {
        return None;
    }
    let message = format!("{}{}", ticket.label.commit_prefix(), ticket.title);
    match crate::git::commands::run_git_commit(ws.as_path(), &message).await {
        Ok(info) => Some(info),
        Err(e) => {
            warn!(
                ticket = %ticket.id,
                error = %e,
                "Sanitation: git commit failed — moving to Done without a commit"
            );
            None
        }
    }
}

/// Bounce a failed verification or sanitation round back to development; once the rework budget is
/// exhausted the circuit breaker trips: the ticket fails (terminal), its failure comment and the
/// Manager note go in one transaction, and the workspace's queued siblings move to Planning in the
/// same transaction. Returns whether the transition was applied.
#[expect(clippy::too_many_arguments)]
async fn bounce(
    stage_row_id: i64,
    ticket: &Ticket,
    source: TicketPhase,
    actor: &str,
    comment_role: &str,
    role_name: Option<&str>,
    comment: &str,
    answer: &str,
) -> anyhow::Result<bool> {
    let failure_comment = (!comment.trim().is_empty()).then_some(comment);
    let max = super::MAX_BOUNCES;
    let next_count = ticket.bounce_count.saturating_add(1);
    if usize::try_from(next_count).unwrap_or(usize::MAX) > max {
        let trip = crate::prompt::substitute(
            &crate::prompt::load_prompt("pipeline/bounce_breaker.md"),
            &[("{{max}}", &max.to_string())],
        );
        let mut comments: Vec<(&str, Option<&str>, &str)> = Vec::new();
        if !comment.is_empty() {
            comments.push((comment_role, role_name, comment));
        }
        comments.push((crate::agent::role::SYSTEM_ROLE, None, trip.as_str()));
        return settle_and_transition(
            stage_row_id,
            ticket,
            source,
            TicketPhase::Failed,
            actor,
            &comments,
            false,
            failure_comment,
            true,
            answer,
        )
        .await;
    }
    let comments: Vec<(&str, Option<&str>, &str)> = if comment.is_empty() {
        Vec::new()
    } else {
        vec![(comment_role, role_name, comment)]
    };
    settle_and_transition(
        stage_row_id,
        ticket,
        source,
        TicketPhase::InDevelopment,
        actor,
        &comments,
        true,
        failure_comment,
        false,
        answer,
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn stage_fixture(
        phase: TicketPhase,
        dir: &str,
        name: &str,
    ) -> (Ticket, Conversation, i64) {
        use crate::agent_messages::SYSTEM;
        use crate::conversations::NewConversation;
        let ws = crate::util::test::create_test_workspace(dir, name).await;
        let store = board::store();
        let ticket_id = crate::util::test::TicketBuilder::new(store, &ws)
            .title("T")
            .desc("D")
            .phase(phase)
            .create()
            .await
            .unwrap();
        let ticket = store.get_ticket(&ticket_id).await.unwrap().unwrap();
        let stage_conv = conversations::ensure_named(
            &NewConversation::new(Kind::Stage)
                .ticket(ticket_id.clone())
                .workspace(ws.name.clone())
                .account(crate::users::ADMIN_USER_NAME),
        )
        .await
        .unwrap();
        let stage_row = {
            let tx = store.conn.begin_tx().await.unwrap();
            let id = agent_messages::insert_tx(
                &tx,
                &NewMessage::new(stage_conv.id.clone(), SYSTEM, "pass")
                    .request(true)
                    .workspace(ws.name.clone()),
            )
            .await
            .unwrap()
            .unwrap();
            tx.commit().await.unwrap();
            id
        };
        (ticket, stage_conv, stage_row)
    }

    /// Insert a custom role whose stored definition fails to read, so resolving it yields
    /// `SlotRole::Waiting`.
    async fn unreadable_role(name: &str) {
        crate::custom_role::create(
            name,
            "own instructions",
            &[],
            crate::custom_role::CustomRoleBehavior::OneOff,
        )
        .await
        .expect("create custom role");
        crate::custom_role::store()
            .conn
            .execute(
                "UPDATE custom_roles SET behavior = 'broken' WHERE name = ?1",
                params![name],
            )
            .await
            .expect("corrupt custom role row");
    }

    fn plan_with(phase: TicketPhase, slots: Vec<SlotPlan>) -> StagePlan {
        StagePlan {
            phase: phase.as_ref().to_string(),
            pass: 1,
            staffing: serde_json::json!({}),
            slots,
            commands: None,
            commands_pending: false,
            review_ran: false,
            review_skipped: false,
            review_head: None,
            review_tree: None,
            escalation: None,
        }
    }

    fn analysis_plan(ticket: &Ticket) -> StagePlan {
        let slots = analysis::slots(ticket)
            .into_iter()
            .enumerate()
            .map(|(i, spec)| SlotPlan {
                idx: i64::try_from(i).unwrap_or(i64::MAX),
                role: spec.role,
                task: spec.task,
                cohort: spec.cohort,
            })
            .collect();
        plan_with(TicketPhase::Analysis, slots)
    }

    async fn insert_slot_row(stage_row: i64, addressee: &str, step: i64) -> i64 {
        let conn = &crate::session::store().conn;
        let tx = conn.begin_tx().await.unwrap();
        let id = agent_messages::insert_tx(
            &tx,
            &NewMessage::new(addressee.to_string(), "stage", "slot")
                .parent(Some(stage_row))
                .step(Some(step))
                .request(true)
                .account(crate::users::ADMIN_USER_NAME),
        )
        .await
        .unwrap()
        .unwrap();
        tx.commit().await.unwrap();
        id
    }

    async fn finish_slot_row(id: i64, answer: &str) {
        let conn = &crate::session::store().conn;
        conn.execute(
            "UPDATE messages SET status = 'done', answer = ?1, finished_at = ?2 WHERE id = ?3",
            params![answer, db::now().as_str(), id],
        )
        .await
        .unwrap();
    }

    async fn insert_done_slot_row(stage_row: i64, addressee: &str, step: i64, answer: &str) {
        let id = insert_slot_row(stage_row, addressee, step).await;
        finish_slot_row(id, answer).await;
    }

    #[test]
    fn slot_schema_matches_each_working_phase() {
        assert_eq!(
            slot_schema(TicketPhase::Analysis, "analyst"),
            Some(analysis::schema())
        );
        assert_eq!(
            slot_schema(TicketPhase::Analysis, "blocker_verifier"),
            Some(analysis::blocker_schema())
        );
        assert_eq!(
            slot_schema(TicketPhase::InDevelopment, "engineer"),
            Some(development::schema())
        );
        assert_eq!(
            slot_schema(TicketPhase::Verification, "reviewer"),
            Some(verdict::schema())
        );
        assert_eq!(
            slot_schema(TicketPhase::InSanitation, "sanitation"),
            Some(sanitation::schema())
        );
        assert_eq!(slot_schema(TicketPhase::Done, "engineer"), None);
        assert_eq!(
            slot_work(TicketPhase::InDevelopment, "engineer")
                .and_then(|work| work.get("fail_open").and_then(serde_json::Value::as_bool)),
            Some(true)
        );
        assert_eq!(
            slot_work(TicketPhase::Analysis, "analyst")
                .and_then(|work| work.get("fail_open").cloned()),
            None
        );
        for (phase, cohort) in [
            (TicketPhase::Analysis, "analyst"),
            (TicketPhase::Analysis, "blocker_verifier"),
            (TicketPhase::InDevelopment, "engineer"),
            (TicketPhase::Verification, "reviewer"),
            (TicketPhase::Verification, "tester"),
            (TicketPhase::InSanitation, "sanitation"),
        ] {
            let guidance = slot_work(phase, cohort)
                .and_then(|work| work.get("guidance").cloned())
                .and_then(|value| value.as_str().map(str::to_string));
            assert!(
                guidance.is_some_and(|text| !text.trim().is_empty()),
                "{cohort} carries its extraction instruction"
            );
        }
        assert_eq!(extraction_guidance("nonexistent"), None);
    }

    #[test]
    fn parse_outcome_parses_each_working_phase_and_rejects_unknown_phases() {
        let analysis_answer =
            "```json\n{\"issues\":[{\"text\":\"missing test\",\"grade\":\"major\"}]}\n```";
        let outcome =
            parse_outcome(TicketPhase::Analysis, "analyst", analysis_answer, None).unwrap();
        assert!(
            matches!(outcome, ParsedOutcome::Analysis(verdict) if verdict.issues_detected.len() == 1)
        );

        let blocker_answer = r#"{"verdicts":[{"index":0,"kind":"main_path_blocker","severity":"high","impact":"blocks","reasoning":"because"}]}"#;
        let outcome = parse_outcome(
            TicketPhase::Analysis,
            "blocker_verifier",
            blocker_answer,
            Some(1),
        )
        .unwrap();
        assert!(matches!(
            outcome,
            ParsedOutcome::BlockerVerification(verdict) if verdict.verdicts.len() == 1
        ));
        assert!(slot_answer_parses(
            TicketPhase::Analysis,
            "blocker_verifier",
            blocker_answer,
            Some(1)
        ));
        assert!(!slot_answer_parses(
            TicketPhase::Analysis,
            "blocker_verifier",
            blocker_answer,
            Some(2)
        ));
        assert!(
            parse_outcome(
                TicketPhase::Analysis,
                "blocker_verifier",
                blocker_answer,
                Some(2)
            )
            .is_err()
        );

        let outcome = parse_outcome(
            TicketPhase::InDevelopment,
            "engineer",
            "Implemented the change.",
            None,
        )
        .unwrap();
        assert!(
            matches!(outcome, ParsedOutcome::Engineer(text) if text == "Implemented the change.")
        );

        let outcome = parse_outcome(
            TicketPhase::Verification,
            "reviewer",
            r#"{"score": 8, "issues": ["nit"]}"#,
            None,
        )
        .unwrap();
        assert!(matches!(outcome, ParsedOutcome::Verdict(verdict) if verdict.score == 8));

        let outcome = parse_outcome(
            TicketPhase::InSanitation,
            "sanitation",
            r#"{"pass": true, "garbage_files": [], "rationale": "clean"}"#,
            None,
        )
        .unwrap();
        assert!(matches!(outcome, ParsedOutcome::Sanitation(verdict) if verdict.pass));

        assert!(parse_outcome(TicketPhase::Queued, "", "anything", None).is_err());
        assert!(parse_outcome(TicketPhase::Done, "", "anything", None).is_err());
        assert!(
            parse_outcome(TicketPhase::Verification, "reviewer", "not a verdict", None).is_err()
        );
    }

    #[test]
    fn stage_plan_round_trips_through_json_with_commands() {
        let plan = StagePlan {
            phase: TicketPhase::Verification.as_ref().to_string(),
            pass: 2,
            staffing: serde_json::json!({ "analyst": "analyst" }),
            slots: vec![SlotPlan {
                idx: 0,
                role: "qa".to_string(),
                task: "review".to_string(),
                cohort: "reviewer".to_string(),
            }],
            commands: Some(PlanCommands {
                section: "cargo test: passed".to_string(),
                passed: true,
            }),
            commands_pending: false,
            review_ran: true,
            review_skipped: false,
            review_head: Some("abc".to_string()),
            review_tree: Some("def".to_string()),
            escalation: None,
        };
        let json = serde_json::to_string(&plan).unwrap();
        let restored: StagePlan = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.phase, "verification");
        assert_eq!(restored.pass, 2);
        assert_eq!(restored.staffing["analyst"], "analyst");
        assert_eq!(restored.slots.len(), 1);
        assert_eq!(restored.slots[0].idx, 0);
        assert_eq!(restored.slots[0].role, "qa");
        assert_eq!(restored.slots[0].task, "review");
        assert_eq!(restored.slots[0].cohort, "reviewer");
        assert!(restored.review_ran);
        assert!(!restored.review_skipped);
        assert_eq!(restored.review_head.as_deref(), Some("abc"));
        assert_eq!(restored.review_tree.as_deref(), Some("def"));
        assert!(!restored.commands_pending);
        let commands = restored.commands.unwrap();
        assert_eq!(commands.section, "cargo test: passed");
        assert!(commands.passed);
    }

    #[test]
    fn stage_plan_without_commands_deserializes_with_no_commands() {
        let json = r#"{
            "phase": "analysis",
            "pass": 1,
            "staffing": {},
            "slots": []
        }"#;
        let plan: StagePlan = serde_json::from_str(json).unwrap();
        assert_eq!(plan.phase, "analysis");
        assert_eq!(plan.pass, 1);
        assert!(plan.slots.is_empty());
        assert!(plan.commands.is_none());
        assert!(!plan.commands_pending);
        assert!(!plan.review_ran);
        assert!(!plan.review_skipped);
        assert!(plan.review_head.is_none());
        assert!(plan.review_tree.is_none());
        assert!(plan.escalation.is_none());
    }

    /// A waiting slot makes its own phase's plan wait instead of running the shipped role; the
    /// wait is phase-scoped, and a waiting reviewer is never treated as dropped.
    #[tokio::test]
    async fn build_plan_waits_on_a_waiting_role_and_scopes_to_the_phase() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let suffix = crate::generate_id();
        let ws_path = format!("/tmp/stage_plan_ws_{suffix}");
        let ws_name = format!("stage_plan_ws_{suffix}");
        let mut ws = crate::util::test::create_test_workspace(&ws_path, &ws_name).await;
        let store = board::store();
        let ticket_id = crate::util::test::TicketBuilder::new(store, &ws)
            .title("T")
            .desc("D")
            .phase(TicketPhase::InDevelopment)
            .create()
            .await
            .unwrap();
        let ticket = store.get_ticket(&ticket_id).await.unwrap().unwrap();

        let bad = format!("waitingrole{suffix}");
        unreadable_role(&bad).await;

        ws.profile = Some(format!(
            r#"{{"roles":{{"in_development":"{bad}"}},"criteria":{{}}}}"#
        ));
        assert!(
            build_plan(&ticket, &ws, TicketPhase::InDevelopment, 1, None)
                .await
                .is_none(),
            "a waiting engineer makes development wait instead of running the builtin engineer"
        );

        ws.profile = Some(format!(
            r#"{{"roles":{{"tester":"{bad}"}},"criteria":{{}}}}"#
        ));
        assert!(
            build_plan(&ticket, &ws, TicketPhase::Verification, 1, None)
                .await
                .is_none(),
            "a waiting tester makes verification wait instead of running the builtin tester"
        );

        ws.profile = Some(format!(
            r#"{{"roles":{{"reviewer":"{bad}"}},"criteria":{{}}}}"#
        ));
        assert!(
            build_plan(&ticket, &ws, TicketPhase::Verification, 1, None)
                .await
                .is_none(),
            "a waiting reviewer stalls verification instead of counting as dropped"
        );
        let plan = build_plan(&ticket, &ws, TicketPhase::InDevelopment, 1, None)
            .await
            .expect("a waiting reviewer must not stall development");
        assert_eq!(plan.slots.len(), 1);
        assert_eq!(plan.slots[0].role, crate::Role::Engineer.as_str());
        assert_eq!(plan.staffing["engineer"], "engineer");

        ws.profile = Some(r#"{"roles":{"reviewer":"none"},"criteria":{}}"#.to_string());
        let plan = build_plan(&ticket, &ws, TicketPhase::Verification, 1, None)
            .await
            .expect("an explicitly dropped reviewer does not wait");
        assert_eq!(plan.slots.len(), 1);
        assert_eq!(plan.slots[0].cohort, "tester");
    }

    /// A running pass whose slot starts waiting returns its row to queued without spending an
    /// attempt or saving a builtin plan.
    #[tokio::test]
    async fn a_waiting_pass_requeues_without_counting_a_death() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let suffix = crate::generate_id();
        let ws_name = format!("waiting_run_ws_{suffix}");
        let (_, conv, row_id) =
            stage_fixture(TicketPhase::InDevelopment, "/tmp/waiting_run_ws", &ws_name).await;
        let bad = format!("waitingrole{suffix}");
        unreadable_role(&bad).await;
        crate::workspace::store()
            .set_profile(
                &ws_name,
                Some(&format!(
                    r#"{{"roles":{{"in_development":"{bad}"}},"criteria":{{}}}}"#
                )),
            )
            .await
            .expect("set waiting workspace profile");

        run_inner(&conv).await.unwrap();
        let row = agent_messages::get(&crate::session::store().conn, row_id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(row.status, Status::Queued);
        assert_eq!(row.retry_count, 0, "waiting spends no attempt");
        assert!(row.work.is_none(), "no plan is saved while waiting");
    }

    #[test]
    fn slot_parse_rules_reads_cohorts_and_expected_blockers() {
        let mut plan = plan_with(
            TicketPhase::Analysis,
            vec![
                SlotPlan {
                    idx: 0,
                    role: "analyst".to_string(),
                    task: "t".to_string(),
                    cohort: analysis::ANALYST_COHORT.to_string(),
                },
                SlotPlan {
                    idx: 1,
                    role: "analyst".to_string(),
                    task: "t".to_string(),
                    cohort: analysis::BLOCKER_VERIFIER_COHORT.to_string(),
                },
            ],
        );
        plan.escalation = Some(PlanEscalation {
            base_comment: String::new(),
            entries: vec!["b".to_string()],
        });
        let work = serde_json::to_value(&plan).unwrap();
        let rules = slot_parse_rules(Some(&work));
        assert_eq!(rules.len(), 2);
        assert_eq!(rules[&0].cohort, analysis::ANALYST_COHORT);
        assert_eq!(rules[&0].expected_blockers, Some(1));
        assert_eq!(rules[&1].cohort, analysis::BLOCKER_VERIFIER_COHORT);
        assert_eq!(rules[&1].expected_blockers, Some(1));
        assert!(slot_parse_rules(None).is_empty());
        assert!(slot_parse_rules(Some(&serde_json::json!({ "bogus": true }))).is_empty());
    }

    #[test]
    fn plan_commands_round_trips_through_json() {
        let commands = PlanCommands {
            section: "cargo clippy: passed".to_string(),
            passed: false,
        };
        let json = serde_json::to_string(&commands).unwrap();
        let restored: PlanCommands = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.section, "cargo clippy: passed");
        assert!(!restored.passed);
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn analysis_stage_groups_escalates_blockers_and_merges_verifier_verdicts() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = std::sync::Arc::new(crate::util::test::FakeProvider::new().ok(
            r#"{"summary":"One blocker and one minor concern.","groups":[{"heading":"The blocker","members":[{"id":0,"collapsed_ids":[2]}]},{"heading":"A minor concern","members":[{"id":1}]}],"ungrouped":[]}"#,
        ));
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let (ticket, _stage_conv, stage_row) = stage_fixture(
            TicketPhase::Analysis,
            "/tmp/analysis_stage_e2e_ws",
            "analysis_stage_e2e_ws",
        )
        .await;
        let store = board::store();
        let ticket_id = ticket.id.clone();
        let mut plan = analysis_plan(&ticket);
        let verdict = |issues: &[(&str, crate::IssueGrade)]| crate::AnalysisVerdict {
            issues_detected: issues
                .iter()
                .map(|(text, grade)| crate::AnalysisIssue {
                    text: (*text).to_string(),
                    grade: *grade,
                })
                .collect(),
        };
        let base = vec![
            ParsedOutcome::Analysis(verdict(&[
                ("same blocker", crate::IssueGrade::Blocker),
                ("minor nit", crate::IssueGrade::Minor),
            ])),
            ParsedOutcome::Analysis(verdict(&[(
                "same blocker restated",
                crate::IssueGrade::Minor,
            )])),
        ];

        let advance = advance_analysis(
            stage_row,
            &ticket_id,
            &ticket.workspace_name,
            &mut plan,
            &base,
            &[],
        )
        .await
        .unwrap();
        assert!(advance == AnalysisAdvance::Continue);
        assert_eq!(fake.request_messages.lock().unwrap().len(), 1);
        assert_eq!(
            plan.slots.len(),
            4,
            "two base analysts + two blocker verifiers"
        );
        assert_eq!(
            plan.escalation.as_ref().unwrap().entries,
            ["The blocker: same blocker"]
        );
        assert!(
            plan.slots[2]
                .task
                .contains("Blocker list:\n0. The blocker: same blocker"),
            "{}",
            plan.slots[2].task
        );

        let verifier = |index: usize,
                        kind: analysis::BlockerKind,
                        severity: analysis::BlockerSeverity,
                        impact: &str,
                        reasoning: &str| {
            ParsedOutcome::BlockerVerification(analysis::BlockerVerificationVerdict {
                verdicts: vec![analysis::BlockerVerificationItem {
                    index,
                    kind,
                    severity,
                    impact: impact.to_string(),
                    reasoning: reasoning.to_string(),
                }],
            })
        };
        let mut outcomes = base;
        outcomes.push(verifier(
            0,
            analysis::BlockerKind::MainPathBlocker,
            analysis::BlockerSeverity::High,
            "blocks the main path",
            "code confirms it",
        ));
        let failures = vec![(
            3,
            SlotFailure::unreadable_verdict(
                "parse_failed: bad json".to_string(),
                Some("raw verifier answer".to_string()),
            ),
        )];

        let advance = advance_analysis(
            stage_row,
            &ticket_id,
            &ticket.workspace_name,
            &mut plan,
            &outcomes,
            &failures,
        )
        .await
        .unwrap();
        assert!(advance == AnalysisAdvance::Finished);
        assert_eq!(
            fake.request_messages.lock().unwrap().len(),
            1,
            "a resumed escalation pass never re-runs grouping"
        );
        assert_eq!(
            plan.slots.len(),
            4,
            "a resumed pass never duplicates escalation slots"
        );
        assert_eq!(
            crate::util::test::expect_ticket_phase(store, &ticket_id).await,
            TicketPhase::Planning
        );
        let ticket = store.get_ticket(&ticket_id).await.unwrap().unwrap();
        let comment = ticket
            .comments
            .iter()
            .find(|c| c.role == analysis::STAGE)
            .map(|c| c.content.clone())
            .expect("the consolidated Analysis comment");
        assert!(
            comment.contains("### Summary\nOne blocker and one minor concern."),
            "{comment}"
        );
        assert!(comment.contains("**The blocker**"), "{comment}");
        assert!(comment.contains("- [blocker] same blocker"), "{comment}");
        assert!(comment.contains("### Blocker verification"), "{comment}");
        assert!(comment.contains("main-path blocker"), "{comment}");
        assert!(comment.contains("severity: high"), "{comment}");
        assert!(comment.contains("blocks the main path"), "{comment}");
        assert!(
            comment.contains("### Plain participant responses"),
            "{comment}"
        );
        assert!(comment.contains("raw verifier answer"), "{comment}");
    }

    #[tokio::test]
    async fn verification_with_only_unparseable_answers_bounces_with_the_plain_appendix() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let (ticket, _stage_conv, stage_row) = stage_fixture(
            TicketPhase::Verification,
            "/tmp/verification_unparseable_ws",
            "verification_unparseable_ws",
        )
        .await;
        let store = board::store();
        let plan = plan_with(
            TicketPhase::Verification,
            vec![SlotPlan {
                idx: 0,
                role: "qa".to_string(),
                task: "verify".to_string(),
                cohort: "tester".to_string(),
            }],
        );
        let failures = vec![(
            0,
            SlotFailure::unreadable_verdict(
                "parse_failed: bad json".to_string(),
                Some("raw tester prose".to_string()),
            ),
        )];

        consolidate_and_advance(
            stage_row,
            &ticket.id,
            &ticket.workspace_name,
            TicketPhase::Verification,
            &plan,
            &[],
            &failures,
        )
        .await
        .unwrap();

        assert_eq!(
            crate::util::test::expect_ticket_phase(store, &ticket.id).await,
            TicketPhase::InDevelopment,
            "an empty verdict list must never pass verification"
        );
        let ticket = store.get_ticket(&ticket.id).await.unwrap().unwrap();
        let comment = ticket
            .comments
            .iter()
            .find(|c| c.role == verification::STAGE)
            .map(|c| c.content.clone())
            .expect("the verification comment");
        assert!(
            comment.contains("### Plain participant responses"),
            "{comment}"
        );
        assert!(comment.contains("raw tester prose"), "{comment}");
    }

    async fn saved_plan(stage_row: i64) -> StagePlan {
        serde_json::from_value(
            agent_messages::get(&crate::session::store().conn, stage_row)
                .await
                .unwrap()
                .unwrap()
                .work
                .unwrap(),
        )
        .unwrap()
    }

    async fn wait_for_plan(stage_row: i64) -> StagePlan {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            if let Some(work) = agent_messages::get(&crate::session::store().conn, stage_row)
                .await
                .unwrap()
                .and_then(|row| row.work)
            {
                return serde_json::from_value(work).unwrap();
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("the plan was not persisted");
    }

    async fn wait_for_commands(stage_row: i64) -> PlanCommands {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            if let Some(commands) = saved_plan(stage_row).await.commands {
                return commands;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("the project commands did not finish");
    }

    async fn wait_for_slot_row(stage_row: i64) {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            if !agent_messages::slot_rows(&crate::session::store().conn, stage_row, 0)
                .await
                .unwrap()
                .is_empty()
            {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("the slot row was not placed");
    }

    #[cfg(unix)]
    fn process_alive(pid: i32) -> bool {
        // SAFETY: signal 0 only probes for existence; no signal is delivered.
        unsafe { libc::kill(pid, 0) == 0 }
    }

    fn verification_plan_with_one_tester() -> StagePlan {
        let mut plan = plan_with(
            TicketPhase::Verification,
            vec![SlotPlan {
                idx: 0,
                role: "qa".to_string(),
                task: "verify".to_string(),
                cohort: "tester".to_string(),
            }],
        );
        plan.commands_pending = true;
        plan
    }

    async fn verification_fixture(name: &str) -> (tempfile::TempDir, Ticket, Conversation, i64) {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().to_string_lossy().to_string();
        let (ticket, stage_conv, stage_row) =
            stage_fixture(TicketPhase::Verification, &path, name).await;
        (dir, ticket, stage_conv, stage_row)
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn verification_fresh_plan_is_persisted_before_its_project_commands_finish() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let name = "verification_fresh_commands_ws";
        let (_dir, ticket, stage_conv, stage_row) = verification_fixture(name).await;
        crate::workspace::store()
            .set_diagnostics(
                name,
                &crate::DiagnosticsCommands {
                    unit_test: Some("sleep 1".to_string()),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let mut slot_rows = Vec::new();
        for idx in 0..4 {
            slot_rows.push(insert_slot_row(stage_row, &stage_conv.id, idx).await);
        }

        let conv = stage_conv.clone();
        let pass = tokio::spawn(async move { run_inner(&conv).await });
        let plan = wait_for_plan(stage_row).await;
        assert!(
            plan.commands_pending && plan.commands.is_none(),
            "the plan is persisted while the commands still run"
        );
        let commands = wait_for_commands(stage_row).await;
        assert!(commands.passed);
        assert!(commands.section.contains("PASSED"), "{}", commands.section);
        assert_eq!(
            crate::util::test::expect_ticket_phase(board::store(), &ticket.id).await,
            TicketPhase::Verification,
            "the round waits for its slot as well as its commands"
        );
        for slot_row in slot_rows {
            finish_slot_row(slot_row, r#"{"score":10,"issues":[]}"#).await;
        }
        tokio::time::timeout(Duration::from_secs(5), pass)
            .await
            .expect("the pass finishes once slot and commands are done")
            .unwrap()
            .unwrap();

        assert_eq!(
            crate::util::test::expect_ticket_phase(board::store(), &ticket.id).await,
            TicketPhase::InSanitation
        );
        let saved = saved_plan(stage_row).await;
        assert!(!saved.commands_pending);
        assert!(saved.commands.expect("commands result").passed);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn verification_commands_run_while_the_slots_are_pending() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let name = "verification_resumed_commands_ws";
        let (_dir, ticket, stage_conv, stage_row) = verification_fixture(name).await;
        crate::workspace::store()
            .set_diagnostics(
                name,
                &crate::DiagnosticsCommands {
                    unit_test: Some("sleep 1".to_string()),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        save_plan(stage_row, &verification_plan_with_one_tester())
            .await
            .unwrap();
        let slot_row = insert_slot_row(stage_row, &stage_conv.id, 0).await;

        let conv = stage_conv.clone();
        let pass = tokio::spawn(async move { run_inner(&conv).await });
        let commands = wait_for_commands(stage_row).await;
        assert!(commands.passed);
        assert_eq!(
            crate::util::test::expect_ticket_phase(board::store(), &ticket.id).await,
            TicketPhase::Verification,
            "the commands finish while the slot is still pending"
        );
        finish_slot_row(slot_row, r#"{"score":10,"issues":[]}"#).await;
        tokio::time::timeout(Duration::from_secs(5), pass)
            .await
            .expect("the pass finishes once slot and commands are done")
            .unwrap()
            .unwrap();

        assert_eq!(
            crate::util::test::expect_ticket_phase(board::store(), &ticket.id).await,
            TicketPhase::InSanitation
        );
    }

    #[tokio::test]
    async fn verification_pending_commands_failure_bounces_with_the_command_section() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let name = "verification_commands_fail_ws";
        let (_dir, ticket, stage_conv, stage_row) = verification_fixture(name).await;
        crate::workspace::store()
            .set_diagnostics(
                name,
                &crate::DiagnosticsCommands {
                    unit_test: Some("exit 1".to_string()),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        save_plan(stage_row, &verification_plan_with_one_tester())
            .await
            .unwrap();
        insert_done_slot_row(stage_row, &stage_conv.id, 0, r#"{"score":10,"issues":[]}"#).await;

        run_inner(&stage_conv).await.unwrap();

        assert_eq!(
            crate::util::test::expect_ticket_phase(board::store(), &ticket.id).await,
            TicketPhase::InDevelopment
        );
        let ticket = board::store()
            .get_ticket(&ticket.id)
            .await
            .unwrap()
            .unwrap();
        let comment = ticket
            .comments
            .iter()
            .find(|c| c.role == verification::STAGE)
            .map(|c| c.content.clone())
            .expect("the verification comment");
        assert!(comment.contains("**Project commands**"), "{comment}");
        assert!(comment.contains("FAILED"), "{comment}");
        let saved = saved_plan(stage_row).await;
        assert!(!saved.commands_pending);
        assert!(!saved.commands.expect("commands result").passed);
    }

    #[tokio::test]
    async fn verification_failing_commands_keep_the_round_alive_until_slots_finish() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let name = "verification_commands_fail_pending_ws";
        let (_dir, ticket, stage_conv, stage_row) = verification_fixture(name).await;
        crate::workspace::store()
            .set_diagnostics(
                name,
                &crate::DiagnosticsCommands {
                    unit_test: Some("exit 1".to_string()),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        save_plan(stage_row, &verification_plan_with_one_tester())
            .await
            .unwrap();
        let slot_row = insert_slot_row(stage_row, &stage_conv.id, 0).await;

        let conv = stage_conv.clone();
        let pass = tokio::spawn(async move { run_inner(&conv).await });
        let commands = wait_for_commands(stage_row).await;
        assert!(!commands.passed);
        assert_eq!(
            crate::util::test::expect_ticket_phase(board::store(), &ticket.id).await,
            TicketPhase::Verification,
            "the failing command does not end the round while its slot runs"
        );
        let saved = saved_plan(stage_row).await;
        assert!(!saved.commands_pending);
        assert!(!saved.commands.expect("commands result").passed);

        finish_slot_row(slot_row, r#"{"score":10,"issues":[]}"#).await;
        tokio::time::timeout(Duration::from_secs(5), pass)
            .await
            .expect("the pass finishes once the slot settles")
            .unwrap()
            .unwrap();

        assert_eq!(
            crate::util::test::expect_ticket_phase(board::store(), &ticket.id).await,
            TicketPhase::InDevelopment
        );
        let ticket = board::store()
            .get_ticket(&ticket.id)
            .await
            .unwrap()
            .unwrap();
        let comment = ticket
            .comments
            .iter()
            .find(|c| c.role == verification::STAGE)
            .map(|c| c.content.clone())
            .expect("the verification comment");
        assert!(comment.contains("**Project commands**"), "{comment}");
        assert!(comment.contains("FAILED"), "{comment}");
        assert!(comment.contains("No issues found."), "{comment}");
    }

    #[cfg(unix)]
    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn verification_slots_are_placed_and_woken_while_the_project_commands_run() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = std::sync::Arc::new(
            crate::util::test::FakeProvider::new()
                .ok("verified fine")
                .ok(r#"{"score":10,"issues":[]}"#),
        );
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let name = "verification_slots_while_commands_ws";
        let (dir, ticket, stage_conv, stage_row) = verification_fixture(name).await;
        let command_done = dir.path().join("command_done");
        crate::workspace::store()
            .set_diagnostics(
                name,
                &crate::DiagnosticsCommands {
                    unit_test: Some(format!("sleep 3 && touch {}", command_done.display())),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        save_plan(stage_row, &verification_plan_with_one_tester())
            .await
            .unwrap();

        let conv = stage_conv.clone();
        let pass = tokio::spawn(async move { run_inner(&conv).await });
        wait_for_slot_row(stage_row).await;
        assert!(
            !command_done.exists(),
            "the slot is placed while the command still runs"
        );
        let saved = saved_plan(stage_row).await;
        assert!(saved.commands_pending && saved.commands.is_none());
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while fake.request_messages.lock().unwrap().is_empty()
            && std::time::Instant::now() < deadline
        {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(
            !fake.request_messages.lock().unwrap().is_empty(),
            "the placed slot conversation was woken and started its turn"
        );
        assert!(
            !command_done.exists(),
            "the agent started while the command still runs"
        );
        tokio::time::timeout(Duration::from_secs(10), pass)
            .await
            .expect("the pass finishes once the command and slot are done")
            .unwrap()
            .unwrap();
        assert_eq!(
            crate::util::test::expect_ticket_phase(board::store(), &ticket.id).await,
            TicketPhase::InSanitation
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn verification_pause_cancels_the_project_commands_with_the_pass() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let name = "verification_commands_pause_ws";
        let (dir, _ticket, stage_conv, stage_row) = verification_fixture(name).await;
        let pid_file = dir.path().join("child.pid");
        let command = format!("sleep 30 & echo $! > {} && wait", pid_file.display());
        crate::workspace::store()
            .set_diagnostics(
                name,
                &crate::DiagnosticsCommands {
                    unit_test: Some(command),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        save_plan(stage_row, &verification_plan_with_one_tester())
            .await
            .unwrap();
        insert_slot_row(stage_row, &stage_conv.id, 0).await;

        let conv = stage_conv.clone();
        let pass = tokio::spawn(async move { run_inner(&conv).await });
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !pid_file.exists() && std::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(pid_file.exists(), "the project command did not start");
        let pid: i32 = std::fs::read_to_string(&pid_file)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        assert!(process_alive(pid), "the command's child process is running");
        crate::workspace::store()
            .set_paused(name, true)
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(2), pass)
            .await
            .expect("pause ends the pass without waiting for the command")
            .unwrap()
            .unwrap();
        let saved = saved_plan(stage_row).await;
        assert!(saved.commands_pending, "the interrupted run stays owed");
        assert!(saved.commands.is_none());
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while process_alive(pid) && std::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(
            !process_alive(pid),
            "cancelling the pass kills the command's process tree"
        );
    }

    #[tokio::test]
    async fn clean_analysis_writes_no_comment() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let (ticket, _stage_conv, stage_row) = stage_fixture(
            TicketPhase::Analysis,
            "/tmp/analysis_clean_ws",
            "analysis_clean_ws",
        )
        .await;
        let store = board::store();
        let mut plan = analysis_plan(&ticket);
        let outcomes = vec![ParsedOutcome::Analysis(crate::AnalysisVerdict {
            issues_detected: Vec::new(),
        })];

        let advance = advance_analysis(
            stage_row,
            &ticket.id,
            &ticket.workspace_name,
            &mut plan,
            &outcomes,
            &[],
        )
        .await
        .unwrap();

        assert!(advance == AnalysisAdvance::Finished);
        assert_eq!(
            crate::util::test::expect_ticket_phase(store, &ticket.id).await,
            TicketPhase::Planning
        );
        let ticket = store.get_ticket(&ticket.id).await.unwrap().unwrap();
        assert!(
            !ticket.comments.iter().any(|c| c.role == analysis::STAGE),
            "a clean analysis pass writes no comment"
        );
    }

    #[tokio::test]
    async fn all_unparseable_analysis_answers_stop_the_pass_without_transition() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let (ticket, stage_conv, stage_row) = stage_fixture(
            TicketPhase::Analysis,
            "/tmp/analysis_unparseable_ws",
            "analysis_unparseable_ws",
        )
        .await;
        let store = board::store();
        let mut plan = analysis_plan(&ticket);
        let failures = vec![(
            0,
            SlotFailure::unreadable_verdict(
                "parse_failed: bad json".to_string(),
                Some("raw analyst prose".to_string()),
            ),
        )];

        let advance = advance_analysis(
            stage_row,
            &ticket.id,
            &ticket.workspace_name,
            &mut plan,
            &[],
            &failures,
        )
        .await
        .unwrap();

        assert!(advance == AnalysisAdvance::Finished);
        assert_eq!(
            crate::util::test::expect_ticket_phase(store, &ticket.id).await,
            TicketPhase::Analysis
        );
        assert!(
            agent_messages::active_top_level_row(&store.conn, &stage_conv.id)
                .await
                .unwrap()
                .is_none(),
            "the stopped pass leaves no active row"
        );
        assert_eq!(
            agent_messages::get(&store.conn, stage_row)
                .await
                .unwrap()
                .unwrap()
                .status,
            crate::agent_messages::Status::Stopped
        );
    }

    #[tokio::test]
    async fn a_second_unparseable_analysis_pass_is_a_stage_death() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let (ticket, stage_conv, stage_row) = stage_fixture(
            TicketPhase::Analysis,
            "/tmp/analysis_unparseable_pass_two_ws",
            "analysis_unparseable_pass_two_ws",
        )
        .await;
        let store = board::store();
        let mut plan = analysis_plan(&ticket);
        plan.pass = MAX_ANALYSIS_PASSES;
        let failures = vec![(
            0,
            SlotFailure::unreadable_verdict(
                "parse_failed: bad json".to_string(),
                Some("raw analyst prose".to_string()),
            ),
        )];

        let advance = advance_analysis(
            stage_row,
            &ticket.id,
            &ticket.workspace_name,
            &mut plan,
            &[],
            &failures,
        )
        .await
        .unwrap();

        assert!(advance == AnalysisAdvance::Finished);
        assert_eq!(
            crate::util::test::expect_ticket_phase(store, &ticket.id).await,
            TicketPhase::Analysis
        );
        assert!(
            crate::workspace::paused_now(&ticket.workspace_name)
                .await
                .unwrap(),
            "the second unparseable pass pauses the workspace"
        );
        assert_eq!(
            agent_messages::get(&store.conn, stage_row)
                .await
                .unwrap()
                .unwrap()
                .status,
            crate::agent_messages::Status::Failed
        );
        assert!(
            agent_messages::active_top_level_row(&store.conn, &stage_conv.id)
                .await
                .unwrap()
                .is_none(),
            "the failed pass leaves no active row"
        );
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn run_inner_analysis_groups_escalates_and_settles_into_planning() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = std::sync::Arc::new(crate::util::test::FakeProvider::new().ok(
            r#"{"summary":"One blocker and one minor concern.","groups":[{"heading":"The blocker","members":[{"id":0,"collapsed_ids":[2]}]},{"heading":"A minor concern","members":[{"id":1}]}],"ungrouped":[]}"#,
        ));
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let (ticket, stage_conv, stage_row) = stage_fixture(
            TicketPhase::Analysis,
            "/tmp/run_inner_analysis_ws",
            "run_inner_analysis_ws",
        )
        .await;
        let store = board::store();
        let plan = analysis_plan(&ticket);
        save_plan(stage_row, &plan).await.unwrap();
        let analyst_verdicts = [
            r#"{"issues":[{"text":"same blocker","grade":"blocker"},{"text":"minor nit","grade":"minor"}]}"#,
            r#"{"issues":[{"text":"same blocker restated","grade":"minor"}]}"#,
        ];
        for (step, answer) in analyst_verdicts.iter().enumerate() {
            insert_done_slot_row(
                stage_row,
                &stage_conv.id,
                i64::try_from(step).unwrap(),
                answer,
            )
            .await;
        }
        let blocker_verdict = r#"{"verdicts":[{"index":0,"kind":"main_path_blocker","severity":"high","impact":"blocks the main path","reasoning":"code confirms it"}]}"#;
        for step in 2..4 {
            insert_done_slot_row(stage_row, &stage_conv.id, step, blocker_verdict).await;
        }

        run_inner(&stage_conv).await.unwrap();

        assert_eq!(
            crate::util::test::expect_ticket_phase(store, &ticket.id).await,
            TicketPhase::Planning
        );
        let ticket = store.get_ticket(&ticket.id).await.unwrap().unwrap();
        let comment = ticket
            .comments
            .iter()
            .find(|c| c.role == analysis::STAGE)
            .map(|c| c.content.clone())
            .expect("the consolidated Analysis comment");
        assert!(
            comment.contains("One blocker and one minor concern."),
            "{comment}"
        );
        assert!(comment.contains("**The blocker**"), "{comment}");
        assert!(comment.contains("- [blocker] same blocker"), "{comment}");
        assert!(comment.contains("### Blocker verification"), "{comment}");
        assert!(comment.contains("main-path blocker"), "{comment}");
        assert!(comment.contains("severity: high"), "{comment}");
        assert_eq!(
            fake.request_messages.lock().unwrap().len(),
            1,
            "pre-settled slots need only the grouping request"
        );
        let saved: StagePlan = serde_json::from_value(
            agent_messages::get(&store.conn, stage_row)
                .await
                .unwrap()
                .unwrap()
                .work
                .unwrap(),
        )
        .unwrap();
        assert_eq!(saved.slots.len(), 4);
        assert_eq!(
            saved
                .slots
                .iter()
                .filter(|slot| slot.cohort == analysis::BLOCKER_VERIFIER_COHORT)
                .count(),
            2
        );
    }

    #[tokio::test]
    async fn place_slot_row_retry_notes_carry_the_comment_author() {
        use crate::agent_messages::{NewMessage, SYSTEM, insert_tx};
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let store = crate::pipeline::board::store();
        let ws =
            crate::util::test::create_test_workspace("/tmp/retry_sender_ws", "retry_sender_ws")
                .await;
        let ticket = crate::util::test::TicketBuilder::new(store, &ws)
            .title("T")
            .desc("D")
            .create()
            .await
            .unwrap();
        let admin = crate::users::ADMIN_USER_NAME;
        let manager = crate::conversations::ensure_named(
            &NewConversation::new(Kind::Manager)
                .scope(ws.name.clone())
                .workspace(ws.name.clone())
                .account(admin),
        )
        .await
        .unwrap();
        let stage_conv = crate::conversations::ensure_named(
            &NewConversation::new(Kind::Stage)
                .ticket(ticket.clone())
                .workspace(ws.name.clone())
                .account(admin),
        )
        .await
        .unwrap();
        let slot_conv = crate::conversations::create(
            &NewConversation::new(Kind::StageSlot)
                .role("engineer")
                .workspace(ws.name.clone())
                .account(admin)
                .ticket(ticket.clone()),
        )
        .await
        .unwrap();
        let now = crate::db::now();
        let tx = store.conn.begin_tx().await.unwrap();
        let stage_row = insert_tx(
            &tx,
            &NewMessage::new(stage_conv.id.clone(), SYSTEM, "pass")
                .request(true)
                .workspace(ws.name.clone()),
        )
        .await
        .unwrap()
        .unwrap();
        for (id, role, content) in [
            ("retry_user_comment", "user:admin", "user note"),
            ("retry_manager_comment", "manager", "manager note"),
        ] {
            tx.execute(
                "INSERT INTO ticket_comments (id, ticket_id, role, content, created_at) \
                 VALUES (?1, ?2, ?3, ?4, ?5)",
                crate::db::params![id, ticket.as_str(), role, content, now.as_str()],
            )
            .await
            .unwrap();
        }
        let slot = SlotPlan {
            idx: 0,
            role: "engineer".to_string(),
            task: "task".to_string(),
            cohort: "engineer".to_string(),
        };
        place_slot_row_tx(
            &tx,
            &stage_conv,
            stage_row,
            "gui",
            &slot,
            TicketPhase::InDevelopment,
            &ws.name,
            &ticket,
            Some(&slot_conv.id),
        )
        .await
        .unwrap();
        let rows = tx
            .query(
                "SELECT sender, text FROM messages WHERE addressee = ?1 AND work IS NOT NULL",
                crate::db::params![slot_conv.id.as_str()],
            )
            .await
            .unwrap();
        let sender_for = |text: &str| {
            rows.iter()
                .find(|row| row.get::<String>(1).unwrap() == text)
                .map(|row| row.get::<String>(0).unwrap())
                .unwrap_or_default()
        };
        assert_eq!(sender_for("user note"), "user:admin");
        assert_eq!(sender_for("manager note"), manager.id);
        tx.commit().await.unwrap();
    }

    async fn manager_messages(workspace: &str) -> Vec<String> {
        let conn = &crate::session::store().conn;
        let manager = crate::conversations::find_named(
            conn,
            &NewConversation::new(Kind::Manager)
                .scope(workspace.to_string())
                .workspace(workspace.to_string())
                .account(crate::users::ADMIN_USER_NAME),
        )
        .await
        .unwrap();
        let Some(manager) = manager else {
            return Vec::new();
        };
        conn.query_map_strict(
            "SELECT text FROM messages WHERE addressee = ?1 AND sender = 'system' ORDER BY id",
            params![manager.id.as_str()],
            |row| row.get::<String>(0),
        )
        .await
        .unwrap()
    }

    async fn insert_stage_row(stage_conv: &Conversation, ws_name: &str) -> i64 {
        use crate::agent_messages::{NewMessage, SYSTEM};
        let tx = board::store().conn.begin_tx().await.unwrap();
        let id = agent_messages::insert_tx(
            &tx,
            &NewMessage::new(stage_conv.id.clone(), SYSTEM, "pass")
                .request(true)
                .workspace(ws_name.to_string()),
        )
        .await
        .unwrap()
        .unwrap();
        tx.commit().await.unwrap();
        id
    }

    #[tokio::test]
    async fn routine_hops_buffer_until_the_next_notification_which_includes_its_own_hop() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let (ticket, stage_conv, stage_row) = stage_fixture(
            TicketPhase::InDevelopment,
            "/tmp/notify_buffer_ws",
            "notify_buffer_ws",
        )
        .await;
        let ws_name = ticket.workspace_name.clone();

        settle_and_transition(
            stage_row,
            &ticket,
            TicketPhase::InDevelopment,
            TicketPhase::Verification,
            "engineer",
            &[],
            false,
            None,
            false,
            "engineer answer",
        )
        .await
        .unwrap();
        assert!(
            manager_messages(&ws_name).await.is_empty(),
            "in_development -> verification must not wake the Manager"
        );

        let ticket = board::store()
            .get_ticket(&ticket.id)
            .await
            .unwrap()
            .unwrap();
        let row = insert_stage_row(&stage_conv, &ws_name).await;
        settle_and_transition(
            row,
            &ticket,
            TicketPhase::Verification,
            TicketPhase::InSanitation,
            "verification",
            &[],
            false,
            None,
            false,
            "verification answer",
        )
        .await
        .unwrap();
        assert!(
            manager_messages(&ws_name).await.is_empty(),
            "verification -> in_sanitation must not wake the Manager"
        );

        let ticket = board::store()
            .get_ticket(&ticket.id)
            .await
            .unwrap()
            .unwrap();
        let row = insert_stage_row(&stage_conv, &ws_name).await;
        settle_and_transition(
            row,
            &ticket,
            TicketPhase::InSanitation,
            TicketPhase::Done,
            "sanitation",
            &[],
            false,
            None,
            false,
            "sanitation answer",
        )
        .await
        .unwrap();

        let messages = manager_messages(&ws_name).await;
        assert_eq!(messages.len(), 1, "only the Done transition wakes him");
        let text = &messages[0];
        assert!(text.contains("<ticket-updates>"), "{text}");
        assert!(text.contains("in_development → verification"), "{text}");
        assert!(text.contains("verification → in_sanitation"), "{text}");
        assert!(
            text.contains("in_sanitation → done"),
            "the triggering hop is in <ticket-updates>: {text}"
        );
    }

    #[tokio::test]
    async fn a_non_warning_bounce_buffers_its_hop_for_the_manager_turn() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let (ticket, _stage_conv, stage_row) = stage_fixture(
            TicketPhase::Verification,
            "/tmp/bounce_buffer_ws",
            "bounce_buffer_ws",
        )
        .await;
        bounce(
            stage_row,
            &ticket,
            TicketPhase::Verification,
            "verification",
            verification::STAGE,
            None,
            "first failure",
            "answer",
        )
        .await
        .unwrap();
        assert_eq!(
            crate::util::test::expect_ticket_phase(board::store(), &ticket.id).await,
            TicketPhase::InDevelopment
        );
        assert!(
            manager_messages(&ticket.workspace_name).await.is_empty(),
            "a bounce off the warning grid must not wake the Manager"
        );
        let drained = board::drain_manager_updates(&ticket.workspace_name).await;
        assert!(
            drained.contains("verification → in_development"),
            "the buffered bounce reaches the Manager's next turn: {drained}"
        );
    }

    #[tokio::test]
    async fn bounce_warning_names_the_ticket_title_stage_count_and_feedback() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let (ticket, _stage_conv, stage_row) = stage_fixture(
            TicketPhase::Verification,
            "/tmp/bounce_warning_ws",
            "bounce_warning_ws",
        )
        .await;
        board::store()
            .conn
            .execute(
                "UPDATE tickets SET title = ?1, bounce_count = 1 WHERE id = ?2",
                params!["Fix the parser", ticket.id.as_str()],
            )
            .await
            .unwrap();
        board::store()
            .add_comment(
                &ticket.id,
                crate::Role::Engineer.as_str(),
                None,
                "changed the parser",
            )
            .await
            .unwrap();
        let ticket = board::store()
            .get_ticket(&ticket.id)
            .await
            .unwrap()
            .unwrap();
        bounce(
            stage_row,
            &ticket,
            TicketPhase::Verification,
            "verification",
            verification::STAGE,
            None,
            "the test still fails",
            "answer",
        )
        .await
        .unwrap();
        let messages = manager_messages(&ticket.workspace_name).await;
        assert_eq!(messages.len(), 1);
        let text = &messages[0];
        assert!(text.contains("count=\"2\""), "{text}");
        assert!(text.contains("Fix the parser"), "{text}");
        assert!(
            text.contains("came back to development from verification for the 2-th time"),
            "{text}"
        );
        assert!(text.contains("the test still fails"), "{text}");
        assert!(text.contains("changed the parser"), "{text}");
    }

    #[tokio::test]
    async fn bounce_warning_falls_back_when_no_comment_and_no_engineer_summary_exist() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let (ticket, _stage_conv, stage_row) = stage_fixture(
            TicketPhase::InSanitation,
            "/tmp/bounce_warning_fallback_ws",
            "bounce_warning_fallback_ws",
        )
        .await;
        board::store()
            .conn
            .execute(
                "UPDATE tickets SET bounce_count = 3 WHERE id = ?1",
                params![ticket.id.as_str()],
            )
            .await
            .unwrap();
        let ticket = board::store()
            .get_ticket(&ticket.id)
            .await
            .unwrap()
            .unwrap();
        bounce(
            stage_row,
            &ticket,
            TicketPhase::InSanitation,
            "sanitation",
            sanitation::STAGE,
            None,
            "",
            "answer",
        )
        .await
        .unwrap();
        let messages = manager_messages(&ticket.workspace_name).await;
        assert_eq!(messages.len(), 1);
        let text = &messages[0];
        assert!(
            text.contains("came back to development from sanitation for the 4-th time"),
            "{text}"
        );
        assert!(
            text.contains(
                crate::prompt::load_prompt("pipeline/bounce_warning_no_feedback.md").trim()
            ),
            "{text}"
        );
        assert!(
            text.contains(
                crate::prompt::load_prompt("pipeline/bounce_warning_no_engineer_summary.md").trim()
            ),
            "{text}"
        );
    }

    #[tokio::test]
    async fn breaker_trip_failure_notification_carries_the_stage_comment_and_breaker_sentence() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let (ticket, _stage_conv, stage_row) =
            stage_fixture(TicketPhase::Verification, "/tmp/breaker_ws", "breaker_ws").await;
        let ws = crate::workspace::get_by_name(&ticket.workspace_name)
            .await
            .unwrap()
            .unwrap();
        let sibling =
            crate::util::test::make_ticket(board::store(), &ws, "Sibling", TicketPhase::Queued)
                .await;
        board::store()
            .conn
            .execute(
                "UPDATE tickets SET bounce_count = ?1 WHERE id = ?2",
                params![crate::pipeline::MAX_BOUNCES as i64, ticket.id.as_str()],
            )
            .await
            .unwrap();
        let ticket = board::store()
            .get_ticket(&ticket.id)
            .await
            .unwrap()
            .unwrap();
        bounce(
            stage_row,
            &ticket,
            TicketPhase::Verification,
            "verification",
            verification::STAGE,
            None,
            "the stage found a real failure",
            "answer",
        )
        .await
        .unwrap();
        assert_eq!(
            crate::util::test::expect_ticket_phase(board::store(), &ticket.id).await,
            TicketPhase::Failed
        );
        assert_eq!(
            crate::util::test::expect_ticket_phase(board::store(), &sibling).await,
            TicketPhase::Planning,
            "the queued sibling moves to Planning as part of the trip"
        );
        let messages = manager_messages(&ticket.workspace_name).await;
        assert_eq!(messages.len(), 1);
        let text = &messages[0];
        assert!(text.contains("the stage found a real failure"), "{text}");
        assert!(
            !text.contains("bounced back too many times"),
            "the breaker line is not the failure details: {text}"
        );
        assert!(
            text.contains(
                crate::prompt::load_prompt("pipeline/breaker_budget_exhausted.md").trim()
            ),
            "{text}"
        );
    }

    #[tokio::test]
    async fn breaker_trip_without_a_stage_comment_uses_the_generic_failure_reason() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let (ticket, _stage_conv, stage_row) = stage_fixture(
            TicketPhase::Verification,
            "/tmp/breaker_empty_ws",
            "breaker_empty_ws",
        )
        .await;
        board::store()
            .conn
            .execute(
                "UPDATE tickets SET bounce_count = ?1 WHERE id = ?2",
                params![crate::pipeline::MAX_BOUNCES as i64, ticket.id.as_str()],
            )
            .await
            .unwrap();
        let ticket = board::store()
            .get_ticket(&ticket.id)
            .await
            .unwrap()
            .unwrap();
        bounce(
            stage_row,
            &ticket,
            TicketPhase::Verification,
            "verification",
            verification::STAGE,
            None,
            "",
            "answer",
        )
        .await
        .unwrap();
        let messages = manager_messages(&ticket.workspace_name).await;
        assert_eq!(messages.len(), 1);
        let text = &messages[0];
        assert!(
            text.contains(crate::prompt::load_prompt("pipeline/unknown_failure_reason.md").trim()),
            "{text}"
        );
        assert!(!text.contains("bounced back too many times"), "{text}");
    }

    fn slot_plan(idx: i64, cohort: &str) -> SlotPlan {
        SlotPlan {
            idx,
            role: "worker".to_string(),
            task: "task".to_string(),
            cohort: cohort.to_string(),
        }
    }

    #[test]
    fn slot_labels_number_each_cohort_and_keep_unknown_cohorts() {
        let plan = plan_with(
            TicketPhase::Verification,
            vec![
                slot_plan(0, analysis::ANALYST_COHORT),
                slot_plan(1, analysis::ANALYST_COHORT),
                slot_plan(2, analysis::BLOCKER_VERIFIER_COHORT),
                slot_plan(3, analysis::BLOCKER_VERIFIER_COHORT),
                slot_plan(4, "reviewer"),
                slot_plan(5, "tester"),
                slot_plan(6, "engineer"),
                slot_plan(7, "sanitation"),
                slot_plan(8, "custom"),
            ],
        );
        assert_eq!(slot_label(&plan, 0), "analyst 1");
        assert_eq!(slot_label(&plan, 1), "analyst 2");
        assert_eq!(
            slot_label(&plan, 2),
            "blocker verifier 1",
            "per-cohort numbering ignores earlier cohorts"
        );
        assert_eq!(slot_label(&plan, 3), "blocker verifier 2");
        assert_eq!(slot_label(&plan, 4), "code reviewer 1");
        assert_eq!(slot_label(&plan, 5), "functional tester");
        assert_eq!(slot_label(&plan, 6), "engineer");
        assert_eq!(slot_label(&plan, 7), "sanitation agent");
        assert_eq!(slot_label(&plan, 8), "custom");
    }

    #[test]
    fn participant_blocks_maps_every_failure_with_its_details() {
        let plan = plan_with(
            TicketPhase::Analysis,
            vec![
                slot_plan(0, analysis::ANALYST_COHORT),
                slot_plan(1, analysis::ANALYST_COHORT),
                slot_plan(2, analysis::BLOCKER_VERIFIER_COHORT),
            ],
        );
        let failures = vec![
            (
                0,
                SlotFailure {
                    reason: "the provider failed".to_string(),
                    response: None,
                    outcome: notice::Outcome::NoAnswer,
                    class: Some("transport".to_string()),
                    attempts: Some(2),
                    error: "the provider call failed".to_string(),
                },
            ),
            (
                2,
                SlotFailure::unreadable_verdict(
                    "parse_failed: bad json".to_string(),
                    Some("raw verifier prose".to_string()),
                ),
            ),
        ];
        let blocks = participant_blocks(&plan, &failures);
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].label, "analyst 1");
        assert_eq!(blocks[0].outcome, notice::Outcome::NoAnswer);
        assert_eq!(blocks[0].class.as_deref(), Some("transport"));
        assert_eq!(blocks[0].attempts, Some(2));
        assert_eq!(blocks[0].error, "the provider call failed");
        assert_eq!(blocks[1].label, "blocker verifier 1");
        assert_eq!(blocks[1].outcome, notice::Outcome::VerdictUnreadable);
        assert_eq!(blocks[1].class, None);
        assert_eq!(blocks[1].attempts, None);
        assert!(
            blocks[1].error.contains("parse_failed: bad json"),
            "{}",
            blocks[1].error
        );
    }

    #[tokio::test]
    async fn stage_death_notice_renders_one_block_per_failed_participant() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let (ticket, _stage_conv, stage_row) = stage_fixture(
            TicketPhase::Analysis,
            "/tmp/stage_death_participants_ws",
            "stage_death_participants_ws",
        )
        .await;
        let plan = plan_with(
            TicketPhase::Analysis,
            vec![
                slot_plan(0, analysis::ANALYST_COHORT),
                slot_plan(1, analysis::ANALYST_COHORT),
            ],
        );
        let failures = vec![
            (
                0,
                SlotFailure {
                    reason: "the provider failed".to_string(),
                    response: None,
                    outcome: notice::Outcome::NoAnswer,
                    class: Some("transport".to_string()),
                    attempts: Some(2),
                    error: "the provider call failed".to_string(),
                },
            ),
            (
                1,
                SlotFailure::unreadable_verdict(
                    "parse_failed: bad json".to_string(),
                    Some("raw analyst prose".to_string()),
                ),
            ),
        ];
        let blocks = participant_blocks(&plan, &failures);
        stage_death(
            &ticket.id,
            &ticket.workspace_name,
            TicketPhase::Analysis,
            stage_row,
            "the analyst slot failed",
            blocks,
        )
        .await
        .unwrap();
        assert!(
            crate::workspace::paused_now(&ticket.workspace_name)
                .await
                .unwrap(),
            "a stage death pauses the workspace"
        );
        let messages = manager_messages(&ticket.workspace_name).await;
        assert_eq!(messages.len(), 1);
        let text = &messages[0];
        assert!(
            text.contains(
                "analyst 1 — produced no answer\n\
                 Classification: transport.\n\
                 Attempts before giving up: 2.\n\
                 Error: the provider call failed"
            ),
            "{text}"
        );
        assert!(
            text.contains(
                "analyst 2 — produced an answer but its verdict could not be read\n\
                 The product recorded no classification for this failure.\n\
                 Error: parse_failed: bad json"
            ),
            "{text}"
        );
        assert!(
            !text.contains("Attempts before giving up: 2.\nError: parse_failed"),
            "the second block has no attempts line: {text}"
        );
    }

    #[tokio::test]
    async fn sweep_death_notice_renders_the_stage_block() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let (ticket, _stage_conv, stage_row) = stage_fixture(
            TicketPhase::InDevelopment,
            "/tmp/sweep_death_stage_block_ws",
            "sweep_death_stage_block_ws",
        )
        .await;
        let row = agent_messages::get(&board::store().conn, stage_row)
            .await
            .unwrap()
            .unwrap();
        sweep_death(&row, "the work died three times")
            .await
            .unwrap();
        let messages = manager_messages(&ticket.workspace_name).await;
        assert_eq!(messages.len(), 1);
        let text = &messages[0];
        assert!(
            text.contains(
                "Development stage — did not finish\n\
                 The product recorded no classification for this failure.\n\
                 Error: the work died three times"
            ),
            "{text}"
        );
    }

    #[tokio::test]
    async fn analysis_death_without_failures_renders_the_stage_block() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let (ticket, _stage_conv, stage_row) = stage_fixture(
            TicketPhase::Analysis,
            "/tmp/analysis_death_stage_block_ws",
            "analysis_death_stage_block_ws",
        )
        .await;
        let mut plan = analysis_plan(&ticket);
        plan.pass = MAX_ANALYSIS_PASSES;
        let advance = advance_analysis(
            stage_row,
            &ticket.id,
            &ticket.workspace_name,
            &mut plan,
            &[],
            &[],
        )
        .await
        .unwrap();
        assert!(advance == AnalysisAdvance::Finished);
        let messages = manager_messages(&ticket.workspace_name).await;
        assert_eq!(messages.len(), 1);
        let text = &messages[0];
        assert!(
            text.contains(
                "Analysis stage — produced no answer\n\
                 The product recorded no classification for this failure.\n\
                 Error: the analysis round produced no parseable verdict"
            ),
            "{text}"
        );
    }
}
