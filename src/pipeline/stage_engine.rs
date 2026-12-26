//! The stage engine: the code body of a `Kind::Stage` conversation.
//!
//! One stage conversation per ticket owns one pass at a time: a top-level stage row is the pass,
//! its `work` JSON holds the plan (the phase, the staffed slots and each slot's full task), and
//! each slot is a child row addressed to a fresh `Kind::StageSlot` conversation. The engine places
//! the plan once, retries failed slots up to three rows, and consolidates the terminal outcomes
//! into the ticket's next transition. A slot that fails after three rows is a stage death: the
//! workspace pauses and the Manager receives one notice row in the same transaction.

use std::time::Duration;

use serde::{Deserialize, Serialize};
use tracing::warn;

use crate::Workspace;
use crate::agent_messages::{self, AgentMessage, MAX_SLOT_ROWS, NewMessage, Status};
use crate::conversations::{self, Conversation, Kind, NewConversation};
use crate::db::{self, Connection, TxGuard, params};
use crate::pipeline::board::{self, Ticket, TicketPhase};
use crate::pipeline::{analysis, development, notice, sanitation, verdict, verification};
use crate::workspace_profile::{Profile, Slot, SlotRole, Staffed};

/// The plan persisted on a pass's stage row `work` JSON.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct StagePlan {
    phase: String,
    pass: i64,
    staffing: serde_json::Value,
    slots: Vec<SlotPlan>,
    /// The verification pass's project-commands result, run once when the plan is built.
    #[serde(default)]
    commands: Option<PlanCommands>,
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
}

/// The project-commands result persisted in a verification pass's plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct PlanCommands {
    section: String,
    passed: bool,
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
    Engineer(String),
    Verdict(crate::Verdict),
    Sanitation(crate::SanitationVerdict),
}

/// One slot's state on a tick.
enum SlotState {
    Pending,
    Done(ParsedOutcome),
    Failed(String),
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

    let plan = if let Some(plan) = row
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
        let mut plan = build_plan(&ticket, &ws, phase, pass, commands.as_ref()).await;
        if phase == TicketPhase::Verification {
            // The workspace's project commands are the verification round's own work, run once
            // when the pass begins; a failed command bounces the ticket.
            if let Some(result) = verification::run_project_commands(commands.as_ref(), &ws).await?
            {
                plan.commands = Some(PlanCommands {
                    section: result.section,
                    passed: result.passed,
                });
            } else {
                agent_messages::requeue_running(&conv.id).await?;
                return Ok(());
            }
        }
        let plan_json = serde_json::to_string(&plan)?;
        db::write_tx(connection, move |tx| {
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
        plan
    };
    let plan_phase: TicketPhase = plan
        .phase
        .parse()
        .map_err(|e| anyhow::anyhow!("stage plan has an unknown phase '{}': {e}", plan.phase))?;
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

        let mut states = Vec::with_capacity(plan.slots.len());
        let mut any_pending = false;
        let mut ended = false;
        for slot in &plan.slots {
            if workspace_paused(&ws_name).await {
                agent_messages::code_handover(&conv.id, row_id, true).await;
                return Ok(());
            }
            match evaluate_slot(
                connection, conv, &current, slot, plan_phase, &ws_name, &ticket_id,
            )
            .await?
            {
                SlotState::Pending => {
                    any_pending = true;
                    states.push(None);
                }
                SlotState::Done(outcome) => states.push(Some(Ok(outcome))),
                SlotState::Failed(reason) => states.push(Some(Err(reason))),
                SlotState::Ended => ended = true,
            }
        }
        if ended {
            // A deliberately stopped slot ends the pass; the board places a new pass when the
            // ticket is still in the phase.
            stop_pass(row_id, "a slot was stopped").await?;
            return Ok(());
        }
        if any_pending {
            if !crate::shutdown::sleep_or_shutdown_or_drain(Duration::from_millis(500)).await {
                // A forced cut leaves the row `running` so the sweep counts a death; a graceful
                // drain returns it to `queued` without spending an attempt.
                agent_messages::code_handover(&conv.id, row_id, false).await;
                return Ok(());
            }
            continue;
        }
        if workspace_paused(&ws_name).await {
            agent_messages::code_handover(&conv.id, row_id, true).await;
            return Ok(());
        }
        if let Some(reason) = states.iter().find_map(|state| match state {
            Some(Err(reason)) => Some(reason.clone()),
            _ => None,
        }) {
            stage_death(&ticket_id, &ws_name, plan_phase, row_id, &reason).await?;
            return Ok(());
        }

        let outcomes: Vec<ParsedOutcome> = states
            .into_iter()
            .filter_map(|state| match state {
                Some(Ok(outcome)) => Some(outcome),
                _ => None,
            })
            .collect();
        consolidate_and_advance(row_id, &ticket_id, &ws_name, plan_phase, &plan, &outcomes).await?;
        return Ok(());
    }
}

/// The `extract` schema a slot row of `phase` carries: the answer is transformed into the phase's
/// verdict before the row settles. Every working phase's answer is extracted after the round, so
/// no slot prompt ever asks for JSON.
fn slot_schema(phase: TicketPhase) -> Option<serde_json::Value> {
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
    slot_schema(phase).map(|schema| {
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
        "analyst" => "extraction/analyst.md",
        "engineer" => "extraction/engineer.md",
        "reviewer" => "extraction/reviewer.md",
        "tester" => "extraction/qa.md",
        "sanitation" => "extraction/sanitation.md",
        _ => return None,
    };
    Some(crate::prompt::load_prompt(prompt))
}

/// Build a fresh pass's plan: the phase's slots from the workspace profile and the ticket's live
/// comments.
async fn build_plan(
    ticket: &Ticket,
    ws: &Workspace,
    phase: TicketPhase,
    pass: i64,
    commands: Option<&crate::DiagnosticsCommands>,
) -> StagePlan {
    let profile = crate::workspace_profile::read(ws).profile;
    let engineer = staffed_for(&profile, Slot::InDevelopment)
        .await
        .unwrap_or_else(|| Staffed::builtin(Slot::InDevelopment));
    let reviewer = staffed_for(&profile, Slot::Reviewer).await;
    let tester = staffed_for(&profile, Slot::Tester)
        .await
        .unwrap_or_else(|| Staffed::builtin(Slot::Tester));

    let mut review_ran = false;
    let mut review_skipped = false;
    let mut review_head = None;
    let mut review_tree = None;
    let specs: Vec<super::SlotSpec> = match phase {
        TicketPhase::Analysis => analysis::slots(ticket),
        TicketPhase::InDevelopment => {
            let custom = engineer.name().is_some();
            vec![development::slot(
                super::staffed_role_name(&engineer),
                custom,
            )]
        }
        TicketPhase::Verification => {
            let brief = verification::commands_brief(commands);
            let mut slots = Vec::new();
            if let Some(reviewer) = reviewer.as_ref() {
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
            slots.push(verification::tester_slot(ticket, &profile, &tester, &brief));
            slots
        }
        TicketPhase::InSanitation => sanitation::slots(ws, ticket).await,
        _ => Vec::new(),
    };
    let staffing = serde_json::json!({
        "analyst": crate::Role::Analyst.as_str(),
        "engineer": super::staffed_role_name(&engineer),
        "reviewer": reviewer.as_ref().map(super::staffed_role_name),
        "tester": super::staffed_role_name(&tester),
        "sanitation": crate::Role::Sanitation.as_str(),
    });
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
    StagePlan {
        phase: phase.as_ref().to_string(),
        pass,
        staffing,
        slots,
        commands: None,
        review_ran,
        review_skipped,
        review_head,
        review_tree,
    }
}

async fn staffed_for(profile: &Profile, slot: Slot) -> Option<Staffed> {
    match profile.staffed(slot).await {
        SlotRole::Run(staffed) => Some(staffed),
        SlotRole::Waiting(_) => Some(Staffed::builtin(slot)),
        SlotRole::Dropped => None,
    }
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
async fn evaluate_slot(
    conn: &Connection,
    stage_conv: &Conversation,
    stage_row: &AgentMessage,
    slot: &SlotPlan,
    plan_phase: TicketPhase,
    ws_name: &str,
    ticket_id: &str,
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
            match parse_outcome(plan_phase, &answer) {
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
                        &reason,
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
                conn, stage_conv, stage_row, slot, plan_phase, ws_name, ticket_id, None, &reason,
            )
            .await
        }
    }
}

/// Retry a failed slot in the same slot conversation while fewer than three rows exist for it;
/// otherwise the slot is failed. `failed_done` is a done row whose answer failed parsing: it is
/// marked failed in the same transaction as the retry placement, and the row count that decides
/// retry-vs-failed is read inside that transaction too.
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
    reason: &str,
) -> anyhow::Result<SlotState> {
    let stage_conv = stage_conv.clone();
    let stage_row_id = stage_row.id;
    let channel = stage_row.channel.clone();
    let slot = slot.clone();
    let ws_name = ws_name.to_string();
    let ticket_id = ticket_id.to_string();
    let failed_done_id = failed_done.map(|row| row.id);
    let reason = reason.to_string();
    let reason_for_tx = reason.clone();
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
        Ok(SlotState::Failed(reason))
    }
}

/// Parse a slot's `done` answer as the phase's verdict — the one definition of which phase's
/// answer must parse.
fn parse_outcome(phase: TicketPhase, answer: &str) -> Result<ParsedOutcome, String> {
    match phase {
        TicketPhase::Analysis => analysis::parse_verdict(answer).map(ParsedOutcome::Analysis),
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
pub(crate) fn slot_answer_parses(phase: TicketPhase, answer: &str) -> bool {
    parse_outcome(phase, answer).is_ok()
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
            Box::pin(async move {
                let (applied, stopped_now) =
                    stage_death_tx(tx, &ticket, &ws_name, phase, stage_row_id, &reason, true)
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
                Box::pin(async move {
                    let (_, stopped_now) =
                        stage_death_tx(tx, &ticket, &ws_name, phase, stage_row_id, &reason, false)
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
    stage_death(&conversation.ticket, &ws_name, phase, row.id, reason).await?;
    agent_messages::settle_cleanups().await;
    Ok(())
}

async fn stage_death_tx(
    tx: &TxGuard<'_>,
    ticket: &Ticket,
    ws_name: &str,
    phase: TicketPhase,
    stage_row_id: i64,
    reason: &str,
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
    let text =
        notice::render_workspace_stop(ws_name, &ticket.id, &ticket.title, stage, reason, paused);
    let notice_msg = NewMessage::new(manager.id.clone(), agent_messages::SYSTEM, text)
        .request(true)
        .workspace(ws_name.to_string())
        .account(admin);
    agent_messages::insert_tx(tx, &notice_msg).await?;
    Ok((true, stopped))
}

/// Complete the stage row and apply the ticket transition in ONE transaction: a crash cannot
/// leave the row `done` while the ticket stays in its phase. The transition's context blocks are
/// read before the transaction; after commit the row's sender deliveries are performed, the
/// transition's side effects run, and the conversations the transition notified are woken. Returns
/// whether the transition was applied.
#[expect(clippy::too_many_arguments)]
async fn settle_and_transition(
    stage_row_id: i64,
    ticket: &Ticket,
    source: TicketPhase,
    target: TicketPhase,
    actor: &str,
    comments: &[(&str, Option<&str>, &str)],
    increment_bounce: bool,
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
    let failure_comment = comments.last().map(|(_, _, content)| *content);
    let blocks = board::transition_blocks(ticket, target, increment_bounce, failure_comment).await;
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
    let Some((deliveries, stopped, slots, manager_id)) = db::write_tx(conn, move |tx| {
        let row = row.clone();
        let ticket = ticket.clone();
        let actor = actor.clone();
        let answer = answer.clone();
        let comments = comments.clone();
        let blocks = blocks.clone();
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
            let Some((stopped, slots, manager_id)) = board::transition_with_notice_tx(
                tx,
                &ticket,
                Some(source),
                target,
                actor.as_str(),
                &comment_refs,
                increment_bounce,
                &blocks,
            )
            .await?
            else {
                return Ok::<_, anyhow::Error>(None);
            };
            board::mark_comments_delivered_tx(tx, &ticket.id).await?;
            Ok(Some((deliveries, stopped, slots, manager_id)))
        })
    })
    .await?
    else {
        return Ok(false);
    };
    agent_messages::signal_stopped(&stopped);
    agent_messages::deliver_code_deliveries(deliveries).await;
    board::after_transition(&ticket_id, &slots, manager_id.as_deref()).await;
    Ok(board::store().get_ticket_phase(&ticket_id).await? == Some(target))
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
) -> anyhow::Result<()> {
    let Some(ticket) = board::store().get_ticket(ticket_id).await? else {
        return Ok(());
    };
    match phase {
        TicketPhase::Analysis => {
            let verdicts: Vec<crate::AnalysisVerdict> = outcomes
                .iter()
                .filter_map(|outcome| match outcome {
                    ParsedOutcome::Analysis(verdict) => Some(verdict.clone()),
                    _ => None,
                })
                .collect();
            let comment = analysis::comment(&verdicts);
            let answer = if comment.is_empty() {
                serde_json::to_string(&verdicts)?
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
                &answer,
            )
            .await?;
        }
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
            let all_pass = verdicts.iter().all(verdict::verdict_passes);
            // The synthesis runs as the staffed tester: a custom tester's model and usage role.
            let (synth_role, synth_role_name) = match tester_name.as_deref() {
                Some(custom) => (crate::Role::Custom, Some(custom)),
                None => (crate::Role::Qa, None),
            };
            let ws = crate::workspace::get_by_name(ws_name).await.ok().flatten();
            let (round, outcome) = match ws.as_ref() {
                Some(ws) => {
                    verdict::build_round_grouping(
                        verification::STAGE,
                        &verdicts,
                        synth_role,
                        synth_role_name,
                        !plan.review_ran,
                        ws,
                        &ticket.id,
                        &ticket.title,
                    )
                    .await
                }
                None => (
                    verdict::build_joint_round(verification::STAGE, &verdicts),
                    crate::consensus::RepairOutcome::Fallback,
                ),
            };
            let mut verdict_comment = verdict::render_joint_comment(
                &round,
                &outcome,
                &crate::consensus::ItemTable::new(&round.issues),
            );
            if plan.review_skipped {
                verdict_comment.insert_str(0, verification::SKIPPED_REVIEW_NOTE);
            }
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
                stage_death(
                    ticket_id,
                    ws_name,
                    phase,
                    stage_row_id,
                    "the sanitation verdict was missing",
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
/// Manager note go in one transaction, and the workspace's queued siblings move to Planning.
/// Returns whether the transition was applied.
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
        let applied = settle_and_transition(
            stage_row_id,
            ticket,
            source,
            TicketPhase::Failed,
            actor,
            &comments,
            false,
            answer,
        )
        .await?;
        if applied
            && let Err(e) = board::store()
                .drain_queued_to_planning(&ticket.workspace_name, actor)
                .await
        {
            warn!(
                ticket = %ticket.id,
                workspace = %ticket.workspace_name,
                error = %e,
                "Failed to move Queued tickets to Planning after the bounce breaker tripped"
            );
        }
        return Ok(applied);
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
        answer,
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_schema_matches_each_working_phase() {
        assert_eq!(slot_schema(TicketPhase::Analysis), Some(analysis::schema()));
        assert_eq!(
            slot_schema(TicketPhase::InDevelopment),
            Some(development::schema())
        );
        assert_eq!(
            slot_schema(TicketPhase::Verification),
            Some(verdict::schema())
        );
        assert_eq!(
            slot_schema(TicketPhase::InSanitation),
            Some(sanitation::schema())
        );
        assert_eq!(slot_schema(TicketPhase::Done), None);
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
        let outcome = parse_outcome(TicketPhase::Analysis, analysis_answer).unwrap();
        assert!(
            matches!(outcome, ParsedOutcome::Analysis(verdict) if verdict.issues_detected.len() == 1)
        );

        let outcome = parse_outcome(TicketPhase::InDevelopment, "Implemented the change.").unwrap();
        assert!(
            matches!(outcome, ParsedOutcome::Engineer(text) if text == "Implemented the change.")
        );

        let outcome = parse_outcome(
            TicketPhase::Verification,
            r#"{"score": 8, "issues": ["nit"]}"#,
        )
        .unwrap();
        assert!(matches!(outcome, ParsedOutcome::Verdict(verdict) if verdict.score == 8));

        let outcome = parse_outcome(
            TicketPhase::InSanitation,
            r#"{"pass": true, "garbage_files": [], "rationale": "clean"}"#,
        )
        .unwrap();
        assert!(matches!(outcome, ParsedOutcome::Sanitation(verdict) if verdict.pass));

        assert!(parse_outcome(TicketPhase::Queued, "anything").is_err());
        assert!(parse_outcome(TicketPhase::Done, "anything").is_err());
        assert!(parse_outcome(TicketPhase::Verification, "not a verdict").is_err());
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
            review_ran: true,
            review_skipped: false,
            review_head: Some("abc".to_string()),
            review_tree: Some("def".to_string()),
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
        assert!(!plan.review_ran);
        assert!(!plan.review_skipped);
        assert!(plan.review_head.is_none());
        assert!(plan.review_tree.is_none());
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
}
