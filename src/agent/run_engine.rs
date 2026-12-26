//! The run engine: a `run` conversation's code body (a quick analyze round or a deep research run).
//!
//! A run is one top-level row (`work.analysis` = `quick` / `deep`) whose sub-agents are child rows
//! (`parent` = the run row, `step` = the sub-agent index, `sender` = the run conversation) placed
//! into `run-agent` conversations. The engine places the slots, joins their outcomes, retries a
//! failed slot up to three rows, and completes the run row with the consolidated report. A research
//! cleanup row is placed in the same transaction as the run's completion.

use std::time::Duration;

use anyhow::Context as _;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::agent_messages::{self, AgentMessage, MAX_SLOT_ROWS, NewMessage, Status};
use crate::conversations::{self, Conversation, Kind, NewConversation};
use crate::db::params;
use crate::util::json::{parse_fenced_json, try_repair_json};
use crate::{
    AnalysisIssue, AnalysisVerdict, BlockerVerificationItem, BlockerVerificationVerdict,
    IssueGrade, VerificationVerdict,
};

/// How many analyst slots a quick analyze round places.
const QUICK_SLOTS: usize = 2;
/// How many blocker-grade issues quick analyze verifies.
const MAX_VERIFIERS: usize = 2;
/// How many gap rounds deep research runs before synthesis.
const MAX_GAP_ROUNDS: usize = 2;
/// The synthesis answer's target character band.
const SYNTHESIS_MIN_CHARS: usize = 800;
const SYNTHESIS_MAX_CHARS: usize = 2400;

/// One sub-agent slot of a run stage.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ResearchSlot {
    step: i64,
    role: String,
    task: String,
    /// The row's `work`: its extraction schema and guidance, when the answer is turned into JSON.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    work: Option<Value>,
}

/// The deep research run's checkpoint, stored in `work.research`.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ResearchState {
    /// `round1`, `gap` or `synthesis`.
    stage: String,
    /// Gap round index (0, 1).
    #[serde(default)]
    round: usize,
    /// Accumulated round answers.
    #[serde(default)]
    findings: Vec<String>,
    /// Parsed `unanswered` aspects from the findings JSON, when readable.
    #[serde(default)]
    open_questions: Vec<String>,
    /// Next step number to assign to a slot.
    #[serde(default)]
    next_step: i64,
    /// The current stage's slots, joined by step number.
    #[serde(default)]
    slots: Vec<ResearchSlot>,
    /// Whether the claim verifier has been considered (placed or skipped).
    #[serde(default)]
    verifier_placed: bool,
    /// The claim verifier slot, while it is being joined.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    verifier: Option<ResearchSlot>,
}

impl ResearchState {
    fn new() -> Self {
        Self {
            stage: "round1".to_string(),
            round: 0,
            findings: Vec::new(),
            open_questions: Vec::new(),
            next_step: 0,
            slots: Vec::new(),
            verifier_placed: false,
            verifier: None,
        }
    }

    #[expect(clippy::ref_option)]
    fn from_work(work: &Option<Value>) -> Option<Self> {
        let value = work.as_ref()?.get("research")?.clone();
        serde_json::from_value(value).ok()
    }

    fn next_step(&mut self) -> i64 {
        let step = self.next_step;
        self.next_step += 1;
        step
    }
}

/// What one engine tick produced.
enum Outcome {
    Pending,
    Done(String),
    Failed(String),
    Stopped,
}

/// What a slot join produced.
enum SlotOutcome {
    Pending,
    Done(String),
    Failed,
    Stopped,
}

/// One quick-analyze slot's prompt and the extraction its answer goes through.
struct QuickSlot {
    role: &'static str,
    task: String,
    work: Value,
}

/// Run the run conversation's code body.
#[expect(clippy::similar_names)]
pub(crate) async fn run(conv: &Conversation) {
    let mut quick: Option<Vec<QuickSlot>> = None;
    loop {
        let conn = &crate::session::store().conn;
        let Ok(Some(row)) = agent_messages::top_level_row(conn, &conv.id).await else {
            return;
        };
        // Pause: a deep research run waits unless its caller role is manager; an analyze round
        // never stops.
        let pause = agent_messages::pause_blocks(conv).await;
        match agent_messages::code_step(conv, &row, pause).await {
            agent_messages::CodeStep::Proceed => {}
            // The stop path already stopped the run's children and placed its cleanup.
            agent_messages::CodeStep::Stopped | agent_messages::CodeStep::Exit => return,
            // The row was stopped or settled concurrently — re-read it instead of placing slots
            // from a stale row.
            agent_messages::CodeStep::ReRead => continue,
        }
        let analysis = agent_messages::work_analysis(&row.work).unwrap_or("quick");
        let outcome = if analysis == "deep" {
            run_deep(conv, &row).await
        } else {
            // Build the quick slots once per engine run: the 500 ms poll ticks reuse them.
            let slots = quick.get_or_insert_with(|| quick_slots(&row.text));
            run_quick(conv, &row, slots).await
        };
        let outcome = match outcome {
            Ok(outcome) => outcome,
            Err(e) => {
                // A DB error leaves the row `running` for the sweep to retry instead of failing
                // the run permanently.
                tracing::warn!(
                    row = row.id,
                    error = %e,
                    "Run engine: could not read or place the run's slots or save its checkpoint"
                );
                return;
            }
        };
        match outcome {
            Outcome::Pending => {
                if !crate::shutdown::sleep_or_shutdown_or_drain(Duration::from_millis(500)).await {
                    // A forced cut leaves the row `running` for the sweep; a graceful drain
                    // requeues it without spending an attempt.
                    agent_messages::code_handover(&conv.id, row.id, false).await;
                    return;
                }
            }
            Outcome::Done(answer) => {
                finish_run(&row, Status::Done, Some(&answer), None).await;
                return;
            }
            Outcome::Failed(reason) => {
                finish_run(&row, Status::Failed, None, Some(&reason)).await;
                return;
            }
            Outcome::Stopped => {
                finish_run(&row, Status::Stopped, None, Some("the run was stopped")).await;
                return;
            }
        }
    }
}

/// Complete the run row; a failure is logged and leaves the row for the sweep.
async fn finish_run(
    row: &AgentMessage,
    status: Status,
    answer: Option<&str>,
    reason: Option<&str>,
) {
    if let Err(e) = agent_messages::finish_run_row(row, status, answer, reason).await {
        tracing::warn!(
            row = row.id,
            status = status.as_str(),
            error = %e,
            "Run engine: could not settle the run row"
        );
    }
}

/// The quick-analyze slots: the run text plus a dealt analysis angle. The verdict is extracted
/// from the answer after the round by the slot's schema.
fn quick_slots(text: &str) -> Vec<QuickSlot> {
    let angles = crate::prompt::load_prompt_sections("analyze/angles.md");
    let count = QUICK_SLOTS.min(angles.len().max(1));
    let work = extraction_work(
        &crate::pipeline::analysis::schema(),
        "extraction/analyst.md",
        false,
    );
    (0..count)
        .map(|k| {
            let assigned = crate::prompt::deal_sections(&angles, count, k);
            let task = if assigned.is_empty() {
                text.to_string()
            } else {
                format!("{text}\n\n{assigned}")
            };
            QuickSlot {
                role: "analyst",
                task,
                work: work.clone(),
            }
        })
        .collect()
}

/// The `work` of a slot row whose answer is turned into JSON after the round: the shape, the
/// instruction of what the answer means, and whether a failed extraction keeps the raw answer.
fn extraction_work(schema: &Value, guidance: &str, fail_open: bool) -> Value {
    let mut work = json!({
        "schema": schema,
        "guidance": crate::prompt::load_prompt(guidance),
    });
    if fail_open {
        work["fail_open"] = Value::Bool(true);
    }
    work
}

/// Run one tick of a quick analyze round.
async fn run_quick(
    conv: &Conversation,
    row: &AgentMessage,
    slots: &[QuickSlot],
) -> anyhow::Result<Outcome> {
    let mut answers = Vec::new();
    let mut pending = false;
    for (idx, slot) in slots.iter().enumerate() {
        let step = i64::try_from(idx).unwrap_or(0);
        match join_slot(row, conv, step, slot.role, &slot.task, Some(&slot.work)).await? {
            SlotOutcome::Done(answer) => answers.push(answer),
            SlotOutcome::Pending => pending = true,
            SlotOutcome::Stopped => return Ok(Outcome::Stopped),
            SlotOutcome::Failed => {
                return Ok(Outcome::Failed(format!(
                    "analyst slot {} failed after {MAX_SLOT_ROWS} attempts",
                    idx + 1
                )));
            }
        }
    }
    if pending {
        return Ok(Outcome::Pending);
    }
    let verdicts: Vec<AnalysisVerdict> = answers
        .iter()
        .filter_map(|answer| parse_fenced_json::<AnalysisVerdict>(answer).ok())
        .collect();
    let blockers: Vec<AnalysisIssue> = verdicts
        .iter()
        .flat_map(|verdict| verdict.issues_detected.iter())
        .filter(|issue| issue.grade == IssueGrade::Blocker)
        .take(MAX_VERIFIERS)
        .cloned()
        .collect();
    let work = extraction_work(
        &blocker_verification_schema(),
        "extraction/blocker_verification.md",
        true,
    );
    let mut notes = Vec::new();
    let mut pending = false;
    for (k, blocker) in blockers.iter().enumerate() {
        let step = i64::try_from(QUICK_SLOTS + k).unwrap_or(0);
        let task = blocker_verification_task(blocker);
        match join_slot(row, conv, step, "analyst", &task, Some(&work)).await? {
            SlotOutcome::Done(answer) => {
                if let Ok(verdict) = parse_fenced_json::<BlockerVerificationVerdict>(&answer) {
                    notes.extend(
                        verdict
                            .verdicts
                            .iter()
                            .map(|item| blocker_note(blocker, item)),
                    );
                }
            }
            SlotOutcome::Pending => pending = true,
            SlotOutcome::Stopped => return Ok(Outcome::Stopped),
            SlotOutcome::Failed => {
                // Fail open: drop the verification, keep the analysis.
                tracing::warn!(
                    row = row.id,
                    blocker = %blocker.text,
                    "Run engine: blocker verifier failed; dropping its verification"
                );
            }
        }
    }
    if pending {
        return Ok(Outcome::Pending);
    }
    Ok(Outcome::Done(consolidate_quick(&verdicts, &notes)))
}

/// The consolidated quick-analysis report: graded issue bullets plus verification notes.
fn consolidate_quick(verdicts: &[AnalysisVerdict], notes: &[String]) -> String {
    let mut out = crate::pipeline::analysis::comment(verdicts);
    if !notes.is_empty() {
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str("Blocker verification:\n");
        out.push_str(&notes.join("\n"));
    }
    if out.trim().is_empty() {
        out = "No issues found.".to_string();
    }
    out
}

fn blocker_note(blocker: &AnalysisIssue, item: &BlockerVerificationItem) -> String {
    format!(
        "- [{} / {}] {} — {} — {}",
        item.kind.as_str(),
        item.severity.as_str(),
        blocker.text.trim(),
        item.impact.trim(),
        item.reasoning.trim()
    )
}

fn blocker_verification_task(blocker: &AnalysisIssue) -> String {
    let blockers = format!("0. {}", blocker.text.trim());
    let template = crate::prompt::load_prompt("analyze/blocker_verification.md");
    crate::prompt::substitute(&template, &[("{{blockers}}", &blockers)])
}

fn blocker_verification_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "verdicts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "index": { "type": "integer" },
                        "kind": {
                            "type": "string",
                            "enum": ["main_path_blocker", "risk_edge_case"]
                        },
                        "severity": {
                            "type": "string",
                            "enum": ["low", "medium", "high", "critical"]
                        },
                        "impact": { "type": "string" },
                        "reasoning": { "type": "string" }
                    },
                    "required": ["index", "kind", "severity", "impact", "reasoning"]
                }
            }
        },
        "required": ["verdicts"]
    })
}

/// The findings a research round's answer is turned into: the claims the synthesis and the open
/// questions read, and what the round could not answer.
fn findings_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "claims": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "claim": { "type": "string" },
                        "source": { "type": "string" },
                        "confidence": { "type": "string", "enum": ["low", "medium", "high"] },
                        "contradictions": { "type": "array", "items": { "type": "string" } }
                    },
                    "required": ["claim", "source", "confidence", "contradictions"],
                    "additionalProperties": false
                }
            },
            "unanswered": { "type": "array", "items": { "type": "string" } }
        },
        "required": ["claims", "unanswered"],
        "additionalProperties": false
    })
}

/// The findings extraction of a research round slot: the answer becomes the findings JSON, and a
/// failed extraction keeps the raw answer.
fn findings_work() -> Value {
    extraction_work(&findings_schema(), "extraction/findings.md", true)
}
fn verification_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "verdict": {
                "type": "string",
                "enum": ["supported", "contradicted", "unresolved"]
            },
            "evidence": { "type": "string" }
        },
        "required": ["verdict", "evidence"]
    })
}

/// Join one slot: place its first row, wait, retry a failed row up to three rows, or settle its
/// answer. A DB error propagates so the sweep retries the run instead of failing it permanently.
/// A paused workspace starts no new slot row or retry.
async fn join_slot(
    row: &AgentMessage,
    run_conv: &Conversation,
    step: i64,
    role: &str,
    task: &str,
    work: Option<&Value>,
) -> anyhow::Result<SlotOutcome> {
    if agent_messages::pause_blocks(run_conv).await {
        return Ok(SlotOutcome::Pending);
    }
    let conn = &crate::session::store().conn;
    let rows = agent_messages::slot_rows(conn, row.id, step)
        .await
        .with_context(|| format!("read slot {step} rows"))?;
    let Some(last) = rows.first() else {
        place_slot(row, run_conv, step, role, task, work, None).await?;
        return Ok(SlotOutcome::Pending);
    };
    match last.status {
        Status::Done => Ok(SlotOutcome::Done(last.answer.clone().unwrap_or_default())),
        Status::Stopped => Ok(SlotOutcome::Stopped),
        Status::Queued | Status::Running => Ok(SlotOutcome::Pending),
        Status::Failed => {
            // A provider-class failure (the verdict extraction call could not be served): the same
            // row is retried instead of burning a slot row, counted in its `retry_count`.
            if agent_messages::row_transient(last)
                && agent_messages::requeue_failed_row(last.id)
                    .await
                    .with_context(|| format!("retry failed slot {step}"))?
            {
                agent_messages::wake(&last.addressee);
                return Ok(SlotOutcome::Pending);
            }
            if rows.len() >= MAX_SLOT_ROWS {
                Ok(SlotOutcome::Failed)
            } else {
                place_slot(row, run_conv, step, role, task, work, Some(last)).await?;
                Ok(SlotOutcome::Pending)
            }
        }
    }
}

/// Place one slot row into a `run-agent` conversation (a retry reuses the same conversation).
async fn place_slot(
    row: &AgentMessage,
    run_conv: &Conversation,
    step: i64,
    role: &str,
    task: &str,
    work: Option<&Value>,
    previous: Option<&AgentMessage>,
) -> anyhow::Result<()> {
    let workspace = if run_conv.workspace.is_empty() {
        row.workspace.clone()
    } else {
        run_conv.workspace.clone()
    };
    let conn = &crate::session::store().conn;
    let previous_conv = previous.map(|prev| prev.addressee.clone());
    let role = role.to_string();
    let task = task.to_string();
    let work = work.cloned();
    let run_conv_id = run_conv.id.clone();
    let account = run_conv.account.clone();
    let channel = row.channel.clone();
    let row_id = row.id;
    // One transaction: the slot conversation and its first row are created together, so a failed
    // insert cannot leave an empty `run-agent` conversation behind.
    let addressee = crate::db::write_tx(conn, move |tx| {
        let workspace = workspace.clone();
        let previous_conv = previous_conv.clone();
        let role = role.clone();
        let task = task.clone();
        let work = work.clone();
        let run_conv_id = run_conv_id.clone();
        let account = account.clone();
        let channel = channel.clone();
        Box::pin(async move {
            let addressee = match &previous_conv {
                Some(id) => id.clone(),
                None => {
                    conversations::create_tx(
                        tx,
                        &NewConversation::new(Kind::RunAgent)
                            .role(role.as_str())
                            .workspace(workspace.as_str())
                            .account(account.as_str()),
                    )
                    .await?
                    .id
                }
            };
            let message = NewMessage::new(addressee.clone(), run_conv_id.clone(), task.clone())
                .parent(Some(row_id))
                .step(Some(step))
                .request(true)
                .workspace(workspace.clone())
                .channel(channel.clone())
                .work(work.clone());
            agent_messages::insert_tx(tx, &message).await?;
            Ok::<String, anyhow::Error>(addressee)
        })
    })
    .await
    .context("place a run-agent row")?;
    agent_messages::wake(&addressee);
    Ok(())
}

/// Run one tick of a deep research run, checkpointing in `work.research`.
async fn run_deep(conv: &Conversation, row: &AgentMessage) -> anyhow::Result<Outcome> {
    let default_exec_dir = crate::run_folders::run_root_path(&row.addressee);
    let exec_dir =
        agent_messages::work_exec_dir(&row.work).map_or(default_exec_dir, std::path::PathBuf::from);
    let exec_dir = exec_dir.display().to_string();
    if let Err(e) = tokio::fs::create_dir_all(&exec_dir).await {
        tracing::warn!(
            row = row.id,
            dir = %exec_dir,
            error = %e,
            "Run engine: could not create the run folder"
        );
    }
    let mut state = ResearchState::from_work(&row.work).unwrap_or_else(ResearchState::new);
    match state.stage.as_str() {
        "round1" => deep_round1(conv, row, &exec_dir, &mut state).await,
        "gap" => deep_gap(conv, row, &exec_dir, &mut state).await,
        _ => deep_synthesis(conv, row, &mut state).await,
    }
}

/// Round 1: two independent research slots (an analyst and a worker) answer the question.
async fn deep_round1(
    conv: &Conversation,
    row: &AgentMessage,
    exec_dir: &str,
    state: &mut ResearchState,
) -> anyhow::Result<Outcome> {
    if state.slots.is_empty() {
        let template = crate::prompt::load_prompt("research/round1.md");
        let task = crate::prompt::substitute(
            &template,
            &[
                ("{{question}}", row.text.as_str()),
                ("{{sub_question}}", row.text.as_str()),
                ("{{evidence_needed}}", "primary sources and concrete facts"),
                ("{{query_ledger}}", "none"),
                ("{{run_root}}", exec_dir),
            ],
        );
        let work = findings_work();
        for role in ["analyst", "worker"] {
            let step = state.next_step();
            state.slots.push(ResearchSlot {
                step,
                role: role.to_string(),
                task: task.clone(),
                work: Some(work.clone()),
            });
        }
        save_research(row.id, row.work.as_ref(), state).await?;
    }
    let mut answers = Vec::new();
    let mut pending = false;
    for slot in &state.slots {
        match join_slot(
            row,
            conv,
            slot.step,
            &slot.role,
            &slot.task,
            slot.work.as_ref(),
        )
        .await?
        {
            SlotOutcome::Done(answer) => answers.push(answer),
            SlotOutcome::Pending => pending = true,
            SlotOutcome::Stopped => return Ok(Outcome::Stopped),
            SlotOutcome::Failed => {
                // Fail open: a research round slot failing three rows does not fail the run.
                tracing::warn!(
                    row = row.id,
                    step = slot.step,
                    "Run engine: research slot failed; continuing without it"
                );
            }
        }
    }
    if pending {
        return Ok(Outcome::Pending);
    }
    state.findings.extend(answers);
    update_open_questions(state);
    state.stage = "gap".to_string();
    state.round = 0;
    state.slots.clear();
    save_research(row.id, row.work.as_ref(), state).await?;
    Ok(Outcome::Pending)
}

/// Gap rounds (0, 1) plus the one-shot claim verifier placed after round 1.
#[expect(clippy::too_many_lines)]
async fn deep_gap(
    conv: &Conversation,
    row: &AgentMessage,
    exec_dir: &str,
    state: &mut ResearchState,
) -> anyhow::Result<Outcome> {
    if !state.verifier_placed {
        state.verifier_placed = true;
        if let Some(claim) = first_claim(&state.findings) {
            let task = verify_task(&claim);
            let step = state.next_step();
            state.verifier = Some(ResearchSlot {
                step,
                role: "analyst".to_string(),
                task,
                work: Some(extraction_work(
                    &verification_schema(),
                    "extraction/verify.md",
                    true,
                )),
            });
        }
        save_research(row.id, row.work.as_ref(), state).await?;
    }
    if let Some(verifier) = state.verifier.clone() {
        match join_slot(
            row,
            conv,
            verifier.step,
            &verifier.role,
            &verifier.task,
            verifier.work.as_ref(),
        )
        .await?
        {
            SlotOutcome::Done(answer) => {
                let evidence = match parse_fenced_json::<VerificationVerdict>(&answer) {
                    Ok(verdict) => format!(
                        "Claim verification ({}): {}",
                        verdict.verdict.trim(),
                        verdict.evidence.trim()
                    ),
                    Err(_) => format!("Claim verification: {}", answer.trim()),
                };
                state.findings.push(evidence);
                state.verifier = None;
                save_research(row.id, row.work.as_ref(), state).await?;
            }
            SlotOutcome::Pending => return Ok(Outcome::Pending),
            SlotOutcome::Stopped => return Ok(Outcome::Stopped),
            SlotOutcome::Failed => {
                // Fail open: drop the verification, keep the analysis.
                tracing::warn!(
                    row = row.id,
                    "Run engine: claim verifier failed; dropping it"
                );
                state.verifier = None;
                save_research(row.id, row.work.as_ref(), state).await?;
            }
        }
    }
    if state.round >= MAX_GAP_ROUNDS {
        state.stage = "synthesis".to_string();
        state.slots.clear();
        save_research(row.id, row.work.as_ref(), state).await?;
        return Ok(Outcome::Pending);
    }
    if state.slots.is_empty() {
        let mut gaps: Vec<String> = state
            .open_questions
            .iter()
            .map(|question| format!("- {}", question.trim()))
            .collect();
        gaps.push("- find new evidence the earlier rounds missed".to_string());
        let gaps = gaps.join("\n");
        let template = crate::prompt::load_prompt("research/gap.md");
        let task = crate::prompt::substitute(
            &template,
            &[
                ("{{question}}", row.text.as_str()),
                ("{{gaps}}", &gaps),
                ("{{query_ledger}}", "none"),
                ("{{run_root}}", exec_dir),
            ],
        );
        let step = state.next_step();
        state.slots.push(ResearchSlot {
            step,
            role: "analyst".to_string(),
            task,
            work: Some(findings_work()),
        });
        save_research(row.id, row.work.as_ref(), state).await?;
    }
    let Some(slot) = state.slots.first().cloned() else {
        return Ok(Outcome::Pending);
    };
    match join_slot(
        row,
        conv,
        slot.step,
        &slot.role,
        &slot.task,
        slot.work.as_ref(),
    )
    .await?
    {
        SlotOutcome::Done(answer) => {
            state.findings.push(answer);
            update_open_questions(state);
            state.round += 1;
            state.slots.clear();
            if state.round >= MAX_GAP_ROUNDS {
                state.stage = "synthesis".to_string();
            }
            save_research(row.id, row.work.as_ref(), state).await?;
            Ok(Outcome::Pending)
        }
        SlotOutcome::Pending => Ok(Outcome::Pending),
        SlotOutcome::Stopped => Ok(Outcome::Stopped),
        SlotOutcome::Failed => {
            // Fail open: a failed gap round skips to synthesis.
            tracing::warn!(
                row = row.id,
                "Run engine: gap round failed; skipping to synthesis"
            );
            state.stage = "synthesis".to_string();
            state.slots.clear();
            save_research(row.id, row.work.as_ref(), state).await?;
            Ok(Outcome::Pending)
        }
    }
}

/// Synthesis: one analyst slot writes the final answer from the accumulated evidence.
async fn deep_synthesis(
    conv: &Conversation,
    row: &AgentMessage,
    state: &mut ResearchState,
) -> anyhow::Result<Outcome> {
    if state.slots.is_empty() {
        let evidence = state.findings.join("\n\n---\n\n");
        let open_questions = if state.open_questions.is_empty() {
            "none".to_string()
        } else {
            state
                .open_questions
                .iter()
                .map(|question| format!("- {}", question.trim()))
                .collect::<Vec<_>>()
                .join("\n")
        };
        let min = SYNTHESIS_MIN_CHARS.to_string();
        let max = SYNTHESIS_MAX_CHARS.to_string();
        let template = crate::prompt::load_prompt("research/synthesize.md");
        let task = crate::prompt::substitute(
            &template,
            &[
                ("{{question}}", row.text.as_str()),
                ("{{evidence}}", &evidence),
                ("{{open_questions}}", &open_questions),
                ("{{min}}", &min),
                ("{{max}}", &max),
            ],
        );
        let step = state.next_step();
        state.slots.push(ResearchSlot {
            step,
            role: "analyst".to_string(),
            task,
            work: None,
        });
        save_research(row.id, row.work.as_ref(), state).await?;
    }
    let Some(slot) = state.slots.first().cloned() else {
        return Ok(Outcome::Pending);
    };
    match join_slot(
        row,
        conv,
        slot.step,
        &slot.role,
        &slot.task,
        slot.work.as_ref(),
    )
    .await?
    {
        SlotOutcome::Done(answer) => Ok(Outcome::Done(with_open_questions(
            &answer,
            &state.open_questions,
        ))),
        SlotOutcome::Pending => Ok(Outcome::Pending),
        SlotOutcome::Stopped => Ok(Outcome::Stopped),
        SlotOutcome::Failed => {
            // Fail open: the accumulated findings become the answer.
            let answer = state.findings.join("\n\n---\n\n");
            Ok(Outcome::Done(with_open_questions(
                &answer,
                &state.open_questions,
            )))
        }
    }
}

/// Append the run's open questions to its answer.
fn with_open_questions(answer: &str, open: &[String]) -> String {
    let answer = answer.trim_end();
    if open.is_empty() {
        return answer.to_string();
    }
    let mut out = answer.to_string();
    out.push_str("\n\n### Questions This Run Could Not Settle\n\n");
    for question in open {
        out.push_str("- ");
        out.push_str(question.trim());
        out.push('\n');
    }
    out.trim_end().to_string()
}

/// Merge a research checkpoint into a row's `work` JSON (preserving sibling keys).
fn research_work(base: Option<&Value>, state: &ResearchState) -> anyhow::Result<Value> {
    let mut work = base.cloned().unwrap_or_else(|| json!({}));
    if let Some(object) = work.as_object_mut() {
        object.insert(
            "research".to_string(),
            serde_json::to_value(state).context("serialize the research checkpoint")?,
        );
    }
    Ok(work)
}

/// Persist the deep research checkpoint in `work.research` in one transaction.
async fn save_research(
    row_id: i64,
    base: Option<&Value>,
    state: &ResearchState,
) -> anyhow::Result<()> {
    let conn = &crate::session::store().conn;
    let work = research_work(base, state)?;
    let serialized = serde_json::to_string(&work).context("serialize the research work")?;
    crate::db::write_tx(conn, move |tx| {
        let serialized = serialized.clone();
        Box::pin(async move {
            tx.execute(
                "UPDATE messages SET work = ?1, updated_at = ?2 WHERE id = ?3",
                params![serialized.as_str(), crate::db::now().as_str(), row_id],
            )
            .await?;
            crate::agent_messages::touch_addressee_tx(tx, row_id).await?;
            Ok::<(), anyhow::Error>(())
        })
    })
    .await
    .context("save the research checkpoint")?;
    Ok(())
}

#[derive(Debug, Deserialize)]
struct FindingsDoc {
    #[serde(default)]
    claims: Vec<FindingClaim>,
    #[serde(default)]
    unanswered: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct FindingClaim {
    #[serde(default)]
    claim: String,
    #[serde(default)]
    source: String,
    #[serde(default)]
    contradictions: Vec<String>,
}

/// Parse a findings answer as the structured findings JSON, tolerating prose around it.
fn parse_findings(answer: &str) -> Option<FindingsDoc> {
    if let Ok(doc) = parse_fenced_json::<FindingsDoc>(answer) {
        return Some(doc);
    }
    let start = answer.find('{')?;
    let end = answer.rfind('}')?;
    let slice = answer.get(start..=end)?;
    serde_json::from_str(slice)
        .ok()
        .or_else(|| try_repair_json(slice))
}

fn update_open_questions(state: &mut ResearchState) {
    let mut open = Vec::new();
    for finding in &state.findings {
        if let Some(doc) = parse_findings(finding) {
            for question in doc.unanswered {
                let question = question.trim().to_string();
                if !question.is_empty() && !open.contains(&question) {
                    open.push(question);
                }
            }
        }
    }
    state.open_questions = open;
}

fn first_claim(findings: &[String]) -> Option<FindingClaim> {
    for finding in findings {
        if let Some(doc) = parse_findings(finding)
            && let Some(claim) = doc
                .claims
                .into_iter()
                .find(|claim| !claim.claim.trim().is_empty())
        {
            return Some(claim);
        }
    }
    None
}

fn verify_task(claim: &FindingClaim) -> String {
    let sources = if claim.source.trim().is_empty() {
        "none".to_string()
    } else {
        claim.source.trim().to_string()
    };
    let contradictions = if claim.contradictions.is_empty() {
        "none".to_string()
    } else {
        claim.contradictions.join("; ")
    };
    let template = crate::prompt::load_prompt("analyze/verify.md");
    crate::prompt::substitute(
        &template,
        &[
            ("{{claim}}", claim.claim.trim()),
            ("{{sources}}", &sources),
            ("{{contradictions}}", &contradictions),
        ],
    )
}

/// The work JSON a run row carries when a producer places it. Only deep research has a run
/// folder; quick analyze never creates one.
#[must_use]
pub(crate) fn run_work(analysis: &str, exec_dir: Option<&str>) -> Value {
    let mut work = json!({ "analysis": analysis });
    if analysis == "deep"
        && let Some(dir) = exec_dir
    {
        work["exec_dir"] = Value::String(dir.to_string());
    }
    work
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_work_sets_analysis_and_only_deep_has_exec_dir() {
        let quick = run_work("quick", Some("/tmp/run"));
        assert_eq!(quick["analysis"], "quick");
        assert!(quick.get("exec_dir").is_none());

        let deep = run_work("deep", Some("/tmp/run"));
        assert_eq!(deep["analysis"], "deep");
        assert_eq!(deep["exec_dir"], "/tmp/run");

        assert!(run_work("deep", None).get("exec_dir").is_none());
    }

    #[test]
    fn research_state_round_trips_through_work_json_preserving_siblings() {
        let mut state = ResearchState::new();
        state.stage = "gap".to_string();
        state.round = 1;
        state.findings.push("a finding".to_string());
        state.open_questions.push("what is missing?".to_string());
        let step = state.next_step();
        state.slots.push(ResearchSlot {
            step,
            role: "analyst".to_string(),
            task: "research the gap".to_string(),
            work: Some(json!({ "type": "object" })),
        });
        let base = json!({ "analysis": "deep", "exec_dir": "/tmp/run" });
        let work = research_work(Some(&base), &state).unwrap();
        assert_eq!(work["analysis"], "deep");
        assert_eq!(work["exec_dir"], "/tmp/run");

        let restored = ResearchState::from_work(&Some(work)).unwrap();
        assert_eq!(restored.stage, "gap");
        assert_eq!(restored.round, 1);
        assert_eq!(restored.findings, vec!["a finding"]);
        assert_eq!(restored.open_questions, vec!["what is missing?"]);
        assert_eq!(restored.slots.len(), 1);
        assert_eq!(restored.slots[0].step, 0);
        assert_eq!(restored.slots[0].role, "analyst");
        assert_eq!(restored.next_step, 1);
    }

    #[test]
    fn parse_findings_reads_claims_and_unanswered_from_fenced_and_prose_answers() {
        let fenced = "Here are the findings:\n```json\n{\
            \"claims\": [{\"claim\": \"X holds\", \"source\": \"doc\", \"contradictions\": [\"Y\"]}],\
            \"unanswered\": [\"Z?\"]\
        }\n```";
        let doc = parse_findings(fenced).unwrap();
        assert_eq!(doc.claims.len(), 1);
        assert_eq!(doc.claims[0].claim, "X holds");
        assert_eq!(doc.claims[0].source, "doc");
        assert_eq!(doc.claims[0].contradictions, vec!["Y"]);
        assert_eq!(doc.unanswered, vec!["Z?"]);

        let prose = "prose before {\"unanswered\": [\"Q?\"]} prose after";
        let doc = parse_findings(prose).unwrap();
        assert!(doc.claims.is_empty());
        assert_eq!(doc.unanswered, vec!["Q?"]);

        assert!(parse_findings("no json at all").is_none());
    }

    #[test]
    fn update_open_questions_merges_unanswered_across_findings_without_duplicates() {
        let mut state = ResearchState::new();
        state
            .findings
            .push("```json\n{\"unanswered\": [\"first?\", \"second?\"]}\n```".to_string());
        state
            .findings
            .push("```json\n{\"unanswered\": [\"second?\", \" third? \"]}\n```".to_string());
        state.findings.push("plain prose".to_string());

        update_open_questions(&mut state);

        assert_eq!(state.open_questions, vec!["first?", "second?", "third?"]);
    }

    #[test]
    fn with_open_questions_appends_the_section_only_when_questions_exist() {
        assert_eq!(with_open_questions("Answer.\n", &[]), "Answer.");
        assert_eq!(
            with_open_questions("Answer.", &["What about X?".to_string()]),
            "Answer.\n\n### Questions This Run Could Not Settle\n\n- What about X?"
        );
    }

    #[test]
    fn consolidate_quick_renders_bullets_then_verification_notes() {
        let verdicts = vec![AnalysisVerdict {
            issues_detected: vec![
                AnalysisIssue {
                    text: "missing test".to_string(),
                    grade: IssueGrade::Major,
                },
                AnalysisIssue {
                    text: "broken path".to_string(),
                    grade: IssueGrade::Blocker,
                },
            ],
        }];
        let notes =
            vec!["- [main_path_blocker / high] broken path — loses data — verified".to_string()];

        let report = consolidate_quick(&verdicts, &notes);

        assert_eq!(
            report,
            "- [major] missing test\n\
             - [blocker] broken path\n\n\
             Blocker verification:\n\
             - [main_path_blocker / high] broken path — loses data — verified"
        );
        assert_eq!(consolidate_quick(&[], &[]), "No issues found.");
        assert_eq!(
            consolidate_quick(&[], &["- note".to_string()]),
            "Blocker verification:\n- note"
        );
    }

    #[test]
    fn quick_slots_use_the_shared_analysis_schema_and_deal_the_angles() {
        let slots = quick_slots("Analyze the ticket");

        assert_eq!(slots.len(), QUICK_SLOTS);
        let shared = crate::pipeline::analysis::schema();
        for slot in &slots {
            assert_eq!(slot.role, "analyst");
            assert_eq!(slot.work["schema"], shared);
            assert!(
                slot.work["guidance"]
                    .as_str()
                    .is_some_and(|text| text.contains("verdict")),
                "the analyst extraction instruction travels with the slot"
            );
            assert!(slot.task.starts_with("Analyze the ticket\n\n"));
        }
        assert_ne!(slots[0].task, slots[1].task);
    }

    #[test]
    fn verify_and_blocker_tasks_render_their_inputs() {
        let claim = FindingClaim {
            claim: "X holds".to_string(),
            source: "doc".to_string(),
            contradictions: vec!["Y".to_string(), "Z".to_string()],
        };
        let task = verify_task(&claim);
        assert!(task.contains("X holds"));
        assert!(task.contains("doc"));
        assert!(task.contains("Y; Z"));

        let blocker = AnalysisIssue {
            text: "broken path".to_string(),
            grade: IssueGrade::Blocker,
        };
        let task = blocker_verification_task(&blocker);
        assert!(task.contains("0. broken path"));
    }
}
