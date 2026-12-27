//! The run engine: a `run` conversation's code body (a quick analyze round or a deep research run).
//!
//! A run is one top-level row (`work.analysis` = `quick` / `deep`) whose sub-agents are child rows
//! (`parent` = the run row, `step` = the sub-agent index, `sender` = the run conversation) placed
//! into `run-agent` conversations. The engine places the slots, joins their outcomes, retries a
//! failed slot up to three rows, and completes the run row with the consolidated report. A research
//! cleanup row is placed in the same transaction as the run's completion.

use std::fmt::Write as _;
use std::time::Duration;

use anyhow::Context as _;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::VerificationVerdict;
use crate::agent_messages::{self, AgentMessage, MAX_SLOT_ROWS, NewMessage, Status};
use crate::conversations::{self, Conversation, Kind, NewConversation};
use crate::db::params;
use crate::util::json::{parse_fenced_json, try_repair_json};

/// How many analyst slots a quick analyze round places.
const QUICK_SLOTS: usize = 2;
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

/// Run the run conversation's code body.
#[expect(clippy::similar_names)]
pub(crate) async fn run(conv: &Conversation) {
    let mut quick: Option<Vec<String>> = None;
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

/// The quick-analyze slots: the question and one dealt analysis angle, answered directly. The run
/// consolidates the analysts' own answers itself; no extraction schema is attached.
fn quick_slots(text: &str) -> Vec<String> {
    let angles = crate::prompt::load_prompt_sections("analyze/angles.md");
    let count = QUICK_SLOTS.min(angles.len().max(1));
    let template = crate::prompt::load_prompt("analyze/quick.md");
    let count_str = count.to_string();
    let base = crate::prompt::substitute(
        &template,
        &[("{{question}}", text), ("{{count}}", &count_str)],
    );
    (0..count)
        .map(|k| {
            let assigned = crate::prompt::deal_sections(&angles, count, k);
            if assigned.is_empty() {
                base.clone()
            } else {
                format!("{base}\n\n{assigned}")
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
    slots: &[String],
) -> anyhow::Result<Outcome> {
    let mut answers = Vec::new();
    let mut pending = false;
    for (idx, task) in slots.iter().enumerate() {
        let step = i64::try_from(idx).unwrap_or(0);
        match join_slot(row, conv, step, "analyst", task, None).await? {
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
    let report = consolidate_quick(&answers);
    if report.is_empty() {
        return Ok(Outcome::Failed(
            "the analysts returned no answer".to_string(),
        ));
    }
    Ok(Outcome::Done(report))
}

/// One analyst's quick answer, split into its direct answer, key points and disagreement note.
#[derive(Debug, Default)]
struct QuickReport {
    answer: String,
    points: Vec<String>,
    disagreement: String,
}

/// The section a line of a quick analyst's answer belongs to.
#[derive(Clone, Copy)]
enum QuickSection {
    Answer,
    Points,
    Disagreement,
}

/// Parse one quick analyst's answer; prose without the labels keeps its first line as the direct
/// answer and its remaining lines as key points.
fn parse_quick_answer(answer: &str) -> QuickReport {
    let mut report = QuickReport::default();
    let mut section = None;
    for line in answer.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        // A bulleted line is a list item, never a section heading.
        if !is_bullet(line)
            && let Some((next, rest)) = quick_label(line)
        {
            section = Some(next);
            match next {
                QuickSection::Answer => report.answer = rest.to_string(),
                QuickSection::Points => push_point(&mut report.points, rest),
                QuickSection::Disagreement => report.disagreement = rest.to_string(),
            }
            continue;
        }
        match section {
            Some(QuickSection::Answer) => push_space(&mut report.answer, line),
            Some(QuickSection::Points) => push_point(&mut report.points, line),
            Some(QuickSection::Disagreement) => push_space(&mut report.disagreement, line),
            None => {
                if report.answer.is_empty() {
                    report.answer = line.to_string();
                } else {
                    push_point(&mut report.points, line);
                }
            }
        }
    }
    if report.answer.is_empty() && !report.points.is_empty() {
        report.answer = report.points.remove(0);
    }
    report
}

fn is_bullet(line: &str) -> bool {
    ['-', '+', '*', '•'].iter().any(|mark| {
        line.strip_prefix(*mark)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with(char::is_whitespace))
    })
}

/// The section and text after `label:` on a line, tolerating markdown heading/emphasis decoration;
/// a bare heading (`## Answer`) matches with an empty rest.
fn quick_label(line: &str) -> Option<(QuickSection, &str)> {
    let cleaned = line.trim_start_matches(|c: char| matches!(c, '#' | '*') || c.is_whitespace());
    let (head, rest) = match cleaned.split_once(':') {
        Some((head, rest)) => (head, rest.trim_matches('*').trim()),
        None => (cleaned, ""),
    };
    let label = head.trim().trim_matches('*');
    let section = if label.eq_ignore_ascii_case("answer") {
        QuickSection::Answer
    } else if label.eq_ignore_ascii_case("key points") {
        QuickSection::Points
    } else if label.eq_ignore_ascii_case("disagreement") {
        QuickSection::Disagreement
    } else {
        return None;
    };
    Some((section, rest))
}

fn push_point(points: &mut Vec<String>, text: &str) {
    let point = text
        .trim_start_matches(|c: char| matches!(c, '-' | '*' | '+' | '•') || c.is_whitespace())
        .trim();
    if !point.is_empty() {
        points.push(point.to_string());
    }
}

fn push_space(target: &mut String, line: &str) {
    if !target.is_empty() {
        target.push(' ');
    }
    target.push_str(line);
}

/// The consolidated quick-analysis answer, built deterministically from the analysts' own answers:
/// the direct answer first, then their key points, and any disagreement between them.
fn consolidate_quick(answers: &[String]) -> String {
    let reports: Vec<(usize, QuickReport)> = answers
        .iter()
        .enumerate()
        .map(|(idx, answer)| (idx, parse_quick_answer(answer)))
        .filter(|(_, report)| !report.answer.is_empty() || !report.points.is_empty())
        .collect();
    if reports.is_empty() {
        return String::new();
    }

    let mut sections: Vec<String> = Vec::new();
    let mut distinct: Vec<&str> = Vec::new();
    for (_, report) in &reports {
        if !report.answer.is_empty()
            && !distinct
                .iter()
                .any(|seen| normalize_quick_text(seen) == normalize_quick_text(&report.answer))
        {
            distinct.push(&report.answer);
        }
    }
    match distinct.as_slice() {
        [] => {}
        [answer] => sections.push(answer.trim().to_string()),
        _ => {
            let mut block = String::from("Analyst answers:");
            for (idx, report) in &reports {
                if !report.answer.is_empty() {
                    let _ = write!(block, "\n- Analyst {}: {}", idx + 1, report.answer.trim());
                }
            }
            sections.push(block);
        }
    }

    let mut points: Vec<String> = Vec::new();
    for (_, report) in &reports {
        for point in &report.points {
            let point = point.trim();
            if !point.is_empty()
                && !points
                    .iter()
                    .any(|seen| normalize_quick_text(seen) == normalize_quick_text(point))
            {
                points.push(point.to_string());
            }
        }
    }
    if !points.is_empty() {
        let mut block = String::from("Key points:");
        for point in &points {
            let _ = write!(block, "\n- {point}");
        }
        sections.push(block);
    }

    let mut notes: Vec<(Vec<usize>, String)> = Vec::new();
    for (idx, report) in &reports {
        let note = report.disagreement.trim();
        if is_no_disagreement(note) {
            continue;
        }
        match notes
            .iter_mut()
            .find(|(_, seen)| normalize_quick_text(seen) == normalize_quick_text(note))
        {
            Some((analysts, _)) => analysts.push(idx + 1),
            None => notes.push((vec![idx + 1], note.to_string())),
        }
    }
    if !notes.is_empty() {
        let mut block = String::from("Disagreement notes:");
        for (analysts, note) in &notes {
            let who = if analysts.len() == 1 {
                "Analyst"
            } else {
                "Analysts"
            };
            let list = analysts
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            let _ = write!(block, "\n- {who} {list}: {note}");
        }
        sections.push(block);
    }

    sections.join("\n\n")
}

fn normalize_quick_text(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim_end_matches(|c: char| matches!(c, '.' | '!' | '?') || c.is_whitespace())
        .to_lowercase()
}

fn is_no_disagreement(text: &str) -> bool {
    let normalized = text
        .trim()
        .trim_matches(|c: char| {
            c.is_whitespace()
                || matches!(
                    c,
                    '"' | '\'' | '`' | '*' | '_' | '«' | '»' | '.' | '!' | '?' | ':'
                )
        })
        .to_lowercase();
    normalized.is_empty()
        || matches!(
            normalized.as_str(),
            "none" | "n/a" | "no" | "no disagreement" | "no disagreements"
        )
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
    fn consolidate_quick_leads_with_the_answer_and_key_points() {
        let answers = vec![
            "Answer: 4\nKey points:\n- 2 + 2 = 4.\n- Arithmetic is exact.\nDisagreement: none"
                .to_string(),
            "Answer: 4.\nKey points:\n- Twice two is four.\nDisagreement: none".to_string(),
        ];

        let report = consolidate_quick(&answers);

        assert_eq!(
            report,
            "4\n\nKey points:\n- 2 + 2 = 4.\n- Arithmetic is exact.\n- Twice two is four."
        );
        assert!(!report.contains("issue"));
        assert!(!report.contains("blocker"));
    }

    #[test]
    fn consolidate_quick_lists_different_answers_and_disagreement_notes() {
        let answers = vec![
            "Answer: 4\nKey points:\n- 2 + 2 = 4\nDisagreement: none".to_string(),
            "Answer: 5\nKey points:\n- arithmetic error\nDisagreement: in base 3 it differs"
                .to_string(),
        ];

        let report = consolidate_quick(&answers);

        assert!(report.starts_with("Analyst answers:"));
        assert!(report.contains("- Analyst 1: 4"));
        assert!(report.contains("- Analyst 2: 5"));
        assert!(report.contains("Key points:\n- 2 + 2 = 4\n- arithmetic error"));
        assert!(report.contains("Disagreement notes:\n- Analyst 2: in base 3 it differs"));
    }

    #[test]
    fn consolidate_quick_ignores_decorated_none_and_duplicate_notes() {
        let answers = vec![
            "Answer: 4\nKey points:\n- exact\nDisagreement: **none**".to_string(),
            "Answer: 4\nKey points:\n- exact\nDisagreement: \"none\"".to_string(),
        ];

        assert_eq!(consolidate_quick(&answers), "4\n\nKey points:\n- exact");
    }

    #[test]
    fn consolidate_quick_keeps_original_analyst_numbers() {
        let answers = vec![
            "  ".to_string(),
            "Answer: 4\nDisagreement: maybe 5".to_string(),
        ];

        assert_eq!(
            consolidate_quick(&answers),
            "4\n\nDisagreement notes:\n- Analyst 2: maybe 5"
        );
    }

    #[test]
    fn consolidate_quick_keeps_unlabelled_prose_and_fails_on_no_answers() {
        let answers = vec!["Четыре.\n2 + 2 = 4.".to_string(), "  ".to_string()];

        let report = consolidate_quick(&answers);

        assert_eq!(report, "Четыре.\n\nKey points:\n- 2 + 2 = 4.");
        assert_eq!(consolidate_quick(&[]), "");
        assert_eq!(consolidate_quick(&[String::new(), "   ".to_string()]), "");
    }

    #[test]
    fn parse_quick_answer_accepts_markdown_headings_without_a_colon() {
        let report = parse_quick_answer("## Answer\n4\n## Key points\n- exact arithmetic\n");

        assert_eq!(report.answer, "4");
        assert_eq!(report.points, vec!["exact arithmetic".to_string()]);
    }

    #[test]
    fn parse_quick_answer_does_not_let_a_bulleted_point_reset_the_answer() {
        let report = parse_quick_answer("Answer: 4\nKey points:\n- Answer: a key point\n");

        assert_eq!(report.answer, "4");
        assert_eq!(report.points, vec!["Answer: a key point".to_string()]);
    }

    #[test]
    fn quick_slots_deal_the_angles_without_an_extraction_schema() {
        let slots = quick_slots("How many is 2+2?");

        assert_eq!(slots.len(), QUICK_SLOTS);
        for task in &slots {
            assert!(task.contains("How many is 2+2?"));
            assert!(task.contains("Answer the question below directly"));
            assert!(task.contains(&format!("one of {QUICK_SLOTS} independent analysts")));
            assert!(!task.contains("{{"));
            assert!(!task.contains("readiness"));
        }
        assert_ne!(slots[0], slots[1]);
    }

    #[test]
    fn verify_task_renders_its_inputs() {
        let claim = FindingClaim {
            claim: "X holds".to_string(),
            source: "doc".to_string(),
            contradictions: vec!["Y".to_string(), "Z".to_string()],
        };
        let task = verify_task(&claim);
        assert!(task.contains("X holds"));
        assert!(task.contains("doc"));
        assert!(task.contains("Y; Z"));
    }
}
