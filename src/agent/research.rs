//! Deep research: a question agenda driven by a planner, research rounds, follow-up triage and a
//! synthesis pass.
//!
//! A deep run checkpoints its whole state in `work.research`: the agenda (questions, statuses,
//! reasons and findings), the current stage and round, the placed round slots and the degradation
//! reasons recorded along the way. A planner splits the question into an agenda, analysts and
//! prototypes research the open questions round by round, follow-up passes decide what is left
//! to research, and a final synthesis answers with numbered sources; unresolved questions and
//! degradation notes are appended deterministically.

use std::fmt::Write as _;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::agent::run_engine::{
    Outcome, ResearchSlot, SlotOutcome, extraction_work, join_slot, save_checkpoint,
};
use crate::agent_messages::{self, AgentMessage};
use crate::conversations::Conversation;
use crate::util::json::parse_fenced_json;

/// The `work` key of the deep research checkpoint.
const RESEARCH_WORK_KEY: &str = "research";
/// The checkpoint's schema version; an older or unreadable checkpoint starts fresh.
const STATE_VERSION: u32 = 1;
/// Deep research allows two follow-up rounds after the initial one.
const MAX_FOLLOW_UP_ROUNDS: usize = 2;
/// A step-3 follow-up list carries at most this many entries.
const MAX_FOLLOW_UPS: usize = 3;

/// The stage of a deep research run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Stage {
    Planning,
    Research,
    FollowUp,
    Synthesis,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum QuestionStatus {
    Open,
    Answered,
    Unresolved,
}

impl QuestionStatus {
    fn label(&self) -> &'static str {
        match self {
            Self::Open => "open",
            Self::Answered => "answered",
            Self::Unresolved => "unresolved",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct Finding {
    #[serde(default)]
    text: String,
    #[serde(default)]
    source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct AgendaItem {
    id: i64,
    question: String,
    status: QuestionStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reason: Option<String>,
    #[serde(default)]
    findings: Vec<Finding>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RoundItem {
    id: i64,
    worker: bool,
}

/// One slot of the current round, keyed to its agenda question; a planner or synthesis slot carries
/// no question id.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct RoundSlot {
    id: Option<i64>,
    slot: ResearchSlot,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ResearchState {
    version: u32,
    #[serde(default)]
    agenda: Vec<AgendaItem>,
    /// The stage this run is in.
    stage: Stage,
    /// Research round: 0 before round 1, 1 initial, 2 first follow-up, 3 second follow-up.
    #[serde(default)]
    round: usize,
    #[serde(default)]
    next_step: i64,
    /// The question ids of the current round and whether each is prototyped by the worker.
    #[serde(default)]
    queue: Vec<RoundItem>,
    /// The current round's placed slots (or the synthesis slot).
    #[serde(default)]
    slots: Vec<RoundSlot>,
    /// Degradation reasons, recorded in order.
    #[serde(default)]
    stop_reasons: Vec<String>,
}

impl ResearchState {
    fn fresh() -> Self {
        Self {
            version: STATE_VERSION,
            agenda: Vec::new(),
            stage: Stage::Planning,
            round: 0,
            next_step: 0,
            queue: Vec::new(),
            slots: Vec::new(),
            stop_reasons: Vec::new(),
        }
    }

    #[expect(clippy::ref_option)]
    fn from_work(work: &Option<Value>) -> Option<Self> {
        let value = work.as_ref()?.get(RESEARCH_WORK_KEY)?.clone();
        let state: Self = serde_json::from_value(value).ok()?;
        (state.version == STATE_VERSION).then_some(state)
    }

    fn next_step(&mut self) -> i64 {
        let step = self.next_step;
        self.next_step += 1;
        step
    }

    fn record_stop(&mut self, reason: impl Into<String>) {
        self.stop_reasons.push(reason.into());
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct PlanDoc {
    #[serde(default)]
    questions: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct ResearchFindings {
    #[serde(default)]
    answered: bool,
    #[serde(default)]
    findings: Vec<Finding>,
    #[serde(default)]
    note: String,
}

#[derive(Debug, Deserialize)]
struct FollowUpsDoc {
    follow_ups: Vec<FollowUpEntry>,
}

#[derive(Debug, Deserialize)]
struct FollowUpEntry {
    #[serde(default)]
    id: Option<i64>,
    question: String,
    #[serde(default)]
    worker: bool,
}

/// Strict conformance of a step-3 reply beyond the JSON shape serde enforces: at most
/// [`MAX_FOLLOW_UPS`] entries and a non-empty question on each.
fn validate_follow_ups(doc: &FollowUpsDoc) -> Result<(), String> {
    if doc.follow_ups.len() > MAX_FOLLOW_UPS {
        return Err(format!(
            "expected at most {MAX_FOLLOW_UPS} follow-ups, got {}",
            doc.follow_ups.len()
        ));
    }
    if doc
        .follow_ups
        .iter()
        .any(|entry| entry.question.trim().is_empty())
    {
        return Err("every follow-up needs a non-empty `question`".to_string());
    }
    Ok(())
}

/// One finding as every agenda renderer shows it: `text — source: src`, with its `[n]` position
/// prepended when numbered. Callers add the `- ` bullet.
fn finding_line(finding: &Finding, number: Option<usize>) -> String {
    match number {
        Some(number) => format!("[{number}] {} — source: {}", finding.text, finding.source),
        None => format!("{} — source: {}", finding.text, finding.source),
    }
}

fn plan_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "questions": { "type": "array", "items": { "type": "string" } }
        },
        "required": ["questions"],
        "additionalProperties": false
    })
}

fn findings_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "answered": { "type": "boolean" },
            "findings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "text": { "type": "string" },
                        "source": { "type": "string" }
                    },
                    "required": ["text", "source"],
                    "additionalProperties": false
                }
            },
            "note": { "type": "string" }
        },
        "required": ["answered", "findings", "note"],
        "additionalProperties": false
    })
}

fn planning_task(question: &str) -> String {
    let template = crate::prompt::load_prompt("research/planner.md");
    crate::prompt::substitute(&template, &[("{{question}}", question)])
}

fn researcher_task(
    question: &str,
    sub_question: &str,
    findings: &str,
    prototype: Option<&str>,
) -> String {
    let template = crate::prompt::load_prompt("research/researcher.md");
    let mut task = crate::prompt::substitute(
        &template,
        &[
            ("{{question}}", question),
            ("{{sub_question}}", sub_question),
            ("{{findings}}", findings),
        ],
    );
    if let Some(exec_dir) = prototype {
        let template = crate::prompt::load_prompt("research/prototype.md");
        task.push_str("\n\n");
        task.push_str(&crate::prompt::substitute(
            &template,
            &[("{{run_root}}", exec_dir)],
        ));
    }
    task
}

fn what_else_task(question: &str, agenda: &str) -> String {
    let template = crate::prompt::load_prompt("research/what_else.md");
    crate::prompt::substitute(
        &template,
        &[("{{question}}", question), ("{{agenda}}", agenda)],
    )
}

fn synthesis_task(question: &str, agenda: &str, degraded: &str) -> String {
    let template = crate::prompt::load_prompt("research/synthesize.md");
    crate::prompt::substitute(
        &template,
        &[
            ("{{question}}", question),
            ("{{agenda}}", agenda),
            ("{{degraded}}", degraded),
        ],
    )
}

/// One direct orchestrator extraction pass, registered as a non-agent call.
async fn extract_pass<T: DeserializeOwned + Send>(
    ws_name: &str,
    purpose: &'static str,
    prompt: &str,
    validate: &crate::ExtractionValidator<T>,
) -> anyhow::Result<T> {
    let _call = crate::agent::registry::NON_AGENT_CALLS.register();
    let mut request = crate::agent::chat_request(crate::Role::Analyst, None, Vec::new());
    request.provider = crate::providers::selection::pick(request.slot, &request.model);
    request.meta = Some(crate::ChatRequestMeta {
        purpose,
        agent_id: format!("research_{purpose}_{}", crate::generate_suffix()),
        role: crate::Role::Analyst.as_str().to_string(),
        usage_role: None,
        usage_user: String::new(),
        workspace: ws_name.to_string(),
        ticket_id: None,
    });
    let mut messages = Vec::new();
    if let Ok(Some(ws)) = crate::users::resolve_workspace(ws_name).await {
        crate::prompt::prepend_general_context(&mut messages, &ws).await;
    }
    messages.push(crate::ChatMessage::user(prompt));
    crate::agent::extraction::retry_extract_structured_with(
        &messages,
        "",
        &request,
        Some(validate),
        Some(&crate::retry::RetryPolicy::extract()),
        crate::agent::extraction::Rules {
            feedback: true,
            truncation_terminal: true,
            deadline: None,
            validator_class: crate::retry::FailureClass::SchemaMismatch,
        },
    )
    .await
    .map_err(|e| anyhow::Error::new(e).context(format!("{purpose} failed")))
}

/// Run one tick of a deep research run, checkpointing in `work.research`.
pub(crate) async fn run_deep(conv: &Conversation, row: &AgentMessage) -> anyhow::Result<Outcome> {
    let default_exec_dir = crate::run_folders::run_root_path(&row.addressee);
    let exec_dir =
        agent_messages::work_exec_dir(&row.work).map_or(default_exec_dir, std::path::PathBuf::from);
    let exec_dir = exec_dir.display().to_string();
    if let Err(e) = tokio::fs::create_dir_all(&exec_dir).await {
        tracing::warn!(
            row = row.id,
            dir = %exec_dir,
            error = %e,
            "Research engine: could not create the run folder"
        );
    }
    let mut state = if let Some(state) = ResearchState::from_work(&row.work) {
        state
    } else {
        if row
            .work
            .as_ref()
            .and_then(|work| work.get(RESEARCH_WORK_KEY))
            .is_some()
        {
            tracing::warn!(
                row = row.id,
                "Research engine: an unreadable checkpoint is replaced by a fresh run"
            );
        }
        let next_step =
            agent_messages::next_child_step(&crate::session::store().conn, row.id).await?;
        ResearchState {
            next_step,
            ..ResearchState::fresh()
        }
    };
    match state.stage {
        Stage::Planning => deep_planning(conv, row, &mut state).await,
        Stage::Research => deep_research(conv, row, &exec_dir, &mut state).await,
        Stage::FollowUp => deep_follow_up(conv, row, &mut state).await,
        Stage::Synthesis => deep_synthesis(conv, row, &mut state).await,
    }
}

fn workspace_name(conv: &Conversation, row: &AgentMessage) -> String {
    if conv.workspace.is_empty() {
        row.workspace.clone()
    } else {
        conv.workspace.clone()
    }
}

// ---------------------------------------------------------------------------------------------
// State transitions
// ---------------------------------------------------------------------------------------------

fn fallback_agenda(original: &str) -> Vec<AgendaItem> {
    vec![AgendaItem {
        id: 1,
        question: original.to_string(),
        status: QuestionStatus::Open,
        reason: None,
        findings: Vec::new(),
    }]
}

/// Turn the planner's settled outcome into the initial agenda.
fn apply_plan(state: &mut ResearchState, original: &str, outcome: &SlotOutcome) {
    match outcome {
        SlotOutcome::Done { answer, .. } => {
            if let Ok(doc) = parse_fenced_json::<PlanDoc>(answer) {
                state.agenda = doc
                    .questions
                    .into_iter()
                    .zip(1..)
                    .map(|(question, id)| AgendaItem {
                        id,
                        question,
                        status: QuestionStatus::Open,
                        reason: None,
                        findings: Vec::new(),
                    })
                    .collect();
            } else {
                state.record_stop("planner plan could not be extracted");
                state.agenda = fallback_agenda(original);
            }
        }
        SlotOutcome::Failed {
            reason,
            schema_failed,
        } => {
            let label = if *schema_failed {
                "planner plan could not be extracted".to_string()
            } else if reason.is_empty() {
                "planner failed".to_string()
            } else {
                format!("planner failed: {reason}")
            };
            state.record_stop(label);
            state.agenda = fallback_agenda(original);
        }
        SlotOutcome::Pending | SlotOutcome::Stopped => {}
    }
}

/// Apply one researcher slot's outcome to its agenda question.
fn apply_findings(state: &mut ResearchState, item_id: i64, outcome: &SlotOutcome) {
    let Some(item) = state.agenda.iter_mut().find(|item| item.id == item_id) else {
        return;
    };
    match outcome {
        SlotOutcome::Done { answer, .. } => {
            if let Ok(doc) = parse_fenced_json::<ResearchFindings>(answer) {
                let sourced = doc
                    .findings
                    .iter()
                    .any(|finding| !finding.text.is_empty() && !finding.source.is_empty());
                item.findings.extend(doc.findings);
                if doc.answered && sourced {
                    item.status = QuestionStatus::Answered;
                    item.reason = None;
                } else if doc.answered {
                    item.status = QuestionStatus::Unresolved;
                    item.reason = Some("answered without a source".to_string());
                } else {
                    item.status = QuestionStatus::Unresolved;
                    item.reason = (!doc.note.is_empty()).then_some(doc.note);
                }
            } else {
                item.status = QuestionStatus::Unresolved;
                item.reason = Some("answer not extracted".to_string());
            }
        }
        SlotOutcome::Failed {
            reason,
            schema_failed,
        } => {
            if *schema_failed {
                item.status = QuestionStatus::Unresolved;
                item.reason = Some("answer not extracted".to_string());
            } else {
                // A failed researcher slot leaves the question open for the follow-up pass.
                item.status = QuestionStatus::Open;
                item.reason = Some(if reason.is_empty() {
                    "researcher slot failed".to_string()
                } else {
                    reason.clone()
                });
            }
        }
        SlotOutcome::Pending | SlotOutcome::Stopped => {}
    }
}

/// Begin the first research round from the fresh agenda.
fn start_first_round(state: &mut ResearchState) {
    state.round = 1;
    state.stage = Stage::Research;
    state.slots.clear();
    state.queue = state
        .agenda
        .iter()
        .map(|item| RoundItem {
            id: item.id,
            worker: false,
        })
        .collect();
}

/// Finish a settled research round: continue to follow-up unless the last round already ran.
fn finish_research_round(state: &mut ResearchState) {
    state.slots.clear();
    state.queue.clear();
    if state.round > MAX_FOLLOW_UP_ROUNDS {
        enter_synthesis(state);
    } else {
        state.stage = Stage::FollowUp;
    }
}

/// Enter synthesis and finalize every question still open.
fn enter_synthesis(state: &mut ResearchState) {
    state.stage = Stage::Synthesis;
    state.slots.clear();
    state.queue.clear();
    for item in &mut state.agenda {
        if item.status == QuestionStatus::Open {
            item.status = QuestionStatus::Unresolved;
            if item.reason.is_none() {
                item.reason = Some("not investigated".to_string());
            }
        }
    }
}

/// Apply the follow-up pass structurally, returning the next round's queue.
fn apply_follow_ups(state: &mut ResearchState, doc: FollowUpsDoc) -> Vec<RoundItem> {
    let mut queue: Vec<RoundItem> = Vec::new();
    for entry in doc.follow_ups {
        if let Some(id) = entry.id {
            let Some(item) = state.agenda.iter_mut().find(|item| item.id == id) else {
                continue;
            };
            item.status = QuestionStatus::Open;
            item.reason = None;
            item.question = entry.question;
            if let Some(queued) = queue.iter_mut().find(|queued| queued.id == id) {
                queued.worker = entry.worker;
            } else {
                queue.push(RoundItem {
                    id,
                    worker: entry.worker,
                });
            }
        } else {
            let next_id = state.agenda.iter().map(|item| item.id).max().unwrap_or(0) + 1;
            state.agenda.push(AgendaItem {
                id: next_id,
                question: entry.question,
                status: QuestionStatus::Open,
                reason: None,
                findings: Vec::new(),
            });
            queue.push(RoundItem {
                id: next_id,
                worker: entry.worker,
            });
        }
    }
    queue
}

/// Either start the next research round or finish the run when nothing remains to research.
fn advance_after_follow_up(state: &mut ResearchState, queue: Vec<RoundItem>) {
    if queue.is_empty() {
        enter_synthesis(state);
    } else {
        state.round += 1;
        state.queue = queue;
        state.stage = Stage::Research;
        state.slots.clear();
    }
}

// ---------------------------------------------------------------------------------------------
// Prompt material
// ---------------------------------------------------------------------------------------------

/// A `- item` list, or `empty` when there is nothing to list.
fn bullet_list(items: impl IntoIterator<Item = String>, empty: &str) -> String {
    let lines: Vec<String> = items.into_iter().map(|item| format!("- {item}")).collect();
    if lines.is_empty() {
        empty.to_string()
    } else {
        lines.join("\n")
    }
}

/// A question's existing findings for the researcher prompt: `(none)` when empty.
fn render_findings(findings: &[Finding]) -> String {
    bullet_list(
        findings.iter().map(|finding| finding_line(finding, None)),
        "(none)",
    )
}

/// Render one agenda item: its heading, question, reason and findings. With `counter`, each finding
/// is numbered positionally.
fn push_agenda_item(out: &mut String, item: &AgendaItem, mut counter: Option<&mut usize>) {
    if !out.is_empty() {
        out.push_str("\n\n");
    }
    let _ = write!(out, "Question {} ({})", item.id, item.status.label());
    out.push('\n');
    out.push_str(&item.question);
    out.push('\n');
    if let Some(reason) = &item.reason {
        let _ = writeln!(out, "Reason: {reason}");
    }
    for finding in &item.findings {
        let number = if let Some(counter) = counter.as_mut() {
            **counter += 1;
            Some(**counter)
        } else {
            None
        };
        let _ = writeln!(out, "- {}", finding_line(finding, number));
    }
}

/// Render the agenda for the follow-up pass, without numbering.
fn render_agenda(agenda: &[AgendaItem]) -> String {
    let mut out = String::new();
    for item in agenda {
        push_agenda_item(&mut out, item, None);
    }
    out
}

/// Render the whole agenda for synthesis with findings numbered positionally across the agenda.
fn render_numbered_agenda(agenda: &[AgendaItem]) -> String {
    let mut out = String::new();
    let mut number = 0;
    for item in agenda {
        push_agenda_item(&mut out, item, Some(&mut number));
    }
    out
}

/// The sources numbered by [`render_numbered_agenda`], in the same positional order (duplicates
/// kept).
fn synthesis_sources(agenda: &[AgendaItem]) -> Vec<String> {
    agenda
        .iter()
        .flat_map(|item| item.findings.iter().map(|finding| finding.source.clone()))
        .collect()
}

/// Render the degradation reasons for the synthesis prompt: `(none)` when empty.
fn render_degraded(stop_reasons: &[String]) -> String {
    bullet_list(stop_reasons.iter().cloned(), "(none)")
}

fn push_sources(out: &mut String, sources: &[String]) {
    if sources.is_empty() {
        return;
    }
    out.push_str("\n\n### Sources\n");
    for (index, source) in sources.iter().enumerate() {
        let _ = write!(out, "\n[{}] {source}", index + 1);
    }
}

fn push_unresolved(out: &mut String, state: &ResearchState) {
    let unresolved: Vec<&AgendaItem> = state
        .agenda
        .iter()
        .filter(|item| item.status == QuestionStatus::Unresolved)
        .collect();
    if unresolved.is_empty() {
        return;
    }
    out.push_str("\n\n### Questions This Run Could Not Settle\n");
    for item in unresolved {
        let _ = write!(out, "\n- {}", item.question);
        if let Some(reason) = &item.reason {
            let _ = write!(out, " — {reason}");
        }
    }
}

fn push_degraded_note(out: &mut String, state: &ResearchState) {
    if state.stop_reasons.is_empty() {
        return;
    }
    out.push_str("\n\n> Note: this run was degraded.");
    for reason in &state.stop_reasons {
        let _ = write!(out, "\n> - {reason}");
    }
}

/// Append the deterministic source, unresolved-question and degradation sections after synthesis.
fn assemble_answer(synthesis: &str, sources: &[String], state: &ResearchState) -> String {
    let mut out = synthesis.to_string();
    push_sources(&mut out, sources);
    push_unresolved(&mut out, state);
    push_degraded_note(&mut out, state);
    out
}

/// The fallback report when synthesis failed or came back blank: the answered questions only.
fn deterministic_report(state: &ResearchState) -> String {
    let mut out = String::new();
    let mut sources = Vec::new();
    for item in state
        .agenda
        .iter()
        .filter(|item| item.status == QuestionStatus::Answered)
    {
        out.push_str("\n\n### ");
        out.push_str(&item.question);
        out.push('\n');
        for finding in &item.findings {
            let _ = write!(out, "\n- {}", finding_line(finding, None));
            sources.push(finding.source.clone());
        }
    }
    if out.is_empty() {
        out.push_str("No question was settled by the research.");
    }
    push_sources(&mut out, &sources);
    push_unresolved(&mut out, state);
    push_degraded_note(&mut out, state);
    out
}

/// Record a degradation and build the deterministic report, so its note states the reason.
fn degraded_synthesis(state: &mut ResearchState, reason: impl Into<String>) -> String {
    state.record_stop(reason);
    deterministic_report(state)
}

/// The answer to settle the synthesis slot with; a blank answer degrades to the deterministic
/// report.
fn finish_synthesis_answer(state: &mut ResearchState, answer: &str, sources: &[String]) -> String {
    if answer.chars().all(char::is_whitespace) {
        degraded_synthesis(state, "synthesis returned no answer")
    } else {
        assemble_answer(answer, sources, state)
    }
}

// ---------------------------------------------------------------------------------------------
// Slots and stages
// ---------------------------------------------------------------------------------------------

fn planning_slot(state: &mut ResearchState, question: &str) -> RoundSlot {
    RoundSlot {
        id: None,
        slot: ResearchSlot {
            step: state.next_step(),
            role: "analyst".to_string(),
            task: planning_task(question),
            work: Some(extraction_work(
                &plan_schema(),
                "research/planner_extract.md",
                false,
            )),
            workspace: None,
        },
    }
}

fn round_slots(state: &mut ResearchState, question: &str, exec_dir: &str) -> Vec<RoundSlot> {
    let queue = state.queue.clone();
    let mut slots = Vec::new();
    for item in queue {
        let Some(agenda) = state.agenda.iter().find(|entry| entry.id == item.id) else {
            continue;
        };
        let sub_question = agenda.question.clone();
        let findings = render_findings(&agenda.findings);
        let step = state.next_step();
        let (role, workspace, prototype) = if item.worker {
            (
                "worker".to_string(),
                Some(exec_dir.to_string()),
                Some(exec_dir),
            )
        } else {
            ("analyst".to_string(), None, None)
        };
        slots.push(RoundSlot {
            id: Some(item.id),
            slot: ResearchSlot {
                step,
                role,
                task: researcher_task(question, &sub_question, &findings, prototype),
                work: Some(extraction_work(
                    &findings_schema(),
                    "research/findings.md",
                    false,
                )),
                workspace,
            },
        });
    }
    slots
}

fn synthesis_slot(state: &mut ResearchState, question: &str) -> RoundSlot {
    let agenda = render_numbered_agenda(&state.agenda);
    let degraded = render_degraded(&state.stop_reasons);
    let task = synthesis_task(question, &agenda, &degraded);
    let step = state.next_step();
    RoundSlot {
        id: None,
        slot: ResearchSlot {
            step,
            role: "analyst".to_string(),
            task,
            work: None,
            workspace: None,
        },
    }
}

/// Step 1: the planner turns the question into the initial agenda.
async fn deep_planning(
    conv: &Conversation,
    row: &AgentMessage,
    state: &mut ResearchState,
) -> anyhow::Result<Outcome> {
    if state.slots.is_empty() {
        let slot = planning_slot(state, &row.text);
        state.slots = vec![slot];
        save_checkpoint(row.id, row.work.as_ref(), RESEARCH_WORK_KEY, state).await?;
    }
    let slot = state.slots[0].slot.clone();
    let outcome = join_slot(row, conv, &slot).await?;
    match &outcome {
        SlotOutcome::Pending => return Ok(Outcome::Pending),
        SlotOutcome::Stopped => return Ok(Outcome::Stopped),
        SlotOutcome::Done { .. } | SlotOutcome::Failed { .. } => {}
    }
    apply_plan(state, &row.text, &outcome);
    start_first_round(state);
    save_checkpoint(row.id, row.work.as_ref(), RESEARCH_WORK_KEY, state).await?;
    Ok(Outcome::Pending)
}

/// Step 2: research the current round's queued questions in parallel slots.
async fn deep_research(
    conv: &Conversation,
    row: &AgentMessage,
    exec_dir: &str,
    state: &mut ResearchState,
) -> anyhow::Result<Outcome> {
    if state.slots.is_empty() {
        state.slots = round_slots(state, &row.text, exec_dir);
        save_checkpoint(row.id, row.work.as_ref(), RESEARCH_WORK_KEY, state).await?;
    }
    let slots = state.slots.clone();
    let mut pending = false;
    let mut outcomes: Vec<(Option<i64>, SlotOutcome)> = Vec::new();
    for round_slot in &slots {
        match join_slot(row, conv, &round_slot.slot).await? {
            SlotOutcome::Pending => pending = true,
            SlotOutcome::Stopped => return Ok(Outcome::Stopped),
            outcome => outcomes.push((round_slot.id, outcome)),
        }
    }
    if pending {
        return Ok(Outcome::Pending);
    }
    for (id, outcome) in &outcomes {
        if let Some(id) = id {
            apply_findings(state, *id, outcome);
        }
    }
    finish_research_round(state);
    save_checkpoint(row.id, row.work.as_ref(), RESEARCH_WORK_KEY, state).await?;
    Ok(Outcome::Pending)
}

/// Step 3: one single LLM request decides what still needs researching.
async fn deep_follow_up(
    conv: &Conversation,
    row: &AgentMessage,
    state: &mut ResearchState,
) -> anyhow::Result<Outcome> {
    let ws_name = workspace_name(conv, row);
    let agenda = render_agenda(&state.agenda);
    let task = what_else_task(&row.text, &agenda);
    match extract_pass::<FollowUpsDoc>(&ws_name, "research_follow_up", &task, &validate_follow_ups)
        .await
    {
        Ok(doc) => {
            let queue = apply_follow_ups(state, doc);
            advance_after_follow_up(state, queue);
        }
        Err(e) => {
            let cause =
                crate::agent_messages::FailureDetails::from_error(&e, "extraction failure").cause();
            state.record_stop(format!("what-else-to-research failed: {cause}"));
            enter_synthesis(state);
        }
    }
    save_checkpoint(row.id, row.work.as_ref(), RESEARCH_WORK_KEY, state).await?;
    Ok(Outcome::Pending)
}

/// Step 4: one analyst synthesizes the agenda into the final answer.
async fn deep_synthesis(
    conv: &Conversation,
    row: &AgentMessage,
    state: &mut ResearchState,
) -> anyhow::Result<Outcome> {
    if state.slots.is_empty() {
        let slot = synthesis_slot(state, &row.text);
        state.slots = vec![slot];
        save_checkpoint(row.id, row.work.as_ref(), RESEARCH_WORK_KEY, state).await?;
    }
    let slot = state.slots[0].slot.clone();
    match join_slot(row, conv, &slot).await? {
        SlotOutcome::Pending => Ok(Outcome::Pending),
        SlotOutcome::Stopped => Ok(Outcome::Stopped),
        SlotOutcome::Failed { reason, .. } => {
            let reason = if reason.is_empty() {
                "synthesis failed".to_string()
            } else {
                format!("synthesis failed: {reason}")
            };
            Ok(Outcome::Done(degraded_synthesis(state, reason)))
        }
        SlotOutcome::Done { answer, .. } => {
            let sources = synthesis_sources(&state.agenda);
            Ok(Outcome::Done(finish_synthesis_answer(
                state, &answer, &sources,
            )))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn done(answer: &str) -> SlotOutcome {
        SlotOutcome::Done {
            answer: answer.to_string(),
            conversation: String::new(),
        }
    }

    fn failed(reason: &str, schema_failed: bool) -> SlotOutcome {
        SlotOutcome::Failed {
            reason: reason.to_string(),
            schema_failed,
        }
    }

    fn agenda_item(id: i64, question: &str, status: QuestionStatus) -> AgendaItem {
        AgendaItem {
            id,
            question: question.to_string(),
            status,
            reason: None,
            findings: Vec::new(),
        }
    }

    fn findings_json(answered: bool, findings: &[(&str, &str)], note: &str) -> String {
        json!({
            "answered": answered,
            "findings": findings
                .iter()
                .map(|(text, source)| json!({ "text": text, "source": source }))
                .collect::<Vec<_>>(),
            "note": note
        })
        .to_string()
    }

    fn follow_up(id: Option<i64>, question: &str, worker: bool) -> FollowUpEntry {
        FollowUpEntry {
            id,
            question: question.to_string(),
            worker,
        }
    }

    #[test]
    fn follow_up_conformance_rejects_missing_or_malformed_shape() {
        let empty: FollowUpsDoc =
            serde_json::from_str(r#"{"follow_ups": []}"#).expect("a valid empty list");
        assert!(empty.follow_ups.is_empty());
        assert!(validate_follow_ups(&empty).is_ok());

        let ok: FollowUpsDoc = serde_json::from_str(
            r#"{"follow_ups": [{"question": "q?"}, {"id": null, "question": "q2?", "worker": true, "note": "extra"}], "extra": 1}"#,
        )
        .expect("extra keys neither hide nor break the required shape");
        assert_eq!(ok.follow_ups.len(), 2);
        assert_eq!(ok.follow_ups[0].id, None);
        assert!(!ok.follow_ups[0].worker);
        assert_eq!(ok.follow_ups[1].id, None);
        assert!(ok.follow_ups[1].worker);
        assert!(validate_follow_ups(&ok).is_ok());

        for malformed in [
            "{}",
            r#"{"follow_up": []}"#,
            r#"{"follow_ups": {}}"#,
            r#"{"follow_ups": ["q?"]}"#,
            r#"{"follow_ups": [{"id": 1}]}"#,
            r#"{"follow_ups": [{"question": "q?", "id": "1"}]}"#,
            r#"{"follow_ups": [{"question": "q?", "worker": "yes"}]}"#,
        ] {
            assert!(
                serde_json::from_str::<FollowUpsDoc>(malformed).is_err(),
                "accepted {malformed}"
            );
        }

        for rejected in [
            r#"{"follow_ups": [{"question": ""}]}"#,
            r#"{"follow_ups": [{"question": "  "}]}"#,
            r#"{"follow_ups": [{"question": "a"},{"question": "b"},{"question": "c"},{"question": "d"}]}"#,
        ] {
            let doc: FollowUpsDoc = serde_json::from_str(rejected).expect("shape parses");
            assert!(validate_follow_ups(&doc).is_err(), "accepted {rejected}");
        }
    }

    #[test]
    fn an_old_shape_checkpoint_is_rejected_and_a_new_state_round_trips() {
        let old = json!({
            "research": {
                "stage": "synthesis",
                "round": 2,
                "plan": { "sub_questions": [] },
                "evidence": { "claims": [] }
            }
        });
        assert!(ResearchState::from_work(&Some(old)).is_none());
        let old_round = json!({ "research": { "version": 1, "stage": "decompose" } });
        assert!(ResearchState::from_work(&Some(old_round)).is_none());

        let mut state = ResearchState::fresh();
        state.agenda.push(AgendaItem {
            id: 1,
            question: "q?".to_string(),
            status: QuestionStatus::Open,
            reason: Some("a reason".to_string()),
            findings: vec![Finding {
                text: "fact".to_string(),
                source: "https://example".to_string(),
            }],
        });
        state.stage = Stage::Research;
        state.round = 2;
        state.next_step = 7;
        state.queue.push(RoundItem {
            id: 1,
            worker: true,
        });
        state.slots.push(RoundSlot {
            id: Some(1),
            slot: ResearchSlot {
                step: 6,
                role: "worker".to_string(),
                task: "task".to_string(),
                work: None,
                workspace: Some("/tmp/run".to_string()),
            },
        });
        state.stop_reasons.push("why".to_string());
        let work = Some(json!({
            "research": serde_json::to_value(&state).expect("serialize state")
        }));
        let loaded = ResearchState::from_work(&work).expect("valid new checkpoint");
        assert_eq!(
            serde_json::to_value(&loaded).expect("serialize loaded"),
            serde_json::to_value(&state).expect("serialize state")
        );
    }

    #[test]
    fn apply_plan_numbers_questions_in_order_and_falls_back_to_the_original_question() {
        let mut state = ResearchState::fresh();
        apply_plan(
            &mut state,
            "original?",
            &done("```json\n{\"questions\": [\"beta?\", \"alpha?\", \"beta?\"]}\n```"),
        );
        assert_eq!(
            state.agenda.iter().map(|item| item.id).collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
        assert_eq!(state.agenda[0].question, "beta?");
        assert_eq!(state.agenda[1].question, "alpha?");
        assert_eq!(state.agenda[2].question, "beta?");
        assert!(state.agenda.iter().all(|item| {
            item.status == QuestionStatus::Open && item.reason.is_none() && item.findings.is_empty()
        }));
        assert!(state.stop_reasons.is_empty());

        let mut unparseable = ResearchState::fresh();
        apply_plan(&mut unparseable, "original?", &done("no json here"));
        assert_eq!(unparseable.agenda.len(), 1);
        assert_eq!(unparseable.agenda[0].id, 1);
        assert_eq!(unparseable.agenda[0].question, "original?");
        assert_eq!(unparseable.agenda[0].status, QuestionStatus::Open);
        assert_eq!(
            unparseable.stop_reasons,
            vec!["planner plan could not be extracted".to_string()]
        );

        let mut schema_failed = ResearchState::fresh();
        apply_plan(&mut schema_failed, "original?", &failed("", true));
        assert_eq!(
            schema_failed.stop_reasons,
            vec!["planner plan could not be extracted".to_string()]
        );
        assert_eq!(schema_failed.agenda[0].question, "original?");

        let mut with_reason = ResearchState::fresh();
        apply_plan(
            &mut with_reason,
            "original?",
            &failed("model blew up", false),
        );
        assert_eq!(
            with_reason.stop_reasons,
            vec!["planner failed: model blew up".to_string()]
        );

        let mut no_reason = ResearchState::fresh();
        apply_plan(&mut no_reason, "original?", &failed("", false));
        assert_eq!(no_reason.stop_reasons, vec!["planner failed".to_string()]);
    }

    #[test]
    fn findings_append_and_set_the_status_from_the_answer_and_its_sources() {
        let mut state = ResearchState::fresh();
        let mut item = agenda_item(1, "q?", QuestionStatus::Open);
        item.findings.push(Finding {
            text: "earlier".to_string(),
            source: "https://earlier".to_string(),
        });
        state.agenda.push(item);

        apply_findings(
            &mut state,
            1,
            &done(&findings_json(
                true,
                &[("new fact", "https://new")],
                "unused",
            )),
        );
        assert_eq!(state.agenda[0].status, QuestionStatus::Answered);
        assert!(state.agenda[0].reason.is_none());
        assert_eq!(state.agenda[0].findings.len(), 2);
        assert_eq!(state.agenda[0].findings[1].text, "new fact");

        let mut unsourced = ResearchState::fresh();
        unsourced
            .agenda
            .push(agenda_item(1, "q?", QuestionStatus::Open));
        apply_findings(
            &mut unsourced,
            1,
            &done(&findings_json(true, &[("fact", "")], "")),
        );
        assert_eq!(unsourced.agenda[0].status, QuestionStatus::Unresolved);
        assert_eq!(
            unsourced.agenda[0].reason.as_deref(),
            Some("answered without a source")
        );
        assert_eq!(unsourced.agenda[0].findings.len(), 1);

        let mut noted = ResearchState::fresh();
        noted
            .agenda
            .push(agenda_item(1, "q?", QuestionStatus::Open));
        apply_findings(
            &mut noted,
            1,
            &done(&findings_json(
                false,
                &[("partial", "https://p")],
                "missing data",
            )),
        );
        assert_eq!(noted.agenda[0].status, QuestionStatus::Unresolved);
        assert_eq!(noted.agenda[0].reason.as_deref(), Some("missing data"));
        assert_eq!(noted.agenda[0].findings.len(), 1);

        let mut silent = ResearchState::fresh();
        silent
            .agenda
            .push(agenda_item(1, "q?", QuestionStatus::Open));
        apply_findings(&mut silent, 1, &done(&findings_json(false, &[], "")));
        assert_eq!(silent.agenda[0].status, QuestionStatus::Unresolved);
        assert!(silent.agenda[0].reason.is_none());

        let mut reopened = ResearchState::fresh();
        let mut item = agenda_item(1, "q?", QuestionStatus::Answered);
        item.findings.push(Finding {
            text: "kept".to_string(),
            source: "https://kept".to_string(),
        });
        reopened.agenda.push(item);
        apply_findings(
            &mut reopened,
            1,
            &done(&findings_json(true, &[("another", "https://another")], "")),
        );
        assert_eq!(reopened.agenda[0].findings.len(), 2);
        assert_eq!(reopened.agenda[0].findings[0].text, "kept");
    }

    #[test]
    fn findings_failures_mark_unresolved_or_leave_open_for_follow_up() {
        let mut unparseable = ResearchState::fresh();
        let mut item = agenda_item(1, "q?", QuestionStatus::Open);
        item.findings.push(Finding {
            text: "kept".to_string(),
            source: "https://kept".to_string(),
        });
        unparseable.agenda.push(item);
        apply_findings(&mut unparseable, 1, &done("not json at all"));
        assert_eq!(unparseable.agenda[0].status, QuestionStatus::Unresolved);
        assert_eq!(
            unparseable.agenda[0].reason.as_deref(),
            Some("answer not extracted")
        );
        assert_eq!(unparseable.agenda[0].findings.len(), 1);

        let mut schema_failed = ResearchState::fresh();
        schema_failed
            .agenda
            .push(agenda_item(1, "q?", QuestionStatus::Open));
        apply_findings(&mut schema_failed, 1, &failed("", true));
        assert_eq!(schema_failed.agenda[0].status, QuestionStatus::Unresolved);
        assert_eq!(
            schema_failed.agenda[0].reason.as_deref(),
            Some("answer not extracted")
        );

        let mut slot_failed = ResearchState::fresh();
        let mut item = agenda_item(1, "q?", QuestionStatus::Open);
        item.findings.push(Finding {
            text: "kept".to_string(),
            source: "https://kept".to_string(),
        });
        slot_failed.agenda.push(item);
        apply_findings(&mut slot_failed, 1, &failed("provider unavailable", false));
        assert_eq!(slot_failed.agenda[0].status, QuestionStatus::Open);
        assert_eq!(
            slot_failed.agenda[0].reason.as_deref(),
            Some("provider unavailable")
        );
        assert_eq!(slot_failed.agenda[0].findings.len(), 1);

        let mut empty_failure = ResearchState::fresh();
        empty_failure
            .agenda
            .push(agenda_item(1, "q?", QuestionStatus::Open));
        apply_findings(&mut empty_failure, 1, &failed("", false));
        assert_eq!(
            empty_failure.agenda[0].reason.as_deref(),
            Some("researcher slot failed")
        );

        enter_synthesis(&mut slot_failed);
        assert_eq!(slot_failed.agenda[0].status, QuestionStatus::Unresolved);
        assert_eq!(
            slot_failed.agenda[0].reason.as_deref(),
            Some("provider unavailable")
        );
    }

    #[test]
    fn follow_ups_reopen_known_ids_add_new_ones_and_ignore_unknown_ids() {
        let mut state = ResearchState::fresh();
        let mut answered = agenda_item(1, "old?", QuestionStatus::Answered);
        answered.findings.push(Finding {
            text: "kept".to_string(),
            source: "https://kept".to_string(),
        });
        state.agenda.push(answered);
        let mut unresolved = agenda_item(2, "second?", QuestionStatus::Unresolved);
        unresolved.reason = Some("was missing".to_string());
        state.agenda.push(unresolved);

        let queue = apply_follow_ups(
            &mut state,
            FollowUpsDoc {
                follow_ups: vec![
                    follow_up(Some(1), "first wording?", false),
                    follow_up(Some(999), "unknown?", true),
                    follow_up(Some(1), "last wording?", true),
                    follow_up(None, "brand new?", false),
                    follow_up(None, "worker new?", true),
                ],
            },
        );
        assert_eq!(
            queue
                .iter()
                .map(|item| (item.id, item.worker))
                .collect::<Vec<_>>(),
            vec![(1, true), (3, false), (4, true)]
        );
        assert_eq!(state.agenda.len(), 4);
        assert_eq!(state.agenda[0].question, "last wording?");
        assert_eq!(state.agenda[0].status, QuestionStatus::Open);
        assert!(state.agenda[0].reason.is_none());
        assert_eq!(state.agenda[0].findings.len(), 1);
        assert_eq!(state.agenda[1].question, "second?");
        assert_eq!(state.agenda[2].id, 3);
        assert_eq!(state.agenda[2].question, "brand new?");
        assert_eq!(state.agenda[2].status, QuestionStatus::Open);
        assert!(state.agenda[2].findings.is_empty());
        assert_eq!(state.agenda[3].id, 4);
        assert_eq!(state.agenda[3].question, "worker new?");

        let mut invalid = ResearchState::fresh();
        invalid
            .agenda
            .push(agenda_item(1, "q?", QuestionStatus::Open));
        invalid.stage = Stage::FollowUp;
        let queue = apply_follow_ups(
            &mut invalid,
            FollowUpsDoc {
                follow_ups: vec![follow_up(Some(999), "unknown?", false)],
            },
        );
        assert!(queue.is_empty());
        advance_after_follow_up(&mut invalid, queue);
        assert_eq!(invalid.stage, Stage::Synthesis);
    }

    #[test]
    fn enter_synthesis_finalizes_only_open_questions() {
        let mut state = ResearchState::fresh();
        state
            .agenda
            .push(agenda_item(1, "open plain?", QuestionStatus::Open));
        let mut open_reason = agenda_item(2, "open reasoned?", QuestionStatus::Open);
        open_reason.reason = Some("slot failed".to_string());
        state.agenda.push(open_reason);
        let mut answered = agenda_item(3, "answered?", QuestionStatus::Answered);
        answered.findings.push(Finding {
            text: "fact".to_string(),
            source: "https://a".to_string(),
        });
        state.agenda.push(answered);
        let mut unresolved = agenda_item(4, "unresolved?", QuestionStatus::Unresolved);
        unresolved.reason = Some("kept reason".to_string());
        state.agenda.push(unresolved);

        enter_synthesis(&mut state);
        assert_eq!(state.agenda[0].status, QuestionStatus::Unresolved);
        assert_eq!(state.agenda[0].reason.as_deref(), Some("not investigated"));
        assert_eq!(state.agenda[1].status, QuestionStatus::Unresolved);
        assert_eq!(state.agenda[1].reason.as_deref(), Some("slot failed"));
        assert_eq!(state.agenda[2].status, QuestionStatus::Answered);
        assert!(state.agenda[2].reason.is_none());
        assert_eq!(state.agenda[2].findings.len(), 1);
        assert_eq!(state.agenda[3].status, QuestionStatus::Unresolved);
        assert_eq!(state.agenda[3].reason.as_deref(), Some("kept reason"));
        assert_eq!(state.stage, Stage::Synthesis);
        assert!(state.queue.is_empty() && state.slots.is_empty());
    }

    #[test]
    fn numbered_agenda_and_sources_cover_the_whole_agenda_without_dedup() {
        let mut answered = agenda_item(1, "Q1?", QuestionStatus::Answered);
        answered.findings.push(Finding {
            text: "a".to_string(),
            source: "https://same".to_string(),
        });
        answered.findings.push(Finding {
            text: "b".to_string(),
            source: "https://b".to_string(),
        });
        let mut unresolved = agenda_item(2, "Q2?", QuestionStatus::Unresolved);
        unresolved.reason = Some("why".to_string());
        unresolved.findings.push(Finding {
            text: "c".to_string(),
            source: "https://same".to_string(),
        });
        let agenda = vec![
            answered,
            unresolved,
            agenda_item(3, "Q3?", QuestionStatus::Open),
        ];
        let text = render_numbered_agenda(&agenda);
        let sources = synthesis_sources(&agenda);
        assert_eq!(sources, vec!["https://same", "https://b", "https://same"]);
        assert!(text.contains("Question 1 (answered)"), "{text}");
        assert!(text.contains("- [1] a — source: https://same"), "{text}");
        assert!(text.contains("- [2] b — source: https://b"), "{text}");
        assert!(text.contains("Question 2 (unresolved)"), "{text}");
        assert!(text.contains("Reason: why"), "{text}");
        assert!(text.contains("- [3] c — source: https://same"), "{text}");
        assert!(text.contains("Question 3 (open)"), "{text}");
        assert!(text.contains("Q3?"), "{text}");
    }

    #[test]
    fn assemble_answer_appends_sources_unresolved_and_degraded_sections() {
        let mut state = ResearchState::fresh();
        let mut first = agenda_item(1, "Q1?", QuestionStatus::Unresolved);
        first.reason = Some("missing".to_string());
        state.agenda.push(first);
        state
            .agenda
            .push(agenda_item(2, "Q2?", QuestionStatus::Unresolved));
        state
            .agenda
            .push(agenda_item(3, "Q3?", QuestionStatus::Answered));
        state.stop_reasons = vec!["first".to_string(), "second".to_string()];

        let sources = vec!["https://a".to_string(), "https://a".to_string()];
        let answer = assemble_answer("prose [1]", &sources, &state);
        assert!(answer.starts_with("prose [1]"));
        assert!(
            answer.contains("\n\n### Sources\n\n[1] https://a\n[2] https://a"),
            "{answer}"
        );
        assert!(
            answer
                .contains("\n\n### Questions This Run Could Not Settle\n\n- Q1? — missing\n- Q2?"),
            "{answer}"
        );
        assert!(
            answer.contains("\n\n> Note: this run was degraded.\n> - first\n> - second"),
            "{answer}"
        );
        let sources_at = answer.find("### Sources").expect("sources section");
        let unresolved_at = answer
            .find("### Questions This Run Could Not Settle")
            .expect("unresolved section");
        let note_at = answer.find("> Note:").expect("degraded note");
        assert!(sources_at < unresolved_at && unresolved_at < note_at);

        let clean = ResearchState::fresh();
        assert_eq!(assemble_answer("prose", &[], &clean), "prose");
    }

    #[test]
    fn deterministic_report_lists_answered_findings_sources_and_unresolved_questions() {
        let mut state = ResearchState::fresh();
        let mut q1 = agenda_item(1, "Q1?", QuestionStatus::Answered);
        q1.findings.push(Finding {
            text: "fact".to_string(),
            source: "https://a".to_string(),
        });
        state.agenda.push(q1);
        let mut unresolved = agenda_item(2, "Q2?", QuestionStatus::Unresolved);
        unresolved.reason = Some("missing".to_string());
        state.agenda.push(unresolved);
        let mut q3 = agenda_item(3, "Q3?", QuestionStatus::Answered);
        q3.findings.push(Finding {
            text: "other".to_string(),
            source: "https://b".to_string(),
        });
        state.agenda.push(q3);

        let report = deterministic_report(&state);
        let q1_at = report.find("### Q1?").expect("Q1 heading");
        let f1_at = report.find("- fact — source: https://a").expect("fact");
        let q3_at = report.find("### Q3?").expect("Q3 heading");
        let f3_at = report.find("- other — source: https://b").expect("other");
        let sources_at = report.find("### Sources").expect("sources section");
        let unresolved_at = report
            .find("### Questions This Run Could Not Settle")
            .expect("unresolved section");
        assert!(
            q1_at < f1_at
                && f1_at < q3_at
                && q3_at < f3_at
                && f3_at < sources_at
                && sources_at < unresolved_at
        );
        assert!(report.contains("[1] https://a"), "{report}");
        assert!(report.contains("[2] https://b"), "{report}");
        assert!(report.contains("- Q2? — missing"), "{report}");

        let mut none = ResearchState::fresh();
        none.agenda
            .push(agenda_item(1, "open?", QuestionStatus::Open));
        let empty = deterministic_report(&none);
        assert!(empty.starts_with("No question was settled by the research."));
        assert!(!empty.contains("### Sources"));
    }

    #[test]
    fn round_slots_pick_roles_workspaces_tasks_and_the_findings_schema() {
        let mut state = ResearchState::fresh();
        state.stage = Stage::Research;
        state.round = 1;
        let mut first = agenda_item(1, "alpha?", QuestionStatus::Open);
        first.findings.push(Finding {
            text: "known".to_string(),
            source: "https://known".to_string(),
        });
        state.agenda.push(first);
        state
            .agenda
            .push(agenda_item(2, "beta?", QuestionStatus::Open));
        state.queue = vec![
            RoundItem {
                id: 1,
                worker: false,
            },
            RoundItem {
                id: 2,
                worker: true,
            },
        ];

        let slots = round_slots(&mut state, "the question", "/tmp/run");
        assert_eq!(slots.len(), 2);
        let analyst = &slots[0];
        assert_eq!(analyst.id, Some(1));
        assert_eq!(analyst.slot.step, 0);
        assert_eq!(analyst.slot.role, "analyst");
        assert_eq!(analyst.slot.workspace, None);
        assert!(
            analyst.slot.task.contains("the question"),
            "{}",
            analyst.slot.task
        );
        assert!(
            analyst.slot.task.contains("alpha?"),
            "{}",
            analyst.slot.task
        );
        assert!(
            analyst.slot.task.contains("known") && analyst.slot.task.contains("https://known"),
            "{}",
            analyst.slot.task
        );
        assert!(
            !analyst.slot.task.contains("/tmp/run"),
            "an analyst has no scratch workspace: {}",
            analyst.slot.task
        );
        let work = analyst.slot.work.as_ref().expect("findings schema");
        assert_eq!(work["schema"], findings_schema());
        assert!(work.get("fail_open").is_none());
        let guidance = crate::prompt::load_prompt("research/findings.md");
        assert_eq!(work["guidance"].as_str(), Some(guidance.as_str()));

        let worker = &slots[1];
        assert_eq!(worker.id, Some(2));
        assert_eq!(worker.slot.step, 1);
        assert_eq!(worker.slot.role, "worker");
        assert_eq!(worker.slot.workspace.as_deref(), Some("/tmp/run"));
        assert!(
            worker.slot.task.contains("beta?") && worker.slot.task.contains("/tmp/run"),
            "{}",
            worker.slot.task
        );
        assert!(
            !worker.slot.task.contains("known"),
            "the worker starts with no earlier findings: {}",
            worker.slot.task
        );
        assert_eq!(state.next_step, 2);
    }

    #[test]
    fn research_rounds_follow_up_twice_then_synthesize_without_another_pass() {
        let mut state = ResearchState::fresh();
        apply_plan(
            &mut state,
            "the question",
            &done(&json!({ "questions": ["alpha?", "beta?"] }).to_string()),
        );
        start_first_round(&mut state);
        assert_eq!(state.stage, Stage::Research);
        assert_eq!(state.round, 1);
        assert_eq!(state.queue.len(), 2);

        finish_research_round(&mut state);
        assert_eq!(state.stage, Stage::FollowUp);

        let queue = apply_follow_ups(
            &mut state,
            FollowUpsDoc {
                follow_ups: vec![follow_up(Some(1), "alpha refined?", false)],
            },
        );
        advance_after_follow_up(&mut state, queue);
        assert_eq!(state.stage, Stage::Research);
        assert_eq!(state.round, 2);

        finish_research_round(&mut state);
        assert_eq!(state.stage, Stage::FollowUp);

        let queue = apply_follow_ups(
            &mut state,
            FollowUpsDoc {
                follow_ups: vec![follow_up(None, "gamma?", true)],
            },
        );
        advance_after_follow_up(&mut state, queue);
        assert_eq!(state.stage, Stage::Research);
        assert_eq!(state.round, 3);

        finish_research_round(&mut state);
        assert_eq!(state.stage, Stage::Synthesis);
        assert!(state.queue.is_empty());
    }

    #[test]
    fn an_empty_follow_up_queue_finishes_into_synthesis_and_blank_synthesis_degrades() {
        let mut state = ResearchState::fresh();
        state.stage = Stage::FollowUp;
        state.round = 1;
        advance_after_follow_up(&mut state, Vec::new());
        assert_eq!(state.stage, Stage::Synthesis);

        let mut answered = agenda_item(1, "Q1?", QuestionStatus::Answered);
        answered.findings.push(Finding {
            text: "fact".to_string(),
            source: "https://a".to_string(),
        });
        state.agenda.push(answered);
        let sources = vec!["https://a".to_string()];
        let blank = finish_synthesis_answer(&mut state, "  \n\t ", &sources);
        assert_eq!(
            state.stop_reasons,
            vec!["synthesis returned no answer".to_string()]
        );
        assert_eq!(blank, deterministic_report(&state));
        assert!(
            blank.contains("> Note: this run was degraded.\n> - synthesis returned no answer"),
            "{blank}"
        );

        let long = "y".repeat(10_000);
        let assembled = finish_synthesis_answer(&mut state, &long, &sources);
        assert!(assembled.starts_with(&long));
        assert!(assembled.contains("### Sources"), "{assembled}");
    }

    #[test]
    fn degraded_synthesis_records_the_failure_reason_in_the_report() {
        let mut state = ResearchState::fresh();
        let report = degraded_synthesis(&mut state, "synthesis failed: provider down");
        assert_eq!(
            state.stop_reasons,
            vec!["synthesis failed: provider down".to_string()]
        );
        assert!(
            report.contains("> Note: this run was degraded.\n> - synthesis failed: provider down"),
            "{report}"
        );
    }

    async fn research_fixture_with_work(work: Value, label: &str) -> (Conversation, AgentMessage) {
        let ws = crate::util::test::create_test_workspace(
            &format!("/tmp/mahbot-test-research-{label}"),
            &format!("mahbot-test-research-{label}"),
        )
        .await;
        let admin = crate::users::ADMIN_USER_NAME;
        let conv = crate::conversations::create(
            &crate::conversations::NewConversation::new(crate::conversations::Kind::Run)
                .role("manager")
                .workspace(ws.name.clone())
                .account(admin),
        )
        .await
        .unwrap();
        let conn = &crate::session::store().conn;
        let tx = conn.begin_tx().await.unwrap();
        let id = agent_messages::insert_tx(
            &tx,
            &crate::agent_messages::NewMessage::new(conv.id.clone(), "user:admin", "the question")
                .request(true)
                .workspace(ws.name.clone())
                .account(admin)
                .work(Some(work)),
        )
        .await
        .unwrap()
        .unwrap();
        tx.commit().await.unwrap();
        let row = agent_messages::get(conn, id).await.unwrap().unwrap();
        (conv, row)
    }

    async fn research_run_fixture(
        state: &ResearchState,
        label: &str,
    ) -> (Conversation, AgentMessage) {
        research_fixture_with_work(
            json!({ RESEARCH_WORK_KEY: serde_json::to_value(state).unwrap() }),
            label,
        )
        .await
    }

    async fn complete_slot_row(conn: &crate::db::Connection, row_id: i64, answer: &str) {
        conn.execute(
            "UPDATE messages SET status = 'done', answer = ?1, finished_at = ?2 WHERE id = ?3",
            crate::db::params![answer, crate::db::now().as_str(), row_id],
        )
        .await
        .unwrap();
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn deep_research_places_all_round_slots_in_one_tick_and_applies_each_once() {
        crate::util::test::init_test_stores().await;
        let mut state = ResearchState::fresh();
        state.stage = Stage::Research;
        state.round = 1;
        state.agenda = vec![
            agenda_item(1, "alpha?", QuestionStatus::Open),
            agenda_item(2, "beta?", QuestionStatus::Open),
        ];
        state.queue = vec![
            RoundItem {
                id: 1,
                worker: false,
            },
            RoundItem {
                id: 2,
                worker: true,
            },
        ];
        let (conv, row) = research_run_fixture(&state, "round-slots-parallel").await;
        let exec_dir = conv.workspace.clone();
        let conn = &crate::session::store().conn;

        let outcome = deep_research(&conv, &row, &exec_dir, &mut state)
            .await
            .unwrap();
        assert!(matches!(outcome, Outcome::Pending));
        assert_eq!(
            state
                .slots
                .iter()
                .map(|round_slot| round_slot.slot.step)
                .collect::<Vec<_>>(),
            vec![0, 1]
        );
        for round_slot in &state.slots {
            let placed = agent_messages::slot_rows(conn, row.id, round_slot.slot.step)
                .await
                .unwrap();
            assert_eq!(
                placed.len(),
                1,
                "every round slot is placed in the same tick"
            );
        }
        let pre_round = state.clone();

        // Finish the first slot while the second is still queued: nothing is applied until both
        // settle.
        let first = agent_messages::slot_rows(conn, row.id, 0).await.unwrap()[0].id;
        conn.execute(
            "UPDATE messages SET status = 'done', answer = ?1, finished_at = ?2 WHERE id = ?3",
            crate::db::params![
                findings_json(true, &[("alpha fact", "https://alpha")], ""),
                crate::db::now().as_str(),
                first
            ],
        )
        .await
        .unwrap();
        let outcome = deep_research(&conv, &row, &exec_dir, &mut state)
            .await
            .unwrap();
        assert!(matches!(outcome, Outcome::Pending));
        assert!(state.agenda[0].findings.is_empty());
        assert_eq!(state.stage, Stage::Research);

        let second = agent_messages::slot_rows(conn, row.id, 1).await.unwrap()[0].id;
        conn.execute(
            "UPDATE messages SET status = 'done', answer = ?1, finished_at = ?2 WHERE id = ?3",
            crate::db::params![
                findings_json(true, &[("beta fact", "https://beta")], ""),
                crate::db::now().as_str(),
                second
            ],
        )
        .await
        .unwrap();

        let outcome = deep_research(&conv, &row, &exec_dir, &mut state)
            .await
            .unwrap();
        assert!(matches!(outcome, Outcome::Pending));
        assert_eq!(state.stage, Stage::FollowUp);
        for (item, text, source) in [
            (&state.agenda[0], "alpha fact", "https://alpha"),
            (&state.agenda[1], "beta fact", "https://beta"),
        ] {
            assert_eq!(item.status, QuestionStatus::Answered);
            assert_eq!(item.findings.len(), 1, "each finding is applied once");
            assert_eq!(item.findings[0].text, text);
            assert_eq!(item.findings[0].source, source);
        }

        // A failed checkpoint write leaves the pre-round checkpoint in the DB and the sweep
        // re-drives the tick from it: the same settled slots are joined again, yet their findings
        // land on the agenda once.
        save_checkpoint(row.id, row.work.as_ref(), RESEARCH_WORK_KEY, &pre_round)
            .await
            .unwrap();
        let reloaded = agent_messages::get(conn, row.id).await.unwrap().unwrap();
        let mut redriven = ResearchState::from_work(&reloaded.work).expect("pre-round checkpoint");
        assert_eq!(redriven.stage, Stage::Research);
        assert!(redriven.agenda.iter().all(|item| item.findings.is_empty()));

        deep_research(&conv, &reloaded, &exec_dir, &mut redriven)
            .await
            .unwrap();
        assert_eq!(redriven.stage, Stage::FollowUp);
        for (item, text, source) in [
            (&redriven.agenda[0], "alpha fact", "https://alpha"),
            (&redriven.agenda[1], "beta fact", "https://beta"),
        ] {
            assert_eq!(
                item.findings.len(),
                1,
                "the re-driven round adds no duplicate"
            );
            assert_eq!(item.findings[0].text, text);
            assert_eq!(item.findings[0].source, source);
        }
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_failed_synthesis_slot_degrades_the_report_with_its_reason() {
        crate::util::test::init_test_stores().await;
        let mut state = ResearchState::fresh();
        state.stage = Stage::Synthesis;
        let mut answered = agenda_item(1, "Q1?", QuestionStatus::Answered);
        answered.findings.push(Finding {
            text: "fact".to_string(),
            source: "https://a".to_string(),
        });
        state.agenda.push(answered);
        state.slots = vec![RoundSlot {
            id: None,
            slot: ResearchSlot {
                step: 0,
                role: "analyst".to_string(),
                task: "synthesize".to_string(),
                work: None,
                workspace: None,
            },
        }];
        state.next_step = 1;
        let (conv, row) = research_run_fixture(&state, "synthesis-failure").await;
        let conn = &crate::session::store().conn;
        let admin = crate::users::ADMIN_USER_NAME;
        let slot_conv = crate::conversations::create(
            &crate::conversations::NewConversation::new(crate::conversations::Kind::RunAgent)
                .role("analyst")
                .workspace(conv.workspace.clone())
                .account(admin),
        )
        .await
        .unwrap();
        for _ in 0..crate::agent_messages::MAX_SLOT_ROWS {
            let tx = conn.begin_tx().await.unwrap();
            let id = agent_messages::insert_tx(
                &tx,
                &crate::agent_messages::NewMessage::new(
                    slot_conv.id.clone(),
                    conv.id.clone(),
                    "synthesize",
                )
                .parent(Some(row.id))
                .step(Some(0))
                .request(true)
                .workspace(conv.workspace.clone())
                .account(admin),
            )
            .await
            .unwrap()
            .unwrap();
            tx.execute(
                "UPDATE messages SET status = 'failed', reason = ?1, finished_at = ?2 WHERE id = ?3",
                crate::db::params!["provider down", crate::db::now().as_str(), id],
            )
            .await
            .unwrap();
            tx.commit().await.unwrap();
        }

        let outcome = deep_synthesis(&conv, &row, &mut state).await.unwrap();
        let Outcome::Done(report) = outcome else {
            panic!("a failed synthesis must still deliver the deterministic report");
        };
        assert!(report.contains("### Sources\n\n[1] https://a"), "{report}");
        assert!(
            report.contains("> Note: this run was degraded.\n> - synthesis failed: provider down"),
            "{report}"
        );
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn deep_planning_places_a_planner_slot_and_builds_the_agenda_from_its_answer() {
        crate::util::test::init_test_stores().await;
        let mut state = ResearchState::fresh();
        let (conv, row) = research_run_fixture(&state, "planning").await;
        let conn = &crate::session::store().conn;

        let outcome = deep_planning(&conv, &row, &mut state).await.unwrap();
        assert!(matches!(outcome, Outcome::Pending));
        assert_eq!(state.slots.len(), 1);
        let planner = &state.slots[0].slot;
        assert_eq!(planner.step, 0);
        assert_eq!(planner.role, "analyst");
        assert_eq!(planner.workspace, None);
        assert_eq!(
            planner.work.as_ref().expect("plan schema")["schema"],
            plan_schema()
        );
        let rows = agent_messages::slot_rows(conn, row.id, 0).await.unwrap();
        assert_eq!(rows.len(), 1);

        let plan = json!({ "questions": ["alpha?", "beta?"] }).to_string();
        complete_slot_row(conn, rows[0].id, &plan).await;
        let outcome = deep_planning(&conv, &row, &mut state).await.unwrap();
        assert!(matches!(outcome, Outcome::Pending));
        assert_eq!(state.stage, Stage::Research);
        assert_eq!(state.round, 1);
        assert_eq!(
            state
                .agenda
                .iter()
                .map(|item| (item.id, item.question.as_str()))
                .collect::<Vec<_>>(),
            vec![(1, "alpha?"), (2, "beta?")]
        );
        assert!(
            state
                .agenda
                .iter()
                .all(|item| item.status == QuestionStatus::Open)
        );
        assert_eq!(
            state.queue.iter().map(|item| item.id).collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert!(state.slots.is_empty());
        assert!(state.stop_reasons.is_empty());

        let saved = agent_messages::get(conn, row.id).await.unwrap().unwrap();
        let checkpoint = ResearchState::from_work(&saved.work).expect("checkpoint saved");
        assert_eq!(checkpoint.stage, Stage::Research);
        assert_eq!(checkpoint.agenda.len(), 2);
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn deep_planning_falls_back_to_the_original_question_on_a_schema_failure() {
        crate::util::test::init_test_stores().await;
        let mut state = ResearchState::fresh();
        let (conv, row) = research_run_fixture(&state, "planning-failure").await;
        let conn = &crate::session::store().conn;

        let outcome = deep_planning(&conv, &row, &mut state).await.unwrap();
        assert!(matches!(outcome, Outcome::Pending));
        let rows = agent_messages::slot_rows(conn, row.id, 0).await.unwrap();
        complete_slot_row(conn, rows[0].id, "not json").await;

        let outcome = deep_planning(&conv, &row, &mut state).await.unwrap();
        assert!(matches!(outcome, Outcome::Pending));
        assert_eq!(state.agenda.len(), 1);
        assert_eq!(state.agenda[0].id, 1);
        assert_eq!(state.agenda[0].question, "the question");
        assert_eq!(state.agenda[0].status, QuestionStatus::Open);
        assert_eq!(
            state.stop_reasons,
            vec!["planner plan could not be extracted".to_string()]
        );
        assert_eq!(state.stage, Stage::Research);
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn deep_follow_up_applies_parsed_follow_ups_to_the_agenda() {
        crate::util::test::init_test_stores().await;
        let _policy =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let mut state = ResearchState::fresh();
        state.stage = Stage::FollowUp;
        state.round = 1;
        let mut first = agenda_item(1, "q1?", QuestionStatus::Open);
        first.findings.push(Finding {
            text: "kept".to_string(),
            source: "https://kept".to_string(),
        });
        state.agenda.push(first);
        let mut second = agenda_item(2, "q2?", QuestionStatus::Unresolved);
        second.reason = Some("was missing".to_string());
        state.agenda.push(second);
        let (conv, row) = research_run_fixture(&state, "follow-up").await;

        let doc = json!({
            "follow_ups": [
                { "id": 1, "question": "q1 refined?", "worker": true },
                { "id": null, "question": "q3?", "worker": false }
            ]
        })
        .to_string();
        let fake = std::sync::Arc::new(crate::util::test::FakeProvider::new().ok(&doc));
        let _guard = crate::util::test::install_fake_provider(fake);

        let outcome = deep_follow_up(&conv, &row, &mut state).await.unwrap();
        assert!(matches!(outcome, Outcome::Pending));
        assert_eq!(state.stage, Stage::Research);
        assert_eq!(state.round, 2);
        assert_eq!(
            state
                .queue
                .iter()
                .map(|item| (item.id, item.worker))
                .collect::<Vec<_>>(),
            vec![(1, true), (3, false)]
        );
        assert_eq!(state.agenda.len(), 3);
        assert_eq!(state.agenda[0].question, "q1 refined?");
        assert_eq!(state.agenda[0].status, QuestionStatus::Open);
        assert_eq!(state.agenda[0].findings.len(), 1);
        assert_eq!(state.agenda[1].status, QuestionStatus::Unresolved);
        assert_eq!(state.agenda[2].id, 3);
        assert_eq!(state.agenda[2].question, "q3?");
        assert!(state.stop_reasons.is_empty());
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_failed_follow_up_pass_records_the_reason_and_enters_synthesis() {
        crate::util::test::init_test_stores().await;
        let _policy =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let mut state = ResearchState::fresh();
        state.stage = Stage::FollowUp;
        state.round = 1;
        state
            .agenda
            .push(agenda_item(1, "open?", QuestionStatus::Open));
        let mut answered = agenda_item(2, "settled?", QuestionStatus::Answered);
        answered.findings.push(Finding {
            text: "fact".to_string(),
            source: "https://a".to_string(),
        });
        state.agenda.push(answered);
        let (conv, row) = research_run_fixture(&state, "follow-up-failure").await;

        let fake = std::sync::Arc::new(
            crate::util::test::FakeProvider::new()
                .err(crate::retry::FailureClass::Transport, "provider down")
                .err(crate::retry::FailureClass::Transport, "provider down")
                .err(crate::retry::FailureClass::Transport, "provider down"),
        );
        let _guard = crate::util::test::install_fake_provider(fake);

        let outcome = deep_follow_up(&conv, &row, &mut state).await.unwrap();
        assert!(matches!(outcome, Outcome::Pending));
        assert_eq!(state.stage, Stage::Synthesis);
        assert!(state.queue.is_empty());
        assert_eq!(state.agenda.len(), 2);
        assert_eq!(state.agenda[0].status, QuestionStatus::Unresolved);
        assert_eq!(state.agenda[0].reason.as_deref(), Some("not investigated"));
        assert_eq!(state.agenda[1].status, QuestionStatus::Answered);
        assert_eq!(state.agenda[1].findings.len(), 1);
        assert_eq!(state.stop_reasons.len(), 1);
        assert!(
            state.stop_reasons[0].starts_with("what-else-to-research failed:"),
            "{:?}",
            state.stop_reasons
        );
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn malformed_follow_up_replies_fail_the_step_instead_of_closing_research() {
        crate::util::test::init_test_stores().await;
        let _policy =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        for (i, reply) in [
            r#"{"follow_up": [{"question": "renamed key?"}]}"#,
            r#"{"follow_ups": [{"id": 1}]}"#,
            r#"{"follow_ups": [{"question": ""}]}"#,
            r#"{"follow_ups": [{"question": "a"},{"question": "b"},{"question": "c"},{"question": "d"}]}"#,
        ]
        .into_iter()
        .enumerate()
        {
            let mut state = ResearchState::fresh();
            state.stage = Stage::FollowUp;
            state.round = 1;
            state
                .agenda
                .push(agenda_item(1, "open?", QuestionStatus::Open));
            let (conv, row) =
                research_run_fixture(&state, &format!("follow-up-malformed-{i}")).await;

            let fake = std::sync::Arc::new(
                crate::util::test::FakeProvider::new()
                    .ok(reply)
                    .ok(reply)
                    .ok(reply),
            );
            let _guard = crate::util::test::install_fake_provider(fake);

            let outcome = deep_follow_up(&conv, &row, &mut state).await.unwrap();
            assert!(matches!(outcome, Outcome::Pending));
            assert_eq!(state.stage, Stage::Synthesis, "accepted {reply}");
            assert_eq!(state.agenda.len(), 1, "no follow-up was applied: {reply}");
            assert_eq!(state.agenda[0].question, "open?", "agenda changed: {reply}");
            assert!(state.queue.is_empty(), "{reply}");
            assert_eq!(state.stop_reasons.len(), 1, "{reply}");
            assert!(
                state.stop_reasons[0].starts_with("what-else-to-research failed:"),
                "{:?}",
                state.stop_reasons
            );
        }
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_valid_empty_follow_up_list_closes_research_without_degrading() {
        crate::util::test::init_test_stores().await;
        let _policy =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let mut state = ResearchState::fresh();
        state.stage = Stage::FollowUp;
        state.round = 1;
        state
            .agenda
            .push(agenda_item(1, "open?", QuestionStatus::Open));
        let (conv, row) = research_run_fixture(&state, "follow-up-sufficient").await;

        let fake = std::sync::Arc::new(
            crate::util::test::FakeProvider::new()
                .ok(r#"{"follow_ups": [], "note": "extra keys are tolerated"}"#),
        );
        let _guard = crate::util::test::install_fake_provider(fake.clone());

        let outcome = deep_follow_up(&conv, &row, &mut state).await.unwrap();
        assert!(matches!(outcome, Outcome::Pending));
        assert_eq!(state.stage, Stage::Synthesis);
        assert!(state.stop_reasons.is_empty());
        assert_eq!(state.agenda[0].status, QuestionStatus::Unresolved);
        assert_eq!(state.agenda[0].reason.as_deref(), Some("not investigated"));
        assert_eq!(fake.request_fingerprints.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_blank_synthesis_answer_falls_back_to_the_deterministic_report() {
        crate::util::test::init_test_stores().await;
        let mut state = ResearchState::fresh();
        state.stage = Stage::Synthesis;
        let mut answered = agenda_item(1, "Q1?", QuestionStatus::Answered);
        answered.findings.push(Finding {
            text: "fact".to_string(),
            source: "https://a".to_string(),
        });
        state.agenda.push(answered);
        let (conv, row) = research_run_fixture(&state, "synthesis-blank").await;
        let conn = &crate::session::store().conn;

        let outcome = deep_synthesis(&conv, &row, &mut state).await.unwrap();
        assert!(matches!(outcome, Outcome::Pending));
        assert_eq!(state.slots.len(), 1);
        let rows = agent_messages::slot_rows(conn, row.id, 0).await.unwrap();
        assert_eq!(rows.len(), 1);
        complete_slot_row(conn, rows[0].id, " \n\t ").await;

        let outcome = deep_synthesis(&conv, &row, &mut state).await.unwrap();
        let Outcome::Done(report) = outcome else {
            panic!("a blank synthesis answer must deliver the deterministic report");
        };
        assert!(report.contains("### Q1?"), "{report}");
        assert!(report.contains("[1] https://a"), "{report}");
        assert_eq!(
            state.stop_reasons,
            vec!["synthesis returned no answer".to_string()]
        );
        assert!(
            report.contains("> Note: this run was degraded.\n> - synthesis returned no answer"),
            "{report}"
        );
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn an_old_shape_checkpoint_restarts_fresh_after_old_child_rows() {
        crate::util::test::init_test_stores().await;
        let old_work = json!({
            "research": {
                "stage": "synthesis",
                "round": 2,
                "plan": { "sub_questions": [] },
                "evidence": { "claims": [] }
            },
            "exec_dir": std::env::temp_dir().to_string_lossy(),
        });
        let (conv, row) = research_fixture_with_work(old_work, "old-checkpoint").await;
        let conn = &crate::session::store().conn;
        let admin = crate::users::ADMIN_USER_NAME;
        let old_conv = crate::conversations::create(
            &crate::conversations::NewConversation::new(crate::conversations::Kind::RunAgent)
                .role("analyst")
                .workspace(conv.workspace.clone())
                .account(admin),
        )
        .await
        .unwrap();
        let tx = conn.begin_tx().await.unwrap();
        let old_id = agent_messages::insert_tx(
            &tx,
            &crate::agent_messages::NewMessage::new(
                old_conv.id.clone(),
                conv.id.clone(),
                "old slot",
            )
            .parent(Some(row.id))
            .step(Some(4))
            .request(true)
            .workspace(conv.workspace.clone())
            .account(admin),
        )
        .await
        .unwrap()
        .unwrap();
        tx.execute(
            "UPDATE messages SET status = 'done', answer = ?1, finished_at = ?2 WHERE id = ?3",
            crate::db::params!["old answer", crate::db::now().as_str(), old_id],
        )
        .await
        .unwrap();
        tx.commit().await.unwrap();

        let outcome = run_deep(&conv, &row).await.unwrap();
        assert!(matches!(outcome, Outcome::Pending));
        let saved = agent_messages::get(conn, row.id).await.unwrap().unwrap();
        let checkpoint = ResearchState::from_work(&saved.work).expect("fresh checkpoint");
        assert_eq!(checkpoint.stage, Stage::Planning);
        assert!(checkpoint.agenda.is_empty());
        assert_eq!(checkpoint.next_step, 6);
        assert_eq!(checkpoint.slots.len(), 1);
        assert_eq!(checkpoint.slots[0].slot.step, 5);
        assert!(checkpoint.slots[0].slot.task.contains("the question"));

        let old_rows = agent_messages::slot_rows(conn, row.id, 4).await.unwrap();
        assert_eq!(old_rows.len(), 1);
        assert_eq!(old_rows[0].id, old_id);
        assert_eq!(old_rows[0].status, agent_messages::Status::Done);
        assert_eq!(old_rows[0].answer.as_deref(), Some("old answer"));
        let new_rows = agent_messages::slot_rows(conn, row.id, 5).await.unwrap();
        assert_eq!(new_rows.len(), 1);
        assert!(new_rows[0].id != old_id);
        assert!(matches!(
            new_rows[0].status,
            agent_messages::Status::Queued | agent_messages::Status::Running
        ));
    }
}
