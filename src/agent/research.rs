//! Deep research: the stage machine, evidence accumulation and semantic passes of a deep run.
//!
//! A deep run checkpoints its whole state in `work.research`: the decomposition plan, accumulated
//! claims and weak links, gap rounds, the one-shot prototype worker, wrap-up, verification and the
//! synthesis feedback loop. Each stage places `run-agent` slots through the run engine and joins
//! them; LLM extraction passes (plan merge, gap extraction, annotation, confirmation, abstention)
//! run directly as non-agent calls through [`extract_pass`], failing open so a failed pass never
//! loses accumulated evidence.

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::agent::run_engine::{
    FindingClaim, FindingsDoc, Outcome, ResearchSlot, SlotOutcome, extraction_work, join_slot,
    parse_findings, save_checkpoint,
};
use crate::agent_messages::{self, AgentMessage};
use crate::conversations::Conversation;
use crate::util::json::{parse_fenced_json, try_repair_json};

/// The most sub-questions one decomposition may carry.
const MAX_SUB_QUESTIONS: usize = 6;
/// How many gap rounds deep research runs before wrap-up and synthesis.
const MAX_GAP_ROUNDS: usize = 2;
/// How many gaps each gap round dispatches, by round index.
const GAP_ROUND_WIDTHS: &[usize] = &[4, 3];
/// The synthesis answer's target character band.
const SYNTHESIS_MIN_CHARS: usize = 800;
const SYNTHESIS_MAX_CHARS: usize = 2400;
/// How many synthesis slots a run may place before falling back to the evidence.
const SYNTHESIS_MAX_ATTEMPTS: usize = 3;
/// How many claims the abstain pass may verify per run.
const MAX_CLAIM_VERIFICATIONS: usize = 4;
/// The `work` key of the deep research checkpoint.
const RESEARCH_WORK_KEY: &str = "research";

/// The deep research run's checkpoint, stored in `work.research`.
#[expect(clippy::struct_excessive_bools)] // independent stage flags, not one state
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ResearchState {
    /// `decompose`, `round1`, `gap`, `wrap_up` or `synthesis`.
    stage: String,
    /// Gap round index (0, 1).
    #[serde(default)]
    round: usize,
    /// Next step number to assign to a slot.
    #[serde(default)]
    next_step: i64,
    /// The current stage's slots, joined by step number.
    #[serde(default)]
    slots: Vec<ResearchSlot>,
    /// The merged decomposition plan, when decomposition succeeded.
    #[serde(default)]
    plan: Option<MergedPlan>,
    /// The claims, unanswered aspects, raw notes and weak links accumulated so far.
    #[serde(default)]
    evidence: AccumulatedEvidence,
    /// The current round's extracted gaps.
    #[serde(default)]
    gaps: Vec<Gap>,
    /// Whether the current round's gap list was extracted.
    #[serde(default)]
    gaps_extracted: bool,
    /// The prototype worker slot, while it is being joined.
    #[serde(default)]
    worker_slot: Option<ResearchSlot>,
    /// Whether the prototype worker pass was settled.
    #[serde(default)]
    worker_done: bool,
    /// The prototype worker's reports.
    #[serde(default)]
    worker_reports: Vec<String>,
    /// Whether wrap-up extraction ran.
    #[serde(default)]
    wrapped_up: bool,
    /// Whether claim verification ran.
    #[serde(default)]
    verified: bool,
    /// How many synthesis slots were placed.
    #[serde(default)]
    synthesis_attempts: usize,
    /// Feedback appended to the next synthesis attempt.
    #[serde(default)]
    synthesis_feedback: Option<String>,
    /// The last short synthesis answer kept for fallback.
    #[serde(default)]
    synthesis_short: Option<String>,
    /// Whether a below-target synthesis answer already asked for more.
    #[serde(default)]
    synthesis_asked_more: bool,
}

/// The legacy fields an older checkpoint may carry; absorbed into `evidence` on load.
#[derive(Default, Deserialize)]
struct LegacyCheckpoint {
    #[serde(default)]
    findings: Vec<String>,
    #[serde(default)]
    open_questions: Vec<String>,
}

impl ResearchState {
    fn new() -> Self {
        Self {
            stage: "decompose".to_string(),
            round: 0,
            next_step: 0,
            slots: Vec::new(),
            plan: None,
            evidence: AccumulatedEvidence::default(),
            gaps: Vec::new(),
            gaps_extracted: false,
            worker_slot: None,
            worker_done: false,
            worker_reports: Vec::new(),
            wrapped_up: false,
            verified: false,
            synthesis_attempts: 0,
            synthesis_feedback: None,
            synthesis_short: None,
            synthesis_asked_more: false,
        }
    }

    #[expect(clippy::ref_option)]
    fn from_work(work: &Option<Value>) -> Option<Self> {
        let value = work.as_ref()?.get(RESEARCH_WORK_KEY)?.clone();
        let legacy: LegacyCheckpoint = serde_json::from_value(value.clone()).unwrap_or_default();
        let mut state: Self = serde_json::from_value(value).ok()?;
        state.migrate(legacy);
        Some(state)
    }

    /// Absorb a legacy checkpoint into `evidence` without LLM calls.
    fn migrate(&mut self, legacy: LegacyCheckpoint) {
        for finding in legacy.findings {
            absorb_answer(&mut self.evidence, &finding, None);
        }
        for question in legacy.open_questions {
            push_unique_text(&mut self.evidence.unanswered, &question);
        }
    }

    fn next_step(&mut self) -> i64 {
        let step = self.next_step;
        self.next_step += 1;
        step
    }
}

/// The merged decomposition plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct MergedPlan {
    #[serde(default)]
    sub_questions: Vec<MergedSubQuestion>,
    #[serde(default)]
    dropped: Vec<DroppedSubQuestion>,
}

/// One merged direction, resolved from the plan items it cites.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct MergedSubQuestion {
    from_id: usize,
    #[serde(default)]
    also_ids: Vec<usize>,
    #[serde(default)]
    question: String,
    #[serde(default)]
    evidence_needed: String,
    #[serde(default)]
    risk: String,
}

/// One plan item the merge dropped as a genuine duplicate.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct DroppedSubQuestion {
    id: usize,
}

/// One analyst's decomposition plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct DecompositionPlan {
    #[serde(default)]
    sub_questions: Vec<SubQuestion>,
}

/// One sub-question of a decomposition plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct SubQuestion {
    #[serde(default)]
    question: String,
    #[serde(default)]
    evidence_needed: String,
    #[serde(default)]
    risk: String,
}

/// One gap a fresh analyst could still hunt for.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Gap {
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default)]
    item: String,
    #[serde(default)]
    traces_to: usize,
}

/// The gap extraction's answer.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct GapList {
    #[serde(default)]
    gaps: Vec<Gap>,
}

/// Everything the run has accumulated: claims, unanswered aspects, raw notes, weak links and
/// verifications. A claim's stable id is its index in `claims`, which only ever grows.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct AccumulatedEvidence {
    #[serde(default)]
    claims: Vec<FindingClaim>,
    #[serde(default)]
    unanswered: Vec<String>,
    #[serde(default)]
    raw_reports: Vec<String>,
    #[serde(default)]
    weak: WeakLinks,
    #[serde(default)]
    verifications: Vec<ClaimVerification>,
}

/// Unconfirmed duplicate/contradiction links between claim ids.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct WeakLinks {
    #[serde(default)]
    duplicates: Vec<(usize, usize)>,
    #[serde(default)]
    contradictions: Vec<(usize, usize)>,
}

/// One new claim's classification against the existing claims.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ClaimAnnotation {
    new_id: usize,
    verdict: String,
    #[serde(default)]
    existing_id: Option<usize>,
    #[serde(default)]
    contradiction: Option<String>,
}

/// The annotation pass's answer.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct AnnotationPass {
    annotations: Vec<ClaimAnnotation>,
}

/// One mutating link's confirmation verdict.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ConfirmLink {
    new_id: usize,
    verdict: String,
}

/// The confirmation pass's answer.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ConfirmPass {
    #[serde(default)]
    links: Vec<ConfirmLink>,
}

/// One claim's abstain-pass verdict.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ClaimVerification {
    claim: String,
    verdict: String,
    reason: String,
}

/// The abstain pass's answer for one claim.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct AbstainVerdict {
    verdict: String,
    reason: String,
}

/// Normalized text used for dedup comparisons.
fn normalize_text(text: &str) -> String {
    crate::util::one_line(text).to_lowercase()
}

/// `high` > `medium` > anything else, case-sensitive.
fn max_confidence(a: &str, b: &str) -> String {
    fn rank(value: &str) -> u8 {
        match value {
            "high" => 2,
            "medium" => 1,
            _ => 0,
        }
    }
    if rank(a) >= rank(b) {
        a.to_string()
    } else {
        b.to_string()
    }
}

fn push_unique_text(target: &mut Vec<String>, text: &str) {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return;
    }
    let key = normalize_text(trimmed);
    if target.iter().any(|seen| normalize_text(seen) == key) {
        return;
    }
    target.push(trimmed.to_string());
}

/// One direct orchestrator extraction pass, registered as a non-agent call.
async fn extract_pass<T: DeserializeOwned + Send>(
    ws_name: &str,
    purpose: &'static str,
    prompt: &str,
    validate: Option<&crate::ExtractionValidator<T>>,
    parent: Option<crate::work_unit::WorkUnit>,
) -> anyhow::Result<T> {
    let _call = crate::agent::registry::NON_AGENT_CALLS.register(purpose, ws_name, parent, false);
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
        validate,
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
    let mut state = ResearchState::from_work(&row.work).unwrap_or_else(ResearchState::new);
    match state.stage.as_str() {
        "decompose" => deep_decompose(conv, row, &exec_dir, &mut state).await,
        "round1" => deep_round1(conv, row, &exec_dir, &mut state).await,
        "gap" => deep_gap(conv, row, &exec_dir, &mut state).await,
        "wrap_up" => deep_wrap_up(conv, row, &mut state).await,
        _ => deep_synthesis(conv, row, &mut state).await,
    }
}

fn workspace_name(conv: &Conversation, row: &AgentMessage) -> String {
    if conv.workspace.is_empty() {
        row.workspace.clone()
    } else {
        conv.workspace.clone()
    }
}

fn research_parent(conv: &Conversation, row: &AgentMessage) -> crate::work_unit::WorkUnit {
    crate::work_unit::WorkUnit::Research {
        id: conv.id.clone(),
        label: row.text.clone(),
    }
}

/// What joining a batch of slots produced.
enum SlotsOutcome {
    Pending,
    Stopped,
    Settled(Vec<String>),
}

/// Join all slots of a stage; failed slots are logged and ignored, pending/stopped propagate.
async fn join_slots(
    row: &AgentMessage,
    conv: &Conversation,
    slots: &[ResearchSlot],
    label: &str,
) -> anyhow::Result<SlotsOutcome> {
    let mut answers = Vec::new();
    let mut pending = false;
    for slot in slots {
        match join_slot(row, conv, slot).await? {
            SlotOutcome::Pending => pending = true,
            SlotOutcome::Stopped => return Ok(SlotsOutcome::Stopped),
            SlotOutcome::Done { answer, .. } => answers.push(answer),
            SlotOutcome::Failed => {
                tracing::warn!(
                    row = row.id,
                    step = slot.step,
                    stage = label,
                    "Research engine: slot failed; continuing without it"
                );
            }
        }
    }
    if pending {
        Ok(SlotsOutcome::Pending)
    } else {
        Ok(SlotsOutcome::Settled(answers))
    }
}

/// Absorb a structured findings doc into the evidence; claims go to `pending` for the annotation
/// pass, or straight into `claims` when there is none.
fn absorb_findings_doc(
    evidence: &mut AccumulatedEvidence,
    doc: FindingsDoc,
    mut pending: Option<&mut Vec<FindingClaim>>,
) {
    for claim in doc.claims {
        if claim.claim.trim().is_empty() {
            continue;
        }
        if let Some(pending) = pending.as_deref_mut() {
            pending.push(claim);
        } else {
            evidence.claims.push(claim);
        }
    }
    for question in doc.unanswered {
        push_unique_text(&mut evidence.unanswered, &question);
    }
}

/// Absorb one round answer into the evidence: structured findings when they parse, the raw answer
/// otherwise.
fn absorb_answer(
    evidence: &mut AccumulatedEvidence,
    answer: &str,
    pending: Option<&mut Vec<FindingClaim>>,
) {
    if let Some(doc) = parse_findings(answer) {
        absorb_findings_doc(evidence, doc, pending);
    } else {
        let trimmed = answer.trim();
        if !trimmed.is_empty() && !evidence.raw_reports.iter().any(|seen| seen == trimmed) {
            evidence.raw_reports.push(trimmed.to_string());
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Decompose
// ---------------------------------------------------------------------------------------------

fn decompose_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "sub_questions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "question": { "type": "string" },
                        "evidence_needed": { "type": "string" },
                        "risk": { "type": "string", "enum": ["low", "medium", "high"] }
                    },
                    "required": ["question", "evidence_needed", "risk"],
                    "additionalProperties": false
                }
            }
        },
        "required": ["sub_questions"],
        "additionalProperties": false
    })
}

fn decompose_task(question: &str, exec_dir: &str) -> String {
    let max = MAX_SUB_QUESTIONS.to_string();
    let template = crate::prompt::load_prompt("research/decompose.md");
    crate::prompt::substitute(
        &template,
        &[
            ("{{question}}", question),
            ("{{run_root}}", exec_dir),
            ("{{max_questions}}", &max),
        ],
    )
}

fn decompose_slots(state: &mut ResearchState, question: &str, exec_dir: &str) -> Vec<ResearchSlot> {
    let task = decompose_task(question, exec_dir);
    let work = extraction_work(&decompose_schema(), "extraction/decompose.md", true);
    (0..2)
        .map(|_| {
            let step = state.next_step();
            ResearchSlot {
                step,
                role: "analyst".to_string(),
                task: task.clone(),
                work: Some(work.clone()),
                workspace: None,
            }
        })
        .collect()
}

fn parse_plan(answer: &str) -> Option<DecompositionPlan> {
    if let Ok(plan) = parse_fenced_json::<DecompositionPlan>(answer) {
        return Some(plan);
    }
    let start = answer.find('{')?;
    let end = answer.rfind('}')?;
    let slice = answer.get(start..=end)?;
    serde_json::from_str(slice)
        .ok()
        .or_else(|| try_repair_json(slice))
}

fn parse_plans(answers: &[String]) -> (Vec<DecompositionPlan>, usize) {
    let mut plans = Vec::new();
    let mut failed = 0usize;
    for answer in answers {
        match parse_plan(answer) {
            Some(mut plan) => {
                plan.sub_questions
                    .retain(|sub_question| !sub_question.question.trim().is_empty());
                if plan.sub_questions.is_empty() {
                    failed += 1;
                } else {
                    plans.push(plan);
                }
            }
            None => failed += 1,
        }
    }
    (plans, failed)
}

fn flat_items(plans: &[DecompositionPlan]) -> Vec<&SubQuestion> {
    plans
        .iter()
        .flat_map(|plan| plan.sub_questions.iter())
        .collect()
}

fn merge_task(question: &str, plans: &[DecompositionPlan]) -> String {
    let mut lines = Vec::new();
    for (id, item) in flat_items(plans).into_iter().enumerate() {
        lines.push(format!(
            "- {id}: {} [evidence: {}, risk: {}]",
            item.question.trim(),
            item.evidence_needed.trim(),
            item.risk.trim()
        ));
    }
    let plans_text = lines.join("\n");
    let max = MAX_SUB_QUESTIONS.to_string();
    let template = crate::prompt::load_prompt("research/decompose_merge.md");
    crate::prompt::substitute(
        &template,
        &[
            ("{{question}}", question),
            ("{{plans}}", &plans_text),
            ("{{max_questions}}", &max),
        ],
    )
}

fn validate_merged_plan(
    plan: &MergedPlan,
    plans: &[DecompositionPlan],
    max: usize,
) -> Result<(), String> {
    let total = flat_items(plans).len();
    if plan.sub_questions.is_empty() {
        return Err("the merged plan has no sub-questions".to_string());
    }
    if plan.sub_questions.len() > max {
        return Err(format!(
            "the merged plan has {} sub-questions (max {max})",
            plan.sub_questions.len()
        ));
    }
    let mut seen = vec![false; total];
    for entry in &plan.sub_questions {
        for id in std::iter::once(entry.from_id).chain(entry.also_ids.iter().copied()) {
            if id >= total {
                return Err(format!("item id {id} is out of range (0..{total})"));
            }
            if seen[id] {
                return Err(format!("item id {id} is covered more than once"));
            }
            seen[id] = true;
        }
    }
    for dropped in &plan.dropped {
        let id = dropped.id;
        if id >= total {
            return Err(format!("dropped item id {id} is out of range (0..{total})"));
        }
        if seen[id] {
            return Err(format!("item id {id} is covered more than once"));
        }
        seen[id] = true;
    }
    if let Some(missing) = seen.iter().position(|covered| !covered) {
        return Err(format!("item id {missing} was silently dropped"));
    }
    Ok(())
}

fn resolve_merged_plan_ids(plan: &mut MergedPlan, plans: &[DecompositionPlan]) {
    let items = flat_items(plans);
    for entry in &mut plan.sub_questions {
        let mut questions: Vec<String> = Vec::new();
        let mut evidence: Vec<String> = Vec::new();
        let mut risk = String::new();
        for id in std::iter::once(entry.from_id).chain(entry.also_ids.iter().copied()) {
            let Some(item) = items.get(id) else {
                continue;
            };
            push_unique_text(&mut questions, &item.question);
            push_unique_text(&mut evidence, &item.evidence_needed);
            let item_risk = item.risk.trim();
            risk = if risk.is_empty() {
                item_risk.to_string()
            } else {
                max_confidence(&risk, item_risk)
            };
        }
        entry.question = questions.join("; ");
        entry.evidence_needed = evidence.join("; ");
        entry.risk = risk;
    }
}

fn concatenated_plan(plans: &[DecompositionPlan]) -> MergedPlan {
    let mut merged = MergedPlan {
        sub_questions: Vec::new(),
        dropped: Vec::new(),
    };
    let mut seen: Vec<String> = Vec::new();
    let mut id = 0usize;
    for plan in plans {
        for item in &plan.sub_questions {
            let from_id = id;
            id += 1;
            let key = normalize_text(&item.question);
            if key.is_empty() || seen.contains(&key) {
                continue;
            }
            seen.push(key);
            if merged.sub_questions.len() >= MAX_SUB_QUESTIONS {
                continue;
            }
            merged.sub_questions.push(MergedSubQuestion {
                from_id,
                also_ids: Vec::new(),
                question: item.question.trim().to_string(),
                evidence_needed: item.evidence_needed.trim().to_string(),
                risk: item.risk.trim().to_string(),
            });
        }
    }
    merged
}

async fn deep_decompose(
    conv: &Conversation,
    row: &AgentMessage,
    exec_dir: &str,
    state: &mut ResearchState,
) -> anyhow::Result<Outcome> {
    if state.slots.is_empty() {
        let slots = decompose_slots(state, &row.text, exec_dir);
        state.slots.extend(slots);
        save_checkpoint(row.id, row.work.as_ref(), RESEARCH_WORK_KEY, state).await?;
    }
    let slots = state.slots.clone();
    let answers = match join_slots(row, conv, &slots, "decompose").await? {
        SlotsOutcome::Pending => return Ok(Outcome::Pending),
        SlotsOutcome::Stopped => return Ok(Outcome::Stopped),
        SlotsOutcome::Settled(answers) => answers,
    };
    let (plans, failed) = parse_plans(&answers);
    if failed > 0 {
        tracing::warn!(
            row = row.id,
            failed,
            valid = plans.len(),
            "Research engine: some decomposition plans were invalid"
        );
    }
    if plans.is_empty() {
        state.plan = None;
        state.stage = "round1".to_string();
        state.slots.clear();
        save_checkpoint(row.id, row.work.as_ref(), RESEARCH_WORK_KEY, state).await?;
        return Ok(Outcome::Pending);
    }
    let ws_name = workspace_name(conv, row);
    let parent = Some(research_parent(conv, row));
    let prompt = merge_task(&row.text, &plans);
    let captured = plans.clone();
    let validator =
        move |candidate: &MergedPlan| validate_merged_plan(candidate, &captured, MAX_SUB_QUESTIONS);
    let merged = match extract_pass::<MergedPlan>(
        &ws_name,
        "decompose_merge",
        &prompt,
        Some(&validator),
        parent,
    )
    .await
    {
        Ok(mut merged) => {
            resolve_merged_plan_ids(&mut merged, &plans);
            merged
        }
        Err(e) => {
            tracing::warn!(
                workspace = %ws_name,
                error = %e,
                "Research engine: plan merge failed — using the unmerged plans"
            );
            concatenated_plan(&plans)
        }
    };
    state.plan = Some(merged);
    state.stage = "round1".to_string();
    state.slots.clear();
    save_checkpoint(row.id, row.work.as_ref(), RESEARCH_WORK_KEY, state).await?;
    Ok(Outcome::Pending)
}

// ---------------------------------------------------------------------------------------------
// Round 1 and gap rounds
// ---------------------------------------------------------------------------------------------

fn research_findings_schema() -> Value {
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
                    "required": ["claim", "source", "contradictions"],
                    "additionalProperties": false
                }
            },
            "unanswered": { "type": "array", "items": { "type": "string" } }
        },
        "required": ["claims", "unanswered"],
        "additionalProperties": false
    })
}

fn research_findings_work() -> Value {
    extraction_work(&research_findings_schema(), "research/findings.md", true)
}

fn round1_task(
    question: &str,
    sub_question: &str,
    evidence_needed: &str,
    exec_dir: &str,
) -> String {
    let template = crate::prompt::load_prompt("research/round1.md");
    crate::prompt::substitute(
        &template,
        &[
            ("{{question}}", question),
            ("{{sub_question}}", sub_question),
            ("{{evidence_needed}}", evidence_needed),
            ("{{run_root}}", exec_dir),
        ],
    )
}

fn round1_slots(state: &mut ResearchState, question: &str, exec_dir: &str) -> Vec<ResearchSlot> {
    let work = research_findings_work();
    let sub_questions: Vec<(String, String)> = match state.plan.as_ref() {
        Some(plan) if !plan.sub_questions.is_empty() => plan
            .sub_questions
            .iter()
            .map(|item| {
                (
                    item.question.trim().to_string(),
                    item.evidence_needed.trim().to_string(),
                )
            })
            .collect(),
        _ => vec![(
            question.to_string(),
            "primary sources and concrete facts".to_string(),
        )],
    };
    sub_questions
        .into_iter()
        .map(|(sub_question, evidence_needed)| {
            let task = round1_task(question, &sub_question, &evidence_needed, exec_dir);
            let step = state.next_step();
            ResearchSlot {
                step,
                role: "analyst".to_string(),
                task,
                work: Some(work.clone()),
                workspace: None,
            }
        })
        .collect()
}

async fn deep_round1(
    conv: &Conversation,
    row: &AgentMessage,
    exec_dir: &str,
    state: &mut ResearchState,
) -> anyhow::Result<Outcome> {
    if state.slots.is_empty() {
        let slots = round1_slots(state, &row.text, exec_dir);
        state.slots.extend(slots);
        save_checkpoint(row.id, row.work.as_ref(), RESEARCH_WORK_KEY, state).await?;
    }
    let slots = state.slots.clone();
    let answers = match join_slots(row, conv, &slots, "round1").await? {
        SlotsOutcome::Pending => return Ok(Outcome::Pending),
        SlotsOutcome::Stopped => return Ok(Outcome::Stopped),
        SlotsOutcome::Settled(answers) => answers,
    };
    let ws_name = workspace_name(conv, row);
    let mut pending = Vec::new();
    for answer in answers {
        absorb_answer(&mut state.evidence, &answer, Some(&mut pending));
    }
    annotate_round(
        &ws_name,
        &mut state.evidence,
        pending,
        Some(research_parent(conv, row)),
    )
    .await;
    state.stage = "gap".to_string();
    state.round = 0;
    state.gaps_extracted = false;
    state.worker_done = false;
    state.slots.clear();
    save_checkpoint(row.id, row.work.as_ref(), RESEARCH_WORK_KEY, state).await?;
    Ok(Outcome::Pending)
}

fn gap_plan_text(state: &ResearchState, question: &str) -> (String, usize) {
    match state.plan.as_ref() {
        Some(plan) if !plan.sub_questions.is_empty() => {
            let text = plan
                .sub_questions
                .iter()
                .enumerate()
                .map(|(i, item)| format!("{i}: {}", item.question.trim()))
                .collect::<Vec<_>>()
                .join("\n");
            (text, plan.sub_questions.len())
        }
        _ => (format!("0: {}", question.trim()), 1),
    }
}

fn gap_extract_task(question: &str, plan_text: &str, evidence: &str) -> String {
    let template = crate::prompt::load_prompt("research/gap_extract.md");
    crate::prompt::substitute(
        &template,
        &[
            ("{{question}}", question),
            ("{{plan}}", plan_text),
            ("{{evidence}}", evidence),
        ],
    )
}

fn validate_gap_list(list: &GapList, plan_len: usize) -> Result<(), String> {
    for gap in &list.gaps {
        if gap.traces_to >= plan_len {
            return Err(format!(
                "traces_to {} is out of range (0..{plan_len})",
                gap.traces_to
            ));
        }
        if gap.item.trim().is_empty() {
            return Err("a gap has an empty item".to_string());
        }
    }
    Ok(())
}

fn fallback_gaps(open_questions: &[String]) -> Vec<Gap> {
    let mut gaps: Vec<Gap> = open_questions
        .iter()
        .map(|question| Gap {
            kind: "unanswered".to_string(),
            item: question.trim().to_string(),
            traces_to: 0,
        })
        .collect();
    gaps.push(Gap {
        kind: "unanswered".to_string(),
        item: "find new evidence the earlier rounds missed".to_string(),
        traces_to: 0,
    });
    gaps
}

fn gap_task(question: &str, gap: &Gap, exec_dir: &str) -> String {
    let gaps_text = format!("- [{}] {}", gap.kind.trim(), gap.item.trim());
    let template = crate::prompt::load_prompt("research/gap.md");
    crate::prompt::substitute(
        &template,
        &[
            ("{{question}}", question),
            ("{{gaps}}", &gaps_text),
            ("{{run_root}}", exec_dir),
        ],
    )
}

fn gap_slots(state: &mut ResearchState, question: &str, exec_dir: &str) -> Vec<ResearchSlot> {
    let width = GAP_ROUND_WIDTHS[state.round.min(GAP_ROUND_WIDTHS.len().saturating_sub(1))];
    let selected: Vec<Gap> = state.gaps.iter().take(width).cloned().collect();
    if selected.is_empty() {
        return Vec::new();
    }
    let work = research_findings_work();
    selected
        .into_iter()
        .map(|gap| {
            let task = gap_task(question, &gap, exec_dir);
            let step = state.next_step();
            ResearchSlot {
                step,
                role: "analyst".to_string(),
                task,
                work: Some(work.clone()),
                workspace: None,
            }
        })
        .collect()
}

fn worker_task(question: &str, evidence: &str, gaps: &[Gap], exec_dir: &str) -> String {
    let gaps_text = gaps
        .iter()
        .map(|gap| format!("- [{}] {}", gap.kind.trim(), gap.item.trim()))
        .collect::<Vec<_>>()
        .join("\n");
    let template = crate::prompt::load_prompt("synthesis/worker_brief.md");
    crate::prompt::substitute(
        &template,
        &[
            ("{{question}}", question),
            ("{{evidence}}", evidence),
            ("{{gaps}}", &gaps_text),
            ("{{run_root}}", exec_dir),
        ],
    )
}

fn worker_slot(state: &mut ResearchState, question: &str, exec_dir: &str) -> Option<ResearchSlot> {
    if state.gaps.is_empty() {
        return None;
    }
    let evidence = render_accumulated_evidence(&state.evidence, &state.worker_reports, true);
    let task = worker_task(question, &evidence, &state.gaps, exec_dir);
    let step = state.next_step();
    Some(ResearchSlot {
        step,
        role: "worker".to_string(),
        task,
        work: None,
        workspace: Some(exec_dir.to_string()),
    })
}

#[expect(clippy::too_many_lines)]
async fn deep_gap(
    conv: &Conversation,
    row: &AgentMessage,
    exec_dir: &str,
    state: &mut ResearchState,
) -> anyhow::Result<Outcome> {
    if !state.slots.is_empty() {
        let slots = state.slots.clone();
        let answers = match join_slots(row, conv, &slots, "gap").await? {
            SlotsOutcome::Pending => return Ok(Outcome::Pending),
            SlotsOutcome::Stopped => return Ok(Outcome::Stopped),
            SlotsOutcome::Settled(answers) => answers,
        };
        let ws_name = workspace_name(conv, row);
        let mut pending = Vec::new();
        for answer in answers {
            absorb_answer(&mut state.evidence, &answer, Some(&mut pending));
        }
        annotate_round(
            &ws_name,
            &mut state.evidence,
            pending,
            Some(research_parent(conv, row)),
        )
        .await;
        state.round += 1;
        state.slots.clear();
        state.gaps_extracted = false;
        if state.round >= MAX_GAP_ROUNDS {
            state.stage = "wrap_up".to_string();
        }
        save_checkpoint(row.id, row.work.as_ref(), RESEARCH_WORK_KEY, state).await?;
        return Ok(Outcome::Pending);
    }
    if state.round >= MAX_GAP_ROUNDS {
        state.stage = "wrap_up".to_string();
        state.slots.clear();
        save_checkpoint(row.id, row.work.as_ref(), RESEARCH_WORK_KEY, state).await?;
        return Ok(Outcome::Pending);
    }
    if !state.gaps_extracted {
        let ws_name = workspace_name(conv, row);
        let (plan_text, plan_len) = gap_plan_text(state, &row.text);
        let evidence = render_accumulated_evidence(&state.evidence, &state.worker_reports, true);
        let prompt = gap_extract_task(&row.text, &plan_text, &evidence);
        let validator = move |list: &GapList| validate_gap_list(list, plan_len);
        match extract_pass::<GapList>(
            &ws_name,
            "gap_extract",
            &prompt,
            Some(&validator),
            Some(research_parent(conv, row)),
        )
        .await
        {
            Ok(list) => state.gaps = list.gaps,
            Err(e) => {
                tracing::warn!(
                    workspace = %ws_name,
                    error = %e,
                    "Research engine: gap extraction failed — using open questions"
                );
                state.gaps = fallback_gaps(&state.evidence.unanswered);
            }
        }
        state.gaps_extracted = true;
        save_checkpoint(row.id, row.work.as_ref(), RESEARCH_WORK_KEY, state).await?;
    }
    if !state.worker_done && state.worker_slot.is_none() && !state.gaps.is_empty() {
        state.worker_slot = worker_slot(state, &row.text, exec_dir);
        save_checkpoint(row.id, row.work.as_ref(), RESEARCH_WORK_KEY, state).await?;
    }
    if let Some(slot) = state.worker_slot.clone() {
        match join_slot(row, conv, &slot).await? {
            SlotOutcome::Pending => return Ok(Outcome::Pending),
            SlotOutcome::Stopped => return Ok(Outcome::Stopped),
            SlotOutcome::Done { answer, .. } => {
                if !answer.trim().is_empty() {
                    state.worker_reports.push(answer);
                }
                state.worker_slot = None;
                state.worker_done = true;
                save_checkpoint(row.id, row.work.as_ref(), RESEARCH_WORK_KEY, state).await?;
                return Ok(Outcome::Pending);
            }
            SlotOutcome::Failed => {
                tracing::warn!(
                    row = row.id,
                    "Research engine: prototype worker failed; continuing without its report"
                );
                state.worker_slot = None;
                state.worker_done = true;
                save_checkpoint(row.id, row.work.as_ref(), RESEARCH_WORK_KEY, state).await?;
                return Ok(Outcome::Pending);
            }
        }
    }
    let slots = gap_slots(state, &row.text, exec_dir);
    if slots.is_empty() {
        state.stage = "wrap_up".to_string();
        save_checkpoint(row.id, row.work.as_ref(), RESEARCH_WORK_KEY, state).await?;
        return Ok(Outcome::Pending);
    }
    state.slots.extend(slots);
    save_checkpoint(row.id, row.work.as_ref(), RESEARCH_WORK_KEY, state).await?;
    let placed = state.slots.clone();
    if matches!(
        join_slots(row, conv, &placed, "gap").await?,
        SlotsOutcome::Stopped
    ) {
        return Ok(Outcome::Stopped);
    }
    Ok(Outcome::Pending)
}

// ---------------------------------------------------------------------------------------------
// Annotation and confirmation
// ---------------------------------------------------------------------------------------------

fn weak_hints(evidence: &AccumulatedEvidence, id: usize) -> Vec<String> {
    let mut hints = Vec::new();
    for (new_id, existing_id) in &evidence.weak.duplicates {
        if *new_id == id {
            hints.push(format!(
                "   weak: possibly duplicate of #{existing_id} (unconfirmed)"
            ));
        }
        if *existing_id == id {
            hints.push(format!(
                "   weak: possibly duplicate of #{new_id} (unconfirmed)"
            ));
        }
    }
    for (new_id, existing_id) in &evidence.weak.contradictions {
        if *new_id == id {
            hints.push(format!(
                "   weak: possibly contradicts #{existing_id} (unconfirmed)"
            ));
        }
        if *existing_id == id {
            hints.push(format!(
                "   weak: possibly contradicts #{new_id} (unconfirmed)"
            ));
        }
    }
    hints
}

fn render_existing_claims(evidence: &AccumulatedEvidence) -> String {
    let mut lines = Vec::new();
    for (i, claim) in evidence.claims.iter().enumerate() {
        lines.push(format!("{i}: {}", claim.claim.trim()));
        lines.extend(weak_hints(evidence, i));
    }
    lines.join("\n")
}

fn annotate_prompt(evidence: &AccumulatedEvidence, pending: &[FindingClaim]) -> String {
    let existing = render_existing_claims(evidence);
    let pending_text = pending
        .iter()
        .enumerate()
        .map(|(i, claim)| format!("{i}: {}", claim.claim.trim()))
        .collect::<Vec<_>>()
        .join("\n");
    let template = crate::prompt::load_prompt("research/annotate.md");
    let mut prompt = crate::prompt::substitute(
        &template,
        &[
            ("{{existing_claims}}", &existing),
            ("{{pending_claims}}", &pending_text),
        ],
    );
    prompt.push_str("\n\n");
    prompt.push_str(&crate::prompt::load_prompt("extraction/annotate.md"));
    prompt
}

fn confirm_prompt(
    evidence: &AccumulatedEvidence,
    pending: &[FindingClaim],
    mutating: &[&ClaimAnnotation],
) -> String {
    let links = mutating
        .iter()
        .map(|annotation| {
            let new_id = annotation.new_id;
            let existing_id = annotation.existing_id.unwrap_or(0);
            let new_claim = pending
                .get(new_id)
                .map_or("", |claim| claim.claim.trim());
            let confidence = pending
                .get(new_id)
                .map_or("", |claim| claim.confidence.trim());
            let existing_claim = evidence
                .claims
                .get(existing_id)
                .map_or("", |claim| claim.claim.trim());
            format!(
                "- new claim {new_id}: \"{new_claim}\" [{confidence}] ↔ existing claim {existing_id}: \"{existing_claim}\" (annotation: {})",
                annotation.verdict
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let template = crate::prompt::load_prompt("research/confirm.md");
    let mut prompt = crate::prompt::substitute(&template, &[("{{links}}", &links)]);
    prompt.push_str("\n\n");
    prompt.push_str(&crate::prompt::load_prompt("extraction/confirm.md"));
    prompt
}

fn validate_annotations(
    pass: &AnnotationPass,
    existing_len: usize,
    pending_len: usize,
) -> Result<(), String> {
    let mut ids: Vec<usize> = pass.annotations.iter().map(|a| a.new_id).collect();
    ids.sort_unstable();
    let expected: Vec<usize> = (0..pending_len).collect();
    if ids != expected {
        return Err("every new claim must be annotated exactly once".to_string());
    }
    for annotation in &pass.annotations {
        let has_note = annotation
            .contradiction
            .as_deref()
            .is_some_and(|note| !note.trim().is_empty());
        match annotation.verdict.as_str() {
            "novel" => {
                if annotation.existing_id.is_some() {
                    return Err("a novel annotation must not carry existing_id".to_string());
                }
                if has_note {
                    return Err(
                        "a novel annotation must not carry a contradiction note".to_string()
                    );
                }
            }
            "duplicate" => {
                if annotation.existing_id.is_none() {
                    return Err("a duplicate annotation requires existing_id".to_string());
                }
                if has_note {
                    return Err(
                        "a duplicate annotation must not carry a contradiction note".to_string()
                    );
                }
            }
            "contradicts" => {
                if annotation.existing_id.is_none() {
                    return Err("a contradicts annotation requires existing_id".to_string());
                }
                if !has_note {
                    return Err(
                        "a contradicts annotation requires a contradiction note".to_string()
                    );
                }
            }
            other => return Err(format!("unknown annotation verdict '{other}'")),
        }
        if let Some(id) = annotation.existing_id
            && id >= existing_len
        {
            return Err(format!(
                "existing_id {id} is out of range (0..{existing_len})"
            ));
        }
    }
    Ok(())
}

fn validate_confirm(pass: &ConfirmPass, expected: &[usize]) -> Result<(), String> {
    let mut ids: Vec<usize> = pass.links.iter().map(|link| link.new_id).collect();
    ids.sort_unstable();
    if ids != expected {
        return Err("every mutating link must be confirmed exactly once".to_string());
    }
    for link in &pass.links {
        if !matches!(link.verdict.as_str(), "confirm" | "reject") {
            return Err(format!("unknown confirmation verdict '{}'", link.verdict));
        }
    }
    Ok(())
}

/// What the confirmation pass produced.
enum ConfirmOutcome {
    /// No mutating links needed confirmation.
    None,
    Confirmed(ConfirmPass),
    Failed,
}

fn merge_claim(existing: &mut FindingClaim, new: &FindingClaim) {
    existing.confidence = max_confidence(&existing.confidence, &new.confidence);
    for contradiction in &new.contradictions {
        push_unique_text(&mut existing.contradictions, contradiction);
    }
    let mut sources: Vec<String> = existing
        .source
        .split("; ")
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(str::to_string)
        .collect();
    for part in new
        .source
        .split("; ")
        .map(str::trim)
        .filter(|p| !p.is_empty())
    {
        if !sources.iter().any(|seen| seen == part) {
            sources.push(part.to_string());
        }
    }
    existing.source = sources.join("; ");
}

fn apply_annotations(
    evidence: &mut AccumulatedEvidence,
    pass: &AnnotationPass,
    pending: &[FindingClaim],
    confirm: &ConfirmOutcome,
) {
    let confirmed: Vec<usize> = match confirm {
        ConfirmOutcome::Confirmed(conf) => conf
            .links
            .iter()
            .filter(|link| link.verdict == "confirm")
            .map(|link| link.new_id)
            .collect(),
        ConfirmOutcome::None | ConfirmOutcome::Failed => Vec::new(),
    };
    for (new_id, claim) in pending.iter().enumerate() {
        let Some(annotation) = pass
            .annotations
            .iter()
            .find(|annotation| annotation.new_id == new_id)
        else {
            continue;
        };
        let is_confirmed = confirmed.contains(&new_id);
        match annotation.verdict.as_str() {
            "novel" => {
                evidence.claims.push(claim.clone());
            }
            "duplicate" => {
                let existing_id = annotation.existing_id;
                if is_confirmed
                    && let Some(existing_id) = existing_id
                    && let Some(existing) = evidence.claims.get_mut(existing_id)
                {
                    merge_claim(existing, claim);
                    continue;
                }
                let appended = evidence.claims.len();
                evidence.claims.push(claim.clone());
                if let Some(existing_id) = existing_id {
                    evidence.weak.duplicates.push((appended, existing_id));
                }
            }
            "contradicts" => {
                let existing_id = annotation.existing_id;
                let note = annotation.contradiction.clone().unwrap_or_default();
                let appended = evidence.claims.len();
                let mut new_claim = claim.clone();
                if let Some(existing_id) = existing_id
                    && let Some(existing) = evidence.claims.get_mut(existing_id)
                {
                    push_unique_text(&mut existing.contradictions, &note);
                    let existing_text = existing.claim.trim().to_string();
                    if !existing_text.is_empty() {
                        push_unique_text(&mut new_claim.contradictions, &existing_text);
                    }
                }
                evidence.claims.push(new_claim);
                if !is_confirmed && let Some(existing_id) = existing_id {
                    evidence.weak.contradictions.push((appended, existing_id));
                }
            }
            _ => unreachable!("validator guarantees the verdict vocabulary"),
        }
    }
}

async fn annotate_round(
    ws_name: &str,
    evidence: &mut AccumulatedEvidence,
    pending: Vec<FindingClaim>,
    parent: Option<crate::work_unit::WorkUnit>,
) {
    if pending.is_empty() {
        return;
    }
    if evidence.claims.is_empty() {
        evidence.claims.extend(pending);
        return;
    }
    let existing_len = evidence.claims.len();
    let pending_len = pending.len();
    let prompt = annotate_prompt(evidence, &pending);
    let validator =
        move |pass: &AnnotationPass| validate_annotations(pass, existing_len, pending_len);
    let pass = match extract_pass::<AnnotationPass>(
        ws_name,
        "claim_annotate",
        &prompt,
        Some(&validator),
        parent.clone(),
    )
    .await
    {
        Ok(pass) => pass,
        Err(e) => {
            tracing::warn!(
                workspace = ws_name,
                error = %e,
                "Research engine: claim annotation failed — treating all new claims as novel"
            );
            evidence.claims.extend(pending);
            return;
        }
    };
    let mutating: Vec<&ClaimAnnotation> = pass
        .annotations
        .iter()
        .filter(|annotation| annotation.verdict != "novel")
        .collect();
    let confirm = if mutating.is_empty() {
        ConfirmOutcome::None
    } else {
        let prompt = confirm_prompt(evidence, &pending, &mutating);
        let mut expected: Vec<usize> = mutating.iter().map(|a| a.new_id).collect();
        expected.sort_unstable();
        let validator = move |conf: &ConfirmPass| validate_confirm(conf, &expected);
        match extract_pass::<ConfirmPass>(
            ws_name,
            "confirm_links",
            &prompt,
            Some(&validator),
            parent,
        )
        .await
        {
            Ok(conf) => ConfirmOutcome::Confirmed(conf),
            Err(e) => {
                tracing::warn!(
                    workspace = ws_name,
                    error = %e,
                    "Research engine: link confirmation failed — keeping mutating links weak"
                );
                ConfirmOutcome::Failed
            }
        }
    };
    apply_annotations(evidence, &pass, &pending, &confirm);
}

// ---------------------------------------------------------------------------------------------
// Wrap-up and verification
// ---------------------------------------------------------------------------------------------

fn wrap_up_task(question: &str, evidence: &str) -> String {
    let template = crate::prompt::load_prompt("research/wrap_up.md");
    crate::prompt::substitute(
        &template,
        &[("{{question}}", question), ("{{evidence}}", evidence)],
    )
}

fn abstain_task(claim: &str, sources: &str, contradictions: &str, evidence: &str) -> String {
    let template = crate::prompt::load_prompt("research/abstain.md");
    crate::prompt::substitute(
        &template,
        &[
            ("{{claim}}", claim),
            ("{{sources}}", sources),
            ("{{contradictions}}", contradictions),
            ("{{evidence}}", evidence),
        ],
    )
}

fn validate_abstain(verdict: &AbstainVerdict) -> Result<(), String> {
    match verdict.verdict.trim() {
        "confirm" | "refute" | "abstain" => Ok(()),
        other => Err(format!("unknown abstain verdict '{other}'")),
    }
}

fn verification_targets(evidence: &AccumulatedEvidence) -> Vec<usize> {
    let mut targets = Vec::new();
    for (i, claim) in evidence.claims.iter().enumerate() {
        if targets.len() >= MAX_CLAIM_VERIFICATIONS {
            break;
        }
        let has_contradictions = claim
            .contradictions
            .iter()
            .any(|contradiction| !contradiction.trim().is_empty());
        if has_contradictions || claim.confidence.trim() == "low" {
            targets.push(i);
        }
    }
    for (new_id, existing_id) in &evidence.weak.duplicates {
        for id in [*new_id, *existing_id] {
            if targets.len() >= MAX_CLAIM_VERIFICATIONS {
                return targets;
            }
            if id < evidence.claims.len() && !targets.contains(&id) {
                targets.push(id);
            }
        }
    }
    targets
}

async fn verify_claims(
    ws_name: &str,
    evidence: &AccumulatedEvidence,
    worker_reports: &[String],
    parent: Option<crate::work_unit::WorkUnit>,
) -> Vec<ClaimVerification> {
    let targets = verification_targets(evidence);
    if targets.is_empty() {
        return Vec::new();
    }
    let rendered = render_accumulated_evidence(evidence, worker_reports, true);
    let claims = &evidence.claims;
    let futures = targets.into_iter().map(|idx| {
        let ws_name = ws_name.to_string();
        let rendered = rendered.clone();
        let parent = parent.clone();
        let claim = claims.get(idx).cloned();
        async move {
            let claim = claim?;
            let sources = if claim.source.trim().is_empty() {
                "none".to_string()
            } else {
                claim.source.trim().to_string()
            };
            let contradictions: Vec<&str> = claim
                .contradictions
                .iter()
                .map(|value| value.trim())
                .filter(|value| !value.is_empty())
                .collect();
            let contradictions = if contradictions.is_empty() {
                "none".to_string()
            } else {
                contradictions.join("; ")
            };
            let prompt = abstain_task(claim.claim.trim(), &sources, &contradictions, &rendered);
            let validator: &crate::ExtractionValidator<AbstainVerdict> = &validate_abstain;
            match extract_pass::<AbstainVerdict>(
                &ws_name,
                "abstain_check",
                &prompt,
                Some(validator),
                parent,
            )
            .await
            {
                Ok(verdict) => Some(ClaimVerification {
                    claim: claim.claim.clone(),
                    verdict: verdict.verdict,
                    reason: verdict.reason,
                }),
                Err(e) => {
                    tracing::warn!(
                        workspace = %ws_name,
                        error = %e,
                        "Research engine: claim verification failed — claim left unverified"
                    );
                    None
                }
            }
        }
    });
    futures_util::future::join_all(futures)
        .await
        .into_iter()
        .flatten()
        .collect()
}

async fn deep_wrap_up(
    conv: &Conversation,
    row: &AgentMessage,
    state: &mut ResearchState,
) -> anyhow::Result<Outcome> {
    let ws_name = workspace_name(conv, row);
    let parent = Some(research_parent(conv, row));
    if !state.wrapped_up {
        let evidence = render_accumulated_evidence(&state.evidence, &state.worker_reports, true);
        let prompt = wrap_up_task(&row.text, &evidence);
        match extract_pass::<FindingsDoc>(
            &ws_name,
            "research_wrap_up",
            &prompt,
            None,
            parent.clone(),
        )
        .await
        {
            Ok(doc) => {
                let mut pending = Vec::new();
                absorb_findings_doc(&mut state.evidence, doc, Some(&mut pending));
                if !pending.is_empty() {
                    annotate_round(&ws_name, &mut state.evidence, pending, parent.clone()).await;
                }
            }
            Err(e) => {
                tracing::warn!(
                    workspace = %ws_name,
                    error = %e,
                    "Research engine: wrap-up extraction failed — continuing with the accumulated evidence"
                );
            }
        }
        state.wrapped_up = true;
        save_checkpoint(row.id, row.work.as_ref(), RESEARCH_WORK_KEY, state).await?;
    }
    if !state.verified {
        let verifications =
            verify_claims(&ws_name, &state.evidence, &state.worker_reports, parent).await;
        state.evidence.verifications.extend(verifications);
        state.verified = true;
        save_checkpoint(row.id, row.work.as_ref(), RESEARCH_WORK_KEY, state).await?;
    }
    state.stage = "synthesis".to_string();
    state.slots.clear();
    save_checkpoint(row.id, row.work.as_ref(), RESEARCH_WORK_KEY, state).await?;
    Ok(Outcome::Pending)
}

// ---------------------------------------------------------------------------------------------
// Synthesis
// ---------------------------------------------------------------------------------------------

fn synthesis_task(state: &ResearchState, question: &str, feedback: Option<&str>) -> String {
    let evidence = render_accumulated_evidence(&state.evidence, &state.worker_reports, false);
    let open_questions = if state.evidence.unanswered.is_empty() {
        "none".to_string()
    } else {
        state
            .evidence
            .unanswered
            .iter()
            .map(|question| format!("- {}", question.trim()))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let min = SYNTHESIS_MIN_CHARS.to_string();
    let max = SYNTHESIS_MAX_CHARS.to_string();
    let template = crate::prompt::load_prompt("research/synthesize.md");
    let mut task = crate::prompt::substitute(
        &template,
        &[
            ("{{question}}", question),
            ("{{evidence}}", &evidence),
            ("{{open_questions}}", &open_questions),
            ("{{min}}", &min),
            ("{{max}}", &max),
        ],
    );
    if let Some(feedback) = feedback {
        task.push_str("\n\n# Previous Attempt Feedback\n\n");
        task.push_str(feedback);
    }
    task
}

/// What the synthesis answer's length/emptiness judgment decided.
enum SynthesisVerdict {
    Accept(String),
    Retry(String),
    Fallback,
}

fn length_feedback(over_length: bool, chars: usize) -> String {
    let chars_text = chars.to_string();
    let min = SYNTHESIS_MIN_CHARS.to_string();
    let max = SYNTHESIS_MAX_CHARS.to_string();
    let template = if over_length {
        crate::prompt::load_prompt("research/synthesize_feedback_over_length.md")
    } else {
        crate::prompt::load_prompt("research/synthesize_feedback_below_target.md")
    };
    crate::prompt::substitute(
        &template,
        &[
            ("{{chars}}", &chars_text),
            ("{{min}}", &min),
            ("{{max}}", &max),
        ],
    )
}

fn judge_synthesis(
    answer: &str,
    evidence_chars: usize,
    attempts_left: bool,
    asked_more: &mut bool,
    short: &mut Option<String>,
) -> SynthesisVerdict {
    if answer.trim().is_empty() {
        return if attempts_left {
            let template = crate::prompt::load_prompt("research/synthesize_feedback_empty.md");
            SynthesisVerdict::Retry(template)
        } else {
            SynthesisVerdict::Fallback
        };
    }
    let chars = answer.chars().count();
    if chars > SYNTHESIS_MAX_CHARS {
        return if attempts_left {
            SynthesisVerdict::Retry(length_feedback(true, chars))
        } else {
            SynthesisVerdict::Accept(answer.to_string())
        };
    }
    if chars < SYNTHESIS_MIN_CHARS && !*asked_more && evidence_chars >= SYNTHESIS_MIN_CHARS {
        *asked_more = true;
        *short = Some(answer.to_string());
        return if attempts_left {
            SynthesisVerdict::Retry(length_feedback(false, chars))
        } else {
            SynthesisVerdict::Accept(answer.to_string())
        };
    }
    SynthesisVerdict::Accept(answer.to_string())
}

fn fallback_answer(state: &ResearchState) -> String {
    if let Some(short) = &state.synthesis_short {
        return short.clone();
    }
    let rendered = render_accumulated_evidence(&state.evidence, &state.worker_reports, false);
    if rendered.trim().is_empty() {
        "The research run gathered no usable evidence.".to_string()
    } else {
        crate::util::truncate_sandwich(&rendered, SYNTHESIS_MAX_CHARS, "fallback answer")
    }
}

async fn deep_synthesis(
    conv: &Conversation,
    row: &AgentMessage,
    state: &mut ResearchState,
) -> anyhow::Result<Outcome> {
    if !state.slots.is_empty() {
        let slot = state.slots[0].clone();
        return match join_slot(row, conv, &slot).await? {
            SlotOutcome::Pending => Ok(Outcome::Pending),
            SlotOutcome::Stopped => Ok(Outcome::Stopped),
            SlotOutcome::Failed => {
                let answer = fallback_answer(state);
                Ok(Outcome::Done(with_open_questions(
                    &answer,
                    &state.evidence.unanswered,
                )))
            }
            SlotOutcome::Done { answer, .. } => {
                state.slots.clear();
                let evidence_chars =
                    render_accumulated_evidence(&state.evidence, &state.worker_reports, false)
                        .chars()
                        .count();
                let attempts_left = state.synthesis_attempts < SYNTHESIS_MAX_ATTEMPTS;
                let verdict = judge_synthesis(
                    &answer,
                    evidence_chars,
                    attempts_left,
                    &mut state.synthesis_asked_more,
                    &mut state.synthesis_short,
                );
                match verdict {
                    SynthesisVerdict::Accept(text) => Ok(Outcome::Done(with_open_questions(
                        &text,
                        &state.evidence.unanswered,
                    ))),
                    SynthesisVerdict::Retry(feedback) => {
                        state.synthesis_feedback = Some(feedback);
                        save_checkpoint(row.id, row.work.as_ref(), RESEARCH_WORK_KEY, state)
                            .await?;
                        Ok(Outcome::Pending)
                    }
                    SynthesisVerdict::Fallback => {
                        let answer = fallback_answer(state);
                        Ok(Outcome::Done(with_open_questions(
                            &answer,
                            &state.evidence.unanswered,
                        )))
                    }
                }
            }
        };
    }
    if state.synthesis_attempts >= SYNTHESIS_MAX_ATTEMPTS {
        let answer = fallback_answer(state);
        return Ok(Outcome::Done(with_open_questions(
            &answer,
            &state.evidence.unanswered,
        )));
    }
    let feedback = state.synthesis_feedback.take();
    let task = synthesis_task(state, &row.text, feedback.as_deref());
    let step = state.next_step();
    state.slots.push(ResearchSlot {
        step,
        role: "analyst".to_string(),
        task,
        work: None,
        workspace: None,
    });
    state.synthesis_attempts += 1;
    save_checkpoint(row.id, row.work.as_ref(), RESEARCH_WORK_KEY, state).await?;
    let slot = state.slots[0].clone();
    match join_slot(row, conv, &slot).await? {
        SlotOutcome::Stopped => Ok(Outcome::Stopped),
        SlotOutcome::Pending | SlotOutcome::Done { .. } | SlotOutcome::Failed => {
            Ok(Outcome::Pending)
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------------------------

fn render_accumulated_evidence(
    evidence: &AccumulatedEvidence,
    worker_reports: &[String],
    with_unanswered: bool,
) -> String {
    let mut sections: Vec<String> = Vec::new();
    if !evidence.claims.is_empty() {
        let mut lines = Vec::new();
        for (i, claim) in evidence.claims.iter().enumerate() {
            lines.push(format!(
                "{i}. [{}] {} — source: {}",
                claim.confidence.trim(),
                claim.claim.trim(),
                claim.source.trim()
            ));
            let contradictions: Vec<&str> = claim
                .contradictions
                .iter()
                .map(|value| value.trim())
                .filter(|value| !value.is_empty())
                .collect();
            if !contradictions.is_empty() {
                lines.push(format!("   contradictions: {}", contradictions.join("; ")));
            }
            lines.extend(weak_hints(evidence, i));
        }
        sections.push(lines.join("\n"));
    }
    if !evidence.verifications.is_empty() {
        let mut lines = vec!["Claim verification:".to_string()];
        for verification in &evidence.verifications {
            lines.push(format!(
                "- [{}] {} — {}",
                verification.verdict.trim(),
                verification.claim.trim(),
                verification.reason.trim()
            ));
        }
        sections.push(lines.join("\n"));
    }
    if with_unanswered && !evidence.unanswered.is_empty() {
        let mut lines = vec!["Analysts reported these as still unanswered:".to_string()];
        for question in &evidence.unanswered {
            lines.push(format!("- {}", question.trim()));
        }
        sections.push(lines.join("\n"));
    }
    if !worker_reports.is_empty() {
        let mut lines = vec!["Prototype worker reports:".to_string()];
        for (i, report) in worker_reports.iter().enumerate() {
            lines.push(format!("### Worker report {i}\n{}", report.trim()));
        }
        sections.push(lines.join("\n"));
    }
    if !evidence.raw_reports.is_empty() {
        let mut lines = vec![
            "Raw notes from analysts whose structured extraction failed (preserve any usable content):"
                .to_string(),
        ];
        for raw in &evidence.raw_reports {
            lines.push(format!("- {}", raw.trim()));
        }
        sections.push(lines.join("\n"));
    }
    sections.join("\n\n")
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

#[cfg(test)]
mod tests {
    use super::*;

    fn claim(text: &str, source: &str, confidence: &str, contradictions: &[&str]) -> FindingClaim {
        FindingClaim {
            claim: text.to_string(),
            source: source.to_string(),
            confidence: confidence.to_string(),
            contradictions: contradictions
                .iter()
                .map(|value| (*value).to_string())
                .collect(),
        }
    }

    fn sub_question(question: &str, evidence: &str, risk: &str) -> SubQuestion {
        SubQuestion {
            question: question.to_string(),
            evidence_needed: evidence.to_string(),
            risk: risk.to_string(),
        }
    }

    #[test]
    fn research_state_round_trips_all_new_fields_through_work_json() {
        let mut state = ResearchState::new();
        state.stage = "gap".to_string();
        state.round = 1;
        state.evidence.unanswered = vec!["what is missing?".to_string()];
        state
            .evidence
            .claims
            .push(claim("X holds", "doc", "high", &["Y"]));
        state.evidence.raw_reports.push("plain prose".to_string());
        state.evidence.weak.duplicates.push((1, 0));
        state.evidence.weak.contradictions.push((1, 0));
        state.evidence.verifications.push(ClaimVerification {
            claim: "X holds".to_string(),
            verdict: "confirm".to_string(),
            reason: "doc".to_string(),
        });
        state.plan = Some(MergedPlan {
            sub_questions: vec![MergedSubQuestion {
                from_id: 0,
                also_ids: vec![1],
                question: "Q".to_string(),
                evidence_needed: "E".to_string(),
                risk: "high".to_string(),
            }],
            dropped: vec![DroppedSubQuestion { id: 2 }],
        });
        state.gaps.push(Gap {
            kind: "unanswered".to_string(),
            item: "more".to_string(),
            traces_to: 0,
        });
        state.gaps_extracted = true;
        state.worker_done = true;
        state.worker_reports.push("worker report".to_string());
        state.wrapped_up = true;
        state.verified = true;
        state.synthesis_attempts = 2;
        state.synthesis_feedback = Some("feedback".to_string());
        state.synthesis_short = Some("short".to_string());
        state.synthesis_asked_more = true;
        let step = state.next_step();
        state.worker_slot = Some(ResearchSlot {
            step,
            role: "worker".to_string(),
            task: "build".to_string(),
            work: None,
            workspace: Some("/tmp/run".to_string()),
        });
        let work = json!({
            "analysis": "deep",
            "exec_dir": "/tmp/run",
            "research": serde_json::to_value(&state).unwrap()
        });
        assert_eq!(work["analysis"], "deep");

        let restored = ResearchState::from_work(&Some(work)).unwrap();
        assert_eq!(restored.stage, "gap");
        assert_eq!(restored.round, 1);
        assert_eq!(restored.evidence.unanswered, vec!["what is missing?"]);
        assert_eq!(restored.evidence.claims.len(), 1);
        assert_eq!(restored.evidence.claims[0].confidence, "high");
        assert_eq!(restored.evidence.raw_reports, vec!["plain prose"]);
        assert_eq!(restored.evidence.weak.duplicates, vec![(1, 0)]);
        assert_eq!(restored.evidence.verifications.len(), 1);
        assert_eq!(restored.plan.as_ref().unwrap().sub_questions.len(), 1);
        assert_eq!(restored.gaps.len(), 1);
        assert!(restored.gaps_extracted);
        assert!(restored.worker_done);
        assert_eq!(restored.worker_reports, vec!["worker report"]);
        assert_eq!(
            restored.worker_slot.as_ref().unwrap().workspace.as_deref(),
            Some("/tmp/run")
        );
        assert!(restored.wrapped_up);
        assert!(restored.verified);
        assert_eq!(restored.synthesis_attempts, 2);
        assert_eq!(restored.synthesis_feedback.as_deref(), Some("feedback"));
        assert_eq!(restored.synthesis_short.as_deref(), Some("short"));
        assert!(restored.synthesis_asked_more);
        assert_eq!(restored.next_step, 1);
    }

    #[test]
    fn legacy_checkpoints_migrate_findings_and_open_questions_into_evidence() {
        let findings_json = "```json\n{\"claims\":[{\"claim\":\"X holds\",\"source\":\"doc\",\"contradictions\":[\"Y\"]}],\"unanswered\":[\"first?\",\"second?\"]}\n```";
        for stage in ["round1", "gap", "synthesis"] {
            let legacy = json!({
                "stage": stage,
                "round": 1,
                "findings": [findings_json, "plain prose", "{\"unanswered\":[\" second? \",\"third?\"]}"],
                "open_questions": ["second?", "open?"],
                "next_step": 2,
                "slots": [{
                    "step": 0,
                    "role": "analyst",
                    "task": "old task",
                    "work": null
                }],
                "verifier_placed": true,
                "verifier": {
                    "step": 1,
                    "role": "analyst",
                    "task": "old verify",
                    "work": null
                }
            });
            let work = json!({ "research": legacy });
            let state = ResearchState::from_work(&Some(work)).unwrap();
            assert_eq!(state.stage, stage);
            assert_eq!(state.evidence.claims.len(), 1);
            assert_eq!(state.evidence.claims[0].claim, "X holds");
            assert_eq!(state.evidence.claims[0].confidence, "medium");
            assert_eq!(state.evidence.raw_reports, vec!["plain prose"]);
            assert_eq!(
                state.evidence.unanswered,
                vec!["first?", "second?", "third?", "open?"]
            );
            assert_eq!(state.slots.len(), 1);
            assert_eq!(state.next_step, 2);
        }
    }

    #[test]
    fn round1_with_no_plan_uses_the_whole_question_fallback_slot() {
        let mut state = ResearchState::new();
        state.stage = "round1".to_string();
        let slots = round1_slots(&mut state, "the whole question", "/tmp/run");
        assert_eq!(slots.len(), 1);
        assert_eq!(slots[0].role, "analyst");
        assert!(slots[0].workspace.is_none());
        assert!(slots[0].work.is_some());
        assert!(slots[0].task.contains("the whole question"));
        assert!(!slots[0].task.contains("{{"));
    }

    #[test]
    fn round1_with_a_plan_places_one_analyst_slot_per_sub_question() {
        let mut state = ResearchState::new();
        state.plan = Some(MergedPlan {
            sub_questions: vec![
                MergedSubQuestion {
                    from_id: 0,
                    also_ids: Vec::new(),
                    question: "first sub-question".to_string(),
                    evidence_needed: "first evidence".to_string(),
                    risk: "low".to_string(),
                },
                MergedSubQuestion {
                    from_id: 1,
                    also_ids: Vec::new(),
                    question: "second sub-question".to_string(),
                    evidence_needed: "second evidence".to_string(),
                    risk: "high".to_string(),
                },
            ],
            dropped: Vec::new(),
        });
        let slots = round1_slots(&mut state, "the question", "/tmp/run");
        assert_eq!(slots.len(), 2);
        for slot in &slots {
            assert_eq!(slot.role, "analyst");
            assert!(slot.workspace.is_none());
            assert!(slot.work.is_some());
            assert!(slot.task.contains("the question"));
            assert!(!slot.task.contains("{{"));
        }
        assert!(slots[0].task.contains("first sub-question"));
        assert!(slots[0].task.contains("first evidence"));
        assert!(slots[1].task.contains("second sub-question"));
        assert_eq!(state.next_step, 2);
    }

    #[test]
    fn decompose_plans_parse_filter_and_count_failures() {
        let answers = vec![
            "```json\n{\"sub_questions\":[{\"question\":\"A?\",\"evidence_needed\":\"E\",\"risk\":\"low\"},{\"question\":\"  \",\"evidence_needed\":\"\",\"risk\":\"high\"}]}\n```".to_string(),
            "prose {\"sub_questions\":[{\"question\":\"B?\",\"evidence_needed\":\"F\",\"risk\":\"medium\"}]} prose".to_string(),
            "not json".to_string(),
            "{\"sub_questions\":[]}".to_string(),
        ];
        let (plans, failed) = parse_plans(&answers);
        assert_eq!(failed, 2);
        assert_eq!(plans.len(), 2);
        assert_eq!(plans[0].sub_questions.len(), 1);
        assert_eq!(plans[0].sub_questions[0].question, "A?");
        assert_eq!(plans[1].sub_questions[0].question, "B?");
    }

    #[test]
    fn merged_plan_validation_rejects_out_of_range_duplicates_silent_drops_and_over_cap() {
        let plans = vec![DecompositionPlan {
            sub_questions: vec![
                sub_question("A?", "EA", "low"),
                sub_question("B?", "EB", "medium"),
                sub_question("C?", "EC", "high"),
            ],
        }];
        let valid = MergedPlan {
            sub_questions: vec![
                MergedSubQuestion {
                    from_id: 0,
                    also_ids: vec![1],
                    question: String::new(),
                    evidence_needed: String::new(),
                    risk: String::new(),
                },
                MergedSubQuestion {
                    from_id: 2,
                    also_ids: Vec::new(),
                    question: String::new(),
                    evidence_needed: String::new(),
                    risk: String::new(),
                },
            ],
            dropped: Vec::new(),
        };
        assert!(validate_merged_plan(&valid, &plans, MAX_SUB_QUESTIONS).is_ok());

        let mut out_of_range = valid.clone();
        out_of_range.sub_questions[1].also_ids = vec![9];
        assert!(validate_merged_plan(&out_of_range, &plans, MAX_SUB_QUESTIONS).is_err());

        let mut duplicate = valid.clone();
        duplicate.sub_questions[1].also_ids = vec![1];
        assert!(validate_merged_plan(&duplicate, &plans, MAX_SUB_QUESTIONS).is_err());

        let silent_drop = MergedPlan {
            sub_questions: vec![MergedSubQuestion {
                from_id: 0,
                also_ids: vec![1],
                question: String::new(),
                evidence_needed: String::new(),
                risk: String::new(),
            }],
            dropped: Vec::new(),
        };
        assert!(validate_merged_plan(&silent_drop, &plans, MAX_SUB_QUESTIONS).is_err());

        let mut over_cap = valid.clone();
        over_cap.sub_questions = vec![
            MergedSubQuestion {
                from_id: 0,
                also_ids: Vec::new(),
                question: String::new(),
                evidence_needed: String::new(),
                risk: String::new(),
            },
            MergedSubQuestion {
                from_id: 1,
                also_ids: Vec::new(),
                question: String::new(),
                evidence_needed: String::new(),
                risk: String::new(),
            },
            MergedSubQuestion {
                from_id: 2,
                also_ids: Vec::new(),
                question: String::new(),
                evidence_needed: String::new(),
                risk: String::new(),
            },
        ];
        assert!(validate_merged_plan(&over_cap, &plans, 2).is_err());
    }

    #[test]
    fn resolve_merged_plan_ids_rebuilds_text_from_cited_items_ignoring_model_text() {
        let plans = vec![DecompositionPlan {
            sub_questions: vec![
                sub_question("A?", "EA", "low"),
                sub_question("B?", "EB", "high"),
            ],
        }];
        let mut merged = MergedPlan {
            sub_questions: vec![MergedSubQuestion {
                from_id: 0,
                also_ids: vec![1],
                question: "MODEL TEXT".to_string(),
                evidence_needed: "MODEL EVIDENCE".to_string(),
                risk: "low".to_string(),
            }],
            dropped: Vec::new(),
        };
        resolve_merged_plan_ids(&mut merged, &plans);
        let entry = &merged.sub_questions[0];
        assert_eq!(entry.question, "A?; B?");
        assert_eq!(entry.evidence_needed, "EA; EB");
        assert_eq!(entry.risk, "high");
    }

    #[test]
    fn concatenated_plan_dedups_exact_duplicates_and_caps_at_the_limit() {
        let mut items = vec![
            sub_question("Same?", "E1", "low"),
            sub_question("same?", "E2", "medium"),
        ];
        for i in 0..8 {
            items.push(sub_question(&format!("Q{i}?"), "E", "low"));
        }
        let plans = vec![
            DecompositionPlan {
                sub_questions: items[..5].to_vec(),
            },
            DecompositionPlan {
                sub_questions: items[5..].to_vec(),
            },
        ];
        let plan = concatenated_plan(&plans);
        assert_eq!(plan.sub_questions.len(), MAX_SUB_QUESTIONS);
        let texts: Vec<&str> = plan
            .sub_questions
            .iter()
            .map(|item| item.question.as_str())
            .collect();
        assert_eq!(texts[0], "Same?");
        assert!(!texts.iter().any(|text| *text == "same?"));
        assert_eq!(plan.sub_questions[0].from_id, 0);
        assert_eq!(plan.sub_questions[1].from_id, 2);
    }

    #[test]
    fn gap_list_validation_checks_traces_to_range_and_non_empty_items() {
        let valid = GapList {
            gaps: vec![Gap {
                kind: "unanswered".to_string(),
                item: "missing claim".to_string(),
                traces_to: 1,
            }],
        };
        assert!(validate_gap_list(&valid, 2).is_ok());

        let out_of_range = GapList {
            gaps: vec![Gap {
                kind: "unanswered".to_string(),
                item: "missing".to_string(),
                traces_to: 2,
            }],
        };
        assert!(validate_gap_list(&out_of_range, 2).is_err());

        let empty_item = GapList {
            gaps: vec![Gap {
                kind: "unanswered".to_string(),
                item: "  ".to_string(),
                traces_to: 0,
            }],
        };
        assert!(validate_gap_list(&empty_item, 1).is_err());
    }

    #[test]
    fn fallback_gaps_use_open_questions_plus_the_missed_evidence_sentinel() {
        let gaps = fallback_gaps(&["first?".to_string(), "second?".to_string()]);
        assert_eq!(gaps.len(), 3);
        assert_eq!(gaps[0].item, "first?");
        assert_eq!(gaps[0].kind, "unanswered");
        assert_eq!(gaps[0].traces_to, 0);
        assert_eq!(gaps[2].item, "find new evidence the earlier rounds missed");
    }

    #[test]
    fn gap_slots_respect_the_round_width_and_roles() {
        let mut state = ResearchState::new();
        state.gaps = (0..5)
            .map(|i| Gap {
                kind: "unanswered".to_string(),
                item: format!("gap {i}"),
                traces_to: 0,
            })
            .collect();
        state.round = 0;
        let slots = gap_slots(&mut state, "the question", "/tmp/run");
        assert_eq!(slots.len(), 4);
        for slot in &slots {
            assert_eq!(slot.role, "analyst");
            assert!(slot.workspace.is_none());
            assert!(slot.task.contains("the question"));
            assert!(slot.task.contains("/tmp/run"));
            assert!(!slot.task.contains("{{"));
        }
        assert!(slots[0].task.contains("gap 0"));
        state.round = 1;
        let slots = gap_slots(&mut state, "the question", "/tmp/run");
        assert_eq!(slots.len(), 3);

        state.gaps.clear();
        assert!(gap_slots(&mut state, "the question", "/tmp/run").is_empty());
    }

    #[test]
    fn worker_slot_uses_the_run_folder_and_its_report_reaches_the_evidence() {
        let mut state = ResearchState::new();
        state
            .evidence
            .claims
            .push(claim("X holds", "doc", "high", &[]));
        state.gaps.push(Gap {
            kind: "unanswered".to_string(),
            item: "gap one".to_string(),
            traces_to: 0,
        });
        let slot = worker_slot(&mut state, "the question", "/tmp/run-folder").unwrap();
        assert_eq!(slot.role, "worker");
        assert_eq!(slot.workspace.as_deref(), Some("/tmp/run-folder"));
        assert!(slot.work.is_none());
        assert!(slot.task.contains("the question"));
        assert!(slot.task.contains("X holds"));
        assert!(slot.task.contains("gap one"));
        assert!(!slot.task.contains("{{"));

        state.worker_reports.push("prototype report".to_string());
        let evidence = render_accumulated_evidence(&state.evidence, &state.worker_reports, true);
        assert!(evidence.contains("Prototype worker reports:"));
        assert!(evidence.contains("prototype report"));
        let synthesis = synthesis_task(&state, "the question", None);
        assert!(synthesis.contains("prototype report"));
        assert!(!synthesis.contains("{{"));
    }

    #[test]
    fn annotation_validation_enforces_exact_coverage_and_vocabulary() {
        let pass = AnnotationPass {
            annotations: vec![
                ClaimAnnotation {
                    new_id: 0,
                    verdict: "novel".to_string(),
                    existing_id: None,
                    contradiction: None,
                },
                ClaimAnnotation {
                    new_id: 1,
                    verdict: "duplicate".to_string(),
                    existing_id: Some(0),
                    contradiction: None,
                },
                ClaimAnnotation {
                    new_id: 2,
                    verdict: "contradicts".to_string(),
                    existing_id: Some(0),
                    contradiction: Some("conflicts".to_string()),
                },
            ],
        };
        assert!(validate_annotations(&pass, 1, 3).is_ok());

        let missing = AnnotationPass {
            annotations: pass.annotations[..2].to_vec(),
        };
        assert!(validate_annotations(&missing, 1, 3).is_err());

        let duplicate_id = AnnotationPass {
            annotations: vec![
                ClaimAnnotation {
                    new_id: 0,
                    verdict: "novel".to_string(),
                    existing_id: None,
                    contradiction: None,
                },
                ClaimAnnotation {
                    new_id: 0,
                    verdict: "novel".to_string(),
                    existing_id: None,
                    contradiction: None,
                },
            ],
        };
        assert!(validate_annotations(&duplicate_id, 1, 2).is_err());

        let bad_verdict = AnnotationPass {
            annotations: vec![ClaimAnnotation {
                new_id: 0,
                verdict: "maybe".to_string(),
                existing_id: None,
                contradiction: None,
            }],
        };
        assert!(validate_annotations(&bad_verdict, 1, 1).is_err());
    }

    #[test]
    fn annotation_validation_enforces_contradiction_note_and_existing_id_rules() {
        let missing_note = AnnotationPass {
            annotations: vec![ClaimAnnotation {
                new_id: 0,
                verdict: "contradicts".to_string(),
                existing_id: Some(0),
                contradiction: None,
            }],
        };
        assert!(validate_annotations(&missing_note, 1, 1).is_err());

        let stray_note = AnnotationPass {
            annotations: vec![ClaimAnnotation {
                new_id: 0,
                verdict: "duplicate".to_string(),
                existing_id: Some(0),
                contradiction: Some("note".to_string()),
            }],
        };
        assert!(validate_annotations(&stray_note, 1, 1).is_err());

        let missing_existing = AnnotationPass {
            annotations: vec![ClaimAnnotation {
                new_id: 0,
                verdict: "duplicate".to_string(),
                existing_id: None,
                contradiction: None,
            }],
        };
        assert!(validate_annotations(&missing_existing, 1, 1).is_err());

        let out_of_range = AnnotationPass {
            annotations: vec![ClaimAnnotation {
                new_id: 0,
                verdict: "duplicate".to_string(),
                existing_id: Some(1),
                contradiction: None,
            }],
        };
        assert!(validate_annotations(&out_of_range, 1, 1).is_err());

        let novel_with_id = AnnotationPass {
            annotations: vec![ClaimAnnotation {
                new_id: 0,
                verdict: "novel".to_string(),
                existing_id: Some(0),
                contradiction: None,
            }],
        };
        assert!(validate_annotations(&novel_with_id, 1, 1).is_err());
    }

    #[test]
    fn confirm_validation_enforces_exact_coverage_and_vocabulary() {
        let pass = ConfirmPass {
            links: vec![
                ConfirmLink {
                    new_id: 0,
                    verdict: "confirm".to_string(),
                },
                ConfirmLink {
                    new_id: 1,
                    verdict: "reject".to_string(),
                },
            ],
        };
        assert!(validate_confirm(&pass, &[0, 1]).is_ok());

        let missing = ConfirmPass {
            links: vec![pass.links[0].clone()],
        };
        assert!(validate_confirm(&missing, &[0, 1]).is_err());

        let duplicate = ConfirmPass {
            links: vec![pass.links[0].clone(), pass.links[0].clone()],
        };
        assert!(validate_confirm(&duplicate, &[0, 1]).is_err());

        let bad_verdict = ConfirmPass {
            links: vec![ConfirmLink {
                new_id: 0,
                verdict: "maybe".to_string(),
            }],
        };
        assert!(validate_confirm(&bad_verdict, &[0]).is_err());
    }

    #[test]
    fn apply_annotations_merges_confirmed_duplicates_and_keeps_unconfirmed_ones_weak() {
        let mut evidence = AccumulatedEvidence {
            claims: vec![claim("X holds", "doc1", "low", &["old contradiction"])],
            ..AccumulatedEvidence::default()
        };
        let pending = vec![claim("X holds!", "doc2", "high", &["new contradiction"])];
        let pass = AnnotationPass {
            annotations: vec![ClaimAnnotation {
                new_id: 0,
                verdict: "duplicate".to_string(),
                existing_id: Some(0),
                contradiction: None,
            }],
        };
        let confirm = ConfirmOutcome::Confirmed(ConfirmPass {
            links: vec![ConfirmLink {
                new_id: 0,
                verdict: "confirm".to_string(),
            }],
        });
        apply_annotations(&mut evidence, &pass, &pending, &confirm);
        assert_eq!(evidence.claims.len(), 1);
        assert_eq!(evidence.claims[0].confidence, "high");
        assert_eq!(evidence.claims[0].source, "doc1; doc2");
        assert_eq!(
            evidence.claims[0].contradictions,
            vec!["old contradiction", "new contradiction"]
        );
        assert!(evidence.weak.duplicates.is_empty());

        let mut evidence = AccumulatedEvidence {
            claims: vec![claim("X holds", "doc1", "low", &[])],
            ..AccumulatedEvidence::default()
        };
        let confirm = ConfirmOutcome::Confirmed(ConfirmPass {
            links: vec![ConfirmLink {
                new_id: 0,
                verdict: "reject".to_string(),
            }],
        });
        apply_annotations(&mut evidence, &pass, &pending, &confirm);
        assert_eq!(evidence.claims.len(), 2);
        assert_eq!(evidence.weak.duplicates, vec![(1, 0)]);

        let mut evidence = AccumulatedEvidence {
            claims: vec![claim("X holds", "doc1", "medium", &[])],
            ..AccumulatedEvidence::default()
        };
        apply_annotations(&mut evidence, &pass, &pending, &ConfirmOutcome::Failed);
        assert_eq!(evidence.weak.duplicates, vec![(1, 0)]);
    }

    #[test]
    fn apply_annotations_links_contradictions_both_ways_and_marks_unconfirmed() {
        let mut evidence = AccumulatedEvidence {
            claims: vec![claim("X holds", "doc1", "medium", &[])],
            ..AccumulatedEvidence::default()
        };
        let pending = vec![claim("X does not hold", "doc2", "medium", &[])];
        let pass = AnnotationPass {
            annotations: vec![ClaimAnnotation {
                new_id: 0,
                verdict: "contradicts".to_string(),
                existing_id: Some(0),
                contradiction: Some("sources disagree".to_string()),
            }],
        };
        let confirm = ConfirmOutcome::Confirmed(ConfirmPass {
            links: vec![ConfirmLink {
                new_id: 0,
                verdict: "confirm".to_string(),
            }],
        });
        apply_annotations(&mut evidence, &pass, &pending, &confirm);
        assert_eq!(evidence.claims.len(), 2);
        assert_eq!(evidence.claims[0].contradictions, vec!["sources disagree"]);
        assert_eq!(evidence.claims[1].contradictions, vec!["X holds"]);
        assert!(evidence.weak.contradictions.is_empty());

        let mut evidence = AccumulatedEvidence {
            claims: vec![claim("X holds", "doc1", "medium", &[])],
            ..AccumulatedEvidence::default()
        };
        let confirm = ConfirmOutcome::Confirmed(ConfirmPass {
            links: vec![ConfirmLink {
                new_id: 0,
                verdict: "reject".to_string(),
            }],
        });
        apply_annotations(&mut evidence, &pass, &pending, &confirm);
        assert_eq!(evidence.weak.contradictions, vec![(1, 0)]);
        assert_eq!(evidence.claims[0].contradictions, vec!["sources disagree"]);
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn annotate_round_first_round_skips_the_llm() {
        crate::util::test::init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = std::sync::Arc::new(crate::util::test::FakeProvider::new());
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let mut evidence = AccumulatedEvidence::default();
        annotate_round(
            "/tmp/mahbot-test-research-first-round",
            &mut evidence,
            vec![
                claim("A", "doc", "medium", &[]),
                claim("B", "doc", "low", &[]),
            ],
            None,
        )
        .await;
        assert_eq!(evidence.claims.len(), 2);
        assert!(fake.request_messages.lock().unwrap().is_empty());
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn annotate_round_annotation_failure_treats_all_pending_as_novel() {
        crate::util::test::init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = std::sync::Arc::new(crate::util::test::FakeProvider::new().err(
            crate::retry::FailureClass::InvalidRequest,
            "provider refused",
        ));
        let _provider_guard = crate::util::test::install_fake_provider(fake);
        let mut evidence = AccumulatedEvidence {
            claims: vec![claim("X holds", "doc", "medium", &[])],
            ..AccumulatedEvidence::default()
        };
        annotate_round(
            "/tmp/mahbot-test-research-annotate-fail",
            &mut evidence,
            vec![claim("Y holds", "doc", "medium", &[])],
            None,
        )
        .await;
        assert_eq!(evidence.claims.len(), 2);
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn annotate_round_confirm_failure_keeps_mutating_links_weak() {
        crate::util::test::init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = std::sync::Arc::new(
            crate::util::test::FakeProvider::new()
                .ok(r#"{"annotations":[{"new_id":0,"verdict":"duplicate","existing_id":0}]}"#)
                .err(
                    crate::retry::FailureClass::InvalidRequest,
                    "provider refused",
                ),
        );
        let _provider_guard = crate::util::test::install_fake_provider(fake);
        let mut evidence = AccumulatedEvidence {
            claims: vec![claim("X holds", "doc", "medium", &[])],
            ..AccumulatedEvidence::default()
        };
        annotate_round(
            "/tmp/mahbot-test-research-confirm-fail",
            &mut evidence,
            vec![claim("X holds!", "doc2", "medium", &[])],
            None,
        )
        .await;
        assert_eq!(evidence.claims.len(), 2);
        assert_eq!(evidence.weak.duplicates, vec![(1, 0)]);
    }

    #[test]
    fn abstain_validation_accepts_only_the_verdict_vocabulary() {
        for verdict in ["confirm", "refute", "abstain"] {
            assert!(
                validate_abstain(&AbstainVerdict {
                    verdict: verdict.to_string(),
                    reason: "r".to_string(),
                })
                .is_ok()
            );
        }
        assert!(
            validate_abstain(&AbstainVerdict {
                verdict: "maybe".to_string(),
                reason: "r".to_string(),
            })
            .is_err()
        );
    }

    #[test]
    fn verification_targets_pick_contradicted_low_and_weak_duplicates_capped() {
        let mut evidence = AccumulatedEvidence {
            claims: vec![
                claim("plain", "doc", "medium", &[]),
                claim("contradicted", "doc", "medium", &["other"]),
                claim("low confidence", "doc", "low", &[]),
                claim("plain two", "doc", "high", &[]),
                claim("plain three", "doc", "high", &[]),
                claim("plain four", "doc", "high", &[]),
            ],
            ..AccumulatedEvidence::default()
        };
        assert_eq!(verification_targets(&evidence), vec![1, 2]);

        evidence.weak.duplicates.push((3, 4));
        assert_eq!(verification_targets(&evidence), vec![1, 2, 3, 4]);

        evidence.weak.duplicates.push((5, 0));
        assert_eq!(
            verification_targets(&evidence).len(),
            MAX_CLAIM_VERIFICATIONS
        );
    }

    #[test]
    fn wrap_up_and_abstain_prompts_substitute_every_placeholder() {
        let prompt = wrap_up_task("the question", "the evidence");
        assert!(!prompt.contains("{{"));
        assert!(prompt.contains("the question"));
        assert!(prompt.contains("the evidence"));

        let prompt = abstain_task("X holds", "doc", "none", "the evidence");
        assert!(!prompt.contains("{{"));
        assert!(prompt.contains("X holds"));
        assert!(prompt.contains("doc"));
        assert!(prompt.contains("none"));
        assert!(prompt.contains("the evidence"));
    }

    #[test]
    fn all_prompt_builders_substitute_every_placeholder_and_carry_inputs() {
        let plans = vec![DecompositionPlan {
            sub_questions: vec![sub_question("sub?", "needed", "low")],
        }];
        let decompose = decompose_task("the question", "/tmp/run");
        assert!(!decompose.contains("{{"));
        assert!(decompose.contains("the question"));
        assert!(decompose.contains("/tmp/run"));
        assert!(decompose.contains(&MAX_SUB_QUESTIONS.to_string()));

        let merge = merge_task("the question", &plans);
        assert!(!merge.contains("{{"));
        assert!(merge.contains("the question"));
        assert!(merge.contains("- 0: sub? [evidence: needed, risk: low]"));
        assert!(merge.contains(&MAX_SUB_QUESTIONS.to_string()));

        let round1 = round1_task("the question", "sub?", "needed", "/tmp/run");
        assert!(!round1.contains("{{"));
        assert!(round1.contains("the question"));
        assert!(round1.contains("sub?"));
        assert!(round1.contains("needed"));
        assert!(round1.contains("/tmp/run"));

        let gap = gap_task(
            "the question",
            &Gap {
                kind: "unanswered".to_string(),
                item: "missing".to_string(),
                traces_to: 0,
            },
            "/tmp/run",
        );
        assert!(!gap.contains("{{"));
        assert!(gap.contains("- [unanswered] missing"));
        assert!(gap.contains("/tmp/run"));

        let gap_extract = gap_extract_task("the question", "0: sub?", "evidence");
        assert!(!gap_extract.contains("{{"));
        assert!(gap_extract.contains("the question"));
        assert!(gap_extract.contains("0: sub?"));
        assert!(gap_extract.contains("evidence"));

        let worker = worker_task(
            "the question",
            "evidence",
            &[Gap {
                kind: "contradictory".to_string(),
                item: "gap".to_string(),
                traces_to: 0,
            }],
            "/tmp/run",
        );
        assert!(!worker.contains("{{"));
        assert!(worker.contains("- [contradictory] gap"));
        assert!(worker.contains("/tmp/run"));

        let evidence = AccumulatedEvidence {
            claims: vec![claim("X holds", "doc", "high", &[])],
            ..AccumulatedEvidence::default()
        };
        let pending = vec![claim("Y holds", "doc", "low", &[])];
        let annotate = annotate_prompt(&evidence, &pending);
        assert!(!annotate.contains("{{"));
        assert!(annotate.contains("0: X holds"));
        assert!(annotate.contains("0: Y holds"));

        let mutating = vec![ClaimAnnotation {
            new_id: 0,
            verdict: "duplicate".to_string(),
            existing_id: Some(0),
            contradiction: None,
        }];
        let mutating_refs: Vec<&ClaimAnnotation> = mutating.iter().collect();
        let confirm = confirm_prompt(&evidence, &pending, &mutating_refs);
        assert!(!confirm.contains("{{"));
        assert!(confirm.contains("new claim 0"));
        assert!(confirm.contains("existing claim 0"));

        let mut state = ResearchState::new();
        state.evidence = evidence;
        state.evidence.unanswered = vec!["open?".to_string()];
        let synthesis = synthesis_task(&state, "the question", Some("try again"));
        assert!(!synthesis.contains("{{"));
        assert!(synthesis.contains("the question"));
        assert!(synthesis.contains("X holds"));
        assert!(synthesis.contains("- open?"));
        assert!(synthesis.contains("try again"));
        assert!(synthesis.contains(&SYNTHESIS_MIN_CHARS.to_string()));
        assert!(synthesis.contains(&SYNTHESIS_MAX_CHARS.to_string()));
    }

    #[test]
    fn judge_synthesis_handles_empty_over_length_and_short_answers() {
        let mut asked_more = false;
        let mut short = None;
        assert!(matches!(
            judge_synthesis("   ", 2000, true, &mut asked_more, &mut short),
            SynthesisVerdict::Retry(_)
        ));
        assert!(matches!(
            judge_synthesis("", 2000, false, &mut asked_more, &mut short),
            SynthesisVerdict::Fallback
        ));

        let long = "x".repeat(SYNTHESIS_MAX_CHARS + 1);
        match judge_synthesis(&long, 2000, true, &mut asked_more, &mut short) {
            SynthesisVerdict::Retry(feedback) => {
                assert!(feedback.contains(&(SYNTHESIS_MAX_CHARS + 1).to_string()));
            }
            _ => panic!("an over-length answer must retry while attempts remain"),
        }
        assert!(matches!(
            judge_synthesis(&long, 2000, false, &mut asked_more, &mut short),
            SynthesisVerdict::Accept(_)
        ));

        let short_answer = "short answer";
        match judge_synthesis(short_answer, 2000, true, &mut asked_more, &mut short) {
            SynthesisVerdict::Retry(feedback) => {
                assert!(feedback.contains(&short_answer.chars().count().to_string()));
            }
            _ => panic!("a first short answer over thick evidence must retry"),
        }
        assert!(asked_more);
        assert_eq!(short.as_deref(), Some(short_answer));
        assert!(matches!(
            judge_synthesis(short_answer, 2000, true, &mut asked_more, &mut short),
            SynthesisVerdict::Accept(_)
        ));

        let mut asked_more = false;
        let mut short = None;
        assert!(matches!(
            judge_synthesis(
                "short answer",
                SYNTHESIS_MIN_CHARS - 1,
                true,
                &mut asked_more,
                &mut short
            ),
            SynthesisVerdict::Accept(_)
        ));
        assert!(!asked_more);

        let in_band = "x".repeat(SYNTHESIS_MIN_CHARS);
        assert!(matches!(
            judge_synthesis(&in_band, 2000, true, &mut asked_more, &mut short),
            SynthesisVerdict::Accept(_)
        ));

        let mut asked_more = false;
        let mut short = None;
        assert!(matches!(
            judge_synthesis("short answer", 2000, false, &mut asked_more, &mut short),
            SynthesisVerdict::Accept(_)
        ));
    }

    #[test]
    fn attempts_exhausted_fallback_returns_the_accumulated_evidence() {
        let mut state = ResearchState::new();
        state
            .evidence
            .claims
            .push(claim("X holds", "doc", "high", &[]));
        state.evidence.raw_reports.push("raw note".to_string());
        state.worker_reports.push("worker report".to_string());
        let fallback = fallback_answer(&state);
        assert!(fallback.contains("X holds"));
        assert!(fallback.contains("raw note"));
        assert!(fallback.contains("worker report"));
        assert!(!fallback.contains("Analysts reported these as still unanswered"));
        assert!(!fallback_answer(&ResearchState::new()).trim().is_empty());

        let mut long = ResearchState::new();
        long.evidence
            .raw_reports
            .push("x".repeat(SYNTHESIS_MAX_CHARS * 2));
        let bounded = fallback_answer(&long);
        assert!(bounded.contains("omitted at fallback answer truncation"));

        let mut asked_more = false;
        let mut short = None;
        assert!(matches!(
            judge_synthesis("", 2000, false, &mut asked_more, &mut short),
            SynthesisVerdict::Fallback
        ));
    }

    fn test_conversation() -> Conversation {
        Conversation {
            id: "conv".to_string(),
            kind: crate::conversations::Kind::Run,
            role: String::new(),
            name: String::new(),
            workspace: "/tmp/mahbot-test-research-wrap".to_string(),
            scope: String::new(),
            account: String::new(),
            ticket: String::new(),
            activity_at: String::new(),
        }
    }

    fn test_row(question: &str) -> AgentMessage {
        AgentMessage {
            id: 1,
            parent: None,
            addressee: "conv".to_string(),
            sender: String::new(),
            text: question.to_string(),
            workspace: "/tmp/mahbot-test-research-wrap".to_string(),
            account: String::new(),
            channel: String::new(),
            is_request: true,
            work: None,
            status: crate::agent_messages::Status::Done,
            answer: None,
            reason: None,
            retry_count: 0,
            created_at: String::new(),
            updated_at: String::new(),
            finished_at: None,
            reply_to: None,
            failure_class: None,
            failure_attempts: None,
            failure_error: None,
        }
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn wrap_up_and_abstain_fail_open_on_provider_errors() {
        crate::util::test::init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = std::sync::Arc::new(crate::util::test::FakeProvider::new().err(
            crate::retry::FailureClass::InvalidRequest,
            "provider refused",
        ));
        let _provider_guard = crate::util::test::install_fake_provider(fake);
        let conv = test_conversation();
        let row = test_row("the question");
        let mut state = ResearchState::new();
        state.stage = "wrap_up".to_string();
        state
            .evidence
            .claims
            .push(claim("X holds", "doc", "medium", &["Y"]));

        let outcome = deep_wrap_up(&conv, &row, &mut state).await.unwrap();

        assert!(matches!(outcome, Outcome::Pending));
        assert!(state.wrapped_up);
        assert!(state.verified);
        assert_eq!(state.stage, "synthesis");
        assert_eq!(state.evidence.claims.len(), 1);
        assert!(state.evidence.verifications.is_empty());
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn deep_gap_enters_wrap_up_after_the_last_gap_round() {
        crate::util::test::init_test_stores().await;
        let conv = test_conversation();
        let row = test_row("the question");
        let mut state = ResearchState::new();
        state.stage = "gap".to_string();
        state.round = MAX_GAP_ROUNDS;
        let outcome = deep_gap(&conv, &row, "/tmp/run", &mut state).await.unwrap();
        assert!(matches!(outcome, Outcome::Pending));
        assert_eq!(state.stage, "wrap_up");
    }

    #[tokio::test]
    async fn deep_synthesis_returns_the_evidence_once_attempts_are_exhausted() {
        let conv = test_conversation();
        let row = test_row("the question");
        let mut state = ResearchState::new();
        state.stage = "synthesis".to_string();
        state.synthesis_attempts = SYNTHESIS_MAX_ATTEMPTS;
        state
            .evidence
            .claims
            .push(claim("X holds", "doc", "high", &[]));
        match deep_synthesis(&conv, &row, &mut state).await.unwrap() {
            Outcome::Done(answer) => assert!(answer.contains("X holds")),
            _ => panic!("an exhausted synthesis must still deliver the accumulated evidence"),
        }
    }

    #[test]
    fn with_open_questions_appends_the_section_only_when_questions_exist() {
        assert_eq!(with_open_questions("Answer.\n", &[]), "Answer.");
        assert_eq!(
            with_open_questions("Answer.", &["What about X?".to_string()]),
            "Answer.\n\n### Questions This Run Could Not Settle\n\n- What about X?"
        );
    }
}
