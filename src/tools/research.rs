//! The `deep` depth of [`AnalyzeTool`](super::analyze::AnalyzeTool): the multi-round research
//! orchestrator.
//!
//! Round 0 decomposes the question, round 1 runs one analyst per sub-question, two for a high-risk
//! one, as far as the allowance carries, then conditional gap rounds follow, with a worker
//! prototype pass before the first gap round and after every progress round. Stopping is
//! artifact-based — coverage completion, answerability abstention, a hard
//! analyst-spawn cap — plus budget, deadline, shutdown and cancel, never self-assessment.
//!
//! Every run ends with one answer envelope — synthesized when an attempt came in clean and within
//! the ceiling, otherwise built from what the run established.

use crate::agent::message_router::{AgentJob, MessageKind};
use crate::agent::{chat_request, role_tool_specs, run_default_agent};
use crate::prompt::{load_prompt, substitute};
use crate::providers::selection::ProviderSelection;
use crate::retry::FailureClass;
use crate::tools::analyze::{
    AnalystFindings, Claim, RoundMember, VerificationResult, VerificationTarget, VerifierFamily,
    dispatch_claim_verifiers, escape_fences, extract_query_telemetry,
    extract_query_telemetry_from_history, load_analyst_angles, max_confidence, normalize_claim,
    round_timeout,
};
use crate::tools::build_async_result_envelope;
use crate::{ChatMessage, ChatRequest, ChatRequestMeta, Role, ToolSpec, Workspace};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::Path;
use std::time::{Duration, Instant};

/// Hard cap on analysts spawned per run (decomposers, researchers, verifiers); never refunded.
const RESEARCH_MAX_ANALYSTS: usize = 30;
const DECOMPOSE_FAN_OUT: usize = 2;
/// Gap-round dispatch widths — the ladder a plan must leave room for.
const GAP_ROUND_WIDTHS: &[usize] = &[4, 3, 2];
/// The answer's size target and ceiling, covering the whole delivered answer; the rest lives in the
/// detail file.
const ANSWER_MIN_CHARS: usize = 10 * 1024;
const ANSWER_MAX_CHARS: usize = 20 * 1024;
/// Hard byte ceiling on an answer persisted into a pending job: the character ceiling allows at
/// most four bytes per character, so this guard can never cut a valid character-budgeted answer.
const ANSWER_MAX_STORED_BYTES: usize = ANSWER_MAX_CHARS * 4;
/// How many claims the product-built answer names before deferring to the detail file.
const ANSWER_LIST_CAP: usize = 25;
/// How many open questions the answer names — tighter than [`ANSWER_LIST_CAP`] (fixed overhead).
const ANSWER_OPEN_CAP: usize = 10;
/// Character cap on one product-built answer line, so one long finding cannot crowd the list out.
const ANSWER_LINE_MAX_CHARS: usize = 400;
const GAP_EXTRACTION_FAILED: &str = "gap extraction failed — remaining gaps unknown";
/// The merge failed — every valid plan is concatenated and fitted, so no direction is lost.
const PLAN_MERGE_FAILED: &str =
    "plan merge failed — using all valid decomposition plans, fitted to the run's allowance";
const CLAIM_ANNOTATION_FAILED: &str = "claim annotation failed — all new claims treated as novel";
const CONFIRM_FAILED: &str =
    "annotation link confirmation failed — mutating links treated as weak/unconfirmed";
/// A lost plan: nothing can be dispatched, so the question itself is named among what stayed open.
const PLAN_LOST_MARKER: &str = "the plan was lost from the checkpoint — the answer is built from the \
                                 evidence gathered so far";
/// Minimum round time left for a worker round to start (a worker run is not interrupted).
const WORKER_MIN_REMAINING: Duration = Duration::from_mins(30);
/// Default wrap-up bound (env `MAHBOT_WRAP_UP_TIMEOUT_SECS`), from its own start.
const DEFAULT_WRAP_UP_TIMEOUT_SECS: u64 = 5 * 60;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
enum ResearchStage {
    #[default]
    Decompose,
    Round1,
    GapRounds,
    Synthesis,
}

/// The `research_jobs.state` blob. RunStats is NOT stored, so a resumed summary undercounts the
/// pre-crash segment and says so.
#[derive(Debug, Default, Serialize, Deserialize)]
struct ResearchState {
    stage: ResearchStage,
    plan: Option<MergedPlan>,
    gap_list: Option<GapList>,
    acc: AccumulatedEvidence,
    ledger: QueryLedger,
    markers: Vec<String>,
    gap_outcome: GapRoundsOutcome,
    budget_spent: usize,
    /// Gap-loop resume pointer, persisted at every per-round checkpoint; distinct from
    /// [`GapRoundsOutcome::rounds_dispatched`].
    round_index: usize,
    verification: Vec<VerificationResult>,
    /// Raw shell commands (unfiltered) from completed rounds, collected incrementally so a long run
    /// does not lose early sessions to the TTL.
    #[serde(skip)]
    commands: Vec<String>,
    /// Seen-command set for O(1) dedup (a `Vec::contains` per command would be O(n²)); rebuilt from
    /// the dump on resume.
    #[serde(skip)]
    seen_commands: std::collections::HashSet<String>,
    /// Gap rounds after which a worker round already ran (0 = pre-loop); never re-run on resume.
    worker_rounds_done: Vec<usize>,
    /// Indices of the plan directions round 1 examined. A gap round's follow-up does not add one:
    /// it answers part of a direction, so the direction stays open.
    examined: Vec<usize>,
    /// Worker-round reports (detail-file material, never the answer). Not in the blob: a response
    /// can be large, so the run folder holds them.
    #[serde(skip)]
    worker_reports: Vec<String>,
}

pub(crate) fn checkpoint_is_readable(raw: &str) -> bool {
    let trimmed = raw.trim();
    !trimmed.is_empty() && serde_json::from_str::<ResearchState>(trimmed).is_ok()
}

/// The valid state a newly spawned research run stores before its first checkpoint.
pub(crate) fn initial_checkpoint() -> String {
    serde_json::to_string(&ResearchState::default())
        .expect("a fresh research checkpoint serializes")
}

impl ResearchState {
    async fn load(job_id: &str) -> anyhow::Result<Self> {
        let row = crate::session::store()
            .conn
            .query_optional(
                "SELECT state FROM research_jobs WHERE id = ?1",
                crate::db::params![job_id],
                |r| r.get::<String>(0),
            )
            .await
            .context("read a research checkpoint")?;
        let Some(json) = row else {
            return Ok(Self::default());
        };
        let mut state: Self =
            serde_json::from_str(&json).context("a research checkpoint is unreadable")?;
        state.acc.rebuild_keys();
        let run_root = crate::research_cleanup::run_root_path(job_id);
        state.commands = crate::research_cleanup::read_command_dump(&run_root).await;
        state.seen_commands = state.commands.iter().cloned().collect();
        state.worker_reports = crate::research_cleanup::read_worker_reports(&run_root).await;
        Ok(state)
    }

    /// Checkpoint the state blob + jobs updated_at in ONE transaction, so a crash can't advance one
    /// without the other. retry_count is untouched — the boot scan's bump must survive.
    async fn save(&self, job_id: &str) {
        let json = serde_json::to_string(self).unwrap_or_default();
        let now = crate::db::now();
        let conn = &crate::session::store().conn;
        let tx = match conn.begin_tx().await {
            Ok(tx) => tx,
            Err(e) => {
                tracing::warn!(job = %job_id, error = %e, "Research checkpoint: failed to begin transaction");
                return;
            }
        };
        let outcome: Result<()> = async {
            tx.execute(
                "UPDATE research_jobs SET state = ?1 WHERE id = ?2",
                crate::db::params![json, job_id],
            )
            .await?;
            tx.execute(
                "UPDATE jobs SET status = ?1, updated_at = ?2 WHERE id = ?3",
                crate::db::params![crate::outcome::Outcome::Running.as_str(), now, job_id],
            )
            .await?;
            Ok(())
        }
        .await;
        match outcome {
            Ok(()) => {
                if let Err(e) = tx.commit().await {
                    tracing::warn!(job = %job_id, error = %e, "Research checkpoint: failed to commit");
                }
            }
            Err(e) => {
                tracing::warn!(job = %job_id, error = %e, "Research checkpoint failed — state not persisted");
                let _ = tx.rollback().await;
            }
        }
    }

    /// Collect the agents' raw shell commands after each round (a longer run loses early sessions
    /// to the TTL). UNFILTERED — the Sanitation agent attributes them.
    async fn capture_round(&mut self, job_id: &str, agent_ids: &[String], run_root: &Path) {
        let fresh = crate::research_cleanup::collect_agent_shell_commands(agent_ids).await;
        for cmd in fresh {
            if self.seen_commands.insert(cmd.clone()) {
                self.commands.push(cmd);
            }
        }
        crate::research_cleanup::cap_command_dump(
            &mut self.commands,
            crate::research_cleanup::COMMAND_DUMP_CAP_BYTES,
        );
        self.seen_commands = self.commands.iter().cloned().collect();
        crate::research_cleanup::write_command_dump(run_root, job_id, &self.commands).await;
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SubQuestion {
    question: String,
    evidence_needed: String,
    risk: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DecompositionPlan {
    sub_questions: Vec<SubQuestion>,
}

/// A merged sub-question with provenance by global flat item id: the item it is built from plus
/// every other item folded in. Text and risk are resolved from the cited items, never the model.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct MergedSubQuestion {
    /// Flat id of the input-plan item this sub-question is built from — (plan, item) order.
    from_id: usize,
    also_ids: Vec<usize>,
    question: String,
    evidence_needed: String,
    risk: String,
}

/// A round-0 item the merge dropped — only ever a genuine duplicate of a kept direction.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct DroppedSubQuestion {
    id: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MergedPlan {
    sub_questions: Vec<MergedSubQuestion>,
    dropped: Vec<DroppedSubQuestion>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Gap {
    /// "unanswered" | "partially_answered" | "contradictory" | "low_evidence".
    #[serde(rename = "type")]
    kind: String,
    item: String,
    traces_to: usize,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
struct GapList {
    gaps: Vec<Gap>,
}

#[derive(Debug, Clone, Deserialize)]
struct AnswerabilityCheck {
    answerable: bool,
    reason: String,
}

#[derive(Debug)]
struct ResearchBudget {
    spent: usize,
    cap: usize,
}

impl ResearchBudget {
    fn new(cap: usize) -> Self {
        Self { spent: 0, cap }
    }

    /// Reserve `n` analyst slots — `Ok(())` only when the whole batch fits.
    fn try_reserve(&mut self, n: usize) -> Result<(), String> {
        if self.spent + n > self.cap {
            return Err(format!(
                "research analyst budget exhausted ({}/{})",
                self.spent + n,
                self.cap
            ));
        }
        self.spent += n;
        Ok(())
    }

    fn is_exhausted(&self) -> bool {
        self.spent >= self.cap
    }
}

/// A direction costs two analysts when high-risk (a decorrelated second angle).
fn sub_question_slots(sq: &MergedSubQuestion) -> usize {
    1 + usize::from(sq.risk == "high")
}

fn plan_slot_cost(plan: &MergedPlan) -> usize {
    plan.sub_questions.iter().map(sub_question_slots).sum()
}

/// Slots the plan may never touch: the verification pass plus one full gap ladder, so round 1
/// cannot leave the run with no gaps worked.
fn plan_slot_reserve() -> usize {
    crate::tools::analyze::VERIFY_MAX_ANALYSTS + GAP_ROUND_WIDTHS.iter().sum::<usize>()
}

fn plan_slot_budget(budget: &ResearchBudget) -> usize {
    budget
        .cap
        .saturating_sub(budget.spent)
        .saturating_sub(plan_slot_reserve())
}

/// Fit an over-wide plan into `max_slots` by merging neighbouring directions: two adjacent ones
/// become one wider direction carrying both evidence needs and the higher risk, so nothing is
/// dropped for size.
fn fit_plan_to_slots(plan: &mut MergedPlan, max_slots: usize) {
    while plan_slot_cost(plan) > max_slots && plan.sub_questions.len() > 1 {
        let mut fitted = Vec::with_capacity(plan.sub_questions.len().div_ceil(2));
        let mut items = std::mem::take(&mut plan.sub_questions).into_iter();
        while let Some(first) = items.next() {
            match items.next() {
                Some(second) => fitted.push(merge_directions(first, second)),
                None => fitted.push(first),
            }
        }
        plan.sub_questions = fitted;
    }
}

/// Fold another direction's text into `question`/`evidence` and keep the higher risk — the ONE fold
/// rule. Folding never loses a direction.
fn fold_text(
    question: &mut String,
    evidence: &mut String,
    risk: &mut String,
    other_question: &str,
    other_evidence: &str,
    other_risk: &str,
) {
    question.push_str("; ");
    question.push_str(other_question.trim_end_matches('.'));
    evidence.push_str("; ");
    evidence.push_str(other_evidence.trim_end_matches('.'));
    *risk = max_confidence(risk, other_risk);
}

/// One direction from two: the first keeps its `from_id`, the second's ids join `also_ids`, so both
/// stay accounted for by the merged plan's provenance.
fn merge_directions(mut first: MergedSubQuestion, second: MergedSubQuestion) -> MergedSubQuestion {
    fold_text(
        &mut first.question,
        &mut first.evidence_needed,
        &mut first.risk,
        &second.question,
        &second.evidence_needed,
        &second.risk,
    );
    first.also_ids.push(second.from_id);
    first.also_ids.extend(second.also_ids);
    first
}

/// The plan directions round 1 dispatches: the prefix the slot allowance carries, so the reserve is
/// untouched. On a fresh run it is the whole plan; it cuts only a checkpoint whose saved plan no
/// longer fits or one direction too costly to narrow. The rest stay unexamined and are named in
/// the answer.
fn plan_prefix(costs: &[usize], slots: usize) -> (usize, usize) {
    let mut spent = 0usize;
    for (i, &cost) in costs.iter().enumerate() {
        if spent + cost > slots {
            return (i, spent);
        }
        spent += cost;
    }
    (costs.len(), spent)
}

/// Dispatch a deep analysis run: decompose, run analyst rounds against the remaining gaps, and
/// deliver one compact answer with the full detail next to it.
pub(crate) async fn dispatch_deep_analysis(
    ws: &Workspace,
    question: &str,
    caller_role: Role,
) -> anyhow::Result<String> {
    // Read the caller's context from task-locals BEFORE the spawn (task-local contract); the job id
    // is generated here so ack and envelope share it.
    let user_name = crate::agent::tool_user_name();
    let channel = crate::agent::tool_channel();
    let custom = crate::agent::tool_delegation_launch();
    let caller = crate::agent::current_agent_id();
    let target = caller
        .as_deref()
        .filter(|id| crate::jobs::is_awaited_session(id))
        .map(str::to_string);
    let job_id = crate::generate_id();
    // SPAWN the job (one tx) before the acknowledgement: a call the model never saw acknowledged is
    // never dispatched twice, and the round runs as a resume of its own row.
    spawn_research_rows(
        ws,
        question,
        caller_role,
        &user_name,
        &channel,
        &job_id,
        custom.as_ref(),
        target.as_deref(),
    )
    .await?;
    let delivery = ws.clone();
    let role = caller_role.for_launch(custom.as_ref());
    let id = job_id.clone();
    tokio::spawn(async move {
        let caught = crate::tools::caught_round("Deep analysis round", async {
            resume_research_run(&id, &delivery).await;
        })
        .await;
        if let Err(panic) = caught {
            let target = crate::jobs::delivery_asker(
                target.as_deref(),
                custom.as_ref(),
                &user_name,
                role,
                &delivery.name,
            );
            let envelope = crate::jobs::complete_durable_job(
                &id,
                build_async_research_message(
                    &id,
                    &Err(anyhow::anyhow!("deep analysis round panicked: {panic}")),
                ),
                MessageKind::ResearchResult,
                role,
                &user_name,
                &channel,
                &delivery.name,
                custom,
                Some(target.as_str()),
            )
            .await;
            crate::jobs::deliver_result(envelope, &target).await;
        }
    });

    Ok(format!(
        "Deep analysis dispatched (job {job_id}). A compact answer is injected into your running \
         session at your next round boundary, before your next model call, when the run \
         completes, if your \
         turn is still running when it arrives — a later result starts a new turn, while a ticket \
         stage or the maintainer holds its turn open for it — with the full detail delivered \
         alongside it."
    ))
}

#[expect(clippy::too_many_arguments)]
async fn spawn_research_rows(
    ws: &Workspace,
    question: &str,
    caller_role: Role,
    user_name: &str,
    channel: &str,
    job_id: &str,
    custom: Option<&crate::Launch>,
    target: Option<&str>,
) -> anyhow::Result<()> {
    // Who dispatched the run, so a confined holder sees and can stop its own.
    let dispatcher = crate::agent::current_agent_id();
    crate::jobs::spawn_job(
        &crate::session::store().conn,
        job_id,
        question,
        &ws.name,
        user_name,
        channel,
        caller_role.for_launch(custom),
        &[],
        &crate::jobs::SpawnChild::Research,
        crate::jobs::Dispatch {
            target,
            dispatcher: dispatcher.as_deref(),
            launch_id: custom.and_then(|launch| launch.id.as_deref()),
            ..Default::default()
        },
    )
    .await
}

struct ResearchOutput {
    answer: String,
    detail: String,
}

/// Write the detail file, the answer and the command dump. The answer's closing reference is
/// appended only when the detail file was written.
async fn write_terminalization_artifacts(
    job_id: &str,
    answer: &str,
    detail: &str,
    state: &ResearchState,
) -> String {
    let answer = match crate::research_cleanup::write_detail_md(job_id, detail).await {
        Some(detail_path) => format!("{answer}{}", detail_reference(&detail_path)),
        None => answer.to_string(),
    };
    crate::research_cleanup::write_results_md(job_id, &answer).await;
    let run_root = crate::research_cleanup::ensure_run_root(job_id).await;
    crate::research_cleanup::write_command_dump(&run_root, job_id, &state.commands).await;
    answer
}

/// Terminalization tail of every run: artifacts before the exactly-once boundary, then completion,
/// then cleanup dispatch (the cleanup row reuses id == run_id, so the DELETE must free it first).
/// `Some` on a real terminalization, `None` on a manual cancel, whose handoff dispatches the cleanup
/// agent. `asker` is the conversation the run delivers to — the asker its cleanup row inherits.
#[expect(clippy::too_many_arguments)]
async fn terminalize_research(
    job_id: &str,
    ws: &Workspace,
    result: &anyhow::Result<ResearchOutput>,
    caller_role: Role,
    question: &str,
    user_name: &str,
    channel: &str,
    custom: Option<crate::Launch>,
    asker: &str,
) -> Option<AgentJob> {
    // Manual-cancel gate BEFORE any artifact: a cancel landing after the last boundary check must
    // not write artifacts, complete the job, dispatch cleanup or route anything.
    if crate::stop::cancelled(job_id) {
        tracing::info!(job = %job_id, "Research terminalization suppressed by manual cancel");
        hand_off_cancelled_or_warn(job_id, ws, question, asker).await;
        return None;
    }
    let loaded = ResearchState::load(job_id).await;
    let delivered = match (loaded, result) {
        (Err(e), _) => {
            tracing::error!(job = %job_id, error = %e, "Research checkpoint unreadable at terminalization");
            build_async_research_message(job_id, &Err(e))
        }
        (Ok(state), Ok(out)) => {
            // Artifacts BEFORE the exactly-once boundary. The aborted flag (not the global shutdown
            // state) gated aborts above: a shutdown after a successful run must not skip them.
            let answer =
                write_terminalization_artifacts(job_id, &out.answer, &out.detail, &state).await;
            build_async_research_message(job_id, &Ok(answer))
        }
        // A round that produced no answer archives its error envelope instead.
        (Ok(state), Err(e)) => {
            let delivered = build_async_research_message(job_id, &Err(anyhow::anyhow!("{e:#}")));
            write_terminalization_artifacts(job_id, &delivered, "", &state).await;
            delivered
        }
    };
    // Complete BEFORE the cleanup dispatch (the cleanup row reuses id == run_id) and BEFORE the
    // route: a crash in between leaves the envelope pending, and boot replay recreates the row.
    let envelope = crate::jobs::complete_durable_job(
        job_id,
        delivered,
        MessageKind::ResearchResult,
        caller_role,
        user_name,
        channel,
        &ws.name,
        custom,
        Some(asker),
    )
    .await;
    // Defensive post-completion gate: the in-tx cancel gate rolled the completion back — never
    // route or dispatch the cleanup.
    if crate::stop::cancelled(job_id) {
        tracing::info!(job = %job_id, "Research completion suppressed by manual cancel — not routed");
        hand_off_cancelled_or_warn(job_id, ws, question, asker).await;
        return None;
    }
    // Cleanup dispatch AFTER the exactly-once boundary: the cleanup row reuses id == run_id as the
    // marker that holds the folder until it completes.
    if let Err(e) =
        crate::research_cleanup::dispatch_research_cleanup(job_id, question, ws, Some(asker)).await
    {
        tracing::warn!(
            job = %job_id,
            error = %e,
            "Research cleanup dispatch failed — run folder left for the periodic temp cleaner"
        );
    }
    Some(envelope)
}

/// Dispatch the cancelled-run handoff, warning on failure — rows stay for boot resume.
async fn hand_off_cancelled_or_warn(job_id: &str, ws: &Workspace, question: &str, asker: &str) {
    if let Err(e) = crate::cancel::hand_off_cancelled_run(job_id, ws, question, Some(asker)).await {
        tracing::warn!(job = %job_id, error = %e, "cancelled-run cleanup handoff failed — rows stay for boot resume");
    }
}

/// Boot resume: re-enter at the checkpointed stage (retry_count bumped by the boot scan), then
/// terminalize like a fresh dispatch. Aborts quietly on shutdown/drain: the checkpoint is reused
/// and routing a partial result would race the exit.
pub(crate) async fn resume_research_run(job_id: &str, ws: &Workspace) {
    let _cancel_guard = crate::stop::register(job_id);
    let Some((caller, caller_role)) = crate::jobs::resume_job_preamble(
        &crate::session::store().conn,
        job_id,
        "Research resume",
        "Research resume",
    )
    .await
    else {
        return;
    };
    let custom = caller.custom_launch.as_deref().cloned();
    // The conversation this run delivers to — the asker its cleanup row inherits even after a stop
    // takes the queued result, and the one every handoff below names.
    let asker = crate::jobs::delivery_asker(
        caller.target_agent_id.as_deref(),
        custom.as_ref(),
        &caller.user_name,
        caller_role,
        &ws.name,
    );
    let result = match run_deep_research(ws, &caller.task, job_id).await {
        ResearchExit::Aborted => {
            tracing::info!(
                job = %job_id,
                "Research resume aborted after run — job stays for next boot",
            );
            return;
        }
        ResearchExit::Cancelled => {
            tracing::info!(
                job = %job_id,
                "Research resume manually cancelled — permanent stop, nothing delivered",
            );
            hand_off_cancelled_or_warn(job_id, ws, &caller.task, &asker).await;
            return;
        }
        ResearchExit::Terminal(result) => result,
    };
    // Terminalize like a fresh dispatch, then hand the result over — the resume path has no
    // `execute()` wrapper to deliver for it.
    let Some(envelope) = terminalize_research(
        job_id,
        ws,
        &result,
        caller_role,
        &caller.task,
        &caller.user_name,
        &caller.channel,
        custom,
        &asker,
    )
    .await
    else {
        return;
    };
    crate::jobs::deliver_result(envelope, &asker).await;
}

/// Build the `<analyze-tool-result>` envelope both depths use; the caller's `job_id` is embedded so
/// the answer correlates with the ack.
fn build_async_research_message(job_id: &str, answer: &anyhow::Result<String>) -> String {
    match answer {
        Ok(text) if text.len() > ANSWER_MAX_STORED_BYTES => {
            let bounded = crate::util::truncate_bytes(text, ANSWER_MAX_STORED_BYTES).to_string();
            build_async_result_envelope(job_id, &Ok(bounded), None)
        }
        _ => build_async_result_envelope(job_id, answer, None),
    }
}

#[derive(Debug, Default)]
struct EvidenceRound {
    urls: Vec<String>,
    claims: Vec<Claim>,
    unanswered: Vec<String>,
    queries: usize,
    repeat_queries: usize,
    /// Raw responses of analysts whose extraction failed — never silently lost.
    raw_reports: Vec<String>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct AccumulatedEvidence {
    urls: HashSet<String>,
    /// Claims accumulated across rounds; a claim's stable id is its index here (never removed).
    claims: Vec<Claim>,
    unanswered: Vec<String>,
    #[serde(skip)]
    unanswered_keys: HashSet<String>,
    raw_reports: Vec<String>,
    weak: WeakLinks,
}

impl AccumulatedEvidence {
    fn rebuild_keys(&mut self) {
        self.unanswered_keys = self
            .unanswered
            .iter()
            .filter_map(|u| {
                let key = crate::tools::analyze::normalize_claim(u);
                (!key.is_empty()).then_some(key)
            })
            .collect();
    }
}

/// Research-local weak/unconfirmed links: claim ids are stable indices into
/// [`AccumulatedEvidence::claims`], so hints never go stale. Weakness lives ONLY here.
#[derive(Debug, Default, Serialize, Deserialize)]
struct WeakLinks {
    /// Weak duplicate hints (claim id → suspected duplicate), recorded even when the confirm model
    /// rejected the link — fail-open.
    duplicates: Vec<(usize, usize)>,
    /// Weak contradiction hints (new claim id → existing claim id); both sides keep their notes.
    contradictions: Vec<(usize, usize)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ClaimAnnotation {
    new_id: usize,
    /// "novel" | "duplicate" | "contradicts".
    verdict: String,
    existing_id: Option<usize>,
    contradiction: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct AnnotationPass {
    annotations: Vec<ClaimAnnotation>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ConfirmLink {
    /// 0-based index of the NEW claim. Pair identity is pinned by the annotation pass — the model
    /// never re-transcribes the existing id.
    new_id: usize,
    /// "confirm" | "reject" — uncertainty maps to reject (weak/unconfirmed).
    verdict: String,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ConfirmPass {
    links: Vec<ConfirmLink>,
}

enum ConfirmOutcome {
    Passed(ConfirmPass),
    Failed,
}

impl AccumulatedEvidence {
    /// Absorb a round's evidence, returning `(novel_urls, pending_claims)`. Novelty is decided by
    /// the per-round LLM annotation pass, not embedding similarity.
    fn absorb(&mut self, round: &EvidenceRound) -> (usize, Vec<Claim>) {
        let novel_urls = round
            .urls
            .iter()
            .filter(|u| self.urls.insert((*u).clone()))
            .count();
        for u in &round.unanswered {
            let key = normalize_claim(u);
            if !key.is_empty() && self.unanswered_keys.insert(key) {
                self.unanswered.push(u.clone());
            }
        }
        for r in &round.raw_reports {
            if !self.raw_reports.contains(r) {
                self.raw_reports.push(r.clone());
            }
        }
        (novel_urls, round.claims.clone())
    }

    /// Apply an annotation pass over a round's pending claims: novel claims are appended, confirmed
    /// duplicates merge, contradicting claims are appended AND linked so verification targets both
    /// sides. Weak verdicts never merge.
    fn apply_annotations(
        &mut self,
        pass: &AnnotationPass,
        pending: &[Claim],
        confirm: &ConfirmOutcome,
    ) -> usize {
        let confirmed: HashSet<usize> = match confirm {
            ConfirmOutcome::Passed(p) => p
                .links
                .iter()
                .filter(|l| l.verdict == "confirm")
                .map(|l| l.new_id)
                .collect(),
            ConfirmOutcome::Failed => HashSet::new(),
        };
        let mut novel = 0usize;
        for a in &pass.annotations {
            let pending_claim = &pending[a.new_id];
            match a.verdict.as_str() {
                "novel" => {
                    self.claims.push(pending_claim.clone());
                    novel += 1;
                }
                "duplicate" => {
                    let existing_id = a.existing_id.expect("duplicate cites an existing claim");
                    if confirmed.contains(&a.new_id) {
                        let existing = &mut self.claims[existing_id];
                        existing.confidence =
                            max_confidence(&existing.confidence, &pending_claim.confidence);
                        for c in &pending_claim.contradictions {
                            if !existing.contradictions.contains(c) {
                                existing.contradictions.push(c.clone());
                            }
                        }
                        let mut merged: Vec<String> = existing
                            .source
                            .split("; ")
                            .filter(|s| !s.trim().is_empty())
                            .map(|s| s.trim().to_string())
                            .collect();
                        for s in pending_claim.source.split("; ") {
                            let s = s.trim();
                            if !s.is_empty() && !merged.iter().any(|m| m == s) {
                                merged.push(s.to_string());
                            }
                        }
                        existing.source = merged.join("; ");
                    } else {
                        // Weak duplicate: never merged, never novel — the claim stays standalone
                        // with a hint.
                        let id = self.claims.len();
                        self.claims.push(pending_claim.clone());
                        self.weak.duplicates.push((id, existing_id));
                    }
                }
                "contradicts" => {
                    let existing_id = a.existing_id.expect("contradicts cites an existing claim");
                    let note = a.contradiction.as_deref().unwrap_or_default();
                    let existing = &mut self.claims[existing_id];
                    if !existing.contradictions.iter().any(|c| c == note) {
                        existing.contradictions.push(note.to_string());
                    }
                    let mut new_claim = pending_claim.clone();
                    if !new_claim
                        .contradictions
                        .iter()
                        .any(|c| c == &existing.claim)
                    {
                        new_claim.contradictions.push(existing.claim.clone());
                    }
                    let id = self.claims.len();
                    self.claims.push(new_claim);
                    novel += 1;
                    if !confirmed.contains(&a.new_id) {
                        // Weak contradiction: bidirectional notes, the unconfirmed relation marked
                        // in the side structure — never in the note text.
                        self.weak.contradictions.push((id, existing_id));
                    }
                }
                _ => unreachable!("validator guarantees the verdict vocabulary"),
            }
        }
        novel
    }
}

/// Cross-agent query ledger: later rounds get it in their task prompts, because concurrent round-1
/// analysts cannot see each other's queries.
#[derive(Debug, Default, Serialize, Deserialize)]
struct QueryLedger {
    queries: HashSet<String>,
}

impl QueryLedger {
    fn register(&mut self, query: &str) -> bool {
        let norm = normalize_claim(query);
        !norm.is_empty() && self.queries.insert(norm)
    }

    fn render(&self) -> String {
        if self.queries.is_empty() {
            return "none yet".to_string();
        }
        let mut v: Vec<String> = self.queries.iter().cloned().collect();
        v.sort();
        v.join("\n")
    }
}

#[derive(Debug, Default)]
struct RunStats {
    tool_calls: usize,
    searches: usize,
    /// Queries already issued earlier in the run — summary telemetry only; saturation lives in
    /// `EvidenceRound::repeat_queries`.
    repeat_queries: usize,
    failed_analysts: usize,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct GapRoundsOutcome {
    abstention: Option<String>,
    unresolved: Vec<String>,
    rounds_dispatched: usize,
    incomplete: Option<String>,
}

/// One deadline-aborted analyst's dispatch-time snapshot: the agent_id plus the frozen chat params
/// captured BEFORE spawn, so the wrap-up replays its KV-cache prefix. The provider is read from the
/// analyst's conversation instead.
#[derive(Clone)]
struct WrapUpEntry {
    agent_id: String,
    params: ChatRequest,
}

struct WrapUpPrepared {
    params: ChatRequest,
    history: Vec<ChatMessage>,
}

fn wrap_up_timeout() -> Duration {
    crate::util::env_duration_secs("MAHBOT_WRAP_UP_TIMEOUT_SECS", DEFAULT_WRAP_UP_TIMEOUT_SECS)
}

/// Build Analyst chat params with `purpose`/`agent_id` metadata and optional tool specs. The
/// provider belongs to the caller — see [`WrapUpEntry`].
fn research_params(
    ws: &Workspace,
    purpose: &'static str,
    agent_id: String,
    tool_specs: Option<Vec<ToolSpec>>,
) -> ChatRequest {
    let mut request = chat_request(Role::Analyst, tool_specs, Vec::new());
    request.meta = Some(ChatRequestMeta {
        purpose,
        agent_id,
        role: Role::Analyst.as_str().to_string(),
        usage_role: None,
        usage_user: String::new(),
        workspace: ws.name.clone(),
        ticket_id: None,
    });
    request
}

fn wrap_up_params(ws: &Workspace, agent_id: &str, tool_specs: Vec<ToolSpec>) -> ChatRequest {
    research_params(
        ws,
        "research_wrap_up",
        agent_id.to_string(),
        Some(tool_specs),
    )
}

/// RAII guard for a research-run LLM call: registers with `NON_AGENT_CALLS` under the run's
/// `WorkUnit::Research` group; dropping it removes the entry, so keep the binding alive.
fn research_call_guard(
    kind: &'static str,
    ws_name: &str,
    run_key: &str,
    run_lifetime: bool,
    question: &str,
) -> crate::agent::registry::NonAgentCallGuard {
    crate::agent::registry::NON_AGENT_CALLS.register(
        kind,
        ws_name,
        Some(crate::work_unit::WorkUnit::research(
            run_key.to_string(),
            question.to_string(),
        )),
        run_lifetime,
    )
}

/// Wrap-up stage after a round deadline: per deadline-aborted analyst, load its session, register
/// its queries in the ledger (BEFORE any LLM call), and — only when the session shows a successful
/// tool result — extract findings by replaying the dispatch-time params.
async fn wrap_up_timed_out(
    ws: &Workspace,
    timed_out: Vec<WrapUpEntry>,
    ledger: &mut QueryLedger,
    run_stats: &mut RunStats,
    run_key: &str,
    question: &str,
) -> Vec<AnalystFindings> {
    if timed_out.is_empty() || crate::shutdown::aborting() {
        return Vec::new();
    }
    let stage_deadline = std::time::Instant::now() + wrap_up_timeout();
    // Prepare sequentially (cheap DB reads): load the session, register its queries, gate the LLM
    // call on a successful tool result. Prep always completes, so registration is guaranteed.
    let mut prepared = Vec::new();
    for entry in timed_out {
        if crate::shutdown::aborting() {
            break;
        }
        let history = crate::session::store().load(&entry.agent_id).await;
        let (tool_calls, searches, queries) = extract_query_telemetry_from_history(&history);
        run_stats.tool_calls += tool_calls;
        run_stats.searches += searches;
        for q in &queries {
            if !ledger.register(q) {
                run_stats.repeat_queries += 1;
            }
        }
        let has_success = session_has_successful_tool_result(&history);
        if has_success {
            // The wrap-up replays this conversation's prefix, so it continues on the provider that
            // conversation holds — read here, not guessed at dispatch.
            let stored = crate::session::store().get_provider(&entry.agent_id).await;
            let mut params = entry.params;
            ProviderSelection::resolve(params.slot, &params.model, stored.as_ref())
                .pin(&mut params);
            prepared.push(WrapUpPrepared { params, history });
        }
    }
    // Skip the batch when nothing is prepared or a drain started during the last prep. An expired
    // deadline needs no guard — the deadline arm cancels the tasks.
    if prepared.is_empty() || crate::shutdown::aborting() {
        return Vec::new();
    }
    let _wrap_up_call = research_call_guard("research_wrap_up", &ws.name, run_key, false, question);
    let wrap_up_prompt = load_prompt("research/wrap_up.md");
    let handles: Vec<_> = prepared
        .into_iter()
        .map(|p| {
            let wrap_up_prompt = wrap_up_prompt.clone();
            tokio::spawn(async move {
                let mut messages = p.history;
                messages.push(ChatMessage::user(&wrap_up_prompt));
                crate::agent::extraction::retry_extract_structured_scoped::<AnalystFindings>(
                    &messages,
                    "",
                    &p.params,
                    None,
                    Some(&crate::retry::RetryPolicy::comment()),
                )
                .await
                .ok()
            })
        })
        .collect();
    await_wrap_up_batch(handles, stage_deadline)
        .await
        .into_iter()
        .flatten()
        .filter(|f| !f.claims.is_empty() || !f.unanswered.is_empty())
        .collect()
}

/// True when the session holds a persisted tool result that does not start with the tool-failure
/// marker. A success starting with the marker is misclassified — accepted.
fn session_has_successful_tool_result(history: &[ChatMessage]) -> bool {
    history.iter().any(|m| {
        matches!(
            crate::session::decode_native_history_message(m),
            Some(crate::session::DecodedNativeHistoryMessage::ToolResult { content, .. })
                if !content.starts_with(crate::tools::TOOL_FAILURE_MARKER)
        )
    })
}

/// Await the wrap-up tasks, bounded by the stage deadline and interrupted by drain. Deliberately
/// not shared with [`await_round_members`]: round waits must NOT abort on drain, the wrap-up MUST.
async fn await_wrap_up_batch(
    handles: Vec<tokio::task::JoinHandle<Option<AnalystFindings>>>,
    deadline: std::time::Instant,
) -> Vec<Option<AnalystFindings>> {
    use futures_util::StreamExt;
    use futures_util::stream::FuturesUnordered;

    let cancel = tokio_util::sync::CancellationToken::new();
    let drain = crate::shutdown::drain_wait();
    tokio::pin!(drain);
    let mut pending: FuturesUnordered<_> = handles
        .into_iter()
        .enumerate()
        .map(|(i, mut handle)| {
            let cancel = cancel.clone();
            async move {
                tokio::select! {
                    biased;
                    r = &mut handle => (i, match r {
                        Ok(v) => v,
                        Err(e) if e.is_panic() => {
                            let panic = crate::util::panic_message(&*e.into_panic());
                            tracing::warn!(member = i, %panic, "wrap-up task panicked");
                            None
                        }
                        Err(_) => {
                            tracing::warn!(member = i, "wrap-up task cancelled externally");
                            None
                        }
                    }),
                    () = cancel.cancelled() => {
                        handle.abort();
                        (i, None)
                    }
                }
            }
        })
        .collect();
    let mut out: Vec<Option<AnalystFindings>> = (0..pending.len()).map(|_| None).collect();
    // Each arm fires once, then the cancel token aborts the rest (a permanently-ready arm would
    // starve `pending.next()`).
    let mut drain_fired = false;
    let mut deadline_fired = false;
    while !pending.is_empty() {
        tokio::select! {
            biased;
            () = drain.as_mut(), if !drain_fired => {
                drain_fired = true;
                cancel.cancel();
            }
            Some((i, result)) = pending.next() => out[i] = result,
            () = tokio::time::sleep_until(deadline.into()), if !deadline_fired => {
                deadline_fired = true;
                cancel.cancel();
            }
        }
    }
    out
}

/// Collapse awaited members into analyst runs, splitting out the deadline-aborted ones with their
/// snapshots. Panicked/cancelled members stay plain NoResponse.
fn resolve_round_members_with_timeouts<T>(
    members: Vec<RoundMember<AnalystRun<T>>>,
    snapshots: &[WrapUpEntry],
) -> (Vec<AnalystRun<T>>, Vec<WrapUpEntry>) {
    debug_assert!(snapshots.is_empty() || snapshots.len() == members.len());
    let mut runs = Vec::with_capacity(members.len());
    let mut timed_out = Vec::new();
    for (i, m) in members.into_iter().enumerate() {
        match m {
            RoundMember::Done(run) => runs.push(run),
            RoundMember::TimedOut => {
                runs.push(AnalystRun::NoResponse);
                if let Some(entry) = snapshots.get(i) {
                    timed_out.push(entry.clone());
                } else if !snapshots.is_empty() {
                    // Decomposition has none by design; only research expects one per member.
                    tracing::warn!(
                        member = i,
                        "timed-out member has no wrap-up snapshot — findings unrecoverable"
                    );
                }
            }
            RoundMember::Panicked | RoundMember::Cancelled => runs.push(AnalystRun::NoResponse),
        }
    }
    (runs, timed_out)
}

/// Dispatch a round of analyst members and resolve it: staggered spawn, deadline-bounded await,
/// timeout resolution against the wrap-up snapshots.
async fn dispatch_analyst_round<T, Fut, F>(
    members: Vec<F>,
    deadline: std::time::Instant,
    snapshots: &[WrapUpEntry],
) -> (Vec<AnalystRun<T>>, Vec<WrapUpEntry>)
where
    T: serde::de::DeserializeOwned + Send + 'static,
    Fut: std::future::Future<Output = AnalystRun<T>> + Send + 'static,
    F: FnOnce(crate::agent::RoundOpts) -> Fut + Send + 'static,
{
    let members_out = crate::tools::analyze::run_round(members, deadline).await;
    resolve_round_members_with_timeouts(members_out, snapshots)
}

/// One analyst run. Mirrors analyze's three-state fail-open typing: a parse-failed analyst's raw
/// response is preserved.
enum AnalystRun<T> {
    NoResponse,
    Findings(AnalystRunOutcome<T>),
    /// Agent responded but extraction failed; the raw response is preserved, plus telemetry (its
    /// queries must reach the ledger).
    ParseFailed {
        raw: String,
        tool_calls: usize,
        searches: usize,
        queries: Vec<String>,
    },
}

struct AnalystRunOutcome<T> {
    value: T,
    tool_calls: usize,
    searches: usize,
    queries: Vec<String>,
}

/// Run one analyst on `task` and extract `T` while the agent is alive (KV-cache reuse). Telemetry
/// is folded in from the session history. `run_key` places it in the Running Agents view.
async fn run_structured_analyst<T: serde::de::DeserializeOwned>(
    ws: &Workspace,
    agent_id: &str,
    task: &str,
    extraction_prompt: &str,
    round: crate::agent::RoundOpts,
    run_key: &str,
    question: &str,
) -> AnalystRun<T> {
    let (mut agent, response) = run_default_agent(
        agent_id,
        Role::Analyst,
        ws,
        task,
        false,
        Some(round),
        crate::work_unit::WorkUnit::Research {
            id: run_key.to_string(),
            label: question.to_string(),
        },
    )
    .await;
    let Some(raw) = response else {
        return AnalystRun::NoResponse;
    };
    if raw.trim().is_empty() {
        return AnalystRun::NoResponse;
    }
    let (tool_calls, searches, queries) = extract_query_telemetry(&agent);
    match agent
        .extract_verdict::<T>(extraction_prompt, None, None)
        .await
    {
        Ok(value) => AnalystRun::Findings(AnalystRunOutcome {
            value,
            tool_calls,
            searches,
            queries,
        }),
        Err(_) => AnalystRun::ParseFailed {
            raw,
            tool_calls,
            searches,
            queries,
        },
    }
}

/// Build a round member closure: run one analyst on `task` and extract `T`. Owned values keep the
/// boxed future `'static` + `Send`.
fn make_round_member<T: serde::de::DeserializeOwned + Send>(
    ws: Workspace,
    agent_id: String,
    task: String,
    extraction_prompt: String,
    run_key: String,
    question: String,
) -> impl FnOnce(crate::agent::RoundOpts) -> futures_util::future::BoxFuture<'static, AnalystRun<T>> + Send
{
    move |round| {
        Box::pin(async move {
            run_structured_analyst::<T>(
                &ws,
                &agent_id,
                &task,
                &extraction_prompt,
                round,
                &run_key,
                &question,
            )
            .await
        })
    }
}

/// Collect a round's evidence from its analyst runs: register queries, collect claims + URLs,
/// accumulate telemetry, preserve parse-failed raws (fail-open).
fn collect_evidence(
    runs: &[AnalystRun<AnalystFindings>],
    ledger: &mut QueryLedger,
    run_stats: &mut RunStats,
) -> EvidenceRound {
    let mut round = EvidenceRound::default();
    for run in runs {
        let run = match run {
            AnalystRun::NoResponse => {
                run_stats.failed_analysts += 1;
                continue;
            }
            AnalystRun::ParseFailed {
                raw,
                tool_calls,
                searches,
                queries,
            } => {
                run_stats.failed_analysts += 1;
                run_stats.tool_calls += tool_calls;
                run_stats.searches += searches;
                // Failed analysts' queries still reach the ledger and the summary telemetry; they
                // do not drive the saturation signal (`round.queries` stays from successful
                // analysts).
                for q in queries {
                    if !ledger.register(q) {
                        run_stats.repeat_queries += 1;
                    }
                }
                round.raw_reports.push(raw.clone());
                continue;
            }
            AnalystRun::Findings(run) => run,
        };
        run_stats.tool_calls += run.tool_calls;
        run_stats.searches += run.searches;
        for q in &run.queries {
            round.queries += 1;
            if !ledger.register(q) {
                round.repeat_queries += 1;
                run_stats.repeat_queries += 1;
            }
        }
        for claim in &run.value.claims {
            round.claims.push(claim.clone());
            if !claim.source.is_empty() {
                round.urls.push(claim.source.clone());
            }
        }
        round
            .unanswered
            .extend(run.value.unanswered.iter().cloned());
    }
    round
}

/// Orchestrator chat params: cheap Analyst model, constant model/effort/tools across a run's
/// coordination calls (KV-cache friendly). The run holds ONE provider, so a blip does not move the
/// next call.
fn orchestrator_params(
    ws: &Workspace,
    purpose: &'static str,
    held: &mut ProviderSelection,
) -> ChatRequest {
    let mut request = research_params(
        ws,
        purpose,
        crate::address::AgentAddress::research_orchestrator(&ws.name).id(),
        None,
    );
    held.apply(&mut request);
    request
}

/// Structured orchestrator extraction via the hardened scoped retry loop; the workspace context is
/// prepended as the leading system message.
async fn orchestrator_extract<T: serde::de::DeserializeOwned>(
    ws: &Workspace,
    purpose: &'static str,
    prompt: &str,
    validate: Option<&crate::ExtractionValidator<T>>,
    run_key: &str,
    question: &str,
    held: &mut ProviderSelection,
) -> Result<T> {
    let _call = research_call_guard(purpose, &ws.name, run_key, false, question);
    let params = orchestrator_params(ws, purpose, held);
    let mut messages = Vec::with_capacity(2);
    crate::prompt::prepend_general_context(&mut messages, ws).await;
    messages.push(ChatMessage::user(prompt));
    crate::agent::extraction::retry_extract_structured_scoped::<T>(
        &messages, "", &params, validate, None,
    )
    .await
    .map_err(|e| anyhow::anyhow!("orchestrator extraction '{purpose}' failed: {e}"))
}

/// Round 0: two decomposition plans merged into one with provenance (budget: 2 decomposers), sized
/// to the run's allowance and fitted by merging directions if too wide. On merge failure every
/// valid plan is concatenated and fitted the same way; only when ALL decomposers failed does this
/// error. A parse-failed decomposer's raw is NOT preserved — plans are steering.
#[expect(clippy::too_many_arguments)]
async fn round0_decompose(
    ws: &Workspace,
    question: &str,
    budget: &mut ResearchBudget,
    run_stats: &mut RunStats,
    deadline: std::time::Instant,
    run_root: &str,
    captured: &mut Vec<String>,
    run_key: &str,
    held: &mut ProviderSelection,
) -> Result<(MergedPlan, Option<String>)> {
    budget
        .try_reserve(DECOMPOSE_FAN_OUT)
        .map_err(anyhow::Error::msg)?;
    let max_slots = plan_slot_budget(budget);
    let max_slots_arg = max_slots.to_string();
    let task_template = load_prompt("research/decompose.md");
    let extraction_prompt = load_prompt("extraction/decompose.md");
    let members: Vec<_> = (0..DECOMPOSE_FAN_OUT)
        .map(|i| {
            let ws = ws.clone();
            let question = question.to_string();
            let task = substitute(
                &task_template,
                &[
                    ("{{question}}", &question),
                    ("{{run_root}}", run_root),
                    ("{{max_slots}}", &max_slots_arg),
                ],
            );
            let agent_id =
                crate::address::AgentAddress::research(&ws.name, &format!("decompose_{i}")).id();
            captured.push(agent_id.clone());
            make_round_member::<DecompositionPlan>(
                ws,
                agent_id,
                task,
                extraction_prompt.clone(),
                run_key.to_string(),
                question.clone(),
            )
        })
        .collect();
    let plans: Vec<_> = dispatch_analyst_round(members, deadline, &[]).await.0;
    let mut valid = Vec::new();
    for run in plans {
        match run {
            AnalystRun::Findings(o) => valid.push(o.value),
            AnalystRun::NoResponse | AnalystRun::ParseFailed { .. } => {
                run_stats.failed_analysts += 1;
            }
        }
    }
    if valid.is_empty() {
        anyhow::bail!("all decomposition analysts failed — no research plan produced");
    }
    if let Ok(mut plan) =
        merge_decomposition_plans(ws, question, &valid, max_slots, run_key, held).await
    {
        resolve_merged_plan_ids(&mut plan, &valid);
        // The validator already rejected an over-wide plan; fitting is the deterministic backstop.
        fit_plan_to_slots(&mut plan, max_slots);
        Ok((plan, None))
    } else {
        // Fail-open: a failed merge must never lose the run — every valid plan's directions are
        // concatenated and fitted like a merged plan.
        let mut plan = concatenated_plan(&valid);
        if plan.sub_questions.is_empty() {
            anyhow::bail!("all decomposition plans were empty — no research plan produced");
        }
        fit_plan_to_slots(&mut plan, max_slots);
        Ok((plan, Some(PLAN_MERGE_FAILED.to_string())))
    }
}

/// Every valid decomposition plan's directions in one plan, exact duplicates dropped — the
/// merge-failure fallback, which keeps every decomposer's scope rather than the first plan's only;
/// `from_id` stays the item's global flat id, matching the merge's provenance numbering.
fn concatenated_plan(plans: &[DecompositionPlan]) -> MergedPlan {
    let mut seen: Vec<String> = Vec::new();
    let mut sub_questions = Vec::new();
    for (id, sq) in plans
        .iter()
        .flat_map(|p| p.sub_questions.iter())
        .enumerate()
    {
        let key = normalize_claim(sq.question.trim_end_matches('.'));
        if seen.contains(&key) {
            continue;
        }
        seen.push(key);
        sub_questions.push(MergedSubQuestion {
            question: sq.question.clone(),
            evidence_needed: sq.evidence_needed.clone(),
            risk: sq.risk.clone(),
            from_id: id,
            also_ids: Vec::new(),
        });
    }
    MergedPlan {
        sub_questions,
        dropped: Vec::new(),
    }
}

fn render_plans_with_ids(plans: &[DecompositionPlan]) -> String {
    let mut out = String::new();
    let mut id = 0usize;
    for (p, plan) in plans.iter().enumerate() {
        let _ = writeln!(out, "Plan {p}:");
        for sq in &plan.sub_questions {
            let _ = writeln!(
                out,
                "- {id}: {} [evidence: {}, risk: {}]",
                sq.question, sq.evidence_needed, sq.risk
            );
            id += 1;
        }
    }
    out
}

/// Merge 1–2 plans into one with provenance (not budgeted), sized to `max_slots` — the merge
/// decides the width, so it is told the allowance.
async fn merge_decomposition_plans(
    ws: &Workspace,
    question: &str,
    plans: &[DecompositionPlan],
    max_slots: usize,
    run_key: &str,
    held: &mut ProviderSelection,
) -> Result<MergedPlan> {
    let max_slots_arg = max_slots.to_string();
    let prompt = substitute(
        &load_prompt("research/decompose_merge.md"),
        &[
            ("{{question}}", question),
            ("{{plans}}", &render_plans_with_ids(plans)),
            ("{{max_slots}}", &max_slots_arg),
        ],
    );
    let plans_owned = plans.to_vec();
    orchestrator_extract::<MergedPlan>(
        ws,
        "decompose_merge",
        &prompt,
        Some(&move |p| validate_merged_plan(p, &plans_owned, max_slots)),
        run_key,
        question,
        held,
    )
    .await
}

/// The items as the flat id universe — (plan, item) order, matching [`render_plans_with_ids`].
fn plan_item_table(plans: &[DecompositionPlan]) -> Vec<Vec<String>> {
    plans
        .iter()
        .map(|p| p.sub_questions.iter().map(|s| s.question.clone()).collect())
        .collect()
}

/// Fill merged entries' text from the cited items — the model's copied text is never used. An entry
/// citing several items keeps every question and evidence need and the highest risk.
fn resolve_merged_plan_ids(plan: &mut MergedPlan, plans: &[DecompositionPlan]) {
    let items = plan_item_table(plans);
    let table = crate::consensus::ItemTable::new(&items);
    for sq in &mut plan.sub_questions {
        let Some((p, i)) = table.resolve_index(sq.from_id) else {
            continue;
        };
        let first = &plans[p].sub_questions[i];
        let mut question = first.question.trim_end_matches('.').to_string();
        let mut evidence = first.evidence_needed.trim_end_matches('.').to_string();
        let mut seen = vec![normalize_claim(&question)];
        let mut risk = first.risk.clone();
        for &id in &sq.also_ids {
            let Some((p, i)) = table.resolve_index(id) else {
                continue;
            };
            let other = &plans[p].sub_questions[i];
            let key = normalize_claim(other.question.trim_end_matches('.'));
            if seen.contains(&key) {
                risk = max_confidence(&risk, &other.risk);
                continue;
            }
            seen.push(key);
            fold_text(
                &mut question,
                &mut evidence,
                &mut risk,
                &other.question,
                &other.evidence_needed,
                &other.risk,
            );
        }
        sq.question = question;
        sq.evidence_needed = evidence;
        sq.risk = risk;
    }
}

/// Validate a merged plan by id-based coverage: every cited id in range, no duplicate placement,
/// and every input item appearing exactly once across `from_id`/`also_ids` plus dropped. Silent
/// dropout and a non-duplicate drop are rejected. The plan must also fit `max_slots`.
fn validate_merged_plan(
    plan: &MergedPlan,
    plans: &[DecompositionPlan],
    max_slots: usize,
) -> Result<(), String> {
    let items = plan_item_table(plans);
    let table = crate::consensus::ItemTable::new(&items);
    let mut covered = HashSet::new();
    let mut mark = |id: usize, where_: &str| -> Result<(), String> {
        if id >= table.len() {
            return Err(format!("{where_}: out-of-range item id {id}"));
        }
        if !covered.insert(id) {
            return Err(format!("{where_}: item {id} covered more than once"));
        }
        Ok(())
    };
    for (i, sq) in plan.sub_questions.iter().enumerate() {
        mark(sq.from_id, &format!("merged sub-question {i}"))?;
        for &id in &sq.also_ids {
            mark(id, &format!("merged sub-question {i} also_ids"))?;
        }
    }
    for (i, d) in plan.dropped.iter().enumerate() {
        mark(d.id, &format!("dropped entry {i}"))?;
    }
    for id in 0..table.len() {
        if !covered.contains(&id) {
            return Err(format!(
                "silent dropout: input plan item {id} is never covered by the merged plan or dropped list"
            ));
        }
    }
    if plan.sub_questions.is_empty() {
        return Err(
            "the merged plan has no directions — the question's scope must be split into \
                    researchable sub-questions"
                .to_string(),
        );
    }
    let mut resolved = plan.clone();
    resolve_merged_plan_ids(&mut resolved, plans);
    let kept: Vec<String> = resolved
        .sub_questions
        .iter()
        .map(|sq| sq.question.clone())
        .collect();
    for d in &plan.dropped {
        let Some((p, i)) = table.resolve_index(d.id) else {
            continue; // already rejected by the coverage pass above
        };
        let dropped = &plans[p].sub_questions[i].question;
        if !is_duplicate_drop(dropped, &kept) {
            return Err(format!(
                "dropped item {} ({dropped}) is not a duplicate of any kept direction — fold it \
                 into the direction it belongs to instead; the split stays complete, only genuine \
                 duplicates may be dropped",
                d.id
            ));
        }
    }
    let cost = plan_slot_cost(&resolved);
    if cost > max_slots {
        return Err(format!(
            "plan too wide: {} directions cost {cost} analyst slots (a high-risk direction costs \
             two), but the run can spend {max_slots} on the plan and must keep the rest for gap \
             rounds and verification — fold closely related directions into one",
            plan.sub_questions.len()
        ));
    }
    Ok(())
}

/// A drop is allowed only when every word of the dropped direction appears in a kept one (case and
/// punctuation insensitive). Dropping distinct scope to fit the allowance is what a merge may never
/// do: the model must fold it into the direction it belongs to instead. A re-phrased duplicate is
/// rejected too — the merge retries, and the complete fallback covers it.
fn is_duplicate_drop(dropped: &str, kept: &[String]) -> bool {
    fn words(text: &str) -> HashSet<String> {
        normalize_claim(text)
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(str::to_string)
            .collect()
    }
    let dropped = words(dropped);
    !dropped.is_empty() && kept.iter().any(|k| dropped.is_subset(&words(k)))
}

/// Round 1's product: the round's evidence, the snapshots of aborted analysts (the caller
/// checkpoints FIRST, then wraps up), and the directions the round examined. The rest stay out,
/// which is how the answer names them.
struct Round1Output {
    round: EvidenceRound,
    timed_out: Vec<WrapUpEntry>,
    examined: Vec<usize>,
}

/// Round 1: one analyst per sub-question, two for high-risk items (a decorrelated angle),
/// dispatched as far as the allowance carries. The rest stay unexamined and are named in the
/// answer.
#[expect(clippy::too_many_arguments)]
async fn round1_research(
    ws: &Workspace,
    question: &str,
    plan: &MergedPlan,
    budget: &mut ResearchBudget,
    ledger: &mut QueryLedger,
    run_stats: &mut RunStats,
    deadline: std::time::Instant,
    run_root: &str,
    captured: &mut Vec<String>,
    run_key: &str,
) -> Round1Output {
    let costs: Vec<usize> = plan.sub_questions.iter().map(sub_question_slots).collect();
    let (dispatch, cost) = plan_prefix(&costs, plan_slot_budget(budget));
    let mut out = Round1Output {
        round: EvidenceRound::default(),
        timed_out: Vec::new(),
        examined: Vec::new(),
    };
    if dispatch == 0 {
        tracing::warn!(
            spent = %budget.spent,
            cap = %budget.cap,
            first_direction_cost = costs.first().copied().unwrap_or_default(),
            "research allowance left for the plan cannot carry the first direction — no plan \
             direction dispatched"
        );
        return out;
    }
    // Never dispatch after the round's deadline or a stop request — the rest are named in the
    // answer.
    if std::time::Instant::now() >= deadline
        || crate::shutdown::aborting()
        || crate::stop::cancelled(run_key)
    {
        return out;
    }
    // `plan_prefix` sized against `plan_slot_budget`, so the reservation fits by construction.
    budget.spent += cost;
    let task_template = load_prompt("research/round1.md");
    let extraction_prompt = load_prompt("extraction/findings.md");
    let angles = load_analyst_angles();
    // Dispatch-time wrap-up snapshots: frozen params + tool schemas captured before spawn.
    let wrap_up_specs = role_tool_specs(ws);
    let mut settled = vec![false; plan.sub_questions.len()];
    let mut idx = 0usize;
    let ledger_snapshot = ledger.render();
    let mut members = Vec::new();
    let mut member_dirs: Vec<usize> = Vec::new();
    let mut snapshots: Vec<WrapUpEntry> = Vec::new();
    for i in 0..dispatch {
        let sq = &plan.sub_questions[i];
        for k in 0..=usize::from(sq.risk == "high") {
            let ws = ws.clone();
            let question = question.to_string();
            let mut task = substitute(
                &task_template,
                &[
                    ("{{question}}", &question),
                    ("{{sub_question}}", &sq.question),
                    ("{{evidence_needed}}", &sq.evidence_needed),
                    ("{{query_ledger}}", &ledger_snapshot),
                    ("{{run_root}}", run_root),
                ],
            );
            // KV-cache discipline: vary ONLY the user message (the angle); second analysts get a
            // distinct angle each (cycled).
            if k == 1 && !angles.is_empty() {
                task.push_str("\n\nResearch angle:\n");
                task.push_str(&angles[idx % angles.len()]);
            }
            let agent_id =
                crate::address::AgentAddress::research(&ws.name, &format!("r1_{idx}")).id();
            captured.push(agent_id.clone());
            snapshots.push(WrapUpEntry {
                agent_id: agent_id.clone(),
                params: wrap_up_params(&ws, &agent_id, wrap_up_specs.clone()),
            });
            idx += 1;
            member_dirs.push(i);
            members.push(make_round_member::<AnalystFindings>(
                ws,
                agent_id,
                task,
                extraction_prompt.clone(),
                run_key.to_string(),
                question.clone(),
            ));
        }
    }
    let (runs, timed_out) = dispatch_analyst_round(members, deadline, &snapshots).await;
    // A direction is examined when at least one of its analysts produced a response.
    for (dir, run) in member_dirs.iter().zip(&runs) {
        if !matches!(run, AnalystRun::NoResponse) {
            settled[*dir] = true;
        }
    }
    // collect_evidence runs first so the wrap-up's registrations cannot skew this round's
    // saturation counters.
    out.round = collect_evidence(&runs, ledger, run_stats);
    out.timed_out = timed_out;
    out.examined = settled
        .iter()
        .enumerate()
        .filter(|(_, settled)| **settled)
        .map(|(i, _)| i)
        .collect();
    out
}

/// Interim consolidation: extract the structured gap list (not budgeted). `None` marks an
/// extraction failure — surface it, never collapse it into "coverage completion".
async fn extract_gap_list(
    ws: &Workspace,
    question: &str,
    acc: &AccumulatedEvidence,
    plan: &MergedPlan,
    run_key: &str,
    held: &mut ProviderSelection,
) -> Option<GapList> {
    let evidence = render_accumulated_evidence(acc, true);
    let plan_json = serde_json::to_string(plan).unwrap_or_default();
    let prompt = substitute(
        &load_prompt("research/gap_extract.md"),
        &[
            ("{{question}}", question),
            ("{{plan}}", &plan_json),
            ("{{evidence}}", &evidence),
        ],
    );
    let plan_owned = plan.clone();
    orchestrator_extract::<GapList>(
        ws,
        "gap_extract",
        &prompt,
        Some(&move |g| validate_gap_list(g, &plan_owned)),
        run_key,
        question,
        held,
    )
    .await
    .ok()
}

/// Validate the gap list: every gap's `traces_to` is a 0-based index into the plan's sub-questions.
fn validate_gap_list(gaps: &GapList, plan: &MergedPlan) -> Result<(), String> {
    for g in &gaps.gaps {
        if g.traces_to >= plan.sub_questions.len() {
            return Err(format!(
                "gap '{}' traces to plan sub-question {} but the merged plan has only {} sub-questions",
                g.item,
                g.traces_to,
                plan.sub_questions.len()
            ));
        }
    }
    Ok(())
}

fn gap_items(gaps: &[Gap]) -> Vec<String> {
    gaps.iter().map(|g| g.item.clone()).collect()
}

/// Run one gap round: fresh analysts, one per gap. Returns the runs plus dispatch-time snapshots of
/// analysts aborted by the round deadline (the caller wraps up AFTER collecting evidence).
#[expect(clippy::too_many_arguments)]
async fn run_gap_round(
    ws: &Workspace,
    question: &str,
    gaps: &[&Gap],
    ledger: &QueryLedger,
    deadline: std::time::Instant,
    run_root: &str,
    captured: &mut Vec<String>,
    run_key: &str,
) -> (Vec<AnalystRun<AnalystFindings>>, Vec<WrapUpEntry>) {
    let task_template = load_prompt("research/gap.md");
    let extraction_prompt = load_prompt("extraction/findings.md");
    let ledger_snapshot = ledger.render();
    let mut members: Vec<_> = Vec::new();
    let mut snapshots: Vec<WrapUpEntry> = Vec::new();
    let wrap_up_specs = role_tool_specs(ws);
    for (i, gap) in gaps.iter().enumerate() {
        let ws = ws.clone();
        let question = question.to_string();
        let task = substitute(
            &task_template,
            &[
                ("{{question}}", &question),
                (
                    "{{gaps}}",
                    &format!(
                        "- [{}] {} (traces to: plan sub-question {})",
                        gap.kind, gap.item, gap.traces_to
                    ),
                ),
                ("{{query_ledger}}", &ledger_snapshot),
                ("{{run_root}}", run_root),
            ],
        );
        let agent_id = crate::address::AgentAddress::research(&ws.name, &format!("gap_{i}")).id();
        captured.push(agent_id.clone());
        snapshots.push(WrapUpEntry {
            agent_id: agent_id.clone(),
            params: wrap_up_params(&ws, &agent_id, wrap_up_specs.clone()),
        });
        members.push(make_round_member::<AnalystFindings>(
            ws,
            agent_id,
            task,
            extraction_prompt.clone(),
            run_key.to_string(),
            question.clone(),
        ));
    }
    dispatch_analyst_round(members, deadline, &snapshots).await
}

/// Record a worker-round marker — a GATE-SKIP or an OUTCOME; one per key. Only the PRE-LOOP key-0
/// round is re-examined on boot resume; a post-progress gate-skip is FINAL.
fn set_worker_marker(state: &mut ResearchState, round_key: usize, suffix: &str) {
    let marker = format!("worker round {round_key} {suffix}");
    clear_worker_markers(state, round_key);
    state.markers.push(marker);
}

fn clear_worker_markers(state: &mut ResearchState, round_key: usize) {
    state
        .markers
        .retain(|m| !m.starts_with(&format!("worker round {round_key} ")));
}

/// Claim a worker round at DISPATCH. The claim is IN-MEMORY until the next per-round save, so a
/// crash mid-worker loses it and boot resume re-dispatches (accepted crash-duplicate pin).
fn claim_worker_round(state: &mut ResearchState, round_key: usize) {
    if !state.worker_rounds_done.contains(&round_key) {
        state.worker_rounds_done.push(round_key);
    }
    clear_worker_markers(state, round_key);
}

/// Un-claim a round dispatched but never completed. Only key 0 is re-attempted by boot resume.
fn unclaim_worker_round(state: &mut ResearchState, round_key: usize) {
    state.worker_rounds_done.retain(|k| *k != round_key);
}

/// One worker round: a Worker sub-agent builds prototypes in the per-run folder against the current
/// gap list. Blocks on the worker (never hard timed out — the loop-top checks then skip the
/// following gap rounds). The response is kept verbatim for the detail file, never the answer.
#[expect(clippy::too_many_arguments)]
async fn run_worker_round(
    job_id: &str,
    run_root: &str,
    ws: &Workspace,
    question: &str,
    budget: &ResearchBudget,
    gap_list: &GapList,
    deadline: std::time::Instant,
    state: &mut ResearchState,
    round_key: usize,
) {
    if budget.is_exhausted() {
        set_worker_marker(state, round_key, "skipped — analyst budget exhausted");
        return;
    }
    if std::time::Instant::now() >= deadline {
        set_worker_marker(state, round_key, "skipped — round deadline expired");
        return;
    }
    if crate::shutdown::aborting() {
        set_worker_marker(state, round_key, "skipped — shutdown/drain");
        return;
    }
    if crate::stop::cancelled(job_id) {
        set_worker_marker(state, round_key, "skipped — run cancelled");
        return;
    }
    if std::time::Instant::now() + WORKER_MIN_REMAINING >= deadline {
        set_worker_marker(
            state,
            round_key,
            "skipped — less than 30 minutes remaining until the round deadline",
        );
        return;
    }
    // Claimed at dispatch, in-memory until the next checkpoint — only key 0 is re-dispatched.
    claim_worker_round(state, round_key);
    let evidence = render_accumulated_evidence(&state.acc, true);
    let gaps = gap_items(&gap_list.gaps).join("\n");
    let task = substitute(
        &load_prompt("synthesis/worker_brief.md"),
        &[
            ("{{question}}", question),
            ("{{evidence}}", &evidence),
            ("{{gaps}}", &gaps),
            ("{{run_root}}", run_root),
        ],
    );
    let worker_ws = Workspace::ephemeral_run(job_id, Path::new(run_root));
    let agent_id = crate::address::AgentAddress::research(&ws.name, "worker").id();
    // Command collection happens after the run completes — a crash mid-worker loses the session
    // from the sanitizer (accepted: only key 0 is re-dispatched, with a fresh agent id).
    let (agent, response) = run_default_agent(
        &agent_id,
        Role::Worker,
        &worker_ws,
        &task,
        false,
        None,
        crate::work_unit::WorkUnit::Research {
            id: job_id.to_string(),
            label: question.to_string(),
        },
    )
    .await;
    state
        .capture_round(job_id, &[agent_id], Path::new(run_root))
        .await;
    if let Some(text) = response {
        tracing::info!(job = %job_id, worker_round = round_key, "Worker round completed");
        if !text.trim().is_empty() {
            state.worker_reports.push(text);
            crate::research_cleanup::write_worker_reports(
                Path::new(run_root),
                job_id,
                &state.worker_reports,
            )
            .await;
        }
    } else {
        // A deliberate stop — cancel, shutdown, workspace freeze — is not a failure: the round is
        // left for the resume, and the marker says what stopped it.
        let outcome = if agent.cut_short() {
            "cancelled"
        } else {
            "failed"
        };
        unclaim_worker_round(state, round_key);
        set_worker_marker(state, round_key, outcome);
    }
}

/// Two counters: `round_index` is the persisted resume pointer, `rounds_dispatched` the answer
/// telemetry. Checkpoint AFTER EACH gap round: the gap-loop locals are not derivable from the
/// evidence, so a crash mid-loop would re-run the ENTIRE gap stage. Boot resume re-attempts ONLY
/// the pre-loop worker round (key 0).
#[expect(clippy::too_many_arguments, clippy::too_many_lines)]
async fn gap_rounds(
    ws: &Workspace,
    question: &str,
    plan: &MergedPlan,
    budget: &mut ResearchBudget,
    state: &mut ResearchState,
    run_stats: &mut RunStats,
    deadline: std::time::Instant,
    job_id: &str,
    run_root: &str,
    recovered: &mut Vec<AnalystFindings>,
    held: &mut ProviderSelection,
) -> GapRoundsOutcome {
    // Cumulative across boot resumes: seed the count from the checkpoint so the "rounds used"
    // telemetry covers the whole run.
    let mut outcome = GapRoundsOutcome {
        abstention: None,
        unresolved: Vec::new(),
        rounds_dispatched: state.gap_outcome.rounds_dispatched,
        incomplete: None,
    };
    // Manual-cancel gate before any further orchestrator call or round.
    if crate::stop::cancelled(job_id) {
        return GapRoundsOutcome::default();
    }
    let initial_list = match state.gap_list.take() {
        Some(list) => Some(list),
        None => extract_gap_list(ws, question, &state.acc, plan, job_id, held).await,
    };
    let Some(mut gap_list) = initial_list else {
        outcome.incomplete = Some(GAP_EXTRACTION_FAILED.to_string());
        return outcome;
    };
    if !gap_list.gaps.is_empty() && !state.worker_rounds_done.contains(&0) {
        run_worker_round(
            job_id, run_root, ws, question, budget, &gap_list, deadline, state, 0,
        )
        .await;
    }
    let mut round_index = state.round_index;
    loop {
        if crate::shutdown::aborting()
            || crate::stop::cancelled(job_id)
            || budget.is_exhausted()
            // Round-wide deadline expired: further rounds would be spawned and instantly aborted.
            || std::time::Instant::now() >= deadline
        {
            outcome.unresolved = gap_items(&gap_list.gaps);
            return outcome;
        }
        let gaps = &gap_list.gaps;
        if gaps.is_empty() {
            return outcome;
        }
        let width = GAP_ROUND_WIDTHS[round_index.min(GAP_ROUND_WIDTHS.len() - 1)];
        let targeted: Vec<&Gap> = gaps.iter().take(width).collect();
        // The verification pass's slots are never spent on gap rounds: a round that would leave it
        // short is not started.
        if budget.cap.saturating_sub(budget.spent)
            < targeted.len() + crate::tools::analyze::VERIFY_MAX_ANALYSTS
        {
            outcome.unresolved = gap_items(gaps);
            return outcome;
        }
        round_index += 1;
        if budget.try_reserve(targeted.len()).is_err() {
            outcome.unresolved = gap_items(gaps);
            return outcome;
        }
        let mut round_agents: Vec<String> = Vec::new();
        let (runs, timed_out) = run_gap_round(
            ws,
            question,
            &targeted,
            &state.ledger,
            deadline,
            run_root,
            &mut round_agents,
            job_id,
        )
        .await;
        state
            .capture_round(job_id, &round_agents, Path::new(run_root))
            .await;
        // A gap round does NOT settle the plan direction its gap traces to — it answers a narrower
        // follow-up.
        let round = collect_evidence(&runs, &mut state.ledger, run_stats);
        // Wrap-up stays BEFORE the per-round checkpoint here (unlike round 1): the loop's early
        // returns follow this position and the final round's wrap-up must survive them.
        recovered.extend(
            wrap_up_timed_out(
                ws,
                timed_out,
                &mut state.ledger,
                run_stats,
                job_id,
                question,
            )
            .await,
        );
        let (new_urls, pending) = state.acc.absorb(&round);
        let novel_claims = annotate_round(
            ws,
            &mut state.acc,
            &pending,
            &mut state.markers,
            job_id,
            question,
            held,
        )
        .await;
        outcome.rounds_dispatched += 1;
        // A round whose analysts only re-asked already-asked queries counts as no-progress.
        let all_repeat_queries = round.queries > 0 && round.queries == round.repeat_queries;
        if (new_urls == 0 && novel_claims == 0) || all_repeat_queries {
            // Structural quiet-round signal: no new claims and no new sources. A
            // weak-duplicate-only round also lands here — intended premature-saturation protection.
            if let Some(reason) = check_answerability(ws, question, &state.acc, job_id, held).await
            {
                outcome.abstention = Some(reason);
                outcome.unresolved = gap_items(gaps);
                return outcome;
            }
        }
        if new_urls != 0 || novel_claims != 0 {
            let Some(next_gap_list) =
                extract_gap_list(ws, question, &state.acc, plan, job_id, held).await
            else {
                outcome.incomplete = Some(GAP_EXTRACTION_FAILED.to_string());
                outcome.unresolved = gap_items(gaps);
                return outcome;
            };
            gap_list = next_gap_list;
            // Post-progress worker round (key = this gap round's index), against the refreshed gap
            // list.
            if !gap_list.gaps.is_empty() && !state.worker_rounds_done.contains(&round_index) {
                run_worker_round(
                    job_id,
                    run_root,
                    ws,
                    question,
                    budget,
                    &gap_list,
                    deadline,
                    state,
                    round_index,
                )
                .await;
            }
        }
        state.round_index = round_index;
        state.gap_outcome.rounds_dispatched = outcome.rounds_dispatched;
        state.budget_spent = budget.spent;
        state.gap_list = Some(gap_list.clone());
        state.save(job_id).await;
    }
}

/// Per-round claim annotation pass: classify each pending claim against the accumulated claims in
/// one orchestrator call.
async fn annotate_claims(
    ws: &Workspace,
    existing: &[Claim],
    weak: &WeakLinks,
    pending: &[Claim],
    run_key: &str,
    question: &str,
    held: &mut ProviderSelection,
) -> Result<AnnotationPass> {
    let mut existing_claims = String::new();
    for (i, c) in existing.iter().enumerate() {
        let _ = writeln!(existing_claims, "{i}: {}", c.claim);
        existing_claims.push_str(&render_weak_hints(weak, i));
    }
    let mut pending_claims = String::new();
    for (i, c) in pending.iter().enumerate() {
        let _ = writeln!(pending_claims, "{i}: {}", c.claim);
    }
    let mut user = substitute(
        &load_prompt("research/annotate.md"),
        &[
            ("{{existing_claims}}", &existing_claims),
            ("{{pending_claims}}", &pending_claims),
        ],
    );
    user.push_str("\n\n");
    user.push_str(&load_prompt("extraction/annotate.md"));
    let existing_owned = existing.to_vec();
    let pending_owned = pending.to_vec();
    orchestrator_extract::<AnnotationPass>(
        ws,
        "claim_annotate",
        &user,
        Some(&move |a| validate_annotations(a, &existing_owned, &pending_owned)),
        run_key,
        question,
        held,
    )
    .await
}

/// Validate an annotation pass: every pending claim annotated exactly once;
/// `duplicate`/`contradicts` cite an in-range existing claim; `novel` cites nothing; the note is
/// present exactly for "contradicts".
fn validate_annotations(
    pass: &AnnotationPass,
    existing: &[Claim],
    pending: &[Claim],
) -> Result<(), String> {
    let mut ids: Vec<usize> = pass.annotations.iter().map(|a| a.new_id).collect();
    ids.sort_unstable();
    let expected: Vec<usize> = (0..pending.len()).collect();
    if ids != expected {
        return Err(format!(
            "annotation pass must annotate every new claim exactly once: ids {ids:?} != 0..{}",
            pending.len()
        ));
    }
    for a in &pass.annotations {
        let verdict = a.verdict.as_str();
        if !matches!(verdict, "novel" | "duplicate" | "contradicts") {
            return Err(format!(
                "verdict '{verdict}' not in [novel, duplicate, contradicts]"
            ));
        }
        let has_note = a
            .contradiction
            .as_deref()
            .is_some_and(|c| !c.trim().is_empty());
        if (verdict == "contradicts") != has_note {
            return Err(format!(
                "verdict '{verdict}' for new claim {} must carry the contradiction note exactly when it contradicts",
                a.new_id
            ));
        }
        if verdict == "novel" {
            if a.existing_id.is_some() {
                return Err(format!(
                    "novel annotation for new claim {} must not cite an existing claim",
                    a.new_id
                ));
            }
            continue;
        }
        let Some(existing_id) = a.existing_id else {
            return Err(format!(
                "{verdict} annotation for new claim {} must cite an existing claim",
                a.new_id
            ));
        };
        if existing_id >= existing.len() {
            return Err(format!(
                "existing_id {existing_id} out of range ({} existing claims)",
                existing.len()
            ));
        }
    }
    Ok(())
}

/// Confirm pass over a round's mutating links: one lightweight extraction re-judging each pair.
/// Fail-closed: every pair judged exactly once; a failed call maps to all-weak + marker.
async fn confirm_links(
    ws: &Workspace,
    existing: &[Claim],
    pending: &[Claim],
    pass: &AnnotationPass,
    run_key: &str,
    question: &str,
    held: &mut ProviderSelection,
) -> Result<ConfirmPass> {
    let mut links = String::new();
    for a in pass.annotations.iter().filter(|a| a.verdict != "novel") {
        let existing_id = a
            .existing_id
            .expect("mutating verdict cites an existing claim");
        let p = &pending[a.new_id];
        let e = &existing[existing_id];
        let _ = writeln!(
            links,
            "- new claim {}: \"{}\" [{}] ↔ existing claim {}: \"{}\" (annotation: {})",
            a.new_id, p.claim, p.confidence, existing_id, e.claim, a.verdict
        );
    }
    let mut user = substitute(
        &load_prompt("research/confirm.md"),
        &[("{{links}}", &links)],
    );
    user.push_str("\n\n");
    user.push_str(&load_prompt("extraction/confirm.md"));
    // The validator captures the mutating new_ids — pair identity is pinned by the annotation pass.
    let mutating: Vec<usize> = pass
        .annotations
        .iter()
        .filter(|a| a.verdict != "novel")
        .map(|a| a.new_id)
        .collect();
    orchestrator_extract::<ConfirmPass>(
        ws,
        "confirm_links",
        &user,
        Some(&move |c| validate_confirm(c, &mutating)),
        run_key,
        question,
        held,
    )
    .await
}

/// Validate a confirm pass: exactly the mutating links judged, each once; verdicts in [confirm,
/// reject].
fn validate_confirm(pass: &ConfirmPass, mutating: &[usize]) -> Result<(), String> {
    let mut ids: Vec<usize> = pass.links.iter().map(|l| l.new_id).collect();
    ids.sort_unstable();
    let mut expected = mutating.to_vec();
    expected.sort_unstable();
    if ids != expected {
        return Err(format!(
            "confirm pass must judge exactly the mutating links (new_ids {expected:?}), got {ids:?}"
        ));
    }
    for l in &pass.links {
        if !matches!(l.verdict.as_str(), "confirm" | "reject") {
            return Err(format!("verdict '{}' not in [confirm, reject]", l.verdict));
        }
    }
    Ok(())
}

/// Run the annotation pass over a round's pending claims, then the optional confirm pass over its
/// mutating links, and apply the results. On exhaustion every pending claim is novel with a marker.
async fn annotate_round(
    ws: &Workspace,
    acc: &mut AccumulatedEvidence,
    pending: &[Claim],
    markers: &mut Vec<String>,
    run_key: &str,
    question: &str,
    held: &mut ProviderSelection,
) -> usize {
    if pending.is_empty() {
        return 0;
    }
    if acc.claims.is_empty() {
        // First round: every pending claim is novel by construction. Skip the wasted call.
        acc.claims.extend(pending.iter().cloned());
        return pending.len();
    }
    let Ok(pass) =
        annotate_claims(ws, &acc.claims, &acc.weak, pending, run_key, question, held).await
    else {
        acc.claims.extend(pending.iter().cloned());
        if !markers.iter().any(|m| m == CLAIM_ANNOTATION_FAILED) {
            markers.push(CLAIM_ANNOTATION_FAILED.to_string());
        }
        return pending.len();
    };
    // Confirm pass over the mutating links only; no mutating links → every verdict applies as-is.
    let confirm = if pass.annotations.iter().any(|a| a.verdict != "novel") {
        if let Ok(c) = confirm_links(ws, &acc.claims, pending, &pass, run_key, question, held).await
        {
            ConfirmOutcome::Passed(c)
        } else {
            // Fail-open: every mutating verdict becomes weak/unconfirmed (never all-novel, no
            // drops).
            if !markers.iter().any(|m| m == CONFIRM_FAILED) {
                markers.push(CONFIRM_FAILED.to_string());
            }
            ConfirmOutcome::Failed
        }
    } else {
        ConfirmOutcome::Passed(ConfirmPass::default())
    };
    acc.apply_annotations(&pass, pending, &confirm)
}

/// After a structural quiet round: is the question genuinely unanswerable with the evidence
/// gathered? `Some(abstention)` when it is (not budgeted).
async fn check_answerability(
    ws: &Workspace,
    question: &str,
    acc: &AccumulatedEvidence,
    run_key: &str,
    held: &mut ProviderSelection,
) -> Option<String> {
    let evidence = render_accumulated_evidence(acc, true);
    let prompt = substitute(
        &load_prompt("research/abstain.md"),
        &[("{{question}}", question), ("{{evidence}}", &evidence)],
    );
    let verdict = orchestrator_extract::<AnswerabilityCheck>(
        ws,
        "abstain_check",
        &prompt,
        None,
        run_key,
        question,
        held,
    )
    .await
    .ok()?;
    (!verdict.answerable).then_some(verdict.reason)
}

/// What the synthesis loop produced. The answer text is only ever an attempt that completed cleanly
/// within the ceiling; an over-long or truncated output is kept whole for the detail file.
#[derive(Debug)]
enum SynthesisOutcome {
    Answer {
        text: String,
        undelivered: Option<String>,
    },
    /// No deliverable answer: `reason` says why (the product-built answer's header) and `output` is
    /// the last attempt's text.
    Undelivered {
        reason: String,
        output: Option<String>,
    },
}

fn record_synthesis_failure(
    loop_state: &mut crate::retry::RetryLoop,
    class: FailureClass,
    resp: &crate::ChatResponse,
    reason: &str,
) {
    let err = anyhow::anyhow!("{reason}");
    loop_state.record(crate::retry::RetryFailureRecord::with_metadata(
        class,
        &err,
        resp.finish_reason.clone(),
        None,
    ));
}

/// Reject an answer that misses the size contract, recording it against the retry policy, and
/// return the feedback the next attempt is sent with.
fn reject_answer_size(
    loop_state: &mut crate::retry::RetryLoop,
    resp: &crate::ChatResponse,
    chars: usize,
    floor: usize,
    ceiling: usize,
    feedback_key: &str,
) -> String {
    let reason =
        format!("synthesis answer is {chars} characters (target {floor}–{ceiling} characters)");
    record_synthesis_failure(loop_state, FailureClass::ValidationOther, resp, &reason);
    substitute(
        &load_prompt(feedback_key),
        &[
            ("{{chars}}", &chars.to_string()),
            ("{{min}}", &floor.to_string()),
            ("{{max}}", &ceiling.to_string()),
        ],
    )
}

/// Final synthesis with the shared policy (≤3 informed attempts, transport-only backoff; the 600 s
/// idle timeout is the only per-attempt bound). A truncated, empty, over-long or failed attempt is
/// re-produced with feedback — never trimmed. The answer is delivered only from a clean attempt
/// within `ceiling`, so a reader never gets an over-ceiling or half-sentence answer; `ceiling` is
/// [`ANSWER_MAX_CHARS`] less the room the open-questions section and detail reference need.
#[expect(clippy::too_many_lines, clippy::too_many_arguments)]
async fn synthesize(
    ws: &Workspace,
    question: &str,
    acc: &AccumulatedEvidence,
    recovered: &[AnalystFindings],
    abstention: Option<&str>,
    open: &[String],
    ceiling: usize,
    run_key: &str,
    held: &mut ProviderSelection,
) -> Result<SynthesisOutcome> {
    let _call = research_call_guard("synthesize", &ws.name, run_key, false, question);
    // The open-questions section below is the single place the analysts' unanswered aspects appear
    // in this prompt.
    let mut evidence = render_accumulated_evidence(acc, false);
    evidence.push_str(&render_recovered_findings(recovered, RenderTarget::Prompt));
    let mut open_list = String::new();
    for q in open {
        let _ = writeln!(open_list, "- {q}");
    }
    if open_list.is_empty() {
        open_list.push_str("- none recorded");
    }
    let floor = ANSWER_MIN_CHARS.min(ceiling);
    let evidence_chars = evidence.chars().count();
    let mut base_user = substitute(
        &load_prompt("research/synthesize.md"),
        &[
            ("{{question}}", question),
            ("{{evidence}}", &evidence),
            ("{{open_questions}}", &open_list),
            ("{{min}}", &floor.to_string()),
            ("{{max}}", &ceiling.to_string()),
        ],
    );
    if let Some(abstain) = abstention {
        let _ = writeln!(
            base_user,
            "\n\n# Answerability Note\n\nThe research team determined the question is not \
             answerable with the available evidence: {abstain}\n\
             State this clearly and explain what evidence would be needed."
        );
    }
    let policy = crate::retry::RetryPolicy::synthesis();
    let mut params = orchestrator_params(ws, "synthesize", held);
    let mut loop_state = crate::retry::RetryLoop::new_scoped(&policy, &params);
    let operation_started = Instant::now();
    let mut prefix = Vec::with_capacity(2);
    crate::prompt::prepend_general_context(&mut prefix, ws).await;
    let mut last: Option<String> = None;
    let mut last_problem: Option<String> = None;
    // The first answer below the target: complete and within the ceiling, so it stays deliverable.
    let mut short: Option<String> = None;
    let mut asked_for_more = false;
    let mut any_truncated = false;
    let mut feedback = String::new();
    let mut transport_failures = 0u32;

    for attempt in 1..=policy.max_attempts {
        loop_state.begin_attempt(Instant::now());
        let mut user = base_user.clone();
        if !feedback.is_empty() {
            let _ = writeln!(user, "\n\n# Previous Attempt Feedback\n\n{feedback}");
        }
        let mut messages = prefix.clone();
        messages.push(ChatMessage::user(&user));
        params.messages = messages;
        match crate::providers::chat_scoped(params.clone()).await {
            Ok(resp) => {
                let text = resp.text_or_empty().to_string();
                let truncated = resp.finish_reason.as_deref() == Some("length");
                if truncated {
                    any_truncated = true;
                    record_synthesis_failure(
                        &mut loop_state,
                        FailureClass::TruncatedOutput,
                        &resp,
                        "synthesis truncated by the provider (finish_reason=length)",
                    );
                    feedback = load_prompt("research/synthesize_feedback_truncated.md");
                    if !text.trim().is_empty() {
                        last = Some(text);
                        last_problem = Some("the provider truncated the last attempt".to_string());
                    }
                    continue;
                }
                if text.trim().is_empty() {
                    record_synthesis_failure(
                        &mut loop_state,
                        FailureClass::NoResponse,
                        &resp,
                        "synthesis attempt returned empty text",
                    );
                    feedback = load_prompt("research/synthesize_feedback_empty.md");
                    continue;
                }
                // An over-long attempt is re-produced, not trimmed: the detail is in the companion
                // file.
                let text_chars = text.chars().count();
                if text_chars > ceiling {
                    feedback = reject_answer_size(
                        &mut loop_state,
                        &resp,
                        text_chars,
                        floor,
                        ceiling,
                        "research/synthesize_feedback_over_length.md",
                    );
                    last = Some(text);
                    last_problem = Some(format!(
                        "the last attempt was over the {ceiling} character answer ceiling"
                    ));
                    continue;
                }
                // Below the target: one re-ask, then accept — thin evidence legitimately answers
                // briefly.
                if text_chars < floor && !asked_for_more && evidence_chars >= floor {
                    asked_for_more = true;
                    feedback = reject_answer_size(
                        &mut loop_state,
                        &resp,
                        text_chars,
                        floor,
                        ceiling,
                        "research/synthesize_feedback_below_target.md",
                    );
                    short = Some(text);
                    continue;
                }
                crate::stats::record_llm_success(&params, operation_started, attempt, &resp);
                return Ok(SynthesisOutcome::Answer {
                    text,
                    undelivered: last,
                });
            }
            Err(err) => {
                let non_retryable = !err.class.is_retryable();
                loop_state.record(err.record);
                if non_retryable {
                    break;
                }
                // A dead pin does not get the rest of the ladder: the round moves to the first
                // available entry.
                loop_state.switch_after_failure(err.class, held, &mut params);
                transport_failures += 1;
                if attempt < policy.max_attempts
                    && let Err(FailureClass::Shutdown) =
                        loop_state.sleep_between(transport_failures).await
                {
                    break;
                }
            }
        }
    }
    // Exhausted: a below-target output is a complete answer; an over-long or truncated one never
    // is. No output at all errors into the caller's product-built answer.
    let final_class = loop_state.final_class();
    let exhausted = crate::retry::RetryExhausted::with_last_raw(
        loop_state.into_failures(),
        final_class,
        last.clone(),
    );
    crate::stats::record_llm_failure(&params, operation_started, &exhausted);
    let undeliverable = last.zip(last_problem);
    match (short, undeliverable) {
        (Some(text), undelivered) => Ok(SynthesisOutcome::Answer {
            text,
            undelivered: undelivered.map(|(text, _)| text),
        }),
        (None, Some((text, reason))) => Ok(SynthesisOutcome::Undelivered {
            reason,
            output: Some(text),
        }),
        (None, None) if any_truncated => Err(anyhow::anyhow!(
            "final synthesis was truncated with no usable output"
        )),
        (None, None) => Err(anyhow::anyhow!(
            "final synthesis produced no usable output after {} attempts",
            policy.max_attempts
        )),
    }
}

/// Build the verification target list: primary targets (contradiction notes or low confidence)
/// first, then weak-duplicate claims filling only empty slots. Returns `(targets, primary_count)`.
fn verification_targets(acc: &AccumulatedEvidence) -> (Vec<VerificationTarget>, usize) {
    let mut seen = HashSet::new();
    let mut targets = Vec::new();
    for (i, c) in acc.claims.iter().enumerate() {
        if !c.contradictions.is_empty() || c.confidence == "low" {
            seen.insert(i);
            targets.push(VerificationTarget::new(
                &c.claim,
                &c.source,
                &c.contradictions.join("; "),
            ));
        }
    }
    let primary_count = targets.len();
    for &(claim_id, _) in &acc.weak.duplicates {
        if seen.insert(claim_id) {
            let c = &acc.claims[claim_id];
            targets.push(VerificationTarget::new(&c.claim, &c.source, ""));
        }
    }
    (targets, primary_count)
}

/// Verification gate: fresh analysts verify the disputed / low-confidence claims (budgeted,
/// bounded), plus weak-duplicate claims filling empty verifier slots. Anything still disputed stays
/// unresolved in the detail file.
#[expect(clippy::too_many_arguments)]
async fn research_verification_pass(
    ws: &Workspace,
    acc: &AccumulatedEvidence,
    budget: &mut ResearchBudget,
    ledger: &mut QueryLedger,
    run_stats: &mut RunStats,
    deadline: std::time::Instant,
    run_root: &str,
    captured: &mut Vec<String>,
    run_key: &str,
    question: &str,
) -> Vec<VerificationResult> {
    let (targets, primary_count) = verification_targets(acc);
    if targets.is_empty() {
        return Vec::new();
    }
    let cap = targets
        .len()
        .min(crate::tools::analyze::VERIFY_MAX_ANALYSTS);
    // Reserve what fits — a near-exhausted budget still verifies the highest-priority targets.
    let n = cap.min(budget.cap.saturating_sub(budget.spent));
    let mut results = Vec::new();
    // Never spawn verifiers once the round-wide deadline expired; the primary targets are marked
    // unresolved instead.
    if n > 0 && std::time::Instant::now() < deadline && budget.try_reserve(n).is_ok() {
        let ledger_snapshot = ledger.render();
        let task_extra = format!(
            "\n# Queries Already Asked (do not repeat these verbatim)\n\n{ledger_snapshot}\n\n\
             # Scratch Workspace\n\nTemporary per-run folder (wiped after the run):\n\n{run_root}"
        );
        let (verify_results, verify_ids) = dispatch_claim_verifiers(
            ws,
            VerifierFamily::Research,
            &targets[..n],
            &task_extra,
            deadline,
            crate::work_unit::WorkUnit::research(run_key.to_string(), question.to_string()),
        )
        .await;
        captured.extend(verify_ids);
        results = verify_results;
    }
    for v in &results {
        run_stats.tool_calls += v.tool_calls;
        run_stats.searches += v.searches;
        for q in &v.queries {
            if !ledger.register(q) {
                run_stats.repeat_queries += 1;
            }
        }
    }
    for t in targets
        .iter()
        .skip(results.len())
        .take(primary_count.saturating_sub(results.len()))
    {
        results.push(VerificationResult::unresolved(
            &t.claim,
            "verification skipped — budget exhausted or round deadline expired",
            0,
            0,
            Vec::new(),
        ));
    }
    results
}

/// Render the weak/unconfirmed hints involving claim `id`. Shared by the evidence view, the
/// annotate listing and the detail file.
fn render_weak_hints(weak: &WeakLinks, id: usize) -> String {
    let mut out = String::new();
    for &(claim, target) in &weak.duplicates {
        if claim == id {
            let _ = writeln!(
                out,
                "   weak: possibly duplicate of #{target} (unconfirmed)"
            );
        }
    }
    for &(claim, target) in &weak.contradictions {
        if claim == id {
            let _ = writeln!(out, "   weak: possibly contradicts #{target} (unconfirmed)");
        }
        if target == id {
            let _ = writeln!(out, "   weak: possibly contradicts #{claim} (unconfirmed)");
        }
    }
    out
}

fn source_or_na(source: &str) -> &str {
    if source.is_empty() { "n/a" } else { source }
}

fn render_unanswered(out: &mut String, unanswered: &[String]) {
    if unanswered.is_empty() {
        return;
    }
    let _ = writeln!(out, "\nAnalysts reported these as still unanswered:");
    for u in unanswered {
        let _ = writeln!(out, "- {u}");
    }
}

fn render_raw_reports(out: &mut String, raw_reports: &[String]) {
    if raw_reports.is_empty() {
        return;
    }
    let _ = writeln!(out, "\n## Failed Analyst Reports");
    for (i, raw) in raw_reports.iter().enumerate() {
        let _ = writeln!(out, "### Report from Analyst {}", i + 1);
        let _ = writeln!(out, "{}", escape_fences(raw));
    }
}

/// Where a rendered line goes: a Markdown document (fence-escaped) or an orchestrator prompt
/// (verbatim).
#[derive(Clone, Copy)]
enum RenderTarget {
    Delivered,
    Prompt,
}

impl RenderTarget {
    fn text(self, s: &str) -> String {
        match self {
            RenderTarget::Delivered => escape_fences(s),
            RenderTarget::Prompt => s.to_string(),
        }
    }
}

/// One claim as a list line, plus its contradictions when asked. The ONE claim line, shared by the
/// prompt evidence view, the product-built answer and the detail file.
fn render_claim_line(
    out: &mut String,
    c: &Claim,
    number: Option<usize>,
    with_contradictions: bool,
    target: RenderTarget,
) {
    let confidence = &c.confidence;
    let claim = target.text(&c.claim);
    let source = target.text(source_or_na(&c.source));
    match number {
        Some(n) => {
            let _ = writeln!(out, "{n}. [{confidence}] {claim} — source: {source}");
        }
        None => {
            let _ = writeln!(out, "- [{confidence}] {claim} — source: {source}");
        }
    }
    if with_contradictions && !c.contradictions.is_empty() {
        let _ = writeln!(
            out,
            "   contradictions: {}",
            target.text(&c.contradictions.join("; "))
        );
    }
}

fn render_claims(out: &mut String, acc: &AccumulatedEvidence, target: RenderTarget) {
    for (i, c) in acc.claims.iter().enumerate() {
        render_claim_line(out, c, Some(i), true, target);
        out.push_str(&render_weak_hints(&acc.weak, i));
    }
}

/// Render the accumulated evidence as a compact numbered list plus unanswered aspects, for the
/// orchestrator prompts and the worker brief. `with_unanswered` is false only for the synthesis
/// prompt.
fn render_accumulated_evidence(acc: &AccumulatedEvidence, with_unanswered: bool) -> String {
    let mut out = String::new();
    render_claims(&mut out, acc, RenderTarget::Prompt);
    if with_unanswered {
        render_unanswered(&mut out, &acc.unanswered);
    }
    if !acc.raw_reports.is_empty() {
        let _ = writeln!(
            out,
            "\nRaw notes from analysts whose structured extraction failed (preserve any \
             usable content):"
        );
        for raw in &acc.raw_reports {
            let _ = writeln!(out, "- {raw}");
        }
    }
    out
}

#[expect(clippy::too_many_arguments)]
fn render_run_summary(
    run_stats: &RunStats,
    budget: &ResearchBudget,
    rounds_used: usize,
    acc: &AccumulatedEvidence,
    abstention: Option<&str>,
    incomplete: Option<&str>,
    markers: &[String],
    wall: Duration,
) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "## Run Summary");
    let _ = writeln!(out, "- rounds used: {rounds_used}");
    if let Some(reason) = incomplete {
        let _ = writeln!(out, "- gap rounds incomplete: {reason}");
    }
    if !markers.is_empty() {
        let _ = writeln!(out, "- markers:");
        for m in markers {
            let _ = writeln!(out, "  - {m}");
        }
    }
    let _ = writeln!(out, "- agents spawned: {} / {}", budget.spent, budget.cap);
    let _ = writeln!(out, "- tool calls: {}", run_stats.tool_calls);
    let _ = writeln!(out, "- searches: {}", run_stats.searches);
    let _ = writeln!(
        out,
        "- repeat queries (no-progress): {}",
        run_stats.repeat_queries
    );
    if run_stats.failed_analysts > 0 {
        let _ = writeln!(
            out,
            "- analysts failed (no response / extraction failure): {}",
            run_stats.failed_analysts
        );
    }
    let _ = writeln!(out, "- wall time: {:.0}s", wall.as_secs_f64());
    let _ = writeln!(
        out,
        "- evidence: {} claims, {} unique sources",
        acc.claims.len(),
        acc.urls.len()
    );
    let weak_links = acc.weak.duplicates.len() + acc.weak.contradictions.len();
    if weak_links > 0 {
        let _ = writeln!(out, "- weak/unconfirmed links: {weak_links}");
    }
    if let Some(a) = abstention {
        let _ = writeln!(out, "- answerability: QUESTION ABSTAINED — {a}");
    }
    out
}

/// Render the recovered-from-timed-out-analysts section. Separate by design: recovered findings
/// never entered verification, but they are fed to synthesis, the product-built answer and the
/// detail file.
fn render_recovered_findings(recovered: &[AnalystFindings], target: RenderTarget) -> String {
    if recovered.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    let _ = writeln!(out, "\n## Recovered from timed-out analysts");
    let _ = writeln!(
        out,
        "Findings recovered from analysts whose work was cut short by the round \
         deadline (deadline exceeded, unverified — not subject to verification; each \
         analyst's final in-flight turn could not be recovered):"
    );
    for r in recovered {
        for c in &r.claims {
            render_claim_line(&mut out, c, None, true, target);
        }
    }
    out
}

enum AnswerSource {
    Synthesized(String),
    ProductBuilt(String),
}

/// Everything the two artifacts are rendered from, so every exit path writes both from one value.
struct RunReport<'a> {
    state: &'a ResearchState,
    recovered: &'a [AnalystFindings],
    verification: &'a [VerificationResult],
    run_stats: &'a RunStats,
    budget: &'a ResearchBudget,
    /// The run's open questions and their rendered compact section, computed once so the
    /// characters measured into the ceiling are the characters the answer carries.
    open: &'a [String],
    open_section: &'a str,
    rounds_used: usize,
    wall: Duration,
}

impl RunReport<'_> {
    /// The answer plus the product's compact open-questions section. A run never ends without an
    /// answer: [`AnswerSource::ProductBuilt`] carries the reason.
    fn output(&self, source: AnswerSource, job_id: &str) -> ResearchOutput {
        let mut answer = match source {
            AnswerSource::Synthesized(text) => text,
            AnswerSource::ProductBuilt(reason) => {
                self.answer(&reason, answer_text_ceiling(self.open_section, job_id))
            }
        };
        answer.push_str(self.open_section);
        ResearchOutput {
            answer,
            detail: self.detail(),
        }
    }

    /// The product-built answer for a run that could not synthesize one: what it did establish,
    /// within `ceiling`. Never empty, never an error envelope. Every content line is capped.
    fn answer(&self, reason: &str, ceiling: usize) -> String {
        let acc = &self.state.acc;
        let mut out = String::new();
        let mut used = 0usize;
        // The reason can be an entire error chain: cap it rather than let the header be refused.
        let header = format!("## Deep Analysis Answer (incomplete — {reason})");
        push_answer_line(
            &mut out,
            &mut used,
            &cap_answer_line(&header, ANSWER_LINE_MAX_CHARS),
            ceiling,
        );
        push_answer_line(
            &mut out,
            &mut used,
            "\n### Evidence Gathered So Far\n\n",
            ceiling,
        );
        let claims: Vec<&Claim> = acc
            .claims
            .iter()
            .chain(self.recovered.iter().flat_map(|r| r.claims.iter()))
            .collect();
        if claims.is_empty() {
            // Raw reports and recovered findings are findings too — never claim nothing was found.
            let line = if acc.raw_reports.is_empty() {
                "- nothing was established before the run stopped\n"
            } else {
                "- structured findings could not be extracted; the analysts' raw reports are in the \
                 detail file\n"
            };
            push_answer_line(&mut out, &mut used, line, ceiling);
        } else {
            render_capped_answer_list(&mut out, &claims, ANSWER_LIST_CAP, Some(ceiling), |c| {
                let mut line = String::new();
                render_claim_line(&mut line, c, None, false, RenderTarget::Delivered);
                line
            });
        }
        out
    }

    fn detail(&self) -> String {
        let state = self.state;
        let acc = &state.acc;
        let mut out = String::new();
        let _ = writeln!(out, "# Deep Analysis Detail\n");
        let _ = writeln!(out, "## Full Evidence\n");
        if acc.claims.is_empty() {
            let _ = writeln!(out, "- no structured claims were collected");
        }
        render_claims(&mut out, acc, RenderTarget::Delivered);
        out.push_str(&render_recovered_findings(
            self.recovered,
            RenderTarget::Delivered,
        ));
        render_raw_reports(&mut out, &acc.raw_reports);
        if !self.verification.is_empty() {
            let _ = writeln!(out, "\n## Verification");
            for v in self.verification {
                let _ = writeln!(
                    out,
                    "- {} → **{}** — {}",
                    escape_fences(&v.claim),
                    v.verdict,
                    escape_fences(&v.evidence),
                );
            }
        }
        if !state.worker_reports.is_empty() {
            let _ = writeln!(out, "\n## Tested in Practice");
            for report in &state.worker_reports {
                let _ = writeln!(out, "\n{}", escape_fences(report));
            }
        }
        let _ = writeln!(out, "\n## Open Questions");
        if self.open.is_empty() {
            let _ = writeln!(out, "- no open questions were recorded");
        }
        for q in self.open {
            let _ = writeln!(out, "- {}", escape_fences(q));
        }
        let _ = writeln!(out);
        out.push_str(&render_run_summary(
            self.run_stats,
            self.budget,
            self.rounds_used,
            acc,
            state.gap_outcome.abstention.as_deref(),
            state.gap_outcome.incomplete.as_deref(),
            &state.markers,
            self.wall,
        ));
        out
    }
}

/// Render at most `cap` items as capped answer lines, then name the rest in one line. The ONE
/// capped list both the product-built answer and its open-questions section are built from.
fn render_capped_answer_list<T>(
    out: &mut String,
    items: &[T],
    cap: usize,
    bound: Option<usize>,
    render: impl Fn(&T) -> String,
) {
    let ceiling = bound.unwrap_or(usize::MAX);
    let mut used = out.chars().count();
    let mut shown = 0usize;
    for item in items.iter().take(cap) {
        if !push_answer_line(
            out,
            &mut used,
            &cap_answer_line(&render(item), ANSWER_LINE_MAX_CHARS),
            ceiling,
        ) {
            break;
        }
        shown += 1;
    }
    if items.len() > shown {
        push_answer_line(
            out,
            &mut used,
            &format!(
                "- …and {} more, listed in full in the detail file\n",
                items.len() - shown
            ),
            ceiling,
        );
    }
}

/// Appends `line` if it fits `ceiling`; every answer line comes through here, the closing one too.
fn push_answer_line(out: &mut String, used: &mut usize, line: &str, ceiling: usize) -> bool {
    let line_chars = line.chars().count();
    if *used + line_chars > ceiling {
        return false;
    }
    out.push_str(line);
    *used += line_chars;
    true
}

/// Cap one answer line at `max` characters *including* its newline, marking the cut.
fn cap_answer_line(line: &str, max: usize) -> String {
    let mut capped = crate::util::cut_chars(line.trim_end_matches('\n'), max.saturating_sub(1));
    capped.push('\n');
    capped
}

fn detail_reference(path: &Path) -> String {
    format!(
        "\n---\n\nFull detail — every finding with its sources, the failed analysts' reports, the \
         verification results, what was tested in practice and the run bookkeeping — is delivered \
         alongside this answer in:\n\n`{}`\n",
        path.display()
    )
}

/// Characters [`detail_reference`] occupies — reserved out of the ceiling; zero when there is no
/// results directory.
fn detail_reference_len(job_id: &str) -> usize {
    crate::research_cleanup::detail_archive_path(job_id)
        .map_or(0, |path| detail_reference(&path).chars().count())
}

/// The compact "Questions This Run Could Not Settle" section every answer ends with: the most
/// material few, the rest deferred to the detail file. The product writes it, not the model.
fn render_open_section(open: &[String]) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "\n### Questions This Run Could Not Settle\n");
    if open.is_empty() {
        let _ = writeln!(out, "- no open questions were recorded");
        return out;
    }
    render_capped_answer_list(&mut out, open, ANSWER_OPEN_CAP, None, |q| {
        format!("- {}", escape_fences(q))
    });
    out
}

/// Characters the answer text may occupy: the ceiling less the open-questions section and the
/// detail reference.
fn answer_text_ceiling(open_section: &str, job_id: &str) -> usize {
    ANSWER_MAX_CHARS.saturating_sub(open_section.chars().count() + detail_reference_len(job_id))
}

/// Every question the run did not settle: the plan directions round 1 never examined, the gaps the
/// loop left open, and the aspects the analysts reported unanswered.
fn open_questions(
    state: &ResearchState,
    recovered: &[AnalystFindings],
    question: &str,
) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    match &state.plan {
        Some(plan) => out.extend(
            plan.sub_questions
                .iter()
                .enumerate()
                .filter(|(i, _)| !state.examined.contains(i))
                .map(|(_, sq)| sq.question.clone()),
        ),
        None => out.push(question.to_string()),
    }
    let recovered_unanswered = recovered.iter().flat_map(|r| r.unanswered.iter());
    for q in state
        .gap_outcome
        .unresolved
        .iter()
        .chain(state.acc.unanswered.iter())
        .chain(recovered_unanswered)
    {
        if !out.contains(q) {
            out.push(q.clone());
        }
    }
    out
}

enum ResearchExit {
    Terminal(anyhow::Result<ResearchOutput>),
    /// Shutdown/drain abort — the run stays alive for the next boot; nothing is written or routed.
    Aborted,
    /// Manual cancel (Running Agents page): a PERMANENT stop — the run must never resume,
    /// re-dispatch or deliver, now or after any restart.
    Cancelled,
}

/// Run the resumable deep-research orchestrator: round 0, round 1, gap rounds, synthesis,
/// verification — then the compact answer and the full detail. `job_id` names the durable job whose
/// checkpoint is loaded on entry and saved at every boundary.
#[expect(clippy::too_many_lines)]
async fn run_deep_research(ws: &Workspace, question: &str, job_id: &str) -> ResearchExit {
    // Hold a non-agent-call guard for the WHOLE run: the drain-watch fires the token only when both
    // registries are empty, and this guard bridges the inter-phase windows.
    let _orchestrator_guard =
        research_call_guard("research_orchestrator", &ws.name, job_id, true, question);
    let start = Instant::now();
    // One round-wide bound shared by every phase's member waits, so no phase can hang the round.
    let deadline = std::time::Instant::now() + round_timeout();
    let mut state = match ResearchState::load(job_id).await {
        Ok(state) => state,
        Err(e) => {
            tracing::error!(job = %job_id, error = %e, "Research checkpoint unreadable — failing the run instead of starting over");
            return ResearchExit::Terminal(Err(e));
        }
    };
    let mut budget = ResearchBudget::new(RESEARCH_MAX_ANALYSTS);
    budget.spent = state.budget_spent;
    let mut run_stats = RunStats::default();
    // Per-run scratch folder, created idempotently BEFORE round 0. The absolute temp-dir path is
    // what the readonly shell allows; `$TMPDIR` differs on macOS.
    let run_root = crate::research_cleanup::ensure_run_root(job_id).await;
    let run_root_str = run_root.to_string_lossy().to_string();
    // Recovered findings: round locals only (never checkpointed) — a resumed run starts empty.
    let mut recovered: Vec<AnalystFindings> = Vec::new();

    // Manual-cancel gate BEFORE round 0: a cancel that landed before the first boundary must stop
    // immediately.
    if crate::stop::cancelled(job_id) {
        return ResearchExit::Cancelled;
    }

    // A research run is its own conversation: one provider for every coordination call, re-resolved
    // only when the model changed or the outage outlasted the window.
    let mut held = ProviderSelection::default();
    let mut round_agents: Vec<String> = Vec::new();
    if state.stage == ResearchStage::Decompose {
        let round0 = round0_decompose(
            ws,
            question,
            &mut budget,
            &mut run_stats,
            deadline,
            &run_root_str,
            &mut round_agents,
            job_id,
            &mut held,
        )
        .await;
        // Capture on EVERY outcome — a hard decompose failure still leaves the dispatched agents'
        // OS-temp scratch behind.
        state.capture_round(job_id, &round_agents, &run_root).await;
        round_agents.clear();
        let plan = match round0 {
            Ok((plan, marker)) => {
                if let Some(m) = marker {
                    state.markers.push(m);
                }
                plan
            }
            Err(_) if crate::shutdown::aborting() => {
                // Checkpoint the state: boot resume re-dispatches round 0 with FRESH agent ids, and
                // the aborted agents' scratch already reached the dump.
                state.save(job_id).await;
                return ResearchExit::Aborted;
            }
            Err(_) if crate::stop::cancelled(job_id) => {
                return ResearchExit::Cancelled;
            }
            Err(e) => {
                state.save(job_id).await;
                // A run that never got a plan still answers: it reports that nothing was
                // established — never an error envelope.
                let open = open_questions(&state, &recovered, question);
                let open_section = render_open_section(&open);
                let report = RunReport {
                    state: &state,
                    recovered: &recovered,
                    verification: &[],
                    run_stats: &run_stats,
                    budget: &budget,
                    open: &open,
                    open_section: &open_section,
                    rounds_used: 0,
                    wall: start.elapsed(),
                };
                let output = report.output(
                    AnswerSource::ProductBuilt(format!(
                        "the question could not be decomposed: {e:#}"
                    )),
                    job_id,
                );
                return ResearchExit::Terminal(Ok(output));
            }
        };
        state.plan = Some(plan);
        state.budget_spent = budget.spent;
        state.stage = ResearchStage::Round1;
        state.save(job_id).await;
    }

    if crate::shutdown::aborting() {
        return ResearchExit::Aborted;
    }

    if crate::stop::cancelled(job_id) {
        return ResearchExit::Cancelled;
    }

    if state.stage == ResearchStage::Round1 {
        if let Some(plan) = state.plan.as_ref() {
            let r1 = round1_research(
                ws,
                question,
                plan,
                &mut budget,
                &mut state.ledger,
                &mut run_stats,
                deadline,
                &run_root_str,
                &mut round_agents,
                job_id,
            )
            .await;
            state.capture_round(job_id, &round_agents, &run_root).await;
            round_agents.clear();
            let (_, pending) = state.acc.absorb(&r1.round);
            annotate_round(
                ws,
                &mut state.acc,
                &pending,
                &mut state.markers,
                job_id,
                question,
                &mut held,
            )
            .await;
            // The directions the round examined are checkpointed with it, so a resumed run does not
            // re-report one it already worked.
            state.examined = r1.examined;
            state.budget_spent = budget.spent;
            state.stage = ResearchStage::GapRounds;
            state.save(job_id).await;
            // Wrap-up AFTER the checkpoint: a crash mid-wrap-up loses only the recovered findings,
            // never the round-1 evidence.
            recovered.extend(
                wrap_up_timed_out(
                    ws,
                    r1.timed_out,
                    &mut state.ledger,
                    &mut run_stats,
                    job_id,
                    question,
                )
                .await,
            );
        } else {
            // A corrupt checkpoint can lose the plan: synthesis runs from the accumulated evidence
            // and the question itself is named among what stayed open.
            state.markers.push(PLAN_LOST_MARKER.to_string());
            state.stage = ResearchStage::Synthesis;
            state.save(job_id).await;
        }
    }

    if state.stage == ResearchStage::GapRounds {
        // Clone the plan so gap_rounds can take &mut state while still referencing the
        // decomposition.
        if let Some(plan) = state.plan.clone() {
            let gap_outcome = gap_rounds(
                ws,
                question,
                &plan,
                &mut budget,
                &mut state,
                &mut run_stats,
                deadline,
                job_id,
                &run_root_str,
                &mut recovered,
                &mut held,
            )
            .await;
            // Aborting mid-gap-loop (drain/shutdown): leave the stage at GapRounds so the next boot
            // CONTINUES at the accumulated round_index.
            if crate::shutdown::aborting() {
                state.gap_outcome = gap_outcome;
                state.budget_spent = budget.spent;
                state.save(job_id).await;
                return ResearchExit::Aborted;
            }
            if crate::stop::cancelled(job_id) {
                // Manual cancel: permanent stop — the cancelled-run handoff owns the cleanup
                // dispatch.
                return ResearchExit::Cancelled;
            }
            // Round-trip the gap-loop locals on NORMAL exit: round_index is already accumulated by
            // the per-round checkpoints — do NOT clobber it.
            state.gap_outcome = gap_outcome;
            state.budget_spent = budget.spent;
            state.stage = ResearchStage::Synthesis;
            state.save(job_id).await;
        } else {
            state.markers.push(PLAN_LOST_MARKER.to_string());
            state.stage = ResearchStage::Synthesis;
            state.save(job_id).await;
        }
    }
    let rounds_used = 2 + state.gap_outcome.rounds_dispatched;

    // The gap loop may have exited early on shutdown/drain — never synthesize or verify then.
    if crate::shutdown::aborting() {
        return ResearchExit::Aborted;
    }

    if crate::stop::cancelled(job_id) {
        return ResearchExit::Cancelled;
    }

    // The run's open questions, fed to synthesis, appended to the answer by the product, and listed
    // in full in the detail file. The compact section is rendered ONCE here, so what is measured is
    // what is delivered.
    let open = open_questions(&state, &recovered, question);
    let open_section = render_open_section(&open);
    // Stage is always Synthesis here; the marker-dedup guard makes re-runs idempotent. A run that
    // established nothing answers from the plan instead.
    let established =
        !state.acc.claims.is_empty() || !state.acc.raw_reports.is_empty() || !recovered.is_empty();
    // A synthesis output that could not be the answer still reaches the detail file whole.
    let mut undelivered_synthesis: Option<String> = None;
    let source = if established {
        match synthesize(
            ws,
            question,
            &state.acc,
            &recovered,
            state.gap_outcome.abstention.as_deref(),
            &open,
            answer_text_ceiling(&open_section, job_id),
            job_id,
            &mut held,
        )
        .await
        {
            Ok(SynthesisOutcome::Answer { text, undelivered }) => {
                undelivered_synthesis = undelivered;
                AnswerSource::Synthesized(text)
            }
            Ok(SynthesisOutcome::Undelivered { reason, output }) => {
                undelivered_synthesis = output;
                let marker = format!("synthesis answer not delivered: {reason}");
                if !state.markers.contains(&marker) {
                    state.markers.push(marker);
                }
                AnswerSource::ProductBuilt(reason)
            }
            Err(_) if crate::shutdown::aborting() => {
                return ResearchExit::Aborted;
            }
            Err(_) if crate::stop::cancelled(job_id) => {
                return ResearchExit::Cancelled;
            }
            Err(e) => AnswerSource::ProductBuilt(format!("synthesis failed: {e:#}")),
        }
    } else {
        AnswerSource::ProductBuilt(if budget.is_exhausted() {
            "analyst allowance exhausted before any evidence was gathered".to_string()
        } else {
            "no analyst produced usable findings".to_string()
        })
    };

    // Never spawn verifiers during shutdown or the drain — deliver the answer as it stands.
    let verification = if crate::shutdown::aborting() {
        Vec::new()
    } else if crate::stop::cancelled(job_id) {
        return ResearchExit::Cancelled;
    } else if !state.verification.is_empty() {
        std::mem::take(&mut state.verification)
    } else {
        state.verification = research_verification_pass(
            ws,
            &state.acc,
            &mut budget,
            &mut state.ledger,
            &mut run_stats,
            deadline,
            &run_root_str,
            &mut round_agents,
            job_id,
            question,
        )
        .await;
        state.capture_round(job_id, &round_agents, &run_root).await;
        round_agents.clear();
        state.budget_spent = budget.spent;
        state.save(job_id).await;
        std::mem::take(&mut state.verification)
    };

    let report = RunReport {
        state: &state,
        recovered: &recovered,
        verification: &verification,
        run_stats: &run_stats,
        budget: &budget,
        open: &open,
        open_section: &open_section,
        rounds_used,
        wall: start.elapsed(),
    };
    let mut output = report.output(source, job_id);
    if let Some(text) = undelivered_synthesis {
        let _ = writeln!(
            output.detail,
            "\n## Synthesis Output Not Delivered as the Answer\n\nThe answer is held to its size \
             and completeness target, so this output was kept here whole instead:\n\n{text}"
        );
    }
    if crate::jobs::job_retry_count(&crate::session::store().conn, job_id).await > 0 {
        let _ = writeln!(
            output.detail,
            "\n> Run telemetry is best-effort: this run resumed from a checkpoint, so tool-call \
             and query counts reflect only the post-resume segment."
        );
    }
    ResearchExit::Terminal(Ok(output))
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn seed_research_run(job_id: &str, ws: &Workspace, state: &ResearchState) {
        let conn = &crate::session::store().conn;
        crate::util::test::JobRowBuilder::new(conn, job_id, "research", "assistant", &ws.name)
            .task("question?")
            .user_name("caller-user")
            .channel("telegram")
            .timestamps(crate::db::now())
            .insert()
            .await
            .unwrap();
        conn.execute(
            "INSERT INTO research_jobs (id, state) VALUES (?1, ?2)",
            crate::db::params![job_id, serde_json::to_string(state).unwrap()],
        )
        .await
        .unwrap();
    }

    async fn finish_research_run(job_id: &str) {
        let _ = tokio::fs::remove_dir_all(crate::research_cleanup::run_root_path(job_id)).await;
        crate::session::store()
            .conn
            .execute("DELETE FROM jobs WHERE id = ?1", crate::db::params![job_id])
            .await
            .unwrap();
    }

    fn claim(claim: &str, source: &str, confidence: &str) -> Claim {
        Claim {
            claim: claim.into(),
            source: source.into(),
            confidence: confidence.into(),
            contradictions: Vec::new(),
        }
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)] // serializes the process-global fake provider (providers::PROVIDER) + shutdown drain flag
    async fn resume_research_run_continues_at_synthesis_stage() {
        crate::util::test::init_management_test_stores().await;
        let report = format!(
            "final synthesized report for the resumed run {}",
            "r".repeat(ANSWER_MIN_CHARS)
        );
        let fake = crate::util::test::FakeProvider::new().ok(&report);
        let _seam = crate::util::test::install_retry_seam(fake);

        let ws = crate::workspace::test_ws("/tmp/test_ws_research_resume");
        let job_id = "research_job_resume_1";
        let conn = &crate::session::store().conn;

        // Checkpointed state: stage=Synthesis, one claim, one stored verification result (the
        // resume must reuse it — never re-run verification).
        let mut state = ResearchState {
            stage: ResearchStage::Synthesis,
            plan: None,
            gap_list: None,
            acc: AccumulatedEvidence {
                urls: std::collections::HashSet::new(),
                claims: vec![claim("alpha is a real project", "s1", "high")],
                unanswered: vec![],
                unanswered_keys: std::collections::HashSet::new(),
                raw_reports: vec![],
                weak: WeakLinks::default(),
            },
            ledger: QueryLedger::default(),
            markers: vec![],
            gap_outcome: GapRoundsOutcome::default(),
            budget_spent: 0,
            round_index: 0,
            verification: vec![crate::tools::analyze::VerificationResult {
                claim: "alpha is a real project".into(),
                verdict: "supported".into(),
                evidence: "primary source".into(),
                tool_calls: 0,
                searches: 0,
                queries: vec![],
            }],
            commands: vec![],
            seen_commands: std::collections::HashSet::new(),
            worker_rounds_done: vec![],
            examined: vec![],
            worker_reports: vec![],
        };
        state.acc.rebuild_keys();
        seed_research_run(job_id, &ws, &state).await;

        resume_research_run(job_id, &ws).await;

        let job_rows = conn
            .query(
                "SELECT kind FROM jobs WHERE id = ?1",
                crate::db::params![job_id],
            )
            .await
            .unwrap();
        assert_eq!(
            job_rows.len(),
            1,
            "research job terminalized; the research_cleanup durability row remains"
        );
        assert_eq!(
            job_rows[0].get::<String>(0).unwrap(),
            crate::jobs::RESEARCH_CLEANUP_KIND,
            "the surviving row is the cleanup durability row, not the research job"
        );
        let pending = conn
            .query(
                "SELECT envelope FROM pending_jobs WHERE id = ?1",
                crate::db::params![job_id],
            )
            .await
            .unwrap();
        assert_eq!(pending.len(), 1, "resume envelope persisted");
        let envelope_json: String = pending[0].get(0).unwrap();
        let envelope: crate::agent::message_router::AgentJob =
            serde_json::from_str(&envelope_json).unwrap();
        assert_eq!(
            envelope.role,
            crate::Role::Assistant,
            "delivered to the original caller role, not Manager"
        );
        assert_eq!(envelope.user_name, "caller-user");
        assert!(
            envelope.content.contains("final synthesized report"),
            "the resume envelope must carry the synthesized report: {envelope_json}"
        );
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)] // serializes the process-global fake provider (providers::PROVIDER) + shutdown drain flag
    async fn an_over_long_synthesis_is_kept_in_the_detail_file_and_the_answer_still_ships() {
        crate::util::test::init_management_test_stores().await;
        let over_long = format!("{} OVER-LONG-SYNTHESIS", "é".repeat(ANSWER_MAX_CHARS));
        let fake = crate::util::test::FakeProvider::new()
            .ok(&over_long)
            .ok(&over_long)
            .ok(&over_long);
        let _seam = crate::util::test::install_retry_seam(fake);

        let ws = crate::workspace::test_ws("/tmp/test_ws_research_overlong");
        let job_id = "research_job_overlong_1";
        let conn = &crate::session::store().conn;
        let mut state = ResearchState {
            stage: ResearchStage::Synthesis,
            acc: AccumulatedEvidence {
                claims: vec![claim("alpha is a real project", "s1", "high")],
                ..AccumulatedEvidence::default()
            },
            verification: vec![crate::tools::analyze::VerificationResult {
                claim: "alpha is a real project".into(),
                verdict: "supported".into(),
                evidence: "primary source".into(),
                tool_calls: 0,
                searches: 0,
                queries: vec![],
            }],
            ..ResearchState::default()
        };
        state.acc.rebuild_keys();
        seed_research_run(job_id, &ws, &state).await;

        resume_research_run(job_id, &ws).await;

        let pending = conn
            .query(
                "SELECT envelope FROM pending_jobs WHERE id = ?1",
                crate::db::params![job_id],
            )
            .await
            .unwrap();
        let envelope_json: String = pending[0].get(0).unwrap();
        let envelope: crate::agent::message_router::AgentJob =
            serde_json::from_str(&envelope_json).unwrap();
        assert!(
            envelope.content.contains("over the")
                && envelope.content.contains("character answer ceiling")
                && envelope
                    .content
                    .contains("### Questions This Run Could Not Settle"),
            "the answer names why synthesis was unavailable and what stayed open: {}",
            envelope.content
        );
        assert!(
            !envelope.content.contains("OVER-LONG-SYNTHESIS"),
            "an over-ceiling synthesis is never delivered as the answer"
        );
        assert!(
            envelope.content.chars().count() <= ANSWER_MAX_CHARS + 256,
            "the delivered answer stays within its ceiling, framing aside: {} characters",
            envelope.content.chars().count()
        );
        let detail_path = crate::research_cleanup::detail_archive_path(job_id)
            .expect("the detail file is written next to the answer");
        let detail = tokio::fs::read_to_string(&detail_path).await.unwrap();
        assert!(
            detail.contains("## Synthesis Output Not Delivered as the Answer")
                && detail.contains("OVER-LONG-SYNTHESIS"),
            "the undelivered synthesis is kept whole in the detail file"
        );
        assert!(
            detail.contains("alpha is a real project"),
            "the established finding is in the detail file"
        );

        let _ = tokio::fs::remove_file(&detail_path).await;
        finish_research_run(job_id).await;
    }

    /// A fired manual-cancel signal must stop the orchestrator at its next stage boundary with
    /// `ResearchExit::Cancelled` — no LLM calls, no answer.
    #[tokio::test]
    #[serial_test::serial(drain)] // the drain flag is process-global, and an active drain outranks a cancel
    async fn cancelled_run_exits_cancelled_at_stage_boundary() {
        crate::util::test::init_management_test_stores().await;
        let ws = crate::workspace::test_ws("/tmp/test_ws_research_cancel_boundary");
        let job_id = "research_job_cancel_boundary_1";
        let _guard = crate::stop::register(job_id);
        crate::stop::fire(job_id);
        let exit = run_deep_research(&ws, "question?", job_id).await;
        assert!(
            matches!(exit, ResearchExit::Cancelled),
            "fired cancel signal must yield Cancelled at the boundary"
        );
    }

    #[test]
    fn test_resolve_round_members_with_timeouts_preserves_timed_out() {
        // The TimedOut distinction survives until the wrap-up: only deadline-aborted members are
        // paired with their snapshots.
        let snapshots: Vec<WrapUpEntry> = (0..4)
            .map(|i| WrapUpEntry {
                agent_id: format!("a{i}"),
                params: wrap_up_params(&crate::workspace::test_ws("/tmp/test_ws"), "a", vec![]),
            })
            .collect();
        let members: Vec<RoundMember<AnalystRun<AnalystFindings>>> = vec![
            RoundMember::Done(AnalystRun::NoResponse),
            RoundMember::TimedOut,
            RoundMember::Panicked,
            RoundMember::Cancelled,
        ];
        let (runs, timed_out) = resolve_round_members_with_timeouts(members, &snapshots);
        assert_eq!(runs.len(), 4);
        assert!(runs.iter().all(|r| matches!(r, AnalystRun::NoResponse)));
        assert_eq!(timed_out.len(), 1, "only the TimedOut member is recovered");
        assert_eq!(timed_out[0].agent_id, "a1", "snapshot is index-parallel");

        // An empty set renders nothing, and recovered findings get their own section marked
        // unverified — never merged into the evidence list.
        assert_eq!(
            render_recovered_findings(&[], RenderTarget::Delivered),
            "",
            "an empty set renders nothing"
        );
        let recovered = vec![AnalystFindings {
            claims: vec![Claim {
                claim: "found claim".into(),
                source: "u1".into(),
                confidence: "medium".into(),
                contradictions: vec!["counter".into()],
            }],
            unanswered: vec!["still open".into()],
        }];
        let out = render_recovered_findings(&recovered, RenderTarget::Delivered);
        assert!(
            out.starts_with("\n## Recovered from timed-out analysts"),
            "recovered findings get their own section: {out}"
        );
        assert!(
            !out.contains("### Evidence Gathered So Far"),
            "never merged into the evidence list: {out}"
        );
        assert!(
            out.contains("deadline exceeded, unverified"),
            "the section is marked unverified: {out}"
        );
        assert!(out.contains("found claim"), "the claim is carried: {out}");
        assert!(
            out.contains("contradictions: counter"),
            "the contradiction is carried: {out}"
        );
        // The analysts' unanswered aspects are the run's open questions, not a second copy here.
        let state = ResearchState::default();
        let open = open_questions(&state, &recovered, "the original question");
        assert!(
            open.iter().any(|q| q == "still open")
                && open.iter().any(|q| q == "the original question"),
            "recovered unanswered aspects are named among the questions the run could not settle: {open:?}"
        );
        assert!(
            !out.contains("still open"),
            "the recovered section does not repeat them: {out}"
        );
    }

    /// The wrap-up continues on the timed-out analyst's own provider: it replays that
    /// conversation's prefix.
    #[tokio::test]
    #[serial_test::serial(config_persist, provider, drain)] // the priority list, the fake provider and the drain flag are process-global
    async fn the_wrap_up_continues_on_the_analysts_own_provider() {
        crate::util::test::init_test_stores().await;
        let model = "research/wrap-up-provider";
        let _order = crate::config::test_slot_routing_order(
            crate::config::ModelSlot::Worker,
            model,
            "first, second",
        );
        let agent_id = "research-wrap-up-analyst";
        let fake = std::sync::Arc::new(crate::util::test::FakeProvider::new().ok(
            r#"{"claims":[{"claim":"found","source":"u1","confidence":"high","contradictions":[]}],"unanswered":[]}"#,
        ));

        let body = {
            let fake = fake.clone();
            tokio::spawn(async move {
                // The analyst's conversation: one successful tool result (the wrap-up's gate) and a
                // provider it holds.
                let mut session = crate::session::Session::default();
                session.init(agent_id).await.expect("session init");
                session.push_messages_unpersisted(&[
                    ChatMessage::user("research the question"),
                    ChatMessage::tool_result("t1", "results ok"),
                ]);
                session.finalize(agent_id).await.expect("create the row");
                let stored = crate::providers::selection::StoredProvider {
                    model: model.to_string(),
                    provider: "second".into(),
                };
                assert!(
                    crate::session::store()
                        .set_provider(agent_id, Some(&stored))
                        .await
                        .expect("record the conversation's provider"),
                );

                let provider: std::sync::Arc<dyn crate::Provider> = fake.clone();
                let _guard = crate::util::test::install_fake_provider(provider);
                let ws = crate::workspace::test_ws("/tmp/test_ws");
                let mut params = wrap_up_params(&ws, agent_id, vec![]);
                params.model = model.to_string();

                let findings = wrap_up_timed_out(
                    &ws,
                    vec![WrapUpEntry {
                        agent_id: agent_id.to_string(),
                        params,
                    }],
                    &mut QueryLedger::default(),
                    &mut RunStats::default(),
                    "run-key",
                    "the question",
                )
                .await;
                let fingerprints = fake.request_fingerprints.lock().unwrap().clone();
                (findings.len(), fingerprints)
            })
        };
        let outcome = body.await;
        let _ = crate::session::store().delete(agent_id).await;
        let (found, fingerprints) = match outcome {
            Ok(result) => result,
            Err(panic) => std::panic::resume_unwind(panic.into_panic()),
        };

        assert_eq!(found, 1, "the wrap-up extracted the findings");
        assert!(
            fingerprints[0].contains(r#"provider: Some("second")"#),
            "the wrap-up continues on the conversation's own provider, not the top of the list: {}",
            fingerprints[0]
        );
    }

    #[tokio::test]
    async fn load_seeds_commands_from_dump_after_crash() {
        crate::util::test::init_management_test_stores().await;
        let job_id = "research_dump_reload";
        let conn = &crate::session::store().conn;
        let now = crate::db::now();
        crate::util::test::JobRowBuilder::new(conn, job_id, "research", "assistant", "ws")
            .task("question?")
            .user_name("caller-user")
            .channel("telegram")
            .timestamps(now.clone())
            .insert()
            .await
            .unwrap();
        let json = serde_json::to_string(&ResearchState::default()).unwrap();
        conn.execute(
            "INSERT INTO research_jobs (id, state) VALUES (?1, ?2)",
            crate::db::params![job_id, json],
        )
        .await
        .unwrap();
        let run_root = crate::research_cleanup::ensure_run_root(job_id).await;
        crate::research_cleanup::write_command_dump(
            &run_root,
            job_id,
            &["pre-crash cmd".to_string()],
        )
        .await;
        let loaded = ResearchState::load(job_id)
            .await
            .expect("load the checkpoint");
        assert_eq!(
            loaded.commands,
            vec!["pre-crash cmd".to_string()],
            "load() must seed commands from the dump"
        );
        assert!(
            loaded.seen_commands.contains("pre-crash cmd"),
            "seen-set rebuilt from the dump — post-resume dedup keeps the pre-crash capture"
        );
        // Clean up the run folder AND the DB rows (research_jobs FKs jobs(id) ON DELETE CASCADE).
        finish_research_run(job_id).await;
    }

    /// An empty or `{}` stored checkpoint is unreadable: no code path treats it as a fresh run.
    #[tokio::test]
    async fn an_empty_checkpoint_is_unreadable() {
        crate::util::test::init_management_test_stores().await;
        assert!(!checkpoint_is_readable(""));
        assert!(!checkpoint_is_readable("   "));
        assert!(!checkpoint_is_readable("{}"));
        let job_id = format!("research_empty_{}", crate::generate_suffix());
        let conn = &crate::session::store().conn;
        crate::util::test::JobRowBuilder::new(conn, &job_id, "research", "assistant", "ws")
            .task("question?")
            .user_name("caller-user")
            .channel("telegram")
            .timestamps(crate::db::now())
            .insert()
            .await
            .unwrap();
        conn.execute(
            "INSERT INTO research_jobs (id, state) VALUES (?1, '   ')",
            crate::db::params![job_id.as_str()],
        )
        .await
        .unwrap();
        assert!(
            ResearchState::load(&job_id).await.is_err(),
            "an empty stored checkpoint is not loaded as a fresh run"
        );
        finish_research_run(&job_id).await;
    }

    /// The plan's slot cost is its directions plus a second analyst for each high-risk one.
    fn plan_of(risks: &[&str]) -> MergedPlan {
        MergedPlan {
            sub_questions: risks
                .iter()
                .enumerate()
                .map(|(i, risk)| MergedSubQuestion {
                    question: format!("direction {i}"),
                    evidence_needed: format!("evidence {i}"),
                    risk: (*risk).to_string(),
                    from_id: i,
                    also_ids: Vec::new(),
                })
                .collect(),
            dropped: Vec::new(),
        }
    }

    /// The answer is never empty: a run whose allowance was spent before round 1 still names what
    /// it could not settle.
    #[tokio::test]
    #[serial_test::serial(provider, drain)] // the fake provider and the drain flag are process-global
    async fn exhausted_run_still_delivers_an_answer_naming_the_unsettled_directions() {
        crate::util::test::init_management_test_stores().await;
        let ws = crate::workspace::test_ws("/tmp/test_ws_research_exhausted");
        let job_id = "research_job_exhausted_1";
        let state = ResearchState {
            stage: ResearchStage::Round1,
            plan: Some(plan_of(&["low", "high"])),
            gap_list: Some(GapList::default()),
            budget_spent: RESEARCH_MAX_ANALYSTS,
            ..ResearchState::default()
        };
        seed_research_run(job_id, &ws, &state).await;

        let exit = run_deep_research(&ws, "question?", job_id).await;
        let ResearchExit::Terminal(Ok(output)) = exit else {
            panic!("an exhausted run still terminalizes with an answer");
        };
        assert!(
            output.answer.contains("analyst allowance exhausted"),
            "the answer names why it is incomplete: {}",
            output.answer
        );
        assert!(
            output.answer.contains("direction 0") && output.answer.contains("direction 1"),
            "every unsettled direction is named as an open question: {}",
            output.answer
        );
        assert!(
            !output.answer.contains("\n- none"),
            "an empty report is never a valid outcome: {}",
            output.answer
        );
        let state = ResearchState::load(job_id)
            .await
            .expect("load the checkpoint");
        let answer =
            write_terminalization_artifacts(job_id, &output.answer, &output.detail, &state).await;
        assert!(
            answer.contains(".detail.md"),
            "the delivered answer refers to the detail file: {answer}"
        );
        assert!(
            output.detail.contains("## Open Questions")
                && output.detail.contains("direction 0")
                && output.detail.contains("direction 1"),
            "the detail file carries the full open-question list: {}",
            output.detail
        );
        assert!(
            output.detail.contains("## Run Summary"),
            "run bookkeeping is detail, not answer: {}",
            output.detail
        );
        assert!(
            !output.answer.contains("## Run Summary"),
            "the answer stays compact: {}",
            output.answer
        );

        finish_research_run(job_id).await;
    }

    #[test]
    fn product_built_answer_respects_the_size_ceiling() {
        let mut state = ResearchState {
            plan: Some(MergedPlan {
                sub_questions: (0..200)
                    .map(|i| MergedSubQuestion {
                        question: format!("open question {i} {}", "y".repeat(500)),
                        evidence_needed: String::new(),
                        risk: "low".to_string(),
                        from_id: i,
                        also_ids: Vec::new(),
                    })
                    .collect(),
                dropped: Vec::new(),
            }),
            ..ResearchState::default()
        };
        state.acc.claims = (0..200)
            .map(|i| claim(&format!("{i} {}", "é".repeat(2000)), "s", "high"))
            .collect();
        let open = open_questions(&state, &[], "the question");
        let open_section = render_open_section(&open);
        let budget = ResearchBudget::new(RESEARCH_MAX_ANALYSTS);
        let report = RunReport {
            state: &state,
            recovered: &[],
            verification: &[],
            run_stats: &RunStats::default(),
            budget: &budget,
            open: &open,
            open_section: &open_section,
            rounds_used: 1,
            wall: Duration::ZERO,
        };
        let out = report.output(
            AnswerSource::ProductBuilt("no evidence was gathered".to_string()),
            "job",
        );
        let delivered_len = out.answer.chars().count() + detail_reference_len("job");
        assert!(
            delivered_len <= ANSWER_MAX_CHARS,
            "the answer stays at its own size, reference included: {delivered_len} characters"
        );
        assert!(
            out.answer
                .contains("more, listed in full in the detail file"),
            "what the answer leaves out is named: {}",
            out.answer
        );
        assert!(
            out.answer.contains("0 éééé")
                && !out.answer.contains(&"é".repeat(ANSWER_LINE_MAX_CHARS)),
            "every shown line is capped"
        );
        assert!(
            out.answer
                .contains("### Questions This Run Could Not Settle")
                && out.answer.contains("open question 0"),
            "the open questions are named compactly, the rest deferred"
        );
        assert!(
            out.detail.contains("open question 199") && out.detail.contains("199 éééé"),
            "the detail file keeps everything"
        );
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)] // serializes the process-global fake provider (providers::PROVIDER) + shutdown drain flag
    async fn an_accepted_merge_is_worked_through_to_an_answer() {
        crate::util::test::init_management_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let ws = crate::workspace::test_ws("/tmp/test_ws_research_merge_ok");
        let job_id = "research_job_merge_ok_1";
        let decomposed = r#"{"sub_questions":[{"question":"alpha direction","evidence_needed":"a docs","risk":"low"}]}"#;
        let merged = r#"{"sub_questions":[{"from_id":0,"also_ids":[1],"question":"alpha direction","evidence_needed":"a docs","risk":"low"}],"dropped":[]}"#;
        let findings = r#"{"claims":[{"claim":"alpha holds","source":"https://a","confidence":"high","contradictions":[]}],"unanswered":[]}"#;
        let fake = std::sync::Arc::new(
            crate::util::test::FakeProvider::new()
                .ok(decomposed)
                .ok(decomposed)
                .ok(decomposed)
                .ok(decomposed)
                .ok(merged)
                .ok(findings)
                .ok(findings)
                .ok("{\"gaps\":[]}")
                .ok("the synthesized answer"),
        );
        let provider: std::sync::Arc<dyn crate::Provider> = fake.clone();
        let _seam = crate::util::test::install_retry_seam_dyn(provider);

        let state = ResearchState::default();
        seed_research_run(job_id, &ws, &state).await;

        let exit = run_deep_research(&ws, "question?", job_id).await;
        let ResearchExit::Terminal(Ok(output)) = exit else {
            panic!("an accepted merge must reach an answer");
        };
        assert!(
            output.answer.contains("the synthesized answer"),
            "the run worked the merged plan and reached synthesis: {}",
            output.answer
        );
        assert!(
            output.answer.contains("- no open questions were recorded"),
            "the merged direction was examined: {}",
            output.answer
        );
        assert!(
            output.detail.contains("alpha holds"),
            "the finding is in the detail file"
        );
        let state = ResearchState::load(job_id)
            .await
            .expect("load the checkpoint");
        assert!(
            !state.markers.iter().any(|m| m == PLAN_MERGE_FAILED),
            "the merge was accepted, not fallen back from: {:?}",
            state.markers
        );
        let plan = state.plan.expect("the plan is checkpointed");
        assert_eq!(
            plan.sub_questions.len(),
            1,
            "the merge's fold is the plan the run carried: {:?}",
            plan.sub_questions
        );
        assert_eq!(plan.sub_questions[0].from_id, 0);
        assert_eq!(
            plan.sub_questions[0].also_ids,
            vec![1],
            "both proposed directions are accounted for by the fold"
        );

        finish_research_run(job_id).await;
    }
}
