//! Joint verdict comments for pipeline stages (analysis, verification): ONE comment per round, in
//! place of the per-agent ones — written even on a fully clean round, so the audit trail is
//! uniform. The merge backbone is the shared LLM grouping core
//! ([`crate::consensus`]): a progress-preserving repair pass groups the agents' exact issue
//! statements — accepted groups freeze, repair rounds only touch the remainder — and contradiction
//! groups carry a `— DISPUTED` marker. Attribution and free-form critiques are stripped; scores and
//! issues are persisted with each agent's stored verdict outcome instead.
//!
//! Items are referenced by stable flat numeric ids; validation is strictly structural and
//! termination deterministically places every remaining item in the ungrouped section.

use std::fmt::Write as _;
use std::sync::Arc;

use crate::outcome::Outcome;
use crate::retry::RetryExhausted;
use crate::util::panic_message;
use crate::{
    AnalysisVerdict, BlockerVerificationVerdict, ChatMessage, ChatRequest, ChatRequestMeta, Role,
    Verdict, Workspace,
};

use super::raw_response_dump_section;

/// The reviewer ceiling: a round's calibration never dispatches more reviewers than this.
pub(crate) const MAX_REVIEWERS: usize = 3;
pub(crate) const DEFAULT_REVIEW_COUNT_LOW_CHURN: i64 = 2000;
pub(crate) const DEFAULT_REVIEW_COUNT_HIGH_CHURN: i64 = 10000;
/// Reviewer base when working-tree churn cannot be measured at all.
pub(crate) const DEFAULT_REVIEW_COUNT_UNMEASURABLE: usize = 2;

/// One valid verdict from a parallel round, unified across the score-based verification round and
/// the score-less analysis. The data is OWNED so the round can be split away from `base_results`.
pub(crate) enum JointVerdict {
    Score { verdict: crate::Verdict },
    Graded { verdict: AnalysisVerdict },
}

impl JointVerdict {
    #[must_use]
    pub(crate) fn is_empty_issues(&self) -> bool {
        match self {
            Self::Score { verdict, .. } => verdict.issues_detected.is_empty(),
            Self::Graded { verdict, .. } => verdict.issues_detected.is_empty(),
        }
    }
}

pub(crate) struct JointRound {
    pub stage: &'static str,
    pub verdicts: Vec<JointVerdict>,
    pub failures: Vec<String>,
    /// Per-agent issue texts, indexed by dispatch index — the text-only input to the grouping core.
    pub issues: Vec<Vec<String>>,
    /// Per-agent per-issue grade (analysis only).
    pub grades: Vec<Vec<Option<crate::IssueGrade>>>,
}

impl JointRound {
    #[must_use]
    fn n_valid(&self) -> usize {
        self.verdicts.len()
    }

    #[must_use]
    pub fn has_no_issues(&self) -> bool {
        self.verdicts.iter().all(JointVerdict::is_empty_issues)
    }
}

/// Max output tokens for the grouping pass: 16K, the floor for claim-length rounds (8K truncated
/// 36-issue rounds).
const PIPELINE_GROUPING_MAX_TOKENS: u32 = 16_000;

/// Build the synthesis chat request for a stage role (its own model and reasoning effort — no
/// separate grouping model). Verdict synthesis has no conversation of its own, so the call picks
/// its provider from the top of the model's priority list. The system prompt is byte-stable across
/// rounds; repair-round schema selection lives in the appended user section.
fn synthesis_request(
    round: &JointRound,
    role: Role,
    role_name: Option<&str>,
    ws: &Workspace,
) -> ChatRequest {
    let system = format!(
        "{}\n\n{}",
        crate::prompt::load_prompt("synthesis/synthesis.md"),
        crate::prompt::load_prompt("synthesis/grouping_contradictions.md"),
    );
    // Scores are deliberately NOT included: grouping needs issue text only.
    let material = crate::consensus::numbered_items_material(&round.issues);
    let user = format!(
        "{}\n\nStage: {}\nAgent issues (id-numbered):\n{}",
        crate::prompt::load_prompt("synthesis/synthesis_input.md"),
        round.stage,
        material,
    );
    let derived = crate::agent::role_chat_params(role);
    let slot = crate::config::ModelSlot::of(role);
    let provider = crate::providers::selection::pick(slot, &derived.model);
    ChatRequest {
        messages: vec![ChatMessage::system(&system), ChatMessage::user(&user)],
        tools: None,
        model: derived.model,
        slot,
        max_tokens: Some(PIPELINE_GROUPING_MAX_TOKENS),
        reasoning_effort: derived.reasoning_effort,
        provider,
        meta: Some(ChatRequestMeta {
            purpose: "synthesis",
            agent_id: format!("verdict_{}", crate::generate_suffix()),
            role: role.as_str().to_string(),
            usage_role: role_name.map(str::to_string),
            usage_user: String::new(),
            workspace: ws.name.clone(),
            ticket_id: None,
        }),
    }
}

async fn run_synthesis(
    round: &JointRound,
    role: Role,
    role_name: Option<&str>,
    ws: &Workspace,
    ticket_id: &str,
    ticket_title: &str,
) -> crate::consensus::RepairOutcome {
    let request = synthesis_request(round, role, role_name, ws);
    crate::consensus::run_grouping_repair(
        ws,
        "synthesis",
        request,
        &round.issues,
        Some(crate::work_unit::WorkUnit::Ticket {
            id: ticket_id.to_string(),
            title: Some(ticket_title.to_string()),
            board: None,
        }),
    )
    .await
}

/// Render the joint comment for a round given the repair-mode synthesis outcome: groups of issue
/// statements (frozen when synthesis succeeded, raw member dump otherwise; contradiction groups
/// carry a `— DISPUTED` marker), the ungrouped remainder, the first-accepted LLM summary (or, on
/// the fallback path with no issues, a deterministic empty-round summary), and a raw-dump appendix
/// for failed agents.
#[must_use]
pub(crate) fn render_joint_comment(
    round: &JointRound,
    outcome: &crate::consensus::RepairOutcome,
    table: &crate::consensus::ItemTable<'_>,
) -> String {
    let mut out = String::new();

    let has_issues = table.len() > 0;
    if has_issues {
        match outcome {
            crate::consensus::RepairOutcome::Repaired { output, references } => {
                for group in &output.groups {
                    let _ = write!(out, "\n\n**{}**", group.heading);
                    if group.contradiction {
                        out.push_str(" — DISPUTED");
                    }
                    for member in &group.members {
                        let _ = write!(out, "\n- {}", member_bullet(round, table, member));
                    }
                }
                out.push_str(&crate::consensus::render_ungrouped_section(
                    output,
                    references,
                    |member, disputed| member_bullet(round, table, member) + disputed,
                ));
            }
            crate::consensus::RepairOutcome::Fallback => {
                out.push_str("\n\n**Issues**");
                for id in 0..table.len() {
                    if let Some((_, text)) = table.resolve(id) {
                        let _ = write!(out, "\n- {}", graded_text(round, table, id, text));
                    }
                }
            }
        }
    }

    match outcome {
        crate::consensus::RepairOutcome::Repaired { output, .. } => {
            let summary = output.summary.trim();
            if !summary.is_empty() {
                out.push_str("\n\n### Summary");
                let _ = write!(out, "\n{summary}");
            }
        }
        crate::consensus::RepairOutcome::Fallback => {
            // Without issues nothing was merged: the synthesis pass was deliberately skipped, so
            // the summary must not imply it failed.
            if !has_issues {
                let summary = if round.n_valid() > 0 || round.failures.is_empty() {
                    "\n\n### Summary\nNo issues found.".to_string()
                } else {
                    "\n\n### Summary\nNo issues to merge — no agent produced a verdict.".to_string()
                };
                out.push_str(&summary);
            }
        }
    }

    if !round.failures.is_empty() {
        out.push_str("\n\n### Plain participant responses");
        for f in &round.failures {
            let _ = write!(out, "\n- {f}\n");
        }
    }

    crate::util::failure_detail(out.trim_start_matches('\n'), "joint verdict comment")
}

fn member_text(
    table: &crate::consensus::ItemTable<'_>,
    member: &crate::consensus::GroupingMember,
) -> String {
    table.resolve(member.id).map_or_else(
        || format!("<unknown item id {}>", member.id),
        |(_, text)| text.to_string(),
    )
}

/// Resolve a flat item id's per-issue grade (analysis only).
#[must_use]
pub(crate) fn issue_grade(
    round: &JointRound,
    table: &crate::consensus::ItemTable<'_>,
    id: usize,
) -> Option<crate::IssueGrade> {
    let (agent, item) = table.resolve_index(id)?;
    round
        .grades
        .get(agent)
        .and_then(|g| g.get(item))
        .copied()
        .flatten()
}

fn graded_text(
    round: &JointRound,
    table: &crate::consensus::ItemTable<'_>,
    id: usize,
    text: &str,
) -> String {
    match issue_grade(round, table, id) {
        Some(grade) => format!("{}: {text}", grade.as_str()),
        None => text.to_string(),
    }
}

fn member_bullet(
    round: &JointRound,
    table: &crate::consensus::ItemTable<'_>,
    member: &crate::consensus::GroupingMember,
) -> String {
    graded_text(round, table, member.id, &member_text(table, member))
}

#[must_use]
pub(crate) fn review_base_from_signals(total_churn: i64) -> usize {
    if total_churn <= DEFAULT_REVIEW_COUNT_LOW_CHURN {
        1
    } else if total_churn < DEFAULT_REVIEW_COUNT_HIGH_CHURN {
        2
    } else {
        MAX_REVIEWERS
    }
}

/// Apply the priority floor: priority-0 tickets never drop below 2 reviewers. For a `base` at most
/// [`MAX_REVIEWERS`], the result is at most [`MAX_REVIEWERS`].
#[must_use]
pub(crate) fn review_agent_count(base: usize, priority: i64) -> usize {
    if priority == 0 { base.max(2) } else { base }
}

/// Resolve a stage-name comment role back to the role whose badge the GUI renders; the merged stage
/// renders with the functional tester's identity.
#[must_use]
pub(crate) fn stage_role(name: &str) -> Option<Role> {
    match name {
        crate::pipeline::analysis::STAGE => Some(Role::Analyst),
        crate::pipeline::verification::STAGE => Some(Role::Qa),
        _ => None,
    }
}

#[derive(Clone)]
pub(crate) enum ParallelVerdict {
    NoResponse(String),
    ParseFailed(RetryExhausted),
    Verdict(Verdict),
    Analysis(AnalysisVerdict),
    BlockerVerification(BlockerVerificationVerdict),
}

impl ParallelVerdict {
    /// True when the round never produced a result at all — a hard technical failure, not a rework
    /// verdict.
    #[must_use]
    pub(crate) fn is_technical_failure(&self) -> bool {
        matches!(self, Self::NoResponse(_) | Self::ParseFailed(_))
    }
}

/// One round member's result: its verdict, whether it stopped rather than failed, and the provider
/// facts a failure carried. `paused` and `cut_short` drive the round's freeze and the death
/// predicate — a cancellation, a freeze or a phase-gate bail is never a stage death; `class` and
/// `attempts` are what a death notice says about the failure.
#[derive(Clone)]
pub(crate) struct MemberOutcome {
    pub verdict: ParallelVerdict,
    pub paused: bool,
    pub cut_short: bool,
    pub class: Option<crate::retry::FailureClass>,
    pub attempts: Option<usize>,
}

impl MemberOutcome {
    /// A member that ended with this verdict and no failure facts of its own.
    #[must_use]
    pub(crate) fn of_verdict(verdict: ParallelVerdict) -> Self {
        Self {
            verdict,
            paused: false,
            cut_short: false,
            class: None,
            attempts: None,
        }
    }

    #[must_use]
    pub(crate) fn verdicts(members: Vec<Self>) -> Vec<ParallelVerdict> {
        members.into_iter().map(|member| member.verdict).collect()
    }
}

#[derive(Clone)]
pub(crate) enum ExtractionMode {
    ScoreVerdict,
    ScorelessVerdict,
    /// Blocker verification (analysis escalation).
    BlockerVerification {
        blockers: Arc<[String]>,
    },
}

#[derive(Clone)]
pub(crate) struct AgentSlot {
    pub idx: i64,
    pub agent_id: String,
    pub task: String,
    pub status: Outcome,
    pub outcome: Option<String>,
}

/// Map a failed round member's [`tokio::task::JoinError`] to a contained [`MemberOutcome`]: a
/// panic carries its message, and a cancellation becomes a `NoResponse` that is cut short exactly
/// when the process is shutting down, so any other cancellation remains a technical failure.
pub(crate) fn round_member_failed(ticket_id: &str, e: tokio::task::JoinError) -> MemberOutcome {
    let (reason, cut_short) = if e.is_panic() {
        (panic_message(&*e.into_panic()), false)
    } else {
        (
            "round member task was cancelled".to_string(),
            crate::shutdown::aborting(),
        )
    };
    tracing::warn!(ticket = %ticket_id, %reason, "round member task failed");
    MemberOutcome {
        verdict: ParallelVerdict::NoResponse(reason),
        paused: false,
        cut_short,
        class: None,
        attempts: None,
    }
}

pub(crate) fn validate_verdict_score(v: &Verdict) -> Result<(), String> {
    if v.score <= 10 {
        Ok(())
    } else {
        Err(format!("verdict score {} out of range [0,10]", v.score))
    }
}

pub(crate) fn validate_blocker_verification(
    v: &BlockerVerificationVerdict,
    blockers: &[String],
) -> Result<(), String> {
    if v.verdicts.is_empty() {
        return Err("blocker verification returned no verdicts".to_string());
    }
    if v.verdicts.len() != blockers.len() {
        return Err(format!(
            "blocker verification returned {} verdicts for {} blockers",
            v.verdicts.len(),
            blockers.len()
        ));
    }
    let mut seen = vec![false; blockers.len()];
    for item in &v.verdicts {
        if item.index >= blockers.len() {
            return Err(format!("blocker index {} out of range", item.index));
        }
        if seen[item.index] {
            return Err(format!("duplicate blocker index {}", item.index));
        }
        seen[item.index] = true;
        if item.reasoning.trim().is_empty() {
            return Err(format!("blocker {} missing reasoning", item.index));
        }
        if item.impact.trim().is_empty() {
            return Err(format!("blocker {} missing impact", item.index));
        }
    }
    Ok(())
}

#[must_use]
pub(crate) fn serialize_verdict_outcome(result: &ParallelVerdict) -> String {
    match result {
        ParallelVerdict::Verdict(v) => serde_json::json!({ "verdict": v }).to_string(),
        ParallelVerdict::Analysis(v) => serde_json::json!({ "verdict": v }).to_string(),
        ParallelVerdict::NoResponse(reason) => {
            serde_json::json!({ "no_response": reason }).to_string()
        }
        ParallelVerdict::ParseFailed(f) => {
            serde_json::json!({ "parse_failed": raw_response_dump_section(f) }).to_string()
        }
        ParallelVerdict::BlockerVerification(v) => {
            serde_json::json!({ "blocker_verification": v }).to_string()
        }
    }
}

#[must_use]
pub(crate) fn deserialize_verdict_outcome(outcome: &str) -> ParallelVerdict {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(outcome) else {
        return ParallelVerdict::NoResponse("unreadable stored outcome".to_string());
    };
    if let Some(verdict) = v.get("verdict") {
        // A numeric `score` is the verification shape; score-less graded objects are analysis
        // verdicts, and the two are indistinguishable at the type level for empty-issue rows, so
        // `score` is the signal.
        if verdict.get("score").is_some() {
            if let Ok(vv) = serde_json::from_value::<crate::Verdict>(verdict.clone()) {
                return ParallelVerdict::Verdict(vv);
            }
        } else if let Ok(av) = serde_json::from_value::<crate::AnalysisVerdict>(verdict.clone()) {
            return ParallelVerdict::Analysis(av);
        }
        ParallelVerdict::NoResponse("unreadable stored verdict".to_string())
    } else if let Some(r) = v.get("no_response").and_then(serde_json::Value::as_str) {
        ParallelVerdict::NoResponse(r.to_string())
    } else if let Some(p) = v.get("parse_failed").and_then(serde_json::Value::as_str) {
        ParallelVerdict::NoResponse(p.to_string())
    } else if let Some(v) = v.get("blocker_verification") {
        match serde_json::from_value(v.clone()) {
            Ok(bv) => ParallelVerdict::BlockerVerification(bv),
            Err(_) => {
                ParallelVerdict::NoResponse("unreadable stored blocker verification".to_string())
            }
        }
    } else {
        ParallelVerdict::NoResponse("unrecognized stored outcome".to_string())
    }
}

/// Run the grouping pass ONCE for a round, returning the round plus its synthesis outcome so the
/// caller can reuse both. Skips the LLM pass when every verdict is clean, or for a round the caller
/// declares single-participant: there is nothing to merge, so the deterministic dump is the honest
/// artifact. Only the merged verification stage can declare one.
#[expect(clippy::too_many_arguments)] // stage, verdicts, role, round kind, workspace, ticket
pub(crate) async fn build_round_grouping(
    stage: &'static str,
    results: &[ParallelVerdict],
    role: Role,
    role_name: Option<&str>,
    single_participant_round: bool,
    ws: &Workspace,
    ticket_id: &str,
    ticket_title: &str,
) -> (JointRound, crate::consensus::RepairOutcome) {
    let round = build_joint_round(stage, results);
    let has_no_issues = round.has_no_issues();
    if has_no_issues || single_participant_round {
        (round, crate::consensus::RepairOutcome::Fallback)
    } else {
        let outcome = run_synthesis(&round, role, role_name, ws, ticket_id, ticket_title).await;
        (round, outcome)
    }
}

fn build_joint_round(stage: &'static str, results: &[ParallelVerdict]) -> JointRound {
    let mut verdicts: Vec<JointVerdict> = Vec::new();
    let mut failures: Vec<String> = Vec::new();
    let mut issues: Vec<Vec<String>> = vec![Vec::new(); results.len()];
    let mut grades: Vec<Vec<Option<crate::IssueGrade>>> = vec![Vec::new(); results.len()];
    for (i, r) in results.iter().enumerate() {
        match r {
            ParallelVerdict::Verdict(v) => {
                verdicts.push(JointVerdict::Score { verdict: v.clone() });
                issues[i].clone_from(&v.issues_detected);
                grades[i] = vec![None; v.issues_detected.len()];
            }
            ParallelVerdict::Analysis(v) => {
                verdicts.push(JointVerdict::Graded { verdict: v.clone() });
                issues[i] = v.issues_detected.iter().map(|a| a.text.clone()).collect();
                grades[i] = v.issues_detected.iter().map(|a| Some(a.grade)).collect();
            }
            ParallelVerdict::NoResponse(reason) => {
                failures.push(reason.clone());
            }
            ParallelVerdict::ParseFailed(f) => {
                failures.push(raw_response_dump_section(f));
            }
            ParallelVerdict::BlockerVerification(_) => {}
        }
    }
    JointRound {
        stage,
        verdicts,
        failures,
        issues,
        grades,
    }
}
