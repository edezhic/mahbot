//! Analysis phase module — parallel analysts research a backlog ticket.

use std::sync::Arc;

use crate::outcome::Outcome;
use crate::pipeline::board::Ticket;
use crate::prompt::{load_prompt, load_prompt_sections, substitute};
use crate::workspace_profile::{Slot, Staffed};
use crate::{Role, Workspace};

use super::{
    AgentSlot, BoardStore, ExtractionMode, JointRound, MemberOutcome, ParallelVerdict, TicketPhase,
    TransitionCtx, Write, agent_slot_from_roster_row, build_agent_slots, build_round_grouping,
    debug, deserialize_verdict_outcome, guard_job_phase, info, insert_round_slots, issue_grade,
    pause_freezing, rearm_resumed_slots, render_joint_comment, reset_phase_attempt,
    run_parallel_agents, warn, with_comment_and_transition,
};

const BASE_ANALYST_COUNT: usize = 2;

const ESCALATION_ANALYST_COUNT: usize = 2;

pub(crate) const STAGE: &str = "Analysis";

fn load_ticket_analysis_angles() -> Vec<String> {
    load_prompt_sections("analyze/ticket_angles.md")
}

pub(super) fn base_slots(ticket_id: &str, role_token: &str, prompt: &str) -> Vec<AgentSlot> {
    build_agent_slots(
        ticket_id,
        role_token,
        prompt,
        &load_ticket_analysis_angles(),
        0,
        BASE_ANALYST_COUNT,
    )
}

pub(crate) async fn run(ticket: Arc<Ticket>, ws: Workspace, job_id: String) {
    if guard_job_phase(&ticket.id, TicketPhase::Analysis, &job_id).await {
        return;
    }
    // Who staffs analysis, resolved once for the round: both cohorts and the consolidated comment
    // belong to the stage, whoever runs it. An assignment that cannot be read, or one that edits a
    // folder another editor holds, waits for a later tick.
    let profile = crate::workspace_profile::read(&ws).profile;
    let Some(staffed) = super::stage_staffing(&profile, &ws, Slot::Analysis, &ticket.id).await
    else {
        return;
    };
    dispatch_backlog_analysts(ticket, ws, &job_id, &staffed).await;
}

/// Build the base analysis slot roster onto the phase job. `None` when the roster could not be
/// written: the round never starts on a half-written plan, and the poller re-drives the job.
async fn ensure_analysis_slots(
    ticket: &Ticket,
    job_id: &str,
    prompt: &str,
    staffed: &Staffed,
) -> Option<Vec<AgentSlot>> {
    let slots = base_slots(&ticket.id, &staffed.pin_role(), prompt);
    match insert_round_slots(
        job_id,
        &[(crate::jobs::AgentKind::Analyst, staffed.name(), &slots)],
    )
    .await
    {
        Ok(()) => Some(slots),
        Err(e) => {
            warn!(
                ticket = %ticket.id,
                job = %job_id,
                error = %e,
                "Failed to write the analysis roster — round not started",
            );
            None
        }
    }
}

/// Append the escalation cohort to the phase job: purely blocker-verification slots that inherit NO
/// base angle. The starting idx derives from the max stored idx (not the roster length), so a
/// resumed roster with prior rows never collides.
async fn append_analysis_slots(
    ticket: &Ticket,
    job_id: &str,
    prompt: &str,
    staffed: &Staffed,
) -> anyhow::Result<Vec<AgentSlot>> {
    let roster = crate::jobs::list_agents_for_job(&crate::session::store().conn, job_id).await?;
    let next_idx = roster
        .iter()
        .filter_map(|r| r.idx)
        .max()
        .map_or(0, |m| m + 1);
    let slots = build_agent_slots(
        &ticket.id,
        &staffed.pin_role(),
        prompt,
        &[],
        next_idx,
        ESCALATION_ANALYST_COUNT,
    );
    insert_round_slots(
        job_id,
        &[(
            crate::jobs::AgentKind::BlockerVerifier,
            staffed.name(),
            &slots,
        )],
    )
    .await?;
    Ok(slots)
}

/// One escalated deduplicated group for the blocker-verification round. `text` is the display
/// string baked into the verifier instructions — "{heading}: {representative}" for a grouped entry,
/// the issue text for a lone blocker — so the report renders it directly with no prose-splitting on
/// resume.
pub(crate) struct EscalationEntry {
    pub text: String,
}

pub(crate) struct ResolvedBlocker {
    pub text: String,
    pub kind: crate::BlockerKind,
    pub severity: crate::BlockerSeverity,
    pub impact: String,
    pub reasoning: String,
}

/// Human label for a blocker kind (display only; never stored).
fn display_kind(kind: crate::BlockerKind) -> &'static str {
    match kind {
        crate::BlockerKind::MainPathBlocker => "main-path blocker",
        crate::BlockerKind::RiskEdgeCase => "risk/edge-case",
    }
}

/// Human label for a blocker severity (display only; never stored).
fn display_severity(severity: crate::BlockerSeverity) -> &'static str {
    match severity {
        crate::BlockerSeverity::Low => "low",
        crate::BlockerSeverity::Medium => "medium",
        crate::BlockerSeverity::High => "high",
        crate::BlockerSeverity::Critical => "critical",
    }
}

/// Merge the escalation verifiers' substance verdicts into one per-blocker outcome: severity is the
/// max across verifiers, kind is `main_path_blocker` if any verifier chose it, and impact/reasoning
/// concatenate the non-empty values with " — ". A verifier with no verdict contributes nothing;
/// every blocker survives enriched (never filtered).
pub(crate) fn apply_blocker_verification(
    entries: &[EscalationEntry],
    verdicts: &[&crate::BlockerVerificationVerdict],
) -> Vec<ResolvedBlocker> {
    entries
        .iter()
        .enumerate()
        .map(|(i, entry)| {
            let mut severity = crate::BlockerSeverity::Low;
            let mut kind = crate::BlockerKind::RiskEdgeCase;
            let mut impact_parts: Vec<&str> = Vec::new();
            let mut reasoning_parts: Vec<&str> = Vec::new();
            for round in verdicts {
                for item in &round.verdicts {
                    if item.index != i {
                        continue;
                    }
                    if item.severity > severity {
                        severity = item.severity;
                    }
                    if item.kind == crate::BlockerKind::MainPathBlocker {
                        kind = item.kind;
                    }
                    if !item.impact.trim().is_empty() {
                        impact_parts.push(item.impact.trim());
                    }
                    if !item.reasoning.trim().is_empty() {
                        reasoning_parts.push(item.reasoning.trim());
                    }
                }
            }
            ResolvedBlocker {
                text: entry.text.clone(),
                kind,
                severity,
                impact: impact_parts.join(" — "),
                reasoning: reasoning_parts.join(" — "),
            }
        })
        .collect()
}

/// Marker `format_blocker_list` emits before the numbered entries. The resume parser anchors on
/// THIS line, not the prompt's lead-in prose, so edits to `analyze/blocker_verification.md` cannot
/// silently break crash-resume.
const BLOCKER_LIST_MARKER: &str = "Blocker list:";

/// Legacy prompt lead-in (`analyze/blocker_verification.md`) from tasks baked before
/// [`BLOCKER_LIST_MARKER`] existed — a resume fallback so an escalation task stored by the previous
/// version still recovers across a deploy.
const LEGACY_BLOCKER_LIST_MARKER: &str = "matching index.";

fn format_blocker_list(entries: &[EscalationEntry]) -> String {
    let mut out = format!("{BLOCKER_LIST_MARKER}\n");
    for (i, e) in entries.iter().enumerate() {
        let text = e.text.replace('\r', "").replace('\n', " ");
        let _ = writeln!(out, "{i}. {text}");
    }
    out
}

fn format_blocker_verification_report(blockers: &[ResolvedBlocker]) -> String {
    let mut out = String::from("\n\n### Blocker verification\n");
    let _ = writeln!(
        out,
        "{} flagged blocker(s) verified with substance grades:",
        blockers.len()
    );
    for (i, b) in blockers.iter().enumerate() {
        let _ = writeln!(
            out,
            "\n{}. {} — {} (severity: {})",
            i + 1,
            b.text,
            display_kind(b.kind),
            display_severity(b.severity),
        );
        let _ = write!(out, "\n   Impact: {}", b.impact);
        let _ = write!(out, "\n   Reasoning: {}", b.reasoning);
    }
    out
}

fn append_escalation_report(
    joint_comment: &mut String,
    entries: &[EscalationEntry],
    escalation_results: &[ParallelVerdict],
) {
    let verification: Vec<&crate::BlockerVerificationVerdict> = escalation_results
        .iter()
        .filter_map(|r| match r {
            ParallelVerdict::BlockerVerification(v) => Some(v),
            _ => None,
        })
        .collect();
    let dispatched = escalation_results.len();
    let succeeded = verification.len();
    if succeeded == 0 {
        if dispatched > 0 {
            joint_comment.push_str(
                "\n\n### Blocker verification\n\
                 The verification round could not produce a verdict — the base-round \
                 blockers remain unverified.",
            );
        }
        return;
    }
    let resolved = apply_blocker_verification(entries, &verification);
    joint_comment.push_str(&format_blocker_verification_report(&resolved));
    if succeeded < dispatched {
        let _ = write!(
            joint_comment,
            "\n\nNote: only {succeeded} of {dispatched} verifier(s) returned a verdict; the \
             failed verifier(s) did not participate."
        );
    }
}

fn format_grade_summary(results: &[ParallelVerdict]) -> String {
    let mut clean = 0usize;
    let mut minor = 0usize;
    let mut major = 0usize;
    let mut blocker = 0usize;
    let mut missing = 0usize;
    for r in results {
        match r {
            ParallelVerdict::Analysis(v) => {
                if v.issues_detected.is_empty() {
                    clean += 1;
                } else {
                    match v.issues_detected.iter().map(|a| a.grade).max() {
                        Some(crate::IssueGrade::Blocker) => blocker += 1,
                        Some(crate::IssueGrade::Major) => major += 1,
                        _ => minor += 1,
                    }
                }
            }
            ParallelVerdict::NoResponse(_) | ParallelVerdict::ParseFailed(_) => missing += 1,
            _ => {}
        }
    }
    let total = results.len();
    let description = [
        (blocker, "flagged a blocker"),
        (major, "found major issues"),
        (minor, "found minor issues"),
        (clean, "found no issues"),
        (missing, "provided no analysis"),
    ]
    .iter()
    .filter(|&&(count, _)| count > 0)
    .map(|&(count, label)| {
        if count == total {
            format!("All {label}")
        } else {
            format!("{count} {label}")
        }
    })
    .collect::<Vec<_>>()
    .join(", ");
    format!("{total} analysts reviewed this ticket. {description}.")
}

/// Build the escalation entries (whole deduplicated groups) from the round's grouping outcome. A
/// group escalates when ANY member (collapsed same-fact ids included) carries `grade = blocker`,
/// and the entry uses the group heading with the FIRST blocker-bearing member's text. Ungrouped
/// blockers fail open as lone entries, and a `Fallback` outcome (no grouping) escalates every
/// blocker as one.
fn escalation_groups(
    round: &JointRound,
    outcome: &crate::consensus::RepairOutcome,
) -> Vec<EscalationEntry> {
    let table = crate::consensus::ItemTable::new(&round.issues);
    // First blocker-bearing id within a set of members (incl. collapsed ids),
    // scanning representative then collapsed ids. `None` when none is blocker.
    let first_blocker = |members: &[crate::consensus::GroupingMember]| {
        for member in members {
            for id in member.ids() {
                if issue_grade(round, &table, id) == Some(crate::IssueGrade::Blocker) {
                    return Some(id);
                }
            }
        }
        None
    };
    match outcome {
        crate::consensus::RepairOutcome::Repaired { output, .. } => {
            let mut entries = Vec::new();
            for group in &output.groups {
                if let Some(id) = first_blocker(&group.members) {
                    let member_text = table
                        .resolve(id)
                        .map(|(_, t)| t.to_string())
                        .unwrap_or_default();
                    entries.push(EscalationEntry {
                        text: format!("{}: {}", group.heading, member_text),
                    });
                }
            }
            // Ungrouped blockers still escalate (fail-open): the LLM left a
            // genuine blocker thematically isolated, but the most severe
            // finding must still be substance-verified.
            for member in &output.ungrouped {
                if first_blocker(std::slice::from_ref(member)).is_some()
                    && let Some((_, text)) = table.resolve(member.id)
                {
                    entries.push(EscalationEntry {
                        text: text.to_string(),
                    });
                }
            }
            entries
        }
        crate::consensus::RepairOutcome::Fallback => {
            // No LLM grouping (exhausted or clean): escalate every blocker
            // item as a lone entry — the old deterministic escalation never
            // depended on grouping success.
            let mut entries = Vec::new();
            for id in 0..table.len() {
                if issue_grade(round, &table, id) == Some(crate::IssueGrade::Blocker)
                    && let Some((_, text)) = table.resolve(id)
                {
                    entries.push(EscalationEntry {
                        text: text.to_string(),
                    });
                }
            }
            entries
        }
    }
}

/// Parse the numbered blocker list baked into a stored escalation slot's task.
/// The list is anchored on [`BLOCKER_LIST_MARKER`] (co-located with the
/// generator so prompt-asset edits cannot silently break crash-resume
/// recovery), falling back to the legacy `matching index.` lead-in for tasks
/// baked by a previous code version; each following trimmed line matching
/// `^\d+\.\s+(.+)$` yields one entry whose text is the full displayed line.
/// Returns in order.
fn parse_escalation_entries(task: &str) -> Vec<EscalationEntry> {
    let anchor = task
        .find(BLOCKER_LIST_MARKER)
        .map(|p| (p, BLOCKER_LIST_MARKER.len()))
        .or_else(|| {
            task.find(LEGACY_BLOCKER_LIST_MARKER)
                .map(|p| (p, LEGACY_BLOCKER_LIST_MARKER.len()))
        });
    let Some((start, marker_len)) = anchor else {
        return Vec::new();
    };
    let mut entries = Vec::new();
    for line in task[start + marker_len..].lines() {
        let Some(text) = split_numbered(line.trim()) else {
            continue;
        };
        entries.push(EscalationEntry {
            text: text.to_string(),
        });
    }
    entries
}

fn split_numbered(line: &str) -> Option<&str> {
    let after_digits = line.trim_start_matches(|c: char| c.is_ascii_digit());
    if after_digits.len() == line.len() {
        return None;
    }
    let after_dot = after_digits.strip_prefix('.')?;
    let after_ws = after_dot.trim_start();
    if after_ws.is_empty() {
        return None;
    }
    Some(after_ws)
}

/// The parts of a base analysis round the escalation step extends: the verdicts it appends to, the
/// pause flag it sets, and the escalation report it records.
struct AnalysisRoundState<'a> {
    results: &'a mut Vec<ParallelVerdict>,
    paused: &'a mut bool,
    escalation_entries: &'a mut Vec<EscalationEntry>,
}

/// A finished analysis round's verdicts, ready to finalize: both halves of the results, the joint
/// round they were grouped into, and the escalation report beside them.
struct AnalysisVerdicts<'a> {
    base: &'a [ParallelVerdict],
    escalation: &'a [ParallelVerdict],
    round: &'a JointRound,
    outcome: &'a crate::consensus::RepairOutcome,
    escalation_entries: &'a [EscalationEntry],
}

/// Escalate a base analysis round that flagged blocker groups: run a
/// blocker-verification cohort on the SAME phase job, extending `results`.
/// Returns `false` when the ticket left the Analysis phase; sets `paused` when
/// the escalation round itself was pause-frozen.
///
/// This is the FRESH-append path only. An interrupted escalation round is
/// resumed by [`dispatch_backlog_analysts`] via [`resume_escalation_round`],
/// which reconstructs the frozen base verdicts and re-runs only the not-Done
/// escalation slots from the stored roster — so no duplicate-idx rows
/// accumulate here and no completed escalation work is re-dispatched.
#[must_use]
async fn maybe_escalate_analysis(
    ticket: &Arc<Ticket>,
    ws: &Workspace,
    job_id: &str,
    state: AnalysisRoundState<'_>,
    round: &JointRound,
    outcome: &crate::consensus::RepairOutcome,
    staffed: &Staffed,
) -> bool {
    let entries = escalation_groups(round, outcome);
    if entries.is_empty() {
        return true;
    }
    if crate::shutdown::aborting() {
        return true;
    }
    if guard_job_phase(&ticket.id, TicketPhase::Analysis, job_id).await {
        return false;
    }
    info!(
        ticket = %ticket.id,
        blockers = entries.len(),
        analysts = ESCALATION_ANALYST_COUNT,
        "Base analysis flagged blocker groups — escalating with the blocker-verification cohort",
    );
    let escalation_task = substitute(
        &load_prompt("analyze/blocker_verification.md"),
        &[("{{blockers}}", &format_blocker_list(&entries))],
    );
    let extra_slots = match append_analysis_slots(ticket, job_id, &escalation_task, staffed).await {
        Ok(s) => s,
        Err(e) => {
            warn!(ticket = %ticket.id, error = %e, "Failed to append escalation slots — proceeding with base round");
            return true;
        }
    };
    if extra_slots.is_empty() {
        return true;
    }
    let (extra, extra_paused) =
        run_blocker_verification(ticket, ws, job_id, &entries, &extra_slots, false, staffed).await;
    state.results.extend(extra);
    *state.paused |= extra_paused;
    *state.escalation_entries = entries;
    true
}

/// Dispatch the blocker-verification escalation round: load the shared
/// extraction prompt, bake the escalation entries' texts into the extraction
/// mode, and run `slots` on the phase job. Returns the round's verdicts and
/// whether it was pause-frozen.
async fn run_blocker_verification(
    ticket: &Arc<Ticket>,
    ws: &Workspace,
    job_id: &str,
    entries: &[EscalationEntry],
    slots: &[AgentSlot],
    resume: bool,
    staffed: &Staffed,
) -> (Vec<ParallelVerdict>, bool) {
    let extraction_prompt = load_prompt("extraction/blocker_verification.md");
    let blockers_arc =
        Arc::<[String]>::from(entries.iter().map(|e| e.text.clone()).collect::<Vec<_>>());
    let (outcomes, paused) = run_parallel_agents(
        ticket,
        ws,
        staffed,
        &extraction_prompt,
        ExtractionMode::BlockerVerification {
            blockers: blockers_arc,
        },
        job_id,
        slots,
        TicketPhase::Analysis,
        resume,
    )
    .await;
    // Analysis deaths never stop the workspace, so only the verdicts are of interest here.
    (MemberOutcome::verdicts(outcomes), paused)
}

/// Run an analysis round: the base analyst cohort researches a backlog ticket
/// on the phase job, escalating to a blocker-verification cohort when the base
/// round aggregates blockers.
///
/// On a re-drive of an interrupted round (non-empty roster) this slot-resumes:
/// an incomplete base round re-runs its not-Done base slots from their stored
/// tasks; a base round that already appended escalation slots has its base
/// verdicts reconstructed from stored outcomes (freezing the blocker list) and
/// only the not-Done escalation slots are re-run. A roster this build cannot
/// read back as an analysis round is never resumed at a guessed cohort boundary
/// — the job is dropped and the round re-runs whole.
async fn dispatch_backlog_analysts(
    ticket: Arc<Ticket>,
    ws: Workspace,
    job_id: &str,
    staffed: &Staffed,
) {
    let message = super::analyst_task_prompt(&ticket);

    let conn = &crate::session::store().conn;
    let Some(roster) = super::read_roster_or_bail(&ticket.id, job_id).await else {
        return;
    };
    if roster.is_empty() {
        let Some(slots) = ensure_analysis_slots(&ticket, job_id, &message, staffed).await else {
            return;
        };
        run_analysis_round(&ticket, &ws, job_id, &slots, false, staffed).await;
        return;
    }
    if !super::roster_matches_staffing(&roster, staffed.name()) {
        warn!(
            ticket = %ticket.id,
            job = %job_id,
            "Roster written by another staffing — re-driving the round from scratch",
        );
        let _ = crate::jobs::terminalize_job(conn, job_id).await;
        return;
    }

    let Some(plan) = RoundPlan::from_roster(&roster) else {
        // A roster that is not an analysis round (a wider build's base round, or another
        // version's shape) is never resumed as one: dropping the job makes the poller
        // re-create it, so the round re-runs whole. The job is gone afterwards, so the
        // roster's shape is logged here or not at all.
        warn!(
            ticket = %ticket.id,
            job = %job_id,
            rows = roster.len(),
            kinds = %roster.iter().map(|r| r.kind.as_str()).collect::<Vec<_>>().join(","),
            "Unreadable analysis roster — re-driving the round from scratch",
        );
        let _ = crate::jobs::terminalize_job(conn, job_id).await;
        return;
    };
    if plan.escalation.is_empty() {
        rearm_resumed_slots(&ticket.id, job_id, "analysis base", &[&plan.base]).await;
        run_analysis_round(&ticket, &ws, job_id, &plan.base, true, staffed).await;
    } else {
        // Base round completed (it triggered the escalation): reconstruct the base verdicts
        // from stored outcomes — NOT a re-run — so the blocker list the escalation slots
        // were built for stays frozen.
        let base_results: Vec<ParallelVerdict> = plan
            .base
            .iter()
            .map(|slot| deserialize_verdict_outcome(slot.outcome.as_deref().unwrap_or("")))
            .collect();
        resume_escalation_round(&ticket, &ws, job_id, base_results, plan.escalation, staffed).await;
    }
}

struct RoundPlan {
    base: Vec<AgentSlot>,
    escalation: Vec<AgentSlot>,
}

impl RoundPlan {
    /// Split a stored roster into cohorts by the rows' own roster labels — never by slot
    /// position, so a base round written by a differently-sized build cannot be cut at the
    /// wrong place and silently lose a verdict. `None` unless the roster carries exactly
    /// [`BASE_ANALYST_COUNT`] base rows, either no escalation rows or exactly
    /// [`ESCALATION_ANALYST_COUNT`] of them, and no row of any other kind.
    fn from_roster(roster: &[crate::jobs::AgentRow]) -> Option<Self> {
        let cohort = |kind: crate::jobs::AgentKind| -> Vec<AgentSlot> {
            roster
                .iter()
                .filter(|row| row.kind == kind.as_str())
                .map(agent_slot_from_roster_row)
                .collect()
        };
        let base = cohort(crate::jobs::AgentKind::Analyst);
        let escalation = cohort(crate::jobs::AgentKind::BlockerVerifier);
        let escalation_ok = escalation.is_empty() || escalation.len() == ESCALATION_ANALYST_COUNT;
        if base.len() != BASE_ANALYST_COUNT
            || !escalation_ok
            || base.len() + escalation.len() != roster.len()
        {
            return None;
        }
        Some(Self { base, escalation })
    }
}

/// Build the base-round grouping and finalize: the orphaned-escalation-slots arm of
/// [`resume_escalation_round`] passes an empty escalation report, while the normal resume passes
/// the re-run base grouping and the baked-in escalation entries.
async fn finalize_analysis_round_with_grouping(
    ws: &Workspace,
    ticket: &Ticket,
    base_results: &[ParallelVerdict],
    escalation_results: &[ParallelVerdict],
    escalation_entries: &[EscalationEntry],
    job_id: &str,
    staffed: &Staffed,
) {
    let (round, outcome) = build_round_grouping(
        STAGE,
        base_results,
        staffed.role(),
        false,
        ws,
        &ticket.id,
        &ticket.title,
    )
    .await;
    finalize_analysis_round(
        ticket,
        AnalysisVerdicts {
            base: base_results,
            escalation: escalation_results,
            round: &round,
            outcome: &outcome,
            escalation_entries,
        },
        job_id,
        staffed,
    )
    .await;
}

/// Resume an escalation round whose base verdicts are frozen, from the escalation cohort the plan
/// read back: already-Done slots are reconstructed from stored outcomes and the not-Done ones
/// re-run with their stored tasks, while the escalation group list is re-derived from the task
/// baked into the first escalation slot (never re-run through consolidation).
async fn resume_escalation_round(
    ticket: &Arc<Ticket>,
    ws: &Workspace,
    job_id: &str,
    base_results: Vec<ParallelVerdict>,
    escalation_slots: Vec<AgentSlot>,
    staffed: &Staffed,
) {
    let entries = parse_escalation_entries(&escalation_slots[0].task);
    if entries.is_empty() {
        finalize_analysis_round_with_grouping(ws, ticket, &base_results, &[], &[], job_id, staffed)
            .await;
        return;
    }
    if crate::shutdown::aborting()
        || guard_job_phase(&ticket.id, TicketPhase::Analysis, job_id).await
    {
        return;
    }
    rearm_resumed_slots(
        &ticket.id,
        job_id,
        "analysis escalation",
        &[&escalation_slots],
    )
    .await;
    let (extra, extra_paused) = run_blocker_verification(
        ticket,
        ws,
        job_id,
        &entries,
        &escalation_slots,
        true,
        staffed,
    )
    .await;
    if extra_paused {
        pause_freezing(ticket, job_id).await;
        return;
    }
    finalize_analysis_round_with_grouping(
        ws,
        ticket,
        &base_results,
        &extra,
        &entries,
        job_id,
        staffed,
    )
    .await;
}

/// Run an analysis round: parallel analysts, optional blocker-verification escalation, then verdict
/// finalization. `resume` marks a slot-resume round: not-Done base slots continue their sessions
/// and the leader-stagger is skipped.
async fn run_analysis_round(
    ticket: &Arc<Ticket>,
    ws: &Workspace,
    job_id: &str,
    slots: &[AgentSlot],
    resume: bool,
    staffed: &Staffed,
) {
    let extraction_prompt = load_prompt("extraction/analyst.md");
    let (base_outcomes, base_paused) = run_parallel_agents(
        ticket,
        ws,
        staffed,
        &extraction_prompt,
        ExtractionMode::ScorelessVerdict,
        job_id,
        slots,
        TicketPhase::Analysis,
        resume,
    )
    .await;
    if base_paused {
        pause_freezing(ticket, job_id).await;
        return;
    }
    let base_results = MemberOutcome::verdicts(base_outcomes);
    let base_count = base_results.len();
    let (round, outcome) = build_round_grouping(
        STAGE,
        &base_results,
        staffed.role(),
        false,
        ws,
        &ticket.id,
        &ticket.title,
    )
    .await;
    let mut results = base_results;
    let mut escalation_entries: Vec<EscalationEntry> = Vec::new();
    let mut paused = false;
    let state = AnalysisRoundState {
        results: &mut results,
        paused: &mut paused,
        escalation_entries: &mut escalation_entries,
    };
    if !maybe_escalate_analysis(ticket, ws, job_id, state, &round, &outcome, staffed).await {
        return;
    }
    if paused {
        pause_freezing(ticket, job_id).await;
        return;
    }
    let (base_results, escalation_results) = results.split_at(base_count);
    finalize_analysis_round(
        ticket,
        AnalysisVerdicts {
            base: base_results,
            escalation: escalation_results,
            round: &round,
            outcome: &outcome,
            escalation_entries: &escalation_entries,
        },
        job_id,
        staffed,
    )
    .await;
}

async fn finalize_analysis_round(
    ticket: &Ticket,
    verdicts: AnalysisVerdicts<'_>,
    job_id: &str,
    staffed: &Staffed,
) {
    if guard_job_phase(&ticket.id, TicketPhase::Analysis, job_id).await {
        return;
    }
    if crate::shutdown::aborting() {
        return;
    }
    process_analyst_verdicts(ticket, verdicts, job_id, staffed).await;
    if crate::shutdown::aborting() {
        return;
    }
    if let Err(e) = crate::jobs::terminalize_job(&crate::session::store().conn, job_id).await {
        warn!(
            ticket = %ticket.id,
            job = %job_id,
            error = %e,
            "Failed to terminalize analysis job",
        );
    }
}

/// Hard technical failure: no analyst produced usable output. Reset the attempt — the ticket stays
/// in Analysis for a fresh round, with no workspace pause (Analysis is not an implementation
/// phase), no retry limit and no bounce budget.
async fn reset_analysis_round(ticket: &Ticket, job_id: &str) {
    info!(
        ticket = %ticket.id,
        "Backlog analysis produced no usable output — resetting for a fresh attempt",
    );
    reset_phase_attempt(ticket, TicketPhase::Analysis, job_id, None).await;
}

/// Process the analyst verdicts and transition the ticket to Planning (fail-open — the ticket
/// always advances and the Manager decides). The one hard-failure exception: `extracted_count == 0`
/// resets the attempt (stay in Analysis, fresh round, no pause) instead of advancing with nothing.
async fn process_analyst_verdicts(
    ticket: &Ticket,
    verdicts: AnalysisVerdicts<'_>,
    job_id: &str,
    staffed: &Staffed,
) {
    let base_results = verdicts.base;
    let missing_analysis = base_results
        .iter()
        .filter(|r| r.is_technical_failure())
        .count();
    let dispatched = base_results.len();
    let extracted_count = dispatched - missing_analysis;
    if crate::shutdown::aborting() {
        return;
    }
    if extracted_count == 0 {
        reset_analysis_round(ticket, job_id).await;
        return;
    }
    info!(ticket = %ticket.id, "{}", format_grade_summary(base_results));
    let mut joint_comment = render_joint_comment(
        verdicts.round,
        verdicts.outcome,
        &crate::consensus::ItemTable::new(&verdicts.round.issues),
    );
    append_escalation_report(
        &mut joint_comment,
        verdicts.escalation_entries,
        verdicts.escalation,
    );
    if !matches!(
        with_comment_and_transition(
            TransitionCtx::notifying(
                ticket,
                TicketPhase::Analysis,
                TicketPhase::Planning,
                "Analyst",
                Role::Analyst.as_str(),
            ),
            async |tx| {
                BoardStore::add_comment_tx(tx, &ticket.id, STAGE, staffed.name(), &joint_comment)
                    .await?;
                Ok(())
            },
        )
        .await,
        Outcome::Done
    ) {
        return;
    }
    debug!(
        ticket = %ticket.id,
        nonempty_count = extracted_count,
        "Backlog analysis complete — moved to planning ({extracted_count}/{dispatched} extracted)",
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pins the [`parse_escalation_entries`] dual-anchor contract: the code-owned
    /// [`BLOCKER_LIST_MARKER`] AND the legacy `matching index.` lead-in both recover the full
    /// per-entry text, and a task with neither degrades to an empty list (fail-open).
    #[test]
    fn parse_escalation_entries_recover_marker_and_legacy_anchor() {
        let current = "report the outcome for each blocker using the matching index.\n\n\
                       Blocker list:\n\
                       0. Score-less verdict model: the shared type is unspecified\n\
                       1. Crash-resume reconciliation: the divergence is inconsistent";
        let entries = parse_escalation_entries(current);
        assert_eq!(entries.len(), 2);
        assert_eq!(
            entries[0].text,
            "Score-less verdict model: the shared type is unspecified"
        );
        assert_eq!(
            entries[1].text,
            "Crash-resume reconciliation: the divergence is inconsistent"
        );

        let legacy = "report the outcome for each blocker using the matching index.\n\n\
                      0. Score-less verdict model: the shared type is unspecified\n\
                      1. Crash-resume reconciliation: the divergence is inconsistent";
        let entries = parse_escalation_entries(legacy);
        assert_eq!(entries.len(), 2);
        assert_eq!(
            entries[0].text,
            "Score-less verdict model: the shared type is unspecified"
        );

        assert!(parse_escalation_entries("no blocker list anywhere").is_empty());
    }
}
