//! Verdict parsing and validation shared by the pipeline stages, plus the joint verdict comment
//! for a parallel round.
//!
//! A stage slot's answer is model text; each phase parses the structured verdict it asked for
//! through [`parse_json`], and verification judges a [`crate::Verdict`] by [`verdict_passes`].
//!
//! The joint comment merges a round's issues through the shared grouping core
//! ([`crate::consensus`]): a progress-preserving repair pass groups the agents' exact issue
//! statements — accepted groups freeze, repair rounds only touch the remainder — and contradiction
//! groups carry a `— DISPUTED` marker. Items are referenced by stable flat numeric ids; validation
//! is strictly structural and termination deterministically places every remaining item in the
//! ungrouped section.

use std::fmt::Write as _;

use crate::{ChatRequest, Role, Verdict, Workspace};

/// The lowest score a verification verdict may carry and still pass.
pub(crate) const PASS_SCORE: u8 = 9;

/// The reviewer ceiling: a round's calibration never dispatches more reviewers than this.
pub(crate) const MAX_REVIEWERS: usize = 3;
pub(crate) const DEFAULT_REVIEW_COUNT_LOW_CHURN: i64 = 2000;
pub(crate) const DEFAULT_REVIEW_COUNT_HIGH_CHURN: i64 = 10000;
/// Reviewer base when working-tree churn cannot be measured at all.
pub(crate) const DEFAULT_REVIEW_COUNT_UNMEASURABLE: usize = 2;

/// The `extract` schema a verification slot row carries: the answer is transformed into a
/// [`Verdict`] before the row settles, and a transformation failure fails the row.
#[must_use]
pub(crate) fn schema() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "properties": {
            "score": { "type": "integer", "minimum": 0, "maximum": 10 },
            "issues": { "type": "array", "items": { "type": "string" } }
        },
        "required": ["score", "issues"],
        "additionalProperties": false
    })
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

/// Parse a structured verdict from a slot's raw answer, tolerating markdown fences and common
/// model formatting slips.
pub(crate) fn parse_json<T: serde::de::DeserializeOwned>(answer: &str) -> Result<T, String> {
    crate::util::json::parse_fenced_json::<T>(answer).map_err(|e| e.to_string())
}

/// Parse a verification verdict and validate its score range.
pub(crate) fn parse_verdict(answer: &str) -> Result<Verdict, String> {
    let verdict: Verdict = parse_json(answer)?;
    validate_verdict_score(&verdict)?;
    Ok(verdict)
}

/// Whether a verification verdict passes the round: a score at or above [`PASS_SCORE`]. The score
/// rubric folds blockers into the 1-3 band, so no separate blocker flag exists.
#[must_use]
pub(crate) fn verdict_passes(verdict: &Verdict) -> bool {
    verdict.score >= PASS_SCORE
}

pub(crate) struct JointRound {
    pub stage: &'static str,
    /// How many participants produced a verdict (failed participants are not counted).
    pub verdict_count: usize,
    /// Per-agent issue texts, indexed by dispatch index — the text-only input to the grouping core.
    pub issues: Vec<Vec<String>>,
    /// Per-agent per-issue grades (analysis only; verification leaves every grade `None`).
    pub grades: Vec<Vec<Option<crate::IssueGrade>>>,
    /// Failed participants' plain responses, rendered in the comment appendix.
    pub failures: Vec<String>,
}

impl JointRound {
    #[must_use]
    pub fn has_no_issues(&self) -> bool {
        self.issues.iter().all(Vec::is_empty)
    }
}

/// Build the synthesis chat request for a stage role. The system prompt is byte-stable across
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
    crate::consensus::grouping_request(ws, role, role_name, &system, &user, "synthesis", "verdict")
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
/// carry a `— DISPUTED` marker), the ungrouped remainder, the first-accepted LLM summary (or,
/// on the fallback path with no issues, a deterministic empty-round summary), and the failed
/// participants' plain responses when there are any.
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
                let summary = if round.verdict_count == 0 {
                    "\n\n### Summary\nNo issues to merge — no agent produced a verdict."
                } else {
                    "\n\n### Summary\nNo issues found."
                };
                out.push_str(summary);
            }
        }
    }

    if !round.failures.is_empty() {
        append_plain_responses(&mut out, &round.failures, false);
    }

    crate::util::failure_detail(out.trim_start_matches('\n'), "joint verdict comment")
}

/// Append failed participants' plain responses under one appendix heading. `heading_present`
/// reports whether the comment already carries the heading (blocker-verifier failures are appended
/// to a base comment that may already carry the base failures).
pub(crate) fn append_plain_responses(
    comment: &mut String,
    failures: &[String],
    heading_present: bool,
) {
    if failures.is_empty() {
        return;
    }
    if !heading_present {
        comment.push_str("\n\n### Plain participant responses");
    }
    for failure in failures {
        let _ = write!(comment, "\n- {failure}");
    }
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
    round.grades.get(agent)?.get(item).copied().flatten()
}

/// A member's display grade: the highest grade across its representative and collapsed same-fact
/// ids (analysis only).
fn member_grade(
    round: &JointRound,
    table: &crate::consensus::ItemTable<'_>,
    member: &crate::consensus::GroupingMember,
) -> Option<crate::IssueGrade> {
    member
        .ids()
        .filter_map(|id| issue_grade(round, table, id))
        .max()
}

fn graded_text(
    round: &JointRound,
    table: &crate::consensus::ItemTable<'_>,
    id: usize,
    text: &str,
) -> String {
    match issue_grade(round, table, id) {
        Some(grade) => format!("[{}] {text}", grade.as_str()),
        None => text.to_string(),
    }
}

fn member_bullet(
    round: &JointRound,
    table: &crate::consensus::ItemTable<'_>,
    member: &crate::consensus::GroupingMember,
) -> String {
    match member_grade(round, table, member) {
        Some(grade) => format!("[{}] {}", grade.as_str(), member_text(table, member)),
        None => member_text(table, member),
    }
}

/// Run the grouping pass ONCE for a round, returning the round plus its synthesis outcome so the
/// caller can reuse both. Skips the LLM pass when every verdict is clean, or for a round the caller
/// declares single-participant: there is nothing to merge, so the deterministic dump is the honest
/// artifact. Only the merged verification stage can declare one.
#[expect(clippy::too_many_arguments)] // stage, verdicts, role, round kind, workspace, ticket
pub(crate) async fn build_round_grouping(
    stage: &'static str,
    results: &[Verdict],
    role: Role,
    role_name: Option<&str>,
    single_participant_round: bool,
    ws: &Workspace,
    ticket_id: &str,
    ticket_title: &str,
) -> (JointRound, crate::consensus::RepairOutcome) {
    let round = build_joint_round(stage, results);
    if single_participant_round {
        (round, crate::consensus::RepairOutcome::Fallback)
    } else {
        let outcome = group_round(&round, role, role_name, ws, ticket_id, ticket_title).await;
        (round, outcome)
    }
}

/// Run the grouping pass for a built round; a clean round skips the LLM call (nothing to merge).
pub(crate) async fn group_round(
    round: &JointRound,
    role: Role,
    role_name: Option<&str>,
    ws: &Workspace,
    ticket_id: &str,
    ticket_title: &str,
) -> crate::consensus::RepairOutcome {
    if round.has_no_issues() {
        crate::consensus::RepairOutcome::Fallback
    } else {
        run_synthesis(round, role, role_name, ws, ticket_id, ticket_title).await
    }
}

#[must_use]
pub(crate) fn build_joint_round(stage: &'static str, results: &[Verdict]) -> JointRound {
    let issues: Vec<Vec<String>> = results
        .iter()
        .map(|verdict| verdict.issues_detected.clone())
        .collect();
    let grades = issues
        .iter()
        .map(|issues| vec![None; issues.len()])
        .collect();
    JointRound {
        stage,
        verdict_count: results.len(),
        issues,
        grades,
        failures: Vec::new(),
    }
}

/// Build the round for a graded analysis stage: per-agent issue texts and grades, plus the failed
/// participants' plain responses.
#[must_use]
pub(crate) fn build_analysis_round(
    stage: &'static str,
    results: &[crate::AnalysisVerdict],
    failures: Vec<String>,
) -> JointRound {
    let issues: Vec<Vec<String>> = results
        .iter()
        .map(|verdict| {
            verdict
                .issues_detected
                .iter()
                .map(|issue| issue.text.clone())
                .collect()
        })
        .collect();
    let grades = results
        .iter()
        .map(|verdict| {
            verdict
                .issues_detected
                .iter()
                .map(|issue| Some(issue.grade))
                .collect()
        })
        .collect();
    JointRound {
        stage,
        verdict_count: results.len(),
        issues,
        grades,
        failures,
    }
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

/// Validate that a verdict score is within `[0, 10]`.
pub(crate) fn validate_verdict_score(v: &Verdict) -> Result<(), String> {
    if v.score <= 10 {
        Ok(())
    } else {
        Err(format!("verdict score {} out of range [0,10]", v.score))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_a_fenced_verdict_and_checks_its_score() {
        let verdict =
            parse_verdict("```json\n{\"score\": 9, \"issues\": []}\n```").expect("a valid verdict");
        assert_eq!(verdict.score, 9);
        assert!(verdict_passes(&verdict));
    }

    #[test]
    fn rejects_an_out_of_range_score() {
        let err = parse_verdict("{\"score\": 200, \"issues\": []}").unwrap_err();
        assert!(err.contains("out of range"), "{err}");
    }

    #[test]
    fn a_low_score_does_not_pass() {
        let verdict =
            parse_verdict("{\"score\": 3, \"issues\": [\"broken\"]}").expect("a valid verdict");
        assert!(!verdict_passes(&verdict));
    }

    /// Reviewer count scales with changed lines: 1 up to 2000, 2 below 10000, 3 from there.
    #[test]
    fn review_count_scales_with_change_volume() {
        for (churn, expected) in [
            (0, 1),
            (2000, 1),
            (2001, 2),
            (9999, 2),
            (10000, 3),
            (50000, 3),
        ] {
            assert_eq!(
                review_base_from_signals(churn),
                expected,
                "churn {churn} calibrates to {expected} reviewer(s)"
            );
        }
        assert_eq!(
            review_agent_count(1, 0),
            2,
            "P0 keeps the two-reviewer floor"
        );
        assert_eq!(
            review_agent_count(1, 1),
            1,
            "a non-P0 ticket keeps the band"
        );
        assert_eq!(
            review_agent_count(3, 0),
            3,
            "the floor never exceeds the ceiling"
        );
        assert_eq!(
            DEFAULT_REVIEW_COUNT_UNMEASURABLE, 2,
            "unmeasurable churn falls back to two reviewers"
        );
    }

    #[test]
    fn joint_comment_appends_failed_participants_plain_responses() {
        let mut round = build_joint_round(
            crate::pipeline::verification::STAGE,
            &[Verdict {
                score: 9,
                issues_detected: Vec::new(),
            }],
        );
        round.failures =
            vec!["Raw agent response (last attempt):\n```\nnot a verdict\n```".to_string()];
        let table = crate::consensus::ItemTable::new(&round.issues);

        let comment =
            render_joint_comment(&round, &crate::consensus::RepairOutcome::Fallback, &table);

        assert!(comment.contains("No issues found."), "{comment}");
        assert!(
            comment.contains("### Plain participant responses"),
            "{comment}"
        );
        assert!(comment.contains("not a verdict"), "{comment}");
    }
}
