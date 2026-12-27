//! Analysis phase helpers — the analyst slots' prompts, the consolidated graded comment, and the
//! blocker-verification escalation.

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::pipeline::board::Ticket;
use crate::prompt::{deal_sections, load_prompt, load_prompt_sections, substitute};
use crate::{AnalysisVerdict, IssueGrade, Role};

use super::SlotSpec;

/// The comment role the consolidated analysis is recorded under.
pub(crate) const STAGE: &str = "Analysis";

const ANALYST_COUNT: usize = 2;
/// How many fresh blocker-verification analysts the escalation cohort dispatches.
pub(crate) const ESCALATION_ANALYST_COUNT: usize = 2;
/// The cohort label of the base analyst slots.
pub(crate) const ANALYST_COHORT: &str = "analyst";
/// The cohort label of the blocker-verification escalation slots.
pub(crate) const BLOCKER_VERIFIER_COHORT: &str = "blocker_verifier";

/// The analyst slots: each gets the ticket's analysis base prompt and its strided share of the
/// ticket-analysis angles. The verdict is extracted from the answer after the round by the row's
/// schema.
pub(crate) fn slots(ticket: &Ticket) -> Vec<SlotSpec> {
    let base = super::analyst_task_prompt(ticket);
    let angles = load_prompt_sections("analyze/ticket_angles.md");
    (0..ANALYST_COUNT)
        .map(|k| {
            let dealt = deal_sections(&angles, ANALYST_COUNT, k);
            SlotSpec {
                role: Role::Analyst.as_str().to_string(),
                task: format!("{base}\n\n{dealt}"),
                cohort: ANALYST_COHORT.to_string(),
            }
        })
        .collect()
}

/// Parse one analyst's graded verdict from its answer.
pub(crate) fn parse_verdict(answer: &str) -> Result<AnalysisVerdict, String> {
    super::verdict::parse_json(answer)
}

/// The `extract` schema an analyst slot row carries: the answer is transformed into an
/// [`AnalysisVerdict`] before the row settles.
#[must_use]
pub(crate) fn schema() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "properties": {
            "issues": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "text": { "type": "string" },
                        "grade": { "type": "string", "enum": ["minor", "major", "blocker"] }
                    },
                    "required": ["text", "grade"],
                    "additionalProperties": false
                }
            }
        },
        "required": ["issues"],
        "additionalProperties": false
    })
}

/// Whether an aggregated blocker hinders the main implementation path; the human label is emitted
/// at render time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum BlockerKind {
    MainPathBlocker,
    RiskEdgeCase,
}

/// Severity of an aggregated blocker. `Ord` uses declaration order so the merge can take the max.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum BlockerSeverity {
    Low,
    Medium,
    High,
    Critical,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct BlockerVerificationItem {
    pub index: usize,
    pub kind: BlockerKind,
    pub severity: BlockerSeverity,
    pub impact: String,
    pub reasoning: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct BlockerVerificationVerdict {
    pub verdicts: Vec<BlockerVerificationItem>,
}

/// Parse one blocker-verification analyst's verdict from its answer, enforcing exact coverage of
/// the injected blocker list when its length is known.
pub(crate) fn parse_blocker_verdict(
    answer: &str,
    expected_blockers: Option<usize>,
) -> Result<BlockerVerificationVerdict, String> {
    let verdict: BlockerVerificationVerdict = super::verdict::parse_json(answer)?;
    validate_blocker_verification(&verdict, expected_blockers)?;
    Ok(verdict)
}

/// Reject a blocker-verification verdict that does not cover every blocker exactly once with
/// non-empty impact and reasoning.
pub(crate) fn validate_blocker_verification(
    verdict: &BlockerVerificationVerdict,
    expected_blockers: Option<usize>,
) -> Result<(), String> {
    if verdict.verdicts.is_empty() {
        return Err("blocker verification returned no verdicts".to_string());
    }
    if let Some(expected) = expected_blockers
        && verdict.verdicts.len() != expected
    {
        return Err(format!(
            "blocker verification returned {} verdicts for {expected} blockers",
            verdict.verdicts.len()
        ));
    }
    let bound = expected_blockers.unwrap_or(usize::MAX);
    let mut seen = std::collections::HashSet::new();
    for item in &verdict.verdicts {
        if item.index >= bound {
            return Err(format!("blocker index {} out of range", item.index));
        }
        if !seen.insert(item.index) {
            return Err(format!("duplicate blocker index {}", item.index));
        }
        if item.reasoning.trim().is_empty() {
            return Err(format!("blocker {} missing reasoning", item.index));
        }
        if item.impact.trim().is_empty() {
            return Err(format!("blocker {} missing impact", item.index));
        }
    }
    Ok(())
}

/// The `extract` schema a blocker-verification slot row carries.
#[must_use]
pub(crate) fn blocker_schema() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "properties": {
            "verdicts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "index": { "type": "integer", "minimum": 0 },
                        "kind": { "type": "string", "enum": ["main_path_blocker", "risk_edge_case"] },
                        "severity": { "type": "string", "enum": ["low", "medium", "high", "critical"] },
                        "impact": { "type": "string" },
                        "reasoning": { "type": "string" }
                    },
                    "required": ["index", "kind", "severity", "impact", "reasoning"],
                    "additionalProperties": false
                }
            }
        },
        "required": ["verdicts"],
        "additionalProperties": false
    })
}

/// Marker before the numbered blocker entries handed to the verifier.
const BLOCKER_LIST_MARKER: &str = "Blocker list:";

fn format_blocker_list(entries: &[String]) -> String {
    let mut out = format!("{BLOCKER_LIST_MARKER}\n");
    for (i, entry) in entries.iter().enumerate() {
        let text = entry.replace('\r', "").replace('\n', " ");
        let _ = writeln!(out, "{i}. {text}");
    }
    out
}

/// The task prompt for a fresh blocker-verification analyst: the escalation entries baked into the
/// numbered blocker list.
pub(crate) fn blocker_verification_task(entries: &[String]) -> String {
    substitute(
        &load_prompt("analyze/blocker_verification.md"),
        &[("{{blockers}}", &format_blocker_list(entries))],
    )
}

/// Build the escalation entries (whole deduplicated groups): a group escalates when ANY member
/// carries `grade = blocker`.
pub(crate) fn escalation_groups(
    round: &super::verdict::JointRound,
    outcome: &crate::consensus::RepairOutcome,
) -> Vec<String> {
    let table = crate::consensus::ItemTable::new(&round.issues);
    let first_blocker = |members: &[crate::consensus::GroupingMember]| {
        for member in members {
            for id in member.ids() {
                if super::verdict::issue_grade(round, &table, id) == Some(IssueGrade::Blocker) {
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
                        .map(|(_, text)| text.to_string())
                        .unwrap_or_default();
                    entries.push(format!("{}: {}", group.heading, member_text));
                }
            }
            // Ungrouped blockers still escalate (fail-open): the most severe finding must still be
            // substance-verified.
            for member in &output.ungrouped {
                if first_blocker(std::slice::from_ref(member)).is_some()
                    && let Some((_, text)) = table.resolve(member.id)
                {
                    entries.push(text.to_string());
                }
            }
            entries
        }
        crate::consensus::RepairOutcome::Fallback => {
            let mut entries = Vec::new();
            for id in 0..table.len() {
                if super::verdict::issue_grade(round, &table, id) == Some(IssueGrade::Blocker)
                    && let Some((_, text)) = table.resolve(id)
                {
                    entries.push(text.to_string());
                }
            }
            entries
        }
    }
}

struct ResolvedBlocker {
    text: String,
    kind: BlockerKind,
    severity: BlockerSeverity,
    impact: String,
    reasoning: String,
}

fn display_kind(kind: BlockerKind) -> &'static str {
    match kind {
        BlockerKind::MainPathBlocker => "main-path blocker",
        BlockerKind::RiskEdgeCase => "risk/edge-case",
    }
}

fn display_severity(severity: BlockerSeverity) -> &'static str {
    match severity {
        BlockerSeverity::Low => "low",
        BlockerSeverity::Medium => "medium",
        BlockerSeverity::High => "high",
        BlockerSeverity::Critical => "critical",
    }
}

/// Merge the verifiers' substance verdicts into one per-blocker outcome: severity is the max, kind
/// is `main_path_blocker` if any verifier chose it, and impact/reasoning concatenate. Every blocker
/// survives enriched.
fn apply_blocker_verification(
    entries: &[String],
    verdicts: &[BlockerVerificationVerdict],
) -> Vec<ResolvedBlocker> {
    entries
        .iter()
        .enumerate()
        .map(|(i, entry)| {
            let mut severity = BlockerSeverity::Low;
            let mut kind = BlockerKind::RiskEdgeCase;
            let mut impact_parts: Vec<&str> = Vec::new();
            let mut reasoning_parts: Vec<&str> = Vec::new();
            for verdict in verdicts {
                for item in &verdict.verdicts {
                    if item.index != i {
                        continue;
                    }
                    if item.severity > severity {
                        severity = item.severity;
                    }
                    if item.kind == BlockerKind::MainPathBlocker {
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
                text: entry.clone(),
                kind,
                severity,
                impact: impact_parts.join(" — "),
                reasoning: reasoning_parts.join(" — "),
            }
        })
        .collect()
}

fn format_blocker_verification_report(blockers: &[ResolvedBlocker]) -> String {
    let mut out = String::from("\n\n### Blocker verification\n");
    let _ = writeln!(
        out,
        "{} flagged blocker(s) verified with substance grades:",
        blockers.len()
    );
    for (i, blocker) in blockers.iter().enumerate() {
        let _ = writeln!(
            out,
            "\n{}. {} — {} (severity: {})",
            i + 1,
            blocker.text,
            display_kind(blocker.kind),
            display_severity(blocker.severity),
        );
        let _ = write!(out, "\n   Impact: {}", blocker.impact);
        let _ = write!(out, "\n   Reasoning: {}", blocker.reasoning);
    }
    out
}

/// Append the blocker-verification report to the consolidated comment. Fail-open: an unparseable
/// verifier answer is already appended as a plain participant response, and the base-round
/// blockers still appear in the comment.
pub(crate) fn append_escalation_report(
    comment: &mut String,
    entries: &[String],
    verdicts: &[BlockerVerificationVerdict],
) {
    if entries.is_empty() {
        return;
    }
    if verdicts.is_empty() {
        comment.push_str(
            "\n\n### Blocker verification\n\
             No verifier produced a usable verdict — the base-round blockers remain unverified.",
        );
        return;
    }
    let resolved = apply_blocker_verification(entries, verdicts);
    comment.push_str(&format_blocker_verification_report(&resolved));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consensus::{GroupingGroup, GroupingMember, GroupingOutput, RepairOutcome};
    use crate::{AnalysisIssue, AnalysisVerdict};

    fn verdict(issues: &[(&str, IssueGrade)]) -> AnalysisVerdict {
        AnalysisVerdict {
            issues_detected: issues
                .iter()
                .map(|(text, grade)| AnalysisIssue {
                    text: (*text).to_string(),
                    grade: *grade,
                })
                .collect(),
        }
    }

    #[test]
    fn grouped_comment_keeps_grades_and_shows_the_highest_collapsed_grade() {
        let verdicts = vec![
            verdict(&[("same fact", IssueGrade::Blocker)]),
            verdict(&[("same fact restated", IssueGrade::Minor)]),
        ];
        let round = super::super::verdict::build_analysis_round(STAGE, &verdicts, Vec::new());
        let table = crate::consensus::ItemTable::new(&round.issues);
        let outcome = RepairOutcome::Repaired {
            output: GroupingOutput {
                summary: "One blocker found.".to_string(),
                groups: vec![GroupingGroup {
                    heading: "The blocker".to_string(),
                    contradiction: false,
                    members: vec![GroupingMember {
                        id: 0,
                        collapsed_ids: vec![1],
                    }],
                }],
                ungrouped: Vec::new(),
            },
            references: Vec::new(),
        };

        let comment = super::super::verdict::render_joint_comment(&round, &outcome, &table);

        assert!(
            comment.contains("### Summary\nOne blocker found."),
            "{comment}"
        );
        assert!(comment.contains("**The blocker**"), "{comment}");
        assert!(comment.contains("- [blocker] same fact"), "{comment}");
        assert!(!comment.contains("same fact restated"), "{comment}");
    }

    #[test]
    fn fallback_comment_renders_the_graded_issues_when_synthesis_fails() {
        let verdicts = vec![verdict(&[
            ("major concern", IssueGrade::Major),
            ("minor concern", IssueGrade::Minor),
        ])];
        let round = super::super::verdict::build_analysis_round(STAGE, &verdicts, Vec::new());
        let table = crate::consensus::ItemTable::new(&round.issues);

        let comment =
            super::super::verdict::render_joint_comment(&round, &RepairOutcome::Fallback, &table);

        assert!(comment.contains("**Issues**"), "{comment}");
        assert!(comment.contains("- [major] major concern"), "{comment}");
        assert!(comment.contains("- [minor] minor concern"), "{comment}");
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn analysis_grouping_collapses_same_fact_issues_and_triggers_escalation() {
        crate::util::test::init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = std::sync::Arc::new(crate::util::test::FakeProvider::new().ok(
            r#"{"summary":"One blocker and one minor concern.","groups":[{"heading":"The blocker","members":[{"id":0,"collapsed_ids":[2]}]},{"heading":"A minor concern","members":[{"id":1}]}],"ungrouped":[]}"#,
        ));
        let _provider_guard = crate::util::test::install_fake_provider(fake);
        let ws = crate::workspace::test_ws("/tmp/mahbot-test-analysis-grouping");
        let verdicts = vec![
            verdict(&[
                ("same blocker", IssueGrade::Blocker),
                ("minor nit", IssueGrade::Minor),
            ]),
            verdict(&[("same blocker restated", IssueGrade::Minor)]),
        ];
        let round = super::super::verdict::build_analysis_round(STAGE, &verdicts, Vec::new());
        let table = crate::consensus::ItemTable::new(&round.issues);

        let outcome = super::super::verdict::group_round(
            &round,
            crate::Role::Analyst,
            None,
            &ws,
            "ticket-1",
            "T",
        )
        .await;

        let comment = super::super::verdict::render_joint_comment(&round, &outcome, &table);
        assert!(
            comment.contains("### Summary\nOne blocker and one minor concern."),
            "{comment}"
        );
        assert!(comment.contains("- [blocker] same blocker"), "{comment}");
        assert!(!comment.contains("same blocker restated"), "{comment}");
        assert_eq!(
            escalation_groups(&round, &outcome),
            vec!["The blocker: same blocker".to_string()]
        );
    }

    #[test]
    fn blocker_groups_and_ungrouped_blockers_escalate_whole_groups() {
        let verdicts = vec![
            verdict(&[
                ("missing test", IssueGrade::Blocker),
                ("minor nit", IssueGrade::Minor),
            ]),
            verdict(&[("missing test again", IssueGrade::Blocker)]),
            verdict(&[("ungrouped blocker", IssueGrade::Blocker)]),
        ];
        let round = super::super::verdict::build_analysis_round(STAGE, &verdicts, Vec::new());
        let outcome = RepairOutcome::Repaired {
            output: GroupingOutput {
                summary: "Summary.".to_string(),
                groups: vec![GroupingGroup {
                    heading: "Testing".to_string(),
                    contradiction: false,
                    members: vec![GroupingMember {
                        id: 0,
                        collapsed_ids: vec![2],
                    }],
                }],
                ungrouped: vec![
                    GroupingMember {
                        id: 1,
                        collapsed_ids: Vec::new(),
                    },
                    GroupingMember {
                        id: 3,
                        collapsed_ids: Vec::new(),
                    },
                ],
            },
            references: Vec::new(),
        };

        let entries = escalation_groups(&round, &outcome);

        assert_eq!(
            entries,
            vec![
                "Testing: missing test".to_string(),
                "ungrouped blocker".to_string()
            ]
        );
    }

    #[test]
    fn fallback_escalation_covers_every_blocker() {
        let verdicts = vec![verdict(&[
            ("blocker one", IssueGrade::Blocker),
            ("major one", IssueGrade::Major),
        ])];
        let round = super::super::verdict::build_analysis_round(STAGE, &verdicts, Vec::new());

        let entries = escalation_groups(&round, &RepairOutcome::Fallback);

        assert_eq!(entries, vec!["blocker one".to_string()]);
    }

    #[test]
    fn escalation_report_merges_verdicts() {
        let entries = vec!["blocker one".to_string()];
        let verdicts = vec![BlockerVerificationVerdict {
            verdicts: vec![BlockerVerificationItem {
                index: 0,
                kind: BlockerKind::MainPathBlocker,
                severity: BlockerSeverity::High,
                impact: "blocks the main path".to_string(),
                reasoning: "code confirms it".to_string(),
            }],
        }];
        let mut comment = String::from("Base comment.");

        append_escalation_report(&mut comment, &entries, &verdicts);

        assert!(comment.contains("### Blocker verification"), "{comment}");
        assert!(comment.contains("main-path blocker"), "{comment}");
        assert!(comment.contains("severity: high"), "{comment}");
    }

    #[test]
    fn escalation_report_without_verdicts_keeps_the_base_comment() {
        let entries = vec!["blocker one".to_string()];
        let mut comment = String::from("Base comment.");

        append_escalation_report(&mut comment, &entries, &[]);

        assert!(comment.contains("Base comment."), "{comment}");
        assert!(
            comment.contains("No verifier produced a usable verdict"),
            "{comment}"
        );
    }

    fn blocker_item(index: usize, impact: &str, reasoning: &str) -> BlockerVerificationItem {
        BlockerVerificationItem {
            index,
            kind: BlockerKind::MainPathBlocker,
            severity: BlockerSeverity::High,
            impact: impact.to_string(),
            reasoning: reasoning.to_string(),
        }
    }

    #[test]
    fn blocker_verdict_validation_rejects_incomplete_and_malformed_verdicts() {
        let valid = r#"{"verdicts":[{"index":0,"kind":"main_path_blocker","severity":"high","impact":"i","reasoning":"r"}]}"#;
        assert!(parse_blocker_verdict(valid, Some(1)).is_ok());
        assert!(parse_blocker_verdict(valid, Some(2)).is_err());

        let empty = r#"{"verdicts":[]}"#;
        assert!(parse_blocker_verdict(empty, Some(0)).is_err());

        let duplicate = r#"{"verdicts":[
            {"index":0,"kind":"main_path_blocker","severity":"high","impact":"i","reasoning":"r"},
            {"index":0,"kind":"risk_edge_case","severity":"low","impact":"i","reasoning":"r"}
        ]}"#;
        assert!(parse_blocker_verdict(duplicate, Some(2)).is_err());

        let out_of_range = r#"{"verdicts":[
            {"index":2,"kind":"main_path_blocker","severity":"high","impact":"i","reasoning":"r"}
        ]}"#;
        assert!(parse_blocker_verdict(out_of_range, Some(1)).is_err());

        let blank_impact = r#"{"verdicts":[
            {"index":0,"kind":"main_path_blocker","severity":"high","impact":" ","reasoning":"r"}
        ]}"#;
        assert!(parse_blocker_verdict(blank_impact, Some(1)).is_err());

        let blank_reasoning = r#"{"verdicts":[
            {"index":0,"kind":"main_path_blocker","severity":"high","impact":"i","reasoning":""}
        ]}"#;
        assert!(parse_blocker_verdict(blank_reasoning, Some(1)).is_err());

        let verdict = BlockerVerificationVerdict {
            verdicts: vec![blocker_item(0, "i", "r")],
        };
        assert!(validate_blocker_verification(&verdict, Some(1)).is_ok());
    }

    #[test]
    fn blocked_verifier_prompt_bakes_the_numbered_list() {
        let task = blocker_verification_task(&["first".to_string(), "second".to_string()]);
        assert!(
            task.contains("Blocker list:\n0. first\n1. second"),
            "{task}"
        );
        assert!(!task.contains("{{"));
    }
}
