//! Analysis phase helpers — the analyst slots' prompts and the consolidated analysis comment.

use std::fmt::Write as _;

use crate::pipeline::board::Ticket;
use crate::prompt::{deal_sections, load_prompt, load_prompt_sections};
use crate::{AnalysisVerdict, Role};

use super::SlotSpec;

/// The comment role the consolidated analysis is recorded under.
pub(crate) const STAGE: &str = "Analysis";

const ANALYST_COUNT: usize = 2;

/// The analyst slots: each gets the ticket's analysis base prompt, its strided share of the
/// analysis angles, and the verdict-extraction instruction.
pub(crate) fn slots(ticket: &Ticket) -> Vec<SlotSpec> {
    let base = super::analyst_task_prompt(ticket);
    let angles = load_prompt_sections("analyze/angles.md");
    let extraction = load_prompt("extraction/analyst.md");
    (0..ANALYST_COUNT)
        .map(|k| {
            let dealt = deal_sections(&angles, ANALYST_COUNT, k);
            SlotSpec {
                role: Role::Analyst.as_str().to_string(),
                task: format!("{base}\n\n{dealt}\n\n{extraction}"),
                cohort: "analyst".to_string(),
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

/// The consolidated analysis comment: every graded concern as one bullet, empty when the analysts
/// raised none.
pub(crate) fn comment(verdicts: &[AnalysisVerdict]) -> String {
    let mut out = String::new();
    for verdict in verdicts {
        for issue in &verdict.issues_detected {
            let _ = writeln!(out, "- [{}] {}", issue.grade.as_str(), issue.text);
        }
    }
    out.trim_end().to_string()
}
