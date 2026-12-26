//! InDevelopment phase helpers — the engineer slot's prompt and its summary comment.

use std::fmt::Write as _;

use crate::EngineerSummary;
use crate::prompt::load_prompt;

use super::SlotSpec;

/// The engineer slot: the shipped implement prompt, or the custom role's own instruction when the
/// slot is staffed by a custom role. The summary is extracted from the answer after the round by
/// the row's schema, never asked for in the working prompt.
pub(crate) fn slot(role: String, custom: bool) -> SlotSpec {
    let base = load_prompt(if custom {
        "implement_custom_role.md"
    } else {
        "implement.md"
    });
    SlotSpec {
        role,
        task: base,
        cohort: "engineer".to_string(),
    }
}

/// The `extract` schema an engineer slot row carries: the answer is transformed into an
/// [`EngineerSummary`] after the round. The row is fail-open, so a summary that cannot be read
/// leaves the raw answer as the comment.
#[must_use]
pub(crate) fn schema() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "properties": {
            "items": { "type": "array", "items": { "type": "string" } },
            "reported": { "type": "array", "items": { "type": "string" } },
            "summary": { "type": "string" }
        },
        "required": ["items"],
        "additionalProperties": false
    })
}

/// The engineer's ticket comment: the structured summary when it parses, the raw answer otherwise
/// (fail-open — a summary the extractor cannot read must not fail the stage).
pub(crate) fn comment_text(answer: &str) -> String {
    let Ok(summary) = crate::util::json::parse_fenced_json::<EngineerSummary>(answer) else {
        return answer.to_string();
    };
    render_summary(&summary, answer)
}

fn render_summary(summary: &EngineerSummary, raw: &str) -> String {
    let items: Vec<String> = summary
        .items
        .iter()
        .map(|item| item.trim())
        .filter(|item| !item.is_empty())
        .map(|item| format!("- {}", item.replace('\n', " ")))
        .collect();
    let reported: Vec<String> = summary
        .reported
        .iter()
        .map(|entry| entry.trim())
        .filter(|entry| !entry.is_empty())
        .map(|entry| format!("- {}", entry.replace('\n', " ")))
        .collect();
    let synopsis = summary.summary.as_deref().unwrap_or("").trim();

    let mut parts: Vec<String> = Vec::new();
    if !items.is_empty() {
        parts.push(items.join("\n"));
    }
    if !reported.is_empty() {
        parts.push(reported.join("\n"));
    }
    if !synopsis.is_empty() {
        parts.push(synopsis.to_string());
    }
    if parts.is_empty() {
        return raw.to_string();
    }
    let mut out = String::new();
    for part in parts {
        if !out.is_empty() {
            let _ = write!(out, "\n\n");
        }
        out.push_str(&part);
    }
    out
}
