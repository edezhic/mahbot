//! InDevelopment phase helpers — the engineer slot's prompt and its summary comment.

use std::fmt::Write as _;

use crate::EngineerSummary;
use crate::pipeline::board::Ticket;
use crate::prompt::{load_prompt, substitute};

use super::SlotSpec;

/// The engineer slot: on a first pass the shipped implement prompt (or the custom role's own
/// instruction), on a return round the return-round prompt with the feedback left since the
/// engineer's last pass. The summary is extracted from the answer after the round by the row's
/// schema, never asked for in the working prompt.
pub(crate) fn slot(role: String, custom: bool, ticket: &Ticket) -> SlotSpec {
    let task = match returning_stage(ticket) {
        Some(stage) => substitute(
            &load_prompt("implement_return.md"),
            &[
                ("{{stage}}", stage),
                ("{{feedback}}", &return_feedback(ticket)),
            ],
        ),
        None => load_prompt(if custom {
            "implement_custom_role.md"
        } else {
            "implement.md"
        }),
    };
    SlotSpec {
        role,
        task,
        cohort: "engineer".to_string(),
    }
}

/// The stage a bounced ticket came back from: a ticket with a bounce count whose last transition
/// brought it back from verification or sanitation. Decided from ticket state, not from whether
/// any comment exists.
fn returning_stage(ticket: &Ticket) -> Option<&'static str> {
    if ticket.bounce_count <= 0 {
        return None;
    }
    match ticket.last_transition_actor.to_ascii_lowercase().as_str() {
        "verification" => Some("verification"),
        "sanitation" => Some("sanitation"),
        _ => None,
    }
}

/// The comments added after the engineer's last comment, attributed by author/stage, or the
/// fallback line when none were left.
fn return_feedback(ticket: &Ticket) -> String {
    let start = ticket
        .comments
        .iter()
        .rposition(|comment| comment.role == crate::Role::Engineer.as_str())
        .map_or(0, |index| index + 1);
    let items: Vec<String> = ticket.comments[start..]
        .iter()
        .filter(|comment| !comment.content.trim().is_empty())
        .map(|comment| format!("[{}]\n{}", comment.author_label(), comment.content.trim()))
        .collect();
    if items.is_empty() {
        load_prompt("pipeline/return_no_feedback.md")
            .trim()
            .to_owned()
    } else {
        items.join("\n\n")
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::board::{TicketComment, TicketPhase};
    use crate::util::test::TicketFixture;

    fn comment(role: &str, content: &str) -> TicketComment {
        TicketComment {
            role: role.to_string(),
            role_name: None,
            content: content.to_string(),
            created_at: String::new(),
        }
    }

    #[test]
    fn first_pass_keeps_the_implement_prompt_even_with_earlier_comments() {
        let ticket = TicketFixture::new("t1", TicketPhase::InDevelopment)
            .comments(vec![
                comment("manager", "do X"),
                comment("user:admin", "also Y"),
            ])
            .build();
        let slot = slot("engineer".into(), false, &ticket);
        assert_eq!(slot.task, load_prompt("implement.md"));
    }

    #[test]
    fn bounce_with_feedback_uses_the_return_prompt_with_attributed_new_comments() {
        let ticket = TicketFixture::new("t1", TicketPhase::InDevelopment)
            .bounce_count(1)
            .last_transition_actor("verification")
            .comments(vec![
                comment("engineer", "changed A"),
                comment("Verification", "fix the test"),
                comment("manager", "also rename it"),
                comment("user:admin", "and document it"),
            ])
            .build();
        let slot = slot("engineer".into(), false, &ticket);
        assert!(
            slot.task.contains("This is a return round"),
            "{}",
            slot.task
        );
        assert!(
            slot.task.contains("came back from verification"),
            "{}",
            slot.task
        );
        assert!(
            slot.task.contains("[verification]\nfix the test"),
            "{}",
            slot.task
        );
        assert!(
            slot.task.contains("[manager]\nalso rename it"),
            "{}",
            slot.task
        );
        assert!(
            slot.task.contains("[user]\nand document it"),
            "{}",
            slot.task
        );
        assert!(
            !slot.task.contains("changed A"),
            "the engineer's own comment is not feedback: {}",
            slot.task
        );
    }

    #[test]
    fn bounce_without_new_comments_uses_the_return_prompt_with_the_fallback_line() {
        let ticket = TicketFixture::new("t1", TicketPhase::InDevelopment)
            .bounce_count(2)
            .last_transition_actor("sanitation")
            .comments(vec![comment("engineer", "changed A")])
            .build();
        let slot = slot("engineer".into(), false, &ticket);
        assert!(
            slot.task.contains("came back from sanitation"),
            "{}",
            slot.task
        );
        assert!(
            slot.task
                .contains(load_prompt("pipeline/return_no_feedback.md").trim()),
            "{}",
            slot.task
        );
    }

    #[test]
    fn custom_role_return_round_also_gets_the_tool_agnostic_return_prompt() {
        let ticket = TicketFixture::new("t1", TicketPhase::InDevelopment)
            .bounce_count(1)
            .last_transition_actor("verification")
            .build();
        let slot = slot("custom-eng".into(), true, &ticket);
        assert!(
            slot.task.contains("This is a return round"),
            "{}",
            slot.task
        );
        assert!(!slot.task.contains("agents"), "{}", slot.task);
    }
}
