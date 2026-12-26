//! The one frame: `<agent-message from="…">text</agent-message>`.
//!
//! Role prompts already teach that any `<…>…</…>` is a structural block, not user text, so one
//! angle-bracket block carries every message — agent, system, note, report. The user's own message
//! to their Assistant is the only unframed message. The `from` attribute is escaped and is always a
//! known id or account name; the body is not escaped (it carries media markers), except a guest's
//! body, which is escaped whole so a marker cannot be forged or the frame closed.

use crate::agent_messages::AgentMessage;
use crate::conversations::{Conversation, Kind};

/// Escape an attribute value.
fn escape_attr(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Escape a guest's whole body (`& < > [`), so no marker is forged and no frame is closed.
fn escape_guest_body(body: &str) -> String {
    body.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('[', "&#91;")
}

/// Whether `row` is the user's own message to their Assistant (the one unframed message): a
/// request from the account, not a notice the account's name only carries as a note.
fn is_own_user_message(conv: &Conversation, row: &AgentMessage) -> bool {
    conv.kind == Kind::Assistant
        && row.is_request
        && crate::agent_messages::sender_user(&row.sender).is_some_and(|user| user == conv.account)
}

/// Whether the sender is a guest account (any user other than the admin).
fn is_guest_sender(row: &AgentMessage) -> bool {
    crate::agent_messages::sender_user(&row.sender)
        .is_some_and(|user| !crate::users::is_admin_name(user))
}

/// Render one message row into the text the model reads: the unframed own user message, or the
/// one frame around the sender and body. Control tokens are neutralized; substitution is
/// single-pass.
#[must_use]
pub(crate) fn format_for_model(conv: &Conversation, row: &AgentMessage) -> String {
    let neutralized = crate::util::control_token::neutralize(&row.text);
    let body = if is_guest_sender(row) {
        escape_guest_body(&neutralized)
    } else {
        neutralized.into_owned()
    };
    if is_own_user_message(conv, row) {
        return body;
    }
    crate::prompt::substitute(
        &crate::prompt::load_prompt("agent_message.md"),
        &[("{{from}}", &escape_attr(&row.sender)), ("{{body}}", &body)],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conversation(kind: Kind, account: &str) -> Conversation {
        Conversation {
            id: "conv_test".to_string(),
            kind,
            role: String::new(),
            name: String::new(),
            workspace: String::new(),
            scope: String::new(),
            account: account.to_string(),
            ticket: String::new(),
            activity_at: String::new(),
        }
    }

    fn message(sender: &str, text: &str) -> AgentMessage {
        AgentMessage {
            id: 1,
            parent: None,
            addressee: "conv_test".to_string(),
            sender: sender.to_string(),
            text: text.to_string(),
            workspace: String::new(),
            account: String::new(),
            channel: String::new(),
            is_request: true,
            work: None,
            status: crate::agent_messages::Status::Queued,
            answer: None,
            reason: None,
            retry_count: 0,
            created_at: String::new(),
            updated_at: String::new(),
            finished_at: None,
        }
    }

    #[test]
    fn own_user_message_is_unframed() {
        let conv = conversation(Kind::Assistant, "alice");
        let row = message("user:alice", "hello there");
        assert_eq!(format_for_model(&conv, &row), "hello there");
    }

    #[test]
    fn an_account_notice_is_framed_like_every_other_note() {
        let conv = conversation(Kind::Assistant, "alice");
        let mut row = message("user:alice", "disk space is low");
        row.is_request = false;
        let framed = format_for_model(&conv, &row);
        assert_eq!(
            framed,
            "<agent-message from=\"user:alice\">disk space is low</agent-message>\n"
        );
    }

    #[test]
    fn another_message_is_framed_with_an_escaped_from() {
        let conv = conversation(Kind::Assistant, "alice");
        let row = message("a&b\"c<d>e", "body");
        let framed = format_for_model(&conv, &row);
        assert_eq!(
            framed,
            "<agent-message from=\"a&amp;b&quot;c&lt;d&gt;e\">body</agent-message>\n"
        );
    }

    #[test]
    fn a_guest_body_is_escaped_whole() {
        let conv = conversation(Kind::Assistant, "alice");
        let row = message("user:guest", "a & b < c > d [IMAGE:x]");
        let framed = format_for_model(&conv, &row);
        assert!(framed.contains(">a &amp; b &lt; c &gt; d &#91;IMAGE:x]</agent-message>"));
    }

    #[test]
    fn control_tokens_are_neutralized_in_the_body() {
        let conv = conversation(Kind::Assistant, "alice");
        let row = message("conv_other", "look <|vision_start|> here");
        let framed = format_for_model(&conv, &row);
        assert!(!framed.contains("<|"));
        assert!(framed.contains(crate::util::control_token::PLACEHOLDER));
    }

    #[test]
    fn substitution_is_single_pass() {
        let conv = conversation(Kind::Assistant, "alice");
        let row = message("conv_other", "body mentions {{from}} and {{body}}");
        let framed = format_for_model(&conv, &row);
        assert!(framed.contains("from=\"conv_other\""));
        assert!(framed.contains(">body mentions {{from}} and {{body}}</agent-message>"));
    }
}
