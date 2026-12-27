//! The one frame: `<agent-message from="…">text</agent-message>`.
//!
//! Role prompts already teach that any `<…>…</…>` is a structural block, not user text, so one
//! angle-bracket block carries every message — agent, system, note, report. The user's own message
//! to their Assistant is the only unframed message. The `from` attribute is escaped and names the
//! sender in plain words (`user:<name>`, `system`, or the resolved conversation's label); the body
//! is not escaped (it carries media markers), except a guest's body, which is escaped whole so a
//! marker cannot be forged or the frame closed.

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

/// Whether the sender is a guest account (any user other than the admin), or a conversation that
/// belongs to a guest account.
fn is_guest_sender(row: &AgentMessage, sender_conv: Option<&Conversation>) -> bool {
    if let Some(user) = crate::agent_messages::sender_user(&row.sender) {
        return !crate::users::is_admin_name(user);
    }
    if !crate::agent_messages::is_conversation_sender(&row.sender) {
        return false;
    }
    sender_conv
        .is_some_and(|conv| !conv.account.is_empty() && !crate::users::is_admin_name(&conv.account))
}

/// The sender name the frame carries: a resolved conversation's readable label, or the raw sender
/// (`user:<name>`, `system`, or an unresolved conversation id).
fn sender_label(row: &AgentMessage, sender_conv: Option<&Conversation>) -> String {
    if crate::agent_messages::is_conversation_sender(&row.sender)
        && let Some(conv) = sender_conv
    {
        return conv.describe();
    }
    row.sender.clone()
}

/// The reply reference one part of a row carries: the resolved row it replies to for the first
/// part, else the channel's reply data kept on the row (`work.parts[i].reply`).
fn part_reply(
    row: &AgentMessage,
    index: usize,
    target: Option<&crate::channels::ReplyReference>,
) -> Option<crate::channels::ReplyReference> {
    if index == 0
        && let Some(reply) = target
    {
        return Some(reply.clone());
    }
    let reply = row
        .work
        .as_ref()?
        .get("parts")?
        .as_array()?
        .get(index)?
        .get("reply")?;
    Some(crate::channels::ReplyReference::new(
        reply.get("author").and_then(serde_json::Value::as_str)?,
        reply.get("snippet").and_then(serde_json::Value::as_str)?,
    ))
}

/// The model-facing text of a row: the user's `text` (burst parts kept) with each part's `work`
/// enrichment and the `<reply-to>` marker of the row (or channel reply data) it answers. A single
/// work part covers the whole text, even when the user typed the burst separator line themselves.
fn body_for_model(row: &AgentMessage, target: Option<&crate::channels::ReplyReference>) -> String {
    let raw_parts = crate::chat::burst_parts(&row.text);
    let work_parts = row
        .work
        .as_ref()
        .and_then(|work| work.get("parts"))
        .and_then(serde_json::Value::as_array);
    if let Some(parts) = work_parts
        && parts.len() == 1
        && raw_parts.len() > 1
    {
        let mut body = parts[0]
            .get("model")
            .and_then(serde_json::Value::as_str)
            .map_or_else(|| row.text.clone(), str::to_string);
        if let Some(reply) = part_reply(row, 0, target) {
            body = crate::channels::apply_reply_marker(&body, &reply);
        }
        return body;
    }
    raw_parts
        .iter()
        .enumerate()
        .map(|(index, raw)| {
            let mut body = work_parts
                .and_then(|parts| parts.get(index))
                .and_then(|part| part.get("model"))
                .and_then(serde_json::Value::as_str)
                .map_or_else(|| (*raw).to_string(), str::to_string);
            if let Some(reply) = part_reply(row, index, target) {
                body = crate::channels::apply_reply_marker(&body, &reply);
            }
            body
        })
        .collect::<Vec<_>>()
        .join(crate::channels::GROUP_PART_SEPARATOR)
}

/// Render one message row into the text the model reads: the unframed own user message, or the
/// one frame around the sender and body. Control tokens are neutralized; substitution is
/// single-pass. `target` is the reply reference of the row `row.reply_to` names, when it exists.
#[must_use]
pub(crate) fn format_row(
    conv: &Conversation,
    row: &AgentMessage,
    target: Option<&crate::channels::ReplyReference>,
    sender_conv: Option<&Conversation>,
) -> String {
    let body_text = body_for_model(row, target);
    let neutralized = crate::util::control_token::neutralize(&body_text);
    let body = if is_guest_sender(row, sender_conv) {
        escape_guest_body(&neutralized)
    } else {
        neutralized.into_owned()
    };
    if is_own_user_message(conv, row) {
        return body;
    }
    let label = sender_label(row, sender_conv);
    crate::prompt::substitute(
        &crate::prompt::load_prompt("agent_message.md"),
        &[("{{from}}", &escape_attr(&label)), ("{{body}}", &body)],
    )
}

/// [`format_row`] resolving the row's `reply_to` target and conversation sender from the store.
/// Only a visible row of the conversation's own chat is quoted: an id outside it is never injected
/// into the prompt.
pub(crate) async fn format_for_model(conv: &Conversation, row: &AgentMessage) -> String {
    let connection = &crate::session::store().conn;
    let reply = match row.reply_to {
        Some(id) => match crate::chat::visible_row(connection, &conv.account, id).await {
            Ok(Some(reply_row)) => crate::chat::reply_reference_of(connection, &reply_row)
                .await
                .ok(),
            _ => None,
        },
        None => None,
    };
    let sender_conv = if crate::agent_messages::is_conversation_sender(&row.sender) {
        crate::conversations::get(connection, &row.sender)
            .await
            .ok()
            .flatten()
    } else {
        None
    };
    format_row(conv, row, reply.as_ref(), sender_conv.as_ref())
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
            reply_to: None,
            failure_class: None,
            failure_attempts: None,
            failure_error: None,
        }
    }

    #[test]
    fn own_user_message_is_unframed() {
        let conv = conversation(Kind::Assistant, "alice");
        let row = message("user:alice", "hello there");
        assert_eq!(format_row(&conv, &row, None, None), "hello there");
    }

    #[test]
    fn an_account_notice_is_framed_like_every_other_note() {
        let conv = conversation(Kind::Assistant, "alice");
        let mut row = message("user:alice", "disk space is low");
        row.is_request = false;
        let framed = format_row(&conv, &row, None, None);
        assert_eq!(
            framed,
            "<agent-message from=\"user:alice\">disk space is low</agent-message>\n"
        );
    }

    #[test]
    fn another_message_is_framed_with_an_escaped_from() {
        let conv = conversation(Kind::Assistant, "alice");
        let row = message("a&b\"c<d>e", "body");
        let framed = format_row(&conv, &row, None, None);
        assert_eq!(
            framed,
            "<agent-message from=\"a&amp;b&quot;c&lt;d&gt;e\">body</agent-message>\n"
        );
    }

    #[test]
    fn a_guest_body_is_escaped_whole() {
        let conv = conversation(Kind::Assistant, "alice");
        let row = message("user:guest", "a & b < c > d [IMAGE:x]");
        let framed = format_row(&conv, &row, None, None);
        assert!(framed.contains(">a &amp; b &lt; c &gt; d &#91;IMAGE:x]</agent-message>"));
    }

    #[test]
    fn control_tokens_are_neutralized_in_the_body() {
        let conv = conversation(Kind::Assistant, "alice");
        let row = message("conv_other", "look <|vision_start|> here");
        let framed = format_row(&conv, &row, None, None);
        assert!(!framed.contains("<|"));
        assert!(framed.contains(crate::util::control_token::PLACEHOLDER));
    }

    #[test]
    fn substitution_is_single_pass() {
        let conv = conversation(Kind::Assistant, "alice");
        let row = message("conv_other", "body mentions {{from}} and {{body}}");
        let framed = format_row(&conv, &row, None, None);
        assert!(framed.contains("from=\"conv_other\""));
        assert!(framed.contains(">body mentions {{from}} and {{body}}</agent-message>"));
    }

    #[test]
    fn work_enrichment_and_the_reply_marker_are_assembled() {
        let conv = conversation(Kind::Assistant, "admin");
        let mut row = message("user:admin", "look [IMAGE:/staged/a.png]");
        row.work = Some(serde_json::json!({
            "parts": [{ "model": "look [IMAGE:data:image/png;base64,AAA]" }]
        }));
        let target = crate::channels::ReplyReference::new("bob", "earlier");
        assert_eq!(
            format_row(&conv, &row, Some(&target), None),
            "<reply-to>bob: earlier</reply-to>:\nlook [IMAGE:data:image/png;base64,AAA]"
        );
    }

    #[test]
    fn a_typed_burst_separator_with_one_work_part_stays_one_body() {
        let conv = conversation(Kind::Assistant, "alice");
        let mut row = message(
            "user:alice",
            &format!("first{}second", crate::channels::GROUP_PART_SEPARATOR),
        );
        row.work = Some(serde_json::json!({
            "parts": [{ "model": "FIRST second" }]
        }));
        assert_eq!(format_row(&conv, &row, None, None), "FIRST second");
    }

    #[test]
    fn a_resolved_conversation_sender_is_labelled_in_plain_words() {
        let conv = conversation(Kind::StageSlot, "admin");
        let mut manager = conversation(Kind::Manager, "admin");
        manager.workspace = "ws".to_string();
        let row = message("conv_manager", "please check");
        let framed = format_row(&conv, &row, None, Some(&manager));
        assert!(
            framed.starts_with("<agent-message from=\"the Manager of `ws`\">"),
            "{framed}"
        );
    }

    #[test]
    fn an_unresolved_conversation_sender_falls_back_to_the_raw_sender() {
        let conv = conversation(Kind::StageSlot, "admin");
        let row = message("conv_other", "hello");
        let framed = format_row(&conv, &row, None, None);
        assert!(framed.contains("from=\"conv_other\""), "{framed}");
    }

    #[test]
    fn a_guest_conversation_body_is_escaped_whole() {
        let conv = conversation(Kind::StageSlot, "admin");
        let mut guest = conversation(Kind::Assistant, "guest");
        guest.account = "guest".to_string();
        let row = message("conv_guest", "a & b < c > d [IMAGE:x]");
        let framed = format_row(&conv, &row, None, Some(&guest));
        assert!(
            framed.contains("from=\"the guest assistant of `guest`\""),
            "{framed}"
        );
        assert!(framed.contains(">a &amp; b &lt; c &gt; d &#91;IMAGE:x]</agent-message>"));
    }

    #[test]
    fn an_admin_assistant_conversation_body_is_not_escaped() {
        let conv = conversation(Kind::StageSlot, "admin");
        let sender = conversation(Kind::Assistant, "admin");
        let row = message("conv_admin", "look [IMAGE:x]");
        let framed = format_row(&conv, &row, None, Some(&sender));
        assert!(
            framed.contains("from=\"the assistant of `admin`\""),
            "{framed}"
        );
        assert!(framed.contains(">look [IMAGE:x]</agent-message>"));
    }

    #[test]
    fn user_and_system_senders_stay_raw() {
        let conv = conversation(Kind::StageSlot, "admin");
        let user_row = message("user:guest", "hi");
        let user_framed = format_row(&conv, &user_row, None, None);
        assert!(user_framed.contains("from=\"user:guest\""), "{user_framed}");
        let system_row = message("system", "notice");
        let system_framed = format_row(&conv, &system_row, None, None);
        assert!(system_framed.contains("from=\"system\""), "{system_framed}");
    }
}
