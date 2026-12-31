//! The one frame: `<agent-message from="…">text</agent-message>`.
//!
//! Role prompts already teach that any `<…>…</…>` is a structural block, not user text, so one
//! angle-bracket block carries every message — agent, system, note, report. The user's own message
//! to their Assistant is the only unframed message. The `from` attribute is escaped and names the
//! sender in plain words (`user:<name>`, `system`, or the resolved conversation's label).
//!
//! The body carries provenance segments: untrusted user/external text and trusted product text
//! (markers such as `[IMAGE:…]`/`[FILE:…]`, annotations, product grammar such as `<reply-to>`,
//! and text a producer already escaped). The admin reads them plain; a guest gets untrusted text
//! escaped whole (`& < > [`) and trusted text untouched. A legacy string `model` parses as
//! untrusted whole body, and an absent, unparseable or empty `model` falls back to the raw text as
//! untrusted.

use crate::agent_messages::{AgentMessage, SenderKind};
use crate::conversations::{Conversation, Kind};
use crate::peers::PeerFrameInfo;
use crate::util::ModelText;
use crate::util::model_text::Trust;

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
fn is_own_user_message(conv: &Conversation, row: &AgentMessage, kind: SenderKind<'_>) -> bool {
    conv.kind == Kind::Assistant
        && row.is_request
        && matches!(kind, SenderKind::User(user) if user == conv.account)
}

/// Whether the sender is a guest account (any user other than the admin), or a conversation that
/// belongs to a guest account.
fn is_guest_sender(kind: SenderKind<'_>, conversation: Option<&Conversation>) -> bool {
    match kind {
        SenderKind::User(user) => !crate::users::is_admin_name(user),
        SenderKind::Conversation => conversation.is_some_and(|conv| {
            !conv.account.is_empty() && !crate::users::is_admin_name(&conv.account)
        }),
        SenderKind::Peer(_) | SenderKind::System => false,
    }
}

/// The sender name the frame carries: a resolved conversation's readable label, or the raw sender
/// (`user:<name>`, `system`, a peer, or an unresolved conversation id).
fn sender_label(
    row: &AgentMessage,
    kind: SenderKind<'_>,
    conversation: Option<&Conversation>,
) -> String {
    match kind {
        SenderKind::Conversation => {
            conversation.map_or_else(|| row.sender.clone(), Conversation::describe)
        }
        _ => row.sender.clone(),
    }
}

/// The sender a row resolves to: its classification, the conversation record when the id
/// resolved, and the peer's name and description when it is a peer.
#[derive(Clone, Copy)]
struct ResolvedSender<'a> {
    kind: SenderKind<'a>,
    conversation: Option<&'a Conversation>,
    peer: Option<&'a PeerFrameInfo>,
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

/// One work part's model text: its `model` segments, or the raw text as untrusted when absent or
/// unparseable (including an empty legacy string or a segment array with no valid entry). A legacy
/// string `model` parses as untrusted whole body (old whole-escape behavior).
fn part_model(part: Option<&serde_json::Value>, raw: &str) -> ModelText {
    part.and_then(|part| part.get("model"))
        .and_then(ModelText::from_json)
        .unwrap_or_else(|| ModelText::untrusted(raw))
}

/// Prepend the row's reply marker, when it answers one.
fn prepend_reply(body: ModelText, reply: Option<crate::channels::ReplyReference>) -> ModelText {
    match reply {
        Some(reply) => {
            let mut marked = crate::channels::reply_marker(&reply);
            marked.push(body);
            marked
        }
        None => body,
    }
}

/// The model-facing text of a row: the user's `text` (burst parts kept) with each part's `work`
/// enrichment and the `<reply-to>` marker of the row (or channel reply data) it answers. A single
/// work part covers the whole text, even when the user typed the burst separator line themselves.
fn body_for_model(
    row: &AgentMessage,
    target: Option<&crate::channels::ReplyReference>,
) -> ModelText {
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
        let body = part_model(parts.first(), &row.text);
        return prepend_reply(body, part_reply(row, 0, target));
    }
    let mut body = ModelText::default();
    for (index, raw) in raw_parts.iter().enumerate() {
        if index > 0 {
            body.push_trusted(crate::channels::GROUP_PART_SEPARATOR);
        }
        let part_body = part_model(work_parts.and_then(|parts| parts.get(index)), raw);
        body.push(prepend_reply(part_body, part_reply(row, index, target)));
    }
    body
}

/// Render one message row into the text the model reads with the sender already resolved: the
/// unframed own user message, or the one frame around the sender and body. A guest's or external
/// peer's untrusted segments are escaped whole and trusted product text is untouched; control
/// tokens are neutralized once on the assembled body, so a token split across segments cannot
/// reassemble; substitution is single-pass.
fn render_row(
    conv: &Conversation,
    row: &AgentMessage,
    sender: ResolvedSender<'_>,
    body: &ModelText,
) -> String {
    let untrusted = is_guest_sender(sender.kind, sender.conversation) || sender.peer.is_some();
    let escaped: String = body
        .segments()
        .iter()
        .map(|segment| {
            if untrusted && segment.trust == Trust::Untrusted {
                escape_guest_body(&segment.text)
            } else {
                segment.text.clone()
            }
        })
        .collect();
    let rendered = crate::util::control_token::neutralize(&escaped).into_owned();
    if is_own_user_message(conv, row, sender.kind) {
        return rendered;
    }
    let label = sender_label(row, sender.kind, sender.conversation);
    let escaped_from = escape_attr(&label);
    if let Some(info) = sender.peer {
        return crate::prompt::substitute(
            &crate::prompt::load_prompt("agent_message_external.md"),
            &[
                ("{{from}}", &escaped_from),
                ("{{name}}", &escape_attr(&info.name)),
                ("{{description}}", &escape_attr(&info.description)),
                ("{{body}}", &rendered),
            ],
        );
    }
    crate::prompt::substitute(
        &crate::prompt::load_prompt("agent_message.md"),
        &[("{{from}}", &escaped_from), ("{{body}}", &rendered)],
    )
}

/// [`render_row`] resolving the row's `reply_to` target, conversation sender and peer frame info
/// from the store. Only a visible row of the conversation's own chat is quoted: an id outside it
/// is never injected into the prompt.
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
    let kind = crate::agent_messages::sender_kind(&row.sender);
    let conversation = match kind {
        SenderKind::Conversation => crate::conversations::get(connection, &row.sender)
            .await
            .ok()
            .flatten(),
        SenderKind::User(_) | SenderKind::Peer(_) | SenderKind::System => None,
    };
    let peer = match kind {
        SenderKind::Peer(fingerprint) => {
            Some(crate::peers::sender_frame_info(connection, fingerprint).await)
        }
        _ => None,
    };
    let sender = ResolvedSender {
        kind,
        conversation: conversation.as_ref(),
        peer: peer.as_ref(),
    };
    let body = body_for_model(row, reply.as_ref());
    render_row(conv, row, sender, &body)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn format_row(
        conv: &Conversation,
        row: &AgentMessage,
        target: Option<&crate::channels::ReplyReference>,
        sender_conv: Option<&Conversation>,
        peer: Option<&PeerFrameInfo>,
    ) -> String {
        let kind = crate::agent_messages::sender_kind(&row.sender);
        let conversation = matches!(kind, SenderKind::Conversation)
            .then_some(sender_conv)
            .flatten();
        let peer = matches!(kind, SenderKind::Peer(_))
            .then_some(peer)
            .flatten();
        let sender = ResolvedSender {
            kind,
            conversation,
            peer,
        };
        let body = body_for_model(row, target);
        render_row(conv, row, sender, &body)
    }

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
            resumed: false,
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
        assert_eq!(format_row(&conv, &row, None, None, None), "hello there");
    }

    #[test]
    fn an_account_notice_is_framed_like_every_other_note() {
        let conv = conversation(Kind::Assistant, "alice");
        let mut row = message("user:alice", "disk space is low");
        row.is_request = false;
        let framed = format_row(&conv, &row, None, None, None);
        assert_eq!(
            framed,
            "<agent-message from=\"user:alice\">disk space is low</agent-message>\n"
        );
    }

    #[test]
    fn another_message_is_framed_with_an_escaped_from() {
        let conv = conversation(Kind::Assistant, "alice");
        let row = message("a&b\"c<d>e", "body");
        let framed = format_row(&conv, &row, None, None, None);
        assert_eq!(
            framed,
            "<agent-message from=\"a&amp;b&quot;c&lt;d&gt;e\">body</agent-message>\n"
        );
    }

    #[test]
    fn a_guest_body_is_escaped_whole() {
        let conv = conversation(Kind::Assistant, "alice");
        let row = message("user:guest", "a & b < c > d [IMAGE:x]");
        let framed = format_row(&conv, &row, None, None, None);
        assert!(framed.contains(">a &amp; b &lt; c &gt; d &#91;IMAGE:x]</agent-message>"));
    }

    #[test]
    fn a_peer_message_is_framed_as_external_with_its_name_and_description() {
        let conv = conversation(Kind::Assistant, "admin");
        let fingerprint = "ab".repeat(32);
        let row = message(&crate::agent_messages::peer_sender(&fingerprint), "hello");
        let peer = PeerFrameInfo {
            name: "Alice".to_string(),
            description: "Ask about invoices".to_string(),
        };
        let framed = format_row(&conv, &row, None, None, Some(&peer));
        assert!(
            framed.starts_with(&format!(
                "<agent-message from=\"peer:{fingerprint}\" source=\"external\">"
            )),
            "{framed}"
        );
        assert!(framed.contains("Alice"), "{framed}");
        assert!(framed.contains("Ask about invoices"), "{framed}");
        assert!(framed.contains("hello\n</agent-message>"), "{framed}");
    }

    #[test]
    fn a_peer_without_a_record_falls_back_to_the_shared_unnamed_display() {
        let conv = conversation(Kind::Assistant, "admin");
        let fingerprint = "ab".repeat(32);
        let row = message(&crate::agent_messages::peer_sender(&fingerprint), "hello");
        let peer = PeerFrameInfo::missing(&fingerprint);
        let framed = format_row(&conv, &row, None, None, Some(&peer));
        assert!(framed.contains(&fingerprint[..12]), "{framed}");
        assert!(
            framed.contains(crate::peers::store::NO_DESCRIPTION),
            "{framed}"
        );
    }

    #[test]
    fn a_peer_body_is_escaped_like_a_guest() {
        let conv = conversation(Kind::Assistant, "admin");
        let fingerprint = "ab".repeat(32);
        let row = message(
            &crate::agent_messages::peer_sender(&fingerprint),
            "a & b < c > d [IMAGE:x]",
        );
        let peer = PeerFrameInfo::missing(&fingerprint);
        let framed = format_row(&conv, &row, None, None, Some(&peer));
        assert!(
            framed.contains("a &amp; b &lt; c &gt; d &#91;IMAGE:x]\n</agent-message>"),
            "{framed}"
        );
    }

    #[test]
    fn peer_name_and_description_cannot_break_the_external_frame() {
        let conv = conversation(Kind::Assistant, "admin");
        let row = message(&crate::agent_messages::peer_sender(&"ab".repeat(32)), "hi");
        let peer = PeerFrameInfo {
            name: "A <B> & \"C\"".to_string(),
            description: "x & <y> \"z\"".to_string(),
        };
        let framed = format_row(&conv, &row, None, None, Some(&peer));
        assert!(
            framed.contains("A &lt;B&gt; &amp; &quot;C&quot;"),
            "{framed}"
        );
        assert!(
            framed.contains("x &amp; &lt;y&gt; &quot;z&quot;"),
            "{framed}"
        );
        assert!(!framed.contains("A <B>"), "{framed}");
    }

    #[test]
    fn control_tokens_are_neutralized_in_the_body() {
        let conv = conversation(Kind::Assistant, "alice");
        let row = message("conv_other", "look <|vision_start|> here");
        let framed = format_row(&conv, &row, None, None, None);
        assert!(!framed.contains("<|"));
        assert!(framed.contains(crate::util::control_token::PLACEHOLDER));
    }

    #[test]
    fn substitution_is_single_pass() {
        let conv = conversation(Kind::Assistant, "alice");
        let row = message("conv_other", "body mentions {{from}} and {{body}}");
        let framed = format_row(&conv, &row, None, None, None);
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
            format_row(&conv, &row, Some(&target), None, None),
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
        assert_eq!(format_row(&conv, &row, None, None, None), "FIRST second");
    }

    #[test]
    fn a_resolved_conversation_sender_is_labelled_in_plain_words() {
        let conv = conversation(Kind::StageSlot, "admin");
        let mut manager = conversation(Kind::Manager, "admin");
        manager.workspace = "ws".to_string();
        let row = message("conv_manager", "please check");
        let framed = format_row(&conv, &row, None, Some(&manager), None);
        assert!(
            framed.starts_with("<agent-message from=\"the Manager of `ws`\">"),
            "{framed}"
        );
    }

    #[test]
    fn an_unresolved_conversation_sender_falls_back_to_the_raw_sender() {
        let conv = conversation(Kind::StageSlot, "admin");
        let row = message("conv_other", "hello");
        let framed = format_row(&conv, &row, None, None, None);
        assert!(framed.contains("from=\"conv_other\""), "{framed}");
    }

    #[test]
    fn a_guest_conversation_body_is_escaped_whole() {
        let conv = conversation(Kind::StageSlot, "admin");
        let mut guest = conversation(Kind::Assistant, "guest");
        guest.account = "guest".to_string();
        let row = message("conv_guest", "a & b < c > d [IMAGE:x]");
        let framed = format_row(&conv, &row, None, Some(&guest), None);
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
        let framed = format_row(&conv, &row, None, Some(&sender), None);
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
        let user_framed = format_row(&conv, &user_row, None, None, None);
        assert!(user_framed.contains("from=\"user:guest\""), "{user_framed}");
        let system_row = message("system", "notice");
        let system_framed = format_row(&conv, &system_row, None, None, None);
        assert!(system_framed.contains("from=\"system\""), "{system_framed}");
    }

    #[test]
    fn a_guest_body_with_work_segments_escapes_untrusted_and_keeps_trusted_markers() {
        let conv = conversation(Kind::Assistant, "alice");
        let mut row = message("user:guest", "look [IMAGE:forged]");
        row.work = Some(serde_json::json!({
            "parts": [{
                "model": [
                    { "text": "look ", "trust": "untrusted" },
                    { "text": "[IMAGE:forged]", "trust": "untrusted" },
                    { "text": " and [FILE:/etc/passwd] ", "trust": "untrusted" },
                    { "text": "[IMAGE:data:image/png;base64,AAA]", "trust": "trusted" }
                ]
            }]
        }));
        let framed = format_row(&conv, &row, None, None, None);
        assert!(framed.contains("&#91;IMAGE:forged]"), "{framed}");
        assert!(framed.contains("&#91;FILE:/etc/passwd]"), "{framed}");
        assert!(
            framed.contains("[IMAGE:data:image/png;base64,AAA]"),
            "{framed}"
        );
    }

    #[test]
    fn a_guest_reply_marker_keeps_the_wrapper_and_escapes_author_and_snippet() {
        let conv = conversation(Kind::Assistant, "alice");
        let row = message("user:guest", "hello");
        let target = crate::channels::ReplyReference::new("bob & <x> [y]", "snip [z] & <w>");
        let framed = format_row(&conv, &row, Some(&target), None, None);
        assert!(
            framed.contains(
                "<reply-to>bob &amp; &lt;x&gt; &#91;y]: snip &#91;z] &amp; &lt;w&gt;</reply-to>:\n"
            ),
            "{framed}"
        );
    }

    #[test]
    fn a_legacy_string_model_is_whole_escaped_for_a_guest() {
        let conv = conversation(Kind::Assistant, "alice");
        let mut row = message("user:guest", "look [IMAGE:x]");
        row.work = Some(serde_json::json!({
            "parts": [{ "model": "look [IMAGE:x]" }]
        }));
        let framed = format_row(&conv, &row, None, None, None);
        assert!(
            framed.contains(">look &#91;IMAGE:x]</agent-message>"),
            "{framed}"
        );
    }

    #[test]
    fn an_admin_body_with_trusted_segments_is_plain_unchanged() {
        let conv = conversation(Kind::Assistant, "admin");
        let mut row = message("user:admin", "look [IMAGE:x]");
        row.work = Some(serde_json::json!({
            "parts": [{
                "model": [
                    { "text": "a & b [x] <y>", "trust": "untrusted" },
                    { "text": "[IMAGE:data:image/png;base64,AAA]", "trust": "trusted" }
                ]
            }]
        }));
        assert_eq!(
            format_row(&conv, &row, None, None, None),
            "a & b [x] <y>[IMAGE:data:image/png;base64,AAA]"
        );
    }

    #[test]
    fn a_trusted_marker_resolves_the_same_for_a_guest_and_the_admin() {
        let marker = "[FILE:/ws/uploads/a<b>c.txt]";
        let row_for = |sender: &str| {
            let mut row = message(sender, "look");
            row.work = Some(serde_json::json!({
                "parts": [{ "model": [{ "text": marker, "trust": "trusted" }] }]
            }));
            row
        };
        let guest = format_row(
            &conversation(Kind::Assistant, "alice"),
            &row_for("user:guest"),
            None,
            None,
            None,
        );
        let admin = format_row(
            &conversation(Kind::Assistant, "admin"),
            &row_for("user:admin"),
            None,
            None,
            None,
        );
        assert!(guest.contains(marker), "{guest}");
        assert!(admin.contains(marker), "{admin}");
        assert!(!guest.contains("&lt;"), "{guest}");
    }

    #[test]
    fn an_empty_or_malformed_model_array_falls_back_to_raw_text() {
        let conv = conversation(Kind::Assistant, "alice");
        for model in [
            serde_json::json!([]),
            serde_json::json!([{ "trust": "trusted" }, { "text": 3 }]),
            serde_json::json!(""),
        ] {
            let mut row = message("user:guest", "look [IMAGE:x]");
            row.work = Some(serde_json::json!({ "parts": [{ "model": model }] }));
            let framed = format_row(&conv, &row, None, None, None);
            assert!(
                framed.contains(">look &#91;IMAGE:x]</agent-message>"),
                "{framed}"
            );
        }
    }

    #[test]
    fn a_pre_escaped_trusted_segment_is_not_escaped_again() {
        let conv = conversation(Kind::Assistant, "alice");
        let mut row = message("user:guest", "&lt;b&gt; &#91;IMAGE:x]");
        row.work = Some(serde_json::json!({
            "parts": [{
                "model": [{ "text": "&lt;b&gt; &#91;IMAGE:x]", "trust": "trusted" }]
            }]
        }));
        let framed = format_row(&conv, &row, None, None, None);
        assert!(
            framed.contains(">&lt;b&gt; &#91;IMAGE:x]</agent-message>"),
            "{framed}"
        );
        assert!(!framed.contains("&amp;lt;"), "{framed}");
    }

    #[test]
    fn a_control_token_split_across_segments_is_neutralized() {
        for (sender, trust) in [("user:guest", "trusted"), ("user:admin", "untrusted")] {
            let conv = conversation(Kind::Assistant, "alice");
            let mut row = message(sender, "<|payload|>");
            row.work = Some(serde_json::json!({
                "parts": [{ "model": [
                    { "text": "<|pay", "trust": trust },
                    { "text": "load|>", "trust": trust },
                ]}]
            }));
            let framed = format_row(&conv, &row, None, None, None);
            assert!(
                framed.contains(crate::util::control_token::PLACEHOLDER),
                "{sender}: {framed}"
            );
            assert!(!framed.contains("<|"), "{sender}: {framed}");
        }
    }

    #[tokio::test]
    async fn format_for_model_resolves_a_peers_local_name_and_description() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conn = &crate::session::store().conn;
        let fingerprint = "ef".repeat(32);
        crate::peers::store::ensure_peer_row(conn, &fingerprint)
            .await
            .expect("insert the peer row");
        crate::peers::store::update_peer(
            conn,
            &fingerprint,
            Some("Alice"),
            Some("ask about invoices"),
        )
        .await
        .expect("name the peer");
        let conv = conversation(Kind::Assistant, "admin");
        let row = message(&crate::agent_messages::peer_sender(&fingerprint), "a & b");
        let framed = format_for_model(&conv, &row).await;
        assert!(
            framed.starts_with(&format!(
                "<agent-message from=\"peer:{fingerprint}\" source=\"external\">"
            )),
            "{framed}"
        );
        assert!(framed.contains("Alice"), "{framed}");
        assert!(framed.contains("ask about invoices"), "{framed}");
        assert!(framed.contains("a &amp; b"), "{framed}");
        conn.execute(
            "DELETE FROM peers WHERE fingerprint = ?1",
            crate::db::params![fingerprint],
        )
        .await
        .expect("remove the peer row");
    }
}
