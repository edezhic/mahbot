//! Telegram: the Bot API transport (long polling, update decoding, send in Telegram's HTML subset,
//! media up/down), the burst collector and the rich-message flattening.
//!
//! Everything the transport needs from the product is handed over in one [`ChannelServices`], so it
//! reaches no product behaviour directly. What stays here is Telegram's own — wire facts, command
//! spellings, the HTML subset, chunking, the media-marker grammar. [`serve`] is the boot that
//! decides whether this channel can run at all; the control plane is [`commands`].
//!
//! An article-formatted message (Bot API 10.1's `rich_message`) is flattened by [`rich`] and
//! delivered as text. A message update that ends unreadable leaves a warning naming the update,
//! chat and sender when known and why it ended — never the sender's text (warnings are never
//! pruned); a callback press with nothing to hand on settles silently, a parse failure warns.

pub(crate) mod commands;
pub(crate) mod group;
#[cfg(test)]
mod handover_tests;
mod rich;
use commands::is_control_message;

use crate::channels::contract::media_target::{self, MarkerTarget, MediaTarget};
use crate::channels::contract::{
    Accounts, Capabilities, Channel, ChannelMessage, ChannelServices, CredentialOwner,
    DELIVERABLE_IMAGE_EXTENSIONS, DeliveryRef, IntakeJournal, MEDIA_MARKER_RE, MediaMarkerKind,
    MenuCommand, Operations, OutboundHttp, RECORDED_PATH_MAX_CHARS, RefusedMarker, RelayMode,
    ReplyReference, SENDER_HANDLE_UNKNOWN, SendFailure, SendMessage, SendOutcome, SenderIdentity,
    Staging, UnwrapPoison, canonical_or_self, decode_html_entities, escape_html, has_extension,
    is_http_url, is_video_extension, name_stem, neutralized_name, normalize_reply_text,
    parse_media_marker, push_escaped, strip_verbatim_prefix, truncate, truncate_bytes,
    video_extension, with_block_in_place,
};
use anyhow::Context;
use async_trait::async_trait;
use reqwest::multipart::{Form, Part};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use strum::IntoEnumIterator;

/// Registration name and intake-ledger channel argument: one spelling, so purge and listener agree.
pub const NAME: &str = "telegram";

const TELEGRAM_MAX_MESSAGE_LENGTH: usize = 4096;
/// Continuation-marker room: 29 chars worst case (a middle chunk), so 4066+29 = 4095 fits 4096.
const TELEGRAM_CONTINUATION_OVERHEAD: usize = 30;
/// The HTML wrapper around one code-block chunk.
const CODE_BLOCK_OPEN: &str = "<pre><code>";
const CODE_BLOCK_CLOSE: &str = "</code></pre>";

/// Sanitized filename budget in bytes, extension included: `NAME_MAX` counts bytes.
const MAX_ATTACHMENT_FILENAME_BYTES: usize = 180;

/// Per-media-request timeout: a 50 MB upload outlasts the client's minute, yet a stall still ends.
const MEDIA_TRANSFER_TIMEOUT: Duration = Duration::from_mins(5);

/// Backoff for retrying the default command-menu clear: bounded attempts, capped delay, so a dead
/// endpoint stays quiet.
const MENU_RETRY_ATTEMPTS: u32 = 4;
const MENU_RETRY_INITIAL: Duration = Duration::from_secs(2);
const MENU_RETRY_MAX: Duration = Duration::from_secs(60);

const BOARD_COMMAND_DESC: &str = "List tickets from all workspaces";
const ARCHIVE_COMMAND_DESC: &str = "Archive done & cancelled tickets (all workspaces)";
const UPDATE_COMMAND_DESC: &str = "Update MahBot to the latest version";
const AGENTS_COMMAND_DESC: &str = "List active agents";

#[derive(Debug, Clone, PartialEq, Eq)]
struct IncomingAttachment {
    file_id: String,
    file_name: Option<String>,
    file_size: Option<u64>,
    caption: Option<String>,
    kind: IncomingAttachmentKind,
    mime_type: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IncomingAttachmentKind {
    Document,
    Photo,
    Video,
    Audio,
    /// The `voice` key: OGG/Opus bytes, no file name.
    Voice,
}
/// Split within Telegram's 4096 limit, preferring a word break and reserving marker room.
fn split_message_for_telegram(message: &str) -> Vec<String> {
    if message.chars().count() <= TELEGRAM_MAX_MESSAGE_LENGTH {
        return vec![message.to_string()];
    }

    let mut chunks = Vec::new();
    let mut remaining = message;
    let chunk_limit = TELEGRAM_MAX_MESSAGE_LENGTH - TELEGRAM_CONTINUATION_OVERHEAD;

    while !remaining.is_empty() {
        let hard_split = remaining
            .char_indices()
            .nth(chunk_limit)
            .map_or(remaining.len(), |(idx, _)| idx);

        let mut chunk_end = if hard_split == remaining.len() {
            hard_split
        } else {
            find_split_boundary(remaining, hard_split)
        };

        // Extend past the tag's `>`, clamped to `hard_split`: an over-long chunk is rejected
        // outright, a mid-tag split only degrades formatting.
        if let Some(adjusted) = extend_past_open_tag(remaining, chunk_end) {
            chunk_end = adjusted.min(hard_split);
        }

        chunks.push(remaining[..chunk_end].to_string());
        remaining = &remaining[chunk_end..];
    }

    chunks
}

fn wrap_chunk(chunk: &str, index: usize, total: usize) -> String {
    if total > 1 {
        if index == 0 {
            format!("{chunk}\n\n(continues...)")
        } else if index == total - 1 {
            format!("(continued)\n\n{chunk}")
        } else {
            format!("(continued)\n\n{chunk}\n\n(continues...)")
        }
    } else {
        chunk.to_string()
    }
}

/// Split one raw block into chunks whose escaped code-block message fits Telegram's limit: counted
/// in UTF-16 units, with the escaped HTML and the wrapper included, so any parsing rule fits.
fn split_for_code_block(text: &str) -> Vec<String> {
    let budget =
        TELEGRAM_MAX_MESSAGE_LENGTH.saturating_sub(CODE_BLOCK_OPEN.len() + CODE_BLOCK_CLOSE.len());
    let mut chunks = Vec::new();
    let mut current = String::new();
    let mut used = 0usize;
    let mut scratch = String::new();
    for ch in text.chars() {
        scratch.clear();
        push_escaped(ch, &mut scratch);
        let width = scratch.encode_utf16().count();
        if used + width > budget && !current.is_empty() {
            chunks.push(std::mem::take(&mut current));
            used = 0;
        }
        current.push(ch);
        used += width;
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

fn find_split_boundary(text: &str, hard_split: usize) -> usize {
    let search_area = &text[..hard_split];
    search_area
        .rfind('\n')
        .max(search_area.rfind(' '))
        .map_or(hard_split, |p| p + 1)
}

/// Byte offset of the first unquoted `>` at or after `from`; `None` when the tag never closes.
fn tag_end(s: &str, from: usize) -> Option<usize> {
    let mut in_quote = false;
    let mut quote_char = '"';
    for (i, c) in s[from..].char_indices() {
        match c {
            '"' | '\'' if !in_quote => {
                in_quote = true;
                quote_char = c;
            }
            '"' | '\'' if in_quote && c == quote_char => in_quote = false,
            '>' if !in_quote => return Some(from + i),
            _ => {}
        }
    }
    None
}

fn extend_past_open_tag(text: &str, pos: usize) -> Option<usize> {
    let open = text[..pos].rfind('<')?;
    let gt = tag_end(text, open)?;
    (gt >= pos).then_some(gt + 1)
}

fn extract_sender_user_name(message: &serde_json::Value) -> String {
    message
        .get("from")
        .and_then(|from| from.get("username"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or(SENDER_HANDLE_UNKNOWN)
        .to_string()
}

struct TelegramSender {
    numeric_id: Option<String>,
    nickname: Option<String>,
}

/// The person an event came from, or `None` for a `sender_chat` post or a bot — decided by
/// identity, never by a nickname. Which ids the product serves is its own decision.
fn telegram_sender_person(source: &serde_json::Value) -> Option<TelegramSender> {
    if source.get("sender_chat").is_some() {
        return None;
    }
    let from = source.get("from")?;
    if from.get("is_bot").and_then(serde_json::Value::as_bool) == Some(true) {
        return None;
    }
    let numeric_id = from
        .get("id")
        .and_then(serde_json::Value::as_i64)
        .map(|id| id.to_string());
    let nickname = from
        .get("username")
        .and_then(serde_json::Value::as_str)
        .filter(|nickname| *nickname != SENDER_HANDLE_UNKNOWN)
        .map(String::from);
    Some(TelegramSender {
        numeric_id,
        nickname,
    })
}

#[derive(Clone)]
struct MessageContext {
    user_name: String,
    chat_id: String,
    message_id: i64,
    reply_target: String,
    reply_reference: Option<ReplyReference>,
    reply_to_message_id: Option<i64>,
    /// The `[Forwarded from …]` prefix, rendered once so every path keeps it.
    forward_prefix: Option<String>,
    /// The forwarded fact — the collector's longer window rests on it — apart from
    /// `forward_prefix`.
    forwarded: bool,
    update_date: Option<i64>,
}

impl MessageContext {
    fn into_channel_message(self, content: String) -> ChannelMessage {
        let content = match self.forward_prefix {
            Some(prefix) => format!("{prefix}{content}"),
            None => content,
        };
        let mut message = ChannelMessage::new(self.user_name, NAME, content);
        message.reply_target = self.reply_target;
        message.chat = Some(self.chat_id);
        message.reply_reference = self.reply_reference;
        message.reply_to_message_id = self.reply_to_message_id;
        message.sent_at = self.update_date;
        message.forwarded = self.forwarded;
        // A file above the cloud's download limit came through the local server, so keep it.
        message.attachment_limit = Some(TELEGRAM_MAX_FILE_DOWNLOAD_BYTES);
        message
    }

    /// The message for a downloaded attachment, recording the staging directory enrichment may
    /// touch.
    fn into_attachment_message(self, content: String, staging_dir: String) -> ChannelMessage {
        let mut message = self.into_channel_message(content);
        message.attachment_dirs = vec![staging_dir];
        message
    }
}

#[expect(clippy::large_enum_variant)] // the message is the payload; the enum is transient
enum Event {
    Message(ChannelMessage),
    /// Nothing readable, with what the record must say.
    Unreadable(Unreadable),
}

struct Reading {
    content: String,
    article: bool,
}

/// The message's readable content: text first, article after it; `None` when it carries neither.
/// Control input is read from plain text alone, so a message carrying an article is content
/// whatever its first line looks like.
fn readable_content(message: &serde_json::Value) -> Option<Reading> {
    let text = message
        .get("text")
        .and_then(serde_json::Value::as_str)
        .filter(|text| !text.trim().is_empty());
    let article = crate::channels::telegram::rich::article_text(message);
    match (text, article) {
        // Text is kept verbatim: a `/cmd@BotUsername` spelling is intentionally not recognised as
        // a command, so it reaches the agent as ordinary text.
        (Some(text), None) => Some(Reading {
            content: text.to_string(),
            article: false,
        }),
        (Some(text), Some(article)) => Some(Reading {
            content: format!("{text}\n\n{article}"),
            article: true,
        }),
        (None, Some(article)) => Some(Reading {
            content: article,
            article: true,
        }),
        (None, None) => None,
    }
    .filter(|reading| !reading.content.trim().is_empty())
}

/// The one message the readings make: the file first, the text after it. `None` when neither
/// produced anything.
fn compose_message(
    ctx: MessageContext,
    reading: Option<Reading>,
    attachment: Option<ChannelMessage>,
) -> Option<ChannelMessage> {
    match (reading, attachment) {
        (reading, Some(mut file)) => {
            if let Some(reading) = reading {
                file.content = format!("{}\n\n{}", file.content, reading.content);
                file.rich |= reading.article;
            }
            Some(file)
        }
        (Some(reading), None) => {
            let mut msg = ctx.into_channel_message(reading.content);
            msg.rich = reading.article;
            Some(msg)
        }
        (None, None) => None,
    }
}

enum Unreadable {
    UnknownSender {
        reply_target: Option<String>,
        /// The handle, when the sender has one: the only thing that makes a stranger's record
        /// actionable.
        sender: Option<String>,
    },
    /// No message at all — a kind this product never asks the platform for.
    NoMessage,
    NothingReadable {
        reply_target: String,
        user_name: String,
        /// Its own content and service fields, sorted, never the envelope's — what it held instead.
        fields: Vec<String>,
        /// The kind to name in the line the sender is owed, or `None` for one the product
        /// deliberately leaves alone (a sticker, a poll) or a service event — a record, no reply.
        kind: Option<&'static str>,
    },
}

impl Unreadable {
    fn unknown_sender(message: &serde_json::Value) -> Self {
        let sender = extract_sender_user_name(message);
        Self::UnknownSender {
            reply_target: extract_chat_context(message).map(|(_, reply_target)| reply_target),
            sender: (sender != SENDER_HANDLE_UNKNOWN).then_some(sender),
        }
    }

    fn nothing_readable(
        message: &serde_json::Value,
        user_name: String,
        reply_target: String,
    ) -> Self {
        let fields = message_fields(message);
        let kind = unreadable_kind(&fields);
        Self::NothingReadable {
            reply_target,
            user_name,
            fields,
            kind,
        }
    }

    /// The warning a message update that closes without a message leaves: update number, chat and
    /// sender when known, and why it ended — never the sender's text (warnings are never pruned).
    fn warn(&self, update_id: i64) {
        match self {
            Self::UnknownSender {
                reply_target,
                sender,
            } => tracing::warn!(
                update_id,
                chat = reply_target.as_deref().unwrap_or("-"),
                sender = sender.as_deref().unwrap_or("-"),
                "Telegram update closed without a message: the sender is not recognised"
            ),
            Self::NoMessage => tracing::warn!(
                update_id,
                "Telegram update closed without a message: the update carries no message field"
            ),
            Self::NothingReadable {
                reply_target,
                user_name,
                fields,
                ..
            } => tracing::warn!(
                update_id,
                chat = %reply_target,
                sender = %user_name,
                message_fields = %fields.join(", "),
                "Telegram update closed without a message: nothing the product can read"
            ),
        }
    }
}

/// Envelope fields every message carries: identity, author, chat, provenance. They say nothing
/// about what the message was, so the record names only what is not here. Kept level with the Bot
/// API's `Message` envelope: a field added there belongs here unless it says what the message was.
const MESSAGE_ENVELOPE_FIELDS: &[&str] = &[
    "author_signature",
    "business_connection_id",
    "caption_entities",
    "chat",
    "date",
    "direct_messages_topic",
    "edit_date",
    "effect_id",
    "entities",
    "ephemeral_message_id",
    "external_reply",
    "forward_origin",
    "from",
    "guest_bot_caller_chat",
    "guest_bot_caller_user",
    "guest_query_id",
    "has_media_spoiler",
    "has_protected_content",
    "is_automatic_forward",
    "is_from_offline",
    "is_paid_post",
    "is_topic_message",
    "link_preview_options",
    "media_group_id",
    "message_id",
    "message_thread_id",
    "paid_star_count",
    "quote",
    "receiver_user",
    "reply_markup",
    "reply_to_checklist_task_id",
    "reply_to_message",
    "reply_to_poll_option_id",
    "reply_to_story",
    "sender_boost_count",
    "sender_business_bot",
    "sender_chat",
    "sender_tag",
    "show_caption_above_media",
    "suggested_post_info",
    "via_bot",
];

/// The fields the product knowingly leaves unread: content kinds nobody expects a bot to read and
/// service events. Their sender is told nothing. Kept level with the Bot API's `Message` fields:
/// every service field it adds belongs here, or its event is reported as a message the product
/// failed to read.
const LEFT_UNREAD_FIELDS: &[&str] = &[
    "boost_added",
    "channel_chat_created",
    "chat_background_set",
    "chat_owner_changed",
    "chat_owner_left",
    "chat_shared",
    "checklist",
    "checklist_tasks_added",
    "checklist_tasks_done",
    "community_chat_added",
    "community_chat_joined",
    "community_chat_removed",
    "connected_website",
    "contact",
    "delete_chat_photo",
    "dice",
    "direct_message_price_changed",
    "forum_topic_closed",
    "forum_topic_created",
    "forum_topic_edited",
    "forum_topic_reopened",
    "game",
    "general_forum_topic_hidden",
    "general_forum_topic_unhidden",
    "gift",
    "gift_upgrade_sent",
    "giveaway",
    "giveaway_completed",
    "giveaway_created",
    "giveaway_winners",
    "group_chat_created",
    "invoice",
    "left_chat_member",
    "live_photo",
    "location",
    "managed_bot_created",
    "message_auto_delete_timer_changed",
    "migrate_from_chat_id",
    "migrate_to_chat_id",
    "new_chat_members",
    "new_chat_photo",
    "new_chat_title",
    "paid_media",
    "paid_message_price_changed",
    "paid_messages_waived",
    "passport_data",
    "pinned_message",
    "poll",
    "poll_option_added",
    "poll_option_deleted",
    "proximity_alert_triggered",
    "refunded_payment",
    "sticker",
    "story",
    "successful_payment",
    "suggested_post_approval_failed",
    "suggested_post_approved",
    "suggested_post_declined",
    "suggested_post_paid",
    "suggested_post_refunded",
    "supergroup_chat_created",
    "ton_wallet_transfer",
    "unique_gift",
    "users_shared",
    "venue",
    "video_chat_ended",
    "video_chat_participants_invited",
    "video_chat_scheduled",
    "video_chat_started",
    "web_app_data",
    "widget",
    "write_access_allowed",
];

fn message_fields(message: &serde_json::Value) -> Vec<String> {
    let mut fields: Vec<String> = message
        .as_object()
        .map(|object| {
            object
                .keys()
                .filter(|key| !MESSAGE_ENVELOPE_FIELDS.contains(&key.as_str()))
                .cloned()
                .collect()
        })
        .unwrap_or_default();
    fields.sort();
    fields
}

fn unreadable_kind(fields: &[String]) -> Option<&'static str> {
    let kinds: Vec<&str> = fields
        .iter()
        .map(String::as_str)
        .filter(|field| *field != "caption")
        .collect();
    if !kinds.is_empty() && kinds.iter().all(|field| LEFT_UNREAD_FIELDS.contains(field)) {
        return None;
    }
    if kinds.contains(&"rich_message") {
        return Some("an article-formatted message");
    }
    Some("a message of an unsupported kind")
}

macro_rules! telegram_attachment_kinds {
    ($($variant:ident => $marker:ident),+ $(,)?) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        enum TelegramAttachmentKind {
            $($variant),+
        }

        impl From<MediaMarkerKind> for TelegramAttachmentKind {
            fn from(kind: MediaMarkerKind) -> Self {
                match kind {
                    $(MediaMarkerKind::$marker => Self::$variant),+
                }
            }
        }

        impl TelegramAttachmentKind {
            const fn label(self) -> &'static str {
                match self {
                    $(Self::$variant => stringify!($variant)),+
                }
            }
        }
    };
}

telegram_attachment_kinds! {
    Image => Image,
    Document => File,
    Video => Video,
    Audio => Audio,
    Voice => Voice,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TelegramAttachment {
    kind: TelegramAttachmentKind,
    target: String,
}

#[derive(Debug, Clone, Copy)]
struct AttachmentMeta {
    api_method: &'static str,
    form_field: &'static str,
    /// `disable_content_type_detection=true`, so an image sent as a file is not re-classified as a
    /// photo.
    disable_content_type_detection: bool,
}

impl TelegramAttachmentKind {
    const fn meta(self) -> AttachmentMeta {
        match self {
            Self::Image => AttachmentMeta {
                api_method: "sendPhoto",
                form_field: "photo",
                disable_content_type_detection: false,
            },
            Self::Document | Self::Video => AttachmentMeta {
                api_method: "sendDocument",
                form_field: "document",
                disable_content_type_detection: true,
            },
            Self::Audio | Self::Voice => AttachmentMeta {
                api_method: "sendAudio",
                form_field: "audio",
                disable_content_type_detection: false,
            },
        }
    }

    const fn file_meta(self) -> AttachmentMeta {
        match self {
            Self::Image => Self::Document.meta(),
            _ => self.meta(),
        }
    }
}

/// Whether a declared media type names a delivery picture format, derived from
/// [`DELIVERABLE_IMAGE_EXTENSIONS`]: the subtype is a prefix match, so `image/jpeg2000` routes
/// here.
fn is_deliverable_picture_mime(mime: &str) -> bool {
    mime.strip_prefix("image/").is_some_and(|subtype| {
        DELIVERABLE_IMAGE_EXTENSIONS
            .iter()
            .any(|ext| subtype.starts_with(ext))
    })
}

/// Shared `@username` → `first_name` → `fallback` chain; callers differ only in the sentinel.
fn sender_label_with_fallback(from: &serde_json::Value, fallback: &str) -> String {
    from.get("username")
        .and_then(serde_json::Value::as_str)
        .map_or_else(
            || {
                from.get("first_name")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or(fallback)
                    .to_string()
            },
            |u| format!("@{u}"),
        )
}

#[must_use]
fn format_sender_label(from: &serde_json::Value) -> String {
    sender_label_with_fallback(from, SENDER_HANDLE_UNKNOWN)
}

/// The label for a replied-to author: a `sender_chat` title, else `@username`/`first_name`, falling
/// back to `"user"`/`"channel"` — never `"unknown"`.
#[must_use]
fn replied_to_sender_label(message: &serde_json::Value) -> String {
    let label = if let Some(sender_chat) = message.get("sender_chat") {
        sender_chat
            .get("title")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("channel")
            .to_string()
    } else if let Some(from) = message.get("from") {
        if from
            .get("is_bot")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
        {
            from.get("username")
                .and_then(serde_json::Value::as_str)
                .map_or_else(|| "bot".to_string(), |u| format!("@{u}"))
        } else {
            sender_label_with_fallback(from, "user")
        }
    } else {
        "user".to_string()
    };
    label.replace(['<', '>'], "")
}

#[must_use]
fn media_kind_placeholder(reply_to: &serde_json::Value) -> String {
    if reply_to.get("voice").is_some() || reply_to.get("audio").is_some() {
        "[Voice message]".to_string()
    } else if reply_to.get("photo").is_some() {
        "[Photo]".to_string()
    } else if reply_to.get("document").is_some() {
        "[Document]".to_string()
    } else if reply_to.get("video").is_some() {
        "[Video]".to_string()
    } else if reply_to.get("sticker").is_some() {
        "[Sticker]".to_string()
    } else {
        "[Message]".to_string()
    }
}

#[must_use]
fn reply_to_snippet(reply_to: &serde_json::Value) -> String {
    if let Some(text) = reply_to.get("text").and_then(serde_json::Value::as_str)
        && !text.is_empty()
    {
        normalize_reply_text(text)
    } else if let Some(caption) = reply_to.get("caption").and_then(serde_json::Value::as_str)
        && !caption.is_empty()
    {
        normalize_reply_text(caption)
    } else {
        media_kind_placeholder(reply_to)
    }
}

#[must_use]
fn build_reply_reference(message: &serde_json::Value) -> Option<ReplyReference> {
    let reply_to = message.get("reply_to_message")?;
    if !reply_to.is_object() {
        return None;
    }
    Some(ReplyReference::new(
        replied_to_sender_label(reply_to),
        reply_to_snippet(reply_to),
    ))
}

/// The user-facing content for an inbound attachment: `[IMAGE:]`, `[VIDEO:]`, `[AUDIO:]`,
/// `[VOICE:]` or `[FILE:]`, the bytes deciding when name and MIME do not. A voice note is a
/// recording (saved in `uploads/voice-messages/` and transcribed); attached audio stays an ordinary
/// file.
fn format_attachment_content(
    kind: IncomingAttachmentKind,
    local_path: &Path,
    mime_type: Option<&str>,
) -> String {
    let is_image = has_extension(local_path, DELIVERABLE_IMAGE_EXTENSIONS)
        || mime_type.is_some_and(is_deliverable_picture_mime);
    let is_video =
        is_video_extension(local_path) || mime_type.is_some_and(|m| m.starts_with("video/"));
    match kind {
        IncomingAttachmentKind::Photo | IncomingAttachmentKind::Document if is_image => {
            format!("[IMAGE:{}]", local_path.display())
        }
        IncomingAttachmentKind::Video | IncomingAttachmentKind::Document if is_video => {
            format!("[VIDEO:{}]", local_path.display())
        }
        IncomingAttachmentKind::Voice => {
            format!("[VOICE:{}]", local_path.display())
        }
        IncomingAttachmentKind::Audio => {
            format!("[AUDIO:{}]", local_path.display())
        }
        _ => {
            // Neither name nor MIME classified it, so the bytes decide — the decodable-raster gate,
            // which decodes and so runs off this task.
            let target = local_path.to_string_lossy().to_string();
            if with_block_in_place(|| media_target::classify_media_image_target(&target))
                == MediaTarget::LocalImage
            {
                format!("[IMAGE:{}]", local_path.display())
            } else {
                format!("[FILE:{}]", local_path.display())
            }
        }
    }
}

/// Give a Video-kind or `video/*` attachment a video extension: the GIF picker sends MP4 bytes
/// named ".gif", which the video tool's clip guard would bounce.
fn normalize_video_filename(
    kind: IncomingAttachmentKind,
    filename: &str,
    mime_type: Option<&str>,
) -> String {
    let is_video =
        kind == IncomingAttachmentKind::Video || mime_type.is_some_and(|m| m.starts_with("video/"));
    if is_video && !is_video_extension(std::path::Path::new(filename)) {
        let Some(stem) = std::path::Path::new(filename)
            .file_stem()
            .and_then(|s| s.to_str())
        else {
            return filename.to_string();
        };
        // From the declared type through the shared vocabulary, so webm or quicktime is not
        // mislabeled `mp4`.
        let extension = mime_type.and_then(video_extension).unwrap_or("mp4");
        format!("{stem}.{extension}")
    } else {
        filename.to_string()
    }
}

/// Make a sender-supplied name safe as one path component under the Telegram temp root: only the
/// final component survives, and the result fits [`MAX_ATTACHMENT_FILENAME_BYTES`].
fn sanitize_attachment_filename(name: &str, fallback: &str) -> String {
    let mut cleaned = [name, fallback]
        .into_iter()
        .find_map(|name| {
            // `Path::file_name` yields only a normal component: `None` for `""`, `.`, `..`.
            let component = Path::new(name).file_name().and_then(|n| n.to_str())?;
            Some(neutralized_name(component))
        })
        .unwrap_or_else(|| "file".to_string());
    // Prefix before truncating, so the `_` counts toward the budget.
    if cleaned.starts_with('.') {
        cleaned.insert(0, '_');
    }
    if cleaned.len() > MAX_ATTACHMENT_FILENAME_BYTES {
        // Split off the extension so truncating the stem never eats it.
        let stem = name_stem(&cleaned);
        let ext = &cleaned[stem.len()..];
        let truncated = truncate_bytes(
            stem,
            MAX_ATTACHMENT_FILENAME_BYTES.saturating_sub(ext.len()),
        );
        cleaned = if truncated.is_empty() {
            truncate_bytes(cleaned.as_str(), MAX_ATTACHMENT_FILENAME_BYTES).to_string()
        } else {
            format!("{truncated}{ext}")
        };
    }
    cleaned
}

/// Reduce a `getFile` extension to ASCII alphanumerics: it reaches the filename, where separators
/// and `]` must not survive.
fn sanitize_remote_extension(remote_ext: &str) -> Option<String> {
    let cleaned: String = remote_ext
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .collect();
    (!cleaned.is_empty()).then_some(cleaned)
}

/// The extension a declared audio type names — the container the file really is. Every name here is
/// a product audio extension, so a recording saved from a generated name plays.
fn audio_extension(mime_type: Option<&str>) -> Option<&'static str> {
    match mime_type? {
        "audio/mpeg" | "audio/mp3" => Some("mp3"),
        "audio/mp4" | "audio/m4a" | "audio/x-m4a" => Some("m4a"),
        "audio/ogg" | "audio/opus" => Some("ogg"),
        "audio/wav" | "audio/x-wav" | "audio/wave" => Some("wav"),
        "audio/aac" => Some("aac"),
        "audio/flac" | "audio/x-flac" => Some("flac"),
        _ => None,
    }
}

/// The local save name: the sender's `file_name`, else a generated `<kind>_<chat>_<message>.<ext>`,
/// through [`sanitize_attachment_filename`].
fn local_attachment_name(
    attachment: &IncomingAttachment,
    chat_id: &str,
    message_id: i64,
    remote_ext: Option<&str>,
) -> String {
    let remote_ext = remote_ext.and_then(sanitize_remote_extension);
    let ext = remote_ext.as_deref().unwrap_or(match attachment.kind {
        // video_note has no file_name or mime_type; a ".jpg" default would misroute it.
        IncomingAttachmentKind::Video => "mp4",
        IncomingAttachmentKind::Voice => "ogg",
        IncomingAttachmentKind::Photo => "jpg",
        IncomingAttachmentKind::Audio => {
            audio_extension(attachment.mime_type.as_deref()).unwrap_or("bin")
        }
        IncomingAttachmentKind::Document => "bin",
    });
    let prefix = match attachment.kind {
        IncomingAttachmentKind::Photo => "photo",
        IncomingAttachmentKind::Video => "video",
        IncomingAttachmentKind::Audio | IncomingAttachmentKind::Voice => "audio",
        IncomingAttachmentKind::Document => "file",
    };
    let fallback = format!("{prefix}_{chat_id}_{message_id}.{ext}");
    // The video extension swap runs before sanitizing: it can lengthen the name (`.bin` → `.webm`)
    // and the byte budget must cover what is written.
    let chosen = normalize_video_filename(
        attachment.kind,
        attachment.file_name.as_deref().unwrap_or(&fallback),
        attachment.mime_type.as_deref(),
    );
    let chosen = match attachment.kind {
        IncomingAttachmentKind::Audio | IncomingAttachmentKind::Voice
            if Path::new(&chosen).extension().is_none() =>
        {
            format!("{chosen}.{ext}")
        }
        _ => chosen,
    };
    sanitize_attachment_filename(&chosen, &fallback)
}

/// Agent-facing content for a rejected attachment: the caption, then a `[File <name>: <outcome> —
/// <reason>]` note. The kind word never precedes a colon, so it is no media marker.
#[must_use]
fn attachment_rejection_content(
    display_name: &str,
    outcome: &str,
    reason: &str,
    caption: Option<&str>,
) -> String {
    let note = format!("[File {display_name}: {outcome} — {reason}]");
    match caption.filter(|c| !c.is_empty()) {
        Some(caption) => format!("{caption}\n\n{note}"),
        None => note,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AttachmentRoute {
    LocalFile,
    ByAddress,
    /// The product fetches the bytes and uploads them: a video by URL, which Telegram's by-address
    /// document form cannot deliver as a video.
    FetchThenUpload,
}

fn attachment_route(kind: TelegramAttachmentKind, target: &str) -> AttachmentRoute {
    if !is_http_url(target) {
        return AttachmentRoute::LocalFile;
    }
    if kind == TelegramAttachmentKind::Video {
        return AttachmentRoute::FetchThenUpload;
    }
    AttachmentRoute::ByAddress
}

fn address_file_name(url: &str, fallback: &str) -> String {
    let parsed = url::Url::parse(url).ok();
    parsed
        .as_ref()
        .and_then(url::Url::path_segments)
        .and_then(|mut segments| segments.next_back())
        .filter(|name| !name.is_empty())
        .map_or_else(
            || fallback.to_string(),
            |name| sanitize_attachment_filename(name, fallback),
        )
}

fn video_upload_name(url: &str, content_type: Option<&str>) -> String {
    let content_type = content_type
        .and_then(|value| value.split(';').next())
        .map(str::trim);
    normalize_video_filename(
        IncomingAttachmentKind::Video,
        &address_file_name(url, "video"),
        content_type,
    )
}

/// The refusal only a `[FILE:...]` marker produces: the other kinds accept any location on disk.
const OUTSIDE_WORKSPACE_REASON: &str = "it is outside your workspace.";

/// The path a refusal quotes and records, bounded: the target as written, minus what only an
/// address carries; `None` for an inline payload. Computed once, so the note and the Issues row
/// agree.
fn recorded_path(target: &str) -> Option<String> {
    media_target::recordable_target(target).map(|path| truncate(&path, RECORDED_PATH_MAX_CHARS))
}

/// Record one local marker's refusal in the Issues view — the durable trace of a failed delivery —
/// with the path as written and the reason.
fn record_marker_refusal(
    operations: &dyn Operations,
    written: Option<&str>,
    reason: &str,
    path: &Path,
    file_roots: &[PathBuf],
) {
    let Some(written) = written else {
        return;
    };
    operations.record_refused_marker(written, reason, path, file_roots);
}

/// Record one repair in the Issues view: a delivery from a path the marker did not name is
/// otherwise invisible.
fn record_marker_repair(
    operations: &dyn Operations,
    target: &str,
    repaired: &Path,
    file_roots: &[PathBuf],
) {
    let Some(written) = recorded_path(target) else {
        return;
    };
    operations.record_repaired_marker(&written, repaired, file_roots);
}

/// Resolve an outbound `[FILE:...]` target within its authorizing roots: canonicalized first (so
/// existence is checked before containment), then contained in a root before the directory and
/// size checks, so a path outside a root has neither disclosed. `Err` is why.
fn resolve_file_target(
    staging: &dyn Staging,
    path: &Path,
    file_roots: &[PathBuf],
    upload_max: u64,
) -> Result<PathBuf, String> {
    let refuse = |reason: &str| Err(reason.to_string());

    // Nothing authorizes a local file without a workspace: a relative target never found a root.
    if file_roots.is_empty() {
        return refuse(media_target::NO_WORKSPACE_REASON);
    }

    let roots: Vec<PathBuf> = file_roots
        .iter()
        .map(|root| canonical_or_self(root))
        .collect();

    // Containment precedes the directory and size checks: a path outside the workspace must not
    // have those disclosed.
    let Ok(canonical) = std::fs::canonicalize(path) else {
        return refuse(media_target::FILE_NOT_FOUND_REASON);
    };
    if !staging.contains(&canonical, &roots) {
        return refuse(OUTSIDE_WORKSPACE_REASON);
    }

    let Ok(meta) = std::fs::metadata(&canonical) else {
        return refuse(media_target::FILE_NOT_FOUND_REASON);
    };
    if meta.is_dir() {
        return refuse(media_target::DIRECTORY_REASON);
    }
    if meta.len() > upload_max {
        return Err(UploadTooLarge {
            size: meta.len(),
            max: upload_max,
        }
        .to_string());
    }

    // The plain spelling, not the platform's verbatim form: this becomes `target`.
    Ok(strip_verbatim_prefix(&canonical))
}

enum MarkerOutcome {
    /// A bare word naming no file — prose explaining the syntax. Kept as written.
    Literal,
    Attach {
        target: String,
        repair: Option<MarkerRepair>,
    },
    Refuse(RefusedMarker),
}

struct MarkerRepair {
    written: String,
    repaired: PathBuf,
}

fn refused_marker(kind: MediaMarkerKind, written: Option<&str>, reason: &str) -> RefusedMarker {
    let marker = match written {
        Some(written) => format!("[{}:{written}]", kind.token()),
        None => format!("[{}]", kind.token()),
    };
    RefusedMarker::new(marker, reason)
}

/// Only a local target reaches here — an address or a payload is refused without a record.
fn refused(
    operations: &dyn Operations,
    target: &str,
    kind: MediaMarkerKind,
    reason: &str,
    path: &Path,
    file_roots: &[PathBuf],
) -> MarkerOutcome {
    // One bounded, credential-free path is shared by the record and the note, so they name the same
    // path.
    let written = recorded_path(target);
    record_marker_refusal(operations, written.as_deref(), reason, path, file_roots);
    MarkerOutcome::Refuse(refused_marker(kind, written.as_deref(), reason))
}

fn marker_outcome(
    operations: &dyn Operations,
    staging: &dyn Staging,
    marker_kind: MediaMarkerKind,
    target: &str,
    file_roots: &[PathBuf],
    limits: TransferLimits,
) -> MarkerOutcome {
    let path = match media_target::resolve_marker_target(target, file_roots) {
        MarkerTarget::NotAReference => return MarkerOutcome::Literal,
        MarkerTarget::Inline => {
            return MarkerOutcome::Refuse(refused_marker(
                marker_kind,
                None,
                media_target::INLINE_PAYLOAD_REASON,
            ));
        }
        MarkerTarget::Remote => {
            let written = recorded_path(target);
            return match media_target::remote_marker(marker_kind, target) {
                media_target::RemoteMarker::Refused(reason) => {
                    MarkerOutcome::Refuse(refused_marker(marker_kind, written.as_deref(), reason))
                }
                media_target::RemoteMarker::Deliverable => MarkerOutcome::Attach {
                    target: target.to_string(),
                    repair: None,
                },
            };
        }
        MarkerTarget::Local(path) => path,
    };

    // A marker whose only defect is a mistyped directory names a file that exists: the repair is
    // the desktop display layer's, applied before the kind's gate so the gate judges the file
    // actually meant.
    let repaired = media_target::repaired_local_target(&path);
    let delivered = repaired.as_deref().unwrap_or(&path);
    let attach = |delivered_target: String| MarkerOutcome::Attach {
        target: delivered_target,
        repair: repaired.as_ref().map(|repaired| MarkerRepair {
            written: target.to_string(),
            repaired: repaired.clone(),
        }),
    };

    if marker_kind == MediaMarkerKind::File {
        return match resolve_file_target(staging, delivered, file_roots, limits.upload) {
            Ok(canonical) => attach(canonical.to_string_lossy().into_owned()),
            Err(reason) => refused(
                operations,
                target,
                marker_kind,
                &reason,
                delivered,
                file_roots,
            ),
        };
    }

    // Only `[FILE:...]` is workspace-confined; the kind's gate still applies. Nothing is decoded
    // here — a local image goes out as a document, so a large valid raster is delivered.
    if let Some(reason) = media_target::local_refusal(marker_kind, delivered) {
        return refused(
            operations,
            target,
            marker_kind,
            reason,
            delivered,
            file_roots,
        );
    }
    attach(delivered.to_string_lossy().into_owned())
}

/// Parse `[KIND:path]` markers: the text with them removed, the attachments, the refusals. Markers
/// are independent, so one refusal costs neither the others nor the text.
fn parse_attachment_markers(
    operations: &dyn Operations,
    staging: &dyn Staging,
    message: &str,
    file_roots: &[PathBuf],
    limits: TransferLimits,
) -> (String, Vec<TelegramAttachment>, Vec<RefusedMarker>) {
    let mut attachments: Vec<TelegramAttachment> = Vec::new();
    let mut refusals: Vec<RefusedMarker> = Vec::new();
    let mut repairs: Vec<MarkerRepair> = Vec::new();

    let cleaned = MEDIA_MARKER_RE
        .replace_all(message, |caps: &regex::Captures| {
            let (marker_kind, path) = parse_media_marker(caps);
            match marker_outcome(
                operations,
                staging,
                marker_kind,
                path.trim(),
                file_roots,
                limits,
            ) {
                MarkerOutcome::Literal => caps.get_match().as_str().to_string(),
                MarkerOutcome::Attach { target, repair } => {
                    repairs.extend(repair);
                    if !already_attached(&attachments, Path::new(&target)) {
                        attachments.push(TelegramAttachment {
                            kind: TelegramAttachmentKind::from(marker_kind),
                            target,
                        });
                    }
                    String::new()
                }
                MarkerOutcome::Refuse(notice) => {
                    refusals.push(notice);
                    String::new()
                }
            }
        })
        .to_string();

    let mut recorded: HashSet<PathBuf> = HashSet::new();
    for repair in repairs {
        let key = canonical_or_self(&repair.repaired);
        if already_attached(&attachments, &repair.repaired) && recorded.insert(key) {
            record_marker_repair(operations, &repair.written, &repair.repaired, file_roots);
        }
    }

    (cleaned.trim().to_string(), attachments, refusals)
}

/// Whether this message already delivers `target`, compared on the file: `[FILE:…]` carries a
/// canonical path while the media kinds carry the resolved one, so their texts would look like two
/// files.
fn already_attached(attachments: &[TelegramAttachment], target: &Path) -> bool {
    let key = canonical_or_self(target);
    attachments
        .iter()
        .any(|attachment| canonical_or_self(Path::new(&attachment.target)) == key)
}

pub(crate) const CLOUD_API_BASE: &str = "https://api.telegram.org";

/// The base in force and whether it is the local relay's — limits, hand-over and unbounded
/// transfers differ. `None` while the local mode has no endpoint: no listener may run.
fn serving(services: &ChannelServices) -> Option<(String, bool)> {
    match services.relay.mode() {
        RelayMode::Platform => Some((CLOUD_API_BASE.to_string(), false)),
        RelayMode::Local => services.relay.address().map(|base| (base, true)),
    }
}

/// What one transfer may be in the mode in force: the cloud caps 20 MB down and 50 MB up, the local
/// server uncaps downloads and accepts 2000 MB up. Every refusal quotes the limit that applies.
#[derive(Clone, Copy, Debug)]
struct TransferLimits {
    download: Option<u64>,
    upload: u64,
    request: Option<Duration>,
}

/// The total bound on one local transfer: no real file fails on it, a hung socket ends.
const LOCAL_TRANSFER_BOUND: Duration = Duration::from_hours(24);

impl TransferLimits {
    const CLOUD: Self = Self {
        download: Some(TELEGRAM_MAX_FILE_DOWNLOAD_BYTES),
        upload: TELEGRAM_CLOUD_MAX_UPLOAD_BYTES,
        request: Some(MEDIA_TRANSFER_TIMEOUT),
    };

    /// The local server's limits: no download cap, 2000 MB up, no request bound.
    const LOCAL: Self = Self {
        download: None,
        upload: TELEGRAM_LOCAL_MAX_UPLOAD_BYTES,
        request: None,
    };

    fn request_bound(self) -> Duration {
        self.request.unwrap_or(LOCAL_TRANSFER_BOUND)
    }
}

/// The URL of a Bot API method: it carries the bot token, so every error derived from a request to
/// it must have its URL stripped (`reqwest::Error::without_url`) before it is logged or returned.
fn bot_api_url(api_base: &str, token: &str, method: &str) -> String {
    format!("{api_base}/bot{token}/{method}")
}

/// What a refused `getMe` starts with when the platform rejected the token rather than failing to
/// answer.
pub(crate) const REJECTED_TOKEN_PREFIX: &str = "Telegram rejected the bot token — ";

/// The `getMe` answer for `token`: validating a token and naming its account are one call, and the
/// intake keys on the account, so a rotated token still recovers.
async fn get_me(
    client: &reqwest::Client,
    api_base: &str,
    token: &str,
) -> anyhow::Result<serde_json::Value> {
    let response = client
        .get(bot_api_url(api_base, token, "getMe"))
        .send()
        .await
        // The URL carries the token, so it is never part of the error: this text reaches the log
        // store as a failed call's reason, where a credential may not be read back from.
        .map_err(|e| anyhow::anyhow!("Failed to reach Telegram API: {}", e.without_url()))?;
    let status = response.status();
    let data: serde_json::Value = match response.json().await {
        Ok(data) => data,
        // Same rule: a decode error carries the request's URL, which is the token's own path.
        Err(err) => anyhow::bail!(
            "Failed to parse Telegram API response: {}",
            err.without_url()
        ),
    };
    if !status.is_success() || data["ok"].as_bool() != Some(true) {
        let desc = data["description"].as_str().unwrap_or("unknown error");
        anyhow::bail!("{REJECTED_TOKEN_PREFIX}{desc}");
    }
    Ok(data)
}

/// The bot a token belongs to: the platform's `getMe` answer, read once and passed on as itself.
#[derive(Debug)]
pub(crate) struct BotIdentity {
    pub id: i64,
    pub username: Option<String>,
}

#[must_use]
pub(crate) fn describe_identity(bot: &BotIdentity) -> String {
    match &bot.username {
        Some(username) => format!("@{username} (id {})", bot.id),
        None => format!("id {}", bot.id),
    }
}

/// The config keys this channel owns: the bot token.
const CREDENTIAL_KEYS: &[&str] = &["telegram_bot_token"];

/// Check a bot token and name its bot, empty when the mode serves no endpoint yet — a save stays
/// possible, the token field may be what fixes the bot.
async fn describe_token(services: &ChannelServices, token: &str) -> anyhow::Result<String> {
    Ok(TelegramChannel::validate_token(services, token)
        .await?
        .map(|bot| describe_identity(&bot))
        .unwrap_or_default())
}

/// This channel's claim on the bot token: the key it owns and the check a saved value passes.
/// Handed over at boot, before any listener exists.
#[must_use]
pub(crate) fn credential_claim(services: ChannelServices) -> CredentialOwner {
    CredentialOwner::new(NAME, CREDENTIAL_KEYS, move |value| {
        let services = services.clone();
        Box::pin(async move { describe_token(&services, &value).await })
    })
}

/// How the product builds this channel: the one entry the composition root registers. `Err` while
/// the local mode has no endpoint yet — then no listener may run — and with no credential.
pub(crate) fn build(services: ChannelServices) -> anyhow::Result<std::sync::Arc<dyn Channel>> {
    let channel = TelegramChannel::from_services(services).ok_or_else(|| {
        anyhow::anyhow!(
            "the local Telegram Bot API server has no endpoint yet — the listener cannot start"
        )
    })?;
    Ok(std::sync::Arc::new(channel))
}

/// Serve this channel for the process's life: the relay is prepared first, because a local-mode
/// listener's base is known only once the relay runs.
pub(crate) async fn serve(tx: tokio::sync::mpsc::Sender<ChannelMessage>) {
    use crate::telegram_bot_api::Boot;

    let Some(services) = crate::channels::lifecycle::try_services() else {
        tracing::warn!("the channel services are not installed — no listener starts");
        return;
    };
    if services.credential.value().is_none() {
        tracing::info!("No Telegram bot token configured — running in dashboard-only mode");
        return;
    }

    match crate::telegram_bot_api::prepare_for_boot().await {
        Boot::Start => {}
        Boot::Running => {
            tracing::info!("Telegram channel already started by the resumed switch");
            return;
        }
        Boot::Waiting => {
            tracing::warn!(
                "Telegram: the local Bot API server is not ready — the bot connects once it is"
            );
            return;
        }
    }

    crate::channels::lifecycle::run(NAME, tx).await;
}

/// The bot a token belongs to at `api_base`: its id and username.
async fn bot_account(
    http: &dyn OutboundHttp,
    api_base: &str,
    token: &str,
) -> anyhow::Result<BotIdentity> {
    let client = http.client(std::time::Duration::from_secs(10));
    let data = get_me(&client, api_base, token).await?;
    let id = data["result"]["id"]
        .as_i64()
        .ok_or_else(|| anyhow::anyhow!("the Bot API named no bot account"))?;
    Ok(BotIdentity {
        id,
        username: data["result"]["username"].as_str().map(str::to_string),
    })
}

/// Cloud download cap, recorded on each inbound message as the [`ChannelMessage::attachment_limit`]
/// the enrichment gate reads.
pub(crate) const TELEGRAM_MAX_FILE_DOWNLOAD_BYTES: u64 = 20 * 1024 * 1024;

const TELEGRAM_CLOUD_MAX_UPLOAD_BYTES: u64 = 50 * 1024 * 1024;

const TELEGRAM_LOCAL_MAX_UPLOAD_BYTES: u64 = 2000 * 1024 * 1024;

/// A byte cap as whole MB, derived from the cap so notices cannot drift.
fn mb(bytes: u64) -> u64 {
    bytes / (1024 * 1024)
}

/// User-facing reason when a declared size exceeds the inbound limit, `None` when it fits.
#[must_use]
fn declared_size_refusal(limits: TransferLimits, size: u64) -> Option<String> {
    let download = limits.download?;
    (size > download).then(|| telegram_download_limit_reason(download))
}

/// User-facing reason when a declared size exceeds the cloud's bot-download limit.
fn telegram_download_limit_reason(download: u64) -> String {
    format!(
        "Telegram only lets the bot download files up to {} MB",
        mb(download)
    )
}

/// Names no figure, so it cannot drift from [`TELEGRAM_MAX_FILE_DOWNLOAD_BYTES`].
fn transfer_refused_reason(limits: TransferLimits) -> &'static str {
    if limits.download.is_some() {
        "Telegram refused the transfer (it may exceed what the bot can download)"
    } else {
        "Telegram refused the transfer"
    }
}

/// Reason when the download hit [`MEDIA_TRANSFER_TIMEOUT`]: stopped on this side.
const ATTACHMENT_DOWNLOAD_TIMEOUT_REASON: &str = "the download took too long and was stopped";

/// Reason when the connection failed before any answer — this side's failure too.
const ATTACHMENT_DOWNLOAD_FAILED_REASON: &str = "the connection to Telegram failed";

const LOCAL_FILE_MISSING_REASON: &str =
    "the local Bot API server did not hand the file over — it is not on this machine";

const LOCAL_FILE_OUTSIDE_REASON: &str =
    "the local Bot API server handed over a file that is not its own";

/// How long a hand-over may take in total — the whole wait, not a pause; only one that never
/// reaches the declared size is refused.
const LOCAL_HANDOVER_WAIT: Duration = Duration::from_mins(30);

/// A file that takes longer to appear is a broken answer, not a slow transfer.
const LOCAL_HANDOVER_APPEAR: Duration = Duration::from_mins(1);

const TELEGRAM_LOOKUP_REFUSED_REASON: &str = "Telegram could not provide the file";

/// The agent-facing outcome when the transport never handed the file over.
const NOT_RECEIVED: &str = "not received";

const NOT_STORED: &str = "could not be stored";

const ATTACHMENT_DIR_REFUSED_REASON: &str =
    "the local temp directory for the file could not be created";

const ATTACHMENT_SAVE_REFUSED_REASON: &str = "the file could not be saved locally";

/// An outbound file over the upload limit. Its text names the limit and nothing else, so it is safe
/// to render.
#[derive(Debug)]
struct UploadTooLarge {
    size: u64,
    max: u64,
}

fn upload_too_large(err: &anyhow::Error) -> Option<&UploadTooLarge> {
    err.chain()
        .find_map(|cause| cause.downcast_ref::<UploadTooLarge>())
}

impl std::fmt::Display for UploadTooLarge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "it is {} MB, larger than the {} MB limit.",
            self.size.div_ceil(1024 * 1024),
            mb(self.max)
        )
    }
}

impl std::error::Error for UploadTooLarge {}

/// Reason when the transport failed to deliver a local file. Static: the error embeds the URL,
/// which carries the token.
const ATTACHMENT_UPLOAD_FAILED_REASON: &str = "the upload failed.";

/// Reason when an addressed attachment never arrived. Static for the same reason.
const ATTACHMENT_FETCH_FAILED_REASON: &str = "it could not be fetched or sent.";

/// The local server's hand-over produced no usable file: one variant per fault.
#[derive(Debug)]
enum LocalHandOver {
    /// It named no path on this machine, or one that is not there — an unresolvable hand-over root
    /// too.
    Missing,
    Outside,
    Incomplete {
        got: u64,
        expected: u64,
    },
}

impl LocalHandOver {
    fn reason(&self) -> String {
        match self {
            Self::Missing => LOCAL_FILE_MISSING_REASON.to_string(),
            Self::Outside => LOCAL_FILE_OUTSIDE_REASON.to_string(),
            Self::Incomplete { got, expected } => local_file_incomplete_reason(*got, *expected),
        }
    }
}

impl std::fmt::Display for LocalHandOver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.reason())
    }
}

impl std::error::Error for LocalHandOver {}

/// Reason when the hand-over stored fewer bytes than declared; both counts are in the sentence.
fn local_file_incomplete_reason(got: u64, expected: u64) -> String {
    format!(
        "the local Bot API server handed over {got} of {expected} bytes — the transfer did not finish"
    )
}

/// Wait for a handed-over path to reach the declared size: completeness is decided by size, never
/// by a pause. With no declared size, a size that stops changing is all the evidence.
async fn wait_for_hand_over(path: &Path, expected: Option<u64>) -> anyhow::Result<()> {
    let started = tokio::time::Instant::now();
    let mut previous: Option<u64> = None;
    loop {
        let size = tokio::fs::metadata(path)
            .await
            .ok()
            .filter(std::fs::Metadata::is_file)
            .map(|meta| meta.len());
        match (size, expected) {
            (Some(size), Some(expected)) if size >= expected => return Ok(()),
            // Nothing to compare against: a size that no longer changes is all the evidence.
            (Some(size), None) if previous == Some(size) => return Ok(()),
            _ => {}
        }
        let bound = if size.is_some() {
            LOCAL_HANDOVER_WAIT
        } else {
            LOCAL_HANDOVER_APPEAR
        };
        if started.elapsed() >= bound {
            return Err(match (size, expected) {
                // There but short is an unfinished transfer; never there names nothing.
                (Some(size), Some(expected)) => LocalHandOver::Incomplete {
                    got: size,
                    expected,
                },
                _ => LocalHandOver::Missing,
            }
            .into());
        }
        previous = size;
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
}

/// The user-facing reason for a failed inbound download: a local write failure is storage, only
/// what Telegram answered is a refusal, and no answer at all is this side's failure.
fn download_failure_reason(error: &anyhow::Error, limits: TransferLimits) -> String {
    // The transport first: a `reqwest` error wraps the socket's own io error, so testing io first
    // would report a broken connection as a local write failure.
    if let Some(e) = error
        .chain()
        .find_map(|cause| cause.downcast_ref::<reqwest::Error>())
    {
        let reason = if e.is_timeout() {
            ATTACHMENT_DOWNLOAD_TIMEOUT_REASON
        } else {
            ATTACHMENT_DOWNLOAD_FAILED_REASON
        };
        return reason.to_string();
    }
    if error
        .chain()
        .any(|cause| cause.downcast_ref::<std::io::Error>().is_some())
    {
        return ATTACHMENT_SAVE_REFUSED_REASON.to_string();
    }
    error
        .chain()
        .find_map(|cause| cause.downcast_ref::<LocalHandOver>())
        .map_or_else(
            || transfer_refused_reason(limits).to_string(),
            LocalHandOver::reason,
        )
}

enum ChatMenuState {
    /// Last successfully registered command payload (`None` = never registered).
    Registered(Option<String>),
    /// One refresh owns the chat's menu; `dirty` marks another refresh that arrived meanwhile, so
    /// the owner runs once more with the newest menu.
    InFlight { dirty: bool },
}

pub struct TelegramChannel {
    bot_token: String,
    http_client: reqwest::Client,
    local_transfer_client: reqwest::Client,
    /// The client a fetched address runs on: no redirects of its own (the SSRF guard screens each
    /// hop) and the same day-long bound.
    fetch_client: reqwest::Client,

    /// Cancelling this stops only this channel's listener, not the whole application.
    cancel: std::sync::Arc<tokio_util::sync::CancellationToken>,

    api_base: String,
    /// Fixed at build — a moved relay is followed by rebuilding the listener, not by this field.
    /// Whether that base is the local server's — its limits, hand-over and transfers differ. Not
    /// `api_base != CLOUD_API_BASE`, so a channel pointed at its own endpoint in a check is still a
    /// cloud channel.
    local: bool,
    services: ChannelServices,
    /// The claim this listener's rows are recorded under; the listener that replaces it takes over.
    intake_claim: std::sync::Arc<str>,
    listener_running: std::sync::Arc<std::sync::atomic::AtomicBool>,
    listener_stopped: std::sync::Arc<tokio::sync::Notify>,

    /// The messages this listener is preparing now, held until the collector takes them.
    preparations: std::sync::Arc<crate::channels::telegram::group::Preparations>,

    /// Per-chat command-menu state: change detection plus in-flight coalescing, so a flood does not
    /// trip Telegram's rate limiting. Fail-open.
    menu_cache: std::sync::Arc<std::sync::Mutex<std::collections::HashMap<String, ChatMenuState>>>,

    #[cfg(test)]
    windows: crate::channels::telegram::group::Windows,
    /// How long this listener pauses after an unrecorded poll — [`RECORD_FAILURE_BACKOFF`],
    /// shortened by a check. Absent from a production build.
    #[cfg(test)]
    record_failure_backoff: Duration,
    /// How often the processor takes held events up again — [`HELD_RETRY_INTERVAL`], shortened by a
    /// check. Absent from a production build.
    #[cfg(test)]
    held_retry_interval: Duration,
}

fn extract_chat_context(message: &serde_json::Value) -> Option<(String, String)> {
    let chat_id = message.get("chat")?.get("id")?.as_i64()?.to_string();
    let thread_id = message
        .get("message_thread_id")
        .and_then(serde_json::Value::as_i64)
        .map(|id| id.to_string());
    let reply_target = match &thread_id {
        Some(tid) => format!("{chat_id}:{tid}"),
        None => chat_id.clone(),
    };
    Some((chat_id, reply_target))
}

fn set_thread_id_on_json(body: &mut serde_json::Value, thread_id: Option<&str>) {
    if let Some(tid) = thread_id {
        body["message_thread_id"] = serde_json::Value::String(tid.to_string());
    }
}

fn parse_recipient(recipient: &str) -> (&str, Option<&str>) {
    match recipient.split_once(':') {
        Some((chat, thread)) => (chat, Some(thread)),
        None => (recipient, None),
    }
}

/// Authorize an event by the identity of the person it came from, and derive the reply context it
/// arrived in.
///
/// `sender_source` is where Telegram presents the sender — the message, or the `callback_query` for
/// a press, so a keyboard on a chat-attributed message still authorizes the presser. `Err` is the
/// account lookup failing, which must not become a refusal.
async fn resolve_authorized_sender(
    accounts: &dyn Accounts,
    sender_source: &serde_json::Value,
    chat_source: &serde_json::Value,
) -> anyhow::Result<Option<(String, String, String)>> {
    // Authorization keys on the person: a number first, which survives a rename or a dropped
    // nickname, then the nickname. The chat only supplies the address.
    let Some(sender) = telegram_sender_person(sender_source) else {
        return Ok(None);
    };
    let Some((chat_id, reply_target)) = extract_chat_context(chat_source) else {
        return Ok(None);
    };
    let identity = SenderIdentity::new(sender.numeric_id, sender.nickname);
    let Some(user_name) = accounts
        .resolve_sender(NAME, &identity, &reply_target)
        .await?
    else {
        return Ok(None);
    };
    Ok(Some((user_name, chat_id, reply_target)))
}

fn parse_markdown_link(text: &str, i: usize) -> Option<(&str, &str, usize)> {
    let after_open = text.get(i..)?.strip_prefix('[')?;
    let bracket_end = after_open.find(']')?;
    let label = &after_open[..bracket_end];
    let after_bracket = i + bracket_end + 2;
    let after_url_open = text.get(after_bracket..)?.strip_prefix('(')?;
    let url = &after_url_open[..after_url_open.find(')')?];
    if !is_http_url(url) || is_marker_label(label) {
        return None;
    }
    Some((label, url, after_bracket + url.len() + 2))
}

/// True when a bracketed label names a media marker rather than prose: a known [`MediaMarkerKind`]
/// in any casing. Such a marker followed by a parenthesised URL is delivery scaffolding — an anchor
/// would fabricate a link out of it.
fn is_marker_label(label: &str) -> bool {
    let Some((kind, _)) = label.split_once(':') else {
        return false;
    };
    MediaMarkerKind::iter().any(|marker| marker.token().eq_ignore_ascii_case(kind))
}

/// Prefix of the anchor `render_inline` emits, shared with [`render_if_link`].
const ANCHOR_PREFIX: &str = "<a href=\"";

fn render_if_link(text: &str) -> Option<String> {
    let rendered = render_inline(text);
    rendered.contains(ANCHOR_PREFIX).then_some(rendered)
}

/// If `text[i..]` starts with `delim`, render the content inside `<tag>`, advance `i` and return
/// `true`; `false` when `delim` is missing or the content empty, so `****` is no span.
fn try_format_inline(
    text: &str,
    i: &mut usize,
    out: &mut String,
    delim: &str,
    tag: &str,
    linkify: bool,
) -> bool {
    if text[*i..].starts_with(delim) {
        let content_start = *i + delim.len();
        if let Some(end) = text[content_start..].find(delim)
            && end > 0
        {
            let inner = &text[content_start..content_start + end];
            if linkify && let Some(rendered) = render_if_link(inner) {
                out.push_str(&rendered);
            } else {
                let _ = write!(out, "<{tag}>{}</{tag}>", escape_html(inner));
            }
            *i += delim.len() * 2 + end;
            return true;
        }
    }
    false
}

fn render_inline(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    while i < len {
        if try_format_inline(text, &mut i, &mut out, "**", "b", true) {
            continue;
        }
        if try_format_inline(text, &mut i, &mut out, "__", "b", true) {
            continue;
        }
        if (i == 0 || bytes[i - 1] != b'*')
            && try_format_inline(text, &mut i, &mut out, "*", "i", true)
        {
            continue;
        }
        // Inline code: guard the second backtick of a fence; never linkify.
        if (i == 0 || bytes[i - 1] != b'`')
            && try_format_inline(text, &mut i, &mut out, "`", "code", false)
        {
            continue;
        }
        if bytes[i] == b'['
            && let Some((label, url, next)) = parse_markdown_link(text, i)
        {
            let _ = write!(
                out,
                "{ANCHOR_PREFIX}{}\">{}</a>",
                escape_html(url),
                escape_html(label)
            );
            i = next;
            continue;
        }
        if try_format_inline(text, &mut i, &mut out, "~~", "s", true) {
            continue;
        }
        let ch = text[i..].chars().next().unwrap();
        push_escaped(ch, &mut out);
        i += ch.len_utf8();
    }
    out
}

/// Convert the model's Markdown subset to Telegram's HTML parse_mode. Fences are read first, so
/// their content is never interpreted.
fn markdown_to_telegram_html(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_code_block = false;
    let mut code_buf = String::new();

    for line in text.split('\n') {
        let trimmed = line.trim_start();

        if trimmed.starts_with("```") {
            if in_code_block {
                in_code_block = false;
                let escaped = escape_html(code_buf.trim_end_matches('\n'));
                let _ = writeln!(out, "<pre><code>{escaped}</code></pre>");
            } else {
                in_code_block = true;
            }
            code_buf.clear();
            continue;
        }

        if in_code_block {
            code_buf.push_str(line);
            code_buf.push('\n');
            continue;
        }

        if trimmed == "<blockquote>" || trimmed == "</blockquote>" {
            out.push_str(trimmed);
            out.push('\n');
            continue;
        }

        let stripped = line.trim_start_matches('#');
        let header_level = line.len() - stripped.len();
        if header_level > 0 && stripped.starts_with(' ') {
            let title = stripped.trim();
            match render_if_link(title) {
                Some(rendered) => {
                    let _ = writeln!(out, "{rendered}");
                }
                None => {
                    let _ = writeln!(out, "<b>{}</b>", escape_html(title));
                }
            }
            continue;
        }

        out.push_str(&render_inline(line));
        out.push('\n');
    }

    if in_code_block && !code_buf.is_empty() {
        let _ = writeln!(
            out,
            "<pre><code>{}</code></pre>",
            escape_html(code_buf.trim_end())
        );
    }

    out.trim_end_matches('\n').to_string()
}

fn strip_html_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while let Some(open) = s[i..].find('<').map(|o| i + o) {
        out.push_str(&s[i..open]);
        let Some(gt) = tag_end(s, open) else {
            return out;
        };
        i = gt + 1;
    }
    out.push_str(&s[i..]);
    out
}

/// Decode HTML entities (`&#39;`) before markdown→HTML, so they are not escaped twice.
fn to_telegram_html(text: &str) -> String {
    markdown_to_telegram_html(&decode_html_entities(text))
}

/// Prefix of the `[Forwarded from …]` attribution. The fact behind it is the message's `forwarded`
/// flag — never this text.
const FORWARD_ATTRIBUTION_PREFIX: &str = "[Forwarded from ";

struct Forward {
    /// Whether any forward field is set: an origin the product cannot name is still forwarded.
    forwarded: bool,
    prefix: Option<String>,
}

/// A chunked text send that failed after some chunks landed: the error plus what the platform
/// accepted, so the caller can still record those deliveries.
#[derive(Debug)]
struct PartialSendFailure {
    error: anyhow::Error,
    deliveries: Vec<DeliveryRef>,
}

impl std::fmt::Display for PartialSendFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.error, f)
    }
}

impl TelegramChannel {
    #[must_use]
    fn new_with(
        bot_token: String,
        api_base: String,
        local: bool,
        services: ChannelServices,
    ) -> Self {
        Self {
            bot_token,
            api_base,
            local,
            http_client: services.http.client(Duration::from_mins(1)),
            local_transfer_client: services.http.client(LOCAL_TRANSFER_BOUND),
            fetch_client: services.http.client_without_redirects(LOCAL_TRANSFER_BOUND),
            cancel: std::sync::Arc::new(tokio_util::sync::CancellationToken::new()),
            intake_claim: std::sync::Arc::from(services.intake.new_claim()),
            services,
            listener_running: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            listener_stopped: std::sync::Arc::new(tokio::sync::Notify::new()),
            preparations: std::sync::Arc::new(crate::channels::telegram::group::Preparations::new()),
            menu_cache: std::sync::Arc::new(
                std::sync::Mutex::new(std::collections::HashMap::new()),
            ),
            #[cfg(test)]
            windows: crate::channels::telegram::group::Windows::default(),
            #[cfg(test)]
            record_failure_backoff: RECORD_FAILURE_BACKOFF,
            #[cfg(test)]
            held_retry_interval: HELD_RETRY_INTERVAL,
        }
    }

    #[cfg(test)]
    #[must_use]
    fn for_test(bot_token: String, api_base: String, services: ChannelServices) -> Self {
        Self::new_with(bot_token, api_base, false, services)
    }

    #[cfg(test)]
    #[must_use]
    fn with_windows(mut self, windows: crate::channels::telegram::group::Windows) -> Self {
        self.windows = windows;
        self
    }

    #[cfg(test)]
    #[must_use]
    fn with_record_failure_backoff(mut self, pause: Duration) -> Self {
        self.record_failure_backoff = pause;
        self
    }

    #[cfg(test)]
    #[must_use]
    fn with_held_retry_interval(mut self, interval: Duration) -> Self {
        self.held_retry_interval = interval;
        self
    }

    /// The channel the configured mode serves, or `None` while the local mode has no endpoint or
    /// has no credential.
    #[must_use]
    pub(crate) fn from_services(services: ChannelServices) -> Option<Self> {
        let token = services.credential.value()?;
        let (base, local) = serving(&services)?;
        Some(Self::new_with(token, base, local, services))
    }

    fn transfer_client(&self) -> &reqwest::Client {
        if self.local {
            &self.local_transfer_client
        } else {
            &self.http_client
        }
    }

    /// `request` under the transport's own bound: the cloud's, or none in local mode, where the
    /// client's day-long bound ends a hung socket.
    fn with_transfer_bound(&self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match self.limits().request {
            Some(timeout) => request.timeout(timeout),
            None => request,
        }
    }

    fn limits(&self) -> TransferLimits {
        if self.local {
            TransferLimits::LOCAL
        } else {
            TransferLimits::CLOUD
        }
    }

    pub(crate) fn running(&self) -> bool {
        self.listener_running
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Wait, briefly, for this channel's listener frame to end — what a replacement asks before
    /// taking over what the frame left behind. Past the bound it may see events twice.
    async fn wait_stopped(&self) {
        // Enrolled before the check: `notify_waiters` wakes only registered waiters, so a stop
        // landing in between would be missed and the wait would sit out the whole bound.
        let mut stopped = std::pin::pin!(self.listener_stopped.notified());
        stopped.as_mut().enable();
        if !self.running() {
            return;
        }
        if tokio::time::timeout(LISTENER_STOP_WAIT, stopped)
            .await
            .is_err()
        {
            tracing::warn!("Telegram listener: the replaced listener did not stop in time");
        }
    }

    /// A pause that a stop ends early, so a contended store, a network backoff or a handshake retry
    /// cannot hold a token change, drain or shutdown up.
    async fn intake_pause(&self, duration: Duration) {
        tokio::select! {
            () = self.cancel.cancelled() => {}
            () = self.services.wind_down.pause(duration) => {}
        }
    }

    /// Dismiss the loading spinner. Errors are logged, so a user is never stuck on an infinite
    /// spinner.
    async fn answer_callback_query(&self, callback_query_id: &str) {
        let body = serde_json::json!({
            "callback_query_id": callback_query_id,
        });
        if let Err((status, error)) = self
            .post_telegram_json("answerCallbackQuery", body, "answerCallbackQuery error")
            .await
        {
            tracing::warn!(
                callback_query_id = %callback_query_id,
                status = %status,
                error = %error,
                "answerCallbackQuery failed"
            );
        }
    }

    async fn parse_callback_query(
        &self,
        cq: &serde_json::Value,
    ) -> anyhow::Result<Option<ChannelMessage>> {
        let Some(data) = cq.get("data").and_then(serde_json::Value::as_str) else {
            return Ok(None);
        };
        let Some(msg) = cq.get("message") else {
            return Ok(None);
        };

        // Auth is clicker-based (cq.from), never msg author; chat_id/message_id locate the pressed
        // message.
        let Some((user_name, chat_id, reply_target)) =
            resolve_authorized_sender(self.services.accounts.as_ref(), cq, msg).await?
        else {
            tracing::debug!(
                "Telegram: ignoring callback query from unknown user '{}'",
                extract_sender_user_name(cq)
            );
            return Ok(None);
        };

        let message_id = msg
            .get("message_id")
            .and_then(serde_json::Value::as_i64)
            .unwrap_or(0);
        let ctx = MessageContext {
            user_name,
            chat_id,
            message_id,
            reply_target,
            reply_reference: None,
            reply_to_message_id: None,
            forward_prefix: None,
            forwarded: false,
            update_date: None,
        };
        Ok(Some(ctx.into_channel_message(data.to_string())))
    }

    fn extract_update_message_target(update: &serde_json::Value) -> Option<(String, i64)> {
        let message = update.get("message")?;
        let chat_id = extract_chat_context(message)?.0;
        let message_id = message
            .get("message_id")
            .and_then(serde_json::Value::as_i64)?;
        Some((chat_id, message_id))
    }

    /// Sender info, the allow check, chat/message/thread ids and the reply target. `Ok(None)` for a
    /// sender this product does not serve.
    async fn extract_message_context(
        &self,
        message: &serde_json::Value,
    ) -> anyhow::Result<Option<MessageContext>> {
        let Some((user_name, chat_id, reply_target)) =
            resolve_authorized_sender(self.services.accounts.as_ref(), message, message).await?
        else {
            return Ok(None);
        };

        let message_id = message
            .get("message_id")
            .and_then(serde_json::Value::as_i64)
            .unwrap_or(0);
        let forward = Self::forward(message);
        Ok(Some(MessageContext {
            user_name,
            chat_id,
            message_id,
            reply_target,
            reply_reference: build_reply_reference(message),
            reply_to_message_id: message
                .get("reply_to_message")
                .and_then(|reply| reply.get("message_id"))
                .and_then(serde_json::Value::as_i64),
            forward_prefix: forward.prefix,
            forwarded: forward.forwarded,
            update_date: message.get("date").and_then(serde_json::Value::as_i64),
        }))
    }

    fn try_add_ack_reaction_nonblocking(&self, chat_id: String, message_id: i64) {
        let client = self.http_client().clone();
        let url = self.api_url("setMessageReaction");
        let body = serde_json::json!({
            "chat_id": &chat_id,
            "message_id": message_id,
            "reaction": [{"type": "emoji", "emoji": "👀"}]
        });
        let http = std::sync::Arc::clone(&self.services.http);

        tokio::spawn(async move {
            let response = match client.post(&url).json(&body).send().await {
                Ok(resp) => resp,
                Err(err) => {
                    tracing::warn!(
                        "Telegram: failed to add ACK reaction to chat_id={chat_id}, message_id={message_id}: {}",
                        err.without_url()
                    );
                    return;
                }
            };

            if !response.status().is_success() {
                let status = response.status();
                let err_body = http.error_body(response, "ACK reaction error").await;
                tracing::warn!(
                    "Telegram: add ACK reaction failed for chat_id={chat_id}, message_id={message_id}: status={status}, body={err_body}"
                );
            }
        });
    }

    const fn http_client(&self) -> &reqwest::Client {
        &self.http_client
    }

    fn api_url(&self, method: &str) -> String {
        bot_api_url(&self.api_base, &self.bot_token, method)
    }

    /// Signal this channel's listener to stop, leaving the global token and others alone.
    fn cancel_own(&self) {
        self.cancel.cancel();
    }

    /// Clear the bot's default command menu and refresh every known chat's per-chat menu, in a
    /// task of its own so a menu that cannot be published never holds the poll loop. The task
    /// stops with the channel's cancellation.
    fn refresh_command_menus(&self) {
        let client = self.http_client().clone();
        let delete_url = self.api_url("deleteMyCommands");
        let api_base = self.api_base.clone();
        let bot_token = self.bot_token.clone();
        let cache = std::sync::Arc::clone(&self.menu_cache);
        let cancel = std::sync::Arc::clone(&self.cancel);
        let services = self.services.clone();
        tokio::spawn(async move {
            let default_clear = clear_default_menu(&client, &delete_url, &cancel);
            let chat_refresh = async {
                let mut chat_ids = HashSet::new();
                for address in services.accounts.known_addresses(NAME).await {
                    let (chat_id, _) = parse_recipient(&address);
                    chat_ids.insert(chat_id.to_string());
                }
                for chat_id in chat_ids {
                    if cancel.is_cancelled() {
                        break;
                    }
                    refresh_chat_menu(
                        &services, &client, &api_base, &bot_token, &cache, &chat_id, &cancel,
                    )
                    .await;
                }
            };
            tokio::join!(default_clear, chat_refresh);
        });
    }

    /// Spawn a per-user command-menu refresh after every outbound message. Fire-and-forget and
    /// fail-open.
    fn spawn_menu_refresh(&self, chat_id: &str) {
        {
            let mut cache = self.menu_cache.lock().unwrap_poison();
            if let Some(ChatMenuState::InFlight { .. }) = cache.get(chat_id) {
                cache.insert(chat_id.to_string(), ChatMenuState::InFlight { dirty: true });
                return;
            }
        }
        let bot_token = self.bot_token.clone();
        let api_base = self.api_base.clone();
        let http_client = self.http_client.clone();
        let cache = std::sync::Arc::clone(&self.menu_cache);
        let cancel = std::sync::Arc::clone(&self.cancel);
        let services = self.services.clone();
        let chat_id = chat_id.to_string();
        tokio::spawn(async move {
            refresh_chat_menu(
                &services,
                &http_client,
                &api_base,
                &bot_token,
                &cache,
                &chat_id,
                &cancel,
            )
            .await;
        });
    }

    /// Validate a bot token against the API the current mode serves, and name its bot. No fallback
    /// to the cloud: a token-bearing cloud request logs the bot back in there and splits its
    /// updates. With no published endpoint nothing is checked — a save must stay possible — so
    /// `None` means "asked nothing", never "refused".
    pub(crate) async fn validate_token(
        services: &ChannelServices,
        token: &str,
    ) -> anyhow::Result<Option<BotIdentity>> {
        if token.trim().is_empty() {
            anyhow::bail!("Telegram bot token is empty");
        }
        let Some((base, _)) = serving(services) else {
            tracing::info!(
                "Telegram: the local server has no endpoint yet, so the token is kept unchecked"
            );
            return Ok(None);
        };
        bot_account(&*services.http, &base, token).await.map(Some)
    }

    pub(crate) async fn probe_bot(
        http: &dyn OutboundHttp,
        api_base: &str,
        token: &str,
    ) -> anyhow::Result<i64> {
        bot_account(http, api_base, token).await.map(|bot| bot.id)
    }

    pub(crate) async fn log_out(
        http: &dyn OutboundHttp,
        api_base: &str,
        token: &str,
    ) -> anyhow::Result<()> {
        let client = http.client(std::time::Duration::from_secs(30));
        let response = client
            .post(bot_api_url(api_base, token, "logOut"))
            .send()
            .await
            .map_err(reqwest::Error::without_url)
            .context("the Bot API could not be reached")?;
        let data: serde_json::Value = response.json().await.unwrap_or_default();
        if data["ok"].as_bool() == Some(true) {
            return Ok(());
        }
        let description = data["description"].as_str().unwrap_or("no reason given");
        // Only "already out" counts: a bare `401` is a token the server does not know, and taking
        // it for a completed logOut would record leaving a server the bot is still logged into.
        if description.to_ascii_lowercase().contains("logged out") {
            return Ok(());
        }
        anyhow::bail!("{description}")
    }

    async fn get_file_path(&self, file_id: &str) -> anyhow::Result<(String, Option<u64>)> {
        let url = self.api_url("getFile");
        // A local server answers only once it has the file, so the request carries the mode's own
        // bound: one minute would cut a large fetch off before the transfer was asked for.
        let request = self.with_transfer_bound(
            self.transfer_client()
                .get(&url)
                .query(&[("file_id", file_id)]),
        );
        let resp = request
            .send()
            .await
            .map_err(reqwest::Error::without_url)
            .context("Failed to call Telegram getFile")?;

        let data: serde_json::Value = resp.json().await.map_err(reqwest::Error::without_url)?;
        let result = data
            .get("result")
            .context("Telegram getFile: missing result in response")?;
        let path = result
            .get("file_path")
            .and_then(serde_json::Value::as_str)
            .map(String::from)
            .context("Telegram getFile: missing file_path in response")?;
        let size = result.get("file_size").and_then(serde_json::Value::as_u64);
        Ok((path, size))
    }

    /// Fetch one file into `dest`, streaming on both paths so a multi-gigabyte file is never held
    /// in memory. A local server hands over an absolute path: the copy is confined to the directory
    /// the product gave it.
    async fn download_file(
        &self,
        file_path: &str,
        dest: &Path,
        expected: Option<u64>,
    ) -> anyhow::Result<()> {
        if self.local {
            // A local server has no `/file/…` route: it hands over a path. Anything else is a
            // server failure, reported as that and not as a size refusal.
            let Some(root) = self.services.relay.incoming_dir() else {
                return Err(LocalHandOver::Missing.into());
            };
            let source = Path::new(file_path);
            if !source.is_absolute() {
                return Err(LocalHandOver::Missing.into());
            }
            // Containment first, on the path as named, before any wait: both the configured root
            // and its canonical form count, and the check is lexical because the path may not exist
            // yet.
            let mut roots = vec![root.clone()];
            if let Ok(canonical) = tokio::fs::canonicalize(&root).await {
                roots.push(canonical);
            }
            if !self.services.staging.contains(source, &roots) {
                return Err(LocalHandOver::Outside.into());
            }
            wait_for_hand_over(source, expected).await?;
            let source = tokio::fs::canonicalize(source)
                .await
                .map_err(|_| anyhow::Error::from(LocalHandOver::Missing))?;
            if !self.services.staging.contains(&source, &roots) {
                return Err(LocalHandOver::Outside.into());
            }
            let copied = tokio::fs::copy(&source, dest).await?;
            // What was stored must be whole: a short copy would leave the agent a truncated file
            // and nothing that could ever complete it.
            if let Some(expected) = expected
                && copied < expected
            {
                let _ = tokio::fs::remove_file(dest).await;
                return Err(LocalHandOver::Incomplete {
                    got: copied,
                    expected,
                }
                .into());
            }
            // The server's copy stays: its record still names it as downloaded, so dropping it
            // would make a second `getFile` wait for a file that never appears.
            return Ok(());
        }

        let url = format!("{}/file/bot{}/{file_path}", self.api_base, self.bot_token);
        let request = self.with_transfer_bound(self.transfer_client().get(&url));
        let resp = request
            .send()
            .await
            .map_err(reqwest::Error::without_url)
            .context("Failed to download Telegram file")?;

        if !resp.status().is_success() {
            anyhow::bail!("Telegram file download failed: {}", resp.status());
        }

        stream_capped(resp, dest, self.limits().download, |_, max| {
            anyhow::anyhow!("{}", telegram_download_limit_reason(max))
        })
        .await
    }

    /// The attachment metadata of a message: `document`, `photo` (the last array element, the
    /// highest resolution), `video`, `video_note`, `animation`, `audio` or `voice`; `None` for
    /// text-only and other kinds. `document` is checked first because an animation sets both keys,
    /// `photo` is exclusive with the rest, so it is checked last.
    fn parse_attachment_metadata(message: &serde_json::Value) -> Option<IncomingAttachment> {
        for (key, kind) in [
            ("document", IncomingAttachmentKind::Document),
            ("video", IncomingAttachmentKind::Video),
            ("video_note", IncomingAttachmentKind::Video),
            ("animation", IncomingAttachmentKind::Video),
            ("audio", IncomingAttachmentKind::Audio),
            ("voice", IncomingAttachmentKind::Voice),
        ] {
            if let Some(v) = message.get(key) {
                return Self::build_attachment(v, message, kind);
            }
        }
        if let Some(photos) = message.get("photo").and_then(serde_json::Value::as_array) {
            let best = photos.last()?;
            return Self::build_attachment(best, message, IncomingAttachmentKind::Photo);
        }
        None
    }

    fn build_attachment(
        sub_obj: &serde_json::Value,
        message: &serde_json::Value,
        kind: IncomingAttachmentKind,
    ) -> Option<IncomingAttachment> {
        let file_id = sub_obj.get("file_id")?.as_str()?.to_string();
        let file_name = sub_obj
            .get("file_name")
            .and_then(serde_json::Value::as_str)
            .map(String::from);
        let file_size = sub_obj.get("file_size").and_then(serde_json::Value::as_u64);
        let caption = message
            .get("caption")
            .and_then(serde_json::Value::as_str)
            .map(String::from);
        let mime_type = sub_obj
            .get("mime_type")
            .and_then(serde_json::Value::as_str)
            .map(String::from);
        Some(IncomingAttachment {
            file_id,
            file_name,
            file_size,
            caption,
            kind,
            mime_type,
        })
    }

    /// Parse a message as an attachment: download it into this message's staging directory
    /// (recorded in `attachment_dirs`) and return it. `Ok(None)` when it is no attachment; `Err` is
    /// a read failing, which the caller keeps the event held for. An attachment the bot cannot
    /// retrieve still yields a message, so the caption reaches the agent with the failure in it.
    /// The preparation is marked in [`TelegramChannel::preparations`], so the collector holds that
    /// sender's group.
    async fn try_parse_attachment_message(
        &self,
        ctx: &MessageContext,
        message: &serde_json::Value,
    ) -> anyhow::Result<Option<ChannelMessage>> {
        let Some(attachment) = Self::parse_attachment_metadata(message) else {
            return Ok(None);
        };
        let ctx = ctx.clone();

        let _preparing = self.preparations.begin(&ctx.user_name, &ctx.reply_target);

        // Declared-size gate: a file the mode cannot carry is refused before a transfer is spent on
        // it.
        if let Some(size) = attachment.file_size
            && let Some(reason) = declared_size_refusal(self.limits(), size)
        {
            tracing::info!("Rejecting attachment: declared size {size} bytes ({reason})");
            return Ok(Some(
                self.reject_attachment(ctx, &attachment, None, NOT_RECEIVED, &reason)
                    .await,
            ));
        }

        // The message does not always carry a size; the server's answer does, and the hand-over is
        // checked against it. A transfer failure is the other way a limit shows up — surface it.
        let (tg_file_path, server_size) = match self.get_file_path(&attachment.file_id).await {
            Ok(answer) => answer,
            Err(e) => {
                tracing::warn!("Failed to get attachment file path: {e}");
                return Ok(Some(
                    self.reject_attachment(
                        ctx,
                        &attachment,
                        None,
                        NOT_RECEIVED,
                        TELEGRAM_LOOKUP_REFUSED_REASON,
                    )
                    .await,
                ));
            }
        };
        let expected = attachment.file_size.or(server_size);
        let remote_ext = Path::new(&tg_file_path)
            .extension()
            .and_then(|e| e.to_str());

        // Created up front because the transfer streams into it; a refused transfer takes it with
        // it.
        let staging_dir = self.services.staging.dir_name(&ctx.chat_id, ctx.message_id);
        let save_dir = self.services.staging.root().join(&staging_dir);
        if let Err(e) = tokio::fs::create_dir_all(&save_dir).await {
            tracing::warn!("Failed to create telegram attachment directory: {e}");
            return Ok(Some(
                self.reject_attachment(
                    ctx,
                    &attachment,
                    remote_ext,
                    NOT_STORED,
                    ATTACHMENT_DIR_REFUSED_REASON,
                )
                .await,
            ));
        }

        let local_filename =
            local_attachment_name(&attachment, &ctx.chat_id, ctx.message_id, remote_ext);
        let local_path = save_dir.join(&local_filename);
        if let Err(e) = self
            .download_file(&tg_file_path, &local_path, expected)
            .await
        {
            tracing::warn!("Failed to download attachment: {e}");
            let _ = tokio::fs::remove_dir_all(&save_dir).await;
            let reason = download_failure_reason(&e, self.limits());
            let outcome = if reason == ATTACHMENT_SAVE_REFUSED_REASON {
                NOT_STORED
            } else {
                NOT_RECEIVED
            };
            return Ok(Some(
                self.reject_attachment(ctx, &attachment, remote_ext, outcome, &reason)
                    .await,
            ));
        }

        let mut content = format_attachment_content(
            attachment.kind,
            &local_path,
            attachment.mime_type.as_deref(),
        );
        if let Some(caption) = &attachment.caption
            && !caption.is_empty()
        {
            let _ = write!(content, "\n\n{caption}");
        }

        let msg = ctx.into_attachment_message(content, staging_dir);
        Ok(Some(msg))
    }

    /// `outcome` is [`NOT_RECEIVED`] or [`NOT_STORED`], deciding if the note says the file arrived.
    async fn reject_attachment(
        &self,
        ctx: MessageContext,
        attachment: &IncomingAttachment,
        remote_ext: Option<&str>,
        outcome: &str,
        reason: &str,
    ) -> ChannelMessage {
        let display_name =
            local_attachment_name(attachment, &ctx.chat_id, ctx.message_id, remote_ext);
        let notice = format!("Could not process the file \"{display_name}\": {reason}.");
        let content = attachment_rejection_content(
            &display_name,
            outcome,
            reason,
            attachment.caption.as_deref(),
        );
        self.refuse_with_notice(ctx, &notice, content).await
    }

    async fn refuse_with_notice(
        &self,
        ctx: MessageContext,
        notice: &str,
        content: String,
    ) -> ChannelMessage {
        let (_, thread_id) = parse_recipient(&ctx.reply_target);
        if let Err(e) = self.send_text_chunks(notice, &ctx.chat_id, thread_id).await {
            tracing::warn!(%notice, "Failed to send refusal notice: {e}");
        }
        ctx.into_channel_message(content)
    }

    /// What Telegram says about a forwarded message.
    fn forward(message: &serde_json::Value) -> Forward {
        let Some(origin) = message.get("forward_origin") else {
            return Forward {
                forwarded: false,
                prefix: None,
            };
        };
        let prefix = Self::forward_origin_label(origin)
            .map(|label| format!("{FORWARD_ATTRIBUTION_PREFIX}{label}] "));
        Forward {
            forwarded: true,
            prefix,
        }
    }

    fn forward_origin_label(origin: &serde_json::Value) -> Option<String> {
        origin
            .get("type")
            .and_then(serde_json::Value::as_str)
            .and_then(|kind| match kind {
                "user" => origin.get("sender_user").map(format_sender_label),
                "hidden_user" => origin
                    .get("sender_user_name")
                    .and_then(serde_json::Value::as_str)
                    .map(String::from),
                "chat" | "channel" => origin
                    .get("sender_chat")
                    .and_then(|chat| chat.get("title").and_then(serde_json::Value::as_str))
                    .map(|title| {
                        let kind = if kind == "channel" { "channel: " } else { "" };
                        format!("{kind}{title}")
                    }),
                _ => None,
            })
    }

    /// POST a JSON body to an API method: the response on 2xx, `(status, body)` otherwise.
    /// Transport errors map to BAD_GATEWAY, no HTTP response existing.
    async fn post_telegram_json(
        &self,
        method: &str,
        body: serde_json::Value,
        err_label: &str,
    ) -> Result<reqwest::Response, (reqwest::StatusCode, String)> {
        let resp = self
            .http_client()
            .post(self.api_url(method))
            .json(&body)
            .send()
            .await
            .map_err(|e| {
                (
                    reqwest::StatusCode::BAD_GATEWAY,
                    e.without_url().to_string(),
                )
            })?;

        let status = resp.status();
        if status.is_success() {
            Ok(resp)
        } else {
            let err_body = self.services.http.error_body(resp, err_label).await;
            Err((status, err_body))
        }
    }

    async fn send_single_message(
        &self,
        chat_id: &str,
        thread_id: Option<&str>,
        text: &str,
        parse_mode: Option<&str>,
    ) -> Result<Option<i64>, (reqwest::StatusCode, String)> {
        let mut body = serde_json::json!({
            "chat_id": chat_id,
            "text": text,
        });
        if let Some(mode) = parse_mode {
            body["parse_mode"] = serde_json::Value::String(mode.to_string());
        }
        set_thread_id_on_json(&mut body, thread_id);
        // Telegram attaches a web-page preview to the first URL unless disabled: Bot API 7.0
        // replaced `disable_web_page_preview` with `link_preview_options.is_disabled`.
        body["link_preview_options"] = serde_json::json!({ "is_disabled": true });
        let resp = self
            .post_telegram_json("sendMessage", body, "sendMessage error")
            .await?;
        let body = resp.json::<serde_json::Value>().await.ok();
        Ok(body
            .as_ref()
            .and_then(|body| body.get("result"))
            .and_then(|result| result.get("message_id"))
            .and_then(serde_json::Value::as_i64))
    }

    async fn send_text_chunks(
        &self,
        message: &str,
        chat_id: &str,
        thread_id: Option<&str>,
    ) -> Result<Vec<DeliveryRef>, PartialSendFailure> {
        // Convert Markdown to Telegram HTML once, then split.
        let html = to_telegram_html(message);
        self.send_chunks(&html, chat_id, thread_id, Some("HTML"))
            .await
    }

    /// Send text verbatim: split to Telegram's limit and posted with no parse mode, so nothing in
    /// it is restyled and no media marker is read.
    async fn send_literal_chunks(
        &self,
        message: &str,
        chat_id: &str,
        thread_id: Option<&str>,
    ) -> Result<Vec<DeliveryRef>, PartialSendFailure> {
        self.send_chunks(message, chat_id, thread_id, None).await
    }

    /// Send each block as its own preformatted code block, one message per chunk; a formatted
    /// chunk Telegram rejects is sent again as plain text from the same raw text.
    async fn send_code_blocks(
        &self,
        blocks: &[String],
        chat_id: &str,
        thread_id: Option<&str>,
    ) -> Result<SendOutcome, SendFailure> {
        let chunks: Vec<String> = blocks
            .iter()
            .flat_map(|block| split_for_code_block(block))
            .collect();
        let mut deliveries = Vec::new();
        for (index, chunk) in chunks.iter().enumerate() {
            let formatted = format!("{CODE_BLOCK_OPEN}{}{CODE_BLOCK_CLOSE}", escape_html(chunk));
            let message_id = match self
                .send_single_message(chat_id, thread_id, &formatted, Some("HTML"))
                .await
            {
                Ok(message_id) => message_id,
                Err((status, _)) => {
                    // Info only: a WARN/ERROR here would show up in `/errors` itself.
                    tracing::info!(
                        status = ?status,
                        "Telegram code-block sendMessage failed; retrying as plain text"
                    );
                    match self
                        .send_single_message(chat_id, thread_id, chunk, None)
                        .await
                    {
                        Ok(message_id) => message_id,
                        Err((plain_status, plain_err)) => {
                            return Err(SendFailure::new(anyhow::anyhow!(
                                "Telegram sendMessage failed ({plain_status}: {plain_err})"
                            ))
                            .delivered(!deliveries.is_empty())
                            .with_deliveries(deliveries));
                        }
                    }
                }
            };
            if let Some(message_id) = message_id {
                deliveries.push(DeliveryRef::new(
                    NAME,
                    chat_id,
                    thread_id.map(str::to_string),
                    message_id,
                ));
            }
            if index < chunks.len() - 1 {
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        }
        Ok(SendOutcome::default().with_deliveries(deliveries))
    }

    /// Split to Telegram's limit and send each chunk, spaced apart; with `parse_mode`, a chunk
    /// Telegram rejects is retried as plain text with its tags stripped.
    async fn send_chunks(
        &self,
        message: &str,
        chat_id: &str,
        thread_id: Option<&str>,
        parse_mode: Option<&str>,
    ) -> Result<Vec<DeliveryRef>, PartialSendFailure> {
        let chunks = split_message_for_telegram(message);
        let mut deliveries = Vec::new();
        for (index, chunk) in chunks.iter().enumerate() {
            let text = wrap_chunk(chunk, index, chunks.len());
            let message_id = match self
                .send_single_message(chat_id, thread_id, &text, parse_mode)
                .await
            {
                Ok(message_id) => message_id,
                Err((status, err)) => {
                    let Some(mode) = parse_mode else {
                        return Err(PartialSendFailure {
                            error: anyhow::anyhow!("Telegram sendMessage failed ({status}: {err})"),
                            deliveries,
                        });
                    };
                    tracing::info!(
                        status = ?status,
                        "Telegram sendMessage with {mode} parse_mode failed; retrying without parse_mode"
                    );
                    let clean_text = strip_html_tags(&text);
                    match self
                        .send_single_message(chat_id, thread_id, &clean_text, None)
                        .await
                    {
                        Ok(message_id) => message_id,
                        Err((plain_status, plain_err)) => {
                            return Err(PartialSendFailure {
                                error: anyhow::anyhow!(
                                    "Telegram sendMessage failed (html {status}: {err}; plain {plain_status}: {plain_err})"
                                ),
                                deliveries,
                            });
                        }
                    }
                }
            };
            if let Some(message_id) = message_id {
                deliveries.push(DeliveryRef::new(
                    NAME,
                    chat_id,
                    thread_id.map(str::to_string),
                    message_id,
                ));
            }
            if index < chunks.len() - 1 {
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        }
        Ok(deliveries)
    }

    async fn send_attachment(
        &self,
        chat_id: &str,
        thread_id: Option<&str>,
        attachment: &TelegramAttachment,
    ) -> anyhow::Result<Option<i64>> {
        let kind = attachment.kind;
        let target = attachment.target.trim();
        let route = attachment_route(kind, target);

        // A failure is returned, not papered over: the caller reports every failed attachment with
        // a reason. The delivery line is written once, on success only.
        let (file, bytes, source_url, message_id) = match route {
            AttachmentRoute::ByAddress => {
                let message_id = self
                    .send_media_by_url(chat_id, thread_id, kind, target)
                    .await?;
                (
                    address_file_name(target, "file"),
                    None,
                    Some(target),
                    message_id,
                )
            }
            AttachmentRoute::FetchThenUpload => {
                let fetched = self.fetch_remote_upload(target).await?;
                let (size, message_id) = self
                    .send_media_file(chat_id, thread_id, kind, &fetched.path)
                    .await?;
                (fetched.name, Some(size), Some(target), message_id)
            }
            AttachmentRoute::LocalFile => {
                let path = Path::new(target);
                if !path.is_file() {
                    anyhow::bail!(
                        "Telegram attachment target is not an existing regular file: {target}"
                    );
                }
                let (size, message_id) =
                    self.send_media_file(chat_id, thread_id, kind, path).await?;
                (target.to_string(), Some(size), None, message_id)
            }
        };

        record_attachment_delivery(chat_id, kind, route, &file, bytes, source_url);
        Ok(message_id)
    }

    async fn send_media(
        &self,
        api_method: &'static str,
        request: reqwest::RequestBuilder,
    ) -> anyhow::Result<Option<i64>> {
        let resp = request.send().await.map_err(reqwest::Error::without_url)?;
        let status = resp.status();
        let text = resp.text().await.map_err(reqwest::Error::without_url)?;
        if !status.is_success() {
            anyhow::bail!("Telegram {api_method} failed: {text}");
        }
        let body: Option<serde_json::Value> = serde_json::from_str(&text).ok();
        Ok(body
            .as_ref()
            .and_then(|body| body.get("result"))
            .and_then(|result| result.get("message_id"))
            .and_then(serde_json::Value::as_i64))
    }

    /// Send a media file, returning the bytes uploaded and the platform message id when reported.
    /// The body streams from disk with its own length; an oversized file quotes the mode's upload
    /// limit.
    async fn send_media_file(
        &self,
        chat_id: &str,
        thread_id: Option<&str>,
        kind: TelegramAttachmentKind,
        file_path: &Path,
    ) -> anyhow::Result<(u64, Option<i64>)> {
        let meta = kind.file_meta();
        let limits = self.limits();
        let size = tokio::fs::metadata(file_path).await?.len();
        if size > limits.upload {
            return Err(anyhow::Error::new(UploadTooLarge {
                size,
                max: limits.upload,
            }));
        }

        let part = Part::file(file_path).await?;

        let mut form = Form::new()
            .text("chat_id", chat_id.to_string())
            .part(meta.form_field, part);

        if meta.disable_content_type_detection {
            form = form.text("disable_content_type_detection", "true");
        }

        if let Some(tid) = thread_id {
            form = form.text("message_thread_id", tid.to_string());
        }

        let request = self.with_transfer_bound(
            self.transfer_client()
                .post(self.api_url(meta.api_method))
                .multipart(form),
        );

        let message_id = self.send_media(meta.api_method, request).await?;
        Ok((size, message_id))
    }

    async fn send_media_by_url(
        &self,
        chat_id: &str,
        thread_id: Option<&str>,
        kind: TelegramAttachmentKind,
        url: &str,
    ) -> anyhow::Result<Option<i64>> {
        let meta = kind.meta();
        let mut body = serde_json::json!({ "chat_id": chat_id });
        body[meta.form_field] = serde_json::Value::String(url.to_string());

        set_thread_id_on_json(&mut body, thread_id);

        let request = self.with_transfer_bound(
            self.transfer_client()
                .post(self.api_url(meta.api_method))
                .json(&body),
        );

        self.send_media(meta.api_method, request).await
    }

    /// Fetch a remote attachment into the daemon's private temp root for upload. The address is
    /// model-supplied, so every hop is screened by the SSRF guard.
    async fn fetch_remote_upload(&self, url: &str) -> anyhow::Result<FetchedUpload> {
        let bound = self.limits().request_bound();
        tokio::time::timeout(bound, async {
            let max = self.limits().upload;
            let response = self
                .services
                .http
                .get_guarded(&self.fetch_client, url)
                .await?;
            if !response.status().is_success() {
                anyhow::bail!("the address answered {}", response.status());
            }
            // The address last fetched: a redirect chain may end elsewhere.
            let fetched_url = response.url().as_str().to_string();
            let content_type = response
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok())
                .map(str::to_string);

            let dir = tempfile::Builder::new()
                .prefix("telegram-upload-")
                .tempdir()
                .context("the temp directory for the fetched file could not be created")?;
            let name = video_upload_name(&fetched_url, content_type.as_deref());
            let path = dir.path().join(&name);
            stream_capped(response, &path, Some(max), |size, max| {
                UploadTooLarge { size, max }.into()
            })
            .await?;

            Ok::<_, anyhow::Error>(FetchedUpload {
                path,
                name,
                _dir: dir,
            })
        })
        .await
        .with_context(|| format!("fetching {url} did not finish within {bound:?}"))?
    }
}

struct FetchedUpload {
    path: PathBuf,
    name: String,
    _dir: tempfile::TempDir,
}

async fn stream_capped(
    response: reqwest::Response,
    dest: &Path,
    ceiling: Option<u64>,
    too_large: impl Fn(u64, u64) -> anyhow::Error,
) -> anyhow::Result<()> {
    use futures_util::StreamExt as _;
    use tokio::io::AsyncWriteExt as _;

    if let (Some(max), Some(declared)) = (ceiling, response.content_length())
        && declared > max
    {
        return Err(too_large(declared, max));
    }
    let mut file = tokio::fs::File::create(dest).await?;
    let mut stream = response.bytes_stream();
    let mut written: u64 = 0;
    while let Some(chunk) = stream.next().await {
        // The transport's own error quotes the address it fetched, query and all; strip it here so
        // no caller can log a caller-supplied address whole.
        let chunk = chunk
            .map_err(reqwest::Error::without_url)
            .context("the transfer was cut off")?;
        written += chunk.len() as u64;
        if let Some(max) = ceiling
            && written > max
        {
            return Err(too_large(written, max));
        }
        file.write_all(&chunk).await?;
    }
    file.flush().await?;
    Ok(())
}

/// One debug line per delivered attachment: what went out, on which route, from where. Success is
/// routine, so ordinary operation keeps no record — every failure still is. `file` is the name the
/// delivery carries and `source_url` the address for a remote route; `bytes` is what the product
/// uploaded, `None` by address, where Telegram fetched and may have re-encoded.
fn record_attachment_delivery(
    chat_id: &str,
    kind: TelegramAttachmentKind,
    route: AttachmentRoute,
    file: &str,
    bytes: Option<u64>,
    source_url: Option<&str>,
) {
    let (method, delivery) = match route {
        AttachmentRoute::ByAddress => (kind.meta().api_method, "by address"),
        AttachmentRoute::LocalFile | AttachmentRoute::FetchThenUpload => {
            (kind.file_meta().api_method, "uploaded attachment")
        }
    };
    tracing::debug!(
        chat_id,
        kind = kind.label(),
        file,
        method,
        delivery,
        bytes = ?bytes,
        source_url = ?source_url,
        "Telegram: attachment delivered"
    );
}

enum PollOutcome {
    Updates(Vec<serde_json::Value>),
    Conflict,
    Error(String),
    Transport,
}

impl TelegramChannel {
    /// Call `getUpdates` at `offset` and classify the outcome; the next offset comes from the
    /// intake's record, not here. `ok_default` decides whether a missing `ok` is an error
    /// (handshake) or assumed success.
    async fn poll_get_updates(&self, offset: i64, timeout: u64, ok_default: bool) -> PollOutcome {
        let url = self.api_url("getUpdates");
        let body = serde_json::json!({
            "offset": offset,
            "timeout": timeout,
            "allowed_updates": ["message", "callback_query"]
        });

        let resp = match self.http_client().post(&url).json(&body).send().await {
            Ok(r) => r,
            Err(e) => {
                tracing::info!("Telegram poll error: {}", e.without_url());
                self.intake_pause(Duration::from_secs(5)).await;
                return PollOutcome::Transport;
            }
        };

        let data: serde_json::Value = match resp.json().await {
            Ok(d) => d,
            Err(e) => {
                tracing::warn!("Telegram parse error: {}", e.without_url());
                self.intake_pause(Duration::from_secs(5)).await;
                return PollOutcome::Transport;
            }
        };

        let ok = data
            .get("ok")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(ok_default);

        if ok {
            if let Some(results) = data.get("result").and_then(serde_json::Value::as_array) {
                return PollOutcome::Updates(results.clone());
            }
            return PollOutcome::Updates(Vec::new());
        }

        let error_code = data
            .get("error_code")
            .and_then(serde_json::Value::as_i64)
            .unwrap_or_default();
        if error_code == 409 {
            PollOutcome::Conflict
        } else {
            let desc = data
                .get("description")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("unknown Telegram API error");
            PollOutcome::Error(desc.to_string())
        }
    }

    /// The intake's opening handshake: the token's account and a claimed `getUpdates` slot (a
    /// previous daemon's 30-second poll may still be active). The claim's batch is returned, being
    /// unconfirmed.
    async fn open_intake(&self) -> Option<IntakeSlot> {
        loop {
            if self.cancel.is_cancelled() || self.services.wind_down.is_aborting() {
                tracing::info!("Telegram intake stopping during its startup handshake");
                return None;
            }
            let account_id = match self.bot_account_id().await {
                Ok(account_id) => account_id,
                Err(err) => {
                    tracing::warn!("Startup handshake: getMe failed: {err}; retrying in 5s");
                    self.intake_pause(Duration::from_secs(5)).await;
                    continue;
                }
            };
            match self.poll_get_updates(0, 0, false).await {
                PollOutcome::Updates(updates) => {
                    return Some(IntakeSlot {
                        account_id,
                        updates,
                    });
                }
                PollOutcome::Conflict => {
                    tracing::debug!("Startup handshake: slot busy (409), retrying in 5s");
                    self.intake_pause(Duration::from_secs(5)).await;
                }
                PollOutcome::Error(desc) => {
                    tracing::warn!("Startup handshake: API error: {desc}; retrying in 5s");
                    self.intake_pause(Duration::from_secs(5)).await;
                }
                PollOutcome::Transport => {} // sleep already applied by helper
            }
        }
    }

    /// The account the token belongs to. The record is keyed on it rather than on the token text,
    /// so a rotated token still recovers what that account is holding.
    async fn bot_account_id(&self) -> anyhow::Result<String> {
        let data = get_me(self.http_client(), &self.api_base, &self.bot_token).await?;
        let id = data["result"]["id"]
            .as_i64()
            .ok_or_else(|| anyhow::anyhow!("getMe response carries no bot id"))?;
        Ok(id.to_string())
    }

    /// `Err` is a sender-resolution read failing, which the caller keeps the event held for.
    async fn parse_incoming_update(&self, update: &serde_json::Value) -> anyhow::Result<Event> {
        let Some(message) = update.get("message") else {
            return Ok(Event::Unreadable(Unreadable::NoMessage));
        };
        // Authorization first: an unbound sender is ignored before any work, and the record says so
        // rather than reading as an unsupported content kind.
        let Some(ctx) = self.extract_message_context(message).await? else {
            return Ok(Event::Unreadable(Unreadable::unknown_sender(message)));
        };
        // Kept before the context is consumed: an unreadable message still has a sender and a chat
        // to name.
        let (user_name, reply_target) = (ctx.user_name.clone(), ctx.reply_target.clone());

        let reading = readable_content(message);
        let attachment = self.try_parse_attachment_message(&ctx, message).await?;
        let Some(msg) = compose_message(ctx, reading, attachment) else {
            return Ok(Event::Unreadable(Unreadable::nothing_readable(
                message,
                user_name,
                reply_target,
            )));
        };

        if let Some((reaction_chat_id, reaction_message_id)) =
            Self::extract_update_message_target(update)
        {
            self.try_add_ack_reaction_nonblocking(reaction_chat_id, reaction_message_id);
        }
        Ok(Event::Message(msg))
    }

    /// Take one polled batch on: record every event, then hand the processor the ones this call was
    /// the first to record. The record is written on the poll loop, because writing it is what lets
    /// the offset advance; the parse, which may download for minutes, is not. An unconfirmed batch
    /// is offered again and deduped.
    async fn hold_up(
        &self,
        intake: &std::sync::Arc<dyn IntakeJournal>,
        offset: i64,
        updates: Vec<serde_json::Value>,
        origin: BatchOrigin,
    ) -> (Polled, Option<HeldBatch>) {
        if updates.is_empty() {
            return (
                Polled {
                    position: offset,
                    reoffered: false,
                },
                None,
            );
        }
        let plan = poll_plan(&updates);
        let mut fresh = HashSet::new();
        // The unit the record could not be written for — an unwritable store, or an update with no
        // `update_id` to move past — holds the position where the request started.
        let mut unrecorded: Option<i64> = None;
        let mut record_error: Option<anyhow::Error> = None;
        let mut failed_units = 0usize;
        for (at, placement) in plan.iter().enumerate() {
            let unit: Vec<&serde_json::Value> = match placement {
                PollPlacement::Skip => continue,
                PollPlacement::Album(members) => {
                    members.iter().map(|&member| &updates[member]).collect()
                }
                PollPlacement::Single | PollPlacement::Callback => vec![&updates[at]],
            };
            let first = unit
                .first()
                .and_then(|update| update["update_id"].as_i64())
                .unwrap_or(offset);
            match intake.hold(&unit).await {
                Ok(recorded) => fresh.extend(recorded),
                Err(err) => {
                    unrecorded = Some(unrecorded.map_or(first, |smallest| smallest.min(first)));
                    failed_units += 1;
                    record_error.get_or_insert(err);
                }
            }
        }

        // One warning per batch, not per event: a pinned position re-offers the same page every
        // pause, so a broken store would otherwise log a warning per update per poll.
        if let Some(err) = record_error {
            tracing::warn!(
                first_unrecorded = ?unrecorded,
                units = failed_units,
                %err,
                "Telegram intake: could not record part of a batch"
            );
        }

        // The position stops at the first event the record could not be written for.
        let position = unrecorded.unwrap_or_else(|| {
            updates
                .iter()
                .filter_map(|update| update["update_id"].as_i64())
                .max()
                .map_or(offset, |newest| newest + 1)
        });

        // The batch is handed to the processor rather than parsed here: parsing may spend minutes
        // on a download and the poll loop must keep acknowledging.
        if unrecorded.is_some() {
            #[cfg(test)]
            let pause = self.record_failure_backoff;
            #[cfg(not(test))]
            let pause = RECORD_FAILURE_BACKOFF;
            self.intake_pause(pause).await;
        }
        let polled = Polled {
            position,
            reoffered: unrecorded.is_some(),
        };
        (
            polled,
            Some(HeldBatch {
                updates,
                plan,
                origin,
                fresh,
            }),
        )
    }

    /// Parse a recorded batch and hand it to the collector. `fresh` are the events this call was
    /// the first to record; the rest are skipped. An album is parsed whole at its first member's
    /// position.
    async fn process_updates(
        &self,
        tx: &tokio::sync::mpsc::Sender<ChannelMessage>,
        intake: &std::sync::Arc<dyn IntakeJournal>,
        fresh: &mut HashSet<i64>,
        origin: BatchOrigin,
        updates: Vec<serde_json::Value>,
        plan: &[PollPlacement],
    ) -> bool {
        for (update, placement) in updates.iter().zip(plan) {
            match placement {
                PollPlacement::Callback => {
                    let Some(update_id) = Self::fresh_update(update, fresh) else {
                        continue;
                    };
                    if !self
                        .handle_callback_press(tx, intake, origin, update_id, update)
                        .await
                    {
                        return false;
                    }
                }
                PollPlacement::Skip => {}
                PollPlacement::Single => {
                    let Some(update_id) = Self::fresh_update(update, fresh) else {
                        continue;
                    };
                    if let Some(msg) = self.take_event(intake, origin, update_id, update).await
                        && tx.send(msg).await.is_err()
                    {
                        return false;
                    }
                }
                PollPlacement::Album(members) => {
                    let mut album = None;
                    for &member in members {
                        let update = &updates[member];
                        let Some(update_id) = Self::fresh_update(update, fresh) else {
                            continue;
                        };
                        // A member nothing can be made of is settled by `take_event`; one it cannot
                        // decide yet stays held. Either way the rest of the album goes on.
                        if let Some(msg) = self.take_event(intake, origin, update_id, update).await
                        {
                            album = Some(merge_album_member(album, msg));
                        }
                    }
                    if let Some(album) = album
                        && tx.send(album).await.is_err()
                    {
                        return false;
                    }
                }
            }
        }

        true
    }

    /// The record entry of a batch update when this call is the first to take it up — taken out of
    /// `fresh`, so a repeated `update_id` walks once. An album is recorded whole or not at all.
    fn fresh_update(update: &serde_json::Value, fresh: &mut HashSet<i64>) -> Option<i64> {
        let id = update["update_id"].as_i64()?;
        fresh.remove(&id).then_some(id)
    }

    /// Take one parsed event on: `Ok(Some(msg))` gets its update id, `Ok(None)` was already closed
    /// by its taker, and `Err` is no decision, so the unit stays held for a later run.
    fn take_parsed(
        update_id: i64,
        parsed: anyhow::Result<Option<ChannelMessage>>,
    ) -> Option<ChannelMessage> {
        match parsed {
            Ok(Some(mut msg)) => {
                msg.intake.push(update_id);
                Some(msg)
            }
            Ok(None) => None,
            Err(err) => {
                tracing::warn!(
                    update_id,
                    %err,
                    "Telegram intake: could not decide an event; it stays held for a later run"
                );
                None
            }
        }
    }

    /// Take one recorded event on: parse it, hand it over or record why it closed, and refuse
    /// control input of unknown age ([`BatchOrigin::Stale`]) instead of executing it out of
    /// context.
    async fn take_event(
        &self,
        intake: &std::sync::Arc<dyn IntakeJournal>,
        origin: BatchOrigin,
        update_id: i64,
        update: &serde_json::Value,
    ) -> Option<ChannelMessage> {
        let parsed = match self.parse_incoming_update(update).await {
            Ok(Event::Message(msg)) => Ok(Some(msg)),
            Ok(Event::Unreadable(unreadable)) => {
                self.close_unreadable(intake, update_id, &unreadable).await;
                Ok(None)
            }
            Err(err) => Err(err),
        };
        let mut msg = Self::take_parsed(update_id, parsed)?;
        msg.intake_account = Some(intake.account_id().to_string());
        msg.intake_claim = Some(self.intake_claim.to_string());
        if origin == BatchOrigin::Stale && is_control_message(&msg) {
            self.refuse_unacted_control(intake, &msg).await;
            return None;
        }
        Some(msg)
    }

    /// Close an event nothing was delivered for: settle it in the record, then record why, and tell
    /// a served sender their message could not be read — unless it held only kinds left alone. The
    /// record comes first: a line sent now would be sent again. Everything after the settle is
    /// best-effort.
    async fn close_unreadable(
        &self,
        intake: &std::sync::Arc<dyn IntakeJournal>,
        update_id: i64,
        unreadable: &Unreadable,
    ) {
        let settled = match unreadable {
            // The body is the only record of what arrived, so it outlives the decision.
            Unreadable::NothingReadable { .. } => intake.settle_keeping_payload(&[update_id]).await,
            _ => intake.settle(&[update_id]).await,
        };
        if !settled {
            return;
        }
        unreadable.warn(update_id);
        if let Unreadable::NothingReadable {
            reply_target,
            user_name,
            kind: Some(kind),
            ..
        } = unreadable
        {
            self.tell_sender_unreadable(reply_target, user_name, kind)
                .await;
        }
    }

    /// Tell a served sender their message could not be read, and queue what the owner and the next
    /// turn are owed: the fixed line in the chat now, the same line in the transcript, and the fact
    /// alone for its message.
    async fn tell_sender_unreadable(
        &self,
        reply_target: &str,
        user_name: &str,
        kind: &'static str,
    ) {
        let (chat_id, thread_id) = parse_recipient(reply_target);
        if let Err(err) = self
            .send_text_chunks(
                self.services.operations.unreadable_notice(),
                chat_id,
                thread_id,
            )
            .await
        {
            tracing::warn!(%err, "Telegram: could not report an unreadable message to its sender");
        }
        self.services
            .operations
            .note_unreadable(user_name, kind)
            .await;
    }

    /// Tell the user a control input was not acted on, and settle it: input of unknown age is not
    /// executed out of context. An event whose notice could not be sent stays held.
    async fn refuse_unacted_control(
        &self,
        intake: &std::sync::Arc<dyn IntakeJournal>,
        msg: &ChannelMessage,
    ) {
        let (chat_id, thread_id) = parse_recipient(&msg.reply_target);
        if let Err(err) = self
            .send_text_chunks(UNACTED_CONTROL_NOTICE, chat_id, thread_id)
            .await
        {
            tracing::warn!(%err, "Telegram: could not report an unacted command to its user");
            return;
        }
        intake.settle(&msg.intake).await;
    }

    /// Handle one button press, reporting whether the pipeline is still alive. The press is parsed
    /// on its own, never as the message it sits on. The spinner is dismissed only for a press this
    /// run polled.
    async fn handle_callback_press(
        &self,
        tx: &tokio::sync::mpsc::Sender<ChannelMessage>,
        intake: &std::sync::Arc<dyn IntakeJournal>,
        origin: BatchOrigin,
        update_id: i64,
        update: &serde_json::Value,
    ) -> bool {
        let cq = &update["callback_query"];
        let cq_id = cq["id"].as_str().map(ToString::to_string);

        if origin == BatchOrigin::Fresh
            && let Some(ref id) = cq_id
        {
            self.answer_callback_query(id).await;
        }

        // A press with nothing to hand on is settled here and never comes back.
        let parsed = match self.parse_callback_query(cq).await {
            Ok(None) => {
                intake.settle(&[update_id]).await;
                return true;
            }
            parsed => parsed,
        };
        let Some(mut msg) = Self::take_parsed(update_id, parsed) else {
            return true;
        };
        msg.intake_account = Some(intake.account_id().to_string());
        msg.intake_claim = Some(self.intake_claim.to_string());
        tx.send(msg).await.is_ok()
    }

    /// Take up the events this account's record holds and no run handed on: what a crash, a
    /// self-update or a kill in the wrong instant left behind. A recovered event joins the same
    /// collector as a fresh one.
    async fn recover(
        &self,
        intake: &std::sync::Arc<dyn IntakeJournal>,
        parts_tx: &tokio::sync::mpsc::Sender<ChannelMessage>,
    ) -> bool {
        // A failed take-over leaves every row it would have claimed held until a whole listener
        // rebuild, so a transient failure is worth another try.
        let mut attempt = 0;
        loop {
            match self.take_over_held(intake, parts_tx).await {
                Ok(alive) => return alive,
                Err(err) => {
                    attempt += 1;
                    if attempt == TAKE_OVER_ATTEMPTS {
                        tracing::warn!(
                            %err,
                            "Telegram intake: could not take up what the record holds; \
                             what it holds stays for the next run"
                        );
                        return true;
                    }
                    tracing::warn!(%err, "Telegram intake: could not take up what the record holds; retrying");
                    self.intake_pause(TAKE_OVER_RETRY).await;
                }
            }
        }
    }

    /// Take up the events the record holds and hand them to the collector, reporting whether the
    /// pipeline is still alive.
    async fn take_over_held(
        &self,
        intake: &std::sync::Arc<dyn IntakeJournal>,
        parts_tx: &tokio::sync::mpsc::Sender<ChannelMessage>,
    ) -> anyhow::Result<bool> {
        let updates = intake.take_over().await?;
        if updates.is_empty() {
            return Ok(true);
        }
        tracing::info!(
            account_id = %intake.account_id(),
            held = updates.len(),
            "Telegram intake: taking up events the record holds"
        );
        let mut fresh: HashSet<i64> = updates
            .iter()
            .filter_map(|update| update["update_id"].as_i64())
            .collect();
        let plan = poll_plan(&updates);
        Ok(self
            .process_updates(
                parts_tx,
                intake,
                &mut fresh,
                BatchOrigin::Stale,
                updates,
                &plan,
            )
            .await)
    }

    /// Process recorded batches as they arrive, taking held events up again on each retry tick.
    async fn process_batches(
        &self,
        mut batch_rx: tokio::sync::mpsc::Receiver<HeldBatch>,
        parts_tx: tokio::sync::mpsc::Sender<ChannelMessage>,
        intake: std::sync::Arc<dyn IntakeJournal>,
    ) {
        // What a previous run held is taken over first: it is older than anything now on offer.
        let mut pipeline_closed = !self.recover(&intake, &parts_tx).await;
        if !pipeline_closed {
            #[cfg(test)]
            let retry_interval = self.held_retry_interval;
            #[cfg(not(test))]
            let retry_interval = HELD_RETRY_INTERVAL;
            let mut held_retry = tokio::time::interval(retry_interval);
            held_retry.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            held_retry.tick().await;
            loop {
                tokio::select! {
                    batch = batch_rx.recv() => {
                        let Some(HeldBatch {
                            updates,
                            plan,
                            origin,
                            mut fresh,
                        }) = batch
                        else {
                            break;
                        };
                        // A stop refuses new work as the poll loop does: the batch stays recorded, so
                        // the next listener finds it instead of it being half-handled here.
                        if self.services.wind_down.is_aborting() {
                            tracing::info!(
                                "Telegram listener stopping: recorded batches left for the next run"
                            );
                            break;
                        }
                        if !self
                            .process_updates(
                                &parts_tx,
                                &intake,
                                &mut fresh,
                                origin,
                                updates,
                                &plan,
                            )
                            .await
                        {
                            pipeline_closed = true;
                            break;
                        }
                    }
                    // A message whose send failed transiently was released back to the record; take it
                    // up again so a long-running listener retries it.
                    _ = held_retry.tick() => {
                        match self.take_over_held(&intake, &parts_tx).await {
                            Ok(true) => {}
                            Ok(false) => {
                                pipeline_closed = true;
                                break;
                            }
                            Err(err) => {
                                tracing::warn!(
                                    %err,
                                    "Telegram intake: could not take up held events; retrying later"
                                );
                            }
                        }
                    }
                }
            }
        }
        if pipeline_closed {
            tracing::warn!("Telegram listener stopping: the message pipeline is closed");
        }
        // Returning drops the last sender, releasing an open burst: the collector hands it to the
        // pipeline, which settles it once the message is durably accepted.
    }

    async fn age_out_record(&self) {
        if let Err(err) = self.services.intake.age_out(NAME).await {
            tracing::warn!(%err, "Telegram intake: could not age the record");
        }
    }

    /// The intake proper, once the handshake resolved the account and fetched the opening batch:
    /// the long-poll loop and the queue of held batches. This half never parses or downloads
    /// anything, so a multi-gigabyte attachment cannot stop the platform being polled.
    async fn intake_loop(
        &self,
        batch_tx: &tokio::sync::mpsc::Sender<HeldBatch>,
        intake: &std::sync::Arc<dyn IntakeJournal>,
        handshake: Vec<serde_json::Value>,
        mut aged_at: Instant,
    ) {
        // The handshake's batch was fetched at offset 0, before any position existed, so it is
        // input of unknown age — as is every batch behind it until a fetch comes back short.
        let page_full = handshake.len() >= UPDATES_PAGE;
        let (taken, batch) = self.hold_up(intake, 0, handshake, BatchOrigin::Stale).await;
        let mut offset = taken.position;
        let mut backlog_open = page_full || taken.reoffered;
        if let Some(batch) = batch
            && batch_tx.send(batch).await.is_err()
        {
            return;
        }

        let wind_down = self.services.wind_down.clone();
        let per_channel_cancel = self.cancel.clone();

        loop {
            tokio::select! {
                () = wind_down.stopped() => {
                    tracing::info!("Telegram channel shutting down (global shutdown)");
                    break;
                }
                () = per_channel_cancel.cancelled() => {
                    tracing::info!("Telegram channel shutting down (token hot-reload)");
                    break;
                }
                // The intake stops fetching before it stops handling: an event arriving during the
                // wind-down is either left unconfirmed for the next start or already held durably.
                () = wind_down.draining() => {
                    tracing::info!("Telegram channel stopping the intake (daemon draining)");
                    break;
                }
                poll_result = self.poll_get_updates(offset, 30, true) => {
                    // Every completed poll ages resolved rows out, whatever it carried: a run that
                    // only ever sees errors or empty batches must still trim the record.
                    if aged_at.elapsed() >= AGE_OUT_INTERVAL {
                        self.age_out_record().await;
                        aged_at = Instant::now();
                    }
                    let updates = match poll_result {
                        PollOutcome::Updates(updates) => updates,
                        PollOutcome::Conflict => {
                            tracing::warn!(
                                "Telegram polling conflict (409). \
                                 Ensure only one `mahbot` process is using this bot token."
                            );
                            self.intake_pause(Duration::from_secs(35)).await;
                            continue;
                        }
                        PollOutcome::Error(desc) => {
                            // Informational: the poll retries every 5s, so an unhealthy API would
                            // flood the issues view.
                            tracing::info!("Telegram getUpdates API error: {desc}");
                            self.intake_pause(Duration::from_secs(5)).await;
                            continue;
                        }
                        PollOutcome::Transport => continue,
                    };

                    let page_full = updates.len() >= UPDATES_PAGE;
                    let (taken, batch) = self
                        .hold_up(intake, offset, updates, batch_origin(backlog_open))
                        .await;
                    offset = taken.position;
                    backlog_open = (backlog_open && page_full) || taken.reoffered;
                    if let Some(batch) = batch
                        && batch_tx.send(batch).await.is_err()
                    {
                        tracing::info!("Telegram listener stopping: the batch processor is gone");
                        return;
                    }
                }
            }
        }
    }
}

/// One polled batch the poll loop recorded and the processor has yet to parse: the record is
/// written and the offset advanced on one task while the parse happens on the other. Every event is
/// held durably.
struct HeldBatch {
    updates: Vec<serde_json::Value>,
    plan: Vec<PollPlacement>,
    origin: BatchOrigin,
    fresh: HashSet<i64>,
}

/// How many recorded batches may wait for the processor: deep enough that one long download leaves
/// polling running, bounded so a stuck processor cannot grow it without limit.
const BATCH_QUEUE: usize = 32;

struct IntakeSlot {
    account_id: String,
    /// The claim's batch, still unconfirmed: exactly what the intake now has to hold.
    updates: Vec<serde_json::Value>,
}

/// Fold a parsed album member into the album so far: content joined with a newline, staging
/// directories kept. A forwarded member makes the album forwarded, so its group is owed the longer
/// window.
fn merge_album_member(album: Option<ChannelMessage>, member: ChannelMessage) -> ChannelMessage {
    match album {
        Some(mut album) => {
            album.content.push('\n');
            album.content.push_str(&member.content);
            album.attachment_dirs.extend(member.attachment_dirs);
            album.intake.extend(member.intake);
            if album.intake_account.is_none() {
                album.intake_account = member.intake_account;
            }
            if album.intake_claim.is_none() {
                album.intake_claim = member.intake_claim;
            }
            album.forwarded |= member.forwarded;
            // An album is one message: an article when any of its members is, so its body is
            // never read as control input.
            album.rich |= member.rich;
            album
        }
        None => member,
    }
}

/// Whether a batch is one this run's poll sees for the first time. Control input is acted on only
/// for a fresh batch: the handshake's, a re-offered and a recovered one may predate this run.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BatchOrigin {
    Fresh,
    Stale,
}
struct Polled {
    /// The position the next `getUpdates` resumes from: past the batch once every event is held, or
    /// at the unit that could not be recorded.
    position: i64,
    /// True when part of the batch could not be recorded, so the platform re-offers it — one of the
    /// two reasons the next batch is of unknown age ([`batch_origin`]).
    reoffered: bool,
}

/// The origin of the next batch, from what this one left unknown: it filled the platform's page, or
/// part could not be recorded and is offered again.
fn batch_origin(unknown_age: bool) -> BatchOrigin {
    if unknown_age {
        BatchOrigin::Stale
    } else {
        BatchOrigin::Fresh
    }
}

/// Marks a listener frame as running for the whole of `listen`, so a replacement can wait for what
/// this frame held to be handed on. The frame is a value the collector owns, not the `listen`
/// future.
pub(crate) struct ListenerFrame {
    running: std::sync::Arc<std::sync::atomic::AtomicBool>,
    stopped: std::sync::Arc<tokio::sync::Notify>,
}

impl ListenerFrame {
    pub(crate) fn enter(
        running: &std::sync::Arc<std::sync::atomic::AtomicBool>,
        stopped: &std::sync::Arc<tokio::sync::Notify>,
    ) -> Self {
        running.store(true, std::sync::atomic::Ordering::Release);
        Self {
            running: std::sync::Arc::clone(running),
            stopped: std::sync::Arc::clone(stopped),
        }
    }
}

impl Drop for ListenerFrame {
    fn drop(&mut self) {
        self.running
            .store(false, std::sync::atomic::Ordering::Release);
        self.stopped.notify_waiters();
    }
}

/// How long the intake pauses after a poll whose record could not be written, so a failing store
/// cannot become a tight loop. Only the unrecorded unit holds the position back.
const RECORD_FAILURE_BACKOFF: Duration = Duration::from_secs(5);

const AGE_OUT_INTERVAL: Duration = Duration::from_hours(1);

const UPDATES_PAGE: usize = 100;

const LISTENER_STOP_WAIT: Duration = Duration::from_secs(30);

/// How many times the intake tries to take up what the record holds before leaving those rows to
/// the next run: contention is worth a retry, an unusable store must not delay the listener.
const TAKE_OVER_ATTEMPTS: u32 = 3;
const TAKE_OVER_RETRY: Duration = Duration::from_secs(1);

/// How often a running listener takes held events up again: a transient send failure releases its
/// event back to the record, and the next poll retries it.
const HELD_RETRY_INTERVAL: Duration = Duration::from_secs(30);

/// What a user whose control input was never acted on is told: it arrived in a batch of unknown
/// age, so it must be repeated.
const UNACTED_CONTROL_NOTICE: &str = "MahBot did not act on that. Please repeat it.";

/// How one update of a poll is parsed: an album is parsed whole at its first member's position, its
/// other members skipped where they sit, which keeps the user's send order.
#[derive(Debug, PartialEq, Eq)]
enum PollPlacement {
    Single,
    /// An album's first member: parse every listed update (this one first) and merge them.
    Album(Vec<usize>),
    Skip,
    /// A button press, delivered as ordinary message content. It carries the message its button
    /// sits on, which is why it is placed apart: reading that message here would put an album photo
    /// into its album twice.
    Callback,
}

/// Read each album's member positions from the raw updates, so the poll can be walked once: album
/// membership is a field of the raw update, nothing has to be parsed.
fn poll_plan(updates: &[serde_json::Value]) -> Vec<PollPlacement> {
    let mut plan: Vec<PollPlacement> = updates
        .iter()
        .map(|update| match update.get("callback_query") {
            Some(_) => PollPlacement::Callback,
            None => PollPlacement::Single,
        })
        .collect();
    let mut albums: HashMap<&str, Vec<usize>> = HashMap::new();
    for (at, update) in updates.iter().enumerate() {
        if plan[at] == PollPlacement::Callback {
            continue;
        }
        if let Some(group) = update
            .get("message")
            .and_then(|message| message.get("media_group_id"))
            .and_then(serde_json::Value::as_str)
        {
            albums.entry(group).or_default().push(at);
        }
    }
    for members in albums.into_values() {
        let (first, rest) = members.split_first().expect("an album has a member");
        let first = *first;
        for &later in rest {
            plan[later] = PollPlacement::Skip;
        }
        plan[first] = PollPlacement::Album(members);
    }
    plan
}

#[async_trait]
impl Channel for TelegramChannel {
    fn name(&self) -> &'static str {
        NAME
    }

    async fn send(&self, message: &SendMessage) -> Result<SendOutcome, SendFailure> {
        let content = message.content.trim();
        if content.is_empty() && message.code_blocks.is_empty() {
            tracing::warn!("TelegramChannel: attempted to send empty message – skipping");
            return Ok(SendOutcome::default()); // nothing to send, not an error
        }

        let (chat_id, thread_id) = parse_recipient(&message.recipient);

        // Per-user command menu refresh — fire-and-forget, fail-open, never blocks delivery.
        self.spawn_menu_refresh(chat_id);

        if !message.code_blocks.is_empty() {
            return self
                .send_code_blocks(&message.code_blocks, chat_id, thread_id)
                .await;
        }

        if message.literal {
            return match self.send_literal_chunks(content, chat_id, thread_id).await {
                Ok(deliveries) => Ok(SendOutcome::default().with_deliveries(deliveries)),
                Err(PartialSendFailure { error, deliveries }) => Err(SendFailure::new(error)
                    .delivered(!deliveries.is_empty())
                    .with_deliveries(deliveries)),
            };
        }

        let (text_without_markers, attachments, refusals) = with_block_in_place(|| {
            parse_attachment_markers(
                self.services.operations.as_ref(),
                self.services.staging.as_ref(),
                content,
                &message.file_roots,
                self.limits(),
            )
        });

        // A refused marker leaves nothing in the delivered body — the conversation that wrote it is
        // told instead — so the owner gets no broken attachment.
        let mut deliveries = Vec::new();
        let mut delivered = false;
        if !text_without_markers.is_empty() {
            match self
                .send_text_chunks(&text_without_markers, chat_id, thread_id)
                .await
            {
                Ok(chunk_deliveries) => deliveries.extend(chunk_deliveries),
                Err(PartialSendFailure {
                    error,
                    deliveries: chunk_deliveries,
                }) => {
                    return Err(SendFailure::new(error)
                        .delivered(!chunk_deliveries.is_empty())
                        .refused(refusals)
                        .with_deliveries(chunk_deliveries));
                }
            }
            delivered = true;
        }

        // One failed attachment must not cost the user the others: every failure is surfaced
        // in-chat.
        let mut first_error: Option<anyhow::Error> = None;
        for attachment in &attachments {
            match self.send_attachment(chat_id, thread_id, attachment).await {
                Ok(Some(message_id)) => deliveries.push(DeliveryRef::new(
                    NAME,
                    chat_id,
                    thread_id.map(str::to_string),
                    message_id,
                )),
                Ok(None) => {}
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        file = %attachment.target,
                        "Telegram: attachment delivery failed"
                    );
                    // The notice names a bounded last path component, so a signed URL's credentials
                    // never come back into the chat.
                    let name = media_target::marker_name(&attachment.target);
                    let notice = match upload_too_large(&e) {
                        Some(too_large) => {
                            media_target::marker_refusal(&name, &too_large.to_string())
                        }
                        None if is_http_url(&attachment.target) => {
                            media_target::marker_refusal(&name, ATTACHMENT_FETCH_FAILED_REASON)
                        }
                        None => {
                            media_target::marker_refusal(&name, ATTACHMENT_UPLOAD_FAILED_REASON)
                        }
                    };
                    if let Err(notice_err) =
                        self.send_text_chunks(&notice, chat_id, thread_id).await
                    {
                        tracing::warn!(
                            error = %notice_err,
                            "Telegram: failed to report attachment failure to the user"
                        );
                    }
                    first_error.get_or_insert(e);
                }
            }
        }

        match first_error {
            Some(error) => Err(SendFailure::new(error)
                .delivered(delivered || !deliveries.is_empty())
                .refused(refusals)
                .with_deliveries(deliveries)),
            None => Ok(SendOutcome::refused(refusals).with_deliveries(deliveries)),
        }
    }

    async fn handle_control(&self, message: &ChannelMessage) -> bool {
        match commands::control_input(message) {
            Some(command) => {
                commands::handle_bot_command(message, command, &self.services).await;
                true
            }
            None => false,
        }
    }

    async fn listen(&self, tx: tokio::sync::mpsc::Sender<ChannelMessage>) -> anyhow::Result<()> {
        let frame = ListenerFrame::enter(&self.listener_running, &self.listener_stopped);
        // A listener starting inside a wind-down takes nothing on: an event fetched now would only
        // have to be held until the next start.
        if self.services.wind_down.is_draining() {
            tracing::info!("Telegram channel not starting: the daemon is draining");
            return Ok(());
        }

        tracing::info!("Telegram channel listening for messages...");

        // Opening handshake: the token's account and the getUpdates slot.
        let Some(slot) = self.open_intake().await else {
            return Ok(());
        };
        self.refresh_command_menus();

        tracing::debug!("Startup handshake succeeded; entering main long-poll loop.");

        let intake = self
            .services
            .intake
            .claim(NAME, self.intake_claim.clone(), &slot.account_id);

        // Collected bursts are assembled off the poll loop, so getUpdates keeps being issued while
        // a group waits. The collector hands each group on and takes the frame; the pipeline
        // settles the record once it has durably accepted the message.
        let (parts_tx, parts_rx) =
            tokio::sync::mpsc::channel(crate::channels::telegram::group::QUEUE_CAPACITY);
        #[cfg(test)]
        let windows = self.windows;
        #[cfg(not(test))]
        let windows = crate::channels::telegram::group::Windows::default();
        let collector = crate::channels::telegram::group::spawn_collector(
            parts_rx,
            tx,
            intake.clone(),
            std::sync::Arc::clone(&self.preparations),
            frame,
            windows,
        );

        // The sweep runs before anything is taken up: a row that outlived the retention bound must
        // never stand in for a later event the platform re-used the id of.
        self.age_out_record().await;
        let aged_at = Instant::now();

        // Two halves, one future: the poll loop records a batch and queues it, the processor parses
        // it and hands the parts to the collector. The offset advances only on what was recorded.
        let (batch_tx, batch_rx) = tokio::sync::mpsc::channel::<HeldBatch>(BATCH_QUEUE);
        let fetch_intake = intake.clone();
        let fetch = async move {
            self.intake_loop(&batch_tx, &fetch_intake, slot.updates, aged_at)
                .await;
        };
        let process_intake = intake.clone();
        let process = async move {
            self.process_batches(batch_rx, parts_tx, process_intake)
                .await;
        };
        tokio::pin!(fetch, process);
        tokio::select! {
            // The poll loop closing the queue ends the processor once it has drained what it holds.
            () = &mut fetch => { process.await; }
            // The pipeline is gone: nothing fetched could be handed on, so the poll loop is
            // cancelled rather than left polling a bot no one reads.
            () = &mut process => {
                self.cancel.cancel();
                fetch.await;
            }
        }

        if let Err(err) = collector.await {
            tracing::error!(
                %err,
                "Telegram intake: the burst collector failed; what it still held stays in the record"
            );
        }
        Ok(())
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities::all()
    }

    fn endpoint(&self) -> Option<String> {
        Some(self.api_base.clone())
    }

    fn resolve_recipient(&self, _user_name: &str, reply_target: &str) -> Option<String> {
        Some(reply_target.to_string())
    }

    /// Not ready while the local relay is not serving: a notice handed over then could only reach
    /// the GUI, so it waits.
    fn is_ready(&self) -> bool {
        self.services.relay.ready()
    }

    async fn stop(&self) -> anyhow::Result<bool> {
        self.cancel_own();
        self.wait_stopped().await;
        Ok(!self.running())
    }

    async fn start_typing(&self, recipient: &str) -> anyhow::Result<()> {
        let url = self.api_url("sendChatAction");
        let (chat_id, thread_id) = parse_recipient(recipient);
        let mut body = serde_json::json!({
            "chat_id": chat_id,
            "action": "typing"
        });
        set_thread_id_on_json(&mut body, thread_id);
        self.http_client()
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(reqwest::Error::without_url)?;
        Ok(())
    }
}

/// Clear the bot's default command menu, retrying with capped backoff for a bounded number of
/// attempts, so a transient failure cannot leave a stale default menu behind and a permanent one
/// stops asking.
async fn clear_default_menu(
    client: &reqwest::Client,
    delete_url: &str,
    cancel: &tokio_util::sync::CancellationToken,
) {
    let body = serde_json::json!({ "scope": { "type": "default" } });
    let mut backoff = MENU_RETRY_INITIAL;
    for attempt in 0..MENU_RETRY_ATTEMPTS {
        let ok = tokio::select! {
            () = cancel.cancelled() => return,
            ok = post_my_commands(client, delete_url, &body) => ok,
        };
        if ok {
            return;
        }
        if attempt + 1 == MENU_RETRY_ATTEMPTS {
            break;
        }
        tokio::select! {
            () = cancel.cancelled() => return,
            () = tokio::time::sleep(backoff) => {}
        }
        backoff = (backoff * 2).min(MENU_RETRY_MAX);
    }
    tracing::warn!(
        attempts = MENU_RETRY_ATTEMPTS,
        "Telegram default command menu could not be cleared; giving up until the next start"
    );
}

/// Claim a chat's menu slot for `payload`: `false` when the payload is already registered or
/// another refresh owns the slot (marked dirty so the owner runs once more), `true` when this
/// caller owns the send.
fn claim_chat_menu(
    cache: &std::sync::Mutex<HashMap<String, ChatMenuState>>,
    chat_id: &str,
    payload: &str,
) -> bool {
    let mut cache = cache.lock().unwrap_poison();
    match cache.get(chat_id) {
        Some(ChatMenuState::Registered(last)) if last.as_deref() == Some(payload) => false,
        Some(ChatMenuState::InFlight { .. }) => {
            cache.insert(chat_id.to_string(), ChatMenuState::InFlight { dirty: true });
            false
        }
        _ => {
            cache.insert(
                chat_id.to_string(),
                ChatMenuState::InFlight { dirty: false },
            );
            true
        }
    }
}

/// Finish an owned send: `true` when a refresh arrived meanwhile (the caller keeps the slot for
/// one more pass), `false` once the slot settles to the registered payload.
fn finish_chat_menu(
    cache: &std::sync::Mutex<HashMap<String, ChatMenuState>>,
    chat_id: &str,
    payload: String,
    ok: bool,
) -> bool {
    let mut cache = cache.lock().unwrap_poison();
    if matches!(
        cache.get(chat_id),
        Some(ChatMenuState::InFlight { dirty: true })
    ) {
        cache.insert(
            chat_id.to_string(),
            ChatMenuState::InFlight { dirty: false },
        );
        true
    } else {
        cache.insert(
            chat_id.to_string(),
            if ok {
                ChatMenuState::Registered(Some(payload))
            } else {
                ChatMenuState::Registered(None)
            },
        );
        false
    }
}

/// Refresh one chat's per-user command menu; a cache hit or a request already in flight coalesces
/// (with one more pass for the newest state), and every failure is logged and fail-open.
async fn refresh_chat_menu(
    services: &ChannelServices,
    http_client: &reqwest::Client,
    api_base: &str,
    bot_token: &str,
    cache: &std::sync::Arc<std::sync::Mutex<HashMap<String, ChatMenuState>>>,
    chat_id: &str,
    cancel: &tokio_util::sync::CancellationToken,
) {
    let Some(user_name) = services.accounts.resolve_address(NAME, chat_id).await else {
        return;
    };
    let mut owns = false;
    loop {
        let entries = user_command_entries(services, &user_name).await;
        let scope = serde_json::json!({
            "type": "chat",
            "chat_id": chat_id.parse::<i64>().map_or_else(
                |_| serde_json::Value::String(chat_id.to_string()),
                serde_json::Value::from,
            ),
        });
        // An empty menu is cleared rather than set: a Bot API that rejects an empty command list
        // would otherwise leave the chat's old menu in place.
        let (url, body) = if entries.is_empty() {
            (
                bot_api_url(api_base, bot_token, "deleteMyCommands"),
                serde_json::json!({ "scope": scope }),
            )
        } else {
            (
                bot_api_url(api_base, bot_token, "setMyCommands"),
                serde_json::json!({
                    "scope": scope,
                    "commands": entries
                        .iter()
                        .map(|(cmd, desc)| serde_json::json!({ "command": cmd, "description": desc }))
                        .collect::<Vec<_>>(),
                }),
            )
        };
        let payload_str = body.to_string();

        if !owns && !claim_chat_menu(cache, chat_id, &payload_str) {
            return;
        }

        let ok = tokio::select! {
            () = cancel.cancelled() => {
                cache.lock().unwrap_poison().remove(chat_id);
                return;
            }
            ok = post_my_commands(http_client, &url, &body) => ok,
        };
        if !finish_chat_menu(cache, chat_id, payload_str, ok) {
            return;
        }
        owns = true;
    }
}

/// POST a Bot API command-menu request: `true` on success, a logged warning and `false` on
/// failure, so callers reset their change detection and retry.
async fn post_my_commands(client: &reqwest::Client, url: &str, body: &serde_json::Value) -> bool {
    match client.post(url).json(body).send().await {
        Ok(resp) if resp.status().is_success() => {
            tracing::debug!("Telegram bot command menu request succeeded");
            true
        }
        Ok(resp) => {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            tracing::warn!(
                status = %status,
                body = %body,
                "Telegram command menu request returned unsuccessful status"
            );
            false
        }
        Err(e) => {
            tracing::warn!(
                error = %e.without_url(),
                "Failed to call Telegram command menu API"
            );
            false
        }
    }
}

/// `(command, description)` pairs for a user's menu, from the product's decision about what that
/// account is offered.
#[must_use]
pub async fn user_command_entries(
    services: &ChannelServices,
    user_name: &str,
) -> Vec<(String, String)> {
    services
        .accounts
        .command_menu(user_name)
        .await
        .into_iter()
        .map(|command| match command {
            MenuCommand::Board => ("board".to_string(), BOARD_COMMAND_DESC.to_string()),
            MenuCommand::Archive => ("archive".to_string(), ARCHIVE_COMMAND_DESC.to_string()),
            MenuCommand::Update => ("update".to_string(), UPDATE_COMMAND_DESC.to_string()),
            MenuCommand::Agents => ("agents".to_string(), AGENTS_COMMAND_DESC.to_string()),
        })
        .collect()
}

#[cfg(test)]
#[path = "tests.rs"]
pub(crate) mod tests;
