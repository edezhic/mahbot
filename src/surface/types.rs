//! Serializable data types of the surface: media references, chat messages, board filters,
//! commit statistics and diffs. Only these cross the boundary — never a head path.

use serde::{Deserialize, Serialize};

pub use crate::pipeline::board::{Ticket, TicketPhase};

/// What kind of media an object is. `Voice` is a recording saved in the workspace's
/// `uploads/voice-messages/` folder and transcribed; `Audio` is an attached audio file that stays
/// a file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaKind {
    Image,
    Video,
    Audio,
    Voice,
    File,
}

impl MediaKind {
    /// The marker token this kind is written as in stored text.
    #[must_use]
    pub fn marker(self) -> crate::channels::MediaMarkerKind {
        match self {
            Self::Image => crate::channels::MediaMarkerKind::Image,
            Self::Video => crate::channels::MediaMarkerKind::Video,
            Self::Audio => crate::channels::MediaMarkerKind::Audio,
            Self::Voice => crate::channels::MediaMarkerKind::Voice,
            Self::File => crate::channels::MediaMarkerKind::File,
        }
    }

    #[must_use]
    pub fn from_marker(kind: crate::channels::MediaMarkerKind) -> Self {
        match kind {
            crate::channels::MediaMarkerKind::Image => Self::Image,
            crate::channels::MediaMarkerKind::Video => Self::Video,
            crate::channels::MediaMarkerKind::Audio => Self::Audio,
            crate::channels::MediaMarkerKind::Voice => Self::Voice,
            crate::channels::MediaMarkerKind::File => Self::File,
        }
    }

    /// The stored `media_objects.kind` token.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Video => "video",
            Self::Audio => "audio",
            Self::Voice => "voice",
            Self::File => "file",
        }
    }

    #[must_use]
    pub fn parse(token: &str) -> Option<Self> {
        match token {
            "image" => Some(Self::Image),
            "video" => Some(Self::Video),
            "audio" => Some(Self::Audio),
            "voice" => Some(Self::Voice),
            "file" => Some(Self::File),
            _ => None,
        }
    }

    /// The label for an inline image payload, which has no meaningful file name.
    pub const INLINE_IMAGE_LABEL: &str = "🖼️ image";

    /// The label a plain-text rendition shows for media of this kind named `name`.
    #[must_use]
    pub fn label_for(self, name: &str) -> String {
        match self {
            Self::Image => format!("🖼️ {name}"),
            Self::File => format!("📄 {name}"),
            Self::Audio => format!("🎵 {name}"),
            Self::Video => format!("🎬 Video: {name}"),
            Self::Voice => format!("🔊 {name}"),
        }
    }
}

/// Where a media reference's bytes live. Head objects are fetched by id; remote addresses and
/// inline `data:` payloads are not head files and keep their existing rendering.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MediaSource {
    #[default]
    Head,
    Remote {
        url: String,
    },
    Inline {
        data_uri: String,
    },
}

/// One media reference: an object on the head addressed by its id, or a legacy remote/inline
/// target. Never a path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaRef {
    /// Head-assigned id; empty for a remote or inline target.
    pub id: String,
    pub kind: MediaKind,
    pub name: String,
    pub mime: Option<String>,
    pub size: u64,
    /// The head file's modification time in Unix milliseconds, so a client can tell a replaced
    /// file from the one it cached; 0 when unknown (remote or inline targets).
    #[serde(default)]
    pub modified: u64,
    #[serde(default)]
    pub source: MediaSource,
}

impl MediaRef {
    /// The label a plain-text rendition shows for this media.
    #[must_use]
    pub fn label(&self) -> String {
        if self.kind == MediaKind::Image && matches!(self.source, MediaSource::Inline { .. }) {
            return MediaKind::INLINE_IMAGE_LABEL.to_string();
        }
        self.kind.label_for(&self.name)
    }

    /// Whether the bytes are a head media object (fetchable by id).
    #[must_use]
    pub fn is_head(&self) -> bool {
        matches!(self.source, MediaSource::Head) && !self.id.is_empty()
    }
}

/// Bytes the client uploads into a head media object.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaUpload {
    pub kind: MediaKind,
    pub name: String,
    #[serde(default)]
    pub mime: Option<String>,
    #[serde(with = "crate::surface::base64_bytes")]
    pub bytes: Vec<u8>,
}

/// One fetched head media object: its reference and its bytes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaBytes {
    pub media: MediaRef,
    #[serde(with = "crate::surface::base64_bytes")]
    pub bytes: Vec<u8>,
}

/// One burst part of a message: its markdown text with the media markers removed, and the media
/// it carried in body order.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MessagePart {
    pub text: String,
    #[serde(default)]
    pub media: Vec<MediaRef>,
}

impl MessagePart {
    /// The part's visible plain text: its media labels, then its text.
    #[must_use]
    pub fn plain_text(&self) -> String {
        let mut out = self
            .media
            .iter()
            .map(MediaRef::label)
            .collect::<Vec<_>>()
            .join("\n");
        if !self.text.is_empty() {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&self.text);
        }
        out
    }
}

/// One visible chat row as the surface delivers it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub id: i64,
    pub direction: crate::ChatDirection,
    pub role: Option<String>,
    pub created_at: String,
    pub finished_at: Option<String>,
    pub channel: String,
    pub status: String,
    pub reply_to: Option<i64>,
    pub thread: i64,
    pub parts: Vec<MessagePart>,
}

impl ChatMessage {
    /// The message's visible plain text: burst parts joined by their divider, media by label.
    #[must_use]
    pub fn plain_text(&self) -> String {
        self.parts
            .iter()
            .map(MessagePart::plain_text)
            .collect::<Vec<_>>()
            .join(crate::chat::BURST_DIVIDER)
    }
}

/// One `chat history` query; the account comes from the request identity.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatHistoryQuery {
    #[serde(default)]
    pub limit: Option<i64>,
    #[serde(default)]
    pub before: Option<i64>,
    #[serde(default)]
    pub after: Option<i64>,
    #[serde(default)]
    pub thread: Option<i64>,
}

/// One unfinished row in a chat state snapshot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveRow {
    pub id: i64,
    pub status: String,
}

/// The chat state of one account: session, turn, live agent, unfinished rows, counters and typing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatState {
    pub user: String,
    pub conversation: Option<String>,
    pub activity_at: Option<String>,
    pub turn_running: bool,
    pub live: bool,
    pub active_rows: Vec<ActiveRow>,
    pub message_count: i64,
    pub token_length: i64,
    pub context_block_len: i64,
    pub typing: bool,
}

/// What the head can say about voice: the speech model's presence and load, and whether a
/// transcription is running. The microphone itself belongs to the client.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceAvailability {
    pub model_present: bool,
    pub model_loaded: bool,
    pub transcribing: bool,
}

/// One part of a sent message: its text, the media it carries, and the channel's quoted reply
/// reference.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatSendPart {
    pub text: String,
    #[serde(default)]
    pub media: Vec<MediaRef>,
    /// The channel's quoted reply reference, kept for the mirrored quote and the work JSON.
    #[serde(default)]
    pub reply_reference: Option<crate::channels::ReplyReference>,
}

/// How a chat send's idempotency key is scoped: a local surface send keys in the surface's own
/// space; a channel send keys in the channel's own space, under its ledger account when it has one.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ChatSendScope {
    /// A local surface client (GUI, CLI, wake-word): keyed in the surface space.
    #[default]
    Surface,
    /// A channel: keyed in the channel's space under its optional ledger account.
    Channel {
        #[serde(default)]
        account: Option<String>,
    },
}

/// One chat send: its parts (a burst is several, a lone message one), optional reply target,
/// idempotency key and the caller's origin channel. `correlation` is echoed back in the result and
/// the event so the subscriber reconciles its optimistic bubble.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatSendRequest {
    #[serde(default)]
    pub parts: Vec<ChatSendPart>,
    #[serde(default)]
    pub reply_to: Option<i64>,
    #[serde(default)]
    pub idempotency_key: Option<String>,
    #[serde(default)]
    pub idempotency_scope: ChatSendScope,
    #[serde(default)]
    pub channel: Option<String>,
    #[serde(default)]
    pub correlation: Option<String>,
    /// The transport's bound for whole-file attachment processing, in bytes.
    #[serde(default)]
    pub attachment_limit: Option<u64>,
    /// Resolve local-file attachment markers in the part text into head media attachments before
    /// the send, under the account's marker rule (`mahbot chat send as`). Other clients upload
    /// their files themselves and leave the markers as written.
    #[serde(default)]
    pub resolve_local_markers: bool,
}

/// The outcome of a chat send.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
#[expect(
    clippy::large_enum_variant,
    reason = "the accepted message is the common variant; the other outcomes carry no data"
)]
pub enum ChatSendOutcome {
    /// The message was accepted; `duplicate` marks a repeated idempotency key. `resync` is set when
    /// the accepted row's metadata could not be read back, so the echo's thread may not match the
    /// stored one: the client should refresh its history. `notices` are the enrichment notices the
    /// sender should be shown (already persisted and broadcast head-side); a channel also delivers
    /// them through its own transport.
    Accepted {
        message: ChatMessage,
        correlation: Option<String>,
        duplicate: bool,
        #[serde(default)]
        resync: bool,
        #[serde(default)]
        notices: Vec<String>,
    },
    /// The account is not registered with the product.
    UnknownAccount,
}

/// Which tickets a board query lists. `managed_only` restricts to managed workspaces and validates
/// its address (the CLI board); the main page lists every non-archived ticket.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BoardFilter {
    #[serde(default)]
    pub managed_only: bool,
    #[serde(default)]
    pub workspace: Option<String>,
    #[serde(default)]
    pub phase: Option<TicketPhase>,
}

/// One file's line counts in a commit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileStat {
    pub path: String,
    pub additions: i64,
    pub deletions: i64,
}

/// A commit's per-file statistics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommitStats {
    pub files: Vec<FileStat>,
}

/// One file of a commit diff: its parsed diff and the old/new file contents for highlighting.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommitDiffFile {
    pub diff: crate::git::diff_parse::DiffFile,
    pub old_content: Option<String>,
    pub new_content: Option<String>,
}

/// A commit diff computed on the head in the workspace folder.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommitDiff {
    pub workspace: String,
    pub commit_hash: String,
    pub message: Option<String>,
    pub files: Vec<CommitDiffFile>,
}

/// One active agent of the viewer-scoped listing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActiveAgent {
    pub agent_id: String,
    pub conversation_id: String,
    pub row_id: Option<i64>,
    /// The display role: a custom role's name when it has one, else the role token.
    pub role: String,
    /// The built-in or `custom` role token, for icon lookup.
    #[serde(default)]
    pub role_token: String,
    pub branch: Option<String>,
    pub workspace: String,
    pub ticket: Option<String>,
    pub activity: String,
    /// Explicit live activity label for a non-tool LLM phase, when one is set.
    #[serde(default)]
    pub activity_label: Option<String>,
    /// The tool executing right now in the current round, if one is.
    #[serde(default)]
    pub running_tool: Option<String>,
    /// RFC 3339 start of the current round; `None` when no round is in progress.
    #[serde(default)]
    pub round_started_at: Option<String>,
    /// RFC 3339 start time; consumers derive elapsed time from it.
    pub started_at: String,
}

impl ActiveAgent {
    /// The start time as UTC, falling back to `now` when the stored timestamp is unreadable.
    #[must_use]
    pub fn started_at_or(
        &self,
        now: chrono::DateTime<chrono::Utc>,
    ) -> chrono::DateTime<chrono::Utc> {
        chrono::DateTime::parse_from_rfc3339(&self.started_at)
            .map_or(now, |started| started.with_timezone(&chrono::Utc))
    }

    /// The current round's start as UTC; `None` when absent or unreadable.
    #[must_use]
    pub fn round_started_at_utc(&self) -> Option<chrono::DateTime<chrono::Utc>> {
        self.round_started_at
            .as_deref()
            .and_then(|raw| chrono::DateTime::parse_from_rfc3339(raw).ok())
            .map(|started| started.with_timezone(&chrono::Utc))
    }
}

/// One ticket of the `/board` listing, with the diff statistic its line shows.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoardListingEntry {
    pub ticket: Ticket,
    #[serde(default)]
    pub diff_stat: Option<DiffStat>,
}

/// Added/removed line counts shown beside a ticket.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffStat {
    pub added: i64,
    pub removed: i64,
}

/// Where a channel's update request came from, so a post-spawn failure can reach it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdateOrigin {
    pub channel: String,
    pub reply_target: String,
}

/// The result of requesting an update.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum UpdateOutcome {
    Requested,
    InProgress,
    Unavailable,
    CargoMissing { reason: String },
}
