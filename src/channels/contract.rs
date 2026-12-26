//! The channel interface: the one vocabulary a transport and the product share.
//!
//! It names only its own types and general-purpose crates (`std`, `serde`, `serde_json`, `anyhow`,
//! `async-trait`, `regex`, `strum`, `reqwest`, `tokio`, `image`, `base64`, `unicode-normalization`,
//! `unicase`) — no ticket, store, config or pipeline. That is what lets this file become a
//! package of its own, and it holds by review: nothing here names the product. The intended
//! package split has two directions: the package must not depend on the product, and the product
//! may depend on the package.
//!
//! Every struct is `#[non_exhaustive]`, so a field added later never breaks a transport: a type a
//! transport *constructs* has a constructor (or `Default`, where an empty value means something),
//! while [`ChannelServices`] is only ever handed over whole — the product builds the one instance,
//! so it needs none until the package split makes a field-by-field literal impossible. The
//! fieldless enums are closed sets on purpose — the relay modes, the marker kinds the grammar's
//! pattern is generated from, the commands an account is offered — so a new variant is a compile
//! error at every match rather than a case a transport silently misses.
//!
//! No transport's wire shape appears here: a channel stamps [`ChannelMessage::sent_at`] rather
//! than carrying the Bot API's `update_date` — the one exception is the raw platform update JSON
//! [`IntakeJournal::hold`] takes to hold a polled batch. The control plane is the same split: a
//! channel answers its own commands through [`Channel::handle_control`], so what a command *is*
//! stays the transport's and what it *means* stays the product's ([`Operations`]).
//!
//! The services a channel is handed are here too, and arrive in one [`ChannelServices`] when the
//! channel is built — never looked up by the channel itself. The credential claim
//! ([`CredentialOwner`]) is installed by the product at boot, before any channel exists. The
//! media-marker grammar ([`MediaMarkerKind`]) and its target semantics ([`media_target`]) are code
//! both sides share, so every channel delivers a produced file the same way; the pure text, name
//! and path vocabulary both speak lives in the `primitives` module re-exported below, so neither
//! side reaches into the other for it.

pub mod media_target;
mod primitives;
// The shared vocabulary. `util` re-exports these from here rather than duplicating them, so there is
// one definition of each; `contract.rs` holds the interface, `primitives.rs` every self-contained rule.
// This list is the seam: nothing crosses by glob.
pub use primitives::{
    DATA_URI_OMITTED_PREFIX, DELIVERABLE_IMAGE_EXTENSIONS, INBOUND_IMAGE_MAX_INPUT_BYTES,
    UnwrapPoison, canonical_or_self, caseless_name_key, decode_html_entities, escape_html,
    extension_of, file_name_or_path, has_extension, image_format_native_label, is_http_url,
    is_line_break, is_video_extension, name_stem, neutralized_name, none_if_empty,
    normalize_reply_text, push_escaped, strip_verbatim_prefix, truncate, truncate_bytes,
    video_extension, video_mime_type, with_block_in_place,
};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};
use std::time::Duration;

/// What a channel can do beyond carrying text; a caller asks before it uses one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Capabilities {
    pub typing: bool,
}

impl Capabilities {
    #[must_use]
    pub const fn all() -> Self {
        Self { typing: true }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
#[non_exhaustive]
pub struct ReplyReference {
    pub author: String,
    pub snippet: String,
}

impl ReplyReference {
    #[must_use]
    pub fn new(author: impl Into<String>, snippet: impl Into<String>) -> Self {
        Self {
            author: author.into(),
            snippet: snippet.into(),
        }
    }
}

/// An inbound message, in the shape every transport shares. `Default` is an **undeliverable**
/// placeholder — never dispatch it. The one shape that legitimately carries an empty `content` is
/// a collected burst, whose text lives in its [`parts`](Self::parts).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
#[non_exhaustive]
pub struct ChannelMessage {
    /// The user's canonical name, resolved from the channel binding at auth time — never derived
    /// from a channel's own handle.
    pub user_name: String,
    pub reply_target: String,
    pub content: String,
    /// What the owner's own bubble shows, when it differs from [`content`](Self::content): a
    /// video's timeline reaches the model with its pictures as ordinary `[IMAGE:]` markers while
    /// the bubble shows it without them; a recording's transcript reaches the model with its saved
    /// location on the line under it while the bubble shows the transcript alone. `None` means the
    /// two are the same.
    pub display_content: Option<String>,
    /// The channel this message came from, as the channel names itself.
    pub channel: String,
    pub workspace: String,
    /// Optimistic message id set by a surface that renders its own bubble first, so the confirmed
    /// one replaces it; `None` for channels that do not. A negative number in the surface's own
    /// local range, so it never collides with a stored row id.
    #[serde(default, deserialize_with = "deserialize_optimistic_id")]
    pub optimistic_id: Option<i64>,
    pub reply_reference: Option<ReplyReference>,
    /// The staging directories this message may read, copy from and delete — nothing outside them.
    pub attachment_dirs: Vec<String>,
    /// The largest attachment this message's producer delivers intact, in bytes; a bigger one is
    /// saved and never read whole. `None` for a producer with no bound.
    pub attachment_limit: Option<u64>,
    /// The messages a collected burst is composed of, in send order, when the channel merged
    /// several into one request. Empty for a message delivered on its own. One level deep — a part
    /// never carries parts.
    pub parts: Vec<ChannelMessage>,
    /// When the channel stamped the message, in Unix seconds — never this product's clock.
    pub sent_at: Option<i64>,
    /// The channel marked the message as forwarded, decided from its own fields and never from
    /// rendered text.
    pub forwarded: bool,
    /// `content` is structured rich content, never read as control input.
    pub rich: bool,
    /// `content` leads with a voice transcript; the dispatch log names it without its content.
    pub dictated: bool,
    /// The ledger entries this message stands for, settled once the pipeline has durably accepted
    /// it. Transport bookkeeping: never part of the durable acceptance payload.
    #[serde(skip)]
    pub intake: Vec<i64>,
    /// The platform account the intake ledger entries belong to.
    #[serde(skip)]
    pub intake_account: Option<String>,
    /// The durable acceptance record id this message stands for (channels without an intake
    /// ledger).
    #[serde(skip)]
    pub inbound_id: Option<String>,
    /// The platform chat this message came from, when the channel can name it: the key a delivery's
    /// `chat` is matched by when a reply resolves its row. `None` when the channel cannot.
    #[serde(default)]
    pub chat: Option<String>,
    /// The platform message id this message replies to, when the channel reports one; the product
    /// looks the replied-to row up by it.
    #[serde(default)]
    pub reply_to_message_id: Option<i64>,
    /// The row id this message replies to, when a local surface already knows it (the GUI log, the
    /// chat CLI): the thread link, without a channel lookup.
    #[serde(default)]
    pub reply_to_row: Option<i64>,
}

/// Read an optimistic id as a number, or as a legacy string id (a numeric string parses; any
/// other old surface id becomes `None`) so a message persisted before the numeric ids replays.
fn deserialize_optimistic_id<'de, D>(deserializer: D) -> Result<Option<i64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum Id {
        Number(i64),
        Text(String),
    }
    Ok(match Option::<Id>::deserialize(deserializer)? {
        Some(Id::Number(id)) => Some(id),
        Some(Id::Text(text)) => text.parse().ok(),
        None => None,
    })
}

impl ChannelMessage {
    /// The three fields without which a message is not routable, and nothing else: a channel sets
    /// the remaining public fields after it, so construction never names the whole shape.
    #[must_use]
    pub fn new(
        user_name: impl Into<String>,
        channel: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Self {
            user_name: user_name.into(),
            channel: channel.into(),
            content: content.into(),
            ..Self::default()
        }
    }
}

/// A sender as the channel observed them: the channel's own facts, never a resolved account.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct SenderIdentity {
    pub numeric_id: Option<String>,
    pub nickname: Option<String>,
}

impl SenderIdentity {
    #[must_use]
    pub fn new(numeric_id: Option<String>, nickname: Option<String>) -> Self {
        Self {
            numeric_id,
            nickname,
        }
    }
}

/// The reserved handle a sender with no `@username` carries, and the sentinel no account may bind.
pub const SENDER_HANDLE_UNKNOWN: &str = "unknown";

/// A command the product offers an account, named by what it does, not by a channel's spelling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MenuCommand {
    Board,
    Archive,
    Update,
    Agents,
}

#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct SendMessage {
    /// The body; empty sends media alone, or the code blocks when [`Self::code_blocks`] is set.
    pub content: String,
    pub recipient: String,
    /// Workspace roots anchoring outbound media markers: a relative marker names a file in the
    /// first root that has it, and `[FILE:]` delivery is confined to these roots; empty = nothing
    /// deliverable.
    pub file_roots: Vec<PathBuf>,
    /// Deliver `content` as literal text: no markdown restyling and no media-marker parsing.
    pub literal: bool,
    /// When non-empty, `content` is ignored and each block is delivered as its own preformatted
    /// code block, in order, with its text preserved verbatim.
    pub code_blocks: Vec<String>,
}

impl SendMessage {
    #[must_use]
    pub fn new(content: impl Into<String>, recipient: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            recipient: recipient.into(),
            file_roots: Vec::new(),
            literal: false,
            code_blocks: Vec::new(),
        }
    }

    /// Each block is delivered as its own preformatted code block, in order.
    #[must_use]
    pub fn code_blocks(blocks: Vec<String>, recipient: impl Into<String>) -> Self {
        Self {
            code_blocks: blocks,
            ..Self::new(String::new(), recipient)
        }
    }

    #[must_use]
    pub fn file_roots(mut self, file_roots: Vec<PathBuf>) -> Self {
        self.file_roots = file_roots;
        self
    }

    #[must_use]
    pub fn literal(mut self) -> Self {
        self.literal = true;
        self
    }
}

/// One media marker a transport could not attach: `marker` as the reply wrote it, without
/// credentials.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct RefusedMarker {
    pub marker: String,
    pub reason: String,
}

impl RefusedMarker {
    #[must_use]
    pub fn new(marker: impl Into<String>, reason: impl Into<String>) -> Self {
        Self {
            marker: marker.into(),
            reason: reason.into(),
        }
    }
}

/// One message a channel actually delivered: the address it went to and the platform's own message
/// id, which the product keeps in the message row's `channel_refs` so an incoming reply can find
/// the row it answers.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
#[non_exhaustive]
pub struct DeliveryRef {
    pub channel: String,
    /// The platform chat the message landed in (the recipient's chat id, without a topic).
    pub chat: String,
    /// The topic (forum thread) it landed in, when the recipient named one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub topic: Option<String>,
    pub message_id: i64,
}

impl DeliveryRef {
    #[must_use]
    pub fn new(
        channel: impl Into<String>,
        chat: impl Into<String>,
        topic: Option<String>,
        message_id: i64,
    ) -> Self {
        Self {
            channel: channel.into(),
            chat: chat.into(),
            topic,
            message_id,
        }
    }
}

#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct SendOutcome {
    pub refused: Vec<RefusedMarker>,
    /// Every message the channel delivered, in send order.
    pub deliveries: Vec<DeliveryRef>,
}

impl SendOutcome {
    #[must_use]
    pub fn refused(refused: Vec<RefusedMarker>) -> Self {
        Self {
            refused,
            deliveries: Vec::new(),
        }
    }

    #[must_use]
    pub fn with_deliveries(mut self, deliveries: Vec<DeliveryRef>) -> Self {
        self.deliveries = deliveries;
        self
    }
}

/// A send that failed, carrying what it did first, so a resend does not lose the reply's text.
#[derive(Debug)]
#[non_exhaustive]
pub struct SendFailure {
    pub error: anyhow::Error,
    /// Whether the message body reached the owner before the failure.
    pub delivered: bool,
    /// The markers refused before the failure, in the order they were found.
    pub refused: Vec<RefusedMarker>,
    /// The messages that did land before the failure.
    pub deliveries: Vec<DeliveryRef>,
}

impl SendFailure {
    #[must_use]
    pub fn new(error: anyhow::Error) -> Self {
        Self {
            error,
            delivered: false,
            refused: Vec::new(),
            deliveries: Vec::new(),
        }
    }

    #[must_use]
    pub fn delivered(mut self, delivered: bool) -> Self {
        self.delivered = delivered;
        self
    }

    #[must_use]
    pub fn refused(mut self, refused: Vec<RefusedMarker>) -> Self {
        self.refused = refused;
        self
    }

    #[must_use]
    pub fn with_deliveries(mut self, deliveries: Vec<DeliveryRef>) -> Self {
        self.deliveries = deliveries;
        self
    }
}

impl std::fmt::Display for SendFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.error)
    }
}

impl std::error::Error for SendFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.error.as_ref())
    }
}

/// One released burst as the durable record keeps it: who sent it, where, how many parts it held,
/// which rule released it, and when each part was taken in.
///
/// A released group is always exactly one request — the parts travel in the one envelope the
/// collector hands over — so the record carries the parts and not a turn count.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct BurstRecord {
    pub user_name: String,
    pub reply_target: String,
    pub parts: usize,
    /// The window that applied, or the cap, control or stop that cut the group short of one.
    pub released_by: &'static str,
    pub released_at: String,
    /// One entry per part, oldest first: the platform's own time for the update and the moment the
    /// collector took the part in, both RFC 3339 — the two facts that decide whether a burst split,
    /// and where.
    pub part_times: String,
}

impl BurstRecord {
    #[must_use]
    pub fn new(
        user_name: impl Into<String>,
        reply_target: impl Into<String>,
        parts: usize,
        released_by: &'static str,
        released_at: impl Into<String>,
        part_times: impl Into<String>,
    ) -> Self {
        Self {
            user_name: user_name.into(),
            reply_target: reply_target.into(),
            parts,
            released_by,
            released_at: released_at.into(),
            part_times: part_times.into(),
        }
    }
}

/// The durable record of a channel's inbound stream: an event is recorded before the intake
/// acknowledges it, and only an event the record holds is handed on. The record, not a stream
/// position, is what keeps an event from being taken up twice.
#[async_trait]
pub trait IntakeLedger: Send + Sync {
    /// One run's handle onto the record: the channel, the identity it claims under, the account.
    fn claim(
        &self,
        channel: &'static str,
        claim: Arc<str>,
        account_id: &str,
    ) -> Arc<dyn IntakeJournal>;

    async fn age_out(&self, channel: &'static str) -> anyhow::Result<u64>;

    /// A fresh claim identity for one listening run: unique across processes, so no run takes up
    /// an event it is already handling.
    fn new_claim(&self) -> String;
}

/// One run's handle onto the [`IntakeLedger`]: what it records, settles and takes up.
#[async_trait]
pub trait IntakeJournal: Send + Sync {
    fn account_id(&self) -> &str;

    /// Take the durable hold on one unit of a polled batch for this run, and report the events it
    /// recorded; one the record already holds is left out, not failed — the platform re-offers it.
    async fn hold(&self, updates: &[&serde_json::Value]) -> anyhow::Result<Vec<i64>>;

    /// Settle these events — handed on, or deliberately unanswered — reporting whether the record
    /// took the decision, so a caller that would act again can stay silent when it did not.
    async fn settle(&self, ids: &[i64]) -> bool;

    /// Settle these events but keep the event body: an event closed because nothing in it could be
    /// read is the one case where the body is the record of what arrived.
    async fn settle_keeping_payload(&self, ids: &[i64]) -> bool;

    async fn take_over(&self) -> anyhow::Result<Vec<serde_json::Value>>;

    /// Record a released burst. Fail-open: a failure must not cost the message its hand-over.
    async fn record_burst(&self, record: &BurstRecord);
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RelayMode {
    #[default]
    Platform,
    Local,
}

/// The product's local relay, as a channel asks about it: read live, so a restart is what a channel
/// sees. Its whole lifecycle is the product's and is never the channel's business.
pub trait LocalRelay: Send + Sync {
    fn mode(&self) -> RelayMode;

    fn address(&self) -> Option<String>;

    /// The folder the relay lands incoming files in: the only source of a local hand-over.
    fn incoming_dir(&self) -> Option<PathBuf>;

    fn ready(&self) -> bool;
}

/// The product's promise about where an inbound message's files live: under
/// [`Self::root`]/[`Self::dir_name`], and everything later refuses a path outside it.
pub trait Staging: Send + Sync {
    fn root(&self) -> PathBuf;

    fn dir_name(&self, scope: &str, id: i64) -> String;

    /// Whether `path` lies inside one of `roots`, judged as written — a nonexistent path included.
    fn contains(&self, path: &Path, roots: &[PathBuf]) -> bool;
}

/// The product's outbound http: every channel request goes through it, so its rules — denied
/// networks, identity headers, TLS provider — apply.
#[async_trait]
pub trait OutboundHttp: Send + Sync {
    fn client(&self, bound: Duration) -> reqwest::Client;

    /// The same client, following no redirect of its own: [`Self::get_guarded`] screens each hop.
    fn client_without_redirects(&self, bound: Duration) -> reqwest::Client;

    /// `GET url` through the address screen, following a redirect only where the screen allows it.
    async fn get_guarded(
        &self,
        client: &reqwest::Client,
        url: &str,
    ) -> anyhow::Result<reqwest::Response>;

    async fn error_body(&self, response: reqwest::Response, context: &str) -> String;
}

/// The credential the channel that owns it reads, as the product stores it.
pub trait ChannelCredential: Send + Sync {
    fn value(&self) -> Option<String>;
}

/// Who a sender is and which commands an account is offered, as the product decides it.
#[async_trait]
pub trait Accounts: Send + Sync {
    /// The account `sender` is, by the product's canonical name, or `None` when the product does
    /// not serve them; `channel` and `address` are where the message arrived, recorded as the
    /// account's delivery address on first contact.
    async fn resolve_sender(
        &self,
        channel: &str,
        sender: &SenderIdentity,
        address: &str,
    ) -> anyhow::Result<Option<String>>;

    async fn resolve_address(&self, channel: &str, address: &str) -> Option<String>;

    /// Which of the channel's commands the product offers `user_name`, in menu order.
    async fn command_menu(&self, user_name: &str) -> Vec<MenuCommand>;

    /// Every address the product has bound on `channel`, for a transport refreshing what it
    /// registered server-side for its chats.
    async fn known_addresses(&self, channel: &str) -> Vec<String>;
}

/// The `/errors` reply: a plain notice, or the newest log issues to render as code blocks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ErrorsListing {
    /// A plain-text answer: refusal, empty store or load failure.
    Notice(String),
    /// The newest log issues, each formatted in full.
    Entries(Vec<String>),
}

/// The product's answers to the channel's control plane: the board, active agents, archive and log
/// issues, a conversation's session, the update flow and the Issues view.
///
/// A method that answers a person returns the text already worded — the channel never decides what
/// a person is told — while a method that acts returns nothing and does its own delivery.
#[async_trait]
pub trait Operations: Send + Sync {
    async fn board_listing(&self, user_name: &str) -> String;

    /// The `/agents` reply: a readable listing of active agents for this caller's account.
    async fn agents_listing(&self, user_name: &str) -> String;

    async fn archive(&self, user_name: &str, command: &str, stray: bool) -> String;

    /// The `/errors` reply: a plain notice, or the newest log issues each in full.
    async fn errors_listing(&self, user_name: &str) -> ErrorsListing;

    /// Clear the session `message` belongs to and deliver the reply.
    async fn clear_session(&self, message: &ChannelMessage);

    fn unreadable_notice(&self) -> &'static str;

    async fn note_unreadable(&self, user_name: &str, kind: &'static str);

    async fn request_update(&self, message: &ChannelMessage);

    /// Record a refused media marker in the Issues view, attributed to the workspace `path` belongs
    /// to among `roots`; `written` is the target as the refusal quotes it, `reason` why it failed.
    fn record_refused_marker(&self, written: &str, reason: &str, path: &Path, roots: &[PathBuf]);

    fn record_repaired_marker(&self, written: &str, repaired: &Path, roots: &[PathBuf]);
}

/// Delivering on a channel the product has registered, instead of reaching for a transport.
#[async_trait]
pub trait Outbound: Send + Sync {
    async fn send(&self, channel: &str, message: &SendMessage) -> anyhow::Result<()>;

    async fn reply(&self, message: &ChannelMessage, content: &str) -> anyhow::Result<()>;

    /// Reply with literal text: no markdown restyling and no attachment-marker interpretation.
    async fn reply_literal(&self, message: &ChannelMessage, content: &str) -> anyhow::Result<()>;

    /// Reply with each block as its own preformatted code block, its text preserved verbatim.
    async fn reply_code_blocks(
        &self,
        message: &ChannelMessage,
        blocks: &[String],
    ) -> anyhow::Result<()>;
}

/// The product's wind-down, as a channel observes it: the channel asks, never decides.
#[async_trait]
pub trait WindDown: Send + Sync {
    /// Whether the product is draining: in-flight work finishes its round, new work is refused.
    fn is_draining(&self) -> bool;

    fn is_aborting(&self) -> bool;

    async fn draining(&self);

    async fn stopped(&self);

    /// Sleep for `duration`, ending early when the product drains or stops.
    async fn pause(&self, duration: Duration);
}

/// A channel's claim on the config keys it owns, and the check a value must pass before storing.
/// Installed at boot and outliving every reload, so a live channel is never asked.
#[derive(Clone)]
#[non_exhaustive]
pub struct CredentialOwner {
    /// The channel that owns `keys`, as [`Channel::name`] spells it.
    pub channel: &'static str,
    pub keys: &'static [&'static str],
    /// The check a value for one of `keys` must pass, and what it identifies: a bot name or handle.
    pub validate: Arc<dyn Fn(String) -> ValidateFuture + Send + Sync>,
}

impl CredentialOwner {
    #[must_use]
    pub fn new(
        channel: &'static str,
        keys: &'static [&'static str],
        validate: impl Fn(String) -> ValidateFuture + Send + Sync + 'static,
    ) -> Self {
        Self {
            channel,
            keys,
            validate: Arc::new(validate),
        }
    }
}

pub type ValidateFuture =
    std::pin::Pin<Box<dyn std::future::Future<Output = anyhow::Result<String>> + Send>>;

/// The longest path a media-marker refusal quotes: a pointer to what was tried.
pub const RECORDED_PATH_MAX_CHARS: usize = 400;

#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::EnumIter)]
pub enum MediaMarkerKind {
    Image,
    Audio,
    Video,
    File,
}

impl MediaMarkerKind {
    #[must_use]
    pub const fn token(self) -> &'static str {
        match self {
            Self::Image => "IMAGE",
            Self::Audio => "AUDIO",
            Self::Video => "VIDEO",
            Self::File => "FILE",
        }
    }

    #[must_use]
    pub fn noun(self) -> String {
        self.token().to_ascii_lowercase()
    }
}

/// Matches `[IMAGE:path]`, `[AUDIO:path]`, `[VIDEO:path]` or `[FILE:path]`, any casing.
/// **Invariant:** enrichment strips only AUDIO and VIDEO; IMAGE markers stay for native image parts
/// and FILE ones for the workspace handle.
pub static MEDIA_MARKER_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
    use strum::IntoEnumIterator as _;
    let kinds = MediaMarkerKind::iter()
        .map(MediaMarkerKind::token)
        .collect::<Vec<_>>()
        .join("|");
    regex::Regex::new(&format!(r"(?i)\[(?P<kind>{kinds}):(?P<path>[^\]\r\n]+)\]"))
        .expect("MEDIA_MARKER_RE must compile")
});

#[must_use]
pub fn has_media_marker(text: &str, kind: MediaMarkerKind) -> bool {
    let prefix = format!("[{}:", kind.token());
    text.as_bytes()
        .windows(prefix.len())
        .any(|window| window.eq_ignore_ascii_case(prefix.as_bytes()))
}

/// The kind and path of a [`MEDIA_MARKER_RE`] capture, the path borrowed from the haystack; the
/// pattern is generated from [`MediaMarkerKind`], so the two cannot drift.
///
/// # Panics
///
/// If a group is missing or names no kind.
#[must_use]
pub fn parse_media_marker<'h>(caps: &regex::Captures<'h>) -> (MediaMarkerKind, &'h str) {
    use strum::IntoEnumIterator as _;
    let token = caps
        .name("kind")
        .expect("parse_media_marker: expected 'kind' group")
        .as_str();
    let kind = MediaMarkerKind::iter()
        .find(|kind| kind.token().eq_ignore_ascii_case(token))
        .expect("the pattern is generated from these kinds, so one of them matched");
    let path = caps
        .name("path")
        .expect("parse_media_marker: expected 'path' group")
        .as_str();
    (kind, path)
}

/// The raw, untrimmed path of every `[IMAGE:…]` marker in `text`, in order. Matches only what
/// [`MEDIA_MARKER_RE`] matches, so empty `[IMAGE:]` and unclosed fragments yield nothing — the
/// same predicate image stripping uses.
pub fn image_marker_targets(text: &str) -> impl Iterator<Item = &str> {
    MEDIA_MARKER_RE.captures_iter(text).filter_map(|caps| {
        let (kind, path) = parse_media_marker(&caps);
        (kind == MediaMarkerKind::Image).then_some(path)
    })
}

/// Everything the product gives a channel, handed over at construction: it looks nothing up itself.
#[derive(Clone)]
#[non_exhaustive]
pub struct ChannelServices {
    pub intake: Arc<dyn IntakeLedger>,
    pub relay: Arc<dyn LocalRelay>,
    pub staging: Arc<dyn Staging>,
    pub http: Arc<dyn OutboundHttp>,
    pub credential: Arc<dyn ChannelCredential>,
    pub accounts: Arc<dyn Accounts>,
    pub operations: Arc<dyn Operations>,
    pub outbound: Arc<dyn Outbound>,
    pub wind_down: Arc<dyn WindDown>,
}

/// One transport: it delivers outbound messages, produces inbound ones, and reports what else it
/// can do. Optional operations default optimistically — `stop` reports done and `is_ready` is
/// `true` — so a caller asks [`capabilities`](Self::capabilities) before relying on one.
#[async_trait]
pub trait Channel: Send + Sync {
    /// The name this channel is registered under and carries in [`ChannelMessage::channel`].
    fn name(&self) -> &'static str;

    /// What this channel can do beyond carrying text: nothing but plain text until it says
    /// otherwise.
    fn capabilities(&self) -> Capabilities {
        Capabilities::default()
    }

    /// The error carries the refusals collected before the failure, so no caller can lose them.
    async fn send(&self, message: &SendMessage) -> Result<SendOutcome, SendFailure>;

    async fn listen(&self, tx: tokio::sync::mpsc::Sender<ChannelMessage>) -> anyhow::Result<()>;

    /// Answer `message` here when it is this channel's own control input, `true` when it was dealt
    /// with, `false` for content the agent must see.
    async fn handle_control(&self, _message: &ChannelMessage) -> bool {
        false
    }

    /// Stop taking new work and wait for what is in flight, up to the channel's own bound.
    /// `Ok(false)` when it is still winding down — the caller then waits it out again rather than
    /// assuming it gone.
    async fn stop(&self) -> anyhow::Result<bool> {
        Ok(true)
    }

    /// Whether the channel can deliver right now: `false` while a local relay it needs is coming
    /// up.
    fn is_ready(&self) -> bool {
        true
    }

    fn endpoint(&self) -> Option<String> {
        None
    }

    async fn start_typing(&self, _recipient: &str) -> anyhow::Result<()> {
        Ok(())
    }

    /// The address a known user is reachable at, or `None` when the channel cannot address one.
    fn resolve_recipient(&self, _user_name: &str, _reply_target: &str) -> Option<String> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_marker_targets_yields_raw_paths_in_order() {
        let text = "see [IMAGE: /tmp/a.png] [AUDIO:/tmp/s.mp3] [image:/tmp/b.png] \
                    [FILE:/tmp/f.txt] [IMAGE:] [IMAGE:unclosed";
        let paths: Vec<&str> = image_marker_targets(text).collect();
        assert_eq!(paths, [" /tmp/a.png", "/tmp/b.png"]);
    }

    #[test]
    fn a_persisted_optimistic_id_replays_from_a_number_or_a_legacy_string() {
        let parse = |value: &str| -> Option<i64> {
            serde_json::from_str::<ChannelMessage>(&format!(r#"{{"optimistic_id":{value}}}"#))
                .expect("a persisted message still parses")
                .optimistic_id
        };
        assert_eq!(parse("-7"), Some(-7));
        assert_eq!(parse("\"42\""), Some(42));
        assert_eq!(parse("\"V1StGXR8_Z5jdHi6B-myT\""), None);
        assert_eq!(parse("null"), None);
    }
}
