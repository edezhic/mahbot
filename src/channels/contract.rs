//! The channel interface: the one vocabulary a transport and the product share.
//!
//! Refers only to its own types and to general-purpose crates (`std`, `serde`, `serde_json`,
//! `anyhow`, `async-trait`, `regex`, `strum`, `reqwest`, `tokio`, `image`, `base64`,
//! `unicode-normalization`, `unicase`) — no ticket, no store, no config, no pipeline. That is the
//! property that lets this file become a package of its own without a rewrite, and it holds by
//! review: nothing here names the product. The package must not depend on the product, and the
//! toolchain refuses the cycle the other way.
//!
//! Every struct is `#[non_exhaustive]`, so a field added later never breaks a transport written
//! against today's shape: a type a transport *constructs* has a constructor (or `Default` where an
//! empty value means something), and [`ChannelServices`] is only ever handed to it whole — the
//! product builds the one instance and a transport reads it, so it needs no constructor until the
//! package split makes the field-by-field literal impossible. The fieldless enums are closed sets on
//! purpose — the relay modes, the generation kinds, the marker kinds the grammar's pattern is
//! generated from, and the commands an account is offered — so a new variant is a compile error at
//! every match rather than a case a transport silently misses.
//!
//! No transport's wire shape appears here. A channel names *where* a message lives with
//! [`MessageOrigin`] rather than a chat id and a message id; it stamps [`ChannelMessage::sent_at`]
//! rather than carrying the Bot API's `update_date`; it answers an interaction through
//! [`Channel::answer`] rather than publishing a callback query id; and it attaches a
//! [`Keyboard`] of buttons rather than raw inline-keyboard JSON. The same holds for the control
//! plane: a channel answers its own commands and button payloads through
//! [`Channel::handle_control`], so what a command *is* stays the transport's and what it *means*
//! stays the product's ([`Operations`]).
//!
//! The services a channel is handed from the product are here too, and are handed over in one
//! [`ChannelServices`] when the channel is built — never looked up by the channel itself: the
//! intake record ([`IntakeLedger`]), the local relay's runtime state ([`LocalRelay`]), staging
//! ([`Staging`]), outbound http ([`OutboundHttp`]), the channel's own credential
//! ([`ChannelCredential`]), who a sender is ([`Accounts`]), the product's control-plane answers
//! ([`Operations`]), delivery on the channels the product registered ([`Outbound`]) and the
//! product's wind-down ([`WindDown`]). The credential claim ([`CredentialOwner`]) is installed by
//! the product at boot, before any channel exists; the media-marker grammar
//! ([`MediaMarkerKind`]) and its target semantics ([`media_target`]) are code both sides share, so
//! every channel delivers a produced file the same way. The pure text, name and path vocabulary a
//! channel and the product both speak — the urgent mark, HTML escaping, reply-snippet
//! normalization, truncation, extension tables, path spelling — is here too (the `primitives`
//! module, re-exported below), so neither side has to reach into the other for it.

pub mod media_target;
mod primitives;
// The shared vocabulary: the pure text, name and path rules the interface's own marker grammar
// uses (`media_target`) and a transport needs, plus the handful the product speaks too — it aliases
// these from `util` rather than duplicating them, so there is one definition of each. `contract.rs`
// holds the interface (types, ports, services, grammar); `primitives.rs` holds every self-contained
// rule. This list is the seam: nothing crosses by glob.
pub use primitives::{
    DATA_URI_OMITTED_PREFIX, DELIVERABLE_IMAGE_EXTENSIONS, INBOUND_IMAGE_MAX_INPUT_BYTES,
    UnwrapPoison, canonical_or_self, caseless_name_key, decode_html_entities, escape_html,
    extension_of, file_name_or_path, has_extension, image_format_native_label, is_http_url,
    is_line_break, is_video_extension, name_stem, neutralized_name, none_if_empty,
    normalize_reply_text, push_escaped, strip_verbatim_prefix, take_urgent, truncate,
    truncate_bytes, with_block_in_place,
};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};
use std::time::Duration;

/// What a channel can do beyond carrying text.
///
/// A caller asks before it uses an operation: the operations themselves have a no-op default, so a
/// channel that cannot do something is never obliged to say so twice.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[expect(clippy::struct_excessive_bools)] // independent capabilities, not states of one thing
#[non_exhaustive]
pub struct Capabilities {
    /// A live "typing…" indication while a turn runs.
    pub typing: bool,
    /// Rewriting a message already delivered — a picker's check mark, a corrected answer.
    pub edit: bool,
    /// Answering an interaction after the fact — dismissing the spinner a button press left.
    pub interactions: bool,
    /// Inbound and outbound media.
    pub attachments: bool,
    /// Buttons attached to an outbound message.
    pub buttons: bool,
    /// Several messages merged into one request, or one message delivered as several.
    pub grouping: bool,
}

impl Capabilities {
    /// Every capability the product knows about: a channel that can do all of it.
    #[must_use]
    pub const fn all() -> Self {
        Self {
            typing: true,
            edit: true,
            interactions: true,
            attachments: true,
            buttons: true,
            grouping: true,
        }
    }
}

/// Where a message lives in its channel: the conversation, and whichever of one message in it and
/// one interaction it answers the channel can name.
///
/// A channel that cannot address a message in place simply leaves [`Self::message`] and
/// [`Self::interaction`] empty, and its `edit`/`answer` are no-ops.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct MessageOrigin {
    /// The channel's own id for the conversation: a chat, a thread, a window.
    pub conversation: String,
    /// The channel's own id for one message in that conversation.
    pub message: Option<i64>,
    /// The channel's own id for the interaction this message answers.
    pub interaction: Option<String>,
}

impl MessageOrigin {
    /// A conversation with nothing addressable in it yet.
    #[must_use]
    pub fn conversation(conversation: impl Into<String>) -> Self {
        Self {
            conversation: conversation.into(),
            message: None,
            interaction: None,
        }
    }

    /// The same conversation, now naming one message in it.
    #[must_use]
    pub fn message(mut self, message: i64) -> Self {
        self.message = Some(message);
        self
    }

    /// The same conversation, now naming the interaction the message answers.
    #[must_use]
    pub fn interaction(mut self, interaction: impl Into<String>) -> Self {
        self.interaction = Some(interaction.into());
        self
    }
}

/// A reference to the message being replied to: the author's name and a short snippet.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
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

/// An inbound message, in the shape every transport shares.
///
/// `Default` yields an **undeliverable** placeholder (all string fields empty). A channel builds a
/// message with [`ChannelMessage::new`] and then sets the fields it knows, so construction never
/// names the whole shape and a field added later cannot break it. Never dispatch
/// `ChannelMessage::default()` — an empty `channel`/`user_name`/
/// `content` is not routable; the one shape that legitimately carries an empty `content` is a
/// collected burst, whose text lives in its [`parts`](Self::parts).
#[derive(Debug, Clone, Default)]
#[expect(clippy::struct_excessive_bools)] // independent facts about one message, not states
#[non_exhaustive]
pub struct ChannelMessage {
    /// The user's canonical name, resolved from channel binding at auth time — never derived from
    /// a channel's own handle.
    pub user_name: String,
    /// Where a plain reply to this message goes on its channel.
    pub reply_target: String,
    pub content: String,
    /// What the owner's own bubble shows, when it differs from [`content`](Self::content): a
    /// video's timeline reaches the model with its pictures as ordinary `[IMAGE:]` markers, and
    /// the bubble shows the same timeline without the pictures; a recording's transcript reaches
    /// the model with the location it was saved at on the line under it, and the bubble shows the
    /// transcript alone. `None` means the two are the same.
    pub display_content: Option<String>,
    /// The channel this message originated from, as the channel names itself.
    pub channel: String,
    pub workspace: String,
    /// Optimistic message id set by a surface that renders its own bubble first, so the confirmed
    /// one replaces it; `None` for channels that do not.
    pub optimistic_id: Option<String>,
    pub reply_reference: Option<ReplyReference>,
    /// The staging directories this message owns inbound attachments for: one for a single
    /// message, several for a merged group. The producer names them, and this is the set the
    /// message may read, copy from and delete — nothing outside it.
    pub attachment_dirs: Vec<String>,
    /// The largest attachment this message's producer delivers intact, when it puts a bound on one
    /// at all. Automatic processing of a bigger attachment stops: it is saved and never read whole
    /// into memory. `None` for a producer with no bound.
    pub attachment_limit: Option<u64>,
    /// The messages a collected burst is composed of, in send order, when the channel merged
    /// several into one request. Empty for a message delivered on its own. One level deep — a part
    /// never carries parts.
    pub parts: Vec<ChannelMessage>,
    /// When the channel stamped the message, in Unix seconds — never this product's clock.
    pub sent_at: Option<i64>,
    /// The channel marked the message as forwarded from somewhere else, decided from its own
    /// fields and never from rendered text.
    pub forwarded: bool,
    /// `content` carries structured rich content the channel delivered rather than text the user
    /// typed. Rich content is never read as control input: not a command, not an action payload,
    /// not an urgent mark, so its own body can never be dropped by being mistaken for one.
    pub rich: bool,
    /// `content` leads with a voice recording's transcript. Only the dispatch log line differs,
    /// naming such a message without its content — spoken words stay out of the logs.
    pub dictated: bool,
    /// The user's text opened with the urgent mark, which the surface consumed before composing
    /// `content`: the message cuts a running turn instead of waiting behind it. Only a surface a
    /// user types into sets it.
    pub urgent: bool,
    /// Where the message lives in its channel, when the channel can address it in place.
    pub origin: Option<MessageOrigin>,
    /// The intake ledger's entries this message stands for, one per incoming update it carries:
    /// the ledger settles them once the message reaches the pipeline, so one it never handed on
    /// stays held for a later run. Empty for a channel with no ledger.
    pub intake: Vec<i64>,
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
///
/// Which account these identify — and whether they identify one at all — is the product's answer
/// ([`Accounts::resolve_sender`]); a channel never matches them against anything.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct SenderIdentity {
    /// The channel's own numeric id for the sender, when it has one.
    pub numeric_id: Option<String>,
    /// The sender's handle on the channel, when it has one.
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

/// The reserved handle a sender with no `@username` carries, and the sentinel no account may bind:
/// the transport substitutes it for an absent handle, and the product refuses it as a binding, so
/// the two sides must spell it the same or a legacy row could match a sender it never identified.
pub const SENDER_HANDLE_UNKNOWN: &str = "unknown";

/// A command the product offers an account, named by what it does rather than by any channel's
/// spelling: the channel knows its own command names and wording.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MenuCommand {
    Board,
    Archive,
    Update,
    ImageModels,
    VideoModels,
    Clear,
}

/// An outbound message to deliver on a channel.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct SendMessage {
    /// The message body. Empty is meaningful only for [`Channel::edit`], where it keeps the
    /// delivered text and replaces the buttons; a send with no content delivers only its media
    /// markers, and one with neither is nothing to deliver.
    pub content: String,
    /// Where to deliver: an address the channel produced, or one it resolved for a known user.
    pub recipient: String,
    /// Buttons attached to the message; `None` for a message with none.
    pub keyboard: Option<Keyboard>,
    /// Workspace roots anchoring outbound media markers: the authoring agent's workspace plus, for
    /// relayed content, the one it originated in. A relative `[IMAGE:]`/`[AUDIO:]`/`[VIDEO:]`/
    /// `[FILE:]` target names a file in the first root that has it, and `[FILE:]` delivery is
    /// confined to these roots. Empty = no workspace: no relative marker is deliverable and no
    /// file is authorized.
    pub file_roots: Vec<PathBuf>,
}

impl SendMessage {
    /// A plain text message to `recipient`.
    #[must_use]
    pub fn new(content: impl Into<String>, recipient: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            recipient: recipient.into(),
            keyboard: None,
            file_roots: Vec::new(),
        }
    }

    /// The same message with buttons attached.
    #[must_use]
    pub fn keyboard(mut self, keyboard: Keyboard) -> Self {
        self.keyboard = Some(keyboard);
        self
    }

    /// The same message with the workspace roots its media markers resolve against.
    #[must_use]
    pub fn file_roots(mut self, file_roots: Vec<PathBuf>) -> Self {
        self.file_roots = file_roots;
        self
    }
}

/// Buttons attached to an outbound message, as rows of buttons.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Keyboard {
    pub rows: Vec<Vec<Button>>,
}

impl Keyboard {
    #[must_use]
    pub fn new(rows: Vec<Vec<Button>>) -> Self {
        Self { rows }
    }
}

/// One button: a label and either the payload the channel sends back when it is pressed, or a
/// destination to open.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Button {
    pub label: String,
    /// What the channel sends back when the button is pressed.
    pub payload: Option<String>,
    /// Where the button opens, for a button that is a link.
    pub url: Option<String>,
}

impl Button {
    /// A button that sends `payload` back through the channel.
    #[must_use]
    pub fn action(label: impl Into<String>, payload: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            payload: Some(payload.into()),
            url: None,
        }
    }

    /// A button that opens `url`.
    #[must_use]
    pub fn link(label: impl Into<String>, url: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            payload: None,
            url: Some(url.into()),
        }
    }
}

/// One media marker a transport could not attach, reported so the conversation that wrote it can
/// be told. `marker` is the marker as the reply wrote it — bounded, and without an address's
/// credentials — or just `[KIND]` for an inline payload, which names no path.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct RefusedMarker {
    pub marker: String,
    /// Why it could not be delivered, in the same words the display layer uses.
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

/// What one transport send did besides delivering: the markers it refused.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct SendOutcome {
    pub refused: Vec<RefusedMarker>,
}

impl SendOutcome {
    /// The outcome of a send that delivered everything but the markers listed.
    #[must_use]
    pub fn refused(refused: Vec<RefusedMarker>) -> Self {
        Self { refused }
    }
}

/// A send that failed, carrying what it did before the failure: the markers it refused, and
/// whether the message's text reached the owner. A transport that fails on one attachment has
/// still delivered the text, and the note about a refused marker must say which happened —
/// otherwise the assistant resends only the file and the reply's text is lost.
#[derive(Debug)]
#[non_exhaustive]
pub struct SendFailure {
    pub error: anyhow::Error,
    /// Whether the message body reached the owner before the failure.
    pub delivered: bool,
    /// The markers refused before the failure, in the order they were found.
    pub refused: Vec<RefusedMarker>,
}

impl SendFailure {
    /// A failure that delivered nothing and refused nothing; add what it did with the builder
    /// methods below.
    #[must_use]
    pub fn new(error: anyhow::Error) -> Self {
        Self {
            error,
            delivered: false,
            refused: Vec::new(),
        }
    }

    /// Note that the message body reached the owner before the failure.
    #[must_use]
    pub fn delivered(mut self, delivered: bool) -> Self {
        self.delivered = delivered;
        self
    }

    /// Note the markers refused before the failure, in the order they were found.
    #[must_use]
    pub fn refused(mut self, refused: Vec<RefusedMarker>) -> Self {
        self.refused = refused;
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
/// This is the evidence a complaint about a split burst is read from. A released group is always
/// exactly one request — the parts travel in the one envelope the collector hands over — so the
/// record carries the parts and not a turn count.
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

/// The durable record of a channel's inbound stream, as the product keeps it.
///
/// A channel's intake guarantee is that an event the platform hands it is not lost: the event is
/// recorded here before the intake acknowledges it or lets it go, and only an event this record
/// holds is handed on. The record, not a stream position, is what keeps an event from being taken
/// up twice — so a listener rebuilt inside one process takes over what the listener it replaced
/// left held.
#[async_trait]
pub trait IntakeLedger: Send + Sync {
    /// One run's handle onto the record: the channel whose events it takes, the identity it claims
    /// them under, and the platform account they belong to.
    fn claim(
        &self,
        channel: &'static str,
        claim: Arc<str>,
        account_id: &str,
    ) -> Arc<dyn IntakeJournal>;

    /// Drop every row older than the record's retention bound, and report how many went.
    async fn age_out(&self, channel: &'static str) -> anyhow::Result<u64>;

    /// A fresh claim identity for one listening run: unique across processes, so a run never takes
    /// up an event it is already handling.
    fn new_claim(&self) -> String;
}

/// One run's handle onto the [`IntakeLedger`]: what it records, settles and takes up.
#[async_trait]
pub trait IntakeJournal: Send + Sync {
    /// The platform account this run's events belong to.
    fn account_id(&self) -> &str;

    /// Take the durable hold on one unit of a polled batch — everything that must not be recorded
    /// in parts — claiming it for this run, and report the events this call recorded. An event the
    /// record already holds is left out of the answer rather than reported as a failure: the
    /// platform re-offers a batch until the position moves past it.
    async fn hold(&self, updates: &[&serde_json::Value]) -> anyhow::Result<Vec<i64>>;

    /// Settle these events — handed on, or deliberately not answered — and report whether the
    /// record took the decision, so a caller that would act on the event again can stay silent when
    /// it did not.
    async fn settle(&self, ids: &[i64]) -> bool;

    /// Settle these events but keep the event body: an event closed because nothing in it could be
    /// read is the one case where the body is the record of what arrived.
    async fn settle_keeping_payload(&self, ids: &[i64]) -> bool;

    /// Take up the events this account holds and this run is not already handling: what a previous
    /// run left behind.
    async fn take_over(&self) -> anyhow::Result<Vec<serde_json::Value>>;

    /// Write the durable record of a released burst. Fail-open: nothing downstream reads it, so a
    /// failure must not cost the message its hand-over.
    async fn record_burst(&self, record: &BurstRecord);
}

/// Which side serves a channel: the platform's own service, or the product's local relay.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RelayMode {
    #[default]
    Platform,
    Local,
}

/// The product's local relay — the self-hosted service a channel can be served from instead of the
/// platform's own — as a channel asks about it.
///
/// Its whole lifecycle — install, start, migration, switch, stop — is the product's and is never
/// the channel's business. Read live: a relay that restarted on a new address, or failed, is what a
/// channel must see when it asks, not what was true when it was built.
pub trait LocalRelay: Send + Sync {
    /// The mode in force, never the mode a switch is heading to.
    fn mode(&self) -> RelayMode;

    /// The relay's address, when it is serving.
    fn address(&self) -> Option<String>;

    /// The folder the relay lands incoming files in: the only place a local hand-over may come
    /// from.
    fn incoming_dir(&self) -> Option<PathBuf>;

    /// Whether the relay is up: `false` while it is starting or has failed.
    fn ready(&self) -> bool;
}

/// The product's promise about where an inbound message's files live, and the one containment rule
/// every channel applies.
///
/// A channel that receives attachments writes them under [`Self::root`]/[`Self::dir_name`] and
/// records that directory name in [`ChannelMessage::attachment_dirs`]; everything that later
/// touches those files refuses any path outside the directory it was told about, so one message's
/// media is never another's to read.
pub trait Staging: Send + Sync {
    /// The staging root: where a surface puts the files one inbound message owns.
    fn root(&self) -> PathBuf;

    /// The directory one inbound message's files go into, below [`Self::root`], named from the
    /// conversation it arrived in and the message.
    fn dir_name(&self, scope: &str, id: i64) -> String;

    /// Whether `path` lies inside one of `roots` — the relay's incoming folder, the workspace roots
    /// a delivery may come from. Judged as written, so a path that does not exist yet is still
    /// judged.
    fn contains(&self, path: &Path, roots: &[PathBuf]) -> bool;
}

/// The product's outbound http.
///
/// Every request a channel makes goes through these, so the product's rules — denied networks,
/// identity headers, the TLS provider, address validation — apply to an integration exactly as
/// they apply to the core, instead of a second client growing beside them.
#[async_trait]
pub trait OutboundHttp: Send + Sync {
    /// A client bounded by `bound` per request.
    fn client(&self, bound: Duration) -> reqwest::Client;

    /// The same client, following no redirect of its own: [`Self::get_guarded`] screens each hop.
    fn client_without_redirects(&self, bound: Duration) -> reqwest::Client;

    /// `GET url` through the address screen, following a redirect only where the screen allows the
    /// hop.
    async fn get_guarded(
        &self,
        client: &reqwest::Client,
        url: &str,
    ) -> anyhow::Result<reqwest::Response>;

    /// The body of a failed response, bounded, for an error message.
    async fn error_body(&self, response: reqwest::Response, context: &str) -> String;
}

/// Which kind of produced media a picker offers models for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenerationKind {
    Image,
    Video,
}

/// The credential the channel that owns it reads, as the product stores it.
pub trait ChannelCredential: Send + Sync {
    /// The channel's own credential — the value its [`CredentialOwner`] names — when one is
    /// stored.
    fn value(&self) -> Option<String>;
}

/// Who a sender is, and which commands an account is offered, as the product decides it.
///
/// The channel reports what arrived and carries the answer; it matches nothing itself.
#[async_trait]
pub trait Accounts: Send + Sync {
    /// The account `sender` is, by the product's canonical name, or `None` when the product does
    /// not serve them. `channel` is where the message arrived and `address` where on it: the
    /// product records that as the account's delivery address under that channel — and confirms
    /// the binding back on it — on first contact.
    async fn resolve_sender(
        &self,
        channel: &str,
        sender: &SenderIdentity,
        address: &str,
    ) -> anyhow::Result<Option<String>>;

    /// The account reachable at `address` on `channel`, when the product knows one.
    async fn resolve_address(&self, channel: &str, address: &str) -> Option<String>;

    /// Which of the channel's commands the product offers `user_name`, in menu order.
    async fn command_menu(&self, user_name: &str) -> Vec<MenuCommand>;
}

/// The product's answers to the channel's control plane: the board and archive, a conversation's
/// session, the update flow, the model pickers and the Issues view.
///
/// A method that answers a person returns the text already worded — the channel never decides what
/// a person is told — while a method that acts returns nothing and does its own delivery.
#[async_trait]
pub trait Operations: Send + Sync {
    /// The board listing for `user_name`, or the refusal when they may not see it. A long listing
    /// goes out across several messages through the channel's own chunking.
    async fn board_listing(&self, user_name: &str) -> String;

    /// The reply to an archive request. `command` is the word as typed and `stray` whether more
    /// text followed it; the product words the refusal with that spelling.
    async fn archive(&self, user_name: &str, command: &str, stray: bool) -> String;

    /// Clear the session `message` belongs to and deliver the reply.
    async fn clear_session(&self, message: &ChannelMessage);

    /// The line a served sender is owed when nothing in their message could be read.
    fn unreadable_notice(&self) -> &'static str;

    /// Record that `user_name`'s next turn is owed the unreadable line.
    async fn note_unreadable(&self, user_name: &str, kind: &'static str);

    /// The admin asked for an update: perform it and show what it produced.
    async fn request_update(&self, message: &ChannelMessage);

    /// The models the product offers for one kind of produced media, in display order.
    fn media_models(&self, kind: GenerationKind) -> Vec<String>;

    /// The model `user_name` has chosen for one kind of produced media.
    async fn active_media_model(&self, user_name: &str, kind: GenerationKind) -> String;

    /// The refusal when `user_name` may not pick a model of `kind`, or `None` when they may. It
    /// follows the same grant the agent's tool catalogue and its model block read; the owner holds
    /// every tool.
    async fn media_model_refusal(&self, user_name: &str, kind: GenerationKind) -> Option<String>;

    /// Record `user_name`'s choice for one kind of produced media, returning the acknowledgement
    /// to show or the refusal. The channel carries the choice; the product decides whether it is a
    /// model it offers and what the person is told.
    async fn set_media_model(
        &self,
        user_name: &str,
        kind: GenerationKind,
        model: &str,
    ) -> Result<String, String>;

    /// Record a refused media marker in the Issues view, attributed to the workspace `path`
    /// belongs to among `roots`. `written` is the target as the refusal quotes it; `reason` is why
    /// it failed.
    fn record_refused_marker(&self, written: &str, reason: &str, path: &Path, roots: &[PathBuf]);

    /// Record a marker delivered through a corrected directory, attributed to the workspace it was
    /// delivered from. `written` is the target as the marker wrote it.
    fn record_repaired_marker(&self, written: &str, repaired: &Path, roots: &[PathBuf]);
}

/// Delivering on a channel the product has registered: the helpers a control-plane handler uses
/// instead of reaching for a transport itself.
#[async_trait]
pub trait Outbound: Send + Sync {
    /// Deliver `message` on the channel named `channel`.
    async fn send(&self, channel: &str, message: &SendMessage) -> anyhow::Result<()>;

    /// Reply to the conversation `message` came from.
    async fn reply(&self, message: &ChannelMessage, content: &str) -> anyhow::Result<()>;

    /// Whether the channel named `channel` can replace a delivered message.
    fn can_edit(&self, channel: &str) -> bool;

    /// Replace a delivered message on `channel`.
    async fn edit(
        &self,
        channel: &str,
        origin: &MessageOrigin,
        message: &SendMessage,
    ) -> anyhow::Result<()>;

    /// Whether the channel named `channel` can answer an interaction after the fact.
    fn can_answer(&self, channel: &str) -> bool;

    /// Answer the interaction `origin` carries on `channel`.
    async fn answer(
        &self,
        channel: &str,
        origin: &MessageOrigin,
        text: Option<String>,
    ) -> anyhow::Result<()>;
}

/// The product's wind-down, as a channel observes it.
///
/// The channel never decides when the product stops: it asks, and reacts to what it is told.
#[async_trait]
pub trait WindDown: Send + Sync {
    /// Whether the product is draining: in-flight work finishes its round, new work is refused.
    fn is_draining(&self) -> bool;

    /// Whether the product is aborting — the process is stopping, or a drain has begun: no new
    /// work may start.
    fn is_aborting(&self) -> bool;

    /// Completes when the product begins a drain.
    async fn draining(&self);

    /// Completes when the product stops the process.
    async fn stopped(&self);

    /// Sleep for `duration`, ending early when the product begins a drain or stops — the channel's
    /// own pause, without re-deriving the wind-down states itself.
    async fn pause(&self, duration: Duration);
}

/// A channel's claim on the config keys it owns: the key it owns, and the check a value for it has
/// to pass before it is stored.
///
/// This is the one mechanism that answers "which channel owns this key": a live channel is not
/// asked, because the claim is installed at boot, before any listener exists — which is exactly
/// when the first credential is being saved — and it outlives every reload. The product writes the
/// value and restarts the channel that owns it; nothing here writes.
///
/// Clone because it is: the write path takes the claim out of the installed list before it awaits,
/// so no lock is held across a network check.
#[derive(Clone)]
#[non_exhaustive]
pub struct CredentialOwner {
    /// The channel that owns `keys`, as [`Channel::name`] spells it.
    pub channel: &'static str,
    /// The config keys this channel owns.
    pub keys: &'static [&'static str],
    /// The check a value for one of `keys` has to pass before it is stored, and what that value
    /// identifies when it passes — the bot's own name, an account handle.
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

/// What [`CredentialOwner::validate`] answers: the description of what the value identifies.
pub type ValidateFuture =
    std::pin::Pin<Box<dyn std::future::Future<Output = anyhow::Result<String>> + Send>>;

/// The longest path a media-marker refusal quotes and records: a marker may carry an arbitrary
/// blob, and the note is a pointer to what was tried, not a copy of it.
pub const RECORDED_PATH_MAX_CHARS: usize = 400;

/// What one produced file is named as in the text a channel delivers.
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

/// Matches `[IMAGE:path]`, `[AUDIO:path]`, `[VIDEO:path]` or `[FILE:path]` markers in message
/// content, in any casing. The kind list is generated from [`MediaMarkerKind`], so every pipeline
/// matches exactly the kinds the system knows; casing is insensitive because no prompt tells the
/// model it matters. **Invariant:** enrichment strips only the kinds it consumes (AUDIO, VIDEO) and
/// passes every other kind through untouched; IMAGE markers are preserved for native image-part
/// integration, FILE markers because they carry a workspace file handle the routed role uses.
pub static MEDIA_MARKER_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
    use strum::IntoEnumIterator as _;
    let kinds = MediaMarkerKind::iter()
        .map(MediaMarkerKind::token)
        .collect::<Vec<_>>()
        .join("|");
    regex::Regex::new(&format!(r"(?i)\[(?P<kind>{kinds}):(?P<path>[^\]\r\n]+)\]"))
        .expect("MEDIA_MARKER_RE must compile")
});

/// Whether `text` carries a marker of `kind`, in any casing.
#[must_use]
pub fn has_media_marker(text: &str, kind: MediaMarkerKind) -> bool {
    let prefix = format!("[{}:", kind.token());
    text.as_bytes()
        .windows(prefix.len())
        .any(|window| window.eq_ignore_ascii_case(prefix.as_bytes()))
}

/// Extract the kind and `path` named groups from a [`MEDIA_MARKER_RE`] capture: the
/// [`MediaMarkerKind`] and the path slice borrowed from the original haystack.
///
/// # Panics
///
/// If the `kind` or `path` group is missing, or the token names no kind — impossible, since the
/// pattern is generated from [`MediaMarkerKind`] and the two cannot drift.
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

/// Everything the product gives a channel, handed over in one value when the channel is built.
///
/// A channel receives this at construction and never looks anything up itself: that is what lets it
/// move into a package of its own while the product keeps a pinned dependency on that package.
#[derive(Clone)]
#[non_exhaustive]
pub struct ChannelServices {
    pub intake: Arc<dyn IntakeLedger>,
    pub relay: Arc<dyn LocalRelay>,
    pub staging: Arc<dyn Staging>,
    pub http: Arc<dyn OutboundHttp>,
    /// The credential the channel that owns it reads.
    pub credential: Arc<dyn ChannelCredential>,
    /// Who a sender is, as the product decides it.
    pub accounts: Arc<dyn Accounts>,
    /// The product's answers to the control plane.
    pub operations: Arc<dyn Operations>,
    /// Delivering on the channels the product has registered.
    pub outbound: Arc<dyn Outbound>,
    /// The product's wind-down.
    pub wind_down: Arc<dyn WindDown>,
}

/// One transport: it delivers outbound messages, produces inbound ones, and reports what else it
/// can do.
///
/// Every operation beyond [`send`](Self::send) and [`listen`](Self::listen) has a no-op default,
/// so a transport implements only what it can honour and a caller asks
/// [`capabilities`](Self::capabilities) before it relies on one.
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

    /// Answer `message` here when it is this channel's own control input — a command, a button
    /// action, a model picker — instead of the agent turn ordinary content gets.
    ///
    /// `true` when it was that input and has been dealt with, `false` for content the agent must
    /// see: the default, so a channel declares a control plane only by answering one. The channel
    /// decides whether the answer is awaited in place (a command, which is ordered against what
    /// follows) or runs in a task of its own (an action that waits on a network call and must not
    /// hold the caller). Whoever dispatches inbound messages asks it.
    async fn handle_control(&self, _message: &ChannelMessage) -> bool {
        false
    }

    /// Stop taking new work and wait for what is in flight to finish, up to the channel's own
    /// bound. `Ok(true)` when it finished, `Ok(false)` when it is still winding down — the caller
    /// then waits it out again rather than assuming it gone.
    async fn stop(&self) -> anyhow::Result<bool> {
        Ok(true)
    }

    /// Whether the channel can deliver right now. `false` while a local relay it depends on is
    /// still coming up, so a notice can wait instead of being lost.
    fn is_ready(&self) -> bool {
        true
    }

    /// The address this channel is currently served from, when it can name one.
    fn endpoint(&self) -> Option<String> {
        None
    }

    async fn start_typing(&self, _recipient: &str) -> anyhow::Result<()> {
        Ok(())
    }

    /// Replace a message already delivered, addressed by the origin the message carried.
    ///
    /// An empty [`SendMessage::content`] keeps the delivered text and replaces only the buttons —
    /// the shape a picker uses to move its check mark — so a channel must never read an empty body
    /// as "clear the message". A non-empty body replaces the text, and the buttons with it.
    async fn edit(&self, _origin: &MessageOrigin, _message: &SendMessage) -> anyhow::Result<()> {
        Ok(())
    }

    /// Answer the interaction a message carries, dismissing whatever the channel shows until then.
    async fn answer(&self, _origin: &MessageOrigin, _text: Option<String>) -> anyhow::Result<()> {
        Ok(())
    }

    /// The address a known user is reachable at on this channel, or `None` when the channel cannot
    /// address a user it was not just spoken to by. The default is `None`: an address is the
    /// channel's to produce, never a shape the interface assumes.
    fn resolve_recipient(&self, _user_name: &str, _reply_target: &str) -> Option<String> {
        None
    }
}
