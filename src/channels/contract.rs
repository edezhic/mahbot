//! The channel interface: the one vocabulary a transport and the product share.
//!
//! Refers only to its own types, `std`, `serde`, `anyhow`, `async-trait` and a `tokio` mpsc
//! sender — no ticket, no store, no config, no pipeline. That is the property that lets this file
//! become a package of its own without a rewrite, and it holds by review: nothing here names the
//! product, and every type a caller constructs is constructed through a constructor, so a field
//! added later reaches no call site. The package must not depend on the product, and the toolchain
//! refuses the cycle the other way.
//!
//! Every type is `#[non_exhaustive]`, and each is built through a constructor (or `Default` where
//! an empty value means something), so a field added later never breaks a transport written against
//! today's shape.
//!
//! Telegram-shaped concepts are deliberately absent. A channel names *where* a message lives with
//! [`MessageOrigin`] rather than a chat id and a message id; it stamps [`ChannelMessage::sent_at`]
//! rather than carrying the Bot API's `update_date`; it answers an interaction through
//! [`Channel::answer`] rather than publishing a callback query id; and it attaches a
//! [`Keyboard`] of buttons rather than raw inline-keyboard JSON.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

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
    /// The intake journal's record entries this message stands for, one per incoming update it
    /// carries: the journal settles them once the message reaches the pipeline, so one it never
    /// handed on stays held for a later run. Empty for a channel without a journal.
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

    /// Stop taking new work and wait for what is in flight to finish, up to the channel's own
    /// bound. `Ok(true)` when it finished, `Ok(false)` when it is still winding down — the caller
    /// then waits it out again rather than assuming it gone.
    async fn stop(&self) -> anyhow::Result<bool> {
        Ok(true)
    }

    /// Re-read the stored configuration and keep serving, without a process restart. A channel
    /// that reads its configuration once at construction does its swap here.
    async fn restart(&self) -> anyhow::Result<()> {
        Ok(())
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
