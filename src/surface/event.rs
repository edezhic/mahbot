//! The surface's subscription contract: a snapshot plus a stream of serializable events, delivered
//! at-least-once and applied idempotently by business key. A gap is flagged with a resync signal,
//! after which the client re-snapshots; no durable cursor is kept.

use futures_util::Stream;
use serde::{Deserialize, Serialize};
use std::pin::Pin;

use super::request::Identity;
use super::types::{ChatMessage, Ticket, VoiceAvailability};

/// The initial snapshot of a chat subscription.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatSnapshot {
    /// The latest history page.
    pub messages: Vec<ChatMessage>,
    pub typing: bool,
    pub voice: VoiceAvailability,
}

/// The initial snapshot of a board subscription.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoardSnapshot {
    pub tickets: Vec<Ticket>,
}

/// What a subscription starts with.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "snapshot", rename_all = "snake_case")]
pub enum SurfaceSnapshot {
    Chat(ChatSnapshot),
    Board(BoardSnapshot),
}

impl SurfaceSnapshot {
    /// The chat snapshot, or an error when a board snapshot arrived instead.
    pub fn into_chat(self) -> Result<ChatSnapshot, String> {
        match self {
            Self::Chat(snapshot) => Ok(snapshot),
            Self::Board(_) => Err("the chat subscription returned a board snapshot".to_string()),
        }
    }

    /// The board snapshot, or an error when a chat snapshot arrived instead.
    pub fn into_board(self) -> Result<BoardSnapshot, String> {
        match self {
            Self::Board(snapshot) => Ok(snapshot),
            Self::Chat(_) => Err("the board subscription returned a chat snapshot".to_string()),
        }
    }
}

/// Which stream to subscribe to.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "topic", rename_all = "snake_case")]
pub enum SubscriptionTopic {
    /// The account's own chat: messages, typing and voice availability.
    Chat,
    /// Every non-archived ticket.
    Board,
}

/// One subscription request, carrying the caller's identity.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubscriptionRequest {
    pub identity: Identity,
    pub topic: SubscriptionTopic,
}

/// One event delivered to a subscriber. Events are applied idempotently by business key; a resync
/// event means a gap occurred and the client must re-snapshot.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
#[expect(clippy::large_enum_variant)]
pub enum SurfaceEvent {
    /// A message arrived; `correlation` names the subscriber's own optimistic send when it is one.
    ChatMessage {
        message: ChatMessage,
        correlation: Option<String>,
    },
    ChatTyping {
        typing: bool,
    },
    /// The chat stream lagged: re-read the snapshot.
    ChatResync,
    VoiceStatus {
        availability: VoiceAvailability,
    },
    /// A ticket was inserted or updated; apply only when its `updated_at` is not older.
    TicketUpserted {
        ticket: Ticket,
    },
    TicketDeleted {
        ticket_id: String,
    },
    /// The ticket stream lagged: re-read the board snapshot.
    BoardResync,
}

/// A live event stream for one subscription.
pub type SurfaceEventStream = Pin<Box<dyn Stream<Item = SurfaceEvent> + Send + 'static>>;

/// The head's answer to a subscription: the snapshot taken after the change source was tapped, so
/// no change between the two is missed.
pub struct SurfaceSubscription {
    pub snapshot: SurfaceSnapshot,
    pub events: SurfaceEventStream,
}
