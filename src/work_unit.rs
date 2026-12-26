//! What one agent invocation works for: the single descriptor the Agents page's active section reads.
//!
//! [`WorkUnit::Ticket`] carries the board row snapshot when the dispatcher holds it (its phase is
//! load-bearing), and the id and title alone otherwise. [`WorkUnit::Turn`] is a workspace singleton.

use std::sync::Arc;

use crate::pipeline::board::Ticket;

#[derive(Clone, Debug, serde::Serialize)]
pub(crate) enum WorkUnit {
    /// A board ticket: a stage round, or a round dispatched inside one.
    Ticket {
        id: String,
        title: Option<String>,
        #[serde(skip)]
        board: Option<Arc<Ticket>>,
    },
    /// A research run; `label` is its question.
    Research { id: String, label: String },
    /// A worker branch (or a custom role's branch); `id` is the branch conversation's id.
    Branch { id: String, label: String },
    /// One chain step; `label` is the chain's original task.
    Chain { id: String, label: String },
    /// An ordinary turn: a direct chat, a discovery pass, a maintenance pass.
    Turn,
}

/// Work is identified by its kind and key; a label or a refreshed snapshot does not make a second
/// invocation.
impl PartialEq for WorkUnit {
    fn eq(&self, other: &Self) -> bool {
        self.token() == other.token() && self.key() == other.key()
    }
}

impl WorkUnit {
    #[must_use]
    fn token(&self) -> &'static str {
        match self {
            Self::Ticket { .. } => "ticket",
            Self::Research { .. } => "research",
            Self::Branch { .. } => "branch",
            Self::Chain { .. } => "chain",
            Self::Turn => "turn",
        }
    }

    /// The payload this work is keyed by; empty for a plain turn.
    #[must_use]
    pub(crate) fn key(&self) -> &str {
        match self {
            Self::Ticket { id, .. }
            | Self::Research { id, .. }
            | Self::Branch { id, .. }
            | Self::Chain { id, .. } => id,
            Self::Turn => "",
        }
    }

    /// The board row, when the dispatcher holds it; a round dispatched inside a ticket has none.
    #[must_use]
    pub(crate) fn ticket(&self) -> Option<&Ticket> {
        match self {
            Self::Ticket { board, .. } => board.as_deref(),
            _ => None,
        }
    }

    /// The ticket's id, whether or not the row is held; `None` for every other kind of work.
    #[must_use]
    pub(crate) fn ticket_id(&self) -> Option<&str> {
        match self {
            Self::Ticket { id, .. } => Some(id),
            _ => None,
        }
    }

    /// The work a dispatcher holding the row hands to an agent; the row is shared, not cloned.
    pub(crate) fn of_ticket(ticket: Arc<Ticket>) -> Self {
        Self::Ticket {
            id: ticket.id.clone(),
            title: Some(ticket.title.clone()),
            board: Some(ticket),
        }
    }

    /// The descriptor for a conversation's turn: a ticket stage is a ticket group, a chain is a
    /// chain group, a branch a branch group, a run a research group; everything else is a turn.
    #[must_use]
    pub(crate) fn of_conversation(conv: &crate::conversations::Conversation) -> Self {
        use crate::conversations::Kind;
        match conv.kind {
            Kind::Stage if !conv.ticket.is_empty() => Self::Ticket {
                id: conv.ticket.clone(),
                title: None,
                board: None,
            },
            Kind::Chain => Self::Chain {
                id: conv.id.clone(),
                label: conv.name.clone(),
            },
            Kind::Branch | Kind::RoleBranch => Self::Branch {
                id: conv.id.clone(),
                label: conv.name.clone(),
            },
            Kind::Run => Self::Research {
                id: conv.id.clone(),
                label: conv.name.clone(),
            },
            _ => Self::Turn,
        }
    }
}
