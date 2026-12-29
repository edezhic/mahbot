//! The surface's request/response contract: every query and command the main page and the CLI
//! chat/workspace surfaces perform, as serializable types.

use serde::{Deserialize, Serialize};

use super::types::{
    ActiveAgent, BoardFilter, BoardListingEntry, ChatHistoryQuery, ChatMessage, ChatSendOutcome,
    ChatSendRequest, ChatState, CommitDiff, CommitStats, MediaBytes, MediaRef, MediaUpload, Ticket,
    TicketPhase, UpdateOrigin, UpdateOutcome, VoiceAvailability,
};

/// The most tickets one board search may return.
const MAX_BOARD_SEARCH_LIMIT: usize = 100;

/// The most log issues one `/errors` listing may return.
const MAX_LOG_ERRORS_LIMIT: usize = 100;

/// Who a request is made on behalf of.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Identity {
    pub account: String,
}

impl Identity {
    #[must_use]
    pub fn admin() -> Self {
        Self {
            account: crate::users::ADMIN_USER_NAME.to_string(),
        }
    }

    #[must_use]
    pub fn for_account(account: impl Into<String>) -> Self {
        Self {
            account: account.into(),
        }
    }
}

/// One typed surface request, carrying the caller's identity.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurfaceRequest {
    pub identity: Identity,
    pub op: SurfaceOp,
}

/// Every query and command the surface offers.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum SurfaceOp {
    /// The account's visible chat history, paged.
    ChatHistory { query: ChatHistoryQuery },
    /// The account's chat state.
    ChatState,
    /// Send one chat message (text, uploaded media, optional voice recording).
    ChatSend(ChatSendRequest),
    /// Clear the account's model session and metadata.
    ChatClear,
    /// Start the onboarding greeting when a provider is configured.
    OnboardingKickoff,
    /// What the head can say about voice.
    VoiceStatus,
    /// List non-archived tickets.
    BoardList { filter: BoardFilter },
    /// Read one ticket, optionally validating a managed ticket id.
    BoardGet {
        ticket_id: String,
        #[serde(default)]
        managed_only: bool,
    },
    /// Full-text search over tickets.
    BoardSearch { query: String, limit: usize },
    /// Move a ticket to another phase.
    TicketTransition {
        ticket_id: String,
        phase: TicketPhase,
    },
    /// Cancel a ticket (phase gate, agent cancellation and workspace pause included).
    TicketCancel { ticket_id: String },
    /// Archive one ticket.
    TicketArchive { ticket_id: String },
    /// Archive every done and cancelled ticket, or only one workspace's when named.
    TicketArchiveAllCompleted {
        #[serde(default)]
        workspace: Option<String>,
    },
    /// The active-agents listing for the requester (viewer-scoped, code-kind rows excluded).
    ActiveAgents,
    /// The board listing across all workspaces, in board display order with diff statistics.
    BoardListing,
    /// The newest log issues (ERROR/WARN), up to `limit`.
    LogErrors { limit: usize },
    /// Request an update: refuse when one is in progress or none is available, else claim and run.
    UpdateRequest {
        #[serde(default)]
        origin: Option<UpdateOrigin>,
    },
    /// Leave a comment on a ticket, authored as the admin account.
    TicketComment {
        ticket_id: String,
        content: String,
        #[serde(default)]
        managed_only: bool,
    },
    /// A ticket commit's per-file line counts, computed in its workspace folder.
    CommitStats { ticket_id: String },
    /// A commit's diff, message and old/new file contents, computed in its workspace folder.
    CommitDiff {
        workspace: String,
        commit_hash: String,
    },
    /// Upload bytes into a head media object.
    MediaUpload(MediaUpload),
    /// Fetch a head media object's bytes by id.
    MediaFetch { media_id: String },
    /// Discard unsent staged uploads that will not be consumed.
    MediaDiscard { media_ids: Vec<String> },
}

impl SurfaceOp {
    /// Trim the whitespace around every ticket id once at the surface entry, and cap a search's
    /// page size so a client cannot ask for the whole board.
    #[must_use]
    pub(crate) fn normalized(mut self) -> Self {
        match &mut self {
            Self::BoardGet { ticket_id, .. }
            | Self::TicketTransition { ticket_id, .. }
            | Self::TicketCancel { ticket_id }
            | Self::TicketArchive { ticket_id }
            | Self::TicketComment { ticket_id, .. }
            | Self::CommitStats { ticket_id } => {
                let trimmed = ticket_id.trim();
                if trimmed.len() != ticket_id.len() {
                    let trimmed = trimmed.to_string();
                    *ticket_id = trimmed;
                }
            }
            Self::BoardSearch { limit, .. } => {
                *limit = (*limit).min(MAX_BOARD_SEARCH_LIMIT);
            }
            Self::LogErrors { limit } => {
                *limit = (*limit).min(MAX_LOG_ERRORS_LIMIT);
            }
            Self::TicketArchiveAllCompleted {
                workspace: Some(name),
            } => {
                let trimmed = name.trim();
                if trimmed.len() != name.len() {
                    let trimmed = trimmed.to_string();
                    *name = trimmed;
                }
            }
            _ => {}
        }
        self
    }

    /// Whether the op is a read: an unreadable answer is a failed read, not an unconfirmed side
    /// effect.
    #[must_use]
    pub fn is_read(&self) -> bool {
        matches!(
            self,
            Self::ChatHistory { .. }
                | Self::ChatState
                | Self::VoiceStatus
                | Self::BoardList { .. }
                | Self::BoardGet { .. }
                | Self::BoardSearch { .. }
                | Self::BoardListing
                | Self::ActiveAgents
                | Self::LogErrors { .. }
                | Self::CommitStats { .. }
                | Self::CommitDiff { .. }
                | Self::MediaFetch { .. }
        )
    }
}

/// The response matching one [`SurfaceOp`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "response", rename_all = "snake_case")]
pub enum SurfaceResponse {
    ChatHistory {
        messages: Vec<super::types::ChatMessage>,
    },
    ChatState(ChatState),
    ChatSend(ChatSendOutcome),
    ChatClear,
    OnboardingKickoff,
    /// The requester is not the admin.
    NotAdmin,
    VoiceStatus(VoiceAvailability),
    BoardList {
        tickets: Vec<Ticket>,
    },
    BoardGet {
        ticket: Option<Ticket>,
    },
    BoardSearch {
        tickets: Vec<Ticket>,
    },
    TicketTransition,
    TicketCancel,
    TicketArchive,
    TicketArchiveAllCompleted {
        count: u64,
    },
    ActiveAgents {
        agents: Vec<ActiveAgent>,
    },
    BoardListing {
        entries: Vec<BoardListingEntry>,
    },
    LogErrors {
        entries: Vec<crate::logs::LogEntry>,
    },
    UpdateRequest(UpdateOutcome),
    TicketComment {
        ticket_id: String,
    },
    CommitStats(CommitStats),
    CommitDiff(CommitDiff),
    MediaUpload(MediaRef),
    MediaFetch(MediaBytes),
    MediaDiscard,
}

impl SurfaceResponse {
    fn unexpected() -> String {
        "the surface returned an unexpected answer".to_string()
    }

    /// The messages of a [`SurfaceOp::ChatHistory`] answer.
    pub fn into_chat_history(self) -> Result<Vec<ChatMessage>, String> {
        match self {
            Self::ChatHistory { messages } => Ok(messages),
            _ => Err(Self::unexpected()),
        }
    }

    /// The outcome of a [`SurfaceOp::ChatSend`] answer.
    pub fn into_chat_send(self) -> Result<ChatSendOutcome, String> {
        match self {
            Self::ChatSend(outcome) => Ok(outcome),
            _ => Err(Self::unexpected()),
        }
    }

    /// The tickets of a [`SurfaceOp::BoardList`] answer.
    pub fn into_board_list(self) -> Result<Vec<Ticket>, String> {
        match self {
            Self::BoardList { tickets } => Ok(tickets),
            _ => Err(Self::unexpected()),
        }
    }

    /// The ticket of a [`SurfaceOp::BoardGet`] answer.
    pub fn into_board_get(self) -> Result<Option<Ticket>, String> {
        match self {
            Self::BoardGet { ticket } => Ok(ticket),
            _ => Err(Self::unexpected()),
        }
    }

    /// The tickets of a [`SurfaceOp::BoardSearch`] answer.
    pub fn into_board_search(self) -> Result<Vec<Ticket>, String> {
        match self {
            Self::BoardSearch { tickets } => Ok(tickets),
            _ => Err(Self::unexpected()),
        }
    }

    /// The statistics of a [`SurfaceOp::CommitStats`] answer.
    pub fn into_commit_stats(self) -> Result<CommitStats, String> {
        match self {
            Self::CommitStats(stats) => Ok(stats),
            _ => Err(Self::unexpected()),
        }
    }

    /// The diff of a [`SurfaceOp::CommitDiff`] answer.
    pub fn into_commit_diff(self) -> Result<CommitDiff, String> {
        match self {
            Self::CommitDiff(diff) => Ok(diff),
            _ => Err(Self::unexpected()),
        }
    }

    /// The reference of a [`SurfaceOp::MediaUpload`] answer.
    pub fn into_media_upload(self) -> Result<MediaRef, String> {
        match self {
            Self::MediaUpload(media) => Ok(media),
            _ => Err(Self::unexpected()),
        }
    }

    /// The bytes of a [`SurfaceOp::MediaFetch`] answer.
    pub fn into_media_fetch(self) -> Result<MediaBytes, String> {
        match self {
            Self::MediaFetch(bytes) => Ok(bytes),
            _ => Err(Self::unexpected()),
        }
    }

    /// The outcome of a [`SurfaceOp::UpdateRequest`] answer.
    pub fn into_update_outcome(self) -> Result<UpdateOutcome, String> {
        match self {
            Self::UpdateRequest(outcome) => Ok(outcome),
            _ => Err(Self::unexpected()),
        }
    }

    /// The count of a [`SurfaceOp::TicketArchiveAllCompleted`] answer.
    pub fn into_archive_all_count(self) -> Result<u64, String> {
        match self {
            Self::TicketArchiveAllCompleted { count } => Ok(count),
            _ => Err(Self::unexpected()),
        }
    }
}
