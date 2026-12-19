//! The live read-only transcript snapshot of a running agent: the in-memory `Session` is not yet
//! persisted, so readers load this snapshot over the durable rows.
//!
//! The running agent's [`ArcSwap<TranscriptSnapshot>`](arc_swap::ArcSwap) holder is registered in
//! [`crate::agent::registry::AGENT_REGISTRY`] by `agent_id` and generation; the `Session` is its
//! SOLE writer and copy-on-writes on every mutation. Readers never lock — `.load_full()` is a
//! refcount bump, and the snapshot stays valid across an `.await`.

use crate::ChatMessage;
use chrono::{DateTime, Utc};

/// A point-in-time view of a running agent's live transcript; `token_count` is the LIVE session
/// length, not a finalized-only figure.
#[derive(Debug, Default)]
pub struct TranscriptSnapshot {
    pub history: Vec<ChatMessage>,
    pub token_count: Option<u64>,
    /// When this snapshot was last published — the time of its newest step.
    pub updated_at: Option<DateTime<Utc>>,
}
