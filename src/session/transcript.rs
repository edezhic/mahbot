//! Live read-only transcript snapshots for running agents: the in-memory `Session` is not yet
//! persisted, so readers load this snapshot over the durable rows.
//!
//! Each running agent owns an [`ArcSwap<TranscriptSnapshot>`] holder; the `Session` is its SOLE
//! writer and copy-on-writes on every mutation. Readers never lock — `.load_full()` is a refcount
//! bump, and the snapshot stays valid across an `.await`. Keyed by `agent_id` and
//! generation-guarded so a reused id never surfaces a stale snapshot.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::LazyLock;
use std::sync::Mutex;

use arc_swap::ArcSwap;

use crate::ChatMessage;
use crate::util::UnwrapPoison;

/// A point-in-time view of a running agent's live transcript; `token_count` is the LIVE session
/// length, not a finalized-only figure.
#[derive(Debug, Default)]
pub struct TranscriptSnapshot {
    pub history: Vec<ChatMessage>,
    pub token_count: Option<u64>,
}

struct TranscriptEntry {
    generation: u64,
    holder: Arc<ArcSwap<TranscriptSnapshot>>,
}

/// Snapshots by `agent_id`, generation-guarded so a replacement run gets a FRESH holder.
#[derive(Default)]
pub(crate) struct TranscriptRegistry {
    inner: Mutex<HashMap<String, TranscriptEntry>>,
}

impl TranscriptRegistry {
    /// Register `agent_id`'s holder for `generation`, replacing any existing one: a reader that
    /// already holds the old snapshot keeps it, so a replacement run never mutates a live read.
    pub fn register(&self, agent_id: String, generation: u64) -> Arc<ArcSwap<TranscriptSnapshot>> {
        let holder = Arc::new(ArcSwap::from_pointee(TranscriptSnapshot::default()));
        let mut map = self.inner.lock().unwrap_poison();
        map.insert(
            agent_id,
            TranscriptEntry {
                generation,
                holder: holder.clone(),
            },
        );
        holder
    }

    /// Remove the entry only if its generation still matches, so a stale deregistration cannot
    /// remove a replacement run's holder.
    pub fn deregister(&self, agent_id: &str, generation: u64) {
        let mut map = self.inner.lock().unwrap_poison();
        if let Some(entry) = map.get(agent_id)
            && entry.generation == generation
        {
            map.remove(agent_id);
        }
    }

    /// Remove whatever holder `agent_id` left behind, whichever generation it belongs to: a swept
    /// conversation's snapshot has no run to deregister it, and a dead branch must not surface a
    /// transcript of a session that no longer exists.
    pub(crate) fn forget(&self, agent_id: &str) {
        self.inner.lock().unwrap_poison().remove(agent_id);
    }

    /// The current live snapshot for `agent_id`, if registered — an owned `Arc` the caller can
    /// hold across an `.await`.
    #[must_use]
    pub fn snapshot(&self, agent_id: &str) -> Option<Arc<TranscriptSnapshot>> {
        let holder = {
            self.inner
                .lock()
                .unwrap_poison()
                .get(agent_id)
                .map(|e| e.holder.clone())
        }?;
        Some(holder.load_full())
    }
}

pub(crate) static TRANSCRIPT_REGISTRY: LazyLock<TranscriptRegistry> =
    LazyLock::new(TranscriptRegistry::default);

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    fn next_gen() -> u64 {
        static GEN: AtomicU64 = AtomicU64::new(1);
        GEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }

    /// The generation is the identity of a run: only a matching deregister removes the entry.
    #[test]
    fn only_the_matching_generation_removes_an_entry() {
        let agent_id = format!("snap_dereg_{}", crate::generate_suffix());
        let generation = next_gen();
        let holder_a = TRANSCRIPT_REGISTRY.register(agent_id.clone(), generation);

        TRANSCRIPT_REGISTRY.deregister(&agent_id, generation + 1);
        assert!(
            TRANSCRIPT_REGISTRY.snapshot(&agent_id).is_some(),
            "stale deregister must not remove the entry"
        );

        // A stale deregister must NOT remove the replacement's holder.
        let gen_b = next_gen();
        let holder_b = TRANSCRIPT_REGISTRY.register(agent_id.clone(), gen_b);
        TRANSCRIPT_REGISTRY.deregister(&agent_id, generation);
        assert!(
            TRANSCRIPT_REGISTRY.snapshot(&agent_id).is_some(),
            "replacement entry survives the stale deregister"
        );

        TRANSCRIPT_REGISTRY.deregister(&agent_id, gen_b);
        assert!(
            TRANSCRIPT_REGISTRY.snapshot(&agent_id).is_none(),
            "matching deregister removes the entry"
        );
        let _ = (holder_a, holder_b);
    }
}
