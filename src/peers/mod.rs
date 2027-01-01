//! Peer-to-peer messaging between mahbot instances: the admin assistants of two paired instances
//! exchange messages (with attachments) through the `mahbot-peers` library, with the product owning
//! storage, the beacon fetch, pairing notices, rights and the delivery of incoming messages to the
//! admin assistant.
//!
//! The library's synchronous callbacks are driven by a dedicated database worker thread
//! ([`bridge`]); the product's async database connection is never held behind a library call.
//! Peer records (identity secrets included) are sealed at rest with a key kept beside the store,
//! so `mahbot debug`, change-capture copies and copies of the database itself never expose them.

pub(crate) mod addresses;
pub(crate) mod api;
pub(crate) mod attachments;
pub(crate) mod bridge;
pub(crate) mod engine;
pub(crate) mod inbound;
pub(crate) mod pairing;
pub(crate) mod rights;
pub(crate) mod store;
#[cfg(test)]
pub(crate) mod test_beacon;

/// The channel an incoming peer message's row carries: non-empty and non-silent, so the assistant's
/// answer to the owner is delivered like any owner-facing report while the peer row itself never
/// appears in the owner's chat (its sender is not the owner).
pub(crate) const PEER_CHANNEL: &str = "peer";
/// The library's ASCII identifier for the messaging right; the owner sees [`RIGHT_LABEL`].
pub(crate) const MESSAGING_RIGHT: &str = "messaging";
/// The visible name of the messaging right.
pub(crate) const RIGHT_LABEL: &str = "переписка";
/// The stable local binding label every pair on this machine uses; the owner-given peer name is
/// product-side and separate.
pub(crate) const PAIR_BINDING_LABEL: &str = "mahbot";

/// Re-drive any peer attachment preparation a crash left `running`, before the boot sweep can
/// requeue those rows as plain text.
pub(crate) async fn recover_pending_inbound() {
    let Some(store) = store::PEERS.get() else {
        return;
    };
    let Ok(handle) = tokio::runtime::Handle::try_current() else {
        return;
    };
    let wake = Wake::silent(handle);
    if let Err(error) = inbound::recover_pending(&store.conn, &wake).await {
        tracing::warn!(%error, "recovering unfinished incoming peer attachments failed");
    }
}

/// The peer's local name and description carried in an external message frame.
pub(crate) struct PeerFrameInfo {
    pub(crate) name: String,
    pub(crate) description: String,
}

impl PeerFrameInfo {
    /// The shared fallbacks for a peer with no readable record.
    pub(crate) fn missing(fingerprint: &str) -> Self {
        Self {
            name: store::unnamed_peer_display(fingerprint),
            description: store::NO_DESCRIPTION.to_string(),
        }
    }
}

/// The display name and description of a peer sender for an external message frame: its stored
/// local name and description, or the shared fallbacks when no record is readable.
pub(crate) async fn sender_frame_info(
    conn: &crate::db::Connection,
    fingerprint: &str,
) -> PeerFrameInfo {
    match store::peer_by_fingerprint(conn, fingerprint).await {
        Ok(Some(peer)) => PeerFrameInfo {
            name: peer.display(),
            description: peer.description_text(),
        },
        _ => PeerFrameInfo::missing(fingerprint),
    }
}

/// Wakes a conversation's agent loop on the service runtime. Production wakes the real loop;
/// tests substitute a recorder, so the wake path is exercised without starting a live loop.
#[derive(Clone)]
pub(crate) struct Wake {
    service: tokio::runtime::Handle,
    deliver: std::sync::Arc<dyn Fn(&str) + Send + Sync>,
}

impl Wake {
    pub(crate) fn production(service: tokio::runtime::Handle) -> Self {
        Self {
            service,
            deliver: std::sync::Arc::new(crate::agent_messages::wake),
        }
    }

    /// A wake handle that only carries the runtime: boot-time recovery queues rows, and the boot
    /// sweep wakes every queued conversation afterwards.
    pub(crate) fn silent(service: tokio::runtime::Handle) -> Self {
        Self {
            service,
            deliver: std::sync::Arc::new(|_| {}),
        }
    }

    #[cfg(test)]
    pub(crate) fn recording(
        service: tokio::runtime::Handle,
        recorded: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    ) -> Self {
        Self {
            service,
            deliver: std::sync::Arc::new(move |conversation| {
                recorded
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(conversation.to_string());
            }),
        }
    }

    /// The service runtime handle, so preparation work spawns where waking does.
    pub(crate) fn handle(&self) -> tokio::runtime::Handle {
        self.service.clone()
    }

    /// Wake one conversation on the service runtime.
    pub(crate) fn wake(&self, conversation: &str) {
        let conversation = conversation.to_string();
        let deliver = self.deliver.clone();
        self.service.spawn(async move {
            deliver(&conversation);
        });
    }

    /// Wake every conversation of one batch on the service runtime.
    pub(crate) fn wake_all(&self, conversations: impl IntoIterator<Item = String>) {
        for conversation in conversations {
            self.wake(&conversation);
        }
    }
}

/// A wake handle recording every conversation it wakes, for tests.
#[cfg(test)]
pub(crate) fn recording_wake() -> (Wake, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
    let recorded = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let wake = Wake::recording(tokio::runtime::Handle::current(), recorded.clone());
    (wake, recorded)
}

/// Wait until `recorded` has at least `expected` wakes.
#[cfg(test)]
pub(crate) async fn wait_for_wakes(
    recorded: &std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    expected: usize,
) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    loop {
        if recorded
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
            >= expected
        {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for wakes"
        );
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
}

/// Every staged copy of `name` under the staging root, for tests.
#[cfg(test)]
pub(crate) fn staged_files_named(name: &str) -> Vec<std::path::PathBuf> {
    let mut found = Vec::new();
    if let Ok(entries) = std::fs::read_dir(crate::staging::root()) {
        for entry in entries.flatten() {
            if let Ok(inner) = std::fs::read_dir(entry.path()) {
                for file in inner.flatten() {
                    if file.file_name().to_string_lossy() == name {
                        found.push(file.path());
                    }
                }
            }
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::UnwrapPoison;

    #[tokio::test]
    async fn wake_delivers_every_conversation_on_the_service_runtime() {
        let recorded = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let wake = Wake::recording(tokio::runtime::Handle::current(), recorded.clone());
        wake.wake("conv-a");
        wake.wake_all(["conv-b".to_string(), "conv-c".to_string()]);
        for _ in 0..100 {
            if recorded.lock().unwrap_poison().len() == 3 {
                break;
            }
            tokio::task::yield_now().await;
        }
        let mut names = recorded.lock().unwrap_poison().clone();
        names.sort();
        assert_eq!(names, ["conv-a", "conv-b", "conv-c"]);
    }
}
