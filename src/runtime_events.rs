//! Runtime-change notifications for the GUI dashboard: a mutation of an in-memory registry
//! broadcasts a wake-up and the page re-renders. Emit sites are fire-and-forget; the receiver
//! coalesces, so a burst settles into one re-render.

use std::sync::OnceLock;

pub(crate) static RUNTIME_EVENTS: OnceLock<tokio::sync::broadcast::Sender<()>> = OnceLock::new();

/// Voice-specific changes: speech model presence/load and whether a transcription is running.
/// Subscribers recompute voice availability only on these, never on unrelated runtime events.
pub(crate) static VOICE_EVENTS: OnceLock<tokio::sync::broadcast::Sender<()>> = OnceLock::new();

/// Live agent roster changes: an agent started, stopped, or changed activity. Subscribers
/// recompute the active-agents list only on these, never on unrelated runtime events.
pub(crate) static ACTIVE_AGENTS_EVENTS: OnceLock<tokio::sync::broadcast::Sender<()>> =
    OnceLock::new();

/// Before iced runs: an uninitialised sender ends the stream on first poll. Idempotent.
pub(crate) fn init_runtime_event_tx() {
    RUNTIME_EVENTS.get_or_init(|| tokio::sync::broadcast::channel(256).0);
    VOICE_EVENTS.get_or_init(|| tokio::sync::broadcast::channel(64).0);
    ACTIVE_AGENTS_EVENTS.get_or_init(|| tokio::sync::broadcast::channel(64).0);
}

/// Publish a live agent roster change: both the general runtime refresh and the agents stream.
pub(crate) fn publish_active_agents() {
    publish();
    if let Some(tx) = ACTIVE_AGENTS_EVENTS.get() {
        let _ = tx.send(());
    }
}

/// Best-effort: a no-op before initialisation.
pub(crate) fn publish() {
    if let Some(tx) = RUNTIME_EVENTS.get() {
        let _ = tx.send(());
    }
}

/// Publish a voice availability change: both the general runtime refresh and the voice stream.
pub(crate) fn publish_voice() {
    publish();
    if let Some(tx) = VOICE_EVENTS.get() {
        let _ = tx.send(());
    }
}
