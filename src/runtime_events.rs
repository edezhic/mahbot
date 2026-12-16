//! Runtime-change notifications for the GUI dashboard: a mutation of an in-memory registry
//! broadcasts a wake-up and the page re-renders. Emit sites are fire-and-forget; the receiver
//! coalesces, so a burst settles into one re-render.

use std::sync::OnceLock;

pub(crate) static RUNTIME_EVENTS: OnceLock<tokio::sync::broadcast::Sender<()>> = OnceLock::new();

/// Before iced runs: an uninitialised sender ends the stream on first poll. Idempotent.
pub(crate) fn init_runtime_event_tx() {
    RUNTIME_EVENTS.get_or_init(|| tokio::sync::broadcast::channel(256).0);
}

/// Best-effort: a no-op before initialisation.
pub(crate) fn publish() {
    if let Some(tx) = RUNTIME_EVENTS.get() {
        let _ = tx.send(());
    }
}
