//! Runtime-change events for the GUI dashboard: a mutation of an in-memory registry broadcasts a
//! [`RuntimeEvent`] and the page re-renders. Emit sites are fire-and-forget; the receiver
//! coalesces, so a burst settles into one re-render.

use std::sync::OnceLock;

/// A GUI-visible source changed; variants name sources, not deltas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RuntimeEvent {
    /// Agent registries, activity instrumentation, transcripts.
    Registries,
    TelegramLocal,
    VoiceStatus,
    /// MCP connections: sign-in, start, call, add, remove, grant.
    Mcp,
    UpdateAvailability,
}

pub(crate) static RUNTIME_EVENTS: OnceLock<tokio::sync::broadcast::Sender<RuntimeEvent>> =
    OnceLock::new();

/// Before iced runs: an uninitialised sender ends the stream on first poll. Idempotent.
pub(crate) fn init_runtime_event_tx() {
    RUNTIME_EVENTS.get_or_init(|| tokio::sync::broadcast::channel(256).0);
}

/// Best-effort: a no-op before initialisation.
pub(crate) fn publish(event: RuntimeEvent) {
    if let Some(tx) = RUNTIME_EVENTS.get() {
        let _ = tx.send(event);
    }
}
