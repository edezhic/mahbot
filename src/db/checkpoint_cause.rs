//! The engine's own reason for a failed WAL checkpoint, kept for the product's failure record.
//!
//! The engine reports a failed checkpoint as a *successful* statement with constant values, so
//! [`crate::db::wal_checkpoint`] fails identically for a corrupt and a healthy store. The real
//! reason is a debug-level event inside `turso_core`'s VDBE ([`ENGINE_TARGET`]) that the logging
//! filter drops; this module captures that one event, armed per engine call by a [`CauseSink`], and
//! attaches it to the checkpoint error.
//!
//! [`is_blocked_checkpoint`] reads it to tell a blocked attempt from a genuine pager error.
//! Accepted cost: DEBUG on that engine module enables its other debug callsites too.

use std::future::Future;
use std::sync::{Arc, Mutex};

use crate::util::UnwrapPoison;

/// The engine's event site (`turso_core/vdbe/execute.rs`).
const ENGINE_TARGET: &str = "turso_core::vdbe::execute";
const CAUSE_PREFIX: &str = "PRAGMA wal_checkpoint failed";
/// `LimboError::Busy` as captured (the engine formats its error with `{:?}`): the one reason that
/// tells a blocked checkpoint from a pager error.
pub(crate) const BLOCKED_REASON: &str = "PRAGMA wal_checkpoint failed: Busy";

tokio::task_local! {
    /// The sink armed for the running engine call's polls ([`CauseSink::scoped`]).
    static ARMED: Arc<Mutex<Option<String>>>;
}

/// True when the engine's reason says the checkpoint was blocked, not failing; matched to a word
/// boundary so `BusySnapshot` does not read as blocked. A reason that never arrived keeps its round
/// failing.
pub(crate) fn is_blocked_checkpoint(e: &anyhow::Error) -> bool {
    format!("{e:#}")
        .split_once(BLOCKED_REASON)
        .is_some_and(|(_, rest)| !rest.starts_with(|c: char| c.is_alphanumeric() || c == '_'))
}

/// The capture layer's filter: this one engine target at DEBUG, nothing else.
pub(crate) fn filter() -> tracing_subscriber::filter::Targets {
    tracing_subscriber::filter::Targets::new()
        .with_target(ENGINE_TARGET, tracing::level_filters::LevelFilter::DEBUG)
}

/// A per-call sink: only events inside [`Self::scoped`]'s future reach it.
#[derive(Clone)]
pub(crate) struct CauseSink(Arc<Mutex<Option<String>>>);

impl CauseSink {
    /// An empty sink, capturing nothing until [`Self::scoped`] arms it.
    pub(crate) fn new() -> Self {
        Self(Arc::new(Mutex::new(None)))
    }

    /// Arm this sink for `fut`'s polls: events fired inside them land here. The future owns its
    /// clone, so the result carries no borrow of `self`.
    pub(crate) fn scoped<T, F>(&self, fut: F) -> impl Future<Output = T> + use<T, F>
    where
        F: Future<Output = T>,
    {
        ARMED.scope(Arc::clone(&self.0), fut)
    }

    /// Attach the captured reason to `e` as `engine cause: <text>`.
    pub(crate) fn attach(&self, e: anyhow::Error) -> anyhow::Error {
        match self.0.lock().unwrap_poison().take() {
            Some(cause) => e.context(format!("engine cause: {cause}")),
            None => e,
        }
    }
}

/// Keeps the engine's one checkpoint-failure event.
pub(crate) struct CauseCaptureLayer;

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for CauseCaptureLayer {
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        // Drop unless a sink is armed and still empty: no task-local sink pays no lock check,
        // an already-captured sink one lock check and drops.
        let awaiting_cause = ARMED
            .try_with(|sink| sink.lock().unwrap_poison().is_none())
            .unwrap_or(false);
        if !awaiting_cause {
            return;
        }
        let mut visitor = MessageVisitor(None);
        event.record(&mut visitor);
        let Some(message) = visitor.0 else {
            return;
        };
        if message.starts_with(CAUSE_PREFIX) {
            // Still armed and empty: `on_event` runs synchronously on the arming task.
            let _ = ARMED.try_with(|sink| *sink.lock().unwrap_poison() = Some(message));
        }
    }
}

struct MessageVisitor(Option<String>);

impl tracing::field::Visit for MessageVisitor {
    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        if field.name() == "message" {
            self.0 = Some(value.to_string());
        }
    }

    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            // `format_args!` renders through `Debug`, keeping the full sentence.
            self.0 = Some(format!("{value:?}"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tracing_subscriber::Layer;
    use tracing_subscriber::layer::SubscriberExt;
    use tracing_subscriber::registry::Registry;

    fn filtered_subscriber() -> impl tracing::Subscriber + Send + Sync {
        Registry::default().with(CauseCaptureLayer.with_filter(filter()))
    }

    /// The busy sentence is blocked; every other reason, `BusySnapshot` included, is genuine —
    /// spelled out here, not read from [`BLOCKED_REASON`], so the constant meets an independent
    /// copy.
    #[tokio::test]
    async fn only_the_engines_busy_sentence_reads_as_blocked() {
        let _guard = tracing::subscriber::set_default(filtered_subscriber());
        let sink = CauseSink::new();
        sink.scoped(async {
            tracing::debug!(target: ENGINE_TARGET, "PRAGMA wal_checkpoint failed: Busy");
        })
        .await;
        let blocked = sink.attach(anyhow::anyhow!(
            "Unexpected result from PRAGMA wal_checkpoint"
        ));
        assert!(
            blocked
                .to_string()
                .contains("engine cause: PRAGMA wal_checkpoint failed: Busy"),
            "the captured sentence must reach the error: {blocked:#}"
        );
        assert!(
            is_blocked_checkpoint(&blocked),
            "the engine's busy reason must read as a blocked checkpoint: {blocked:#}"
        );

        for genuine in [
            "PRAGMA wal_checkpoint failed: BusySnapshot",
            "PRAGMA wal_checkpoint failed: Corrupt(\"page 3\")",
            "no engine reason was captured",
        ] {
            let e = anyhow::anyhow!("Unexpected result from PRAGMA wal_checkpoint")
                .context(format!("engine cause: {genuine}"));
            assert!(
                !is_blocked_checkpoint(&e),
                "{genuine:?} must not read as a blocked checkpoint: {e:#}"
            );
        }
    }

    /// A sink that already captured its cause ignores later events on the same scope.
    #[tokio::test]
    async fn the_first_captured_cause_wins() {
        let _guard = tracing::subscriber::set_default(filtered_subscriber());
        let sink = CauseSink::new();
        sink.scoped(async {
            tracing::debug!(target: ENGINE_TARGET, "PRAGMA wal_checkpoint failed: Busy");
            tracing::debug!(target: ENGINE_TARGET, "PRAGMA wal_checkpoint failed: BusySnapshot");
        })
        .await;
        let rendered = format!(
            "{:#}",
            sink.attach(anyhow::anyhow!(
                "Unexpected result from PRAGMA wal_checkpoint"
            ))
        );
        assert!(
            rendered.contains("engine cause: PRAGMA wal_checkpoint failed: Busy"),
            "the first cause must be kept: {rendered:?}"
        );
        assert!(
            !rendered.contains("BusySnapshot"),
            "a later cause must not overwrite the first: {rendered:?}"
        );
    }

    /// The production stack from [`crate::logs::log_layers`]: its `EnvFilter` must stay a layer
    /// filter on the JSON log layer, or the engine's DEBUG event is dropped globally. The layer
    /// keeps the engine target's sentence whole and drops another message there.
    #[tokio::test]
    async fn the_production_filter_stack_keeps_only_the_engine_sentence() {
        use tracing_subscriber::EnvFilter;

        let _guard = tracing::subscriber::set_default(crate::logs::log_layers(
            std::io::sink,
            EnvFilter::new(crate::logs::DEFAULT_LOG_FILTER),
        ));
        let sink = CauseSink::new();
        sink.scoped(async {
            tracing::debug!(
                target: ENGINE_TARGET,
                "PRAGMA wal_checkpoint failed: the production stack"
            );
            tracing::debug!(target: ENGINE_TARGET, "a different message");
            tracing::debug!(
                target: "turso_core::storage::pager",
                "PRAGMA wal_checkpoint failed: another target"
            );
        })
        .await;

        let rendered = format!(
            "{:#}",
            sink.attach(anyhow::anyhow!(
                "Unexpected result from PRAGMA wal_checkpoint"
            ))
        );
        assert!(
            rendered.contains("engine cause: PRAGMA wal_checkpoint failed: the production stack"),
            "the capture layer must keep the engine's reason under the production filter stack: \
             {rendered:?}"
        );
        assert!(
            !rendered.contains("a different message"),
            "a different message on the engine target must be dropped: {rendered:?}"
        );
        assert!(
            !rendered.contains("another target"),
            "the engine's sentence on another target must be filtered out: {rendered:?}"
        );
        assert!(
            rendered.contains("Unexpected result from PRAGMA wal_checkpoint"),
            "the product's own text must survive: {rendered:?}"
        );

        // The engine interpolates its diagnostics, so a formatted message must survive too.
        let interpolated = CauseSink::new();
        interpolated
            .scoped(async {
                tracing::debug!(
                    target: ENGINE_TARGET,
                    "PRAGMA wal_checkpoint failed: {:?}",
                    "boom"
                );
            })
            .await;
        let rendered = format!(
            "{:#}",
            interpolated.attach(anyhow::anyhow!(
                "Unexpected result from PRAGMA wal_checkpoint"
            ))
        );
        assert!(
            rendered.contains("engine cause: PRAGMA wal_checkpoint failed:"),
            "the captured cause must keep the engine's sentence: {rendered:?}"
        );
        assert!(
            rendered.contains("boom"),
            "the captured cause must keep the interpolated diagnostics: {rendered:?}"
        );
    }
}
