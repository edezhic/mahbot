//! Process start-up: the store bring-up sequence ([`open_stores`]), the retirement of superseded
//! per-user data under the storage root, and the diagnostics emitted before tracing exists —
//! buffered for replay into the logs store (the GUI boot log), and filed in
//! `<storage root>/trace.log` too, once per condition: [`crate::trace`] captures the service's own
//! standard error, so a detached launch, a launch with no streams and the update hand-off all land
//! in that one file.

use std::path::Path;
use std::sync::Arc;

use anyhow::Context;

use crate::db::failure_record::{self, FailureKind};
use crate::util::UnwrapPoison;

static PRE_TRACING_DIAGNOSTICS: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
static TRACING_INITIALIZED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Remove the document kit directory an earlier build materialized.
pub fn reclaim_retired_document_kit() {
    let Some(root) = crate::config::storage_root() else {
        return;
    };
    let _ = std::fs::remove_dir_all(root.join("mahbot-document-kit"));
}

/// Record a boot-time diagnostic: standard error now, logs store after tracing.
pub(crate) fn boot_diagnostic(message: String) {
    crate::util::print_stderr(&message);
    if TRACING_INITIALIZED.load(std::sync::atomic::Ordering::Acquire) {
        tracing::warn!("{message}");
    } else {
        PRE_TRACING_DIAGNOSTICS.lock().unwrap_poison().push(message);
    }
}

pub(crate) fn mark_tracing_initialized() {
    TRACING_INITIALIZED.store(true, std::sync::atomic::Ordering::Release);
}

/// Whether `tracing` records reach the store: it is opened before the subscriber, so this decides.
pub(crate) fn tracing_initialized() -> bool {
    TRACING_INITIALIZED.load(std::sync::atomic::Ordering::Acquire)
}

/// Drop the pre-tracing buffer without replaying it: the messages already went to standard error,
/// and the failure itself is filed in `trace.log` by the step that hit it.
pub(crate) fn clear_boot_diagnostics() {
    PRE_TRACING_DIAGNOSTICS.lock().unwrap_poison().clear();
}

/// Replay buffered diagnostics into the logs store after `init_tracing`.
pub(crate) fn replay_boot_diagnostics() {
    let messages = {
        let mut buf = PRE_TRACING_DIAGNOSTICS.lock().unwrap_poison();
        std::mem::take(&mut *buf)
    };
    for m in messages {
        tracing::warn!("{m}");
    }
}

/// The one supported boot order, returning the logs store: the file-level shape check of BOTH
/// stores (a stat and one 18-byte header read, no engine open, so a refusal leaves both untouched),
/// then the logs store inside `init_tracing` (which publishes the GUI log broadcast) and the
/// delivery of trace records earlier runs left, then the process-global inits and the consolidated
/// domain store. The store-lock check drives this same function, so a boot-order change cannot
/// silently weaken it.
///
/// `config::load_or_init()` must run first: an uninitialized root is a boot error here.
pub async fn open_stores() -> anyhow::Result<Arc<crate::logs::LogStore>> {
    let root = crate::config::CONFIG
        .try_storage_root()
        .context("config::load_or_init() must run before the stores are opened")
        .map_err(|e| record_startup_failure("boot::open_stores", e))?;
    let refusals: Vec<crate::db::StoreRefusal> = crate::db::wal_guard::scan_store_shapes(&root)
        .iter()
        .map(|store| {
            crate::db::StoreRefusal::new(store.store, &store.db_path, store.defect.reason())
                .with_environment(store.defect.is_environment_caused())
        })
        .collect();
    if !refusals.is_empty() {
        for refusal in &refusals {
            record_refusal(&root, refusal);
        }
        // Every unusable store is named, not only the first.
        let named = refusals
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("; ");
        return Err(anyhow::anyhow!(named));
    }
    let (log_store, log_broadcast) = crate::logs::init_tracing(&root)
        .await
        .map_err(|e| record_bring_up_failure(&root, "logs", e))?;
    let _ = crate::gui::LOG_BROADCAST.set(log_broadcast);
    // Owed write failures and dropped-record counts are said now: the launch may have had no
    // stream.
    crate::trace::report_owed_failures();
    crate::trace::report_dropped_records();
    if let Err(e) = crate::trace::delivery::deliver_after_boot(&log_store, &root).await {
        crate::trace::delivery::report_failure(&e);
    }
    crate::workspace_index::init_global(); // sync — no I/O
    crate::pipeline::chronicle::init_global(); // sync — no I/O
    // Not a store, so it names none — but it is still a start-up failure and is recorded.
    crate::agent::message_router::init_global()
        .map_err(|e| record_startup_failure("agent::message_router::init_global", e))?;
    crate::audio::voice::init_global()
        .map_err(|e| record_startup_failure("audio::voice::init_global", e))?;
    // Dead weight: delete it off the boot path; a failure only leaves it there.
    drop(tokio::task::spawn_blocking(
        crate::audio::remove_retired_models,
    ));
    crate::db::init_all_stores()
        .await
        .map_err(|e| record_bring_up_failure(&root, "core", e))?;
    Ok(log_store)
}

/// Point at the durable record; stderr already carries the block.
fn note_recorded(what: &str, filed: Option<failure_record::Filed>) {
    if let Some(pointer) = failure_record::recorded_pointer(what, filed) {
        boot_diagnostic(pointer);
    }
}

/// The boot-diagnostic one-liner plus the structured block in `<root>/trace.log`.
fn record_refusal(root: &Path, refusal: &crate::db::StoreRefusal) {
    boot_diagnostic(refusal.to_string());
    note_recorded(
        "start-up refusal",
        failure_record::record_startup_refusal(
            root,
            refusal.store,
            &refusal.db_path,
            &refusal.reason,
            refusal.environment,
        ),
    );
}

/// Passes the error through: a refusal (even under `.context()`) goes through [`record_refusal`], a
/// locked store is an environment-caused refusal, anything else names the store and path.
fn record_bring_up_failure(root: &Path, store: &'static str, e: anyhow::Error) -> anyhow::Error {
    if let Some(refusal) = e
        .chain()
        .find_map(|cause| cause.downcast_ref::<crate::db::StoreRefusal>())
    {
        record_refusal(root, refusal);
    } else if crate::db::is_store_lock_error(&e) {
        let reason = format!("a store is locked by another process — {e:#}");
        boot_diagnostic(format!("refusing to start: {reason}"));
        note_recorded(
            "start-up refusal",
            failure_record::record_startup_refusal(
                root,
                store,
                &crate::db::store_db_path(root, store),
                &reason,
                true,
            ),
        );
    } else {
        let report = failure_record::start_up_report(
            FailureKind::StartUpFailure,
            Some((store, crate::db::store_db_path(root, store))),
            format!("{e:#}"),
            crate::db::is_actionable_signal(&e),
        );
        note_recorded(
            "start-up failure",
            failure_record::record(Some(root), &report.render()),
        );
    }
    e
}

/// For start-up failures that are not store bring-up (a config load, a provider, another global
/// init). Returns `e` unchanged, so the start-failure screen shows it as passed and a caller
/// wanting a prefix there must put it in the error; the record names `context` as the failing step.
/// The root comes from [`crate::config::storage_root`], not `CONFIG.try_storage_root()`, which is
/// `None` until `load_or_init` succeeds.
///
/// Public and hidden for the binary's pre-store boot steps.
#[must_use]
#[doc(hidden)]
pub fn record_startup_failure(context: &str, e: anyhow::Error) -> anyhow::Error {
    let block = start_up_block(context, &e);
    let root = crate::config::storage_root();
    note_recorded(
        "start-up failure",
        failure_record::record(root.as_deref(), &block),
    );
    e
}

/// Like [`record_startup_failure`], under an explicitly given root: the pre-boot steps run before
/// `config::load_or_init()`. Filed once per condition, so a repeated launch does not grow the file.
#[must_use]
#[doc(hidden)]
pub fn record_launch_failure(root: &Path, context: &str, e: anyhow::Error) -> anyhow::Error {
    let block = start_up_block(context, &e);
    note_recorded(
        "start-up failure",
        failure_record::record(Some(root), &block),
    );
    e
}

/// The failing step as its own line, the reason as the error chain alone: the step is identity.
fn start_up_block(context: &str, e: &anyhow::Error) -> String {
    failure_record::start_up_report(
        FailureKind::StartUpFailure,
        None,
        format!("{e:#}"),
        crate::db::is_actionable_signal(e),
    )
    .step(context)
    .render()
}

/// The screen renders the returned error verbatim, so the qualifier lives in the error.
#[must_use]
#[doc(hidden)]
pub fn startup_panic_error(message: &str) -> anyhow::Error {
    anyhow::anyhow!("Startup panicked: {message}")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A refusal lands in `trace.log` with store, path and reason, even under `.context()`.
    #[test]
    fn startup_refusal_is_recorded_durably() {
        let tmp = tempfile::TempDir::new().expect("temp dir for test");
        let root = tmp.path();
        let db_path = crate::db::store_db_path(root, "core");
        let refusal =
            crate::db::StoreRefusal::new("core", &db_path, "the data file is empty (0 bytes)");
        let err = record_bring_up_failure(root, "core", anyhow::Error::new(refusal));
        assert!(
            format!("{err:#}").starts_with("refusing to start: store 'core' is not usable"),
            "got: {err:#}"
        );

        let body = std::fs::read_to_string(crate::trace::path(root)).expect("trace.log written");
        for needle in [
            "MahBot start-up refusal",
            "store: core",
            "db path:",
            "reason: the data file is empty (0 bytes)",
        ] {
            assert!(
                body.contains(needle),
                "trace.log must contain {needle:?}: {body}"
            );
        }

        let wrapped = anyhow::Error::new(crate::db::StoreRefusal::new(
            "logs",
            &crate::db::store_db_path(root, "logs"),
            "the data file is too short for a valid header (4 bytes)",
        ))
        .context("opening the logs store");
        let err = record_bring_up_failure(root, "logs", wrapped);
        assert!(
            format!("{err:#}").contains("refusing to start: store 'logs' is not usable"),
            "got: {err:#}"
        );
        let body = std::fs::read_to_string(crate::trace::path(root)).expect("trace.log written");
        assert!(
            body.contains("store: logs") && body.contains("(4 bytes)"),
            "a wrapped refusal must still be recorded: {body}"
        );

        // An unreadable file is not evidence of damage, so the refusal says so.
        let defect = crate::db::wal_guard::ShapeDefect::Unreadable;
        assert!(
            defect.is_environment_caused(),
            "a file that could not be read is not evidence of damage"
        );
        let unreadable = crate::db::StoreRefusal::new("core", &db_path, defect.reason())
            .with_environment(defect.is_environment_caused());
        record_bring_up_failure(root, "core", anyhow::Error::new(unreadable));
        let body = std::fs::read_to_string(crate::trace::path(root)).expect("trace.log written");
        assert!(
            body.contains(failure_record::ENVIRONMENT_CAUSE),
            "an environment-caused refusal must say so: {body}"
        );
    }
}
