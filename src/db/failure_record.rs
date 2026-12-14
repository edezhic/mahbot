//! The service's durable failure record: one `failure` event in `<root>/trace.log`, for the
//! failures the service *handles*, once per condition and never removed. A panic's record is
//! [`crate::panic_record`]'s `panic`, written where no runtime or store lock is available. Every
//! severe failure the service survives — or refuses to survive — is appended here as a block
//! through the single entry point [`record`]: with a storage root the block becomes one event's
//! body, else it goes whole to the stream the launch originally had. The entry point is bounded:
//! [`record`] writes a CONDITION's first block in this run and only counts the rest — the identity
//! lines ([`condition_lines`]), what it is about rather than what it says. One kind on one artifact
//! is one block, worded differently or not; a different store, step or cause class files its own.
//! The bound is per run and in memory ([`crate::trace::record_once`]): nothing is read back from
//! the file to decide it, and the count of suppressed repeats is appended by
//! [`crate::trace::flush_suppressed`]. No caller can bypass it. A checkpoint failure carries the
//! engine's own reason on its `reason:` line ([`crate::db::checkpoint_cause`]).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};

use crate::util::UnwrapPoison;

/// The artifact lines a block that names no store renders: a config load, a provider or another
/// global init has no store to name, and the block says so rather than omitting either line — never
/// a claim about the cause, since a panic inside a store bring-up reaches this shape too (the
/// binary's `bootstrap` step). Every kind whose failure IS about a store fills both fields
/// ([`FailureReport::store`] / [`FailureReport::db_path`]).
pub(crate) const NO_STORE: &str = "store: none (this block names no store)";
pub(crate) const NO_DB_PATH: &str = "db path: none (this block names neither)";

/// The not-obtainable wording of the artifact-state line.
const ARTIFACT_STATE_UNAVAILABLE: &str = "artifact state: not obtainable (no -wal size measured)";

/// The artifact state every per-store block reports: the `-wal` size, read stat-only. `None`
/// renders the not-obtainable line.
pub(crate) fn artifact_state_line(wal_bytes: Option<u64>) -> String {
    match wal_bytes {
        Some(bytes) => format!("artifact state: wal_size={bytes}"),
        None => ARTIFACT_STATE_UNAVAILABLE.to_string(),
    }
}

pub(crate) const ENVIRONMENT_CAUSE: &str = "cause: environment — not store damage";

/// Which severe failure a block reports; the variant's header is the title.
#[derive(Debug)]
pub(crate) enum FailureKind {
    StartUpRefusal,
    /// A start-up step failed without a store refusal (a bring-up error, a launch).
    StartUpFailure,
    /// A store's periodic checkpoint failure window was exhausted.
    CheckpointFailure,
    ExitCheckpointFailure,
    RuntimeIntegrityFailure,
    /// A reclaiming checkpoint was refused: the page count would not shrink.
    ShrinkRefused,
}

impl FailureKind {
    /// The block's title line, written first by [`FailureReport::render`].
    fn header(&self) -> &'static str {
        match self {
            Self::StartUpRefusal => "MahBot start-up refusal",
            Self::StartUpFailure => "MahBot start-up failure",
            Self::CheckpointFailure => "MahBot checkpoint failure",
            Self::ExitCheckpointFailure => "MahBot exit checkpoint failure",
            Self::RuntimeIntegrityFailure => "MahBot runtime integrity failure",
            Self::ShrinkRefused => "MahBot store shrink refused",
        }
    }
}

#[derive(Debug)]
pub(crate) struct FailureReport {
    kind: FailureKind,
    store: Option<&'static str>,
    db_path: Option<PathBuf>,
    /// The failing step, for a block that has no store to name.
    step: Option<String>,
    reason: Option<String>,
    environment: bool,
    extra: Vec<String>,
}

impl FailureReport {
    #[must_use]
    pub(crate) fn new(kind: FailureKind) -> Self {
        Self {
            kind,
            store: None,
            db_path: None,
            step: None,
            reason: None,
            environment: false,
            extra: Vec::new(),
        }
    }

    #[must_use]
    pub(crate) fn store(mut self, store: &'static str) -> Self {
        self.store = Some(store);
        self
    }

    #[must_use]
    pub(crate) fn db_path(mut self, db_path: PathBuf) -> Self {
        self.db_path = Some(db_path);
        self
    }

    #[must_use]
    pub(crate) fn step(mut self, step: &str) -> Self {
        self.step = Some(step.to_string());
        self
    }

    #[must_use]
    pub(crate) fn reason(mut self, reason: impl Into<String>) -> Self {
        self.reason = Some(reason.into());
        self
    }

    #[must_use]
    pub(crate) fn environment(mut self, environment: bool) -> Self {
        self.environment = environment;
        self
    }

    /// Append a verbatim line (a probe outcome, the artifact line).
    #[must_use]
    pub(crate) fn extra(mut self, line: impl Into<String>) -> Self {
        self.extra.push(line.into());
        self
    }

    #[must_use]
    pub(crate) fn render(&self) -> String {
        use std::fmt::Write;
        let mut body = String::new();
        // The event's header carries the one timestamp.
        let _ = writeln!(body, "{}", self.kind.header());
        match self.store {
            Some(store) => {
                let _ = writeln!(body, "store: {store}");
            }
            None => {
                let _ = writeln!(body, "{NO_STORE}");
            }
        }
        match &self.db_path {
            Some(db_path) => {
                let _ = writeln!(body, "db path: {}", db_path.display());
            }
            None => {
                let _ = writeln!(body, "{NO_DB_PATH}");
            }
        }
        if let Some(step) = &self.step {
            let _ = writeln!(body, "step: {step}");
        }
        if self.environment {
            let _ = writeln!(body, "{ENVIRONMENT_CAUSE}");
        }
        if let Some(reason) = &self.reason {
            let _ = writeln!(body, "reason: {reason}");
        }
        // How the process was started, for a block written before the start line.
        if let Some(launch) = crate::trace::launch_line() {
            let _ = writeln!(body, "{launch}");
        }
        for line in &self.extra {
            let _ = writeln!(body, "{line}");
        }
        body
    }
}

/// One process-lifetime per-key round counter.
pub(crate) struct RoundCounter(LazyLock<Mutex<HashMap<String, u64>>>);

impl RoundCounter {
    pub(crate) const fn new() -> Self {
        Self(LazyLock::new(|| Mutex::new(HashMap::new())))
    }

    /// Count a round for `key`: `0` on the first round in this process.
    pub(crate) fn prior_rounds(&self, key: &str) -> u64 {
        let mut rounds = self.0.lock().unwrap_poison();
        let count = rounds.entry(key.to_string()).or_insert(0);
        *count += 1;
        *count - 1
    }
}

/// A block's condition: the lines saying what it is about.
fn condition_lines(block: &str) -> String {
    let mut kept: Vec<&str> = Vec::new();
    for line in block.lines() {
        if line.starts_with("MahBot ")
            || line.starts_with("store: ")
            || line.starts_with("db path: ")
            || line.starts_with("step: ")
            || line.starts_with("cause: ")
        {
            kept.push(line);
        }
    }
    kept.join("\n")
}

/// Where one [`record`] call left the block.
#[derive(Debug)]
pub(crate) enum Filed {
    Appended(PathBuf),
    Held(PathBuf),
}

/// The single write entry point: file `block` as one event unless its condition is already held.
/// Never panics — a recorder that could fail its caller would hide the failure it records.
pub(crate) fn record(root: Option<&Path>, block: &str) -> Option<Filed> {
    let Some(root) = root else {
        unfiled(
            block,
            "the storage root is unresolvable — this failure could not be filed in trace.log",
        );
        return None;
    };
    let path = crate::trace::path(root);
    let event = crate::trace::Event::new(crate::trace::KIND_FAILURE).body(block);
    match crate::trace::record_once(root, &condition_lines(block), event) {
        crate::trace::Once::Written => {
            // The repeats held this run are counted after the new block.
            crate::trace::flush_suppressed(root);
            Some(Filed::Appended(path))
        }
        crate::trace::Once::Suppressed => Some(Filed::Held(path)),
        crate::trace::Once::Failed => {
            // The trace writer reported the write failure; what it could not carry is the block.
            unfiled(
                block,
                &format!("the failure could not be filed in {}", path.display()),
            );
            None
        }
    }
}

/// The pointer an operator can follow to the block, or `None` when the write fell back to the
/// stream (which already carried it).
pub(crate) fn recorded_pointer(what: &str, filed: Option<Filed>) -> Option<String> {
    filed.map(|filed| {
        let (verb, path) = match filed {
            Filed::Appended(path) => ("recorded", path),
            Filed::Held(path) => ("already recorded", path),
        };
        format!("{what} {verb} in {}", path.display())
    })
}

/// File `report` and point the operator at the file, on the log channel (the boot path prints the
/// same pointer on its diagnostics channel instead — see [`crate::boot`]). `what` names the failure
/// in that pointer.
pub(crate) fn record_and_point(root: Option<&Path>, what: &str, report: &FailureReport) {
    let filed = record(root, &report.render());
    if let Some(pointer) = recorded_pointer(what, filed) {
        tracing::info!("{pointer}");
    }
}

/// The fallback's text: the whole block plus why it could not be filed — never a pointer to a file
/// that lacks it.
fn unfiled_block(block: &str, reason: &str) -> String {
    format!("{block}\nnote: {reason}")
}

/// Report a block the file could not take: on the launch's original stream and owed to the activity
/// log.
fn unfiled(block: &str, reason: &str) {
    let text = unfiled_block(block, reason);
    crate::trace::fallback_write(&text);
    crate::trace::owe_to_activity_log(&text, true);
}

/// The one start-up block shape: the store and db path when the step was a store, the reason, the
/// environment note.
pub(crate) fn start_up_report(
    kind: FailureKind,
    store: Option<(&'static str, PathBuf)>,
    reason: String,
    environment: bool,
) -> FailureReport {
    let report = FailureReport::new(kind)
        .reason(reason)
        .environment(environment);
    match store {
        Some((name, db_path)) => report.store(name).db_path(db_path),
        None => report,
    }
}

/// Record a start-up refusal block; `None` when it went to stderr instead. Filed once per
/// condition.
pub(crate) fn record_startup_refusal(
    root: &Path,
    store: &'static str,
    db_path: &Path,
    reason: &str,
    environment: bool,
) -> Option<Filed> {
    let report = start_up_report(
        FailureKind::StartUpRefusal,
        Some((store, db_path.to_path_buf())),
        reason.to_string(),
        environment,
    );
    record(Some(root), &report.render())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A repeating condition is filed once — the record itself carries it. Identity is the kind,
    /// store/step and cause class, not the wording.
    #[test]
    fn a_repeated_launch_failure_is_filed_once() {
        let tmp = tempfile::TempDir::new().expect("temp dir for test");
        // Counted by event, not text: a suppressed-count event repeats the condition's lines.
        let blocks = || {
            std::fs::read_to_string(crate::trace::path(tmp.path()))
                .unwrap_or_default()
                .lines()
                .filter(|line| {
                    line.starts_with(crate::trace::HEADER_PREFIX) && line.contains(" failure ")
                })
                .count()
        };
        // `record` answers `Some(path)` for a filed and a held block alike, so the file decides.
        let filed = |report: FailureReport| {
            let before = blocks();
            assert!(
                record(Some(tmp.path()), &report.render()).is_some(),
                "the write must land in the record"
            );
            blocks() > before
        };
        let startup = |reason: &str, environment: bool| {
            start_up_report(
                FailureKind::StartUpFailure,
                None,
                reason.to_string(),
                environment,
            )
            .step("providers::init_global")
        };

        assert!(
            filed(startup("no provider credential", false)),
            "the first failure is filed"
        );
        assert!(
            !filed(startup("the provider credential is missing", false)),
            "the same condition worded differently is not filed again"
        );
        // The one sentence the operator reads must not read as this launch's own filing.
        let held = recorded_pointer(
            "start-up failure",
            record(
                Some(tmp.path()),
                &startup("no provider credential", false).render(),
            ),
        );
        assert!(
            held.as_deref()
                .is_some_and(|p| p.starts_with("start-up failure already recorded in ")),
            "a condition the record holds must be pointed at as such: {held:?}"
        );
        assert!(
            !filed(
                startup("the provider credential is missing", false)
                    .extra("artifact state: wal_size=9")
            ),
            "an extra line is not identity either"
        );
        assert!(
            filed(
                startup("the provider credential is missing", false).step("config::load_or_init")
            ),
            "a different step is a condition of its own"
        );
        assert!(
            filed(startup("no provider credential", true)),
            "a different cause class is a condition of its own"
        );
        assert!(
            filed(
                FailureReport::new(FailureKind::StartUpFailure)
                    .store("core")
                    .db_path(PathBuf::from("/tmp/db/core.db"))
                    .reason("no provider credential")
            ),
            "a different artifact is a condition of its own"
        );
        assert!(
            filed(
                FailureReport::new(FailureKind::StartUpFailure)
                    .store("core")
                    .db_path(PathBuf::from("/tmp/db/logs.db"))
                    .reason("no provider credential")
            ),
            "another db path of one store is a condition of its own"
        );
        let body = std::fs::read_to_string(crate::trace::path(tmp.path())).expect("trace.log");
        assert_eq!(blocks(), 5, "five conditions, five blocks: {body}");
    }
}
