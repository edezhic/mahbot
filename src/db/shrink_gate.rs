//! Pre-shrink consistency gate for reclaiming (TRUNCATE) WAL checkpoints.
//!
//! The engine derives the new main-file size from the page-1 header (`database_size × page_size`,
//! exactly the `PRAGMA page_count` asked for here) and truncates in place with no validation,
//! answering 0 both for a header declaring no pages and for a read it could not complete — so a
//! store with data and 0 pages would be truncated to nothing. Every reclaiming checkpoint compares
//! that answer with the file sizes already statted, and an inconsistent or unusable one (a
//! panicking probe included) is NOT issued; the refusal is recorded loudly.
//!
//! Not store classification — what counts as damaged stays in [`crate::db::wal_guard`] — and not a
//! failure: it never enters the checkpoint failure/stop machinery and never triggers recovery.
//! Nothing here opens a store file (wal_guard's lock rule).
//!
//! A refused round leaves the WAL unreclaimed too (the engine couples the shrink to the reclaiming
//! mode); a write between answer and checkpoint, a stale declared size, and an explicit connection
//! close stay uncovered.

use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::path::Path;

use futures_util::future::FutureExt;
use tracing::{error, warn};

use crate::db::failure_record::{self, FailureKind, FailureReport, RoundCounter};
use crate::db::wal_guard::WAL_HEADER_BYTES;
use crate::db::{OwnConnection, Value};

/// One answer the gate asked for: the value, or why not.
type Answer<T> = Result<T, String>;

#[derive(Debug)]
struct ShrinkRefusal {
    /// The store's own answer; `None` when unaskable.
    page_count: Option<u64>,
    /// Main-file size; `None` when unobtainable.
    main_bytes: Option<u64>,
    /// `-wal` size; `None` when unobtainable.
    wal_bytes: Option<u64>,
    cause: ShrinkRefusalCause,
}

#[derive(Debug)]
enum ShrinkRefusalCause {
    /// Zero pages while the main file or WAL holds data: the shrink would empty it.
    ZeroPagesWithData,
    /// The page count or a compared size could not be obtained: no shrink may run.
    UnusableAnswer(String),
}

impl ShrinkRefusal {
    /// A probe that panicked: nothing was measured.
    fn unusable(detail: String) -> Self {
        Self {
            page_count: None,
            main_bytes: None,
            wal_bytes: None,
            cause: ShrinkRefusalCause::UnusableAnswer(detail),
        }
    }

    /// Whether this is external, not a finding about the store: only a resource/permission/lock
    /// signal marks an unusable answer, and a zero answer never is.
    fn is_environmental(&self) -> bool {
        match &self.cause {
            ShrinkRefusalCause::ZeroPagesWithData => false,
            ShrinkRefusalCause::UnusableAnswer(detail) => {
                crate::db::text_is_actionable_signal(detail)
            }
        }
    }

    /// The decision, not a copy of the numbers; it stands alone in `trace.log`.
    fn reason(&self) -> String {
        match &self.cause {
            ShrinkRefusalCause::ZeroPagesWithData => "the store answers 0 pages while its files \
                 hold data — a page-1 header declaring no pages, or a header read the engine \
                 could not complete (it answers 0 for both); a reclaiming checkpoint would shrink \
                 the store to nothing, so none was issued"
                .to_string(),
            ShrinkRefusalCause::UnusableAnswer(detail) => format!(
                "the store's own page count or a file size it is compared against could not be \
                 obtained ({detail}) — a reclaiming checkpoint is not issued on an answer that \
                 cannot be trusted"
            ),
        }
    }
}

/// The only place a [`ShrinkRefusal`] is built; `None` = a reclaiming checkpoint may be issued.
fn verdict(
    page_count: Answer<u64>,
    main_bytes: Answer<u64>,
    wal_bytes: Answer<u64>,
) -> Option<ShrinkRefusal> {
    // An untrusted answer is itself a reason not to shrink: the check cannot vouch for the store.
    let errors: Vec<&str> = [&page_count, &main_bytes, &wal_bytes]
        .into_iter()
        .filter_map(|answer| answer.as_ref().err().map(String::as_str))
        .collect();
    let cause = if errors.is_empty() {
        let holds_data = matches!(main_bytes, Ok(bytes) if bytes > 0)
            || matches!(wal_bytes, Ok(bytes) if bytes > WAL_HEADER_BYTES);
        if page_count == Ok(0) && holds_data {
            ShrinkRefusalCause::ZeroPagesWithData
        } else {
            return None;
        }
    } else {
        ShrinkRefusalCause::UnusableAnswer(errors.join("; "))
    };
    Some(ShrinkRefusal {
        page_count: page_count.ok(),
        main_bytes: main_bytes.ok(),
        wal_bytes: wal_bytes.ok(),
        cause,
    })
}

fn stat_bytes(path: &Path, what: &str) -> Answer<u64> {
    crate::db::wal_guard::stat_size(path).map_err(|e| format!("{what} stat failed: {e}"))
}

/// Ask the store for its page count and compare it with the file sizes; `Some(_)` = no reclaiming
/// checkpoint. It asks the connection that will run the compaction ([`OwnConnection`]), not a
/// reader whose snapshot could lag: both must come from ONE connection.
async fn probe(conn: &impl OwnConnection) -> Option<ShrinkRefusal> {
    let page_count = match conn.own_query("PRAGMA page_count;").await {
        Ok(rows) => match rows.first().map(|row| row.get_value(0)) {
            Some(value) => page_count_value(value),
            None => Err("the page count query returned no row".to_string()),
        },
        Err(e) => Err(format!("the page count query failed: {e}")),
    };
    let main_bytes = stat_bytes(conn.db_path(), "main file");
    let wal_bytes = stat_bytes(&crate::db::wal_path(conn.db_path()), "wal");
    verdict(page_count, main_bytes, wal_bytes)
}

/// Only a non-negative integer is usable; anything else is why not.
fn page_count_value(value: Result<Value, ::turso::Error>) -> Answer<u64> {
    match value {
        Ok(Value::Integer(n)) => {
            u64::try_from(n).map_err(|_| format!("the page count is negative ({n})"))
        }
        Ok(other) => Err(format!(
            "the page count is not a non-negative integer ({other:?})"
        )),
        Err(e) => Err(format!("the page count read failed: {e}")),
    }
}

/// Per-file count of refused rounds, for the process's lifetime.
static REFUSAL_ROUNDS: RoundCounter = RoundCounter::new();

/// Record a refused shrink loudly: the first refusal of a file in this process files a durable
/// block (it survives where the log may be gone), later rounds only warn with the count, filed once
/// per condition. `store` is the logical store; `db_path` is the main file of the connection that
/// runs the checkpoint and keys the count, so the boot rebuild's temp copy never consumes this
/// file's first-refusal slot; `root` `None` sends the block to stderr.
fn record_refusal(
    store: &'static str,
    db_path: &Path,
    refusal: &ShrinkRefusal,
    root: Option<&Path>,
) {
    let further_rounds = REFUSAL_ROUNDS.prior_rounds(&db_path.to_string_lossy());
    if further_rounds > 0 {
        warn!(
            store,
            reason = %refusal.reason(),
            further_rounds,
            "Reclaiming checkpoint refused again — already recorded on its first refusal",
        );
        return;
    }
    error!(
        store,
        reason = %refusal.reason(),
        "Reclaiming checkpoint refused — the store's own page count does not match its files; no shrink was issued",
    );
    let report = FailureReport::new(FailureKind::ShrinkRefused)
        .store(store)
        .db_path(db_path.to_path_buf())
        .reason(refusal.reason())
        .environment(refusal.is_environmental())
        .extra(match refusal.page_count {
            Some(count) => format!("page count: {count}"),
            None => "page count: unavailable".to_string(),
        })
        .extra(match refusal.main_bytes {
            Some(bytes) => format!("main file: {bytes} bytes"),
            None => "main file: unavailable".to_string(),
        })
        .extra(failure_record::artifact_state_line(refusal.wal_bytes));
    failure_record::record_and_point(root, "reclaiming checkpoint refused", &report);
}

/// Probe and, on a refusal, record it loudly; `true` = a reclaiming checkpoint may be issued.
pub(crate) async fn shrink_allowed(
    conn: &impl OwnConnection,
    store: &'static str,
    root: Option<&Path>,
) -> bool {
    shrink_allowed_inner(probe(conn), conn, store, root).await
}

/// The gate over a probe's answer; a refusal is recorded first. A panicking probe is refused like
/// any other answer and never unwinds into the caller. `probe` is a parameter — the only seam —
/// because a panicking probe is not otherwise producible.
async fn shrink_allowed_inner<F>(
    probe: F,
    conn: &impl OwnConnection,
    store: &'static str,
    root: Option<&Path>,
) -> bool
where
    F: Future<Output = Option<ShrinkRefusal>>,
{
    let refusal = match AssertUnwindSafe(probe).catch_unwind().await {
        Ok(refusal) => refusal,
        Err(payload) => Some(ShrinkRefusal::unusable(format!(
            "the pre-shrink probe panicked: {}",
            crate::util::panic_message(&*payload)
        ))),
    };
    let Some(refusal) = refusal else {
        return true;
    };
    record_refusal(store, conn.db_path(), &refusal, root);
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[expect(clippy::too_many_lines)] // one table-driven case per behavior
    fn verdict_refuses_only_states_a_shrink_would_destroy_or_cannot_trust() {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        enum Expected {
            Allowed,
            ZeroPagesWithData,
            UnusableAnswer,
        }
        struct Case {
            name: &'static str,
            page_count: Answer<u64>,
            main_bytes: Answer<u64>,
            wal_bytes: Answer<u64>,
            expected: Expected,
            reason_contains: Option<&'static str>,
        }
        let cases = [
            Case {
                name: "healthy store, header-only WAL",
                page_count: Ok(5),
                main_bytes: Ok(20_480),
                wal_bytes: Ok(WAL_HEADER_BYTES),
                expected: Expected::Allowed,
                reason_contains: None,
            },
            Case {
                name: "healthy store, no WAL",
                page_count: Ok(5),
                main_bytes: Ok(20_480),
                wal_bytes: Ok(0),
                expected: Expected::Allowed,
                reason_contains: None,
            },
            Case {
                name: "empty store",
                page_count: Ok(0),
                main_bytes: Ok(0),
                wal_bytes: Ok(0),
                expected: Expected::Allowed,
                reason_contains: None,
            },
            Case {
                name: "empty store, WAL at exactly its header",
                page_count: Ok(0),
                main_bytes: Ok(0),
                wal_bytes: Ok(WAL_HEADER_BYTES),
                expected: Expected::Allowed,
                reason_contains: None,
            },
            Case {
                name: "zero pages, non-empty main file",
                page_count: Ok(0),
                main_bytes: Ok(159_744),
                wal_bytes: Ok(0),
                expected: Expected::ZeroPagesWithData,
                reason_contains: Some("0 pages"),
            },
            Case {
                name: "zero pages, frames only in the WAL",
                page_count: Ok(0),
                main_bytes: Ok(0),
                wal_bytes: Ok(4096),
                expected: Expected::ZeroPagesWithData,
                reason_contains: Some("0 pages"),
            },
            Case {
                name: "zero pages, data in both files",
                page_count: Ok(0),
                main_bytes: Ok(100),
                wal_bytes: Ok(4096),
                expected: Expected::ZeroPagesWithData,
                reason_contains: None,
            },
            Case {
                name: "page count probe failed",
                page_count: Err("the page count query failed: injected".to_string()),
                main_bytes: Ok(1),
                wal_bytes: Ok(0),
                expected: Expected::UnusableAnswer,
                reason_contains: Some("the page count query failed: injected"),
            },
            Case {
                name: "main file stat failed",
                page_count: Ok(3),
                main_bytes: Err("main file stat failed: injected".to_string()),
                wal_bytes: Ok(0),
                expected: Expected::UnusableAnswer,
                reason_contains: Some("main file stat failed: injected"),
            },
            Case {
                name: "WAL stat failed",
                page_count: Ok(3),
                main_bytes: Ok(1),
                wal_bytes: Err("wal stat failed: injected".to_string()),
                expected: Expected::UnusableAnswer,
                reason_contains: Some("wal stat failed: injected"),
            },
            Case {
                name: "every answer unusable",
                page_count: Err("the page count query failed: injected".to_string()),
                main_bytes: Err("main file stat failed: injected".to_string()),
                wal_bytes: Err("wal stat failed: injected".to_string()),
                expected: Expected::UnusableAnswer,
                reason_contains: Some(
                    "the page count query failed: injected; main file stat failed: injected; \
                     wal stat failed: injected",
                ),
            },
        ];
        for case in cases {
            let result = verdict(case.page_count, case.main_bytes, case.wal_bytes);
            let (actual, reason) = match &result {
                None => (Expected::Allowed, String::new()),
                Some(refusal) => (
                    match refusal.cause {
                        ShrinkRefusalCause::ZeroPagesWithData => Expected::ZeroPagesWithData,
                        ShrinkRefusalCause::UnusableAnswer(_) => Expected::UnusableAnswer,
                    },
                    refusal.reason(),
                ),
            };
            assert_eq!(actual, case.expected, "case {}: {result:?}", case.name);
            if let Some(needle) = case.reason_contains {
                assert!(
                    reason.contains(needle),
                    "case {}: the reason {reason:?} must contain {needle:?}",
                    case.name,
                );
            }
        }
    }

    /// A panicking probe is refused and recorded, and never reads as a checkpoint failure.
    #[tokio::test]
    async fn a_panicking_probe_is_refused_and_recorded() {
        let tmp = tempfile::TempDir::new().expect("temp dir");
        let db_path = tmp.path().join("probe.db");
        let conn =
            crate::db::open_with_schema(&db_path, "CREATE TABLE probe (id INTEGER PRIMARY KEY);")
                .await
                .expect("create the probe store");

        let allowed = shrink_allowed_inner(
            async { panic!("injected probe panic") },
            &conn,
            "shrink_gate_panic_probe",
            Some(tmp.path()),
        )
        .await;

        assert!(!allowed, "a panicking probe must refuse the shrink");
        let body = std::fs::read_to_string(tmp.path().join("trace.log")).expect("trace.log");
        assert!(
            body.contains("MahBot store shrink refused"),
            "the refusal must be filed: {body}"
        );
        assert!(
            body.contains("injected probe panic"),
            "the refusal must carry the panic as its reason: {body}"
        );
        assert!(
            !body.contains("MahBot checkpoint failure"),
            "a panicking probe must not read as a checkpoint failure: {body}"
        );
    }
}
