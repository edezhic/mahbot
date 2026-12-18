//! The stop signals of a run and the one place they are fired: the per-run cancel and the
//! workspace pause are one [`Stop`]; drain and shutdown are process facts read from
//! [`crate::shutdown`], never duplicated.
//!
//! The registry holds every live run's [`Stop`], for the rounds that are not an [`crate::Agent`]
//! and have no stop to hand to an outside caller.
//!
//! The invariant: the reason is a *function* of the signals, never stored beside them, so the
//! classifier, the failure reason and the cut-short gate cannot disagree about one run.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use tokio_util::sync::CancellationToken;

use crate::util::UnwrapPoison;

/// No cancel cause recorded yet.
const CANCEL_NONE: u8 = 0;
/// A process force-cancel (drain cap, forced shutdown) fired the token.
const CANCEL_FORCED: u8 = 1;
/// A deliberate per-run cancel fired the token; it outranks a later process force-cancel.
const CANCEL_DELIBERATE: u8 = 2;

/// Why a run stopped — apart from [`crate::tools::shell::Stop`], a *process* ending. A deliberate
/// per-run cancel outranks the process pair, which outranks a workspace pause.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StopReason {
    /// A deliberate cancel: the GUI's stop, a re-dispatch, a phase transition.
    Cancelled,
    /// A workspace pause: stops at the next round boundary, re-driven on unpause.
    Paused,
    /// The graceful drain: in-flight work finishes, nothing new starts.
    Drain,
    /// The process is shutting down.
    Shutdown,
}

impl StopReason {
    /// The process-wide reason: the drain first, because a force-cancel fires the token mid-drain.
    #[must_use]
    pub(crate) const fn process(draining: bool, shutting_down: bool) -> Option<Self> {
        if draining {
            Some(Self::Drain)
        } else if shutting_down {
            Some(Self::Shutdown)
        } else {
            None
        }
    }

    /// The stored label: the strings the classifier returned before this type existed.
    #[must_use]
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Cancelled => "internal_cancel",
            Self::Paused => "pause",
            Self::Drain => "drain",
            Self::Shutdown => "shutdown",
        }
    }
}

/// One run's stop: the signals it can be stopped by, owned in one place; the registry holds the
/// same `Arc`. Drain and shutdown are process facts ([`crate::shutdown`]) that [`Self::reason`]
/// reads.
#[derive(Default)]
pub(crate) struct Stop {
    cancel: CancellationToken,
    /// Why the cancel token fired: none, a process force-cancel, or a deliberate per-run cancel
    /// (which outranks a later force-cancel).
    cancel_cause: AtomicU8,
    pause_requested: AtomicBool,
    /// The record of having obeyed the pause, which an unpause must not erase.
    pause_obeyed: AtomicBool,
}

impl Stop {
    /// Fire a stop of one kind, returning whether anything changed. Drain and shutdown are the
    /// process's to fire; asking here changes nothing.
    pub(crate) fn fire(&self, reason: StopReason) -> bool {
        let token = match reason {
            StopReason::Cancelled => {
                self.cancel_cause.store(CANCEL_DELIBERATE, Ordering::SeqCst);
                &self.cancel
            }
            StopReason::Paused => return !self.pause_requested.swap(true, Ordering::SeqCst),
            StopReason::Drain | StopReason::Shutdown => return false,
        };
        let already = token.is_cancelled();
        token.cancel();
        !already
    }

    /// Force the run to stop for the process's sake (the drain cap or a forced shutdown): the token
    /// fires like a cancel, but the run's reason stays the process's, so its work resumes after
    /// restart instead of settling stopped. A deliberately cancelled run keeps its own reason.
    pub(crate) fn force_cancel(&self) {
        let _ = self.cancel_cause.compare_exchange(
            CANCEL_NONE,
            CANCEL_FORCED,
            Ordering::SeqCst,
            Ordering::SeqCst,
        );
        self.cancel.cancel();
    }

    /// Whether this stop has fired. A pause answers from the obeyed record, so a resumed workspace
    /// cannot un-stop a bailed run.
    #[must_use]
    pub(crate) fn is_fired(&self, reason: StopReason) -> bool {
        match reason {
            StopReason::Cancelled => self.cancel.is_cancelled(),
            StopReason::Paused => self.pause_obeyed.load(Ordering::SeqCst),
            StopReason::Drain => crate::shutdown::is_draining(),
            StopReason::Shutdown => crate::shutdown::shutdown_token().is_cancelled(),
        }
    }

    /// The one place a run's reason is derived: a deliberate per-run cancel first, then the
    /// process pair, then a pause. A force-cancel for the process's sake (drain cap, forced
    /// shutdown) reports the process reason, so the cut turn stays resumable.
    #[must_use]
    pub(crate) fn reason(&self) -> Option<StopReason> {
        if self.is_fired(StopReason::Cancelled) {
            if self.cancel_cause.load(Ordering::SeqCst) == CANCEL_FORCED
                && let Some(reason) = StopReason::process(
                    crate::shutdown::is_draining(),
                    crate::shutdown::shutdown_token().is_cancelled(),
                )
            {
                return Some(reason);
            }
            return Some(StopReason::Cancelled);
        }
        StopReason::process(
            crate::shutdown::is_draining(),
            crate::shutdown::shutdown_token().is_cancelled(),
        )
        .or_else(|| {
            self.is_fired(StopReason::Paused)
                .then_some(StopReason::Paused)
        })
    }

    #[must_use]
    pub(crate) fn pause_requested(&self) -> bool {
        self.pause_requested.load(Ordering::SeqCst)
    }

    /// Drop the live request on unpause; the obeyed record stays.
    pub(crate) fn clear_pause(&self) -> bool {
        self.pause_requested.swap(false, Ordering::SeqCst)
    }

    /// Record for good that the run obeyed the pause.
    pub(crate) fn obey_pause(&self) {
        self.pause_obeyed.store(true, Ordering::SeqCst);
    }
}

/// How many unregistered-cancel marks are kept.
const FIRED_MARKS: usize = 32;

/// Every live run's [`Stop`], keyed by the id a cancel addresses.
static RUNS: LazyLock<RunRegistry> = LazyLock::new(RunRegistry::default);

#[derive(Default)]
struct RunRegistry {
    inner: Mutex<RunState>,
}

#[derive(Default)]
struct RunState {
    runs: HashMap<String, Entry>,
    /// Ids a cancel fired for while nothing was registered — a boot resume registers after the scan
    /// that picked its run. The registration that follows starts pre-fired; marks nothing claims
    /// expire by cap.
    fired: VecDeque<String>,
}

struct Entry {
    stop: Arc<Stop>,
}

impl RunRegistry {
    fn register(&self, job_id: &str) -> RunGuard {
        let mut state = self.inner.lock().unwrap_poison();
        // A cancel fired while this id had no entry: the run starts pre-fired.
        let pre_fired = match state.fired.iter().position(|id| id == job_id) {
            Some(at) => {
                state.fired.remove(at);
                true
            }
            None => false,
        };
        let stop = Arc::new(Stop::default());
        if pre_fired {
            stop.fire(StopReason::Cancelled);
        }
        state.runs.insert(job_id.to_string(), Entry { stop });
        RunGuard {
            job_id: job_id.to_string(),
        }
    }

    /// Fire a run's cancel through its own [`Stop`]; the entry stays. An id with no entry leaves a
    /// mark for a racing registration.
    fn fire(&self, job_id: &str) -> bool {
        let mut state = self.inner.lock().unwrap_poison();
        if let Some(entry) = state.runs.get(job_id) {
            return entry.stop.fire(StopReason::Cancelled);
        }
        if !state.fired.iter().any(|id| id == job_id) {
            if state.fired.len() == FIRED_MARKS {
                let _ = state.fired.pop_front();
            }
            state.fired.push_back(job_id.to_string());
        }
        false
    }

    fn cancelled(&self, job_id: &str) -> bool {
        self.inner
            .lock()
            .unwrap_poison()
            .runs
            .get(job_id)
            .is_some_and(|entry| entry.stop.is_fired(StopReason::Cancelled))
    }

    fn cancel_token(&self, job_id: &str) -> Option<CancellationToken> {
        self.inner
            .lock()
            .unwrap_poison()
            .runs
            .get(job_id)
            .map(|entry| entry.stop.cancel.clone())
    }

    fn is_registered(&self, job_id: &str) -> bool {
        self.inner.lock().unwrap_poison().runs.contains_key(job_id)
    }

    fn unregister(&self, job_id: &str) {
        self.inner.lock().unwrap_poison().runs.remove(job_id);
    }
}

/// RAII guard: removes the run's entry when the invocation exits, panics included.
pub(crate) struct RunGuard {
    job_id: String,
}

impl Drop for RunGuard {
    fn drop(&mut self) {
        RUNS.unregister(&self.job_id);
    }
}

/// Register the run's [`Stop`]; the caller holds the guard for the whole invocation.
pub(crate) fn register(job_id: &str) -> RunGuard {
    RUNS.register(job_id)
}

/// Fire the run's cancel through its [`Stop`], reporting whether this call changed it. Must be
/// called BEFORE any row deletion so the invocation observes it at its next boundary. An id not yet
/// registered is marked, so the registration that follows starts cancelled.
pub(crate) fn fire(job_id: &str) -> bool {
    RUNS.fire(job_id)
}

pub(crate) fn cancelled(job_id: &str) -> bool {
    RUNS.cancelled(job_id)
}

/// Resolve when the run's cancel fires. Never resolves for an unregistered id: it is marked, not
/// signalled.
pub(crate) async fn await_cancel(job_id: &str) {
    match RUNS.cancel_token(job_id) {
        Some(token) => token.cancelled().await,
        None => std::future::pending::<()>().await,
    }
}

pub(crate) fn is_registered(job_id: &str) -> bool {
    RUNS.is_registered(job_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pause_stop_records_the_request_and_the_obedience_apart() {
        let stop = Stop::default();
        assert!(!stop.pause_requested(), "a fresh run is not paused");
        assert!(
            stop.fire(StopReason::Paused),
            "the first request changes the state"
        );
        assert!(stop.pause_requested());
        assert!(
            !stop.fire(StopReason::Paused),
            "a repeated request changes nothing"
        );
        assert!(
            !stop.is_fired(StopReason::Paused),
            "the request is not yet obeyed"
        );

        stop.obey_pause();
        assert!(
            stop.is_fired(StopReason::Paused),
            "the record survives the unpause"
        );

        assert!(stop.clear_pause(), "the unpause clears the live request");
        assert!(!stop.pause_requested());
        assert!(!stop.clear_pause(), "a second unpause changes nothing");
        assert!(
            stop.is_fired(StopReason::Paused),
            "the obeyed record is never cleared"
        );
    }

    #[test]
    fn a_drain_outranks_a_token_a_force_cancel_fired_mid_drain() {
        assert_eq!(StopReason::process(false, false), None);
        assert_eq!(StopReason::process(true, false), Some(StopReason::Drain));
        assert_eq!(StopReason::process(false, true), Some(StopReason::Shutdown));
        assert_eq!(
            StopReason::process(true, true),
            Some(StopReason::Drain),
            "a force-cancel fires the token mid-drain; the drain names the stop"
        );
    }

    #[test]
    #[serial_test::serial(drain)]
    fn a_force_cancel_reports_the_process_reason_unless_deliberately_cancelled() {
        let _drain = crate::util::test::DrainGuard::begin();
        let forced = Stop::default();
        forced.force_cancel();
        assert_eq!(
            forced.reason(),
            Some(StopReason::Drain),
            "a drain-cap force-cancel leaves the cut turn resumable"
        );

        let cancelled = Stop::default();
        cancelled.fire(StopReason::Cancelled);
        cancelled.force_cancel();
        assert_eq!(
            cancelled.reason(),
            Some(StopReason::Cancelled),
            "a deliberate cancel keeps its reason when shutdown_all force-cancels it"
        );

        let raced = Stop::default();
        raced.force_cancel();
        raced.fire(StopReason::Cancelled);
        assert_eq!(
            raced.reason(),
            Some(StopReason::Cancelled),
            "a deliberate cancel fired after a force-cancel still wins"
        );
    }

    /// The run's lifecycle: an unregistered id reports no signal, a registered one reports it until
    /// its guard drops. A cancel of an unregistered id is not lost — the registration racing it
    /// starts pre-fired.
    #[tokio::test]
    async fn cancel_fires_the_registered_stop_and_the_guard_removes_the_entry_on_drop() {
        // Unregistered id: the cancel leaves a mark for a racing registration, and `cancelled`
        // stays false.
        assert!(!fire("stop_unregistered_run"));
        assert!(!cancelled("stop_unregistered_run"));
        assert!(
            !is_registered("stop_caller_run"),
            "nothing is running for an unregistered id"
        );

        let guard = register("stop_caller_run");
        assert!(
            is_registered("stop_caller_run"),
            "a registered invocation is visible"
        );
        drop(guard);
        assert!(
            !is_registered("stop_caller_run"),
            "guard drop removes the entry"
        );

        let guard = register("stop_signal_run");
        assert!(!cancelled("stop_signal_run"));
        assert!(fire("stop_signal_run"), "the first cancel changes the stop");
        assert!(cancelled("stop_signal_run"), "fired signal stays visible");
        assert!(
            !fire("stop_signal_run"),
            "a second cancel changes nothing, but the entry stays so the signal stays visible"
        );
        assert!(cancelled("stop_signal_run"));
        drop(guard);
        assert!(
            !cancelled("stop_signal_run"),
            "guard drop removes the entry"
        );

        // A cancel of an unregistered id is not lost: the racing registration starts pre-fired, so
        // the run cannot run and deliver to a caller already answered as stopped.
        assert!(!is_registered("stop_late_register"));
        fire("stop_late_register");
        let late = register("stop_late_register");
        assert!(
            cancelled("stop_late_register"),
            "a registration racing a cancel starts pre-fired"
        );
        drop(late);
        assert!(
            !cancelled("stop_late_register"),
            "the mark is consumed by the registration it was waiting for"
        );
    }
}
