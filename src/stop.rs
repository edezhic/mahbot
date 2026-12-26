//! The stop signals of a run and the one place they are fired: the per-run cancel and the
//! workspace pause are one [`Stop`]; drain and shutdown are process facts read from
//! [`crate::shutdown`], never duplicated.
//!
//! The invariant: the reason is a *function* of the signals, never stored beside them, so the
//! classifier, the failure reason and the cut-short gate cannot disagree about one run.

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use tokio_util::sync::CancellationToken;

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

    /// Whether the cancel token fired because the process force-cancelled the run (the drain cap
    /// or a forced shutdown) rather than by a deliberate per-run cancel. A deliberate per-run
    /// cancel stays non-forced even during a process force-cancel; without a recorded cause the
    /// process fact decides.
    #[must_use]
    pub(crate) fn forced_cut(&self) -> bool {
        match self.cancel_cause.load(Ordering::SeqCst) {
            CANCEL_FORCED => true,
            CANCEL_DELIBERATE => false,
            _ => crate::shutdown::forced(),
        }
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
}
