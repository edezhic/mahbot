//! The re-open ladder a lost audio device climbs: a first attempt soon after the loss, then one
//! every `interval` while it stays away, and the cadence starting over once the device is back.
//!
//! The microphone and the output device each own a ladder with its own delays, and both climb this
//! one primitive so the logic cannot drift. Each is driven by [`crate::audio::TICK`], and the
//! delays are chosen against it: two attempts are never less than a second apart and — with the
//! tick that fires one — never more than five. Those bounds are the wait between attempts; a host
//! call already running adds its own length to the gap, and nothing can interrupt it.

use std::time::{Duration, Instant};

/// When the next re-open is due; `None` while no device is lost.
pub(crate) struct Reopen {
    first: Duration,
    interval: Duration,
    at: Option<Instant>,
}

impl Reopen {
    /// A ladder whose first attempt comes `first` after the loss and every later one `interval`
    /// after the attempt before it.
    pub(crate) const fn new(first: Duration, interval: Duration) -> Self {
        Self {
            first,
            interval,
            at: None,
        }
    }

    /// Record a device that is gone: the first attempt is `first` away, and every later one —
    /// the attempt before it failed — `interval` after it.
    pub(crate) fn note_lost(&mut self) {
        let delay = if self.at.is_some() {
            self.interval
        } else {
            self.first
        };
        self.at = Some(Instant::now() + delay);
    }

    /// Whether a device is lost and the ladder owns re-opening it.
    pub(crate) fn armed(&self) -> bool {
        self.at.is_some()
    }

    /// Whether the next attempt is due.
    pub(crate) fn due(&self) -> bool {
        self.at.is_some_and(|at| Instant::now() >= at)
    }

    /// The device is back — or nothing is retried any more: the next loss starts the ladder over.
    pub(crate) fn clear(&mut self) {
        self.at = None;
    }

    /// Test-only: a ladder whose next attempt is due right now. Its cadence never comes into play.
    #[cfg(test)]
    pub(crate) fn due_now() -> Self {
        let mut ladder = Self::new(Duration::ZERO, Duration::ZERO);
        ladder.note_lost();
        ladder
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Any cadence: these assertions are about being armed and due, never about the gap itself.
    fn ladder() -> Reopen {
        Reopen::new(Duration::from_secs(2), Duration::from_secs(3))
    }

    /// A loss arms the ladder without firing it, and a failure that follows an attempt keeps it
    /// armed — the ladder is what retries, so only a device that came back ends it.
    #[test]
    fn a_loss_arms_the_ladder_until_a_device_is_back() {
        let mut ladder = ladder();
        assert!(!ladder.armed() && !ladder.due(), "nothing is lost at rest");

        ladder.note_lost();
        assert!(ladder.armed(), "a loss arms the ladder");
        assert!(!ladder.due(), "the first attempt is not immediate");

        ladder.note_lost();
        assert!(
            ladder.armed() && !ladder.due(),
            "a failed attempt retries later"
        );

        ladder.clear();
        assert!(
            !ladder.armed() && !ladder.due(),
            "a device that is back ends it"
        );
        ladder.note_lost();
        assert!(
            !ladder.due(),
            "the cadence starts over, not where it left off"
        );
    }
}
