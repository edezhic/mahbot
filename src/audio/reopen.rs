//! The re-open ladder a lost audio device climbs: a first attempt soon after the loss, then one
//! every `interval`, the cadence starting over once the device is back. Both devices climb this one
//! primitive. [`crate::audio::TICK`] keeps attempts a second to five apart, though a host call
//! already running adds its own length.

use std::time::{Duration, Instant};

/// When the next re-open is due; `None` while no device is lost.
pub(crate) struct Reopen {
    first: Duration,
    interval: Duration,
    at: Option<Instant>,
}

impl Reopen {
    /// First attempt `first` after the loss, later ones `interval` after the previous.
    pub(crate) const fn new(first: Duration, interval: Duration) -> Self {
        Self {
            first,
            interval,
            at: None,
        }
    }

    pub(crate) fn note_lost(&mut self) {
        let delay = if self.at.is_some() {
            self.interval
        } else {
            self.first
        };
        self.at = Some(Instant::now() + delay);
    }

    pub(crate) fn armed(&self) -> bool {
        self.at.is_some()
    }

    /// Whether the next attempt is due.
    pub(crate) fn due(&self) -> bool {
        self.at.is_some_and(|at| Instant::now() >= at)
    }

    pub(crate) fn clear(&mut self) {
        self.at = None;
    }

    /// Test-only: a ladder whose next attempt is due right now.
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

    /// Any cadence: these assertions are about being armed and due, never the gap itself.
    fn ladder() -> Reopen {
        Reopen::new(Duration::from_secs(2), Duration::from_secs(3))
    }

    /// A loss arms the ladder without firing it, a failed attempt keeps it armed, and only a device
    /// back ends it.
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
