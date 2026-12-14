//! How long an inspection read may take before the command that started it ends.
//!
//! A read-only client opens the store itself or asks the instance over the debug channel; either
//! can fail to return and hold the command and the store file, so the command carries its own
//! limit.
//!
//! The limit is the COMMAND's, not one statement's: a spent budget fails that read and every later
//! one, except `mahbot jobs status --wait`, which restarts it per poll. Zero is an immediate
//! failure, never an unbounded read — the engine's "zero means no limit" governs the engine's
//! limit, which this one never sees.
//!
//! Two mechanisms, the second because the first cannot always run:
//! - [`Read::check`] is the cooperative half: a read asks the budget before each step, before each
//!   statement of a walk, and once over, so a read past the limit fails though it returned.
//! - [`Watchdog`] ends the process past the limit, covering a read that never returns to its check;
//!   its grace ([`WATCHDOG_GRACE_SECS`]) keeps the reporting for a read that returns inside it.
//!   [`Read::arm`] arms it once per route.
//!
//! The engine's per-statement guard ([`crate::db::store::statement_limit`]) is separate; a limit
//! raised above it lets the guard answer first, unchanged.

use std::sync::mpsc::{RecvTimeoutError, Sender, channel};
use std::time::{Duration, Instant};

use anyhow::anyhow;

/// Env override for the limit, in seconds ([`crate::util::env_duration_secs`]), read per call so a
/// shortened limit is deterministic.
pub(crate) const ENV: &str = "MAHBOT_DEBUG_READ_LIMIT_SECS";

/// The sub-second budget tests that shrink the limit run under: cheap, and long enough for a failed
/// channel attempt and its 50 ms retry.
#[cfg(test)]
pub(crate) const TEST_LIMIT_MS: u64 = 250;

// The limit and grace a test holds for itself, on its own thread: the environment is
// process-global, so an env knob would shrink every other test's read. A read starts on the calling
// thread, where the budget starts too.
#[cfg(test)]
thread_local! {
    static HELD: std::cell::Cell<Held> = const { std::cell::Cell::new(NOT_HELD) };
}

#[cfg(test)]
#[derive(Clone, Copy)]
struct Held {
    limit: Option<Duration>,
    grace: Option<Duration>,
}

#[cfg(test)]
const NOT_HELD: Held = Held {
    limit: None,
    grace: None,
};

/// Hold `ms` milliseconds as the limit (and, with [`Self::with_grace`], the watchdog's grace) for
/// as long as this guard lives.
#[cfg(test)]
pub(crate) struct HeldLimit {
    /// [`HELD`] before this guard, restored on drop so a nested guard keeps the outer limit.
    previous: Held,
}

#[cfg(test)]
impl HeldLimit {
    #[must_use]
    pub(crate) fn ms(ms: u64) -> Self {
        let previous = HELD.with(|cell| {
            let previous = cell.get();
            cell.set(Held {
                limit: Some(Duration::from_millis(ms)),
                ..previous
            });
            previous
        });
        Self { previous }
    }

    #[must_use]
    pub(crate) fn with_grace(self, ms: u64) -> Self {
        HELD.with(|cell| {
            let mut held = cell.get();
            held.grace = Some(Duration::from_millis(ms));
            cell.set(held);
        });
        self
    }
}

#[cfg(test)]
impl Drop for HeldLimit {
    fn drop(&mut self) {
        HELD.with(|cell| cell.set(self.previous));
    }
}

/// Default limit: far past an ordinary read of the largest store the product keeps (a whole-schema
/// dump of an 814 MB store took ~1.4 s), and below the engine's per-statement limit
/// ([`crate::db::store::statement_limit`]) so a slow read ends on THIS limit's wording.
const DEFAULT_SECS: u64 = 60;

/// Upper bound on the override: a day is past any read worth waiting for, and `Instant + Duration`
/// panics on overflow.
const MAX_SECS: u64 = 86_400;

/// How far past the limit the watchdog waits before ending the process: small, because a yielding
/// read notices the spent budget itself, and firing near the limit ends the command near what it
/// promised.
pub(crate) const WATCHDOG_GRACE_SECS: u64 = 1;

fn watchdog_grace() -> Duration {
    #[cfg(test)]
    if let Some(held) = HELD.with(std::cell::Cell::get).grace {
        return held;
    }
    Duration::from_secs(WATCHDOG_GRACE_SECS)
}

/// What the watchdog's exit leaves: stderr and status are its only surface (no log — an instance
/// holds the stores); `1` is the command's failure status.
pub(crate) const WATCHDOG_EXIT_CODE: i32 = 1;

fn limit() -> Duration {
    #[cfg(test)]
    if let Some(held) = HELD.with(std::cell::Cell::get).limit {
        return held.min(Duration::from_secs(MAX_SECS));
    }
    crate::util::env_duration_secs(ENV, DEFAULT_SECS).min(Duration::from_secs(MAX_SECS))
}

/// What a read the limit ended says: the target, the limit, and what the read was left in — one
/// wording for all three endings (cut mid-flight, back past the limit, never attempted). The
/// channel route adds that the instance holds the store, untouched.
#[must_use]
fn limit_message(target: &str, limit: Duration, over_channel: bool) -> String {
    let state = if over_channel {
        "the instance holds the store and its file was left untouched; raise the limit for a \
         slower read, or re-run once the instance is idle"
    } else {
        "raise the limit for a slower read"
    };
    format!(
        "'{target}' was not read within the {}s read limit ({ENV}) — {state}",
        limit.as_secs()
    )
}

pub(crate) struct Budget {
    limit: Duration,
    deadline: Instant,
    /// [`Self::deadline`] plus the watchdog's grace: when a read that will not yield is cut by the
    /// process ending.
    cutoff: Instant,
}

impl Budget {
    #[must_use]
    pub(crate) fn start() -> Self {
        let limit = limit();
        let deadline = Instant::now() + limit;
        Self {
            limit,
            deadline,
            cutoff: deadline + watchdog_grace(),
        }
    }

    fn remaining(&self) -> Duration {
        self.deadline.saturating_duration_since(Instant::now())
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Read<'a> {
    target: &'a str,
    budget: &'a Budget,
    over_channel: bool,
}

impl<'a> Read<'a> {
    #[must_use]
    pub(crate) fn direct(target: &'a str, budget: &'a Budget) -> Self {
        Self {
            target,
            budget,
            over_channel: false,
        }
    }

    /// A read the instance answers over the debug channel; the failure names the target and adds
    /// that an instance holds the store.
    #[must_use]
    pub(crate) fn over_channel(target: &'a str, budget: &'a Budget) -> Self {
        Self {
            target,
            budget,
            over_channel: true,
        }
    }

    pub(crate) fn remaining(&self) -> Duration {
        self.budget.remaining()
    }

    #[must_use]
    pub(crate) fn timeout(&self) -> anyhow::Error {
        anyhow!(self.message())
    }

    fn message(&self) -> String {
        limit_message(self.target, self.budget.limit, self.over_channel)
    }

    /// Fail at once if the budget is spent — the cooperative half, asked before each step, before
    /// each statement of a walk, and once the read is over, where it makes a read past the limit a
    /// failure though it returned.
    pub(crate) fn check(&self) -> anyhow::Result<()> {
        if self.remaining().is_zero() {
            return Err(self.timeout());
        }
        Ok(())
    }

    /// [`Self::check`] plus the watchdog, for a read that must end even if it never yields; the
    /// check comes first so a spent budget is reported rather than armed past its cutoff.
    pub(crate) fn arm(&self) -> anyhow::Result<Watchdog> {
        self.check()?;
        Ok(Watchdog::arm(self.budget.cutoff, self.message()))
    }
}

/// Ends the process if the read it guards is still running at its budget's cutoff — the half of the
/// limit that does not depend on the read yielding.
///
/// Dropping it disarms it, so bind it to a named variable that outlives the read: `let _watchdog =
/// read.arm()?;`. Routes drop it before writing the answer, so the process ends only while a read
/// is still running. A test binary never ends itself ([`enable_process_exit`]).
#[must_use]
pub(crate) struct Watchdog {
    /// Keeps the channel alive: the guard thread ends the process if the cutoff arrives before this
    /// drops. `None` when nothing is armed (a test binary).
    _armed: Option<Sender<()>>,
}

#[cfg(test)]
static PROCESS_EXIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Let this process end itself when the read limit is spent: "the process is gone" is observable
/// across processes, and a firing watchdog would end the whole test run.
#[cfg(test)]
pub(crate) fn enable_process_exit() {
    PROCESS_EXIT.store(true, std::sync::atomic::Ordering::Relaxed);
}

impl Watchdog {
    fn arm(cutoff: Instant, message: String) -> Self {
        #[cfg(test)]
        if !PROCESS_EXIT.load(std::sync::atomic::Ordering::Relaxed) {
            return Self { _armed: None };
        }
        let (tx, rx) = channel::<()>();
        std::thread::spawn(move || {
            if rx.recv_timeout(cutoff.saturating_duration_since(Instant::now()))
                == Err(RecvTimeoutError::Timeout)
            {
                crate::util::print_stderr(&format!("Error: {message}"));
                std::process::exit(WATCHDOG_EXIT_CODE);
            }
        });
        Self { _armed: Some(tx) }
    }
}
