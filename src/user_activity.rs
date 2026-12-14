//! Who is at the computer: one machine-wide notion of user activity.
//!
//! Active while activity is reported, absent after [`ABSENCE_THRESHOLD`] without any, and *cannot
//! tell* where the machine cannot report input — which behaves as active: never claim the user is
//! away when it cannot see them. The state is the machine's, not one account's, and it is what
//! [`crate::session::activity`] puts in front of the admin Assistant's message; nothing else is
//! kept — no history, no per-application detail. An open microphone is not activity.
//!
//! Absence comes only from the OS's continuous reading: a wake phrase reaches [`report_activity`],
//! but a point event's silence proves nothing. [`read`] reads when asked, never samples, so a
//! restart into an untouched machine reports absent at once.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::util::UnwrapPoison as _;

/// No activity this long counts as away.
const ABSENCE_THRESHOLD: Duration = Duration::from_mins(5);

/// Last report from a non-OS source — the wake phrase.
static LAST_REPORT: Mutex<Option<Instant>> = Mutex::new(None);

/// A source saw the user: called by the wake word as it recognises the phrase.
pub(crate) fn report_activity() {
    *LAST_REPORT.lock().unwrap_poison() = Some(Instant::now());
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Location {
    AtComputer,
    Away,
}

impl Location {
    /// The stored value and the line label.
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::AtComputer => "active",
            Self::Away => "absent",
        }
    }
}

/// Where the user is, and whether speaking put them there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct State {
    pub(crate) location: Location,
    pub(crate) by_voice: bool,
}

impl State {
    pub(crate) fn label(self) -> &'static str {
        if self.by_voice {
            "active, by voice"
        } else {
            self.location.as_str()
        }
    }
}

/// The state now, `None` where it cannot tell.
pub(crate) fn read() -> Option<State> {
    state(
        os_idle(),
        LAST_REPORT.lock().unwrap_poison().map(|at| at.elapsed()),
    )
}

/// The rule over OS idle time (`None` where it cannot say) and time since the last report: the
/// freshest of the two decides, absence needs the OS reading, and a report marks *by voice* only
/// where the OS already says they left.
fn state(os_idle: Option<Duration>, since_report: Option<Duration>) -> Option<State> {
    let os_idle = os_idle?;
    let freshest = since_report.map_or(os_idle, |report| os_idle.min(report));
    let location = if freshest >= ABSENCE_THRESHOLD {
        Location::Away
    } else {
        Location::AtComputer
    };
    Some(State {
        location,
        by_voice: os_idle >= ABSENCE_THRESHOLD
            && since_report.is_some_and(|report| report < ABSENCE_THRESHOLD),
    })
}

/// Whether the user is absent now; never true where it cannot tell.
pub(crate) fn is_absent() -> bool {
    read().is_some_and(|state| state.location == Location::Away)
}

// One reader per platform, only where it needs no permission.

#[cfg(target_os = "macos")]
fn os_idle() -> Option<Duration> {
    use objc2_core_graphics::{CGEventSource, CGEventSourceStateID, CGEventType};

    crate::util::with_block_in_place(|| {
        // `kCGAnyInputEventType` is the header's `(CGEventType)~0`.
        let seconds = CGEventSource::seconds_since_last_event_type(
            CGEventSourceStateID::CombinedSessionState,
            CGEventType(u32::MAX),
        );
        // A negative or non-finite answer means cannot tell (no window-server session).
        Duration::try_from_secs_f64(seconds).ok()
    })
}

#[cfg(target_os = "windows")]
fn os_idle() -> Option<Duration> {
    use windows::Win32::System::SystemInformation::GetTickCount;
    use windows::Win32::UI::Input::KeyboardAndMouse::{GetLastInputInfo, LASTINPUTINFO};

    #[expect(
        clippy::cast_possible_truncation,
        reason = "LASTINPUTINFO is two u32 fields"
    )]
    let size = std::mem::size_of::<LASTINPUTINFO>() as u32;
    let mut last = LASTINPUTINFO {
        cbSize: size,
        dwTime: 0,
    };
    // SAFETY: `last` is live, initialised and exactly the size the call is told, and only written
    // into. A FALSE answer is the session declining to say (a service session, a desktop it cannot
    // see): `None`, not zero.
    if !unsafe { GetLastInputInfo(&raw mut last) }.as_bool() {
        return None;
    }
    // SAFETY: takes no arguments, reads nothing and always succeeds.
    let now = unsafe { GetTickCount() };
    // Both are 32-bit tick counts, so the difference wraps the same way: a difference past `now` is
    // `dwTime` ahead of this clock (not necessarily incremental) or a last input just before the
    // ~49.7-day wrap, where the real idle is seconds — both read as input just now.
    let delta = now.wrapping_sub(last.dwTime);
    Some(Duration::from_millis(u64::from(if delta > now {
        0
    } else {
        delta
    })))
}

/// The X screen-saver's idle time, over a short-lived X11 connection.
#[cfg(target_os = "linux")]
fn os_idle() -> Option<Duration> {
    use x11rb::connection::Connection as _;
    use x11rb::protocol::screensaver::ConnectionExt as _;

    // Only an X11 session's input reaches a server this can ask; Wayland's is its compositor's.
    if crate::util::display_server::wayland() {
        return None;
    }
    crate::util::with_block_in_place(|| {
        let (connection, screen) = x11rb::connect(None).ok()?;
        let root = connection.setup().roots.get(screen)?.root;
        let reply = connection.screensaver_query_info(root).ok()?.reply().ok()?;
        Some(Duration::from_millis(u64::from(reply.ms_since_user_input)))
    })
}

/// No reader here: *cannot tell*.
#[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
fn os_idle() -> Option<Duration> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reading inside the threshold, and one past it.
    const RECENT: Duration = ABSENCE_THRESHOLD.saturating_sub(Duration::from_secs(1));
    const STALE: Duration = ABSENCE_THRESHOLD.saturating_add(Duration::from_mins(1));

    #[test]
    fn a_machine_that_cannot_tell_is_never_absent() {
        for report in [None, Some(RECENT), Some(STALE)] {
            assert_eq!(state(None, report), None);
        }
    }

    #[test]
    fn speaking_aloud_marks_the_change() {
        let spoken = state(Some(STALE), Some(RECENT));
        assert_eq!(spoken.map(|s| s.location), Some(Location::AtComputer));
        assert!(spoken.is_some_and(|s| s.by_voice));

        let typed = state(Some(RECENT), Some(RECENT));
        assert_eq!(typed.map(|s| s.location), Some(Location::AtComputer));
        assert!(typed.is_some_and(|s| !s.by_voice));

        assert_eq!(
            state(Some(STALE), None),
            Some(State {
                location: Location::Away,
                by_voice: false,
            })
        );
    }
}
