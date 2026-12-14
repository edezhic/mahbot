//! The platform's exemption from the way it slows a process whose window is not visible.
//!
//! The service dispatches every 100 ms for its whole life, and both platforms throttle exactly that
//! once the windows are hidden: macOS naps the application and coalesces its timers, Windows drops
//! the QoS of an occluded owner. Both document a per-process exemption, which is all this module
//! asks for. Desktop Linux has none.
//!
//! Deliberately not asked for: scheduling privilege, a real-time class, a machine-wide change, or
//! keeping the display or the machine awake — the macOS option set leaves the sleep-disabling bit
//! out.
//!
//! Accepted trade-off without an escape hatch: full cadence while the window is hidden costs power
//! and heat. Nothing here is fatal; the start-up line (`main.rs`) reports accepted, refused or
//! unsupported.

#[cfg(target_os = "macos")]
use objc2_foundation::{NSActivityOptions, NSProcessInfo, ns_string};

/// What the platform answered.
#[derive(Clone, Copy, Debug)]
pub enum Reply {
    Accepted,
    Refused,
    /// This platform or build does not have what was asked for — never reported as a refusal.
    Unsupported,
}

impl std::fmt::Display for Reply {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Accepted => "accepted",
            Self::Refused => "refused",
            Self::Unsupported => "not supported",
        })
    }
}

/// The one request a start-up makes, and what came back.
#[derive(Clone, Copy, Debug)]
pub struct Report {
    pub request: &'static str,
    pub reply: Reply,
}

/// The activity macOS is asked for: `UserInitiatedAllowingIdleSystemSleep` is the arm App Nap's
/// guide names for work that must not be deferred and whose mask leaves the sleep-disabling bit
/// out; `LatencyCritical` is the only process-wide lever against timer coalescing. Holding it for
/// the service's life is deliberate: nothing narrower turns the treatment off completely.
#[cfg(target_os = "macos")]
const OPTIONS: NSActivityOptions = NSActivityOptions::UserInitiatedAllowingIdleSystemSleep
    .union(NSActivityOptions::LatencyCritical);

// The one slip that would pass every check while keeping the machine awake for good is an option
// family that also disables idle sleep, so the mask is pinned at compile time.
#[cfg(target_os = "macos")]
const _: () = {
    assert!(
        OPTIONS.contains(NSActivityOptions::LatencyCritical),
        "the activity must carry what turns timer coalescing off"
    );
    assert!(
        !OPTIONS.contains(NSActivityOptions::IdleSystemSleepDisabled),
        "the machine must still be allowed to sleep"
    );
    assert!(
        !OPTIONS.contains(NSActivityOptions::IdleDisplaySleepDisabled),
        "the display must still be allowed to sleep"
    );
};

/// Ask macOS not to nap this application and not to coalesce its timers. Holding the returned
/// object *is* the exemption: the platform ends it on deallocation, so the token is leaked for the
/// life of the process. A refusal cannot be observed here; the effect is read from the platform's
/// records. The termination bits riding inside every `UserInitiated`-family mask are inert here:
/// sudden and automatic termination are Info.plist opt-ins and this is a bare binary with no
/// bundle.
#[cfg(target_os = "macos")]
#[must_use]
pub fn exempt_from_slowdown() -> Option<Report> {
    const REQUEST: &str = "NSProcessInfo beginActivityWithOptions:NSActivityUserInitiated\
                           AllowingIdleSystemSleep|NSActivityLatencyCritical";

    let token = NSProcessInfo::processInfo()
        .beginActivityWithOptions_reason(OPTIONS, ns_string!("MahBot dispatches work"));
    std::mem::forget(token);
    Some(Report {
        request: REQUEST,
        reply: Reply::Accepted,
    })
}

/// Ask Windows for High Quality of Service, with both throttling mechanisms off.
///
/// Both mechanisms go into one call: `ControlMask` declares what the process controls and
/// `StateMask` what is on, so a second call would leave it controlling only what it names. A
/// Windows 10 build rejects the whole request over the timer-resolution flag it does not know, so
/// the execution-speed mechanism is asked for alone and that narrower request reported; nothing of
/// the treatment is left in force, since that flag turns off a Windows 11 behaviour such a build
/// does not have.
#[cfg(windows)]
#[must_use]
pub fn exempt_from_slowdown() -> Option<Report> {
    use std::mem::size_of;

    use windows_sys::Win32::Foundation::{ERROR_INVALID_PARAMETER, GetLastError};
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        PROCESS_POWER_THROTTLING_EXECUTION_SPEED, PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION,
        PROCESS_POWER_THROTTLING_STATE, ProcessPowerThrottling, SetProcessInformation,
    };

    const REQUEST_BOTH: &str = "SetProcessInformation(ProcessPowerThrottling, ControlMask=\
                                EXECUTION_SPEED|IGNORE_TIMER_RESOLUTION, StateMask=0)";
    const REQUEST_SPEED_ONLY: &str = "SetProcessInformation(ProcessPowerThrottling, \
                                      ControlMask=EXECUTION_SPEED, StateMask=0)";

    fn ask(control: u32) -> Result<(), u32> {
        let state = PROCESS_POWER_THROTTLING_STATE {
            Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: control,
            StateMask: 0,
        };
        // The call is handed the structure's own size; `allow`, not `expect`, since the cast cannot
        // truncate on a 32-bit target.
        #[allow(clippy::cast_possible_truncation)]
        let size = size_of::<PROCESS_POWER_THROTTLING_STATE>() as u32;
        // SAFETY: `state` outlives the call and is handed over with its own size;
        // `GetCurrentProcess` is this process's pseudo-handle.
        let ok = unsafe {
            SetProcessInformation(
                GetCurrentProcess(),
                ProcessPowerThrottling,
                std::ptr::from_ref(&state).cast(),
                size,
            )
        };
        if ok != 0 {
            Ok(())
        } else {
            // SAFETY: `GetLastError` observes the calling thread's last error, the failed call's.
            Err(unsafe { GetLastError() })
        }
    }

    let (request, error) =
        match ask(PROCESS_POWER_THROTTLING_EXECUTION_SPEED
            | PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION)
        {
            Ok(()) => {
                return Some(Report {
                    request: REQUEST_BOTH,
                    reply: Reply::Accepted,
                });
            }
            Err(ERROR_INVALID_PARAMETER) => match ask(PROCESS_POWER_THROTTLING_EXECUTION_SPEED) {
                Ok(()) => {
                    return Some(Report {
                        request: REQUEST_SPEED_ONLY,
                        reply: Reply::Accepted,
                    });
                }
                Err(error) => (REQUEST_SPEED_ONLY, error),
            },
            Err(error) => (REQUEST_BOTH, error),
        };

    Some(Report {
        request,
        // Even the mechanism every build has was refused: the class or function is absent here.
        reply: if error == ERROR_INVALID_PARAMETER {
            Reply::Unsupported
        } else {
            Reply::Refused
        },
    })
}

#[cfg(not(any(target_os = "macos", windows)))]
#[must_use]
pub fn exempt_from_slowdown() -> Option<Report> {
    None
}
