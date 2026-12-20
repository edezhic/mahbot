//! macOS [`Backend`] for the Computer tool: AX accessibility (observe/act), CGEvent raw input,
//! ScreenCaptureKit capture. Non-`Send` platform objects live and die inside the blocking closure
//! of the call that uses them ([`with_platform`]), never in struct state.
//!
//! An Objective-C exception is not a Rust panic and an uncaught one ends the process, so every
//! async entry runs behind [`with_platform`]: blocking body off the async worker,
//! [`catching_foreign`], an autorelease pool (tokio workers have none). AX C functions are not
//! messages, so the call boundary is the widest catch point.
//!
//! Every API creates input for a locked screen and reports it delivered, so the session state is
//! read first ([`desktop_unavailable_blocking`]). One AX exchange is bounded by the process-wide
//! messaging timeout ([`install_messaging_timeout`], [`core::EXCHANGE_DEADLINE`]), the call as a
//! whole by one [`core::Budget`], re-checked between exchanges because the walk runs in a blocking
//! frame no timer can interrupt. macOS 14 is the floor and the ScreenCaptureKit still API is
//! exactly that old, so [`sck_available`] guards every use.
//!
//! Answers are checked before use: AX arrays are filtered to the member type they are read as, AX
//! strings are cut at the product's cap before a character is copied, and every frame copy is
//! charged to the call's budget. A window target carries the identity this backend gave it — a
//! retained AX window element ([`HELD_WINDOWS`]) — so a stored id resolves to that very window, and
//! a closed one fails as `surface-gone`; an app target is the application's own focused window.
//! Stills are matched to ScreenCaptureKit's list by owning process and frame (`find_sc_window`),
//! never by title, and a minimized window is refused wherever its frame would be reported or used.
//! Order comes from the compositor's list and what lies under a point from the system's hit test
//! ([`window_at_point`]), not from comparing frames; a window on a Space no display shows is
//! refused ([`off_active_desktop`], [`core::other_desktop`]). Input pinned to a window is raised
//! and verified to be the window the server would deliver to ([`ensure_window_receives`]); one
//! that cannot be brought forward fails with nothing sent.
//!
//! A bare binary has no privacy identity: macOS attributes every grant to the RESPONSIBLE PROCESS —
//! here the terminal the daemon was started from, which a detached daemon keeps. The owner grants
//! Accessibility, input sending and Screen Recording to it once, and the grants survive rebuilds
//! and self-updates.
//!
//! An AX request addressed to mahbot's own window is answered inside this process, on its main
//! thread; from a worker thread raising it or acting on an element traps the process with SIGTRAP
//! and writing a value waits forever, so such exchanges run on the main queue under a bounded wait
//! ([`on_ax_thread`]).

#![cfg(target_os = "macos")]
// Casts and pointer borrows are inherent to the C ABI/geometry types.
#![allow(
    clippy::borrow_as_ptr,
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::ptr_as_ptr,
    clippy::ref_as_ptr,
    clippy::semicolon_if_nothing_returned
)]

use super::core::{
    self, AppInfo, AppListing, Backend, Capture, CaptureBudget, ElementAct, FocusedElement, Impact,
    Locator, Modifier, MouseButton, Observation, RawInput, ScrollDirection, SurfaceGeometry,
    TargetSpec, Truncation, UiNode, UnreadWindows, WindowInfo, WindowKey, WindowListing, WindowOp,
};
use crate::util::{UnwrapPoison, with_block_in_place};
use anyhow::anyhow;
use block2::RcBlock;
use dispatch2::{DispatchRetained, DispatchSemaphore, DispatchTime};
use objc2::AnyThread;
use objc2::rc::Retained;
use objc2_app_kit::{
    NSApplicationActivationOptions, NSApplicationActivationPolicy, NSPasteboard,
    NSPasteboardTypeString, NSRunningApplication, NSWorkspace, NSWorkspaceOpenConfiguration,
};
use objc2_application_services::{
    self, AXError, AXIsProcessTrusted, AXIsProcessTrustedWithOptions, AXUIElement, AXValue,
    AXValueType, kAXTrustedCheckOptionPrompt,
};
use objc2_core_foundation::{
    CFArray, CFBoolean, CFDictionary, CFNumber, CFRange, CFRetained, CFString, CFType, CFURL,
    CGPoint, CGRect, CGSize, ConcreteType, Type,
};
use objc2_core_graphics::{
    CGBitmapContextCreate, CGBitmapContextGetData, CGColorSpace, CGContext, CGDirectDisplayID,
    CGDisplayBounds, CGError, CGEvent, CGEventField, CGEventFlags, CGEventSource,
    CGEventSourceStateID, CGEventTapLocation, CGEventType, CGGetActiveDisplayList, CGImage,
    CGImageAlphaInfo, CGImageByteOrderInfo, CGMouseButton, CGPreflightPostEventAccess,
    CGPreflightScreenCaptureAccess, CGRectMakeWithDictionaryRepresentation,
    CGRequestPostEventAccess, CGRequestScreenCaptureAccess, CGScrollEventUnit,
    CGWindowListCopyWindowInfo, CGWindowListOption, kCGNullWindowID, kCGWindowBounds,
    kCGWindowLayer, kCGWindowNumber, kCGWindowOwnerPID,
};
use objc2_foundation::{NSArray, NSError, NSString, NSURL};
use objc2_screen_capture_kit::{
    SCContentFilter, SCScreenshotManager, SCShareableContent, SCStreamConfiguration,
    SCStreamErrorCode, SCWindow,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, Once};
use std::time::Duration;

pub(crate) static MACOS_BACKEND: MacOsBackend = MacOsBackend;

pub(crate) struct MacOsBackend;

/// Set the AX messaging timeout once per process on the system-wide element.
fn install_messaging_timeout() {
    static INSTALLED: Once = Once::new();
    INSTALLED.call_once(|| {
        // SAFETY: both calls only configure our own accessibility client.
        let err = unsafe {
            AXUIElement::new_system_wide()
                .set_messaging_timeout(core::EXCHANGE_DEADLINE.as_secs_f32())
        };
        if err != AXError::Success {
            tracing::warn!(
                limit_secs = core::EXCHANGE_DEADLINE.as_secs(),
                "computer use: could not set the AX messaging timeout ({err:?}) — an \
                 exchange that never answers is then unbounded"
            );
        }
    });
}

/// Run a body behind Objective-C's exception handler; Rust panics pass through.
fn catching_foreign<T>(
    what: &str,
    f: impl FnOnce() -> Result<T, anyhow::Error>,
) -> Result<T, anyhow::Error> {
    objc2::exception::catch(std::panic::AssertUnwindSafe(f))
        .map_err(|exc| {
            let detail = exc
                .as_ref()
                .map_or_else(|| "an unnamed exception".to_string(), ToString::to_string);
            core::framework_failed(what, format!("the system raised an exception: {detail}"))
        })
        .and_then(std::convert::identity)
}

/// Both guards in the order that works: a foreign exception reaching the panic guard aborts.
fn contained<T>(
    what: &str,
    body: impl FnOnce() -> Result<T, anyhow::Error>,
) -> Result<T, anyhow::Error> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        catching_foreign(what, body)
    }))
    .unwrap_or_else(|payload| {
        Err(anyhow!(
            "{what} panicked: {}",
            crate::util::panic_message(payload.as_ref())
        ))
    })
}

fn with_platform<T>(
    what: &str,
    f: impl FnOnce() -> Result<T, anyhow::Error>,
) -> Result<T, anyhow::Error> {
    with_block_in_place(|| {
        objc2::rc::autoreleasepool(|_pool| {
            catching_foreign(what, || {
                install_messaging_timeout();
                f()
            })
        })
    })
}

// objc2 ships no kAX* constants; `from_static_str` reuses the buffer, so the retain is cheap.

const AX_ROLE: &str = "AXRole";
const AX_TITLE: &str = "AXTitle";
const AX_VALUE: &str = "AXValue";
const AX_SUBROLE: &str = "AXSubrole";
const AX_POSITION: &str = "AXPosition";
const AX_SIZE: &str = "AXSize";
const AX_CHILDREN: &str = "AXChildren";
const AX_WINDOWS: &str = "AXWindows";
const AX_WINDOW: &str = "AXWindow";
const AX_FOCUSED_WINDOW: &str = "AXFocusedWindow";
const AX_FOCUSED: &str = "AXFocused";
/// The application's focused element — never the system-wide one.
const AX_FOCUSED_ELEMENT: &str = "AXFocusedUIElement";
const AX_PRESS: &str = "AXPress";
const AX_OPEN: &str = "AXOpen";
const AX_URL: &str = "AXURL";
const AX_RAISE: &str = "AXRaise";
const AX_MINIMIZED: &str = "AXMinimized";
const AX_FULL_SCREEN: &str = "AXFullScreen";
const AX_ZOOM_BUTTON: &str = "AXZoomButton";
const AX_CLOSE_BUTTON: &str = "AXCloseButton";
const AX_SHOW_MENU: &str = "AXShowMenu";
const AX_MENU_BAR: &str = "AXMenuBar";
const AX_MENU: &str = "AXMenu";

#[inline]
fn axc(s: &'static str) -> CFRetained<CFString> {
    CFString::from_static_str(s)
}

// Each grant is probed cheaply and requested at most once per process.

#[derive(Clone, Copy)]
enum Grant {
    Accessibility,
    Input,
    ScreenRecording,
}

impl Grant {
    /// What the grant enables, as the error and the log name it.
    fn what(self) -> &'static str {
        match self {
            Self::Accessibility => "Accessibility",
            Self::Input => "permission to send input (clicks, typing and key chords)",
            Self::ScreenRecording => "Screen Recording",
        }
    }

    /// The privacy pane the owner grants it in.
    fn pane(self) -> &'static str {
        match self {
            // macOS files synthesized input under the same grant that lets an app control others.
            Self::Accessibility | Self::Input => "Accessibility",
            Self::ScreenRecording => "Screen Recording",
        }
    }

    /// Cheap, prompt-free check of this process's own grant.
    fn held(self) -> bool {
        // SAFETY: each call only reads this process's own privacy state.
        unsafe {
            match self {
                Self::Accessibility => AXIsProcessTrusted(),
                Self::Input => CGPreflightPostEventAccess(),
                Self::ScreenRecording => CGPreflightScreenCaptureAccess(),
            }
        }
    }

    fn asked(self) -> &'static AtomicBool {
        match self {
            Self::Accessibility => &ACCESSIBILITY_ASKED,
            Self::Input => &INPUT_ASKED,
            Self::ScreenRecording => &SCREEN_RECORDING_ASKED,
        }
    }

    /// Ask the system to show its grant dialog, attributed to the responsible process (the
    /// terminal).
    fn request(self) {
        let (done, wait) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            // Outside the caller's firewall the answer is read by the caller's re-probe.
            if let Err(e) = contained("ask for the grant", || {
                self.prompt();
                Ok(())
            }) {
                tracing::warn!("computer use: {e:#}");
            }
            let _ = done.send(());
        });
        let _ = wait.recv_timeout(PROMPT_WAIT);
    }

    fn prompt(self) {
        // SAFETY: each call only asks the system to prompt; nothing is granted behind the owner's
        // back.
        unsafe {
            match self {
                Self::Accessibility => {
                    // `kAXTrustedCheckOptionPrompt: true` makes the call show the dialog, not just
                    // answer.
                    let options = CFDictionary::<CFString, CFBoolean>::from_slices(
                        &[kAXTrustedCheckOptionPrompt],
                        &[CFBoolean::new(true)],
                    );
                    let _ = AXIsProcessTrustedWithOptions(Some(options.as_opaque()));
                }
                Self::Input => {
                    let _ = CGRequestPostEventAccess();
                }
                Self::ScreenRecording => {
                    let _ = CGRequestScreenCaptureAccess();
                }
            }
        }
    }
}

/// How long an unanswered grant dialog may hold the action before the grant is reported missing.
const PROMPT_WAIT: Duration = Duration::from_secs(20);

/// Set once this process has asked, so the owner answers each dialog once, not once per retry.
static ACCESSIBILITY_ASKED: AtomicBool = AtomicBool::new(false);
static INPUT_ASKED: AtomicBool = AtomicBool::new(false);
static SCREEN_RECORDING_ASKED: AtomicBool = AtomicBool::new(false);

/// Require `grant`, prompting once; the error is the actionable diagnosis, never a silent fallback.
fn ensure(grant: Grant) -> anyhow::Result<()> {
    if grant.held() {
        return Ok(());
    }
    if !grant.asked().swap(true, Ordering::Relaxed) {
        // The log carries the error's facts, the Screen Recording restart included.
        tracing::warn!(
            "computer use: asking the system to prompt — {}",
            permission_error(grant)
        );
        grant.request();
    }
    if grant.held() {
        return Ok(());
    }
    Err(permission_error(grant))
}

/// The actionable diagnosis for a missing grant: what is unavailable and where to grant it.
fn permission_error(grant: Grant) -> anyhow::Error {
    let app = responsible_app();
    let consequence = match grant {
        Grant::Accessibility => {
            "Nothing was observed or acted on. The grant covers every process started from that \
             terminal, this daemon's own shell commands included."
        }
        Grant::Input => {
            "Clicks, typing and key chords stay unavailable; reading the accessibility tree does \
             not need this grant."
        }
        Grant::ScreenRecording => {
            "Restart mahbot before it applies — macOS gives this grant only to a newly started \
             process. Stills stay unavailable meanwhile; observe and act keep working. macOS asks \
             for this grant again periodically by design — grant it again the same way. Every \
             process started from that terminal shares it."
        }
    };
    core::permission_denied(format!(
        "{} is not granted to {app}. macOS attributes privacy grants to the terminal this \
         daemon was started from, not to the binary itself — open System Settings → Privacy & \
         Security → {} and enable {app}. {consequence}",
        grant.what(),
        grant.pane(),
    ))
}

/// The terminal macOS holds this daemon's grants against; the inherited `__CFBundleIdentifier` /
/// `TERM_PROGRAM` still names it once the daemon detaches.
fn responsible_app() -> String {
    let non_empty = |key: &str| {
        std::env::var(key)
            .ok()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
    };
    if let Some(bundle_id) = non_empty("__CFBundleIdentifier") {
        // The running application's localized name is what System Settings shows.
        let resolved = objc2::rc::autoreleasepool(|_pool| {
            let id = NSString::from_str(&bundle_id);
            catching_foreign("resolve the responsible application", || {
                Ok(
                    NSRunningApplication::runningApplicationsWithBundleIdentifier(&id)
                        .iter()
                        .find_map(|app| {
                            app.localizedName()
                                .map(|name| name.to_string())
                                .filter(|name| !name.is_empty())
                        }),
                )
            })
        })
        .inspect_err(|e| tracing::warn!("computer use: {e:#}"))
        .ok()
        .flatten();
        return resolved.unwrap_or(bundle_id);
    }
    non_empty("TERM_PROGRAM").unwrap_or_else(|| "the terminal you started mahbot from".to_string())
}

/// ScreenCaptureKit stills need macOS 14; below it no SCK symbol is touched.
fn sck_available() -> bool {
    objc2::available!(macos = 14.0, ..)
}

fn screen_capture_needs_14() -> anyhow::Error {
    core::taxonomy_error(
        core::ERR_UNSUPPORTED,
        "screen capture needs macOS 14 or newer; observing and acting through the accessibility \
         tree keep working",
    )
}

// The thread decision is taken where the target process becomes known, never from NSWorkspace.
// Target-addressed exchanges raise [`NeedsAxThread`] from [`resolve_window`], and [`with_target`]
// turns it into a main-queue re-run.

const SELF_AX_WAIT: Duration = Duration::from_secs(5);

/// Marker: the exchange resolved to mahbot itself off the main thread. Never reaches the caller.
#[derive(Debug)]
struct NeedsAxThread;

impl std::fmt::Display for NeedsAxThread {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("mahbot's own window is answered on the main thread")
    }
}

impl std::error::Error for NeedsAxThread {}

/// Whether `err` is the main-thread marker (robust to a `.context()` layer).
fn is_ax_thread(err: &anyhow::Error) -> bool {
    err.downcast_ref::<NeedsAxThread>().is_some()
}

/// Raise [`NeedsAxThread`] for our own process off the main thread; `pid` must be a local getter.
fn ensure_ax_thread(pid: u32) -> Result<(), anyhow::Error> {
    if pid == std::process::id() && objc2::MainThreadMarker::new().is_none() {
        return Err(anyhow::Error::new(NeedsAxThread));
    }
    Ok(())
}

/// The wait for our own main thread ran out: applied-but-unconfirmed, or `degraded` for a read.
#[derive(Debug)]
struct AxBusy(u64);

impl std::fmt::Display for AxBusy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "mahbot's own window did not answer within {}s — its main thread is busy, so the call \
             gave up instead of hanging",
            self.0
        )
    }
}

impl std::error::Error for AxBusy {}

/// A read's rendering of [`AxBusy`]: the retryable failure (an action reports the middle outcome).
fn degraded_read(e: anyhow::Error) -> anyhow::Error {
    match e.downcast_ref::<AxBusy>() {
        Some(busy) => core::taxonomy_error(core::ERR_DEGRADED, format!("{busy}; retry the read")),
        None => e,
    }
}

/// Run one exchange on the main thread when `pid` is mahbot; a busy main thread is [`AxBusy`].
fn on_ax_thread<T: Send + 'static>(
    pid: u32,
    f: impl FnOnce() -> Result<T, anyhow::Error> + Send + 'static,
) -> Result<T, anyhow::Error> {
    if pid != std::process::id() || objc2::MainThreadMarker::new().is_some() {
        return f();
    }
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    dispatch2::DispatchQueue::main().exec_async(move || {
        let result = contained("access to mahbot's own window", f);
        let _ = tx.send(result);
    });
    match rx.recv_timeout(SELF_AX_WAIT) {
        Ok(result) => result,
        Err(_) => Err(anyhow::Error::new(AxBusy(SELF_AX_WAIT.as_secs()))),
    }
}

/// Run an exchange aimed at `target`, on the main thread when it resolves to mahbot itself.
fn with_target<T: Send + 'static>(
    target: &TargetSpec,
    f: impl Fn(&TargetSpec) -> Result<T, anyhow::Error> + Send + 'static,
) -> Result<T, anyhow::Error> {
    match f(target) {
        Err(e) if is_ax_thread(&e) => {
            let owned = target.clone();
            on_ax_thread(std::process::id(), move || f(&owned))
        }
        other => other,
    }
}

fn attribute_value(el: &AXUIElement, attr: &CFString) -> Result<CFRetained<CFType>, AXError> {
    let mut value: *const CFType = std::ptr::null();
    // SAFETY: `value` points to valid storage the binding fills on success.
    let err = unsafe {
        el.copy_attribute_value(
            attr,
            std::ptr::NonNull::new(&mut value as *mut *const CFType).unwrap(),
        )
    };
    if err != AXError::Success {
        return Err(err);
    }
    // SAFETY: AXUIElementCopyAttributeValue returns a +1 retained pointer; null means no value.
    match std::ptr::NonNull::new(value.cast_mut()) {
        Some(p) => Ok(unsafe { CFRetained::from_raw(p) }),
        None => Err(AXError::NoValue),
    }
}

/// Read an AX string attribute, copying at most `max` characters of the already-materialised value.
fn attribute_text(el: &AXUIElement, attr: &CFString, max: usize) -> Option<String> {
    let val = attribute_value(el, attr).ok()?;
    let string = val.downcast_ref::<CFString>()?;
    let length = string.length();
    if length <= 0 {
        return Some(String::new());
    }
    // Two UTF-16 units per character, plus one past the cap so a longer string reads as cut.
    let wanted = length.min(2 * (max as isize + 2));
    let mut units = vec![0u16; wanted as usize];
    // SAFETY: `units` holds exactly `wanted` UTF-16 units, at most the string's own length.
    unsafe {
        string.characters(CFRange::new(0, wanted), units.as_mut_ptr());
    }
    Some(String::from_utf16_lossy(&units))
}

/// A string used as a label — a role, a name — capped with an ellipsis; windows match on frames.
fn attribute_name(el: &AXUIElement, attr: &CFString) -> Option<String> {
    attribute_text(el, attr, core::MAX_NAME_CHARS).map(|text| core::cap_label(&text))
}

fn attribute_point(el: &AXUIElement, attr: &CFString) -> Option<CGPoint> {
    let val = attribute_value(el, attr).ok()?;
    let axval = val.downcast_ref::<AXValue>()?;
    let mut p = CGPoint::new(0.0, 0.0);
    // SAFETY: `axval` is an AXValue; the destination matches AXValueType::CGPoint.
    let ok = unsafe {
        axval.value(
            AXValueType::CGPoint,
            std::ptr::NonNull::new(&mut p as *mut _ as *mut _).unwrap(),
        )
    };
    ok.then_some(p)
}

fn attribute_size(el: &AXUIElement, attr: &CFString) -> Option<CGSize> {
    let val = attribute_value(el, attr).ok()?;
    let axval = val.downcast_ref::<AXValue>()?;
    let mut s = CGSize::new(0.0, 0.0);
    // SAFETY: `axval` is an AXValue; the destination matches AXValueType::CGSize.
    let ok = unsafe {
        axval.value(
            AXValueType::CGSize,
            std::ptr::NonNull::new(&mut s as *mut _ as *mut _).unwrap(),
        )
    };
    ok.then_some(s)
}

fn attribute_bool(el: &AXUIElement, attr: &CFString) -> Option<bool> {
    let val = attribute_value(el, attr).ok()?;
    Some(val.downcast_ref::<CFBoolean>()?.value())
}

/// The members of `array` that really are `T`; a member of another type is skipped, not read.
fn typed_members<T: ConcreteType>(array: &CFArray) -> Vec<CFRetained<T>> {
    // SAFETY: an array's members are CF objects, `CFType` their root; `downcast` checks the real
    // type.
    let members: CFRetained<CFArray<CFType>> =
        unsafe { CFRetained::cast_unchecked(array.retain()) };
    members
        .iter()
        .filter_map(|member| member.downcast::<T>().ok())
        .collect()
}

/// Raw action names; `Ok(None)` means the system replied with something that is not a list.
fn raw_action_names(el: &AXUIElement) -> Result<Option<Vec<String>>, AXError> {
    let mut names: *const CFArray = std::ptr::null();
    // SAFETY: `names` points to valid storage the binding fills on success.
    let err = unsafe {
        el.copy_action_names(std::ptr::NonNull::new(&mut names as *mut *const CFArray).unwrap())
    };
    if err != AXError::Success {
        return Err(err);
    }
    // SAFETY: returns a +1 retained CF object (Create rule), null for an element with no actions.
    let Some(raw) = std::ptr::NonNull::new(names.cast_mut()) else {
        return Ok(Some(Vec::new()));
    };
    // SAFETY: `from_raw` takes over the +1 reference; `cast_unchecked` only widens to the root
    // type.
    let object: CFRetained<CFType> =
        unsafe { CFRetained::cast_unchecked(CFRetained::from_raw(raw)) };
    let Ok(array) = object.downcast::<CFArray>() else {
        return Ok(None);
    };
    let names: Vec<String> = typed_members::<CFString>(&array)
        .iter()
        .map(ToString::to_string)
        .collect();
    // An empty array really is "no actions"; a non-empty one with nothing usable taught us nothing.
    if names.is_empty() && !array.is_empty() {
        return Ok(None);
    }
    Ok(Some(names))
}

fn attribute_children(el: &AXUIElement) -> Vec<CFRetained<AXUIElement>> {
    let Ok(val) = attribute_value(el, &axc(AX_CHILDREN)) else {
        return Vec::new();
    };
    let Ok(array) = val.downcast::<CFArray>() else {
        return Vec::new();
    };
    typed_members::<AXUIElement>(&array)
}

fn normalize_action_name(name: &str) -> String {
    name.strip_prefix("AX").unwrap_or(name).to_lowercase()
}

/// Error arms shared by [`ax_error`] and [`ax_window_error`].
fn ax_error_shared(err: AXError, ctx: impl std::fmt::Display) -> Option<anyhow::Error> {
    match err {
        AXError::CannotComplete => Some(core::taxonomy_error(
            core::ERR_DEGRADED,
            format!("transient AX failure, retry: {ctx}"),
        )),
        AXError::InvalidUIElement => Some(core::taxonomy_error(
            core::ERR_STALE_ELEMENT,
            format!("window closed or changed — re-enumerate: {ctx}"),
        )),
        AXError::APIDisabled => Some(permission_error(Grant::Accessibility)),
        _ => None,
    }
}

fn ax_error(err: AXError, ctx: impl std::fmt::Display) -> anyhow::Error {
    if let Some(mapped) = ax_error_shared(err, &ctx) {
        return mapped;
    }
    match err {
        AXError::AttributeUnsupported
        | AXError::ActionUnsupported
        | AXError::NoValue
        | AXError::NotImplemented
        | AXError::ParameterizedAttributeUnsupported => core::taxonomy_error(
            core::ERR_UNSUPPORTED,
            format!(
                "unsupported accessibility operation: {ctx} — act on it by coordinates or use \
                 another element"
            ),
        ),
        // Plain (non-taxonomy) errors — not actionable by the model.
        _ => anyhow!("AX error {err:?}: {ctx}"),
    }
}

/// Window-level error mapping (CannotComplete/InvalidUIElement are fatal).
fn ax_window_error(err: AXError, ctx: impl std::fmt::Display) -> anyhow::Error {
    ax_error_shared(err, &ctx).unwrap_or_else(|| {
        core::taxonomy_error(
            core::ERR_NOT_MATCHED,
            format!("no windows enumerated — re-enumerate: {ctx}"),
        )
    })
}

/// True for a secure field (e.g. password); the marker is in AXRole or AXSubrole.
fn is_secure_field(role: &str, subrole: Option<&str>) -> bool {
    role.to_lowercase().contains("secure")
        || subrole.is_some_and(|s| s.to_lowercase().contains("secure"))
}

/// One node and its subtree within `budget`; `Ok(None)` is a node skipped at the node ceiling, and
/// `Err` is the call's budget spent — the only failure a walk raises.
fn walk_element(
    element: &AXUIElement,
    origin: (f64, f64),
    depth: usize,
    handles: &mut Vec<CFRetained<AXUIElement>>,
    nodes: &mut usize,
    truncation: &mut Truncation,
    budget: &core::Budget,
) -> anyhow::Result<Option<UiNode>> {
    budget.check()?;
    if *nodes >= core::MAX_TREE_NODES {
        truncation.hit_node_ceiling(core::MAX_TREE_NODES);
        return Ok(None);
    }
    *nodes += 1;
    handles.push(element.retain());

    // The budget is re-checked between a node's exchanges, so one stalled target cannot spend it
    // all.
    budget.check()?;
    let role = attribute_name(element, &axc(AX_ROLE)).unwrap_or_else(|| "unknown".to_string());
    // Never read a value out of a secure element: check the subrole (or role) for "secure" first.
    let subrole = attribute_name(element, &axc(AX_SUBROLE));
    budget.check()?;
    let value = if is_secure_field(&role, subrole.as_deref()) {
        None
    } else {
        attribute_text(element, &axc(AX_VALUE), core::MAX_VALUE_CHARS)
            .map(|value| truncation.keep_value(&value))
    };
    budget.check()?;
    let frame = match (
        attribute_point(element, &axc(AX_POSITION)),
        attribute_size(element, &axc(AX_SIZE)),
    ) {
        (Some(p), Some(s)) => Some((p.x - origin.0, p.y - origin.1, s.width, s.height)),
        _ => None,
    };
    budget.check()?;
    // A failed read only leaves the node's actions absent: the walk degrades, acting on it must
    // not.
    let actions = raw_action_names(element)
        .ok()
        .flatten()
        .unwrap_or_default()
        .iter()
        .map(|a| normalize_action_name(a))
        .collect();
    budget.check()?;
    let focused = attribute_bool(element, &axc(AX_FOCUSED)).unwrap_or(false);

    let mut children = Vec::new();
    if depth < core::MAX_TREE_DEPTH {
        budget.check()?;
        for child in attribute_children(element) {
            if let Some(child_node) = walk_element(
                &child,
                origin,
                depth + 1,
                handles,
                nodes,
                truncation,
                budget,
            )? {
                children.push(child_node);
            }
        }
    } else if !attribute_children(element).is_empty() {
        // Only a node that has a subtree is a cut, so a leaf at the ceiling is not a truncation.
        truncation.cut_depth(core::MAX_TREE_DEPTH);
    }
    Ok(Some(UiNode {
        role,
        name: attribute_text(element, &axc(AX_TITLE), core::MAX_NAME_CHARS)
            .map(|name| truncation.keep_name(&name)),
        value,
        frame,
        actions,
        focused,
        children,
    }))
}

/// The accessibility tree: the root, a pre-order-aligned `Vec` of handles, and the ceilings hit.
fn build_tree(
    root: &AXUIElement,
    origin: (f64, f64),
    budget: &core::Budget,
) -> anyhow::Result<(UiNode, Vec<CFRetained<AXUIElement>>, Truncation)> {
    let mut handles = Vec::new();
    let mut nodes = 0usize;
    let mut truncation = Truncation::default();
    let node = walk_element(
        root,
        origin,
        0,
        &mut handles,
        &mut nodes,
        &mut truncation,
        budget,
    )?
    .ok_or_else(|| {
        // The root is first, so only its own reads can leave it unread.
        core::taxonomy_error(
            core::ERR_DEGRADED,
            format!(
                "{} did not answer for its accessibility root, so nothing was read — {}",
                budget.target(),
                core::unanswered_next_step()
            ),
        )
    })?;
    Ok((node, handles, truncation))
}

fn resolved_app_name(target: &TargetSpec, app: &AXUIElement) -> Result<String, anyhow::Error> {
    match target.app() {
        Some((_, name)) => Ok(name.to_string()),
        None => Ok(app_display_name(app_pid(app)?, app)),
    }
}

/// The label of the resolved surface, for failures naming it; `title` is passed in, never re-read.
fn resolved_surface_label(
    target: &TargetSpec,
    app: &AXUIElement,
    title: Option<&str>,
) -> Result<String, anyhow::Error> {
    Ok(core::surface_label(&resolved_app_name(target, app)?, title))
}

fn observe_blocking(target: &TargetSpec) -> Result<Observation, anyhow::Error> {
    // One clock for the whole call, the reads naming the surface included.
    let mut budget = core::Budget::new(core::OBSERVE_BUDGET, "observation", target.describe());
    let (window, app) = resolve_window(target, &budget)?;
    budget.check()?;
    // The identity is read before the reads that can go unanswered: a failure has to name the
    // window.
    let app_name = resolved_app_name(target, &app)?;
    // The header title is a name, not a label: read past the cap so a cut is counted.
    let title = attribute_text(&window, &axc(AX_TITLE), core::MAX_NAME_CHARS);
    let label = core::name_surface(&mut budget, &app_name, title.as_deref());
    refuse_minimized(&window)?;
    budget.check()?;
    let origin =
        window_origin(&window).map_err(|_| core::unanswered(&label, "for its position"))?;
    let surface =
        window_frame(&window, &budget).map_err(|_| core::unanswered(&label, "for its frame"))?;
    budget.check()?;
    let (root, _handles, mut truncation) = build_tree(&window, origin, &budget)?;
    let title = title.map(|title| truncation.keep_name(&title));
    Ok(Observation {
        truncation,
        app_name,
        window_title: title,
        surface,
        root,
    })
}

/// A retained AX window element, addressed by the token that names it; the element is the identity.
struct HeldWindow {
    element: CFRetained<AXUIElement>,
    owner: String,
}

// SAFETY: AX exchanges are not thread-safe: an element is used only on the thread that owns it,
// under one action lock; self-window exchanges run on the main queue under a bounded wait.
unsafe impl Send for HeldWindow {}

static HELD_WINDOWS: LazyLock<Mutex<HashMap<u64, HeldWindow>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

static NEXT_WINDOW_TOKEN: AtomicU64 = AtomicU64::new(1);

/// The identity of `window`: the token it already holds, else a fresh one (`CFEqual` compares
/// elements by the object they address). Tokens are per agent, so a reset never drops another
/// session's handle.
fn window_key(window: &AXUIElement, owner: &str) -> WindowKey {
    let mut held = HELD_WINDOWS.lock().unwrap_poison();
    let known = held
        .iter()
        .find(|(_, existing)| existing.owner == owner && &*existing.element == window)
        .map(|(token, _)| *token);
    let token = known.unwrap_or_else(|| {
        let token = NEXT_WINDOW_TOKEN.fetch_add(1, Ordering::Relaxed);
        held.insert(
            token,
            HeldWindow {
                element: window.retain(),
                owner: owner.to_string(),
            },
        );
        token
    });
    WindowKey::new(format!("ax:{token}"))
}

/// The window a stored key names, refusing rather than substituting: a gone window is
/// `surface-gone`.
fn window_by_key(
    key: &WindowKey,
    app_name: &str,
) -> Result<CFRetained<AXUIElement>, anyhow::Error> {
    let token = key
        .as_str()
        .strip_prefix("ax:")
        .and_then(|raw| raw.parse::<u64>().ok())
        .ok_or_else(|| core::surface_gone(app_name))?;
    let window = {
        let held = HELD_WINDOWS.lock().unwrap_poison();
        held.get(&token)
            .map(|held| held.element.retain())
            .ok_or_else(|| core::surface_gone(app_name))?
    };
    // A retained element outlives its window; only the framework's "no longer an element" is gone.
    match attribute_value(&window, &axc(AX_ROLE)) {
        Ok(_) => Ok(window),
        Err(AXError::InvalidUIElement) => {
            HELD_WINDOWS.lock().unwrap_poison().remove(&token);
            Err(core::surface_gone(app_name))
        }
        Err(_) => Err(core::unanswered(
            &core::surface_label(app_name, None),
            "for its role",
        )),
    }
}

/// Drop every window `agent` holds: its session ended, and so did the ids it resolves.
pub(crate) fn forget_agent_windows(agent: &str) {
    let mut held = HELD_WINDOWS.lock().unwrap_poison();
    held.retain(|_, entry| entry.owner != agent);
}

fn refuse_minimized(window: &AXUIElement) -> Result<(), anyhow::Error> {
    if !is_minimized(window) {
        return Ok(());
    }
    Err(core::minimized_window(
        &window_title(window).unwrap_or_default(),
    ))
}

fn is_minimized(window: &AXUIElement) -> bool {
    attribute_bool(window, &axc(AX_MINIMIZED)).unwrap_or(false)
}

// The order comes from the compositor's list, what lies under a point from the hit test.

fn compositor_number(dict: &CFDictionary<CFString, CFType>, key: &CFString) -> Option<i64> {
    dict.get(key)?.downcast_ref::<CFNumber>()?.as_i64()
}

fn compositor_frame(
    dict: &CFDictionary<CFString, CFType>,
    key: &CFString,
) -> Option<SurfaceGeometry> {
    let bounds = dict.get(key)?;
    let bounds = bounds.downcast_ref::<CFDictionary>()?;
    let mut rect = CGRect::ZERO;
    // SAFETY: `bounds` is a CFDictionary of the documented kind and `rect` a valid out-pointer.
    let ok = unsafe { CGRectMakeWithDictionaryRepresentation(Some(bounds), &raw mut rect) };
    ok.then_some(SurfaceGeometry {
        x: rect.origin.x,
        y: rect.origin.y,
        width: rect.size.width,
        height: rect.size.height,
    })
}

/// The window server's on-screen windows, front to back, as owning process and frame. `None` when
/// the list cannot be read, so a listing says it could not attribute an order; every level is kept,
/// since a popover, menu or panel sits above the normal one.
fn compositor_windows() -> Option<Vec<(u32, SurfaceGeometry)>> {
    // SAFETY: both statics are plain CFString constants the framework owns.
    let (owner, bounds) = unsafe { (kCGWindowOwnerPID, kCGWindowBounds) };
    let list = CGWindowListCopyWindowInfo(
        CGWindowListOption::OptionOnScreenOnly | CGWindowListOption::ExcludeDesktopElements,
        kCGNullWindowID,
    )?;
    let mut out = Vec::new();
    let members: CFRetained<CFArray<CFType>> = unsafe { CFRetained::cast_unchecked(list) };
    for entry in members.iter() {
        let Ok(dict) = entry.downcast::<CFDictionary>() else {
            continue;
        };
        let dict = string_keyed(&dict);
        let pid = compositor_number(dict, owner).and_then(|pid| u32::try_from(pid).ok());
        if let (Some(pid), Some(frame)) = (pid, compositor_frame(dict, bounds)) {
            out.push((pid, frame));
        }
    }
    Some(out)
}

/// Attribute the compositor's order to the windows a listing read; no entry means unplaced.
fn attribute_order(windows: &mut [WindowInfo]) -> core::WindowOrder {
    let Some(compositor) = compositor_windows() else {
        // The list could not be read: nothing ranked, and the answer says the read failed.
        return core::WindowOrder::Unread;
    };
    let mut matched = Vec::with_capacity(windows.len());
    let mut taken = vec![false; compositor.len()];
    for (index, window) in windows.iter().enumerate() {
        let Some(pid) = window.app_pid else {
            continue;
        };
        // Each compositor entry stands for at most one window, so equal titles still rank.
        let Some(position) =
            compositor
                .iter()
                .enumerate()
                .position(|(index, (entry_pid, frame))| {
                    !taken[index] && *entry_pid == pid && core::same_frame(frame, &window.surface)
                })
        else {
            continue;
        };
        taken[position] = true;
        matched.push((position, index));
    }
    // Ranks are places among the windows this listing read, not indices into the whole list.
    matched.sort_unstable();
    for (rank, (_, index)) in matched.iter().enumerate() {
        windows[*index].rank = Some(rank + 1);
    }
    if matched.len() == windows.len() {
        core::WindowOrder::All
    } else {
        core::WindowOrder::Partial
    }
}

// Which desktop a window is on, through the private SkyLight records —
// `SLSCopyManagedDisplaySpaces`, `CGSCopySpacesForWindows` and `_AXUIElementGetWindow`; the
// compositor list comes first, because a window it has on screen now is on a desktop the person is
// looking at.

/// `kCGSAllSpacesMask`: the user, system and full-screen Spaces a window can be in.
const ALL_SPACES: i32 = 7;

/// The Space rule: off the active desktops only when its own Spaces are known and none is shown.
fn off_every_shown_space(spaces: &[i64], current: &[i64]) -> Option<bool> {
    if spaces.is_empty() || current.is_empty() {
        return None;
    }
    Some(spaces.iter().all(|space| !current.contains(space)))
}

/// A window-server record as a dictionary of `CFString` keys to `CFType` values (a phantom type).
fn string_keyed(dict: &CFDictionary) -> &CFDictionary<CFString, CFType> {
    // SAFETY: the generic parameters are a phantom type, and the documented keys are CFStrings.
    unsafe { dict.cast_unchecked::<CFString, CFType>() }
}

struct SkyLight {
    connection: i32,
    display_spaces: unsafe extern "C" fn(i32) -> *mut CFArray<CFType>,
    spaces_for_windows:
        unsafe extern "C" fn(i32, i32, *const CFArray<CFNumber>) -> *mut CFArray<CFNumber>,
}

static SKY_LIGHT: LazyLock<Option<SkyLight>> = LazyLock::new(|| {
    // SAFETY: the framework is loaded by path and symbols by name; the image is never unloaded.
    let framework = unsafe {
        libc::dlopen(
            c"/System/Library/PrivateFrameworks/SkyLight.framework/SkyLight".as_ptr(),
            libc::RTLD_LAZY,
        )
    };
    if framework.is_null() {
        return None;
    }
    let symbol = |name: &std::ffi::CStr| {
        // SAFETY: `framework` is the handle above, and the name is a NUL-terminated literal.
        unsafe { libc::dlsym(framework, name.as_ptr()) }
    };
    let connection = symbol(c"CGSMainConnectionID");
    let display_spaces = symbol(c"SLSCopyManagedDisplaySpaces");
    let spaces_for_windows = symbol(c"CGSCopySpacesForWindows");
    if connection.is_null() || display_spaces.is_null() || spaces_for_windows.is_null() {
        return None;
    }
    // SAFETY: each symbol is the entry point it is named after, with the published signature.
    Some(SkyLight {
        connection: unsafe {
            std::mem::transmute::<*mut libc::c_void, unsafe extern "C" fn() -> i32>(connection)()
        },
        display_spaces: unsafe {
            std::mem::transmute::<
                *mut libc::c_void,
                unsafe extern "C" fn(i32) -> *mut CFArray<CFType>,
            >(display_spaces)
        },
        spaces_for_windows: unsafe {
            std::mem::transmute::<
                *mut libc::c_void,
                unsafe extern "C" fn(i32, i32, *const CFArray<CFNumber>) -> *mut CFArray<CFNumber>,
            >(spaces_for_windows)
        },
    })
});

impl SkyLight {
    /// The Space each display shows; `None` when any record cannot be read.
    fn current_spaces(&self) -> Option<Vec<i64>> {
        let current_key = CFString::from_static_str("Current Space");
        let managed_key = CFString::from_static_str("ManagedSpaceID");
        let id_key = CFString::from_static_str("id64");
        // SAFETY: takes this process's connection, returns a +1 retained array or null.
        let displays = unsafe { (self.display_spaces)(self.connection) };
        let displays = unsafe { CFRetained::from_raw(std::ptr::NonNull::new(displays)?) };
        let mut out = Vec::new();
        for display in displays.iter() {
            let display = display.downcast_ref::<CFDictionary>()?;
            let current = string_keyed(display).get(&current_key)?;
            let current = string_keyed(current.downcast_ref::<CFDictionary>()?);
            out.push(
                compositor_number(current, &managed_key)
                    .or_else(|| compositor_number(current, &id_key))?,
            );
        }
        (!out.is_empty()).then_some(out)
    }

    /// The Spaces a window belongs to; an empty array is real, only a null call is `None`.
    fn spaces_of_window(&self, window: u32) -> Option<Vec<i64>> {
        let number = CFNumber::new_i32(i32::try_from(window).ok()?);
        let windows = CFArray::from_retained_objects(&[number]);
        let windows: &CFArray<CFNumber> = &windows;
        // SAFETY: this process's connection, `ALL_SPACES` the documented mask.
        let spaces = unsafe { (self.spaces_for_windows)(self.connection, ALL_SPACES, windows) };
        let spaces = unsafe { CFRetained::from_raw(std::ptr::NonNull::new(spaces)?) };
        Some(spaces.iter().filter_map(|space| space.as_i64()).collect())
    }
}

/// The window server's number for an AX window; `None` when the symbol or the element is missing.
fn ax_window_number(window: &AXUIElement) -> Option<u32> {
    type GetWindow = unsafe extern "C" fn(*const AXUIElement, *mut u32) -> AXError;
    static GET_WINDOW: LazyLock<Option<GetWindow>> = LazyLock::new(|| {
        // SAFETY: `RTLD_DEFAULT` searches loaded images by name; missing becomes `None`.
        let symbol = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"_AXUIElementGetWindow".as_ptr()) };
        if symbol.is_null() {
            return None;
        }
        // SAFETY: `_AXUIElementGetWindow`'s signature is this one: an element in, a number out.
        Some(unsafe { std::mem::transmute::<*mut libc::c_void, GetWindow>(symbol) })
    });
    let get_window = (*GET_WINDOW)?;
    let mut number = 0u32;
    // SAFETY: `window` is a live AX element and `number` is a valid out-pointer.
    let err = unsafe { get_window(window, &mut number) };
    (err == AXError::Success && number != 0).then_some(number)
}

fn onscreen_window_numbers() -> Option<Vec<u32>> {
    // SAFETY: `kCGWindowNumber` is a plain CFString constant the framework owns.
    let key = unsafe { kCGWindowNumber };
    let list = CGWindowListCopyWindowInfo(
        CGWindowListOption::OptionOnScreenOnly | CGWindowListOption::ExcludeDesktopElements,
        kCGNullWindowID,
    )?;
    // SAFETY: an array's members are CF objects, `CFType` their root; `downcast` checks the type.
    let members: CFRetained<CFArray<CFType>> = unsafe { CFRetained::cast_unchecked(list) };
    let mut out = Vec::new();
    for entry in members.iter() {
        let Ok(dict) = entry.downcast::<CFDictionary>() else {
            continue;
        };
        let number = compositor_number(string_keyed(&dict), key)
            .and_then(|number| u32::try_from(number).ok());
        if let Some(number) = number {
            out.push(number);
        }
    }
    Some(out)
}

/// Whether the target's window is on a Space no display shows.
fn off_active_desktop_blocking(target: &TargetSpec, budget: &core::Budget) -> Option<bool> {
    // The budget is owned so it can cross to the main thread a self target is resolved on.
    let lookup = budget.clone();
    let (number, minimized) = with_target(target, move |target| {
        let (window, _app) = resolve_window(target, &lookup)?;
        Ok((ax_window_number(&window), is_minimized(&window)))
    })
    .ok()?;
    let number = number?;
    if minimized {
        return None;
    }
    if onscreen_window_numbers().is_some_and(|numbers| numbers.contains(&number)) {
        return Some(false);
    }
    let sky = SKY_LIGHT.as_ref()?;
    off_every_shown_space(&sky.spaces_of_window(number)?, &sky.current_spaces()?)
}

/// The window a screen point lies over, from the system's hit test, and its application. `None`
/// when the hit test cannot answer, so the click goes and its answer says the point could not be
/// checked; the frame is read from the element's `AXWindow`.
fn window_at_point(point: (f64, f64), budget: &core::Budget) -> Option<core::WindowAtPoint> {
    budget.check().ok()?;
    let mut element: *const AXUIElement = std::ptr::null();
    // SAFETY: the system-wide element is our own client, the point is by value, `element` a local.
    let err = unsafe {
        AXUIElement::new_system_wide().copy_element_at_position(
            point.0 as f32,
            point.1 as f32,
            std::ptr::NonNull::new(&mut element as *mut *const AXUIElement).unwrap(),
        )
    };
    if err != AXError::Success {
        return None;
    }
    // SAFETY: a successful copy returns a +1 retained element (Create rule).
    let element = unsafe { CFRetained::from_raw(std::ptr::NonNull::new(element.cast_mut())?) };
    let pid = app_pid(&element).ok()?;
    let app_name = app_name_for_pid(pid);
    let window = attribute_value(&element, &axc(AX_WINDOW))
        .ok()
        .and_then(|value| value.downcast::<AXUIElement>().ok());
    let (title, frame) = match window {
        Some(window) => (
            window_title(&window).unwrap_or_default(),
            window_frame(&window, budget).ok(),
        ),
        None => (String::new(), None),
    };
    Some(core::WindowAtPoint {
        app_pid: Some(pid),
        app_name,
        title,
        frame,
    })
}

/// The running application with `pid`, read live: the class lookup reads the current process
/// table, while `NSWorkspace.runningApplications` and `frontmostApplication` only turn over when a
/// main run loop runs — and a headless daemon has none.
fn running_application(pid: u32) -> Option<Retained<NSRunningApplication>> {
    NSRunningApplication::runningApplicationWithProcessIdentifier(pid as libc::pid_t)
}

fn is_regular_app(pid: u32) -> bool {
    running_application(pid)
        .is_some_and(|app| app.activationPolicy() == NSApplicationActivationPolicy::Regular)
}

/// Walk the window server's current window list, handing each entry's dictionary to `visit`
/// until it returns false. The list is fresh, unlike NSWorkspace's cached application list.
fn for_each_window(
    option: CGWindowListOption,
    mut visit: impl FnMut(&CFDictionary<CFString, CFType>) -> bool,
) {
    let Some(list) = CGWindowListCopyWindowInfo(
        option | CGWindowListOption::ExcludeDesktopElements,
        kCGNullWindowID,
    ) else {
        return;
    };
    // SAFETY: an array's members are CF objects, `CFType` their root; `downcast` checks the type.
    let members: CFRetained<CFArray<CFType>> = unsafe { CFRetained::cast_unchecked(list) };
    for entry in members.iter() {
        let Ok(dict) = entry.downcast::<CFDictionary>() else {
            continue;
        };
        if !visit(string_keyed(&dict)) {
            break;
        }
    }
}

/// The pids owning any window the window server knows, on screen or not.
fn compositor_owner_pids() -> Vec<u32> {
    // SAFETY: `kCGWindowOwnerPID` is a plain CFString constant the framework owns.
    let owner = unsafe { kCGWindowOwnerPID };
    let mut out = Vec::new();
    for_each_window(CGWindowListOption::OptionAll, |dict| {
        if let Some(pid) = compositor_number(dict, owner).and_then(|pid| u32::try_from(pid).ok())
            && !out.contains(&pid)
        {
            out.push(pid);
        }
        true
    });
    out
}

/// Every regular application running now, by pid and name: the window server's owners plus
/// NSWorkspace's cached list, each resolved through its own pid so the name is current too.
fn live_regular_apps() -> Vec<(u32, String)> {
    let mut pids = compositor_owner_pids();
    for app in NSWorkspace::sharedWorkspace().runningApplications() {
        if let Ok(pid) = u32::try_from(app.processIdentifier())
            && !pids.contains(&pid)
        {
            pids.push(pid);
        }
    }
    pids.into_iter()
        .filter_map(|pid| {
            let app = running_application(pid)?;
            if app.activationPolicy() != NSApplicationActivationPolicy::Regular {
                return None;
            }
            let name = app
                .localizedName()
                .map(|name| name.to_string())
                .filter(|name| !name.is_empty())?;
            Some((pid, name))
        })
        .collect()
}

// The Carbon Process Manager's front-process query: deprecated since macOS 10.9 and still
// exported by ApplicationServices, and the one live answer a process without a main run loop can
// get — NSWorkspace's caches only turn over when a run loop runs.
#[repr(C)]
#[derive(Clone, Copy)]
struct ProcessSerialNumber {
    high: u32,
    low: u32,
}

#[link(name = "ApplicationServices", kind = "framework")]
unsafe extern "C" {
    fn GetFrontProcess(psn: *mut ProcessSerialNumber) -> i32;
    fn GetProcessPID(psn: *const ProcessSerialNumber, pid: *mut libc::pid_t) -> i32;
}

/// The window server's front process, by pid.
fn front_process_pid() -> Option<u32> {
    let mut psn = ProcessSerialNumber { high: 0, low: 0 };
    // SAFETY: `psn` is a valid out-pointer for the eight bytes the call writes.
    if unsafe { GetFrontProcess(&mut psn) } != 0 {
        return None;
    }
    let mut pid: libc::pid_t = 0;
    // SAFETY: `psn` was filled above and `pid` is a valid out-pointer.
    if unsafe { GetProcessPID(&psn, &mut pid) } != 0 || pid <= 0 {
        return None;
    }
    u32::try_from(pid).ok()
}

/// The owner of the front-most on-screen normal (layer 0) window belonging to a regular
/// application: the fallback when the window server's front process is not one (an accessory
/// panel, say).
fn front_window_owner() -> Option<u32> {
    // SAFETY: both statics are plain CFString constants the framework owns.
    let (owner, layer) = unsafe { (kCGWindowOwnerPID, kCGWindowLayer) };
    let mut found = None;
    for_each_window(CGWindowListOption::OptionOnScreenOnly, |dict| {
        if compositor_number(dict, layer) == Some(0)
            && let Some(pid) =
                compositor_number(dict, owner).and_then(|pid| u32::try_from(pid).ok())
            && is_regular_app(pid)
        {
            found = Some(pid);
            return false;
        }
        true
    });
    found
}

/// The application in front, by pid, read live: NSWorkspace's `frontmostApplication` cache only
/// turns over when a main run loop runs, so the window server's front process is the source, then
/// the front-most normal window's regular-app owner, and NSWorkspace is the last resort.
fn frontmost_pid() -> Option<u32> {
    front_process_pid()
        .filter(|pid| is_regular_app(*pid))
        .or_else(front_window_owner)
        .or_else(|| {
            NSWorkspace::sharedWorkspace()
                .frontmostApplication()
                .and_then(|app| u32::try_from(app.processIdentifier()).ok())
        })
}

fn app_name_for_pid(pid: u32) -> String {
    running_application(pid)
        .and_then(|app| app.localizedName().map(|name| name.to_string()))
        .filter(|name| !name.is_empty())
        // A pid with no running application is never guessed at.
        .unwrap_or_else(|| format!("pid {pid}"))
}

/// The frontmost application's AX element; the system-wide element's own focus attributes answer
/// `kAXErrorCannotComplete` to a terminal-held grant.
fn frontmost_app() -> Result<CFRetained<AXUIElement>, anyhow::Error> {
    let pid = frontmost_pid().ok_or_else(|| {
        core::taxonomy_error(
            core::ERR_NOT_MATCHED,
            "no frontmost application — enumerate apps/windows first",
        )
    })?;
    // SAFETY: AXUIElementCreateApplication never returns null; a stale pid surfaces on the first
    // read.
    Ok(unsafe { AXUIElement::new_application(pid as libc::pid_t) })
}

fn focused_window_of_app(app: &AXUIElement) -> Option<CFRetained<AXUIElement>> {
    attribute_value(app, &axc(AX_FOCUSED_WINDOW))
        .ok()?
        .downcast::<AXUIElement>()
        .ok()
}

/// The element holding an application's focus, by kind and name; `None` when it cannot be read.
fn focused_element_of_app(app: &AXUIElement, budget: &core::Budget) -> Option<FocusedElement> {
    if ensure_ax_thread(app_pid(app).ok()?).is_err() {
        return None;
    }
    budget.check().ok()?;
    let element = attribute_value(app, &axc(AX_FOCUSED_ELEMENT))
        .ok()?
        .downcast::<AXUIElement>()
        .ok()?;
    budget.check().ok()?;
    let kind = attribute_name(&element, &axc(AX_ROLE)).unwrap_or_default();
    let name = attribute_name(&element, &axc(AX_TITLE));
    Some(FocusedElement { kind, name })
}

/// The application in front, as process and current name: one pid, so the two cannot disagree.
fn frontmost_identity() -> Option<(u32, String)> {
    let pid = frontmost_pid()?;
    let name = running_application(pid)
        .and_then(|app| app.localizedName().map(|name| name.to_string()))
        .filter(|name| !name.is_empty())?;
    Some((pid, name))
}

fn running_app_pid(name: &str) -> Option<u32> {
    let needle = name.to_lowercase();
    live_regular_apps()
        .into_iter()
        .find(|(_, app_name)| app_name.to_lowercase() == needle)
        .map(|(pid, _)| pid)
}

fn app_display_name(pid: u32, app: &AXUIElement) -> String {
    running_application(pid)
        .and_then(|a| a.localizedName().map(|n| n.to_string()))
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| attribute_name(app, &axc(AX_TITLE)).unwrap_or_default())
}

fn app_running(pid: Option<u32>, name: &str) -> bool {
    match pid {
        Some(pid) => running_application(pid).is_some(),
        None => running_app_pid(name).is_some(),
    }
}

fn app_element(pid: Option<u32>, name: &str) -> Result<CFRetained<AXUIElement>, anyhow::Error> {
    let pid = match pid {
        Some(p) => p,
        None => {
            running_app_pid(name).ok_or_else(|| core::app_absent(name, core::AppAbsence::Quit))?
        }
    };
    // SAFETY: AXUIElementCreateApplication never returns null; a stale pid surfaces on the first
    // read.
    Ok(unsafe { AXUIElement::new_application(pid as libc::pid_t) })
}

/// An application's windows; one that stopped answering is named as such, not as a retryable fault.
fn read_windows(
    app: &AXUIElement,
    app_name: &str,
) -> Result<Vec<CFRetained<AXUIElement>>, anyhow::Error> {
    let val = attribute_value(app, &axc(AX_WINDOWS)).map_err(|e| {
        if e == AXError::CannotComplete {
            core::unanswered(&core::surface_label(app_name, None), "for its window list")
        } else {
            ax_window_error(e, "enumerate windows")
        }
    })?;
    let array: CFRetained<CFArray> = val
        .downcast::<CFArray>()
        .map_err(|_| anyhow!("AXWindows was not a CFArray"))?;
    Ok(typed_members::<AXUIElement>(&array))
}

/// One application's listed windows: the AX window array plus each window's frame, title and
/// identity. A window with neither a title nor a frame is not a surface and is dropped; the budget
/// is checked before the list and before every window. The listing knows the target process without
/// resolving a `TargetSpec`, so it calls [`on_ax_thread`] itself.
fn windows_of_app(
    pid: u32,
    app_name: &str,
    owner: &str,
    budget: &core::Budget,
    mark_focused: bool,
) -> Result<Vec<WindowInfo>, anyhow::Error> {
    // SAFETY: AXUIElementCreateApplication never returns null; a stale pid surfaces on the first
    // read.
    let app = unsafe { AXUIElement::new_application(pid as libc::pid_t) };
    budget.check()?;
    let windows = read_windows(&app, app_name)?;
    let focused = mark_focused.then(|| focused_window_of_app(&app)).flatten();
    let mut out = Vec::new();
    for window in &windows {
        budget.check()?;
        let frame = match window_frame(window, budget) {
            Ok(frame) => frame,
            // A refused frame loses this window; a spent share ends the application's answer
            // instead.
            Err(e) if budget.expired() => return Err(e),
            Err(_) => continue,
        };
        budget.check()?;
        let title = window_title(window).unwrap_or_default();
        if title.is_empty() && (frame.width <= 0.0 || frame.height <= 0.0) {
            continue;
        }
        let is_focused = focused.as_ref().is_some_and(|focused| *focused == *window);
        out.push(WindowInfo {
            app_pid: Some(pid),
            app_name: app_name.to_string(),
            title,
            key: window_key(window, owner),
            surface: frame,
            focused: is_focused,
            rank: None,
        });
    }
    Ok(out)
}

/// Resolve a target to its AX window and element; [`ensure_ax_thread`] runs here, before any
/// exchange.
fn resolve_window(
    target: &TargetSpec,
    budget: &core::Budget,
) -> Result<(CFRetained<AXUIElement>, CFRetained<AXUIElement>), anyhow::Error> {
    budget.check()?;
    match target {
        TargetSpec::Focused => {
            let app = frontmost_app()?;
            ensure_ax_thread(app_pid(&app)?)?;
            // Strictly the frontmost app's focused window: a fallback would take input meant
            // elsewhere.
            let Some(window) = focused_window_of_app(&app) else {
                // Only a live application's answer says it has no focused window.
                return Err(match attribute_value(&app, &axc(AX_ROLE)) {
                    Ok(_) => core::taxonomy_error(
                        core::ERR_NOT_MATCHED,
                        "no focused window (desktop frontmost/screensaver) — use \
                         'apps'/'windows' to pick a surface",
                    ),
                    Err(_) => core::unanswered(
                        &format!(
                            "the frontmost application ({})",
                            app_display_name(app_pid(&app)?, &app)
                        ),
                        "for its focused window",
                    ),
                });
            };
            Ok((window, app))
        }
        TargetSpec::App {
            app_pid: pinned,
            app_name,
        } => {
            // An a-id names the application's own focused window, re-resolved per call.
            if !app_running(*pinned, app_name) {
                return Err(core::app_absent(app_name, core::AppAbsence::Quit));
            }
            let app = app_element(*pinned, app_name)?;
            let pid = app_pid(&app)?;
            ensure_ax_thread(pid)?;
            budget.check()?;
            let window = match focused_window_of_app(&app) {
                Some(window) => window,
                // A failed read is the answer; only a successful empty read means none.
                None => read_windows(&app, app_name)?
                    .into_iter()
                    .next()
                    .ok_or_else(|| core::app_absent(app_name, core::AppAbsence::Windowless))?,
            };
            Ok((window, app))
        }
        TargetSpec::Window {
            app_pid: pinned,
            app_name,
            key,
            ..
        } => {
            // A w-id names one window: the key resolves that window or fails, never another one.
            let app = app_element(*pinned, app_name)?;
            ensure_ax_thread(app_pid(&app)?)?;
            Ok((window_by_key(key, app_name)?, app))
        }
        TargetSpec::Screen => Err(core::screen_observe_error()),
    }
}

fn window_origin(window: &AXUIElement) -> Result<(f64, f64), anyhow::Error> {
    let p = attribute_point(window, &axc(AX_POSITION))
        .ok_or_else(|| anyhow!("window position unavailable"))?;
    Ok((p.x, p.y))
}

/// A window's frame: two AX reads, each charged to `budget`.
fn window_frame(
    window: &AXUIElement,
    budget: &core::Budget,
) -> Result<SurfaceGeometry, anyhow::Error> {
    budget.check()?;
    let p = attribute_point(window, &axc(AX_POSITION))
        .ok_or_else(|| anyhow!("window position unavailable"))?;
    budget.check()?;
    let s =
        attribute_size(window, &axc(AX_SIZE)).ok_or_else(|| anyhow!("window size unavailable"))?;
    Ok(SurfaceGeometry {
        x: p.x,
        y: p.y,
        width: s.width,
        height: s.height,
    })
}

fn app_pid(app: &AXUIElement) -> Result<u32, anyhow::Error> {
    let mut pid: libc::pid_t = 0;
    // SAFETY: `pid` points to valid storage the binding fills on success.
    let err = unsafe { app.pid(std::ptr::NonNull::new(&mut pid).unwrap()) };
    if err != AXError::Success {
        return Err(ax_error(err, "read application pid"));
    }
    Ok(pid as u32)
}

// Every gesture builds all its events before posting any, and posting cannot fail, so nothing here
// leaves a button or key down partway.

fn cg_mouse_button(button: MouseButton) -> CGMouseButton {
    match button {
        MouseButton::Left => CGMouseButton::Left,
        MouseButton::Right => CGMouseButton::Right,
        MouseButton::Middle => CGMouseButton::Center,
    }
}

fn cg_type_for(button: MouseButton, down: bool) -> CGEventType {
    match (button, down) {
        (MouseButton::Left, true) => CGEventType::LeftMouseDown,
        (MouseButton::Left, false) => CGEventType::LeftMouseUp,
        (MouseButton::Right, true) => CGEventType::RightMouseDown,
        (MouseButton::Right, false) => CGEventType::RightMouseUp,
        (MouseButton::Middle, true) => CGEventType::OtherMouseDown,
        (MouseButton::Middle, false) => CGEventType::OtherMouseUp,
    }
}

fn cg_flags(modifiers: &[Modifier]) -> CGEventFlags {
    modifiers.iter().fold(CGEventFlags::empty(), |acc, m| {
        acc | match m {
            Modifier::Cmd => CGEventFlags::MaskCommand,
            Modifier::Ctrl => CGEventFlags::MaskControl,
            Modifier::Alt => CGEventFlags::MaskAlternate,
            Modifier::Shift => CGEventFlags::MaskShift,
        }
    })
}

fn post_event(event: &CGEvent) {
    CGEvent::post(CGEventTapLocation::HIDEventTap, Some(event));
}

fn source() -> Option<CFRetained<CGEventSource>> {
    CGEventSource::new(CGEventSourceStateID::CombinedSessionState)
}

/// A mouse event of `kind` at `point`; a failed creation is an honest error, never a success.
fn mouse_event(
    source: Option<&CGEventSource>,
    kind: CGEventType,
    point: CGPoint,
    button: CGMouseButton,
) -> Result<CFRetained<CGEvent>, anyhow::Error> {
    CGEvent::new_mouse_event(source, kind, point, button)
        .ok_or_else(|| anyhow!("failed to create a mouse event"))
}

fn keyboard_event(
    source: Option<&CGEventSource>,
    code: u16,
    down: bool,
) -> Result<CFRetained<CGEvent>, anyhow::Error> {
    CGEvent::new_keyboard_event(source, code, down)
        .ok_or_else(|| anyhow!("failed to create a keyboard event"))
}

/// A click, or double click, of `button` at `point`. `modifiers` ride as flags, never held keys.
fn click(
    point: CGPoint,
    button: MouseButton,
    double: bool,
    modifiers: &[Modifier],
) -> Result<Impact, anyhow::Error> {
    let src = source();
    let flags = cg_flags(modifiers);
    // Both halves of a double click carry click-state 2.
    let state = if double { 2 } else { 1 };
    let mut events = Vec::with_capacity(if double { 4 } else { 2 });
    for _ in 0..if double { 2 } else { 1 } {
        for down in [true, false] {
            let ev = mouse_event(
                src.as_deref(),
                cg_type_for(button, down),
                point,
                cg_mouse_button(button),
            )?;
            CGEvent::set_flags(Some(&ev), flags);
            CGEvent::set_integer_value_field(Some(&ev), CGEventField::MouseEventClickState, state);
            events.push(ev);
        }
    }
    for ev in &events {
        post_event(ev);
    }
    Ok(Impact::Done)
}

fn sleep_millis(ms: u64) {
    std::thread::sleep(std::time::Duration::from_millis(ms));
}

fn ascii_key(c: char) -> Option<i64> {
    // kVK_ANSI_* for the 26 letters and top-row digits.
    Some(match c {
        '0' => 29,
        '1' => 18,
        '2' => 19,
        '3' => 20,
        '4' => 21,
        '5' => 23,
        '6' => 22,
        '7' => 26,
        '8' => 28,
        '9' => 25,
        'a' => 0,
        's' => 1,
        'd' => 2,
        'f' => 3,
        'h' => 4,
        'g' => 5,
        'z' => 6,
        'x' => 7,
        'c' => 8,
        'v' => 9,
        'b' => 11,
        'q' => 12,
        'w' => 13,
        'e' => 14,
        'r' => 15,
        'y' => 16,
        't' => 17,
        'i' => 34,
        'o' => 31,
        'p' => 35,
        'l' => 37,
        'j' => 38,
        'k' => 40,
        'n' => 45,
        'm' => 46,
        'u' => 32,
        _ => return None,
    })
}

fn key_code(key: &str) -> Option<i64> {
    let k = key.to_lowercase();
    if k.len() == 1
        && let Some(c) = k.chars().next().and_then(ascii_key)
    {
        return Some(c);
    }
    Some(match k.as_str() {
        "return" | "enter" => 36,
        "tab" => 48,
        "space" => 49,
        "delete" => 51, // backspace
        "forwarddelete" => 117,
        "escape" => 53,
        "home" => 115,
        "end" => 119,
        "pageup" => 116,
        "pagedown" => 121,
        "up" => 126,
        "down" => 125,
        "left" => 123,
        "right" => 124,
        "f1" => 122,
        "f2" => 120,
        "f3" => 99,
        "f4" => 118,
        "f5" => 96,
        "f6" => 97,
        "f7" => 98,
        "f8" => 100,
        "f9" => 101,
        "f10" => 109,
        "f11" => 103,
        "f12" => 111,
        "minus" => 27,
        "equal" => 24,
        "comma" => 43,
        "period" => 47,
        "slash" => 44,
        "semicolon" => 41,
        "quote" => 39,
        "backslash" => 42,
        "backtick" => 50,
        "leftbracket" => 33,
        "rightbracket" => 30,
        "capslock" => 57,
        "shift" => 56,
        "ctrl" | "control" => 59,
        "alt" | "option" => 58,
        "cmd" | "command" => 55,
        _ => return None,
    })
}

const KNOWN_KEYS: &str = "return, enter, tab, space, delete, forwarddelete, escape, home, end, \
     pageup, pagedown, up, down, left, right, f1..f12, minus, equal, comma, period, slash, \
     semicolon, quote, backslash, backtick, leftbracket, rightbracket, capslock, shift, ctrl, \
     control, alt, option, cmd, command, a-z, 0-9";

fn lookup_key(key: &str) -> Result<i64, anyhow::Error> {
    key_code(key).ok_or_else(|| anyhow!("unknown key '{key}' — supported keys: {KNOWN_KEYS}"))
}

fn press_key(key: &str) -> Result<(), anyhow::Error> {
    let code = lookup_key(key)?;
    let src = source();
    let down = keyboard_event(src.as_deref(), code as u16, true)?;
    let up = keyboard_event(src.as_deref(), code as u16, false)?;
    post_event(&down);
    post_event(&up);
    Ok(())
}

/// Typing is one character at a time: a mid-way failure leaves the earlier ones typed.
fn type_text(text: &str) -> Result<Impact, anyhow::Error> {
    fn type_char(src: Option<&CGEventSource>, ch: char) -> Result<(), anyhow::Error> {
        let mut buf = [0u16; 2];
        let encoded = ch.encode_utf16(&mut buf);
        // Built before either is posted, so a failed build leaves the character untyped.
        let down = keyboard_event(src, 0, true)?;
        let up = keyboard_event(src, 0, false)?;
        for event in [&down, &up] {
            // SAFETY: `encoded` is a valid UTF-16 buffer.
            unsafe {
                CGEvent::keyboard_set_unicode_string(
                    Some(event),
                    encoded.len() as u64,
                    encoded.as_ptr(),
                )
            };
        }
        post_event(&down);
        post_event(&up);
        Ok(())
    }

    let src = source();
    let total = text.chars().count();
    for (typed, ch) in text.chars().enumerate() {
        let made = if ch == '\n' {
            press_key("return")
        } else {
            type_char(src.as_deref(), ch)
        };
        match made {
            Ok(()) => sleep_millis(1),
            Err(e) if typed == 0 => return Err(e),
            Err(e) => {
                return Ok(Impact::Unconfirmed(format!(
                    "{typed} of {total} characters were typed before the next keyboard event \
                     could not be created ({e})"
                )));
            }
        }
    }
    Ok(Impact::Done)
}

fn key_chord(chord: &str) -> Result<Impact, anyhow::Error> {
    let (modifiers, key) = core::parse_key_chord(chord)?;
    let code = lookup_key(&key)?;
    let src = source();
    let flags = cg_flags(&modifiers);
    let down = keyboard_event(src.as_deref(), code as u16, true)?;
    let up = keyboard_event(src.as_deref(), code as u16, false)?;
    CGEvent::set_flags(Some(&down), flags);
    // Clear flags on key-up so the modifier doesn't stick.
    CGEvent::set_flags(Some(&up), CGEventFlags::empty());
    post_event(&down);
    post_event(&up);
    Ok(Impact::Done)
}

/// Hold a key down for `seconds`, then release it. Both events are built before either is posted,
/// so a failed build leaves the key untouched.
fn hold_key(key: &str, seconds: f64) -> Result<Impact, anyhow::Error> {
    let code = lookup_key(&key.to_lowercase())?;
    let src = source();
    let down = keyboard_event(src.as_deref(), code as u16, true)?;
    let up = keyboard_event(src.as_deref(), code as u16, false)?;
    post_event(&down);
    std::thread::sleep(std::time::Duration::from_secs_f64(seconds));
    post_event(&up);
    Ok(Impact::Done)
}

/// Move the pointer without pressing a button; `MouseMoved` is a hover and raises no window.
fn mouse_move(point: CGPoint) -> Result<Impact, anyhow::Error> {
    let src = source();
    let event = mouse_event(
        src.as_deref(),
        CGEventType::MouseMoved,
        point,
        CGMouseButton::Left,
    )?;
    post_event(&event);
    Ok(Impact::Done)
}

/// Scroll: wheel 1 = vertical (down positive), wheel 2 = horizontal (right positive).
fn scroll(
    point: Option<CGPoint>,
    direction: ScrollDirection,
    amount: u32,
) -> Result<Impact, anyhow::Error> {
    let src = source();
    // The tool bounds the amount; the conversion is total so no magnitude can wrap the direction.
    let ticks = i32::try_from(amount).unwrap_or(i32::MAX);
    let (w1, w2) = match direction {
        ScrollDirection::Down => (ticks, 0),
        ScrollDirection::Up => (-ticks, 0),
        ScrollDirection::Right => (0, ticks),
        ScrollDirection::Left => (0, -ticks),
    };
    let ev =
        CGEvent::new_scroll_wheel_event2(src.as_deref(), CGScrollEventUnit::Line, 2, w1, w2, 0)
            .ok_or_else(|| anyhow!("failed to create a scroll event"))?;
    if let Some(p) = point {
        CGEvent::set_location(Some(&ev), p);
    }
    post_event(&ev);
    Ok(Impact::Done)
}

fn drag(from: CGPoint, to: CGPoint) -> Result<Impact, anyhow::Error> {
    let src = source();
    let mut events = Vec::with_capacity(14);
    events.push(mouse_event(
        src.as_deref(),
        CGEventType::LeftMouseDown,
        from,
        CGMouseButton::Left,
    )?);
    for i in 1..=12 {
        let t = i as f64 / 12.0;
        events.push(mouse_event(
            src.as_deref(),
            CGEventType::LeftMouseDragged,
            CGPoint::new(from.x + (to.x - from.x) * t, from.y + (to.y - from.y) * t),
            CGMouseButton::Left,
        )?);
    }
    events.push(mouse_event(
        src.as_deref(),
        CGEventType::LeftMouseUp,
        to,
        CGMouseButton::Left,
    )?);
    for event in &events {
        post_event(event);
        sleep_millis(2);
    }
    Ok(Impact::Done)
}

fn active_display_ids() -> Vec<CGDirectDisplayID> {
    let mut displays = [0u32; 32];
    let mut count = 0u32;
    // SAFETY: `displays` and `count` are valid storage the binding fills.
    let err =
        unsafe { CGGetActiveDisplayList(displays.len() as u32, displays.as_mut_ptr(), &mut count) };
    if err != CGError::Success {
        return Vec::new();
    }
    displays[..count as usize].to_vec()
}

fn screen_surface() -> Result<SurfaceGeometry, anyhow::Error> {
    let ids = active_display_ids();
    if ids.is_empty() {
        anyhow::bail!("no active displays found");
    }
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for id in ids {
        let b = CGDisplayBounds(id);
        min_x = min_x.min(b.origin.x);
        min_y = min_y.min(b.origin.y);
        max_x = max_x.max(b.origin.x + b.size.width);
        max_y = max_y.max(b.origin.y + b.size.height);
    }
    Ok(SurfaceGeometry {
        x: min_x,
        y: min_y,
        width: max_x - min_x,
        height: max_y - min_y,
    })
}

fn surface_geometry_blocking(
    target: &TargetSpec,
    budget: &core::Budget,
) -> Result<SurfaceGeometry, anyhow::Error> {
    if matches!(target, TargetSpec::Screen) {
        return screen_surface();
    }
    // Coordinate input maps points through this frame: a pre-minimization frame is refused here
    // too.
    let (window, app) = resolve_window(target, budget)?;
    budget.check()?;
    let label = resolved_surface_label(target, &app, window_title(&window).as_deref())?;
    budget.check()?;
    refuse_minimized(&window)?;
    // `window_frame` checks the budget itself before each of its two reads.
    window_frame(&window, budget).map_err(|_| core::unanswered(&label, "for its frame"))
}

/// [`surface_geometry_blocking`] with the grant gate hoisted and the read routed to the self-AX
/// thread.
fn surface_geometry_with(
    target: &TargetSpec,
    budget: core::Budget,
) -> Result<SurfaceGeometry, anyhow::Error> {
    if !matches!(target, TargetSpec::Screen) {
        ensure(Grant::Accessibility)?;
    }
    with_target(target, move |target| {
        surface_geometry_blocking(target, &budget)
    })
}

/// Best-effort raise: a window that advertises AXRaise may still refuse it (Calculator does), so a
/// refusal is reported as "not raised" — callers verify the outcome instead of failing on the
/// request.
fn raise_window(window: &AXUIElement) -> bool {
    let Some(names) = raw_action_names(window).ok().flatten() else {
        return false;
    };
    if !names.iter().any(|a| a == AX_RAISE) {
        return false;
    }
    // SAFETY: AXRaise was verified to exist on the window.
    (unsafe { window.perform_action(&axc(AX_RAISE)) }) == AXError::Success
}

/// Best-effort raise for unpinned input: a refusal is not a failure.
fn activate_window(target: &TargetSpec, budget: &core::Budget) -> Result<bool, anyhow::Error> {
    let (TargetSpec::Focused | TargetSpec::App { .. } | TargetSpec::Window { .. }) = target else {
        return Ok(false);
    };
    let (window, _app) = match resolve_window(target, budget) {
        Ok(resolved) => resolved,
        // Nothing to raise, but the main-thread marker must reach [`with_target`].
        Err(e) if !is_ax_thread(&e) => return Ok(false),
        Err(e) => return Err(e),
    };
    Ok(raise_window(&window))
}

/// The application and live frame of the surface a click addresses; a failed read is uncheckable.
fn live_surface_identity(
    target: &TargetSpec,
    budget: &core::Budget,
) -> (Option<u32>, Option<core::SurfaceGeometry>) {
    match resolve_window(target, budget) {
        // The frame, not the title: the hit test reads it for the window under the point.
        Ok((window, app)) => (app_pid(&app).ok(), window_frame(&window, budget).ok()),
        // A window spec without a pid is one whose application could not be identified.
        Err(_) => (
            match target {
                TargetSpec::Focused => frontmost_identity().map(|(pid, _)| pid),
                TargetSpec::App { app_pid, .. } => {
                    app_pid.or_else(|| frontmost_identity().map(|(pid, _)| pid))
                }
                TargetSpec::Window { app_pid, .. } => *app_pid,
                TargetSpec::Screen => None,
            },
            None,
        ),
    }
}

fn window_receives_input(window: &AXUIElement) -> bool {
    let Ok(app) = frontmost_app() else {
        return false;
    };
    focused_window_of_app(&app).is_some_and(|focused| &*focused == window)
}

/// The verification half of pinned input: the aimed window must be the one delivered to.
fn ensure_window_receives(target: &TargetSpec, budget: &core::Budget) -> Result<(), anyhow::Error> {
    for attempt in 0..=core::RAISE_SETTLE_STEPS {
        if attempt > 0 {
            sleep_millis(core::RAISE_SETTLE_MS);
        }
        budget.check()?;
        let probe = budget.clone();
        let receives = with_target(target, move |target| {
            let (window, _app) = resolve_window(target, &probe)?;
            Ok(window_receives_input(&window))
        })?;
        if receives {
            return Ok(());
        }
    }
    Err(core::not_brought_forward(target.describe()))
}

/// The same proof for a held window: raise and confirm before the double click.
fn bring_window_forward(
    window: &AXUIElement,
    surface: &str,
    budget: &core::Budget,
) -> Result<(), anyhow::Error> {
    raise_window(window);
    for attempt in 0..=core::RAISE_SETTLE_STEPS {
        if attempt > 0 {
            sleep_millis(core::RAISE_SETTLE_MS);
        }
        budget.check()?;
        if window_receives_input(window) {
            return Ok(());
        }
    }
    Err(core::not_brought_forward(surface))
}

/// Reject an argument mistake before any grant request: a call that cannot succeed must not prompt.
fn check_input_arguments(input: &RawInput) -> Result<(), anyhow::Error> {
    core::check_raw_input(input)?;
    // The chord's key is resolved here, so an unknown key is refused before any event.
    match input {
        RawInput::KeyChord { chord } => lookup_key(&core::parse_key_chord(chord)?.1).map(|_| ()),
        _ => Ok(()),
    }
}

#[expect(clippy::too_many_lines)] // one arm per input gesture reads as one table
fn raw_input_blocking(
    target: &TargetSpec,
    input: &RawInput,
    placed: &mut Option<core::Placement>,
) -> Result<core::Actuation, anyhow::Error> {
    let pinned = core::pinned_input(target, input);
    // A chord or held key goes to whatever already has focus, and moving the pointer does not
    // raise a window.
    let raises = !matches!(
        input,
        RawInput::KeyChord { .. } | RawInput::KeyHold { .. } | RawInput::MouseMove { .. }
    );
    let lookup = core::Budget::new(core::LIST_BUDGET, "surface lookup", target.describe());
    let geometry = lookup.clone();
    if pinned {
        let raise = lookup.clone();
        with_target(target, move |target| {
            let (window, _app) = resolve_window(target, &raise)?;
            raise_window(&window);
            Ok(())
        })?;
        let verify = lookup.clone();
        with_target(target, move |target| {
            ensure_window_receives(target, &verify)
        })?;
    } else if raises {
        let raise = lookup.clone();
        if with_target(target, move |target| activate_window(target, &raise))? {
            // Unpinned input has no delivery to verify: a best-effort raise gets the same budget.
            sleep_millis((core::RAISE_SETTLE_STEPS as u64) * core::RAISE_SETTLE_MS);
        }
    }
    match input {
        RawInput::Click {
            point,
            button,
            double,
            modifiers,
        } => {
            let surface = surface_geometry_with(target, geometry)?;
            let (x, y) = core::normalized_to_surface(point.0, point.1, &surface)?;
            let local = core::surface_local((x, y), &surface);
            let placement = core::Placement {
                geometry: surface,
                from: local,
                to: None,
            };
            // Where the point is put, recorded before posting: an exception must not lose it.
            *placed = Some(placement);
            // The check runs here, after the raise; a window of another app means nothing is sent.
            let (addressed_pid, addressed_frame, under) = if matches!(target, TargetSpec::Screen) {
                (None, None, None)
            } else {
                let (pid, frame) = live_surface_identity(target, &lookup);
                (pid, frame, self::window_at_point((x, y), &lookup))
            };
            let note = core::click_under_point(&core::ClickCheck {
                surface: target,
                local,
                geometry: &surface,
                addressed_pid,
                addressed_frame: addressed_frame.as_ref(),
                under: under.as_ref(),
            })?;
            let impact = click(CGPoint::new(x, y), *button, *double, modifiers)?;
            let impact = match note {
                Some(note) => core::impact_note(impact, note),
                None => impact,
            };
            // The point the event was posted at, from the geometry read that mapped it.
            Ok(core::Actuation::at(impact, placement))
        }
        RawInput::TypeText { text } => type_text(text).map(core::Actuation::of),
        RawInput::KeyChord { chord } => key_chord(chord).map(core::Actuation::of),
        RawInput::KeyHold { key, seconds } => hold_key(key, *seconds).map(core::Actuation::of),
        RawInput::MouseMove { point } => {
            let surface = surface_geometry_with(target, geometry)?;
            let (x, y) = core::normalized_to_surface(point.0, point.1, &surface)?;
            let placement = core::Placement {
                geometry: surface,
                from: core::surface_local((x, y), &surface),
                to: None,
            };
            *placed = Some(placement);
            let impact = mouse_move(CGPoint::new(x, y))?;
            Ok(core::Actuation::at(impact, placement))
        }
        RawInput::Scroll {
            point,
            direction,
            amount,
        } => {
            let Some((nx, ny)) = point else {
                return scroll(None, *direction, *amount).map(core::Actuation::of);
            };
            let surface = surface_geometry_with(target, geometry)?;
            let (x, y) = core::normalized_to_surface(*nx, *ny, &surface)?;
            let placement = core::Placement {
                geometry: surface,
                from: core::surface_local((x, y), &surface),
                to: None,
            };
            *placed = Some(placement);
            let impact = scroll(Some(CGPoint::new(x, y)), *direction, *amount)?;
            Ok(core::Actuation::at(impact, placement))
        }
        RawInput::Drag { from, to } => {
            let surface = surface_geometry_with(target, geometry)?;
            let (fx, fy) = core::normalized_to_surface(from.0, from.1, &surface)?;
            let (tx, ty) = core::normalized_to_surface(to.0, to.1, &surface)?;
            let placement = core::Placement {
                geometry: surface,
                from: core::surface_local((fx, fy), &surface),
                to: Some(core::surface_local((tx, ty), &surface)),
            };
            *placed = Some(placement);
            let impact = drag(CGPoint::new(fx, fy), CGPoint::new(tx, ty))?;
            Ok(core::Actuation::at(impact, placement))
        }
    }
}

struct SendShareable(Retained<SCShareableContent>);
unsafe impl Send for SendShareable {}

struct SendImage(Retained<CGImage>);
unsafe impl Send for SendImage {}

fn sc_error(err: &NSError) -> anyhow::Error {
    let code = err.code();
    if code == SCStreamErrorCode::UserDeclined.0 || code == SCStreamErrorCode::MissingEntitlements.0
    {
        permission_error(Grant::ScreenRecording)
    } else if code == SCStreamErrorCode::NoWindowList.0 {
        core::taxonomy_error(
            core::ERR_NOT_MATCHED,
            "no window found — re-enumerate windows",
        )
    } else {
        anyhow!(
            "screen capture failed (code {code}): {}",
            err.localizedDescription()
        )
    }
}

/// Wait for a completion handler's answer: the handler writes `slot` and signals `semaphore`.
/// `None` means the wait timed out before the handler answered; the caller words its own error.
fn handler_wait<T: Send>(
    slot: &Arc<Mutex<Option<Result<T, anyhow::Error>>>>,
    semaphore: &Arc<DispatchRetained<DispatchSemaphore>>,
    what: &str,
    timeout: Duration,
) -> Result<Option<T>, anyhow::Error> {
    let nanos = i64::try_from(timeout.as_nanos()).unwrap_or(i64::MAX);
    if semaphore.wait(DispatchTime::NOW.time(nanos)) != 0 {
        return Ok(None);
    }
    slot.lock()
        .unwrap_poison()
        .take()
        .ok_or_else(|| anyhow!("{what} handler never invoked"))?
        .map(Some)
}

/// Hand a completion handler its answer and release the waiter. [`contained`] holds both guards,
/// and a failure becomes the value the waiter reads; a late failure is logged at debug.
fn handler_complete<T>(
    slot: &Mutex<Option<Result<T, anyhow::Error>>>,
    semaphore: &DispatchSemaphore,
    what: &str,
    body: impl FnOnce() -> Result<T, anyhow::Error>,
) {
    let outcome = contained(what, body);
    if let Err(e) = &outcome {
        tracing::debug!("computer use: {e:#}");
    }
    *slot.lock().unwrap_poison() = Some(outcome);
    semaphore.signal();
}

fn get_shareable_content() -> Result<Retained<SCShareableContent>, anyhow::Error> {
    let semaphore = Arc::new(DispatchSemaphore::new(0));
    let sem2 = Arc::clone(&semaphore);
    let slot: Arc<Mutex<Option<Result<SendShareable, anyhow::Error>>>> = Arc::new(Mutex::new(None));
    let slot2 = Arc::clone(&slot);
    let block = RcBlock::new(move |content: *mut SCShareableContent, err: *mut NSError| {
        handler_complete(&slot2, &sem2, "shareable content", || {
            if !err.is_null() {
                // SAFETY: `err` is valid for the handler's duration.
                return Err(sc_error(unsafe { &*err }));
            }
            if content.is_null() {
                return Err(anyhow!("no shareable content"));
            }
            // SAFETY: a retained object the handler hands us; `retain` takes ownership past it.
            let content = unsafe { Retained::retain(content) }
                .ok_or_else(|| anyhow!("null shareable content"))?;
            Ok(SendShareable(content))
        });
    });
    // SAFETY: `block` is a live stack block the framework copies for the async call; the wait below
    // keeps it alive. Off-screen windows are included on purpose: they are still nameable surfaces.
    unsafe {
        SCShareableContent::getShareableContentExcludingDesktopWindows_onScreenWindowsOnly_completionHandler(false, false, &block);
    }
    handler_wait::<SendShareable>(
        &slot,
        &semaphore,
        "shareable content",
        Duration::from_secs(5),
    )?
    .ok_or_else(|| anyhow!("timed out waiting for shareable content"))
    .map(|SendShareable(c)| c)
}

/// One still of `filter`, sized through [`core::capture_size`] BEFORE the framework sees it.
/// Callers guarantee [`sck_available`], since messaging a class that only exists from macOS 14 on
/// aborts the process.
fn capture_filter_to_rgba(
    filter: &SCContentFilter,
    px_w: usize,
    px_h: usize,
    ignore_shadows: bool,
    budget: &CaptureBudget,
) -> Result<Capture, anyhow::Error> {
    let (px_w, px_h) = core::capture_size("the target", px_w, px_h)?;
    let (px_w, px_h) = (px_w as usize, px_h as usize);
    let config = unsafe { SCStreamConfiguration::new() };
    // SAFETY: the config setters are ObjC messages against a live object. No source rect is set:
    // SCK interprets one filter-locally and would crop off-content, so `core::crop_rgba` crops
    // instead.
    unsafe {
        config.setWidth(px_w);
        config.setHeight(px_h);
        config.setShowsCursor(false);
        config.setIgnoreShadowsSingleWindow(ignore_shadows);
        config.setIgnoreShadowsDisplay(ignore_shadows);
    }

    let semaphore = Arc::new(DispatchSemaphore::new(0));
    let sem2 = Arc::clone(&semaphore);
    let slot: Arc<Mutex<Option<Result<SendImage, anyhow::Error>>>> = Arc::new(Mutex::new(None));
    let slot2 = Arc::clone(&slot);
    let block = RcBlock::new(move |image: *mut CGImage, err: *mut NSError| {
        handler_complete(&slot2, &sem2, "screenshot", || {
            if !err.is_null() {
                // SAFETY: `err` is valid for the handler's duration.
                return Err(sc_error(unsafe { &*err }));
            }
            if image.is_null() {
                return Err(anyhow!("no image in the screenshot"));
            }
            // SAFETY: a +0 object the handler hands us; `retain` takes ownership past the callback.
            let image = unsafe { Retained::retain(image) }
                .ok_or_else(|| anyhow!("null screenshot image"))?;
            Ok(SendImage(image))
        });
    });
    // SAFETY: filter/config/block are valid; the framework copies the block, the wait keeps it
    // alive.
    unsafe {
        SCScreenshotManager::captureImageWithFilter_configuration_completionHandler(
            filter,
            &config,
            Some(&block),
        );
    }
    let SendImage(image) =
        handler_wait::<SendImage>(&slot, &semaphore, "screenshot", Duration::from_secs(5))?
            .ok_or_else(|| anyhow!("timed out waiting for screenshot"))?;
    capture_image_to_rgba(&image, budget)
}

/// A CGImage as top-down RGBA bytes: the identity transform keeps row order; a CTM flip would not.
/// The buffer is the call's: [`core::capture_size`], charged to `budget`, one copy.
fn capture_image_to_rgba(
    image: &CGImage,
    budget: &CaptureBudget,
) -> Result<Capture, anyhow::Error> {
    let w = CGImage::width(Some(image));
    let h = CGImage::height(Some(image));
    let (px_w, px_h) = core::capture_size("a captured frame", w, h)?;
    let space = CGColorSpace::new_device_rgb()
        .ok_or_else(|| anyhow!("failed to create RGB color space"))?;
    let bitmap_info = CGImageAlphaInfo::PremultipliedLast.0 | CGImageByteOrderInfo::Order32Big.0;
    // SAFETY: sizes/stride are valid; NULL data → CG allocates the buffer.
    let ctx = unsafe {
        CGBitmapContextCreate(
            std::ptr::null_mut(),
            w,
            h,
            8,
            w * 4,
            Some(&space),
            bitmap_info,
        )
    }
    .ok_or_else(|| anyhow!("failed to create bitmap context"))?;
    CGContext::draw_image(
        Some(&ctx),
        CGRect::new(CGPoint::new(0.0, 0.0), CGSize::new(w as f64, h as f64)),
        Some(image),
    );
    let data = CGBitmapContextGetData(Some(&ctx));
    if data.is_null() {
        anyhow::bail!("bitmap context returned no data");
    }
    // SAFETY: `data` points to `w*h*4` bytes owned by the context, copied before the context drops.
    let pixels = unsafe { std::slice::from_raw_parts(data as *const u8, w * h * 4) };
    Capture::from_pixels(budget, "a captured frame", px_w, px_h, pixels)
}

/// The ScreenCaptureKit window an AX window matches: owning process and frame, never a title.
fn find_sc_window(
    content: &SCShareableContent,
    pid: u32,
    title: Option<&str>,
    frame: SurfaceGeometry,
) -> Result<Retained<SCWindow>, anyhow::Error> {
    let near = |window: &SCWindow| {
        // SAFETY: ObjC message against a live SCWindow.
        let f = unsafe { window.frame() };
        (f.origin.x - frame.x).abs() < 2.0
            && (f.origin.y - frame.y).abs() < 2.0
            && (f.size.width - frame.width).abs() < 2.0
            && (f.size.height - frame.height).abs() < 2.0
    };
    let titled = |windows: &[Retained<SCWindow>], title: &str| {
        windows
            .iter()
            .filter(|window| {
                // SAFETY: ObjC message against a live SCWindow.
                unsafe { window.title() }.map(|s| s.to_string()).as_deref() == Some(title)
            })
            .cloned()
            .collect::<Vec<_>>()
    };
    // SAFETY: each call below is an ObjC message against a live object.
    let of_app = unsafe { content.windows() }
        .iter()
        .filter(|window| {
            let owner = unsafe { window.owningApplication() };
            owner.as_ref().map(|a| unsafe { a.processID() } as u32) == Some(pid)
        })
        .collect::<Vec<_>>();
    let of_frame = of_app
        .iter()
        .filter(|window| near(window))
        .cloned()
        .collect::<Vec<_>>();
    // The frame is the window's own truth; a title only breaks a tie, and a surviving tie refuses.
    let matching = match title.filter(|t| !t.is_empty()) {
        Some(title) if !of_frame.is_empty() => {
            let by_title = titled(&of_frame, title);
            if by_title.is_empty() {
                of_frame
            } else {
                by_title
            }
        }
        Some(title) => titled(&of_app, title),
        None => of_frame,
    };
    match matching.as_slice() {
        [only] => Ok(only.clone()),
        [] => Err(core::taxonomy_error(
            core::ERR_SURFACE_GONE,
            format!(
                "{} this target names is not in the capture list — it closed, or the capture \
                 facility does not expose it; enumerate windows again to pick a surface",
                core::window_description("", title.unwrap_or_default())
            ),
        )),
        many => Err(core::taxonomy_error(
            core::ERR_DEGRADED,
            format!(
                "{} windows of the same application match this target's title or frame, so the \
                 capture cannot tell which one to shoot — move or resize one of them, or \
                 screenshot the screen instead",
                many.len()
            ),
        )),
    }
}

/// The AX half of a window still: process, title, frame. A minimized window is refused here.
fn window_capture_facts(
    target: &TargetSpec,
    budget: &core::Budget,
) -> Result<(u32, Option<String>, SurfaceGeometry), anyhow::Error> {
    let (window, app) = resolve_window(target, budget)?;
    budget.check()?;
    let pid = app_pid(&app)?;
    let title = window_title(&window);
    budget.check()?;
    let label = resolved_surface_label(target, &app, title.as_deref())?;
    refuse_minimized(&window)?;
    // `window_frame` checks the budget itself before each of its two reads.
    let frame =
        window_frame(&window, budget).map_err(|_| core::unanswered(&label, "for its frame"))?;
    Ok((pid, title, frame))
}

fn capture_window_blocking(
    target: &TargetSpec,
    budget: &CaptureBudget,
) -> Result<Capture, anyhow::Error> {
    // AX resolves the window (pid, title, frame) first; only that half belongs on the AX thread.
    let lookup = core::Budget::new(core::LIST_BUDGET, "surface lookup", target.describe());
    let (pid, title, frame) =
        with_target(target, move |target| window_capture_facts(target, &lookup))?;
    let content = get_shareable_content()?;
    let sc_window = find_sc_window(&content, pid, title.as_deref(), frame)?;
    // SAFETY: `alloc()` is the fresh allocation consumed by the init.
    let filter = unsafe {
        SCContentFilter::initWithDesktopIndependentWindow(SCContentFilter::alloc(), &sc_window)
    };
    let scale = unsafe { filter.pointPixelScale() } as f64;
    let px_w = (frame.width * scale).round();
    let px_h = (frame.height * scale).round();
    capture_filter_to_rgba(&filter, px_w as usize, px_h as usize, true, budget)
}

/// Composite the active displays at the densest scale into one RGBA buffer, charged to `budget`.
fn capture_screen_blocking(budget: &CaptureBudget) -> Result<Capture, anyhow::Error> {
    let content = get_shareable_content()?;
    // SAFETY: SCK getter is an ObjC message against a live object.
    let displays = unsafe { content.displays() };
    if displays.is_empty() {
        anyhow::bail!("no shareable displays found");
    }
    let empty: Retained<NSArray<SCWindow>> = NSArray::new();
    let mut filters = Vec::with_capacity(displays.len());
    let mut ref_scale: f64 = 0.0;
    for display in &displays {
        // SAFETY: `alloc()` is the fresh allocation consumed by the init.
        let filter = unsafe {
            SCContentFilter::initWithDisplay_excludingWindows(
                SCContentFilter::alloc(),
                &display,
                &empty,
            )
        };
        // SAFETY: ObjC message against a live SCDisplay.
        let f = unsafe { display.frame() };
        ref_scale = ref_scale.max(unsafe { filter.pointPixelScale() } as f64);
        filters.push((
            filter,
            SurfaceGeometry {
                x: f.origin.x,
                y: f.origin.y,
                width: f.size.width,
                height: f.size.height,
            },
        ));
    }
    if ref_scale <= 0.0 {
        anyhow::bail!("no display reported a usable pixel scale");
    }
    let bbox = screen_surface()?;
    let out_w = (bbox.width * ref_scale).round() as usize;
    let out_h = (bbox.height * ref_scale).round() as usize;
    let (out_px_w, out_px_h) = core::capture_size("the virtual desktop", out_w, out_h)?;
    let mut composite = Capture::alloc(budget, "the screen composite", out_px_w, out_px_h)?;
    for (filter, frame) in filters {
        let px_w = (frame.width * ref_scale).round() as usize;
        let px_h = (frame.height * ref_scale).round() as usize;
        let cap = capture_filter_to_rgba(&filter, px_w, px_h, false, budget)?;
        // A display at another size cannot be placed at this scale; refusing beats black.
        if (cap.width as usize, cap.height as usize) != (px_w, px_h) {
            return Err(core::taxonomy_error(
                core::ERR_DEGRADED,
                format!(
                    "a display asked for {px_w}x{px_h} pixels came back at {}x{}, so this \
                     mixed-density arrangement cannot be composited faithfully — screenshot a \
                     window instead, or capture with the display arrangement made uniform",
                    cap.width, cap.height
                ),
            ));
        }
        let dx = ((frame.x - bbox.x) * ref_scale).round();
        let dy = ((frame.y - bbox.y) * ref_scale).round();
        if dx >= 0.0 && dy >= 0.0 {
            core::blit_rgba(
                &mut composite.rgba,
                out_w,
                out_h,
                &cap,
                dx as usize,
                dy as usize,
            );
        }
    }
    Ok(composite)
}

fn capture_blocking(target: &TargetSpec, budget: &CaptureBudget) -> Result<Capture, anyhow::Error> {
    if !sck_available() {
        return Err(screen_capture_needs_14());
    }
    // A window still resolves through AX first, so Accessibility is needed as well.
    if !matches!(target, TargetSpec::Screen) {
        ensure(Grant::Accessibility)?;
    }
    let result = match target {
        TargetSpec::Screen => capture_screen_blocking(budget),
        _ => capture_window_blocking(target, budget),
    };
    // A failed still is diagnosed from the grant, never assumed: a grantless capture asks for it.
    result.map_err(|e| ensure(Grant::ScreenRecording).err().unwrap_or(e))
}

fn capture_available_blocking() -> bool {
    // Preflight only: the boot probe must never put a TCC dialog on the owner's screen.
    sck_available() && Grant::ScreenRecording.held()
}

/// Where a refused element press may synthesise a click: the element's frame, the window's origin.
struct PressPoint {
    frame: (f64, f64, f64, f64),
    origin: (f64, f64),
}

impl PressPoint {
    fn centre(&self) -> ((f64, f64), (f64, f64)) {
        let (x, y, w, h) = self.frame;
        let local = (x + w / 2.0, y + h / 2.0);
        ((self.origin.0 + local.0, self.origin.1 + local.1), local)
    }
}

/// Perform a reference's press: its own `AXPress`, else its `AXOpen`. An element that offers `open`
/// has two further routes when the platform advertises the action then refuses it (Finder's icons
/// answer `kAXErrorAttributeUnsupported`): open the item, or double click it.
fn press_element(
    element: &AXUIElement,
    window: &AXUIElement,
    point: Option<&PressPoint>,
    surface: &str,
    budget: &core::Budget,
) -> Result<Impact, anyhow::Error> {
    let names = raw_action_names(element).map_err(|e| ax_error(e, "read element actions"))?;
    let Some(names) = names else {
        return Err(core::taxonomy_error(
            core::ERR_DEGRADED,
            "the accessibility API answered without usable action names for this element — act \
             on it by coordinates instead of by ref",
        ));
    };
    let open_capable = names.iter().any(|a| a == AX_OPEN);
    let press_capable = names.iter().any(|a| a == AX_PRESS);
    if !open_capable && !press_capable {
        let available = action_list(&names);
        return Err(core::taxonomy_error(
            core::ERR_UNSUPPORTED,
            format!(
                "element has no press/open action; available actions: {available} — click it by \
                 coordinates instead"
            ),
        ));
    }
    for (advertised, action, label) in [
        (press_capable, AX_PRESS, "press"),
        (open_capable, AX_OPEN, "open"),
    ] {
        if !advertised {
            continue;
        }
        // SAFETY: the action was verified to be one this element advertises.
        let err = unsafe { element.perform_action(&axc(action)) };
        if !unsupported_action(err) {
            return map_action_err(err, label);
        }
    }
    // Only an open-capable element has a further route: a refused press keeps the refusal below.
    if open_capable {
        if open_pointed_at(element) {
            return Ok(Impact::DoneWith(
                "the element refused its own action, so the item it points at was opened"
                    .to_string(),
            ));
        }
        if let Some(point) = point {
            ensure(Grant::Input)?;
            bring_window_forward(window, surface, budget)?;
            let ((x, y), local) = point.centre();
            click(CGPoint::new(x, y), MouseButton::Left, true, &[])?;
            // A synthesised click is a point action: the element's centre in the surface's points.
            let placed = match window_frame(window, budget) {
                Ok(frame) => core::placed_point(local, &frame),
                Err(_) => format!(
                    "({:.1}, {:.1}) of the surface, whose size could not be read",
                    local.0, local.1
                ),
            };
            return Ok(Impact::DoneWith(format!(
                "the element refused its own action, so it was double clicked at {placed}"
            )));
        }
    }
    let available = action_list(&names);
    Err(core::taxonomy_error(
        core::ERR_UNSUPPORTED,
        format!(
            "the element advertises {available} but the accessibility API refused it — click it \
             by coordinates instead"
        ),
    ))
}

fn action_list(names: &[String]) -> String {
    names
        .iter()
        .map(|a| normalize_action_name(a))
        .collect::<Vec<_>>()
        .join(", ")
}

fn unsupported_action(err: AXError) -> bool {
    matches!(
        err,
        AXError::AttributeUnsupported | AXError::ActionUnsupported
    )
}

/// Open the item an element points at when its own action was refused: the link is the item itself.
fn open_pointed_at(element: &AXUIElement) -> bool {
    let Some(value) = attribute_value(element, &axc(AX_URL)).ok() else {
        return false;
    };
    let text = if let Some(url) = value.downcast_ref::<CFURL>() {
        url.string().to_string()
    } else if let Some(text) = value.downcast_ref::<CFString>() {
        text.to_string()
    } else {
        return false;
    };
    NSURL::URLWithString(&NSString::from_str(&text))
        .is_some_and(|url| NSWorkspace::sharedWorkspace().openURL(&url))
}

fn set_element_value(element: &AXUIElement, text: &str) -> Result<Impact, anyhow::Error> {
    let role = attribute_name(element, &axc(AX_ROLE)).unwrap_or_default();
    let subrole = attribute_name(element, &axc(AX_SUBROLE));
    if is_secure_field(&role, subrole.as_deref()) {
        return Err(core::taxonomy_error(
            core::ERR_UNSUPPORTED,
            "element is a secure text field — SetValue refused (use click by ref then type)",
        ));
    }
    let cf: CFRetained<CFType> = CFRetained::from(CFString::from_str(text));
    // SAFETY: `cf` is a valid CFString (a CFType).
    let err = unsafe { element.set_attribute_value(&axc(AX_VALUE), &cf) };
    if unsupported_action(err) {
        return Err(core::taxonomy_error(
            core::ERR_UNSUPPORTED,
            "set value — element does not support SetValue; use click by ref then type without ref",
        ));
    }
    map_action_err(err, "set value")
}

fn act_on_element_blocking(
    target: &TargetSpec,
    locator: &Locator,
    act: &ElementAct,
) -> Result<Impact, anyhow::Error> {
    // One clock for the whole call: resolution, the surface reads, the walk and the action.
    let mut budget = core::Budget::new(core::ACT_BUDGET, "element action", target.describe());
    let (window, app) = resolve_window(target, &budget)?;
    budget.check()?;
    let app_name = resolved_app_name(target, &app)?;
    // The header title is a name, not a label: read past the cap so a cut is counted.
    let title = attribute_text(&window, &axc(AX_TITLE), core::MAX_NAME_CHARS);
    let label = core::name_surface(&mut budget, &app_name, title.as_deref());
    let origin =
        window_origin(&window).map_err(|_| core::unanswered(&label, "for its position"))?;
    let (root, handles, _truncation) = build_tree(&window, origin, &budget)?;
    // The ref is acted on only if it is still what the caller saw: same kind, name and place.
    let (matched, confirmed) = core::resolve_locator_confirmed(&root, locator)?;
    let element = &handles[core::pre_order_index(&root, matched)];
    // The element's own frame for a pointer double click: tree frames are window-relative.
    let point = matched.frame.map(|frame| PressPoint { frame, origin });
    let impact = match act {
        ElementAct::Press => press_element(element, &window, point.as_ref(), &label, &budget),
        ElementAct::SetValue { text } => set_element_value(element, text),
        ElementAct::ShowMenu => {
            let has_show_menu = raw_action_names(element)
                .ok()
                .flatten()
                .is_some_and(|names| names.iter().any(|name| name == AX_SHOW_MENU));
            if !has_show_menu {
                return Err(core::taxonomy_error(
                    core::ERR_UNSUPPORTED,
                    "element has no show-menu action — act on it by coordinates",
                ));
            }
            // SAFETY: AXShowMenu was just read from the element's own action list.
            let err = unsafe { element.perform_action(&axc(AX_SHOW_MENU)) };
            map_action_err(err, "show the element's menu")
        }
    }?;
    Ok(core::impact_note(impact, confirmed.note(locator)))
}

/// Map an AX action's result onto the outcome owed; `CannotComplete` is the middle outcome.
fn map_action_err(err: AXError, ctx: &str) -> Result<Impact, anyhow::Error> {
    match err {
        AXError::Success => Ok(Impact::Done),
        AXError::InvalidUIElement => Err(core::taxonomy_error(
            core::ERR_STALE_ELEMENT,
            format!("{ctx} — window closed or changed — re-enumerate"),
        )),
        AXError::APIDisabled => Err(permission_error(Grant::Accessibility)),
        AXError::CannotComplete => Ok(Impact::Unconfirmed(format!(
            "{ctx} — the application did not confirm the accessibility action, which may already \
             have been performed"
        ))),
        _ => Err(anyhow!("AX error {err:?} while {ctx}")),
    }
}

/// A window-relative element frame's centre in normalized 0-1000 surface coordinates.
fn normalized_center(
    frame: (f64, f64, f64, f64),
    surface: &SurfaceGeometry,
) -> Result<(f64, f64), anyhow::Error> {
    let (x, y, w, h) = frame;
    if !x.is_finite()
        || !y.is_finite()
        || !w.is_finite()
        || !h.is_finite()
        || surface.width <= 0.0
        || surface.height <= 0.0
    {
        anyhow::bail!("element frame or surface geometry is invalid");
    }
    Ok((
        ((x + w / 2.0) / surface.width * core::NORMALIZED_MAX).clamp(0.0, core::NORMALIZED_MAX),
        ((y + h / 2.0) / surface.height * core::NORMALIZED_MAX).clamp(0.0, core::NORMALIZED_MAX),
    ))
}

fn element_center_blocking(
    target: &TargetSpec,
    locator: &Locator,
) -> Result<(f64, f64), anyhow::Error> {
    let mut budget = core::Budget::new(core::ACT_BUDGET, "element position", target.describe());
    let (window, app) = resolve_window(target, &budget)?;
    budget.check()?;
    let app_name = resolved_app_name(target, &app)?;
    let title = attribute_text(&window, &axc(AX_TITLE), core::MAX_NAME_CHARS);
    let label = core::name_surface(&mut budget, &app_name, title.as_deref());
    let origin =
        window_origin(&window).map_err(|_| core::unanswered(&label, "for its position"))?;
    let surface =
        window_frame(&window, &budget).map_err(|_| core::unanswered(&label, "for its frame"))?;
    let (root, _handles, _truncation) = build_tree(&window, origin, &budget)?;
    let (matched, _confirmed) = core::resolve_locator_confirmed(&root, locator)?;
    let frame = matched.frame.ok_or_else(|| {
        core::taxonomy_error(
            core::ERR_UNSUPPORTED,
            "the element reports no frame — act on it another way",
        )
    })?;
    normalized_center(frame, &surface)
}

fn attribute_settable(el: &AXUIElement, attr: &CFString) -> bool {
    let mut settable: u8 = 0;
    // SAFETY: `settable` is valid storage for the Boolean the binding writes.
    let err = unsafe {
        el.is_attribute_settable(attr, std::ptr::NonNull::new(&raw mut settable).unwrap())
    };
    err == AXError::Success && settable != 0
}

fn set_ax_attribute(
    element: &AXUIElement,
    attr: &'static str,
    value: &CFType,
    ctx: &str,
) -> Result<Impact, anyhow::Error> {
    // SAFETY: `value` is a live CF object of the type `attr` expects.
    let err = unsafe { element.set_attribute_value(&axc(attr), value) };
    map_action_err(err, ctx)
}

fn ax_point_value(point: CGPoint) -> Result<CFRetained<CFType>, anyhow::Error> {
    let mut point = point;
    // SAFETY: `point` is a valid CGPoint and AXValue::new copies it.
    let value = unsafe {
        AXValue::new(
            AXValueType::CGPoint,
            std::ptr::NonNull::new(&raw mut point)
                .unwrap()
                .cast::<std::ffi::c_void>(),
        )
    }
    .ok_or_else(|| anyhow!("failed to encode a window position"))?;
    Ok(CFRetained::from(value))
}

fn ax_size_value(size: CGSize) -> Result<CFRetained<CFType>, anyhow::Error> {
    let mut size = size;
    // SAFETY: `size` is a valid CGSize and AXValue::new copies it.
    let value = unsafe {
        AXValue::new(
            AXValueType::CGSize,
            std::ptr::NonNull::new(&raw mut size)
                .unwrap()
                .cast::<std::ffi::c_void>(),
        )
    }
    .ok_or_else(|| anyhow!("failed to encode a window size"))?;
    Ok(CFRetained::from(value))
}

fn find_descendant_with_subrole(
    element: &AXUIElement,
    subrole: &str,
    depth: usize,
) -> Option<CFRetained<AXUIElement>> {
    if depth == 0 {
        return None;
    }
    for child in attribute_children(element) {
        if attribute_name(&child, &axc(AX_SUBROLE)).as_deref() == Some(subrole) {
            return Some(child);
        }
        if let Some(found) = find_descendant_with_subrole(&child, subrole, depth - 1) {
            return Some(found);
        }
    }
    None
}

fn window_button(
    window: &AXUIElement,
    attr: &'static str,
    subrole: &str,
) -> Option<CFRetained<AXUIElement>> {
    attribute_value(window, &axc(attr))
        .ok()
        .and_then(|value| value.downcast::<AXUIElement>().ok())
        .or_else(|| find_descendant_with_subrole(window, subrole, 4))
}

fn press_window_button(
    window: &AXUIElement,
    attr: &'static str,
    subrole: &str,
    ctx: &str,
) -> Result<Impact, anyhow::Error> {
    let button = window_button(window, attr, subrole).ok_or_else(|| {
        core::taxonomy_error(
            core::ERR_UNSUPPORTED,
            format!("{ctx} — the window exposes no {subrole} button"),
        )
    })?;
    // SAFETY: `button` is a live AXUIElement read from the window.
    let err = unsafe { button.perform_action(&axc(AX_PRESS)) };
    map_action_err(err, ctx)
}

/// Whether a window's frame fills a display's visible area: the signature of a zoomed window.
/// macOS exposes no accessibility attribute for the zoom state, so the frame is compared against
/// the display bounds with allowances for the menu bar and dock.
fn window_looks_maximized(frame: &SurfaceGeometry) -> bool {
    let near = |a: f64, b: f64, tolerance: f64| (a - b).abs() <= tolerance;
    active_display_ids().into_iter().any(|id| {
        let bounds = CGDisplayBounds(id);
        let (sx, sy) = (bounds.origin.x, bounds.origin.y);
        let (sw, sh) = (bounds.size.width, bounds.size.height);
        near(frame.width, sw, 4.0)
            && near(frame.x, sx, 4.0)
            && frame.y >= sy
            && frame.y <= sy + 60.0
            && frame.y + frame.height >= sy + sh - 140.0
    })
}

/// Whether a window's frame covers a whole display: the signature of native full screen, which
/// unlike zoom reaches the display's bottom. macOS 26 reports a native full-screen frame inset by
/// the menu bar at the top (0, 33, 1512, 949 on a 0, 0, 1512, 982 display), so the top may sit
/// within the menu-bar strip while the width and bottom must match the display.
fn window_fills_display(frame: &SurfaceGeometry) -> bool {
    let near = |a: f64, b: f64| (a - b).abs() <= 4.0;
    active_display_ids().into_iter().any(|id| {
        let bounds = CGDisplayBounds(id);
        let (sx, sy) = (bounds.origin.x, bounds.origin.y);
        let (sw, sh) = (bounds.size.width, bounds.size.height);
        near(frame.x, sx)
            && near(frame.width, sw)
            && frame.y >= sy
            && frame.y <= sy + 60.0
            && near(frame.y + frame.height, sy + sh)
    })
}

/// Poll `probe` until `done` holds on two consecutive polls: the zoom and full-screen transitions
/// animate, so one read mid-transition can satisfy the predicate before the window settles.
/// Returns whether the state held and the last value read.
fn poll_settled<T>(
    budget: &core::Budget,
    mut probe: impl FnMut() -> Option<T>,
    mut done: impl FnMut(&T) -> bool,
) -> (bool, Option<T>) {
    let mut last = None;
    let mut held = false;
    for attempt in 0..core::WINDOW_SETTLE_ATTEMPTS {
        if attempt > 0 {
            std::thread::sleep(core::WINDOW_SETTLE);
        }
        if budget.check().is_err() {
            break;
        }
        match probe() {
            Some(value) => {
                let matches = done(&value);
                if matches && held {
                    return (true, Some(value));
                }
                held = matches;
                last = Some(value);
            }
            None => held = false,
        }
    }
    (false, last)
}

/// Poll a window's frame until `done` holds twice in a row; returns whether it held and the last
/// frame read.
fn wait_for_frame(
    window: &AXUIElement,
    budget: &core::Budget,
    done: impl Fn(&SurfaceGeometry) -> bool,
) -> (bool, Option<SurfaceGeometry>) {
    poll_settled(budget, || window_frame(window, budget).ok(), done)
}

/// Poll until `settled` holds twice in a row or the settle budget runs out.
fn wait_for_settle(budget: &core::Budget, mut settled: impl FnMut() -> bool) {
    poll_settled(budget, || Some(settled()), |ok| *ok);
}

/// Press the zoom button and confirm the window's frame reaches `done`: the press only requests
/// the transition, and an app can accept it without resizing.
fn press_zoom_and_confirm(
    window: &AXUIElement,
    budget: &core::Budget,
    ctx: &str,
    done: impl Fn(&SurfaceGeometry) -> bool,
) -> Result<Impact, anyhow::Error> {
    let impact = press_window_button(window, AX_ZOOM_BUTTON, AX_ZOOM_BUTTON, ctx)?;
    if let Impact::Unconfirmed(detail) = impact {
        return Ok(Impact::Unconfirmed(detail));
    }
    let (confirmed, frame) = wait_for_frame(window, budget, done);
    if confirmed {
        return Ok(Impact::Done);
    }
    Ok(Impact::Unconfirmed(match frame {
        Some(frame) => format!(
            "{ctx}: the zoom button press was sent but the window did not reach the requested \
             state — its frame is {}x{} at ({}, {})",
            frame.width, frame.height, frame.x, frame.y
        ),
        None => format!(
            "{ctx}: the zoom button press was sent but the window's frame could not be read back \
             to confirm it"
        ),
    }))
}

fn restore_window_blocking(
    window: &AXUIElement,
    label: &str,
    budget: &core::Budget,
) -> Result<Impact, anyhow::Error> {
    let mut impact = set_ax_attribute(
        window,
        AX_MINIMIZED,
        CFBoolean::new(false),
        &format!("restore {label}"),
    )?;
    let before = window_frame(window, budget).ok();
    if attribute_bool(window, &axc(AX_FULL_SCREEN)) == Some(true)
        && attribute_settable(window, &axc(AX_FULL_SCREEN))
    {
        // The AXFullScreen flag can also be set on a zoomed window: only a frame covering the
        // whole display is native full screen, and an unreadable frame proves nothing.
        let native_full_screen = before.as_ref().is_some_and(window_fills_display);
        let full = set_ax_attribute(
            window,
            AX_FULL_SCREEN,
            CFBoolean::new(false),
            &format!("leave full screen for {label}"),
        )?;
        if let Impact::Unconfirmed(detail) = &full {
            return Ok(Impact::Unconfirmed(detail.clone()));
        }
        // Leaving full screen animates: wait for the flag to clear and the frame to stop covering
        // the display before judging whether the window is still zoomed.
        wait_for_settle(budget, || {
            attribute_bool(window, &axc(AX_FULL_SCREEN)) != Some(true)
                && window_frame(window, budget).is_ok_and(|frame| !window_fills_display(&frame))
        });
        if native_full_screen {
            impact = core::impact_note(impact, "left full screen".to_string());
        }
    }
    // A window that still fills its display is zoomed — either it was zoomed before entering full
    // screen, or leaving full screen returned it to a zoomed frame.
    if window_frame(window, budget).is_ok_and(|frame| window_looks_maximized(&frame)) {
        let unzoom = press_zoom_and_confirm(
            window,
            budget,
            &format!("restore {label} from maximized"),
            |frame| !window_looks_maximized(frame),
        )?;
        if let Impact::Unconfirmed(detail) = unzoom {
            return Ok(Impact::Unconfirmed(detail));
        }
        impact = core::impact_note(impact, "left maximized".to_string());
    }
    Ok(impact)
}

fn window_manage_blocking(target: &TargetSpec, op: &WindowOp) -> Result<Impact, anyhow::Error> {
    let mut budget = core::Budget::new(core::ACT_BUDGET, "window management", target.describe());
    let (window, app) = resolve_window(target, &budget)?;
    budget.check()?;
    let app_name = resolved_app_name(target, &app)?;
    let title = attribute_text(&window, &axc(AX_TITLE), core::MAX_NAME_CHARS);
    let label = core::name_surface(&mut budget, &app_name, title.as_deref());
    match op {
        WindowOp::Minimize => set_ax_attribute(
            &window,
            AX_MINIMIZED,
            CFBoolean::new(true),
            &format!("minimize {label}"),
        ),
        WindowOp::Maximize => {
            // The zoom button toggles: pressing it on a window already filling its display would
            // un-maximize it instead.
            if window_frame(&window, &budget).is_ok_and(|frame| window_looks_maximized(&frame)) {
                return Ok(Impact::Done);
            }
            press_zoom_and_confirm(
                &window,
                &budget,
                &format!("maximize {label}"),
                window_looks_maximized,
            )
        }
        WindowOp::Restore => restore_window_blocking(&window, &label, &budget),
        WindowOp::Move {
            x,
            y,
            width,
            height,
        } => {
            let (x, y) = (*x, *y);
            if !x.is_finite() || !y.is_finite() {
                anyhow::bail!("window move position ({x}, {y}) is invalid");
            }
            if let (Some(width), Some(height)) = (width, height)
                && (!width.is_finite() || !height.is_finite() || *width <= 0.0 || *height <= 0.0)
            {
                anyhow::bail!(
                    "window move size ({width}, {height}) is invalid — width and height must be \
                     positive"
                );
            }
            let position = ax_point_value(CGPoint::new(x, y))?;
            let moved =
                set_ax_attribute(&window, AX_POSITION, &position, &format!("move {label}"))?;
            let sized = match (width, height) {
                (Some(width), Some(height)) => {
                    let size = ax_size_value(CGSize::new(*width, *height))?;
                    match set_ax_attribute(&window, AX_SIZE, &size, &format!("resize {label}")) {
                        Ok(impact) => impact,
                        Err(e) => {
                            return Ok(Impact::Unconfirmed(format!(
                                "the window position was set to ({x}, {y}) but resizing it to \
                                 {width}x{height} failed: {e}"
                            )));
                        }
                    }
                }
                _ => Impact::Done,
            };
            match (moved, sized) {
                (Impact::Unconfirmed(detail), _) | (_, Impact::Unconfirmed(detail)) => {
                    Ok(Impact::Unconfirmed(detail))
                }
                _ => Ok(Impact::Done),
            }
        }
        WindowOp::Close => press_window_button(
            &window,
            AX_CLOSE_BUTTON,
            AX_CLOSE_BUTTON,
            &format!("close {label}"),
        ),
    }
}

fn menu_app(
    target: &TargetSpec,
    budget: &core::Budget,
) -> Result<(CFRetained<AXUIElement>, String), anyhow::Error> {
    budget.check()?;
    let app = match target {
        TargetSpec::Focused => frontmost_app()?,
        TargetSpec::App { app_pid, app_name }
        | TargetSpec::Window {
            app_pid, app_name, ..
        } => app_element(*app_pid, app_name)?,
        TargetSpec::Screen => return Err(core::screen_act_error()),
    };
    let pid = app_pid(&app)?;
    ensure_ax_thread(pid)?;
    budget.check()?;
    let name = resolved_app_name(target, &app)?;
    Ok((app, name))
}

/// The AXMenu child of a menu item, if it exposes one.
fn find_submenu(
    item: &AXUIElement,
    budget: &core::Budget,
) -> Result<Option<CFRetained<AXUIElement>>, anyhow::Error> {
    budget.check()?;
    for child in attribute_children(item) {
        budget.check()?;
        let role = attribute_name(&child, &axc(AX_ROLE)).unwrap_or_default();
        if role.eq_ignore_ascii_case(AX_MENU) {
            return Ok(Some(child));
        }
    }
    Ok(None)
}

/// Poll `check` until it holds or the attempts run out: the budget is checked before every poll
/// and an error propagates instead of being retried.
fn poll_until(
    budget: &core::Budget,
    attempts: usize,
    pause: Duration,
    mut check: impl FnMut() -> anyhow::Result<bool>,
) -> anyhow::Result<bool> {
    for attempt in 0..attempts {
        if attempt > 0 {
            std::thread::sleep(pause);
        }
        budget.check()?;
        if check()? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Poll briefly for an opened item's AXMenu child: some apps realize a submenu only once the item
/// opens.
fn wait_for_submenu(
    item: &AXUIElement,
    budget: &core::Budget,
) -> Result<Option<CFRetained<AXUIElement>>, anyhow::Error> {
    let mut found = None;
    poll_until(
        budget,
        core::SUBMENU_POLL_ATTEMPTS,
        core::SUBMENU_POLL,
        || {
            found = find_submenu(item, budget)?;
            Ok(found.is_some())
        },
    )?;
    Ok(found)
}

/// Poll briefly for an opened AXMenu to realize its items: some apps populate a menu only once it
/// opens.
fn wait_for_menu_items(menu: &AXUIElement, budget: &core::Budget) -> Result<(), anyhow::Error> {
    poll_until(
        budget,
        core::SUBMENU_POLL_ATTEMPTS,
        core::SUBMENU_POLL,
        || Ok(!attribute_children(menu).is_empty()),
    )?;
    Ok(())
}

fn menu_blocking(target: &TargetSpec, path: &[String]) -> Result<Impact, anyhow::Error> {
    if path.is_empty() {
        anyhow::bail!("menu path is empty");
    }
    let budget = core::Budget::new(core::ACT_BUDGET, "menu navigation", target.describe());
    let (app, app_name) = menu_app(target, &budget)?;
    budget.check()?;
    let menu_bar = attribute_value(&app, &axc(AX_MENU_BAR))
        .map_err(|e| ax_error(e, format!("read the menu bar of {app_name}")))?;
    let mut current = menu_bar.downcast::<AXUIElement>().map_err(|_| {
        core::taxonomy_error(
            core::ERR_NOT_MATCHED,
            format!("{app_name} exposes no accessibility menu bar"),
        )
    })?;
    let last = path.len() - 1;
    for (index, wanted) in path.iter().enumerate() {
        budget.check()?;
        let wanted = wanted.trim();
        let mut matched = None;
        let mut available = Vec::new();
        for child in attribute_children(&current) {
            let title = attribute_text(&child, &axc(AX_TITLE), core::MAX_NAME_CHARS)
                .map(|title| title.trim().to_string())
                .filter(|title| !title.is_empty());
            if let Some(title) = &title {
                if title.eq_ignore_ascii_case(wanted) && matched.is_none() {
                    matched = Some(child);
                    continue;
                }
                available.push(title.clone());
            }
        }
        let Some(item) = matched else {
            let where_ = if index == 0 {
                app_name.clone()
            } else {
                format!("{} in {app_name}", path[..index].join(" > "))
            };
            return Err(core::taxonomy_error(
                core::ERR_NOT_MATCHED,
                format!(
                    "no menu item '{wanted}' under {where_} — available: {}",
                    if available.is_empty() {
                        "(none)".to_string()
                    } else {
                        available.join(", ")
                    }
                ),
            ));
        };
        budget.check()?;
        let mut submenu = if index == last {
            None
        } else {
            find_submenu(&item, &budget)?
        };
        // An intermediate item is pressed only when it is known to open a submenu: a malformed
        // path must never activate a leaf. A top-level menu bar item only opens its menu, so it is
        // pressed even before its submenu is realized; a nested item without an AXMenu child
        // cannot be told from a leaf without activating it, so the path is refused instead.
        if index != last && index > 0 && submenu.is_none() {
            return Err(core::taxonomy_error(
                core::ERR_NOT_MATCHED,
                format!(
                    "menu item '{wanted}' does not expose a submenu without being activated — the \
                     path could not be resolved past it; nothing was chosen, so open the menu and \
                     pass the path it reveals"
                ),
            ));
        }
        // SAFETY: `item` is a live AXUIElement read from the menu bar.
        let err = unsafe { item.perform_action(&axc(AX_PRESS)) };
        let impact = map_action_err(err, &format!("open menu item '{wanted}'"))?;
        if index == last {
            return Ok(impact);
        }
        if let Impact::Unconfirmed(detail) = impact {
            return Ok(Impact::Unconfirmed(detail));
        }
        if submenu.is_none() {
            // macOS exposes no non-activating "has submenu" flag: some apps realize a submenu
            // only once the item opens, so its AXMenu is awaited here.
            submenu = wait_for_submenu(&item, &budget)?;
        }
        let Some(submenu) = submenu else {
            return Err(core::taxonomy_error(
                core::ERR_NOT_MATCHED,
                format!(
                    "menu item '{wanted}' has no submenu — the path continues past a leaf item"
                ),
            ));
        };
        if attribute_children(&submenu).is_empty() {
            wait_for_menu_items(&submenu, &budget)?;
        }
        current = submenu;
    }
    unreachable!("the path is non-empty and returns on its last item")
}

fn find_app_bundle(dir: &Path, needle: &str, depth: usize) -> Option<PathBuf> {
    let mut subdirs = Vec::new();
    for entry in std::fs::read_dir(dir).ok()?.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let file_name = entry.file_name();
        let file_name = file_name.to_string_lossy();
        if let Some(stem) = file_name.strip_suffix(".app") {
            if stem.to_lowercase() == needle {
                return Some(path);
            }
            continue;
        }
        if depth > 0 && !file_name.starts_with('.') {
            subdirs.push(path);
        }
    }
    subdirs
        .into_iter()
        .find_map(|subdir| find_app_bundle(&subdir, needle, depth - 1))
}

fn app_bundle_path_by_name(name: &str) -> Option<PathBuf> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return None;
    }
    let direct = Path::new(trimmed);
    if direct.is_dir() {
        return Some(direct.to_path_buf());
    }
    let stem = trimmed.strip_suffix(".app").unwrap_or(trimmed);
    let needle = stem.to_lowercase();
    let mut roots = vec![
        PathBuf::from("/Applications"),
        PathBuf::from("/System/Applications"),
        PathBuf::from("/System/Library/CoreServices"),
        PathBuf::from("/System/Library/CoreServices/Applications"),
    ];
    if let Some(home) = std::env::var_os("HOME") {
        roots.push(PathBuf::from(home).join("Applications"));
    }
    roots
        .into_iter()
        .find_map(|root| find_app_bundle(&root, &needle, 2))
}

fn app_bundle_url(workspace: &NSWorkspace, name: &str) -> Option<Retained<NSURL>> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return None;
    }
    let id = NSString::from_str(trimmed.strip_suffix(".app").unwrap_or(trimmed));
    if let Some(url) = workspace.URLForApplicationWithBundleIdentifier(&id) {
        return Some(url);
    }
    let path = app_bundle_path_by_name(trimmed)?;
    let ns_path = NSString::from_str(&path.to_string_lossy());
    Some(NSURL::fileURLWithPath(&ns_path))
}

fn launch_app_blocking(name: &str) -> Result<AppInfo, anyhow::Error> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err(core::taxonomy_error(
            core::ERR_NOT_MATCHED,
            "no application name was given",
        ));
    }
    let workspace = NSWorkspace::sharedWorkspace();
    let url = app_bundle_url(&workspace, trimmed).ok_or_else(|| {
        core::taxonomy_error(
            core::ERR_NOT_MATCHED,
            format!(
                "no application named '{trimmed}' was found — check the name or list apps/windows"
            ),
        )
    })?;
    let bundle_name = url
        .lastPathComponent()
        .map(|name| name.to_string())
        .map(|name| name.strip_suffix(".app").unwrap_or(&name).to_string())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| trimmed.to_string());
    let config = NSWorkspaceOpenConfiguration::configuration();
    config.setActivates(true);
    // The answer comes back on AppKit's concurrent queue: a headless daemon has no main run loop,
    // and NSWorkspace's cached running-application list never turns over without one, so the
    // completion handler is the only live report of what the launch produced.
    let semaphore = Arc::new(DispatchSemaphore::new(0));
    let sem2 = Arc::clone(&semaphore);
    let slot: Arc<Mutex<Option<Result<LaunchedApp, anyhow::Error>>>> = Arc::new(Mutex::new(None));
    let slot2 = Arc::clone(&slot);
    let requested = trimmed.to_string();
    let fallback_name = bundle_name;
    let block = RcBlock::new(move |app: *mut NSRunningApplication, err: *mut NSError| {
        handler_complete(&slot2, &sem2, "launch", || {
            if !err.is_null() {
                // SAFETY: `err` is valid for the handler's duration.
                let err = unsafe { &*err };
                return Err(core::taxonomy_error(
                    core::ERR_DEGRADED,
                    format!(
                        "the launch request for '{requested}' failed: {}",
                        err.localizedDescription()
                    ),
                ));
            }
            if app.is_null() {
                return Err(anyhow!("the launch reported no application"));
            }
            // SAFETY: `app` is a live object for the handler's duration.
            let app = unsafe { &*app };
            let pid = u32::try_from(app.processIdentifier())
                .map_err(|_| anyhow!("the launched application reported no process id"))?;
            let name = app
                .localizedName()
                .map(|name| name.to_string())
                .filter(|name| !name.is_empty())
                .unwrap_or_else(|| fallback_name.clone());
            Ok(LaunchedApp(pid, name))
        });
    });
    // SAFETY: `url`, `config` and `block` are valid; the framework copies the block and the wait
    // below keeps it alive.
    workspace.openApplicationAtURL_configuration_completionHandler(&url, &config, Some(&block));
    let timeout = core::LAUNCH_POLL * core::LAUNCH_POLL_ATTEMPTS as u32;
    let Some(LaunchedApp(pid, name)) =
        handler_wait::<LaunchedApp>(&slot, &semaphore, "launch", timeout)?
    else {
        return Err(core::taxonomy_error(
            core::ERR_DEGRADED,
            format!(
                "the launch request for '{trimmed}' did not report a launched application within \
                 {:.0}s — it may still be starting; check apps or windows",
                timeout.as_secs_f64()
            ),
        ));
    };
    Ok(AppInfo {
        pid: Some(pid),
        name,
    })
}

/// The launched application's process id and current name, from the launch completion handler.
struct LaunchedApp(u32, String);

fn find_running_application(app: &AppInfo) -> Option<Retained<NSRunningApplication>> {
    match app.pid {
        Some(pid) => running_application(pid),
        None => running_app_pid(&app.name).and_then(running_application),
    }
}

fn activate_app_blocking(app: &AppInfo) -> Result<Impact, anyhow::Error> {
    let running = find_running_application(app)
        .ok_or_else(|| core::app_absent(&app.name, core::AppAbsence::Quit))?;
    // A hidden application stays hidden for an activation request, so unhide first.
    let _ = running.unhide();
    if !running.activateWithOptions(NSApplicationActivationOptions::ActivateAllWindows) {
        return Ok(Impact::Unconfirmed(format!(
            "the system refused the activation request for '{}' — another application may hold \
             the foreground, or the application may be leaving",
            app.name
        )));
    }
    // Activation is asynchronous: confirm the application actually came to the front instead of
    // reporting a switch the user never sees.
    let pid = u32::try_from(running.processIdentifier()).ok();
    let budget = core::Budget::new(core::ACT_BUDGET, "activate an application", &app.name);
    let arrived = poll_until(
        &budget,
        core::WINDOW_SETTLE_ATTEMPTS,
        core::WINDOW_SETTLE,
        || Ok(pid.is_some_and(|pid| frontmost_pid() == Some(pid))),
    )?;
    if arrived {
        Ok(Impact::Done)
    } else {
        Ok(Impact::Unconfirmed(format!(
            "the activation request for '{}' was accepted but the application did not come to \
             the front",
            app.name
        )))
    }
}

fn session_flag(dict: &CFDictionary<CFString, CFType>, key: &str) -> Option<bool> {
    let key = CFString::from_str(key);
    let value = dict.get(&key)?;
    Some(value.downcast_ref::<CFBoolean>()?.value())
}

fn desktop_unavailable_blocking() -> Option<String> {
    let Some(dict) = objc2_core_graphics::CGSessionCopyCurrentDictionary() else {
        return Some(
            "this process has no window-server session — there is no desktop to read or drive"
                .to_string(),
        );
    };
    let dict = string_keyed(&dict);
    if session_flag(dict, "kCGSSessionOnConsoleKey") == Some(false) {
        return Some(
            "another logged-in user is on this Mac's screen — this session is not on the console"
                .to_string(),
        );
    }
    if session_flag(dict, "CGSSessionScreenIsLocked") == Some(true) {
        return Some("the screen is locked".to_string());
    }
    None
}

#[async_trait::async_trait]
impl Backend for MacOsBackend {
    fn is_supported(&self) -> bool {
        // macOS 14 is the floor, so the capability itself is always present.
        true
    }

    /// No dictionary or an unreadable one falls to [`desktop_unavailable_blocking`].
    async fn desktop_unavailable(&self) -> Option<String> {
        with_platform("read the session state", || {
            Ok(desktop_unavailable_blocking())
        })
        .ok()
        .flatten()
    }

    /// The Space question: a window on a Space no display shows refuses a still and a point action.
    async fn off_active_desktop(&self, target: &TargetSpec) -> Option<bool> {
        let budget = core::Budget::new(core::LIST_BUDGET, "surface lookup", target.describe());
        with_platform("read the window's desktop", || {
            Ok(off_active_desktop_blocking(target, &budget))
        })
        .ok()
        .flatten()
    }

    async fn capture_available(&self) -> bool {
        // A probe that cannot answer counts as "no"; the capture attempt carries the diagnosis.
        with_platform("probe capture", || Ok(capture_available_blocking())).unwrap_or_else(|e| {
            tracing::warn!("computer use: {e:#}");
            false
        })
    }

    /// The diagnosis for an unavailable capture: a raised exception *becomes* the answer.
    fn capture_unavailable_error(&self) -> anyhow::Error {
        catching_foreign("diagnose capture", || {
            Ok(if sck_available() {
                permission_error(Grant::ScreenRecording)
            } else {
                screen_capture_needs_14()
            })
        })
        .unwrap_or_else(std::convert::identity)
    }

    async fn list_apps(&self) -> Result<AppListing, anyhow::Error> {
        with_platform("list applications", || {
            let mut out: Vec<AppInfo> = live_regular_apps()
                .into_iter()
                .map(|(pid, name)| AppInfo {
                    pid: Some(pid),
                    name,
                })
                .collect();
            out.sort_by(|a, b| a.name.cmp(&b.name));
            out.dedup_by(|a, b| a.pid == b.pid);
            let frontmost = frontmost_identity().map(|(_, name)| name);
            Ok(AppListing {
                apps: out,
                frontmost,
            })
        })
    }

    async fn app_running(&self, app: &AppInfo) -> Option<bool> {
        with_platform("check application", || Ok(app_running(app.pid, &app.name))).ok()
    }

    async fn list_windows(&self, app: Option<&AppInfo>) -> Result<WindowListing, anyhow::Error> {
        with_platform("list windows", || {
            ensure(Grant::Accessibility)?;
            let app_infos: Vec<AppInfo> = if let Some(a) = app {
                vec![a.clone()]
            } else {
                live_regular_apps()
                    .into_iter()
                    .map(|(pid, name)| AppInfo {
                        pid: Some(pid),
                        name,
                    })
                    .collect()
            };
            let mut listing = WindowListing::default();
            let owner = core::agent_key();
            // The frontmost application is read once, so the mark and the line cannot disagree.
            let frontmost = frontmost_identity();
            let mark_focused_pid = frontmost.as_ref().map(|(pid, _)| *pid);
            listing.frontmost = frontmost.map(|(_, name)| name);
            // One clock for the enumeration, one slice per application: a hung one costs only its
            // share.
            let budget = core::Budget::new(
                core::LIST_BUDGET,
                "window listing",
                app.map_or_else(
                    || "the running applications".to_string(),
                    |a| core::windows_label(&a.name),
                ),
            );
            for ai in app_infos {
                let Some(pid) = ai.pid else { continue };
                let name = ai.name;
                // A listing that runs out of time keeps what it read and names what it did not
                // reach.
                if let Err(e) = budget.check() {
                    listing.unread.push(UnreadWindows {
                        app_name: name,
                        reason: format!("{e:#}"),
                    });
                    continue;
                }
                let owner = owner.clone();
                let app_name = name.clone();
                // An application whose accessibility cannot be read is named with what went wrong.
                let app_budget = budget.slice(core::APP_SLICE, core::windows_label(&name));
                // The copy outlives the closure, so the listing can ask whether its share ran out.
                let share = app_budget.clone();
                let mark_focused = app.is_some() || mark_focused_pid == Some(pid);
                match on_ax_thread(pid, move || {
                    windows_of_app(pid, &name, &owner, &app_budget, mark_focused)
                }) {
                    Ok(rows) => listing.windows.extend(rows),
                    Err(e) => listing.unread.push(UnreadWindows {
                        app_name,
                        reason: core::unread_reason(&e, &share),
                    }),
                }
            }
            // The order is attributed to the windows actually listed; one with no entry is counted.
            listing.order = attribute_order(&mut listing.windows);
            Ok(listing)
        })
        .map_err(degraded_read)
    }

    async fn surface_window(&self, target: &TargetSpec) -> Result<WindowInfo, anyhow::Error> {
        let target = target.clone();
        with_platform("resolve the surface", move || {
            ensure(Grant::Accessibility)?;
            let owner = core::agent_key();
            let budget = core::Budget::new(core::LIST_BUDGET, "surface lookup", target.describe());
            with_target(&target, move |target| {
                let (window, app) = resolve_window(target, &budget)?;
                budget.check()?;
                let pid = app_pid(&app)?;
                let app_name = resolved_app_name(target, &app)?;
                let title = window_title(&window);
                let label = resolved_surface_label(target, &app, title.as_deref())?;
                budget.check()?;
                Ok(WindowInfo {
                    app_pid: Some(pid),
                    app_name,
                    title: title.unwrap_or_default(),
                    key: window_key(&window, &owner),
                    surface: window_frame(&window, &budget)
                        .map_err(|_| core::unanswered(&label, "for its frame"))?,
                    focused: false,
                    rank: None,
                })
            })
        })
        .map_err(degraded_read)
    }

    async fn surface_geometry(
        &self,
        target: &TargetSpec,
    ) -> Result<SurfaceGeometry, anyhow::Error> {
        with_platform("read the target's geometry", || {
            let budget = core::Budget::new(core::LIST_BUDGET, "surface lookup", target.describe());
            surface_geometry_with(target, budget)
        })
        .map_err(degraded_read)
    }

    async fn observe(&self, target: &TargetSpec) -> Result<Observation, anyhow::Error> {
        with_platform("observe", || {
            ensure(Grant::Accessibility)?;
            with_target(target, observe_blocking)
        })
        .map_err(degraded_read)
    }

    async fn act_on_element(
        &self,
        target: &TargetSpec,
        locator: &Locator,
        act: ElementAct,
    ) -> Result<Impact, anyhow::Error> {
        with_platform("act on an element", || {
            if matches!(target, TargetSpec::Screen) {
                return Err(core::screen_act_error());
            }
            ensure(Grant::Accessibility)?;
            let locator = locator.clone();
            match with_target(target, move |target| {
                act_on_element_blocking(target, &locator, &act)
            }) {
                // Handed to our own main queue and the wait ran out: it may still be applied.
                Err(e) if e.downcast_ref::<AxBusy>().is_some() => Ok(Impact::Unconfirmed(format!(
                    "{e}; the request may still be applied once that thread catches up"
                ))),
                // A framework exception stopped somewhere unknown: it may have acted.
                Err(e) if core::is_framework_failed(&e) => Ok(Impact::Unconfirmed(format!(
                    "the system raised an exception while the element action was running, so it \
                     may already have been performed — {e}"
                ))),
                other => other,
            }
        })
    }

    async fn raw_input(
        &self,
        target: &TargetSpec,
        input: RawInput,
    ) -> Result<core::Actuation, anyhow::Error> {
        // The position is kept outside the firewall: a posting exception still answers with it.
        let mut placed = None;
        let result = with_platform("synthesize input", || {
            check_input_arguments(&input)?;
            ensure(Grant::Input)?;
            raw_input_blocking(target, &input, &mut placed)
        });
        match result {
            // An own-window exchange that timed out before any event was posted: nothing was
            // actuated.
            Err(e) if e.downcast_ref::<AxBusy>().is_some() => Err(core::taxonomy_error(
                core::ERR_DEGRADED,
                format!("{e} — nothing was sent to the window; retry the call"),
            )),
            // An exception under the call: the events already posted stay posted, so this may have
            // landed.
            Err(e) if core::is_framework_failed(&e) => {
                let impact = Impact::Unconfirmed(format!(
                    "the system raised an exception while the input was being synthesized, so \
                     part of it may already have been delivered — {e}"
                ));
                Ok(core::Actuation::placed(impact, placed))
            }
            other => other,
        }
    }

    async fn cursor_position(&self) -> Result<(f64, f64), anyhow::Error> {
        with_platform("read the pointer position", || {
            let event =
                CGEvent::new(None).ok_or_else(|| anyhow!("failed to create dummy cursor event"))?;
            let p = CGEvent::location(Some(&event));
            Ok((p.x, p.y))
        })
    }

    /// The focused element of the addressed application, read from its own element. Best-effort by
    /// contract: a missing grant, a target that stops answering or no focus answers `None`.
    async fn focused_element(&self, target: Option<&TargetSpec>) -> Option<FocusedElement> {
        let target = target.cloned();
        with_platform("read the focused element", move || {
            // One budget for the whole probe, which answers every action.
            let budget = core::Budget::new(
                core::LIST_BUDGET,
                "focused element",
                target.as_ref().map_or_else(
                    || "the focused application".to_string(),
                    core::TargetSpec::describe,
                ),
            );
            let focused = match &target {
                Some(
                    TargetSpec::Window {
                        app_pid, app_name, ..
                    }
                    | TargetSpec::App { app_pid, app_name },
                ) => app_element(*app_pid, app_name)
                    .ok()
                    .and_then(|app| focused_element_of_app(&app, &budget)),
                _ => frontmost_app()
                    .ok()
                    .and_then(|app| focused_element_of_app(&app, &budget)),
            };
            Ok(focused)
        })
        .ok()
        .flatten()
    }

    async fn element_center(
        &self,
        target: &TargetSpec,
        locator: &Locator,
    ) -> Result<(f64, f64), anyhow::Error> {
        if matches!(target, TargetSpec::Screen) {
            return Err(core::screen_act_error());
        }
        let locator = locator.clone();
        with_platform("read an element's position", move || {
            ensure(Grant::Accessibility)?;
            with_target(target, move |target| {
                element_center_blocking(target, &locator)
            })
        })
        .map_err(degraded_read)
    }

    async fn launch_app(&self, name: &str) -> Result<AppInfo, anyhow::Error> {
        let name = name.to_string();
        with_platform("launch an application", move || launch_app_blocking(&name))
    }

    async fn activate_app(&self, app: &AppInfo) -> Result<Impact, anyhow::Error> {
        let app = app.clone();
        with_platform("switch applications", move || activate_app_blocking(&app))
    }

    async fn window_manage(
        &self,
        target: &TargetSpec,
        op: WindowOp,
    ) -> Result<Impact, anyhow::Error> {
        if matches!(target, TargetSpec::Screen) {
            return Err(core::screen_act_error());
        }
        with_platform("manage a window", || {
            ensure(Grant::Accessibility)?;
            with_target(target, move |target| window_manage_blocking(target, &op))
        })
    }

    async fn menu(&self, target: &TargetSpec, path: &[String]) -> Result<Impact, anyhow::Error> {
        if matches!(target, TargetSpec::Screen) {
            return Err(core::screen_act_error());
        }
        let path = path.to_vec();
        with_platform("navigate the menu bar", || {
            ensure(Grant::Accessibility)?;
            with_target(target, move |target| menu_blocking(target, &path))
        })
    }

    async fn clipboard_get(&self) -> Result<String, anyhow::Error> {
        with_platform("read the clipboard", || {
            // SAFETY: the pasteboard type constant exists before any pasteboard read.
            let kind = unsafe { NSPasteboardTypeString };
            let pasteboard = NSPasteboard::generalPasteboard();
            Ok(pasteboard
                .stringForType(kind)
                .map_or_else(String::new, |text| text.to_string()))
        })
    }

    async fn clipboard_set(&self, text: &str) -> Result<(), anyhow::Error> {
        let text = text.to_string();
        with_platform("write the clipboard", move || {
            let pasteboard = NSPasteboard::generalPasteboard();
            pasteboard.clearContents();
            if text.is_empty() {
                return Ok(());
            }
            // SAFETY: the pasteboard type constant exists before any pasteboard write.
            let kind = unsafe { NSPasteboardTypeString };
            let string = NSString::from_str(&text);
            if !pasteboard.setString_forType(&string, kind) {
                anyhow::bail!("the system refused to write text to the clipboard");
            }
            Ok(())
        })
    }

    async fn capture(
        &self,
        target: &TargetSpec,
        budget: &CaptureBudget,
    ) -> Result<Capture, anyhow::Error> {
        with_platform("capture", || capture_blocking(target, budget)).map_err(degraded_read)
    }
}

/// The window's title as a capped label ([`core::cap_label`]): a cut is counted only where a tree
/// header is at hand — [`observe_blocking`] reads it through [`Truncation::keep_name`] itself.
fn window_title(window: &AXUIElement) -> Option<String> {
    attribute_name(window, &axc(AX_TITLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_core_graphics::{CGBitmapInfo, CGColorRenderingIntent, CGDataProvider};

    /// The evidence for the exception route: a raising framework call comes back as a failure.
    #[test]
    fn a_framework_exception_becomes_a_failed_call() {
        let err = with_platform("probe", || -> Result<(), anyhow::Error> {
            let array = NSArray::<objc2::runtime::NSObject>::new();
            // An out-of-range read is the framework's own NSRangeException, not something Rust
            // maps.
            let _: *mut objc2::runtime::AnyObject =
                unsafe { objc2::msg_send![&array, objectAtIndex: 0usize] };
            Ok(())
        })
        .expect_err("the exception must not escape the firewall");
        let text = format!("{err:#}");
        assert!(
            text.starts_with(core::ERR_FRAMEWORK_FAILED),
            "expected a framework-failed call, got: {text}"
        );
        assert!(text.contains("exception"), "{text}");
    }

    /// The capture conversion must keep the source's row order: a still whose rows were reversed
    /// puts the menu bar at the bottom, and nothing else here looks at a pixel. Four distinct
    /// corners make a Y mirror visible in the first and last rows (and an X mirror in the columns).
    #[test]
    fn a_capture_keeps_the_source_row_and_column_order() {
        let corners: [u8; 16] = [
            255, 0, 0, 255, // top-left: red
            0, 255, 0, 255, // top-right: green
            0, 0, 255, 255, // bottom-left: blue
            255, 255, 255, 255, // bottom-right: white
        ];
        // SAFETY: the provider borrows `corners` for at least as long as it lives, and the RGBA8
        // layout is the one described to the image below.
        let provider = unsafe {
            CGDataProvider::with_data(
                std::ptr::null_mut(),
                corners.as_ptr().cast(),
                corners.len(),
                None,
            )
        }
        .expect("a data provider over the fixture pixels");
        let space = CGColorSpace::new_device_rgb().expect("a device RGB space");
        let info = CGBitmapInfo(
            CGImageAlphaInfo::PremultipliedLast.0 | CGImageByteOrderInfo::Order32Big.0,
        );
        // SAFETY: a 2x2 RGBA8 image over `provider`, which outlives it, with a null decode array as
        // documented.
        let image = unsafe {
            CGImage::new(
                2,
                2,
                8,
                32,
                8,
                Some(&space),
                info,
                Some(&provider),
                std::ptr::null(),
                false,
                CGColorRenderingIntent::RenderingIntentDefault,
            )
        }
        .expect("a 2x2 fixture image");
        let capture = capture_image_to_rgba(&image, &core::CaptureBudget::default())
            .expect("the fixture converts");
        // One comparison pins the buffer: a Y mirror swaps the red/blue pairs, an X mirror
        // green/blue.
        assert_eq!(
            &capture.rgba[..],
            &corners[..],
            "corners: top-left red, top-right green, bottom-left blue, bottom-right white"
        );
    }

    /// The evidence for the desktop rule: it refuses only a window whose own Spaces are known and
    /// none of them is one a display is showing. A window sharing a shown Space is not refused, and
    /// a question missing either half — no Space of its own, no display read — stays unanswered.
    #[test]
    fn the_desktop_rule_refuses_only_a_window_off_every_shown_space() {
        // Known Spaces, none of them one a display shows.
        assert_eq!(off_every_shown_space(&[2], &[1]), Some(true));
        // A second display showing its own Space is still a desktop in front of the person.
        assert_eq!(off_every_shown_space(&[2, 3], &[1, 3]), Some(false));
        // Either half missing leaves the question open, never a refusal.
        assert_eq!(off_every_shown_space(&[], &[1]), None);
        assert_eq!(off_every_shown_space(&[2], &[]), None);
    }

    #[test]
    fn an_element_centre_is_normalized_against_the_window_surface() {
        let surface = SurfaceGeometry {
            x: 100.0,
            y: 50.0,
            width: 800.0,
            height: 600.0,
        };
        // Window-relative frame: centre (400, 300) on an 800x600 surface is the middle.
        assert_eq!(
            normalized_center((200.0, 150.0, 400.0, 300.0), &surface).unwrap(),
            (500.0, 500.0)
        );
        assert!(
            normalized_center(
                (0.0, 0.0, 1.0, 1.0),
                &SurfaceGeometry {
                    x: 0.0,
                    y: 0.0,
                    width: 0.0,
                    height: 10.0,
                }
            )
            .is_err()
        );
    }
}
