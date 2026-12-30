//! Platform-agnostic core of the Computer (GUI observe/act) tool: shared types, coordinate math,
//! the element-ref lifecycle, the remembered look of a surface, the target registry, tree rendering
//! and the [`Backend`] trait — no platform imports.
//!
//! Three honesty rules every backend owes: a read states every ceiling it hit ([`Truncation`]); an
//! actuating call states which of its three outcomes it reached ([`Impact`]) and, having placed a
//! point, where ([`Actuation`]); and what a surface is or was is judged against the one remembered
//! look of it. Platform-scoped `expect(dead_code)` marks items only a real backend or a test calls
//! — they are the real backends' contract, so they stay.

use crate::util::UnwrapPoison;
use anyhow::anyhow;
use serde::Deserialize;
use serde::Serialize;
use serde::de::{self, MapAccess, SeqAccess, Visitor};
use std::collections::HashMap;
use std::fmt;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

pub(crate) const NORMALIZED_MAX: f64 = 1000.0;

pub(crate) const AX_THIN_INTERACTIVE_ELEMENTS: usize = 5;

#[cfg(any(target_os = "macos", target_os = "linux", test))]
pub(crate) const MAX_TREE_NODES: usize = 4000;

/// Depth every tree read walks to. The backends stop there and record the cut.
#[cfg_attr(
    not(any(target_os = "macos", target_os = "linux", target_os = "windows", test)),
    expect(dead_code)
)]
pub(crate) const MAX_TREE_DEPTH: usize = 25;

/// Ceiling on the children ONE node may contribute: a target advertising an absurd child list (a
/// spreadsheet's cells) would otherwise be paid for inside one exchange.
#[cfg(target_os = "linux")]
pub(crate) const MAX_CHILDREN: usize = 1000;

/// Character cap on a node value in a tree dump — the dump is a map of the surface, not a copy of
/// its text.
pub(crate) const RENDER_VALUE_CHARS: usize = 120;

/// Most characters one node value keeps: the read's cap, not the dump's — a document-shaped field
/// reports a whole file. A cut value keeps its beginning and is counted in the header.
pub(crate) const MAX_VALUE_CHARS: usize = 2000;

/// Most characters one accessible name keeps, as with a value: a title can be a document too. The
/// child-index path is the primary key, so a capped name only decides the fallback.
#[cfg_attr(
    not(any(target_os = "macos", target_os = "linux", target_os = "windows", test)),
    expect(dead_code)
)]
pub(crate) const MAX_NAME_CHARS: usize = 200;

/// Longest string one computer action accepts, in characters. Typing pays one synthetic event per
/// character under the action lock, so a longer argument is refused before the work starts.
pub(crate) const MAX_ARG_CHARS: usize = 2000;

/// The scroll range in wheel ticks: one tick is one notch — one wheel event on macOS and Windows, a
/// press/release pair on Linux, under the same lock. Zero names no motion.
pub(crate) const MAX_SCROLL_AMOUNT: u32 = 100;

/// Longest a held key stays down: the action lock is held for the whole hold.
pub(crate) const MAX_HOLD_SECS: f64 = 10.0;

/// Ceiling on the pixels ONE capture call may hold at once, chosen by the product rather than taken
/// from what the machine reports: this process aborts on a failed allocation. Every capture buffer
/// holds a [`Claim`] on it, weighed before the buffer exists. 128 Mi pixels is 512 MiB of RGBA: a
/// two-6K-display wall fits, four 6K displays are refused naming this ceiling.
pub(crate) const CAPTURE_BUDGET_PIXELS: u64 = 128 * 1024 * 1024;

// Every exchange is bounded by a deadline the product chose, and every call by a bound on top of
// that, so a target that does not answer costs a lost detail instead of the action lock.

/// How long ONE accessibility exchange may take before its target counts as not answering: the
/// D-Bus method timeout on Linux and the AX messaging timeout on macOS, never shorter than the OS
/// default.
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(crate) const EXCHANGE_DEADLINE: Duration = Duration::from_secs(10);

/// The aggregate budget of one observation, resolution included: only a stopped target reaches it.
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(crate) const OBSERVE_BUDGET: Duration = Duration::from_secs(120);

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(crate) const ACT_BUDGET: Duration = OBSERVE_BUDGET.saturating_add(EXCHANGE_DEADLINE);

/// One listing, application walk or surface lookup — a hung application must not hold the call.
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(crate) const LIST_BUDGET: Duration = Duration::from_secs(20);

/// What ONE application may spend of a listing's budget: one stalled exchange, checked before every
/// read, so a hung application is caught at the check after its stall.
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(crate) const APP_SLICE: Duration = EXCHANGE_DEADLINE;

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(crate) const SKIPPED_NOTE: &str = "did not answer within its share of the call — skipped";

/// Why a listing calls one item unread: a spent share is one skipped item, said in
/// [`SKIPPED_NOTE`].
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(crate) fn unread_reason(err: &anyhow::Error, share: &Budget) -> String {
    if share.expired() {
        SKIPPED_NOTE.to_string()
    } else {
        format!("{err:#}")
    }
}

/// One call's aggregate deadline, checked between exchanges: a platform walk runs inside a blocking
/// frame no timer can interrupt.
#[derive(Clone)]
#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
pub(crate) struct Budget {
    end: Instant,
    limit: Duration,
    what: &'static str,
    target: String,
    part: bool,
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
impl Budget {
    pub(crate) fn new(limit: Duration, what: &'static str, target: impl Into<String>) -> Self {
        Self {
            end: Instant::now() + limit,
            limit,
            what,
            target: target.into(),
            part: false,
        }
    }

    /// One application's share: at most `share` from now, never past the call's own end.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    pub(crate) fn slice(&self, share: Duration, target: impl Into<String>) -> Self {
        let now = Instant::now();
        let end = self.end.min(now + share);
        Self {
            end,
            limit: end.saturating_duration_since(now),
            what: self.what,
            target: target.into(),
            part: true,
        }
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    pub(crate) fn target(&self) -> &str {
        &self.target
    }

    /// Point the budget at the surface the call resolved, so every failure names the window.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    fn retarget(&mut self, target: &str) {
        target.clone_into(&mut self.target);
    }

    pub(crate) fn expired(&self) -> bool {
        Instant::now() >= self.end
    }

    pub(crate) fn check(&self) -> anyhow::Result<()> {
        if self.expired() {
            Err(self.error())
        } else {
            Ok(())
        }
    }

    pub(crate) fn note(&self) -> String {
        tracing::warn!(
            target = %self.target,
            limit_secs = self.limit.as_secs(),
            part = self.part,
            "computer use: the {} budget ran out",
            self.what
        );
        if self.part {
            format!(
                "{} stopped answering accessibility requests — it was skipped, so the {} went on \
                 without it",
                self.target, self.what
            )
        } else {
            format!(
                "{} stopped answering accessibility requests — the {} was abandoned after {}s; {}",
                self.target,
                self.what,
                self.limit.as_secs(),
                unanswered_next_step()
            )
        }
    }

    fn error(&self) -> anyhow::Error {
        degraded(self.note())
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(crate) fn surface_label(app_name: &str, title: Option<&str>) -> String {
    window_description(&cap_label(app_name), &cap_label(title.unwrap_or_default()))
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(crate) fn windows_label(app_name: &str) -> String {
    format!("the windows of {}", cap_label(app_name))
}

/// The same label, and the budget pointed at it: the one place the identity → label → budget rule
/// lives.
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(crate) fn name_surface(budget: &mut Budget, app_name: &str, title: Option<&str>) -> String {
    let label = surface_label(app_name, title);
    budget.retarget(&label);
    label
}

/// The step a surface that stopped answering leaves the caller: a still when stills work, else the
/// retry.
pub(crate) fn unanswered_next_step() -> &'static str {
    if super::capture_known_available() {
        "retry, or use screenshot instead"
    } else {
        "retry it"
    }
}

/// The failure for a surface that did not answer a read: the target is named with what was asked.
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(crate) fn unanswered(surface: &str, what: &str) -> anyhow::Error {
    degraded(format!(
        "{surface} did not answer {what} — it may be busy or hung; {}",
        unanswered_next_step()
    ))
}

const INTERACTIVE_ROLES: &[&str] = &[
    "button",
    "checkbox",
    "radiobutton",
    "menuitem",
    "menu",
    "combobox",
    "textfield",
    "textarea",
    "searchfield",
    "slider",
    "tab",
    "tabgroup",
    "link",
    "listitem",
    "popupbutton",
    "stepper",
    "colorwell",
    "datefield",
    "tokenfield",
    "outline",
    "table",
];

// Backend/runtime failures MUST start with a taxonomy word so a model can branch on the category;
// argument-validation errors are plain and self-describing.

pub(crate) const ERR_PERMISSION_DENIED: &str = "permission-denied";
pub(crate) const ERR_UNSUPPORTED: &str = "unsupported";
pub(crate) const ERR_DEGRADED: &str = "degraded";
/// The session cannot receive the call at all — see [`Backend::desktop_unavailable`].
pub(crate) const ERR_DESKTOP_UNAVAILABLE: &str = "desktop-unavailable";
pub(crate) const ERR_STALE_ELEMENT: &str = "stale-element";
/// The system's framework failed while serving the call: abandoned, process intact. The fault is
/// foreign code, so a retry is unlikely to help.
#[cfg_attr(
    not(any(target_os = "macos", target_os = "windows")),
    expect(dead_code)
)]
pub(crate) const ERR_FRAMEWORK_FAILED: &str = "framework-failed";
#[cfg_attr(
    not(any(target_os = "macos", target_os = "linux", target_os = "windows")),
    expect(dead_code)
)]
pub(crate) const ERR_AMBIGUOUS_LOCATOR: &str = "ambiguous-locator";
pub(crate) const ERR_NOT_MATCHED: &str = "not-matched";
/// The surface a call names is gone: the window closed or was replaced, or its application quit.
/// Deliberately not `not-matched`: that would report a followed surface's disappearance as a
/// misnamed target. The typed [`Refusal`] lets the tool drop a dead id.
#[cfg_attr(
    not(any(target_os = "linux", target_os = "macos", target_os = "windows")),
    expect(dead_code)
)]
pub(crate) const ERR_SURFACE_GONE: &str = "surface-gone";
/// The target is mahbot's own interface and this platform cannot act on itself from inside the
/// process.
pub(crate) const ERR_SELF_TARGET: &str = "self-target";
/// The point a click was aimed at lies over another application's window. Its own word because it
/// is the only refusal a plain repeat clears.
pub(crate) const ERR_BLOCKED: &str = "blocked";
/// The window a call names sits on a desktop no display is showing — nothing this tool can do
/// clears it.
pub(crate) const ERR_OTHER_DESKTOP: &str = "other-desktop";

#[must_use]
pub(crate) fn taxonomy_error(kind: &str, msg: impl fmt::Display) -> anyhow::Error {
    anyhow!("{kind}: {msg}")
}

/// The call reached the backend but could not be completed: busy, hung, or a result the call
/// cannot use.
#[must_use]
pub(crate) fn degraded(msg: impl fmt::Display) -> anyhow::Error {
    taxonomy_error(ERR_DEGRADED, msg)
}

/// A target or element a call named did not match what the platform found.
#[cfg_attr(
    not(any(target_os = "macos", target_os = "linux", target_os = "windows")),
    expect(dead_code)
)]
#[must_use]
pub(crate) fn not_matched(msg: impl fmt::Display) -> anyhow::Error {
    taxonomy_error(ERR_NOT_MATCHED, msg)
}

/// An element ref no longer points at what the observation showed.
#[must_use]
pub(crate) fn stale_element(msg: impl fmt::Display) -> anyhow::Error {
    taxonomy_error(ERR_STALE_ELEMENT, msg)
}

/// A capability this platform's backend does not implement.
#[must_use]
pub(crate) fn unsupported(what: &str) -> anyhow::Error {
    taxonomy_error(
        ERR_UNSUPPORTED,
        format!("{what} is not available on this platform"),
    )
}

/// The kind of typed refusal a call carries through the error chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RefusalKind {
    FrameworkFailed,
    #[cfg_attr(
        not(any(target_os = "linux", target_os = "macos", target_os = "windows", test)),
        expect(dead_code)
    )]
    Gone,
    CeilingRefusal,
    PermissionDenied,
}

/// A refusal whose [`RefusalKind`] lets callers classify it through any `.context()` layer.
#[derive(Debug)]
struct Refusal {
    kind: RefusalKind,
    inner: anyhow::Error,
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.inner.fmt(f)
    }
}

impl std::error::Error for Refusal {}

fn is_refusal(err: &anyhow::Error, kind: RefusalKind) -> bool {
    err.downcast_ref::<Refusal>()
        .is_some_and(|refusal| refusal.kind == kind)
}

#[cfg_attr(
    not(any(target_os = "macos", target_os = "windows")),
    expect(dead_code)
)]
pub(crate) fn framework_failed(what: &str, detail: impl fmt::Display) -> anyhow::Error {
    anyhow::Error::new(Refusal {
        kind: RefusalKind::FrameworkFailed,
        inner: taxonomy_error(ERR_FRAMEWORK_FAILED, format!("{what} — {detail}")),
    })
}

/// Whether `err` is the typed [`framework_failed`] failure, robust to a `.context()` layer above
/// it.
pub(crate) fn is_framework_failed(err: &anyhow::Error) -> bool {
    is_refusal(err, RefusalKind::FrameworkFailed)
}

#[cfg_attr(
    not(any(target_os = "linux", target_os = "macos", target_os = "windows", test)),
    expect(dead_code)
)]
pub(crate) fn is_surface_gone(err: &anyhow::Error) -> bool {
    is_refusal(err, RefusalKind::Gone)
}

/// Whether `err` is a stale-element refusal: the surface moved on under the ref or point.
pub(crate) fn is_stale_element(err: &anyhow::Error) -> bool {
    err.chain()
        .any(|cause| cause.to_string().starts_with(ERR_STALE_ELEMENT))
}

/// Whether `err` says the platform cannot observe this kind of surface at all.
pub(crate) fn is_unsupported(err: &anyhow::Error) -> bool {
    err.chain()
        .any(|cause| cause.to_string().starts_with(ERR_UNSUPPORTED))
}

#[cfg_attr(
    not(any(target_os = "linux", target_os = "macos", target_os = "windows", test)),
    expect(dead_code)
)]
pub(crate) fn surface_gone(app_name: &str) -> anyhow::Error {
    anyhow::Error::new(Refusal {
        kind: RefusalKind::Gone,
        inner: taxonomy_error(
            ERR_SURFACE_GONE,
            format!(
                "the window of '{app_name}' this target names can no longer be identified — it \
                 closed, was replaced, or its application quit; list windows again with the \
                 'windows' action"
            ),
        ),
    })
}

#[cfg_attr(
    not(any(target_os = "linux", target_os = "macos", target_os = "windows", test)),
    expect(dead_code)
)]
#[derive(Debug, Clone, Copy)]
pub(crate) enum AppAbsence {
    Quit,
    Windowless,
    #[cfg_attr(
        not(any(target_os = "linux", target_os = "windows", test)),
        expect(dead_code)
    )]
    Unreachable,
}

#[cfg_attr(
    not(any(target_os = "linux", target_os = "macos", target_os = "windows", test)),
    expect(dead_code)
)]
pub(crate) fn app_absent(app_name: &str, absence: AppAbsence) -> anyhow::Error {
    match absence {
        AppAbsence::Quit => anyhow::Error::new(Refusal {
            kind: RefusalKind::Gone,
            inner: taxonomy_error(
                ERR_SURFACE_GONE,
                format!(
                    "'{app_name}' is no longer running — the application this identifier names \
                     has quit; the 'apps' action lists what is running now"
                ),
            ),
        }),
        AppAbsence::Windowless => taxonomy_error(
            ERR_SURFACE_GONE,
            format!(
                "'{app_name}' is running but has no window to act on — the 'windows' action lists \
                 its windows"
            ),
        ),
        AppAbsence::Unreachable => taxonomy_error(
            ERR_SURFACE_GONE,
            format!(
                "no window of '{app_name}' could be found, and this call could not establish \
                 whether the application is still running — the 'apps' action lists what is \
                 reachable"
            ),
        ),
    }
}

#[cfg_attr(
    not(any(target_os = "linux", target_os = "macos", target_os = "windows", test)),
    expect(dead_code)
)]
pub(crate) fn minimized_window(title: &str) -> anyhow::Error {
    degraded(format!(
        "{} is minimized — restore it first; a minimized window has no visible pixels",
        window_description("", title)
    ))
}

/// The `degraded` failure for pinned input whose surface could not be brought to the front: nothing
/// was sent.
#[cfg_attr(
    not(any(target_os = "linux", target_os = "macos", target_os = "windows")),
    expect(dead_code)
)]
pub(crate) fn not_brought_forward(surface: impl fmt::Display) -> anyhow::Error {
    degraded(format!(
        "{surface} could not be brought to the front — the input would have gone to another \
             window, so nothing was sent; bring the window forward and repeat the action"
    ))
}

/// The refusal for a still or a point-aimed action whose window is on a desktop no display is
/// showing.
pub(crate) fn other_desktop(surface: impl fmt::Display) -> anyhow::Error {
    taxonomy_error(
        ERR_OTHER_DESKTOP,
        format!(
            "{surface} is on a desktop no display is showing — the owner has to bring that desktop \
             into view, since this tool does not change desktops; nothing was captured or sent"
        ),
    )
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct WindowAtPoint {
    pub app_pid: Option<u32>,
    pub app_name: String,
    pub title: String,
    pub frame: Option<SurfaceGeometry>,
}

impl WindowAtPoint {
    #[must_use]
    pub(crate) fn describe(&self) -> String {
        window_description(&self.app_name, &self.title)
    }
}

pub(crate) const SCREEN_POINT_NOTE: &str =
    "the click names the screen, so the window under the point was not checked";

pub(crate) const UNCHECKED_POINT_NOTE: &str =
    "the window under the point was not identified, so the click's landing could not be checked";

/// What the point of a coordinate click would land on, decided as the click is sent.
#[cfg_attr(
    not(any(target_os = "macos", target_os = "windows", test)),
    expect(dead_code)
)]
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum UnderPoint {
    Screen,
    /// The platform cannot attribute the window at that point: the click goes, the answer says it
    /// was not checked.
    Unknown,
    Clear,
    ThatWindow(WindowAtPoint),
    Blocked(WindowAtPoint),
}

impl UnderPoint {
    /// Decide from what the platform answered; `None` is "could not say". Windows are told apart by
    /// owning process, then the addressed window by its frame (a title could not). Its own dialog,
    /// menu or tooltip is not an obstacle.
    #[cfg_attr(
        not(any(target_os = "macos", target_os = "windows", test)),
        expect(dead_code)
    )]
    #[must_use]
    pub(crate) fn classify(
        surface: &TargetSpec,
        addressed_pid: Option<u32>,
        addressed_frame: Option<&SurfaceGeometry>,
        at: Option<&WindowAtPoint>,
    ) -> Self {
        if matches!(surface, TargetSpec::Screen) {
            return Self::Screen;
        }
        let Some(at) = at else {
            return Self::Unknown;
        };
        match (addressed_pid, at.app_pid) {
            (Some(addressed), Some(over)) if addressed != over => Self::Blocked(at.clone()),
            (Some(_), Some(_)) => match (addressed_frame, at.frame.as_ref()) {
                (Some(addressed), Some(over)) if same_frame(addressed, over) => Self::Clear,
                (Some(_), Some(_)) => Self::ThatWindow(at.clone()),
                // The application is the same, so nothing of another application is in the way.
                _ => Self::Clear,
            },
            _ => Self::Unknown,
        }
    }

    fn disclosure(&self, check: &ClickCheck<'_>) -> anyhow::Result<Option<String>> {
        match self {
            Self::Clear => Ok(None),
            Self::Screen => Ok(Some(SCREEN_POINT_NOTE.to_string())),
            Self::Unknown => Ok(Some(UNCHECKED_POINT_NOTE.to_string())),
            Self::ThatWindow(at) => Ok(Some(format!(
                "the point lay over {}, another window of the same application",
                at.describe()
            ))),
            // The refusal states surface and position, names the application in the way, and gives
            // the two routes that work.
            Self::Blocked(at) => Err(taxonomy_error(
                ERR_BLOCKED,
                format!(
                    "nothing was sent — the point at {} on {} lay over {}, which belongs to \
                     another application, so the click would have landed there; act on an \
                     element of the surface instead, or click again once that window is out of \
                     the way",
                    placed_point(check.local, check.geometry),
                    check.surface.describe(),
                    at.describe()
                ),
            )),
        }
    }
}

#[cfg_attr(
    not(any(target_os = "macos", target_os = "windows", test)),
    expect(dead_code)
)]
pub(crate) struct ClickCheck<'a> {
    pub surface: &'a TargetSpec,
    pub local: (f64, f64),
    pub geometry: &'a SurfaceGeometry,
    pub addressed_pid: Option<u32>,
    pub addressed_frame: Option<&'a SurfaceGeometry>,
    pub under: Option<&'a WindowAtPoint>,
}

#[cfg_attr(
    not(any(target_os = "macos", target_os = "windows", test)),
    expect(dead_code)
)]
pub(crate) fn click_under_point(check: &ClickCheck<'_>) -> anyhow::Result<Option<String>> {
    UnderPoint::classify(
        check.surface,
        check.addressed_pid,
        check.addressed_frame,
        check.under,
    )
    .disclosure(check)
}

#[cfg_attr(
    not(any(target_os = "macos", target_os = "windows")),
    expect(dead_code)
)]
pub(crate) fn permission_denied(msg: impl fmt::Display) -> anyhow::Error {
    anyhow::Error::new(Refusal {
        kind: RefusalKind::PermissionDenied,
        inner: taxonomy_error(ERR_PERMISSION_DENIED, msg),
    })
}

/// The `degraded` refusal for a capture over the call's [`CAPTURE_BUDGET_PIXELS`] allowance. TYPED
/// so the Windows route classifier can tell a ceiling refusal from every other degraded cause.
fn ceiling_refused(what: &str, width: u32, height: u32, held: u64) -> anyhow::Error {
    anyhow::Error::new(Refusal {
        kind: RefusalKind::CeilingRefusal,
        inner: degraded(format!(
            "{what} needs {} MiB of RGBA ({width}x{height}) and this call already holds {} MiB \
             of its {} MiB — a capture this large cannot be held whole; name a smaller surface \
             if one exists",
            mib(u64::from(width) * u64::from(height)),
            mib(held),
            mib(CAPTURE_BUDGET_PIXELS),
        )),
    })
}

#[cfg_attr(not(any(target_os = "windows", test)), expect(dead_code))]
pub(crate) fn is_ceiling_refusal(err: &anyhow::Error) -> bool {
    is_refusal(err, RefusalKind::CeilingRefusal)
}

pub(crate) fn is_permission_denied(err: &anyhow::Error) -> bool {
    is_refusal(err, RefusalKind::PermissionDenied)
}

/// A surface's frame. The coordinate space is the source's: [`Observation::surface`] and
/// [`WindowInfo::surface`] are in the observation space, while [`Backend::surface_geometry`] is in
/// pixel space for coordinate mapping — the two must not be compared with one another.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SurfaceGeometry {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

/// Normalized 0-1000 region (consumers normalise corner order). `Default` exists only for the
/// schema lockstep test.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Default)]
pub(crate) struct Region {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

impl<'de> Deserialize<'de> for Region {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct RegionVisitor;

        impl<'de> Visitor<'de> for RegionVisitor {
            type Value = Region;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a 4-element array [x0, y0, x1, y1] or object {x0, y0, x1, y1}")
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let x0 = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::missing_field("x0"))?;
                let y0 = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::missing_field("y0"))?;
                let x1 = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::missing_field("x1"))?;
                let y1 = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::missing_field("y1"))?;
                if seq.next_element::<de::IgnoredAny>()?.is_some() {
                    return Err(de::Error::custom(
                        "a region is exactly [x0, y0, x1, y1] — extra values name nothing",
                    ));
                }
                Ok(Region { x0, y0, x1, y1 })
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut x0 = None;
                let mut y0 = None;
                let mut x1 = None;
                let mut y1 = None;
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "x0" => x0 = Some(map.next_value()?),
                        "y0" => y0 = Some(map.next_value()?),
                        "x1" => x1 = Some(map.next_value()?),
                        "y1" => y1 = Some(map.next_value()?),
                        other => {
                            return Err(de::Error::unknown_field(other, &["x0", "y0", "x1", "y1"]));
                        }
                    }
                }
                Ok(Region {
                    x0: x0.ok_or_else(|| de::Error::missing_field("x0"))?,
                    y0: y0.ok_or_else(|| de::Error::missing_field("y0"))?,
                    x1: x1.ok_or_else(|| de::Error::missing_field("x1"))?,
                    y1: y1.ok_or_else(|| de::Error::missing_field("y1"))?,
                })
            }
        }

        deserializer.deserialize_any(RegionVisitor)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Locator {
    pub path: Vec<usize>,
    pub role: String,
    pub name: Option<String>,
    pub frame: Option<(f64, f64, f64, f64)>,
}

#[derive(Debug, Clone)]
pub(crate) struct UiNode {
    pub role: String,
    pub name: Option<String>,
    pub value: Option<String>,
    pub frame: Option<(f64, f64, f64, f64)>,
    pub actions: Vec<String>,
    /// The application's focused window: in an all-apps listing only the frontmost app's is marked.
    pub focused: bool,
    pub children: Vec<UiNode>,
}

/// What a platform backend can honestly say about one actuating call.
///
/// Input synthesis is fire-and-forget everywhere: [`Impact::Done`] means the call was delivered
/// without error, never that its effect happened. [`Impact::Unconfirmed`] is a normal result, not a
/// failure: a failure reads "nothing happened, do it again".
#[derive(Debug, Clone)]
pub(crate) enum Impact {
    Done,
    DoneWith(String),
    Unconfirmed(String),
}

#[must_use]
pub(crate) fn impact_text(done: String, impact: Impact) -> String {
    match impact {
        Impact::Done => done,
        Impact::DoneWith(note) => format!("{done} — {note}"),
        Impact::Unconfirmed(detail) => format!(
            "applied but unconfirmed — {done}: {detail}. The action was delivered to the system \
             but not confirmed; it may already have taken effect, so check the target's state \
             before repeating it, and never repeat it blind, because a second attempt would act \
             twice."
        ),
    }
}

/// Add one fact to an outcome without changing what it says.
#[must_use]
pub(crate) fn impact_note(impact: Impact, note: String) -> Impact {
    match impact {
        Impact::Done => Impact::DoneWith(note),
        Impact::DoneWith(existing) => Impact::DoneWith(format!("{existing}; {note}")),
        Impact::Unconfirmed(detail) => Impact::Unconfirmed(format!("{detail}; {note}")),
    }
}

/// What one input call delivered, and where it put the pointer, from the backend that posted the
/// event.
#[derive(Debug, Clone)]
pub(crate) struct Actuation {
    pub impact: Impact,
    pub placed: Option<Placement>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Placement {
    pub geometry: SurfaceGeometry,
    pub from: (f64, f64),
    /// Where a drag ended — `None` for a click, a wheel, and a drag whose end was never placed.
    pub to: Option<(f64, f64)>,
}

impl Placement {
    #[must_use]
    pub(crate) fn at(geometry: SurfaceGeometry, from: (f64, f64)) -> Self {
        Self {
            geometry,
            from,
            to: None,
        }
    }

    #[must_use]
    pub(crate) fn span(geometry: SurfaceGeometry, from: (f64, f64), to: (f64, f64)) -> Self {
        Self {
            geometry,
            from,
            to: Some(to),
        }
    }

    #[must_use]
    pub(crate) fn describe(&self) -> String {
        match self.to {
            Some(to) => format!(
                "from {} to {}",
                placed_point(self.from, &self.geometry),
                placed_point(to, &self.geometry)
            ),
            None => placed_point(self.from, &self.geometry),
        }
    }
}

impl Actuation {
    #[must_use]
    pub(crate) fn of(impact: Impact) -> Self {
        Self {
            impact,
            placed: None,
        }
    }

    #[must_use]
    pub(crate) fn at(impact: Impact, placement: Placement) -> Self {
        Self {
            impact,
            placed: Some(placement),
        }
    }

    #[must_use]
    pub(crate) fn placed(impact: Impact, placement: Option<Placement>) -> Self {
        Self {
            impact,
            placed: placement,
        }
    }
}

fn cap_text(text: &str, max: usize) -> (String, bool) {
    let kept = crate::util::truncate(text, max);
    let cut = kept != text;
    (kept, cut)
}

#[cfg_attr(
    not(any(target_os = "macos", target_os = "linux", target_os = "windows", test)),
    expect(dead_code)
)]
pub(crate) fn cap_label(text: &str) -> String {
    cap_text(text, MAX_NAME_CHARS).0
}

/// The pixel size of a buffer this tool may hold, from a figure the machine reported. An empty area
/// is an honest failure and a dimension [`Capture`] cannot express is refused here.
pub(crate) fn capture_size(what: &str, width: usize, height: usize) -> anyhow::Result<(u32, u32)> {
    if width == 0 || height == 0 {
        return Err(degraded(format!(
            "{what} has no capture area ({width}x{height} px) — it is minimized, off-screen \
                 or was closed; restore it and re-observe"
        )));
    }
    match (u32::try_from(width), u32::try_from(height)) {
        (Ok(width), Ok(height)) => Ok((width, height)),
        _ => Err(degraded(format!(
            "{what} measures {width}x{height} px, which is more than a capture can express — \
                 name a smaller surface instead"
        ))),
    }
}

/// Where a tree read hit a ceiling; [`render_tree_bounded`] states each one that was, in the header.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct Truncation {
    pub nodes: Option<usize>,
    pub depth: Option<Cut>,
    pub children: Option<Cut>,
    pub children_cut: Option<Cut>,
    pub values: Option<Cut>,
    pub names: Option<Cut>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Cut {
    pub count: usize,
    pub limit: usize,
}

fn counted(count: usize, one: &'static str, many: &'static str) -> &'static str {
    if count == 1 { one } else { many }
}

impl Truncation {
    #[cfg_attr(
        not(any(target_os = "macos", target_os = "linux", target_os = "windows")),
        expect(dead_code)
    )]
    pub(crate) fn hit_node_ceiling(&mut self, limit: usize) {
        self.nodes = Some(limit);
    }

    #[cfg_attr(
        not(any(target_os = "macos", target_os = "linux", target_os = "windows")),
        expect(dead_code)
    )]
    pub(crate) fn cut_depth(&mut self, limit: usize) {
        self.depth.get_or_insert(Cut { count: 0, limit }).count += 1;
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn cut_children(&mut self, limit: usize) {
        self.children.get_or_insert(Cut { count: 0, limit }).count += 1;
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn trim_children(&mut self, limit: usize) {
        self.children_cut
            .get_or_insert(Cut { count: 0, limit })
            .count += 1;
    }

    #[cfg_attr(
        not(any(target_os = "macos", target_os = "windows", test)),
        expect(dead_code)
    )]
    pub(crate) fn keep_value(&mut self, text: &str) -> String {
        let (kept, cut) = cap_text(text, MAX_VALUE_CHARS);
        if cut {
            self.cut_value(MAX_VALUE_CHARS);
        }
        kept
    }

    #[cfg_attr(
        not(any(target_os = "macos", target_os = "linux", target_os = "windows", test)),
        expect(dead_code)
    )]
    pub(crate) fn keep_name(&mut self, text: &str) -> String {
        let (kept, cut) = cap_text(text, MAX_NAME_CHARS);
        if cut {
            self.cut_name(MAX_NAME_CHARS);
        }
        kept
    }

    fn cut_value(&mut self, limit: usize) {
        self.values.get_or_insert(Cut { count: 0, limit }).count += 1;
    }

    fn cut_name(&mut self, limit: usize) {
        self.names.get_or_insert(Cut { count: 0, limit }).count += 1;
    }

    fn statements(&self, values_cut: usize) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(ceiling) = self.nodes {
            out.push(format!(
                "[Tree truncated: the {ceiling}-node ceiling was reached — nodes beyond it were \
                 not read]"
            ));
        }
        if let Some(cut) = self.depth {
            out.push(format!(
                "[Tree truncated: {} {} at the {}-deep ceiling — {} children were not read]",
                cut.count,
                counted(cut.count, "node", "nodes"),
                cut.limit,
                counted(cut.count, "its", "their")
            ));
        }
        if let Some(cut) = self.children {
            out.push(format!(
                "[Tree truncated: {} {} {} more than {} children — {} children were not read]",
                cut.count,
                counted(cut.count, "node", "nodes"),
                counted(cut.count, "claims", "claim"),
                cut.limit,
                counted(cut.count, "its", "their")
            ));
        }
        if let Some(cut) = self.children_cut {
            out.push(format!(
                "[Tree truncated: {} {} listed more than {} children — only the first {} were read]",
                cut.count,
                counted(cut.count, "node", "nodes"),
                cut.limit,
                cut.limit
            ));
        }
        if let Some(cut) = self.values {
            out.push(format!(
                "[Tree truncated: {} {} cut at {} chars]",
                cut.count,
                counted(cut.count, "value", "values"),
                cut.limit
            ));
        }
        if values_cut > 0 {
            out.push(format!(
                "[Tree truncated: {values_cut} {} cut at {RENDER_VALUE_CHARS} chars]",
                counted(values_cut, "value", "values")
            ));
        }
        if let Some(cut) = self.names {
            out.push(format!(
                "[Tree truncated: {} {} cut at {} chars]",
                cut.count,
                counted(cut.count, "name", "names"),
                cut.limit
            ));
        }
        out
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Observation {
    pub app_name: String,
    pub window_title: Option<String>,
    /// The window's frame in the accessibility observation space.
    pub surface: SurfaceGeometry,
    pub root: UiNode,
    pub truncation: Truncation,
}

#[derive(Debug, Default)]
pub(crate) struct WindowListing {
    pub windows: Vec<WindowInfo>,
    pub unread: Vec<UnreadWindows>,
    pub frontmost: Option<String>,
    pub order: WindowOrder,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WindowOrder {
    #[default]
    Unknown,
    #[cfg_attr(
        not(any(target_os = "macos", target_os = "windows", test)),
        expect(dead_code)
    )]
    All,
    #[cfg_attr(not(any(target_os = "macos", test)), expect(dead_code))]
    Partial,
    #[cfg_attr(not(any(target_os = "macos", test)), expect(dead_code))]
    Unread,
}

#[derive(Debug)]
pub(crate) struct UnreadWindows {
    pub app_name: String,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AppInfo {
    pub pid: Option<u32>,
    pub name: String,
}

#[derive(Debug, Default)]
pub(crate) struct AppListing {
    pub apps: Vec<AppInfo>,
    /// The application in front — also when it is not among `apps`. `None` is stated as "could not
    /// be named".
    pub frontmost: Option<String>,
}

/// Backend-defined identity of one window surface, opaque to the core.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WindowKey(String);

impl WindowKey {
    pub(crate) fn new(raw: impl Into<String>) -> Self {
        Self(raw.into())
    }

    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct WindowInfo {
    pub app_pid: Option<u32>,
    pub app_name: String,
    pub title: String,
    pub key: WindowKey,
    /// The window's frame in the observation space — the same space [`Observation::surface`]
    /// reports in — so the two can be compared directly.
    pub surface: SurfaceGeometry,
    pub focused: bool,
    pub rank: Option<usize>,
}

#[derive(Debug)]
pub(crate) struct Capture {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    claim: Claim,
}

impl Capture {
    /// A blank `width`×`height` RGBA buffer: the size is charged before the buffer exists and the
    /// memory is reserved FALLIBLY, so a buffer this tool chose to make fails the call instead of
    /// aborting. It comes back zeroed for a platform that draws into it.
    pub(crate) fn alloc(
        budget: &CaptureBudget,
        what: &str,
        width: u32,
        height: u32,
    ) -> anyhow::Result<Self> {
        let claim = budget.charge(what, width, height)?;
        let bytes = rgba_bytes(width, height);
        let mut rgba = reserved_bytes(bytes, what, (width, height))?;
        rgba.resize(bytes, 0);
        Ok(Self {
            width,
            height,
            rgba,
            claim,
        })
    }

    #[cfg_attr(not(any(target_os = "macos", test)), expect(dead_code))]
    pub(crate) fn from_pixels(
        budget: &CaptureBudget,
        what: &str,
        width: u32,
        height: u32,
        src: &[u8],
    ) -> anyhow::Result<Self> {
        debug_assert_eq!(src.len(), rgba_bytes(width, height));
        let claim = budget.charge(what, width, height)?;
        let mut rgba = reserved_bytes(src.len(), what, (width, height))?;
        rgba.extend_from_slice(src);
        Ok(Self::adopt(claim, width, height, rgba))
    }

    pub(crate) fn adopt(claim: Claim, width: u32, height: u32, rgba: Vec<u8>) -> Self {
        debug_assert_eq!(rgba.len(), rgba_bytes(width, height));
        Self {
            width,
            height,
            rgba,
            claim,
        }
    }

    pub(crate) fn into_parts(self) -> (u32, u32, Vec<u8>, Claim) {
        (self.width, self.height, self.rgba, self.claim)
    }
}

fn reserved_bytes(
    bytes: usize,
    what: &str,
    (width, height): (u32, u32),
) -> anyhow::Result<Vec<u8>> {
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(bytes).map_err(|e| {
        degraded(format!(
            "{what} could not be allocated ({bytes} bytes, {width}x{height}: {e}) — the \
                 machine is out of memory; retry, or capture a smaller surface"
        ))
    })?;
    Ok(buffer)
}

// reason: a claimed buffer is at most the ceiling, 512 MiB, which every usize holds.
#[expect(clippy::cast_possible_truncation)]
fn rgba_bytes(width: u32, height: u32) -> usize {
    (u64::from(width) * u64::from(height) * 4) as usize
}

/// One capture call's allowance of pixels, shared by every buffer the call holds at once. A
/// [`Claim`] is weighed before its buffer exists and gives its pixels back on drop, so the counter
/// is what the call holds. The call is serialized, so no stronger guarantee is needed.
#[derive(Debug, Clone, Default)]
pub(crate) struct CaptureBudget(Arc<AtomicU64>);

impl CaptureBudget {
    /// Claim `width`×`height` pixels of RGBA for `what`, or refuse naming the geometry and what the
    /// call already holds.
    pub(crate) fn charge(&self, what: &str, width: u32, height: u32) -> anyhow::Result<Claim> {
        let (width, height) = capture_size(what, width as usize, height as usize)?;
        let pixels = u64::from(width) * u64::from(height);
        let spent = self.0.fetch_add(pixels, Ordering::Relaxed) + pixels;
        if spent > CAPTURE_BUDGET_PIXELS {
            self.0.fetch_sub(pixels, Ordering::Relaxed);
            return Err(ceiling_refused(what, width, height, spent - pixels));
        }
        Ok(Claim {
            budget: Arc::clone(&self.0),
            pixels,
        })
    }

    #[cfg_attr(not(any(target_os = "linux", test)), expect(dead_code))]
    pub(crate) fn remaining(&self) -> u64 {
        CAPTURE_BUDGET_PIXELS.saturating_sub(self.0.load(Ordering::Relaxed))
    }

    #[cfg(test)]
    pub(crate) fn held(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
}

#[derive(Debug)]
pub(crate) struct Claim {
    budget: Arc<AtomicU64>,
    pixels: u64,
}

impl Drop for Claim {
    fn drop(&mut self) {
        self.budget.fetch_sub(self.pixels, Ordering::Relaxed);
    }
}

fn mib(pixels: u64) -> u64 {
    pixels.saturating_mul(4) / (1024 * 1024)
}

/// The surface a call addresses. `Focused` is where global input goes; `App` is an `a`-id,
/// re-resolved per call; `Window` is one exact window, identified by the backend's [`WindowKey`].
#[derive(Debug, Clone)]
pub(crate) enum TargetSpec {
    Focused,
    App {
        app_pid: Option<u32>,
        app_name: String,
    },
    Window {
        app_pid: Option<u32>,
        app_name: String,
        key: WindowKey,
        /// Title when enumerated — model-facing text, never identity: a rename keeps its `key`.
        label: String,
    },
    Screen,
}

impl TargetSpec {
    #[must_use]
    pub(crate) fn from_window(win: &WindowInfo) -> Self {
        TargetSpec::Window {
            app_pid: win.app_pid,
            app_name: win.app_name.clone(),
            key: win.key.clone(),
            label: win.title.clone(),
        }
    }

    #[must_use]
    pub(crate) fn app(&self) -> Option<(Option<u32>, &str)> {
        match self {
            TargetSpec::App {
                app_pid, app_name, ..
            }
            | TargetSpec::Window {
                app_pid, app_name, ..
            } => Some((*app_pid, app_name)),
            TargetSpec::Focused | TargetSpec::Screen => None,
        }
    }

    #[must_use]
    pub(crate) fn describe(&self) -> String {
        match self {
            TargetSpec::Focused => "the focused window of the frontmost app".to_string(),
            TargetSpec::App { app_name, .. } => {
                format!("the focused window of {app_name}")
            }
            TargetSpec::Window {
                app_name, label, ..
            } => window_description(app_name, label),
            TargetSpec::Screen => "the screen".to_string(),
        }
    }
}

#[must_use]
pub(crate) fn same_application(a: &TargetSpec, b: &TargetSpec) -> bool {
    match (a.app(), b.app()) {
        (Some((a_pid, a_name)), Some((b_pid, b_name))) => {
            (a_pid == b_pid && a_pid.is_some()) || a_name.eq_ignore_ascii_case(b_name)
        }
        _ => false,
    }
}

#[must_use]
pub(crate) fn window_description(app_name: &str, title: &str) -> String {
    match (app_name.is_empty(), title.is_empty()) {
        (false, false) => format!("window \"{title}\" of {app_name}"),
        (false, true) => format!("a window of {app_name}"),
        (true, false) => format!("window \"{title}\""),
        (true, true) => "the window".to_string(),
    }
}

/// The definition of surface identity: two specs are equal when they name the same surface, and the
/// registry hands the same id to equal specs. The pid, app name and label are snapshots for
/// messages.
impl PartialEq for TargetSpec {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (TargetSpec::Focused, TargetSpec::Focused)
            | (TargetSpec::Screen, TargetSpec::Screen) => true,
            (
                TargetSpec::App {
                    app_pid: a,
                    app_name: a_name,
                },
                TargetSpec::App {
                    app_pid: b,
                    app_name: b_name,
                },
            ) => a == b && a_name == b_name,
            (TargetSpec::Window { key: a_key, .. }, TargetSpec::Window { key: b_key, .. }) => {
                a_key == b_key
            }
            _ => false,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ElementAct {
    Press,
    SetValue {
        text: String,
    },
    /// Open the element's context menu through the accessibility layer.
    ShowMenu,
}

/// One window-management operation. `Move` carries the window's new position and optional size
/// in screen pixels.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum WindowOp {
    Minimize,
    Maximize,
    Restore,
    /// Move the window to `(x, y)` and, when both are given, resize it to `(width, height)`; a
    /// missing size keeps the window's own, so a minimized window can be moved without its frame.
    Move {
        x: f64,
        y: f64,
        width: Option<f64>,
        height: Option<f64>,
    },
    Close,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum MouseButton {
    Left,
    Right,
    Middle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Modifier {
    Cmd,
    Ctrl,
    Alt,
    Shift,
}

/// Tool scroll direction: `Down` and `Right` are the positive directions (the view moves down or
/// right, toward later content); `Up` and `Left` are negative.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, Default)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ScrollDirection {
    Up,
    #[default]
    Down,
    Left,
    Right,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum RawInput {
    Click {
        point: (f64, f64),
        button: MouseButton,
        double: bool,
        modifiers: Vec<Modifier>,
    },
    TypeText {
        text: String,
    },
    KeyChord {
        chord: String,
    },
    KeyHold {
        key: String,
        seconds: f64,
    },
    MouseMove {
        point: (f64, f64),
    },
    Scroll {
        point: Option<(f64, f64)>,
        direction: ScrollDirection,
        amount: u32,
    },
    Drag {
        from: (f64, f64),
        to: (f64, f64),
    },
}

/// Whether `input` on `target` has to reach a named window: typed text, a drag gesture and a wheel
/// aimed at a point, and only when the call names a window rather than the focused window or the
/// screen.
///
/// Everything else is global input and no result may report it as having acted on the observed
/// surface. A click at a point is not listed here: what lies under it is checked when it is sent.
/// This is the one definition of that rule, so the three backends cannot drift apart.
#[cfg_attr(
    not(any(target_os = "linux", target_os = "macos", target_os = "windows", test)),
    expect(dead_code)
)]
pub(crate) fn pinned_input(target: &TargetSpec, input: &RawInput) -> bool {
    matches!(target, TargetSpec::Window { .. } | TargetSpec::App { .. })
        && matches!(
            input,
            RawInput::TypeText { .. }
                | RawInput::Drag { .. }
                | RawInput::Scroll { point: Some(_), .. }
        )
}

/// Steps a raise is given to settle before the window is declared unable to come forward.
#[cfg_attr(not(any(target_os = "linux", target_os = "macos")), expect(dead_code))]
pub(crate) const RAISE_SETTLE_STEPS: usize = 4;

#[cfg_attr(not(any(target_os = "linux", target_os = "macos")), expect(dead_code))]
pub(crate) const RAISE_SETTLE_MS: u64 = 25;

/// How long an opened submenu is polled for its items, and the pause between polls. A batch's
/// time cap counts these polls too.
pub(crate) const SUBMENU_POLL_ATTEMPTS: usize = 8;

pub(crate) const SUBMENU_POLL: Duration = Duration::from_millis(75);

/// How long a launch waits for the application (or its window) to appear, and the pause between
/// polls. macOS cold-starts take seconds; Linux and Windows resolve the launched process from a
/// listing that settles in about two.
#[cfg(target_os = "macos")]
pub(crate) const LAUNCH_POLL_ATTEMPTS: usize = 50;
#[cfg(not(target_os = "macos"))]
pub(crate) const LAUNCH_POLL_ATTEMPTS: usize = 10;

pub(crate) const LAUNCH_POLL: Duration = Duration::from_millis(200);

/// How long a window transition (zoom, full screen) or an application activation is polled to
/// settle, and the pause between polls. The batch cap's launch ceiling uses the same budget.
pub(crate) const WINDOW_SETTLE_ATTEMPTS: usize = 20;

pub(crate) const WINDOW_SETTLE: Duration = Duration::from_millis(100);

/// The modifier aliases [`parse_key_chord`] accepts, advertised apart from a platform's tap keys.
#[cfg_attr(
    not(any(target_os = "macos", target_os = "linux", target_os = "windows", test)),
    expect(dead_code)
)]
pub(crate) const CHORD_MODIFIERS: &str = "ctrl/control, alt/option, shift, cmd/command";

/// What an unknown key is told on a platform: its tap keys and the chord modifiers, kept apart so
/// a name that taps a key is never confused with one that modifies a chord.
#[cfg_attr(
    not(any(target_os = "macos", target_os = "linux", target_os = "windows", test)),
    expect(dead_code)
)]
pub(crate) fn supported_keys(tap_keys: &str) -> String {
    format!("tap keys: {tap_keys}; chord modifiers: {CHORD_MODIFIERS}")
}

/// Parse a key chord string ("cmd+shift+t", "return") into modifiers and a single lowercased key
/// name.
#[cfg_attr(
    not(any(target_os = "macos", target_os = "linux", target_os = "windows", test)),
    expect(dead_code)
)]
pub(crate) fn parse_key_chord(chord: &str) -> anyhow::Result<(Vec<Modifier>, String)> {
    let parts: Vec<&str> = chord.split('+').map(str::trim).collect();
    if parts.is_empty() || parts.iter().any(|p| p.is_empty()) {
        anyhow::bail!(
            "invalid key chord '{chord}' — expected e.g. 'cmd+shift+t', 'return', 'ctrl+c'"
        );
    }
    let mut mods = Vec::new();
    let mut key: Option<String> = None;
    for part in parts {
        match part.to_ascii_lowercase().as_str() {
            "cmd" | "command" => mods.push(Modifier::Cmd),
            "ctrl" | "control" => mods.push(Modifier::Ctrl),
            "alt" | "option" => mods.push(Modifier::Alt),
            "shift" => mods.push(Modifier::Shift),
            other => {
                if key.is_some() {
                    anyhow::bail!(
                        "invalid key chord '{chord}' — too many key names; expected exactly one"
                    );
                }
                key = Some(other.to_string());
            }
        }
    }
    let key = key.ok_or_else(|| {
        anyhow::anyhow!("invalid key chord '{chord}' — no key name given (only modifiers)")
    })?;
    Ok((mods, key))
}

/// Every name an advertised key list stands for: `x/y` is either alias, `a-z` and `0-9` are their
/// characters, and `f1..f12` is the numbered range.
#[cfg(test)]
pub(crate) fn expand_key_names(list: &str) -> Vec<String> {
    let mut names = Vec::new();
    for token in list.split(',').map(str::trim) {
        if let Some((from, to)) = token.split_once("..")
            && let (Some(from), Some(to)) = (from.strip_prefix('f'), to.strip_prefix('f'))
            && let (Ok(from), Ok(to)) = (from.parse::<u32>(), to.parse::<u32>())
        {
            names.extend((from..=to).map(|n| format!("f{n}")));
        } else if token == "a-z" {
            names.extend(('a'..='z').map(|c| c.to_string()));
        } else if token == "0-9" {
            names.extend(('0'..='9').map(|c| c.to_string()));
        } else {
            names.extend(token.split('/').map(str::to_string));
        }
    }
    names
}

// The tool checks every argument before taking the action lock, and each backend rechecks at entry,
// so a bad call costs a round trip rather than a lock; text past its cap is refused with the count
// and the cap, never with the rejected value.

pub(crate) fn check_arg_len(field: &str, value: &str) -> anyhow::Result<()> {
    let len = value.chars().count();
    if len > MAX_ARG_CHARS {
        anyhow::bail!("{field} is too long: {len} chars (max {MAX_ARG_CHARS})");
    }
    Ok(())
}

pub(crate) fn check_scroll_amount(amount: u32) -> anyhow::Result<()> {
    if !(1..=MAX_SCROLL_AMOUNT).contains(&amount) {
        anyhow::bail!("scroll amount must be 1-{MAX_SCROLL_AMOUNT} ticks — got {amount}");
    }
    Ok(())
}

pub(crate) fn check_point(field: &str, nx: f64, ny: f64) -> anyhow::Result<()> {
    if !nx.is_finite()
        || !ny.is_finite()
        || !(0.0..=NORMALIZED_MAX).contains(&nx)
        || !(0.0..=NORMALIZED_MAX).contains(&ny)
    {
        anyhow::bail!(
            "{field} ({nx}, {ny}) is out of range — coordinates are normalized 0-{NORMALIZED_MAX}"
        );
    }
    Ok(())
}

/// Refuse a region outside 0-1000 or enclosing no area; reversed corners name the same region, so
/// only a zero-extent one is refused — it would become a single pixel standing for an area the call
/// never named.
#[expect(clippy::float_cmp)] // an exact repeat of a corner encloses nothing
pub(crate) fn check_region(region: &Region) -> anyhow::Result<()> {
    for (field, v) in [
        ("x0", region.x0),
        ("y0", region.y0),
        ("x1", region.x1),
        ("y1", region.y1),
    ] {
        if !v.is_finite() || !(0.0..=NORMALIZED_MAX).contains(&v) {
            anyhow::bail!(
                "region corner {field} is {v} — corners are normalized 0-{NORMALIZED_MAX}"
            );
        }
    }
    if region.x0 == region.x1 || region.y0 == region.y1 {
        anyhow::bail!(
            "region [{}, {}, {}, {}] encloses no area — x0 and x1, and y0 and y1, must differ",
            region.x0,
            region.y0,
            region.x1,
            region.y1
        );
    }
    Ok(())
}

/// The bounds a backend's input entry checks before it starts any work. A chord's syntax is the
/// backend's.
#[cfg_attr(
    not(any(target_os = "macos", target_os = "linux", target_os = "windows", test)),
    expect(dead_code)
)]
pub(crate) fn check_raw_input(input: &RawInput) -> anyhow::Result<()> {
    match input {
        RawInput::Click { point, .. } => check_point("click point", point.0, point.1),
        RawInput::Scroll { point, amount, .. } => {
            check_scroll_amount(*amount)?;
            point.map_or(Ok(()), |(x, y)| check_point("scroll anchor", x, y))
        }
        RawInput::Drag { from, to } => {
            check_point("drag start", from.0, from.1)?;
            check_point("drag end", to.0, to.1)
        }
        RawInput::TypeText { text } => check_arg_len("text", text),
        RawInput::KeyChord { .. } => Ok(()),
        RawInput::KeyHold { key, seconds } => {
            check_arg_len("key", key)?;
            if !seconds.is_finite() || *seconds <= 0.0 || *seconds > MAX_HOLD_SECS {
                anyhow::bail!("hold seconds must be in (0, {MAX_HOLD_SECS}] — got {seconds}");
            }
            Ok(())
        }
        RawInput::MouseMove { point } => check_point("move point", point.0, point.1),
    }
}

#[cfg_attr(
    not(any(target_os = "macos", target_os = "linux", target_os = "windows", test)),
    expect(dead_code)
)]
pub(crate) fn normalized_to_surface(
    nx: f64,
    ny: f64,
    geo: &SurfaceGeometry,
) -> anyhow::Result<(f64, f64)> {
    check_point("coordinates", nx, ny)?;
    Ok((
        geo.x + nx / NORMALIZED_MAX * geo.width,
        geo.y + ny / NORMALIZED_MAX * geo.height,
    ))
}

#[must_use]
pub(crate) fn surface_local(global: (f64, f64), geo: &SurfaceGeometry) -> (f64, f64) {
    (global.0 - geo.x, global.1 - geo.y)
}

#[must_use]
pub(crate) fn placed_point(local: (f64, f64), geo: &SurfaceGeometry) -> String {
    format!(
        "({:.1}, {:.1}) of {:.0}x{:.0}",
        local.0, local.1, geo.width, geo.height
    )
}

pub(crate) fn surface_to_normalized(
    ax: f64,
    ay: f64,
    geo: &SurfaceGeometry,
) -> anyhow::Result<(f64, f64)> {
    if !ax.is_finite() || !ay.is_finite() || geo.width <= 0.0 || geo.height <= 0.0 {
        anyhow::bail!("invalid cursor position or surface geometry");
    }
    let nx = ((ax - geo.x) / geo.width * NORMALIZED_MAX).clamp(0.0, NORMALIZED_MAX);
    let ny = ((ay - geo.y) / geo.height * NORMALIZED_MAX).clamp(0.0, NORMALIZED_MAX);
    Ok((nx, ny))
}

/// Why a window-relative element frame has no normalized centre.
#[cfg_attr(
    not(any(target_os = "macos", target_os = "linux", test)),
    expect(dead_code)
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CenterError {
    Frame,
    Surface,
}

/// A window-relative element frame's centre in normalized 0-1000 surface coordinates.
#[cfg_attr(
    not(any(target_os = "macos", target_os = "linux", test)),
    expect(dead_code)
)]
pub(crate) fn normalized_center(
    frame: (f64, f64, f64, f64),
    surface: &SurfaceGeometry,
) -> Result<(f64, f64), CenterError> {
    let (x, y, w, h) = frame;
    if !x.is_finite() || !y.is_finite() || !w.is_finite() || !h.is_finite() {
        return Err(CenterError::Frame);
    }
    if !surface.width.is_finite()
        || !surface.height.is_finite()
        || surface.width <= 0.0
        || surface.height <= 0.0
    {
        return Err(CenterError::Surface);
    }
    let local = SurfaceGeometry {
        x: 0.0,
        y: 0.0,
        width: surface.width,
        height: surface.height,
    };
    surface_to_normalized(x + w / 2.0, y + h / 2.0, &local).map_err(|_| CenterError::Frame)
}

#[must_use]
pub(crate) fn contains_point(geo: &SurfaceGeometry, ax: f64, ay: f64) -> bool {
    ax >= geo.x && ax < geo.x + geo.width && ay >= geo.y && ay < geo.y + geo.height
}

/// Map a normalized region to an integer pixel rect `(x, y, w, h)` of the captured image (corners
/// ordered, clamped). The image's own size is the space, so a crop cannot target another surface.
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub(crate) fn region_to_pixels(
    region: &Region,
    px_w: u32,
    px_h: u32,
) -> anyhow::Result<(u32, u32, u32, u32)> {
    check_region(region)?;
    let (x0, x1) = (region.x0.min(region.x1), region.x0.max(region.x1));
    let (y0, y1) = (region.y0.min(region.y1), region.y0.max(region.y1));
    let px = |n: f64, total: u32| -> u32 {
        ((n / NORMALIZED_MAX * f64::from(total)).round() as u32).min(total)
    };
    let left = px(x0, px_w);
    let right = px(x1, px_w);
    let top = px(y0, px_h);
    let bottom = px(y1, px_h);
    let x = left.min(px_w.saturating_sub(1));
    let y = top.min(px_h.saturating_sub(1));
    let w = right
        .saturating_sub(left)
        .max(1)
        .min(px_w.saturating_sub(x));
    let h = bottom
        .saturating_sub(top)
        .max(1)
        .min(px_h.saturating_sub(y));
    Ok((x, y, w, h))
}

/// Crop a rect out of a capture, clamping to the image bounds; the copy is charged to the call.
pub(crate) fn crop_rgba(
    cap: &Capture,
    rect: (u32, u32, u32, u32),
    budget: &CaptureBudget,
    what: &str,
) -> anyhow::Result<Capture> {
    let (x, y, w, h) = rect;
    if cap.width == 0 || cap.height == 0 {
        anyhow::bail!("crop_rgba: source capture is empty");
    }
    let x = x.min(cap.width.saturating_sub(1));
    let y = y.min(cap.height.saturating_sub(1));
    let w = w.min(cap.width - x).max(1);
    let h = h.min(cap.height - y).max(1);

    let claim = budget.charge(what, w, h)?;
    let stride = cap.width as usize * 4;
    let row_bytes = w as usize * 4;
    let mut rgba = reserved_bytes(row_bytes * h as usize, what, (w, h))?;
    for index in 0..h as usize {
        let start = (y as usize + index) * stride + x as usize * 4;
        rgba.extend_from_slice(&cap.rgba[start..start + row_bytes]);
    }
    Ok(Capture::adopt(claim, w, h, rgba))
}

#[cfg_attr(
    not(any(target_os = "macos", target_os = "linux", target_os = "windows", test)),
    expect(dead_code)
)]
pub(crate) fn blit_rgba(
    dest: &mut [u8],
    dest_w: usize,
    dest_h: usize,
    src: &Capture,
    dx: usize,
    dy: usize,
) {
    let (src_w, src_h) = (src.width as usize, src.height as usize);
    if dx >= dest_w || dy >= dest_h {
        return;
    }
    let row_copy = (dest_w - dx).min(src_w);
    let rows = (dest_h - dy).min(src_h);
    for r in 0..rows {
        let src_start = r * src_w * 4;
        let dst_start = (dy + r) * dest_w * 4 + dx * 4;
        dest[dst_start..dst_start + row_copy * 4]
            .copy_from_slice(&src.rgba[src_start..src_start + row_copy * 4]);
    }
}

/// Scale between an accessibility coordinate space and captured pixels: `a11y_screen` is the whole
/// screen as the accessibility stack reports it, `pixels` a full-screen capture's size. `None` when
/// the two cannot be reconciled — non-positive extents, axes that disagree, or a space larger than
/// the capture — so a caller can refuse instead of cropping the wrong part of the screen. Only
/// extents are compared: an origin offset is not detectable without a second anchor.
#[cfg_attr(not(any(target_os = "linux", test)), expect(dead_code))]
pub(crate) fn a11y_scale(a11y_screen: &SurfaceGeometry, pixels: (u32, u32)) -> Option<f64> {
    let (px, py) = (f64::from(pixels.0), f64::from(pixels.1));
    if a11y_screen.width <= 0.0 || a11y_screen.height <= 0.0 || px <= 0.0 || py <= 0.0 {
        return None;
    }
    let (sx, sy) = (px / a11y_screen.width, py / a11y_screen.height);
    if !sx.is_finite() || !sy.is_finite() || sx < 0.99 {
        return None;
    }
    if (sx - sy).abs() > 0.02 * sx {
        return None;
    }
    Some(f64::midpoint(sx, sy))
}

#[cfg_attr(not(any(target_os = "linux", test)), expect(dead_code))]
pub(crate) fn scale_geometry(geo: SurfaceGeometry, scale: f64) -> SurfaceGeometry {
    SurfaceGeometry {
        x: geo.x * scale,
        y: geo.y * scale,
        width: geo.width * scale,
        height: geo.height * scale,
    }
}

#[cfg_attr(not(any(target_os = "linux", test)), expect(dead_code))] // only the Linux backend calls this; the byte-order test exercises it everywhere
pub(crate) fn x11_pixels_to_rgba(
    data: &[u8],
    width: u32,
    height: u32,
    depth: u8,
    lsb_first: bool,
    budget: &CaptureBudget,
) -> Result<Capture, anyhow::Error> {
    if depth != 24 && depth != 32 {
        return Err(degraded(format!(
            "unsupported X11 depth {depth} (need 24/32)"
        )));
    }
    let mut cap = Capture::alloc(budget, "a display tile", width, height)?;
    if data.len() < cap.rgba.len() {
        anyhow::bail!("short X11 image body: {} < {}", data.len(), cap.rgba.len());
    }
    for (out, px) in cap
        .rgba
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(data.as_chunks::<4>().0)
    {
        *out = if lsb_first {
            [px[2], px[1], px[0], 0xff]
        } else {
            [px[1], px[2], px[3], 0xff]
        };
    }
    Ok(cap)
}

#[cfg_attr(not(target_os = "linux"), expect(dead_code))] // only the Linux backend calls this
pub(crate) fn portal_uri_to_path(uri: &str) -> Result<PathBuf, anyhow::Error> {
    let stripped = uri
        .strip_prefix("file://")
        .ok_or_else(|| degraded(format!("portal uri is not a file uri: {uri}")))?;
    let path = if stripped.starts_with('/') {
        stripped
    } else {
        match stripped.find('/') {
            Some(idx) => {
                let (host, path) = stripped.split_at(idx);
                if host != "localhost" {
                    return Err(degraded("portal uri has unsupported host"));
                }
                path
            }
            None => {
                return Err(degraded("portal uri has unsupported host"));
            }
        }
    };
    let bytes = path.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    let bad_escape = || degraded(format!("bad percent-escape in portal uri: {uri}"));
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let hex = bytes.get(i + 1..i + 3).ok_or_else(bad_escape)?;
            let hex = std::str::from_utf8(hex).map_err(|_| bad_escape())?;
            let byte = u8::from_str_radix(hex, 16).map_err(|_| bad_escape())?;
            out.push(byte);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    let s = String::from_utf8(out)
        .map_err(|_| degraded(format!("portal uri is not valid UTF-8: {uri}")))?;
    Ok(PathBuf::from(s))
}

/// Window extents → pixel rect inside a screen-channel capture: true rect intersection in buffer
/// space.
#[cfg_attr(
    not(any(target_os = "linux", target_os = "windows")),
    expect(dead_code)
)] // the Linux and Windows backends call this
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub(crate) fn window_capture_rect(
    win: &SurfaceGeometry,
    screen: &SurfaceGeometry,
) -> Result<(u32, u32, u32, u32), anyhow::Error> {
    if win.width <= 0.0 || win.height <= 0.0 {
        return Err(degraded(
            "the window has no visible area — it is minimized or off-screen; restore it and retry",
        ));
    }
    let x0 = (win.x - screen.x).max(0.0);
    let y0 = (win.y - screen.y).max(0.0);
    let x1 = (win.x + win.width - screen.x).min(screen.width);
    let y1 = (win.y + win.height - screen.y).min(screen.height);
    if x1 <= x0 || y1 <= y0 {
        return Err(degraded(
            "the window lies entirely outside the captured screen — it is on another display or \
             minimized; screenshot with target: \"screen\" shows the desktop instead",
        ));
    }
    Ok((
        x0.round() as u32,
        y0.round() as u32,
        (x1 - x0).round().max(1.0) as u32,
        (y1 - y0).round().max(1.0) as u32,
    ))
}

// Two lifetimes. Element refs and the observation they were minted from belong to the turn.
// Application and window ids, the last observed surface and each surface's look belong to the
// session: only [`end_session`] ends them early, and a call outside an agent run stores nothing
// session-scoped.

struct ObservationCache {
    target: TargetSpec,
    refs: HashMap<String, Locator>,
}

static LAST_OBSERVATION: LazyLock<Mutex<HashMap<String, ObservationCache>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

pub(crate) const MAX_LOOKS: usize = 4;

/// What one observation showed of one surface: the baseline every "moved/resized/changed"
/// statement is measured against. One record per surface; each successful observation replaces it.
#[derive(Debug)]
pub(crate) struct Look {
    pub target: TargetSpec,
    pub obs: Observation,
    pub counts: Counts,
    pub taken_at: Instant,
}

/// The remembered look of each session's surfaces (see [`Look`]).
static LOOKS: LazyLock<Mutex<HashMap<String, Vec<Arc<Look>>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

static LAST_SURFACE: LazyLock<Mutex<HashMap<String, TargetSpec>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

#[must_use]
pub(crate) fn agent_key() -> String {
    crate::agent::current_agent_id()
        .unwrap_or_else(|| crate::agent::role::DIAGNOSTICS_ROLE.to_string())
}

pub(crate) fn store_observation(target: TargetSpec, obs: &Observation) {
    let mut refs = HashMap::new();
    let mut counter = 0usize;
    let mut path = Vec::new();
    assign_refs(&obs.root, &mut path, &mut refs, &mut counter);
    let cache = ObservationCache { target, refs };
    let key = agent_key();
    let mut guard = LAST_OBSERVATION.lock().unwrap_poison();
    guard.insert(key, cache);
}

fn assign_refs(
    node: &UiNode,
    path: &mut Vec<usize>,
    refs: &mut HashMap<String, Locator>,
    counter: &mut usize,
) {
    *counter += 1;
    refs.insert(
        format!("e{counter}"),
        Locator {
            path: path.clone(),
            role: node.role.clone(),
            name: node.name.clone(),
            frame: node.frame,
        },
    );
    for (idx, child) in node.children.iter().enumerate() {
        path.push(idx);
        assign_refs(child, path, refs, counter);
        path.pop();
    }
}

pub(crate) fn resolve_ref(reference: &str) -> anyhow::Result<(Locator, TargetSpec)> {
    let key = agent_key();
    let guard = LAST_OBSERVATION.lock().unwrap_poison();
    let cache = guard.get(&key).ok_or_else(|| {
        stale_element(format!(
            "ref {reference} is not resolvable — no observation cached; run observe first"
        ))
    })?;
    let locator = cache.refs.get(reference).ok_or_else(|| {
        stale_element(
            format!("ref {reference} is not resolvable — the observed tree changed or expired; run observe again"),
        )
    })?;
    Ok((locator.clone(), cache.target.clone()))
}

/// Remember `obs` as the look of `target`'s surface: the record every later statement about that
/// surface is measured against.
///
/// Any successful observation that records a surface calls this — a full observation, a
/// post-action read-back, a stale refresh or a coordinate preflight — and it replaces the previous
/// record of the same surface, keyed by the window so an application id that now names another
/// window has nothing to compare against rather than a fabricated move. Beyond [`MAX_LOOKS`]
/// surfaces the least recently looked at is dropped.
pub(crate) fn remember_look(target: &TargetSpec, obs: Observation, counts: Counts) {
    let look = Look {
        target: target.clone(),
        obs,
        counts,
        taken_at: Instant::now(),
    };
    let mut guard = LOOKS.lock().unwrap_poison();
    let entries = guard.entry(agent_key()).or_default();
    entries.retain(|existing| existing.target != *target);
    entries.insert(0, Arc::new(look));
    entries.truncate(MAX_LOOKS);
}

/// Read one surface's remembered look; reading never reorders. Only a recorded observation counts
/// as looking at a surface, so the surface a full set drops first is the one least recently looked
/// at.
pub(crate) fn with_look(target: &TargetSpec) -> Option<Arc<Look>> {
    let guard = LOOKS.lock().unwrap_poison();
    let entries = guard.get(&agent_key())?;
    entries.iter().find(|look| look.target == *target).cloned()
}

pub(crate) fn remembered_geometry(target: &TargetSpec) -> Option<(SurfaceGeometry, Instant)> {
    with_look(target).map(|look| (look.obs.surface, look.taken_at))
}

/// Forget the remembered look of a surface confirmed gone — by id, by ref, or as the last observed
/// surface. A window takes its own record; an application that quit takes every record of its
/// windows.
pub(crate) fn forget_look(target: &TargetSpec) {
    forget_where(|look| match target {
        TargetSpec::Window { .. } => look.target == *target,
        TargetSpec::App { .. } => same_application(&look.target, target),
        TargetSpec::Focused | TargetSpec::Screen => false,
    });
}

/// Forget the remembered look of an application a failed call named without an id.
pub(crate) fn forget_look_of_app_argument(arg: &str) {
    let (name, pid) = app_argument(arg);
    forget_where(|look| {
        app_argument_matches(&look.target, name, pid)
            || look.obs.app_name.eq_ignore_ascii_case(name)
    });
}

/// An application argument split into its trimmed text and the pid it parses as, if any.
fn app_argument(arg: &str) -> (&str, Option<u32>) {
    let name = arg.trim();
    (name, name.parse::<u32>().ok())
}

/// Whether a target's application is the one an application argument names, by pid or by name.
fn app_argument_matches(target: &TargetSpec, name: &str, pid: Option<u32>) -> bool {
    target.app().is_some_and(|(target_pid, app_name)| {
        pid.is_some_and(|pid| target_pid == Some(pid)) || app_name.eq_ignore_ascii_case(name)
    })
}

fn forget_where(gone: impl Fn(&Look) -> bool) {
    let mut guard = LOOKS.lock().unwrap_poison();
    if let Some(entries) = guard.get_mut(&agent_key()) {
        entries.retain(|look| !gone(look));
    }
}

#[must_use]
pub(crate) fn look_age(since: Instant) -> String {
    let secs = since.elapsed().as_secs();
    match (secs / 60, secs % 60) {
        (0, s) => format!("{s}s ago"),
        (m, s) => format!("{m}m {s}s ago"),
    }
}

/// Whether the caller's live refs belong to `target` — the one condition under which a narrow look
/// may print refs.
#[must_use]
pub(crate) fn refs_belong_to(target: &TargetSpec) -> bool {
    let guard = LAST_OBSERVATION.lock().unwrap_poison();
    guard
        .get(&agent_key())
        .is_some_and(|cache| cache.target == *target)
}

/// The surface the calling session last observed or captured. A call with no explicit target
/// addresses it, so a focus shift never retargets a different surface, and a call whose surface is
/// gone fails.
#[must_use]
pub(crate) fn last_surface() -> Option<TargetSpec> {
    let guard = LAST_SURFACE.lock().unwrap_poison();
    guard.get(&crate::agent::current_agent_id()?).cloned()
}

/// Pin the surface the calling agent last observed or captured; only a successful call pins.
pub(crate) fn set_last_surface(target: TargetSpec) {
    let Some(key) = crate::agent::current_agent_id() else {
        return;
    };
    LAST_SURFACE.lock().unwrap_poison().insert(key, target);
}

fn forget_last_surface_where(gone: impl Fn(&TargetSpec) -> bool) {
    let Some(key) = crate::agent::current_agent_id() else {
        return;
    };
    let mut guard = LAST_SURFACE.lock().unwrap_poison();
    if guard.get(&key).is_some_and(gone) {
        guard.remove(&key);
    }
}

/// Unpin the last surface when it names `target`: a window by its own record, an application by
/// any of its windows — a surface confirmed gone must not stay the target of a target-less call.
pub(crate) fn forget_last_surface(target: &TargetSpec) {
    forget_last_surface_where(|last| match target {
        TargetSpec::Window { .. } => last == target,
        TargetSpec::App { .. } => same_application(last, target),
        TargetSpec::Focused | TargetSpec::Screen => false,
    });
}

/// Unpin the last surface when it names the application argument (a pid or a name).
pub(crate) fn forget_last_surface_of_app_argument(arg: &str) {
    forget_last_surface_where(|last| {
        let (name, pid) = app_argument(arg);
        app_argument_matches(last, name, pid)
    });
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IdClass {
    App,
    Window,
}

impl IdClass {
    /// The class an argument of one of this tool's id shapes names (`a12`, `w3`); `None` for
    /// anything else, so a name or a pid is never read as an id.
    fn of_id(text: &str) -> Option<Self> {
        let mut chars = text.chars();
        let class = match chars.next()? {
            'a' => Self::App,
            'w' => Self::Window,
            _ => return None,
        };
        let rest = chars.as_str();
        (!rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit())).then_some(class)
    }

    /// The next id of this class — opaque to the model: only equality with a stored entry matters.
    fn mint(self) -> String {
        let counter = match self {
            Self::App => &NEXT_APP,
            Self::Window => &NEXT_WINDOW,
        };
        let next = counter.fetch_add(1, Ordering::Relaxed) + 1;
        let prefix = match self {
            Self::App => 'a',
            Self::Window => 'w',
        };
        format!("{prefix}{next}")
    }
}

/// Where this process's numbering starts: the epoch time in milliseconds at the first mint.
static ID_BASE: LazyLock<u64> = LazyLock::new(crate::util::unix_millis);

/// The id counters, seeded from [`ID_BASE`]. They only ever move forward.
static NEXT_APP: LazyLock<AtomicU64> = LazyLock::new(|| AtomicU64::new(*ID_BASE));
static NEXT_WINDOW: LazyLock<AtomicU64> = LazyLock::new(|| AtomicU64::new(*ID_BASE));

type SessionTargets = Vec<(String, TargetSpec)>;

/// The ids each session holds, keyed by the session's agent id. Nothing is evicted: an entry dies
/// with its surface or its session, so no size limit costs the caller an id it was given.
static TARGETS: LazyLock<Mutex<HashMap<String, SessionTargets>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

pub(crate) fn store_app_targets(apps: &[TargetSpec]) -> Vec<String> {
    store_targets(IdClass::App, apps)
}

pub(crate) fn store_window_targets(windows: &[TargetSpec]) -> Vec<String> {
    store_targets(IdClass::Window, windows)
}

/// Store one enumeration's surfaces and return their ids in the same order: an already-enumerated
/// surface keeps its id.
fn store_targets(class: IdClass, surfaces: &[TargetSpec]) -> Vec<String> {
    let Some(key) = crate::agent::current_agent_id() else {
        return surfaces.iter().map(|_| class.mint()).collect();
    };
    let mut guard = TARGETS.lock().unwrap_poison();
    let entries = guard.entry(key).or_default();
    let mut ids = Vec::with_capacity(surfaces.len());
    for surface in surfaces {
        if let Some(position) = entries.iter().position(|(_, stored)| stored == surface) {
            let (id, stored) = &mut entries[position];
            ids.push(id.clone());
            *stored = surface.clone();
            continue;
        }
        let id = class.mint();
        entries.push((id.clone(), surface.clone()));
        ids.push(id);
    }
    ids
}

pub(crate) fn get_target(id: &str) -> Option<TargetSpec> {
    let guard = TARGETS.lock().unwrap_poison();
    let entries = guard.get(&crate::agent::current_agent_id()?)?;
    entries
        .iter()
        .find(|(stored, _)| stored == id)
        .map(|(_, surface)| surface.clone())
}

fn forget_target_where(gone: impl Fn(&str, &TargetSpec) -> bool) {
    let Some(key) = crate::agent::current_agent_id() else {
        return;
    };
    let mut guard = TARGETS.lock().unwrap_poison();
    if let Some(entries) = guard.get_mut(&key) {
        entries.retain(|(id, surface)| !gone(id, surface));
    }
}

/// Drop the id a call confirmed gone, so the table follows only surfaces that still exist.
pub(crate) fn forget_target(id: &str) {
    forget_target_where(|stored, _| stored == id);
}

/// Drop every id that names `surface`, so a surface confirmed gone cannot survive under another
/// id the session was given for it.
pub(crate) fn forget_target_of(surface: &TargetSpec) {
    forget_target_where(|_, stored| stored == surface);
}

pub(crate) fn resolve_target(target: &str) -> anyhow::Result<TargetSpec> {
    if target == "screen" {
        return Ok(TargetSpec::Screen);
    }
    get_target(target).ok_or_else(|| unknown_identifier(target))
}

#[must_use]
pub(crate) fn is_identifier(text: &str) -> bool {
    IdClass::of_id(text).is_some()
}

/// The refusal for an argument that is not a target this tool knows.
pub(crate) fn unknown_identifier(arg: &str) -> anyhow::Error {
    let (what, next) = match IdClass::of_id(arg) {
        Some(IdClass::App) => (
            "an application",
            "list applications again with the 'apps' action",
        ),
        Some(IdClass::Window) => ("a window", "list windows again with the 'windows' action"),
        None => {
            return anyhow!(
                "unknown target '{arg}' — a target is an id printed by the 'apps' or 'windows' \
                 action, or \"screen\""
            );
        }
    };
    anyhow!(
        "unknown identifier '{arg}' — the tool no longer knows {what} by this id; {next} and use \
         the id it prints"
    )
}

/// Clear the state one turn owns, at agent-run end: element refs never outlive the run. Stored ids,
/// remembered looks and the last surface are kept — they last as long as the session.
pub(crate) fn cleanup_turn(key: &str) {
    let mut guard = LAST_OBSERVATION.lock().unwrap_poison();
    guard.remove(key);
}

/// End everything a session minted: its ids, the last observed surface and every remembered look.
/// The tool's `end_session` is the single caller, reached only where the session store deletes the
/// conversation.
#[cfg(test)]
pub(crate) fn end_session(key: &str) {
    TARGETS.lock().unwrap_poison().remove(key);
    LAST_SURFACE.lock().unwrap_poison().remove(key);
    LOOKS.lock().unwrap_poison().remove(key);
}

fn normalized_role(role: &str) -> &str {
    role.strip_prefix("AX").unwrap_or(role)
}

fn is_interactive(node: &UiNode) -> bool {
    if !node.actions.is_empty() {
        return true;
    }
    let role = normalized_role(&node.role);
    INTERACTIVE_ROLES
        .iter()
        .any(|r| r.eq_ignore_ascii_case(role))
}

/// Whether an element frame overlaps the surface's own local rectangle.
fn frame_overlaps_surface(frame: (f64, f64, f64, f64), surface: &SurfaceGeometry) -> bool {
    let (x, y, w, h) = frame;
    x.is_finite()
        && y.is_finite()
        && w.is_finite()
        && h.is_finite()
        && w > 0.0
        && h > 0.0
        && x + w > 0.0
        && y + h > 0.0
        && x < surface.width
        && y < surface.height
}

/// Ceiling on element marks drawn onto one capture: the label pass stays cheap on a dense tree.
pub(crate) const MAX_MARKED_ELEMENTS: usize = 200;
/// Draw the observed interactive elements' refs onto `cap`, using the same pre-order numbering as
/// [`assign_refs`]. Returns `(marked, eligible)`: eligible counts interactive nodes whose frames
/// overlap the surface; marked is how many actually got a rectangle and label.
pub(crate) fn mark_elements(cap: &mut Capture, obs: &Observation) -> (usize, usize) {
    let mut candidates = Vec::new();
    let mut counter = 0usize;
    collect_markable(&obs.root, &obs.surface, &mut counter, &mut candidates);
    let eligible = candidates.len();
    if eligible == 0
        || cap.width == 0
        || cap.height == 0
        || !obs.surface.width.is_finite()
        || !obs.surface.height.is_finite()
        || obs.surface.width <= 0.0
        || obs.surface.height <= 0.0
    {
        return (0, eligible);
    }
    let sx = f64::from(cap.width) / obs.surface.width;
    let sy = f64::from(cap.height) / obs.surface.height;
    if !sx.is_finite() || !sy.is_finite() || sx <= 0.0 || sy <= 0.0 {
        return (0, eligible);
    }
    let mut marked = 0usize;
    for (number, frame) in candidates.into_iter().take(MAX_MARKED_ELEMENTS) {
        let Some(rect) = frame_to_pixels(frame, sx, sy, cap.width, cap.height) else {
            continue;
        };
        draw_mark(cap, rect, &format!("e{number}"));
        marked += 1;
    }
    (marked, eligible)
}

type MarkCandidate = (usize, (f64, f64, f64, f64));

fn collect_markable(
    node: &UiNode,
    surface: &SurfaceGeometry,
    counter: &mut usize,
    out: &mut Vec<MarkCandidate>,
) {
    *counter += 1;
    if let Some(frame) = node.frame
        && is_interactive(node)
        && frame_overlaps_surface(frame, surface)
    {
        out.push((*counter, frame));
    }
    for child in &node.children {
        collect_markable(child, surface, counter, out);
    }
}

#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn frame_to_pixels(
    frame: (f64, f64, f64, f64),
    sx: f64,
    sy: f64,
    cap_w: u32,
    cap_h: u32,
) -> Option<(u32, u32, u32, u32)> {
    let (x, y, w, h) = frame;
    let x0 = (x * sx).clamp(0.0, f64::from(cap_w)).floor() as u32;
    let y0 = (y * sy).clamp(0.0, f64::from(cap_h)).floor() as u32;
    let x1 = ((x + w) * sx).clamp(0.0, f64::from(cap_w)).ceil() as u32;
    let y1 = ((y + h) * sy).clamp(0.0, f64::from(cap_h)).ceil() as u32;
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some((x0, y0, x1 - x0, y1 - y0))
}

fn draw_mark(cap: &mut Capture, rect: (u32, u32, u32, u32), label: &str) {
    let (x, y, w, h) = rect;
    draw_rect_outline(cap, rect, 3, [0, 0, 0, 255]);
    if w > 6 && h > 6 {
        draw_rect_outline(cap, (x + 2, y + 2, w - 4, h - 4), 1, [255, 220, 0, 255]);
    } else {
        draw_rect_outline(cap, rect, 1, [255, 220, 0, 255]);
    }
    draw_label(cap, rect, label);
}

fn draw_rect_outline(
    cap: &mut Capture,
    rect: (u32, u32, u32, u32),
    thickness: u32,
    color: [u8; 4],
) {
    let (left, top, width, height) = rect;
    if width == 0 || height == 0 {
        return;
    }
    let band = thickness.max(1).min(width).min(height);
    fill_rect(cap, left, top, width, band, color);
    fill_rect(
        cap,
        left,
        top + height.saturating_sub(band),
        width,
        band,
        color,
    );
    fill_rect(cap, left, top, band, height, color);
    fill_rect(
        cap,
        left + width.saturating_sub(band),
        top,
        band,
        height,
        color,
    );
}

fn fill_rect(cap: &mut Capture, x: u32, y: u32, w: u32, h: u32, color: [u8; 4]) {
    if w == 0 || h == 0 {
        return;
    }
    let x_end = x.saturating_add(w).min(cap.width);
    let y_end = y.saturating_add(h).min(cap.height);
    if x >= x_end || y >= y_end {
        return;
    }
    let stride = cap.width as usize * 4;
    for row in y as usize..y_end as usize {
        for col in x as usize..x_end as usize {
            let idx = row * stride + col * 4;
            cap.rgba[idx..idx + 4].copy_from_slice(&color);
        }
    }
}

const MARK_GLYPH_W: u32 = 5;
const MARK_GLYPH_H: u32 = 7;
const MARK_GLYPH_SCALE: u32 = 3;
const MARK_GLYPH_GAP: u32 = 1;

fn draw_label(cap: &mut Capture, rect: (u32, u32, u32, u32), text: &str) {
    let count = u32::try_from(text.chars().count()).unwrap_or(u32::MAX);
    if count == 0 {
        return;
    }
    let char_w = MARK_GLYPH_W * MARK_GLYPH_SCALE;
    let char_h = MARK_GLYPH_H * MARK_GLYPH_SCALE;
    let text_w = count
        .saturating_mul(char_w + MARK_GLYPH_GAP)
        .saturating_sub(MARK_GLYPH_GAP);
    let pad = 2u32;
    let box_w = text_w.saturating_add(pad * 2);
    let box_h = char_h.saturating_add(pad * 2);
    let (rx, ry, _, _) = rect;
    let mut bx = rx.saturating_add(2);
    let mut by = ry.saturating_add(2);
    if bx.saturating_add(box_w) > cap.width {
        bx = cap.width.saturating_sub(box_w);
    }
    if by.saturating_add(box_h) > cap.height {
        by = cap.height.saturating_sub(box_h);
    }
    fill_rect(cap, bx, by, box_w, box_h, [0, 0, 0, 255]);
    let mut cx = bx.saturating_add(pad);
    let text_y = by.saturating_add(pad);
    for ch in text.chars() {
        let rows = glyph_5x7(ch);
        for (row_idx, &row) in rows.iter().enumerate() {
            let row_y =
                text_y.saturating_add(u32::try_from(row_idx).unwrap_or(0) * MARK_GLYPH_SCALE);
            for col in 0..MARK_GLYPH_W {
                if row & (1u8 << (MARK_GLYPH_W - 1 - col)) != 0 {
                    let px = cx.saturating_add(col * MARK_GLYPH_SCALE);
                    fill_rect(
                        cap,
                        px,
                        row_y,
                        MARK_GLYPH_SCALE,
                        MARK_GLYPH_SCALE,
                        [255, 255, 255, 255],
                    );
                }
            }
        }
        cx = cx.saturating_add(char_w + MARK_GLYPH_GAP);
    }
}

/// Tiny 5x7 bitmap glyphs for the `eN` element labels: no font dependency and no allocation.
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        'e' => [
            0b01110, 0b10001, 0b11111, 0b10000, 0b10001, 0b01110, 0b00000,
        ],
        '0' => [
            0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
        '1' => [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        '2' => [
            0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111,
        ],
        '3' => [
            0b11111, 0b00010, 0b00100, 0b00010, 0b00001, 0b10001, 0b01110,
        ],
        '4' => [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
        '5' => [
            0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
        ],
        '6' => [
            0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110,
        ],
        '7' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
        '8' => [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
        '9' => [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100,
        ],
        _ => [0; 7],
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Counts {
    pub nodes: usize,
    pub interactive: usize,
}

#[must_use]
pub(crate) fn counts(root: &UiNode) -> Counts {
    fn walk(node: &UiNode, counts: &mut Counts) {
        counts.nodes += 1;
        counts.interactive += usize::from(is_interactive(node));
        for child in &node.children {
            walk(child, counts);
        }
    }
    let mut counts = Counts {
        nodes: 0,
        interactive: 0,
    };
    walk(root, &mut counts);
    counts
}

/// How close two positions must be to count as the same place: enough to absorb sub-pixel noise,
/// not a reflow.
pub(crate) const POSITION_TOLERANCE: f64 = 2.0;

#[must_use]
pub(crate) fn same_place(a: (f64, f64), b: (f64, f64)) -> bool {
    (a.0 - b.0).abs() <= POSITION_TOLERANCE && (a.1 - b.1).abs() <= POSITION_TOLERANCE
}

#[must_use]
pub(crate) fn same_size(a: &SurfaceGeometry, b: &SurfaceGeometry) -> bool {
    (a.width - b.width).abs() <= POSITION_TOLERANCE
        && (a.height - b.height).abs() <= POSITION_TOLERANCE
}

#[cfg_attr(
    not(any(target_os = "macos", target_os = "windows", test)),
    expect(dead_code)
)]
#[must_use]
pub(crate) fn same_frame(a: &SurfaceGeometry, b: &SurfaceGeometry) -> bool {
    same_place((a.x, a.y), (b.x, b.y)) && same_size(a, b)
}

fn count_values_cut(root: &UiNode) -> usize {
    fn walk(node: &UiNode) -> usize {
        let cut = node
            .value
            .as_deref()
            .is_some_and(|value| crate::util::truncate(value, RENDER_VALUE_CHARS) != value);
        usize::from(cut) + node.children.iter().map(walk).sum::<usize>()
    }
    walk(root)
}

/// Render an observation within `budget` characters: the full tree when it fits, else a compact
/// list of interactive elements with their refs (focused and visible first), saying how to narrow.
#[expect(clippy::too_many_lines)] // the compact fallback reads as one block
#[must_use]
pub(crate) fn render_tree_bounded(obs: &Observation, counts: Counts, budget: usize) -> String {
    let mut tree = String::new();
    let mut counter = 0usize;
    let mut values_cut = 0usize;
    let mut tree_chars = 0usize;
    let fits = render_node(
        &obs.root,
        0,
        &mut tree,
        &mut counter,
        &mut values_cut,
        &mut tree_chars,
        budget,
    );
    if fits {
        let mut out = observation_header(obs, counts, values_cut);
        let out_chars = out.chars().count() + tree_chars;
        out.push_str(&tree);
        if out_chars <= budget {
            return out;
        }
    }
    let mut out = observation_header(obs, counts, count_values_cut(&obs.root));
    let mut out_chars = out.chars().count();
    let nodes = placed(&obs.root);
    let mut candidates = nodes
        .iter()
        .filter(|placed| is_interactive(placed.node))
        .collect::<Vec<_>>();
    let fallback = candidates.is_empty();
    if fallback {
        candidates = nodes.iter().collect();
    } else {
        candidates.sort_by_key(|placed| {
            let visible = placed
                .node
                .frame
                .is_some_and(|frame| frame_overlaps_surface(frame, &obs.surface));
            match (placed.node.focused, visible) {
                (true, _) => 0u8,
                (false, true) => 1,
                (false, false) => 2,
            }
        });
    }
    let total = candidates.len();
    let noun = if fallback {
        "nodes"
    } else {
        "interactive elements"
    };
    let footer = "[Narrow with observe ref=<eN>, depth=<levels> or kind=<role> — refs match the full tree]\n";
    let footer_chars = footer.chars().count();
    let note_max = format!(
        "[Compact: showing {total} of {total} {noun} — {} interactive of {} nodes; the full tree \
         did not fit]\n",
        counts.interactive, counts.nodes
    )
    .chars()
    .count();
    let kinds = kinds_present(nodes.iter().map(|placed| placed.node));
    let kinds_line = format!("[Kinds: {kinds}]\n");
    let kinds_chars = kinds_line.chars().count();
    let reserve = note_max + footer_chars + 1;
    let mut list_budget = budget.saturating_sub(out_chars + reserve);
    let include_kinds = !kinds.is_empty() && kinds_chars + 80 <= list_budget;
    if include_kinds {
        list_budget = list_budget.saturating_sub(kinds_chars);
    }
    let mut body = String::new();
    let mut body_chars = 0usize;
    let mut shown = 0usize;
    for placed in &candidates {
        let remaining = list_budget.saturating_sub(body_chars);
        if remaining <= 1 {
            break;
        }
        let mut line = String::new();
        push_node_line(&mut line, placed.node, 0, Some(placed.index + 1));
        let line = if line.chars().count() + 1 > remaining {
            if shown == 0 {
                crate::util::cut_chars(&line, remaining.saturating_sub(1))
            } else {
                break;
            }
        } else {
            line
        };
        let line_chars = line.chars().count();
        if line_chars + 1 > remaining {
            break;
        }
        body.push_str(&line);
        body.push('\n');
        body_chars += line_chars + 1;
        shown += 1;
    }
    let note = format!(
        "[Compact: showing {shown} of {total} {noun} — {} interactive of {} nodes; the full tree \
         did not fit]\n",
        counts.interactive, counts.nodes
    );
    out_chars += note.chars().count();
    out.push_str(&note);
    if include_kinds {
        out.push_str(&kinds_line);
        out_chars += kinds_chars;
    }
    out.push_str(&body);
    out_chars += body_chars;
    out.push_str(footer);
    out_chars += footer_chars;
    if out_chars > budget {
        return crate::util::cut_chars(&out, budget);
    }
    out
}

fn surface_header(
    app_name: &str,
    title: Option<&str>,
    surface: &SurfaceGeometry,
    counts: Counts,
) -> String {
    format!(
        "[Surface: app=\"{app_name}\" window=\"{}\" {}x{} @ ({}, {}) — {} nodes, {} interactive]\n",
        title.unwrap_or(""),
        surface.width,
        surface.height,
        surface.x,
        surface.y,
        counts.nodes,
        counts.interactive
    )
}

/// A surface header followed by every truncation ceiling the read hit.
fn observation_header(obs: &Observation, counts: Counts, values_cut: usize) -> String {
    let mut out = surface_header(
        &obs.app_name,
        obs.window_title.as_deref(),
        &obs.surface,
        counts,
    );
    for statement in obs.truncation.statements(values_cut) {
        out.push_str(&statement);
        out.push('\n');
    }
    out
}

/// One element as every view prints it: the same fields in the same order, with a ref when the view
/// has one.
fn push_node_line(out: &mut String, node: &UiNode, depth: usize, reference: Option<usize>) -> bool {
    let indent = "  ".repeat(depth);
    let _ = write!(out, "{indent}");
    if let Some(number) = reference {
        let _ = write!(out, "[e{number}] ");
    }
    let _ = write!(out, "{}", normalized_role(&node.role));
    if let Some(name) = &node.name {
        let _ = write!(out, " \"{name}\"");
    }
    if !node.actions.is_empty() {
        let _ = write!(out, " actions=[{}]", node.actions.join(","));
    }
    if let Some((x, y, _, _)) = node.frame {
        let _ = write!(out, " @ ({x}, {y})");
    }
    let mut cut = false;
    if let Some(value) = &node.value {
        let (shown, value_cut) = cap_text(value, RENDER_VALUE_CHARS);
        cut = value_cut;
        let _ = write!(out, " value=\"{shown}\"");
    }
    if node.focused {
        out.push_str(" focused");
    }
    cut
}

fn render_node(
    node: &UiNode,
    depth: usize,
    out: &mut String,
    counter: &mut usize,
    values_cut: &mut usize,
    chars: &mut usize,
    limit: usize,
) -> bool {
    *counter += 1;
    let start = out.len();
    if push_node_line(out, node, depth, Some(*counter)) {
        *values_cut += 1;
    }
    out.push('\n');
    *chars += out[start..].chars().count();
    if *chars > limit {
        return false;
    }
    for child in &node.children {
        if !render_node(child, depth + 1, out, counter, values_cut, chars, limit) {
            return false;
        }
    }
    true
}

#[derive(Debug, Clone, Default)]
pub(crate) struct Narrow {
    pub at: Option<Locator>,
    pub depth: Option<usize>,
    pub kind: Option<String>,
}

impl Narrow {
    #[must_use]
    pub(crate) fn is_narrow(&self) -> bool {
        self.at.is_some() || self.depth.is_some() || self.kind.is_some()
    }
}

struct Placed<'a> {
    index: usize,
    depth: usize,
    path: Vec<usize>,
    node: &'a UiNode,
}

fn placed(root: &UiNode) -> Vec<Placed<'_>> {
    fn rec<'a>(node: &'a UiNode, depth: usize, path: &mut Vec<usize>, out: &mut Vec<Placed<'a>>) {
        out.push(Placed {
            index: out.len(),
            depth,
            path: path.clone(),
            node,
        });
        for (idx, child) in node.children.iter().enumerate() {
            path.push(idx);
            rec(child, depth + 1, path, out);
            path.pop();
        }
    }
    let mut out = Vec::new();
    rec(root, 0, &mut Vec::new(), &mut out);
    out
}

fn path_text(path: &[usize]) -> String {
    if path.is_empty() {
        "the root".to_string()
    } else {
        path.iter()
            .map(|index| (index + 1).to_string())
            .collect::<Vec<_>>()
            .join(".")
    }
}

const MAX_LISTED: usize = 12;

fn kinds_present<'a>(nodes: impl Iterator<Item = &'a UiNode>) -> String {
    let mut counts: Vec<(String, usize)> = Vec::new();
    for node in nodes {
        let kind = normalized_role(&node.role);
        match counts
            .iter_mut()
            .find(|(name, _)| name.eq_ignore_ascii_case(kind))
        {
            Some((_, count)) => *count += 1,
            None => counts.push((kind.to_string(), 1)),
        }
    }
    counts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let shown = counts.len().min(MAX_LISTED);
    let mut text = counts[..shown]
        .iter()
        .map(|(name, count)| format!("{name} ({count})"))
        .collect::<Vec<_>>()
        .join(", ");
    if counts.len() > shown {
        let _ = write!(text, " and {} more kinds", counts.len() - shown);
    }
    text
}

const NO_REFS_NOTE: &str =
    "[No refs: they expire with the turn that made them — run observe for refs to act on]\n";

const NARROW_FOOTER_RESERVE: usize = 320;

/// Render a narrow look over a remembered tree within `budget` characters: the subtree beneath a
/// ref, the levels to a depth, or a flat list of one kind — always stating that it covers part of
/// the surface. Lines stop before the budget and say how many were shown and how to narrow further.
/// Without valid refs none is printed and the answer says acting needs a fresh observation.
pub(crate) fn render_narrow(
    look: &Look,
    narrow: &Narrow,
    refs_valid: bool,
    budget: usize,
) -> anyhow::Result<String> {
    let nodes = placed(&look.obs.root);
    let mut out = surface_header(
        &look.obs.app_name,
        look.obs.window_title.as_deref(),
        &look.obs.surface,
        look.counts,
    );
    match &narrow.kind {
        Some(kind) => render_kind_list(&mut out, &nodes, narrow, kind, refs_valid, budget)?,
        None => render_subtree(
            &mut out,
            look.counts.nodes,
            &nodes,
            narrow,
            refs_valid,
            budget,
        )?,
    }
    if out.chars().count() > budget {
        return Ok(crate::util::cut_chars(&out, budget));
    }
    Ok(out)
}

fn node_line(node: &UiNode, depth: usize, reference: Option<usize>) -> String {
    let mut line = String::new();
    push_node_line(&mut line, node, depth, reference);
    line
}

fn narrow_base(nodes: &[Placed<'_>], at: Option<&Locator>) -> anyhow::Result<(Vec<usize>, usize)> {
    let Some(locator) = at else {
        return Ok((Vec::new(), 0));
    };
    let found = nodes
        .iter()
        .find(|placed| placed.path == locator.path && node_matches(placed.node, locator))
        .ok_or_else(|| {
            stale_element(format!(
                "the element at {} is no longer {} — run observe again for refs that match \
                     this surface",
                path_text(&locator.path),
                locator_describe(locator)
            ))
        })?;
    Ok((found.path.clone(), found.depth))
}

fn inside_look(placed: &Placed<'_>, base: &(Vec<usize>, usize), depth: Option<usize>) -> bool {
    let (base_path, base_depth) = base;
    placed.path.starts_with(base_path)
        && placed.depth >= *base_depth
        && placed.depth - base_depth < depth.unwrap_or(usize::MAX)
}

fn render_kind_list(
    out: &mut String,
    nodes: &[Placed<'_>],
    narrow: &Narrow,
    kind: &str,
    refs_valid: bool,
    budget: usize,
) -> anyhow::Result<()> {
    let base = narrow_base(nodes, narrow.at.as_ref())?;
    let covered = nodes
        .iter()
        .filter(|placed| inside_look(placed, &base, narrow.depth))
        .collect::<Vec<&Placed<'_>>>();
    let matched = covered
        .iter()
        .filter(|placed| normalized_role(&placed.node.role).eq_ignore_ascii_case(kind))
        .copied()
        .collect::<Vec<&Placed<'_>>>();
    if matched.is_empty() {
        let _ = writeln!(
            out,
            "[Narrow: no element of kind \"{kind}\" in this part of the surface — kinds present: \
             {}. The look covers part of the surface only]",
            kinds_present(covered.iter().map(|placed| placed.node))
        );
        return Ok(());
    }
    let total = matched.len();
    let _ = writeln!(
        out,
        "[Narrow: elements of kind \"{kind}\" — {total} of {} nodes; it covers part of the \
         surface only]",
        covered.len()
    );
    let reserve = if refs_valid {
        0
    } else {
        NO_REFS_NOTE.chars().count()
    } + NARROW_FOOTER_RESERVE;
    push_bounded_lines(
        out,
        total,
        budget,
        reserve,
        matched.into_iter().map(|placed| {
            let mut line = node_line(placed.node, 0, refs_valid.then_some(placed.index + 1));
            let _ = write!(line, " — at path {}", path_text(&placed.path));
            line
        }),
    );
    push_refs_note(out, refs_valid, budget);
    Ok(())
}

fn render_subtree(
    out: &mut String,
    total: usize,
    nodes: &[Placed<'_>],
    narrow: &Narrow,
    refs_valid: bool,
    budget: usize,
) -> anyhow::Result<()> {
    let base = narrow_base(nodes, narrow.at.as_ref())?;
    let base_depth = base.1;
    let shown = nodes
        .iter()
        .filter(|placed| inside_look(placed, &base, narrow.depth))
        .collect::<Vec<_>>();
    let total_shown = shown.len();
    let _ = writeln!(
        out,
        "[Narrow: {} beneath {} — {total_shown} of {total} nodes; it covers part of the surface \
         only]",
        match narrow.depth {
            Some(depth) => format!("{depth} {}", counted(depth, "level", "levels")),
            None => "the subtree".to_string(),
        },
        match &narrow.at {
            Some(locator) => path_text(&locator.path),
            None => "the surface root".to_string(),
        }
    );
    let reserve = if refs_valid {
        0
    } else {
        NO_REFS_NOTE.chars().count()
    } + NARROW_FOOTER_RESERVE;
    push_bounded_lines(
        out,
        total_shown,
        budget,
        reserve,
        shown.into_iter().map(|placed| {
            node_line(
                placed.node,
                placed.depth - base_depth,
                refs_valid.then_some(placed.index + 1),
            )
        }),
    );
    push_refs_note(out, refs_valid, budget);
    Ok(())
}

/// Append as many of `total` lines as fit in `budget`, then say how many were omitted and how to
/// narrow further.
fn push_bounded_lines(
    out: &mut String,
    total: usize,
    budget: usize,
    reserve: usize,
    lines: impl Iterator<Item = String>,
) {
    let mut used = out.chars().count();
    let mut shown = 0usize;
    for line in lines {
        let line_chars = line.chars().count();
        if used + line_chars + 1 + reserve > budget {
            break;
        }
        out.push_str(&line);
        out.push('\n');
        used += line_chars + 1;
        shown += 1;
    }
    if shown < total {
        let hint = format!(
            "[Narrow: showing {shown} of {total} — narrow further with observe ref=<eN>, \
             depth=<levels> or kind=<role>]\n"
        );
        let hint_chars = hint.chars().count();
        if used + hint_chars <= budget {
            out.push_str(&hint);
        }
    }
}

fn push_refs_note(out: &mut String, refs_valid: bool, budget: usize) {
    if !refs_valid && out.chars().count() + NO_REFS_NOTE.chars().count() <= budget {
        out.push_str(NO_REFS_NOTE);
    }
}

/// `kind "name"`, or the bare kind when the element has no name.
pub(crate) fn describe_kind_name(kind: &str, name: Option<&str>) -> String {
    match name {
        Some(name) => format!("{kind} \"{name}\""),
        None => kind.to_string(),
    }
}

fn locator_describe(locator: &Locator) -> String {
    describe_kind_name(normalized_role(&locator.role), locator.name.as_deref())
}

/// One element as the observation prints it — the comparison key of a change answer: kind and name.
struct PrintedNode<'a> {
    node: &'a UiNode,
    kind: &'a str,
    match_kind: String,
    value: Option<String>,
    value_cut: bool,
    path: Vec<usize>,
    index: usize,
}

impl PrintedNode<'_> {
    fn describe(&self) -> String {
        describe_kind_name(self.kind, self.node.name.as_deref())
    }

    /// The element's label, with its current ref when the view hands refs out.
    fn label(&self, with_refs: bool) -> String {
        if with_refs {
            format!("[e{}] {}", self.index + 1, self.describe())
        } else {
            self.describe()
        }
    }

    fn where_text(&self) -> String {
        let path = path_text(&self.path);
        match self.node.frame {
            Some((x, y, _, _)) => format!(" at ({x}, {y}), path {path}"),
            None => format!(" at path {path}"),
        }
    }
}

fn printed_nodes(root: &UiNode) -> Vec<PrintedNode<'_>> {
    placed(root)
        .into_iter()
        .map(|placed| {
            let (value, value_cut) = match placed.node.value.as_deref() {
                Some(value) => {
                    let (shown, cut) = cap_text(value, RENDER_VALUE_CHARS);
                    (Some(shown), cut)
                }
                None => (None, false),
            };
            let kind = normalized_role(&placed.node.role);
            PrintedNode {
                node: placed.node,
                kind,
                match_kind: kind.to_lowercase(),
                value,
                value_cut,
                path: placed.path,
                index: placed.index,
            }
        })
        .collect()
}

struct Moved<'a> {
    node: &'a PrintedNode<'a>,
    from: (f64, f64),
    to: (f64, f64),
}

#[derive(Default)]
struct Changes<'a> {
    appeared: Vec<&'a PrintedNode<'a>>,
    disappeared: Vec<&'a PrintedNode<'a>>,
    moved: Vec<Moved<'a>>,
    revalued: Vec<(&'a PrintedNode<'a>, &'a PrintedNode<'a>)>,
    actions_changed: Vec<(&'a PrintedNode<'a>, &'a PrintedNode<'a>)>,
    refocused: Vec<&'a PrintedNode<'a>>,
}

impl Changes<'_> {
    fn is_empty(&self) -> bool {
        self.appeared.is_empty()
            && self.disappeared.is_empty()
            && self.moved.is_empty()
            && self.revalued.is_empty()
            && self.actions_changed.is_empty()
            && self.refocused.is_empty()
    }
}

/// Pair the trees by kind and name in the order they print, then classify each pair: an element
/// with no position on either side can appear or disappear but never moved.
fn diff_trees<'a>(before: &'a [PrintedNode<'a>], after: &'a [PrintedNode<'a>]) -> Changes<'a> {
    type Identity<'a> = (&'a str, Option<&'a str>);
    let mut unpaired: HashMap<Identity<'_>, std::collections::VecDeque<(usize, &'a PrintedNode)>> =
        HashMap::new();
    for (position, node) in before.iter().enumerate() {
        unpaired
            .entry((node.match_kind.as_str(), node.node.name.as_deref()))
            .or_default()
            .push_back((position, node));
    }
    let mut changes = Changes::default();
    let mut paired: Vec<(&PrintedNode, &PrintedNode)> = Vec::new();
    for node in after {
        match unpaired
            .get_mut(&(node.match_kind.as_str(), node.node.name.as_deref()))
            .and_then(std::collections::VecDeque::pop_front)
        {
            Some((_, old)) => paired.push((old, node)),
            None => changes.appeared.push(node),
        }
    }
    let mut gone = unpaired
        .into_values()
        .flatten()
        .collect::<Vec<(usize, &PrintedNode)>>();
    gone.sort_unstable_by_key(|(position, _)| *position);
    changes.disappeared = gone.into_iter().map(|(_, node)| node).collect();
    for (old, new) in paired {
        if let (Some(a), Some(b)) = (old.node.frame, new.node.frame)
            && !same_place((a.0, a.1), (b.0, b.1))
        {
            changes.moved.push(Moved {
                node: new,
                from: (a.0, a.1),
                to: (b.0, b.1),
            });
        }
        if old.value != new.value {
            changes.revalued.push((old, new));
        }
        if old.node.actions != new.node.actions {
            changes.actions_changed.push((old, new));
        }
        if old.node.focused != new.node.focused {
            changes.refocused.push(new);
        }
    }
    changes
}

const CHANGES_TRUNCATION_RESERVE: usize = 180;
const SECTION_OMISSION_RESERVE: usize = 64;

pub(crate) fn render_changes(
    look: &Look,
    now: &Observation,
    counts: Counts,
    with_refs: bool,
    budget: usize,
) -> String {
    let before = printed_nodes(&look.obs.root);
    let after = printed_nodes(&now.root);
    let changes = diff_trees(&before, &after);
    let values_cut = after.iter().filter(|node| node.value_cut).count();
    let mut out = observation_header(now, counts, values_cut);
    let surface_change = geometry_change(&look.obs.surface, &now.surface);
    if let Some(change) = &surface_change {
        let _ = writeln!(
            out,
            "[Surface {change} since the observation taken {}]",
            look_age(look.taken_at)
        );
    }
    let _ = writeln!(
        out,
        "[Changes since the observation of this surface taken {}: {} appeared, {} disappeared, {} \
         moved, {} changed value, {} changed actions, {} changed focus]",
        look_age(look.taken_at),
        changes.appeared.len(),
        changes.disappeared.len(),
        changes.moved.len(),
        changes.revalued.len(),
        changes.actions_changed.len(),
        changes.refocused.len()
    );
    let no_refs_footer = "[No refs: a change answer compares, it does not hand out references — \
                           run observe for refs to act on]\n";
    if changes.is_empty() {
        let _ = writeln!(
            out,
            "{} since the observation taken {}",
            if surface_change.is_some() {
                "the tree is unchanged on this surface"
            } else {
                "nothing changed on this surface"
            },
            look_age(look.taken_at)
        );
        let mut out_chars = out.chars().count();
        let footer = if with_refs {
            "[Refs refreshed — the tree is unchanged, so earlier refs still match]\n"
        } else {
            no_refs_footer
        };
        let footer_chars = footer.chars().count();
        if out_chars + footer_chars <= budget {
            out.push_str(footer);
            out_chars += footer_chars;
        }
        if out_chars > budget {
            return crate::util::cut_chars(&out, budget);
        }
        return out;
    }
    let footer = if with_refs {
        "[Refs refreshed for the elements listed; any other ref may have shifted — run observe \
         for a full ref list]\n"
    } else {
        no_refs_footer
    };
    let footer_chars = footer.chars().count();
    let limit = budget.saturating_sub(footer_chars + CHANGES_TRUNCATION_RESERVE);
    if let Some(omitted) = push_changes(&mut out, &changes, with_refs, limit) {
        let line = format!(
            "[Changes truncated: {omitted} entries omitted — output budget reached; run observe \
             changed or narrow with depth/kind]\n"
        );
        let line_chars = line.chars().count();
        let out_chars = out.chars().count();
        if out_chars + line_chars <= budget.saturating_sub(footer_chars) {
            out.push_str(&line);
        }
    }
    let mut out_chars = out.chars().count();
    if out_chars + footer_chars <= budget {
        out.push_str(footer);
        out_chars += footer_chars;
    }
    if out_chars > budget {
        return crate::util::cut_chars(&out, budget);
    }
    out
}

#[expect(clippy::too_many_lines)] // the six change sections read as one table
fn push_changes(
    out: &mut String,
    changes: &Changes<'_>,
    with_refs: bool,
    limit: usize,
) -> Option<usize> {
    let mut out_chars = out.chars().count();
    let counts = [
        changes.appeared.len(),
        changes.disappeared.len(),
        changes.moved.len(),
        changes.revalued.len(),
        changes.actions_changed.len(),
        changes.refocused.len(),
    ];
    let titles = [
        "appeared",
        "disappeared",
        "moved",
        "changed value",
        "changed actions",
        "changed focus",
    ];
    for (index, (title, count)) in titles.iter().zip(counts).enumerate() {
        if count == 0 {
            continue;
        }
        let header = format!("{title}:\n");
        let header_chars = header.chars().count();
        if out_chars + header_chars + SECTION_OMISSION_RESERVE > limit {
            let omitted: usize = counts[index..].iter().sum();
            return Some(omitted);
        }
        out.push_str(&header);
        out_chars += header_chars;
        let lines: Vec<String> = match index {
            0 => changes
                .appeared
                .iter()
                .map(|node| format!("{}{}", node.label(with_refs), node.where_text()))
                .collect(),
            1 => changes
                .disappeared
                .iter()
                .map(|node| format!("{}{}", node.describe(), node.where_text()))
                .collect(),
            2 => changes
                .moved
                .iter()
                .map(|moved| {
                    format!(
                        "{} from ({}, {}) to ({}, {})",
                        moved.node.label(with_refs),
                        moved.from.0,
                        moved.from.1,
                        moved.to.0,
                        moved.to.1
                    )
                })
                .collect(),
            3 => changes
                .revalued
                .iter()
                .map(|(old, new)| {
                    let shown = |value: Option<&str>| match value {
                        Some(value) => format!("\"{value}\""),
                        None => "no value".to_string(),
                    };
                    format!(
                        "{} — {} → {}",
                        new.label(with_refs),
                        shown(old.value.as_deref()),
                        shown(new.value.as_deref())
                    )
                })
                .collect(),
            4 => changes
                .actions_changed
                .iter()
                .map(|(old, new)| {
                    format!(
                        "{} — actions [{}] → [{}]",
                        new.label(with_refs),
                        old.node.actions.join(","),
                        new.node.actions.join(",")
                    )
                })
                .collect(),
            _ => changes
                .refocused
                .iter()
                .map(|node| {
                    format!(
                        "{} is {}",
                        node.label(with_refs),
                        if node.node.focused {
                            "focused now"
                        } else {
                            "no longer focused"
                        }
                    )
                })
                .collect(),
        };
        let mut shown = 0usize;
        let mut budget_stopped = false;
        for line in lines.iter().take(MAX_LISTED) {
            let line_chars = line.chars().count();
            if out_chars + line_chars + 3 + SECTION_OMISSION_RESERVE > limit {
                budget_stopped = true;
                break;
            }
            let _ = writeln!(out, "  {line}");
            out_chars += line_chars + 3;
            shown += 1;
        }
        let omitted = lines.len() - shown;
        if omitted > 0 {
            let note = if budget_stopped {
                format!("  … and {omitted} more (output budget reached)\n")
            } else {
                format!("  … and {omitted} more\n")
            };
            let note_chars = note.chars().count();
            if out_chars + note_chars <= limit {
                out.push_str(&note);
                out_chars += note_chars;
            }
        }
    }
    None
}

#[must_use]
pub(crate) fn geometry_change(before: &SurfaceGeometry, now: &SurfaceGeometry) -> Option<String> {
    let (dx, dy) = (now.x - before.x, now.y - before.y);
    let moved = !same_place((before.x, before.y), (now.x, now.y));
    let resized = !same_size(before, now);
    match (moved, resized) {
        (false, false) => None,
        (true, false) => Some(format!("moved by ({dx:.1}, {dy:.1})")),
        (false, true) => Some(format!(
            "resized from {}x{} to {}x{}",
            before.width, before.height, now.width, now.height
        )),
        (true, true) => Some(format!(
            "moved by ({dx:.1}, {dy:.1}) and resized from {}x{} to {}x{}",
            before.width, before.height, now.width, now.height
        )),
    }
}

/// Whether an element matches a wait matcher: kind (normalized role, case-insensitive) and name
/// (exact) — whichever the caller supplied. Both absent matches any node.
#[must_use]
pub(crate) fn find_element<'a>(
    root: &'a UiNode,
    kind: Option<&str>,
    name: Option<&str>,
) -> Option<&'a UiNode> {
    fn rec<'a>(node: &'a UiNode, kind: Option<&str>, name: Option<&str>) -> Option<&'a UiNode> {
        let kind_ok = kind
            .is_none_or(|k| normalized_role(&node.role).eq_ignore_ascii_case(normalized_role(k)));
        let name_ok = name.is_none_or(|n| node.name.as_deref() == Some(n));
        if kind_ok && name_ok {
            return Some(node);
        }
        node.children.iter().find_map(|c| rec(c, kind, name))
    }
    rec(root, kind, name)
}

fn nodes_differ(a: &UiNode, b: &UiNode) -> bool {
    !normalized_role(&a.role).eq_ignore_ascii_case(normalized_role(&b.role))
        || a.name != b.name
        || a.value != b.value
        || match (a.frame, b.frame) {
            (Some((ax, ay, aw, ah)), Some((bx, by, bw, bh))) => {
                !same_place((ax, ay), (bx, by)) || !same_place((aw, ah), (bw, bh))
            }
            (None, None) => false,
            _ => true,
        }
        || a.actions != b.actions
        || a.focused != b.focused
        || a.children.len() != b.children.len()
        || a.children
            .iter()
            .zip(&b.children)
            .any(|(x, y)| nodes_differ(x, y))
}

/// Whether the surface's tree or geometry changed between two observations.
#[must_use]
pub(crate) fn surface_differs(before: &Observation, after: &Observation) -> bool {
    geometry_change(&before.surface, &after.surface).is_some()
        || nodes_differ(&before.root, &after.root)
}

/// Whether an element matching `kind`/`name` differs between two observations: a change to its
/// subtree, or its appearance or disappearance.
#[must_use]
pub(crate) fn element_differs(
    before: &Observation,
    after: &Observation,
    kind: Option<&str>,
    name: Option<&str>,
) -> bool {
    match (
        find_element(&before.root, kind, name),
        find_element(&after.root, kind, name),
    ) {
        (Some(b), Some(a)) => nodes_differ(b, a),
        (None, None) => false,
        _ => true,
    }
}

/// Whether the element a locator names is present in `root`: the recorded path, a unique match,
/// or a duplicated one — an element that merely duplicated has not disappeared.
#[must_use]
pub(crate) fn locator_matches(root: &UiNode, locator: &Locator) -> bool {
    !matches!(resolve_locator(root, locator), LocatorMatch::NotFound)
}

/// The nodes a locator resolves to, in tree order: the one node it names, or every match when it
/// is ambiguous — a duplicated element can still change in its subtree.
fn locator_nodes<'a>(root: &'a UiNode, locator: &Locator) -> Vec<&'a UiNode> {
    match resolve_locator(root, locator) {
        LocatorMatch::Path(node) | LocatorMatch::Unique(node) => vec![node],
        LocatorMatch::Ambiguous => {
            let mut out = Vec::new();
            let mut stack = vec![root];
            while let Some(node) = stack.pop() {
                if node_matches(node, locator) {
                    out.push(node);
                }
                for child in node.children.iter().rev() {
                    stack.push(child);
                }
            }
            out
        }
        LocatorMatch::NotFound => Vec::new(),
    }
}

/// Whether the element a locator names differs between two observations: a change to its subtree,
/// or its appearance or disappearance. An ambiguous locator compares every node that matches it.
#[must_use]
pub(crate) fn locator_differs(
    before: &Observation,
    after: &Observation,
    locator: &Locator,
) -> bool {
    let before = locator_nodes(&before.root, locator);
    let after = locator_nodes(&after.root, locator);
    before.len() != after.len() || before.iter().zip(&after).any(|(b, a)| nodes_differ(b, a))
}

/// Report whether the element under any normalized point differs between two observations of the
/// same surface, comparing the deepest containing node by normalized role and name.
#[must_use]
pub(crate) fn point_target_change(
    before: &Observation,
    after: &Observation,
    points: &[(f64, f64)],
) -> Option<String> {
    let mut changes = Vec::new();
    for &(nx, ny) in points {
        let before_node = normalized_local(nx, ny, &before.surface)
            .and_then(|(x, y)| deepest_at_point(&before.root, x, y));
        let after_node = normalized_local(nx, ny, &after.surface)
            .and_then(|(x, y)| deepest_at_point(&after.root, x, y));
        if !same_target(before_node, after_node) {
            changes.push(format!(
                "the element under ({nx}, {ny}) changed from {} to {}",
                describe_target(before_node),
                describe_target(after_node)
            ));
        }
    }
    (!changes.is_empty()).then(|| changes.join("; "))
}

fn normalized_local(nx: f64, ny: f64, surface: &SurfaceGeometry) -> Option<(f64, f64)> {
    if !nx.is_finite()
        || !ny.is_finite()
        || !surface.width.is_finite()
        || !surface.height.is_finite()
        || surface.width <= 0.0
        || surface.height <= 0.0
    {
        return None;
    }
    Some((
        nx / NORMALIZED_MAX * surface.width,
        ny / NORMALIZED_MAX * surface.height,
    ))
}

fn deepest_at_point(root: &UiNode, x: f64, y: f64) -> Option<&UiNode> {
    fn walk<'a>(
        node: &'a UiNode,
        x: f64,
        y: f64,
        depth: usize,
        best: &mut Option<(usize, &'a UiNode)>,
    ) {
        let contains = matches!(
            node.frame,
            Some((fx, fy, fw, fh))
                if fx.is_finite()
                    && fy.is_finite()
                    && fw.is_finite()
                    && fh.is_finite()
                    && fw > 0.0
                    && fh > 0.0
                    && x >= fx
                    && x < fx + fw
                    && y >= fy
                    && y < fy + fh
        );
        if contains && best.as_ref().is_none_or(|(seen, _)| depth >= *seen) {
            *best = Some((depth, node));
        }
        for child in &node.children {
            walk(child, x, y, depth + 1, best);
        }
    }
    let mut best = None;
    walk(root, x, y, 0, &mut best);
    best.map(|(_, node)| node)
}

fn same_target(a: Option<&UiNode>, b: Option<&UiNode>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            normalized_role(&a.role).eq_ignore_ascii_case(normalized_role(&b.role))
                && a.name == b.name
        }
        _ => false,
    }
}

fn describe_target(node: Option<&UiNode>) -> String {
    match node {
        None => "nothing".to_string(),
        Some(node) => describe_kind_name(normalized_role(&node.role), node.name.as_deref()),
    }
}

#[cfg_attr(
    not(any(target_os = "macos", target_os = "linux", target_os = "windows")),
    expect(dead_code)
)]
#[must_use]
pub(crate) fn pre_order_index(root: &UiNode, target: &UiNode) -> usize {
    fn rec(node: &UiNode, target: &UiNode, counter: &mut usize, found: &mut Option<usize>) {
        if found.is_some() {
            return;
        }
        if std::ptr::eq(node, target) {
            *found = Some(*counter);
        }
        *counter += 1;
        for c in &node.children {
            rec(c, target, counter, found);
        }
    }
    let (mut counter, mut found) = (0, None);
    rec(root, target, &mut counter, &mut found);
    found.unwrap_or(0)
}

pub(crate) enum LocatorMatch<'a> {
    Path(&'a UiNode),
    Unique(&'a UiNode),
    Ambiguous,
    NotFound,
}

/// Resolve a locator against a tree. The recorded child-index path is followed first and wins when
/// it reaches a node matching role+name. Otherwise the tree is searched: one match is unique, more
/// is ambiguous, none is not-found.
#[must_use]
pub(crate) fn resolve_locator<'a>(root: &'a UiNode, locator: &Locator) -> LocatorMatch<'a> {
    if let Some(node) = node_at_path(root, &locator.path)
        && node_matches(node, locator)
    {
        return LocatorMatch::Path(node);
    }
    search_locator(root, locator)
}

/// Resolve a ref and confirm it is still the element the caller saw — the contract every backend's
/// `act_on_element` follows before it sends. An `Err` is a refusal; nothing was sent.
#[cfg_attr(
    not(any(target_os = "macos", target_os = "linux", target_os = "windows", test)),
    expect(dead_code)
)]
pub(crate) fn resolve_locator_confirmed<'a>(
    root: &'a UiNode,
    locator: &Locator,
) -> Result<(&'a UiNode, LocatorConfirmation), anyhow::Error> {
    match resolve_locator(root, locator) {
        LocatorMatch::Path(node) | LocatorMatch::Unique(node) => {
            Ok((node, confirm_locator(node, locator)?))
        }
        LocatorMatch::Ambiguous => Err(taxonomy_error(
            ERR_AMBIGUOUS_LOCATOR,
            format!(
                "more than one element now matches {} — nothing was sent; run observe again and \
                 act on the ref it prints now",
                locator_describe(locator)
            ),
        )),
        LocatorMatch::NotFound => {
            let now = node_at_path(root, &locator.path);
            Err(stale_element(match now {
                Some(node) => format!(
                    "{} is no longer on this surface — {} sits where it was; nothing was sent, \
                         so run observe again and act on what it prints now",
                    locator_describe(locator),
                    locator_describe(&Locator {
                        path: locator.path.clone(),
                        role: node.role.clone(),
                        name: node.name.clone(),
                        frame: node.frame,
                    })
                ),
                None => format!(
                    "{} is no longer on this surface — nothing was sent; run observe again and \
                         act on what it prints now",
                    locator_describe(locator)
                ),
            }))
        }
    }
}

fn node_at_path<'a>(root: &'a UiNode, path: &[usize]) -> Option<&'a UiNode> {
    let mut node = root;
    for idx in path {
        node = node.children.get(*idx)?;
    }
    Some(node)
}

/// Shared refusal for observing the `screen` target: the screen itself is read by a still.
#[cfg_attr(
    not(any(target_os = "macos", target_os = "linux", target_os = "windows")),
    expect(dead_code)
)]
pub(crate) fn screen_observe_error() -> anyhow::Error {
    taxonomy_error(
        ERR_UNSUPPORTED,
        if super::capture_known_available() {
            "observe targets an accessibility surface — use screenshot for the screen"
        } else {
            "observe targets an accessibility surface — use apps/windows to pick one"
        },
    )
}

#[cfg_attr(
    not(any(target_os = "macos", target_os = "linux", target_os = "windows")),
    expect(dead_code)
)]
pub(crate) fn screen_act_error() -> anyhow::Error {
    taxonomy_error(
        ERR_UNSUPPORTED,
        if super::capture_known_available() {
            "act targets a window — use apps/windows to pick one (use screenshot for the screen)"
        } else {
            "act targets a window — use apps/windows to pick one"
        },
    )
}

#[cfg_attr(
    not(any(target_os = "macos", target_os = "linux", target_os = "windows", test)),
    expect(dead_code)
)]
fn node_matches(node: &UiNode, locator: &Locator) -> bool {
    let role_ok = normalized_role(&node.role).eq_ignore_ascii_case(normalized_role(&locator.role));
    // The name is part of the element's identity, so an unnamed ref names only an unnamed node.
    role_ok && locator.name == node.name
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum LocatorConfirmation {
    SamePlace,
    PositionUnconfirmed,
}

impl LocatorConfirmation {
    #[must_use]
    pub(crate) fn note(self, locator: &Locator) -> String {
        match self {
            Self::SamePlace => format!(
                "{} is still where the observation showed it",
                locator_describe(locator)
            ),
            Self::PositionUnconfirmed => format!(
                "{} matched by kind and name, but a position could not be compared — one side of \
                 the read carries none — so its place could not be confirmed",
                locator_describe(locator)
            ),
        }
    }
}

/// Whether a freshly read node is still the element the ref was minted for: the same kind, name and
/// place.
pub(crate) fn confirm_locator(
    node: &UiNode,
    locator: &Locator,
) -> anyhow::Result<LocatorConfirmation> {
    let (Some((x, y, _, _)), Some(frame)) = (node.frame, locator.frame) else {
        return Ok(LocatorConfirmation::PositionUnconfirmed);
    };
    if same_place((frame.0, frame.1), (x, y)) {
        return Ok(LocatorConfirmation::SamePlace);
    }
    Err(stale_element(format!(
        "{} is no longer where the observation showed it — it was at ({}, {}) and is now at \
             ({x}, {y}); nothing was sent, so run observe again and act on what it prints now",
        locator_describe(locator),
        frame.0,
        frame.1
    )))
}

#[cfg_attr(
    not(any(target_os = "macos", target_os = "linux", target_os = "windows", test)),
    expect(dead_code)
)]
fn search_locator<'a>(root: &'a UiNode, locator: &Locator) -> LocatorMatch<'a> {
    let mut found: Option<&'a UiNode> = None;
    let mut count = 0usize;
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        if node_matches(node, locator) {
            count += 1;
            if count > 1 {
                return LocatorMatch::Ambiguous;
            }
            found = Some(node);
        }
        for child in node.children.iter().rev() {
            stack.push(child);
        }
    }
    match found {
        Some(node) => LocatorMatch::Unique(node),
        None => LocatorMatch::NotFound,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FocusedElement {
    pub kind: String,
    pub name: Option<String>,
}

impl FocusedElement {
    #[must_use]
    pub(crate) fn describe(&self) -> String {
        let kind = normalized_role(&self.kind);
        match self.name.as_deref() {
            Some(name) if !name.is_empty() => describe_kind_name(kind, Some(name)),
            _ => format!("an unnamed {kind}"),
        }
    }
}

#[async_trait::async_trait]
pub(crate) trait Backend: Send + Sync {
    fn is_supported(&self) -> bool;
    /// Why this session cannot receive an interactive call, or `None` when it can.
    async fn desktop_unavailable(&self) -> Option<String>;
    /// Whether the window this target names sits on a desktop no display is showing: `Some(true)`
    /// only when this platform positively established that, `None` when it cannot tell — a false
    /// refusal on a visible window costs more than the failure it prevents. Asked when acting,
    /// never cached.
    async fn off_active_desktop(&self, _target: &TargetSpec) -> Option<bool> {
        None
    }
    async fn capture_available(&self) -> bool;
    fn capture_unavailable_error(&self) -> anyhow::Error;
    async fn list_apps(&self) -> anyhow::Result<AppListing>;
    async fn list_windows(&self, app: Option<&AppInfo>) -> anyhow::Result<WindowListing>;
    /// Whether the application these [`AppInfo`] name is still running: `Some(false)` only when
    /// this platform positively established that it is not, `None` when it cannot tell. The
    /// `windows` action asks it before listing, so an application that went away is reported as
    /// gone rather than as one with no windows.
    async fn app_running(&self, _app: &AppInfo) -> Option<bool> {
        None
    }
    /// The concrete window a target names right now: an application id re-resolves to the window it
    /// has focused. Its [`WindowInfo::surface`] is in the observation space, the same space
    /// [`Backend::observe`] reports in, so a remembered `Observation::surface` can be compared with
    /// it on every platform.
    async fn surface_window(&self, target: &TargetSpec) -> anyhow::Result<WindowInfo>;
    /// The target's frame in PIXEL space, for mapping coordinates onto the surface and for screen
    /// and window-move math. On Linux the observation space is raw accessibility extents reconciled
    /// with pixel space by the accessibility scale, so this must not be compared with
    /// `Observation::surface`; read [`Backend::surface_window`] for that.
    async fn surface_geometry(&self, target: &TargetSpec) -> anyhow::Result<SurfaceGeometry>;
    async fn observe(&self, target: &TargetSpec) -> anyhow::Result<Observation>;
    async fn act_on_element(
        &self,
        target: &TargetSpec,
        locator: &Locator,
        act: ElementAct,
    ) -> anyhow::Result<Impact>;
    async fn raw_input(&self, target: &TargetSpec, input: RawInput) -> anyhow::Result<Actuation>;
    async fn cursor_position(&self) -> anyhow::Result<(f64, f64)>;
    async fn focused_element(&self, _target: Option<&TargetSpec>) -> Option<FocusedElement> {
        None
    }
    /// The centre of the element a locator names, in normalized 0-1000 surface coordinates, read
    /// fresh so an escalated coordinate action lands on it.
    async fn element_center(
        &self,
        _target: &TargetSpec,
        _locator: &Locator,
    ) -> anyhow::Result<(f64, f64)> {
        Err(unsupported("reading an element's position"))
    }
    /// Launch an application that is not running and return its identity.
    async fn launch_app(&self, _name: &str) -> anyhow::Result<AppInfo> {
        Err(unsupported("launching an application"))
    }
    /// Bring a running application to the front.
    async fn activate_app(&self, _app: &AppInfo) -> anyhow::Result<Impact> {
        Err(unsupported("switching applications"))
    }
    /// Manage a target window: minimize, maximize, restore, move or close.
    async fn window_manage(&self, _target: &TargetSpec, _op: WindowOp) -> anyhow::Result<Impact> {
        Err(unsupported("window management"))
    }
    /// Traverse the application's menu bar along `path` and press the last item.
    async fn menu(&self, _target: &TargetSpec, _path: &[String]) -> anyhow::Result<Impact> {
        Err(unsupported("menu navigation"))
    }
    /// Read the system clipboard as text.
    async fn clipboard_get(&self) -> anyhow::Result<String> {
        Err(unsupported("reading the clipboard"))
    }
    /// Write `text` to the system clipboard.
    async fn clipboard_set(&self, _text: &str) -> anyhow::Result<()> {
        Err(unsupported("writing the clipboard"))
    }
    async fn capture(&self, target: &TargetSpec, budget: &CaptureBudget)
    -> anyhow::Result<Capture>;
    /// What a still of `target` actually shows beyond the surface itself, when this platform's
    /// capture cannot isolate it — carried in the answer so the pixels are never presented as more
    /// than they are.
    fn capture_caveat(&self, _target: &TargetSpec) -> Option<&'static str> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The advertised chord modifiers are the aliases the parser turns into modifiers, and
    /// `meta`/`super` stay tap keys rather than modifiers.
    #[test]
    fn advertised_chord_modifiers_are_parser_modifiers() {
        let advertised = expand_key_names(CHORD_MODIFIERS);
        assert!(!advertised.is_empty());
        for name in &advertised {
            let (mods, key) = parse_key_chord(&format!("{name}+a"))
                .unwrap_or_else(|e| panic!("advertised modifier '{name}' is refused: {e}"));
            assert!(
                !mods.is_empty(),
                "advertised modifier '{name}' parsed as a key"
            );
            assert_eq!(key, "a");
        }
        for name in ["meta", "super"] {
            let (mods, key) = parse_key_chord(name).unwrap();
            assert!(mods.is_empty());
            assert_eq!(key, name);
            assert!(
                parse_key_chord(&format!("{name}+a")).is_err(),
                "{name} must stay a tap key"
            );
        }
    }

    #[test]
    fn supported_keys_keeps_tap_keys_and_modifiers_apart() {
        assert_eq!(
            supported_keys("return, meta"),
            format!("tap keys: return, meta; chord modifiers: {CHORD_MODIFIERS}")
        );
    }

    fn surface(x: f64, y: f64, w: f64, h: f64) -> SurfaceGeometry {
        SurfaceGeometry {
            x,
            y,
            width: w,
            height: h,
        }
    }

    fn node(role: &str, name: Option<&str>) -> UiNode {
        UiNode {
            role: role.to_string(),
            name: name.map(String::from),
            value: None,
            frame: None,
            actions: Vec::new(),
            focused: false,
            children: Vec::new(),
        }
    }

    fn leaf(role: &str, name: &str) -> UiNode {
        let mut n = node(role, Some(name));
        n.actions = vec!["press".to_string()];
        n
    }

    fn sample_observation() -> Observation {
        let root = UiNode {
            role: "AXWindow".to_string(),
            name: Some("Sample".to_string()),
            value: None,
            frame: Some((0.0, 0.0, 800.0, 600.0)),
            actions: Vec::new(),
            focused: true,
            children: vec![
                leaf("AXButton", "OK"),
                UiNode {
                    role: "AXGroup".to_string(),
                    name: None,
                    value: None,
                    frame: None,
                    actions: Vec::new(),
                    focused: false,
                    children: vec![leaf("AXButton", "Cancel")],
                },
            ],
        };
        Observation {
            app_name: "TestApp".to_string(),
            window_title: Some("Sample".to_string()),
            surface: surface(0.0, 0.0, 800.0, 600.0),
            root,
            truncation: Truncation::default(),
        }
    }

    fn framed_observation() -> Observation {
        let mut obs = sample_observation();
        obs.root.frame = Some((0.0, 0.0, 800.0, 600.0));
        obs.root.children[0].frame = Some((10.0, 10.0, 80.0, 24.0));
        obs.root.children[1].children[0].frame = Some((10.0, 50.0, 80.0, 24.0));
        obs
    }

    #[test]
    fn raw_input_bounds_are_checked_at_the_backend_entry() {
        let refused = [
            RawInput::Click {
                point: (NORMALIZED_MAX + 1.0, 0.0),
                button: MouseButton::Left,
                double: false,
                modifiers: Vec::new(),
            },
            RawInput::Scroll {
                point: None,
                direction: ScrollDirection::Down,
                amount: MAX_SCROLL_AMOUNT + 1,
            },
            RawInput::Scroll {
                point: None,
                direction: ScrollDirection::Down,
                amount: 0,
            },
            RawInput::Drag {
                from: (0.0, 0.0),
                to: (0.0, -1.0),
            },
            RawInput::TypeText {
                text: "t".repeat(MAX_ARG_CHARS + 1),
            },
        ];
        for input in refused {
            assert!(
                check_raw_input(&input).is_err(),
                "{input:?} must be refused"
            );
        }
        assert!(
            check_raw_input(&RawInput::Scroll {
                point: Some((1.0, NORMALIZED_MAX)),
                direction: ScrollDirection::Up,
                amount: MAX_SCROLL_AMOUNT,
            })
            .is_ok()
        );
        assert!(
            check_raw_input(&RawInput::MouseMove {
                point: (NORMALIZED_MAX + 1.0, 0.0),
            })
            .is_err()
        );
        assert!(
            check_raw_input(&RawInput::KeyHold {
                key: "space".to_string(),
                seconds: 0.0,
            })
            .is_err()
        );
        assert!(
            check_raw_input(&RawInput::KeyHold {
                key: "space".to_string(),
                seconds: MAX_HOLD_SECS + 0.1,
            })
            .is_err()
        );
        assert!(
            check_raw_input(&RawInput::KeyHold {
                key: "space".to_string(),
                seconds: MAX_HOLD_SECS,
            })
            .is_ok()
        );
    }

    #[test]
    fn wait_helpers_match_elements_and_detect_changes() {
        let before = sample_observation();
        assert!(find_element(&before.root, Some("button"), Some("OK")).is_some());
        assert!(find_element(&before.root, Some("AXButton"), Some("OK")).is_some());
        assert!(find_element(&before.root, Some("button"), Some("Missing")).is_none());
        assert!(find_element(&before.root, None, Some("OK")).is_some());

        let mut after = before.clone();
        let ok = Locator {
            path: vec![0],
            role: "AXButton".to_string(),
            name: Some("OK".to_string()),
            frame: None,
        };
        assert!(locator_matches(&before.root, &ok));
        assert!(!locator_differs(&before, &after, &ok));
        assert!(!surface_differs(&before, &after));
        assert!(!element_differs(
            &before,
            &after,
            Some("button"),
            Some("OK")
        ));

        after.root.children[0].value = Some("pressed".to_string());
        assert!(surface_differs(&before, &after));
        assert!(element_differs(&before, &after, Some("button"), Some("OK")));
        assert!(locator_differs(&before, &after, &ok));
        assert!(!element_differs(
            &before,
            &after,
            Some("button"),
            Some("Missing")
        ));

        let mut gone = before.clone();
        gone.root.children.remove(0);
        assert!(!locator_matches(&gone.root, &ok));
        assert!(locator_differs(&before, &gone, &ok));
        assert!(element_differs(&before, &gone, Some("button"), Some("OK")));

        // A duplicated element is still present: a ref whose element merely duplicated did not
        // disappear, so a `disappear` wait on it does not fire.
        let mut duplicated = before.clone();
        duplicated
            .root
            .children
            .push(before.root.children[0].clone());
        let by_fields = Locator {
            path: vec![9],
            role: "AXButton".to_string(),
            name: Some("OK".to_string()),
            frame: None,
        };
        assert!(locator_matches(&duplicated.root, &by_fields));
        assert!(locator_differs(&before, &duplicated, &by_fields));
        // Every duplicated match is compared: a change in one of them is a change.
        let mut changed = duplicated.clone();
        changed.root.children.last_mut().unwrap().value = Some("pressed".to_string());
        assert!(locator_differs(&duplicated, &changed, &by_fields));
        assert!(!locator_differs(&duplicated, &duplicated, &by_fields));
        let mut moved = before.clone();
        moved.surface.x += 10.0;
        assert!(surface_differs(&before, &moved));
    }

    #[test]
    fn x11_pixels_convert_both_byte_orders() {
        let budget = CaptureBudget::default();
        let tile =
            x11_pixels_to_rgba(&[10, 20, 30, 0, 40, 50, 60, 0], 2, 1, 24, true, &budget).unwrap();
        assert_eq!(tile.rgba, vec![30, 20, 10, 255, 60, 50, 40, 255]);
        let tile = x11_pixels_to_rgba(&[0, 30, 20, 10], 1, 1, 32, false, &budget).unwrap();
        assert_eq!(tile.rgba, vec![30, 20, 10, 255]);
        let err = x11_pixels_to_rgba(&[0; 4], 1, 1, 16, true, &budget).unwrap_err();
        assert!(err.to_string().contains("16"), "{err:?}");
    }

    fn window_target(label: &str) -> TargetSpec {
        TargetSpec::Window {
            app_pid: Some(7),
            app_name: "TestApp".to_string(),
            key: WindowKey::new(label),
            label: label.to_string(),
        }
    }

    #[test]
    #[serial_test::serial(computer_looks)]
    fn the_remembered_look_keeps_a_few_surfaces_and_drops_the_least_recently_looked_at() {
        let obs = sample_observation();
        let counts = counts(&obs.root);
        let keys = (0..=MAX_LOOKS)
            .map(|i| window_target(&format!("k{i}")))
            .collect::<Vec<_>>();
        for key in &keys {
            remember_look(key, obs.clone(), counts);
        }
        assert!(
            with_look(&keys[0]).is_none(),
            "the least recently looked at surface is dropped first"
        );
        for key in &keys[1..] {
            assert!(with_look(key).is_some(), "{} is kept", key.describe());
        }
        with_look(&keys[2]);
        remember_look(&window_target("fresh"), obs.clone(), counts);
        assert!(
            with_look(&keys[1]).is_none(),
            "a read did not keep the least recently observed surface"
        );
        assert!(with_look(&keys[2]).is_some());
        remember_look(&keys[3], obs.clone(), counts);
        remember_look(&window_target("fresh2"), obs.clone(), counts);
        assert!(
            with_look(&keys[3]).is_some(),
            "the re-observed record survived"
        );
        assert!(with_look(&keys[2]).is_none(), "the older one went");
        forget_look(&keys[3]);
        assert!(with_look(&keys[3]).is_none(), "a gone surface is forgotten");
        for key in &keys {
            forget_look(key);
        }
        forget_look(&window_target("fresh"));
        forget_look(&window_target("fresh2"));
    }

    #[test]
    fn a_ref_is_acted_on_only_while_it_still_names_what_was_seen() {
        let obs = framed_observation();
        let root = &obs.root;
        let locator = Locator {
            path: vec![0],
            role: "AXButton".to_string(),
            name: Some("OK".to_string()),
            frame: None,
        };
        let (_, confirmed) =
            resolve_locator_confirmed(root, &locator).expect("the button is there");
        assert_eq!(confirmed, LocatorConfirmation::PositionUnconfirmed);
        assert!(
            confirmed
                .note(&locator)
                .contains("its place could not be confirmed"),
            "{}",
            confirmed.note(&locator)
        );

        let placed = Locator {
            frame: Some((10.0, 10.0, 80.0, 24.0)),
            ..locator.clone()
        };
        let (_, confirmed) = resolve_locator_confirmed(root, &placed).expect("the button is there");
        assert_eq!(confirmed, LocatorConfirmation::SamePlace);
        assert!(
            confirmed
                .note(&placed)
                .contains("is still where the observation showed it"),
            "{}",
            confirmed.note(&placed)
        );

        let reflowed = Locator {
            frame: Some((300.0, 300.0, 80.0, 24.0)),
            ..locator
        };
        let err = resolve_locator_confirmed(root, &reflowed).expect_err("it moved away");
        assert!(err.to_string().starts_with(ERR_STALE_ELEMENT), "{err}");
        assert!(err.to_string().contains("nothing was sent"), "{err}");
    }

    #[test]
    fn a_click_is_blocked_only_by_another_applications_window() {
        let geometry = surface(100.0, 100.0, 800.0, 600.0);
        let other = WindowAtPoint {
            app_pid: Some(1),
            app_name: "Slack".to_string(),
            title: "Team".to_string(),
            frame: Some(surface(200.0, 200.0, 900.0, 700.0)),
        };
        let addressed = window_target("Inbox");
        assert_eq!(
            UnderPoint::classify(&addressed, Some(2), Some(&geometry), Some(&other)),
            UnderPoint::Blocked(other.clone())
        );
        let covering = WindowAtPoint {
            frame: Some(geometry),
            ..other.clone()
        };
        assert_eq!(
            UnderPoint::classify(&addressed, Some(2), Some(&geometry), Some(&covering)),
            UnderPoint::Blocked(covering.clone())
        );
        let dialog = WindowAtPoint {
            app_pid: Some(2),
            app_name: "Mail".to_string(),
            title: "Save".to_string(),
            frame: Some(surface(300.0, 300.0, 400.0, 200.0)),
        };
        let verdict = UnderPoint::classify(&addressed, Some(2), Some(&geometry), Some(&dialog));
        assert_eq!(verdict, UnderPoint::ThatWindow(dialog.clone()));
        let check = ClickCheck {
            surface: &addressed,
            local: (10.0, 10.0),
            geometry: &geometry,
            addressed_pid: Some(2),
            addressed_frame: Some(&geometry),
            under: Some(&dialog),
        };
        let note = verdict.disclosure(&check).expect("a note, not a refusal");
        assert!(note.is_some_and(|note| note.contains("another window of the same application")));
        let itself = WindowAtPoint {
            title: "Inbox - Mail".to_string(),
            frame: Some(geometry),
            ..dialog.clone()
        };
        assert_eq!(
            UnderPoint::classify(&addressed, Some(2), Some(&geometry), Some(&itself)),
            UnderPoint::Clear
        );
        // The application is the same, but the window's own frame is unreadable (a menu-bar item, a
        // Dock tile).
        let unframed = WindowAtPoint {
            frame: None,
            ..dialog.clone()
        };
        assert_eq!(
            UnderPoint::classify(&addressed, Some(2), None, Some(&unframed)),
            UnderPoint::Clear
        );
        let unattributed = WindowAtPoint {
            app_pid: None,
            ..other.clone()
        };
        for (addressed_pid, at) in [(None, &other), (Some(2), &unattributed)] {
            assert_eq!(
                UnderPoint::classify(&addressed, addressed_pid, Some(&geometry), Some(at)),
                UnderPoint::Unknown
            );
        }
        assert_eq!(
            UnderPoint::classify(&TargetSpec::Screen, None, None, None),
            UnderPoint::Screen
        );
        assert_eq!(
            UnderPoint::classify(&addressed, Some(2), Some(&geometry), None),
            UnderPoint::Unknown
        );
        let surface_target = window_target("Inbox");
        let err = click_under_point(&ClickCheck {
            surface: &surface_target,
            local: (340.0, 220.0),
            geometry: &geometry,
            addressed_pid: Some(2),
            addressed_frame: Some(&geometry),
            under: Some(&other),
        })
        .expect_err("another application's window blocks the click");
        assert!(err.to_string().starts_with(ERR_BLOCKED), "{err}");
        assert!(err.to_string().contains("nothing was sent"), "{err}");
        assert!(
            err.to_string().contains("Slack"),
            "the answer names the application in the way: {err}"
        );
        assert!(
            err.to_string().contains("(340.0, 220.0) of 800x600"),
            "the refusal states the position and the surface's size: {err}"
        );
        assert!(
            err.to_string().contains("window \"Inbox\" of TestApp"),
            "the refusal names the surface: {err}"
        );
    }

    #[test]
    fn capture_budget_refuses_a_surface_it_cannot_hold() {
        let budget = CaptureBudget::default();
        let err = budget
            .charge("the screen composite", u32::MAX, u32::MAX)
            .unwrap_err();
        let text = err.to_string();
        assert!(text.starts_with(ERR_DEGRADED), "{text}");
        assert!(text.contains("the screen composite"), "{text}");
        assert!(
            text.contains("already holds 0 MiB of its 512 MiB"),
            "{text}"
        );
        assert!(budget.charge("a display frame", 3840, 2160).is_ok());

        let empty = budget.charge("a window still", 0, 1080).unwrap_err();
        assert!(empty.to_string().contains("no capture area"), "{empty}");

        let ceiling = budget
            .charge("the screen composite", u32::MAX, u32::MAX)
            .unwrap_err();
        assert!(is_ceiling_refusal(&ceiling), "{ceiling}");
        let other = degraded("a frame could not be allocated");
        assert!(!is_ceiling_refusal(&other));
    }

    #[test]
    fn capture_budget_follows_the_pixels_a_call_holds() {
        let budget = CaptureBudget::default();
        // Each fits the ceiling alone; together they do not — the point of a per-call budget over a
        // per-buffer one.
        let half = u32::try_from(CAPTURE_BUDGET_PIXELS / 2).unwrap();
        let composite = budget.charge("the composite", half, 1).unwrap();
        let frame = budget.charge("a display frame", half, 1).unwrap();
        assert_eq!(budget.held(), CAPTURE_BUDGET_PIXELS);
        let err = budget.charge("the zoom crop", half, 1).unwrap_err();
        assert!(err.to_string().contains("the zoom crop"), "{err}");
        assert!(err.to_string().contains("already holds 512 MiB"), "{err}");

        drop(frame);
        assert_eq!(budget.held(), u64::from(half));
        drop(composite);
        assert_eq!(budget.held(), 0);
        assert!(budget.charge("the zoom crop", half, 1).is_ok());

        let claim = budget
            .charge("a decoded image", 4, 4)
            .expect("the allowance is free again");
        assert_eq!(budget.remaining(), CAPTURE_BUDGET_PIXELS - 16);
        let adopted = Capture::adopt(claim, 4, 4, vec![0; 4 * 4 * 4]);
        assert_eq!(adopted.rgba.len(), 4 * 4 * 4);
        drop(adopted);
        assert_eq!(budget.remaining(), CAPTURE_BUDGET_PIXELS);
    }

    #[test]
    fn store_and_resolve_ref_round_trip_then_stale() {
        let obs = sample_observation();
        let target = TargetSpec::Focused;
        store_observation(target.clone(), &obs);

        let (locator, resolved_target) = resolve_ref("e2").unwrap();
        assert_eq!(locator.role, "AXButton");
        assert_eq!(locator.name.as_deref(), Some("OK"));
        assert_eq!(locator.path, vec![0]);
        assert_eq!(resolved_target, TargetSpec::Focused);

        let obs2 = Observation {
            app_name: "Other".to_string(),
            window_title: None,
            surface: surface(0.0, 0.0, 10.0, 10.0),
            root: node("AXWindow", Some("other")),
            truncation: Truncation::default(),
        };
        store_observation(target, &obs2);
        let err = resolve_ref("e2").unwrap_err();
        let msg = format!("{err}");
        assert!(msg.contains("stale-element"), "got {msg}");
        let err = resolve_ref("zzz").unwrap_err();
        assert!(format!("{err}").contains("stale-element"));
    }

    #[test]
    fn only_a_surface_confirmed_gone_is_typed_as_gone() {
        assert!(is_surface_gone(&surface_gone("Beta")));
        assert!(is_surface_gone(&app_absent("Beta", AppAbsence::Quit)));
        assert!(!is_surface_gone(&app_absent(
            "Beta",
            AppAbsence::Windowless
        )));
        assert!(!is_surface_gone(&app_absent(
            "Beta",
            AppAbsence::Unreachable
        )));
    }

    #[serial_test::serial(targets)]
    #[test]
    fn ids_last_for_the_session_not_for_the_turn() {
        let key = "session-lifetime-test";
        let app = TargetSpec::App {
            app_pid: Some(9),
            app_name: "Beta".to_string(),
        };
        let window = TargetSpec::Window {
            app_pid: Some(9),
            app_name: "Beta".to_string(),
            key: WindowKey::new("k9"),
            label: "notes".to_string(),
        };
        in_session(key, || {
            let app_id = store_app_targets(std::slice::from_ref(&app))[0].clone();
            let window_id = store_window_targets(std::slice::from_ref(&window))[0].clone();
            set_last_surface(window.clone());

            cleanup_turn(key);
            assert_eq!(resolve_target(&app_id).unwrap(), app);
            assert_eq!(resolve_target(&window_id).unwrap(), window);
            assert_eq!(last_surface(), Some(window.clone()));

            forget_target(&window_id);
            assert!(resolve_target(&window_id).is_err());
            assert_eq!(resolve_target(&app_id).unwrap(), app);

            end_session(key);
            assert!(resolve_target(&app_id).is_err());
            assert_eq!(last_surface(), None);

            let fresh = store_app_targets(std::slice::from_ref(&app))[0].clone();
            assert_ne!(fresh, app_id);
            assert!(resolve_target(&app_id).is_err());
        });
    }

    #[serial_test::serial(targets)]
    #[test]
    fn forgetting_a_window_leaves_its_siblings_pinned() {
        let window = |key: &str| TargetSpec::Window {
            app_pid: Some(7),
            app_name: "Beta".to_string(),
            key: WindowKey::new(key),
            label: key.to_string(),
        };
        in_session("sibling-unpin-test", || {
            let (first, second) = (window("k1"), window("k2"));
            set_last_surface(first.clone());
            forget_last_surface(&second);
            assert_eq!(
                last_surface(),
                Some(first.clone()),
                "another window of the application does not unpin it"
            );
            forget_last_surface(&first);
            assert_eq!(last_surface(), None, "the window itself does");
            set_last_surface(second);
            forget_last_surface(&TargetSpec::App {
                app_pid: Some(7),
                app_name: "Beta".to_string(),
            });
            assert_eq!(last_surface(), None, "a gone application unpins its window");
        });
    }

    #[serial_test::serial(targets)]
    #[test]
    fn store_targets_keeps_ids_for_seen_surfaces_and_never_reuses_them() {
        in_session("target-identity-test", ids_follow_surfaces);
    }

    fn in_session<T>(key: &'static str, body: impl FnOnce() -> T) -> T {
        crate::agent::CURRENT_TOOL_AGENT_ID.sync_scope(Some(key.to_string()), body)
    }

    fn ids_follow_surfaces() {
        let window = |name: &str, key: &str| TargetSpec::Window {
            app_pid: Some(7),
            app_name: name.to_string(),
            key: WindowKey::new(key),
            label: format!("{key} title"),
        };
        let first = store_window_targets(&[window("Beta", "k1"), window("Beta", "k2")]);
        let again = store_window_targets(&[window("Beta", "k2"), window("Beta", "k1")]);
        assert_eq!(again, vec![first[1].clone(), first[0].clone()]);

        let after = store_window_targets(&[window("Beta", "k1"), window("Beta", "k3")]);
        assert_eq!(after[0], first[0]);
        assert_ne!(after[1], first[1]);
        assert_eq!(
            resolve_target(&first[1]).unwrap(),
            window("Beta", "k2"),
            "the id of a vanished window must not name its replacement"
        );

        // A rename keeps the key, so the id still names the same window and the label follows it.
        let renamed = TargetSpec::Window {
            app_pid: Some(7),
            app_name: "Beta (renamed)".to_string(),
            key: WindowKey::new("k1"),
            label: "a new title".to_string(),
        };
        assert_eq!(store_window_targets(&[renamed])[0], first[0]);
        assert_eq!(
            resolve_target(&first[0]).unwrap().describe(),
            "window \"a new title\" of Beta (renamed)"
        );
    }

    #[test]
    fn a11y_scale_maps_only_reconcilable_spaces() {
        let screen = surface(0.0, 0.0, 1440.0, 900.0);
        assert_eq!(a11y_scale(&screen, (1440, 900)), Some(1.0));
        assert_eq!(a11y_scale(&screen, (2880, 1800)), Some(2.0));
        assert_eq!(a11y_scale(&screen, (720, 450)), None);
        assert_eq!(a11y_scale(&screen, (2880, 900)), None);
        assert_eq!(a11y_scale(&surface(0.0, 0.0, 0.0, 0.0), (10, 10)), None);
        let scaled = scale_geometry(surface(10.0, 20.0, 100.0, 50.0), 2.0);
        assert_eq!(scaled, surface(20.0, 40.0, 200.0, 100.0));
    }

    #[test]
    fn impact_text_states_the_middle_outcome_without_advice_to_retry() {
        assert_eq!(impact_text("clicked".to_string(), Impact::Done), "clicked");
        assert_eq!(
            impact_text(
                "clicked".to_string(),
                Impact::DoneWith("ctrl may still be held down".to_string()),
            ),
            "clicked — ctrl may still be held down",
            "a delivered note is appended"
        );
        let text = impact_text(
            "clicked element e3".to_string(),
            Impact::Unconfirmed("the call was abandoned".to_string()),
        );
        assert!(text.starts_with("applied but unconfirmed"), "{text}");
        assert!(text.contains("may already have taken effect"), "{text}");
        assert!(text.contains("act twice"), "{text}");
        assert!(!text.contains("retry"), "{text}");

        let delivered = impact_note(Impact::Done, "the probe failed".to_string());
        assert!(
            matches!(&delivered, Impact::DoneWith(note) if note == "the probe failed"),
            "impact_note never upgrades a delivered outcome"
        );
        let delivered_with = impact_note(
            Impact::DoneWith("ctrl may still be held".to_string()),
            "the probe failed".to_string(),
        );
        assert!(
            matches!(&delivered_with, Impact::DoneWith(note) if note == "ctrl may still be held; the probe failed"),
            "a delivered note accumulates as a delivered note"
        );
        let unconfirmed = impact_note(
            Impact::Unconfirmed("abandoned".to_string()),
            "the probe failed".to_string(),
        );
        assert!(
            matches!(&unconfirmed, Impact::Unconfirmed(note) if note == "abandoned; the probe failed"),
            "an unconfirmed outcome stays unconfirmed"
        );
    }

    #[test]
    fn mark_elements_draws_refs_and_counts_marks() {
        let mut obs = framed_observation();
        obs.root.frame = Some((0.0, 0.0, 800.0, 600.0));
        obs.root.children[0].frame = Some((10.0, 10.0, 80.0, 24.0));
        obs.root.children[1].children[0].frame = Some((10.0, 50.0, 80.0, 24.0));
        let budget = CaptureBudget::default();
        let mut cap = Capture::alloc(&budget, "mark test", 160, 120).unwrap();
        assert!(cap.rgba.iter().all(|&b| b == 0));
        let (marked, eligible) = mark_elements(&mut cap, &obs);
        assert_eq!((marked, eligible), (2, 2));
        assert!(
            cap.rgba.iter().any(|&b| b != 0),
            "the rectangle and label drew pixels"
        );

        let mut plain = obs.clone();
        plain.root.children[0].actions.clear();
        plain.root.children[0].role = "AXGroup".to_string();
        plain.root.children[1].children[0].actions.clear();
        plain.root.children[1].children[0].role = "AXGroup".to_string();
        let mut cap2 = Capture::alloc(&budget, "mark test 2", 160, 120).unwrap();
        assert_eq!(mark_elements(&mut cap2, &plain), (0, 0));
        assert!(cap2.rgba.iter().all(|&b| b == 0));
    }

    #[test]
    fn bounded_tree_falls_back_to_a_compact_interactive_list() {
        let mut obs = sample_observation();
        obs.root.children.clear();
        for i in 0..150 {
            let mut child = leaf(
                "AXButton",
                &format!("Button {i} with a reasonably long name"),
            );
            child.frame = Some((
                10.0 + f64::from(i % 10) * 70.0,
                10.0 + f64::from(i / 10) * 30.0,
                60.0,
                24.0,
            ));
            child.value = Some(format!("value {i}"));
            obs.root.children.push(child);
        }
        let budget = 1200;
        let text = render_tree_bounded(&obs, counts(&obs.root), budget);
        assert!(
            text.chars().count() <= budget,
            "chars {} > {budget}",
            text.chars().count()
        );
        assert!(text.contains("[Compact:"), "{text}");
        assert!(text.contains("interactive elements"), "{text}");
        assert!(text.contains("[e2]"), "the first button is ref e2: {text}");
        assert!(text.contains("Narrow with observe"), "{text}");
        assert!(text.contains("observe"), "{text}");
        assert!(text.contains("depth") && text.contains("kind"), "{text}");

        let small = sample_observation();
        let full = render_tree_bounded(&small, counts(&small.root), usize::MAX);
        assert_eq!(
            render_tree_bounded(&small, counts(&small.root), full.chars().count()),
            full
        );

        let mut huge = sample_observation();
        huge.root.children[0].name = Some("Né".repeat(2000));
        huge.root.children[0].value = Some("Vü".repeat(2000));
        let text = render_tree_bounded(&huge, counts(&huge.root), 300);
        assert!(
            text.chars().count() <= 300,
            "chars {} > 300",
            text.chars().count()
        );
    }

    #[test]
    fn bounded_changes_include_refs_and_respect_budget() {
        let before = framed_observation();
        let before_counts = counts(&before.root);
        let mut after = before.clone();
        after.root.children[0].frame = Some((20.0, 10.0, 80.0, 24.0));
        after.root.children[0].value = Some("pressed".to_string());
        after.root.children[0].actions = vec!["open".to_string()];
        after.root.children[0].focused = true;
        after.root.children[1].children.clear();
        let mut appeared = leaf("AXButton", "Apply");
        appeared.frame = Some((200.0, 200.0, 80.0, 24.0));
        after.root.children.push(appeared);
        let look = Look {
            target: TargetSpec::Focused,
            obs: before,
            counts: before_counts,
            taken_at: Instant::now(),
        };
        let text = render_changes(&look, &after, counts(&after.root), true, 5000);
        for section in [
            "appeared:",
            "disappeared:",
            "moved:",
            "changed value:",
            "changed actions:",
            "changed focus:",
        ] {
            assert!(text.contains(section), "missing {section}: {text}");
        }
        assert!(text.contains("[e2]"), "{text}");
        assert!(text.contains("Refs refreshed"), "{text}");
        let disappeared = text
            .split("disappeared:")
            .nth(1)
            .and_then(|rest| rest.lines().nth(1))
            .unwrap_or("");
        assert!(
            !disappeared.contains("[e"),
            "a disappeared element has no new ref: {disappeared}"
        );
        let plain = render_changes(&look, &after, counts(&after.root), false, 5000);
        assert!(!plain.contains("[e"), "changed prints no refs: {plain}");
        let mut moved = look.obs.clone();
        moved.surface.x += 25.0;
        let moved_text = render_changes(&look, &moved, counts(&moved.root), true, 5000);
        assert!(
            moved_text.contains("Surface moved by"),
            "a surface move is reported: {moved_text}"
        );
        assert!(
            !moved_text.contains("nothing changed on this surface"),
            "a moved surface is not reported as unchanged: {moved_text}"
        );

        let mut big = after.clone();
        for i in 0..200 {
            let mut node = leaf("AXButton", &format!("Added é{i}"));
            node.frame = Some((f64::from(i), 0.0, 10.0, 10.0));
            big.root.children.push(node);
        }
        let text = render_changes(&look, &big, counts(&big.root), true, 1000);
        assert!(
            text.chars().count() <= 1000,
            "chars {} > 1000",
            text.chars().count()
        );
        assert!(
            text.contains("omitted") || text.contains("more"),
            "an honest omitted count: {text}"
        );
    }

    #[test]
    fn point_target_change_reports_the_element_under_a_point() {
        let before = framed_observation();
        let ok_point = (50.0 / 800.0 * NORMALIZED_MAX, 22.0 / 600.0 * NORMALIZED_MAX);
        let cancel_point = (50.0 / 800.0 * NORMALIZED_MAX, 62.0 / 600.0 * NORMALIZED_MAX);
        assert_eq!(point_target_change(&before, &before, &[ok_point]), None);
        let mut after = before.clone();
        after.root.children[0].name = Some("Changed".to_string());
        let change = point_target_change(&before, &after, &[ok_point]).expect("name changed");
        assert!(
            change.contains("OK") && change.contains("Changed"),
            "{change}"
        );
        let mut after2 = before.clone();
        after2.root.children[1].children[0].frame = Some((300.0, 300.0, 80.0, 24.0));
        let change = point_target_change(&before, &after2, &[cancel_point]).expect("target moved");
        assert!(
            change.contains("Cancel") && change.contains("Sample"),
            "{change}"
        );
    }

    #[test]
    fn bounded_narrow_stops_within_budget() {
        let mut obs = sample_observation();
        obs.root.children.clear();
        for i in 0..100 {
            let mut child = leaf("AXButton", &format!("Button é{i}"));
            child.frame = Some((10.0, 10.0 + f64::from(i) * 10.0, 80.0, 20.0));
            obs.root.children.push(child);
        }
        let look = Look {
            target: TargetSpec::Focused,
            counts: counts(&obs.root),
            obs,
            taken_at: Instant::now(),
        };
        let narrow = Narrow {
            at: None,
            depth: None,
            kind: Some("button".to_string()),
        };
        let budget = 1200;
        let text = render_narrow(&look, &narrow, true, budget).unwrap();
        assert!(
            text.chars().count() <= budget,
            "chars {} > {budget}",
            text.chars().count()
        );
        assert!(text.contains("elements of kind \"button\""), "{text}");
        assert!(
            text.contains("showing ") && text.contains("of 100"),
            "{text}"
        );
        assert!(text.contains("narrow further"), "{text}");
        assert!(text.contains("[e2]"), "refs are kept: {text}");
        let text = render_narrow(&look, &narrow, false, budget).unwrap();
        assert!(text.chars().count() <= budget);
        assert!(!text.contains("[e"), "{text}");
        assert!(text.contains("No refs"), "{text}");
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
        assert_eq!(
            normalized_center((f64::NAN, 0.0, 1.0, 1.0), &surface),
            Err(CenterError::Frame)
        );
        assert_eq!(
            normalized_center((0.0, 0.0, f64::INFINITY, 1.0), &surface),
            Err(CenterError::Frame)
        );
        assert_eq!(
            normalized_center(
                (0.0, 0.0, 1.0, 1.0),
                &SurfaceGeometry {
                    x: 0.0,
                    y: 0.0,
                    width: 0.0,
                    height: 10.0,
                }
            ),
            Err(CenterError::Surface)
        );
        assert_eq!(
            normalized_center(
                (0.0, 0.0, 1.0, 1.0),
                &SurfaceGeometry {
                    x: 0.0,
                    y: 0.0,
                    width: f64::NAN,
                    height: 10.0,
                }
            ),
            Err(CenterError::Surface)
        );
    }
}
