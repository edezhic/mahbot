//! Linux [`Backend`] for the Computer tool: AT-SPI2 accessibility (async D-Bus), XTEST input via
//! enigo, X11 stills via x11rb and Wayland stills via the Screenshot portal over zbus. Rust-only:
//! no capture packages beyond the session's own daemons.
//!
//! # Which server this is
//!
//! [`wayland`] decides stills and coordinate input: a Wayland session gets portal stills and no
//! coordinate input, whether or not `WAYLAND_DISPLAY` is set. XWayland counts as Wayland.
//!
//! # Nothing left held, and nothing left behind
//!
//! Input synthesis is fire-and-forget: a gesture that stops partway reports what may still be held,
//! and the buttons a call pressed are let go on the way out, an unwind included — though a call
//! abandoned inside a request of the server releases nothing until that request returns. The
//! portal's request is closed on every path; its image file is left where the portal put it.
//!
//! # A locked session is refused
//!
//! Input into a locked session would be reported delivered and a still would show the lock screen,
//! so systemd-logind's `LockedHint` is asked first; a session that does not answer is not refused.
//! The X screen saver's state is deliberately not read: a screen blanked with no locker still
//! receives input.
//!
//! Surface geometry is PIXELS on Linux: X11 has no stable logical-point space and mixed-DPI makes
//! translation unreliable — why the tool is accessibility-first here.
//!
//! A window's identity is its AT-SPI object reference (`unique bus name|object path`): a stored key
//! resolves to that very window or fails. A window still is a crop of the screen capture, since
//! only that shows the current visible pixels — occluders included, which the answer says — and
//! AT-SPI extents are reconciled with the pixel space by `core::a11y_scale`; on Wayland an
//! unreconcilable pair refuses the still.
//!
//! Mahbot's own window publishes no AT-SPI surface: no enumeration, no element tree, no still.
//!
//! What the platform cannot answer, the answers say: `apps` names a frontmost application only from
//! the applications' active state, a listing gives no front-to-back order, and a coordinate click
//! cannot be checked against the window under its point; focus comes from a bounded subtree search.
//!
//! A read never presents a ceiling as completeness: a truncated tree records it, an unreadable
//! application is named as unread, and an unreadable node is skipped with its subtree.
//!
//! Every exchange is bounded by the product's method timeout ([`core::EXCHANGE_DEADLINE`]) and one
//! aggregate budget ([`core::Budget`]) bounds resolution and the walk alike; a closed connection is
//! rebuilt by the next call.
//!
//! Nothing is sized by what the machine reports: names and values are cut at the product's cap as
//! they are read, and every still buffer is charged to the call's allowance (see [`core`]).

#![cfg(target_os = "linux")]
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::module_name_repetitions,
    clippy::semicolon_if_nothing_returned
)]

use super::core::{
    self, AppInfo, AppListing, Backend, Capture, CaptureBudget, ElementAct, FocusedElement, Impact,
    Locator, Modifier, MouseButton, Observation, RawInput, ScrollDirection, SurfaceGeometry,
    TargetSpec, Truncation, UiNode, UnreadWindows, WindowInfo, WindowKey, WindowListing, WindowOp,
};
use crate::util::display_server::wayland;
use crate::util::{UnwrapPoison, with_block_in_place};
use anyhow::Context as _;
use anyhow::anyhow;
use async_recursion::async_recursion;
use atspi::proxy::accessible::{AccessibleProxy, ObjectRefExt};
use atspi::proxy::bus::BusProxy;
use atspi::proxy::proxy_ext::{Proxies, ProxyExt};
use atspi::{CoordType, ObjectRef, ObjectRefOwned, Role, State as AtspiState};
use enigo::{Axis, Button, Coordinate, Direction, Enigo, Key, Keyboard, Mouse, Settings};
use futures_util::StreamExt as _;
use std::collections::{HashMap, HashSet};
use std::os::unix::process::CommandExt as _;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tokio::io::AsyncReadExt as _;
use tracing::{debug, warn};
use x11rb::connection::{Connection as _, RequestConnection as _};
use x11rb::protocol::{randr, xproto};
use x11rb::rust_connection::RustConnection;

pub(crate) static LINUX_BACKEND: LinuxBackend = LinuxBackend {
    connection: tokio::sync::Mutex::const_new(None),
};

pub(crate) struct LinuxBackend {
    /// The a11y bus connection, cloned out per call (never held across a call body).
    connection: tokio::sync::Mutex<Option<zbus::Connection>>,
}

/// Nodes one focus probe may visit.
const FOCUS_WALK_NODES: usize = 200;
/// Cap on text read into a node's `value`: one character past what the renderer shows.
const VALUE_READ_CHARS: i32 = core::RENDER_VALUE_CHARS as i32 + 1;
const INTERP_STEPS: usize = 12;

/// What a refused or timed-out a11y connection ends in — one message both states share; the next
/// call retries, so a restarted at-spi is picked up.
const CONN_DEGRADED_MSG: &str =
    "AT-SPI2 accessibility bus unavailable — is at-spi2 installed and the session bus running?";

const A11Y_REGISTRY: &str = "org.a11y.atspi.Registry";

/// Fail a call whose connection died under it. Every attribute and child read degrades to
/// `None`/empty, so a bus that went away mid-read would otherwise be reported as a window with
/// almost nothing in it; the next call re-establishes the link.
fn ensure_link(conn: &zbus::Connection) -> Result<(), anyhow::Error> {
    if conn.is_closed() {
        return Err(core::taxonomy_error(
            core::ERR_DEGRADED,
            "the accessibility connection was lost while the call ran, so what it did read is \
             incomplete — the next call reconnects; retry",
        ));
    }
    Ok(())
}

const TEXT_VALUE_ROLES: &[&str] = &[
    "text",
    "textfield",
    "entry",
    "paragraph",
    "label",
    "static",
    "tooltip",
];

const KNOWN_KEYS: &str = "return, enter, tab, space, delete/backspace, forwarddelete, escape, \
     home, end, pageup, pagedown, up, down, left, right, f1..f12, capslock, insert, shift, \
     ctrl/control, alt, cmd/meta/super, minus, equal, comma, period, slash, semicolon, quote, \
     backslash, backtick, leftbracket, rightbracket, a-z, 0-9";

impl LinuxBackend {
    /// The a11y bus connection, established on first use and rebuilt whenever the held one is
    /// closed (a killed `at-spi-bus-launcher` closes the socket).
    async fn conn(&self) -> Result<zbus::Connection, anyhow::Error> {
        let mut held = self.connection.lock().await;
        if let Some(conn) = held.as_ref() {
            if conn.is_closed() {
                warn!("at-spi connection closed — rebuilding it for this call");
                *held = None;
            } else {
                return Ok(conn.clone());
            }
        }
        match tokio::time::timeout(core::EXCHANGE_DEADLINE, open_a11y_bus()).await {
            Ok(Ok(conn)) => {
                *held = Some(conn.clone());
                Ok(conn)
            }
            Ok(Err(e)) => {
                // Nothing is cached on failure: a later success must take effect.
                debug!(error = %e, "atspi connection failed");
                Err(core::taxonomy_error(core::ERR_DEGRADED, CONN_DEGRADED_MSG))
            }
            Err(_) => {
                debug!("atspi connection attempt timed out");
                Err(core::taxonomy_error(
                    core::ERR_DEGRADED,
                    format!(
                        "{CONN_DEGRADED_MSG} (connecting did not answer within {}s — the next call \
                         retries)",
                        core::EXCHANGE_DEADLINE.as_secs()
                    ),
                ))
            }
        }
    }

    async fn surface_geometry_with(
        &self,
        target: &TargetSpec,
        budget: &mut core::Budget,
    ) -> Result<SurfaceGeometry, anyhow::Error> {
        match target {
            TargetSpec::Screen => {
                if wayland() {
                    // Zoom sizes itself from the last Screen capture so it never triggers a second
                    // portal dialog.
                    match *SCREEN_DIMS.lock().unwrap_poison() {
                        Some((w, h)) => Ok(SurfaceGeometry {
                            x: 0.0,
                            y: 0.0,
                            width: f64::from(w),
                            height: f64::from(h),
                        }),
                        None => Err(core::taxonomy_error(
                            core::ERR_DEGRADED,
                            if super::capture_known_available() {
                                "no cached Wayland screen size — capture the screen first; \
                                 accessibility observe/act remain available"
                            } else {
                                "no cached Wayland screen size — accessibility observe/act remain \
                                 available"
                            },
                        )),
                    }
                } else {
                    with_block_in_place(x11_screen_geometry)
                }
            }
            other => {
                let conn = self.conn().await?;
                let window = resolve_surface(&conn, other, budget).await?;
                let scale = a11y_pixel_scale(&conn, pixel_space(), budget).await?;
                Ok(core::scale_geometry(window.surface, scale))
            }
        }
    }

    async fn capture_screen_channel(
        &self,
        budget: &CaptureBudget,
    ) -> Result<(Capture, SurfaceGeometry), anyhow::Error> {
        if wayland() {
            let cap = portal_screenshot(budget).await?;
            let geo = SurfaceGeometry {
                x: 0.0,
                y: 0.0,
                width: f64::from(cap.width),
                height: f64::from(cap.height),
            };
            // X11 geometry is always live; only Wayland zoom reads the cache.
            *SCREEN_DIMS.lock().unwrap_poison() = Some((cap.width, cap.height));
            Ok((cap, geo))
        } else {
            with_block_in_place(|| x11_capture_screen(budget))
        }
    }
}

/// Open the a11y bus with the product's per-exchange deadline as the connection's own method
/// timeout.
async fn open_a11y_bus() -> anyhow::Result<zbus::Connection> {
    let session = zbus::Connection::session()
        .await
        .context("connect to the session bus")?;
    let bus = BusProxy::new(&session)
        .await
        .context("open the a11y bus address proxy")?;
    let address: zbus::Address = bus
        .get_address()
        .await
        .context("read the a11y bus address")?
        .parse()
        .context("parse the a11y bus address")?;
    zbus::connection::Builder::address(address)
        .context("prepare the a11y connection")?
        .method_timeout(core::EXCHANGE_DEADLINE)
        .build()
        .await
        .context("connect to the a11y bus")
}

/// The registry root, built as atspi builds it: the registry's properties are incompletely
/// implemented, so they are never cached.
async fn registry_root(conn: &zbus::Connection) -> anyhow::Result<AccessibleProxy<'_>> {
    AccessibleProxy::builder(conn)
        .destination(A11Y_REGISTRY)
        .map_err(|e| dbus_err(e, "access registry root"))?
        .cache_properties(zbus::proxy::CacheProperties::No)
        .build()
        .await
        .map_err(|e| dbus_err(e, "access registry root"))
}

/// systemd-logind, whose per-session `LockedHint` is the desktop-agnostic lock signal.
const LOGIND_DEST: &str = "org.freedesktop.login1";
const LOGIND_PATH: &str = "/org/freedesktop/login1";

/// How long the logind question may take, asked before every call that needs the desktop: a system
/// bus that stops answering costs this, not the call's budget.
const STATE_PROBE_TIMEOUT: Duration = Duration::from_secs(3);

/// The system bus, kept across calls the way the accessibility connection is: the probe runs before
/// every call, so it must not pay a connect each time.
static SYSTEM_BUS: tokio::sync::Mutex<Option<zbus::Connection>> =
    tokio::sync::Mutex::const_new(None);

async fn system_bus() -> Option<zbus::Connection> {
    let mut held = SYSTEM_BUS.lock().await;
    if let Some(conn) = held.as_ref() {
        if !conn.is_closed() {
            return Some(conn.clone());
        }
        *held = None;
    }
    let conn = zbus::Connection::system().await.ok()?;
    *held = Some(conn.clone());
    Some(conn)
}

/// `LockedHint` of this process's logind session, read under [`STATE_PROBE_TIMEOUT`]: logind is
/// optional, so the answer is only ever what the session published.
async fn locked_reason() -> Option<String> {
    let locked = tokio::time::timeout(STATE_PROBE_TIMEOUT, async {
        let conn = system_bus().await?;
        let manager = zbus::Proxy::new(
            &conn,
            LOGIND_DEST,
            LOGIND_PATH,
            "org.freedesktop.login1.Manager",
        )
        .await
        .ok()?;
        // "self" is logind resolving the caller by pid, so a process that belongs to no session of
        // its own (a user service) is answered with an error — "cannot tell".
        let (session,): (zbus::zvariant::OwnedObjectPath,) =
            manager.call("GetSession", &("self",)).await.ok()?;
        let proxy = zbus::Proxy::new(
            &conn,
            LOGIND_DEST,
            session.as_str(),
            "org.freedesktop.login1.Session",
        )
        .await
        .ok()?;
        proxy.get_property::<bool>("LockedHint").await.ok()
    })
    .await
    .ok()
    .flatten()?;
    locked.then(|| "the session's lock screen is active".to_string())
}

fn role_name(role: Role) -> String {
    match role {
        Role::Button => "pushbutton".to_string(),
        Role::Entry => "textfield".to_string(),
        Role::PageTab => "tab".to_string(),
        Role::PageTabList => "tabgroup".to_string(),
        Role::ListItem => "listitem".to_string(),
        Role::ScrollBar => "scrollbar".to_string(),
        other => format!("{other:?}").to_lowercase(),
    }
}

fn is_text_role(role: &str) -> bool {
    TEXT_VALUE_ROLES
        .iter()
        .any(|r| r.eq_ignore_ascii_case(role))
}

fn is_window_role(role: Role) -> bool {
    matches!(role, Role::Window | Role::Frame | Role::Dialog)
}

/// Union bounding rect of monitor rects `(x, y, w, h)` in pixels.
fn surface_from_rects(rects: &[(i32, i32, i32, i32)]) -> SurfaceGeometry {
    if rects.is_empty() {
        return SurfaceGeometry {
            x: 0.0,
            y: 0.0,
            width: 0.0,
            height: 0.0,
        };
    }
    let mut min_x = i32::MAX;
    let mut min_y = i32::MAX;
    let mut max_x = i32::MIN;
    let mut max_y = i32::MIN;
    for &(x, y, w, h) in rects {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x + w);
        max_y = max_y.max(y + h);
    }
    SurfaceGeometry {
        x: f64::from(min_x),
        y: f64::from(min_y),
        width: f64::from(max_x - min_x),
        height: f64::from(max_y - min_y),
    }
}

/// What a D-Bus / atspi error string names, classified once for both mappings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BusFault {
    Denied,
    Gone,
    /// The reply never arrived. Nothing says whether the call was performed.
    Transient,
    Other,
}

/// The single classification of an atspi/zbus error string, so the read and action mappings cannot
/// disagree about what is transient; a timed-out call belongs with the dropped replies. The
/// spellings are the ones the library really produces: `I/O error: timed out`,
/// `org.freedesktop.DBus.Error.TimedOut` and `I/O error: socket closed`.
fn classify_bus_fault(msg: &str) -> BusFault {
    let lower = msg.to_ascii_lowercase();
    if lower.contains("accessdenied")
        || lower.contains("notauthorized")
        || lower.contains("authfailed")
    {
        BusFault::Denied
    } else if lower.contains("serviceunknown")
        || lower.contains("unknownobject")
        || lower.contains("namehasnoowner")
        || lower.contains("unknownmethod")
    {
        BusFault::Gone
    } else if lower.contains("noreply")
        || lower.contains("timeout")
        || lower.contains("timedout")
        || lower.contains("timed out")
        || lower.contains("i/o error")
        || lower.contains("failed to connect")
    {
        BusFault::Transient
    } else {
        BusFault::Other
    }
}

/// Read error mapping: access denied → permission-denied, a gone app/object/method → stale-element,
/// a dropped reply → degraded, else plain. An action call maps through [`action_dbus_outcome`],
/// where a dropped reply may have carried the action through.
fn dbus_err(err: impl std::fmt::Display, ctx: &str) -> anyhow::Error {
    let msg = err.to_string();
    bus_error(classify_bus_fault(&msg), &msg, ctx)
}

fn bus_error(fault: BusFault, msg: &str, ctx: &str) -> anyhow::Error {
    match fault {
        BusFault::Denied => {
            core::taxonomy_error(core::ERR_PERMISSION_DENIED, format!("{ctx}: {msg}"))
        }
        BusFault::Gone => core::taxonomy_error(
            core::ERR_STALE_ELEMENT,
            format!("{ctx}: {msg} — app or window closed; re-enumerate"),
        ),
        BusFault::Transient => core::taxonomy_error(
            core::ERR_DEGRADED,
            format!("{ctx}: {msg} — transient bus failure, retry"),
        ),
        BusFault::Other => anyhow::anyhow!("{ctx}: {msg}"),
    }
}

/// Outcome of the ACTION call itself — never of the reads that precede it, which stay [`dbus_err`]
/// failures because nothing was performed yet.
fn action_dbus_outcome(err: impl std::fmt::Display, ctx: &str) -> anyhow::Result<Impact> {
    let msg = err.to_string();
    match classify_bus_fault(&msg) {
        BusFault::Transient => Ok(Impact::Unconfirmed(format!(
            "the accessibility call '{ctx}' failed at the bus level: {msg}"
        ))),
        fault => Err(bus_error(fault, &msg, ctx)),
    }
}

/// Identity of a window: its AT-SPI object reference, stable for as long as that window lives and
/// never positional (`core::WindowKey`).
fn window_key(object_ref: &ObjectRefOwned) -> WindowKey {
    WindowKey::new(format!(
        "{}|{}",
        object_ref.name_as_str().unwrap_or_default(),
        object_ref.path_as_str()
    ))
}

struct WindowHandle {
    object_ref: ObjectRefOwned,
    key: WindowKey,
    surface: SurfaceGeometry,
    title: String,
    active: bool,
    focused: bool,
}

/// Root accessible's children = applications that expose accessibility.
async fn enumerate_apps(
    conn: &zbus::Connection,
    budget: &core::Budget,
) -> Result<Vec<(ObjectRefOwned, AppInfo)>, anyhow::Error> {
    let root = registry_root(conn).await?;
    let app_refs = root
        .get_children()
        .await
        .map_err(|e| dbus_err(e, "enumerate applications"))?;
    let mut out = Vec::new();
    for app_ref in app_refs {
        budget.check()?;
        let Some(accessible) = app_ref.as_accessible_proxy(conn).await.ok() else {
            continue;
        };
        let name = core::cap_label(&accessible.name().await.unwrap_or_default());
        if name.is_empty() {
            continue;
        }
        out.push((app_ref, AppInfo { pid: None, name }));
    }
    // A listing that lost the bus mid-way would show as "no applications".
    ensure_link(conn)?;
    Ok(out)
}

async fn app_info_of(
    conn: &zbus::Connection,
    app_ref: &ObjectRefOwned,
) -> Result<AppInfo, anyhow::Error> {
    let accessible = app_ref
        .as_accessible_proxy(conn)
        .await
        .map_err(|e| dbus_err(e, "open application"))?;
    let name = core::cap_label(&accessible.name().await.unwrap_or_default());
    Ok(AppInfo { pid: None, name })
}

/// The two names a call addresses a window by: the application the target carries (else the one
/// resolution found) and the window's live title.
async fn surface_identity(
    target: &TargetSpec,
    window: &AccessibleProxy<'_>,
    resolved_app: &AppInfo,
) -> (String, Option<String>) {
    let app_name = target
        .app()
        .map_or_else(|| resolved_app.name.clone(), |(_, name)| name.to_string());
    (app_name, window.name().await.ok())
}

/// The application object an `a` id names, found by name (this desktop exposes no pid) among the
/// applications that publish an accessibility tree.
async fn resolve_app_object(
    conn: &zbus::Connection,
    app_name: &str,
    app_pid: Option<u32>,
    budget: &core::Budget,
) -> Result<ObjectRefOwned, anyhow::Error> {
    let apps = enumerate_apps(conn, budget).await?;
    let needle = app_name.to_lowercase();
    let by_name = apps
        .iter()
        .find(|(_, info)| info.name.to_lowercase() == needle);
    let by_pid = apps
        .iter()
        .find(|(_, info)| app_pid.is_some() && info.pid == app_pid);
    by_name
        .or(by_pid)
        .map(|(r, _)| r.clone())
        .ok_or_else(|| core::app_absent(app_name, core::AppAbsence::Unreachable))
}

/// Whether the element advertises more children than [`core::MAX_CHILDREN`]. Read before the list
/// itself, since `GetChildren` answers in one exchange; a count the target cannot produce is not a
/// claim, and the caller proceeds to the list.
async fn claims_too_many_children(accessible: &AccessibleProxy<'_>) -> bool {
    accessible
        .child_count()
        .await
        .is_ok_and(|count| count > core::MAX_CHILDREN as i32)
}

/// The app's window-role children (Window/Frame/Dialog): identity key, global screen extents, title
/// and active/focused state.
///
/// A failure to read the application or its children is an `Err`, never an empty list: "this app
/// has no windows" and "its windows could not be read" are different answers. A child whose own
/// proxy, role or extents cannot be read is skipped — one window's detail, not a failed read.
///
/// An application's part of a listing pays a few exchanges per window, so it checks its budget —
/// the call's, or the share it was given — before every read, those inside one window included: a
/// stall is caught at the next check, having overspent by that one read at most.
async fn app_window_handles(
    app_ref: &ObjectRefOwned,
    conn: &zbus::Connection,
    app_name: &str,
    budget: &core::Budget,
) -> Result<Vec<WindowHandle>, anyhow::Error> {
    let mut out = Vec::new();
    budget.check()?;
    let accessible = app_ref
        .as_accessible_proxy(conn)
        .await
        .map_err(|e| dbus_err(e, "read windows"))?;
    if claims_too_many_children(&accessible).await {
        return Err(core::taxonomy_error(
            core::ERR_DEGRADED,
            format!(
                "{app_name} advertises more than {} children — its windows were not read",
                core::MAX_CHILDREN
            ),
        ));
    }
    // A stalled count read must not be followed by the list read it cannot afford.
    budget.check()?;
    let mut children = accessible
        .get_children()
        .await
        .map_err(|e| dbus_err(e, "read windows"))?;
    children.truncate(core::MAX_CHILDREN);
    for child in children {
        budget.check()?;
        let Ok(ca) = child.as_accessible_proxy(conn).await else {
            continue;
        };
        let role = ca.get_role().await.unwrap_or(Role::Unknown);
        budget.check()?;
        if !is_window_role(role) {
            continue;
        }
        let title = core::cap_label(&ca.name().await.unwrap_or_default());
        budget.check()?;
        let state = ca.get_state().await.unwrap_or_default();
        budget.check()?;
        let Some(surface) = window_screen_extents(&ca, budget).await? else {
            continue;
        };
        out.push(WindowHandle {
            key: window_key(&child),
            object_ref: child,
            surface,
            title,
            active: state.contains(AtspiState::Active),
            focused: state.contains(AtspiState::Focused),
        });
    }
    Ok(out)
}

/// An element's global screen extents, checked per exchange so one stalled read cannot outlive the
/// caller's budget.
async fn window_screen_extents(
    accessible: &AccessibleProxy<'_>,
    budget: &core::Budget,
) -> Result<Option<SurfaceGeometry>, anyhow::Error> {
    budget.check()?;
    let Some(proxies) = accessible.proxies().await.ok() else {
        return Ok(None);
    };
    budget.check()?;
    let Some(comp) = proxies.component().await.ok() else {
        return Ok(None);
    };
    budget.check()?;
    let Some((x, y, w, h)) = comp.get_extents(CoordType::Screen).await.ok() else {
        return Ok(None);
    };
    Ok(Some(SurfaceGeometry {
        x: f64::from(x),
        y: f64::from(y),
        width: f64::from(w),
        height: f64::from(h),
    }))
}

/// A window target resolved, named, refused if minimized and measured: the reads every
/// window-shaped call makes before it can show, capture or map coordinates.
struct ResolvedSurface {
    object_ref: ObjectRefOwned,
    app_pid: Option<u32>,
    app_name: String,
    title: Option<String>,
    surface: SurfaceGeometry,
}

/// The one place a window target becomes a named, measurable surface.
async fn resolve_surface(
    conn: &zbus::Connection,
    target: &TargetSpec,
    budget: &mut core::Budget,
) -> Result<ResolvedSurface, anyhow::Error> {
    let (object_ref, app_info) = resolve_window(conn, target, budget).await?;
    let proxy = object_ref
        .as_accessible_proxy(conn)
        .await
        .map_err(|e| dbus_err(e, "open window"))?;
    let (app_name, title) = surface_identity(target, &proxy, &app_info).await;
    budget.check()?;
    let label = core::name_surface(budget, &app_name, title.as_deref());
    refuse_minimized(&proxy).await?;
    budget.check()?;
    let surface = window_screen_extents(&proxy, budget)
        .await?
        .ok_or_else(|| core::unanswered(&label, "for its window geometry"))?;
    Ok(ResolvedSurface {
        object_ref,
        app_pid: app_info.pid,
        app_name,
        title,
        surface,
    })
}

/// Refuse a minimized (Iconified) window before its frame is used: it keeps the extents it had
/// before it was minimized, so a crop or a mapped point would be about another part of the screen.
async fn refuse_minimized(proxy: &AccessibleProxy<'_>) -> Result<(), anyhow::Error> {
    if proxy
        .get_state()
        .await
        .is_ok_and(|state| state.contains(AtspiState::Iconified))
    {
        return Err(core::minimized_window(&core::cap_label(
            &proxy.name().await.unwrap_or_default(),
        )));
    }
    Ok(())
}

/// Resolve a stored window key to exactly the window it names: it either lands on that window or
/// fails with [`core::ERR_SURFACE_GONE`] — never another window of the app, never coordinates.
async fn resolve_window_by_key(
    conn: &zbus::Connection,
    app_name: &str,
    key: &WindowKey,
) -> Result<ObjectRefOwned, anyhow::Error> {
    let object_ref = object_ref_from_key(key).ok_or_else(|| core::surface_gone(app_name))?;
    let accessible = object_ref
        .as_accessible_proxy(conn)
        .await
        .map_err(|e| window_gone_or_silent(e, app_name))?;
    let role = accessible
        .get_role()
        .await
        .map_err(|e| window_gone_or_silent(e, app_name))?;
    if !is_window_role(role) {
        return Err(core::surface_gone(app_name));
    }
    Ok(object_ref)
}

/// The failure for a stored window key.
fn window_gone_or_silent(err: impl std::fmt::Display, app_name: &str) -> anyhow::Error {
    let msg = err.to_string();
    match classify_bus_fault(&msg) {
        BusFault::Gone => core::surface_gone(app_name),
        BusFault::Transient => core::unanswered(
            &core::surface_label(app_name, None),
            "when the call looked for it",
        ),
        fault => bus_error(fault, &msg, "resolve the window"),
    }
}

/// Parse a [`WindowKey`] back into an owned object reference.
fn object_ref_from_key(key: &WindowKey) -> Option<ObjectRefOwned> {
    let (name, path) = key.as_str().split_once('|')?;
    let name = zbus::names::UniqueName::try_from(name).ok()?;
    let path = zbus::zvariant::ObjectPath::try_from(path).ok()?;
    Some(ObjectRef::new_owned(name.to_owned(), path.to_owned()))
}

/// The app's own window: the one reporting active/focused state, else its first.
async fn app_current_window(
    conn: &zbus::Connection,
    app_ref: &ObjectRefOwned,
    app_name: &str,
    budget: &core::Budget,
) -> Result<ObjectRefOwned, anyhow::Error> {
    let wins = app_window_handles(app_ref, conn, app_name, budget).await?;
    if let Some(w) = wins.iter().find(|w| w.active || w.focused) {
        return Ok(w.object_ref.clone());
    }
    wins.into_iter()
        .next()
        .map(|w| w.object_ref)
        .ok_or_else(|| core::app_absent(app_name, core::AppAbsence::Windowless))
}

/// The one window reporting active/focused across every application.
async fn resolve_focused_window(
    conn: &zbus::Connection,
    budget: &core::Budget,
) -> Result<(ObjectRefOwned, AppInfo), anyhow::Error> {
    let apps = enumerate_apps(conn, budget).await?;
    let mut matches = Vec::new();
    let mut skipped = None;
    for (app_ref, app_info) in &apps {
        budget.check()?;
        let slice = budget.slice(core::APP_SLICE, core::windows_label(&app_info.name));
        match app_window_handles(app_ref, conn, &app_info.name, &slice).await {
            Ok(handles) => {
                for w in handles {
                    if w.active || w.focused {
                        matches.push((w.object_ref, app_info.clone()));
                    }
                }
            }
            // Its share ran out: remembered, because it may be the window the caller is after.
            Err(_) => {
                if slice.expired() {
                    skipped = Some(slice);
                }
            }
        }
    }
    match matches.len() {
        1 => return Ok(matches.remove(0)),
        0 => {}
        n => {
            return Err(core::taxonomy_error(
                core::ERR_NOT_MATCHED,
                format!(
                    "{n} windows report active/focused state — enumerate apps/windows to pick a \
                     surface"
                ),
            ));
        }
    }
    // Nothing reported focus.
    budget.check()?;
    if let Some(slice) = skipped {
        return Err(core::taxonomy_error(
            core::ERR_DEGRADED,
            format!("{}, and no window reports active/focused", slice.note()),
        ));
    }
    Err(core::taxonomy_error(
        core::ERR_NOT_MATCHED,
        "no focused window found (no window reports active/focused) — enumerate apps/windows first",
    ))
}

/// Resolve a non-`Screen` target to its window object + owning app, under the call's budget:
/// resolution walks every application, so a hung unrelated one must not hold this work.
async fn resolve_window(
    conn: &zbus::Connection,
    target: &TargetSpec,
    budget: &core::Budget,
) -> Result<(ObjectRefOwned, AppInfo), anyhow::Error> {
    match target {
        TargetSpec::Screen => Err(core::screen_observe_error()),
        TargetSpec::Focused => resolve_focused_window(conn, budget).await,
        TargetSpec::App { app_pid, app_name } => {
            let app_ref = resolve_app_object(conn, app_name, *app_pid, budget).await?;
            let win_ref = app_current_window(conn, &app_ref, app_name, budget).await?;
            let app_info = app_info_of(conn, &app_ref).await?;
            Ok((win_ref, app_info))
        }
        TargetSpec::Window {
            app_pid,
            app_name,
            key,
            ..
        } => {
            let win_ref = resolve_window_by_key(conn, app_name, key).await?;
            Ok((
                win_ref,
                AppInfo {
                    pid: *app_pid,
                    name: app_name.clone(),
                },
            ))
        }
    }
}

/// The whole screen in the accessibility coordinate space (the registry root's own `Component`
/// extents). A failed exchange is `Ok(None)`; a spent budget is an error, since a target that
/// stopped answering is not "nothing was reported".
async fn a11y_screen_extents(
    conn: &zbus::Connection,
    budget: &core::Budget,
) -> Result<Option<SurfaceGeometry>, anyhow::Error> {
    budget.check()?;
    let Some(root) = registry_root(conn).await.ok() else {
        return Ok(None);
    };
    window_screen_extents(&root, budget).await
}

/// The pixel space stills and coordinate mapping use: the X11 virtual desktop, or the last portal
/// capture's size on Wayland.
fn pixel_space() -> Option<(u32, u32)> {
    if wayland() {
        *SCREEN_DIMS.lock().unwrap_poison()
    } else {
        with_block_in_place(x11_screen_geometry)
            .ok()
            .map(|geo| (geo.width.round() as u32, geo.height.round() as u32))
    }
}

/// What to do instead when an accessibility space cannot be mapped into pixels: the one tail every
/// refusal in [`a11y_pixel_scale`] ends with.
fn a11y_unmapped_guidance() -> &'static str {
    if super::capture_known_available() {
        "capture target: \"screen\" first — its still and zoom always work — and prefer ref \
         actions, which need no pixels"
    } else {
        "prefer ref actions, which need no pixels"
    }
}

/// The scale between accessibility extents and the pixel space `pixels` describes — the one owner
/// of that reconciliation, so a crop and a coordinate map cannot disagree. On X11 a root covering
/// one output of a larger desktop is a sub-rect, not a scale, so it falls back to 1:1; Wayland's
/// per-output scaling leaves no such guarantee, so an unreconcilable space there is refused.
async fn a11y_pixel_scale(
    conn: &zbus::Connection,
    pixels: Option<(u32, u32)>,
    budget: &core::Budget,
) -> Result<f64, anyhow::Error> {
    let Some((width, height)) = pixels else {
        return Err(core::taxonomy_error(
            core::ERR_DEGRADED,
            format!(
                "the screen's pixel size is not known, so accessibility extents cannot be mapped \
                 into it — {}",
                a11y_unmapped_guidance()
            ),
        ));
    };
    let Some(extents) = a11y_screen_extents(conn, budget).await? else {
        // Nothing was compared, so this is not a mismatch: the accessibility stack did not report
        // the screen at all.
        if !wayland() {
            return Ok(1.0);
        }
        return Err(core::taxonomy_error(
            core::ERR_DEGRADED,
            format!(
                "the accessibility stack did not report the screen's geometry, so its coordinates \
                 cannot be mapped into the captured pixels — {}",
                a11y_unmapped_guidance()
            ),
        ));
    };
    match core::a11y_scale(&extents, (width, height)) {
        Some(scale) => Ok(scale),
        None if !wayland() => Ok(1.0),
        None => Err(core::taxonomy_error(
            core::ERR_DEGRADED,
            format!(
                "the accessibility extents could not be reconciled with the {width}x{height} \
                 screen pixels, so nothing was mapped — {}",
                a11y_unmapped_guidance()
            ),
        )),
    }
}

/// One window still: the window's AT-SPI extents mapped into the captured pixels by the scale both
/// spaces share, then cropped. `cap_geo` is the geometry coordinates are mapped with (the X11
/// virtual desktop, the portal image on Wayland), so `cap` and `cap_geo` describe the same pixels;
/// extents are screen-relative (`CoordType::Screen`).
async fn window_still(
    conn: &zbus::Connection,
    win: &SurfaceGeometry,
    cap: &Capture,
    cap_geo: &SurfaceGeometry,
    budget: &CaptureBudget,
    lookup: &core::Budget,
) -> Result<Capture, anyhow::Error> {
    let scale = a11y_pixel_scale(conn, Some((cap.width, cap.height)), lookup).await?;
    // The crop is clamped to the captured screen, so a window that hangs off it yields its visible
    // part — the same result as before the reconciliation existed.
    core::crop_rgba(
        cap,
        core::window_capture_rect(&core::scale_geometry(*win, scale), cap_geo)?,
        budget,
        "the window still",
    )
}

/// One node and its subtree, `Ok(None)` when the node is not emitted (it could not be opened, or
/// the node ceiling was reached). `Err` is the aggregate budget running out: a refused or timed-out
/// attribute only loses that detail, but a spent budget ends the call.
#[async_recursion]
async fn walk_node(
    object_ref: &ObjectRefOwned,
    conn: &zbus::Connection,
    depth: usize,
    handles: &mut Vec<ObjectRefOwned>,
    nodes: &mut usize,
    truncation: &mut Truncation,
    budget: &core::Budget,
) -> anyhow::Result<Option<UiNode>> {
    budget.check()?;
    if *nodes >= core::MAX_TREE_NODES {
        truncation.hit_node_ceiling(core::MAX_TREE_NODES);
        return Ok(None);
    }
    let Some(accessible) = object_ref.as_accessible_proxy(conn).await.ok() else {
        return Ok(None);
    };
    *nodes += 1;
    handles.push(object_ref.clone());

    let role = role_name(accessible.get_role().await.unwrap_or(Role::Unknown));
    let name = accessible
        .name()
        .await
        .ok()
        .map(|name| truncation.keep_name(&name));
    let proxies = accessible.proxies().await.ok();
    // A node's own reads are several exchanges; a target that stalls across them must not be
    // allowed to spend the budget of the whole walk here.
    budget.check()?;

    // Read one character past what the renderer shows ([`VALUE_READ_CHARS`]), so the value never
    // needs the shared read cap and the renderer's count states the display cut.
    let value = tree_value(proxies.as_ref(), &role).await;
    let frame = tree_frame(proxies.as_ref()).await;
    let actions = tree_actions(proxies.as_ref()).await;
    budget.check()?;
    let focused = accessible
        .get_state()
        .await
        .is_ok_and(|s| s.contains(AtspiState::Focused));

    let mut children = Vec::new();
    if depth >= core::MAX_TREE_DEPTH {
        // The node's subtree is not read.
        if node_has_children(&accessible).await {
            truncation.cut_depth(core::MAX_TREE_DEPTH);
        }
    } else {
        budget.check()?;
        if let Some(child_refs) = walkable_children(&accessible, truncation).await {
            for child in child_refs {
                if *nodes >= core::MAX_TREE_NODES {
                    truncation.hit_node_ceiling(core::MAX_TREE_NODES);
                    break;
                }
                if let Some(child_node) =
                    walk_node(&child, conn, depth + 1, handles, nodes, truncation, budget).await?
                {
                    children.push(child_node);
                }
            }
        }
    }

    Ok(Some(UiNode {
        role,
        name,
        value,
        frame,
        actions,
        focused,
        children,
    }))
}

/// Whether a node has any children, at the depth ceiling where only the yes/no is wanted. A count
/// beyond the child ceiling answers without paying for the list; one that cannot be trusted falls
/// back to the list.
async fn node_has_children(accessible: &AccessibleProxy<'_>) -> bool {
    if claims_too_many_children(accessible).await {
        return true;
    }
    accessible
        .get_children()
        .await
        .is_ok_and(|children| !children.is_empty())
}

/// A node's children, or `None` when its advertised count exceeds the child ceiling — a
/// spreadsheet's cell list advertises near 2^31.
async fn walkable_children(
    accessible: &AccessibleProxy<'_>,
    truncation: &mut Truncation,
) -> Option<Vec<ObjectRefOwned>> {
    if claims_too_many_children(accessible).await {
        truncation.cut_children(core::MAX_CHILDREN);
        return None;
    }
    let mut children = accessible.get_children().await.ok()?;
    if children.len() > core::MAX_CHILDREN {
        children.truncate(core::MAX_CHILDREN);
        truncation.trim_children(core::MAX_CHILDREN);
    }
    Some(children)
}

async fn build_tree(
    root_ref: &ObjectRefOwned,
    conn: &zbus::Connection,
    budget: &core::Budget,
) -> anyhow::Result<(UiNode, Vec<ObjectRefOwned>, Truncation)> {
    let mut handles = Vec::new();
    let mut nodes = 0usize;
    let mut truncation = Truncation::default();
    let Some(node) = walk_node(
        root_ref,
        conn,
        0,
        &mut handles,
        &mut nodes,
        &mut truncation,
        budget,
    )
    .await?
    else {
        // The root is the one node whose absence is not a detail: without it nothing was read at
        // all, and an empty tree would present that as a window with no content.
        return Err(core::taxonomy_error(
            core::ERR_DEGRADED,
            format!(
                "{} did not answer for its accessibility root, so nothing was read — {}",
                budget.target(),
                core::unanswered_next_step()
            ),
        ));
    };
    // A walk that lost the bus mid-way degrades per node, so what it kept would read as a thin
    // window; say the read is incomplete instead.
    ensure_link(conn)?;
    Ok((node, handles, truncation))
}

/// The focused element in a window's subtree, by the one state AT-SPI publishes.
async fn focused_node(
    root: &ObjectRefOwned,
    conn: &zbus::Connection,
    budget: &core::Budget,
) -> Option<FocusedElement> {
    let mut stack = vec![(root.clone(), 0usize)];
    let mut visited = 0usize;
    while let Some((object_ref, depth)) = stack.pop() {
        if visited >= FOCUS_WALK_NODES || budget.check().is_err() {
            return None;
        }
        visited += 1;
        let accessible = object_ref.as_accessible_proxy(conn).await.ok()?;
        let state = accessible.get_state().await.ok()?;
        if state.contains(AtspiState::Focused) {
            let kind = role_name(accessible.get_role().await.unwrap_or(Role::Unknown));
            let name = accessible
                .name()
                .await
                .ok()
                .map(|name| crate::util::truncate(&name, core::MAX_NAME_CHARS));
            return Some(FocusedElement {
                kind,
                name: name.filter(|name| !name.is_empty()),
            });
        }
        if depth >= core::MAX_TREE_DEPTH {
            continue;
        }
        let children = accessible.get_children().await.ok()?;
        // Reverse push keeps the traversal in DFS pre-order.
        for child in children.into_iter().rev() {
            stack.push((child, depth + 1));
        }
    }
    None
}

async fn tree_value(proxies: Option<&Proxies<'_>>, role: &str) -> Option<String> {
    let proxies = proxies?;
    if !is_text_role(role) {
        return None;
    }
    let text = proxies.text().await.ok()?;
    let count = text.character_count().await.ok()?;
    if count <= 0 {
        return None;
    }
    // A text longer than the cap is read up to it and shown cut, never dropped: an absent value
    // would read as "this field is empty".
    text.get_text(0, count.min(VALUE_READ_CHARS)).await.ok()
}

async fn tree_frame(proxies: Option<&Proxies<'_>>) -> Option<(f64, f64, f64, f64)> {
    let proxies = proxies?;
    let comp = proxies.component().await.ok()?;
    let (x, y, w, h) = comp.get_extents(CoordType::Window).await.ok()?;
    if w <= 0 || h <= 0 {
        return None;
    }
    Some((f64::from(x), f64::from(y), f64::from(w), f64::from(h)))
}

async fn tree_actions(proxies: Option<&Proxies<'_>>) -> Vec<String> {
    let Some(proxies) = proxies else {
        return Vec::new();
    };
    let Ok(action) = proxies.action().await else {
        return Vec::new();
    };
    let Ok(actions) = action.get_actions().await else {
        return Vec::new();
    };
    actions
        .into_iter()
        .filter_map(|a| (!a.name.is_empty()).then(|| a.name.to_lowercase()))
        .collect()
}

/// The AT-SPI action names tried, in order, for a press-like invocation.
const PRESS_ACTIONS: &[&str] = &["press", "click", "open", "toggle"];
/// The AT-SPI action names tried, in order, for opening a submenu: a press-like action, or an
/// explicit expand on toolkits whose submenu items expose only `expand`.
const OPEN_ACTIONS: &[&str] = &["press", "click", "open", "toggle", "expand"];
/// The AT-SPI action names tried, in order, for opening a context menu.
const SHOW_MENU_ACTIONS: &[&str] = &["show-menu", "showmenu", "menu", "context-menu", "open menu"];

/// The index of the first action named in `candidates`.
fn matching_action_index(actions: &[atspi::Action], candidates: &[&str]) -> Option<usize> {
    actions.iter().position(|a| {
        let name = a.name.trim();
        candidates
            .iter()
            .any(|wanted| name.eq_ignore_ascii_case(wanted))
    })
}

async fn run_action(
    action: &atspi::proxy::action::ActionProxy<'_>,
    actions: &[atspi::Action],
    idx: usize,
    ctx: &str,
) -> Result<Impact, anyhow::Error> {
    let ok = match action.do_action(idx as i32).await {
        Ok(ok) => ok,
        Err(e) => return action_dbus_outcome(e, ctx),
    };
    if ok {
        Ok(Impact::Done)
    } else {
        Err(anyhow!("action '{}' reported failure", actions[idx].name))
    }
}

/// Invoke the first action whose name matches `candidates`, refusing an element that exposes none
/// of them.
async fn invoke_named_action(
    proxies: &Proxies<'_>,
    candidates: &[&str],
    missing: &str,
    ctx: &str,
) -> Result<Impact, anyhow::Error> {
    let action = proxies
        .action()
        .await
        .map_err(|e| dbus_err(e, "read actions"))?;
    let actions = action
        .get_actions()
        .await
        .map_err(|e| dbus_err(e, "list actions"))?;
    let Some(idx) = matching_action_index(&actions, candidates) else {
        let available = actions
            .iter()
            .map(|a| a.name.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        return Err(core::taxonomy_error(
            core::ERR_UNSUPPORTED,
            format!("{missing}; available actions: {available} — click it by coordinates instead"),
        ));
    };
    run_action(&action, &actions, idx, ctx).await
}

/// Invoke the first action whose name matches `candidates`; `Ok(None)` when the element exposes
/// no matching action (a submenu item that opens without one).
async fn try_invoke_named_action(
    proxies: &Proxies<'_>,
    candidates: &[&str],
    ctx: &str,
) -> Result<Option<Impact>, anyhow::Error> {
    let Ok(action) = proxies.action().await else {
        return Ok(None);
    };
    let Ok(actions) = action.get_actions().await else {
        return Ok(None);
    };
    let Some(idx) = matching_action_index(&actions, candidates) else {
        return Ok(None);
    };
    run_action(&action, &actions, idx, ctx).await.map(Some)
}

async fn show_menu_element(proxies: &Proxies<'_>) -> Result<Impact, anyhow::Error> {
    invoke_named_action(
        proxies,
        SHOW_MENU_ACTIONS,
        "element has no show-menu action",
        "perform action",
    )
    .await
}

async fn press_element(proxies: &Proxies<'_>) -> Result<Impact, anyhow::Error> {
    invoke_named_action(
        proxies,
        PRESS_ACTIONS,
        "element has no press/open action",
        "perform action",
    )
    .await
}

async fn set_element_value(
    proxies: &Proxies<'_>,
    role: &str,
    text: &str,
) -> Result<Impact, anyhow::Error> {
    if role.to_lowercase().contains("password") {
        return Err(core::taxonomy_error(
            core::ERR_UNSUPPORTED,
            "element is a password field — SetValue refused (use raw input to type)",
        ));
    }
    if let Ok(editable) = proxies.editable_text().await {
        let ok = match editable.set_text_contents(text).await {
            Ok(ok) => ok,
            Err(e) => return action_dbus_outcome(e, "set text contents"),
        };
        return if ok {
            Ok(Impact::Done)
        } else {
            Err(anyhow!("set-text-contents returned false"))
        };
    }
    if let Ok(value) = proxies.value().await
        && let Ok(num) = text.trim().parse::<f64>()
    {
        if let Err(e) = value.set_current_value(num).await {
            return action_dbus_outcome(e, "set current value");
        }
        return Ok(Impact::Done);
    }
    Err(core::taxonomy_error(
        core::ERR_UNSUPPORTED,
        "element has no editable-text or value interface — SetValue not available; use raw input",
    ))
}

/// Bring a window to the front and prove it got there.
async fn raise_window(
    conn: &zbus::Connection,
    window_ref: &ObjectRefOwned,
    target: &TargetSpec,
) -> Result<(), anyhow::Error> {
    let proxy = window_ref
        .as_accessible_proxy(conn)
        .await
        .map_err(|e| dbus_err(e, "open window"))?;
    if let Ok(proxies) = proxy.proxies().await
        && let Ok(component) = proxies.component().await
    {
        let _ = component.grab_focus().await;
    }
    for _ in 0..core::RAISE_SETTLE_STEPS {
        let state = proxy
            .get_state()
            .await
            .map_err(|e| dbus_err(e, "read window state"))?;
        if state.contains(AtspiState::Active) || state.contains(AtspiState::Focused) {
            return Ok(());
        }
        tokio::time::sleep(Duration::from_millis(core::RAISE_SETTLE_MS)).await;
    }
    Err(core::not_brought_forward(target.describe()))
}

fn enigo_mod_key(m: Modifier) -> Key {
    match m {
        Modifier::Cmd => Key::Meta,
        Modifier::Ctrl => Key::Control,
        Modifier::Alt => Key::Alt,
        Modifier::Shift => Key::Shift,
    }
}

fn enigo_button(b: MouseButton) -> Button {
    match b {
        MouseButton::Left => Button::Left,
        MouseButton::Right => Button::Right,
        MouseButton::Middle => Button::Middle,
    }
}

fn char_key(c: char) -> Option<Key> {
    match c {
        ' ' => Some(Key::Space),
        '\t' => Some(Key::Tab),
        _ if c.is_ascii() && !c.is_control() => Some(Key::Unicode(c)),
        _ => None,
    }
}

fn enigo_key(name: &str) -> Result<Key, String> {
    if let Ok(c) = name.parse::<char>()
        && let Some(key) = char_key(c)
    {
        return Ok(key);
    }
    let k = name.to_lowercase();
    let key = match k.as_str() {
        "return" | "enter" => Key::Return,
        "tab" => Key::Tab,
        "space" => Key::Space,
        "delete" | "backspace" => Key::Backspace,
        "forwarddelete" => Key::Delete,
        "escape" => Key::Escape,
        "home" => Key::Home,
        "end" => Key::End,
        "pageup" => Key::PageUp,
        "pagedown" => Key::PageDown,
        "up" => Key::UpArrow,
        "down" => Key::DownArrow,
        "left" => Key::LeftArrow,
        "right" => Key::RightArrow,
        "capslock" => Key::CapsLock,
        "insert" => Key::Insert,
        "shift" => Key::Shift,
        "ctrl" | "control" => Key::Control,
        "alt" | "option" => Key::Alt,
        "cmd" | "command" | "meta" | "super" => Key::Meta,
        "f1" => Key::F1,
        "f2" => Key::F2,
        "f3" => Key::F3,
        "f4" => Key::F4,
        "f5" => Key::F5,
        "f6" => Key::F6,
        "f7" => Key::F7,
        "f8" => Key::F8,
        "f9" => Key::F9,
        "f10" => Key::F10,
        "f11" => Key::F11,
        "f12" => Key::F12,
        "minus" => Key::Unicode('-'),
        "equal" => Key::Unicode('='),
        "comma" => Key::Unicode(','),
        "period" | "dot" => Key::Unicode('.'),
        "slash" => Key::Unicode('/'),
        "semicolon" => Key::Unicode(';'),
        "quote" => Key::Unicode('\''),
        "backslash" => Key::Unicode('\\'),
        "backtick" => Key::Unicode('`'),
        "leftbracket" => Key::Unicode('['),
        "rightbracket" => Key::Unicode(']'),
        _ => {
            return Err(format!(
                "unknown key '{name}' — supported keys: {KNOWN_KEYS}"
            ));
        }
    };
    Ok(key)
}

/// One call's synthesis session: the `Enigo` it drives and the mouse buttons it has pressed and not
/// yet released.
struct InputSession {
    enigo: Enigo,
    buttons: Vec<Button>,
}

impl InputSession {
    fn new() -> Result<Self, anyhow::Error> {
        let enigo =
            Enigo::new(&Settings::default()).map_err(|e| anyhow!("enigo init failed: {e}"))?;
        Ok(Self {
            enigo,
            buttons: Vec::new(),
        })
    }

    /// Press `button`, recorded BEFORE the attempt: a press that errors may still have reached the
    /// server, so it must be released either way.
    fn press_button(&mut self, button: Button) -> Result<(), enigo::InputError> {
        self.buttons.push(button);
        self.enigo.button(button, Direction::Press)
    }

    /// Release `button`; only a release that went through drops it from the held list.
    fn release_button(&mut self, button: Button) -> Result<(), enigo::InputError> {
        let released = self.enigo.button(button, Direction::Release);
        if released.is_ok() {
            self.buttons.retain(|held| *held != button);
        }
        released
    }
}

impl Drop for InputSession {
    fn drop(&mut self) {
        for button in self.buttons.drain(..) {
            let _ = self.enigo.button(button, Direction::Release);
        }
    }
}

/// Press `mods` in order. `Err` carries the index of the modifier whose press failed and that
/// failure: it and every modifier before it may be down.
fn press_modifiers(
    session: &mut InputSession,
    mods: &[Modifier],
) -> Result<(), (usize, enigo::InputError)> {
    for (i, m) in mods.iter().enumerate() {
        if let Err(e) = session.enigo.key(enigo_mod_key(*m), Direction::Press) {
            return Err((i, e));
        }
    }
    Ok(())
}

fn release_modifiers(session: &mut InputSession, mods: &[Modifier]) -> Result<(), anyhow::Error> {
    for m in mods.iter().rev() {
        session
            .enigo
            .key(enigo_mod_key(*m), Direction::Release)
            .map_err(input_err)?;
    }
    Ok(())
}

/// Release `mods` and, when that fails, name what a held modifier costs and who can clear it: the
/// chord and every character typed after it would be modified.
fn release_note(session: &mut InputSession, mods: &[Modifier]) -> Option<String> {
    if mods.is_empty() || release_modifiers(session, mods).is_ok() {
        return None;
    }
    let names = mods
        .iter()
        .map(|m| match m {
            Modifier::Cmd => "cmd",
            Modifier::Ctrl => "ctrl",
            Modifier::Alt => "alt",
            Modifier::Shift => "shift",
        })
        .collect::<Vec<_>>()
        .join(", ");
    Some(format!(
        "{names} may still be held down, so every later chord and typed character may be modified \
         — ask the owner to clear it before acting again"
    ))
}

fn with_held(detail: String, held: Option<String>) -> String {
    match held {
        Some(held) => format!("{detail}; {held}"),
        None => detail,
    }
}

/// The result of an actuation whose own input is delivered: done, unless letting go of the
/// modifiers failed, which the result then has to say.
fn done_after_release(session: &mut InputSession, mods: &[Modifier]) -> Impact {
    match release_note(session, mods) {
        None => Impact::Done,
        Some(note) => Impact::DoneWith(note),
    }
}

/// The failure of an actuation that stopped before its own input was delivered.
fn press_failed(
    session: &mut InputSession,
    mods: &[Modifier],
    what: &str,
    err: &enigo::InputError,
) -> anyhow::Error {
    core::taxonomy_error(
        core::ERR_DEGRADED,
        with_held(format!("{what} ({err})"), release_note(session, mods)),
    )
}

fn scroll_params(direction: ScrollDirection, amount: u32) -> (i32, Axis) {
    // The tool bounds the amount before it gets here; the conversion is still total so no magnitude
    // can wrap the direction.
    let a = i32::try_from(amount).unwrap_or(i32::MAX);
    match direction {
        ScrollDirection::Down => (a, Axis::Vertical),
        ScrollDirection::Up => (-a, Axis::Vertical),
        ScrollDirection::Right => (a, Axis::Horizontal),
        ScrollDirection::Left => (-a, Axis::Horizontal),
    }
}

/// The geometry a point action is posted through.
fn input_geometry(geo: Option<&SurfaceGeometry>) -> Result<SurfaceGeometry, anyhow::Error> {
    geo.copied()
        .ok_or_else(|| anyhow!("raw input needs surface geometry for this action"))
}

fn pixel_point(point: (f64, f64), geometry: &SurfaceGeometry) -> Result<(i32, i32), anyhow::Error> {
    let (x, y) = core::normalized_to_surface(point.0, point.1, geometry)?;
    Ok((x.round() as i32, y.round() as i32))
}

// Owned because it is handed to `map_err` at most call sites: borrowing would push a closure into
// each of them.
#[expect(clippy::needless_pass_by_value)]
fn input_err(e: enigo::InputError) -> anyhow::Error {
    anyhow!("input synthesis failed: {e}")
}

fn key_chord(session: &mut InputSession, chord: &str) -> Result<Impact, anyhow::Error> {
    let (mods, key) = core::parse_key_chord(chord)?;
    let key = enigo_key(&key).map_err(anyhow::Error::msg)?;
    // Nothing of the chord is in the system before the modifiers are down, so a failed modifier
    // press is only a half-pressed chord: no key of it has been delivered.
    if let Err((failed, e)) = press_modifiers(session, &mods) {
        return Err(press_failed(
            session,
            &mods[..=failed],
            "the chord did not go through — a modifier press failed",
            &e,
        ));
    }
    // XTEST writes the key press before the release can fail, so a press that errors may already
    // have fired the chord: a press failure is repaired by releasing the key again.
    if let Err(e) = session.enigo.key(key, Direction::Press) {
        let released = session.enigo.key(key, Direction::Release).is_ok();
        let key_state = if released {
            "the chord may already have fired, and the key was released again"
        } else {
            "the key may still be held down"
        };
        return Ok(Impact::Unconfirmed(with_held(
            format!("the chord's key press errored ({e}) — {key_state}"),
            release_note(session, &mods),
        )));
    }
    if let Err(e) = session.enigo.key(key, Direction::Release) {
        return Ok(Impact::Unconfirmed(with_held(
            format!(
                "the chord's key went down but its release failed ({e}) — the key may still be \
                 held down"
            ),
            release_note(session, &mods),
        )));
    }
    Ok(done_after_release(session, &mods))
}

fn key_hold(session: &mut InputSession, key: Key, seconds: f64) -> Impact {
    if let Err(e) = session.enigo.key(key, Direction::Press) {
        // A press that errored may still have reached the server: release again and say so.
        let state = if session.enigo.key(key, Direction::Release).is_ok() {
            "the key may have gone down and was released again"
        } else {
            "the key may still be held down"
        };
        return Impact::Unconfirmed(format!("the key press errored ({e}) — {state}"));
    }
    std::thread::sleep(Duration::from_secs_f64(seconds));
    if let Err(e) = session.enigo.key(key, Direction::Release) {
        return Impact::Unconfirmed(format!(
            "the key was held for {seconds}s but its release failed ({e}) — the key may still be \
             held down"
        ));
    }
    Impact::Done
}

/// What a drag that stopped after the button went down leaves behind.
fn drag_incomplete(fx: i32, fy: i32, released: bool) -> Impact {
    let at = format!("the button went down at ({fx}, {fy})");
    Impact::Unconfirmed(if released {
        format!(
            "the drag started ({at}) but the gesture did not complete; the button was released \
             again"
        )
    } else {
        format!(
            "the drag started ({at}) but the gesture did not complete and the button may still be \
             held down"
        )
    })
}

/// Let a button go again after a press that errored — the press may have been written before the
/// call failed — and say how that ended.
fn release_after_failed_press(session: &mut InputSession, button: Button) -> &'static str {
    if session.release_button(button).is_ok() {
        "was released again"
    } else {
        "may still be held down"
    }
}

/// A coordinate click: the pointer moves first, then the modifiers, then each press/release pair
/// (twice for a double click). The answer states the point was not checked, and every step after
/// the move is answered for: a failure names what may have landed or may still be held.
fn click(
    session: &mut InputSession,
    x: i32,
    y: i32,
    button: Button,
    double: bool,
    modifiers: &[Modifier],
) -> Result<Impact, anyhow::Error> {
    session
        .enigo
        .move_mouse(x, y, Coordinate::Abs)
        .map_err(input_err)?;
    if let Err((failed, e)) = press_modifiers(session, modifiers) {
        return Err(press_failed(
            session,
            &modifiers[..=failed],
            "the click did not go through — a modifier press failed",
            &e,
        ));
    }
    for press in 0..(if double { 2 } else { 1 }) {
        if let Err(e) = session.press_button(button) {
            let state = release_after_failed_press(session, button);
            let detail = if press == 0 {
                format!(
                    "the button press errored ({e}) — the target may have seen a click at ({x}, \
                     {y}), and the button {state}"
                )
            } else {
                format!(
                    "the first of the two clicks was delivered and the second's button press \
                     errored ({e}) — the button {state}"
                )
            };
            return Ok(Impact::Unconfirmed(with_held(
                detail,
                release_note(session, modifiers),
            )));
        }
        if let Err(e) = session.release_button(button) {
            let detail = format!(
                "the button was pressed but its release failed ({e}) — it may still be held down"
            );
            return Ok(Impact::Unconfirmed(with_held(
                detail,
                release_note(session, modifiers),
            )));
        }
    }
    Ok(done_after_release(session, modifiers))
}

/// Type `text` one character at a time.
fn type_text(session: &mut InputSession, text: &str) -> Impact {
    let total = text.chars().count();
    for (typed, ch) in text.chars().enumerate() {
        let key = Key::Unicode(ch);
        if let Err(e) = session.enigo.key(key, Direction::Press) {
            let state = if session.enigo.key(key, Direction::Release).is_ok() {
                "that character may already have been typed, and its key was released again"
            } else {
                "that character may already have been typed and its key may still be held down"
            };
            return Impact::Unconfirmed(format!(
                "{typed} of {total} characters were typed before the next one's key press errored \
                 ({e}) — {state}"
            ));
        }
        if let Err(e) = session.enigo.key(key, Direction::Release) {
            return Impact::Unconfirmed(format!(
                "{} of {total} characters were typed, but the last one's key release failed ({e}) \
                 — its key may still be held down",
                typed + 1
            ));
        }
    }
    Impact::Done
}

fn scroll(session: &mut InputSession, length: i32, axis: Axis) -> Impact {
    let button = match (length.is_positive(), axis) {
        (true, Axis::Vertical) => Button::ScrollDown,
        (false, Axis::Vertical) => Button::ScrollUp,
        (true, Axis::Horizontal) => Button::ScrollRight,
        (false, Axis::Horizontal) => Button::ScrollLeft,
    };
    let ticks = length.abs();
    for tick in 0..ticks {
        if let Err(e) = session.press_button(button) {
            let state = release_after_failed_press(session, button);
            return Impact::Unconfirmed(format!(
                "{tick} of {ticks} scroll ticks were sent before the next one's press errored \
                 ({e}) — its wheel button {state}"
            ));
        }
        if let Err(e) = session.release_button(button) {
            return Impact::Unconfirmed(format!(
                "{} of {ticks} scroll ticks were sent, but the last one's release failed ({e}) — \
                 its wheel button may still be held down",
                tick + 1
            ));
        }
    }
    Impact::Done
}

/// Deliver one input, and answer with what it left behind together with the placement the delivery
/// made: the point posted and the geometry that mapped it come from one read.
#[expect(clippy::too_many_lines)] // one arm per input gesture reads as one table
fn raw_input_blocking(
    input: RawInput,
    geo: Option<&SurfaceGeometry>,
) -> Result<core::Actuation, anyhow::Error> {
    let mut session = InputSession::new()?;
    match input {
        RawInput::Click {
            point,
            button,
            double,
            modifiers,
        } => {
            let geometry = input_geometry(geo)?;
            let (x, y) = pixel_point(point, &geometry)?;
            let impact = click(&mut session, x, y, enigo_button(button), double, &modifiers)?;
            Ok(core::Actuation::at(
                impact,
                core::Placement {
                    geometry,
                    from: core::surface_local((f64::from(x), f64::from(y)), &geometry),
                    to: None,
                },
            ))
        }
        RawInput::TypeText { text } => Ok(core::Actuation::of(type_text(&mut session, &text))),
        RawInput::KeyChord { chord } => key_chord(&mut session, &chord).map(core::Actuation::of),
        RawInput::KeyHold { key, seconds } => {
            let key = enigo_key(&key).map_err(anyhow::Error::msg)?;
            Ok(core::Actuation::of(key_hold(&mut session, key, seconds)))
        }
        RawInput::MouseMove { point } => {
            let geometry = input_geometry(geo)?;
            let (x, y) = pixel_point(point, &geometry)?;
            session
                .enigo
                .move_mouse(x, y, Coordinate::Abs)
                .map_err(input_err)?;
            Ok(core::Actuation::placed(
                Impact::Done,
                Some(core::Placement {
                    geometry,
                    from: core::surface_local((f64::from(x), f64::from(y)), &geometry),
                    to: None,
                }),
            ))
        }
        RawInput::Scroll {
            point,
            direction,
            amount,
        } => {
            let placed = match point {
                Some((nx, ny)) => {
                    let geometry = input_geometry(geo)?;
                    let (x, y) = pixel_point((nx, ny), &geometry)?;
                    session
                        .enigo
                        .move_mouse(x, y, Coordinate::Abs)
                        .map_err(input_err)?;
                    Some(core::Placement {
                        geometry,
                        from: core::surface_local((f64::from(x), f64::from(y)), &geometry),
                        to: None,
                    })
                }
                None => None,
            };
            let (length, axis) = scroll_params(direction, amount);
            let impact = scroll(&mut session, length, axis);
            Ok(core::Actuation::placed(impact, placed))
        }
        RawInput::Drag { from, to } => {
            let geometry = input_geometry(geo)?;
            let (fx, fy) = pixel_point(from, &geometry)?;
            let (tx, ty) = pixel_point(to, &geometry)?;
            let start = core::surface_local((f64::from(fx), f64::from(fy)), &geometry);
            let end = core::surface_local((f64::from(tx), f64::from(ty)), &geometry);
            let placement = core::Placement {
                geometry,
                from: start,
                to: Some(end),
            };
            let placed = |impact: Impact| core::Actuation::at(impact, placement);
            // The button goes down where the gesture starts: pressing at the pointer's previous
            // position would grab whatever window that was.
            session
                .enigo
                .move_mouse(fx, fy, Coordinate::Abs)
                .map_err(input_err)?;
            // As in a click, the press may have reached the server before the call failed: the
            // button can be down and the target may have seen a click.
            if let Err(e) = session.press_button(Button::Left) {
                let state = release_after_failed_press(&mut session, Button::Left);
                return Ok(placed(Impact::Unconfirmed(format!(
                    "the drag's button press errored ({e}) at ({fx}, {fy}) — the button {state}, \
                     so the target may have taken it as a click"
                ))));
            }
            // Past the button-down the drag is under way: a failure must let the button go again
            // rather than leave the machine mid-gesture.
            for i in 1..=INTERP_STEPS {
                let t = i as f64 / INTERP_STEPS as f64;
                let x = (fx as f64 + (tx - fx) as f64 * t).round() as i32;
                let y = (fy as f64 + (ty - fy) as f64 * t).round() as i32;
                if session.enigo.move_mouse(x, y, Coordinate::Abs).is_err() {
                    let released = session.release_button(Button::Left).is_ok();
                    return Ok(placed(drag_incomplete(fx, fy, released)));
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            if let Err(e) = session.release_button(Button::Left) {
                // Every step ran and the pointer reached `to`: only the release failed, which is
                // what must not read as an unfinished gesture.
                return Ok(placed(Impact::Unconfirmed(format!(
                    "the drag ran to its end but the button's release failed ({e}) — the button \
                     may still be held down"
                ))));
            }
            Ok(placed(Impact::Done))
        }
    }
}

fn x11_monitor_rects(conn: &RustConnection, root: xproto::Window) -> Vec<(i32, i32, i32, i32)> {
    let resources = randr::get_screen_resources_current(conn, root)
        .ok()
        .and_then(|c| c.reply().ok())
        .map(|r| (r.crtcs, r.config_timestamp))
        .or_else(|| {
            randr::get_screen_resources(conn, root)
                .ok()
                .and_then(|c| c.reply().ok())
                .map(|r| (r.crtcs, r.config_timestamp))
        });
    if let Some((crtcs, stamp)) = resources {
        let mut rects = Vec::with_capacity(crtcs.len());
        for crtc in crtcs {
            let Some(info) = randr::get_crtc_info(conn, crtc, stamp)
                .ok()
                .and_then(|c| c.reply().ok())
            else {
                continue;
            };
            if info.mode == 0 || info.width == 0 || info.height == 0 {
                continue;
            }
            rects.push((
                i32::from(info.x),
                i32::from(info.y),
                i32::from(info.width),
                i32::from(info.height),
            ));
        }
        if !rects.is_empty() {
            return rects;
        }
    }
    xproto::get_geometry(conn, root)
        .ok()
        .and_then(|c| c.reply().ok())
        .map(|g| vec![(0, 0, i32::from(g.width), i32::from(g.height))])
        .unwrap_or_default()
}

fn x11_screen_geometry() -> Result<SurfaceGeometry, anyhow::Error> {
    let (conn, screen) = x11rb::connect(None)
        .map_err(|e| core::taxonomy_error(core::ERR_DEGRADED, format!("no X11 display: {e}")))?;
    let geo = surface_from_rects(&x11_monitor_rects(&conn, conn.setup().roots[screen].root));
    if geo.width <= 0.0 || geo.height <= 0.0 {
        return Err(core::taxonomy_error(
            core::ERR_DEGRADED,
            "X11 capture failed: no monitor geometry",
        ));
    }
    Ok(geo)
}

/// Full virtual-desktop still: per-CRTC `GetImage` tiles (row-tiled to the server's max request
/// size) composited over the RandR union via `core::blit_rgba`. The root pixmap's origin is the
/// union min, so screen→drawable is always `coord - union_min`; the composite and every tile are
/// charged to the call's `budget`.
fn x11_capture_screen(budget: &CaptureBudget) -> Result<(Capture, SurfaceGeometry), anyhow::Error> {
    let (conn, screen) = x11rb::connect(None)
        .map_err(|e| core::taxonomy_error(core::ERR_DEGRADED, format!("no X11 display: {e}")))?;
    let root = conn.setup().roots[screen].root;
    let lsb_first = conn.setup().image_byte_order == xproto::ImageOrder::LSB_FIRST;
    let cap_bytes = conn
        .maximum_request_bytes()
        .clamp(64 * 1024, 4 * 1024 * 1024);
    let rects = x11_monitor_rects(&conn, root);
    let geo = surface_from_rects(&rects);
    let (w, h) = (geo.width.round() as u32, geo.height.round() as u32);
    if w == 0 || h == 0 {
        return Err(core::taxonomy_error(
            core::ERR_DEGRADED,
            "X11 capture failed: empty virtual desktop",
        ));
    }
    // `GetImage` takes u16 dims and i16 offsets — the union must fit `i16::MAX`.
    if w > i16::MAX as u32 || h > i16::MAX as u32 {
        return Err(core::taxonomy_error(
            core::ERR_DEGRADED,
            "X11 capture failed: virtual desktop too large for the X11 protocol",
        ));
    }
    let (ox, oy) = (geo.x.round() as i32, geo.y.round() as i32);
    let (out_w, out_h) = (w as usize, h as usize);
    let mut composite = Capture::alloc(budget, "the virtual desktop", w, h)?;
    for &(rx, ry, rw, rh) in &rects {
        if rw <= 0 || rh <= 0 {
            continue;
        }
        let tile_w = rw as u32;
        let rows_per_tile = (cap_bytes / (tile_w as usize * 4)).max(1) as u32;
        let mut y = 0i32;
        while y < rh {
            let tile_h = rows_per_tile.min((rh - y) as u32);
            // Range-checked by the union guard above: every origin/dim passed is within `[0,
            // union]`, so the `as i16/u16/usize` casts below cannot silently wrap.
            let tile_reply = xproto::get_image(
                &conn,
                xproto::ImageFormat::Z_PIXMAP,
                root,
                (rx - ox) as i16,
                (ry - oy + y) as i16,
                tile_w as u16,
                tile_h as u16,
                u32::MAX,
            )
            .ok()
            .and_then(|c| c.reply().ok());
            let Some(reply) = tile_reply else {
                return Err(core::taxonomy_error(
                    core::ERR_DEGRADED,
                    "X11 capture failed",
                ));
            };
            let tile = core::x11_pixels_to_rgba(
                &reply.data,
                tile_w,
                tile_h,
                reply.depth,
                lsb_first,
                budget,
            )?;
            core::blit_rgba(
                &mut composite.rgba,
                out_w,
                out_h,
                &tile,
                (rx - ox) as usize,
                (ry - oy + y) as usize,
            );
            y += tile_h as i32;
        }
    }
    Ok((composite, geo))
}

// One Screenshot attempt with short timeouts; deny/timeout/missing portal degrades to
// accessibility-only — no retries, no prompt spam.

/// Last known screen pixels, stored on every successful `Screen` capture so zoom need not open a
/// second portal dialog, and so AT-SPI extents can be reconciled ([`pixel_space`]).
static SCREEN_DIMS: Mutex<Option<(u32, u32)>> = Mutex::new(None);

static PORTAL_TOKEN_SEQ: AtomicU64 = AtomicU64::new(0);

const PORTAL_BUS: &str = "org.freedesktop.portal.Desktop";
const PORTAL_PATH: &str = "/org/freedesktop/portal/desktop";
const PORTAL_IFACE: &str = "org.freedesktop.portal.Screenshot";

const REQUEST_IFACE: &str = "org.freedesktop.portal.Request";

/// Ceiling on the encoded file the Screenshot portal hands over.
const PORTAL_FILE_MAX_BYTES: u64 = 128 * 1024 * 1024;

/// The session bus has a portal owner. Never pops a dialog — safe as a probe.
async fn portal_available() -> bool {
    tokio::time::timeout(Duration::from_secs(3), async {
        let conn = zbus::Connection::session().await.ok()?;
        let proxy = zbus::Proxy::new(
            &conn,
            "org.freedesktop.DBus",
            "/org/freedesktop/DBus",
            "org.freedesktop.DBus",
        )
        .await
        .ok()?;
        let owned: bool = proxy.call("NameHasOwner", &PORTAL_BUS).await.ok()?;
        Some(owned)
    })
    .await
    .ok()
    .flatten()
    .unwrap_or(false)
}

/// Single Screenshot-portal attempt: subscribe for the `Response` signal first (a fast compositor
/// can't beat the subscription), then call and wait. The request path is predicted from the token
/// and bus name before the call, so a timed-out `Screenshot` still has a path to close
/// ([`PortalRequest`] closes it however the attempt ends).
async fn portal_screenshot(budget: &CaptureBudget) -> Result<Capture, anyhow::Error> {
    let conn = zbus::Connection::session().await.map_err(|e| {
        core::taxonomy_error(
            core::ERR_DEGRADED,
            format!(
                "Screenshot portal missing (no session bus: {e}) — no manual setup needed; \
                 accessibility observe/act remain available"
            ),
        )
    })?;
    let token = format!(
        "mahbot_{}_{}",
        std::process::id(),
        PORTAL_TOKEN_SEQ.fetch_add(1, Ordering::Relaxed)
    );
    let mut request = PortalRequest::new(&conn, &token);
    let outcome = screenshot_request(&conn, &token, &mut request, budget).await;
    request.close().await;
    outcome
}

/// One `Screenshot` request, closed however the call ends: explicitly on every path the call
/// returns on, and from its own drop on the ones it cannot.
struct PortalRequest {
    conn: zbus::Connection,
    path: Option<zbus::zvariant::OwnedObjectPath>,
}

impl PortalRequest {
    /// The request about to open at the portal's path; `None` when only a reply can name it.
    fn new(conn: &zbus::Connection, token: &str) -> Self {
        Self {
            conn: conn.clone(),
            path: request_path(conn, token),
        }
    }

    fn adopt(&mut self, path: zbus::zvariant::OwnedObjectPath) {
        self.path = Some(path);
    }

    async fn close(mut self) {
        if let Some(path) = self.path.take() {
            close_request(&self.conn, &path).await;
        }
    }
}

impl Drop for PortalRequest {
    fn drop(&mut self) {
        let Some(path) = self.path.take() else {
            return;
        };
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let conn = self.conn.clone();
        handle.spawn(async move { close_request(&conn, &path).await });
    }
}

/// Where the portal publishes this request's `Response` — the one handle there before the reply.
fn request_path(conn: &zbus::Connection, token: &str) -> Option<zbus::zvariant::OwnedObjectPath> {
    let sender = conn
        .unique_name()?
        .as_str()
        .trim_start_matches(':')
        .replace('.', "_");
    format!("{PORTAL_PATH}/request/{sender}/{token}")
        .try_into()
        .ok()
}

/// Close the request, best-effort and bounded: the call's own answer is decided by the time this
/// runs, and a portal that ignores `Close` must not hold it.
async fn close_request(conn: &zbus::Connection, path: &zbus::zvariant::ObjectPath<'_>) {
    let _ = tokio::time::timeout(Duration::from_secs(3), async {
        let proxy = zbus::Proxy::new(conn, PORTAL_BUS, path, REQUEST_IFACE)
            .await
            .ok()?;
        proxy.call::<_, _, ()>("Close", &()).await.ok()
    })
    .await;
}

async fn screenshot_request(
    conn: &zbus::Connection,
    token: &str,
    request: &mut PortalRequest,
    budget: &CaptureBudget,
) -> Result<Capture, anyhow::Error> {
    let rule = zbus::MatchRule::builder()
        .msg_type(zbus::message::Type::Signal)
        .interface(REQUEST_IFACE)?
        .member("Response")?
        .build();
    let mut stream = zbus::MessageStream::for_match_rule(rule, conn, None)
        .await
        .map_err(|e| {
            core::taxonomy_error(core::ERR_DEGRADED, format!("portal subscribe failed: {e}"))
        })?;
    let mut options = HashMap::new();
    options.insert("handle_token", zbus::zvariant::Value::from(token));
    options.insert("modal", zbus::zvariant::Value::from(false));
    options.insert("interactive", zbus::zvariant::Value::from(false));
    let proxy = zbus::Proxy::new(conn, PORTAL_BUS, PORTAL_PATH, PORTAL_IFACE)
        .await
        .map_err(|e| {
            core::taxonomy_error(
                core::ERR_DEGRADED,
                format!("Screenshot portal unavailable ({e}); accessibility observe/act remain available"),
            )
        })?;
    let (req_path,): (zbus::zvariant::OwnedObjectPath,) = tokio::time::timeout(
        Duration::from_secs(10),
        proxy.call("Screenshot", &("", options)),
    )
    .await
    .map_err(|_| {
        core::taxonomy_error(
            core::ERR_DEGRADED,
            "Screenshot portal call timed out; accessibility observe/act remain available",
        )
    })?
    .map_err(|e| {
        core::taxonomy_error(
            core::ERR_DEGRADED,
            format!(
                "Screenshot portal call failed ({e}); accessibility observe/act remain available"
            ),
        )
    })?;
    let expected_path = req_path.as_str().to_owned();
    request.adopt(req_path);
    let wait = async {
        while let Some(msg) = stream.next().await {
            let msg = msg.map_err(|e| {
                core::taxonomy_error(
                    core::ERR_DEGRADED,
                    format!("portal response stream failed: {e}"),
                )
            })?;
            if msg
                .header()
                .path()
                .is_none_or(|p| p.as_str() != expected_path.as_str())
            {
                continue;
            }
            let (code, results): (u32, HashMap<String, zbus::zvariant::OwnedValue>) =
                msg.body().deserialize().map_err(|e| {
                    core::taxonomy_error(
                        core::ERR_DEGRADED,
                        format!("portal response decode failed: {e}"),
                    )
                })?;
            return portal_response(code, results, budget).await;
        }
        Err(core::taxonomy_error(
            core::ERR_DEGRADED,
            "portal closed the Screenshot response stream; accessibility observe/act remain available",
        ))
    };
    tokio::time::timeout(Duration::from_secs(15), wait)
        .await
        .map_err(|_| {
            core::taxonomy_error(
                core::ERR_DEGRADED,
                "Screenshot response timed out; accessibility observe/act remain available",
            )
        })?
}

/// The portal's image file, read through a bounded reader of at most [`PORTAL_FILE_MAX_BYTES`].
async fn read_portal_file(path: &std::path::Path) -> Result<Vec<u8>, anyhow::Error> {
    let unreadable = |e: std::io::Error| {
        core::taxonomy_error(
            core::ERR_DEGRADED,
            format!("portal screenshot unreadable: {e}"),
        )
    };
    let file = tokio::fs::File::open(path).await.map_err(unreadable)?;
    let mut bytes = Vec::new();
    file.take(PORTAL_FILE_MAX_BYTES + 1)
        .read_to_end(&mut bytes)
        .await
        .map_err(unreadable)?;
    if bytes.len() as u64 > PORTAL_FILE_MAX_BYTES {
        return Err(core::taxonomy_error(
            core::ERR_DEGRADED,
            format!(
                "portal screenshot is larger than the {} MiB this tool reads — not read; \
                 accessibility observe/act remain available",
                PORTAL_FILE_MAX_BYTES / (1024 * 1024),
            ),
        ));
    }
    Ok(bytes)
}

/// `Response` signal body → pixels.
async fn portal_response(
    code: u32,
    results: HashMap<String, zbus::zvariant::OwnedValue>,
    budget: &CaptureBudget,
) -> Result<Capture, anyhow::Error> {
    match code {
        0 => {
            let uri_value = results.get("uri").ok_or_else(|| {
                core::taxonomy_error(core::ERR_DEGRADED, "portal Screenshot reply had no uri")
            })?;
            let uri = String::try_from(uri_value.try_clone().map_err(|e| {
                core::taxonomy_error(core::ERR_DEGRADED, format!("portal uri unreadable: {e}"))
            })?)
            .map_err(|e| {
                core::taxonomy_error(core::ERR_DEGRADED, format!("portal uri not a string: {e}"))
            })?;
            let path = core::portal_uri_to_path(&uri)?;
            let bytes = read_portal_file(&path).await?;
            // Two ceilings on the decode: the shared raster envelope, and what is left of this
            // call's allowance (`remaining` counts RGBA pixels, four bytes each).
            let mut limits = crate::channels::contract::media_target::raster_decode_limits();
            let decode_cap = crate::channels::contract::media_target::RASTER_DECODE_MAX_ALLOC_BYTES
                .min(budget.remaining().saturating_mul(4));
            limits.max_alloc = Some(decode_cap);
            let img = with_block_in_place(move || {
                crate::channels::contract::media_target::decode_raster_image(&bytes, limits)
            })
            .map_err(|e| {
                core::taxonomy_error(
                    core::ERR_DEGRADED,
                    format!(
                        "portal screenshot undecodable: {e} (this tool decodes a portal image \
                             at most {} px on a side within {} MiB)",
                        crate::channels::contract::media_target::RASTER_DECODE_MAX_DIMENSION_PX,
                        decode_cap / (1024 * 1024),
                    ),
                )
            })?;
            let (w, h) = core::capture_size(
                "the portal screenshot",
                img.width() as usize,
                img.height() as usize,
            )?;
            // The RGBA this path keeps is a claimed buffer: charging it BEFORE the conversion is
            // made refuses an image this call cannot hold instead of converting it.
            let claim = budget.charge("the portal screenshot", w, h)?;
            Ok(Capture::adopt(claim, w, h, img.into_rgba8().into_raw()))
        }
        1 => Err(core::taxonomy_error(
            core::ERR_DEGRADED,
            "screenshot dismissed or denied in the system dialog — screenshots are an opt-in \
             elevated permission, no auto-retry; accessibility observe/act remain available",
        )),
        _ => Err(core::taxonomy_error(
            core::ERR_DEGRADED,
            format!(
                "portal Screenshot failed (response {code}); accessibility observe/act remain available"
            ),
        )),
    }
}

/// The freedesktop application directories searched for a `.desktop` entry, in precedence order:
/// `$XDG_DATA_HOME` (default `~/.local/share`), then `$XDG_DATA_DIRS` (default
/// `/usr/local/share:/usr/share`), each under `applications/`.
fn desktop_dirs() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(data_home) = std::env::var_os("XDG_DATA_HOME").filter(|value| !value.is_empty()) {
        roots.push(PathBuf::from(data_home));
    } else if let Some(home) = std::env::var_os("HOME").filter(|value| !value.is_empty()) {
        roots.push(PathBuf::from(home).join(".local").join("share"));
    }
    let data_dirs = std::env::var_os("XDG_DATA_DIRS")
        .filter(|value| !value.is_empty())
        .map_or_else(
            || "/usr/local/share:/usr/share".to_string(),
            |value| value.to_string_lossy().into_owned(),
        );
    for root in data_dirs.split(':').filter(|dir| !dir.is_empty()) {
        roots.push(PathBuf::from(root));
    }
    let mut dirs = Vec::new();
    for root in roots {
        let path = root.join("applications");
        if !dirs.contains(&path) {
            dirs.push(path);
        }
    }
    dirs
}

fn collect_desktop_files(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > 3 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_desktop_files(&path, depth + 1, out);
        } else if path
            .extension()
            .is_some_and(|ext| ext == std::ffi::OsStr::new("desktop"))
        {
            out.push(path);
        }
    }
}

/// The `.desktop` files of every application directory in precedence order: a file in an earlier
/// directory shadows a later one with the same desktop-file id.
fn desktop_entries() -> Vec<PathBuf> {
    let mut seen = HashSet::new();
    let mut entries = Vec::new();
    for dir in desktop_dirs() {
        let mut in_dir = Vec::new();
        collect_desktop_files(&dir, 0, &mut in_dir);
        in_dir.sort();
        for path in in_dir {
            let id = path.strip_prefix(&dir).map_or_else(
                |_| path.to_string_lossy().into_owned(),
                |relative| {
                    relative
                        .components()
                        .map(|part| part.as_os_str().to_string_lossy())
                        .collect::<Vec<_>>()
                        .join("-")
                },
            );
            if seen.insert(id) {
                entries.push(path);
            }
        }
    }
    entries
}

/// One `.desktop` entry's display name, raw `Exec=` line and visibility flags.
struct DesktopEntry {
    name: String,
    exec: Option<String>,
    hidden: bool,
    no_display: bool,
}

fn read_desktop_entry(path: &Path) -> Option<DesktopEntry> {
    let text = std::fs::read_to_string(path).ok()?;
    let mut name = None;
    let mut exec = None;
    let mut hidden = false;
    let mut no_display = false;
    let mut in_desktop_entry = false;
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            in_desktop_entry = line == "[Desktop Entry]";
            continue;
        }
        if !in_desktop_entry {
            continue;
        }
        if let Some(value) = line.strip_prefix("Name=")
            && name.is_none()
        {
            let value = value.trim();
            if !value.is_empty() {
                name = Some(value.to_string());
            }
        } else if let Some(value) = line.strip_prefix("Exec=")
            && exec.is_none()
        {
            let value = value.trim();
            if !value.is_empty() {
                exec = Some(value.to_string());
            }
        } else if line == "Hidden=true" {
            hidden = true;
        } else if line == "NoDisplay=true" {
            no_display = true;
        }
    }
    Some(DesktopEntry {
        name: name?,
        exec,
        hidden,
        no_display,
    })
}

/// Strip freedesktop field codes (`%f`, `%u`, `%U`, `%i`, `%c`, `%k`, …) from one Exec argument.
fn strip_desktop_field_codes(token: &str) -> String {
    let mut out = String::with_capacity(token.len());
    let mut chars = token.chars();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('%') | None => out.push('%'),
            Some(_) => {}
        }
    }
    out
}

/// Split a desktop `Exec=` line into program and arguments, respecting quotes and backslashes.
fn parse_desktop_exec(exec: &str) -> Option<(String, Vec<String>)> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    let mut started = false;
    let mut chars = exec.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => {
                if let Some(next) = chars.next() {
                    current.push(next);
                    started = true;
                }
            }
            '"' | '\'' => {
                if quote == Some(c) {
                    quote = None;
                } else if quote.is_none() {
                    quote = Some(c);
                } else {
                    current.push(c);
                }
                started = true;
            }
            c if c.is_whitespace() && quote.is_none() => {
                if started {
                    tokens.push(std::mem::take(&mut current));
                    started = false;
                }
            }
            c => {
                current.push(c);
                started = true;
            }
        }
    }
    if started {
        tokens.push(current);
    }
    let mut cleaned = Vec::new();
    for token in tokens {
        let token = strip_desktop_field_codes(&token);
        if !token.is_empty() {
            cleaned.push(token);
        }
    }
    let mut iter = cleaned.into_iter();
    let program = iter.next()?;
    Some((program, iter.collect()))
}

fn x11_failure(context: &str, err: impl std::fmt::Display) -> anyhow::Error {
    core::taxonomy_error(core::ERR_DEGRADED, format!("{context}: {err}"))
}

fn x11_atom(conn: &RustConnection, name: &[u8]) -> Result<xproto::Atom, anyhow::Error> {
    let cookie =
        xproto::intern_atom(conn, false, name).map_err(|e| x11_failure("intern an X11 atom", e))?;
    let reply = cookie
        .reply()
        .map_err(|e| x11_failure("intern an X11 atom", e))?;
    Ok(reply.atom)
}

fn x11_get_property(
    conn: &RustConnection,
    window: xproto::Window,
    property: xproto::Atom,
    type_: xproto::Atom,
) -> Option<xproto::GetPropertyReply> {
    xproto::get_property(conn, false, window, property, type_, 0, 4096)
        .ok()
        .and_then(|cookie| cookie.reply().ok())
}

struct EwmhAtoms {
    net_client_list: xproto::Atom,
    net_client_list_stacking: xproto::Atom,
    net_wm_pid: xproto::Atom,
    net_wm_name: xproto::Atom,
    net_wm_state: xproto::Atom,
    net_wm_state_maximized_vert: xproto::Atom,
    net_wm_state_maximized_horz: xproto::Atom,
    net_moveresize_window: xproto::Atom,
    net_close_window: xproto::Atom,
    net_active_window: xproto::Atom,
    wm_change_state: xproto::Atom,
}

impl EwmhAtoms {
    fn intern(conn: &RustConnection) -> Result<Self, anyhow::Error> {
        Ok(Self {
            net_client_list: x11_atom(conn, b"_NET_CLIENT_LIST")?,
            net_client_list_stacking: x11_atom(conn, b"_NET_CLIENT_LIST_STACKING")?,
            net_wm_pid: x11_atom(conn, b"_NET_WM_PID")?,
            net_wm_name: x11_atom(conn, b"_NET_WM_NAME")?,
            net_wm_state: x11_atom(conn, b"_NET_WM_STATE")?,
            net_wm_state_maximized_vert: x11_atom(conn, b"_NET_WM_STATE_MAXIMIZED_VERT")?,
            net_wm_state_maximized_horz: x11_atom(conn, b"_NET_WM_STATE_MAXIMIZED_HORZ")?,
            net_moveresize_window: x11_atom(conn, b"_NET_MOVERESIZE_WINDOW")?,
            net_close_window: x11_atom(conn, b"_NET_CLOSE_WINDOW")?,
            net_active_window: x11_atom(conn, b"_NET_ACTIVE_WINDOW")?,
            wm_change_state: x11_atom(conn, b"WM_CHANGE_STATE")?,
        })
    }
}

fn x11_top_level_windows(
    conn: &RustConnection,
    root: xproto::Window,
    atoms: &EwmhAtoms,
) -> Vec<xproto::Window> {
    let mut windows = Vec::new();
    for list_atom in [atoms.net_client_list, atoms.net_client_list_stacking] {
        if let Some(reply) =
            x11_get_property(conn, root, list_atom, u32::from(xproto::AtomEnum::WINDOW))
            && let Some(values) = reply.value32()
        {
            windows.extend(values);
        }
        if !windows.is_empty() {
            return windows;
        }
    }
    if let Ok(cookie) = xproto::query_tree(conn, root)
        && let Ok(reply) = cookie.reply()
    {
        windows.extend(reply.children);
    }
    windows
}

fn x11_window_title(
    conn: &RustConnection,
    window: xproto::Window,
    net_wm_name: xproto::Atom,
) -> String {
    for property in [net_wm_name, u32::from(xproto::AtomEnum::WM_NAME)] {
        if let Some(reply) =
            x11_get_property(conn, window, property, u32::from(xproto::AtomEnum::ANY))
        {
            let text = String::from_utf8_lossy(&reply.value)
                .trim_end_matches('\0')
                .to_string();
            if !text.is_empty() {
                return text;
            }
        }
    }
    String::new()
}

fn x11_window_pid(
    conn: &RustConnection,
    window: xproto::Window,
    net_wm_pid: xproto::Atom,
) -> Option<u32> {
    let reply = x11_get_property(
        conn,
        window,
        net_wm_pid,
        u32::from(xproto::AtomEnum::CARDINAL),
    )?;
    reply.value32()?.next()
}

fn x11_window_geometry(
    conn: &RustConnection,
    window: xproto::Window,
    root: xproto::Window,
) -> Option<SurfaceGeometry> {
    let geometry = xproto::get_geometry(conn, window).ok()?.reply().ok()?;
    let translated = xproto::translate_coordinates(conn, window, root, 0, 0)
        .ok()?
        .reply()
        .ok()?;
    if !translated.same_screen {
        return None;
    }
    Some(SurfaceGeometry {
        x: f64::from(translated.dst_x),
        y: f64::from(translated.dst_y),
        width: f64::from(geometry.width),
        height: f64::from(geometry.height),
    })
}

struct X11Window {
    window: xproto::Window,
    pid: Option<u32>,
    title: String,
    geometry: Option<SurfaceGeometry>,
}

fn x11_window_info(
    conn: &RustConnection,
    root: xproto::Window,
    window: xproto::Window,
    atoms: &EwmhAtoms,
) -> Option<X11Window> {
    let title = x11_window_title(conn, window, atoms.net_wm_name);
    let pid = x11_window_pid(conn, window, atoms.net_wm_pid);
    let geometry = x11_window_geometry(conn, window, root);
    if title.is_empty() && pid.is_none() && geometry.is_none() {
        return None;
    }
    Some(X11Window {
        window,
        pid,
        title,
        geometry,
    })
}

fn geometry_close(a: &SurfaceGeometry, b: &SurfaceGeometry) -> bool {
    const TOLERANCE: f64 = 48.0;
    (a.x - b.x).abs() <= TOLERANCE
        && (a.y - b.y).abs() <= TOLERANCE
        && (a.width - b.width).abs() <= TOLERANCE
        && (a.height - b.height).abs() <= TOLERANCE
}

fn choose_x11_window(
    candidates: &[X11Window],
    app_pid: Option<u32>,
    title: Option<&str>,
    surface: &SurfaceGeometry,
) -> Option<xproto::Window> {
    let wanted_title = title.map(str::trim).filter(|title| !title.is_empty());
    let mut best: Option<(u8, xproto::Window)> = None;
    for candidate in candidates {
        let pid_match = app_pid.is_some() && candidate.pid == app_pid;
        let title_match =
            wanted_title.is_some_and(|wanted| candidate.title.trim().eq_ignore_ascii_case(wanted));
        let geometry_match = candidate
            .geometry
            .as_ref()
            .is_some_and(|geometry| geometry_close(geometry, surface));
        if !pid_match && !title_match && !geometry_match {
            continue;
        }
        let score = u8::from(pid_match) * 4 + u8::from(title_match) * 2 + u8::from(geometry_match);
        if best.is_none_or(|(best_score, _)| score > best_score) {
            best = Some((score, candidate.window));
        }
    }
    best.map(|(_, window)| window)
}

fn send_x11_client_message(
    conn: &RustConnection,
    root: xproto::Window,
    window: xproto::Window,
    message_type: xproto::Atom,
    data: [u32; 5],
) -> Result<(), anyhow::Error> {
    let event = xproto::ClientMessageEvent::new(32, window, message_type, data);
    xproto::send_event(
        conn,
        false,
        root,
        xproto::EventMask::SUBSTRUCTURE_REDIRECT | xproto::EventMask::SUBSTRUCTURE_NOTIFY,
        event,
    )
    .map_err(|e| x11_failure("send an X11 window message", e))?;
    Ok(())
}

#[expect(clippy::too_many_lines)] // one EWMH message per operation reads as one table
fn x11_window_manage(
    app_pid: Option<u32>,
    title: Option<&str>,
    surface: &SurfaceGeometry,
    op: &WindowOp,
    target: &TargetSpec,
) -> Result<Impact, anyhow::Error> {
    let (conn, screen) = x11rb::connect(None)
        .map_err(|e| core::taxonomy_error(core::ERR_DEGRADED, format!("no X11 display: {e}")))?;
    let root = conn.setup().roots[screen].root;
    let atoms = EwmhAtoms::intern(&conn)?;
    let candidates: Vec<X11Window> = x11_top_level_windows(&conn, root, &atoms)
        .into_iter()
        .filter_map(|window| x11_window_info(&conn, root, window, &atoms))
        .collect();
    let Some(window) = choose_x11_window(&candidates, app_pid, title, surface) else {
        let seen = candidates
            .iter()
            .map(|candidate| candidate.title.trim())
            .filter(|title| !title.is_empty())
            .take(8)
            .collect::<Vec<_>>()
            .join(", ");
        return Err(core::taxonomy_error(
            core::ERR_NOT_MATCHED,
            format!(
                "no X11 window matched {} — X11 top-level windows: {}",
                target.describe(),
                if seen.is_empty() {
                    "none".to_string()
                } else {
                    seen
                }
            ),
        ));
    };
    match op {
        WindowOp::Minimize => {
            // ICCCM WM_CHANGE_STATE: IconicState is 3.
            send_x11_client_message(&conn, root, window, atoms.wm_change_state, [3, 0, 0, 0, 0])?;
        }
        WindowOp::Maximize => {
            // EWMH _NET_WM_STATE: 1 = _NET_WM_STATE_ADD, source 1 = normal application.
            send_x11_client_message(
                &conn,
                root,
                window,
                atoms.net_wm_state,
                [
                    1,
                    atoms.net_wm_state_maximized_vert,
                    atoms.net_wm_state_maximized_horz,
                    1,
                    0,
                ],
            )?;
        }
        WindowOp::Restore => {
            // Remove both maximized states, then ask the WM to de-iconify and focus the window.
            send_x11_client_message(
                &conn,
                root,
                window,
                atoms.net_wm_state,
                [
                    0,
                    atoms.net_wm_state_maximized_vert,
                    atoms.net_wm_state_maximized_horz,
                    1,
                    0,
                ],
            )?;
            xproto::map_window(&conn, window)
                .map_err(|e| x11_failure("un-minimize the window", e))?;
            send_x11_client_message(
                &conn,
                root,
                window,
                atoms.net_active_window,
                [1, 0, 0, 0, 0],
            )?;
        }
        WindowOp::Move {
            x,
            y,
            width,
            height,
        } => {
            let (x, y) = (*x, *y);
            if !x.is_finite() || !y.is_finite() {
                return Err(core::taxonomy_error(
                    core::ERR_DEGRADED,
                    format!("window move position ({x}, {y}) is not a finite point"),
                ));
            }
            // EWMH _NET_MOVERESIZE_WINDOW: gravity in the low byte (StaticGravity = 10), flags in
            // bits 8-11 saying which of x, y, width and height are present.
            let mut flags = 0x0300_u32;
            let (mut w, mut h) = (0_u32, 0_u32);
            if let (Some(width), Some(height)) = (width, height) {
                if !width.is_finite() || !height.is_finite() || *width <= 0.0 || *height <= 0.0 {
                    return Err(core::taxonomy_error(
                        core::ERR_DEGRADED,
                        format!(
                            "window move size ({width}, {height}) is not a finite positive size"
                        ),
                    ));
                }
                flags |= 0x0C00;
                w = width.round() as u32;
                h = height.round() as u32;
            }
            let gravity = u32::from(xproto::Gravity::STATIC);
            let data = [
                gravity | flags,
                x.round() as i32 as u32,
                y.round() as i32 as u32,
                w,
                h,
            ];
            send_x11_client_message(&conn, root, window, atoms.net_moveresize_window, data)?;
        }
        WindowOp::Close => {
            // EWMH _NET_CLOSE_WINDOW: timestamp 0 (CurrentTime), source 1 = normal application.
            send_x11_client_message(&conn, root, window, atoms.net_close_window, [0, 1, 0, 0, 0])?;
        }
    }
    conn.flush()
        .map_err(|e| x11_failure("flush X11 window messages", e))?;
    Ok(Impact::Done)
}

struct MenuEntry {
    object_ref: ObjectRefOwned,
    role: Role,
    name: String,
}

async fn menu_entries(
    container: &ObjectRefOwned,
    conn: &zbus::Connection,
    budget: &core::Budget,
) -> Result<Vec<MenuEntry>, anyhow::Error> {
    budget.check()?;
    let accessible = container
        .as_accessible_proxy(conn)
        .await
        .map_err(|e| dbus_err(e, "open menu"))?;
    let mut children = if claims_too_many_children(&accessible).await {
        Vec::new()
    } else {
        accessible
            .get_children()
            .await
            .map_err(|e| dbus_err(e, "read menu items"))?
    };
    children.truncate(core::MAX_CHILDREN);
    let mut out = Vec::new();
    for child in children {
        budget.check()?;
        let Ok(accessible) = child.as_accessible_proxy(conn).await else {
            continue;
        };
        let role = accessible.get_role().await.unwrap_or(Role::Unknown);
        budget.check()?;
        let name = accessible.name().await.unwrap_or_default();
        out.push(MenuEntry {
            object_ref: child,
            role,
            name,
        });
    }
    ensure_link(conn)?;
    Ok(out)
}

fn menu_name_matches(available: &str, wanted: &str) -> bool {
    available.trim().to_lowercase() == wanted.trim().to_lowercase()
}

async fn find_menu_entry(
    container: &ObjectRefOwned,
    wanted: &str,
    conn: &zbus::Connection,
    budget: &core::Budget,
) -> Result<(Option<MenuEntry>, Vec<String>), anyhow::Error> {
    let mut current = container.clone();
    let mut available = Vec::new();
    for depth in 0..3 {
        let mut entries = menu_entries(&current, conn, budget).await?;
        if depth == 0 {
            available = entries
                .iter()
                .map(|entry| entry.name.trim().to_string())
                .filter(|name| !name.is_empty())
                .collect();
        }
        if let Some(pos) = entries
            .iter()
            .position(|entry| menu_name_matches(&entry.name, wanted))
        {
            return Ok((Some(entries.swap_remove(pos)), available));
        }
        // A menu item's submenu may be wrapped in a single Menu/PopupMenu child.
        let wrappers: Vec<MenuEntry> = entries
            .into_iter()
            .filter(|entry| matches!(entry.role, Role::Menu | Role::PopupMenu))
            .collect();
        let [submenu] = wrappers.as_slice() else {
            break;
        };
        current = submenu.object_ref.clone();
    }
    Ok((None, available))
}

fn menu_available(names: &[String]) -> String {
    if names.is_empty() {
        "none".to_string()
    } else {
        names
            .iter()
            .take(12)
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join(", ")
    }
}

async fn find_menu_root(
    root: &ObjectRefOwned,
    conn: &zbus::Connection,
    budget: &core::Budget,
) -> Result<Option<ObjectRefOwned>, anyhow::Error> {
    let mut fallback = None;
    let mut stack = vec![(root.clone(), 0usize)];
    let mut visited = 0usize;
    while let Some((object_ref, depth)) = stack.pop() {
        budget.check()?;
        if visited >= core::MAX_TREE_NODES {
            break;
        }
        visited += 1;
        let Ok(accessible) = object_ref.as_accessible_proxy(conn).await else {
            continue;
        };
        let role = accessible.get_role().await.unwrap_or(Role::Unknown);
        if role == Role::MenuBar {
            return Ok(Some(object_ref));
        }
        if role == Role::Menu && fallback.is_none() {
            fallback = Some(object_ref.clone());
        }
        if depth >= core::MAX_TREE_DEPTH {
            continue;
        }
        let mut truncation = Truncation::default();
        if let Some(children) = walkable_children(&accessible, &mut truncation).await {
            for child in children.into_iter().rev() {
                stack.push((child, depth + 1));
            }
        }
    }
    ensure_link(conn)?;
    Ok(fallback)
}

/// Whether a menu entry is something a submenu holds.
fn is_submenu_child(child: &MenuEntry) -> bool {
    matches!(
        child.role,
        Role::Menu | Role::PopupMenu | Role::MenuItem | Role::CheckMenuItem | Role::RadioMenuItem
    )
}

/// Whether a menu item can open a submenu: realized menu children, the EXPANDABLE state, or an
/// explicit expand action. Some toolkits realize a submenu's items only once it opens, so realized
/// children are not the only signal.
async fn menu_item_has_submenu(
    entry: &MenuEntry,
    conn: &zbus::Connection,
    budget: &core::Budget,
) -> Result<bool, anyhow::Error> {
    let children = menu_entries(&entry.object_ref, conn, budget).await?;
    if children.iter().any(is_submenu_child) {
        return Ok(true);
    }
    let Ok(accessible) = entry.object_ref.as_accessible_proxy(conn).await else {
        return Ok(false);
    };
    if accessible
        .get_state()
        .await
        .is_ok_and(|state| state.contains(AtspiState::Expandable))
    {
        return Ok(true);
    }
    let Ok(proxies) = accessible.proxies().await else {
        return Ok(false);
    };
    let Ok(action) = proxies.action().await else {
        return Ok(false);
    };
    Ok(action.get_actions().await.is_ok_and(|actions| {
        actions
            .iter()
            .any(|a| a.name.trim().eq_ignore_ascii_case("expand"))
    }))
}

/// Poll briefly for an opened submenu's items: some toolkits realize them only after the item
/// opens.
async fn wait_for_submenu_items(
    container: &ObjectRefOwned,
    conn: &zbus::Connection,
    budget: &core::Budget,
) -> Result<bool, anyhow::Error> {
    for attempt in 0..core::SUBMENU_POLL_ATTEMPTS {
        if attempt > 0 {
            tokio::time::sleep(core::SUBMENU_POLL).await;
        }
        if menu_entries(container, conn, budget)
            .await?
            .iter()
            .any(is_submenu_child)
        {
            return Ok(true);
        }
    }
    Ok(false)
}

async fn walk_menu_path(
    menu_root: &ObjectRefOwned,
    path: &[String],
    conn: &zbus::Connection,
    budget: &core::Budget,
    surface: &str,
) -> Result<Impact, anyhow::Error> {
    let mut container = menu_root.clone();
    for (step, wanted) in path.iter().enumerate() {
        let (found, available) = find_menu_entry(&container, wanted, conn, budget).await?;
        let Some(entry) = found else {
            let under = if step == 0 {
                "the menu bar".to_string()
            } else {
                format!("'{}'", path[..step].join(" > "))
            };
            return Err(core::taxonomy_error(
                core::ERR_NOT_MATCHED,
                format!(
                    "menu item '{wanted}' was not found under {under} in {surface} — available: {}",
                    menu_available(&available)
                ),
            ));
        };
        let is_final = step + 1 == path.len();
        if !is_final && !menu_item_has_submenu(&entry, conn, budget).await? {
            return Err(core::taxonomy_error(
                core::ERR_NOT_MATCHED,
                format!(
                    "menu item '{wanted}' has no submenu — the path continues past a leaf item; \
                     nothing was chosen"
                ),
            ));
        }
        {
            let accessible = entry
                .object_ref
                .as_accessible_proxy(conn)
                .await
                .map_err(|e| dbus_err(e, "open menu item"))?;
            let proxies = accessible
                .proxies()
                .await
                .map_err(|e| dbus_err(e, "enumerate menu item interfaces"))?;
            if is_final {
                return invoke_named_action(
                    &proxies,
                    PRESS_ACTIONS,
                    "menu item has no press/click/open action",
                    "perform menu action",
                )
                .await;
            }
            if let Some(impact) =
                try_invoke_named_action(&proxies, OPEN_ACTIONS, "perform menu action").await?
                && let Impact::Unconfirmed(detail) = impact
            {
                return Ok(Impact::Unconfirmed(format!(
                    "opening menu '{wanted}' was not confirmed: {detail}; the rest of the menu \
                     path was not sent"
                )));
            }
        }
        if !is_final && !wait_for_submenu_items(&entry.object_ref, conn, budget).await? {
            return Err(core::taxonomy_error(
                core::ERR_NOT_MATCHED,
                format!(
                    "opening menu item '{wanted}' revealed no submenu — the path continues past \
                     a leaf item"
                ),
            ));
        }
        container = entry.object_ref;
    }
    Ok(Impact::Done)
}

const CLIPBOARD_TIMEOUT: Duration = Duration::from_secs(3);
/// How long the pipe readers are awaited after the tool's own process ends: a tool that
/// daemonizes (xclip, wl-copy) leaves a descendant holding the inherited pipes, and the call must
/// not wait for that descendant.
const CLIPBOARD_PIPE_GRACE: Duration = Duration::from_millis(200);
const CLIPBOARD_GET_WAYLAND: &[(&str, &[&str])] = &[("wl-paste", &["--no-newline"])];
const CLIPBOARD_SET_WAYLAND: &[(&str, &[&str])] = &[("wl-copy", &[])];
const CLIPBOARD_GET_X11: &[(&str, &[&str])] = &[
    ("xclip", &["-selection", "clipboard", "-o"]),
    ("xsel", &["--clipboard", "--output"]),
];
const CLIPBOARD_SET_X11: &[(&str, &[&str])] = &[
    ("xclip", &["-selection", "clipboard", "-i"]),
    ("xsel", &["--clipboard", "--input"]),
];

struct ClipboardRun {
    status: Option<std::process::ExitStatus>,
    timed_out: bool,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

/// Read a pipe to its end. The task is aborted at the grace deadline, which drops the pipe — no
/// thread is left blocked on a descendant that inherited it.
async fn read_pipe<R: tokio::io::AsyncRead + Unpin>(pipe: Option<R>) -> Vec<u8> {
    use tokio::io::AsyncReadExt as _;

    let mut buf = Vec::new();
    if let Some(mut pipe) = pipe {
        let _ = pipe.read_to_end(&mut buf).await;
    }
    buf
}

async fn finish_pipe(mut task: tokio::task::JoinHandle<Vec<u8>>, grace: Duration) -> Vec<u8> {
    if let Ok(Ok(buf)) = tokio::time::timeout(grace, &mut task).await {
        buf
    } else {
        task.abort();
        Vec::new()
    }
}

async fn run_clipboard_tool(
    program: &str,
    args: &[&str],
    input: Option<&str>,
) -> Result<ClipboardRun, std::io::Error> {
    use tokio::io::AsyncWriteExt as _;

    let mut command = tokio::process::Command::new(program);
    command
        .args(args)
        .stdin(if input.is_some() {
            std::process::Stdio::piped()
        } else {
            std::process::Stdio::null()
        })
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    let mut child = command.spawn()?;
    let writer = input.map(|text| {
        let text = text.to_owned();
        let mut stdin = child.stdin.take();
        tokio::spawn(async move {
            if let Some(stdin) = stdin.as_mut() {
                let _ = stdin.write_all(text.as_bytes()).await;
            }
        })
    });
    let stdout_task = tokio::spawn(read_pipe(child.stdout.take()));
    let stderr_task = tokio::spawn(read_pipe(child.stderr.take()));
    let mut timed_out = false;
    let status = match tokio::time::timeout(CLIPBOARD_TIMEOUT, child.wait()).await {
        Ok(Ok(status)) => Some(status),
        Ok(Err(_)) => None,
        Err(_) => {
            timed_out = true;
            let _ = child.kill().await;
            None
        }
    };
    if let Some(mut writer) = writer
        && tokio::time::timeout(CLIPBOARD_PIPE_GRACE, &mut writer)
            .await
            .is_err()
    {
        writer.abort();
    }
    let stdout = finish_pipe(stdout_task, CLIPBOARD_PIPE_GRACE).await;
    let stderr = finish_pipe(stderr_task, CLIPBOARD_PIPE_GRACE).await;
    Ok(ClipboardRun {
        status,
        timed_out,
        stdout,
        stderr,
    })
}

fn clipboard_missing_error(tools: &[(&str, &[&str])]) -> anyhow::Error {
    let names = tools
        .iter()
        .map(|(program, _)| *program)
        .collect::<Vec<_>>()
        .join(" or ");
    core::taxonomy_error(
        core::ERR_UNSUPPORTED,
        format!(
            "the clipboard is not available — none of {names} was found on PATH; install one to \
             use the clipboard"
        ),
    )
}

/// Run the first available clipboard tool, returning its run: a tool that exits successfully, or
/// an empty selection reported as exit 1 with empty stdout.
async fn clipboard_fallback(
    tools: &[(&str, &[&str])],
    input: Option<&str>,
    verb: &str,
) -> anyhow::Result<ClipboardRun> {
    let mut last_failure = None;
    for (program, args) in tools {
        match run_clipboard_tool(program, args, input).await {
            Ok(run) => {
                if run.timed_out {
                    last_failure = Some(format!(
                        "{program} did not answer within {}s",
                        CLIPBOARD_TIMEOUT.as_secs()
                    ));
                    continue;
                }
                if run
                    .status
                    .as_ref()
                    .is_some_and(std::process::ExitStatus::success)
                {
                    return Ok(run);
                }
                let detail = String::from_utf8_lossy(&run.stderr).trim().to_string();
                let code = run.status.as_ref().and_then(std::process::ExitStatus::code);
                if input.is_none() && run.stdout.is_empty() && code == Some(1) {
                    // Both xclip and xsel report an empty/ownerless selection as exit 1.
                    let lower = detail.to_lowercase();
                    if detail.is_empty()
                        || lower.contains("not available")
                        || lower.contains("no selection")
                        || lower.contains("nothing")
                    {
                        return Ok(run);
                    }
                }
                last_failure = Some(if detail.is_empty() {
                    format!("{program} exited with status {code:?}")
                } else {
                    format!("{program}: {detail}")
                });
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => last_failure = Some(format!("{program}: {e}")),
        }
    }
    let Some(failure) = last_failure else {
        return Err(clipboard_missing_error(tools));
    };
    Err(core::taxonomy_error(
        core::ERR_DEGRADED,
        format!("could not {verb} the clipboard — {failure}"),
    ))
}

async fn clipboard_read(tools: &[(&str, &[&str])]) -> anyhow::Result<String> {
    let run = clipboard_fallback(tools, None, "read").await?;
    Ok(String::from_utf8_lossy(&run.stdout).into_owned())
}

async fn clipboard_write(tools: &[(&str, &[&str])], text: &str) -> anyhow::Result<()> {
    clipboard_fallback(tools, Some(text), "write").await?;
    Ok(())
}

#[async_trait::async_trait]
impl Backend for LinuxBackend {
    fn is_supported(&self) -> bool {
        let gui =
            std::env::var_os("DISPLAY").is_some() || std::env::var_os("WAYLAND_DISPLAY").is_some();
        let bus = std::env::var_os("DBUS_SESSION_BUS_ADDRESS").is_some()
            || std::env::var_os("XDG_RUNTIME_DIR")
                .is_some_and(|d| std::path::PathBuf::from(d).join("bus").exists());
        gui && bus
    }

    async fn desktop_unavailable(&self) -> Option<String> {
        locked_reason().await
    }

    async fn capture_available(&self) -> bool {
        if wayland() {
            portal_available().await
        } else {
            with_block_in_place(|| x11_screen_geometry().is_ok())
        }
    }

    fn capture_unavailable_error(&self) -> anyhow::Error {
        if wayland() {
            core::taxonomy_error(
                core::ERR_DEGRADED,
                "Wayland capture unavailable (Screenshot portal missing or denied) — no manual \
                 setup needed, screenshots are an opt-in elevated permission; accessibility \
                 observe/act remain available",
            )
        } else {
            core::taxonomy_error(
                core::ERR_DEGRADED,
                "X11 capture init failed — accessibility observe/act remain available",
            )
        }
    }

    /// Applications with their ids, and the one in front.
    async fn list_apps(&self) -> Result<AppListing, anyhow::Error> {
        let conn = self.conn().await?;
        let budget = core::Budget::new(
            core::LIST_BUDGET,
            "application list",
            "the running applications",
        );
        let found = enumerate_apps(&conn, &budget).await?;
        let mut frontmost = None;
        for (app_ref, app_info) in &found {
            // A spent budget ends the scan with what it already found: the rest of the applications
            // are the listing's answer, not the frontmost question's.
            if budget.check().is_err() {
                break;
            }
            // One unreadable application is not an answer either: the scan goes on.
            let slice = budget.slice(core::APP_SLICE, core::windows_label(&app_info.name));
            let Ok(handles) = app_window_handles(app_ref, &conn, &app_info.name, &slice).await
            else {
                continue;
            };
            if handles.iter().any(|w| w.active) {
                frontmost = Some(app_info.name.clone());
                break;
            }
        }
        let mut apps: Vec<AppInfo> = found.into_iter().map(|(_, info)| info).collect();
        apps.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(AppListing { apps, frontmost })
    }

    async fn list_windows(&self, app: Option<&AppInfo>) -> Result<WindowListing, anyhow::Error> {
        let conn = self.conn().await?;
        let mut listing = WindowListing::default();
        let budget = core::Budget::new(
            core::LIST_BUDGET,
            "window listing",
            app.map_or_else(
                || "the running applications".to_string(),
                |app| core::windows_label(&app.name),
            ),
        );
        for (app_ref, app_info) in enumerate_apps(&conn, &budget).await? {
            // The caller's filter comes first: an application it did not ask about is never
            // reported as "not reached" — only the ones this listing owes an answer for are.
            if let Some(filter) = app {
                let name_ok = filter.name.eq_ignore_ascii_case(&app_info.name);
                let pid_ok = filter.pid.is_some() && filter.pid == app_info.pid;
                if !name_ok && !pid_ok {
                    continue;
                }
            }
            // A listing that runs out of time keeps what it read and names the applications it did
            // not reach, instead of discarding healthy windows.
            if let Err(e) = budget.check() {
                listing.unread.push(UnreadWindows {
                    app_name: app_info.name.clone(),
                    reason: format!("{e:#}"),
                });
                continue;
            }
            // One unreadable application must not hide the others — and must not be presented as an
            // application without windows.
            let slice = budget.slice(core::APP_SLICE, core::windows_label(&app_info.name));
            match app_window_handles(&app_ref, &conn, &app_info.name, &slice).await {
                Ok(handles) => {
                    for w in handles {
                        // The active window is the one in front, so its application is the one the
                        // listing can name — AT-SPI has no application-level state to ask instead.
                        if w.active {
                            listing.frontmost = Some(app_info.name.clone());
                        }
                        listing.windows.push(WindowInfo {
                            app_pid: app_info.pid,
                            app_name: app_info.name.clone(),
                            title: w.title,
                            key: w.key,
                            surface: w.surface,
                            // A background application's focused window is not the one input
                            // reaches, so a general listing marks only the frontmost application's.
                            focused: w.focused && (app.is_some() || w.active),
                            rank: None,
                        });
                    }
                }
                Err(e) => listing.unread.push(UnreadWindows {
                    app_name: app_info.name.clone(),
                    reason: core::unread_reason(&e, &slice),
                }),
            }
        }
        Ok(listing)
    }

    async fn surface_window(&self, target: &TargetSpec) -> Result<WindowInfo, anyhow::Error> {
        let conn = self.conn().await?;
        let mut budget = core::Budget::new(core::LIST_BUDGET, "surface lookup", target.describe());
        let window = resolve_surface(&conn, target, &mut budget).await?;
        Ok(WindowInfo {
            app_pid: window.app_pid,
            app_name: window.app_name,
            title: window.title.unwrap_or_default(),
            key: window_key(&window.object_ref),
            surface: window.surface,
            focused: false,
            rank: None,
        })
    }

    async fn surface_geometry(
        &self,
        target: &TargetSpec,
    ) -> Result<SurfaceGeometry, anyhow::Error> {
        let mut budget = core::Budget::new(core::LIST_BUDGET, "surface lookup", target.describe());
        self.surface_geometry_with(target, &mut budget).await
    }

    async fn observe(&self, target: &TargetSpec) -> Result<Observation, anyhow::Error> {
        if matches!(target, TargetSpec::Screen) {
            return Err(core::screen_observe_error());
        }
        let conn = self.conn().await?;
        let mut budget = core::Budget::new(core::OBSERVE_BUDGET, "observation", target.describe());
        let window = resolve_surface(&conn, target, &mut budget).await?;
        let (root, _handles, mut truncation) =
            build_tree(&window.object_ref, &conn, &budget).await?;
        // The header shows the window's title, so it is capped like a tree name and a cut is
        // counted in the same ceiling.
        let window_title = window.title.map(|title| truncation.keep_name(&title));
        Ok(Observation {
            app_name: window.app_name,
            window_title,
            surface: window.surface,
            root,
            truncation,
        })
    }

    async fn act_on_element(
        &self,
        target: &TargetSpec,
        locator: &Locator,
        act: ElementAct,
    ) -> Result<Impact, anyhow::Error> {
        let conn = self.conn().await?;
        if matches!(target, TargetSpec::Screen) {
            return Err(core::screen_act_error());
        }
        let mut budget = core::Budget::new(core::ACT_BUDGET, "element action", target.describe());
        let (window_ref, app) = resolve_window(&conn, target, &budget).await?;
        let proxy = window_ref
            .as_accessible_proxy(&conn)
            .await
            .map_err(|e| dbus_err(e, "open window"))?;
        let (app_name, title) = surface_identity(target, &proxy, &app).await;
        core::name_surface(&mut budget, &app_name, title.as_deref());
        let (root, handles, _truncation) = build_tree(&window_ref, &conn, &budget).await?;
        // The ref is acted on only if it is still what the caller saw: same kind, same name, same
        // place on the surface.
        let (matched, confirmed) = core::resolve_locator_confirmed(&root, locator)?;
        if handles.is_empty() {
            return Err(core::taxonomy_error(
                core::ERR_STALE_ELEMENT,
                "element tree is empty — the window may have closed; re-observe",
            ));
        }
        let element_ref = &handles[core::pre_order_index(&root, matched)];
        let element = element_ref
            .as_accessible_proxy(&conn)
            .await
            .map_err(|e| dbus_err(e, "open element"))?;
        let proxies = element
            .proxies()
            .await
            .map_err(|e| dbus_err(e, "enumerate element interfaces"))?;
        let role = role_name(element.get_role().await.unwrap_or(Role::Unknown));
        let impact = match act {
            ElementAct::Press => press_element(&proxies).await,
            ElementAct::SetValue { text } => set_element_value(&proxies, &role, &text).await,
            ElementAct::ShowMenu => show_menu_element(&proxies).await,
        }?;
        Ok(core::impact_note(impact, confirmed.note(locator)))
    }

    async fn element_center(
        &self,
        target: &TargetSpec,
        locator: &Locator,
    ) -> Result<(f64, f64), anyhow::Error> {
        let conn = self.conn().await?;
        if matches!(target, TargetSpec::Screen) {
            return Err(core::screen_act_error());
        }
        let mut budget = core::Budget::new(core::ACT_BUDGET, "element position", target.describe());
        let window = resolve_surface(&conn, target, &mut budget).await?;
        let (root, _handles, _truncation) = build_tree(&window.object_ref, &conn, &budget).await?;
        let (matched, _confirmed) = core::resolve_locator_confirmed(&root, locator)?;
        let Some(frame) = matched.frame else {
            return Err(core::taxonomy_error(
                core::ERR_DEGRADED,
                format!(
                    "the matched element on {} has no on-screen frame, so its centre could not be \
                     read — run observe again",
                    budget.target()
                ),
            ));
        };
        if window.surface.width <= 0.0 || window.surface.height <= 0.0 {
            return Err(core::taxonomy_error(
                core::ERR_DEGRADED,
                format!(
                    "{} has no measurable surface area, so its element positions could not be read",
                    budget.target()
                ),
            ));
        }
        let (x, y, width, height) = frame;
        let center_x = x + width / 2.0;
        let center_y = y + height / 2.0;
        Ok((
            (center_x / window.surface.width * core::NORMALIZED_MAX)
                .clamp(0.0, core::NORMALIZED_MAX),
            (center_y / window.surface.height * core::NORMALIZED_MAX)
                .clamp(0.0, core::NORMALIZED_MAX),
        ))
    }

    async fn window_manage(
        &self,
        target: &TargetSpec,
        op: WindowOp,
    ) -> Result<Impact, anyhow::Error> {
        if wayland() {
            return Err(core::unsupported("window management on Wayland"));
        }
        if matches!(target, TargetSpec::Screen) {
            return Err(core::screen_act_error());
        }
        let conn = self.conn().await?;
        let mut budget =
            core::Budget::new(core::ACT_BUDGET, "window management", target.describe());
        let (window_ref, app) = resolve_window(&conn, target, &budget).await?;
        let proxy = window_ref
            .as_accessible_proxy(&conn)
            .await
            .map_err(|e| dbus_err(e, "open window"))?;
        let (app_name, title) = surface_identity(target, &proxy, &app).await;
        core::name_surface(&mut budget, &app_name, title.as_deref());
        let surface = window_screen_extents(&proxy, &budget)
            .await?
            .ok_or_else(|| core::unanswered(budget.target(), "for its window geometry"))?;
        let app_pid = app.pid.or_else(|| target.app().and_then(|(pid, _)| pid));
        with_block_in_place(|| x11_window_manage(app_pid, title.as_deref(), &surface, &op, target))
    }

    async fn menu(&self, target: &TargetSpec, path: &[String]) -> Result<Impact, anyhow::Error> {
        let conn = self.conn().await?;
        if matches!(target, TargetSpec::Screen) {
            return Err(core::screen_act_error());
        }
        let mut budget = core::Budget::new(core::ACT_BUDGET, "menu navigation", target.describe());
        let (window_ref, app) = resolve_window(&conn, target, &budget).await?;
        let proxy = window_ref
            .as_accessible_proxy(&conn)
            .await
            .map_err(|e| dbus_err(e, "open window"))?;
        let (app_name, title) = surface_identity(target, &proxy, &app).await;
        let label = core::name_surface(&mut budget, &app_name, title.as_deref());
        let Some(menu_root) = find_menu_root(&window_ref, &conn, &budget).await? else {
            let available = match menu_entries(&window_ref, &conn, &budget).await {
                Ok(entries) => entries
                    .iter()
                    .map(|entry| entry.name.trim().to_string())
                    .filter(|name| !name.is_empty())
                    .collect::<Vec<_>>(),
                Err(_) => Vec::new(),
            };
            return Err(core::taxonomy_error(
                core::ERR_NOT_MATCHED,
                format!(
                    "no menu bar was found in {label} — top-level items available: {}",
                    menu_available(&available)
                ),
            ));
        };
        walk_menu_path(&menu_root, path, &conn, &budget, &label).await
    }

    async fn launch_app(&self, name: &str) -> Result<AppInfo, anyhow::Error> {
        let wanted = name.trim();
        let wanted_lower = wanted.to_lowercase();
        let mut available = Vec::new();
        for path in desktop_entries() {
            let Some(entry) = read_desktop_entry(&path) else {
                continue;
            };
            // Hidden and NoDisplay entries are neither listed nor launched; a same-id entry in a
            // higher-precedence directory already shadows them in `desktop_entries`.
            if entry.hidden || entry.no_display {
                continue;
            }
            if !available.contains(&entry.name) {
                available.push(entry.name.clone());
            }
            if entry.name.to_lowercase() != wanted_lower {
                continue;
            }
            let Some(exec) = entry.exec else {
                continue;
            };
            let Some((program, args)) = parse_desktop_exec(&exec) else {
                continue;
            };
            let mut command = std::process::Command::new(&program);
            command
                .args(&args)
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null());
            // Detach the launched application from this service's process group.
            command.process_group(0);
            let mut child = command.spawn().map_err(|e| {
                core::taxonomy_error(
                    core::ERR_DEGRADED,
                    format!("could not launch '{}' ({program}): {e}", entry.name),
                )
            })?;
            let child_pid = child.id();
            // Reap the child when it exits so it does not linger as a zombie; the application
            // itself keeps running.
            std::thread::spawn(move || {
                let _ = child.wait();
            });
            // A desktop entry's display name may differ from the application's accessibility
            // name: resolve the launched application for a moment so the identity returned is
            // the one later calls address.
            for attempt in 0..core::LAUNCH_POLL_ATTEMPTS {
                if attempt > 0 {
                    tokio::time::sleep(core::LAUNCH_POLL).await;
                }
                let Ok(conn) = self.conn().await else { break };
                let budget = core::Budget::new(
                    core::LIST_BUDGET,
                    "launched application lookup",
                    entry.name.clone(),
                );
                if let Ok(apps) = enumerate_apps(&conn, &budget).await
                    && let Some((_, info)) = apps.iter().find(|(_, info)| {
                        info.pid == Some(child_pid) || info.name.eq_ignore_ascii_case(&entry.name)
                    })
                {
                    return Ok(info.clone());
                }
            }
            return Ok(AppInfo {
                pid: None,
                name: entry.name,
            });
        }
        available.sort();
        let sample = available
            .iter()
            .take(8)
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join(", ");
        Err(core::taxonomy_error(
            core::ERR_NOT_MATCHED,
            format!(
                "no desktop application named '{name}' was found — available desktop entries: {}",
                if sample.is_empty() {
                    "none".to_string()
                } else {
                    sample
                }
            ),
        ))
    }

    async fn activate_app(&self, app: &AppInfo) -> Result<Impact, anyhow::Error> {
        let conn = self.conn().await?;
        let budget = core::Budget::new(
            core::LIST_BUDGET,
            "application activation",
            app.name.clone(),
        );
        let apps = enumerate_apps(&conn, &budget).await?;
        let needle = app.name.to_lowercase();
        let found = apps
            .iter()
            .find(|(_, info)| info.name.to_lowercase() == needle)
            .or_else(|| {
                apps.iter()
                    .find(|(_, info)| app.pid.is_some() && info.pid == app.pid)
            });
        let Some((app_ref, _)) = found else {
            let available = apps
                .iter()
                .map(|(_, info)| info.name.as_str())
                .take(8)
                .collect::<Vec<_>>()
                .join(", ");
            return Err(core::taxonomy_error(
                core::ERR_NOT_MATCHED,
                format!(
                    "'{}' is not running or exposes no accessibility tree — running applications: \
                     {}",
                    app.name,
                    if available.is_empty() {
                        "none".to_string()
                    } else {
                        available
                    }
                ),
            ));
        };
        let window_ref = app_current_window(&conn, app_ref, &app.name, &budget).await?;
        let target = TargetSpec::App {
            app_pid: app.pid,
            app_name: app.name.clone(),
        };
        match raise_window(&conn, &window_ref, &target).await {
            Ok(()) => Ok(Impact::Done),
            Err(err) if err.to_string().starts_with(core::ERR_DEGRADED) => {
                Ok(Impact::Unconfirmed(format!(
                    "focus was requested for {} but the window did not report active/focused: {err:#}",
                    app.name
                )))
            }
            Err(err) => Err(err),
        }
    }

    async fn clipboard_get(&self) -> Result<String, anyhow::Error> {
        let tools = if wayland() {
            CLIPBOARD_GET_WAYLAND
        } else {
            CLIPBOARD_GET_X11
        };
        clipboard_read(tools).await
    }

    async fn clipboard_set(&self, text: &str) -> Result<(), anyhow::Error> {
        let tools = if wayland() {
            CLIPBOARD_SET_WAYLAND
        } else {
            CLIPBOARD_SET_X11
        };
        clipboard_write(tools, text).await
    }

    async fn raw_input(
        &self,
        target: &TargetSpec,
        input: RawInput,
    ) -> Result<core::Actuation, anyhow::Error> {
        // Argument bounds first, before the channel check or any window lookup.
        core::check_raw_input(&input)?;
        if wayland() {
            return Err(core::taxonomy_error(
                core::ERR_DEGRADED,
                "this is a Wayland session, which cannot receive synthesized input: XTEST would \
                 reach only the XWayland windows, never the native ones on screen — use ref-based \
                 accessibility actions where the app exposes them",
            ));
        }
        // Input that lands where the focus is: aimed at one window, it must reach that window or
        // not go at all.
        let mut budget = core::Budget::new(core::LIST_BUDGET, "surface lookup", target.describe());
        if core::pinned_input(target, &input) {
            let conn = self.conn().await?;
            let (window_ref, _app) = resolve_window(&conn, target, &budget).await?;
            raise_window(&conn, &window_ref, target).await?;
        } else if matches!(input, RawInput::Click { .. })
            && matches!(target, TargetSpec::Window { .. } | TargetSpec::App { .. })
        {
            // A click at a point lies on the named window, so it must be in front for the click to
            // land there: a window that cannot be raised refuses the click rather than sending it
            // into whatever is on top.
            let conn = self.conn().await?;
            let (window_ref, _app) = resolve_window(&conn, target, &budget).await?;
            raise_window(&conn, &window_ref, target).await?;
        }
        let geo = match &input {
            RawInput::Click { .. }
            | RawInput::MouseMove { .. }
            | RawInput::Scroll { point: Some(_), .. }
            | RawInput::Drag { .. } => Some(self.surface_geometry_with(target, &mut budget).await?),
            _ => None,
        };
        // This platform cannot attribute a window to an application, so a click's point is never
        // checked against what lies under it: the answer says exactly that.
        let note = match &input {
            RawInput::Click { .. } if matches!(target, TargetSpec::Screen) => {
                Some(core::SCREEN_POINT_NOTE.to_string())
            }
            RawInput::Click { .. } => Some(core::UNCHECKED_POINT_NOTE.to_string()),
            _ => None,
        };
        let mut actuation = with_block_in_place(|| raw_input_blocking(input, geo.as_ref()))?;
        if let Some(note) = note {
            actuation.impact = core::impact_note(actuation.impact, note);
        }
        Ok(actuation)
    }

    async fn cursor_position(&self) -> Result<(f64, f64), anyhow::Error> {
        if wayland() {
            return Err(core::taxonomy_error(
                core::ERR_DEGRADED,
                "global pointer position is not exposed on Wayland",
            ));
        }
        with_block_in_place(|| {
            let enigo =
                Enigo::new(&Settings::default()).map_err(|e| anyhow!("enigo init failed: {e}"))?;
            let (x, y) = enigo.location().map_err(input_err)?;
            Ok((f64::from(x), f64::from(y)))
        })
    }

    /// The element that holds the addressed window's focus, found by a bounded search. `None` when
    /// the window cannot be resolved or the search cannot read the state; the answer then says the
    /// focus could not be read.
    async fn focused_element(&self, target: Option<&TargetSpec>) -> Option<FocusedElement> {
        if matches!(target, Some(TargetSpec::Screen)) {
            return None;
        }
        let conn = self.conn().await.ok()?;
        let named = target.map_or_else(|| TargetSpec::Focused.describe(), TargetSpec::describe);
        let budget = core::Budget::new(core::LIST_BUDGET, "focus probe", named);
        let window = match target {
            Some(spec) => resolve_window(&conn, spec, &budget).await.ok()?.0,
            None => resolve_focused_window(&conn, &budget).await.ok()?.0,
        };
        focused_node(&window, &conn, &budget).await
    }

    /// Window stills show current visible pixels (occluders visible; use observe for the exact
    /// tree). Both capture routes crop through [`window_still`], and every buffer is charged to
    /// the call's `budget`.
    async fn capture(
        &self,
        target: &TargetSpec,
        budget: &CaptureBudget,
    ) -> Result<Capture, anyhow::Error> {
        match target {
            TargetSpec::Screen => Ok(self.capture_screen_channel(budget).await?.0),
            other => {
                let conn = self.conn().await?;
                // The window is resolved before any capture work: a hung target is answered here
                // rather than after a whole screen was read for nothing.
                let mut lookup =
                    core::Budget::new(core::LIST_BUDGET, "surface lookup", other.describe());
                let window = resolve_surface(&conn, other, &mut lookup).await?;
                let (screen_cap, screen_geo) = self.capture_screen_channel(budget).await?;
                // On Wayland that capture may have sat behind a consent dialog, which is not the
                // target failing to answer.
                let lookup = core::Budget::new(
                    core::LIST_BUDGET,
                    "surface lookup",
                    lookup.target().to_string(),
                );
                window_still(
                    &conn,
                    &window.surface,
                    &screen_cap,
                    &screen_geo,
                    budget,
                    &lookup,
                )
                .await
            }
        }
    }

    fn capture_caveat(&self, target: &TargetSpec) -> Option<&'static str> {
        (!matches!(target, TargetSpec::Screen)).then_some(
            "a crop of the full-screen capture, so occluders appear — use observe for the \
             window's own content",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_window_still_says_it_is_a_screen_capture_crop() {
        assert!(LINUX_BACKEND.capture_caveat(&TargetSpec::Screen).is_none());
        let note = LINUX_BACKEND
            .capture_caveat(&TargetSpec::Focused)
            .expect("a window still carries the crop caveat");
        assert!(note.contains("crop of the full-screen capture"), "{note}");
        assert!(note.contains("occluders appear"), "{note}");
    }

    #[test]
    fn surface_union_handles_negative_origins() {
        let rects = [
            (0, 0, 1920, 1080),
            (1920, 0, 1920, 1080),
            (0, -100, 800, 600),
        ];
        let geo = surface_from_rects(&rects);
        assert_eq!(
            (geo.x, geo.y, geo.width, geo.height),
            (0.0, -100.0, 3840.0, 1180.0)
        );
        let (px, py) = core::normalized_to_surface(500.0, 500.0, &geo).unwrap();
        assert!((px - 1920.0).abs() < 1e-9, "x = {px}");
        assert!((py - 490.0).abs() < 1e-9, "y = {py}");
    }
}
