//! The desktop a window opens on: every monitor that exists, and the primary monitor's work area —
//! what its panels leave of it (the menu bar and Dock, the taskbar, a desktop panel) — in logical
//! px, the unit the window's size and position are in.
//!
//! A fresh window is capped to the work area (`fresh_size` in [`super`]); a saved geometry is
//! measured against the monitors instead, so a position that no longer lands on one opens at the
//! work area's own corner rather than off the screen the owner can see. A position that was never
//! reported is not a placement at all and is left alone.
//!
//! The coordinate space is iced's: logical px, y growing down, rooted where the platform's own
//! window coordinates are — the primary monitor's top-left on macOS and Windows, the root window on
//! X11. Each platform says its monitors differently — macOS in a y-up space rooted at the primary's
//! bottom-left, Windows in device pixels per monitor — so each arm converts. On a mixed-DPI desktop
//! every monitor's rectangle is divided by that monitor's own scale, which is what keeps a position
//! on a scaled secondary monitor recognisable.
//!
//! Every arm that knows a primary lists it first: it is the monitor a rejected saved position opens
//! on. RandR 1.2 has no such notion, so its CRTC arm leaves the order the server gives.
//!
//! Each arm asks the platform directly rather than a `winit` monitor handle, because the first read
//! happens before iced's event loop exists. A platform that will not name its monitors answers
//! `None` for them, and that is read as "everywhere": never move a window because we could not ask
//! where the monitors are. A platform that *does* name them is believed — a position on none of
//! them opens at the primary's work-area corner rather than off the screen the owner can see.

use iced::Rectangle;

/// The desktop a window opens on.
#[derive(Debug, Clone, Default)]
pub struct Desktop {
    /// Every monitor that exists, the primary first, or `None` when the platform will not say.
    pub monitors: Option<Vec<Rectangle>>,
    /// The work area a fresh window is capped to and a rejected position opens at: the primary
    /// monitor's, or `None` when unknown. X11 publishes one for the whole desktop, so there it is
    /// what that leaves of the primary monitor — or, where the server names no monitor to cut it
    /// to, the whole desktop's.
    pub work_area: Option<Rectangle>,
}

impl Desktop {
    /// Read the desktop: before iced's event loop exists, and again from inside it when a reported
    /// position lands outside the monitors last read, where a display attached since would be
    /// missing.
    ///
    /// Not a pure read on Windows: it makes the process per-monitor-v2 DPI aware first — the same
    /// call winit makes when it creates the event loop — because monitor rectangles are device
    /// pixels until it has.
    #[must_use]
    pub fn read() -> Self {
        #[cfg(target_os = "macos")]
        {
            read_macos()
        }
        #[cfg(windows)]
        {
            read_windows()
        }
        #[cfg(target_os = "linux")]
        {
            read_linux()
        }
        #[cfg(not(any(target_os = "macos", windows, target_os = "linux")))]
        {
            Self::default()
        }
    }

    /// Whether `point` lies on a monitor that exists. An unreadable monitor list answers `true`:
    /// never move a window because we could not ask where the monitors are.
    #[must_use]
    pub fn contains(&self, point: iced::Point) -> bool {
        self.monitors
            .as_ref()
            .is_none_or(|monitors| monitors.iter().any(|rect| rect.contains(point)))
    }

    /// The work area's size, which a fresh window is capped to.
    #[must_use]
    pub fn work_area_size(&self) -> Option<iced::Size> {
        self.work_area.map(|area| area.size())
    }

    /// The corner a saved position that no monitor holds opens at: the work area's own when the
    /// platform reports one, the first (primary) monitor's otherwise.
    #[must_use]
    pub fn fallback_origin(&self) -> Option<iced::Point> {
        self.work_area
            .or_else(|| self.monitors.as_ref()?.first().copied())
            .map(|rect| iced::Point::new(rect.x, rect.y))
    }
}

/// The desktop as AppKit reports it: every screen's frame and the primary screen's visible frame,
/// flipped into iced's space.
#[cfg(target_os = "macos")]
fn read_macos() -> Desktop {
    use objc2_app_kit::NSScreen;

    // AppKit is used on the main thread, which is where the window is created from.
    let Some(marker) = objc2::MainThreadMarker::new() else {
        tracing::warn!("the desktop is unknown: AppKit is not used on the main thread");
        return Desktop::default();
    };
    // The screen with the menu bar is the primary: the work-area source, the first of the list, and
    // the origin of the coordinate space.
    let screens = NSScreen::screens(marker).to_vec();
    let Some(primary) = screens.first() else {
        return Desktop::default();
    };
    let height = primary.frame().size.height;
    Desktop {
        monitors: Some(
            screens
                .iter()
                .map(|screen| flipped(screen.frame(), height))
                .collect(),
        ),
        work_area: Some(flipped(primary.visibleFrame(), height)),
    }
}

/// An AppKit rectangle in iced's space: AppKit's y grows up from the primary screen's bottom-left,
/// iced's down from its top-left, so the rectangle's top is measured down from the primary's top.
#[cfg(target_os = "macos")]
#[expect(clippy::cast_possible_truncation)]
fn flipped(rect: objc2_foundation::NSRect, height: f64) -> Rectangle {
    Rectangle {
        x: rect.origin.x as f32,
        y: (height - (rect.origin.y + rect.size.height)) as f32,
        width: rect.size.width as f32,
        height: rect.size.height as f32,
    }
}

/// The desktop as the system reports it: every monitor's rectangle and the primary monitor's work
/// area, each in device pixels divided by that monitor's own scale.
#[cfg(windows)]
#[expect(clippy::cast_possible_truncation)]
fn read_windows() -> Desktop {
    use windows::Win32::Foundation::{HWND, LPARAM, RECT};
    use windows::Win32::Graphics::Gdi::{
        EnumDisplayMonitors, GetMonitorInfoW, HMONITOR, MONITOR_DEFAULTTOPRIMARY, MONITORINFO,
        MonitorFromWindow,
    };
    use windows::Win32::UI::WindowsAndMessaging::IsProcessDPIAware;

    ensure_dpi_aware();
    let mut found: Vec<(HMONITOR, RECT)> = Vec::new();
    // SAFETY: `found` is a live local that outlives this synchronous enumeration and is handed to
    // `collect_monitor` by address through the `LPARAM`.
    let enumerated = unsafe {
        EnumDisplayMonitors(
            None,
            None,
            Some(collect_monitor),
            LPARAM(std::ptr::from_mut(&mut found).cast::<std::ffi::c_void>() as isize),
        )
    };
    if !enumerated.as_bool() || found.is_empty() {
        return Desktop::default();
    }
    // An aware process gets device pixels, which each monitor's own DPI turns back into the
    // logical rectangle the window's position is in.
    let aware = unsafe { IsProcessDPIAware() }.as_bool();
    let scale_of = |monitor: HMONITOR| {
        if aware {
            monitor_dpi(monitor) / 96.0
        } else {
            1.0
        }
    };
    // The primary monitor, first in the list: it is the monitor a saved position that no longer
    // lands on one opens on, and its work area — origin included — is the corner it opens at.
    let primary = unsafe { MonitorFromWindow(HWND::default(), MONITOR_DEFAULTTOPRIMARY) };
    found.sort_by_key(|&(monitor, _)| monitor != primary);
    let monitors = found
        .iter()
        .map(|&(monitor, rect)| logical(rect, scale_of(monitor)))
        .collect();
    let mut info = MONITORINFO {
        cbSize: std::mem::size_of::<MONITORINFO>() as u32,
        ..Default::default()
    };
    // SAFETY: `info` is a live local whose `cbSize` is its own size, which is what the call checks
    // before writing, and a failed call is never read from.
    let work_area = unsafe { GetMonitorInfoW(primary, &raw mut info) }
        .as_bool()
        .then(|| logical(info.rcWork, scale_of(primary)));
    Desktop {
        monitors: Some(monitors),
        work_area,
    }
}

/// Make the process per-monitor-v2 DPI aware, once.
///
/// winit makes the same call when it creates the event loop, so doing it here changes nothing
/// except that monitor rectangles and their DPIs are readable before then — which is when this
/// module reads them.
#[cfg(windows)]
fn ensure_dpi_aware() {
    use windows::Win32::UI::HiDpi::{
        DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext,
    };

    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: no pointer or handle crosses this boundary, and the only failure (an awareness
    // already set by the GUI's event loop) is deliberately ignored.
    ONCE.call_once(|| unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    });
}

/// A device-pixel rectangle in iced's space: divided by its own monitor's scale.
#[cfg(windows)]
#[expect(clippy::cast_precision_loss)]
fn logical(rect: windows::Win32::Foundation::RECT, scale: f32) -> Rectangle {
    Rectangle {
        x: rect.left as f32 / scale,
        y: rect.top as f32 / scale,
        width: (rect.right - rect.left) as f32 / scale,
        height: (rect.bottom - rect.top) as f32 / scale,
    }
}

/// The monitor's effective DPI, or the unscaled 96 where the system reports none — a zero would
/// make every rectangle of that monitor infinite.
#[cfg(windows)]
#[expect(clippy::cast_precision_loss)]
fn monitor_dpi(monitor: windows::Win32::Graphics::Gdi::HMONITOR) -> f32 {
    use windows::Win32::UI::HiDpi::{GetDpiForMonitor, MDT_EFFECTIVE_DPI};

    let (mut x, mut y) = (0u32, 0u32);
    // SAFETY: the two out-pointers are the call's own outputs.
    match unsafe { GetDpiForMonitor(monitor, MDT_EFFECTIVE_DPI, &raw mut x, &raw mut y) } {
        Ok(()) if x > 0 => x as f32,
        _ => 96.0,
    }
}

/// Collect one monitor's rectangles. Only ever installed as `EnumDisplayMonitors`' callback.
///
/// # Safety
///
/// `data` must be the address of a live `Vec<(HMONITOR, RECT)>` that outlives the enumeration.
#[cfg(windows)]
#[expect(clippy::cast_possible_truncation)]
unsafe extern "system" fn collect_monitor(
    monitor: windows::Win32::Graphics::Gdi::HMONITOR,
    _dc: windows::Win32::Graphics::Gdi::HDC,
    _rect: *mut windows::Win32::Foundation::RECT,
    data: windows::Win32::Foundation::LPARAM,
) -> windows::core::BOOL {
    use windows::Win32::Graphics::Gdi::{GetMonitorInfoW, MONITORINFO};

    let mut info = MONITORINFO {
        cbSize: std::mem::size_of::<MONITORINFO>() as u32,
        ..Default::default()
    };
    // SAFETY: `monitor` came from the enumeration and `info` is a live local whose `cbSize` is its
    // own size, which is what the call checks before writing.
    if unsafe { GetMonitorInfoW(monitor, &raw mut info) }.as_bool() {
        // SAFETY: `data` is that `&mut Vec` from `read_windows`, still live and only reachable
        // here, so it is aligned and pushable.
        let out = unsafe {
            &mut *(data.0
                as *mut Vec<(
                    windows::Win32::Graphics::Gdi::HMONITOR,
                    windows::Win32::Foundation::RECT,
                )>)
        };
        out.push((monitor, info.rcMonitor));
    }
    windows::core::BOOL(1)
}

/// The desktop as X11 reports it: every monitor RandR names, and what the EWMH work area leaves of
/// the primary one. A server that names no monitor at all (no RandR) leaves the monitor list
/// unknown — so a saved position is applied as it is, the fail-open rule above — while the work
/// area it publishes still caps a fresh window.
#[cfg(target_os = "linux")]
fn read_linux() -> Desktop {
    use x11rb::connection::Connection as _;

    // A Wayland session reports none: its X root is XWayland's own, not the screen.
    if crate::util::display_server::wayland() {
        return Desktop::default();
    }
    let Some((conn, screen_num)) = x11rb::connect(None).ok() else {
        return Desktop::default();
    };
    let Some(screen) = conn.setup().roots.get(screen_num) else {
        return Desktop::default();
    };
    let root = screen.root;
    // The window's size is logical, while the desktop reports device pixels on a scaled one — the
    // resource is what a desktop that scales publishes for clients that cannot read XSETTINGS. A
    // nonsense value is no scale at all.
    let scale = xft_dpi(&conn, root)
        .filter(|dpi| *dpi > 0.0)
        .map_or(1.0, |dpi| dpi / 96.0);
    let monitors = monitors(&conn, root, scale);
    let desktop_area = net_work_area(&conn, root, scale);
    // `_NET_WORKAREA` is one rectangle for the whole desktop, so the primary monitor's own work
    // area is the part of it on the primary — and the primary itself when a stale value leaves no
    // overlap, because an empty work area would open the fallback where nothing is. A server that
    // names no monitor has no primary to cut it to, and the whole desktop's work area is then what
    // a fresh window is capped to.
    let work_area = match monitors.as_ref().and_then(|list| list.first()) {
        Some(primary) => Some(
            desktop_area
                .map(|area| intersect(area, *primary))
                .filter(|area| area.width > 0.0 && area.height > 0.0)
                .unwrap_or(*primary),
        ),
        None => desktop_area,
    };
    Desktop {
        monitors,
        work_area,
    }
}

/// Every monitor RandR names, the primary first.
///
/// RandR 1.5 answers a monitor list directly; an older server names one rectangle per CRTC, which
/// is the same desktop cut differently. A server that names neither answers `None` rather than its
/// one root rectangle: that model would accept a position in a gap between monitors that are not
/// aligned, and open the window where nobody can see it.
#[cfg(target_os = "linux")]
fn monitors(
    conn: &x11rb::rust_connection::RustConnection,
    root: x11rb::protocol::xproto::Window,
    scale: f32,
) -> Option<Vec<Rectangle>> {
    let mut found = monitor_list(conn, root, scale)
        .filter(|list| !list.is_empty())
        .or_else(|| crtc_rects(conn, root, scale))
        .filter(|list| !list.is_empty())?;
    // The primary first: it is the monitor a rejected saved position opens on. A server that marks
    // none leaves the order as it is.
    found.sort_by_key(|&(primary, _)| !primary);
    Some(found.into_iter().map(|(_, rect)| rect).collect())
}

/// The RandR 1.5 monitor list, each monitor flagged with whether the server calls it primary.
#[cfg(target_os = "linux")]
fn monitor_list(
    conn: &x11rb::rust_connection::RustConnection,
    root: x11rb::protocol::xproto::Window,
    scale: f32,
) -> Option<Vec<(bool, Rectangle)>> {
    use x11rb::protocol::randr;

    let reply = randr::get_monitors(conn, root, true).ok()?.reply().ok()?;
    Some(
        reply
            .monitors
            .iter()
            .map(|monitor| {
                (
                    monitor.primary,
                    Rectangle {
                        x: f32::from(monitor.x) / scale,
                        y: f32::from(monitor.y) / scale,
                        width: f32::from(monitor.width) / scale,
                        height: f32::from(monitor.height) / scale,
                    },
                )
            })
            .collect(),
    )
}

/// One rectangle per RandR 1.2 CRTC, for a server older than the monitor list. None is primary:
/// that version has no such notion, and its first CRTC is the closest thing to one.
#[cfg(target_os = "linux")]
fn crtc_rects(
    conn: &x11rb::rust_connection::RustConnection,
    root: x11rb::protocol::xproto::Window,
    scale: f32,
) -> Option<Vec<(bool, Rectangle)>> {
    use x11rb::protocol::randr;

    let (crtcs, stamp) = randr::get_screen_resources_current(conn, root)
        .ok()
        .and_then(|cookie| cookie.reply().ok())
        .map(|reply| (reply.crtcs, reply.config_timestamp))
        .or_else(|| {
            randr::get_screen_resources(conn, root)
                .ok()
                .and_then(|cookie| cookie.reply().ok())
                .map(|reply| (reply.crtcs, reply.config_timestamp))
        })?;
    let mut found = Vec::new();
    for crtc in crtcs {
        let Some(info) = randr::get_crtc_info(conn, crtc, stamp)
            .ok()
            .and_then(|cookie| cookie.reply().ok())
        else {
            continue;
        };
        // A CRTC with no mode drives no monitor.
        if info.mode == 0 || info.width == 0 || info.height == 0 {
            continue;
        }
        found.push((
            false,
            Rectangle {
                x: f32::from(info.x) / scale,
                y: f32::from(info.y) / scale,
                width: f32::from(info.width) / scale,
                height: f32::from(info.height) / scale,
            },
        ));
    }
    Some(found)
}

/// The part of `area` that lies on `monitor`.
#[cfg(target_os = "linux")]
fn intersect(area: Rectangle, monitor: Rectangle) -> Rectangle {
    let left = area.x.max(monitor.x);
    let top = area.y.max(monitor.y);
    let right = (area.x + area.width).min(monitor.x + monitor.width);
    let bottom = (area.y + area.height).min(monitor.y + monitor.height);
    Rectangle {
        x: left,
        y: top,
        width: (right - left).max(0.0),
        height: (bottom - top).max(0.0),
    }
}

/// The first desktop rectangle of `_NET_WORKAREA`, origin kept: it is the area the desktop's panels
/// leave, for the whole desktop at once.
#[cfg(target_os = "linux")]
#[expect(clippy::cast_precision_loss)]
fn net_work_area(
    conn: &x11rb::rust_connection::RustConnection,
    root: x11rb::protocol::xproto::Window,
    scale: f32,
) -> Option<Rectangle> {
    use x11rb::protocol::xproto::{AtomEnum, ConnectionExt as _};

    let workarea = conn
        .intern_atom(false, b"_NET_WORKAREA")
        .ok()?
        .reply()
        .ok()?
        .atom;
    let reply = conn
        .get_property(false, root, workarea, AtomEnum::CARDINAL, 0, 4)
        .ok()?
        .reply()
        .ok()?;
    let values: Vec<u32> = reply.value32()?.collect();
    // The rectangle of the first desktop: an origin, then the size. The property holds one per
    // desktop, and the first is the one a window is opened on.
    let [x, y, width, height] = *values.first_chunk::<4>()?;
    Some(Rectangle {
        x: x as f32 / scale,
        y: y as f32 / scale,
        width: width as f32 / scale,
        height: height as f32 / scale,
    })
}

/// `Xft.dpi` from the root window's resources, the value a desktop sets when it scales.
#[cfg(target_os = "linux")]
fn xft_dpi(
    conn: &x11rb::rust_connection::RustConnection,
    root: x11rb::protocol::xproto::Window,
) -> Option<f32> {
    use x11rb::protocol::xproto::{AtomEnum, ConnectionExt as _};

    let reply = conn
        .get_property(
            false,
            root,
            AtomEnum::RESOURCE_MANAGER,
            AtomEnum::STRING,
            0,
            1024,
        )
        .ok()?
        .reply()
        .ok()?;
    String::from_utf8_lossy(&reply.value)
        .lines()
        .find_map(|line| line.strip_prefix("Xft.dpi:")?.trim().parse().ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A point is on the desktop only where a monitor holds it, and an unreadable monitor list
    /// holds every point.
    #[test]
    fn a_point_is_on_the_desktop_only_where_a_monitor_holds_it() {
        let primary = Rectangle {
            x: 0.0,
            y: 0.0,
            width: 1920.0,
            height: 1080.0,
        };
        let left = Rectangle {
            x: -1920.0,
            y: 0.0,
            width: 1920.0,
            height: 1080.0,
        };
        let known = Desktop {
            monitors: Some(vec![primary, left]),
            work_area: Some(Rectangle {
                x: 0.0,
                y: 25.0,
                width: 1920.0,
                height: 1055.0,
            }),
        };
        for (point, inside) in [
            (iced::Point::new(-1000.0, 500.0), true),
            (iced::Point::new(-1920.0, 0.0), true),
            (iced::Point::new(0.0, 0.0), true),
            (iced::Point::new(0.0, 1079.0), true),
            (iced::Point::new(0.0, 1080.0), false),
            (iced::Point::new(1920.0, 500.0), false),
            (iced::Point::new(1.0, 500.0), true),
        ] {
            assert_eq!(known.contains(point), inside, "{point:?}");
        }

        let unreadable = Desktop::default();
        assert!(
            unreadable.contains(iced::Point::new(99_999.0, -99_999.0)),
            "a monitor list we could not read must never move the window"
        );
        assert_eq!(unreadable.fallback_origin(), None);

        // The fallback corner: the work area's own, and the primary monitor's where the platform
        // reports no work area.
        assert_eq!(known.fallback_origin(), Some(iced::Point::new(0.0, 25.0)));
        assert_eq!(
            known.work_area_size(),
            Some(iced::Size::new(1920.0, 1055.0))
        );
        let no_work_area = Desktop {
            monitors: known.monitors.clone(),
            work_area: None,
        };
        assert_eq!(
            no_work_area.fallback_origin(),
            Some(iced::Point::new(0.0, 0.0))
        );
        assert_eq!(no_work_area.work_area_size(), None);
    }
}
