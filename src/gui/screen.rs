//! The desktop a window opens on: every monitor and the primary's work area — what its panels leave
//! of it — in logical px. A fresh window is capped to the work area; a saved geometry is measured
//! against the monitors, so a position that no longer lands on one opens at the work area's corner
//! rather than off screen, and a position that was never reported is left alone.
//!
//! The space is iced's: logical px, y down, rooted where the platform's window coordinates are,
//! each arm converting and dividing every rectangle by its own monitor's scale. Every arm that
//! knows a primary lists it first; RandR 1.2 has no such notion.
//!
//! Each arm asks the platform directly, since the first read precedes iced's event loop. A platform
//! that will not name its monitors answers `None`, read as "everywhere"; one that does is believed,
//! so a position on no monitor opens at the primary's work-area corner.

use iced::Rectangle;

#[derive(Debug, Clone, Default)]
pub struct Desktop {
    /// Every monitor, primary first, or `None` when unnamed.
    pub monitors: Option<Vec<Rectangle>>,
    /// The work area a fresh window is capped to and a rejected position opens at, or `None`.
    pub work_area: Option<Rectangle>,
}

impl Desktop {
    /// Read the desktop: before iced's event loop exists, and again when a reported position lands
    /// outside the monitors last read. On Windows it makes the process DPI aware first.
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

    /// Whether `point` lies on a monitor; an unreadable list answers `true`.
    #[must_use]
    pub fn contains(&self, point: iced::Point) -> bool {
        self.monitors
            .as_ref()
            .is_none_or(|monitors| monitors.iter().any(|rect| rect.contains(point)))
    }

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

/// Every screen's frame and the primary's visible frame, in iced's space.
#[cfg(target_os = "macos")]
fn read_macos() -> Desktop {
    use objc2_app_kit::NSScreen;

    // AppKit runs on the main thread, where the window is made.
    let Some(marker) = objc2::MainThreadMarker::new() else {
        tracing::warn!("the desktop is unknown: AppKit is not used on the main thread");
        return Desktop::default();
    };
    // The screen with the menu bar is the primary: work-area source and the origin of the space.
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

/// An AppKit rectangle in iced's space (y down).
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

/// Every monitor's rectangle and the primary's work area, over scale.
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
    // SAFETY: `found` outlives this enumeration, reached by address via the `LPARAM`.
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
    // An aware process gets device pixels, which each monitor's DPI turns logical.
    let aware = unsafe { IsProcessDPIAware() }.as_bool();
    let scale_of = |monitor: HMONITOR| {
        if aware {
            monitor_dpi(monitor) / 96.0
        } else {
            1.0
        }
    };
    // The primary, first: a position on no monitor opens at its work area.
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
    // SAFETY: `info` is a live local with its own `cbSize`; a failed call is never read.
    let work_area = unsafe { GetMonitorInfoW(primary, &raw mut info) }
        .as_bool()
        .then(|| logical(info.rcWork, scale_of(primary)));
    Desktop {
        monitors: Some(monitors),
        work_area,
    }
}

/// Make the process per-monitor-v2 DPI aware, once: monitor rectangles must be readable before
/// winit makes the same call.
#[cfg(windows)]
fn ensure_dpi_aware() {
    use windows::Win32::UI::HiDpi::{
        DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext,
    };

    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: no pointer or handle crosses this boundary; failure (already set) is ignored.
    ONCE.call_once(|| unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    });
}

/// A device-pixel rectangle over its monitor's scale.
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

/// The monitor's effective DPI, or 96 — zero would make its rectangles infinite.
#[cfg(windows)]
#[expect(clippy::cast_precision_loss)]
fn monitor_dpi(monitor: windows::Win32::Graphics::Gdi::HMONITOR) -> f32 {
    use windows::Win32::UI::HiDpi::{GetDpiForMonitor, MDT_EFFECTIVE_DPI};

    let (mut x, mut y) = (0u32, 0u32);
    // SAFETY: both out-pointers are the call's outputs.
    match unsafe { GetDpiForMonitor(monitor, MDT_EFFECTIVE_DPI, &raw mut x, &raw mut y) } {
        Ok(()) if x > 0 => x as f32,
        _ => 96.0,
    }
}

/// Collect one monitor's rectangles; only ever `EnumDisplayMonitors`' callback.
///
/// # Safety
///
/// `data` must address a live `Vec<(HMONITOR, RECT)>` outliving the enumeration.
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
    // SAFETY: `monitor` came from the enumeration; `info` is a live local with its own `cbSize`.
    if unsafe { GetMonitorInfoW(monitor, &raw mut info) }.as_bool() {
        // SAFETY: `data` is the live `&mut Vec` from `read_windows`.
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

/// Every monitor RandR names, and what the EWMH work area leaves of the primary. A server naming no
/// monitor leaves the list unknown, so a saved position applies as it is.
#[cfg(target_os = "linux")]
fn read_linux() -> Desktop {
    use x11rb::connection::Connection as _;

    // Wayland reports none: its X root is XWayland's.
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
    // The desktop reports device pixels when scaled; this is what it publishes. A nonsense value is
    // no scale at all.
    let scale = xft_dpi(&conn, root)
        .filter(|dpi| *dpi > 0.0)
        .map_or(1.0, |dpi| dpi / 96.0);
    let monitors = monitors(&conn, root, scale);
    let desktop_area = net_work_area(&conn, root, scale);
    // `_NET_WORKAREA` covers the whole desktop, so the primary's is the part on the primary — or
    // the primary itself when a stale value leaves no overlap.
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

/// Every monitor RandR names, primary first: 1.5 answers a list, an older server one rectangle per
/// CRTC. A server naming neither answers `None` rather than its root rectangle, which would accept
/// a position in a gap between unaligned monitors.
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
    // Primary first: a rejected position opens on it.
    found.sort_by_key(|&(primary, _)| !primary);
    Some(found.into_iter().map(|(_, rect)| rect).collect())
}

/// The RandR 1.5 monitor list, each flagged primary or not.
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

/// One rectangle per RandR 1.2 CRTC, for an older server; none is primary.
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
        // No mode, no monitor.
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

/// The part of `area` on `monitor`.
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

/// The first `_NET_WORKAREA` rectangle: the area the panels leave.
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
    // The first desktop's rectangle: origin, then size.
    let [x, y, width, height] = *values.first_chunk::<4>()?;
    Some(Rectangle {
        x: x as f32 / scale,
        y: y as f32 / scale,
        width: width as f32 / scale,
        height: height as f32 / scale,
    })
}

/// `Xft.dpi` from the root's resources, the value a scaling desktop sets.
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

    /// A point is on the desktop only where a monitor holds it.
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
