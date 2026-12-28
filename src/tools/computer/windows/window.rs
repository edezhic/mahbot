//! Plain Win32 window facts for the Windows backend: which top-level windows an application owns,
//! every target's frame in physical pixels, the virtual-desktop rect, process names, the refusals
//! actuation owes the caller ([`ensure_actuation_allowed`] for an elevated window or the secure
//! desktop, [`ensure_not_own_window`]), and whether a window sits on a desktop the person is not
//! looking at ([`off_active_desktop`]).
//!
//! The Win32 calls here need no COM, so they run directly on runtime, blocking and apartment
//! threads alike; the only state kept across calls is the DPI-awareness one-shot and the
//! process-elevation probe. Only [`off_active_desktop`] takes the shell's
//! `IVirtualDesktopManager`, created and used on the apartment thread.
//!
//! A window's identity is its own OS handle plus the pid that owned it when enumerated
//! ([`window_key`]): a `TargetSpec::Window` lands on that very window or fails with
//! [`core::ERR_SURFACE_GONE`], never on another window of the application. `TargetSpec::App` is
//! resolved per call: its own active window, else its frontmost. Whether it sits on a virtual
//! desktop the person is not looking at is answered by the compositor's cloak state and the shell's
//! manager ([`off_active_desktop`]); a question neither can answer is not a refusal.

use super::super::core::{
    self, AppInfo, AppListing, SurfaceGeometry, TargetSpec, UnreadWindows, WindowInfo, WindowKey,
    WindowListing,
};
use std::sync::{Once, OnceLock};
use windows::Win32::Foundation::{
    CloseHandle, ERROR_INVALID_PARAMETER, HANDLE, HWND, LPARAM, POINT, RECT, STILL_ACTIVE,
    WIN32_ERROR,
};
use windows::Win32::Graphics::Dwm::{
    DWMWA_CLOAKED, DWMWA_EXTENDED_FRAME_BOUNDS, DwmGetWindowAttribute,
};
use windows::Win32::Security::{GetTokenInformation, TOKEN_ELEVATION, TOKEN_QUERY, TokenElevation};
use windows::Win32::System::StationsAndDesktops::{
    CloseDesktop, DESKTOP_CONTROL_FLAGS, DESKTOP_READOBJECTS, GetUserObjectInformationW,
    OpenInputDesktop, UOI_NAME,
};
use windows::Win32::System::Threading::{
    GetCurrentProcessId, GetExitCodeProcess, OpenProcess, OpenProcessToken, PROCESS_NAME_WIN32,
    PROCESS_QUERY_LIMITED_INFORMATION, QueryFullProcessImageNameW,
};
use windows::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext,
};
use windows::Win32::UI::Shell::IVirtualDesktopManager;
use windows::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GA_ROOT, GUITHREADINFO, GWL_EXSTYLE, GetAncestor, GetForegroundWindow,
    GetGUIThreadInfo, GetSystemMetrics, GetWindowLongW, GetWindowRect, GetWindowTextLengthW,
    GetWindowTextW, GetWindowThreadProcessId, IsIconic, IsWindow, IsWindowVisible,
    SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN, SW_RESTORE,
    SetForegroundWindow, ShowWindow, WS_EX_TOOLWINDOW, WindowFromPoint,
};
use windows::core::BOOL;

const FOREGROUND_RETRIES: usize = 5;
const FOREGROUND_PAUSE: std::time::Duration = std::time::Duration::from_millis(20);

pub(super) struct TargetWindow {
    pub hwnd: HWND,
    pub pid: u32,
    pub app_name: String,
    pub title: String,
    pub surface: SurfaceGeometry,
}

/// Set per-monitor-v2 DPI awareness once, before any coordinate is computed.
pub(super) fn ensure_dpi_aware() {
    static ONCE: Once = Once::new();
    // SAFETY: no pointer or handle crosses this boundary, and the only failure (an awareness
    // already set by the GUI's event loop) is deliberately ignored.
    ONCE.call_once(|| unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    });
}

pub(super) fn interactive_desktop_available() -> bool {
    ensure_input_desktop().is_ok()
}

pub(super) fn resolve(target: &TargetSpec) -> anyhow::Result<TargetWindow> {
    describe(resolve_hwnd(target)?)
}

/// Resolve a target to its window handle without refusing a minimized window: window management
/// must be able to restore or minimize a window whose frame cannot be read.
pub(super) fn resolve_hwnd(target: &TargetSpec) -> anyhow::Result<HWND> {
    match target {
        TargetSpec::Screen => Err(core::screen_act_error()),
        TargetSpec::Focused => foreground().ok_or_else(|| {
            core::degraded(
                "no foreground window — the session is locked, the UAC secure desktop is up, \
                 or no window has focus; ask the owner to return to their desktop",
            )
        }),
        TargetSpec::App { app_pid, app_name } => {
            let windows = app_windows(*app_pid, app_name);
            app_window(&windows).ok_or_else(|| absent_app(*app_pid, app_name))
        }
        TargetSpec::Window { app_name, key, .. } => resolve_key_hwnd(app_name, key),
    }
}

/// Whether the target's window is on a virtual desktop the person is not looking at, or `None` when
/// the platform cannot say. DWM answers first — the shell cloaks a window on another desktop, and a
/// window that has just appeared reads as elsewhere for a moment — then `IVirtualDesktopManager`,
/// whose failure leaves the question open: a false refusal on a visible window costs more than the
/// still it prevents. Asked per call, never cached; a minimized window never reaches either
/// question, since [`resolve`] refuses it first.
pub(super) fn off_active_desktop(
    manager: &IVirtualDesktopManager,
    target: &TargetSpec,
) -> Option<bool> {
    let hwnd = resolve(target).ok()?.hwnd;
    if !is_cloaked(hwnd) {
        return Some(false);
    }
    // SAFETY: `hwnd` is a live top-level handle this frame does not own; the call only reads its
    // desktop.
    let on_current = unsafe { manager.IsWindowOnCurrentVirtualDesktop(hwnd) }.ok()?;
    Some(!on_current.as_bool())
}

fn absent_app(app_pid: Option<u32>, app_name: &str) -> anyhow::Error {
    match app_pid.and_then(process_alive) {
        Some(true) => core::app_absent(app_name, core::AppAbsence::Windowless),
        Some(false) => core::app_absent(app_name, core::AppAbsence::Quit),
        None => core::app_absent(app_name, core::AppAbsence::Unreachable),
    }
}

/// Whether the process `pid` still exists: `Some(false)` only when the system says so.
pub(super) fn process_alive(pid: u32) -> Option<bool> {
    if pid == 0 {
        return Some(false);
    }
    let mut exit_code = 0u32;
    // SAFETY: no pointer crosses except the exit-code out-parameter, which points at live local
    // storage; the handle is closed before returning.
    unsafe {
        match OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) {
            Ok(process) => {
                let alive = GetExitCodeProcess(process, &raw mut exit_code).is_ok()
                    && exit_code == STILL_ACTIVE.0.cast_unsigned();
                let _ = CloseHandle(process);
                Some(alive)
            }
            Err(error) if WIN32_ERROR::from_error(&error) == Some(ERROR_INVALID_PARAMETER) => {
                Some(false)
            }
            Err(_) => None,
        }
    }
}

/// Resolve a stored window key to exactly the handle it names, or refuse: the key carries the
/// handle and its pid, and there is no fallback.
fn resolve_key_hwnd(app_name: &str, key: &WindowKey) -> anyhow::Result<HWND> {
    let Some((pid, hwnd)) = parse_key(key) else {
        return Err(core::surface_gone(app_name));
    };
    let alive =
        // SAFETY: `hwnd` is a plain handle value from the key; the call only tests it.
        unsafe { IsWindow(Some(hwnd)) }.as_bool() && pid_of(hwnd) == pid;
    if !alive {
        return Err(core::surface_gone(app_name));
    }
    Ok(hwnd)
}

/// The identity a [`WindowKey`] carries (`hwnd:<pid>:<handle>`), and the one place it is spelled.
/// Windows may recycle a handle after its window closes, so the pid is the guard.
fn window_key(hwnd: HWND, pid: u32) -> WindowKey {
    WindowKey::new(format!("hwnd:{pid}:{}", hwnd.0 as usize))
}

fn parse_key(key: &WindowKey) -> Option<(u32, HWND)> {
    let (pid, hwnd) = key.as_str().strip_prefix("hwnd:")?.split_once(':')?;
    let hwnd = hwnd.parse::<usize>().ok()?;
    Some((pid.parse().ok()?, HWND(hwnd as *mut std::ffi::c_void)))
}

pub(super) fn surface_geometry(target: &TargetSpec) -> anyhow::Result<SurfaceGeometry> {
    match target {
        TargetSpec::Screen => screen_geometry(),
        other => Ok(resolve(other)?.surface),
    }
}

pub(super) fn screen_geometry() -> anyhow::Result<SurfaceGeometry> {
    // SAFETY: four index-only calls with no out-pointers; a non-positive metric is refused below.
    unsafe {
        let (x, y) = (
            GetSystemMetrics(SM_XVIRTUALSCREEN),
            GetSystemMetrics(SM_YVIRTUALSCREEN),
        );
        let (width, height) = (
            GetSystemMetrics(SM_CXVIRTUALSCREEN),
            GetSystemMetrics(SM_CYVIRTUALSCREEN),
        );
        if width <= 0 || height <= 0 {
            return Err(core::taxonomy_error(
                core::ERR_DESKTOP_UNAVAILABLE,
                format!("{SECURE_DESKTOP_REASON} — there is no screen to describe"),
            ));
        }
        Ok(SurfaceGeometry {
            x: f64::from(x),
            y: f64::from(y),
            width: f64::from(width),
            height: f64::from(height),
        })
    }
}

pub(super) fn foreground_app_name() -> Option<String> {
    let hwnd = foreground()?;
    Some(app_name(pid_of(hwnd), &title_of(hwnd)))
}

/// The window under a point, owned by an app — what a coordinate click is checked against.
pub(super) fn window_at_point(x: i32, y: i32) -> Option<core::WindowAtPoint> {
    let hwnd = top_level_at(x, y)?;
    let pid = pid_of(hwnd);
    if pid == 0 {
        return None;
    }
    let title = title_of(hwnd);
    Some(core::WindowAtPoint {
        app_pid: Some(pid),
        app_name: app_name(pid, &title),
        title,
        frame: surface_of(hwnd).ok(),
    })
}

pub(super) fn top_level_at(x: i32, y: i32) -> Option<HWND> {
    // SAFETY: the point is passed by value; a null handle means no window there.
    let hwnd = unsafe { WindowFromPoint(POINT { x, y }) };
    if hwnd.0.is_null() {
        return None;
    }
    // SAFETY: `hwnd` is an OS handle this frame does not own, checked non-null above.
    let root = unsafe { GetAncestor(hwnd, GA_ROOT) };
    Some(if root.0.is_null() { hwnd } else { root })
}

pub(super) fn foreground() -> Option<HWND> {
    // SAFETY: no arguments and no out-pointer; a null handle is filtered out below.
    let hwnd = unsafe { GetForegroundWindow() };
    (!hwnd.0.is_null()).then_some(hwnd)
}

/// Refuse input aimed at a window not in front — typing or a click would land elsewhere.
pub(super) fn ensure_foreground(hwnd: HWND) -> anyhow::Result<()> {
    // SAFETY: no arguments; the handle is only compared, never dereferenced.
    if unsafe { GetForegroundWindow() } == hwnd {
        return Ok(());
    }
    let title = title_of(hwnd);
    Err(core::not_brought_forward(core::window_description(
        &app_name(pid_of(hwnd), &title),
        &title,
    )))
}

/// Bring a window to the foreground before input aimed at it. Best-effort: Windows may refuse
/// foreground changes for a background process, so every pinned action verifies with
/// [`ensure_foreground`].
pub(super) fn activate(hwnd: HWND) {
    // SAFETY: no arguments; the handle is only compared, never dereferenced.
    if unsafe { GetForegroundWindow() } == hwnd {
        return;
    }
    // A minimized window is restored first: SetForegroundWindow alone leaves it minimized.
    // SAFETY: `hwnd` is a live window handle the caller resolved; the results are ignored.
    unsafe {
        if IsIconic(hwnd).as_bool() {
            let _ = ShowWindow(hwnd, SW_RESTORE);
        }
        let _ = SetForegroundWindow(hwnd);
    }
    for _ in 0..FOREGROUND_RETRIES {
        // SAFETY: as above — a no-argument query whose result is only compared.
        if unsafe { GetForegroundWindow() } == hwnd {
            return;
        }
        std::thread::sleep(FOREGROUND_PAUSE);
    }
}

/// The two platform refusals actuation owes the caller, checked before any input or accessibility
/// action: the secure desktop and an elevated window. `hwnd` is the window the input lands on —
/// `None` is the desktop itself, which cannot be elevated.
pub(super) fn ensure_actuation_allowed(hwnd: Option<HWND>) -> anyhow::Result<()> {
    ensure_input_desktop()?;
    let Some(hwnd) = hwnd else {
        return Ok(());
    };
    if hwnd.0.is_null() || own_process_is_elevated() {
        return Ok(());
    }
    let pid = pid_of(hwnd);
    if is_own_process(pid) || !process_is_elevated(pid) {
        return Ok(());
    }
    let title = title_of(hwnd);
    let app = process_name(pid).unwrap_or_else(|| format!("pid {pid}"));
    Err(core::permission_denied(format!(
        "{} belongs to {app} (pid {pid}), which runs elevated — this non-elevated process cannot \
         send it input or drive its accessibility elements (Windows blocks both); {}ask the owner \
         to run that application without elevation",
        core::window_description("", &title),
        if super::super::capture_known_available() {
            "a capture of the window may still work — "
        } else {
            ""
        }
    )))
}

/// Refuse an accessibility ACTION aimed at a window of mahbot itself. UI Automation answers a call
/// addressed to our own process in-process, and this backend has no path onto the interface thread
/// the dashboard owns, so such an action can freeze it or abort the process. Listing, reading and
/// capturing our own windows are unaffected.
pub(super) fn ensure_not_own_window(hwnd: HWND) -> anyhow::Result<()> {
    if !is_own_process(pid_of(hwnd)) {
        return Ok(());
    }
    let title = title_of(hwnd);
    Err(core::taxonomy_error(
        core::ERR_SELF_TARGET,
        format!(
            "{} belongs to mahbot itself: this process cannot drive its own accessibility elements \
             safely, because a same-process element action is answered in-process and there is no \
             way onto the interface thread — it could freeze the dashboard or kill the service, so \
             it is refused instead. Our windows stay listed, readable and capturable, and \
             coordinate input still reaches them",
            core::window_description("", &title)
        ),
    ))
}

fn ensure_input_desktop() -> anyhow::Result<()> {
    let desktop =
        // SAFETY: no out-pointer; the returned desktop handle is owned by this function and closed
        // below.
        unsafe { OpenInputDesktop(DESKTOP_CONTROL_FLAGS::default(), false, DESKTOP_READOBJECTS) };
    let Ok(desktop) = desktop else {
        return Err(secure_desktop_error());
    };
    let mut name = [0u16; 64];
    // SAFETY: the object is the live desktop handle from above, only queried here; `name` is a live
    // `[u16; 64]` local whose own byte length is the cap.
    let read = unsafe {
        GetUserObjectInformationW(
            windows::Win32::Foundation::HANDLE(desktop.0),
            UOI_NAME,
            Some(name.as_mut_ptr().cast()),
            (name.len() * 2) as u32,
            None,
        )
    };
    // SAFETY: `desktop` came from `OpenInputDesktop` above, was only queried since, and is released
    // here exactly once.
    unsafe {
        let _ = CloseDesktop(desktop);
    }
    if read.is_err() {
        return Err(secure_desktop_error());
    }
    let end = name.iter().position(|c| *c == 0).unwrap_or(name.len());
    if String::from_utf16_lossy(&name[..end]).eq_ignore_ascii_case("Default") {
        return Ok(());
    }
    Err(secure_desktop_error())
}

/// A session without an interactive desktop, named once for every Windows refusal.
pub(super) const SECURE_DESKTOP_REASON: &str = "the UAC secure desktop, the lock screen or a \
     non-interactive session owns the desktop";

fn secure_desktop_error() -> anyhow::Error {
    core::taxonomy_error(
        core::ERR_DESKTOP_UNAVAILABLE,
        format!(
            "{SECURE_DESKTOP_REASON} — nothing can be read or actuated there; ask the owner to return to their desktop"
        ),
    )
}

fn own_process_is_elevated() -> bool {
    static OWN: OnceLock<bool> = OnceLock::new();
    // SAFETY: the only unsafe call is `GetCurrentProcessId`, which takes no arguments and cannot
    // fail.
    *OWN.get_or_init(|| unsafe { process_is_elevated(GetCurrentProcessId()) })
}

fn process_is_elevated(pid: u32) -> bool {
    // SAFETY: every handle here is the OS's own return, checked or closed in this function —
    // `token` is only read after `OpenProcessToken` succeeded — and `GetTokenInformation` fills a
    // live `TOKEN_ELEVATION` whose byte count is `size_of` of that same type.
    unsafe {
        let Ok(process) = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) else {
            return false;
        };
        let mut token = HANDLE::default();
        let opened = OpenProcessToken(process, TOKEN_QUERY, &raw mut token).is_ok();
        let _ = CloseHandle(process);
        if !opened {
            return false;
        }
        let mut elevation = TOKEN_ELEVATION::default();
        let mut size = 0u32;
        let read = GetTokenInformation(
            token,
            TokenElevation,
            Some(std::ptr::from_mut(&mut elevation).cast()),
            std::mem::size_of::<TOKEN_ELEVATION>() as u32,
            &raw mut size,
        )
        .is_ok();
        let _ = CloseHandle(token);
        read && elevation.TokenIsElevated != 0
    }
}

struct Enumerated {
    hwnd: HWND,
    pid: u32,
    app_name: String,
    title: String,
    active: bool,
    surface: anyhow::Result<SurfaceGeometry>,
}

pub(super) fn list_apps() -> AppListing {
    AppListing {
        apps: apps_of(&top_level_windows()),
        frontmost: foreground_app_name(),
    }
}

fn apps_of(windows: &[Enumerated]) -> Vec<AppInfo> {
    let mut apps: Vec<AppInfo> = Vec::new();
    for win in windows {
        // Name as well as pid: one host process (a UWP frame host) serves several apps.
        if apps
            .iter()
            .any(|a| a.pid == Some(win.pid) && a.name.eq_ignore_ascii_case(&win.app_name))
        {
            continue;
        }
        apps.push(AppInfo {
            pid: Some(win.pid),
            name: win.app_name.clone(),
        });
    }
    apps
}

/// Top-level windows, optionally narrowed to one application's. A window whose frame cannot be read
/// is not listed, but the application that lost one is, through [`WindowListing::unread`].
struct LostFrames {
    app_name: String,
    count: usize,
    first_error: String,
}

pub(super) fn list_windows(app: Option<&AppInfo>) -> WindowListing {
    let windows = match app {
        Some(app) => app_windows(app.pid, &app.name),
        None => top_level_windows(),
    };
    let mut listing = WindowListing::default();
    let mut lost: Vec<LostFrames> = Vec::new();
    listing.frontmost = foreground_app_name();
    // In an all-applications listing only the foreground window is marked; a single-application
    // listing asks that application's own thread instead.
    let focused_of_app = if app.is_some() {
        marked_window_of(&windows)
    } else {
        None
    };
    for win in windows {
        let surface = match win.surface {
            Ok(surface) => surface,
            Err(error) => {
                match lost
                    .iter_mut()
                    .find(|entry| entry.app_name.eq_ignore_ascii_case(&win.app_name))
                {
                    Some(entry) => entry.count += 1,
                    None => lost.push(LostFrames {
                        app_name: win.app_name.clone(),
                        count: 1,
                        first_error: format!("{error:#}"),
                    }),
                }
                continue;
            }
        };
        let rank = Some(listing.windows.len() + 1);
        listing.windows.push(WindowInfo {
            app_pid: Some(win.pid),
            app_name: win.app_name,
            title: win.title,
            key: window_key(win.hwnd, win.pid),
            surface,
            focused: match focused_of_app {
                Some(focused) => focused == win.hwnd,
                None => win.active,
            },
            rank,
        });
    }
    listing.order = core::WindowOrder::All;
    listing.unread = lost
        .into_iter()
        .map(|entry| UnreadWindows {
            app_name: entry.app_name,
            reason: format!(
                "{} {} no readable frame (first error: {})",
                entry.count,
                if entry.count == 1 {
                    "window has"
                } else {
                    "windows have"
                },
                entry.first_error
            ),
        })
        .collect();
    listing
}

pub(super) fn window_info(target: &TargetSpec) -> anyhow::Result<WindowInfo> {
    let resolved = resolve(target)?;
    Ok(WindowInfo {
        app_pid: Some(resolved.pid),
        app_name: resolved.app_name,
        title: resolved.title,
        key: window_key(resolved.hwnd, resolved.pid),
        surface: resolved.surface,
        focused: false,
        rank: None,
    })
}

/// The window a single-application listing marks `[focused]`: the application's own active window,
/// else its foreground one. `None` only when it has no listed window at all.
fn marked_window_of(windows: &[Enumerated]) -> Option<HWND> {
    let first = windows.first()?;
    active_window_of_application(first.hwnd)
        // An untitled or tool window is filtered out, and a mark on a filtered window goes with it.
        .filter(|hwnd| windows.iter().any(|win| win.hwnd == *hwnd))
        .or_else(|| windows.iter().find(|win| win.active).map(|win| win.hwnd))
}

/// The `a` id's window: the marked one if a mark could be placed, else the frontmost listed.
fn app_window(windows: &[Enumerated]) -> Option<HWND> {
    marked_window_of(windows).or_else(|| windows.first().map(|win| win.hwnd))
}

/// The window an application holds as active in its own input queue: the one way to name a
/// background application's focused window.
fn active_window_of_application(hwnd: HWND) -> Option<HWND> {
    // SAFETY: no out-pointer beyond the structure below, which the call fills; the call only reads
    // the thread's state.
    let thread = unsafe { GetWindowThreadProcessId(hwnd, None) };
    if thread == 0 {
        return None;
    }
    let mut info = GUITHREADINFO {
        cbSize: std::mem::size_of::<GUITHREADINFO>() as u32,
        ..Default::default()
    };
    // SAFETY: `info` is a live structure of the size its `cbSize` states, the shape this call
    // writes.
    unsafe { GetGUIThreadInfo(thread, &raw mut info) }.ok()?;
    (!info.hwndActive.0.is_null()).then_some(info.hwndActive)
}

/// The running application a launch named: a top-level window whose application name or title
/// matches the requested name (a `.exe` suffix ignored), so the identity returned is the one
/// window resolution uses rather than the caller's spelling.
pub(super) fn find_launched_app(name: &str) -> Option<AppInfo> {
    let wanted = name.trim();
    let stem = wanted
        .strip_suffix(".exe")
        .or_else(|| wanted.strip_suffix(".EXE"))
        .unwrap_or(wanted);
    let windows = top_level_windows();
    let matched = windows
        .iter()
        .find(|win| {
            win.app_name.eq_ignore_ascii_case(wanted) || win.app_name.eq_ignore_ascii_case(stem)
        })
        .or_else(|| {
            windows.iter().find(|win| {
                win.title.eq_ignore_ascii_case(wanted) || win.title.eq_ignore_ascii_case(stem)
            })
        })?;
    Some(AppInfo {
        pid: Some(matched.pid),
        name: matched.app_name.clone(),
    })
}

fn app_windows(pid: Option<u32>, app_name: &str) -> Vec<Enumerated> {
    top_level_windows()
        .into_iter()
        .filter(|win| match pid {
            Some(pid) => {
                win.pid == pid
                    && (app_name.is_empty() || win.app_name.eq_ignore_ascii_case(app_name))
            }
            None => win.app_name.eq_ignore_ascii_case(app_name),
        })
        .collect()
}

/// All top-level application windows, front to back, plus the foreground window when the filter
/// would hide it. Visible and titled, which tells an application window from the helper windows
/// every toolkit leaves around; cloaked windows have no pixels.
fn top_level_windows() -> Vec<Enumerated> {
    let mut handles: Vec<HWND> = Vec::new();
    // SAFETY: `handles` is a live local that outlives this synchronous enumeration, and
    // `collect_window` receives its address through the `LPARAM`.
    unsafe {
        let _ = EnumWindows(
            Some(collect_window),
            LPARAM(std::ptr::from_mut(&mut handles).cast::<std::ffi::c_void>() as isize),
        );
    }
    // SAFETY: no arguments and no out-pointer.
    let foreground = unsafe { GetForegroundWindow() };
    let mut windows: Vec<Enumerated> = handles
        .into_iter()
        .filter(|hwnd| is_application_window(*hwnd))
        .map(|hwnd| enumerate(hwnd, foreground))
        .collect();
    if foreground_joins_listing(&windows, foreground) {
        windows.insert(0, enumerate(foreground, foreground));
    }
    windows
}

/// Whether the foreground window was filtered out yet must still join the listing.
fn foreground_joins_listing(windows: &[Enumerated], foreground: HWND) -> bool {
    if foreground.0.is_null() || windows.iter().any(|win| win.hwnd == foreground) {
        return false;
    }
    // SAFETY: `foreground` is an OS handle and visibility is a query with no pointer.
    unsafe { IsWindowVisible(foreground) }.as_bool() && !is_cloaked(foreground)
}

fn enumerate(hwnd: HWND, foreground: HWND) -> Enumerated {
    let pid = pid_of(hwnd);
    let title = title_of(hwnd);
    Enumerated {
        hwnd,
        pid,
        app_name: app_name(pid, &title),
        title,
        active: hwnd == foreground,
        surface: surface_of(hwnd),
    }
}

/// An application's display name. UWP and WinUI apps are hosted by `ApplicationFrameHost.exe`, one
/// process for several apps, so the window's own title is the app there; a title change makes a
/// stored `a` target stale.
fn app_name(pid: u32, title: &str) -> String {
    match process_name(pid) {
        Some(stem) if stem.eq_ignore_ascii_case("ApplicationFrameHost") && !title.is_empty() => {
            title.to_string()
        }
        Some(stem) => stem,
        None => format!("pid {pid}"),
    }
}

// SAFETY: only ever installed as `EnumWindows`' callback, whose `lparam` this module sets to the
// address of its own `Vec<HWND>`.
unsafe extern "system" fn collect_window(hwnd: HWND, lparam: LPARAM) -> BOOL {
    // Always continue: a `FALSE` here would make `EnumWindows` report an error.
    // SAFETY: `lparam` is that `&mut Vec<HWND>`, still live and exclusively reachable here.
    let handles = unsafe { &mut *(lparam.0 as *mut Vec<HWND>) };
    handles.push(hwnd);
    BOOL(1)
}

fn is_application_window(hwnd: HWND) -> bool {
    // SAFETY: no out-pointers in the group; `hwnd` is a handle enumeration just reported.
    unsafe {
        if !IsWindowVisible(hwnd).as_bool() || GetWindowTextLengthW(hwnd) == 0 {
            return false;
        }
        let ex_style = GetWindowLongW(hwnd, GWL_EXSTYLE) as u32;
        if ex_style & WS_EX_TOOLWINDOW.0 != 0 {
            return false;
        }
        !is_cloaked(hwnd)
    }
}

fn is_cloaked(hwnd: HWND) -> bool {
    let mut cloaked = 0u32;
    // SAFETY: `cloaked` is a live `u32` local and the byte count is `size_of` of that same type.
    let queried = unsafe {
        DwmGetWindowAttribute(
            hwnd,
            DWMWA_CLOAKED,
            std::ptr::from_mut(&mut cloaked).cast(),
            std::mem::size_of::<u32>() as u32,
        )
    };
    queried.is_ok() && cloaked != 0
}

/// A window's surface in physical pixels: the visible frame without the invisible resize border
/// (`DWMWA_EXTENDED_FRAME_BOUNDS`), falling back to `GetWindowRect`.
fn surface_of(hwnd: HWND) -> anyhow::Result<SurfaceGeometry> {
    let mut rect = RECT::default();
    // SAFETY: `rect` is a live `RECT` local and the byte count is `size_of` of that same type.
    let frame = unsafe {
        DwmGetWindowAttribute(
            hwnd,
            DWMWA_EXTENDED_FRAME_BOUNDS,
            std::ptr::from_mut(&mut rect).cast(),
            std::mem::size_of::<RECT>() as u32,
        )
    };
    if frame.is_err() {
        return window_rect(hwnd);
    }
    Ok(geometry(rect))
}

pub(super) fn window_rect(hwnd: HWND) -> anyhow::Result<SurfaceGeometry> {
    let mut rect = RECT::default();
    // SAFETY: `rect` is a live local of exactly the type the call fills.
    unsafe { GetWindowRect(hwnd, &raw mut rect) }.map_err(|e| {
        core::not_matched(format!(
            "window is gone or has no frame ({e}) — re-enumerate windows"
        ))
    })?;
    Ok(geometry(rect))
}

pub(super) fn geometry(rect: RECT) -> SurfaceGeometry {
    SurfaceGeometry {
        x: f64::from(rect.left),
        y: f64::from(rect.top),
        width: f64::from(rect.right - rect.left),
        height: f64::from(rect.bottom - rect.top),
    }
}

/// Everything the caller needs about one window, refusing a minimized one: its frame sits
/// off-screen and its capture is black.
fn describe(hwnd: HWND) -> anyhow::Result<TargetWindow> {
    let pid = pid_of(hwnd);
    let title = title_of(hwnd);
    // A handle that vanished since resolution answers FALSE, which reads as "not minimized".
    // SAFETY: one handle argument and no out-pointer.
    if unsafe { IsIconic(hwnd) }.as_bool() {
        return Err(core::minimized_window(&title));
    }
    Ok(TargetWindow {
        hwnd,
        pid,
        app_name: app_name(pid, &title),
        title,
        surface: surface_of(hwnd)?,
    })
}

fn pid_of(hwnd: HWND) -> u32 {
    let mut pid = 0u32;
    // SAFETY: `pid` is a live `u32` local the call fills in place.
    unsafe {
        GetWindowThreadProcessId(hwnd, Some(&raw mut pid));
    }
    pid
}

fn is_own_process(pid: u32) -> bool {
    // SAFETY: `GetCurrentProcessId` takes no arguments and has no failure mode.
    pid != 0 && pid == unsafe { GetCurrentProcessId() }
}

fn title_of(hwnd: HWND) -> String {
    core::cap_label(&title_text(hwnd))
}

/// A window's title as read — bounded by a product-sized buffer, never by what the window reports,
/// so a document-length title is not materialised. `observe` keeps it through
/// [`core::Truncation::keep_name`], which counts a cut title in the observation header.
pub(super) fn title_text(hwnd: HWND) -> String {
    // SAFETY: one handle argument, no out-pointer.
    let length = unsafe { GetWindowTextLengthW(hwnd) };
    if length <= 0 {
        return String::new();
    }
    // The reported length decides how much is ASKED FOR, never how much is allocated.
    let wanted = core::MAX_NAME_CHARS * 2 + 2;
    let mut buffer = vec![0u16; (length as usize).min(wanted) + 1];
    // SAFETY: `buffer` is alive here and the binding passes its own length as the cap.
    let written = unsafe { GetWindowTextW(hwnd, &mut buffer) };
    String::from_utf16_lossy(&buffer[..written.max(0) as usize])
}

fn process_name(pid: u32) -> Option<String> {
    if pid == 0 {
        return None;
    }
    let mut path = vec![0u16; 1024];
    let mut length = u32::try_from(path.len()).ok()?;
    // SAFETY: `process` is the checked handle from `.ok()?` and is closed before returning; `path`
    // is a live 1024-unit buffer whose own length is passed as the cap, and `length` is a local
    // in/out count the call keeps within it.
    unsafe {
        let process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid).ok()?;
        let queried = QueryFullProcessImageNameW(
            process,
            PROCESS_NAME_WIN32,
            windows::core::PWSTR(path.as_mut_ptr()),
            &raw mut length,
        );
        let _ = CloseHandle(process);
        queried.ok()?;
    }
    let full = String::from_utf16_lossy(&path[..length as usize]);
    let name = std::path::Path::new(&full)
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())?;
    if name.is_empty() { None } else { Some(name) }
}
