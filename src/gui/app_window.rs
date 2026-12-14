//! The dashboard's window where the product has one: a close HIDES it on the platforms whose window
//! is the app's own, and the way back is the tray icon or a second launch, which also asks whether
//! the platform let it happen ([`raise`]). A second launch is a second process answered by the
//! instance lock; only a bundled copy could be reopened, and that raises nothing, because the
//! platform cannot tell the click from a launch that asked to reopen (see `crate::shutdown`).
//!
//! The shape stays the platform's: macOS hides the strip ([`opened`]), Windows rounds a frameless
//! window's corners, Linux keeps the platform's frame, where a close ends the product — so nothing
//! is hidden and the flag stays false.
//!
//! A hidden window still runs everything behind it; only animation stops (see [`hidden`]).
use std::sync::atomic::{AtomicBool, Ordering};

use iced::Task;
use iced::window;
// The window calls a raise is built from.
#[cfg(any(target_os = "linux", target_os = "macos", target_os = "windows"))]
use super::Message;
// AppKit, where the chrome is the app's to hide.
#[cfg(target_os = "macos")]
use objc2::{MainThreadMarker, rc::Retained};
#[cfg(target_os = "macos")]
use objc2_app_kit::{NSApplication, NSWindow};

/// Foreground-change attempts; a refusal is common while another window has it.
#[cfg(target_os = "windows")]
const FOREGROUND_RETRIES: usize = 5;
/// Pause between attempts: long enough to land, short enough not to look hung.
#[cfg(target_os = "windows")]
const FOREGROUND_PAUSE: std::time::Duration = std::time::Duration::from_millis(20);
/// How often and how long `_NET_ACTIVE_WINDOW` is read.
#[cfg(target_os = "linux")]
const ACTIVE_POLL: std::time::Duration = std::time::Duration::from_millis(25);
#[cfg(target_os = "linux")]
const ACTIVE_WAIT: std::time::Duration = std::time::Duration::from_millis(500);

static HIDDEN: AtomicBool = AtomicBool::new(false);

/// Whether the window is hidden; redraw-re-arming animations stop.
pub(crate) fn hidden() -> bool {
    HIDDEN.load(Ordering::Relaxed)
}

/// Set the flag: hiding and showing do it first, as do a hidden updater restart and a login start.
pub fn set_hidden(hidden: bool) {
    HIDDEN.store(hidden, Ordering::Relaxed);
}

/// Everything behind it keeps running; the platform hides it with its state, so [`raise`] restores
/// the same size, position, page and state.
#[cfg(any(target_os = "macos", target_os = "windows"))]
pub(crate) fn hide() -> Task<Message> {
    set_hidden(true);
    window::latest().and_then(|id| window::set_mode(id, window::Mode::Hidden))
}

/// Bring the window forward, saying whether the platform let it happen: a launch that cannot be
/// raised must say so. Only from the dashboard's `update`, on the main thread — AppKit is used
/// there.
pub(crate) fn raise() -> Task<Result<(), String>> {
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    set_hidden(false);
    // AppKit's activation runs here, on the main thread; only its answer enters the task.
    #[cfg(target_os = "macos")]
    let activated = bring_forward();
    window::latest().then(move |window| match window {
        None => Task::done(Err("the interface has no window".to_string())),
        // `then` may run its closure twice, so the answer is cloned.
        #[cfg(target_os = "macos")]
        Some(id) => raise_here(id, activated.clone()),
        #[cfg(not(target_os = "macos"))]
        Some(id) => raise_here(id),
    })
}

/// The platform's own raise, answering for what the window manager did.
#[cfg(target_os = "macos")]
fn raise_here(id: window::Id, activated: Result<(), String>) -> Task<Result<(), String>> {
    // The mode change shows the window; [`bring_forward`] already activated the app and lifted it.
    // `chain`, not `map`: a window effect has no output, so a mapped closure would never run.
    window::set_mode(id, window::Mode::Windowed).chain(Task::done(activated))
}

#[cfg(target_os = "windows")]
fn raise_here(id: window::Id) -> Task<Result<(), String>> {
    window::set_mode(id, window::Mode::Windowed)
        // A minimized window ignores a foreground change: restore first.
        .chain(window::minimize(id, false))
        .chain(window::raw_id::<Message>(id))
        .then(|raw| Task::perform(foreground(raw), std::convert::identity))
}

#[cfg(target_os = "linux")]
fn raise_here(id: window::Id) -> Task<Result<(), String>> {
    // A Wayland compositor cannot raise another client's window.
    if crate::util::display_server::wayland() {
        return Task::done(Err(
            "a Wayland session cannot raise an existing window".to_string()
        ));
    }
    window::minimize(id, false)
        .chain(window::raw_id::<Message>(id))
        .then(|window| Task::perform(confirm_active(window), std::convert::identity))
}

#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
fn raise_here(_id: window::Id) -> Task<Result<(), String>> {
    Task::done(Err(
        "this platform has no window to bring forward".to_string()
    ))
}

/// Ask Windows to put the window in front, and report whether it agreed.
///
/// Only the foreground's owner, or one granted it with `AllowSetForegroundWindow`, may raise a
/// window (see `db::ipc` for the grant).
#[cfg(target_os = "windows")]
async fn foreground(raw: u64) -> Result<(), String> {
    use windows_sys::Win32::Foundation::HWND;
    use windows_sys::Win32::UI::WindowsAndMessaging::SetForegroundWindow;

    // The cast is per attempt: a raw pointer across the pause would make this future `!Send`.
    for attempt in 0..FOREGROUND_RETRIES {
        // SAFETY: `raw` is the live dashboard window's handle; a refusal reads `0`.
        if unsafe { SetForegroundWindow(raw as HWND) } != 0 {
            return Ok(());
        }
        // No pause after the last attempt.
        if attempt + 1 < FOREGROUND_RETRIES {
            tokio::time::sleep(FOREGROUND_PAUSE).await;
        }
    }
    Err("Windows did not let the window come to the front".to_string())
}

/// Ask the X11 window manager whether it brought the window forward.
///
/// `minimize(id, false)` sends `_NET_ACTIVE_WINDOW` and de-iconifies: winit's focus request gives
/// up on a minimized window, and an X11 client cannot raise itself.
#[cfg(target_os = "linux")]
async fn confirm_active(window: u64) -> Result<(), String> {
    use x11rb::connection::Connection as _;
    use x11rb::protocol::xproto::{AtomEnum, ConnectionExt as _};

    let Ok(handle) = u32::try_from(window) else {
        return Err("the window's X11 handle is unknown".to_string());
    };
    if handle == 0 {
        return Err("the window's X11 handle is unknown".to_string());
    }
    let Ok((conn, screen_num)) = x11rb::connect(None) else {
        return Err("the X11 connection could not be opened".to_string());
    };
    let Some(screen) = conn.setup().roots.get(screen_num) else {
        return Err("the X11 connection has no screen".to_string());
    };
    let root = screen.root;
    let Ok(active) = conn.intern_atom(false, b"_NET_ACTIVE_WINDOW") else {
        return Err("the window manager did not bring the window forward".to_string());
    };
    let Ok(active) = active.reply() else {
        return Err("the window manager did not bring the window forward".to_string());
    };
    let deadline = std::time::Instant::now() + ACTIVE_WAIT;
    loop {
        let reply = conn.get_property(false, root, active.atom, AtomEnum::WINDOW, 0, 1);
        let current = reply
            .ok()
            .and_then(|cookie| cookie.reply().ok())
            .and_then(|reply| reply.value32().and_then(|mut values| values.next()));
        if current == Some(handle) {
            return Ok(());
        }
        if std::time::Instant::now() >= deadline {
            return Err("the window manager did not bring the window forward".to_string());
        }
        tokio::time::sleep(ACTIVE_POLL).await;
    }
}

/// iced creates the window hidden (`main`), so what AppKit adds goes in before anything is shown,
/// leaving the platform's corners as its only shape.
///
/// The only thing that puts a fresh window up: `Opened` is subscribed before creation. A missing
/// strip costs only the strip.
#[cfg(target_os = "macos")]
pub(crate) fn opened() -> Task<Message> {
    hide_title_strip();
    if hidden() {
        Task::none()
    } else {
        raise().discard()
    }
}

/// The three buttons, the separator and the strip's own drag. The strip draws nothing and clicks
/// reach the content, but AppKit still moves the window on a drag there.
#[cfg(target_os = "macos")]
fn hide_title_strip() {
    use objc2_app_kit::{NSTitlebarSeparatorStyle, NSWindowButton};

    // AppKit runs on the main thread, where update runs.
    let Some(marker) = MainThreadMarker::new() else {
        tracing::warn!(
            "the window's title strip is left as it is: AppKit is not used on the main thread"
        );
        return;
    };
    let Some(window) = dashboard_window(marker) else {
        tracing::warn!(
            "the window's title strip is left as it is: the dashboard's window was not found"
        );
        return;
    };
    for button in [
        NSWindowButton::CloseButton,
        NSWindowButton::MiniaturizeButton,
        NSWindowButton::ZoomButton,
    ] {
        if let Some(button) = window.standardWindowButton(button) {
            button.setHidden(true);
        }
    }
    window.setTitlebarSeparatorStyle(NSTitlebarSeparatorStyle::None);
    // No press over the strip moves the window; the app's drags still do.
    window.setMovable(false);
}

/// The process's only miniaturizable window: the status item's and AppKit's tooltip windows cannot
/// be minimized.
#[cfg(target_os = "macos")]
fn dashboard_window(marker: MainThreadMarker) -> Option<Retained<NSWindow>> {
    NSApplication::sharedApplication(marker)
        .windows()
        .iter()
        .find(|window| window.isMiniaturizable())
}

/// Activate the application and bring its window forward, saying whether AppKit allowed it. Runs on
/// the main thread, where [`raise`] calls it.
#[cfg(target_os = "macos")]
fn bring_forward() -> Result<(), String> {
    use objc2_app_kit::{NSApplicationActivationOptions, NSRunningApplication};

    let Some(marker) = MainThreadMarker::new() else {
        // Unreachable from `raise`; off the main thread nothing can activate, so the launch is
        // told.
        tracing::warn!("the window cannot be activated: AppKit is not used on the main thread");
        return Err("the application could not be activated".to_string());
    };
    let app = NSApplication::sharedApplication(marker);
    let window = dashboard_window(marker);
    // An app hidden with ⌘H stays hidden for an activation request, so unhide here rather than
    // leave it to a reopen.
    app.unhide(None);
    // The platform's own answer, where `activateWithOptions` only reports that the request was
    // sent: macOS 14 refuses self-activation while another app is in front.
    let current = NSRunningApplication::currentApplication();
    let activated = current.activateFromApplication_options(
        &current,
        NSApplicationActivationOptions::ActivateAllWindows,
    );
    if let Some(window) = window {
        window.deminiaturize(None);
    }
    if activated {
        Ok(())
    } else {
        Err("macOS did not let the application come to the front".to_string())
    }
}
