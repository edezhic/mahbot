//! The dashboard's window on every desktop platform where the product has one: a close HIDES it
//! on the platforms whose window is the app's own and the product keeps running, so the way back is
//! the tray icon (see `crate::window_requests`) and a second launch of the product — the one route
//! that also asks whether the platform let it happen ([`raise`]). A double click on the product's
//! own file is a second launch too: the product ships as a bare binary, so the system starts a
//! second process and the instance lock answers it. Only a *bundled* copy could be reopened instead
//! — a Dock click or `open -a` — and that still raises nothing, because the platform cannot tell
//! the click from a launch that asked to reopen (see `crate::shutdown`).
//!
//! The window's shape stays the platform's: macOS keeps the system's titled window with its
//! whole title strip hidden (see [`opened`]), Windows asks the system to round the corners of a
//! frameless window (`main`), and Linux keeps the platform's frame — where a close ends the
//! product, so nothing is ever hidden and the flag below stays false.
//!
//! A hidden window still runs everything behind it — agents, pipeline, channels — and what they
//! change lands in its state, so what comes back is current. What stops is the animation: every
//! animation that would re-arm its own redraw reads [`hidden`].
use std::sync::atomic::{AtomicBool, Ordering};

use iced::Task;
use iced::window;
// The window calls a raise is built from: every desktop platform here has one.
#[cfg(any(target_os = "linux", target_os = "macos", target_os = "windows"))]
use super::Message;
// AppKit, where the window's own chrome is the app's to hide.
#[cfg(target_os = "macos")]
use objc2::{MainThreadMarker, rc::Retained};
#[cfg(target_os = "macos")]
use objc2_app_kit::{NSApplication, NSWindow};

/// How long Windows is given to accept a foreground change, and how often it is retried: the
/// change is applied asynchronously and a refusal is common while another window owns the
/// foreground, so a raise asks a few times before it reports the platform's answer.
#[cfg(target_os = "windows")]
const FOREGROUND_RETRIES: usize = 5;
/// The pause between those attempts: long enough for the foreground change to land, short enough
/// that a launch reporting a refusal does not look hung.
#[cfg(target_os = "windows")]
const FOREGROUND_PAUSE: std::time::Duration = std::time::Duration::from_millis(20);
/// How long Linux waits for the window manager to publish our window as the active one, and how
/// often the root's `_NET_ACTIVE_WINDOW` is read: a compositor applies an activation request on its
/// own schedule, and past this it is not going to.
#[cfg(target_os = "linux")]
const ACTIVE_POLL: std::time::Duration = std::time::Duration::from_millis(25);
#[cfg(target_os = "linux")]
const ACTIVE_WAIT: std::time::Duration = std::time::Duration::from_millis(500);

static HIDDEN: AtomicBool = AtomicBool::new(false);

/// Whether the dashboard's window is hidden: every animation that would re-arm its own redraw stops
/// while this is true.
pub(crate) fn hidden() -> bool {
    HIDDEN.load(Ordering::Relaxed)
}

/// Set the hidden flag — what hiding and showing the window do before they touch it, and what a
/// launch the updater restarted hidden, and a login start, start with (see `main`).
pub fn set_hidden(hidden: bool) {
    HIDDEN.store(hidden, Ordering::Relaxed);
}

/// Everything behind it keeps running, the window is hidden the way the platform hides one (its
/// window state is kept), and the same size, position, page and state come back when [`raise`]
/// brings it up.
#[cfg(any(target_os = "macos", target_os = "windows"))]
pub(crate) fn hide() -> Task<Message> {
    set_hidden(true);
    window::latest().and_then(|id| window::set_mode(id, window::Mode::Hidden))
}

/// Bring the window forward — out of the hidden state, restored from minimized, in front — and say
/// whether the platform let it happen. A launch that cannot be raised must say so rather than
/// claim a window the owner cannot see.
///
/// Called for a window that has never been drawn too: the one a launch just created, and the launch
/// the updater restarted hidden. It must be called from the dashboard's `update`, on the main
/// thread: AppKit is used there, and the task below is polled on a worker thread.
pub(crate) fn raise() -> Task<Result<(), String>> {
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    set_hidden(false);
    // The activation AppKit needs happens here, on the main thread, and only its answer is carried
    // into the task: a call made from inside the task would run where AppKit cannot be used.
    #[cfg(target_os = "macos")]
    let activated = bring_forward();
    window::latest().then(move |window| match window {
        None => Task::done(Err("the interface has no window".to_string())),
        // `then` may run its closure more than once, so the answer is cloned rather than moved.
        #[cfg(target_os = "macos")]
        Some(id) => raise_here(id, activated.clone()),
        #[cfg(not(target_os = "macos"))]
        Some(id) => raise_here(id),
    })
}

/// The platform's own raise. Each one answers for what its window manager actually did, because a
/// request the platform refused is the one thing a launch must not report as a window coming up.
#[cfg(target_os = "macos")]
fn raise_here(id: window::Id, activated: Result<(), String>) -> Task<Result<(), String>> {
    // Showing the window itself is the mode change; the application was already activated and the
    // window lifted out of the minimized state by [`bring_forward`]. `chain`, not `map`: a window
    // effect produces no output of its own, so a mapped closure would never run and the launch
    // waiting for an answer would never get one.
    window::set_mode(id, window::Mode::Windowed).chain(Task::done(activated))
}

#[cfg(target_os = "windows")]
fn raise_here(id: window::Id) -> Task<Result<(), String>> {
    window::set_mode(id, window::Mode::Windowed)
        // A minimized window ignores a foreground change, so the restore comes first.
        .chain(window::minimize(id, false))
        .chain(window::raw_id::<Message>(id))
        .then(|raw| Task::perform(foreground(raw), std::convert::identity))
}

#[cfg(target_os = "linux")]
fn raise_here(id: window::Id) -> Task<Result<(), String>> {
    // A Wayland compositor has no way to raise another client's window: asking for it would be a
    // claim the platform cannot honour.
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
/// Windows only lets the process that owns the foreground — or one the owner just granted it to
/// with `AllowSetForegroundWindow` — raise a window; that is why a launch grants the right to the
/// running instance before asking it to raise (see `db::ipc`), and why a refusal here is the
/// platform's answer rather than a failure of this call.
///
/// Asynchronous for its pauses alone: a refusal is common while another window owns the
/// foreground, and waiting it out must not hold a runtime thread.
#[cfg(target_os = "windows")]
async fn foreground(raw: u64) -> Result<(), String> {
    use windows_sys::Win32::Foundation::HWND;
    use windows_sys::Win32::UI::WindowsAndMessaging::SetForegroundWindow;

    // iced hands the handle back as a `u64`, and winit's own conversion into that `u64` is a
    // handle-to-`u64` cast. The cast is made per attempt rather than once: a raw pointer held
    // across the pause below would make this future `!Send`.
    for attempt in 0..FOREGROUND_RETRIES {
        // SAFETY: `raw` is the live dashboard window's own handle, and a refused foreground
        // change is the `0` this reads.
        if unsafe { SetForegroundWindow(raw as HWND) } != 0 {
            return Ok(());
        }
        // No pause after the last attempt: it would delay the refusal for nothing.
        if attempt + 1 < FOREGROUND_RETRIES {
            tokio::time::sleep(FOREGROUND_PAUSE).await;
        }
    }
    Err("Windows did not let the window come to the front".to_string())
}

/// Ask the X11 window manager whether it brought the window forward, and report its answer.
///
/// `minimize(id, false)` is what sends `_NET_ACTIVE_WINDOW` (and de-iconifies the window): winit's
/// own focus request gives up on a minimized window, and an X11 client cannot raise itself. The
/// root's `_NET_ACTIVE_WINDOW` property is then the window manager's own answer to whether it
/// obeyed, which is the only claim this can honestly make.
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

/// iced creates the window hidden (`main`), so no strip is ever drawn: what AppKit adds over the
/// top goes before anything is shown, and the platform's own corners and shadow are the only
/// shape the window has.
///
/// The only thing that puts a fresh window up — `Opened` is subscribed before the window is
/// created, so the event cannot be missed — and a strip that cannot be found costs only the
/// strip: the window is shown either way. No launch is waiting on a window that has just been
/// created, so the platform's answer is dropped.
#[cfg(target_os = "macos")]
pub(crate) fn opened() -> Task<Message> {
    hide_title_strip();
    if hidden() {
        Task::none()
    } else {
        raise().discard()
    }
}

/// The three window buttons, the separator, and the strip's own drag. The strip draws nothing and
/// clicks still reach the content, but AppKit still moves the window on a drag anywhere in that
/// band — over the floating window control included. The window keeps moving the way this app moves
/// it (`iced::window::drag`, which a window that cannot be moved still honours) and keeps the
/// platform's corners and shadow.
#[cfg(target_os = "macos")]
fn hide_title_strip() {
    use objc2_app_kit::{NSTitlebarSeparatorStyle, NSWindowButton};

    // AppKit is used on the main thread, which is where the dashboard's update runs.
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
    // The strip's drag: no press over its band moves the window, and the app's own drags still do.
    window.setMovable(false);
}

/// The process's only miniaturizable window — the status item's own window and AppKit's tooltip
/// windows cannot be minimized — which is what finds it.
#[cfg(target_os = "macos")]
fn dashboard_window(marker: MainThreadMarker) -> Option<Retained<NSWindow>> {
    NSApplication::sharedApplication(marker)
        .windows()
        .iter()
        .find(|window| window.isMiniaturizable())
}

/// Activates the application and brings its window to the front, out of the minimized state too,
/// in one step — and says whether AppKit let the activation happen.
///
/// AppKit is used on the main thread, which is where [`raise`] calls this from: the dashboard's
/// `update` runs there, and the raise's task does not.
#[cfg(target_os = "macos")]
fn bring_forward() -> Result<(), String> {
    use objc2_app_kit::{NSApplicationActivationOptions, NSRunningApplication};

    let Some(marker) = MainThreadMarker::new() else {
        // Unreachable from `raise`, which runs in `update` on the main thread. A caller that broke
        // that rule cannot activate the application at all, and the launch is told so rather than
        // left with the platform's silence.
        tracing::warn!("the window cannot be activated: AppKit is not used on the main thread");
        return Err("the application could not be activated".to_string());
    };
    let app = NSApplication::sharedApplication(marker);
    let window = dashboard_window(marker);
    // An application hidden with ⌘H stays hidden for an activation request: its windows come back
    // only once it is unhidden, so the unhiding is done here rather than left to a reopen (which
    // this product answers with nothing — see `crate::shutdown`).
    app.unhide(None);
    // The platform's own answer to whether the application may come forward, where
    // `activateWithOptions` only reports that the request was sent: macOS 14 refuses an activation
    // an application asks for on its own while another one is in front, and a launch must report
    // that rather than claim a window nobody can see. There is no other application here to yield
    // the activation, so the request names this one.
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
