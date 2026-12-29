//! The tray icon: a click brings the window up and its one-item menu quits — the only in-app way
//! back to a window a close hid, and the only in-app quit. Linux has no tray. A tray that cannot be
//! created is reported.
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tray_icon::TrayIconBuilder;
use tray_icon::menu::{Menu, MenuEvent, MenuItem};

use crate::window_requests;

const QUIT_ITEM: &str = "quit";
const QUIT_ITEM_LABEL: &str = "Quit mahbot";
const TOOLTIP: &str = "mahbot";
/// How long [`remove`] waits for the owning thread; bounded so an exiting process never hangs — a
/// late removal leaves a stale icon on Windows, never a hang.
const REMOVAL_WAIT: std::time::Duration = std::time::Duration::from_secs(2);

/// Whether the icon exists; false when creation failed.
static AVAILABLE: AtomicBool = AtomicBool::new(false);

/// Whether the icon is there: a window may only be hidden while it is.
pub(crate) fn available() -> bool {
    AVAILABLE.load(Ordering::Relaxed)
}

/// Install the icon once per process, before iced runs; gestures go to [`crate::window_requests`].
pub fn install() {
    MenuEvent::set_event_handler(Some(Arc::new(|event: MenuEvent| {
        if event.id.as_ref() == QUIT_ITEM {
            window_requests::quit();
        }
    })));

    #[cfg(target_os = "macos")]
    macos::install();
    #[cfg(target_os = "windows")]
    windows::install();
}

// The re-export both ends call: after iced returns (`main`) and in the self-update tail, whose
// `exit(0)` runs no destructors.
#[cfg(target_os = "macos")]
pub use macos::remove;
#[cfg(target_os = "windows")]
pub use windows::remove;

/// The builder both platforms share; only a secondary click opens the menu.
fn builder() -> Result<TrayIconBuilder, String> {
    let menu = Menu::new();
    let quit = MenuItem::with_id(QUIT_ITEM, QUIT_ITEM_LABEL, true, None);
    menu.append(&quit)
        .map_err(|e| format!("its menu could not be built: {e}"))?;

    Ok(TrayIconBuilder::new()
        .with_menu(Box::new(menu))
        .with_menu_on_left_click(false)
        .with_tooltip(TOOLTIP))
}

fn report(reason: &str) {
    crate::boot::boot_diagnostic(format!("the tray icon was not created: {reason}"));
}

#[cfg(target_os = "macos")]
mod macos {
    use super::{AVAILABLE, REMOVAL_WAIT, builder, report};
    use crate::window_requests;
    use block2::RcBlock;
    use dispatch2::DispatchQueue;
    use objc2::MainThreadMarker;
    use objc2::rc::Retained;
    use objc2::runtime::AnyObject;
    use objc2_app_kit::{NSEvent, NSEventMask, NSStatusItem};
    use std::cell::RefCell;
    use std::ptr::NonNull;
    use std::sync::atomic::Ordering;
    use tray_icon::TrayIcon;

    struct Installed {
        /// Dropping it takes the status item out of the menu bar.
        tray: TrayIcon,
        monitor: Retained<AnyObject>,
    }

    thread_local! {
        /// The icon on its owning thread: a status item belongs to the main thread.
        static ICON: RefCell<Option<Installed>> = const { RefCell::new(None) };
    }

    /// A status item needs the main thread's event loop, which [`install`](super::install)
    /// precedes, so creation is queued.
    pub(super) fn install() {
        DispatchQueue::main().exec_async(|| match create() {
            Ok(installed) => {
                AVAILABLE.store(true, Ordering::Relaxed);
                ICON.with(|icon| *icon.borrow_mut() = Some(installed));
            }
            Err(reason) => report(&reason),
        });
    }

    fn create() -> Result<Installed, String> {
        let icon = crate::app_icon::tray_icon_image().ok_or("its image could not be built")?;
        let tray = builder()?
            .with_icon_templated(icon)
            .build()
            .map_err(|e| e.to_string())?;
        let marker = MainThreadMarker::new().ok_or("it can only be created on the main thread")?;
        let item = tray
            .ns_status_item()
            .ok_or("its status item is gone")?
            .clone();
        if let (Some(image), Some(button)) =
            (crate::app_icon::tray_status_image(), item.button(marker))
        {
            button.setImage(Some(&image));
        }

        // A plain click never reaches the crate's own view, so the press is read from the event
        // stream.
        let watched = item.clone();
        let handler = RcBlock::new(move |event: NonNull<NSEvent>| -> *mut NSEvent {
            // SAFETY: the monitor hands over a live event for the call.
            if on_icon(&watched, unsafe { event.as_ref() }) {
                window_requests::show();
            }
            // Handed back untouched: the icon's own handling needs it.
            event.as_ptr()
        });
        // SAFETY: the block hands back the `NSEvent` pointer it was given.
        let monitor = unsafe {
            NSEvent::addLocalMonitorForEventsMatchingMask_handler(
                NSEventMask::LeftMouseDown,
                &handler,
            )
        };
        // An icon whose click cannot be read counts as no icon, so the window never hides (`gui`).
        let monitor = monitor.ok_or("its click could not be watched")?;

        Ok(Installed { tray, monitor })
    }

    /// Whether the event landed on this item's button: each item gets a window of its own.
    fn on_icon(item: &NSStatusItem, event: &NSEvent) -> bool {
        let Some(marker) = MainThreadMarker::new() else {
            return false;
        };
        let (Some(button), Some(clicked)) = (item.button(marker), event.window(marker)) else {
            return false;
        };
        button.window().is_some_and(|window| {
            std::ptr::eq(Retained::as_ptr(&window), Retained::as_ptr(&clicked))
        })
    }

    /// Take the icon out of the menu bar: safe from any thread, idempotent, bounded by
    /// [`REMOVAL_WAIT`].
    pub fn remove() {
        if MainThreadMarker::new().is_some() {
            take_icon();
            return;
        }
        // The item can only go on the main thread.
        let (sent, removed) = std::sync::mpsc::channel();
        DispatchQueue::main().exec_async(move || {
            take_icon();
            let _ = sent.send(());
        });
        let _ = removed.recv_timeout(REMOVAL_WAIT);
    }

    fn take_icon() {
        let Some(Installed { tray, monitor }) = ICON.with(|icon| icon.borrow_mut().take()) else {
            return;
        };
        // SAFETY: a monitor this thread installed, removed once.
        unsafe { NSEvent::removeMonitor(&monitor) };
        drop(tray);
    }
}

#[cfg(target_os = "windows")]
mod windows {
    use super::{AVAILABLE, REMOVAL_WAIT, builder, report};
    use crate::util::UnwrapPoison;
    use crate::window_requests;
    use std::sync::Mutex;
    use std::sync::atomic::Ordering;
    use std::sync::mpsc::Receiver;
    use tray_icon::{MouseButton, MouseButtonState, TrayIcon, TrayIconEvent};
    use windows_sys::Win32::System::Threading::GetCurrentThreadId;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        DispatchMessageW, GetMessageW, PostThreadMessageW, TranslateMessage, WM_QUIT,
    };

    struct Owned {
        /// The owning thread's id, set once it has built the icon; gone once an exit claimed it.
        thread: Option<u32>,
        removed: Receiver<()>,
    }

    /// `install` fills the slot before the thread starts, so `remove` always finds one.
    static OWNED: Mutex<Option<Owned>> = Mutex::new(None);

    /// The notification area needs a message loop on the registering thread, so the tray gets its
    /// own thread.
    pub(super) fn install() {
        TrayIconEvent::set_event_handler(Some(|event: TrayIconEvent| {
            // The release, not the press: the gesture one click reports once.
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                window_requests::show();
            }
        }));

        let (held, waiting) = std::sync::mpsc::channel();
        *OWNED.lock().unwrap_poison() = Some(Owned {
            thread: None,
            removed: waiting,
        });
        let spawned = std::thread::Builder::new()
            .name("tray".to_owned())
            .spawn(move || {
                run();
                // Losing the last sender is what a waiting exit sees.
                drop(held);
            });
        if let Err(e) = spawned {
            // Nothing was started, so the slot would only make an exit wait for a signal that never
            // comes.
            *OWNED.lock().unwrap_poison() = None;
            report(&format!("its thread could not be started: {e}"));
        }
    }

    fn create() -> Result<TrayIcon, String> {
        let icon = crate::app_icon::tray_icon_image().ok_or("its image could not be built")?;
        builder()?
            .with_icon(icon)
            .build()
            .map_err(|e| e.to_string())
    }

    fn run() {
        let tray = match create() {
            Ok(tray) => tray,
            Err(reason) => {
                report(&reason);
                return;
            }
        };

        // Registering under the lock `remove` claims leaves two exhaustive orders: the exit claimed
        // the slot first, or this thread registered first and `WM_QUIT` ends the loop.
        let registered = {
            let mut slot = OWNED.lock().unwrap_poison();
            match slot.as_mut() {
                Some(owned) => {
                    owned.thread = Some(unsafe { GetCurrentThreadId() });
                    true
                }
                None => false,
            }
        };
        if registered {
            // The icon is in the notification area, pumped from here.
            AVAILABLE.store(true, Ordering::Relaxed);
            pump();
        }
        drop(tray);
    }

    /// The icon's messages — clicks, and the taskbar restart — are dispatched here; a null window
    /// pumps this thread's queue.
    fn pump() {
        let mut message = std::mem::MaybeUninit::zeroed();
        while unsafe { GetMessageW(message.as_mut_ptr(), std::ptr::null_mut(), 0, 0) } > 0 {
            let message = unsafe { message.assume_init_ref() };
            unsafe {
                TranslateMessage(message);
                DispatchMessageW(message);
            }
        }
    }

    /// Take the icon out of the notification area: safe from any thread, idempotent, bounded by
    /// [`REMOVAL_WAIT`].
    pub fn remove() {
        let Some(owned) = OWNED.lock().unwrap_poison().take() else {
            return;
        };
        if let Some(thread) = owned.thread {
            // The loop returns on `WM_QUIT`, which takes the icon away.
            unsafe { PostThreadMessageW(thread, WM_QUIT, 0, 0) };
        }
        // Returns once the thread dropped the icon, or on the timeout: a stale icon, never a hang.
        let _ = owned.removed.recv_timeout(REMOVAL_WAIT);
    }
}
