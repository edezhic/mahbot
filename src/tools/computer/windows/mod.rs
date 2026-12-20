//! Windows [`Backend`] for the Computer tool: UI Automation for observe/act, `SendInput` for
//! pointer and keyboard synthesis, and Windows.Graphics.Capture with GDI fallbacks for stills.
//!
//! Every accessibility and capture call runs as a job on ONE dedicated thread, created lazily and
//! initialized into a multithreaded apartment: the methods build a plain-data [`thread::Call`] and
//! await its reply, so no COM interface ever crosses a thread boundary.
//!
//! No call may hang: each provider call is bounded by the UIA timeouts, a walk by
//! [`uia::WALK_DEADLINE`], and the job by a per-call deadline. A provider that stalls past the job
//! deadline marks the thread dead — the next call starts a fresh MTA thread and the wedged one is
//! left to the OS, which offers no safe way to interrupt it (one thread leaked per hang, counted in
//! the answer). A read then fails as a `degraded` timeout, an actuation answers
//! applied-but-unconfirmed.
//!
//! Foreign code can fault rather than fail, and Rust can neither catch a structured exception nor
//! unwind past it: every job and the apartment's setup and teardown run inside the one C frame this
//! backend owns ([`seh::guard`]). A caught exception fails the call with `framework-failed` and
//! retires the thread; [`seh`] covers a fault on a driver's own thread and the panics the frame
//! must let pass.
//!
//! Everything is PHYSICAL pixels: the winit loop makes the process per-monitor DPI aware, and the
//! thread asks for per-monitor-v2 awareness eagerly, since a `cargo`-launched CLI run has no event
//! loop and a lazy awareness would mix physical UIA bounds with virtualized window metrics.
//!
//! A window target carries the window's OS handle plus the pid that owned it ([`window::resolve`]),
//! so it lands on that window or fails as `surface-gone`; an app target is the application's
//! focused window, re-resolved per call.
//!
//! [`window::ensure_actuation_allowed`] owns two refusals: an elevated window cannot be driven by
//! this non-elevated process (a CAPTURE may still work, the compositor serving the frame), and the
//! secure desktop and lock screen live on another desktop where nothing can be read or actuated.
//! [`Backend::off_active_desktop`] is the third: a window on a virtual desktop that is not showing
//! cannot be captured or point-aimed at, while an unanswered question is never a refusal.
//! [`window::ensure_not_own_window`] refuses an ELEMENT ACTION on mahbot's own window, which would
//! answer in-process on the dashboard's interface thread.
//!
//! `cmd` is the Windows key here (Super on Linux, Command on macOS); `win` is a plain Windows-key
//! tap.
//!
//! [`capture`] owns the route order — Windows.Graphics.Capture first, then a desktop `BitBlt`. The
//! facility draws its own capture indicator (removing it needs a packaged, entitled application),
//! needs Windows 10 1903, and some applications hand it black frames.

#![cfg(target_os = "windows")]
// The Win32 surface this backend speaks (C-style integer geometry, RAW handles) makes these cast
// lints inherent.
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

mod capture;
mod clipboard;
mod input;
mod seh;
mod thread;
mod uia;
mod window;

use self::thread::Call;
use self::window::SECURE_DESKTOP_REASON;
use super::core::{
    self, Actuation, AppInfo, AppListing, Backend, Capture, CaptureBudget, ElementAct,
    FocusedElement, Impact, Locator, Observation, RawInput, SurfaceGeometry, TargetSpec,
    WindowInfo, WindowListing, WindowOp,
};
use async_trait::async_trait;
use std::time::Duration;
use windows::Win32::Foundation::{LPARAM, WPARAM};
use windows::Win32::UI::Shell::ShellExecuteW;
use windows::Win32::UI::WindowsAndMessaging::{
    PostMessageW, SW_MAXIMIZE, SW_MINIMIZE, SW_RESTORE, SW_SHOWNORMAL, SWP_NOACTIVATE, SWP_NOSIZE,
    SWP_NOZORDER, SetWindowPos, ShowWindow, WM_CLOSE,
};
use windows::core::PCWSTR;

// One bound per call shape, sized for what that shape pays: the common path plus ONE provider
// transaction, since a provider stalling on more than one call can reach the job deadline.

/// A cheap listing read — the common path plus one provider transaction.
const LIST_TIMEOUT: Duration = Duration::from_secs(10);
/// A full accessibility read: the walk plus one transaction.
const OBSERVE_TIMEOUT: Duration = Duration::from_secs(25);
/// An element action — the walk, the pattern, the action's call — or a raw input batch.
const ACT_TIMEOUT: Duration = Duration::from_secs(35);
/// One still, every route included: the stitch is cut at `SCREEN_BUDGET`, then GDI runs.
const CAPTURE_TIMEOUT: Duration = Duration::from_secs(25);
/// The desktop probe: user32 calls that need no apartment, bounded so a wedged desktop switch costs
/// this and not the caller's budget.
const PROBE_TIMEOUT: Duration = Duration::from_secs(5);

async fn desktop_probe() -> Option<bool> {
    tokio::time::timeout(
        PROBE_TIMEOUT,
        tokio::task::spawn_blocking(window::interactive_desktop_available),
    )
    .await
    .ok()?
    .ok()
}

pub(crate) static WINDOWS_BACKEND: WindowsBackend = WindowsBackend;

pub(crate) struct WindowsBackend;

#[async_trait]
impl Backend for WindowsBackend {
    /// No grant, no permission and no signature is involved: UIA, `SendInput` and the capture
    /// facility are all on the product's Windows floor. What still fails per call has its own
    /// diagnosis.
    fn is_supported(&self) -> bool {
        true
    }

    /// The input desktop is `Default` only while the owner is looking at it; any other name —
    /// `Winlogon`, `Screen-saver`, a detached session — is a desktop this process must not act
    /// into.
    ///
    /// The probe runs on a blocking thread of its own, not through [`thread`]'s apartment: it needs
    /// no COM, and an abandoned apartment thread would read as this refusal, not as the hang it is.
    async fn desktop_unavailable(&self) -> Option<String> {
        (desktop_probe().await == Some(false)).then(|| SECURE_DESKTOP_REASON.to_string())
    }

    /// Asked on the apartment thread, where the COM object that answers it lives. A window on a
    /// desktop that is not showing would otherwise be captured as whatever occupies its coordinates
    /// on the one that is; an unanswered call leaves the call as it was.
    async fn off_active_desktop(&self, target: &TargetSpec) -> Option<bool> {
        let call = Call::DesktopVisibility {
            target: target.clone(),
        };
        thread::submit(call, LIST_TIMEOUT).await.ok().flatten()
    }

    /// Whether an interactive desktop is attached — per call, never cached per target. A probe that
    /// could not answer counts as available, and the capture attempt reports its own failure.
    async fn capture_available(&self) -> bool {
        desktop_probe().await != Some(false)
    }

    /// The desktop can change between the gate and the capture, so this names the same state the
    /// gate does: a retry cannot succeed either.
    fn capture_unavailable_error(&self) -> anyhow::Error {
        super::core::taxonomy_error(
            super::core::ERR_DESKTOP_UNAVAILABLE,
            format!(
                "{SECURE_DESKTOP_REASON} — screen capture is unavailable there; ask the owner to \
                 return to their desktop"
            ),
        )
    }

    async fn list_apps(&self) -> anyhow::Result<AppListing> {
        thread::submit(Call::ListApps, LIST_TIMEOUT).await
    }

    async fn list_windows(&self, app: Option<&AppInfo>) -> anyhow::Result<WindowListing> {
        let app = app.cloned();
        thread::submit(Call::ListWindows { app }, LIST_TIMEOUT).await
    }

    /// A plain process query, run here rather than through the apartment: no COM, no provider.
    async fn app_running(&self, app: &AppInfo) -> Option<bool> {
        app.pid.and_then(window::process_alive)
    }

    async fn surface_window(&self, target: &TargetSpec) -> anyhow::Result<WindowInfo> {
        let call = Call::SurfaceWindow {
            target: target.clone(),
        };
        thread::submit(call, LIST_TIMEOUT).await
    }

    async fn surface_geometry(&self, target: &TargetSpec) -> anyhow::Result<SurfaceGeometry> {
        let target = target.clone();
        thread::submit(Call::SurfaceGeometry { target }, LIST_TIMEOUT).await
    }

    async fn observe(&self, target: &TargetSpec) -> anyhow::Result<Observation> {
        let target = target.clone();
        thread::submit(Call::Observe { target }, OBSERVE_TIMEOUT).await
    }

    async fn act_on_element(
        &self,
        target: &TargetSpec,
        locator: &Locator,
        act: ElementAct,
    ) -> anyhow::Result<Impact> {
        let call = Call::Act {
            target: target.clone(),
            locator: locator.clone(),
            act,
        };
        thread::submit_act(call, ACT_TIMEOUT)
            .await
            .map(|actuation| actuation.impact)
    }

    async fn raw_input(&self, target: &TargetSpec, input: RawInput) -> anyhow::Result<Actuation> {
        // Argument bounds first, before the call reaches the interface thread.
        core::check_raw_input(&input)?;
        let call = Call::RawInput {
            target: target.clone(),
            input,
        };
        thread::submit_act(call, ACT_TIMEOUT).await
    }

    async fn cursor_position(&self) -> anyhow::Result<(f64, f64)> {
        thread::submit(Call::CursorPosition, LIST_TIMEOUT).await
    }

    /// Read best-effort, as the contract requires: what it cannot establish is `None`, which the
    /// action's report states as unread.
    async fn focused_element(&self, target: Option<&TargetSpec>) -> Option<FocusedElement> {
        let call = Call::FocusedElement {
            target: target.cloned(),
        };
        thread::submit(call, LIST_TIMEOUT).await.ok().flatten()
    }

    async fn element_center(
        &self,
        target: &TargetSpec,
        locator: &Locator,
    ) -> anyhow::Result<(f64, f64)> {
        let call = Call::ElementCenter {
            target: target.clone(),
            locator: locator.clone(),
        };
        thread::submit(call, OBSERVE_TIMEOUT).await
    }

    /// No COM is involved: ShellExecuteW resolves the application name through the shell.
    async fn launch_app(&self, name: &str) -> anyhow::Result<AppInfo> {
        let operation: Vec<u16> = "open".encode_utf16().chain(std::iter::once(0)).collect();
        let file: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
        // SAFETY: both wide strings are live NUL-terminated buffers for the call; no handle
        // outlives it.
        let result = unsafe {
            ShellExecuteW(
                None,
                PCWSTR(operation.as_ptr()),
                PCWSTR(file.as_ptr()),
                PCWSTR::null(),
                PCWSTR::null(),
                SW_SHOWNORMAL,
            )
        };
        let code = result.0 as usize;
        if code <= 32 {
            return Err(core::taxonomy_error(
                core::ERR_NOT_MATCHED,
                format!(
                    "could not launch \"{name}\" — Windows ShellExecute returned {code}; check the \
                     application name or launch it by hand"
                ),
            ));
        }
        // ShellExecuteW gives no process handle: wait briefly for the window the launch produced,
        // so the app identity returned is the process stem or title window resolution uses
        // rather than the caller's spelling.
        for attempt in 0..core::LAUNCH_POLL_ATTEMPTS {
            if attempt > 0 {
                tokio::time::sleep(core::LAUNCH_POLL).await;
            }
            if let Some(app) = window::find_launched_app(name) {
                return Ok(app);
            }
        }
        Ok(AppInfo {
            pid: None,
            name: name.to_string(),
        })
    }

    async fn activate_app(&self, app: &AppInfo) -> anyhow::Result<Impact> {
        let target = TargetSpec::App {
            app_pid: app.pid,
            app_name: app.name.clone(),
        };
        // A minimized application can still be brought to the front; its window only needs
        // resolving without the minimized refusal.
        let hwnd = window::resolve_hwnd(&target)?;
        window::activate(hwnd);
        window::ensure_foreground(hwnd)?;
        Ok(Impact::Done)
    }

    async fn window_manage(&self, target: &TargetSpec, op: WindowOp) -> anyhow::Result<Impact> {
        let hwnd = window::resolve_hwnd(target)?;
        window::ensure_actuation_allowed(Some(hwnd))?;
        window::ensure_not_own_window(hwnd)?;
        match op {
            WindowOp::Minimize => {
                // SAFETY: `hwnd` was resolved above and no pointer crosses the call.
                let _ = unsafe { ShowWindow(hwnd, SW_MINIMIZE) };
            }
            WindowOp::Maximize => {
                // SAFETY: as above.
                let _ = unsafe { ShowWindow(hwnd, SW_MAXIMIZE) };
            }
            WindowOp::Restore => {
                // SAFETY: as above.
                let _ = unsafe { ShowWindow(hwnd, SW_RESTORE) };
            }
            WindowOp::Move {
                x,
                y,
                width,
                height,
            } => {
                // Without a size the window keeps its own, so a minimized window can be moved
                // without reading its frame.
                let flags = if width.is_some() && height.is_some() {
                    SWP_NOZORDER | SWP_NOACTIVATE
                } else {
                    SWP_NOZORDER | SWP_NOACTIVATE | SWP_NOSIZE
                };
                // SAFETY: `hwnd` was resolved above; the coordinates are plain integers.
                unsafe {
                    SetWindowPos(
                        hwnd,
                        None,
                        x as i32,
                        y as i32,
                        width.map_or(0.0, |w| w) as i32,
                        height.map_or(0.0, |h| h) as i32,
                        flags,
                    )
                }
                .map_err(|error| {
                    core::taxonomy_error(
                        core::ERR_DEGRADED,
                        format!("failed to move {}: {error}", target.describe()),
                    )
                })?;
            }
            WindowOp::Close => {
                // SAFETY: `hwnd` was resolved above; the message carries no pointers.
                unsafe { PostMessageW(Some(hwnd), WM_CLOSE, WPARAM(0), LPARAM(0)) }.map_err(
                    |error| {
                        core::taxonomy_error(
                            core::ERR_DEGRADED,
                            format!("failed to close {}: {error}", target.describe()),
                        )
                    },
                )?;
            }
        }
        Ok(Impact::Done)
    }

    async fn menu(&self, target: &TargetSpec, path: &[String]) -> anyhow::Result<Impact> {
        let call = Call::Menu {
            target: target.clone(),
            path: path.to_vec(),
        };
        thread::submit_act(call, ACT_TIMEOUT)
            .await
            .map(|actuation| actuation.impact)
    }

    async fn clipboard_get(&self) -> anyhow::Result<String> {
        thread::submit(Call::ClipboardGet, LIST_TIMEOUT).await
    }

    async fn clipboard_set(&self, text: &str) -> anyhow::Result<()> {
        let call = Call::ClipboardSet {
            text: text.to_string(),
        };
        thread::submit(call, LIST_TIMEOUT).await
    }

    async fn capture(
        &self,
        target: &TargetSpec,
        budget: &CaptureBudget,
    ) -> anyhow::Result<Capture> {
        let call = Call::Capture {
            target: target.clone(),
            budget: budget.clone(),
        };
        thread::submit(call, CAPTURE_TIMEOUT).await
    }
}
