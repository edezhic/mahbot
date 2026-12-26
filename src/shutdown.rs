//! Shutdown token, graceful-drain flag and the platform's stop-request sources, raced against
//! futures.
//!
//! # Exits that run none of the closing path
//!
//! The closing path is `gui::Dashboard::save_and_exit` plus the binary's `shutdown_service`; these
//! exits run neither:
//!
//! - a platform-forced termination (Force Quit, `SIGKILL`): nothing intercepts it (Windows refuses
//!   the ordinary context's attempt, [`crate::process_guard`]); a plain `kill` is SIGTERM, handled
//!   once the signal task exists;
//! - the self-update tail (its own drain and `exit(0)`);
//! - [`crate::trace::crash`] and [`crate::panic_record`];
//! - an iced `run()` error, and `main::window_failed` after boot began;
//! - macOS log-out, restart or shut-down (the quit hook hands the ask back to AppKit);
//! - an ordinary macOS quit the hook does not take over;
//! - a SIGTERM arriving before the signal task exists;
//! - the exit bound `macos_quit` arms: a hard `_exit` when the closing path overruns it.
//!
//! Those children are left running; the next start adopts or reaps each by verifying its record.
//!
//! A Windows session end is not listed: the listener stops the daemon like any other stop request,
//! unless it arrives before the dashboard subscribes. CLI subcommands and a launch the instance
//! lock turns away exit before the runtime exists. A new exit path that drops the runtime without
//! firing the token belongs here.
//!
//! A hangup and the catchable suspending signals are never stop requests
//! ([`install_ignored_signals`]; [`wait_for_shutdown_signal`] drops a hangup ever after).

use crate::util::UnwrapPoison;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;
use tracing::info;

static GLOBAL_SHUTDOWN: OnceLock<CancellationToken> = OnceLock::new();

/// Whether the token was fired by a force-cancel (the drain cap or a forced shutdown).
static FORCED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn global_shutdown() -> &'static CancellationToken {
    GLOBAL_SHUTDOWN.get_or_init(CancellationToken::new)
}

/// Graceful-drain state, set by the first shutdown signal (SIGINT, a close that could not hide, a
/// quit, self-update). The token is NOT fired meanwhile, so in-flight work finishes its round; a
/// second signal force-cancels.
static DRAIN: OnceLock<tokio::sync::watch::Sender<bool>> = OnceLock::new();

fn drain_sender() -> &'static tokio::sync::watch::Sender<bool> {
    DRAIN.get_or_init(|| tokio::sync::watch::channel(false).0)
}

/// Each call subscribes fresh, so one registered before a drain flips is notified at once.
fn drain_receiver() -> tokio::sync::watch::Receiver<bool> {
    drain_sender().subscribe()
}

/// Serializes a drain's start against a takeover's claim, so two simultaneous windowed launches
/// cannot both be told they are taking over.
static DRAIN_START: Mutex<()> = Mutex::new(());

fn begin_drain_locked() {
    drain_sender().send_replace(true);
    info!("Draining: in-flight work completes before exit");
}

/// Mark the daemon as draining (graceful-shutdown window). Idempotent.
pub fn drain_begin() {
    let _start = DRAIN_START.lock().unwrap_poison();
    begin_drain_locked();
}

#[must_use]
pub fn is_draining() -> bool {
    *drain_sender().borrow()
}

/// The token fired OR the drain active: what loops gate NEW work on.
#[must_use]
pub fn aborting() -> bool {
    shutdown_token().is_cancelled() || is_draining()
}
/// Fire the global token at once; the normal exit path (checkpoint + join + exit) then runs.
pub fn force_cancel() {
    FORCED.store(true, std::sync::atomic::Ordering::SeqCst);
    global_shutdown().cancel();
}

/// Whether the process force-cancelled (the drain cap or a forced shutdown) rather than draining
/// gracefully: a force-cut turn spends an attempt, a graceful drain does not.
#[must_use]
pub fn forced() -> bool {
    FORCED.load(std::sync::atomic::Ordering::SeqCst)
}

/// Production never clears it (drains are one-way); tests restore isolation with it.
#[cfg(test)]
pub fn drain_clear() {
    drain_sender().send_replace(false);
}

#[must_use]
pub fn shutdown_token() -> CancellationToken {
    global_shutdown().clone()
}

/// Error returned by [`race_shutdown`] when the token fires.
pub struct Shutdown;

/// `Ok(T)` if the future completes first, `Err(Shutdown)` if shutdown is signalled.
pub async fn race_shutdown<F, T>(fut: F) -> Result<T, Shutdown>
where
    F: std::future::Future<Output = T>,
{
    let token = shutdown_token();
    tokio::select! {
        result = fut => Ok(result),
        () = token.cancelled() => Err(Shutdown),
    }
}

/// `true` if the sleep completed, `false` if shutdown was signalled.
#[must_use]
pub async fn sleep_or_shutdown(duration: Duration) -> bool {
    race_shutdown(tokio::time::sleep(duration)).await.is_ok()
}

/// Breaks early on the token OR the drain flag; `true` if the sleep completed.
#[must_use]
pub async fn sleep_or_shutdown_or_drain(duration: Duration) -> bool {
    let token = shutdown_token();
    let drain = drain_wait();
    tokio::pin!(drain);
    tokio::select! {
        () = token.cancelled() => false,
        () = &mut drain => false,
        () = tokio::time::sleep(duration) => true,
    }
}

/// Completes when the drain flag flips. Borrowing before awaiting is race-free and cancel-safe.
pub(crate) async fn drain_wait() {
    let mut rx = drain_receiver();
    while !*rx.borrow_and_update() {
        if rx.changed().await.is_err() {
            return;
        }
    }
}

/// Unix has two, on an async signal stream; Windows three, from the console handler below, of which
/// only Ctrl+C winds down. No console, no request; a session end arrives through
/// [`install_session_end_listener`].
#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StopRequest {
    /// Ctrl+C — the Windows counterpart of SIGINT/SIGTERM.
    Interrupt,
    /// Ctrl+Break — terminates the process by default, with no timeout.
    Break,
    /// Only a launch with a console receives it; the platform kills the process after the grace.
    ConsoleClose,
}

#[cfg(windows)]
impl StopRequest {
    /// The name it is logged and recorded under.
    #[must_use]
    fn label(self) -> &'static str {
        match self {
            Self::Interrupt => "Ctrl+C",
            Self::Break => "Ctrl+Break",
            Self::ConsoleClose => "console close",
        }
    }
}

/// What a stop request does to the process.
#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StopAction {
    /// Begin the graceful drain: in-flight work finishes its current round.
    Drain,
    /// Abandon the drain and run the exit path now.
    ForceCancel,
}

/// Windows' half of the Unix protocol: Ctrl+C drains unless one is already running (then it is the
/// second request); Ctrl+Break and a console close never drain.
#[cfg(windows)]
#[must_use]
fn stop_action(request: StopRequest, draining: bool) -> StopAction {
    if request == StopRequest::Interrupt && !draining {
        StopAction::Drain
    } else {
        StopAction::ForceCancel
    }
}

/// Set by a stop carrying a grace (a Windows console close or session end), with that grace.
static STOP_DEADLINE: Mutex<Option<Instant>> = Mutex::new(None);

/// The documented default of `SPI_GETHUNGAPPTIMEOUT`; a session end takes the same bound.
#[cfg(windows)]
const DEFAULT_STOP_GRACE: Duration = Duration::from_secs(5);

/// Record the deadline a stop must beat; the earliest wins.
#[cfg(windows)]
fn record_stop_deadline(deadline: Instant) {
    let mut recorded = STOP_DEADLINE.lock().unwrap_poison();
    if recorded.is_none_or(|current| deadline < current) {
        *recorded = Some(deadline);
    }
}

/// Half the grace still left, so the checkpoint keeps the rest. A passed deadline leaves nothing.
#[must_use]
fn stage_budget(deadline: Instant, now: Instant) -> Duration {
    deadline.saturating_duration_since(now) / 2
}

/// The bound on the exit path's stage before the store checkpoint, for a stop under the platform's
/// kill deadline (a console close or session end); `None` otherwise.
///
/// Sampled when that stage starts, from the deadline the platform's stops recorded
/// (`record_stop_deadline` keeps the earliest — the kill the process must beat), so the later in
/// the exit path the stage starts the less it gets. The checkpoint after it is never bounded, and a
/// cut loses nothing: an unsettled browser release is retried at boot.
#[must_use]
pub fn urgent_release_budget() -> Option<Duration> {
    STOP_DEADLINE
        .lock()
        .unwrap_poison()
        .map(|deadline| stage_budget(deadline, Instant::now()))
}

/// Written by every stop request that carries a name (Windows deliveries, Unix signals, a macOS
/// quit, the tray's quit — the last two only where that request drives the exit, so a repeat
/// gesture leaves the record to the request that caused it); `None` when nothing was recorded. A
/// `Mutex`, so a later request takes over.
static EXIT_TRIGGER: Mutex<Option<&'static str>> = Mutex::new(None);

/// Record the stop request the exit path is running for, so it can name it.
pub(crate) fn record_exit_trigger(label: &'static str) {
    *EXIT_TRIGGER.lock().unwrap_poison() = Some(label);
}

/// The last recorded stop request, if any; `EXIT_TRIGGER` says what writes one.
#[must_use]
pub fn exit_trigger() -> Option<&'static str> {
    *EXIT_TRIGGER.lock().unwrap_poison()
}

/// Put the exit trigger back as a test found it; production only ever records one.
#[cfg(test)]
pub(crate) fn restore_exit_trigger(trigger: Option<&'static str>) {
    *EXIT_TRIGGER.lock().unwrap_poison() = trigger;
}

/// `None` for a notification this daemon must not act on. The platform asks twice:
/// `WM_QUERYENDSESSION` (answered yes, never acted on), then the final notification, whose `wParam`
/// is `ending` — false when a started shutdown is cancelled. `closes_app_only` is
/// `ENDSESSION_CLOSEAPP`, `log_off` is `ENDSESSION_LOGOFF`.
#[cfg(any(windows, test))]
#[must_use]
fn session_end_label(ending: bool, closes_app_only: bool, log_off: bool) -> Option<&'static str> {
    if !ending || closes_app_only {
        return None;
    }
    Some(if log_off {
        "Windows log-off"
    } else {
        "Windows shutdown/restart"
    })
}

/// Act on a session end: name it, bound the stages before the exit-time checkpoint, and force the
/// stop.
///
/// Forced, not drained: the platform's seconds cannot hold a drain, and claiming none leaves no
/// "preventing shutdown" surface.
#[cfg(windows)]
fn stop_for_session_end(label: &'static str) {
    record_exit_trigger(label);
    record_stop_deadline(Instant::now() + DEFAULT_STOP_GRACE);
    info!("{label} — forcing the stop: the platform's seconds cannot hold a drain");
    force_cancel();
}

/// Unix: the first SIGINT or SIGTERM begins the graceful drain via [`drain_begin`] — the token is
/// NOT fired, so in-flight work completes; a SECOND signal maps to [`force_cancel`]. SIGHUP is
/// ignored, so the daemon survives terminal/SSH disconnects.
///
/// Windows: the same protocol, fed by `install_console_stop_handler` (each event arrives on a fresh
/// OS thread, so it is queued here and, for a closing console, that thread is held). Ctrl+C drains,
/// a second one force-cancels, Ctrl+Break and a console close force-cancel outright.
///
/// The "second request" is the global drain flag, not a per-source count, so a Ctrl+C after a drain
/// begun elsewhere force-cancels where on Unix a first SIGINT is a no-op — matching
/// `gui::Dashboard::request_exit`. Returns only when the drain must be abandoned, naming that
/// request.
pub async fn wait_for_shutdown_signal() -> anyhow::Result<Option<&'static str>> {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        use tracing::debug;

        let mut sigint = signal(SignalKind::interrupt())?;
        let mut sigterm = signal(SignalKind::terminate())?;
        let mut sighup = signal(SignalKind::hangup())?;

        let mut first = true;
        loop {
            let signal = tokio::select! {
                _ = sigint.recv() => "SIGINT",
                _ = sigterm.recv() => "SIGTERM",
                _ = sighup.recv() => {
                    debug!("Received SIGHUP, ignoring (daemon stays running)");
                    continue;
                }
            };
            if first {
                info!("Received {signal} — draining (second signal force-cancels)");
                record_exit_trigger(signal);
                drain_begin();
                first = false;
            } else {
                info!("Received second {signal} — force-cancelling drain");
                return Ok(None);
            }
        }
    }

    #[cfg(windows)]
    {
        loop {
            let request = console::next_request().await?;
            let label = request.label();
            record_exit_trigger(label);
            match stop_action(request, is_draining()) {
                StopAction::Drain => {
                    info!("Received {label} — draining (a second request force-cancels)");
                    drain_begin();
                }
                // The caller's signal task logs it, naming the request returned here.
                StopAction::ForceCancel => return Ok(Some(label)),
            }
        }
    }
}

/// Unix: take the terminal's signals out of play for the daemon's life — the hangup and the
/// suspending signals it can refuse (`SIGTSTP`, `SIGTTIN`, `SIGTTOU`).
///
/// The disposition is a *caught* no-op handler, not `SIG_IGN`: an ignored one survives `exec` into
/// the shells and the CLI subcommands, a caught one is reset; `SIGINT`/`SIGTERM` stay default. This
/// covers the window before [`wait_for_shutdown_signal`] exists.
pub fn install_ignored_signals() {
    #[cfg(unix)]
    {
        /// Do nothing: the handler's existence is the point, so it must never allocate or lock.
        extern "C" fn ignore(_signal: libc::c_int) {}

        use std::sync::Once;
        static INSTALLED: Once = Once::new();
        INSTALLED.call_once(|| {
            // SAFETY: `signal` is async-signal-safe and the handler only returns.
            unsafe {
                for kind in [libc::SIGHUP, libc::SIGTSTP, libc::SIGTTIN, libc::SIGTTOU] {
                    libc::signal(kind, ignore as *const () as libc::sighandler_t);
                }
            }
        });
    }
}

/// Before boot and the interface: the two Windows sources and the quit source, up early because the
/// platform may deliver a stop the moment the window is up and it must survive until the dashboard
/// subscribes.
pub fn install_stop_request_sources(window: crate::service::WindowMode) {
    install_console_stop_handler();
    install_session_end_listener();
    install_quit_requests(window);
}

/// Called before boot: the handler needs no runtime, so a stop request never goes missing; a failed
/// registration is reported where there is a console and never fails a launch — the fallback it
/// costs is tokio's Ctrl+C handler, which also fires only where a console exists.
fn install_console_stop_handler() {
    #[cfg(windows)]
    console::install();
}

/// Called before boot, next to [`install_console_stop_handler`]: the listener needs no runtime; a
/// failure is reported, never fatal.
fn install_session_end_listener() {
    #[cfg(windows)]
    session_end::install();
}

/// Ctrl+C, Ctrl+Break and a closing console arrive as console control events, each on a **new OS
/// thread the system creates in this process**: it has no async context, and a closing console must
/// not wait on a task the console might kill first, so the handler queues the request for
/// [`wait_for_shutdown_signal`]. A session end is a window message, not a console event; a request
/// with no deadline keeps the default handling.
///
/// # The platform's rules, and what they force
///
/// - A close's grace counts down from delivery, read from `SPI_GETHUNGAPPTIMEOUT` (5000 ms by
///   default, so it is read and never assumed); the system kills at its end.
/// - The grace is usable only by NOT returning, so the close handler holds its thread; that kill is
///   the accepted death.
/// - Ctrl+C and Ctrl+Break have no timeout: once the loop exists they queue and return at once.
/// - Two rapid requests may arrive as one; an unseen "second request" is not a defect.
///
/// # Accepted dead ends
///
/// `TerminateProcess` cannot be intercepted; a stop takes the command trees it started but leaves
/// the launches it detaches; a request before the loop exists keeps the platform's default
/// handling.
#[cfg(windows)]
mod console {
    use super::{DEFAULT_STOP_GRACE, StopRequest, record_stop_deadline};
    use crate::util::UnwrapPoison;
    use std::collections::VecDeque;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};
    use tokio::sync::Notify;
    use windows_sys::Win32::Foundation::{FALSE, TRUE};
    use windows_sys::Win32::System::Console::{
        CTRL_BREAK_EVENT, CTRL_C_EVENT, CTRL_CLOSE_EVENT, GetConsoleCP, SetConsoleCtrlHandler,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        SPI_GETHUNGAPPTIMEOUT, SystemParametersInfoW,
    };

    /// Stop requests queued by handler threads, drained in order by the protocol loop.
    static REQUESTS: Mutex<VecDeque<StopRequest>> = Mutex::new(VecDeque::new());

    /// Wakes the protocol loop; `notify_one` keeps its permit, so an early request is never lost.
    static QUEUED: Notify = Notify::const_new();

    /// Whether the handler is registered; the loop falls back to tokio's Ctrl+C when it is not.
    static INSTALLED: AtomicBool = AtomicBool::new(false);

    static LOOP_RUNNING: AtomicBool = AtomicBool::new(false);

    /// Without a console no control event is delivered, so a failed registration is not worth a
    /// line.
    fn attached_to_console() -> bool {
        // SAFETY: `GetConsoleCP` only reads this process's console input code page; zero is its
        // failure value.
        unsafe { GetConsoleCP() != 0 }
    }

    pub(super) fn install() {
        // SAFETY: `SetConsoleCtrlHandler` only records the function pointer in this process's
        // handler list; `handler` has the required signature and lives for the process.
        let installed = unsafe { SetConsoleCtrlHandler(Some(handler), TRUE) != 0 };
        INSTALLED.store(installed, Ordering::SeqCst);
        if !installed && attached_to_console() {
            // Through the boot diagnostic, not `error!`: this runs before boot opens the stores.
            crate::boot::boot_diagnostic(
                "console control handler not registered — Ctrl+C still stops the daemon \
                 through tokio's own handler; a console close and Ctrl+Break will kill \
                 the process without a shutdown."
                    .to_string(),
            );
        }
    }

    /// The console control handler: queues the request for the async loop, and holds this thread
    /// for a close.
    extern "system" fn handler(event: u32) -> i32 {
        let Some(request) = request_for(event) else {
            // CTRL_LOGOFF_EVENT / CTRL_SHUTDOWN_EVENT: not ours (a session end arrives as a window
            // message).
            return FALSE;
        };
        // A close starts the platform's countdown now, so its grace is read here and this thread
        // holds.
        let close = request == StopRequest::ConsoleClose;
        let deadline = close.then(close_deadline);
        // A close is queued even before the loop exists (its deadline is charged either way).
        if !close && !LOOP_RUNNING.load(Ordering::SeqCst) {
            return FALSE;
        }
        // `unwrap_poison` rather than a panic: a panic here would abort the process, not shut it
        // down.
        REQUESTS.lock().unwrap_poison().push_back(request);
        QUEUED.notify_one();
        if let Some(deadline) = deadline {
            // Hold this thread for the grace being counted down (returning is not an option).
            std::thread::sleep(deadline.saturating_duration_since(Instant::now()));
        }
        TRUE
    }

    /// With no handler registered, tokio's own Ctrl+C handler is the only source; no console, no
    /// request.
    pub(super) async fn next_request() -> anyhow::Result<StopRequest> {
        LOOP_RUNNING.store(true, Ordering::SeqCst);
        if !INSTALLED.load(Ordering::SeqCst) {
            if !attached_to_console() {
                // With no console there is nothing to subscribe to: `ctrl_c` would only become a
                // standing error.
                return std::future::pending().await;
            }
            tokio::signal::ctrl_c().await?;
            return Ok(StopRequest::Interrupt);
        }
        loop {
            let queued = REQUESTS.lock().unwrap_poison().pop_front();
            if let Some(request) = queued {
                return Ok(request);
            }
            QUEUED.notified().await;
        }
    }

    /// Map a console event onto its request class, `None` for the events left to the default
    /// handler.
    fn request_for(event: u32) -> Option<StopRequest> {
        match event {
            CTRL_C_EVENT => Some(StopRequest::Interrupt),
            CTRL_BREAK_EVENT => Some(StopRequest::Break),
            CTRL_CLOSE_EVENT => Some(StopRequest::ConsoleClose),
            _ => None,
        }
    }

    /// When this process's closing console stops granting time: the grace read now (see the module
    /// docs), recorded for the exit budget.
    fn close_deadline() -> Instant {
        let deadline = Instant::now() + close_grace();
        record_stop_deadline(deadline);
        deadline
    }

    /// A stored `0` is taken at face value — no grace, today's hard kill — so no deadline is
    /// already past.
    fn close_grace() -> Duration {
        let mut millis: u32 = 0;
        // SAFETY: `SPI_GETHUNGAPPTIMEOUT` writes a single `u32` through `pvparam`; `uiparam` and
        // `fWinIni` are unused for this action.
        let read =
            unsafe { SystemParametersInfoW(SPI_GETHUNGAPPTIMEOUT, 0, (&raw mut millis).cast(), 0) };
        if read == 0 {
            DEFAULT_STOP_GRACE
        } else {
            Duration::from_millis(u64::from(millis))
        }
    }
}

/// The session-end listener — the platform's stop request for a log-off, shutdown or restart,
/// delivered to a window of this daemon's own.
///
/// Windows announces a session end through a process's top-level windows, and winit sends both
/// messages to the default procedure, which answers "yes" and ignores the end. So the daemon
/// creates its own — hidden, on its own thread, but a real top-level window, which is what the
/// broadcast reaches (a message-only window, `HWND_MESSAGE`, would never receive it). It answers
/// the preliminary question "go ahead" and nothing else ([`session_end_label`] says why), forces
/// the stop on the final notification for a session really ending ([`stop_for_session_end`] owns
/// the platform rules), and hands every other message to `DefWindowProcW`.
///
/// The platform allows seconds, fewer during a critical shutdown, so the stop steps can be cut off;
/// what the bound cuts loses nothing durable (see [`urgent_release_budget`]). A session end before
/// the dashboard is ready, or during a self-update's finalization, ends the process as today.
#[cfg(windows)]
mod session_end {
    use super::{session_end_label, stop_for_session_end};
    use std::io::Error;
    use std::mem::{size_of, zeroed};
    use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DispatchMessageW, ENDSESSION_CLOSEAPP, ENDSESSION_LOGOFF,
        GetMessageW, MSG, RegisterClassExW, WM_ENDSESSION, WM_QUERYENDSESSION, WNDCLASSEXW,
    };
    use windows_sys::w;

    /// The window class this listener registers. Nothing looks it up by name: a class needs one.
    const WINDOW_CLASS: windows_sys::core::PCWSTR = w!("MahBotSessionEnd");

    /// On a thread of its own, never joined: a window's messages go to the thread that created it,
    /// never the dashboard's.
    pub(super) fn install() {
        if let Err(e) = std::thread::Builder::new()
            .name("session-end-listener".to_string())
            .spawn(listen)
        {
            report("thread not spawned", &e);
        }
    }

    /// The listener thread: create the window, then pump its messages for the life of the process.
    fn listen() {
        // SAFETY: a null module name asks for this process's own module, which every process has.
        let instance = unsafe { GetModuleHandleW(std::ptr::null()) };
        // SAFETY: zeroed is the documented "no icon, no cursor, no background, no menu" for these
        // fields.
        let mut class: WNDCLASSEXW = unsafe { zeroed() };
        // `cbSize` must report this structure's size: that is how the platform tells which of the
        // two it is handed.
        #[allow(clippy::cast_possible_truncation)]
        let class_size = size_of::<WNDCLASSEXW>() as u32;
        class.cbSize = class_size;
        class.lpfnWndProc = Some(window_proc);
        class.hInstance = instance;
        class.lpszClassName = WINDOW_CLASS;
        // SAFETY: the class lives for the call and describes itself completely; the procedure it
        // names lives for the life of the process.
        if unsafe { RegisterClassExW(&raw const class) } == 0 {
            report("window class not registered", &Error::last_os_error());
            return;
        }
        // SAFETY: registered to this module, style "nothing", null caption and parent — a hidden
        // *top-level* window, which is what the session-end broadcast reaches (a message-only
        // parent would not). It is never shown, moved, resized or destroyed.
        let window = unsafe {
            CreateWindowExW(
                0,
                WINDOW_CLASS,
                std::ptr::null(),
                0,
                0,
                0,
                0,
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                instance,
                std::ptr::null(),
            )
        };
        if window.is_null() {
            report("window not created", &Error::last_os_error());
            return;
        }
        // SAFETY: zeroed is a valid initial `MSG`; every field is written by the call below.
        let mut message: MSG = unsafe { zeroed() };
        loop {
            // SAFETY: a `MSG`-sized buffer on this thread's stack, every message of this thread;
            // the retrieval also dispatches *sent* messages.
            let retrieved = unsafe { GetMessageW(&raw mut message, std::ptr::null_mut(), 0, 0) };
            if retrieved == 0 {
                // `WM_QUIT` — nothing posts one to this thread.
                break;
            }
            if retrieved < 0 {
                report("message loop failed", &Error::last_os_error());
                break;
            }
            // SAFETY: `message` was filled above; the notifications arrive sent, not queued.
            unsafe { DispatchMessageW(&raw const message) };
        }
    }

    /// The listener window's procedure: the two session-end notifications, and `DefWindowProcW` for
    /// the rest.
    extern "system" fn window_proc(
        window: HWND,
        message: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match message {
            // The preliminary question, always answered "go ahead": this daemon never holds up the
            // platform.
            WM_QUERYENDSESSION => LRESULT::from(true),
            WM_ENDSESSION => {
                // The flags are a 32-bit field in the parameter's low half, possibly sign-extended.
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let flags = lparam as u32;
                let ending = wparam != 0;
                let closes_app_only = flags & ENDSESSION_CLOSEAPP != 0;
                let log_off = flags & ENDSESSION_LOGOFF != 0;
                if let Some(label) = session_end_label(ending, closes_app_only, log_off) {
                    stop_for_session_end(label);
                }
                0
            }
            // SAFETY: the procedure delegates with its own arguments untouched, on the thread the
            // platform called it on.
            _ => unsafe { DefWindowProcW(window, message, wparam, lparam) },
        }
    }

    /// Through the boot diagnostic rather than `warn!`: this may run before boot opens the stores.
    fn report(what: &str, detail: &Error) {
        crate::boot::boot_diagnostic(format!(
            "session-end listener: {what}: {detail} — a Windows log-off, shutdown or restart \
             will end the daemon without its stop steps"
        ));
    }
}

/// The label the macOS quit route records: every ordinary quit ask — ⌘Q, the menu's, the Dock's —
/// is the one AppleEvent `macos_quit` takes over.
pub(crate) const MACOS_QUIT_TRIGGER: &str = "macOS quit";

/// The tray menu's one item records its own ask, which is neither the platform's quit nor a close.
#[cfg(any(target_os = "macos", target_os = "windows"))]
pub(crate) const TRAY_QUIT_TRIGGER: &str = "tray quit";

/// A second windowed launch asked a windowless instance to shut down so it can take over: the
/// same graceful drain as a quit, named for the record.
pub(crate) const TAKEOVER_TRIGGER: &str = "restart into a windowed instance";

/// Begin the graceful shutdown a second windowed launch asked for, atomically claiming it: `false`
/// when a drain or exit is already under way (including one another launch claimed), so only one
/// of two simultaneous launches is told it takes over.
pub fn begin_takeover() -> bool {
    let _start = DRAIN_START.lock().unwrap_poison();
    if aborting() {
        return false;
    }
    record_exit_trigger(TAKEOVER_TRIGGER);
    begin_drain_locked();
    true
}

/// The quit channel, and on macOS the interception of the platform's own asks. Called before the
/// interface starts, with the window decision made. Every platform has the channel for the
/// dashboard's subscription, but only macOS sends on it; the receiving half is stored first, so an
/// early quit waits here rather than being lost.
fn install_quit_requests(window: crate::service::WindowMode) {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    *QUIT_REQUESTS.lock().unwrap_poison() = Some(rx);
    // A headless launch has no window and no application menu: winit's delegate never registers, so
    // there is no quit to intercept.
    #[cfg(target_os = "macos")]
    {
        if !window.is_headless() {
            macos_quit::install(tx);
        }
    }
    // No other platform delivers a quit ask, so the sender is dropped and the subscription's source
    // stays empty.
    #[cfg(not(target_os = "macos"))]
    {
        let _ = window;
        drop(tx);
    }
}

/// Taken once by the dashboard's subscription; an early quit waits here instead of being lost.
static QUIT_REQUESTS: Mutex<Option<tokio::sync::mpsc::UnboundedReceiver<()>>> = Mutex::new(None);

/// `None` before [`install_quit_requests`] ran, or once taken: iced runs the recipe once per
/// process.
pub(crate) fn take_quit_requests() -> Option<tokio::sync::mpsc::UnboundedReceiver<()>> {
    QUIT_REQUESTS.lock().unwrap_poison().take()
}

/// The platform's ordinary quit asks, brought into the closing path, and the reopen it may ask
/// about — answered so that no window comes up.
///
/// macOS ends an application through its own machinery: an ordinary quit ask reaches AppKit's
/// `terminate:`, which asks the delegate and terminates the process itself. winit implements no
/// `applicationShouldTerminate:`, so AppKit's default answer stands and the ask never reaches the
/// closing path. The delegate's `sender` cannot tell the asks apart — for every AppleEvent-driven
/// route it is the application itself, the Dock's Quit included.
///
/// The method is added to winit's delegate class at run time (`class_addMethod`), which must stay
/// the one winit registered or winit panics; the class exists only once the event loop is built, so
/// a thread of its own waits for it. The same class answers
/// `applicationShouldHandleReopen:hasVisibleWindows:` with `NO`, AppKit's "do nothing", and the
/// hidden window stays reachable from the tray icon or a second launch.
///
/// `kAEQuitReason` on the Quit AppleEvent names why the quit was sent; an ordinary quit carries
/// none, is answered `NSTerminateCancel` so the closing path takes over (a **second** quit during
/// the drain forces it, except while a self-update owns the exit), and a session end is answered
/// `NSTerminateNow`.
///
/// A refused quit needs the product's own bound (`arm_exit_bound`, outside the machinery the
/// closing path tears down), or a wedged closing path leaves the process running; a quit with
/// nothing left to act on it is handed back, and a failed install keeps the platform's own
/// termination.
#[cfg(target_os = "macos")]
mod macos_quit {
    use objc2::ffi::class_addMethod;
    use objc2::runtime::{AnyClass, AnyObject, Imp, Sel};
    use objc2::sel;
    use objc2_app_kit::NSApplicationTerminateReply;
    use objc2_core_services::{
        kAEQuitAll, kAEQuitReason, kAEReallyLogOut, kAERestart, kAEShutDown,
    };
    use objc2_foundation::NSAppleEventManager;
    use std::ffi::CStr;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};
    use tracing::{info, warn};

    /// The sending half of the quit channel; this module is its only producer, and a quit's value
    /// says nothing.
    static QUIT_TX: OnceLock<tokio::sync::mpsc::UnboundedSender<()>> = OnceLock::new();

    /// `false` when nothing will consume it, so the caller falls back on the platform ending the
    /// process.
    fn queue_quit() -> bool {
        QUIT_TX.get().is_some_and(|tx| tx.send(()).is_ok())
    }

    /// The class winit registers for its event loop, and the one AppKit asks about a termination
    /// and a reopen; a rename costs the interception only.
    const DELEGATE_CLASS: &CStr = c"WinitApplicationDelegate";

    /// `applicationShouldTerminate:`'s encoding: reply (`NSUInteger`), receiver, selector, sender.
    const SHOULD_TERMINATE_TYPES: &CStr = c"Q@:@";

    /// `applicationShouldHandleReopen:hasVisibleWindows:`'s encoding: `BOOL`, receiver, selector,
    /// application, flag.
    const SHOULD_REOPEN_TYPES: &CStr = c"c@:@c";

    /// The wait for winit's delegate class, polled every [`INSTALL_POLL`].
    const INSTALL_WAIT: Duration = Duration::from_secs(60);
    const INSTALL_POLL: Duration = Duration::from_millis(5);

    /// The last-resort bound on a quit's exit: the drain cap plus an allowance for the closing
    /// steps.
    const EXIT_BOUND: Duration =
        Duration::from_secs(crate::agent::DRAIN_CAP_SECS + crate::agent::CLOSING_ALLOWANCE_SECS);

    /// On a thread of its own, never joined: a failure is reported and never fatal.
    pub(super) fn install(tx: tokio::sync::mpsc::UnboundedSender<()>) {
        let _ = QUIT_TX.set(tx);
        if let Err(e) = std::thread::Builder::new()
            .name("quit-interception".to_string())
            .spawn(install_when_registered)
        {
            report(&format!("thread not spawned: {e}"));
        }
    }

    fn install_when_registered() {
        let give_up = Instant::now() + INSTALL_WAIT;
        loop {
            if let Some(class) = AnyClass::get(DELEGATE_CLASS) {
                // SAFETY: the IMP's signature is the method's own (`self`, `_cmd`, `sender`,
                // returning an `NSUInteger`), and the encoding spells it out; the class outlives
                // the process.
                let added = unsafe {
                    class_addMethod(
                        std::ptr::from_ref(class).cast_mut(),
                        sel!(applicationShouldTerminate:),
                        std::mem::transmute::<
                            unsafe extern "C-unwind" fn(
                                *mut AnyObject,
                                Sel,
                                *mut AnyObject,
                            )
                                -> NSApplicationTerminateReply,
                            Imp,
                        >(should_terminate),
                        SHOULD_TERMINATE_TYPES.as_ptr(),
                    )
                };
                if !added.as_bool() {
                    report(
                        "winit's delegate already implements applicationShouldTerminate: — \
                         the platform's own termination stands",
                    );
                }
                // SAFETY: as above — the IMP is the reopen method's own signature (`self`, `_cmd`,
                // the application and the flag, answering a `BOOL`), and the encoding spells it
                // out.
                let reopened = unsafe {
                    class_addMethod(
                        std::ptr::from_ref(class).cast_mut(),
                        sel!(applicationShouldHandleReopen:hasVisibleWindows:),
                        std::mem::transmute::<
                            unsafe extern "C-unwind" fn(
                                *mut AnyObject,
                                Sel,
                                *mut AnyObject,
                                i8,
                            ) -> i8,
                            Imp,
                        >(should_reopen),
                        SHOULD_REOPEN_TYPES.as_ptr(),
                    )
                };
                if !reopened.as_bool() {
                    report(
                        "winit's delegate already answers a reopen — the platform's own answer \
                         stands",
                    );
                }
                // Success is silent, as the Windows installers are: the class appears inside `run`,
                // before boot opens the stores.
                return;
            }
            if Instant::now() >= give_up {
                report(
                    "winit's delegate class was not registered in time — the platform's own \
                     termination stands",
                );
                return;
            }
            std::thread::sleep(INSTALL_POLL);
        }
    }

    /// An ordinary quit is handed to the closing path, a session end left to the platform.
    ///
    /// # Safety
    ///
    /// AppKit calls this on the main thread as the delegate's `applicationShouldTerminate:`;
    /// `_sender` is unused.
    unsafe extern "C-unwind" fn should_terminate(
        _this: *mut AnyObject,
        _cmd: Sel,
        _sender: *mut AnyObject,
    ) -> NSApplicationTerminateReply {
        if is_session_end() {
            return NSApplicationTerminateReply::TerminateNow;
        }
        if !queue_quit() {
            warn!("the dashboard is past its exit — the platform ends the process");
            return NSApplicationTerminateReply::TerminateNow;
        }
        info!("macOS quit — the platform asked the product to quit");
        arm_exit_bound();
        NSApplicationTerminateReply::TerminateCancel
    }

    /// The delegate method AppKit asks about a reopen — a Dock click and a programmatic reopen
    /// (`open -a`) arrive as one event. Nothing comes up: `NO` is AppKit's "do nothing", the window
    /// staying reachable from the tray icon or a second launch.
    ///
    /// # Safety
    ///
    /// AppKit calls this as `-[WinitApplicationDelegate
    /// applicationShouldHandleReopen:hasVisibleWindows:]` on the main thread: `_this` is the
    /// delegate, `_sender` the application object and `_has_visible_windows` the flag, none of
    /// which this needs.
    unsafe extern "C-unwind" fn should_reopen(
        _this: *mut AnyObject,
        _cmd: Sel,
        _sender: *mut AnyObject,
        _has_visible_windows: i8,
    ) -> i8 {
        0
    }

    /// Whether the platform is ending the session rather than asking the product to quit: its Quit
    /// AppleEvent names a session end with `kAEQuitReason`; an ordinary quit carries none.
    ///
    /// An unknown reason, or an omitted one, reads as an ordinary quit: that only starts a closing
    /// path the deadline cuts, where the reverse strands the user's quit.
    fn is_session_end() -> bool {
        /// The reason codes read as a session end: `kAEQuitReason`'s shutdown, restart, log-out and
        /// quit-all.
        const SESSION_ENDS: [u32; 4] = [kAEShutDown, kAERestart, kAEReallyLogOut, kAEQuitAll];
        NSAppleEventManager::sharedAppleEventManager()
            .currentAppleEvent()
            .and_then(|event| event.attributeDescriptorForKeyword(kAEQuitReason))
            .is_some_and(|reason| SESSION_ENDS.contains(&reason.typeCodeValue()))
    }

    /// Arm [`EXIT_BOUND`] on the first quit the product takes over.
    fn arm_exit_bound() {
        static ARMED: AtomicBool = AtomicBool::new(false);
        if ARMED.swap(true, Ordering::SeqCst) {
            return;
        }
        if let Err(e) = std::thread::Builder::new()
            .name("quit-exit-bound".to_string())
            .spawn(|| {
                std::thread::sleep(EXIT_BOUND);
                report(&format!(
                    "the closing path did not finish within {EXIT_BOUND:?} of a quit — ending \
                     the process"
                ));
                // SAFETY: `_exit` ends the process at once, from any thread, waiting for nothing:
                // the last resort, as a force quit.
                unsafe { libc::_exit(1) }
            })
        {
            report(&format!("exit bound not armed: {e}"));
        }
    }

    /// Report a hook failure, or the exit bound firing, through the boot diagnostic, whose stderr
    /// leg carries it.
    fn report(what: &str) {
        crate::boot::boot_diagnostic(format!("macOS delegate hooks: {what}"));
    }
}

thread_local! {
    /// Set while a contained pass ([`contain_panics`]) runs on this thread.
    static CONTAINED_PANIC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether a panic on this thread is being contained by [`contain_panics`], which the hook reads.
pub(crate) fn panic_is_contained() -> bool {
    CONTAINED_PANIC.with(std::cell::Cell::get)
}

/// Run `f`, keeping a panic it raises off stderr: the hook still records it
/// ([`crate::panic_record`]) but prints nothing, and the panic is caught here ([`Err`] carries its
/// payload).
///
/// A caller containing *many* panics by design (the per-page PDF text pass) would otherwise report
/// one failed document per page.
pub fn contain_panics<T>(f: impl FnOnce() -> T) -> std::thread::Result<T> {
    let previous = CONTAINED_PANIC.with(|flag| flag.replace(true));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    CONTAINED_PANIC.with(|flag| flag.set(previous));
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_final_session_end_notification_stops_the_daemon() {
        // The final notification for a session that really is ending (a critical shutdown carries
        // neither flag).
        assert_eq!(
            session_end_label(true, false, true),
            Some("Windows log-off")
        );
        assert_eq!(
            session_end_label(true, false, false),
            Some("Windows shutdown/restart")
        );
        // A cancelled shutdown would leave the daemon half-stopped for a session that continues.
        assert_eq!(session_end_label(false, false, false), None);
        // `ENDSESSION_CLOSEAPP`: the platform closing this application alone for an update.
        assert_eq!(session_end_label(true, true, false), None);
    }

    /// A takeover is claimed once: a second launch during the drain it began cannot claim it too.
    #[serial_test::serial(drain)]
    #[test]
    fn only_one_launch_claims_a_takeover() {
        let _drain = crate::util::test::DrainGuard::clear_on_drop();
        assert!(begin_takeover(), "the first launch claims the takeover");
        assert!(is_draining());
        assert_eq!(exit_trigger(), Some(TAKEOVER_TRIGGER));
        assert!(!begin_takeover(), "a second launch cannot claim it too");
    }

    /// A takeover never competes with a drain already under way (a quit, an update).
    #[serial_test::serial(drain)]
    #[test]
    fn a_takeover_is_refused_while_another_drain_is_under_way() {
        let _drain = crate::util::test::DrainGuard::begin();
        assert!(!begin_takeover(), "an ordinary drain is not taken over");
    }

    #[test]
    fn the_containment_flag_reads_true_inside_the_pass_and_restores_after_it() {
        assert!(!panic_is_contained(), "nothing contains this thread yet");
        assert_eq!(
            contain_panics(panic_is_contained).ok(),
            Some(true),
            "the pass itself reads as contained"
        );
        assert!(
            !panic_is_contained(),
            "the flag must not leak out of the contained pass"
        );
    }
}
