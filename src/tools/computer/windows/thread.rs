//! The dedicated multithreaded-apartment thread every accessibility and capture call runs on, and
//! the deadline every caller awaits it under.
//!
//! A job carries a plain-data [`Call`] and a one-shot reply channel; the COM objects never leave
//! the thread, so the caller side needs no `unsafe`. The thread is created lazily and rebuilt after
//! a hang or a caught structured exception. A timed-out actuation answers [`Impact::Unconfirmed`],
//! never a failure; leaked threads are counted ([`LEAKED_THREADS`]).

use super::super::core::{
    self, Actuation, AppInfo, AppListing, Capture, CaptureBudget, ElementAct, FocusedElement,
    Impact, Locator, Observation, RawInput, SurfaceGeometry, TargetSpec, WindowInfo, WindowListing,
};
use super::capture::CaptureContext;
use super::{clipboard, input, seh, uia, window};
use crate::util::UnwrapPoison;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;
use windows::Win32::System::Com::{CLSCTX_ALL, CLSCTX_INPROC_SERVER, CoCreateInstance};
use windows::Win32::System::WinRT::{RO_INIT_MULTITHREADED, RoInitialize};
use windows::Win32::UI::Accessibility::{CUIAutomation8, IUIAutomation, IUIAutomation2};
use windows::Win32::UI::Shell::{IVirtualDesktopManager, VirtualDesktopManager};
use windows::core::Interface as _;

/// Client-side bound on one provider call; 3 s leaves room for a cold provider over the 2 s
/// default.
const CONNECTION_TIMEOUT_MS: u32 = 3_000;
const TRANSACTION_TIMEOUT_MS: u32 = 10_000;

/// One unit of work for the apartment thread: plain data.
pub(super) enum Call {
    ListApps,
    FocusedElement {
        target: Option<TargetSpec>,
    },
    ListWindows {
        app: Option<AppInfo>,
    },
    SurfaceWindow {
        target: TargetSpec,
    },
    SurfaceGeometry {
        target: TargetSpec,
    },
    Observe {
        target: TargetSpec,
    },
    Act {
        target: TargetSpec,
        locator: Locator,
        act: ElementAct,
    },
    ElementCenter {
        target: TargetSpec,
        locator: Locator,
    },
    Menu {
        target: TargetSpec,
        path: Vec<String>,
    },
    RawInput {
        target: TargetSpec,
        input: RawInput,
    },
    ClipboardGet,
    ClipboardSet {
        text: String,
    },
    CursorPosition,
    DesktopVisibility {
        target: TargetSpec,
    },
    Capture {
        target: TargetSpec,
        /// The call's one pixel allowance, charged to the caller.
        budget: CaptureBudget,
    },
}

impl Call {
    /// What this call is addressed to, read before it moves onto the thread.
    fn label(&self) -> String {
        match self {
            Call::ListApps => "the running applications".to_string(),
            Call::ListWindows { app } => match app {
                Some(app) => format!("the windows of {}", app.name),
                None => "the open windows".to_string(),
            },
            Call::FocusedElement { target } => match target {
                Some(target) => format!("the focus on {}", target.describe()),
                None => "the focused element".to_string(),
            },
            Call::SurfaceWindow { target }
            | Call::SurfaceGeometry { target }
            | Call::Observe { target }
            | Call::Act { target, .. }
            | Call::ElementCenter { target, .. }
            | Call::Menu { target, .. }
            | Call::RawInput { target, .. }
            | Call::Capture { target, .. }
            | Call::DesktopVisibility { target } => target.describe(),
            Call::ClipboardGet | Call::ClipboardSet { .. } => "the clipboard".to_string(),
            Call::CursorPosition => "the pointer".to_string(),
        }
    }
}

/// The answer to one [`Call`]; boxed payloads keep it cheap to move.
pub(super) enum Reply {
    Apps(AppListing),
    Focus(Option<FocusedElement>),
    Windows(WindowListing),
    Window(Box<WindowInfo>),
    Geometry(SurfaceGeometry),
    Observation(Box<Observation>),
    /// What an actuating call delivered — and where it put the pointer.
    Input(Box<Actuation>),
    Point(f64, f64),
    Capture(Box<Capture>),
    /// The clipboard's text.
    Text(String),
    /// A call that succeeded with nothing to return.
    Unit,
    /// Whether the target's window is on a desktop the person is not looking at.
    Desktop(Option<bool>),
}

/// The payload one [`Call`] shape answers with; a wrong shape is an internal bug, not a panic.
pub(super) trait FromReply: Sized {
    fn from_reply(reply: Reply) -> anyhow::Result<Self>;
}

macro_rules! from_reply {
    ($($ty:ty: $pattern:pat => $value:expr),* $(,)?) => {$(
        impl FromReply for $ty {
            fn from_reply(reply: Reply) -> anyhow::Result<Self> {
                match reply {
                    $pattern => Ok($value),
                    _ => Err(reply_mismatch()),
                }
            }
        }
    )*};
}

from_reply! {
    AppListing: Reply::Apps(value) => value,
    Option<FocusedElement>: Reply::Focus(value) => value,
    WindowListing: Reply::Windows(value) => value,
    WindowInfo: Reply::Window(value) => *value,
    SurfaceGeometry: Reply::Geometry(value) => value,
    Observation: Reply::Observation(value) => *value,
    Actuation: Reply::Input(value) => *value,
    (f64, f64): Reply::Point(x, y) => (x, y),
    Capture: Reply::Capture(value) => *value,
    String: Reply::Text(value) => value,
    (): Reply::Unit => (),
    Option<bool>: Reply::Desktop(value) => value,
}

fn reply_mismatch() -> anyhow::Error {
    // `unsupported`, not `degraded`: retrying cannot fix a wrong pairing.
    core::taxonomy_error(
        core::ERR_UNSUPPORTED,
        "internal computer-use reply mismatch — a bug in this backend, not a retryable condition; \
         report it",
    )
}

/// What a submitted job is doing: one compare-and-swap settles it on each side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum JobState {
    Queued = 0,
    /// Taken by the thread, which is running it now.
    Running = 1,
    /// Its caller's deadline expired while it was queued: it must not run.
    Abandoned = 2,
}

impl JobState {
    fn settle(state: &AtomicU8, from: Self, to: Self) -> bool {
        state
            .compare_exchange(from as u8, to as u8, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
    }
}

struct Job {
    call: Call,
    reply: tokio::sync::oneshot::Sender<anyhow::Result<Reply>>,
    /// The handshake above: a begun job may complete, a queued one never runs.
    state: Arc<AtomicU8>,
    /// Where an actuating job put its point, published as it maps it.
    placed: Option<Arc<PlacementMemo>>,
}

/// Where an actuating call placed its point, written as the call maps it.
pub(super) type PlacementMemo = Mutex<Option<core::Placement>>;

/// The live apartment thread; `alive` is cleared by a caller that gave up or after a fault.
struct Worker {
    tx: Sender<Job>,
    alive: Arc<AtomicBool>,
}

static WORKER: LazyLock<Mutex<Option<Worker>>> = LazyLock::new(|| Mutex::new(None));

/// Threads a hang left behind: Windows offers no way to interrupt one, so the count is reported.
static LEAKED_THREADS: AtomicU64 = AtomicU64::new(0);

/// Why a call's reply never arrived.
enum JobFailure {
    Call(anyhow::Error),
    /// The reply channel died: the thread caught a fault or exited mid-job.
    Stopped,
    /// The deadline expired while the thread ran the job, abandoned on the leaked thread.
    Deadline {
        timeout: Duration,
        label: String,
    },
    /// The deadline expired while the job was queued: nothing ran, no thread retired.
    NotStarted {
        timeout: Duration,
        label: String,
    },
}

/// Submit one call and wait under `timeout`: the only way a call reaches the thread.
async fn job_reply(
    call: Call,
    timeout: Duration,
    placed: Option<Arc<PlacementMemo>>,
) -> Result<Reply, JobFailure> {
    // Named before the call moves onto the thread: the deadline error must say what it addressed.
    let label = call.label();
    let (tx, alive) = sender().map_err(JobFailure::Call)?;
    let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
    let state = Arc::new(AtomicU8::new(JobState::Queued as u8));
    if tx
        .send(Job {
            call,
            reply: reply_tx,
            state: Arc::clone(&state),
            placed,
        })
        .is_err()
    {
        alive.store(false, Ordering::SeqCst);
        return Err(JobFailure::Call(core::taxonomy_error(
            core::ERR_DEGRADED,
            "the computer-use thread stopped before it accepted the call — nothing was delivered; \
             retry",
        )));
    }
    match tokio::time::timeout(timeout, reply_rx).await {
        Ok(Ok(Ok(reply))) => Ok(reply),
        Ok(Ok(Err(e))) => Err(JobFailure::Call(e)),
        Ok(Err(_)) => {
            // The thread itself is gone: nothing is still running, so nothing is leaked.
            alive.store(false, Ordering::SeqCst);
            Err(JobFailure::Stopped)
        }
        // Giving up races the thread picking the job up: winning means it never runs, losing means
        // it retires the thread.
        Err(_) if JobState::settle(&state, JobState::Queued, JobState::Abandoned) => {
            Err(JobFailure::NotStarted { timeout, label })
        }
        Err(_) => {
            leak(&alive);
            Err(JobFailure::Deadline { timeout, label })
        }
    }
}

/// Mark the live thread dead and account for the one it leaves behind.
fn leak(alive: &AtomicBool) {
    alive.store(false, Ordering::SeqCst);
    let count = LEAKED_THREADS.fetch_add(1, Ordering::SeqCst) + 1;
    tracing::warn!(
        leaked_threads = count,
        "computer use: abandoned a hung worker thread — {count} left behind since this process \
         started"
    );
}

fn leaked_note() -> String {
    let count = LEAKED_THREADS.load(Ordering::SeqCst);
    let (threads, have) = if count == 1 {
        ("thread", "has")
    } else {
        ("threads", "have")
    };
    format!(
        "; {count} computer-use worker {threads} {have} been left behind by hangs since start — \
         the next call starts a fresh one"
    )
}

/// Submit one read-shaped call: every abandoned reply is a failure.
pub(super) async fn submit<T: FromReply>(call: Call, timeout: Duration) -> anyhow::Result<T> {
    match job_reply(call, timeout, None).await {
        Ok(reply) => T::from_reply(reply),
        Err(JobFailure::Call(e)) => Err(e),
        Err(JobFailure::Stopped) => Err(core::taxonomy_error(
            core::ERR_DEGRADED,
            "the computer-use thread stopped while running the call — retry",
        )),
        Err(JobFailure::Deadline { timeout, label }) => Err(core::taxonomy_error(
            core::ERR_DEGRADED,
            format!(
                "{label} did not respond within {}s — the call was abandoned without a result; \
                 retry{}",
                timeout.as_secs(),
                leaked_note()
            ),
        )),
        Err(JobFailure::NotStarted { timeout, label }) => Err(not_started(timeout, &label)),
    }
}

/// The failure of a job that never reached the thread.
fn not_started(timeout: Duration, label: &str) -> anyhow::Error {
    core::taxonomy_error(
        core::ERR_DEGRADED,
        format!(
            "{label} did not start within {}s — the shared accessibility thread was busy with \
             another call, so this one never started and nothing was delivered; retry",
            timeout.as_secs()
        ),
    )
}

/// Submit one actuating call; a deadline during it or a stopped thread answers
/// [`Impact::Unconfirmed`].
pub(super) async fn submit_act(call: Call, timeout: Duration) -> anyhow::Result<Actuation> {
    let placed: Arc<PlacementMemo> = Arc::new(Mutex::new(None));
    match job_reply(call, timeout, Some(Arc::clone(&placed))).await {
        Ok(reply) => Actuation::from_reply(reply),
        Err(failure) => {
            let impact = actuation_failure(failure)?;
            Ok(Actuation::placed(
                impact,
                placed.lock().unwrap_poison().take(),
            ))
        }
    }
}

fn actuation_failure(failure: JobFailure) -> anyhow::Result<Impact> {
    match failure {
        // Foreign code faulted while the job ran: where it stopped is unknown.
        JobFailure::Call(e) if core::is_framework_failed(&e) => Ok(Impact::Unconfirmed(format!(
            "the system raised a structured exception while the call was running, so its input \
             may be partly applied — {e}"
        ))),
        JobFailure::Call(e) => Err(e),
        JobFailure::Stopped => Ok(Impact::Unconfirmed(String::from(
            "the computer-use thread stopped while running the call, so its input may or may not \
             have been delivered",
        ))),
        JobFailure::Deadline { timeout, label } => Ok(Impact::Unconfirmed(format!(
            "{label} did not answer within {}s, so the call was abandoned while the job may still \
             complete on the leaked thread — the input may land after this answer{}",
            timeout.as_secs(),
            leaked_note()
        ))),
        JobFailure::NotStarted { timeout, label } => Err(not_started(timeout, &label)),
    }
}

/// The live thread's sender, starting one when none is alive.
fn sender() -> anyhow::Result<(Sender<Job>, Arc<AtomicBool>)> {
    let mut guard = WORKER.lock().unwrap_poison();
    if let Some(worker) = guard.as_ref()
        && worker.alive.load(Ordering::SeqCst)
    {
        return Ok((worker.tx.clone(), Arc::clone(&worker.alive)));
    }
    let alive = Arc::new(AtomicBool::new(true));
    let (tx, rx) = std::sync::mpsc::channel();
    let thread_alive = Arc::clone(&alive);
    std::thread::Builder::new()
        .name("mahbot-computer".to_string())
        .spawn(move || run(&rx, &thread_alive))
        .map_err(|e| {
            core::taxonomy_error(
                core::ERR_DEGRADED,
                format!("failed to start the computer-use thread: {e}"),
            )
        })?;
    *guard = Some(Worker {
        tx: tx.clone(),
        alive: Arc::clone(&alive),
    });
    Ok((tx, alive))
}

/// The thread body: initialize the apartment once, then serve jobs.
fn run(rx: &Receiver<Job>, alive: &AtomicBool) {
    let mut ctx = match seh::guard(Ctx::open) {
        Ok(Ok(ctx)) => ctx,
        Ok(Err(e)) => return retire(rx, alive, &format!("{e:#}")),
        Err(code) => {
            // The apartment's setup faulted: nothing it built is trustworthy.
            let error = framework_failed("open the computer-use apartment", code);
            let message = format!("{error:#}");
            tracing::warn!("computer use: {message}");
            return retire(rx, alive, &message);
        }
    };
    while let Ok(job) = rx.recv() {
        if !alive.load(Ordering::SeqCst) {
            // Abandoned before it was picked up: answer the failure, since dropping it would look
            // like a call that may still land.
            let error = unstarted();
            let message = error.to_string();
            let _ = job.reply.send(Err(error));
            retire(rx, alive, &message);
            break;
        }
        // The swap that decides whether this job runs: a caller that gave up marked it abandoned.
        if !JobState::settle(&job.state, JobState::Queued, JobState::Running) {
            continue;
        }
        match seh::guard(|| ctx.execute(job.call, job.placed.as_deref())) {
            Ok(result) => {
                // A caller that gave up has dropped its receiver; that is expected.
                let _ = job.reply.send(result);
            }
            Err(code) => {
                let error = framework_failed("run the computer-use call", code);
                let message = format!("{error:#}");
                tracing::warn!("computer use: {message}; retiring the thread");
                let _ = job.reply.send(Err(error));
                // Released, this device would run `Release` outside any exception frame: leak it.
                std::mem::forget(ctx);
                // Nothing can be resumed, so the next call starts a fresh apartment.
                return retire(rx, alive, &message);
            }
        }
    }
    // Closing the apartment runs `Release` on native objects, so the drop is guarded too.
    if let Err(code) = seh::guard(move || drop(ctx)) {
        let error = framework_failed("close the computer-use apartment", code);
        tracing::warn!("computer use: {error:#}");
    }
}

/// The answer for a job this thread will never run.
fn unstarted() -> anyhow::Error {
    core::taxonomy_error(
        core::ERR_DEGRADED,
        "the computer-use thread was retired before this call started — nothing was delivered; \
         retry",
    )
}

/// Leave this thread dead and fail everything queued with `message`.
fn retire(rx: &Receiver<Job>, alive: &AtomicBool, message: &str) {
    alive.store(false, Ordering::SeqCst);
    for job in rx {
        let _ = job.reply.send(Err(anyhow::anyhow!(message.to_owned())));
    }
}

/// The fault a caught exception becomes, named by what was running.
fn framework_failed(what: &str, code: u32) -> anyhow::Error {
    core::framework_failed(
        what,
        format!("the system raised structured exception 0x{code:08X}"),
    )
}

struct Ctx {
    uia: IUIAutomation,
    capture: CaptureContext,
    /// The shell object answering which virtual desktop a window is on, retried after a failure.
    desktop: Option<IVirtualDesktopManager>,
}

impl Ctx {
    fn open() -> anyhow::Result<Self> {
        // A fresh thread has no apartment yet; WinRT activation needs the same initialization.
        // SAFETY: `sender` spawns a thread that runs this once, so the apartment is uninitialized
        // here; every COM object built below stays on this thread.
        unsafe { RoInitialize(RO_INIT_MULTITHREADED) }.map_err(|e| {
            core::taxonomy_error(
                core::ERR_DEGRADED,
                format!("failed to initialize the computer-use apartment: {e}"),
            )
        })?;
        window::ensure_dpi_aware();
        // SAFETY: the apartment was initialized above, and the client never leaves this thread.
        let uia: IUIAutomation = unsafe {
            CoCreateInstance(
                &CUIAutomation8,
                None::<&windows::core::IUnknown>,
                CLSCTX_INPROC_SERVER,
            )
        }
        .map_err(|e| {
            core::taxonomy_error(
                core::ERR_DEGRADED,
                format!("UI Automation is unavailable: {e}"),
            )
        })?;
        // Bound every provider call at the client. `CUIAutomation8` always implements
        // `IUIAutomation2` on the product's Windows floor; a failure here only leaves the platform
        // defaults (2 s/20 s) in force.
        if let Ok(uia2) = uia.cast::<IUIAutomation2>() {
            // SAFETY: `uia2` is a live cast of the client above; the setters store two timeouts.
            unsafe {
                let _ = uia2.SetConnectionTimeout(CONNECTION_TIMEOUT_MS);
                let _ = uia2.SetTransactionTimeout(TRANSACTION_TIMEOUT_MS);
            }
        }
        Ok(Self {
            uia,
            capture: CaptureContext::default(),
            desktop: None,
        })
    }

    /// The shell object answering the virtual-desktop question, created once here.
    fn desktop(&mut self) -> Option<&IVirtualDesktopManager> {
        if self.desktop.is_none() {
            // SAFETY: the apartment was initialized on this thread by `open`, and the interface
            // never leaves it.
            self.desktop = unsafe {
                CoCreateInstance(
                    &VirtualDesktopManager,
                    None::<&windows::core::IUnknown>,
                    CLSCTX_ALL,
                )
            }
            .ok();
        }
        self.desktop.as_ref()
    }

    fn execute(&mut self, call: Call, placed: Option<&PlacementMemo>) -> anyhow::Result<Reply> {
        match call {
            Call::ListApps => Ok(Reply::Apps(window::list_apps())),
            Call::FocusedElement { target } => Ok(Reply::Focus(uia::focused_element(
                &self.uia,
                target.as_ref(),
            ))),
            Call::ListWindows { app } => Ok(Reply::Windows(window::list_windows(app.as_ref()))),
            Call::SurfaceWindow { target } => {
                Ok(Reply::Window(Box::new(window::window_info(&target)?)))
            }
            Call::SurfaceGeometry { target } => {
                Ok(Reply::Geometry(window::surface_geometry(&target)?))
            }
            Call::Observe { target } => Ok(Reply::Observation(Box::new(uia::observe(
                &self.uia, &target,
            )?))),
            Call::Act {
                target,
                locator,
                act,
            } => Ok(Reply::Input(Box::new(Actuation::of(uia::act_on_element(
                &self.uia, &target, &locator, &act,
            )?)))),
            Call::ElementCenter { target, locator } => {
                let (x, y) = uia::element_center(&self.uia, &target, &locator)?;
                Ok(Reply::Point(x, y))
            }
            Call::Menu { target, path } => Ok(Reply::Input(Box::new(Actuation::of(uia::menu(
                &self.uia, &target, &path,
            )?)))),
            Call::RawInput { target, input } => Ok(Reply::Input(Box::new(input::raw_input(
                &target, input, placed,
            )?))),
            Call::ClipboardGet => Ok(Reply::Text(clipboard::get()?)),
            Call::ClipboardSet { text } => {
                clipboard::set(&text)?;
                Ok(Reply::Unit)
            }
            Call::CursorPosition => {
                let (x, y) = input::cursor_position()?;
                Ok(Reply::Point(x, y))
            }
            Call::Capture { target, budget } => Ok(Reply::Capture(Box::new(
                self.capture.capture(&target, &budget)?,
            ))),
            Call::DesktopVisibility { target } => {
                let answer = self
                    .desktop()
                    .and_then(|manager| window::off_active_desktop(manager, &target));
                Ok(Reply::Desktop(answer))
            }
        }
    }
}
