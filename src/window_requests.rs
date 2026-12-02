//! The ways into the dashboard's window from outside it, and the product's only in-app quit: the
//! tray icon, its menu, and a second launch of the product.
//!
//! A window a close hid is reachable through the tray, and a launch that finds the product already
//! running asks for the same thing over the instance's command-line channel ([`raise`]) — that is
//! the only route that also asks how it went, because a launch has a terminal, or a person who
//! just double-clicked a shortcut, to answer to. A double click on the product's own file starts a
//! second process, so it arrives here through the instance lock like any other launch. Nothing
//! else raises the window: not a reopen of the application (a Dock click and `open -a` arrive as
//! one event, so `shutdown` raises nothing for either — and the product ships as a bare binary, so
//! neither exists today). Nothing here waits on a platform: the handlers only enqueue — the tray's
//! click returns at once, its menu is never held up by the interface — and the subscription
//! draining the channel runs on the interface's own runtime. The one wait is a launch's, in
//! [`raise`], and it happens on the IPC task serving that launch, never on the tray's thread.
use std::sync::Mutex;
use std::time::Duration;

use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio::sync::oneshot;

use crate::util::UnwrapPoison;

#[derive(Debug, Clone, Copy)]
pub(crate) enum WindowRequest {
    /// Bring the window up: out of the hidden state, restored from minimized, in front.
    Show,
    /// The tray menu's item. Only a platform with a tray can ask, so only there does it exist.
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    Quit,
}

/// The reason a raise reports when the process has no window at all: a service, or an interface
/// that has ended.
pub(crate) const NO_WINDOW: &str = "there is no window to bring forward";

/// The reason a raise reports when nothing answered it: the dashboard was not there to, or the
/// instance did not answer the launch's frame.
pub(crate) const NO_ANSWER: &str = "nothing answered";

/// The reason a raise reports while the product is shutting down: the window is on its way out.
pub(crate) const SHUTTING_DOWN: &str = "it is shutting down";

/// How long a launch waits for the dashboard's answer. The raise itself is one platform call, but
/// the request queues behind a dashboard still booting, and a launch that cannot get an answer must
/// not sit at the prompt: past this the launch says the interface did not answer.
pub(crate) const ANSWER_WAIT: Duration = Duration::from_secs(3);

/// The channel into the dashboard, and the reply slot a waiting launch owns. One value so the
/// three pieces cannot disagree about which process has a window layer.
struct Hub {
    /// The sending half, held for the process lifetime by [`init`].
    sender: UnboundedSender<WindowRequest>,
    /// The requests the dashboard's subscription reads; taken once, by [`take`].
    receiver: Option<UnboundedReceiver<WindowRequest>>,
    /// Where the answer to a raise goes. One slot is enough: only a launch waits, and two launches
    /// at once are answered by whichever raise lands — the sender the later one replaced has no
    /// receiver left, so that launch reports that the interface did not answer.
    answer: Option<oneshot::Sender<Result<(), String>>>,
}

/// The installed hub: `None` in a process with no window layer (a headless start never installs
/// one), and again once the interface has ended ([`close`]).
static HUB: Mutex<Option<Hub>> = Mutex::new(None);

/// Install the channel, once per process, before iced runs: a gesture arriving before anything is
/// subscribed waits instead of being lost.
pub fn init() {
    let mut installed = HUB.lock().unwrap_poison();
    if installed.is_some() {
        return;
    }
    let (sender, receiver) = unbounded_channel();
    *installed = Some(Hub {
        sender,
        receiver: Some(receiver),
        answer: None,
    });
}

/// Take the window layer out of the hub: the interface has ended, so there is nothing left to
/// raise. A launch that finds the process afterwards is told there is no window instead of waiting
/// out an answer nothing will give.
pub fn close() {
    *HUB.lock().unwrap_poison() = None;
}

/// Hand a request to the dashboard's subscription — `false` when this process has no window layer
/// to hand it to, or nothing is subscribed to it.
fn send(request: WindowRequest) -> bool {
    HUB.lock()
        .unwrap_poison()
        .as_ref()
        .is_some_and(|hub| hub.sender.send(request).is_ok())
}

/// Bring the window up: the tray icon's click, which nothing waits on. Only a platform with a tray
/// produces it; a launch asks through [`raise`] instead.
#[cfg(any(target_os = "macos", target_os = "windows"))]
pub(crate) fn show() {
    send(WindowRequest::Show);
}

/// The tray menu's one item: an ordinary exit request.
#[cfg(any(target_os = "macos", target_os = "windows"))]
pub(crate) fn quit() {
    send(WindowRequest::Quit);
}

/// Take the requests for the subscription. `None` before [`init`] ran, or once taken: iced spawns a
/// `Subscription::run` recipe identified by its function pointer once per process.
pub(crate) fn take() -> Option<UnboundedReceiver<WindowRequest>> {
    HUB.lock().unwrap_poison().as_mut()?.receiver.take()
}

/// Whether this process still has a window layer to raise: [`init`] ran and [`close`] has not. A
/// launch that finds a process without one — a service, or an interface that ended — is told there
/// is no window rather than left to wait for an answer.
pub(crate) fn windowed() -> bool {
    HUB.lock().unwrap_poison().is_some()
}

/// Ask the dashboard to bring the window forward and wait for its answer — a second launch's one
/// request (see `main`). `Err` is the reason it did not come forward, as the dashboard reported it,
/// or [`NO_ANSWER`] when nothing answered. The reply slot is installed before the request goes
/// out, so a dashboard that raises the window before this call returns still reaches the launch
/// waiting for it; the mutex is never held across the wait.
///
/// A caller asks only where [`windowed`] holds — the channel that serves a launch checks it first
/// and has its own sentence for a service — so the missing hub here answers with the same fact.
pub(crate) async fn raise() -> Result<(), String> {
    let (answer, waiting) = oneshot::channel();
    {
        let mut hub = HUB.lock().unwrap_poison();
        let Some(hub) = hub.as_mut() else {
            return Err(NO_WINDOW.to_string());
        };
        hub.answer = Some(answer);
    }
    if !send(WindowRequest::Show) {
        return Err(NO_ANSWER.to_string());
    }
    match tokio::time::timeout(ANSWER_WAIT, waiting).await {
        Ok(Ok(result)) => result,
        // The dashboard dropped the sender without answering, or the wait ran out.
        _ => Err(NO_ANSWER.to_string()),
    }
}

/// The dashboard's answer to the raise it performed: `Ok` came forward, `Err(reason)` did not. A
/// raise nobody is waiting for — the tray click — is a no-op.
pub(crate) fn answered(result: Result<(), String>) {
    let waiting = HUB
        .lock()
        .unwrap_poison()
        .as_mut()
        .and_then(|hub| hub.answer.take());
    if let Some(sender) = waiting {
        let _ = sender.send(result);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A hub of this test's own, and the receiving end the dashboard's subscription would hold.
    /// [`init`] installs once per process, so a test that must start from a known state builds the
    /// hub directly; the guard takes it away again on drop, panic included.
    struct Installed;

    impl Installed {
        fn new() -> (Self, UnboundedReceiver<WindowRequest>) {
            let (sender, receiver) = unbounded_channel();
            *HUB.lock().unwrap_poison() = Some(Hub {
                sender,
                receiver: None,
                answer: None,
            });
            (Self, receiver)
        }
    }

    impl Drop for Installed {
        fn drop(&mut self) {
            *HUB.lock().unwrap_poison() = None;
        }
    }

    #[serial_test::serial(window_requests)]
    #[tokio::test]
    async fn a_launch_waits_for_the_interface_and_reports_its_answer() {
        for (answer, expected) in [
            (Ok(()), Ok(())),
            (
                Err("a Wayland session cannot raise an existing window".to_string()),
                Err("a Wayland session cannot raise an existing window".to_string()),
            ),
        ] {
            let (_installed, mut requests) = Installed::new();

            let launch = tokio::spawn(raise());
            let request = requests.recv().await;
            assert!(
                matches!(request, Some(WindowRequest::Show)),
                "the launch must ask the dashboard to show the window, got {request:?}"
            );
            answered(answer.clone());
            assert_eq!(
                launch.await.expect("the waiting launch must finish"),
                expected,
                "the interface's own answer is what the launch reports"
            );
        }
    }

    /// An interface that has ended has no window to raise, and says so instead of leaving a launch
    /// to wait out an answer nothing will give.
    #[serial_test::serial(window_requests)]
    #[tokio::test]
    async fn an_ended_interface_has_no_window_to_raise() {
        let (installed, _requests) = Installed::new();
        assert!(windowed(), "the hub is installed");
        close();
        assert!(!windowed(), "the interface has ended");
        assert_eq!(raise().await, Err(NO_WINDOW.to_string()));
        drop(installed);
    }
}
