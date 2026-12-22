//! The ways into the dashboard's window from outside it, and the product's only in-app quit: the
//! tray icon, its menu, and a second launch of the product.
//!
//! A launch that finds the product already running asks over the instance's command-line channel
//! ([`raise`]), the only route that also asks how it went. Nothing else raises the window: a Dock
//! click or `open -a` arrives as one event, and `shutdown` raises nothing for it. Handlers only
//! enqueue; the one wait is a launch's, on the IPC task serving it.
use std::sync::Mutex;
use std::time::Duration;

use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio::sync::oneshot;

use crate::util::UnwrapPoison;

#[derive(Debug, Clone, Copy)]
pub(crate) enum WindowRequest {
    /// Bring the window up: un-hidden, restored, in front.
    Show,
    /// The tray menu's item; only a platform with a tray can ask.
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    Quit,
}

pub(crate) const NO_WINDOW: &str = "there is no window to bring forward";

pub(crate) const NO_ANSWER: &str = "nothing answered";

pub(crate) const SHUTTING_DOWN: &str = "it is shutting down";

/// The running copy is shutting down because a windowed launch asked to take over: the second
/// launch is told what is really happening rather than that the window could not be raised.
pub(crate) const RESTARTING: &str = "it is shutting down to restart into a windowed instance";

/// How long a launch waits for the dashboard's answer: the request queues behind a booting
/// dashboard, and a launch must not sit at the prompt.
pub(crate) const ANSWER_WAIT: Duration = Duration::from_secs(3);

/// The channel into the dashboard and the reply slot a waiting launch owns, kept together so they
/// cannot disagree.
struct Hub {
    /// Held for the process lifetime by [`init`].
    sender: UnboundedSender<WindowRequest>,
    /// Taken once, by [`take`].
    receiver: Option<UnboundedReceiver<WindowRequest>>,
    /// Where a raise's answer goes. One slot is enough: two launches at once are answered by
    /// whichever raise lands, and the replaced sender's launch reports no answer.
    answer: Option<oneshot::Sender<Result<(), String>>>,
}

/// The installed hub: `None` in a headless start, and again once the interface has ended.
static HUB: Mutex<Option<Hub>> = Mutex::new(None);

/// Install the channel once per process, before iced runs: an early gesture waits instead of being
/// lost.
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

/// Take the window layer out: a launch that finds the process afterwards is told there is no window
/// instead of waiting.
pub fn close() {
    *HUB.lock().unwrap_poison() = None;
}

/// Hand a request to the subscription; `false` when nothing is subscribed.
#[cfg(any(target_os = "macos", target_os = "windows"))]
fn send(request: WindowRequest) -> bool {
    HUB.lock()
        .unwrap_poison()
        .as_ref()
        .is_some_and(|hub| hub.sender.send(request).is_ok())
}

/// Bring the window up: the tray icon's click, which nothing waits on.
#[cfg(any(target_os = "macos", target_os = "windows"))]
pub(crate) fn show() {
    send(WindowRequest::Show);
}

/// The tray menu's one item: an ordinary exit request.
#[cfg(any(target_os = "macos", target_os = "windows"))]
pub(crate) fn quit() {
    send(WindowRequest::Quit);
}

/// Take the requests for the subscription; `None` before [`init`] or once taken, since iced spawns
/// the recipe once per process.
pub(crate) fn take() -> Option<UnboundedReceiver<WindowRequest>> {
    HUB.lock().unwrap_poison().as_mut()?.receiver.take()
}

/// Whether this process still has a window layer to raise: [`init`] ran and [`close`] has not.
pub(crate) fn windowed() -> bool {
    HUB.lock().unwrap_poison().is_some()
}

/// Ask the dashboard to bring the window forward and wait for its answer. `Err` is the reason it
/// did not come forward, or [`NO_ANSWER`]. The reply slot is installed before the request goes out;
/// the mutex is never held across the wait.
pub(crate) async fn raise() -> Result<(), String> {
    let (answer, waiting) = oneshot::channel();
    {
        let mut hub = HUB.lock().unwrap_poison();
        let Some(hub) = hub.as_mut() else {
            return Err(NO_WINDOW.to_string());
        };
        hub.answer = Some(answer);
        if hub.sender.send(WindowRequest::Show).is_err() {
            return Err(NO_ANSWER.to_string());
        }
    }
    match tokio::time::timeout(ANSWER_WAIT, waiting).await {
        Ok(Ok(result)) => result,
        // The dashboard dropped the sender without answering, or the wait ran out.
        _ => Err(NO_ANSWER.to_string()),
    }
}

/// The dashboard's answer to the raise it performed; a raise nobody is waiting for is a no-op.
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

    /// A hub of this test's own: [`init`] installs once per process, so the test builds one
    /// directly; the guard takes it away on drop.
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

    /// An ended interface has no window to raise, and says so.
    #[serial_test::serial(window_requests)]
    #[tokio::test]
    async fn an_ended_interface_has_no_window_to_raise() {
        let (_installed, _requests) = Installed::new();
        assert!(windowed(), "the hub is installed");
        close();
        assert!(!windowed(), "the interface has ended");
        assert_eq!(raise().await, Err(NO_WINDOW.to_string()));
    }
}
