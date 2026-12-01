//! The generic channel lifecycle: the one place a registered transport is built, registered,
//! replaced and retired, by name.
//!
//! [`registry`](crate::channels::registry) holds what is live; this puts a transport there and takes
//! it away. Which transports exist is not this module's to know: the composition root
//! ([`super::composition`]) registers each one's constructor and the services they are built from,
//! and every question here — a start, a stop, a rebuild, a wait — is asked of [`Channel`] by name.
//! That is what lets a transport move into a package of its own: the package registers itself and
//! this file is unchanged.
//!
//! A listener is never rebuilt in place: a fresh instance carries a fresh intake claim, and that
//! claim is what makes the replacement take over what the listener it replaced left held. So every
//! change of a credential, or of the base a channel talks to, replaces the instance in the registry
//! and waits out every frame the name has moved past before the new one polls.

use crate::channels::registry::{ChannelRegistry, ReplacedChannels, channel_registry};
use crate::channels::{Channel, ChannelMessage, ChannelServices};
use crate::util::UnwrapPoison;
use std::sync::Arc;

/// How a transport is built from the services the product hands it, or why it cannot start yet —
/// the reason is the transport's own words, so a listener that cannot start says what it needs.
type Build = fn(ChannelServices) -> anyhow::Result<Arc<dyn Channel>>;

/// The transports the product serves, by name: what the composition root registers.
static REGISTERED: std::sync::Mutex<Vec<(&'static str, Build)>> = std::sync::Mutex::new(Vec::new());

/// The services every channel is built from, installed once at boot by the composition root because
/// one of them — the local relay — is a service of the product's own.
static SERVICES: std::sync::OnceLock<ChannelServices> = std::sync::OnceLock::new();

/// Register the transport `name` and the constructor that builds it. Once per name, by the
/// composition root.
pub(crate) fn register(name: &'static str, build: Build) {
    let mut registered = REGISTERED.lock().unwrap_poison();
    match registered.iter_mut().find(|(held, _)| *held == name) {
        Some(held) => held.1 = build,
        None => registered.push((name, build)),
    }
}

/// Install the services a channel is handed. Once per process: a second install keeps the first, so
/// nothing swaps them under a live listener.
pub(crate) fn install(services: ChannelServices) {
    let _ = SERVICES.set(services);
}

/// The installed services, when the boot has installed them.
pub(crate) fn try_services() -> Option<&'static ChannelServices> {
    SERVICES.get()
}

/// The constructor registered for `name`, when this product serves that channel.
fn registration(name: &str) -> Option<Build> {
    REGISTERED
        .lock()
        .unwrap_poison()
        .iter()
        .find(|(held, _)| *held == name)
        .map(|(_, build)| *build)
}

/// Why a name cannot be served: nothing is registered under it.
fn not_served(name: &str) -> anyhow::Error {
    anyhow::anyhow!("this product serves no channel named {name}")
}

/// Build the channel `name` from the installed services. A transport whose own configuration does
/// not let it start says why, in its own words.
fn build(name: &str) -> anyhow::Result<Arc<dyn Channel>> {
    let build = registration(name).ok_or_else(|| not_served(name))?;
    let services = try_services()
        .ok_or_else(|| {
            anyhow::anyhow!(
                "the channel services are not installed — the {name} listener cannot start"
            )
        })?
        .clone();
    build(services)
}

/// Serve the channel `name` for the life of the process: build it, register it and listen.
pub(crate) async fn run(name: &'static str, tx: tokio::sync::mpsc::Sender<ChannelMessage>) {
    let channel = match build(name) {
        Ok(channel) => channel,
        Err(e) => {
            tracing::warn!(channel = name, error = %e, "no listener starts");
            return;
        }
    };
    channel_registry().register(Arc::clone(&channel));
    if let Err(e) = channel.listen(tx).await {
        tracing::error!(channel = name, error = %e, "channel listener error");
    }
}

/// Declare the transports the configured mode will serve, before their listeners are spawned.
///
/// A live channel appears only once it can be built, and the boot's own notices go out in that
/// window: a binding has to read as "coming up" rather than "retired" while the listener prepares.
/// A transport with no credential stored is not declared — a binding left behind then belongs to a
/// retired transport.
pub fn declare_configured() {
    let names: Vec<&'static str> = REGISTERED
        .lock()
        .unwrap_poison()
        .iter()
        .map(|(name, _)| *name)
        .collect();
    for name in names {
        if crate::channels::stored_credential(name).is_some() {
            channel_registry().declare(name);
        }
    }
}

/// Rebuild the channel registered under `name` on its stored configuration, and report whether a
/// transport was rebuilt. `Ok(false)` for a name this product does not serve.
///
/// This is what a credential change reaches: the instance is replaced in the registry and the one
/// it replaced is waited out, so a bot is never polled twice on one credential.
pub(crate) fn restart(name: &'static str) -> anyhow::Result<bool> {
    if registration(name).is_none() {
        return Ok(false);
    }
    let registry = channel_registry();
    if crate::channels::stored_credential(name).is_some() {
        // The pipeline is resolved before anything is touched — no platform call, no registry entry
        // — so a missing one is reported rather than leaving a credential the product never applied
        // looking saved.
        let Some(tx) = crate::MESSAGE_TX.get().cloned() else {
            anyhow::bail!("the message pipeline is not running — the {name} listener cannot start");
        };
        // Validating here would be a second credential-bearing request for one save: the proving
        // paths do that, and a rebuild reuses a credential that has already served.
        let channel = build(name)?;
        // Atomically replace in the registry — no gap where the name returns `None`.
        let frames = registry.replaced(name);
        registry.declare(name);
        registry.replace(Arc::clone(&channel));
        tokio::spawn(hand_over_listener(frames, channel, tx));
        tracing::info!(
            channel = name,
            "the listener is restarting on its new credential"
        );
    } else {
        // Credential cleared — stop the old listener and unregister it once it has ended.
        let old = registry.get(name);
        tokio::spawn(async move { retire_listener(registry, name, old).await });
    }
    Ok(true)
}

/// Start the listener the current mode serves. When the mode is the local relay this is the step
/// that makes a switch real: a credential-bearing request is what logs the bot into that server.
/// `Err` therefore means the bot is not being served at all.
///
/// The switch checks that a credential is stored before it calls this, so the check here is the
/// race guard: a credential cleared between that look and the rebuild is reported rather than
/// leaving a listener built on nothing.
pub(crate) async fn start(name: &'static str) -> anyhow::Result<()> {
    // `Err` means the bot is not served at all, so a name this product does not serve is refused
    // before anything is touched.
    if registration(name).is_none() {
        return Err(not_served(name));
    }
    // The switch's own first credential-bearing request against the base it just moved the bot to,
    // and what logs it in there: a rejected credential is reported before any listener is built.
    crate::channels::validate_stored_credential(name).await?;
    // Registered above, so this rebuilds rather than answering `false`.
    restart(name)?;
    Ok(())
}

/// Stop the listener `name` runs and wait until the frame holding its events has ended: everything
/// it held is then handed on or left held, which is the state a switch needs before it takes the bot
/// out of one server. The retirement itself is [`retire_channel`]'s.
pub(crate) async fn stop(name: &'static str) -> anyhow::Result<()> {
    let registry = channel_registry();
    let frames = registry.replaced(name);
    match registry.get(name) {
        Some(current) => {
            retire_channel(registry, name, Arc::clone(&current)).await;
        }
        // Nothing is registered, but a frame an earlier attempt left is still polling the side we
        // leave.
        None => stop_listeners(&frames, None).await,
    }
    // The wait is bounded, so the caller has to know about a listener still finishing: taking the
    // bot out of the other side meanwhile would leave two pollers on one credential.
    let mut still_running = false;
    for frame in frames.snapshot() {
        if !frame.stop().await.unwrap_or(false) {
            still_running = true;
        }
    }
    if still_running {
        return Err(anyhow::anyhow!(
            "the {name} listener is still finishing the batch it held"
        ));
    }
    Ok(())
}

/// The endpoint the registered listener was built for: a supervisor compares it with the endpoint
/// serving, so a relay restarted on a fresh port is followed.
pub(crate) fn listener_base(name: &str) -> Option<String> {
    channel_registry().get(name)?.endpoint()
}

/// Stop and wait out every listener of the name's own that may still hold events: the channels a
/// replace moved past ([`ReplacedChannels`]). `starting` is never stopped ([`hand_over_listener`])
/// and is left in the list, so a later hand-over still finds it. The list is taken from the name's
/// own record so every hand-over waits for the same frames — a chain the channels carried would be
/// consumed by whichever walked it first. A frame still open past the wait bound is left there, so
/// the next hand-over waits it again.
pub(crate) async fn stop_listeners(frames: &ReplacedChannels, starting: Option<&Arc<dyn Channel>>) {
    for frame in frames.snapshot() {
        if starting.is_some_and(|starting| Arc::ptr_eq(starting, &frame)) {
            continue;
        }
        // A frame that finished is dropped; one still winding down stays, so the next hand-over
        // waits it again rather than starting a second poller beside it.
        if frame.stop().await.unwrap_or(false) {
            frames.retire(&frame);
        }
    }
}

/// Stop the listener `channel` runs and take it out of the registry once its frame has ended,
/// reporting whether the registry still held it. The channel is recorded among the frames a
/// hand-over waits out, so a save landing meanwhile waits for it before starting its own.
pub(crate) async fn retire_channel(
    registry: &ChannelRegistry,
    name: &str,
    channel: Arc<dyn Channel>,
) -> bool {
    let frames = registry.replaced(name);
    frames.record(Arc::clone(&channel));
    stop_listeners(&frames, None).await;
    registry.unregister_if(&channel)
}

/// Stop `old` and, once its frame has ended, take it out of the registry — unless the registry
/// holds a channel registered since, which is the live one by then. The two log lines are the whole
/// of it; stopping and unregistering are [`retire_channel`]'s.
pub(crate) async fn retire_listener(
    registry: &ChannelRegistry,
    name: &'static str,
    old: Option<Arc<dyn Channel>>,
) {
    let Some(old) = old else {
        // The credential is gone and nothing is registered, so nothing will register this transport
        // again: a binding left behind is a retired channel rather than one still coming up, and a
        // notice must not wait for it.
        registry.undeclare_if_unregistered(name);
        return;
    };
    if retire_channel(registry, name, old).await {
        // The transport is gone and nothing re-registered it while it wound down, so a binding left
        // behind belongs to a retired transport. Asked after the removal, so a credential saved
        // meanwhile — which declares and registers its own listener — keeps its declaration.
        registry.undeclare_if_unregistered(name);
        tracing::info!(
            channel = name,
            "the credential was cleared — the listener stopped"
        );
    } else {
        tracing::info!(
            channel = name,
            "the credential was cleared — a channel registered since is live"
        );
    }
}

/// The hand-over half of [`restart`], in a task of its own so a caller that goes away cannot
/// desynchronise the registry from the listener.
///
/// `new` is the channel about to start and is never stopped here: a stop fires its cancel token, so
/// the listener started right after would return at once.
pub(crate) async fn hand_over_listener(
    frames: Arc<ReplacedChannels>,
    new: Arc<dyn Channel>,
    tx: tokio::sync::mpsc::Sender<ChannelMessage>,
) {
    stop_listeners(&frames, Some(&new)).await;
    if let Err(e) = new.listen(tx).await {
        tracing::error!(channel = new.name(), error = %e, "channel listener error after a hot reload");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::channels::contract::{SendFailure, SendMessage, SendOutcome};
    use std::sync::atomic::{AtomicBool, Ordering};

    /// A transport stand-in: it records that it was stopped and reports whether its frame ended.
    /// Enough to prove the machinery without a real listener.
    struct FakeChannel {
        finishes: bool,
        stopped: Arc<AtomicBool>,
    }

    #[async_trait::async_trait]
    impl Channel for FakeChannel {
        async fn send(&self, _message: &SendMessage) -> Result<SendOutcome, SendFailure> {
            Ok(SendOutcome::default())
        }
        async fn listen(
            &self,
            _tx: tokio::sync::mpsc::Sender<ChannelMessage>,
        ) -> anyhow::Result<()> {
            Ok(())
        }
        fn name(&self) -> &'static str {
            "test-transport"
        }
        async fn stop(&self) -> anyhow::Result<bool> {
            self.stopped.store(true, Ordering::SeqCst);
            Ok(self.finishes)
        }
    }

    fn fake(finishes: bool, stopped: &Arc<AtomicBool>) -> Arc<dyn Channel> {
        Arc::new(FakeChannel {
            finishes,
            stopped: Arc::clone(stopped),
        })
    }

    /// A name the product does not serve is not a rebuild: nothing is touched, and nothing is
    /// reported as rebuilt.
    #[test]
    fn a_name_the_product_does_not_serve_rebuilds_nothing() {
        assert!(!restart("no-such-transport").unwrap());
    }

    /// A start refuses a name this product does not serve before it touches anything: `Err` means
    /// the bot is not served, which is what the local/cloud switch relies on.
    #[tokio::test]
    #[serial_test::serial(credential_owners)]
    async fn a_start_refuses_a_name_the_product_does_not_serve() {
        let error = start("no-such-transport")
            .await
            .expect_err("nothing is registered under the name");
        assert!(
            error
                .to_string()
                .contains("serves no channel named no-such-transport"),
            "{error}"
        );
    }

    /// A hand-over stops every frame the name has moved past and drops the ones that finished, but
    /// never the listener it is about to start — and it leaves that one under the name, so the next
    /// hand-over finds it.
    #[tokio::test]
    async fn a_hand_over_waits_out_every_frame_but_the_one_it_starts() {
        let frames = ReplacedChannels::default();
        let (old_stopped, starting_stopped) = (
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
        );
        let old = fake(true, &old_stopped);
        let starting = fake(true, &starting_stopped);
        frames.record(Arc::clone(&old));
        frames.record(Arc::clone(&starting));

        stop_listeners(&frames, Some(&starting)).await;

        assert!(
            old_stopped.load(Ordering::SeqCst),
            "the replaced frame is stopped"
        );
        assert!(
            !starting_stopped.load(Ordering::SeqCst),
            "a stop fires the cancel token of the listener about to start"
        );
        assert_eq!(
            frames.snapshot().len(),
            1,
            "a finished frame is dropped; the starting one is kept"
        );
    }

    /// A credential cleared with nothing registered means nothing will register the transport
    /// again: the binding left behind belongs to a retired transport, not one still coming up.
    #[tokio::test]
    async fn a_cleared_credential_with_nothing_registered_undeclares_the_transport() {
        let registry = ChannelRegistry::default();
        registry.declare("test-transport");

        retire_listener(&registry, "test-transport", None).await;

        assert!(!registry.declares("test-transport"));
    }

    /// A cleared credential stops the listener that was serving and waits its frame out before it
    /// withdraws the declaration — so a credential saved meanwhile keeps its own.
    #[tokio::test]
    async fn a_cleared_credential_waits_out_the_listener_it_stops() {
        let registry = ChannelRegistry::default();
        let stopped = Arc::new(AtomicBool::new(false));
        let old = fake(true, &stopped);
        registry.register(Arc::clone(&old));
        registry.declare("test-transport");

        retire_listener(&registry, "test-transport", Some(old)).await;

        assert!(stopped.load(Ordering::SeqCst));
        assert!(
            registry.get("test-transport").is_none(),
            "the stopped listener is gone"
        );
        assert!(
            !registry.declares("test-transport"),
            "nothing will register the transport again"
        );
    }
}
