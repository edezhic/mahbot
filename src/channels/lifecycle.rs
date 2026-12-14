//! The generic channel lifecycle: the one place a registered transport is built, registered,
//! replaced and retired, by name. [`registry`](crate::channels::registry) holds what is live. Which
//! transports exist is not this module's to know: the composition root registers each one's
//! constructor and the services it is built from.
//!
//! A listener is never rebuilt in place: a fresh instance carries a fresh intake claim, which is
//! what makes the replacement take over what the one it replaced left held. So a credential or base
//! change replaces the instance and waits out every frame the name moved past.

use crate::channels::registry::{ChannelRegistry, ReplacedChannels, channel_registry};
use crate::channels::{Channel, ChannelMessage, ChannelServices};
use crate::util::UnwrapPoison;
use std::sync::Arc;

/// How a transport is built from the services the product hands it, or why it cannot start yet.
type Build = fn(ChannelServices) -> anyhow::Result<Arc<dyn Channel>>;

/// The transports the product serves, by name.
static REGISTERED: std::sync::Mutex<Vec<(&'static str, Build)>> = std::sync::Mutex::new(Vec::new());

/// The services every channel is built from, installed once at boot: one of them, the local relay,
/// is the product's own.
static SERVICES: std::sync::OnceLock<ChannelServices> = std::sync::OnceLock::new();

pub(crate) fn register(name: &'static str, build: Build) {
    let mut registered = REGISTERED.lock().unwrap_poison();
    match registered.iter_mut().find(|(held, _)| *held == name) {
        Some(held) => held.1 = build,
        None => registered.push((name, build)),
    }
}

/// Install the services a channel is handed. Once per process: a second install keeps the first.
pub(crate) fn install(services: ChannelServices) {
    let _ = SERVICES.set(services);
}

pub(crate) fn try_services() -> Option<&'static ChannelServices> {
    SERVICES.get()
}

fn registration(name: &str) -> Option<Build> {
    REGISTERED
        .lock()
        .unwrap_poison()
        .iter()
        .find(|(held, _)| *held == name)
        .map(|(_, build)| *build)
}

fn not_served(name: &str) -> anyhow::Error {
    anyhow::anyhow!("this product serves no channel named {name}")
}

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

/// Declare the transports the configured mode will serve before their listeners spawn: a binding
/// must read as coming up, not retired. A transport with no stored credential is not declared.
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

/// Rebuild the channel under `name` on its stored configuration; `Ok(false)` for an unserved name.
/// The replaced instance is waited out, so a bot is never polled twice on one credential.
pub(crate) fn restart(name: &'static str) -> anyhow::Result<bool> {
    if registration(name).is_none() {
        return Ok(false);
    }
    let registry = channel_registry();
    if crate::channels::stored_credential(name).is_some() {
        // Resolved first, so a missing pipeline is reported rather than leaving an unapplied
        // credential looking saved.
        let Some(tx) = crate::MESSAGE_TX.get().cloned() else {
            anyhow::bail!("the message pipeline is not running — the {name} listener cannot start");
        };
        // Validating here would be a second credential-bearing request for one save.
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
        let old = registry.get(name);
        tokio::spawn(async move { retire_listener(registry, name, old).await });
    }
    Ok(true)
}

/// Start the listener the current mode serves; for the local relay a credential-bearing request is
/// what logs the bot into that server, so `Err` means it is not served. The switch checks the
/// credential first; the check here is the race guard.
pub(crate) async fn start(name: &'static str) -> anyhow::Result<()> {
    // `Err` means not served at all, so an unserved name is refused first.
    if registration(name).is_none() {
        return Err(not_served(name));
    }
    // The switch's first credential-bearing request against the new base, and what logs it in.
    crate::channels::validate_stored_credential(name).await?;
    // Registered above, so this rebuilds rather than answering `false`.
    restart(name)?;
    Ok(())
}

/// Stop the listener `name` runs and wait until its frame has ended — the state a switch needs
/// before taking the bot out of one server.
pub(crate) async fn stop(name: &'static str) -> anyhow::Result<()> {
    let registry = channel_registry();
    let frames = registry.replaced(name);
    match registry.get(name) {
        Some(current) => {
            retire_channel(registry, name, Arc::clone(&current)).await;
        }
        // Nothing is registered, but a frame an earlier attempt left is still polling.
        None => stop_listeners(&frames, None).await,
    }
    // The wait is bounded, so the caller learns of a listener still finishing.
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

/// The endpoint the registered listener was built for.
pub(crate) fn listener_base(name: &str) -> Option<String> {
    channel_registry().get(name)?.endpoint()
}

/// Stop and wait out every listener the name moved past; `starting` is never stopped
/// ([`hand_over_listener`]) and stays in the list. The list is the name's own record, so every
/// hand-over waits the same frames.
pub(crate) async fn stop_listeners(frames: &ReplacedChannels, starting: Option<&Arc<dyn Channel>>) {
    for frame in frames.snapshot() {
        if starting.is_some_and(|starting| Arc::ptr_eq(starting, &frame)) {
            continue;
        }
        // A finished frame is dropped; one still winding down stays for the next hand-over.
        if frame.stop().await.unwrap_or(false) {
            frames.retire(&frame);
        }
    }
}

/// Stop the listener `channel` runs and take it out of the registry once its frame has ended;
/// report whether it still held it.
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

/// Stop `old` and, once its frame has ended, take it out of the registry — unless one was
/// registered since.
pub(crate) async fn retire_listener(
    registry: &ChannelRegistry,
    name: &'static str,
    old: Option<Arc<dyn Channel>>,
) {
    let Some(old) = old else {
        // Nothing is registered, so a binding left behind is a retired channel and a notice must
        // not wait.
        registry.undeclare_if_unregistered(name);
        return;
    };
    if retire_channel(registry, name, old).await {
        // Nothing re-registered it while it wound down, so the binding is retired. Asked after the
        // removal, so a credential saved meanwhile keeps its declaration.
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
/// desynchronise the registry. `new` is never stopped here: a stop fires its cancel token.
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

    /// A start refuses an unserved name before it touches anything.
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

    /// A hand-over stops every frame the name moved past but never the listener it starts.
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

    /// A cleared credential stops the serving listener, waits its frame out, then withdraws the
    /// declaration.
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
