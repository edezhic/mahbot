//! The one place the configured transport is constructed, registered and retired.
//!
//! [`registry`](crate::channels::registry) holds what is live; this puts the configured transport
//! there and takes it away. It is the product's side of the interface: that transport is built here
//! and nowhere else, and everything this asks of a live one — a stop, a drain, a wait — goes through
//! [`Channel`], never through the transport's own functions. The product's local relay drives its
//! listener through here too (`stop_telegram`, `start_telegram`, `restart_telegram`,
//! `listener_base`), so the service that serves a transport never reaches into it.
//!
//! A listener is never rebuilt in place: a fresh instance carries a fresh intake claim, and that
//! claim is what makes the replacement take over what the listener it replaced left held. So every
//! change of a credential, or of the base a channel talks to, replaces the instance in the registry
//! and waits out every frame the name has moved past before the new one polls.

use crate::channels::registry::{ChannelRegistry, ReplacedChannels, channel_registry};
use crate::channels::telegram::{NAME, TelegramChannel};
use crate::channels::{Channel, ChannelMessage, ChannelServices};
use std::sync::Arc;

/// The services the product's channel is handed, installed once at boot by the binary because one
/// of them — the local relay — is a service of the product's own.
static SERVICES: std::sync::OnceLock<ChannelServices> = std::sync::OnceLock::new();

/// Install them. Once per process: a second install keeps the first, so nothing swaps them under a
/// live listener.
pub fn install(services: ChannelServices) {
    let _ = SERVICES.set(services);
}

/// The installed services, when the boot has installed them.
///
/// Public because the binary's dispatch loop reads the same settings a channel does — the model
/// lists its pickers show — and because a caller that can run before the boot installs them reports
/// that rather than panicking.
#[must_use]
pub fn try_services() -> Option<&'static ChannelServices> {
    SERVICES.get()
}

/// Start the channel the configured mode serves, for the life of the process: build it, register
/// it, and listen.
pub async fn run_configured_channel(tx: tokio::sync::mpsc::Sender<ChannelMessage>) {
    let Some(services) = try_services().cloned() else {
        tracing::error!("the channel services are not installed — no listener starts");
        return;
    };
    let Some(channel) = TelegramChannel::from_services(services) else {
        tracing::warn!("Telegram: the configured mode has no Bot API endpoint yet");
        return;
    };
    let channel = Arc::new(channel);
    // Register commands with the Bot API (fire-and-forget, non-blocking).
    tokio::spawn({
        let tc = Arc::clone(&channel);
        async move {
            tc.set_my_commands().await;
        }
    });
    let channel: Arc<dyn Channel> = channel;
    channel_registry().register(Arc::clone(&channel));
    if let Err(e) = channel.listen(tx).await {
        tracing::error!(error = %e, "Telegram listener error");
    }
}

/// Declare the transport the configured mode will serve, before its listener is spawned.
///
/// The live channel appears only once the Bot API endpoint is settled, and the boot's own notices go
/// out in that window: a binding for `telegram` has to read as "coming up" rather than "retired"
/// while the listener prepares. With no token there is nothing to declare — a binding left behind
/// then belongs to a retired transport.
pub fn declare_configured() {
    let Some(services) = try_services() else {
        return;
    };
    if services.settings.credential().is_some() {
        channel_registry().declare(NAME);
    }
}

/// Rebuild the channel registered under `name` on its stored configuration, and report whether a
/// transport was rebuilt. `Ok(false)` for a name this product does not serve.
///
/// This is what a credential change reaches: the instance is replaced in the registry and the one
/// it replaced is waited out, so the bot is never polled twice on one token.
pub(crate) fn restart(name: &str) -> anyhow::Result<bool> {
    match name {
        NAME => {
            restart_telegram()?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// The Bot API base the registered listener was built for: the supervisor compares it with the
/// endpoint serving, so a relay restarted on a fresh port is followed.
#[must_use]
pub(crate) fn listener_base() -> Option<String> {
    channel_registry().get(NAME)?.endpoint()
}

/// Start the listener the current mode serves. When the mode is the local relay this is the step
/// that makes a switch real: a token-bearing request is what logs the bot into that server. `Err`
/// therefore means the bot is not being served at all.
pub(crate) async fn start_telegram() -> anyhow::Result<()> {
    let services = try_services().ok_or_else(|| {
        anyhow::anyhow!(
            "the channel services are not installed — the Telegram listener cannot start"
        )
    })?;
    let token = services
        .settings
        .credential()
        .ok_or_else(|| anyhow::anyhow!("Telegram has no bot token configured"))?;
    // The switch's own first token-bearing request against the base it just moved the bot to, and
    // what logs it in there: a rejected token is reported before any listener is built.
    TelegramChannel::validate_token(services, &token).await?;
    restart_telegram()
}

/// Stop the listener and wait until the frame holding its events has ended: everything it held is
/// then handed on or left held, which is the state a switch needs before it takes the bot out of
/// one server. The retirement itself is [`retire_channel`]'s.
pub(crate) async fn stop_telegram() -> anyhow::Result<()> {
    let registry = channel_registry();
    let frames = registry.replaced(NAME);
    match registry.get(NAME) {
        Some(current) => {
            retire_channel(registry, Arc::clone(&current)).await;
        }
        // Nothing is registered, but a frame an earlier attempt left is still polling the side we
        // leave.
        None => stop_listeners(&frames, None).await,
    }
    // The wait is bounded, so the caller has to know about a listener still finishing: logging the
    // bot out of the cloud meanwhile would leave two pollers on one token.
    let mut still_running = false;
    for frame in frames.snapshot() {
        if !frame.stop().await.unwrap_or(false) {
            still_running = true;
        }
    }
    if still_running {
        return Err(anyhow::anyhow!(
            "the Telegram listener is still finishing the batch it held"
        ));
    }
    Ok(())
}

/// Stop and wait out every listener of the name's own that may still hold events: the channels a
/// replace moved past ([`ReplacedChannels`]). `starting` is never stopped ([`hand_over_listener`])
/// and is left in the list, so a later hand-over still finds it. The list is taken from the name's
/// own record so every hand-over waits for the same frames — a chain the channels carried would be
/// consumed by whichever walked it first. A frame still open past the wait bound is left there, so
/// the next hand-over waits it again.
async fn stop_listeners(frames: &ReplacedChannels, starting: Option<&Arc<dyn Channel>>) {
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

/// Hot-reload the bot listener on the stored token, no application restart needed.
///
/// The hand-over runs in a task of its own, so the caller's answer comes as soon as the registry
/// holds the new channel. With a token the pipeline is resolved (no listener without it) and the
/// hand-over then cancels and waits out every listener the replace moved past; the token is used as
/// given — the paths that must prove a listener starts validate it first. Without one the old
/// listener is cancelled and the channel unregistered once its frame has ended, unless a token
/// saved meanwhile took its place; it keeps serving outbound sends while it winds down.
pub(crate) fn restart_telegram() -> anyhow::Result<()> {
    let registry = channel_registry();
    // A listener is only ever rebuilt by a running product, so a missing bundle is the same
    // boot-order failure the message pipeline check below reports.
    let services = try_services().ok_or_else(|| {
        anyhow::anyhow!(
            "the channel services are not installed — the Telegram listener cannot start"
        )
    })?;

    if services
        .settings
        .credential()
        .is_some_and(|token| !token.trim().is_empty())
    {
        // The pipeline is resolved before anything is touched — no platform call, no registry entry
        // — so a missing one is reported rather than leaving a token the product never applied
        // looking saved.
        let Some(tx) = crate::MESSAGE_TX.get().cloned() else {
            anyhow::bail!(
                "the message pipeline is not running — the Telegram listener cannot start"
            );
        };

        // Validating here would be a second token-bearing request for one save: the proving paths
        // do that, and a rebuild reuses a token that has already served.
        let telegram_arc = Arc::new(TelegramChannel::from_services(services.clone()).ok_or_else(
            || {
                anyhow::anyhow!(
                    "the local Telegram Bot API server has no endpoint yet — the listener cannot start"
                )
            },
        )?);

        // Register commands with Telegram API (fire-and-forget, non-blocking).
        tokio::spawn({
            let tc = Arc::clone(&telegram_arc);
            async move {
                tc.set_my_commands().await;
            }
        });

        let new_channel: Arc<dyn Channel> = telegram_arc;

        // Atomically replace in the registry — no gap where "telegram" returns None.
        let frames = registry.replaced(NAME);
        registry.declare(NAME);
        registry.replace(Arc::clone(&new_channel));

        tokio::spawn(hand_over_listener(frames, new_channel, tx));
        tracing::info!("Telegram bot listener restarting with new token");
    } else {
        // Token cleared — stop the old listener and unregister it once it has ended.
        let old_channel = registry.get(NAME);
        tokio::spawn(async move { retire_listener(registry, old_channel).await });
    }

    Ok(())
}

/// Stop the listener `channel` runs and take it out of the registry once its frame has ended,
/// reporting whether the registry still held it. The channel is recorded among the frames a
/// hand-over waits out, so a save landing meanwhile waits for it before starting its own.
async fn retire_channel(registry: &ChannelRegistry, channel: Arc<dyn Channel>) -> bool {
    let frames = registry.replaced(NAME);
    frames.record(Arc::clone(&channel));
    stop_listeners(&frames, None).await;
    registry.unregister_if(&channel)
}

/// Stop `old` and, once its frame has ended, take it out of the registry — unless the registry
/// holds a channel registered since, which is the live one by then. The two log lines are the whole
/// of it; stopping and unregistering are [`retire_channel`]'s.
async fn retire_listener(registry: &ChannelRegistry, old: Option<Arc<dyn Channel>>) {
    let Some(old) = old else {
        // The token is gone and nothing is registered, so nothing will register this transport
        // again: a binding left behind is a retired channel rather than one still coming up, and a
        // notice must not wait for it.
        registry.undeclare_if_unregistered(NAME);
        return;
    };
    if retire_channel(registry, old).await {
        // The transport is gone and nothing re-registered it while it wound down, so a binding left
        // behind belongs to a retired transport. Asked after the removal, so a token saved meanwhile
        // — which declares and registers its own listener — keeps its declaration.
        registry.undeclare_if_unregistered(NAME);
        tracing::info!("Telegram bot token cleared — listener stopped");
    } else {
        tracing::info!("Telegram bot token cleared — a channel registered since is live");
    }
}

/// The hand-over half of [`restart_telegram`], in a task of its own so a caller that goes away
/// cannot desynchronise the registry from the listener.
///
/// `new` is the channel about to start and is never stopped here: a stop fires its cancel token, so
/// the listener started right after would return at once.
async fn hand_over_listener(
    frames: Arc<ReplacedChannels>,
    new: Arc<dyn Channel>,
    tx: tokio::sync::mpsc::Sender<ChannelMessage>,
) {
    stop_listeners(&frames, Some(&new)).await;
    if let Err(e) = new.listen(tx).await {
        tracing::error!(error = %e, "Telegram listener error after hot-reload");
    }
}

/// The hand-over itself: what a replaced listener leaves held, who waits it out, and what the
/// registry holds once a save has landed. Driven through the frames and the registry this module
/// owns, with a channel the transport builds for a check over its fake Bot API.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::channels::telegram::tests::{
        FakeTelegram, OBSERVABLE_TIMEOUT, channel, next_message, test_store, test_text_update,
        test_update, until,
    };
    use std::time::Duration;

    #[tokio::test(flavor = "multi_thread")]
    #[serial_test::serial(drain)] // serializes the process-global drain flag
    async fn a_token_change_hands_over_what_the_replaced_listener_held_once() {
        // Two tokens the platform maps to one account: a rotation, not a new bot.
        let fake = FakeTelegram::start(&[("token-a", 700), ("token-b", 700)]);
        fake.push_batch("token-a", vec![test_update(&[])]);
        let (store, _dir) = test_store().await;

        // The listener being replaced cannot hand its burst on — its sink is gone — which is what
        // leaves the event held for the replacement to take up.
        let old: std::sync::Arc<dyn Channel> =
            std::sync::Arc::new(channel("token-a", &fake, &store));
        let (tx, rx) = tokio::sync::mpsc::channel(8);
        let listener = tokio::spawn({
            let old = std::sync::Arc::clone(&old);
            async move {
                let _ = old.listen(tx).await;
            }
        });
        drop(rx);
        until("the record holds the event", || async {
            !store.held_ids("700").await.is_empty()
        })
        .await;

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let new: std::sync::Arc<dyn Channel> =
            std::sync::Arc::new(channel("token-b", &fake, &store));
        let registry = crate::channels::ChannelRegistry::default();
        registry.register(std::sync::Arc::clone(&old));
        let frames = registry.replaced("telegram");
        registry.replace(std::sync::Arc::clone(&new));
        let hand_over = tokio::spawn(hand_over_listener(frames, new, tx));

        let msg = next_message(&mut rx, "the event the replaced listener held").await;
        assert_eq!(msg.content, "hello");
        until("the hand-over settles the recovered event", || async {
            store.held_ids("700").await.is_empty()
        })
        .await;
        assert!(
            tokio::time::timeout(
                crate::channels::telegram::group::QUIET_WINDOW * 2,
                rx.recv()
            )
            .await
            .is_err(),
            "a recovered event must be handed on exactly once"
        );
        listener.abort();
        hand_over.abort();
    }

    /// A token cleared and then set again must not cost the channel live by then: sends and a later
    /// restart reach the listener through the registry, so a teardown removing its channel by name
    /// would stop every Telegram send after a quick clear-then-set. Both the teardown and the save's
    /// hand-over wait on the one frame the cleared listener runs.
    #[tokio::test(flavor = "multi_thread")]
    #[serial_test::serial(drain)] // serializes the process-global drain flag
    async fn a_clear_then_set_releases_both_waiters_and_keeps_its_channel() {
        let fake = FakeTelegram::start(&[("token-a", 700), ("token-b", 700)]);
        fake.push_batch("token-a", vec![test_update(&[])]);
        let (store, _dir) = test_store().await;

        let registry = crate::channels::ChannelRegistry::default();

        // The cleared listener holds a burst it cannot hand on: no pipeline room, so its frame is open.
        let (tx, mut rx) = tokio::sync::mpsc::channel(1);
        tx.send(ChannelMessage::default())
            .await
            .expect("the pipeline accepts the message that fills it");
        let old: std::sync::Arc<dyn Channel> =
            std::sync::Arc::new(channel("token-a", &fake, &store));
        registry.register(std::sync::Arc::clone(&old));
        let listener = tokio::spawn({
            let old = std::sync::Arc::clone(&old);
            async move {
                let _ = old.listen(tx).await;
            }
        });
        until("the intake takes the event on", || async {
            !store.held_ids("700").await.is_empty()
        })
        .await;

        let frames = registry.replaced("telegram");
        let teardown = retire_listener(&registry, Some(std::sync::Arc::clone(&old)));
        tokio::pin!(teardown);
        assert!(
            tokio::time::timeout(Duration::from_millis(200), &mut teardown)
                .await
                .is_err(),
            "the clear's teardown must wait for the replaced listener's frame"
        );

        let new: std::sync::Arc<dyn Channel> =
            std::sync::Arc::new(channel("token-b", &fake, &store));
        registry.replace(std::sync::Arc::clone(&new));
        let mut hand_over = tokio::spawn({
            let frames = std::sync::Arc::clone(&frames);
            let new = std::sync::Arc::clone(&new);
            async move { stop_listeners(&frames, Some(&new)).await }
        });
        assert!(
            tokio::time::timeout(Duration::from_millis(200), &mut hand_over)
                .await
                .is_err(),
            "the hand-over's wait must park on the replaced listener's frame"
        );

        rx.recv()
            .await
            .expect("the message that filled the pipeline");
        let msg = next_message(&mut rx, "the burst the cleared listener held").await;
        assert_eq!(msg.content, "hello");
        tokio::time::timeout(OBSERVABLE_TIMEOUT, teardown)
            .await
            .expect("the clear's teardown must finish once the frame has ended");
        tokio::time::timeout(OBSERVABLE_TIMEOUT, hand_over)
            .await
            .expect("the hand-over waiting on the frame must finish with it")
            .expect("the hand-over task must not panic");

        assert!(
            registry
                .get("telegram")
                .is_some_and(|live| std::sync::Arc::ptr_eq(&live, &new)),
            "the channel that is live after a quick clear-then-set must stay registered"
        );
        listener.abort();
    }

    /// A hand-over never stops the channel it is about to start, even when that channel is in the
    /// frames list under the name — the state a superseded save leaves, its replace having moved past
    /// the channel the earlier save built whose hand-over has not run yet. A stop would fire its cancel
    /// token, so the listener started right after would return at once.
    #[tokio::test(flavor = "multi_thread")]
    #[serial_test::serial(drain)] // serializes the process-global drain flag
    async fn a_hand_over_never_stops_the_channel_it_is_about_to_start() {
        let fake = FakeTelegram::start(&[("token-a", 700)]);
        fake.push_batch("token-a", vec![test_text_update(1, "own")]);
        let (store, _dir) = test_store().await;

        let registry = crate::channels::ChannelRegistry::default();
        let frames = registry.replaced("telegram");
        let new: std::sync::Arc<dyn Channel> =
            std::sync::Arc::new(channel("token-a", &fake, &store));
        // Two saves in a row, each replacing what the one before built: the second replaces `new`.
        registry.replace(std::sync::Arc::clone(&new));
        registry.replace(std::sync::Arc::new(channel("token-a", &fake, &store)));

        stop_listeners(&frames, Some(&new)).await;

        assert!(
            frames
                .snapshot()
                .iter()
                .any(|held| std::sync::Arc::ptr_eq(held, &new)),
            "a hand-over retired the channel it is about to start"
        );
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let listener = tokio::spawn({
            let new = std::sync::Arc::clone(&new);
            async move {
                let _ = new.listen(tx).await;
            }
        });
        let msg = next_message(&mut rx, "the batch of the channel a hand-over left alone").await;
        assert_eq!(msg.content, "own");
        listener.abort();
    }

    /// The other half of a clear: when nothing took the cleared channel's place while its teardown
    /// waited, it must not stay registered — sends would reach a listener no longer running.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_cleared_token_takes_its_channel_out_of_the_registry() {
        let fake = FakeTelegram::start(&[("token-a", 700)]);
        let (store, _dir) = test_store().await;

        let registry = crate::channels::ChannelRegistry::default();
        let old: std::sync::Arc<dyn Channel> =
            std::sync::Arc::new(channel("token-a", &fake, &store));
        registry.register(std::sync::Arc::clone(&old));

        retire_listener(&registry, Some(old)).await;
        assert!(
            registry.get("telegram").is_none(),
            "a cleared token must leave no channel behind"
        );
    }

    /// Saves landing on each other's heels: each is answered with the channel the previous one built,
    /// whose listener has not begun, while the frame that really holds events is still open. The wait
    /// cannot live on the channels — whichever hand-over walks such a chain first consumes it, and the
    /// next save would start a listener over a frame still holding undelivered events, reaching the
    /// pipeline twice with the same content. It lives under the channel's name.
    #[tokio::test(flavor = "multi_thread")]
    #[serial_test::serial(drain)] // serializes the process-global drain flag
    async fn a_save_landing_on_another_waits_out_the_frame_that_holds_events() {
        let fake = FakeTelegram::start(&[
            ("token-a", 700),
            ("token-b", 700),
            ("token-c", 700),
            ("token-d", 700),
        ]);
        fake.push_batch("token-a", vec![test_update(&[])]);
        fake.push_batch("token-b", vec![test_text_update(2, "from-b")]);
        fake.push_batch("token-c", vec![test_text_update(3, "from-c")]);
        fake.push_batch("token-d", vec![test_text_update(4, "from-d")]);
        let (store, _dir) = test_store().await;

        let registry = crate::channels::ChannelRegistry::default();

        // The listener every save replaces holds a burst it cannot hand on (no pipeline room).
        let (tx, mut rx) = tokio::sync::mpsc::channel(1);
        tx.send(ChannelMessage::default())
            .await
            .expect("the pipeline accepts the message that fills it");
        let old: std::sync::Arc<dyn Channel> =
            std::sync::Arc::new(channel("token-a", &fake, &store));
        registry.register(std::sync::Arc::clone(&old));
        let listener = tokio::spawn({
            let old = std::sync::Arc::clone(&old);
            async move {
                let _ = old.listen(tx).await;
            }
        });
        until("the intake takes the event on", || async {
            !store.held_ids("700").await.is_empty()
        })
        .await;

        let first_channel = std::sync::Arc::new(channel("token-b", &fake, &store));
        let second_channel = std::sync::Arc::new(channel("token-c", &fake, &store));
        let third_channel = std::sync::Arc::new(channel("token-d", &fake, &store));
        // The registry takes each as the interface; the checks below also hold the concrete channel,
        // because only it can say whether its own listener began.
        let first = std::sync::Arc::clone(&first_channel) as std::sync::Arc<dyn Channel>;
        let second = std::sync::Arc::clone(&second_channel) as std::sync::Arc<dyn Channel>;
        let third = std::sync::Arc::clone(&third_channel) as std::sync::Arc<dyn Channel>;
        let frames = registry.replaced("telegram");

        let (tx_first, mut rx_first) = tokio::sync::mpsc::channel(8);
        let (tx_second, mut rx_second) = tokio::sync::mpsc::channel(8);
        let (tx_third, mut rx_third) = tokio::sync::mpsc::channel(8);
        registry.replace(std::sync::Arc::clone(&first));
        let hand_over_first = tokio::spawn(hand_over_listener(
            std::sync::Arc::clone(&frames),
            std::sync::Arc::clone(&first),
            tx_first,
        ));
        registry.replace(std::sync::Arc::clone(&second));
        let hand_over_second = tokio::spawn(hand_over_listener(
            std::sync::Arc::clone(&frames),
            std::sync::Arc::clone(&second),
            tx_second,
        ));
        registry.replace(std::sync::Arc::clone(&third));
        let hand_over_third = tokio::spawn(hand_over_listener(
            std::sync::Arc::clone(&frames),
            std::sync::Arc::clone(&third),
            tx_third,
        ));

        // While the frame holding the event stays open, no later save's listener may begin, on pain of
        // taking that event over as it is handed on. The check holds the frame open while it looks, and
        // the negative wait is the shape the property takes: `probe` must not come true.
        let save_listeners = [&first_channel, &second_channel, &third_channel];
        assert!(
            tokio::time::timeout(crate::channels::telegram::group::QUIET_WINDOW * 2, async {
                while !save_listeners.iter().any(|listener| listener.running()) {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .is_err(),
            "a save's listener began before the frame that holds events ended"
        );

        // Make room: the replaced frame ends, handing its burst on and settling it, and only then can
        // the hand-overs' listeners begin. Each was parked on that frame, so its end releases all.
        rx.recv()
            .await
            .expect("the message that filled the pipeline");
        let msg = next_message(&mut rx, "the event the replaced listener held").await;
        assert_eq!(msg.content, "hello");
        until("the replaced frame settles the event", || async {
            store.held_ids("700").await.is_empty()
        })
        .await;
        tokio::time::timeout(OBSERVABLE_TIMEOUT, hand_over_first)
            .await
            .expect("a hand-over waiting on the frame must finish with it")
            .expect("the hand-over task must not panic");
        tokio::time::timeout(OBSERVABLE_TIMEOUT, hand_over_second)
            .await
            .expect("a hand-over waiting on the frame must finish with it")
            .expect("the hand-over task must not panic");

        // Only the last save's listener began: the event is not handed on again, it serves its batch.
        let msg = next_message(
            &mut rx_third,
            "the last save's listener takes up its own poll",
        )
        .await;
        let carried: Vec<&str> = std::iter::once(msg.content.as_str())
            .chain(msg.parts.iter().map(|part| part.content.as_str()))
            .collect();
        assert!(
            carried.contains(&"from-d"),
            "the listener that came last must take up its own batch: {carried:?}"
        );
        assert!(
            !carried.contains(&"hello"),
            "the event the replaced frame handed on must not reach the listener that came last: {carried:?}"
        );
        let handed_on_twice = tokio::time::timeout(
            crate::channels::telegram::group::QUIET_WINDOW * 2,
            rx_third.recv(),
        )
        .await;
        assert!(
            handed_on_twice.is_err(),
            "the event the replaced frame handed on was handled a second time"
        );
        // And the channels the earlier saves built serve their own batches at most, never the event.
        for (rx, what) in [
            (&mut rx_first, "the first save's channel"),
            (&mut rx_second, "the second save's channel"),
        ] {
            while let Ok(Some(msg)) = tokio::time::timeout(
                crate::channels::telegram::group::QUIET_WINDOW * 2,
                rx.recv(),
            )
            .await
            {
                let carried: Vec<&str> = std::iter::once(msg.content.as_str())
                    .chain(msg.parts.iter().map(|part| part.content.as_str()))
                    .collect();
                assert!(
                    !carried.contains(&"hello"),
                    "{what} handed on the event the replaced frame held: {carried:?}"
                );
            }
        }
        assert!(
            registry
                .get("telegram")
                .is_some_and(|live| std::sync::Arc::ptr_eq(&live, &third)),
            "the listener that came last is the one the registry holds"
        );
        listener.abort();
        hand_over_third.abort();
    }
}
