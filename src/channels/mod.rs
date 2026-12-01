//! The shared middle of every conversation: the helpers that move a message between a
//! transport, the persistence layer and the GUI, plus the pieces every transport shares.
//!
//! [`contract`] is the interface itself — neutral types, the [`Channel`] trait and the services a
//! channel is handed, referring to nothing in this product. [`product`] is the product's answer to
//! it, [`lifecycle`] is the generic machinery that builds, registers and retires whatever transport
//! is configured, and [`composition`] is the one place a transport is named: it installs that
//! transport's services, its credential claim and its factory, and serves it. [`registry`] holds
//! what is live. Everything else here is the middle: broadcast-and-persist fan-out, link enrichment,
//! reply references, GUI chat history and drafts, and the dispatch of a channel's own control input
//! ([`dispatch_control_input`]). Not the message routing into an agent
//! (`crate::agent::message_router`).
//!
//! A transport's own code lives in its submodule under this one, and [`composition`] names the one
//! this product serves. The Bot API server a transport can be served from is a product service
//! ([`crate::telegram_bot_api`]), because it has its own release stream and its own journal and
//! outlives every listener.

pub(crate) mod chat_draft;
pub(crate) mod chat_history;
pub mod composition;
pub mod contract;
mod enrichment;
pub mod lifecycle;
pub mod product;
pub mod registry;
pub(crate) mod reply;
pub(crate) mod telegram;
pub use chat_history::run_cap_loop;
pub use contract::{
    Accounts, BurstRecord, Button, Capabilities, Channel, ChannelCredential, ChannelMessage,
    ChannelServices, CredentialOwner, GenerationKind, IntakeJournal, IntakeLedger, Keyboard,
    LocalRelay, MEDIA_MARKER_RE, MediaMarkerKind, MenuCommand, MessageOrigin, Operations, Outbound,
    OutboundHttp, RefusedMarker, RelayMode, ReplyReference, SendFailure, SendMessage, SendOutcome,
    SenderIdentity, Staging, WindDown, has_media_marker, parse_media_marker,
};
pub(crate) use enrichment::marked_transcript;
pub use enrichment::{LinkBudget, enrich_links, enrich_message};
pub use registry::{CHANNEL_REGISTRY, ChannelRegistry, channel_registry};
pub use reply::apply_reply_marker;

/// What one collected burst's parts are joined with: an explicit boundary, so the assistant can
/// tell two messages apart even when the first ends mid-sentence.
pub(crate) const GROUP_PART_SEPARATOR: &str = "\n\n--- next message ---\n\n";

/// The one request the assistant receives for a collected burst: the parts in send order with an
/// explicit boundary between them. A burst of one is its own text, unchanged.
#[must_use]
pub fn compose_group_content(parts: Vec<ChannelMessage>) -> String {
    match <[ChannelMessage; 1]>::try_from(parts) {
        Ok([only]) => only.content,
        Err(parts) => parts
            .iter()
            .map(|part| part.content.as_str())
            .collect::<Vec<_>>()
            .join(GROUP_PART_SEPARATOR),
    }
}

use crate::ChatDirection;
use crate::channels::chat_history::ChatHistoryInsert;
use crate::db;
use crate::util::UnwrapPoison;
use async_trait::async_trait;
use enrichment::has_inbound_temp_marker;
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

const CHANNEL_TYPING_REFRESH_INTERVAL_SECS: u64 = 4;
/// How long the first readiness re-check waits: a relay that is about to register costs the notice
/// no extra latency, and each following wait doubles towards [`USER_DELIVERY_WAIT_CAP`], so a slow
/// one costs a handful of reads rather than a poll per tick.
const USER_DELIVERY_WAIT_FIRST: std::time::Duration = std::time::Duration::from_millis(100);
/// What each following re-check's wait doubles towards.
const USER_DELIVERY_WAIT_CAP: std::time::Duration = std::time::Duration::from_secs(5);
/// How long a channel that *is* registered but reports itself not ready may hold a notice before it
/// is sent anyway: a local relay that failed its start is retried for the life of the process, and a
/// notice must not be held that long. A transport that has not registered yet is not bounded — that
/// is a listener preparing what it needs, and the notice it protects is the one that says the
/// product is back.
const USER_DELIVERY_NOT_READY_LIMIT: std::time::Duration = std::time::Duration::from_secs(120);

/// Deliver one message on one named channel, falling back to the most recent instance a hot reload
/// moved past: a credential switch takes the live channel out of the registry for a moment, and
/// exactly then the owner has to be told what happened.
///
/// No one-off channel is constructed when nothing is registered under the name: there is nothing to
/// send through — such a stand-in would still need a configured token and a served endpoint, and
/// [`ChannelRegistry::get_or_last`] already covers the hand-over window.
pub async fn send_message(channel: &str, message: &SendMessage) -> anyhow::Result<()> {
    let Some(registered) = channel_registry().get_or_last(channel) else {
        anyhow::bail!("the {channel} channel is not registered");
    };
    deliver(registered.as_ref(), message)
        .await
        .map(|_| ())
        .map_err(Into::into)
}

/// Deliver a plain text reply to one address on one named channel — no agent turn, no chat history.
pub async fn send_text(
    channel: &str,
    recipient: &str,
    content: impl Into<String>,
) -> anyhow::Result<()> {
    send_message(channel, &SendMessage::new(content, recipient)).await
}

/// Deliver a plain text reply to the address a message carries, on the channel it came from.
pub async fn reply_to(message: &ChannelMessage, content: impl Into<String>) -> anyhow::Result<()> {
    send_text(&message.channel, &message.reply_target, content).await
}

/// Give `message` to the channel it arrived on when that channel answers control input of its own —
/// a bot command, an action payload, a model picker — and report whether it did.
///
/// Only that one channel is asked, never a scan of the registry for a taker: a board command typed
/// into the GUI must never be read as another transport's. The most recent instance a hot reload
/// moved past answers too ([`ChannelRegistry::get_or_last`]), so a control input arriving while a
/// credential is being replaced is handled rather than dropped. `false` — ordinary content, a
/// button press of no known kind, or a channel fully retired with nothing left to answer with — is
/// the agent's.
pub async fn dispatch_control_input(message: &ChannelMessage) -> bool {
    match channel_registry().get_or_last(&message.channel) {
        Some(channel) => channel.handle_control(message).await,
        None => false,
    }
}

/// What one fan-out delivery did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Delivery {
    /// At least one channel took it.
    Delivered,
    /// The account has no channel that can take a message — no binding, none with an address yet,
    /// only bindings whose transport has been retired, or only ones whose transport has not come up
    /// yet. Nothing was attempted, and this is a supported configuration (a dashboard-only install,
    /// or a notice sent before a listener has finished preparing), not a failure.
    Unbound,
}

/// Deliver a plain text reply to every channel the account is bound to.
///
/// `Err` only when a send was actually attempted and every attempt failed, or when the store that
/// names the bindings could not be read; the error names every failure. [`Delivery::Unbound`] is
/// not one: a notice with nowhere to go is a supported configuration, not a fault.
///
/// The store and the registry can both be absent while boot is still bringing them up — this is
/// called from the failure reports of both — so a missing one is named in an error rather than
/// panicked on. It cannot know whether the owner is reachable before boot finishes, so a caller
/// running inside boot must have settled reachability itself.
pub async fn notify_user(user_name: &str, content: impl Into<String>) -> anyhow::Result<Delivery> {
    let Some(store) = crate::users::store_if_ready() else {
        anyhow::bail!("the user store is not running yet");
    };
    let bindings = store.get_user_channels(user_name).await?;
    notify_bindings(user_name, bindings, content).await
}

/// Where one binding delivers, as the channel that owns it decides.
enum Address {
    /// The channel, and the address it produced for this binding.
    Reachable(Arc<dyn Channel>, String),
    /// The binding holds no address yet — a nickname whose first message has not arrived. Nothing
    /// was attempted and there is nothing wrong: this is the dashboard-only install's own state.
    Waiting,
    /// A stored address the channel would not produce one from.
    Unresolved,
    /// The binding's channel is configured but has not registered yet — its listener is still
    /// preparing what it needs. A notice waits for it.
    Starting,
    /// The binding's channel is neither live nor configured: its transport has been retired while
    /// the rows stay in place. Nothing was attempted, nothing will change by waiting, and nothing
    /// is wrong.
    Retired,
}

/// Resolve one binding to the channel and address it delivers to. The single resolution
/// [`any_reachable`], [`notify_bindings`], [`wait_for_user_delivery`] and the local mirror all use,
/// so a caller that spends a one-off notice only where a send can happen asks the same question the
/// send asks.
fn address_of(user_name: &str, binding: &crate::users::ChannelBinding) -> Address {
    let Some(reply_target) = binding.reply_target.as_deref() else {
        return Address::Waiting;
    };
    // No registry yet is boot's own ordering: every transport is still coming up.
    let Some(registry) = CHANNEL_REGISTRY.get() else {
        return Address::Starting;
    };
    let Some(channel) = registry.get_or_last(&binding.channel) else {
        return if registry.declares(&binding.channel) {
            Address::Starting
        } else {
            Address::Retired
        };
    };
    match channel.resolve_recipient(user_name, reply_target) {
        Some(recipient) => Address::Reachable(channel, recipient),
        None => Address::Unresolved,
    }
}

/// Whether any of `bindings` can take a message right now.
#[must_use]
pub fn any_reachable(user_name: &str, bindings: &[crate::users::ChannelBinding]) -> bool {
    bindings
        .iter()
        .any(|binding| matches!(address_of(user_name, binding), Address::Reachable(..)))
}

/// Deliver `message` through `channel`, noting that a channel which took it is serving — the one
/// place a delivery clears the "has not come up yet" memory, so whichever path delivers clears it.
///
/// A send that failed after the body reached the owner proves the same thing, so it clears it too.
pub(crate) async fn deliver(
    channel: &dyn Channel,
    message: &SendMessage,
) -> Result<SendOutcome, SendFailure> {
    let result = channel.send(message).await;
    let served = match &result {
        Ok(_) => true,
        Err(failure) => failure.delivered,
    };
    if served && let Some(registry) = CHANNEL_REGISTRY.get() {
        registry.note_serving(channel.name());
    }
    result
}

/// Deliver a plain text notice to every channel one account's bindings name. The bindings are the
/// caller's, so a caller running inside boot — where the global store is not up yet — can supply
/// them from the store it already holds.
///
/// Each binding's address is asked of its channel ([`Channel::resolve_recipient`]) rather than sent
/// raw: an address is the channel's to produce.
pub async fn notify_bindings(
    user_name: &str,
    bindings: Vec<crate::users::ChannelBinding>,
    content: impl Into<String>,
) -> anyhow::Result<Delivery> {
    if CHANNEL_REGISTRY.get().is_none() {
        anyhow::bail!("the channel registry is not running yet");
    }
    let content = content.into();
    let mut delivered = false;
    let mut failures = Vec::new();
    for binding in bindings {
        let (channel, recipient) = match address_of(user_name, &binding) {
            Address::Reachable(channel, recipient) => (channel, recipient),
            // Nothing was attempted and there is nothing wrong: a binding with no address yet is a
            // supported configuration (a dashboard-only install).
            Address::Waiting => continue,
            // A configured transport still preparing what it needs. Worth one line at the shipped
            // filter the first time — a relay that never registers is otherwise indistinguishable
            // from an install that never had one — and nothing per notice after that.
            Address::Starting => {
                // The registry holds the memory: a name is reported once until it serves or its
                // transport is declared anew.
                if channel_registry().note_waiting(&binding.channel) {
                    tracing::info!(
                        user_name,
                        channel = binding.channel,
                        "A notice was not sent: the channel has not come up yet"
                    );
                }
                continue;
            }
            // A retired transport whose rows stay in place: nothing will change by waiting, and
            // nothing is wrong.
            Address::Retired => {
                tracing::debug!(
                    user_name,
                    channel = binding.channel,
                    "A notice was not sent: the channel is no longer configured"
                );
                continue;
            }
            Address::Unresolved => {
                failures.push(format!(
                    "{}: the address could not be resolved",
                    binding.channel
                ));
                continue;
            }
        };
        let message = SendMessage::new(content.clone(), recipient);
        match deliver(channel.as_ref(), &message).await {
            Ok(_) => delivered = true,
            Err(failure) => {
                // A body that reached the owner is delivery even when the send then failed — the
                // same reading `deliver` takes of the same signal — so the failure is logged, not
                // reported to the caller as "nobody was told".
                delivered |= failure.delivered;
                failures.push(format!("{}: {failure}", binding.channel));
            }
        }
    }
    if delivered {
        // One channel taking it is the notice delivered; the rest is worth a line in the log, not
        // an error the caller has to read as "nobody was told".
        if !failures.is_empty() {
            tracing::debug!(
                user_name,
                failures = %failures.join("; "),
                "A notice reached some of the account's channels"
            );
        }
        return Ok(Delivery::Delivered);
    }
    if failures.is_empty() {
        return Ok(Delivery::Unbound);
    }
    anyhow::bail!(
        "{user_name} is not reachable on any channel ({})",
        failures.join("; ")
    )
}

/// Wait until every channel the account is bound to can deliver, then send. `false` only when
/// shutdown ended the wait — a channel not up yet is no fault, so the caller sends nothing and
/// keeps its place.
///
/// A binding whose transport is configured but has not registered yet is waited for as long as that
/// takes: its listener installs and starts what it needs first, and losing the notice there is the
/// regression this wait exists to prevent. A channel that *is* registered but reports itself not
/// ready ([`Channel::is_ready`]) is waited for at most [`USER_DELIVERY_NOT_READY_LIMIT`], because a
/// relay that failed its start never becomes ready and a notice must not be held for the life of the
/// process. A binding that cannot become deliverable by waiting at all — no address yet, an address
/// its channel refuses, a retired transport — is not waited for: the send reports what it could not
/// reach.
pub async fn wait_for_user_delivery(user_name: &str) -> bool {
    let mut wait = USER_DELIVERY_WAIT_FIRST;
    let mut not_ready_until = None;
    let mut read_failure_reported = false;
    loop {
        let blocker = match delivery_blocker(user_name).await {
            Ok(blocker) => blocker,
            // A store that cannot be read says nothing about readiness, so it is bounded like a
            // relay that never becomes ready rather than holding the notice for the life of the
            // process — and it is said once, not once per re-check.
            Err(error) => {
                if !read_failure_reported {
                    read_failure_reported = true;
                    tracing::warn!(
                        error = %error,
                        user_name,
                        "Could not read the account's channel bindings; the notice will not wait for them"
                    );
                }
                Blocker::NotReady
            }
        };
        match blocker {
            Blocker::Ready => return true,
            // A transport that has not registered yet is coming up: wait as long as that takes.
            Blocker::ComingUp => {}
            Blocker::NotReady => {
                let limit = *not_ready_until.get_or_insert_with(|| {
                    std::time::Instant::now() + USER_DELIVERY_NOT_READY_LIMIT
                });
                if std::time::Instant::now() >= limit {
                    return true;
                }
            }
        }
        if !crate::shutdown::sleep_or_shutdown(wait).await {
            return false;
        }
        wait = wait.saturating_mul(2).min(USER_DELIVERY_WAIT_CAP);
    }
}

/// What one readiness reading is still waiting for.
enum Blocker {
    /// Every binding that can take a message can take it now.
    Ready,
    /// A configured transport has not registered yet.
    ComingUp,
    /// A registered channel reports it cannot send yet.
    NotReady,
}

/// One reading of what [`wait_for_user_delivery`] waits on: re-asked rather than signalled, because
/// a local relay reports itself ready without knowing who is waiting. The bindings' read is the one
/// fallible part — a store that is not answering is reported, not mistaken for a transport that is
/// coming up.
async fn delivery_blocker(user_name: &str) -> anyhow::Result<Blocker> {
    let Some(store) = crate::users::store_if_ready() else {
        return Ok(Blocker::ComingUp);
    };
    let bindings = store.get_user_channels(user_name).await?;
    // The resolution the send itself uses: only a binding whose channel produced an address can be
    // waited on. One that cannot — no address yet, an address its channel refuses, a transport
    // retired — does not become deliverable by waiting.
    let mut blocker = Blocker::Ready;
    for binding in &bindings {
        match address_of(user_name, binding) {
            Address::Starting => return Ok(Blocker::ComingUp),
            Address::Reachable(channel, _) if !channel.is_ready() => blocker = Blocker::NotReady,
            Address::Reachable(..) | Address::Waiting | Address::Unresolved | Address::Retired => {}
        }
    }
    Ok(blocker)
}

/// The claims installed at boot, one per channel ([`contract::CredentialOwner`]): the one mechanism
/// that answers "which channel owns this key". Installed before any listener exists — a credential
/// has to be checkable exactly when the first one is being saved — and it outlives every reload.
static CREDENTIAL_OWNERS: std::sync::Mutex<Vec<CredentialOwner>> =
    std::sync::Mutex::new(Vec::new());

/// Install a channel's claim on the keys it owns. Idempotent: a channel that installs twice (a
/// second boot, a test) keeps one claim, the latest.
pub fn install_credential_owner(owner: CredentialOwner) {
    let mut owners = CREDENTIAL_OWNERS.lock().unwrap_poison();
    match owners.iter_mut().find(|held| held.channel == owner.channel) {
        Some(held) => *held = owner,
        None => owners.push(owner),
    }
}

/// The installed claim naming `key`, cloned out so the caller can await without the lock.
fn installed_owner_of(key: &str) -> Option<CredentialOwner> {
    CREDENTIAL_OWNERS
        .lock()
        .unwrap_poison()
        .iter()
        .find(|owner| owner.keys.contains(&key))
        .cloned()
}

/// The first stored value among the keys a claim owns, read from `config`. The claim names the
/// keys, so nothing here knows a transport.
fn claim_value(config: &crate::config::ConfigData, keys: &[&str]) -> Option<String> {
    keys.iter()
        .find_map(|key| crate::config::trimmed_or_none(config.get_string_field(key)?))
}

/// The claim installed under `name`, cloned out so a caller can await without the lock.
fn installed_claim(owners: &[CredentialOwner], name: &str) -> Option<CredentialOwner> {
    owners.iter().find(|owner| owner.channel == name).cloned()
}

/// The claim `name` installed, and the credential it has stored — the first value among the keys
/// that claim owns. `None` when nothing claims `name`, or when the claim's keys hold nothing.
fn stored_claim(
    owners: &[CredentialOwner],
    config: &crate::config::ConfigData,
    name: &str,
) -> Option<(CredentialOwner, String)> {
    let owner = installed_claim(owners, name)?;
    let value = claim_value(config, owner.keys)?;
    Some((owner, value))
}

/// The credential the channel `name` has stored, for a channel that asks what it was configured
/// with. `None` before the composition root has installed the claim — a channel is never built
/// that early in production, and a harness that builds one has to install it first.
#[must_use]
pub(crate) fn stored_credential(name: &str) -> Option<String> {
    let owners = CREDENTIAL_OWNERS.lock().unwrap_poison();
    stored_claim(&owners, &crate::config::CONFIG.snapshot(), name).map(|(_, value)| value)
}

/// Check the credential the channel `name` has stored through its own claim — the check a save
/// passes, asked before a listener is rebuilt on that value.
pub(crate) async fn validate_stored_credential(name: &str) -> anyhow::Result<()> {
    let (owner, value) = {
        let owners = CREDENTIAL_OWNERS.lock().unwrap_poison();
        let owner = installed_claim(&owners, name)
            .ok_or_else(|| anyhow::anyhow!("the {name} channel has no credential configured"))?;
        // The keys are the claim's, so the refusal can name what is missing without this module
        // knowing a transport.
        let value =
            claim_value(&crate::config::CONFIG.snapshot(), owner.keys).ok_or_else(|| {
                anyhow::anyhow!(
                    "the {name} channel has no credential configured — nothing is stored for `{}`",
                    owner.keys.join("`, `")
                )
            })?;
        (owner, value)
    };
    (owner.validate)(value).await.map(|_| ())
}

/// Whether a channel owns `key` — the one question a config write asks before it treats a value as
/// a credential rather than a plain setting.
#[must_use]
pub fn owns_credential(key: &str) -> bool {
    installed_owner_of(key).is_some()
}

/// Check a credential before it is stored, through the installed claim on the key. `Ok(None)` when
/// nothing owns the key.
///
/// The claim is installed at boot, before any listener exists, so the first credential an
/// installation saves is checked too — the one save that has no live channel to ask.
pub async fn validate_credential(key: &str, value: &str) -> anyhow::Result<Option<String>> {
    let Some(owner) = installed_owner_of(key) else {
        return Ok(None);
    };
    (owner.validate)(value.to_string()).await.map(Some)
}

/// Tell the channel that owns a key that its stored value changed, so it is rebuilt on the new
/// value. `Ok(false)` when nothing owns it, or when the owner has no live channel yet — the first
/// save of all, which has nothing to restart.
///
/// The rebuild is the composition root's (`lifecycle::restart`): a listener cannot replace
/// itself, because a fresh intake claim is what makes the replacement take over what the run it
/// replaced left held.
pub fn restart_owner_of(key: &str) -> anyhow::Result<bool> {
    let Some(owner) = installed_owner_of(key) else {
        return Ok(false);
    };
    if CHANNEL_REGISTRY
        .get()
        .and_then(|registry| registry.get_or_last(owner.channel))
        .is_none()
    {
        return Ok(false);
    }
    lifecycle::restart(owner.channel)
}

/// Mirror a message a user typed on a local surface — the GUI, the voice pipeline, the command
/// line — to the other channels the same account is bound to, as a quote, before enrichment, so the
/// original typed text is preserved (pre-link-summary, pre-transcription).
///
/// Only local sources mirror: they can never come from a remote channel, so accepting them cannot
/// create an echo loop. Empty messages, media-only messages, and accounts with no other binding are
/// skipped silently, and **all** of an account's other bindings get the quote.
///
/// Media markers are stripped so no raw marker syntax reaches the quote, and a message that is
/// nothing but media is skipped — unless it carries a [`ReplyReference`], which leads as a `↩
/// {author}: {snippet}` line even then. `<blockquote>` is the quote form the product's own surfaces
/// render, so the same string reads as a quote in the GUI and in a chat.
pub async fn mirror_to_user_channels(message: &ChannelMessage) {
    if !matches!(message.channel.as_str(), "gui" | "voice")
        && message.channel != crate::cli::CHANNEL
    {
        return;
    }
    let trimmed = message.content.trim();
    if trimmed.is_empty() {
        return;
    }
    let bindings = match crate::users::store()
        .get_user_channels(&message.user_name)
        .await
    {
        Ok(bindings) => bindings,
        Err(error) => {
            tracing::warn!(
                user = %message.user_name,
                %error,
                "Failed to look up user channels for message mirror"
            );
            return;
        }
    };

    let content = MEDIA_MARKER_RE.replace_all(trimmed, "").trim().to_string();
    let quoted = match &message.reply_reference {
        Some(reply) => {
            let header = format!("↩ {}: {}", reply.author, reply.snippet);
            if content.is_empty() {
                format!("<blockquote>\n{header}\n</blockquote>")
            } else {
                format!("<blockquote>\n{header}\n{content}\n</blockquote>")
            }
        }
        None if content.is_empty() => return,
        None => format!("<blockquote>\n{content}\n</blockquote>"),
    };

    for binding in bindings {
        if binding.channel == message.channel {
            continue;
        }
        // The same resolution a notice asks for: the channel, and the address it produces.
        let Address::Reachable(channel, recipient) = address_of(&message.user_name, &binding)
        else {
            continue;
        };
        // The quote is already marker-free, so an empty root list cannot turn the user's own text
        // into a "Could not send ..." refusal.
        let quote = SendMessage::new(quoted.clone(), recipient.clone());
        if let Err(error) = deliver(channel.as_ref(), &quote).await {
            tracing::error!(
                user = %message.user_name,
                recipient = %recipient,
                %error,
                "Failed to mirror local message to another channel"
            );
        }
    }
}

/// Broadcast an agent response to CHAT_BROADCAST for live GUI display and persist it to
/// chat_history. The canonical entry point for all agent responses: the delivery paths in
/// [`crate::agent::message_router`] and the voice pipeline's notice in `crate::audio::voice`.
///
/// No speech happens here or on any event this broadcasts: the only way the product speaks is
/// the admin Assistant's `say` tool, which calls `crate::speech::synth` itself.
///
/// Primitive fields rather than [`crate::channels::SendMessage`], so the per-agent consumer loop
/// can call it with a [`crate::users::UserRecord`].
pub(crate) async fn broadcast_and_persist_agent_response(
    user_name: &str,
    channel: &str,
    content: &str,
    agent_role: String,
    workspace: &str,
    broadcast_id: Option<String>,
) {
    let message_id = crate::generate_id();
    let timestamp = db::now();

    broadcast_chat_event(
        &message_id,
        user_name,
        content,
        ChatDirection::Agent,
        channel,
        Some(agent_role.clone()),
        workspace,
        None, // agent messages must not carry one
        None, // agent responses never carry a reply reference
        &timestamp,
        false,
    );

    let store = crate::channels::chat_history::store();
    let _ = store
        .insert(&ChatHistoryInsert {
            message_id,
            user_name: user_name.to_string(),
            direction: "agent".to_string(),
            content: content.to_string(),
            agent_role: Some(agent_role),
            broadcast_id,
            workspace: workspace.to_string(),
            timestamp: Some(timestamp),
            reply_reference: None,
        })
        .await;
}

/// Send a [`ChatEvent::Message`] to the broadcast channel — the single shared entry point for
/// every message broadcast (typing indicators go straight to the channel), so construction stays
/// consistent. The caller generates a stable [`message_id`] and [`timestamp`] if it must
/// correlate the broadcast with a persist.
///
/// `transient` marks an event for live GUI display only: it is never persisted to chat_history
/// (e.g. the Phase-1 scripted onboarding exchange). Pass `false` for every persisted path.
#[expect(clippy::too_many_arguments)]
pub(crate) fn broadcast_chat_event(
    message_id: &str,
    user_name: &str,
    content: &str,
    direction: ChatDirection,
    channel: &str,
    agent_role: Option<String>,
    workspace: &str,
    optimistic_id: Option<String>,
    reply_reference: Option<crate::channels::ReplyReference>,
    timestamp: &str,
    transient: bool,
) {
    use crate::ChatEvent;

    if let Some(tx) = crate::CHAT_BROADCAST.get() {
        let _ = tx.send(ChatEvent::Message {
            message_id: message_id.to_string(),
            user_name: user_name.to_string(),
            content: content.to_string(),
            direction,
            timestamp: timestamp.to_string(),
            channel: channel.to_string(),
            agent_role,
            workspace: workspace.to_string(),
            optimistic_id,
            transient,
            reply_reference,
        });
    }
}

/// Normally the pre-enrichment `original` text (avoiding the large data URIs image enrichment
/// produces), but the data-URI-stripped `enriched` content when the original carried a marker for
/// an inbound attachment — those markers name temp files the daemon deletes right after enrichment.
///
/// A hand-typed audio marker names no inbound attachment, so it is kept as written.
#[must_use]
pub fn persist_content(original: &str, enriched: &str) -> String {
    if has_inbound_temp_marker(original) {
        crate::util::strip_data_uris(enriched)
    } else {
        original.to_string()
    }
}

/// Broadcast an incoming user message to the GUI and persist it to chat_history, mirroring it to
/// the account's other channels in parallel. `broadcast_content` is the enriched text sent to the
/// GUI; `content_for_history` is what is stored and mirrored — callers derive it with
/// [`persist_content`]. The GUI bubble is broadcast synchronously before the async persist +
/// mirror join begins. Forwards [`ChannelMessage::optimistic_id`] so the GUI can replace its
/// optimistic bubble with the real one.
pub async fn broadcast_and_persist_incoming_message(
    msg: &ChannelMessage,
    broadcast_content: &str,
    content_for_history: &str,
) {
    let message_id = crate::generate_id();
    let timestamp = db::now();

    broadcast_chat_event(
        &message_id,
        &msg.user_name,
        broadcast_content,
        ChatDirection::User,
        &msg.channel,
        None,
        &msg.workspace,
        msg.optimistic_id.clone(),
        msg.reply_reference.clone(),
        &timestamp,
        false,
    );

    tokio::join!(
        async {
            let store = crate::channels::chat_history::store();
            let _ = store
                .insert(&ChatHistoryInsert {
                    message_id,
                    user_name: msg.user_name.clone(),
                    direction: "user".to_string(),
                    content: content_for_history.to_string(),
                    agent_role: None,
                    broadcast_id: None,
                    workspace: msg.workspace.clone(),
                    timestamp: Some(timestamp),
                    reply_reference: msg.reply_reference.clone(),
                })
                .await;
        },
        async {
            let mut mirror_msg = msg.clone();
            mirror_msg.content = content_for_history.to_string();
            mirror_to_user_channels(&mirror_msg).await;
        },
    );
}

#[must_use]
pub fn spawn_scoped_typing_task(
    recipient: String,
    channel: String,
    cancellation_token: CancellationToken,
) -> tokio::task::JoinHandle<()> {
    let refresh_interval = std::time::Duration::from_secs(CHANNEL_TYPING_REFRESH_INTERVAL_SECS);
    tokio::spawn(async move {
        let Some(ch) = channel_registry().get(&channel) else {
            tracing::warn!(
                channel = %channel,
                "Channel not found in registry — skipping typing indicator"
            );
            return;
        };
        let mut interval = tokio::time::interval(refresh_interval);
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        loop {
            tokio::select! {
                () = cancellation_token.cancelled() => break,
                _ = interval.tick() => {
                    if let Err(e) = ch.start_typing(&recipient).await {
                        tracing::debug!("Failed to start typing on {}: {e}", ch.name());
                    }
                }
            }
        }
    })
}

/// Log a typing task's crash. Cancellation belongs to the caller: cancel the token the task was
/// spawned with, then await this.
pub async fn stop_typing(handle: tokio::task::JoinHandle<()>) {
    if let Err(error) = handle.await {
        tracing::error!("Typing task crashed: {error}");
    }
}

/// The GUI channel — always registered, even in dashboard-only mode.
///
/// Unlike a transport's async listener loop, this uses an internal mpsc pair: the Iced UI pushes
/// `ChannelMessage` values into `GUI_MESSAGE_TX`, and `listen()` reads them from the paired
/// receiver, forwarding each into the shared pipeline `tx`. `send()` is pure transport (a no-op):
/// outgoing responses are broadcast and persisted centrally by
/// [`broadcast_and_persist_agent_response`].
pub struct GuiChannel {
    /// The internal receiver, stored so `listen()` can consume it.
    gui_rx: std::sync::Mutex<Option<mpsc::UnboundedReceiver<ChannelMessage>>>,
}

impl GuiChannel {
    /// Returns `(Self, gui_tx)`. The caller must store `gui_tx` in `GUI_MESSAGE_TX`, register this
    /// channel in the registry, and call `listen(tx)`.
    #[must_use]
    pub fn new() -> (Self, mpsc::UnboundedSender<ChannelMessage>) {
        let (gui_tx, gui_rx) = mpsc::unbounded_channel::<ChannelMessage>();
        let channel = Self {
            gui_rx: std::sync::Mutex::new(Some(gui_rx)),
        };
        (channel, gui_tx)
    }
}

#[async_trait]
impl Channel for GuiChannel {
    /// Pure transport — broadcast and persistence are handled centrally by
    /// [`broadcast_and_persist_agent_response`].
    async fn send(&self, _message: &SendMessage) -> Result<SendOutcome, SendFailure> {
        Ok(SendOutcome::default())
    }

    async fn listen(&self, tx: mpsc::Sender<ChannelMessage>) -> anyhow::Result<()> {
        // Take the receiver from the internal mutex: after this we own it and can drop the &self
        // reference.
        let mut gui_rx = self
            .gui_rx
            .lock()
            .unwrap_poison()
            .take()
            .expect("GuiChannel::listen() called twice");

        while let Some(msg) = gui_rx.recv().await {
            if tx.send(msg).await.is_err() {
                tracing::info!("GuiChannel: pipeline closed — shutting down listener");
                break;
            }
        }

        tracing::info!("GuiChannel: listener stopped");
        Ok(())
    }

    fn name(&self) -> &'static str {
        "gui"
    }

    fn resolve_recipient(&self, user_name: &str, _reply_target: &str) -> Option<String> {
        Some(user_name.to_string())
    }
}

// VoiceChannel: the transport for the voice pipeline, its only producer — the pipeline runs on
// every platform, so the `"voice"` channel name always resolves.

/// Registered so routing can resolve the `"voice"` channel name when delivering agent responses.
///
/// There is no outbound voice transport: responses are broadcast to the GUI and persisted by the
/// standard delivery path, so `send()` is a no-op like [`GuiChannel`]. The voice pipeline runs
/// its own mic-capture loop, and a recording's transcript never arrives through a channel
/// listener: it joins the Home composer's message, delivered on the GUI channel.
struct VoiceChannel;

#[async_trait]
impl Channel for VoiceChannel {
    async fn send(&self, _message: &SendMessage) -> Result<SendOutcome, SendFailure> {
        Ok(SendOutcome::default())
    }

    async fn listen(&self, _tx: mpsc::Sender<ChannelMessage>) -> anyhow::Result<()> {
        Ok(())
    }

    fn name(&self) -> &'static str {
        "voice"
    }
}

/// Register the transports that are always present, whatever the configuration: today that is the
/// voice pipeline's channel, so the `"voice"` name always resolves.
///
/// Called from `init_message_pipeline`, before the configured transports are started; the registry
/// must already exist.
pub fn register_global() {
    let channel: Arc<dyn Channel> = Arc::new(VoiceChannel);
    channel_registry().register(channel);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An account name no test binds: these tests only ever read the shared user store, so a name
    /// nothing has written is the whole fixture.
    const UNBOUND_ACCOUNT: &str = "nobody-is-bound-here";

    /// An account bound to a transport no registry knows — the stale row a retired channel leaves.
    const RETIRED_ACCOUNT: &str = "bound-to-a-retired-channel";

    /// An account bound to a transport that is configured but has not registered yet.
    const COMING_UP_ACCOUNT: &str = "bound-to-a-coming-up-channel";

    /// An account bound to the stub that takes the body and then fails.
    const HALF_DELIVERED_ACCOUNT: &str = "bound-to-a-half-delivering-channel";

    /// The transport the [`ReadyChannel`] stub stands in for.
    const COMING_UP_CHANNEL: &str = "coming-up";

    /// The key the test-only claim below owns — never a key the product owns, so the transport's
    /// claim stays untouched. The checks that install it never read the configuration.
    const TEST_CLAIM_KEY: &str = "test_claim_key";

    /// Two real configuration fields, in priority order, for a claim that is read through the
    /// configuration: a claim's keys are configuration keys, so a fixture cannot invent one.
    const TEST_CLAIM_CONFIG_KEYS: [&str; 2] = [
        crate::config::CONFIG_KEY_PROVIDER_KEY,
        crate::config::CONFIG_KEY_PROVIDER_ENDPOINT_KEY,
    ];

    #[test]
    fn test_voice_channel_registration() {
        CHANNEL_REGISTRY.get_or_init(ChannelRegistry::default);
        register_global();
        assert!(
            channel_registry().get("voice").is_some(),
            "VoiceChannel should be findable by 'voice' name"
        );
    }

    /// Install a claim under a key nothing else claims, so a check is exercised without touching
    /// the transport's own.
    fn install_test_claim() {
        install_credential_owner(CredentialOwner::new(
            "test-claim",
            &[TEST_CLAIM_KEY],
            |value| Box::pin(async move { Ok(format!("claim for {value}")) }),
        ));
    }

    /// The transport a check's own control plane stands in for.
    const CONTROL_CHANNEL: &str = "control-plane";

    /// A transport of its own for the retirement case, so the frames one test leaves under a name
    /// never reach another.
    const RETIRED_CHANNEL: &str = "retired-plane";

    /// A channel that answers any message as its own control input and records what it was asked —
    /// the stand-in for a transport with a control plane. `finishes` is what its listener reports
    /// once stopped: a real one still finishes the batch it held.
    struct ControlChannel {
        name: &'static str,
        handled: Arc<std::sync::Mutex<Vec<String>>>,
        finishes: Arc<std::sync::atomic::AtomicBool>,
    }

    impl ControlChannel {
        fn new(name: &'static str, handled: &Arc<std::sync::Mutex<Vec<String>>>) -> Self {
            Self {
                name,
                handled: Arc::clone(handled),
                finishes: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            }
        }
    }

    #[async_trait]
    impl Channel for ControlChannel {
        async fn send(&self, _message: &SendMessage) -> Result<SendOutcome, SendFailure> {
            Ok(SendOutcome::default())
        }
        async fn listen(&self, _tx: mpsc::Sender<ChannelMessage>) -> anyhow::Result<()> {
            Ok(())
        }
        fn name(&self) -> &'static str {
            self.name
        }
        async fn handle_control(&self, message: &ChannelMessage) -> bool {
            self.handled
                .lock()
                .unwrap_poison()
                .push(message.content.clone());
            true
        }
        async fn stop(&self) -> anyhow::Result<bool> {
            Ok(self.finishes.load(std::sync::atomic::Ordering::SeqCst))
        }
    }

    /// Control input is routed by the channel a message arrived on and by nothing else: the channel
    /// that carries a control plane answers its own command, and no other surface's content is ever
    /// read as one — the registry is never scanned for a taker.
    #[tokio::test]
    #[serial_test::serial(channel_registry)]
    async fn control_input_is_only_asked_of_the_channel_the_message_arrived_on() {
        CHANNEL_REGISTRY.get_or_init(ChannelRegistry::default);
        let handled = Arc::new(std::sync::Mutex::new(Vec::new()));
        let registry = channel_registry();
        registry.register(Arc::new(ControlChannel::new(CONTROL_CHANNEL, &handled)));

        assert!(
            dispatch_control_input(&ChannelMessage::new("alice", CONTROL_CHANNEL, "/board")).await,
            "the channel that carries a control plane answers its own command"
        );
        assert!(
            !dispatch_control_input(&ChannelMessage::new("alice", "no-such-surface", "/board"))
                .await,
            "a name nothing is registered under is asked of nothing"
        );
        assert_eq!(
            handled.lock().unwrap_poison().as_slice(),
            ["/board".to_string()],
            "only the channel the message arrived on is asked"
        );
        registry.unregister_if(&registry.get(CONTROL_CHANNEL).expect("just registered"));
    }

    /// The two surfaces the product serves that carry no control plane of their own answer nothing
    /// themselves, whatever their content opens with.
    #[tokio::test]
    #[serial_test::serial(channel_registry)]
    async fn a_channel_without_a_control_plane_answers_nothing() {
        CHANNEL_REGISTRY.get_or_init(ChannelRegistry::default);
        let (gui, _gui_tx) = GuiChannel::new();
        assert!(
            !gui.handle_control(&ChannelMessage::new("alice", "gui", "/board"))
                .await
        );
        register_global();
        assert!(
            !channel_registry()
                .get("voice")
                .expect("the voice channel is registered")
                .handle_control(&ChannelMessage::new("alice", "voice", "/board"))
                .await
        );
    }

    /// A control input that arrives while a listener is being retired is answered by the instance
    /// that was serving, not dropped on the floor: a frame that missed its stop bound stays under
    /// the name, and that is what the registry's fallback answers with.
    #[tokio::test]
    #[serial_test::serial(channel_registry)]
    async fn control_input_reaches_the_instance_a_teardown_moved_past() {
        CHANNEL_REGISTRY.get_or_init(ChannelRegistry::default);
        let handled = Arc::new(std::sync::Mutex::new(Vec::new()));
        let registry = channel_registry();
        let old: Arc<dyn Channel> = Arc::new(ControlChannel::new(CONTROL_CHANNEL, &handled));
        registry.register(Arc::clone(&old));

        // The teardown a cleared credential runs: the channel is taken out of the registry while
        // its frame — still winding down — stays under the name.
        crate::channels::lifecycle::retire_channel(registry, CONTROL_CHANNEL, Arc::clone(&old))
            .await;
        assert!(registry.get(CONTROL_CHANNEL).is_none());

        assert!(
            dispatch_control_input(&ChannelMessage::new("alice", CONTROL_CHANNEL, "/board")).await,
            "a control input during a teardown must still be answered"
        );
        assert_eq!(
            handled.lock().unwrap_poison().as_slice(),
            ["/board".to_string()]
        );
    }

    /// Once the frame has ended there is no control plane left and no reply that could go anywhere,
    /// so a control input still queued is ordinary content — the agent's.
    #[tokio::test]
    #[serial_test::serial(channel_registry)]
    async fn control_input_after_a_full_retirement_is_the_agents() {
        CHANNEL_REGISTRY.get_or_init(ChannelRegistry::default);
        let handled = Arc::new(std::sync::Mutex::new(Vec::new()));
        let registry = channel_registry();
        let old = ControlChannel::new(RETIRED_CHANNEL, &handled);
        let finishes = Arc::clone(&old.finishes);
        let old: Arc<dyn Channel> = Arc::new(old);
        registry.register(Arc::clone(&old));

        crate::channels::lifecycle::retire_channel(registry, RETIRED_CHANNEL, Arc::clone(&old))
            .await;
        finishes.store(true, std::sync::atomic::Ordering::SeqCst);
        crate::channels::lifecycle::stop_listeners(&registry.replaced(RETIRED_CHANNEL), None).await;

        assert!(
            !dispatch_control_input(&ChannelMessage::new("alice", RETIRED_CHANNEL, "/board")).await,
            "a fully retired transport answers nothing"
        );
        assert!(handled.lock().unwrap_poison().is_empty());
    }

    /// An account with no binding has nowhere to deliver to, and that is a supported configuration
    /// — a dashboard-only install — so the fan-out says so instead of failing.
    #[tokio::test]
    #[serial_test::serial(channel_registry)]
    async fn notify_user_answers_unbound_for_an_account_with_no_binding() {
        crate::util::test::init_test_stores().await;
        CHANNEL_REGISTRY.get_or_init(ChannelRegistry::default);
        assert_eq!(
            notify_user(UNBOUND_ACCOUNT, "a notice").await.unwrap(),
            Delivery::Unbound
        );
    }

    /// A binding whose transport has been retired keeps its row — clearing the bot token
    /// unregisters the channel, not the account — so a notice finds nothing to send to. That is the
    /// same supported state as an account with no binding: nothing was attempted, and no line says
    /// otherwise.
    #[tokio::test]
    #[serial_test::serial(channel_registry)]
    async fn notify_user_answers_unbound_for_a_binding_whose_channel_is_gone() {
        crate::util::test::init_test_stores().await;
        CHANNEL_REGISTRY.get_or_init(ChannelRegistry::default);
        let store = crate::users::store_if_ready().expect("the test stores are up");
        store.add_user(RETIRED_ACCOUNT).await.unwrap();
        store
            .bind_channel(RETIRED_ACCOUNT, "retired", "someone")
            .await
            .unwrap();
        store
            .update_channel_contact("retired", "someone", "chat-1")
            .await
            .unwrap();
        assert_eq!(
            notify_user(RETIRED_ACCOUNT, "a notice").await.unwrap(),
            Delivery::Unbound
        );
    }

    /// A send that failed after the body reached the owner is delivery, not "nobody was told": the
    /// failure is worth a line in the log, not an error the caller reports as unreachable.
    #[tokio::test]
    #[serial_test::serial(channel_registry)]
    async fn notify_user_answers_delivered_when_the_body_reached_the_owner() {
        crate::util::test::init_test_stores().await;
        CHANNEL_REGISTRY.get_or_init(ChannelRegistry::default);
        let store = crate::users::store_if_ready().expect("the test stores are up");
        store.add_user(HALF_DELIVERED_ACCOUNT).await.unwrap();
        store
            .bind_channel(HALF_DELIVERED_ACCOUNT, COMING_UP_CHANNEL, "someone")
            .await
            .unwrap();
        store
            .update_channel_contact(COMING_UP_CHANNEL, "someone", "chat-1")
            .await
            .unwrap();
        let registry = channel_registry();
        registry.note_serving(COMING_UP_CHANNEL);
        if let Some(registered) = registry.get(COMING_UP_CHANNEL) {
            registry.unregister_if(&registered);
        }
        registry.register(Arc::new(ReadyChannel { delivers: false }));

        assert_eq!(
            notify_user(HALF_DELIVERED_ACCOUNT, "a notice")
                .await
                .unwrap(),
            Delivery::Delivered
        );
        registry.unregister_if(&registry.get(COMING_UP_CHANNEL).expect("just registered"));
    }

    /// Nothing is waited for when no binding carries an address, so the caller is not held up for a
    /// relay that will never matter to it.
    #[tokio::test]
    async fn wait_for_user_delivery_returns_at_once_with_no_addressable_binding() {
        crate::util::test::init_test_stores().await;
        assert!(wait_for_user_delivery(UNBOUND_ACCOUNT).await);
    }

    /// A channel that is ready and resolves any address: enough for a delivery wait. `delivers`
    /// picks whether its send succeeds — one that fails after the body reached the owner is serving
    /// all the same.
    struct ReadyChannel {
        delivers: bool,
    }

    #[async_trait]
    impl Channel for ReadyChannel {
        async fn send(&self, _message: &SendMessage) -> Result<SendOutcome, SendFailure> {
            if self.delivers {
                Ok(SendOutcome::default())
            } else {
                Err(SendFailure::new(anyhow::anyhow!("the caption was refused")).delivered(true))
            }
        }
        async fn listen(&self, _tx: mpsc::Sender<ChannelMessage>) -> anyhow::Result<()> {
            Ok(())
        }
        fn name(&self) -> &'static str {
            COMING_UP_CHANNEL
        }
        fn resolve_recipient(&self, _user: &str, address: &str) -> Option<String> {
            Some(address.to_string())
        }
    }

    /// The distinction the back-online notice needs: a transport that is configured but has not
    /// registered yet is waited for — it is coming up — while one that is neither live nor
    /// configured is not, because it has been retired and waiting cannot help. A binding left
    /// behind by a cleared credential must not hold the notice up, and an install served by one
    /// transport must not lose it because that listener was still preparing the endpoint.
    #[tokio::test]
    #[serial_test::serial(channel_registry)]
    async fn a_declared_channel_is_waited_for_and_a_retired_one_is_not() {
        crate::util::test::init_test_stores().await;
        CHANNEL_REGISTRY.get_or_init(ChannelRegistry::default);
        let store = crate::users::store_if_ready().expect("the test stores are up");
        store.add_user(COMING_UP_ACCOUNT).await.unwrap();
        store
            .bind_channel(COMING_UP_ACCOUNT, COMING_UP_CHANNEL, "someone")
            .await
            .unwrap();
        store
            .update_channel_contact(COMING_UP_CHANNEL, "someone", "chat-1")
            .await
            .unwrap();
        let registry = channel_registry();

        // Neither live nor configured: a retired transport. Nothing to wait for, nothing to send to,
        // and nothing wrong.
        registry.undeclare(COMING_UP_CHANNEL);
        assert!(matches!(
            delivery_blocker(COMING_UP_ACCOUNT).await,
            Ok(Blocker::Ready)
        ));
        assert_eq!(
            notify_user(COMING_UP_ACCOUNT, "a notice").await.unwrap(),
            Delivery::Unbound
        );

        // Configured: its listener has not registered it yet, so the wait holds.
        registry.declare(COMING_UP_CHANNEL);
        assert!(
            matches!(
                delivery_blocker(COMING_UP_ACCOUNT).await,
                Ok(Blocker::ComingUp)
            ),
            "a configured channel that has not registered yet is still coming up"
        );

        // Registered: the wait is over, and the notice can go.
        registry.register(Arc::new(ReadyChannel { delivers: true }));
        assert!(matches!(
            delivery_blocker(COMING_UP_ACCOUNT).await,
            Ok(Blocker::Ready)
        ));
        assert_eq!(
            notify_user(COMING_UP_ACCOUNT, "a notice").await.unwrap(),
            Delivery::Delivered
        );
        registry.unregister_if(&registry.get(COMING_UP_CHANNEL).expect("just registered"));
        registry.undeclare(COMING_UP_CHANNEL);
    }

    /// A name nothing is registered under is an error naming it, never a silent success.
    #[tokio::test]
    #[serial_test::serial(channel_registry)]
    async fn send_text_names_an_unregistered_channel() {
        CHANNEL_REGISTRY.get_or_init(ChannelRegistry::default);
        let error = send_text("no-such-channel", "recipient", "hello")
            .await
            .expect_err("a name nothing is registered under cannot deliver");
        assert!(error.to_string().contains("no-such-channel"), "{error}");
    }

    /// A claim's credential is the first value among the keys it owns, read through the
    /// configuration: the earlier key wins when both hold one, and a whitespace-only value is
    /// skipped rather than taken as a credential.
    #[test]
    fn a_claims_credential_is_the_first_value_among_its_keys() {
        let mut config = crate::config::ConfigData::STRUCT_FIELDS_DEFAULT;
        let keys = TEST_CLAIM_CONFIG_KEYS;
        assert_eq!(claim_value(&config, &keys), None);
        assert!(config.set_string_field(keys[1], "second-secret"));
        assert_eq!(
            claim_value(&config, &keys),
            Some("second-secret".to_string()),
            "the later key answers while the earlier holds nothing"
        );
        assert!(config.set_string_field(keys[0], "first-secret"));
        assert_eq!(
            claim_value(&config, &keys),
            Some("first-secret".to_string()),
            "the earlier key wins when both hold a value"
        );
        assert!(config.set_string_field(keys[0], "   "));
        assert_eq!(
            claim_value(&config, &keys),
            Some("second-secret".to_string()),
            "a blank value is skipped, not taken as a credential"
        );
    }

    /// The credential a channel reads is the one its own claim names, read by that claim's keys: a
    /// name nothing claims reads nothing, and a claimed one reads its first stored key and is
    /// checked on it.
    #[tokio::test]
    async fn a_channels_credential_comes_through_its_own_claim() {
        let claim = CredentialOwner::new("test-claim", &TEST_CLAIM_CONFIG_KEYS, |value| {
            Box::pin(async move { Ok(format!("claim for {value}")) })
        });
        let owners = [claim];
        let mut config = crate::config::ConfigData::STRUCT_FIELDS_DEFAULT;
        assert!(
            stored_claim(&owners, &config, "test-claim").is_none(),
            "a claim whose keys hold nothing reads nothing"
        );

        assert!(config.set_string_field(TEST_CLAIM_CONFIG_KEYS[1], "secret"));
        let (owner, value) = stored_claim(&owners, &config, "test-claim")
            .expect("the claim owns the key the configuration holds");
        assert_eq!(value, "secret");
        assert_eq!((owner.validate)(value).await.unwrap(), "claim for secret");
        assert!(
            stored_claim(&owners, &config, "no-such-channel").is_none(),
            "a name nothing claims reads nothing"
        );
    }

    /// The check a rebuild passes is the claim's own, and a name with nothing stored is refused
    /// naming it and the key it was to hold — what the local/cloud switch reports when it cannot
    /// take the bot back.
    #[tokio::test]
    #[serial_test::serial(credential_owners)]
    async fn a_stored_credential_is_checked_through_its_claim() {
        install_test_claim();
        assert_eq!(
            stored_credential("test-claim"),
            None,
            "the claim's key stores nothing"
        );
        assert_eq!(
            stored_credential("no-such-channel"),
            None,
            "nothing claims the name"
        );
        let error = validate_stored_credential("test-claim")
            .await
            .expect_err("the test claim owns a key nothing stores");
        assert!(error.to_string().contains("test-claim"), "{error}");
        assert!(error.to_string().contains(TEST_CLAIM_KEY), "{error}");
        assert!(validate_stored_credential("no-such-channel").await.is_err());
    }

    /// A key nothing claims is not checked at all; a claimed one is checked through its claim,
    /// which exists before any listener does.
    #[tokio::test]
    #[serial_test::serial(credential_owners)]
    async fn validate_credential_asks_only_the_installed_claim() {
        install_test_claim();
        assert_eq!(
            validate_credential(TEST_CLAIM_KEY, "abc").await.unwrap(),
            Some("claim for abc".to_string())
        );
        assert_eq!(
            validate_credential("no_channel_owns_this_key", "abc")
                .await
                .unwrap(),
            None
        );
    }

    /// A key nothing owns restarts nothing, and neither does a claimed key whose channel has no
    /// live instance yet — the first save of all.
    #[test]
    #[serial_test::serial(credential_owners)]
    fn restart_owner_of_answers_false_when_there_is_nothing_to_restart() {
        install_test_claim();
        assert!(!restart_owner_of("no_channel_owns_this_key").unwrap());
        assert!(!restart_owner_of(TEST_CLAIM_KEY).unwrap());
    }

    /// A channel that has not come up yet is reported once at the shipped filter, and anything that
    /// proves it is serving clears the entry — a delivery on it, its listener registering, its
    /// transport declared anew — so a channel that goes away again is reported again rather than
    /// being silent for the rest of the process's life.
    #[tokio::test]
    #[serial_test::serial(channel_registry)]
    async fn a_channel_waiting_to_come_up_is_reported_once() {
        CHANNEL_REGISTRY.get_or_init(ChannelRegistry::default);
        let registry = channel_registry();
        let name = COMING_UP_CHANNEL;
        // Whatever another test left: nothing waiting on this name, nothing registered, undeclared.
        registry.note_serving(name);
        if let Some(registered) = registry.get(name) {
            registry.unregister_if(&registered);
        }
        registry.undeclare(name);

        assert!(registry.note_waiting(name));
        assert!(
            !registry.note_waiting(name),
            "reported once, not per notice"
        );

        deliver(
            &ReadyChannel { delivers: true },
            &SendMessage::new("a reply", "chat-1"),
        )
        .await
        .expect("the stub takes any message");
        assert!(registry.note_waiting(name), "a delivery proves it serves");

        assert!(
            deliver(
                &ReadyChannel { delivers: false },
                &SendMessage::new("a reply", "chat-1")
            )
            .await
            .is_err()
        );
        assert!(
            registry.note_waiting(name),
            "a failure after the body reached the owner proves it serves too"
        );

        registry.register(Arc::new(ReadyChannel { delivers: true }));
        assert!(
            registry.note_waiting(name),
            "a registration proves it serves"
        );

        registry.declare(name);
        assert!(
            registry.note_waiting(name),
            "a fresh declaration reports again"
        );

        registry.unregister_if(&registry.get(name).expect("registered above"));
        registry.undeclare(name);
    }
}
