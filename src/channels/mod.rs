//! The shared middle of every conversation: the helpers moving a message between a transport, the
//! persistence layer and the GUI. [`contract`] is the interface, [`product`] the answer to it,
//! [`lifecycle`] builds and retires the configured transport, [`composition`] names it, and
//! [`registry`] holds what is live; the Bot API server is a product service because it outlives
//! every listener. Inbound acceptance is [`accept_user_message`], the single write path into
//! `agent_messages`.

pub(crate) mod chat_draft;
pub(crate) mod chat_history;
pub mod composition;
pub mod contract;
mod enrichment;
pub(crate) mod inbound;
pub mod lifecycle;
pub mod product;
pub mod registry;
pub(crate) mod reply;
pub(crate) mod telegram;
pub use chat_history::run_cap_loop;
pub use contract::{
    Accounts, BurstRecord, Capabilities, Channel, ChannelCredential, ChannelMessage,
    ChannelServices, CredentialOwner, IntakeJournal, IntakeLedger, LocalRelay, MEDIA_MARKER_RE,
    MediaMarkerKind, MenuCommand, Operations, Outbound, OutboundHttp, RefusedMarker, RelayMode,
    ReplyReference, SendFailure, SendMessage, SendOutcome, SenderIdentity, Staging, WindDown,
    has_media_marker, image_marker_targets, parse_media_marker,
};
pub(crate) use enrichment::marked_transcript;
pub use enrichment::{LinkBudget, enrich_links, enrich_message};
pub use registry::{CHANNEL_REGISTRY, ChannelRegistry, channel_registry};
pub use reply::apply_reply_marker;

/// The boundary a collected burst's parts are joined with.
pub(crate) const GROUP_PART_SEPARATOR: &str = "\n\n--- next message ---\n\n";

/// The one request for a collected burst: the parts in send order, boundary-joined.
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
/// The first readiness re-check's wait; each following one doubles towards
/// [`USER_DELIVERY_WAIT_CAP`].
const USER_DELIVERY_WAIT_FIRST: std::time::Duration = std::time::Duration::from_millis(100);
const USER_DELIVERY_WAIT_CAP: std::time::Duration = std::time::Duration::from_secs(5);
/// How long a registered but not-ready channel may hold a notice: a relay that failed its start
/// never becomes ready. An unregistered transport is unbounded.
const USER_DELIVERY_NOT_READY_LIMIT: std::time::Duration = std::time::Duration::from_secs(120);

/// Deliver on one named channel, falling back to the instance a hot reload moved past (a credential
/// switch briefly unregisters the live one). No stand-in is built when nothing is registered.
pub async fn send_message(channel: &str, message: &SendMessage) -> anyhow::Result<()> {
    let Some(registered) = channel_registry().get_or_last(channel) else {
        anyhow::bail!("the {channel} channel is not registered");
    };
    deliver(registered.as_ref(), message)
        .await
        .map(|_| ())
        .map_err(Into::into)
}

/// Deliver a plain text reply to one address — no agent turn, no history.
pub async fn send_text(
    channel: &str,
    recipient: &str,
    content: impl Into<String>,
) -> anyhow::Result<()> {
    send_message(channel, &SendMessage::new(content, recipient)).await
}

/// Deliver a plain text reply to the address a message carries, on its own channel.
pub async fn reply_to(message: &ChannelMessage, content: impl Into<String>) -> anyhow::Result<()> {
    send_text(&message.channel, &message.reply_target, content).await
}

/// Deliver literal text to the address a message carries, on its own channel: no markdown
/// restyling and no attachment-marker interpretation.
pub async fn reply_to_literal(
    message: &ChannelMessage,
    content: impl Into<String>,
) -> anyhow::Result<()> {
    let send = SendMessage::new(content, &message.reply_target).literal();
    send_message(&message.channel, &send).await
}

/// Give `message` to the channel it arrived on when that channel answers control input, and report
/// whether it did.
///
/// Only that channel is asked, never a registry scan: a board command typed into the GUI must never
/// be read as another transport's. `false` is the agent's.
pub async fn dispatch_control_input(message: &ChannelMessage) -> bool {
    match channel_registry().get_or_last(&message.channel) {
        Some(channel) => channel.handle_control(message).await,
        None => false,
    }
}

/// Settle the durable acceptance records a message stood for once the pipeline has durably accepted
/// it: its intake ledger entries and, for a channel without one, its `inbound_messages` row. Empty
/// inputs are no-ops.
pub async fn settle_inbound(
    channel: &str,
    intake_account: Option<&str>,
    intake_ids: &[i64],
    inbound_id: Option<&str>,
) {
    if !intake_ids.is_empty() {
        match intake_account {
            Some(account) => {
                if !crate::intake_ledger::settle_events(account, intake_ids).await {
                    tracing::warn!(
                        channel,
                        account,
                        ?intake_ids,
                        "intake ledger: could not settle accepted events"
                    );
                }
            }
            None => {
                tracing::warn!(
                    channel,
                    ?intake_ids,
                    "intake ledger: no account to settle accepted events"
                );
            }
        }
    }
    if let Some(id) = inbound_id
        && let Err(err) = inbound::remove(id).await
    {
        tracing::warn!(
            channel,
            id,
            %err,
            "inbound: could not remove an accepted message"
        );
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Delivery {
    /// At least one channel took it.
    Delivered,
    /// No channel can take it — no binding, none addressed, all retired or not up. Nothing was
    /// attempted; a supported configuration, not a failure.
    Unbound,
}

/// Deliver a plain text reply to the admin on every channel the account is bound to.
///
/// `Err` only when a send was attempted and every attempt failed, or the bindings' store could not
/// be read; the error names every failure. [`Delivery::Unbound`] is not one: a notice with nowhere
/// to go is a supported configuration, not a fault.
///
/// Both store and registry may be absent during boot, so a missing one is an error, not a panic. A
/// caller running inside boot must have settled reachability itself.
pub async fn notify_user(content: impl Into<String>) -> anyhow::Result<Delivery> {
    notify_user_to(crate::users::ADMIN_USER_NAME, content).await
}

async fn notify_user_to(user_name: &str, content: impl Into<String>) -> anyhow::Result<Delivery> {
    let Some(store) = crate::users::store_if_ready() else {
        anyhow::bail!("the user store is not running yet");
    };
    let bindings = store.get_user_channels(user_name).await?;
    notify_bindings(user_name, bindings, content).await
}

/// Where one binding delivers, as its channel decides.
enum Address {
    Reachable(Arc<dyn Channel>, String),
    /// No address yet — a nickname whose first message has not arrived; the dashboard-only state.
    Waiting,
    Unresolved,
    /// Configured but not registered yet; a notice waits for it.
    Starting,
    /// Neither live nor configured: the transport was retired and the rows stay. Nothing was
    /// attempted.
    Retired,
}

/// Whether a transport can take a delivery now, is still starting, or was retired.
pub(crate) enum ChannelReadiness {
    Ready(Arc<dyn Channel>),
    Starting,
    Retired,
}

/// Resolve one channel name against the live registry — the single classification every delivery
/// path shares.
pub(crate) fn channel_readiness(name: &str) -> ChannelReadiness {
    // Boot ordering: every transport is still coming up.
    let Some(registry) = CHANNEL_REGISTRY.get() else {
        return ChannelReadiness::Starting;
    };
    match registry.get_or_last(name) {
        Some(channel) => ChannelReadiness::Ready(channel),
        None if registry.declares(name) => ChannelReadiness::Starting,
        None => ChannelReadiness::Retired,
    }
}

/// Resolve one binding to the channel and address it delivers to — the one resolution every path
/// here uses.
fn address_of(user_name: &str, binding: &crate::users::ChannelBinding) -> Address {
    let Some(reply_target) = binding.reply_target.as_deref() else {
        return Address::Waiting;
    };
    match channel_readiness(&binding.channel) {
        ChannelReadiness::Ready(channel) => {
            match channel.resolve_recipient(user_name, reply_target) {
                Some(recipient) => Address::Reachable(channel, recipient),
                None => Address::Unresolved,
            }
        }
        ChannelReadiness::Starting => Address::Starting,
        ChannelReadiness::Retired => Address::Retired,
    }
}

/// Whether any of `bindings` can take a message right now.
#[must_use]
pub fn any_reachable(user_name: &str, bindings: &[crate::users::ChannelBinding]) -> bool {
    bindings
        .iter()
        .any(|binding| matches!(address_of(user_name, binding), Address::Reachable(..)))
}

/// Deliver through `channel`, noting that a channel which took it is serving — the one place a
/// delivery clears the "not up yet" memory. A send that failed after the body reached the owner
/// proves the same.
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

/// Deliver a plain text notice to every channel one account's bindings name; boot can supply the
/// bindings from the store it holds.
///
/// Each address is asked of its channel (`resolve_recipient`) rather than sent raw.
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
            // Nothing attempted, nothing wrong: no address is a supported configuration.
            Address::Waiting => continue,
            // A configured transport still preparing. Worth one line the first time, nothing per
            // notice after.
            Address::Starting => {
                // The registry holds the memory: a name is reported once until it serves or is
                // declared anew.
                if channel_registry().note_waiting(&binding.channel) {
                    tracing::info!(
                        user_name,
                        channel = binding.channel,
                        "A notice was not sent: the channel has not come up yet"
                    );
                }
                continue;
            }
            // A retired transport whose rows stay: waiting changes nothing.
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
                // A body that reached the owner is delivery even if the send then failed: log it,
                // do not report "nobody was told".
                delivered |= failure.delivered;
                failures.push(format!("{}: {failure}", binding.channel));
            }
        }
    }
    if delivered {
        // One channel taking it is the notice delivered; the rest is a log line.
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

/// Wait until every channel the admin is bound to can deliver, then send; `false` only when
/// shutdown ended the wait — the caller sends nothing and keeps its place.
///
/// An unregistered transport is waited for as long as it takes. A registered but not-ready channel
/// is waited for at most [`USER_DELIVERY_NOT_READY_LIMIT`]; a binding that cannot become
/// deliverable is not waited for.
pub async fn wait_for_user_delivery() -> bool {
    let user_name = crate::users::ADMIN_USER_NAME;
    let mut wait = USER_DELIVERY_WAIT_FIRST;
    let mut not_ready_until = None;
    let mut read_failure_reported = false;
    loop {
        let blocker = match delivery_blocker(user_name).await {
            Ok(blocker) => blocker,
            // A store that cannot be read says nothing about readiness: bounded like a relay that
            // never becomes ready, and said once.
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
            // An unregistered transport is coming up: wait as long as that takes.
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

enum Blocker {
    Ready,
    ComingUp,
    NotReady,
}

/// One reading of what [`wait_for_user_delivery`] waits on, re-asked rather than signalled because
/// a local relay reports ready without knowing who waits. A store that is not answering is
/// reported, not mistaken for a transport coming up.
async fn delivery_blocker(user_name: &str) -> anyhow::Result<Blocker> {
    let Some(store) = crate::users::store_if_ready() else {
        return Ok(Blocker::ComingUp);
    };
    let bindings = store.get_user_channels(user_name).await?;
    // Only a binding whose channel produced an address can be waited on.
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

/// The claims installed at boot, one per channel: the one answer to "which channel owns this key",
/// in place before any listener exists.
static CREDENTIAL_OWNERS: std::sync::Mutex<Vec<CredentialOwner>> =
    std::sync::Mutex::new(Vec::new());

/// Install a channel's claim on the keys it owns; idempotent, the latest wins.
pub fn install_credential_owner(owner: CredentialOwner) {
    let mut owners = CREDENTIAL_OWNERS.lock().unwrap_poison();
    match owners.iter_mut().find(|held| held.channel == owner.channel) {
        Some(held) => *held = owner,
        None => owners.push(owner),
    }
}

/// The installed claim naming `key`, cloned out of the lock.
fn installed_owner_of(key: &str) -> Option<CredentialOwner> {
    CREDENTIAL_OWNERS
        .lock()
        .unwrap_poison()
        .iter()
        .find(|owner| owner.keys.contains(&key))
        .cloned()
}

/// The first stored value among a claim's keys.
fn claim_value(config: &crate::config::ConfigData, keys: &[&str]) -> Option<String> {
    keys.iter()
        .find_map(|key| crate::config::trimmed_or_none(config.get_string_field(key)?))
}

/// The claim installed under `name`, cloned out of the lock.
fn installed_claim(owners: &[CredentialOwner], name: &str) -> Option<CredentialOwner> {
    owners.iter().find(|owner| owner.channel == name).cloned()
}

/// The claim `name` installed and the credential it stores; `None` when nothing claims it or its
/// keys are empty.
fn stored_claim(
    owners: &[CredentialOwner],
    config: &crate::config::ConfigData,
    name: &str,
) -> Option<(CredentialOwner, String)> {
    let owner = installed_claim(owners, name)?;
    let value = claim_value(config, owner.keys)?;
    Some((owner, value))
}

/// The credential the channel `name` has stored; `None` before the composition root installs the
/// claim.
#[must_use]
pub(crate) fn stored_credential(name: &str) -> Option<String> {
    let owners = CREDENTIAL_OWNERS.lock().unwrap_poison();
    stored_claim(&owners, &crate::config::CONFIG.snapshot(), name).map(|(_, value)| value)
}

/// Check the channel `name`'s stored credential through its own claim — the check a save passes.
pub(crate) async fn validate_stored_credential(name: &str) -> anyhow::Result<()> {
    let (owner, value) = {
        let owners = CREDENTIAL_OWNERS.lock().unwrap_poison();
        let owner = installed_claim(&owners, name)
            .ok_or_else(|| anyhow::anyhow!("the {name} channel has no credential configured"))?;
        // The keys are the claim's, so the refusal names what is missing without this module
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

/// Whether a channel owns `key` — what a config write asks before treating a value as a credential.
#[must_use]
pub fn owns_credential(key: &str) -> bool {
    installed_owner_of(key).is_some()
}

/// Check a credential before it is stored, through the installed claim on the key; `Ok(None)` when
/// nothing owns it.
pub async fn validate_credential(key: &str, value: &str) -> anyhow::Result<Option<String>> {
    let Some(owner) = installed_owner_of(key) else {
        return Ok(None);
    };
    (owner.validate)(value.to_string()).await.map(Some)
}

/// Tell the channel that owns a key that its stored value changed, so it is rebuilt; `Ok(false)`
/// when nothing owns it or no live channel exists. A listener cannot replace itself: the rebuild is
/// the composition root's (`lifecycle::restart`).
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

/// Mirror a message typed on a local surface (GUI, voice, command line) to the account's other
/// channels as a quote, before enrichment, so the typed text is preserved.
///
/// Only local sources mirror, so no echo loop. Empty messages are skipped, and so is a media-only
/// one unless it carries a [`ReplyReference`], which leads as a `↩ {author}: {snippet}` line; media
/// markers are stripped. `<blockquote>` is the quote form the product's own surfaces render.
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
        // The same resolution a notice asks for: the channel and the address it produces.
        let Address::Reachable(channel, recipient) = address_of(&message.user_name, &binding)
        else {
            continue;
        };
        // The quote is marker-free, so an empty root list cannot turn the user's text into a
        // refusal.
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

/// Broadcast an agent response to CHAT_BROADCAST and persist it to chat_history — the canonical
/// entry point for every agent response. Nothing speaks here: only the admin `say` tool does.
/// Primitive fields so the per-agent loop can pass a `UserRecord`.
pub(crate) async fn broadcast_and_persist_agent_response(
    user_name: &str,
    channel: &str,
    content: &str,
    agent_role: String,
    workspace: &str,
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
    );

    let store = crate::channels::chat_history::store();
    let _ = store
        .insert(&ChatHistoryInsert {
            message_id,
            user_name: user_name.to_string(),
            direction: "agent".to_string(),
            content: content.to_string(),
            agent_role: Some(agent_role),
            workspace: workspace.to_string(),
            timestamp: Some(timestamp),
            reply_reference: None,
        })
        .await;
}

/// Tell the user in the chat `msg` came from what became of the message, and keep the notice in
/// that conversation's history. The history write completes first; delivery to the originating
/// channel is spawned detached, and a failed send is logged, never fatal.
pub async fn broadcast_and_persist_notice(msg: &ChannelMessage, content: &str) {
    broadcast_and_persist_agent_response(
        &msg.user_name,
        &msg.channel,
        content,
        "voice".to_string(),
        &msg.workspace,
    )
    .await;
    // The transport send runs on its own so a slow channel cannot hold the message that produced
    // the notice from reaching the Assistant.
    let channel = msg.channel.clone();
    let recipient = msg.reply_target.clone();
    let content = content.to_string();
    tokio::spawn(async move {
        if let Err(e) = send_text(&channel, &recipient, content).await {
            tracing::warn!(
                channel = %channel,
                error = %format!("{e:#}"),
                "Failed to deliver a chat notice to the user"
            );
        }
    });
}

/// Send a [`ChatEvent::Message`] to the broadcast channel — the single entry point for every
/// message broadcast. A caller that must correlate the broadcast with a persist generates a stable
/// [`message_id`] and [`timestamp`].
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
            reply_reference,
        });
    }
}

/// Normally the pre-enrichment `original`, but the stripped `enriched` content when the original
/// carried an inbound-attachment marker naming a temp file the daemon deletes. A hand-typed audio
/// marker is kept.
#[must_use]
pub fn persist_content(original: &str, enriched: &str) -> String {
    if has_inbound_temp_marker(original) {
        crate::util::strip_data_uris(enriched)
    } else {
        original.to_string()
    }
}

/// Broadcast an incoming user message to the GUI and persist it, mirroring it to the account's
/// other channels. `content_for_history` is what is stored and mirrored (see [`persist_content`]);
/// the GUI bubble goes out first. Forwards [`ChannelMessage::optimistic_id`].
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

/// One incoming user bubble prepared for the acceptance transaction: the `chat_history` row is
/// inserted in the same transaction as the message row; the GUI broadcast and channel mirror happen
/// after commit.
pub(crate) struct IncomingBubble {
    pub message_id: String,
    pub timestamp: String,
    pub msg: ChannelMessage,
    pub broadcast_content: String,
    pub content_for_history: String,
}

/// Prepare an incoming bubble: generate its ids and write its `chat_history` row inside `tx`.
pub(crate) async fn insert_incoming_bubble_tx(
    tx: &crate::db::TxGuard<'_>,
    msg: &ChannelMessage,
    broadcast_content: &str,
    content_for_history: &str,
) -> anyhow::Result<IncomingBubble> {
    let message_id = crate::generate_id();
    let timestamp = db::now();
    crate::channels::chat_history::insert_tx(
        tx,
        &ChatHistoryInsert {
            message_id: message_id.clone(),
            user_name: msg.user_name.clone(),
            direction: "user".to_string(),
            content: content_for_history.to_string(),
            agent_role: None,
            workspace: msg.workspace.clone(),
            timestamp: Some(timestamp.clone()),
            reply_reference: msg.reply_reference.clone(),
        },
    )
    .await?;
    Ok(IncomingBubble {
        message_id,
        timestamp,
        msg: msg.clone(),
        broadcast_content: broadcast_content.to_string(),
        content_for_history: content_for_history.to_string(),
    })
}

/// Broadcast and mirror one incoming bubble after the acceptance transaction committed.
pub(crate) async fn broadcast_incoming_bubble(bubble: IncomingBubble) {
    broadcast_chat_event(
        &bubble.message_id,
        &bubble.msg.user_name,
        &bubble.broadcast_content,
        ChatDirection::User,
        &bubble.msg.channel,
        None,
        &bubble.msg.workspace,
        bubble.msg.optimistic_id.clone(),
        bubble.msg.reply_reference.clone(),
        &bubble.timestamp,
    );
    let mut mirror_msg = bubble.msg;
    mirror_msg.content = bubble.content_for_history;
    mirror_to_user_channels(&mirror_msg).await;
}

/// One enriched incoming part, ready for the acceptance transaction.
#[derive(Clone)]
pub struct IncomingPart {
    pub msg: ChannelMessage,
    pub broadcast_content: String,
    pub content_for_history: String,
}

/// Accept one user message into the Assistant's conversation: the single acceptance point.
///
/// In ONE transaction it inserts the `agent_messages` row (with `inbound_id`, so a repeat is a
/// silent "already accepted"), writes each part's `chat_history` bubble, settles the intake ledger
/// and removes the `inbound_messages` row. Broadcast and channel mirror happen after commit. Returns
/// `Ok(false)` when the sender has no account (the caller replies on the channel without a row).
#[expect(clippy::too_many_arguments)]
pub async fn accept_user_message(
    user_name: &str,
    workspace: &str,
    channel: &str,
    content: String,
    inbound_id: Option<String>,
    intake_account: Option<&str>,
    intake: &[i64],
    parts: Vec<IncomingPart>,
) -> anyhow::Result<bool> {
    if !crate::users::account_exists(user_name).await {
        return Ok(false);
    }
    let conn = &crate::session::store().conn;
    let user_name = user_name.to_string();
    let workspace = workspace.to_string();
    let channel = channel.to_string();
    let intake_account = intake_account.map(str::to_string);
    let intake = intake.to_vec();
    let accepted = crate::db::write_tx(conn, move |tx| {
        let user_name = user_name.clone();
        let workspace = workspace.clone();
        let channel = channel.clone();
        let content = content.clone();
        let inbound_id = inbound_id.clone();
        let intake_account = intake_account.clone();
        let intake = intake.clone();
        let parts = parts.clone();
        Box::pin(async move {
            let conversation =
                crate::agent_messages::assistant_conversation_tx(tx, &user_name).await?;
            let message = crate::agent_messages::NewMessage::new(
                conversation.id.clone(),
                crate::agent_messages::user_sender(&user_name),
                content,
            )
            .request(true)
            .workspace(workspace)
            .account(user_name)
            .channel(channel)
            .inbound_id(inbound_id.clone());
            let row_id = crate::agent_messages::insert_tx(tx, &message).await?;
            if row_id.is_none() {
                // Already accepted: settle the ledger in the same transaction without duplicating
                // anything.
                settle_ledger_tx(
                    tx,
                    intake_account.as_deref(),
                    &intake,
                    inbound_id.as_deref(),
                )
                .await?;
                return Ok(None);
            }
            let mut bubbles = Vec::with_capacity(parts.len());
            for part in &parts {
                bubbles.push(
                    insert_incoming_bubble_tx(
                        tx,
                        &part.msg,
                        &part.broadcast_content,
                        &part.content_for_history,
                    )
                    .await?,
                );
            }
            settle_ledger_tx(
                tx,
                intake_account.as_deref(),
                &intake,
                inbound_id.as_deref(),
            )
            .await?;
            Ok::<Option<(String, Vec<IncomingBubble>)>, anyhow::Error>(Some((
                conversation.id,
                bubbles,
            )))
        })
    })
    .await?;
    let Some((conv_id, bubbles)) = accepted else {
        return Ok(true);
    };
    for bubble in bubbles {
        broadcast_incoming_bubble(bubble).await;
    }
    crate::agent_messages::wake(&conv_id);
    Ok(true)
}

/// Settle the ledger rows and the inbound acceptance row inside the caller's transaction.
async fn settle_ledger_tx(
    tx: &crate::db::TxGuard<'_>,
    intake_account: Option<&str>,
    intake: &[i64],
    inbound_id: Option<&str>,
) -> anyhow::Result<()> {
    if let Some(account) = intake_account
        && !intake.is_empty()
    {
        crate::intake_ledger::settle_events_tx(tx, account, intake).await?;
    }
    if let Some(id) = inbound_id {
        crate::channels::inbound::remove_tx(tx, id).await?;
    }
    Ok(())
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

/// Log a typing task's crash; cancel the token first.
pub async fn stop_typing(handle: tokio::task::JoinHandle<()>) {
    if let Err(error) = handle.await {
        tracing::error!("Typing task crashed: {error}");
    }
}

/// The GUI channel — always registered, even dashboard-only. The UI pushes into `GUI_MESSAGE_TX`;
/// `listen()` records each message as durably accepted before forwarding it (and replays what a
/// previous stop left accepted); `send()` is a no-op, since responses are broadcast and persisted
/// centrally by [`broadcast_and_persist_agent_response`].
pub struct GuiChannel {
    gui_rx: std::sync::Mutex<Option<mpsc::UnboundedReceiver<ChannelMessage>>>,
}

impl GuiChannel {
    /// Returns `(Self, gui_tx)`; the caller stores `gui_tx`, registers this channel and calls
    /// `listen(tx)`.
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
    /// Pure transport — broadcast and persistence are central.
    async fn send(&self, _message: &SendMessage) -> Result<SendOutcome, SendFailure> {
        Ok(SendOutcome::default())
    }

    async fn listen(&self, tx: mpsc::Sender<ChannelMessage>) -> anyhow::Result<()> {
        // Take the receiver from the internal mutex: after this we own it.
        let mut gui_rx = self
            .gui_rx
            .lock()
            .unwrap_poison()
            .take()
            .expect("GuiChannel::listen() called twice");

        // Deliver what was accepted before a stop first: rows stay until the pipeline durably
        // accepts them.
        for (id, mut msg) in inbound::take_all("gui").await {
            msg.inbound_id = Some(id);
            if tx.send(msg).await.is_err() {
                tracing::info!("GuiChannel: pipeline closed — accepted messages stay for replay");
                return Ok(());
            }
        }

        while let Some(mut msg) = gui_rx.recv().await {
            if msg.inbound_id.is_none()
                && let Err(err) = inbound::accept(&mut msg).await
            {
                tracing::warn!(%err, "GuiChannel: could not record an accepted message; forwarding it anyway");
            }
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

// VoiceChannel: the transport for the voice pipeline, its only producer; the pipeline runs on every
// platform, so the name always resolves.

/// Registered so routing can resolve `"voice"`; `send()` is a no-op like [`GuiChannel`].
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

/// Register the transports that are always present: today the voice channel. Called from
/// `init_message_pipeline`; the registry must already exist.
pub fn register_global() {
    let channel: Arc<dyn Channel> = Arc::new(VoiceChannel);
    channel_registry().register(channel);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An account name no test binds: these tests only read the shared user store.
    const UNBOUND_ACCOUNT: &str = "nobody-is-bound-here";

    /// An account bound to the stub that takes the body and then fails.
    const HALF_DELIVERED_ACCOUNT: &str = "bound-to-a-half-delivering-channel";

    /// The transport the [`ReadyChannel`] stub stands in for.
    const COMING_UP_CHANNEL: &str = "coming-up";

    /// The test-only key the claim below owns, never a product key.
    const TEST_CLAIM_KEY: &str = "test_claim_key";

    /// Two real configuration fields, in priority order: a claim's keys are configuration keys.
    const TEST_CLAIM_CONFIG_KEYS: [&str; 2] = [
        crate::config::CONFIG_KEY_PROVIDER_KEY,
        crate::config::CONFIG_KEY_PROVIDER_ENDPOINT_KEY,
    ];

    /// Install a claim under a key nothing else claims, so a check runs without touching the
    /// transport's own.
    fn install_test_claim() {
        install_credential_owner(CredentialOwner::new(
            "test-claim",
            &[TEST_CLAIM_KEY],
            |value| Box::pin(async move { Ok(format!("claim for {value}")) }),
        ));
    }

    /// No binding means nowhere to deliver — a supported configuration, so the fan-out says so
    /// instead of failing.
    #[tokio::test]
    #[serial_test::serial(channel_registry)]
    async fn notify_user_answers_unbound_for_an_account_with_no_binding() {
        crate::util::test::init_test_stores().await;
        CHANNEL_REGISTRY.get_or_init(ChannelRegistry::default);
        assert_eq!(
            notify_user_to(UNBOUND_ACCOUNT, "a notice").await.unwrap(),
            Delivery::Unbound
        );
    }

    /// A send that failed after the body reached the owner is delivery, not "nobody was told".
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
            notify_user_to(HALF_DELIVERED_ACCOUNT, "a notice")
                .await
                .unwrap(),
            Delivery::Delivered
        );
        registry.unregister_if(&registry.get(COMING_UP_CHANNEL).expect("just registered"));
    }

    /// A ready channel that resolves any address; `delivers` picks whether its send succeeds.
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

    /// The credential a channel reads is the one its claim names; a claimed one reads its first
    /// stored key and is checked on it.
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

    /// A key nothing claims is not checked; a claimed one is checked through its claim.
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

    /// A channel that has not come up is reported once at the shipped filter; anything proving it
    /// serves clears the entry, so a channel that goes away is reported again.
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
