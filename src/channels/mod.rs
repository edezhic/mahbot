//! The shared middle of every conversation: the helpers moving a message between a transport, the
//! persistence layer and the GUI. [`contract`] is the interface, [`product`] the answer to it,
//! [`lifecycle`] builds and retires the configured transport, [`composition`] names it, and
//! [`registry`] holds what is live; the Bot API server is a product service because it outlives
//! every listener. Inbound acceptance is [`accept_user_message`], the single write path into
//! `messages`.

pub(crate) mod chat_draft;
pub mod composition;
pub mod contract;
mod enrichment;
pub(crate) mod inbound;
pub mod lifecycle;
pub mod product;
pub mod registry;
pub(crate) mod reply;
pub(crate) mod telegram;
pub use contract::{
    Accounts, BurstRecord, Capabilities, Channel, ChannelCredential, ChannelMessage,
    ChannelServices, CredentialOwner, DeliveryRef, ErrorsListing, IntakeJournal, IntakeLedger,
    LocalRelay, MEDIA_MARKER_RE, MediaMarkerKind, MenuCommand, Operations, Outbound, OutboundHttp,
    RefusedMarker, RelayMode, ReplyReference, SendFailure, SendMessage, SendOutcome,
    SenderIdentity, Staging, WindDown, has_media_marker, image_marker_targets, parse_media_marker,
};
pub(crate) use enrichment::marked_transcript;
pub use enrichment::{EnrichedMessage, LinkBudget, enrich_links, enrich_message};
pub use registry::{CHANNEL_REGISTRY, ChannelRegistry, channel_registry};
pub use reply::reply_marker;

/// The boundary a collected burst's parts are joined with.
pub const GROUP_PART_SEPARATOR: &str = "\n\n--- next message ---\n\n";

use crate::ChatDirection;
use crate::util::{ModelText, UnwrapPoison};
use async_trait::async_trait;
use enrichment::has_inbound_temp_marker;
use std::collections::HashSet;
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// Telegram's typing action expires after ~5s, so it is refreshed well inside that window.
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

/// Deliver each block as its own preformatted code block to the address a message carries.
pub async fn reply_to_code_blocks(
    message: &ChannelMessage,
    blocks: &[String],
) -> anyhow::Result<()> {
    let send = SendMessage::code_blocks(blocks.to_vec(), &message.reply_target);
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

/// Mirror a message typed on a local surface (GUI, voice, chat API) to the account's other
/// channels as a quote, before enrichment, so the typed text is preserved. Returns the deliveries
/// the mirror performed, so the caller can record their message ids on the row.
///
/// Only local sources mirror, so no echo loop. Empty messages are skipped, and so is a media-only
/// one unless it carries a [`ReplyReference`], which leads as a `↩ {author}: {snippet}` line; media
/// markers are stripped. `<blockquote>` is the quote form the product's own surfaces render.
pub async fn mirror_to_user_channels(message: &ChannelMessage) -> Vec<DeliveryRef> {
    let mut refs = Vec::new();
    if !matches!(message.channel.as_str(), "gui" | "voice")
        && message.channel != crate::chat::CHANNEL_CHAT_API
    {
        return refs;
    }
    let trimmed = message.content.trim();
    if trimmed.is_empty() {
        return refs;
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
            return refs;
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
        None if content.is_empty() => return refs,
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
        match deliver(channel.as_ref(), &quote).await {
            Ok(outcome) => refs.extend(outcome.deliveries),
            Err(error) => {
                tracing::error!(
                    user = %message.user_name,
                    recipient = %recipient,
                    %error,
                    "Failed to mirror local message to another channel"
                );
                refs.extend(error.deliveries);
            }
        }
    }
    refs
}

/// Broadcast a notice to CHAT_BROADCAST and persist it as a row to the user from `system` — the
/// voice and enrichment notices. `parent` is the request row the notice belongs to, when there is
/// one. Silent channels write the row without a broadcast.
pub(crate) async fn broadcast_and_persist_agent_response(
    user_name: &str,
    channel: &str,
    content: &str,
    workspace: &str,
    parent: Option<i64>,
) {
    let message = crate::agent_messages::NewMessage::new(
        crate::agent_messages::user_sender(user_name),
        crate::agent_messages::SYSTEM,
        content,
    )
    .parent(parent)
    .request(false)
    .workspace(crate::users::personal_workspace_name(user_name))
    .account(user_name)
    .channel(channel)
    .terminal();
    let row = match crate::agent_messages::send(message).await {
        Ok(Some(id)) => crate::agent_messages::get(&crate::session::store().conn, id)
            .await
            .ok()
            .flatten(),
        _ => None,
    };
    let Some(row) = row else {
        tracing::warn!(user = %user_name, "Failed to persist a notice row");
        return;
    };
    if crate::chat::is_silent_channel(channel) {
        return;
    }
    broadcast_chat_event(
        row.id,
        user_name,
        content,
        ChatDirection::System,
        channel,
        None,
        workspace,
        None,
        row.reply_to,
        &row.created_at,
    );
}

/// Tell the user in the chat `msg` came from what became of the message, and keep the notice as a
/// row to the user from `system`, belonging to the request row `parent`. The row write completes
/// first; delivery to the originating channel is spawned detached, and a failed send is logged,
/// never fatal.
pub async fn broadcast_and_persist_notice(
    msg: &ChannelMessage,
    content: &str,
    parent: Option<i64>,
) {
    broadcast_and_persist_agent_response(
        &msg.user_name,
        &msg.channel,
        content,
        &msg.workspace,
        parent,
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
/// message broadcast. A silent channel (`agents_api`) is never broadcast. A caller that must
/// correlate the broadcast with a persist passes the row id and its timestamp.
#[expect(clippy::too_many_arguments)]
pub(crate) fn broadcast_chat_event(
    message_id: i64,
    user_name: &str,
    content: &str,
    direction: ChatDirection,
    channel: &str,
    role: Option<String>,
    workspace: &str,
    optimistic_id: Option<i64>,
    reply_to: Option<i64>,
    timestamp: &str,
) {
    use crate::ChatEvent;

    if crate::chat::is_silent_channel(channel) {
        return;
    }
    if let Some(tx) = crate::CHAT_BROADCAST.get() {
        let _ = tx.send(ChatEvent::Message {
            message_id,
            user_name: user_name.to_string(),
            content: content.to_string(),
            direction,
            timestamp: timestamp.to_string(),
            channel: channel.to_string(),
            role,
            workspace: workspace.to_string(),
            optimistic_id,
            reply_to,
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

/// One enriched incoming part, ready for the acceptance transaction.
#[derive(Clone)]
pub struct IncomingPart {
    pub msg: ChannelMessage,
    /// The user's raw text for this part (the row's `text`).
    pub raw: String,
    /// The bubble display for this part: durable attachment paths, no service wrapping.
    pub display: String,
    /// The model-facing text for this part: enriched, link summaries included, no reply marker,
    /// kept as trusted/untrusted provenance segments.
    pub model: ModelText,
}

/// Finish one enriched incoming part: its bubble display and its model-facing text (link summaries
/// included, no reply marker). `display` is the bubble text — durable copies, no service wrapping;
/// `model` is the enriched model text whose provenance segments are preserved.
pub async fn prepare_part(
    part: &mut ChannelMessage,
    raw: &str,
    display: String,
    links: &mut LinkBudget,
    model: ModelText,
) -> IncomingPart {
    let model = if let Some(summaries) = enrich_links(&part.content, links).await {
        tracing::info!(
            channel = %part.channel,
            user_name = %part.user_name,
            "Link enricher: prepended URL summaries to message"
        );
        let mut combined = ModelText::untrusted(format!("{summaries}\n\n"));
        combined.push(model);
        combined
    } else {
        model
    };
    IncomingPart {
        msg: part.clone(),
        raw: raw.to_string(),
        display,
        model,
    }
}

/// The enrichment `work` JSON of one incoming row: per-part model/display copies when they differ
/// from the raw text, and each part's channel reply reference as the fallback when no row is found.
/// `model` is trusted/untrusted segments (a legacy string is read as untrusted).
pub(crate) fn incoming_work(parts: &[IncomingPart]) -> Option<serde_json::Value> {
    let mut entries = Vec::with_capacity(parts.len());
    let mut any = false;
    for part in parts {
        let mut entry = serde_json::Map::new();
        if part.model.plain() != part.raw {
            entry.insert("model".to_string(), part.model.to_json());
            any = true;
        }
        if part.display != part.raw {
            entry.insert(
                "display".to_string(),
                serde_json::Value::String(part.display.clone()),
            );
            any = true;
        }
        if let Some(reply) = &part.msg.reply_reference {
            entry.insert(
                "reply".to_string(),
                serde_json::json!({ "author": reply.author, "snippet": reply.snippet }),
            );
            any = true;
        }
        entries.push(serde_json::Value::Object(entry));
    }
    any.then(|| serde_json::json!({ "parts": entries }))
}

/// What [`accept_user_message`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcceptOutcome {
    /// The row written for the message.
    Accepted(i64),
    /// The same `inbound_id` was already accepted; nothing was written.
    Duplicate,
    /// The sender has no account (the caller replies on the channel without a row).
    UnknownAccount,
}

/// Accept one user message into the Assistant's conversation: the single acceptance point.
///
/// In ONE transaction it inserts the `messages` row (the user's raw text, with `inbound_id` so a
/// repeat is a silent "already accepted", the enrichment in `work` and the resolved `reply_to`),
/// settles the intake ledger and removes the `inbound_messages` row. Broadcast and channel mirror
/// happen after commit, one event per row.
#[expect(clippy::too_many_lines)]
pub async fn accept_user_message(
    user_name: &str,
    workspace: &str,
    channel: &str,
    inbound_id: Option<String>,
    intake_account: Option<&str>,
    intake: &[i64],
    parts: Vec<IncomingPart>,
) -> anyhow::Result<AcceptOutcome> {
    if !crate::users::account_exists(user_name).await {
        return Ok(AcceptOutcome::UnknownAccount);
    }
    let conn = &crate::session::store().conn;
    // A reply target a surface supplied must be a visible row of this user's chat; an unknown or
    // foreign id is dropped rather than linked.
    let reply_to_row = match parts.first().and_then(|part| part.msg.reply_to_row) {
        Some(id) => match crate::chat::validate_reply_to(conn, user_name, Some(id)).await {
            Ok(valid) => valid,
            Err(error) => {
                tracing::warn!(user = %user_name, id, %error, "Ignoring an invalid reply-to");
                None
            }
        },
        None => None,
    };
    // The row's text is the user's raw parts joined by the burst separator.
    let content = parts
        .iter()
        .map(|part| part.raw.as_str())
        .collect::<Vec<_>>()
        .join(GROUP_PART_SEPARATOR);
    let user_name_tx = user_name.to_string();
    let workspace_tx = workspace.to_string();
    let channel_tx = channel.to_string();
    let content_tx = content.clone();
    let inbound_id_tx = inbound_id.clone();
    let intake_account_tx = intake_account.map(str::to_string);
    let intake_tx = intake.to_vec();
    let parts_tx = parts.clone();
    let accepted = crate::db::write_tx(conn, move |tx| {
        let user_name = user_name_tx.clone();
        let workspace = workspace_tx.clone();
        let channel = channel_tx.clone();
        let content = content_tx.clone();
        let inbound_id = inbound_id_tx.clone();
        let intake_account = intake_account_tx.clone();
        let intake = intake_tx.clone();
        let parts = parts_tx.clone();
        Box::pin(async move {
            let conversation =
                crate::agent_messages::assistant_conversation_tx(tx, &user_name).await?;
            let reply_to = match reply_to_row {
                Some(row) => Some(row),
                None => match parts.first() {
                    Some(part) => match (part.msg.reply_to_message_id, part.msg.chat.as_deref()) {
                        (Some(message_id), Some(chat)) => {
                            crate::chat::row_for_channel_ref_tx(
                                tx, &user_name, &channel, chat, message_id,
                            )
                            .await?
                        }
                        _ => None,
                    },
                    None => None,
                },
            };
            let work = incoming_work(&parts);
            let message = crate::agent_messages::NewMessage::new(
                conversation.id.clone(),
                crate::agent_messages::user_sender(&user_name),
                content,
            )
            .request(true)
            .workspace(workspace)
            .account(user_name.clone())
            .channel(channel)
            .reply_to(reply_to)
            .work(work)
            .inbound_id(inbound_id.clone());
            let Some(row_id) = crate::agent_messages::insert_tx(tx, &message).await? else {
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
            };
            settle_ledger_tx(
                tx,
                intake_account.as_deref(),
                &intake,
                inbound_id.as_deref(),
            )
            .await?;
            Ok::<Option<(String, i64)>, anyhow::Error>(Some((conversation.id, row_id)))
        })
    })
    .await?;
    let Some((conv_id, row_id)) = accepted else {
        return Ok(AcceptOutcome::Duplicate);
    };
    let display = parts
        .iter()
        .map(|part| part.display.as_str())
        .collect::<Vec<_>>()
        .join(GROUP_PART_SEPARATOR);
    // Mirror one message per row to the account's other channels, recording the deliveries.
    let mut mirror_msg = parts.first().map_or_else(
        || ChannelMessage::new(user_name, channel, content.clone()),
        |part| part.msg.clone(),
    );
    mirror_msg.content.clone_from(&content);
    mirror_msg.workspace = workspace.to_string();
    crate::chat::finish_accepted(
        conn,
        row_id,
        &conv_id,
        user_name,
        &display,
        &mirror_msg,
        parts.first().and_then(|part| part.msg.optimistic_id),
    )
    .await;
    Ok(AcceptOutcome::Accepted(row_id))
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

/// The live "assistant is working" cue for one Assistant turn: the desktop Home chat's typing
/// bubble and the typing action on every typing-capable channel binding of the turn's user.
///
/// Best-effort by construction: starting and stopping never await, the channel sends run on a
/// detached task that races cancellation, and a slow or failing channel can never hold up the
/// turn or its answer. Dropping the indicator stops the cue on every path, panic included.
pub(crate) struct TypingIndicator {
    cancel: CancellationToken,
    user: String,
    workspace: String,
}

impl TypingIndicator {
    /// Start the cue; `user` is the account whose assistant is working.
    pub(crate) fn start(user: &str) -> Self {
        let workspace = crate::users::personal_workspace_name(user);
        broadcast_typing(user, &workspace, true);
        let cancel = CancellationToken::new();
        let task_cancel = cancel.clone();
        let task_user = user.to_string();
        tokio::spawn(async move { run_typing(&task_user, task_cancel).await });
        Self {
            cancel,
            user: user.to_string(),
            workspace,
        }
    }
}

impl Drop for TypingIndicator {
    fn drop(&mut self) {
        self.cancel.cancel();
        broadcast_typing(&self.user, &self.workspace, false);
    }
}

fn broadcast_typing(user: &str, workspace: &str, is_typing: bool) {
    if let Some(tx) = crate::CHAT_BROADCAST.get() {
        let _ = tx.send(crate::ChatEvent::Typing {
            user_name: user.to_string(),
            is_typing,
            workspace: workspace.to_string(),
        });
    }
}

/// One Assistant turn's typing sends: every typing-capable binding of `user` gets its own
/// detached refresh task, cancelled with the turn. The spawned resolver; nothing awaits it.
async fn run_typing(user: &str, cancel: CancellationToken) {
    let Some(store) = crate::users::USER_STORE.get() else {
        return;
    };
    let Ok(Some(record)) = store.find_by_name(user).await else {
        return;
    };
    let mut seen = HashSet::new();
    for binding in &record.channels {
        let Some(reply_target) = binding.reply_target.as_deref() else {
            continue;
        };
        let Address::Reachable(channel, recipient) = address_of(&record.name, binding) else {
            continue;
        };
        if !channel.capabilities().typing
            || !seen.insert((binding.channel.clone(), reply_target.to_string()))
        {
            continue;
        }
        let cancel = cancel.clone();
        tokio::spawn(async move { refresh_typing(channel, recipient, cancel).await });
    }
}

/// Refresh one channel's typing action until `cancel` fires. The first tick is immediate.
async fn refresh_typing(channel: Arc<dyn Channel>, recipient: String, cancel: CancellationToken) {
    let mut interval = tokio::time::interval(std::time::Duration::from_secs(
        CHANNEL_TYPING_REFRESH_INTERVAL_SECS,
    ));
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        // `biased` makes a cancelled turn win over a ready tick, so a typing action is never sent
        // after the turn has ended.
        tokio::select! {
            biased;
            () = cancel.cancelled() => break,
            _ = interval.tick() => {}
        }
        tokio::select! {
            biased;
            () = cancel.cancelled() => break,
            result = channel.start_typing(&recipient) => {
                if let Err(e) = result {
                    tracing::debug!(channel = channel.name(), error = %e, "Failed to start typing");
                }
            }
        }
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

    /// A channel stub standing in for one transport: records every recipient `start_typing`
    /// receives, and can optionally block forever to prove the indicator never awaits it.
    struct TypingStub {
        name: &'static str,
        typing: bool,
        blocks: bool,
        recipients: Arc<std::sync::Mutex<Vec<String>>>,
        called: Arc<tokio::sync::Notify>,
        abandoned: Arc<std::sync::atomic::AtomicBool>,
    }

    impl TypingStub {
        fn new(name: &'static str, typing: bool, blocks: bool) -> Self {
            Self {
                name,
                typing,
                blocks,
                recipients: Arc::new(std::sync::Mutex::new(Vec::new())),
                called: Arc::new(tokio::sync::Notify::new()),
                abandoned: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            }
        }
    }

    struct AbandonOnDrop(Arc<std::sync::atomic::AtomicBool>);

    impl Drop for AbandonOnDrop {
        fn drop(&mut self) {
            self.0.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }

    #[async_trait]
    impl Channel for TypingStub {
        async fn send(&self, _message: &SendMessage) -> Result<SendOutcome, SendFailure> {
            Ok(SendOutcome::default())
        }

        async fn listen(&self, _tx: mpsc::Sender<ChannelMessage>) -> anyhow::Result<()> {
            Ok(())
        }

        fn name(&self) -> &'static str {
            self.name
        }

        fn capabilities(&self) -> Capabilities {
            Capabilities {
                typing: self.typing,
            }
        }

        fn resolve_recipient(&self, _user: &str, address: &str) -> Option<String> {
            Some(format!("to-{address}"))
        }

        async fn start_typing(&self, recipient: &str) -> anyhow::Result<()> {
            self.recipients
                .lock()
                .unwrap_poison()
                .push(recipient.to_string());
            self.called.notify_one();
            if self.blocks {
                let _abandon = AbandonOnDrop(self.abandoned.clone());
                std::future::pending::<()>().await;
            }
            Ok(())
        }
    }

    fn subscribe_chat_events() -> tokio::sync::broadcast::Receiver<crate::ChatEvent> {
        crate::CHAT_BROADCAST
            .get_or_init(|| {
                let (tx, _rx) = tokio::sync::broadcast::channel(256);
                tx
            })
            .subscribe()
    }

    async fn next_typing_event(
        events: &mut tokio::sync::broadcast::Receiver<crate::ChatEvent>,
        user: &str,
    ) -> (bool, String) {
        loop {
            match tokio::time::timeout(std::time::Duration::from_secs(1), events.recv())
                .await
                .expect("a typing event arrives")
            {
                Ok(crate::ChatEvent::Typing {
                    user_name,
                    is_typing,
                    workspace,
                }) if user_name == user => return (is_typing, workspace),
                Ok(_) => {}
                Err(error) => panic!("chat broadcast failed: {error}"),
            }
        }
    }

    async fn bind_typing_account(user: &str, channel: &str, reply_target: &str) {
        let store = crate::users::store_if_ready().expect("the test stores are up");
        store.add_user(user).await.unwrap();
        store.bind_channel(user, channel, "ident").await.unwrap();
        store
            .update_channel_contact(channel, "ident", reply_target)
            .await
            .unwrap();
    }

    async fn cleanup_typing_account(user: &str, channel: &str) {
        let store = crate::users::store_if_ready().expect("the test stores are up");
        store.delete_user(user).await.unwrap();
        let registry = channel_registry();
        if let Some(registered) = registry.get(channel) {
            registry.unregister_if(&registered);
        }
    }

    /// One Assistant turn's cue broadcasts the Home bubble on start and stop, and calls the
    /// typing action of each typing-capable channel with the resolved recipient.
    #[tokio::test]
    #[serial_test::serial(channel_registry)]
    async fn typing_indicator_broadcasts_and_drives_typing_channels() {
        crate::util::test::init_test_stores().await;
        let registry = CHANNEL_REGISTRY.get_or_init(ChannelRegistry::default);
        const CHANNEL_NAME: &str = "typing-stub-live";
        const DISABLED_NAME: &str = "typing-stub-disabled";
        const USER: &str = "typing-indicator-live-user";
        let stub = Arc::new(TypingStub::new(CHANNEL_NAME, true, false));
        let disabled = Arc::new(TypingStub::new(DISABLED_NAME, false, false));
        bind_typing_account(USER, CHANNEL_NAME, "chat-42").await;
        bind_typing_account(USER, DISABLED_NAME, "chat-9").await;
        registry.register(stub.clone());
        registry.register(disabled.clone());

        let mut events = subscribe_chat_events();
        let indicator = TypingIndicator::start(USER);
        let (is_typing, workspace) = next_typing_event(&mut events, USER).await;
        assert!(is_typing);
        assert_eq!(workspace, crate::users::personal_workspace_name(USER));

        tokio::time::timeout(std::time::Duration::from_secs(1), stub.called.notified())
            .await
            .expect("the stub's typing action runs");
        assert_eq!(
            *stub.recipients.lock().unwrap_poison(),
            vec!["to-chat-42".to_string()]
        );
        assert!(
            disabled.recipients.lock().unwrap_poison().is_empty(),
            "a channel without typing support is never asked"
        );

        drop(indicator);
        let (is_typing, stop_workspace) = next_typing_event(&mut events, USER).await;
        assert!(!is_typing);
        assert_eq!(stop_workspace, workspace);

        cleanup_typing_account(USER, CHANNEL_NAME).await;
        cleanup_typing_account(USER, DISABLED_NAME).await;
    }

    /// Starting and stopping never await a channel's send; dropping the indicator abandons a send
    /// that is still blocked.
    #[tokio::test]
    #[serial_test::serial(channel_registry)]
    async fn typing_indicator_never_awaits_a_blocked_channel() {
        crate::util::test::init_test_stores().await;
        let registry = CHANNEL_REGISTRY.get_or_init(ChannelRegistry::default);
        const CHANNEL_NAME: &str = "typing-stub-blocked";
        const USER: &str = "typing-indicator-blocked-user";
        let stub = Arc::new(TypingStub::new(CHANNEL_NAME, true, true));
        bind_typing_account(USER, CHANNEL_NAME, "chat-7").await;
        registry.register(stub.clone());
        let _events = subscribe_chat_events();

        tokio::time::timeout(std::time::Duration::from_secs(1), async {
            let indicator = TypingIndicator::start(USER);
            tokio::time::timeout(std::time::Duration::from_secs(1), stub.called.notified())
                .await
                .expect("the blocked send starts");
            drop(indicator);
        })
        .await
        .expect("start and drop return without awaiting the channel");

        tokio::time::timeout(std::time::Duration::from_secs(1), async {
            while !stub.abandoned.load(std::sync::atomic::Ordering::SeqCst) {
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("dropping the indicator abandons the blocked send");

        cleanup_typing_account(USER, CHANNEL_NAME).await;
    }

    #[tokio::test]
    async fn incoming_work_stores_the_model_as_provenance_segments() {
        let mut msg = ChannelMessage::new("test", "test", "hi");
        let mut model = ModelText::untrusted("hi ");
        model.push_trusted("[IMAGE:data:image/png;base64,AAA]");
        let mut links = LinkBudget::per_message();
        let part = prepare_part(&mut msg, "hi", "hi".to_string(), &mut links, model).await;
        let work = incoming_work(std::slice::from_ref(&part)).expect("model differs from raw");
        let segments = work["parts"][0]["model"]
            .as_array()
            .expect("model is a segment array");
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0]["text"], "hi ");
        assert_eq!(segments[0]["trust"], "untrusted");
        assert_eq!(segments[1]["text"], "[IMAGE:data:image/png;base64,AAA]");
        assert_eq!(segments[1]["trust"], "trusted");
    }
}
