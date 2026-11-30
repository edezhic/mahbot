//! The Telegram control plane: the bot commands, the action callbacks and the model pickers the bot
//! answers to, handled inline instead of through an agent turn.
//!
//! Not the transport ([`super`]) and not the burst collector ([`super::group`]): nothing here speaks
//! the Bot API. Every reply goes out through the neutral channel helpers
//! ([`crate::channels::reply_to`], [`crate::channels::send_message`]) or the
//! [`crate::channels::Channel`] operations `edit`/`answer`, so no handler knows which transport it
//! is answering on and none needs a downcast to reach one. [`control_input`] is the one place that
//! asks which channel a message came from, and it is the classifier rather than a handler: the
//! vocabulary it reads is Telegram's own, so no other channel's content is ever read as either.

use crate::agent::message_router;
use crate::channels::{ChannelMessage, SendMessage};
use crate::session::clear_session;
use crate::{Role, Workspace};
use std::sync::OnceLock;
use tracing::{debug, warn};

/// A Telegram bot text command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BotCommand {
    /// `/start` — show the welcome message.
    Start,
    /// `/clear` — reset the user's current session.
    Clear,
    /// `/image_models` — show image model selection keyboard.
    ImageModels,
    /// `/video_models` — show video model selection keyboard.
    VideoModels,
    /// `/board` — list every workspace's tickets (admin).
    Board,
    /// `/archive` — archive done & cancelled tickets from every workspace (admin).
    Archive,
    /// `/update` — self-update and restart the daemon (admin, only offered when the
    /// shared availability cache confirms an update).
    Update,
    /// `/agents` — replies that there is nothing to switch; no longer in any command
    /// menu, kept as a graceful reply.
    Agents,
}

/// Parse a Telegram bot text command, case-insensitively. `None` for anything else,
/// including other `/`-prefixed text, which is routed to the agent pipeline.
#[must_use]
pub fn parse_bot_command(content: &str) -> Option<BotCommand> {
    let content = content.trim();
    let cmd = content.split_once(' ').map_or(content, |(cmd, _)| cmd);
    match cmd.to_ascii_lowercase().as_str() {
        "/start" => Some(BotCommand::Start),
        "/clear" => Some(BotCommand::Clear),
        "/image_models" => Some(BotCommand::ImageModels),
        "/video_models" => Some(BotCommand::VideoModels),
        "/board" => Some(BotCommand::Board),
        "/archive" => Some(BotCommand::Archive),
        "/update" => Some(BotCommand::Update),
        "/agents" => Some(BotCommand::Agents),
        _ => None,
    }
}

/// The prefix a button's payload carries: `__act__<action>|<payload>`.
pub(crate) const ACTION_PREFIX: &str = "__act__";

/// Decode `__act__<action>|<payload>` into `(action, payload)`; `None` when the prefix is absent,
/// an empty payload when there is no `|`.
#[must_use]
fn decode_action(content: &str) -> Option<(String, String)> {
    let rest = content.strip_prefix(ACTION_PREFIX)?;
    match rest.split_once('|') {
        Some((action, payload)) => Some((action.to_string(), payload.to_string())),
        None => Some((rest.to_string(), String::new())),
    }
}

/// The control-plane input a message carries, handled without the assistant; `None` for the agent
/// path, a button press of no known kind included.
#[derive(Debug)]
pub enum ControlInput {
    Action((String, String)),
    Command(BotCommand),
}

/// Which control-plane input a message carries. Both conventions are Telegram's own — a bot command
/// and a `__act__` button payload — so a second channel's content is never read as either. A
/// message that opened with the urgent mark is never one.
#[must_use]
pub fn control_input(msg: &ChannelMessage) -> Option<ControlInput> {
    // The mark was consumed from `!/clear`, which arrives here as `/clear`. A rich message is
    // content whatever its first line looks like, so it is never read as a command or a payload.
    if msg.urgent || msg.rich || msg.channel != "telegram" {
        return None;
    }
    if let Some(action) = decode_action(&msg.content) {
        return Some(ControlInput::Action(action));
    }
    parse_bot_command(&msg.content).map(ControlInput::Command)
}

/// True for input the burst collector must never hold: anything [`control_input`] recognizes, or a
/// button press — a superset of [`control_input`].
#[must_use]
pub fn is_control_message(msg: &ChannelMessage) -> bool {
    msg.origin
        .as_ref()
        .is_some_and(|origin| origin.interaction.is_some())
        || control_input(msg).is_some()
}

/// Handle a bot command on Telegram, already classified and parsed by [`control_input`].
pub async fn handle_bot_command(
    msg: &ChannelMessage,
    cmd: BotCommand,
    services: &crate::channels::ChannelServices,
) {
    match cmd {
        BotCommand::Start => handle_start_command(msg).await,
        BotCommand::Clear => handle_clear_session(msg).await,
        // Media model selection is available to every user (models are stored per-user, and every
        // user has the Assistant role).
        BotCommand::ImageModels | BotCommand::VideoModels => {
            handle_models_command(msg, cmd == BotCommand::ImageModels, services).await;
        }
        // `/agents` replies that there is nothing to switch (the Assistant is every account's only
        // role).
        BotCommand::Agents => handle_agents_command(msg).await,
        // Has its own dispatch path because it is workspace-independent and owns its own admin
        // gate and availability pre-check.
        BotCommand::Update => crate::self_update::handle_update_command(msg).await,
        // Denial for guests. `/board` and `/archive` span every workspace and must not depend on
        // an active one.
        BotCommand::Board | BotCommand::Archive => {
            if crate::users::is_admin(&msg.user_name).await {
                if cmd == BotCommand::Board {
                    handle_board_listing(msg).await;
                } else {
                    handle_archive_command(msg).await;
                }
            } else {
                send_telegram_reply(msg, crate::self_update::ADMIN_ONLY_CMD_MSG.to_string()).await;
            }
        }
    }
}

/// Plain-text reply on the message's own channel — no router broadcast/persist, for command
/// responses rather than agent replies.
async fn send_telegram_reply(msg: &ChannelMessage, content: String) {
    let _ = crate::channels::reply_to(msg, content).await;
}

/// Handle `/agents` — reply that there is nothing to switch: the Assistant is every account's only
/// role.
async fn handle_agents_command(msg: &ChannelMessage) {
    send_telegram_reply(
        msg,
        "You have only the Assistant role — there is nothing to switch.".to_string(),
    )
    .await;
}

/// Handle `/start` command for Telegram — sends a per-user welcome message listing the commands
/// available to the current admin state (no inline keyboard).
async fn handle_start_command(msg: &ChannelMessage) {
    let mut lines = vec![
        "\u{1F916} Welcome to MahBot!\n\nAvailable commands:".to_string(),
        "/start — Show this message".to_string(),
    ];
    for (cmd, desc) in super::user_command_entries(&msg.user_name).await {
        lines.push(format!("/{cmd} — {desc}"));
    }
    send_telegram_reply(msg, lines.join("\n")).await;
}

/// Handle the `/clear` command — deletes the current session and confirms via the canonical
/// delivery path.
async fn handle_clear_session(msg: &ChannelMessage) {
    // The session the user actually talks to: the same (role, workspace) resolution as routing —
    // DB-selected workspace, the single Assistant role, Assistant pinning.
    let (effective_role, ws) = crate::users::resolve_session_target(&msg.user_name).await;
    let reply = match clear_session(&msg.user_name, effective_role.as_str(), &ws.name).await {
        Ok(reply) => reply,
        Err(e) => {
            warn!(user = %msg.user_name, error = %e, "/clear failed — session kept");
            format!("Failed to clear the session: {e:#}")
        }
    };
    deliver_clear_reply(&reply, msg, &ws, effective_role).await;
}

/// Deliver via the router's raw `reply_target` path (broadcast + persist + transport). The
/// caller passes the already effective role (Assistant pinning applied) so the bubble matches
/// agent responses.
async fn deliver_clear_reply(
    reply: &str,
    msg: &ChannelMessage,
    ws: &Workspace,
    effective_role: Role,
) {
    message_router::deliver_unregistered_user_response(
        reply,
        &message_router::AgentJob {
            content: reply.to_string(),
            workspace_name: ws.name.clone(),
            user_name: msg.user_name.clone(),
            channel: msg.channel.clone(),
            kind: message_router::MessageKind::UserMessage,
            role: effective_role,
            reply_target: Some(msg.reply_target.clone()),
            pending_job_id: None,
            pause_notice_id: None,
            originating_workspace: None,
            custom_role: None,
            reply_to_custom: None,
            urgent: false,
            extract: None,
        },
        &effective_role,
        &[],
    )
    .await;
}

/// Show the image or video model selection keyboard.
async fn handle_models_command(
    msg: &ChannelMessage,
    is_image: bool,
    services: &crate::channels::ChannelServices,
) {
    let keyboard = super::build_models_keyboard(services, is_image, &msg.user_name).await;
    let content = if is_image {
        "Select an image model:"
    } else {
        "Select a video model:"
    };
    if let Err(e) = crate::channels::send_message(
        &msg.channel,
        &crate::channels::SendMessage::new(content, &msg.reply_target).keyboard(keyboard),
    )
    .await
    {
        warn!(error = %e, "Failed to send the model picker");
    }
}

/// List every workspace's non-archived tickets in the GUI board column's order, formatted by
/// [`board_listing_text`](super::board_listing_text). The listing spans every workspace and never
/// the account's selected one; a long one goes out across several messages through the channel's
/// own chunking.
async fn handle_board_listing(msg: &ChannelMessage) {
    let tickets = match crate::pipeline::board::store()
        .list_all_tickets(None, None)
        .await
    {
        Ok(t) => t,
        Err(e) => {
            send_telegram_reply(msg, format!("Failed to load the board: {e}")).await;
            return;
        }
    };
    let ordered = crate::pipeline::board::BoardStore::board_display_order(&tickets);
    send_telegram_reply(msg, super::board_listing_text(&ordered)).await;
}

/// Archive every done and cancelled ticket in the installation, from every workspace.
/// Workspace-independent like `/board`: the admin's active workspace is neither read nor required.
async fn handle_archive_command(msg: &ChannelMessage) {
    // `/archive foo` used to be read as a workspace-scoped archive with a stray argument. The
    // command has no target at all, so the refusal says so.
    let mut words = msg.content.split_whitespace();
    let cmd_word = words.next().unwrap_or_default();
    if words.next().is_some() {
        send_telegram_reply(
            msg,
            format!(
                "`{cmd_word}` takes no other text. \
                 It has no target — it archives done and cancelled tickets across all workspaces."
            ),
        )
        .await;
        return;
    }
    match crate::pipeline::board::store()
        .archive_all_done_and_cancelled()
        .await
    {
        Ok(n) => {
            send_telegram_reply(
                msg,
                format!(
                    "Archived {n} ticket{} across all workspaces.",
                    if n == 1 { "" } else { "s" }
                ),
            )
            .await;
        }
        Err(e) => send_telegram_reply(msg, format!("Failed to archive tickets: {e}")).await,
    }
}

/// Handle an action callback (`__act__` prefix).
///
/// Actions are processed inline without involving the Manager agent queue.
pub async fn handle_action_callback(
    msg: ChannelMessage,
    decoded: (String, String),
    services: crate::channels::ChannelServices,
) {
    let (action, payload) = decoded;

    match action.as_str() {
        "set_image_model" => {
            handle_set_model_action(&msg, &payload, "Image generation", true, &services).await;
        }
        "set_video_model" => {
            handle_set_model_action(&msg, &payload, "Video", false, &services).await;
        }
        _ => {
            // Dismisses the loading spinner and surfaces a toast for unknown actions, so a stale
            // inline keyboard (e.g. a removed role-picker button) never fails silently.
            answer_telegram_callback(
                &msg,
                Some("This action is no longer available.".to_string()),
            )
            .await;
            warn!(action = %action, "Unknown __act__ action — ignoring");
        }
    }
}

/// Serializes the per-user model-picker callbacks so rapid taps apply in tap order and each
/// picker's in-place ✓ refresh lands on the row that won. Held across the HTTP that follows a tap
/// (the model write and the markup refresh) — the accepted tradeoff for deterministic ordering,
/// since human-paced taps and the client timeout cap any stall. The tap's acknowledgement and
/// posting a picker are not under it: neither is part of the order.
static PICKER_WRITE_LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();

/// Validates the payload (image models against the catalog, fail-open), writes the user's
/// `image_gen_model`/`video_model` column, refreshes the pressed picker's ✓ in place, and
/// acknowledges with a toast.
async fn handle_set_model_action(
    msg: &ChannelMessage,
    payload: &str,
    display_name: &str,
    validate_image: bool,
    services: &crate::channels::ChannelServices,
) {
    // Serialized with every other picker tap (see `PICKER_WRITE_LOCK`).
    let toast = {
        let _guard = PICKER_WRITE_LOCK
            .get_or_init(|| tokio::sync::Mutex::new(()))
            .lock()
            .await;
        match set_user_model(&msg.user_name, payload, display_name, validate_image).await {
            Ok(toast) => {
                refresh_pressed_models_keyboard(msg, validate_image, services).await;
                Some(toast)
            }
            Err(toast) => Some(toast),
        }
    };
    answer_telegram_callback(msg, toast).await;
}

/// Rebuild the keyboard and replace the one the callback's own message carries. Every failure (no
/// addressable source message, a deleted message, an identical keyboard, a transport error) is
/// cosmetic — the pick is applied — so it is logged at debug and skipped.
async fn refresh_pressed_models_keyboard(
    msg: &ChannelMessage,
    is_image: bool,
    services: &crate::channels::ChannelServices,
) {
    let Some(origin) = msg.origin.as_ref() else {
        return;
    };
    if origin.message.is_none() {
        return;
    }
    let keyboard = super::build_models_keyboard(services, is_image, &msg.user_name).await;
    let Some(channel) = crate::channels::channel_registry().get_or_last(&msg.channel) else {
        return;
    };
    if !channel.capabilities().edit {
        return;
    }
    let message = SendMessage::new(String::new(), msg.reply_target.clone()).keyboard(keyboard);
    if let Err(e) = channel.edit(origin, &message).await {
        debug!(?e, "model picker keyboard refresh skipped");
    }
}

/// Validation order: payload presence, image-model catalog check (fail-open when the catalog is
/// unavailable, matching the generation tool), then user existence (a stale keyboard tapped by an
/// unknown sender must not mint a bare users row), then the direct column write (no config warmup).
async fn set_user_model(
    user_name: &str,
    payload: &str,
    display_name: &str,
    validate_image: bool,
) -> Result<String, String> {
    if payload.is_empty() {
        warn!(display_name, "{display_name} action with empty payload");
        return Err("No model specified.".to_string());
    }
    if validate_image
        && let Err(e) = crate::tools::media_catalog::image::validate_image_model(payload).await
    {
        return Err(format!("Invalid image model: {e}"));
    }
    let store = crate::users::store();
    if !store.user_exists(user_name).await.unwrap_or(false) {
        return Err("User is not registered.".to_string());
    }
    let result = if validate_image {
        store.set_image_gen_model(user_name, payload).await
    } else {
        store.set_video_model(user_name, payload).await
    };
    match result {
        Ok(()) => Ok(format!("{display_name} model set to: {payload}")),
        Err(e) => {
            tracing::error!(user_name, error = %e, "Failed to save per-user model");
            Err(format!("Failed to save model: {e}"))
        }
    }
}

/// Answer the interaction the message carries, dismissing whatever the channel shows until then.
/// Every failure is cosmetic — a spinner the client dismisses on its own — so it is logged at debug
/// and skipped; a message that carries no interaction is a no-op.
async fn answer_telegram_callback(msg: &ChannelMessage, toast: Option<String>) {
    let Some(origin) = msg.origin.as_ref() else {
        return;
    };
    if origin.interaction.is_none() {
        return;
    }
    let Some(channel) = crate::channels::channel_registry().get_or_last(&msg.channel) else {
        return;
    };
    if !channel.capabilities().interactions {
        return;
    }
    if let Err(e) = channel.answer(origin, toast).await {
        debug!(?e, "callback answer skipped");
    }
}
