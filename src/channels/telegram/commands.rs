//! The Telegram control plane: the bot commands, action callbacks and model pickers the bot answers
//! to inline instead of through an agent turn. Nothing here speaks the Bot API: replies go out
//! through the product's delivery service. [`control_input`] reads Telegram's own spellings.

use crate::channels::contract::{ChannelMessage, ChannelServices, GenerationKind, SendMessage};
use std::sync::OnceLock;
use tracing::{debug, warn};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BotCommand {
    /// `/start` — the welcome message.
    Start,
    /// `/clear` — reset the current session.
    Clear,
    /// `/image_models` — the image model keyboard.
    ImageModels,
    /// `/video_models` — the video model keyboard.
    VideoModels,
    /// `/board` — every workspace's tickets (admin).
    Board,
    /// `/archive` — done & cancelled tickets (admin).
    Archive,
    /// `/update` — self-update and restart (admin, when one is available).
    Update,
    /// `/agents` — nothing to switch; a graceful reply.
    Agents,
}

/// Parse a bot command, case-insensitively; `None` for anything else.
#[must_use]
pub(crate) fn parse_bot_command(content: &str) -> Option<BotCommand> {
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

/// Decode `__act__<action>|<payload>`; no `|` means an empty payload.
#[must_use]
fn decode_action(content: &str) -> Option<(String, String)> {
    let rest = content.strip_prefix(ACTION_PREFIX)?;
    match rest.split_once('|') {
        Some((action, payload)) => Some((action.to_string(), payload.to_string())),
        None => Some((rest.to_string(), String::new())),
    }
}

/// The control-plane input a message carries.
#[derive(Debug)]
pub(crate) enum ControlInput {
    Action((String, String)),
    Command(BotCommand),
}

/// Which control-plane input a message carries.
#[must_use]
pub(crate) fn control_input(msg: &ChannelMessage) -> Option<ControlInput> {
    // The urgent mark was consumed from `!/clear`, which arrives as `/clear`; a rich message is
    // never a command.
    if msg.urgent || msg.rich {
        return None;
    }
    if let Some(action) = decode_action(&msg.content) {
        return Some(ControlInput::Action(action));
    }
    parse_bot_command(&msg.content).map(ControlInput::Command)
}

/// True for input the burst collector must never hold.
#[must_use]
pub(crate) fn is_control_message(msg: &ChannelMessage) -> bool {
    msg.origin
        .as_ref()
        .is_some_and(|origin| origin.interaction.is_some())
        || control_input(msg).is_some()
}

/// Handle a bot command already parsed by [`control_input`].
pub(crate) async fn handle_bot_command(
    msg: &ChannelMessage,
    cmd: BotCommand,
    services: &ChannelServices,
) {
    match cmd {
        BotCommand::Start => handle_start_command(msg, services).await,
        BotCommand::Clear => services.operations.clear_session(msg).await,
        BotCommand::ImageModels | BotCommand::VideoModels => {
            let kind = if cmd == BotCommand::ImageModels {
                GenerationKind::Image
            } else {
                GenerationKind::Video
            };
            // A guest without the tool is refused the command, not merely left out of the menu.
            if let Some(refusal) = services
                .operations
                .media_model_refusal(&msg.user_name, kind)
                .await
            {
                reply(services, msg, refusal).await;
                return;
            }
            handle_models_command(msg, kind, services).await;
        }
        // `/agents` replies that there is nothing to switch.
        BotCommand::Agents => {
            reply(
                services,
                msg,
                "You have only the Assistant role — there is nothing to switch.".to_string(),
            )
            .await;
        }
        // The update flow is the product's; the channel only reports the request.
        BotCommand::Update => services.operations.request_update(msg).await,
        // `/board` and `/archive` span every workspace; their wording and admin gate are the
        // product's.
        BotCommand::Board => {
            let listing = services.operations.board_listing(&msg.user_name).await;
            reply(services, msg, listing).await;
        }
        BotCommand::Archive => {
            // The command has no target, so the refusal is worded in the spelling typed.
            let mut words = msg.content.split_whitespace();
            let command = words.next().unwrap_or_default();
            let stray = words.next().is_some();
            let answer = services
                .operations
                .archive(&msg.user_name, command, stray)
                .await;
            reply(services, msg, answer).await;
        }
    }
}

/// Plain-text reply on the message's own channel, without router broadcast/persist.
async fn reply(services: &ChannelServices, msg: &ChannelMessage, content: String) {
    let _ = services.outbound.reply(msg, &content).await;
}

/// Handle `/start`: a per-user welcome listing this account's commands.
async fn handle_start_command(msg: &ChannelMessage, services: &ChannelServices) {
    let mut lines = vec![
        "\u{1F916} Welcome to MahBot!\n\nAvailable commands:".to_string(),
        "/start — Show this message".to_string(),
    ];
    for (cmd, desc) in super::user_command_entries(services, &msg.user_name).await {
        lines.push(format!("/{cmd} — {desc}"));
    }
    reply(services, msg, lines.join("\n")).await;
}

/// Show the image or video model keyboard.
async fn handle_models_command(
    msg: &ChannelMessage,
    kind: GenerationKind,
    services: &ChannelServices,
) {
    let keyboard = super::build_models_keyboard(services, kind, &msg.user_name).await;
    let content = match kind {
        GenerationKind::Image => "Select an image model:",
        GenerationKind::Video => "Select a video model:",
    };
    if let Err(e) = services
        .outbound
        .send(
            &msg.channel,
            &SendMessage::new(content, &msg.reply_target).keyboard(keyboard),
        )
        .await
    {
        warn!(error = %e, "Failed to send the model picker");
    }
}

/// Handle an action callback (`__act__` prefix) inline.
pub(crate) async fn handle_action_callback(
    msg: ChannelMessage,
    decoded: (String, String),
    services: ChannelServices,
) {
    let (action, payload) = decoded;

    match action.as_str() {
        "set_image_model" => {
            handle_set_model_action(&msg, &payload, GenerationKind::Image, &services).await;
        }
        "set_video_model" => {
            handle_set_model_action(&msg, &payload, GenerationKind::Video, &services).await;
        }
        _ => {
            // Dismisses the spinner and toasts for unknown actions, so a stale keyboard never fails
            // silently.
            answer_telegram_callback(
                &msg,
                Some("This action is no longer available.".to_string()),
                &services,
            )
            .await;
            warn!(action = %action, "Unknown __act__ action — ignoring");
        }
    }
}

/// Serializes the model-picker taps so rapid ones apply in tap order and each picker's ✓ refresh
/// lands on the row that won; held across the HTTP that follows a tap.
static PICKER_WRITE_LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();

/// Write the choice through the product, refresh the ✓, and acknowledge with a toast.
async fn handle_set_model_action(
    msg: &ChannelMessage,
    payload: &str,
    kind: GenerationKind,
    services: &ChannelServices,
) {
    // Serialized with every other picker tap.
    let toast = {
        let _guard = PICKER_WRITE_LOCK
            .get_or_init(|| tokio::sync::Mutex::new(()))
            .lock()
            .await;
        match services
            .operations
            .set_media_model(&msg.user_name, kind, payload)
            .await
        {
            Ok(toast) => {
                refresh_pressed_models_keyboard(msg, kind, services).await;
                Some(toast)
            }
            Err(toast) => Some(toast),
        }
    };
    answer_telegram_callback(msg, toast, services).await;
}

/// Rebuild the keyboard and replace the one the callback's message carries; every failure is
/// cosmetic.
async fn refresh_pressed_models_keyboard(
    msg: &ChannelMessage,
    kind: GenerationKind,
    services: &ChannelServices,
) {
    let Some(origin) = msg.origin.as_ref() else {
        return;
    };
    if origin.message.is_none() {
        return;
    }
    if !services.outbound.can_edit(&msg.channel) {
        return;
    }
    let keyboard = super::build_models_keyboard(services, kind, &msg.user_name).await;
    let message = SendMessage::new(String::new(), msg.reply_target.clone()).keyboard(keyboard);
    if let Err(e) = services.outbound.edit(&msg.channel, origin, &message).await {
        debug!(?e, "model picker keyboard refresh skipped");
    }
}

/// Answer the interaction the message carries; every failure is cosmetic.
async fn answer_telegram_callback(
    msg: &ChannelMessage,
    toast: Option<String>,
    services: &ChannelServices,
) {
    let Some(origin) = msg.origin.as_ref() else {
        return;
    };
    if origin.interaction.is_none() {
        return;
    }
    if !services.outbound.can_answer(&msg.channel) {
        return;
    }
    if let Err(e) = services.outbound.answer(&msg.channel, origin, toast).await {
        debug!(?e, "callback answer skipped");
    }
}
