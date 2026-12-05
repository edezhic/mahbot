//! The Telegram control plane: the bot commands, the action callbacks and the model pickers the bot
//! answers to, handled inline instead of through an agent turn.
//!
//! Not the transport ([`super`]) and not the burst collector ([`super::group`]): nothing here speaks
//! the Bot API. Every reply goes out through the product's delivery service
//! ([`crate::channels::contract::Outbound`]) or the [`crate::channels::contract::Channel`]
//! operations `edit`/`answer`, so no handler knows which transport it is answering on and none
//! needs a downcast to reach one. What a command means — the board, the archive, a session, an
//! update, a model choice — is the product's ([`crate::channels::contract::Operations`],
//! [`crate::channels::contract::Accounts`]); this module only knows Telegram's own command
//! spellings, and [`control_input`] is the classifier that reads them.

use crate::channels::contract::{ChannelMessage, ChannelServices, GenerationKind, SendMessage};
use std::sync::OnceLock;
use tracing::{debug, warn};

/// A Telegram bot text command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BotCommand {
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
pub(crate) enum ControlInput {
    Action((String, String)),
    Command(BotCommand),
}

/// Which control-plane input a message carries. Both conventions are Telegram's own — a bot command
/// and a `__act__` button payload. A message that opened with the urgent mark, or a rich message, is
/// never one.
#[must_use]
pub(crate) fn control_input(msg: &ChannelMessage) -> Option<ControlInput> {
    // The mark was consumed from `!/clear`, which arrives here as `/clear`. A rich message is
    // content whatever its first line looks like, so it is never read as a command or a payload.
    if msg.urgent || msg.rich {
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
pub(crate) fn is_control_message(msg: &ChannelMessage) -> bool {
    msg.origin
        .as_ref()
        .is_some_and(|origin| origin.interaction.is_some())
        || control_input(msg).is_some()
}

/// Handle a bot command on Telegram, already classified and parsed by [`control_input`].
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
            // A picker follows the grant the agent's catalogue reads: a guest without the tool is
            // refused the command, not merely left out of the menu (a menu is a suggestion). The
            // product words the refusal.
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
        // `/agents` replies that there is nothing to switch (the Assistant is every account's only
        // role).
        BotCommand::Agents => {
            reply(
                services,
                msg,
                "You have only the Assistant role — there is nothing to switch.".to_string(),
            )
            .await;
        }
        // The update flow is the product's: the channel only reports that the admin asked for one.
        BotCommand::Update => services.operations.request_update(msg).await,
        // `/board` and `/archive` span every workspace; their wording and their admin gate are the
        // product's, and the channel only sends what it is handed.
        BotCommand::Board => {
            let listing = services.operations.board_listing(&msg.user_name).await;
            reply(services, msg, listing).await;
        }
        BotCommand::Archive => {
            // `/archive foo` used to be read as a workspace-scoped archive with a stray argument;
            // the command has no target at all, so the product words the refusal in the spelling it
            // was typed. The typed word only matters when there is stray text to refuse.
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

/// Plain-text reply on the message's own channel — no router broadcast/persist, for command
/// responses rather than agent replies.
async fn reply(services: &ChannelServices, msg: &ChannelMessage, content: String) {
    let _ = services.outbound.reply(msg, &content).await;
}

/// Handle `/start` command for Telegram — sends a per-user welcome message listing the commands
/// the product offers this account (no inline keyboard).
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

/// Show the image or video model selection keyboard.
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

/// Handle an action callback (`__act__` prefix).
///
/// Actions are processed inline without involving the Manager agent queue.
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
            // Dismisses the loading spinner and surfaces a toast for unknown actions, so a stale
            // inline keyboard (e.g. a removed role-picker button) never fails silently.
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

/// Serializes the per-user model-picker callbacks so rapid taps apply in tap order and each
/// picker's in-place ✓ refresh lands on the row that won. Held across the HTTP that follows a tap
/// (the model write and the markup refresh) — the accepted tradeoff for deterministic ordering,
/// since human-paced taps and the client timeout cap any stall. The tap's acknowledgement and
/// posting a picker are not under it: neither is part of the order.
static PICKER_WRITE_LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();

/// Writes the person's choice through the product (which validates it and words the answer),
/// refreshes the pressed picker's ✓ in place, and acknowledges with a toast.
async fn handle_set_model_action(
    msg: &ChannelMessage,
    payload: &str,
    kind: GenerationKind,
    services: &ChannelServices,
) {
    // Serialized with every other picker tap (see `PICKER_WRITE_LOCK`).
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

/// Rebuild the keyboard and replace the one the callback's own message carries. Every failure (no
/// addressable source message, a deleted message, an identical keyboard, a transport error) is
/// cosmetic — the pick is applied — so it is logged at debug and skipped.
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

/// Answer the interaction the message carries, dismissing whatever the channel shows until then.
/// Every failure is cosmetic — a spinner the client dismisses on its own — so it is logged at debug
/// and skipped; a message that carries no interaction is a no-op.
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
