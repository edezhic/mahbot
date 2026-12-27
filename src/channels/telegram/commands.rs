//! The Telegram control plane: the bot commands the bot answers to inline instead of through an
//! agent turn. Nothing here speaks the Bot API: replies go out through the product's delivery
//! service. [`control_input`] reads Telegram's own spellings.

use crate::channels::contract::{ChannelMessage, ChannelServices, ErrorsListing};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BotCommand {
    /// `/start` — the welcome message.
    Start,
    /// `/clear` — reset the current session.
    Clear,
    /// `/board` — every workspace's tickets (admin).
    Board,
    /// `/archive` — done & cancelled tickets (admin).
    Archive,
    /// `/errors` — the latest log issues (admin, typed-only: never offered in the menu).
    Errors,
    /// `/update` — self-update and restart (admin, when one is available).
    Update,
    /// `/agents` — active agents, scoped to the caller's account.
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
        "/board" => Some(BotCommand::Board),
        "/archive" => Some(BotCommand::Archive),
        "/errors" => Some(BotCommand::Errors),
        "/update" => Some(BotCommand::Update),
        "/agents" => Some(BotCommand::Agents),
        _ => None,
    }
}

/// The control-plane input a message carries.
#[must_use]
pub(crate) fn control_input(msg: &ChannelMessage) -> Option<BotCommand> {
    // A rich message is never a command.
    if msg.rich {
        return None;
    }
    parse_bot_command(&msg.content)
}

/// True for input the burst collector must never hold.
#[must_use]
pub(crate) fn is_control_message(msg: &ChannelMessage) -> bool {
    control_input(msg).is_some()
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
        // `/agents` answers with a readable listing scoped to the caller's account, sent literally
        // so paths and names stay as they are instead of being read as markdown.
        BotCommand::Agents => {
            let listing = services.operations.agents_listing(&msg.user_name).await;
            let _ = services.outbound.reply_literal(msg, &listing).await;
        }
        // The update flow is the product's; the channel only reports the request.
        BotCommand::Update => services.operations.request_update(msg).await,
        // `/board`, `/archive` and `/errors` span every workspace; their wording and admin gate
        // are the product's.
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
        // Log content is verbatim: a notice stays literal text, the entries go out as code blocks.
        BotCommand::Errors => match services.operations.errors_listing(&msg.user_name).await {
            ErrorsListing::Notice(text) => {
                let _ = services.outbound.reply_literal(msg, &text).await;
            }
            ErrorsListing::Entries(blocks) => {
                let _ = services.outbound.reply_code_blocks(msg, &blocks).await;
            }
        },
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
