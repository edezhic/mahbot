//! The Telegram control plane: the bot commands the bot answers to inline instead of through an
//! agent turn. Each command calls a surface operation and formats its reply for Telegram; nothing
//! here speaks the Bot API (replies go out through the product's delivery service) and `/start`
//! stays Telegram-only. [`control_input`] reads Telegram's own spellings.

use std::collections::HashSet;
use std::fmt::Write as _;

use chrono::{DateTime, Utc};

use crate::channels::contract::{ChannelMessage, ChannelServices};
use crate::pipeline::board::TicketPhase;
use crate::surface::{
    ActiveAgent, BoardListingEntry, Identity, SurfaceOp, SurfaceRequest, SurfaceResponse,
    UpdateOrigin, UpdateOutcome,
};

/// How many entries `/errors` replies with.
const ERRORS_REPLY_LIMIT: usize = 3;

/// The `/agents` label for an agent with no tool activity.
const TELEGRAM_NO_TOOL: &str = "clanking";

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
        BotCommand::Clear => handle_clear(msg, services).await,
        // `/agents` answers with a readable listing scoped to the caller's account, sent literally
        // so paths and names stay as they are instead of being read as markdown.
        BotCommand::Agents => handle_agents(msg, services).await,
        BotCommand::Update => handle_update(msg, services).await,
        BotCommand::Board => handle_board(msg, services).await,
        BotCommand::Archive => handle_archive(msg, services).await,
        // Log content is verbatim: a notice stays literal text, the entries go out as code blocks.
        BotCommand::Errors => handle_errors(msg, services).await,
    }
}

/// Call one surface operation as the sender's account.
async fn surface(op: SurfaceOp, account: &str) -> Result<SurfaceResponse, String> {
    crate::surface::head::handle(SurfaceRequest {
        identity: Identity::for_account(account),
        op,
    })
    .await
}

async fn handle_clear(msg: &ChannelMessage, services: &ChannelServices) {
    match surface(SurfaceOp::ChatClear, &msg.user_name).await {
        Ok(_) => {
            reply(
                services,
                msg,
                "Session cleared — the conversation stays open and the next message starts a new \
                 session."
                    .to_string(),
            )
            .await;
        }
        Err(e) => {
            tracing::warn!(user = %msg.user_name, error = %e, "/clear failed — session kept");
            reply(services, msg, format!("Failed to clear the session: {e}")).await;
        }
    }
}

async fn handle_agents(msg: &ChannelMessage, services: &ChannelServices) {
    match surface(SurfaceOp::ActiveAgents, &msg.user_name).await {
        Ok(SurfaceResponse::ActiveAgents { agents }) => {
            let managed_workspaces: HashSet<String> = match crate::users::managed_workspaces().await
            {
                Ok(workspaces) => workspaces
                    .into_iter()
                    .map(|workspace| workspace.name)
                    .collect(),
                Err(error) => {
                    tracing::warn!(error = %error, "Failed to load managed workspaces for /agents");
                    HashSet::new()
                }
            };
            let listing = render_telegram_listing(&agents, Utc::now(), &managed_workspaces);
            let _ = services.outbound.reply_literal(msg, &listing).await;
        }
        Ok(_) => {}
        Err(e) => {
            let _ = services
                .outbound
                .reply_literal(msg, &format!("Failed to load the active agents: {e}"))
                .await;
        }
    }
}

async fn handle_update(msg: &ChannelMessage, services: &ChannelServices) {
    let origin = Some(UpdateOrigin {
        channel: msg.channel.clone(),
        reply_target: msg.reply_target.clone(),
    });
    match surface(SurfaceOp::UpdateRequest { origin }, &msg.user_name).await {
        Ok(SurfaceResponse::UpdateRequest(outcome)) => match outcome {
            UpdateOutcome::Requested => {
                reply(
                    services,
                    msg,
                    crate::self_update::UPDATE_TRIGGERED_MSG.to_string(),
                )
                .await;
            }
            UpdateOutcome::InProgress => {
                reply(
                    services,
                    msg,
                    crate::self_update::UPDATE_IN_PROGRESS_MSG.to_string(),
                )
                .await;
            }
            UpdateOutcome::Unavailable => {
                reply(
                    services,
                    msg,
                    crate::self_update::UPDATE_UNAVAILABLE_MSG.to_string(),
                )
                .await;
            }
            UpdateOutcome::CargoMissing { reason } => {
                reply(services, msg, format!("Cannot start the update: {reason}")).await;
            }
        },
        Ok(SurfaceResponse::NotAdmin) => reply_not_admin(services, msg).await,
        Ok(_) => {}
        Err(e) => {
            reply(services, msg, format!("Failed to request the update: {e}")).await;
        }
    }
}

async fn handle_board(msg: &ChannelMessage, services: &ChannelServices) {
    match surface(SurfaceOp::BoardListing, &msg.user_name).await {
        Ok(SurfaceResponse::BoardListing { entries }) => {
            reply(services, msg, board_listing_text(&entries)).await;
        }
        Ok(SurfaceResponse::NotAdmin) => reply_not_admin(services, msg).await,
        Ok(_) => {}
        Err(e) => reply(services, msg, format!("Failed to load the board: {e}")).await,
    }
}

async fn handle_archive(msg: &ChannelMessage, services: &ChannelServices) {
    // The command has no target, so the refusal is worded in the spelling typed. Admin gating
    // matches the surface's and comes first: an admin's extra text is refused before archiving.
    let mut words = msg.content.split_whitespace();
    let command = words.next().unwrap_or_default();
    if words.next().is_some() {
        if crate::users::is_admin(&msg.user_name).await {
            reply(services, msg, archive_stray_refusal(command)).await;
        } else {
            reply_not_admin(services, msg).await;
        }
        return;
    }
    match surface(
        SurfaceOp::TicketArchiveAllCompleted { workspace: None },
        &msg.user_name,
    )
    .await
    {
        Ok(SurfaceResponse::TicketArchiveAllCompleted { count }) => {
            reply(services, msg, archive_reply(count)).await;
        }
        Ok(SurfaceResponse::NotAdmin) => reply_not_admin(services, msg).await,
        Ok(_) => {}
        Err(e) => reply(services, msg, format!("Failed to archive tickets: {e}")).await,
    }
}

async fn handle_errors(msg: &ChannelMessage, services: &ChannelServices) {
    match surface(
        SurfaceOp::LogErrors {
            limit: ERRORS_REPLY_LIMIT,
        },
        &msg.user_name,
    )
    .await
    {
        Ok(SurfaceResponse::LogErrors { entries }) if entries.is_empty() => {
            let _ = services
                .outbound
                .reply_literal(msg, "No errors or warnings.")
                .await;
        }
        Ok(SurfaceResponse::LogErrors { entries }) => {
            let blocks: Vec<String> = entries
                .iter()
                .map(crate::logs::LogEntry::format_full)
                .collect();
            let _ = services.outbound.reply_code_blocks(msg, &blocks).await;
        }
        Ok(SurfaceResponse::NotAdmin) => reply_not_admin(services, msg).await,
        Ok(_) => {}
        Err(e) => {
            let _ = services
                .outbound
                .reply_literal(msg, &format!("Failed to load the errors: {e}"))
                .await;
        }
    }
}

/// The admin-only refusal, sent literally on the message's own channel.
async fn reply_not_admin(services: &ChannelServices, msg: &ChannelMessage) {
    let _ = services
        .outbound
        .reply_literal(msg, crate::self_update::ADMIN_ONLY_CMD_MSG)
        .await;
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

/// The phase glyph on one `/board` line. Keyed by the phase with no fallback arm, so a new phase is
/// a compile error.
fn phase_emoji(phase: TicketPhase) -> &'static str {
    match phase {
        TicketPhase::Backlog => "📥",
        TicketPhase::Analysis => "🔍",
        TicketPhase::Planning => "🧭",
        TicketPhase::Queued => "⏳",
        TicketPhase::InDevelopment => "🔨",
        TicketPhase::InSanitation => "🧹",
        TicketPhase::Verification => "🎯",
        TicketPhase::Done => "✅",
        TicketPhase::Cancelled => "🚫",
        TicketPhase::Failed => "❌",
    }
}

/// The complete `/board` reply: an all-workspaces header, then one line per ticket. No `•`/`*`
/// bullet — a leading `*` would pair with one in a title and swallow the id into italics.
fn board_listing_text(entries: &[BoardListingEntry]) -> String {
    if entries.is_empty() {
        return "All workspaces — no tickets".to_string();
    }
    let listing = entries
        .iter()
        .map(|entry| {
            let mut line = format!(
                "{} `{}` {}",
                phase_emoji(entry.ticket.phase),
                entry.ticket.id,
                entry.ticket.title
            );
            if let Some(stat) = entry.diff_stat {
                let _ = write!(line, " (+{}/-{})", stat.added, stat.removed);
            }
            line
        })
        .collect::<Vec<_>>()
        .join("\n");
    let noun = if entries.len() == 1 {
        "ticket"
    } else {
        "tickets"
    };
    format!("All workspaces — {} {noun}\n{listing}", entries.len())
}

/// The refusal of `/archive` written with extra text: `command` is echoed as typed.
fn archive_stray_refusal(command: &str) -> String {
    format!(
        "`{command}` takes no other text. \
         It has no target — it archives done and cancelled tickets across all workspaces."
    )
}

/// The reply to `/archive`: how many tickets were archived.
fn archive_reply(count: u64) -> String {
    format!(
        "Archived {count} ticket{} across all workspaces.",
        if count == 1 { "" } else { "s" }
    )
}

/// The Telegram `/agents` role icon for a built-in role token. A custom role and an unknown token
/// show their own name instead; the exhaustive match makes a new built-in role a compile error.
fn telegram_role_icon(role: &str) -> Option<&'static str> {
    Some(match role.parse::<crate::Role>().ok()? {
        crate::Role::Assistant => "\u{1F916}",
        crate::Role::Manager => "\u{1F4CB}",
        crate::Role::Analyst => "\u{1F52C}",
        crate::Role::Engineer => "\u{1F6E0}\u{FE0F}",
        crate::Role::Worker => "\u{2699}\u{FE0F}",
        crate::Role::Qa => "\u{1F41E}",
        crate::Role::Reviewer => "\u{1F440}",
        crate::Role::Discovery => "\u{1F52D}",
        crate::Role::Maintainer => "\u{267B}\u{FE0F}",
        crate::Role::Sanitation => "\u{1F5D1}\u{FE0F}",
        crate::Role::Custom => return None,
    })
}

/// The Telegram listing's scope: a personal workspace shows its user, a managed workspace its
/// ticket (or its name without one), and anything else its workspace name; `?` when nothing is
/// known.
fn telegram_scope(entry: &ActiveAgent, managed_workspaces: &HashSet<String>) -> String {
    if let Some(user) =
        crate::users::personal_user_name(&entry.workspace).filter(|user| !user.is_empty())
    {
        return user.to_string();
    }
    if managed_workspaces.contains(&entry.workspace)
        && let Some(ticket) = entry.ticket.as_deref().filter(|ticket| !ticket.is_empty())
    {
        return ticket.to_string();
    }
    if !entry.workspace.is_empty() {
        return entry.workspace.clone();
    }
    "?".to_string()
}

/// The Telegram `/agents` reply: role icon, branch, scope, run elapsed time, current tool/activity
/// label and, while a round is in progress, its elapsed time.
fn render_telegram_listing(
    entries: &[ActiveAgent],
    now: DateTime<Utc>,
    managed_workspaces: &HashSet<String>,
) -> String {
    if entries.is_empty() {
        return "No active agents.".to_string();
    }
    let mut lines = Vec::with_capacity(entries.len());
    for entry in entries {
        let mut line = match telegram_role_icon(&entry.role_token) {
            Some(icon) => icon.to_string(),
            None => entry.role.clone(),
        };
        if let Some(branch) = &entry.branch {
            let _ = write!(line, " {branch}");
        }
        let scope = telegram_scope(entry, managed_workspaces);
        let started = entry.started_at_or(now);
        let elapsed = crate::util::format_elapsed(now, started);
        let activity_label = entry
            .activity_label
            .as_deref()
            .map(str::trim)
            .filter(|label| !label.is_empty());
        let tool = activity_label
            .or_else(|| {
                entry
                    .running_tool
                    .as_deref()
                    .filter(|tool| !tool.is_empty())
            })
            .unwrap_or(TELEGRAM_NO_TOOL);
        let _ = write!(line, " for {scope} ({elapsed}) - {tool}");
        if activity_label.is_none()
            && let Some(round_started) = entry.round_started_at_utc()
        {
            let round_elapsed = crate::util::format_elapsed(now, round_started);
            let _ = write!(line, " ({round_elapsed})");
        }
        lines.push(line);
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(role: &str, now: DateTime<Utc>) -> ActiveAgent {
        ActiveAgent {
            agent_id: format!("conv-{role}"),
            conversation_id: format!("conv-{role}"),
            row_id: None,
            role: role.to_string(),
            role_token: role.to_string(),
            branch: None,
            workspace: String::new(),
            ticket: None,
            activity: "shell".to_string(),
            activity_label: None,
            running_tool: Some("shell".to_string()),
            round_started_at: Some((now - chrono::Duration::seconds(5)).to_rfc3339()),
            started_at: (now - chrono::Duration::seconds(5)).to_rfc3339(),
        }
    }

    #[test]
    fn telegram_listing_renders_role_icon_scope_duration_and_tool() {
        let now = DateTime::parse_from_rfc3339("2026-12-27T00:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let managed_workspaces: HashSet<String> = ["mahbot_peers", "mahbot_docs"]
            .into_iter()
            .map(str::to_string)
            .collect();
        let mut entries = Vec::new();

        let mut branch = entry("engineer", now);
        branch.branch = Some("my-branch".to_string());
        branch.workspace = "personal:admin".to_string();
        branch.started_at = (now - chrono::Duration::seconds(12)).to_rfc3339();
        branch.round_started_at = Some((now - chrono::Duration::seconds(3)).to_rfc3339());
        entries.push(branch);

        let mut ticket = entry("analyst", now);
        ticket.workspace = "mahbot_peers".to_string();
        ticket.ticket = Some("mahbot_peers-354".to_string());
        ticket.started_at = (now - chrono::Duration::seconds(12 * 60 + 18)).to_rfc3339();
        ticket.round_started_at = Some((now - chrono::Duration::seconds(65)).to_rfc3339());
        entries.push(ticket);

        let mut managed = entry("worker", now);
        managed.workspace = "mahbot_docs".to_string();
        managed.activity = "working".to_string();
        managed.running_tool = None;
        entries.push(managed);

        let mut custom = entry("myrole", now);
        custom.branch = Some("custom-branch".to_string());
        custom.workspace = "personal:admin".to_string();
        custom.activity = "compacting".to_string();
        custom.activity_label = Some("compacting".to_string());
        custom.running_tool = None;
        entries.push(custom);

        let mut empty = entry("assistant", now);
        empty.activity = "waiting for its ordered work".to_string();
        empty.activity_label = Some("waiting for its ordered work".to_string());
        empty.running_tool = None;
        entries.push(empty);

        let mut legacy = entry("legacy", now);
        legacy.workspace = "dir-scratch-abc".to_string();
        legacy.activity = String::new();
        legacy.running_tool = None;
        legacy.round_started_at = None;
        entries.push(legacy);

        let mut custom_path = entry("worker", now);
        custom_path.workspace = "/tmp/scratch".to_string();
        custom_path.round_started_at = Some(now.to_rfc3339());
        entries.push(custom_path);

        let listing = render_telegram_listing(&entries, now, &managed_workspaces);
        assert_eq!(
            listing,
            [
                "🛠️ my-branch for admin (12s) - shell (3s)",
                "🔬 for mahbot_peers-354 (12m 18s) - shell (1m 05s)",
                "⚙️ for mahbot_docs (5s) - clanking (5s)",
                "myrole custom-branch for admin (5s) - compacting",
                "🤖 for ? (5s) - waiting for its ordered work",
                "legacy for dir-scratch-abc (5s) - clanking",
                "⚙️ for /tmp/scratch (5s) - shell (0s)",
            ]
            .join("\n")
        );
        assert_eq!(
            render_telegram_listing(&[], now, &managed_workspaces),
            "No active agents."
        );
    }

    #[test]
    fn telegram_listing_omits_an_unreadable_round_start() {
        let now = DateTime::parse_from_rfc3339("2026-12-27T00:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let mut entry = entry("worker", now);
        entry.round_started_at = Some("not-a-timestamp".to_string());
        assert_eq!(
            render_telegram_listing(&[entry], now, &HashSet::new()),
            "⚙️ for ? (5s) - shell"
        );
    }

    #[test]
    fn telegram_listing_uses_the_role_token_for_the_icon() {
        let now = DateTime::parse_from_rfc3339("2026-12-27T00:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let managed_workspaces = HashSet::new();
        let mut builtin = entry("My Engineer", now);
        builtin.role_token = "engineer".to_string();
        assert!(
            render_telegram_listing(&[builtin], now, &managed_workspaces).starts_with("🛠️ for ? "),
            "the icon comes from the role token, not the display name"
        );
        let mut custom = entry("My Custom Role", now);
        custom.role_token = "custom".to_string();
        assert!(
            render_telegram_listing(&[custom], now, &managed_workspaces)
                .starts_with("My Custom Role for ? "),
            "a custom role shows its display name"
        );
    }

    #[test]
    fn board_listing_renders_header_lines_and_diff_stats() {
        let mut done = crate::util::test::TicketFixture::new("T-1", TicketPhase::Done)
            .title("Done")
            .build();
        done.commit_hash = Some("abc".to_string());
        done.lines_added = Some(5);
        done.lines_removed = Some(2);
        let entries = vec![
            BoardListingEntry {
                ticket: done,
                diff_stat: Some(crate::surface::types::DiffStat {
                    added: 5,
                    removed: 2,
                }),
            },
            BoardListingEntry {
                ticket: crate::util::test::TicketFixture::new("T-2", TicketPhase::Queued)
                    .title("Queued")
                    .build(),
                diff_stat: None,
            },
        ];
        let text = board_listing_text(&entries);
        assert!(text.starts_with("All workspaces — 2 tickets\n"), "{text}");
        assert!(text.contains("✅ `T-1`"), "{text}");
        assert!(text.contains("(+5/-2)"), "{text}");
        assert!(text.contains("⏳ `T-2`"), "{text}");
        assert_eq!(board_listing_text(&[]), "All workspaces — no tickets");
    }
}
