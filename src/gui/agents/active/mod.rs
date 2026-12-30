//! Active section of the Agents page — the live agent cards, one per registered agent.
//!
//! Read-only: it reads the in-memory registry and live transcript snapshots at render time, so it
//! reflects the unpersisted tail. The caller's polled active `messages` rows only supply a live
//! agent's conversation-derived role, title, ticket and stop key; re-renders otherwise follow
//! coalesced runtime events.
//!
//! Each trace group renders one line derived from its newest step ([`trace_line`]); a group with no
//! text holds the line already on the card ([`visible_lines`]). Groups project the shared session
//! ledger, scoped to the CURRENT user turn; parallel tool execution is a history-derived
//! over-approximation. The instrumentation is purely observational. Tool arguments are shown
//! EXACTLY as passed, secrets included: the view is transient.
//!
//! The section renders no store query of its own: the only extra inputs are the managed-workspace
//! map, for the "(external)" sort label, and the active rows its caller polls.

use std::collections::HashMap;
use std::collections::HashSet;

use crate::agent::registry::AgentHandle;
use crate::gui::dialog;
use crate::gui::session_view::{
    MAX_TOOL_TOOLTIP_WIDTH, SessionEntry, ToolBlockView, ToolCallEntry, build_ledger, tool_block,
};
use crate::gui::theme;
use crate::gui::widgets;
use crate::session::ledger::{current_turn_entries, is_user_turn_boundary};
use chrono::Utc;

use iced::widget::{Column, Row, button, container, mouse_area, text, tooltip};
use iced::{Alignment, Element, Length};

use iced_fonts::lucide;

use super::AgentsMessage;
use super::delete_menu;
use super::label;

use crate::Workspace;

mod trace_line;

const MAX_PREVIOUS_GROUPS: usize = 5;

/// Trace line size in the narrow left column: about half the full-width narration size.
const COMPACT_LINE_SIZE: f32 = theme::NARRATION_TEXT_SIZE / 2.0;

/// Maximum width of a metric tooltip body.
const MAX_METRIC_TOOLTIP_WIDTH: f32 = 360.0;

/// What a stop action stops: an active row id or a conversation id; never rendered as text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StopTarget {
    pub key: String,
}

/// One active (`queued`/`running`) `messages` row with its conversation's identity.
#[derive(Debug, Clone)]
pub(crate) struct ActiveRow {
    pub id: i64,
    pub parent: Option<i64>,
    pub addressee: String,
    pub text: String,
    pub workspace: String,
    pub kind: String,
    pub role: String,
    pub name: String,
    pub ticket: String,
    pub account: String,
    pub work: Option<serde_json::Value>,
}

/// Read every queued or running `messages` row, joined to its addressee conversation.
pub(crate) async fn active_rows() -> Result<Vec<ActiveRow>, String> {
    let conn = &crate::session::store().conn;
    conn.query_map_strict(
        "SELECT m.id, m.parent, m.addressee, m.text, \
                CASE WHEN m.workspace <> '' THEN m.workspace ELSE COALESCE(c.workspace, '') END, \
                COALESCE(c.kind, ''), COALESCE(c.role, ''), COALESCE(c.name, ''), \
                COALESCE(NULLIF(c.ticket, ''), (SELECT sc.ticket FROM messages p \
                    JOIN conversations sc ON sc.id = p.addressee WHERE p.id = m.parent), ''), \
                COALESCE(c.account, ''), m.work \
         FROM messages m LEFT JOIN conversations c ON c.id = m.addressee \
         WHERE m.status IN ('queued', 'running') ORDER BY m.id",
        (),
        |row| -> anyhow::Result<ActiveRow> {
            let work_raw: Option<String> = row.get(10)?;
            let work = work_raw
                .as_deref()
                .filter(|raw| !raw.is_empty())
                .map(|raw| {
                    serde_json::from_str::<serde_json::Value>(raw)
                        .map_err(|e| anyhow::anyhow!("messages.work is not valid JSON: {e}"))
                })
                .transpose()?;
            Ok(ActiveRow {
                id: row.get(0)?,
                parent: row.get(1)?,
                addressee: row.get(2)?,
                text: row.get(3)?,
                workspace: row.get(4)?,
                kind: row.get(5)?,
                role: row.get(6)?,
                name: row.get(7)?,
                ticket: row.get(8)?,
                account: row.get(9)?,
                work,
            })
        },
    )
    .await
    .map_err(|e| format!("{e:#}"))
}

/// Render the Active section: one card per live registered agent, or the "Nothing is currently
/// running." placeholder when `show_empty` allows it (the caller suppresses it while loading or
/// after a failed read). `workspaces` only labels sort order outside it.
pub(crate) fn section(
    workspaces: &HashMap<String, Workspace>,
    expanded: &HashSet<(String, u64)>,
    rows: &[ActiveRow],
    selected: Option<&str>,
    stored: &HashSet<String>,
    show_empty: bool,
    compact: bool,
) -> Element<'static, AgentsMessage> {
    let agents = crate::agent::registry::AGENT_REGISTRY.list();
    let mut cards = build_cards(&agents, rows);
    cards.sort_by_cached_key(|card| {
        (
            workspace_label_for(&card.handle.workspace_name, workspaces),
            card.title.clone(),
            card.handle.agent_id.clone(),
        )
    });

    if cards.is_empty() {
        if !show_empty {
            return Column::new().into();
        }
        // Shared empty-state pattern: large radar glyph + label, centered.
        return container(widgets::empty_state_placeholder(
            lucide::radar::<iced::Theme, iced::Renderer>(),
            "Nothing is currently running.",
            theme::TEXT_MUTED,
        ))
        .height(Length::Fixed(120.0))
        .into();
    }

    let mut content = Column::new().spacing(theme::SPACE_10);
    for card in &cards {
        let is_expanded =
            expanded.contains(&(card.handle.agent_id.clone(), card.handle.generation));
        let is_selected = selected == Some(card.handle.agent_id.as_str());
        content = content.push(render_agent_card(
            card,
            is_expanded,
            is_selected,
            stored,
            compact,
        ));
    }
    content.into()
}

#[derive(Debug, Clone)]
struct AgentCard {
    handle: AgentHandle,
    role: crate::Role,
    title: String,
    ticket: String,
    /// The heading already shows the ticket, so the metrics line omits it.
    heading_is_ticket: bool,
    stop_key: String,
}

/// Build one card per live agent, matched to the active row addressed to its conversation.
fn build_cards(agents: &[AgentHandle], rows: &[ActiveRow]) -> Vec<AgentCard> {
    agents
        .iter()
        .map(|handle| {
            let matched = rows
                .iter()
                .filter(|row| row.addressee == handle.agent_id)
                .min_by_key(|row| (row.parent.is_some(), row.id));
            let handle_role = || {
                handle
                    .role
                    .parse::<crate::Role>()
                    .unwrap_or(crate::Role::Engineer)
            };
            if let Some(row) = matched {
                let mut conv = label::ConversationRef::from_row(row);
                let ticket = if conv.ticket.is_empty() {
                    handle.work.ticket_id().unwrap_or("")
                } else {
                    conv.ticket
                };
                conv.ticket = ticket;
                let role = label::role(&conv).unwrap_or_else(handle_role);
                let heading = label::card_heading(&conv);
                AgentCard {
                    handle: handle.clone(),
                    role,
                    title: heading.title,
                    heading_is_ticket: heading.is_ticket,
                    ticket: ticket.to_string(),
                    stop_key: row.id.to_string(),
                }
            } else {
                let role = handle_role();
                AgentCard {
                    handle: handle.clone(),
                    role,
                    title: handle
                        .role_name
                        .clone()
                        .unwrap_or_else(|| role.display_label().to_string()),
                    heading_is_ticket: false,
                    ticket: handle.work.ticket_id().unwrap_or("").to_string(),
                    stop_key: handle.agent_id.clone(),
                }
            }
        })
        .collect()
}

/// Build the manual-stop confirmation dialog, mirroring the board's ticket-cancel pattern. The
/// target's key is never displayed.
pub(crate) fn stop_confirm_dialog(_target: &StopTarget) -> Element<'static, AgentsMessage> {
    let title = "Stop this work?";
    let body = [
        "Confirming will:",
        "• stop the work now — an in-flight tool or LLM call may finish, but no \
         further work happens;\n\
         • mark its message row stopped for good — it can never resume and its \
         result is dropped.",
    ];
    let keep = "Keep";
    let confirm = "Stop";
    widgets::modal_backdrop(
        dialog::confirm_dialog(
            dialog::dialog_title(title),
            dialog::dialog_body(body.iter().copied()),
            [
                dialog::DialogAction::secondary(keep, AgentsMessage::StopDismissed),
                dialog::DialogAction::danger(confirm, AgentsMessage::StopConfirmed),
            ],
        ),
        AgentsMessage::StopDismissed,
        0.5,
    )
}

/// Resolve a workspace's display label for section ordering.
fn workspace_label_for(
    name: &str,
    workspaces: &std::collections::HashMap<String, Workspace>,
) -> String {
    if name.is_empty() {
        "workspace".to_string()
    } else if workspaces.contains_key(name) {
        name.to_string()
    } else {
        format!("{name} (external)")
    }
}

/// Render one agent card: the role icon, title, disclosure control and (when full-width) Stop
/// button in the first row, then the metrics on their own row and the current turn's trace groups.
/// Each group renders one line; a newer group's line is never repeated, and the placeholder appears
/// only while the card has none. The current group plus up to [`MAX_PREVIOUS_GROUPS`] show when
/// expanded.
fn render_agent_card(
    card: &AgentCard,
    expanded: bool,
    selected: bool,
    stored: &HashSet<String>,
    compact: bool,
) -> Element<'static, AgentsMessage> {
    let h = &card.handle;
    let elapsed = crate::util::format_elapsed(Utc::now(), h.started_at);

    // The live snapshot feeds the trace groups; the groups borrow the ledger, which outlives them
    // here.
    let snapshot = crate::agent::registry::AGENT_REGISTRY.snapshot(&h.agent_id);
    let ledger = snapshot
        .as_ref()
        .map(|snapshot| build_ledger(&snapshot.history))
        .unwrap_or_default();
    let groups = derive_trace_groups(current_turn_entries(&ledger));

    let token_count = snapshot.as_ref().and_then(|s| s.token_count);

    let mut content = Column::new()
        .spacing(theme::SPACE_6)
        .align_x(Alignment::Start)
        .width(Length::Fill);
    // The first row: role icon, title, the disclosure control when earlier steps exist, and —
    // full width only — Stop.
    let title_color = if selected {
        theme::ACCENT
    } else {
        theme::TEXT_PRIMARY
    };
    let mut title_row = Row::new()
        .spacing(theme::SPACE_8)
        .align_y(Alignment::Center)
        .width(Length::Fill);
    title_row = title_row.push(
        theme::role_icon(&card.role)
            .size(theme::TEXT_24)
            .color(theme::role_badge_color_for(&card.role).0),
    );
    title_row = title_row.push(
        container(
            text(card.title.clone())
                .size(theme::TEXT_13)
                .color(title_color)
                .wrapping(iced::widget::text::Wrapping::WordOrGlyph),
        )
        .width(Length::Fill),
    );
    if groups.len() > 1 {
        title_row = title_row.push(disclosure_toggle(h, expanded));
    }
    if !compact {
        title_row = title_row.push(
            button(text("Stop").size(theme::TEXT_11))
                .style(theme::button_danger)
                .on_press(AgentsMessage::StopRequest(StopTarget {
                    key: card.stop_key.clone(),
                })),
        );
    }
    content = content.push(title_row);
    let metrics_ticket = if card.heading_is_ticket {
        ""
    } else {
        &card.ticket
    };
    content = content.push(render_metrics(metrics_ticket, token_count, &elapsed));
    // The line each visible group renders, and the card-level placeholder while none has one.
    let lines = visible_lines(&groups, expanded);
    if !lines.iter().any(|line| matches!(line, GroupLine::Line(_))) {
        content = content.push(clanking_placeholder());
    }
    // Trace groups from the live snapshot, scoped to the current turn; content-only answers are
    // omitted.
    for group in render_visible_groups(&groups, lines, compact) {
        content = content.push(group);
    }
    // The live activity phase label renders as a separate accent line at the bottom.
    if let Some(activity) = &h.activity {
        content = content.push(
            text(activity.to_owned())
                .size(theme::TEXT_13)
                .color(theme::ACCENT),
        );
    }

    // The whole card selects its conversation, but stays a `container` under a transparent
    // `mouse_area` so inner tooltips work.
    let card_el: Element<'static, AgentsMessage> = mouse_area(
        container(content)
            .width(Length::Fill)
            .padding(theme::PAD_8)
            .style(theme::surface_card_style),
    )
    .on_press(AgentsMessage::SelectSession(h.agent_id.clone()))
    .into();
    if stored.contains(&h.agent_id) {
        delete_menu(card_el, h.agent_id.clone())
    } else {
        card_el
    }
}

/// The disclosure control that shows earlier trace groups when the card has more than one.
fn disclosure_toggle(h: &AgentHandle, expanded: bool) -> Element<'static, AgentsMessage> {
    let (glyph, tip) = if expanded {
        (
            lucide::chevron_up::<iced::Theme, iced::Renderer>()
                .size(theme::TEXT_12)
                .color(theme::TEXT_SECONDARY),
            "Collapse",
        )
    } else {
        (
            lucide::chevron_down::<iced::Theme, iced::Renderer>()
                .size(theme::TEXT_12)
                .color(theme::TEXT_SECONDARY),
            "Show earlier steps",
        )
    };
    widgets::icon_tooltip_button(
        glyph,
        tip,
        Some(AgentsMessage::ToggleAgentExpanded {
            agent_id: h.agent_id.clone(),
            generation: h.generation,
        }),
        theme::PAD_2,
        theme::button_text,
        tooltip::Position::Bottom,
    )
}

/// The typography of a trace group's line: italic, wrapping within the row.
fn trace_line_text(
    line: &str,
    size: f32,
) -> iced::widget::Text<'static, iced::Theme, iced::Renderer> {
    text(line.to_owned())
        .size(size)
        .font(theme::FONT_ITALIC)
        .color(theme::TEXT_SECONDARY)
        .wrapping(iced::widget::text::Wrapping::WordOrGlyph)
}

fn clanking_placeholder() -> iced::widget::Text<'static, iced::Theme, iced::Renderer> {
    widgets::secondary_text("clanking", theme::TEXT_13)
}

/// Render the card's metrics: the ticket id (when any), session-token count and elapsed run time,
/// as compact labeled tooltips.
fn render_metrics(
    ticket: &str,
    token_count: Option<u64>,
    elapsed: &str,
) -> Element<'static, AgentsMessage> {
    let mut metrics = Row::new()
        .spacing(theme::SPACE_12)
        .align_y(Alignment::Center);
    if !ticket.is_empty() {
        metrics = metrics.push(widgets::secondary_text(ticket.to_owned(), theme::TEXT_11));
    }
    // The token count comes from the published snapshot; hovering reveals the label and exact
    // value.
    if let Some(token_count) = token_count {
        metrics = metrics.push(
            tooltip(
                widgets::secondary_text(theme::format_compact_tokens(token_count), theme::TEXT_11),
                render_metric_tooltip(format!("Session tokens: {token_count}")),
                tooltip::Position::Top,
            )
            .gap(theme::SPACE_4)
            .style(theme::tooltip_style),
        );
    }
    metrics = metrics.push(
        tooltip(
            widgets::secondary_text(elapsed.to_owned(), theme::TEXT_11),
            render_metric_tooltip("Elapsed run time since the agent started".to_string()),
            tooltip::Position::Top,
        )
        .gap(theme::SPACE_4)
        .style(theme::tooltip_style),
    );
    metrics.into()
}

enum GroupLine<'a> {
    Line(trace_line::Line<'a>),
    /// Nothing to show: no text and no earlier line to hold, or a newer group shows the same line.
    Blank,
}

/// Render the visible trace groups: the current one plus up to [`MAX_PREVIOUS_GROUPS`] when
/// expanded.
fn render_visible_groups<'a>(
    groups: &'a [TraceGroup<'a>],
    lines: Vec<GroupLine<'a>>,
    compact: bool,
) -> Vec<Element<'static, AgentsMessage>> {
    let start = groups.len() - lines.len();
    let current = groups.len().saturating_sub(1);
    groups[start..]
        .iter()
        .zip(lines)
        .enumerate()
        .map(|(offset, (group, line))| {
            render_trace_group(group, start + offset == current, line, compact)
        })
        .collect()
}

/// The line every visible group renders, oldest first. A group shows its newest step's text; the
/// current group holds the card's line while it has none. One phrase appears at most once; a group
/// with nothing to show renders no row.
fn visible_lines<'a>(groups: &'a [TraceGroup<'a>], expanded: bool) -> Vec<GroupLine<'a>> {
    let depth = if expanded { MAX_PREVIOUS_GROUPS + 1 } else { 1 };
    let start = groups.len().saturating_sub(depth);
    let mut lines: Vec<GroupLine<'a>> = groups[start..]
        .iter()
        .map(|group| group_line(group).map_or(GroupLine::Blank, GroupLine::Line))
        .collect();
    if let Some(GroupLine::Blank) = lines.last() {
        // The line the card already shows: the newest visible, else the newest scrolled out.
        let held = lines[..lines.len() - 1]
            .iter()
            .rev()
            .find_map(|line| match line {
                GroupLine::Line(line) => Some((line.text.clone(), line.hover)),
                GroupLine::Blank => None,
            })
            .or_else(|| {
                groups[..start]
                    .iter()
                    .rev()
                    .find_map(group_line)
                    .map(|line| (line.text, line.hover))
            });
        if let Some((text, hover)) = held {
            *lines.last_mut().expect("non-empty tail") =
                GroupLine::Line(trace_line::Line { text, hover });
        }
    }
    let mut shown: HashSet<String> = HashSet::new();
    for line in lines.iter_mut().rev() {
        let GroupLine::Line(group_line) = line else {
            continue;
        };
        if !shown.insert(group_line.text.clone()) {
            *line = GroupLine::Blank;
        }
    }
    lines
}

/// The line a group shows: its newest step's, or an earlier step's while the newest has no text;
/// `None` when none has.
fn group_line<'a>(group: &TraceGroup<'a>) -> Option<trace_line::Line<'a>> {
    group
        .steps
        .iter()
        .rev()
        .find_map(|step| trace_line::line_for_step(step.narration, step.reasoning))
}

/// Render one trace group. `expand_current` expands the newest step's calls; `line` is the text
/// shown, its hover the source step's reasoning. `compact` renders only the line at half size.
fn render_trace_group<'a>(
    group: &TraceGroup<'a>,
    expand_current: bool,
    line: GroupLine<'a>,
    compact: bool,
) -> Element<'static, AgentsMessage> {
    let mut column = Column::new()
        .spacing(theme::SPACE_4)
        .align_x(Alignment::Start);
    match line {
        GroupLine::Line(line) => {
            let size = if compact {
                COMPACT_LINE_SIZE
            } else {
                theme::NARRATION_TEXT_SIZE
            };
            let line_el = trace_line_text(&line.text, size).into();
            // The narrow column drops the reasoning hover and every tool-call line.
            column = column.push(if compact {
                line_el
            } else {
                reasoning_tooltip(line.hover, line_el)
            });
        }
        // Nothing to show: the card-level placeholder covers it, and another group's line is never
        // repeated.
        GroupLine::Blank => {}
    }

    if compact {
        return column.into();
    }

    if expand_current {
        let (newest, earlier) = group
            .steps
            .split_last()
            .expect("a trace group always carries at least one step");
        if !earlier.is_empty() {
            column = column.push(widgets::secondary_text(
                collapsed_calls_line(earlier),
                theme::TEXT_10,
            ));
        }
        for entry in newest.calls {
            column = column.push(tool_row(entry));
        }
    } else {
        column = column.push(widgets::secondary_text(
            collapsed_calls_line(&group.steps),
            theme::TEXT_10,
        ));
    }
    column.into()
}

/// A single expanded tool-call row; an in-flight call gains the pulsing dot.
fn tool_row(entry: &ToolCallEntry) -> Element<'static, AgentsMessage> {
    let block = tool_block(&entry.tool, ToolBlockView::Compact);
    if entry.result.is_none() {
        Row::new()
            .spacing(theme::SPACE_6)
            .align_y(Alignment::Center)
            .push(block)
            .push(crate::gui::activity_dot())
            .into()
    } else {
        block
    }
}

/// Wrap a group's line in a tooltip revealing the source step's reasoning, cut to the prefix
/// already read (the whole block is tens of kilobytes).
fn reasoning_tooltip<'a>(
    reasoning: Option<&str>,
    line: Element<'a, AgentsMessage>,
) -> Element<'a, AgentsMessage> {
    let Some(reasoning) = reasoning else {
        return line;
    };
    let tooltip_content: Element<'static, AgentsMessage> = container(
        widgets::secondary_text(reasoning.to_string(), theme::TEXT_11)
            .wrapping(iced::widget::text::Wrapping::WordOrGlyph),
    )
    .max_width(MAX_TOOL_TOOLTIP_WIDTH)
    .into();
    tooltip(line, tooltip_content, tooltip::Position::Top)
        .gap(theme::SPACE_4)
        .style(theme::tooltip_style)
        .into()
}

/// Compose the collapsed name-only line: tool names with spaces, in first-appearance order, each
/// repeated name suffixed `xN`; an in-flight call gets a running marker.
fn collapsed_calls_line(steps: &[TraceStep<'_>]) -> String {
    let mut order: Vec<String> = Vec::new();
    let mut counts: HashMap<String, usize> = HashMap::new();
    for step in steps {
        for call in step.calls {
            let base = call.tool.name.replace('_', " ");
            let display = if call.result.is_none() {
                format!("{base} …")
            } else {
                base
            };
            if !counts.contains_key(&display) {
                order.push(display.clone());
            }
            *counts.entry(display).or_default() += 1;
        }
    }
    order
        .iter()
        .map(|name| {
            let c = counts[name];
            if c > 1 {
                format!("{name} x{c}")
            } else {
                name.clone()
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Prune stale expansion keys: a finished or replaced agent must not keep one.
pub(crate) fn prune_expanded(expanded: &mut HashSet<(String, u64)>, agents: &[AgentHandle]) {
    let live: HashSet<(String, u64)> = agents
        .iter()
        .map(|h| (h.agent_id.clone(), h.generation))
        .collect();
    expanded.retain(|key| live.contains(key));
}

/// One step of an agent's work: a tool-call round with the text it carried.
struct TraceStep<'a> {
    /// The assistant's own intermediate text — the decoded content, never the Reasoning block.
    narration: &'a str,
    /// The round's decoded Reasoning: the step's fallback line, and its bounded prefix the hover
    /// text.
    reasoning: Option<&'a str>,
    /// The round's tool calls, so the display can tell an in-flight call from a settled one.
    calls: &'a [ToolCallEntry],
}

/// One trace group: consecutive tool-call rounds sharing one visible narration. Each round's text
/// is kept because the line follows the newest step.
struct TraceGroup<'a> {
    /// The group's steps in order; the LAST is the newest.
    steps: Vec<TraceStep<'a>>,
}

/// Project the shared session ledger into an agent's trace groups.
///
/// A new narration starts a group and is its first step; consecutive narrationless rounds
/// accumulate into it. A real user turn closes the group, and the next round starts a fresh one
/// with no line to hold. An empty or synthetic injected User message is not a boundary.
fn derive_trace_groups(entries: &[SessionEntry]) -> Vec<TraceGroup<'_>> {
    let mut groups: Vec<TraceGroup> = Vec::new();
    let mut current: Option<TraceGroup> = None;
    for entry in entries {
        match entry {
            SessionEntry::ToolRound {
                narration,
                reasoning,
                calls,
            } => {
                let narration = narration.as_deref().unwrap_or_default();
                if !narration.trim().is_empty()
                    && let Some(group) = current.take()
                {
                    groups.push(group);
                }
                let group = current.get_or_insert_with(|| TraceGroup { steps: Vec::new() });
                group.steps.push(TraceStep {
                    narration,
                    reasoning: reasoning.as_deref(),
                    calls,
                });
            }
            SessionEntry::Message { .. } => {
                if is_user_turn_boundary(entry)
                    && let Some(group) = current.take()
                {
                    groups.push(group);
                }
            }
        }
    }
    if let Some(group) = current.take() {
        groups.push(group);
    }
    groups
}

/// Render a one-line metric tooltip body: the label plus, where useful, the precise value.
fn render_metric_tooltip(label: String) -> Element<'static, AgentsMessage> {
    container(
        text(label)
            .size(theme::TEXT_11)
            .color(theme::TEXT_PRIMARY)
            .wrapping(iced::widget::text::Wrapping::WordOrGlyph),
    )
    .max_width(MAX_METRIC_TOOLTIP_WIDTH)
    .into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ChatMessage;
    use crate::gui::session_view::build_ledger;

    fn assistant_tool_call(narration: &str, calls: &[(&str, serde_json::Value)]) -> ChatMessage {
        assistant_tool_call_reasoning(narration, calls, None)
    }

    fn assistant_tool_call_reasoning(
        narration: &str,
        calls: &[(&str, serde_json::Value)],
        reasoning: Option<&str>,
    ) -> ChatMessage {
        let calls_json: Vec<serde_json::Value> = calls
            .iter()
            .map(|(name, args)| {
                serde_json::json!({
                    "id": "call_1",
                    "name": name,
                    "arguments": serde_json::to_string(args).unwrap_or_default(),
                })
            })
            .collect();
        let content = if narration.is_empty() {
            serde_json::Value::Null
        } else {
            serde_json::Value::String(narration.to_string())
        };
        let mut body = serde_json::json!({ "content": content, "tool_calls": calls_json });
        if let Some(reasoning) = reasoning {
            body["reasoning"] = serde_json::json!(reasoning);
        }
        ChatMessage::assistant(body.to_string())
    }

    fn round(narration: &str) -> ChatMessage {
        assistant_tool_call(narration, &[("read", serde_json::json!({"path": "a.rs"}))])
    }

    fn thinking(narration: &str, reasoning: &str) -> ChatMessage {
        assistant_tool_call_reasoning(
            narration,
            &[("read", serde_json::json!({"path": "a.rs"}))],
            Some(reasoning),
        )
    }

    /// What each visible line row shows: the text, or `<blank>`.
    #[test]
    fn the_line_follows_the_newest_step_and_holds_the_previous_one() {
        const DRIFT: &str = "The parser struct is missing the offset field, so the columns drift.";
        const CHECKED: &str = "Checking the whole file first.";
        // (case, history, the line, its hover text when the case claims it)
        let cases: &[(&str, Vec<ChatMessage>, &str, Option<&str>)] = &[
            (
                "the line follows the newest step",
                vec![
                    thinking("Now editing the parser", "Reading the whole file first."),
                    thinking("", DRIFT),
                ],
                DRIFT,
                Some(DRIFT),
            ),
            (
                "a silent step keeps the previous line",
                vec![thinking("", CHECKED), round("")],
                CHECKED,
                None,
            ),
            (
                "a whitespace-only narration keeps it too",
                vec![thinking("", CHECKED), round(" ")],
                CHECKED,
                None,
            ),
        ];

        for (name, history, text, hover) in cases {
            let ledger = build_ledger(history);
            let groups = derive_trace_groups(&ledger);
            assert_eq!(groups.len(), 1, "case {name}: one group");
            let line = group_line(&groups[0])
                .unwrap_or_else(|| panic!("case {name}: the group carries text"));
            assert_eq!(line.text, *text, "case {name}: line text");
            if let Some(hover) = hover {
                assert_eq!(line.hover, Some(*hover), "case {name}: hover");
            }
        }
    }

    fn active_row(id: i64, parent: Option<i64>, kind: &str, name: &str, text: &str) -> ActiveRow {
        ActiveRow {
            id,
            parent,
            addressee: format!("conv-{id}"),
            text: text.to_string(),
            workspace: "ws".to_string(),
            kind: kind.to_string(),
            role: String::new(),
            name: name.to_string(),
            ticket: String::new(),
            account: String::new(),
            work: None,
        }
    }

    fn live_agent(agent_id: &str) -> AgentHandle {
        AgentHandle {
            agent_id: agent_id.to_string(),
            role: "worker".to_string(),
            role_name: None,
            workspace_path: "/ws".to_string(),
            workspace_name: "ws".to_string(),
            work: crate::work_unit::WorkUnit::Turn,
            started_at: Utc::now(),
            generation: 1,
            activity: None,
            activity_since: None,
            round_started_at: None,
            running_tool: None,
        }
    }

    /// A live agent matched to an active row takes the row's conversation-derived role, title,
    /// ticket and stop key; a ticket heading is not repeated in the metrics.
    #[test]
    fn a_live_agent_matched_to_a_row_takes_the_rows_label_and_stop_key() {
        let mut row = active_row(7, None, "stage-slot", "", "work");
        row.addressee = "conv-live".to_string();
        row.role = "engineer".to_string();
        row.workspace = "project".to_string();
        row.ticket = "proj-3".to_string();
        let mut ticketed_handle = active_row(8, None, "stage-slot", "", "work");
        ticketed_handle.addressee = "conv-ticketed".to_string();
        ticketed_handle.role = "engineer".to_string();
        ticketed_handle.workspace = "project".to_string();
        let mut with_ticket = live_agent("conv-ticketed");
        with_ticket.work = crate::work_unit::WorkUnit::Ticket {
            id: "proj-4".to_string(),
            title: None,
            board: None,
        };
        let mut unticketed = active_row(9, None, "stage-slot", "", "work");
        unticketed.addressee = "conv-plain".to_string();
        unticketed.role = "engineer".to_string();
        unticketed.workspace = "project".to_string();

        let cards = build_cards(
            &[
                live_agent("conv-live"),
                with_ticket,
                live_agent("conv-plain"),
            ],
            &[row, ticketed_handle, unticketed],
        );

        assert_eq!(cards.len(), 3);
        let card = &cards[0];
        assert_eq!(card.role, crate::Role::Engineer);
        assert_eq!(card.title, "proj-3");
        assert!(card.heading_is_ticket);
        assert_eq!(card.ticket, "proj-3");
        assert_eq!(card.stop_key, "7");
        let card = &cards[1];
        assert_eq!(card.title, "proj-4");
        assert!(card.heading_is_ticket);
        assert_eq!(card.ticket, "proj-4");
        assert_eq!(card.stop_key, "8");
        let card = &cards[2];
        assert_eq!(card.title, "project");
        assert!(!card.heading_is_ticket);
        assert_eq!(card.ticket, "");
        assert_eq!(card.stop_key, "9");
    }

    /// A live agent with no active row falls back to its handle's role and title, and stops by its
    /// conversation id.
    #[test]
    fn a_live_agent_without_a_row_falls_back_to_its_handle() {
        let mut named = live_agent("conv-named");
        named.role_name = Some("Writer".to_string());
        let plain = live_agent("conv-plain");

        let cards = build_cards(&[named, plain], &[]);

        assert_eq!(cards.len(), 2);
        assert_eq!(cards[0].role, crate::Role::Worker);
        assert_eq!(cards[0].title, "Writer");
        assert!(!cards[0].heading_is_ticket);
        assert_eq!(cards[0].ticket, "");
        assert_eq!(cards[0].stop_key, "conv-named");
        assert_eq!(cards[1].role, crate::Role::Worker);
        assert_eq!(cards[1].title, crate::Role::Worker.display_label());
        assert_eq!(cards[1].stop_key, "conv-plain");
    }

    /// Active rows with no live agent of their own produce no cards.
    #[test]
    fn non_agent_rows_produce_no_cards() {
        let rows = vec![
            active_row(1, None, "stage", "", "task"),
            active_row(2, None, "run", "", "what changed?"),
            active_row(3, None, "chain", "", "draft it"),
        ];

        assert!(build_cards(&[], &rows).is_empty());
    }
}
