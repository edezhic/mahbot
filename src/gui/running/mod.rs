//! "Running Agents" dashboard page — a live view of every running agent and in-flight non-agent LLM
//! work, grouped by WORKSPACE, then by DIRECT PARENT INVOCATION.
//!
//! Read-only: it reads the in-memory registries and live transcript snapshots at render time, so it
//! reflects the unpersisted tail. The one durable input is the active `messages` list its
//! caller re-reads on its own clock, whose queued/running rows keep waiting work visible;
//! re-renders otherwise follow coalesced runtime events.
//!
//! Each trace group renders one line derived from its newest step ([`trace_line`]); a group with no
//! text holds the line already on the card ([`visible_lines`]). Groups project the shared session
//! ledger, scoped to the CURRENT user turn; parallel tool execution is a history-derived
//! over-approximation. The instrumentation is purely observational. Tool arguments are shown
//! EXACTLY as passed, secrets included: the view is transient.
//!
//! The page renders no store query of its own: the only extra inputs are the managed-workspace map,
//! for the "(external)" marker, and the active rows its caller polls.

use std::collections::HashMap;
use std::collections::HashSet;

use crate::agent::registry::{AgentHandle, NonAgentCallHandle};
use crate::gui::dialog;
use crate::gui::session_view::{
    MAX_TOOL_TOOLTIP_WIDTH, SessionEntry, ToolBlockView, ToolCallEntry, build_ledger, tool_block,
    truncate_at_boundary,
};
use crate::gui::theme;
use crate::gui::widgets;
use crate::session::ledger::{current_turn_entries, is_user_turn_boundary};
use crate::work_unit::WorkUnit;
use chrono::{DateTime, Utc};

use iced::widget::{Column, Row, Space, button, column, container, mouse_area, row, text, tooltip};
use iced::{Alignment, Element, Length};

use iced_fonts::lucide;

use super::Message;

use crate::Workspace;

mod trace_line;

const MAX_PREVIOUS_GROUPS: usize = 5;

/// Maximum display length of a group header label, cut at a word or path boundary.
const MAX_GROUP_LABEL_CHARS: usize = 104;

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
    pub step: Option<i64>,
    pub addressee: String,
    pub sender: String,
    pub text: String,
    pub workspace: String,
    pub status: String,
    pub kind: String,
    pub role: String,
    pub name: String,
    pub ticket: String,
    pub work: Option<serde_json::Value>,
    /// The sender conversation, when the row's sender is a conversation id.
    pub sender_conversation: Option<crate::conversations::Conversation>,
}

/// Read every queued or running `messages` row, joined to its addressee and sender conversations.
pub(crate) async fn active_rows() -> Result<Vec<ActiveRow>, String> {
    let conn = &crate::session::store().conn;
    conn.query_map_strict(
        "SELECT m.id, m.parent, m.step, m.addressee, m.sender, m.text, \
                CASE WHEN m.workspace <> '' THEN m.workspace ELSE COALESCE(c.workspace, '') END, \
                m.status, COALESCE(c.kind, ''), COALESCE(c.role, ''), COALESCE(c.name, ''), \
                COALESCE(NULLIF(c.ticket, ''), (SELECT sc.ticket FROM messages p \
                    JOIN conversations sc ON sc.id = p.addressee WHERE p.id = m.parent), ''), \
                m.work, COALESCE(s.kind, ''), COALESCE(s.role, ''), COALESCE(s.name, ''), \
                COALESCE(s.workspace, ''), COALESCE(s.account, ''), COALESCE(s.ticket, '') \
         FROM messages m LEFT JOIN conversations c ON c.id = m.addressee \
         LEFT JOIN conversations s ON s.id = m.sender \
         WHERE m.status IN ('queued', 'running') ORDER BY m.id",
        (),
        |row| -> anyhow::Result<ActiveRow> {
            let work_raw: Option<String> = row.get(12)?;
            let work = work_raw
                .as_deref()
                .filter(|raw| !raw.is_empty())
                .map(|raw| {
                    serde_json::from_str::<serde_json::Value>(raw)
                        .map_err(|e| anyhow::anyhow!("messages.work is not valid JSON: {e}"))
                })
                .transpose()?;
            let sender: String = row.get(4)?;
            let sender_kind: String = row.get(13)?;
            let sender_conversation = crate::conversations::Kind::parse(&sender_kind).map(|kind| {
                crate::conversations::Conversation {
                    id: sender.clone(),
                    kind,
                    role: row.get(14).unwrap_or_default(),
                    name: row.get(15).unwrap_or_default(),
                    workspace: row.get(16).unwrap_or_default(),
                    scope: String::new(),
                    account: row.get(17).unwrap_or_default(),
                    ticket: row.get(18).unwrap_or_default(),
                    activity_at: String::new(),
                }
            });
            Ok(ActiveRow {
                id: row.get(0)?,
                parent: row.get(1)?,
                step: row.get(2)?,
                addressee: row.get(3)?,
                sender,
                text: row.get(5)?,
                workspace: row.get(6)?,
                status: row.get(7)?,
                kind: row.get(8)?,
                role: row.get(9)?,
                name: row.get(10)?,
                ticket: row.get(11)?,
                work,
                sender_conversation,
            })
        },
    )
    .await
    .map_err(|e| format!("{e:#}"))
}

/// Messages the page emits; the pending confirmation lives on the [`Dashboard`](super::Dashboard).
#[derive(Debug, Clone)]
pub(crate) enum RunningMessage {
    /// Stop pressed on a group header; the target's key is never rendered.
    StopRequest(StopTarget),
    /// The dialog's danger button — start the async stop.
    StopConfirmed,
    /// Keep/Dismiss (or Escape/backdrop) — close with no effect.
    StopDismissed,
    /// The async stop finished; carries the toast outcome.
    StopFinished(Result<String, String>),
    /// Toggle a card's expansion, keyed by (agent_id, generation) so a recycled id inherits
    /// nothing.
    ToggleAgentExpanded { agent_id: String, generation: u64 },
    /// Re-read the active rows the page polls.
    Tick,
    /// The active rows the tick read.
    Rows(Vec<ActiveRow>),
}

/// Render the live page. Its only self-emitted messages are the manual-stop flow and the card
/// toggle. `workspaces` only marks sections outside it; `expanded` is only read.
pub(crate) fn view(
    workspaces: &HashMap<String, Workspace>,
    pending_stop: Option<&StopTarget>,
    expanded: &HashSet<(String, u64)>,
    rows: &[ActiveRow],
) -> Element<'static, Message> {
    let agents = crate::agent::registry::AGENT_REGISTRY.list();
    let mut calls = crate::agent::registry::NON_AGENT_CALLS.list();
    // The command line's own call is the caller itself, not an agent or a job; `agents list`
    // skips it too.
    calls.retain(|call| call.kind != crate::agent::registry::COMMAND_LINE_CALL);

    // Workspace-first sections, each holding its groups sorted by kind; sections sort
    // alphabetically.
    let sections = build_sections(build_groups(&agents, &calls, rows), workspaces);

    let body: Element<'_, RunningMessage> = if sections.is_empty() {
        // Shared empty-state pattern: large radar glyph + label, centered.
        widgets::empty_state_placeholder(
            lucide::radar::<iced::Theme, iced::Renderer>(),
            "Nothing is currently running.",
            theme::TEXT_MUTED,
        )
    } else {
        let mut content = Column::new().spacing(theme::SPACE_20);
        for section in &sections {
            content = content.push(render_section(section, expanded));
        }
        widgets::vscroll(content)
    };

    // A type-stable placeholder while closed, so the page keeps its widget state.
    let confirm_layer: Element<'_, RunningMessage> = if let Some(target) = pending_stop {
        stop_confirm_dialog(target)
    } else {
        widgets::no_dialog()
    };
    widgets::page_with_dialog(body, confirm_layer).map(Message::RunningAgents)
}

/// One running work item. The card is boxed because `AgentHandle` would dominate the enum.
#[derive(Debug, Clone)]
#[expect(clippy::large_enum_variant)]
enum DisplayItem {
    Agent(Box<AgentCard>),
    Row(RowItem),
    Call(CallRow),
}

#[derive(Debug, Clone)]
struct AgentCard {
    handle: AgentHandle,
    /// The branch name of the conversation the agent is working in, when it is a branch.
    branch: Option<String>,
}

/// One active message row with no live agent of its own.
#[derive(Debug, Clone)]
struct RowItem {
    row: ActiveRow,
}

#[derive(Debug, Clone)]
struct CallRow {
    handle: NonAgentCallHandle,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum GroupKind {
    /// A group rooted at an active `messages` row.
    Row,
    /// Non-agent calls grouped by their work unit.
    Call,
    /// A live agent with no active row of its own.
    Singleton,
    /// Non-agent calls with no work unit.
    Unattributed,
}

#[derive(Debug, Clone)]
struct DisplayGroup {
    kind: GroupKind,
    /// Group key: a root row id, a conversation id, or a work key.
    key: String,
    workspace: String,
    /// Human-readable header label, captured observationally. `None` degrades to a generic label,
    /// never a raw key.
    label: Option<String>,
    items: Vec<DisplayItem>,
    /// True for a whole-run operation: a run or a chain.
    run_lifetime: bool,
}

/// One workspace section, keyed by the raw name and ordered by its resolved label.
#[derive(Debug, Clone)]
struct WorkspaceSection {
    workspace: String,
    /// Display label: the bare name, the "(external)" form, or "workspace" for an empty name.
    label: String,
    groups: Vec<DisplayGroup>,
}

impl DisplayGroup {
    /// Groups sort by kind order first, then by key.
    fn sort_key(&self) -> (u8, String) {
        let order = match self.kind {
            GroupKind::Row => 0,
            GroupKind::Call => 1,
            GroupKind::Singleton => 2,
            GroupKind::Unattributed => 3,
        };
        (order, self.key.clone())
    }
}

/// A group's header from its root row's conversation columns — never a job-kind label.
fn row_group_label(row: &ActiveRow) -> String {
    use crate::conversations::Kind;
    let first = |parts: &[&str]| {
        parts
            .iter()
            .copied()
            .find(|part| !part.is_empty())
            .map(str::to_string)
            .unwrap_or_default()
    };
    let label = match Kind::parse(&row.kind) {
        Some(Kind::Stage) => {
            let phase = row
                .work
                .as_ref()
                .and_then(|work| work.get("phase"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            match (row.ticket.is_empty(), phase.is_empty()) {
                (false, false) => format!("[{}] {phase}", row.ticket),
                (false, true) => format!("[{}]", row.ticket),
                (true, false) => phase.to_string(),
                (true, true) => "Stage".to_string(),
            }
        }
        Some(Kind::StageSlot | Kind::RunAgent) => first(&[&row.role, &row.name, &row.kind]),
        Some(Kind::Run) => match crate::agent_messages::work_analysis(&row.work) {
            Some("deep") => "Research".to_string(),
            Some("quick") => "Analysis".to_string(),
            _ => "Run".to_string(),
        },
        Some(Kind::RoleRun) => first(&[&row.role, &row.name, "Role run"]),
        Some(Kind::Chain) => truncate_at_boundary(&row.text, MAX_GROUP_LABEL_CHARS),
        Some(Kind::Branch) => first(&[&row.name, "Branch"]),
        Some(Kind::RoleBranch) => first(&[&row.name, &row.role, "Role branch"]),
        Some(Kind::Role) => first(&[&row.role, &row.name, "Role"]),
        Some(Kind::Manager) => first(&[&row.workspace, "Manager"]),
        Some(Kind::Assistant) => first(&[&row.name, "Assistant"]),
        Some(Kind::Cleanup) => "Cleanup".to_string(),
        Some(Kind::Maintainer) => first(&[&row.workspace, "Maintainer"]),
        Some(Kind::Discovery) => "Discovery".to_string(),
        None => first(&[&row.name, &row.role, &row.text, &row.kind]),
    };
    if label.is_empty() {
        "Active work".to_string()
    } else {
        label
    }
}

/// A work unit's call group: its kind key and optional label.
fn call_group(work: &WorkUnit, workspace: &str) -> (String, Option<String>) {
    let clean = |text: &str| {
        if text.is_empty() {
            None
        } else {
            Some(text.to_string())
        }
    };
    match work {
        WorkUnit::Ticket { id, title, .. } => (
            format!("ticket:{id}"),
            title
                .as_deref()
                .filter(|text| !text.is_empty())
                .map(str::to_string),
        ),
        WorkUnit::Research { id, label } => (format!("research:{id}"), clean(label)),
        WorkUnit::Branch { id, .. } => (format!("branch:{id}"), None),
        WorkUnit::Chain { id, label } => (format!("chain:{id}"), clean(label)),
        WorkUnit::Turn => (format!("turn:{workspace}"), None),
    }
}

/// Group active rows by their conversation tree root, then join each live agent to the row
/// addressed to its conversation (or a singleton when it has none) and each non-agent call to its
/// work unit.
fn build_groups(
    agents: &[AgentHandle],
    calls: &[NonAgentCallHandle],
    rows: &[ActiveRow],
) -> Vec<DisplayGroup> {
    let mut groups: Vec<DisplayGroup> = Vec::new();
    let row_group = add_row_groups(rows, &mut groups);
    add_agents(agents, rows, &row_group, &mut groups);
    add_calls(calls, &mut groups);
    groups
}

/// Create one group per conversation tree root among `rows`, returning each row's group index.
fn add_row_groups(rows: &[ActiveRow], groups: &mut Vec<DisplayGroup>) -> HashMap<i64, usize> {
    let by_id: HashMap<i64, &ActiveRow> = rows.iter().map(|row| (row.id, row)).collect();
    let mut row_group: HashMap<i64, usize> = HashMap::new();
    let mut root_group: HashMap<i64, usize> = HashMap::new();
    for row in rows {
        let mut root = row.id;
        let mut depth = 0;
        while let Some(parent) = by_id.get(&root).and_then(|current| current.parent) {
            if !by_id.contains_key(&parent) {
                break;
            }
            root = parent;
            depth += 1;
            if depth >= 32 {
                break;
            }
        }
        let idx = *root_group.entry(root).or_insert_with(|| {
            let root_row = by_id.get(&root).copied().unwrap_or(row);
            let kind = crate::conversations::Kind::parse(&root_row.kind);
            groups.push(DisplayGroup {
                kind: GroupKind::Row,
                key: root.to_string(),
                workspace: root_row.workspace.clone(),
                label: Some(row_group_label(root_row)),
                items: Vec::new(),
                run_lifetime: matches!(
                    kind,
                    Some(crate::conversations::Kind::Run | crate::conversations::Kind::Chain)
                ),
            });
            groups.len() - 1
        });
        row_group.insert(row.id, idx);
    }
    row_group
}

/// Attach each live agent to the group of the row addressed to its conversation, or a singleton;
/// active rows with no live agent of their own render as compact rows in their group.
fn add_agents(
    agents: &[AgentHandle],
    rows: &[ActiveRow],
    row_group: &HashMap<i64, usize>,
    groups: &mut Vec<DisplayGroup>,
) {
    let mut covered: HashSet<i64> = HashSet::new();
    for agent in agents {
        let matched = rows
            .iter()
            .filter(|row| row.addressee == agent.agent_id)
            .min_by_key(|row| (row.parent.is_some(), row.id));
        let (idx, branch) = if let Some(row) = matched {
            covered.insert(row.id);
            let branch = if matches!(
                crate::conversations::Kind::parse(&row.kind),
                Some(crate::conversations::Kind::Branch | crate::conversations::Kind::RoleBranch)
            ) && !row.name.is_empty()
            {
                Some(row.name.clone())
            } else {
                None
            };
            (row_group[&row.id], branch)
        } else {
            groups.push(DisplayGroup {
                kind: GroupKind::Singleton,
                key: agent.agent_id.clone(),
                workspace: agent.workspace_name.clone(),
                label: None,
                items: Vec::new(),
                run_lifetime: false,
            });
            (groups.len() - 1, None)
        };
        groups[idx]
            .items
            .push(DisplayItem::Agent(Box::new(AgentCard {
                handle: agent.clone(),
                branch,
            })));
    }
    for row in rows {
        if covered.contains(&row.id) {
            continue;
        }
        // A code kind's root row is the group's own header; only model-loop rows are shown.
        let code = crate::conversations::Kind::parse(&row.kind)
            .is_some_and(crate::conversations::Kind::is_code);
        if code {
            continue;
        }
        let idx = row_group[&row.id];
        groups[idx]
            .items
            .push(DisplayItem::Row(RowItem { row: row.clone() }));
    }
}

/// Attach each non-agent call to its work unit's group, or the unattributed group.
fn add_calls(calls: &[NonAgentCallHandle], groups: &mut Vec<DisplayGroup>) {
    for call in calls {
        let workspace = call.workspace.clone();
        if let Some(work) = &call.work {
            let (key, label) = call_group(work, &workspace);
            let idx = find_group(GroupKind::Call, &key, &workspace, groups);
            adopt_label(label.as_deref(), &mut groups[idx]);
            // Run-lifetime orchestrator markers render as an indicator on the group, not a call
            // card.
            if call.run_lifetime {
                groups[idx].run_lifetime = true;
            } else {
                groups[idx].items.push(DisplayItem::Call(CallRow {
                    handle: call.clone(),
                }));
            }
        } else {
            let idx = find_group(GroupKind::Unattributed, &workspace, &workspace, groups);
            groups[idx].items.push(DisplayItem::Call(CallRow {
                handle: call.clone(),
            }));
        }
    }
}

/// Find or create a group by (kind, key, workspace).
fn find_group(
    kind: GroupKind,
    key: &str,
    workspace: &str,
    groups: &mut Vec<DisplayGroup>,
) -> usize {
    if let Some(idx) = groups
        .iter()
        .position(|group| group.kind == kind && group.key == key && group.workspace == workspace)
    {
        return idx;
    }
    groups.push(DisplayGroup {
        kind,
        key: key.to_string(),
        workspace: workspace.to_string(),
        label: None,
        items: Vec::new(),
        run_lifetime: false,
    });
    groups.len() - 1
}

/// Adopt a member's parent label (first non-None wins — one invocation, one label).
fn adopt_label(label: Option<&str>, group: &mut DisplayGroup) {
    if group.label.is_none()
        && let Some(label) = label
    {
        group.label = Some(label.to_string());
    }
}

/// Group the display groups into WORKSPACE SECTIONS, ordered alphabetically by label
/// (activity-based ordering would flicker).
fn build_sections(
    groups: Vec<DisplayGroup>,
    workspaces: &std::collections::HashMap<String, Workspace>,
) -> Vec<WorkspaceSection> {
    let mut sections: Vec<WorkspaceSection> = Vec::new();
    for group in groups {
        let label = workspace_label_for(&group.workspace, workspaces);
        if let Some(section) = sections.iter_mut().find(|s| s.workspace == group.workspace) {
            section.groups.push(group);
        } else {
            sections.push(WorkspaceSection {
                workspace: group.workspace.clone(),
                label,
                groups: vec![group],
            });
        }
    }
    sections.sort_by(|a, b| a.label.cmp(&b.label));
    for section in &mut sections {
        section.groups.sort_by_key(DisplayGroup::sort_key);
    }
    sections
}

/// Render one section: just its groups; the name gets no heading.
fn render_section(
    section: &WorkspaceSection,
    expanded: &HashSet<(String, u64)>,
) -> Element<'static, RunningMessage> {
    let mut groups = Column::new().spacing(theme::SPACE_10);
    for group in &section.groups {
        groups = groups.push(render_group(group, expanded));
    }
    groups.into()
}

/// Resolve a group's header: the truncated label, never the raw key.
fn group_title(group: &DisplayGroup) -> String {
    match &group.kind {
        GroupKind::Row => group.label.as_deref().map_or_else(
            || "Active work".to_string(),
            |label| truncate_at_boundary(label, MAX_GROUP_LABEL_CHARS),
        ),
        GroupKind::Call => group.label.as_deref().map_or_else(
            || "LLM call".to_string(),
            |label| truncate_at_boundary(label, MAX_GROUP_LABEL_CHARS),
        ),
        GroupKind::Singleton => group
            .label
            .as_deref()
            .map_or_else(|| "Standalone".to_string(), str::to_string),
        GroupKind::Unattributed => "Other LLM work".to_string(),
    }
}

/// The manual stop a group header offers: the button label and its target. The key is carried by
/// the message, never rendered.
fn group_stop(group: &DisplayGroup) -> Option<(&'static str, StopTarget)> {
    match group.kind {
        GroupKind::Row | GroupKind::Singleton => Some((
            "Stop",
            StopTarget {
                key: group.key.clone(),
            },
        )),
        _ => None,
    }
}

/// Render one group: header then its cards/rows directly on the page background.
fn render_group(
    group: &DisplayGroup,
    expanded: &HashSet<(String, u64)>,
) -> Element<'static, RunningMessage> {
    let title = group_title(group);
    let mut header_parts: Vec<Element<'_, RunningMessage>> = Vec::new();
    header_parts.push(widgets::secondary_text(title, theme::TEXT_12).into());
    if group.run_lifetime {
        header_parts.push(widgets::secondary_text("run active", theme::TEXT_11).into());
    }
    if let Some((label, target)) = group_stop(group) {
        header_parts.push(Space::new().width(Length::Fill).into());
        header_parts.push(
            button(text(label).size(theme::TEXT_11))
                .style(theme::button_danger)
                .on_press(RunningMessage::StopRequest(target))
                .into(),
        );
    }

    let mut items = Column::new().spacing(theme::SPACE_6);
    for item in &group.items {
        match item {
            DisplayItem::Agent(card) => {
                let is_expanded =
                    expanded.contains(&(card.handle.agent_id.clone(), card.handle.generation));
                items = items.push(render_agent_card(card, is_expanded));
            }
            DisplayItem::Row(item) => {
                items = items.push(render_row_item(item));
            }
            DisplayItem::Call(call) => {
                items = items.push(render_call_row(call));
            }
        }
    }

    column![
        Row::with_children(header_parts)
            .spacing(theme::SPACE_8)
            .align_y(Alignment::Center),
        items,
    ]
    .spacing(theme::SPACE_6)
    .into()
}

/// Build the manual-stop confirmation dialog, mirroring the board's ticket-cancel pattern. The
/// target's key is never displayed.
fn stop_confirm_dialog(_target: &StopTarget) -> Element<'static, RunningMessage> {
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
                dialog::DialogAction::secondary(keep, RunningMessage::StopDismissed),
                dialog::DialogAction::danger(confirm, RunningMessage::StopConfirmed),
            ],
        ),
        RunningMessage::StopDismissed,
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

/// Render one agent card: the role icon and metrics inline in the first row, then the current
/// turn's trace groups. Each group renders one line; a newer group's line is never repeated, and
/// the placeholder appears only while the card has none. The current group plus up to
/// [`MAX_PREVIOUS_GROUPS`] show when expanded.
fn render_agent_card(card: &AgentCard, expanded: bool) -> Element<'static, RunningMessage> {
    let h = &card.handle;
    // Colour via the canonical string helper; the icon needs a typed Role with the same fallback.
    let (fg, _bg) = theme::role_badge_color(&h.role);
    let role: crate::Role = h.role.parse().unwrap_or(crate::Role::Engineer);
    let icon = theme::role_icon(&role).size(theme::TEXT_24).color(fg);
    // A custom role's own name, which its `custom` token cannot say.
    let role_name = h
        .role_name
        .as_ref()
        .map(|name| text(name.clone()).size(theme::TEXT_13).color(fg));
    // The branch this run continues, which neither the role token nor the custom name says: taken
    // from the conversation its active row names.
    let branch = card.branch.as_deref();
    let elapsed = format_elapsed(h.started_at);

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
    // The first row: role icon, custom name, token/elapsed metrics at the left edge.
    let mut first_row = Row::new()
        .spacing(theme::SPACE_12)
        .align_y(Alignment::Center)
        .push(icon);
    if let Some(role_name) = role_name {
        first_row = first_row.push(role_name);
    }
    if let Some(branch) = branch {
        first_row = first_row.push(widgets::secondary_text(
            format!("· {branch}"),
            theme::TEXT_13,
        ));
    }
    content = content.push(first_row.push(render_metrics(token_count, &elapsed)));
    // The line each visible group renders, and the card-level placeholder while none has one.
    let lines = visible_lines(&groups, expanded);
    if !lines.iter().any(|line| matches!(line, GroupLine::Line(_))) {
        content = content.push(clanking_placeholder());
    }
    // Trace groups from the live snapshot, scoped to the current turn; content-only answers are
    // omitted.
    for group in render_visible_groups(&groups, lines) {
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

    let on_press = RunningMessage::ToggleAgentExpanded {
        agent_id: h.agent_id.clone(),
        generation: h.generation,
    };
    // The whole card is a click target, but stays a `container` under a transparent `mouse_area` so
    // inner tooltips work.
    mouse_area(
        container(content)
            .width(Length::Fill)
            .padding(theme::PAD_8)
            .style(theme::surface_card_style),
    )
    .on_press(on_press)
    .into()
}

/// The typography of a trace group's line: italic, wrapping within the row.
fn trace_line_text(line: &str) -> iced::widget::Text<'static, iced::Theme, iced::Renderer> {
    text(line.to_owned())
        .size(theme::NARRATION_TEXT_SIZE)
        .font(theme::FONT_ITALIC)
        .color(theme::TEXT_SECONDARY)
        .wrapping(iced::widget::text::Wrapping::WordOrGlyph)
}

fn clanking_placeholder() -> iced::widget::Text<'static, iced::Theme, iced::Renderer> {
    widgets::secondary_text("clanking", theme::TEXT_13)
}

/// Render the card's metrics: session-token count and elapsed run time, as compact labeled
/// tooltips.
fn render_metrics(token_count: Option<u64>, elapsed: &str) -> Element<'static, RunningMessage> {
    let mut metrics = Row::new()
        .spacing(theme::SPACE_12)
        .align_y(Alignment::Center);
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
) -> Vec<Element<'static, RunningMessage>> {
    let start = groups.len() - lines.len();
    let current = groups.len().saturating_sub(1);
    groups[start..]
        .iter()
        .zip(lines)
        .enumerate()
        .map(|(offset, (group, line))| render_trace_group(group, start + offset == current, line))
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
/// shown, its hover the source step's reasoning.
fn render_trace_group<'a>(
    group: &TraceGroup<'a>,
    expand_current: bool,
    line: GroupLine<'a>,
) -> Element<'static, RunningMessage> {
    let mut column = Column::new()
        .spacing(theme::SPACE_4)
        .align_x(Alignment::Start);
    match line {
        GroupLine::Line(line) => {
            column = column.push(reasoning_tooltip(
                line.hover,
                trace_line_text(&line.text).into(),
            ));
        }
        // Nothing to show: the card-level placeholder covers it, and another group's line is never
        // repeated.
        GroupLine::Blank => {}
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
fn tool_row(entry: &ToolCallEntry) -> Element<'static, RunningMessage> {
    let block = tool_block(&entry.tool, ToolBlockView::Compact);
    if entry.result.is_none() {
        Row::new()
            .spacing(theme::SPACE_6)
            .align_y(Alignment::Center)
            .push(block)
            .push(super::activity_dot())
            .into()
    } else {
        block
    }
}

/// Wrap a group's line in a tooltip revealing the source step's reasoning, cut to the prefix
/// already read (the whole block is tens of kilobytes).
fn reasoning_tooltip<'a>(
    reasoning: Option<&str>,
    line: Element<'a, RunningMessage>,
) -> Element<'a, RunningMessage> {
    let Some(reasoning) = reasoning else {
        return line;
    };
    let tooltip_content: Element<'static, RunningMessage> = container(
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
fn render_metric_tooltip(label: String) -> Element<'static, RunningMessage> {
    container(
        text(label)
            .size(theme::TEXT_11)
            .color(theme::TEXT_PRIMARY)
            .wrapping(iced::widget::text::Wrapping::WordOrGlyph),
    )
    .max_width(MAX_METRIC_TOOLTIP_WIDTH)
    .into()
}

/// The sender shown on an active-row line: a user name, the system, or the sender conversation's
/// readable label (falling back to `conversation` when it could not be resolved).
fn sender_label(row: &ActiveRow) -> String {
    if let Some(user) = crate::agent_messages::sender_user(&row.sender) {
        return user.to_string();
    }
    if crate::agent_messages::is_system(&row.sender) {
        return "system".to_string();
    }
    row.sender_conversation.as_ref().map_or_else(
        || "conversation".to_string(),
        crate::conversations::Conversation::describe,
    )
}

/// Render a compact active-row line: status (and step), its text, and who sent it.
fn render_row_item(item: &RowItem) -> Element<'static, RunningMessage> {
    let active = &item.row;
    let mut status = active.status.clone();
    if let Some(step) = active.step {
        status = format!("{status} · step {step}");
    }
    let sender = sender_label(active);
    row![
        lucide::zap::<iced::Theme, iced::Renderer>()
            .size(theme::TEXT_16)
            .color(theme::ACCENT),
        widgets::secondary_text(status, theme::TEXT_11),
        widgets::secondary_text(
            truncate_at_boundary(&active.text, MAX_GROUP_LABEL_CHARS),
            theme::TEXT_12,
        ),
        Space::new().width(Length::Fill),
        widgets::secondary_text(sender, theme::TEXT_11),
    ]
    .spacing(theme::SPACE_6)
    .align_y(Alignment::Center)
    .into()
}

/// Render a compact non-agent call row: zap marker + purpose + elapsed; no workspace name, never a
/// raw kind name.
fn render_call_row(call: &CallRow) -> Element<'static, RunningMessage> {
    let h = &call.handle;
    let elapsed = format_elapsed(h.started_at);
    let purpose = crate::agent::registry::call_kind_label(h.kind);

    row![
        lucide::zap::<iced::Theme, iced::Renderer>()
            .size(theme::TEXT_16)
            .color(theme::ACCENT),
        widgets::secondary_text(purpose, theme::TEXT_12),
        Space::new().width(Length::Fill),
        widgets::secondary_text(elapsed, theme::TEXT_11),
    ]
    .spacing(theme::SPACE_6)
    .align_y(Alignment::Center)
    .into()
}

fn format_elapsed(started_at: DateTime<Utc>) -> String {
    let now = Utc::now();
    let secs = now.signed_duration_since(started_at).num_seconds().max(0);
    if secs < 60 {
        format!("{secs}s")
    } else if secs < 3600 {
        format!("{}m {:02}s", secs / 60, secs % 60)
    } else {
        format!("{}h {:02}m", secs / 3600, (secs % 3600) / 60)
    }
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
            step: None,
            addressee: format!("conv-{id}"),
            sender: "system".to_string(),
            text: text.to_string(),
            workspace: "ws".to_string(),
            status: "running".to_string(),
            kind: kind.to_string(),
            role: String::new(),
            name: name.to_string(),
            ticket: String::new(),
            work: None,
            sender_conversation: None,
        }
    }

    fn live_agent(agent_id: &str) -> AgentHandle {
        AgentHandle {
            agent_id: agent_id.to_string(),
            role: "worker".to_string(),
            role_name: None,
            workspace_path: "/ws".to_string(),
            workspace_name: "ws".to_string(),
            work: WorkUnit::Turn,
            started_at: Utc::now(),
            generation: 1,
            activity: None,
            activity_since: None,
        }
    }

    /// A live step joins its root row's group instead of forming a second one; the group carries
    /// the root conversation's label and can be stopped by its root row id.
    #[test]
    fn a_live_step_joins_its_root_rows_group() {
        let root = active_row(1, None, "chain", "", "draft it");
        let child = active_row(2, Some(1), "branch", "step-one", "do the step");
        let agent = live_agent("conv-2");

        let groups = build_groups(&[agent], &[], &[root, child]);

        assert_eq!(groups.len(), 1, "the chain is shown once");
        let group = &groups[0];
        assert_eq!(group.kind, GroupKind::Row);
        assert_eq!(group.key, "1");
        assert_eq!(group.label.as_deref(), Some("draft it"));
        assert!(
            group.run_lifetime,
            "a running chain carries the active mark"
        );
        assert_eq!(
            group.items.len(),
            1,
            "the live step is the group's only item"
        );
        assert!(matches!(group.items[0], DisplayItem::Agent(_)));
        assert_eq!(group_title(group), "draft it");
        assert_eq!(
            group_stop(group),
            Some((
                "Stop",
                StopTarget {
                    key: "1".to_string()
                }
            ))
        );
    }

    /// A live agent with no active row is a singleton keyed by its conversation id.
    #[test]
    fn a_live_agent_without_an_active_row_is_a_singleton() {
        let agent = live_agent("conv-live");

        let groups = build_groups(&[agent], &[], &[]);

        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].kind, GroupKind::Singleton);
        assert_eq!(groups[0].key, "conv-live");
        assert_eq!(groups[0].items.len(), 1);
        assert_eq!(
            group_stop(&groups[0]),
            Some((
                "Stop",
                StopTarget {
                    key: "conv-live".to_string()
                }
            ))
        );
    }

    /// A waiting row with no live agent still creates its group.
    #[test]
    fn a_queued_row_without_a_live_agent_is_shown() {
        let row = active_row(2, None, "chain", "", "wait for the step");

        let groups = build_groups(&[], &[], &[row]);

        assert_eq!(groups.len(), 1, "the waiting chain is shown");
        let group = &groups[0];
        assert_eq!(group.kind, GroupKind::Row);
        assert_eq!(group.key, "2");
        assert_eq!(group.label.as_deref(), Some("wait for the step"));
        assert!(group.run_lifetime);
        assert!(group.items.is_empty());
    }

    /// A run is labelled by its analysis mode, and a stage by its ticket and phase.
    #[test]
    fn row_groups_are_labelled_from_their_conversation() {
        let mut run = active_row(5, None, "run", "", "what changed?");
        run.work = Some(serde_json::json!({ "analysis": "deep" }));
        let mut stage = active_row(7, None, "stage", "", "task");
        stage.ticket = "proj-3".to_string();
        stage.work = Some(serde_json::json!({ "phase": "in_development" }));

        let groups = build_groups(&[], &[], &[run, stage]);

        let labels: Vec<Option<&str>> = groups.iter().map(|group| group.label.as_deref()).collect();
        assert!(labels.contains(&Some("Research")), "{labels:?}");
        assert!(
            labels.contains(&Some("[proj-3] in_development")),
            "{labels:?}"
        );
    }

    #[test]
    fn sender_label_names_user_system_and_resolved_conversation() {
        let mut row = active_row(1, None, "run", "", "task");
        row.sender = "user:admin".to_string();
        assert_eq!(sender_label(&row), "admin");

        row.sender = "system".to_string();
        assert_eq!(sender_label(&row), "system");

        row.sender = "conv-sender".to_string();
        assert_eq!(sender_label(&row), "conversation");

        row.sender_conversation = Some(crate::conversations::Conversation {
            id: "conv-sender".to_string(),
            kind: crate::conversations::Kind::Branch,
            role: String::new(),
            name: "feature".to_string(),
            workspace: "ws".to_string(),
            scope: String::new(),
            account: "admin".to_string(),
            ticket: String::new(),
            activity_at: String::new(),
        });
        assert_eq!(sender_label(&row), "branch `feature`");
    }
}
