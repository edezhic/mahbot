//! "Running Agents" dashboard page — a live view of every running agent and in-flight non-agent LLM
//! work, grouped by WORKSPACE, then by DIRECT PARENT INVOCATION.
//!
//! Read-only: it reads the in-memory registries and live transcript snapshots at render time, so it
//! reflects the unpersisted tail. The one durable input is the dispatched-job list its caller
//! re-reads on its own clock (`crate::jobs::active_jobs`); re-renders otherwise follow coalesced
//! runtime events.
//!
//! Each trace group renders one line derived from its newest step ([`trace_line`]); a group with no
//! text holds the line already on the card ([`visible_lines`]). Groups project the shared session
//! ledger, scoped to the CURRENT user turn; parallel tool execution is a history-derived
//! over-approximation. The instrumentation is purely observational. Tool arguments are shown
//! EXACTLY as passed, secrets included: the view is transient.
//!
//! The page renders no store query of its own: the only extra inputs are the managed-workspace map,
//! for the "(external)" marker, and that job list.

use std::collections::HashMap;
use std::collections::HashSet;

use crate::ChatRole;
use crate::agent::registry::{AgentHandle, NonAgentCallHandle};
use crate::gui::dialog;
use crate::gui::session_view::{
    MAX_TOOL_TOOLTIP_WIDTH, SessionEntry, ToolBlockView, ToolCallEntry, build_ledger, tool_block,
    truncate_at_boundary,
};
use crate::gui::theme;
use crate::gui::widgets;
use crate::work_unit::WorkUnit;
use chrono::{DateTime, Utc};

use iced::widget::{Column, Row, Space, button, column, container, mouse_area, row, text, tooltip};
use iced::{Alignment, Element, Length};

use iced_fonts::lucide;

use super::Message;

use crate::Workspace;

mod trace_line;

const MAX_PREVIOUS_GROUPS: usize = 5;

/// Maximum display length of an analyze/research header label, cut at a word or path boundary.
const MAX_GROUP_LABEL_CHARS: usize = 104;

/// Maximum width of a metric tooltip body.
const MAX_METRIC_TOOLTIP_WIDTH: f32 = 360.0;

/// What a stop action stops: a quick analysis round, a research run, one branch launch or one
/// `dispatch` chain; never rendered as text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum StopTarget {
    AnalyzeRound(String),
    Research(String),
    Launch(String),
    Chain(String),
}

/// Messages the page emits; the pending confirmation lives on the [`Dashboard`](super::Dashboard).
#[derive(Debug, Clone)]
pub(crate) enum RunningMessage {
    /// Stop pressed on a research-run or branch header; the target's key is never rendered.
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
    /// Re-read the dispatched jobs the page lists, with each one's latest recorded action.
    Tick,
    /// The jobs the tick read.
    Jobs(Vec<crate::jobs::ActiveJob>),
}

/// Render the live page. Its only self-emitted messages are the manual-stop flow and the card
/// toggle. `workspaces` only marks sections outside it; `expanded` is only read.
pub(crate) fn view(
    workspaces: &HashMap<String, Workspace>,
    pending_stop: Option<&StopTarget>,
    expanded: &HashSet<(String, u64)>,
    jobs: &[crate::jobs::ActiveJob],
) -> Element<'static, Message> {
    let agents = crate::agent::registry::AGENT_REGISTRY.list();
    let mut calls = crate::agent::registry::NON_AGENT_CALLS.list();
    // The command line's own call is the caller itself, not an agent or a job; `agents list`
    // skips it too.
    calls.retain(|call| call.kind != crate::agent::registry::COMMAND_LINE_CALL);

    // Workspace-first sections, each holding its groups sorted by kind; sections sort
    // alphabetically.
    let sections = build_sections(build_groups(&agents, &calls, jobs), workspaces);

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
enum DisplayItem {
    Agent(Box<AgentCard>),
    Call(CallRow),
    Job(Box<crate::jobs::ActiveJob>),
}

#[derive(Debug, Clone)]
struct AgentCard {
    handle: AgentHandle,
}

#[derive(Debug, Clone)]
struct CallRow {
    handle: NonAgentCallHandle,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum GroupKind {
    Ticket,
    AnalyzeRound,
    Research,
    Launch,
    Chain,
    Job,
    Singleton,
    Unattributed,
}

#[derive(Debug, Clone)]
struct DisplayGroup {
    kind: GroupKind,
    /// Group key (ticket id / round key / run key / launch agent id / chain id / workspace name).
    key: String,
    workspace: String,
    /// Human-readable header label, captured observationally. `None` degrades to a generic label,
    /// never a raw key.
    label: Option<String>,
    items: Vec<DisplayItem>,
    /// True for a whole-run operation: a research orchestrator or a running chain.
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
            GroupKind::Ticket => 0,
            GroupKind::AnalyzeRound => 1,
            GroupKind::Research => 2,
            GroupKind::Launch => 3,
            GroupKind::Chain => 4,
            GroupKind::Job => 5,
            GroupKind::Singleton => 6,
            GroupKind::Unattributed => 7,
        };
        (order, self.key.clone())
    }
}

/// Map a work unit to its display group kind.
fn parent_group_kind(work: &WorkUnit) -> GroupKind {
    match work {
        WorkUnit::Ticket { .. } => GroupKind::Ticket,
        WorkUnit::AnalyzeRound { .. } => GroupKind::AnalyzeRound,
        WorkUnit::Research { .. } => GroupKind::Research,
        WorkUnit::Launch { .. } => GroupKind::Launch,
        WorkUnit::Chain { .. } => GroupKind::Chain,
        WorkUnit::Turn => GroupKind::Singleton,
    }
}

/// Group agents, non-agent calls and dispatched jobs by DIRECT PARENT INVOCATION: tickets, analyze
/// rounds, research runs, branch launches, `dispatch` chains, workspace singletons and unattributed
/// calls. A chain's durable job row creates its Chain group — its task labels the group and marks
/// it active — so a chain waiting on a step (even across a restart) is shown, and a live step joins
/// the same group.
///
/// Identity is (kind, key) plus the workspace for tickets/analyze rounds/singletons, closing
/// cross-workspace collisions. Research, branch-launch and chain groups match on (kind, key) alone:
/// a run, launch or chain moves between workspaces, and its key is durable and unique, so the
/// group's displayed workspace resolves to the REAL one.
fn find_group(
    kind: GroupKind,
    key: &str,
    workspace: &str,
    groups: &mut Vec<DisplayGroup>,
) -> usize {
    let research = kind == GroupKind::Research;
    let workspace_agnostic = research || matches!(kind, GroupKind::Launch | GroupKind::Chain);
    if let Some(idx) = groups.iter().position(|g| {
        g.kind == kind && g.key == key && (workspace_agnostic || g.workspace == workspace)
    }) {
        if research && groups[idx].workspace == key && workspace != key {
            // The group shows the ephemeral per-run workspace; adopt the joining member's real one.
            groups[idx].workspace = workspace.to_string();
        }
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

/// Group one dispatched job: a chain's durable row supplies its Chain group's label and active
/// mark; any other job keeps its own card.
fn add_job_group(job: &crate::jobs::ActiveJob, groups: &mut Vec<DisplayGroup>) {
    if job.row.kind == crate::jobs::CHAIN_KIND {
        let idx = find_group(
            GroupKind::Chain,
            &job.row.id,
            &job.row.workspace_name,
            groups,
        );
        adopt_label(
            (!job.row.task.is_empty()).then_some(job.row.task.as_str()),
            &mut groups[idx],
        );
        groups[idx].run_lifetime = true;
        return;
    }
    let (kind, key) = job
        .row
        .ticket_id
        .as_deref()
        .map_or((GroupKind::Job, job.row.id.as_str()), |ticket| {
            (GroupKind::Ticket, ticket)
        });
    let idx = find_group(kind, key, &job.row.workspace_name, groups);
    groups[idx]
        .items
        .push(DisplayItem::Job(Box::new(job.clone())));
}

fn build_groups(
    agents: &[AgentHandle],
    calls: &[NonAgentCallHandle],
    jobs: &[crate::jobs::ActiveJob],
) -> Vec<DisplayGroup> {
    let mut groups: Vec<DisplayGroup> = Vec::new();

    for agent in agents {
        let workspace = agent.workspace_name.clone();
        if agent.work != WorkUnit::Turn {
            let idx = find_group(
                parent_group_kind(&agent.work),
                agent.work.key(),
                &workspace,
                &mut groups,
            );
            adopt_label(agent.work.label(), &mut groups[idx]);
            groups[idx]
                .items
                .push(DisplayItem::Agent(Box::new(AgentCard {
                    handle: agent.clone(),
                })));
        } else {
            // Workspace singleton; an empty name groups under the empty key.
            let idx = find_group(GroupKind::Singleton, &workspace, &workspace, &mut groups);
            groups[idx]
                .items
                .push(DisplayItem::Agent(Box::new(AgentCard {
                    handle: agent.clone(),
                })));
        }
    }

    for call in calls {
        let workspace = call.workspace.clone();
        if let Some(work) = &call.work {
            let idx = find_group(parent_group_kind(work), work.key(), &workspace, &mut groups);
            adopt_label(work.label(), &mut groups[idx]);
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
            let idx = find_group(GroupKind::Unattributed, &workspace, &workspace, &mut groups);
            groups[idx].items.push(DisplayItem::Call(CallRow {
                handle: call.clone(),
            }));
        }
    }

    // A `turn` dispatch whose conversation is already listed as a live agent is that agent, not a
    // second card beside it; a round keeps its card while its analysts run.
    let live: std::collections::HashSet<String> = agents
        .iter()
        .map(|handle| handle.agent_id.clone())
        .collect();
    for job in jobs.iter().filter(|job| !job.is_live_agent(&live)) {
        add_job_group(job, &mut groups);
    }

    groups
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

/// Resolve a group's header: the primary label plus an optional ticket id. Tickets render `[{id}]
/// {title}`; analyze/research groups the truncated question, never the raw key; other groups a
/// generic label.
fn group_title(group: &DisplayGroup) -> (String, Option<String>) {
    match &group.kind {
        GroupKind::Ticket => match &group.label {
            Some(title) => (title.clone(), Some(group.key.clone())),
            None => (group.key.clone(), None),
        },
        GroupKind::AnalyzeRound => (
            group.label.as_deref().map_or_else(
                || "Analyze round".to_string(),
                |l| truncate_at_boundary(l, MAX_GROUP_LABEL_CHARS),
            ),
            None,
        ),
        GroupKind::Research => (
            group.label.as_deref().map_or_else(
                || "Research run".to_string(),
                |l| truncate_at_boundary(l, MAX_GROUP_LABEL_CHARS),
            ),
            None,
        ),
        GroupKind::Launch => (
            group
                .label
                .as_deref()
                .map_or_else(|| "Launch".to_string(), str::to_string),
            None,
        ),
        GroupKind::Chain => (
            group.label.as_deref().map_or_else(
                || "Dispatch chain".to_string(),
                |l| truncate_at_boundary(l, MAX_GROUP_LABEL_CHARS),
            ),
            None,
        ),
        GroupKind::Singleton => ("Standalone".to_string(), None),
        GroupKind::Unattributed => ("Other LLM work".to_string(), None),
        GroupKind::Job => ("Dispatched job".to_string(), None),
    }
}

/// The manual stop a group header offers: the button label and its target. A job or ticket group
/// has none — a ticket's stage agents are stopped on the board; the key is carried by the message,
/// never rendered.
fn group_stop(group: &DisplayGroup) -> Option<(&'static str, StopTarget)> {
    match group.kind {
        GroupKind::AnalyzeRound => {
            Some(("Cancel run", StopTarget::AnalyzeRound(group.key.clone())))
        }
        GroupKind::Research => Some(("Cancel run", StopTarget::Research(group.key.clone()))),
        GroupKind::Launch => Some(("Stop launch", StopTarget::Launch(group.key.clone()))),
        GroupKind::Chain => Some(("Stop chain", StopTarget::Chain(group.key.clone()))),
        _ => None,
    }
}

/// Render one group: header then its cards/rows directly on the page background.
fn render_group(
    group: &DisplayGroup,
    expanded: &HashSet<(String, u64)>,
) -> Element<'static, RunningMessage> {
    let (title, id) = group_title(group);
    let mut header_parts: Vec<Element<'_, RunningMessage>> = Vec::new();
    // Ticket groups render one flat `[{id}] {title}` header; the id is never a separate element.
    let header = if group.kind == GroupKind::Ticket {
        match id {
            Some(id) => format!("[{id}] {title}"),
            None => title.clone(),
        }
    } else {
        title.clone()
    };
    header_parts.push(
        text(header)
            .size(theme::TEXT_12)
            .color(theme::TEXT_SECONDARY)
            .into(),
    );
    if group.run_lifetime {
        header_parts.push(
            text("run active")
                .size(theme::TEXT_11)
                .color(theme::TEXT_SECONDARY)
                .into(),
        );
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
            DisplayItem::Call(call) => {
                items = items.push(render_call_row(call));
            }
            DisplayItem::Job(job) => {
                items = items.push(render_job_row(job));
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
fn stop_confirm_dialog(target: &StopTarget) -> Element<'static, RunningMessage> {
    let (title, body, keep, confirm): (&str, &[&str], &str, &str) = match target {
        StopTarget::AnalyzeRound(_) => (
            "Cancel this analysis round?",
            &[
                "Confirming will:",
                "• stop all agents of this round — an in-flight tool or LLM call \
                 may finish, but no further work happens;\n\
                 • drop its result — nothing is delivered to the conversation that \
                 dispatched it;\n\
                 • remove the round permanently — it can never resume.",
            ],
            "Keep round",
            "Cancel run",
        ),
        StopTarget::Research(_) => (
            "Cancel this research run?",
            &[
                "Confirming will:",
                "• stop all agents of this run — an in-flight tool or LLM call \
                 may finish, but no further work happens;\n\
                 • stop the orchestrator — no more rounds, no report, and \
                 nothing is delivered to the Manager;\n\
                 • remove the run's temporary traces and its run folder — \
                 dispatching the cleanup agent while the orchestrator is still \
                 running, a direct sweep otherwise;\n\
                 • remove the run permanently — it can never resume.",
            ],
            "Keep run",
            "Cancel run",
        ),
        StopTarget::Chain(_) => (
            "Stop this chain?",
            &[
                "Confirming will:",
                "• stop the step running now — an in-flight tool or LLM call \
                 may finish, but nothing further is delivered;\n\
                 • drop the chain's remaining steps — no step's answer is \
                 delivered, and no step is replayed;\n\
                 • leave other chains untouched — a step another chain queued in \
                 the same conversation still runs.",
            ],
            "Keep chain",
            "Stop chain",
        ),
        StopTarget::Launch(_) => (
            "Stop this launch?",
            &[
                "Confirming will:",
                "• stop the launch — an in-flight tool or LLM call may finish, \
                 but no further work happens;\n\
                 • mark the branch as deliberately stopped — automatic recovery \
                 never restarts it;\n\
                 • drop the launch's pending messages — they are not replayed \
                 when the service restarts.",
            ],
            "Keep launch",
            "Stop launch",
        ),
    };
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

/// Fallback label for workspaces outside the managed set.
fn fallback_workspace_label(workspace: &str) -> String {
    if workspace.is_empty() {
        "workspace".to_string()
    } else {
        format!("{workspace} (external)")
    }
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
        fallback_workspace_label(name)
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
    // The branch this run continues, which neither the role token nor the custom name says: read
    // from the agent id, so a worker branch and a custom role's branch are told apart at a glance.
    let branch = crate::address::AgentAddress::parse(&h.agent_id)
        .and_then(|address| address.branch_identifier().map(str::to_string));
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
        first_row = first_row.push(
            text(format!("· {branch}"))
                .size(theme::TEXT_13)
                .color(theme::TEXT_SECONDARY),
        );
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
    text("clanking")
        .size(theme::TEXT_13)
        .color(theme::TEXT_SECONDARY)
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
                text(theme::format_compact_tokens(token_count))
                    .size(theme::TEXT_11)
                    .color(theme::TEXT_SECONDARY),
                render_metric_tooltip(format!("Session tokens: {token_count}")),
                tooltip::Position::Top,
            )
            .gap(theme::SPACE_4)
            .style(theme::tooltip_style),
        );
    }
    metrics = metrics.push(
        tooltip(
            text(elapsed.to_owned())
                .size(theme::TEXT_11)
                .color(theme::TEXT_SECONDARY),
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
            column = column.push(
                text(collapsed_calls_line(earlier))
                    .size(theme::TEXT_10)
                    .color(theme::TEXT_SECONDARY),
            );
        }
        for entry in newest.calls {
            column = column.push(tool_row(entry));
        }
    } else {
        column = column.push(
            text(collapsed_calls_line(&group.steps))
                .size(theme::TEXT_10)
                .color(theme::TEXT_SECONDARY),
        );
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
        text(reasoning.to_string())
            .size(theme::TEXT_11)
            .color(theme::TEXT_SECONDARY)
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

/// A real user turn boundary: a User message that is neither an injected tool-result image nor an
/// empty resume signal.
fn is_user_turn_boundary(entry: &SessionEntry) -> bool {
    matches!(entry, SessionEntry::Message { role: ChatRole::User, content, .. }
    if content.as_deref().is_some_and(|c| {
        !c.trim().is_empty() && !c.starts_with(crate::util::INJECTED_IMAGE_TAG)
    }))
}

/// The slice of the ledger belonging to the CURRENT user turn; with no boundary, all of it.
fn current_turn_entries(entries: &[SessionEntry]) -> &[SessionEntry] {
    let start = entries
        .iter()
        .rposition(is_user_turn_boundary)
        .map_or(0, |i| i + 1);
    &entries[start..]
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
        text(purpose)
            .size(theme::TEXT_12)
            .color(theme::TEXT_SECONDARY),
        Space::new().width(Length::Fill),
        text(elapsed)
            .size(theme::TEXT_11)
            .color(theme::TEXT_SECONDARY),
    ]
    .spacing(theme::SPACE_6)
    .align_y(Alignment::Center)
    .into()
}

/// One dispatched job: its kind, the latest tool call it recorded and its workspace — the record
/// `agents` `list` also shows for it.
fn render_job_row(job: &crate::jobs::ActiveJob) -> Element<'static, RunningMessage> {
    let latest = job.latest.as_ref().map_or_else(
        || "no call recorded yet".to_string(),
        crate::jobs::LatestCall::display,
    );
    row![
        lucide::zap::<iced::Theme, iced::Renderer>()
            .size(theme::TEXT_16)
            .color(theme::ACCENT),
        text(format!("{} — {}", job.label, latest))
            .size(theme::TEXT_12)
            .color(theme::TEXT_SECONDARY),
        Space::new().width(Length::Fill),
        text(job.row.workspace_name.clone())
            .size(theme::TEXT_11)
            .color(theme::TEXT_SECONDARY),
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

    fn chain_job(id: &str, task: &str) -> crate::jobs::ActiveJob {
        crate::jobs::ActiveJob {
            row: crate::jobs::JobRow {
                id: id.to_string(),
                kind: crate::jobs::CHAIN_KIND.to_string(),
                task: task.to_string(),
                workspace_name: "ws".to_string(),
                retry_count: 0,
                ticket_id: None,
                caller_agent_id: None,
                exec_dir: None,
                created_at: "2026-01-01T00:00:00+00:00".to_string(),
                updated_at: "2026-01-01T00:00:00+00:00".to_string(),
                status: crate::outcome::Outcome::Running.as_str().to_string(),
                user_name: crate::users::ADMIN_USER_NAME.to_string(),
                target_agent_id: String::new(),
                conversation_agent_id: String::new(),
            },
            conversations: Vec::new(),
            latest: None,
            label: "chain",
        }
    }

    fn chain_step_agent(agent_id: &str, chain_id: &str, task: &str) -> AgentHandle {
        AgentHandle {
            agent_id: agent_id.to_string(),
            role: "worker".to_string(),
            role_name: None,
            workspace_path: "/ws".to_string(),
            workspace_name: "ws".to_string(),
            work: WorkUnit::Chain {
                id: chain_id.to_string(),
                label: task.to_string(),
            },
            started_at: Utc::now(),
            generation: 1,
            activity: None,
            paused: false,
        }
    }

    /// A running chain is one Chain group: the durable row supplies its label and active mark, and
    /// the live step joins that group instead of forming a second one.
    #[test]
    fn a_running_chain_is_one_group_from_its_durable_row() {
        let job = chain_job("chain-1", "draft it");
        let agent = chain_step_agent("c-chain-1-1", "chain-1", "draft it");

        let groups = build_groups(&[agent], &[], &[job]);

        assert_eq!(groups.len(), 1, "the chain is shown once");
        let group = &groups[0];
        assert_eq!(group.kind, GroupKind::Chain);
        assert_eq!(group.key, "chain-1");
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
        assert_eq!(group_title(group), ("draft it".to_string(), None));
        assert_eq!(
            group_stop(group),
            Some(("Stop chain", StopTarget::Chain("chain-1".to_string())))
        );
    }

    /// A chain waiting on its next step across a restart has no live agent or in-process marker:
    /// its durable row alone still puts it in Running Agents as the Chain group.
    #[test]
    fn a_chain_waiting_on_a_step_is_one_group_from_its_durable_row() {
        let job = chain_job("chain-2", "wait for the step");

        let groups = build_groups(&[], &[], &[job]);

        assert_eq!(groups.len(), 1, "the waiting chain is shown");
        let group = &groups[0];
        assert_eq!(group.kind, GroupKind::Chain);
        assert_eq!(group.key, "chain-2");
        assert_eq!(group.label.as_deref(), Some("wait for the step"));
        assert!(group.run_lifetime);
        assert!(
            group.items.is_empty(),
            "no step is live, so the row is the whole group"
        );
        assert_eq!(group_title(group), ("wait for the step".to_string(), None));
        assert_eq!(
            group_stop(group),
            Some(("Stop chain", StopTarget::Chain("chain-2".to_string())))
        );
    }

    /// A dispatched job of any other kind keeps its own card in its own group.
    #[test]
    fn a_dispatched_job_keeps_its_card_and_group() {
        let mut job = chain_job("turn-1", "say it");
        job.row.kind = crate::jobs::TURN_KIND.to_string();
        job.label = "dispatched message";

        let groups = build_groups(&[], &[], &[job]);

        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].kind, GroupKind::Job);
        assert_eq!(groups[0].key, "turn-1");
        assert!(!groups[0].run_lifetime);
        assert_eq!(groups[0].items.len(), 1);
        assert!(matches!(groups[0].items[0], DisplayItem::Job(_)));
    }

    /// The durable chain row the page polls carries the chain's task, so a chain waiting on a step
    /// with no live agent reaches the page as the Chain group.
    #[tokio::test]
    async fn a_waiting_chain_row_reaches_the_page_from_the_store() {
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let chain = crate::launch::Chain {
            id: "waiting_chain".to_string(),
            task: "draft it".to_string(),
            user: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "cli".to_string(),
            workspace: "waiting_ws".to_string(),
            inherited: None,
            current: crate::launch::Step::worker(),
            step: 1,
            next: Vec::new(),
            suppressed: false,
        };
        crate::jobs::open_chain_record(&chain)
            .await
            .expect("the chain's row");
        let jobs = crate::jobs::active_jobs(&[])
            .await
            .expect("the active jobs")
            .jobs;
        let row = jobs
            .into_iter()
            .find(|job| job.row.id == chain.id)
            .expect("the waiting chain is listed");

        let groups = build_groups(&[], &[], &[row]);

        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].kind, GroupKind::Chain);
        assert_eq!(groups[0].label.as_deref(), Some("draft it"));
        assert!(groups[0].run_lifetime);
    }
}
