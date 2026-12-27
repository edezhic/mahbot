//! The `agents` tool: one surface onto every named agent — the async worker, a worker's branch, a
//! custom role, a workspace's Manager and another account's assistant.
//!
//! Four actions. `send` hands one message to one addressee (or starts an analysis run, or a chain);
//! `list` shows every active agent and queued/running message; `stop` ends unfinished work; `result`
//! reads a message's state and answer without waiting. Every message and every piece of work is one
//! `messages` row.
//!
//! The admin Assistant's tool also manages custom roles: `create_custom_role`,
//! `update_custom_role`, `list_custom_roles` and `delete_custom_role`. Those four are admin-only —
//! every other holder of this tool neither sees nor can call them.

use super::string_property;
use crate::agent::registry::AGENT_REGISTRY;
use crate::agent_messages::{self, AgentMessage, Status, is_admin_viewer};
use crate::conversations::{self, Conversation, Kind};
use crate::custom_role::CustomRoleBehavior;
use crate::db::{Connection, params};
use crate::tools::send::{self, Addressee, Analysis, SendPolicy};
use crate::util::format_elapsed;
use crate::util::json::{get_opt_str_strict, get_str};
use crate::{Tool, Workspace};
use anyhow::Result;
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

/// The tool's own name.
pub(crate) const NAME: &str = "agents";

/// Where the accepted fields are listed: the shared `reference` tool's `agents` detail.
const REFERENCE_HINT: &str = "call `reference` with `tool: \"agents\"` for every action and field";

/// One action of the tool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AgentsAction {
    Send,
    List,
    Stop,
    Result,
    CreateCustomRole,
    UpdateCustomRole,
    ListCustomRoles,
    DeleteCustomRole,
}

impl AgentsAction {
    const ALL: [Self; 8] = [
        Self::Send,
        Self::List,
        Self::Stop,
        Self::Result,
        Self::CreateCustomRole,
        Self::UpdateCustomRole,
        Self::ListCustomRoles,
        Self::DeleteCustomRole,
    ];

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Send => "send",
            Self::List => "list",
            Self::Stop => "stop",
            Self::Result => "result",
            Self::CreateCustomRole => "create_custom_role",
            Self::UpdateCustomRole => "update_custom_role",
            Self::ListCustomRoles => "list_custom_roles",
            Self::DeleteCustomRole => "delete_custom_role",
        }
    }

    pub(crate) fn parse(value: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|action| action.as_str() == value)
    }
}

/// One kind a custom role's grant may name: a send addressee, an analysis mode, or one of the watch
/// actions. The grammar is the shared `tool:kind` one, and a kind may carry its own colon
/// (`send:branch`), so one entry states exactly the reach the holder is granted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AgentsKind {
    Research,
    ResearchQuick,
    ResearchDeep,
    SendBranch,
    SendManager,
    SendRole,
    Stop,
    Result,
    /// Legacy only: holding `agents` always includes `list`, so it is not grantable.
    List,
}

impl AgentsKind {
    /// Every canonical grantable kind with its spelling, in interface order — the first entry is
    /// the narrowest (one quick research round), which is what a bare `agents` entry is built as
    /// and displayed as: `grants::held_kinds` and [`AgentsTool::granted`] both read it, so display
    /// and construction agree. The owner's own assistant (`send:assistant`) and the guest handover
    /// are absent: neither is ever grantable. One table the parse, the offered vocabulary and the
    /// accepted vocabulary all read.
    const CANONICAL: &[(&str, Self)] = &[
        ("research:quick", Self::ResearchQuick),
        ("research:deep", Self::ResearchDeep),
        ("research", Self::Research),
        ("send:branch", Self::SendBranch),
        ("send:manager", Self::SendManager),
        ("send:role", Self::SendRole),
        ("stop", Self::Stop),
        ("result", Self::Result),
    ];

    /// The spellings a stored grant may still name although the tool no longer offers them: `list`
    /// is unconditional for every holder, and the old `dispatch:*` / `message` spellings map to the
    /// send kinds they granted.
    const LEGACY: &[(&str, Self)] = &[
        ("list", Self::List),
        ("dispatch:worker", Self::SendBranch),
        ("dispatch:worker_branch", Self::SendBranch),
        ("dispatch:manager", Self::SendManager),
        ("dispatch:role", Self::SendRole),
        ("message", Self::SendBranch),
    ];

    /// Every canonical grantable kind, in interface order — the admin Assistant's kinds.
    pub(crate) fn canonical_kinds() -> Vec<Self> {
        Self::CANONICAL.iter().map(|(_, kind)| *kind).collect()
    }

    /// The canonical spellings, in interface order — the vocabulary a bare entry takes its first
    /// kind from and the editor offers.
    pub(crate) fn canonical_spellings() -> Vec<&'static str> {
        Self::CANONICAL
            .iter()
            .map(|(spelling, _)| *spelling)
            .collect()
    }

    /// The legacy spellings only: accepted from a stored grant, no longer offered.
    pub(crate) fn legacy_spellings() -> Vec<&'static str> {
        Self::LEGACY.iter().map(|(spelling, _)| *spelling).collect()
    }

    /// Every spelling a stored grant may name, legacy included, in interface order: the canonical
    /// kinds then the legacy spellings, so the vocabulary a grant is validated against is exactly
    /// the one [`Self::parse`] reads.
    pub(crate) fn accepted_spellings() -> Vec<&'static str> {
        Self::CANONICAL
            .iter()
            .chain(Self::LEGACY)
            .map(|(spelling, _)| *spelling)
            .collect()
    }

    pub(crate) fn parse(value: &str) -> Option<Self> {
        Self::CANONICAL
            .iter()
            .chain(Self::LEGACY)
            .find(|(spelling, _)| *spelling == value)
            .map(|(_, kind)| *kind)
    }
}

/// The `agents` tool.
pub struct AgentsTool {
    /// The kinds this holder holds: they decide the send addresses, the analysis modes and the
    /// watch actions.
    kinds: Vec<AgentsKind>,
    /// The actions this holder may run, in interface order.
    actions: Vec<AgentsAction>,
}

impl AgentsTool {
    fn from_kinds(kinds: &[AgentsKind]) -> Self {
        let mut actions = Vec::new();
        if kinds.iter().any(|kind| {
            matches!(
                kind,
                AgentsKind::SendBranch
                    | AgentsKind::SendManager
                    | AgentsKind::SendRole
                    | AgentsKind::Research
                    | AgentsKind::ResearchQuick
                    | AgentsKind::ResearchDeep
            )
        }) {
            actions.push(AgentsAction::Send);
        }
        // Every holder may list: it is read-only and filtered to the holder's own work.
        actions.push(AgentsAction::List);
        if kinds.contains(&AgentsKind::Stop) {
            actions.push(AgentsAction::Stop);
        }
        if kinds.contains(&AgentsKind::Result) {
            actions.push(AgentsAction::Result);
        }
        Self {
            kinds: kinds.to_vec(),
            actions,
        }
    }

    /// The admin Assistant's extra actions: custom-role management.
    const ADMIN_ACTIONS: [AgentsAction; 4] = [
        AgentsAction::CreateCustomRole,
        AgentsAction::UpdateCustomRole,
        AgentsAction::ListCustomRoles,
        AgentsAction::DeleteCustomRole,
    ];

    /// The owner's Assistant and its command-line twin: every action, every addressee.
    #[must_use]
    pub fn admin() -> Self {
        let mut tool = Self::from_kinds(&AgentsKind::canonical_kinds());
        tool.actions.extend(Self::ADMIN_ACTIONS);
        tool
    }

    /// The Engineer: a worker branch, a research round and its result.
    #[must_use]
    pub fn engineer() -> Self {
        Self::from_kinds(&[
            AgentsKind::SendBranch,
            AgentsKind::Research,
            AgentsKind::Result,
        ])
    }

    /// The Manager: every send address it may use, a research round, stop and result. A manager
    /// conversation does not address a manager, so `send:manager` is not offered.
    #[must_use]
    pub fn manager() -> Self {
        Self::from_kinds(&[
            AgentsKind::SendBranch,
            AgentsKind::SendRole,
            AgentsKind::Research,
            AgentsKind::Stop,
            AgentsKind::Result,
        ])
    }

    /// The Maintainer: a research round and the stop that ends one.
    #[must_use]
    pub fn maintainer() -> Self {
        Self::from_kinds(&[AgentsKind::Research, AgentsKind::Stop])
    }

    /// A guest's Assistant: `list` over its own account's work, and nothing else.
    #[must_use]
    pub fn guest() -> Self {
        Self::from_kinds(&[])
    }

    /// A custom role: the granted kinds, plus `list` that every holder has.
    #[must_use]
    pub fn granted(kinds: &[AgentsKind]) -> Self {
        Self::from_kinds(kinds)
    }

    /// The Telegram `/agents` reply for a control-plane caller: the admin sees every agent working
    /// right now, a guest only its own account's work. The rows carry no internal ids.
    pub async fn telegram_listing_for_account(user_name: &str, is_admin: bool) -> Result<String> {
        let viewer = crate::targets::resolve(&crate::targets::Target::Assistant {
            account: user_name.to_string(),
        })
        .await?;
        let tool = if is_admin {
            Self::admin()
        } else {
            Self::guest()
        };
        let listing = tool.active_listing(&viewer).await?;
        let managed_workspaces: HashSet<String> = crate::users::managed_workspaces()
            .await?
            .into_iter()
            .map(|workspace| workspace.name)
            .collect();
        Ok(render_telegram_listing(
            &listing,
            &managed_workspaces,
            Utc::now(),
        ))
    }

    fn actions(&self) -> Vec<&'static str> {
        self.actions.iter().map(|action| action.as_str()).collect()
    }

    /// Whether this holder is the admin Assistant that manages custom roles.
    fn manages_custom_roles(&self) -> bool {
        self.actions.contains(&AgentsAction::CreateCustomRole)
    }

    /// The send surface this holder's kinds give it.
    fn send_policy(&self) -> SendPolicy {
        let owner_surface = self.manages_custom_roles();
        let addressees = if owner_surface {
            Addressee::OFFERED.to_vec()
        } else {
            let mut addressees = Vec::new();
            for kind in &self.kinds {
                let addressee = match kind {
                    AgentsKind::SendBranch => Some(Addressee::Branch),
                    AgentsKind::SendManager => Some(Addressee::Manager),
                    AgentsKind::SendRole => Some(Addressee::Role),
                    _ => None,
                };
                if let Some(addressee) = addressee
                    && !addressees.contains(&addressee)
                {
                    addressees.push(addressee);
                }
            }
            addressees
        };
        let mut analyses = Vec::new();
        for kind in &self.kinds {
            match kind {
                AgentsKind::Research => {
                    for analysis in Analysis::ALL {
                        if !analyses.contains(&analysis) {
                            analyses.push(analysis);
                        }
                    }
                }
                AgentsKind::ResearchQuick => {
                    if !analyses.contains(&Analysis::Quick) {
                        analyses.push(Analysis::Quick);
                    }
                }
                AgentsKind::ResearchDeep if !analyses.contains(&Analysis::Deep) => {
                    analyses.push(Analysis::Deep);
                }
                _ => {}
            }
        }
        analyses.sort_by_key(|analysis| {
            Analysis::ALL
                .iter()
                .position(|held| held == analysis)
                .unwrap_or(usize::MAX)
        });
        SendPolicy {
            addressees,
            analyses,
            owner_surface,
        }
    }

    fn action_of(&self, args: &Value) -> Result<AgentsAction> {
        let spelled = get_str(args, "action")?.trim();
        let Some(action) = AgentsAction::parse(spelled) else {
            return Err(super::refuse_choice("action", spelled, &self.actions()));
        };
        anyhow::ensure!(
            self.actions.contains(&action),
            "usage: this holder may not run `{spelled}` — it holds {}",
            self.actions().join(", ")
        );
        Ok(action)
    }

    /// The conversation whose view this call takes: the tool's own conversation, or the admin
    /// Assistant for a command-line or control-plane call. A confined holder with no caller
    /// identity is refused (fail-closed) rather than escalated to the admin.
    async fn viewer(&self) -> Result<Conversation> {
        if let Some(conv) = crate::agent::tool_conversation() {
            return Ok(conv);
        }
        let account = crate::agent::tool_user_name();
        if account.is_empty() {
            anyhow::ensure!(
                self.manages_custom_roles(),
                "usage: this holder has no caller identity — the call is refused"
            );
            return crate::targets::resolve(&crate::targets::Target::Assistant {
                account: crate::users::ADMIN_USER_NAME.to_string(),
            })
            .await;
        }
        crate::targets::resolve(&crate::targets::Target::Assistant { account }).await
    }

    /// `list` — every agent working right now that this viewer may see.
    async fn list(&self) -> Result<String> {
        let viewer = self.viewer().await?;
        let listing = self.active_listing(&viewer).await?;
        Ok(render_tool_listing(&listing, Utc::now()))
    }

    /// The live agents this viewer may see, one entry per live agent handle. Engine-driven code
    /// conversations (`stage`, `run`, `chain`) are not agents, and queued work with no live handle
    /// is not working, so neither is listed. Each entry carries the newest running row of its
    /// conversation as its representative message id.
    async fn active_listing(&self, viewer: &Conversation) -> Result<Vec<ListingEntry>> {
        let conn = &crate::session::store().conn;
        let mut running_rows: HashMap<String, i64> = HashMap::new();
        let rows = conn
            .query(
                "SELECT id, addressee FROM messages WHERE status = 'running' ORDER BY id",
                params![],
            )
            .await?;
        for row in rows {
            let id: i64 = row.get(0)?;
            let addressee: String = row.get(1)?;
            running_rows.insert(addressee, id);
        }
        let mut entries: Vec<ListingEntry> = Vec::new();
        for handle in AGENT_REGISTRY.list() {
            let conversation = conversations::get(conn, &handle.agent_id).await?;
            if conversation
                .as_ref()
                .is_some_and(|conversation| conversation.kind.is_code())
            {
                continue;
            }
            if !agent_messages::any_row_visible(conn, viewer, &handle.agent_id).await? {
                continue;
            }
            let ticket = conversation
                .as_ref()
                .map(|conversation| conversation.ticket.as_str())
                .filter(|ticket| !ticket.is_empty())
                .map(str::to_string)
                .or_else(|| handle.work.ticket_id().map(str::to_string));
            let workspace = handle.workspace_name.clone();
            entries.push(ListingEntry {
                row_id: running_rows.get(&handle.agent_id).copied(),
                conversation_id: handle.agent_id.clone(),
                role: handle
                    .role_name
                    .as_deref()
                    .unwrap_or(&handle.role)
                    .to_string(),
                branch: conversation.as_ref().and_then(branch_of),
                workspace,
                workspace_path: handle.workspace_path.clone(),
                activity: crate::agent::live_state::action_label(&handle),
                started_at: handle.started_at,
                ticket,
            });
        }
        entries.sort_by(|a, b| {
            a.workspace
                .cmp(&b.workspace)
                .then_with(|| a.role.cmp(&b.role))
                .then_with(|| a.conversation_id.cmp(&b.conversation_id))
        });
        Ok(entries)
    }

    /// `stop` — end unfinished work by row id or by branch/role name.
    async fn stop(&self, args: &Value) -> Result<String> {
        let viewer = self.viewer().await?;
        let job_id = job_id_argument(args)?;
        let name = name_argument(args)?;
        anyhow::ensure!(
            job_id.is_some() || name.is_some(),
            "usage: `stop` needs `{}` or `{}`",
            send::JOB_ID_ARG,
            send::AGENT_ARG
        );
        anyhow::ensure!(
            !(job_id.is_some() && name.is_some()),
            "usage: `stop` names either `{}` or `{}`, not both",
            send::JOB_ID_ARG,
            send::AGENT_ARG
        );
        if let Some(raw) = job_id {
            return stop_row(&viewer, &raw).await;
        }
        stop_named(&viewer, name.as_deref().unwrap_or_default()).await
    }

    /// `result` — a message's state and answer, never waiting.
    async fn result(&self, args: &Value) -> Result<String> {
        let viewer = self.viewer().await?;
        let job_id = job_id_argument(args)?;
        let name = name_argument(args)?;
        anyhow::ensure!(
            job_id.is_some() || name.is_some(),
            "usage: `result` needs `{}` or `{}`",
            send::JOB_ID_ARG,
            send::AGENT_ARG
        );
        anyhow::ensure!(
            !(job_id.is_some() && name.is_some()),
            "usage: `result` names either `{}` or `{}`, not both",
            send::JOB_ID_ARG,
            send::AGENT_ARG
        );
        if let Some(raw) = job_id {
            return result_row(&viewer, &raw).await;
        }
        result_named(&viewer, name.as_deref().unwrap_or_default()).await
    }

    /// Create a custom role from a prompt.
    async fn exec_create_custom_role(&self, args: &Value) -> Result<String> {
        let name = get_str(args, "name")?;
        let prompt = get_str(args, "prompt")?;
        let tools = optional_tools(args)?.unwrap_or_default();
        let behavior = read_behavior(args)?.unwrap_or(CustomRoleBehavior::Continuous);
        crate::custom_role::create(name, prompt, &tools, behavior).await?;
        Ok(format!(
            "Created custom role '{name}' (behaviour: {}) with tools: {}.",
            behavior.as_str(),
            format_tools(&tools)
        ))
    }

    async fn exec_update_custom_role(&self, args: &Value) -> Result<String> {
        let name = get_str(args, "name")?;
        let prompt = super::get_opt_str_strict(args, "prompt")?;
        let tools = optional_tools(args)?;
        let behavior = read_behavior(args)?;
        anyhow::ensure!(
            prompt.is_some() || tools.is_some() || behavior.is_some(),
            "usage: update_custom_role needs at least one of `prompt`, `tools` or `behavior` to \
             change"
        );
        crate::custom_role::update(name, prompt, tools.as_deref(), behavior).await?;
        Ok(format!("Updated custom role '{name}'."))
    }

    async fn exec_list_custom_roles(&self) -> Result<String> {
        let roles = crate::custom_role::list().await?;
        if roles.is_empty() {
            return Ok("No custom roles are defined.".to_string());
        }
        Ok(roles
            .iter()
            .map(|role| {
                format!(
                    "{} — behaviour: {}, tools: {}\n  prompt: {}",
                    role.name,
                    role.behavior.as_str(),
                    format_tools(&role.tools),
                    role.prompt
                )
            })
            .collect::<Vec<_>>()
            .join("\n"))
    }

    /// Delete a custom role: stop its unfinished work, signal its live turns, delete its
    /// conversations, mark its automations removed, drop the record, and tell the admin Assistant.
    async fn exec_delete_custom_role(&self, args: &Value) -> Result<String> {
        let name = get_str(args, "name")?;
        crate::custom_role::validate_name(name)?;
        let stage_notice = staffed_stage_notice(name).await;
        crate::custom_role::delete(name, &stage_notice).await?;
        Ok(format!(
            "Deleted custom role '{name}'. Its work was stopped, its automations can no longer wake \
             anyone, and the owner was notified through the assistant."
        ))
    }

    /// One `if`/`then` clause per action the holder has: the arguments that action cannot run
    /// without. `list` needs nothing beyond the action, so it states no clause.
    fn action_requirements(&self, schema: &Value) -> Vec<Value> {
        let declared = |field: &str| schema["properties"].get(field).is_some();
        let policy = self.send_policy();
        let mut clauses: Vec<Value> = Vec::new();
        for action in &self.actions {
            let then = match action {
                AgentsAction::Send => {
                    let mut choices = Vec::new();
                    if !policy.addressees.is_empty() && declared(send::ADDRESSEE_ARG) {
                        choices.push(json!({ "required": [send::ADDRESSEE_ARG] }));
                    }
                    if !policy.analyses.is_empty() && declared(send::ANALYSIS_ARG) {
                        choices.push(json!({ "required": [send::ANALYSIS_ARG] }));
                    }
                    let mut then = json!({ "required": [send::MESSAGE_ARG] });
                    if !choices.is_empty() {
                        then["anyOf"] = Value::Array(choices);
                    }
                    then
                }
                AgentsAction::Stop | AgentsAction::Result => json!({
                    "anyOf": [
                        { "required": [send::JOB_ID_ARG] },
                        { "required": [send::AGENT_ARG] }
                    ]
                }),
                AgentsAction::CreateCustomRole => json!({ "required": ["name", "prompt"] }),
                AgentsAction::UpdateCustomRole | AgentsAction::DeleteCustomRole => {
                    json!({ "required": ["name"] })
                }
                AgentsAction::List | AgentsAction::ListCustomRoles => continue,
            };
            clauses.push(json!({
                "if": {
                    "properties": { "action": { "const": action.as_str() } },
                    "required": ["action"]
                },
                "then": then
            }));
        }
        clauses
    }
}

/// The `tools` name list of a custom role: absent yields `None`; else an array of strings.
fn optional_tools(args: &Value) -> Result<Option<Vec<String>>> {
    match args.get("tools") {
        None | Some(Value::Null) => Ok(None),
        Some(_) => Ok(Some(super::get_str_array(args, "tools")?)),
    }
}

/// The `behavior` field: absent yields `None`; else `continuous` or `one_off`.
fn read_behavior(args: &Value) -> Result<Option<CustomRoleBehavior>> {
    match super::get_opt_str_strict(args, "behavior")? {
        None => Ok(None),
        Some(value) => Ok(Some(CustomRoleBehavior::parse(value)?)),
    }
}

/// Render a role's tool subset for a human.
fn format_tools(tools: &[String]) -> String {
    let described = crate::tools::grants::describe_all(tools);
    if described.is_empty() {
        "none".to_string()
    } else {
        described.join(", ")
    }
}

fn job_id_argument(args: &Value) -> Result<Option<String>> {
    Ok(get_opt_str_strict(args, send::JOB_ID_ARG)?
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string))
}

fn name_argument(args: &Value) -> Result<Option<String>> {
    for key in [send::AGENT_ARG, send::BRANCH_ARG, send::NAME_ARG] {
        if let Some(value) = get_opt_str_strict(args, key)? {
            let trimmed = value.trim();
            if !trimmed.is_empty() {
                return Ok(Some(trimmed.to_string()));
            }
        }
    }
    Ok(None)
}

/// The stages (workspace profile slots) staffed by `name`, comma-joined.
async fn staffed_stage_notice(name: &str) -> String {
    let Ok(workspaces) = crate::workspace::store().list().await else {
        return String::new();
    };
    let mut stages: Vec<&'static str> = Vec::new();
    for ws in workspaces {
        let Ok(profile) = crate::workspace_profile::Profile::resolve(ws.profile.as_deref()) else {
            continue;
        };
        for slot in crate::workspace_profile::Slot::ALL {
            if matches!(
                profile.staffing(slot),
                crate::workspace_profile::Staffing::Custom(staffed) if staffed == name
            ) && !stages.contains(&slot.token())
            {
                stages.push(slot.token());
            }
        }
    }
    stages.join(", ")
}

/// Refuse a stop of a row nobody's: the admin may stop any row (including a `system` board row —
/// a stage row or a slot row); everyone else may not stop a board row, a stage or slot row, or a
/// user's message.
async fn stop_permission(
    tx: &crate::db::TxGuard<'_>,
    viewer: &Conversation,
    row: &AgentMessage,
) -> Result<()> {
    if is_admin_viewer(viewer) {
        return Ok(());
    }
    if agent_messages::is_system(&row.sender) {
        anyhow::bail!("usage: a board row is nobody's to stop");
    }
    if agent_messages::sender_user(&row.sender).is_some() {
        anyhow::bail!("usage: a user's message may be stopped only by the admin assistant");
    }
    if let Some(addressee) = conversations::get_tx(tx, &row.addressee).await?
        && matches!(addressee.kind, Kind::Stage | Kind::StageSlot)
    {
        anyhow::bail!("usage: a stage or slot row may be stopped only by the admin assistant");
    }
    Ok(())
}

/// Find a branch, role-branch or custom role by its name (or a conversation by its id).
async fn resolve_named_conversation(conn: &Connection, name: &str) -> Result<Option<Conversation>> {
    if let Some(conv) = conversations::get(conn, name).await? {
        return Ok(Some(conv));
    }
    let rows = conn
        .query(
            "SELECT id FROM conversations WHERE name = ?1 AND kind IN ('branch', 'role-branch') \
             ORDER BY id LIMIT 1",
            params![name],
        )
        .await?;
    if let Some(row) = rows.first() {
        let id: String = row.get(0)?;
        return conversations::get(conn, &id).await;
    }
    let rows = conn
        .query(
            "SELECT id FROM conversations WHERE role = ?1 AND kind = 'role' ORDER BY id LIMIT 1",
            params![name],
        )
        .await?;
    if let Some(row) = rows.first() {
        let id: String = row.get(0)?;
        return conversations::get(conn, &id).await;
    }
    Ok(None)
}

/// What stopping one row by id produced.
enum RowStop {
    NotFound,
    Finished,
    Stopped {
        addressee: String,
        stopped: Vec<String>,
    },
}

async fn stop_row(viewer: &Conversation, raw_id: &str) -> Result<String> {
    let id = agent_messages::parse_row_id(raw_id)?;
    let conn = &crate::session::store().conn;
    let viewer = viewer.clone();
    let outcome = crate::db::write_tx(conn, move |tx| {
        let viewer = viewer.clone();
        Box::pin(async move {
            let Some(row) = agent_messages::get_tx(tx, id).await? else {
                return Ok::<RowStop, anyhow::Error>(RowStop::NotFound);
            };
            if !agent_messages::visible_to_tx(tx, &viewer, &row).await? {
                return Ok(RowStop::NotFound);
            }
            stop_permission(tx, &viewer, &row).await?;
            if row.status.is_terminal() {
                anyhow::bail!(
                    "usage: message `{id}` is already {} — a finished message cannot be stopped",
                    row.status.as_str()
                );
            }
            let stopped = agent_messages::stop_row_tx(tx, id, Some("stopped by a caller")).await?;
            if stopped.is_empty() {
                return Ok(RowStop::Finished);
            }
            Ok(RowStop::Stopped {
                addressee: row.addressee,
                stopped,
            })
        })
    })
    .await?;
    match outcome {
        RowStop::NotFound => Ok(format!("Not found: no message with id `{id}`.")),
        RowStop::Finished => Ok(format!(
            "Message `{id}` finished before it could be stopped."
        )),
        RowStop::Stopped { addressee, stopped } => {
            crate::agent_messages::settle_cleanups().await;
            crate::agent_messages::signal_stopped(&stopped);
            Ok(format!(
                "Stopped message `{id}` addressed to `{addressee}`."
            ))
        }
    }
}

/// The refusal for a one-off custom role named as a branch or role: its runs are transient
/// conversations, so no record is reachable by the name alone.
async fn one_off_role_hint(name: &str, read_by: &str) -> Result<Option<String>> {
    let one_off = crate::custom_role::get(name)
        .await?
        .is_some_and(|role| role.behavior == crate::custom_role::CustomRoleBehavior::OneOff);
    Ok(one_off.then(|| {
        format!(
            "`{name}` is a one-off custom role: each send starts its own run — {read_by} one by \
             its message id (`agents {read_by} --job-id <id>`)."
        )
    }))
}

/// What stopping a named conversation's work produced.
enum NamedStop {
    Nothing,
    /// Unfinished work exists but none of it may be stopped by this caller.
    NoneStoppable,
    NotFound,
    Stopped {
        count: u64,
        stopped: Vec<String>,
    },
}

async fn stop_named(viewer: &Conversation, name: &str) -> Result<String> {
    let conn = &crate::session::store().conn;
    let Some(conversation) = resolve_named_conversation(conn, name).await? else {
        if let Some(hint) = one_off_role_hint(name, "stop").await? {
            return Ok(hint);
        }
        return Ok(format!(
            "Not found: no branch or custom role named `{name}`."
        ));
    };
    anyhow::ensure!(
        matches!(
            conversation.kind,
            Kind::Branch | Kind::Role | Kind::RoleBranch
        ),
        "usage: `{name}` is a {} conversation — `stop` ends a branch or a custom role, not a {}",
        conversation.kind.as_str(),
        conversation.kind.as_str()
    );
    let viewer = viewer.clone();
    let id = conversation.id.clone();
    let outcome = crate::db::write_tx(conn, move |tx| {
        let viewer = viewer.clone();
        let id = id.clone();
        Box::pin(async move {
            let admin = is_admin_viewer(&viewer);
            let ids = tx
                .query(
                    "SELECT id FROM messages \
                     WHERE (addressee = ?1 OR sender = ?1) AND status IN ('queued', 'running') \
                     ORDER BY id",
                    params![id.as_str()],
                )
                .await?;
            let mut rows = Vec::new();
            for row in &ids {
                let row_id: i64 = row.get(0)?;
                if let Some(message) = agent_messages::get_tx(tx, row_id).await? {
                    rows.push(message);
                }
            }
            // Per-row visibility and permission: a non-admin stops only the rows it may see and
            // stop (a board row or a user's message stays the admin's alone); a row it may not
            // stop is skipped, not a refusal of the whole stop.
            let mut stoppable = Vec::new();
            let mut visible_any = admin;
            for row in &rows {
                if !admin && !agent_messages::visible_to_tx(tx, &viewer, row).await? {
                    continue;
                }
                visible_any = true;
                if stop_permission(tx, &viewer, row).await.is_err() {
                    continue;
                }
                stoppable.push(row.id);
            }
            if stoppable.is_empty() {
                // A caller that sees none of the conversation's unfinished work and owns none of
                // its rows learns only "not found" — existence is not leaked.
                if !admin
                    && !visible_any
                    && !agent_messages::owns_conversation_tx(tx, &viewer, &id).await?
                {
                    return Ok::<NamedStop, anyhow::Error>(NamedStop::NotFound);
                }
                return Ok(if rows.is_empty() {
                    NamedStop::Nothing
                } else {
                    NamedStop::NoneStoppable
                });
            }
            let mut count = 0u64;
            let mut stopped = Vec::new();
            for row_id in stoppable {
                let convs =
                    agent_messages::stop_row_tx(tx, row_id, Some("stopped by a caller")).await?;
                if !convs.is_empty() {
                    count += 1;
                    agent_messages::extend_distinct(&mut stopped, convs);
                }
            }
            Ok(NamedStop::Stopped { count, stopped })
        })
    })
    .await?;
    match outcome {
        NamedStop::Nothing => Ok(format!("Nothing to stop: `{name}` has no unfinished work.")),
        NamedStop::NoneStoppable => Ok(format!(
            "Nothing to stop: none of `{name}`'s unfinished work may be stopped by this caller."
        )),
        NamedStop::NotFound => Ok(format!(
            "Not found: no branch or custom role named `{name}`."
        )),
        NamedStop::Stopped { count, stopped } => {
            crate::agent_messages::settle_cleanups().await;
            crate::agent_messages::signal_stopped(&stopped);
            Ok(format!(
                "Stopped {count} unfinished message(s) of `{name}`."
            ))
        }
    }
}

async fn result_row(viewer: &Conversation, raw_id: &str) -> Result<String> {
    let id = agent_messages::parse_row_id(raw_id)?;
    let conn = &crate::session::store().conn;
    let Some(row) = agent_messages::get(conn, id).await? else {
        return Ok(format!("Not found: no message with id `{id}`."));
    };
    if !agent_messages::visible_to(conn, viewer, &row).await? {
        return Ok(format!("Not found: no message with id `{id}`."));
    }
    Ok(describe_row(&row))
}

async fn result_named(viewer: &Conversation, name: &str) -> Result<String> {
    let conn = &crate::session::store().conn;
    let Some(conversation) = resolve_named_conversation(conn, name).await? else {
        if let Some(hint) = one_off_role_hint(name, "result").await? {
            return Ok(hint);
        }
        return Ok(format!(
            "Not found: no branch or custom role named `{name}`."
        ));
    };
    let Some(row) = agent_messages::last_finished_for(conn, &conversation.id).await? else {
        return Ok(format!("`{name}` has no finished work yet."));
    };
    if !agent_messages::visible_to(conn, viewer, &row).await? {
        return Ok(format!(
            "Not found: no branch or custom role named `{name}`."
        ));
    }
    Ok(describe_last(name, row.status, row.answer, row.reason))
}

fn describe_row(row: &AgentMessage) -> String {
    let settled = row
        .finished_at
        .as_deref()
        .unwrap_or(&row.updated_at)
        .to_string();
    match row.status {
        Status::Queued => format!(
            "Message `{}` is queued (created {}).",
            row.id, row.created_at
        ),
        Status::Running => {
            format!(
                "Message `{}` is running (created {}).",
                row.id, row.created_at
            )
        }
        Status::Done => {
            let answer = crate::chat::row_answer_text(row);
            let answer = answer.trim();
            if answer.is_empty() {
                format!(
                    "Message `{}` finished without an answer (settled {settled}).",
                    row.id
                )
            } else {
                format!(
                    "Message `{}` finished with an answer (settled {settled}):\n\n{answer}",
                    row.id
                )
            }
        }
        Status::Failed => {
            let reason = row.reason.as_deref().unwrap_or("").trim();
            let reason = if reason.is_empty() {
                String::new()
            } else {
                format!(" — {reason}")
            };
            format!(
                "Message `{id}` failed (settled {settled}).{reason}",
                id = row.id
            )
        }
        Status::Stopped => {
            let reason = row.reason.as_deref().unwrap_or("").trim();
            let reason = if reason.is_empty() {
                String::new()
            } else {
                format!(" — {reason}")
            };
            format!(
                "Message `{}` was stopped (settled {settled}).{reason}",
                row.id
            )
        }
    }
}

#[expect(clippy::needless_pass_by_value)]
fn describe_last(
    name: &str,
    status: Status,
    answer: Option<String>,
    reason: Option<String>,
) -> String {
    match status {
        Status::Done => {
            let answer = answer.as_deref().unwrap_or("").trim();
            if answer.is_empty() {
                format!("`{name}` finished without an answer.")
            } else {
                format!("`{name}` finished with an answer:\n\n{answer}")
            }
        }
        Status::Failed => {
            let reason = reason.as_deref().unwrap_or("").trim();
            if reason.is_empty() {
                format!("`{name}` failed.")
            } else {
                format!("`{name}` failed — {reason}")
            }
        }
        Status::Stopped => {
            let reason = reason.as_deref().unwrap_or("").trim();
            if reason.is_empty() {
                format!("`{name}` was stopped.")
            } else {
                format!("`{name}` was stopped — {reason}")
            }
        }
        Status::Queued | Status::Running => format!("`{name}` has no finished work yet."),
    }
}

/// One live agent of the active listing — the tool's `list` text and the Telegram `/agents` reply
/// render the same agents in their own ways.
struct ListingEntry {
    /// The newest running row of the agent's conversation, for `stop --job-id`.
    row_id: Option<i64>,
    conversation_id: String,
    role: String,
    branch: Option<String>,
    /// The workspace name the tool listing prints.
    workspace: String,
    /// The workspace's filesystem path, the Telegram listing's fallback scope.
    workspace_path: String,
    activity: String,
    started_at: DateTime<Utc>,
    ticket: Option<String>,
}

fn branch_of(conv: &Conversation) -> Option<String> {
    matches!(conv.kind, Kind::Branch | Kind::RoleBranch)
        .then(|| conv.name.clone())
        .filter(|name| !name.is_empty())
}

/// One tool-listing line: identity, workspace, working time and current activity.
fn render_agent_line(entry: &ListingEntry, now: DateTime<Utc>) -> String {
    let mut line = format!("- {}", entry.role);
    if let Some(branch) = &entry.branch {
        let _ = write!(line, " [{branch}]");
    }
    let workspace = if entry.workspace.is_empty() {
        "?"
    } else {
        entry.workspace.as_str()
    };
    let elapsed = format_elapsed(now, entry.started_at);
    let _ = write!(line, " in {workspace} — running for {elapsed}");
    let activity = entry.activity.trim();
    if !activity.is_empty() {
        let _ = write!(line, " ({activity})");
    }
    line
}

fn render_tool_listing(entries: &[ListingEntry], now: DateTime<Utc>) -> String {
    if entries.is_empty() {
        return "No active agents.".to_string();
    }
    let count = entries.len();
    let mut lines = vec![format!("Active agents ({count}):")];
    for entry in entries {
        let mut line = render_agent_line(entry, now);
        if let Some(ticket) = &entry.ticket {
            let _ = write!(line, " [ticket {ticket}]");
        }
        if let Some(row_id) = entry.row_id {
            let _ = write!(line, " row {row_id}");
        }
        let conversation_id = &entry.conversation_id;
        let _ = write!(line, " id {conversation_id}");
        lines.push(line);
    }
    lines.join("\n")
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

const TELEGRAM_NO_TOOL: &str = "clanking";

impl ListingEntry {
    /// The Telegram listing's scope: a personal workspace shows its user, a managed workspace its
    /// ticket (or its name without one), and anything else its path; `?` when nothing is known.
    fn telegram_scope(&self, managed: bool) -> String {
        if let Some(user) =
            crate::users::personal_user_name(&self.workspace).filter(|user| !user.is_empty())
        {
            return user.to_string();
        }
        if managed {
            if let Some(ticket) = self.ticket.as_deref().filter(|ticket| !ticket.is_empty()) {
                return ticket.to_string();
            }
            if !self.workspace.is_empty() {
                return self.workspace.clone();
            }
        }
        if !self.workspace_path.is_empty() {
            return self.workspace_path.clone();
        }
        if !self.workspace.is_empty() {
            return self.workspace.clone();
        }
        "?".to_string()
    }
}

fn render_telegram_listing(
    entries: &[ListingEntry],
    managed_workspaces: &HashSet<String>,
    now: DateTime<Utc>,
) -> String {
    if entries.is_empty() {
        return "No active agents.".to_string();
    }
    let mut lines = Vec::with_capacity(entries.len());
    for entry in entries {
        let mut line = match telegram_role_icon(&entry.role) {
            Some(icon) => icon.to_string(),
            None => entry.role.clone(),
        };
        if let Some(branch) = &entry.branch {
            let _ = write!(line, " {branch}");
        }
        let scope = entry.telegram_scope(managed_workspaces.contains(&entry.workspace));
        let elapsed = format_elapsed(now, entry.started_at);
        let activity = entry.activity.trim();
        let tool = if activity.is_empty() || activity == crate::agent::live_state::WORKING {
            TELEGRAM_NO_TOOL
        } else {
            activity
        };
        let _ = write!(line, " for {scope} ({elapsed}) - {tool}");
        lines.push(line);
    }
    lines.join("\n")
}

#[async_trait]
impl Tool for AgentsTool {
    fn name(&self) -> &'static str {
        NAME
    }

    /// A send goes into the calling turn's conversation.
    fn runs_as_a_check(&self) -> bool {
        false
    }

    /// The owner's Assistant is told about the custom-role actions it alone manages; every other
    /// holder reads the shared description without them.
    fn description(&self) -> String {
        let mut body = crate::prompt::load_prompt("tool/agents.md");
        if self.manages_custom_roles() {
            body.push_str("\n\n");
            body.push_str(crate::prompt::load_prompt("tool/agents_custom_roles.md").trim_end());
        }
        crate::tools::tool_reference::standing(NAME, &body)
    }

    #[expect(clippy::too_many_lines)] // one tool schema, declared once
    fn parameters_schema(&self) -> Value {
        let policy = self.send_policy();
        let has_send = self.actions.contains(&AgentsAction::Send);
        let has_watch = self
            .actions
            .iter()
            .any(|action| matches!(action, AgentsAction::Stop | AgentsAction::Result));
        let mut properties = serde_json::Map::new();
        let mut description = String::from(
            "`send` hands one message to an addressee (or starts an analysis run, or a chain); \
             `list` shows the agents working right now, one line per live agent with how long it \
             has been working; `stop` ends unfinished work; `result` reads a message's state and \
             answer.",
        );
        if self.manages_custom_roles() {
            description.push_str(
                " As the owner's assistant you also manage custom roles: `create_custom_role` \
                 needs `name` and `prompt`; `update_custom_role` changes `prompt`, `tools` or \
                 `behavior`; `list_custom_roles` lists them; `delete_custom_role` removes one.",
            );
        }
        properties.insert(
            "action".to_string(),
            json!({
                "type": "string",
                "enum": self.actions(),
                "description": description
            }),
        );
        if has_send {
            properties.insert(
                send::MESSAGE_ARG.to_string(),
                string_property(
                    "The message: self-contained, because the addressee sees this text and \
                     nothing of your conversation.",
                ),
            );
            if !policy.addressees.is_empty() {
                properties.insert(
                    send::ADDRESSEE_ARG.to_string(),
                    json!({
                        "type": "string",
                        "enum": policy.addressees.iter().map(|a| a.as_str()).collect::<Vec<_>>(),
                        "description": "Who receives it: `assistant` (an account's own assistant, \
                         `name` = the account), `branch` (a worker branch, named by `branch` or \
                         generated), `manager` (a managed workspace's Manager, named by \
                         `workspace`) or `role` (a custom role named by `name`, optionally its own \
                         `branch`)."
                    }),
                );
            }
            if !policy.analyses.is_empty() {
                properties.insert(
                    send::ANALYSIS_ARG.to_string(),
                    json!({
                        "type": "string",
                        "enum": policy.analyses.iter().map(|analysis| analysis.as_str()).collect::<Vec<_>>(),
                        "description": "Start an analysis run instead of addressing a conversation: \
                         `quick` answers the question directly in one round from two analysts' \
                         findings consolidated by a synthesis pass, `deep` a multi-round \
                         investigation."
                    }),
                );
            }
            if policy
                .addressees
                .iter()
                .any(|a| matches!(a, Addressee::Branch | Addressee::Role))
            {
                properties.insert(
                    send::BRANCH_ARG.to_string(),
                    string_property(
                        "The branch of a `branch` address (omit for a generated name), or the \
                         named branch of a `role`.",
                    ),
                );
            }
            if self.manages_custom_roles()
                || policy
                    .addressees
                    .iter()
                    .any(|a| matches!(a, Addressee::Role | Addressee::Assistant))
            {
                properties.insert(
                    send::NAME_ARG.to_string(),
                    string_property(
                        "(send) The custom role of a `role` address, or the account of an \
                         `assistant` address (omit for your own).",
                    ),
                );
            }
            if policy
                .addressees
                .iter()
                .any(|a| matches!(a, Addressee::Branch | Addressee::Manager | Addressee::Role))
                || policy.analyses.contains(&Analysis::Quick)
            {
                properties.insert(
                    send::WORKSPACE_ARG.to_string(),
                    string_property(
                        "The folder the work runs in: a managed workspace's name (for `manager` \
                         required; for `branch`/`role` only from inside it), `personal:<user>`, or \
                         an absolute directory path. Omit for your own workspace; a `deep` analysis \
                         refuses it.",
                    ),
                );
            }
            if policy.owner_surface {
                properties.insert(
                    send::FOR_ARG.to_string(),
                    json!({
                        "type": ["object", "string"],
                        "description": crate::prompt::load_prompt("tool/agents_for_schema.md").trim(),
                    }),
                );
                properties.insert(
                    send::EXTRACT_ARG.to_string(),
                    json!({
                        "type": ["object", "string"],
                        "description": crate::prompt::load_prompt("tool/agents_extract_schema.md").trim(),
                    }),
                );
            }
            if !policy.addressees.is_empty() {
                properties.insert(
                    send::IS_REQUEST_ARG.to_string(),
                    json!({
                        "type": "boolean",
                        "description": "Whether you await an answer (default true)."
                    }),
                );
            }
        }
        if has_watch {
            properties.insert(
                send::AGENT_ARG.to_string(),
                string_property(
                    "(stop / result) The branch name or the custom role name, as `list` shows it.",
                ),
            );
            properties.insert(
                send::JOB_ID_ARG.to_string(),
                string_property("(stop / result) The message id a send's acknowledgement printed."),
            );
        }
        if self.manages_custom_roles() {
            let custom_note = "(create_custom_role / update_custom_role / delete_custom_role) The \
                               custom role's name.";
            let description = match properties.get("name").and_then(|p| p.get("description")) {
                Some(Value::String(existing)) => format!("{existing} {custom_note}"),
                _ => custom_note.to_string(),
            };
            properties.insert("name".to_string(), string_property(description));
            properties.insert(
                "prompt".to_string(),
                string_property(
                    "(create_custom_role / update_custom_role) The role's whole definition — \
                     everything it is told besides the folder it works in.",
                ),
            );
            properties.insert(
                "tools".to_string(),
                json!({
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "(create_custom_role / update_custom_role) The tools it may use: a catalogue tool name, optionally `name:kind`, or `custom:<script>` for one script in your `shared` folder (one entry per script). An empty array clears them."
                }),
            );
            properties.insert(
                "behavior".to_string(),
                json!({
                    "type": "string",
                    "enum": ["continuous", "one_off"],
                    "description": "(create_custom_role / update_custom_role) Its launch behaviour."
                }),
            );
        }
        let mut schema = super::tool_params_schema(&Value::Object(properties), &["action"]);
        let clauses = self.action_requirements(&schema);
        if !clauses.is_empty() {
            schema["allOf"] = Value::Array(clauses);
        }
        schema
    }

    /// A listing, a run's findings and an answer are cut only by the engines that bound them.
    fn preserve_full_output(&self) -> bool {
        true
    }

    async fn execute(&self, ws: &Workspace, args: Value) -> Result<String> {
        let action = self.action_of(&args)?;
        super::refuse_unknown_fields(&self.parameters_schema(), &args, REFERENCE_HINT)?;
        match action {
            AgentsAction::Send => {
                let request = send::parse_request(&args, self.manages_custom_roles())?;
                send::execute(&self.send_policy(), &request, ws).await
            }
            AgentsAction::List => self.list().await,
            AgentsAction::Stop => self.stop(&args).await,
            AgentsAction::Result => self.result(&args).await,
            AgentsAction::CreateCustomRole => self.exec_create_custom_role(&args).await,
            AgentsAction::UpdateCustomRole => self.exec_update_custom_role(&args).await,
            AgentsAction::ListCustomRoles => self.exec_list_custom_roles().await,
            AgentsAction::DeleteCustomRole => self.exec_delete_custom_role(&args).await,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::CURRENT_TOOL_CONVERSATION;
    use crate::agent_messages::NewMessage;
    use crate::conversations::{self, Kind, NewConversation};
    use crate::targets::{self, Target};
    use crate::util::test::temp_workspace;
    use std::collections::HashSet;

    fn actions(tool: &AgentsTool) -> Vec<String> {
        tool.parameters_schema()["properties"]["action"]["enum"]
            .as_array()
            .expect("the action enum")
            .iter()
            .map(|value| value.as_str().expect("a string").to_string())
            .collect()
    }

    async fn assistant(name: &str) -> Conversation {
        targets::resolve(&Target::Assistant {
            account: name.to_string(),
        })
        .await
        .expect("the assistant conversation")
    }

    async fn run_as<T>(conv: &Conversation, future: impl std::future::Future<Output = T>) -> T {
        CURRENT_TOOL_CONVERSATION
            .scope(Some(conv.clone()), future)
            .await
    }

    /// Insert a queued row without waking its addressee, so a test's fixture never starts a loop.
    async fn seed_row(addressee: &str, sender: &str, text: &str, workspace: &str) -> i64 {
        let conn = &crate::session::store().conn;
        let tx = conn.begin_tx().await.unwrap();
        let msg = NewMessage::new(addressee, sender, text).workspace(workspace);
        let id = agent_messages::insert_tx(&tx, &msg)
            .await
            .unwrap()
            .expect("the row is inserted");
        tx.commit().await.unwrap();
        id
    }

    async fn set_running(id: i64) {
        crate::session::store()
            .conn
            .execute(
                "UPDATE messages SET status = 'running' WHERE id = ?1",
                params![id],
            )
            .await
            .unwrap();
    }

    #[test]
    fn every_holder_gets_list_and_only_its_own_actions() {
        assert_eq!(
            actions(&AgentsTool::admin()),
            [
                "send",
                "list",
                "stop",
                "result",
                "create_custom_role",
                "update_custom_role",
                "list_custom_roles",
                "delete_custom_role",
            ]
        );
        assert_eq!(actions(&AgentsTool::guest()), ["list"]);
        assert_eq!(actions(&AgentsTool::engineer()), ["send", "list", "result"]);
        assert_eq!(
            actions(&AgentsTool::manager()),
            ["send", "list", "stop", "result"]
        );
        assert_eq!(actions(&AgentsTool::maintainer()), ["send", "list", "stop"]);
        assert_eq!(
            actions(&AgentsTool::granted(&[AgentsKind::ResearchQuick])),
            ["send", "list"]
        );
        assert_eq!(
            actions(&AgentsTool::granted(&[
                AgentsKind::SendBranch,
                AgentsKind::Stop
            ])),
            ["send", "list", "stop"]
        );
    }

    #[test]
    fn custom_role_actions_are_the_admin_assistants_alone() {
        let admin = actions(&AgentsTool::admin());
        for custom in [
            "create_custom_role",
            "update_custom_role",
            "list_custom_roles",
            "delete_custom_role",
        ] {
            assert!(admin.iter().any(|action| action == custom));
        }
        for tool in [
            AgentsTool::guest(),
            AgentsTool::engineer(),
            AgentsTool::manager(),
            AgentsTool::maintainer(),
            AgentsTool::granted(&[AgentsKind::SendBranch, AgentsKind::Research]),
        ] {
            let held = actions(&tool);
            assert!(
                held.iter()
                    .all(|action| !action.ends_with("_role") && !action.ends_with("_roles")),
                "{held:?}"
            );
        }
    }

    #[test]
    fn the_schema_offers_only_the_granted_addresses_and_analyses() {
        let props = |tool: &AgentsTool| -> Value { tool.parameters_schema()["properties"].clone() };
        let admin = props(&AgentsTool::admin());
        assert_eq!(
            admin["addressee"]["enum"],
            json!(["assistant", "branch", "manager", "role"])
        );
        assert_eq!(admin["analysis"]["enum"], json!(["quick", "deep"]));
        assert!(admin.get("for").is_some());
        assert!(admin.get("extract").is_some());
        assert!(admin.get("deliver").is_none());

        let deep = props(&AgentsTool::granted(&[AgentsKind::ResearchDeep]));
        assert_eq!(deep["analysis"]["enum"], json!(["deep"]));
        assert!(deep.get("addressee").is_none());
        assert!(deep.get("for").is_none());

        let branch = props(&AgentsTool::granted(&[AgentsKind::SendBranch]));
        assert_eq!(branch["addressee"]["enum"], json!(["branch"]));
        assert!(branch.get("analysis").is_none());

        let guest = props(&AgentsTool::guest());
        assert!(guest.get("message").is_none());
        assert!(guest.get("addressee").is_none());
        assert!(guest.get("agent").is_none());
    }

    #[test]
    fn a_grant_vocabulary_accepts_the_new_and_the_legacy_spellings() {
        assert_eq!(
            AgentsKind::parse("send:branch"),
            Some(AgentsKind::SendBranch)
        );
        assert_eq!(
            AgentsKind::parse("dispatch:worker"),
            Some(AgentsKind::SendBranch)
        );
        assert_eq!(
            AgentsKind::parse("dispatch:worker_branch"),
            Some(AgentsKind::SendBranch)
        );
        assert_eq!(AgentsKind::parse("message"), Some(AgentsKind::SendBranch));
        assert_eq!(
            AgentsKind::parse("dispatch:manager"),
            Some(AgentsKind::SendManager)
        );
        assert_eq!(
            AgentsKind::parse("dispatch:role"),
            Some(AgentsKind::SendRole)
        );
        assert_eq!(AgentsKind::parse("dispatch:assistant"), None);
        assert_eq!(AgentsKind::parse("dispatch:guest"), None);
        assert_eq!(AgentsKind::parse("send:assistant"), None);
        assert_eq!(AgentsKind::parse("send:guest"), None);
        assert_eq!(AgentsKind::parse("list"), Some(AgentsKind::List));
        assert_eq!(
            AgentsKind::parse("research:quick"),
            Some(AgentsKind::ResearchQuick)
        );
    }

    #[tokio::test]
    async fn send_creates_a_branch_and_returns_a_row_id() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let (_dir, temp) = temp_workspace(&[]);
        // A paused managed workspace holds the branch's row queued while the test inspects it.
        let ws = crate::util::test::create_test_workspace(&temp.path, "ws_send_branch_probe").await;
        crate::workspace::store()
            .set_paused(&ws.name, true)
            .await
            .expect("pause the workspace");
        let caller = assistant("admin").await;
        let tool = AgentsTool::admin();
        let answer = run_as(&caller, tool.execute(
            &ws,
            json!({ "action": "send", "addressee": "branch", "branch": "send-branch-probe", "message": "do it" }),
        ))
        .await
        .expect("the send answers");
        let id: i64 = answer
            .split("message id ")
            .nth(1)
            .and_then(|rest| rest.trim_end_matches('.').parse().ok())
            .expect("the acknowledgement names the message id");
        let conn = &crate::session::store().conn;
        let row = agent_messages::get(conn, id)
            .await
            .unwrap()
            .expect("the row");
        assert_eq!(row.sender, caller.id);
        assert_eq!(row.text, "do it");
        assert!(row.is_request);
        assert_eq!(row.status, Status::Queued);
        let target = conversations::get(conn, &row.addressee)
            .await
            .unwrap()
            .expect("the branch");
        assert_eq!(target.kind, Kind::Branch);
        assert_eq!(target.name, "send-branch-probe");

        // The row is readable by id and stoppable; a new send works at once.
        let result = run_as(
            &caller,
            tool.execute(
                &ws,
                json!({
                    "action": "result", "job_id": id.to_string()
                }),
            ),
        )
        .await
        .unwrap();
        assert!(result.contains("queued"), "{result}");
        let stopped = run_as(
            &caller,
            tool.execute(
                &ws,
                json!({
                    "action": "stop", "job_id": id.to_string()
                }),
            ),
        )
        .await
        .unwrap();
        assert!(stopped.contains("Stopped"), "{stopped}");
        let row = agent_messages::get(conn, id).await.unwrap().unwrap();
        assert_eq!(row.status, Status::Stopped);
        let again = run_as(
            &caller,
            tool.execute(
                &ws,
                json!({
                    "action": "send", "addressee": "branch", "branch": "send-branch-probe", "message": "again"
                }),
            ),
        )
        .await
        .unwrap();
        assert!(again.contains("message id"), "{again}");
    }

    #[tokio::test]
    async fn analysis_starts_a_run_conversation_and_refuses_extra_arguments() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let (_dir, ws) = temp_workspace(&[]);
        let caller = assistant("admin").await;
        let tool = AgentsTool::admin();
        let answer = run_as(
            &caller,
            tool.execute(
                &ws,
                json!({
                    "action": "send", "analysis": "quick", "message": "what changed?"
                }),
            ),
        )
        .await
        .expect("the run starts");
        assert!(answer.contains("run id"), "{answer}");
        let id: i64 = answer
            .split("message id ")
            .nth(1)
            .and_then(|rest| rest.trim_end_matches('.').parse().ok())
            .expect("the row id");
        let conn = &crate::session::store().conn;
        let row = agent_messages::get(conn, id).await.unwrap().unwrap();
        let run = conversations::get(conn, &row.addressee)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(run.kind, Kind::Run);
        assert_eq!(agent_messages::work_analysis(&row.work), Some("quick"));
        assert_eq!(run.role, "assistant");

        let refused = run_as(
            &caller,
            tool.execute(
                &ws,
                json!({
                    "action": "send", "analysis": "quick", "addressee": "branch", "message": "q"
                }),
            ),
        )
        .await;
        assert!(refused.is_err());
        let refused = run_as(&caller, tool.execute(&ws, json!({
            "action": "send", "analysis": "deep", "workspace": ws.path.clone(), "message": "q"
        }))).await;
        assert!(refused.is_err());
    }

    #[tokio::test]
    async fn for_starts_a_chain_conversation_and_its_plan() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let (_dir, ws) = temp_workspace(&[]);
        let caller = assistant("admin").await;
        let tool = AgentsTool::admin();
        let answer = run_as(
            &caller,
            tool.execute(
                &ws,
                json!({
                    "action": "send",
                    "addressee": "branch",
                    "branch": "chain-first-probe",
                    "message": "carry it",
                    "for": { "addressee": "branch", "branch": "chain-second-probe" }
                }),
            ),
        )
        .await
        .expect("the chain starts");
        assert!(answer.contains("chain of 2 steps"), "{answer}");
        let id: i64 = answer
            .split("message id ")
            .nth(1)
            .and_then(|rest| rest.trim_end_matches('.').parse().ok())
            .expect("the row id");
        let conn = &crate::session::store().conn;
        let row = agent_messages::get(conn, id).await.unwrap().unwrap();
        let chain = conversations::get(conn, &row.addressee)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(chain.kind, Kind::Chain);
        let plan = crate::agent::chain_engine::ChainPlan::from_work(&row.work).expect("a plan");
        assert_eq!(plan.steps.len(), 2);
        assert_eq!(plan.steps[0].branch.as_deref(), Some("chain-first-probe"));
        assert_eq!(plan.steps[1].branch.as_deref(), Some("chain-second-probe"));
    }

    #[tokio::test]
    async fn a_guest_assistant_cannot_send_to_a_manager_and_a_granted_role_can() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let (_dir, ws) = temp_workspace(&[]);
        let managed_dir = tempfile::tempdir().unwrap();
        let managed = crate::util::test::create_test_workspace(
            &crate::stored_workspace_path(managed_dir.path()).to_string_lossy(),
            "ws_manager_probe",
        )
        .await;
        let tool = AgentsTool::admin();
        let guest = assistant("guest_manager_probe").await;
        let refused = run_as(&guest, tool.execute(&ws, json!({
            "action": "send", "addressee": "manager", "workspace": managed.name, "message": "hi"
        })))
        .await;
        assert!(
            refused.is_err(),
            "a guest assistant does not address the manager"
        );

        crate::custom_role::create(
            "probe_role_manager",
            "p",
            &["agents:send:manager".to_string()],
            CustomRoleBehavior::Continuous,
        )
        .await
        .unwrap();
        let role = targets::resolve(&Target::Role {
            role: "probe_role_manager".to_string(),
            branch: None,
            workspace: "personal:admin".to_string(),
            account: "admin".to_string(),
        })
        .await
        .unwrap();
        let sent = run_as(&role, tool.execute(&ws, json!({
            "action": "send", "addressee": "manager", "workspace": managed.name, "message": "hi"
        })))
        .await
        .expect("a role holding the grant addresses the manager");
        assert!(sent.contains("message id"), "{sent}");
    }

    #[tokio::test]
    async fn stop_by_name_stops_unfinished_rows_and_refuses_a_finished_one() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let (_dir, ws) = temp_workspace(&[]);
        let caller = assistant("admin").await;
        let tool = AgentsTool::admin();
        let conn = &crate::session::store().conn;
        let branch = targets::resolve(&Target::Branch {
            branch: "stop-name-probe".to_string(),
            workspace: ws.name.clone(),
            account: "admin".to_string(),
            generated: false,
        })
        .await
        .unwrap();
        let id = seed_row(&branch.id, &caller.id, "work", &ws.name).await;
        let stopped = run_as(
            &caller,
            tool.execute(
                &ws,
                json!({
                    "action": "stop", "agent": "stop-name-probe"
                }),
            ),
        )
        .await
        .unwrap();
        assert!(stopped.contains("Stopped 1"), "{stopped}");
        let row = agent_messages::get(conn, id).await.unwrap().unwrap();
        assert_eq!(row.status, Status::Stopped);

        let refused = run_as(
            &caller,
            tool.execute(
                &ws,
                json!({
                    "action": "stop", "job_id": id.to_string()
                }),
            ),
        )
        .await;
        assert!(refused.is_err(), "a finished row cannot be stopped");
    }

    #[tokio::test]
    async fn stop_by_name_stops_only_the_rows_the_caller_may_see() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let (_dir, ws) = temp_workspace(&[]);
        let conn = &crate::session::store().conn;
        let branch = targets::resolve(&Target::Branch {
            branch: "stop-owned-probe".to_string(),
            workspace: ws.name.clone(),
            account: "admin".to_string(),
            generated: false,
        })
        .await
        .unwrap();
        let manager = targets::resolve(&Target::Manager {
            workspace: ws.name.clone(),
        })
        .await
        .unwrap();
        let other = assistant("stop_other_asker").await;
        let mine = seed_row(&branch.id, &manager.id, "my work", &ws.name).await;
        let theirs = seed_row(&branch.id, &other.id, "their work", &ws.name).await;

        // A caller owning nothing of the branch learns only "not found".
        let stranger = assistant("stop_stranger_probe").await;
        let hidden = run_as(
            &stranger,
            AgentsTool::granted(&[AgentsKind::Stop]).execute(
                &ws,
                json!({ "action": "stop", "agent": "stop-owned-probe" }),
            ),
        )
        .await
        .unwrap();
        assert!(hidden.contains("Not found"), "{hidden}");

        // The manager stops its own request and leaves the other conversation's row alone.
        let stopped = run_as(
            &manager,
            AgentsTool::manager().execute(
                &ws,
                json!({ "action": "stop", "agent": "stop-owned-probe" }),
            ),
        )
        .await
        .unwrap();
        assert!(stopped.contains("Stopped 1"), "{stopped}");
        let mine_row = agent_messages::get(conn, mine).await.unwrap().unwrap();
        assert_eq!(mine_row.status, Status::Stopped);
        let theirs_row = agent_messages::get(conn, theirs).await.unwrap().unwrap();
        assert_eq!(theirs_row.status, Status::Queued);
    }

    #[tokio::test]
    async fn result_by_name_explains_a_one_off_custom_role() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let (_dir, ws) = temp_workspace(&[]);
        crate::custom_role::create("probe_one_off_role", "p", &[], CustomRoleBehavior::OneOff)
            .await
            .unwrap();
        let caller = assistant("admin").await;
        let answer = run_as(
            &caller,
            AgentsTool::admin().execute(
                &ws,
                json!({ "action": "result", "agent": "probe_one_off_role" }),
            ),
        )
        .await
        .unwrap();
        assert!(answer.contains("one-off custom role"), "{answer}");
        assert!(answer.contains("--job-id"), "{answer}");
    }

    #[tokio::test]
    async fn result_by_name_reads_the_last_finished_answer() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let (_dir, ws) = temp_workspace(&[]);
        let caller = assistant("admin").await;
        let tool = AgentsTool::admin();
        let conn = &crate::session::store().conn;
        let branch = targets::resolve(&Target::Branch {
            branch: "result-name-probe".to_string(),
            workspace: ws.name.clone(),
            account: "admin".to_string(),
            generated: false,
        })
        .await
        .unwrap();
        let id = seed_row(&branch.id, &caller.id, "work", &ws.name).await;
        let tx = conn.begin_tx().await.unwrap();
        tx.execute(
            "UPDATE messages SET status = 'done', answer = 'the answer' WHERE id = ?1",
            params![id],
        )
        .await
        .unwrap();
        tx.commit().await.unwrap();
        let result = run_as(
            &caller,
            tool.execute(
                &ws,
                json!({
                    "action": "result", "agent": "result-name-probe"
                }),
            ),
        )
        .await
        .unwrap();
        assert!(result.contains("the answer"), "{result}");
    }

    #[tokio::test]
    async fn a_user_row_may_be_stopped_only_by_the_admin_assistant() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let (_dir, ws) = temp_workspace(&[]);
        let guest = assistant("guest_stop_probe").await;
        let admin = assistant("admin").await;
        let id = seed_row(
            &guest.id,
            &agent_messages::user_sender("guest_stop_probe"),
            "hello",
            &ws.name,
        )
        .await;
        let tool = AgentsTool::granted(&[AgentsKind::Stop]);
        let refused = run_as(
            &guest,
            tool.execute(
                &ws,
                json!({
                    "action": "stop", "job_id": id.to_string()
                }),
            ),
        )
        .await;
        let err = refused
            .expect_err("a user row is the admin's alone")
            .to_string();
        assert!(err.contains("admin assistant"), "{err}");

        let admin_tool = AgentsTool::admin();
        let stopped = run_as(
            &admin,
            admin_tool.execute(
                &ws,
                json!({
                    "action": "stop", "job_id": id.to_string()
                }),
            ),
        )
        .await
        .unwrap();
        assert!(stopped.contains("Stopped"), "{stopped}");
    }

    #[tokio::test]
    async fn a_board_row_is_stopped_only_by_the_admin() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let (_dir, ws) = temp_workspace(&[]);
        let admin = assistant("admin").await;
        let branch = targets::resolve(&Target::Branch {
            branch: "board-row-probe".to_string(),
            workspace: ws.name.clone(),
            account: "admin".to_string(),
            generated: false,
        })
        .await
        .unwrap();
        let id = seed_row(&branch.id, agent_messages::SYSTEM, "notice", &ws.name).await;
        // A holder that is not the admin cannot see a board row: one "not found".
        crate::custom_role::create("probe_role_board", "p", &[], CustomRoleBehavior::Continuous)
            .await
            .unwrap();
        let holder = targets::resolve(&Target::Role {
            role: "probe_role_board".to_string(),
            branch: None,
            workspace: "personal:admin".to_string(),
            account: "admin".to_string(),
        })
        .await
        .unwrap();
        let hidden = run_as(
            &holder,
            AgentsTool::granted(&[AgentsKind::Stop])
                .execute(&ws, json!({ "action": "stop", "job_id": id.to_string() })),
        )
        .await
        .unwrap();
        assert!(hidden.contains("Not found"), "{hidden}");
        // The admin may stop a board row (a stage row or a slot row).
        let stopped = run_as(
            &admin,
            AgentsTool::admin().execute(&ws, json!({ "action": "stop", "job_id": id.to_string() })),
        )
        .await
        .unwrap();
        assert!(stopped.contains("Stopped"), "{stopped}");
        let row = agent_messages::get(&crate::session::store().conn, id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(row.status, Status::Stopped);
    }

    #[tokio::test]
    async fn list_shows_a_live_agent_once_with_its_branch_and_newest_row() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let (_dir, ws) = temp_workspace(&[]);
        let caller = assistant("admin").await;
        let tool = AgentsTool::admin();
        let branch = targets::resolve(&Target::Branch {
            branch: "list-branch-probe".to_string(),
            workspace: ws.name.clone(),
            account: "admin".to_string(),
            generated: false,
        })
        .await
        .unwrap();
        let _run = crate::util::test::RunningAgent::register(
            &branch.id,
            crate::Role::Worker,
            &ws,
            crate::work_unit::WorkUnit::Branch {
                id: branch.id.clone(),
                label: branch.name.clone(),
            },
        );
        let first = seed_row(&branch.id, &caller.id, "first", &ws.name).await;
        let second = seed_row(&branch.id, &caller.id, "second", &ws.name).await;
        set_running(first).await;
        set_running(second).await;
        let listing = run_as(&caller, tool.execute(&ws, json!({ "action": "list" })))
            .await
            .unwrap();
        assert!(listing.contains("Active agents (1):"), "{listing}");
        assert_eq!(listing.matches("list-branch-probe").count(), 1, "{listing}");
        assert!(listing.contains(&branch.id), "{listing}");
        assert!(listing.contains(&format!("row {second}")), "{listing}");
        assert!(!listing.contains(&format!("row {first}")), "{listing}");
        assert!(listing.contains("running for"), "{listing}");
    }

    #[tokio::test]
    async fn list_skips_queued_rows_stale_running_rows_and_engine_drivers() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let (_dir, ws) = temp_workspace(&[]);
        let caller = assistant("admin").await;
        let tool = AgentsTool::admin();
        // A queued row and a stale running row with no live agent are not working.
        for (name, running) in [("queued-branch-probe", false), ("stale-branch-probe", true)] {
            let branch = targets::resolve(&Target::Branch {
                branch: name.to_string(),
                workspace: ws.name.clone(),
                account: "admin".to_string(),
                generated: false,
            })
            .await
            .unwrap();
            let row = seed_row(&branch.id, &caller.id, "work", &ws.name).await;
            if running {
                set_running(row).await;
            }
        }
        // A pipeline stage driver is a code-kind conversation, never an agent.
        let stage = conversations::ensure_named(
            &NewConversation::new(Kind::Stage)
                .account("admin")
                .workspace(&ws.name)
                .ticket("stage-driver-probe"),
        )
        .await
        .unwrap();
        let _stage_run = crate::util::test::RunningAgent::register(
            &stage.id,
            crate::Role::Manager,
            &ws,
            crate::work_unit::WorkUnit::Ticket {
                id: stage.ticket.clone(),
                title: None,
                board: None,
            },
        );
        let stage_row = seed_row(&stage.id, &caller.id, "stage work", &ws.name).await;
        set_running(stage_row).await;
        let listing = run_as(&caller, tool.execute(&ws, json!({ "action": "list" })))
            .await
            .unwrap();
        assert_eq!(listing, "No active agents.");
    }

    #[tokio::test]
    async fn list_takes_the_ticket_from_live_work_and_keeps_parallel_agents() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let (_dir, ws) = temp_workspace(&[]);
        let caller = assistant("admin").await;
        let tool = AgentsTool::admin();
        let slot = conversations::ensure_named(
            &NewConversation::new(Kind::StageSlot)
                .role("analyst")
                .account("admin")
                .workspace(&ws.name),
        )
        .await
        .unwrap();
        assert!(slot.ticket.is_empty());
        let _slot_run = crate::util::test::RunningAgent::register(
            &slot.id,
            crate::Role::Analyst,
            &ws,
            crate::work_unit::WorkUnit::Ticket {
                id: "ticket-from-live-work".to_string(),
                title: None,
                board: None,
            },
        );
        let mut _parallel_runs = Vec::new();
        for name in ["parallel-probe-a", "parallel-probe-b"] {
            let branch = targets::resolve(&Target::Branch {
                branch: name.to_string(),
                workspace: ws.name.clone(),
                account: "admin".to_string(),
                generated: false,
            })
            .await
            .unwrap();
            _parallel_runs.push(crate::util::test::RunningAgent::register(
                &branch.id,
                crate::Role::Worker,
                &ws,
                crate::work_unit::WorkUnit::Branch {
                    id: branch.id.clone(),
                    label: branch.name.clone(),
                },
            ));
        }
        let listing = run_as(&caller, tool.execute(&ws, json!({ "action": "list" })))
            .await
            .unwrap();
        assert!(listing.contains("Active agents (3):"), "{listing}");
        assert!(listing.contains("ticket-from-live-work"), "{listing}");
        assert_eq!(listing.matches("parallel-probe-a").count(), 1, "{listing}");
        assert_eq!(listing.matches("parallel-probe-b").count(), 1, "{listing}");
        let analyst = listing.find("- analyst ").expect("the analyst line");
        let worker = listing.find("- worker ").expect("a worker line");
        assert!(analyst < worker, "the list is ordered: {listing}");
    }

    #[tokio::test]
    async fn active_listing_carries_the_workspace_path_and_telegram_scope() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let (_dir, ws) = temp_workspace(&[]);
        let managed =
            crate::util::test::create_test_workspace(&ws.path, "ws_agents_scope_probe").await;
        let caller = assistant("admin").await;
        let branch = targets::resolve(&Target::Branch {
            branch: "scope-probe".to_string(),
            workspace: managed.name.clone(),
            account: "admin".to_string(),
            generated: false,
        })
        .await
        .unwrap();
        let _run = crate::util::test::RunningAgent::register(
            &branch.id,
            crate::Role::Worker,
            &managed,
            crate::work_unit::WorkUnit::Branch {
                id: branch.id.clone(),
                label: branch.name.clone(),
            },
        );
        let listing = AgentsTool::admin().active_listing(&caller).await.unwrap();
        assert_eq!(listing.len(), 1);
        assert_eq!(listing[0].workspace, "ws_agents_scope_probe");
        assert_eq!(listing[0].workspace_path, ws.path);
        let managed_workspaces: HashSet<String> = crate::users::managed_workspaces()
            .await
            .unwrap()
            .into_iter()
            .map(|workspace| workspace.name)
            .collect();
        let telegram = render_telegram_listing(&listing, &managed_workspaces, Utc::now());
        assert!(
            telegram.starts_with("⚙️ scope-probe for ws_agents_scope_probe ("),
            "{telegram}"
        );
    }

    #[test]
    fn listings_render_elapsed_working_time_and_the_tool_keeps_the_row_id() {
        let now = DateTime::parse_from_rfc3339("2026-12-27T00:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let entry = ListingEntry {
            row_id: Some(7),
            conversation_id: "conv-1".to_string(),
            role: "manager".to_string(),
            branch: None,
            workspace: "jobsearch".to_string(),
            workspace_path: "/tmp/jobsearch".to_string(),
            activity: "shell".to_string(),
            started_at: now - chrono::Duration::seconds(90),
            ticket: Some("job-1".to_string()),
        };
        let managed_workspaces = HashSet::from(["jobsearch".to_string()]);
        let telegram =
            render_telegram_listing(std::slice::from_ref(&entry), &managed_workspaces, now);
        assert_eq!(telegram, "📋 for job-1 (1m 30s) - shell");
        let tool = render_tool_listing(std::slice::from_ref(&entry), now);
        assert!(
            tool.contains("running for 1m 30s")
                && tool.contains("[ticket job-1]")
                && tool.contains("row 7")
                && tool.contains("id conv-1"),
            "{tool}"
        );
        assert_eq!(
            format_elapsed(now, now - chrono::Duration::seconds(5)),
            "5s"
        );
        assert_eq!(
            format_elapsed(now, now - chrono::Duration::seconds(3900)),
            "1h 05m"
        );
        assert_eq!(
            format_elapsed(now, now + chrono::Duration::seconds(5)),
            "0s"
        );
    }

    fn telegram_entry(role: &str, now: DateTime<Utc>) -> ListingEntry {
        ListingEntry {
            row_id: None,
            conversation_id: format!("conv-{role}"),
            role: role.to_string(),
            branch: None,
            workspace: String::new(),
            workspace_path: String::new(),
            activity: "shell".to_string(),
            started_at: now - chrono::Duration::seconds(5),
            ticket: None,
        }
    }

    #[test]
    fn telegram_listing_renders_role_icon_scope_duration_and_tool() {
        let now = DateTime::parse_from_rfc3339("2026-12-27T00:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let mut entries = Vec::new();

        // A named branch sits right after the built-in role's icon; a personal workspace is its user.
        let mut branch = telegram_entry("engineer", now);
        branch.branch = Some("my-branch".to_string());
        branch.workspace = "personal:admin".to_string();
        branch.workspace_path = "/home/admin".to_string();
        branch.started_at = now - chrono::Duration::seconds(12);
        entries.push(branch);

        // A managed workspace with a ticket shows the ticket.
        let mut ticket = telegram_entry("analyst", now);
        ticket.workspace = "mahbot_peers".to_string();
        ticket.workspace_path = "/Users/egordezic/Desktop/mahbot_peers/".to_string();
        ticket.ticket = Some("mahbot_peers-354".to_string());
        ticket.started_at = now - chrono::Duration::seconds(12 * 60 + 18);
        entries.push(ticket);

        // A managed workspace without a ticket shows its name; the no-tool label is `clanking`.
        let mut managed = telegram_entry("worker", now);
        managed.workspace = "mahbot_docs".to_string();
        managed.workspace_path = "/Users/egordezic/Desktop/mahbot_docs/".to_string();
        managed.activity = "working".to_string();
        entries.push(managed);

        // A custom role shows its name (no icon) and keeps its branch after the name.
        let mut custom = telegram_entry("myrole", now);
        custom.branch = Some("custom-branch".to_string());
        custom.workspace = "personal:admin".to_string();
        custom.activity = "summarizing".to_string();
        entries.push(custom);

        // Nothing known about the workspace is `?`; the ordered-work wait stays in the tool slot.
        let mut empty = telegram_entry("assistant", now);
        empty.activity = "waiting for its ordered work".to_string();
        entries.push(empty);

        // An unknown token shows the token; an ephemeral workspace shows its path.
        let mut legacy = telegram_entry("legacy", now);
        legacy.workspace = "dir-scratch-abc".to_string();
        legacy.workspace_path = "/Users/egordezic/Desktop/scratch".to_string();
        legacy.activity = String::new();
        entries.push(legacy);

        // A custom path (not a managed workspace) shows the path itself.
        let mut custom_path = telegram_entry("worker", now);
        custom_path.workspace = "/tmp/scratch".to_string();
        custom_path.workspace_path = "/tmp/scratch".to_string();
        entries.push(custom_path);

        let managed_workspaces =
            HashSet::from(["mahbot_peers".to_string(), "mahbot_docs".to_string()]);
        let listing = render_telegram_listing(&entries, &managed_workspaces, now);
        assert_eq!(
            listing,
            [
                "🛠️ my-branch for admin (12s) - shell",
                "🔬 for mahbot_peers-354 (12m 18s) - shell",
                "⚙️ for mahbot_docs (5s) - clanking",
                "myrole custom-branch for admin (5s) - summarizing",
                "🤖 for ? (5s) - waiting for its ordered work",
                "legacy for /Users/egordezic/Desktop/scratch (5s) - clanking",
                "⚙️ for /tmp/scratch (5s) - shell",
            ]
            .join("\n")
        );
        assert_eq!(
            render_telegram_listing(&[], &managed_workspaces, now),
            "No active agents."
        );
    }

    #[test]
    fn every_builtin_role_has_a_telegram_icon() {
        use strum::IntoEnumIterator;
        for role in crate::Role::iter() {
            let icon = telegram_role_icon(role.as_str());
            if role == crate::Role::Custom {
                assert!(icon.is_none(), "a custom role shows its name, not an icon");
            } else {
                assert!(
                    icon.is_some(),
                    "built-in role {} has no Telegram icon",
                    role.as_str()
                );
            }
        }
    }

    #[tokio::test]
    async fn delete_custom_role_stops_work_deletes_conversations_and_notifies_the_owner() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let (_dir, ws) = temp_workspace(&[]);
        let conn = &crate::session::store().conn;
        crate::custom_role::create(
            "probe_role_delete",
            "p",
            &[],
            CustomRoleBehavior::Continuous,
        )
        .await
        .unwrap();
        let role = targets::resolve(&Target::Role {
            role: "probe_role_delete".to_string(),
            branch: None,
            workspace: "personal:admin".to_string(),
            account: "admin".to_string(),
        })
        .await
        .unwrap();
        let admin = assistant("admin").await;
        let row_id = seed_row(&role.id, &admin.id, "work", &ws.name).await;
        // An ordinary branch is untouched.
        let branch = targets::resolve(&Target::Branch {
            branch: "ordinary-branch-probe".to_string(),
            workspace: ws.name.clone(),
            account: "admin".to_string(),
            generated: false,
        })
        .await
        .unwrap();
        crate::automations::store()
            .conn
            .execute(
                "INSERT INTO automations \
                 (id, session_id, user_name, kind, text, next_fire_at, created_at, role, status) \
                 VALUES ('delete-probe-automation', 's1', 'admin', 'interval', 't', '2099-01-01T00:00:00Z', \
                         '2026-01-01T00:00:00Z', 'probe_role_delete', 'active')",
                params![],
            )
            .await
            .unwrap();

        let tool = AgentsTool::admin();
        let answer = run_as(
            &admin,
            tool.execute(
                &ws,
                json!({
                    "action": "delete_custom_role", "name": "probe_role_delete"
                }),
            ),
        )
        .await
        .expect("the role is deleted");
        assert!(
            answer.contains("Deleted custom role 'probe_role_delete'"),
            "{answer}"
        );

        assert!(
            crate::custom_role::get("probe_role_delete")
                .await
                .unwrap()
                .is_none()
        );
        let row = agent_messages::get(conn, row_id).await.unwrap().unwrap();
        assert_eq!(row.status, Status::Stopped);
        assert!(conversations::get(conn, &role.id).await.unwrap().is_none());
        assert!(
            conversations::get(conn, &branch.id)
                .await
                .unwrap()
                .is_some()
        );
        let status: String = crate::automations::store()
            .conn
            .query_optional(
                "SELECT status FROM automations WHERE id = 'delete-probe-automation'",
                params![],
                |row| row.get(0),
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(status, "removed");
        let admin_rows = agent_messages::rows_for(conn, &admin.id).await.unwrap();
        let note = admin_rows
            .iter()
            .find(|row| {
                agent_messages::is_system(&row.sender)
                    && !row.is_request
                    && row.text.contains("probe_role_delete")
            })
            .expect("the admin assistant receives a system note");
        // Remove the note from the shared admin conversation so no other test module sees it.
        conn.execute("DELETE FROM messages WHERE id = ?1", params![note.id])
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn a_custom_role_action_refuses_a_guessed_field() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let (_dir, ws) = temp_workspace(&[]);
        let caller = assistant("admin").await;
        let tool = AgentsTool::admin();
        let err = run_as(
            &caller,
            tool.execute(
                &ws,
                json!({
                    "action": "list_custom_roles", "nope": 1
                }),
            ),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.contains("unknown field 'nope'"), "{err}");
    }

    #[tokio::test]
    async fn send_refuses_a_guessed_field_and_a_step() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let (_dir, ws) = temp_workspace(&[]);
        let caller = assistant("admin").await;
        let tool = AgentsTool::admin();
        let err = run_as(
            &caller,
            tool.execute(
                &ws,
                json!({
                    "action": "send", "addressee": "branch", "message": "x", "nope": 1
                }),
            ),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.contains("unknown field 'nope'"), "{err}");
        let err = run_as(
            &caller,
            tool.execute(
                &ws,
                json!({
                    "action": "send", "addressee": "branch", "message": "x", "step": 2
                }),
            ),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.contains("step"), "{err}");
    }

    #[tokio::test]
    async fn a_custom_role_never_declares_for_or_extract() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let (_dir, ws) = temp_workspace(&[]);
        crate::custom_role::create("probe_role_send", "p", &[], CustomRoleBehavior::Continuous)
            .await
            .unwrap();
        let role = targets::resolve(&Target::Role {
            role: "probe_role_send".to_string(),
            branch: None,
            workspace: "personal:admin".to_string(),
            account: "admin".to_string(),
        })
        .await
        .unwrap();
        let tool = AgentsTool::granted(&[AgentsKind::SendBranch]);
        let err = run_as(&role, tool.execute(&ws, json!({
            "action": "send", "addressee": "branch", "message": "x", "for": { "addressee": "branch", "branch": "b" }
        }))).await.unwrap_err().to_string();
        assert!(
            err.contains("unknown field") || err.contains("not an argument"),
            "{err}"
        );
    }

    #[test]
    fn legacy_and_canonical_spellings_parse_to_their_kinds() {
        assert_eq!(
            AgentsKind::parse("dispatch:worker"),
            Some(AgentsKind::SendBranch)
        );
        assert_eq!(
            AgentsKind::parse("dispatch:worker_branch"),
            Some(AgentsKind::SendBranch)
        );
        assert_eq!(
            AgentsKind::parse("dispatch:manager"),
            Some(AgentsKind::SendManager)
        );
        assert_eq!(
            AgentsKind::parse("dispatch:role"),
            Some(AgentsKind::SendRole)
        );
        assert_eq!(AgentsKind::parse("message"), Some(AgentsKind::SendBranch));
        assert_eq!(AgentsKind::parse("research"), Some(AgentsKind::Research));
        assert_eq!(AgentsKind::parse("send:assistant"), None);
        assert_eq!(AgentsKind::parse("dispatch:guest"), None);
    }

    #[test]
    fn all_spellings_are_unique_and_every_one_parses_to_its_kind() {
        let canonical = AgentsKind::canonical_spellings();
        let legacy = AgentsKind::legacy_spellings();
        let accepted = AgentsKind::accepted_spellings();
        let mut seen = HashSet::new();
        for spelling in &accepted {
            assert!(seen.insert(*spelling), "duplicate {spelling}");
        }
        assert_eq!(accepted.len(), canonical.len() + legacy.len());
        for spelling in &canonical {
            assert!(!legacy.contains(spelling), "{spelling}");
        }
        for (spelling, kind) in AgentsKind::CANONICAL.iter().chain(AgentsKind::LEGACY) {
            assert_eq!(AgentsKind::parse(spelling), Some(*kind), "{spelling}");
        }
    }

    fn message(status: Status, answer: Option<&str>, reason: Option<&str>) -> AgentMessage {
        AgentMessage {
            id: 7,
            parent: None,
            addressee: "c".into(),
            sender: "s".into(),
            text: "t".into(),
            workspace: "w".into(),
            account: "admin".into(),
            channel: "gui".into(),
            is_request: true,
            work: None,
            status,
            answer: answer.map(str::to_string),
            reason: reason.map(str::to_string),
            retry_count: 0,
            created_at: "2026-01-01T00:00:00Z".into(),
            updated_at: "2026-01-01T00:00:01Z".into(),
            finished_at: Some("2026-01-01T00:00:01Z".into()),
            reply_to: None,
            failure_class: None,
            failure_attempts: None,
            failure_error: None,
        }
    }

    #[test]
    fn describe_row_reports_each_status() {
        let queued = describe_row(&message(Status::Queued, None, None));
        assert!(queued.contains("Message `7` is queued"), "{queued}");
        let done = describe_row(&message(Status::Done, Some("answer"), None));
        assert!(
            done.contains("finished with an answer") && done.contains("answer"),
            "{done}"
        );
        let failed = describe_row(&message(Status::Failed, None, Some("boom")));
        assert!(
            failed.contains("failed") && failed.contains("boom"),
            "{failed}"
        );
        let stopped = describe_row(&message(Status::Stopped, None, None));
        assert!(stopped.contains("was stopped"), "{stopped}");
    }

    #[test]
    fn describe_last_reports_each_status() {
        assert_eq!(
            describe_last("r", Status::Done, Some("ok".into()), None),
            "`r` finished with an answer:\n\nok"
        );
        assert!(
            describe_last("r", Status::Failed, None, Some("bad".into())).contains("failed — bad")
        );
        assert_eq!(
            describe_last("r", Status::Queued, None, None),
            "`r` has no finished work yet."
        );
    }

    #[tokio::test]
    async fn result_named_hides_another_conversations_answer() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let admin = assistant("admin").await;
        let reader_name = format!("probe_reader_{}", crate::generate_id());
        let secret_name = format!("probe_secret_{}", crate::generate_id());
        let viewer = targets::resolve(&Target::Branch {
            branch: reader_name,
            workspace: "personal:admin".to_string(),
            account: "admin".to_string(),
            generated: false,
        })
        .await
        .unwrap();
        let secret = targets::resolve(&Target::Branch {
            branch: secret_name.clone(),
            workspace: "personal:admin".to_string(),
            account: "admin".to_string(),
            generated: false,
        })
        .await
        .unwrap();
        let row_id = seed_row(&secret.id, &admin.id, "question", "personal:admin").await;
        crate::session::store()
            .conn
            .execute(
                "UPDATE messages SET status = 'done', answer = 'secret answer' WHERE id = ?1",
                params![row_id],
            )
            .await
            .unwrap();
        let hidden = result_named(&viewer, &secret_name).await.unwrap();
        assert_eq!(
            hidden,
            format!("Not found: no branch or custom role named `{secret_name}`.")
        );
        let seen = result_named(&admin, &secret_name).await.unwrap();
        assert!(seen.contains("secret answer"), "{seen}");
    }
}
