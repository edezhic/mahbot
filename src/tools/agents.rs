//! The `agents` tool: one surface onto every named agent — the async worker, a worker's branch, a
//! custom role (a continuous one included), a workspace's Manager and another account's guest.
//!
//! Six actions. `dispatch` starts or continues a conversation with a named agent; `message` puts a
//! note into an agent — at a running turn's next round boundary, or as a new turn — starting a
//! branch that is not running; `research` runs a
//! research round without a cancel action (ending a round is `stop`); `list` shows every
//! active agent and dispatched job with its latest action; `stop` ends a branch, a research round or
//! a dispatched job cooperatively, withdrawing a report only when the caller names the record by its
//! job id; `result` reads a branch's or a job's state and answer without waiting.
//!
//! The admin Assistant's tool also manages custom roles: `create_custom_role`,
//! `update_custom_role`, `list_custom_roles` and `delete_custom_role`. Those four are admin-only —
//! every other holder of this tool neither sees nor can call them.
//!
//! The two engines stay where they were — [`SendTool`] and [`AnalyzeTool`] — and this tool is the
//! single door onto them.

use super::string_property;
use crate::agent::registry::AGENT_REGISTRY;
use crate::custom_role::CustomRoleBehavior;
use crate::db::Connection;
use crate::jobs::{
    ANALYZE_KIND, CHAIN_KIND, RESEARCH_CLEANUP_KIND, RESEARCH_KIND, TURN_KIND, is_dispatch_kind,
};
use crate::tools::analyze::{AnalyzeDepth, AnalyzeTool};
use crate::tools::send::{Addressee, Argument, Requirement, SendTool};
use crate::util::json::{get_opt_str, get_str};
use crate::{Role, Tool, Workspace};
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

/// The `name` argument's `message` clause: a custom role that has never run starts with the note.
const MESSAGE_NAME_NOTE: &str =
    "(message) The custom role to start with the note, when it has never run.";

/// One action of the tool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AgentsAction {
    Dispatch,
    Message,
    Research,
    List,
    Stop,
    Result,
    CreateCustomRole,
    UpdateCustomRole,
    ListCustomRoles,
    DeleteCustomRole,
}

impl AgentsAction {
    const ALL: [Self; 10] = [
        Self::Dispatch,
        Self::Message,
        Self::Research,
        Self::List,
        Self::Stop,
        Self::Result,
        Self::CreateCustomRole,
        Self::UpdateCustomRole,
        Self::ListCustomRoles,
        Self::DeleteCustomRole,
    ];

    const fn as_str(self) -> &'static str {
        match self {
            Self::Dispatch => "dispatch",
            Self::Message => "message",
            Self::Research => "research",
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

/// One kind a custom role's grant may name: a dispatch addressee, a research depth, or one of the
/// watch actions. The grammar is the shared `tool:kind` one, and a kind may carry its own colon
/// (`dispatch:worker`), so one entry states exactly the reach the holder is granted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AgentsKind {
    Research,
    ResearchQuick,
    ResearchDeep,
    Dispatch(Addressee),
    Message,
    List,
    Stop,
    Result,
}

impl AgentsKind {
    /// Every kind a stored grant may name, with its spelling, in interface order — the ONE
    /// declaration the parse and the ordering both read. `list` survives here only as a legacy
    /// spelling: holding the `agents` tool always includes `list`, so it is no longer grantable
    /// (see [`Self::STRS`]). The first entry is the narrowest — one quick research round — which
    /// is what a bare `agents` entry is built as and displayed as: `grants::held_kinds` and
    /// [`AgentsTool::granted`] both read it, so display and construction agree. The owner's own
    /// Assistant and the guest handover are absent: neither is ever grantable.
    pub(crate) const ALL: [(Self, &'static str); 11] = [
        (Self::ResearchQuick, "research:quick"),
        (Self::ResearchDeep, "research:deep"),
        (Self::Research, "research"),
        (Self::Dispatch(Addressee::Worker), "dispatch:worker"),
        (
            Self::Dispatch(Addressee::WorkerBranch),
            "dispatch:worker_branch",
        ),
        (Self::Dispatch(Addressee::Manager), "dispatch:manager"),
        (Self::Dispatch(Addressee::Role), "dispatch:role"),
        (Self::Message, "message"),
        (Self::List, "list"),
        (Self::Stop, "stop"),
        (Self::Result, "result"),
    ];

    /// The spellings a stored grant may still name although the tool no longer offers them:
    /// `list` is unconditional for every holder, so it is a no-op legacy spelling.
    pub(crate) const LEGACY: &[&str] = &["list"];

    /// The spellings a grant may be given, in interface order: every [`Self::ALL`] entry except
    /// the legacy `list`, which is a no-op a stored grant still parses.
    pub(crate) const STRS: [&'static str; Self::ALL.len() - 1] = {
        let mut spellings = [""; Self::ALL.len() - 1];
        let mut index = 0;
        let mut all_index = 0;
        while all_index < Self::ALL.len() {
            if !matches!(Self::ALL[all_index].0, Self::List) {
                spellings[index] = Self::ALL[all_index].1;
                index += 1;
            }
            all_index += 1;
        }
        spellings
    };

    /// Every spelling a stored grant may name, legacy included, in interface order: the second
    /// half of every [`Self::ALL`] entry, so the vocabulary a grant is validated against is
    /// exactly the one [`Self::parse`] reads.
    pub(crate) const ACCEPTED: [&'static str; Self::ALL.len()] = {
        let mut spellings = [""; Self::ALL.len()];
        let mut index = 0;
        while index < Self::ALL.len() {
            spellings[index] = Self::ALL[index].1;
            index += 1;
        }
        spellings
    };

    pub(crate) fn parse(value: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .find(|(_, spelling)| *spelling == value)
            .map(|(kind, _)| *kind)
    }
}

/// A report waiting in `pending_jobs`: the conversation it waits for and the instant it was queued.
struct Waiting {
    asker: String,
    queued_at: String,
}

impl Waiting {
    /// Whether a turn of the asker in flight began after this report was queued. Such a turn may
    /// already hold it, so the reply qualifies the drop rather than claiming one it cannot prove.
    /// A turn takes one waiting item per go, so the timing is no proof either way: a report queued
    /// while the turn runs cannot be in it, and one queued before it began may still be behind
    /// another item.
    fn races_a_running_turn(&self) -> bool {
        let Ok(queued_at) = crate::db::parse_utc_timestamp(&self.queued_at) else {
            // An instant that cannot be read is no proof that the drop happened.
            return true;
        };
        AGENT_REGISTRY
            .list()
            .iter()
            .any(|handle| handle.agent_id == self.asker && handle.started_at > queued_at)
    }
}

/// What a record has queued, measured before anything is deleted so a stop that refuses has touched
/// nothing: the `pending_jobs` ids to delete, the result or report waiting for its asker, and a
/// handover under the record's own id.
#[derive(Default)]
struct Queued {
    ids: Vec<String>,
    reports: Vec<Waiting>,
    handover: bool,
}

impl Queued {
    /// Measure what is queued under `waiting_ids` — a produced result or report still waiting for
    /// its asker — and, for a dispatched record, the handover under `handover_id`.
    async fn measure(
        conn: &Connection,
        waiting_ids: &[String],
        handover_id: Option<&str>,
    ) -> Result<Self> {
        let mut ids: Vec<String> = waiting_ids.to_vec();
        ids.extend(handover_id.map(str::to_string));
        if ids.is_empty() {
            return Ok(Self::default());
        }
        let values: Vec<crate::db::Value> = ids
            .iter()
            .map(|id| crate::db::Value::from(id.as_str()))
            .collect();
        let address = crate::launch_record::address_or_launch_sql("p", "target_agent_id");
        let rows = conn
            .query(
                &format!(
                    "SELECT p.id, {address}, p.created_at \
                     FROM pending_jobs p LEFT JOIN launches l ON l.id = p.launch_id \
                     WHERE p.id IN ({}) ORDER BY p.created_at, p.id",
                    crate::db::sql_in_placeholders(values.len())
                ),
                values,
            )
            .await?;
        // A row that cannot be decoded is a broken store, never "nothing queued": it is logged and
        // the stop fails rather than claim a withdrawal it did not make.
        let measured = rows
            .iter()
            .map(|row| {
                Ok::<_, turso::Error>((
                    row.get::<String>(0)?,
                    row.get::<String>(1)?,
                    row.get::<String>(2)?,
                ))
            })
            .collect::<Result<Vec<_>, _>>()
            .inspect_err(|e| {
                tracing::error!(error = %e, "could not read a record's queued envelopes");
            })?;
        let mut queued = Self::default();
        for (id, asker, queued_at) in measured {
            if waiting_ids.contains(&id) {
                queued.reports.push(Waiting { asker, queued_at });
            } else {
                queued.handover = true;
            }
            queued.ids.push(id);
        }
        Ok(queued)
    }

    /// The clause a reply adds for the results or reports `stop` dropped, naming the `noun` it
    /// dropped.
    fn clause(&self, noun: &str) -> String {
        if self.reports.is_empty() {
            return String::new();
        }
        let plural = if self.reports.len() > 1 {
            "s are"
        } else {
            " is"
        };
        if self.reports.iter().any(Waiting::races_a_running_turn) {
            format!(
                ", and its undelivered {noun}{plural} dropped — unless the asker's running turn \
                 already took it"
            )
        } else {
            format!(", and its undelivered {noun}{plural} dropped")
        }
    }

    /// The clause a reply adds for a handover `stop` dropped before the work it would have started.
    fn handover_clause(&self) -> &'static str {
        if self.handover {
            ", and the handover that would have started it is dropped"
        } else {
            ""
        }
    }
}

/// The `agents` tool.
pub struct AgentsTool {
    caller_role: Role,
    /// The dispatch engine; absent for a holder that may only research or watch.
    send: Option<SendTool>,
    /// The research engine; absent for a holder granted dispatch alone.
    research: Option<AnalyzeTool>,
    /// Whether the holder sees only its own work (a guest, a pipeline role). The admin sees all.
    own_work_only: bool,
    /// The caller's agent id when no agent run is behind the call (the `/agents` command);
    /// `None` reads the running agent's id.
    caller: Option<String>,
    /// The actions this holder may run, in interface order.
    actions: Vec<AgentsAction>,
}

impl AgentsTool {
    fn build(
        caller_role: Role,
        send: Option<SendTool>,
        research: Option<AnalyzeTool>,
        message: bool,
        watch: &[AgentsAction],
        own_work_only: bool,
    ) -> Self {
        let mut actions = Vec::new();
        if send.is_some() {
            actions.push(AgentsAction::Dispatch);
        }
        if message {
            actions.push(AgentsAction::Message);
        }
        if research.is_some() {
            actions.push(AgentsAction::Research);
        }
        // Every holder may list: it is read-only and filtered to the holder's own work.
        actions.push(AgentsAction::List);
        actions.extend(watch.iter().copied());
        Self {
            caller_role,
            send,
            research,
            own_work_only,
            caller: None,
            actions,
        }
    }

    /// The Telegram `/agents` reply for a control-plane caller: the admin sees every active agent,
    /// a guest only its own account's work. The rows carry no internal ids.
    pub async fn telegram_listing_for_account(user_name: &str, is_admin: bool) -> Result<String> {
        let mut tool = Self::build(Role::Assistant, None, None, false, &[], !is_admin);
        if !is_admin {
            tool.caller = Some(crate::address::AgentAddress::assistant(user_name).id());
        }
        let listing = tool.active_listing().await?;
        Ok(render_telegram_listing(&listing, user_name, Utc::now()))
    }

    const WATCH: [AgentsAction; 2] = [AgentsAction::Stop, AgentsAction::Result];

    /// The admin Assistant's extra actions: the two watch actions plus custom-role management.
    const ADMIN_WATCH: [AgentsAction; 6] = [
        AgentsAction::Stop,
        AgentsAction::Result,
        AgentsAction::CreateCustomRole,
        AgentsAction::UpdateCustomRole,
        AgentsAction::ListCustomRoles,
        AgentsAction::DeleteCustomRole,
    ];

    /// The owner's Assistant and its command-line twin: every action, every addressee.
    #[must_use]
    pub fn admin() -> Self {
        Self::build(
            Role::Assistant,
            Some(SendTool::admin()),
            Some(AnalyzeTool::admin()),
            true,
            &Self::ADMIN_WATCH,
            false,
        )
    }

    /// The Engineer: a worker dispatch, a research round, and the stop that ends one.
    #[must_use]
    pub fn engineer() -> Self {
        Self::build(
            Role::Engineer,
            Some(SendTool::engineer()),
            Some(AnalyzeTool::engineer()),
            false,
            &[AgentsAction::Stop],
            true,
        )
    }

    /// The Manager: a research round and the stop that ends one.
    #[must_use]
    pub fn manager() -> Self {
        Self::build(
            Role::Manager,
            None,
            Some(AnalyzeTool::manager()),
            false,
            &[AgentsAction::Stop],
            true,
        )
    }

    /// The Maintainer: a research round and the stop that ends one.
    #[must_use]
    pub fn maintainer() -> Self {
        Self::build(
            Role::Maintainer,
            None,
            Some(AnalyzeTool::maintainer()),
            false,
            &[AgentsAction::Stop],
            true,
        )
    }

    /// A guest's Assistant: research, list, result and stop over its own work — never dispatch or
    /// message, and never another account's work.
    #[must_use]
    pub fn guest() -> Self {
        Self::build(
            Role::Assistant,
            None,
            Some(AnalyzeTool::guest()),
            false,
            &Self::WATCH,
            true,
        )
    }

    /// A custom role: the granted kinds, plus `list` that every holder has.
    #[must_use]
    pub fn granted(kinds: &[AgentsKind]) -> Self {
        let kinds = kinds.to_vec();
        let depths: Vec<AnalyzeDepth> = kinds
            .iter()
            .flat_map(|kind| match kind {
                AgentsKind::Research => AnalyzeDepth::ALL.to_vec(),
                AgentsKind::ResearchQuick => vec![AnalyzeDepth::Quick],
                AgentsKind::ResearchDeep => vec![AnalyzeDepth::Deep],
                _ => Vec::new(),
            })
            .collect();
        let addressees: Vec<Addressee> = kinds
            .iter()
            .filter_map(|kind| match kind {
                AgentsKind::Dispatch(addressee) => Some(*addressee),
                _ => None,
            })
            .collect();
        let research = (!depths.is_empty()).then(|| AnalyzeTool::granted(&depths));
        let send = (!addressees.is_empty()).then(|| SendTool::granted(&addressees));
        let message = kinds.contains(&AgentsKind::Message);
        let watch: Vec<AgentsAction> = kinds
            .iter()
            .filter_map(|kind| match kind {
                AgentsKind::Stop => Some(AgentsAction::Stop),
                AgentsKind::Result => Some(AgentsAction::Result),
                _ => None,
            })
            .collect();
        Self::build(
            Role::Custom,
            send,
            research,
            message,
            &watch,
            // A custom role's watch is over its own work, like a guest's.
            true,
        )
    }

    fn actions(&self) -> Vec<&'static str> {
        self.actions.iter().map(|action| action.as_str()).collect()
    }

    /// Whether this holder is the admin Assistant that manages custom roles.
    fn manages_custom_roles(&self) -> bool {
        self.actions.contains(&AgentsAction::CreateCustomRole)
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

    /// The call as the engine behind the action reads it: the `action` envelope is this tool's own.
    fn without_action(args: &Value) -> Value {
        let mut rest = args.clone();
        if let Some(object) = rest.as_object_mut() {
            object.remove("action");
        }
        rest
    }

    /// The calling agent's id, when this holder is confined to its own work.
    fn confined(&self) -> Option<String> {
        if !self.own_work_only {
            return None;
        }
        self.caller.clone().or_else(crate::agent::current_agent_id)
    }

    /// The agent ids this holder may see, stop or read: its own work only for a non-admin holder.
    fn visible(&self, agent_id: &str) -> bool {
        let Some(caller) = self.confined() else {
            return true;
        };
        if agent_id == caller.as_str() {
            return true;
        }
        let target = crate::address::AgentAddress::parse(agent_id);
        // A custom role sees its own branches: `role_{name}` and `role_{name}:{branch}`.
        if let (
            Some(crate::address::AgentAddress::CustomRole { name: mine, .. }),
            Some(crate::address::AgentAddress::CustomRole { name, .. }),
        ) = (crate::address::AgentAddress::parse(&caller), target.clone())
        {
            return name == mine;
        }
        // A guest sees the work of its own account only.
        let caller_user = caller_user(&caller);
        !caller_user.is_empty()
            && target
                .and_then(|address| address.user_name().map(str::to_string))
                .is_some_and(|user| user == caller_user)
    }

    /// Whether this holder may see, stop or read `agent_id`: the work [`Self::visible`] names, and
    /// the work it dispatched — whose address carries no account of its own.
    async fn mine(&self, agent_id: &str) -> Result<bool> {
        if self.visible(agent_id) {
            return Ok(true);
        }
        Ok(self
            .own_work(&[agent_id.to_string()])
            .await?
            .contains(agent_id))
    }

    /// Which of `candidates` this holder owns beyond the ones its address names: the conversations
    /// its own records target and the branches whose launch records it as the asker. Read once, so
    /// a listing pays for them once instead of once per handle.
    async fn own_work(&self, candidates: &[String]) -> Result<HashSet<String>> {
        let Some(caller) = self.confined() else {
            return Ok(HashSet::new());
        };
        let dispatched: HashSet<String> =
            crate::jobs::dispatched_to(&crate::session::store().conn, &caller)
                .await?
                .into_iter()
                .collect();
        let mut owned: HashSet<String> = candidates
            .iter()
            .filter(|id| dispatched.contains(*id))
            .cloned()
            .collect();
        owned.extend(
            crate::launch_record::branches_asked_by(
                &crate::session::store().conn,
                &caller,
                candidates,
            )
            .await?,
        );
        Ok(owned)
    }

    /// Whether a dispatched job belongs to this holder: its own call started it, or its target is
    /// this holder's work. A holder that sees every account is never filtered.
    fn visible_job(&self, target_agent_id: &str, caller_agent_id: &str, user_name: &str) -> bool {
        let Some(caller) = self.confined() else {
            return true;
        };
        if caller_agent_id == caller || self.visible(target_agent_id) {
            return true;
        }
        let caller_user = caller_user(&caller);
        !caller_user.is_empty() && user_name == caller_user
    }

    /// Whether a non-agent call belongs to this holder. Only a holder confined to its own work is
    /// filtered, and its own research runs in its personal workspace.
    fn visible_workspace(&self, workspace: &str) -> bool {
        let Some(caller) = self.confined() else {
            return true;
        };
        let caller_user = caller_user(&caller);
        !caller_user.is_empty()
            && crate::users::personal_user_name(workspace).is_some_and(|user| user == caller_user)
    }

    /// Resolve an address a call names — a live agent id, a branch name, a custom role name — to the
    /// conversation's agent id. A job id is read before this is asked, so it is not an address here.
    async fn resolve_agent(&self, args: &Value) -> Result<Option<String>> {
        let Some(spelled) = Self::named_spelling(args) else {
            return Ok(None);
        };
        if AGENT_REGISTRY.list().iter().any(|h| h.agent_id == spelled) {
            return Ok(Some(spelled.to_string()));
        }
        for id in [
            crate::address::AgentAddress::worker_branch(spelled.to_string()).id(),
            crate::address::AgentAddress::CustomRole {
                name: spelled.to_string(),
                identifier: None,
            }
            .id(),
        ] {
            if crate::session::store().session_exists(&id).await? {
                return Ok(Some(id));
            }
        }
        // A custom role's named branch spells its identifier alone only in prose; the caller may
        // also pass the role's own name. An arbitrary pick is never a resolution: only one matching
        // session is unambiguous.
        let sessions =
            crate::launch_record::branches_of_role(&crate::session::store().conn, spelled).await?;
        if let [only] = sessions.as_slice() {
            return Ok(Some(only.clone()));
        }
        if crate::session::store().session_exists(spelled).await? {
            return Ok(Some(spelled.to_string()));
        }
        // A custom role's branch is addressed by its bare identifier: the session table holds
        // `role_{name}:{branch}`, so one identifier names one branch. Two roles spelling the same
        // identifier are never guessed between.
        if let Some(id) = crate::session::store().branch_named(spelled).await? {
            return Ok(Some(id));
        }
        // A workspace's Manager or an Assistant that has never run has no session row yet, and its
        // address is the whole record there is: a note to it waits in its queue for its first turn.
        // The address must name something that exists — a note queued into a typo would be
        // acknowledged and then dropped. A Manager runs a MANAGED workspace; a personal one is
        // never staffed, so `manager_personal:{user}` names nothing.
        let exists = match crate::address::AgentAddress::parse(spelled) {
            Some(crate::address::AgentAddress::Manager { workspace }) => {
                crate::workspace::get_by_name(&workspace).await?.is_some()
            }
            Some(crate::address::AgentAddress::Assistant { user }) => {
                crate::users::store().user_exists(&user).await?
            }
            _ => false,
        };
        Ok(exists.then(|| spelled.to_string()))
    }

    /// The first present spelling among `keys`, trimmed and non-empty.
    fn spelling<'a>(args: &'a Value, keys: &[&str]) -> Option<&'a str> {
        keys.iter()
            .find_map(|key| get_opt_str(args, key))
            .map(str::trim)
            .filter(|spelled| !spelled.is_empty())
    }
    /// The spelling an address call names, if it names one.
    fn named_spelling(args: &Value) -> Option<&str> {
        Self::spelling(args, &["agent", "branch"])
    }

    /// Resolve an address this holder may act on, refusing a misspelling or another holder's work.
    async fn resolve_named(&self, args: &Value, action: &str, doc: &str) -> Result<String> {
        let spelled = Self::named_spelling(args);
        let Some(agent_id) = self.resolve_agent(args).await? else {
            anyhow::bail!(match spelled {
                Some(spelled) => format!(
                    "usage: `{spelled}` names no agent or branch — hint: `list` shows the active \
                     ones, and a job's {doc} is read by its id"
                ),
                None => format!(
                    "usage: `{action}` needs `agent` (a branch name or agent id) or `job_id`"
                ),
            });
        };
        self.require_owned(&agent_id).await?;
        Ok(agent_id)
    }

    async fn require_owned(&self, agent_id: &str) -> Result<()> {
        anyhow::ensure!(
            self.mine(agent_id).await?,
            "usage: `{agent_id}` is not this holder's work"
        );
        Ok(())
    }

    /// `list` — every active agent and dispatched job with its latest action.
    async fn list(&self) -> Result<String> {
        let listing = self.active_listing().await?;
        Ok(render_tool_listing(&listing, Utc::now()))
    }

    /// The active rows this holder may see: live agents and in-flight model calls, then dispatched
    /// jobs. One collection feeds both the tool's text and the Telegram reply.
    async fn active_listing(&self) -> Result<ActiveListing> {
        let handles = AGENT_REGISTRY.list();
        let live: HashSet<String> = handles
            .iter()
            .map(|handle| handle.agent_id.clone())
            .collect();
        let live_by_id: HashMap<&str, &crate::agent::registry::AgentHandle> = handles
            .iter()
            .map(|handle| (handle.agent_id.as_str(), handle))
            .collect();
        let active = crate::jobs::active_jobs().await?;
        // What this holder may own: the live agents and the conversations of the jobs that can
        // still move. A confined holder reads its ownership once for all of them.
        let mut candidates: Vec<String> = live.iter().cloned().collect();
        candidates.extend(
            active
                .iter()
                .flat_map(|job| job.conversations.iter().cloned()),
        );
        let owned = self.own_work(&candidates).await?;
        let mut active_rows = self.agent_rows(&handles, &owned);
        active_rows.extend(self.model_call_rows());
        Ok(ActiveListing {
            active: sorted_rows(active_rows),
            jobs: sorted_rows(self.job_rows(&active, &live, &live_by_id)),
        })
    }

    /// The visible live agents' rows, each with its live state from its transcript snapshot.
    fn agent_rows(
        &self,
        handles: &[crate::agent::registry::AgentHandle],
        owned: &HashSet<String>,
    ) -> Vec<ListingRow> {
        handles
            .iter()
            .filter(|handle| self.visible(&handle.agent_id) || owned.contains(&handle.agent_id))
            .map(|handle| {
                let branch = crate::address::AgentAddress::parse(&handle.agent_id)
                    .and_then(|address| address.branch_identifier().map(str::to_string));
                let state = crate::agent::live_state::live_state(handle);
                ListingRow {
                    kind: RowKind::Agent,
                    emoji: role_emoji(&handle.role),
                    label: handle
                        .role_name
                        .clone()
                        .unwrap_or_else(|| handle.role.clone()),
                    workspace: handle.workspace_name.clone(),
                    activity: state.action,
                    branch,
                    ticket: handle.work.ticket_id().map(str::to_string),
                    account: crate::util::none_if_empty(&caller_user(&handle.agent_id)),
                    activity_at: state.at,
                    started_at: Some(handle.started_at),
                    agent_id: handle.agent_id.clone(),
                    job_id: String::new(),
                }
            })
            .collect()
    }

    /// The visible in-flight non-agent model calls.
    fn model_call_rows(&self) -> Vec<ListingRow> {
        crate::agent::registry::NON_AGENT_CALLS
            .list()
            .into_iter()
            // The command line's own call is the caller itself, not an agent or a job.
            .filter(|call| call.kind != crate::agent::registry::COMMAND_LINE_CALL)
            .filter(|call| self.visible_workspace(&call.workspace))
            .map(|call| ListingRow {
                kind: RowKind::ModelCall,
                emoji: "⚡",
                label: crate::agent::registry::call_kind_label(call.kind).to_string(),
                workspace: call.workspace.clone(),
                activity: String::new(),
                branch: None,
                ticket: None,
                account: workspace_account(&call.workspace),
                activity_at: None,
                started_at: Some(call.started_at),
                agent_id: String::new(),
                job_id: String::new(),
            })
            .collect()
    }

    /// The visible dispatched jobs that are not already listed as a live agent. A job with a live
    /// agent shows that agent's live state; one without keeps its recorded latest call.
    fn job_rows(
        &self,
        active: &[crate::jobs::ActiveJob],
        live: &HashSet<String>,
        live_by_id: &HashMap<&str, &crate::agent::registry::AgentHandle>,
    ) -> Vec<ListingRow> {
        // A `turn` dispatch whose conversation is listed as a live agent is that agent, not a
        // second entry beside it. A round keeps its row even while its analysts are live: its id is
        // how `stop` and `result` reach it.
        active
            .iter()
            .filter(|job| {
                self.visible_job(
                    &job.row.target_agent_id,
                    job.row.caller_agent_id.as_deref().unwrap_or_default(),
                    &job.row.user_name,
                ) && !job.is_live_agent(live)
            })
            .map(|job| {
                let state = job
                    .conversations
                    .iter()
                    .filter_map(|id| live_by_id.get(id.as_str()))
                    .map(|handle| crate::agent::live_state::live_state(handle))
                    .max_by_key(|state| state.at);
                let (activity, activity_at) = match state {
                    Some(state) => (state.action, state.at),
                    None => (
                        job.latest
                            .as_ref()
                            .map(|call| call.tool.clone())
                            .unwrap_or_default(),
                        job.latest.as_ref().and_then(|call| {
                            crate::db::parse_utc_timestamp(&call.recorded_at).ok()
                        }),
                    ),
                };
                ListingRow {
                    kind: RowKind::Job,
                    emoji: job_emoji(&job.row.kind),
                    label: job.label.to_string(),
                    workspace: job.row.workspace_name.clone(),
                    activity,
                    branch: None,
                    ticket: job
                        .row
                        .ticket_id
                        .clone()
                        .filter(|ticket| !ticket.is_empty()),
                    account: crate::util::none_if_empty(&job.row.user_name),
                    activity_at,
                    started_at: crate::db::parse_utc_timestamp(&job.row.created_at).ok(),
                    agent_id: String::new(),
                    job_id: job.row.id.clone(),
                }
            })
            .collect()
    }

    /// `stop` — end a branch, a research round or a dispatched job at its next round boundary; a
    /// `job_id` also withdraws what the record has not delivered.
    async fn stop(&self, args: &Value) -> Result<String> {
        if let Some(job_id) = get_opt_str(args, "job_id")
            .map(str::trim)
            .filter(|id| !id.is_empty())
        {
            return self.stop_job(job_id).await;
        }
        let agent_id = self.resolve_named(args, "stop", "result").await?;
        // `stop` ends a branch, a research round or a dispatched job. A ticket's stage agent
        // belongs to the board; a Manager's conversation is the workspace's own memory; an
        // Assistant's, a direct chat's and a Maintainer's are their account's. Cancelling one of
        // those would tear down whatever else its current run was doing.
        anyhow::ensure!(
            Self::record_owns(&agent_id),
            "usage: {}",
            Self::not_stoppable(&agent_id)
        );
        // The name ends the branch; it never withdraws a report the branch already queued — the job
        // id is the handle for withdrawing, the name for ending.
        let branch = crate::address::AgentAddress::parse(&agent_id)
            .is_some_and(|address| address.is_branch());
        let running = Self::is_running(&agent_id);
        // Nothing to end is refused before anything is touched.
        anyhow::ensure!(
            running || branch,
            "usage: `{agent_id}` names no running agent"
        );
        // A branch is stopped through its own launch: the run ends at its next round boundary and
        // the branch is marked so no recovery restarts it.
        Self::stop_conversation(&agent_id).await?;
        Ok(if running {
            format!(
                "Stopped `{agent_id}` — it ends at its next round boundary; a report it already \
                 queued still arrives."
            )
        } else {
            format!(
                "Stopped branch `{agent_id}` — it is marked stopped, so nothing restarts it; a \
                 report it already queued still arrives."
            )
        })
    }

    /// `stop` by record id: the work ends, and the result or report it left undelivered is
    /// withdrawn. A kind that is not a dispatch is refused, never treated as one.
    async fn stop_job(&self, job_id: &str) -> Result<String> {
        let conn = &crate::session::store().conn;
        let Some(job) = crate::jobs::job_row(conn, job_id).await? else {
            // A round that finished deletes its `jobs` row and leaves its result queued, so the
            // queued envelope is all `stop` has left. Only a round's result may be dropped this
            // way: with no row to ask, anything else is refused rather than treated as a dispatch.
            let Some((envelope, target)) = crate::jobs::pending_envelope(conn, job_id).await?
            else {
                anyhow::bail!("usage: no job is recorded under `{job_id}`");
            };
            anyhow::ensure!(
                matches!(
                    envelope.kind,
                    crate::agent::message_router::MessageKind::AnalyzeToolResult
                        | crate::agent::message_router::MessageKind::ResearchResult
                ),
                "usage: `{job_id}` is not a branch, a research round or a dispatched job — `stop` \
                 ends only those"
            );
            anyhow::ensure!(
                self.visible_job(&target, "", ""),
                "usage: `{job_id}` is not this holder's work"
            );
            let dropped =
                Self::withdraw_finished_round(conn, job_id, &[job_id.to_string()]).await?;
            return Ok(format!("Stopped research round `{job_id}`{dropped}."));
        };
        let ticket = job.ticket_id.as_deref().unwrap_or_default();
        anyhow::ensure!(
            ticket.is_empty(),
            "usage: job `{job_id}` belongs to ticket `{ticket}` — the board owns its life; cancel \
             the ticket there"
        );
        // The id names a branch, a research round or a dispatched job, or it names nothing `stop`
        // can end: the product's own maintenance and a ticket stage are both refused here rather
        // than ended as a dispatch.
        anyhow::ensure!(
            is_dispatch_kind(&job.kind),
            "usage: job `{job_id}` is not a branch, a research round or a dispatched job — `stop` \
             ends only those"
        );
        anyhow::ensure!(
            self.owns(conn, &job).await?,
            "usage: `{job_id}` is not this holder's work"
        );
        match job.kind.as_str() {
            ANALYZE_KIND => Self::stop_round(job_id).await,
            RESEARCH_KIND => Self::stop_deep_round(job_id).await,
            RESEARCH_CLEANUP_KIND => Self::stop_cleanup(job_id).await,
            CHAIN_KIND => Self::stop_chain(&job).await,
            TURN_KIND => Self::stop_dispatch(conn, &job).await,
            other => anyhow::bail!(
                "usage: job `{job_id}` is not a branch, a research round or a dispatched job \
                 (kind `{other}`) — `stop` ends only those"
            ),
        }
    }

    /// Stop a quick research round and drop the result it had queued, if it had one.
    async fn stop_round(job_id: &str) -> Result<String> {
        let conn = &crate::session::store().conn;
        let caller = Self::stop_caller();
        // Measured before the cancel deletes anything, so the reply states what was really dropped.
        let queued = Queued::measure(conn, &[job_id.to_string()], None).await?;
        let Some(outcome) = crate::cancel::cancel_round(job_id, &caller).await? else {
            anyhow::bail!("usage: research round `{job_id}` is not this holder's work");
        };
        match outcome {
            crate::cancel::CancelOutcome::Swept => Ok(format!(
                "Stopped research round `{job_id}`{}.",
                queued.clause("result")
            )),
            crate::cancel::CancelOutcome::Signalled => {
                Ok(format!("Stopped research round `{job_id}`."))
            }
        }
    }

    /// Stop a deep research round: a live orchestrator ends at its next stage boundary and delivers
    /// nothing, and with none alive the run's rows and its queued result are swept.
    async fn stop_deep_round(job_id: &str) -> Result<String> {
        // Measured before the cancel sweeps anything.
        let queued =
            Queued::measure(&crate::session::store().conn, &[job_id.to_string()], None).await?;
        Ok(match crate::cancel::cancel_research_run(job_id).await {
            Ok(crate::cancel::CancelOutcome::Signalled) => format!(
                "Stopped research round `{job_id}` — it ends at its next stage boundary and \
                     delivers no report."
            ),
            Ok(crate::cancel::CancelOutcome::Swept) => {
                format!(
                    "Stopped research round `{job_id}`{}.",
                    queued.clause("result")
                )
            }
            Err(e) => {
                tracing::warn!(job = %job_id, error = %e, "Deep research cancel sweep failed");
                format!(
                    "Stopped research round `{job_id}` — the run is signalled, but its rows could \
                     not be swept and stay for the boot resume."
                )
            }
        })
    }

    /// Drop a finished round's undelivered result. The row under the id is the cleanup pass that
    /// took the folder over, and that pass is not `stop`'s to end.
    async fn stop_cleanup(job_id: &str) -> Result<String> {
        let conn = &crate::session::store().conn;
        // The run's result waits under the run's own id, which the cleanup pass reuses.
        let dropped = Self::withdraw_finished_round(
            conn,
            job_id,
            &[job_id.to_string(), crate::jobs::report_id(job_id)],
        )
        .await?;
        Ok(format!(
            "Stopped research round `{job_id}` — the cleanup pass keeps running{dropped}."
        ))
    }

    /// Withdraw the result a finished research round left waiting under `waiting_ids`, refusing
    /// when nothing of it is left to deliver; returns the reply's dropped-result clause.
    async fn withdraw_finished_round(
        conn: &Connection,
        job_id: &str,
        waiting_ids: &[String],
    ) -> Result<String> {
        let queued = Queued::measure(conn, waiting_ids, None).await?;
        anyhow::ensure!(
            !queued.reports.is_empty(),
            "usage: research round `{job_id}` is over and nothing of it is left to deliver"
        );
        crate::jobs::withdraw_pending(conn, &queued.ids).await?;
        Ok(queued.clause("result"))
    }

    /// End a chain: nothing of it is left to run, and the reports its steps queued are dropped. A
    /// finished chain has nothing left to end, so a stop that would end nothing and drop nothing is
    /// refused like its siblings; only a report still waiting makes it allowed.
    async fn stop_chain(job: &crate::jobs::JobRow) -> Result<String> {
        let job_id = job.id.as_str();
        let conn = &crate::session::store().conn;
        let queued = Queued::measure(conn, &crate::jobs::chain_report_ids(job_id), None).await?;
        let settled = record_settled(&job.status);
        anyhow::ensure!(
            !settled || !queued.reports.is_empty(),
            "usage: job `{job_id}` is already {} — `stop` does not end a finished record",
            state_phrase(&job.status)
        );
        // A finished chain has no step left to stop and nothing left to tear down: only the rows of
        // a report still on its way are `stop`'s.
        if settled {
            crate::jobs::stop_record(job_id, "its holder stopped it").await?;
        } else {
            crate::tools::chain::stop(job_id).await?;
        }
        crate::jobs::withdraw_pending(conn, &queued.ids).await?;
        Ok(format!(
            "Stopped job `{job_id}` — the chain is over and nothing of it is left to run{}.",
            queued.clause("report")
        ))
    }

    /// Whether a record is this holder's. What it produced and has not delivered decides it first: a
    /// queued envelope carries no caller, so the conversation it is addressed to is the whole
    /// ownership it has — and that is the same before and after the record's row moves on to a
    /// cleanup pass that names no asker.
    async fn owns(&self, conn: &Connection, job: &crate::jobs::JobRow) -> Result<bool> {
        for id in [job.id.clone(), crate::jobs::report_id(&job.id)] {
            if let Some((_, target)) = crate::jobs::pending_envelope(conn, &id).await? {
                return Ok(self.visible_job(&target, "", ""));
            }
        }
        Ok(self.visible_job(
            &job.target_agent_id,
            job.caller_agent_id.as_deref().unwrap_or_default(),
            &job.user_name,
        ))
    }

    /// `stop` a dispatched message: the conversations its record names are what it ends — but only
    /// the ones the record itself started. A shared conversation (a Manager, an Assistant, a direct
    /// chat, a ticket stage) also runs messages that are not this record's, so `stop` never ends one:
    /// a record whose work runs there is refused and left running, and a finished one only has its
    /// waiting report dropped.
    async fn stop_dispatch(conn: &Connection, job: &crate::jobs::JobRow) -> Result<String> {
        let job_id = job.id.as_str();
        let conversations = crate::jobs::conversations_of(conn, job).await?;
        let stoppable: Vec<&String> = conversations
            .iter()
            .filter(|agent_id| Self::record_owns(agent_id))
            .collect();
        let settled = record_settled(&job.status);
        let live: Vec<&String> = conversations
            .iter()
            .filter(|agent_id| Self::is_running(agent_id))
            .collect();
        // An unsettled record with no conversation running has not started: the handover still
        // waiting is the thing that would have started its work.
        let not_started = !settled && live.is_empty();
        // Measured whole before anything is decided, so a refused stop has touched nothing and an
        // allowed one deletes exactly what it measured.
        let queued = Queued::measure(conn, &[crate::jobs::report_id(job_id)], Some(job_id)).await?;
        // A settled record's own work is over, so a run in one of its conversations is a later
        // dispatch that took the same branch — not this record's to end.
        let running = !settled && stoppable.iter().any(|agent_id| live.contains(agent_id));
        // A record whose work runs in a shared conversation is refused and left running, whatever
        // its queue holds: `stop` cannot end that conversation.
        if stoppable.is_empty() && !settled && !live.is_empty() {
            anyhow::bail!(
                "usage: job `{job_id}` runs in {} — `stop` ends a branch, a research round or a \
                 dispatched job, and not that conversation",
                conversations
                    .iter()
                    .map(|id| format!("`{id}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
        // A finished record has nothing left to end: only a report waiting to be dropped is `stop`'s.
        anyhow::ensure!(
            !settled || !queued.reports.is_empty(),
            "usage: job `{job_id}` is already {} — `stop` does not end a finished record",
            state_phrase(&job.status)
        );
        if !settled {
            for agent_id in &stoppable {
                Self::stop_conversation(agent_id).await?;
            }
        }
        crate::jobs::stop_record(job_id, "its holder stopped it").await?;
        // Withdrawn last, so a failure above leaves the record and its queue as they were: the
        // deleted rows and the `stopped` record are both what a consumer refuses a copy by
        // ([`crate::jobs::envelope_wanted`]). A handover the work already started is withdrawn too
        // — the turn that took it holds its own copy — but it is not named as a dropped handover.
        crate::jobs::withdraw_pending(conn, &queued.ids).await?;
        let handover = if not_started {
            queued.handover_clause()
        } else {
            ""
        };
        Ok(if running {
            format!(
                "Stopped job `{job_id}` — it ends at its next round boundary{}.",
                queued.clause("report")
            )
        } else if stoppable.is_empty() {
            let tense = if settled { "ran" } else { "never ran" };
            format!(
                "Stopped job `{job_id}` — it {tense} in conversations `stop` does not end, and \
                 none of them is touched{}{handover}.",
                queued.clause("report")
            )
        } else {
            format!(
                "Stopped job `{job_id}` — nothing of it that `stop` ends was running{}{handover}.",
                queued.clause("report")
            )
        })
    }

    /// Whether a conversation is work the record itself started — a named branch, or a one-off
    /// custom role's run — rather than a shared conversation that other messages also run in.
    fn record_owns(agent_id: &str) -> bool {
        use crate::address::AgentAddress;
        AgentAddress::parse(agent_id).is_some_and(|address| {
            address.is_branch() || matches!(address, AgentAddress::CustomRoleRun { .. })
        })
    }

    /// Why `agent_id` is not work `stop` may end, when it is not one: `stop` ends a branch, a
    /// research round and a dispatched job, and nothing else.
    fn not_stoppable(agent_id: &str) -> String {
        use crate::address::AgentAddress;
        match AgentAddress::parse(agent_id) {
            Some(AgentAddress::Ticket { ticket, .. }) => format!(
                "`{agent_id}` is a stage agent of ticket `{ticket}` — the board owns its life; \
                 cancel the ticket there"
            ),
            Some(AgentAddress::Manager { workspace }) => format!(
                "`{agent_id}` is the Manager of `{workspace}` — its conversation is the \
                 workspace's own memory; `stop` ends a branch, a research round or a dispatched job"
            ),
            Some(AgentAddress::Assistant { .. }) => format!(
                "`{agent_id}` is an account's Assistant — its conversation is that account's own \
                 memory; `stop` ends a branch, a research round or a dispatched job"
            ),
            Some(AgentAddress::Discovery { .. }) => format!(
                "`{agent_id}` is a discovery pass of its workspace; `stop` ends a branch, a research \
                 round or a dispatched job"
            ),
            Some(AgentAddress::Cleanup { .. }) => format!(
                "`{agent_id}` is a cleanup pass; `stop` ends a branch, a research round or a \
                 dispatched job"
            ),
            Some(AgentAddress::AnalyzeVerifier { .. } | AgentAddress::ResearchVerifier { .. }) => {
                format!(
                    "`{agent_id}` is a research round's own participant — the round is stopped by its \
                 job id"
                )
            }
            _ => format!(
                "`{agent_id}` is a conversation of its own, not a branch, a research round or a \
                 dispatched job; `stop` ends only those"
            ),
        }
    }

    /// The identity a round's ownership is checked against. The command line has no session of its
    /// own: it runs the owner's Assistant toolset, so it acts as that Assistant — the session a round
    /// it dispatched reports to.
    fn stop_caller() -> String {
        if crate::agent::tool_command_line() {
            return crate::jobs::target_agent_id(
                None,
                crate::users::ADMIN_USER_NAME,
                Role::Assistant.as_str(),
                &crate::users::personal_workspace_struct(crate::users::ADMIN_USER_NAME).name,
            );
        }
        crate::agent::current_agent_id().unwrap_or_default()
    }

    /// Whether the conversation has a run in flight. Read only, so a stop that decides to refuse
    /// has touched nothing.
    fn is_running(agent_id: &str) -> bool {
        let launch = crate::work_unit::WorkUnit::launch(agent_id.to_string());
        AGENT_REGISTRY
            .list()
            .iter()
            .any(|handle| handle.agent_id == agent_id || handle.work == launch)
    }

    /// End the conversation: a branch through its own launch, anything else through the registry.
    async fn stop_conversation(agent_id: &str) -> Result<()> {
        if crate::address::AgentAddress::parse(agent_id).is_some_and(|address| address.is_branch())
        {
            crate::launch::stop(agent_id).await?;
        } else {
            AGENT_REGISTRY.cancel_by_agent_id(agent_id);
        }
        Ok(())
    }

    /// `result` — a branch's or a job's state, and the answer once it is finished. Never waits.
    async fn result(&self, args: &Value) -> Result<String> {
        if let Some(job_id) = get_opt_str(args, "job_id")
            .map(str::trim)
            .filter(|id| !id.is_empty())
        {
            return self.job_result(job_id).await;
        }
        let agent_id = self.resolve_named(args, "result", "answer").await?;
        if let Some(handle) = AGENT_REGISTRY
            .list()
            .into_iter()
            .find(|handle| handle.agent_id == agent_id)
        {
            return Ok(format!(
                "`{agent_id}` is running in {} — {}.",
                handle.workspace_name,
                handle.activity.as_deref().unwrap_or("working")
            ));
        }
        match crate::session::store()
            .get_last_message_tail(&agent_id)
            .await
        {
            Some((crate::ChatRole::Assistant, answer)) => Ok(format!(
                "`{agent_id}` is idle; its last answer:\n\n{answer}"
            )),
            Some(_) => Ok(format!("`{agent_id}` is idle and has no answer yet.")),
            None => Ok(format!(
                "`{agent_id}`: no conversation is recorded under that name."
            )),
        }
    }

    async fn job_result(&self, job_id: &str) -> Result<String> {
        let Some(crate::jobs::JobWithPayload {
            row: job,
            reason,
            answer,
        }) = crate::jobs::job_with_payload(&crate::session::store().conn, job_id).await?
        else {
            return Ok(format!(
                "Job `{job_id}`: unknown — no record is kept under that id."
            ));
        };
        anyhow::ensure!(
            self.owns(&crate::session::store().conn, &job).await?,
            "usage: `{job_id}` is not this holder's work"
        );
        anyhow::ensure!(
            is_dispatch_kind(&job.kind),
            "usage: job `{job_id}` is not a branch, a research round or a dispatched job — \
             `result` reads only those"
        );
        match job.kind.as_str() {
            ANALYZE_KIND | RESEARCH_KIND => {
                return Ok(format!(
                    "Job `{job_id}` is a research round ({}): its findings arrive on their own; \
                     `result` does not read them.",
                    state_phrase(&job.status)
                ));
            }
            RESEARCH_CLEANUP_KIND => {
                return Ok(format!(
                    "Job `{job_id}` — the round is over; its cleanup pass is {} (created {}).",
                    state_phrase(&job.status),
                    job.created_at
                ));
            }
            TURN_KIND | CHAIN_KIND => {}
            other => anyhow::bail!(
                "usage: job `{job_id}` is not a branch, a research round or a dispatched job \
                 (kind `{other}`) — `result` reads only those"
            ),
        }
        let state = crate::outcome::Outcome::parse(&job.status);
        if state == Some(crate::outcome::Outcome::Running) {
            return Ok(format!(
                "Job `{job_id}` is running (created {}).",
                job.created_at
            ));
        }
        // Only a settled record has a reason or an answer to report.
        let answer = answer.unwrap_or_default();
        let line = match state {
            Some(crate::outcome::Outcome::Done) if answer.is_empty() => format!(
                "Job `{job_id}` finished without an answer (settled {}).",
                job.updated_at
            ),
            Some(crate::outcome::Outcome::Done) => format!(
                "Job `{job_id}` finished with an answer (settled {}):\n\n{answer}",
                job.updated_at
            ),
            _ => {
                let reason = reason.unwrap_or_default();
                let reason = if reason.is_empty() {
                    String::new()
                } else {
                    format!(" — {reason}")
                };
                format!(
                    "Job `{job_id}` {}{reason} (settled {}).",
                    state_phrase(&job.status),
                    job.updated_at
                )
            }
        };
        Ok(line)
    }

    /// `message` — a note into an agent that already exists, injected at a running turn's next
    /// round boundary or starting a new turn; a branch that is not running starts with the note as
    /// its first step.
    async fn message(&self, ws: &Workspace, args: &Value) -> Result<String> {
        let note = crate::tools::get_dispatch_message(args)?;
        let sender = self.caller_role.as_str().to_string();
        let agent_id = if let Some(agent_id) = self.resolve_agent(args).await? {
            agent_id
        } else {
            // Nothing resolved: a custom role that has never run is still a role, and the note
            // starts it; any other spelling is refused rather than started as a branch named after
            // a typo.
            let spelled = Self::spelling(args, &["agent", "branch", "name"]);
            let Some(spelled) = spelled else {
                anyhow::bail!(
                    "usage: `message` needs `agent` (a branch name or agent id) or `name` (a \
                     custom role)"
                );
            };
            anyhow::ensure!(
                crate::custom_role::get(spelled).await?.is_some(),
                "usage: `{spelled}` names no agent, branch or custom role — hint: `list` shows the \
                 active ones, and `dispatch` starts a branch that has never run"
            );
            // A role that has never run has no conversation yet; its own memory is the address the
            // note starts.
            crate::address::AgentAddress::custom_role(spelled, None).id()
        };
        self.require_owned(&agent_id).await?;
        let address = crate::address::AgentAddress::parse(&agent_id);
        // Injected at the agent's next round boundary, exactly as a ticket comment is: the queue a
        // running conversation drains before each model call. The branch managed-workspace rule is
        // checked against the same live handle that takes the note.
        let allow_managed = crate::launch::in_pipeline_stage().then_some(ws);
        if crate::agent::message_router::route_note(&agent_id, &sender, note, allow_managed).await?
        {
            return Ok(format!(
                "Note delivered to `{agent_id}` — it joins a running turn at its next round \
                 boundary, before its next model call, if that turn can absorb messages; otherwise \
                 it starts a new turn after the current one ends."
            ));
        }
        let framed = crate::agent::format_note_message(&sender, note);
        match address {
            // Not running: a branch — or a continuous role's own conversation — starts with the
            // note as its first step, in the folder it already works in.
            Some(
                address @ (crate::address::AgentAddress::WorkerBranch { .. }
                | crate::address::AgentAddress::CustomRole { .. }),
            ) => {
                crate::launch::note(
                    ws,
                    &address,
                    &framed,
                    crate::agent::tool_delegation_launch(),
                )
                .await
            }
            // A ticket's stage agent has no queue of its own to wait in — the board owns its life.
            Some(crate::address::AgentAddress::Ticket { ticket, .. }) => anyhow::bail!(
                "usage: `{agent_id}` is a stage agent of ticket `{ticket}` — the board owns its \
                 life; comment on the ticket there"
            ),
            // Not a branch: the note waits in the conversation's own queue, exactly as any other
            // message addressed to it does.
            _ => {
                anyhow::ensure!(
                    crate::agent::message_router::queue_note(
                        &agent_id,
                        &sender,
                        note,
                        allow_managed
                    )
                    .await?,
                    "usage: `{agent_id}` is not running and nothing is recorded for it, so a note \
                     cannot reach it"
                );
                Ok(format!(
                    "Note queued for `{agent_id}` — it starts a new turn in that conversation."
                ))
            }
        }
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
            .collect::<Vec<String>>()
            .join("\n\n"))
    }

    async fn exec_delete_custom_role(&self, args: &Value) -> Result<String> {
        let name = get_str(args, "name")?;
        crate::workspace_profile::delete_role(name).await?;
        Ok(format!(
            "Deleted custom role '{name}'. Automations addressed to it can no longer wake anyone, and \
             the owner was notified through the assistant."
        ))
    }

    /// One `if`/`then` clause per action the holder has: the arguments that action cannot run
    /// without. `list` needs nothing beyond the action, so it states no clause.
    fn action_requirements(actions: &[AgentsAction], schema: &Value) -> Vec<Value> {
        let declared = |field: &str| schema["properties"].get(field).is_some();
        let mut clauses: Vec<Value> = Vec::new();
        for action in actions {
            let then = match action {
                AgentsAction::Dispatch => json!({ "required": ["message", "addressee"] }),
                AgentsAction::Message => {
                    let addresses: Vec<Value> = ["agent", "branch", "name"]
                        .into_iter()
                        .filter(|field| declared(field))
                        .map(|field| json!({ "required": [field] }))
                        .collect();
                    json!({ "required": ["message"], "anyOf": addresses })
                }
                AgentsAction::Research => json!({ "required": ["message"] }),
                AgentsAction::Stop | AgentsAction::Result => json!({
                    "anyOf": [{ "required": ["agent"] }, { "required": ["job_id"] }]
                }),
                AgentsAction::CreateCustomRole => {
                    json!({ "required": ["name", "prompt"] })
                }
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

/// One row of the active listing — the tool's `list` text and the Telegram `/agents` reply render
/// the same rows in their own ways.
struct ListingRow {
    kind: RowKind,
    /// The leading emoji the Telegram reply gives this row.
    emoji: &'static str,
    /// Who: the role label, the job's kind or the model call's purpose.
    label: String,
    workspace: String,
    /// What it is doing: a live agent's live state, a job's latest call; empty when there is none.
    activity: String,
    /// The branch identifier, when the entry is a branch.
    branch: Option<String>,
    /// The short ticket id the entry works on.
    ticket: Option<String>,
    /// The owning account, when the address or record names one.
    account: Option<String>,
    /// When the shown activity happened or was last updated.
    activity_at: Option<DateTime<Utc>>,
    /// When the entry started or was created.
    started_at: Option<DateTime<Utc>>,
    /// The agent id — the tool's `list` shows it; the Telegram reply never does.
    agent_id: String,
    /// The job id — the tool's `list` shows it; the Telegram reply never does.
    job_id: String,
}

#[derive(Debug, Clone, Copy)]
enum RowKind {
    Agent,
    ModelCall,
    Job,
}

/// The active rows of one listing, ordered most recent activity first.
struct ActiveListing {
    active: Vec<ListingRow>,
    jobs: Vec<ListingRow>,
}

impl ListingRow {
    /// The newest timestamp this row has, for ordering: its activity, else its start.
    fn at(&self) -> Option<DateTime<Utc>> {
        self.activity_at.or(self.started_at)
    }

    /// The relative age this row prints. A live agent's is its live activity's; its run start is
    /// not what it is doing now.
    fn age(&self, now: DateTime<Utc>) -> Option<String> {
        let at = match self.kind {
            RowKind::Agent => self.activity_at?,
            RowKind::ModelCall | RowKind::Job => self.at()?,
        };
        Some(format_age(now.signed_duration_since(at)))
    }
}

/// Order rows most recent activity first; rows with no timestamp go after, in a stable tie-break.
fn sorted_rows(mut rows: Vec<ListingRow>) -> Vec<ListingRow> {
    rows.sort_by(|a, b| {
        b.at()
            .cmp(&a.at())
            .then_with(|| a.label.cmp(&b.label))
            .then_with(|| a.workspace.cmp(&b.workspace))
            .then_with(|| a.agent_id.cmp(&b.agent_id))
            .then_with(|| a.job_id.cmp(&b.job_id))
    });
    rows
}

/// A relative age label: "12s ago", "3m ago", "2h ago", "3d ago".
fn format_age(age: chrono::Duration) -> String {
    let secs = age.num_seconds().max(0);
    if secs < 60 {
        format!("{secs}s ago")
    } else if secs < 3600 {
        format!("{}m ago", secs / 60)
    } else if secs < 86_400 {
        format!("{}h ago", secs / 3600)
    } else {
        format!("{}d ago", secs / 86_400)
    }
}

/// The leading emoji for a live agent role.
fn role_emoji(role: &str) -> &'static str {
    let Ok(role) = role.parse::<Role>() else {
        return "🔹";
    };
    match role {
        Role::Manager => "🧭",
        Role::Engineer => "🔨",
        Role::Analyst => "🔍",
        Role::Worker => "🛠️",
        Role::Qa => "🎯",
        Role::Reviewer => "👀",
        Role::Discovery => "🗺️",
        Role::Maintainer => "🧹",
        Role::Sanitation => "🧼",
        Role::Assistant => "🤖",
        Role::Custom => "✨",
    }
}

/// The leading emoji for a dispatched job, by its kind.
fn job_emoji(kind: &str) -> &'static str {
    match kind {
        TURN_KIND => "💬",
        CHAIN_KIND => "🔗",
        ANALYZE_KIND => "🔎",
        RESEARCH_KIND => "🔬",
        RESEARCH_CLEANUP_KIND => "🧹",
        _ => "📨",
    }
}

/// The account a personal workspace names (`personal:<user>`).
fn workspace_account(workspace: &str) -> Option<String> {
    crate::users::personal_user_name(workspace)
        .filter(|user| !user.is_empty())
        .map(str::to_string)
}

/// The `list` action's text: one row per entry, carrying the agent and job ids the tool addresses.
fn render_tool_listing(listing: &ActiveListing, now: DateTime<Utc>) -> String {
    let mut out = String::new();
    if !listing.active.is_empty() {
        let _ = writeln!(out, "Active agents ({}):", listing.active.len());
        for row in &listing.active {
            let _ = writeln!(out, "{}", render_tool_row(row, now));
        }
    }
    if listing.jobs.is_empty() {
        if listing.active.is_empty() {
            out.push_str("No agent and no dispatched job is active.");
        }
    } else {
        let _ = writeln!(out, "\nDispatched jobs ({}):", listing.jobs.len());
        for row in &listing.jobs {
            let _ = writeln!(out, "{}", render_tool_row(row, now));
        }
    }
    out
}

/// One tool row: the id-addressed line for an agent, a job or a model call.
fn render_tool_row(row: &ListingRow, now: DateTime<Utc>) -> String {
    let mut parts = Vec::new();
    match row.kind {
        RowKind::Agent => {
            parts.push(format!(
                "- {} `{}` in {}",
                row.label, row.agent_id, row.workspace
            ));
            if let Some(branch) = &row.branch {
                parts.push(format!("branch {branch}"));
            }
            let doing = tool_activity(row, now);
            if !doing.is_empty() {
                parts.push(doing);
            }
        }
        RowKind::ModelCall => {
            parts.push(format!("- {}", row.label));
            parts.push(format!("a model call in flight in {}", row.workspace));
        }
        RowKind::Job => {
            parts.push(format!("- job `{}`", row.job_id));
            parts.push(format!("{} in {}", row.label, row.workspace));
            if let Some(started) = row.started_at {
                parts.push(format_age(now.signed_duration_since(started)));
            }
            let latest = tool_activity(row, now);
            if !latest.is_empty() {
                parts.push(format!("latest: {latest}"));
            }
        }
    }
    let line = parts.join(" — ");
    if let Some(ticket) = &row.ticket {
        format!("{line} [ticket {ticket}]")
    } else {
        line
    }
}

/// The tool row's "what it is doing" text: the activity and, when its time is known, its age.
fn tool_activity(row: &ListingRow, now: DateTime<Utc>) -> String {
    if row.activity.is_empty() {
        return String::new();
    }
    match row.activity_at {
        Some(at) => format!(
            "{} {}",
            row.activity,
            format_age(now.signed_duration_since(at))
        ),
        None => row.activity.clone(),
    }
}

/// The Telegram `/agents` reply: active agents and in-flight model calls, one line per entry, no
/// internal ids and relative times. Dispatched jobs are not shown. The admin sees another
/// account's name on rows that are not its own.
fn render_telegram_listing(listing: &ActiveListing, viewer: &str, now: DateTime<Utc>) -> String {
    if listing.active.is_empty() {
        return "No active agents.".to_string();
    }
    let mut lines = vec![format!("Active agents ({}):", listing.active.len())];
    lines.extend(
        listing
            .active
            .iter()
            .map(|row| render_telegram_row(row, now, viewer)),
    );
    lines.join("\n")
}

/// One Telegram row: leading emoji, the short ticket id when there is one, who/where/what and the
/// relative time. No internal id is printed.
fn render_telegram_row(row: &ListingRow, now: DateTime<Utc>, viewer: &str) -> String {
    let mut line = format!("{} ", row.emoji);
    if let Some(ticket) = &row.ticket {
        let _ = write!(line, "`{ticket}` ");
    }
    let _ = write!(line, "{}", row.label);
    if let Some(account) = row.account.as_deref()
        && account != viewer
        && workspace_account(&row.workspace).as_deref() != Some(account)
    {
        let _ = write!(line, " ({account})");
    }
    if let Some(branch) = &row.branch {
        let _ = write!(line, " [{branch}]");
    }
    let _ = write!(line, " in {}", row.workspace);
    if !row.activity.is_empty() {
        let _ = write!(line, " — {}", row.activity);
    }
    if let Some(age) = row.age(now) {
        let _ = write!(line, " · {age}");
    }
    line
}

/// Whether a record's status says its work is over — the states `stop` does not end.
fn record_settled(status: &str) -> bool {
    matches!(
        crate::outcome::Outcome::parse(status),
        Some(
            crate::outcome::Outcome::Done
                | crate::outcome::Outcome::Empty
                | crate::outcome::Outcome::Failed
                | crate::outcome::Outcome::Stopped
        )
    )
}

/// A job record's state in words a reader understands — never the stored token, which is the
/// vocabulary's own spelling and not a message.
fn state_phrase(status: &str) -> &'static str {
    match crate::outcome::Outcome::parse(status) {
        Some(crate::outcome::Outcome::Running) => "still running",
        Some(crate::outcome::Outcome::Done) => "finished",
        Some(crate::outcome::Outcome::Empty) => "finished without an answer",
        Some(crate::outcome::Outcome::Stopped) => "stopped",
        Some(crate::outcome::Outcome::Deferred) => "deferred",
        Some(crate::outcome::Outcome::Superseded) => "superseded by another run",
        Some(crate::outcome::Outcome::Failed) => "failed",
        None => "in an unrecognised state",
    }
}

/// The account segment an agent id belongs to: the owner's own, a guest's, or empty where the id
/// does not decide it.
fn caller_user(agent_id: &str) -> String {
    crate::address::AgentAddress::parse(agent_id)
        .and_then(|address| address.user_name().map(str::to_string))
        .unwrap_or_default()
}

/// Append a clause to a property's description, inserting the property when it is not declared
/// yet: one field can serve several actions of the same tool.
fn append_description(properties: &mut serde_json::Map<String, Value>, key: &str, clause: &str) {
    match properties.get_mut(key).and_then(Value::as_object_mut) {
        Some(property) => {
            let existing = property
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .trim()
                .to_string();
            let description = if existing.is_empty() {
                clause.to_string()
            } else {
                format!("{existing} {clause}")
            };
            property.insert("description".to_string(), Value::String(description));
        }
        None => {
            properties.insert(key.to_string(), string_property(clause));
        }
    }
}

/// One optional dispatch argument's description, grouped by the addressees that share its note.
fn send_argument_description(send: &SendTool, arg: Argument) -> Option<String> {
    if !send.declares(arg) {
        return None;
    }
    let takers: Vec<(Addressee, &'static Requirement)> = Addressee::OFFERED
        .into_iter()
        .filter(|addressee| send.kinds.contains(addressee))
        .filter_map(|addressee| {
            addressee
                .requirements()
                .iter()
                .find(|requirement| requirement.arg == arg)
                .map(|requirement| (addressee, requirement))
        })
        .collect();
    let mut grouped: Vec<(Vec<&'static str>, &'static Requirement)> = Vec::new();
    for (addressee, requirement) in &takers {
        let same = grouped
            .iter_mut()
            .find(|(_, held)| held.note == requirement.note);
        match same {
            Some((labels, _)) => labels.push(addressee.as_str()),
            None => grouped.push((vec![addressee.as_str()], requirement)),
        }
    }
    let parts: Vec<String> = grouped
        .iter()
        .map(|(labels, requirement)| {
            let names = labels
                .iter()
                .map(|label| format!("`{label}`"))
                .collect::<Vec<_>>()
                .join("/");
            format!("{names}: {}", requirement.note)
        })
        .collect();
    Some(parts.join("; "))
}

const PLACE_LEAD: &str = "The folder the work runs in: ";
const PLACE_RESEARCH: &str =
    "for `research`, where the round runs (`quick` only — a `deep` round refuses `place`). ";
const PLACE_MANAGED: &str =
    "A managed workspace is entered from outside its pipeline only through its Manager";
const PLACE_REFERENCE: &str = "The `agents` reference on `place` has ";

/// The `place` argument's description, shared by the dispatch and research schemas: only the
/// clauses naming each addressee differ.
fn place_description(dispatch: bool) -> String {
    if dispatch {
        format!(
            "{PLACE_LEAD}for `dispatch`, where the addressee works (for `manager`, the managed \
             workspace); {PLACE_RESEARCH}{PLACE_MANAGED}: a worker, custom role or research round \
             pointed at one is refused, while a pipeline stage's own dispatch or quick research may \
             use its own. Omit to use your own workspace. {PLACE_REFERENCE}each addressee's rules."
        )
    } else {
        format!(
            "{PLACE_LEAD}{PLACE_RESEARCH}{PLACE_MANAGED}; a pipeline stage's own quick research \
             may use its own. Omit to run in your own workspace. {PLACE_REFERENCE}the exact rules."
        )
    }
}

#[async_trait]
impl Tool for AgentsTool {
    fn name(&self) -> &'static str {
        NAME
    }

    /// A dispatch and a note go into the calling turn's conversation.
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
        let mut properties = serde_json::Map::new();
        let mut description = String::from(
            "`dispatch` starts or continues a conversation; `message` puts a note into an agent \
             at a running turn's next round boundary or as a new turn; `research` runs a research \
             round; `list` shows every active agent and job; `stop` ends a branch, a round or a \
             job at its next round boundary; `result` reads a branch's or a job's state and answer.",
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
        let carries_text = self.actions.iter().any(|action| {
            matches!(
                action,
                AgentsAction::Dispatch | AgentsAction::Message | AgentsAction::Research
            )
        });
        if carries_text {
            properties.insert(
                "message".to_string(),
                string_property(
                    "The work of a `dispatch`, the note of a `message`, the question of a \
                     `research` — self-contained: the addressee sees this text and nothing of this \
                     conversation.",
                ),
            );
        }
        let names_an_agent = self.actions.iter().any(|action| {
            matches!(
                action,
                AgentsAction::Message | AgentsAction::Stop | AgentsAction::Result
            )
        });
        let names_a_job = self
            .actions
            .iter()
            .any(|action| matches!(action, AgentsAction::Stop | AgentsAction::Result));
        if names_an_agent {
            properties.insert(
                "agent".to_string(),
                string_property(
                    "(message / stop / result) The branch name or the agent id, as `list` shows \
                     it.",
                ),
            );
            if self.send.is_none() {
                properties.insert(
                    "branch".to_string(),
                    string_property(
                        "(message / stop / result) The branch name, when that is what the call \
                         addresses.",
                    ),
                );
            }
        }
        if names_a_job {
            properties.insert(
                "job_id".to_string(),
                string_property("(stop / result) The id a dispatch's acknowledgement printed."),
            );
        }
        // The dispatch engine's own choices and optional arguments, declared here once.
        if let Some(send) = &self.send {
            let clauses: Vec<String> = send
                .kinds
                .iter()
                .map(|addressee| format!("`{}` {}", addressee.as_str(), addressee.clause()))
                .collect();
            properties.insert(
                Addressee::ARG.to_string(),
                json!({
                    "type": "string",
                    "enum": send.kinds.iter().map(|addressee| addressee.as_str()).collect::<Vec<_>>(),
                    "description": format!("Who receives it. {}", clauses.join("; ")),
                }),
            );
            for arg in Argument::ALL {
                let description = if arg == Argument::Place {
                    send.declares(arg).then(|| place_description(true))
                } else {
                    send_argument_description(send, arg)
                };
                if let Some(description) = description {
                    properties.insert(arg.as_str().to_string(), string_property(description));
                }
            }
            if send.caller_role.is_owner_assistant() {
                properties.insert(
                    crate::tools::send::FOR_ARG.to_string(),
                    json!({
                        "type": ["object", "string"],
                        "description": crate::prompt::load_prompt("tool/agents_for_schema.md").trim(),
                    }),
                );
                properties.insert(
                    crate::extract::ARG.to_string(),
                    json!({
                        "type": ["object", "string"],
                        "description": crate::prompt::load_prompt("tool/agents_extract_schema.md").trim(),
                    }),
                );
            }
        }
        // `message` starts a custom role that has never run from its name; the property may
        // already stand for `dispatch`'s `role`/`guest` addresses, so its clause is appended.
        if self.actions.contains(&AgentsAction::Message) {
            append_description(&mut properties, "name", MESSAGE_NAME_NOTE);
        }
        // The research engine's own choices and optional argument.
        if let Some(research) = &self.research {
            if research.kinds.len() > 1 {
                let choices: Vec<&str> =
                    research.kinds.iter().map(|depth| depth.as_str()).collect();
                properties.insert(
                    AnalyzeDepth::ARG.to_string(),
                    json!({
                        "type": "string",
                        "enum": choices,
                        "description": "`quick` one round, `deep` multi-round"
                    }),
                );
            }
            if research.accepts_place {
                properties
                    .entry("place".to_string())
                    .or_insert_with(|| string_property(place_description(false)));
            }
        }
        // The custom-role actions' own arguments: the admin Assistant's alone.
        if self.manages_custom_roles() {
            append_description(
                &mut properties,
                "name",
                "(create_custom_role / update_custom_role / delete_custom_role) The custom role's \
                 name.",
            );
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
        let clauses = Self::action_requirements(&self.actions, &schema);
        if !clauses.is_empty() {
            schema["allOf"] = Value::Array(clauses);
        }
        schema
    }

    /// A listing, a round's findings and an answer are cut only by the engines that bound them.
    fn preserve_full_output(&self) -> bool {
        true
    }

    async fn execute(&self, ws: &Workspace, args: Value) -> Result<String> {
        let action = self.action_of(&args)?;
        if matches!(
            action,
            AgentsAction::CreateCustomRole
                | AgentsAction::UpdateCustomRole
                | AgentsAction::ListCustomRoles
                | AgentsAction::DeleteCustomRole
        ) {
            super::refuse_unknown_fields(&self.parameters_schema(), &args, REFERENCE_HINT)?;
        }
        match action {
            AgentsAction::Dispatch => {
                let Some(send) = &self.send else {
                    anyhow::bail!("usage: this holder may not dispatch");
                };
                send.execute(ws, Self::without_action(&args)).await
            }
            AgentsAction::Research => {
                let Some(research) = &self.research else {
                    anyhow::bail!("usage: this holder may not research");
                };
                // A round's acknowledgement names `stop` only to a holder that has it.
                let stops = self.actions.contains(&AgentsAction::Stop);
                research
                    .execute(ws, Self::without_action(&args), stops)
                    .await
            }
            AgentsAction::Message => self.message(ws, &args).await,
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

    /// A workspace name may hold only ASCII letters and underscores; a generated suffix can hold
    /// digits too.
    fn letters() -> String {
        crate::generate_suffix()
            .chars()
            .filter(char::is_ascii_alphabetic)
            .collect()
    }

    fn actions(tool: &AgentsTool) -> Vec<String> {
        tool.parameters_schema()["properties"]["action"]["enum"]
            .as_array()
            .expect("the action enum")
            .iter()
            .map(|value| value.as_str().expect("a string").to_string())
            .collect()
    }

    #[test]
    fn every_holder_gets_list_and_only_its_own_actions() {
        assert_eq!(
            actions(&AgentsTool::admin()),
            [
                "dispatch",
                "message",
                "research",
                "list",
                "stop",
                "result",
                "create_custom_role",
                "update_custom_role",
                "list_custom_roles",
                "delete_custom_role"
            ]
        );
        assert_eq!(
            actions(&AgentsTool::guest()),
            ["research", "list", "stop", "result"],
            "a guest never gains dispatch or message"
        );
        assert_eq!(
            actions(&AgentsTool::engineer()),
            ["dispatch", "research", "list", "stop"]
        );
        assert_eq!(
            actions(&AgentsTool::manager()),
            ["research", "list", "stop"]
        );
        assert_eq!(
            actions(&AgentsTool::maintainer()),
            ["research", "list", "stop"]
        );
        assert_eq!(
            actions(&AgentsTool::granted(&[AgentsKind::ResearchQuick])),
            ["research", "list"]
        );
        assert_eq!(
            actions(&AgentsTool::granted(&[AgentsKind::List])),
            ["list"],
            "a stored `agents:list` grant still builds the tool with its list"
        );
        assert_eq!(
            actions(&AgentsTool::granted(&[AgentsKind::Dispatch(
                Addressee::Worker
            )])),
            ["dispatch", "list"]
        );
    }

    /// The custom-role actions are the admin Assistant's alone: every other holder neither sees
    /// their names or fields nor can call them.
    #[test]
    fn custom_role_actions_are_the_admin_assistants_alone() {
        let custom_role_actions = [
            "create_custom_role",
            "update_custom_role",
            "list_custom_roles",
            "delete_custom_role",
        ];
        let non_admin = [
            AgentsTool::guest(),
            AgentsTool::engineer(),
            AgentsTool::manager(),
            AgentsTool::maintainer(),
            AgentsTool::granted(&[AgentsKind::Dispatch(Addressee::Worker), AgentsKind::Message]),
        ];
        for tool in non_admin {
            let schema = tool.parameters_schema();
            let actions = schema["properties"]["action"]["enum"]
                .as_array()
                .expect("the action enum");
            for action in custom_role_actions {
                assert!(
                    !actions.iter().any(|value| value == action),
                    "a non-admin holder must not be offered `{action}`"
                );
            }
            for field in ["prompt", "tools", "behavior"] {
                assert!(
                    schema["properties"].get(field).is_none(),
                    "a non-admin holder must not be offered `{field}`"
                );
            }
        }

        let admin = AgentsTool::admin().parameters_schema();
        for action in custom_role_actions {
            assert!(
                admin["properties"]["action"]["enum"]
                    .as_array()
                    .expect("the action enum")
                    .iter()
                    .any(|value| value == action),
                "the admin Assistant must be offered `{action}`"
            );
        }
        for field in ["name", "prompt", "tools", "behavior"] {
            assert!(
                admin["properties"].get(field).is_some(),
                "the admin Assistant must be offered `{field}`"
            );
        }
        let name = admin["properties"]["name"]["description"]
            .as_str()
            .expect("the name description");
        assert!(
            name.contains("message") && name.contains("create_custom_role"),
            "the admin's `name` serves both `message` and the custom-role actions: {name}"
        );
    }

    /// A guessed field of a custom-role action is refused by name instead of silently doing less.
    #[tokio::test]
    async fn a_custom_role_action_refuses_a_guessed_field() {
        let ws = crate::workspace::test_ws("agents-custom-role-fields");
        let err = AgentsTool::admin()
            .execute(
                &ws,
                json!({
                    "action": "create_custom_role",
                    "name": "reviewer",
                    "prompt": "Review things",
                    "tool": "image_gen"
                }),
            )
            .await
            .expect_err("`tool` is no field of create_custom_role");
        assert!(
            err.to_string().contains("unknown field 'tool'")
                && err.to_string().contains("reference"),
            "got: {err}"
        );
    }

    #[test]
    fn a_guest_is_offered_no_addressee_and_no_place() {
        let schema = AgentsTool::guest().parameters_schema();
        let properties = schema["properties"].as_object().expect("properties");
        assert!(!properties.contains_key("addressee"));
        assert!(
            !properties.contains_key("place"),
            "a guest's round runs in its own workspace"
        );
        assert!(properties.contains_key("message"));
    }

    #[test]
    fn the_research_action_no_longer_carries_a_cancel() {
        let tool = AgentsTool::admin();
        let schema = tool.parameters_schema();
        let properties = schema["properties"].as_object().expect("properties");
        assert!(properties.contains_key("depth"), "the depth stays");
        assert!(
            !properties["action"]["enum"]
                .as_array()
                .expect("enum")
                .iter()
                .any(|value| value == "cancel"),
            "ending a round is `stop`, the only door"
        );
    }

    /// A guest sees its own account's work and nothing else; a custom role sees its own branches.
    /// A research round carries no account in its id, so a job is owned by the call that started it.
    #[test]
    fn a_holder_confined_to_its_own_work_sees_only_that() {
        let guest = AgentsTool::guest();
        let me = crate::address::AgentAddress::assistant("guest-one").id();
        let other = crate::address::AgentAddress::assistant("someone").id();
        crate::agent::CURRENT_TOOL_AGENT_ID.sync_scope(Some(me.clone()), || {
            assert!(guest.visible(&me), "its own conversation");
            assert!(!guest.visible(&other), "another account's Assistant");
            assert!(!guest.visible("worker_some-branch"), "a worker branch");
            assert!(
                guest.visible_job("analyze_ws_round_analyst", &me, "guest-one"),
                "a round this account dispatched"
            );
            assert!(
                !guest.visible_job("analyze_ws_round_analyst", &other, "someone"),
                "another account's round"
            );
            assert!(guest.visible_workspace("personal:guest-one"));
            assert!(!guest.visible_workspace("personal:someone"));
        });

        let role = AgentsTool::granted(&[AgentsKind::List, AgentsKind::Result]);
        crate::agent::CURRENT_TOOL_AGENT_ID.sync_scope(Some("role_writer".to_string()), || {
            assert!(role.visible("role_writer:step-1"), "its own branch");
            assert!(!role.visible("role_other:step-1"), "another role's branch");
            assert!(role.visible_job("worker_x", "role_writer", "owner"));
            assert!(!role.visible_job("worker_x", "role_other", "owner"));
        });
    }

    /// A confined holder sees the branch its own dispatch started. The branch address carries no
    /// account and an agent's dispatch opens no job record, so the asker its launch records is what
    /// says whose work it is — the same record the production launch writes.
    #[tokio::test]
    async fn a_confined_holder_sees_the_branch_its_own_dispatch_started() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let store = crate::session::store();
        let asker = crate::agent::message_router::Asker {
            launch_id: None,
            agent_id: "role_writer".to_string(),
            role: Role::Custom,
            name: "writer".to_string(),
            identifier: None,
            workspace: "agents_ws".to_string(),
        };
        store
            .claim_worker_branch("own_branch")
            .await
            .expect("the branch's row");
        let launch = crate::Launch {
            id: Some("lr_own_branch".to_string()),
            identifier: Some("own_branch".to_string()),
            reply_to: Some(Box::new(asker)),
            workspace_name: "agents_ws".to_string(),
            user_name: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "gui".to_string(),
            ..crate::util::test::launch(Role::Worker, "worker_own_branch")
        };
        crate::util::test::save_launch_on_branch(&launch, "worker_own_branch").await;

        let tool = AgentsTool::granted(&[AgentsKind::List, AgentsKind::Stop, AgentsKind::Result]);
        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some("role_writer".to_string()), async {
                assert!(
                    !tool.visible("worker_own_branch"),
                    "the address alone says nothing about whose work it is"
                );
                assert!(
                    tool.mine("worker_own_branch")
                        .await
                        .expect("read the record"),
                    "the branch this holder dispatched is its own work"
                );
                assert!(
                    !tool
                        .mine("worker_someone_elses")
                        .await
                        .expect("read the record"),
                    "another role's branch is not its own"
                );
            })
            .await;
    }

    /// A branch is its asker's from the moment it is launched: before its first turn writes the
    /// row's asker, the durable envelope it was launched with is the only record — and the row
    /// itself may not exist yet.
    #[tokio::test]
    async fn a_branch_is_its_askers_before_its_first_turn() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let conn = &crate::session::store().conn;
        let asker = crate::Launch {
            id: Some("lr_asker_launched_not_run".to_string()),
            name: "writer".to_string(),
            workspace_name: "agents_ws".to_string(),
            user_name: "owner".to_string(),
            channel: "gui".to_string(),
            ..crate::util::test::launch(Role::Custom, "role_writer")
        };
        let tx = conn.begin_tx().await.expect("begin the launch handover");
        crate::launch_record::save_tx(&tx, &asker)
            .await
            .expect("save the asking launch");
        let branch_launch = crate::Launch {
            id: Some("agents_launched_not_run".to_string()),
            identifier: Some("launched_not_run".to_string()),
            reply_to: Some(Box::new(crate::Asker::of(&asker, "agents_ws".to_string()))),
            workspace_name: "agents_ws".to_string(),
            user_name: "owner".to_string(),
            channel: "gui".to_string(),
            ..crate::util::test::launch(Role::Worker, "worker_launched_not_run")
        };
        crate::launch_record::save_tx(&tx, &branch_launch)
            .await
            .expect("save the branch launch");
        let envelope = crate::agent::message_router::AgentJob {
            delivered_bindings: Vec::new(),
            legacy_urgent: false,
            content: "do the thing".to_string(),
            workspace_name: "agents_ws".to_string(),
            user_name: "owner".to_string(),
            channel: "gui".to_string(),
            kind: crate::agent::message_router::MessageKind::UserMessage,
            role: Role::Worker,
            reply_target: None,
            pending_job_id: None,
            pause_notice_id: None,
            originating_workspace: None,
            launch_id: branch_launch.id.clone(),
            launch_own: true,
        };
        let params = crate::jobs::pending_job_params(
            "agents_launched_not_run",
            &envelope,
            "",
            branch_launch.id.as_deref(),
            &crate::db::now(),
        )
        .expect("encode the queued envelope");
        tx.execute(crate::jobs::PENDING_JOB_INSERT_SQL, params)
            .await
            .expect("the queued handover");
        tx.commit().await.expect("commit the launch handover");

        let tool = AgentsTool::granted(&[AgentsKind::List, AgentsKind::Stop, AgentsKind::Result]);
        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some("role_writer".to_string()), async {
                assert!(
                    tool.mine("worker_launched_not_run")
                        .await
                        .expect("read the record"),
                    "the branch its launch records it for is its own before its first turn"
                );
                assert!(
                    !tool
                        .mine("worker_someone_elses")
                        .await
                        .expect("read the record"),
                    "another role's branch is not its own"
                );
            })
            .await;
    }

    /// `stop` ends a branch, a research round or a dispatched job — and nothing else: an account's
    /// Assistant, a direct chat, a Manager and a ticket stage are somebody else's to end.
    #[test]
    fn stop_ends_only_a_branch_a_round_or_a_job() {
        use crate::address::AgentAddress;
        let not_stoppable = [
            AgentAddress::assistant("admin").id(),
            AgentAddress::manager("ws").id(),
            AgentAddress::ticket("t1", "engineer").id(),
            AgentAddress::maintainer("ws").id(),
            AgentAddress::direct("admin", "assistant", "personal:admin").id(),
            // The product's own passes and a round's own participants: a round is stopped by its
            // job id, never through the work it started.
            AgentAddress::discovery("ws", "analyst").id(),
            AgentAddress::cleanup("job-1").id(),
            AgentAddress::analyze_slot("ws", "round", 0, "analyst").id(),
            AgentAddress::research("ws", "topic").id(),
            AgentAddress::research_orchestrator("ws").id(),
        ];
        for address in not_stoppable {
            assert!(
                !AgentsTool::record_owns(&address),
                "{address} is not `stop`'s to end by name"
            );
        }
        let stoppable = [
            AgentAddress::worker_branch("a-branch").id(),
            AgentAddress::custom_role("writer", Some("step-1")).id(),
        ];
        for address in stoppable {
            assert!(
                AgentsTool::record_owns(&address),
                "{address} is `stop`'s to end"
            );
        }
    }

    /// A workspace's Manager holds `agents` with `stop`: the round it dispatched is its own work,
    /// recorded as its own so it can still be seen and ended.
    #[tokio::test]
    async fn a_manager_sees_the_round_it_dispatched() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let manager = crate::address::AgentAddress::manager("agents_ws").id();
        let tool = AgentsTool::manager();
        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some(manager.clone()), async {
                assert!(
                    tool.visible_job("", &manager, ""),
                    "the round it dispatched is its own work"
                );
                assert!(
                    !tool.visible_job("", "role_someone_else", ""),
                    "another holder's round is not"
                );
            })
            .await;
    }

    /// A note to a conversation that is not running needs the folder and role it last ran with;
    /// one with no record has none, so the note is refused rather than invented.
    #[tokio::test]
    async fn a_note_to_a_conversation_with_no_record_is_refused() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let manager = crate::address::AgentAddress::manager("agents_note_idle").id();
        crate::util::test::seed_session_metadata(
            &crate::session::store().conn,
            &manager,
            "manager",
            "agents_ws",
        )
        .await;
        let ctx = crate::session::store()
            .note_context(&manager)
            .await
            .expect("the record names where it runs");
        assert_eq!(ctx.workspace_name, "agents_ws");
        assert_eq!(ctx.role, Role::Manager);
        assert_eq!(ctx.user_name, crate::users::ADMIN_USER_NAME);
        assert!(
            crate::session::store()
                .note_context("manager_agents_nothing_recorded")
                .await
                .is_none(),
            "nothing recorded is nothing to queue a note in"
        );
    }

    /// The grant vocabulary and the parse are one declaration: every spelling parses back to its
    /// own kind, no spelling repeats, and nothing outside the table is grantable.
    #[test]
    fn one_declaration_produces_the_parse_and_the_grant_vocabulary() {
        // What the tool publishes is exactly what a stored grant may hold: one list, read back.
        assert_eq!(
            crate::tools::grants::kinds_of("agents"),
            Some(&AgentsKind::STRS[..]),
            "the grant grammar reads this table, never a second copy of it"
        );
        let stored = format!("agents:{}", AgentsKind::STRS.join(","));
        let parsed = crate::tools::grants::parse(std::slice::from_ref(&stored))
            .expect("the grammar accepts every kind the tool publishes");
        assert_eq!(
            crate::tools::grants::held_kinds(&parsed[0]),
            AgentsKind::STRS
                .iter()
                .map(|kind| (*kind).to_string())
                .collect::<Vec<_>>(),
            "no published kind is dropped or merged by the grammar"
        );
        let mut spellings = AgentsKind::STRS.to_vec();
        spellings.sort_unstable();
        spellings.dedup();
        assert_eq!(
            spellings.len(),
            AgentsKind::STRS.len(),
            "no spelling is listed twice"
        );
        for outside in ["dispatch:assistant", "dispatch:guest", "research:wide"] {
            assert_eq!(AgentsKind::parse(outside), None, "{outside} is not a kind");
        }
        assert!(
            !AgentsKind::STRS.contains(&"list"),
            "`list` is no longer offered: every holder has it"
        );
        assert_eq!(
            AgentsKind::ALL.len(),
            AgentsKind::STRS.len() + AgentsKind::LEGACY.len(),
            "every kind is either offered or a declared legacy spelling"
        );
        for legacy in AgentsKind::LEGACY {
            assert!(
                AgentsKind::ACCEPTED.contains(legacy) && !AgentsKind::STRS.contains(legacy),
                "`{legacy}` is accepted but not offered"
            );
        }
        assert_eq!(
            AgentsKind::parse("list"),
            Some(AgentsKind::List),
            "a stored `agents:list` spelling still parses"
        );
        let legacy = crate::tools::grants::parse(&["agents:list".to_string()])
            .expect("a stored `agents:list` grant still parses");
        assert_eq!(
            crate::tools::grants::held_kinds(&legacy[0]),
            ["list"],
            "the legacy kind is carried, not dropped"
        );
    }

    /// A holder granted only `agents:message` advertises the note and its addressee, and a
    /// research-only holder is offered no watch argument at all.
    #[test]
    fn the_schema_declares_each_actions_own_arguments_and_requirements() {
        let properties = |tool: &AgentsTool| {
            tool.parameters_schema()["properties"]
                .as_object()
                .cloned()
                .expect("properties")
        };
        let note = properties(&AgentsTool::granted(&[AgentsKind::Message]));
        assert!(note.contains_key("message"), "the note is declared");
        assert!(note.contains_key("agent"), "a note names its addressee");
        assert!(
            !note.contains_key("job_id") && !note.contains_key("addressee"),
            "a message-only holder watches and dispatches nothing: {note:?}"
        );
        let research = properties(&AgentsTool::granted(&[AgentsKind::ResearchDeep]));
        assert!(research.contains_key("message"));
        for watch in ["agent", "job_id", "branch"] {
            assert!(
                !research.contains_key(watch),
                "a research-only holder is offered no `{watch}`: {research:?}"
            );
        }

        let admin = AgentsTool::admin().parameters_schema();
        assert_eq!(admin["required"], json!(["action"]));
        let clauses = admin["allOf"].as_array().expect("per-action requirements");
        let clause = |action: &str| {
            clauses
                .iter()
                .find(|clause| clause["if"]["properties"]["action"]["const"] == action)
                .unwrap_or_else(|| panic!("`{action}` states its requirements"))
                .clone()
        };
        assert_eq!(
            clause("dispatch")["then"]["required"],
            json!(["message", "addressee"])
        );
        assert_eq!(clause("research")["then"]["required"], json!(["message"]));
        assert_eq!(
            clause("message")["then"]["anyOf"],
            json!([
                { "required": ["agent"] },
                { "required": ["branch"] },
                { "required": ["name"] }
            ]),
            "a note needs its text and an address"
        );
        assert_eq!(
            clause("stop")["then"]["anyOf"],
            json!([{ "required": ["agent"] }, { "required": ["job_id"] }]),
            "a stop names the agent or the job"
        );
        assert_eq!(clause("result")["then"], clause("stop")["then"]);
        assert!(
            clauses
                .iter()
                .all(|clause| clause["if"]["properties"]["action"]["const"] != "list"),
            "a listing needs nothing beyond the action"
        );
    }

    /// The product's logs store, opened once for the tests that read a latest action from it: the
    /// listing's one logs read, which the test stores do not otherwise initialise.
    async fn open_test_log_store() {
        static OPEN: tokio::sync::OnceCell<()> = tokio::sync::OnceCell::const_new();
        OPEN.get_or_init(|| async {
            if crate::logs::LOG_STORE.get().is_none() {
                let store = crate::logs::LogStore::open(crate::util::test::test_root())
                    .await
                    .expect("the logs store");
                let _ = crate::logs::LOG_STORE.set(store);
            }
        })
        .await;
    }

    /// A queued envelope under `id`, addressed to `target` — what a completed round leaves behind
    /// once its `jobs` row is gone.
    async fn queue_result(id: &str, target: &str, kind: crate::agent::message_router::MessageKind) {
        let envelope = crate::agent::message_router::AgentJob {
            delivered_bindings: Vec::new(),
            legacy_urgent: false,
            content: "the round's findings".to_string(),
            workspace_name: "agents_ws".to_string(),
            user_name: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "gui".to_string(),
            kind,
            role: Role::Assistant,
            reply_target: None,
            pending_job_id: Some(id.to_string()),
            pause_notice_id: None,
            originating_workspace: None,
            launch_id: None,
            launch_own: false,
        };
        let params =
            crate::jobs::pending_job_params(id, &envelope, target, None, &crate::db::now())
                .expect("encode the queued envelope");
        crate::session::store()
            .conn
            .execute(crate::jobs::PENDING_JOB_INSERT_SQL, params)
            .await
            .expect("seed the queued result");
    }

    /// A worker's report queued exactly as the router queues one for the owner's Assistant: the
    /// same envelope and the same id derivation, so the test asserts a shape production writes.
    async fn queue_report(record: &str) {
        let mut job = crate::agent::message_router::admin_assistant_job(
            "<worker-report>the answer</worker-report>".to_string(),
            crate::agent::message_router::MessageKind::ImplementResult,
            None,
        );
        let target = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        crate::agent::message_router::persist_and_stamp(
            &mut job,
            crate::jobs::report_id(record),
            &target,
        )
        .await
        .expect("the queued report");
    }

    /// A record of work `stop` and `result` do not own: the product's own maintenance.
    async fn seed_non_dispatch_record(id: &str) {
        let conn = &crate::session::store().conn;
        crate::jobs::spawn_job(
            conn,
            id,
            "the work",
            "agents_ws",
            crate::users::ADMIN_USER_NAME,
            "gui",
            Role::Engineer,
            &[],
            &crate::jobs::SpawnChild::Analyze,
            crate::jobs::Dispatch::default(),
        )
        .await
        .expect("the maintenance row");
        conn.execute(
            "UPDATE jobs SET kind = ?2 WHERE id = ?1",
            crate::db::params![id, crate::jobs::TEMP_CLEANUP_KIND],
        )
        .await
        .expect("mark the maintenance record");
    }

    /// A completed round deletes its `jobs` row and leaves its result queued: `stop` drops that
    /// result instead of refusing the id, and nothing is delivered afterwards.
    #[tokio::test]
    async fn stop_drops_a_result_that_was_produced_but_not_delivered() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let me = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        queue_result(
            "agents_stop_queued",
            &me,
            crate::agent::message_router::MessageKind::AnalyzeToolResult,
        )
        .await;

        let stopped = AgentsTool::admin()
            .stop_job("agents_stop_queued")
            .await
            .expect("a queued result is stoppable");
        assert!(
            stopped.contains("its undelivered result is dropped"),
            "got: {stopped}"
        );
        assert!(
            crate::jobs::pending_envelope(&crate::session::store().conn, "agents_stop_queued")
                .await
                .unwrap()
                .is_none(),
            "the queued result is gone, so neither the replay nor the delivery finds it"
        );

        // A queued result that is not this holder's work stays refused.
        queue_result(
            "agents_stop_foreign",
            &crate::address::AgentAddress::assistant("someone").id(),
            crate::agent::message_router::MessageKind::AnalyzeToolResult,
        )
        .await;
        let guest = AgentsTool::guest();
        let err = crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some(me.clone()), async {
                guest.stop_job("agents_stop_foreign").await
            })
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("not this holder's work"), "got: {err}");
        assert!(
            crate::jobs::pending_envelope(&crate::session::store().conn, "agents_stop_foreign")
                .await
                .unwrap()
                .is_some(),
            "a refused stop drops nothing"
        );

        // Nothing under the id at all keeps the refusal it always had.
        let err = AgentsTool::admin()
            .stop_job("agents_stop_unknown")
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("no job is recorded"), "got: {err}");
    }

    /// A deep research round stops through the one cancel: with no orchestrator alive to observe
    /// the signal, its durable rows go with it.
    #[tokio::test]
    async fn stop_of_a_deep_round_leaves_no_rows_behind() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let id = "agents_stop_deep";
        let conn = &crate::session::store().conn;
        crate::jobs::spawn_job(
            conn,
            id,
            "the round's question",
            "agents_ws",
            crate::users::ADMIN_USER_NAME,
            "gui",
            Role::Assistant,
            &[],
            &crate::jobs::SpawnChild::Research,
            crate::jobs::Dispatch::default(),
        )
        .await
        .expect("the round's row");

        let stopped = AgentsTool::admin()
            .stop_job(id)
            .await
            .expect("the round stops");
        assert_eq!(
            stopped,
            format!("Stopped research round `{id}`."),
            "nothing was queued, so the reply claims no drop"
        );
        assert!(
            !crate::util::test::job_row_exists(id).await,
            "the round's row is gone"
        );
        assert!(
            crate::jobs::pending_envelope(&crate::session::store().conn, id)
                .await
                .unwrap()
                .is_none(),
            "its queued result is dropped"
        );
    }

    /// A note addressed by a name a worker branch and a custom role share reaches the branch
    /// `resolve_agent` picked, never the role of the same spelling.
    #[tokio::test]
    async fn a_note_never_crosses_to_a_custom_role_of_the_same_name() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let name = "agents_shared_spelling";
        crate::custom_role::create(
            name,
            "Watch the machine.",
            &[],
            crate::custom_role::CustomRoleBehavior::OneOff,
        )
        .await
        .expect("create the role");
        // The branch has a conversation, so `resolve_agent` prefers it over the role's name.
        let branch = crate::address::AgentAddress::worker_branch(name).id();
        crate::util::test::seed_session_metadata(
            &crate::session::store().conn,
            &branch,
            "worker",
            "agents_ws",
        )
        .await;
        // A running branch: its registry handle lets the note take the mid-work queue, and the
        // inbox stands in for the turn that reads it.
        let _running = crate::util::test::RunningAgent::register(
            &branch,
            Role::Worker,
            &crate::workspace::test_ws("agents-note-branch"),
            crate::work_unit::WorkUnit::Turn,
        );
        let mut inbox = crate::agent::message_router::register_agent(&branch);
        let ws = crate::workspace::test_ws("agents-note");
        let delivered = AgentsTool::admin()
            .message(&ws, &json!({ "agent": name, "message": "a note" }))
            .await;
        let note = inbox.try_recv();
        crate::agent::message_router::unregister_agent(&branch);
        let _ = crate::jobs::delete_pending_jobs_for(&branch).await;

        let delivered = delivered.expect("the note is delivered");
        assert!(
            delivered.contains("next round boundary"),
            "the running branch takes the note where it works: {delivered}"
        );
        let note = note.expect("the branch's own inbox got the note");
        assert!(note.content.contains("a note"), "got: {}", note.content);
    }

    /// A note to a branch that is not running starts it in the folder the conversation already
    /// works in: the sender's folder never becomes the branch's.
    #[tokio::test]
    async fn a_note_keeps_the_folder_the_conversation_already_works_in() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let branch = crate::address::AgentAddress::worker_branch("agents_noted_home").id();
        crate::util::test::seed_session_metadata(
            &crate::session::store().conn,
            &branch,
            "worker",
            "personal:someone",
        )
        .await;
        // An inbox with no running agent keeps the launch queued: the note is dispatched durably and
        // nothing consumes it.
        let mut inbox = crate::agent::message_router::register_agent(&branch);
        let ws = crate::workspace::test_ws("agents-note-home");
        AgentsTool::admin()
            .message(
                &ws,
                &json!({ "agent": "agents_noted_home", "message": "a note" }),
            )
            .await
            .expect("the note starts the branch");
        let launch = inbox.try_recv().expect("the note's launch is routed");
        crate::agent::message_router::unregister_agent(&branch);
        let _ = crate::jobs::delete_pending_jobs_for(&branch).await;
        assert_eq!(
            launch.workspace_name, "personal:someone",
            "the note runs in the branch's own folder, never the sender's"
        );
    }

    /// A note into a live branch in a managed workspace obeys the launch rule: an external caller
    /// is refused, while a pipeline stage may note a branch in its own managed workspace.
    #[tokio::test]
    async fn a_note_to_a_live_branch_in_a_managed_workspace_needs_its_pipeline() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let dir = tempfile::TempDir::new().unwrap();
        let managed = crate::util::test::create_test_workspace(
            dir.path().to_str().unwrap(),
            "agents_msg_managed",
        )
        .await;
        let branch = crate::address::AgentAddress::worker_branch("agents_managed_msg").id();
        let _running = crate::util::test::RunningAgent::register(
            &branch,
            Role::Worker,
            &managed,
            crate::work_unit::WorkUnit::Turn,
        );
        let mut inbox = crate::agent::message_router::register_agent(&branch);
        let outside = crate::workspace::test_ws("agents_msg_outside");
        let refused = AgentsTool::admin()
            .message(
                &outside,
                &json!({ "agent": branch.clone(), "message": "a note" }),
            )
            .await
            .expect_err("an external note into a managed workspace is refused")
            .to_string();
        assert!(
            refused.contains(&managed.name),
            "the refusal names the managed workspace: {refused}"
        );
        assert!(
            refused.contains("Manager"),
            "the refusal names the Manager route: {refused}"
        );
        assert!(
            inbox.try_recv().is_err(),
            "the refused note never reaches the branch"
        );

        let delivered = crate::agent::CURRENT_TOOL_WORK
            .scope(
                crate::work_unit::WorkUnit::Ticket {
                    id: "agents_msg_ticket".to_string(),
                    title: None,
                    board: None,
                },
                AgentsTool::admin().message(
                    &managed,
                    &json!({ "agent": branch.clone(), "message": "a note" }),
                ),
            )
            .await
            .expect("a stage may note a branch in its own managed workspace");
        assert!(
            delivered.contains("next round boundary"),
            "the stage's note is delivered: {delivered}"
        );
        let note = inbox
            .try_recv()
            .expect("the stage's note reaches the branch's inbox");
        assert!(note.content.contains("a note"), "got: {}", note.content);
        crate::agent::message_router::unregister_agent(&branch);
    }

    /// The Manager is the sanctioned way into a managed workspace: a note to a live Manager is not
    /// refused by the branch rule, whichever workspace the caller works in.
    #[tokio::test]
    async fn a_note_to_a_live_manager_in_a_managed_workspace_is_allowed() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let dir = tempfile::TempDir::new().unwrap();
        let managed = crate::util::test::create_test_workspace(
            dir.path().to_str().unwrap(),
            "agents_msg_manager",
        )
        .await;
        let manager = crate::address::AgentAddress::manager(&managed.name).id();
        let _running = crate::util::test::RunningAgent::register(
            &manager,
            Role::Manager,
            &managed,
            crate::work_unit::WorkUnit::Turn,
        );
        let mut inbox = crate::agent::message_router::register_agent(&manager);
        let outside = crate::workspace::test_ws("agents_msg_manager_outside");
        let delivered = AgentsTool::admin()
            .message(
                &outside,
                &json!({ "agent": manager, "message": "a note for the manager" }),
            )
            .await
            .expect("the Manager route stays open");
        assert!(
            delivered.contains("next round boundary"),
            "the Manager's note is delivered: {delivered}"
        );
        let note = inbox
            .try_recv()
            .expect("the note reaches the Manager's inbox");
        assert!(
            note.content.contains("a note for the manager"),
            "got: {}",
            note.content
        );
        crate::agent::message_router::unregister_agent(&manager);
    }

    /// A one-off custom role run is a custom role for the managed-workspace note rule, live or
    /// queued, and the refusal names what was refused.
    #[tokio::test]
    async fn a_note_to_a_one_off_custom_role_in_a_managed_workspace_is_refused() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let dir = tempfile::TempDir::new().unwrap();
        let managed = crate::util::test::create_test_workspace(
            dir.path().to_str().unwrap(),
            &format!("agents_msg_run_{}", crate::generate_suffix()),
        )
        .await;
        let run = crate::address::AgentAddress::custom_role_run("auditor").id();
        let _running = crate::util::test::RunningAgent::register(
            &run,
            Role::Custom,
            &managed,
            crate::work_unit::WorkUnit::Turn,
        );
        let _inbox = crate::agent::message_router::register_agent(&run);
        let outside = crate::workspace::test_ws("agents_msg_run_outside");
        let refused = AgentsTool::admin()
            .message(
                &outside,
                &json!({ "agent": run.clone(), "message": "a note" }),
            )
            .await
            .expect_err("a live one-off custom role is refused from outside its pipeline")
            .to_string();
        assert!(
            refused.contains(&managed.name) && refused.contains("a note to a custom role"),
            "the refusal names the managed workspace and the refused note: {refused}"
        );
        crate::agent::message_router::unregister_agent(&run);

        let conn = &crate::session::store().conn;
        conn.execute(
            "INSERT INTO session_metadata (agent_id, last_activity, channel, user_name, \
             workspace_name, role, message_count) \
             VALUES (?1, ?2, 'gui', ?3, ?4, 'custom', 1)",
            crate::db::params![
                run.as_str(),
                crate::db::now(),
                crate::users::ADMIN_USER_NAME,
                managed.name.as_str()
            ],
        )
        .await
        .expect("seed the one-off role's session");
        let refused = AgentsTool::admin()
            .message(
                &outside,
                &json!({ "agent": run, "message": "a queued note" }),
            )
            .await
            .expect_err("a queued note to a one-off custom role is refused too")
            .to_string();
        assert!(
            refused.contains(&managed.name) && refused.contains("a note to a custom role"),
            "the queued refusal names the managed workspace: {refused}"
        );
    }

    /// A note to a spelling nothing resolves to is refused rather than started as a branch named
    /// after the typo.
    #[tokio::test]
    async fn a_note_to_a_name_nothing_resolves_to_is_refused() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let ws = crate::workspace::test_ws("agents-note-typo");
        let err = AgentsTool::admin()
            .message(
                &ws,
                &json!({ "agent": "no_such_agent_or_role", "message": "a note" }),
            )
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("names no agent, branch or custom role"),
            "got: {err}"
        );
    }

    /// A note to a workspace's Manager is not refused before its first turn: the address is the
    /// whole record there is, and the turn it starts is derived from it. An address naming no
    /// workspace is not resolved at all — a note queued into a typo would be acknowledged and then
    /// dropped.
    #[tokio::test]
    async fn a_manager_that_has_never_run_takes_a_note() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let (_dir, ws) = crate::util::test::temp_workspace(&[]);
        let workspace = format!("never_run_{}", letters());
        crate::workspace::store()
            .add(&workspace, &ws.path)
            .await
            .expect("the managed workspace");
        let manager = crate::address::AgentAddress::manager(&workspace).id();
        let tool = AgentsTool::admin();
        assert_eq!(
            tool.resolve_agent(&json!({ "agent": manager }))
                .await
                .expect("resolve the address"),
            Some(manager.clone()),
            "the address resolves without a session row"
        );
        assert_eq!(
            tool.resolve_agent(&json!({ "agent": "manager_no_such_workspace" }))
                .await
                .expect("resolve the address"),
            None,
            "an address naming no workspace is no agent"
        );
        let context = crate::session::NoteContext::of(&manager)
            .expect("a Manager's turn is derived from its address");
        assert_eq!(context.workspace_name, workspace);
        assert_eq!(context.role, Role::Manager);
        assert_eq!(context.user_name, crate::users::ADMIN_USER_NAME);
    }

    /// A custom role's branch is addressed by its bare identifier — and never guessed between two
    /// roles spelling the same one.
    #[tokio::test]
    async fn a_custom_roles_branch_resolves_by_its_bare_identifier() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let seed = |role: &'static str| async move {
            let id = crate::address::AgentAddress::custom_role(role, Some("step-1")).id();
            let mut launch = crate::util::test::launch(Role::Custom, &id);
            launch.name = role.to_string();
            launch.identifier = Some("step-1".to_string());
            launch.workspace_name = "agents_ws".to_string();
            launch.user_name = crate::users::ADMIN_USER_NAME.to_string();
            launch.channel = "gui".to_string();
            let conn = &crate::session::store().conn;
            crate::util::test::seed_session_metadata(conn, &id, "custom", "agents_ws").await;
            crate::util::test::save_test_launch_on_branch(&mut launch, &id).await;
            id
        };
        let tool = AgentsTool::admin();
        let branch = seed("agents_bare_role").await;
        assert_eq!(
            tool.resolve_agent(&json!({ "agent": "step-1" }))
                .await
                .unwrap(),
            Some(branch)
        );

        seed("agents_second_role").await;
        assert_eq!(
            tool.resolve_agent(&json!({ "agent": "step-1" }))
                .await
                .unwrap(),
            None,
            "two roles spelling one identifier are never guessed between"
        );
    }

    /// A ticket's stage agent belongs to the board: `stop` says so whether or not the agent is
    /// running right now, so a stage between rounds is never reported as stopped.
    #[tokio::test]
    async fn stop_refuses_a_ticket_stage_agent_even_between_rounds() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let agent_id = crate::address::AgentAddress::ticket("t1", Role::Engineer.as_str()).id();
        crate::util::test::seed_session_metadata(
            &crate::session::store().conn,
            &agent_id,
            "engineer",
            "agents_ws",
        )
        .await;
        let err = AgentsTool::admin()
            .stop(&json!({ "agent": agent_id }))
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("board owns its life"), "got: {err}");
    }

    /// A workspace's Manager is its permanent memory and the thing that runs the board, not a
    /// branch, a round or a job: `stop` refuses it by its address, running or not.
    #[tokio::test]
    async fn stop_refuses_a_workspace_manager() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let (_dir, ws) = crate::util::test::temp_workspace(&[]);
        let workspace = format!("stop_manager_{}", letters());
        crate::workspace::store()
            .add(&workspace, &ws.path)
            .await
            .expect("the managed workspace");
        let manager = crate::address::AgentAddress::manager(&workspace).id();
        let err = AgentsTool::admin()
            .stop(&json!({ "agent": manager }))
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("the workspace's own memory"), "got: {err}");
    }

    /// An account's Assistant is that account's own conversation, so `stop` refuses it by name and
    /// says which conversation it is.
    #[tokio::test]
    async fn stop_refuses_an_accounts_assistant() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let assistant = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        let err = AgentsTool::admin()
            .stop(&json!({ "agent": assistant }))
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("an account's Assistant"), "got: {err}");
    }

    /// A handover record (`turn`) names its work through its conversation pointer, not
    /// `target_agent_id`: stopping it stops the branch the record started, marks that branch stopped,
    /// and settles the record — never settles the record while the work runs on.
    #[tokio::test]
    async fn stop_of_a_handover_record_stops_the_branch_it_started() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let id = "agents_stop_turn";
        let conn = &crate::session::store().conn;
        let branch = crate::address::AgentAddress::worker_branch("stopped-by-record").id();
        let dispatch = crate::util::test::seed_handover_record(
            id,
            Role::Worker,
            &branch,
            "agents_ws",
            crate::outcome::Outcome::Running,
        )
        .await;
        // The handover's own envelope is still queued: a stopped record must not be replayable.
        crate::util::test::queue_handover(id, &dispatch).await;

        let stopped = AgentsTool::admin()
            .stop_job(id)
            .await
            .expect("the record stops");
        assert_eq!(
            stopped,
            format!(
                "Stopped job `{id}` — nothing of it that `stop` ends was running, and the handover that \
                 would have started it is dropped."
            ),
            "the branch was not running, so the reply claims no round boundary"
        );
        assert!(
            !crate::session::store()
                .session_exists(&branch)
                .await
                .unwrap(),
            "stopping a pending-only branch leaves no empty session row"
        );
        assert!(
            crate::jobs::pending_envelope(conn, id)
                .await
                .unwrap()
                .is_none(),
            "the record's queued envelope is dropped, so the boot replay cannot start it"
        );
        let row = crate::jobs::job_row(conn, id)
            .await
            .unwrap()
            .expect("the row");
        assert_eq!(row.status, crate::outcome::Outcome::Stopped.as_str());
    }

    /// A chain's record as `open_chain_record` opens it: one step, unsettled.
    async fn seed_chain_record(id: &str) {
        let chain = crate::launch::Chain {
            id: id.to_string(),
            task: "draft it".to_string(),
            user: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "cli".to_string(),
            workspace: "agents_ws".to_string(),
            inherited: None,
            current: crate::launch::Step::worker(),
            step: 1,
            next: Vec::new(),
            suppressed: false,
        };
        crate::jobs::open_chain_record(&chain)
            .await
            .expect("the chain's row");
    }

    /// A finished chain with nothing waiting has nothing left to end: `stop` refuses the id and
    /// leaves the record as it was. Only a report still on its way is `stop`'s to drop.
    #[tokio::test]
    async fn stop_of_a_finished_chain_refuses_until_a_report_is_waiting() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let conn = &crate::session::store().conn;
        let id = "agents_stop_chain_done";
        seed_chain_record(id).await;
        crate::jobs::settle_record_answered(id, crate::outcome::Outcome::Done, Some("the answer"))
            .await;

        let err = AgentsTool::admin()
            .stop_job(id)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("is already finished — `stop` does not end a finished record"),
            "got: {err}"
        );
        assert_eq!(
            crate::jobs::job_row(conn, id)
                .await
                .unwrap()
                .expect("the row stays")
                .status,
            crate::outcome::Outcome::Done.as_str(),
            "a refused stop leaves the finished chain as it was"
        );

        // The last step's report is still on its way: that is `stop`'s to drop.
        let step = crate::launch::record_id(id, 1);
        queue_report(&step).await;
        let stopped = AgentsTool::admin()
            .stop_job(id)
            .await
            .expect("a waiting report is the holder's to drop");
        assert!(
            stopped.starts_with(&format!(
                "Stopped job `{id}` — the chain is over and nothing of it is left to run, and its \
                 undelivered report is dropped"
            )),
            "got: {stopped}"
        );
        assert!(
            crate::jobs::pending_envelope(conn, &crate::jobs::report_id(&step))
                .await
                .unwrap()
                .is_none(),
            "the waiting report is gone"
        );
    }

    /// A chain still under way ends through `chain::stop`: its rows go and the reply says the chain
    /// is over.
    #[tokio::test]
    async fn stop_of_a_running_chain_ends_it() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let id = "agents_stop_chain_running";
        seed_chain_record(id).await;

        let stopped = AgentsTool::admin()
            .stop_job(id)
            .await
            .expect("a chain is a job `stop` ends");

        assert_eq!(
            stopped,
            format!("Stopped job `{id}` — the chain is over and nothing of it is left to run.")
        );
        let row = crate::jobs::job_row(&crate::session::store().conn, id)
            .await
            .unwrap()
            .expect("the row");
        assert_eq!(row.status, crate::outcome::Outcome::Stopped.as_str());
    }

    /// A record of work `stop` does not own — the product's own maintenance — is refused, so its
    /// work is never settled while it runs on.
    #[tokio::test]
    async fn stop_refuses_a_record_that_is_not_a_dispatch() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let id = "agents_stop_maintenance";
        let conn = &crate::session::store().conn;
        seed_non_dispatch_record(id).await;
        let err = AgentsTool::admin()
            .stop_job(id)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("is not a branch, a research round or a dispatched job"),
            "the refusal names why it is not a door: {err}"
        );
        let row = crate::jobs::job_row(conn, id)
            .await
            .unwrap()
            .expect("the row");
        assert_eq!(
            row.status,
            crate::outcome::Outcome::Running.as_str(),
            "the refused record is left exactly as it was"
        );

        // The guard does not depend on the row: with the record gone, a queued worker report is
        // still not a round result, so `stop` refuses it rather than deleting the engineer's answer.
        let orphan = "agents_stop_orphan";
        queue_result(
            orphan,
            crate::users::ADMIN_USER_NAME,
            crate::agent::message_router::MessageKind::ImplementResult,
        )
        .await;
        let err = AgentsTool::admin()
            .stop_job(orphan)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("is not a branch, a research round or a dispatched job"),
            "got: {err}"
        );
        assert!(
            crate::jobs::pending_envelope(conn, orphan)
                .await
                .unwrap()
                .is_some(),
            "a refused stop drops nothing"
        );
    }

    /// A dispatch whose work runs in a shared conversation — a Manager, an Assistant, a direct
    /// chat — is refused even while its handover row is still queued: the work runs on and its
    /// answer arrives, so stopping the record would report a stop over work that carries on.
    #[tokio::test]
    async fn stop_refuses_a_dispatch_that_runs_in_a_shared_conversation() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let conn = &crate::session::store().conn;
        let id = "agents_stop_shared";
        // A handover records its conversation in `conversation_agent_id`, never `target_agent_id`.
        let manager = crate::address::AgentAddress::manager("agents_ws").id();
        let dispatch = crate::util::test::seed_handover_record(
            id,
            Role::Manager,
            &manager,
            "agents_ws",
            crate::outcome::Outcome::Running,
        )
        .await;
        // The turn holds the handover — its row survives until the turn confirms it — so the queue
        // alone cannot make the record look like one that never started.
        crate::util::test::queue_handover(id, &dispatch).await;
        let (_dir, ws) = crate::util::test::temp_workspace(&[]);
        let _running = crate::util::test::RunningAgent::register(
            &manager,
            Role::Manager,
            &ws,
            crate::work_unit::WorkUnit::Turn,
        );

        let err = AgentsTool::admin()
            .stop_job(id)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(&manager),
            "the refusal names the conversation: {err}"
        );
        let row = crate::jobs::job_row(conn, id)
            .await
            .unwrap()
            .expect("the row");
        assert_eq!(
            row.status,
            crate::outcome::Outcome::Running.as_str(),
            "the record is left running, so the reply never claims a stop it did not make"
        );
        assert!(
            crate::jobs::pending_envelope(conn, id)
                .await
                .unwrap()
                .is_some(),
            "a refused stop drops nothing"
        );
    }

    /// A dispatch into a shared conversation that has not started is stopped all the same: its
    /// handover is dropped, and the reply says it never ran there instead of claiming a run.
    #[tokio::test]
    async fn stop_of_a_never_started_shared_dispatch_says_it_never_ran() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let conn = &crate::session::store().conn;
        let id = "agents_stop_shared_never_ran";
        let manager = crate::address::AgentAddress::manager("agents_ws").id();
        let dispatch = crate::util::test::seed_handover_record(
            id,
            Role::Manager,
            &manager,
            "agents_ws",
            crate::outcome::Outcome::Running,
        )
        .await;
        crate::util::test::queue_handover(id, &dispatch).await;

        let stopped = AgentsTool::admin()
            .stop_job(id)
            .await
            .expect("a record that has not run is the holder's to stop");

        assert_eq!(
            stopped,
            format!(
                "Stopped job `{id}` — it never ran in conversations `stop` does not end, and none \
                 of them is touched, and the handover that would have started it is dropped."
            )
        );
        assert!(
            crate::jobs::pending_envelope(conn, id)
                .await
                .unwrap()
                .is_none(),
            "the handover is dropped, so no consumer starts the stopped record"
        );
    }

    /// A finished shared-conversation dispatch has only its undelivered report left to drop: the
    /// reply says the conversation ran and was not touched, and the report is withdrawn.
    #[tokio::test]
    async fn stop_of_a_finished_shared_dispatch_drops_its_report() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let conn = &crate::session::store().conn;
        let id = "agents_stop_shared_finished";
        let manager = crate::address::AgentAddress::manager("agents_ws").id();
        crate::util::test::seed_handover_record(
            id,
            Role::Manager,
            &manager,
            "agents_ws",
            crate::outcome::Outcome::Done,
        )
        .await;
        queue_report(id).await;

        let stopped = AgentsTool::admin()
            .stop_job(id)
            .await
            .expect("a waiting report is the holder's to drop");

        assert_eq!(
            stopped,
            format!(
                "Stopped job `{id}` — it ran in conversations `stop` does not end, and none of \
                 them is touched, and its undelivered report is dropped."
            )
        );
        assert!(
            crate::jobs::pending_envelope(conn, &crate::jobs::report_id(id))
                .await
                .unwrap()
                .is_none(),
            "the waiting report is gone"
        );
    }

    /// A dispatch whose branch is already running ends at a round boundary: the handover row the
    /// turn took is withdrawn from the queue — no replay re-offers a stopped record — but the reply
    /// does not call it a handover that would have started the work.
    #[tokio::test]
    async fn stop_of_a_running_branch_dispatch_does_not_call_its_taken_handover_dropped() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let conn = &crate::session::store().conn;
        let id = "agents_stop_running_branch";
        let branch = crate::address::AgentAddress::worker_branch("running-stop").id();
        let dispatch = crate::util::test::seed_handover_record(
            id,
            Role::Worker,
            &branch,
            "agents_ws",
            crate::outcome::Outcome::Running,
        )
        .await;
        crate::util::test::queue_handover(id, &dispatch).await;
        let (_dir, ws) = crate::util::test::temp_workspace(&[]);
        let _running = crate::util::test::RunningAgent::register(
            &branch,
            Role::Worker,
            &ws,
            crate::work_unit::WorkUnit::Turn,
        );

        let stopped = AgentsTool::admin()
            .stop_job(id)
            .await
            .expect("the branch is `stop`'s to end");

        assert_eq!(
            stopped,
            format!("Stopped job `{id}` — it ends at its next round boundary."),
            "the work had started, so no handover is claimed as dropped"
        );
        assert!(
            crate::jobs::pending_envelope(conn, id)
                .await
                .unwrap()
                .is_none(),
            "the taken handover is withdrawn, so a replay cannot re-offer a stopped record"
        );
        assert!(
            !crate::session::store()
                .session_exists(&branch)
                .await
                .unwrap(),
            "stopping a pending-only branch leaves no empty session row"
        );
    }

    /// A finished deep run's row moves on to `research_cleanup` and keeps the run's id, so the
    /// report it produced waits under an id that no longer reads as a round: `stop` still drops it.
    #[tokio::test]
    async fn stop_drops_a_result_that_waits_under_a_cleanup_row() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let id = "agents_stop_cleanup";
        let conn = &crate::session::store().conn;
        let asker = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        queue_result(
            id,
            &asker,
            crate::agent::message_router::MessageKind::ResearchResult,
        )
        .await;
        // The cleanup row as production opens it, asker included, so the same id does not change
        // hands when the cleanup pass takes the row over.
        let (_dir, ws) = crate::util::test::temp_workspace(&[]);
        crate::research_cleanup::create_cleanup_job_row(id, &ws, Some(&asker))
            .await
            .expect("the cleanup row");
        // The listing names what is really running, and `result` does not read the pass as the round.
        let listed = AgentsTool::admin().list().await.expect("the listing");
        assert!(
            listed.contains("cleanup pass"),
            "the pass is named for what it is: {listed}"
        );
        let read = AgentsTool::admin()
            .job_result(id)
            .await
            .expect("the record is readable");
        assert!(
            read.contains("the round is over; its cleanup pass is still running"),
            "got: {read}"
        );
        // The same id behaves the same way for the same holder: ownership is the row's own asker,
        // never the queued result that the row was read from.
        assert!(
            crate::agent::CURRENT_TOOL_AGENT_ID
                .scope(Some(asker.clone()), async {
                    AgentsTool::guest().stop_job(id).await
                })
                .await
                .is_ok(),
            "the round's own asker can still drop its produced result"
        );
        queue_result(
            id,
            &asker,
            crate::agent::message_router::MessageKind::ResearchResult,
        )
        .await;

        let stopped = AgentsTool::admin()
            .stop_job(id)
            .await
            .expect("the waiting report is the holder's to drop");
        assert_eq!(
            stopped,
            format!(
                "Stopped research round `{id}` — the cleanup pass keeps running, and its \
                 undelivered result is dropped."
            )
        );
        assert!(
            crate::jobs::pending_envelope(conn, id)
                .await
                .unwrap()
                .is_none(),
            "nothing is delivered after the drop"
        );
        assert!(
            crate::util::test::job_row_exists(id).await,
            "the cleanup pass that took the folder over is not `stop`'s to delete"
        );
        // Ownership outlives the delivered result: the row still names the asker, so the same
        // holder reads the same id after the drop as before it.
        let after_delivery = crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some(asker.clone()), async {
                AgentsTool::guest().job_result(id).await
            })
            .await
            .expect("the asker still owns the id it dispatched");
        assert!(
            after_delivery.contains("cleanup pass"),
            "got: {after_delivery}"
        );
    }

    /// A dispatch whose work has already finished but whose report is still on its way: `stop`
    /// withdraws that report, and says so. A settled record with nothing waiting is refused rather
    /// than claimed.
    #[tokio::test]
    async fn stop_withdraws_a_settled_dispatchs_report() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let id = "agents_stop_settled";
        let conn = &crate::session::store().conn;
        let branch = crate::address::AgentAddress::worker_branch("settled").id();
        crate::util::test::seed_handover_record(
            id,
            Role::Worker,
            &branch,
            "agents_ws",
            crate::outcome::Outcome::Done,
        )
        .await;

        // Nothing has been produced: the settled record has nothing left to end, and the refusal
        // claims nothing about a delivery it did not touch.
        let err = AgentsTool::admin()
            .stop_job(id)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("is already finished — `stop` does not end a finished record"),
            "the reply states what is true rather than claiming a drop: {err}"
        );
        assert_eq!(
            crate::jobs::job_row(conn, id)
                .await
                .unwrap()
                .expect("the row stays")
                .status,
            crate::outcome::Outcome::Done.as_str(),
            "a refused stop leaves the finished record reading done"
        );
        assert!(
            !crate::session::store().get_launch_stopped(&branch).await,
            "a refused stop does not mark the branch"
        );

        // The finished work queued its report for the asker: the stop withdraws it.
        let report = crate::jobs::report_id(id);
        queue_report(id).await;

        let stopped = AgentsTool::admin()
            .stop_job(id)
            .await
            .expect("a waiting report is the holder's to drop");
        assert!(
            stopped.contains("its undelivered report is dropped"),
            "got: {stopped}"
        );
        assert!(
            crate::jobs::pending_envelope(conn, &report)
                .await
                .unwrap()
                .is_none(),
            "the report is gone, so neither the replay nor a queued copy delivers it"
        );
        assert_eq!(
            crate::jobs::job_row(conn, id)
                .await
                .unwrap()
                .expect("the record stays readable")
                .status,
            crate::outcome::Outcome::Stopped.as_str()
        );
    }

    /// A settled record's branch may have been taken by a later dispatch: stopping the settled
    /// record drops only what it left undelivered, and never ends the run that took the branch.
    #[tokio::test]
    async fn a_settled_records_stop_leaves_a_later_dispatch_on_its_branch_running() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let id = "agents_stop_reused_branch";
        let branch = crate::address::AgentAddress::worker_branch("reused").id();
        crate::util::test::seed_handover_record(
            id,
            Role::Worker,
            &branch,
            "agents_ws",
            crate::outcome::Outcome::Done,
        )
        .await;
        queue_report(id).await;
        // The branch now runs a later dispatch of its own.
        let (_dir, ws) = crate::util::test::temp_workspace(&[]);
        let _running = crate::util::test::RunningAgent::register(
            &branch,
            Role::Worker,
            &ws,
            crate::work_unit::WorkUnit::Turn,
        );

        let stopped = AgentsTool::admin()
            .stop_job(id)
            .await
            .expect("the waiting report is the holder's to drop");
        let still_running = AgentsTool::is_running(&branch);

        assert!(
            stopped.contains("its undelivered report is dropped"),
            "got: {stopped}"
        );
        assert!(
            still_running,
            "the run that took the branch is not the settled record's to end"
        );
        assert!(
            !crate::session::store().get_launch_stopped(&branch).await,
            "the branch is not marked stopped by a record that already finished"
        );
    }

    /// The reply qualifies the drop only when the asker has a turn in flight that began after the
    /// report was queued, and claims it outright when that turn cannot hold it. What it never does
    /// is assert the turn took the report: the row is deleted either way.
    #[tokio::test]
    async fn stop_says_when_the_askers_turn_may_already_hold_the_report() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let me = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        let (_dir, ws) = crate::util::test::temp_workspace(&[]);
        let id = "agents_stop_report_before_turn";
        let branch = crate::address::AgentAddress::worker_branch("before-turn").id();
        crate::util::test::seed_handover_record(
            id,
            Role::Worker,
            &branch,
            "agents_ws",
            crate::outcome::Outcome::Done,
        )
        .await;
        queue_report(id).await;
        // The asker's turn starts after the report was queued, so its batch may already hold it.
        let taken = {
            let _running = crate::util::test::RunningAgent::register(
                &me,
                Role::Assistant,
                &ws,
                crate::work_unit::WorkUnit::Turn,
            );
            AgentsTool::admin()
                .stop_job(id)
                .await
                .expect("a waiting report is the holder's to drop")
        };
        assert!(
            taken.contains("unless the asker's running turn already took it"),
            "got: {taken}"
        );

        // Queued while that turn runs: it is still waiting, so the drop is the whole truth.
        let id = "agents_stop_report_during_turn";
        let branch = crate::address::AgentAddress::worker_branch("during-turn").id();
        crate::util::test::seed_handover_record(
            id,
            Role::Worker,
            &branch,
            "agents_ws",
            crate::outcome::Outcome::Done,
        )
        .await;
        let _running = crate::util::test::RunningAgent::register(
            &me,
            Role::Assistant,
            &ws,
            crate::work_unit::WorkUnit::Turn,
        );
        queue_report(id).await;
        let dropped = AgentsTool::admin()
            .stop_job(id)
            .await
            .expect("a waiting report is the holder's to drop");
        assert!(
            dropped.contains("its undelivered report is dropped.") && !dropped.contains("unless"),
            "got: {dropped}"
        );
    }

    /// A branch stopped by name ends the branch and leaves the report it queued to arrive: the job
    /// id is the handle for withdrawing, the name for ending.
    #[tokio::test]
    async fn stop_of_a_branch_ends_it_and_leaves_its_report() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let id = "agents_stop_named_branch";
        let conn = &crate::session::store().conn;
        let branch = crate::address::AgentAddress::worker_branch("named-stop").id();
        crate::util::test::seed_session_metadata(
            &crate::session::store().conn,
            &branch,
            Role::Worker.as_str(),
            "agents_ws",
        )
        .await;
        crate::util::test::seed_handover_record(
            id,
            Role::Worker,
            &branch,
            "agents_ws",
            crate::outcome::Outcome::Done,
        )
        .await;
        let report = crate::jobs::report_id(id);
        queue_report(id).await;

        let stopped = AgentsTool::admin()
            .stop(&json!({ "agent": "named-stop" }))
            .await
            .expect("the branch is the holder's to stop");
        assert!(
            !stopped.contains("dropped"),
            "the name does not withdraw, so the reply claims nothing: {stopped}"
        );
        assert!(
            crate::jobs::pending_envelope(conn, &report)
                .await
                .unwrap()
                .is_some(),
            "the report the branch queued still arrives"
        );
        assert!(
            crate::session::store().get_launch_stopped(&branch).await,
            "the branch itself is ended"
        );
    }

    /// A finished one-off role run has nothing left to end, so the stop is refused before anything
    /// is touched: the record still reads done and `result` still reads it as finished.
    #[tokio::test]
    async fn a_refused_stop_of_a_finished_role_run_touches_nothing() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let id = "agents_stop_finished_role";
        let role = crate::address::AgentAddress::custom_role_run("auditor").id();
        crate::util::test::seed_handover_record(
            id,
            Role::Custom,
            &role,
            "agents_ws",
            crate::outcome::Outcome::Done,
        )
        .await;

        let err = AgentsTool::admin()
            .stop_job(id)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("is already finished — `stop` does not end a finished record"),
            "got: {err}"
        );
        assert!(
            AgentsTool::admin()
                .job_result(id)
                .await
                .expect("the record is still readable")
                .contains("finished without an answer"),
            "a refused stop leaves the record as it was"
        );
    }

    /// `result` reads only a branch, a research round or a dispatched job — the records `list`
    /// shows and `stop` ends.
    #[tokio::test]
    async fn result_refuses_a_record_that_is_not_a_dispatch() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let id = "agents_result_maintenance";
        seed_non_dispatch_record(id).await;
        let err = AgentsTool::admin()
            .job_result(id)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("is not a branch, a research round or a dispatched job"),
            "got: {err}"
        );
    }

    /// A round keeps its own row while its analysts run — its id is how `stop` and `result` reach
    /// it. Only a `turn` dispatch is the conversation it runs in, which the listing already shows.
    #[tokio::test]
    async fn a_round_keeps_its_row_while_its_analysts_run() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let conn = &crate::session::store().conn;
        let round = "agents_listed_round";
        let analyst = crate::address::AgentAddress::analyze_slot(
            "agents_ws",
            round,
            0,
            Role::Analyst.as_str(),
        )
        .id();
        crate::jobs::spawn_job(
            conn,
            round,
            "the round's question",
            "agents_ws",
            crate::users::ADMIN_USER_NAME,
            "gui",
            Role::Assistant,
            &[],
            &crate::jobs::SpawnChild::Analyze,
            crate::jobs::Dispatch::default(),
        )
        .await
        .expect("the round's row");
        crate::jobs::upsert_job_agent(
            conn,
            round,
            &analyst,
            crate::jobs::AgentKind::Analyst,
            "the round's question",
            None,
        )
        .await
        .expect("the round's analyst");

        let jobs = crate::jobs::active_jobs().await.expect("the list");
        let job = jobs
            .iter()
            .find(|job| job.row.id == round)
            .expect("the round is listed");
        let live: HashSet<String> = [analyst].into_iter().collect();
        assert!(
            !job.is_live_agent(&live),
            "the round keeps its row while its analysts run, so its id stays reachable"
        );

        // A dispatched message is the conversation it runs in: once that conversation is live, the
        // record is that agent and is not listed twice.
        let dispatch = "agents_listed_dispatch";
        let branch = crate::address::AgentAddress::worker_branch("listed").id();
        crate::util::test::seed_handover_record(
            dispatch,
            Role::Worker,
            &branch,
            "agents_ws",
            crate::outcome::Outcome::Running,
        )
        .await;
        let jobs = crate::jobs::active_jobs().await.expect("the list");
        let job = jobs
            .iter()
            .find(|job| job.row.id == dispatch)
            .expect("the dispatch is listed");
        let live: HashSet<String> = [branch].into_iter().collect();
        assert!(
            job.is_live_agent(&live),
            "a running dispatch is its own agent's row, not a second entry"
        );
    }

    /// A record that has not run yet — the row `open_handover_record` writes, with nothing queued
    /// and nothing running — is stopped all the same: it never runs after its holder ended it.
    #[tokio::test]
    async fn stop_ends_a_record_that_never_ran_rather_than_refusing_it() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let id = "agents_stop_not_yet_run";
        let conn = &crate::session::store().conn;
        let branch = crate::address::AgentAddress::worker_branch("not-yet-run").id();
        crate::util::test::seed_handover_record(
            id,
            Role::Worker,
            &branch,
            "agents_ws",
            crate::outcome::Outcome::Running,
        )
        .await;

        let stopped = AgentsTool::admin()
            .stop_job(id)
            .await
            .expect("a record that has not run is the holder's to stop");
        assert_eq!(
            stopped,
            format!("Stopped job `{id}` — nothing of it that `stop` ends was running."),
            "nothing was produced and nothing was running: the reply claims neither"
        );
        let row = crate::jobs::job_row(conn, id)
            .await
            .unwrap()
            .expect("the row stays as the record");
        assert_eq!(row.status, crate::outcome::Outcome::Stopped.as_str());
    }

    /// The command line has no session of its own: it acts as the owner's Assistant, so a quick
    /// research round it dispatched — whose target is that Assistant's routed session — is its to
    /// stop.
    #[tokio::test]
    async fn the_command_line_stops_the_quick_round_it_dispatched() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let id = "agents_stop_cli_round";
        let workspace = crate::users::personal_workspace_struct(crate::users::ADMIN_USER_NAME).name;
        // The identity the command line hands the cancel is the one the round's own row derives —
        // the owner's Assistant — so ownership matches without the command line having a session.
        let owner = crate::jobs::target_agent_id(
            None,
            crate::users::ADMIN_USER_NAME,
            Role::Assistant.as_str(),
            &workspace,
        );
        assert_eq!(
            owner,
            crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id()
        );
        crate::jobs::spawn_job(
            &crate::session::store().conn,
            id,
            "the round's question",
            &workspace,
            crate::users::ADMIN_USER_NAME,
            "gui",
            Role::Assistant,
            &[],
            &crate::jobs::SpawnChild::Analyze,
            crate::jobs::Dispatch {
                target: Some(&owner),
                ..Default::default()
            },
        )
        .await
        .expect("the round's row");

        let stopped = crate::agent::CURRENT_TOOL_COMMAND_LINE
            .scope(true, async { AgentsTool::admin().stop_job(id).await })
            .await
            .expect("the command line stops its own round");
        assert!(
            stopped.starts_with(&format!("Stopped research round `{id}`")),
            "got: {stopped}"
        );
        assert!(
            !crate::util::test::job_row_exists(id).await,
            "the round's rows are gone, so it delivers nothing"
        );
    }

    /// An assistant tool-call frame as the native history stores it.
    fn assistant_tool_call(tool: &str) -> crate::ChatMessage {
        let body = serde_json::json!({
            "content": serde_json::Value::Null,
            "tool_calls": [{
                "id": "call_1",
                "name": tool,
                "arguments": "{}",
            }],
        });
        crate::ChatMessage::assistant(body.to_string())
    }

    /// The listing line carrying `needle`, for asserting on one row without other tests' rows.
    fn row_line<'a>(listing: &'a str, needle: &str) -> &'a str {
        listing
            .lines()
            .find(|line| line.contains(needle))
            .unwrap_or_else(|| panic!("no row for {needle}: {listing}"))
    }

    /// Record a tool call in the durable tool-call history for `agent_id`.
    async fn record_tool_call(agent_id: &str, tool: &str, recorded_at: &str) {
        crate::logs::LOG_STORE
            .get()
            .expect("the logs store")
            .conn
            .execute(
                "INSERT INTO tool_calls (agent_id, role, tool_name, recorded_at) \
                 VALUES (?1, 'Worker', ?2, ?3)",
                crate::db::params![
                    agent_id.to_string(),
                    tool.to_string(),
                    recorded_at.to_string()
                ],
            )
            .await
            .expect("the call record");
    }

    /// A job without a live agent keeps its recorded latest call; a live branch row names its
    /// branch and what it is doing now.
    #[tokio::test]
    async fn the_listing_carries_every_rows_latest_action() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        open_test_log_store().await;
        let id = "agents_list_job";
        let branch = crate::address::AgentAddress::worker_branch("listed").id();
        crate::util::test::seed_handover_record(
            id,
            Role::Worker,
            &branch,
            "agents_ws",
            crate::outcome::Outcome::Running,
        )
        .await;
        let job_call_at = crate::db::now();
        record_tool_call(&branch, "shell", &job_call_at).await;

        let listed = AgentsTool::admin().list().await.expect("the listing");
        let row = row_line(&listed, &format!("- job `{id}`"));
        assert!(
            row.contains("latest: shell") && row.contains("ago"),
            "the record conversation's latest action is carried with a relative time: {listed}"
        );
        assert!(
            !row.contains(&job_call_at),
            "the raw timestamp is never printed: {listed}"
        );

        let live_branch = crate::address::AgentAddress::worker_branch("listing-live").id();
        let running = crate::util::test::RunningAgent::register(
            &live_branch,
            Role::Worker,
            &crate::workspace::test_ws("agents-listing-live"),
            crate::work_unit::WorkUnit::Turn,
        );
        let step_at = chrono::Utc::now() - chrono::Duration::seconds(5);
        running.publish(
            vec![
                crate::ChatMessage::user("do the work"),
                assistant_tool_call("edit"),
            ],
            step_at,
        );
        let listed = AgentsTool::admin().list().await.expect("the listing");
        let row = row_line(&listed, &live_branch);
        assert!(
            row.contains("branch listing-live") && row.contains("edit 5s ago"),
            "a live branch row names its branch and its live step: {listed}"
        );
    }

    /// Register a live engineer branch, publish its current turn's transcript snapshot five seconds
    /// old and record a stale tool call from an earlier turn; the returned guard keeps it live.
    async fn live_branch_with_stale_call(
        branch_name: &str,
        ws: &str,
        history: Vec<crate::ChatMessage>,
    ) -> (String, crate::util::test::RunningAgent) {
        open_test_log_store().await;
        let branch = crate::address::AgentAddress::worker_branch(branch_name).id();
        let running = crate::util::test::RunningAgent::register(
            &branch,
            Role::Engineer,
            &crate::workspace::test_ws(ws),
            crate::work_unit::WorkUnit::Turn,
        );
        running.publish(history, chrono::Utc::now() - chrono::Duration::seconds(5));
        let stale_at = (chrono::Utc::now() - chrono::Duration::hours(2)).to_rfc3339();
        record_tool_call(&branch, "shell", &stale_at).await;
        (branch, running)
    }

    /// A live agent shows the newest tool step of its current turn from its live session snapshot,
    /// with the step's own fresh age — never a stale call recorded in the tool-call history.
    #[tokio::test]
    async fn a_live_agent_shows_its_live_step_not_its_recorded_call() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let (branch, _running) = live_branch_with_stale_call(
            "live-step",
            "agents-live-step",
            vec![
                crate::ChatMessage::user("do the work"),
                assistant_tool_call("edit"),
            ],
        )
        .await;

        let listed = AgentsTool::admin().list().await.expect("the listing");
        let row = row_line(&listed, &branch);
        assert!(
            row.contains("edit 5s ago"),
            "the live step is shown with its own fresh age: {listed}"
        );
        assert!(
            !row.contains("shell") && !row.contains("2h ago"),
            "the recorded call is not the live row's source: {listed}"
        );
    }

    /// A live agent whose current turn has no step yet shows its live state, never the previous
    /// turn's step.
    #[tokio::test]
    async fn a_live_agent_with_no_step_yet_shows_its_live_state() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let (branch, _running) = live_branch_with_stale_call(
            "no-step",
            "agents-no-step",
            vec![
                crate::ChatMessage::user("first"),
                assistant_tool_call("read"),
                crate::ChatMessage::user("second"),
            ],
        )
        .await;

        let listed = AgentsTool::admin().list().await.expect("the listing");
        let row = row_line(&listed, &branch);
        assert!(
            row.contains("working 5s ago"),
            "the live state carries the snapshot's fresh time: {listed}"
        );
        assert!(
            !row.contains("read") && !row.contains("shell") && !row.contains("2h ago"),
            "neither the previous turn's step nor the recorded call is shown: {listed}"
        );
    }

    /// A dispatched job with a live agent shows that agent's live state; the recorded call is only
    /// the fallback of a job with no live agent.
    #[tokio::test]
    async fn a_job_with_a_live_agent_shows_the_agents_live_state() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        open_test_log_store().await;
        let conn = &crate::session::store().conn;
        let round = "agents_live_round";
        let analyst = crate::address::AgentAddress::analyze_slot(
            "agents_ws",
            round,
            0,
            Role::Analyst.as_str(),
        )
        .id();
        crate::jobs::spawn_job(
            conn,
            round,
            "the round's question",
            "agents_ws",
            crate::users::ADMIN_USER_NAME,
            "gui",
            Role::Assistant,
            &[],
            &crate::jobs::SpawnChild::Analyze,
            crate::jobs::Dispatch::default(),
        )
        .await
        .expect("the round's row");
        crate::jobs::upsert_job_agent(
            conn,
            round,
            &analyst,
            crate::jobs::AgentKind::Analyst,
            "the round's question",
            None,
        )
        .await
        .expect("the round's analyst");
        let running = crate::util::test::RunningAgent::register(
            &analyst,
            Role::Analyst,
            &crate::workspace::test_ws("agents_live_round_ws"),
            crate::work_unit::WorkUnit::research(round, "the round's question"),
        );
        let step_at = chrono::Utc::now() - chrono::Duration::seconds(5);
        running.publish(
            vec![
                crate::ChatMessage::user("the round's question"),
                assistant_tool_call("search"),
            ],
            step_at,
        );
        let stale_at = (chrono::Utc::now() - chrono::Duration::hours(2)).to_rfc3339();
        record_tool_call(&analyst, "shell", &stale_at).await;

        let listed = AgentsTool::admin().list().await.expect("the listing");
        let row = row_line(&listed, &format!("- job `{round}`"));
        assert!(
            row.contains("latest: search 5s ago"),
            "the job row shows its live agent's state: {listed}"
        );
        assert!(
            !row.contains("shell") && !row.contains("2h ago"),
            "the recorded call is not shown while the agent is live: {listed}"
        );
    }

    /// A live agent's own activity label carries the run's age, never a stale tool call recorded in
    /// the same conversation.
    #[tokio::test]
    async fn a_live_activity_label_ignores_a_stale_tool_call_time() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        open_test_log_store().await;
        let branch = crate::address::AgentAddress::worker_branch("activity-label").id();
        let generation = crate::util::test::register_running_agent(
            &branch,
            Role::Worker,
            &crate::workspace::test_ws("agents-listing-activity"),
            crate::work_unit::WorkUnit::Turn,
        );
        let activity = crate::agent::registry::AGENT_REGISTRY.activity_started(
            &branch,
            generation,
            "summarizing",
        );
        crate::util::test::seed_handover_record(
            "agents_activity_job",
            Role::Worker,
            &branch,
            "agents_ws",
            crate::outcome::Outcome::Running,
        )
        .await;
        let stale_at = (chrono::Utc::now() - chrono::Duration::hours(2)).to_rfc3339();
        record_tool_call(&branch, "edit", &stale_at).await;

        let listed = AgentsTool::admin().list().await.expect("the listing");
        drop(activity);
        crate::agent::registry::AGENT_REGISTRY.deregister(&branch, generation);
        let row = row_line(&listed, &branch);
        assert!(row.contains("summarizing"), "{listed}");
        assert!(
            !row.contains("2h ago") && !row.contains("edit"),
            "the stale tool-call age is not shown beside the activity label: {listed}"
        );
    }

    /// The command line's own operation is the caller itself, never a row; a model call in flight
    /// reads as words, never as its stored snake_case kind.
    #[tokio::test]
    async fn the_listing_never_shows_the_callers_own_call() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let caller = crate::agent::registry::NON_AGENT_CALLS.register(
            crate::agent::registry::COMMAND_LINE_CALL,
            "agents_ws",
            None,
            false,
        );
        let listed = AgentsTool::admin().list().await.expect("the listing");
        drop(caller);
        assert!(
            !listed.contains(crate::agent::registry::COMMAND_LINE_CALL),
            "the command line's own call is neither an agent nor a job: {listed}"
        );

        // A non-agent call reads as words, never as its stored snake_case kind.
        let call = crate::agent::registry::NON_AGENT_CALLS.register(
            "research_orchestrator",
            "agents_ws",
            None,
            false,
        );
        let listed = AgentsTool::admin().list().await.expect("the listing");
        drop(call);
        assert!(
            listed.contains(crate::agent::registry::call_kind_label(
                "research_orchestrator"
            )),
            "the call reads as a label: {listed}"
        );
        assert!(
            !listed.contains("research_orchestrator"),
            "no raw snake_case kind leaks: {listed}"
        );
    }

    /// Relative ages round down to the largest whole unit; clock skew is zero, never negative, and
    /// a malformed timestamp is refused.
    #[test]
    fn relative_ages_round_down_and_invalid_timestamps_are_refused() {
        for (secs, expected) in [
            (0, "0s ago"),
            (59, "59s ago"),
            (60, "1m ago"),
            (3599, "59m ago"),
            (3600, "1h ago"),
            (86_399, "23h ago"),
            (86_400, "1d ago"),
            (200_000, "2d ago"),
        ] {
            assert_eq!(
                format_age(chrono::Duration::seconds(secs)),
                expected,
                "{secs}s"
            );
        }
        assert_eq!(format_age(chrono::Duration::seconds(-30)), "0s ago");
        assert!(crate::db::parse_utc_timestamp("not-a-timestamp").is_err());
        assert!(crate::db::parse_utc_timestamp("2026-12-18T15:51:14.330140+00:00").is_ok());
    }

    fn listing_row(
        kind: RowKind,
        label: &str,
        at: Option<chrono::DateTime<chrono::Utc>>,
    ) -> ListingRow {
        ListingRow {
            kind,
            emoji: "🔹",
            label: label.to_string(),
            workspace: "ws".to_string(),
            activity: String::new(),
            branch: None,
            ticket: None,
            account: None,
            activity_at: None,
            started_at: at,
            agent_id: format!("{label}_agent_id"),
            job_id: format!("{label}_job_id"),
        }
    }

    /// The listing both renderers are asserted against: a busy worker, a quiet assistant, a
    /// dispatched job and an in-flight model call, owned by `account`.
    fn listing_fixture(now: chrono::DateTime<chrono::Utc>, account: &str) -> ActiveListing {
        let at = |secs| Some(now - chrono::Duration::seconds(secs));
        let mut worker = listing_row(RowKind::Agent, "worker", at(120));
        worker.emoji = role_emoji("worker");
        worker.agent_id = "worker_draft".to_string();
        worker.workspace = "mahbot_ws".to_string();
        worker.activity = "shell".to_string();
        worker.activity_at = at(12);
        worker.branch = Some("draft".to_string());
        worker.ticket = Some("mahbot_ws-272".to_string());
        worker.account = Some(account.to_string());
        let mut assistant = listing_row(RowKind::Agent, "assistant", at(60));
        assistant.emoji = role_emoji("assistant");
        assistant.agent_id = format!("{account}_personal:assistant");
        assistant.workspace = crate::users::personal_workspace_name(account);
        assistant.account = Some(account.to_string());
        let mut job = listing_row(RowKind::Job, "dispatched message", at(180));
        job.emoji = job_emoji(TURN_KIND);
        job.job_id = "job_1".to_string();
        job.activity = "edit".to_string();
        job.activity_at = at(12);
        job.ticket = Some("ws-7".to_string());
        job.account = Some(account.to_string());
        let mut call = listing_row(RowKind::ModelCall, "Research synthesis", at(5));
        call.emoji = "⚡";
        call.workspace = crate::users::personal_workspace_name(account);
        call.account = Some(account.to_string());
        ActiveListing {
            active: vec![worker, assistant, call],
            jobs: vec![job],
        }
    }

    /// The tool listing keeps the ids, shows relative times instead of raw timestamps, always names
    /// the branch, and drops the board suffix and the `working` fallback.
    #[test]
    fn the_tool_listing_keeps_ids_and_shows_relative_times_without_the_board_suffix() {
        let now = chrono::Utc::now();
        let text = render_tool_listing(&listing_fixture(now, "admin"), now);
        assert!(
            text.contains(
                "- worker `worker_draft` in mahbot_ws — branch draft — shell 12s ago [ticket mahbot_ws-272]"
            ),
            "{text}"
        );
        assert!(
            text.contains("- assistant `admin_personal:assistant` in personal:admin\n"),
            "nothing to show prints nothing after the workspace: {text}"
        );
        assert!(
            text.contains(
                "- job `job_1` — dispatched message in ws — 3m ago — latest: edit 12s ago [ticket ws-7]"
            ),
            "{text}"
        );
        assert!(
            text.contains("- Research synthesis — a model call in flight in personal:admin"),
            "{text}"
        );
        assert!(!text.contains("board owns its life"), "{text}");
        assert!(!text.contains("working"), "{text}");
        assert!(
            !text.contains("2026-"),
            "no raw timestamp is printed: {text}"
        );
    }

    /// The Telegram reply is `/board`-style: one emoji-led line per entry, no internal ids, short
    /// ticket id and branch, relative time, and the owning account only for another account's rows.
    #[test]
    fn the_telegram_reply_is_board_style_without_internal_ids() {
        let now = chrono::Utc::now();
        let listing = listing_fixture(now, "liliana");

        let admin = render_telegram_listing(&listing, crate::users::ADMIN_USER_NAME, now);
        assert!(admin.contains("Active agents (3):"), "{admin}");
        assert!(
            admin.contains(
                "🛠️ `mahbot_ws-272` worker (liliana) [draft] in mahbot_ws — shell · 12s ago"
            ),
            "{admin}"
        );
        assert!(
            admin.contains("🤖 assistant in personal:liliana\n"),
            "the personal workspace already names the account, and a live agent with no activity \
             carries no run-start age: {admin}"
        );
        assert!(
            admin.contains("⚡ Research synthesis in personal:liliana · 5s ago"),
            "{admin}"
        );
        for hidden in [
            "Dispatched jobs",
            "dispatched message",
            "worker_draft",
            "job_1",
            "liliana_personal:assistant",
            "working",
            "board owns its life",
        ] {
            assert!(!admin.contains(hidden), "{hidden} must not appear: {admin}");
        }

        let own = render_telegram_listing(&listing, "liliana", now);
        assert!(
            own.contains("worker [draft] in mahbot_ws — shell · 12s ago")
                && !own.contains("(liliana)"),
            "the owner's own account is not repeated: {own}"
        );
    }

    /// Rows are ordered most recent activity first with a stable tie-break; dispatched jobs are
    /// never shown, and a listing without active agents is one short message.
    #[test]
    fn the_telegram_reply_orders_recent_first_and_handles_no_active_agents() {
        let now = chrono::Utc::now();
        let older = listing_row(
            RowKind::Agent,
            "older",
            Some(now - chrono::Duration::seconds(100)),
        );
        let recent = listing_row(
            RowKind::Agent,
            "recent",
            Some(now - chrono::Duration::seconds(10)),
        );
        let unknown_b = listing_row(RowKind::Agent, "unknown-b", None);
        let unknown_a = listing_row(RowKind::Agent, "unknown-a", None);
        let listing = ActiveListing {
            active: sorted_rows(vec![unknown_b, older, recent, unknown_a]),
            jobs: Vec::new(),
        };
        let text = render_telegram_listing(&listing, "admin", now);
        assert!(text.contains("Active agents (4):"), "{text}");
        assert!(!text.contains("Dispatched jobs"), "{text}");
        let position = |needle: &str| {
            text.find(needle)
                .unwrap_or_else(|| panic!("{needle}: {text}"))
        };
        assert!(position("recent") < position("older"), "{text}");
        assert!(position("older") < position("unknown-a"), "{text}");
        assert!(position("unknown-a") < position("unknown-b"), "{text}");

        let jobs_only = ActiveListing {
            active: Vec::new(),
            jobs: vec![listing_row(RowKind::Job, "job", Some(now))],
        };
        assert_eq!(
            render_telegram_listing(&jobs_only, "admin", now),
            "No active agents."
        );

        assert_eq!(
            render_telegram_listing(
                &ActiveListing {
                    active: Vec::new(),
                    jobs: Vec::new()
                },
                "admin",
                now
            ),
            "No active agents."
        );
    }
}
