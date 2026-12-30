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
use crate::agent_messages::{self, AgentMessage, Status, is_admin_viewer};
use crate::conversations::{self, Conversation, Kind};
use crate::custom_role::CustomRoleBehavior;
use crate::db::{Connection, params};
use crate::prompt::{load_named_section, load_prompt, substitute};
use crate::surface::ActiveAgent;
use crate::tools::send::{self, Addressee, Analysis, SendPolicy};
use crate::util::format_elapsed;
use crate::util::json::{get_opt_str_strict, get_str};
use crate::{Tool, Workspace};
use anyhow::Result;
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde_json::{Value, json};
use std::fmt::Write as _;

/// The tool's own name.
pub(crate) const NAME: &str = "agents";

/// Where the accepted fields are listed: the shared `reference` tool's `agents` detail.
const REFERENCE_HINT: &str = "call `reference` with `tool: \"agents\"` for every action and field";

/// One prompt asset, trimmed, with `{{key}}` placeholders substituted.
fn filled_asset(asset_key: &str, pairs: &[(&str, &str)]) -> String {
    substitute(&load_prompt(asset_key), pairs)
        .trim()
        .to_string()
}

/// One labeled field (`field: text`) of a named assistant-reach section: the target and name
/// clauses of one reach mode live in the same section, so their prose cannot drift apart.
fn reach_field(section: &str, field: &str) -> String {
    let text = load_named_section("tool/agents_assistant_reach.md", section);
    text.lines()
        .find_map(|line| {
            line.strip_prefix(field)
                .and_then(|rest| rest.strip_prefix(": "))
        })
        .unwrap_or_else(|| {
            panic!(
                "Prompt 'tool/agents_assistant_reach.md' section '@@{section}' has no `{field}` field"
            )
        })
        .trim()
        .to_string()
}

/// The schema semantics of the offered actions, in action order.
fn actions_semantics(actions: &[AgentsAction], policy: &SendPolicy) -> String {
    actions
        .iter()
        .filter_map(|action| action_clause(*action, policy))
        .collect::<Vec<_>>()
        .join("; ")
}

/// One action's clause, named by the action and the send surface it is offered on.
fn action_clause(action: AgentsAction, policy: &SendPolicy) -> Option<String> {
    let clause = match action {
        AgentsAction::Send => match (policy.addressees.is_empty(), policy.analyses.is_empty()) {
            (false, false) => "send_addressee_analysis",
            (false, true) => "send_addressee",
            (true, _) => "send_analysis",
        },
        AgentsAction::List => "list",
        AgentsAction::Stop => "stop",
        AgentsAction::Result => "result",
        _ => return None,
    };
    Some(load_named_section("tool/agents_action_clauses.md", clause))
}

/// The assistant targets the offered addressees reach, joined.
fn assistant_targets(policy: &SendPolicy) -> String {
    match policy.account.as_ref() {
        Some(scope) => {
            let mut targets = Vec::new();
            if scope.admin_assistant {
                targets.push(reach_field(
                    "admin",
                    if scope.own {
                        "target_with_own"
                    } else {
                        "target"
                    },
                ));
            }
            if scope.own {
                targets.push(reach_field("own", "target"));
            }
            targets.join(" or ")
        }
        None if policy.owner_surface => reach_field("account", "target"),
        None => reach_field("assigned", "target"),
    }
}

/// The addressee description for the offered addressees.
fn addressee_description(policy: &SendPolicy) -> String {
    let targets = assistant_targets(policy);
    let clauses = policy
        .addressees
        .iter()
        .map(|addressee| {
            let part = load_named_section("tool/agents_addressee_parts.md", addressee.as_str());
            if *addressee == Addressee::Assistant {
                substitute(&part, &[("{{targets}}", &targets)])
            } else {
                part
            }
        })
        .collect::<Vec<_>>();
    filled_asset(
        "tool/agents_addressee.md",
        &[("{{addressees}}", &clauses.join("; "))],
    )
}

/// The name description for the offered send addresses.
fn name_description(policy: &SendPolicy) -> String {
    let mut clauses = Vec::new();
    if policy.addressees.contains(&Addressee::Assistant) {
        match policy.account.as_ref() {
            Some(scope) => {
                if scope.admin_assistant {
                    clauses.push(reach_field(
                        "admin",
                        if scope.own { "name_with_own" } else { "name" },
                    ));
                }
                if scope.own {
                    clauses.push(reach_field("own", "name"));
                }
            }
            None if policy.owner_surface => clauses.push(reach_field("account", "name")),
            None => clauses.push(reach_field("assigned", "name")),
        }
    }
    if policy.addressees.contains(&Addressee::Role) {
        clauses.push(match policy.account.as_ref() {
            Some(scope) => substitute(
                &load_named_section("tool/agents_name_parts.md", "assigned_role"),
                &[("{{roles}}", &scope.roles.join(", "))],
            ),
            None => load_named_section("tool/agents_name_parts.md", "role"),
        });
    }
    filled_asset("tool/agents_name.md", &[("{{parts}}", &clauses.join("; "))])
}

/// The analysis description for the offered analysis modes.
fn analysis_description(policy: &SendPolicy) -> String {
    let modes = policy
        .analyses
        .iter()
        .map(|analysis| load_named_section("tool/agents_analysis.md", analysis.as_str()))
        .collect::<Vec<_>>()
        .join(", ");
    let template = if policy.addressees.is_empty() {
        "analysis_only"
    } else {
        "with_addressees"
    };
    substitute(
        &load_named_section("tool/agents_analysis.md", template),
        &[("{{modes}}", &modes)],
    )
    .trim()
    .to_string()
}

/// The description of a field listing the offered branch/role addresses, with a named fallback
/// clause when neither is offered.
fn address_description(
    asset_key: &str,
    policy: &SendPolicy,
    placeholder: &str,
    fallback: Option<&str>,
) -> String {
    let mut clauses = [Addressee::Branch, Addressee::Role]
        .into_iter()
        .filter(|addressee| policy.addressees.contains(addressee))
        .map(|addressee| load_named_section(asset_key, addressee.as_str()))
        .collect::<Vec<_>>();
    if clauses.is_empty()
        && let Some(key) = fallback
    {
        clauses.push(load_named_section(asset_key, key));
    }
    substitute(
        &load_named_section(asset_key, "template"),
        &[(placeholder, &clauses.join(" or "))],
    )
    .trim()
    .to_string()
}

/// The workspace description: a `deep` analysis refuses a named workspace.
fn workspace_description(policy: &SendPolicy) -> String {
    let clause = if policy.analyses.contains(&Analysis::Deep) {
        "with_deep"
    } else {
        "without_deep"
    };
    load_named_section("tool/agents_workspace.md", clause)
}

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

/// One kind a holder's `agents` grant may name: a send addressee, an analysis mode, or one of the
/// watch actions. The grammar is the shared `tool:kind` one, and a kind may carry its own colon
/// (`send:branch`, `send:role:<name>`), so one entry states exactly the reach the holder is granted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum AgentsKind {
    Research,
    ResearchQuick,
    ResearchDeep,
    SendBranch,
    SendManager,
    SendRole,
    /// Account only: write to the admin assistant alone.
    SendAdmin,
    /// Account only: write to the account's own agents, and stop/result their work.
    SendOwn,
    /// Account only: write to the named custom role assigned to the account.
    SendRoleNamed(String),
    Stop,
    Result,
    /// Legacy for a custom role (list is unconditional there), canonical for an account.
    List,
}

/// The prefix of the account kind assigning one custom role to the account.
const ACCOUNT_ROLE_PREFIX: &str = "send:role:";

/// The assigned-role spelling shown in account kind vocabularies.
fn account_role_pattern() -> String {
    format!("{ACCOUNT_ROLE_PREFIX}<name>")
}

/// The account grant entry assigning one custom role to an account: `agents:send:role:<name>`.
pub(crate) fn account_role_entry(name: &str) -> String {
    format!("{NAME}:{ACCOUNT_ROLE_PREFIX}{name}")
}

/// What a bare account `agents` grant stands for: the read-only listing.
pub(crate) const ACCOUNT_BARE_KIND: &str = "list";

/// The prompt asset describing the parameterized `send:role:<name>` kind.
const ACCOUNT_ROLE_PROMPT: &str = "role/assistant_agents_send_role.md";

/// The note appended to the capability prompt when the account holds any send or analysis kind.
const ACCOUNT_SEND_NOTE_PROMPT: &str = "role/assistant_agents_send_note.md";

impl AgentsKind {
    /// The static account kinds, in interface order: spelling, kind, and the prompt asset that
    /// describes it. `send:role:<name>` is additional and parameterized.
    const ACCOUNT: &'static [(&'static str, Self, &'static str)] = &[
        (
            ACCOUNT_BARE_KIND,
            Self::List,
            "role/assistant_agents_list.md",
        ),
        (
            "research:quick",
            Self::ResearchQuick,
            "role/assistant_agents_research_quick.md",
        ),
        (
            "send:admin",
            Self::SendAdmin,
            "role/assistant_agents_send_admin.md",
        ),
        (
            "send:own",
            Self::SendOwn,
            "role/assistant_agents_send_own.md",
        ),
    ];

    /// Every canonical grantable kind of a role, in interface order — the first is the narrowest
    /// (one quick research round), which is what a bare role `agents` grant stands for in
    /// `grants::held_kinds` and the admin Assistant's [`Self::canonical_kinds`] holds. Parsing,
    /// the offered vocabulary and the accepted vocabulary all read this table. The owner's own
    /// assistant (`send:assistant`) and the guest handover are absent: neither is ever grantable.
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
    /// is unconditional for every role holder, and the old `dispatch:*` / `message` spellings map to
    /// the send kinds they granted.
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
        Self::CANONICAL
            .iter()
            .map(|(_, kind)| kind.clone())
            .collect()
    }

    /// The static account vocabulary an editor offers.
    pub(crate) fn account_spellings() -> Vec<&'static str> {
        Self::ACCOUNT
            .iter()
            .map(|(spelling, _, _)| *spelling)
            .collect()
    }

    /// Every spelling an account `agents` entry may name: the static vocabulary, then the
    /// parameterized assigned-role pattern.
    pub(crate) fn account_accepted_spellings() -> Vec<String> {
        Self::account_spellings()
            .into_iter()
            .map(str::to_string)
            .chain([account_role_pattern()])
            .collect()
    }

    /// Whether `spelling` is the assigned-role placeholder pattern rather than a literal kind.
    pub(crate) fn is_account_role_pattern(spelling: &str) -> bool {
        spelling == account_role_pattern()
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

    /// A custom role's kind spelling; the legacy spellings map to the kind they granted.
    pub(crate) fn parse(value: &str) -> Option<Self> {
        Self::CANONICAL
            .iter()
            .chain(Self::LEGACY)
            .find(|(spelling, _)| *spelling == value)
            .map(|(_, kind)| kind.clone())
    }

    /// An account's kind spelling: one of [`Self::ACCOUNT`], or `send:role:<role-name>`.
    pub(crate) fn parse_account(value: &str) -> Option<Self> {
        if let Some((_, kind, _)) = Self::ACCOUNT
            .iter()
            .find(|(spelling, _, _)| *spelling == value)
        {
            return Some(kind.clone());
        }
        value
            .strip_prefix(ACCOUNT_ROLE_PREFIX)
            .filter(|name| crate::custom_role::validate_name(name).is_ok())
            .map(|name| Self::SendRoleNamed(name.to_string()))
    }

    /// Interface order of the account kind: its static table position, or last for an assigned
    /// role by name.
    fn account_rank(&self) -> (usize, &str) {
        match self {
            Self::SendRoleNamed(name) => (Self::ACCOUNT.len(), name.as_str()),
            other => (
                Self::ACCOUNT
                    .iter()
                    .position(|(_, kind, _)| kind == other)
                    .unwrap_or(usize::MAX),
                "",
            ),
        }
    }
}

/// Interface order of an account `agents` kind spelling: the static kinds in table order, then a
/// parameterized `send:role:<name>` by name, then anything unknown.
pub(crate) fn account_kind_order(kind: &str) -> (usize, String) {
    AgentsKind::parse_account(kind).map_or_else(
        || (usize::MAX, kind.to_string()),
        |parsed| {
            let (rank, name) = parsed.account_rank();
            (rank, name.to_string())
        },
    )
}

/// Put account `agents` kinds in interface order: the static kinds, then the assigned roles by
/// name.
pub(crate) fn sort_account_kinds(kinds: &mut [AgentsKind]) {
    kinds.sort_by(|a, b| a.account_rank().cmp(&b.account_rank()));
}

/// Every prompt asset the account capability prompt reads — checked by name in the prompt-key test.
#[cfg(test)]
pub(crate) fn account_prompt_assets() -> Vec<&'static str> {
    AgentsKind::ACCOUNT
        .iter()
        .map(|(_, _, asset)| *asset)
        .chain([ACCOUNT_ROLE_PROMPT, ACCOUNT_SEND_NOTE_PROMPT])
        .collect()
}

/// The guest capability prompt's lines: exactly the kinds the account got, in interface order.
/// The send note follows only when the account holds something to send or analyse with.
#[must_use]
pub(crate) fn account_capabilities_text(kinds: &[AgentsKind]) -> String {
    let mut sorted = kinds.to_vec();
    sort_account_kinds(&mut sorted);
    let mut text = sorted
        .iter()
        .filter_map(|kind| {
            let (asset_key, name) = match kind {
                AgentsKind::SendRoleNamed(name) => (ACCOUNT_ROLE_PROMPT, Some(name.as_str())),
                other => {
                    let (_, _, asset_key) = AgentsKind::ACCOUNT
                        .iter()
                        .find(|(_, kind, _)| kind == other)?;
                    (*asset_key, None)
                }
            };
            Some(match name {
                Some(name) => filled_asset(asset_key, &[("{{name}}", name)]),
                None => filled_asset(asset_key, &[]),
            })
        })
        .collect::<Vec<_>>()
        .join("\n");
    if kinds.iter().any(|kind| !matches!(kind, AgentsKind::List)) {
        text.push_str("\n\n");
        text.push_str(&filled_asset(ACCOUNT_SEND_NOTE_PROMPT, &[]));
    }
    text
}

/// Which grant vocabulary and reach the holder has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Surface {
    /// A built-in role, a custom role, or the admin Assistant.
    Role,
    /// A guest account's Assistant.
    Account,
}

/// The `agents` tool.
pub struct AgentsTool {
    /// The kinds this holder holds: they decide the send addresses, the analysis modes and the
    /// watch actions.
    kinds: Vec<AgentsKind>,
    /// The actions this holder may run, in interface order.
    actions: Vec<AgentsAction>,
    /// Whose kind vocabulary and reach this holder uses.
    surface: Surface,
    /// The accounts a custom role is assigned to; an assignment grants it `assistant` reach.
    assigned_accounts: Vec<String>,
}

impl AgentsTool {
    fn from_kinds(surface: Surface, kinds: &[AgentsKind], assigned_accounts: Vec<String>) -> Self {
        let mut actions = Vec::new();
        let assigned = surface == Surface::Role && !assigned_accounts.is_empty();
        if assigned
            || kinds.iter().any(|kind| {
                matches!(
                    kind,
                    AgentsKind::SendBranch
                        | AgentsKind::SendManager
                        | AgentsKind::SendRole
                        | AgentsKind::SendAdmin
                        | AgentsKind::SendOwn
                        | AgentsKind::SendRoleNamed(_)
                        | AgentsKind::Research
                        | AgentsKind::ResearchQuick
                        | AgentsKind::ResearchDeep
                )
            })
        {
            actions.push(AgentsAction::Send);
        }
        // A custom role and a built-in role always list; an account lists only when granted it.
        let lists = match surface {
            Surface::Role => true,
            Surface::Account => kinds.contains(&AgentsKind::List),
        };
        if lists {
            actions.push(AgentsAction::List);
        }
        let (stop, result) = match surface {
            Surface::Role => (
                kinds.contains(&AgentsKind::Stop),
                kinds.contains(&AgentsKind::Result),
            ),
            // An account's stop and result over its own agents come with `send:own`.
            Surface::Account => {
                let own = kinds.contains(&AgentsKind::SendOwn);
                (own, own)
            }
        };
        if stop {
            actions.push(AgentsAction::Stop);
        }
        if result {
            actions.push(AgentsAction::Result);
        }
        Self {
            kinds: kinds.to_vec(),
            actions,
            surface,
            assigned_accounts,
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
        let mut tool = Self::from_kinds(Surface::Role, &AgentsKind::canonical_kinds(), Vec::new());
        tool.actions.extend(Self::ADMIN_ACTIONS);
        tool
    }

    /// The Engineer: a worker branch, a research round and its result.
    #[must_use]
    pub fn engineer() -> Self {
        Self::from_kinds(
            Surface::Role,
            &[
                AgentsKind::SendBranch,
                AgentsKind::Research,
                AgentsKind::Result,
            ],
            Vec::new(),
        )
    }

    /// The Manager: every send address it may use, a research round, stop and result. A manager
    /// conversation does not address a manager, so `send:manager` is not offered.
    #[must_use]
    pub fn manager() -> Self {
        Self::from_kinds(
            Surface::Role,
            &[
                AgentsKind::SendBranch,
                AgentsKind::SendRole,
                AgentsKind::Research,
                AgentsKind::Stop,
                AgentsKind::Result,
            ],
            Vec::new(),
        )
    }

    /// The Maintainer: a research round and the stop that ends one.
    #[must_use]
    pub fn maintainer() -> Self {
        Self::from_kinds(
            Surface::Role,
            &[AgentsKind::Research, AgentsKind::Stop],
            Vec::new(),
        )
    }

    /// A guest account's Assistant: exactly the kinds granted to the account.
    #[must_use]
    pub fn for_account(kinds: &[AgentsKind]) -> Self {
        Self::from_kinds(Surface::Account, kinds, Vec::new())
    }

    /// A custom role: the granted kinds, plus `list` that every role holder has; assigned to
    /// `assigned_accounts`, which it may therefore address as assistants.
    #[must_use]
    pub fn granted(kinds: &[AgentsKind], assigned_accounts: &[String]) -> Self {
        Self::from_kinds(Surface::Role, kinds, assigned_accounts.to_vec())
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
        if owner_surface {
            return SendPolicy {
                addressees: Addressee::OFFERED.to_vec(),
                analyses: Analysis::ALL.to_vec(),
                owner_surface: true,
                account: None,
            };
        }
        let (addressees, analyses, account) = match self.surface {
            Surface::Account => {
                let admin_assistant = self.kinds.contains(&AgentsKind::SendAdmin);
                let own = self.kinds.contains(&AgentsKind::SendOwn);
                let mut roles: Vec<String> = Vec::new();
                for kind in &self.kinds {
                    if let AgentsKind::SendRoleNamed(name) = kind
                        && !roles.contains(name)
                    {
                        roles.push(name.clone());
                    }
                }
                let mut addressees = Vec::new();
                if admin_assistant || own {
                    addressees.push(Addressee::Assistant);
                }
                if own {
                    addressees.push(Addressee::Branch);
                }
                if !roles.is_empty() {
                    addressees.push(Addressee::Role);
                }
                let analyses = if own || self.kinds.contains(&AgentsKind::ResearchQuick) {
                    vec![Analysis::Quick]
                } else {
                    Vec::new()
                };
                (
                    addressees,
                    analyses,
                    Some(crate::tools::send::AccountScope {
                        admin_assistant,
                        own,
                        roles,
                    }),
                )
            }
            Surface::Role => {
                let mut addressees = Vec::new();
                if !self.assigned_accounts.is_empty() {
                    addressees.push(Addressee::Assistant);
                }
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
                (addressees, analyses, None)
            }
        };
        SendPolicy {
            addressees,
            analyses,
            owner_surface: false,
            account,
        }
    }

    /// The named reach `stop`/`result` resolve within, derived from the same kinds the schema is
    /// built from.
    fn named_reach(&self) -> NamedReach {
        let SendPolicy {
            addressees,
            account,
            ..
        } = self.send_policy();
        match account {
            None => NamedReach::Full,
            Some(scope) => NamedReach::Account {
                branches: addressees.contains(&Addressee::Branch),
                roles: scope.roles,
            },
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
        let listing = crate::active_agents::list(&viewer).await?;
        Ok(render_tool_listing(&listing, Utc::now()))
    }

    /// `stop` — end unfinished work by row id or by branch/role name.
    async fn stop(&self, args: &Value) -> Result<String> {
        let viewer = self.viewer().await?;
        let reach = self.named_reach();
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
        stop_named(&viewer, name.as_deref().unwrap_or_default(), &reach).await
    }

    /// `result` — a message's state and answer, never waiting.
    async fn result(&self, args: &Value) -> Result<String> {
        let viewer = self.viewer().await?;
        let reach = self.named_reach();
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
        result_named(&viewer, name.as_deref().unwrap_or_default(), &reach).await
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
    let described = crate::tools::grants::describe_all(crate::tools::grants::Holder::Role, tools);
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

/// Which named conversations `stop`/`result` may resolve: a role-surface holder resolves branches
/// and custom roles; an account only the addressees its kinds offer, and only its assigned roles.
#[derive(Debug)]
enum NamedReach {
    Full,
    Account { branches: bool, roles: Vec<String> },
}

impl NamedReach {
    fn allows_branch(&self) -> bool {
        matches!(self, Self::Full | Self::Account { branches: true, .. })
    }

    fn allows_role(&self, role: &str) -> bool {
        match self {
            Self::Full => true,
            Self::Account { roles, .. } => roles.iter().any(|assigned| assigned == role),
        }
    }

    fn allows_any_role(&self) -> bool {
        matches!(self, Self::Full)
            || matches!(self, Self::Account { roles, .. } if !roles.is_empty())
    }

    fn allows_conversation(&self, conversation: &Conversation) -> bool {
        match conversation.kind {
            Kind::Branch => self.allows_branch(),
            Kind::Role | Kind::RoleBranch => self.allows_role(&conversation.role),
            _ => true,
        }
    }
}

/// The `(id, account)` of conversations whose `column` equals `name` among `kinds`, scoped to
/// `account` unless `None`, in id order.
async fn named_conversation_rows(
    conn: &Connection,
    column: &str,
    kinds: &str,
    name: &str,
    account: Option<&str>,
) -> Result<Vec<(String, String)>> {
    conn.query(
        &format!(
            "SELECT id, account FROM conversations WHERE {column} = ?1 AND kind IN ({kinds}) \
             AND (?2 IS NULL OR account = ?2) ORDER BY id"
        ),
        params![name, account],
    )
    .await?
    .iter()
    .map(|row| Ok((row.get(0)?, row.get(1)?)))
    .collect()
}

/// Find a branch, role-branch or custom role by its name (or a conversation by its id). A name
/// resolves within the viewer's own account; the admin assistant resolves any account's, and an
/// ambiguous custom role name is refused rather than guessed.
async fn resolve_named_conversation(
    conn: &Connection,
    viewer: &Conversation,
    name: &str,
    reach: &NamedReach,
) -> Result<Option<Conversation>> {
    if let Some(conv) = conversations::get(conn, name).await? {
        let in_account = is_admin_viewer(viewer) || conv.account == viewer.account;
        return Ok((in_account && reach.allows_conversation(&conv)).then_some(conv));
    }
    let account = (!is_admin_viewer(viewer)).then_some(viewer.account.as_str());
    if reach.allows_branch() || reach.allows_any_role() {
        let branches =
            named_conversation_rows(conn, "name", "'branch', 'role-branch'", name, account).await?;
        for (id, _) in branches {
            if let Some(conv) = conversations::get(conn, &id).await?
                && reach.allows_conversation(&conv)
            {
                return Ok(Some(conv));
            }
        }
    }
    if !reach.allows_any_role() || !reach.allows_role(name) {
        return Ok(None);
    }
    let roles = named_conversation_rows(conn, "role", "'role'", name, account).await?;
    match roles.as_slice() {
        [] => Ok(None),
        [(id, _)] => conversations::get(conn, id).await,
        _ => {
            let accounts: Vec<&str> = roles.iter().map(|(_, account)| account.as_str()).collect();
            anyhow::bail!(
                "usage: custom role `{name}` has conversations for accounts {} — name the message \
                 by its `job_id` instead",
                accounts.join(", ")
            )
        }
    }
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
            let Some(stopped) =
                agent_messages::stop_row_tx(tx, id, Some("stopped by a caller")).await?
            else {
                return Ok(RowStop::Finished);
            };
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

async fn stop_named(viewer: &Conversation, name: &str, reach: &NamedReach) -> Result<String> {
    let conn = &crate::session::store().conn;
    let Some(conversation) = resolve_named_conversation(conn, viewer, name, reach).await? else {
        if reach.allows_role(name)
            && let Some(hint) = one_off_role_hint(name, "stop").await?
        {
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
                if let Some(convs) =
                    agent_messages::stop_row_tx(tx, row_id, Some("stopped by a caller")).await?
                {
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

async fn result_named(viewer: &Conversation, name: &str, reach: &NamedReach) -> Result<String> {
    let conn = &crate::session::store().conn;
    let Some(conversation) = resolve_named_conversation(conn, viewer, name, reach).await? else {
        if reach.allows_role(name)
            && let Some(hint) = one_off_role_hint(name, "result").await?
        {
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

/// One tool-listing line: identity, workspace, working time and current activity.
fn render_agent_line(entry: &ActiveAgent, now: DateTime<Utc>) -> String {
    let mut line = format!("- {}", entry.role);
    if let Some(branch) = &entry.branch {
        let _ = write!(line, " [{branch}]");
    }
    let workspace = if entry.workspace.is_empty() {
        "?"
    } else {
        entry.workspace.as_str()
    };
    let started = entry.started_at_or(now);
    let elapsed = format_elapsed(now, started);
    let _ = write!(line, " in {workspace} — running for {elapsed}");
    let activity = entry.activity.trim();
    if !activity.is_empty() {
        let _ = write!(line, " ({activity})");
    }
    line
}

/// The `agents` tool's `list` text.
pub(crate) fn render_tool_listing(entries: &[ActiveAgent], now: DateTime<Utc>) -> String {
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

#[async_trait]
impl Tool for AgentsTool {
    fn name(&self) -> &'static str {
        NAME
    }

    /// A send goes into the calling turn's conversation.
    fn runs_as_a_check(&self) -> bool {
        false
    }

    /// The owner's Assistant is told about the custom-role actions it alone manages; an account's
    /// Assistant is told exactly the kinds granted to it; every other holder reads the shared
    /// description without them.
    fn description(&self) -> String {
        if self.surface == Surface::Account {
            let body = filled_asset(
                "tool/agents_account.md",
                &[("{{capabilities}}", &account_capabilities_text(&self.kinds))],
            );
            return crate::tools::tool_reference::standing(NAME, &body);
        }
        let mut body = filled_asset("tool/agents.md", &[]);
        if self.manages_custom_roles() {
            body.push_str("\n\n");
            body.push_str(&filled_asset("tool/agents_custom_roles.md", &[]));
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
        let semantics = actions_semantics(&self.actions, &policy);
        let mut description =
            filled_asset("tool/agents_actions.md", &[("{{semantics}}", &semantics)]);
        if self.manages_custom_roles() {
            description.push(' ');
            description.push_str(&filled_asset("tool/agents_custom_role_actions.md", &[]));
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
                string_property(filled_asset("tool/agents_message.md", &[])),
            );
            if !policy.addressees.is_empty() {
                properties.insert(
                    send::ADDRESSEE_ARG.to_string(),
                    json!({
                        "type": "string",
                        "enum": policy.addressees.iter().map(|a| a.as_str()).collect::<Vec<_>>(),
                        "description": addressee_description(&policy)
                    }),
                );
            }
            if !policy.analyses.is_empty() {
                properties.insert(
                    send::ANALYSIS_ARG.to_string(),
                    json!({
                        "type": "string",
                        "enum": policy.analyses.iter().map(|analysis| analysis.as_str()).collect::<Vec<_>>(),
                        "description": analysis_description(&policy),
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
                    string_property(address_description(
                        "tool/agents_branch.md",
                        &policy,
                        "{{parts}}",
                        None,
                    )),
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
                    string_property(name_description(&policy)),
                );
            }
            if policy.account.is_none()
                && (policy
                    .addressees
                    .iter()
                    .any(|a| matches!(a, Addressee::Branch | Addressee::Manager | Addressee::Role))
                    || policy.analyses.contains(&Analysis::Quick))
            {
                properties.insert(
                    send::WORKSPACE_ARG.to_string(),
                    string_property(workspace_description(&policy)),
                );
            }
            if policy.owner_surface {
                properties.insert(
                    send::FOR_ARG.to_string(),
                    json!({
                        "type": ["object", "string"],
                        "description": filled_asset("tool/agents_for_schema.md", &[]),
                    }),
                );
                properties.insert(
                    send::EXTRACT_ARG.to_string(),
                    json!({
                        "type": ["object", "string"],
                        "description": filled_asset("tool/agents_extract_schema.md", &[]),
                    }),
                );
            }
            if !policy.addressees.is_empty() {
                properties.insert(
                    send::IS_REQUEST_ARG.to_string(),
                    json!({
                        "type": "boolean",
                        "description": filled_asset("tool/agents_is_request.md", &[]),
                    }),
                );
            }
        }
        if has_watch {
            properties.insert(
                send::AGENT_ARG.to_string(),
                string_property(address_description(
                    "tool/agents_agent.md",
                    &policy,
                    "{{kinds}}",
                    Some("any"),
                )),
            );
            properties.insert(
                send::JOB_ID_ARG.to_string(),
                string_property(filled_asset("tool/agents_job_id.md", &[])),
            );
        }
        if self.manages_custom_roles() {
            let custom_note = filled_asset("tool/agents_custom_role_name.md", &[]);
            let description = match properties.get("name").and_then(|p| p.get("description")) {
                Some(Value::String(existing)) => format!("{existing} {custom_note}"),
                _ => custom_note,
            };
            properties.insert("name".to_string(), string_property(description));
            properties.insert(
                "prompt".to_string(),
                string_property(filled_asset("tool/agents_custom_role_prompt.md", &[])),
            );
            properties.insert(
                "tools".to_string(),
                json!({
                    "type": "array",
                    "items": { "type": "string" },
                    "description": filled_asset("tool/agents_custom_role_tools.md", &[]),
                }),
            );
            properties.insert(
                "behavior".to_string(),
                json!({
                    "type": "string",
                    "enum": ["continuous", "one_off"],
                    "description": filled_asset("tool/agents_custom_role_behavior.md", &[]),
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
        assert_eq!(
            actions(&AgentsTool::for_account(&[AgentsKind::List])),
            ["list"]
        );
        assert_eq!(actions(&AgentsTool::engineer()), ["send", "list", "result"]);
        assert_eq!(
            actions(&AgentsTool::manager()),
            ["send", "list", "stop", "result"]
        );
        assert_eq!(actions(&AgentsTool::maintainer()), ["send", "list", "stop"]);
        assert_eq!(
            actions(&AgentsTool::granted(&[AgentsKind::ResearchQuick], &[])),
            ["send", "list"]
        );
        assert_eq!(
            actions(&AgentsTool::granted(
                &[AgentsKind::SendBranch, AgentsKind::Stop],
                &[]
            )),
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
            AgentsTool::for_account(&[AgentsKind::List]),
            AgentsTool::engineer(),
            AgentsTool::manager(),
            AgentsTool::maintainer(),
            AgentsTool::granted(&[AgentsKind::SendBranch, AgentsKind::Research], &[]),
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

        let deep = props(&AgentsTool::granted(&[AgentsKind::ResearchDeep], &[]));
        assert_eq!(deep["analysis"]["enum"], json!(["deep"]));
        assert!(deep.get("addressee").is_none());
        assert!(deep.get("for").is_none());

        let branch = props(&AgentsTool::granted(&[AgentsKind::SendBranch], &[]));
        assert_eq!(branch["addressee"]["enum"], json!(["branch"]));
        assert!(branch.get("analysis").is_none());

        let guest = props(&AgentsTool::for_account(&[AgentsKind::List]));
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
            AgentsTool::granted(&[AgentsKind::Stop], &[]).execute(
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
        let tool = AgentsTool::granted(&[AgentsKind::Stop], &[]);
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
            AgentsTool::granted(&[AgentsKind::Stop], &[])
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

    #[test]
    fn listings_render_elapsed_working_time_and_the_tool_keeps_the_row_id() {
        let now = DateTime::parse_from_rfc3339("2026-12-27T00:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let entry = ActiveAgent {
            agent_id: "conv-1".to_string(),
            conversation_id: "conv-1".to_string(),
            row_id: Some(7),
            role: "manager".to_string(),
            role_token: "manager".to_string(),
            branch: None,
            workspace: "jobsearch".to_string(),
            ticket: Some("job-1".to_string()),
            activity: "shell".to_string(),
            activity_label: None,
            running_tool: Some("shell".to_string()),
            round_started_at: Some((now - chrono::Duration::seconds(5)).to_rfc3339()),
            started_at: (now - chrono::Duration::seconds(90)).to_rfc3339(),
        };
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
        let guest = "delete_probe_guest";
        crate::users::store().add_user(guest).await.unwrap();
        crate::users::store()
            .update_grant_entry(guest, "agents:send:role:probe_role_delete", true)
            .await
            .unwrap();
        crate::users::store()
            .update_grant_entry(guest, "agents:send:admin", true)
            .await
            .unwrap();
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
        assert_eq!(
            crate::users::granted_tools_checked(guest).await.unwrap(),
            vec!["agents:send:admin".to_string()],
            "the deleted role's assignment is removed from account grants"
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
        let tool = AgentsTool::granted(&[AgentsKind::SendBranch], &[]);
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
        let canonical: Vec<&str> = AgentsKind::CANONICAL.iter().map(|(s, _)| *s).collect();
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
            assert_eq!(
                AgentsKind::parse(spelling),
                Some(kind.clone()),
                "{spelling}"
            );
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
            resumed: false,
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
        let hidden = result_named(&viewer, &secret_name, &NamedReach::Full)
            .await
            .unwrap();
        assert_eq!(
            hidden,
            format!("Not found: no branch or custom role named `{secret_name}`.")
        );
        let seen = result_named(&admin, &secret_name, &NamedReach::Full)
            .await
            .unwrap();
        assert!(seen.contains("secret answer"), "{seen}");
    }

    #[tokio::test]
    async fn named_role_stop_and_result_are_scoped_to_the_viewer_account() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let suffix = crate::generate_id().replace('-', "_");
        let role_name = format!("scope_role_{suffix}");
        let a = format!("scope_a_{suffix}");
        let b = format!("scope_b_{suffix}");
        crate::custom_role::create(&role_name, "p", &[], CustomRoleBehavior::Continuous)
            .await
            .unwrap();
        let role_a = targets::resolve(&Target::Role {
            role: role_name.clone(),
            branch: None,
            workspace: format!("personal:{a}"),
            account: a.clone(),
        })
        .await
        .unwrap();
        let role_b = targets::resolve(&Target::Role {
            role: role_name.clone(),
            branch: None,
            workspace: format!("personal:{b}"),
            account: b.clone(),
        })
        .await
        .unwrap();
        let ass_a = assistant(&a).await;
        let ass_b = assistant(&b).await;
        let conn = &crate::session::store().conn;
        let row_a = seed_row(&role_a.id, &ass_a.id, "q", &format!("personal:{a}")).await;
        conn.execute(
            "UPDATE messages SET status = 'done', answer = 'answer A' WHERE id = ?1",
            params![row_a],
        )
        .await
        .unwrap();
        let row_b = seed_row(&role_b.id, &ass_b.id, "q2", &format!("personal:{b}")).await;
        conn.execute(
            "UPDATE messages SET status = 'done', answer = 'answer B' WHERE id = ?1",
            params![row_b],
        )
        .await
        .unwrap();

        let seen = result_named(&ass_b, &role_name, &NamedReach::Full)
            .await
            .unwrap();
        assert!(
            seen.contains("answer B") && !seen.contains("answer A"),
            "{seen}"
        );

        let queued_a = seed_row(&role_a.id, &ass_a.id, "work", &format!("personal:{a}")).await;
        let queued_b = seed_row(&role_b.id, &ass_b.id, "work", &format!("personal:{b}")).await;
        // A conversation id from another account is not resolved by name or id.
        let foreign_result = result_named(&ass_b, &role_a.id, &NamedReach::Full)
            .await
            .unwrap();
        assert_eq!(
            foreign_result,
            format!("Not found: no branch or custom role named `{}`.", role_a.id)
        );
        let foreign_stop = stop_named(&ass_b, &role_a.id, &NamedReach::Full)
            .await
            .unwrap();
        assert_eq!(
            foreign_stop,
            format!("Not found: no branch or custom role named `{}`.", role_a.id)
        );
        let stopped = stop_named(&ass_b, &role_name, &NamedReach::Full)
            .await
            .unwrap();
        assert!(stopped.contains("Stopped 1"), "{stopped}");
        assert_eq!(
            agent_messages::get(conn, queued_a)
                .await
                .unwrap()
                .unwrap()
                .status,
            Status::Queued
        );
        assert_eq!(
            agent_messages::get(conn, queued_b)
                .await
                .unwrap()
                .unwrap()
                .status,
            Status::Stopped
        );

        // The admin assistant resolves a role conversation created under a guest account.
        let admin_role = format!("admin_scope_role_{suffix}");
        crate::custom_role::create(&admin_role, "p", &[], CustomRoleBehavior::Continuous)
            .await
            .unwrap();
        let admin_conv = targets::resolve(&Target::Role {
            role: admin_role.clone(),
            branch: None,
            workspace: format!("personal:{a}"),
            account: a.clone(),
        })
        .await
        .unwrap();
        let admin_row = seed_row(&admin_conv.id, &ass_a.id, "q3", &format!("personal:{a}")).await;
        conn.execute(
            "UPDATE messages SET status = 'done', answer = 'admin visible answer' WHERE id = ?1",
            params![admin_row],
        )
        .await
        .unwrap();
        let admin = assistant(crate::users::ADMIN_USER_NAME).await;
        let seen = result_named(&admin, &admin_role, &NamedReach::Full)
            .await
            .unwrap();
        assert!(seen.contains("admin visible answer"), "{seen}");
        let queued = seed_row(&admin_conv.id, &ass_a.id, "work", &format!("personal:{a}")).await;
        let stopped = stop_named(&admin, &admin_role, &NamedReach::Full)
            .await
            .unwrap();
        assert!(stopped.contains("Stopped 1"), "{stopped}");
        assert_eq!(
            agent_messages::get(conn, queued)
                .await
                .unwrap()
                .unwrap()
                .status,
            Status::Stopped
        );
        // A role assigned to two accounts has two conversations: the admin must not guess one by
        // role name and is pointed at the message id instead.
        for outcome in [
            result_named(&admin, &role_name, &NamedReach::Full)
                .await
                .unwrap_err()
                .to_string(),
            stop_named(&admin, &role_name, &NamedReach::Full)
                .await
                .unwrap_err()
                .to_string(),
        ] {
            assert!(
                outcome.contains("job_id") && outcome.contains(&a) && outcome.contains(&b),
                "{outcome}"
            );
        }
    }

    #[test]
    fn account_agents_tool_exposes_only_the_granted_kinds() {
        let props = |tool: &AgentsTool| -> Value { tool.parameters_schema()["properties"].clone() };

        let list = AgentsTool::for_account(&[AgentsKind::List]);
        assert_eq!(actions(&list), ["list"]);
        let list_schema = props(&list);
        assert!(list_schema.get("message").is_none());
        let list_actions = list_schema["action"]["description"]
            .as_str()
            .expect("the action description");
        assert!(!list_actions.contains("`send`"), "{list_actions}");

        let admin_tool = AgentsTool::for_account(&[AgentsKind::SendAdmin]);
        assert_eq!(actions(&admin_tool), ["send"]);
        let admin_schema = props(&admin_tool);
        assert_eq!(admin_schema["addressee"]["enum"], json!(["assistant"]));
        assert!(admin_schema["name"].is_object());
        assert!(admin_schema.get("branch").is_none());
        assert!(admin_schema.get("workspace").is_none());

        let both = AgentsTool::for_account(&[AgentsKind::SendAdmin, AgentsKind::SendOwn]);
        let both_name = both.parameters_schema()["properties"]["name"]["description"]
            .as_str()
            .expect("the schema describes `name`")
            .to_string();
        assert!(
            both_name.contains("admin") && both_name.contains("own assistant"),
            "{both_name}"
        );

        let own = AgentsTool::for_account(&[AgentsKind::SendOwn]);
        assert_eq!(actions(&own), ["send", "stop", "result"]);
        let own_schema = props(&own);
        assert_eq!(
            own_schema["addressee"]["enum"],
            json!(["assistant", "branch"])
        );
        assert_eq!(
            own_schema["action"]["enum"],
            json!(["send", "stop", "result"])
        );
        assert_eq!(own_schema["analysis"]["enum"], json!(["quick"]));
        assert!(own_schema.get("workspace").is_none());
        assert!(own_schema.get("agent").is_some());

        let research = AgentsTool::for_account(&[AgentsKind::ResearchQuick]);
        assert_eq!(actions(&research), ["send"]);
        let research_schema = props(&research);
        assert_eq!(research_schema["analysis"]["enum"], json!(["quick"]));
        assert!(research_schema.get("addressee").is_none());
        assert!(research_schema.get("name").is_none());
        let research_actions = research_schema["action"]["description"]
            .as_str()
            .expect("the action description");
        assert!(
            research_actions.contains("analysis run"),
            "{research_actions}"
        );
        assert!(
            !research_actions.contains("addressee"),
            "{research_actions}"
        );

        let role = AgentsTool::for_account(&[AgentsKind::SendRoleNamed("helper".to_string())]);
        assert_eq!(actions(&role), ["send"]);
        let role_schema = props(&role);
        assert_eq!(role_schema["addressee"]["enum"], json!(["role"]));
        let role_name = role_schema["name"]["description"]
            .as_str()
            .expect("the schema describes `name`");
        assert!(role_name.contains("helper"), "{role_name}");
        assert!(role_schema.get("branch").is_some());

        let role_only = AgentsTool::granted(&[], &["alice".to_string()]);
        let role_only_schema = props(&role_only);
        assert_eq!(role_only_schema["addressee"]["enum"], json!(["assistant"]));
        assert!(role_only_schema.get("name").is_some());
        assert!(role_only_schema.get("branch").is_none());
    }

    /// Every named schema clause exists under the key its field picks, including the dynamic
    /// addressee, analysis and reach keys.
    #[test]
    fn schema_named_clauses_cover_their_keys() {
        for (asset, expected) in [
            (
                "tool/agents_action_clauses.md",
                &[
                    "list",
                    "result",
                    "send_addressee",
                    "send_addressee_analysis",
                    "send_analysis",
                    "stop",
                ][..],
            ),
            (
                "tool/agents_addressee_parts.md",
                &["assistant", "branch", "manager", "role"][..],
            ),
            (
                "tool/agents_assistant_reach.md",
                &["account", "admin", "assigned", "own"][..],
            ),
            ("tool/agents_name_parts.md", &["assigned_role", "role"][..]),
            (
                "tool/agents_analysis.md",
                &["analysis_only", "deep", "quick", "with_addressees"][..],
            ),
            ("tool/agents_branch.md", &["branch", "role", "template"][..]),
            (
                "tool/agents_agent.md",
                &["any", "branch", "role", "template"][..],
            ),
            (
                "tool/agents_workspace.md",
                &["with_deep", "without_deep"][..],
            ),
        ] {
            let names = crate::prompt::named_section_names(asset);
            for key in expected {
                assert!(
                    names.iter().any(|name| name == key),
                    "{asset} has no section '@@{key}' (has {names:?})"
                );
            }
        }
        for (section, fields) in [
            (
                "admin",
                &["name", "name_with_own", "target", "target_with_own"][..],
            ),
            ("own", &["name", "target"][..]),
            ("account", &["name", "target"][..]),
            ("assigned", &["name", "target"][..]),
        ] {
            for field in fields {
                assert!(!reach_field(section, field).is_empty(), "{section}.{field}");
            }
        }
    }

    /// The capability prompt lists the granted account kinds and no others.
    #[test]
    fn account_capability_prompt_lists_only_the_granted_kinds() {
        let list_only = account_capabilities_text(&[AgentsKind::List]);
        assert!(list_only.contains("`list`"), "{list_only}");
        assert!(!list_only.contains("send"), "{list_only}");
        let send = account_capabilities_text(&[AgentsKind::SendAdmin]);
        assert_eq!(
            send,
            format!(
                "{}\n\n{}",
                filled_asset("role/assistant_agents_send_admin.md", &[]),
                filled_asset("role/assistant_agents_send_note.md", &[]),
            )
        );
        let text = account_capabilities_text(&[AgentsKind::SendAdmin, AgentsKind::List]);
        assert!(text.contains("`list`"), "{text}");
        assert!(text.contains("`send:admin`"), "{text}");
        assert!(!text.contains("send:own"), "{text}");
        let all = account_capabilities_text(&[
            AgentsKind::ResearchQuick,
            AgentsKind::SendOwn,
            AgentsKind::SendRoleNamed("helper".to_string()),
        ]);
        assert!(all.contains("`research:quick`"), "{all}");
        assert!(all.contains("`send:own`"), "{all}");
        assert!(all.contains("`send:role:helper`"), "{all}");
        assert!(!all.contains("`send:admin`"), "{all}");
    }

    #[tokio::test]
    async fn an_account_assistant_addresses_only_what_its_kinds_allow() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let (_dir, temp) = crate::util::test::temp_workspace_path(&[]);
        let ws = crate::util::test::create_test_workspace(
            &temp.to_string_lossy(),
            "ws_account_reach_probe",
        )
        .await;
        crate::workspace::store()
            .set_paused(&ws.name, true)
            .await
            .unwrap();
        let guest = assistant("account_reach_probe").await;
        crate::users::store()
            .add_user("account_reach_probe")
            .await
            .unwrap();
        crate::custom_role::create(
            "account_reach_helper",
            "p",
            &[],
            CustomRoleBehavior::Continuous,
        )
        .await
        .unwrap();

        // `send:admin` reaches the admin assistant alone, by `name` or by default.
        let admin_only = AgentsTool::for_account(&[AgentsKind::SendAdmin]);
        for name in [json!("admin"), Value::Null] {
            let sent = run_as(
                &guest,
                admin_only.execute(
                    &ws,
                    json!({
                        "action": "send",
                        "addressee": "assistant",
                        "name": name,
                        "message": "I need a new tool"
                    }),
                ),
            )
            .await
            .unwrap_or_else(|e| panic!("send:admin must reach the admin assistant: {e}"));
            assert!(sent.contains("assistant of `admin`"), "{sent}");
        }
        let err = run_as(
            &guest,
            admin_only.execute(
                &ws,
                json!({
                    "action": "send",
                    "addressee": "assistant",
                    "name": "other_account_probe",
                    "message": "hi"
                }),
            ),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.contains("may not address"), "{err}");
        let err = run_as(
            &guest,
            admin_only.execute(
                &ws,
                json!({"action": "send", "addressee": "branch", "message": "hi"}),
            ),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.contains("may not send"), "{err}");

        // `send:own` reaches the account's own assistant and refuses the admin assistant.
        let own = AgentsTool::for_account(&[AgentsKind::SendOwn]);
        let sent = run_as(
            &guest,
            own.execute(
                &ws,
                json!({"action": "send", "addressee": "assistant", "message": "a note"}),
            ),
        )
        .await
        .unwrap();
        assert!(
            sent.contains("assistant of `account_reach_probe`"),
            "{sent}"
        );
        let err = run_as(
            &guest,
            own.execute(
                &ws,
                json!({
                    "action": "send",
                    "addressee": "assistant",
                    "name": "admin",
                    "message": "hi"
                }),
            ),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.contains("may not address"), "{err}");

        // With both kinds, omitting `name` resolves to the account's own assistant, `admin` to the
        // admin assistant.
        let both = AgentsTool::for_account(&[AgentsKind::SendAdmin, AgentsKind::SendOwn]);
        let sent = run_as(
            &guest,
            both.execute(
                &ws,
                json!({"action": "send", "addressee": "assistant", "message": "a note"}),
            ),
        )
        .await
        .unwrap();
        assert!(
            sent.contains("assistant of `account_reach_probe`"),
            "{sent}"
        );
        let sent = run_as(
            &guest,
            both.execute(
                &ws,
                json!({
                    "action": "send",
                    "addressee": "assistant",
                    "name": "admin",
                    "message": "a note"
                }),
            ),
        )
        .await
        .unwrap();
        assert!(sent.contains("assistant of `admin`"), "{sent}");

        // `send:own` reaches the account's own branch, and its stop/result are held.
        let sent = run_as(
            &guest,
            own.execute(
                &ws,
                json!({
                    "action": "send",
                    "addressee": "branch",
                    "branch": "account-reach-branch",
                    "message": "work"
                }),
            ),
        )
        .await
        .expect("send:own reaches the account's own branch");
        assert!(sent.contains("branch `account-reach-branch`"), "{sent}");
        let err = run_as(
            &guest,
            own.execute(
                &ws,
                json!({
                    "action": "send",
                    "addressee": "branch",
                    "branch": "account-reach-branch",
                    "workspace": "personal:admin",
                    "message": "work"
                }),
            ),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("unknown field") || err.contains("workspace"),
            "{err}"
        );
        targets::resolve(&Target::Branch {
            branch: "account-reach-admin-branch".to_string(),
            workspace: "personal:admin".to_string(),
            account: "admin".to_string(),
            generated: false,
        })
        .await
        .unwrap();
        let err = run_as(
            &guest,
            own.execute(
                &ws,
                json!({
                    "action": "send",
                    "addressee": "branch",
                    "branch": "account-reach-admin-branch",
                    "message": "work"
                }),
            ),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.contains("another account"), "{err}");

        // `send:role:<name>` reaches the assigned role alone.
        let role_only =
            AgentsTool::for_account(&[AgentsKind::SendRoleNamed("account_reach_helper".into())]);
        let sent = run_as(
            &guest,
            role_only.execute(
                &ws,
                json!({
                    "action": "send",
                    "addressee": "role",
                    "name": "account_reach_helper",
                    "message": "check this"
                }),
            ),
        )
        .await
        .expect("send:role reaches the assigned role");
        assert!(
            sent.contains("custom role `account_reach_helper`"),
            "{sent}"
        );
        let err = run_as(
            &guest,
            role_only.execute(
                &ws,
                json!({
                    "action": "send",
                    "addressee": "role",
                    "name": "probe_other_role",
                    "message": "hi"
                }),
            ),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.contains("may not address custom role"), "{err}");
        targets::resolve(&Target::Role {
            role: "account_reach_helper".to_string(),
            branch: Some("admin-role-branch".to_string()),
            workspace: ws.name.clone(),
            account: "admin".to_string(),
        })
        .await
        .unwrap();
        let err = run_as(
            &guest,
            role_only.execute(
                &ws,
                json!({
                    "action": "send",
                    "addressee": "role",
                    "name": "account_reach_helper",
                    "branch": "admin-role-branch",
                    "message": "join"
                }),
            ),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.contains("name is taken"), "{err}");

        // `send:own` stops and reads its own branch, and cannot reach another account's.
        let stopped = run_as(
            &guest,
            own.execute(
                &ws,
                json!({"action": "stop", "agent": "account-reach-branch"}),
            ),
        )
        .await
        .unwrap();
        assert!(stopped.contains("Stopped 1"), "{stopped}");
        let result = run_as(
            &guest,
            own.execute(
                &ws,
                json!({"action": "result", "agent": "account-reach-branch"}),
            ),
        )
        .await
        .unwrap();
        assert!(result.contains("was stopped"), "{result}");
        for action in ["stop", "result"] {
            let hidden = run_as(
                &guest,
                own.execute(
                    &ws,
                    json!({"action": action, "agent": "account-reach-admin-branch"}),
                ),
            )
            .await
            .unwrap();
            assert!(hidden.contains("Not found"), "{action}: {hidden}");
        }

        // `send:own` resolves named branches alone, never a role conversation in its account.
        let role_conv = targets::resolve(&Target::Role {
            role: "account_reach_helper".to_string(),
            branch: None,
            workspace: ws.name.clone(),
            account: "account_reach_probe".to_string(),
        })
        .await
        .unwrap();
        let role_row = seed_row(&role_conv.id, &guest.id, "role work", &ws.name).await;
        let hidden = run_as(
            &guest,
            own.execute(
                &ws,
                json!({"action": "stop", "agent": "account_reach_helper"}),
            ),
        )
        .await
        .unwrap();
        assert!(hidden.contains("Not found"), "{hidden}");
        assert_eq!(
            agent_messages::get(&crate::session::store().conn, role_row)
                .await
                .unwrap()
                .unwrap()
                .status,
            Status::Queued
        );
        let own_and_role = AgentsTool::for_account(&[
            AgentsKind::SendOwn,
            AgentsKind::SendRoleNamed("account_reach_helper".into()),
        ]);
        let stopped = run_as(
            &guest,
            own_and_role.execute(
                &ws,
                json!({"action": "stop", "agent": "account_reach_helper"}),
            ),
        )
        .await
        .unwrap();
        assert!(stopped.contains("Stopped"), "{stopped}");
        assert_eq!(
            agent_messages::get(&crate::session::store().conn, role_row)
                .await
                .unwrap()
                .unwrap()
                .status,
            Status::Stopped
        );

        // A role branch follows its role's reach: `send:own` alone cannot resolve it, while
        // `send:role:<name>` can.
        let role_branch_conv = targets::resolve(&Target::Role {
            role: "account_reach_helper".to_string(),
            branch: Some("account-reach-role-branch".to_string()),
            workspace: ws.name.clone(),
            account: "account_reach_probe".to_string(),
        })
        .await
        .unwrap();
        assert_eq!(role_branch_conv.kind, Kind::RoleBranch);
        let branch_row = seed_row(
            &role_branch_conv.id,
            &guest.id,
            "role branch work",
            &ws.name,
        )
        .await;
        let hidden = run_as(
            &guest,
            own.execute(
                &ws,
                json!({"action": "stop", "agent": "account-reach-role-branch"}),
            ),
        )
        .await
        .unwrap();
        assert!(hidden.contains("Not found"), "{hidden}");
        assert_eq!(
            agent_messages::get(&crate::session::store().conn, branch_row)
                .await
                .unwrap()
                .unwrap()
                .status,
            Status::Queued
        );
        let stopped = run_as(
            &guest,
            own_and_role.execute(
                &ws,
                json!({"action": "stop", "agent": "account-reach-role-branch"}),
            ),
        )
        .await
        .unwrap();
        assert!(stopped.contains("Stopped"), "{stopped}");
        assert_eq!(
            agent_messages::get(&crate::session::store().conn, branch_row)
                .await
                .unwrap()
                .unwrap()
                .status,
            Status::Stopped
        );

        // `research:quick` holds the quick analysis and refuses the deep one.
        let research = AgentsTool::for_account(&[AgentsKind::ResearchQuick]);
        let sent = run_as(
            &guest,
            research.execute(
                &ws,
                json!({"action": "send", "analysis": "quick", "message": "q"}),
            ),
        )
        .await
        .expect("research:quick runs a quick analysis");
        assert!(sent.contains("quick analysis run"), "{sent}");
        let err = run_as(
            &guest,
            research.execute(
                &ws,
                json!({"action": "send", "analysis": "deep", "message": "q"}),
            ),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.contains("analysis"), "{err}");
    }

    #[tokio::test]
    async fn an_assigned_custom_role_and_the_account_assistant_reach_each_other() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let (_dir, ws) = temp_workspace(&[]);
        let guest_name = "assigned_role_guest";
        crate::users::store().add_user(guest_name).await.unwrap();
        let guest = assistant(guest_name).await;
        let role_name = "assigned_helper_role";
        crate::custom_role::create(
            role_name,
            "p",
            &["agents:send:branch".to_string()],
            CustomRoleBehavior::Continuous,
        )
        .await
        .unwrap();
        crate::users::store()
            .update_grant_entry(guest_name, &format!("agents:send:role:{role_name}"), true)
            .await
            .unwrap();
        assert_eq!(
            crate::users::accounts_assigned_role(role_name)
                .await
                .unwrap(),
            vec![guest_name.to_string()]
        );

        // The account's assistant writes to the assigned role.
        let account = crate::tools::custom::AccountTools::of(guest_name).await;
        assert!(
            account
                .agents_kinds()
                .contains(&crate::tools::agents::AgentsKind::SendRoleNamed(
                    role_name.to_string()
                )),
            "the grant assigns the role to the account"
        );
        let account_tool = AgentsTool::for_account(&account.agents_kinds());
        let sent = run_as(
            &guest,
            account_tool.execute(
                &ws,
                json!({
                    "action": "send",
                    "addressee": "role",
                    "name": role_name,
                    "message": "review this"
                }),
            ),
        )
        .await
        .expect("the account assistant reaches its assigned role");
        assert!(
            sent.contains(&format!("custom role `{role_name}`")),
            "{sent}"
        );

        // The role writes back to that account's assistant alone.
        let role_conv = targets::resolve(&Target::Role {
            role: role_name.to_string(),
            branch: None,
            workspace: format!("personal:{guest_name}"),
            account: guest_name.to_string(),
        })
        .await
        .unwrap();
        let assigned = crate::users::accounts_assigned_role(role_name)
            .await
            .unwrap();
        let role_tool = AgentsTool::granted(&[AgentsKind::SendBranch], &assigned);
        assert_eq!(
            role_tool.parameters_schema()["properties"]["addressee"]["enum"],
            json!(["assistant", "branch"])
        );
        let sent = run_as(
            &role_conv,
            role_tool.execute(
                &ws,
                json!({
                    "action": "send",
                    "addressee": "assistant",
                    "message": "the answer"
                }),
            ),
        )
        .await
        .expect("the assigned role reaches the account's assistant");
        assert!(
            sent.contains(&format!("assistant of `{guest_name}`")),
            "{sent}"
        );

        let err = run_as(
            &role_conv,
            role_tool.execute(
                &ws,
                json!({
                    "action": "send",
                    "addressee": "assistant",
                    "name": "some_other_account",
                    "message": "hi"
                }),
            ),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.contains("assigned"), "{err}");
    }
}
