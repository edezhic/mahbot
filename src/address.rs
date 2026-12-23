//! One addressing: which agent the product is talking to, spelled once.
//!
//! Every agent id the product produces is an [`AgentAddress`] rendered by [`AgentAddress::id`].
//! Agent ids are session primary keys, so the spellings here are frozen: a changed one orphans
//! every stored conversation.
//!
//! This is not a registry of live agents ([`crate::agent::registry`] is). [`AgentAddress::parse`]
//! is the inverse only where a stored id decides its parts exactly: a transient round's suffix is
//! ambiguous, and a direct id's user and workspace segments are both free-form, so those parse to
//! the kind alone and must never be rendered back.
//!
//! The invariant: the prefix families the SQL layers match (`LIKE 'prefix_%'` — the transient TTL
//! purge, the dead-session filter, the user-name escaper) are projections of this enum's kinds. The
//! branch families ([`AgentAddress::is_branch`]) are the one shape the layers spell out in SQL: a
//! worker branch (`worker_%`) and a custom role's NAMED branch (`role_%:%`) expire on their own
//! week-long clock, while the role's own conversation (`role_{name}`) is durable memory.

use std::borrow::Cow;

/// A direct chat's address: `{user}_{ws_name}_{role}`, channel-agnostic — one conversation per
/// (user + workspace + role). Role last, for consistent identification in logs and debugging, and
/// immune to underscores in the other segments.
///
/// The user's OWN personal workspace drops the duplicated user segment — `{user}_personal:{role}` —
/// keyed strictly on the `personal:` prefix AND the embedded user. A user whose name collides with
/// a reserved agent-id namespace is escaped ([`safe_user_segment`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum AgentAddress {
    Direct {
        user: String,
        role: String,
        workspace: String,
    },
    /// The owner's Assistant session — [`Self::Direct`] in the user's own personal workspace, its
    /// own kind because automation arming and notices address it without knowing either segment.
    Assistant { user: String },
    /// A workspace Manager: `manager_{ws_name}`, workspace-scoped and user-facing.
    Manager { workspace: String },
    /// Ticket-driven agent work: `ticket_{ticket_id}_{role}`, a roster slot folding its
    /// `_{index}_{suffix}` into the ticket key.
    Ticket { ticket: String, role: String },
    /// The Maintainer of a workspace: `maintainer_{ws_name}`, deterministic so an interrupted run
    /// resumes.
    Maintainer { workspace: String },
    /// A sub-agent analyze round: `analyze_{ws_name}_{suffix}_{role}`, an analyst slot folding its
    /// `_{index}`.
    Analyze {
        workspace: String,
        suffix: String,
        role: String,
    },
    /// A deep-research sub-agent: `research_{ws_name}_{suffix}_{label}`.
    Research {
        workspace: String,
        suffix: String,
        label: String,
    },
    /// An analyze round's verification analyst: `analyze_{ws_name}_verify_{suffix}_{index}`, its
    /// own family because `_verify` is part of the key.
    AnalyzeVerifier { workspace: String, suffix: String },
    /// A research run's verification analyst: `research_{ws_name}_verify_{suffix}_{index}`.
    ResearchVerifier { workspace: String, suffix: String },
    /// The research run's orchestrator: `research_{ws_name}_orchestrator` — two segments, not
    /// [`Self::Research`]'s three.
    ResearchOrchestrator { workspace: String },
    /// Workspace role discovery: `discovery_{ws_name}_{suffix}_{role}`, role last.
    Discovery {
        workspace: String,
        suffix: String,
        role: String,
    },
    /// A sanitation cleanup round: `cleanup_{job_id}`, shared by the research cleanup and the temp
    /// cleaner.
    Cleanup { job_id: String },
    /// A custom role's continuable branch: `role_{name}`, or `role_{name}:{identifier}`.
    CustomRole {
        name: String,
        identifier: Option<String>,
    },
    /// A custom role's ONE-OFF run: `rolerun_{name}:{suffix}` — fresh per launch, transient.
    CustomRoleRun { name: String, suffix: String },
    /// A worker branch: `worker_{branch}` — deterministic, so the next message resumes the session.
    WorkerBranch { branch: String },
}

/// The branch-role family an address names: a custom role (own conversation, one-off run or
/// named branch) or a worker branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BranchRole<'a> {
    CustomRole { name: &'a str },
    WorkerBranch { branch: &'a str },
}

/// Whether a stored agent id names a launch branch conversation — the one wrapper every
/// branch-address check shares.
pub(crate) fn is_launch_branch_id(agent_id: &str) -> bool {
    AgentAddress::parse(agent_id).is_some_and(|address| address.is_launch_branch())
}

impl AgentAddress {
    #[must_use]
    pub(crate) fn assistant(user: impl Into<String>) -> Self {
        Self::Assistant { user: user.into() }
    }

    #[must_use]
    pub(crate) fn manager(workspace: impl Into<String>) -> Self {
        Self::Manager {
            workspace: workspace.into(),
        }
    }

    #[must_use]
    pub(crate) fn direct(
        user: impl Into<String>,
        role: impl Into<String>,
        workspace: impl Into<String>,
    ) -> Self {
        Self::Direct {
            user: user.into(),
            role: role.into(),
            workspace: workspace.into(),
        }
    }

    #[must_use]
    pub(crate) fn ticket(ticket: impl Into<String>, role: impl Into<String>) -> Self {
        Self::Ticket {
            ticket: ticket.into(),
            role: role.into(),
        }
    }

    #[must_use]
    pub(crate) fn maintainer(workspace: impl Into<String>) -> Self {
        Self::Maintainer {
            workspace: workspace.into(),
        }
    }

    #[must_use]
    pub(crate) fn cleanup(job_id: impl Into<String>) -> Self {
        Self::Cleanup {
            job_id: job_id.into(),
        }
    }

    /// A sub-agent analyze round. The suffix is generated here: a transient address is fresh per
    /// run.
    #[must_use]
    #[cfg(test)]
    pub(crate) fn analyze(workspace: &str, role: &str) -> Self {
        Self::Analyze {
            workspace: workspace.to_string(),
            suffix: crate::generate_suffix(),
            role: role.to_string(),
        }
    }

    /// A parallel analyze round's analyst slot, the slot index folded into the round's own suffix.
    #[must_use]
    pub(crate) fn analyze_slot(workspace: &str, suffix: &str, index: usize, role: &str) -> Self {
        Self::Analyze {
            workspace: workspace.to_string(),
            suffix: format!("{suffix}_{index}"),
            role: role.to_string(),
        }
    }

    #[must_use]
    pub(crate) fn research(workspace: &str, label: &str) -> Self {
        Self::Research {
            workspace: workspace.to_string(),
            suffix: crate::generate_suffix(),
            label: label.to_string(),
        }
    }

    /// An analyze round's verification analyst, the slot index folded into the round's own suffix.
    #[must_use]
    pub(crate) fn analyze_verifier(workspace: &str, suffix: &str, index: usize) -> Self {
        Self::AnalyzeVerifier {
            workspace: workspace.to_string(),
            suffix: format!("{suffix}_{index}"),
        }
    }

    #[must_use]
    pub(crate) fn research_verifier(workspace: &str, suffix: &str, index: usize) -> Self {
        Self::ResearchVerifier {
            workspace: workspace.to_string(),
            suffix: format!("{suffix}_{index}"),
        }
    }

    /// The research run's orchestrator: unsuffixed, because it speaks for the run.
    #[must_use]
    pub(crate) fn research_orchestrator(workspace: &str) -> Self {
        Self::ResearchOrchestrator {
            workspace: workspace.to_string(),
        }
    }

    #[must_use]
    pub(crate) fn discovery(workspace: &str, role: &str) -> Self {
        Self::Discovery {
            workspace: workspace.to_string(),
            suffix: crate::generate_suffix(),
            role: role.to_string(),
        }
    }

    #[must_use]
    pub(crate) fn custom_role_run(name: &str) -> Self {
        Self::CustomRoleRun {
            name: name.to_string(),
            suffix: crate::generate_suffix(),
        }
    }

    /// A custom role's continuable branch: `role_{name}`, or `role_{name}:{identifier}` for a named
    /// one.
    #[must_use]
    pub(crate) fn custom_role(name: &str, identifier: Option<&str>) -> Self {
        Self::CustomRole {
            name: name.to_string(),
            identifier: identifier.map(str::to_string),
        }
    }

    #[must_use]
    pub(crate) fn worker_branch(branch: impl Into<String>) -> Self {
        Self::WorkerBranch {
            branch: branch.into(),
        }
    }

    /// The agent a routed message reaches: the Manager for the manager role, a direct chat
    /// otherwise.
    #[must_use]
    pub(crate) fn routed(user_name: &str, role: &str, workspace_name: &str) -> Self {
        if role == crate::Role::Manager.as_str() {
            Self::manager(workspace_name)
        } else {
            Self::direct(user_name, role, workspace_name)
        }
    }

    /// THE one place an agent id is spelled — the frozen spellings have one home.
    #[must_use]
    pub(crate) fn id(&self) -> String {
        match self {
            Self::Direct {
                user,
                role,
                workspace,
            } => {
                // The routed user identity is never empty, and no bare "_ws_role" key may be
                // produced.
                let user = crate::session::normalize_user_name(user, "AgentAddress::Direct");
                // The leading segment stays escaped, comparing the embedded user raw so reserved
                // names like `manager` yield `user_manager_personal:{role}`.
                if crate::users::personal_user_name(workspace) == Some(user) {
                    return format!("{}_personal:{role}", safe_user_segment(user));
                }
                format!("{}_{}_{}", safe_user_segment(user), workspace, role)
            }
            Self::Assistant { user } => format!(
                "{}_personal:{}",
                safe_user_segment(crate::session::normalize_user_name(
                    user,
                    "AgentAddress::Assistant",
                )),
                crate::Role::Assistant.as_str()
            ),
            Self::Manager { workspace } => format!("manager_{workspace}"),
            Self::Ticket { ticket, role } => format!("ticket_{ticket}_{role}"),
            Self::Maintainer { workspace } => format!("maintainer_{workspace}"),
            Self::Analyze {
                workspace,
                suffix,
                role,
            } => format!("analyze_{workspace}_{suffix}_{role}"),
            Self::Research {
                workspace,
                suffix,
                label,
            } => format!("research_{workspace}_{suffix}_{label}"),
            Self::AnalyzeVerifier { workspace, suffix } => {
                format!("analyze_{workspace}_verify_{suffix}")
            }
            Self::ResearchVerifier { workspace, suffix } => {
                format!("research_{workspace}_verify_{suffix}")
            }
            Self::ResearchOrchestrator { workspace } => {
                format!("research_{workspace}_orchestrator")
            }
            Self::Discovery {
                workspace,
                suffix,
                role,
            } => format!("discovery_{workspace}_{suffix}_{role}"),
            Self::Cleanup { job_id } => format!("cleanup_{job_id}"),
            Self::CustomRole { name, identifier } => match identifier {
                Some(identifier) => format!("{CUSTOM_ROLE_AGENT_ID_PREFIX}{name}:{identifier}"),
                None => format!("{CUSTOM_ROLE_AGENT_ID_PREFIX}{name}"),
            },
            Self::CustomRoleRun { name, suffix } => {
                format!("{CUSTOM_ROLE_RUN_AGENT_ID_PREFIX}{name}:{suffix}")
            }
            Self::WorkerBranch { branch } => format!("{WORKER_BRANCH_AGENT_ID_PREFIX}{branch}"),
        }
    }

    /// The kind a stored id names, where the id decides it. Exact for the prefixed families; the
    /// round families and the direct form are a best-effort split, so their parts must never be
    /// rendered back. A suffixed round family is told from its verifier form by a shape test
    /// ([`verifier_split`]).
    #[must_use]
    pub(crate) fn parse(id: &str) -> Option<Self> {
        if let Some(workspace) = id.strip_prefix("manager_") {
            return Some(Self::Manager {
                workspace: workspace.to_string(),
            });
        }
        if let Some(workspace) = id.strip_prefix("maintainer_") {
            return Some(Self::Maintainer {
                workspace: workspace.to_string(),
            });
        }
        if let Some(branch) = id.strip_prefix(WORKER_BRANCH_AGENT_ID_PREFIX) {
            return Some(Self::WorkerBranch {
                branch: branch.to_string(),
            });
        }
        if let Some(rest) = id.strip_prefix(CUSTOM_ROLE_RUN_AGENT_ID_PREFIX) {
            let (name, suffix) = rest.split_once(':').unwrap_or((rest, ""));
            return Some(Self::CustomRoleRun {
                name: name.to_string(),
                suffix: suffix.to_string(),
            });
        }
        if let Some(rest) = id.strip_prefix(CUSTOM_ROLE_AGENT_ID_PREFIX) {
            let (name, identifier) = match rest.split_once(':') {
                Some((name, identifier)) => (name, Some(identifier.to_string())),
                None => (rest, None),
            };
            return Some(Self::CustomRole {
                name: name.to_string(),
                identifier,
            });
        }
        if let Some(rest) = id.strip_prefix("ticket_") {
            let (ticket, role) = rest.rsplit_once('_').unwrap_or((rest, ""));
            return Some(Self::Ticket {
                ticket: ticket.to_string(),
                role: role.to_string(),
            });
        }
        if let Some(job_id) = id.strip_prefix("cleanup_") {
            return Some(Self::Cleanup {
                job_id: job_id.to_string(),
            });
        }
        // The suffixed round families, then the two segment forms. A verifier's `_verify` marker is
        // read from the right.
        if let Some(rest) = id.strip_prefix("analyze_") {
            if let Some((workspace, suffix)) = verifier_split(rest) {
                return Some(Self::AnalyzeVerifier {
                    workspace: workspace.to_string(),
                    suffix: suffix.to_string(),
                });
            }
            let (workspace, suffix, role) = split_round(rest);
            return Some(Self::Analyze {
                workspace,
                suffix,
                role,
            });
        }
        if let Some(rest) = id.strip_prefix("research_") {
            if let Some((workspace, suffix)) = verifier_split(rest) {
                return Some(Self::ResearchVerifier {
                    workspace: workspace.to_string(),
                    suffix: suffix.to_string(),
                });
            }
            let (workspace, suffix, label) = split_round(rest);
            return Some(Self::Research {
                workspace,
                suffix,
                label,
            });
        }
        if let Some(rest) = id.strip_prefix("discovery_") {
            let (workspace, suffix, role) = split_round(rest);
            return Some(Self::Discovery {
                workspace,
                suffix,
                role,
            });
        }
        if let Some((user, role)) = id.rsplit_once("_personal:") {
            return Some(parse_personal(user, role));
        }
        let (rest, role) = id.rsplit_once('_')?;
        let (user, workspace) = rest.split_once('_')?;
        Some(Self::Direct {
            user: user.to_string(),
            role: role.to_string(),
            workspace: workspace.to_string(),
        })
    }

    /// Whether this address is transient — background-only and TTL-purged
    /// ([`crate::session::cleanup_old_transient_sessions`]). Answered from the variant, not by
    /// prefix-matching the id: [`TRANSIENT_AGENT_ID_PREFIXES`] is its SQL projection, pinned by a
    /// test.
    #[must_use]
    pub(crate) fn is_transient(&self) -> bool {
        matches!(
            self,
            Self::Ticket { .. }
                | Self::Maintainer { .. }
                | Self::Analyze { .. }
                | Self::AnalyzeVerifier { .. }
                | Self::Research { .. }
                | Self::ResearchVerifier { .. }
                | Self::ResearchOrchestrator { .. }
                | Self::Discovery { .. }
                | Self::Cleanup { .. }
                | Self::CustomRoleRun { .. }
        )
    }

    /// The branch-role family this address names, from the one variant match every role/branch
    /// predicate reads.
    #[must_use]
    fn branch_role(&self) -> Option<BranchRole<'_>> {
        match self {
            Self::CustomRole { name, .. } | Self::CustomRoleRun { name, .. } => {
                Some(BranchRole::CustomRole { name })
            }
            Self::WorkerBranch { branch } => Some(BranchRole::WorkerBranch { branch }),
            _ => None,
        }
    }

    #[must_use]
    pub(crate) fn is_custom_role(&self) -> bool {
        matches!(self.branch_role(), Some(BranchRole::CustomRole { .. }))
    }

    #[must_use]
    pub(crate) fn custom_role_name(&self) -> Option<&str> {
        match self.branch_role() {
            Some(BranchRole::CustomRole { name }) => Some(name),
            _ => None,
        }
    }

    /// A worker branch's name, for the callers that ask whether the address is a worker branch at
    /// all ([`Self::branch_identifier`] answers for every family that is a branch).
    #[must_use]
    pub(crate) fn branch_name(&self) -> Option<&str> {
        match self.branch_role() {
            Some(BranchRole::WorkerBranch { branch }) => Some(branch),
            _ => None,
        }
    }

    /// The name of the named branch this address IS, whichever family spells it: a worker branch's
    /// name, or a custom role's branch identifier. A custom role's own conversation
    /// (`role_{name}`, no identifier) is its durable memory, not a branch, so it answers `None`.
    #[must_use]
    pub(crate) fn branch_identifier(&self) -> Option<&str> {
        match self {
            Self::WorkerBranch { branch } => Some(branch),
            Self::CustomRole {
                identifier: Some(identifier),
                ..
            } => Some(identifier),
            _ => None,
        }
    }

    /// The account an agent id belongs to, where the id decides it: a direct chat's or Assistant's
    /// user, or the personal workspace a round runs in. `None` for the families that name no user.
    #[must_use]
    pub(crate) fn user_name(&self) -> Option<&str> {
        match self {
            Self::Direct { user, .. } | Self::Assistant { user } => Some(user),
            Self::Analyze { workspace, .. }
            | Self::Research { workspace, .. }
            | Self::AnalyzeVerifier { workspace, .. }
            | Self::ResearchVerifier { workspace, .. }
            | Self::Discovery { workspace, .. } => crate::users::personal_user_name(workspace),
            Self::Manager { .. }
            | Self::Ticket { .. }
            | Self::Maintainer { .. }
            | Self::ResearchOrchestrator { .. }
            | Self::Cleanup { .. }
            | Self::CustomRole { .. }
            | Self::CustomRoleRun { .. }
            | Self::WorkerBranch { .. } => None,
        }
    }

    /// Whether this address names a branch — the two families the week sweep
    /// ([`crate::session::cleanup_stale_branches`]) expires and the display surfaces name.
    #[must_use]
    pub(crate) fn is_branch(&self) -> bool {
        self.branch_identifier().is_some()
    }

    /// Whether this address is a launch branch conversation: a custom role's own conversation,
    /// one-off run or named branch, or a worker branch. One predicate for every launch-pointer
    /// and role-branch check.
    #[must_use]
    pub(crate) fn is_launch_branch(&self) -> bool {
        self.branch_role().is_some()
    }

    /// The shipped base role a ticket stage runs: the role token before the optional `~` custom
    /// role suffix. `None` for a non-ticket address or an unrecognised role token.
    #[must_use]
    pub(crate) fn ticket_staffed_role(&self) -> Option<crate::Role> {
        let Self::Ticket { role, .. } = self else {
            return None;
        };
        let base = role.split_once('~').map_or(role.as_str(), |(base, _)| base);
        base.parse().ok()
    }

    /// The ticket key of an engineer or sanitation stage session (`~custom` role suffix included),
    /// with the base ticket id when the key also has a round-slot shape.
    #[must_use]
    pub(crate) fn stage_session_key(&self) -> Option<StageSessionKey<'_>> {
        let Self::Ticket { ticket, .. } = self else {
            return None;
        };
        let is_stage = matches!(
            self.ticket_staffed_role(),
            Some(crate::Role::Engineer | crate::Role::Sanitation)
        );
        (!ticket.is_empty() && is_stage).then(|| StageSessionKey {
            ticket,
            round_slot_base: round_slot_base(ticket),
        })
    }

    /// Whether the dead-session poller never resumes this address: background work a round or a
    /// stage re-drives, with no user-visible turn to resume. A workspace Manager and a one-off
    /// custom-role run ARE recoverable, though the former is non-user-facing and the latter
    /// transient.
    #[must_use]
    pub(crate) fn is_unrecoverable(&self) -> bool {
        self.is_transient() && !matches!(self, Self::CustomRoleRun { .. })
    }
}

/// The ticket key of an engineer or sanitation stage-session address: a stage session's key is
/// the ticket id itself, while a round slot folds `_{idx}_{suffix}` into the same key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StageSessionKey<'a> {
    pub ticket: &'a str,
    pub round_slot_base: Option<&'a str>,
}

/// `{ticket_id}` of a round-slot ticket key `{ticket_id}_{idx}_{suffix}`: the suffix is the
/// generated 6-char tail and `idx` its decimal slot index.
fn round_slot_base(ticket: &str) -> Option<&str> {
    let (head, suffix) = ticket.split_at_checked(ticket.len().checked_sub(6)?)?;
    if !crate::is_generated_suffix(suffix) {
        return None;
    }
    let head = head.strip_suffix('_')?;
    let (base, idx) = head.rsplit_once('_')?;
    (!idx.is_empty() && idx.bytes().all(|b| b.is_ascii_digit())).then_some(base)
}

/// Encode a ticket stage's role token: the shipped role token or that token followed by `~` and
/// the custom role name (`_` written as `.`, because the address splitter treats `_` as a
/// separator).
pub(crate) fn stage_role_token(role: crate::Role, custom_role: Option<&str>) -> String {
    match custom_role {
        Some(name) => format!("{}~{}", role.as_str(), name.replace('_', ".")),
        None => role.as_str().to_string(),
    }
}

/// The address a `{user}_personal:{role}` id spells: the Assistant for its own role, the user's
/// direct chat otherwise.
fn parse_personal(user: &str, role: &str) -> AgentAddress {
    let user = raw_user_segment(user);
    if role == crate::Role::Assistant.as_str() {
        AgentAddress::Assistant {
            user: user.to_string(),
        }
    } else {
        AgentAddress::Direct {
            user: user.to_string(),
            role: role.to_string(),
            workspace: crate::users::personal_workspace_name(user),
        }
    }
}

/// Split `{workspace}_verify_{suffix}_{index}` of a verifier id, read from the right: the shape,
/// not an inverse. A round id ends in its role instead, so the shape tells the two apart.
/// Deliberately not exact: a generated suffix containing `_` reads as a round, and a label ending
/// in digits behind a suffix-shaped token reads as a verifier. `None` for an id that is not the
/// verifier form.
fn verifier_split(rest: &str) -> Option<(&str, &str)> {
    let (workspace, suffix) = rest.rsplit_once("_verify_")?;
    let (generated, index) = suffix.rsplit_once('_')?;
    let numeric = !index.is_empty() && index.bytes().all(|b| b.is_ascii_digit());
    (numeric && crate::is_generated_suffix(generated)).then_some((workspace, suffix))
}

/// Split `{workspace}_{suffix}_{label}` of a suffixed round family — best effort.
fn split_round(rest: &str) -> (String, String, String) {
    let (head, label) = rest.rsplit_once('_').unwrap_or((rest, ""));
    let (workspace, suffix) = head.rsplit_once('_').unwrap_or((head, ""));
    (workspace.to_string(), suffix.to_string(), label.to_string())
}

/// Agent-id prefixes for transient (background-only, non-user-facing) sessions.
///
/// User-facing agents persist and are deliberately excluded: direct chat, `manager_{ws_name}`, a
/// custom role's branch and a worker branch. A new user-facing kind must be excluded here too.
pub(crate) const TRANSIENT_AGENT_ID_PREFIXES: &[&str] = &[
    "ticket_",
    "analyze_",
    "research_",
    "cleanup_",
    "maintainer_",
    "discovery_",
    "rolerun_",
];

/// Agent-id prefix of a custom role's continuable branch — `role_{name}` or
/// `role_{name}:{identifier}`. The `:` keeps the two forms injective, since names and identifiers
/// may both contain `_`.
///
/// NOT in [`TRANSIENT_AGENT_ID_PREFIXES`] (never TTL-purged, eligible for dead-session recovery),
/// and in [`reserved_agent_id_prefixes`] — so a user literally named `role` becomes `user_role`.
pub(crate) const CUSTOM_ROLE_AGENT_ID_PREFIX: &str = "role_";

/// Agent-id prefix of a custom role's ONE-OFF run — `rolerun_{name}:{suffix}`, the same `:`
/// injectivity rule: the [`crate::generate_suffix`] NanoID may itself contain `_`. Transient, so it
/// expires with the ordinary session lifetime.
pub(crate) const CUSTOM_ROLE_RUN_AGENT_ID_PREFIX: &str = "rolerun_";

/// Agent-id prefix of a worker branch — `worker_{branch}`: NOT in [`TRANSIENT_AGENT_ID_PREFIXES`],
/// IS recovered by the dead-session poller, and IS in [`reserved_agent_id_prefixes`] so that no
/// direct user id can shadow it.
pub(crate) const WORKER_BRANCH_AGENT_ID_PREFIX: &str = "worker_";

/// Agent-id prefixes of the sessions the dead-session poller never resumes: background work a
/// round or stage re-drives, with no user-visible turn to resume. It is the transient set minus a
/// one-off custom-role run (`rolerun_`), which IS resumed, and holds no `manager_` (a Manager turn
/// is resumed too).
pub(crate) fn unrecoverable_agent_id_prefixes() -> impl Iterator<Item = &'static str> {
    TRANSIENT_AGENT_ID_PREFIXES
        .iter()
        .copied()
        .filter(|prefix| *prefix != CUSTOM_ROLE_RUN_AGENT_ID_PREFIX)
}

/// The prefixes of every non-user-facing agent id: `manager_` plus every
/// [`TRANSIENT_AGENT_ID_PREFIXES`] entry.
///
/// The TTL purge covers only the transient entries (`manager_` deliberately excluded there); the
/// user-name escaper and custom-role name reservation cover this whole union. Both match via SQL
/// `LIKE 'prefix_%'`, which Turso applies case-insensitively with `_` as any one char — so every
/// prefix here must be at least as long as the shortest id it must not swallow.
pub(crate) fn non_user_facing_agent_id_prefixes() -> impl Iterator<Item = &'static str> {
    std::iter::once("manager_").chain(TRANSIENT_AGENT_ID_PREFIXES.iter().copied())
}

/// Every prefix a direct user id must not shadow: the non-user-facing set plus the custom-role
/// branch and worker-branch prefixes, which a user-visible session still owns.
pub(crate) fn reserved_agent_id_prefixes() -> impl Iterator<Item = &'static str> {
    non_user_facing_agent_id_prefixes()
        .chain([CUSTOM_ROLE_AGENT_ID_PREFIX, WORKER_BRANCH_AGENT_ID_PREFIX])
}

/// Does a user name collide with a reserved agent-ID prefix as the leading segment of a direct id?
/// Such a name would otherwise be purged by the SQL exclusion `LIKE 'prefix_%'`, so `ticket`,
/// `ticketx` and `TicketBob` all collide. Names starting with `user_` collide too, to keep the
/// escape injective.
#[must_use]
fn user_segment_collides(user_name: &str) -> bool {
    let touches_reserved = reserved_agent_id_prefixes()
        .any(|prefix| starts_with_ignore_ascii_case(user_name, prefix.trim_end_matches('_')));
    touches_reserved || starts_with_ignore_ascii_case(user_name, "user_")
}

/// Escape a user name for the leading segment of a direct agent ID by prefixing colliding names
/// with `user_`, so their session is never mistaken for a transient one. A name already starting
/// with `user_` is ALSO escaped, so the escape stays injective.
#[must_use]
fn safe_user_segment(user_name: &str) -> Cow<'_, str> {
    if user_segment_collides(user_name) {
        Cow::Owned(format!("user_{user_name}"))
    } else {
        Cow::Borrowed(user_name)
    }
}

/// The raw user name a `personal:` segment spells — [`safe_user_segment`]'s inverse, since only a
/// `_personal:` id carries the name whole.
#[must_use]
fn raw_user_segment(segment: &str) -> &str {
    segment.strip_prefix("user_").unwrap_or(segment)
}

/// ASCII-case-insensitive prefix test — how Turso's `LIKE 'prefix%'` compares, so the Rust-side
/// mirrors of those predicates agree with the SQL.
#[must_use]
pub(crate) fn starts_with_ignore_ascii_case(s: &str, prefix: &str) -> bool {
    s.get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every transient kind's id starts with a [`TRANSIENT_AGENT_ID_PREFIXES`] prefix (or the TTL
    /// purge never removes it), and no user-facing kind's id does (or the purge deletes user
    /// history).
    #[test]
    fn the_transient_kinds_are_exactly_the_prefixes_the_purge_matches() {
        let transient = [
            AgentAddress::Ticket {
                ticket: "abc123".to_string(),
                role: "analyst".to_string(),
            },
            AgentAddress::analyze("ws", "worker"),
            AgentAddress::analyze_slot("ws", "nano", 1, "analyst"),
            AgentAddress::analyze_verifier("ws", "nano", 2),
            AgentAddress::research("ws", "decomposer"),
            AgentAddress::research_verifier("ws", "nano", 0),
            AgentAddress::research_orchestrator("ws"),
            AgentAddress::Cleanup {
                job_id: "run_abc123".to_string(),
            },
            AgentAddress::Maintainer {
                workspace: "ws".to_string(),
            },
            AgentAddress::discovery("ws", "analyst"),
            AgentAddress::custom_role_run("ws"),
        ];
        for address in &transient {
            let id = address.id();
            assert!(
                address.is_transient(),
                "{id} is transient but is_transient says otherwise"
            );
            let prefix = TRANSIENT_AGENT_ID_PREFIXES
                .iter()
                .find(|prefix| id.starts_with(*prefix))
                .unwrap_or_else(|| {
                    panic!(
                        "{id} starts with no registered transient prefix — its sessions would \
                         never be cleaned up.\nFix: add its prefix to TRANSIENT_AGENT_ID_PREFIXES."
                    )
                });
            assert!(
                prefix.trim_end_matches('_').len() > 1,
                "{prefix} is too short to be a namespace"
            );
        }

        let user_facing = [
            AgentAddress::Direct {
                user: "alice".to_string(),
                role: "analyst".to_string(),
                workspace: "test-ws".to_string(),
            },
            AgentAddress::assistant("admin"),
            AgentAddress::manager("test-ws"),
            AgentAddress::custom_role("briefer", None),
            AgentAddress::custom_role("briefer", Some("hourly")),
            AgentAddress::WorkerBranch {
                branch: "drafting".to_string(),
            },
        ];
        for address in &user_facing {
            let id = address.id();
            assert!(
                !address.is_transient(),
                "{id} is user-facing but is_transient says otherwise"
            );
            for prefix in TRANSIENT_AGENT_ID_PREFIXES {
                assert!(
                    !id.starts_with(prefix),
                    "USER-FACING COLLISION: prefix='{prefix}' matches id='{id}'"
                );
            }
        }
    }

    /// Every kind the dead-session poller never resumes is in
    /// [`unrecoverable_agent_id_prefixes`], and the recoverable kinds (including a Manager and a
    /// one-off custom-role run) are not.
    #[test]
    fn the_unrecoverable_kinds_are_exactly_the_poller_exclusions() {
        let unrecoverable_prefixes: Vec<&str> = unrecoverable_agent_id_prefixes().collect();
        let unrecoverable = [
            AgentAddress::Ticket {
                ticket: "abc123".to_string(),
                role: "analyst".to_string(),
            },
            AgentAddress::analyze("ws", "worker"),
            AgentAddress::analyze_slot("ws", "nano", 1, "analyst"),
            AgentAddress::analyze_verifier("ws", "nano", 2),
            AgentAddress::research("ws", "decomposer"),
            AgentAddress::research_verifier("ws", "nano", 0),
            AgentAddress::research_orchestrator("ws"),
            AgentAddress::Cleanup {
                job_id: "run_abc123".to_string(),
            },
            AgentAddress::Maintainer {
                workspace: "ws".to_string(),
            },
            AgentAddress::discovery("ws", "analyst"),
        ];
        for address in &unrecoverable {
            let id = address.id();
            assert!(address.is_unrecoverable(), "{id}");
            assert!(
                unrecoverable_prefixes
                    .iter()
                    .any(|prefix| id.starts_with(*prefix)),
                "{id} starts with no unrecoverable prefix"
            );
        }
        let recoverable = [
            AgentAddress::assistant("admin"),
            AgentAddress::manager("test-ws"),
            AgentAddress::custom_role("briefer", None),
            AgentAddress::custom_role_run("briefer"),
            AgentAddress::WorkerBranch {
                branch: "drafting".to_string(),
            },
        ];
        for address in &recoverable {
            let id = address.id();
            assert!(!address.is_unrecoverable(), "{id} is recoverable");
            for prefix in &unrecoverable_prefixes {
                assert!(
                    !id.starts_with(prefix),
                    "RECOVERABLE COLLISION: prefix='{prefix}' matches id='{id}'"
                );
            }
        }
    }

    #[test]
    fn a_user_name_never_shadows_a_reserved_namespace() {
        let reserved_prefixes: Vec<&str> = reserved_agent_id_prefixes().collect();
        for prefix in &reserved_prefixes {
            let bare_word = prefix.trim_end_matches('_');
            // Capitalized variant covers the ASCII case-insensitivity of Turso's `LIKE` (`Ticket`,
            // `Manager`).
            let capitalized = {
                let mut chars = bare_word.chars();
                match chars.next() {
                    Some(first) => first.to_ascii_uppercase().to_string() + chars.as_str(),
                    None => bare_word.to_string(),
                }
            };
            let user_names = [
                bare_word.to_string(),
                format!("{bare_word}_bob"),
                format!("{bare_word}x"),
                capitalized.clone(),
                format!("{capitalized}Bob"),
            ];
            for user_name in &user_names {
                let id = direct(user_name, "analyst", "test-ws");
                assert!(
                    !starts_with_ignore_ascii_case(&id, bare_word),
                    "DIRECT AGENT ID COLLISION: bare-word='{bare_word}' (case-insensitive) \
                     matches id='{id}' (user='{user_name}').\nFix: safe_user_segment must escape \
                     any user name starting (case-insensitively) with '{bare_word}'.",
                );
            }

            // The escape is injective: a real user already beginning with `user_` is escaped AGAIN.
            let user_word = format!("user_{bare_word}");
            let escaped = direct(&user_word, "analyst", "test-ws");
            assert!(
                escaped.starts_with("user_user_"),
                "real user '{user_word}' should be double-escaped to start with 'user_user_', \
                 got '{escaped}'",
            );
            assert_ne!(
                escaped,
                direct(bare_word, "analyst", "test-ws"),
                "escape of '{bare_word}' collides with escape of '{user_word}'",
            );
        }

        assert_eq!(
            direct("alice", "analyst", "test-ws"),
            "alice_test-ws_analyst"
        );
    }

    fn direct(user: &str, role: &str, workspace: &str) -> String {
        AgentAddress::Direct {
            user: user.to_string(),
            role: role.to_string(),
            workspace: workspace.to_string(),
        }
        .id()
    }

    /// A direct id's user segment and workspace are both free-form, so the boundary between them is
    /// the id's first separator. The kind is exact; the parts are not.
    #[test]
    fn a_direct_id_whose_user_name_contains_a_separator_splits_at_its_first_one() {
        let id = AgentAddress::direct("user_bob", "engineer", "myws").id();
        assert_eq!(id, "user_user_bob_myws_engineer");
        // The split is the id's first separator, so the user comes back short and the workspace
        // long.
        assert_eq!(
            AgentAddress::parse(&id),
            Some(AgentAddress::Direct {
                user: "user".to_string(),
                role: "engineer".to_string(),
                workspace: "user_bob_myws".to_string(),
            }),
        );
    }

    /// A verification analyst's id parses back to the address that produced it under both round
    /// families: the `_verify` marker is read from the right, so a workspace whose own name
    /// contains `_verify_` round-trips too.
    #[test]
    fn a_verification_analyst_parses_back_to_the_address_that_produced_it() {
        for address in [
            AgentAddress::analyze_verifier("ws", "abCD12", 2),
            AgentAddress::research_verifier("ws", "abCD12", 0),
            AgentAddress::analyze_verifier("my_verify_api", "abCD12", 2),
            AgentAddress::research_verifier("my_verify_api", "abCD12", 0),
            AgentAddress::Analyze {
                workspace: "my_verify_api".to_string(),
                suffix: "abCD12".to_string(),
                role: "analyst".to_string(),
            },
        ] {
            let id = address.id();
            assert!(address.is_transient(), "{id} is not a conversation");
            assert_eq!(
                AgentAddress::parse(&id),
                Some(address),
                "round trip of {id}"
            );
        }
        // A research run's label is free-form, so its id is answered by kind alone.
        let research = AgentAddress::Research {
            workspace: "my_verify_api".to_string(),
            suffix: "abCD12".to_string(),
            label: "r1_0".to_string(),
        }
        .id();
        assert!(
            matches!(
                AgentAddress::parse(&research),
                Some(AgentAddress::Research { .. })
            ),
            "the kind of {research} is not a guess",
        );
        assert_eq!(
            AgentAddress::analyze_verifier("ws", "abCD12", 2).id(),
            "analyze_ws_verify_abCD12_2",
        );
        assert_eq!(
            AgentAddress::research_verifier("ws", "abCD12", 0).id(),
            "research_ws_verify_abCD12_0",
        );
        // A verifier-shaped tail with no generated suffix behind it is a round, not a verifier.
        assert!(matches!(
            AgentAddress::parse("research_ws_verify_nano_0"),
            Some(AgentAddress::Research { .. })
        ));
    }

    /// Only the engineer and sanitation stage addresses are stage sessions; a round slot folds
    /// `_{idx}_{suffix}` into the ticket key and exposes its base separately.
    #[test]
    fn a_stage_session_key_covers_engineer_and_sanitation_and_exposes_a_round_slots_base() {
        let stage = AgentAddress::ticket("my_ws-0", "engineer");
        assert_eq!(
            stage.stage_session_key(),
            Some(StageSessionKey {
                ticket: "my_ws-0",
                round_slot_base: None,
            })
        );
        let custom = AgentAddress::ticket("my_ws-0", "sanitation~cleaner");
        assert_eq!(
            custom.stage_session_key(),
            Some(StageSessionKey {
                ticket: "my_ws-0",
                round_slot_base: None,
            })
        );
        assert_eq!(
            AgentAddress::ticket("my_ws-0", "reviewer").stage_session_key(),
            None
        );
        // A generated suffix may itself contain `_`, so the tail is taken by its fixed length.
        for suffix in ["abCD12", "ab_CD1"] {
            let key = format!("my_ws-0_0_{suffix}");
            let round = AgentAddress::ticket(key.clone(), "engineer");
            assert_eq!(
                round.stage_session_key(),
                Some(StageSessionKey {
                    ticket: key.as_str(),
                    round_slot_base: Some("my_ws-0"),
                }),
                "round slot {suffix}"
            );
        }
    }
}
