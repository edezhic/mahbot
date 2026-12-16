//! Launching and stopping a continuable branch: a custom role's, or a worker branch's.
//!
//! Every launch's facts live in one durable record ([`crate::launch_record`]), pointed at by its
//! pure outbox envelope, job row and branch session; the envelope is persisted BEFORE the launch is
//! routed, so it survives a restart, and stopped through one path. The `dispatch` chain's
//! record types live here, beside the launch that carries them, so the persistence and session
//! layers can read a chain without depending on a tool module; the chain's behaviour is
//! [`crate::tools::chain`]. The workspace pause is checked here because every launch applies it.

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::Asker;
use crate::tools::send::Addressee;
use tracing::warn;

/// The longest chain: the outer call plus nine nested `for`.
pub(crate) const MAX_STEPS: usize = 10;

/// One step of a chain: the call's own shape minus `message`. A field this build does not know
/// makes the whole record unreadable rather than silently dropped: a step that carried a schema
/// must never come back as an ordinary delegation returning prose.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Step {
    pub addressee: Addressee,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub place: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The JSON schema this step's answer must come back as, when the call asked for one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extract: Option<crate::extract::Extract>,
}

impl Step {
    #[must_use]
    #[cfg(test)]
    pub(crate) fn worker() -> Self {
        Self {
            addressee: Addressee::Worker,
            place: None,
            branch: None,
            name: None,
            extract: None,
        }
    }

    /// The role this step runs as, which is the model its answer's transformation runs on. Every
    /// address names its own role, the three a chain refuses included, so a value this build cannot
    /// run as a step still names the role its transformation would use.
    #[must_use]
    pub(crate) fn role(&self) -> crate::Role {
        match self.addressee {
            Addressee::Worker | Addressee::WorkerBranch => crate::Role::Worker,
            Addressee::Role => crate::Role::Custom,
            Addressee::Manager => crate::Role::Manager,
            Addressee::Guest | Addressee::Assistant => crate::Role::Assistant,
        }
    }

    #[must_use]
    pub(crate) fn label(&self) -> String {
        match self.addressee {
            Addressee::Worker => crate::Role::Worker.display_label().to_string(),
            Addressee::WorkerBranch => {
                display_label(crate::Role::Worker, "", self.branch.as_deref())
            }
            Addressee::Role => display_label(
                crate::Role::Custom,
                self.name.as_deref().unwrap_or_default(),
                self.branch.as_deref(),
            ),
            // Parsing refuses every other address, so this arm only serves the type.
            other => other.as_str().to_string(),
        }
    }
}

/// A chain in flight: the step running now, the steps after it, and where it answers. It rides on
/// the running step's record (see [`crate::tools::chain`]), never on a store of its own.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Chain {
    pub id: String,
    /// The task exactly as first sent; every step receives it unchanged.
    pub task: String,
    pub user: String,
    pub channel: String,
    /// The workspace a step that names no `place` runs in, and the chain's own group; it never
    /// moves.
    pub workspace: String,
    /// The folder a step that names none works in: the one the nearest earlier step that named one
    /// moved the chain to — a managed workspace's name, a `personal:<user>` key, or a canonical
    /// path. `None` until a step names a folder.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inherited: Option<String>,
    pub current: Step,
    pub step: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub next: Vec<Step>,
    /// The caller asked that only the FINAL answer be delivered nowhere. Part of the chain's
    /// identity ([`crate::tools::chain::id_of`]), so a suppressed chain never re-arms a delivering
    /// one.
    pub suppressed: bool,
}

impl Chain {
    #[must_use]
    pub(crate) fn total(&self) -> usize {
        self.step + self.next.len()
    }
}

/// The durable record id of one step: deterministic, so a replayed hand-off finds it instead of
/// starting it twice.
#[must_use]
pub(crate) fn record_id(chain_id: &str, step: usize) -> String {
    format!("chain_{chain_id}_{step}")
}

#[must_use]
pub(crate) fn record_parts(record: &str) -> Option<(&str, usize)> {
    let rest = record.strip_prefix("chain_")?;
    let (chain_id, step) = rest.rsplit_once('_')?;
    Some((chain_id, step.parse().ok()?))
}

fn launch_job(
    content: String,
    workspace_name: String,
    role: crate::Role,
) -> crate::agent::message_router::AgentJob {
    crate::agent::message_router::AgentJob::new(
        content,
        workspace_name,
        crate::users::ADMIN_USER_NAME.to_string(),
        "gui",
        crate::agent::message_router::MessageKind::UserMessage,
        role,
    )
}

/// A launch refused because it would start work in a managed workspace from outside its pipeline.
#[derive(Debug)]
pub(crate) struct ManagedWorkspaceEntry {
    pub workspace: String,
    pub subject: &'static str,
}

impl std::fmt::Display for ManagedWorkspaceEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let subject = self.subject;
        let workspace = &self.workspace;
        let rule = crate::tools::delegation::THROUGH_THE_BOARD;
        write!(
            f,
            "usage: {subject} cannot be started in managed workspace '{workspace}' from outside its pipeline — hint: {rule}"
        )
    }
}

impl std::error::Error for ManagedWorkspaceEntry {}

/// Whether the calling tool runs in a ticket stage — the workspace pipeline itself.
#[must_use]
pub(crate) fn in_pipeline_stage() -> bool {
    matches!(
        crate::agent::CURRENT_TOOL_WORK.try_with(std::clone::Clone::clone),
        Ok(crate::work_unit::WorkUnit::Ticket { .. })
    )
}

/// The managed workspace containing `path`, deepest first: a managed workspace nested inside
/// another is still its own.
pub(crate) fn containing_managed<'a>(
    managed: &'a [crate::Workspace],
    path: &std::path::Path,
) -> Option<&'a crate::Workspace> {
    let path = crate::stored_workspace_path(path);
    managed
        .iter()
        .filter(|ws| {
            let root = crate::stored_workspace_path(ws.as_path());
            path == root || crate::util::is_within(&path, &root)
        })
        .max_by_key(|ws| crate::stored_workspace_path(ws.as_path()).as_os_str().len())
}

/// The managed workspaces loaded from the store; a guard with no workspace state to consult fails
/// closed.
pub(crate) async fn managed_workspaces() -> Result<Vec<crate::Workspace>> {
    let store = crate::workspace::WORKSPACES
        .get()
        .ok_or_else(|| anyhow::anyhow!("managed workspaces are not loaded"))?;
    store.list().await
}

/// The managed workspace the workspace named `name` at `path` is, by name or by path; `None` for a
/// directory outside them and for a personal workspace. A path inside a managed workspace is that
/// managed workspace: the containment rule matches the one every dispatch uses
/// ([`crate::util::is_within`]). [`managed_name_of`] delegates here so a live handle's
/// `workspace_name` and `workspace_path` can be checked without constructing a fake
/// [`crate::Workspace`].
pub(crate) fn managed_name_in(
    managed: &[crate::Workspace],
    name: &str,
    path: &std::path::Path,
) -> Option<String> {
    if let Some(ws) = managed.iter().find(|ws| ws.name == name) {
        return Some(ws.name.clone());
    }
    containing_managed(managed, path).map(|ws| ws.name.clone())
}

/// [`managed_name_in`] against the live managed workspace list.
pub(crate) async fn managed_name_of_path(
    name: &str,
    path: &std::path::Path,
) -> Result<Option<String>> {
    Ok(managed_name_in(&managed_workspaces().await?, name, path))
}

/// The managed workspace `folder` lies in — [`managed_name_of_path`] with the folder's own name and
/// path.
pub(crate) async fn managed_name_of(folder: &crate::Workspace) -> Result<Option<String>> {
    managed_name_of_path(&folder.name, std::path::Path::new(&folder.path)).await
}

/// Whether `allowed` may enter the managed workspace `managed_name`: only when that managed
/// workspace is the allowed one itself. A different managed workspace nested inside the allowed
/// one is not entered through the outer policy.
#[must_use]
pub(crate) fn within_allowed(allowed: Option<&crate::Workspace>, managed_name: &str) -> bool {
    allowed.is_some_and(|allowed| allowed.name == managed_name)
}

/// Refuse work entering a managed workspace from outside its pipeline, against a loaded managed
/// workspace list — the shape a synchronous check and delivery under one live-agent lookup needs.
pub(crate) fn refuse_managed_entry_in(
    managed: &[crate::Workspace],
    workspace_name: &str,
    workspace_path: &std::path::Path,
    allow_managed: Option<&crate::Workspace>,
    subject: &'static str,
) -> Result<()> {
    if let Some(managed) = managed_name_in(managed, workspace_name, workspace_path)
        && !within_allowed(allow_managed, &managed)
    {
        return Err(ManagedWorkspaceEntry {
            workspace: managed,
            subject,
        }
        .into());
    }
    Ok(())
}

/// Refuse work entering a managed workspace from outside its pipeline, from a workspace's recorded
/// name and directory — the shape a live agent handle carries.
pub(crate) async fn refuse_managed_entry_at(
    workspace_name: &str,
    workspace_path: &std::path::Path,
    allow_managed: Option<&crate::Workspace>,
    subject: &'static str,
) -> Result<()> {
    let managed = managed_workspaces().await?;
    refuse_managed_entry_in(
        &managed,
        workspace_name,
        workspace_path,
        allow_managed,
        subject,
    )
}

/// Refuse work entering a managed workspace from outside its pipeline.
pub(crate) async fn refuse_managed_entry(
    folder: &crate::Workspace,
    allow_managed: Option<&crate::Workspace>,
    subject: &'static str,
) -> Result<()> {
    refuse_managed_entry_at(
        &folder.name,
        std::path::Path::new(&folder.path),
        allow_managed,
        subject,
    )
    .await
}

/// A launch refused because the workspace is frozen.
#[derive(Debug)]
pub(crate) struct WorkspacePaused {
    pub workspace: String,
}

impl std::fmt::Display for WorkspacePaused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let workspace = &self.workspace;
        let refusal = crate::workspace::PAUSED_REFUSAL;
        write!(f, "usage: workspace '{workspace}' {refusal}")
    }
}

impl std::error::Error for WorkspacePaused {}

/// A stage whose run stopped deliberately: its ticket left the phase, the run was cancelled, or the
/// product is draining. Not a failure — nothing it produced is posted.
#[derive(Debug)]
pub(crate) struct StageStopped {
    pub reason: &'static str,
}

impl std::fmt::Display for StageStopped {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "stage stopped: {}", self.reason)
    }
}

impl std::error::Error for StageStopped {}

#[must_use]
pub(crate) fn is_paused(error: &anyhow::Error) -> bool {
    error.downcast_ref::<WorkspacePaused>().is_some()
}

/// Whether `error` is a run the product stopped deliberately rather than one that failed.
#[must_use]
pub(crate) fn is_cooperative_end(error: &anyhow::Error) -> bool {
    error.downcast_ref::<StageStopped>().is_some()
}

/// The workspace a pause is read under for `folder`: the managed workspace it lies in, else its
/// own name.
pub(crate) async fn pause_name(folder: &crate::Workspace) -> Result<String> {
    pause_name_of_path(&folder.name, std::path::Path::new(&folder.path)).await
}

/// The pause scope of a workspace the caller holds as a name and path together — a live agent's
/// handle or a stored round's folder.
pub(crate) async fn pause_name_of_path(name: &str, path: &std::path::Path) -> Result<String> {
    Ok(pause_name_in(&managed_workspaces().await?, name, path))
}

/// [`pause_name_of_path`] against an already-loaded managed workspace list.
#[must_use]
pub(crate) fn pause_name_in(
    managed: &[crate::Workspace],
    name: &str,
    path: &std::path::Path,
) -> String {
    managed_name_in(managed, name, path).unwrap_or_else(|| name.to_string())
}

/// [`pause_name_of_path`] for a stored workspace name.
pub(crate) async fn pause_name_of(name: &str) -> Result<String> {
    pause_name_of_path(name, std::path::Path::new(name)).await
}

/// Whether the workspace `folder` lies in is paused now, together with the workspace the pause was
/// read under.
async fn pause_state(folder: &crate::Workspace) -> Result<(String, bool)> {
    let workspace = pause_name(folder).await?;
    let paused = crate::workspace::paused_now(&workspace).await?;
    Ok((workspace, paused))
}

/// Whether the workspace `folder` lies in is paused now — a subdirectory inherits the pause of the
/// managed workspace it lies in.
pub(crate) async fn paused(folder: &crate::Workspace) -> Result<bool> {
    Ok(pause_state(folder).await?.1)
}

/// [`paused`] for a stored workspace name or path.
pub(crate) async fn paused_named(name: &str) -> Result<bool> {
    crate::workspace::paused_now(&pause_name_of(name).await?).await
}
/// [`paused_named`] against an already-loaded managed workspace list: a name outside them is not
/// paused.
#[must_use]
pub(crate) fn paused_in(managed: &[crate::Workspace], name: &str) -> bool {
    let scope = pause_name_in(managed, name, std::path::Path::new(name));
    managed
        .iter()
        .find(|workspace| workspace.name == scope)
        .is_some_and(|workspace| workspace.paused)
}

/// Refuse a launch into a frozen workspace. The freeze is read live against the managed workspace a
/// folder belongs to — a subdirectory resolves to a synthetic workspace, so it must inherit the
/// managed workspace's pause — because the caller's copy may predate a resume.
pub(crate) async fn refuse_paused(folder: &crate::Workspace) -> Result<()> {
    match pause_state(folder)
        .await
        .map_err(|e| e.context("could not read the folder's pause before the launch"))?
    {
        (_, false) => Ok(()),
        (workspace, true) => Err(WorkspacePaused { workspace }.into()),
    }
}

/// Launch `name`'s custom role with `message` as the launch message.
///
/// `branch` selects a continuable named branch; without one the record's behaviour decides.
/// `workspace` is the folder the launch runs in, already resolved by [`launch_workspace`];
/// `allow_managed` is the pipeline stage's own workspace, inside which the launch may run, and
/// `recorded` the folder name the conversation already records — a note continues the conversation
/// where it works instead of moving it. The launch is persisted as a durable envelope BEFORE it is
/// routed, so it survives a restart.
///
/// `chain` is the step this launch is a part of, when it is one. `answered_for` decides what a
/// failed durable write means — see [`crate::agent::message_router::hand_over`].
#[expect(clippy::too_many_arguments)] // one positional argument per fact
pub(crate) async fn custom_role(
    name: &str,
    message: &str,
    branch: Option<&str>,
    workspace: &crate::Workspace,
    allow_managed: Option<&crate::Workspace>,
    recorded: Option<&str>,
    asker: Option<crate::agent::message_router::Asker>,
    chain: Option<&Chain>,
    extract: Option<&crate::extract::Extract>,
    answered_for: crate::agent::message_router::AnsweredFor,
    suppressed: bool,
) -> Result<String> {
    anyhow::ensure!(
        !message.trim().is_empty(),
        "usage: the launch message must not be empty"
    );
    let role = crate::custom_role::get(name)
        .await?
        .ok_or_else(|| anyhow::anyhow!("no custom role named '{name}'"))?;
    refuse_managed_entry(workspace, allow_managed, "a custom role").await?;

    let identifier = branch.map(str::trim).filter(|id| !id.is_empty());
    if let Some(id) = identifier {
        crate::custom_role::validate_branch(id, "a custom role branch")?;
    }

    // Resolve the branch address: an explicit identifier resumes or creates that named branch.
    let agent_id = match identifier {
        Some(id) => crate::address::AgentAddress::custom_role(name, Some(id)).id(),
        None => match role.behavior {
            crate::custom_role::CustomRoleBehavior::Continuous => {
                crate::address::AgentAddress::custom_role(name, None).id()
            }
            crate::custom_role::CustomRoleBehavior::OneOff => {
                crate::address::AgentAddress::custom_role_run(name).id()
            }
        },
    };

    refuse_paused(workspace).await?;

    // The answer and the failure notice return to the agent that launched this one, or to the
    // owner's Assistant.
    let launch = crate::Launch {
        id: None,
        role: crate::Role::Custom,
        name: name.to_string(),
        identifier: identifier.map(str::to_string),
        prompt: role.prompt,
        tools: role.tools,
        agent_id: agent_id.clone(),
        reply_to: asker.map(Box::new),
        chain: chain.cloned().map(Box::new),
        extract: extract.cloned(),
        workspace_name: recorded.unwrap_or(&workspace.name).to_string(),
        user_name: crate::users::ADMIN_USER_NAME.to_string(),
        channel: "gui".to_string(),
        suppressed: false,
        reconstructed: false,
    };
    let id = hand_over_launch(
        launch,
        message,
        recorded.unwrap_or(&workspace.name),
        answered_for,
        suppressed,
    )
    .await?;

    // The acknowledgement names the branch the work landed on: a named one by its identifier, and
    // an unnamed one as the conversation it keeps — never only the agent id, which reads as neither.
    let launched_on = match identifier {
        Some(id) => format!("branch '{id}'"),
        None => "its own conversation".to_string(),
    };
    Ok(crate::jobs::acknowledged(
        format!(
            "custom role '{name}' launched on {launched_on} ({agent_id}) in {}{}",
            recorded.unwrap_or(&workspace.name),
            crate::jobs::arrival(suppressed, "its answer", None)
        ),
        id.as_deref(),
    ))
}

/// Launch (or continue) a worker branch — a [`crate::Role::Worker`] agent on the persistent
/// conversation `worker_{branch}`.
///
/// `place` is the folder the branch works in, already resolved by the same rule as a single worker
/// run (a managed workspace, the filesystem root and the data directory were refused before this
/// is called); `None` runs in `caller_ws`, and the branch name identifies the conversation and its
/// history. `recorded` is the folder name the conversation already records — a note continues it
/// where it works. `asker` is the launch of the custom role that asked: the report returns into its
/// branch. `chain` is the step this launch is a part of, when it is one. `answered_for` decides what
/// a failed durable write means: the command line's launch does not happen, while an agent's keeps
/// the best-effort route.
///
/// Returns a one-line acknowledgement, carrying the id the record answers to when the command line
/// made the launch — a worker branch's report arrives when its turn finishes.
#[expect(clippy::too_many_arguments)] // one positional argument per fact
pub(crate) async fn worker_branch(
    caller_ws: &crate::Workspace,
    branch: &str,
    message: &str,
    place: Option<&crate::Workspace>,
    recorded: Option<&str>,
    asker: Option<crate::Launch>,
    chain: Option<&Chain>,
    extract: Option<&crate::extract::Extract>,
    answered_for: crate::agent::message_router::AnsweredFor,
    suppressed: bool,
) -> Result<String> {
    anyhow::ensure!(
        !message.trim().is_empty(),
        "usage: the message must not be empty"
    );
    let folder = place.unwrap_or(caller_ws);
    // The pause is checked FIRST, before any name is claimed: a refused launch must not leave a
    // generated name on a session nobody will ever run.
    refuse_paused(folder).await?;
    refuse_managed_entry(folder, in_pipeline_stage().then_some(caller_ws), "a worker").await?;
    let named = branch.trim();
    if !named.is_empty() {
        crate::custom_role::validate_branch(named, "a branch name")?;
    }
    // An unnamed branch is a fresh named branch: the acknowledgement reports the name the work
    // landed on, and the conversation is found again by that same name. Only a generated name is
    // claimed here, so only a generated name is ever given back.
    let generated = named.is_empty();
    let branch = crate::custom_role::resolve_branch_name(Some(branch)).await?;

    // The branch's folder ADDRESS: the name its conversation already records, else the caller's own
    // workspace name when no folder was given, else the canonical path.
    let workspace_name = recorded.map_or_else(
        || place.map_or_else(|| caller_ws.name.clone(), |ws| ws.path.clone()),
        str::to_string,
    );
    let agent_id = crate::address::AgentAddress::worker_branch(branch.clone()).id();

    // The report returns to the conversation that asked, read from the launch's own field so the
    // durable launch and the routing decision cannot drift.
    let reply_to = asker.map(|launch| Asker::of(&launch, caller_ws.name.clone()));
    let launch = crate::Launch {
        id: None,
        role: crate::Role::Worker,
        name: String::new(),
        identifier: Some(branch.clone()),
        prompt: String::new(),
        tools: Vec::new(),
        agent_id: agent_id.clone(),
        reply_to: reply_to.map(Box::new),
        chain: chain.cloned().map(Box::new),
        extract: extract.cloned(),
        workspace_name: workspace_name.clone(),
        user_name: crate::users::ADMIN_USER_NAME.to_string(),
        channel: "gui".to_string(),
        suppressed: false,
        reconstructed: false,
    };

    let id = match hand_over_launch(launch, message, &workspace_name, answered_for, suppressed)
        .await
    {
        Ok(id) => id,
        Err(e) => {
            // The launch did not happen, so the name it claimed goes back: a claim with no message
            // in it is not a conversation, and leaving it would consume the name for the week and
            // show as an empty session.
            if generated
                && let Err(release) = crate::session::store()
                    .release_branch_claim(&agent_id)
                    .await
            {
                warn!(agent_id = %agent_id, error = %release, "Failed to release a claimed branch name");
            }
            return Err(e);
        }
    };

    let folder = folder.path.trim_end_matches(std::path::MAIN_SEPARATOR);
    let ack = format!(
        "Worker branch '{branch}' is on it in {folder}{}",
        crate::jobs::arrival(
            suppressed,
            "its answer",
            Some("its report arrives as a <worker-report> message")
        )
    );
    Ok(crate::jobs::acknowledged(ack, id.as_deref()))
}

/// Note a conversation that is not running: a worker branch, a custom role's named branch or its
/// own memory. It starts with the note as its first step, in the folder it already works in.
/// `message` is already framed by [`crate::agent::format_note_message`].
pub(crate) async fn note(
    caller_ws: &crate::Workspace,
    address: &crate::address::AgentAddress,
    message: &str,
    asker: Option<crate::Launch>,
) -> Result<String> {
    let agent_id = address.id();
    let recorded = recorded_folder(&agent_id).await;
    let place = recorded.as_ref().map(|(_, folder)| folder);
    let folder = recorded.as_ref().map(|(name, _)| name.as_str());
    match address {
        crate::address::AgentAddress::WorkerBranch { branch } => {
            worker_branch(
                caller_ws,
                branch,
                message,
                place,
                folder,
                asker,
                None,
                // The note carries no schema: it is a message, not a step whose answer is shaped.
                None,
                crate::agent::message_router::AnsweredFor::Caller,
                // A note's answer is delivered where the branch's answers always go.
                false,
            )
            .await
        }
        crate::address::AgentAddress::CustomRole { name, identifier } => {
            custom_role(
                name,
                message,
                identifier.as_deref(),
                place.unwrap_or(caller_ws),
                in_pipeline_stage().then_some(caller_ws),
                folder,
                asker.map(|launch| Asker::of(&launch, caller_ws.name.clone())),
                None,
                None,
                crate::agent::message_router::AnsweredFor::Caller,
                false,
            )
            .await
        }
        _ => anyhow::bail!("usage: `{agent_id}` is not a branch a note can start"),
    }
}

/// The folder a conversation already works in, with the name its session records: a note continues
/// it there instead of moving it to the sender's folder. `None` when nothing is recorded.
async fn recorded_folder(agent_id: &str) -> Option<(String, crate::Workspace)> {
    let name = crate::session::store()
        .session_workspace_name(agent_id)
        .await?;
    let folder = crate::users::resolve_workspace(&name)
        .await
        .ok()
        .flatten()?;
    Some((name, folder))
}

/// Hand a built launch over as one durable envelope: persisted BEFORE it is routed, so it survives
/// a restart, and addressed by the launch's own agent id. Returns the id a status query names.
pub(crate) async fn hand_over_launch(
    mut launch: crate::Launch,
    message: &str,
    workspace_name: &str,
    answered_for: crate::agent::message_router::AnsweredFor,
    suppressed: bool,
) -> Result<Option<String>> {
    let target = launch.agent_id.clone();
    launch.suppressed = suppressed;
    let job = launch_job(message.to_string(), workspace_name.to_string(), launch.role);
    crate::agent::message_router::hand_over_with_launch(
        launch,
        job,
        &target,
        "launch",
        answered_for,
    )
    .await
}

/// The two branch roles a launch can run as — one classification for the work group and labels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LaunchBranchKind {
    CustomRole,
    Worker,
}

impl crate::Role {
    #[must_use]
    pub(crate) const fn launch_branch_kind(self) -> Option<LaunchBranchKind> {
        match self {
            Self::Custom => Some(LaunchBranchKind::CustomRole),
            Self::Worker => Some(LaunchBranchKind::Worker),
            _ => None,
        }
    }
}

#[must_use]
pub(crate) fn display_label(role: crate::Role, name: &str, identifier: Option<&str>) -> String {
    match role.launch_branch_kind() {
        // A step that names no branch runs on the name its chain gives it, so the label must read
        // as a branch even before that name is resolved.
        Some(LaunchBranchKind::Worker) => {
            match identifier.map(str::trim).filter(|id| !id.is_empty()) {
                Some(id) => format!("Worker branch \"{id}\""),
                None => "a worker branch".to_string(),
            }
        }
        Some(LaunchBranchKind::CustomRole) => match identifier {
            Some(id) => format!("Custom role \"{name}\" — branch \"{id}\""),
            None => format!("Custom role \"{name}\""),
        },
        None => role.display_label().to_string(),
    }
}

/// Stop one branch launch: cancel the running agent, mark the branch as deliberately stopped (so
/// automatic recovery never restarts it), drop the launch's deferred envelopes and release the
/// engine of the folder it worked in ([`crate::workspace_index::release_path_named_engine`]).
///
/// The persisted mark is what survives a restart, and a later explicit launch clears it. A stop
/// cancels the launch's own agent only: a durable round it had dispatched keeps running.
pub(crate) async fn stop(agent_id: &str) -> Result<()> {
    crate::agent::registry::AGENT_REGISTRY
        .cancel_by_work(&crate::work_unit::WorkUnit::launch(agent_id.to_string()));
    crate::session::store()
        .set_launch_stopped(agent_id, true)
        .await?;
    crate::jobs::delete_pending_jobs_for(agent_id).await?;
    // The branch is going away, so release the engine of the folder it last worked in. Best-effort
    // — a failed read just leaves it registered.
    if let Some(workspace) = crate::session::store()
        .session_workspace_name(agent_id)
        .await
    {
        crate::workspace_index::release_path_named_engine(&workspace);
    }
    Ok(())
}

/// Resolve a launch's `place` into the workspace the launch runs in: the address stored with the
/// launch is its `name` — a managed workspace's name, a `personal:{user}` key, or a canonical path,
/// all durable keys [`crate::users::resolve_workspace`] resolves back. An absent `place` runs in
/// the owner's personal folder.
pub(crate) async fn launch_workspace(place: Option<&str>) -> Result<crate::Workspace> {
    match place.map(str::trim).filter(|w| !w.is_empty()) {
        None => Ok(crate::users::personal_workspace_struct(
            crate::users::ADMIN_USER_NAME,
        )),
        Some(raw) => crate::users::resolve_workspace(raw).await?.ok_or_else(|| {
            anyhow::anyhow!(
                "usage: the place must be a managed workspace name or an absolute path \
                 to an existing directory"
            )
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[serial_test::serial]
    #[tokio::test]
    async fn managed_name_of_covers_a_workspace_by_name_and_by_path_inside_it() {
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let dir = tempfile::TempDir::new().unwrap();
        let canonical = crate::stored_workspace_path(dir.path());
        let managed = crate::util::test::create_test_workspace(
            &canonical.to_string_lossy(),
            "launch_managed_ws",
        )
        .await;
        let nested = canonical.join("inner");
        std::fs::create_dir_all(&nested).unwrap();

        let by_name = crate::workspace::test_ws_named("/somewhere/else", "launch_managed_ws");
        assert_eq!(
            managed_name_of(&by_name).await.unwrap(),
            Some(managed.name.clone()),
            "an exact name matches first"
        );
        assert_eq!(
            managed_name_of(&crate::workspace::test_ws(&canonical))
                .await
                .unwrap(),
            Some(managed.name.clone()),
            "the workspace's own directory is the workspace"
        );
        assert_eq!(
            managed_name_of(&crate::workspace::test_ws(&nested))
                .await
                .unwrap(),
            Some(managed.name.clone()),
            "a directory inside the workspace is the workspace"
        );

        let outside = tempfile::TempDir::new().unwrap();
        assert_eq!(
            managed_name_of(&crate::workspace::test_ws(outside.path()))
                .await
                .unwrap(),
            None,
            "a directory outside every managed workspace is not one"
        );
    }

    /// A freeze reaches every launch, read live so a copy that predates a resume cannot refuse one.
    #[serial_test::serial]
    #[tokio::test]
    async fn a_paused_workspace_refuses_every_launch() {
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_test_stores().await;
        let dir = tempfile::TempDir::new().unwrap();
        let ws = crate::util::test::create_test_workspace(
            dir.path().to_str().unwrap(),
            "paused_launch_ws",
        )
        .await;
        assert!(
            refuse_paused(&ws).await.is_ok(),
            "an unpaused workspace passes"
        );

        crate::workspace::store()
            .set_paused(&ws.name, true)
            .await
            .expect("freeze the workspace");
        assert!(
            !ws.paused,
            "the caller's copy still reads unpaused: the live read is what refuses"
        );
        let refused = refuse_paused(&ws)
            .await
            .expect_err("a frozen workspace refuses a launch");
        assert!(
            refused.downcast_ref::<WorkspacePaused>().is_some(),
            "the refusal is typed: {refused}"
        );
        assert!(
            refused
                .to_string()
                .contains(crate::workspace::PAUSED_REFUSAL),
            "the refusal reads as the owner's pause: {refused}"
        );
    }

    /// A subdirectory resolves to a synthetic workspace, but its launch inherits the pause of the
    /// managed workspace it lies in and names that managed workspace in the refusal.
    #[serial_test::serial]
    #[tokio::test]
    async fn a_paused_workspace_refuses_a_launch_into_its_subdirectory() {
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_test_stores().await;
        let dir = tempfile::TempDir::new().unwrap();
        let ws = crate::util::test::create_test_workspace(
            dir.path().to_str().unwrap(),
            "paused_subdir_launch_ws",
        )
        .await;
        let nested = dir.path().join("inner");
        std::fs::create_dir_all(&nested).unwrap();
        let subdir = crate::workspace::test_ws(&nested);
        assert!(
            subdir.name != ws.name,
            "the subdirectory resolves to a synthetic workspace"
        );
        assert!(
            refuse_paused(&subdir).await.is_ok(),
            "a subdirectory of an unpaused managed workspace passes"
        );
        assert!(
            !paused(&subdir).await.expect("the pause read"),
            "the subdirectory is unpaused while its managed workspace is"
        );

        crate::workspace::store()
            .set_paused(&ws.name, true)
            .await
            .expect("freeze the workspace");
        assert!(
            paused(&subdir).await.expect("the pause read"),
            "the subdirectory inherits its managed workspace's pause"
        );
        assert!(
            paused_named(&subdir.path).await.expect("the pause read"),
            "a stored subdirectory path inherits the managed workspace's pause too"
        );
        let refused = refuse_paused(&subdir)
            .await
            .expect_err("a subdirectory of a frozen managed workspace refuses a launch");
        let paused = refused
            .downcast_ref::<WorkspacePaused>()
            .expect("the refusal is typed");
        assert_eq!(
            paused.workspace, ws.name,
            "the refusal names the managed workspace, not the synthetic subdirectory workspace"
        );
    }
}
