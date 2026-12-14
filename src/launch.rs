//! Launching and stopping a continuable branch: a custom role's, or a worker branch's.
//!
//! Both are durable envelopes ([`crate::Launch`]) persisted BEFORE they are routed, so they survive
//! a restart, and stopped through one path. The `send` chain's record types live here, beside the
//! launch that carries them, so the persistence and session layers can read a chain without
//! depending on a tool module; the chain's behaviour is [`crate::tools::chain`]. The rule that two
//! agents must not work in one folder ([`BusyFolder`]) lives here because every launch applies it.

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::tools::send::Addressee;

/// The longest chain: the outer call plus nine nested `for`.
pub(crate) const MAX_STEPS: usize = 10;

/// One step of a chain: the call's own shape minus `message`. A field this build does not know
/// makes the whole record unreadable ([`Stored::Unreadable`]) rather than silently dropped: a step
/// that carried a schema must never come back as an ordinary delegation returning prose.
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
    /// path. `None` until a step names a folder, and on a chain recorded before this build.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inherited: Option<String>,
    pub current: Step,
    pub step: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub next: Vec<Step>,
    /// The caller asked that only the FINAL answer be delivered nowhere. Part of the chain's
    /// identity ([`crate::tools::chain::id_of`]), so a suppressed chain never re-arms a delivering
    /// one.
    #[serde(default)]
    pub suppressed: bool,
}

impl Chain {
    #[must_use]
    pub(crate) fn total(&self) -> usize {
        self.step + self.next.len()
    }
}

/// A chain value read back from a store: an unreadable record is its own state, never "no chain" —
/// its step must not come back as an ordinary delegation, whose answer would reach the caller
/// mid-chain.
#[derive(Clone, Debug)]
pub enum Stored {
    Ordinary,
    Step(Box<Chain>),
    /// A chain step whose record this build cannot read: the step is abandoned and its caller told
    /// the chain stopped.
    Unreadable(Option<String>),
}

impl Stored {
    #[must_use]
    pub(crate) fn parse(raw: Option<String>) -> Self {
        match raw {
            None => Self::Ordinary,
            Some(raw) => match serde_json::from_str(&raw) {
                Ok(chain) => Self::Step(Box::new(chain)),
                Err(e) => {
                    tracing::error!(
                        error = %e,
                        "a stored chain is unreadable — its step must be abandoned, not delivered",
                    );
                    Self::Unreadable(named_chain_id(&raw))
                }
            },
        }
    }

    #[must_use]
    pub(crate) fn step(&self) -> Option<&Chain> {
        match self {
            Self::Step(chain) => Some(chain),
            Self::Ordinary | Self::Unreadable(_) => None,
        }
    }

    #[must_use]
    pub(crate) fn is_unreadable(&self) -> bool {
        matches!(self, Self::Unreadable(_))
    }

    #[must_use]
    pub(crate) fn unreadable_chain(&self) -> Option<&str> {
        match self {
            Self::Unreadable(id) => id.as_deref(),
            Self::Ordinary | Self::Step(_) => None,
        }
    }
}

/// The chain id a value this build cannot read as a chain still names, read on its own because an
/// ending must still retire the chain's conversations.
fn named_chain_id(raw: &str) -> Option<String> {
    serde_json::from_str::<serde_json::Value>(raw)
        .ok()?
        .get("id")?
        .as_str()
        .map(str::to_string)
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
    launch: crate::Launch,
) -> crate::agent::message_router::AgentJob {
    crate::agent::message_router::AgentJob {
        content,
        workspace_name,
        user_name: crate::users::ADMIN_USER_NAME.to_string(),
        channel: "gui".to_string(),
        kind: crate::agent::message_router::MessageKind::UserMessage,
        role: launch.role,
        reply_target: None,
        pending_job_id: None,
        pause_notice_id: None,
        originating_workspace: None,
        custom_role: Some(launch),
        reply_to_custom: None,
        urgent: false,
        extract: None,
        suppressed: false,
    }
}

/// A launch refused because another group holds the folder. Typed so a caller with no one to refuse
/// can wait.
#[derive(Debug)]
pub(crate) struct FolderHeld {
    pub working: String,
    pub folder: String,
}

impl std::fmt::Display for FolderHeld {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let working = &self.working;
        let folder = &self.folder;
        write!(
            f,
            "usage: {working} is already working in {folder}; the message was not sent, because \
             two writers in one folder overwrite each other's edits and parallel agents that can \
             collide must not be started in one folder — hint: split the work across different \
             folders, or wait for the running one to finish, then send again."
        )
    }
}

impl std::error::Error for FolderHeld {}

/// A launch refused because the workspace is frozen. Typed for the same reason as [`FolderHeld`].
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

/// Whether `error` means the work waits for a later pass instead of failing: the workspace is
/// frozen or the folder held.
#[must_use]
pub(crate) fn waits_for_later(error: &anyhow::Error) -> bool {
    is_paused(error) || error.downcast_ref::<FolderHeld>().is_some()
}
/// Whether `error` is a run the product stopped deliberately rather than one that failed.
#[must_use]
pub(crate) fn is_cooperative_end(error: &anyhow::Error) -> bool {
    error.downcast_ref::<StageStopped>().is_some()
}

#[derive(Clone, Copy)]
pub(crate) enum BusyFolder<'a> {
    /// An ordinary delegation refuses it: two writers in one folder overwrite each other's edits.
    Refuse,
    /// A chain step. Its own chain and the conversation it targets are not another writer — it
    /// waits its turn there.
    Chain(&'a Chain),
}

impl BusyFolder<'_> {
    fn chain(&self) -> Option<&Chain> {
        match self {
            Self::Chain(chain) => Some(chain),
            Self::Refuse => None,
        }
    }

    /// Refuse `folder` under this rule; `target` is the conversation the launch is aimed at, when
    /// it has one.
    pub(crate) async fn check(self, folder: &crate::Workspace, target: Option<&str>) -> Result<()> {
        // The freeze reaches every writer; read live, because the caller's copy may predate a
        // resume.
        match crate::workspace::paused_now(&folder.name).await {
            Ok(false) => {}
            Ok(true) => {
                return Err(WorkspacePaused {
                    workspace: folder.name.clone(),
                }
                .into());
            }
            // A pause that cannot be read is not one: the launch fails as the fault it is.
            Err(e) => return Err(e.context("could not read the folder's pause before the launch")),
        }
        // The caller's group is not ANOTHER writer: its own run is dispatching. The command line
        // has no session.
        let mut excluded: Vec<String> = crate::agent::tool_group().into_iter().collect();
        if let Self::Chain(chain) = self {
            excluded.push(crate::agent::registry::ParentKey::Chain(chain.id.clone()).group());
            if let Some(target) = target {
                // A launch is one conversation keyed by its own agent id, the group key it
                // registers under.
                excluded
                    .push(crate::agent::registry::ParentKey::Launch(target.to_string()).group());
            }
        }
        let excluded: Vec<&str> = excluded.iter().map(String::as_str).collect();
        let Some(running) =
            crate::agent::registry::AGENT_REGISTRY.folder_holder(folder.as_path(), &excluded)
        else {
            return Ok(());
        };
        let working = crate::workspace::holder_name(&running.role);
        // The folder as the acknowledgements spell it — the resolved path, one way.
        let folder = folder.path.trim_end_matches(std::path::MAIN_SEPARATOR);
        Err(FolderHeld {
            working,
            folder: folder.to_string(),
        }
        .into())
    }
}

/// Refuse a folder another group is already working in: two writers in one folder overwrite each
/// other's edits.
pub(crate) async fn refuse_busy_folder(folder: &crate::Workspace) -> Result<()> {
    BusyFolder::Refuse.check(folder, None).await
}

/// Launch `name`'s custom role with `message` as the launch message.
///
/// `branch` selects a continuable named branch; without one the record's behaviour decides.
/// `workspace` is the folder the launch runs in, already resolved by [`launch_workspace`]. The
/// launch is persisted as a durable envelope BEFORE it is routed, so it survives a restart.
///
/// `busy` is the folder rule, checked here because every custom-role launch passes through this one
/// place. `answered_for` decides what a failed durable write means — see
/// [`crate::agent::message_router::hand_over`].
#[expect(clippy::too_many_arguments)] // one positional argument per fact
pub(crate) async fn custom_role(
    name: &str,
    message: &str,
    branch: Option<&str>,
    workspace: &crate::Workspace,
    asker: Option<crate::agent::message_router::Asker>,
    busy: BusyFolder<'_>,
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

    let identifier = branch.map(str::trim).filter(|id| !id.is_empty());
    if let Some(id) = identifier {
        crate::custom_role::validate_identifier(id)?;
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

    // A chain step waits its turn in the conversation it names; any other agent in the folder still
    // fails it, and an ordinary delegation refuses the folder outright.
    busy.check(workspace, Some(&agent_id)).await?;

    // The answer and the failure notice return to the agent that launched this one, or to the
    // owner's Assistant.
    let launch = crate::Launch {
        role: crate::Role::Custom,
        name: name.to_string(),
        identifier: identifier.map(str::to_string),
        prompt: role.prompt,
        tools: role.tools,
        agent_id: agent_id.clone(),
        reply_to: asker.map(Box::new),
        chain: busy.chain().cloned().map(Box::new),
        extract: extract.cloned(),
    };
    let id = hand_over_launch(launch, message, &workspace.name, answered_for, suppressed).await?;

    Ok(crate::jobs::acknowledged(
        format!(
            "custom role '{name}' launched on branch {agent_id} in {}{}",
            workspace.name,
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
/// history. `asker` is the launch of the custom role that asked: the report returns into its
/// branch. `busy` is the folder rule, and `answered_for` decides what a failed durable write means:
/// the command line's launch does not happen, while an agent's keeps the best-effort route.
///
/// Returns a one-line acknowledgement, carrying the id the record answers to when the command line
/// made the launch — a worker branch's report arrives when its turn finishes.
#[expect(clippy::too_many_arguments)] // one positional argument per fact
pub(crate) async fn worker_branch(
    caller_ws: &crate::Workspace,
    branch: &str,
    message: &str,
    place: Option<&crate::Workspace>,
    asker: Option<crate::Launch>,
    busy: BusyFolder<'_>,
    extract: Option<&crate::extract::Extract>,
    answered_for: crate::agent::message_router::AnsweredFor,
    suppressed: bool,
) -> Result<String> {
    anyhow::ensure!(
        !message.trim().is_empty(),
        "usage: the message must not be empty"
    );
    let branch = branch.trim();
    crate::custom_role::validate_worker_branch(branch)?;

    // The branch's folder ADDRESS: the caller's own workspace name when no folder was given,
    // otherwise the canonical path.
    let workspace_name = place.map_or_else(|| caller_ws.name.clone(), |ws| ws.path.clone());
    let folder = place.unwrap_or(caller_ws);
    let agent_id = crate::address::AgentAddress::worker_branch(branch.to_owned()).id();
    busy.check(folder, Some(&agent_id)).await?;

    // The report returns to the conversation that asked, read from the launch's own field so the
    // durable launch and the routing decision cannot drift.
    let reply_to = asker.map(|launch| crate::agent::message_router::Asker {
        launch,
        workspace: caller_ws.name.clone(),
    });
    let launch = crate::Launch {
        role: crate::Role::Worker,
        name: String::new(),
        identifier: Some(branch.to_string()),
        prompt: String::new(),
        tools: Vec::new(),
        agent_id: agent_id.clone(),
        reply_to: reply_to.map(Box::new),
        chain: busy.chain().cloned().map(Box::new),
        extract: extract.cloned(),
    };

    let id = hand_over_launch(launch, message, &workspace_name, answered_for, suppressed).await?;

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

/// Hand a built launch over as one durable envelope: persisted BEFORE it is routed, so it survives
/// a restart, and addressed by the launch's own agent id. Returns the id a status query names.
pub(crate) async fn hand_over_launch(
    launch: crate::Launch,
    message: &str,
    workspace_name: &str,
    answered_for: crate::agent::message_router::AnsweredFor,
    suppressed: bool,
) -> Result<Option<String>> {
    let target = launch.agent_id.clone();
    let mut job = launch_job(message.to_string(), workspace_name.to_string(), launch);
    job.suppressed = suppressed;
    crate::agent::message_router::hand_over(job, &target, "launch", answered_for).await
}

#[must_use]
pub(crate) fn display_label(role: crate::Role, name: &str, identifier: Option<&str>) -> String {
    match role {
        crate::Role::Worker => format!("Worker branch \"{}\"", identifier.unwrap_or_default()),
        _ => match identifier {
            Some(id) => format!("Custom role \"{name}\" — branch \"{id}\""),
            None => format!("Custom role \"{name}\""),
        },
    }
}

/// Stop one branch launch: cancel the running agent, mark the branch as deliberately stopped (so
/// automatic recovery never restarts it), drop the launch's deferred envelopes and release the
/// engine of the folder it worked in ([`crate::workspace_index::release_path_named_engine`]).
///
/// The persisted mark is what survives a restart, and a later explicit launch clears it. A stop
/// cancels the launch's own agent only: a durable round it had dispatched keeps running.
pub(crate) async fn stop(agent_id: &str) -> Result<()> {
    crate::agent::registry::AGENT_REGISTRY.cancel_by_parent_key(
        &crate::agent::registry::ParentKey::Launch(agent_id.to_string()),
    );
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
            BusyFolder::Refuse.check(&ws, None).await.is_ok(),
            "an unpaused workspace with a free folder passes"
        );

        crate::workspace::store()
            .set_paused(&ws.name, true)
            .await
            .expect("freeze the workspace");
        assert!(
            !ws.paused,
            "the caller's copy still reads unpaused: the live read is what refuses"
        );
        let refused = BusyFolder::Refuse
            .check(&ws, None)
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
        assert!(
            refuse_busy_folder(&ws).await.is_err(),
            "the plain rule agrees"
        );
    }
}
