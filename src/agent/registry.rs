//! Global registry of running agents with cancellation support, plus in-flight non-agent
//! (single-shot utility) LLM calls — consolidation, research orchestration, joint-verdict synthesis
//! — which register on start and remove themselves through a RAII guard. Calls made inside an agent
//! run never register: agents are tracked separately in [`AGENT_REGISTRY`], and such a call shows
//! on the agent's card as an activity label ([`AgentRegistry::activity_started`]). The tracking is
//! purely observational. Every mutation that changes the live view publishes
//! [`RuntimeEvent::Registries`](crate::runtime_events::RuntimeEvent::Registries) so the GUI
//! re-renders.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::LazyLock;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::runtime_events::{RuntimeEvent, publish};
use crate::util::UnwrapPoison;
use chrono::{DateTime, Utc};
use serde::Serialize;

/// Monotonically increasing generation counter, so [`deregister`](AgentRegistry::deregister) can
/// detect stale entries left by a replacement agent under the same `agent_id`.
static NEXT_ENTRY_GENERATION: AtomicU64 = AtomicU64::new(1);

/// Grouping key for the Running Agents live view: the DIRECT PARENT INVOCATION a running work item
/// belongs to — [`Ticket`](ParentKey::Ticket), [`AnalyzeRound`](ParentKey::AnalyzeRound),
/// [`Research`](ParentKey::Research), [`Launch`](ParentKey::Launch) for one branch launch, and
/// [`Chain`](ParentKey::Chain) for one `dispatch` chain.
///
/// `None` means a workspace singleton (manager / maintainer / discovery / direct chat) or, for
/// non-agent calls, unattributable orchestrator work.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize)]
pub enum ParentKey {
    Ticket(String),
    AnalyzeRound(String),
    Research(String),
    Launch(String),
    Chain(String),
}

impl ParentKey {
    #[must_use]
    fn token(&self) -> &'static str {
        match self {
            Self::Ticket(_) => "ticket",
            Self::AnalyzeRound(_) => "analyze",
            Self::Research(_) => "research",
            Self::Launch(_) => "launch",
            Self::Chain(_) => "chain",
        }
    }

    /// The payload this run is keyed by.
    #[must_use]
    pub(crate) fn key(&self) -> &str {
        match self {
            Self::Ticket(key)
            | Self::AnalyzeRound(key)
            | Self::Research(key)
            | Self::Launch(key)
            | Self::Chain(key) => key,
        }
    }

    /// The group key this run belongs to — the one identity folder occupancy and cancellation
    /// share.
    #[must_use]
    pub(crate) fn group(&self) -> String {
        format!("{}:{}", self.token(), self.key())
    }
}

/// One tool call in the GUI's session-ledger projection (`session_view`).
///
/// `args` holds STRUCTURED pairs with FULL, untruncated values: the view shows exactly what the
/// agent passed, secrets included.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RunningTool {
    pub name: String,
    pub args: Vec<(String, String)>,
}

impl RunningTool {
    pub(crate) fn from_tool_call(call: &crate::ToolCall) -> Self {
        Self {
            name: call.name.clone(),
            args: tool_arg_pairs(&call.arguments),
        }
    }
}

/// Public handle returned by `list()` — serializable, no cancel_token exposed.
#[derive(Clone, Debug, Serialize)]
pub struct AgentHandle {
    pub agent_id: String,
    pub role: String,
    /// The custom role's name when this run is one: the `custom` token alone tells the owner
    /// nothing.
    pub role_name: Option<String>,
    pub ticket_id: Option<String>,
    /// Filesystem path of the workspace, read only by [`cancel_by_role_and_workspace_path`].
    pub workspace_path: String,
    /// Workspace NAME — the identifier the board database and the dashboard use.
    pub workspace_name: String,
    pub parent_key: Option<ParentKey>,
    /// Label for the DIRECT PARENT INVOCATION, shown on the group header.
    pub parent_label: Option<String>,
    pub started_at: DateTime<Utc>,
    /// Registry generation, so the page's expanded state never survives a recycled `agent_id`.
    pub generation: u64,
    /// Live activity label for non-tool LLM phases, taken at `list()` time.
    pub activity: Option<String>,
    /// Whether a workspace-pause freeze was signalled: a frozen agent stops at its next round
    /// boundary, so its Sessions row stays in place.
    pub paused: bool,
    /// Whether this run takes the folder's single-writer hold, decided at registration by what the
    /// staffed role's tools are.
    pub holds_folder: bool,
}

impl AgentHandle {
    /// The group this run belongs to — see [`group_key`].
    #[must_use]
    pub(crate) fn group(&self) -> String {
        group_key(self.parent_key.as_ref(), &self.agent_id)
    }
}

/// The caller's identity for the warning row a tool makes about itself.
#[derive(Clone, Debug)]
pub(crate) struct AgentTracking {
    pub role: String,
    /// The ticket the run works on — empty when it has none.
    pub ticket: String,
}

struct AgentEntry {
    generation: u64,
    handle: AgentHandle,
    /// Everything that can stop this run — the same handle the agent holds. See
    /// [`crate::stop::Stop`].
    stop: Arc<crate::stop::Stop>,
    /// Live activity label for the non-tool LLM phase inside this agent; single slot.
    activity: Option<String>,
}

/// Flatten a tool's JSON arguments into display pairs: object arguments become one pair per key,
/// anything else collapses to `("args", …)`. Values are full.
fn tool_arg_pairs(args: &serde_json::Value) -> Vec<(String, String)> {
    match args {
        serde_json::Value::Object(map) => map
            .iter()
            .map(|(k, v)| (k.clone(), json_value_to_display_string(v)))
            .collect(),
        other => vec![("args".to_string(), json_value_to_display_string(other))],
    }
}

/// Render one JSON argument value: strings verbatim, everything else as compact JSON.
fn json_value_to_display_string(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

/// How long a registration may keep holding its folder. A run that outlives this is a leak, and
/// letting it hold the folder would stall the pipeline for the life of the process.
const FOLDER_HOLD_CEILING: chrono::Duration = chrono::Duration::hours(6);

#[derive(Default)]
pub struct AgentRegistry {
    inner: Mutex<HashMap<String, AgentEntry>>,
}

impl AgentRegistry {
    /// Register an agent entry and return the generation counter.
    ///
    /// Used by [`crate::Agent::new`], where [`crate::Agent::drop`] deregisters instead of a guard.
    #[expect(clippy::too_many_arguments)] // one positional arg per handle field; callers use literals
    pub(crate) fn register(
        &self,
        agent_id: String,
        role: String,
        role_name: Option<String>,
        ticket_id: Option<String>,
        ws: &crate::Workspace,
        stop: Arc<crate::stop::Stop>,
        parent_key: Option<ParentKey>,
        parent_label: Option<String>,
        holds_folder: bool,
    ) -> u64 {
        let generation = NEXT_ENTRY_GENERATION.fetch_add(1, Ordering::Relaxed);
        let handle = AgentHandle {
            agent_id: agent_id.clone(),
            role,
            role_name,
            ticket_id,
            workspace_path: ws.path.clone(),
            workspace_name: ws.name.clone(),
            parent_key,
            parent_label,
            started_at: Utc::now(),
            generation,
            activity: None,
            paused: false,
            holds_folder,
        };
        let mut map = self.inner.lock().unwrap_poison();
        // Replacing an old agent cancels the old token — the new agent is a replacement.
        if let Some(old) = map.remove(&agent_id) {
            old.stop.fire(crate::stop::StopReason::Cancelled);
        }
        map.insert(
            agent_id,
            AgentEntry {
                generation,
                handle,
                stop,
                activity: None,
            },
        );
        publish(RuntimeEvent::Registries);
        generation
    }

    /// Cut the turn an urgent user message interrupted. Not a cancellation: the token is the turn's
    /// own, so the run settles its in-flight tool calls and finalizes its session.
    pub fn interrupt(&self, agent_id: &str) {
        let map = self.inner.lock().unwrap_poison();
        if let Some(entry) = map.get(agent_id) {
            entry.stop.fire(crate::stop::StopReason::Interrupted);
        }
    }

    /// Register a live activity label on a running agent's card. The returned guard clears it on
    /// drop, generation-gated both ways, so a stale guard cannot touch a replacement agent.
    pub(crate) fn activity_started(
        &self,
        agent_id: &str,
        generation: u64,
        label: &str,
    ) -> ActivityGuard {
        {
            let mut map = self.inner.lock().unwrap_poison();
            if let Some(entry) = map.get_mut(agent_id)
                && entry.generation == generation
            {
                entry.activity = Some(label.to_string());
                publish(RuntimeEvent::Registries);
            }
        }
        ActivityGuard {
            agent_id: agent_id.to_string(),
            generation,
        }
    }

    /// Clear the entry's live activity label; no-op when the generation no longer matches.
    fn activity_finished(&self, agent_id: &str, generation: u64) {
        let mut map = self.inner.lock().unwrap_poison();
        if let Some(entry) = map.get_mut(agent_id)
            && entry.generation == generation
        {
            entry.activity = None;
            publish(RuntimeEvent::Registries);
        }
    }

    /// Cancel a specific agent by agent_id. Prefer the `cancel_by_*` predicates, which match on a
    /// stable key instead of bypassing the generation safety check.
    fn cancel(&self, agent_id: &str) {
        let mut map = self.inner.lock().unwrap_poison();
        if let Some(entry) = map.remove(agent_id) {
            entry.stop.fire(crate::stop::StopReason::Cancelled);
            publish(RuntimeEvent::Registries);
        }
    }

    /// Stop the run registered under `agent_id` — the public door to [`Self::cancel`], for a caller
    /// that names one conversation rather than a stable predicate (a branch stop). The stop is
    /// cooperative: the run finishes the model or tool call it is in and stops at the next
    /// boundary, never mid-call.
    pub fn cancel_by_agent_id(&self, agent_id: &str) -> bool {
        let known = self.inner.lock().unwrap_poison().contains_key(agent_id);
        if known {
            self.cancel(agent_id);
        }
        known
    }

    /// The lock-ordering invariant every `cancel_by_*` method must follow: no lock held while
    /// `cancel` runs, or the two deadlock.
    fn cancel_matching<F>(&self, predicate: F)
    where
        F: Fn(&AgentEntry) -> bool,
    {
        let to_cancel: Vec<String> = {
            let map = self.inner.lock().unwrap_poison();
            map.iter()
                .filter(|(_, entry)| predicate(entry))
                .map(|(id, _)| id.clone())
                .collect()
        };
        for agent_id in to_cancel {
            self.cancel(&agent_id);
        }
    }

    /// Cancel all agents running for a `ticket_id` — used on ticket phase transitions.
    pub fn cancel_by_ticket_id(&self, ticket_id: &str) {
        self.cancel_matching(|entry| entry.handle.ticket_id.as_deref() == Some(ticket_id));
    }

    /// Cancel every agent a pause stops in `workspace_name` as a workspace-pause (strict freeze):
    /// sets the pause-stop flag WITHOUT firing its cancel token, so the current round finishes and
    /// the run stops cooperatively at the next round boundary. The flag lets the failure classifier
    /// treat a frozen run as a FREEZE (leave the ticket for unpause), not a failure.
    ///
    /// A freeze is wider than the folder's hold: reading outside a ticket never stops, and the
    /// Manager's triage is exempt because the pause notice has to be deliverable.
    pub fn cancel_by_workspace_pause(&self, workspace_name: &str) {
        let mut changed = false;
        {
            let map = self.inner.lock().unwrap_poison();
            for entry in map.values() {
                if entry.handle.workspace_name == workspace_name && stops_on_pause(&entry.handle) {
                    changed |= entry.stop.fire(crate::stop::StopReason::Paused);
                }
            }
        }
        // No token fired: each agent stops at the next round boundary. The publish lets a live view
        // show the freeze.
        if changed {
            publish(RuntimeEvent::Registries);
        }
    }

    /// Clear the pause-stop flag for every agent in a workspace, so an agent mid-round when the
    /// pause fired does not bail "frozen" after the resume.
    pub fn clear_workspace_pause(&self, workspace_name: &str) {
        let mut changed = false;
        {
            let map = self.inner.lock().unwrap_poison();
            for entry in map.values() {
                if entry.handle.workspace_name == workspace_name {
                    changed |= entry.stop.clear_pause();
                }
            }
        }
        if changed {
            publish(RuntimeEvent::Registries);
        }
    }

    /// Cancel all agents running for a role within a workspace path.
    pub fn cancel_by_role_and_workspace_path(&self, role: &str, ws_path: &str) {
        self.cancel_matching(|entry| {
            entry.handle.role == role && entry.handle.workspace_path == ws_path
        });
    }

    /// Cancel every agent of a direct parent invocation as a group. Follows the lock-ordering
    /// invariant of [`cancel_matching`].
    pub fn cancel_by_parent_key(&self, parent: &ParentKey) {
        let parent = parent.clone();
        self.cancel_matching(move |entry| entry.handle.parent_key.as_ref() == Some(&parent));
    }

    #[must_use]
    pub fn list(&self) -> Vec<AgentHandle> {
        self.inner
            .lock()
            .unwrap_poison()
            .values()
            .map(|e| {
                let mut handle = e.handle.clone();
                handle.activity.clone_from(&e.activity);
                handle.paused = e.stop.pause_requested();
                handle
            })
            .collect()
    }

    /// The SQL predicate matching `column` against every agent running here, with its parameters;
    /// `None` when nothing runs.
    pub(crate) fn live_agent_in(column: &str) -> (Option<String>, Vec<crate::db::Value>) {
        let live: Vec<String> = AGENT_REGISTRY
            .list()
            .into_iter()
            .map(|handle| handle.agent_id)
            .collect();
        if live.is_empty() {
            return (None, Vec::new());
        }
        let in_list = format!("{column} IN ({})", vec!["?"; live.len()].join(", "));
        (
            Some(in_list),
            live.into_iter().map(crate::db::Value::Text).collect(),
        )
    }

    /// The agent holding `folder` for another group — the single-writer rule. Only an editing agent
    /// holds; path equality is component-based.
    #[must_use]
    pub fn folder_holder(&self, folder: &Path, excluded_groups: &[&str]) -> Option<AgentHandle> {
        Self::holder_among(self.list(), folder, excluded_groups)
    }

    /// The same rule over a snapshot the caller already holds. A registration older than
    /// [`FOLDER_HOLD_CEILING`] holds nothing: an agent that died without dropping must not block a
    /// folder for the life of the process.
    #[must_use]
    pub fn holder_among(
        agents: Vec<AgentHandle>,
        folder: &Path,
        excluded_groups: &[&str],
    ) -> Option<AgentHandle> {
        let now = Utc::now();
        agents.into_iter().find(|agent| {
            agent.holds_folder
                && Path::new(&agent.workspace_path) == folder
                && (excluded_groups.is_empty()
                    || !excluded_groups.contains(&agent.group().as_str()))
                && now - agent.started_at < FOLDER_HOLD_CEILING
        })
    }

    #[must_use]
    pub fn contains(&self, agent_id: &str) -> bool {
        self.inner.lock().unwrap_poison().contains_key(agent_id)
    }

    /// Cancel all running agents. Used during daemon shutdown.
    pub fn shutdown_all(&self) {
        let entries: Vec<Arc<crate::stop::Stop>> = self
            .inner
            .lock()
            .unwrap_poison()
            .drain()
            .map(|(_, entry)| entry.stop)
            .collect();
        for stop in entries {
            stop.fire(crate::stop::StopReason::Cancelled);
        }
    }

    /// Remove a registry entry only if its generation still matches.
    pub fn deregister(&self, agent_id: &str, generation: u64) {
        let mut map = self.inner.lock().unwrap_poison();
        if let Some(entry) = map.get(agent_id)
            && entry.generation == generation
        {
            map.remove(agent_id);
            publish(RuntimeEvent::Registries);
        }
    }

    /// Take or release the folder's single-writer hold for a live run.
    pub(crate) fn set_folder_hold(&self, agent_id: &str, generation: u64, holds: bool) -> bool {
        let mut map = self.inner.lock().unwrap_poison();
        let Some(entry) = map.get_mut(agent_id) else {
            return false;
        };
        if entry.generation != generation {
            return false;
        }
        let previous = entry.handle.holds_folder;
        if previous != holds {
            entry.handle.holds_folder = holds;
            publish(RuntimeEvent::Registries);
        }
        previous
    }
}

/// RAII guard: clears the agent's live activity label on drop, generation-gated both ways.
pub(crate) struct ActivityGuard {
    agent_id: String,
    generation: u64,
}

impl Drop for ActivityGuard {
    fn drop(&mut self) {
        AGENT_REGISTRY.activity_finished(&self.agent_id, self.generation);
    }
}

/// The group key of one run, from its parent invocation; a run with no parent invocation is its own
/// group. Whether that group holds the folder is decided at registration
/// ([`AgentHandle::holds_folder`]), so a parentless reader holds nothing. A synchronous round
/// inside a stage round inherits its caller's key through
/// [`CURRENT_TOOL_PARENT_KEY`](crate::agent::CURRENT_TOOL_PARENT_KEY) rather than becoming a second
/// writer; a *launched* branch is its own group — the second writer the launch rule refuses.
pub(crate) fn group_key(parent: Option<&ParentKey>, agent_id: &str) -> String {
    parent.map_or_else(|| format!("agent:{agent_id}"), ParentKey::group)
}

/// Whether a workspace freeze stops this run — [`crate::work_unit::stops_on_pause`] of a registry
/// entry.
fn stops_on_pause(agent: &AgentHandle) -> bool {
    crate::work_unit::stops_on_pause(agent.parent_key.as_ref(), &agent.role)
}

pub static AGENT_REGISTRY: LazyLock<AgentRegistry> = LazyLock::new(AgentRegistry::default);

/// Monotonically increasing entry id — each guard removes exactly its own entry on drop.
static NEXT_ENTRY_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Debug, Serialize)]
pub(crate) struct NonAgentCallHandle {
    /// Call kind — the purpose string the call's `ChatRequestMeta` uses.
    pub kind: &'static str,
    pub workspace: String,
    pub started_at: DateTime<Utc>,
    /// Grouping key for the Running Agents view; `None` means the call is unattributable.
    pub parent_key: Option<ParentKey>,
    /// Label for the DIRECT PARENT INVOCATION this call belongs to.
    pub parent_label: Option<String>,
    /// True for a whole-operation lifetime guard, which renders as a run-lifetime indicator.
    pub run_lifetime: bool,
}

#[derive(Default)]
pub(crate) struct NonAgentCallRegistry {
    inner: Mutex<HashMap<u64, NonAgentCallHandle>>,
}

impl NonAgentCallRegistry {
    /// Register an in-flight non-agent LLM call and return the RAII guard that removes it on drop.
    /// `parent` attaches it to its DIRECT PARENT INVOCATION; `run_lifetime` marks whole-operation
    /// guards.
    pub fn register(
        &'static self,
        kind: &'static str,
        workspace: &str,
        parent: Option<ParentKey>,
        run_lifetime: bool,
        parent_label: Option<String>,
    ) -> NonAgentCallGuard {
        let id = NEXT_ENTRY_ID.fetch_add(1, Ordering::Relaxed);
        self.inner.lock().unwrap_poison().insert(
            id,
            NonAgentCallHandle {
                kind,
                workspace: workspace.to_string(),
                started_at: Utc::now(),
                parent_key: parent,
                parent_label,
                run_lifetime,
            },
        );
        publish(RuntimeEvent::Registries);
        NonAgentCallGuard { id, registry: self }
    }

    #[must_use]
    pub fn list(&self) -> Vec<NonAgentCallHandle> {
        self.inner
            .lock()
            .unwrap_poison()
            .values()
            .cloned()
            .collect()
    }

    /// Remove every in-flight call of a parent invocation, so the group disappears immediately. The
    /// guards' drops become no-ops.
    pub fn remove_by_parent_key(&self, parent: &ParentKey) {
        let parent = parent.clone();
        let mut map = self.inner.lock().unwrap_poison();
        let before = map.len();
        map.retain(|_, h| h.parent_key.as_ref() != Some(&parent));
        if map.len() != before {
            publish(RuntimeEvent::Registries);
        }
    }

    /// Remove a single in-flight call by id — the guard drop's sole removal point.
    fn remove_one(&self, id: u64) {
        let removed = self.inner.lock().unwrap_poison().remove(&id).is_some();
        if removed {
            publish(RuntimeEvent::Registries);
        }
    }
}

#[must_use]
pub(crate) struct NonAgentCallGuard {
    id: u64,
    registry: &'static NonAgentCallRegistry,
}

impl Drop for NonAgentCallGuard {
    fn drop(&mut self) {
        self.registry.remove_one(self.id);
    }
}

pub(crate) static NON_AGENT_CALLS: LazyLock<NonAgentCallRegistry> =
    LazyLock::new(NonAgentCallRegistry::default);

/// The kind the command line's own call registers under: it is the caller itself, not an agent.
pub(crate) const COMMAND_LINE_CALL: &str = "cli_command";

/// Static label for a non-agent call kind. EXHAUSTIVE over every kind registered today, with an
/// `"Other LLM work"` fallback, so a raw snake_case name never leaks.
#[must_use]
pub(crate) fn call_kind_label(kind: &str) -> &'static str {
    match kind {
        "consolidate" => "Analyze consolidation",
        "synthesis" => "Ticket synthesis",
        "synthesize" => "Research synthesis",
        "decompose_merge" => "Research plan merge",
        "gap_extract" => "Research gap extraction",
        "abstain_check" => "Research answerability check",
        "claim_annotate" => "Research claim annotation",
        "confirm_links" => "Research link confirmation",
        "research_wrap_up" => "Research wrap-up",
        "research_orchestrator" => "Research orchestrator",
        "chain" => "Chained dispatch",
        "extract" => "Answer extraction",
        "ask" => "Command-line question",
        // The provider transcription path is gone, but the rows it left are not.
        "media_transcription" => "Media transcription",
        COMMAND_LINE_CALL => "Command line",
        _ => "Other LLM work",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn register_test_agent(agent_id: &str, ws_path: &str) -> u64 {
        let ws = crate::Workspace {
            name: agent_id.to_string(),
            path: ws_path.to_string(),
            ..Default::default()
        };
        crate::util::test::register_running_agent(agent_id, crate::Role::Analyst, &ws, None, None)
    }

    #[test]
    fn stale_activity_guard_cannot_clear_replacement_agent() {
        let agent_id = format!("activity_stale_{}", crate::generate_suffix());
        let generation = register_test_agent(&agent_id, "/tmp/ws");
        let stale_guard = AGENT_REGISTRY.activity_started(&agent_id, generation, "extracting");
        AGENT_REGISTRY.deregister(&agent_id, generation);
        let new_gen = register_test_agent(&agent_id, "/tmp/ws");
        let fresh_guard = AGENT_REGISTRY.activity_started(&agent_id, new_gen, "transcribing");
        drop(stale_guard);
        let handles = AGENT_REGISTRY.list();
        let h = handles
            .iter()
            .find(|h| h.agent_id == agent_id)
            .expect("replacement agent registered");
        assert_eq!(
            h.activity.as_deref(),
            Some("transcribing"),
            "stale guard must not clear the replacement's activity"
        );
        drop(fresh_guard);
        AGENT_REGISTRY.deregister(&agent_id, new_gen);
    }

    #[test]
    fn cancel_by_parent_key_cancels_matching_agents_only() {
        let a1 = format!("cancel_parent_a1_{}", crate::generate_suffix());
        let a2 = format!("cancel_parent_a2_{}", crate::generate_suffix());
        let b1 = format!("cancel_parent_b1_{}", crate::generate_suffix());
        let ws = crate::Workspace {
            name: "ws_cancel_parent".to_string(),
            path: "/tmp/ws_cancel_parent".to_string(),
            ..Default::default()
        };
        let register_with_parent = |agent_id: &str, parent: ParentKey| {
            crate::util::test::register_running_agent(
                agent_id,
                crate::Role::Analyst,
                &ws,
                None,
                Some(parent),
            )
        };
        let gen_a1 = register_with_parent(&a1, ParentKey::Research("runA".to_string()));
        let gen_a2 = register_with_parent(&a2, ParentKey::Research("runA".to_string()));
        let gen_b = register_with_parent(&b1, ParentKey::Research("runB".to_string()));

        AGENT_REGISTRY.cancel_by_parent_key(&ParentKey::Research("runA".to_string()));

        assert!(
            !AGENT_REGISTRY.contains(&a1) && !AGENT_REGISTRY.contains(&a2),
            "runA agents cancelled (entry removed)"
        );
        assert!(
            AGENT_REGISTRY.contains(&b1),
            "runB agent untouched by the runA group cancel"
        );
        let b = AGENT_REGISTRY
            .list()
            .into_iter()
            .find(|h| h.agent_id == b1)
            .expect("runB agent still registered");
        assert_eq!(
            b.parent_key,
            Some(ParentKey::Research("runB".to_string())),
            "runB agent keeps its parent key"
        );
        AGENT_REGISTRY.deregister(&b1, gen_b);
        let _ = (gen_a1, gen_a2);
    }

    /// A registration older than the ceiling no longer holds its folder.
    #[test]
    fn a_stale_registration_no_longer_holds_its_folder() {
        let folder = Path::new("/tmp/ws_stale_hold");
        let handle = |started_at| AgentHandle {
            agent_id: "stale_holder".to_string(),
            role: crate::Role::Engineer.as_str().to_string(),
            role_name: None,
            ticket_id: None,
            workspace_path: folder.to_string_lossy().to_string(),
            workspace_name: "ws_stale_hold".to_string(),
            parent_key: None,
            parent_label: None,
            started_at,
            generation: 1,
            activity: None,
            paused: false,
            holds_folder: true,
        };
        assert!(
            AgentRegistry::holder_among(vec![handle(Utc::now())], folder, &[]).is_some(),
            "a live registration holds its folder"
        );
        assert!(
            AgentRegistry::holder_among(
                vec![handle(
                    Utc::now() - FOLDER_HOLD_CEILING - chrono::Duration::minutes(1)
                )],
                folder,
                &[],
            )
            .is_none(),
            "a registration this old is a leak, not a writer"
        );
    }

    #[test]
    fn interrupt_fires_the_turns_own_token_and_nothing_else() {
        let agent_id = format!("interrupt_token_{}", crate::generate_suffix());
        let ws = crate::Workspace {
            name: agent_id.clone(),
            path: "/tmp/ws_interrupt".to_string(),
            ..Default::default()
        };
        let stop = std::sync::Arc::new(crate::stop::Stop::default());
        let generation = AGENT_REGISTRY.register(
            agent_id.clone(),
            "assistant".to_string(),
            None,
            None,
            &ws,
            std::sync::Arc::clone(&stop),
            None,
            None,
            false,
        );

        AGENT_REGISTRY.interrupt(&agent_id);
        assert!(
            stop.is_fired(crate::stop::StopReason::Interrupted),
            "the running turn is cut"
        );
        assert!(
            !stop.is_fired(crate::stop::StopReason::Cancelled),
            "a cut is not a cancellation of the agent"
        );

        AGENT_REGISTRY.deregister(&agent_id, generation);
        AGENT_REGISTRY.interrupt(&agent_id);
    }

    #[test]
    fn remove_by_parent_key_removes_matching_calls_only() {
        let run_a1 = NON_AGENT_CALLS.register(
            "consolidate",
            "ws1",
            Some(ParentKey::Research("runA".to_string())),
            false,
            None,
        );
        let run_a2 = NON_AGENT_CALLS.register(
            "synthesis",
            "ws1",
            Some(ParentKey::Research("runA".to_string())),
            false,
            None,
        );
        let run_b = NON_AGENT_CALLS.register(
            "synthesize",
            "ws1",
            Some(ParentKey::Research("runB".to_string())),
            false,
            None,
        );

        NON_AGENT_CALLS.remove_by_parent_key(&ParentKey::Research("runA".to_string()));

        let handles = NON_AGENT_CALLS.list();
        assert!(
            !handles
                .iter()
                .any(|h| h.parent_key == Some(ParentKey::Research("runA".to_string()))),
            "runA calls removed from the live list"
        );
        assert!(
            handles
                .iter()
                .any(|h| h.parent_key == Some(ParentKey::Research("runB".to_string()))),
            "runB call still visible"
        );
        // The guards' drops are now no-ops — they must not panic.
        drop(run_a1);
        drop(run_a2);
        drop(run_b);
    }

    fn register_role(
        agent_id: &str,
        role: crate::Role,
        ws_name: &str,
        ws_path: &str,
        ticket: Option<&str>,
        parent: Option<ParentKey>,
    ) -> u64 {
        let ws = crate::Workspace {
            name: ws_name.to_string(),
            path: ws_path.to_string(),
            ..Default::default()
        };
        crate::util::test::register_running_agent(agent_id, role, &ws, ticket, parent)
    }

    /// One folder, one writer: every writing role holds it, a dispatched round is the same group,
    /// and a launched branch is a second writer.
    #[tokio::test]
    async fn the_folder_hold_covers_every_writer_and_shares_one_group() {
        let suffix = crate::generate_suffix();
        let folder = format!("/tmp/hold_{suffix}");
        let ws_name = format!("hold_ws_{suffix}");
        let engineer = format!("eng_{suffix}");
        let round = format!("round_{suffix}");
        let branch = format!("branch_{suffix}");
        let engineer_gen = register_role(
            &engineer,
            crate::Role::Engineer,
            &ws_name,
            &folder,
            Some("t1"),
            Some(ParentKey::Ticket("t1".to_string())),
        );
        let round_gen = register_role(
            &round,
            crate::Role::Worker,
            &ws_name,
            &folder,
            Some("t1"),
            Some(ParentKey::Ticket("t1".to_string())),
        );
        let path = std::path::Path::new(&folder);

        let inherited = crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some(round.clone()), async {
                crate::agent::CURRENT_TOOL_PARENT_KEY
                    .scope(Some(ParentKey::Ticket("t1".to_string())), async {
                        crate::agent::tool_group()
                    })
                    .await
            })
            .await;
        assert_eq!(
            inherited.as_deref(),
            Some("ticket:t1"),
            "a round dispatched by the holder inherits its group"
        );
        assert_eq!(
            group_key(None, &round),
            format!("agent:{round}"),
            "a run with no caller grouping is its own group"
        );
        assert!(
            AGENT_REGISTRY.folder_holder(path, &[]).is_some(),
            "a writer holds the folder"
        );
        assert!(
            AGENT_REGISTRY.folder_holder(path, &["ticket:t1"]).is_none(),
            "one group's own work is not a second writer"
        );
        let branch_gen = register_role(
            &branch,
            crate::Role::Custom,
            &ws_name,
            &folder,
            None,
            Some(ParentKey::Launch(branch.clone())),
        );
        assert!(
            AGENT_REGISTRY.folder_holder(path, &["ticket:t1"]).is_some(),
            "the custom-role branch is another writer"
        );
        AGENT_REGISTRY.deregister(&engineer, engineer_gen);
        AGENT_REGISTRY.deregister(&round, round_gen);
        AGENT_REGISTRY.deregister(&branch, branch_gen);
        assert!(
            AGENT_REGISTRY.folder_holder(path, &[]).is_none(),
            "the folder is free once every writer is gone"
        );
    }

    /// A freeze reaches every round a ticket holds and a branch started without one; the Manager's
    /// triage is exempt, because the notice explaining the pause must be delivered.
    #[test]
    fn a_pause_reaches_every_ticket_round_and_no_free_reader() {
        let suffix = crate::generate_suffix();
        let folder = format!("/tmp/freeze_{suffix}");
        let ws_name = format!("freeze_ws_{suffix}");
        let branch = format!("branch_{suffix}");
        let manager = format!("manager_{suffix}");
        let discovery = format!("discovery_{suffix}");
        let analyst = format!("analyst_{suffix}");
        let maintainer = format!("maintainer_{suffix}");
        let stage_analyst = format!("stage_analyst_{suffix}");
        let reviewer = format!("reviewer_{suffix}");
        let register =
            |id: &str, role, parent| register_role(id, role, &ws_name, &folder, None, parent);
        let branch_gen = register(
            &branch,
            crate::Role::Custom,
            Some(ParentKey::Launch(branch.clone())),
        );
        let manager_gen = register(&manager, crate::Role::Manager, None);
        let discovery_gen = register(&discovery, crate::Role::Discovery, None);
        let maintainer_gen = register(&maintainer, crate::Role::Maintainer, None);
        let analyst_gen = register(
            &analyst,
            crate::Role::Analyst,
            Some(ParentKey::AnalyzeRound("freeze_round".to_string())),
        );
        let stage_analyst_gen = register(
            &stage_analyst,
            crate::Role::Analyst,
            Some(ParentKey::Ticket("freeze_ticket".to_string())),
        );
        let reviewer_gen = register(
            &reviewer,
            crate::Role::Reviewer,
            Some(ParentKey::Ticket("freeze_ticket".to_string())),
        );

        AGENT_REGISTRY.cancel_by_workspace_pause(&ws_name);

        let paused = |agent_id: &str| {
            AGENT_REGISTRY
                .list()
                .into_iter()
                .find(|handle| handle.agent_id == agent_id)
                .is_some_and(|handle| handle.paused)
        };
        assert!(
            paused(&branch),
            "a ticket-less branch is a writer and freezes"
        );
        assert!(
            paused(&stage_analyst) && paused(&reviewer),
            "the reading stages of a ticket stop on a pause even though they hold no folder"
        );
        assert!(paused(&maintainer), "the maintainer's pass stops");
        assert!(!paused(&manager), "the Manager's triage stays exempt");
        assert!(
            !paused(&discovery),
            "a discovery pass is reading: it runs on"
        );
        assert!(
            !paused(&analyst),
            "a separately launched analysis is reading: it runs on"
        );

        for (agent_id, generation) in [
            (&branch, branch_gen),
            (&manager, manager_gen),
            (&discovery, discovery_gen),
            (&maintainer, maintainer_gen),
            (&analyst, analyst_gen),
            (&stage_analyst, stage_analyst_gen),
            (&reviewer, reviewer_gen),
        ] {
            AGENT_REGISTRY.deregister(agent_id, generation);
        }
    }
}
