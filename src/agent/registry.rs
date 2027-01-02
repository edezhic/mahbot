//! Global registry of live agent runs with cancellation support and their transcript snapshots,
//! plus a liveness marker for in-flight non-agent (single-shot utility) LLM calls —
//! consolidation, research orchestration, joint-verdict synthesis — which register on start and
//! remove themselves through a RAII guard. Calls made inside an agent run never register: agents
//! are tracked separately in [`AGENT_REGISTRY`], and such a call shows on the agent's card as an
//! activity label ([`AgentRegistry::activity_started`]). Every mutation that changes the live view
//! or a transcript snapshot calls [`publish_active_agents`] so the GUI and active-agents
//! subscribers re-render.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::LazyLock;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::runtime_events::publish_active_agents;
use crate::session::TranscriptSnapshot;
use crate::util::UnwrapPoison;
use crate::work_unit::WorkUnit;
use arc_swap::ArcSwap;
use chrono::{DateTime, Utc};

/// Monotonically increasing generation counter, so [`deregister`](AgentRegistry::deregister) can
/// detect stale entries left by a replacement agent under the same `agent_id`.
static NEXT_ENTRY_GENERATION: AtomicU64 = AtomicU64::new(1);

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

/// Public handle returned by `list()` — no cancel_token exposed.
#[derive(Clone, Debug)]
pub(crate) struct AgentHandle {
    pub agent_id: String,
    pub role: String,
    /// The custom role's name when this run is one: the `custom` token alone tells the owner
    /// nothing.
    pub role_name: Option<String>,
    /// The owning account (the admin or a guest): the marker rule keys on it.
    pub account: String,
    /// Filesystem path of the workspace the run works in.
    pub workspace_path: String,
    /// Workspace NAME — the identifier the board database and the dashboard use.
    pub workspace_name: String,
    /// The DIRECT PARENT INVOCATION this run belongs to, with its label and ticket snapshot.
    pub work: WorkUnit,
    pub started_at: DateTime<Utc>,
    /// Registry generation, so the page's expanded state never survives a recycled `agent_id`.
    pub generation: u64,
    /// Live activity label for non-tool LLM phases, taken at `list()` time.
    pub activity: Option<String>,
    /// When the live activity label was set — the label's own freshness.
    pub activity_since: Option<DateTime<Utc>>,
    /// When the current round — its model call plus any tool execution — began, if one is in
    /// progress.
    pub round_started_at: Option<DateTime<Utc>>,
    /// The tool executing right now in the current round, if one is.
    pub running_tool: Option<String>,
}

/// The caller's identity for the warning row a tool makes about itself.
#[derive(Clone, Debug)]
pub(crate) struct AgentTracking {
    pub role: String,
    /// The ticket the run works on — empty when it has none.
    pub ticket: String,
}

/// One agent id's registry entry. A cancelled or shut-down run leaves the live roster at once
/// (`live` becomes `None`) while the entry stays to carry its transcript snapshot until the agent
/// drops and calls [`AgentRegistry::deregister`].
struct AgentEntry {
    generation: u64,
    /// The live run; `None` for a retained transcript-only entry, which every liveness consumer
    /// ignores.
    live: Option<LiveRun>,
    /// The lock-free holder the run's `Session` publishes into; `None` once a swept conversation's
    /// snapshot was forgotten ([`AgentRegistry::forget`]).
    transcript: Option<Arc<ArcSwap<TranscriptSnapshot>>>,
}

/// The live handle of a running agent.
struct LiveRun {
    handle: AgentHandle,
    /// The run's cancel handle — the same handle the agent holds. See [`crate::stop::Stop`].
    stop: Arc<crate::stop::Stop>,
    /// Wakes the run's waiting turn so it re-checks the store's pause state promptly.
    wake: Arc<tokio::sync::Notify>,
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

#[derive(Default)]
pub struct AgentRegistry {
    inner: Mutex<HashMap<String, AgentEntry>>,
}

impl AgentRegistry {
    /// Register an agent entry with a fresh transcript holder and return the generation counter
    /// and the holder. Replacing an agent under the same id cancels the old run and replaces its
    /// holder.
    ///
    /// Used by [`crate::Agent::new`], where [`crate::Agent::drop`] deregisters instead of a guard.
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn register(
        &self,
        agent_id: String,
        role: String,
        role_name: Option<String>,
        account: String,
        ws: &crate::Workspace,
        stop: Arc<crate::stop::Stop>,
        work: WorkUnit,
        wake: Arc<tokio::sync::Notify>,
    ) -> (u64, Arc<ArcSwap<TranscriptSnapshot>>) {
        let generation = NEXT_ENTRY_GENERATION.fetch_add(1, Ordering::Relaxed);
        let handle = AgentHandle {
            agent_id: agent_id.clone(),
            role,
            role_name,
            account,
            workspace_path: ws.path.clone(),
            workspace_name: ws.name.clone(),
            work,
            started_at: Utc::now(),
            generation,
            activity: None,
            activity_since: None,
            round_started_at: None,
            running_tool: None,
        };
        let transcript = Arc::new(ArcSwap::from_pointee(TranscriptSnapshot::default()));
        let replaced_stop = {
            let mut map = self.inner.lock().unwrap_poison();
            // Replacing an old agent cancels the old token — the new agent is a replacement.
            let replaced_stop = map
                .remove(&agent_id)
                .and_then(|old| old.live)
                .map(|old_run| old_run.stop);
            map.insert(
                agent_id,
                AgentEntry {
                    generation,
                    live: Some(LiveRun { handle, stop, wake }),
                    transcript: Some(transcript.clone()),
                },
            );
            replaced_stop
        };
        publish_active_agents();
        if let Some(stop) = replaced_stop {
            stop.fire(crate::stop::StopReason::Cancelled);
        }
        (generation, transcript)
    }

    /// Run `act` on the generation's live run and publish; no-op when the generation no longer
    /// matches or the entry is retained-only. `act` runs under the registry lock, so it must not
    /// re-enter `AgentRegistry`.
    fn update_live(&self, agent_id: &str, generation: u64, act: impl FnOnce(&mut LiveRun)) {
        let mut map = self.inner.lock().unwrap_poison();
        if let Some(run) = map
            .get_mut(agent_id)
            .filter(|entry| entry.generation == generation)
            .and_then(|entry| entry.live.as_mut())
        {
            act(run);
            publish_active_agents();
        }
    }

    /// Register a live activity label on a running agent's card. The returned guard clears it on
    /// drop, generation-gated both ways, so a stale guard cannot touch a replacement agent.
    pub(crate) fn activity_started(
        &self,
        agent_id: &str,
        generation: u64,
        label: &str,
    ) -> ActivityGuard<'_> {
        self.update_live(agent_id, generation, |run| {
            run.handle.activity = Some(label.to_string());
            run.handle.activity_since = Some(Utc::now());
        });
        ActivityGuard {
            registry: self,
            agent_id: agent_id.to_string(),
            generation,
        }
    }

    /// Clear the entry's live activity label; no-op when the generation no longer matches.
    fn activity_finished(&self, agent_id: &str, generation: u64) {
        self.update_live(agent_id, generation, |run| {
            run.handle.activity = None;
            run.handle.activity_since = None;
        });
    }

    /// Mark the start of the agent's current round, whose model call begins now.
    pub(crate) fn round_started(&self, agent_id: &str, generation: u64) {
        self.update_live(agent_id, generation, |run| {
            run.handle.round_started_at = Some(Utc::now());
            run.handle.running_tool = None;
        });
    }

    /// Mark `tool` as executing in the current round.
    pub(crate) fn round_tool_started(&self, agent_id: &str, generation: u64, tool: &str) {
        self.update_live(agent_id, generation, |run| {
            run.handle.running_tool = Some(tool.to_string());
        });
    }

    /// Clear the executing tool once the round's tools have finished.
    pub(crate) fn round_tool_finished(&self, agent_id: &str, generation: u64) {
        self.update_live(agent_id, generation, |run| {
            run.handle.running_tool = None;
        });
    }

    /// Clear the current round — a turn end leaves no round in progress.
    pub(crate) fn round_finished(&self, agent_id: &str, generation: u64) {
        self.update_live(agent_id, generation, |run| {
            run.handle.round_started_at = None;
            run.handle.running_tool = None;
        });
    }

    /// Stop the run registered under `agent_id` for a caller that names one conversation rather
    /// than a stable predicate (a branch stop). The stop is cooperative: the run finishes the
    /// model or tool call it is in and stops at the next boundary, never mid-call.
    ///
    /// The run leaves the live roster at once; its entry stays to keep the transcript snapshot
    /// readable until the agent drops. The stop is fired after releasing the registry lock so a
    /// cancellation cannot re-enter `AgentRegistry` while it is held.
    pub fn cancel_by_agent_id(&self, agent_id: &str) -> bool {
        self.cancel_matching(|handle| handle.agent_id == agent_id)
    }

    /// Take the stops of every live run matching `predicate` under one lock, publishing when any
    /// was taken. `predicate` runs under the registry lock, so it must not re-enter
    /// `AgentRegistry`; the caller fires the returned stops after this returns — a stop must never
    /// fire while the registry lock is held, or a cancellation re-entering the registry deadlocks.
    fn take_stops(
        &self,
        mut predicate: impl FnMut(&AgentHandle) -> bool,
    ) -> Vec<Arc<crate::stop::Stop>> {
        let stops: Vec<Arc<crate::stop::Stop>> = {
            let mut map = self.inner.lock().unwrap_poison();
            map.values_mut()
                .filter_map(|entry| {
                    let run = entry.live.as_ref()?;
                    if !predicate(&run.handle) {
                        return None;
                    }
                    entry.live.take().map(|run| run.stop)
                })
                .collect()
        };
        if !stops.is_empty() {
            publish_active_agents();
        }
        stops
    }

    /// Cancel every live run matching `predicate`. Follows the take-under-lock, fire-outside rule
    /// of [`Self::take_stops`]. Returns whether at least one live run was taken (not
    /// [`crate::stop::Stop::fire`]'s bool).
    fn cancel_matching(&self, predicate: impl FnMut(&AgentHandle) -> bool) -> bool {
        let stops = self.take_stops(predicate);
        for stop in &stops {
            stop.fire(crate::stop::StopReason::Cancelled);
        }
        !stops.is_empty()
    }

    /// Cancel all agents running for a `ticket_id` — used on ticket phase transitions.
    pub fn cancel_by_ticket_id(&self, ticket_id: &str) {
        self.cancel_matching(|handle| handle.work.ticket_id() == Some(ticket_id));
    }

    /// Live runs the pause of `workspace` covers: the run's workspace name matches, or its folder
    /// lies inside the workspace's path.
    fn pause_targets(&self, workspace: &crate::Workspace) -> Vec<(String, u64)> {
        let handles: Vec<(String, u64, String, String)> = {
            let map = self.inner.lock().unwrap_poison();
            map.values()
                .filter_map(|entry| entry.live.as_ref())
                .map(|run| {
                    (
                        run.handle.agent_id.clone(),
                        run.handle.generation,
                        run.handle.workspace_name.clone(),
                        run.handle.workspace_path.clone(),
                    )
                })
                .collect()
        };
        let workspace_path = crate::stored_workspace_path(std::path::Path::new(&workspace.path));
        let mut targets = Vec::new();
        for (agent_id, generation, name, path) in handles {
            let handle_path = crate::stored_workspace_path(std::path::Path::new(&path));
            let covered =
                name == workspace.name || crate::util::is_within(&handle_path, &workspace_path);
            if covered {
                targets.push((agent_id, generation));
            }
        }
        targets
    }

    /// Wake every live run the pause of `workspace` covers so a waiting turn re-checks the store's
    /// pause state promptly. Pause state is read from the store, so no run is modified and no
    /// publish is needed; firing when the workspace is already paused is harmless.
    pub fn signal_workspace_pause(&self, workspace: &crate::Workspace) {
        let targets = self.pause_targets(workspace);
        let wakes: Vec<Arc<tokio::sync::Notify>> = {
            let map = self.inner.lock().unwrap_poison();
            map.values()
                .filter_map(|entry| entry.live.as_ref())
                .filter(|run| {
                    targets
                        .iter()
                        .any(|(id, g)| *id == run.handle.agent_id && *g == run.handle.generation)
                })
                .map(|run| Arc::clone(&run.wake))
                .collect()
        };
        for wake in wakes {
            wake.notify_one();
        }
    }

    /// Cancel all agents running for a role within a workspace path.
    pub fn cancel_by_role_and_workspace_path(&self, role: &str, ws_path: &str) {
        self.cancel_matching(|handle| handle.role == role && handle.workspace_path == ws_path);
    }

    /// The live roster: cancelled or shut-down runs that only retain a transcript are not listed.
    #[must_use]
    pub(crate) fn list(&self) -> Vec<AgentHandle> {
        self.inner
            .lock()
            .unwrap_poison()
            .values()
            .filter_map(|entry| entry.live.as_ref())
            .map(|run| run.handle.clone())
            .collect()
    }

    /// Whether a live run is registered under `agent_id`; a retained transcript-only entry is not
    /// live.
    #[must_use]
    pub fn contains(&self, agent_id: &str) -> bool {
        self.inner
            .lock()
            .unwrap_poison()
            .get(agent_id)
            .is_some_and(|entry| entry.live.is_some())
    }

    /// The current transcript snapshot for `agent_id`, live or retained, if registered — an owned
    /// `Arc` the caller can hold across an `.await`.
    #[must_use]
    pub(crate) fn snapshot(&self, agent_id: &str) -> Option<Arc<TranscriptSnapshot>> {
        let holder = self
            .inner
            .lock()
            .unwrap_poison()
            .get(agent_id)?
            .transcript
            .clone()?;
        Some(holder.load_full())
    }

    /// Drop the transcript holder `agent_id` left behind, whichever generation it belongs to: a
    /// swept conversation's snapshot has no run to deregister it, and a dead branch must not
    /// surface a transcript of a session that no longer exists. A live run keeps its entry; a
    /// retained-only entry goes entirely.
    pub(crate) fn forget(&self, agent_id: &str) {
        let mut map = self.inner.lock().unwrap_poison();
        let Some(entry) = map.get_mut(agent_id) else {
            return;
        };
        entry.transcript = None;
        if entry.live.is_none() {
            map.remove(agent_id);
        }
        publish_active_agents();
    }

    /// Cancel all running agents and clear the live roster; each entry keeps its transcript
    /// snapshot until the agent drops. Used during daemon shutdown.
    pub fn shutdown_all(&self) {
        for stop in self.take_stops(|_| true) {
            stop.force_cancel();
        }
    }

    /// Remove an entry only if its generation still matches: the agent's drop removes both its
    /// live run and its transcript holder.
    pub fn deregister(&self, agent_id: &str, generation: u64) {
        let mut map = self.inner.lock().unwrap_poison();
        if map
            .get(agent_id)
            .is_some_and(|entry| entry.generation == generation)
        {
            map.remove(agent_id);
            publish_active_agents();
        }
    }
}

/// RAII guard: clears the agent's live activity label on drop, generation-gated both ways.
pub(crate) struct ActivityGuard<'a> {
    registry: &'a AgentRegistry,
    agent_id: String,
    generation: u64,
}

impl Drop for ActivityGuard<'_> {
    fn drop(&mut self) {
        self.registry
            .activity_finished(&self.agent_id, self.generation);
    }
}

pub static AGENT_REGISTRY: LazyLock<AgentRegistry> = LazyLock::new(AgentRegistry::default);

/// Monotonically increasing entry id — a guard removes its own entry on drop.
static NEXT_ENTRY_ID: AtomicU64 = AtomicU64::new(1);

/// In-flight non-agent (single-shot utility) LLM calls. A liveness marker only: the drain and
/// busy checks wait for it to empty; the Agents page lists live agents alone.
#[derive(Default)]
pub(crate) struct NonAgentCallRegistry {
    inner: Mutex<HashSet<u64>>,
}

impl NonAgentCallRegistry {
    /// Register an in-flight non-agent LLM call and return the RAII guard that removes it on drop.
    pub fn register(&'static self) -> NonAgentCallGuard {
        let id = NEXT_ENTRY_ID.fetch_add(1, Ordering::Relaxed);
        self.inner.lock().unwrap_poison().insert(id);
        NonAgentCallGuard { id, registry: self }
    }

    /// Whether any non-agent call is in flight.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.inner.lock().unwrap_poison().is_empty()
    }

    /// Remove a single in-flight call by id — the guard drop's sole removal point.
    fn remove_one(&self, id: u64) {
        self.inner.lock().unwrap_poison().remove(&id);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn test_workspace() -> crate::Workspace {
        crate::workspace::test_ws_named("/tmp/registry-test-ws", "registry-test-ws")
    }

    fn register_one(registry: &AgentRegistry, id: &str) -> (u64, Arc<crate::stop::Stop>) {
        let stop = Arc::new(crate::stop::Stop::default());
        let (generation, _transcript) = registry.register(
            id.to_string(),
            "worker".to_string(),
            None,
            crate::users::ADMIN_USER_NAME.to_string(),
            &test_workspace(),
            Arc::clone(&stop),
            WorkUnit::Turn,
            Arc::new(tokio::sync::Notify::new()),
        );
        (generation, stop)
    }

    #[test]
    fn register_makes_the_agent_live_and_deregister_removes_it() {
        let registry = AgentRegistry::default();
        let (generation, _stop) = register_one(&registry, "reg-live");
        assert!(registry.contains("reg-live"));
        let listed = registry.list();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].agent_id, "reg-live");
        assert_eq!(listed[0].generation, generation);
        assert!(registry.snapshot("reg-live").is_some());

        registry.deregister("reg-live", generation);
        assert!(!registry.contains("reg-live"));
        assert!(registry.list().is_empty());
        assert!(registry.snapshot("reg-live").is_none());
    }

    #[test]
    fn deregister_with_a_stale_generation_keeps_the_replacement() {
        let registry = AgentRegistry::default();
        let (old_generation, _old_stop) = register_one(&registry, "reg-replaced");
        let (new_generation, _new_stop) = register_one(&registry, "reg-replaced");
        assert_ne!(old_generation, new_generation);

        registry.deregister("reg-replaced", old_generation);
        assert!(registry.contains("reg-replaced"));
        assert_eq!(registry.list()[0].generation, new_generation);
    }

    #[test]
    fn replacing_a_live_agent_cancels_the_old_stop() {
        let registry = AgentRegistry::default();
        let (_, old_stop) = register_one(&registry, "reg-cancel-old");
        let (_, new_stop) = register_one(&registry, "reg-cancel-old");
        assert!(old_stop.is_fired(crate::stop::StopReason::Cancelled));
        assert!(!new_stop.is_fired(crate::stop::StopReason::Cancelled));
    }

    #[test]
    fn activity_guard_sets_the_label_and_clears_it_on_drop() {
        let registry = AgentRegistry::default();
        let (generation, _stop) = register_one(&registry, "reg-activity");
        {
            let _guard = registry.activity_started("reg-activity", generation, "thinking");
            assert_eq!(registry.list()[0].activity.as_deref(), Some("thinking"));
        }
        assert!(registry.list()[0].activity.is_none());
    }

    #[test]
    fn a_stale_activity_guard_leaves_the_replacement_untouched() {
        let registry = AgentRegistry::default();
        let (old_generation, _stop) = register_one(&registry, "reg-stale-activity");
        let (new_generation, _new_stop) = register_one(&registry, "reg-stale-activity");
        let _stale = registry.activity_started("reg-stale-activity", old_generation, "stale");
        let _live = registry.activity_started("reg-stale-activity", new_generation, "live");
        assert_eq!(registry.list()[0].activity.as_deref(), Some("live"));
    }

    #[test]
    fn round_state_tracks_the_running_tool_and_clears_on_finish() {
        let registry = AgentRegistry::default();
        let (generation, _stop) = register_one(&registry, "reg-round");
        registry.round_started("reg-round", generation);
        let listed = registry.list();
        assert!(listed[0].round_started_at.is_some());
        assert!(listed[0].running_tool.is_none());

        registry.round_tool_started("reg-round", generation, "shell");
        let listed = registry.list();
        assert_eq!(listed[0].running_tool.as_deref(), Some("shell"));
        assert!(listed[0].round_started_at.is_some());

        registry.round_tool_finished("reg-round", generation);
        let listed = registry.list();
        assert!(listed[0].running_tool.is_none());
        assert!(listed[0].round_started_at.is_some());

        registry.round_finished("reg-round", generation);
        let listed = registry.list();
        assert!(listed[0].round_started_at.is_none());
        assert!(listed[0].running_tool.is_none());
    }

    #[test]
    fn cancel_by_agent_id_cancels_a_registered_agent_and_ignores_an_unknown_id() {
        let registry = AgentRegistry::default();
        assert!(!registry.cancel_by_agent_id("reg-missing"));
        let (_, stop) = register_one(&registry, "reg-cancel");
        assert!(registry.cancel_by_agent_id("reg-cancel"));
        assert!(stop.is_fired(crate::stop::StopReason::Cancelled));
        assert!(
            !registry.contains("reg-cancel"),
            "the live run is taken out of the roster"
        );
        assert!(
            !registry.cancel_by_agent_id("reg-cancel"),
            "a second cancel finds nothing"
        );
    }

    #[test]
    fn forget_drops_the_transcript_holder_and_a_retained_entry() {
        let registry = AgentRegistry::default();
        let (_, _stop) = register_one(&registry, "reg-forget");
        assert!(registry.cancel_by_agent_id("reg-forget"));
        assert!(registry.snapshot("reg-forget").is_some());
        registry.forget("reg-forget");
        assert!(registry.snapshot("reg-forget").is_none());
        assert!(!registry.contains("reg-forget"));
    }

    #[test]
    fn non_agent_call_guard_registers_and_removes_itself() {
        let registry: &'static NonAgentCallRegistry =
            Box::leak(Box::new(NonAgentCallRegistry::default()));
        assert!(registry.is_empty());
        {
            let _guard = registry.register();
            assert!(!registry.is_empty());
        }
        assert!(registry.is_empty());
    }

    #[tokio::test]
    async fn signal_workspace_pause_wakes_only_covered_runs() {
        let registry = AgentRegistry::default();
        let covered_wake = Arc::new(tokio::sync::Notify::new());
        let other_wake = Arc::new(tokio::sync::Notify::new());
        let stop = || Arc::new(crate::stop::Stop::default());
        let (covered_gen, _) = registry.register(
            "covered".to_string(),
            "worker".to_string(),
            None,
            crate::users::ADMIN_USER_NAME.to_string(),
            &test_workspace(),
            stop(),
            WorkUnit::Turn,
            Arc::clone(&covered_wake),
        );
        let (other_gen, _) = registry.register(
            "other".to_string(),
            "worker".to_string(),
            None,
            crate::users::ADMIN_USER_NAME.to_string(),
            &crate::workspace::test_ws_named("/tmp/registry-other-ws", "registry-other-ws"),
            stop(),
            WorkUnit::Turn,
            Arc::clone(&other_wake),
        );

        registry.signal_workspace_pause(&test_workspace());

        assert!(
            tokio::time::timeout(
                std::time::Duration::from_millis(50),
                covered_wake.notified()
            )
            .await
            .is_ok(),
            "a covered run's wake is notified"
        );
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(20), other_wake.notified())
                .await
                .is_err(),
            "another workspace's run is not notified"
        );
        registry.deregister("covered", covered_gen);
        registry.deregister("other", other_gen);
    }
}
