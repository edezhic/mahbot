//! Global registry of running agents with cancellation support, plus in-flight non-agent
//! (single-shot utility) LLM calls — consolidation, research orchestration, joint-verdict synthesis
//! — which register on start and remove themselves through a RAII guard. Calls made inside an agent
//! run never register: agents are tracked separately in [`AGENT_REGISTRY`], and such a call shows
//! on the agent's card as an activity label ([`AgentRegistry::activity_started`]). The tracking is
//! purely observational. Every mutation that changes the live view calls
//! [`publish`](crate::runtime_events::publish) so the GUI re-renders.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::LazyLock;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::runtime_events::publish;
use crate::util::UnwrapPoison;
use crate::work_unit::WorkUnit;
use chrono::{DateTime, Utc};
use serde::Serialize;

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

/// Public handle returned by `list()` — serializable, no cancel_token exposed.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct AgentHandle {
    pub agent_id: String,
    pub role: String,
    /// The custom role's name when this run is one: the `custom` token alone tells the owner
    /// nothing.
    pub role_name: Option<String>,
    /// Filesystem path of the workspace, read only by [`cancel_by_role_and_workspace_path`].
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
    /// Whether a workspace-pause freeze was signalled: a frozen agent stops at its next round
    /// boundary, so its Sessions row stays in place.
    pub paused: bool,
}

/// The caller's identity for the warning row a tool makes about itself.
#[derive(Clone, Debug)]
pub(crate) struct AgentTracking {
    pub role: String,
    /// The ticket the run works on — empty when it has none.
    pub ticket: String,
}

/// A live conversation's note target: the workspace it runs in, read under the same registry
/// entry whose sink delivers the note.
#[derive(Clone)]
pub(crate) struct NoteTarget {
    pub role: String,
    pub workspace_name: String,
    pub workspace_path: String,
}

struct AgentEntry {
    generation: u64,
    handle: AgentHandle,
    /// Everything that can stop this run — the same handle the agent holds. See
    /// [`crate::stop::Stop`].
    stop: Arc<crate::stop::Stop>,
    /// Where a note reaches this run: the consumer loop's inbox or its queued sender. Carried on
    /// the entry so the managed-workspace check and the delivery use the same live run.
    note_sink: Option<crate::agent::message_router::NoteSink>,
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

#[derive(Default)]
pub struct AgentRegistry {
    inner: Mutex<HashMap<String, AgentEntry>>,
}

impl AgentRegistry {
    /// Register an agent entry and return the generation counter.
    ///
    /// Used by [`crate::Agent::new`], where [`crate::Agent::drop`] deregisters instead of a guard.
    #[expect(clippy::too_many_arguments)] // one positional argument per fact
    pub(crate) fn register(
        &self,
        agent_id: String,
        role: String,
        role_name: Option<String>,
        ws: &crate::Workspace,
        stop: Arc<crate::stop::Stop>,
        work: WorkUnit,
        note_sink: Option<crate::agent::message_router::NoteSink>,
    ) -> u64 {
        let generation = NEXT_ENTRY_GENERATION.fetch_add(1, Ordering::Relaxed);
        let handle = AgentHandle {
            agent_id: agent_id.clone(),
            role,
            role_name,
            workspace_path: ws.path.clone(),
            workspace_name: ws.name.clone(),
            work,
            started_at: Utc::now(),
            generation,
            activity: None,
            paused: false,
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
                note_sink,
                activity: None,
            },
        );
        publish();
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
                publish();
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
            publish();
        }
    }

    /// Cancel a specific agent by agent_id. Prefer the `cancel_by_*` predicates, which match on a
    /// stable key instead of bypassing the generation safety check.
    fn cancel(&self, agent_id: &str) {
        let mut map = self.inner.lock().unwrap_poison();
        if let Some(entry) = map.remove(agent_id) {
            entry.stop.fire(crate::stop::StopReason::Cancelled);
            publish();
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
        self.cancel_matching(|entry| entry.handle.work.ticket_id() == Some(ticket_id));
    }

    /// Attach the note sink for the live entry under `agent_id`, if one is running. Used by the
    /// router when a conversation is registered before its agent exists.
    pub(crate) fn attach_note_sink(
        &self,
        agent_id: &str,
        sink: crate::agent::message_router::NoteSink,
    ) {
        let mut map = self.inner.lock().unwrap_poison();
        if let Some(entry) = map.get_mut(agent_id) {
            entry.note_sink = Some(sink);
        }
    }

    /// Route a note into the live conversation's own sink under one registry lookup: the entry's
    /// workspace guard and `build` run together on the same live entry, with no replacement between
    /// the decision and the delivery. `Ok(false)` when nothing is running or the conversation
    /// cannot be named; a builder's refusal propagates.
    pub(crate) fn route_note(
        &self,
        agent_id: &str,
        build: impl FnOnce(
            &NoteTarget,
        ) -> anyhow::Result<Option<crate::agent::message_router::AgentJob>>,
    ) -> anyhow::Result<bool> {
        let map = self.inner.lock().unwrap_poison();
        let Some(entry) = map.get(agent_id) else {
            return Ok(false);
        };
        let Some(sink) = entry.note_sink.as_ref() else {
            return Ok(false);
        };
        let target = NoteTarget {
            role: entry.handle.role.clone(),
            workspace_name: entry.handle.workspace_name.clone(),
            workspace_path: entry.handle.workspace_path.clone(),
        };
        let Some(job) = build(&target)? else {
            return Ok(false);
        };
        Ok(sink.send(job))
    }

    /// Live runs the pause of `workspace` covers: the managed workspace the run's folder lies in
    /// resolves to its name, exactly as [`crate::launch::paused`] reads it. The managed list is
    /// read once for the whole pause; a store read fault falls back to path containment so a
    /// subdirectory run is still stopped.
    async fn pause_targets(&self, workspace: &crate::Workspace) -> Vec<(String, u64)> {
        let handles: Vec<(String, u64, String, String)> = {
            let map = self.inner.lock().unwrap_poison();
            map.values()
                .map(|entry| {
                    (
                        entry.handle.agent_id.clone(),
                        entry.generation,
                        entry.handle.workspace_name.clone(),
                        entry.handle.workspace_path.clone(),
                    )
                })
                .collect()
        };
        let managed = crate::launch::managed_workspaces().await;
        let workspace_path = crate::stored_workspace_path(std::path::Path::new(&workspace.path));
        let mut targets = Vec::new();
        for (agent_id, generation, name, path) in handles {
            let covered = if let Ok(managed) = &managed {
                crate::launch::pause_name_in(managed, &name, std::path::Path::new(&path))
                    == workspace.name
            } else {
                let handle_path = crate::stored_workspace_path(std::path::Path::new(&path));
                name == workspace.name
                    || handle_path == workspace_path
                    || crate::util::is_within(&handle_path, &workspace_path)
            };
            if covered {
                targets.push((agent_id, generation));
            }
        }
        targets
    }

    /// Cancel every agent a pause stops in `workspace_name` as a workspace-pause (strict freeze):
    /// sets the pause-stop flag WITHOUT firing its cancel token, so the current round finishes and
    /// the run stops cooperatively at the next round boundary. The flag lets the failure classifier
    /// treat a frozen run as a FREEZE (leave the ticket for unpause), not a failure.
    ///
    /// A freeze stops every ticket round, reading ones included; reading outside a ticket never
    /// stops, and the Manager's triage is exempt because the pause notice has to be deliverable.
    pub async fn cancel_by_workspace_pause(&self, workspace: &crate::Workspace) {
        let targets = self.pause_targets(workspace).await;
        let mut changed = false;
        {
            let map = self.inner.lock().unwrap_poison();
            for entry in map.values() {
                if targets
                    .iter()
                    .any(|(id, g)| *id == entry.handle.agent_id && *g == entry.generation)
                    && stops_on_pause(&entry.handle)
                {
                    changed |= entry.stop.fire(crate::stop::StopReason::Paused);
                }
            }
        }
        // No token fired: each agent stops at the next round boundary. The publish lets a live view
        // show the freeze.
        if changed {
            publish();
        }
    }

    /// Clear the pause-stop flag for every agent in a workspace, so an agent mid-round when the
    /// pause fired does not bail "frozen" after the resume.
    pub async fn clear_workspace_pause(&self, workspace: &crate::Workspace) {
        let targets = self.pause_targets(workspace).await;
        let mut changed = false;
        {
            let map = self.inner.lock().unwrap_poison();
            for entry in map.values() {
                if targets
                    .iter()
                    .any(|(id, g)| *id == entry.handle.agent_id && *g == entry.generation)
                {
                    changed |= entry.stop.clear_pause();
                }
            }
        }
        if changed {
            publish();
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
    pub(crate) fn cancel_by_work(&self, work: &WorkUnit) {
        let work = work.clone();
        self.cancel_matching(move |entry| entry.handle.work == work);
    }

    #[must_use]
    pub(crate) fn list(&self) -> Vec<AgentHandle> {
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
            publish();
        }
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

/// Whether a workspace freeze stops this run — [`crate::work_unit::stops_on_pause`] of a registry
/// entry.
fn stops_on_pause(agent: &AgentHandle) -> bool {
    crate::work_unit::stops_on_pause(&agent.work, &agent.role)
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
    /// The DIRECT PARENT INVOCATION this call belongs to; `None` means unattributable.
    pub work: Option<WorkUnit>,
    /// True for a whole-operation lifetime guard, which renders as a run-lifetime indicator.
    pub run_lifetime: bool,
}

#[derive(Default)]
pub(crate) struct NonAgentCallRegistry {
    inner: Mutex<HashMap<u64, NonAgentCallHandle>>,
}

impl NonAgentCallRegistry {
    /// Register an in-flight non-agent LLM call and return the RAII guard that removes it on drop.
    /// `work` attaches it to its DIRECT PARENT INVOCATION; `run_lifetime` marks whole-operation
    /// guards.
    pub fn register(
        &'static self,
        kind: &'static str,
        workspace: &str,
        work: Option<WorkUnit>,
        run_lifetime: bool,
    ) -> NonAgentCallGuard {
        let id = NEXT_ENTRY_ID.fetch_add(1, Ordering::Relaxed);
        self.inner.lock().unwrap_poison().insert(
            id,
            NonAgentCallHandle {
                kind,
                workspace: workspace.to_string(),
                started_at: Utc::now(),
                work,
                run_lifetime,
            },
        );
        publish();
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
    pub fn remove_by_work(&self, work: &WorkUnit) {
        let work = work.clone();
        let mut map = self.inner.lock().unwrap_poison();
        let before = map.len();
        map.retain(|_, h| h.work.as_ref() != Some(&work));
        if map.len() != before {
            publish();
        }
    }

    /// Remove a single in-flight call by id — the guard drop's sole removal point.
    fn remove_one(&self, id: u64) {
        let removed = self.inner.lock().unwrap_poison().remove(&id).is_some();
        if removed {
            publish();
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
        crate::util::test::register_running_agent(
            agent_id,
            crate::Role::Analyst,
            &ws,
            WorkUnit::Turn,
        )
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
    fn cancel_by_work_cancels_matching_agents_only() {
        let a1 = format!("cancel_parent_a1_{}", crate::generate_suffix());
        let a2 = format!("cancel_parent_a2_{}", crate::generate_suffix());
        let b1 = format!("cancel_parent_b1_{}", crate::generate_suffix());
        let ws = crate::Workspace {
            name: "ws_cancel_parent".to_string(),
            path: "/tmp/ws_cancel_parent".to_string(),
            ..Default::default()
        };
        let register_with_work = |agent_id: &str, work: WorkUnit| {
            crate::util::test::register_running_agent(agent_id, crate::Role::Analyst, &ws, work)
        };
        let gen_a1 = register_with_work(&a1, WorkUnit::research("runA", ""));
        let gen_a2 = register_with_work(&a2, WorkUnit::research("runA", ""));
        let gen_b = register_with_work(&b1, WorkUnit::research("runB", ""));

        AGENT_REGISTRY.cancel_by_work(&WorkUnit::research("runA", ""));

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
            b.work,
            WorkUnit::research("runB", ""),
            "runB agent keeps its work descriptor"
        );
        AGENT_REGISTRY.deregister(&b1, gen_b);
        let _ = (gen_a1, gen_a2);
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
            &ws,
            std::sync::Arc::clone(&stop),
            WorkUnit::Turn,
            None,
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
    fn remove_by_work_removes_matching_calls_only() {
        let run_a1 = NON_AGENT_CALLS.register(
            "consolidate",
            "ws1",
            Some(WorkUnit::research("runA", "")),
            false,
        );
        let run_a2 = NON_AGENT_CALLS.register(
            "synthesis",
            "ws1",
            Some(WorkUnit::research("runA", "")),
            false,
        );
        let run_b = NON_AGENT_CALLS.register(
            "synthesize",
            "ws1",
            Some(WorkUnit::research("runB", "")),
            false,
        );

        NON_AGENT_CALLS.remove_by_work(&WorkUnit::research("runA", ""));

        let handles = NON_AGENT_CALLS.list();
        assert!(
            !handles
                .iter()
                .any(|h| h.work == Some(WorkUnit::research("runA", ""))),
            "runA calls removed from the live list"
        );
        assert!(
            handles
                .iter()
                .any(|h| h.work == Some(WorkUnit::research("runB", ""))),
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
        work: WorkUnit,
    ) -> u64 {
        let ws = crate::Workspace {
            name: ws_name.to_string(),
            path: ws_path.to_string(),
            ..Default::default()
        };
        crate::util::test::register_running_agent(agent_id, role, &ws, work)
    }

    /// A pause reaches a run in a subdirectory of the managed workspace and its clear releases it
    /// again, both by the same containment the launch pause reads.
    #[tokio::test]
    async fn a_pause_and_its_clear_reach_a_subdirectory_run() {
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let dir = tempfile::TempDir::new().unwrap();
        let canonical = crate::stored_workspace_path(dir.path())
            .to_string_lossy()
            .to_string();
        let managed = crate::util::test::create_test_workspace(
            &canonical,
            &format!("registry_pause_ws_{}", crate::generate_suffix()),
        )
        .await;
        let nested = std::path::Path::new(&managed.path).join("sub");
        std::fs::create_dir_all(&nested).unwrap();
        let sub = crate::stored_workspace_path(&nested)
            .to_string_lossy()
            .to_string();
        let agent = format!("subdir_pause_{}", crate::generate_suffix());
        let generation = register_role(
            &agent,
            crate::Role::Custom,
            &sub,
            &sub,
            WorkUnit::launch(agent.clone()),
        );
        let paused = || {
            AGENT_REGISTRY
                .list()
                .into_iter()
                .find(|handle| handle.agent_id == agent)
                .is_some_and(|handle| handle.paused)
        };

        AGENT_REGISTRY.cancel_by_workspace_pause(&managed).await;
        assert!(
            paused(),
            "a run in the managed workspace's subdirectory freezes"
        );
        AGENT_REGISTRY.clear_workspace_pause(&managed).await;
        assert!(
            !paused(),
            "resuming the managed workspace clears the subdirectory run's pause"
        );
        AGENT_REGISTRY.deregister(&agent, generation);
    }

    /// A freeze reaches every round a ticket holds and a branch started without one; the Manager's
    /// triage is exempt, because the notice explaining the pause must be delivered.
    #[tokio::test]
    async fn a_pause_reaches_every_ticket_round_and_no_free_reader() {
        crate::util::test::init_management_test_stores().await;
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
        let register = |id: &str, role, work| register_role(id, role, &ws_name, &folder, work);
        let branch_gen = register(
            &branch,
            crate::Role::Custom,
            WorkUnit::launch(branch.clone()),
        );
        let manager_gen = register(&manager, crate::Role::Manager, WorkUnit::Turn);
        let discovery_gen = register(&discovery, crate::Role::Discovery, WorkUnit::Turn);
        let maintainer_gen = register(&maintainer, crate::Role::Maintainer, WorkUnit::Turn);
        let analyst_gen = register(
            &analyst,
            crate::Role::Analyst,
            WorkUnit::analyze_round("freeze_round", ""),
        );
        let stage_analyst_gen = register(
            &stage_analyst,
            crate::Role::Analyst,
            WorkUnit::ticket_of("freeze_ticket"),
        );
        let reviewer_gen = register(
            &reviewer,
            crate::Role::Reviewer,
            WorkUnit::ticket_of("freeze_ticket"),
        );

        AGENT_REGISTRY
            .cancel_by_workspace_pause(&crate::workspace::test_ws_named(&folder, &ws_name))
            .await;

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
            "the reading stages of a ticket stop on a pause too"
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
