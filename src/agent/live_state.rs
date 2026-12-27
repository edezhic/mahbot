//! What a running agent is doing now: its live activity label, else the newest tool step of its
//! current turn from the in-memory transcript snapshot — the source the agent listing reads.

use crate::agent::registry::{AGENT_REGISTRY, AgentHandle};
use crate::session::ledger::{build_ledger, current_turn_entries, latest_tool_call};

/// The label for a live agent with no activity label and no step in its current turn yet.
pub(crate) const WORKING: &str = "working";

/// The live activity label for a running agent: its activity label, the newest live step's tool
/// name, else `working`.
pub(crate) fn action_label(handle: &AgentHandle) -> String {
    if let Some(activity) = &handle.activity {
        return activity.clone();
    }
    let Some(snapshot) = AGENT_REGISTRY.snapshot(&handle.agent_id) else {
        return WORKING.to_string();
    };
    let ledger = build_ledger(&snapshot.history);
    latest_tool_call(current_turn_entries(&ledger))
        .map_or_else(|| WORKING.to_string(), |call| call.tool.name.clone())
}
