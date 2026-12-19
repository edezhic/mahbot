//! What a running agent is doing now: its live activity label, else the newest tool step of its
//! current turn from the in-memory transcript snapshot — the source the Running Agents page reads.

use chrono::{DateTime, Utc};

use crate::agent::registry::{AGENT_REGISTRY, AgentHandle};
use crate::session::ledger::{build_ledger, current_turn_entries, latest_tool_call};

/// The label for a live agent with no activity label and no step in its current turn yet.
const WORKING: &str = "working";

/// A running agent's live state: a short action label and when it was last updated.
pub(crate) struct LiveState {
    /// The live activity label, the newest live step's tool name, else `working`.
    pub action: String,
    /// When the action was last updated: the activity label's start, or the snapshot's publish
    /// time; `None` when no snapshot has been published yet.
    pub at: Option<DateTime<Utc>>,
}

/// Read a running agent's live state from its registry entry and transcript snapshot.
pub(crate) fn live_state(handle: &AgentHandle) -> LiveState {
    if let Some(activity) = &handle.activity {
        return LiveState {
            action: activity.clone(),
            at: handle.activity_since,
        };
    }
    let Some(snapshot) = AGENT_REGISTRY.snapshot(&handle.agent_id) else {
        return LiveState {
            action: WORKING.to_string(),
            at: None,
        };
    };
    let ledger = build_ledger(&snapshot.history);
    let action = latest_tool_call(current_turn_entries(&ledger))
        .map_or_else(|| WORKING.to_string(), |call| call.tool.name.clone());
    LiveState {
        action,
        at: snapshot.updated_at,
    }
}
