//! The one active-agents listing: viewer-scoped, engine-driven code rows excluded. The surface
//! query/subscription, the `agents` tool's `list`, the GUI header, CLI `mahbot agents list` and
//! Telegram `/agents` all read it.

use std::collections::HashMap;

use anyhow::Result;

use crate::agent::registry::AGENT_REGISTRY;
use crate::agent_messages;
use crate::conversations::{self, Conversation, Kind};
use crate::db::params;
use crate::surface::ActiveAgent;

/// The live agents `viewer` may see, one entry per live agent handle. Engine-driven code
/// conversations (`stage`, `run`, `chain`) are not agents, and queued work with no live handle is
/// not working, so neither is listed. Each entry carries the newest running row of its
/// conversation as its representative message id.
pub(crate) async fn list(viewer: &Conversation) -> Result<Vec<ActiveAgent>> {
    let conn = &crate::session::store().conn;
    let mut running_rows: HashMap<String, i64> = HashMap::new();
    let rows = conn
        .query(
            "SELECT id, addressee FROM messages WHERE status = 'running' ORDER BY id",
            params![],
        )
        .await?;
    for row in rows {
        let id: i64 = row.get(0)?;
        let addressee: String = row.get(1)?;
        running_rows.insert(addressee, id);
    }
    let mut entries = Vec::new();
    for handle in AGENT_REGISTRY.list() {
        let conversation = conversations::get(conn, &handle.agent_id).await?;
        if conversation
            .as_ref()
            .is_some_and(|conversation| conversation.kind.is_code())
        {
            continue;
        }
        if !agent_messages::any_row_visible(conn, viewer, &handle.agent_id).await? {
            continue;
        }
        let ticket = conversation
            .as_ref()
            .map(|conversation| conversation.ticket.as_str())
            .filter(|ticket| !ticket.is_empty())
            .map(str::to_string)
            .or_else(|| handle.work.ticket_id().map(str::to_string));
        let branch = conversation.as_ref().and_then(branch_of);
        entries.push(ActiveAgent {
            agent_id: handle.agent_id.clone(),
            conversation_id: handle.agent_id.clone(),
            row_id: running_rows.get(&handle.agent_id).copied(),
            role: handle
                .role_name
                .as_deref()
                .unwrap_or(&handle.role)
                .to_string(),
            role_token: handle.role.clone(),
            branch,
            workspace: handle.workspace_name.clone(),
            ticket,
            activity: crate::agent::live_state::action_label(&handle),
            activity_label: handle.activity,
            running_tool: handle.running_tool,
            round_started_at: handle.round_started_at.map(|time| time.to_rfc3339()),
            started_at: handle.started_at.to_rfc3339(),
        });
    }
    entries.sort_by(|a, b| {
        a.workspace
            .cmp(&b.workspace)
            .then_with(|| a.role.cmp(&b.role))
            .then_with(|| a.conversation_id.cmp(&b.conversation_id))
    });
    Ok(entries)
}

fn branch_of(conv: &Conversation) -> Option<String> {
    matches!(conv.kind, Kind::Branch | Kind::RoleBranch)
        .then(|| conv.name.clone())
        .filter(|name| !name.is_empty())
}
