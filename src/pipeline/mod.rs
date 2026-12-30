//! Pipeline orchestration — the single-puller driver over `tickets.phase` and the new messaging
//! model.
//!
//! The poll loop ([`run_management`]) is the only way a stage's work starts. Each working ticket
//! owns one named `Kind::Stage` conversation; the ticket's `phase` is the durable running truth and
//! the stage conversation's active top-level row is the pass occupancy:
//!
//! 1. claim `Backlog -> Analysis` and `Queued -> InDevelopment`,
//! 2. for every ticket in a working phase whose stage conversation has no active top-level row,
//!    place one new pass row (a new top-level stage message),
//! 3. the stage engine ([`stage_engine::run`]) runs the pass, places its slot rows, and advances
//!    the ticket when the slots are terminal.
//!
//! The gate ([`process_single_workspace`]) runs the pipeline only for a workspace that is unpaused,
//! past its first discovery and staffed with a confirmed profile: a freeze, an unrun or failed
//! discovery and an unconfirmed profile hold every claim and pass creation. A workspace holding a
//! failed ticket awaiting Manager triage skips the `Queued -> InDevelopment` claim. A stage whose
//! own slot names a custom role the store could not read waits for a later tick: the queued claim
//! and pass creation for that stage are held, never filled by the shipped role.
//!
//! A stage death pauses the workspace and leaves one notice row in the Manager's conversation (see
//! [`stage_engine`] and [`notice`]).

pub mod analysis;
pub mod board;
pub mod chronicle;
pub mod development;
pub mod notice;
pub mod sanitation;
pub(crate) mod stage_engine;
#[cfg(test)]
mod tests;
pub(crate) mod verdict;
pub mod verification;

use std::time::Duration;

use futures_util::future::join_all;
use tracing::{debug, error, info, warn};

use crate::pipeline::board::{BoardStore, Ticket, TicketPhase};
use crate::workspace_profile::{Staffed, StageStaffing};
use crate::{Workspace, WorkspaceStatus};

#[inline]
fn board() -> &'static BoardStore {
    crate::pipeline::board::store()
}

/// Whether git is installed and the workspace is a repository — the prerequisite for git-driven
/// stage steps.
pub(crate) async fn git_usable(ws: &Workspace) -> bool {
    crate::git::commands::git_is_installed().await
        && crate::git::commands::is_git_repo(ws.as_path())
}

/// One slot's assembled prompt and identity, returned by a phase's slot builder.
#[derive(Debug, Clone)]
pub(crate) struct SlotSpec {
    pub role: String,
    pub task: String,
    pub cohort: String,
}

/// The role name a staffed slot runs as: the custom role's own name, or the shipped role's token.
pub(crate) fn staffed_role_name(staffed: &Staffed) -> String {
    staffed
        .name()
        .map_or_else(|| staffed.role().as_str().to_string(), str::to_string)
}

/// Maximum tolerated bounces from the post-development stages before the workspace pauses for
/// Manager triage.
pub const MAX_BOUNCES: usize = 10;

/// GUI bounce-badge escalation threshold: at or below it the badge stays muted, above it the
/// prereq-indicator warning yellow.
pub const BOUNCE_BADGE_WARNING_THRESHOLD: usize = 5;

/// The pipeline boot + poll driver: reclassification of stranded analyzing workspaces, then the
/// single-puller poll every 100 milliseconds.
pub async fn run_management() {
    if let Err(e) = crate::workspace::store()
        .reclassify_analyzing_to_pending()
        .await
    {
        warn!(error = %e, "Boot recovery: failed to reclassify stranded analyzing workspaces");
    }

    let interval = Duration::from_millis(100);
    loop {
        if !crate::shutdown::sleep_or_shutdown_or_drain(interval).await {
            break;
        }
        poll_round().await;
    }
}

pub(crate) async fn poll_round() {
    let workspaces = match crate::workspace::store().list().await {
        Ok(ws_list) => ws_list,
        Err(e) => {
            error!(error = %e, "Failed to list workspaces");
            return;
        }
    };

    let tasks: Vec<_> = workspaces
        .into_iter()
        .map(|ws| {
            tokio::spawn(async move {
                process_single_workspace(ws).await;
            })
        })
        .collect();

    let results = join_all(tasks).await;
    crate::util::log_join_failures(
        results,
        "Panic in workspace poll round — management loop continues",
        "Workspace poll task was cancelled — management loop continues",
    );
}

async fn process_single_workspace(ws: Workspace) {
    // 0. Pending-workspace pickup, ahead of the gate below because a pending row fails that gate by
    //    its status alone. The claim is reading, so a pause does not refuse it.
    let ws = match pickup_pending_workspace(&ws).await {
        Some(claimed) => claimed,
        None => ws,
    };

    let ws = match crate::workspace::store().get_by_name(&ws.name).await {
        Ok(Some(live)) => live,
        _ => ws,
    };
    if ws.paused
        || matches!(
            ws.status,
            WorkspaceStatus::Pending | WorkspaceStatus::Failed
        )
    {
        debug!(
            workspace = %ws.name,
            paused = ws.paused,
            status = %ws.status,
            "Workspace not ready for the ticket pipeline — skipping claim/dispatch for this round"
        );
        return;
    }

    // The pipeline's own gate: an unconfirmed profile means no claim and no pass this round.
    let read = crate::workspace_profile::read(&ws);
    if let Some(reason) = crate::workspace::pipeline_gate(&read) {
        debug!(
            workspace = %ws.name,
            reason = %reason,
            "Workspace pipeline waits — skipping claim/dispatch for this round"
        );
        return;
    }

    // The staffing is read once per tick and shared by the claim and the dispatch: a stage whose
    // own staffed role cannot be read waits for a later tick rather than run the shipped role in
    // the owner's name.
    let staffing = StageStaffing::resolve(&read.profile).await;
    run_claim_pipeline(&ws, &staffing).await;
    dispatch_working_phases(&ws, &staffing).await;
}

/// Claim a pending workspace into its first discovery, returning the fresh post-claim
/// [`Workspace`]; `None` when it stays pending.
async fn pickup_pending_workspace(ws: &Workspace) -> Option<Workspace> {
    let (generation, discover_diagnostics) = pickup_claim(ws).await?;

    info!(
        workspace = %ws.name,
        generation,
        discover_diagnostics,
        "Pickup: pending workspace claimed into discovery"
    );
    crate::workspace::spawn_workspace_discovery(ws, generation, discover_diagnostics);

    // Re-read so the returned copy is the claimed state (analyzing), not the stale pre-claim one.
    // On a read failure the caller keeps the poll-round copy.
    crate::workspace::store()
        .get_by_name(&ws.name)
        .await
        .ok()
        .flatten()
}

/// Decide + claim half of [`pickup_pending_workspace`], split out so tests can exercise the gating
/// and the atomic claim without spawning real discovery agents. `Some((discovery_generation,
/// discover_diagnostics))` when the workspace was atomically claimed, `None` when it stays pending.
///
/// Nothing holds a first discovery back: it only reads, so a pause does not refuse it. A pause seen
/// here is the owner's, and it holds the ticket pipeline once the discovery is done.
async fn pickup_claim(ws: &Workspace) -> Option<(i64, bool)> {
    if ws.status != WorkspaceStatus::Pending {
        return None;
    }
    if !crate::config::provider_configured() {
        return None;
    }
    if crate::workspace::pending_pickup_cooldown_active(&ws.name) {
        return None;
    }

    let storage = crate::workspace::store();
    let generation = match storage.claim_pending_for_discovery(&ws.name).await {
        Ok(Some(generation)) => generation,
        Ok(None) => return None,
        Err(e) => {
            // Persistent DB faults must not strand the workspace silently: log and let the next
            // poll cycle re-evaluate.
            warn!(
                workspace = %ws.name,
                error = %e,
                "Pickup: failed to claim pending workspace — retrying next poll cycle"
            );
            return None;
        }
    };

    // Fresh read for the diagnostics-preservation decision: the poll copy may predate a concurrent
    // set_diagnostics. On a read failure the poll copy decides rather than defaulting to discovery.
    let discover_diagnostics = match storage.get_by_name(&ws.name).await {
        Ok(Some(fresh)) => fresh.diagnostics.is_none(),
        Ok(None) | Err(_) => ws.diagnostics.is_none(),
    };

    Some((generation, discover_diagnostics))
}

/// Claim `Backlog -> Analysis` and `Queued -> InDevelopment` from the board. The queued claim's
/// predicate already parks the workspace while a failed ticket awaits Manager triage, and a
/// waiting development role holds it until the role answers.
async fn run_claim_pipeline(ws: &Workspace, staffing: &StageStaffing) {
    // The claim-time clock, computed once per round and shared by the probes AND the claims, so
    // eligibility is never evaluated against a different instant.
    let now = crate::db::now();
    let grace_cutoff = (chrono::Utc::now() - BoardStore::BACKLOG_CLAIM_GRACE).to_rfc3339();

    if board()
        .backlog_claim_candidate_exists(&ws.name, &grace_cutoff)
        .await
        .unwrap_or(true)
        && let Ok(Some(ticket)) = board()
            .claim_backlog_for_analysis(&ws.name, now.clone(), grace_cutoff)
            .await
    {
        debug!(ticket = %ticket.id, workspace = %ws.name, "Claimed Backlog → Analysis");
    }
    if staffing.runnable(TicketPhase::InDevelopment)
        && board()
            .queued_claim_candidate_exists(&ws.name)
            .await
            .unwrap_or(true)
        && let Ok(Some(ticket)) = board().claim_queued_for_development(&ws.name, now).await
    {
        debug!(ticket = %ticket.id, workspace = %ws.name, "Claimed Queued → InDevelopment");
    }
}

/// Place one new pass row for every working ticket whose stage conversation has no active
/// top-level row. The stage row is nobody's (`sender = SYSTEM`) and is a request so the stage body
/// wakes and runs it. A stage whose own staffed role is waiting places no pass until it answers.
async fn dispatch_working_phases(ws: &Workspace, staffing: &StageStaffing) {
    let tickets = match board().list_working_tickets(&ws.name).await {
        Ok(tickets) => tickets,
        Err(e) => {
            warn!(workspace = %ws.name, error = %e, "Failed to list working-phase tickets");
            return;
        }
    };
    let connection = &crate::session::store().conn;
    let admin = crate::users::ADMIN_USER_NAME;
    for (phase, ticket) in tickets {
        if !staffing.runnable(phase) {
            debug!(
                ticket = %ticket.id,
                workspace = %ws.name,
                phase = %phase,
                "A staffed role of this stage cannot be read — the stage waits for a later tick"
            );
            continue;
        }
        // Occupancy: the stage conversation plus the active top-level row, checked and placed in
        // ONE transaction (one active stage row per ticket).
        let task = phase_task_text(&ticket, phase);
        let ticket_id = ticket.id.clone();
        let ws_name = ws.name.clone();
        let expected_phase = phase.as_ref().to_string();
        let placed = crate::db::write_tx(connection, move |tx| {
            let task = task.clone();
            let ticket_id = ticket_id.clone();
            let ws_name = ws_name.clone();
            let expected_phase = expected_phase.clone();
            Box::pin(async move {
                let task = task.as_str();
                let ticket_id = ticket_id.as_str();
                let ws_name = ws_name.as_str();
                let stage_conv = crate::conversations::ensure_named_tx(
                    tx,
                    &crate::conversations::NewConversation::new(crate::conversations::Kind::Stage)
                        .ticket(ticket_id.to_string())
                        .workspace(ws_name.to_string())
                        .account(admin),
                )
                .await?;
                let current_phase: Option<String> = tx
                    .query(
                        "SELECT phase FROM tickets WHERE id = ?1",
                        crate::db::params![ticket_id],
                    )
                    .await?
                    .first()
                    .and_then(|row| row.get::<String>(0).ok());
                if current_phase.as_deref() != Some(expected_phase.as_str()) {
                    return Ok(None);
                }
                if crate::agent_messages::active_top_level_row_tx(tx, &stage_conv.id)
                    .await?
                    .is_some()
                {
                    return Ok(None);
                }
                let msg = crate::agent_messages::NewMessage::new(
                    stage_conv.id.clone(),
                    crate::agent_messages::SYSTEM,
                    task.to_string(),
                )
                .request(true)
                .workspace(ws_name.to_string());
                let id = crate::agent_messages::insert_tx(tx, &msg).await?;
                Ok(Some((stage_conv.id, id)))
            })
        })
        .await;
        match placed {
            Ok(Some((conv_id, _))) => {
                crate::agent_messages::wake(&conv_id);
                debug!(ticket = %ticket.id, phase = %phase, "Placed a stage pass");
            }
            Ok(None) => {}
            Err(e) => {
                warn!(
                    ticket = %ticket.id,
                    workspace = %ws.name,
                    error = %e,
                    "Failed to place a stage pass"
                );
            }
        }
    }
}

fn phase_task_text(ticket: &Ticket, phase: TicketPhase) -> String {
    format!("{} pass for {}", phase.as_ref(), ticket.id)
}

pub(crate) fn analyst_task_prompt(ticket: &Ticket) -> String {
    if ticket.filed_by_maintainer() {
        crate::prompt::load_prompt("analyze/maintainer_ticket.md")
    } else {
        crate::prompt::load_prompt("analyze/manager_ticket.md")
    }
}

/// Pause the workspace after a technical/agent failure so queued development tickets are not
/// claimed and do not cascade identically.
pub(crate) async fn pause_workspace_on_failure(ticket: &Ticket, reason: &str) {
    if crate::shutdown::aborting() {
        return;
    }
    let ws = match crate::workspace::get_by_name(&ticket.workspace_name).await {
        Ok(Some(ws)) => ws,
        Ok(None) => {
            warn!(
                ticket = %ticket.id,
                workspace_name = %ticket.workspace_name,
                "Workspace not found — auto-pause skipped"
            );
            return;
        }
        Err(e) => {
            warn!(
                ticket = %ticket.id,
                workspace_name = %ticket.workspace_name,
                error = %e,
                "Failed to look up workspace — auto-pause skipped"
            );
            return;
        }
    };
    if ws.paused {
        return;
    }
    match crate::workspace::store().set_paused(&ws.name, true).await {
        Ok(()) => info!(
            ticket = %ticket.id,
            workspace = %ws.name,
            reason,
            "Workspace auto-paused after failure"
        ),
        Err(e) => warn!(
            ticket = %ticket.id,
            workspace = %ws.name,
            reason,
            error = %e,
            "Failed to auto-pause workspace after technical failure",
        ),
    }
}
