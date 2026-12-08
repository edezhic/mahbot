//! Pipeline orchestration — the single-puller dispatch driver over `tickets.phase`.
//!
//! The poll loop ([`run_management`]) is the ONLY way a stage's work starts.
//! Each pipeline phase owns a short-lived `jobs` row whose `kind` equals the
//! ticket's current phase (`analysis`, `in_development`, `verification`,
//! `in_sanitation`); the ticket's `phase` is the sole
//! durable running truth. The puller:
//!
//! 1. claims `Backlog -> Analysis` and `Queued -> InDevelopment`,
//! 2. creates a fresh phase job for any ticket in a working phase that has none
//!    (atomic via the unique `(kind, ticket_id)` index),
//! 3. spawns the phase body that runs the stage to completion.
//!
//! On phase completion the phase body transitions the ticket to the next phase
//! and deletes its own job; the puller then creates the next phase's job on a
//! later tick. There is no phase-transition finalizer dispatch and no in-memory
//! dispatch latch — the only in-memory state is the running-body registry
//! ([`PHASE_BODIES_RUNNING`]), a runtime-transport guard that stops a second
//! phase body from being spawned on the same job during the pre-roster window.
//! The poll step's gate ([`process_single_workspace`]) runs the ticket
//! pipeline only for a workspace that is unpaused, past its first discovery and staffed with a
//! confirmed profile: a freeze, a workspace whose discovery has not run or has failed and a profile
//! the owner has not confirmed all hold every claim and job creation. The folder's single-writer
//! hold is narrower and is asked only where an editor would start — the `Queued -> InDevelopment`
//! claim and a writing stage's dispatch, a stage that shipped as a reader counting as writing once
//! the role staffing it can edit — so a ticket being analysed or verified neither keeps a writer
//! out nor waits for one. A workspace being re-analysed is NOT held out: reading takes no
//! hold, so a pass over the folder and the pipeline run side by side. The discovery itself
//! and the manager/maintainer/auxiliary agents are not gated by it. A workspace holding a failed
//! ticket awaiting Manager triage skips the `Queued -> InDevelopment` claim (enforced inside the
//! claim predicate, not here); every other puller step still runs.
//!
//! A stage whose death STOPS the workspace — development, verification, sanitation — records a
//! [`notice`] for the workspace's Manager. The row is the death, not its text: the delivery loop
//! renders it against the pause state of the moment it is delivered, and a notice is consumed
//! only by a Manager turn that ran to completion.

pub mod analysis;
pub mod board;
pub mod chronicle;
pub mod development;
pub mod notice;
pub mod sanitation;
#[cfg(test)]
mod tests;
pub(crate) mod verdict;
pub mod verification;

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use futures_util::future::join_all;
use tracing::{Instrument, debug, error, info, warn};

use crate::agent::message_router;
use crate::agent::role::SYSTEM_ROLE;
use crate::agent::run_agent;
use crate::db::TxGuard;
use crate::git::commands::{list_new_or_untracked_files, run_git_status};
use crate::outcome::Outcome;
use crate::pipeline::board::{BoardStore, PIPELINE_ACTOR, Ticket, TicketPhase};
use crate::prompt::{load_prompt, substitute};
use crate::util::UnwrapPoison;
use crate::workspace_profile::{Profile, Slot, SlotRole, Staffed};
use crate::{Agent, Role, Workspace, WorkspaceStatus};

pub(crate) use verdict::{
    AgentSlot, ExtractionMode, JointRound, MemberOutcome, ParallelVerdict, build_round_grouping,
    deserialize_verdict_outcome, issue_grade, render_joint_comment, round_member_failed,
    serialize_verdict_outcome, validate_blocker_verification, validate_verdict_score,
};

use development::finalize_engineer_stage;
use sanitation::finalize_sanitation_stage;

#[inline]
fn board() -> &'static BoardStore {
    crate::pipeline::board::store()
}

/// In-memory registry of phase-body job ids that currently have a live spawned
/// body. Runtime transport only (like [`crate::agent::registry`]) — NOT durable
/// running-truth; `tickets.phase` plus the job/roster remain the authority.
/// It closes the sub-second window between a phase job's creation and its
/// body's first roster write: the unique `(kind, ticket_id)` index prevents
/// duplicate *jobs*, this registry prevents duplicate *bodies* on one job.
static PHASE_BODIES_RUNNING: OnceLock<std::sync::Mutex<HashSet<String>>> = OnceLock::new();

fn phase_bodies_running() -> &'static std::sync::Mutex<HashSet<String>> {
    PHASE_BODIES_RUNNING.get_or_init(|| std::sync::Mutex::new(HashSet::new()))
}

/// Claim the spawn slot for a phase body. Returns `false` when another poll
/// tick already owns it (a body is live on this job) — the caller must not re-spawn.
fn claim_phase_body(job_id: &str) -> bool {
    phase_bodies_running()
        .lock()
        .unwrap_poison()
        .insert(job_id.to_string())
}

fn release_phase_body(job_id: &str) {
    phase_bodies_running().lock().unwrap_poison().remove(job_id);
}

/// RAII guard: releases the phase-body slot when the spawned body task exits —
/// on normal completion, panic, or cancellation.
struct PhaseBodyGuard(String);

impl Drop for PhaseBodyGuard {
    fn drop(&mut self) {
        release_phase_body(&self.0);
    }
}

/// The pipeline boot + poll driver. Runs boot recovery (replays pending
/// envelopes, resumes the non-ticket resumable kinds), reclassifies stranded
/// analyzing workspaces, then loops the single-puller poll every 100 milliseconds.
pub async fn run_management() {
    // Boot recovery scan: first statement. Replays pending envelopes and
    // returns the non-ticket jobs selected for resume (research/analyze/
    // research_cleanup). Ticket phase jobs are NOT resumed here — the puller
    // re-drives a ticket in a working phase.
    let resumable = match crate::jobs::recover_from_restart().await {
        Ok(r) => r,
        Err(e) => {
            error!(error = %e, "Boot recovery scan failed — proceeding without resume");
            Vec::new()
        }
    };

    // A workspace still 'analyzing' at startup is a crashed mid-discovery run —
    // reclassify to 'pending' so the pickup retries it. Must precede the poll.
    if let Err(e) = crate::workspace::store()
        .reclassify_analyzing_to_pending()
        .await
    {
        warn!(error = %e, "Boot recovery: failed to reclassify stranded analyzing workspaces");
    }

    // Resume selected rounds (silent background resume); all remaining variants
    // are non-ticket envelope kinds carrying job_id + workspace_name.
    resume_jobs(resumable).await;

    // 100ms cadence: claim and phase-job creation react ~10x faster than a 1s
    // tick. Per-round work stays cheap; if DB load surfaces, cheapen the round
    // rather than raise this interval.
    let interval = Duration::from_millis(100);
    loop {
        // Drain-aware: break when the graceful drain begins (in-flight rounds
        // finish; no new work is spawned).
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
    // 0. Pending-workspace pickup — a pending workspace (added without a
    // provider key, or returned to pending after provider-class discovery
    // failures) is claimed into its first discovery when the provider is
    // configured. Deliberately ahead of the gate below, because a pending row
    // fails that gate by its status alone. The claim is reading, so neither a pause nor another
    // writer in the folder refuses it; the freshly claimed state (analyzing) passes the gate, so
    // the pipeline runs beside the pass.
    let ws = match pickup_pending_workspace(&ws).await {
        Some(claimed) => claimed,
        None => ws,
    };

    // The gate from the module doc — re-read the LIVE state, so a pause or a
    // status change landing mid-round bites immediately.
    let ws = match crate::workspace::store().get_by_name(&ws.name).await {
        Ok(Some(live)) => live,
        _ => ws,
    };
    // A workspace whose discovery has not run yet, or failed, has nothing sound to work on; one
    // being re-analysed does — reading is outside the hold, so a pass over the folder never keeps
    // the pipeline out.
    if ws.paused
        || matches!(
            ws.status,
            WorkspaceStatus::Pending | WorkspaceStatus::Failed
        )
    {
        tracing::debug!(
            workspace = %ws.name,
            paused = ws.paused,
            status = %ws.status,
            "Workspace not ready for the ticket pipeline — skipping claim/dispatch for this round"
        );
        return;
    }

    // The pipeline's own gate: an unconfirmed profile means no claim and no phase job this round —
    // the work waits and the workspace's state says so. The folder's single-writer hold is not a
    // gate on the workspace: a reading stage neither waits for a writer nor keeps one out, so only
    // the two decisions that start an editor consult it (below).
    let read = crate::workspace_profile::read(&ws);
    if let Some(reason) = crate::workspace::pipeline_gate(&read) {
        tracing::debug!(
            workspace = %ws.name,
            reason = %reason,
            "Workspace pipeline waits — skipping claim/dispatch for this round"
        );
        return;
    }
    // The folder's hold and the staffing, read once for the round and shared by the claim and the
    // dispatch: only an agent that edits the tree holds the folder, so a ticket being analysed or
    // verified is never a holder. The hold is bounded by its holder's own run and by
    // `FOLDER_HOLD_CEILING`, so a leaked registration cannot block a workspace for the life of the
    // process.
    let folder = FolderHold::read(&ws, &read.profile).await;

    // 1. Pipeline claims — atomic source→target transitions.
    run_claim_pipeline(&ws, &folder).await;

    // 2. Puller job-creation — every ticket in a working phase gets a phase
    // job (created once, unique indexed); the phase body runs the stage.
    dispatch_working_phases(&ws, &folder).await;
}

/// What one poll tick decided about the workspace folder: whether another editor holds it, and who
/// staffs each slot. The claim and the dispatch read this one decision, so a stage cannot be
/// dispatched believing it reads while its run registers as a holder, and a stage whose staffed role
/// cannot be read is not dispatched at all — its body would only bail, and the puller would re-drive
/// it every tick. A stage body asks the folder rule again ([`waits_for_folder`]) because a role
/// edited or deleted since the tick can flip the verdict.
struct FolderHold {
    /// Whether another editor holds the folder.
    held: bool,
    /// Who staffs each slot. A shipped slot costs no store read; only a custom-staffed one is looked
    /// up.
    slots: BTreeMap<Slot, SlotRole>,
}

impl FolderHold {
    /// The tick's reading: the folder's holder from the registry, and every slot's staffing.
    async fn read(ws: &Workspace, profile: &Profile) -> Self {
        let held = crate::agent::registry::AGENT_REGISTRY
            .folder_holder(ws.as_path(), &[])
            .is_some();
        Self::resolve(profile, held).await
    }

    /// Every slot's staffing, with the folder's hold as the caller read it.
    async fn resolve(profile: &Profile, held: bool) -> Self {
        let mut slots = BTreeMap::new();
        for slot in Slot::ALL {
            slots.insert(slot, profile.staffed(slot).await);
        }
        Self { held, slots }
    }

    /// The roles that work `phase`: verification's two, or the stage's one.
    fn roles(&self, phase: TicketPhase) -> impl Iterator<Item = &SlotRole> + '_ {
        self.slots
            .iter()
            .filter(move |(slot, _)| slot.stage() == phase)
            .map(|(_, role)| role)
    }

    /// Whether `phase` waits for the folder: exactly while another editor holds it and the stage's
    /// role can change the tree — the tick's form of [`waits_for_folder`]. A phase no slot staffs
    /// answers with the role it always runs, so sanitation still waits for a free folder and
    /// analysis still runs beside a holder.
    fn waits(&self, phase: TicketPhase) -> bool {
        if !self.held {
            return false;
        }
        match fixed_role(phase) {
            Some(role) => crate::work_unit::role_edits_tree(role),
            None => self.roles(phase).any(SlotRole::edits_tree),
        }
    }

    /// Whether `phase` can run at all: a slot staffed with a role the store could not be read for
    /// runs nothing, so its stage waits for a later tick instead of being dispatched.
    fn runnable(&self, phase: TicketPhase) -> bool {
        !self
            .roles(phase)
            .any(|role| matches!(role, SlotRole::Waiting(_)))
    }
}

/// Claim a pending workspace into its first discovery, returning the fresh
/// post-claim [`Workspace`] so the caller does not keep a stale pre-claim copy;
/// `None` when the workspace stays pending (not pending / paused / provider
/// unconfigured / cooldown armed / claim lost).
async fn pickup_pending_workspace(ws: &Workspace) -> Option<Workspace> {
    let (generation, discover_diagnostics) = pickup_claim(ws).await?;

    info!(
        workspace = %ws.name,
        generation,
        discover_diagnostics,
        "Pickup: pending workspace claimed into discovery"
    );
    crate::workspace::spawn_workspace_discovery(ws, generation, discover_diagnostics);

    // Re-read so the returned copy is the claimed state (analyzing, its discovery
    // generation bumped — the claim never touches the pause), not the stale
    // pre-claim one. On a read failure the caller keeps the poll-round copy — its
    // own round is gated on live state anyway.
    crate::workspace::store()
        .get_by_name(&ws.name)
        .await
        .ok()
        .flatten()
}

/// Decide + claim half of [`pickup_pending_workspace`], split out so tests can
/// exercise the gating and the atomic claim without spawning real discovery
/// agents. Returns `Some((discovery_generation, discover_diagnostics))` when
/// the workspace was atomically claimed, `None` when it must stay pending.
///
/// Nothing about an editor holds a first discovery back: it is reading, so neither a pause nor an
/// editor in the folder refuses it. The born-paused latch the old build left on non-ready
/// rows is retired by the migration that introduced the profile, so a pause seen here is the
/// owner's and holds the ticket pipeline once the discovery is done.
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
        // Concurrent claimer (GUI Re-analyze / another pickup) won the race —
        // the row is no longer pending; nothing to do.
        Ok(None) => return None,
        Err(e) => {
            // Persistent DB faults must not strand the workspace silently:
            // log and let the next poll cycle re-evaluate.
            warn!(
                workspace = %ws.name,
                error = %e,
                "Pickup: failed to claim pending workspace — retrying next poll cycle"
            );
            return None;
        }
    };

    // Fresh read for the diagnostics-preservation decision: the poll-round
    // copy may predate a concurrent set_diagnostics. On a read failure the
    // poll-round copy decides instead of defaulting to discovery — the
    // non-destructive direction for the crash-mid-rediscover case this flag
    // exists to protect.
    let discover_diagnostics = match storage.get_by_name(&ws.name).await {
        Ok(Some(fresh)) => fresh.diagnostics.is_none(),
        Ok(None) | Err(_) => ws.diagnostics.is_none(),
    };

    Some((generation, discover_diagnostics))
}

/// The role that staffs a stage this round, or `None` when the stage must wait for a later tick:
/// the owner's named role could not be read, or it edits the tree while another editor holds the
/// folder. The tick decides both from the profile it read; a role edited or deleted since can flip
/// the tree-editing verdict, so the stage asks again before it registers as a holder. A stage that
/// reads never asks about the folder.
async fn stage_staffing(
    profile: &Profile,
    ws: &Workspace,
    slot: Slot,
    ticket_id: &str,
) -> Option<Staffed> {
    staffed_stage(profile.staffed(slot).await, ws, ticket_id)
}

/// The role that runs a stage the profile does not staff: analysis and sanitation always run their
/// shipped role, and the folder rule still applies to them — `None` while another editor holds the
/// folder and that role edits the tree, or for a phase the profile staffs (which never asks).
fn fixed_staffing(ws: &Workspace, ticket_id: &str, phase: TicketPhase) -> Option<Staffed> {
    let role = fixed_role(phase)?;
    staffed_stage(SlotRole::Run(Staffed::fixed(role)), ws, ticket_id)
}

/// The role a phase no slot staffs always runs.
fn fixed_role(phase: TicketPhase) -> Option<crate::Role> {
    match phase {
        TicketPhase::Analysis => Some(crate::Role::Analyst),
        TicketPhase::InSanitation => Some(crate::Role::Sanitation),
        _ => None,
    }
}

/// The decision itself, split from the store read so both halves are testable: a slot that runs a
/// role, provided no other editor holds the folder when that role edits the tree.
fn staffed_stage(role: SlotRole, ws: &Workspace, ticket_id: &str) -> Option<Staffed> {
    let staffed = role.run()?;
    if waits_for_folder(ws, ticket_id, staffed.edits_tree()) {
        return None;
    }
    Some(staffed)
}

/// Whether a stage that edits the tree must wait for the folder: it does exactly when another editor
/// holds it. The one spelling of the single-writer gate — the tick's dispatch, the claim and every
/// stage body ask it.
fn waits_for_folder(ws: &Workspace, ticket_id: &str, edits_tree: bool) -> bool {
    edits_tree && !folder_free_for(ws, ticket_id)
}

/// Whether no other agent edits the workspace folder. The run asking has not registered yet, so any
/// holder is another editor.
fn folder_free_for(ws: &Workspace, ticket_id: &str) -> bool {
    if crate::agent::registry::AGENT_REGISTRY
        .folder_holder(ws.as_path(), &[])
        .is_none()
    {
        return true;
    }
    info!(
        ticket = %ticket_id,
        "Workspace folder held by another editor — this stage waits for a later tick"
    );
    false
}

/// The stages whose phase jobs this round may create or re-drive. A stage whose staffed role cannot
/// be read runs nothing, so it waits for a later tick; a writing stage waits while another editor
/// holds the folder — two agents that edit the tree cannot work in one folder at once — and a reading
/// stage is dispatched beside one: its agents edit nothing, so they work beside a writer.
fn dispatchable_stages(
    tickets: Vec<(TicketPhase, Ticket)>,
    folder: &FolderHold,
) -> Vec<(TicketPhase, Ticket)> {
    tickets
        .into_iter()
        .filter(|(phase, ticket)| {
            if !folder.runnable(*phase) {
                debug!(
                    ticket = %ticket.id,
                    phase = %phase,
                    "A staffed role of this stage cannot be read — the stage waits for a later tick"
                );
                return false;
            }
            if !folder.waits(*phase) {
                return true;
            }
            debug!(
                ticket = %ticket.id,
                phase = %phase,
                "Workspace folder held by another editor — this writing stage waits"
            );
            false
        })
        .collect()
}

/// Create a phase job (and spawn its body) for every ticket in a working phase
/// that has no launched phase job. The unique `(kind, ticket_id)` index makes
/// the create-once claim atomic.
///
/// Uses a single snapshot of the working-phase tickets
/// ([`board::list_working_tickets`]) per poll tick, then iterates them in
/// phase-major dispatch order.
async fn dispatch_working_phases(ws: &Workspace, folder: &FolderHold) {
    let conn = &crate::session::store().conn;
    let tickets = match board().list_working_tickets(&ws.name).await {
        Ok(t) => t,
        Err(e) => {
            warn!(workspace = %ws.name, error = %e, "Failed to list working-phase tickets");
            return;
        }
    };
    for (phase, ticket) in dispatchable_stages(tickets, folder) {
        match crate::jobs::find_phase_job(conn, &ticket.id, phase).await {
            Ok(Some(job)) => {
                // Re-drive a phase job whose body is NOT running: a crash
                // or a pause-freeze leaves the job in place with no launched
                // agents and no live body. The registry claim is atomic, so
                // only one poll tick respawns the body.
                let has_agents = crate::jobs::job_has_launched_agents(conn, &job.id)
                    .await
                    .unwrap_or(true);
                if has_agents {
                    continue;
                }
                if !claim_phase_body(&job.id) {
                    continue;
                }
                info!(ticket = %ticket.id, phase = %phase, job = %job.id, "Re-driving idle phase job");
                spawn_phase_body(phase, Arc::new(ticket), ws.clone(), job.id);
                continue;
            }
            Ok(None) => {}
            Err(e) => {
                warn!(ticket = %ticket.id, phase = %phase, error = %e, "Failed to check phase job");
                continue;
            }
        }
        let (task, role) = phase_task(&ticket, phase);
        let job_id = crate::generate_id();
        // Claim the spawn slot before inserting the job so a concurrent poll
        // tick cannot re-drive this job_id in the window before the body
        // writes its first roster row.
        claim_phase_body(&job_id);
        if let Err(e) = crate::jobs::spawn_job(
            conn,
            &job_id,
            &task,
            &ws.name,
            "",
            "",
            role,
            &[],
            &crate::jobs::SpawnChild::Phase {
                phase,
                ticket_id: ticket.id.clone(),
            },
            crate::jobs::Dispatch::default(),
        )
        .await
        {
            release_phase_body(&job_id);
            warn!(ticket = %ticket.id, phase = %phase, error = %e, "Failed to create phase job (concurrent creation is a no-op)");
            continue;
        }
        // Debug: routine dispatch traffic — a failed creation keeps its warn
        // record above.
        debug!(ticket = %ticket.id, phase = %phase, job = %job_id, "Created phase job — dispatching phase body");
        spawn_phase_body(phase, Arc::new(ticket), ws.clone(), job_id);
    }
}

/// The prompt `task` and dispatch `role` for a phase job, re-derived fresh
/// from the live ticket each time the phase job is created.
fn phase_task(ticket: &Ticket, phase: TicketPhase) -> (String, Role) {
    match phase {
        TicketPhase::Analysis => (analyst_task_prompt(ticket), Role::Analyst),
        _ => (format!("Implement ticket {}", ticket.title), Role::Engineer),
    }
}

/// The Analysis phase task prompt: maintainer-reported tickets get the
/// maintainer variant, everything else the manager one.
fn analyst_task_prompt(ticket: &Ticket) -> String {
    if ticket.filed_by_maintainer() {
        crate::prompt::load_prompt("analyze/maintainer_ticket.md")
    } else {
        crate::prompt::load_prompt("analyze/manager_ticket.md")
    }
}

/// Re-fetch the ticket with comments so a phase body's work message and
/// `<current-ticket>` context render the live comment thread — including
/// bounce feedback added after the last stage round. The poll loop lists
/// tickets with `LoadComments::No` to stay cheap, so the body must refresh
/// before it builds its prompt. Falls back to the poll copy on a read failure
/// or concurrent delete so a phase body is never dropped.
async fn ticket_with_comments(ticket: Arc<Ticket>) -> Arc<Ticket> {
    match board().get_ticket(&ticket.id).await {
        Ok(Some(fresh)) => Arc::new(fresh),
        Ok(None) | Err(_) => ticket,
    }
}

/// Spawn the phase body for a phase job in a detached, panic-safe task. The
/// caller has already claimed the spawn slot in [`PHASE_BODIES_RUNNING`]; the
/// RAII guard releases it on every exit path (completion, panic, cancellation).
fn spawn_phase_body(phase: TicketPhase, ticket: Arc<Ticket>, ws: Workspace, job_id: String) {
    // Everything the body does is that ticket's work in that workspace, so both
    // ride the body's span: a record that never states them itself is still
    // scoped to them (see `crate::logs`).
    let span = tracing::info_span!("ticket", ticket = %ticket.id, workspace = %ws.name);
    let log_job_id = job_id.clone();
    let guard_job = job_id.clone();
    tokio::spawn(
        async move {
            let _guard = PhaseBodyGuard(guard_job);
            // Refresh with comments inside the task so the body's work message and
            // `<current-ticket>` block see the real comment thread (bounce feedback
            // is a ticket comment). The panic clone comes from the refreshed ticket
            // too, so crash-failure cleanup has the same freshest identity.
            let ticket = ticket_with_comments(ticket).await;
            let panic_ticket = Arc::clone(&ticket);
            let run: futures_util::future::BoxFuture<'static, ()> = match phase {
                TicketPhase::Analysis => Box::pin(analysis::run(ticket, ws, job_id)),
                TicketPhase::InDevelopment => Box::pin(development::run(ticket, ws, job_id)),
                TicketPhase::Verification => Box::pin(verification::run(ticket, ws, job_id)),
                TicketPhase::InSanitation => Box::pin(sanitation::run(ticket, ws, job_id)),
                _ => {
                    error!(
                        ticket = %ticket.id,
                        phase = %phase,
                        "spawn_phase_body called for a non-working phase",
                    );
                    return;
                }
            };
            if let Err(payload) =
                futures_util::FutureExt::catch_unwind(std::panic::AssertUnwindSafe(run)).await
            {
                let message = crate::util::panic_message(&*payload);
                error!(
                    ticket = %panic_ticket.id,
                    phase = %phase,
                    job = %log_job_id,
                    panic = %message,
                    "Phase body panicked — resetting for a fresh attempt",
                );
                // A body that recorded its death before crashing keeps that one notice: one
                // attempt records one notice. An analysis panic stops nothing and reports nothing.
                reset_phase_attempt(
                    &panic_ticket,
                    phase,
                    &log_job_id,
                    Some(notice::Cause::Panic(crate::util::failure_detail(
                        &message,
                        "stage crash",
                    ))),
                )
                .await;
            }
        }
        .instrument(span),
    );
}

/// The single prompt-driven claim pipeline: Backlog→Analysis (5s grace) and
/// Queued→InDevelopment (pipeline-occupancy and failed-sibling gates enforced).
///
/// `folder` is the tick's own reading of the workspace folder and its staffing. The Backlog→Analysis
/// claim is reading, so a writer never holds it back — a ticket is analysed beside one. The
/// Queued→InDevelopment claim starts an editor only when the staffed development role can change the
/// tree, which is the same answer the dispatch got: a stage staffed by a reader is claimed and run
/// beside a writer. A stage whose staffed role cannot be read is claimed by nobody — the ticket waits
/// in Queued for a later tick. That, and the single-occupancy rule the claim itself enforces, are
/// what keep two editors out of one folder.
///
/// Each claim is gated on a read-only existence probe over the SAME predicate
/// as the claim (shared `claim_candidate_where` builder, shared
/// now/cutoff — no one-tick false negative). The probe is a best-effort cost
/// gate: the claim UPDATE stays the atomic arbiter, so a false-positive probe
/// just costs a failed UPDATE and a candidate that appears between probe and
/// claim waits at most one 100ms tick. Probe errors MUST fail open
/// (`unwrap_or(true)`), because a false negative would skip a real claim and
/// stall the pipeline.
async fn run_claim_pipeline(ws: &Workspace, folder: &FolderHold) {
    // Compute the claim-time clock once per round and share it with the probes
    // AND the claims, so a probe and its claim can never evaluate eligibility
    // against a different instant.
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
        info!(ticket = %ticket.id, workspace = %ws.name, "Claimed Backlog → Analysis");
    }
    if folder.runnable(TicketPhase::InDevelopment)
        && !folder.waits(TicketPhase::InDevelopment)
        && board()
            .queued_claim_candidate_exists(&ws.name)
            .await
            .unwrap_or(true)
        && let Ok(Some(ticket)) = board().claim_queued_for_development(&ws.name, now).await
    {
        info!(ticket = %ticket.id, workspace = %ws.name, "Claimed Queued → InDevelopment");
        // Best-effort and non-fatal: the pin only preserves the engineer session
        // across bounces/resets, and the stage dispatch writes it again. A custom role in the
        // engineer's place pins under its own token, so a changed assignment starts fresh. An
        // assignment that could not be read pins nothing: the shipped token would protect a session
        // the stage will not resume.
        let development = folder
            .slots
            .get(&Slot::InDevelopment)
            .and_then(|role| role.clone().run());
        if let Some(development) = development
            && let Err(e) = crate::jobs::upsert_session_pin(
                &crate::session::store().conn,
                &ticket.id,
                &ticket.title,
                crate::outcome::Outcome::Running,
                crate::jobs::AgentKind::Engineer,
                &development.pin_role(),
                development.name(),
            )
            .await
        {
            warn!(
                ticket = %ticket.id,
                error = ?e,
                "Failed to upsert engineer session pin — session continuity across bounces/resets degraded",
            );
        }
    }
}

/// Neutral reason for a phase-gate bail (transients are not misattributed).
const PHASE_GATE_BAIL_REASON: &str = "ticket not in expected phase";

/// Maximum tolerated bounces from the post-development stages before the
/// ticket fails (the 11th bounce fails). Enforced by the unified bounce path.
pub const MAX_BOUNCES: usize = 10;

/// GUI bounce-badge escalation threshold: at or below this many bounces the
/// badge stays muted (the ticket id color); above it, the badge uses the
/// prereq-indicator warning yellow. The mid-point of the [`MAX_BOUNCES`] cap,
/// deliberately independent of the Manager's notice grid.
pub const BOUNCE_BADGE_WARNING_THRESHOLD: usize = 5;

/// Every [`BOUNCE_NOTICE_INTERVAL`]-th return to development the Manager gets a
/// bounce warning — the 2nd, 4th, 6th, 8th and 10th at the current
/// [`MAX_BOUNCES`]. See [`bounce_notice_mark`].
const BOUNCE_NOTICE_INTERVAL: usize = 2;

/// Returns `true` if the ticket is in the expected phase (safe to proceed).
/// Returns `false` otherwise — the ticket may have been moved externally,
/// not found in the database, or a database error occurred. Fail-closed.
#[must_use]
async fn is_ticket_in_phase(ticket_id: &str, expected_phase: TicketPhase) -> bool {
    matches!(
        ticket_left_phase(ticket_id, expected_phase).await,
        Some(false)
    )
}

/// Whether the ticket provably left `expected_phase`: `Some(true)` when the board says it did (or
/// holds no such ticket), `Some(false)` when it is still there, `None` when the board cannot be
/// read — a fault, which is no evidence either way. A wait keeps waiting on `None`; a stage gate
/// treats it as "not this stage" ([`is_ticket_in_phase`]).
pub(crate) async fn ticket_left_phase(
    ticket_id: &str,
    expected_phase: TicketPhase,
) -> Option<bool> {
    match board().get_ticket_phase(ticket_id).await {
        Ok(Some(phase)) => {
            let left = phase != expected_phase;
            if left {
                debug!(
                    ticket = %ticket_id,
                    expected_phase = %expected_phase,
                    actual = %phase,
                    "Ticket moved externally — bailing out",
                );
            }
            Some(left)
        }
        Ok(None) => {
            debug!(ticket = %ticket_id, "Ticket not found — row missing (violates architecture invariant)");
            Some(true)
        }
        Err(e) => {
            warn!(ticket = %ticket_id, error = %e, "Failed to check ticket phase");
            None
        }
    }
}

/// Bail when the ticket is no longer in the expected phase: complete the phase
/// job and return `true` so the caller stops. Guards both a phase `run` entry
/// prologue (the puller re-drove this job after a transition) and a mid-round
/// body that a fresh attempt has superseded. Returns `false` to continue.
#[must_use]
async fn guard_job_phase(ticket_id: &str, expected: TicketPhase, job_id: &str) -> bool {
    if !is_ticket_in_phase(ticket_id, expected).await {
        if let Err(e) = crate::jobs::terminalize_job(&crate::session::store().conn, job_id).await {
            warn!(
                ticket = %ticket_id,
                job = %job_id,
                error = %e,
                "Failed to complete job after phase-moved",
            );
        }
        return true;
    }
    false
}

/// Controls whether a ticket transition triggers an immediate Manager
/// notification or is buffered for batched delivery.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum NotifyPolicy {
    Notify,
    Buffer,
}

#[derive(Debug)]
pub(crate) struct TransitionCtx<'t, 'l> {
    ticket: &'t Ticket,
    source: TicketPhase,
    target: TicketPhase,
    notify: NotifyPolicy,
    log_label: &'l str,
    actor: &'l str,
    /// True when this Failed transition was a bounce-breaker drain.
    breaker_trip: bool,
    /// The return-to-development count to report in the Manager's bounce
    /// warning; `Some` only on a bounce that lands on the notice grid, which is
    /// also what forces that bounce to notify immediately.
    bounce_notice: Option<i64>,
}

impl<'t, 'l> TransitionCtx<'t, 'l> {
    fn new(
        ticket: &'t Ticket,
        source: TicketPhase,
        target: TicketPhase,
        notify: NotifyPolicy,
        log_label: &'l str,
        actor: &'l str,
    ) -> Self {
        Self {
            ticket,
            source,
            target,
            notify,
            log_label,
            actor,
            breaker_trip: false,
            bounce_notice: None,
        }
    }
    fn notifying(
        ticket: &'t Ticket,
        source: TicketPhase,
        target: TicketPhase,
        log_label: &'l str,
        actor: &'l str,
    ) -> Self {
        Self::new(
            ticket,
            source,
            target,
            NotifyPolicy::Notify,
            log_label,
            actor,
        )
    }
    pub(crate) fn buffered(
        ticket: &'t Ticket,
        source: TicketPhase,
        target: TicketPhase,
        log_label: &'l str,
        actor: &'l str,
    ) -> Self {
        Self::new(
            ticket,
            source,
            target,
            NotifyPolicy::Buffer,
            log_label,
            actor,
        )
    }
    fn with_breaker(mut self, breaker_trip: bool) -> Self {
        self.breaker_trip = breaker_trip;
        self
    }
    fn with_bounce_notice(mut self, bounce_notice: Option<i64>) -> Self {
        self.bounce_notice = bounce_notice;
        self
    }
}

#[must_use]
async fn with_comment_and_transition<F>(ctx: TransitionCtx<'_, '_>, write_comments: F) -> Outcome
where
    F: AsyncFnOnce(&TxGuard<'_>) -> anyhow::Result<()>,
{
    let outcome = match crate::db::with_tx_outcome(
        &board().conn,
        &ctx.ticket.id,
        ctx.log_label,
        async move |tx| {
            write_comments(tx).await?;
            BoardStore::transition_to_tx(
                tx,
                &ctx.ticket.id,
                Some(ctx.source),
                ctx.target,
                ctx.actor,
            )
            .await
        },
    )
    .await
    {
        Ok(true) => Outcome::Done,
        Ok(false) => {
            debug!(
                ticket = %ctx.ticket.id,
                "{}: ticket moved externally while in {} — finalization skipped (nothing written)",
                ctx.log_label, ctx.source,
            );
            Outcome::Superseded
        }
        Err(e) => {
            warn!(
                ticket = %ctx.ticket.id,
                error = ?e,
                "{}: transition to {} failed",
                ctx.log_label, ctx.target,
            );
            Outcome::Failed
        }
    };

    if matches!(outcome, Outcome::Done) {
        match ctx.notify {
            NotifyPolicy::Notify => notify_ticket(&ctx).await,
            // Buffer: the transition is materialized by the CDC-driven chronicle
            // subscriber and delivered on the next drain.
            NotifyPolicy::Buffer => {}
        }
    }
    outcome
}

/// Post `text` as the stage's comment and apply the context's transition, both in one commit.
/// `role_name` is the custom role that staffs the stage, snapshotted beside the role token; `None`
/// for the shipped role.
#[must_use]
async fn comment_and_transition(
    ctx: TransitionCtx<'_, '_>,
    role: &str,
    role_name: Option<&str>,
    text: &str,
) -> Outcome {
    let ticket = ctx.ticket;
    with_comment_and_transition(ctx, async |tx| {
        BoardStore::add_comment_tx(tx, &ticket.id, role, role_name, text).await?;
        Ok(())
    })
    .await
}

async fn comment_and_transition_or_bail(
    ctx: TransitionCtx<'_, '_>,
    role: &str,
    role_name: Option<&str>,
    text: &str,
    message: &str,
) {
    let ticket_id = &ctx.ticket.id;
    let target = ctx.target;
    if !matches!(
        comment_and_transition(ctx, role, role_name, text).await,
        Outcome::Done
    ) {
        return;
    }
    info!(ticket = %ticket_id, target = %target, "{message}");
}

#[must_use]
async fn resolve_ticket_workspace(ticket: &Ticket, log_label: &str) -> Option<Workspace> {
    match crate::workspace::get_by_name(&ticket.workspace_name).await {
        Ok(Some(ws)) => Some(ws),
        Ok(None) => {
            warn!(
                ticket = %ticket.id,
                workspace_name = %ticket.workspace_name,
                "Workspace not found for ticket — {log_label}",
            );
            None
        }
        Err(e) => {
            warn!(
                ticket = %ticket.id,
                workspace_name = %ticket.workspace_name,
                error = %e,
                "Failed to look up workspace for ticket — {log_label}",
            );
            None
        }
    }
}

/// Leave the phase job in place for the unpause re-drive after a cooperative
/// pause-freeze, and mark any still-`launched` roster rows `failed` (via
/// [`crate::jobs::interrupt_phase_job_roster`]) so the puller can re-dispatch:
/// those rows carry the interrupted round's stored per-slot tasks, so they are
/// preserved for a slot-resume rather than discarded. Every source of the freeze
/// read the pause live itself, so what reaches this finalizer is the freeze that
/// was in force when the work stopped — even if the workspace is resumed between
/// that read and this call.
async fn pause_freezing(ticket: &Ticket, job_id: &str) {
    info!(
        ticket = %ticket.id,
        "Phase round paused — leaving job in place for the unpause re-drive"
    );
    if let Err(e) =
        crate::jobs::interrupt_phase_job_roster(&crate::session::store().conn, job_id).await
    {
        warn!(ticket = %ticket.id, job = %job_id, error = %e, "Failed to mark paused agents on pause-freeze");
    }
}

fn paused_workspace_sentence() -> &'static str {
    "every round on a ticket stops and no pipeline stage advances until the workspace is resumed"
}

/// The `{{workspace_status}}` fragment of the failed-ticket notice: whether the workspace is
/// paused. The three workspace-stop notices state their pause facts of their own
/// ([`notice`]): they report two independent facts — whether the failure stopped the workspace
/// and whether it is paused now — where this one only appends the current state.
fn pause_status_sentence(paused: bool) -> String {
    if paused {
        format!("The workspace is paused — {}.", paused_workspace_sentence())
    } else {
        "The workspace was not paused.".to_string()
    }
}

/// Pause the workspace after a technical/agent failure so queued development
/// tickets are not claimed and don't cascade through the pipeline failing
/// identically one after another.
///
/// Returns `true` when this call paused the workspace, `false` when it was
/// already paused (the cooperative freeze is still signalled), could not be
/// resolved, or the service is shutting down (a shutdown-interrupted run must
/// never pause).
pub(crate) async fn pause_workspace_on_failure(ticket: &Ticket, reason: &str) -> bool {
    if crate::shutdown::aborting() {
        return false;
    }
    let Some(ws) = resolve_ticket_workspace(ticket, "auto-pause skipped").await else {
        return false;
    };
    if ws.paused {
        // Already frozen — the owner's pause, or a stage death's, which may have landed
        // without signalling the registry. Signal it here so the freeze stops in-flight
        // ticket agents at their next round boundary at every workspace status, not just the
        // ones that went through `set_paused`.
        crate::agent::registry::AGENT_REGISTRY.cancel_by_workspace_pause(&ws.name);
        return false;
    }
    match crate::workspace::store().set_paused(&ws.name, true).await {
        Ok(()) => {
            info!(
                ticket = %ticket.id,
                workspace = %ws.name,
                reason,
                "Workspace auto-paused after failure"
            );
            true
        }
        Err(e) => {
            warn!(
                ticket = %ticket.id,
                workspace = %ws.name,
                reason,
                error = %e,
                "Failed to auto-pause workspace after technical failure",
            );
            false
        }
    }
}

/// Hard technical failure at a phase: destroy the CURRENT attempt (its phase
/// job) so the puller creates a FRESH one from scratch. Cancels any orphaned
/// ticket agents, stops the workspace for the death, and deletes the phase job.
/// Leaves no ticket comment — ticket history carries stage conclusions only.
/// Consumes no bounce budget.
///
/// `death` is the stage death to report, or `None` when the round is not one — an
/// analysis attempt (whose death stops nothing) or a round cut short by a
/// cancellation, a shutdown or a drain. A death's notice and the pause it explains
/// commit together ([`notice::stop_workspace`]), so a crash between them cannot
/// leave a frozen workspace with nobody told. A round that failed with no
/// reportable death still stops an implementation phase, silently: a cut-short
/// round is not a stage death.
async fn reset_phase_attempt(
    ticket: &Ticket,
    phase: TicketPhase,
    job_id: &str,
    death: Option<notice::Cause>,
) {
    crate::agent::registry::AGENT_REGISTRY.cancel_by_ticket_id(&ticket.id);
    // The attempt's stages end with it: a round one left running, or a result it queued, must not
    // be consumed by the fresh attempt.
    if let Err(e) = crate::jobs::end_ticket_stages(&crate::session::store().conn, &ticket.id).await
    {
        warn!(ticket = %ticket.id, error = %e, "Failed to end a reset stage's sessions");
    }
    match (death, notice::Stage::of_phase(phase)) {
        (Some(cause), Some(stage)) => notice::stop_workspace(ticket, stage, cause, job_id).await,
        _ if phase.is_pipeline_occupied() => {
            pause_workspace_on_failure(ticket, "a stage round failed without a reportable death")
                .await;
        }
        _ => {}
    }
    let _ = crate::jobs::terminalize_job(&crate::session::store().conn, job_id).await;
}

/// Discard a parallel round member's per-attempt session when its run died on
/// the very first request. The slot id (`ticket_{ticket_id}_{idx}_{suffix}_{role}`,
/// see [`agent_id`]) is attempt-scoped — never an engineer/sanitation pin or a
/// maintainer/analyze/user session — and a session with no assistant row never
/// became resumable, so keeping it would only list an empty dead session.
///
/// A session that already holds an assistant row is kept, and so is one whose
/// rows cannot be read (nothing is deleted on an unproven-empty session).
async fn discard_failed_first_request_session(ticket_id: &str, agent: &Agent) {
    if !agent.failed_technically() {
        return;
    }
    let store = crate::session::store();
    let produced_output = match store.last_assistant_created_at(&agent.agent_id).await {
        Ok(last) => last.is_some(),
        Err(e) => {
            warn!(
                ticket = %ticket_id,
                agent = %agent.agent_id,
                error = %e,
                "Failed to check whether the failed round member's session ever produced output — keeping it",
            );
            return;
        }
    };
    if produced_output {
        return;
    }
    let deleted = match store.delete(&agent.agent_id).await {
        Ok(deleted) => deleted,
        Err(e) => {
            warn!(
                ticket = %ticket_id,
                agent = %agent.agent_id,
                error = %e,
                "Failed to discard the session of a round member whose first request failed",
            );
            return;
        }
    };
    if deleted {
        info!(
            ticket = %ticket_id,
            agent = %agent.agent_id,
            "Discarded the empty session of a round member whose first request failed",
        );
    }
}

async fn last_comment_as_failure_details(ticket_id: &str) -> String {
    match board().get_comments(ticket_id).await {
        Ok(comments) => comments.last().map_or_else(
            || "(unknown failure reason)".to_string(),
            |c| c.content.clone(),
        ),
        Err(_) => "(unknown failure reason)".to_string(),
    }
}

/// Join the blocks that live inside the notification envelope, separated by the
/// blank line the sessions view reads block boundaries from.
fn envelope_body(blocks: &[String]) -> String {
    blocks
        .iter()
        .map(|block| block.trim())
        .filter(|block| !block.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// Whether a transition's notification carries the ticket header — the
/// transition line, the separator and the ticket's id, title and new phase.
/// Keyed on the target phase: every other notification names its ticket in a
/// block of its own, so nothing else can acquire a header by accident.
fn carries_header(target: TicketPhase) -> bool {
    matches!(
        target,
        TicketPhase::Planning | TicketPhase::Done | TicketPhase::Failed
    )
}

/// Hand the Manager a notification about a ticket transition: the envelope with the digest of the
/// transition that triggered it, plus the extra block the transition context calls for — the
/// failure-triage block on a Failed transition, or the bounce warning on a return to development
/// that lands on the ticket's notice grid. It rides the one durable outbox, so a transition that
/// committed is not lost to a restart before the Manager's turn.
async fn notify_ticket(ctx: &TransitionCtx<'_, '_>) {
    let ticket = ctx.ticket;
    let Some(ws) = resolve_ticket_workspace(ticket, "skipping notification").await else {
        error!(
            ticket = %ticket.id,
            workspace_name = %ticket.workspace_name,
            "Workspace resolution failed — notification skipped"
        );
        return;
    };

    let transition_log = format!(
        "[{}] {}: {} → {}",
        ctx.actor,
        ticket.id,
        ctx.source.as_ref(),
        ctx.target.as_ref(),
    );

    // The chronicle row for the just-committed transition is materialized by the
    // CDC drainer (synchronous materializer). Flush it now so the transition that
    // triggered this notification is present in the <ticket-updates> block rather
    // than deferred to a later drain.
    if let Err(e) = crate::db::cdc::drain_once(&board().conn).await {
        tracing::warn!(
            ticket = %ctx.ticket.id,
            error = %e,
            "CDC flush before Manager notification failed",
        );
    }

    let drained = crate::pipeline::chronicle::drain(&ws.name).await;
    let mut blocks = vec![drained];

    if ctx.target == TicketPhase::Failed {
        let failure_details = last_comment_as_failure_details(&ticket.id).await;
        // The rework budget is described only in the Manager's own instructions, so a failure
        // it stopped says so here; the pause state is appended, never replaced.
        let mut workspace_status = pause_status_sentence(ws.paused);
        if ctx.breaker_trip {
            workspace_status = format!(
                "The rework budget was exhausted, so all the other tickets were moved back \
                 from Queued to Planning. {workspace_status}"
            );
        }

        blocks.push(substitute(
            &load_prompt("pipeline/failure_notification.md"),
            &[
                ("{{failure_details}}", &failure_details),
                ("{{workspace_status}}", &workspace_status),
            ],
        ));
    }

    if let Some(bounce_count) = ctx.bounce_notice {
        blocks.push(substitute(
            &load_prompt("pipeline/bounce_warning.md"),
            &[
                ("{{ticket_id}}", &ticket.id),
                ("{{bounce_count}}", &bounce_count.to_string()),
            ],
        ));
    }

    let template = if carries_header(ctx.target) {
        "pipeline/notification.md"
    } else {
        "pipeline/notification_no_header.md"
    };
    let message = substitute(
        &load_prompt(template),
        &[
            ("{{ticket_id}}", &ticket.id),
            ("{{ticket_title}}", &ticket.title),
            ("{{ticket_phase}}", ctx.target.as_ref()),
            ("{{transition_log}}", &transition_log),
            ("{{body}}", &envelope_body(&blocks)),
        ],
    );

    let agent_id = crate::address::AgentAddress::manager(ws.name.clone()).id();
    message_router::stamp_and_route(
        message_router::AgentJob {
            content: message,
            workspace_name: ws.name,
            user_name: String::new(),
            channel: String::new(),
            kind: message_router::MessageKind::TicketNotify,
            role: crate::Role::Manager,
            reply_target: None,
            pending_job_id: None,
            pause_notice_id: None,
            originating_workspace: None,
            custom_role: None,
            reply_to_custom: None,
            urgent: false,
            extract: None,
            suppressed: false,
        },
        &agent_id,
        "ticket-notify",
    )
    .await;
}

/// Register an agent in the message router and write a job-bound launched
/// roster row so mid-run comments route to it and the re-dispatch guard blocks. `role_name` names
/// the custom role that runs the slot, `None` for the shipped role.
async fn register_running_agent(
    ticket_id: &str,
    job_id: &str,
    agent_id: &str,
    kind: crate::jobs::AgentKind,
    role_name: Option<&str>,
    warn_message: &str,
) -> tokio::sync::mpsc::UnboundedReceiver<message_router::AgentJob> {
    let incoming_rx = message_router::register_agent(agent_id);

    if let Err(e) = crate::jobs::upsert_job_agent(
        &crate::session::store().conn,
        job_id,
        agent_id,
        kind,
        role_name,
        crate::outcome::Outcome::Running,
    )
    .await
    {
        warn!(
            ticket = %ticket_id,
            agent = agent_id,
            job = job_id,
            error = ?e,
            "{warn_message}",
        );
    }

    incoming_rx
}

/// The agent id of a ticket phase roster slot: the ticket's own address with the slot's
/// `_{idx}_{suffix}` folded into the ticket key. `role_token` is the shipped role's name, or
/// `engineer~myrole` for a stage staffed by a custom role — a changed assignment is a different
/// session.
#[must_use]
fn agent_id(ticket_id: &str, idx: i64, suffix: &str, role_token: &str) -> String {
    crate::address::AgentAddress::ticket(
        format!("{ticket_id}_{idx}_{suffix}"),
        role_token.to_string(),
    )
    .id()
}

/// Render the FINAL per-agent task for a ticket phase roster slot: the work
/// prompt plus the slot's share of the cohort's directions (see
/// [`crate::prompt::deal_sections`]).
#[must_use]
fn agent_slot_task(prompt: &str, angles: &[String], count: usize, k: usize) -> String {
    let assigned = crate::prompt::deal_sections(angles, count, k);
    if assigned.is_empty() {
        prompt.to_string()
    } else {
        format!("{prompt}\n\n{assigned}")
    }
}

/// Read a phase roster for slot-resume detection, bailing on read failure.
///
/// A read failure must NOT degrade to a fresh dispatch: doing so would
/// re-derive a new-suffix roster and orphan the interrupted round's rows.
/// Returns `None` after warning — the caller returns and lets the poller
/// re-drive (the job stays occupied, with no running agents, so
/// re-dispatch is safe).
async fn read_roster_or_bail(ticket_id: &str, job_id: &str) -> Option<Vec<crate::jobs::AgentRow>> {
    match crate::jobs::list_agents_for_job(&crate::session::store().conn, job_id).await {
        Ok(roster) => Some(roster),
        Err(e) => {
            warn!(ticket = %ticket_id, job = %job_id, error = %e, "Failed to read phase roster — bailing to preserve interrupted round");
            None
        }
    }
}

/// Whether a stored roster's rows were all written by `role_name`'s staffing. A roster naming
/// another custom role belongs to an assignment this stage no longer runs: resuming it would
/// continue sessions whose instructions and tools are not this round's, so the round re-runs whole
/// instead — the same line a changed [`Staffed::pin_role`] draws for a stage's own session.
#[must_use]
fn roster_matches_staffing<'a>(
    rows: impl IntoIterator<Item = &'a crate::jobs::AgentRow>,
    role_name: Option<&str>,
) -> bool {
    rows.into_iter()
        .all(|row| row.role_name.as_deref() == role_name)
}

/// Build a batch of [`AgentSlot`]s using the canonical agent-id format and the
/// direction-dealing rule. `role_token` is the staffing's pin role ([`Staffed::pin_role`]).
#[must_use]
fn build_agent_slots(
    ticket_id: &str,
    role_token: &str,
    prompt: &str,
    angles: &[String],
    start_idx: i64,
    count: usize,
) -> Vec<AgentSlot> {
    let suffix = crate::generate_suffix();
    let mut slots = Vec::with_capacity(count);
    for k in 0..count {
        let idx = start_idx + i64::try_from(k).unwrap_or(i64::MAX);
        let agent_id = agent_id(ticket_id, idx, &suffix, role_token);
        let task = agent_slot_task(prompt, angles, count, k);
        slots.push(AgentSlot {
            idx,
            agent_id,
            task,
            status: crate::outcome::Outcome::Running,
            outcome: None,
        });
    }
    slots
}

/// Build an [`AgentSlot`] from a stored roster row — the slot-resume
/// counterpart to [`build_agent_slots`]. Reuses the durable agent id, idx, task,
/// status and outcome so an interrupted round continues in place instead of
/// re-deriving a fresh roster with a new suffix.
#[must_use]
fn agent_slot_from_roster_row(r: &crate::jobs::AgentRow) -> AgentSlot {
    AgentSlot {
        idx: r.idx.unwrap_or(0),
        agent_id: r.agent_id.clone(),
        task: r.task.clone(),
        status: crate::outcome::Outcome::parse(&r.status)
            .unwrap_or(crate::outcome::Outcome::Failed),
        outcome: r.outcome.clone(),
    }
}

/// Write a round's roster — one `(kind, role_name, slots)` cohort per dispatch group — as
/// launched rows (with their idx) so the re-dispatch guard blocks and mid-run
/// comments route to the agents. The kind is the row's own cohort label, which
/// is what the resume path reads a round's cohorts back from; `role_name` is the custom role that
/// staffs the cohort, `None` for the shipped one.
///
/// The whole batch is ONE transaction: the roster is the round's durable plan,
/// so a half-written plan (a mid-batch failure or crash) must never exist — a
/// caller that cannot write the whole roster bails instead of running a round
/// whose composition the resume path could misread.
async fn insert_round_slots(
    job_id: &str,
    cohorts: &[(crate::jobs::AgentKind, Option<&str>, &[AgentSlot])],
) -> anyhow::Result<()> {
    let conn = &crate::session::store().conn;
    let tx = conn.begin_tx().await?;
    for (kind, role_name, slots) in cohorts {
        for slot in *slots {
            tx.execute(
                crate::jobs::AGENT_INSERT_SQL,
                crate::jobs::agent_params(
                    job_id,
                    &slot.agent_id,
                    *kind,
                    Some(slot.idx),
                    &slot.task,
                    *role_name,
                ),
            )
            .await?;
        }
    }
    tx.commit().await?;
    Ok(())
}

/// Re-arm every slot in `cohorts` that has not completed, so mid-run comment
/// routing and the Running Agents view track the resumed members.
///
/// Resume-only: the call also stamps the job's updated time, so a fresh round
/// (whose slots are already launched) must not call it. A cohort whose slots
/// all completed is a no-op.
async fn rearm_resumed_slots(ticket_id: &str, job_id: &str, stage: &str, cohorts: &[&[AgentSlot]]) {
    let not_done: Vec<String> = cohorts
        .iter()
        .flat_map(|cohort| cohort.iter())
        .filter(|slot| slot.status != crate::outcome::Outcome::Done)
        .map(|slot| slot.agent_id.clone())
        .collect();
    let conn = &crate::session::store().conn;
    if let Err(e) = crate::jobs::rearm_roster_launched(conn, job_id, &not_done).await {
        warn!(ticket = %ticket_id, job = %job_id, stage = %stage, error = %e, "Failed to re-arm resumed round slots");
    }
}

async fn checkpoint_parallel_outcomes(
    ticket_id: &str,
    job_id: &str,
    launched: &[&AgentSlot],
    run_results: &[MemberOutcome],
) -> std::collections::HashMap<String, MemberOutcome> {
    let conn = &crate::session::store().conn;
    let mut by_agent = std::collections::HashMap::with_capacity(launched.len());
    for (slot, result) in launched.iter().zip(run_results) {
        let outcome = serialize_verdict_outcome(&result.verdict);
        // A ParseFailed member must be treated as not-Done (re-run on a resume)
        // — it did produce a response but the extraction failed, so its stored
        // outcome is only a diagnostic dump, not a completed verdict.
        let status = if result.verdict.is_technical_failure() {
            crate::outcome::Outcome::Failed
        } else {
            crate::outcome::Outcome::Done
        };
        if let Err(e) =
            crate::jobs::write_agent_outcome(conn, job_id, &slot.agent_id, status, Some(&outcome))
                .await
        {
            warn!(
                ticket = %ticket_id,
                job = %job_id,
                agent = %slot.agent_id,
                error = %e,
                "Failed to checkpoint agent outcome",
            );
        }
        by_agent.insert(slot.agent_id.clone(), result.clone());
    }
    by_agent
}

fn assemble_parallel_results(
    slots: &[AgentSlot],
    by_agent: &std::collections::HashMap<String, MemberOutcome>,
) -> Vec<MemberOutcome> {
    let mut results = Vec::with_capacity(slots.len());
    for slot in slots {
        if slot.status == crate::outcome::Outcome::Done {
            results.push(MemberOutcome::of_verdict(deserialize_verdict_outcome(
                slot.outcome.as_deref().unwrap_or(""),
            )));
        } else if let Some(r) = by_agent.get(slot.agent_id.as_str()) {
            results.push(r.clone());
        } else {
            unreachable!("every non-Done slot is launched and recorded 1:1 in by_agent");
        }
    }
    results
}

/// Run the given agent slots in parallel, then extract structured verdicts from
/// their responses. Returns `(results, paused)` — `paused` is a typed signal
/// that any member stopped at its pause boundary. Each result carries whether its
/// member was cut short rather than failing, so a cancellation or a phase-gate
/// bail is never reported as a stage death.
///
/// Every member runs the cohort's staffing: its role, and — for a custom role — the launch built
/// per agent id, so each slot is the same stage run as the role's own instructions and tools.
///
/// `resume` marks a slot-resume round: not-Done slots are re-run with
/// session-continuation semantics (their stored tasks were already seeded), so
/// the message is suppressed when the persisted session already holds the task,
/// and the leader-stagger is skipped (the sessions have already diverged).
///
/// Session cleanup for a failed member: [`discard_failed_first_request_session`].
#[expect(clippy::too_many_arguments, clippy::too_many_lines)]
async fn run_parallel_agents(
    ticket: &Arc<Ticket>,
    ws: &Workspace,
    staffed: &Staffed,
    extraction_prompt: &str,
    extract_mode: ExtractionMode,
    job_id: &str,
    slots: &[AgentSlot],
    expected_phase: TicketPhase,
    resume: bool,
) -> (Vec<MemberOutcome>, bool) {
    let launched: Vec<&AgentSlot> = slots
        .iter()
        .filter(|s| s.status != crate::outcome::Outcome::Done)
        .collect();
    let receivers: Vec<_> = launched
        .iter()
        .map(|s| message_router::register_agent(&s.agent_id))
        .collect();

    {
        let members: Vec<_> = launched
            .iter()
            .zip(receivers)
            .map(|(slot, rx)| {
                let ticket = Arc::clone(ticket);
                let ws = ws.clone();
                let extraction_prompt = extraction_prompt.to_string();
                let extract_mode = extract_mode.clone();
                let agent_id = slot.agent_id.clone();
                let task = slot.task.clone();
                // A custom role's run carries its own instructions, tools and stage; a shipped
                // role has none and runs as itself.
                let run = staffed.run_as(&agent_id).map(crate::agent::RunAs::Staffed);
                let role = staffed.role();
                move |round: crate::agent::RoundOpts| async move {
                    if !is_ticket_in_phase(&ticket.id, expected_phase).await {
                        if let Some(notify) = &round.first_call_notify {
                            notify.notify_one();
                        }
                        message_router::unregister_agent(&agent_id);
                        // A bail, not a death: the ticket moved on, so the round is superseded.
                        return MemberOutcome {
                            verdict: ParallelVerdict::NoResponse(PHASE_GATE_BAIL_REASON.to_string()),
                            paused: false,
                            cut_short: true,
                            class: None,
                            attempts: None,
                        };
                    }
                    // Session-non-emptiness discriminator: a resumed slot whose
                    // session already holds the task continues with an empty
                    // message (no duplicate task-prompt append); a missing/empty
                    // session dispatches fresh with the stored task.
                    let has_session =
                        resume && crate::session::store().has_content(&agent_id).await;
                    let (mut agent, response) = run_agent(
                        agent_id.clone(),
                        role,
                        &ws,
                        crate::work_unit::WorkUnit::of_ticket(std::sync::Arc::clone(&ticket)),
                        &[if has_session { "" } else { task.as_str() }],
                        String::new(),
                        String::new(),
                        Some(rx),
                        resume,
                        Some(round),
                        run,
                    )
                    .await;

                    let response = response.unwrap_or_default();
                    if response.is_empty() {
                        // A cooperative pause-freeze is a TYPED signal captured
                        // immutably at the agent's LLM-boundary bail (the run's
                        // obeyed record in `crate::stop::Stop` is never cleared by
                        // an unpause, unlike the live request): the agent stopped
                        // rather than failing. It is not a technical failure.
                        if agent.is_paused_frozen() {
                            MemberOutcome {
                                verdict: ParallelVerdict::NoResponse("agent paused".to_string()),
                                paused: true,
                                cut_short: true,
                                class: None,
                                attempts: None,
                            }
                        } else {
                            let reason = agent.failure_reason("agent produced no response");
                            let cut_short = agent.cut_short();
                            discard_failed_first_request_session(&ticket.id, &agent).await;
                            MemberOutcome {
                                verdict: ParallelVerdict::NoResponse(reason),
                                paused: false,
                                cut_short,
                                class: agent.failure_class,
                                attempts: agent.failure_attempts,
                            }
                        }
                    } else {
                        let verdict = match &extract_mode {
                            ExtractionMode::ScoreVerdict => agent
                                .extract_verdict::<crate::Verdict>(
                                    &extraction_prompt,
                                    Some(&validate_verdict_score),
                                    None,
                                )
                                .await
                                .map(ParallelVerdict::Verdict),
                            ExtractionMode::ScorelessVerdict => agent
                                .extract_verdict::<crate::AnalysisVerdict>(
                                    &extraction_prompt,
                                    None,
                                    None,
                                )
                                .await
                                .map(ParallelVerdict::Analysis),
                            ExtractionMode::BlockerVerification { blockers } => {
                                let blockers = std::sync::Arc::clone(blockers);
                                let validator = move |v: &crate::BlockerVerificationVerdict| {
                                    validate_blocker_verification(v, &blockers)
                                };
                                agent
                                    .extract_verdict::<crate::BlockerVerificationVerdict>(
                                        &extraction_prompt,
                                        Some(&validator),
                                        None,
                                    )
                                    .await
                                    .map(ParallelVerdict::BlockerVerification)
                            }
                        };
                        match verdict {
                            Ok(v) => MemberOutcome::of_verdict(v),
                            Err(e) => {
                                warn!(
                                    ticket = %ticket.id,
                                    agent = %agent_id,
                                    error = %crate::util::failure_detail(
                                        &format!("{e:#}"),
                                        "round member extraction",
                                    ),
                                    "Round member produced a response but its verdict could not be extracted",
                                );
                                MemberOutcome {
                                    verdict: ParallelVerdict::ParseFailed(e),
                                    paused: false,
                                    // An extraction cut short by a cancellation is not a death:
                                    // the same exclusion every other member applies.
                                    cut_short: agent.cut_short(),
                                    class: None,
                                    attempts: None,
                                }
                            }
                        }
                    }
                }
            })
            .collect();
        let handles = crate::agent::spawn_staggered_round(members, resume).await;
        let mut run_results: Vec<MemberOutcome> = Vec::with_capacity(handles.len());
        let mut paused = false;
        for handle in handles {
            match handle.await {
                Ok(outcome) => {
                    paused |= outcome.paused;
                    run_results.push(outcome);
                }
                Err(e) => {
                    run_results.push(MemberOutcome::of_verdict(round_member_failed(
                        &ticket.id, e,
                    )));
                }
            }
        }

        let by_agent =
            checkpoint_parallel_outcomes(&ticket.id, job_id, &launched, &run_results).await;
        (assemble_parallel_results(slots, &by_agent), paused)
    }
}

fn raw_response_dump_section(failure: &crate::retry::RetryExhausted) -> String {
    match failure.last_raw.as_deref() {
        Some(text) if !text.trim().is_empty() => format!(
            "Raw agent response (last attempt):\n```\n{}\n```",
            crate::util::truncate_sandwich(
                text,
                crate::util::FAILURE_DETAIL_CAP,
                "verdict response"
            )
        ),
        Some(_) => "Final attempt was a tool call — no text response produced.".to_string(),
        None => format!(
            "Extraction failed after {} attempt(s) — final failure: {} ({})",
            failure.failures.len(),
            failure.final_class.label(),
            failure.detail,
        ),
    }
}

/// The single-agent stage rounds sharing one run tail (each driven by a
/// permanently-NULL-seat session pin): engineer and sanitation.
#[derive(Clone, Copy)]
enum StageRunKind {
    Engineer,
    Sanitation,
}

impl StageRunKind {
    fn agent_kind(self) -> crate::jobs::AgentKind {
        match self {
            Self::Engineer => crate::jobs::AgentKind::Engineer,
            Self::Sanitation => crate::jobs::AgentKind::Sanitation,
        }
    }
}

/// Run one stage's single agent in the stage's own session pin. `staffed` is who staffs the
/// stage: its role, its launch when a custom role runs it, and the name recorded beside the stage's
/// role on the roster row and in the stage's comment.
async fn run_single_agent(
    agent_id: String,
    ws: &Workspace,
    ticket: &std::sync::Arc<Ticket>,
    message: &str,
    incoming_rx: tokio::sync::mpsc::UnboundedReceiver<message_router::AgentJob>,
    resume: bool,
    staffed: &Staffed,
) -> (Agent, Option<String>) {
    run_agent(
        agent_id.clone(),
        staffed.role(),
        ws,
        crate::work_unit::WorkUnit::of_ticket(std::sync::Arc::clone(ticket)),
        &[message],
        String::new(),
        String::new(),
        Some(incoming_rx),
        resume,
        None,
        staffed.run_as(&agent_id).map(crate::agent::RunAs::Staffed),
    )
    .await
}

fn stage_drain_cut(ticket_id: &str, label: &str, response: Option<&str>) -> bool {
    let drain_cut = response.is_none() && crate::shutdown::aborting();
    if drain_cut {
        info!(
            ticket = %ticket_id,
            "{label} round cut short by drain — job stays launched for boot resume",
        );
    }
    drain_cut
}

async fn guard_stage(
    ticket_id: &str,
    phase: TicketPhase,
    label: &str,
    response: Option<&str>,
    job_id: &str,
) -> bool {
    if guard_job_phase(ticket_id, phase, job_id).await {
        return true;
    }
    if stage_drain_cut(ticket_id, label, response) {
        return true;
    }
    false
}

/// Run the stage-agent round tail shared by fresh dispatch. The NULL-seat
/// pin preserves the accumulated stage session across round-job deletion; a stage staffed by a
/// custom role pins under the role's own token, so a changed assignment starts a fresh session.
async fn run_stage_agent(
    ticket: &std::sync::Arc<Ticket>,
    ws: &Workspace,
    job_id: &str,
    task: &str,
    kind: StageRunKind,
    staffed: &Staffed,
) {
    let pin_role = staffed.pin_role();
    if let Err(e) = crate::jobs::upsert_session_pin(
        &crate::session::store().conn,
        &ticket.id,
        task,
        crate::outcome::Outcome::Running,
        kind.agent_kind(),
        &pin_role,
        staffed.name(),
    )
    .await
    {
        warn!(
            ticket = %ticket.id,
            job = %job_id,
            error = ?e,
            "Failed to upsert {} session pin — session continuity across bounces/resets degraded",
            kind.agent_kind().as_str(),
        );
    }

    let agent_id = crate::jobs::session_pin_id(&ticket.id, &pin_role);
    let incoming_rx = register_running_agent(
        &ticket.id,
        job_id,
        &agent_id,
        kind.agent_kind(),
        staffed.name(),
        match kind {
            StageRunKind::Engineer => {
                "Failed to register running engineer — stale agent already cancelled at dispatch, proceeding without roster registration"
            }
            StageRunKind::Sanitation => {
                "Failed to register running sanitation agent — mid-run comments may not route"
            }
        },
    )
    .await;

    let message = task.to_string();
    let (mut agent, response) =
        run_single_agent(agent_id, ws, ticket, &message, incoming_rx, false, staffed).await;

    // The typed pause-freeze is an IMMUTABLE snapshot captured at the agent's
    // LLM-boundary bail (`is_paused_frozen`), so a workspace unpause racing in
    // after the bail cannot clear it — a frozen run is never misrouted to the
    // hard-failure/reset path.
    let paused = agent.is_paused_frozen();

    match kind {
        StageRunKind::Engineer => {
            finalize_engineer_stage(
                ticket,
                &mut agent,
                response.as_deref(),
                job_id,
                staffed.name(),
                paused,
            )
            .await;
        }
        StageRunKind::Sanitation => {
            finalize_sanitation_stage(
                ticket,
                &mut agent,
                response.as_deref(),
                job_id,
                ws,
                staffed.name(),
                paused,
            )
            .await;
        }
    }
}

/// Persist the phase job's dispatch task at dispatch time. Phase dispatch
/// re-derives its prompt from live state, so this stored value is not read for
/// re-dispatch. Best-effort.
async fn sync_phase_job_task(
    conn: &crate::db::Connection,
    ticket_id: &str,
    job_id: &str,
    task: &str,
) {
    if let Err(e) = crate::jobs::update_phase_job_task(conn, job_id, task).await {
        warn!(
            ticket = %ticket_id,
            job = %job_id,
            error = %e,
            "Failed to sync phase job task",
        );
    }
}

/// Clear the prior stage's running-agent roster rows at a stage-completion
/// handoff, unblocking re-dispatch. Best-effort.
async fn clear_implementation_roster(conn: &crate::db::Connection, job_id: &str, ticket_id: &str) {
    if let Err(e) = crate::jobs::clear_launched_agents_for_job(conn, job_id).await {
        warn!(ticket = %ticket_id, job = %job_id, error = %e, "Failed to clear running agents on stage handoff");
    }
}

/// Comment posted when the bounce breaker trips: a fixed failure notice that
/// names the "circuit breaker" and the configured `MAX_BOUNCES` budget.
fn bounce_breaker_trip_comment() -> String {
    let max = MAX_BOUNCES;
    format!(
        "Failed after {max} bounces — ticket bounced back too many times \
         (circuit breaker, max: {max}). Ticket failed — Manager will triage."
    )
}

/// Returns true when bounce budget is exhausted (`bounce_count >= MAX_BOUNCES`).
#[must_use]
fn bounce_exhausted(bounce_count: i64) -> bool {
    usize::try_from(bounce_count).unwrap_or(usize::MAX) >= MAX_BOUNCES
}

/// The return-to-development count to report in the Manager's bounce warning
/// when the bounce being applied lands on the notice grid, or `None` when this
/// bounce carries no notice. `bounce_count` is the count *before* the increment,
/// so matching exactly (never `>=`) keeps each notice once-per-ticket and never
/// backfills a ticket already past a grid point.
#[must_use]
fn bounce_notice_mark(bounce_count: i64) -> Option<i64> {
    let next = bounce_count.checked_add(1)?;
    let n = usize::try_from(next).ok()?;
    (n % BOUNCE_NOTICE_INTERVAL == 0).then_some(next)
}

/// Move all other Queued tickets in the workspace to Planning after a breaker trip.
///
/// This is the visible half of the post-failure triage step, not the
/// enforcement: the hard guarantee that the workspace starts no new ticket
/// while a failed ticket awaits triage lives in the claim predicate
/// ([`BoardStore::claim_queued_for_development`]) and holds regardless of
/// whether this drain runs.
async fn drain_queued_siblings(ticket: &Ticket) {
    match board()
        .drain_queued_to_planning(&ticket.workspace_name, PIPELINE_ACTOR)
        .await
    {
        Ok(updated) if updated > 0 => {
            info!(
                ticket = %ticket.id,
                tickets = updated,
                workspace = %ticket.workspace_name,
                "Moved {updated} Queued ticket(s) to Planning after bounce breaker trip",
            );
        }
        Ok(_) => {
            debug!(
                ticket = %ticket.id,
                workspace = %ticket.workspace_name,
                "No Queued siblings to drain after bounce breaker trip",
            );
        }
        Err(e) => {
            warn!(
                ticket = %ticket.id,
                workspace = %ticket.workspace_name,
                error = %e,
                "Failed to move Queued tickets to Planning \
                 — breaker trip proceeds without moving siblings",
            );
        }
    }
}

/// Who authors a stage's failure comment: the stage's own role token, and the custom role that
/// staffs it when one does.
#[derive(Clone, Copy)]
struct Author<'a> {
    role: &'a str,
    name: Option<&'a str>,
}

/// Unified bounce for a non-success in either post-development stage.
/// Increments the shared bounce budget for EVERY such outcome. On exhaustion
/// the ticket trips to Failed (terminal); the phase job is deleted and the
/// puller re-drives.
/// On a non-exhausting bounce the ticket goes back to InDevelopment and the
/// phase job is deleted so the puller creates a fresh engineer attempt.
///
/// `log_label` is the stage phrase used in tracing (e.g. `"verification
/// failure"`); `author` authors the failure comment — the stage's role token and the custom role
/// that staffs it; `actor` is kept
/// separate as the transition's recorded identity (the stage's own token, e.g.
/// `"verification"`).
async fn bounce_to_development(
    ticket: &Ticket,
    source: TicketPhase,
    log_label: &str,
    author: Author<'_>,
    actor: &str,
    failure_comment: &str,
    job_id: &str,
) -> Outcome {
    let trip = bounce_exhausted(ticket.bounce_count);
    let bounce_notice = bounce_notice_mark(ticket.bounce_count);
    let target = if trip {
        TicketPhase::Failed
    } else {
        TicketPhase::InDevelopment
    };
    // A grid bounce notifies immediately rather than buffering for the next
    // drain — the notice only has value while the ticket still runs.
    let notify = if trip || bounce_notice.is_some() {
        NotifyPolicy::Notify
    } else {
        NotifyPolicy::Buffer
    };
    let trip_comment = trip.then(bounce_breaker_trip_comment);
    let ctx = TransitionCtx::new(ticket, source, target, notify, log_label, actor)
        .with_breaker(trip)
        .with_bounce_notice(bounce_notice);

    let outcome = with_comment_and_transition(ctx, async |tx| {
        if let Some(comment) = &trip_comment {
            BoardStore::add_comment_tx(tx, &ticket.id, SYSTEM_ROLE, None, comment).await?;
        }
        if !failure_comment.is_empty() {
            BoardStore::add_comment_tx(tx, &ticket.id, author.role, author.name, failure_comment)
                .await?;
        }
        if !trip {
            BoardStore::increment_bounce_count_tx(tx, &ticket.id).await?;
        }
        Ok(())
    })
    .await;

    if matches!(outcome, Outcome::Done) {
        let conn = &crate::session::store().conn;
        // Delete the phase job in both paths: a non-exhausting bounce gets a
        // fresh InDevelopment attempt from the puller on the next tick; a
        // tripped breaker leaves the ticket failed.
        let _ = crate::jobs::terminalize_job(conn, job_id).await;
        if trip {
            drain_queued_siblings(ticket).await;
            info!(
                ticket = %ticket.id,
                "Bounce circuit breaker tripped ({} bounces) — ticket failed",
                MAX_BOUNCES,
            );
        } else {
            info!(
                ticket = %ticket.id,
                target = %target,
                "{log_label} failed — engineer re-dispatched via the puller on a fresh attempt",
            );
        }
    }
    outcome
}

/// Re-drive the rounds a restart or a workspace unpause left behind: resolve each one's
/// workspace and spawn its resume. Silent — the work is already durable, so nothing is reported
/// to the owner unless the workspace it names is gone.
pub(crate) async fn resume_jobs(jobs: Vec<crate::jobs::ResumableJob>) {
    // Resume selected rounds (silent background resume); all remaining variants
    // are non-ticket envelope kinds carrying job_id + workspace_name.
    for stage in jobs {
        let (job_id, workspace_name) = match &stage {
            crate::jobs::ResumableJob::Research {
                job_id,
                workspace_name,
            }
            | crate::jobs::ResumableJob::Analyze {
                job_id,
                workspace_name,
                ..
            }
            | crate::jobs::ResumableJob::Implement {
                job_id,
                workspace_name,
                ..
            }
            | crate::jobs::ResumableJob::ResearchCleanup {
                job_id,
                workspace_name,
            } => (job_id, workspace_name),
        };
        let Ok(Some(workspace)) = crate::users::resolve_workspace(workspace_name).await else {
            warn!(
                job = %job_id,
                workspace = %workspace_name,
                "Resume workspace unresolvable — job left in place (deleted only by explicit abandon)",
            );
            continue;
        };
        match stage {
            crate::jobs::ResumableJob::Research { job_id, .. } => {
                info!(job = %job_id, "Resuming research run");
                tokio::spawn(async move {
                    crate::tools::research::resume_research_run(&job_id, &workspace).await;
                });
            }
            crate::jobs::ResumableJob::Analyze {
                job_id, exec_dir, ..
            } => {
                info!(job = %job_id, "Resuming analyze round");
                tokio::spawn(async move {
                    crate::tools::analyze::resume_analyze_round(
                        &job_id,
                        &workspace,
                        exec_dir.as_deref(),
                    )
                    .await;
                });
            }
            crate::jobs::ResumableJob::Implement {
                job_id, exec_dir, ..
            } => {
                info!(job = %job_id, "Resuming implement round");
                tokio::spawn(async move {
                    crate::tools::implement::resume_implement_round(
                        &job_id,
                        &workspace,
                        exec_dir.as_deref(),
                    )
                    .await;
                });
            }
            crate::jobs::ResumableJob::ResearchCleanup { job_id, .. } => {
                info!(job = %job_id, "Resuming research cleanup agent");
                tokio::spawn(async move {
                    crate::research_cleanup::resume_research_cleanup(&job_id, &workspace).await;
                });
            }
        }
    }
}
