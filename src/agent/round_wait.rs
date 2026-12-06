//! A run's wait for the analysis rounds it dispatched: a ticket stage and the maintainer do not
//! close on an answer while a round they started is still running or its result is undelivered.
//!
//! The wait is durable because it rests on the `jobs` rows the rounds record and on the
//! `pending_jobs` outbox their results land in — nothing here is remembered in the process. A
//! drain or a restart suspends the wait with both kept; a workspace pause freezes it, a running
//! round finishing and its result waiting for the resume; a ticket that leaves its phase, or a
//! cancelled or failed run, ends the stage and cancels its rounds with it.

use std::time::Duration;
use tracing::warn;

use crate::Agent;

/// The next step of a waiting run.
enum RoundStep {
    /// Nothing outstanding: the answer closes the run.
    Done,
    /// One queued result, delivered as the run's next turn.
    Deliver { id: String, content: String },
    /// The run stops here; [`Stop`] says whether its stage is kept or ended.
    Stop(Stop),
}

/// Why a waiting run stopped before its answer could close it.
#[derive(Clone, Copy)]
enum Stop {
    /// The workspace froze: the round in flight finishes, and its result waits for the resume.
    Paused,
    /// The product is draining: the rounds and their results are kept for the restart.
    Draining,
    /// The ticket left the stage's phase.
    TicketLeft,
    /// The run was cancelled.
    Cancelled,
}

impl Stop {
    /// Whether the stage stays open for the continuation — a freeze or a drain — rather than ending
    /// with its rounds.
    fn suspends(self) -> bool {
        matches!(self, Self::Paused | Self::Draining)
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Paused => "the workspace paused",
            Self::Draining => "the product is draining",
            Self::TicketLeft => "the ticket left its phase",
            Self::Cancelled => "the run was cancelled",
        }
    }
}

impl Agent {
    /// Take the first turn's outcome and, for a run that waits for its rounds, keep turning until
    /// an answer arrives with nothing outstanding. An answer given while a round was still running
    /// closes nothing: it is not returned, and the run continues in the same session once the
    /// results arrive.
    pub(crate) async fn run_with_rounds(
        &mut self,
        first: anyhow::Result<String>,
    ) -> anyhow::Result<String> {
        let mut result = first;
        if !self.waits_for_rounds() {
            return result;
        }
        // The row of the result the last turn consumed, and the ids whose row the store would not
        // let go: a delivered result is never injected twice, however its row is cleaned up.
        let mut settle: Option<String> = None;
        let mut delivered: Vec<String> = Vec::new();
        // How the wait itself stopped the run, when it did.
        let mut stopped: Option<Stop> = None;
        while result.is_ok() {
            // Settle the row of the result the last turn consumed: once it is gone a crash cannot
            // redeliver it. A store that will not take the delete leaves it — the conversation's
            // own marker keeps this run and the next one from injecting it again.
            if let Some(id) = settle.take()
                && let Err(e) =
                    crate::jobs::delete_pending_job(&crate::session::store().conn, &id).await
            {
                warn!(pending_job = %id, error = %e, "Failed to settle a delivered result");
                delivered.push(id);
            }
            match self.next_round_step(&delivered).await {
                RoundStep::Done => return result,
                RoundStep::Deliver { id, content } => {
                    // A result whose row outlived its injection — a pause cut that turn short, or an
                    // earlier pass could not remove the row — is already in the conversation: it is
                    // settled, never injected a second time.
                    if crate::jobs::queued_result_appended(&self.agent_id, &id).await {
                        settle = Some(id);
                        continue;
                    }
                    // The result becomes the run's next turn. A turn the product cut short keeps
                    // its row, which the marker above settles on the next pass.
                    self.round_ts = None;
                    result = self.work(&[&content], false).await;
                    if result.is_ok() {
                        settle = Some(id);
                    }
                }
                RoundStep::Stop(stop) => {
                    stopped = Some(stop);
                    break;
                }
            }
        }
        // A turn that ended the wait on its own decides too: one the product stopped leaves the
        // stage open, and any other failure ends it. A stage that fails does not wait for its
        // rounds — it ends, and they are cancelled with it.
        let Some(stop) = stopped.or_else(|| classify_stopped_turn(&result)) else {
            if result.is_err() {
                crate::jobs::end_stage_session(&self.agent_id).await;
            }
            return result;
        };
        if stop.suspends() {
            return Err(match stop {
                Stop::Paused => anyhow::Error::new(crate::launch::WorkspacePaused {
                    workspace: self.workspace.name.clone(),
                }),
                _ => anyhow::Error::new(crate::launch::StageStopped {
                    reason: stop.as_str(),
                }),
            });
        }
        crate::jobs::end_stage_session(&self.agent_id).await;
        Err(anyhow::Error::new(crate::launch::StageStopped {
            reason: stop.as_str(),
        }))
    }

    /// Whether this run waits for the rounds it dispatches before its answer closes it: a ticket
    /// stage and the maintainer do, every other run does not.
    fn waits_for_rounds(&self) -> bool {
        crate::jobs::is_awaited_session(&self.agent_id)
    }

    /// The next step of the wait. Returns as soon as a result is ready or the stage stops;
    /// otherwise polls, holding the run open. `delivered` names the results whose row outlived
    /// delivery: they are never handed to the run a second time.
    async fn next_round_step(&self, delivered: &[String]) -> RoundStep {
        // The common case — a run that dispatched nothing — answers `Done` without touching the
        // live view: a round is durable before its acknowledgement, so a turn that started one
        // always leaves its row behind. A read fault is no evidence of settlement, so the wait
        // asks again rather than closing over a result it could not see.
        let mut state = self.round_state().await;
        if matches!(&state, Ok((0, queued)) if queued.is_empty()) {
            return RoundStep::Done;
        }
        let _folder_hold = self.release_folder_hold();
        let _waiting = self.activity_guard("waiting for its analysis");
        loop {
            if crate::shutdown::aborting() {
                return RoundStep::Stop(Stop::Draining);
            }
            if self.is_cancelled() {
                return RoundStep::Stop(Stop::Cancelled);
            }
            // Only a board that says the ticket moved ends the stage: an unreadable one is a
            // fault, and cancelling a long round over it would throw the work away for nothing.
            if let Some(ticket) = self.work.ticket()
                && crate::pipeline::ticket_left_phase(&ticket.id, ticket.phase).await == Some(true)
            {
                return RoundStep::Stop(Stop::TicketLeft);
            }
            // A pause that cannot be read keeps the wait waiting — a read fault is no evidence the
            // workspace is running, and the next pass reads again. A turn refuses to start on the
            // same fault because it would run work nothing could stop.
            if crate::work_unit::stops_on_pause(self.work.parent().as_ref(), self.role.as_str())
                && matches!(
                    crate::workspace::paused_now(&self.workspace.name).await,
                    Ok(true)
                )
            {
                self.stop.obey_pause();
                return RoundStep::Stop(Stop::Paused);
            }
            match &state {
                Ok((rounds, queued)) => {
                    // The list is filtered to analysis results, oldest first: the first one ready.
                    if let Some((id, content)) =
                        queued.iter().find(|(id, _)| !delivered.contains(id))
                    {
                        return RoundStep::Deliver {
                            id: id.clone(),
                            content: content.clone(),
                        };
                    }
                    if *rounds == 0 {
                        return RoundStep::Done;
                    }
                }
                Err(e) => warn!(
                    agent_id = %self.agent_id,
                    error = %e,
                    "Failed to read a waiting run's state — waiting on",
                ),
            }
            if !crate::shutdown::sleep_or_shutdown_or_drain(Duration::from_secs(1)).await {
                return RoundStep::Stop(Stop::Draining);
            }
            state = self.round_state().await;
        }
    }

    /// One read of the durable state a wait rests on: the rounds still running and the results
    /// queued for this session, oldest first. The rounds are read first, because a round's
    /// completion deletes its row and queues its result in one transaction: a zero count then
    /// means the queued result is already visible, where the reverse order could answer `Done`
    /// over a result that had just landed.
    async fn round_state(&self) -> anyhow::Result<(usize, Vec<(String, String)>)> {
        let rounds = crate::jobs::outstanding_rounds(&self.agent_id).await?;
        let queued = crate::jobs::pending_analysis_results(&self.agent_id).await?;
        Ok((rounds, queued))
    }

    /// Release the folder's single-writer hold for as long as the run waits: the hold belongs to a
    /// turn, and the owner's editor — or a stage the puller dispatches into the same workspace — may
    /// write in that window, exactly as between stages. The hold comes back when the wait ends.
    fn release_folder_hold(&self) -> FolderHoldGuard<'_> {
        let held = crate::agent::registry::AGENT_REGISTRY.set_folder_hold(
            &self.agent_id,
            self.generation,
            false,
        );
        FolderHoldGuard { agent: self, held }
    }
}

/// How a turn that ended the wait on its own is classified: one the product stopped — a freeze, or
/// its own drain — leaves the stage open for the continuation; any other failure ends it.
fn classify_stopped_turn(result: &anyhow::Result<String>) -> Option<Stop> {
    if result.as_ref().err().is_some_and(crate::launch::is_paused) {
        Some(Stop::Paused)
    } else if crate::shutdown::aborting() {
        Some(Stop::Draining)
    } else {
        None
    }
}

/// Gives the folder hold back when the wait ends, if this run had it.
struct FolderHoldGuard<'a> {
    agent: &'a Agent,
    held: bool,
}

impl Drop for FolderHoldGuard<'_> {
    fn drop(&mut self) {
        if self.held {
            crate::agent::registry::AGENT_REGISTRY.set_folder_hold(
                &self.agent.agent_id,
                self.agent.generation,
                true,
            );
        }
    }
}
