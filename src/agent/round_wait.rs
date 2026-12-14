//! A run's wait for the analysis rounds it dispatched: a ticket stage and the maintainer do not
//! close on an answer while a round they started is still running or its result is undelivered.
//!
//! The wait is durable, resting on the `jobs` rows and the `pending_jobs` outbox; a drain or pause
//! suspends it, a ticket leaving its phase or a cancelled or failed run ends the stage and rounds.

use std::time::Duration;
use tracing::warn;

use crate::Agent;

enum RoundStep {
    Done,
    Deliver { id: String, content: String },
    Stop(Stop),
}

/// Why a waiting run stopped.
#[derive(Clone, Copy)]
enum Stop {
    /// The workspace froze: the round in flight finishes and its result waits.
    Paused,
    /// Draining: rounds and results are kept.
    Draining,
    TicketLeft,
    Cancelled,
}

impl Stop {
    /// Whether the stage stays open for the continuation (a freeze or a drain).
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
    /// Keep turning until an answer arrives with nothing outstanding. An answer given while a round
    /// ran closes nothing: the run continues in the same session once the results arrive.
    pub(crate) async fn run_with_rounds(
        &mut self,
        first: anyhow::Result<String>,
    ) -> anyhow::Result<String> {
        let mut result = first;
        if !self.waits_for_rounds() {
            return result;
        }
        // The row of the result the last turn consumed, and the ids whose row the store would not
        // let go: a delivered result is never injected twice.
        let mut settle: Option<String> = None;
        let mut delivered: Vec<String> = Vec::new();
        let mut stopped: Option<Stop> = None;
        while result.is_ok() {
            // Settle the consumed result's row so a crash cannot redeliver it; if the store
            // refuses, the conversation's marker still keeps it from being injected again.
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
                    // Already in the conversation: settle it, never inject it twice.
                    if crate::jobs::queued_result_appended(&self.agent_id, &id).await {
                        settle = Some(id);
                        continue;
                    }
                    // The result becomes the next turn; one the product cut short keeps its row.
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
        // A turn that ended the wait on its own decides too: stopped leaves the stage open, else it
        // ends with its rounds.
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

    /// Whether this run waits for its rounds.
    fn waits_for_rounds(&self) -> bool {
        crate::jobs::is_awaited_session(&self.agent_id)
    }

    /// A ready result or a stop, otherwise polls; `delivered` results are never handed over twice.
    async fn next_round_step(&self, delivered: &[String]) -> RoundStep {
        // A run that dispatched nothing answers `Done` without touching the live view: a round is
        // durable before its acknowledgement. A read fault is no evidence of settlement.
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
            // Only a board that says the ticket moved ends the stage; an unreadable one is a fault.
            if let Some(ticket) = self.work.ticket()
                && crate::pipeline::ticket_left_phase(&ticket.id, ticket.phase).await == Some(true)
            {
                return RoundStep::Stop(Stop::TicketLeft);
            }
            // A pause that cannot be read keeps waiting: a read fault is no evidence the workspace
            // runs.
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

    /// Rounds still running and results queued for this session, oldest first. Rounds are read
    /// first: a round's completion deletes its row and queues its result in one transaction, so a
    /// zero count means that result is already visible.
    async fn round_state(&self) -> anyhow::Result<(usize, Vec<(String, String)>)> {
        let rounds = crate::jobs::outstanding_rounds(&self.agent_id).await?;
        let queued = crate::jobs::pending_analysis_results(&self.agent_id).await?;
        Ok((rounds, queued))
    }

    /// Release the folder's single-writer hold while the run waits, so the owner's editor or
    /// another stage may write; it comes back when the wait ends.
    fn release_folder_hold(&self) -> FolderHoldGuard<'_> {
        let held = crate::agent::registry::AGENT_REGISTRY.set_folder_hold(
            &self.agent_id,
            self.generation,
            false,
        );
        FolderHoldGuard { agent: self, held }
    }
}

/// A turn the product stopped leaves the stage open; any other failure ends it.
fn classify_stopped_turn(result: &anyhow::Result<String>) -> Option<Stop> {
    if result.as_ref().err().is_some_and(crate::launch::is_paused) {
        Some(Stop::Paused)
    } else if crate::shutdown::aborting() {
        Some(Stop::Draining)
    } else {
        None
    }
}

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
