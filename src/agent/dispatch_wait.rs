//! A run's wait for the rounds and reports it dispatched: a ticket stage and the maintainer do not
//! close on an answer while a round they started is still running or its report is undelivered.
//!
//! The wait is durable, resting on the `jobs` rows and the `pending_jobs` outbox; a drain or pause
//! suspends it, a ticket leaving its phase or a cancelled or failed run ends the stage and rounds.

use std::time::Duration;
use tracing::warn;

use crate::Agent;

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
    /// Classify an awaited run's ending: a stopped turn keeps the stage open, any other failure
    /// ends it with its rounds. A turn that ended on its own keeps its result.
    pub(crate) async fn run_with_rounds(
        &mut self,
        result: anyhow::Result<String>,
    ) -> anyhow::Result<String> {
        if !self.waits_for_rounds() {
            return result;
        }
        let Some(stop) = classify_stopped_turn(&result) else {
            if result.is_err() {
                // A failed turn keeps messages that arrived during it in the session for the
                // re-drive instead of discarding them with the inbox.
                self.drain_incoming_messages().await;
                crate::jobs::end_stage_session(&self.agent_id).await;
            }
            return result;
        };
        // A suspended turn keeps only non-durable notes in the session; durable messages stay
        // queued for replay instead of landing twice.
        self.preserve_pending_messages().await;
        Err(self.stop_error(stop).await)
    }

    /// Whether this run waits for its rounds.
    pub(crate) fn waits_for_rounds(&self) -> bool {
        crate::jobs::is_awaited_session(&self.agent_id)
    }

    /// The awaited barrier at the finish boundary: `Ok(true)` when a new result was injected and
    /// the turn continues to answer it, `Ok(false)` when every round has settled with nothing
    /// queued. A drain, pause, cancel or ticket leaving its phase ends the wait with the stage's
    /// error.
    pub(crate) async fn await_rounds(&mut self) -> anyhow::Result<bool> {
        if let Some(stop) = self.round_wait_stop().await {
            return Err(self.stop_error(stop).await);
        }
        let mut state = self.round_state().await;
        if matches!(&state, Ok((0, queued)) if queued.is_empty()) {
            return Ok(false);
        }
        let _waiting = self.activity_guard("waiting for its rounds and workers");
        loop {
            if let Ok((_, queued)) = &state
                && !queued.is_empty()
            {
                if self.inject_awaited_results_from(queued.clone()).await? {
                    return Ok(true);
                }
                if matches!(&state, Ok((0, _))) {
                    return Ok(false);
                }
            } else if let Err(e) = &state {
                warn!(
                    agent_id = %self.agent_id,
                    error = %e,
                    "Failed to read a waiting run's state — waiting on",
                );
            }
            if !crate::shutdown::sleep_or_shutdown_or_drain(Duration::from_secs(1)).await {
                return Err(self.stop_error(Stop::Draining).await);
            }
            if let Some(stop) = self.round_wait_stop().await {
                return Err(self.stop_error(stop).await);
            }
            state = self.round_state().await;
            if matches!(&state, Ok((0, queued)) if queued.is_empty()) {
                return Ok(false);
            }
        }
    }

    /// The stop a waiting run must obey, checked every poll cycle.
    async fn round_wait_stop(&self) -> Option<Stop> {
        if crate::shutdown::aborting() {
            return Some(Stop::Draining);
        }
        if self.is_cancelled() {
            return Some(Stop::Cancelled);
        }
        // Only a board that says the ticket moved ends the stage; an unreadable one is a fault.
        if let Some(ticket) = self.work.ticket()
            && crate::pipeline::ticket_left_phase(&ticket.id, ticket.phase).await == Some(true)
        {
            return Some(Stop::TicketLeft);
        }
        // A pause that cannot be read keeps waiting: a read fault is no evidence the workspace
        // runs.
        if crate::work_unit::stops_on_pause(&self.work, self.role.as_str())
            && matches!(crate::launch::paused(&self.workspace).await, Ok(true))
        {
            self.stop.obey_pause();
            return Some(Stop::Paused);
        }
        None
    }

    async fn stop_error(&self, stop: Stop) -> anyhow::Error {
        if matches!(stop, Stop::Paused) {
            let workspace = crate::launch::pause_name(&self.workspace)
                .await
                .unwrap_or_else(|_| self.workspace.name.clone());
            return anyhow::Error::new(crate::launch::WorkspacePaused { workspace });
        }
        anyhow::Error::new(crate::launch::StageStopped {
            reason: stop.as_str(),
        })
    }

    /// Rounds still running and results queued for this session, oldest first. Rounds are read
    /// first: a round's completion deletes its row and queues its result in one transaction, so a
    /// zero count means that result is already visible.
    async fn round_state(
        &self,
    ) -> anyhow::Result<(usize, Vec<(String, crate::agent::message_router::AgentJob)>)> {
        let rounds = crate::jobs::outstanding_rounds(&self.agent_id).await?
            + crate::jobs::outstanding_dispatches(&self.agent_id).await?;
        let queued = crate::jobs::pending_result_jobs(&self.agent_id).await?;
        Ok((rounds, queued))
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
