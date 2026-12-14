//! Stops one of the calling session's dispatched quick analysis rounds, by job id, and durably
//! discards its result.
//!
//! A round is the caller's while its `jobs` row does or its result waits in `pending_jobs`;
//! anything else is answered as not the caller's.
//!
//! The stop is durable because the round's own rows are deleted, never merely signalled: a survivor
//! is resumed at the next start or replayed by the boot replay. Dispatch and completion are gated
//! in-transaction ([`crate::jobs::spawn_job`], [`crate::jobs::complete_job_with_envelope`]) and
//! [`crate::tools::SyncDurableCore::stopped_by_cancel`] refuses the route; a copy already on the
//! caller's live channel cannot be recalled, the one accepted race.
//!
//! Only this round's own id is deleted — a `deep` investigation, a worker round and a foreign id
//! are refused by the `kind = 'analyze'` filter — and its agents stop via
//! [`ParentKey::AnalyzeRound`]. The cancel-signal registry lives in [`crate::stop`].

use crate::agent::message_router::MessageKind;
use crate::agent::registry::ParentKey;
use crate::db::Connection;

#[derive(Debug)]
pub(crate) enum Cancelled {
    /// Was live; now stopped.
    Stopped,
    /// Result already produced: discarded, round gone.
    Discarded,
    /// Not the caller's round.
    NotMine,
}

/// Stop `caller`'s round `job_id` and durably discard its result.
pub(crate) async fn cancel_round(job_id: &str, caller: &str) -> anyhow::Result<Cancelled> {
    let conn = &crate::session::store().conn;
    let Some((outcome, place)) = locate(conn, job_id, caller)
        .await
        .map_err(|e| e.context(not_located(job_id)))?
    else {
        return Ok(Cancelled::NotMine);
    };
    // Fire the signal before any row is deleted, so a racing completion or delivery refuses.
    crate::stop::fire(job_id);
    // The agents stop as a group, the consolidation call with them.
    crate::agent::registry::AGENT_REGISTRY
        .cancel_by_parent_key(&ParentKey::AnalyzeRound(job_id.to_string()));
    crate::agent::registry::NON_AGENT_CALLS
        .remove_by_parent_key(&ParentKey::AnalyzeRound(job_id.to_string()));
    // Row removal is what makes the stop durable: a failure means no cancellation.
    crate::jobs::delete_round_rows(conn, job_id)
        .await
        .map_err(|e| e.context(not_discarded(job_id)))?;
    // A cancelled round never resumes: its placed engine goes now, by path.
    if let Some(dir) = place {
        crate::tools::delegation::release_placed_engine(&dir);
    }
    tracing::info!(job = %job_id, ?outcome, "Analyze round cancelled");
    Ok(outcome)
}

/// The round could not be looked up: nothing was changed.
fn not_located(job_id: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "the cancellation of analysis job {job_id} could not be put in place — \
         the round was not touched and carries on"
    )
}

/// The rows could not be removed: the cancellation did not happen.
fn not_discarded(job_id: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "the cancellation of analysis job {job_id} could not be put in place — its rows could \
         not be removed, so this round's live run delivers nothing but a later start of the \
         product may still deliver its result"
    )
}

/// Find the caller's round: the live `jobs` row, then a queued result.
async fn locate(
    conn: &Connection,
    job_id: &str,
    caller: &str,
) -> anyhow::Result<Option<(Cancelled, Option<String>)>> {
    if let Some(round) = crate::jobs::analyze_round_owned_by(conn, job_id, caller).await? {
        return Ok(Some((Cancelled::Stopped, round.exec_dir)));
    }
    if let Some((envelope, target)) = crate::jobs::pending_envelope(conn, job_id).await? {
        // Only an analyze result addressed to this caller is a discard.
        if envelope.kind == MessageKind::AnalyzeToolResult && target == caller {
            return Ok(Some((Cancelled::Discarded, None)));
        }
    }
    Ok(None)
}

/// One plain line per outcome.
#[must_use]
pub(crate) fn answer(outcome: &Cancelled, job_id: &str) -> String {
    match outcome {
        Cancelled::Stopped => format!(
            "Cancelled the analysis round (job {job_id}): its analysts stop and its result will \
             not be delivered to this session."
        ),
        Cancelled::Discarded => format!(
            "Analysis round (job {job_id}) had already produced its result — the result was \
             discarded and will not be delivered to this session."
        ),
        Cancelled::NotMine => format!(
            "No analysis round of this session to cancel for job {job_id}: this action stops \
             only the quick analysis rounds this session dispatched, and nothing was changed."
        ),
    }
}
