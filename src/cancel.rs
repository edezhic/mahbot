//! Cancellation of a run: stop its row durably (`stopped`) and fire the live turn's cancel signal.
//!
//! A manual cancel is permanent: the run row is `stopped` (terminal) and the sweep never raises it.

use anyhow::Result;

use crate::agent_messages::{self, Status};
use crate::db::Connection;

/// What a cancel did to a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CancelOutcome {
    /// A live run was signalled.
    Signalled,
    /// Nothing was live: the durable row was stopped here.
    Swept,
}

/// Resolve a run by row id (an integer string) or by its run conversation id (its active top-level
/// row), returning the row id.
#[expect(clippy::similar_names)]
async fn locate(conn: &Connection, id: &str) -> Result<Option<i64>> {
    if let Ok(row_id) = id.parse::<i64>() {
        if agent_messages::get(conn, row_id).await?.is_some() {
            return Ok(Some(row_id));
        }
        return Ok(None);
    }
    let conv = crate::conversations::get(conn, id).await?;
    let Some(conv) = conv else {
        return Ok(None);
    };
    let row = agent_messages::top_level_row(conn, &conv.id).await?;
    Ok(row.map(|row| row.id))
}

/// Cancel a research run by its row id or conversation id.
pub(crate) async fn cancel_research_run(id: &str) -> Result<CancelOutcome> {
    let conn = &crate::session::store().conn;
    let Some(row_id) = locate(conn, id).await? else {
        return Ok(CancelOutcome::Swept);
    };
    let Some(row) = agent_messages::get(conn, row_id).await? else {
        return Ok(CancelOutcome::Swept);
    };
    stop_and_signal(row_id, &row.addressee, row.status).await
}

/// Stop the row and fire the cancel signal; `Signalled` when it was still unfinished.
async fn stop_and_signal(row_id: i64, conversation: &str, status: Status) -> Result<CancelOutcome> {
    let conn = &crate::session::store().conn;
    let stopped = crate::db::write_tx(conn, move |tx| {
        Box::pin(async move {
            agent_messages::stop_row_tx(tx, row_id, Some("cancelled"))
                .await
                .map(Option::unwrap_or_default)
        })
    })
    .await?;
    agent_messages::settle_cleanups().await;
    let mut targets = stopped;
    agent_messages::push_distinct(&mut targets, conversation.to_string());
    agent_messages::signal_stopped(&targets);
    if status.is_unfinished() {
        Ok(CancelOutcome::Signalled)
    } else {
        Ok(CancelOutcome::Swept)
    }
}
