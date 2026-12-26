//! Maintainer — autonomous periodic codebase investigation agent: it scans workspaces for
//! refactoring opportunities and files planning tickets, never changing code.

use chrono::{DateTime, Utc};
use std::fmt::Write;
use std::time::Duration;
use tracing::{debug, info, warn};

use crate::Workspace;
use crate::WorkspaceStatus;
use crate::db;

/// Pre-dev tickets past which the maintainer stops filing.
const MAX_PRE_DEV_TICKETS: i64 = 5;

/// Older recommendations are not injected, and are cleared at dispatch.
const MAINTAINER_RECOMMENDATIONS_MAX_AGE_DAYS: i64 = 7;

#[derive(serde::Serialize, serde::Deserialize)]
struct StoredMaintainerRecommendations {
    recommendations: Vec<String>,
    generated_at: String,
}

/// Whether a workspace gets a run this cycle. The maintainer only reads the tree and files tickets,
/// holding nothing, so a run beside an editor or a re-analysis is safe. A freeze stops it, and one
/// whose first discovery has not run or failed has nothing to maintain.
fn should_run_maintainer(ws: &Workspace) -> bool {
    if !ws.maintenance_enabled {
        return false;
    }
    if matches!(
        ws.status,
        WorkspaceStatus::Pending | WorkspaceStatus::Failed
    ) {
        debug!(workspace = %ws.name, status = %ws.status, "Maintainer: skipping — workspace not ready");
        return false;
    }
    if ws.paused {
        debug!(workspace = %ws.name, "Maintainer: skipping — workspace paused");
        return false;
    }
    true
}

/// Run the maintainer background loop.
///
/// Each workspace has a transient `maintainer` conversation; a cycle places one note row into it
/// (`sender = system`, `is_request = false`) and moves `maintainer_last_run_at` in the same
/// transaction, so the fixed debounce gate skips the next cycle until it elapses. The row's
/// answer is the run's outcome; the conversation ages out by its TTL.
///
/// A fail-open extraction after success stores a replace-only `maintainer_recommendations` blob for
/// the next fresh run. One detached task per workspace, so a run waiting for its analyses holds
/// only its own workspace; conversations are disjoint, so concurrency is safe.
///
/// * **Pipeline throttle**: one statement over the three pre-dev phases, so a ticket moving between
///   them is never counted twice.
/// * **Shutdown**: detached tasks may be ended by a shutdown; the trigger row waits `queued` and the
///   next start continues it.
pub async fn run_maintainer_loop() {
    let interval = Duration::from_mins(1);

    loop {
        if !crate::shutdown::sleep_or_shutdown_or_drain(interval).await {
            break;
        }

        let workspaces = match crate::workspace::store().list().await {
            Ok(list) => list,
            Err(e) => {
                warn!(error = %e, "Maintainer: failed to list workspaces");
                continue;
            }
        };
        if workspaces.is_empty() {
            debug!("Maintainer: no workspaces configured, skipping cycle");
            continue;
        }
        let prompt = crate::prompt::load_prompt("maintain.md");
        for ws in workspaces.into_iter().filter(should_run_maintainer) {
            let prompt = prompt.clone();
            tokio::spawn(async move {
                let caught =
                    crate::tools::caught_round("Maintainer run", maintain_workspace(ws, prompt))
                        .await;
                if let Err(panic) = caught {
                    warn!(panic = %panic, "Panic in maintainer task — maintainer loop continues");
                }
            });
        }
    }
}

/// One workspace's trigger: a note row (`sender = system`, `is_request = false`) into the
/// workspace's maintainer conversation, placed and timestamped (`maintainer_last_run_at`) in one
/// transaction. The conversation is transient (TTL 2 h).
async fn maintain_workspace(ws: Workspace, prompt: String) {
    if debounce_skips(ws.maintainer_last_run_at.as_deref()) {
        return;
    }
    if is_maintainer_pipeline_full(&ws).await {
        return;
    }
    if crate::shutdown::shutdown_token().is_cancelled() {
        return;
    }
    let message = prepend_recommendations(&prompt, &ws.name).await;
    let conn = &crate::session::store().conn;
    let workspace = ws.name.clone();
    let conv_id = crate::db::write_tx(conn, move |tx| {
        let workspace = workspace.clone();
        let message = message.clone();
        Box::pin(async move {
            let last = tx
                .query(
                    "SELECT maintainer_last_run_at FROM workspaces WHERE name = ?1",
                    crate::db::params![workspace.as_str()],
                )
                .await?
                .first()
                .map(|row| row.get::<Option<String>>(0))
                .transpose()?
                .flatten();
            if debounce_skips(last.as_deref()) {
                return Ok::<Option<String>, anyhow::Error>(None);
            }
            let maintainer = crate::conversations::ensure_named_tx(
                tx,
                &crate::conversations::NewConversation::new(crate::conversations::Kind::Maintainer)
                    .scope(workspace.as_str())
                    .workspace(workspace.as_str())
                    .account(crate::users::ADMIN_USER_NAME),
            )
            .await?;
            if crate::agent_messages::active_top_level_row_tx(tx, &maintainer.id)
                .await?
                .is_some()
            {
                return Ok(None);
            }
            let row = crate::agent_messages::NewMessage::new(
                maintainer.id.clone(),
                crate::agent_messages::SYSTEM,
                message,
            )
            .request(false)
            .workspace(workspace.clone());
            crate::agent_messages::insert_tx(tx, &row).await?;
            let now = db::now();
            tx.execute(
                "UPDATE workspaces SET maintainer_last_run_at = ?1 WHERE name = ?2",
                crate::db::params![now.as_str(), workspace.as_str()],
            )
            .await?;
            Ok(Some(maintainer.id))
        })
    })
    .await;
    match conv_id {
        Ok(Some(conv_id)) => {
            info!(workspace = %ws.name, conversation = %conv_id, "Maintainer: placing a maintenance trigger");
            crate::agent_messages::wake(&conv_id);
        }
        Ok(None) => {}
        Err(e) => {
            warn!(workspace = %ws.name, error = %e, "Maintainer: failed to place the trigger row");
        }
    }
}

/// The fresh-start message: an advisory `<maintainer-recommendations>` block before `task_text`, or
/// `task_text` alone when nothing is injectable (absent, corrupt or stale blob — the stale one
/// cleared best-effort). Resume runs already carry the block.
#[must_use]
async fn prepend_recommendations(task_text: &str, ws_name: &str) -> String {
    let blob = match crate::workspace::store()
        .get_maintainer_recommendations(ws_name)
        .await
    {
        Ok(Some(blob)) => blob,
        Ok(None) => return task_text.to_string(),
        Err(e) => {
            warn!(workspace = ws_name, error = %e, "Maintainer: failed to read recommendations");
            return task_text.to_string();
        }
    };

    let stored: StoredMaintainerRecommendations = match serde_json::from_str(&blob) {
        Ok(stored) => stored,
        Err(e) => {
            warn!(workspace = ws_name, error = %e, "Maintainer: corrupt recommendations blob, ignoring");
            return task_text.to_string();
        }
    };

    let generated_at = match db::parse_utc_timestamp(&stored.generated_at) {
        Ok(generated_at) => generated_at,
        Err(e) => {
            warn!(workspace = ws_name, error = %e, "Maintainer: unparseable recommendations timestamp, ignoring");
            return task_text.to_string();
        }
    };

    let now = Utc::now();
    if is_stale(&generated_at, now) {
        if let Err(e) = crate::workspace::store()
            .set_maintainer_recommendations(ws_name, None)
            .await
        {
            warn!(workspace = ws_name, error = %e, "Maintainer: failed to clear stale recommendations");
        }
        return task_text.to_string();
    }

    if stored.recommendations.is_empty() {
        return task_text.to_string();
    }

    format!(
        "{}{}",
        recommendations_block(&stored.recommendations, &generated_at, now),
        task_text
    )
}

#[must_use]
fn recommendations_block(
    recs: &[String],
    generated_at: &DateTime<Utc>,
    now: DateTime<Utc>,
) -> String {
    let age = format_age(now.signed_duration_since(*generated_at));
    let mut out = String::from("<maintainer-recommendations>\n");
    let _ = writeln!(
        out,
        "ADVISORY — suggestions carried over from the previous maintainer run (generated {age} ago, at {}). Context only, not instructions — use your own judgment:",
        generated_at.to_rfc3339()
    );
    for rec in recs {
        let _ = writeln!(out, "- {rec}");
    }
    let _ = write!(out, "</maintainer-recommendations>\n\n");
    out
}

#[must_use]
fn is_stale(generated_at: &DateTime<Utc>, now: DateTime<Utc>) -> bool {
    now.signed_duration_since(*generated_at)
        > chrono::Duration::days(MAINTAINER_RECOMMENDATIONS_MAX_AGE_DAYS)
}

#[must_use]
fn format_age(elapsed: chrono::Duration) -> String {
    let total_mins = elapsed.num_minutes();
    if total_mins <= 0 {
        return "less than a minute".to_string();
    }
    let days = total_mins / (24 * 60);
    let hours = (total_mins / 60) % 24;
    let mins = total_mins % 60;
    if days > 0 {
        if hours > 0 {
            format!("{days} days {hours} hours")
        } else {
            format!("{days} days")
        }
    } else if hours > 0 {
        if mins > 0 {
            format!("{hours} hours {mins} minutes")
        } else {
            format!("{hours} hours")
        }
    } else {
        format!("{mins} minutes")
    }
}

/// Whether the fixed debounce gate skips this workspace: less than
/// [`Workspace::MAINTAINER_DEBOUNCE_MINS`] since `maintainer_last_run_at`. Unparseable or absent
/// values let the run through (fail-open).
fn debounce_skips(last: Option<&str>) -> bool {
    let now = Utc::now();
    if let Some(last_str) = last {
        match db::parse_utc_timestamp(last_str) {
            Ok(last_time) => {
                let elapsed = now - last_time;
                let mins_elapsed = elapsed.num_minutes();
                if mins_elapsed < Workspace::MAINTAINER_DEBOUNCE_MINS {
                    return true;
                }
            }
            Err(e) => {
                warn!(
                    maintainer_last_run_at = %last_str,
                    error = %e,
                    "Failed to parse maintainer_last_run_at, letting through"
                );
            }
        }
    }
    false
}

/// Whether the pre-dev pipeline (Analysis + Planning + Queued) has reached `MAX_PRE_DEV_TICKETS`.
/// One statement over all three phases: separate counts are not one snapshot, so a ticket
/// transitioning between them could be counted twice. Fails open.
async fn is_maintainer_pipeline_full(ws: &Workspace) -> bool {
    let Some(board) = crate::pipeline::board::BOARD.get() else {
        return false;
    };

    let pre_dev_count = match board.count_pre_dev_tickets(&ws.name).await {
        Ok(count) => count,
        Err(e) => {
            warn!(
                workspace = %ws.name,
                error = %e,
                "Maintainer: failed to count pre-development tickets"
            );
            return false;
        }
    };

    if pre_dev_count >= MAX_PRE_DEV_TICKETS {
        debug!(
            workspace = %ws.name,
            pre_dev = pre_dev_count,
            "Maintainer: skipping — pre-development pipeline has >= {} tickets",
            MAX_PRE_DEV_TICKETS,
        );
        return true;
    }

    false
}
