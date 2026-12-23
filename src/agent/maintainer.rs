//! Maintainer — autonomous periodic codebase investigation agent: it scans workspaces for
//! refactoring opportunities and files planning tickets, never changing code.

use chrono::{DateTime, Utc};
use std::fmt::Write;
use std::time::Duration;
use tracing::{debug, info, warn};

use crate::Agent;
use crate::Role;
use crate::Workspace;
use crate::WorkspaceStatus;
use crate::agent::run_default_agent;
use crate::db;

/// Pre-dev tickets past which the maintainer stops filing.
const MAX_PRE_DEV_TICKETS: i64 = 5;

/// Character budget for the recommendations kept at save time, never at injection time.
const MAINTAINER_RECOMMENDATIONS_BUDGET_CHARS: usize = 2048;
/// Hard byte guard for the serialized recommendations array: UTF-8 takes at most four bytes per
/// character, so a char-budgeted array always fits.
const MAINTAINER_RECOMMENDATIONS_STORED_BYTES: usize = MAINTAINER_RECOMMENDATIONS_BUDGET_CHARS * 4;
/// Older recommendations are not injected, and are cleared at dispatch.
const MAINTAINER_RECOMMENDATIONS_MAX_AGE_DAYS: i64 = 7;

#[derive(serde::Deserialize)]
struct MaintainerRecommendationsExtraction {
    #[serde(default)]
    recommendations: Vec<String>,
}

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
/// One agent per workspace under the deterministic id `maintainer_{ws}`, so runs are resumable: a
/// content-bearing session is an interrupted run, resumed with an empty message and `resume =
/// true`, which bypasses the debounce gate. On success the tickets are the durable outcome and the
/// session is deleted; `maintainer_last_run_at` moves only then. A failed run keeps its session, so
/// the next cycle retries it.
///
/// A fail-open extraction after success stores a replace-only `maintainer_recommendations` blob for
/// the next fresh run. One detached task per workspace, so a run waiting for its analyses holds
/// only its own workspace; agent ids are disjoint, so concurrency is safe.
///
/// * **Pipeline throttle**: one statement over the three pre-dev phases, so a ticket moving between
///   them is never counted twice.
/// * **Double-dispatch guard**: a live run for the deterministic id is never re-dispatched.
/// * **Shutdown**: detached tasks may be ended by a shutdown; the durable rows make the next start
///   resume them, and each task checks cancellation before the LLM call.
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

        // Loaded once; each spawned task gets a clone.
        let prompt = crate::prompt::load_prompt("maintain.md");

        // One detached task per workspace: a waiting run never holds the next cycle, and a panic is
        // reported without taking the loop down.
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

/// One workspace's run: resume or dispatch, settling the session once the run — analyses included —
/// is over.
async fn maintain_workspace(ws: Workspace, prompt: String) {
    let agent_id = crate::address::AgentAddress::maintainer(ws.name.clone()).id();

    // Never re-dispatch a live run for the same deterministic id.
    if crate::agent::registry::AGENT_REGISTRY.contains(&agent_id) {
        return;
    }

    // A session with content is an interrupted run; resume bypasses the debounce gate.
    let resume = crate::session::store().has_content(&agent_id).await;
    if !resume && should_skip_maintainer_debounce(&ws) {
        return;
    }

    if is_maintainer_pipeline_full(&ws).await {
        return;
    }

    // Check cancellation before the expensive LLM call.
    if crate::shutdown::shutdown_token().is_cancelled() {
        return;
    }

    info!(workspace = %ws.name, agent_id = %agent_id, resumed = resume, "Maintainer: starting maintenance run");

    let message = if resume {
        String::new()
    } else {
        prepend_recommendations(&prompt, &ws.name).await
    };
    let (mut agent, response) = run_default_agent(
        &agent_id,
        Role::Maintainer,
        &ws,
        &message,
        resume,
        None,
        crate::work_unit::WorkUnit::Turn,
    )
    .await;

    if let Some(_response) = response {
        info!(workspace = %ws.name, "Maintainer: run complete");

        // Extract BEFORE session cleanup, so a resumed run's whole transcript is available.
        extract_and_store_recommendations(&mut agent, &ws).await;

        // The tickets are the durable outcome: delete the session, then record the timestamp.
        if let Err(e) = crate::session::store().delete(&agent_id).await {
            warn!(workspace = %ws.name, error = %e, "Maintainer: failed to delete completed session");
        }
        if let Err(e) = crate::workspace::store()
            .set_maintainer_last_run_at(&ws.name, &db::now())
            .await
        {
            warn!(workspace = %ws.name, error = %e, "Maintainer: failed to update last-run timestamp");
        }
    } else {
        // Error or cancellation: keep the session so the next cycle resumes; no timestamp.
        info!(workspace = %ws.name, "Maintainer: run failed or cancelled — session kept for resume, last_run_at unchanged");
    }

    // Backlog tickets are discovered by the poll loop's BacklogAnalysis; no notification here.
}

/// One short-budget structured call over the completed session, producing the next round's
/// recommendations. Fail-open: a failure is logged, the stored blob untouched. An empty extraction
/// saves an empty blob, so the next run gets no block.
async fn extract_and_store_recommendations(agent: &mut Agent, ws: &Workspace) {
    let prompt = crate::prompt::load_prompt("extraction/maintainer.md");
    let extracted = match agent
        .extract_verdict::<MaintainerRecommendationsExtraction>(
            &prompt,
            None,
            Some(&crate::retry::RetryPolicy::comment()),
        )
        .await
    {
        Ok(extracted) => extracted,
        Err(e) => {
            warn!(
                workspace = %ws.name,
                error = %e,
                "Maintainer: recommendation extraction failed — keeping previous blob"
            );
            return;
        }
    };

    // Even an empty extraction clears the previous blob.
    let stored = StoredMaintainerRecommendations {
        recommendations: cap_recommendations(extracted.recommendations),
        generated_at: db::now(),
    };
    let Ok(json) = serde_json::to_string(&stored) else {
        warn!(workspace = %ws.name, "Maintainer: failed to serialize recommendations");
        return;
    };
    if let Err(e) = crate::workspace::store()
        .set_maintainer_recommendations(&ws.name, Some(&json))
        .await
    {
        warn!(workspace = %ws.name, error = %e, "Maintainer: failed to store recommendations");
    }
}

/// Bound the recommendations to [`MAINTAINER_RECOMMENDATIONS_BUDGET_CHARS`] characters: drop empty
/// items, keep whole items while their text fits — an oversized item is dropped, not split. The
/// serialized array is also held under [`MAINTAINER_RECOMMENDATIONS_STORED_BYTES`] as a hard
/// storage guard.
#[must_use]
fn cap_recommendations(recs: Vec<String>) -> Vec<String> {
    let mut kept: Vec<String> = Vec::new();
    let mut chars = 0usize;
    for item in recs {
        let trimmed = item.trim().to_string();
        if trimmed.is_empty() {
            continue;
        }
        let item_chars = trimmed.chars().count();
        if chars + item_chars > MAINTAINER_RECOMMENDATIONS_BUDGET_CHARS {
            break;
        }
        chars += item_chars;
        kept.push(trimmed);
        let fits = serde_json::to_string(&kept)
            .is_ok_and(|s| s.len() <= MAINTAINER_RECOMMENDATIONS_STORED_BYTES);
        if !fits {
            kept.pop();
            break;
        }
    }
    kept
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
fn should_skip_maintainer_debounce(ws: &Workspace) -> bool {
    let now = Utc::now();
    if let Some(ref last_str) = ws.maintainer_last_run_at {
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

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    #[tokio::test]
    #[serial_test::serial(provider)]
    async fn a_live_maintainer_run_is_not_dispatched_twice() {
        crate::util::test::init_management_test_stores().await;
        let ws = crate::util::test::create_test_workspace(
            "/tmp/test_ws_maintainer_live",
            "maintainer_live_ws",
        )
        .await;
        let agent_id = crate::address::AgentAddress::maintainer(ws.name.clone()).id();
        let generation = crate::util::test::register_running_agent(
            &agent_id,
            crate::Role::Maintainer,
            &ws,
            crate::work_unit::WorkUnit::Turn,
        );
        let fake = std::sync::Arc::new(crate::util::test::FakeProvider::new().ok("must not run"));
        let _seam = crate::util::test::install_retry_seam_dyn(fake.clone());

        maintain_workspace(ws, "maintain it".to_string()).await;

        assert!(
            fake.request_fingerprints.lock().unwrap().is_empty(),
            "a live run is never re-dispatched"
        );
        assert!(
            !crate::session::store().has_content(&agent_id).await,
            "the guard returns before the run starts"
        );
        crate::agent::registry::AGENT_REGISTRY.deregister(&agent_id, generation);
    }

    /// Items within the budget survive, an overflowing set is cut where the budget ends, and an
    /// oversized item is dropped.
    #[test]
    fn cap_recommendations_cases() {
        let recs = vec!["a".to_string(), "bb".to_string(), "ccc".to_string()];
        assert_eq!(cap_recommendations(recs), vec!["a", "bb", "ccc"]);

        let recs: Vec<String> = (0..20).map(|_| "x".repeat(100)).collect();
        let out = cap_recommendations(recs);
        assert_eq!(out.len(), 20);
        assert!(
            out.iter().map(|item| item.chars().count()).sum::<usize>()
                <= MAINTAINER_RECOMMENDATIONS_BUDGET_CHARS
        );
        assert!(
            serde_json::to_string(&out).unwrap().len() <= MAINTAINER_RECOMMENDATIONS_STORED_BYTES
        );

        assert!(cap_recommendations(vec!["y".repeat(3000)]).is_empty());

        // Multibyte items are budgeted in characters: 21 × 100 characters keeps 20, not 2.
        let recs: Vec<String> = (0..21).map(|_| "😀".repeat(100)).collect();
        let out = cap_recommendations(recs);
        assert_eq!(out.len(), 20);
        assert!(
            serde_json::to_string(&out).unwrap().len() <= MAINTAINER_RECOMMENDATIONS_STORED_BYTES
        );
    }

    #[test]
    fn is_stale_boundary() {
        let generated_at = Utc.with_ymd_and_hms(2026, 1, 1, 0, 0, 0).unwrap();
        let exact_7d =
            generated_at + chrono::Duration::days(MAINTAINER_RECOMMENDATIONS_MAX_AGE_DAYS);
        let one_second_past = exact_7d + chrono::Duration::seconds(1);
        assert!(
            !is_stale(&generated_at, exact_7d),
            "exactly 7 days old → still injectable"
        );
        assert!(
            is_stale(&generated_at, one_second_past),
            "one second past → stale"
        );
    }
}
