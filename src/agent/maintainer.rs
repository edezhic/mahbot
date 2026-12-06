//! Maintainer — autonomous periodic codebase investigation agent.
//!
//! The Maintainer scans workspaces for refactoring opportunities and creates planning tickets on
//! the board. It does NOT make direct code changes.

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

/// Maximum number of tickets allowed in Analysis + Planning + Queued before the maintainer pauses
/// ticket creation.
const MAX_PRE_DEV_TICKETS: i64 = 5;

/// Char budget for the persisted recommendations JSON blob — a pathological extraction is
/// truncated/dropped at save time, never at injection time.
const MAINTAINER_RECOMMENDATIONS_BUDGET_BYTES: usize = 2048;
/// Recommendations older than this are stale: not injected, cleared at dispatch.
const MAINTAINER_RECOMMENDATIONS_MAX_AGE_DAYS: i64 = 7;

/// Structured extraction from the post-run LLM call — recommendations only.
#[derive(serde::Deserialize)]
struct MaintainerRecommendationsExtraction {
    #[serde(default)]
    recommendations: Vec<String>,
}

/// Persisted blob: the bounded recommendations plus an RFC 3339 generation time.
#[derive(serde::Serialize, serde::Deserialize)]
struct StoredMaintainerRecommendations {
    recommendations: Vec<String>,
    generated_at: String,
}

/// Whether a workspace gets a maintainer run this cycle. The maintainer reads the tree and files
/// tickets, so it holds nothing and waits for nothing: a run beside an editor is safe, and a pass
/// over the folder does not hold it either, so a workspace being re-analysed is maintained. A
/// freeze still stops it, and one whose first discovery has not run, or has failed, has nothing to
/// maintain yet.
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
/// Runs a Maintainer agent per workspace with the investigation prompt. The agent id is
/// deterministic (`maintainer_{ws}`) so runs are resumable: a content-bearing session means an
/// interrupted run, which is resumed with an empty message and `resume = true` (bypassing the
/// debounce gate — it is not a new run). On success the created tickets are the durable outcome and
/// the session is deleted so the next cycle starts fresh; `maintainer_last_run_at` is updated only
/// on success. On failure or cancellation the session is kept so the next cycle naturally resumes —
/// unlike the pre-resume behavior, a failed run is retried on the very next 1-minute cycle (resume
/// bypasses the debounce gate), which is accepted: repeated insta-deaths are a bug to fix at root
/// cause, not to paper over.
///
/// ## Cross-round recommendations
///
/// On success a fail-open extraction runs over the completed session (before the session is
/// deleted, so the full transcript — including a resumed run's accumulated history — is available)
/// and stores a replace-only `maintainer_recommendations` blob for the next fresh run. Fresh starts
/// prepend a short advisory block from the previous round's list; resume runs already carry that
/// block in their session. The whole path is strictly best-effort — any failure leaves the task
/// text unchanged and never affects the run's success.
///
/// ## Concurrency
///
/// Workspaces are processed **concurrently**: each cycle spawns one detached task per workspace,
/// matching the pattern used by `poll_round`, so a run that waits for its analyses holds only its
/// own workspace. Each workspace's agent run is independent (disjoint agent IDs, no shared mutable
/// state between runs) so concurrency is safe.
///
/// ## Behavioural notes
///
/// * **Pipeline throttle**: `is_maintainer_pipeline_full` runs concurrently for
///   all workspaces, so one workspace's pre-dev count can be stale relative to
///   another's — acceptable since the maintainer is best-effort. Each count is
///   a single statement over the three pre-dev phases, so a ticket moving
///   between them is never counted twice.
/// * **Double-dispatch guard**: a registry check per task — a live run for the same deterministic
///   id is never re-dispatched, which is what keeps a run waiting for its analyses from being
///   started a second time by the next cycle.
/// * **Shutdown**: all matching workspaces are spawned in a single batch even
///   if shutdown fires during dispatch; each task independently checks
///   cancellation before the LLM call. The original sequential loop's
///   immediate-break-on-cancellation is replaced by a cooperative per-task
///   check, which is consistent with the rest of the codebase (neither
///   `poll_round` nor `process_single_workspace` check cancellation mid-batch). Mid-execution
///   cancellation within a running agent is handled by the global `CancellationToken` inside
///   `Agent::work`. The tasks are detached — the loop does not await them — so a shutdown may end
///   one before it returns; the run's durable rows make that safe, and the next start resumes it.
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

        // Load prompt once before spawning (each spawned task gets its own clone).
        let prompt = crate::prompt::load_prompt("maintain.md");

        // One detached task per workspace: a run that waits for its analyses holds only its own
        // workspace, never the next cycle. A live run for the same deterministic id is skipped by
        // the registry guard, and a panicking run is reported without taking the loop down.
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

/// One workspace's maintenance run: resume an interrupted one, dispatch a fresh one, and settle
/// the session only once the run — including any analysis it waits for — is over.
async fn maintain_workspace(ws: Workspace, prompt: String) {
    let agent_id = crate::address::AgentAddress::maintainer(ws.name.clone()).id();

    // Defensive double-dispatch guard: never re-dispatch a live run for the same
    // deterministic ID.
    if crate::agent::registry::AGENT_REGISTRY.contains(&agent_id) {
        return;
    }

    // Resume decision: a session with content is an interrupted run to continue —
    // resume bypasses the debounce gate (it is not a new run).
    let resume = crate::session::store().has_content(&agent_id).await;
    if !resume && should_skip_maintainer_debounce(&ws) {
        return;
    }

    // Async pre-check (DB query) — cannot live in a sync .filter closure.
    if is_maintainer_pipeline_full(&ws).await {
        return;
    }

    // Early cancellation check before expensive LLM call.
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

        // Post-run recommendation extraction — BEFORE session cleanup so the full
        // accumulated transcript (including a resumed run's) is available. Strictly
        // fail-open: any failure leaves the previous blob untouched.
        extract_and_store_recommendations(&mut agent, &ws).await;

        // The created tickets are the durable outcome, not the transcript — delete
        // the session so the next run starts fresh (does not rely on TTL cleanup),
        // then record the last-run timestamp.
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
        // Error or cancellation — keep the session so the next cycle naturally
        // resumes; do NOT update last_run_at.
        info!(workspace = %ws.name, "Maintainer: run failed or cancelled — session kept for resume, last_run_at unchanged");
    }

    // Backlog tickets are discovered by the poll loop (BacklogAnalysis), not via
    // explicit notification — no Manager notification needed here.
}

/// Post-run extraction: one short-budget structured LLM call over the completed session, producing
/// recommendations for the next fresh maintainer round. Strictly fail-open — any failure is logged
/// and skipped; the previously stored blob stays untouched and the run's success is unaffected.
/// Runs BEFORE session cleanup so the full accumulated transcript (including a resumed run's) is
/// available. An empty extraction still saves an empty blob (replace-only semantics: the next run
/// simply gets no block).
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

    // Replace-only semantics: even an empty extraction clears the previous blob.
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

/// Bound the persisted recommendations to [`MAINTAINER_RECOMMENDATIONS_BUDGET_BYTES`]: trim/drop
/// empty items, then keep whole items only while the serialized blob fits the budget (a lone
/// oversized item is dropped, not split).
#[must_use]
fn cap_recommendations(recs: Vec<String>) -> Vec<String> {
    let mut kept: Vec<String> = Vec::new();
    for item in recs {
        let trimmed = item.trim().to_string();
        if trimmed.is_empty() {
            continue;
        }
        kept.push(trimmed);
        let fits = serde_json::to_string(&kept)
            .is_ok_and(|s| s.len() <= MAINTAINER_RECOMMENDATIONS_BUDGET_BYTES);
        if !fits {
            kept.pop();
            break;
        }
    }
    kept
}

/// Read the previous round's recommendations and return the fresh-start initial message: an
/// advisory `<maintainer-recommendations>` block prepended to `task_text`, or `task_text` unchanged
/// when there is nothing injectable (absent/corrupt blob, or a blob older than
/// [`MAINTAINER_RECOMMENDATIONS_MAX_AGE_DAYS`] — stale blobs are cleared best-effort). Resume runs
/// never come through here; their session already contains the block from the original start.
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

/// Returns `true` if the maintainer should skip this workspace due to the fixed debounce gate.
///
/// Checks whether enough time has passed since the last maintainer run by parsing
/// `maintainer_last_run_at`, computing elapsed time relative to the
/// [`Workspace::MAINTAINER_DEBOUNCE_MINS`] interval. On parse errors (stale data) or when
/// `last_run_at` is `None` (first run), returns `false` to allow the run (fail-open).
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

/// Returns `true` if the maintainer should skip because the pre-dev pipeline (Analysis + Planning +
/// Queued) has reached `MAX_PRE_DEV_TICKETS`.
///
/// One statement over all three phases: separate per-phase counts are not one snapshot, so a ticket
/// transitioning between them could be counted twice. Fails open — an unavailable board or a failed
/// count lets the run through.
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

    /// A run already live for a workspace's deterministic id is never dispatched a second time:
    /// a run waiting for its analyses holds its own workspace, and the next cycle leaves it alone.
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
            None,
            None,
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

    /// Minimal workspace with only the fields relevant to debounce tests.
    fn ws_with(last_run_at: Option<&str>) -> Workspace {
        Workspace {
            name: "test-ws".into(),
            path: "/tmp/test".into(),
            status: WorkspaceStatus::Ready,
            maintenance_enabled: true,
            paused: false,
            maintainer_last_run_at: last_run_at.map(String::from),
            diagnostics: None,
            notes: String::new(),
            last_analyzed_commit: None,
            profile_confirmed: true,
            profile: None,
        }
    }

    /// Table-driven test for all `should_skip_maintainer_debounce` cases.
    ///
    /// Reasoning for the "just ran" case: `now_str` evaluates against the same instant, so any
    /// near-zero elapsed time produces `elapsed < debounce` → `true`.
    #[test]
    fn should_skip_maintainer_debounce_cases() {
        let now_str = Utc::now().to_rfc3339();
        let cases = [
            (
                ws_with(None),
                false,
                "no prior run → last_run_at is None → no debounce",
            ),
            (
                ws_with(Some("garbage-timestamp")),
                false,
                "unparseable timestamp → parse error → let through",
            ),
            (
                ws_with(Some(&now_str)),
                true,
                "just ran — elapsed < 5 min → skip",
            ),
            (
                ws_with(Some("2020-01-01T00:00:00Z")),
                false,
                "long ago — many years elapsed >= 5 → let through",
            ),
        ];
        for (ws, expected, reason) in &cases {
            assert_eq!(
                should_skip_maintainer_debounce(ws),
                *expected,
                "case: {reason}"
            );
        }
    }

    /// The recommendation cap: every item within the budget survives untouched, a set that
    /// overflows it is cut where the budget ends, and an item too large to fit on its own is
    /// dropped.
    #[test]
    fn cap_recommendations_cases() {
        let recs = vec!["a".to_string(), "bb".to_string(), "ccc".to_string()];
        assert_eq!(cap_recommendations(recs), vec!["a", "bb", "ccc"]);

        let recs: Vec<String> = (0..20).map(|_| "x".repeat(100)).collect();
        let out = cap_recommendations(recs);
        assert_eq!(out.len(), 19);
        assert!(
            serde_json::to_string(&out).unwrap().len() <= MAINTAINER_RECOMMENDATIONS_BUDGET_BYTES
        );

        assert!(cap_recommendations(vec!["y".repeat(3000)]).is_empty());
    }

    #[test]
    fn cap_recommendations_removes_empty_and_whitespace_items() {
        let recs = vec![
            "  ".to_string(),
            "keep".to_string(),
            String::new(),
            " also keep ".to_string(),
        ];
        assert_eq!(cap_recommendations(recs), vec!["keep", "also keep"]);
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
