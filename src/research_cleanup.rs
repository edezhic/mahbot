//! Research-run cleanup: per-run temp folders, results archive, the raw shell-command dump and the
//! Sanitation-agent cleanup dispatch.
//!
//! A run's folder lives under `<temp_dir()>/mahbot-research/{job_id}`, inside the readonly-shell's
//! allowed temp roots, created idempotently at dispatch and boot resume. [`release_run_folder`] is
//! the single release point. Orphans go only to the periodic temp cleaner's blunt 24-hour age rule;
//! a live run folder is protected by that cleaner's prompt instruction, never programmatically.
//!
//! At terminalization the run's raw shell commands (UNFILTERED — attribution is the cleanup agent's
//! job) are dumped in the run folder and a Sanitation agent is dispatched to clean artifacts
//! outside it. Its durable `research_cleanup` jobs row holds the folder until cleanup completes and
//! survives a crash for boot resume.

use crate::Workspace;
use crate::config;
use crate::db::params;
use anyhow::Result;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// Command-dump cap (bytes, soft — newest-wins) for the run's raw shell commands.
pub(crate) const COMMAND_DUMP_CAP_BYTES: usize = 10 * 1024 * 1024;
/// Filename of the raw shell-command dump inside a run folder.
pub(crate) const COMMAND_DUMP_FILE: &str = "commands.dump";

/// Base directory holding all per-run folders, under the daemon's temp dir.
#[must_use]
fn research_root_base() -> PathBuf {
    std::env::temp_dir().join("mahbot-research")
}

#[must_use]
pub(crate) fn run_root_path(job_id: &str) -> PathBuf {
    research_root_base().join(job_id)
}

/// Create the per-run folder (idempotent — never delete+recreate).
pub(crate) async fn ensure_run_root(job_id: &str) -> PathBuf {
    let path = run_root_path(job_id);
    if let Err(e) = tokio::fs::create_dir_all(&path).await {
        tracing::warn!(job = %job_id, error = %e, "Failed to create run root — analyst scratch writes may fail");
    }
    canonical_run_root(job_id).await.unwrap_or(path)
}

/// The run folder's canonical path in its PLAIN spelling, for callers that must not create it (a
/// manual cancel must not resurrect a folder the temp cleaner removed). Never the verbatim prefix:
/// this path reaches prompts, the workspace root and shell commands.
pub(crate) async fn canonical_run_root(job_id: &str) -> std::io::Result<PathBuf> {
    tokio::fs::canonicalize(run_root_path(job_id))
        .await
        .map(|canonical| crate::util::strip_verbatim_prefix(&canonical))
}

/// Does the run's per-run folder exist? The boot-replay crash-window classifier: the cleanup tail
/// removes the folder when cleanup completes, so absence on the replay path means cleanup already
/// ran in a previous lifetime.
///
/// Fail-closed by design: an IO error reports absence, so no row is recreated — the safe direction
/// is leaking scratch to the temp cleaner.
async fn run_folder_exists(job_id: &str) -> bool {
    tokio::fs::try_exists(run_root_path(job_id))
        .await
        .unwrap_or(false)
}

/// Does the run folder hold its command dump (the cleanup intent)? The cancel-sweep release guard:
/// a folder with a dump must survive for the cleanup tail. Errors resolve to `true` — the OPPOSITE
/// default of [`run_folder_exists`] — so only a genuine `Ok(false)` means "no dump".
pub(crate) async fn command_dump_exists(job_id: &str) -> bool {
    tokio::fs::try_exists(run_root_path(job_id).join(COMMAND_DUMP_FILE))
        .await
        .unwrap_or(true)
}

/// Release a run's per-run folder and its search-engine state.
pub(crate) async fn release_run_folder(job_id: &str) {
    if crate::workspace_index::registry_initialized() {
        crate::workspace_index::remove_engine(job_id);
    }
    let path = run_root_path(job_id);
    match tokio::fs::remove_dir_all(&path).await {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => {
            tracing::warn!(job = %job_id, error = %e, "Run-folder release: folder removal failed — left for the OS");
        }
    }
}

/// Shared results-archive location `<storage_root>/research/results/{job_id}.md` — the writer and
/// the cancel sweep must agree on it, or a cancel deletes the wrong file (or nothing).
pub(crate) fn results_archive_path(job_id: &str) -> Option<PathBuf> {
    Some(results_dir()?.join(format!("{job_id}.md")))
}

/// The companion detail file next to the answer.
pub(crate) fn detail_archive_path(job_id: &str) -> Option<PathBuf> {
    Some(results_dir()?.join(format!("{job_id}.detail.md")))
}

fn results_dir() -> Option<PathBuf> {
    Some(config::storage_root()?.join("research").join("results"))
}

/// Write the run's archived answer to the shared results archive.
pub(crate) async fn write_results_md(job_id: &str, result: &str) {
    let content = format!("# Research {job_id}\n\n## Result\n\n{result}\n");
    let _ = write_archive(job_id, "results.md", results_archive_path(job_id), &content).await;
}

/// Write the run's detail file next to the answer — the untrimmed findings, sources, verification
/// and worker-round output the answer defers to. Empty content writes nothing. Returns the path
/// actually written, so a failed write never leaves the answer pointing at a missing file.
pub(crate) async fn write_detail_md(job_id: &str, detail: &str) -> Option<PathBuf> {
    if detail.trim().is_empty() {
        return None;
    }
    write_archive(job_id, "detail.md", detail_archive_path(job_id), detail).await
}

/// Write one archive file, returning the path on success.
async fn write_archive(
    job_id: &str,
    label: &str,
    path: Option<PathBuf>,
    content: &str,
) -> Option<PathBuf> {
    let Some(path) = path else {
        tracing::warn!(job = %job_id, %label, "run artifact skipped — no config dir");
        return None;
    };
    let dir = path
        .parent()
        .expect("archive path always ends in a file name");
    if let Err(e) = tokio::fs::create_dir_all(dir).await {
        tracing::warn!(job = %job_id, %label, error = %e, "failed to create the archive dir");
        None
    } else if let Err(e) = tokio::fs::write(&path, content).await {
        tracing::warn!(job = %job_id, %label, error = %e, "run artifact not archived");
        None
    } else {
        Some(path)
    }
}

/// Extract every shell tool-call command from a session history. Read
/// [`crate::session::decoded_tool_calls`] directly — it already un-nests provider-wrapped
/// arguments; an unreadable session contributes nothing.
fn commands_from_history(history: &[crate::ChatMessage]) -> Vec<String> {
    let mut out = Vec::new();
    for msg in history {
        let Some(calls) = crate::session::decoded_tool_calls(msg) else {
            continue;
        };
        for call in calls {
            if call.name != "shell" {
                continue;
            }
            if let Some(cmd) = call
                .arguments
                .get("command")
                .and_then(serde_json::Value::as_str)
            {
                out.push(cmd.to_string());
            }
        }
    }
    out
}

/// Collect ALL shell commands from the persisted sessions of the given agents (incremental stage
/// collection — early sessions of long runs are TTL'd). UNFILTERED: the raw history IS the dump,
/// and attribution is the Sanitation agent's job. Multi-line commands do not round-trip through the
/// line-oriented dump — a documented minor fidelity loss.
pub(crate) async fn collect_agent_shell_commands(agent_ids: &[String]) -> Vec<String> {
    let store = crate::session::store();
    let mut out = Vec::new();
    for id in agent_ids {
        let history = store.load(id).await;
        out.extend(commands_from_history(&history));
    }
    out
}

/// Deduplicate while preserving order, keeping the LAST occurrence.
fn dedup_newest_wins(commands: &[String]) -> Vec<String> {
    let mut seen = HashSet::with_capacity(commands.len());
    let mut out = Vec::with_capacity(commands.len());
    for cmd in commands.iter().rev() {
        if seen.insert(cmd.clone()) {
            out.push(cmd.clone());
        }
    }
    out.reverse();
    out
}

/// Cap a command list to [`COMMAND_DUMP_CAP_BYTES`], newest wins. A command larger than the cap is
/// dropped ON ITS OWN — it could never fit, and dropping older fitting commands for it would lose
/// the only reportable evidence. THE canonical helper for every dump path.
pub(crate) fn cap_command_dump(commands: &mut Vec<String>, cap: usize) {
    commands.retain(|c| c.len() <= cap);
    let mut total: usize = commands.iter().map(String::len).sum();
    let mut drop = 0usize;
    while drop < commands.len() && total > cap {
        total -= commands[drop].len();
        drop += 1;
    }
    if drop > 0 {
        commands.drain(..drop);
    }
}

/// Write the raw command dump file INSIDE the run's per-run folder.
pub(crate) async fn write_command_dump(run_root: &Path, job_id: &str, commands: &[String]) {
    let path = run_root.join(COMMAND_DUMP_FILE);
    let mut deduped = dedup_newest_wins(commands);
    cap_command_dump(&mut deduped, COMMAND_DUMP_CAP_BYTES);
    let content = deduped.join("\n") + "\n";
    if let Err(e) = tokio::fs::write(&path, content).await {
        if e.kind() == std::io::ErrorKind::NotFound {
            tracing::debug!(job = %job_id, "command dump write skipped — run folder already released (normal end-state)");
        } else {
            tracing::warn!(job = %job_id, error = %e, "Failed to write command dump — cleanup intent degraded");
        }
    }
}

/// Read the command dump file back from the run folder. Crash-resume hook: `ResearchState.commands`
/// is serde-skip, so re-seeding from this file makes the first post-resume capture MERGE the
/// pre-crash history instead of overwriting it (early-round sessions are already TTL'd).
pub(crate) async fn read_command_dump(run_root: &Path) -> Vec<String> {
    let path = run_root.join(COMMAND_DUMP_FILE);
    match tokio::fs::read_to_string(&path).await {
        Ok(content) => content.lines().map(str::to_string).collect(),
        Err(_) => Vec::new(),
    }
}

/// Filename of the worker-round reports inside a run folder.
const WORKER_REPORTS_FILE: &str = "worker-reports.json";

/// Write the worker-round reports ("what was tested in practice") into the run folder.
pub(crate) async fn write_worker_reports(run_root: &Path, job_id: &str, reports: &[String]) {
    let path = run_root.join(WORKER_REPORTS_FILE);
    let content = serde_json::to_string(reports).unwrap_or_default();
    if let Err(e) = tokio::fs::write(&path, content).await {
        if e.kind() == std::io::ErrorKind::NotFound {
            tracing::debug!(job = %job_id, "worker-report write skipped — run folder already released (normal end-state)");
        } else {
            tracing::warn!(job = %job_id, error = %e, "Failed to write worker reports — the detail file loses what was tested in practice");
        }
    }
}

/// Read the worker-round reports back from the run folder. Crash-resume hook:
/// `ResearchState.worker_reports` is serde-skip, so a resumed run would otherwise lose them.
pub(crate) async fn read_worker_reports(run_root: &Path) -> Vec<String> {
    let path = run_root.join(WORKER_REPORTS_FILE);
    tokio::fs::read_to_string(&path)
        .await
        .ok()
        .and_then(|content| serde_json::from_str(&content).ok())
        .unwrap_or_default()
}

const CLEANUP_PROMPT_KEY: &str = "research/cleanup.md";

/// Build the cleanup task prompt: run id, per-run folder path and the command dump.
pub(crate) fn build_cleanup_prompt(
    job_id: &str,
    run_root: &Path,
    dump_path: &Path,
    ws: &Workspace,
) -> String {
    crate::prompt::substitute(
        &crate::prompt::load_prompt(CLEANUP_PROMPT_KEY),
        &[
            ("{{run_id}}", job_id),
            ("{{run_folder}}", &run_root.to_string_lossy()),
            ("{{dump_path}}", &dump_path.to_string_lossy()),
            ("{{workspace}}", &ws.name),
        ],
    )
}

/// Dedup marker query: does a `research_cleanup` row exist for this run?
pub(crate) async fn research_cleanup_row_exists(
    conn: &crate::db::Connection,
    job_id: &str,
) -> Result<bool> {
    Ok(conn
        .query_optional(
            "SELECT 1 FROM jobs WHERE id = ?1 AND kind = ?2",
            params![job_id, crate::jobs::RESEARCH_CLEANUP_KIND],
            |_| Ok::<(), anyhow::Error>(()),
        )
        .await?
        .is_some())
}

/// Boot-replay crash-window hook: a pending research-completion envelope whose run folder is still
/// present means the cleanup never ran (crash window) → recreate the row; a folder already gone
/// means it completed in a previous lifetime while the envelope stayed undelivered → skip, so a
/// per-boot duplicate cleanup round is impossible.
///
/// Spawning here would DOUBLE-run the same `cleanup_{run_id}` agent: the boot-scan arm registers
/// the same id via AgentRegistry, replacing and cancelling this dispatch. The folder test is a
/// replay discriminator only, never a dispatch condition. Called from `recover_from_restart`,
/// before the envelope is routed. `target` is the pending row's stored address — the asker the
/// cleanup row names when no queued result is left to read it from.
pub(crate) async fn dispatch_cleanup_for_pending_envelope(
    job_id: &str,
    envelope: &crate::agent::message_router::AgentJob,
    target: &str,
) {
    let Ok(Some(ws)) = crate::workspace::store()
        .get_by_name(&envelope.workspace_name)
        .await
    else {
        tracing::warn!(
            job = %job_id,
            workspace = %envelope.workspace_name,
            "Cleanup dispatch for pending envelope: workspace unresolvable"
        );
        return;
    };
    if !run_folder_exists(job_id).await {
        tracing::debug!(
            job = %job_id,
            "Run folder absent — cleanup completed in a previous lifetime; envelope replay only"
        );
        return;
    }
    if let Err(e) = create_cleanup_job_row(job_id, &ws, Some(target)).await {
        tracing::warn!(job = %job_id, error = %e, "Cleanup row creation for pending envelope failed");
    }
}

/// Create the durable `research_cleanup` jobs row for a run (the dedup marker), shared by
/// the fresh dispatch, the boot-replay hook and tests. `known_asker` is the delivery target the
/// caller already computed — the asker the row takes when given, else the stored one
/// ([`crate::jobs::cleanup_asker`]). `Ok(Some(prompt))` when the row was created, `Ok(None)` when it
/// already exists. Idempotent.
pub(crate) async fn create_cleanup_job_row(
    job_id: &str,
    ws: &Workspace,
    known_asker: Option<&str>,
) -> Result<Option<String>> {
    let conn = &crate::session::store().conn;
    // The row itself is the dedup marker: a surviving row means a cleanup is already pending.
    if research_cleanup_row_exists(conn, job_id).await? {
        tracing::info!(job = %job_id, "Research cleanup already dispatched — skipping");
        return Ok(None);
    }

    let run_root = ensure_run_root(job_id).await;
    // `ensure_run_root` is idempotent, so on the replay path this is a no-op; it stays as a
    // defensive recreate for the fresh path, where the temp cleaner could otherwise hand the agent
    // a prompt pointing at a missing folder.
    let dump_path = run_root.join(COMMAND_DUMP_FILE);
    let prompt = build_cleanup_prompt(job_id, &run_root, &dump_path, ws);

    // The run's asker, so the same id does not change hands when this row appears or when the result
    // it was read from is delivered — the same rule the cancel path's
    // `jobs::transition_research_to_cleanup` applies.
    let asker =
        crate::jobs::cleanup_asker(crate::jobs::AskSource::Conn(conn), job_id, known_asker).await;
    // Durable jobs row: id == run_id (folder name) → the row holds the folder.
    crate::jobs::spawn_job(
        conn,
        job_id,
        &prompt,
        &ws.name,
        "",
        "",
        crate::Role::Sanitation,
        &[crate::jobs::NewAgent {
            agent_id: crate::address::AgentAddress::cleanup(job_id).id(),
            kind: crate::jobs::AgentKind::Sanitation,
            idx: None,
            task: prompt.clone(),
        }],
        &crate::jobs::SpawnChild::ResearchCleanup,
        crate::jobs::Dispatch {
            dispatcher: asker.as_deref(),
            ..Default::default()
        },
    )
    .await
    .map_err(|e| {
        tracing::error!(job = %job_id, error = %e, "Failed to spawn research cleanup job");
        e
    })?;
    Ok(Some(prompt))
}

/// Dispatch the Sanitation-role cleanup agent for a terminalized research run.
///
/// Fire-and-forget: result delivery is never delayed; the spawn lives in [`spawn_cleanup_agent`].
/// The run folder is held by the durable `research_cleanup` row until cleanup completes. Dispatch
/// is UNCONDITIONAL, and the row-exists dedup inside `create_cleanup_job_row` covers the crash
/// window. Delete capability comes from Role::Sanitation's standard toolset — the readonly guard's
/// TEMP_MUTATORS gate on the path, not the role — so no custom toolset is needed.
pub(crate) async fn dispatch_research_cleanup(
    job_id: &str,
    question: &str,
    ws: &Workspace,
    known_asker: Option<&str>,
) -> Result<()> {
    let Some(prompt) = create_cleanup_job_row(job_id, ws, known_asker).await? else {
        return Ok(());
    };
    spawn_cleanup_agent(job_id, question, ws, &prompt);
    Ok(())
}

/// Spawn the Sanitation-role cleanup agent fire-and-forget for a terminalized (or cancelled) run
/// whose `research_cleanup` row already exists with `prompt` as its task.
///
/// Deliberately a raw `tokio::spawn`, not `spawn_cancellable`: this is not a daemon task, and it
/// does NOT survive process shutdown. Durability is the jobs row, which the boot scan resumes after
/// a HARD crash; a graceful-drain abort is terminalized on every exit path instead, with its
/// outside-folder scratch never cleaned and never retried (the pinned decision). `question` is
/// threaded observationally only, so the Running Agents view keeps the group's question header.
pub(crate) fn spawn_cleanup_agent(job_id: &str, question: &str, ws: &Workspace, prompt: &str) {
    let ws = ws.clone();
    let job_id_log = job_id.to_string();
    let agent_id = crate::address::AgentAddress::cleanup(job_id).id();
    let agent_id_log = agent_id.clone();
    let job_id = job_id.to_string();
    let question = question.to_string();
    let prompt = prompt.to_string();
    tokio::spawn(async move {
        run_cleanup_agent_and_finish(&job_id, Some(&question), &ws, &prompt).await;
    });
    tracing::info!(job = %job_id_log, agent = %agent_id_log, "Research cleanup agent spawned");
}

/// Run the cleanup agent and finish: log the outcome and release the run folder.
async fn run_cleanup_agent_and_finish(
    job_id: &str,
    question: Option<&str>,
    ws: &Workspace,
    prompt: &str,
) {
    let agent_id = crate::address::AgentAddress::cleanup(job_id).id();
    let (agent, response) = crate::agent::run_default_agent(
        &agent_id,
        crate::Role::Sanitation,
        ws,
        prompt,
        false,
        None,
        crate::work_unit::WorkUnit::research(job_id.to_string(), question.unwrap_or_default()),
    )
    .await;
    // The cleaner's final response is logged for observability only. A manual-cancel kill is not a
    // failure: the tail still releases the folder (double-release safe) and terminalizes the row.
    let report = if agent.is_cancelled() {
        "cancelled (manual research-run cancel)".to_string()
    } else {
        response.unwrap_or_else(|| {
            format!(
                "Research cleanup FAILED (job {job_id}): {}",
                agent
                    .failure
                    .clone()
                    .unwrap_or_else(|| "no failure detail".to_string())
            )
        })
    };
    tracing::info!(
        job = %job_id,
        agent = %agent_id,
        "Research cleanup finished: {}",
        &report
    );
    // Release the folder — the sole deleter of folders WITH a dump (the dump-less cancel sweep,
    // guarded by [`command_dump_exists`], is the other release point): search-engine state, folder,
    // then row. Folder before row, so a crash between them leaves row + no folder, which boot
    // resume converges from in one extra round. Invariant, up to that bounded sweep race: cleanup
    // row exists ⟺ cleanup not finished.
    release_run_folder(job_id).await;
    let _ = crate::jobs::terminalize_job(&crate::session::store().conn, job_id).await;
}

/// Boot-scan resume of a `research_cleanup` job: re-dispatch the agent with the stored task (the
/// row survived a crash mid-cleanup). The row still holds the folder — recreated empty if the crash
/// hit the release window — so cleanup completes and releases it like a fresh dispatch.
pub(crate) async fn resume_research_cleanup(job_id: &str, ws: &Workspace) {
    let Some((caller, _role)) = crate::jobs::resume_job_preamble(
        &crate::session::store().conn,
        job_id,
        "Research cleanup resume",
        "Research cleanup resume",
    )
    .await
    else {
        // None = drain abort: the row and its hold on the folder survive for the next boot.
        return;
    };
    let prompt = caller.task.clone();
    // The row stores the cleanup prompt, not the research question.
    run_cleanup_agent_and_finish(job_id, None, ws, &prompt).await;
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn init_stores() {
        crate::util::test::init_management_test_stores().await;
    }

    /// The cleanup row carries the run's asker, so the same id stays the same holder's work after
    /// the result it was read from has been delivered.
    #[tokio::test]
    async fn the_cleanup_row_keeps_the_runs_asker_after_delivery() {
        init_stores().await;
        crate::util::test::create_test_workspace("/tmp/test_ws_cleanup_asker", "cleanup_asker_ws")
            .await;
        let ws = crate::workspace::test_ws_named("/tmp/test_ws_cleanup_asker", "cleanup_asker_ws");
        let conn = &crate::session::store().conn;
        let id = "run_asker";
        let mut result = crate::agent::message_router::admin_assistant_job(
            "the findings".to_string(),
            crate::agent::message_router::MessageKind::ResearchResult,
            None,
        );
        let target = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        crate::agent::message_router::persist_and_stamp(&mut result, id.to_string(), &target)
            .await
            .expect("the run's result, still queued");
        let asker = crate::jobs::pending_envelope(conn, id)
            .await
            .unwrap()
            .expect("the queued result")
            .1;

        create_cleanup_job_row(id, &ws, None)
            .await
            .expect("the cleanup row");

        let recorded = crate::jobs::job_row(conn, id)
            .await
            .unwrap()
            .expect("the cleanup row")
            .caller_agent_id;
        assert_eq!(
            recorded.as_deref(),
            Some(asker.as_str()),
            "the row names the run's asker, not the pass's own"
        );
        crate::jobs::delete_pending_job(conn, id).await.unwrap();
        let recorded = crate::jobs::job_row(conn, id)
            .await
            .unwrap()
            .expect("the cleanup row")
            .caller_agent_id;
        assert_eq!(
            recorded.as_deref(),
            Some(asker.as_str()),
            "delivering the result does not change the id's hands"
        );
    }

    /// The cleanup row names the completion's own delivery target when nothing is left to read an
    /// asker from: a stop that deletes the queued result before the row is opened does not take the
    /// id out of its holder's hands.
    #[tokio::test]
    async fn the_cleanup_row_keeps_the_completions_asker_when_no_result_is_queued() {
        init_stores().await;
        crate::util::test::create_test_workspace(
            "/tmp/test_ws_cleanup_stopped",
            "cleanup_stopped_ws",
        )
        .await;
        let ws =
            crate::workspace::test_ws_named("/tmp/test_ws_cleanup_stopped", "cleanup_stopped_ws");
        let conn = &crate::session::store().conn;
        let id = "run_asker_stopped";
        let asker = crate::address::AgentAddress::assistant("guest-one").id();
        create_cleanup_job_row(id, &ws, Some(&asker))
            .await
            .expect("the cleanup row");
        assert_eq!(
            crate::jobs::job_row(conn, id)
                .await
                .unwrap()
                .expect("the cleanup row")
                .caller_agent_id
                .as_deref(),
            Some(asker.as_str())
        );
    }

    /// The cancel handoff's cleanup row names the same asker as the completion's: the target of the
    /// run's queued result, never the command line that dispatched it, so the same id is the same
    /// holder's whichever writer opened its cleanup row.
    #[tokio::test]
    async fn the_cancel_handoffs_cleanup_row_names_the_same_asker() {
        init_stores().await;
        let conn = &crate::session::store().conn;
        let id = "run_asker_cancel";
        // A command-line research call records the command line as the run's caller (the agent id
        // of every CLI tool call), while the result it produces is addressed to the admin's
        // Assistant — the two really differ on this path.
        crate::jobs::spawn_job(
            conn,
            id,
            "question?",
            "cleanup_asker_ws",
            crate::users::ADMIN_USER_NAME,
            crate::cli::CHANNEL,
            crate::Role::Assistant,
            &[],
            &crate::jobs::SpawnChild::Research,
            crate::jobs::Dispatch {
                dispatcher: Some(crate::cli::CHANNEL),
                ..Default::default()
            },
        )
        .await
        .expect("the run's row");
        let mut result = crate::agent::message_router::admin_assistant_job(
            "the findings".to_string(),
            crate::agent::message_router::MessageKind::ResearchResult,
            None,
        );
        let target = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        crate::agent::message_router::persist_and_stamp(&mut result, id.to_string(), &target)
            .await
            .expect("the run's result, still queued");
        let asker = crate::jobs::cleanup_asker(crate::jobs::AskSource::Conn(conn), id, None)
            .await
            .expect("the queued result's target");
        assert_ne!(
            asker,
            crate::cli::CHANNEL,
            "the queued result names the admin's Assistant, not the command line that dispatched it"
        );

        crate::jobs::transition_research_to_cleanup(conn, id, "clean up", "cleanup_asker_ws", None)
            .await
            .expect("the handoff");

        assert_eq!(
            crate::jobs::job_row(conn, id)
                .await
                .unwrap()
                .expect("the cleanup row")
                .caller_agent_id
                .as_deref(),
            Some(asker.as_str()),
            "the handoff writes the same asker the completion's cleanup row does"
        );
    }

    #[tokio::test]
    async fn dispatch_research_cleanup_deduped_by_jobs_row() {
        init_stores().await;
        crate::util::test::create_test_workspace("/tmp/test_ws_cleanup", "test_ws").await;
        let ws = crate::workspace::test_ws_named("/tmp/test_ws_cleanup", "test_ws");
        // Pre-create the cleanup jobs row (what a first dispatch leaves behind), so the dispatch
        // returns before spawning and no live agent races the assertions below.
        crate::jobs::spawn_job(
            &crate::session::store().conn,
            "run_dedup",
            "task",
            &ws.name,
            "",
            "",
            crate::Role::Sanitation,
            &[],
            &crate::jobs::SpawnChild::ResearchCleanup,
            crate::jobs::Dispatch::default(),
        )
        .await
        .unwrap();
        assert!(
            research_cleanup_row_exists(&crate::session::store().conn, "run_dedup")
                .await
                .unwrap(),
            "the pre-created row is the dedup marker"
        );
        dispatch_research_cleanup("run_dedup", "test question", &ws, None)
            .await
            .unwrap();
        let rows = crate::session::store()
            .conn
            .query(
                "SELECT COUNT(*) FROM jobs WHERE id = 'run_dedup' AND kind = ?1",
                params![crate::jobs::RESEARCH_CLEANUP_KIND],
            )
            .await
            .unwrap();
        assert_eq!(rows[0].get::<i64>(0).unwrap(), 1, "single cleanup job row");
        let sessions = crate::session::store()
            .conn
            .query(
                "SELECT COUNT(*) FROM session_metadata WHERE agent_id = 'cleanup_run_dedup'",
                (),
            )
            .await
            .unwrap();
        assert_eq!(
            sessions[0].get::<i64>(0).unwrap(),
            0,
            "deduped dispatch must not spawn the cleanup agent"
        );
        crate::jobs::terminalize_job(&crate::session::store().conn, "run_dedup")
            .await
            .unwrap();
    }
}
