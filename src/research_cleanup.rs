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
//!
//! `sweep_media` deletes generated/uploads files no media-keeping session mentions, once their own
//! mtime is a day old: a fresh artifact is never touched, and an unreadable or future stamp keeps
//! the file.

use crate::Workspace;
use crate::config;
use crate::db::params;
use crate::tools::shell::is_live_spill_name;
use anyhow::Result;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

/// Command-dump cap (bytes, soft — newest-wins) for the run's raw shell commands.
pub(crate) const COMMAND_DUMP_CAP_BYTES: usize = 10 * 1024 * 1024;
/// Filename of the raw shell-command dump inside a run folder.
pub(crate) const COMMAND_DUMP_FILE: &str = "commands.dump";
/// Per-tick scan budget (bytes of session content) for the media-keeping scan.
const MEDIA_SCAN_BUDGET_BYTES: usize = 10 * 1024 * 1024;
/// Age floor for a media deletion: only a file whose OWN mtime is at least this old is a candidate.
/// A batch of intermediates (video frames, conversion passes) is named only partly in the chat, so
/// the rest must outlive the tick that produced them; personal `generated`/`uploads` hold fresh
/// media for a day as the accepted consequence.
const MEDIA_MIN_AGE: Duration = Duration::from_hours(24);
const MEDIA_VIDEO_EXTS: &[&str] = &[".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"];
/// The top-level trees of a user's personal folder the sweep deletes from.
pub(crate) const SWEPT_MEDIA_DIRS: [&str; 2] = ["generated", "uploads"];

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
            // The persisted history holds the RAW model call: gate on the NAME first, then pay for
            // the arg-key remap (`cmd`/`script` → `command`).
            if crate::tools::normalize_tool_name(&call.name) != "shell" {
                continue;
            }
            let (_, args) = crate::tools::normalize_tool_call(&call.name, call.arguments.clone());
            if let Some(cmd) = args.get("command").and_then(serde_json::Value::as_str) {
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
    let mut seen = std::collections::HashSet::with_capacity(commands.len());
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

/// Dedup marker / folder-hold query: does a `research_cleanup` row exist for this run?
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

/// Create the durable `research_cleanup` jobs row for a run (dedup marker + folder-hold), shared by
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
        crate::work_unit::WorkUnit::of_parent(
            Some(crate::agent::registry::ParentKey::Research(
                job_id.to_string(),
            )),
            question.map(str::to_string),
        ),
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

/// Per-user keep-scan cursor (in-memory; a restart resets it). A tokio Mutex: the guard is held
/// across awaits (DB + fs), so the cleanup-loop future must stay `Send`.
static MEDIA_CURSORS: tokio::sync::Mutex<Option<HashMap<String, MediaCursor>>> =
    tokio::sync::Mutex::const_new(None);

#[derive(Default)]
struct MediaCursor {
    /// Agent id → `session_metadata.last_activity` at scan time, keyed by content VERSION rather
    /// than index or bare id: a session whose content grew must be re-scanned before the deletion
    /// pass, since deleting against a stale keep-set is the unsafe direction.
    scanned: HashMap<String, String>,
    /// Agent id → stripped content contribution. REPLACED on re-scan, never re-appended: an active
    /// session would otherwise duplicate its whole history into the keep-set each tick.
    session_content: HashMap<String, String>,
    content: String,
    /// Set when the accumulated content hit the hard cap: the set is incomplete, so the sweep is
    /// disabled.
    overflowed: bool,
}

#[cfg(test)]
async fn reset_media_cursors() {
    if let Some(map) = MEDIA_CURSORS.lock().await.as_mut() {
        map.clear();
    }
}

/// Strip `data:` URI blobs from session content.
fn strip_data_uris(content: &str) -> String {
    static RE: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"data:[A-Za-z0-9+/=:;,._-]+").expect("data URI regex compiles")
    });
    RE.replace_all(content, "").into_owned()
}

/// Recursively enumerate REGULAR files under `dir` (missing dir → empty). Entry-level symlinks are
/// skipped ENTIRELY: a symlinked directory planted inside generated/uploads must not be traversed,
/// or the deletion pass would collect real files OUTSIDE the userspace root. A top-level
/// generated/uploads dir that is itself a symlink is guarded by the caller (`read_dir` would
/// resolve it). Runs on the blocking pool — the sweep runs on the async runtime.
async fn list_files(dir: &Path) -> Vec<PathBuf> {
    let dir = dir.to_path_buf();
    tokio::task::spawn_blocking(move || {
        fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
            let Ok(rd) = std::fs::read_dir(dir) else {
                return;
            };
            for entry in rd.flatten() {
                // `DirEntry::file_type` does NOT follow symlinks.
                let Ok(ft) = entry.file_type() else {
                    continue;
                };
                let path = entry.path();
                if ft.is_dir() {
                    walk(&path, out);
                } else if ft.is_file() {
                    out.push(path);
                }
            }
        }
        let mut out = Vec::new();
        walk(&dir, &mut out);
        out
    })
    .await
    .unwrap_or_default()
}

/// Media-keeping sessions for a user: the `session_metadata` rows (agent id + `last_activity`,
/// most-recent-first) whose role can generate or upload media into the user's own folder —
/// `assistant` and `custom` — a custom role in the owner's personal folder writes into that
/// folder's `generated`/`uploads` tree, so its sessions keep those files alive too. A DB error is
/// returned, NOT swallowed as empty (an empty keep-set would satisfy full coverage and delete every
/// file), and a row that fails to decode fails the whole read for the same reason.
async fn media_keeping_session_ids(user_name: &str) -> anyhow::Result<Vec<(String, String)>> {
    crate::session::store()
        .conn
        .query_map_strict(
            "SELECT agent_id, last_activity FROM session_metadata \
             WHERE role IN ('assistant', 'custom') AND user_name = ?1 ORDER BY last_activity DESC",
            params![user_name],
            |r| Ok::<_, ::turso::Error>((r.get::<String>(0)?, r.get::<String>(1)?)),
        )
        .await
}

/// One media-keeping session's message content. A read failure must not masquerade as an empty
/// session — nor may a silently dropped bad row: the session still counts as scanned, so coverage
/// would complete without its mentions and its files would be deleted.
async fn media_keeping_session_content(agent_id: &str) -> anyhow::Result<String> {
    let contents = crate::session::store()
        .conn
        .query_map_strict(
            "SELECT content FROM sessions WHERE agent_id = ?1 ORDER BY id ASC",
            params![agent_id],
            |r| r.get::<String>(0),
        )
        .await?;
    Ok(contents.join("\n"))
}

pub async fn sweep_media() -> Result<u64> {
    sweep_media_at(&crate::users::userspaces_root()).await
}

pub(crate) async fn sweep_media_at(userspaces_root: &Path) -> Result<u64> {
    sweep_media_at_budgeted(userspaces_root, MEDIA_SCAN_BUDGET_BYTES).await
}

/// Budgeted variant — tests inject a tiny per-tick budget to drive the scan cursor.
async fn sweep_media_at_budgeted(userspaces_root: &Path, budget_bytes: usize) -> Result<u64> {
    let mut deleted = 0u64;
    let mut budget = budget_bytes;
    let mut guard = MEDIA_CURSORS.lock().await;
    let cursor_map = guard.get_or_insert_with(HashMap::new);
    let Ok(mut user_dirs) = tokio::fs::read_dir(userspaces_root).await else {
        return Ok(0);
    };
    // Prune cursors of users whose userspace dir vanished.
    let mut seen_users: HashSet<String> = HashSet::new();
    let mut complete_pass = true;
    loop {
        let user_entry = match user_dirs.next_entry().await {
            Ok(Some(e)) => e,
            Ok(None) => break,
            // A single entry-read failure (OS temp race) must not fail the whole sweep.
            Err(e) => {
                complete_pass = false;
                tracing::warn!(error = %e, "Media sweep: read_dir entry failed — skipping");
                continue;
            }
        };
        let user_path = user_entry.path();
        let Ok(file_type) = user_entry.file_type().await else {
            // Transient stat error — this user was never scanned.
            complete_pass = false;
            continue;
        };
        if !file_type.is_dir() {
            continue;
        }
        let Some(user_name) = user_path
            .file_name()
            .and_then(|n| n.to_str())
            .map(std::string::ToString::to_string)
        else {
            // Unrepresentable dir name — never scanned, so never swept.
            complete_pass = false;
            continue;
        };
        seen_users.insert(user_name.clone());
        // No overflowed early-skip here: `sweep_user_media` must run so the session-deletion reset
        // (a /clear re-enables an overflowed user) can fire, and it checks overflow after that.
        if budget == 0 {
            complete_pass = false;
            break; // budget exhausted — continue on the next tick
        }
        deleted += sweep_user_media(&user_name, &user_path, &mut budget, cursor_map).await;
    }
    if complete_pass {
        cursor_map.retain(|u, _| seen_users.contains(u));
    }
    Ok(deleted)
}

async fn sweep_user_media(
    user_name: &str,
    user_path: &Path,
    budget: &mut usize,
    cursors: &mut HashMap<String, MediaCursor>,
) -> u64 {
    let cursor = cursors.entry(user_name.to_string()).or_default();
    // Fail-open on DB trouble: a transient read failure must not stop the sweep.
    let Ok(session_ids) = media_keeping_session_ids(user_name).await else {
        tracing::warn!(user = %user_name, "Media sweep: session query failed — user skipped for this tick");
        return 0;
    };
    // A DELETED session (e.g. /clear) invalidates the accumulated keep-set: its mentions would
    // otherwise keep files forever. Reset the cursor so the remaining base is re-scanned from
    // scratch (reorders/additions never reset), and reset the overflowed flag too, so /clear
    // re-enables an overflowed user's sweep.
    let ids_now: HashSet<&str> = session_ids.iter().map(|(id, _)| id.as_str()).collect();
    if cursor
        .scanned
        .keys()
        .any(|id| !ids_now.contains(id.as_str()))
    {
        cursor.scanned.clear();
        cursor.session_content.clear();
        cursor.content.clear();
        cursor.overflowed = false;
    }
    // No assistant sessions → nothing was ever scanned → delete nothing.
    if session_ids.is_empty() {
        tracing::debug!(user = %user_name, "Media sweep: no media-keeping sessions — files kept");
        return 0;
    }
    // Overflowed keep-set (incomplete evidence): the safe direction is to delete nothing.
    if cursor.overflowed {
        return 0;
    }

    // Scan phase: advance through the session base within the tick budget. An unchanged session is
    // skipped without a DB re-read; `total` tracks the keep-set size incrementally, since
    // `cursor.content.len()` is stale until the rebuild below.
    let mut total = cursor.content.len();
    let mut changed = false;
    for (id, activity) in &session_ids {
        if cursor
            .scanned
            .get(id)
            .is_some_and(|saved| saved == activity)
        {
            continue;
        }
        if *budget == 0 {
            break;
        }
        let Ok(content) = media_keeping_session_content(id).await else {
            tracing::warn!(user = %user_name, "Media sweep: session read failed — user skipped for this tick");
            return 0;
        };
        *budget = budget.saturating_sub(content.len());
        let stripped = strip_data_uris(&content);
        // REPLACE this session's prior contribution (a grown session re-scans fully).
        let prior = cursor.session_content.get(id).map_or(0, String::len);
        let new_total = total - prior + stripped.len();
        if new_total > MEDIA_SCAN_BUDGET_BYTES * 4 {
            // Hard cap on the accumulated keep-set: the set is now incomplete, so mark overflowed
            // and disable this user's sweep (dropping old content could delete mentioned files).
            // Record the overflowing session in `scanned` too, so a later /clear of it triggers the
            // deletion-reset that clears the flag.
            cursor.overflowed = true;
            cursor.scanned.insert(id.clone(), activity.clone());
            break;
        }
        total = new_total;
        cursor.session_content.insert(id.clone(), stripped);
        cursor.scanned.insert(id.clone(), activity.clone());
        changed = true;
    }
    // Rebuild the keep-set ONCE after the scan loop.
    if changed {
        cursor.content = cursor
            .session_content
            .values()
            .cloned()
            .collect::<Vec<_>>()
            .join("\n");
    }
    // Full coverage only when EVERY session's stored activity matches the current one — a session
    // whose content grew but was not re-scanned leaves this false, so the deletion pass never runs
    // against a stale keep-set. Derived, never stored: a persisted flag would let a later
    // early-skip path delete on a stale keep-set.
    let covered = session_ids
        .iter()
        .all(|(id, activity)| cursor.scanned.get(id) == Some(activity));

    if !covered || cursor.overflowed {
        return 0;
    }
    sweep_unmentioned_files(user_path, &cursor.content).await
}

/// The deletion phase of a covered user's sweep: remove every unmentioned, old enough file.
async fn sweep_unmentioned_files(user_path: &Path, content: &str) -> u64 {
    // Basename uniqueness across this user's generated+uploads union.
    let mut base_counts: HashMap<String, usize> = HashMap::new();
    let mut files: Vec<PathBuf> = Vec::new();
    for dir in SWEPT_MEDIA_DIRS {
        let d = user_path.join(dir);
        // `symlink_metadata` (no-follow): a top-level generated/uploads symlink must not be walked.
        // `read_dir` would resolve it, and the per-entry no-follow in `list_files` cannot catch it.
        let Ok(md) = tokio::fs::symlink_metadata(&d).await else {
            continue;
        };
        if md.file_type().is_symlink() {
            continue;
        }
        for f in list_files(&d).await {
            if let Some(b) = f.file_name().and_then(|n| n.to_str()) {
                *base_counts.entry(b.to_string()).or_default() += 1;
            }
            files.push(f);
        }
    }
    // Lowercase the keep-set ONCE — the video case-insensitive match shares it.
    let content_lower = content.to_ascii_lowercase();
    // One clock read for the pass; the age floor is checked per file.
    let now = SystemTime::now();
    let mut deleted = 0u64;
    for f in files {
        if !past_age_floor(&f, now).await {
            continue;
        }
        if is_kept(&f, content, &content_lower, &base_counts) {
            continue;
        }
        // A live run's file is named in no stored session yet: ask at the last moment.
        if f.file_name().is_some_and(is_live_spill_name) {
            continue;
        }
        match tokio::fs::remove_file(&f).await {
            Ok(()) => deleted += 1,
            Err(e) => {
                tracing::warn!(file = %f.display(), error = %e, "Media sweep: delete failed");
            }
        }
    }
    deleted
}

/// Is `file` at least [`MEDIA_MIN_AGE`] old by its OWN mtime? An unreadable or future stamp keeps
/// the file.
async fn past_age_floor(file: &Path, now: SystemTime) -> bool {
    tokio::fs::symlink_metadata(file)
        .await
        .ok()
        .and_then(|md| md.modified().ok())
        .and_then(|modified| now.duration_since(modified).ok())
        .is_some_and(|age| age >= MEDIA_MIN_AGE)
}

/// Keep-detection for one file: mentioned by basename when that basename is unique in the user's
/// generated+uploads union. An AMBIGUOUS basename is KEPT — a bare-basename mention cannot be
/// attributed to one duplicate, so deleting either could destroy a mentioned file. Video extensions
/// match case-insensitively. Absolute-path mentions need no separate check: any path mention
/// contains the basename.
fn is_kept(
    file: &Path,
    content: &str,
    content_lower: &str,
    base_counts: &HashMap<String, usize>,
) -> bool {
    let Some(base) = file.file_name().and_then(|n| n.to_str()) else {
        return true; // unrepresentable name — keep (safe)
    };
    if base_counts.get(base) != Some(&1) {
        return true; // ambiguous basename — keep (over-keep is the safe direction)
    }
    if content.contains(base) {
        return true;
    }
    let lower_base = base.to_ascii_lowercase();
    MEDIA_VIDEO_EXTS.iter().any(|e| lower_base.ends_with(e)) && content_lower.contains(&lower_base)
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn init_stores() {
        crate::util::test::init_management_test_stores().await;
    }

    async fn media_fixture(user: &str) -> tempfile::TempDir {
        init_stores().await;
        let userspaces = tempfile::tempdir().unwrap();
        for sub in ["generated", "uploads"] {
            tokio::fs::create_dir_all(userspaces.path().join(user).join(sub))
                .await
                .unwrap();
        }
        userspaces
    }

    fn set_mtime(path: &Path, when: SystemTime) {
        std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .unwrap()
            .set_modified(when)
            .unwrap();
    }

    fn backdate(path: &Path) {
        set_mtime(
            path,
            SystemTime::now() - MEDIA_MIN_AGE - Duration::from_mins(1),
        );
    }

    async fn write_gen_files(userspaces: &Path, user: &str, names: &[&str]) -> Vec<PathBuf> {
        let gdir = userspaces.join(user).join("generated");
        let mut out = Vec::with_capacity(names.len());
        for n in names {
            let p = gdir.join(n);
            tokio::fs::write(&p, "x").await.unwrap();
            backdate(&p);
            out.push(p);
        }
        out
    }

    #[tokio::test]
    #[serial_test::serial(media_sweep)] // shared MEDIA_CURSORS static + session store
    async fn sweep_media_keeps_mentioned_and_removes_unmentioned_after_full_scan() {
        let userspaces = media_fixture("alice").await;
        let up = userspaces.path().join("alice").join("uploads");
        let files =
            write_gen_files(userspaces.path(), "alice", &["image_1.png", "image_2.png"]).await;
        let mentioned = &files[0];
        let orphan = &files[1];
        let upload_orphan = up.join("photo_1.jpg");
        tokio::fs::write(&upload_orphan, "x").await.unwrap();
        backdate(&upload_orphan);

        let session = format!("[IMAGE:{}]", mentioned.canonicalize().unwrap().display());
        insert_assistant_session("assistant_a", "alice", &session).await;

        reset_media_cursors().await;
        let n = sweep_media_at(userspaces.path()).await.unwrap();
        assert_eq!(n, 2, "both unmentioned files deleted");
        assert!(mentioned.exists(), "mentioned file kept");
        assert!(!orphan.exists());
        assert!(!upload_orphan.exists());

        tokio::fs::write(&orphan, "x").await.unwrap();
        backdate(orphan);
        let image3 = files[0].parent().unwrap().join("image_3.png");
        tokio::fs::write(&image3, "x").await.unwrap();
        backdate(&image3);
        let conn = &crate::session::store().conn;
        let now = crate::db::now();
        conn.execute(
            "INSERT INTO sessions (agent_id, role, content, created_at) \
             VALUES ('assistant_a', 'assistant', ?1, ?2)",
            params![
                format!("[IMAGE:{}]", orphan.canonicalize().unwrap().display()),
                now
            ],
        )
        .await
        .unwrap();
        reset_media_cursors().await;
        let n = sweep_media_at(userspaces.path()).await.unwrap();
        assert_eq!(n, 1, "only the unmentioned image_3 deleted");
        assert!(orphan.exists(), "now-mentioned orphan kept");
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
        crate::agent::message_router::persist_and_stamp(&mut result, id.to_string())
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
        crate::agent::message_router::persist_and_stamp(&mut result, id.to_string())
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

    async fn insert_assistant_session(agent_id: &str, user: &str, content: &str) {
        let conn = &crate::session::store().conn;
        let now = crate::db::now();
        conn.execute(
            "INSERT INTO session_metadata (agent_id, last_activity, user_name, workspace_name, role, created_at) \
             VALUES (?1, ?2, ?3, ?4, 'assistant', ?2)",
            params![agent_id, now.clone(), user, format!("personal:{user}")],
        )
        .await
        .unwrap();
        conn.execute(
            "INSERT INTO sessions (agent_id, role, content, created_at) \
             VALUES (?1, 'assistant', ?2, ?3)",
            params![agent_id, content, now],
        )
        .await
        .unwrap();
    }

    #[tokio::test]
    #[serial_test::serial(media_sweep)] // shared MEDIA_CURSORS static + session store
    async fn sweep_media_gates_deletion_on_full_coverage() {
        let userspaces = media_fixture("gates").await;
        let files = write_gen_files(
            userspaces.path(),
            "gates",
            &["f_a.png", "f_b.png", "f_c.png"],
        )
        .await;
        insert_assistant_session(
            "assistant_g1",
            "gates",
            &format!("[IMAGE:{}]", files[0].canonicalize().unwrap().display()),
        )
        .await;
        insert_assistant_session(
            "assistant_g2",
            "gates",
            &format!("[IMAGE:{}]", files[1].canonicalize().unwrap().display()),
        )
        .await;
        reset_media_cursors().await;

        let n = sweep_media_at_budgeted(userspaces.path(), 1).await.unwrap();
        assert_eq!(n, 0, "no deletion before full coverage");
        assert!(files[2].exists());

        let n = sweep_media_at_budgeted(userspaces.path(), 1).await.unwrap();
        assert_eq!(n, 1, "unmentioned f_c deleted after full coverage");
        assert!(files[0].exists());
        assert!(files[1].exists());
        assert!(!files[2].exists());
    }

    #[tokio::test]
    #[serial_test::serial(media_sweep)] // shared MEDIA_CURSORS static + session store
    async fn sweep_media_keep_set_is_per_user() {
        let userspaces = media_fixture("pualice").await;
        let alice_files = write_gen_files(
            userspaces.path(),
            "pualice",
            &["alice_1.png", "alice_2.png"],
        )
        .await;
        let bgen = userspaces.path().join("pubob").join("generated");
        tokio::fs::create_dir_all(&bgen).await.unwrap();
        let bf = bgen.join("bob_pic.png");
        tokio::fs::write(&bf, "x").await.unwrap();
        backdate(&bf);
        insert_assistant_session(
            "assistant_iso1",
            "pualice",
            "a log line with no file mentions",
        )
        .await;
        insert_assistant_session(
            "assistant_iso2",
            "pubob",
            &format!(
                "[IMAGE:{}]",
                alice_files[0].canonicalize().unwrap().display()
            ),
        )
        .await;
        insert_assistant_session(
            "assistant_iso3",
            "pubob",
            &format!("[IMAGE:{}]", bf.canonicalize().unwrap().display()),
        )
        .await;
        reset_media_cursors().await;
        let n = sweep_media_at(userspaces.path()).await.unwrap();
        assert_eq!(
            n, 2,
            "alice's files deleted — bob's mention is out of zone; bob's own kept"
        );
        assert!(!alice_files[0].exists());
        assert!(!alice_files[1].exists());
        assert!(bf.exists(), "bob's mentioned file kept");
    }

    #[tokio::test]
    #[serial_test::serial(media_sweep)] // shared MEDIA_CURSORS static + session store
    async fn sweep_media_rescans_grown_session_before_deleting() {
        let userspaces = media_fixture("grow").await;
        let files = write_gen_files(
            userspaces.path(),
            "grow",
            &["f_a.png", "f_b.png", "f_c.png"],
        )
        .await;
        insert_assistant_session(
            "assistant_grow1",
            "grow",
            &format!("[IMAGE:{}]", files[0].canonicalize().unwrap().display()),
        )
        .await;
        insert_assistant_session(
            "assistant_grow2",
            "grow",
            &format!("[IMAGE:{}]", files[1].canonicalize().unwrap().display()),
        )
        .await;
        let conn = &crate::session::store().conn;
        conn.execute(
            "UPDATE session_metadata SET last_activity = ?1 WHERE agent_id = 'assistant_grow1'",
            params![(chrono::Utc::now() - chrono::Duration::hours(1)).to_rfc3339()],
        )
        .await
        .unwrap();
        reset_media_cursors().await;

        assert_eq!(
            sweep_media_at_budgeted(userspaces.path(), 1).await.unwrap(),
            0,
            "no deletion before full coverage"
        );
        assert!(files[2].exists());

        // grow2's content GROWS after it was scanned: a new version must be re-scanned.
        conn.execute(
            "INSERT INTO sessions (agent_id, role, content, created_at) \
             VALUES ('assistant_grow2', 'assistant', ?1, ?2)",
            params![
                format!("[IMAGE:{}]", files[2].canonicalize().unwrap().display()),
                crate::db::now()
            ],
        )
        .await
        .unwrap();
        conn.execute(
            "UPDATE session_metadata SET last_activity = ?1 WHERE agent_id = 'assistant_grow2'",
            params![crate::db::now()],
        )
        .await
        .unwrap();

        // Tick 2 (budget 1 byte): grow2 (changed activity) is re-scanned first.
        assert_eq!(
            sweep_media_at_budgeted(userspaces.path(), 1).await.unwrap(),
            0
        );
        assert!(
            files[2].exists(),
            "mention in the grown session not yet scanned"
        );
        // Re-scan REPLACES the session's prior contribution, never appends to it.
        let cursors = MEDIA_CURSORS.lock().await;
        let c = cursors
            .as_ref()
            .expect("cursor map initialized")
            .get("grow")
            .expect("grow cursor");
        let fb_mention = format!("[IMAGE:{}]", files[1].canonicalize().unwrap().display());
        assert_eq!(
            c.content.matches(&fb_mention).count(),
            1,
            "re-scan replaced, not re-appended"
        );
        drop(cursors);
        assert_eq!(
            sweep_media_at_budgeted(userspaces.path(), 1).await.unwrap(),
            0,
            "all three files mentioned — nothing to delete"
        );
        assert!(files[0].exists());
        assert!(files[1].exists());
        assert!(
            files[2].exists(),
            "file mentioned in the grown session kept"
        );
    }

    #[tokio::test]
    #[serial_test::serial(media_sweep)] // shared MEDIA_CURSORS static + session store
    async fn sweep_media_basename_unique_across_dirs() {
        let userspaces = media_fixture("base").await;
        let up = userspaces.path().join("base").join("uploads");
        tokio::fs::create_dir_all(&up).await.unwrap();
        let g = userspaces
            .path()
            .join("base")
            .join("generated")
            .join("pic.png");
        let u = up.join("pic.png");
        tokio::fs::write(&g, "x").await.unwrap();
        tokio::fs::write(&u, "x").await.unwrap();
        backdate(&g);
        backdate(&u);
        // A bare basename mention is ambiguous (duplicate across the union), so both are kept.
        insert_assistant_session("assistant_b1", "base", "here is pic.png").await;
        reset_media_cursors().await;
        let n = sweep_media_at(userspaces.path()).await.unwrap();
        assert_eq!(n, 0, "ambiguous basename keeps both files");
        assert!(g.exists());
        assert!(u.exists());

        insert_assistant_session(
            "assistant_b2",
            "base",
            &format!("[IMAGE:{}]", u.canonicalize().unwrap().display()),
        )
        .await;
        reset_media_cursors().await;
        let n = sweep_media_at(userspaces.path()).await.unwrap();
        assert_eq!(
            n, 0,
            "ambiguous duplicate kept even when only one is mentioned"
        );
        assert!(g.exists());
        assert!(u.exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    #[serial_test::serial(media_sweep)] // shared MEDIA_CURSORS static + session store
    async fn sweep_media_does_not_follow_symlinks() {
        use std::os::unix::fs::symlink;
        let userspaces = media_fixture("sym").await;
        // A symlinked directory INSIDE generated/ pointing OUTSIDE the userspace root: traversal
        // must not follow it, or the deletion pass would collect real files outside the root,
        // violating "never delete a file whose mention was not scanned". The symlink itself is
        // never a deletion candidate (skipped by the no-follow walk). The victim is backdated: a
        // fresh one would be spared by the age floor, hiding a follow-walk.
        let outside = tempfile::tempdir().unwrap();
        let victim = outside.path().join("victim.png");
        tokio::fs::write(&victim, "x").await.unwrap();
        backdate(&victim);
        let link = userspaces
            .path()
            .join("sym")
            .join("generated")
            .join("linked");
        symlink(outside.path(), &link).unwrap();
        let files = write_gen_files(userspaces.path(), "sym", &["kept.png", "orphan.png"]).await;
        insert_assistant_session(
            "assistant_sym",
            "sym",
            &format!("[IMAGE:{}]", files[0].canonicalize().unwrap().display()),
        )
        .await;
        reset_media_cursors().await;
        let n = sweep_media_at(userspaces.path()).await.unwrap();
        assert_eq!(n, 1, "orphan deleted; symlink and outside victim untouched");
        assert!(files[0].exists(), "mentioned file kept");
        assert!(!files[1].exists(), "unmentioned file deleted");
        assert!(victim.exists(), "file outside the userspace root untouched");
        assert!(link.exists(), "symlink itself kept");
    }

    #[cfg(unix)]
    #[tokio::test]
    #[serial_test::serial(media_sweep)] // shared MEDIA_CURSORS static + session store
    async fn sweep_media_skips_top_level_symlinked_dir() {
        use std::os::unix::fs::symlink;
        let userspaces = media_fixture("topsym").await;
        // The generated/ dir ITSELF is a symlink to an outside root: never walked.
        let outside = tempfile::tempdir().unwrap();
        let victim = outside.path().join("victim.png");
        tokio::fs::write(&victim, "x").await.unwrap();
        backdate(&victim);
        let gen_dir = userspaces.path().join("topsym").join("generated");
        tokio::fs::remove_dir_all(&gen_dir).await.unwrap();
        symlink(outside.path(), &gen_dir).unwrap();
        let up = userspaces.path().join("topsym").join("uploads");
        let kept = up.join("kept.png");
        let orphan = up.join("orphan.png");
        tokio::fs::write(&kept, "x").await.unwrap();
        tokio::fs::write(&orphan, "x").await.unwrap();
        backdate(&kept);
        backdate(&orphan);
        insert_assistant_session(
            "assistant_topsym",
            "topsym",
            &format!("[IMAGE:{}]", kept.canonicalize().unwrap().display()),
        )
        .await;
        reset_media_cursors().await;
        let n = sweep_media_at(userspaces.path()).await.unwrap();
        assert_eq!(n, 1, "orphan deleted; symlinked generated tree untouched");
        assert!(kept.exists(), "mentioned uploads file kept");
        assert!(!orphan.exists(), "unmentioned uploads file deleted");
        assert!(
            victim.exists(),
            "file behind the top-level symlink untouched"
        );
        assert!(gen_dir.exists(), "top-level symlink itself kept");
    }
}
