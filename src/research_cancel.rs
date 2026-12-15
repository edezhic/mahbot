//! The deep-research cancel action and the cancelled-run sweep; live runs' stops live in
//! [`crate::stop`].
//!
//! A manual cancel is PERMANENT — the run can never resume, re-dispatch or deliver an answer — and
//! the ORCHESTRATOR's cancelled exit owns dump finalization, cleanup dispatch and folder release.

use crate::Workspace;
use crate::agent::registry::ParentKey;
use crate::research_cleanup::COMMAND_DUMP_FILE;

/// What a cancel did to a deep round, so the caller can say what actually happened.
pub(crate) enum ResearchStop {
    /// An orchestrator is alive: it ends at its next stage boundary, and its cancelled exit never
    /// delivers a report.
    Cooperative,
    /// No orchestrator was alive, so the run's durable rows — a queued report included — were
    /// swept here.
    Swept,
    /// No orchestrator was alive and the sweep failed: the rows stay for the boot resume.
    SweepFailed,
}

/// The manual cancel action, run from the GUI on confirm and the workspace abandon path. The run's
/// cancel signal is fired FIRST, before any row deletion, so the orchestrator observes it at its
/// next boundary and stops; every agent of the run is then cancelled as a group via its parent key,
/// and the run's call-registry rows are removed so the group leaves Running Agents at once.
/// Cancellation is cooperative, so an in-flight call may finish but no new sub-agents spawn. With
/// no orchestrator alive to observe the signal, the durable rows are swept directly (the folder
/// release is dump-guarded); otherwise its cancelled-exit handoff owns the rest. Infallible by
/// design: some path always makes progress, and the answer says which one.
pub(crate) async fn cancel_research_run(job_id: &str) -> ResearchStop {
    crate::stop::fire(job_id);
    crate::agent::registry::AGENT_REGISTRY
        .cancel_by_parent_key(&ParentKey::Research(job_id.to_string()));
    crate::agent::registry::NON_AGENT_CALLS
        .remove_by_parent_key(&ParentKey::Research(job_id.to_string()));
    if crate::stop::is_registered(job_id) {
        return ResearchStop::Cooperative;
    }
    match sweep_cancelled_run(job_id).await {
        Ok(()) => ResearchStop::Swept,
        Err(e) => {
            tracing::warn!(job = %job_id, error = %e, "cancel sweep failed — durable rows left for boot resume");
            ResearchStop::SweepFailed
        }
    }
}

/// Remove a cancelled run's durable state terminally — the no-orchestrator path. The pending_jobs
/// row (a persisted report would be replayed at boot) and the jobs row go in ONE tx
/// ([`crate::jobs::delete_round_rows`]), which owns the ordering rule; its DELETE cascades
/// research_jobs and the roster, and removes a `research_cleanup` row too (it reuses id == run_id).
/// The folder goes ONLY when it has NO `commands.dump` — the dump is the cleanup intent and must
/// survive for the cleanup tail — then the archive and its detail companion. Every statement is a
/// no-op on missing rows.
pub(crate) async fn sweep_cancelled_run(job_id: &str) -> Result<(), String> {
    let conn = &crate::session::store().conn;
    crate::jobs::delete_round_rows(conn, job_id)
        .await
        .map_err(|e| format!("{e:#}"))?;
    if crate::research_cleanup::command_dump_exists(job_id).await {
        tracing::warn!(
            job = %job_id,
            "run folder has a command dump — cleanup intent present, folder NOT released (left for the cleanup tail / periodic temp cleaner)"
        );
    } else {
        crate::research_cleanup::release_run_folder(job_id).await;
    }
    delete_results_archive(job_id).await;
    Ok(())
}

/// The orchestrator's cancelled-exit cleanup, owner of the run-folder release. The command dump is
/// ALREADY FINAL here BY CONSTRUCTION — capture writes are awaited inline and the exit is reachable
/// only after the round's members were reaped — so nothing deletes the folder out from under it.
pub(crate) async fn hand_off_cancelled_run(
    job_id: &str,
    ws: &Workspace,
    question: &str,
    known_asker: Option<&str>,
) -> Result<(), String> {
    if let Some(prompt) = hand_off_rows(job_id, ws, known_asker).await? {
        crate::research_cleanup::spawn_cleanup_agent(job_id, question, ws, &prompt);
    }
    Ok(())
}

/// Extracted for testability: `Some(prompt)` when the row became a `research_cleanup` row, `None`
/// when suppressed (a cleanup row already exists, so the boot-resumable tail owns the folder).
async fn hand_off_rows(
    job_id: &str,
    ws: &Workspace,
    known_asker: Option<&str>,
) -> Result<Option<String>, String> {
    let conn = &crate::session::store().conn;
    if crate::research_cleanup::research_cleanup_row_exists(conn, job_id)
        .await
        .map_err(|e| format!("{e:#}"))?
    {
        // DEFENSIVE: not expected on the Cancelled exits — cleanup dispatch follows a completion
        // boundary they never reach; this keeps the racing-completion window safe.
        if let Err(e) = conn
            .execute(
                "DELETE FROM pending_jobs WHERE id = ?1",
                crate::db::params![job_id],
            )
            .await
        {
            tracing::warn!(job = %job_id, error = %e, "pending_jobs removal failed during cancel handoff");
        }
        delete_results_archive(job_id).await;
        return Ok(None);
    }
    if !crate::research_cleanup::command_dump_exists(job_id).await {
        sweep_cancelled_run(job_id).await?;
        return Ok(None);
    }
    // Canonical run root — NEVER ensure_run_root: a manual cancel must not resurrect a folder the
    // temp cleaner already removed.
    let run_root = crate::research_cleanup::canonical_run_root(job_id)
        .await
        .map_err(|e| format!("{e:#}"))?;
    let dump_path = run_root.join(COMMAND_DUMP_FILE);
    let prompt = crate::research_cleanup::build_cleanup_prompt(job_id, &run_root, &dump_path, ws);
    crate::jobs::transition_research_to_cleanup(conn, job_id, &prompt, &ws.name, known_asker)
        .await
        .map_err(|e| format!("{e:#}"))?;
    delete_results_archive(job_id).await;
    Ok(Some(prompt))
}

/// Fail-open: a leftover archive is a bounded race with a racing terminalize write.
async fn delete_results_archive(job_id: &str) {
    for (label, path) in [
        (
            "results.md",
            crate::research_cleanup::results_archive_path(job_id),
        ),
        (
            "detail.md",
            crate::research_cleanup::detail_archive_path(job_id),
        ),
    ] {
        let Some(path) = path else {
            continue;
        };
        match tokio::fs::remove_file(&path).await {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                tracing::warn!(job = %job_id, error = %e, "{label} archive deletion failed — left on disk");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jobs::SpawnChild;
    use crate::util::test::JobRowBuilder;
    use std::path::PathBuf;

    // A cancelled run's durable state: the jobs row shape, the folder's contents (a `commands.dump`
    // is the cleanup intent) and whether the run left a persisted report.
    enum Folder {
        Empty,
        Scratch,
        Dump,
    }

    /// What the completion boundary left: the `pending_jobs` envelope AND its results archive.
    enum Report {
        None,
        Persisted,
    }

    struct Seeded {
        id: &'static str,
        root: PathBuf,
        archive: PathBuf,
        detail: PathBuf,
    }

    impl Seeded {
        async fn research(id: &'static str, folder: Folder, report: Report) -> Self {
            crate::util::test::init_management_test_stores().await;
            crate::jobs::spawn_job(
                &crate::session::store().conn,
                id,
                "question?",
                "ws",
                "u",
                "telegram",
                crate::Role::Assistant,
                &[],
                &SpawnChild::Research,
                crate::jobs::Dispatch::default(),
            )
            .await
            .unwrap();
            Self::seed(id, folder, report).await
        }

        /// The same `kind='research'` row with no `research_jobs` child: `spawn_job` always writes
        /// one, so this shape is seeded directly.
        async fn research_without_child(id: &'static str, folder: Folder, report: Report) -> Self {
            crate::util::test::init_management_test_stores().await;
            JobRowBuilder::new(
                &crate::session::store().conn,
                id,
                "research",
                "assistant",
                "ws",
            )
            .task("question?")
            .user_name("u")
            .channel("telegram")
            .timestamps(crate::db::now())
            .insert()
            .await
            .unwrap();
            Self::seed(id, folder, report).await
        }

        async fn terminalized(id: &'static str, folder: Folder, report: Report) -> Self {
            crate::util::test::init_management_test_stores().await;
            crate::jobs::spawn_job(
                &crate::session::store().conn,
                id,
                "cleanup prompt",
                "ws",
                "",
                "",
                crate::Role::Sanitation,
                &[],
                &SpawnChild::ResearchCleanup,
                crate::jobs::Dispatch::default(),
            )
            .await
            .unwrap();
            Self::seed(id, folder, report).await
        }

        /// The archive path resolves under the test root, never the owner's storage.
        async fn seed(id: &'static str, folder: Folder, report: Report) -> Self {
            let root = crate::research_cleanup::ensure_run_root(id).await;
            match folder {
                Folder::Empty => {}
                Folder::Scratch => {
                    tokio::fs::write(root.join("scratch.txt"), "scratch")
                        .await
                        .unwrap();
                }
                Folder::Dump => {
                    tokio::fs::write(root.join(COMMAND_DUMP_FILE), "shell cmd")
                        .await
                        .unwrap();
                }
            }
            let archive = crate::research_cleanup::results_archive_path(id).unwrap();
            let detail = crate::research_cleanup::detail_archive_path(id).unwrap();
            if matches!(report, Report::Persisted) {
                // The router's own persist: the envelope is the production serialization, never a
                // hand-written copy.
                crate::agent::message_router::persist_pending(
                    &crate::agent::message_router::AgentJob {
                        content: "report".to_string(),
                        workspace_name: "ws".to_string(),
                        user_name: "u".to_string(),
                        channel: "telegram".to_string(),
                        kind: crate::agent::message_router::MessageKind::ResearchResult,
                        role: crate::Role::Assistant,
                        reply_target: None,
                        pending_job_id: None,
                        pause_notice_id: None,
                        originating_workspace: None,
                        custom_role: None,
                        reply_to_custom: None,
                        urgent: false,
                        extract: None,
                        suppressed: false,
                    },
                    id.to_string(),
                )
                .await
                .unwrap();
                tokio::fs::create_dir_all(archive.parent().unwrap())
                    .await
                    .unwrap();
                tokio::fs::write(&archive, "archive").await.unwrap();
                tokio::fs::write(&detail, "detail").await.unwrap();
            }
            Self {
                id,
                root,
                archive,
                detail,
            }
        }

        /// A count, not a presence flag: a leftover duplicate is one of the failures watched for.
        async fn rows(&self, table: &str) -> usize {
            crate::session::store()
                .conn
                .query(
                    &format!("SELECT id FROM {table} WHERE id = ?1"),
                    crate::db::params![self.id],
                )
                .await
                .unwrap()
                .len()
        }
    }

    /// The sweep removes everything the run left behind — jobs row, `research_jobs` child by
    /// cascade, the pending report row, the folder and the archive — for a run cancelled
    /// mid-flight and for one already terminalized into its `research_cleanup` row.
    #[tokio::test]
    async fn sweep_removes_rows_folder_and_archive_for_a_dump_less_run() {
        let run = Seeded::research(
            "research_cancel_midrun_1",
            Folder::Scratch,
            Report::Persisted,
        )
        .await;

        sweep_cancelled_run(run.id).await.unwrap();

        assert_eq!(run.rows("jobs").await, 0, "jobs row removed");
        assert_eq!(
            run.rows("research_jobs").await,
            0,
            "research_jobs child row removed by cascade"
        );
        assert_eq!(
            run.rows("pending_jobs").await,
            0,
            "pending row removed — no boot replay"
        );
        assert!(!run.root.exists(), "run folder removed");
        assert!(!run.archive.exists(), "results.md archive removed");
        assert!(!run.detail.exists(), "detail.md archive removed");

        let run = Seeded::terminalized(
            "research_cancel_terminal_1",
            Folder::Empty,
            Report::Persisted,
        )
        .await;

        sweep_cancelled_run(run.id).await.unwrap();

        assert_eq!(run.rows("jobs").await, 0, "cleanup job row removed");
        assert_eq!(
            run.rows("pending_jobs").await,
            0,
            "pending report row removed"
        );
        assert!(!run.root.exists());
        assert!(!run.archive.exists());
        assert!(!run.detail.exists(), "detail.md archive removed");
    }

    #[tokio::test]
    async fn sweep_never_releases_folder_with_command_dump() {
        let run = Seeded::research_without_child(
            "research_cancel_dump_guard_1",
            Folder::Dump,
            Report::Persisted,
        )
        .await;

        sweep_cancelled_run(run.id).await.unwrap();

        assert_eq!(run.rows("jobs").await, 0, "jobs row removed");
        assert_eq!(run.rows("pending_jobs").await, 0, "pending row removed");
        assert!(
            run.root.exists(),
            "run folder held — cleanup intent present"
        );
        assert!(
            run.root.join(COMMAND_DUMP_FILE).exists(),
            "command dump survives"
        );
        assert!(!run.archive.exists(), "results.md archive removed");
        assert!(!run.detail.exists(), "detail.md archive removed");
    }

    #[tokio::test]
    async fn cancel_handoff_without_dump_sweeps() {
        let run =
            Seeded::research("research_handoff_no_dump_1", Folder::Scratch, Report::None).await;
        let ws = crate::workspace::test_ws("/tmp/test_ws_handoff_no_dump");

        assert!(
            hand_off_rows(run.id, &ws, None).await.unwrap().is_none(),
            "no dump → no cleanup prompt"
        );
        assert_eq!(run.rows("jobs").await, 0, "research row swept");
        assert!(!run.root.exists(), "dump-less folder released");
    }

    #[tokio::test]
    async fn complete_durable_job_rolls_back_when_run_cancelled() {
        crate::util::test::init_management_test_stores().await;
        let job_id = "research_cancel_complete_1";
        let ws = crate::workspace::test_ws("/tmp/test_ws_research_cancel_complete");
        crate::jobs::spawn_job(
            &crate::session::store().conn,
            job_id,
            "q",
            &ws.name,
            "caller-user",
            "telegram",
            crate::Role::Assistant,
            &[],
            &crate::jobs::SpawnChild::Research,
            crate::jobs::Dispatch::default(),
        )
        .await
        .unwrap();
        let _guard = crate::stop::register(job_id);
        crate::stop::fire(job_id);
        let envelope = crate::jobs::complete_durable_job(
            job_id,
            "report".to_string(),
            crate::agent::message_router::MessageKind::ResearchResult,
            crate::Role::Assistant,
            "caller-user",
            "telegram",
            &ws.name,
            None,
            None,
            None,
            false,
        )
        .await;
        // The gate rolled the completion back: no pending row (no boot replay), jobs row survives.
        let conn = &crate::session::store().conn;
        let pending = conn
            .query(
                "SELECT id FROM pending_jobs WHERE id = ?1",
                crate::db::params![job_id],
            )
            .await
            .unwrap();
        assert!(
            pending.is_empty(),
            "rolled-back completion leaves no pending row"
        );
        let jobs = conn
            .query(
                "SELECT id FROM jobs WHERE id = ?1",
                crate::db::params![job_id],
            )
            .await
            .unwrap();
        assert_eq!(
            jobs.len(),
            1,
            "job row survives the rollback — the sweep deletes it"
        );
        assert!(
            envelope.pending_job_id.is_none(),
            "the envelope records that nothing was queued"
        );
    }
}
