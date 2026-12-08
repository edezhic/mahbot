//! The durable single-worker round body (`run_implement_with_job`): the worker sub-agent a
//! `send` `worker` call dispatches, with full shell/read/edit/search access.
//!
//! [`crate::tools::SyncDurableCore::Worker`] dispatches the round (sync for the Engineer,
//! async for the admin Assistant and custom roles); this module owns the round body only,
//! the tool half living in [`crate::tools::send`]. The jobs-row kind stays `implement`.

use crate::agent::run_agent;
use crate::{Role, Workspace};
use anyhow::anyhow;

/// Write a fresh round's durable rows — the jobs row and the single-worker roster, in ONE
/// tx — and return the worker's agent id, taken from the call's own
/// [`CoreJobArgs`](crate::tools::CoreJobArgs).
/// The fresh-spawn half of [`run_implement_with_job`], shared with the command line's
/// handover ([`hand_over_worker_round`]), which needs these rows down BEFORE it answers.
pub(crate) async fn spawn_implement_rows(
    exec: &Workspace,
    task: &str,
    args: &crate::tools::CoreJobArgs<'_>,
) -> anyhow::Result<String> {
    // The helper's own precondition, a fault rather than a caller-facing refusal: rows are
    // written for a FRESH dispatch only, the call whose spawn record is present (a resume
    // inserts no row — see [`CoreJobArgs::spawn`](crate::tools::CoreJobArgs::spawn)).
    let Some(record) = args.spawn.as_ref() else {
        return Err(super::internal_fault(
            "a fresh worker dispatch carries no spawn record",
        ));
    };
    let worker_agent_id = crate::address::AgentAddress::analyze(&exec.name, Role::Worker.as_str())
        .id()
        + &crate::generate_suffix();
    // Single-worker roster: one tx puts the job + the worker row down before any session write.
    let agents = vec![crate::jobs::NewAgent {
        agent_id: worker_agent_id.clone(),
        kind: crate::jobs::AgentKind::Worker,
        idx: Some(0),
        task: task.to_string(),
    }];
    let conn = &crate::session::store().conn;
    crate::jobs::spawn_job(
        conn,
        args.job_id,
        task,
        record.delivery_name,
        args.user_name,
        args.channel,
        args.caller_role,
        &agents,
        &crate::jobs::SpawnChild::Implement,
        crate::jobs::Dispatch {
            caller: args.caller_agent_id,
            // The round's execution directory, so a restart resumes into the same one.
            exec_dir: record.exec_dir,
            // The calling custom role's launch, so a resume rebuilds an envelope to its branch.
            custom: record.custom_launch,
            // A chain step's row carries the chain, so a restart resumes the same chain.
            chain: args.chain,
            // An ordinary round's row carries the schema, so a restart still transforms the answer.
            extract: args.extract,
            // A caller that asked for no delivery: durable on the row, so the resume delivers
            // nothing either.
            suppressed: record.suppressed,
            ..Default::default()
        },
    )
    .await?;
    Ok(worker_agent_id)
}

/// Who a worker round runs for: the identity its durable `jobs` row carries, the chain it is a
/// step of, and the schema its answer must come back as.
struct RoundCaller<'a> {
    job_id: &'a str,
    caller_role: Role,
    user_name: &'a str,
    channel: &'a str,
    chain: Option<&'a crate::launch::Chain>,
    extract: Option<&'a crate::extract::Extract>,
    /// The caller asked that the round's result be delivered nowhere — durable on its row, so the
    /// resume that runs the round delivers nothing either.
    suppressed: bool,
}

/// The COMMAND LINE's handover of a worker round.
///
/// [`crate::tools::SyncDurableCore::spawn_dispatch`] answers its caller as soon as the round
/// starts, which is right for an agent whose own turn is durable. The command line is
/// answered and gone the moment it returns, so the round's durable rows are written FIRST
/// (awaited) and the round then runs as a RESUME of its own rows — exactly the round a crash
/// between the two would have started at the next boot, so a restart neither loses the
/// handover nor repeats it. The job row carries the command line's own user and channel;
/// there is no agent session and no custom-role launch behind a shell caller, so neither is
/// threaded through. `Err` is a failed row write: nothing was dispatched, and the caller may
/// be told the handover did not happen. `Ok` is the id its acknowledgement names.
pub(crate) async fn hand_over_worker_round(
    delivery: &Workspace,
    place: Option<&Workspace>,
    task: &str,
    caller_role: Role,
    job_id: &str,
    extract: Option<&crate::extract::Extract>,
    suppressed: bool,
) -> anyhow::Result<Option<String>> {
    // Read the caller's identity synchronously BEFORE the spawn (task-local contract): the
    // job row must carry the command line's own user and channel.
    let user_name = crate::agent::tool_user_name();
    let channel = crate::agent::tool_channel();
    hand_over_round(
        delivery,
        place,
        task,
        RoundCaller {
            job_id,
            caller_role,
            user_name: &user_name,
            channel: &channel,
            chain: None,
            extract,
            suppressed,
        },
    )
    .await
}

/// A CHAIN step's worker round: the same handover, carrying the chain's own identity (a step runs
/// outside any agent turn, so there are no task-locals to read) and its deterministic record id.
/// The chain's record is the chain's own id, opened where the chain starts, so this step opens
/// none and reports none.
pub(crate) async fn hand_over_chain_round(
    origin: &Workspace,
    place: Option<&Workspace>,
    message: &str,
    chain: &crate::launch::Chain,
) -> anyhow::Result<()> {
    hand_over_round(
        origin,
        place,
        message,
        RoundCaller {
            job_id: &crate::launch::record_id(&chain.id, chain.step),
            caller_role: Role::Assistant,
            user_name: &chain.user,
            channel: &chain.channel,
            chain: Some(chain),
            // A chain step's schema travels on the step itself, which the hand-off clones on.
            extract: None,
            // Only the chain's final answer is ever suppressed; a step runs and hands on.
            suppressed: false,
        },
    )
    .await
    .map(|_| ())
}

/// The handover both callers share: the durable rows are written FIRST — the hand-off the caller
/// depends on exists before anything runs — and the round then runs as a resume of its own rows.
async fn hand_over_round(
    delivery: &Workspace,
    place: Option<&Workspace>,
    task: &str,
    caller: RoundCaller<'_>,
) -> anyhow::Result<Option<String>> {
    let exec = place.unwrap_or(delivery);
    let args = crate::tools::CoreJobArgs {
        job_id: caller.job_id,
        caller_role: caller.caller_role,
        user_name: caller.user_name,
        channel: caller.channel,
        spawn: Some(crate::tools::SpawnRecord {
            delivery_name: &delivery.name,
            exec_dir: place.map(|ws| ws.path.as_str()),
            custom_launch: None,
            suppressed: caller.suppressed,
        }),
        // No agent session behind the caller: no caller session pin, and the row write is not a
        // caller's retry (nothing is running yet).
        caller_agent_id: None,
        fail_on_checkpoint_error: false,
        chain: caller.chain,
        extract: caller.extract,
    };
    spawn_implement_rows(exec, task, &args).await?;

    // The rows are down, so the handover is durable, and the round has not been spawned yet: the
    // record its id answers is the row itself, written `launched` by the insert above. Only this
    // caller's id is the caller's to hold — a chain step's record is the chain's own id, opened
    // where the chain starts.
    let opened = caller.chain.is_none();

    // Run the round as a RESUME of them, so a restart landing between the two starts the very
    // round this call promised.
    crate::tools::SyncDurableCore::Worker.spawn_resume_round(
        caller.job_id.to_string(),
        delivery.clone(),
        place.map(|ws| ws.path.clone()),
    );
    Ok(opened.then(|| caller.job_id.to_string()))
}

/// Spawn the implement job + single-worker roster (one tx), then run the worker. A resume
/// (`spawn: None`) reuses the stored roster — ids are never regenerated, or the PK would
/// conflict and the new id would not match the stored row.
pub(crate) async fn run_implement_with_job(
    ws: &Workspace,
    task: &str,
    args: crate::tools::CoreJobArgs<'_>,
) -> anyhow::Result<crate::tools::SyncCoreOutcome> {
    let resume = args.spawn.is_none();
    let (worker_agent_id, pre_done) = match &args.spawn {
        None => {
            let rows = crate::jobs::list_agents_for_job(&crate::session::store().conn, args.job_id)
                .await?;
            let row = rows.first().ok_or_else(|| {
                super::internal_fault("worker round resume found no roster row for the stored job")
            })?;
            // Only a completed worker's outcome is reconstructable — a failed or launched
            // one is re-run with its stored task.
            let pre_done = (row.status == crate::outcome::Outcome::Done.as_str())
                .then(|| row.outcome.clone())
                .flatten();
            (row.agent_id.clone(), pre_done)
        }
        Some(_) => (spawn_implement_rows(ws, task, &args).await?, None),
    };

    // A completed worker's stored outcome IS the final response: deliver it without re-running.
    if let Some(outcome) = pre_done {
        return Ok(crate::tools::SyncCoreOutcome::Terminal(Ok(outcome)));
    }

    // Fresh (or resume-without-outcome) run. On resume the worker reuses its persisted
    // session, so an interrupted attempt continues rather than redoing the task. A chain step
    // carries its own group (it runs outside any agent turn); everything else inherits the
    // caller's.
    let work = match &args.chain {
        Some(chain) => crate::work_unit::WorkUnit::Chain {
            id: chain.id.clone(),
            label: chain.task.clone(),
        },
        None => crate::work_unit::WorkUnit::of_parent(
            crate::agent::CURRENT_TOOL_PARENT_KEY
                .try_with(std::clone::Clone::clone)
                .unwrap_or(None),
            crate::agent::CURRENT_TOOL_PARENT_LABEL
                .try_with(std::clone::Clone::clone)
                .unwrap_or(None),
        ),
    };
    let has_session = resume && crate::session::store().has_content(&worker_agent_id).await;
    let (agent, response) = run_agent(
        worker_agent_id.clone(),
        Role::Worker,
        ws,
        work,
        &[if has_session { "" } else { task }],
        args.user_name.to_string(),
        args.channel.to_string(),
        None,
        resume,
        None,
        None,
    )
    .await;

    // CHECKPOINT: persist the worker's terminal outcome so a drain-cut or crash resume can
    // reconstruct it without re-running a completed worker. A round the workspace pause froze was
    // stopped, not failed: nothing was produced, and the round resumes at unpause.
    let frozen = response.is_none() && agent.is_paused_frozen();
    let (status, outcome) = match &response {
        Some(r) => (crate::outcome::Outcome::Done, r.clone()),
        None if frozen => (
            crate::outcome::Outcome::Stopped,
            agent.failure_reason(crate::agent::PAUSED_REASON),
        ),
        None => (
            crate::outcome::Outcome::Failed,
            agent.failure_reason("worker produced no response"),
        ),
    };
    if let Err(e) = crate::jobs::write_agent_outcome(
        &crate::session::store().conn,
        args.job_id,
        &worker_agent_id,
        status,
        Some(&outcome),
    )
    .await
    {
        // Sync calls fail the tool call on a checkpoint DB error so the model
        // retries; async/boot-resume warn-and-continue (the outcome is
        // recomputable on the next resume).
        if args.fail_on_checkpoint_error {
            return Err(e.context("failed to checkpoint worker outcome"));
        }
        tracing::warn!(job = %args.job_id, error = %e, "Failed to checkpoint worker outcome");
    }

    // Drain/shutdown cut the round: leave the job status='launched' for boot
    // resume (the checkpointed outcome is the resume boundary). No routing, no
    // terminalization.
    if crate::shutdown::aborting() {
        return Ok(crate::tools::SyncCoreOutcome::DrainCut);
    }

    Ok(crate::tools::SyncCoreOutcome::Terminal(match response {
        Some(r) => Ok(r),
        // A run the workspace pause froze was stopped, not lost: the typed reason is what lets a
        // chain settle its step as stopped instead of delivering a failure to the caller.
        None if frozen => Err(anyhow::Error::new(crate::launch::WorkspacePaused {
            workspace: ws.name.clone(),
        })),
        None => Err(anyhow!(
            "Sub-agent failed: {}",
            agent.failure_reason("unknown error")
        )),
    }))
}

/// Boot-resume a durable implement round — thin wrapper over
/// [`crate::tools::SyncDurableCore::resume_durable_round`]. `exec_dir` is the
/// recorded target directory the round ran in, when it had one.
pub(crate) async fn resume_implement_round(job_id: &str, ws: &Workspace, exec_dir: Option<&str>) {
    crate::tools::SyncDurableCore::Worker
        .resume_durable_round(job_id, ws, exec_dir)
        .await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::test::{FakeProvider, install_fake_provider};
    use crate::workspace::test_ws;
    use serde_json::json;

    /// The file the scripted worker writes into its execution workspace — a REAL
    /// write through the `edit` tool, so the round's root is observable on disk.
    const WRITTEN_FILE: &str = "worker-written.txt";

    /// Dispatch one place worker round and assert the shared contract: the
    /// worker writes into `place`'s directory, while the durable job and the
    /// delivered envelope stay keyed to the caller's own workspace and the
    /// envelope names the directory really used.
    async fn assert_place_round_write(delivery: &Workspace, place: &Workspace, job_id: &str) {
        assert!(
            place.name.starts_with("dir-"),
            "a plain directory's identity is the synthetic one, got {}",
            place.name
        );
        let envelope = crate::tools::SyncDurableCore::Worker
            .dispatch_durable(
                delivery,
                Some(place),
                "write the file",
                Role::Assistant,
                "admin",
                "gui",
                job_id,
                None,
                None,
            )
            .await
            .expect("the round completes");
        assert_eq!(
            envelope.workspace_name, delivery.name,
            "the delivery key stays the caller's own workspace"
        );
        assert!(
            envelope.content.contains("WORKER DONE"),
            "{}",
            envelope.content
        );
        assert!(
            envelope
                .content
                .contains(&format!("folder=\"{}\"", place.path)),
            "the worker report names the folder it worked in: {}",
            envelope.content
        );
        let written = std::path::Path::new(&place.path).join(WRITTEN_FILE);
        assert_eq!(
            std::fs::read_to_string(&written).unwrap_or_default(),
            "hello from the worker",
            "the worker wrote into the place directory ({})",
            written.display()
        );
        let conn = &crate::session::store().conn;
        let place_sessions = conn
            .query(
                "SELECT agent_id FROM session_metadata WHERE workspace_name = ?1",
                crate::db::params![place.name.clone()],
            )
            .await
            .unwrap();
        assert_eq!(
            place_sessions.len(),
            1,
            "the worker's session belongs to the place directory"
        );
        assert!(
            place_sessions[0]
                .get::<String>(0)
                .unwrap()
                .contains(&place.name),
            "the worker's agent id carries the place's identity"
        );
        let caller_sessions = conn
            .query(
                "SELECT agent_id FROM session_metadata WHERE workspace_name = ?1",
                crate::db::params![delivery.name.clone()],
            )
            .await
            .unwrap();
        assert!(
            caller_sessions.is_empty(),
            "nothing ran in the caller's own workspace"
        );
    }

    /// The async place path end to end, in both shapes: a delivery of its
    /// own plus a separate place directory, and a place that IS the caller's
    /// own directory — still a place, the reply names the directory and the
    /// worker's session is keyed to the directory's own identity, never silently
    /// downgraded to an unplaced call.
    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn place_rounds_run_in_the_place_and_cover_the_callers_own_directory() {
        crate::util::test::init_management_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        // Two rounds' scripts in order: each worker really writes the file
        // through `edit`, then answers (`ok` is text-only).
        let _provider_guard = install_fake_provider(std::sync::Arc::new(
            FakeProvider::new()
                .ok_text_and_tool_calls(
                    "writing the file",
                    &[(
                        "edit",
                        json!({ "path": WRITTEN_FILE, "new_string": "hello from the worker" }),
                    )],
                )
                .ok("WORKER DONE")
                .ok_text_and_tool_calls(
                    "writing the file",
                    &[(
                        "edit",
                        json!({ "path": WRITTEN_FILE, "new_string": "hello from the worker" }),
                    )],
                )
                .ok("WORKER DONE"),
        ));

        // Case 1: a delivery of its own plus a separate place tempdir.
        let delivery = test_ws("/tmp/test_ws_place_delivery");
        let dir = tempfile::tempdir().unwrap();
        let dir = std::fs::canonicalize(dir.path()).unwrap();
        let place = crate::tools::delegation::workspace_at_dir(dir.to_str().unwrap())
            .await
            .unwrap();
        assert_place_round_write(&delivery, &place, "implement_place_job").await;

        // Case 2: the place IS the caller's own directory.
        let dir = tempfile::tempdir().unwrap();
        let dir = std::fs::canonicalize(dir.path()).unwrap();
        let dir_path = dir.to_str().unwrap().to_string();
        let delivery = test_ws(&dir_path);
        let place = crate::tools::delegation::workspace_at_dir(&dir_path)
            .await
            .unwrap();
        assert_ne!(
            place.name, delivery.name,
            "the directory's own identity differs from the caller's name"
        );
        assert_place_round_write(&delivery, &place, "implement_own_dir_job").await;
    }

    /// (h) Mirror the analyze durability lifecycle: with drain active the sync dispatch
    /// surfaces [`CallSuspended`] and leaves the caller-owned job launched; a Done-worker
    /// resume then reconstructs "WORKER_RESPONSE", settles it as the tool result contiguous
    /// after the frame, and terminalizes the job.
    #[tokio::test]
    #[serial_test::serial(drain)] // serializes the process-global drain flag
    async fn sync_implement_draincut_and_completion_resumes_durable_job() {
        use crate::jobs::IMPLEMENT_KIND;
        crate::util::test::init_management_test_stores().await;
        let ws = test_ws("/tmp/test_ws_sync_implement");
        let pin = "sync_implement_pin";
        let conn = &crate::session::store().conn;
        crate::util::test::seed_session_row(conn, pin, "user", "implement this").await;

        let _drain = crate::util::test::DrainGuard::begin();
        let res = crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some(pin.to_string()), async {
                crate::tools::SyncDurableCore::Worker
                    .run_sync_dispatch(&ws, "implement task", crate::Role::Engineer)
                    .await
            })
            .await;
        crate::shutdown::drain_clear();
        let err = res.expect_err("drain must cut the sync implement dispatch");
        assert!(
            err.downcast_ref::<crate::tools::CallSuspended>().is_some(),
            "CallSuspended carrier expected: {err:#}"
        );

        let jobs = conn
            .query(
                &format!(
                    "SELECT id, status, caller_agent_id FROM jobs WHERE caller_agent_id = ?1 AND \
                     kind = '{IMPLEMENT_KIND}'"
                ),
                crate::db::params![pin],
            )
            .await
            .unwrap();
        assert_eq!(jobs.len(), 1, "one launched implement job");
        assert_eq!(jobs[0].get::<String>(1).unwrap(), "launched");
        assert_eq!(
            jobs[0].get::<String>(2).unwrap(),
            pin,
            "job is caller-owned by the session pin"
        );
        let job_id = jobs[0].get::<String>(0).unwrap();

        // The worker checkpointed Done just before the drain cut: the drain observed the round
        // mid-flight, the durable outcome is intact.
        let roster = crate::jobs::list_agents_for_job(conn, &job_id)
            .await
            .unwrap();
        let worker_id = roster[0].agent_id.clone();
        crate::jobs::write_agent_outcome(
            conn,
            &job_id,
            &worker_id,
            crate::outcome::Outcome::Done,
            Some("WORKER_RESPONSE"),
        )
        .await
        .unwrap();

        let frame = crate::providers::reasoning::assistant_replay_payload(
            Some(""),
            &[crate::ToolCall {
                id: "call_implement_h".to_string(),
                name: "send".to_string(),
                arguments: json!({"message": "implement task"}),
            }],
            None,
        )
        .to_string();
        crate::util::test::seed_session_row(conn, pin, "assistant", &frame).await;

        let mut session = crate::session::Session::default();
        session.init(pin).await.unwrap();
        let pending = session
            .pending_tool_frame()
            .expect("dangling implement call")
            .calls;
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].id, "call_implement_h");

        let outcome = crate::tools::SyncDurableCore::Worker
            .resume_sync_core(&ws, &job_id, true)
            .await
            .unwrap();
        let crate::jobs::SyncResumeOutcome::Terminal(_, _, result) = outcome else {
            panic!("expected a terminal resume outcome");
        };
        let text = result.expect("resumed implement result");
        assert_eq!(text, "WORKER_RESPONSE");
        crate::jobs::terminalize_job(conn, &job_id).await.unwrap();
        session
            .settle_tool_results(pin, &[("call_implement_h".to_string(), text.clone())], &[])
            .await
            .unwrap();

        let jobs = conn
            .query(
                "SELECT id FROM jobs WHERE id = ?1",
                crate::db::params![job_id],
            )
            .await
            .unwrap();
        assert!(jobs.is_empty(), "resumed job must be terminalized");
        let rows = conn
            .query(
                "SELECT id, role, content FROM sessions WHERE agent_id = ?1 ORDER BY id",
                crate::db::params![pin],
            )
            .await
            .unwrap();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[1].get::<String>(1).unwrap(), "assistant");
        assert_eq!(rows[2].get::<String>(1).unwrap(), "tool");
        let payload: crate::ToolResultPayload =
            serde_json::from_str(&rows[2].get::<String>(2).unwrap()).unwrap();
        assert_eq!(payload.tool_call_id, "call_implement_h");
        assert_eq!(payload.content, "WORKER_RESPONSE");
    }

    /// The durable round's own entry point delivers the schema's JSON document as its answer, and
    /// a round that asked for nothing delivers its own text with no transformation call.
    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_durable_round_delivers_the_schema_it_asked_for() {
        crate::util::test::init_management_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let _provider_guard = install_fake_provider(std::sync::Arc::new(
            FakeProvider::new().ok("WORKER DONE").ok(r#"{"ok":true}"#),
        ));
        let ws = test_ws("/tmp/test_ws_worker_extract");
        let schema = crate::extract::Extract::from_text(
            r#"{"type":"object","properties":{"ok":{"type":"boolean"}}}"#,
        )
        .expect("the schema is accepted");
        let envelope = crate::tools::SyncDurableCore::Worker
            .dispatch_durable(
                &ws,
                None,
                "do the work",
                Role::Assistant,
                "admin",
                "gui",
                "worker_extract_job",
                None,
                Some(&schema),
            )
            .await
            .expect("the round completes");
        assert!(
            envelope.content.contains(r#"{"ok":true}"#),
            "the JSON document replaces the round's answer: {}",
            envelope.content
        );
        assert!(
            !envelope.content.contains("WORKER DONE"),
            "the prose is gone: {}",
            envelope.content
        );
    }

    /// A stop landing while the transformation runs stops the delivery too: the last look before
    /// the route sees it, so nothing reaches the caller — while a round nobody stopped delivers its
    /// JSON, which is what makes the assertion mean something.
    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_stop_during_the_transformation_delivers_nothing() {
        crate::util::test::init_management_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let gate = std::sync::Arc::new(tokio::sync::Notify::new());
        let fake = std::sync::Arc::new(
            FakeProvider::new()
                .ok("WORKER DONE")
                .ok(r#"{"ok":true}"#)
                .hold_call(2, gate.clone())
                .ok("WORKER DONE")
                .ok(r#"{"ok":true}"#),
        );
        let _provider_guard = install_fake_provider(fake.clone());
        let ws = test_ws("/tmp/test_ws_worker_extract_stop");
        let schema = || {
            crate::extract::Extract::from_text(
                r#"{"type":"object","properties":{"ok":{"type":"boolean"}}}"#,
            )
            .expect("the schema is accepted")
        };
        let stopped = "worker_extract_stopped";
        let _cancel_guard = crate::stop::register(stopped);
        // The id `envelope_target` computes for this envelope: the owner's Assistant in the
        // round's workspace.
        let caller = crate::jobs::target_agent_id(
            None,
            crate::users::ADMIN_USER_NAME,
            Role::Assistant.as_str(),
            &ws.name,
        );
        let mut rx = crate::agent::message_router::register_agent(&caller);

        crate::agent::CURRENT_TOOL_USER_NAME
            .scope(crate::users::ADMIN_USER_NAME.to_string(), async {
                crate::agent::CURRENT_TOOL_CHANNEL
                    .scope("gui".to_string(), async {
                        crate::tools::SyncDurableCore::Worker.spawn_dispatch(
                            &ws,
                            None,
                            "do the work",
                            Role::Assistant,
                            stopped.to_string(),
                            Some(schema()),
                        );
                        // The transformation is in flight: stop the round, then let it finish.
                        wait_for_calls(&fake, 2).await;
                        crate::stop::fire(stopped);
                        gate.notify_one();
                        assert!(
                            tokio::time::timeout(std::time::Duration::from_secs(2), rx.recv())
                                .await
                                .is_err(),
                            "a stopped round delivers nothing"
                        );

                        // The control: the same dispatch, nobody stopping it, delivers its JSON.
                        crate::tools::SyncDurableCore::Worker.spawn_dispatch(
                            &ws,
                            None,
                            "do the work",
                            Role::Assistant,
                            "worker_extract_delivered".to_string(),
                            Some(schema()),
                        );
                        let delivered =
                            tokio::time::timeout(std::time::Duration::from_secs(5), rx.recv())
                                .await
                                .expect("the round's answer is delivered")
                                .expect("the envelope");
                        assert!(
                            delivered.content.contains(r#"{"ok":true}"#),
                            "{}",
                            delivered.content
                        );
                    })
                    .await;
            })
            .await;
        crate::agent::message_router::unregister_agent(&caller);
    }

    /// Wait until the fake provider has received `calls` requests.
    async fn wait_for_calls(fake: &FakeProvider, calls: usize) {
        for _ in 0..500 {
            if fake.request_fingerprints.lock().unwrap().len() >= calls {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        panic!("the fake provider never received {calls} calls");
    }

    /// A boot-resumed round terminalizes its own row — the row is the round's work, not a receipt —
    /// and delivers its report to the caller. Nothing is left `launched`, so the next boot does not
    /// run the round a second time.
    #[tokio::test]
    #[serial_test::serial(drain, handover_records)]
    async fn a_resumed_round_terminalizes_its_row_and_reports_to_its_caller() {
        crate::util::test::init_management_test_stores().await;
        let ws = test_ws("/tmp/test_ws_resume_record");
        let conn = &crate::session::store().conn;
        let job_id = "implement_resume_record";
        let worker = format!("{job_id}_worker");
        crate::jobs::spawn_job(
            conn,
            job_id,
            "do the work",
            &ws.name,
            "caller-user",
            "cli",
            Role::Assistant,
            &[crate::jobs::NewAgent {
                agent_id: worker.clone(),
                kind: crate::jobs::AgentKind::Worker,
                idx: Some(0),
                task: "do the work".to_string(),
            }],
            &crate::jobs::SpawnChild::Implement,
            crate::jobs::Dispatch::default(),
        )
        .await
        .expect("the round's own row");
        crate::jobs::write_agent_outcome(
            conn,
            job_id,
            &worker,
            crate::outcome::Outcome::Done,
            Some("the work is done"),
        )
        .await
        .expect("the worker's stored outcome");
        // The handover opened the record before its round left; the restart kept it launched.
        // The answer the completed round produced is the conversation's last assistant message —
        // the record reads it from there rather than keeping a second copy.
        crate::util::test::seed_session_row(
            &crate::session::store().conn,
            &worker,
            "assistant",
            "the work is done",
        )
        .await;
        // The report's own consumer, so the delivered envelope does not start a turn.
        let target =
            crate::jobs::target_agent_id(None, "caller-user", Role::Assistant.as_str(), &ws.name);
        let mut report = crate::agent::message_router::register_agent(&target);

        resume_implement_round(job_id, &ws, None).await;
        crate::agent::message_router::unregister_agent(&target);

        let (status, _, _) = crate::util::test::record_row(job_id)
            .await
            .expect("the round's row stays as the record of its handover");
        assert_eq!(
            status,
            crate::outcome::Outcome::Done.as_str(),
            "a settled record is not resumed as a second run"
        );
        assert!(
            report
                .try_recv()
                .is_ok_and(|job| job.content.contains("<worker-report")),
            "the round's report still reaches its caller"
        );
    }
}
