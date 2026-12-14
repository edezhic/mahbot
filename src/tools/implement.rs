//! The durable single-worker round body (`run_implement_with_job`): the worker sub-agent a `send`
//! `worker` call dispatches, with full shell/read/edit/search access. The tool half lives in
//! [`crate::tools::send`]; the jobs-row kind stays `implement`.

use crate::agent::run_agent;
use crate::{Role, Workspace};
use anyhow::anyhow;

/// Write a fresh round's durable rows — jobs row and roster, in ONE tx — and return the worker's
/// agent id. Shared with the command line's handover, which needs them down BEFORE it answers.
pub(crate) async fn spawn_implement_rows(
    exec: &Workspace,
    task: &str,
    args: &crate::tools::CoreJobArgs<'_>,
) -> anyhow::Result<String> {
    // A fault, not a caller-facing refusal: rows are written for a FRESH dispatch only.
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
            // So a restart resumes into the same directory.
            exec_dir: record.exec_dir,
            custom: record.custom_launch,
            chain: args.chain,
            extract: args.extract,
            // Durable, so the resume delivers nothing either.
            suppressed: record.suppressed,
            ..Default::default()
        },
    )
    .await?;
    Ok(worker_agent_id)
}

struct RoundCaller<'a> {
    job_id: &'a str,
    caller_role: Role,
    user_name: &'a str,
    channel: &'a str,
    chain: Option<&'a crate::launch::Chain>,
    extract: Option<&'a crate::extract::Extract>,
    /// The caller asked for no delivery — durable on the row, so a resume delivers nothing either.
    suppressed: bool,
}

/// The COMMAND LINE's handover of a worker round.
///
/// The command line is gone the moment `spawn_dispatch` returns, so the durable rows are written
/// FIRST (awaited) and the round then runs as a RESUME of its own rows — exactly the round a crash
/// between the two would have started at the next boot, so a restart neither loses the handover nor
/// repeats it. `Err` means nothing was dispatched; `Ok` is the id its acknowledgement names.
pub(crate) async fn hand_over_worker_round(
    delivery: &Workspace,
    place: Option<&Workspace>,
    task: &str,
    caller_role: Role,
    job_id: &str,
    extract: Option<&crate::extract::Extract>,
    suppressed: bool,
) -> anyhow::Result<Option<String>> {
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

/// A step runs outside any agent turn, so there are no task-locals; its record id is deterministic,
/// and the chain's own record was opened where the chain started.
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
            // A chain step's schema travels on the step itself.
            extract: None,
            // Only the chain's final answer is ever suppressed; a step runs and hands on.
            suppressed: false,
        },
    )
    .await
    .map(|_| ())
}

/// The rows are written FIRST — the hand-off exists before anything runs.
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
        // No agent session behind the caller: no session pin, and the write is not a caller's
        // retry.
        caller_agent_id: None,
        fail_on_checkpoint_error: false,
        chain: caller.chain,
        extract: caller.extract,
    };
    spawn_implement_rows(exec, task, &args).await?;

    // The rows are down and the round not yet spawned: its record is the row itself, written
    // `launched` above. Only a caller's own id is its to hold — a chain step's record belongs to
    // the chain.
    let opened = caller.chain.is_none();

    // Run as a RESUME, so a restart landing between the two starts the very round this call
    // promised.
    crate::tools::SyncDurableCore::Worker.spawn_resume_round(
        caller.job_id.to_string(),
        delivery.clone(),
        place.map(|ws| ws.path.clone()),
    );
    Ok(opened.then(|| caller.job_id.to_string()))
}

/// A resume (`spawn: None`) reuses the stored roster — ids are never regenerated, or the PK would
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
            // Only a completed worker's outcome is reconstructable.
            let pre_done = (row.status == crate::outcome::Outcome::Done.as_str())
                .then(|| row.outcome.clone())
                .flatten();
            (row.agent_id.clone(), pre_done)
        }
        Some(_) => (spawn_implement_rows(ws, task, &args).await?, None),
    };

    // A completed worker's stored outcome IS the final response.
    if let Some(outcome) = pre_done {
        return Ok(crate::tools::SyncCoreOutcome::Terminal(Ok(outcome)));
    }

    // On resume the worker reuses its persisted session, so an interrupted attempt continues. A
    // chain step carries its own group; everything else inherits the caller's.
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

    // CHECKPOINT: the terminal outcome, so a drain-cut or crash resume reconstructs it without
    // re-running. A paused-frozen round was stopped, not failed.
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
        // Sync calls fail the tool call so the model retries; async/boot-resume warn and continue.
        if args.fail_on_checkpoint_error {
            return Err(e.context("failed to checkpoint worker outcome"));
        }
        tracing::warn!(job = %args.job_id, error = %e, "Failed to checkpoint worker outcome");
    }

    // Leave the job status='launched' for boot resume (the checkpointed outcome is the resume
    // boundary); no routing, no terminalization.
    if crate::shutdown::aborting() {
        return Ok(crate::tools::SyncCoreOutcome::DrainCut);
    }

    Ok(crate::tools::SyncCoreOutcome::Terminal(match response {
        Some(r) => Ok(r),
        // A paused-frozen run was stopped, not lost: the typed reason lets a chain settle its step
        // as stopped instead of delivering a failure.
        None if frozen => Err(anyhow::Error::new(crate::launch::WorkspacePaused {
            workspace: ws.name.clone(),
        })),
        None => Err(anyhow!(
            "Sub-agent failed: {}",
            agent.failure_reason("unknown error")
        )),
    }))
}

/// A thin wrapper over [`crate::tools::SyncDurableCore::resume_durable_round`].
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

    async fn wait_for_calls(fake: &FakeProvider, calls: usize) {
        for _ in 0..500 {
            if fake.request_fingerprints.lock().unwrap().len() >= calls {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        panic!("the fake provider never received {calls} calls");
    }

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
        // The handover opened the record; the answer is the conversation's last assistant message,
        // read from there rather than kept in a second copy.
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
