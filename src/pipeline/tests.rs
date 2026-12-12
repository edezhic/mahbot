//! Core pipeline flow tests — the job-per-phase single-puller orchestration, claims, bounce/reset
//! failure semantics, and the phase machine.
//!
//! The deterministic store + orchestrator tests exercise claim/bounce/reset and phase
//! classification without agent rounds. The end-to-end behavioral-oracle tests drive the real phase
//! bodies (analysis / development / verification / sanitation) and the puller through a scripted
//! [`FakeProvider`](crate::util::test::FakeProvider), so they are isolated from the live model.
//! Global-DB tests are serialized behind [`STORE_LOCK`](crate::util::test::STORE_LOCK) because
//! every global store shares one test root; isolated-store tests run freely.

use crate::pipeline::board::{BoardStore, Ticket, TicketPhase};
use crate::util::test::{
    STORE_LOCK, create_test_workspace, expect_ticket, expect_ticket_phase,
    init_management_test_stores, make_ticket,
};
use crate::workspace_profile::{Profile, Slot, Staffed};
use crate::{Workspace, WorkspaceStatus};

fn ws_named(name: &str) -> Workspace {
    crate::workspace::test_ws_named("/tmp/ws", name)
}

/// The tick's reading of a folder another editor holds, for a profile.
async fn held_folder(profile: &Profile) -> super::FolderHold {
    super::FolderHold::resolve(profile, true).await
}

/// The tick's reading of a free folder: nothing waits, but the staffing is still resolved, so a
/// stage whose role cannot be read is known to run nothing.
async fn free_folder(profile: &Profile) -> super::FolderHold {
    super::FolderHold::resolve(profile, false).await
}

#[tokio::test]
async fn claim_queued_blocks_on_pipeline_occupancy() {
    let (store, _dir) = crate::open_test_store!(BoardStore, "board");
    let ws = ws_named("ws-a");

    let first = make_ticket(&store, &ws, "Queued one", TicketPhase::Queued).await;
    let claimed = store
        .claim_queued_for_development(&ws.name, crate::db::now())
        .await
        .unwrap()
        .expect("Queued ticket must claim without a pipeline-occupied sibling");
    assert_eq!(claimed.id, first);

    make_ticket(&store, &ws, "Queued two", TicketPhase::Queued).await;
    assert!(
        store
            .claim_queued_for_development(&ws.name, crate::db::now())
            .await
            .unwrap()
            .is_none(),
        "Queued claim must be blocked while a pipeline-occupied sibling exists",
    );
}

/// Queued → InDevelopment is parked while a sibling ticket is failed and awaiting Manager triage.
/// The park is part of the claim predicate itself, so the read-only probe agrees, and it lifts by
/// itself once the failed ticket is cancelled (leaves `Failed`).
#[tokio::test]
async fn claim_queued_blocked_by_failed_sibling_until_cancelled() {
    let (store, _dir) = crate::open_test_store!(BoardStore, "board");
    let ws = ws_named("ws-a");

    let failed = make_ticket(&store, &ws, "Failed", TicketPhase::Failed).await;
    let queued = make_ticket(&store, &ws, "Queued", TicketPhase::Queued).await;

    let (probe, claimed) = probe_then_claim_queued(&store, &ws).await;
    assert!(!probe, "a failed sibling must fail the eligibility probe");
    assert!(claimed.is_none(), "a failed sibling must block the start");
    assert_eq!(
        expect_ticket_phase(&store, &queued).await,
        TicketPhase::Queued,
        "the blocked ticket must stay Queued",
    );

    store
        .transition_to(
            &failed,
            Some(TicketPhase::Failed),
            TicketPhase::Cancelled,
            "test",
        )
        .await
        .unwrap();
    let (probe, claimed) = probe_then_claim_queued(&store, &ws).await;
    assert!(
        probe,
        "cancelling the failed sibling must unblock the probe"
    );
    assert_eq!(
        claimed
            .expect("cancelling the failed sibling must unblock the start")
            .id,
        queued,
    );
}

/// A finished ticket's phase is immutable on every writer: the manual/GUI transition, the
/// pipeline's transactional finalization and supersede all refuse it with the finished-ticket
/// reason, `done → done` is not a transition, and archiving (of a non-archived or already-archived
/// ticket) still works.
#[tokio::test]
async fn done_ticket_phase_is_immutable() {
    let (store, _dir) = crate::open_test_store!(BoardStore, "board");
    let ws = ws_named("ws-a");
    let id = make_ticket(&store, &ws, "Finished", TicketPhase::Done).await;

    for target in [
        TicketPhase::Backlog,
        TicketPhase::Analysis,
        TicketPhase::Planning,
        TicketPhase::Queued,
        TicketPhase::InDevelopment,
        TicketPhase::Verification,
        TicketPhase::InSanitation,
        TicketPhase::Cancelled,
        TicketPhase::Failed,
    ] {
        let err = store
            .transition_to(&id, None, target, "manager")
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("finished (phase 'done')"),
            "the refusal must name the reason for {target}: {err}",
        );
        assert_eq!(expect_ticket_phase(&store, &id).await, TicketPhase::Done);
    }

    // A stale CAS guard does not hide the finished reason.
    let err = store
        .transition_to(&id, Some(TicketPhase::Backlog), TicketPhase::Queued, "user")
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("finished (phase 'done')"), "{err}");

    // The pipeline's transactional finalizer refuses identically (it would otherwise report a
    // benign external move).
    let err = crate::db::with_tx_outcome(&store.conn, &id, "transition", async |tx| {
        BoardStore::transition_to_tx(
            tx,
            &id,
            Some(TicketPhase::Verification),
            TicketPhase::InSanitation,
            "pipeline",
        )
        .await
    })
    .await
    .unwrap_err();
    assert!(
        format!("{err:#}").contains("finished (phase 'done')"),
        "{err:#}"
    );

    // Re-writing `done` is not a transition and stays allowed.
    store
        .transition_to(&id, Some(TicketPhase::Done), TicketPhase::Done, "user")
        .await
        .unwrap();

    let err = store
        .supersede_and_create(
            &id,
            &crate::pipeline::board::TicketParams {
                title: "Replacement".to_string(),
                description: "replacement".to_string(),
                workspace_name: ws.name.clone(),
                phase: TicketPhase::Queued,
                prerequisites: Vec::new(),
                reporter: "manager".to_string(),
                priority: 1,
                label: crate::pipeline::board::TicketLabel::Feat,
            },
            "manager",
        )
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("finished (phase 'done')"), "{err}");
    assert_eq!(expect_ticket_phase(&store, &id).await, TicketPhase::Done);

    store.set_archived(&id).await.unwrap();
    let err = store
        .transition_to(&id, None, TicketPhase::Backlog, "user")
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("finished (phase 'done')"), "{err}");
    assert_eq!(expect_ticket_phase(&store, &id).await, TicketPhase::Done);
}

/// A phase job is unique per (kind, ticket_id); creating a duplicate is a no-op error, and
/// completing the job removes it. Runs on the consolidated test DB because `jobs.ticket_id`
/// references the `tickets` table.
#[tokio::test]
async fn phase_job_is_unique_and_terminalizes() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let ws = create_test_workspace("/tmp/jobs_ws", "jobs_ws").await;
    let ticket_id = make_ticket(store, &ws, "Jobs", TicketPhase::InDevelopment).await;
    let conn = &crate::session::store().conn;
    let phase = TicketPhase::InDevelopment;
    let job_id = crate::generate_id();

    crate::jobs::spawn_job(
        conn,
        &job_id,
        "task",
        &ws.name,
        "",
        "",
        crate::Role::Engineer,
        &[],
        &crate::jobs::SpawnChild::Phase {
            phase,
            ticket_id: ticket_id.clone(),
        },
        crate::jobs::Dispatch::default(),
    )
    .await
    .unwrap();

    // The (kind, ticket_id) index makes a second job for the same phase a no-op.
    crate::jobs::spawn_job(
        conn,
        &crate::generate_id(),
        "task",
        &ws.name,
        "",
        "",
        crate::Role::Engineer,
        &[],
        &crate::jobs::SpawnChild::Phase {
            phase,
            ticket_id: ticket_id.clone(),
        },
        crate::jobs::Dispatch::default(),
    )
    .await
    .expect_err("duplicate phase job must be rejected by the unique index");

    let row = crate::jobs::find_phase_job(conn, &ticket_id, phase)
        .await
        .unwrap()
        .expect("phase job must be found");
    assert_eq!(row.id, job_id);

    crate::jobs::terminalize_job(conn, &job_id).await.unwrap();
    assert!(
        crate::jobs::find_phase_job(conn, &ticket_id, phase)
            .await
            .unwrap()
            .is_none(),
        "completed phase job must be removed",
    );
}

#[tokio::test]
async fn bounce_breaker_trips_to_failed() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let ws = create_test_workspace("/tmp/trip_ws", "trip_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    let id = make_ticket(store, &ws, "Trip", TicketPhase::Verification).await;
    let job_id = crate::generate_id();
    crate::jobs::spawn_job(
        &crate::session::store().conn,
        &job_id,
        "verification",
        &ws.name,
        "",
        "",
        crate::Role::Reviewer,
        &[],
        &crate::jobs::SpawnChild::Phase {
            phase: TicketPhase::Verification,
            ticket_id: id.clone(),
        },
        crate::jobs::Dispatch::default(),
    )
    .await
    .unwrap();
    let budget: i64 = 10;
    store
        .conn
        .execute(
            "UPDATE tickets SET bounce_count = ?1 WHERE id = ?2",
            crate::db::params![budget, id.clone()],
        )
        .await
        .unwrap();

    super::bounce_to_development(
        &expect_ticket(store, &id).await,
        TicketPhase::Verification,
        "Verification",
        super::Author {
            role: "Verification",
            name: None,
        },
        "verification",
        "failed",
        &job_id,
    )
    .await;

    let ticket = expect_ticket(store, &id).await;
    assert_eq!(ticket.phase, TicketPhase::Failed);
    assert_eq!(ticket.bounce_count, budget); // terminal: no further increment
    let actor: String = store
        .conn
        .query_row(
            "SELECT last_transition_actor FROM tickets WHERE id = ?1",
            crate::db::params![id.clone()],
            |row| row.get(0),
        )
        .await
        .unwrap();
    assert_eq!(
        actor, "verification",
        "the bounce records the merged stage's actor"
    );
}

/// `reset_phase_attempt` destroys the current attempt: it cancels orphaned agents, pauses the
/// workspace for an implementation phase, and deletes the phase job so the puller creates a fresh
/// one — with no ticket comment.
///
/// Serialized on `drain`: the auto-pause goes through `pause_workspace_on_failure`, which
/// short-circuits while the process-global drain flag is set — a test that drives a drain (see
/// `session::dead_session`) must not overlap with this assertion.
#[serial_test::serial(drain)]
#[tokio::test]
async fn reset_phase_attempt_destroys_attempt_and_pauses() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let ws = create_test_workspace("/tmp/reset_ws", "reset_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    let id = make_ticket(store, &ws, "Reset", TicketPhase::InDevelopment).await;
    let job_id = crate::generate_id();
    crate::jobs::spawn_job(
        &crate::session::store().conn,
        &job_id,
        "dev",
        &ws.name,
        "",
        "",
        crate::Role::Engineer,
        &[],
        &crate::jobs::SpawnChild::Phase {
            phase: TicketPhase::InDevelopment,
            ticket_id: id.clone(),
        },
        crate::jobs::Dispatch::default(),
    )
    .await
    .unwrap();

    super::reset_phase_attempt(
        &expect_ticket(store, &id).await,
        TicketPhase::InDevelopment,
        &job_id,
        None,
    )
    .await;

    assert!(
        crate::jobs::find_phase_job(
            &crate::session::store().conn,
            &id,
            TicketPhase::InDevelopment
        )
        .await
        .unwrap()
        .is_none(),
        "reset must delete the phase job",
    );
    let ws_row = crate::workspace::store()
        .get_by_name(&ws.name)
        .await
        .unwrap()
        .unwrap();
    assert!(
        ws_row.paused,
        "implementation-phase reset must auto-pause the workspace",
    );
    let comments = store.get_comments(&id).await.unwrap();
    assert!(
        comments.is_empty(),
        "a technical reset must leave no ticket comment",
    );
}

/// Analysis is not an implementation phase: a hard-failure reset there must NOT pause the
/// workspace, while still deleting the phase job.
#[tokio::test]
async fn reset_phase_attempt_analysis_does_not_pause() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let ws = create_test_workspace("/tmp/analysis_ws", "analysis_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    let id = make_ticket(store, &ws, "Analysis", TicketPhase::Analysis).await;
    let job_id = crate::generate_id();
    crate::jobs::spawn_job(
        &crate::session::store().conn,
        &job_id,
        "analysis",
        &ws.name,
        "",
        "",
        crate::Role::Analyst,
        &[],
        &crate::jobs::SpawnChild::Phase {
            phase: TicketPhase::Analysis,
            ticket_id: id.clone(),
        },
        crate::jobs::Dispatch::default(),
    )
    .await
    .unwrap();

    super::reset_phase_attempt(
        &expect_ticket(store, &id).await,
        TicketPhase::Analysis,
        &job_id,
        None,
    )
    .await;

    assert!(
        crate::jobs::find_phase_job(&crate::session::store().conn, &id, TicketPhase::Analysis)
            .await
            .unwrap()
            .is_none(),
    );
    let ws_row = crate::workspace::store()
        .get_by_name(&ws.name)
        .await
        .unwrap()
        .unwrap();
    assert!(
        !ws_row.paused,
        "analysis reset must NOT pause the workspace",
    );
}

/// A parallel round member that died on its very first request never became a resumable session:
/// its empty per-attempt session is discarded. A slot whose session already holds an assistant row
/// keeps it — the discard is only for a session that never got past its first request.
#[serial_test::serial(provider, drain)]
#[tokio::test]
async fn first_request_failure_discards_only_empty_round_sessions() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let ws = create_test_workspace("/tmp/first_request_ws", "first_request_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    let id = make_ticket(store, &ws, "FirstRequest", TicketPhase::Analysis).await;
    let job_id = crate::generate_id();
    spawn_phase_job(
        &job_id,
        &ws,
        &id,
        TicketPhase::Analysis,
        crate::Role::Analyst,
        "analysis",
    )
    .await;

    let fresh_id = format!("ticket_{id}_0_nano_analyst");
    let resumed_id = format!("ticket_{id}_1_nano_analyst");
    let slots = vec![
        super::AgentSlot {
            idx: 0,
            agent_id: fresh_id.clone(),
            task: "analyse the ticket".to_string(),
            status: crate::outcome::Outcome::Running,
            outcome: None,
        },
        super::AgentSlot {
            idx: 1,
            agent_id: resumed_id.clone(),
            task: "analyse the ticket".to_string(),
            status: crate::outcome::Outcome::Running,
            outcome: None,
        },
    ];
    super::insert_round_slots(
        &job_id,
        &[(crate::jobs::AgentKind::Analyst, None, &slots[..])],
    )
    .await
    .unwrap();

    let conn = &crate::session::store().conn;
    crate::util::test::seed_session_row(conn, &resumed_id, "assistant", "earlier work").await;

    let mut fake = crate::util::test::FakeProvider::new();
    for _ in 0..6 {
        fake = fake.err(
            crate::retry::FailureClass::InvalidRequest,
            "provider balance exhausted",
        );
    }
    let _seam = crate::util::test::install_retry_seam(fake);

    let (results, paused) = super::run_parallel_agents(
        &std::sync::Arc::new(expect_ticket(store, &id).await),
        &ws,
        &Staffed::builtin(Slot::Tester),
        "extract the verdict",
        super::ExtractionMode::ScorelessVerdict,
        &job_id,
        &slots,
        TicketPhase::Analysis,
        true,
    )
    .await;

    assert!(
        results
            .iter()
            .all(|outcome| outcome.verdict.is_technical_failure()),
        "both members must report a technical failure",
    );
    assert!(
        results
            .iter()
            .all(|outcome| outcome.class.is_some() && !outcome.cut_short),
        "a provider failure carries its class and is not a cut-short round",
    );
    assert!(!paused, "a provider failure is not a cooperative pause");

    for table in ["sessions", "session_metadata"] {
        let row = conn
            .query_optional(
                &format!("SELECT 1 FROM {table} WHERE agent_id = ?1 LIMIT 1"),
                crate::db::params![fresh_id.clone()],
                |_| Ok::<_, std::convert::Infallible>(()),
            )
            .await
            .unwrap();
        assert!(
            row.is_none(),
            "a first-request failure must drop the slot's {table} row",
        );
    }
    let kept = conn
        .query_optional(
            "SELECT 1 FROM sessions WHERE agent_id = ?1 LIMIT 1",
            crate::db::params![resumed_id.clone()],
            |_| Ok::<_, std::convert::Infallible>(()),
        )
        .await
        .unwrap();
    assert!(
        kept.is_some(),
        "a session that already held an assistant row must be kept",
    );
}

/// The workspace-stop notices recorded for a workspace: `(stage, cause, stopped_workspace)`, in
/// the order they were recorded. The death sites only record; the delivery loop renders and
/// routes, so a phase body driven directly here never reaches a Manager.
/// The stage, the recorded death and whether it stopped the workspace, per notice.
async fn recorded_notices(ws_name: &str) -> Vec<(String, crate::pipeline::notice::Cause, bool)> {
    crate::session::store()
        .conn
        .query(
            "SELECT stage, cause, stopped_workspace FROM pause_notices \
             WHERE workspace_name = ?1 ORDER BY created_at",
            crate::db::params![ws_name.to_string()],
        )
        .await
        .expect("read the recorded workspace-stop notices")
        .into_iter()
        .map(|row| {
            let cause = row.get::<String>(1).expect("cause");
            (
                row.get::<String>(0).expect("stage"),
                serde_json::from_str(&cause).expect("a recorded cause this build can read"),
                row.get::<i64>(2).expect("stopped_workspace") != 0,
            )
        })
        .collect()
}

/// Create a phase job row without spawning a body — the test drives the phase body directly so the
/// provider script is consumed deterministically.
async fn spawn_phase_job(
    job_id: &str,
    ws: &Workspace,
    ticket_id: &str,
    phase: TicketPhase,
    role: crate::Role,
    task: &str,
) {
    crate::jobs::spawn_job(
        &crate::session::store().conn,
        job_id,
        task,
        &ws.name,
        "",
        "",
        role,
        &[],
        &crate::jobs::SpawnChild::Phase {
            phase,
            ticket_id: ticket_id.to_string(),
        },
        crate::jobs::Dispatch::default(),
    )
    .await
    .unwrap();
}

async fn expect_phase_job(
    store: &BoardStore,
    id: &str,
    phase: TicketPhase,
) -> Option<crate::jobs::TicketJobRow> {
    crate::jobs::find_phase_job(&store.conn, id, phase)
        .await
        .unwrap()
}

/// A provider script for a round with `count` participants: every response is the same clean
/// verdict, so it does not matter which of the round's concurrent participants pops which one — a
/// turn reads it as the assistant's message and the extraction that follows reads it as the
/// verdict.
fn fake_clean_participants(count: usize) -> crate::util::test::FakeProvider {
    let mut fake = crate::util::test::FakeProvider::new();
    for _ in 0..count {
        fake = fake
            .ok(r#"{"score":10,"issues":[]}"#)
            .ok(r#"{"score":10,"issues":[]}"#);
    }
    fake
}

/// Poll (tightly) until an agent for `ticket_id` is registered in the global registry, or panic
/// after `timeout`.
async fn wait_for_agent_registered(ticket_id: &str, timeout: std::time::Duration) {
    tokio::time::timeout(timeout, async {
        loop {
            if crate::agent::registry::AGENT_REGISTRY
                .list()
                .iter()
                .any(|h| h.ticket_id.as_deref() == Some(ticket_id))
            {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("agent must register within the timeout");
}

async fn assert_workspace_paused(ws: &Workspace, expected: bool) {
    let ws_row = crate::workspace::store()
        .get_by_name(&ws.name)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        ws_row.paused, expected,
        "workspace {} paused={} expected {expected}",
        ws.name, ws_row.paused,
    );
}

/// Probe then claim Queued→InDevelopment, asserting the probe decision equals the claim outcome
/// (the differential invariant).
async fn probe_then_claim_queued(store: &BoardStore, ws: &Workspace) -> (bool, Option<Ticket>) {
    let probe = store.queued_claim_candidate_exists(&ws.name).await.unwrap();
    let claimed = store
        .claim_queued_for_development(&ws.name, crate::db::now())
        .await
        .unwrap();
    assert_eq!(
        probe,
        claimed.is_some(),
        "probe must agree with claim outcome",
    );
    (probe, claimed)
}

/// Slot-resume: an interrupted analysis round whose roster already carries a Done slot must
/// reconstruct that slot from its stored outcome and re-run ONLY the not-Done slot with its stored
/// task. A fresh rebuild (the pre-fix behavior) would re-run every slot with a new suffix and grow
/// the roster with duplicate-idx rows; here the Done slot is provably NOT re-run (its stored
/// verdict is reconstructed without an LLM call).
#[serial_test::serial(provider, drain)]
#[tokio::test]
async fn analysis_resume_reconstructs_done_slots_and_reruns_not_done() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let ws = create_test_workspace("/tmp/resume_analysis_ws", "resume_analysis_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    let id = make_ticket(store, &ws, "ResumeAnalysis", TicketPhase::Analysis).await;
    let job_id = crate::generate_id();
    spawn_phase_job(
        &job_id,
        &ws,
        &id,
        TicketPhase::Analysis,
        crate::Role::Analyst,
        "analysis",
    )
    .await;

    // Seed a partially-completed round: idx 0 Done (a stored clean verdict), idx 1 Failed
    // (interrupted before it produced a verdict). The stored per-slot task is what the resume
    // re-runs it with.
    let conn = &crate::session::store().conn;
    let done_outcome = super::serialize_verdict_outcome(&super::ParallelVerdict::Analysis(
        crate::AnalysisVerdict {
            issues_detected: Vec::new(),
        },
    ));
    let fail_outcome =
        super::serialize_verdict_outcome(&super::ParallelVerdict::NoResponse("interrupted".into()));
    let seeds = [
        (
            0_i64,
            crate::outcome::Outcome::Done,
            Some(done_outcome.as_str()),
        ),
        (
            1_i64,
            crate::outcome::Outcome::Failed,
            Some(fail_outcome.as_str()),
        ),
    ];
    for (idx, status, outcome) in seeds {
        let agent_id = format!("ticket_{id}_{idx}_resume_analyst");
        conn.execute(
            crate::jobs::AGENT_INSERT_SQL,
            crate::jobs::agent_params(
                &job_id,
                &agent_id,
                crate::jobs::AgentKind::Analyst,
                Some(idx),
                &format!("resume task {idx}"),
                None,
            ),
        )
        .await
        .unwrap();
        crate::jobs::write_agent_outcome(conn, &job_id, &agent_id, status, outcome)
            .await
            .unwrap();
    }

    {
        // Only the not-Done slot is re-run: it consumes a turn response and a verdict extraction.
        // The Done slot is reconstructed (0 calls).
        let fake: std::sync::Arc<crate::util::test::FakeProvider> = std::sync::Arc::new(
            crate::util::test::FakeProvider::new()
                .ok("analyst one")
                .ok(r#"{"issues":[]}"#),
        );
        let _seam = crate::util::test::install_retry_seam_dyn(fake.clone());
        super::analysis::run(
            std::sync::Arc::new(expect_ticket(store, &id).await),
            ws.clone(),
            job_id.clone(),
        )
        .await;
        // The not-Done slot is re-run from its STORED task (the only prompt that may appear), while
        // the Done slot's stored task is never dispatched. An exact call count would be racy here:
        // a slot's verdict extraction can fail and retry — retries still carry only the stored
        // task.
        let fps = fake.request_fingerprints.lock().unwrap();
        assert!(
            fps.iter().any(|f| f.contains("resume task 1")),
            "the not-Done slot must be re-run with its stored task"
        );
        assert!(
            fps.iter().all(|f| f.contains("resume task 1")),
            "only the not-Done slot's stored task may be dispatched — a fresh rebuild \
             (derived tasks) or a re-run of the Done slot is a resume regression"
        );
    }

    assert_eq!(
        expect_ticket_phase(store, &id).await,
        TicketPhase::Planning,
        "a resumed analysis round must still advance to Planning (fail-open)",
    );
    assert!(
        expect_phase_job(store, &id, TicketPhase::Analysis)
            .await
            .is_none(),
        "a resumed analysis round that advances must clean up its phase job",
    );
}

#[serial_test::serial(provider, drain)]
#[tokio::test]
async fn cancel_requested_engineer_goes_to_cancelled() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let ws = create_test_workspace("/tmp/cancel_ws", "cancel_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    let id = make_ticket(store, &ws, "CancelDev", TicketPhase::InDevelopment).await;
    let job_id = crate::generate_id();
    spawn_phase_job(
        &job_id,
        &ws,
        &id,
        TicketPhase::InDevelopment,
        crate::Role::Engineer,
        "dev",
    )
    .await;

    {
        // The engineer's first provider outcome is a tool call (empty-args read errors), keeping
        // the agent in-flight until the test cancels it.
        let mut fake = crate::util::test::FakeProvider::new().ok_tool_call("read");
        for _ in 0..9 {
            fake = fake.ok_tool_call("read");
        }
        let _seam = crate::util::test::install_retry_seam(fake);

        let ticket = expect_ticket(store, &id).await;
        let handle = tokio::spawn(super::development::run(
            std::sync::Arc::new(ticket),
            ws.clone(),
            job_id.clone(),
        ));
        wait_for_agent_registered(&id, std::time::Duration::from_secs(2)).await;

        // Reproduce the GUI cancel path: pause the workspace, stop in-flight ticket agents, then
        // transition the ticket to the terminal Cancelled phase (which completes its phase job).
        // The GUI path, not the agent's failure tail, is the source of the terminal state.
        crate::pipeline::pause_workspace_on_failure(
            &expect_ticket(store, &id).await,
            "user cancelled a ticket in the development pipeline",
        )
        .await;
        crate::agent::registry::AGENT_REGISTRY.cancel_by_ticket_id(&id);
        store
            .transition_to(&id, None, TicketPhase::Cancelled, "test")
            .await
            .unwrap();
        handle.await.unwrap();
    }

    let ticket = expect_ticket(store, &id).await;
    assert_eq!(
        ticket.phase,
        TicketPhase::Cancelled,
        "a user cancel must move the ticket to a terminal Cancelled phase",
    );
    assert!(
        expect_phase_job(store, &id, TicketPhase::InDevelopment)
            .await
            .is_none(),
    );
    assert_workspace_paused(&ws, true).await;
}

#[serial_test::serial(provider, drain)]
#[tokio::test]
async fn pause_and_resume_keeps_job_and_does_not_re_pause() {
    let _guard = STORE_LOCK.lock().await;
    // The pause lands while the leader's first call is in flight, so the followers would wait
    // out the whole production stagger bound. A short one keeps the round's shape.
    let _stagger = crate::util::test::stagger_wait(std::time::Duration::from_millis(50));
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let ws = create_test_workspace("/tmp/pause_resume_ws", "pause_resume_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    // Not a git repo: the churn cannot be measured, so the round is the 3 reviewer-base fallback
    // plus the single functional tester.
    let id = make_ticket(store, &ws, "PauseVerification", TicketPhase::Verification).await;
    let job_id = crate::generate_id();
    spawn_phase_job(
        &job_id,
        &ws,
        &id,
        TicketPhase::Verification,
        crate::Role::Qa,
        "verification",
    )
    .await;

    {
        // The round's first outcome is a tool call (errors), holding every participant in-flight
        // until the workspace pause lands.
        let mut fake = crate::util::test::FakeProvider::new().ok_tool_call("read");
        for _ in 0..39 {
            fake = fake.ok_tool_call("read");
        }
        let _seam = crate::util::test::install_retry_seam(fake);

        let ticket = expect_ticket(store, &id).await;
        let handle = tokio::spawn(super::verification::run(
            std::sync::Arc::new(ticket),
            ws.clone(),
            job_id.clone(),
        ));
        wait_for_agent_registered(&id, std::time::Duration::from_secs(2)).await;
        crate::workspace::store()
            .set_paused(&ws.name, true)
            .await
            .unwrap();
        handle.await.unwrap();

        assert!(
            expect_phase_job(store, &id, TicketPhase::Verification)
                .await
                .is_some(),
            "a cooperative pause must retain the phase job for the unpause re-drive",
        );
        assert_workspace_paused(&ws, true).await;

        // The interrupted round's whole roster is preserved in place (the reviewers plus the
        // tester), carrying the stored tasks the resume re-runs them with — a fresh dispatch would
        // have re-derived a new suffix instead.
        let roster = crate::jobs::list_agents_for_job(&crate::session::store().conn, &job_id)
            .await
            .unwrap();
        assert_eq!(
            roster.len(),
            4,
            "the pause-freeze must preserve the interrupted round's roster (not clear it)",
        );
        assert!(
            roster
                .iter()
                .all(|r| r.status != crate::outcome::Outcome::Running.as_str()),
            "no paused participant may remain marked launched",
        );
    }

    // Resume and re-drive the same round with a clean script: it completes to InSanitation and does
    // NOT re-pause the workspace.
    crate::workspace::store()
        .set_paused(&ws.name, false)
        .await
        .unwrap();
    {
        let fake = fake_clean_participants(4);
        let _seam = crate::util::test::install_retry_seam(fake);
        super::verification::run(
            std::sync::Arc::new(expect_ticket(store, &id).await),
            ws.clone(),
            job_id.clone(),
        )
        .await;
    }
    assert_eq!(
        expect_ticket_phase(store, &id).await,
        TicketPhase::InSanitation,
        "the unpause re-drive must complete the verification round",
    );
    assert_workspace_paused(&ws, false).await;
}

/// A sanitation agent that produces no output at all is a stage death with no result behind it:
/// the attempt is reset, the workspace frozen, and the Manager told which participant failed and
/// how.
#[serial_test::serial(provider, drain)]
#[tokio::test]
async fn a_sanitation_agent_with_no_output_records_a_stage_death() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let (repo_dir, repo_path) = crate::util::test::init_temp_repo();
    let ws = create_test_workspace(repo_path.to_str().unwrap(), "sanitation_no_output_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    let id = make_ticket(store, &ws, "SanitationNoOutput", TicketPhase::InSanitation).await;
    // The round must reach the agent: an empty untracked list skips it and commits straight to Done.
    std::fs::write(repo_path.join("unexpected.txt"), b"x\n").unwrap();

    let job_id = crate::generate_id();
    spawn_phase_job(
        &job_id,
        &ws,
        &id,
        TicketPhase::InSanitation,
        crate::Role::Sanitation,
        "sanitation",
    )
    .await;
    {
        let mut fake = crate::util::test::FakeProvider::new();
        for _ in 0..20 {
            fake = fake.err(
                crate::retry::FailureClass::InvalidRequest,
                "provider balance exhausted",
            );
        }
        let _seam = crate::util::test::install_retry_seam(fake);
        super::sanitation::run(
            std::sync::Arc::new(expect_ticket(store, &id).await),
            ws.clone(),
            job_id,
        )
        .await;
    }

    assert_eq!(
        expect_ticket_phase(store, &id).await,
        TicketPhase::InSanitation,
        "a death of the sanitation agent must not move the ticket",
    );
    assert_workspace_paused(&ws, true).await;
    let notices = recorded_notices(&ws.name).await;
    assert_eq!(notices.len(), 1, "one death is one notice");
    assert_eq!(notices[0].0, "sanitation");
    let crate::pipeline::notice::Cause::Participants(participants) = &notices[0].1 else {
        panic!("a sanitation agent's death names the participant");
    };
    assert_eq!(participants.len(), 1);
    assert_eq!(participants[0].label, "sanitation agent");
    assert!(matches!(
        participants[0].produced,
        crate::pipeline::notice::Produced::NoAnswer
    ));
    assert!(
        participants[0]
            .terms
            .error
            .contains("provider balance exhausted"),
        "the notice must carry the real cause: {}",
        participants[0].terms.error,
    );
    assert!(
        notices[0].2,
        "this failure is the one that stopped the workspace"
    );

    drop(repo_dir);
}

/// A persistent commit failure (a rejecting hook, a broken index, a missing git identity, an
/// unreadable repository) must STOP the sanitation round instead of leaving its job behind for the
/// puller to re-drive every poll tick: the full cause reaches the Manager notice and the log, the
/// workspace is frozen, the phase job is deleted, and the ticket stays in sanitation with its
/// changes uncommitted — with no failure comment on the ticket.
#[cfg(unix)]
#[serial_test::serial(provider, drain)]
#[tokio::test]
async fn sanitation_commit_failure_stops_round_and_freezes_workspace() {
    use std::os::unix::fs::PermissionsExt;

    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let (repo_dir, repo_path) = crate::util::test::init_temp_repo();
    let ws = create_test_workspace(repo_path.to_str().unwrap(), "sanitation_stop_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    let id = make_ticket(store, &ws, "SanitationStop", TicketPhase::InSanitation).await;

    let hook = repo_path.join(".git").join("hooks").join("pre-commit");
    std::fs::write(
        &hook,
        "#!/bin/sh\necho 'rejected by test hook' >&2\nexit 1\n",
    )
    .unwrap();
    std::fs::set_permissions(&hook, std::fs::Permissions::from_mode(0o755)).unwrap();
    let head_before = crate::git::commands::run_git_head(repo_path.as_path())
        .await
        .unwrap();

    // The dirty tree the pass round would have committed.
    std::fs::write(repo_path.join("unexpected.txt"), b"x\n").unwrap();

    let job_id = crate::generate_id();
    spawn_phase_job(
        &job_id,
        &ws,
        &id,
        TicketPhase::InSanitation,
        crate::Role::Sanitation,
        "sanitation",
    )
    .await;
    {
        let fake = crate::util::test::FakeProvider::new()
            .ok("sanitation inspected")
            .ok(r#"{"pass":true,"garbage_files":[],"rationale":"clean"}"#);
        let _seam = crate::util::test::install_retry_seam(fake);
        super::sanitation::run(
            std::sync::Arc::new(expect_ticket(store, &id).await),
            ws.clone(),
            job_id.clone(),
        )
        .await;

        let notices = recorded_notices(&ws.name).await;
        assert_eq!(
            notices.len(),
            1,
            "the stop records exactly one notice for the Manager"
        );
        assert_eq!(notices[0].0, "sanitation");
        let crate::pipeline::notice::Cause::SanitationStop { terms } = &notices[0].1 else {
            panic!("a stopped sanitation round reports its own cause");
        };
        assert!(
            terms.error.contains("rejected by test hook"),
            "the notice must carry the real cause: {}",
            terms.error,
        );
    }

    assert_eq!(
        expect_ticket_phase(store, &id).await,
        TicketPhase::InSanitation,
        "a stopped sanitation round must leave the ticket in its phase",
    );
    assert_workspace_paused(&ws, true).await;
    assert!(
        expect_phase_job(store, &id, TicketPhase::InSanitation)
            .await
            .is_none(),
        "the stopped round's phase job must be deleted",
    );
    let comments = store.get_comments(&id).await.unwrap();
    assert!(
        comments
            .iter()
            .all(|c| !c.content.contains("rejected by test hook")
                && !c.content.contains("Failed to commit changes")),
        "a stopped sanitation round must not write a failure comment",
    );
    assert_eq!(
        crate::git::commands::run_git_head(repo_path.as_path())
            .await
            .unwrap(),
        head_before,
        "the failing round must not create a commit",
    );

    // The frozen workspace holds the puller: the deleted job is not re-created.
    super::process_single_workspace(
        crate::workspace::store()
            .get_by_name(&ws.name)
            .await
            .unwrap()
            .unwrap(),
    )
    .await;
    assert!(
        expect_phase_job(store, &id, TicketPhase::InSanitation)
            .await
            .is_none(),
        "a frozen workspace must not re-drive the stopped sanitation round",
    );

    crate::agent::message_router::unregister_agent(
        &crate::address::AgentAddress::manager(&ws.name).id(),
    );
    drop(repo_dir);
}

/// A pending workspace the owner froze is still claimed into its first discovery: reading is
/// outside the freeze, so a re-analysis that returned the row to `pending` restarts itself under a
/// pause, and a row that has never been analysed is analysed. The pause stays in force and holds
/// the ticket pipeline once the discovery is done.
#[serial_test::serial(provider, config_persist)]
#[tokio::test]
async fn a_paused_pending_workspace_is_still_picked_up_for_its_first_discovery() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let _config = crate::util::test::ConfigFixture::snapshot();
    crate::config::CONFIG.swap(crate::config::ConfigData {
        provider_key: Some("sk-test".to_string()),
        ..crate::config::ConfigData::STRUCT_FIELDS_DEFAULT
    });
    let live = || async {
        crate::workspace::store()
            .get_by_name("paused_pickup_ws")
            .await
            .unwrap()
            .unwrap()
    };
    create_test_workspace("/tmp/paused_pickup_ws", "paused_pickup_ws").await;
    crate::workspace::store()
        .set_paused("paused_pickup_ws", true)
        .await
        .unwrap();
    assert_eq!(
        live().await.status,
        WorkspaceStatus::Pending,
        "a workspace waits in pending for its first discovery",
    );

    // The freeze does not reach discovery: a paused pending workspace is claimed and analysed.
    assert!(
        super::pickup_claim(&live().await).await.is_some(),
        "a paused pending workspace is claimed into its first discovery — reading is outside the freeze",
    );
    assert_eq!(
        live().await.status,
        WorkspaceStatus::Analyzing,
        "the claim takes the workspace into its analysis",
    );
    assert!(
        live().await.paused,
        "and the owner's pause stays in force for the pipeline",
    );
}

/// A model control token must not survive into the board: the ticket description and every comment
/// are masked at the one insert each passes through, because both are read back into other agents'
/// prompts.
#[tokio::test]
async fn board_text_masks_model_control_tokens_on_write() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let ws = create_test_workspace("/tmp/token_ws", "token_ws").await;

    let id = crate::util::test::TicketBuilder::new(store, &ws)
        .title("a title with <|image|> inside")
        .desc("a description with <|image|> inside")
        .create()
        .await
        .unwrap();
    store
        .add_comment(&id, "engineer", None, "a comment with <|image|> inside")
        .await
        .unwrap();

    // Read the stored columns directly: the read paths mask too, so going through them would pass
    // even with the write-side mask deleted.
    let placeholder = crate::util::control_token::PLACEHOLDER;
    let ticket_row = store
        .conn
        .query(
            "SELECT title, description FROM tickets WHERE id = ?1",
            crate::db::params![id.as_str()],
        )
        .await
        .unwrap();
    let title: String = ticket_row[0].get(0).unwrap();
    let description: String = ticket_row[0].get(1).unwrap();
    for (label, text) in [("title", &title), ("description", &description)] {
        assert!(!text.contains("<|"), "{label} stored unmasked: {text}");
        assert!(
            text.contains(placeholder),
            "{label} stored unmasked: {text}"
        );
    }

    let comment_row = store
        .conn
        .query(
            "SELECT content FROM ticket_comments WHERE ticket_id = ?1",
            crate::db::params![id.as_str()],
        )
        .await
        .unwrap();
    let comment: String = comment_row[0].get(0).unwrap();
    assert!(
        !comment.contains("<|"),
        "comment stored unmasked: {comment}"
    );
    assert!(comment.contains(placeholder), "comment stored unmasked");
}

/// Comments recorded before the mask existed are still poisoned, so the read masks too — this is
/// the one read the GUI board, the phase prompts and the resume catch-up all go through.
#[tokio::test]
async fn board_comments_mask_model_control_tokens_on_read() {
    let (store, _dir) = crate::open_test_store!(BoardStore, "board");
    let ws = ws_named("token-read-ws");
    let id = make_ticket(&store, &ws, "pre-mask ticket", TicketPhase::Backlog).await;

    // Write a poisoned row the way the pre-mask product did: straight to the table.
    store
        .conn
        .execute(
            "INSERT INTO ticket_comments (id, ticket_id, role, content, created_at) \
             VALUES ('c1', ?1, 'analyst', ?2, ?3)",
            crate::db::params![
                id.as_str(),
                "a refusal body with <|image|> inside",
                crate::db::now()
            ],
        )
        .await
        .unwrap();

    let comments = store.get_comments(&id).await.unwrap();
    assert_eq!(comments.len(), 1);
    assert!(!comments[0].content.contains("<|"));
    assert!(
        comments[0]
            .content
            .contains(crate::util::control_token::PLACEHOLDER)
    );

    // The ticket's own text is rendered into every phase prompt, so the same read-time mask applies.
    store
        .conn
        .execute(
            "UPDATE tickets SET title = ?1, description = ?2 WHERE id = ?3",
            crate::db::params![
                "title with <|image|>",
                "description with <|image|>",
                id.as_str()
            ],
        )
        .await
        .unwrap();
    let ticket = expect_ticket(&store, &id).await;
    assert!(
        !ticket.title.contains("<|"),
        "title masked: {}",
        ticket.title
    );
    assert!(
        !ticket.description.contains("<|"),
        "description masked: {}",
        ticket.description
    );
}

/// Poll one workspace the way the management loop does.
async fn poll_once(name: &str) {
    let live = crate::workspace::store()
        .get_by_name(name)
        .await
        .unwrap()
        .unwrap();
    super::process_single_workspace(live).await;
}

/// The symmetric rule's second half, from the pipeline's side: a writing stage is not dispatched
/// while another editor holds the folder — two editors in one folder overwrite each other's edits.
/// A reading stage is dispatched regardless; its side of the gate is
/// [`a_reading_stage_is_dispatched_beside_a_held_folder`]'s, because dispatching one here would run
/// a real round.
#[tokio::test]
async fn a_writing_stage_is_not_dispatched_onto_a_held_folder() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let ws = create_test_workspace("/tmp/held_dispatch_ws", "held_dispatch_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    let id = make_ticket(store, &ws, "Held dispatch", TicketPhase::InDevelopment).await;

    let branch = format!("branch_{}", crate::generate_suffix());
    let generation = crate::util::test::register_running_agent(
        &branch,
        crate::Role::Custom,
        &ws,
        None,
        Some(crate::agent::registry::ParentKey::Launch(branch.clone())),
    );
    poll_once(&ws.name).await;
    assert!(
        expect_phase_job(store, &id, TicketPhase::InDevelopment)
            .await
            .is_none(),
        "a writing stage waits for the folder to be free"
    );

    crate::agent::registry::AGENT_REGISTRY.deregister(&branch, generation);
}

/// The reading half of the dispatch gate: while an editor holds the folder, a reading stage's phase
/// job is still created — analysis and verification work beside the holder — and only a writing
/// stage waits for the folder to be free.
#[tokio::test]
async fn a_reading_stage_is_dispatched_beside_a_held_folder() {
    let held = held_folder(&Profile::default()).await;
    let dispatched = |folder: &super::FolderHold| {
        let dispatched: Vec<TicketPhase> = super::dispatchable_stages(
            [
                TicketPhase::Analysis,
                TicketPhase::Verification,
                TicketPhase::InDevelopment,
                TicketPhase::InSanitation,
            ]
            .into_iter()
            .map(|phase| {
                (
                    phase,
                    crate::util::test::TicketFixture::new("dispatch_gate", phase).build(),
                )
            })
            .collect(),
            folder,
        )
        .into_iter()
        .map(|(phase, _)| phase)
        .collect();
        dispatched
    };
    assert_eq!(
        dispatched(&held),
        vec![TicketPhase::Analysis, TicketPhase::Verification],
        "a reader is dispatched beside an editor; a writing stage waits for the folder"
    );
    assert_eq!(
        dispatched(&free_folder(&Profile::default()).await),
        vec![
            TicketPhase::Analysis,
            TicketPhase::Verification,
            TicketPhase::InDevelopment,
            TicketPhase::InSanitation,
        ],
        "a free folder dispatches every stage"
    );
}

/// A ticket-transition notification is durable: it rides the one outbox before it is routed, so a
/// restart between the transition and the Manager's turn cannot lose it.
#[tokio::test]
async fn a_manager_notification_rides_the_durable_outbox() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let ws = create_test_workspace("/tmp/notify_outbox_ws", "notify_outbox_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    // A local inbox keeps the notification from spawning a real Manager turn.
    let _inbox = crate::agent::message_router::register_agent(
        &crate::address::AgentAddress::manager(&ws.name).id(),
    );
    let id = make_ticket(store, &ws, "Notify durably", TicketPhase::Planning).await;
    let ticket = expect_ticket(store, &id).await;
    super::notify_ticket(&super::TransitionCtx::notifying(
        &ticket,
        TicketPhase::Analysis,
        TicketPhase::Planning,
        "Analyst",
        crate::Role::Analyst.as_str(),
    ))
    .await;
    let pending: i64 = crate::session::store()
        .conn
        .query(
            "SELECT COUNT(*) FROM pending_jobs WHERE target_agent_id = ?1",
            crate::db::params![crate::address::AgentAddress::manager(&ws.name).id()],
        )
        .await
        .unwrap()
        .first()
        .and_then(|row| row.get::<i64>(0).ok())
        .unwrap_or(0);
    assert!(
        pending > 0,
        "the Manager notification must be in the durable outbox"
    );
    crate::agent::message_router::unregister_agent(
        &crate::address::AgentAddress::manager(&ws.name).id(),
    );
}

/// Create a custom role for the staffing tests, with the given tool grants.
async fn staffed_role(prompt: &str, tools: &[&str]) -> String {
    let name = format!("staffed_{}", crate::generate_suffix());
    let tools: Vec<String> = tools.iter().map(ToString::to_string).collect();
    crate::custom_role::create(
        &name,
        prompt,
        &tools,
        crate::custom_role::CustomRoleBehavior::OneOff,
    )
    .await
    .expect("create the custom role");
    name
}

/// A stage staffed by a custom role runs as that role: its own instructions and tools, under a
/// launch of its own, while the session stays a staffed stage rather than a branch.
#[serial_test::serial(provider, drain)]
#[tokio::test]
async fn a_stage_staffed_by_a_custom_role_runs_the_role_and_its_tools() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let ws = create_test_workspace("/tmp/staffed_stage_ws", "staffed_stage_ws").await;
    let id = make_ticket(store, &ws, "Staffed", TicketPhase::Verification).await;
    let ticket = std::sync::Arc::new(expect_ticket(store, &id).await);

    let name = staffed_role("review it your own way", &["read"]).await;
    let profile = Profile::resolve(Some(&format!(r#"{{"roles":{{"reviewer":"{name}"}}}}"#)))
        .expect("a legal profile");
    let staffed = profile
        .staffed(Slot::Reviewer)
        .await
        .run()
        .expect("the role staffs the reviewer");
    let _seam = crate::util::test::install_retry_seam(
        crate::util::test::FakeProvider::new().ok("reviewed by the role"),
    );

    let agent_id = format!("staffed_run_{}", crate::generate_suffix());
    let rx = crate::agent::message_router::register_agent(&agent_id);
    let (agent, response) = super::run_single_agent(
        agent_id.clone(),
        &ws,
        &ticket,
        "review the ticket",
        rx,
        false,
        &staffed,
    )
    .await;

    let handle = crate::agent::registry::AGENT_REGISTRY
        .list()
        .into_iter()
        .find(|handle| handle.agent_id == agent_id)
        .expect("the stage run is registered");
    assert_eq!(
        handle.role,
        crate::Role::Custom.as_str(),
        "the run is made as the custom role, not as the shipped one"
    );
    assert_eq!(response.as_deref(), Some("reviewed by the role"));
    let launch = agent.session.launch.as_ref().expect("the role's launch");
    assert_eq!(launch.name, name, "the launch names the role");
    assert_eq!(launch.prompt, "review it your own way");
    let tools: Vec<&str> = agent
        .tool_specs
        .iter()
        .map(|spec| spec.name.as_str())
        .collect();
    assert_eq!(
        tools,
        vec!["read", "reference"],
        "the role's own tool set, nothing more"
    );
    assert!(
        agent.session.staffs_stage,
        "the session is a staffed stage, not a branch"
    );
    crate::agent::message_router::unregister_agent(&agent_id);
}

/// The stage gate itself: an editing role waits while another editor holds the folder, a reading
/// role runs beside one, and a slot that runs nothing waits whatever the folder says — an
/// unreadable assignment never falls back to the shipped role.
#[tokio::test]
async fn the_stage_gate_waits_only_for_an_editing_role_behind_a_writer() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let ws = create_test_workspace("/tmp/stage_gate_ws", "stage_gate_ws").await;
    let editor = staffed_role("fix what you find", &["edit"]).await;
    let reader = staffed_role("only look", &["read"]).await;
    let staffing = |name: &str| {
        Profile::resolve(Some(&format!(r#"{{"roles":{{"tester":"{name}"}}}}"#)))
            .expect("a legal profile")
    };

    let editing = staffing(&editor).staffed(Slot::Tester).await;
    let reading = staffing(&reader).staffed(Slot::Tester).await;
    assert!(
        super::staffed_stage(editing.clone(), &ws, "t1").is_some(),
        "a free folder runs the stage"
    );

    let holder = format!("gate_holder_{}", crate::generate_suffix());
    let generation =
        crate::util::test::register_running_agent(&holder, crate::Role::Engineer, &ws, None, None);
    assert!(
        super::staffed_stage(editing, &ws, "t1").is_none(),
        "an editing stage waits for the writer"
    );
    assert!(
        super::staffed_stage(reading, &ws, "t1").is_some(),
        "a reading stage works beside the writer"
    );
    assert!(
        super::staffed_stage(
            crate::workspace_profile::SlotRole::Waiting(editor),
            &ws,
            "t1",
        )
        .is_none(),
        "a role that could not be read waits rather than run the shipped one"
    );
    assert!(
        super::fixed_staffing(&ws, "t1", TicketPhase::Analysis).is_some(),
        "analysis has no slot and reads, so it runs beside the writer"
    );
    assert!(
        super::fixed_staffing(&ws, "t1", TicketPhase::InSanitation).is_none(),
        "sanitation always runs a role that edits the tree, so it waits for the writer"
    );
    crate::agent::registry::AGENT_REGISTRY.deregister(&holder, generation);
}

/// A roster written by another staffing is not this round's: resuming it would continue sessions
/// whose instructions the stage no longer runs.
#[test]
fn a_roster_written_by_another_staffing_is_not_resumed() {
    let row = |role_name: Option<&str>| crate::jobs::AgentRow {
        agent_id: "roster_agent".to_string(),
        kind: crate::jobs::AgentKind::Reviewer.as_str().to_string(),
        idx: Some(0),
        status: "launched".to_string(),
        outcome: None,
        task: "verify".to_string(),
        role_name: role_name.map(ToString::to_string),
    };

    assert!(super::roster_matches_staffing(&[row(None)], None));
    assert!(super::roster_matches_staffing(
        &[row(Some("myreviewer"))],
        Some("myreviewer")
    ));
    assert!(
        !super::roster_matches_staffing(&[row(Some("myreviewer"))], None),
        "a roster naming a custom role is not the shipped role's round"
    );
    assert!(
        !super::roster_matches_staffing(&[row(Some("myreviewer"))], Some("another")),
        "a changed assignment never resumes the previous role's slots"
    );
}
