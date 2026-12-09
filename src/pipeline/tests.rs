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
use crate::tools::custom::AccountTools;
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

/// Claim Backlog → Analysis must wait out the claim grace; a ticket aged past it is claimed
/// atomically.
#[tokio::test]
async fn claim_backlog_obeys_grace() {
    let (store, _dir) = crate::open_test_store!(BoardStore, "board");
    let ws = ws_named("ws-a");
    let id = make_ticket(&store, &ws, "Grace ticket", TicketPhase::Backlog).await;

    let (now, cutoff) = claim_clock();
    assert!(
        store
            .claim_backlog_for_analysis(&ws.name, now, cutoff)
            .await
            .unwrap()
            .is_none(),
        "fresh ticket must not be claimed inside the grace window",
    );

    let past = (chrono::Utc::now() - chrono::Duration::seconds(10)).to_rfc3339();
    store
        .conn
        .execute(
            "UPDATE tickets SET created_at = ?1 WHERE id = ?2",
            crate::db::params![past, id.clone()],
        )
        .await
        .unwrap();
    let (now, cutoff) = claim_clock();
    let claimed = store
        .claim_backlog_for_analysis(&ws.name, now, cutoff)
        .await
        .unwrap()
        .expect("aged ticket must be claimed");
    assert_eq!(claimed.id, id);
    assert_eq!(claimed.phase, TicketPhase::Analysis);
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

#[tokio::test]
async fn claim_queued_unblocked_by_superseding_failed_sibling() {
    let (store, _dir) = crate::open_test_store!(BoardStore, "board");
    let ws = ws_named("ws-a");

    let failed = make_ticket(&store, &ws, "Failed", TicketPhase::Failed).await;
    let queued = make_ticket(&store, &ws, "Queued", TicketPhase::Queued).await;

    let (probe, claimed) = probe_then_claim_queued(&store, &ws).await;
    assert!(!probe && claimed.is_none(), "failed sibling must block");

    store
        .supersede_and_create(
            &failed,
            &crate::pipeline::board::TicketParams {
                title: "Corrected".to_string(),
                description: "corrected".to_string(),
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
        .expect("supersede must succeed");

    let (probe, claimed) = probe_then_claim_queued(&store, &ws).await;
    assert!(
        probe,
        "superseding the failed sibling must unblock the probe"
    );
    assert_eq!(
        claimed.expect("workspace must start again after triage").id,
        queued,
        "the older Queued ticket starts again after triage",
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

#[tokio::test]
async fn claim_backlog_honors_prerequisites() {
    let (store, _dir) = crate::open_test_store!(BoardStore, "board");
    let ws = ws_named("ws-a");

    // The prereq lives OUTSIDE Backlog so the only Backlog candidate is the dependent ticket (a
    // Backlog prereq would be claimed itself).
    let prereq_analysis =
        make_ticket(&store, &ws, "Prereq (analysis)", TicketPhase::Analysis).await;
    let dependent = crate::util::test::TicketBuilder::new(&store, &ws)
        .title("Dependent")
        .phase(TicketPhase::Backlog)
        .prereqs(std::slice::from_ref(&prereq_analysis))
        .create()
        .await
        .unwrap();

    // Unmet prereq (its prereq is not in UNBLOCKING_PHASES) → blocked. Age the dependent past the
    // grace window FIRST so this assertion isolates the prereq rule rather than passing vacuously
    // on the grace cutoff.
    age_ticket_past_grace(&store, &dependent).await;
    let (now, cutoff) = claim_clock();
    assert!(
        store
            .claim_backlog_for_analysis(&ws.name, now, cutoff)
            .await
            .unwrap()
            .is_none(),
        "dependent with a non-unblocking prereq must not be claimed",
    );

    store
        .transition_to(
            &prereq_analysis,
            Some(TicketPhase::Analysis),
            TicketPhase::Done,
            "test",
        )
        .await
        .unwrap();
    let (now, cutoff) = claim_clock();
    let claimed = store
        .claim_backlog_for_analysis(&ws.name, now, cutoff)
        .await
        .unwrap()
        .expect("dependent must claim once its prereq unblocks");
    assert_eq!(claimed.id, dependent);
}

#[tokio::test]
async fn claim_queued_honors_prerequisites() {
    let (store, _dir) = crate::open_test_store!(BoardStore, "board");
    let ws = ws_named("ws-a");

    // The prereq lives OUTSIDE Queued so the only Queued candidate is the dependent ticket (a
    // Queued prereq would be claimed itself).
    let prereq_analysis =
        make_ticket(&store, &ws, "Prereq (analysis)", TicketPhase::Analysis).await;
    let dependent = crate::util::test::TicketBuilder::new(&store, &ws)
        .title("Dependent")
        .phase(TicketPhase::Queued)
        .prereqs(std::slice::from_ref(&prereq_analysis))
        .create()
        .await
        .unwrap();

    assert!(
        store
            .claim_queued_for_development(&ws.name, crate::db::now())
            .await
            .unwrap()
            .is_none(),
        "Queued ticket with a non-unblocking prereq must not be claimed",
    );

    store
        .transition_to(
            &prereq_analysis,
            Some(TicketPhase::Analysis),
            TicketPhase::Done,
            "test",
        )
        .await
        .unwrap();
    let claimed = store
        .claim_queued_for_development(&ws.name, crate::db::now())
        .await
        .unwrap()
        .expect("dependent must claim once its prereq unblocks");
    assert_eq!(claimed.id, dependent);
    assert_eq!(claimed.phase, TicketPhase::InDevelopment);
}

/// The claim probes are a fail-open cost gate, so a false negative (probe says "no candidate" while
/// the claim would succeed) is the only forbidden outcome. Differential oracle: with a shared clock
/// the probe decision must equal the claim outcome in every eligibility scenario — grace boundary,
/// prerequisites, and pipeline occupancy.
#[tokio::test]
async fn claim_probes_agree_with_claim_outcomes() {
    {
        let (store, _dir) = crate::open_test_store!(BoardStore, "board");
        let ws = ws_named("probe-blog-grace");
        let id = make_ticket(&store, &ws, "Fresh backlog", TicketPhase::Backlog).await;

        let (now, cutoff) = claim_clock();
        let (probe, claimed) = probe_then_claim_backlog(&store, &ws, now, &cutoff).await;
        assert!(!probe, "fresh Backlog inside grace must probe false");
        assert!(
            claimed.is_none(),
            "fresh Backlog inside grace must not claim",
        );

        age_ticket_past_grace(&store, &id).await;
        let (now, cutoff) = claim_clock();
        let (probe, claimed) = probe_then_claim_backlog(&store, &ws, now, &cutoff).await;
        assert!(probe, "aged Backlog past grace must probe true");
        assert!(claimed.is_some(), "aged Backlog past grace must claim");
    }

    {
        let (store, _dir) = crate::open_test_store!(BoardStore, "board");
        let ws = ws_named("probe-blog-prereq");
        let prereq_analysis =
            make_ticket(&store, &ws, "Prereq (analysis)", TicketPhase::Analysis).await;
        let dependent = crate::util::test::TicketBuilder::new(&store, &ws)
            .title("Dependent")
            .phase(TicketPhase::Backlog)
            .prereqs(std::slice::from_ref(&prereq_analysis))
            .create()
            .await
            .unwrap();
        age_ticket_past_grace(&store, &dependent).await;

        let (now, cutoff) = claim_clock();
        let (probe, claimed) = probe_then_claim_backlog(&store, &ws, now, &cutoff).await;
        assert!(
            !probe,
            "dependent with a non-unblocking prereq must probe false",
        );
        assert!(
            claimed.is_none(),
            "dependent with an unmet prereq must not claim",
        );

        store
            .transition_to(
                &prereq_analysis,
                Some(TicketPhase::Analysis),
                TicketPhase::Done,
                "test",
            )
            .await
            .unwrap();
        let (now, cutoff) = claim_clock();
        let (probe, claimed) = probe_then_claim_backlog(&store, &ws, now, &cutoff).await;
        assert!(probe, "dependent must probe true once its prereq unblocks");
        assert!(
            claimed.is_some(),
            "dependent must claim once its prereq unblocks"
        );
    }

    // Queued: unmet prereq (free pipeline) blocks; unblocking claims; a sibling then occupies
    // the pipeline and blocks a second candidate.
    {
        let (store, _dir) = crate::open_test_store!(BoardStore, "board");
        let ws = ws_named("probe-queued");
        let prereq_analysis =
            make_ticket(&store, &ws, "Prereq (analysis)", TicketPhase::Analysis).await;
        let dependent = crate::util::test::TicketBuilder::new(&store, &ws)
            .title("Dependent")
            .phase(TicketPhase::Queued)
            .prereqs(std::slice::from_ref(&prereq_analysis))
            .create()
            .await
            .unwrap();

        let (probe, claimed) = probe_then_claim_queued(&store, &ws).await;
        assert!(
            !probe,
            "Queued with a non-unblocking prereq must probe false",
        );
        assert!(
            claimed.is_none(),
            "Queued with an unmet prereq must not claim",
        );

        store
            .transition_to(
                &prereq_analysis,
                Some(TicketPhase::Analysis),
                TicketPhase::Done,
                "test",
            )
            .await
            .unwrap();
        let (probe, claimed) = probe_then_claim_queued(&store, &ws).await;
        assert!(probe, "Queued with a free pipeline must probe true");
        let claimed = claimed.expect("dependent must claim once its prereq unblocks");
        assert_eq!(claimed.phase, TicketPhase::InDevelopment);
        assert_eq!(claimed.id, dependent);

        make_ticket(&store, &ws, "Queued two", TicketPhase::Queued).await;
        let (probe, claimed) = probe_then_claim_queued(&store, &ws).await;
        assert!(!probe, "Queued with an occupied sibling must probe false");
        assert!(
            claimed.is_none(),
            "Queued with an occupied sibling must not claim",
        );
    }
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
async fn phase_machine_classifications_are_consistent() {
    use strum::IntoEnumIterator;
    for phase in TicketPhase::iter() {
        let occupied = phase.is_pipeline_occupied();
        let terminal = phase.is_terminal();
        assert!(
            !(occupied && terminal),
            "{phase} both occupied and terminal",
        );
        if occupied {
            assert!(!phase.is_unblocking(), "{phase} occupied but unblocking");
        }
    }
}

#[tokio::test]
async fn run_claim_pipeline_claims_new_work() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let ws = create_test_workspace("/tmp/launch_ws", "launch_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();

    let backlog_id = make_ticket(store, &ws, "Backlog", TicketPhase::Backlog).await;
    let queued_id = make_ticket(store, &ws, "Queued", TicketPhase::Queued).await;

    super::run_claim_pipeline(&ws, &free_folder(&Profile::default()).await).await;

    assert_eq!(
        crate::util::test::expect_ticket_phase(store, &backlog_id).await,
        TicketPhase::Backlog,
    );
    assert_eq!(
        crate::util::test::expect_ticket_phase(store, &queued_id).await,
        TicketPhase::InDevelopment,
    );
}

/// The Manager's board notifications: the ticket header — transition line, separator and the
/// ticket's id, title and new phase — on planning, done and failed only; a bounce warning block
/// with its count on every second return to development (the 2nd, 4th, 6th, 8th and 10th of the
/// shared budget) and on no other bounce; a done that notifies while another ticket is still
/// queued.
#[tokio::test]
async fn every_second_bounce_notifies_manager() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let ws = create_test_workspace("/tmp/bounce_notice_ws", "bounce_notice_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    // Registered up front so the notifications land in a local inbox instead of spawning real
    // Manager turns.
    let mut manager_inbox = crate::agent::message_router::register_agent(
        &crate::address::AgentAddress::manager(&ws.name).id(),
    );

    let interval = i64::try_from(super::BOUNCE_NOTICE_INTERVAL).unwrap();
    let budget = i64::try_from(super::MAX_BOUNCES).unwrap();
    for pre_count in 0..budget {
        let bounced = bounce_once(&ws, pre_count).await;
        assert_eq!(bounced.bounce_count, pre_count + 1);
        assert_eq!(bounced.phase, TicketPhase::InDevelopment);
        let notice = manager_inbox.try_recv().ok();
        if bounced.bounce_count % interval == 0 {
            let job = notice.expect("every second bounce notifies the Manager");
            assert!(
                job.content.contains(&format!(
                    "<bounce-warning ticket=\"{}\" count=\"{}\">",
                    bounced.id, bounced.bounce_count,
                )),
                "bounce warning missing or miscounted:\n{}",
                job.content,
            );
            assert!(
                !job.content.contains("New phase:") && !job.content.contains("Title:"),
                "a bounce notice carries no header:\n{}",
                job.content,
            );
        } else {
            assert!(
                notice.is_none(),
                "bounce {} must not notify the Manager",
                bounced.bounce_count,
            );
        }
    }

    let planning_id = make_ticket(store, &ws, "Planned", TicketPhase::Planning).await;
    let planning = expect_ticket(store, &planning_id).await;
    super::notify_ticket(&super::TransitionCtx::notifying(
        &planning,
        TicketPhase::Analysis,
        TicketPhase::Planning,
        "Analyst",
        crate::Role::Analyst.as_str(),
    ))
    .await;
    let job = manager_inbox
        .try_recv()
        .expect("planning notifies the Manager");
    assert_has_header(&job.content, &planning.id, "Planned", "planning");

    // A done notifies — and names the ticket — even while another ticket is still ticking in the
    // queue.
    let _queued_sibling = make_ticket(store, &ws, "Queued sibling", TicketPhase::Queued).await;
    let done_id = make_ticket(store, &ws, "Finished", TicketPhase::InSanitation).await;
    let done = expect_ticket(store, &done_id).await;
    assert!(
        matches!(
            super::with_comment_and_transition(
                super::TransitionCtx::notifying(
                    &done,
                    TicketPhase::InSanitation,
                    TicketPhase::Done,
                    "Finalize",
                    crate::Role::Sanitation.as_str(),
                ),
                async |_tx| Ok(()),
            )
            .await,
            super::Outcome::Done,
        ),
        "the done transition must be applied",
    );
    let job = manager_inbox
        .try_recv()
        .expect("done notifies the Manager with a queued sibling");
    assert_has_header(&job.content, &done.id, "Finished", "done");

    let failed = bounce_once(&ws, budget).await;
    assert_eq!(failed.phase, TicketPhase::Failed);
    let job = manager_inbox
        .try_recv()
        .expect("the failed transition notifies the Manager");
    assert_has_header(&job.content, &failed.id, "Bounce", "failed");
    assert!(
        job.content.contains("The rework budget was exhausted")
            && job.content.contains(&super::pause_status_sentence(false)),
        "a breaker failure names the exhausted budget and keeps the workspace state:\n{}",
        job.content,
    );
    crate::agent::message_router::unregister_agent(
        &crate::address::AgentAddress::manager(&ws.name).id(),
    );
}

/// Assert the notification opens with the ticket header for `ticket_id`, `title` and `phase` — the
/// transition line and separator, then the three fields, all before the blank line that opens the
/// envelope's body.
fn assert_has_header(content: &str, ticket_id: &str, title: &str, phase: &str) {
    let header = content
        .strip_prefix("<board-notification>\n")
        .and_then(|rest| rest.split("\n\n").next())
        .unwrap_or_else(|| panic!("notification does not open with the envelope:\n{content}"));
    assert!(
        header.contains("\n---\n"),
        "header lacks the separator:\n{content}",
    );
    for expected in [
        format!("\nTicket: {ticket_id}"),
        format!("\nTitle: {title}"),
        format!("\nNew phase: {phase}"),
    ] {
        assert!(
            header.contains(&expected),
            "header lacks '{expected}':\n{content}",
        );
    }
}

async fn bounce_once(ws: &Workspace, bounce_count: i64) -> Ticket {
    let store = crate::pipeline::board::store();
    let id = make_ticket(store, ws, "Bounce", TicketPhase::Verification).await;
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
    store
        .conn
        .execute(
            "UPDATE tickets SET bounce_count = ?1 WHERE id = ?2",
            crate::db::params![bounce_count, id.clone()],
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
    expect_ticket(store, &id).await
}

#[tokio::test]
async fn bounce_to_development_returns_ticket_without_tripping() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let ws = create_test_workspace("/tmp/bounce_ws", "bounce_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    let id = make_ticket(store, &ws, "Bounce", TicketPhase::Verification).await;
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
    assert_eq!(ticket.phase, TicketPhase::InDevelopment);
    assert_eq!(ticket.bounce_count, 1);
    assert!(
        crate::jobs::find_phase_job(
            &crate::session::store().conn,
            &id,
            TicketPhase::Verification
        )
        .await
        .unwrap()
        .is_none(),
        "a non-trip bounce deletes the phase job so the puller re-dispatches",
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

/// An engineer provider failure pauses the workspace and leaves no ticket comment, while its
/// reusable session pin keeps the accumulated session for the next attempt.
#[serial_test::serial(provider, drain)]
#[tokio::test]
async fn engineer_provider_failure_leaves_no_comment_and_keeps_the_session() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let ws = create_test_workspace("/tmp/engineer_failure_ws", "engineer_failure_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    crate::workspace::store()
        .set_paused(&ws.name, false)
        .await
        .unwrap();
    let id = make_ticket(store, &ws, "EngineerFailure", TicketPhase::InDevelopment).await;
    let job_id = crate::generate_id();
    spawn_phase_job(
        &job_id,
        &ws,
        &id,
        TicketPhase::InDevelopment,
        crate::Role::Engineer,
        "implement",
    )
    .await;
    let pin = crate::jobs::session_pin_id(&id, crate::Role::Engineer.as_str());

    {
        let mut fake = crate::util::test::FakeProvider::new();
        for _ in 0..3 {
            fake = fake.err(
                crate::retry::FailureClass::InvalidRequest,
                "provider balance exhausted",
            );
        }
        let _seam = crate::util::test::install_retry_seam(fake);
        super::development::run(
            std::sync::Arc::new(expect_ticket(store, &id).await),
            ws.clone(),
            job_id,
        )
        .await;
    }

    assert_eq!(
        expect_ticket_phase(store, &id).await,
        TicketPhase::InDevelopment,
        "a technical engineer failure must leave the ticket in InDevelopment",
    );
    assert!(
        expect_phase_job(store, &id, TicketPhase::InDevelopment)
            .await
            .is_none(),
        "a technical engineer failure must destroy the phase job",
    );
    assert_workspace_paused(&ws, true).await;
    assert!(
        store.get_comments(&id).await.unwrap().is_empty(),
        "a technical engineer failure must leave no ticket comment",
    );
    assert!(
        crate::session::store().has_content(&pin).await,
        "the engineer session pin must keep its session for the next attempt",
    );
    let notices = recorded_notices(&ws.name).await;
    assert_eq!(
        notices.len(),
        1,
        "the engineer's hard failure records exactly one notice"
    );
    assert_eq!(notices[0].0, "development");
    let crate::pipeline::notice::Cause::Engineer { terms } = &notices[0].1 else {
        panic!("the engineer's death reports its own cause");
    };
    assert!(
        terms.error.contains("provider balance exhausted"),
        "the notice must carry the real cause: {}",
        terms.error,
    );
    assert!(
        notices[0].2,
        "this failure is the one that stopped the workspace"
    );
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

fn fake_failing_participants(count: usize) -> crate::util::test::FakeProvider {
    let mut fake = crate::util::test::FakeProvider::new();
    for _ in 0..count {
        fake = fake
            .ok(r#"{"score":3,"issues":["not done"]}"#)
            .ok(r#"{"score":3,"issues":["not done"]}"#);
    }
    fake
}

/// [`fake_clean_participants`] that also leaves a file in the repository on every call — a
/// participant touching the workspace mid-round, made deterministic. Every call happens after the
/// round read the reviewers' content identity, so the file is exactly the content the code review
/// was never handed.
struct ArtefactLeavingProvider {
    repo: std::path::PathBuf,
    fake: crate::util::test::FakeProvider,
}

#[async_trait::async_trait]
impl crate::Provider for ArtefactLeavingProvider {
    async fn chat_scoped(
        &self,
        request: crate::ChatRequest,
    ) -> Result<crate::ChatResponse, crate::providers::ScopedCallError> {
        std::fs::write(self.repo.join("tester-artefact.txt"), b"left behind\n").unwrap();
        self.fake.chat_scoped(request).await
    }

    async fn warmup(&self) -> anyhow::Result<()> {
        Ok(())
    }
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

async fn age_ticket_past_grace(store: &BoardStore, id: &str) {
    let past = (chrono::Utc::now() - chrono::Duration::seconds(10)).to_rfc3339();
    store
        .conn
        .execute(
            "UPDATE tickets SET created_at = ?1 WHERE id = ?2",
            crate::db::params![past, id.to_string()],
        )
        .await
        .unwrap();
}

fn claim_clock() -> (String, String) {
    let now = crate::db::now();
    let cutoff = (chrono::Utc::now() - BoardStore::BACKLOG_CLAIM_GRACE).to_rfc3339();
    (now, cutoff)
}

/// Probe then claim Backlog→Analysis under a shared clock, asserting the probe decision equals the
/// claim outcome (the differential invariant).
async fn probe_then_claim_backlog(
    store: &BoardStore,
    ws: &Workspace,
    now: String,
    cutoff: &str,
) -> (bool, Option<Ticket>) {
    let probe = store
        .backlog_claim_candidate_exists(&ws.name, cutoff)
        .await
        .unwrap();
    let claimed = store
        .claim_backlog_for_analysis(&ws.name, now, cutoff.to_string())
        .await
        .unwrap();
    assert_eq!(
        probe,
        claimed.is_some(),
        "probe must agree with claim outcome",
    );
    (probe, claimed)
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

#[serial_test::serial(provider, drain)]
#[tokio::test]
async fn full_pipeline_lifecycle_backlog_to_done_with_skip_review_and_dirty_commit() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let (repo_dir, repo_path) = crate::util::test::init_temp_repo();
    let ws = create_test_workspace(repo_path.to_str().unwrap(), "lifecycle_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    let id = make_ticket(store, &ws, "Lifecycle", TicketPhase::Backlog).await;
    age_ticket_past_grace(store, &id).await;
    // Registered up front so the notifications, including the Done one, land in a local inbox
    // instead of spawning real Manager turns.
    let mut manager_inbox = crate::agent::message_router::register_agent(
        &crate::address::AgentAddress::manager(&ws.name).id(),
    );

    super::run_claim_pipeline(&ws, &free_folder(&Profile::default()).await).await;
    assert_eq!(
        expect_ticket_phase(store, &id).await,
        TicketPhase::Analysis,
        "aged backlog ticket must be claimed into Analysis",
    );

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
    {
        let fake = crate::util::test::FakeProvider::new()
            .ok("analyst one")
            .ok(r#"{"issues":[]}"#)
            .ok("analyst two")
            .ok(r#"{"issues":[]}"#);
        let _seam = crate::util::test::install_retry_seam(fake);
        super::analysis::run(
            std::sync::Arc::new(expect_ticket(store, &id).await),
            ws.clone(),
            job_id.clone(),
        )
        .await;
    }
    assert_eq!(expect_ticket_phase(store, &id).await, TicketPhase::Planning);
    assert!(
        expect_phase_job(store, &id, TicketPhase::Analysis)
            .await
            .is_none(),
        "a completed analysis round deletes the phase job",
    );

    store
        .transition_to(
            &id,
            Some(TicketPhase::Planning),
            TicketPhase::Queued,
            "test",
        )
        .await
        .unwrap();
    super::run_claim_pipeline(&ws, &free_folder(&Profile::default()).await).await;
    assert_eq!(
        expect_ticket_phase(store, &id).await,
        TicketPhase::InDevelopment,
    );

    let job_id = crate::generate_id();
    spawn_phase_job(
        &job_id,
        &ws,
        &id,
        TicketPhase::InDevelopment,
        crate::Role::Engineer,
        "implement",
    )
    .await;
    {
        let fake = crate::util::test::FakeProvider::new()
            .ok("implemented the ticket")
            .ok(r#"{"items":["did the thing"],"summary":"done"}"#);
        let _seam = crate::util::test::install_retry_seam(fake);
        super::development::run(
            std::sync::Arc::new(expect_ticket(store, &id).await),
            ws.clone(),
            job_id.clone(),
        )
        .await;
    }
    assert_eq!(
        expect_ticket_phase(store, &id).await,
        TicketPhase::Verification,
    );

    // Record the reviewed base so the reviewer cohort is skipped (content-identical) while the
    // functional tester still runs.
    let head = crate::git::commands::run_git_head(repo_path.as_path())
        .await
        .ok();
    let tree = crate::git::commands::run_git_write_tree(repo_path.as_path())
        .await
        .ok();
    store
        .set_reviewed_base(&id, head.as_deref(), tree.as_deref())
        .await
        .unwrap();

    // Verification: ONE round. The content is identical to the reviewed base, so only the
    // functional tester is dispatched — the reviewers are skipped, the round still advances the
    // ticket, and the consolidated comment records the skipped code review and nothing about the
    // workspace having no project commands.
    let job_id = crate::generate_id();
    spawn_phase_job(
        &job_id,
        &ws,
        &id,
        TicketPhase::Verification,
        crate::Role::Reviewer,
        "verification",
    )
    .await;
    let fake = std::sync::Arc::new(fake_clean_participants(1));
    {
        let _seam = crate::util::test::install_retry_seam_dyn(fake.clone());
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
    );
    assert_eq!(
        fake.request_fingerprints.lock().unwrap().len(),
        2,
        "a skipped code review still runs the one functional tester \
         (one turn + one verdict extraction)",
    );
    let comments = store.get_comments(&id).await.unwrap();
    let round_comment = comments.last().expect("the round must leave its comment");
    assert_eq!(
        round_comment.role, "Verification",
        "the consolidated round comment is authored under the stage name",
    );
    assert!(
        round_comment.content.contains("**Code review skipped**"),
        "the consolidated comment must carry the skipped-code-review note:\n{}",
        round_comment.content,
    );
    assert!(
        round_comment.content.contains("still ran.\n\n"),
        "the note must end with the blank line separating it from the round's \
         own sections:\n{}",
        round_comment.content,
    );
    assert!(
        !round_comment.content.contains("Project commands"),
        "a workspace with no commands configured must say nothing about them:\n{}",
        round_comment.content,
    );

    let base_head = crate::git::commands::run_git_head(repo_path.as_path())
        .await
        .unwrap();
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
    }
    assert_eq!(expect_ticket_phase(store, &id).await, TicketPhase::Done);

    let new_head = crate::git::commands::run_git_head(repo_path.as_path())
        .await
        .unwrap();
    assert_ne!(
        base_head, new_head,
        "a dirty-tree sanitation round must create a new commit",
    );

    // The Done transition announces itself: the header names the ticket and the phase, whether or
    // not the workspace still holds other tickets.
    let mut done_notified = false;
    while let Ok(job) = manager_inbox.try_recv() {
        if job.content.contains("New phase: done\n") {
            assert_has_header(&job.content, &id, "Lifecycle", "done");
            done_notified = true;
        }
    }
    assert!(done_notified, "the Done transition must notify the Manager");

    crate::agent::message_router::unregister_agent(
        &crate::address::AgentAddress::manager(&ws.name).id(),
    );
    drop(repo_dir);
}

/// A verification roster that is not a verification round — no functional tester row — is never
/// resumed as one: the job is dropped so the poller re-creates it and the round re-runs whole, and
/// a clean reviewer verdict in it can never pass the ticket on in place of the functional check.
#[serial_test::serial(provider, drain)]
#[tokio::test]
async fn a_roster_without_a_tester_row_is_not_resumed_as_a_round() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let (repo_dir, repo_path) = crate::util::test::init_temp_repo();
    let ws = create_test_workspace(repo_path.to_str().unwrap(), "roster_shape_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    let id = make_ticket(store, &ws, "RosterShape", TicketPhase::Verification).await;
    let job_id = crate::generate_id();
    spawn_phase_job(
        &job_id,
        &ws,
        &id,
        TicketPhase::Verification,
        crate::Role::Engineer,
        "verification",
    )
    .await;
    // One Done reviewer slot carrying a CLEAN verdict: a round that read this roster back would
    // pass the ticket without running the functional check.
    let reviewer_outcome =
        super::serialize_verdict_outcome(&super::ParallelVerdict::Verdict(crate::Verdict {
            score: 10,
            issues_detected: Vec::new(),
        }));
    let reviewer_id = format!("{job_id}_reviewer_0");
    store
        .conn
        .execute(
            "INSERT INTO agents (job_id, agent_id, kind, idx, status, outcome, task) \
             VALUES (?1, ?2, 'reviewer', 0, 'done', ?3, 'task')",
            crate::db::params![job_id.clone(), reviewer_id, reviewer_outcome],
        )
        .await
        .unwrap();

    super::verification::run(
        std::sync::Arc::new(expect_ticket(store, &id).await),
        ws.clone(),
        job_id.clone(),
    )
    .await;

    assert_eq!(
        expect_ticket_phase(store, &id).await,
        TicketPhase::Verification,
        "a roster without a tester row must never pass the ticket on",
    );
    assert!(
        expect_phase_job(store, &id, TicketPhase::Verification)
            .await
            .is_none(),
        "the unreadable round's job must be dropped so the poller re-creates it",
    );
    assert_workspace_paused(&ws, false).await;
    drop(repo_dir);
}

/// A verification round whose code review actually ran records the ticket's reviewed base — the
/// recording the identical-content skip then fires on — from the content the reviewers were handed,
/// not from the tree the round ended with. The round's size is pinned too: the churn-calibrated
/// reviewers plus the single functional tester.
#[serial_test::serial(provider, drain)]
#[tokio::test]
async fn passed_verification_round_records_the_reviewed_content() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let (repo_dir, repo_path) = crate::util::test::init_temp_repo();
    let ws = create_test_workspace(repo_path.to_str().unwrap(), "reviewed_base_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    // No reviewed base is recorded for the ticket and the tree carries uncommitted work, so the
    // code review runs (never skipped).
    let id = make_ticket(store, &ws, "ReviewedBase", TicketPhase::Verification).await;
    std::fs::write(repo_path.join("a.rs"), b"fn foo() {\n    bar();\n}\n").unwrap();
    // The identity the round must record: the tree as the reviewers are handed it, before any
    // participant runs.
    let (root_head, root_tree) = crate::git::commands::run_git_worktree_identity(&repo_path)
        .await
        .unwrap();

    // Round 1: churn inside the first band in a fresh temp repo → 1 reviewer + the single tester.
    // The provider leaves a file in the repository on every call, i.e. after the round captured the
    // reviewers' content: exactly the "the tester touched the workspace" case the recorded base
    // must not absorb.
    let artefact_fake = std::sync::Arc::new(ArtefactLeavingProvider {
        repo: repo_path.clone(),
        fake: fake_clean_participants(2),
    });
    run_verification_round(store, &ws, &id, artefact_fake.clone()).await;

    assert_eq!(
        expect_ticket_phase(store, &id).await,
        TicketPhase::InSanitation,
    );
    assert_eq!(
        artefact_fake
            .fake
            .request_fingerprints
            .lock()
            .unwrap()
            .len(),
        4,
        "one calibrated reviewer plus the one functional tester, each consuming \
         one turn and one verdict extraction",
    );
    let ticket = expect_ticket(store, &id).await;
    assert_eq!(
        (
            ticket.reviewed_head.as_deref(),
            ticket.reviewed_tree.as_deref()
        ),
        (Some(root_head.as_str()), Some(root_tree.as_str())),
        "a passing round whose code review ran must record the content the \
         reviewers were handed, not the tree the round ended with",
    );
    let (_, artefact_tree) = crate::git::commands::run_git_worktree_identity(&repo_path)
        .await
        .unwrap();
    assert_ne!(
        artefact_tree, root_tree,
        "the round must really have changed the tree, or the assertion above \
         could pass vacuously",
    );
    // Both cohorts' verdicts become ONE comment: the stage's consolidated result, not one comment
    // per participant group.
    let round_comments = ticket
        .comments
        .iter()
        .filter(|c| c.role == "Verification")
        .count();
    assert_eq!(
        round_comments, 1,
        "the merged round must leave exactly one consolidated comment",
    );

    // Round 2 on the same ticket and that artefact-carrying tree: the content is NOT what the
    // reviewers were handed last time, so the code review runs again instead of being skipped for
    // content it never saw. The unstaged file written here is what makes the round's own post-round
    // staging load-bearing: the base recorded below only matches the index at round 3 because `git
    // add -A` put this file into it.
    retry_verification(store, &id).await;
    std::fs::write(repo_path.join("docs.rs"), b"// unstaged\n").unwrap();
    let second_fake = std::sync::Arc::new(fake_clean_participants(2));
    run_verification_round(store, &ws, &id, second_fake.clone()).await;
    let ticket = expect_ticket(store, &id).await;
    assert_eq!(
        second_fake.request_fingerprints.lock().unwrap().len(),
        4,
        "content the reviewers never saw must be reviewed, not skipped",
    );
    assert!(
        !ticket
            .comments
            .last()
            .expect("round 2 leaves its comment")
            .content
            .contains("Code review skipped"),
        "a tree that moved under the reviewers must not be reported as skipped",
    );

    // Round 3: nothing changed since round 2 recorded its base, so the reviewers are skipped and
    // only the functional tester runs — the whole point of recording it, and the part that silently
    // stops working if the recording or the post-round staging goes away.
    retry_verification(store, &id).await;
    let third_fake = std::sync::Arc::new(fake_clean_participants(1));
    run_verification_round(store, &ws, &id, third_fake.clone()).await;
    assert_eq!(
        third_fake.request_fingerprints.lock().unwrap().len(),
        2,
        "identical content is dispatched to the functional tester only \
         (one turn + one verdict extraction)",
    );
    assert!(
        expect_ticket(store, &id)
            .await
            .comments
            .last()
            .expect("round 3 leaves its comment")
            .content
            .contains("Code review skipped"),
        "the skipped code review must still be recorded in the round's comment",
    );

    drop(repo_dir);
}

/// The round's project commands are the round's own work, merged into its ONE result: they run in
/// parallel with the participants, both parts land in the same comment, and either failing sends
/// the ticket back exactly once — a failed command is ONE bounce, never two.

#[serial_test::serial(provider, drain)]
#[tokio::test]
async fn verification_round_merges_the_project_commands_into_one_result() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let (repo_dir, repo_path) = crate::util::test::init_temp_repo();
    let ws = create_test_workspace(repo_path.to_str().unwrap(), "merged_commands_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    // Two commands in execution order: the first passes, the second fails — the run must stop at
    // it.
    crate::workspace::store()
        .set_diagnostics(
            &ws.name,
            &crate::DiagnosticsCommands {
                format: Some("exit 0".into()),
                unit_test: Some("exit 1".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let id = make_ticket(store, &ws, "MergedCommands", TicketPhase::Verification).await;

    // One reviewer + the single tester, all clean: the round fails on the project commands alone.
    let fake = std::sync::Arc::new(fake_clean_participants(2));
    run_verification_round(store, &ws, &id, fake.clone()).await;

    let ticket = expect_ticket(store, &id).await;
    assert_eq!(
        ticket.phase,
        TicketPhase::InDevelopment,
        "a failing project command must send the ticket back to development",
    );
    assert_eq!(
        ticket.bounce_count, 1,
        "a part of the round failing is ONE bounce, never two",
    );
    let comments = store.get_comments(&id).await.unwrap();
    let comment = comments.last().expect("the round must leave its comment");
    assert!(
        comment.content.contains("**Project commands**"),
        "the round comment must record the commands' own result:\n{}",
        comment.content,
    );
    assert!(
        comment.content.contains("format (`exit 0`): PASSED"),
        "the passing command must be recorded as passed:\n{}",
        comment.content,
    );
    assert!(
        comment.content.contains("unit-test (`exit 1`): FAILED"),
        "the failing command must be recorded as failed:\n{}",
        comment.content,
    );
    assert!(
        comment
            .content
            .contains("❌ Project commands failed at `unit-test`"),
        "the footer must name the command the run stopped at:\n{}",
        comment.content,
    );
    assert!(
        comment.content.contains("### Summary"),
        "the participants' verdict is the same comment's other half:\n{}",
        comment.content,
    );
    assert!(
        fake.request_messages
            .lock()
            .unwrap()
            .iter()
            .any(|m| m.contains("unit-test: `exit 1`")),
        "the round's command list must be part of the participants' brief",
    );

    // A passing command set does not save a failing verdict: flip the commands to all-passing, move
    // the ticket back, and run a second round with sub-threshold participants.
    crate::workspace::store()
        .set_diagnostics(
            &ws.name,
            &crate::DiagnosticsCommands {
                format: Some("exit 0".into()),
                unit_test: Some("exit 0".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    store
        .transition_to(
            &id,
            Some(TicketPhase::InDevelopment),
            TicketPhase::Verification,
            "test",
        )
        .await
        .unwrap();
    run_verification_round(
        store,
        &ws,
        &id,
        std::sync::Arc::new(fake_failing_participants(2)),
    )
    .await;
    let ticket = expect_ticket(store, &id).await;
    assert_eq!(
        ticket.bounce_count, 2,
        "a passing command set must not save a sub-threshold verdict",
    );
    let comments = store.get_comments(&id).await.unwrap();
    let comment = comments.last().expect("round 2 leaves its comment");
    assert!(
        comment.content.contains("✅ All project commands passed"),
        "a passing command set must be recorded as passed:\n{}",
        comment.content,
    );
    assert!(
        comment.content.contains("not done"),
        "the participants' issues belong in the same comment:\n{}",
        comment.content,
    );

    drop(repo_dir);
}

/// A round on a reviewerless workspace says nothing about the code review: the profile's own
/// configuration is not the change under review. The tester's issue is still reported, and the
/// grouping pass stays skipped — the round's single participant, not a missing note, decides that.
#[serial_test::serial(provider, drain)]
#[tokio::test]
async fn a_reviewerless_round_says_nothing_about_the_code_review() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let (repo_dir, repo_path) = crate::util::test::init_temp_repo();
    let mut ws = create_test_workspace(repo_path.to_str().unwrap(), "reviewerless_round_ws").await;
    ws.profile = Some(r#"{"roles":{"reviewer":"none"}}"#.to_string());
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    let id = make_ticket(store, &ws, "Reviewerless", TicketPhase::Verification).await;

    let fake = std::sync::Arc::new(fake_failing_participants(1));
    run_verification_round(store, &ws, &id, fake.clone()).await;

    assert_eq!(
        fake.request_fingerprints.lock().unwrap().len(),
        2,
        "the tester alone runs (one turn + one verdict extraction), and a round with no code \
         review is single-participant, so the grouping pass is not called",
    );
    let comments = store.get_comments(&id).await.unwrap();
    let comment = comments.last().expect("the round must leave its comment");
    assert!(
        !comment.content.to_lowercase().contains("review"),
        "a round with no reviewer staffed must say nothing about the code review:\n{}",
        comment.content,
    );
    assert!(
        !comment.content.contains("Project commands"),
        "a workspace with no commands configured must say nothing about them:\n{}",
        comment.content,
    );
    assert!(
        comment.content.contains("not done"),
        "the tester's issue is still the round's report:\n{}",
        comment.content,
    );

    drop(repo_dir);
}

async fn retry_verification(store: &crate::pipeline::board::BoardStore, ticket_id: &str) {
    store
        .transition_to(
            ticket_id,
            Some(TicketPhase::InSanitation),
            TicketPhase::Verification,
            "test",
        )
        .await
        .unwrap();
}

async fn run_verification_round(
    store: &crate::pipeline::board::BoardStore,
    ws: &Workspace,
    ticket_id: &str,
    provider: std::sync::Arc<dyn crate::Provider>,
) {
    let job_id = crate::generate_id();
    spawn_phase_job(
        &job_id,
        ws,
        ticket_id,
        TicketPhase::Verification,
        crate::Role::Reviewer,
        "verification",
    )
    .await;
    let _seam = crate::util::test::install_retry_seam_dyn(provider);
    super::verification::run(
        std::sync::Arc::new(expect_ticket(store, ticket_id).await),
        ws.clone(),
        job_id,
    )
    .await;
}

#[serial_test::serial(provider, drain)]
#[tokio::test]
async fn analysis_escalation_and_blocker_verification() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let ws = create_test_workspace("/tmp/escalation_ws", "escalation_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    let id = make_ticket(store, &ws, "Escalation", TicketPhase::Analysis).await;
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

    {
        // 2 base analysts: BOTH flag the SAME blocker (grade=blocker). The base consolidation
        // groups both blocker findings; the escalation then runs the blocker-verification cohort,
        // which grades the blocker (enrichment-only: one sees it as a risk/edge-case, the other as
        // a main-path blocker).
        let fake = crate::util::test::FakeProvider::new()
            .ok("analyst one")
            .ok(r#"{"issues":[{"text":"missing error handling","grade":"blocker"}]}"#)
            .ok("analyst two")
            .ok(r#"{"issues":[{"text":"missing error handling","grade":"blocker"}]}"#)
            .ok(r#"{"summary":"both analysts flag missing error handling.","groups":[{"heading":"Missing error handling","contradiction":false,"members":[{"id":0},{"id":1}]}],"ungrouped":[]}"#)
            .ok("verifier one")
            .ok(r#"{"verdicts":[{"index":0,"kind":"risk_edge_case","severity":"medium","impact":"delays onboarding","reasoning":"present but not blocking"}]}"#)
            .ok("verifier two")
            .ok(r#"{"verdicts":[{"index":0,"kind":"main_path_blocker","severity":"high","impact":"blocks the main path","reasoning":"core requirement"}]}"#);
        let _seam = crate::util::test::install_retry_seam(fake);
        super::analysis::run(
            std::sync::Arc::new(expect_ticket(store, &id).await),
            ws.clone(),
            job_id.clone(),
        )
        .await;
    }

    assert_eq!(
        expect_ticket_phase(store, &id).await,
        TicketPhase::Planning,
        "escalation round must still advance to Planning (fail-open)",
    );
    assert!(
        expect_phase_job(store, &id, TicketPhase::Analysis)
            .await
            .is_none(),
    );
    let comments = store.get_comments(&id).await.unwrap();
    let analysis_comment = comments
        .iter()
        .find(|c| c.role == "Analysis")
        .expect("an analysis joint comment must exist");
    assert!(
        analysis_comment.content.contains("Blocker verification"),
        "the joint comment must record the blocker-verification round",
    );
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

/// Slot-resume across the escalation boundary: a base round that already appended its
/// blocker-verification slots is resumed by reconstructing the done escalation slot and re-running
/// only the not-Done one, without re-appending (so no duplicate-idx escalation rows accumulate).
#[serial_test::serial(provider, drain)]
#[tokio::test]
async fn analysis_resume_across_escalation_reuses_done_and_reruns_not_done() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let ws = create_test_workspace("/tmp/resume_escalation_ws", "resume_escalation_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    let id = make_ticket(store, &ws, "ResumeEscalation", TicketPhase::Analysis).await;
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

    let conn = &crate::session::store().conn;
    // Base cohort (idx 0-1, kind Analyst): one analyst flags a blocker (grade=blocker), the other
    // passes clean — Done, so both are reconstructed. Escalation cohort (idx 2-3, kind
    // BlockerVerifier): idx 2 already graded the blocker (Done); idx 3 was interrupted (Failed) and
    // must be re-run. The escalation task bakes the blocker list (marker + numbered line) so the
    // resume can re-derive the entries from the stored task; the base rows carry a plain base task.
    let blocker_verdict = super::serialize_verdict_outcome(&super::ParallelVerdict::Analysis(
        crate::AnalysisVerdict {
            issues_detected: vec![crate::AnalysisIssue {
                text: "missing error handling".to_string(),
                grade: crate::IssueGrade::Blocker,
            }],
        },
    ));
    let clean_verdict = super::serialize_verdict_outcome(&super::ParallelVerdict::Analysis(
        crate::AnalysisVerdict {
            issues_detected: Vec::new(),
        },
    ));
    let grade_outcome = super::serialize_verdict_outcome(
        &super::ParallelVerdict::BlockerVerification(crate::BlockerVerificationVerdict {
            verdicts: vec![crate::BlockerVerificationItem {
                index: 0,
                kind: crate::BlockerKind::RiskEdgeCase,
                severity: crate::BlockerSeverity::Low,
                impact: "handled".to_string(),
                reasoning: "handled".to_string(),
            }],
        }),
    );
    let fail_outcome =
        super::serialize_verdict_outcome(&super::ParallelVerdict::NoResponse("interrupted".into()));
    let escalation_task = "The list below is indexed from 0 — report the outcome for each blocker \
         using the matching index.\n\nBlocker list:\n0. missing error handling";
    let base_task = "Base analysis: review the ticket and report graded issues.";
    let seeds = [
        (
            0_i64,
            crate::jobs::AgentKind::Analyst,
            crate::outcome::Outcome::Done,
            Some(blocker_verdict.as_str()),
            base_task,
        ),
        (
            1_i64,
            crate::jobs::AgentKind::Analyst,
            crate::outcome::Outcome::Done,
            Some(clean_verdict.as_str()),
            base_task,
        ),
        (
            2_i64,
            crate::jobs::AgentKind::BlockerVerifier,
            crate::outcome::Outcome::Done,
            Some(grade_outcome.as_str()),
            escalation_task,
        ),
        (
            3_i64,
            crate::jobs::AgentKind::BlockerVerifier,
            crate::outcome::Outcome::Failed,
            Some(fail_outcome.as_str()),
            escalation_task,
        ),
    ];
    for (idx, kind, status, outcome, task) in seeds {
        let agent_id = format!("ticket_{id}_{idx}_resume_escalation_analyst");
        conn.execute(
            crate::jobs::AGENT_INSERT_SQL,
            crate::jobs::agent_params(&job_id, &agent_id, kind, Some(idx), task, None),
        )
        .await
        .unwrap();
        crate::jobs::write_agent_outcome(conn, &job_id, &agent_id, status, outcome)
            .await
            .unwrap();
    }

    {
        // Only the not-Done escalation slot (idx 3) is re-run: turn + verdict extraction. The
        // joint-comment synthesis falls back on the `{}` scripted responses (base verdicts carry
        // issues, so it is not clean).
        let fake = crate::util::test::FakeProvider::new()
            .ok("verifier one")
            .ok(r#"{"verdicts":[{"index":0,"kind":"risk_edge_case","severity":"low","impact":"handled","reasoning":"handled"}]}"#)
            .ok("{}")
            .ok("{}")
            .ok("{}");
        let fake = std::sync::Arc::new(fake);
        let _seam = crate::util::test::install_retry_seam_dyn(fake);
        super::analysis::run(
            std::sync::Arc::new(expect_ticket(store, &id).await),
            ws.clone(),
            job_id.clone(),
        )
        .await;
    }

    assert_eq!(
        expect_ticket_phase(store, &id).await,
        TicketPhase::Planning,
        "a resumed escalation round must still advance to Planning (fail-open)",
    );
    assert!(
        expect_phase_job(store, &id, TicketPhase::Analysis)
            .await
            .is_none(),
    );
    let comments = store.get_comments(&id).await.unwrap();
    let analysis_comment = comments
        .iter()
        .find(|c| c.role == "Analysis")
        .expect("an analysis joint comment must exist");
    assert!(
        analysis_comment.content.contains("Blocker verification"),
        "the joint comment must record the resumed blocker-verification round",
    );
}

/// A roster written by a wider (three-analyst) build is never resumed as an analysis round: the
/// phase job is dropped so the poller re-creates it and the round re-runs whole — no slot is
/// dispatched off a roster whose cohorts cannot be read back by label, and no verdict is lost at a
/// guessed cohort boundary.
#[serial_test::serial(provider, drain)]
#[tokio::test]
async fn legacy_wider_analysis_roster_is_never_resumed() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let ws = create_test_workspace("/tmp/legacy_analysis_ws", "legacy_analysis_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    let id = make_ticket(store, &ws, "LegacyAnalysis", TicketPhase::Analysis).await;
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

    // A legacy base round: three Analyst rows, all Done with stored outcomes.
    let conn = &crate::session::store().conn;
    let clean_verdict = super::serialize_verdict_outcome(&super::ParallelVerdict::Analysis(
        crate::AnalysisVerdict {
            issues_detected: Vec::new(),
        },
    ));
    for idx in 0_i64..3 {
        let agent_id = format!("ticket_{id}_{idx}_legacy_analyst");
        conn.execute(
            crate::jobs::AGENT_INSERT_SQL,
            crate::jobs::agent_params(
                &job_id,
                &agent_id,
                crate::jobs::AgentKind::Analyst,
                Some(idx),
                &format!("legacy task {idx}"),
                None,
            ),
        )
        .await
        .unwrap();
        crate::jobs::write_agent_outcome(
            conn,
            &job_id,
            &agent_id,
            crate::outcome::Outcome::Done,
            Some(clean_verdict.as_str()),
        )
        .await
        .unwrap();
    }

    let fake = std::sync::Arc::new(crate::util::test::FakeProvider::new());
    {
        let _seam = crate::util::test::install_retry_seam_dyn(fake.clone());
        super::analysis::run(
            std::sync::Arc::new(expect_ticket(store, &id).await),
            ws.clone(),
            job_id.clone(),
        )
        .await;
    }

    assert!(
        expect_phase_job(store, &id, TicketPhase::Analysis)
            .await
            .is_none(),
        "an unreadable roster must be dropped so the poller re-drives the round",
    );
    assert_eq!(
        expect_ticket_phase(store, &id).await,
        TicketPhase::Analysis,
        "the ticket must stay in Analysis for the re-driven round",
    );
    let comments = store.get_comments(&id).await.unwrap();
    assert!(
        !comments.iter().any(|c| c.role == "Analysis"),
        "no round comment may be posted from an unreadable roster",
    );
    assert!(
        fake.request_fingerprints.lock().unwrap().is_empty(),
        "an unreadable roster must dispatch no agent",
    );
}

#[test]
fn blocker_verification_merge_reduces_two_verifiers_to_one_outcome() {
    let entries = vec![super::analysis::EscalationEntry {
        text: "missing error handling".to_string(),
    }];
    let v1 = crate::BlockerVerificationVerdict {
        verdicts: vec![crate::BlockerVerificationItem {
            index: 0,
            kind: crate::BlockerKind::RiskEdgeCase,
            severity: crate::BlockerSeverity::Medium,
            impact: "delays onboarding".to_string(),
            reasoning: "present but not blocking".to_string(),
        }],
    };
    let v2 = crate::BlockerVerificationVerdict {
        verdicts: vec![crate::BlockerVerificationItem {
            index: 0,
            kind: crate::BlockerKind::MainPathBlocker,
            severity: crate::BlockerSeverity::High,
            impact: "blocks the main path".to_string(),
            reasoning: "core requirement".to_string(),
        }],
    };
    let resolved = super::analysis::apply_blocker_verification(&entries, &[&v1, &v2]);
    assert_eq!(resolved.len(), 1);
    let r = &resolved[0];
    assert_eq!(r.text, "missing error handling");
    assert_eq!(r.kind, crate::BlockerKind::MainPathBlocker);
    assert_eq!(r.severity, crate::BlockerSeverity::High);
    assert_eq!(r.impact, "delays onboarding — blocks the main path");
    assert_eq!(r.reasoning, "present but not blocking — core requirement");
}

/// The reviewer-count churn bands and P0 floor are product behavior; the merged stage's functional
/// tester count is a single tester. These are asserted deterministically without an agent round
/// (real churn is measured for at least one band).

#[serial_test::serial(provider, drain)]
#[tokio::test]
async fn verification_dynamic_count_calibration() {
    use crate::pipeline::verdict::{
        DEFAULT_REVIEW_COUNT_HIGH_CHURN, DEFAULT_REVIEW_COUNT_LOW_CHURN, MAX_REVIEWERS,
        review_agent_count, review_base_from_signals,
    };
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let (repo_dir, repo_path) = crate::util::test::init_temp_repo();
    let ws = create_test_workspace(repo_path.to_str().unwrap(), "calib_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    let id = make_ticket(store, &ws, "Calib", TicketPhase::Verification).await;

    let (low, high) = (
        DEFAULT_REVIEW_COUNT_LOW_CHURN,
        DEFAULT_REVIEW_COUNT_HIGH_CHURN,
    );
    // The calibration spec: up to and including 500 changed lines → 1 reviewer, 501–2999 → 2, 3000+
    // → the ceiling of 3.
    assert_eq!(low, 500);
    assert_eq!(high, 3000);
    assert_eq!(review_base_from_signals(0, low, high), 1);
    assert_eq!(review_base_from_signals(500, low, high), 1);
    assert_eq!(review_base_from_signals(501, low, high), 2);
    assert_eq!(review_base_from_signals(2999, low, high), 2);
    assert_eq!(review_base_from_signals(3000, low, high), MAX_REVIEWERS);
    // Priority floor: priority-0 tickets never drop below 2 reviewers, and the floor can never push
    // a count past the ceiling.
    assert_eq!(review_agent_count(1, 0), 2);
    assert_eq!(review_agent_count(2, 0), 2);
    assert_eq!(review_agent_count(MAX_REVIEWERS, 0), 3);
    assert_eq!(review_agent_count(1, 5), 1);

    // `compute_reviewer_count` reads real working-tree churn: a 3000+-line untracked file yields
    // the top band (the ceiling).
    std::fs::write(repo_path.join("big.txt"), "x\n".repeat(3000)).unwrap();
    let ticket = expect_ticket(store, &id).await;
    let count =
        crate::pipeline::verification::compute_reviewer_count(&ticket, repo_path.as_path()).await;
    assert_eq!(count, 3, "churn >= 3000 must calibrate to 3 reviewers");

    // A clean verification round advances the ticket → InSanitation. The workspace below is not a
    // git repo, so the churn cannot be measured and the reviewer base falls back to the ceiling
    // (3): the round is 3 reviewers + the single tester (8 responses). The skip never fires here
    // (no recorded base), so this also pins that the tester is always dispatched.
    drop(repo_dir);
    let ws2 = create_test_workspace("/tmp/qa_calib_ws", "qa_calib_ws").await;
    crate::workspace::store()
        .set_status(&ws2.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    let qa_id = make_ticket(store, &ws2, "QaCalib", TicketPhase::Verification).await;
    let job_id = crate::generate_id();
    spawn_phase_job(
        &job_id,
        &ws2,
        &qa_id,
        TicketPhase::Verification,
        crate::Role::Qa,
        "verification",
    )
    .await;
    {
        let fake = fake_clean_participants(4);
        let _seam = crate::util::test::install_retry_seam(fake);
        super::verification::run(
            std::sync::Arc::new(expect_ticket(store, &qa_id).await),
            ws2.clone(),
            job_id.clone(),
        )
        .await;
    }
    assert_eq!(
        expect_ticket_phase(store, &qa_id).await,
        TicketPhase::InSanitation
    );
}

/// Every direction of a cohort must reach a slot at every possible cohort size: the directions are
/// shared out, never truncated, so a round can never leave a direction unhanded. The reviewer
/// directions are the product's three, and a reviewer cohort that covers them takes exactly one
/// each. The analysis base cohort is dispatched at its fixed width, and a narrower panel must never
/// silently drop an angle.
#[test]
fn cohort_directions_are_all_handed_out_at_every_cohort_size() {
    use crate::pipeline::verdict::MAX_REVIEWERS;

    let reviews = crate::prompt::load_prompt_sections("review_angles.md");
    assert_eq!(reviews.len(), 3);
    for count in 1..=MAX_REVIEWERS {
        let tasks: Vec<String> = (0..count)
            .map(|k| super::agent_slot_task("PROMPT", &reviews, count, k))
            .collect();
        for direction in &reviews {
            assert!(
                tasks.iter().any(|task| task.contains(direction.as_str())),
                "a cohort of {count} must hand out every direction",
            );
        }
    }
    assert_eq!(
        (0..reviews.len())
            .map(|k| super::agent_slot_task("PROMPT", &reviews, reviews.len(), k))
            .collect::<Vec<_>>(),
        reviews
            .iter()
            .map(|direction| format!("PROMPT\n\n{direction}"))
            .collect::<Vec<_>>(),
        "three reviewers get exactly one direction each",
    );
    let qa = crate::prompt::load_prompt_sections("qa_angles.md");
    assert_eq!(
        super::agent_slot_task("PROMPT", &qa, 1, 0),
        format!("PROMPT\n\n{}", qa.join("\n\n")),
        "the lone functional tester keeps every one of its directions",
    );
    assert_eq!(super::agent_slot_task("PROMPT", &[], 2, 1), "PROMPT");
    let angles = crate::prompt::load_prompt_sections("analyze/ticket_angles.md");
    let base = super::analysis::base_slots("ticket-1", "analyst", "PROMPT");
    assert_eq!(base.len(), 2, "the base cohort is dispatched at its width");
    for angle in &angles {
        assert!(
            base.iter().any(|slot| slot.task.contains(angle.as_str())),
            "the analysis base cohort must hand out every angle",
        );
    }
}

/// When a ticket's bounce budget is exhausted the verification round trips it to Failed (terminal),
/// the phase job is deleted, Queued siblings are drained to Planning, and the workspace is NOT
/// paused (a bounce is not a technical failure).

#[serial_test::serial(provider, drain)]
#[tokio::test]
async fn bounce_breaker_fails_terminal_and_drains_queued_without_pausing() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let (repo_dir, repo_path) = crate::util::test::init_temp_repo();
    let ws = create_test_workspace(repo_path.to_str().unwrap(), "bounce_trip_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    let id = make_ticket(store, &ws, "Trip", TicketPhase::Verification).await;
    let sibling = make_ticket(store, &ws, "Sibling", TicketPhase::Queued).await;

    store
        .conn
        .execute(
            "UPDATE tickets SET bounce_count = ?1 WHERE id = ?2",
            crate::db::params![10i64, id.clone()],
        )
        .await
        .unwrap();

    let job_id = crate::generate_id();
    spawn_phase_job(
        &job_id,
        &ws,
        &id,
        TicketPhase::Verification,
        crate::Role::Reviewer,
        "verification",
    )
    .await;

    {
        // Zero-change repo → reviewer count 1 → the full merged round (one reviewer + the single
        // functional tester) returns sub-threshold verdicts and trips the breaker (each participant
        // consumes an agent-turn + an extraction). Every scripted response is that same
        // sub-threshold verdict, so whichever of the two concurrently dispatched participants pops
        // which one, the round bounces: a turn reads it as the assistant's message and the
        // extraction that follows reads it as the verdict.
        let fake = crate::util::test::FakeProvider::new()
            .ok(r#"{"score":5,"issues":["bug: x"]}"#)
            .ok(r#"{"score":5,"issues":["bug: x"]}"#)
            .ok(r#"{"score":5,"issues":["bug: x"]}"#)
            .ok(r#"{"score":5,"issues":["bug: x"]}"#);
        let _seam = crate::util::test::install_retry_seam(fake);
        super::verification::run(
            std::sync::Arc::new(expect_ticket(store, &id).await),
            ws.clone(),
            job_id.clone(),
        )
        .await;
    }

    let ticket = expect_ticket(store, &id).await;
    assert_eq!(ticket.phase, TicketPhase::Failed);
    assert_eq!(
        ticket.bounce_count, 10,
        "terminal trip must not consume further bounce budget"
    );
    assert!(
        expect_phase_job(store, &id, TicketPhase::Verification)
            .await
            .is_none(),
    );
    assert_eq!(
        expect_ticket_phase(store, &sibling).await,
        TicketPhase::Planning,
        "breaker trip must drain Queued siblings to Planning",
    );
    assert_workspace_paused(&ws, false).await;

    drop(repo_dir);
}

/// A hard technical failure (no usable output) resets the attempt: the phase job is destroyed, the
/// workspace pause policy is honoured by phase, and the puller re-creates a fresh job. The engineer
/// session pin survives the round job's deletion so the accumulated session is preserved across
/// resets.

#[serial_test::serial(provider, drain)]
#[tokio::test]
async fn reset_round_cleanup_puller_recreates_job_and_engineer_session_stable() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let ws = create_test_workspace("/tmp/reset_round_ws", "reset_round_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();

    let aid = make_ticket(store, &ws, "HardAnalysis", TicketPhase::Analysis).await;
    let ajob = crate::generate_id();
    spawn_phase_job(
        &ajob,
        &ws,
        &aid,
        TicketPhase::Analysis,
        crate::Role::Analyst,
        "analysis",
    )
    .await;
    {
        // Every analyst turn + every extraction attempt fails to produce a verdict →
        // `extracted_count == 0` → reset for a fresh attempt.
        let fake = crate::util::test::FakeProvider::new()
            .ok("not json")
            .ok("not json")
            .ok("not json")
            .ok("not json")
            .ok("not json")
            .ok("not json")
            .ok("not json")
            .ok("not json");
        let _seam = crate::util::test::install_retry_seam(fake);
        super::analysis::run(
            std::sync::Arc::new(expect_ticket(store, &aid).await),
            ws.clone(),
            ajob.clone(),
        )
        .await;
    }
    assert_eq!(
        expect_ticket_phase(store, &aid).await,
        TicketPhase::Analysis,
        "a hard analysis failure must stay in Analysis",
    );
    assert!(
        expect_phase_job(store, &aid, TicketPhase::Analysis)
            .await
            .is_none(),
        "a hard analysis failure must destroy the phase job",
    );
    assert_workspace_paused(&ws, false).await;
    {
        let comments = store.get_comments(&aid).await.unwrap();
        assert!(
            comments.is_empty(),
            "a hard analysis failure must leave no ticket comment",
        );
    }

    {
        let fake = fake_clean_participants(3);
        let _seam = crate::util::test::install_retry_seam(fake);
        super::dispatch_working_phases(&ws, &free_folder(&Profile::default()).await).await;
        assert!(
            expect_phase_job(store, &aid, TicketPhase::Analysis)
                .await
                .is_some(),
            "the puller must re-create a fresh Analysis job after a reset",
        );
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                if expect_ticket_phase(store, &aid).await == TicketPhase::Planning
                    && expect_phase_job(store, &aid, TicketPhase::Analysis)
                        .await
                        .is_none()
                {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the re-created analysis round must re-drive to Planning");
    }

    let eid = make_ticket(store, &ws, "HardDev", TicketPhase::InDevelopment).await;
    let ejob = crate::generate_id();
    spawn_phase_job(
        &ejob,
        &ws,
        &eid,
        TicketPhase::InDevelopment,
        crate::Role::Engineer,
        "dev",
    )
    .await;
    let pin_id = crate::jobs::session_pin_id(&eid, crate::Role::Engineer.as_str());
    // Seed the engineer's stable session anchor; a hard-failure reset must preserve it across the
    // round job's deletion.
    crate::jobs::upsert_session_pin(
        &crate::session::store().conn,
        &eid,
        "implement",
        crate::outcome::Outcome::Running,
        crate::jobs::AgentKind::Engineer,
        crate::Role::Engineer.as_str(),
        None,
    )
    .await
    .unwrap();
    super::reset_phase_attempt(
        &expect_ticket(store, &eid).await,
        TicketPhase::InDevelopment,
        &ejob,
        None,
    )
    .await;
    assert_eq!(
        expect_ticket_phase(store, &eid).await,
        TicketPhase::InDevelopment,
        "an engineer hard failure must leave the ticket in InDevelopment",
    );
    assert!(
        expect_phase_job(store, &eid, TicketPhase::InDevelopment)
            .await
            .is_none(),
    );
    assert_workspace_paused(&ws, true).await;
    let pin_row = crate::session::store()
        .conn
        .query_optional(
            "SELECT 1 FROM agents WHERE agent_id = ?1 AND job_id IS NULL",
            crate::db::params![pin_id.clone()],
            |_| Ok::<_, std::convert::Infallible>(()),
        )
        .await
        .unwrap();
    assert!(
        pin_row.is_some(),
        "the engineer session pin must survive the round job's deletion",
    );

    // Resume, as production does: the poll gate serves only an unpaused, ready workspace (the step
    // below is driven directly here).
    crate::workspace::store()
        .set_paused(&ws.name, false)
        .await
        .unwrap();
    {
        let fake = crate::util::test::FakeProvider::new()
            .ok("implemented")
            .ok(r#"{"items":["done"],"summary":"ok"}"#);
        let _seam = crate::util::test::install_retry_seam(fake);
        super::dispatch_working_phases(&ws, &free_folder(&Profile::default()).await).await;
        assert!(
            expect_phase_job(store, &eid, TicketPhase::InDevelopment)
                .await
                .is_some(),
            "the puller must re-create a fresh InDevelopment job after a reset",
        );
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                if expect_ticket_phase(store, &eid).await == TicketPhase::Verification
                    && expect_phase_job(store, &eid, TicketPhase::InDevelopment)
                        .await
                        .is_none()
                {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the re-created development body must re-drive to Verification");
    }
}

/// A verification round whose participant requests fail technically resets the attempt: the phase
/// job is destroyed, the workspace is frozen, and the ticket carries no comment — the failure is
/// logged, not commented.
#[serial_test::serial(provider, drain)]
#[tokio::test]
async fn verification_provider_failure_leaves_no_comment_and_resets() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let (repo_dir, repo_path) = crate::util::test::init_temp_repo();
    let ws = create_test_workspace(repo_path.to_str().unwrap(), "verification_failure_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    let id = make_ticket(store, &ws, "VerificationFailure", TicketPhase::Verification).await;

    // Every participant request fails with an exhausted-balance error; the script covers the
    // reviewer cohort, the tester and any retry.
    let mut fake = crate::util::test::FakeProvider::new();
    for _ in 0..20 {
        fake = fake.err(
            crate::retry::FailureClass::InvalidRequest,
            "provider balance exhausted",
        );
    }
    run_verification_round(store, &ws, &id, std::sync::Arc::new(fake)).await;

    assert_eq!(
        expect_ticket_phase(store, &id).await,
        TicketPhase::Verification,
        "a technical participant failure must not move the ticket",
    );
    assert!(
        expect_phase_job(store, &id, TicketPhase::Verification)
            .await
            .is_none(),
        "a technical participant failure must destroy the phase job",
    );
    assert_workspace_paused(&ws, true).await;
    let comments = store.get_comments(&id).await.unwrap();
    assert!(
        comments.is_empty(),
        "a technical participant failure must leave no ticket comment",
    );

    // One stage death, one notice — naming every participant that failed, with the product's own
    // terms for the failure and the pause it caused.
    let notices = recorded_notices(&ws.name).await;
    assert_eq!(notices.len(), 1, "one death is one notice");
    assert_eq!(notices[0].0, "verification");
    let crate::pipeline::notice::Cause::Participants(participants) = &notices[0].1 else {
        panic!("a technical participant failure names the participants");
    };
    let labels: Vec<&str> = participants
        .iter()
        .map(|participant| participant.label.as_str())
        .collect();
    assert_eq!(
        labels,
        ["code reviewer 1", "functional tester"],
        "the notice must name every failed participant",
    );
    for participant in participants {
        assert!(
            participant
                .terms
                .error
                .contains("provider balance exhausted"),
            "the notice must carry the real cause: {}",
            participant.terms.error,
        );
        assert_eq!(participant.terms.class.as_deref(), Some("invalid_request"));
        assert_eq!(participant.terms.attempts, Some(1));
    }
    assert!(
        notices[0].2,
        "this failure is the one that stopped the workspace"
    );

    drop(repo_dir);
}

#[serial_test::serial(provider, drain)]
#[tokio::test]
async fn analysis_hard_failure_cleanup_stays_in_phase_no_pause() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let ws = create_test_workspace("/tmp/hard_analysis_ws", "hard_analysis_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    let id = make_ticket(store, &ws, "HardAnalysis", TicketPhase::Analysis).await;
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

    let before = expect_ticket(store, &id).await;
    {
        // Every analyst turn + every extraction attempt fails to produce a verdict → no usable
        // output → reset for a fresh attempt.
        let fake = crate::util::test::FakeProvider::new()
            .ok("not json")
            .ok("not json")
            .ok("not json")
            .ok("not json")
            .ok("not json")
            .ok("not json")
            .ok("not json")
            .ok("not json");
        let _seam = crate::util::test::install_retry_seam(fake);
        super::analysis::run(
            std::sync::Arc::new(expect_ticket(store, &id).await),
            ws.clone(),
            job_id.clone(),
        )
        .await;
    }

    let after = expect_ticket(store, &id).await;
    assert_eq!(
        after.phase,
        TicketPhase::Analysis,
        "ticket must stay in Analysis"
    );
    assert!(
        expect_phase_job(store, &id, TicketPhase::Analysis)
            .await
            .is_none(),
    );
    assert_workspace_paused(&ws, false).await;
    assert_eq!(
        after.bounce_count, before.bounce_count,
        "a hard analysis failure must not consume bounce budget",
    );
    let comments = store.get_comments(&id).await.unwrap();
    assert!(
        comments.is_empty(),
        "a hard analysis failure must leave no ticket comment",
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

/// A round dispatched onto an already-paused workspace stops before its first model call and keeps
/// its phase job for the unpause re-drive: the freeze is read live at the round's own start, so it
/// reaches a writer the registry's sweep never saw, and the round is never classified as a death.
#[serial_test::serial(provider, drain)]
#[tokio::test]
async fn a_round_dispatched_onto_a_paused_workspace_stops_before_it_runs() {
    let _guard = STORE_LOCK.lock().await;
    // The freeze is read at the round's own start, so the followers would wait out the whole
    // production stagger bound before it could reach them. A short one keeps the round's shape.
    let _stagger = crate::util::test::stagger_wait(std::time::Duration::from_millis(50));
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let ws = create_test_workspace("/tmp/freeze_while_paused_ws", "freeze_while_paused_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    // Paused before the round is dispatched, so no agent of this round has been signalled by the
    // registry's sweep — only the live read at the round's own start can reach it.
    crate::workspace::store()
        .set_paused(&ws.name, true)
        .await
        .unwrap();
    let id = make_ticket(store, &ws, "FreezeWhilePaused", TicketPhase::Verification).await;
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
        // A plain answer: the round must stop before its first model call, so a fake that reaches
        // one would show up as an assertion failure rather than hold the round open.
        let _seam = crate::util::test::install_retry_seam(
            crate::util::test::FakeProvider::new().ok("never reached"),
        );

        let ticket = expect_ticket(store, &id).await;
        super::verification::run(
            std::sync::Arc::new(ticket.clone()),
            ws.clone(),
            job_id.clone(),
        )
        .await;

        assert!(
            !super::pause_workspace_on_failure(&ticket, "test freeze while paused").await,
            "the workspace was already paused, so this call does not pause it",
        );
        assert!(
            expect_phase_job(store, &id, TicketPhase::Verification)
                .await
                .is_some(),
            "the frozen round must keep its phase job for the unpause re-drive",
        );
        assert_eq!(
            expect_ticket_phase(store, &id).await,
            TicketPhase::Verification,
            "a freeze is not a stage death: the ticket keeps its stage",
        );
        assert_workspace_paused(&ws, true).await;
    }
}

/// (i) A stage re-drive whose session carries a dangling analyze call runs the universal
/// resume-completion step BEFORE the engineer's model round: `analyze` is acknowledged only after
/// its round is durable, so a call left dangling was never acknowledged — it is settled with a note
/// and never dispatched a second time, the round it started keeps its own row (its result arrives
/// in a later turn), and only then does the engineer's LLM round proceed.
#[serial_test::serial(provider, drain)]
#[tokio::test]
async fn stage_re_drive_settles_a_dangling_analyze_call_before_model_round() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let ws = create_test_workspace("/tmp/stage_re_drive_ws", "stage_re_drive_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    crate::workspace::store()
        .set_paused(&ws.name, false)
        .await
        .unwrap();

    let id = make_ticket(store, &ws, "StageReDrive", TicketPhase::InDevelopment).await;
    let job_id = crate::generate_id();
    spawn_phase_job(
        &job_id,
        &ws,
        &id,
        TicketPhase::InDevelopment,
        crate::Role::Engineer,
        "implement",
    )
    .await;
    let pin = crate::jobs::session_pin_id(&id, crate::Role::Engineer.as_str());
    let conn = &crate::session::store().conn;

    // Seed the stage pin session [user(task), assistant frame with an analyze tool call] + an owned
    // analyze job (Done roster "STAGE_RESULT").
    crate::util::test::seed_session_row(conn, &pin, "user", "implement the ticket").await;
    let frame = crate::providers::reasoning::assistant_replay_payload(
        Some(""),
        &[crate::ToolCall {
            id: "call_stage_analyze".to_string(),
            name: "analyze".to_string(),
            arguments: serde_json::json!({"message": "stage analysis"}),
        }],
        None,
    )
    .to_string();
    crate::util::test::seed_session_row(conn, &pin, "assistant", &frame).await;
    let analyze_job = "stage_re_drive_analyze";
    let analyst_id = format!("{analyze_job}_analyst");
    crate::jobs::spawn_job(
        conn,
        analyze_job,
        "stage analysis",
        &ws.name,
        "caller-user",
        "telegram",
        crate::Role::Engineer,
        &[crate::jobs::NewAgent {
            agent_id: analyst_id.clone(),
            kind: crate::jobs::AgentKind::Analyst,
            idx: Some(0),
            task: "stage analysis".to_string(),
        }],
        &crate::jobs::SpawnChild::Analyze,
        crate::jobs::Dispatch::default(),
    )
    .await
    .unwrap();
    crate::jobs::write_agent_outcome(
        conn,
        analyze_job,
        &analyst_id,
        crate::outcome::Outcome::Done,
        Some("STAGE_RESULT"),
    )
    .await
    .unwrap();

    let fake = std::sync::Arc::new(
        crate::util::test::FakeProvider::new()
            .ok("implemented the ticket")
            .ok(r#"{"items":["did the thing"],"summary":"done"}"#),
    );
    let _seam = crate::util::test::install_retry_seam_dyn(fake.clone());

    super::development::run(
        std::sync::Arc::new(expect_ticket(store, &id).await),
        ws.clone(),
        job_id.clone(),
    )
    .await;

    // The dangling analyze call was settled with its note by the completion (before the engineer's
    // model round), and the round it started keeps its row: that row is the round's own record,
    // whose result arrives in a later turn.
    let jobs = conn
        .query(
            "SELECT id FROM jobs WHERE id = ?1",
            crate::db::params![analyze_job],
        )
        .await
        .unwrap();
    assert_eq!(
        jobs.len(),
        1,
        "the running round's row is left to the round that delivers its result"
    );

    // The stage session carries the settled tool result contiguous after the frame, then the
    // appended turn message.
    let rows = conn
        .query(
            "SELECT id, role, content FROM sessions WHERE agent_id = ?1 ORDER BY id",
            crate::db::params![pin],
        )
        .await
        .unwrap();
    let roles: Vec<String> = rows.iter().map(|r| r.get::<String>(1).unwrap()).collect();
    assert_eq!(
        roles,
        vec!["user", "assistant", "tool", "user", "assistant"],
        "stage session after completion + turn: {roles:?}"
    );
    let payload: crate::ToolResultPayload =
        serde_json::from_str(&rows[2].get::<String>(2).unwrap()).unwrap();
    assert_eq!(payload.tool_call_id, "call_stage_analyze");
    assert!(
        payload
            .content
            .contains("interrupted before it was acknowledged"),
        "the unacknowledged call is settled with a note, not with a round's result: {}",
        payload.content
    );

    // The engineer's model round proceeded AFTER the settle — its first request already carries the
    // settled note, and settling it added no LLM call (exactly the engineer answer + summary
    // extraction ran).
    let messages = fake.request_messages.lock().unwrap();
    assert_eq!(
        messages.len(),
        2,
        "engineer round made exactly two LLM calls"
    );
    assert!(
        messages[0].contains("interrupted before it was acknowledged"),
        "the engineer's first model round sees the settled note"
    );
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

/// The ticket pipeline runs only for a workspace that is unpaused and past its first discovery: a
/// freeze holds at every status, and a workspace whose discovery has not run or has failed takes no
/// ticket work either — no claims, no phase jobs. A workspace being re-analysed is NOT held out:
/// reading is outside the hold, so a pass over the folder and the pipeline run side by side.
///
/// The pending pickup runs ahead of that gate (it starts the discovery itself), and no provider is
/// configured in tests, so a `Pending` row here keeps its status.
#[serial_test::serial(provider, drain, config_persist)] // reads the process-global provider configuration
#[tokio::test]
async fn unsettled_or_frozen_workspace_skips_claims_and_dispatch() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();

    for (idx, status, paused) in [
        (0, WorkspaceStatus::Analyzing, true), // frozen mid Re-analyse
        (1, WorkspaceStatus::Pending, false),  // awaiting the first analysis
        (2, WorkspaceStatus::Failed, false),   // discovery failed
    ] {
        let name = format!("unsettled_ws_{idx}");
        let ws = create_test_workspace(&format!("/tmp/{name}"), &name).await;
        let backlog = make_ticket(store, &ws, "Unsettled backlog", TicketPhase::Backlog).await;
        age_ticket_past_grace(store, &backlog).await;
        let dev = make_ticket(store, &ws, "Unsettled dev", TicketPhase::InDevelopment).await;

        crate::workspace::store()
            .set_status(&ws.name, &status)
            .await
            .unwrap();
        crate::workspace::store()
            .set_paused(&ws.name, paused)
            .await
            .unwrap();

        super::process_single_workspace(
            crate::workspace::store()
                .get_by_name(&ws.name)
                .await
                .unwrap()
                .unwrap(),
        )
        .await;

        assert_eq!(
            expect_ticket_phase(store, &backlog).await,
            TicketPhase::Backlog,
            "{status}/{paused}: an unsettled workspace must not claim backlog tickets",
        );
        assert!(
            expect_phase_job(store, &dev, TicketPhase::InDevelopment)
                .await
                .is_none(),
            "{status}/{paused}: an unsettled workspace must not start phases",
        );
    }

    // Positive control: the same poll step does claim for a ready, unpaused workspace, and for one
    // being re-analysed — a pass over the folder holds nothing. The pre-created job carries a
    // launched roster row, so the dispatch arm skips it instead of spawning a real phase body.
    for (name, status) in [
        ("settled_ws", WorkspaceStatus::Ready),
        ("reanalysing_ws", WorkspaceStatus::Analyzing),
    ] {
        let ws = create_test_workspace(&format!("/tmp/{name}"), name).await;
        crate::workspace::store()
            .set_status(&ws.name, &status)
            .await
            .unwrap();
        crate::workspace::store()
            .set_paused(&ws.name, false)
            .await
            .unwrap();
        let id = make_ticket(store, &ws, "Settled backlog", TicketPhase::Backlog).await;
        age_ticket_past_grace(store, &id).await;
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
        crate::jobs::upsert_job_agent(
            &crate::session::store().conn,
            &job_id,
            &format!("{name}_analyst_roster"),
            crate::jobs::AgentKind::Analyst,
            None,
            crate::outcome::Outcome::Running,
        )
        .await
        .unwrap();

        super::process_single_workspace(
            crate::workspace::store()
                .get_by_name(&ws.name)
                .await
                .unwrap()
                .unwrap(),
        )
        .await;

        assert_eq!(
            expect_ticket_phase(store, &id).await,
            TicketPhase::Analysis,
            "{status}: a settled workspace must claim its aged backlog ticket",
        );
    }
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

/// A workspace waits instead of looking idle: an unconfirmed profile stops the claim, and the
/// workspace says why.
#[tokio::test]
async fn an_unconfirmed_profile_waits_before_claiming() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let ws = create_test_workspace("/tmp/profile_wait_ws", "profile_wait_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    let id = make_ticket(store, &ws, "Waiting work", TicketPhase::Backlog).await;
    age_ticket_past_grace(store, &id).await;

    crate::util::test::unconfirm_test_workspace(&ws.name).await;
    poll_once(&ws.name).await;
    assert_eq!(
        expect_ticket_phase(store, &id).await,
        TicketPhase::Backlog,
        "an unconfirmed profile must not claim"
    );
    let live = crate::workspace::store()
        .get_by_name(&ws.name)
        .await
        .unwrap()
        .unwrap();
    assert!(
        crate::workspace::status_reason(&live, &crate::workspace_profile::read(&live))
            .is_some_and(|reason| reason.contains("profile")),
        "the workspace says it is waiting for its profile"
    );

    // Confirmed: the claim goes through. The pre-created job with a launched roster row keeps the
    // dispatch arm from spawning a real phase body.
    crate::workspace::store()
        .confirm_profile(&ws.name)
        .await
        .unwrap();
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
    crate::jobs::upsert_job_agent(
        &crate::session::store().conn,
        &job_id,
        "profile_wait_ws_analyst_roster",
        crate::jobs::AgentKind::Analyst,
        None,
        crate::outcome::Outcome::Running,
    )
    .await
    .unwrap();
    poll_once(&ws.name).await;
    assert_eq!(
        expect_ticket_phase(store, &id).await,
        TicketPhase::Analysis,
        "a confirmed profile claims"
    );
}

/// The folder's single-writer hold reaches the pipeline where it must, and only there: a folder
/// another editor holds is not taken into development and its writing stages are not dispatched,
/// while the reading claim (Backlog → Analysis) goes through beside it and the state says the
/// workspace is waiting.
#[tokio::test]
async fn a_folder_held_by_another_writer_waits_before_claiming_development() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let ws = create_test_workspace("/tmp/held_folder_ws", "held_folder_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    let queued = make_ticket(store, &ws, "Held work", TicketPhase::Queued).await;
    let backlog = make_ticket(store, &ws, "Read beside it", TicketPhase::Backlog).await;
    age_ticket_past_grace(store, &backlog).await;
    // The analysis round the claim creates is reading, and this test is not about it: a job with a
    // launched roster row keeps the dispatch arm from spawning a real body.
    let analysis_job = crate::generate_id();
    spawn_phase_job(
        &analysis_job,
        &ws,
        &backlog,
        TicketPhase::Analysis,
        crate::Role::Analyst,
        "analysis",
    )
    .await;
    crate::jobs::upsert_job_agent(
        &crate::session::store().conn,
        &analysis_job,
        "held_folder_ws_analyst_roster",
        crate::jobs::AgentKind::Analyst,
        None,
        crate::outcome::Outcome::Running,
    )
    .await
    .unwrap();

    let branch = format!("branch_{}", crate::generate_suffix());
    let generation = crate::util::test::register_running_agent(
        &branch,
        crate::Role::Custom,
        &ws,
        None,
        Some(crate::agent::registry::ParentKey::Launch(branch.clone())),
    );
    poll_once(&ws.name).await;
    assert_eq!(
        expect_ticket_phase(store, &queued).await,
        TicketPhase::Queued,
        "a held folder must not claim a development round"
    );
    assert_eq!(
        expect_ticket_phase(store, &backlog).await,
        TicketPhase::Analysis,
        "and the reading claim goes through beside the holder"
    );
    let live = crate::workspace::store()
        .get_by_name(&ws.name)
        .await
        .unwrap()
        .unwrap();
    assert!(
        crate::workspace::status_reason(&live, &crate::workspace_profile::read(&live)).is_some_and(
            |reason| reason.contains(
                "a custom role is editing the folder, so the stages that edit the folder wait"
            )
        ),
        "the workspace says what the other writer holds back"
    );

    // Free again: the claim goes through. Claimed directly, so the round's dispatch arm does not
    // spawn a real development body.
    crate::agent::registry::AGENT_REGISTRY.deregister(&branch, generation);
    super::run_claim_pipeline(&ws, &free_folder(&Profile::default()).await).await;
    assert_eq!(
        expect_ticket_phase(store, &queued).await,
        TicketPhase::InDevelopment,
        "a free folder claims again"
    );
}

/// The symmetric rule's first half: a reader holds nothing, so a ticket being analysed does not keep
/// the queue where it is — a queued ticket is taken into development beside it, while the analysis
/// round runs on.
#[tokio::test]
async fn a_ticket_being_analysed_does_not_hold_the_queue_back() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let store = crate::pipeline::board::store();
    let ws = create_test_workspace("/tmp/analysing_ws", "analysing_ws").await;
    crate::workspace::store()
        .set_status(&ws.name, &WorkspaceStatus::Ready)
        .await
        .unwrap();
    let queued = make_ticket(store, &ws, "Queued beside analysis", TicketPhase::Queued).await;
    let analysing = make_ticket(store, &ws, "Being analysed", TicketPhase::Analysis).await;

    // The round in analysis: a live job with a launched roster row, so neither the re-drive nor the
    // dispatch arm spawns a real body.
    let analysis_job = crate::generate_id();
    spawn_phase_job(
        &analysis_job,
        &ws,
        &analysing,
        TicketPhase::Analysis,
        crate::Role::Analyst,
        "analysis",
    )
    .await;
    crate::jobs::upsert_job_agent(
        &crate::session::store().conn,
        &analysis_job,
        "analysing_ws_analyst_roster",
        crate::jobs::AgentKind::Analyst,
        None,
        crate::outcome::Outcome::Running,
    )
    .await
    .unwrap();
    // The same for the development round the claim creates, which this test is not about.
    let development_job = crate::generate_id();
    spawn_phase_job(
        &development_job,
        &ws,
        &queued,
        TicketPhase::InDevelopment,
        crate::Role::Engineer,
        "implement",
    )
    .await;
    crate::jobs::upsert_job_agent(
        &crate::session::store().conn,
        &development_job,
        "analysing_ws_engineer_roster",
        crate::jobs::AgentKind::Engineer,
        None,
        crate::outcome::Outcome::Running,
    )
    .await
    .unwrap();

    // The analysis stage's own agent, registered as the pipeline registers it.
    let analyst = format!("analyst_{}", crate::generate_suffix());
    let generation = crate::util::test::register_running_agent(
        &analyst,
        crate::Role::Analyst,
        &ws,
        None,
        Some(crate::agent::registry::ParentKey::Ticket(analysing.clone())),
    );
    assert!(
        crate::agent::registry::AGENT_REGISTRY
            .folder_holder(ws.as_path(), &[])
            .is_none(),
        "an analysis round reads the folder: it holds nothing"
    );

    poll_once(&ws.name).await;
    assert_eq!(
        expect_ticket_phase(store, &queued).await,
        TicketPhase::InDevelopment,
        "a ticket being analysed must not hold the queue back"
    );
    assert_eq!(
        expect_ticket_phase(store, &analysing).await,
        TicketPhase::Analysis,
        "and the analysis round runs on beside it"
    );
    let live = crate::workspace::store()
        .get_by_name(&ws.name)
        .await
        .unwrap()
        .unwrap();
    assert!(
        crate::workspace::status_reason(&live, &crate::workspace_profile::read(&live)).is_none(),
        "a reader is not another writer for the listing"
    );

    crate::agent::registry::AGENT_REGISTRY.deregister(&analyst, generation);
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

/// A stage whose staffed role the store could not be read for runs nothing, so the puller creates no
/// job for it — dispatching one would only spawn a body that bails, and re-drive it every tick.
#[tokio::test]
async fn a_stage_whose_staffed_role_cannot_be_read_is_not_dispatched() {
    let mut folder = free_folder(&Profile::default()).await;
    folder.slots.insert(
        Slot::Tester,
        crate::workspace_profile::SlotRole::Waiting("unread".to_string()),
    );
    let tickets = vec![(
        TicketPhase::Verification,
        crate::util::test::TicketFixture::new("unread_stage", TicketPhase::Verification).build(),
    )];
    assert!(
        super::dispatchable_stages(tickets, &folder).is_empty(),
        "verification runs nothing while its tester's role cannot be read"
    );
}

/// The workspace's own stage work holds the folder without making the workspace look idle: the
/// owner-facing answer stays silent, because that work is the workspace working.
#[tokio::test]
async fn the_workspaces_own_stage_work_is_not_reported_as_waiting() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let ws = create_test_workspace("/tmp/own_work_ws", "own_work_ws").await;

    let branch = format!("branch_{}", crate::generate_suffix());
    let generation = crate::util::test::register_running_agent(
        &branch,
        crate::Role::Engineer,
        &ws,
        None,
        Some(crate::agent::registry::ParentKey::Ticket(
            "own_work_ticket".to_string(),
        )),
    );
    let live = crate::workspace::store()
        .get_by_name(&ws.name)
        .await
        .unwrap()
        .unwrap();
    assert!(
        crate::workspace::status_reason(&live, &crate::workspace_profile::read(&live)).is_none(),
        "the workspace's own stage work is the workspace working, not waiting: {:?}",
        crate::workspace::status_reason(&live, &crate::workspace_profile::read(&live))
    );

    crate::agent::registry::AGENT_REGISTRY.deregister(&branch, generation);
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

/// A stage staffed by a role that can edit the tree holds the workspace folder; a read-only role
/// does not, so a reading stage still works beside a writer.
#[tokio::test]
async fn a_staffed_stage_holds_the_folder_only_when_its_role_edits() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let ws = create_test_workspace("/tmp/staffed_hold_ws", "staffed_hold_ws").await;
    let ticket = std::sync::Arc::new(
        crate::util::test::TicketFixture::new("staffed_hold", TicketPhase::Verification).build(),
    );
    let launch = |name: &str| crate::Launch {
        role: crate::Role::Custom,
        name: name.to_string(),
        identifier: None,
        prompt: "do the stage".to_string(),
        tools: Vec::new(),
        agent_id: format!("staffed_hold_{name}"),
        reply_to: None,
        chain: None,
        extract: None,
    };
    let run = |edits_tree: bool| {
        crate::Agent::new(
            format!("staffed_hold_{}", crate::generate_suffix()),
            crate::Role::Custom,
            &ws,
            crate::work_unit::WorkUnit::of_ticket(std::sync::Arc::clone(&ticket)),
            String::new(),
            String::new(),
            AccountTools::default(),
            Some(crate::agent::RunAs::Staffed(crate::agent::StaffedRun {
                launch: launch("editor"),
                edits_tree,
            })),
        )
    };

    let writer = run(true);
    assert!(
        crate::agent::registry::AGENT_REGISTRY
            .folder_holder(ws.as_path(), &[])
            .is_some(),
        "a stage staffed by an editing role is a writer"
    );
    drop(writer);

    let reader = run(false);
    assert!(
        crate::agent::registry::AGENT_REGISTRY
            .folder_holder(ws.as_path(), &[])
            .is_none(),
        "a stage staffed by a read-only role holds nothing"
    );
    drop(reader);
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

/// A stage that shipped as a reader waits for the folder once an editing role staffs it.
#[tokio::test]
async fn a_verification_stage_staffed_by_an_editing_role_waits_for_the_folder() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let editor = staffed_role("fix what you find", &["edit"]).await;
    let reader = staffed_role("only look", &["read"]).await;
    let tickets = || {
        vec![(
            TicketPhase::Verification,
            crate::util::test::TicketFixture::new("staffed_gate", TicketPhase::Verification)
                .build(),
        )]
    };

    let editing = Profile::resolve(Some(&format!(r#"{{"roles":{{"tester":"{editor}"}}}}"#)))
        .expect("a legal profile");
    assert!(
        super::dispatchable_stages(tickets(), &held_folder(&editing).await).is_empty(),
        "an editing tester makes the verification stage a writer"
    );

    let reading = Profile::resolve(Some(&format!(r#"{{"roles":{{"tester":"{reader}"}}}}"#)))
        .expect("a legal profile");
    assert_eq!(
        super::dispatchable_stages(tickets(), &held_folder(&reading).await).len(),
        1,
        "a read-only tester leaves the stage dispatched beside a writer"
    );
}

/// The roster row and the stage's comment carry the custom role's name beside the stage's own
/// token, so the board and the round's records know who ran the work.
#[tokio::test]
async fn a_staffed_stage_records_its_role_name_on_the_roster_and_the_comment() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let ws = create_test_workspace("/tmp/staffed_names_ws", "staffed_names_ws").await;
    let board = crate::pipeline::board::store();
    let id = make_ticket(board, &ws, "Named", TicketPhase::Verification).await;
    let job_id = crate::generate_id();
    spawn_phase_job(
        &job_id,
        &ws,
        &id,
        TicketPhase::Verification,
        crate::Role::Reviewer,
        "verify",
    )
    .await;

    let slots = [super::AgentSlot {
        idx: 0,
        agent_id: "staffed_roster_agent".to_string(),
        task: "verify".to_string(),
        status: crate::outcome::Outcome::Running,
        outcome: None,
    }];
    super::insert_round_slots(
        &job_id,
        &[(
            crate::jobs::AgentKind::Reviewer,
            Some("myreviewer"),
            &slots[..],
        )],
    )
    .await
    .unwrap();
    let roster = crate::jobs::list_agents_for_job(&crate::session::store().conn, &job_id)
        .await
        .unwrap();
    assert_eq!(
        roster[0].role_name.as_deref(),
        Some("myreviewer"),
        "the roster row names the role that ran the slot"
    );

    board
        .add_comment(&id, "Verification", Some("myreviewer"), "reviewed")
        .await
        .unwrap();
    let comments = board.get_comments(&id).await.unwrap();
    let comment = comments.last().expect("the comment is stored");
    assert_eq!(
        comment.role, "Verification",
        "the role column stays the stage"
    );
    assert_eq!(
        comment.role_name.as_deref(),
        Some("myreviewer"),
        "the comment names the role that judged the round"
    );
}

/// A changed assignment is a different session pin, so the stage starts a fresh session instead of
/// resuming one whose instructions belong to another role.
#[tokio::test]
async fn a_changed_staffing_pins_a_different_session() {
    let _guard = STORE_LOCK.lock().await;
    init_management_test_stores().await;
    let name = staffed_role("implement it your way", &["read"]).await;
    let profile = Profile::resolve(Some(&format!(
        r#"{{"roles":{{"in_development":"{name}"}}}}"#
    )))
    .expect("a legal profile");
    let custom = profile
        .staffed(Slot::InDevelopment)
        .await
        .run()
        .expect("the role staffs development");
    let builtin = Staffed::builtin(Slot::InDevelopment);

    assert_eq!(builtin.pin_role(), "engineer");
    assert_eq!(
        custom.pin_role(),
        format!("engineer~{}", name.replace('_', ".")),
        "the pin names the role, its `_` escaped so the stage reads back out of the address"
    );
    assert_ne!(
        crate::jobs::session_pin_id("t1", &builtin.pin_role()),
        crate::jobs::session_pin_id("t1", &custom.pin_role()),
        "a changed assignment resumes nothing from the previous one"
    );
}

/// A stage staffed by a custom role is never told to use a tool it may not hold: the shipped
/// implement prompt names `analyze` and `send`, so that stage gets the tool-free message instead.
#[test]
fn a_custom_staffed_development_stage_gets_the_tool_free_work_message() {
    let ticket = crate::util::test::TicketFixture::new("t1", TicketPhase::InDevelopment).build();
    let shipped = super::development::engineer_work_message(&ticket, false);
    let custom = super::development::engineer_work_message(&ticket, true);
    assert!(
        shipped.contains("`analyze`") && shipped.contains("`send`"),
        "the shipped engineer keeps its delegation instructions"
    );
    assert!(
        !custom.contains("analyze") && !custom.contains("send"),
        "a custom role's message names no tool: {custom}"
    );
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
