//! Core pipeline tests — claims, the board's comment delivery, and the stage helpers' prompt
//! assembly. Global-DB tests are serialized behind [`crate::util::test::STORE_LOCK`] via
//! `lock_and_init_test_stores`.

use crate::pipeline::board::{BoardStore, Ticket, TicketPhase};
use crate::util::test::{create_test_workspace, expect_ticket_phase, make_ticket};
use crate::workspace_profile::{Profile, Slot, Staffed};
use crate::{Workspace, WorkspaceStatus};

fn ws_named(name: &str) -> Workspace {
    crate::workspace::test_ws_named("/tmp/ws", name)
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

/// Queued → InDevelopment is parked while a sibling ticket is failed; the park is part of the claim
/// predicate, so the read-only probe agrees, and it lifts once the failed ticket leaves `Failed`.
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
        .transition_to(&failed, TicketPhase::Cancelled, "test")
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

/// A stage whose own slot names a custom role the store could not read holds its queued claim and
/// places no new pass; once the role resolves both run.
#[tokio::test]
async fn waiting_role_holds_the_queued_claim_and_pass_placement() {
    let _guard = crate::util::test::lock_and_init_test_stores().await;
    let suffix = crate::generate_id();
    let ws_name = format!("waiting_gate_ws_{suffix}");
    let ws = create_test_workspace("/tmp/waiting_gate_ws", &ws_name).await;

    let bad = format!("waitingrole{suffix}");
    crate::custom_role::create(
        &bad,
        "own instructions",
        &[],
        crate::custom_role::CustomRoleBehavior::OneOff,
    )
    .await
    .expect("create custom role");
    crate::custom_role::store()
        .conn
        .execute(
            "UPDATE custom_roles SET behavior = 'broken' WHERE name = ?1",
            crate::db::params![bad.clone()],
        )
        .await
        .expect("corrupt custom role row");

    let blocked = Profile::resolve(Some(&format!(
        r#"{{"roles":{{"in_development":"{bad}"}},"criteria":{{}}}}"#
    )))
    .expect("legal profile");
    let blocked = crate::workspace_profile::StageStaffing::resolve(&blocked).await;
    let store = crate::pipeline::board::store();
    let queued = make_ticket(store, &ws, "Queued", TicketPhase::Queued).await;

    super::run_claim_pipeline(&ws, &blocked).await;
    assert_eq!(
        expect_ticket_phase(store, &queued).await,
        TicketPhase::Queued,
        "a waiting development role holds the queued claim"
    );

    let resolved = Profile::default();
    let resolved = crate::workspace_profile::StageStaffing::resolve(&resolved).await;
    super::run_claim_pipeline(&ws, &resolved).await;
    assert_eq!(
        expect_ticket_phase(store, &queued).await,
        TicketPhase::InDevelopment,
        "once the role resolves the queued ticket claims"
    );

    let dev = make_ticket(store, &ws, "Dev", TicketPhase::InDevelopment).await;
    super::dispatch_working_phases(&ws, &blocked).await;
    for ticket in [&queued, &dev] {
        let pass_rows = store
            .conn
            .query_map_strict(
                "SELECT COUNT(*) FROM messages WHERE addressee IN ( \
                     SELECT id FROM conversations WHERE kind = 'stage' AND ticket = ?1)",
                crate::db::params![ticket.as_str()],
                |row| row.get::<i64>(0),
            )
            .await
            .unwrap()
            .into_iter()
            .next()
            .unwrap_or(0);
        assert_eq!(
            pass_rows, 0,
            "a waiting development role places no stage pass"
        );
    }
}

/// A finished ticket's phase is immutable on every writer, while archiving still works.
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
            .transition_to(&id, target, "manager")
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
    let err = crate::db::with_tx_outcome(&store.conn, &id, "transition", async |tx| {
        BoardStore::transition_to_tx(
            tx,
            &id,
            Some(TicketPhase::Backlog),
            TicketPhase::Queued,
            "user",
        )
        .await
        .map(|_| true)
    })
    .await
    .unwrap_err();
    assert!(
        format!("{err:#}").contains("finished (phase 'done')"),
        "{err:#}"
    );

    // The transactional finalizer refuses identically.
    let err = crate::db::with_tx_outcome(&store.conn, &id, "transition", async |tx| {
        BoardStore::transition_to_tx(
            tx,
            &id,
            Some(TicketPhase::Verification),
            TicketPhase::InSanitation,
            "pipeline",
        )
        .await
        .map(|_| true)
    })
    .await
    .unwrap_err();
    assert!(
        format!("{err:#}").contains("finished (phase 'done')"),
        "{err:#}"
    );

    // Re-writing `done` is not a transition and stays allowed.
    store
        .transition_to(&id, TicketPhase::Done, "user")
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
        .transition_to(&id, TicketPhase::Backlog, "user")
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("finished (phase 'done')"), "{err}");
    assert_eq!(expect_ticket_phase(&store, &id).await, TicketPhase::Done);
}

#[tokio::test]
async fn a_paused_pending_workspace_is_still_picked_up_for_its_first_discovery() {
    let _guard = crate::util::test::lock_and_init_test_stores().await;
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

    // The freeze does not reach discovery: a paused pending workspace is claimed.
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

/// A model control token must not survive into the board: description and comments are masked at
/// the insert.
#[tokio::test]
async fn board_text_masks_model_control_tokens_on_write() {
    let _guard = crate::util::test::lock_and_init_test_stores().await;
    let store = crate::pipeline::board::store();
    let ws = create_test_workspace("/tmp/token_ws", "token_ws").await;

    let id = crate::util::test::TicketBuilder::new(store, &ws)
        .title("a title with <|model-control-token|> inside")
        .desc("a description with <|model-control-token|> inside")
        .create()
        .await
        .unwrap();
    store
        .add_comment(
            &id,
            "engineer",
            None,
            "a comment with <|model-control-token|> inside",
        )
        .await
        .unwrap();

    // Read the stored columns directly: the read paths mask too.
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
        assert!(
            !text.contains("<|model-control-token|>"),
            "{label} stored unmasked: {text}"
        );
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

/// Comments recorded before the mask existed are still poisoned, so the read masks too.
#[tokio::test]
async fn board_comments_mask_model_control_tokens_on_read() {
    let (store, _dir) = crate::open_test_store!(BoardStore, "board");
    let ws = ws_named("token-read-ws");
    let id = make_ticket(&store, &ws, "pre-mask ticket", TicketPhase::Backlog).await;

    // Write a poisoned row the way the pre-mask product did.
    store
        .conn
        .execute(
            "INSERT INTO ticket_comments (id, ticket_id, role, content, created_at) \
             VALUES ('c1', ?1, 'analyst', ?2, ?3)",
            crate::db::params![
                id.as_str(),
                "a refusal body with <|model-control-token|> inside",
                crate::db::now()
            ],
        )
        .await
        .unwrap();

    let comments = store.get_comments(&id).await.unwrap();
    assert_eq!(comments.len(), 1);
    assert!(
        !comments[0].content.contains("<|"),
        "comment read unmasked: {}",
        comments[0].content
    );
    assert!(
        comments[0]
            .content
            .contains(crate::util::control_token::PLACEHOLDER),
        "comment read unmasked"
    );
}

/// A user comment reaches every live slot as a note row and is marked delivered in the same
/// transaction; a stage's own comment is marked immediately and not routed back.
#[expect(clippy::too_many_lines)]
#[tokio::test]
async fn add_comment_delivers_to_live_slots_and_marks_stage_comments() {
    let _guard = crate::util::test::lock_and_init_test_stores().await;
    let store = crate::pipeline::board::store();
    let ws = create_test_workspace("/tmp/comment_delivery_ws", "comment_delivery_ws").await;
    let ticket = crate::util::test::TicketBuilder::new(store, &ws)
        .title("T")
        .desc("D")
        .create()
        .await
        .unwrap();

    // A stage pass with one live slot row.
    let stage_conv = crate::conversations::ensure_named(
        &crate::conversations::NewConversation::new(crate::conversations::Kind::Stage)
            .ticket(ticket.clone())
            .workspace(ws.name.clone())
            .account(crate::users::ADMIN_USER_NAME),
    )
    .await
    .unwrap();
    let slot_conv = crate::conversations::create(
        &crate::conversations::NewConversation::new(crate::conversations::Kind::StageSlot)
            .role("analyst")
            .workspace(ws.name.clone())
            .account(crate::users::ADMIN_USER_NAME)
            .ticket(ticket.clone()),
    )
    .await
    .unwrap();
    let tx = store.conn.begin_tx().await.unwrap();
    let stage_row = crate::agent_messages::insert_tx(
        &tx,
        &crate::agent_messages::NewMessage::new(
            stage_conv.id.clone(),
            crate::agent_messages::SYSTEM,
            "pass",
        )
        .request(true)
        .workspace(ws.name.clone()),
    )
    .await
    .unwrap()
    .unwrap();
    crate::agent_messages::insert_tx(
        &tx,
        &crate::agent_messages::NewMessage::new(
            slot_conv.id.clone(),
            stage_conv.id.clone(),
            "task",
        )
        .parent(Some(stage_row))
        .step(Some(0))
        .request(true)
        .workspace(ws.name.clone()),
    )
    .await
    .unwrap();
    tx.commit().await.unwrap();

    let tx = store.conn.begin_tx().await.unwrap();
    let delivered = BoardStore::add_comment_tx(&tx, &ticket, "user:admin", None, "hello")
        .await
        .unwrap();
    assert_eq!(delivered, vec![slot_conv.id.clone()]);
    let comment = tx
        .query(
            "SELECT delivered_at FROM ticket_comments WHERE ticket_id = ?1",
            crate::db::params![ticket.as_str()],
        )
        .await
        .unwrap();
    let delivered_at: Option<String> = comment[0].get(0).unwrap();
    assert!(delivered_at.is_some(), "a delivered comment is marked");
    let notes = tx
        .query(
            "SELECT sender, is_request, text FROM messages WHERE addressee = ?1",
            crate::db::params![slot_conv.id.as_str()],
        )
        .await
        .unwrap();
    let note = notes
        .iter()
        .find(|row| row.get::<String>(2).unwrap() == "hello")
        .expect("the note row reaches the live slot");
    assert_eq!(note.get::<i64>(1).unwrap(), 0);
    assert_eq!(note.get::<String>(0).unwrap(), "user:admin");
    tx.commit().await.unwrap();

    // A stage's own comment is marked immediately and never routed to the slot.
    let tx = store.conn.begin_tx().await.unwrap();
    let delivered = BoardStore::add_comment_tx(&tx, &ticket, "engineer", None, "done")
        .await
        .unwrap();
    assert!(delivered.is_empty());
    let rows = tx
        .query(
            "SELECT delivered_at FROM ticket_comments WHERE content = 'done'",
            (),
        )
        .await
        .unwrap();
    let delivered_at: Option<String> = rows[0].get(0).unwrap();
    assert!(
        delivered_at.is_some(),
        "a stage comment is marked immediately"
    );
    tx.commit().await.unwrap();
}

/// Each comment note carries its author's sender: the workspace's Manager or the admin Assistant
/// conversation, the ticket's stage conversation for a known stage role, or `system`.
#[expect(clippy::too_many_lines)]
#[tokio::test]
async fn comment_note_senders_name_the_author_conversation() {
    use crate::agent_messages::{NewMessage, SYSTEM, insert_tx};
    use crate::conversations::{Kind, NewConversation};
    let _guard = crate::util::test::lock_and_init_test_stores().await;
    let store = crate::pipeline::board::store();
    let ws = create_test_workspace("/tmp/comment_senders_ws", "comment_senders_ws").await;
    let ticket = crate::util::test::TicketBuilder::new(store, &ws)
        .title("T")
        .desc("D")
        .create()
        .await
        .unwrap();
    let admin = crate::users::ADMIN_USER_NAME;
    let manager = crate::conversations::ensure_named(
        &NewConversation::new(Kind::Manager)
            .scope(ws.name.clone())
            .workspace(ws.name.clone())
            .account(admin),
    )
    .await
    .unwrap();
    let assistant =
        crate::conversations::ensure_named(&NewConversation::new(Kind::Assistant).account(admin))
            .await
            .unwrap();
    let stage_conv = crate::conversations::ensure_named(
        &NewConversation::new(Kind::Stage)
            .ticket(ticket.clone())
            .workspace(ws.name.clone())
            .account(admin),
    )
    .await
    .unwrap();
    let slot_conv = crate::conversations::create(
        &NewConversation::new(Kind::StageSlot)
            .role("analyst")
            .workspace(ws.name.clone())
            .account(admin)
            .ticket(ticket.clone()),
    )
    .await
    .unwrap();
    let tx = store.conn.begin_tx().await.unwrap();
    let stage_row = insert_tx(
        &tx,
        &NewMessage::new(stage_conv.id.clone(), SYSTEM, "pass")
            .request(true)
            .workspace(ws.name.clone()),
    )
    .await
    .unwrap()
    .unwrap();
    insert_tx(
        &tx,
        &NewMessage::new(slot_conv.id.clone(), stage_conv.id.clone(), "task")
            .parent(Some(stage_row))
            .step(Some(0))
            .request(true)
            .workspace(ws.name.clone()),
    )
    .await
    .unwrap();
    for (role, text) in [
        ("manager", "from manager"),
        ("assistant", "from assistant"),
        ("system", "from system"),
        ("user:admin", "from user:admin"),
    ] {
        BoardStore::add_comment_tx(&tx, &ticket, role, None, text)
            .await
            .unwrap();
    }
    for (role, expected) in [
        ("manager", manager.id.as_str()),
        ("assistant", assistant.id.as_str()),
        ("system", "system"),
        ("user:admin", "user:admin"),
    ] {
        let rows = tx
            .query(
                "SELECT sender FROM messages WHERE addressee = ?1 AND text = ?2",
                crate::db::params![slot_conv.id.as_str(), format!("from {role}")],
            )
            .await
            .unwrap();
        assert_eq!(
            rows[0].get::<String>(0).unwrap(),
            expected,
            "sender for {role}"
        );
    }
    for role in ["Analysis", "Verification", "engineer", "sanitation"] {
        assert_eq!(
            BoardStore::comment_sender_tx(&tx, &ticket, &ws.name, role)
                .await
                .unwrap(),
            stage_conv.id,
            "stage sender for {role}"
        );
    }
    assert_eq!(
        BoardStore::comment_sender_tx(&tx, &ticket, &ws.name, "legacy")
            .await
            .unwrap(),
        "system"
    );
    tx.commit().await.unwrap();
}

/// A comment waits only for the active pass's slot between rows: a completed slot of an earlier
/// pass neither holds a later pass's comment undelivered nor re-injects it on a retry, and a slot
/// that already got the note row is not noted again.
#[tokio::test]
async fn a_comment_waits_only_for_the_active_pass_slot_between_rows() {
    use crate::agent_messages::{NewMessage, SYSTEM, insert_tx};
    use crate::conversations::{Kind, NewConversation};

    let _guard = crate::util::test::lock_and_init_test_stores().await;
    let store = crate::pipeline::board::store();
    let ws = create_test_workspace("/tmp/comment_await_ws", "comment_await_ws").await;
    let ticket = crate::util::test::TicketBuilder::new(store, &ws)
        .title("T")
        .desc("D")
        .create()
        .await
        .unwrap();
    let conn = &crate::session::store().conn;
    let admin = crate::users::ADMIN_USER_NAME;
    let stage_conv = crate::conversations::ensure_named(
        &NewConversation::new(Kind::Stage)
            .ticket(ticket.clone())
            .workspace(ws.name.clone())
            .account(admin),
    )
    .await
    .unwrap();
    let slot_spec = || {
        NewConversation::new(Kind::StageSlot)
            .role("analyst")
            .workspace(ws.name.clone())
            .account(admin)
            .ticket(ticket.clone())
    };
    let old_slot = crate::conversations::create(&slot_spec()).await.unwrap();
    let live_slot = crate::conversations::create(&slot_spec()).await.unwrap();
    let now = crate::db::now();
    {
        let tx = conn.begin_tx().await.unwrap();
        let phase = serde_json::json!({ "phase": "in_development" });
        let old_stage = insert_tx(
            &tx,
            &NewMessage::new(stage_conv.id.clone(), SYSTEM, "old pass")
                .request(true)
                .workspace(ws.name.clone())
                .work(Some(phase.clone())),
        )
        .await
        .unwrap()
        .unwrap();
        let old_slot_row = insert_tx(
            &tx,
            &NewMessage::new(old_slot.id.clone(), stage_conv.id.clone(), "old task")
                .parent(Some(old_stage))
                .step(Some(0))
                .request(true)
                .workspace(ws.name.clone()),
        )
        .await
        .unwrap()
        .unwrap();
        tx.execute(
            "UPDATE messages SET status = 'done', answer = 'done', finished_at = ?1 \
             WHERE id IN (?2, ?3)",
            crate::db::params![now.as_str(), old_stage, old_slot_row],
        )
        .await
        .unwrap();
        let live_stage = insert_tx(
            &tx,
            &NewMessage::new(stage_conv.id.clone(), SYSTEM, "new pass")
                .request(true)
                .workspace(ws.name.clone())
                .work(Some(phase)),
        )
        .await
        .unwrap()
        .unwrap();
        insert_tx(
            &tx,
            &NewMessage::new(live_slot.id.clone(), stage_conv.id.clone(), "task")
                .parent(Some(live_stage))
                .step(Some(0))
                .request(true)
                .workspace(ws.name.clone()),
        )
        .await
        .unwrap();
        tx.commit().await.unwrap();
    }

    // A comment now goes to the live slot only and is marked delivered: the earlier pass's
    // completed slot does not hold it.
    let tx = conn.begin_tx().await.unwrap();
    let delivered = BoardStore::add_comment_tx(&tx, &ticket, "user:admin", None, "first")
        .await
        .unwrap();
    assert_eq!(delivered, vec![live_slot.id.clone()]);
    let rows = tx
        .query(
            "SELECT id, delivered_at FROM ticket_comments \
             WHERE ticket_id = ?1 AND content = 'first'",
            crate::db::params![ticket.as_str()],
        )
        .await
        .unwrap();
    let first_id: String = rows[0].get(0).unwrap();
    let delivered_at: Option<String> = rows[0].get(1).unwrap();
    assert!(
        delivered_at.is_some(),
        "the live slot was the last delivery"
    );
    assert!(
        crate::pipeline::board::comment_noted_to_tx(&tx, &live_slot.id, &first_id)
            .await
            .unwrap(),
        "the live slot received a note row"
    );
    tx.commit().await.unwrap();

    // The live slot fails: it is between rows, so the next comment waits for its next row.
    let tx = conn.begin_tx().await.unwrap();
    tx.execute(
        "UPDATE messages SET status = 'failed', reason = 'boom', finished_at = ?1 \
         WHERE addressee = ?2",
        crate::db::params![now.as_str(), live_slot.id.clone()],
    )
    .await
    .unwrap();
    assert!(
        crate::pipeline::board::awaiting_slot_conversations_tx(&tx, &ticket)
            .await
            .unwrap(),
        "a slot between rows awaits the comment"
    );
    let delivered = BoardStore::add_comment_tx(&tx, &ticket, "user:admin", None, "second")
        .await
        .unwrap();
    assert!(delivered.is_empty(), "no live slot");
    let rows = tx
        .query(
            "SELECT delivered_at FROM ticket_comments \
             WHERE ticket_id = ?1 AND content = 'second'",
            crate::db::params![ticket.as_str()],
        )
        .await
        .unwrap();
    let pending: Option<String> = rows[0].get(0).unwrap();
    assert!(
        pending.is_none(),
        "the comment waits for the slot's next row"
    );
    tx.commit().await.unwrap();
}

#[test]
fn analysis_slots_deal_the_angles_and_leave_the_verdict_to_the_schema() {
    let ticket = Ticket {
        id: "ws-1".to_string(),
        title: "T".to_string(),
        description: "D".to_string(),
        phase: TicketPhase::Analysis,
        last_transition_actor: String::new(),
        workspace_name: "ws".to_string(),
        created_at: String::new(),
        updated_at: String::new(),
        comments: Vec::new(),
        prerequisites: Vec::new(),
        supersedes: None,
        superseded_by: None,
        commit_hash: None,
        lines_added: None,
        lines_removed: None,
        reporter: "manager".to_string(),
        is_archived: false,
        priority: 1,
        label: crate::pipeline::board::TicketLabel::Feat,
        reviewed_head: None,
        reviewed_tree: None,
        done_at: None,
        bounce_count: 0,
    };
    let slots = super::analysis::slots(&ticket);
    assert_eq!(slots.len(), 2);
    assert!(slots.iter().all(|slot| slot.role == "analyst"));
    assert!(slots.iter().all(|slot| slot.cohort == "analyst"));
    assert!(
        slots
            .iter()
            .all(|slot| !slot.task.contains("Do NOT call any tools"))
    );
    let angles = crate::prompt::load_prompt_sections("analyze/ticket_angles.md");
    assert!(slots[0].task.contains(angles[0].trim()));
    assert!(slots[1].task.contains(angles[1].trim()));
}

#[test]
fn verification_slots_include_reviewers_and_the_tester() {
    let ticket = Ticket {
        id: "ws-1".to_string(),
        title: "T".to_string(),
        description: "D".to_string(),
        phase: TicketPhase::Verification,
        last_transition_actor: String::new(),
        workspace_name: "ws".to_string(),
        created_at: String::new(),
        updated_at: String::new(),
        comments: Vec::new(),
        prerequisites: Vec::new(),
        supersedes: None,
        superseded_by: None,
        commit_hash: None,
        lines_added: None,
        lines_removed: None,
        reporter: "manager".to_string(),
        is_archived: false,
        priority: 1,
        label: crate::pipeline::board::TicketLabel::Feat,
        reviewed_head: None,
        reviewed_tree: None,
        done_at: None,
        bounce_count: 0,
    };
    let profile = Profile::default();
    let reviewer = Staffed::builtin(Slot::Reviewer);
    let tester = Staffed::builtin(Slot::Tester);
    let brief = super::verification::commands_brief(None);
    let count = 2;
    let mut slots = Vec::new();
    for k in 0..count {
        slots.push(super::verification::reviewer_slot(
            &ticket, &profile, &reviewer, &brief, k, count,
        ));
    }
    slots.push(super::verification::tester_slot(
        &ticket, &profile, &tester, &brief,
    ));
    assert_eq!(slots.len(), 3);
    assert_eq!(
        slots
            .iter()
            .filter(|slot| slot.cohort == "reviewer")
            .count(),
        2
    );
    assert_eq!(
        slots.iter().filter(|slot| slot.cohort == "tester").count(),
        1
    );
    assert!(slots.iter().all(|slot| !slot.task.contains("{{")));
    assert!(
        slots
            .iter()
            .all(|slot| slot.role == "reviewer" || slot.role == "qa")
    );
}
