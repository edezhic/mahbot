//! The one consumer: a conversation loop that drains `messages` at round boundaries.
//!
//! One task per model-loop conversation, staying alive while idle. `wake` notifies a registered
//! loop or starts one; the loop drains everything `queued` for its addressee, runs one turn at a
//! time, and completes the turn through [`crate::agent_messages::complete_turn`]. A code kind
//! (`stage`, `run`, `chain`) starts its own body instead — the body is code that joins its
//! children's statuses, not a model round loop.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;

use crate::agent_messages::{self, AgentMessage, Delivery, Destination, TurnResult};
use crate::conversations::{self, Conversation, Kind};
use crate::util::UnwrapPoison;

/// The registered loop notifiers, one per idle model-loop conversation.
static LOOPS: LazyLock<Mutex<HashMap<String, Arc<tokio::sync::Notify>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// The conversations whose code body (stage / run / chain) is live right now.
static CODE_BODIES: LazyLock<Mutex<HashSet<String>>> = LazyLock::new(|| Mutex::new(HashSet::new()));

/// The conversations whose drained batch is being processed right now (from `drain` until
/// `run_turn` returns).
static LIVE_TURNS: LazyLock<Mutex<HashSet<String>>> = LazyLock::new(|| Mutex::new(HashSet::new()));

/// The `running` message rows whose preparation is live right now, per conversation: while any is
/// preparing, the conversation is live and its rows must not be requeued by the sweep until
/// preparation settles them.
static PREPARING_ROWS: LazyLock<Mutex<HashMap<String, HashSet<i64>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Whether a live turn (a model loop or a code body) exists for `conversation`.
#[must_use]
pub(crate) fn is_live(conversation: &str) -> bool {
    crate::agent::registry::AGENT_REGISTRY.contains(conversation)
        || is_code_live(conversation)
        || is_turn_live(conversation)
        || has_preparing_rows(conversation)
}

/// Whether any row is being prepared for `conversation` before it becomes `queued`.
#[must_use]
pub(crate) fn has_preparing_rows(conversation: &str) -> bool {
    PREPARING_ROWS
        .lock()
        .unwrap_poison()
        .contains_key(conversation)
}

/// Whether row `row_id` of `conversation` itself has a live preparation right now.
#[must_use]
pub(crate) fn is_row_preparing(conversation: &str, row_id: i64) -> bool {
    PREPARING_ROWS
        .lock()
        .unwrap_poison()
        .get(conversation)
        .is_some_and(|rows| rows.contains(&row_id))
}

/// Whether any message row is being prepared right now.
#[must_use]
pub(crate) fn any_row_preparing() -> bool {
    !PREPARING_ROWS.lock().unwrap_poison().is_empty()
}

/// Whether a code body is live for `conversation`.
#[must_use]
pub(crate) fn is_code_live(conversation: &str) -> bool {
    CODE_BODIES.lock().unwrap_poison().contains(conversation)
}

/// Whether a drained batch is being processed for `conversation`.
#[must_use]
pub(crate) fn is_turn_live(conversation: &str) -> bool {
    LIVE_TURNS.lock().unwrap_poison().contains(conversation)
}

/// Whether any code body (stage / run / chain) is live right now.
#[must_use]
pub(crate) fn any_code_live() -> bool {
    !CODE_BODIES.lock().unwrap_poison().is_empty()
}

/// Whether any drained batch is being processed right now.
#[must_use]
pub(crate) fn any_turn_live() -> bool {
    !LIVE_TURNS.lock().unwrap_poison().is_empty()
}

/// Every conversation with a live turn or code body right now (the guard's in-process half).
#[must_use]
pub(crate) fn live_conversation_ids() -> Vec<String> {
    let mut ids: Vec<String> = crate::agent::registry::AGENT_REGISTRY
        .list()
        .into_iter()
        .map(|handle| handle.agent_id)
        .collect();
    for id in CODE_BODIES.lock().unwrap_poison().iter() {
        if !ids.contains(id) {
            ids.push(id.clone());
        }
    }
    for id in LIVE_TURNS.lock().unwrap_poison().iter() {
        if !ids.contains(id) {
            ids.push(id.clone());
        }
    }
    for id in PREPARING_ROWS.lock().unwrap_poison().keys() {
        if !ids.contains(id) {
            ids.push(id.clone());
        }
    }
    ids
}

/// Marks one `running` message row (`row_id`) as being prepared for its conversation, and removes
/// it however the preparation ends — normally or by panic.
pub(crate) struct RowPreparationGuard {
    row_id: i64,
    conversation: String,
}

impl RowPreparationGuard {
    pub(crate) fn new(row_id: i64, conversation: &str) -> Self {
        PREPARING_ROWS
            .lock()
            .unwrap_poison()
            .entry(conversation.to_string())
            .or_default()
            .insert(row_id);
        Self {
            row_id,
            conversation: conversation.to_string(),
        }
    }
}

impl Drop for RowPreparationGuard {
    fn drop(&mut self) {
        let mut preparing = PREPARING_ROWS.lock().unwrap_poison();
        if let Some(rows) = preparing.get_mut(&self.conversation) {
            rows.remove(&self.row_id);
            if rows.is_empty() {
                preparing.remove(&self.conversation);
            }
        }
    }
}

/// Wake the conversation: notify a registered loop, start one, or start a code body. The lookup
/// runs on its own task, so a code body that wakes another conversation never makes its own future
/// depend on itself.
pub(crate) fn wake(conversation: &str) {
    let conversation = conversation.to_string();
    tokio::spawn(async move {
        wake_inner(&conversation).await;
    });
}

#[expect(clippy::similar_names)]
async fn wake_inner(conversation: &str) {
    let conn = &crate::session::store().conn;
    let mut attempts = 0;
    let conv = loop {
        match conversations::get(conn, conversation).await {
            Ok(Some(conv)) => break conv,
            Ok(None) => return,
            Err(e) => {
                attempts += 1;
                if attempts >= 3 {
                    tracing::warn!(
                        conversation = %conversation,
                        error = %e,
                        "Conversation loop: failed to read the conversation to wake"
                    );
                    return;
                }
                tokio::time::sleep(Duration::from_millis(200)).await;
            }
        }
    };
    if conv.kind.is_code() {
        ensure_code_body(conv).await;
        return;
    }
    if let Some(notify) = LOOPS.lock().unwrap_poison().get(conversation).cloned() {
        notify.notify_one();
        return;
    }
    spawn_loop(conv);
}

/// Removes a loop's id from `LOOPS` however the loop ends — normally or by panic.
struct LoopGuard(String);

impl Drop for LoopGuard {
    fn drop(&mut self) {
        LOOPS.lock().unwrap_poison().remove(&self.0);
    }
}

fn spawn_loop(conv: Conversation) {
    let notify = Arc::new(tokio::sync::Notify::new());
    {
        let mut loops = LOOPS.lock().unwrap_poison();
        if let Some(existing) = loops.get(&conv.id) {
            existing.notify_one();
            return;
        }
        loops.insert(conv.id.clone(), Arc::clone(&notify));
    }
    // The message that woke the loop is already queued: let the first wait resolve at once.
    notify.notify_one();
    let guard = LoopGuard(conv.id.clone());
    tokio::spawn(async move {
        let _guard = guard;
        conversation_loop(conv, notify).await;
    });
}

#[expect(clippy::similar_names)]
async fn conversation_loop(conv: Conversation, notify: Arc<tokio::sync::Notify>) {
    let shutdown = crate::shutdown::shutdown_token();
    'outer: loop {
        if shutdown.is_cancelled() || crate::shutdown::aborting() {
            break;
        }
        tokio::select! {
            () = notify.notified() => {}
            () = tokio::time::sleep(Duration::from_secs(5)) => {}
            () = shutdown.cancelled() => break,
        }
        if shutdown.is_cancelled() || crate::shutdown::aborting() {
            break;
        }
        let conn = &crate::session::store().conn;
        let current = match conversations::get(conn, &conv.id).await {
            Ok(Some(current)) => current,
            Ok(None) => break,
            Err(e) => {
                tracing::warn!(
                    conversation = %conv.id,
                    error = %e,
                    "Conversation loop: failed to read the conversation"
                );
                continue;
            }
        };
        if current.kind.is_code() {
            break;
        }
        if agent_messages::pause_blocks(&current).await {
            // A paused conversation waits for a wake (unpause calls `wake_workspace`, which wakes
            // every conversation with queued/running rows) until the pause lifts; a deleted
            // conversation ends its loop.
            loop {
                if shutdown.is_cancelled() || crate::shutdown::aborting() {
                    break 'outer;
                }
                tokio::select! {
                    () = notify.notified() => {}
                    () = shutdown.cancelled() => break 'outer,
                    () = tokio::time::sleep(PAUSED_RECHECK) => {}
                }
                match conversations::get(conn, &conv.id).await {
                    Ok(Some(current)) => {
                        if !agent_messages::pause_blocks(&current).await {
                            break;
                        }
                    }
                    Ok(None) => break 'outer,
                    Err(_) => {}
                }
            }
        }
        loop {
            if crate::shutdown::aborting() || agent_messages::pause_blocks(&current).await {
                break;
            }
            let _turn = TurnGuard::new(&conv.id);
            let batch = match agent_messages::drain(&conv.id).await {
                Ok(batch) => batch,
                Err(e) => {
                    tracing::error!(
                        conversation = %conv.id,
                        error = %e,
                        "Conversation loop: failed to drain messages"
                    );
                    break;
                }
            };
            if batch.is_empty() {
                break;
            }
            if run_turn(&current, batch).await == TurnRetry::Later {
                // A transient read error: wait for the outer timeout before trying again.
                break;
            }
            if shutdown.is_cancelled() || crate::shutdown::aborting() {
                break;
            }
        }
    }
}

/// How long a paused conversation sleeps before re-reading its conversation and its pause.
const PAUSED_RECHECK: Duration = Duration::from_mins(1);

/// Whether the conversation loop should try the conversation again right away or wait.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TurnRetry {
    Now,
    Later,
}

/// Marks a conversation live while a drained batch is processed, and removes it however the turn
/// ends — normally or by panic.
pub(crate) struct TurnGuard(String);

impl TurnGuard {
    pub(crate) fn new(conversation: &str) -> Self {
        LIVE_TURNS
            .lock()
            .unwrap_poison()
            .insert(conversation.to_string());
        Self(conversation.to_string())
    }
}

impl Drop for TurnGuard {
    fn drop(&mut self) {
        LIVE_TURNS.lock().unwrap_poison().remove(&self.0);
    }
}

/// Run one model turn for the conversation over the drained batch.
async fn run_turn(conv: &Conversation, batch: Vec<AgentMessage>) -> TurnRetry {
    // The turn takes its context from the active row, and with none — from the conversation.
    let active = batch.first();
    let mut effective = conv.clone();
    if let Some(row) = active {
        if !row.workspace.is_empty() {
            effective.workspace.clone_from(&row.workspace);
        }
        if !row.account.is_empty() {
            effective.account.clone_from(&row.account);
        }
    }
    let folder = effective.folder();
    let ws = match crate::users::resolve_workspace(&folder).await {
        Ok(Some(ws)) => ws,
        Ok(None) => {
            fail_rows(&conv.id, "the conversation's workspace no longer exists").await;
            return TurnRetry::Now;
        }
        Err(e) => {
            // A read error is transient: return the rows to `queued` without spending an attempt
            // and try again after the loop's timeout.
            tracing::warn!(
                conversation = %conv.id,
                error = %e,
                "Conversation loop: could not read the workspace"
            );
            requeue(&conv.id).await;
            return TurnRetry::Later;
        }
    };
    let Some(role) = effective.role() else {
        fail_rows(&conv.id, "the conversation has no role").await;
        return TurnRetry::Now;
    };
    let work = work_for_conversation(&effective).await;
    let typing = (effective.kind == Kind::Assistant && !effective.account.is_empty())
        .then(|| crate::channels::TypingIndicator::start(&effective.account));
    let outcome =
        crate::agent::run_conversation_turn(&effective, &ws, role, batch, work.clone()).await;
    // Stop the cue as soon as the turn is over, before the answer is delivered: a late stop can
    // never follow it.
    drop(typing);
    match outcome {
        crate::agent::TurnOutcome::Answered(answer) => {
            if let Err(e) = finish_turn(&conv.id, TurnResult::answered(answer)).await {
                tracing::error!(
                    conversation = %conv.id,
                    error = %e,
                    "Conversation loop: failed to complete a turn"
                );
            } else {
                crate::agent::post_round_compaction(&effective, &ws, role, &work).await;
            }
        }
        crate::agent::TurnOutcome::Failed {
            reason,
            transient,
            details,
        } => {
            let result = if transient {
                TurnResult::failed_transient(reason).with_details(details)
            } else {
                TurnResult::failed(reason).with_details(details)
            };
            if let Err(e) = finish_turn(&conv.id, result).await {
                tracing::error!(
                    conversation = %conv.id,
                    error = %e,
                    "Conversation loop: failed to settle a failed turn"
                );
            }
        }
        crate::agent::TurnOutcome::Requeue => requeue(&conv.id).await,
        crate::agent::TurnOutcome::Cut => {
            // A force-cut turn leaves its rows `running`: the sweep lifts them and counts a death.
        }
    }
    TurnRetry::Now
}

/// Return the conversation's `running` rows to `queued` without spending an attempt.
async fn requeue(conversation: &str) {
    if let Err(e) = agent_messages::requeue_running(conversation).await {
        tracing::warn!(
            conversation = %conversation,
            error = %e,
            "Conversation loop: failed to requeue running rows"
        );
    }
}

/// The root of a row's parent chain: the row whose own `parent` is `None`.
async fn root_row(conn: &crate::db::Connection, mut row: AgentMessage) -> Option<AgentMessage> {
    let mut seen = HashSet::new();
    while let Some(parent_id) = row.parent {
        if !seen.insert(parent_id) {
            return None;
        }
        row = agent_messages::get(conn, parent_id).await.ok()??;
    }
    Some(row)
}

/// The work descriptor a conversation's turn carries: a stage-slot carries its ticket from the
/// newest row whose parent chain reaches a stage conversation.
#[expect(clippy::similar_names)]
async fn work_for_conversation(conv: &Conversation) -> crate::work_unit::WorkUnit {
    if conv.kind == Kind::StageSlot {
        let conn = &crate::session::store().conn;
        if let Ok(rows) = agent_messages::rows_for(conn, &conv.id).await {
            for row in rows.into_iter().rev() {
                let Some(root) = root_row(conn, row).await else {
                    continue;
                };
                let Ok(Some(stage)) = conversations::get(conn, &root.addressee).await else {
                    continue;
                };
                if stage.kind == Kind::Stage && !stage.ticket.is_empty() {
                    if let Ok(Some(ticket)) = crate::pipeline::board::store()
                        .get_ticket(&stage.ticket)
                        .await
                    {
                        return crate::work_unit::WorkUnit::of_ticket(std::sync::Arc::new(ticket));
                    }
                    return crate::work_unit::WorkUnit::Ticket {
                        id: stage.ticket,
                        title: None,
                        board: None,
                    };
                }
            }
        }
    }
    crate::work_unit::WorkUnit::of_conversation(conv)
}

/// Settle the turn and deliver its answer after commit.
async fn finish_turn(conversation: &str, result: TurnResult) -> anyhow::Result<()> {
    let deliveries = agent_messages::complete_turn(conversation, result).await?;
    perform_deliveries(deliveries).await;
    Ok(())
}

/// Perform the post-commit deliveries: wake conversation targets, and for a user chat broadcast the
/// row to the GUI and send it to the user's channels, best-effort. A silent channel (`agents_api`)
/// is not broadcast and not delivered — the row is all it gets.
pub(crate) async fn perform_deliveries(deliveries: Vec<Delivery>) {
    for delivery in deliveries {
        match &delivery.destination {
            Destination::Conversation(target) => wake(target),
            Destination::UserChat { user } => {
                if crate::chat::is_silent_channel(&delivery.channel) {
                    continue;
                }
                let Some(row_id) = delivery.row_id else {
                    continue;
                };
                let (created_at, status) =
                    crate::agent_messages::get(&crate::session::store().conn, row_id)
                        .await
                        .ok()
                        .flatten()
                        .map_or_else(
                            || (crate::db::now(), String::new()),
                            |row| (row.created_at, row.status.as_str().to_string()),
                        );
                let (arrived, lost, refs) =
                    crate::channels::deliver_row(crate::channels::RowDelivery {
                        message_id: row_id,
                        user,
                        text: &delivery.text,
                        channel: &delivery.channel,
                        status: &status,
                        direction: crate::ChatDirection::Agent,
                        role: delivery.role.clone(),
                        correlation: None,
                        reply_to: None,
                        timestamp: &created_at,
                        workspaces: &delivery.workspaces,
                    })
                    .await;
                crate::chat::append_channel_refs(row_id, refs).await;
                announce_media_failures(user, arrived, lost).await;
            }
        }
    }
}

/// Fail every unfinished row of a conversation that cannot run at all, notifying the sender of a
/// failed top-level request row after commit. A cleanup conversation frees each failed row's run
/// folder after commit.
async fn fail_rows(conversation: &str, reason: &str) {
    let conn = &crate::session::store().conn;
    let Ok(mut rows) = agent_messages::unfinished_for(conn, conversation).await else {
        return;
    };
    rows.retain(|row| !agent_messages::awaits_preparation(row));
    if rows.is_empty() {
        return;
    }
    let conversation_id = conversation.to_string();
    let reason = reason.to_string();
    let result = crate::db::write_tx(conn, move |tx| {
        let rows = rows.clone();
        let reason = reason.clone();
        let conversation = conversation_id.clone();
        Box::pin(async move {
            let current = conversations::get_tx(tx, &conversation).await?;
            let role_label = current
                .as_ref()
                .and_then(Conversation::role)
                .map(|role| role.as_str().to_string())
                .unwrap_or_default();
            let cleanup = current
                .as_ref()
                .is_some_and(|current| current.kind == Kind::Cleanup);
            let mut deliveries = Vec::new();
            let mut cleanup_works = Vec::new();
            let mut failed_rows = Vec::new();
            for row in &rows {
                if !agent_messages::fail_row_tx(tx, row.id, &reason).await? {
                    continue;
                }
                failed_rows.push(row.clone());
                if cleanup {
                    cleanup_works.push(row.work.clone());
                }
                if row.is_request
                    && row.parent.is_none()
                    && let Some(delivery) =
                        agent_messages::notify_failed_request_tx(tx, row, &reason, &role_label)
                            .await?
                {
                    deliveries.push(delivery);
                }
            }
            Ok::<
                (
                    Vec<Delivery>,
                    Vec<Option<serde_json::Value>>,
                    Vec<AgentMessage>,
                ),
                anyhow::Error,
            >((deliveries, cleanup_works, failed_rows))
        })
    })
    .await;
    match result {
        Ok((deliveries, cleanup_works, failed_rows)) => {
            for row in &failed_rows {
                crate::chat::announce_row_status(row, agent_messages::Status::Failed);
            }
            for work in &cleanup_works {
                crate::agent_messages::free_cleanup_folder(work.as_ref()).await;
            }
            perform_deliveries(deliveries).await;
        }
        Err(e) => {
            tracing::warn!(
                conversation = %conversation,
                error = %e,
                "Conversation loop: failed to fail unfinished rows"
            );
        }
    }
}

/// Media-failure markers already announced, per conversation: the in-memory dedup keeps a repeated
/// refused marker from pinging the assistant every turn.
static ANNOUNCED_MEDIA_FAILURES: LazyLock<Mutex<HashMap<String, Vec<String>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// How many announced markers one conversation remembers.
const ANNOUNCED_MEDIA_FAILURES_PER_CONVERSATION: usize = 16;

/// Filter `candidates` against `seen` (the already-announced markers plus every marker kept so
/// far) and record each kept marker in `seen`, so one marker appears at most once.
fn fresh_media_failures(
    seen: &mut Vec<String>,
    candidates: Vec<crate::channels::RefusedMarker>,
) -> Vec<crate::channels::RefusedMarker> {
    candidates
        .into_iter()
        .filter(|failure| {
            if seen.contains(&failure.marker) {
                return false;
            }
            seen.push(failure.marker.clone());
            true
        })
        .collect()
}

/// Record markers as announced, skipping the already-remembered ones and keeping the window capped.
fn record_media_failures(announced: &mut Vec<String>, markers: &[crate::channels::RefusedMarker]) {
    for failure in markers {
        if !announced.contains(&failure.marker) {
            announced.push(failure.marker.clone());
        }
    }
    while announced.len() > ANNOUNCED_MEDIA_FAILURES_PER_CONVERSATION {
        announced.remove(0);
    }
}

/// Place one durable media-failure note (`sender = system`, `is_request = false`) into the user's
/// assistant conversation, creating the conversation in the same transaction as the row: the
/// assistant's next turn answers to the owner's chat and channels. Returns the conversation id to
/// record the markers under, or `None` when the send failed.
async fn place_media_failure_note(
    user: &str,
    failures: &[crate::channels::RefusedMarker],
    undelivered: bool,
) -> Option<String> {
    let lines = failures
        .iter()
        .map(|failure| format!("- {}: {}", failure.marker, failure.reason))
        .collect::<Vec<_>>()
        .join("\n");
    let asset = if undelivered {
        "media_failure_note_undelivered.md"
    } else {
        "media_failure_note.md"
    };
    let content = crate::prompt::substitute(
        &crate::prompt::load_prompt(asset),
        &[("{{failures}}", &lines)],
    );
    let account = user.to_string();
    let placed = crate::db::write_tx(&crate::session::store().conn, move |tx| {
        let account = account.clone();
        let content = content.clone();
        Box::pin(async move {
            let conv = crate::agent_messages::assistant_conversation_tx(tx, &account).await?;
            let message = crate::agent_messages::NewMessage::new(
                conv.id.clone(),
                crate::agent_messages::SYSTEM,
                content,
            )
            .request(false)
            .workspace(conv.folder())
            .account(account.as_str());
            crate::agent_messages::insert_tx(tx, &message).await?;
            Ok::<String, anyhow::Error>(conv.id)
        })
    })
    .await;
    match placed {
        Ok(conv_id) => {
            crate::agent_messages::wake(&conv_id);
            Some(conv_id)
        }
        Err(e) => {
            tracing::warn!(user = %user, error = %e, "Failed to place a media-failure note");
            None
        }
    }
}

/// Forget the announced media-failure markers of a conversation whose rows are being cleared.
pub(crate) fn forget_media_failures(conversation: &str) {
    ANNOUNCED_MEDIA_FAILURES
        .lock()
        .unwrap_poison()
        .remove(conversation);
}

/// Place a durable media-failure note when a channel refused a marker: the assistant's next turn
/// answers to the owner's chat and channels. Undelivered markers get the undelivered note and
/// arrived markers the arrived note; both are deduplicated against the remembered set and recorded
/// only after their note's send succeeded.
pub(crate) async fn announce_media_failures(
    user: &str,
    arrived: Vec<crate::channels::RefusedMarker>,
    lost: Vec<crate::channels::RefusedMarker>,
) {
    if arrived.is_empty() && lost.is_empty() {
        return;
    }
    let existing = crate::conversations::find_named(
        &crate::session::store().conn,
        &crate::conversations::NewConversation::new(crate::conversations::Kind::Assistant)
            .account(user),
    )
    .await
    .ok()
    .flatten();
    let (fresh_lost, fresh_arrived) = {
        let announced = ANNOUNCED_MEDIA_FAILURES.lock().unwrap_poison();
        let mut seen = existing
            .as_ref()
            .and_then(|conv| announced.get(&conv.id).cloned())
            .unwrap_or_default();
        // The undelivered notice is the more severe: a marker refused on both an arrived and a
        // lost binding is announced as undelivered once.
        let fresh_lost = fresh_media_failures(&mut seen, lost);
        let fresh_arrived = fresh_media_failures(&mut seen, arrived);
        (fresh_lost, fresh_arrived)
    };
    let mut conv_id = existing.map(|conv| conv.id);
    let mut recorded = Vec::new();
    if !fresh_lost.is_empty()
        && let Some(id) = place_media_failure_note(user, &fresh_lost, true).await
    {
        conv_id = Some(id);
        recorded.extend(fresh_lost);
    }
    if !fresh_arrived.is_empty()
        && let Some(id) = place_media_failure_note(user, &fresh_arrived, false).await
    {
        conv_id = Some(id);
        recorded.extend(fresh_arrived);
    }
    if let Some(id) = conv_id
        && !recorded.is_empty()
    {
        let mut announced = ANNOUNCED_MEDIA_FAILURES.lock().unwrap_poison();
        let entry = announced.entry(id).or_default();
        record_media_failures(entry, &recorded);
    }
}

/// Removes a code body's id from `CODE_BODIES` however the body ends — normally or by panic.
struct CodeBodyGuard(String);

impl Drop for CodeBodyGuard {
    fn drop(&mut self) {
        CODE_BODIES.lock().unwrap_poison().remove(&self.0);
    }
}

/// Start a code body (stage / run / chain) when none is live, returning whether one started.
#[expect(clippy::similar_names)]
async fn ensure_code_body(conv: Conversation) -> bool {
    let conn = &crate::session::store().conn;
    loop {
        // The claim is atomic under the lock: two wake paths cannot both start one body.
        if !CODE_BODIES.lock().unwrap_poison().insert(conv.id.clone()) {
            return false;
        }
        // A code conversation starts only when it has an unfinished top-level row.
        let has_row = agent_messages::active_top_level_row(conn, &conv.id)
            .await
            .ok()
            .flatten()
            .is_some();
        if has_row {
            let guard = CodeBodyGuard(conv.id.clone());
            tokio::spawn(async move {
                let _guard = guard;
                match conv.kind {
                    Kind::Stage => crate::pipeline::stage_engine::run(&conv).await,
                    Kind::Run => crate::agent::run_engine::run(&conv).await,
                    Kind::Chain => crate::agent::chain_engine::run(&conv).await,
                    _ => {}
                }
            });
            return true;
        }
        // No row: release the claim. A row committed while the claim was held had its wake
        // dropped on the claim, so re-check it before giving up.
        CODE_BODIES.lock().unwrap_poison().remove(&conv.id);
        if agent_messages::active_top_level_row(conn, &conv.id)
            .await
            .ok()
            .flatten()
            .is_none()
        {
            return false;
        }
    }
}

/// Unpause: requeue running rows without a live turn and wake every conversation with queued or
/// running rows of `workspace` (a code kind starts its body). The workspace predicate is the
/// row-aware one `pause_blocks` and `requeue_running_in` use: a row's own workspace, else the
/// conversation's.
pub(crate) async fn wake_workspace(workspace: &str) {
    let conn = &crate::session::store().conn;
    let Ok(ids) = conn
        .query_map_strict(
            "SELECT DISTINCT c.id FROM conversations c \
             JOIN messages m ON m.addressee = c.id \
             WHERE m.status IN ('queued', 'running') \
               AND (m.workspace = ?1 OR (m.workspace = '' AND c.workspace = ?1))",
            crate::db::params![workspace],
            |row| row.get::<String>(0),
        )
        .await
    else {
        return;
    };
    for id in ids {
        if !is_live(&id) {
            let _ = agent_messages::requeue_running_in(&id, workspace).await;
        }
        agent_messages::wake(&id);
    }
}

/// Run the periodic sweep (boot and once a minute): lift dead running rows, expire conversations
/// and old messages, wake every conversation with queued rows unless its pause holds them, and
/// settle a discovery pass whose finalization failed on a transient error.
pub(crate) async fn sweep_tick() {
    if let Err(e) = agent_messages::sweep().await {
        tracing::warn!(error = %e, "Message sweep failed");
    }
    // Before the TTL cleanup deletes a cleanup conversation: its stopped rows' folders are freed
    // while the conversation is still there to find them.
    agent_messages::settle_cleanups().await;
    if let Err(e) = conversations::cleanup_expired().await {
        tracing::warn!(error = %e, "Conversation TTL cleanup failed");
    }
    if let Err(e) = agent_messages::age_cleanup().await {
        tracing::warn!(error = %e, "Message age cleanup failed");
    }
    // A discovery pass whose finalization failed on a transient error is retried here.
    crate::workspace::finalize_pending_discovery_passes().await;
}

/// Requeue the running rows of paused workspaces whose turn is not live (a boot while paused): every
/// kind, so a continuing conversation (manager, discovery, run-agent, an analyze round, a research
/// run of role `manager`) continues after the requeue while a waiting one parks. The every-minute
/// sweep does not touch paused workspaces.
pub(crate) async fn requeue_paused_running() {
    let conn = &crate::session::store().conn;
    let Ok(paused) = conn
        .query_map_strict("SELECT name FROM workspaces WHERE paused = 1", (), |row| {
            row.get::<String>(0)
        })
        .await
    else {
        return;
    };
    for workspace in paused {
        let Ok(addressees) = conn
            .query_map_strict(
                "SELECT DISTINCT m.addressee FROM messages m \
                 JOIN conversations c ON c.id = m.addressee \
                 WHERE m.status = 'running' \
                   AND (m.workspace = ?1 OR (m.workspace = '' AND c.workspace = ?1))",
                crate::db::params![workspace.as_str()],
                |row| row.get::<String>(0),
            )
            .await
        else {
            continue;
        };
        for addressee in addressees {
            if is_live(&addressee) {
                continue;
            }
            let _ = agent_messages::requeue_running_in(&addressee, &workspace).await;
            agent_messages::wake(&addressee);
        }
    }
}

/// Wake a registered conversation loop, if one exists, so it re-reads its conversation (a paused
/// loop exits when its conversation is deleted).
pub(crate) fn notify_loop(conversation: &str) {
    if let Some(notify) = LOOPS.lock().unwrap_poison().get(conversation) {
        notify.notify_one();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn marker(name: &str) -> crate::channels::RefusedMarker {
        crate::channels::RefusedMarker::new(name, "refused")
    }

    #[test]
    fn a_turn_guard_marks_the_conversation_live_until_dropped() {
        let id = "test-conversation-loop-turn-guard";
        assert!(!is_turn_live(id));
        {
            let _guard = TurnGuard::new(id);
            assert!(is_turn_live(id));
            assert!(is_live(id));
            assert!(live_conversation_ids().iter().any(|live| live == id));
        }
        assert!(!is_turn_live(id));
        assert!(!is_live(id));
        assert!(!live_conversation_ids().iter().any(|live| live == id));
    }

    #[test]
    fn a_row_preparation_guard_marks_the_conversation_and_its_row_live_until_dropped() {
        let id = "test-conversation-loop-row-preparation";
        assert!(!has_preparing_rows(id));
        {
            let _guard = RowPreparationGuard::new(1, id);
            assert!(has_preparing_rows(id));
            assert!(is_row_preparing(id, 1));
            assert!(is_live(id));
            assert!(live_conversation_ids().iter().any(|live| live == id));
            {
                let _second = RowPreparationGuard::new(2, id);
                assert!(has_preparing_rows(id));
                assert!(is_row_preparing(id, 2));
            }
            assert!(
                has_preparing_rows(id),
                "an overlapping preparation keeps the conversation live"
            );
            assert!(
                is_row_preparing(id, 1) && !is_row_preparing(id, 2),
                "dropping one row's guard leaves the other row preparing"
            );
        }
        assert!(!has_preparing_rows(id));
        assert!(!is_row_preparing(id, 1));
        assert!(!is_live(id));
        assert!(!live_conversation_ids().iter().any(|live| live == id));
    }

    #[test]
    fn a_code_body_guard_marks_the_conversation_live_until_dropped() {
        let id = "test-conversation-loop-code-body";
        assert!(!is_code_live(id));
        CODE_BODIES.lock().unwrap_poison().insert(id.to_string());
        {
            let _guard = CodeBodyGuard(id.to_string());
            assert!(is_code_live(id));
            assert!(is_live(id));
            assert!(any_code_live());
            assert!(live_conversation_ids().iter().any(|live| live == id));
        }
        assert!(!is_code_live(id));
        assert!(!is_live(id));
        assert!(!live_conversation_ids().iter().any(|live| live == id));
    }

    #[test]
    fn fresh_media_failures_skips_announced_markers_and_keeps_one_copy_of_each() {
        let mut seen = vec!["old".to_string()];
        let fresh =
            fresh_media_failures(&mut seen, vec![marker("old"), marker("new"), marker("new")]);
        assert_eq!(fresh.len(), 1);
        assert_eq!(fresh[0].marker, "new");
        assert_eq!(seen, vec!["old".to_string(), "new".to_string()]);
        assert!(
            fresh_media_failures(&mut seen, vec![marker("new")]).is_empty(),
            "a marker seen once is not kept again"
        );
        // A marker appearing in both the arrived and the lost lists is announced once.
        let mut seen = Vec::new();
        let arrived = fresh_media_failures(&mut seen, vec![marker("both")]);
        let lost = fresh_media_failures(&mut seen, vec![marker("both")]);
        assert_eq!(arrived.len(), 1);
        assert!(lost.is_empty());
    }

    #[test]
    fn record_media_failures_skips_known_markers_and_caps_the_remembered_window() {
        let mut announced = vec!["old".to_string()];
        record_media_failures(&mut announced, &[marker("old"), marker("new")]);
        assert_eq!(announced, vec!["old".to_string(), "new".to_string()]);

        let mut announced = Vec::new();
        for index in 0..(ANNOUNCED_MEDIA_FAILURES_PER_CONVERSATION + 2) {
            let arrived = vec![marker(&format!("marker-{index}"))];
            record_media_failures(&mut announced, &arrived);
        }
        assert_eq!(announced.len(), ANNOUNCED_MEDIA_FAILURES_PER_CONVERSATION);
        assert_eq!(announced[0], "marker-2", "the oldest markers are evicted");
    }

    #[test]
    fn an_idle_conversation_is_not_live() {
        let id = "test-conversation-loop-idle";
        assert!(!is_live(id));
        assert!(!is_turn_live(id));
        assert!(!is_code_live(id));
    }
}
