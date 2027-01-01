//! One message record for every message and every piece of work addressed to a conversation.
//!
//! `messages` is the single durable record: the same row is the message the model reads and
//! — when its sender awaits an answer (`is_request`) — the work record `agents result` reads. One
//! write path ([`send`] / [`insert_tx`]), one status vocabulary ([`Status`]): a model-loop turn
//! drains its rows at the round boundary ([`drain`]), a code kind marks its row `running`
//! ([`code_step`]), and a turn settles its rows through [`complete_turn`].
//!
//! Statuses are exactly five: `queued`, `running`, `done`, `failed`, `stopped`. Transitions are
//! conditional updates on the expected status; a row may be inserted already `done`, a `done` row
//! may fail ([`fail_done_row_tx`]), a `failed` row may be requeued ([`requeue_failed_row`]), and
//! `stopped` is terminal.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use anyhow::{Context as _, Result};
use serde_json::Value;

use crate::conversations::{self, Conversation, Kind};
use crate::db::{self, Connection, Row, TxGuard, params};

/// The sender name of the system.
pub(crate) const SYSTEM: &str = "system";

/// The prefix of a user sender: `user:<name>`.
const USER_PREFIX: &str = "user:";

/// Age after which a finished row is deleted (30 days).
const FINISHED_RETENTION_DAYS: i64 = 30;
/// Age after which a still-queued row expires (30 days).
const QUEUED_EXPIRY_DAYS: i64 = 30;
/// Longest a planned handover waits for a code body's children to stop.
const HANDOVER_CAP_SECS: u64 = 60;
/// At most this many rows per slot (each up to three executions).
pub(crate) const MAX_SLOT_ROWS: usize = 3;
/// The retries a failed row gets before it stays failed (two retries, three attempts in all).
pub(crate) const MAX_ROW_RETRIES: u32 = 2;

/// The five statuses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Status {
    Queued,
    Running,
    Done,
    Failed,
    Stopped,
}

impl Status {
    #[must_use]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Done => "done",
            Self::Failed => "failed",
            Self::Stopped => "stopped",
        }
    }

    #[must_use]
    pub(crate) fn parse(raw: &str) -> Option<Self> {
        match raw {
            "queued" => Some(Self::Queued),
            "running" => Some(Self::Running),
            "done" => Some(Self::Done),
            "failed" => Some(Self::Failed),
            "stopped" => Some(Self::Stopped),
            _ => None,
        }
    }

    #[must_use]
    pub(crate) const fn is_terminal(self) -> bool {
        matches!(self, Self::Done | Self::Failed | Self::Stopped)
    }

    #[must_use]
    pub(crate) const fn is_unfinished(self) -> bool {
        matches!(self, Self::Queued | Self::Running)
    }
}

/// The `work` key of a row whose content is still being prepared out of band: the row is held
/// `running` with safe placeholder text and becomes `queued` only when preparation settles it.
/// Generic row transitions (re-queue, fail, complete) leave such a row alone.
pub(crate) const PREPARING_WORK_KEY: &str = "preparing";

/// Whether `row` is held `running` while its content is still being prepared.
#[must_use]
pub(crate) fn awaits_preparation(row: &AgentMessage) -> bool {
    row.work
        .as_ref()
        .is_some_and(|work| work.get(PREPARING_WORK_KEY).is_some())
}

/// One row of `messages`.
#[derive(Debug, Clone)]
pub(crate) struct AgentMessage {
    pub id: i64,
    pub parent: Option<i64>,
    pub addressee: String,
    pub sender: String,
    pub text: String,
    pub workspace: String,
    pub account: String,
    pub channel: String,
    pub is_request: bool,
    pub work: Option<Value>,
    pub status: Status,
    pub answer: Option<String>,
    pub reason: Option<String>,
    pub retry_count: i64,
    /// Returned to `queued` after its work had already started — a resumed row, not a new message.
    pub resumed: bool,
    pub created_at: String,
    pub updated_at: String,
    pub finished_at: Option<String>,
    /// The message being replied to (a thread link; a row's thread link is `parent` when present,
    /// else `reply_to`).
    pub reply_to: Option<i64>,
    /// Structured failure details a failed row carries, when known.
    pub failure_class: Option<String>,
    pub failure_attempts: Option<usize>,
    pub failure_error: Option<String>,
}

crate::columns! {
    pub(crate) MESSAGE_COLUMNS [AM] {
        ID           => "id",
        PARENT       => "parent",
        ADDRESSEE    => "addressee",
        SENDER       => "sender",
        TEXT         => "text",
        WORKSPACE    => "workspace",
        ACCOUNT      => "account",
        CHANNEL      => "channel",
        IS_REQUEST   => "is_request",
        WORK         => "work",
        STATUS       => "status",
        ANSWER       => "answer",
        REASON       => "reason",
        RETRY_COUNT  => "retry_count",
        RESUMED      => "resumed",
        CREATED_AT   => "created_at",
        UPDATED_AT   => "updated_at",
        FINISHED_AT  => "finished_at",
        REPLY_TO     => "reply_to",
        FAILURE_CLASS    => "failure_class",
        FAILURE_ATTEMPTS => "failure_attempts",
        FAILURE_ERROR    => "failure_error"
    }
}

pub(crate) fn from_row(row: &Row) -> Result<AgentMessage> {
    let status_raw: String = row.get(COL_AM_STATUS)?;
    let status = Status::parse(&status_raw)
        .ok_or_else(|| anyhow::anyhow!("unknown messages status '{status_raw}'"))?;
    let work_raw: Option<String> = row.get(COL_AM_WORK)?;
    let work = work_raw
        .as_deref()
        .filter(|raw| !raw.is_empty())
        .map(serde_json::from_str)
        .transpose()
        .context("messages.work is not valid JSON")?;
    Ok(AgentMessage {
        id: row.get(COL_AM_ID)?,
        parent: row.get(COL_AM_PARENT)?,
        addressee: row.get(COL_AM_ADDRESSEE)?,
        sender: row.get(COL_AM_SENDER)?,
        text: row.get(COL_AM_TEXT)?,
        workspace: row.get(COL_AM_WORKSPACE)?,
        account: row.get(COL_AM_ACCOUNT)?,
        channel: row.get(COL_AM_CHANNEL)?,
        is_request: row.get::<i64>(COL_AM_IS_REQUEST)? != 0,
        work,
        status,
        answer: row.get(COL_AM_ANSWER)?,
        reason: row.get(COL_AM_REASON)?,
        retry_count: row.get(COL_AM_RETRY_COUNT)?,
        resumed: row.get::<i64>(COL_AM_RESUMED)? != 0,
        created_at: row.get(COL_AM_CREATED_AT)?,
        updated_at: row.get(COL_AM_UPDATED_AT)?,
        finished_at: row.get(COL_AM_FINISHED_AT)?,
        reply_to: row.get(COL_AM_REPLY_TO)?,
        failure_class: row.get(COL_AM_FAILURE_CLASS)?,
        failure_attempts: row
            .get::<Option<i64>>(COL_AM_FAILURE_ATTEMPTS)?
            .and_then(|n| usize::try_from(n).ok()),
        failure_error: row.get(COL_AM_FAILURE_ERROR)?,
    })
}

/// The structured failure details a failed row carries, when they are known. A `done` row carries
/// them only when it settled a fail-open extraction with its raw answer.
#[derive(Debug, Clone, Default)]
pub(crate) struct FailureDetails {
    pub class: Option<crate::retry::FailureClass>,
    pub attempts: Option<usize>,
    pub error: Option<String>,
}

impl FailureDetails {
    /// Details from an error chain: a provider-classified failure records its class and attempt
    /// count, and every failure records its error text; an unclassified failure leaves class and
    /// attempts empty.
    #[must_use]
    pub(crate) fn from_error(error: &anyhow::Error, label: &str) -> Self {
        Self {
            class: crate::agent::failure_class_from_error(error),
            attempts: crate::agent::failure_attempts_from_error(error).filter(|n| *n > 0),
            error: Some(crate::util::failure_detail(&format!("{error:#}"), label)),
        }
    }

    /// The failure's wording for a fail-open warning, naming the telemetry failure class rather
    /// than the generic outer context.
    #[must_use]
    pub(crate) fn cause(&self) -> String {
        let Some(class) = self.class else {
            return self.error.as_deref().map_or_else(
                || "extraction failed".to_string(),
                |error| format!("parse failure: {error}"),
            );
        };
        let phrase = if class.provider_unavailable() {
            "provider unavailable"
        } else if matches!(
            class,
            crate::retry::FailureClass::Parse | crate::retry::FailureClass::SchemaMismatch
        ) {
            "parse failure"
        } else {
            class.label()
        };
        match self.attempts {
            Some(attempts) => format!("{phrase} after {attempts} attempt(s)"),
            None => phrase.to_string(),
        }
    }
}

/// The sender name of a user.
#[must_use]
pub(crate) fn user_sender(name: &str) -> String {
    format!("{USER_PREFIX}{name}")
}

/// The user name behind a `user:<name>` sender, if it is one.
#[must_use]
pub(crate) fn sender_user(sender: &str) -> Option<&str> {
    sender.strip_prefix(USER_PREFIX)
}

/// Whether the sender is the system.
#[must_use]
pub(crate) fn is_system(sender: &str) -> bool {
    sender == SYSTEM
}

/// The sender prefix of an incoming peer message: `peer:<64-hex fingerprint>`.
pub(crate) const PEER_SENDER_PREFIX: &str = "peer:";

/// The sender spelling of a peer identified by its fingerprint.
#[must_use]
pub(crate) fn peer_sender(fingerprint: &str) -> String {
    format!("{PEER_SENDER_PREFIX}{fingerprint}")
}

/// The fingerprint behind a `peer:<fingerprint>` sender, if it is one.
#[must_use]
pub(crate) fn sender_peer(sender: &str) -> Option<&str> {
    sender.strip_prefix(PEER_SENDER_PREFIX)
}

/// What a message row's sender names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SenderKind<'a> {
    User(&'a str),
    Peer(&'a str),
    System,
    Conversation,
}

/// Classify a sender once: `user:<name>`, `peer:<fingerprint>`, the system, or a conversation id.
#[must_use]
pub(crate) fn sender_kind(sender: &str) -> SenderKind<'_> {
    if let Some(user) = sender_user(sender) {
        return SenderKind::User(user);
    }
    if let Some(peer) = sender_peer(sender) {
        return SenderKind::Peer(peer);
    }
    if sender == SYSTEM {
        return SenderKind::System;
    }
    SenderKind::Conversation
}

/// Whether the sender names a conversation (not the system, not a user, not a peer).
#[must_use]
pub(crate) fn is_conversation_sender(sender: &str) -> bool {
    matches!(sender_kind(sender), SenderKind::Conversation)
}

/// The fields a new message is inserted from.
#[derive(Debug, Clone)]
pub(crate) struct NewMessage {
    pub parent: Option<i64>,
    pub step: Option<i64>,
    pub addressee: String,
    pub sender: String,
    pub text: String,
    pub workspace: String,
    pub account: String,
    pub channel: String,
    pub is_request: bool,
    pub work: Option<Value>,
    pub inbound_id: Option<String>,
    pub reply_to: Option<i64>,
    /// The status the row is written with: `queued` by default, `done` for a row to the user
    /// written terminal at once (`finished_at` = the write time), or `running` for a row the
    /// caller prepares before queueing it.
    pub status: Status,
}

impl NewMessage {
    #[must_use]
    pub(crate) fn new(
        addressee: impl Into<String>,
        sender: impl Into<String>,
        text: impl Into<String>,
    ) -> Self {
        Self {
            parent: None,
            step: None,
            addressee: addressee.into(),
            sender: sender.into(),
            text: text.into(),
            workspace: String::new(),
            account: String::new(),
            channel: String::new(),
            is_request: true,
            work: None,
            inbound_id: None,
            reply_to: None,
            status: Status::Queued,
        }
    }
    #[must_use]
    pub(crate) fn parent(mut self, parent: Option<i64>) -> Self {
        self.parent = parent;
        self
    }
    #[must_use]
    pub(crate) fn step(mut self, step: Option<i64>) -> Self {
        self.step = step;
        self
    }
    #[must_use]
    pub(crate) fn workspace(mut self, workspace: impl Into<String>) -> Self {
        self.workspace = workspace.into();
        self
    }
    #[must_use]
    pub(crate) fn account(mut self, account: impl Into<String>) -> Self {
        self.account = account.into();
        self
    }
    #[must_use]
    pub(crate) fn channel(mut self, channel: impl Into<String>) -> Self {
        self.channel = channel.into();
        self
    }
    #[must_use]
    pub(crate) fn request(mut self, is_request: bool) -> Self {
        self.is_request = is_request;
        self
    }
    #[must_use]
    pub(crate) fn work(mut self, work: Option<Value>) -> Self {
        self.work = work;
        self
    }
    #[must_use]
    pub(crate) fn inbound_id(mut self, inbound_id: Option<String>) -> Self {
        self.inbound_id = inbound_id;
        self
    }
    #[must_use]
    pub(crate) fn reply_to(mut self, reply_to: Option<i64>) -> Self {
        self.reply_to = reply_to;
        self
    }
    #[must_use]
    pub(crate) fn status(mut self, status: Status) -> Self {
        self.status = status;
        self
    }

    #[must_use]
    pub(crate) fn terminal(mut self) -> Self {
        self.status = Status::Done;
        self
    }
}

/// The account a row is on behalf of: the addressee's account for an Assistant, else the root
/// row's sender's account (a user's name, an Assistant's account, or the admin).
pub(crate) async fn resolve_account_tx(
    tx: &TxGuard<'_>,
    addressee: &Conversation,
    sender: &str,
    parent: Option<i64>,
) -> Result<String> {
    if addressee.kind == Kind::Assistant {
        return Ok(addressee.account.clone());
    }
    let root_sender = root_sender_tx(tx, sender, parent).await?;
    sender_account(tx, &root_sender).await
}

async fn root_sender_tx(tx: &TxGuard<'_>, sender: &str, parent: Option<i64>) -> Result<String> {
    let mut current_sender = sender.to_string();
    let mut current_parent = parent;
    while let Some(parent_id) = current_parent {
        let rows = tx
            .query(
                "SELECT sender, parent FROM messages WHERE id = ?1",
                params![parent_id],
            )
            .await
            .context("read a parent row")?;
        let Some(row) = rows.first() else {
            break;
        };
        current_sender = row.get(0)?;
        current_parent = row.get(1)?;
    }
    Ok(current_sender)
}

async fn sender_account(tx: &TxGuard<'_>, sender: &str) -> Result<String> {
    if let Some(user) = sender_user(sender) {
        return Ok(user.to_string());
    }
    if is_system(sender) {
        return Ok(crate::users::ADMIN_USER_NAME.to_string());
    }
    match conversations::get_tx(tx, sender).await? {
        Some(conv) if conv.kind == Kind::Assistant => Ok(conv.account),
        _ => Ok(crate::users::ADMIN_USER_NAME.to_string()),
    }
}

/// Whether `err` is the unique-index conflict on `messages.inbound_id` (a repeated inbound).
fn is_inbound_conflict(err: &turso::Error) -> bool {
    let (turso::Error::Constraint(message) | turso::Error::Error(message)) = err else {
        return false;
    };
    message.contains("UNIQUE") && message.contains("inbound_id")
}

/// Insert one message inside the caller's transaction. Returns `Ok(None)` when the `inbound_id`
/// is already present — the silent "already accepted" of a repeated inbound. The unique index is
/// the authority: a racing duplicate fails on it and is caught here without aborting the
/// transaction (the caller still settles its ledger).
pub(crate) async fn insert_tx(tx: &TxGuard<'_>, msg: &NewMessage) -> Result<Option<i64>> {
    let account = if let Some(user) = sender_user(&msg.addressee) {
        // A row to the user: no addressee conversation; its account and folder are the user's.
        let exists = tx
            .query("SELECT 1 FROM users WHERE name = ?1 LIMIT 1", params![user])
            .await?;
        if exists.is_empty() {
            anyhow::bail!("addressee user '{user}' does not exist");
        }
        if msg.account.is_empty() {
            user.to_string()
        } else {
            msg.account.clone()
        }
    } else {
        let addressee = conversations::get_tx(tx, &msg.addressee)
            .await?
            .ok_or_else(|| {
                anyhow::anyhow!("addressee conversation '{}' does not exist", msg.addressee)
            })?;
        if msg.account.is_empty() {
            resolve_account_tx(tx, &addressee, &msg.sender, msg.parent).await?
        } else {
            msg.account.clone()
        }
    };
    let now = db::now();
    let work = msg
        .work
        .as_ref()
        .map(serde_json::to_string)
        .transpose()
        .context("serialize messages.work")?;
    let status = msg.status.as_str();
    let finished_at = msg.status.is_terminal().then_some(now.as_str());
    let inserted = tx
        .execute_one(
            "INSERT INTO messages \
             (parent, step, addressee, sender, text, workspace, account, channel, is_request, \
              work, inbound_id, status, retry_count, created_at, updated_at, finished_at, \
              reply_to) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, 0, ?13, ?13, ?14, ?15) \
             RETURNING id",
            params![
                msg.parent,
                msg.step,
                msg.addressee.as_str(),
                msg.sender.as_str(),
                msg.text.as_str(),
                msg.workspace.as_str(),
                account.as_str(),
                msg.channel.as_str(),
                i64::from(msg.is_request),
                work.as_deref(),
                msg.inbound_id.as_deref(),
                status,
                now.as_str(),
                finished_at,
                msg.reply_to
            ],
            |row| row.get::<i64>(0),
        )
        .await;
    let id: i64 = match inserted {
        Ok(id) => id,
        Err(e) if msg.inbound_id.is_some() && is_inbound_conflict(&e) => return Ok(None),
        Err(e) => {
            return Err(e).with_context(|| {
                format!(
                    "insert an agent message to '{}' (inbound {:?})",
                    msg.addressee, msg.inbound_id
                )
            });
        }
    };
    if let Some(user) = sender_user(&msg.addressee) {
        touch_user_assistant_tx(tx, user).await?;
    } else {
        conversations::touch_tx(tx, &msg.addressee).await?;
    }
    Ok(Some(id))
}

/// Bump `user`'s Assistant conversation's activity clock when it exists (a row to the user has no
/// addressee conversation; a `send to` before the chat exists creates nothing).
pub(crate) async fn touch_user_assistant_tx(tx: &TxGuard<'_>, user: &str) -> Result<()> {
    let spec = conversations::NewConversation::new(Kind::Assistant).account(user);
    if let Some(conv) = conversations::find_named_tx(tx, &spec).await? {
        conversations::touch_tx(tx, &conv.id).await?;
    }
    Ok(())
}

/// Insert one message on its own transaction and wake its addressee after commit.
pub(crate) async fn send(msg: NewMessage) -> Result<Option<i64>> {
    let conn = &crate::session::store().conn;
    let id = crate::db::write_tx(conn, |tx| {
        let msg = msg.clone();
        Box::pin(async move { insert_tx(tx, &msg).await })
    })
    .await?;
    if id.is_some() && !msg.status.is_terminal() && sender_user(&msg.addressee).is_none() {
        wake(&msg.addressee);
    }
    Ok(id)
}

/// Wake the conversation loop for `addressee`, starting it when it is not running.
pub(crate) fn wake(addressee: &str) {
    crate::agent::conversation_loop::wake(addressee);
}

/// Whether a pause of the conversation's workspace holds its rows: the continuing kinds
/// (manager, discovery, run-agent, an analyze round, a research run of caller role `manager`)
/// never stop on pause; every other kind waits. `row` is the active top-level row, read for the
/// run's `analysis` mode.
#[must_use]
pub(crate) fn stops_on_pause(conv: &Conversation, row: Option<&AgentMessage>) -> bool {
    match conv.kind {
        Kind::Manager | Kind::Discovery | Kind::RunAgent => false,
        Kind::Run => {
            if row.and_then(|r| work_analysis(&r.work)) == Some("quick") {
                return false;
            }
            conv.role != "manager"
        }
        _ => true,
    }
}

/// The folder whose pause holds the conversation's work, or `None` when the pause never holds it
/// (a continuing kind, or a personal/empty folder). Shared by [`pause_blocks`], the agent's turn
/// boundary and the sweep's queued-wake check, which caches the pause per folder.
pub(crate) fn pause_folder(conv: &Conversation, row: Option<&AgentMessage>) -> Option<String> {
    if !stops_on_pause(conv, row) {
        return None;
    }
    let folder = row
        .map(|row| row.workspace.clone())
        .filter(|workspace| !workspace.is_empty())
        .unwrap_or_else(|| conv.folder());
    (!folder.starts_with("personal:") && !folder.is_empty()).then_some(folder)
}

/// Whether the workspace pause holds the conversation's work: the continuing kinds never stop,
/// every other kind waits while its workspace is paused. Shared by the conversation loop and the
/// code engines. A row read error or pause read error is treated as not paused.
#[expect(clippy::similar_names)]
pub(crate) async fn pause_blocks(conv: &Conversation) -> bool {
    let conn = &crate::session::store().conn;
    let Ok(row) = active_top_level_row(conn, &conv.id).await else {
        return false;
    };
    let Some(folder) = pause_folder(conv, row.as_ref()) else {
        return false;
    };
    crate::workspace::paused_now(&folder).await.unwrap_or(false)
}

/// What marking a queued code row `running` produced.
pub(crate) enum Marked {
    /// The row is `running` now.
    Running,
    /// The row was stopped or settled concurrently — the caller re-reads it.
    NotQueued,
    /// Shutdown or a drain interrupted the retry — the caller hands the row over and exits.
    Interrupted,
}

/// CAS a queued row to `running` (a no-op when it is no longer queued) and bump its conversation's
/// activity clock when it changed. A write failure backs off one tick instead of turning into a
/// tight spin, never mistaken for a stop.
pub(crate) async fn mark_running(row_id: i64) -> Marked {
    let conn = &crate::session::store().conn;
    let result = crate::db::write_tx(conn, move |tx| {
        Box::pin(async move {
            let now = db::now();
            let changed = tx
                .execute(
                    "UPDATE messages SET status = 'running', updated_at = ?1 \
                     WHERE id = ?2 AND status = 'queued'",
                    params![now.as_str(), row_id],
                )
                .await?;
            if changed > 0 {
                touch_addressee_tx(tx, row_id).await?;
            }
            Ok::<bool, anyhow::Error>(changed > 0)
        })
    })
    .await;
    match result {
        Ok(true) => Marked::Running,
        Ok(false) => Marked::NotQueued,
        Err(e) => {
            tracing::warn!(
                row = row_id,
                error = %e,
                "Failed to mark a code row running — retrying after a tick"
            );
            if crate::shutdown::sleep_or_shutdown_or_drain(std::time::Duration::from_millis(500))
                .await
            {
                Marked::NotQueued
            } else {
                Marked::Interrupted
            }
        }
    }
}

/// What a code body's per-tick prologue decided.
pub(crate) enum CodeStep {
    /// The row is `running` and the body may proceed.
    Proceed,
    /// The body ends (a terminal row, or the row was handed over).
    Exit,
    /// The row was stopped: a stage body ends its pass here; every other body ends.
    Stopped,
    /// The row was settled concurrently: re-read it instead of acting on a stale row.
    ReRead,
}

/// The prologue every code body (stage, run, chain) runs before each tick: a drain or shutdown
/// hands the row over (a forced cut leaves it `running` for the sweep), a stopped or terminal row
/// ends the body, a paused workspace hands it over with the pause flag, and a queued row is CAS'd
/// to `running`.
pub(crate) async fn code_step(conv: &Conversation, row: &AgentMessage, pause: bool) -> CodeStep {
    if crate::shutdown::aborting() {
        // A forced cut leaves the row `running` so the sweep counts a death; a graceful drain
        // returns it to `queued` without spending an attempt.
        code_handover(&conv.id, row.id, false).await;
        return CodeStep::Exit;
    }
    if row.status == Status::Stopped {
        return CodeStep::Stopped;
    }
    if row.status.is_terminal() {
        return CodeStep::Exit;
    }
    if pause {
        code_handover(&conv.id, row.id, true).await;
        return CodeStep::Exit;
    }
    if row.status == Status::Queued {
        match mark_running(row.id).await {
            Marked::Running => {}
            Marked::NotQueued => return CodeStep::ReRead,
            Marked::Interrupted => {
                code_handover(&conv.id, row.id, false).await;
                return CodeStep::Exit;
            }
        }
    }
    CodeStep::Proceed
}

/// Ensure `user`'s Assistant conversation inside `tx`.
pub(crate) async fn assistant_conversation_tx(
    tx: &TxGuard<'_>,
    user: &str,
) -> Result<Conversation> {
    conversations::ensure_named_tx(
        tx,
        &conversations::NewConversation::new(Kind::Assistant).account(user),
    )
    .await
}

/// Insert a note into `user`'s Assistant conversation inside `tx` (`sender = user:<user>`,
/// `is_request = false`). Returns `(conversation id, row id)`.
pub(crate) async fn insert_notice_tx(
    tx: &TxGuard<'_>,
    user: &str,
    content: String,
) -> Result<(String, i64)> {
    let conv = assistant_conversation_tx(tx, user).await?;
    let workspace = conv.folder();
    let msg = NewMessage::new(conv.id.clone(), user_sender(user), content)
        .request(false)
        .workspace(workspace)
        .account(user);
    let id = insert_tx(tx, &msg).await?.unwrap_or(0);
    Ok((conv.id, id))
}

/// Read one row by id.
pub(crate) async fn get(conn: &Connection, id: i64) -> Result<Option<AgentMessage>> {
    conn.query_optional(
        &format!("SELECT {MESSAGE_COLUMNS} FROM messages WHERE id = ?1"),
        params![id],
        from_row,
    )
    .await
}

/// Read one row by id inside a transaction.
pub(crate) async fn get_tx(tx: &TxGuard<'_>, id: i64) -> Result<Option<AgentMessage>> {
    tx.query(
        &format!("SELECT {MESSAGE_COLUMNS} FROM messages WHERE id = ?1"),
        params![id],
    )
    .await?
    .first()
    .map(from_row)
    .transpose()
}

/// Every row addressed to `addressee`, oldest first.
pub(crate) async fn rows_for(conn: &Connection, addressee: &str) -> Result<Vec<AgentMessage>> {
    conn.query_map_strict(
        &format!("SELECT {MESSAGE_COLUMNS} FROM messages WHERE addressee = ?1 ORDER BY id"),
        params![addressee],
        from_row,
    )
    .await
}

/// The newest finished row addressed to `addressee`, if any (`agents result` by name).
pub(crate) async fn last_finished_for(
    conn: &Connection,
    addressee: &str,
) -> Result<Option<AgentMessage>> {
    conn.query_optional(
        &format!(
            "SELECT {MESSAGE_COLUMNS} FROM messages \
             WHERE addressee = ?1 AND status IN ('done', 'failed', 'stopped') \
             ORDER BY id DESC LIMIT 1"
        ),
        params![addressee],
        from_row,
    )
    .await
}

/// The unfinished (`queued` / `running`) rows addressed to `addressee`, oldest first.
pub(crate) async fn unfinished_for(
    conn: &Connection,
    addressee: &str,
) -> Result<Vec<AgentMessage>> {
    conn.query_map_strict(
        &format!(
            "SELECT {MESSAGE_COLUMNS} FROM messages \
             WHERE addressee = ?1 AND status IN ('queued', 'running') ORDER BY id"
        ),
        params![addressee],
        from_row,
    )
    .await
}

/// The `running` rows addressed to `addressee`, oldest first.
pub(crate) async fn running_for(conn: &Connection, addressee: &str) -> Result<Vec<AgentMessage>> {
    #[cfg(test)]
    if crate::util::test::take_store_failure("running_for") {
        anyhow::bail!("injected store failure");
    }
    conn.query_map_strict(
        &format!(
            "SELECT {MESSAGE_COLUMNS} FROM messages \
             WHERE addressee = ?1 AND status = 'running' ORDER BY id"
        ),
        params![addressee],
        from_row,
    )
    .await
}

/// The step a fresh run must start after: one past the highest step any earlier child row used,
/// so a new run never joins stale slot rows of a previous shape.
pub(crate) async fn next_child_step(conn: &Connection, parent: i64) -> Result<i64> {
    let max = conn
        .query_optional(
            "SELECT COALESCE(MAX(step), -1) FROM messages WHERE parent = ?1",
            params![parent],
            |row| row.get::<i64>(0),
        )
        .await?
        .unwrap_or(-1);
    Ok(max + 1)
}

/// The children of `parent` for one slot (`step`), newest first — the slot's latest row is its
/// outcome.
pub(crate) async fn slot_rows(
    conn: &Connection,
    parent: i64,
    step: i64,
) -> Result<Vec<AgentMessage>> {
    conn.query_map_strict(
        &format!(
            "SELECT {MESSAGE_COLUMNS} FROM messages \
             WHERE parent = ?1 AND step = ?2 ORDER BY id DESC"
        ),
        params![parent, step],
        from_row,
    )
    .await
}

/// Every work child row of `parent` (a row it spawned — a slot, a step, a sub-agent; a delivery
/// note is anchored on its source row too but is not a child), oldest first.
pub(crate) async fn work_children(conn: &Connection, parent: i64) -> Result<Vec<AgentMessage>> {
    conn.query_map_strict(
        &format!(
            "SELECT {MESSAGE_COLUMNS} FROM messages \
             WHERE parent = ?1 AND is_request = 1 ORDER BY id"
        ),
        params![parent],
        from_row,
    )
    .await
}

/// Drain everything `queued` for `addressee` in id order, marking each row `running` with a CAS.
/// A model-loop turn absorbs the returned rows and writes them into its session; code kinds
/// consume their own row through [`code_step`] → [`mark_running`].
pub(crate) async fn drain(addressee: &str) -> Result<Vec<AgentMessage>> {
    #[cfg(test)]
    if crate::util::test::take_store_failure("drain") {
        anyhow::bail!("injected store failure");
    }
    let conn = &crate::session::store().conn;
    let addressee = addressee.to_string();
    crate::db::write_tx(conn, move |tx| {
        let addressee = addressee.clone();
        Box::pin(async move {
            let addressee = addressee.as_str();
            let queued = tx
                .query(
                    &format!(
                        "SELECT {MESSAGE_COLUMNS} FROM messages \
                 WHERE addressee = ?1 AND status = 'queued' ORDER BY id"
                    ),
                    params![addressee],
                )
                .await
                .context("read queued messages")?;
            let now = db::now();
            let mut drained = Vec::new();
            for row in &queued {
                let msg = from_row(row)?;
                let changed = tx
                    .execute(
                        "UPDATE messages SET status = 'running', updated_at = ?1 \
                     WHERE id = ?2 AND status = 'queued'",
                        params![now.as_str(), msg.id],
                    )
                    .await?;
                if changed > 0 {
                    let mut running = msg;
                    running.status = Status::Running;
                    running.updated_at.clone_from(&now);
                    drained.push(running);
                }
            }
            if !drained.is_empty() {
                conversations::touch_tx(tx, addressee).await?;
            }
            Ok::<Vec<AgentMessage>, anyhow::Error>(drained)
        })
    })
    .await
}

/// Return the `running` rows addressed to `addressee` to `queued` without growing `retry_count`
/// (planned handover, pause, a turn ending without settling), marking them `resumed`. Returns the
/// ids moved.
pub(crate) async fn requeue_running(addressee: &str) -> Result<Vec<i64>> {
    requeue_running_where(addressee, None).await
}

/// [`requeue_running`] for the rows of one workspace only (a paused workspace at boot, an unpaused
/// workspace on unpause): a conversation may hold rows of several workspaces.
pub(crate) async fn requeue_running_in(addressee: &str, workspace: &str) -> Result<Vec<i64>> {
    requeue_running_where(addressee, Some(workspace)).await
}

async fn requeue_running_where(addressee: &str, workspace: Option<&str>) -> Result<Vec<i64>> {
    let conn = &crate::session::store().conn;
    let addressee = addressee.to_string();
    let workspace = workspace.map(str::to_string);
    crate::db::write_tx(conn, move |tx| {
        let addressee = addressee.clone();
        let workspace = workspace.clone();
        Box::pin(async move {
            let rows = tx
                .query(
                    &format!(
                        "UPDATE messages SET status = 'queued', resumed = 1, updated_at = ?1, \
                             failure_class = NULL, failure_attempts = NULL, failure_error = NULL \
                         WHERE addressee = ?2 AND status = 'running' \
                           AND (?3 IS NULL OR workspace = ?3 OR (workspace = '' AND EXISTS ( \
                             SELECT 1 FROM conversations c \
                             WHERE c.id = messages.addressee AND c.workspace = ?3))) \
                           AND (work IS NULL \
                                OR json_extract(work, '$.{PREPARING_WORK_KEY}') IS NULL) \
                         RETURNING id"
                    ),
                    params![db::now().as_str(), addressee.as_str(), workspace.as_deref()],
                )
                .await?;
            let ids: Vec<i64> = rows.iter().filter_map(|r| r.get::<i64>(0).ok()).collect();
            if !ids.is_empty() {
                conversations::touch_tx(tx, &addressee).await?;
            }
            Ok::<Vec<i64>, anyhow::Error>(ids)
        })
    })
    .await
}

/// Place a cleanup row (`sender = system`, `is_request = false`) into a fresh one-off cleanup
/// conversation, inside the caller's transaction. One implementation for both triggers: `text` is
/// the already-rendered cleanup prompt, and `work` carries the trigger and `exec_dir`. Returns
/// `Some((conversation id, row id))` when a row was placed, `None` when an unfinished cleanup covers
/// it — a research cleanup is idempotent per `exec_dir`, and a temp cleanup is one at a time.
pub(crate) async fn place_cleanup_tx(
    tx: &TxGuard<'_>,
    trigger: &str,
    workspace: &str,
    account: &str,
    exec_dir: &str,
    text: &str,
) -> Result<Option<(String, i64)>> {
    let existing = tx
        .query(
            "SELECT m.work FROM messages m \
             JOIN conversations c ON c.id = m.addressee \
             WHERE c.kind = 'cleanup' AND m.status IN ('queued', 'running')",
            (),
        )
        .await?;
    for row in &existing {
        let work = row
            .get::<Option<String>>(0)
            .ok()
            .flatten()
            .and_then(|raw| serde_json::from_str::<Value>(&raw).ok());
        let Some(work) = work else {
            continue;
        };
        let same_trigger = work.get("trigger").and_then(Value::as_str) == Some(trigger);
        let same_dir = work.get("exec_dir").and_then(Value::as_str) == Some(exec_dir);
        if same_trigger && (trigger == "temp" || same_dir) {
            return Ok(None);
        }
    }
    let conv = conversations::create_tx(
        tx,
        &conversations::NewConversation::new(Kind::Cleanup)
            .workspace(workspace)
            .account(account),
    )
    .await?;
    let msg = NewMessage::new(conv.id.clone(), SYSTEM, text)
        .request(false)
        .workspace(workspace)
        .account(account)
        .work(Some(
            serde_json::json!({ "trigger": trigger, "exec_dir": exec_dir }),
        ));
    let row = insert_tx(tx, &msg).await?.unwrap_or(0);
    Ok(Some((conv.id, row)))
}

/// The research cleanup prompt for a run folder.
#[must_use]
pub(crate) fn research_cleanup_text(run_id: &str, workspace: &str, exec_dir: &str) -> String {
    crate::prompt::substitute(
        &crate::prompt::load_prompt("research/cleanup.md"),
        &[
            ("{{run_id}}", run_id),
            ("{{run_folder}}", exec_dir),
            ("{{dump_path}}", &format!("{exec_dir}/commands.dump")),
            ("{{workspace}}", workspace),
        ],
    )
}

/// Place the research cleanup row of a run folder inside the caller's transaction.
async fn place_research_cleanup_tx(
    tx: &TxGuard<'_>,
    run_conv: &str,
    workspace: &str,
    account: &str,
    exec_dir: &str,
) -> Result<()> {
    let text = research_cleanup_text(run_conv, workspace, exec_dir);
    let _ = place_cleanup_tx(tx, "research", workspace, account, exec_dir, &text).await?;
    Ok(())
}

/// The run folder a cleanup row's `work` names, when it is a research cleanup. A temp cleanup's
/// `exec_dir` is the temp root and is never removed. Freeing is idempotent, so no "already freed"
/// mark is needed.
fn research_cleanup_dir(work: Option<&Value>) -> Option<&str> {
    let work = work?;
    if work.get("trigger").and_then(Value::as_str) != Some("research") {
        return None;
    }
    work.get("exec_dir").and_then(Value::as_str)
}

/// Free the run folder of a settled research cleanup row (after commit).
pub(crate) async fn free_cleanup_folder(work: Option<&Value>) {
    if let Some(exec_dir) = research_cleanup_dir(work) {
        crate::run_folders::free_run_folder(exec_dir).await;
    }
}

/// Signal the live turns of every conversation whose rows were stopped (the same cooperative
/// cancel `agents stop` sends), after the stop transaction commits.
pub(crate) fn signal_stopped(conversations: &[String]) {
    for id in conversations {
        crate::agent::registry::AGENT_REGISTRY.cancel_by_agent_id(id);
    }
}

/// Push `id` into `list` unless it is already there.
pub(crate) fn push_distinct(list: &mut Vec<String>, id: String) {
    if !list.contains(&id) {
        list.push(id);
    }
}

/// Push every id of `ids` into `list`, skipping the ones already there.
pub(crate) fn extend_distinct(list: &mut Vec<String>, ids: impl IntoIterator<Item = String>) {
    for id in ids {
        push_distinct(list, id);
    }
}

/// Mark one row `stopped` if it is still unfinished (CAS). A finished row is untouched. A stopped
/// child row (a slot, a step, a run-agent, a sub-agent) whose parent is a top-level code row stops
/// that parent row and its whole work subtree too; a stopped top-level code row stops its own work
/// subtree; a stopped run row with a run folder (`exec_dir`) places its research cleanup row in
/// the same transaction. A stopped delivery note (a non-request row anchored on a source row) is
/// not a work-tree edge: only the note itself is stopped and no conversation is signalled. Returns
/// the conversations whose live turns to signal after commit, or `None` when the row was already
/// finished.
pub(crate) async fn stop_row_tx(
    tx: &TxGuard<'_>,
    id: i64,
    reason: Option<&str>,
) -> Result<Option<Vec<String>>> {
    let now = db::now();
    if !stop_row_cas_tx(tx, id, reason, &now).await? {
        return Ok(None);
    }
    let rows = tx
        .query(
            "SELECT addressee, parent, workspace, account, work, is_request FROM messages WHERE id = ?1",
            params![id],
        )
        .await?;
    let Some(row) = rows.first() else {
        return Ok(Some(Vec::new()));
    };
    let addressee: String = row.get(0)?;
    conversations::touch_tx(tx, &addressee).await?;
    let parent: Option<i64> = row.get(1).ok().flatten();
    let is_request: i64 = row.get(5)?;
    if is_request == 0 && parent.is_some() {
        // A delivery note is anchored on its source row too, but is not a work-tree edge: stopping
        // it neither cascades to the source nor signals the recipient's live turn.
        return Ok(Some(Vec::new()));
    }
    let mut stopped = vec![addressee.clone()];
    let Some(conv) = conversations::get_tx(tx, &addressee).await? else {
        return Ok(Some(stopped));
    };
    if let Some(parent_id) = parent {
        // Stopping a slot or step row ends the pass or chain: stop its top-level code row and the
        // whole work tree under it too.
        let parents = tx
            .query(
                "SELECT p.id, p.addressee, p.parent FROM messages p WHERE p.id = ?1",
                params![parent_id],
            )
            .await?;
        if let Some(parent_row) = parents.first() {
            let parent_parent: Option<i64> = parent_row.get(2).ok().flatten();
            let parent_conv_id: String = parent_row.get(1)?;
            if parent_parent.is_none()
                && let Some(parent_conv) = conversations::get_tx(tx, &parent_conv_id).await?
                && parent_conv.kind.is_code()
            {
                if stop_row_cas_tx(tx, parent_id, reason, &now).await? {
                    push_distinct(&mut stopped, parent_conv_id.clone());
                }
                extend_distinct(
                    &mut stopped,
                    stop_code_tree_tx(tx, parent_id, &parent_conv_id, reason, &now).await?,
                );
            }
        }
        return Ok(Some(stopped));
    }
    if conv.kind == Kind::Run {
        let workspace: String = row.get(2).unwrap_or_default();
        let account: String = row.get(3).unwrap_or_default();
        let work = row
            .get::<Option<String>>(4)
            .ok()
            .flatten()
            .and_then(|raw| serde_json::from_str::<Value>(&raw).ok());
        if let Some(exec_dir) = work_exec_dir(&work) {
            place_research_cleanup_tx(tx, &addressee, &workspace, &account, exec_dir).await?;
        }
    }
    if conv.kind.is_code() {
        extend_distinct(
            &mut stopped,
            stop_code_tree_tx(tx, id, &addressee, reason, &now).await?,
        );
    }
    Ok(Some(stopped))
}

/// Stop one unfinished row by id (CAS); `true` when it changed.
async fn stop_row_cas_tx(
    tx: &TxGuard<'_>,
    id: i64,
    reason: Option<&str>,
    now: &str,
) -> Result<bool> {
    let changed = tx
        .execute(
            "UPDATE messages \
             SET status = 'stopped', reason = COALESCE(?1, reason), updated_at = ?2, finished_at = ?2 \
             WHERE id = ?3 AND status IN ('queued', 'running')",
            params![reason, now, id],
        )
        .await
        .context("stop an agent message")?;
    Ok(changed > 0)
}

/// Stop a code row's whole work tree inside the caller's transaction: the work rows it spawned
/// (its child rows — slots, steps, sub-agents) and the work conversations those children own (a
/// stage slot, a run-agent), recursively, plus the rows a tree conversation sent or received. A
/// delivery note is not a work-tree edge: the conversation it was addressed to (Manager,
/// Assistant, a role or branch) is not part of the tree and none of its work is stopped. Returns
/// the tree conversations whose live turns to signal after commit.
pub(crate) async fn stop_code_tree_tx(
    tx: &TxGuard<'_>,
    root_id: i64,
    root_conv: &str,
    reason: Option<&str>,
    now: &str,
) -> Result<Vec<String>> {
    let mut rows: std::collections::VecDeque<(i64, String)> =
        std::collections::VecDeque::from([(root_id, root_conv.to_string())]);
    let mut convs: Vec<String> = vec![root_conv.to_string()];
    let mut seen_rows: std::collections::HashSet<i64> = std::collections::HashSet::new();
    let mut stopped: Vec<String> = Vec::new();
    loop {
        if let Some((row_id, conv)) = rows.pop_front() {
            if !seen_rows.insert(row_id) {
                continue;
            }
            place_run_cleanup_for_tree_stop_tx(tx, row_id, &conv).await?;
            let children = tx
                .query(
                    "SELECT id, addressee FROM messages WHERE parent = ?1 AND is_request = 1",
                    params![row_id],
                )
                .await?;
            for child in &children {
                let child_id: i64 = child.get(0)?;
                let child_conv: String = child.get(1)?;
                let owned = conversations::get_tx(tx, &child_conv)
                    .await?
                    .is_some_and(|conv| conv.kind.is_owned_work());
                let stopped_now = stop_row_cas_tx(tx, child_id, reason, now).await?;
                if owned {
                    push_distinct(&mut convs, child_conv.clone());
                    if stopped_now {
                        push_distinct(&mut stopped, child_conv.clone());
                    }
                }
                rows.push_back((child_id, child_conv));
            }
            continue;
        }
        if convs.is_empty() {
            break;
        }
        let conv = convs.remove(0);
        let nested = tx
            .query(
                "SELECT m.id, m.addressee FROM messages m \
                 JOIN conversations k ON k.id = m.addressee \
                 WHERE (m.addressee = ?1 OR m.sender = ?1) AND m.parent IS NULL \
                   AND m.status IN ('queued', 'running') \
                   AND k.kind IN ('stage', 'run', 'chain')",
                params![conv.as_str()],
            )
            .await?;
        for row in &nested {
            let id: i64 = row.get(0)?;
            let addressee: String = row.get(1)?;
            // The bulk stop below is about to cut this row: place its cleanup first and signal the
            // nested conversation too, since its own pass will find no unfinished rows left.
            place_run_cleanup_for_tree_stop_tx(tx, id, &addressee).await?;
            push_distinct(&mut convs, addressee.clone());
            push_distinct(&mut stopped, addressee.clone());
            rows.push_back((id, addressee));
        }
        let changed = tx
            .execute(
                "UPDATE messages \
                 SET status = 'stopped', reason = COALESCE(?1, reason), updated_at = ?2, finished_at = ?2 \
                 WHERE (addressee = ?3 OR sender = ?3) AND status IN ('queued', 'running')",
                params![reason, now, conv.as_str()],
            )
            .await
            .context("stop a code conversation's work tree")?;
        conversations::touch_tx(tx, &conv).await?;
        if changed > 0 {
            push_distinct(&mut stopped, conv);
        }
    }
    Ok(stopped)
}

/// Place the research cleanup row of a top-level `run` row a tree stop is about to cut, when the
/// row is still unfinished and carries a run folder (`work.exec_dir`). Idempotent per `exec_dir`.
async fn place_run_cleanup_for_tree_stop_tx(
    tx: &TxGuard<'_>,
    row_id: i64,
    run_conv: &str,
) -> Result<()> {
    let rows = tx
        .query(
            "SELECT m.workspace, m.account, m.work, m.parent, m.status \
             FROM messages m JOIN conversations k ON k.id = m.addressee \
             WHERE m.id = ?1 AND k.kind = 'run'",
            params![row_id],
        )
        .await?;
    let Some(row) = rows.first() else {
        return Ok(());
    };
    let workspace: String = row.get(0)?;
    let account: String = row.get(1)?;
    let work_raw: Option<String> = row.get(2).ok().flatten();
    let parent: Option<i64> = row.get(3).ok().flatten();
    let status: String = row.get(4)?;
    if parent.is_some() || (status != "queued" && status != "running") {
        return Ok(());
    }
    let work = work_raw
        .as_deref()
        .filter(|raw| !raw.is_empty())
        .and_then(|raw| serde_json::from_str::<Value>(raw).ok());
    let Some(dir) = work_exec_dir(&work) else {
        return Ok(());
    };
    place_research_cleanup_tx(tx, run_conv, &workspace, &account, dir).await?;
    Ok(())
}

/// Stop every unfinished row addressed to `addressee` inside the caller's transaction; when it is
/// a code conversation, its top-level row stops its whole work tree too. Returns the conversations
/// whose live turns to signal (the addressee and its work tree).
pub(crate) async fn stop_for_addressee_tx(
    tx: &TxGuard<'_>,
    addressee: &str,
    reason: Option<&str>,
) -> Result<Vec<String>> {
    let now = db::now();
    let is_code = conversations::get_tx(tx, addressee)
        .await?
        .is_some_and(|conv| conv.kind.is_code());
    let mut roots: Vec<i64> = Vec::new();
    if is_code {
        let rows = tx
            .query(
                "SELECT id FROM messages WHERE addressee = ?1 AND parent IS NULL \
                 ORDER BY id DESC LIMIT 1",
                params![addressee],
            )
            .await?;
        for row in &rows {
            roots.push(row.get(0)?);
        }
    }
    // Place a run's research cleanup while its top-level row is still unfinished.
    for root in &roots {
        place_run_cleanup_for_tree_stop_tx(tx, *root, addressee).await?;
    }
    let changed = tx
        .execute(
            "UPDATE messages \
             SET status = 'stopped', reason = COALESCE(?1, reason), updated_at = ?2, finished_at = ?2 \
             WHERE addressee = ?3 AND status IN ('queued', 'running')",
            params![reason, now.as_str(), addressee],
        )
        .await
        .context("stop a conversation's unfinished rows")?;
    let mut stopped = Vec::new();
    if changed > 0 {
        conversations::touch_tx(tx, addressee).await?;
        stopped.push(addressee.to_string());
    }
    for root in roots {
        extend_distinct(
            &mut stopped,
            stop_code_tree_tx(tx, root, addressee, reason, &now).await?,
        );
    }
    Ok(stopped)
}

/// Stop every unfinished row whose sender is `sender` inside the caller's transaction; a code row
/// it ordered stops its whole tree, and every addressee of a stopped row gets its activity clock
/// bumped. Returns the tree conversations whose live turns to signal after commit — a recipient
/// of a stopped note or step is not signalled.
pub(crate) async fn stop_by_sender_tx(
    tx: &TxGuard<'_>,
    sender: &str,
    reason: Option<&str>,
) -> Result<Vec<String>> {
    let now = db::now();
    let rows = tx
        .query(
            "SELECT m.id, m.addressee FROM messages m \
             JOIN conversations k ON k.id = m.addressee \
             WHERE m.sender = ?1 AND m.parent IS NULL AND m.status IN ('queued', 'running') \
               AND k.kind IN ('stage', 'run', 'chain')",
            params![sender],
        )
        .await?;
    let mut roots: Vec<(i64, String)> = Vec::new();
    for row in &rows {
        roots.push((row.get(0)?, row.get(1)?));
    }
    let mut stopped = Vec::new();
    for (id, conv) in roots {
        extend_distinct(
            &mut stopped,
            stop_code_tree_tx(tx, id, &conv, reason, &now).await?,
        );
    }
    let addressees = tx
        .query(
            "UPDATE messages \
             SET status = 'stopped', reason = COALESCE(?1, reason), updated_at = ?2, finished_at = ?2 \
             WHERE sender = ?3 AND status IN ('queued', 'running') \
             RETURNING addressee",
            params![reason, now.as_str(), sender],
        )
        .await
        .context("stop a sender's unfinished rows")?;
    for row in &addressees {
        let addressee: String = row.get(0)?;
        conversations::touch_tx(tx, &addressee).await?;
    }
    Ok(stopped)
}

/// Stop every unfinished row of `workspace` inside the caller's transaction (the
/// workspace-deletion rule). Returns the conversations whose rows were stopped.
pub(crate) async fn stop_workspace_rows_tx(
    tx: &TxGuard<'_>,
    workspace: &str,
    reason: Option<&str>,
) -> Result<Vec<String>> {
    stop_rows_where_tx(tx, StopColumn::Workspace, workspace, reason).await
}

/// Stop every unfinished row whose `account` is `account` inside the caller's transaction (the
/// account-deletion rule: work on the account's behalf in any folder). Returns the conversations
/// whose rows were stopped.
pub(crate) async fn stop_account_rows_tx(
    tx: &TxGuard<'_>,
    account: &str,
    reason: Option<&str>,
) -> Result<Vec<String>> {
    stop_rows_where_tx(tx, StopColumn::Account, account, reason).await
}

/// The column a bulk row stop selects on; each variant owns its literal query.
enum StopColumn {
    Workspace,
    Account,
}

/// Stop every unfinished row of `column = value` inside the caller's transaction, one row at a
/// time so each code row stops its whole work tree and places its research cleanup.
async fn stop_rows_where_tx(
    tx: &TxGuard<'_>,
    column: StopColumn,
    value: &str,
    reason: Option<&str>,
) -> Result<Vec<String>> {
    let sql = match column {
        StopColumn::Workspace => {
            "SELECT id FROM messages WHERE workspace = ?1 \
             AND status IN ('queued', 'running') ORDER BY id"
        }
        StopColumn::Account => {
            "SELECT id FROM messages WHERE account = ?1 \
             AND status IN ('queued', 'running') ORDER BY id"
        }
    };
    let rows = tx.query(sql, params![value]).await?;
    let mut stopped = Vec::new();
    for row in &rows {
        let id: i64 = row.get(0)?;
        if let Some(convs) = stop_row_tx(tx, id, reason).await? {
            extend_distinct(&mut stopped, convs);
        }
    }
    Ok(stopped)
}

/// The post-commit cleanup side effects: wake every cleanup conversation with a `queued` row and no
/// live turn (a cleanup row is placed inside a transaction and its one-off conversation has no loop
/// yet; a turn in flight drains the row at its next round boundary), and free the run folder of
/// every cleanup row that ended `stopped` — a deliberate stop or a deletion does not go through the
/// done/failed paths that free it. Only cleanup conversations are read, so the scan is bounded by
/// their count, not by the whole journal. Freeing is idempotent; the in-memory set only keeps a
/// repeated call from re-freeing the same row's folder (a restart re-frees, which is harmless).
pub(crate) async fn settle_cleanups() {
    static FREED: LazyLock<std::sync::Mutex<std::collections::HashSet<i64>>> =
        LazyLock::new(|| std::sync::Mutex::new(std::collections::HashSet::new()));
    let conn = &crate::session::store().conn;
    let Ok(rows) = conn
        .query(
            "SELECT m.id, m.addressee, m.status, m.work FROM messages m \
             JOIN conversations c ON c.id = m.addressee \
             WHERE c.kind = 'cleanup' AND m.status IN ('queued', 'stopped') \
             ORDER BY m.addressee, m.id",
            (),
        )
        .await
    else {
        return;
    };
    let mut wake_ids: Vec<String> = Vec::new();
    let mut stopped: Vec<(i64, Option<Value>)> = Vec::new();
    for row in &rows {
        let id: i64 = row.get(0).unwrap_or_default();
        let addressee: String = row.get(1).unwrap_or_default();
        let status: String = row.get(2).unwrap_or_default();
        if status == "queued" {
            // A turn in flight drains the row at its next round boundary.
            if !crate::agent::conversation_loop::is_turn_live(&addressee) {
                push_distinct(&mut wake_ids, addressee);
            }
            continue;
        }
        let raw: Option<String> = row.get(3).ok().flatten();
        stopped.push((
            id,
            raw.as_deref()
                .and_then(|raw| serde_json::from_str::<Value>(raw).ok()),
        ));
    }
    let stopped_ids: std::collections::HashSet<i64> = stopped.iter().map(|(id, _)| *id).collect();
    let to_free: Vec<(i64, Option<Value>)> = {
        let mut freed = crate::util::UnwrapPoison::unwrap_poison(FREED.lock());
        freed.retain(|id| stopped_ids.contains(id));
        stopped
            .into_iter()
            .filter(|(id, _)| freed.insert(*id))
            .collect()
    };
    for (_, work) in &to_free {
        free_cleanup_folder(work.as_ref()).await;
    }
    for conv in wake_ids {
        wake(&conv);
    }
}

/// One destination of a turn's delivery.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum Destination {
    /// A user's chat: a row to the user (`addressee = user:<name>`) + broadcast + channels,
    /// best-effort after commit.
    UserChat { user: String },
    /// A note row into a model-loop conversation.
    Conversation(String),
}

/// One delivery the caller performs after the completion transaction committed.
#[derive(Debug, Clone)]
pub(crate) struct Delivery {
    pub destination: Destination,
    pub text: String,
    pub role: Option<String>,
    /// The row this delivery answers (the note's `parent`).
    pub parent: Option<i64>,
    /// The row context the note carries.
    pub workspace: String,
    /// Workspace-name keys whose folders anchor outbound media markers: the turn's folder first,
    /// then every settled row's own workspace.
    pub workspaces: Vec<String>,
    pub account: String,
    pub channel: String,
    /// The row written for a user-chat delivery (None for a conversation note).
    pub row_id: Option<i64>,
}

/// The workspace-key list for a delivery built from one row.
fn one_workspace(workspace: &str) -> Vec<String> {
    if workspace.is_empty() {
        Vec::new()
    } else {
        vec![workspace.to_string()]
    }
}

/// How a turn ended.
#[derive(Debug, Clone)]
pub(crate) struct TurnResult {
    pub raw_answer: String,
    pub failure: Option<String>,
    /// Whether the failure was provider-class (a later attempt may clear it) — the discovery pickup
    /// returns the workspace to `pending` instead of failing it.
    pub transient: bool,
    /// Structured details of a failed turn, when known.
    pub details: FailureDetails,
}

impl TurnResult {
    #[must_use]
    pub(crate) fn answered(raw_answer: impl Into<String>) -> Self {
        Self {
            raw_answer: raw_answer.into(),
            failure: None,
            transient: false,
            details: FailureDetails::default(),
        }
    }
    #[must_use]
    pub(crate) fn failed(reason: impl Into<String>) -> Self {
        Self {
            raw_answer: String::new(),
            failure: Some(reason.into()),
            transient: false,
            details: FailureDetails::default(),
        }
    }
    /// A provider-class failure: the discovery pass returns the workspace to `pending` with the
    /// pickup cooldown armed instead of failing it.
    #[must_use]
    pub(crate) fn failed_transient(reason: impl Into<String>) -> Self {
        Self {
            raw_answer: String::new(),
            failure: Some(reason.into()),
            transient: true,
            details: FailureDetails::default(),
        }
    }
    /// Attach structured failure details to a failed turn.
    #[must_use]
    pub(crate) fn with_details(mut self, details: FailureDetails) -> Self {
        self.details = details;
        self
    }
}

/// Why one row's answer could not be transformed by its schema.
struct TransformFailure {
    /// The reason recorded on the row when the extraction fails.
    reason: String,
    /// The extraction call itself could not be served (provider-class): a later attempt may clear
    /// it, as opposed to an answer that did not match the schema.
    transient: bool,
    /// Structured details of a failed extraction, when known.
    details: FailureDetails,
}

/// Transform a raw answer by the row's `schema` when it carries one, before the completion
/// transaction. Returns the transformed answer, or why it could not be produced. The row's
/// `guidance` is what its answer means (the verdict's grades and rules) and goes to the extraction
/// call ahead of the schema. The caller (`complete_turn`) decides a fail-open row's fallback.
async fn transform_row(
    conv: &Conversation,
    row: &AgentMessage,
    raw: &str,
) -> Result<String, TransformFailure> {
    let work = row.work.as_ref();
    let Some(schema_value) = work.and_then(|w| w.get("schema")) else {
        return Ok(raw.to_string());
    };
    let guidance = work
        .and_then(|w| w.get("guidance"))
        .and_then(serde_json::Value::as_str);
    transform_answer(conv, row, schema_value, guidance, raw).await
}

/// The transform itself: the row's answer turned into its schema's JSON document.
async fn transform_answer(
    conv: &Conversation,
    row: &AgentMessage,
    schema_value: &serde_json::Value,
    guidance: Option<&str>,
    raw: &str,
) -> Result<String, TransformFailure> {
    if raw.trim().is_empty() {
        return Err(TransformFailure {
            reason: "no_response".to_string(),
            transient: false,
            details: FailureDetails::default(),
        });
    }
    let extract = match crate::extract::Extract::from_arg(schema_value) {
        Ok(extract) => extract,
        Err(e) => {
            let details = FailureDetails::from_error(&e, "extraction failure");
            return Err(TransformFailure {
                reason: format!("parse_failed: {e}"),
                transient: false,
                details,
            });
        }
    };
    let role = conv.role().unwrap_or(crate::Role::Assistant);
    let step = crate::extract::StepContext {
        role,
        usage_role: (role == crate::Role::Custom).then_some(conv.role.as_str()),
        usage_user: (role == crate::Role::Assistant).then_some(row.account.as_str()),
        workspace: &row.workspace,
        conversation: Some(&conv.id),
    };
    crate::extract::transform(&extract, &step, guidance, raw)
        .await
        .map_err(|e| TransformFailure {
            reason: format!("parse_failed: {e}"),
            transient: crate::extract::is_provider_failure(&e),
            details: FailureDetails::from_error(&e, "extraction failure"),
        })
}

/// One `running` row's settled answer and status, computed before the completion transaction.
#[derive(Clone)]
struct SettledRow {
    row: AgentMessage,
    status: Status,
    answer: Option<String>,
    reason: Option<String>,
    /// The failure was provider-class (a later attempt may clear it): recorded in the row's `work`
    /// so a code body can tell it from a genuine failure.
    transient: bool,
    /// A schema row failed because its answer could not be transformed.
    schema_failed: bool,
    /// Structured failure details a failed row carries, when known.
    failure: FailureDetails,
}

/// One settled discovery row's own answer and work, persisted after commit.
struct DiscoveryAnswer {
    row_id: i64,
    answer: Option<String>,
    work: Option<Value>,
}

/// What one turn's completion transaction produced, for the work done after commit.
struct TurnCommit {
    /// The deliveries to perform.
    deliveries: Vec<Delivery>,
    /// The `work` of every settled cleanup row (its run folder is freed after commit).
    cleanup_works: Vec<Option<Value>>,
    /// Whether at least one `running` row was settled.
    applied: bool,
    /// Every settled row's new status, broadcast to live chat subscribers after commit.
    statuses: Vec<(AgentMessage, Status)>,
    /// Every settled discovery row's own answer and work.
    discovery: Vec<DiscoveryAnswer>,
    /// The first done row of a settled maintainer round, whose recommendations are extracted
    /// after commit.
    maintainer_row: Option<i64>,
}

/// One settled request row's place in the turn's delivery order.
enum RowDelivery {
    /// A plain request row: its destination receives the turn's answer once.
    Answer(Destination),
    /// A schema row's own answer, returned to an asking conversation on its own.
    Schema {
        destination: Destination,
        text: String,
        row: Box<AgentMessage>,
    },
}

/// The workspace keys whose folders anchor a turn's outbound media markers: the conversation's
/// own folder first when non-empty, then every non-empty unique workspace in order.
pub(crate) fn turn_media_workspaces<'a>(
    conversation: &Conversation,
    workspaces: impl IntoIterator<Item = &'a str>,
) -> Vec<String> {
    let mut keys = Vec::new();
    let folder = conversation.folder();
    if !folder.is_empty() {
        keys.push(folder);
    }
    for workspace in workspaces {
        if !workspace.is_empty() && !keys.iter().any(|known| known == workspace) {
            keys.push(workspace.to_string());
        }
    }
    keys
}

/// Complete a turn: transform each `running` row's answer by its own schema, then in one
/// transaction settle every `running` row of `addressee`, write the turn's deliveries, and return
/// them to perform after commit.
///
/// The answer belongs to the turn, not to a request row: each destination receives the turn's
/// answer once, however many request rows the turn settled. A schema row's answer stays on its row
/// (returned to an asking conversation on its own, never sent into a user chat), and a failure
/// notice is its own delivery, never glued to the answer.
///
/// `result` is the turn's raw answer or its failure. Schema transformations run before the
/// transaction (they are model calls); the transaction itself is DB-only.
#[expect(clippy::too_many_lines)]
pub(crate) async fn complete_turn(addressee: &str, result: TurnResult) -> Result<Vec<Delivery>> {
    let conn = &crate::session::store().conn;
    let conversation = conversations::get(conn, addressee).await?.ok_or_else(|| {
        anyhow::anyhow!("completing a turn for unknown conversation '{addressee}'")
    })?;
    let running: Vec<AgentMessage> = running_for(conn, addressee)
        .await?
        .into_iter()
        .filter(|row| !awaits_preparation(row))
        .collect();
    if running.is_empty() {
        return Ok(Vec::new());
    }
    // Per-row answer and status, computed outside the transaction.
    let mut settled: Vec<SettledRow> = Vec::new();
    for row in running {
        if let Some(reason) = result.failure.clone() {
            settled.push(SettledRow {
                row,
                status: Status::Failed,
                answer: None,
                reason: Some(reason),
                transient: result.transient,
                schema_failed: false,
                failure: result.details.clone(),
            });
            continue;
        }
        let has_schema = row_has_schema(&row);
        match transform_row(&conversation, &row, &result.raw_answer).await {
            Ok(answer) => {
                if has_schema && answer.trim().is_empty() {
                    settled.push(SettledRow {
                        row,
                        status: Status::Failed,
                        answer: None,
                        reason: Some("no_response".to_string()),
                        transient: false,
                        schema_failed: true,
                        failure: FailureDetails::default(),
                    });
                } else {
                    settled.push(SettledRow {
                        row,
                        status: Status::Done,
                        answer: Some(answer),
                        reason: None,
                        transient: false,
                        schema_failed: false,
                        failure: FailureDetails::default(),
                    });
                }
            }
            Err(failure) if row_fail_open(&row) && !result.raw_answer.trim().is_empty() => {
                if failure.transient && row.retry_count < i64::from(MAX_ROW_RETRIES) {
                    settled.push(SettledRow {
                        row,
                        status: Status::Failed,
                        answer: Some(result.raw_answer.clone()),
                        reason: Some(failure.reason),
                        transient: true,
                        schema_failed: false,
                        failure: failure.details,
                    });
                } else {
                    tracing::warn!(
                        row = row.id,
                        reason = %failure.details.cause(),
                        "Schema transform failed on a fail-open row — the raw answer is kept"
                    );
                    settled.push(SettledRow {
                        row,
                        status: Status::Done,
                        answer: Some(result.raw_answer.clone()),
                        reason: None,
                        transient: false,
                        schema_failed: false,
                        failure: failure.details,
                    });
                }
            }
            Err(failure) => {
                let answer =
                    (!result.raw_answer.trim().is_empty()).then(|| result.raw_answer.clone());
                settled.push(SettledRow {
                    row,
                    status: Status::Failed,
                    answer,
                    reason: Some(failure.reason),
                    transient: failure.transient,
                    schema_failed: true,
                    failure: failure.details,
                });
            }
        }
    }

    let commit = crate::db::write_tx(conn, |tx| {
        let settled = settled.clone();
        let conversation = conversation.clone();
        let result = result.clone();
        let addressee = addressee.to_string();
        Box::pin(async move {
            let settled_ref = &settled;
            let conv_ref = &conversation;
            let result_ref = &result;
            let addressee = addressee.as_str();
            let now = db::now();
            // CAS: only a row still `running` is settled — a row concurrently stopped stays `stopped` and
            // produces no delivery.
            let mut applied: HashSet<i64> = HashSet::new();
            for settled_row in settled_ref {
                let row = &settled_row.row;
                let work = settled_work_json(
                    row,
                    settled_row.status,
                    settled_row.transient,
                    settled_row.schema_failed,
                );
                let failure_class = settled_row
                    .failure
                    .class
                    .map(crate::retry::FailureClass::label);
                let failure_attempts = settled_row
                    .failure
                    .attempts
                    .and_then(|n| i64::try_from(n).ok());
                let changed = tx
                    .execute(
                        "UPDATE messages \
                     SET status = ?1, answer = ?2, reason = ?3, updated_at = ?4, finished_at = ?4, \
                         work = ?6, failure_class = ?7, failure_attempts = ?8, failure_error = ?9 \
                     WHERE id = ?5 AND status = 'running'",
                        params![
                            settled_row.status.as_str(),
                            settled_row.answer.as_deref(),
                            settled_row.reason.as_deref(),
                            now.as_str(),
                            row.id,
                            work.as_deref(),
                            failure_class,
                            failure_attempts,
                            settled_row.failure.error.as_deref()
                        ],
                    )
                    .await
                    .context("settle a running row")?;
                if changed > 0 {
                    applied.insert(row.id);
                }
            }
            let settled_now: Vec<SettledRow> = settled_ref
                .iter()
                .filter(|settled_row| applied.contains(&settled_row.row.id))
                .cloned()
                .collect();
            conversations::touch_tx(tx, addressee).await?;

            // The answer belongs to the turn, not to a request row: each destination receives it
            // once, a schema row's own answer is returned to an asking conversation on its own, and
            // a failure notice is its own delivery.
            let role_label = conv_ref
                .role()
                .map(|role| role.as_str().to_string())
                .unwrap_or_default();
            let mut answer_candidates: HashMap<Destination, Vec<AgentMessage>> = HashMap::new();
            let mut failed_candidates: HashMap<(Destination, String), Vec<AgentMessage>> =
                HashMap::new();
            let mut failed_order: Vec<(Destination, String)> = Vec::new();
            let mut non_schema_rows: Vec<AgentMessage> = Vec::new();
            let mut planned: Vec<RowDelivery> = Vec::new();
            for settled_row in &settled_now {
                let row = &settled_row.row;
                let schema = row_has_schema(row);
                if !schema {
                    non_schema_rows.push(row.clone());
                }
                if !row.is_request {
                    continue;
                }
                let Some(destination) = sender_destination_tx(tx, row).await? else {
                    continue;
                };
                match settled_row.status {
                    Status::Done if schema => {
                        // A schema answer is row data: it never goes into a user chat, and returns
                        // to an asking conversation on its own.
                        if matches!(destination, Destination::Conversation(_)) {
                            planned.push(RowDelivery::Schema {
                                destination,
                                text: settled_row.answer.clone().unwrap_or_default(),
                                row: Box::new(row.clone()),
                            });
                        }
                    }
                    Status::Done => {
                        answer_candidates
                            .entry(destination.clone())
                            .or_default()
                            .push(row.clone());
                        planned.push(RowDelivery::Answer(destination));
                    }
                    Status::Failed if row.parent.is_none() => {
                        let key = (destination, settled_row.reason.clone().unwrap_or_default());
                        if !failed_candidates.contains_key(&key) {
                            failed_order.push(key.clone());
                        }
                        failed_candidates.entry(key).or_default().push(row.clone());
                    }
                    _ => {}
                }
            }
            let mut deliveries: Vec<Delivery> = Vec::new();
            let mut delivered: HashSet<Destination> = HashSet::new();
            let mut answered: HashSet<Destination> = HashSet::new();
            for item in planned {
                match item {
                    RowDelivery::Answer(destination) => {
                        if !answered.insert(destination.clone()) {
                            continue;
                        }
                        let Some(source) = answer_candidates
                            .get(&destination)
                            .and_then(|candidates| pick_source(candidates))
                        else {
                            continue;
                        };
                        if let Some(delivery) = delivery_for(
                            &role_label,
                            destination.clone(),
                            result_ref.raw_answer.clone(),
                            source,
                        ) {
                            delivered.insert(destination);
                            deliveries.push(delivery);
                        }
                    }
                    RowDelivery::Schema {
                        destination,
                        text,
                        row,
                    } => {
                        if let Some(delivery) =
                            delivery_for(&role_label, destination.clone(), text, &row)
                        {
                            delivered.insert(destination);
                            deliveries.push(delivery);
                        }
                    }
                }
            }
            // The conversation's owner: a (non-guest) Assistant's own chat, the admin assistant
            // conversation for a manager, none for every other conversation. It receives the turn's
            // answer once when the turn produced one and no delivery already targets it — never for
            // a turn that settled only schema rows.
            if result_ref.failure.is_none()
                && !result_ref.raw_answer.trim().is_empty()
                && !non_schema_rows.is_empty()
            {
                let owner = match conv_ref.kind {
                    Kind::Assistant if is_admin_viewer(conv_ref) => Some(Destination::UserChat {
                        user: conv_ref.account.clone(),
                    }),
                    Kind::Manager => {
                        let spec = conversations::NewConversation::new(Kind::Assistant)
                            .account(crate::users::ADMIN_USER_NAME);
                        let admin = conversations::ensure_named_tx(tx, &spec).await?;
                        Some(Destination::Conversation(admin.id))
                    }
                    _ => None,
                };
                if let Some(owner) = owner
                    && !delivered.contains(&owner)
                    && let Some(source) = pick_source(&non_schema_rows)
                    && let Some(delivery) =
                        delivery_for(&role_label, owner, result_ref.raw_answer.clone(), source)
                {
                    deliveries.push(delivery);
                }
            }
            // Failure notices: their own delivery, never merged into the answer, and an identical
            // notice for one destination is sent once.
            for key in failed_order {
                let Some(source) = failed_candidates
                    .get(&key)
                    .and_then(|candidates| pick_source(candidates))
                else {
                    continue;
                };
                let (destination, reason) = key;
                if let Some(delivery) = delivery_for(&role_label, destination, reason, source) {
                    deliveries.push(delivery);
                }
            }

            // The workspace keys whose folders anchor the turn's outbound media markers: the
            // conversation's own folder first, then every settled row's workspace.
            let turn_workspaces = turn_media_workspaces(
                conv_ref,
                settled_now
                    .iter()
                    .map(|settled_row| settled_row.row.workspace.as_str()),
            );
            for delivery in &mut deliveries {
                delivery.workspaces.clone_from(&turn_workspaces);
            }
            // Note rows and rows to the user for the built deliveries, inside the same transaction.
            let mut written: Vec<Delivery> = Vec::with_capacity(deliveries.len());
            for delivery in deliveries {
                if let Some(written_delivery) = write_delivery_tx(tx, &delivery, addressee).await? {
                    written.push(written_delivery);
                }
            }
            let cleanup_works: Vec<Option<Value>> = if conv_ref.kind == Kind::Cleanup {
                settled_now
                    .iter()
                    .map(|settled_row| settled_row.row.work.clone())
                    .collect()
            } else {
                Vec::new()
            };
            // Each settled discovery row's own (transformed) answer and work: a pass row and a
            // standalone diagnostics refresh can share one drain batch.
            let discovery: Vec<DiscoveryAnswer> = if conv_ref.kind == Kind::Discovery {
                settled_now
                    .iter()
                    .map(|settled_row| DiscoveryAnswer {
                        row_id: settled_row.row.id,
                        answer: (settled_row.status == Status::Done)
                            .then(|| settled_row.answer.clone())
                            .flatten(),
                        work: settled_row.row.work.clone(),
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let maintainer_row: Option<i64> = if conv_ref.kind == Kind::Maintainer {
                settled_now
                    .iter()
                    .filter(|settled_row| settled_row.status == Status::Done)
                    .map(|settled_row| settled_row.row.id)
                    .min()
            } else {
                None
            };
            Ok::<TurnCommit, anyhow::Error>(TurnCommit {
                deliveries: written,
                cleanup_works,
                applied: !settled_now.is_empty(),
                statuses: settled_now
                    .into_iter()
                    .map(|settled_row| (settled_row.row, settled_row.status))
                    .collect(),
                discovery,
                maintainer_row,
            })
        })
    })
    .await?;

    for (row, status) in &commit.statuses {
        crate::chat::announce_row_status(row, *status);
    }
    // A settled research cleanup row frees its run folder after commit.
    for work in &commit.cleanup_works {
        free_cleanup_folder(work.as_ref()).await;
    }
    // A discovery conversation's turn persists the workspace context and settles its pass: the
    // discovery producer places the note rows and does not wait. Every settled row's own answer and
    // work is persisted.
    if commit.applied && conversation.kind == Kind::Discovery {
        for row in &commit.discovery {
            if let Err(e) = crate::workspace::persist_discovery_answer(
                &conversation,
                row.row_id,
                row.answer.as_deref(),
                row.work.as_ref(),
            )
            .await
            {
                tracing::warn!(
                    conversation = %conversation.id,
                    error = %e,
                    "Failed to persist a discovery answer"
                );
            }
        }
    }
    // A maintainer round that settled done carries its observations into the next run.
    if let Some(row_id) = commit.maintainer_row {
        crate::agent::maintainer::extract_recommendations_after_round(&conversation, row_id).await;
    }
    Ok(commit.deliveries)
}

/// The failure marks a failed row's `work` can carry; a later attempt clears them.
const TRANSIENT_MARK: &str = "transient";
const SCHEMA_FAILED_MARK: &str = "schema_failed";
const FAILURE_MARKS: [&str; 2] = [TRANSIENT_MARK, SCHEMA_FAILED_MARK];

/// The `work` JSON a settled row carries: a failed row records whether its failure was
/// provider-class and whether a schema transformation failed, so a code body (a discovery pass, a
/// slot) can tell a retryable or schema failure from a genuine one; every other row keeps its work
/// unchanged.
fn settled_work_json(
    row: &AgentMessage,
    status: Status,
    transient: bool,
    schema_failed: bool,
) -> Option<String> {
    if status != Status::Failed {
        return row.work.as_ref().map(Value::to_string);
    }
    let mut work = row.work.clone().unwrap_or_else(|| serde_json::json!({}));
    if let Some(object) = work.as_object_mut() {
        clear_failure_marks(object);
        for (mark, failed) in FAILURE_MARKS.iter().zip([transient, schema_failed]) {
            if failed {
                object.insert((*mark).to_string(), Value::Bool(true));
            }
        }
    }
    if work.as_object().is_some_and(serde_json::Map::is_empty) {
        return None;
    }
    Some(work.to_string())
}

/// Serialize a row's `work` without its failure marks; an empty object becomes `None`.
fn work_without_failure_marks(work: Option<Value>) -> Option<String> {
    let mut work = work?;
    if let Some(object) = work.as_object_mut() {
        clear_failure_marks(object);
    }
    if work.as_object().is_some_and(serde_json::Map::is_empty) {
        return None;
    }
    Some(work.to_string())
}

fn clear_failure_marks(object: &mut serde_json::Map<String, Value>) {
    for mark in FAILURE_MARKS {
        object.remove(mark);
    }
}

/// Whether a row's answer is transformed by its own extraction schema.
fn row_has_schema(row: &AgentMessage) -> bool {
    row.work.as_ref().and_then(|w| w.get("schema")).is_some()
}

/// The row a delivery anchors on: the oldest with a non-empty, non-silent channel, else the oldest
/// with a non-empty channel, else the oldest row. An empty-channel automation row or a silent
/// (`agents_api`) row never anchors a reply when a user-facing row settled with it.
fn pick_source(rows: &[AgentMessage]) -> Option<&AgentMessage> {
    rows.iter()
        .find(|row| !row.channel.is_empty() && !crate::chat::is_silent_channel(&row.channel))
        .or_else(|| rows.iter().find(|row| !row.channel.is_empty()))
        .or_else(|| rows.first())
}

/// A delivery anchored on `source` with no written row yet; `workspaces` starts as the source's
/// own workspace.
fn delivery_anchored(
    role: &str,
    destination: Destination,
    text: String,
    source: &AgentMessage,
) -> Delivery {
    Delivery {
        destination,
        text,
        role: Some(role.to_string()),
        parent: Some(source.id),
        workspace: source.workspace.clone(),
        workspaces: one_workspace(&source.workspace),
        account: source.account.clone(),
        channel: source.channel.clone(),
        row_id: None,
    }
}

/// One delivery anchored on `source`, or `None` when its text is blank.
fn delivery_for(
    role: &str,
    destination: Destination,
    text: String,
    source: &AgentMessage,
) -> Option<Delivery> {
    if text.trim().is_empty() {
        return None;
    }
    Some(delivery_anchored(role, destination, text, source))
}

/// The destination a request row's sender names: a user chat for a `user:<name>` sender, a note row
/// for a model-loop conversation. `None` for `system`, a code kind, or a sender that no longer
/// exists — the answer stays in the row. Runs inside the completion transaction.
async fn sender_destination_tx(
    tx: &TxGuard<'_>,
    row: &AgentMessage,
) -> Result<Option<Destination>> {
    if let Some(user) = sender_user(&row.sender) {
        // The recipient no longer exists: the answer stays in the row.
        let exists = tx
            .query("SELECT 1 FROM users WHERE name = ?1 LIMIT 1", params![user])
            .await?;
        if exists.is_empty() {
            return Ok(None);
        }
        return Ok(Some(Destination::UserChat {
            user: user.to_string(),
        }));
    }
    if sender_peer(&row.sender).is_some() {
        return Ok(Some(Destination::UserChat {
            user: crate::users::ADMIN_USER_NAME.to_string(),
        }));
    }
    if is_system(&row.sender) {
        return Ok(None);
    }
    let Some(sender_conv) = conversations::get_tx(tx, &row.sender).await? else {
        // The recipient no longer exists: no note row, the answer stays in `answer`.
        return Ok(None);
    };
    if sender_conv.kind.is_model_loop() {
        return Ok(Some(Destination::Conversation(sender_conv.id)));
    }
    Ok(None)
}

/// Write one delivery inside the caller's transaction by the common answer rule: a note row into a
/// model-loop conversation (skipped when the recipient no longer exists), or a row to the user
/// (`addressee = user:<name>`, terminal at once) for a user chat. Returns the delivery carrying the
/// written row id (None for a note), or `None` when nothing was written.
async fn write_delivery_tx(
    tx: &TxGuard<'_>,
    delivery: &Delivery,
    answerer: &str,
) -> Result<Option<Delivery>> {
    match &delivery.destination {
        Destination::Conversation(target) => {
            if conversations::get_tx(tx, target).await?.is_none() {
                return Ok(None);
            }
            let note = NewMessage::new(target.clone(), answerer, delivery.text.clone())
                .parent(delivery.parent)
                .request(false)
                .workspace(delivery.workspace.clone())
                .account(delivery.account.clone())
                .channel(delivery.channel.clone());
            insert_tx(tx, &note).await?;
            Ok(Some(delivery.clone()))
        }
        Destination::UserChat { user } => {
            let msg = NewMessage::new(user_sender(user), answerer, delivery.text.clone())
                .parent(delivery.parent)
                .request(false)
                .workspace(crate::users::personal_workspace_name(user))
                .account(user.clone())
                .channel(delivery.channel.clone())
                .terminal();
            let Some(id) = insert_tx(tx, &msg).await? else {
                return Ok(None);
            };
            let mut written = delivery.clone();
            written.row_id = Some(id);
            Ok(Some(written))
        }
    }
}

/// The DB half of notifying the recipient of a failed top-level request row by the common rule: a
/// note row into a model-loop sender's conversation, or a row to the user for a user sender.
/// Returns the delivery to perform after commit. `system`, code senders and a missing recipient get
/// nothing — the reason stays in `reason`.
pub(crate) async fn notify_failed_request_tx(
    tx: &TxGuard<'_>,
    row: &AgentMessage,
    reason: &str,
    role_label: &str,
) -> Result<Option<Delivery>> {
    if !row.is_request || row.parent.is_some() {
        return Ok(None);
    }
    let Some(destination) = sender_destination_tx(tx, row).await? else {
        return Ok(None);
    };
    let delivery = delivery_anchored(role_label, destination, reason.to_string(), row);
    write_delivery_tx(tx, &delivery, &row.addressee).await
}

/// Planned handover for a code body (stage / run / chain): wait until its child rows are no longer
/// `running` — on a pause the continuing kinds (`run-agent`, a research run of role `manager`, an
/// analyze round) are not waited for — then return the code's own `running` rows to `queued`
/// without counting an attempt. Bounded by [`HANDOVER_CAP_SECS`]; a shutdown token ends the wait
/// at once, and a forced cut leaves the rows `running` so the sweep counts a death.
pub(crate) async fn code_handover(conv_id: &str, row_id: i64, pause: bool) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(HANDOVER_CAP_SECS);
    while !crate::shutdown::forced()
        && !crate::shutdown::shutdown_token().is_cancelled()
        && std::time::Instant::now() < deadline
    {
        let conn = &crate::session::store().conn;
        let Ok(rows) = work_children(conn, row_id).await else {
            break;
        };
        let mut busy = false;
        for child in rows.iter().filter(|child| child.status == Status::Running) {
            if pause
                && let Ok(Some(child_conv)) = conversations::get(conn, &child.addressee).await
                && !stops_on_pause(&child_conv, Some(child))
            {
                continue;
            }
            busy = true;
            break;
        }
        if !busy {
            break;
        }
        if !crate::shutdown::sleep_or_shutdown(std::time::Duration::from_millis(200)).await {
            break;
        }
    }
    if !crate::shutdown::forced() {
        let _ = requeue_running(conv_id).await;
    }
}

/// One sweep pass: every `running` row without a live turn goes back to `queued` (counting a
/// death: `retry_count` 2 → `failed`), except rows of paused workspaces; code kinds without a live
/// body start anew; every conversation with `queued` rows is woken unless paused.
#[expect(clippy::similar_names)]
#[expect(clippy::too_many_lines)]
pub(crate) async fn sweep() -> Result<()> {
    let conn = &crate::session::store().conn;
    let running = conn
        .query_map_strict(
            &format!("SELECT {MESSAGE_COLUMNS} FROM messages WHERE status = 'running' ORDER BY id"),
            (),
            from_row,
        )
        .await?;
    let mut convs: HashMap<String, Option<Conversation>> = HashMap::new();
    let mut paused_cache: HashMap<String, bool> = HashMap::new();
    let mut to_requeue: Vec<(i64, String)> = Vec::new();
    let mut to_fail: Vec<AgentMessage> = Vec::new();
    for row in &running {
        // A row still held for preparation is settled by its preparation (or by boot recovery at
        // startup), never by the dead-row sweep.
        if awaits_preparation(row) {
            continue;
        }
        if crate::agent::conversation_loop::is_live(&row.addressee) {
            continue;
        }
        // A row's own workspace, else its conversation's (an Assistant conversation is
        // `personal:<account>`, never paused) — the same folder `pause_blocks` reads.
        let workspace = if row.workspace.is_empty() {
            cached_conversation(conn, &mut convs, &row.addressee)
                .await?
                .map_or_else(String::new, |conv| conv.workspace.clone())
        } else {
            row.workspace.clone()
        };
        if cached_paused(conn, &mut paused_cache, &workspace).await? {
            continue;
        }
        if row.retry_count >= i64::from(MAX_ROW_RETRIES) {
            to_fail.push(row.clone());
        } else {
            to_requeue.push((row.id, row.addressee.clone()));
        }
    }
    // A top-level stage row that dies three times is a stage death: the workspace is paused and
    // the Manager gets its notice in the same transaction as the failure.
    let mut other_fail: Vec<AgentMessage> = Vec::new();
    for row in &to_fail {
        let is_stage_top = row.parent.is_none()
            && cached_conversation(conn, &mut convs, &row.addressee)
                .await?
                .is_some_and(|conv| conv.kind == Kind::Stage);
        if is_stage_top {
            // A stage death that could not be recorded leaves the row `running`: the next sweep
            // tick retries the pause and its notice instead of failing the row silently.
            if let Err(e) =
                crate::pipeline::stage_engine::sweep_death(row, "the work died three times").await
            {
                tracing::warn!(row = row.id, error = %e, "Failed to record a stage death from the sweep");
            }
        } else {
            other_fail.push(row.clone());
        }
    }
    // A failed run row with a run folder places its research cleanup in the same transaction as
    // the failure; only a code kind's row stops a work tree (a model-loop conversation's other rows
    // are its own unrelated work).
    let mut failed: Vec<(AgentMessage, Option<String>, bool)> = Vec::new();
    for row in other_fail {
        let conv = cached_conversation(conn, &mut convs, &row.addressee)
            .await?
            .cloned();
        let is_code = conv.as_ref().is_some_and(|conv| conv.kind.is_code());
        let is_run_top =
            row.parent.is_none() && conv.as_ref().is_some_and(|conv| conv.kind == Kind::Run);
        let dir = if is_run_top {
            work_exec_dir(&row.work).map(str::to_string)
        } else {
            None
        };
        failed.push((row, dir, is_code));
    }
    if !to_requeue.is_empty() || !failed.is_empty() {
        let (deliveries, failed_now) = crate::db::write_tx(conn, move |tx| {
            let requeue = to_requeue.clone();
            let fail_rows = failed.clone();
            Box::pin(async move {
                let requeue = &requeue;
                let fail_rows = &fail_rows;
                let now = db::now();
                for (id, addressee) in requeue {
                    let changed = tx
                        .execute(
                            "UPDATE messages \
                             SET status = 'queued', resumed = 1, retry_count = retry_count + 1, \
                                 updated_at = ?1, \
                                 failure_class = NULL, failure_attempts = NULL, failure_error = NULL \
                             WHERE id = ?2 AND status = 'running'",
                            params![now.as_str(), id],
                        )
                        .await?;
                    if changed > 0 {
                        conversations::touch_tx(tx, addressee).await?;
                    }
                }
                let mut deliveries = Vec::new();
                let mut failed_now = Vec::new();
                for (row, dir, is_code) in fail_rows {
                    let changed = tx
                        .execute(
                            "UPDATE messages \
                             SET status = 'failed', reason = 'the work died three times', updated_at = ?1, \
                                 finished_at = ?1, failure_class = NULL, failure_attempts = NULL, \
                                 failure_error = NULL \
                             WHERE id = ?2 AND status = 'running'",
                            params![now.as_str(), row.id],
                        )
                        .await?;
                    if changed == 0 {
                        continue;
                    }
                    if *is_code {
                        stop_code_tree_tx(
                            tx,
                            row.id,
                            &row.addressee,
                            Some("the work died three times"),
                            &now,
                        )
                        .await?;
                    }
                    if let Some(dir) = dir {
                        place_research_cleanup_tx(
                            tx,
                            &row.addressee,
                            &row.workspace,
                            &row.account,
                            dir,
                        )
                        .await?;
                    }
                    conversations::touch_tx(tx, &row.addressee).await?;
                    let role_label = conversations::get_tx(tx, &row.addressee)
                        .await?
                        .as_ref()
                        .and_then(Conversation::role)
                        .map(|role| role.as_str().to_string())
                        .unwrap_or_default();
                    if let Some(delivery) = notify_failed_request_tx(
                        tx,
                        row,
                        "the work died three times",
                        &role_label,
                    )
                    .await?
                    {
                        deliveries.push(delivery);
                    }
                    failed_now.push(row.clone());
                }
                Ok::<(Vec<Delivery>, Vec<AgentMessage>), anyhow::Error>((deliveries, failed_now))
            })
        })
        .await?;
        for row in &failed_now {
            crate::chat::announce_row_status(row, Status::Failed);
        }
        crate::agent::conversation_loop::perform_deliveries(deliveries).await;
        for row in &failed_now {
            let Some(conv) = cached_conversation(conn, &mut convs, &row.addressee)
                .await?
                .cloned()
            else {
                continue;
            };
            if conv.kind == Kind::Cleanup {
                free_cleanup_folder(row.work.as_ref()).await;
            } else if conv.kind == Kind::Discovery {
                // A discovery row that died three times is a failed pass row: finalize the pass
                // (the sweep's failure is genuine — the row carries no transient mark).
                if let Err(e) = crate::workspace::persist_discovery_answer(
                    &conv,
                    row.id,
                    None,
                    row.work.as_ref(),
                )
                .await
                {
                    tracing::warn!(
                        conversation = %conv.id,
                        error = %e,
                        "Failed to persist a failed discovery row"
                    );
                }
            }
        }
        settle_cleanups().await;
    }
    // Wake every conversation with queued rows unless its workspace pause holds them.
    let queued = conn
        .query_map_strict(
            "SELECT DISTINCT addressee FROM messages WHERE status = 'queued'",
            (),
            |row| row.get::<String>(0),
        )
        .await?;
    for addressee in queued {
        let Some(conv) = cached_conversation(conn, &mut convs, &addressee)
            .await?
            .cloned()
        else {
            continue;
        };
        let row = active_top_level_row(conn, &addressee).await.ok().flatten();
        if let Some(folder) = pause_folder(&conv, row.as_ref())
            && cached_paused(conn, &mut paused_cache, &folder).await?
        {
            continue;
        }
        wake(&addressee);
    }
    Ok(())
}

/// Read a conversation once per sweep pass.
async fn cached_conversation<'a>(
    conn: &Connection,
    cache: &'a mut HashMap<String, Option<Conversation>>,
    id: &str,
) -> Result<Option<&'a Conversation>> {
    if !cache.contains_key(id) {
        cache.insert(id.to_string(), conversations::get(conn, id).await?);
    }
    Ok(cache.get(id).and_then(Option::as_ref))
}

/// Whether a workspace is paused, read once per sweep pass.
async fn cached_paused(
    conn: &Connection,
    cache: &mut HashMap<String, bool>,
    workspace: &str,
) -> Result<bool> {
    if workspace.is_empty() || workspace.starts_with("personal:") {
        return Ok(false);
    }
    if let Some(&paused) = cache.get(workspace) {
        return Ok(paused);
    }
    let paused = workspace_paused(conn, workspace).await?;
    cache.insert(workspace.to_string(), paused);
    Ok(paused)
}

/// Whether the workspace named `workspace` is paused. A personal folder (`personal:<user>`) is
/// never paused.
async fn workspace_paused(conn: &Connection, workspace: &str) -> Result<bool> {
    if workspace.is_empty() || workspace.starts_with("personal:") {
        return Ok(false);
    }
    let rows = conn
        .query(
            "SELECT paused FROM workspaces WHERE name = ?1",
            params![workspace],
        )
        .await
        .context("read a workspace's pause flag")?;
    Ok(rows
        .first()
        .and_then(|row| row.get::<i64>(0).ok())
        .is_some_and(|paused| paused != 0))
}

/// Age cleanup: delete finished rows older than 30 days by `finished_at`; expire and delete
/// `queued` rows older than 30 days by `created_at`; never touch `running` rows. A row with a
/// child row is kept, so a retained child keeps its true root sender.
pub(crate) async fn age_cleanup() -> Result<u64> {
    let conn = &crate::session::store().conn;
    let now = chrono::Utc::now();
    let finished_cutoff = (now - chrono::Duration::days(FINISHED_RETENTION_DAYS)).to_rfc3339();
    let queued_cutoff = (now - chrono::Duration::days(QUEUED_EXPIRY_DAYS)).to_rfc3339();
    crate::db::write_tx(conn, move |tx| {
        let finished_cutoff = finished_cutoff.clone();
        let queued_cutoff = queued_cutoff.clone();
        let now = now.to_rfc3339();
        Box::pin(async move {
            // Expire old queued rows first (a stopped row is deleted immediately by created_at).
            // A row that still has children is kept: a child's root sender walks up to it.
            let old_queued = tx
                .query(
                    "SELECT id FROM messages \
                     WHERE status = 'queued' AND created_at < ?1 \
                       AND NOT EXISTS (SELECT 1 FROM messages c WHERE c.parent = messages.id)",
                    params![queued_cutoff.as_str()],
                )
                .await?;
            let mut removed = 0u64;
            for row in &old_queued {
                let id: i64 = row.get(0)?;
                tx.execute(
                    "UPDATE messages \
                     SET status = 'stopped', reason = 'expired', updated_at = ?1, finished_at = ?1 \
                     WHERE id = ?2 AND status = 'queued'",
                    params![now.as_str(), id],
                )
                .await?;
                removed += tx
                    .execute("DELETE FROM messages WHERE id = ?1", params![id])
                    .await?;
            }
            // Finished rows age out bottom-up: a row with a child row stays until its children are
            // gone, so a retained child keeps its true root sender.
            removed += tx
                .execute(
                    "DELETE FROM messages \
                     WHERE status IN ('done', 'failed', 'stopped') AND finished_at < ?1 \
                       AND NOT EXISTS (SELECT 1 FROM messages c WHERE c.parent = messages.id)",
                    params![finished_cutoff.as_str()],
                )
                .await?;
            Ok(removed)
        })
    })
    .await
}

/// The two reads the one visibility rule makes, shared by a read connection and a transaction (a
/// stop checks the rule inside its own transaction).
trait VisibilityReader {
    fn conversation(
        &self,
        id: &str,
    ) -> impl std::future::Future<Output = Result<Option<Conversation>>> + Send;
    fn message(
        &self,
        id: i64,
    ) -> impl std::future::Future<Output = Result<Option<AgentMessage>>> + Send;
}

impl VisibilityReader for Connection {
    fn conversation(
        &self,
        id: &str,
    ) -> impl std::future::Future<Output = Result<Option<Conversation>>> + Send {
        conversations::get(self, id)
    }
    fn message(
        &self,
        id: i64,
    ) -> impl std::future::Future<Output = Result<Option<AgentMessage>>> + Send {
        get(self, id)
    }
}

impl VisibilityReader for TxGuard<'_> {
    fn conversation(
        &self,
        id: &str,
    ) -> impl std::future::Future<Output = Result<Option<Conversation>>> + Send {
        conversations::get_tx(self, id)
    }
    fn message(
        &self,
        id: i64,
    ) -> impl std::future::Future<Output = Result<Option<AgentMessage>>> + Send {
        get_tx(self, id)
    }
}

/// Whether `viewer` is the admin assistant — the one visibility rule's unrestricted branch.
#[must_use]
pub(crate) fn is_admin_viewer(viewer: &Conversation) -> bool {
    viewer.kind == Kind::Assistant && crate::users::is_admin_name(&viewer.account)
}

/// The one visibility rule over a row's columns. The admin sees everything; a conversation sees its
/// own rows (`addressee` = me with a conversation sender, or the root's sender is me), and own-row
/// beats the dead-conversation rule; a row whose addressee conversation no longer exists is visible
/// only to the admin assistant; a board row (`sender` = `system`) is nobody's; a user row is
/// visible to its addressee and the admin. Fail-closed.
async fn visible_columns_in<R: VisibilityReader + Sync>(
    reader: &R,
    viewer: &Conversation,
    addressee: &str,
    sender: &str,
    parent: Option<i64>,
) -> Result<bool> {
    if is_admin_viewer(viewer) {
        return Ok(true);
    }
    let own = (addressee == viewer.id && is_conversation_sender(sender))
        || root_sender_chain_in(reader, sender, parent).await? == viewer.id;
    if own {
        return Ok(true);
    }
    if reader.conversation(addressee).await?.is_none() {
        return Ok(false);
    }
    if is_system(sender) {
        return Ok(false);
    }
    Ok(sender_user(sender).is_some() && addressee == viewer.id)
}

/// Whether `viewer` may see `row` — the one visibility rule.
async fn visible_to_in<R: VisibilityReader + Sync>(
    reader: &R,
    viewer: &Conversation,
    row: &AgentMessage,
) -> Result<bool> {
    visible_columns_in(reader, viewer, &row.addressee, &row.sender, row.parent).await
}

/// [`visible_to_in`] over a read connection.
pub(crate) async fn visible_to(
    conn: &Connection,
    viewer: &Conversation,
    row: &AgentMessage,
) -> Result<bool> {
    visible_to_in(conn, viewer, row).await
}

/// [`visible_to_in`] inside the caller's transaction.
pub(crate) async fn visible_to_tx(
    tx: &TxGuard<'_>,
    viewer: &Conversation,
    row: &AgentMessage,
) -> Result<bool> {
    visible_to_in(tx, viewer, row).await
}

/// Whether any row addressed to `conversation` is visible to `viewer` under the one rule — the
/// live-agent listing's visibility check, reading only the columns the rule needs.
pub(crate) async fn any_row_visible(
    conn: &Connection,
    viewer: &Conversation,
    conversation: &str,
) -> Result<bool> {
    if is_admin_viewer(viewer) {
        return Ok(true);
    }
    let rows = conn
        .query(
            "SELECT addressee, sender, parent FROM messages \
             WHERE addressee = ?1 ORDER BY id DESC",
            params![conversation],
        )
        .await?;
    for row in &rows {
        let addressee: String = row.get(0)?;
        let sender: String = row.get(1)?;
        let parent: Option<i64> = row.get(2).ok().flatten();
        if visible_columns_in(conn, viewer, &addressee, &sender, parent).await? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The sender of the root row of a row's tree.
async fn root_sender_chain_in<R: VisibilityReader + Sync>(
    reader: &R,
    sender: &str,
    mut parent: Option<i64>,
) -> Result<String> {
    let mut sender = sender.to_string();
    while let Some(parent_id) = parent {
        let Some(parent_row) = reader.message(parent_id).await? else {
            break;
        };
        sender = parent_row.sender;
        parent = parent_row.parent;
    }
    Ok(sender)
}

/// Whether `viewer` owns any row of the conversation `id` (`addressee` or `sender` = `id`) — the
/// one visibility rule's own-row half applied to that conversation's rows, inside the caller's
/// transaction: a row it addressed (a conversation or user sender, never `system`) or whose root
/// sender is the viewer. Non-admin callers only — the admin owns every conversation, and the caller
/// checks that first. Reads only the columns the rule needs, caching each parent row it walks.
pub(crate) async fn owns_conversation_tx(
    tx: &TxGuard<'_>,
    viewer: &Conversation,
    id: &str,
) -> Result<bool> {
    let rows = tx
        .query(
            "SELECT addressee, sender, parent FROM messages \
             WHERE addressee = ?1 OR sender = ?1 ORDER BY id DESC",
            params![id],
        )
        .await?;
    let mut parents: HashMap<i64, Option<(String, Option<i64>)>> = HashMap::new();
    for row in &rows {
        let addressee: String = row.get(0)?;
        let sender: String = row.get(1)?;
        let parent: Option<i64> = row.get(2).ok().flatten();
        if addressee == viewer.id && !is_system(&sender) {
            return Ok(true);
        }
        if root_sender_cached(tx, &mut parents, &sender, parent).await? == viewer.id {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The sender of the root of a row's parent chain, caching each parent row it reads.
async fn root_sender_cached(
    tx: &TxGuard<'_>,
    cache: &mut HashMap<i64, Option<(String, Option<i64>)>>,
    sender: &str,
    mut parent: Option<i64>,
) -> Result<String> {
    let mut sender = sender.to_string();
    let mut seen = HashSet::new();
    while let Some(parent_id) = parent {
        if !seen.insert(parent_id) {
            break;
        }
        let entry = if let Some(entry) = cache.get(&parent_id) {
            entry.clone()
        } else {
            let rows = tx
                .query(
                    "SELECT sender, parent FROM messages WHERE id = ?1",
                    params![parent_id],
                )
                .await?;
            let entry = rows
                .first()
                .map(|row| {
                    Ok::<_, anyhow::Error>((row.get::<String>(0)?, row.get::<Option<i64>>(1)?))
                })
                .transpose()?;
            cache.insert(parent_id, entry.clone());
            entry
        };
        let Some((parent_sender, parent_parent)) = entry else {
            break;
        };
        sender = parent_sender;
        parent = parent_parent;
    }
    Ok(sender)
}

/// Whether the conversation has unfinished work it ordered itself (rows whose `sender` is the
/// conversation and whose status is `queued` or `running`). The `stage-slot` wait rule.
pub(crate) async fn has_unfinished_ordered(conn: &Connection, conversation: &str) -> Result<bool> {
    #[cfg(test)]
    if crate::util::test::take_store_failure("has_unfinished_ordered") {
        anyhow::bail!("injected store failure");
    }
    let rows = conn
        .query(
            "SELECT 1 FROM messages \
             WHERE sender = ?1 AND status IN ('queued', 'running') LIMIT 1",
            params![conversation],
        )
        .await
        .context("read a conversation's ordered work")?;
    Ok(!rows.is_empty())
}

/// Queue a `running` row whose content was prepared out of band (a channel enrichment): set its
/// text and `work` and move it to `queued` (CAS: a row no longer `running` is left alone), touching
/// its conversation when it changed.
pub(crate) async fn queue_prepared_row_tx(
    tx: &TxGuard<'_>,
    id: i64,
    text: &str,
    work: Option<&str>,
) -> Result<bool> {
    let changed = tx
        .execute(
            "UPDATE messages SET text = ?1, work = ?2, status = 'queued', updated_at = ?3 \
             WHERE id = ?4 AND status = 'running'",
            params![text, work, db::now().as_str(), id],
        )
        .await?;
    if changed > 0 {
        touch_addressee_tx(tx, id).await?;
    }
    Ok(changed > 0)
}

/// What a failure does to the row's `work` column.
#[derive(Clone, Copy)]
enum FailureWork {
    Keep,
    Clear,
}

/// Fail a row that is still unfinished (CAS: a row already settled keeps its status).
pub(crate) async fn fail_row_tx(tx: &TxGuard<'_>, id: i64, reason: &str) -> Result<bool> {
    set_failed_tx(tx, id, reason, "'queued', 'running'", FailureWork::Keep).await
}

/// Fail a `running` row whose content was still being prepared: unlike [`fail_row_tx`] it clears
/// its preparation `work`, since the row keeps nothing of the placeholder.
pub(crate) async fn fail_preparing_row_tx(tx: &TxGuard<'_>, id: i64, reason: &str) -> Result<bool> {
    set_failed_tx(tx, id, reason, "'running'", FailureWork::Clear).await
}

/// Fail a `done` row whose answer could not be accepted (a verdict that failed to parse, a
/// discovery answer that could not be stored). A row that is not `done` is left alone.
pub(crate) async fn fail_done_row_tx(tx: &TxGuard<'_>, id: i64, reason: &str) -> Result<bool> {
    set_failed_tx(tx, id, reason, "'done'", FailureWork::Keep).await
}

/// CAS one row from `from` statuses to `failed`, touching its conversation when it changed.
/// `work` says whether the failure clears the row's preparation `work`.
async fn set_failed_tx(
    tx: &TxGuard<'_>,
    id: i64,
    reason: &str,
    from: &str,
    work: FailureWork,
) -> Result<bool> {
    let work_set = match work {
        FailureWork::Keep => "",
        FailureWork::Clear => ", work = NULL",
    };
    let now = db::now();
    let sql = format!(
        "UPDATE messages \
         SET status = 'failed', reason = ?1, updated_at = ?2, finished_at = ?2, \
             failure_class = NULL, failure_attempts = NULL, failure_error = NULL{work_set} \
         WHERE id = ?3 AND status IN ({from})"
    );
    let changed = tx.execute(&sql, params![reason, now.as_str(), id]).await?;
    if changed > 0 {
        touch_addressee_tx(tx, id).await?;
    }
    Ok(changed > 0)
}

/// Whether a failed row carries the `work` mark `mark` (see [`FAILURE_MARKS`]).
fn row_failure_mark(row: &AgentMessage, mark: &str) -> bool {
    row.work
        .as_ref()
        .and_then(|work| work.get(mark))
        .and_then(Value::as_bool)
        == Some(true)
}

/// Whether a failed row's failure was provider-class (a later attempt may clear it), as recorded in
/// its `work` when the turn settled it.
#[must_use]
pub(crate) fn row_transient(row: &AgentMessage) -> bool {
    row_failure_mark(row, TRANSIENT_MARK)
}

/// Whether a failed row's schema transformation could not be extracted, as recorded in its `work`
/// when the turn settled it.
#[must_use]
pub(crate) fn row_schema_failed(row: &AgentMessage) -> bool {
    row_failure_mark(row, SCHEMA_FAILED_MARK)
}

/// Whether a row keeps its raw answer when its schema extraction cannot produce one.
fn row_fail_open(row: &AgentMessage) -> bool {
    row.work
        .as_ref()
        .and_then(|work| work.get("fail_open"))
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

/// Return a failed child row to `queued` for another attempt (its code saw a provider-class
/// failure), counting it in `retry_count`: a row already at [`MAX_ROW_RETRIES`] stays `failed` and
/// returns `false`. The stale completion state (`finished_at`, `answer`, `reason`) and the failure
/// marks are cleared so the next attempt starts fresh. The caller wakes the row's conversation
/// after the transaction.
pub(crate) async fn requeue_failed_row(row_id: i64) -> Result<bool> {
    let conn = &crate::session::store().conn;
    crate::db::write_tx(conn, move |tx| {
        Box::pin(async move {
            let max_retries = i64::from(MAX_ROW_RETRIES);
            let rows = tx
                .query(
                    "SELECT work FROM messages \
                     WHERE id = ?1 AND status = 'failed' AND retry_count < ?2",
                    params![row_id, max_retries],
                )
                .await?;
            let Some(row) = rows.first() else {
                return Ok(false);
            };
            let work = row
                .get::<Option<String>>(0)?
                .and_then(|raw| serde_json::from_str::<Value>(&raw).ok());
            let work = work_without_failure_marks(work);
            let now = db::now();
            let changed = tx
                .execute(
                    "UPDATE messages \
                     SET status = 'queued', resumed = 1, retry_count = retry_count + 1, updated_at = ?1, \
                         finished_at = NULL, answer = NULL, reason = NULL, work = ?2, \
                         failure_class = NULL, failure_attempts = NULL, failure_error = NULL \
                     WHERE id = ?3 AND status = 'failed' AND retry_count < ?4",
                    params![now.as_str(), work.as_deref(), row_id, max_retries],
                )
                .await?;
            if changed > 0 {
                touch_addressee_tx(tx, row_id).await?;
            }
            Ok::<bool, anyhow::Error>(changed > 0)
        })
    })
    .await
}

/// Bump the activity clock of the conversation a row belongs to, inside the caller's transaction.
pub(crate) async fn touch_addressee_tx(tx: &TxGuard<'_>, row_id: i64) -> Result<()> {
    tx.execute(
        "UPDATE conversations SET activity_at = ?1 \
         WHERE id = (SELECT addressee FROM messages WHERE id = ?2)",
        params![db::now().as_str(), row_id],
    )
    .await?;
    Ok(())
}

/// Complete a code kind's own row with its answer and `done` in one transaction, stop its
/// unfinished children, then deliver the answer to its sender by the common rule.
pub(crate) async fn complete_code_row(row_id: i64, answer: &str) -> Result<()> {
    settle_code_row(row_id, Status::Done, Some(answer), None, None).await
}

/// Fail a code kind's own row with a reason in one transaction, stop its unfinished children, and
/// notify its sender with the reason by the common rule.
pub(crate) async fn fail_code_row(row_id: i64, reason: &str) -> Result<()> {
    settle_code_row(row_id, Status::Failed, None, Some(reason), None).await
}

/// Settle a run row (a deep research run with a run folder): the code completion plus the
/// research cleanup row in the same transaction. A quick analyze round has no run folder and
/// places no cleanup. `status` is `Done`, `Failed` or `Stopped`.
pub(crate) async fn finish_run_row(
    row: &AgentMessage,
    status: Status,
    answer: Option<&str>,
    reason: Option<&str>,
) -> Result<()> {
    let exec_dir = work_exec_dir(&row.work);
    settle_code_row(row.id, status, answer, reason, exec_dir).await
}

/// Settle a code kind's own row in one transaction: CAS the row, stop its work tree, deliver the
/// answer / reason to its sender by the common rule (note row into a model-loop conversation,
/// chat history + channel delivery for `user:<name>`, nothing for `system` or a code kind), and —
/// when `cleanup_dir` is `Some` — place its research cleanup row in the same transaction.
async fn settle_code_row(
    row_id: i64,
    status: Status,
    answer: Option<&str>,
    reason: Option<&str>,
    cleanup_dir: Option<&str>,
) -> Result<()> {
    let conn = &crate::session::store().conn;
    let Some(row) = get(conn, row_id).await? else {
        return Ok(());
    };
    let conversation = conversations::get(conn, &row.addressee).await?;
    let role_label = conversation
        .as_ref()
        .map(Conversation::role_label)
        .unwrap_or_default();
    let deliveries = crate::db::write_tx(conn, |tx| {
        let row = row.clone();
        let role_label = role_label.clone();
        let answer = answer.map(str::to_string);
        let reason = reason.map(str::to_string);
        let cleanup_dir = cleanup_dir.map(str::to_string);
        Box::pin(async move {
            settle_code_row_tx(
                tx,
                &row,
                status,
                answer.as_deref(),
                reason.as_deref(),
                cleanup_dir.as_deref(),
                &role_label,
            )
            .await
        })
    })
    .await?;
    if let Some(deliveries) = deliveries {
        deliver_code_deliveries(deliveries).await;
    }
    Ok(())
}

/// Settle a code kind's own row inside the caller's transaction: CAS the row, stop its work
/// tree, deliver the answer / reason to its sender by the common rule (note row / row to user),
/// and — when `cleanup_dir` is `Some` — place its research cleanup row. Returns `None` when the
/// CAS matched no row (already stopped / settled), otherwise the deliveries to perform after
/// commit.
pub(crate) async fn settle_code_row_tx(
    tx: &TxGuard<'_>,
    row: &AgentMessage,
    status: Status,
    answer: Option<&str>,
    reason: Option<&str>,
    cleanup_dir: Option<&str>,
    role_label: &str,
) -> Result<Option<Vec<Delivery>>> {
    let now = db::now();
    let changed = tx
        .execute(
            "UPDATE messages \
             SET status = ?1, answer = COALESCE(?2, answer), reason = COALESCE(?3, reason), \
                 updated_at = ?4, finished_at = ?4, failure_class = NULL, failure_attempts = NULL, \
                 failure_error = NULL \
             WHERE id = ?5 AND status IN ('queued', 'running')",
            params![status.as_str(), answer, reason, now.as_str(), row.id],
        )
        .await
        .context("settle a code row")?;
    if changed == 0 {
        return Ok(None);
    }
    let child_reason = if status == Status::Done {
        "the code kind ended"
    } else {
        reason.unwrap_or("the code kind ended")
    };
    stop_code_tree_tx(tx, row.id, &row.addressee, Some(child_reason), &now).await?;
    conversations::touch_tx(tx, &row.addressee).await?;
    let text = if status == Status::Done {
        answer
    } else {
        reason
    };
    // After the tree stop, so the answer's note row is not stopped with the tree.
    let deliveries = deliver_code_answer_tx(tx, row, text, role_label).await?;
    if let Some(exec_dir) = cleanup_dir {
        place_research_cleanup_tx(tx, &row.addressee, &row.workspace, &row.account, exec_dir)
            .await?;
    }
    Ok(Some(deliveries))
}

/// Perform a code row's deliveries after commit and wake any cleanup rows it placed.
pub(crate) async fn deliver_code_deliveries(deliveries: Vec<Delivery>) {
    crate::agent::conversation_loop::perform_deliveries(deliveries).await;
    settle_cleanups().await;
}

/// Deliver a code kind's answer (or failure reason) to its sender by the common rule: a note row
/// into a model-loop sender conversation, or a chat-history bubble for `user:<name>`; a code kind,
/// `system` or a missing recipient gets nothing (the answer stays in the row). Returns the
/// deliveries to perform after commit.
async fn deliver_code_answer_tx(
    tx: &TxGuard<'_>,
    row: &AgentMessage,
    text: Option<&str>,
    role_label: &str,
) -> Result<Vec<Delivery>> {
    let Some(text) = text.filter(|text| !text.trim().is_empty()) else {
        return Ok(Vec::new());
    };
    let Some(destination) = sender_destination_tx(tx, row).await? else {
        return Ok(Vec::new());
    };
    let delivery = delivery_anchored(role_label, destination, text.to_string(), row);
    let Some(written) = write_delivery_tx(tx, &delivery, &row.addressee).await? else {
        return Ok(Vec::new());
    };
    Ok(vec![written])
}

/// The latest top-level row addressed to `conversation`, if any. It does not create one.
pub(crate) async fn top_level_row(
    conn: &Connection,
    conversation: &str,
) -> Result<Option<AgentMessage>> {
    conn.query_optional(
        &format!(
            "SELECT {MESSAGE_COLUMNS} FROM messages \
             WHERE addressee = ?1 AND parent IS NULL ORDER BY id DESC LIMIT 1"
        ),
        params![conversation],
        from_row,
    )
    .await
}

/// The active (unfinished) top-level row of a conversation, inside the caller's transaction.
pub(crate) async fn active_top_level_row_tx(
    tx: &TxGuard<'_>,
    conversation: &str,
) -> Result<Option<AgentMessage>> {
    let rows = tx
        .query(
            &format!(
                "SELECT {MESSAGE_COLUMNS} FROM messages \
                 WHERE addressee = ?1 AND parent IS NULL AND status IN ('queued', 'running') \
                 ORDER BY id DESC LIMIT 1"
            ),
            params![conversation],
        )
        .await?;
    rows.first().map(from_row).transpose()
}

/// The active (unfinished) top-level row of a conversation, if any.
pub(crate) async fn active_top_level_row(
    conn: &Connection,
    conversation: &str,
) -> Result<Option<AgentMessage>> {
    conn.query_optional(
        &format!(
            "SELECT {MESSAGE_COLUMNS} FROM messages \
             WHERE addressee = ?1 AND parent IS NULL AND status IN ('queued', 'running') \
             ORDER BY id DESC LIMIT 1"
        ),
        params![conversation],
        from_row,
    )
    .await
}

/// The work JSON's `analysis` field (`quick` / `deep`), if any.
#[must_use]
#[expect(clippy::ref_option)]
pub(crate) fn work_analysis(work: &Option<Value>) -> Option<&str> {
    work.as_ref()
        .and_then(|w| w.get("analysis"))
        .and_then(Value::as_str)
}

/// The work JSON's `exec_dir` field, if any.
#[must_use]
#[expect(clippy::ref_option)]
pub(crate) fn work_exec_dir(work: &Option<Value>) -> Option<&str> {
    work.as_ref()
        .and_then(|w| w.get("exec_dir"))
        .and_then(Value::as_str)
}

/// Parse a `job_id` argument (`agents stop --job-id` / `agents result --job-id`) as a row id.
pub(crate) fn parse_row_id(raw: &str) -> Result<i64> {
    raw.parse::<i64>()
        .map_err(|_| anyhow::anyhow!("usage: '{raw}' is not a message id"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conversations::NewConversation;

    fn message_row(addressee: &str, sender: &str, text: &str) -> AgentMessage {
        AgentMessage {
            id: 1,
            parent: None,
            addressee: addressee.to_string(),
            sender: sender.to_string(),
            text: text.to_string(),
            workspace: String::new(),
            account: String::new(),
            channel: String::new(),
            is_request: true,
            work: None,
            status: Status::Queued,
            answer: None,
            reason: None,
            retry_count: 0,
            resumed: false,
            created_at: String::new(),
            updated_at: String::new(),
            finished_at: None,
            reply_to: None,
            failure_class: None,
            failure_attempts: None,
            failure_error: None,
        }
    }

    async fn create_conversation(kind: Kind, account: &str, name: &str) -> Conversation {
        let mut spec = NewConversation::new(kind).account(account);
        if !name.is_empty() {
            spec = spec.name(name);
        }
        conversations::create(&spec)
            .await
            .expect("create conversation")
    }

    async fn insert_message(msg: NewMessage) -> i64 {
        let conn = &crate::session::store().conn;
        crate::db::write_tx(conn, move |tx| {
            let msg = msg.clone();
            Box::pin(
                async move { Ok::<i64, anyhow::Error>(insert_tx(tx, &msg).await?.unwrap_or(0)) },
            )
        })
        .await
        .expect("insert message")
    }

    async fn remove_conversation(conv_id: &str) {
        let conn = &crate::session::store().conn;
        conn.execute(
            "DELETE FROM messages WHERE addressee = ?1 OR sender = ?1",
            params![conv_id],
        )
        .await
        .expect("delete conversation rows");
        let tx = conn.begin_tx().await.expect("begin delete tx");
        conversations::delete_tx(&tx, conv_id)
            .await
            .expect("delete conversation");
        tx.commit().await.expect("commit delete");
    }

    #[test]
    fn user_sender_and_sender_user_round_trip() {
        assert_eq!(user_sender("alice"), "user:alice");
        assert_eq!(sender_user("user:alice"), Some("alice"));
        assert_eq!(sender_user("alice"), None);
        assert_eq!(sender_user(SYSTEM), None);
        assert_eq!(sender_user("user:"), Some(""));
    }

    #[test]
    fn sender_classification_separates_system_user_and_conversation() {
        assert!(is_system(SYSTEM));
        assert!(!is_system(&user_sender("alice")));
        assert!(!is_system("conv_1"));
        assert!(is_conversation_sender("conv_1"));
        assert!(!is_conversation_sender(SYSTEM));
        assert!(!is_conversation_sender(&user_sender("alice")));
        let fingerprint = "ab".repeat(32);
        let peer = peer_sender(&fingerprint);
        assert!(!is_conversation_sender(&peer));
    }

    #[test]
    fn parse_row_id_accepts_an_integer_and_refuses_other_text() {
        assert_eq!(parse_row_id("42").expect("numeric id"), 42);
        let err = parse_row_id("not-an-id").expect_err("non-numeric text is refused");
        assert!(err.to_string().starts_with("usage:"));
    }

    #[test]
    fn work_analysis_and_exec_dir_read_their_fields() {
        let work = Some(serde_json::json!({"analysis": "deep", "exec_dir": "/tmp/run"}));
        assert_eq!(work_analysis(&work), Some("deep"));
        assert_eq!(work_exec_dir(&work), Some("/tmp/run"));
        let empty: Option<Value> = None;
        assert_eq!(work_analysis(&empty), None);
        assert_eq!(work_exec_dir(&empty), None);
        let wrong = Some(serde_json::json!({"analysis": 3, "exec_dir": false}));
        assert_eq!(work_analysis(&wrong), None);
        assert_eq!(work_exec_dir(&wrong), None);
    }

    #[test]
    fn research_cleanup_text_substitutes_every_placeholder() {
        let text = research_cleanup_text("run-1", "ws-one", "/tmp/runs/run-1");
        assert!(text.contains("run-1"));
        assert!(text.contains("/tmp/runs/run-1"));
        assert!(text.contains("/tmp/runs/run-1/commands.dump"));
        assert!(text.contains("ws-one"));
        assert!(!text.contains("{{"));
    }

    #[tokio::test]
    async fn free_cleanup_folder_removes_only_research_folders_under_the_base() {
        let outside = tempfile::tempdir().expect("tempdir");
        let outside_file = outside.path().join("keep.txt");
        tokio::fs::write(&outside_file, "keep")
            .await
            .expect("write outside file");
        let outside_work = serde_json::json!({
            "trigger": "research",
            "exec_dir": outside.path().display().to_string(),
        });
        free_cleanup_folder(Some(&outside_work)).await;
        assert!(
            outside_file.exists(),
            "a path outside the research base is never removed"
        );

        let inside = crate::run_folders::run_root_path(&format!("test-{}", crate::generate_id()));
        tokio::fs::create_dir_all(&inside)
            .await
            .expect("create run folder");
        tokio::fs::write(inside.join("scratch.txt"), "x")
            .await
            .expect("write scratch file");
        let temp_work = serde_json::json!({
            "trigger": "temp",
            "exec_dir": inside.display().to_string(),
        });
        free_cleanup_folder(Some(&temp_work)).await;
        assert!(inside.exists(), "a temp cleanup does not free a run folder");

        let research_work = serde_json::json!({
            "trigger": "research",
            "exec_dir": inside.display().to_string(),
        });
        free_cleanup_folder(Some(&research_work)).await;
        assert!(
            !inside.exists(),
            "a settled research cleanup frees its run folder"
        );

        // A `..` component must not escape the base: `base/../<dir>` is the sibling directory.
        let sibling = tempfile::tempdir().expect("tempdir");
        let sibling_file = sibling.path().join("keep.txt");
        tokio::fs::write(&sibling_file, "keep")
            .await
            .expect("write sibling file");
        let escape = format!(
            "{}/../{}",
            crate::run_folders::base_dir().display(),
            sibling.path().file_name().expect("name").to_string_lossy()
        );
        crate::run_folders::free_run_folder(&escape).await;
        assert!(
            sibling_file.exists(),
            "a parent-directory escape is never removed"
        );
    }

    #[tokio::test]
    async fn insert_drain_and_requeue_round_trip() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conv = create_conversation(
            Kind::Assistant,
            &format!("drain_account_{}", crate::generate_id()),
            "",
        )
        .await;
        let first = insert_message(
            NewMessage::new(conv.id.clone(), "user:alice", "one")
                .request(true)
                .workspace("ws")
                .account(conv.account.clone()),
        )
        .await;
        let second = insert_message(
            NewMessage::new(conv.id.clone(), "user:alice", "two")
                .request(true)
                .workspace("ws")
                .account(conv.account.clone()),
        )
        .await;
        let drained = drain(&conv.id).await.expect("drain");
        assert_eq!(drained.len(), 2);
        assert!(drained.iter().all(|row| row.status == Status::Running));
        assert_eq!(drained[0].id, first);
        assert_eq!(drained[1].id, second);

        let requeued = requeue_running(&conv.id).await.expect("requeue");
        assert_eq!(requeued, vec![first, second]);
        let conn = &crate::session::store().conn;
        let unfinished = unfinished_for(conn, &conv.id)
            .await
            .expect("read unfinished rows");
        assert_eq!(unfinished.len(), 2);
        assert!(
            unfinished
                .iter()
                .all(|row| row.status == Status::Queued && row.resumed && row.retry_count == 0),
            "a planned requeue marks the rows resumed without spending an attempt"
        );

        remove_conversation(&conv.id).await;
    }

    #[tokio::test]
    async fn preparing_rows_are_left_alone_by_requeue_and_completion_until_settled() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conv = create_conversation(
            Kind::Assistant,
            &format!("prep_account_{}", crate::generate_id()),
            "",
        )
        .await;
        let for_preparing = || {
            NewMessage::new(conv.id.clone(), "peer:aa", "safe text")
                .request(true)
                .workspace("ws")
                .account(conv.account.clone())
                .work(Some(serde_json::json!({
                    PREPARING_WORK_KEY: { "staging_dir": "peer" }
                })))
                .status(Status::Running)
        };
        let preparing = insert_message(for_preparing()).await;
        let to_fail = insert_message(for_preparing()).await;
        let normal = insert_message(
            NewMessage::new(conv.id.clone(), "user:alice", "run")
                .request(true)
                .workspace("ws")
                .account(conv.account.clone()),
        )
        .await;
        let drained = drain(&conv.id).await.expect("drain");
        assert_eq!(drained.len(), 1);
        assert_eq!(drained[0].id, normal);
        assert_eq!(
            requeue_running(&conv.id).await.expect("requeue"),
            vec![normal],
            "a preparing row is not requeued"
        );
        drain(&conv.id).await.expect("drain again");
        complete_turn(&conv.id, TurnResult::answered("done"))
            .await
            .expect("complete turn");
        let conn = &crate::session::store().conn;
        for id in [preparing, to_fail] {
            let row = get(conn, id).await.expect("get").expect("row");
            assert_eq!(row.status, Status::Running, "a preparing row stays running");
        }
        let queued = crate::db::write_tx(conn, move |tx| {
            Box::pin(
                async move { queue_prepared_row_tx(tx, preparing, "prepared text", None).await },
            )
        })
        .await
        .expect("queue prepared row");
        assert!(queued);
        let row = get(conn, preparing).await.expect("get").expect("row");
        assert_eq!(row.status, Status::Queued);
        assert_eq!(row.text, "prepared text");
        assert!(row.work.is_none());
        let failed = crate::db::write_tx(conn, move |tx| {
            Box::pin(async move { fail_preparing_row_tx(tx, to_fail, "lost").await })
        })
        .await
        .expect("fail preparing row");
        assert!(failed);
        let row = get(conn, to_fail).await.expect("get").expect("row");
        assert_eq!(row.status, Status::Failed);
        assert!(row.work.is_none());
        remove_conversation(&conv.id).await;
    }

    #[tokio::test]
    async fn requeue_running_in_touches_only_its_workspace() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conv = create_conversation(
            Kind::Branch,
            &format!("ws_scope_account_{}", crate::generate_id()),
            &format!("ws-scope-{}", crate::generate_id()),
        )
        .await;
        let first = insert_message(
            NewMessage::new(conv.id.clone(), SYSTEM, "a")
                .request(false)
                .workspace("ws_scope_a")
                .account(conv.account.clone()),
        )
        .await;
        let second = insert_message(
            NewMessage::new(conv.id.clone(), SYSTEM, "b")
                .request(false)
                .workspace("ws_scope_b")
                .account(conv.account.clone()),
        )
        .await;
        let conn = &crate::session::store().conn;
        conn.execute(
            "UPDATE messages SET status = 'running' WHERE id IN (?1, ?2)",
            params![first, second],
        )
        .await
        .expect("mark both rows running");

        let moved = requeue_running_in(&conv.id, "ws_scope_a")
            .await
            .expect("requeue");
        assert_eq!(moved, vec![first], "only the named workspace's row moves");
        assert_eq!(
            get(conn, first).await.unwrap().unwrap().status,
            Status::Queued
        );
        assert_eq!(
            get(conn, second).await.unwrap().unwrap().status,
            Status::Running
        );

        remove_conversation(&conv.id).await;
    }

    #[tokio::test]
    async fn sweep_requeues_a_dead_running_row_as_resumed_and_counts_a_death() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conv = create_conversation(
            Kind::RunAgent,
            &format!("sweep_resume_{}", crate::generate_id()),
            "",
        )
        .await;
        let row_id = insert_message(
            NewMessage::new(conv.id.clone(), SYSTEM, "work")
                .request(false)
                .workspace("ws_sweep")
                .account(conv.account.clone()),
        )
        .await;
        drain(&conv.id).await.expect("drain");
        let conn = &crate::session::store().conn;
        // Leave the message row without its conversation so the sweep's queued-wake has no loop
        // to start: the row alone pins the requeue SQL.
        conn.execute(
            "DELETE FROM conversations WHERE id = ?1",
            params![conv.id.as_str()],
        )
        .await
        .expect("drop conversation");

        sweep().await.expect("sweep");

        let row = get(conn, row_id).await.unwrap().unwrap();
        assert_eq!(row.status, Status::Queued);
        assert!(row.resumed, "a dead row lifted by the sweep is resumed");
        assert_eq!(row.retry_count, 1, "the sweep counts the death");
        conn.execute("DELETE FROM messages WHERE id = ?1", params![row_id])
            .await
            .expect("delete the row");
    }

    #[tokio::test]
    async fn complete_turn_settles_a_running_row_with_its_answer() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conv = create_conversation(
            Kind::Assistant,
            &format!("complete_account_{}", crate::generate_id()),
            "",
        )
        .await;
        let row_id = insert_message(
            NewMessage::new(conv.id.clone(), SYSTEM, "question")
                .request(false)
                .workspace("ws")
                .account(conv.account.clone()),
        )
        .await;
        drain(&conv.id).await.expect("drain");
        let deliveries = complete_turn(&conv.id, TurnResult::answered("the answer"))
            .await
            .expect("complete turn");
        assert!(deliveries.is_empty(), "a system-sender row has no delivery");
        let conn = &crate::session::store().conn;
        let row = get(conn, row_id)
            .await
            .expect("read row")
            .expect("row exists");
        assert_eq!(row.status, Status::Done);
        assert_eq!(row.answer.as_deref(), Some("the answer"));
        assert!(row.finished_at.is_some());

        remove_conversation(&conv.id).await;
    }

    fn chat_broadcast_receiver() -> tokio::sync::broadcast::Receiver<crate::ChatEvent> {
        crate::CHAT_BROADCAST
            .get_or_init(|| tokio::sync::broadcast::channel(256).0)
            .subscribe()
    }

    async fn next_message_status(
        events: &mut tokio::sync::broadcast::Receiver<crate::ChatEvent>,
        message_id: i64,
    ) -> String {
        loop {
            match tokio::time::timeout(std::time::Duration::from_secs(1), events.recv())
                .await
                .expect("a chat event arrives")
            {
                Ok(crate::ChatEvent::MessageStatus {
                    message_id: id,
                    status,
                    ..
                }) if id == message_id => return status,
                Ok(_) => {}
                Err(error) => panic!("chat broadcast failed: {error}"),
            }
        }
    }

    #[tokio::test]
    async fn complete_turn_broadcasts_the_status_of_a_user_request_row() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let admin = crate::users::ADMIN_USER_NAME;
        let conv = create_conversation(
            Kind::Assistant,
            &format!("status_account_{}", crate::generate_id()),
            "",
        )
        .await;
        let request = |text: &str| {
            NewMessage::new(conv.id.clone(), user_sender(admin), text.to_string())
                .request(true)
                .workspace(crate::users::personal_workspace_name(admin))
                .account(admin)
                .channel("gui")
        };
        let mut events = chat_broadcast_receiver();
        let done_id = insert_message(request("hello")).await;
        drain(&conv.id).await.expect("drain");
        complete_turn(&conv.id, TurnResult::answered("hi there"))
            .await
            .expect("complete turn");
        assert_eq!(
            next_message_status(&mut events, done_id).await,
            Status::Done.as_str()
        );

        let failed_id = insert_message(request("fail me")).await;
        drain(&conv.id).await.expect("drain");
        complete_turn(&conv.id, TurnResult::failed("boom"))
            .await
            .expect("complete failed turn");
        assert_eq!(
            next_message_status(&mut events, failed_id).await,
            Status::Failed.as_str()
        );

        remove_conversation(&conv.id).await;
    }

    #[tokio::test]
    async fn complete_turn_writes_a_row_to_the_user_for_a_user_request() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let admin = crate::users::ADMIN_USER_NAME;
        let conn = &crate::session::store().conn;
        let assistant = crate::db::write_tx(conn, |tx| {
            Box::pin(async move { assistant_conversation_tx(tx, admin).await })
        })
        .await
        .expect("assistant conversation");
        let request_id = insert_message(
            NewMessage::new(assistant.id.clone(), user_sender(admin), "hello")
                .request(true)
                .workspace(crate::users::personal_workspace_name(admin))
                .account(admin)
                .channel("telegram"),
        )
        .await;
        drain(&assistant.id).await.expect("drain");
        let deliveries = complete_turn(&assistant.id, TurnResult::answered("hi there"))
            .await
            .expect("complete turn");
        assert_eq!(deliveries.len(), 1);
        let delivery = &deliveries[0];
        assert_eq!(delivery.channel, "telegram");
        assert_eq!(delivery.role.as_deref(), Some("assistant"));
        let row_id = delivery.row_id.expect("a row to the user was written");
        let row = get(conn, row_id).await.unwrap().expect("row to user");
        assert_eq!(row.addressee, user_sender(admin));
        assert_eq!(row.sender, assistant.id);
        assert_eq!(row.text, "hi there");
        assert_eq!(row.status, Status::Done);
        assert!(!row.is_request);
        assert_eq!(row.parent, Some(request_id));
        assert_eq!(row.channel, "telegram");
        assert_eq!(row.workspace, crate::users::personal_workspace_name(admin));
        assert!(row.finished_at.is_some());

        // A silent channel still gets its answer row; only the broadcast/delivery skips it. A
        // reminder with no channel settled beside it does not turn the reply visible.
        let silent_id = insert_message(
            NewMessage::new(assistant.id.clone(), user_sender(admin), "silent")
                .request(true)
                .workspace(crate::users::personal_workspace_name(admin))
                .account(admin)
                .channel(crate::chat::CHANNEL_AGENTS_API),
        )
        .await;
        insert_message(
            NewMessage::new(assistant.id.clone(), user_sender(admin), "reminder")
                .request(true)
                .workspace(crate::users::personal_workspace_name(admin))
                .account(admin),
        )
        .await;
        drain(&assistant.id).await.expect("drain");
        let deliveries = complete_turn(&assistant.id, TurnResult::answered("silent answer"))
            .await
            .expect("complete turn");
        assert_eq!(deliveries.len(), 1);
        assert_eq!(deliveries[0].channel, crate::chat::CHANNEL_AGENTS_API);
        let silent_row = get(conn, deliveries[0].row_id.expect("silent row"))
            .await
            .unwrap()
            .expect("row");
        assert_eq!(silent_row.parent, Some(silent_id));
        assert_eq!(silent_row.channel, crate::chat::CHANNEL_AGENTS_API);

        remove_conversation(&assistant.id).await;
    }

    #[tokio::test]
    async fn complete_turn_carries_turn_and_drained_row_workspaces_for_media_roots() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let admin = crate::users::ADMIN_USER_NAME;
        let conn = &crate::session::store().conn;
        let assistant = crate::db::write_tx(conn, |tx| {
            Box::pin(async move { assistant_conversation_tx(tx, admin).await })
        })
        .await
        .expect("assistant conversation");
        let personal = crate::users::personal_workspace_name(admin);
        insert_message(
            NewMessage::new(assistant.id.clone(), user_sender(admin), "first")
                .request(true)
                .workspace(personal.clone())
                .account(admin)
                .channel("telegram"),
        )
        .await;
        insert_message(
            NewMessage::new(assistant.id.clone(), user_sender(admin), "relayed")
                .request(true)
                .workspace("relay_ws")
                .account(admin)
                .channel("telegram"),
        )
        .await;
        drain(&assistant.id).await.expect("drain");
        let deliveries = complete_turn(&assistant.id, TurnResult::answered("the answer"))
            .await
            .expect("complete turn");
        assert_eq!(deliveries.len(), 1, "one destination, one delivery");
        assert_eq!(
            deliveries[0].text, "the answer",
            "the answer is not repeated"
        );
        assert_eq!(
            deliveries[0].workspaces,
            vec![personal, "relay_ws".to_string()],
            "the turn's folder comes first, then every drained row's workspace"
        );
        remove_conversation(&assistant.id).await;
    }

    #[tokio::test]
    async fn complete_turn_delivers_one_answer_for_a_user_message_and_an_automation_reminder() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let admin = crate::users::ADMIN_USER_NAME;
        let conn = &crate::session::store().conn;
        let assistant = crate::db::write_tx(conn, |tx| {
            Box::pin(async move { assistant_conversation_tx(tx, admin).await })
        })
        .await
        .expect("assistant conversation");
        let personal = crate::users::personal_workspace_name(admin);
        let user_row = insert_message(
            NewMessage::new(assistant.id.clone(), user_sender(admin), "hello")
                .request(true)
                .workspace(personal.clone())
                .account(admin)
                .channel("telegram"),
        )
        .await;
        // An automation reminder has the same sender and destination, with no channel.
        let reminder = insert_message(
            NewMessage::new(assistant.id.clone(), user_sender(admin), "reminder")
                .request(true)
                .workspace(personal.clone())
                .account(admin),
        )
        .await;
        drain(&assistant.id).await.expect("drain");
        let deliveries = complete_turn(&assistant.id, TurnResult::answered("the answer"))
            .await
            .expect("complete turn");
        assert_eq!(deliveries.len(), 1, "one turn, one answer, one delivery");
        let delivery = &deliveries[0];
        assert_eq!(
            delivery.text, "the answer",
            "the answer is never concatenated"
        );
        assert_eq!(delivery.channel, "telegram");
        assert_eq!(
            delivery.parent,
            Some(user_row),
            "anchored on the user's row"
        );
        let outbound = get(conn, delivery.row_id.expect("row to user"))
            .await
            .unwrap()
            .expect("outbound row");
        assert_eq!(outbound.text, "the answer");
        assert_eq!(outbound.parent, Some(user_row));
        for id in [user_row, reminder] {
            let request = get(conn, id).await.unwrap().expect("request row");
            assert_eq!(request.status, Status::Done);
            assert_eq!(
                request.answer.as_deref(),
                Some("the answer"),
                "each settled request row keeps its own answer"
            );
        }
        remove_conversation(&assistant.id).await;
    }

    #[tokio::test]
    async fn complete_turn_anchors_the_reply_on_the_oldest_user_facing_row() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let admin = crate::users::ADMIN_USER_NAME;
        let conn = &crate::session::store().conn;
        let assistant = crate::db::write_tx(conn, |tx| {
            Box::pin(async move { assistant_conversation_tx(tx, admin).await })
        })
        .await
        .expect("assistant conversation");
        let personal = crate::users::personal_workspace_name(admin);
        // Oldest: an automation reminder with no channel.
        insert_message(
            NewMessage::new(assistant.id.clone(), user_sender(admin), "reminder")
                .request(true)
                .workspace(personal.clone())
                .account(admin),
        )
        .await;
        // Next: a silent (agents_api) request, which must not suppress the Telegram reply.
        insert_message(
            NewMessage::new(assistant.id.clone(), user_sender(admin), "silent")
                .request(true)
                .workspace(personal.clone())
                .account(admin)
                .channel(crate::chat::CHANNEL_AGENTS_API),
        )
        .await;
        let telegram_row = insert_message(
            NewMessage::new(assistant.id.clone(), user_sender(admin), "hello")
                .request(true)
                .workspace(personal.clone())
                .account(admin)
                .channel("telegram"),
        )
        .await;
        insert_message(
            NewMessage::new(assistant.id.clone(), user_sender(admin), "also")
                .request(true)
                .workspace(personal.clone())
                .account(admin)
                .channel(crate::chat::CHANNEL_CHAT_API),
        )
        .await;
        drain(&assistant.id).await.expect("drain");
        let deliveries = complete_turn(&assistant.id, TurnResult::answered("the answer"))
            .await
            .expect("complete turn");
        assert_eq!(deliveries.len(), 1, "one destination, one delivery");
        assert_eq!(
            deliveries[0].channel, "telegram",
            "the oldest human row's channel anchors the reply"
        );
        assert_eq!(deliveries[0].parent, Some(telegram_row));
        remove_conversation(&assistant.id).await;
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn complete_turn_keeps_a_schema_answer_out_of_the_chat() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = std::sync::Arc::new(crate::util::test::FakeProvider::new().ok(r#"{"a":"one"}"#));
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let admin = crate::users::ADMIN_USER_NAME;
        let conn = &crate::session::store().conn;
        let assistant = crate::db::write_tx(conn, |tx| {
            Box::pin(async move { assistant_conversation_tx(tx, admin).await })
        })
        .await
        .expect("assistant conversation");
        let personal = crate::users::personal_workspace_name(admin);
        let user_row = insert_message(
            NewMessage::new(assistant.id.clone(), user_sender(admin), "hello")
                .request(true)
                .workspace(personal.clone())
                .account(admin)
                .channel("telegram"),
        )
        .await;
        let schema_row = insert_message(
            NewMessage::new(assistant.id.clone(), user_sender(admin), "extract")
                .request(true)
                .workspace(personal.clone())
                .account(admin)
                .channel("telegram")
                .work(Some(serde_json::json!({
                    "schema": {
                        "type": "object",
                        "properties": { "a": { "type": "string" } },
                        "required": ["a"],
                        "additionalProperties": false,
                    }
                }))),
        )
        .await;
        drain(&assistant.id).await.expect("drain");
        let deliveries = complete_turn(&assistant.id, TurnResult::answered("the raw answer"))
            .await
            .expect("complete turn");
        assert_eq!(
            deliveries.len(),
            1,
            "only the turn's chat answer is delivered"
        );
        assert_eq!(deliveries[0].text, "the raw answer");
        assert_eq!(deliveries[0].parent, Some(user_row));
        assert!(
            !deliveries[0].text.contains(r#"{"a":"one"}"#),
            "the schema answer never goes into the chat"
        );
        let schema_request = get(conn, schema_row).await.unwrap().expect("schema row");
        assert_eq!(schema_request.status, Status::Done);
        assert_eq!(
            schema_request.answer.as_deref(),
            Some(r#"{"a":"one"}"#),
            "the schema row keeps its own answer for agents result"
        );
        remove_conversation(&assistant.id).await;
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn complete_turn_returns_a_schema_answer_to_the_asking_conversation_on_its_own() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = std::sync::Arc::new(crate::util::test::FakeProvider::new().ok(r#"{"a":"one"}"#));
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let asker = create_conversation(
            Kind::Branch,
            &format!("schema_asker_{}", crate::generate_id()),
            &format!("schema-asker-{}", crate::generate_id()),
        )
        .await;
        let agent = create_conversation(
            Kind::Branch,
            &format!("schema_agent_{}", crate::generate_id()),
            &format!("schema-agent-{}", crate::generate_id()),
        )
        .await;
        let plain_row = insert_message(
            NewMessage::new(agent.id.clone(), asker.id.clone(), "work")
                .request(true)
                .workspace("ws")
                .account(agent.account.clone())
                .channel("telegram"),
        )
        .await;
        let schema_row = insert_message(
            NewMessage::new(agent.id.clone(), asker.id.clone(), "extract")
                .request(true)
                .workspace("ws")
                .account(agent.account.clone())
                .channel("telegram")
                .work(Some(serde_json::json!({
                    "schema": {
                        "type": "object",
                        "properties": { "a": { "type": "string" } },
                        "required": ["a"],
                        "additionalProperties": false,
                    }
                }))),
        )
        .await;
        drain(&agent.id).await.expect("drain");
        let deliveries = complete_turn(&agent.id, TurnResult::answered("the raw answer"))
            .await
            .expect("complete turn");
        assert_eq!(
            deliveries.len(),
            2,
            "the turn answer and the schema answer are separate deliveries"
        );
        assert_eq!(deliveries[0].text, "the raw answer");
        assert_eq!(deliveries[0].parent, Some(plain_row));
        assert_eq!(deliveries[1].text, r#"{"a":"one"}"#);
        assert_eq!(deliveries[1].parent, Some(schema_row));
        let conn = &crate::session::store().conn;
        let notes = rows_for(conn, &asker.id).await.expect("asker rows");
        assert_eq!(notes.len(), 2);
        assert_eq!(notes[0].text, "the raw answer");
        assert_eq!(notes[1].text, r#"{"a":"one"}"#);
        remove_conversation(&agent.id).await;
        remove_conversation(&asker.id).await;
    }

    #[tokio::test]
    async fn complete_turn_keeps_failure_notices_out_of_the_turn_answer() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let admin = crate::users::ADMIN_USER_NAME;
        let conn = &crate::session::store().conn;
        let assistant = crate::db::write_tx(conn, |tx| {
            Box::pin(async move { assistant_conversation_tx(tx, admin).await })
        })
        .await
        .expect("assistant conversation");
        let personal = crate::users::personal_workspace_name(admin);
        let user_row = insert_message(
            NewMessage::new(assistant.id.clone(), user_sender(admin), "hello")
                .request(true)
                .workspace(personal.clone())
                .account(admin)
                .channel("telegram"),
        )
        .await;
        // An invalid schema fails the transform without a model call: both rows fail with the same
        // reason for the same destination. The older row is silent; the notice must use the
        // user-facing row's channel.
        let bad_schema = serde_json::json!({
            "schema": { "type": "object", "required": ["missing"] }
        });
        let mut failed_ids = Vec::new();
        for channel in [crate::chat::CHANNEL_AGENTS_API, "telegram"] {
            failed_ids.push(
                insert_message(
                    NewMessage::new(assistant.id.clone(), user_sender(admin), "extract")
                        .request(true)
                        .workspace(personal.clone())
                        .account(admin)
                        .channel(channel)
                        .work(Some(bad_schema.clone())),
                )
                .await,
            );
        }
        drain(&assistant.id).await.expect("drain");
        let deliveries = complete_turn(&assistant.id, TurnResult::answered("the raw answer"))
            .await
            .expect("complete turn");
        assert_eq!(
            deliveries.len(),
            2,
            "the answer and one failure notice are separate deliveries"
        );
        let answer = &deliveries[0];
        assert_eq!(answer.text, "the raw answer");
        assert_eq!(answer.parent, Some(user_row));
        let notice = &deliveries[1];
        let first_failure = get(conn, failed_ids[0]).await.unwrap().expect("failed row");
        let second_failure = get(conn, failed_ids[1]).await.unwrap().expect("failed row");
        assert_eq!(first_failure.status, Status::Failed);
        assert_eq!(second_failure.status, Status::Failed);
        assert_eq!(first_failure.reason, second_failure.reason);
        assert_eq!(
            notice.text,
            first_failure.reason.clone().unwrap_or_default()
        );
        assert_eq!(notice.channel, "telegram");
        assert_eq!(notice.parent, Some(failed_ids[1]));
        assert!(
            !notice.text.contains(&answer.text),
            "a failure notice is never glued to the turn's answer"
        );
        assert!(
            !notice.text.contains("\n\n"),
            "identical failure notices for one destination are not doubled"
        );
        remove_conversation(&assistant.id).await;
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn complete_turn_sends_no_chat_reply_for_a_schema_only_turn() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = std::sync::Arc::new(crate::util::test::FakeProvider::new().ok(r#"{"a":"one"}"#));
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let admin = crate::users::ADMIN_USER_NAME;
        let conn = &crate::session::store().conn;
        let assistant = crate::db::write_tx(conn, |tx| {
            Box::pin(async move { assistant_conversation_tx(tx, admin).await })
        })
        .await
        .expect("assistant conversation");
        let personal = crate::users::personal_workspace_name(admin);
        let schema_row = insert_message(
            NewMessage::new(assistant.id.clone(), user_sender(admin), "extract")
                .request(true)
                .workspace(personal.clone())
                .account(admin)
                .channel("telegram")
                .work(Some(serde_json::json!({
                    "schema": {
                        "type": "object",
                        "properties": { "a": { "type": "string" } },
                        "required": ["a"],
                        "additionalProperties": false,
                    }
                }))),
        )
        .await;
        drain(&assistant.id).await.expect("drain");
        let deliveries = complete_turn(&assistant.id, TurnResult::answered("the raw answer"))
            .await
            .expect("complete turn");
        assert!(
            deliveries.is_empty(),
            "a destination with no user-facing request rows gets no chat reply"
        );
        let request = get(conn, schema_row).await.unwrap().expect("schema row");
        assert_eq!(request.answer.as_deref(), Some(r#"{"a":"one"}"#));
        remove_conversation(&assistant.id).await;
    }

    #[tokio::test]
    async fn complete_turn_answers_a_note_turn_to_the_owner() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let admin = crate::users::ADMIN_USER_NAME;
        let conn = &crate::session::store().conn;
        let assistant = crate::db::write_tx(conn, |tx| {
            Box::pin(async move { assistant_conversation_tx(tx, admin).await })
        })
        .await
        .expect("assistant conversation");
        let note_row = insert_message(
            NewMessage::new(assistant.id.clone(), SYSTEM, "a note")
                .request(false)
                .workspace(crate::users::personal_workspace_name(admin))
                .account(admin),
        )
        .await;
        drain(&assistant.id).await.expect("drain");
        let deliveries = complete_turn(&assistant.id, TurnResult::answered("the note answer"))
            .await
            .expect("complete turn");
        assert_eq!(deliveries.len(), 1);
        assert_eq!(
            deliveries[0].destination,
            Destination::UserChat {
                user: admin.to_string()
            }
        );
        assert_eq!(deliveries[0].text, "the note answer");
        assert_eq!(deliveries[0].parent, Some(note_row));
        remove_conversation(&assistant.id).await;
    }

    #[tokio::test]
    async fn stopping_a_delivery_note_neither_cascades_to_its_source_nor_signals_the_recipient() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conn = &crate::session::store().conn;
        let account = format!("note_stop_{}", crate::generate_id());
        let manager = create_conversation(Kind::Manager, &account, "").await;
        let run = create_conversation(Kind::Run, &account, "").await;
        let run_row = insert_message(
            NewMessage::new(run.id.clone(), manager.id.clone(), "research")
                .request(true)
                .workspace("ws")
                .account(&account),
        )
        .await;
        let note = insert_message(
            NewMessage::new(manager.id.clone(), run.id.clone(), "the answer")
                .parent(Some(run_row))
                .request(false)
                .workspace("ws")
                .account(&account),
        )
        .await;
        let stopped = crate::db::write_tx(conn, move |tx| {
            Box::pin(async move { stop_row_tx(tx, note, Some("stopped")).await })
        })
        .await
        .expect("stop the note")
        .expect("the note was unfinished");
        assert!(
            stopped.is_empty(),
            "stopping a note signals no conversation"
        );
        let row = get(conn, run_row).await.expect("read").expect("row");
        assert_eq!(row.status, Status::Queued, "the source row is untouched");
        let row = get(conn, note).await.expect("read").expect("row");
        assert_eq!(row.status, Status::Stopped);
        remove_conversation(&manager.id).await;
        remove_conversation(&run.id).await;
    }

    #[tokio::test]
    async fn complete_turn_delivers_a_managers_answer_to_the_admin_conversation() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let admin = crate::users::ADMIN_USER_NAME;
        let conn = &crate::session::store().conn;
        let manager = create_conversation(
            Kind::Manager,
            admin,
            &format!("manager_ws_{}", crate::generate_id()),
        )
        .await;
        let request_row = insert_message(
            NewMessage::new(manager.id.clone(), SYSTEM, "notice")
                .request(true)
                .workspace("ws")
                .account(admin),
        )
        .await;
        drain(&manager.id).await.expect("drain");
        let deliveries = complete_turn(&manager.id, TurnResult::answered("the manager answer"))
            .await
            .expect("complete turn");
        assert_eq!(deliveries.len(), 1);
        let admin_conv =
            conversations::find_named(conn, &NewConversation::new(Kind::Assistant).account(admin))
                .await
                .expect("find admin conversation")
                .expect("admin conversation exists");
        assert_eq!(
            deliveries[0].destination,
            Destination::Conversation(admin_conv.id.clone())
        );
        let notes = rows_for(conn, &admin_conv.id).await.expect("admin rows");
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].text, "the manager answer");
        assert_eq!(notes[0].parent, Some(request_row));
        remove_conversation(&manager.id).await;
        remove_conversation(&admin_conv.id).await;
    }

    #[tokio::test]
    async fn complete_turn_guest_assistant_delivery_carries_the_guest_workspace() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let guest = format!("guest_media_{}", crate::generate_id());
        crate::users::store()
            .add_user(&guest)
            .await
            .expect("add guest");
        let conv = create_conversation(Kind::Assistant, &guest, "").await;
        let personal = crate::users::personal_workspace_name(&guest);
        insert_message(
            NewMessage::new(conv.id.clone(), user_sender(&guest), "hello")
                .request(true)
                .workspace(personal.clone())
                .account(&guest)
                .channel("telegram"),
        )
        .await;
        drain(&conv.id).await.expect("drain");
        let deliveries = complete_turn(&conv.id, TurnResult::answered("the answer"))
            .await
            .expect("complete turn");
        assert_eq!(deliveries.len(), 1);
        assert_eq!(deliveries[0].workspaces, vec![personal]);
        remove_conversation(&conv.id).await;
    }

    #[tokio::test]
    async fn a_row_to_the_user_is_terminal_touches_activity_and_checks_the_account() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let admin = crate::users::ADMIN_USER_NAME;
        let conn = &crate::session::store().conn;
        let assistant = crate::db::write_tx(conn, |tx| {
            Box::pin(async move { assistant_conversation_tx(tx, admin).await })
        })
        .await
        .expect("assistant conversation");
        conn.execute(
            "UPDATE conversations SET activity_at = '2020-01-01T00:00:00Z' WHERE id = ?1",
            params![assistant.id.as_str()],
        )
        .await
        .unwrap();
        let row_id = insert_message(
            NewMessage::new(user_sender(admin), SYSTEM, "a notice")
                .request(false)
                .workspace(crate::users::personal_workspace_name(admin))
                .account(admin)
                .channel("chat_api")
                .terminal(),
        )
        .await;
        let row = get(conn, row_id).await.unwrap().expect("row");
        assert_eq!(row.status, Status::Done);
        assert!(row.finished_at.is_some());
        assert!(!row.is_request);
        assert_eq!(row.addressee, user_sender(admin));
        let activity: String = conn
            .query(
                "SELECT activity_at FROM conversations WHERE id = ?1",
                params![assistant.id.as_str()],
            )
            .await
            .unwrap()[0]
            .get(0)
            .unwrap();
        assert_ne!(activity, "2020-01-01T00:00:00Z", "activity_at is touched");

        let missing = crate::db::write_tx(conn, |tx| {
            Box::pin(async move {
                insert_tx(tx, &NewMessage::new("user:nobody", SYSTEM, "x").terminal()).await
            })
        })
        .await;
        assert!(missing.is_err(), "an unknown user addressee is refused");

        // Only the admin sees a row to the user; another conversation does not.
        let admin_viewer = assistant.clone();
        let other = create_conversation(Kind::Branch, "bob", "other").await;
        assert!(visible_to(conn, &admin_viewer, &row).await.unwrap());
        assert!(!visible_to(conn, &other, &row).await.unwrap());

        remove_conversation(&assistant.id).await;
        remove_conversation(&other.id).await;
    }

    #[tokio::test]
    async fn complete_turn_frees_a_research_cleanup_folder() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conv = create_conversation(
            Kind::Cleanup,
            &format!("cleanup_account_{}", crate::generate_id()),
            "",
        )
        .await;
        let folder = crate::run_folders::run_root_path(&format!("test-{}", crate::generate_id()));
        tokio::fs::create_dir_all(&folder)
            .await
            .expect("create run folder");
        tokio::fs::write(folder.join("scratch.txt"), "scratch")
            .await
            .expect("write scratch file");
        let work = serde_json::json!({
            "trigger": "research",
            "exec_dir": folder.display().to_string(),
        });
        let row_id = insert_message(
            NewMessage::new(conv.id.clone(), SYSTEM, "clean up")
                .request(false)
                .workspace("ws")
                .account(conv.account.clone())
                .work(Some(work)),
        )
        .await;
        drain(&conv.id).await.expect("drain");
        complete_turn(&conv.id, TurnResult::answered("cleaned"))
            .await
            .expect("complete turn");
        let conn = &crate::session::store().conn;
        let row = get(conn, row_id)
            .await
            .expect("read row")
            .expect("row exists");
        assert_eq!(row.status, Status::Done);
        assert!(!folder.exists(), "the settled cleanup frees its run folder");

        remove_conversation(&conv.id).await;
    }

    #[tokio::test]
    async fn visible_to_shows_own_rows_and_hides_system_rows() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conn = &crate::session::store().conn;
        let viewer = create_conversation(
            Kind::Assistant,
            &format!("viewer_account_{}", crate::generate_id()),
            "",
        )
        .await;
        let other = create_conversation(
            Kind::Assistant,
            &format!("other_account_{}", crate::generate_id()),
            "",
        )
        .await;
        let own_user_row = message_row(&viewer.id, "user:alice", "hi");
        assert!(
            visible_to(conn, &viewer, &own_user_row)
                .await
                .expect("visible")
        );
        let own_conv_row = message_row(&other.id, &viewer.id, "work");
        assert!(
            visible_to(conn, &viewer, &own_conv_row)
                .await
                .expect("visible")
        );
        let system_row = message_row(&viewer.id, SYSTEM, "note");
        assert!(
            !visible_to(conn, &viewer, &system_row)
                .await
                .expect("visible")
        );
        let foreign_row = message_row(&other.id, "user:alice", "theirs");
        assert!(
            !visible_to(conn, &viewer, &foreign_row)
                .await
                .expect("visible")
        );
        remove_conversation(&viewer.id).await;
        remove_conversation(&other.id).await;
    }

    #[tokio::test]
    async fn visible_to_hides_dead_conversation_rows_from_non_admins() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conn = &crate::session::store().conn;
        let viewer = create_conversation(
            Kind::Assistant,
            &format!("dead_viewer_account_{}", crate::generate_id()),
            "",
        )
        .await;
        let admin = conversations::ensure_named(
            &NewConversation::new(Kind::Assistant).account(crate::users::ADMIN_USER_NAME),
        )
        .await
        .expect("admin assistant");
        let dead = create_conversation(
            Kind::Assistant,
            &format!("dead_account_{}", crate::generate_id()),
            "",
        )
        .await;
        let dead_row = message_row(&dead.id, "user:alice", "gone");
        remove_conversation(&dead.id).await;
        assert!(!visible_to(conn, &viewer, &dead_row).await.expect("visible"));
        assert!(visible_to(conn, &admin, &dead_row).await.expect("visible"));
        remove_conversation(&viewer.id).await;
    }

    #[tokio::test]
    async fn insert_tx_returns_none_for_a_repeated_inbound_id() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conv = create_conversation(
            Kind::Assistant,
            &format!("inbound_account_{}", crate::generate_id()),
            "",
        )
        .await;
        let conn = &crate::session::store().conn;
        let msg = NewMessage::new(conv.id.clone(), "user:alice", "hello")
            .inbound_id(Some("inbound:x".to_string()))
            .workspace("ws")
            .account(conv.account.clone());
        let first = crate::db::write_tx(conn, |tx| {
            let msg = msg.clone();
            Box::pin(async move { insert_tx(tx, &msg).await })
        })
        .await
        .expect("insert first inbound");
        assert!(first.is_some());
        let repeated = crate::db::write_tx(conn, |tx| {
            let msg = msg.clone();
            Box::pin(async move { insert_tx(tx, &msg).await })
        })
        .await
        .expect("insert repeated inbound");
        assert_eq!(repeated, None, "a repeated inbound id is silently accepted");
        let rows = conn
            .query(
                "SELECT COUNT(*) FROM messages WHERE addressee = ?1",
                params![conv.id.as_str()],
            )
            .await
            .expect("count rows");
        let count = rows
            .first()
            .and_then(|row| row.get::<i64>(0).ok())
            .unwrap_or(0);
        assert_eq!(count, 1);
        remove_conversation(&conv.id).await;
    }

    #[tokio::test]
    async fn sender_destination_tx_routes_a_peer_sender_to_the_owner_user_chat() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conn = &crate::session::store().conn;
        let admin = conversations::ensure_named(
            &NewConversation::new(Kind::Assistant).account(crate::users::ADMIN_USER_NAME),
        )
        .await
        .expect("admin assistant");
        let fingerprint = "ab".repeat(32);
        let base = message_row(&admin.id, &peer_sender(&fingerprint), "hello from a peer");
        let empty_account = base.clone();
        let dest = crate::db::write_tx(conn, move |tx| {
            let row = empty_account.clone();
            Box::pin(async move { sender_destination_tx(tx, &row).await })
        })
        .await
        .expect("peer destination");
        assert!(matches!(
            dest,
            Some(Destination::UserChat { ref user }) if user == crate::users::ADMIN_USER_NAME
        ));
        // A peer row always reports to the owner, whatever account the row carries.
        let mut named = base;
        named.account = "owner_account".to_string();
        let dest = crate::db::write_tx(conn, move |tx| {
            let row = named.clone();
            Box::pin(async move { sender_destination_tx(tx, &row).await })
        })
        .await
        .expect("peer destination");
        assert!(matches!(
            dest,
            Some(Destination::UserChat { ref user }) if user == crate::users::ADMIN_USER_NAME
        ));
    }

    #[tokio::test]
    async fn a_peer_row_stays_invisible_to_a_guest_assistant() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conn = &crate::session::store().conn;
        let admin = conversations::ensure_named(
            &NewConversation::new(Kind::Assistant).account(crate::users::ADMIN_USER_NAME),
        )
        .await
        .expect("admin assistant");
        let viewer = create_conversation(
            Kind::Assistant,
            &format!("peer_viewer_{}", crate::generate_id()),
            "",
        )
        .await;
        let row = message_row(&admin.id, &peer_sender(&"ef".repeat(32)), "from a peer");
        assert!(!visible_to(conn, &viewer, &row).await.expect("visible"));
        assert!(visible_to(conn, &admin, &row).await.expect("visible"));
        remove_conversation(&viewer.id).await;
    }

    #[tokio::test]
    async fn settle_cleanups_frees_the_folder_of_a_stopped_cleanup_row() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conv = create_conversation(
            Kind::Cleanup,
            &format!("stopped_cleanup_{}", crate::generate_id()),
            "",
        )
        .await;
        let folder = crate::run_folders::run_root_path(&format!("test-{}", crate::generate_id()));
        tokio::fs::create_dir_all(&folder)
            .await
            .expect("create run folder");
        let work = serde_json::json!({
            "trigger": "research",
            "exec_dir": folder.display().to_string(),
        });
        let row_id = insert_message(
            NewMessage::new(conv.id.clone(), SYSTEM, "clean up")
                .request(false)
                .workspace("ws")
                .account(conv.account.clone())
                .work(Some(work)),
        )
        .await;
        let conn = &crate::session::store().conn;
        crate::db::write_tx(conn, move |tx| {
            Box::pin(async move { stop_row_tx(tx, row_id, Some("stopped")).await.map(|_| ()) })
        })
        .await
        .expect("stop the cleanup row");
        assert!(folder.exists(), "stopping itself touches no files");
        settle_cleanups().await;
        assert!(!folder.exists(), "a stopped cleanup frees its run folder");
        remove_conversation(&conv.id).await;
    }

    #[tokio::test]
    async fn age_cleanup_keeps_a_parent_while_it_has_a_child() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conv = create_conversation(
            Kind::Branch,
            &format!("age_account_{}", crate::generate_id()),
            "",
        )
        .await;
        let parent = insert_message(
            NewMessage::new(conv.id.clone(), SYSTEM, "parent")
                .request(false)
                .workspace("ws")
                .account(conv.account.clone()),
        )
        .await;
        let child = insert_message(
            NewMessage::new(conv.id.clone(), SYSTEM, "child")
                .request(false)
                .workspace("ws")
                .account(conv.account.clone())
                .parent(Some(parent)),
        )
        .await;
        let old = (chrono::Utc::now() - chrono::Duration::days(40)).to_rfc3339();
        let conn = &crate::session::store().conn;
        conn.execute(
            "UPDATE messages SET status = 'done', finished_at = ?1 WHERE id = ?2",
            params![old.as_str(), parent],
        )
        .await
        .expect("age the parent");
        age_cleanup().await.expect("age cleanup");
        assert!(
            get(conn, parent).await.expect("read parent").is_some(),
            "a parent with a live child is kept"
        );
        conn.execute(
            "UPDATE messages SET status = 'done', finished_at = ?1 WHERE id = ?2",
            params![old.as_str(), child],
        )
        .await
        .expect("age the child");
        age_cleanup().await.expect("age cleanup");
        assert!(
            get(conn, child).await.expect("read child").is_none(),
            "the finished child ages out first"
        );
        age_cleanup().await.expect("age cleanup");
        assert!(
            get(conn, parent).await.expect("read parent").is_none(),
            "the parent ages out once its child is gone"
        );
        remove_conversation(&conv.id).await;
    }

    #[tokio::test]
    async fn requeue_failed_row_counts_attempts_and_stops_at_two() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conv = create_conversation(
            Kind::RunAgent,
            &format!("requeue_failed_{}", crate::generate_id()),
            "",
        )
        .await;
        let row_id = insert_message(
            NewMessage::new(conv.id.clone(), SYSTEM, "work")
                .request(true)
                .workspace("ws")
                .account(conv.account.clone()),
        )
        .await;
        let conn = &crate::session::store().conn;
        conn.execute(
            "UPDATE messages SET status = 'failed', reason = 'parse_failed', answer = 'stale', \
             finished_at = ?2, work = ?3, failure_class = 'transport', failure_attempts = 3, \
             failure_error = 'stale error' WHERE id = ?1",
            params![
                row_id,
                db::now().as_str(),
                serde_json::json!({
                    "schema": { "type": "object" },
                    "transient": true,
                    "schema_failed": true
                })
                .to_string()
            ],
        )
        .await
        .expect("fail the row");
        assert!(requeue_failed_row(row_id).await.expect("first requeue"));
        let row = get(conn, row_id).await.unwrap().unwrap();
        assert_eq!(row.status, Status::Queued);
        assert_eq!(row.retry_count, 1);
        assert!(row.resumed, "a requeued failed row is a resumed row");
        assert!(
            row.finished_at.is_none(),
            "an unfinished row has no finish time"
        );
        assert!(row.answer.is_none(), "stale results are cleared");
        assert!(row.reason.is_none(), "stale reasons are cleared");
        assert!(
            row.failure_class.is_none()
                && row.failure_attempts.is_none()
                && row.failure_error.is_none(),
            "stale failure details are cleared"
        );
        assert!(!row_transient(&row), "the transient mark is cleared");
        assert!(
            !row_schema_failed(&row),
            "the schema-failed mark is cleared"
        );
        assert!(row.work.is_some(), "the row's own work is kept");
        conn.execute(
            "UPDATE messages SET status = 'failed' WHERE id = ?1",
            params![row_id],
        )
        .await
        .expect("fail again");
        assert!(requeue_failed_row(row_id).await.expect("second requeue"));
        assert_eq!(
            get(conn, row_id).await.unwrap().unwrap().retry_count,
            2,
            "the counter advances on each requeue"
        );
        conn.execute(
            "UPDATE messages SET status = 'failed' WHERE id = ?1",
            params![row_id],
        )
        .await
        .expect("fail a third time");
        assert!(
            !requeue_failed_row(row_id).await.expect("third requeue"),
            "a row at two attempts is not requeued again"
        );
        assert_eq!(
            get(conn, row_id).await.unwrap().unwrap().status,
            Status::Failed
        );
        remove_conversation(&conv.id).await;
    }

    #[tokio::test]
    async fn fail_row_tx_leaves_a_done_row_alone_and_fail_done_row_tx_fails_it() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conv = create_conversation(
            Kind::Branch,
            &format!("fail_done_{}", crate::generate_id()),
            "",
        )
        .await;
        let row_id = insert_message(
            NewMessage::new(conv.id.clone(), SYSTEM, "work")
                .request(true)
                .workspace("ws")
                .account(conv.account.clone()),
        )
        .await;
        let conn = &crate::session::store().conn;
        conn.execute(
            "UPDATE messages SET status = 'done', answer = 'the answer', finished_at = ?1 \
             WHERE id = ?2",
            params![db::now().as_str(), row_id],
        )
        .await
        .expect("complete the row");
        let failed_unfinished = crate::db::write_tx(conn, move |tx| {
            Box::pin(async move { fail_row_tx(tx, row_id, "loop failure").await })
        })
        .await
        .expect("fail the unfinished row");
        assert!(!failed_unfinished, "a done row is not failed as unfinished");
        let row = get(conn, row_id).await.unwrap().unwrap();
        assert_eq!(row.status, Status::Done, "the concurrent completion wins");
        assert_eq!(row.answer.as_deref(), Some("the answer"));
        let failed_done = crate::db::write_tx(conn, move |tx| {
            Box::pin(async move { fail_done_row_tx(tx, row_id, "parse_failed").await })
        })
        .await
        .expect("fail the done row");
        assert!(failed_done);
        let row = get(conn, row_id).await.unwrap().unwrap();
        assert_eq!(row.status, Status::Failed);
        assert_eq!(row.reason.as_deref(), Some("parse_failed"));
        remove_conversation(&conv.id).await;
    }

    fn classified_error(
        failures: usize,
        class: crate::retry::FailureClass,
        message: &str,
    ) -> anyhow::Error {
        let inner = anyhow::anyhow!("{message}");
        let record = crate::retry::RetryFailureRecord::new_simple(class, &inner, None);
        anyhow::Error::new(crate::retry::RetryExhausted::new(
            vec![record; failures],
            class,
        ))
        .context("the turn failed")
    }

    #[tokio::test]
    async fn complete_turn_records_failure_details_on_a_failed_row() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conv = create_conversation(
            Kind::Branch,
            &format!("failure_details_{}", crate::generate_id()),
            "",
        )
        .await;
        let row_id = insert_message(
            NewMessage::new(conv.id.clone(), SYSTEM, "work")
                .request(true)
                .workspace("ws")
                .account(conv.account.clone()),
        )
        .await;
        let conn = &crate::session::store().conn;
        drain(&conv.id).await.expect("drain");
        let long = "x".repeat(crate::util::FAILURE_DETAIL_CAP + 100);
        let error = classified_error(
            2,
            crate::retry::FailureClass::Unavailable,
            &format!("provider leaked <|image|> {long}"),
        );
        let details = FailureDetails::from_error(&error, "agent failure");
        complete_turn(
            &conv.id,
            TurnResult::failed(format!("{error:#}")).with_details(details),
        )
        .await
        .expect("complete the failed turn");
        let row = get(conn, row_id).await.unwrap().unwrap();
        assert_eq!(row.status, Status::Failed);
        assert_eq!(row.failure_class.as_deref(), Some("provider_unavailable"));
        assert_eq!(row.failure_attempts, Some(2));
        let error_text = row.failure_error.as_deref().expect("failure error text");
        assert!(
            error_text.contains("[model-control-token]"),
            "the model control token is masked: {error_text}"
        );
        assert!(
            !error_text.contains("<|model|>"),
            "no raw control token survives: {error_text}"
        );
        assert!(
            error_text.contains("characters omitted at agent failure truncation"),
            "the error text is capped: {error_text}"
        );
        remove_conversation(&conv.id).await;
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn complete_turn_records_extraction_failure_details_on_the_schema_row() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = std::sync::Arc::new(crate::util::test::FakeProvider::new().err(
            crate::retry::FailureClass::InvalidRequest,
            "provider refused the extraction",
        ));
        let _provider_guard = crate::util::test::install_fake_provider(fake);
        let conv = create_conversation(
            Kind::Branch,
            &format!("extract_failure_{}", crate::generate_id()),
            "",
        )
        .await;
        let row_id = insert_message(
            NewMessage::new(conv.id.clone(), SYSTEM, "extract")
                .request(true)
                .workspace("ws")
                .account(conv.account.clone())
                .work(Some(serde_json::json!({
                    "schema": {
                        "type": "object",
                        "properties": { "a": { "type": "string" } },
                        "required": ["a"],
                        "additionalProperties": false,
                    }
                }))),
        )
        .await;
        drain(&conv.id).await.expect("drain");
        complete_turn(&conv.id, TurnResult::answered("the raw answer"))
            .await
            .expect("complete the turn");
        let conn = &crate::session::store().conn;
        let row = get(conn, row_id).await.unwrap().unwrap();
        assert_eq!(row.status, Status::Failed);
        assert!(
            row.reason
                .as_deref()
                .is_some_and(|reason| reason.starts_with("parse_failed: ")),
            "the consumer-visible reason keeps its shape: {:?}",
            row.reason
        );
        assert_eq!(row.failure_class.as_deref(), Some("invalid_request"));
        assert_eq!(row.failure_attempts, Some(1));
        assert!(
            row.failure_error
                .as_deref()
                .is_some_and(|error| error.contains("provider refused the extraction")),
            "the extraction error is recorded: {:?}",
            row.failure_error
        );
        remove_conversation(&conv.id).await;
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn fail_open_schema_extraction_retries_transient_failures_then_keeps_the_raw_answer() {
        const WARNING: &str = "Schema transform failed on a fail-open row — the raw answer is kept";
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let mut scripted = crate::util::test::FakeProvider::new();
        for _ in 0..9 {
            scripted = scripted.err(crate::retry::FailureClass::Transport, "rate limited");
        }
        let fake = std::sync::Arc::new(scripted);
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let capture = crate::util::test::EventCapture::default();
        let _capture_guard = capture.install();
        let conv = create_conversation(
            Kind::Branch,
            &format!("fail_open_transient_{}", crate::generate_id()),
            "",
        )
        .await;
        let row_id = insert_message(
            NewMessage::new(conv.id.clone(), SYSTEM, "extract")
                .request(true)
                .workspace("ws")
                .account(conv.account.clone())
                .work(Some(serde_json::json!({
                    "schema": {
                        "type": "object",
                        "properties": { "a": { "type": "string" } },
                        "required": ["a"],
                        "additionalProperties": false,
                    },
                    "fail_open": true,
                }))),
        )
        .await;
        let conn = &crate::session::store().conn;
        for attempt in 0..3 {
            drain(&conv.id).await.expect("drain");
            complete_turn(&conv.id, TurnResult::answered("the raw answer"))
                .await
                .expect("complete the turn");
            let row = get(conn, row_id).await.unwrap().unwrap();
            if attempt < 2 {
                assert_eq!(row.status, Status::Failed);
                assert_eq!(row.answer.as_deref(), Some("the raw answer"));
                assert!(
                    row_transient(&row),
                    "the extraction failure is marked transient"
                );
                assert_eq!(row.failure_class.as_deref(), Some("transport"));
                assert_eq!(row.failure_attempts, Some(3));
                assert!(
                    row.failure_error
                        .as_deref()
                        .is_some_and(|error| error.contains("rate limited")),
                    "the extraction error is recorded: {:?}",
                    row.failure_error
                );
                assert!(
                    row.reason
                        .as_deref()
                        .is_some_and(|reason| reason.starts_with("parse_failed: ")),
                    "the consumer-visible reason keeps its shape: {:?}",
                    row.reason
                );
                assert!(requeue_failed_row(row_id).await.expect("requeue"));
                let requeued = get(conn, row_id).await.unwrap().unwrap();
                assert_eq!(requeued.status, Status::Queued);
                assert_eq!(requeued.retry_count, i64::from(attempt + 1));
                assert!(!row_transient(&requeued));
                assert_eq!(requeued.failure_class, None);
                assert_eq!(requeued.failure_attempts, None);
                assert_eq!(requeued.failure_error, None);
            } else {
                assert_eq!(row.status, Status::Done);
                assert_eq!(row.answer.as_deref(), Some("the raw answer"));
                assert_eq!(row.reason, None);
                assert_eq!(row.failure_class.as_deref(), Some("transport"));
                assert_eq!(row.failure_attempts, Some(3));
                assert!(
                    row.failure_error
                        .as_deref()
                        .is_some_and(|error| error.contains("rate limited")),
                    "the extraction error is recorded: {:?}",
                    row.failure_error
                );
                assert!(!row_transient(&row));
            }
        }
        let warnings: Vec<_> = capture
            .events()
            .into_iter()
            .filter(|event| event.level == tracing::Level::WARN && event.message == WARNING)
            .collect();
        assert_eq!(
            warnings.len(),
            1,
            "one fallback warning across the cycle: {warnings:?}"
        );
        assert!(
            warnings[0]
                .fields
                .contains("reason=provider unavailable after 3 attempt(s)"),
            "{:?}",
            warnings[0]
        );
        assert_eq!(fake.request_messages.lock().unwrap().len(), 9);
        remove_conversation(&conv.id).await;
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn fail_open_schema_parse_failure_keeps_the_raw_answer_at_once() {
        const WARNING: &str = "Schema transform failed on a fail-open row — the raw answer is kept";
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let mut scripted = crate::util::test::FakeProvider::new();
        for _ in 0..3 {
            scripted = scripted.ok("not json");
        }
        let fake = std::sync::Arc::new(scripted);
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let capture = crate::util::test::EventCapture::default();
        let _capture_guard = capture.install();
        let conv = create_conversation(
            Kind::Branch,
            &format!("fail_open_parse_{}", crate::generate_id()),
            "",
        )
        .await;
        let row_id = insert_message(
            NewMessage::new(conv.id.clone(), SYSTEM, "extract")
                .request(true)
                .workspace("ws")
                .account(conv.account.clone())
                .work(Some(serde_json::json!({
                    "schema": {
                        "type": "object",
                        "properties": { "a": { "type": "string" } },
                        "required": ["a"],
                        "additionalProperties": false,
                    },
                    "fail_open": true,
                }))),
        )
        .await;
        let conn = &crate::session::store().conn;
        drain(&conv.id).await.expect("drain");
        complete_turn(&conv.id, TurnResult::answered("the raw answer"))
            .await
            .expect("complete the turn");
        let row = get(conn, row_id).await.unwrap().unwrap();
        assert_eq!(row.status, Status::Done);
        assert_eq!(row.answer.as_deref(), Some("the raw answer"));
        assert_eq!(row.reason, None);
        assert_eq!(row.failure_class.as_deref(), Some("schema_mismatch"));
        assert_eq!(row.failure_attempts, Some(3));
        assert!(
            row.failure_error
                .as_deref()
                .is_some_and(|error| !error.is_empty())
        );
        let warnings: Vec<_> = capture
            .events()
            .into_iter()
            .filter(|event| event.level == tracing::Level::WARN && event.message == WARNING)
            .collect();
        assert_eq!(warnings.len(), 1, "one fallback warning: {warnings:?}");
        assert!(
            warnings[0]
                .fields
                .contains("parse failure after 3 attempt(s)"),
            "{:?}",
            warnings[0]
        );
        assert_eq!(fake.request_messages.lock().unwrap().len(), 3);
        remove_conversation(&conv.id).await;
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn fail_open_invalid_stored_schema_keeps_the_raw_answer_without_calling_the_provider() {
        const WARNING: &str = "Schema transform failed on a fail-open row — the raw answer is kept";
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let fake = std::sync::Arc::new(crate::util::test::FakeProvider::new());
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let capture = crate::util::test::EventCapture::default();
        let _capture_guard = capture.install();
        let conv = create_conversation(
            Kind::Branch,
            &format!("fail_open_schema_{}", crate::generate_id()),
            "",
        )
        .await;
        let row_id = insert_message(
            NewMessage::new(conv.id.clone(), SYSTEM, "extract")
                .request(true)
                .workspace("ws")
                .account(conv.account.clone())
                .work(Some(serde_json::json!({
                    "schema": { "type": "object", "bogus": 1 },
                    "fail_open": true,
                }))),
        )
        .await;
        let conn = &crate::session::store().conn;
        drain(&conv.id).await.expect("drain");
        complete_turn(&conv.id, TurnResult::answered("the raw answer"))
            .await
            .expect("complete the turn");
        let row = get(conn, row_id).await.unwrap().unwrap();
        assert_eq!(row.status, Status::Done);
        assert_eq!(row.answer.as_deref(), Some("the raw answer"));
        assert_eq!(row.reason, None);
        assert_eq!(row.failure_class, None);
        assert_eq!(row.failure_attempts, None);
        assert!(
            row.failure_error
                .as_deref()
                .is_some_and(|error| !error.is_empty())
        );
        let warnings: Vec<_> = capture
            .events()
            .into_iter()
            .filter(|event| event.level == tracing::Level::WARN && event.message == WARNING)
            .collect();
        assert_eq!(warnings.len(), 1, "one fallback warning: {warnings:?}");
        assert!(
            warnings[0].fields.contains("reason=parse failure"),
            "{:?}",
            warnings[0]
        );
        assert_eq!(fake.request_messages.lock().unwrap().len(), 0);
        remove_conversation(&conv.id).await;
    }

    #[test]
    fn failure_details_from_error_records_an_unclassified_errors_text() {
        let error = anyhow::anyhow!("the schema could not be read");
        let details = FailureDetails::from_error(&error, "extraction failure");
        assert_eq!(details.class, None);
        assert_eq!(details.attempts, None);
        assert_eq!(
            details.error.as_deref(),
            Some("the schema could not be read")
        );
    }

    #[tokio::test]
    async fn generic_failure_paths_leave_failure_details_null() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conv = create_conversation(
            Kind::Branch,
            &format!("generic_failure_{}", crate::generate_id()),
            "",
        )
        .await;
        let queued_id = insert_message(
            NewMessage::new(conv.id.clone(), SYSTEM, "queued work")
                .request(true)
                .workspace("ws")
                .account(conv.account.clone()),
        )
        .await;
        let done_id = insert_message(
            NewMessage::new(conv.id.clone(), SYSTEM, "done work")
                .request(true)
                .workspace("ws")
                .account(conv.account.clone()),
        )
        .await;
        let conn = &crate::session::store().conn;
        conn.execute(
            "UPDATE messages SET status = 'done', answer = 'the answer', finished_at = ?1 \
             WHERE id = ?2",
            params![db::now().as_str(), done_id],
        )
        .await
        .expect("complete the done row");
        conn.execute(
            "UPDATE messages SET failure_class = 'transport', failure_attempts = 3, \
             failure_error = 'stale error' WHERE id IN (?1, ?2)",
            params![queued_id, done_id],
        )
        .await
        .expect("seed stale failure details");
        let failed = crate::db::write_tx(conn, move |tx| {
            Box::pin(async move { fail_row_tx(tx, queued_id, "generic failure").await })
        })
        .await
        .expect("fail the queued row");
        assert!(failed);
        let failed_done = crate::db::write_tx(conn, move |tx| {
            Box::pin(async move { fail_done_row_tx(tx, done_id, "generic failure").await })
        })
        .await
        .expect("fail the done row");
        assert!(failed_done);
        for id in [queued_id, done_id] {
            let row = get(conn, id).await.unwrap().unwrap();
            assert_eq!(row.status, Status::Failed);
            assert_eq!(row.failure_class, None);
            assert_eq!(row.failure_attempts, None);
            assert_eq!(row.failure_error, None);
        }
        remove_conversation(&conv.id).await;
    }

    #[tokio::test]
    async fn a_later_done_clears_stale_failure_details() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conv = create_conversation(
            Kind::Branch,
            &format!("done_clears_failure_{}", crate::generate_id()),
            "",
        )
        .await;
        let row_id = insert_message(
            NewMessage::new(conv.id.clone(), SYSTEM, "work")
                .request(true)
                .workspace("ws")
                .account(conv.account.clone()),
        )
        .await;
        let conn = &crate::session::store().conn;
        conn.execute(
            "UPDATE messages SET status = 'running', failure_class = 'transport', \
             failure_attempts = 2, failure_error = 'stale error' WHERE id = ?1",
            params![row_id],
        )
        .await
        .expect("seed stale failure details");
        complete_turn(&conv.id, TurnResult::answered("the answer"))
            .await
            .expect("complete the turn");
        let row = get(conn, row_id).await.unwrap().unwrap();
        assert_eq!(row.status, Status::Done);
        assert_eq!(row.failure_class, None);
        assert_eq!(row.failure_attempts, None);
        assert_eq!(row.failure_error, None);
        remove_conversation(&conv.id).await;
    }

    #[test]
    fn a_transient_failure_is_recorded_in_the_rows_work() {
        let row = AgentMessage {
            id: 1,
            parent: None,
            addressee: "c".to_string(),
            sender: SYSTEM.to_string(),
            text: "t".to_string(),
            workspace: String::new(),
            account: String::new(),
            channel: String::new(),
            is_request: true,
            work: Some(serde_json::json!({ "schema": { "type": "object" } })),
            status: Status::Running,
            answer: None,
            reason: None,
            retry_count: 0,
            resumed: false,
            created_at: String::new(),
            updated_at: String::new(),
            finished_at: None,
            reply_to: None,
            failure_class: None,
            failure_attempts: None,
            failure_error: None,
        };
        let work = settled_work_json(&row, Status::Failed, true, false)
            .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
            .expect("work json");
        assert_eq!(work["transient"], Value::Bool(true));
        assert!(work.get("schema_failed").is_none());
        assert!(work.get("schema").is_some(), "sibling keys are kept");
        let mut transient_row = row.clone();
        transient_row.work = Some(work);
        assert!(row_transient(&transient_row));
        assert!(!row_schema_failed(&transient_row));
        assert!(
            !row_transient(&row),
            "a genuine failure carries no transient mark"
        );
        let schema_failed = settled_work_json(&row, Status::Failed, false, true)
            .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
            .expect("work json");
        assert_eq!(schema_failed["schema_failed"], Value::Bool(true));
        assert!(schema_failed.get("transient").is_none());
        let mut schema_row = row.clone();
        schema_row.work = Some(schema_failed);
        assert!(row_schema_failed(&schema_row));
        let genuine = settled_work_json(&schema_row, Status::Failed, false, false)
            .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
            .expect("work json");
        assert!(
            genuine.get("transient").is_none(),
            "a genuine failure clears an earlier transient mark"
        );
        assert!(
            genuine.get("schema_failed").is_none(),
            "a genuine failure clears an earlier schema-failed mark"
        );
        assert!(settled_work_json(&row, Status::Done, true, true).is_some());
    }
}
