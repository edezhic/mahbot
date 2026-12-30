//! Session persistence — Turso-backed store + native history decoding, plus the live transcript
//! snapshot ([`transcript`]) the GUI reads (unpersisted tail included).
//!
//! A session is transcript-only: its rows carry the absorbed `messages` row id on the frame
//! (`sessions.message_id`) and its metadata carries the message count, the provider-reported token
//! length and the cached context block version. Role, account, folder and channel come from the
//! conversation and the active message row, never from session columns.

mod activity;
mod compaction_dump;
pub(crate) mod control_token_strip;
pub(crate) mod image_cap;
pub(crate) mod image_strip;
pub(crate) mod ledger;
mod manager;
pub(crate) mod personal_changes;
pub(crate) mod transcript;
pub(crate) mod unreadable;
pub(crate) use manager::RewriteOutcome;
pub(crate) use manager::Session;
pub(crate) use manager::SessionFlush;
pub(crate) use transcript::TranscriptSnapshot;

use crate::db::{self, IntoParams, Row, TxGuard, Value, params};
use crate::{ChatMessage, ChatRole, Reasoning, ToolCall, ToolResultPayload};
use anyhow::{Context, Result, anyhow};
use chrono::{DateTime, Utc};

/// Token threshold for compaction: provider-reported input + output of the last call
/// (`session_metadata.token_length`). `None` disables this trigger only.
pub(crate) const COMPACTION_THRESHOLD: u64 = 200_000;

/// Image-accumulation trigger: DISTINCT `data:image/*` markers in user messages.
pub(crate) const COMPACTION_IMAGE_COUNT: usize = 20;

/// Mid-run token threshold: a run whose session context is strictly above this compacts and
/// continues instead of letting the context grow without bound.
pub(crate) const MIDRUN_COMPACTION_THRESHOLD: u64 = 700_000;

/// Conversational messages kept after compaction: the last this many user messages and plain
/// assistant answers, in their original order.
const COMPACTION_RETENTION_MESSAGES: usize = 10;

/// Tool calls of a native assistant history frame, from [`decode_native_history_message`].
pub(crate) fn decoded_tool_calls(msg: &ChatMessage) -> Option<Vec<ToolCall>> {
    match decode_native_history_message(msg) {
        Some(DecodedNativeHistoryMessage::Assistant { tool_calls, .. }) => tool_calls,
        _ => None,
    }
}

/// Tool-call frames are tool traffic — never counted toward the retention window.
pub(crate) fn is_tool_call_frame(msg: &ChatMessage) -> bool {
    decoded_tool_calls(msg).is_some()
}

/// Whether user-message content is a real conversational message, not a synthetic tool-round
/// frame: an injected tool image or an empty resume signal.
#[must_use]
pub(crate) fn is_conversational_user_content(content: &str) -> bool {
    !content.trim().is_empty() && !content.starts_with(crate::util::INJECTED_IMAGE_TAG)
}

/// Whether `msg` is a conversational message the retention window keeps: a real user message
/// (non-empty, not an injected tool-result image) or a plain assistant answer (not a tool-call
/// frame). System blocks, tool results and synthetic frames are never conversational.
#[must_use]
fn is_conversational(msg: &ChatMessage) -> bool {
    match msg.role {
        ChatRole::User => is_conversational_user_content(&msg.content),
        ChatRole::Assistant => !is_tool_call_frame(msg),
        ChatRole::System | ChatRole::Tool => false,
    }
}

/// What one compaction keeps and what it drops, computed on the history before any model call.
pub(crate) struct CompactionWindow {
    /// The last [`COMPACTION_RETENTION_MESSAGES`] conversational messages, in history order.
    pub(crate) retained: Vec<ChatMessage>,
    /// Every other message — system blocks, previous summary, tool traffic and dropped
    /// conversation — passed to the summary request.
    pub(crate) summarized: Vec<ChatMessage>,
}

impl CompactionWindow {
    /// Whether the compaction drops anything at all: at least one non-system message is removed.
    /// A history that is already regenerated system blocks plus at most the retained window is a
    /// no-op.
    #[must_use]
    pub(crate) fn shrinks(&self) -> bool {
        self.summarized
            .iter()
            .any(|msg| msg.role != ChatRole::System)
    }
}

/// The universal retention window: the last [`COMPACTION_RETENTION_MESSAGES`] conversational
/// messages, plus everything the compaction drops as `summarized`. System blocks are never kept;
/// the caller regenerates fresh context blocks.
#[must_use]
pub(crate) fn select_retention_window(history: &[ChatMessage]) -> CompactionWindow {
    let mut retained_indices: Vec<usize> = history
        .iter()
        .enumerate()
        .rev()
        .filter(|(_, msg)| is_conversational(msg))
        .map(|(idx, _)| idx)
        .take(COMPACTION_RETENTION_MESSAGES)
        .collect();
    retained_indices.sort_unstable();
    let mut retained = Vec::with_capacity(retained_indices.len());
    let mut summarized = Vec::new();
    let mut kept = retained_indices.into_iter().peekable();
    for (idx, msg) in history.iter().enumerate() {
        if kept.peek() == Some(&idx) {
            kept.next();
            retained.push(msg.clone());
        } else {
            summarized.push(msg.clone());
        }
    }
    CompactionWindow {
        retained,
        summarized,
    }
}

/// Render the local datetime in the user-message timestamp format.
#[must_use]
pub(crate) fn render_timestamp() -> String {
    let now = chrono::Local::now();
    format!("{} ({})", now.format("%Y-%m-%d %H:%M:%S"), now.format("%Z"))
}

/// Build a user message with a `<timestamp>` block. `round_ts` pins one value per round so parallel
/// members share a byte-identical first message; `None` stamps now.
#[must_use]
pub(crate) fn user_msg_with_ts(content: &str, round_ts: Option<&str>) -> ChatMessage {
    let ts = round_ts.map_or_else(render_timestamp, str::to_string);
    ChatMessage::user(format!("{content}\n\n<timestamp>{ts}</timestamp>"))
}

/// Normalize a user name for routing (trim, fall back to the admin).
#[must_use]
pub(crate) fn normalize_user_name(user_name: &str) -> &str {
    let trimmed = user_name.trim();
    if trimmed.is_empty() {
        crate::users::ADMIN_USER_NAME
    } else {
        trimmed
    }
}

/// The reserved custom-role name bases (a name or a prefixed variant is refused).
const RESERVED_CUSTOM_ROLE_BASES: &[&str] = &[
    "manager",
    "maintainer",
    "discovery",
    "ticket",
    "analyze",
    "research",
    "cleanup",
    "role",
    "rolerun",
];

/// The builtin role names a new custom role may not take (case-insensitive).
const RESERVED_BUILTIN_ROLE_NAMES: &[&str] = &[
    "engineer",
    "analyst",
    "worker",
    "qa",
    "reviewer",
    "sanitation",
    "assistant",
    "custom",
];

/// Whether `name` collides with a built-in namespace or a reserved token.
#[must_use]
pub(crate) fn custom_role_name_is_reserved(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if lower == "builtin" || lower == "none" {
        return true;
    }
    if RESERVED_BUILTIN_ROLE_NAMES.contains(&lower.as_str()) {
        return true;
    }
    RESERVED_CUSTOM_ROLE_BASES.iter().any(|base| {
        lower == *base
            || lower.starts_with(&format!("{base}_"))
            || lower.starts_with(&format!("{base}-"))
    })
}

/// The reserved prefixes a custom role name may not start with.
pub(crate) fn reserved_custom_role_prefixes() -> impl Iterator<Item = &'static str> {
    RESERVED_CUSTOM_ROLE_BASES.iter().copied()
}

/// The builtin role names a custom role may not take.
#[must_use]
pub(crate) fn reserved_builtin_role_names() -> &'static [&'static str] {
    RESERVED_BUILTIN_ROLE_NAMES
}

crate::define_store! {
    pub(crate) static SESSIONS: SessionStore,
    expect = "SESSIONS not initialized — call init_all_stores() first",
}

crate::columns! {
    SESSION_MESSAGE_COLUMNS [SM] {
        ROLE       => "role",
        CONTENT    => "content",
        MESSAGE_ID => "message_id",
    }
}

crate::columns! {
    SESSION_LIST_COLUMNS [SL] {
        AGENT_ID      => "sm.agent_id",
        LAST_ACTIVITY => "sm.last_activity",
        MESSAGE_COUNT => "sm.message_count",
        TOKEN_LENGTH  => "sm.token_length",
        KIND          => "c.kind",
        ROLE          => "c.role",
        NAME          => "c.name",
        WORKSPACE     => "c.workspace",
        ACCOUNT       => "c.account",
        TICKET        => "c.ticket"
    }
}

#[derive(Debug, Clone)]
pub(crate) struct SessionMetadata {
    pub agent_id: String,
    pub last_activity: DateTime<Utc>,
    pub message_count: usize,
    /// Real provider-reported session length (input + output of the last call); never backfilled.
    pub token_length: Option<u64>,
    /// The conversation's kind (empty for an orphan metadata row).
    pub kind: String,
    pub role: String,
    pub name: String,
    pub workspace: String,
    pub account: String,
    pub ticket: String,
}

/// One row of the final post-frame sequence; the caller replays it verbatim into memory.
#[derive(Debug, Clone)]
pub(crate) struct SettledRow {
    pub role: String,
    pub content: String,
    pub message_id: Option<i64>,
}

/// The session metadata a message batch writes in the SAME transaction as its rows.
#[derive(Clone, Copy, Default)]
pub(crate) struct BatchMetadata {
    pub(crate) block_len: Option<usize>,
    /// Clear the recorded provider length in this same transaction.
    pub(crate) clear_token_length: bool,
}

impl BatchMetadata {
    #[must_use]
    pub(crate) const fn block_len(mut self, len: Option<usize>) -> Self {
        self.block_len = len;
        self
    }

    #[must_use]
    pub(crate) const fn clear_token_length(mut self, clear: bool) -> Self {
        self.clear_token_length = clear;
        self
    }
}

/// Row insert shared by the append and settle paths.
const INSERT_SESSION_ROW: &str = "INSERT INTO sessions \
     (agent_id, role, content, created_at, message_id) \
     VALUES (?1, ?2, ?3, ?4, ?5)";

/// Whether a conversation exists in the same consolidated store, inside the caller's transaction.
/// A session write for a deleted conversation is a no-op: an in-flight model call finishing after
/// the conversation or role was deleted must not recreate a stray session record.
async fn conversation_exists_tx(tx: &TxGuard<'_>, agent_id: &str) -> Result<bool> {
    let rows = tx
        .query(
            "SELECT 1 FROM conversations WHERE id = ?1 LIMIT 1",
            params![agent_id],
        )
        .await?;
    Ok(!rows.is_empty())
}

/// Insert messages into `sessions` and upsert `session_metadata` in an existing transaction.
async fn insert_messages_in_transaction(
    tx: &TxGuard<'_>,
    agent_id: &str,
    messages: &[ChatMessage],
    meta: BatchMetadata,
    replace: bool,
) -> Result<()> {
    if !conversation_exists_tx(tx, agent_id).await? {
        return Ok(());
    }
    let now = db::now();
    for msg in messages {
        tx.execute(
            INSERT_SESSION_ROW,
            params![
                agent_id,
                msg.role.to_string(),
                msg.content.clone(),
                now.clone(),
                msg.message_id
            ],
        )
        .await?;
    }
    let count = i64::try_from(messages.len()).context("message batch exceeds i64")?;
    let message_clause = if replace {
        "message_count = ?3".to_string()
    } else {
        "message_count = message_count + ?3".to_string()
    };
    tx.upsert_row(
        &format!(
            "UPDATE session_metadata SET last_activity = ?2, {message_clause} WHERE agent_id = ?1"
        ),
        || params![agent_id, now.as_str(), count],
        "INSERT INTO session_metadata (agent_id, last_activity, message_count) \
         VALUES (?1, ?2, ?3) \
         ON CONFLICT(agent_id) DO NOTHING",
        params![agent_id, now.as_str(), count],
    )
    .await?;
    if let Some(len) = meta.block_len {
        let len = i64::try_from(len).context("context block length exceeds i64")?;
        set_metadata_value_in_tx(
            tx,
            agent_id,
            MetadataColumn::ContextBlockLen,
            Value::Integer(len),
        )
        .await?;
    }
    if meta.clear_token_length {
        set_metadata_value_in_tx(tx, agent_id, MetadataColumn::TokenLength, Value::Null).await?;
    }
    Ok(())
}

/// Upsert one `session_metadata` column in a caller-owned transaction whose conversation was
/// already verified.
async fn set_metadata_value_in_tx(
    tx: &TxGuard<'_>,
    agent_id: &str,
    column: MetadataColumn,
    value: Value,
) -> Result<()> {
    let col = column.as_str();
    let now = db::now();
    tx.upsert_row(
        &format!("UPDATE session_metadata SET {col} = ?1 WHERE agent_id = ?2"),
        || params![value.clone(), agent_id],
        &format!(
            "INSERT INTO session_metadata (agent_id, last_activity, {col}) \
             VALUES (?1, ?2, ?3) \
             ON CONFLICT(agent_id) DO NOTHING"
        ),
        params![agent_id, now.as_str(), value.clone()],
    )
    .await?;
    Ok(())
}

/// Execute a `query_map`, warning on failure and skipping unparseable rows.
async fn query_map_collect<T, E>(
    conn: &db::Connection,
    sql: &str,
    params: impl IntoParams + Send + 'static,
    row_parser: impl FnMut(&Row) -> std::result::Result<T, E> + Send + 'static,
    warn_context: &str,
    agent_id: Option<&str>,
) -> Vec<T>
where
    T: Send + 'static,
    E: std::fmt::Display + Send + Sync + 'static,
{
    let rows = match conn.query_map(sql, params, row_parser).await {
        Ok(rows) => rows,
        Err(e) => {
            tracing::warn!(error = %e, agent_id, "{warn_context}: query failed, returning empty");
            return Vec::new();
        }
    };
    rows.into_iter()
        .filter_map(|r| match r {
            Ok(val) => Some(val),
            Err(e) => {
                tracing::warn!(error = %e, agent_id, "{warn_context}: unreadable row skipped");
                None
            }
        })
        .collect()
}

/// The session-transcript SQL for one agent, oldest first — shared by both reads.
fn session_messages_sql() -> String {
    format!("SELECT {SESSION_MESSAGE_COLUMNS} FROM sessions WHERE agent_id = ?1 ORDER BY id ASC")
}

/// Decode one [`SESSION_LIST_COLUMNS`] row.
fn session_metadata_row(row: &Row) -> Result<SessionMetadata> {
    let agent_id = row.get::<String>(COL_SL_AGENT_ID)?;
    let activity_str = row.get::<String>(COL_SL_LAST_ACTIVITY)?;
    let last_activity = db::parse_utc_timestamp(&activity_str).with_context(|| {
        format!("invalid last_activity {activity_str:?} for session {agent_id}")
    })?;
    let optional = |idx: usize| {
        row.get::<Option<String>>(idx)
            .ok()
            .flatten()
            .unwrap_or_default()
    };
    Ok(SessionMetadata {
        agent_id,
        last_activity,
        message_count: usize::try_from(row.get::<i64>(COL_SL_MESSAGE_COUNT)?).unwrap_or(0),
        token_length: row
            .get::<Option<i64>>(COL_SL_TOKEN_LENGTH)?
            .and_then(|t| u64::try_from(t).ok()),
        kind: optional(COL_SL_KIND),
        role: optional(COL_SL_ROLE),
        name: optional(COL_SL_NAME),
        workspace: optional(COL_SL_WORKSPACE),
        account: optional(COL_SL_ACCOUNT),
        ticket: optional(COL_SL_TICKET),
    })
}

/// Decode one [`SESSION_MESSAGE_COLUMNS`] row into a [`ChatMessage`].
fn session_message_from_row(row: &Row) -> Result<ChatMessage> {
    Ok(ChatMessage {
        role: row
            .get::<String>(COL_SM_ROLE)?
            .parse::<ChatRole>()
            .map_err(|e| anyhow!(e))?,
        content: row.get(COL_SM_CONTENT)?,
        message_id: row.get(COL_SM_MESSAGE_ID)?,
    })
}

/// A `session_metadata` column the helpers may target; the closed enum keeps `format!` safe.
#[derive(Clone, Copy)]
pub(crate) enum MetadataColumn {
    ActiveModels,
    UserActivity,
    TokenLength,
    Provider,
    ContextBlockLen,
    LastActivity,
}

impl MetadataColumn {
    fn as_str(self) -> &'static str {
        match self {
            Self::ActiveModels => "active_models",
            Self::UserActivity => "user_activity",
            Self::TokenLength => "token_length",
            Self::Provider => "provider",
            Self::ContextBlockLen => "context_block_len",
            Self::LastActivity => "last_activity",
        }
    }
}

impl SessionStore {
    /// Load a session's transcript, oldest first (infallible; unreadable rows are skipped).
    pub(crate) async fn load(&self, agent_id: &str) -> Vec<ChatMessage> {
        query_map_collect(
            &self.conn,
            &session_messages_sql(),
            params![agent_id],
            session_message_from_row,
            "SessionStore::load",
            Some(agent_id),
        )
        .await
    }

    /// Load a session's transcript, propagating a query or decode failure.
    pub(crate) async fn load_checked(&self, agent_id: &str) -> Result<Vec<ChatMessage>> {
        self.conn
            .query_map_strict(
                &session_messages_sql(),
                params![agent_id],
                session_message_from_row,
            )
            .await
    }

    /// Whether a session has any persisted message.
    pub(crate) async fn has_content(&self, agent_id: &str) -> bool {
        !self.load(agent_id).await.is_empty()
    }

    /// Append messages in one transaction (no context metadata).
    pub(crate) async fn batch_append(
        &self,
        agent_id: &str,
        messages: &[ChatMessage],
    ) -> Result<()> {
        self.batch_append_with_context(agent_id, messages, BatchMetadata::default())
            .await
    }

    /// Append messages and update metadata in one transaction.
    pub(crate) async fn batch_append_with_context(
        &self,
        agent_id: &str,
        messages: &[ChatMessage],
        meta: BatchMetadata,
    ) -> Result<()> {
        let agent_id = agent_id.to_string();
        let messages = messages.to_vec();
        crate::db::write_tx(&self.conn, move |tx| {
            let agent_id = agent_id.clone();
            let messages = messages.clone();
            Box::pin(async move {
                insert_messages_in_transaction(tx, &agent_id, &messages, meta, false).await
            })
        })
        .await
    }

    /// Replace the whole transcript with `messages` and update metadata in one transaction.
    pub(crate) async fn replace_messages(
        &self,
        agent_id: &str,
        messages: &[ChatMessage],
        meta: BatchMetadata,
        replace_count: bool,
    ) -> Result<()> {
        let agent_id = agent_id.to_string();
        let messages = messages.to_vec();
        crate::db::write_tx(&self.conn, move |tx| {
            let agent_id = agent_id.clone();
            let messages = messages.clone();
            Box::pin(async move {
                tx.execute(
                    "DELETE FROM sessions WHERE agent_id = ?1",
                    params![agent_id.as_str()],
                )
                .await?;
                insert_messages_in_transaction(tx, &agent_id, &messages, meta, replace_count).await
            })
        })
        .await
    }

    /// Rewrite the content of the message at zero-based `index` (row order by id).
    pub(crate) async fn rewrite_message_at(
        &self,
        agent_id: &str,
        index: usize,
        content: &str,
    ) -> Result<()> {
        let offset = i64::try_from(index).context("message index exceeds i64")?;
        let rows = self
            .conn
            .query(
                "SELECT id FROM sessions WHERE agent_id = ?1 ORDER BY id ASC LIMIT 1 OFFSET ?2",
                params![agent_id, offset],
            )
            .await
            .context("find a session message to rewrite")?;
        let Some(row) = rows.first() else {
            return Ok(());
        };
        let id: i64 = row.get(0)?;
        self.conn
            .execute(
                "UPDATE sessions SET content = ?1 WHERE id = ?2",
                params![content, id],
            )
            .await
            .context("rewrite a session message")?;
        Ok(())
    }

    /// Settle a dangling tool-call frame's results and any follow-up rows in one transaction,
    /// returning the rows the caller mirrors into memory.
    pub(crate) async fn settle_tool_results_tx(
        &self,
        tx: &TxGuard<'_>,
        agent_id: &str,
        pairs: &[(String, String)],
        follow_up: &[ChatMessage],
    ) -> Result<Vec<SettledRow>> {
        if !conversation_exists_tx(tx, agent_id).await? {
            return Ok(Vec::new());
        }
        let now = db::now();
        let mut settled = Vec::new();
        for (call_id, content) in pairs {
            let message = ChatMessage::tool_result(call_id, content);
            tx.execute(
                INSERT_SESSION_ROW,
                params![
                    agent_id,
                    message.role.to_string(),
                    message.content.clone(),
                    now.clone(),
                    message.message_id
                ],
            )
            .await?;
            settled.push(SettledRow {
                role: message.role.to_string(),
                content: message.content,
                message_id: None,
            });
        }
        for message in follow_up {
            tx.execute(
                INSERT_SESSION_ROW,
                params![
                    agent_id,
                    message.role.to_string(),
                    message.content.clone(),
                    now.clone(),
                    message.message_id
                ],
            )
            .await?;
            settled.push(SettledRow {
                role: message.role.to_string(),
                content: message.content.clone(),
                message_id: message.message_id,
            });
        }
        if !settled.is_empty() {
            let count = i64::try_from(settled.len()).context("settle batch exceeds i64")?;
            tx.upsert_row(
                "UPDATE session_metadata SET last_activity = ?2, message_count = message_count + ?3 \
                 WHERE agent_id = ?1",
                || params![agent_id, now.as_str(), count],
                "INSERT INTO session_metadata (agent_id, last_activity, message_count) \
                 VALUES (?1, ?2, ?3) ON CONFLICT(agent_id) DO NOTHING",
                params![agent_id, now.as_str(), count],
            )
            .await?;
        }
        Ok(settled)
    }

    /// Delete a session's rows and metadata.
    pub(crate) async fn delete(&self, agent_id: &str) -> Result<bool> {
        let agent_id = agent_id.to_string();
        crate::db::write_tx(&self.conn, move |tx| {
            let agent_id = agent_id.clone();
            Box::pin(async move {
                tx.execute(
                    "DELETE FROM sessions WHERE agent_id = ?1",
                    params![agent_id.as_str()],
                )
                .await?;
                let removed = tx
                    .execute(
                        "DELETE FROM session_metadata WHERE agent_id = ?1",
                        params![agent_id.as_str()],
                    )
                    .await?;
                Ok(removed > 0)
            })
        })
        .await
    }

    /// Delete every message from zero-based `index` on, recount the stored message count from the
    /// remaining rows, and leave `last_activity` and `token_length` untouched.
    pub(crate) async fn truncate_from(&self, agent_id: &str, index: usize) -> Result<usize> {
        let offset = i64::try_from(index).context("session index exceeds i64")?;
        let agent_id = agent_id.to_string();
        crate::db::write_tx(&self.conn, move |tx| {
            let agent_id = agent_id.clone();
            Box::pin(async move {
                let removed = tx
                    .execute(
                        "DELETE FROM sessions WHERE agent_id = ?1 AND id >= \
                         (SELECT id FROM sessions WHERE agent_id = ?1 ORDER BY id ASC LIMIT 1 OFFSET ?2)",
                        params![agent_id.as_str(), offset],
                    )
                    .await
                    .context("truncate session rows")?;
                tx.execute(
                    "UPDATE session_metadata SET message_count = \
                     (SELECT COUNT(*) FROM sessions WHERE agent_id = ?1) WHERE agent_id = ?1",
                    params![agent_id.as_str()],
                )
                .await
                .context("truncate session metadata")?;
                Ok(usize::try_from(removed).unwrap_or(0))
            })
        })
        .await
    }

    /// Checked session list: stored sessions joined to their conversation, so orphan metadata rows
    /// with no conversation are hidden.
    pub(crate) async fn list_sessions_with_metadata_checked(&self) -> Result<Vec<SessionMetadata>> {
        self.conn
            .query_map_strict(
                &format!(
                    "SELECT {SESSION_LIST_COLUMNS} FROM session_metadata sm \
                 JOIN conversations c ON c.id = sm.agent_id \
                 ORDER BY sm.last_activity DESC"
                ),
                (),
                session_metadata_row,
            )
            .await
    }

    /// The provider recorded for a conversation.
    pub(crate) async fn get_provider(
        &self,
        agent_id: &str,
    ) -> Option<crate::providers::selection::StoredProvider> {
        let raw = self
            .get_metadata_value(agent_id, MetadataColumn::Provider)
            .await?;
        serde_json::from_str(&raw).ok()
    }

    /// The session's own last activity (its last transcript write); `None` when missing or
    /// unreadable.
    async fn last_activity(&self, agent_id: &str) -> Option<DateTime<Utc>> {
        let raw = self
            .get_metadata_value(agent_id, MetadataColumn::LastActivity)
            .await?;
        db::parse_utc_timestamp(&raw).ok()
    }

    /// The provider recorded for a conversation, dropped when the session has been idle for
    /// [`crate::providers::selection::PIN_IDLE_RESET_HOURS`] hours: the stored pin is cleared and
    /// the model's in-process outage marks are forgotten.
    pub(crate) async fn provider_for_resume(
        &self,
        agent_id: &str,
    ) -> Option<crate::providers::selection::StoredProvider> {
        let stored = self.get_provider(agent_id).await?;
        if !crate::providers::selection::pin_expired(self.last_activity(agent_id).await, Utc::now())
        {
            return Some(stored);
        }
        tracing::debug!(
            agent_id = %agent_id,
            model = %stored.model,
            provider = %stored.provider,
            "Session idle — dropping the pinned provider"
        );
        crate::providers::selection::forget_outages(&stored.model);
        if let Err(e) = self.set_provider(agent_id, None).await {
            tracing::warn!(
                agent_id = %agent_id,
                error = %e,
                "Failed to clear the idle session's provider"
            );
        }
        None
    }

    /// Record the conversation's provider. `Ok(false)` only when the conversation does not exist
    /// (nothing written); a write failure is an error.
    pub(crate) async fn set_provider(
        &self,
        agent_id: &str,
        provider: Option<&crate::providers::selection::StoredProvider>,
    ) -> Result<bool> {
        let value = match provider {
            Some(p) => Value::Text(serde_json::to_string(p)?),
            None => Value::Null,
        };
        self.set_metadata_value(agent_id, MetadataColumn::Provider, value)
            .await
    }

    /// Record the active-models snapshot JSON.
    pub(crate) async fn set_active_models(
        &self,
        agent_id: &str,
        snapshot: Option<&str>,
    ) -> Result<()> {
        let value = snapshot.map_or(Value::Null, |s| Value::Text(s.to_string()));
        self.set_metadata_value(agent_id, MetadataColumn::ActiveModels, value)
            .await?;
        Ok(())
    }

    /// Read the active-models snapshot JSON.
    pub(crate) async fn get_active_models(&self, agent_id: &str) -> Option<String> {
        self.get_metadata_value(agent_id, MetadataColumn::ActiveModels)
            .await
    }

    /// Record the user-activity reference.
    pub(crate) async fn set_user_activity(&self, agent_id: &str, location: &str) -> Result<()> {
        self.set_metadata_value(
            agent_id,
            MetadataColumn::UserActivity,
            Value::Text(location.to_string()),
        )
        .await?;
        Ok(())
    }

    /// Read the user-activity reference.
    pub(crate) async fn user_activity(&self, agent_id: &str) -> Option<String> {
        self.get_metadata_value(agent_id, MetadataColumn::UserActivity)
            .await
    }

    /// Record the personal-changes baseline.
    pub(crate) async fn update_personal_changes(&self, agent_id: &str, state: &str) -> Result<()> {
        let agent_id = agent_id.to_string();
        let state = state.to_string();
        crate::db::write_tx(&self.conn, move |tx| {
            let agent_id = agent_id.clone();
            let state = state.clone();
            Box::pin(async move {
                if !conversation_exists_tx(tx, &agent_id).await? {
                    return Ok(());
                }
                tx.upsert_row(
                    "UPDATE session_personal_changes SET baseline = ?2 WHERE agent_id = ?1",
                    || params![agent_id.as_str(), state.as_str()],
                    "INSERT INTO session_personal_changes (agent_id, baseline) VALUES (?1, ?2) \
                     ON CONFLICT(agent_id) DO NOTHING",
                    params![agent_id.as_str(), state.as_str()],
                )
                .await?;
                Ok(())
            })
        })
        .await
    }

    /// Read the personal-changes baseline: `None` when the conversation has no `session_metadata`
    /// row, `Some(None)` when that row exists without a baseline, `Some(Some)` for the stored one.
    pub(crate) async fn personal_changes_baseline(&self, agent_id: &str) -> Option<Option<String>> {
        let rows = self
            .conn
            .query(
                "SELECT spc.baseline FROM session_metadata sm \
                 LEFT JOIN session_personal_changes spc ON spc.agent_id = sm.agent_id \
                 WHERE sm.agent_id = ?1",
                params![agent_id],
            )
            .await
            .map_err(|e| {
                tracing::warn!(
                    agent_id = %agent_id,
                    error = %e,
                    "Failed to read personal-changes baseline"
                );
            })
            .ok()?;
        let row = rows.first()?;
        Some(row.get::<Option<String>>(0).ok().flatten())
    }

    /// Record the provider-reported token length.
    pub(crate) async fn set_token_length(
        &self,
        agent_id: &str,
        token_length: Option<u64>,
    ) -> Result<()> {
        let value = token_length
            .and_then(|n| i64::try_from(n).ok())
            .map_or(Value::Null, Value::Integer);
        self.set_metadata_value(agent_id, MetadataColumn::TokenLength, value)
            .await?;
        Ok(())
    }

    /// The provider-reported token length recorded for a conversation.
    pub(crate) async fn get_token_length(&self, agent_id: &str) -> Option<u64> {
        let column = MetadataColumn::TokenLength.as_str();
        let rows = self
            .conn
            .query(
                &format!("SELECT {column} FROM session_metadata WHERE agent_id = ?1"),
                params![agent_id],
            )
            .await
            .ok()?;
        rows.first()?
            .get::<Option<i64>>(0)
            .ok()
            .flatten()
            .and_then(|value| u64::try_from(value).ok())
    }

    /// Upsert one `session_metadata` column. `Ok(false)` only when the conversation does not
    /// exist (nothing written); `Ok(true)` when the value was recorded (row updated or created).
    async fn set_metadata_value(
        &self,
        agent_id: &str,
        column: MetadataColumn,
        value: Value,
    ) -> Result<bool> {
        let agent_id = agent_id.to_string();
        crate::db::write_tx(&self.conn, move |tx| {
            let agent_id = agent_id.clone();
            let value = value.clone();
            Box::pin(async move {
                if !conversation_exists_tx(tx, &agent_id).await? {
                    return Ok(false);
                }
                set_metadata_value_in_tx(tx, &agent_id, column, value).await?;
                Ok(true)
            })
        })
        .await
    }

    async fn get_metadata_value(&self, agent_id: &str, column: MetadataColumn) -> Option<String> {
        let rows = self
            .conn
            .query(
                &format!(
                    "SELECT {} FROM session_metadata WHERE agent_id = ?1",
                    column.as_str()
                ),
                params![agent_id],
            )
            .await
            .ok()?;
        let row = rows.first()?;
        row.get::<Option<String>>(0).ok().flatten()
    }
}

/// `/clear`: delete the session's rows and reset its transcript metadata and pinned provider; the
/// conversation remains and its `activity_at` moves forward. `running` rows live in the new session.
pub async fn clear_conversation(agent_id: &str) -> anyhow::Result<()> {
    let store = store();
    let stored = store.get_provider(agent_id).await;
    let conversation = agent_id.to_string();
    crate::db::write_tx(&store.conn, move |tx| {
        let conversation = conversation.clone();
        Box::pin(async move {
            tx.execute(
                "DELETE FROM sessions WHERE agent_id = ?1",
                params![conversation.as_str()],
            )
            .await?;
            let now = db::now();
            tx.execute(
                "UPDATE session_metadata SET message_count = 0, token_length = 0, \
                 provider = NULL, last_activity = ?1 WHERE agent_id = ?2",
                params![now.as_str(), conversation.as_str()],
            )
            .await?;
            crate::conversations::touch_tx(tx, &conversation).await?;
            Ok::<(), anyhow::Error>(())
        })
    })
    .await?;
    if let Some(stored) = stored {
        crate::providers::selection::forget_outages(&stored.model);
    }
    crate::agent::conversation_loop::forget_media_failures(agent_id);
    Ok(())
}

/// The `/clear` entry point by user: resolves the account's Assistant conversation and clears it.
pub async fn clear_session(user_name: &str) -> anyhow::Result<()> {
    let conv = crate::conversations::ensure_named(
        &crate::conversations::NewConversation::new(crate::conversations::Kind::Assistant)
            .account(user_name),
    )
    .await?;
    clear_conversation(&conv.id).await
}

#[derive(Debug)]
pub(crate) enum DecodedNativeHistoryMessage {
    Assistant {
        content: Option<String>,
        tool_calls: Option<Vec<ToolCall>>,
        reasoning: Option<Reasoning>,
    },
    ToolResult {
        tool_call_id: String,
        content: String,
    },
}

/// Decode a `ChatMessage` whose `content` is a JSON-wrapped native message; `None` when it does not
/// look like a native/session-persisted one.
pub(crate) fn decode_native_history_message(
    message: &ChatMessage,
) -> Option<DecodedNativeHistoryMessage> {
    if message.role == ChatRole::Assistant
        && let Ok(value) = serde_json::from_str::<serde_json::Value>(&message.content)
        && (value.get("content").is_some() || value.get("tool_calls").is_some())
    {
        let content = value
            .get("content")
            .and_then(serde_json::Value::as_str)
            .map(ToString::to_string);

        let (r, rc, rd) =
            crate::providers::reasoning::json_lossless_assistant_reasoning_fields(&value);
        let reasoning = Reasoning::from_optional_parts(r, rc, rd);

        let tool_calls = value
            .get("tool_calls")
            .and_then(|v| serde_json::from_value::<Vec<ToolCall>>(v.clone()).ok())
            .map(|mut parsed_calls| {
                for call in &mut parsed_calls {
                    if let Some(s) = call.arguments.as_str()
                        && let Ok(v) = serde_json::from_str::<serde_json::Value>(s)
                    {
                        call.arguments = v;
                    }
                }
                parsed_calls
            });

        return Some(DecodedNativeHistoryMessage::Assistant {
            content,
            tool_calls,
            reasoning,
        });
    }

    if message.role == ChatRole::Tool
        && let Ok(payload) = serde_json::from_str::<ToolResultPayload>(&message.content)
    {
        return Some(DecodedNativeHistoryMessage::ToolResult {
            tool_call_id: payload.tool_call_id,
            content: payload.content,
        });
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tool_frame(id: &str) -> ChatMessage {
        ChatMessage::assistant(
            serde_json::json!({
                "content": null,
                "tool_calls": [{
                    "id": id,
                    "name": "shell",
                    "arguments": {},
                }],
            })
            .to_string(),
        )
    }

    /// Create a fresh conversation row for a test session write.
    async fn seed_conversation() -> String {
        let account = format!("session_test_{}", crate::generate_id());
        crate::conversations::ensure_named(
            &crate::conversations::NewConversation::new(crate::conversations::Kind::Assistant)
                .account(&account),
        )
        .await
        .expect("conversation")
        .id
    }

    /// Read the stored `(message_count, last_activity)` for a test session.
    async fn stored_metadata(agent_id: &str) -> (i64, String) {
        let rows = crate::session::store()
            .conn
            .query(
                "SELECT message_count, last_activity FROM session_metadata WHERE agent_id = ?1",
                params![agent_id],
            )
            .await
            .expect("read metadata");
        (
            rows[0].get::<i64>(0).expect("message count"),
            rows[0].get::<String>(1).expect("last activity"),
        )
    }

    #[test]
    fn retention_window_keeps_the_last_ten_conversational_messages_in_order() {
        let mut history = vec![
            ChatMessage::system("context"),
            ChatMessage::system("summary"),
        ];
        for i in 0..8 {
            history.push(ChatMessage::user(format!("u{i}")));
            history.push(ChatMessage::assistant(format!("a{i}")));
        }
        history.push(tool_frame("call_1"));
        history.push(ChatMessage::tool_result("call_1", "result"));
        history.push(ChatMessage::user(format!(
            "{} data:image/png;base64,AAAA",
            crate::util::INJECTED_IMAGE_TAG
        )));
        history.push(ChatMessage::user("   "));
        history.push(ChatMessage::user("latest"));

        let window = select_retention_window(&history);
        let retained: Vec<&str> = window.retained.iter().map(|m| m.content.as_str()).collect();
        assert_eq!(
            retained,
            [
                "a3", "u4", "a4", "u5", "a5", "u6", "a6", "u7", "a7", "latest"
            ],
            "the last ten conversational messages, in original order"
        );
        assert!(
            !window.retained.iter().any(|m| m.role == ChatRole::System),
            "system blocks are never retained"
        );
        assert!(
            !window
                .retained
                .iter()
                .any(|m| is_tool_call_frame(m) || m.role == ChatRole::Tool),
            "tool traffic is never retained"
        );
        assert!(
            !window
                .retained
                .iter()
                .any(|m| m.content.starts_with(crate::util::INJECTED_IMAGE_TAG)),
            "injected tool images are never conversational"
        );
        assert_eq!(
            window
                .summarized
                .iter()
                .filter(|m| m.role == ChatRole::System)
                .count(),
            2,
            "old context and the previous summary ride in the summarized side"
        );
        let summarized: Vec<&str> = window
            .summarized
            .iter()
            .map(|m| m.content.as_str())
            .collect();
        for dropped in ["u0", "a0", "u3"] {
            assert!(
                summarized.contains(&dropped),
                "{dropped} is dropped into the summarized side"
            );
        }
        assert!(!summarized.contains(&"latest"));
        assert!(
            summarized.contains(&tool_frame("call_1").content.as_str()),
            "tool traffic rides in the summarized side"
        );
        assert!(window.shrinks());
    }

    #[test]
    fn retention_window_keeps_a_short_history_intact_without_system_blocks() {
        let history = vec![
            ChatMessage::system("context"),
            ChatMessage::user("task"),
            ChatMessage::assistant("answer"),
        ];
        let window = select_retention_window(&history);
        assert_eq!(
            window
                .retained
                .iter()
                .map(|m| m.content.as_str())
                .collect::<Vec<_>>(),
            vec!["task", "answer"]
        );
        assert_eq!(window.summarized.len(), 1);
        assert_eq!(window.summarized[0].role, ChatRole::System);
        assert!(
            !window.shrinks(),
            "system blocks alone are not dropped content"
        );
    }

    #[test]
    fn window_shrinks_only_when_a_non_system_message_is_dropped() {
        let noop = select_retention_window(&[
            ChatMessage::system("context"),
            ChatMessage::user("task"),
            ChatMessage::assistant("answer"),
            ChatMessage::user("again"),
        ]);
        assert!(
            !noop.shrinks(),
            "system blocks plus at most ten conversational messages is a no-op"
        );
        assert!(!noop.shrinks());
        assert_eq!(noop.summarized.len(), 1);
        assert_eq!(noop.summarized[0].role, ChatRole::System);

        let tool_traffic = select_retention_window(&[
            ChatMessage::system("context"),
            ChatMessage::user("task"),
            tool_frame("call_1"),
            ChatMessage::tool_result("call_1", "result"),
        ]);
        assert!(tool_traffic.shrinks());
        assert_eq!(tool_traffic.retained.len(), 1);
        let dropped: Vec<&ChatMessage> = tool_traffic
            .summarized
            .iter()
            .filter(|message| message.role != ChatRole::System)
            .collect();
        assert_eq!(dropped.len(), 2);

        let mut long = vec![ChatMessage::system("context")];
        for i in 0..11 {
            long.push(ChatMessage::user(format!("u{i}")));
        }
        let over = select_retention_window(&long);
        assert!(
            over.shrinks(),
            "an eleventh conversational message is dropped"
        );
        assert_eq!(over.retained.len(), 10);
        let first_dropped = over
            .summarized
            .iter()
            .find(|message| message.role != ChatRole::System)
            .expect("a dropped conversational message");
        assert_eq!(first_dropped.content, "u0");
    }

    #[tokio::test]
    async fn message_id_round_trips_through_batch_append() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let agent_id = seed_conversation().await;
        let store = crate::session::store();
        let messages = vec![
            ChatMessage {
                role: ChatRole::User,
                content: "first".to_string(),
                message_id: Some(41),
            },
            ChatMessage::assistant("second"),
            ChatMessage {
                role: ChatRole::User,
                content: "third".to_string(),
                message_id: Some(42),
            },
        ];
        store
            .batch_append(&agent_id, &messages)
            .await
            .expect("batch append");
        let loaded = store.load(&agent_id).await;
        assert_eq!(loaded, messages);
        store.delete(&agent_id).await.expect("cleanup");
    }

    #[tokio::test]
    async fn batch_append_accumulates_rows_and_metadata_count() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let agent_id = seed_conversation().await;
        let store = crate::session::store();
        store
            .batch_append(&agent_id, &[ChatMessage::user("one")])
            .await
            .expect("first batch");
        store
            .batch_append(
                &agent_id,
                &[ChatMessage::assistant("two"), ChatMessage::user("three")],
            )
            .await
            .expect("second batch");
        let loaded = store.load(&agent_id).await;
        assert_eq!(
            loaded
                .iter()
                .map(|m| m.content.as_str())
                .collect::<Vec<_>>(),
            ["one", "two", "three"]
        );
        let rows = store
            .conn
            .query(
                "SELECT message_count FROM session_metadata WHERE agent_id = ?1",
                params![agent_id.clone()],
            )
            .await
            .expect("read metadata");
        assert_eq!(rows[0].get::<i64>(0).expect("message count"), 3);
        store.delete(&agent_id).await.expect("cleanup");
    }

    #[tokio::test]
    async fn token_length_reads_the_integer_column_and_clears_with_compaction() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let agent_id = seed_conversation().await;
        let store = crate::session::store();
        store
            .batch_append(&agent_id, &[ChatMessage::user("old")])
            .await
            .expect("seed session");
        store
            .set_token_length(&agent_id, Some(250_000))
            .await
            .expect("seed token length");
        assert_eq!(store.get_token_length(&agent_id).await, Some(250_000));

        store
            .replace_messages(
                &agent_id,
                &[ChatMessage::system("summary"), ChatMessage::user("kept")],
                BatchMetadata::default()
                    .block_len(Some(1))
                    .clear_token_length(true),
                true,
            )
            .await
            .expect("replace with compaction");
        assert_eq!(store.get_token_length(&agent_id).await, None);
        let rows = store
            .conn
            .query(
                "SELECT message_count FROM session_metadata WHERE agent_id = ?1",
                params![agent_id.clone()],
            )
            .await
            .expect("read metadata");
        assert_eq!(rows[0].get::<i64>(0).expect("message count"), 2);

        store
            .set_token_length(&agent_id, None)
            .await
            .expect("clear token length");
        assert_eq!(store.get_token_length(&agent_id).await, None);
        store.delete(&agent_id).await.expect("cleanup");
    }
    #[tokio::test]
    async fn rewrite_message_at_changes_only_the_addressed_row() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let agent_id = seed_conversation().await;
        let store = crate::session::store();
        store
            .batch_append(
                &agent_id,
                &[
                    ChatMessage::user("one"),
                    ChatMessage::assistant("two"),
                    ChatMessage::user("three"),
                ],
            )
            .await
            .expect("seed rows");
        store
            .rewrite_message_at(&agent_id, 1, "changed")
            .await
            .expect("rewrite");
        let loaded = store.load(&agent_id).await;
        assert_eq!(
            loaded
                .iter()
                .map(|m| m.content.as_str())
                .collect::<Vec<_>>(),
            ["one", "changed", "three"]
        );
        store
            .rewrite_message_at(&agent_id, 99, "ignored")
            .await
            .expect("out-of-range is a no-op");
        assert_eq!(store.load(&agent_id).await, loaded);
        store.delete(&agent_id).await.expect("cleanup");
    }

    #[tokio::test]
    async fn truncate_from_deletes_the_tail_and_ignores_an_out_of_range_cut() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let agent_id = seed_conversation().await;
        let store = crate::session::store();
        store
            .batch_append(
                &agent_id,
                &[
                    ChatMessage::user("one"),
                    ChatMessage::assistant("two"),
                    ChatMessage::user("three"),
                    ChatMessage::assistant("four"),
                ],
            )
            .await
            .expect("seed rows");
        assert_eq!(store.truncate_from(&agent_id, 99).await.expect("no-op"), 0);
        assert_eq!(store.load(&agent_id).await.len(), 4);
        assert_eq!(stored_metadata(&agent_id).await.0, 4);
        let activity = stored_metadata(&agent_id).await.1;

        store
            .conn
            .execute(
                "UPDATE session_metadata SET message_count = 9 WHERE agent_id = ?1",
                params![agent_id.clone()],
            )
            .await
            .expect("stale count");
        assert_eq!(
            store.truncate_from(&agent_id, 2).await.expect("truncate"),
            2
        );
        let loaded = store.load(&agent_id).await;
        assert_eq!(
            loaded
                .iter()
                .map(|m| m.content.as_str())
                .collect::<Vec<_>>(),
            ["one", "two"]
        );
        assert_eq!(stored_metadata(&agent_id).await, (2, activity));
        store.delete(&agent_id).await.expect("cleanup");
    }

    #[tokio::test]
    async fn settle_tool_results_tx_appends_results_and_follow_up_rows() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let agent_id = seed_conversation().await;
        let store = crate::session::store();
        store
            .batch_append(&agent_id, &[ChatMessage::user("task")])
            .await
            .expect("seed row");
        let follow_up = ChatMessage {
            role: ChatRole::Assistant,
            content: "done".to_string(),
            message_id: Some(77),
        };
        let tx = store.conn.begin_tx().await.expect("begin tx");
        let settled = store
            .settle_tool_results_tx(
                &tx,
                &agent_id,
                &[("call_1".to_string(), "res1".to_string())],
                &[follow_up],
            )
            .await
            .expect("settle");
        tx.commit().await.expect("commit");
        assert_eq!(settled.len(), 2);
        assert_eq!(settled[0].role, "tool");
        assert_eq!(settled[0].message_id, None);
        assert_eq!(settled[1].role, "assistant");
        assert_eq!(settled[1].message_id, Some(77));

        let loaded = store.load(&agent_id).await;
        assert_eq!(loaded.len(), 3);
        assert_eq!(loaded[1].role, ChatRole::Tool);
        assert_eq!(
            loaded[1].content,
            ChatMessage::tool_result("call_1", "res1").content
        );
        assert_eq!(loaded[2].message_id, Some(77));
        let rows = store
            .conn
            .query(
                "SELECT message_count FROM session_metadata WHERE agent_id = ?1",
                params![agent_id.clone()],
            )
            .await
            .expect("read metadata");
        assert_eq!(rows[0].get::<i64>(0).expect("message count"), 3);
        store.delete(&agent_id).await.expect("cleanup");
    }

    #[tokio::test]
    async fn clear_conversation_keeps_the_conversation_and_resets_metadata() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let store = crate::session::store();
        let account = format!("clear_account_{}", crate::generate_id());
        let conv = crate::conversations::ensure_named(
            &crate::conversations::NewConversation::new(crate::conversations::Kind::Assistant)
                .account(&account),
        )
        .await
        .expect("conversation");
        let agent_id = conv.id.clone();
        store
            .batch_append_with_context(
                &agent_id,
                &[ChatMessage::user("hello"), ChatMessage::assistant("hi")],
                BatchMetadata::default().block_len(Some(2)),
            )
            .await
            .expect("seed session");
        store
            .set_token_length(&agent_id, Some(1234))
            .await
            .expect("seed token length");
        let model = format!("session-clear/{}", crate::generate_id());
        let pin = crate::providers::selection::StoredProvider {
            model: model.clone(),
            provider: "second".to_string(),
        };
        assert!(
            store
                .set_provider(&agent_id, Some(&pin))
                .await
                .expect("seed provider")
        );
        crate::providers::selection::force_outage(&model, "first", std::time::Instant::now());
        store
            .conn
            .execute(
                "UPDATE conversations SET activity_at = '2000-01-01T00:00:00Z' WHERE id = ?1",
                params![agent_id.clone()],
            )
            .await
            .expect("backdate activity");

        crate::session::clear_conversation(&agent_id)
            .await
            .expect("clear");
        let after = crate::conversations::get(&store.conn, &agent_id)
            .await
            .expect("read conversation")
            .expect("the conversation remains");
        assert_ne!(after.activity_at, "2000-01-01T00:00:00Z");
        assert!(store.load(&agent_id).await.is_empty(), "rows are deleted");

        let rows = store
            .conn
            .query(
                "SELECT message_count, token_length \
                 FROM session_metadata WHERE agent_id = ?1",
                params![agent_id.clone()],
            )
            .await
            .expect("read metadata");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].get::<i64>(0).expect("message_count"), 0);
        assert_eq!(
            rows[0].get::<Option<i64>>(1).expect("token_length"),
            Some(0)
        );
        assert_eq!(store.get_token_length(&agent_id).await, Some(0));
        assert_eq!(
            store.get_provider(&agent_id).await,
            None,
            "the pinned provider is dropped"
        );
        assert!(
            !crate::providers::selection::is_failing(&model, "first"),
            "the model's outage marks are forgotten"
        );

        let tx = store.conn.begin_tx().await.expect("begin cleanup tx");
        crate::conversations::delete_tx(&tx, &agent_id)
            .await
            .expect("delete conversation");
        tx.commit().await.expect("commit cleanup");
    }

    #[tokio::test]
    async fn an_active_session_keeps_its_pinned_provider() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let store = crate::session::store();
        let agent_id = seed_conversation().await;
        store
            .batch_append(&agent_id, &[ChatMessage::user("hi")])
            .await
            .expect("seed session");
        let pin = crate::providers::selection::StoredProvider {
            model: format!("session-pin-active/{}", crate::generate_id()),
            provider: "first".to_string(),
        };
        assert!(
            store
                .set_provider(&agent_id, Some(&pin))
                .await
                .expect("seed provider")
        );
        assert_eq!(store.provider_for_resume(&agent_id).await, Some(pin));
        assert!(
            store.get_provider(&agent_id).await.is_some(),
            "the pin stays stored"
        );
        store.delete(&agent_id).await.expect("cleanup");
    }

    #[tokio::test]
    async fn set_provider_creates_a_missing_metadata_row_and_reports_true() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let store = crate::session::store();
        let agent_id = seed_conversation().await;
        let pin = crate::providers::selection::StoredProvider {
            model: format!("session-pin-insert/{}", crate::generate_id()),
            provider: "first".to_string(),
        };
        assert!(
            store
                .set_provider(&agent_id, Some(&pin))
                .await
                .expect("insert provider")
        );
        assert_eq!(store.get_provider(&agent_id).await, Some(pin));
        store.delete(&agent_id).await.expect("cleanup");
        let missing = format!("session_missing_{}", crate::generate_id());
        assert!(
            !store
                .set_provider(&missing, None)
                .await
                .expect("missing conversation")
        );
    }

    #[tokio::test]
    async fn an_idle_session_drops_its_pinned_provider_and_outage_marks() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let store = crate::session::store();
        let agent_id = seed_conversation().await;
        store
            .batch_append(&agent_id, &[ChatMessage::user("hi")])
            .await
            .expect("seed session");
        let model = format!("session-pin-idle/{}", crate::generate_id());
        let pin = crate::providers::selection::StoredProvider {
            model: model.clone(),
            provider: "second".to_string(),
        };
        assert!(
            store
                .set_provider(&agent_id, Some(&pin))
                .await
                .expect("seed provider")
        );
        crate::providers::selection::force_outage(&model, "first", std::time::Instant::now());
        let idle_since =
            Utc::now() - chrono::Duration::hours(crate::providers::selection::PIN_IDLE_RESET_HOURS);
        store
            .conn
            .execute(
                "UPDATE session_metadata SET last_activity = ?1 WHERE agent_id = ?2",
                params![idle_since.to_rfc3339(), agent_id.clone()],
            )
            .await
            .expect("age the session");

        assert_eq!(store.provider_for_resume(&agent_id).await, None);
        assert_eq!(
            store.get_provider(&agent_id).await,
            None,
            "the dropped pin is persisted"
        );
        assert!(
            !crate::providers::selection::is_failing(&model, "first"),
            "the model's outage marks are forgotten"
        );
        store.delete(&agent_id).await.expect("cleanup");
    }

    #[tokio::test]
    async fn an_unreadable_last_activity_counts_as_idle() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let store = crate::session::store();
        let agent_id = seed_conversation().await;
        store
            .batch_append(&agent_id, &[ChatMessage::user("hi")])
            .await
            .expect("seed session");
        let pin = crate::providers::selection::StoredProvider {
            model: format!("session-pin-unreadable/{}", crate::generate_id()),
            provider: "first".to_string(),
        };
        assert!(
            store
                .set_provider(&agent_id, Some(&pin))
                .await
                .expect("seed provider")
        );
        store
            .conn
            .execute(
                "UPDATE session_metadata SET last_activity = 'not-a-timestamp' WHERE agent_id = ?1",
                params![agent_id.clone()],
            )
            .await
            .expect("corrupt activity");
        assert_eq!(store.provider_for_resume(&agent_id).await, None);
        assert_eq!(store.get_provider(&agent_id).await, None);
        store.delete(&agent_id).await.expect("cleanup");
    }

    #[test]
    fn chat_message_constructors_set_their_roles_and_no_message_id() {
        assert_eq!(ChatMessage::system("s").role, ChatRole::System);
        assert_eq!(ChatMessage::user("u").role, ChatRole::User);
        assert_eq!(ChatMessage::assistant("a").role, ChatRole::Assistant);
        let tool = ChatMessage::tool_result("call_1", "ok");
        assert_eq!(tool.role, ChatRole::Tool);
        assert!(tool.content.contains("call_1"), "{}", tool.content);
        for message in [ChatMessage::system("s"), tool] {
            assert_eq!(message.message_id, None);
        }
    }

    #[test]
    fn is_tool_call_frame_recognizes_a_multi_call_frame() {
        let frame = ChatMessage::assistant(
            serde_json::json!({
                "content": null,
                "tool_calls": [
                    {"id": "a", "name": "shell", "arguments": {}},
                    {"id": "b", "name": "read", "arguments": {}},
                ],
            })
            .to_string(),
        );
        assert!(is_tool_call_frame(&frame));
        assert!(!is_tool_call_frame(&ChatMessage::assistant("plain text")));
        assert!(!is_tool_call_frame(&ChatMessage::tool_result("a", "ok")));
    }

    #[tokio::test]
    async fn writes_for_a_deleted_conversation_leave_no_session_rows() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let store = crate::session::store();
        let agent_id = seed_conversation().await;
        let tx = store.conn.begin_tx().await.expect("begin tx");
        crate::conversations::delete_tx(&tx, &agent_id)
            .await
            .expect("delete conversation");
        tx.commit().await.expect("commit");

        store
            .batch_append(&agent_id, &[ChatMessage::user("late")])
            .await
            .expect("batch append");
        store
            .set_token_length(&agent_id, Some(42))
            .await
            .expect("set token length");
        let pin = crate::providers::selection::StoredProvider {
            model: format!("deleted-conversation/{}", crate::generate_id()),
            provider: "first".to_string(),
        };
        assert!(
            !store
                .set_provider(&agent_id, Some(&pin))
                .await
                .expect("set provider")
        );
        store
            .update_personal_changes(&agent_id, "baseline")
            .await
            .expect("personal changes");
        let tx = store.conn.begin_tx().await.expect("begin settle tx");
        let settled = store
            .settle_tool_results_tx(
                &tx,
                &agent_id,
                &[("call_1".to_string(), "res".to_string())],
                &[ChatMessage::assistant("done")],
            )
            .await
            .expect("settle");
        tx.commit().await.expect("commit");

        assert!(
            settled.is_empty(),
            "nothing settles for a deleted conversation"
        );
        for table in ["sessions", "session_metadata", "session_personal_changes"] {
            let rows = store
                .conn
                .query(
                    &format!("SELECT COUNT(*) FROM {table} WHERE agent_id = ?1"),
                    params![agent_id.clone()],
                )
                .await
                .expect("count rows");
            assert_eq!(
                rows[0].get::<i64>(0).expect("count"),
                0,
                "{table} stays empty"
            );
        }
    }

    #[tokio::test]
    async fn the_session_list_hides_orphan_metadata_rows() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let store = crate::session::store();
        let real = seed_conversation().await;
        store
            .batch_append(&real, &[ChatMessage::user("hi")])
            .await
            .expect("seed session");
        let orphan = format!("session_orphan_{}", crate::generate_id());
        store
            .conn
            .execute(
                "INSERT INTO session_metadata (agent_id, last_activity, message_count) \
                 VALUES (?1, ?2, 1)",
                params![orphan.clone(), crate::db::now()],
            )
            .await
            .expect("seed orphan metadata");

        let listed = store
            .list_sessions_with_metadata_checked()
            .await
            .expect("list sessions");
        let ids: Vec<&str> = listed.iter().map(|s| s.agent_id.as_str()).collect();
        assert!(ids.contains(&real.as_str()), "{ids:?}");
        assert!(!ids.contains(&orphan.as_str()), "{ids:?}");

        store.delete(&real).await.expect("cleanup session");
        store
            .conn
            .execute(
                "DELETE FROM session_metadata WHERE agent_id = ?1",
                params![orphan],
            )
            .await
            .expect("cleanup orphan");
    }

    #[tokio::test]
    async fn personal_changes_baseline_tells_absent_session_from_absent_baseline() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let store = crate::session::store();

        let absent = format!("session_absent_{}", crate::generate_id());
        assert_eq!(store.personal_changes_baseline(&absent).await, None);

        let session = seed_conversation().await;
        store
            .batch_append(&session, &[ChatMessage::user("hi")])
            .await
            .expect("seed session");
        assert_eq!(
            store.personal_changes_baseline(&session).await,
            Some(None),
            "session row exists without a baseline"
        );

        store
            .update_personal_changes(&session, "{}")
            .await
            .expect("record baseline");
        assert_eq!(
            store.personal_changes_baseline(&session).await,
            Some(Some("{}".to_string()))
        );
        store.delete(&session).await.expect("cleanup session");
    }
}
