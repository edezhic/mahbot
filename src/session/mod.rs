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

/// Token threshold for summarization: provider-reported input + output of the last call
/// (`session_metadata.token_length`). `None` disables this trigger only.
pub(crate) const SUMMARIZATION_THRESHOLD: u64 = 200_000;

/// Image-accumulation trigger: DISTINCT `data:image/*` markers in user messages.
pub(crate) const SUMMARIZATION_IMAGE_COUNT: usize = 20;

/// Mid-run token threshold: a run whose session context is strictly above this compacts and
/// continues instead of letting the context grow without bound.
pub(crate) const MIDRUN_SUMMARIZATION_THRESHOLD: u64 = 700_000;

/// Latest user / assistant messages kept per side after compaction.
const RETENTION_PER_SIDE: usize = 3;

/// Recent messages a mid-run compaction keeps, widened to complete tool rounds.
const MIDRUN_RETENTION_MESSAGES: usize = 20;

/// Which retention window a compaction keeps: everything from the turn's start (turn-boundary
/// compaction) or the recent complete tool rounds (mid-run compaction).
pub(crate) enum SummaryRetention {
    TurnStart(usize),
    MidRun,
}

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

/// Latest [`RETENTION_PER_SIDE`] user and assistant messages, merged chronologically, plus
/// everything from `keep_from` on — where the in-flight turn starts.
#[must_use]
fn select_retention_window(history: &[ChatMessage], keep_from: usize) -> Vec<ChatMessage> {
    let mut users: Vec<(usize, &ChatMessage)> = Vec::new();
    let mut assistants: Vec<(usize, &ChatMessage)> = Vec::new();
    for (idx, msg) in history.iter().enumerate().rev() {
        match msg.role {
            ChatRole::User if users.len() < RETENTION_PER_SIDE => users.push((idx, msg)),
            ChatRole::Assistant
                if !is_tool_call_frame(msg) && assistants.len() < RETENTION_PER_SIDE =>
            {
                assistants.push((idx, msg));
            }
            _ => {}
        }
        if users.len() == RETENTION_PER_SIDE && assistants.len() == RETENTION_PER_SIDE {
            break;
        }
    }
    let mut selected: Vec<(usize, &ChatMessage)> = users.into_iter().chain(assistants).collect();
    selected.extend((keep_from.min(history.len())..history.len()).map(|idx| (idx, &history[idx])));
    selected.sort_by_key(|(idx, _)| *idx);
    selected.dedup_by_key(|(idx, _)| *idx);
    selected.into_iter().map(|(_, m)| m.clone()).collect()
}

/// The tail a mid-run compaction keeps: the last [`MIDRUN_RETENTION_MESSAGES`] messages after the
/// system block, widened backwards to the assistant tool-call frame of any included tool result so
/// tool-call/result pairing stays valid, plus every frame whose `message_id` is among the
/// conversation's running rows (the current turn).
#[must_use]
fn select_midrun_retention_window(
    history: &[ChatMessage],
    running_ids: &[i64],
) -> Vec<ChatMessage> {
    let tail_start = history
        .iter()
        .rposition(|msg| msg.role == ChatRole::System)
        .map_or(0, |idx| idx + 1);
    let mut start = history
        .len()
        .saturating_sub(MIDRUN_RETENTION_MESSAGES)
        .max(tail_start);
    // Never cut between a tool result (or its injected image) and the frame it answers.
    while start > tail_start
        && (history[start].role == ChatRole::Tool
            || history[start]
                .content
                .starts_with(crate::util::INJECTED_IMAGE_TAG))
    {
        start -= 1;
    }

    let mut retained_indices: Vec<usize> = Vec::new();
    for (idx, msg) in history[tail_start..start].iter().enumerate() {
        let idx = tail_start + idx;
        if msg.role != ChatRole::User {
            continue;
        }
        if msg.message_id.is_some_and(|id| running_ids.contains(&id)) {
            retained_indices.push(idx);
        }
    }
    retained_indices.sort_unstable();
    retained_indices.dedup();
    let mut retained: Vec<ChatMessage> = retained_indices
        .into_iter()
        .map(|idx| history[idx].clone())
        .collect();
    retained.extend_from_slice(&history[start..]);
    retained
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

    /// Delete every message from zero-based `index` on.
    pub(crate) async fn truncate_from(&self, agent_id: &str, index: usize) -> Result<usize> {
        let offset = i64::try_from(index).context("session index exceeds i64")?;
        let removed = self
            .conn
            .execute(
                "DELETE FROM sessions WHERE agent_id = ?1 AND id >= \
                 (SELECT id FROM sessions WHERE agent_id = ?1 ORDER BY id ASC LIMIT 1 OFFSET ?2)",
                params![agent_id, offset],
            )
            .await
            .context("truncate session rows")?;
        Ok(usize::try_from(removed).unwrap_or(0))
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
        tracing::info!(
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

    /// Record the conversation's provider; returns whether the row took it.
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

    /// Read the personal-changes baseline; `Some(None)` when the row exists with no baseline.
    pub(crate) async fn personal_changes_baseline(&self, agent_id: &str) -> Option<Option<String>> {
        let rows = self
            .conn
            .query(
                "SELECT baseline FROM session_personal_changes WHERE agent_id = ?1",
                params![agent_id],
            )
            .await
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
                let before = tx
                    .execute(
                        &format!(
                            "UPDATE session_metadata SET {} = ?1 WHERE agent_id = ?2",
                            column.as_str()
                        ),
                        params![value.clone(), agent_id.as_str()],
                    )
                    .await?;
                if before > 0 {
                    return Ok(true);
                }
                let now = db::now();
                tx.execute(
                    &format!(
                        "INSERT INTO session_metadata (agent_id, last_activity, {}) \
                         VALUES (?1, ?2, ?3) ON CONFLICT(agent_id) DO NOTHING",
                        column.as_str()
                    ),
                    params![agent_id.as_str(), now.as_str(), value],
                )
                .await?;
                Ok(false)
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
pub async fn clear_conversation(agent_id: &str) -> anyhow::Result<String> {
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
    Ok(
        "Session cleared — the conversation stays open and the next message starts a new session."
            .to_string(),
    )
}

/// The `/clear` entry point by user: resolves the account's Assistant conversation and clears it.
pub async fn clear_session(user_name: &str) -> anyhow::Result<String> {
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

    fn user_with_message_id(message_id: i64, content: &str) -> ChatMessage {
        ChatMessage {
            role: ChatRole::User,
            content: content.to_string(),
            message_id: Some(message_id),
        }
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

    #[test]
    fn retention_window_keeps_the_latest_three_per_side_and_the_in_flight_turn() {
        let mut history = vec![ChatMessage::system("system")];
        for i in 0..5 {
            history.push(ChatMessage::user(format!("u{i}")));
            history.push(ChatMessage::assistant(format!("a{i}")));
        }
        history.push(tool_frame("call_tail"));
        let keep_from = history.len();
        history.push(ChatMessage::user("new turn"));
        let retained = select_retention_window(&history, keep_from);
        let contents: Vec<&str> = retained.iter().map(|m| m.content.as_str()).collect();
        assert_eq!(
            contents,
            ["a2", "u3", "a3", "u4", "a4", "new turn"],
            "latest three per side (including the in-flight turn) plus the turn itself"
        );

        // An overlapping `keep_from` must not duplicate a retained frame.
        let retained = select_retention_window(&history, 7);
        assert_eq!(
            retained.len(),
            7,
            "the tool frame from `keep_from` is kept once"
        );
        assert_eq!(
            retained.iter().filter(|m| m.content == "u4").count(),
            1,
            "a frame selected by both rules is kept once"
        );
        assert_eq!(retained.iter().filter(|m| m.content == "a4").count(), 1);
        assert_eq!(
            retained.last().map(|m| m.content.as_str()),
            Some("new turn")
        );
    }

    #[test]
    fn midrun_retention_keeps_recent_complete_tool_rounds_without_system_blocks() {
        let mut history = vec![ChatMessage::system("context"), ChatMessage::user("task")];
        for i in 0..20 {
            history.push(tool_frame(&format!("call_{i}")));
            history.push(ChatMessage::tool_result(&format!("call_{i}"), "result"));
        }
        let retained = select_midrun_retention_window(&history, &[]);
        assert!(!retained.iter().any(|m| m.role == ChatRole::System));
        assert!(
            is_tool_call_frame(&retained[0]),
            "the tail starts at the tool-call frame, never at an orphan tool result"
        );
        assert_eq!(retained.len(), MIDRUN_RETENTION_MESSAGES);
    }

    #[test]
    fn midrun_retention_pulls_in_the_frame_when_the_cut_lands_on_a_result() {
        let mut history = vec![ChatMessage::system("context"), ChatMessage::user("task")];
        for i in 0..7 {
            history.push(tool_frame(&format!("call_{i}")));
            let results = if i == 6 { 4 } else { 3 };
            for j in 0..results {
                history.push(ChatMessage::tool_result(&format!("call_{i}_{j}"), "result"));
            }
        }
        let cut = history.len() - MIDRUN_RETENTION_MESSAGES;
        assert_eq!(
            history[cut].role,
            ChatRole::Tool,
            "fixture must land the cut on a tool result"
        );
        let retained = select_midrun_retention_window(&history, &[]);
        assert!(
            is_tool_call_frame(&retained[0]),
            "cutting inside a frame's results must pull its assistant frame back in"
        );
        assert_eq!(retained.len(), MIDRUN_RETENTION_MESSAGES + 1);
    }

    #[test]
    fn midrun_retention_keeps_the_running_message_rows() {
        let mut history = vec![
            ChatMessage::system("context"),
            user_with_message_id(10, "implement the feature"),
            user_with_message_id(11, "a comment arrived mid-turn"),
            user_with_message_id(12, "old unbound user row"),
        ];
        for i in 0..30 {
            history.push(tool_frame(&format!("call_{i}")));
            history.push(ChatMessage::tool_result(&format!("call_{i}"), "result"));
        }
        let retained = select_midrun_retention_window(&history, &[11]);
        let contents: Vec<&str> = retained.iter().map(|m| m.content.as_str()).collect();
        assert_eq!(contents[0], "a comment arrived mid-turn");
        assert!(
            !contents.contains(&"old unbound user row"),
            "an unbound user row is dropped with the rest of the history"
        );
        assert!(
            !contents.contains(&"implement the feature"),
            "a frame whose row is no longer running is dropped too"
        );
        assert!(is_tool_call_frame(&retained[1]));
    }

    #[test]
    fn midrun_retention_keeps_short_histories_and_skips_the_system_block() {
        let history = vec![
            ChatMessage::system("context"),
            ChatMessage::user("task"),
            ChatMessage::assistant("answer"),
        ];
        let retained = select_midrun_retention_window(&history, &[]);
        assert_eq!(
            retained.iter().map(|m| m.role).collect::<Vec<_>>(),
            vec![ChatRole::User, ChatRole::Assistant]
        );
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

        let reply = crate::session::clear_conversation(&agent_id)
            .await
            .expect("clear");
        assert!(reply.contains("cleared"), "{reply}");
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

    #[test]
    fn retention_window_with_keep_from_at_the_end_keeps_only_the_tail() {
        let history = vec![
            ChatMessage::system("system"),
            ChatMessage::user("u1"),
            ChatMessage::assistant("a1"),
            ChatMessage::user("u2"),
            ChatMessage::assistant("a2"),
        ];
        let retained = select_retention_window(&history, history.len());
        let contents: Vec<&str> = retained.iter().map(|m| m.content.as_str()).collect();
        assert_eq!(
            contents,
            ["u1", "a1", "u2", "a2"],
            "the latest three per side, no extra turn"
        );
    }

    #[test]
    fn midrun_retention_keeps_every_running_frame_in_history_order() {
        let mut history = vec![
            ChatMessage::system("context"),
            user_with_message_id(21, "first running"),
            user_with_message_id(22, "second running"),
        ];
        for i in 0..25 {
            history.push(tool_frame(&format!("call_{i}")));
            history.push(ChatMessage::tool_result(&format!("call_{i}"), "result"));
        }
        let retained = select_midrun_retention_window(&history, &[21, 22]);
        let contents: Vec<&str> = retained.iter().map(|m| m.content.as_str()).collect();
        assert_eq!(contents[0], "first running");
        assert_eq!(contents[1], "second running");
        assert!(is_tool_call_frame(&retained[2]));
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
}
