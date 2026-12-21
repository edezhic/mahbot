//! Session persistence — Turso-backed store + native history decoding, plus the live transcript
//! snapshot ([`transcript`]) the GUI reads (unpersisted tail included).

mod activity;
mod compaction_dump;
pub(crate) mod control_token_strip;
pub mod dead_session;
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
use chrono::{DateTime, Duration as ChronoDuration, Utc};

// Summarization lives in `crate::Agent::summarize` so its parameters match the work loop's.

/// Token threshold for summarization: provider-reported input + output of the last call
/// (`session_metadata.token_length`). `None` disables this trigger only. 200,000 fits the 250K–1M
/// windows models ship with.
pub(crate) const SUMMARIZATION_THRESHOLD: u64 = 200_000;

/// Image-accumulation trigger: DISTINCT `data:image/*` markers in user messages, `>=` because
/// images are a hard floor on context quality however they are tokenized.
///
/// Request cap ([`image_cap`]): pictures ONE REQUEST may carry, by OCCURRENCE — 20 is well below
/// the only limit ever observed (30). Both count a prefix-gate superset, so never undercount.
pub(crate) const SUMMARIZATION_IMAGE_COUNT: usize = 20;

/// Mid-run token threshold: a run whose session context (the same provider-reported
/// `input_tokens + output_tokens` gauge as [`SUMMARIZATION_THRESHOLD`]) is strictly above this
/// compacts and continues instead of letting the context grow without bound.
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
/// `Some([])` (present-but-empty) differs from `None` (not a frame, decode failure); retention,
/// dangling-tail detection and settling read it.
pub(crate) fn decoded_tool_calls(msg: &ChatMessage) -> Option<Vec<ToolCall>> {
    match decode_native_history_message(msg) {
        Some(DecodedNativeHistoryMessage::Assistant { tool_calls, .. }) => tool_calls,
        _ => None,
    }
}

/// Tool-call frames are tool traffic — never counted toward the retention window.
fn is_tool_call_frame(msg: &ChatMessage) -> bool {
    decoded_tool_calls(msg).is_some()
}

/// Native assistant tool-call frame with at least one call — the dead-session poller's
/// dangling-tail signal.
fn is_dangling_tool_call_frame(role: ChatRole, content: &str) -> bool {
    decoded_tool_calls(&ChatMessage {
        role,
        content: content.to_string(),
        turn_id: None,
        pending_job_id: None,
        round_job_id: None,
        note: false,
    })
    .is_some_and(|calls| !calls.is_empty())
}

/// Latest [`RETENTION_PER_SIDE`] user and assistant messages, merged chronologically, plus
/// everything from `keep_from` on — where the in-flight turn starts, so nothing it carries is
/// summarised before it is read. The newest user message is always included, so callers must not
/// re-append it.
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
/// tool-call/result pairing stays valid, plus the current turn's envelope-bound user rows — durable
/// turn identity and pending-envelope bindings live there, and delivery settlement and recovery
/// query by them. A mid-run turn has no turn start to keep — the whole turn is the work being
/// summarised — so the recent tail is the state the agent resumes from.
#[must_use]
fn select_midrun_retention_window(history: &[ChatMessage]) -> Vec<ChatMessage> {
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
    let current_turn = history
        .iter()
        .rev()
        .filter(|msg| msg.role == ChatRole::User)
        .find_map(|msg| msg.turn_id.as_deref());
    if let Some(turn) = current_turn {
        let mut first_user = None;
        for (idx, msg) in history[tail_start..start].iter().enumerate() {
            if msg.role != ChatRole::User || msg.turn_id.as_deref() != Some(turn) {
                continue;
            }
            let idx = tail_start + idx;
            first_user.get_or_insert(idx);
            if msg.pending_job_id.is_some() || msg.round_job_id.is_some() {
                retained_indices.push(idx);
            }
        }
        if let Some(first) = first_user
            && !retained_indices.contains(&first)
        {
            retained_indices.push(first);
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

crate::define_store! {
    pub(crate) static SESSIONS: SessionStore,
    expect = "SESSIONS not initialized — call init_all_stores() first",
}

crate::columns! {
    SESSION_MESSAGE_COLUMNS [SM] {
        ROLE           => "role",
        CONTENT        => "content",
        TURN_ID        => "turn_id",
        PENDING_JOB_ID => "pending_job_id",
        ROUND_JOB_ID   => "round_job_id",
        NOTE           => "note",
    }
}

// Session list metadata (11-column SELECT). Counts come from the denormalized metadata column, NOT
// a JOIN over `sessions`: the list re-reads on every runtime tick. Maintained in the same
// transaction as message writes (`insert_messages_in_transaction`), never backfilled —
// pre-metadata sessions default to 0.
crate::columns! {
    SESSION_LIST_COLUMNS [SL] {
        AGENT_ID          => "sm.agent_id",
        LAST_ACTIVITY     => "sm.last_activity",
        MESSAGE_COUNT     => "sm.message_count",
        TOKEN_LENGTH      => "sm.token_length",
        ROLE              => "sm.role",
        USER_NAME         => "sm.user_name",
        WORKSPACE_NAME    => "sm.workspace_name",
        CUSTOM_ROLE       => "l.name",
        CUSTOM_IDENTIFIER => "l.identifier",
        LAUNCH_ROLE       => "l.role",
        LAUNCH_STOPPED    => "sm.launch_stopped",
    }
}

#[derive(Debug, Clone)]
pub(crate) struct SessionMetadata {
    pub agent_id: String,
    pub last_activity: DateTime<Utc>,
    pub message_count: usize,
    /// Real provider-reported session length (input + output of the last call); never backfilled.
    pub token_length: Option<u64>,
    /// Session context columns; `None` for transient/background sessions.
    pub role: Option<String>,
    pub user_name: Option<String>,
    pub workspace_name: Option<String>,
    /// The custom role this session belongs to, read through its launch pointer; `None` for a
    /// worker branch, whose branch name is in `custom_identifier`.
    pub custom_role: Option<String>,
    /// The named branch this continuable session continues, when named — a custom role's
    /// identifier, or a worker branch's name, read through its launch pointer.
    pub custom_identifier: Option<String>,
    /// Whether the launch was stopped before it produced anything.
    pub launch_stopped: bool,
}

/// Context stored alongside a session so the dead-session recovery poller can rebuild an
/// [`AgentJob`](crate::agent::message_router::AgentJob) without parsing the agent ID. Written on
/// every non-empty turn for all roles.
/// `session_metadata.role` is the **agent role**, not `sessions.role`'s **message role**.
#[derive(Debug, Clone)]
pub(crate) struct SessionContext {
    pub channel: String,
    pub user_name: String,
    pub workspace_name: String,
    /// Agent role (`"engineer"`, …).
    pub role: String,
}

/// What a note addressed to a conversation that is not running needs to become its next turn: the
/// folder, role, account and channel it last ran with.
#[derive(Debug, Clone)]
pub(crate) struct NoteContext {
    pub workspace_name: String,
    pub role: crate::Role,
    pub user_name: String,
    pub channel: String,
}

impl NoteContext {
    /// The turn a note starts for a conversation that has never run, so a note to a workspace's
    /// Manager or to an Assistant is not refused before its first turn. The address is the whole
    /// record there is; every other family needs the row [`SessionStore::note_context`] reads.
    pub(crate) fn of(agent_id: &str) -> Option<Self> {
        use crate::address::AgentAddress;
        let (workspace_name, role, user_name) = match AgentAddress::parse(agent_id)? {
            AgentAddress::Manager { workspace } => {
                let user = crate::users::personal_user_name(&workspace)
                    .unwrap_or(crate::users::ADMIN_USER_NAME)
                    .to_string();
                (workspace, crate::Role::Manager, user)
            }
            AgentAddress::Assistant { user } => (
                crate::users::personal_workspace_name(&user),
                crate::Role::Assistant,
                user,
            ),
            _ => return None,
        };
        Some(Self {
            workspace_name,
            role,
            user_name,
            channel: "gui".to_string(),
        })
    }
}

#[expect(clippy::too_many_arguments)]
fn session_metadata_from_row(
    agent_id: &str,
    activity_str: &str,
    count: i64,
    token_length: Option<i64>,
    role: Option<String>,
    user_name: Option<String>,
    workspace_name: Option<String>,
    launch_role: Option<&str>,
    launch_name: Option<String>,
    custom_identifier: Option<String>,
    launch_stopped: Option<String>,
) -> Result<SessionMetadata> {
    let custom_role = (launch_role == Some(crate::Role::Custom.as_str()))
        .then_some(launch_name)
        .flatten();
    let last_activity = db::parse_utc_timestamp(activity_str).with_context(|| {
        format!("invalid last_activity {activity_str:?} for session {agent_id}")
    })?;
    Ok(SessionMetadata {
        agent_id: agent_id.to_string(),
        last_activity,
        message_count: usize::try_from(count).unwrap_or(0),
        token_length: token_length.and_then(|t| u64::try_from(t).ok()),
        role,
        user_name,
        workspace_name,
        custom_role,
        custom_identifier,
        launch_stopped: launch_stopped.is_some_and(|flag| flag == "1"),
    })
}

/// Row insert shared by the append and settle paths.
const INSERT_SESSION_ROW: &str = "INSERT INTO sessions \
     (agent_id, role, content, created_at, turn_id, pending_job_id, round_job_id, note) \
     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)";

/// The session metadata a message batch writes in the SAME transaction as its rows.
#[derive(Clone, Copy, Default)]
struct BatchMetadata<'a> {
    context: Option<(&'a str, &'a str, &'a str, &'a str)>,
    launch_id: Option<&'a str>,
    block_len: Option<usize>,
    /// Clear the recorded provider length in this same transaction.
    clear_token_length: bool,
    /// The version of the leading context block this batch wrote, when it wrote one.
    context_version: Option<i64>,
}

impl<'a> BatchMetadata<'a> {
    /// A batch that also writes the session's describing columns.
    const fn context(
        channel: &'a str,
        user_name: &'a str,
        workspace_name: &'a str,
        role: &'a str,
    ) -> Self {
        Self {
            context: Some((channel, user_name, workspace_name, role)),
            launch_id: None,
            block_len: None,
            clear_token_length: false,
            context_version: None,
        }
    }

    /// The launch this turn's messages belong to, written atomically with the session row.
    const fn launch_id(self, launch_id: Option<&'a str>) -> Self {
        Self { launch_id, ..self }
    }

    /// The length of the leading context block this same batch wrote.
    const fn block_len(self, len: Option<usize>) -> Self {
        Self {
            block_len: len,
            ..self
        }
    }

    /// The version of the leading context block this same batch wrote.
    const fn context_version(self, version: Option<i64>) -> Self {
        Self {
            context_version: version,
            ..self
        }
    }
}

/// Insert messages into `sessions` and upsert `session_metadata` in an existing transaction.
/// `meta.context` set means the describing columns are written atomically with the messages,
/// closing the atomicity gap of separate context writes. `replace` picks the count semantics:
/// `false` increments by the batch, `true` SETs it — an increment would double-count the
/// compaction path.
async fn insert_messages_in_transaction(
    tx: &TxGuard<'_>,
    agent_id: &str,
    messages: &[ChatMessage],
    meta: BatchMetadata<'_>,
    replace: bool,
) -> Result<()> {
    let now = db::now();
    for msg in messages {
        tx.execute(
            INSERT_SESSION_ROW,
            params![
                agent_id,
                msg.role.to_string(),
                msg.content.clone(),
                now.clone(),
                msg.turn_id.clone(),
                msg.pending_job_id.clone(),
                msg.round_job_id.clone(),
                i64::from(msg.note)
            ],
        )
        .await?;
    }
    // Message count = the number of `sessions` rows for this agent.
    let count = i64::try_from(messages.len()).context("message batch exceeds i64")?;
    match meta.context {
        Some((channel, user_name, workspace_name, role)) => {
            let message_clause = counter_clause(MetadataColumn::MessageCount, 3, replace);
            let launch_value = meta
                .launch_id
                .map_or(Value::Null, |id| Value::Text(id.to_string()));
            tx.upsert_row(
                &format!(
                    "UPDATE session_metadata SET last_activity = ?2, channel = ?4, \
                     user_name = ?5, workspace_name = ?6, role = ?7, \
                     launch_id = COALESCE(?8, launch_id), {message_clause} \
                     WHERE agent_id = ?1"
                ),
                || {
                    params![
                        agent_id,
                        now.as_str(),
                        count,
                        channel,
                        user_name,
                        workspace_name,
                        role,
                        launch_value.clone(),
                    ]
                },
                "INSERT INTO session_metadata (agent_id, last_activity, message_count, \
                 channel, user_name, workspace_name, role, launch_id) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8) \
                 ON CONFLICT(agent_id) DO NOTHING",
                params![
                    agent_id,
                    now.as_str(),
                    count,
                    channel,
                    user_name,
                    workspace_name,
                    role,
                    launch_value.clone(),
                ],
            )
            .await?;
        }
        None => upsert_message_count(tx, agent_id, count, &now, replace).await?,
    }
    // A batch that wrote the leading context block records its length in the SAME transaction.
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
    // A batch that wrote the leading context block records its version in the SAME transaction.
    if let Some(version) = meta.context_version {
        set_metadata_value_in_tx(
            tx,
            agent_id,
            MetadataColumn::ContextVersion,
            Value::Integer(version),
        )
        .await?;
    }
    // A compaction rewrite clears the recorded provider length in the SAME transaction: a leftover
    // would re-fire compaction.
    if meta.clear_token_length {
        set_metadata_value_in_tx(tx, agent_id, MetadataColumn::TokenLength, Value::Null).await?;
    }
    Ok(())
}

/// One `session_metadata` counter's SET fragment: `replace` overwrites instead of adding.
fn counter_clause(column: MetadataColumn, param: usize, replace: bool) -> String {
    let col = column.as_str();
    if replace {
        format!("{col} = ?{param}")
    } else {
        format!("{col} = {col} + ?{param}")
    }
}

/// The `session_metadata.launch_stopped` marker value: `"1"` when stopped, `"0"` when cleared.
fn launch_stopped_value(stopped: bool) -> Value {
    Value::Text(if stopped { "1" } else { "0" }.into())
}

/// Upsert one `session_metadata` column in a caller-owned transaction.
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

/// Upsert the `session_metadata` message count in a caller-owned transaction: `last_activity` is
/// stamped, the count added on append/settle or overwritten on rewrite.
async fn upsert_message_count(
    tx: &TxGuard<'_>,
    agent_id: &str,
    messages: i64,
    now: &str,
    replace: bool,
) -> Result<()> {
    let message_clause = counter_clause(MetadataColumn::MessageCount, 3, replace);
    tx.upsert_row(
        &format!(
            "UPDATE session_metadata SET last_activity = ?2, {message_clause} WHERE agent_id = ?1"
        ),
        || params![agent_id, now, messages],
        "INSERT INTO session_metadata (agent_id, last_activity, message_count) \
         VALUES (?1, ?2, ?3) \
         ON CONFLICT(agent_id) DO NOTHING",
        params![agent_id, now, messages],
    )
    .await?;
    Ok(())
}

/// Execute a `query_map`, warning on failure and skipping unparseable rows; empty [`Vec`] on error.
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
                tracing::warn!(error = %e, agent_id, "{warn_context}: row decode failed, skipping");
                None
            }
        })
        .collect()
}

/// The session-list SQL with an optional `WHERE` fragment, shared by both list readers.
fn sessions_list_sql(where_clause: &str) -> String {
    format!(
        "SELECT {SESSION_LIST_COLUMNS} \
         FROM session_metadata sm \
         LEFT JOIN launches l ON l.id = sm.launch_id \
         {where_clause} \
         ORDER BY sm.last_activity DESC",
    )
}

/// The session-transcript SQL for one agent, oldest first — shared by both reads.
fn session_messages_sql() -> String {
    format!("SELECT {SESSION_MESSAGE_COLUMNS} FROM sessions WHERE agent_id = ?1 ORDER BY id ASC")
}

/// Decode one [`SESSION_LIST_COLUMNS`] row — shared by the infallible and checked list readers.
fn session_metadata_row(row: &Row) -> Result<SessionMetadata> {
    let launch_role = row.get::<Option<String>>(COL_SL_LAUNCH_ROLE)?;
    session_metadata_from_row(
        &row.get::<String>(COL_SL_AGENT_ID)?,
        &row.get::<String>(COL_SL_LAST_ACTIVITY)?,
        row.get::<i64>(COL_SL_MESSAGE_COUNT)?,
        row.get::<Option<i64>>(COL_SL_TOKEN_LENGTH)?,
        row.get::<Option<String>>(COL_SL_ROLE)?,
        row.get::<Option<String>>(COL_SL_USER_NAME)?,
        row.get::<Option<String>>(COL_SL_WORKSPACE_NAME)?,
        launch_role.as_deref(),
        row.get::<Option<String>>(COL_SL_CUSTOM_ROLE)?,
        row.get::<Option<String>>(COL_SL_CUSTOM_IDENTIFIER)?,
        row.get::<Option<String>>(COL_SL_LAUNCH_STOPPED)?,
    )
}

/// Decode one [`SESSION_MESSAGE_COLUMNS`] row into a [`ChatMessage`] — shared by both reads.
fn session_message_from_row(row: &Row) -> Result<ChatMessage> {
    Ok(ChatMessage {
        role: row
            .get::<String>(COL_SM_ROLE)?
            .parse::<ChatRole>()
            .map_err(|e| anyhow!(e))?,
        content: row.get(COL_SM_CONTENT)?,
        turn_id: row.get(COL_SM_TURN_ID)?,
        pending_job_id: row.get(COL_SM_PENDING_JOB_ID)?,
        round_job_id: row.get(COL_SM_ROUND_JOB_ID)?,
        note: row.get::<i64>(COL_SM_NOTE)? != 0,
    })
}

/// A `session_metadata` column the helpers may target; the closed enum keeps `format!` safe.
#[derive(Clone, Copy)]
enum MetadataColumn {
    ActiveModels,
    UserActivity,
    TokenLength,
    SleepEnded,
    LaunchStopped,
    WorkspaceName,
    ContextBlockLen,
    ContextVersion,
    MessageCount,
}

impl MetadataColumn {
    fn as_str(self) -> &'static str {
        match self {
            Self::ActiveModels => "active_models",
            Self::UserActivity => "user_activity",
            Self::TokenLength => "token_length",
            Self::SleepEnded => "sleep_ended",
            Self::LaunchStopped => "launch_stopped",
            Self::WorkspaceName => "workspace_name",
            Self::ContextBlockLen => "context_block_len",
            Self::ContextVersion => "context_version",
            Self::MessageCount => "message_count",
        }
    }
}

/// A user row's envelope binding in a turn: a pending envelope id, or a stage round's marker
/// (`round_job_id`, which names a phase job and not a `pending_jobs` row).
#[derive(Debug, Clone)]
pub(crate) struct TurnEnvelope {
    pub id: String,
    pub note: bool,
    pub pending: bool,
}

/// One row of the final post-frame sequence; the caller replays it verbatim into memory.
#[derive(Debug, Clone)]
pub(crate) struct SettledRow {
    pub role: String,
    pub content: String,
    pub created_at: String,
    pub turn_id: Option<String>,
    pub pending_job_id: Option<String>,
    pub round_job_id: Option<String>,
    pub note: bool,
}

/// Build the final post-frame session-row sequence for a settle: results must appear in FRAME CALL
/// ORDER (provider validity), so captured rows are keyed by `tool_call_id`, each frame call id
/// takes the new result else the captured row, then the `follow_up` rows. The only production
/// caller runs before `append_turn_message`, so the dangling frame is always the session tail.
fn build_settle_sequence(
    captured: &[SettledRow],
    frame_calls: &[crate::ToolCall],
    results: &[(String, String)],
    follow_up: &[ChatMessage],
    now: &str,
) -> Result<Vec<SettledRow>> {
    let mut captured_by_call_id: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    for (i, row) in captured.iter().enumerate() {
        if row.role == "tool"
            && let Ok(payload) = serde_json::from_str::<crate::ToolResultPayload>(&row.content)
        {
            captured_by_call_id.insert(payload.tool_call_id, i);
        }
    }

    let new_results: std::collections::HashMap<&str, &str> = results
        .iter()
        .map(|(id, content)| (id.as_str(), content.as_str()))
        .collect();

    let mut sequence = Vec::new();
    let turn_id = captured
        .iter()
        .find_map(|row| row.turn_id.clone())
        .or_else(|| follow_up.iter().find_map(|msg| msg.turn_id.clone()));
    for call in frame_calls {
        if let Some(content) = new_results.get(call.id.as_str()) {
            let payload = crate::ToolResultPayload {
                tool_call_id: call.id.clone(),
                content: (*content).to_string(),
            };
            sequence.push(SettledRow {
                role: "tool".to_string(),
                content: serde_json::to_string(&payload)?,
                created_at: now.to_string(),
                turn_id: turn_id.clone(),
                pending_job_id: None,
                round_job_id: None,
                note: false,
            });
        } else if let Some(&i) = captured_by_call_id.get(&call.id) {
            sequence.push(captured[i].clone());
        }
    }
    for msg in follow_up {
        sequence.push(SettledRow {
            role: msg.role.to_string(),
            content: msg.content.clone(),
            created_at: now.to_string(),
            turn_id: msg.turn_id.clone(),
            pending_job_id: msg.pending_job_id.clone(),
            round_job_id: msg.round_job_id.clone(),
            note: msg.note,
        });
    }
    Ok(sequence)
}

impl SessionStore {
    pub(crate) async fn load(&self, agent_id: &str) -> Vec<ChatMessage> {
        query_map_collect(
            &self.conn,
            &session_messages_sql(),
            params![agent_id],
            session_message_from_row,
            "load session",
            Some(agent_id),
        )
        .await
    }

    /// Strict [`Self::load`]: a query error or the first undecodable row is an `Err`, because the
    /// Sessions transcript must render a failed read as a failure.
    pub(crate) async fn load_checked(&self, agent_id: &str) -> Result<Vec<ChatMessage>> {
        self.conn
            .query_map_strict(
                &session_messages_sql(),
                params![agent_id],
                session_message_from_row,
            )
            .await
    }

    /// Resume dispatch rule: true when the agent has a non-empty message row; avoids materializing
    /// a history past 200k tokens.
    pub(crate) async fn has_content(&self, agent_id: &str) -> bool {
        self.conn
            .query_optional(
                "SELECT 1 FROM sessions WHERE agent_id = ?1 AND length(content) > 0 LIMIT 1",
                params![agent_id],
                |_| Ok::<(), anyhow::Error>(()),
            )
            .await
            .ok()
            .flatten()
            .is_some()
    }

    /// Whether the round identified by `job_id` has persisted its task message and has not answered
    /// it yet: the task row carries the job's id as its round binding. The message's stored text is
    /// not compared — a stage's re-derived task can differ while the round is still the same turn,
    /// and a previous round's unanswered row does not match a new job id. A row written before the
    /// binding existed is adopted here. A read error says the task is not known persisted, so the
    /// stage appends it rather than running without it.
    pub(crate) async fn round_task_persisted(&self, agent_id: &str, job_id: &str) -> bool {
        let bound = match self.bound_round_task(agent_id, job_id).await {
            Ok(Some(task)) => Some(task),
            Ok(None) => match adopt_legacy_round_task(&self.conn, agent_id, job_id).await {
                Ok(task) => task,
                Err(e) => {
                    tracing::warn!(
                        agent_id,
                        job_id,
                        error = %e,
                        "Failed to adopt a legacy stage round's task — appending it"
                    );
                    None
                }
            },
            Err(e) => {
                tracing::warn!(
                    agent_id,
                    job_id,
                    error = %e,
                    "Failed to read a stage round's task — appending it"
                );
                None
            }
        };
        let Some((message_id, turn_id)) = bound else {
            return false;
        };
        match self.turn_final_answer(agent_id, message_id, &turn_id).await {
            Ok(None) => true,
            Ok(Some(_)) => false,
            Err(e) => {
                tracing::warn!(agent_id, job_id, error = %e, "Failed to read a stage round's answer — appending its task");
                false
            }
        }
    }

    /// The task row bound to `job_id`, giving a pre-turn-id row its turn id so the turn can be
    /// read.
    async fn bound_round_task(
        &self,
        agent_id: &str,
        job_id: &str,
    ) -> Result<Option<(i64, String)>> {
        let row = self
            .conn
            .query_optional(
                "SELECT id, turn_id FROM sessions WHERE agent_id = ?1 AND role = 'user' \
                 AND round_job_id = ?2 ORDER BY id DESC LIMIT 1",
                params![agent_id, job_id],
                |row| Ok::<_, anyhow::Error>((row.get::<i64>(0)?, row.get::<Option<String>>(1)?)),
            )
            .await
            .context("read a stage round's task")?;
        match row {
            Some((id, Some(turn_id))) => Ok(Some((id, turn_id))),
            Some((id, None)) => {
                let turn_id = crate::generate_id();
                self.conn
                    .execute(
                        "UPDATE sessions SET turn_id = ?2 WHERE id = ?1",
                        params![id, turn_id.as_str()],
                    )
                    .await
                    .context("give a pre-turn-id stage task its turn")?;
                Ok(Some((id, turn_id)))
            }
            None => Ok(None),
        }
    }

    /// `created_at` of the last assistant message row — the dangling tool-call frame whenever one
    /// exists, since a frame is persisted BEFORE its calls run. `None` with no assistant row.
    pub(crate) async fn last_assistant_created_at(&self, agent_id: &str) -> Result<Option<String>> {
        self.conn
            .query_optional(
                "SELECT created_at FROM sessions \
                 WHERE agent_id = ?1 AND role = 'assistant' ORDER BY id DESC LIMIT 1",
                params![agent_id],
                |row| row.get::<String>(0),
            )
            .await
            .context("read the session's last assistant timestamp")
    }

    async fn append_messages(
        &self,
        agent_id: &str,
        messages: &[ChatMessage],
        replace: bool,
        meta: BatchMetadata<'_>,
    ) -> Result<()> {
        let tx = self.conn.begin_tx().await?;
        if replace {
            tx.execute(
                "DELETE FROM sessions WHERE agent_id = ?1",
                params![agent_id],
            )
            .await?;
        }
        insert_messages_in_transaction(&tx, agent_id, messages, meta, replace).await?;
        tx.commit().await?;
        Ok(())
    }

    async fn batch_append(&self, agent_id: &str, messages: &[ChatMessage]) -> Result<()> {
        self.append_messages(agent_id, messages, false, BatchMetadata::default())
            .await
    }

    /// Like [`batch_append`], but writes `meta` in the same transaction as the messages.
    async fn batch_append_with_context(
        &self,
        agent_id: &str,
        messages: &[ChatMessage],
        meta: BatchMetadata<'_>,
    ) -> Result<()> {
        self.append_messages(agent_id, messages, false, meta).await
    }

    /// Rewrite the whole history, recording the leading context block's length in the same
    /// transaction when this rewrite wrote the block. `clear_token_length` is set by compaction.
    async fn replace_messages(
        &self,
        agent_id: &str,
        messages: &[ChatMessage],
        block_len: Option<usize>,
        clear_token_length: bool,
        context_version: Option<i64>,
    ) -> Result<()> {
        self.append_messages(
            agent_id,
            messages,
            true,
            BatchMetadata {
                context: None,
                launch_id: None,
                block_len,
                clear_token_length,
                context_version,
            },
        )
        .await
    }

    /// Rewrite the content of the history row at `index` — the durable half of the history repairs
    /// ([`crate::session::image_strip`], [`crate::session::control_token_strip`]). Positional,
    /// because `history[..persisted_len]` mirrors the rows contiguously in `id` order. Errors when
    /// no row sits at `index`; exact only while no concurrent `truncate_from` lands.
    pub(crate) async fn rewrite_message_at(
        &self,
        agent_id: &str,
        index: usize,
        content: &str,
    ) -> Result<()> {
        let offset = i64::try_from(index).context("message index does not fit in i64")?;
        let tx = self.conn.begin_tx().await?;
        let changed = tx
            .execute(
                "UPDATE sessions SET content = ?1 WHERE agent_id = ?2 AND id = (
                    SELECT id FROM sessions WHERE agent_id = ?2 ORDER BY id ASC LIMIT 1 OFFSET ?3
                )",
                params![content, agent_id, offset],
            )
            .await?;
        tx.commit().await?;
        if changed == 0 {
            anyhow::bail!("no message row at index {index} to rewrite for agent {agent_id}");
        }
        Ok(())
    }

    /// Test-only wrapper: begin a transaction, run the tx-core settle, commit. Production uses
    /// [`Self::settle_tool_results_tx`].
    #[cfg(test)]
    pub(crate) async fn settle_tool_results(
        &self,
        agent_id: &str,
        results: &[(String, String)],
        follow_up: &[ChatMessage],
    ) -> Result<Vec<SettledRow>> {
        let tx = self.conn.begin_tx().await?;
        let rows = self
            .settle_tool_results_tx(&tx, agent_id, results, follow_up)
            .await?;
        tx.commit().await?;
        Ok(rows)
    }

    /// Settle (re-)persisted tool results after the session's last tool-call frame, in one
    /// transaction: rows following the frame are captured and deleted, the new results inserted at
    /// the frame boundary in frame call order, then the follow-up rows. `message_count` grows by
    /// `results.len() + follow_up.len()`, exact only because a committed call is never pending.
    /// Returns the post-frame sequence to mirror in memory.
    pub(crate) async fn settle_tool_results_tx(
        &self,
        tx: &TxGuard<'_>,
        agent_id: &str,
        results: &[(String, String)],
        follow_up: &[ChatMessage],
    ) -> Result<Vec<SettledRow>> {
        // Scan assistant rows carrying the tool-call marker newest-first and pick the FIRST that
        // structurally decodes as a frame; content comes in the same scan.
        let candidates: Vec<(i64, String)> = tx
            .query(
                "SELECT id, content FROM sessions \
                 WHERE agent_id = ?1 AND role = 'assistant' AND content LIKE '%\"tool_calls\"%' \
                 ORDER BY id DESC",
                params![agent_id],
            )
            .await
            .context("find tool-call frame candidates")?
            .into_iter()
            .map(|r| Result::<_, turso::Error>::Ok((r.get::<i64>(0)?, r.get::<String>(1)?)))
            .collect::<Result<Vec<_>, _>>()
            .context("decode tool-call frame candidate rows")?;

        let mut frame: Option<(i64, Vec<ToolCall>)> = None;
        for (id, content) in candidates {
            let msg = ChatMessage {
                role: ChatRole::Assistant,
                content,
                turn_id: None,
                pending_job_id: None,
                round_job_id: None,
                note: false,
            };
            if let Some(calls) = decoded_tool_calls(&msg) {
                // Frame call order is the provider-valid result order.
                frame = Some((id, calls));
                break;
            }
        }
        let Some((frame_row_id, frame_calls)) = frame else {
            tracing::warn!(
                agent_id,
                "settle_tool_results: no tool-call frame found — no-op"
            );
            return Ok(Vec::new());
        };

        let captured: Vec<SettledRow> = tx
            // Raw indices: `created_at` is not part of SESSION_MESSAGE_COLUMNS.
            .query_map_strict(
                "SELECT role, content, created_at, turn_id, pending_job_id, round_job_id, note \
                 FROM sessions WHERE agent_id = ?1 AND id > ?2 ORDER BY id",
                params![agent_id, frame_row_id],
                |row| {
                    Ok::<_, anyhow::Error>(SettledRow {
                        role: row.get(0)?,
                        content: row.get(1)?,
                        created_at: row.get(2)?,
                        turn_id: row.get(3)?,
                        pending_job_id: row.get(4)?,
                        round_job_id: row.get(5)?,
                        note: row.get::<i64>(6)? != 0,
                    })
                },
            )
            .await
            .context("capture rows after tool-call frame")?;

        // Delete the rows after the frame (the frame stays); the sequence below replaces them.
        tx.execute(
            "DELETE FROM sessions WHERE agent_id = ?1 AND id > ?2",
            params![agent_id, frame_row_id],
        )
        .await
        .context("delete rows after tool-call frame")?;

        let now = db::now();
        let sequence = build_settle_sequence(&captured, &frame_calls, results, follow_up, &now)?;
        for row in &sequence {
            tx.execute(
                INSERT_SESSION_ROW,
                params![
                    agent_id,
                    row.role.clone(),
                    row.content.clone(),
                    row.created_at.clone(),
                    row.turn_id.clone(),
                    row.pending_job_id.clone(),
                    row.round_job_id.clone(),
                    i64::from(row.note)
                ],
            )
            .await
            .context("insert settled session row")?;
        }

        // Counts: captured rows net to zero; results and follow-ups add their lengths.
        let count = i64::try_from(results.len() + follow_up.len())
            .context("settle result count exceeds i64")?;
        upsert_message_count(tx, agent_id, count, &now, false)
            .await
            .context("bump settle count")?;

        Ok(sequence)
    }

    pub(crate) async fn delete(&self, agent_id: &str) -> Result<bool> {
        // The single-conversation deletion path (`/clear`, the Sessions page, the maintainer's
        // self-cleanup, a discarded pipeline session). Read the recorded folder first: the folder's
        // search engine, the computer tool's session and the conversation's in-memory memories are
        // released below, and the two bulk purges in this module release the same things.
        let workspace = self.session_workspace_name(agent_id).await;
        let tx = self.conn.begin_tx().await?;
        let deleted = tx
            .execute(
                "DELETE FROM sessions WHERE agent_id = ?1",
                params![agent_id],
            )
            .await?;
        tx.execute(
            "DELETE FROM session_metadata WHERE agent_id = ?1",
            params![agent_id],
        )
        .await?;
        tx.commit().await?;
        crate::tools::computer::end_session(agent_id);
        crate::agent::message_router::forget_announced_media_failures(agent_id);
        crate::session::unreadable::forget(agent_id);
        if deleted > 0
            && let Some(workspace) = workspace
        {
            crate::workspace_index::release_path_named_engine(&workspace);
        }
        Ok(deleted > 0)
    }

    /// Delete the `index`-th message row (0-based in `id` order) and every later row: the Sessions
    /// page's manual truncate. Inclusive; an index past the end deletes nothing.
    ///
    /// Deliberately unguarded: a cut can leave an in-flight round committing tool results without
    /// their frame row, and a tail the poller treats as resumable. `token_length` is left stale,
    /// re-established on next use.
    pub(crate) async fn truncate_from(&self, agent_id: &str, index: usize) -> Result<usize> {
        let offset = i64::try_from(index).context("truncate index exceeds i64")?;
        let tx = self.conn.begin_tx().await?;
        let tail = "id >= (SELECT id FROM sessions WHERE agent_id = ?1 \
                    ORDER BY id ASC LIMIT 1 OFFSET ?2)";
        let deleted = tx
            .execute(
                &format!("DELETE FROM sessions WHERE agent_id = ?1 AND {tail}"),
                params![agent_id, offset],
            )
            .await?;
        if deleted > 0 {
            let removed = i64::try_from(deleted).context("removed row count exceeds i64")?;
            tx.execute(
                "UPDATE session_metadata SET message_count = MAX(message_count - ?2, 0) \
                 WHERE agent_id = ?1",
                params![agent_id, removed],
            )
            .await?;
        }
        let removed = usize::try_from(deleted).context("removed row count exceeds usize")?;
        tx.commit().await?;
        Ok(removed)
    }

    /// The full session list, infallible by contract. Test-only.
    #[cfg(test)]
    pub(crate) async fn list_sessions_with_metadata(&self) -> Vec<SessionMetadata> {
        query_map_collect(
            &self.conn,
            &sessions_list_sql(""),
            (),
            session_metadata_row,
            "list sessions",
            None,
        )
        .await
    }

    /// The strict full session list: a query error or the first undecodable row is an `Err`.
    pub(crate) async fn list_sessions_with_metadata_checked(&self) -> Result<Vec<SessionMetadata>> {
        self.conn
            .query_map_strict(&sessions_list_sql(""), (), session_metadata_row)
            .await
    }

    /// Like [`Self::list_sessions_with_metadata_checked`], but excludes sessions whose `agent_id`
    /// starts with any of the given prefixes (`"manager_"`, `"ticket_"`, …) via parameterised
    /// `NOT LIKE ?N` placeholders — no string interpolation into SQL. A chain-step session is
    /// always listed through its pending envelope (`keep_agent_ids`) — so a one-off role's transient
    /// `rolerun_` conversation would not lose its chain entirely.
    ///
    /// Strict, unlike the plain list: the dead-session poller prunes its records against this list,
    /// so a failed read must not look like "no sessions".
    pub(crate) async fn list_sessions_with_metadata_excluding(
        &self,
        exclude_prefixes: &[&str],
        keep_agent_ids: &[String],
    ) -> Result<Vec<SessionMetadata>> {
        if exclude_prefixes.is_empty() {
            return self.list_sessions_with_metadata_checked().await;
        }

        let excluded = exclude_prefixes
            .iter()
            .enumerate()
            .map(|(i, _)| format!("sm.agent_id NOT LIKE ?{}", i + 1))
            .collect::<Vec<_>>()
            .join(" AND ");

        let mut params: Vec<db::Value> = exclude_prefixes
            .iter()
            .map(|p| db::Value::Text(format!("{p}%")))
            .collect();
        let kept = if keep_agent_ids.is_empty() {
            String::new()
        } else {
            let first = params.len() + 1;
            let placeholders: Vec<String> = (0..keep_agent_ids.len())
                .map(|offset| format!("?{}", first + offset))
                .collect();
            params.extend(keep_agent_ids.iter().cloned().map(db::Value::Text));
            format!(" OR sm.agent_id IN ({})", placeholders.join(", "))
        };

        self.conn
            .query_map_strict(
                &sessions_list_sql(&format!("WHERE ({excluded}){kept}")),
                params,
                session_metadata_row,
            )
            .await
    }

    /// Role and raw content of the last message row, for the dangling-frame check.
    pub(crate) async fn get_last_message_tail(&self, agent_id: &str) -> Option<(ChatRole, String)> {
        let rows = self
            .conn
            .query(
                &format!(
                    "SELECT {SESSION_MESSAGE_COLUMNS} FROM sessions \
                     WHERE agent_id = ?1 ORDER BY id DESC LIMIT 1"
                ),
                params![agent_id],
            )
            .await
            .ok()?;
        rows.first().and_then(|row| {
            let role_str: String = row.get(COL_SM_ROLE).ok()?;
            let content: String = row.get(COL_SM_CONTENT).ok()?;
            Some((role_str.parse::<ChatRole>().ok()?, content))
        })
    }

    /// The bare answer text a persisted assistant row holds: a native replay payload yields its
    /// `content` without reasoning, a tool-call frame is not an answer (`None`), plain text is
    /// itself.
    pub(crate) fn assistant_answer_text(role: ChatRole, content: &str) -> Option<String> {
        if role != ChatRole::Assistant {
            return None;
        }
        let message = ChatMessage {
            role,
            content: content.to_string(),
            turn_id: None,
            pending_job_id: None,
            round_job_id: None,
            note: false,
        };
        match decode_native_history_message(&message) {
            Some(DecodedNativeHistoryMessage::Assistant {
                content,
                tool_calls,
                ..
            }) => {
                if tool_calls.is_some_and(|calls| !calls.is_empty()) {
                    None
                } else {
                    Some(content.unwrap_or_default())
                }
            }
            Some(DecodedNativeHistoryMessage::ToolResult { .. }) => None,
            None => Some(content.to_string()),
        }
    }

    /// Append a pending mid-turn note into the interrupted turn it belongs to, so the resumed
    /// owning turn sees it and settles its record with the turn's answer.
    pub(crate) async fn append_note_to_turn(
        &self,
        agent_id: &str,
        turn_id: &str,
        pending_job_id: &str,
        content: &str,
    ) -> Result<()> {
        let mut message = user_msg_with_ts(content, None);
        message.turn_id = Some(turn_id.to_string());
        message.pending_job_id = Some(pending_job_id.to_string());
        message.round_job_id = None;
        message.note = true;
        self.append_messages(agent_id, &[message], false, BatchMetadata::default())
            .await
    }

    /// The final answer of `turn_id` after `message_id`: the turn's last row must be an assistant
    /// answer (not a tool-call frame, and not followed by another row of the turn, which is an
    /// intermediate answer the turn continued past).
    async fn turn_final_answer(
        &self,
        agent_id: &str,
        message_id: i64,
        turn_id: &str,
    ) -> Result<Option<String>> {
        let rows = self
            .conn
            .query(
                "SELECT role, content FROM sessions \
                 WHERE agent_id = ?1 AND turn_id = ?2 AND id > ?3 ORDER BY id DESC LIMIT 1",
                params![agent_id, turn_id, message_id],
            )
            .await
            .context("read a turn's final answer")?;
        let Some(row) = rows.first() else {
            return Ok(None);
        };
        let role: String = row.get(0)?;
        let Ok(role) = role.parse::<ChatRole>() else {
            return Ok(None);
        };
        let content: String = row.get(1)?;
        Ok(Self::assistant_answer_text(role, &content))
    }

    /// The persisted final answer of the turn the pending launch `pending_job_id` started, when
    /// that turn finalized before the process died. Both the launch message and the answer are
    /// found by identity — the message by its pending-job binding, the answer by the turn that
    /// message opened — never by content or arrival time, so a note mid-turn is not a boundary and
    /// two identical launches never bind to each other's answer. A re-delivered launch keeps the
    /// same binding, so the newest occurrence decides: its turn's final answer, or `None` while
    /// that turn has not produced one.
    pub(crate) async fn completed_answer_for(
        &self,
        agent_id: &str,
        pending_job_id: &str,
    ) -> Result<Option<String>> {
        let Some((message_id, turn_id)) =
            self.latest_bound_message(agent_id, pending_job_id).await?
        else {
            return Ok(None);
        };
        self.turn_final_answer(agent_id, message_id, &turn_id).await
    }

    /// The newest user row bound to `pending_job_id` (as a pending envelope or a round marker)
    /// that carries a turn id: its row id and turn.
    async fn latest_bound_message(
        &self,
        agent_id: &str,
        pending_job_id: &str,
    ) -> Result<Option<(i64, String)>> {
        let rows = self
            .conn
            .query(
                "SELECT id, turn_id FROM sessions \
                 WHERE agent_id = ?1 AND role = 'user' \
                   AND (pending_job_id = ?2 OR round_job_id = ?2) \
                 ORDER BY id DESC",
                params![agent_id, pending_job_id],
            )
            .await
            .context("find a launch message in its conversation")?;
        for row in &rows {
            let message_id: i64 = row.get(0)?;
            if let Some(turn_id) = row.get::<Option<String>>(1)? {
                return Ok(Some((message_id, turn_id)));
            }
        }
        Ok(None)
    }

    /// Every envelope binding in the turn of `pending_job_id`'s latest message, in row order.
    pub(crate) async fn turn_envelopes(
        &self,
        agent_id: &str,
        pending_job_id: &str,
    ) -> Result<Vec<TurnEnvelope>> {
        let Some((_, turn_id)) = self.latest_bound_message(agent_id, pending_job_id).await? else {
            return Ok(Vec::new());
        };
        turn_pending_rows(&self.conn, agent_id, &turn_id).await
    }

    /// Every pending-envelope id whose launch message shares the turn of `pending_job_id`'s latest
    /// message — the launches one answer answers. Stage round markers (`round_job_id`) are phase
    /// jobs, not pending envelopes, and are excluded.
    pub(crate) async fn pending_job_ids_in_turn(
        &self,
        agent_id: &str,
        pending_job_id: &str,
    ) -> Result<Vec<String>> {
        let mut ids = Vec::new();
        for envelope in self.turn_envelopes(agent_id, pending_job_id).await? {
            if envelope.pending && !ids.contains(&envelope.id) {
                ids.push(envelope.id);
            }
        }
        Ok(ids)
    }

    pub(crate) async fn get_session_context(
        &self,
        agent_id: &str,
    ) -> anyhow::Result<Option<SessionContext>> {
        let rows = self
            .conn
            .query(
                "SELECT channel, user_name, workspace_name, role FROM session_metadata \
                 WHERE agent_id = ?1",
                params![agent_id],
            )
            .await
            .context("read a conversation's metadata")?;
        let Some(row) = rows.first() else {
            return Ok(None);
        };
        let (Some(channel), Some(user_name), Some(workspace_name), Some(role)) = (
            row.get::<Option<String>>(0)?,
            row.get::<Option<String>>(1)?,
            row.get::<Option<String>>(2)?,
            row.get::<Option<String>>(3)?,
        ) else {
            return Ok(None);
        };
        Ok(Some(SessionContext {
            channel,
            user_name,
            workspace_name,
            role,
        }))
    }

    /// Upsert one `session_metadata` column; `last_activity` is stamped only when the row is
    /// created.
    async fn set_metadata_value(
        &self,
        agent_id: &str,
        column: MetadataColumn,
        value: Value,
    ) -> Result<()> {
        let tx = self.conn.begin_tx().await?;
        set_metadata_value_in_tx(&tx, agent_id, column, value).await?;
        tx.commit().await?;
        Ok(())
    }

    /// One `agent_id`-keyed read with the three-way contract — `None` a missing row, `Some(None)` a
    /// row without the value — failing open: a read error reads as `None`.
    async fn read_optional_row<X>(
        &self,
        sql: &str,
        agent_id: &str,
        warn_context: &str,
        map: impl FnOnce(&Row) -> std::result::Result<Option<X>, ::turso::Error> + Send + 'static,
    ) -> Option<Option<X>>
    where
        X: Send + 'static,
    {
        match self.conn.query_optional(sql, params![agent_id], map).await {
            Ok(value) => value,
            Err(e) => {
                tracing::warn!(agent_id = %agent_id, error = %e, "{warn_context}");
                None
            }
        }
    }

    /// Read one `session_metadata` column via `map`; `None` on a missing row, NULL, or a failed
    /// read.
    async fn get_metadata_value<X>(
        &self,
        agent_id: &str,
        column: MetadataColumn,
        warn_context: &str,
        map: impl FnOnce(&Row) -> std::result::Result<Option<X>, ::turso::Error> + Send + 'static,
    ) -> Option<X>
    where
        X: Send + 'static,
    {
        let sql = format!(
            "SELECT {} FROM session_metadata WHERE agent_id = ?1",
            column.as_str()
        );
        self.read_optional_row(&sql, agent_id, warn_context, map)
            .await
            .flatten()
    }

    /// Persist the `<active-models-opts>` snapshot for mid-session change detection.
    async fn set_active_models(&self, agent_id: &str, snapshot: Option<&str>) -> Result<()> {
        self.set_metadata_value(agent_id, MetadataColumn::ActiveModels, snapshot.into())
            .await
    }

    /// Read the last persisted `<active-models-opts>` snapshot; `None` when no baseline exists.
    async fn get_active_models(&self, agent_id: &str) -> Option<String> {
        self.get_metadata_value(
            agent_id,
            MetadataColumn::ActiveModels,
            "Failed to read active-models snapshot",
            |row| row.get::<Option<String>>(0),
        )
        .await
    }

    /// The provider this conversation holds, with the model it was chosen for.
    ///
    /// Both columns are read by ONE query because the pair is the unit: half of it must not reach a
    /// selection that would treat a stale provider as current. Fail open: a read error reads as
    /// "no provider", which selects again on this run.
    pub(crate) async fn get_provider(
        &self,
        agent_id: &str,
    ) -> Option<crate::providers::selection::StoredProvider> {
        self.read_optional_row(
            "SELECT provider, provider_model FROM session_metadata WHERE agent_id = ?1",
            agent_id,
            "Failed to read the session's provider",
            |row| {
                let provider = row.get::<Option<String>>(0)?;
                let model = row.get::<Option<String>>(1)?;
                Ok(provider.zip(model).map(|(provider, model)| {
                    crate::providers::selection::StoredProvider { model, provider }
                }))
            },
        )
        .await
        .flatten()
    }

    /// Record (or clear, with `None`) the conversation's provider, returning whether the write
    /// matched a `session_metadata` row — `false` means the caller writes again once the session
    /// has one. Deliberately an UPDATE, never an upsert, which would create a row for a session
    /// with no history yet and read as a conversation.
    pub(crate) async fn set_provider(
        &self,
        agent_id: &str,
        stored: Option<&crate::providers::selection::StoredProvider>,
    ) -> Result<bool> {
        let (provider, model) = match stored {
            Some(stored) => (
                Value::Text(stored.provider.clone()),
                Value::Text(stored.model.clone()),
            ),
            None => (Value::Null, Value::Null),
        };
        let matched = self
            .conn
            .execute(
                "UPDATE session_metadata SET provider = ?1, provider_model = ?2 WHERE agent_id = ?3",
                params![provider, model, agent_id],
            )
            .await
            .context("Failed to record the session's provider")?;
        Ok(matched > 0)
    }

    /// Record the user-activity state the admin Assistant was last shown.
    pub(crate) async fn set_user_activity(&self, agent_id: &str, location: &str) -> Result<()> {
        self.set_metadata_value(agent_id, MetadataColumn::UserActivity, location.into())
            .await
    }

    /// The user-activity state the admin Assistant was last shown; `None` when none is recorded.
    pub(crate) async fn user_activity(&self, agent_id: &str) -> Option<String> {
        self.get_metadata_value(
            agent_id,
            MetadataColumn::UserActivity,
            "Failed to read the user-activity reference",
            |row| row.get::<Option<String>>(0),
        )
        .await
    }

    /// Persist the personal-workspace change baseline (relative path → size/mtime/digest) for the
    /// Assistant's session.
    ///
    /// It lives in its own table, a child of the session's `session_metadata` row (`ON DELETE
    /// CASCADE`), so a bookkeeping update of that row no longer rewrites it. Update first, insert
    /// only when there is no baseline yet, and the engine rejects an insert whose session row is
    /// gone.
    pub(crate) async fn update_personal_changes(&self, agent_id: &str, state: &str) -> Result<()> {
        let tx = self.conn.begin_tx().await?;
        tx.upsert_row(
            "UPDATE session_personal_changes SET baseline = ?1 WHERE agent_id = ?2",
            || params![state, agent_id],
            "INSERT INTO session_personal_changes (agent_id, baseline) VALUES (?1, ?2) \
             ON CONFLICT(agent_id) DO NOTHING",
            params![agent_id, state],
        )
        .await?;
        tx.commit().await?;
        Ok(())
    }

    /// Read the personal-workspace change baseline (relative path → size/mtime/digest).
    ///
    /// `None` means no session row at all, so a refresh must not walk the folder. `Some(None)` is a
    /// row without a baseline yet and `Some(Some(…))` a stored one; both mean "no block to render".
    pub(crate) async fn personal_changes_baseline(&self, agent_id: &str) -> Option<Option<String>> {
        self.read_optional_row(
            "SELECT spc.baseline FROM session_metadata sm \
             LEFT JOIN session_personal_changes spc ON spc.agent_id = sm.agent_id \
             WHERE sm.agent_id = ?1",
            agent_id,
            "Failed to read personal-changes baseline",
            |row| row.get::<Option<String>>(0),
        )
        .await
    }

    /// Persist the real provider-reported session length; `None` clears it. Never backfilled.
    /// Upserts so a missing metadata row still records it.
    pub(crate) async fn set_token_length(
        &self,
        agent_id: &str,
        token_length: Option<u64>,
    ) -> Result<()> {
        // turso binds integers as i64.
        let bound: Option<i64> = token_length.map(i64::try_from).transpose()?;
        self.set_metadata_value(agent_id, MetadataColumn::TokenLength, bound.into())
            .await
    }

    /// The last persisted provider-reported session length.
    async fn get_token_length(&self, agent_id: &str) -> Option<u64> {
        self.get_metadata_value(
            agent_id,
            MetadataColumn::TokenLength,
            "Failed to read session token length",
            |row| {
                row.get::<Option<i64>>(0)
                    .map(|opt| opt.and_then(|v| u64::try_from(v).ok()))
            },
        )
        .await
    }

    /// Persist the sleep-ended marker (`"1"`) or clear it (`"0"`); the dead-session poller excludes
    /// such turn-ends.
    pub(crate) async fn set_sleep_ended(&self, agent_id: &str, ended: bool) -> Result<()> {
        let flag = if ended { "1" } else { "0" };
        self.set_metadata_value(
            agent_id,
            MetadataColumn::SleepEnded,
            db::Value::Text(flag.into()),
        )
        .await
    }

    /// Whether the session's last turn ended via the `sleep` tool.
    pub(crate) async fn get_sleep_ended(&self, agent_id: &str) -> bool {
        self.get_metadata_value(
            agent_id,
            MetadataColumn::SleepEnded,
            "Failed to read sleep-ended flag",
            |row| row.get::<Option<String>>(0),
        )
        .await
        .is_some_and(|flag| flag == "1")
    }

    /// Persist the launch-stopped marker (`"1"`) or clear it (`"0"`). Update-only: stopping a
    /// pending-only branch must not create a context-less session row that shows up as empty.
    pub(crate) async fn set_launch_stopped(&self, agent_id: &str, stopped: bool) -> Result<()> {
        self.conn
            .execute(
                "UPDATE session_metadata SET launch_stopped = ?1 WHERE agent_id = ?2",
                params![launch_stopped_value(stopped), agent_id],
            )
            .await
            .with_context(|| format!("record launch-stopped mark for {agent_id}"))?;
        Ok(())
    }

    /// The launch-stopped marker inside a caller-owned transaction, so abandoning a branch's
    /// launches and marking it stopped commit together or not at all. Update-only like
    /// [`Self::set_launch_stopped`].
    pub(crate) async fn set_launch_stopped_in_tx(tx: &TxGuard<'_>, agent_id: &str) -> Result<()> {
        tx.execute(
            "UPDATE session_metadata SET launch_stopped = ?1 WHERE agent_id = ?2",
            params![launch_stopped_value(true), agent_id],
        )
        .await
        .with_context(|| format!("record launch-stopped mark for {agent_id}"))?;
        Ok(())
    }

    /// Whether a conversation still exists. A read fault is an error, never "gone" — a caller that
    /// would delete durable work on absence must tell them apart.
    pub(crate) async fn session_exists(&self, agent_id: &str) -> anyhow::Result<bool> {
        let row = self
            .conn
            .query_optional(
                "SELECT 1 FROM session_metadata WHERE agent_id = ?1",
                db::params![agent_id],
                |row| row.get::<Option<i64>>(0),
            )
            .await
            .context("read whether a session still exists")?;
        Ok(row.is_some())
    }

    /// Claim `identifier` for a worker branch, reporting whether it was free. The one atomic step a
    /// generated name needs: a custom role's branch of the same spelling is checked and this
    /// family's row is inserted inside one transaction, so with the single writer connection no
    /// branch of either family can appear between the two.
    pub(crate) async fn claim_worker_branch(&self, identifier: &str) -> Result<bool> {
        let tx = self.conn.begin_tx().await?;
        // The prefix ends in `_`, which LIKE reads as a wildcard, so the match is deliberately
        // loose: the parse below is what decides whether a row is a custom role's branch.
        let taken = tx
            .query(
                "SELECT agent_id FROM session_metadata WHERE agent_id LIKE ?1",
                params![format!("{}%", crate::address::CUSTOM_ROLE_AGENT_ID_PREFIX)],
            )
            .await
            .context("read the custom roles' branch names")?
            .iter()
            .filter_map(|row| row.get::<String>(0).ok())
            .any(|id| {
                crate::address::AgentAddress::parse(&id)
                    .is_some_and(|address| address.branch_identifier() == Some(identifier))
            });
        if taken {
            tx.rollback().await.context("end a branch name claim")?;
            return Ok(false);
        }
        let inserted = tx
            .execute(
                "INSERT INTO session_metadata (agent_id, last_activity, message_count) VALUES (?1, ?2, 0) ON CONFLICT(agent_id) DO NOTHING",
                params![crate::address::AgentAddress::worker_branch(identifier).id(), db::now()],
            )
            .await
            .context("claim a generated branch name")?;
        tx.commit().await.context("commit a branch name claim")?;
        Ok(inserted > 0)
    }

    /// Give back a claimed name whose launch never happened: a row with no message in it is the
    /// claim itself, not a conversation, so deleting it frees the name and keeps it off the session
    /// list. A conversation that has run is never touched.
    pub(crate) async fn release_branch_claim(&self, agent_id: &str) -> Result<()> {
        self.conn
            .execute(
                "DELETE FROM session_metadata WHERE agent_id = ?1 AND message_count = 0",
                params![agent_id],
            )
            .await
            .context("release a claimed branch name")?;
        Ok(())
    }

    pub(crate) async fn get_launch_stopped(&self, agent_id: &str) -> bool {
        self.get_metadata_value(
            agent_id,
            MetadataColumn::LaunchStopped,
            "Failed to read launch-stopped flag",
            |row| row.get::<Option<String>>(0),
        )
        .await
        .is_some_and(|flag| flag == "1")
    }

    /// The workspace address recorded for a session, if any; best-effort, a failed read returns
    /// `None`.
    pub(crate) async fn session_workspace_name(&self, agent_id: &str) -> Option<String> {
        self.get_metadata_value(
            agent_id,
            MetadataColumn::WorkspaceName,
            "Failed to read the session's recorded workspace name",
            |row| row.get::<Option<String>>(0),
        )
        .await
    }

    /// What a note addressed to a conversation that is not running needs to become its next turn:
    /// the folder and role it last ran with. `None` when the row records neither.
    pub(crate) async fn note_context(&self, agent_id: &str) -> Option<NoteContext> {
        let rows = self
            .conn
            .query(
                "SELECT workspace_name, role, user_name, channel FROM session_metadata \
                 WHERE agent_id = ?1",
                params![agent_id],
            )
            .await
            .ok()?;
        let row = rows.first()?;
        Some(NoteContext {
            workspace_name: row.get::<Option<String>>(0).ok().flatten()?,
            role: row
                .get::<Option<String>>(1)
                .ok()
                .flatten()?
                .parse::<crate::Role>()
                .ok()?,
            user_name: row
                .get::<Option<String>>(2)
                .ok()
                .flatten()
                .unwrap_or_default(),
            channel: row
                .get::<Option<String>>(3)
                .ok()
                .flatten()
                .unwrap_or_default(),
        })
    }

    /// The leading context block length recorded for a launch session — what was WRITTEN when the
    /// block was cached.
    pub(crate) async fn context_block_len(&self, agent_id: &str) -> Option<usize> {
        self.get_metadata_value(
            agent_id,
            MetadataColumn::ContextBlockLen,
            "Failed to read the session's recorded context-block length",
            |row| row.get::<Option<i64>>(0),
        )
        .await
        .and_then(|len| usize::try_from(len).ok())
    }

    /// The version of the cached leading context block, with the three-way row contract: `None`
    /// when no metadata row exists or the read failed, `Some(None)` for a legacy row without one,
    /// `Some(Some(version))` for a recorded version.
    pub(crate) async fn context_version(&self, agent_id: &str) -> Option<Option<i64>> {
        self.read_optional_row(
            "SELECT context_version FROM session_metadata WHERE agent_id = ?1",
            agent_id,
            "Failed to read the session's context version",
            |row| row.get::<Option<i64>>(0),
        )
        .await
    }

    /// Every custom role's NAMED branch conversation — `role_{name}:{identifier}` — read through the
    /// address parser so a role's own conversation (`role_{name}`, no identifier) is never one.
    async fn role_branch_conversations(&self) -> Result<Vec<String>> {
        let rows = self
            .conn
            .query(
                "SELECT agent_id FROM session_metadata WHERE agent_id LIKE ?1",
                params![format!("{}%", crate::address::CUSTOM_ROLE_AGENT_ID_PREFIX)],
            )
            .await?;
        let mut ids = Vec::with_capacity(rows.len());
        for row in &rows {
            let agent_id: String = row.get(0)?;
            if crate::address::AgentAddress::parse(&agent_id)
                .is_some_and(|address| address.branch_identifier().is_some())
            {
                ids.push(agent_id);
            }
        }
        Ok(ids)
    }

    /// The conversation a custom role's named branch `identifier` is, when exactly one role's branch
    /// holds it: two roles spelling one identifier are never guessed between.
    pub(crate) async fn branch_named(&self, identifier: &str) -> Result<Option<String>> {
        let mut matching = self
            .role_branch_conversations()
            .await?
            .into_iter()
            .filter(|id| {
                crate::address::AgentAddress::parse(id)
                    .is_some_and(|address| address.branch_identifier() == Some(identifier))
            });
        match (matching.next(), matching.next()) {
            (Some(id), None) => Ok(Some(id)),
            _ => Ok(None),
        }
    }
}

/// A turn's user rows' envelope bindings in row order: each pending-envelope id, or a stage round
/// marker (`round_job_id`) when no pending envelope is bound. A row persisted before the note mark
/// existed is still recognised by its note frame; only the frame's prefix is read, so a large
/// message body is never loaded just to classify it.
pub(crate) async fn turn_pending_rows(
    conn: &crate::db::Connection,
    agent_id: &str,
    turn_id: &str,
) -> Result<Vec<TurnEnvelope>> {
    let rows = conn
        .query(
            "SELECT pending_job_id, round_job_id, note, substr(content, 1, length(?3)) \
             FROM sessions WHERE agent_id = ?1 AND role = 'user' AND turn_id = ?2 \
               AND (pending_job_id IS NOT NULL OR round_job_id IS NOT NULL) ORDER BY id",
            params![agent_id, turn_id, crate::agent::note_frame_prefix()],
        )
        .await
        .context("read a turn's envelope bindings")?;
    let mut envelopes = Vec::with_capacity(rows.len());
    for row in &rows {
        let pending_id: Option<String> = row.get(0)?;
        let round_id: Option<String> = row.get(1)?;
        let note = row.get::<i64>(2)? != 0 || crate::agent::is_note_content(&row.get::<String>(3)?);
        match (pending_id, round_id) {
            (Some(id), _) => envelopes.push(TurnEnvelope {
                id,
                note,
                pending: true,
            }),
            (None, Some(id)) => envelopes.push(TurnEnvelope {
                id,
                note,
                pending: false,
            }),
            (None, None) => {}
        }
    }
    Ok(envelopes)
}

/// The newest turn's id and its user rows' envelope bindings, in row order. Used to attach a
/// pending mid-turn note to the interrupted turn it belongs to.
pub(crate) async fn newest_turn_pending_ids(
    conn: &crate::db::Connection,
    agent_id: &str,
) -> Result<(Option<String>, Vec<TurnEnvelope>)> {
    let turn_id: Option<String> = conn
        .query_optional(
            "SELECT turn_id FROM sessions WHERE agent_id = ?1 AND role = 'user' \
             AND turn_id IS NOT NULL ORDER BY id DESC LIMIT 1",
            params![agent_id],
            |row| row.get::<Option<String>>(0),
        )
        .await
        .context("read a conversation's newest turn")?
        .flatten();
    let Some(turn_id) = turn_id else {
        return Ok((None, Vec::new()));
    };
    let ids = turn_pending_rows(conn, agent_id, &turn_id).await?;
    Ok((Some(turn_id), ids))
}

/// Adopt a stage task row written before `sessions.round_job_id` existed: the newest turn's first
/// user row is the task when it carries no envelope binding, no note mark, and was written after
/// the phase job started. The row is stamped with `job_id` (and given a turn id when it predates
/// turn identities) so the round resumes instead of appending its task again. `None` when the job
/// has no legacy task row or its turn already answered.
pub(crate) async fn adopt_legacy_round_task(
    conn: &crate::db::Connection,
    agent_id: &str,
    job_id: &str,
) -> anyhow::Result<Option<(i64, String)>> {
    let Some(job_created) = conn
        .query_optional(
            "SELECT created_at FROM jobs WHERE id = ?1",
            params![job_id],
            |row| row.get::<String>(0),
        )
        .await
        .context("read a stage job's creation time")?
    else {
        return Ok(None);
    };
    let newest_turn: Option<String> = conn
        .query_optional(
            "SELECT turn_id FROM sessions WHERE agent_id = ?1 AND role = 'user' \
             AND turn_id IS NOT NULL ORDER BY id DESC LIMIT 1",
            params![agent_id],
            |row| row.get::<String>(0),
        )
        .await
        .context("read a stage session's newest turn")?;
    let candidate = if let Some(turn_id) = newest_turn.as_deref() {
        conn.query_optional(
            "SELECT id, turn_id, pending_job_id, round_job_id, note, created_at FROM sessions \
             WHERE agent_id = ?1 AND role = 'user' AND turn_id = ?2 \
             ORDER BY id ASC LIMIT 1",
            params![agent_id, turn_id],
            stage_task_row,
        )
        .await
        .context("read a stage turn's task row")?
    } else {
        let last_answer = last_final_answer_id(conn, agent_id).await?;
        conn.query_optional(
            "SELECT id, turn_id, pending_job_id, round_job_id, note, created_at FROM sessions \
             WHERE agent_id = ?1 AND role = 'user' AND id > ?2 \
               AND pending_job_id IS NULL AND round_job_id IS NULL AND note = 0 \
             ORDER BY id ASC LIMIT 1",
            params![agent_id, last_answer],
            stage_task_row,
        )
        .await
        .context("read a stage session's task row")?
    };
    let Some((id, row_turn_id, pending_job_id, round_job_id, note, created_at)) = candidate else {
        return Ok(None);
    };
    if pending_job_id.is_some() || round_job_id.is_some() || note != 0 {
        return Ok(None);
    }
    if !at_or_after(&created_at, &job_created) {
        return Ok(None);
    }
    let turn_id = row_turn_id.unwrap_or_else(crate::generate_id);
    let last = conn
        .query_optional(
            "SELECT role, content FROM sessions \
             WHERE agent_id = ?1 AND turn_id = ?2 AND id > ?3 ORDER BY id DESC LIMIT 1",
            params![agent_id, turn_id.as_str(), id],
            |row| Ok::<_, anyhow::Error>((row.get::<String>(0)?, row.get::<String>(1)?)),
        )
        .await
        .context("read a stage turn's last row")?;
    if last.is_some_and(|(role, content)| is_final_answer(&role, &content)) {
        return Ok(None);
    }
    conn.execute(
        "UPDATE sessions SET round_job_id = ?2, turn_id = ?3 WHERE id = ?1",
        params![id, job_id, turn_id.as_str()],
    )
    .await
    .context("bind a legacy stage task to its phase job")?;
    Ok(Some((id, turn_id)))
}

type StageTaskRow = (
    i64,
    Option<String>,
    Option<String>,
    Option<String>,
    i64,
    String,
);

fn stage_task_row(row: &crate::db::Row) -> anyhow::Result<StageTaskRow> {
    Ok((
        row.get(0)?,
        row.get(1)?,
        row.get(2)?,
        row.get(3)?,
        row.get(4)?,
        row.get(5)?,
    ))
}

/// Whether a persisted assistant row is a final answer rather than a tool-call frame.
fn is_final_answer(role: &str, content: &str) -> bool {
    role.parse::<ChatRole>()
        .ok()
        .and_then(|role| SessionStore::assistant_answer_text(role, content))
        .is_some()
}

/// The id of the last assistant row that carries a final answer, or 0 when none does.
async fn last_final_answer_id(conn: &crate::db::Connection, agent_id: &str) -> anyhow::Result<i64> {
    let rows = conn
        .query(
            "SELECT id, content FROM sessions WHERE agent_id = ?1 AND role = 'assistant' \
             ORDER BY id DESC",
            params![agent_id],
        )
        .await
        .context("read a stage session's answers")?;
    for row in &rows {
        let id: i64 = row.get(0)?;
        let content: String = row.get(1)?;
        if is_final_answer("assistant", &content) {
            return Ok(id);
        }
    }
    Ok(0)
}

fn at_or_after(created_at: &str, job_created: &str) -> bool {
    match (
        crate::db::parse_utc_timestamp(created_at),
        crate::db::parse_utc_timestamp(job_created),
    ) {
        (Ok(created), Ok(job)) => created >= job,
        _ => false,
    }
}

/// Inactivity window of a transient session: one silent for longer is removed on the next pass. The
/// clock is `session_metadata.last_activity`, bumped by message traffic only. Deliberately
/// independent of the neighbouring windows — the stale-job purge keeps
/// [`crate::jobs::PURGE_CUTOFF_HOURS`] and the log store its own.
const TRANSIENT_SESSION_TTL_HOURS: i64 = 2;

/// Inactivity window of a named branch: a branch silent for longer is removed on the next pass.
/// Branches are user-facing, so they outlive the transient rounds by a wide margin — a week of
/// silence, not two hours.
const BRANCH_SESSION_TTL_DAYS: i64 = 7;

/// The conversations this purge must never remove, spelled as an SQL predicate beside the transient
/// prefix list rather than relying on it: the owner's and a guest's Assistant
/// (`{user}_personal:assistant`), a Manager (`manager_%`) and a continuous custom role's OWN
/// conversation (`role_{name}`, the form without a `:` identifier — its named branches
/// `role_{name}:{identifier}` belong to [`cleanup_stale_branches`]).
///
/// Today none of them starts with a transient prefix; this guard is what keeps a future prefix
/// change from sweeping a durable conversation.
const PROTECTED_SESSION_PREDICATE: &str = "agent_id NOT LIKE 'manager_%' \
     AND agent_id NOT LIKE '%_personal:assistant' \
     AND NOT (agent_id LIKE 'role_%' AND agent_id NOT LIKE '%:%')";

/// The protection both purges share: a conversation with a job-bound row in `agents`, named by a
/// record row's `conversation_agent_id`, with a launched job aimed at it, with a deferred envelope
/// waiting for it, or a destination of a pending launch is never removed. The live-agent half is
/// parameterized and appended by each caller
/// ([`crate::agent::registry::AgentRegistry::live_agent_in`]).
const PROTECTED_SESSION_GUARD: &str = "agent_id NOT IN (SELECT agent_id FROM agents) \
     AND agent_id NOT IN (SELECT conversation_agent_id FROM jobs \
       WHERE conversation_agent_id IS NOT NULL) \
     AND agent_id NOT IN (SELECT target_agent_id FROM jobs \
       WHERE status = 'launched' AND target_agent_id IS NOT NULL) \
     AND agent_id NOT IN (SELECT target_agent_id FROM pending_jobs \
       WHERE target_agent_id IS NOT NULL) \
     AND agent_id NOT IN (SELECT l.agent_id FROM pending_jobs p \
       JOIN launches l ON l.id = p.launch_id WHERE l.agent_id IS NOT NULL)";

/// The pair of deletes both purges share: a conversation's messages and its metadata, with the
/// guard re-applied at the DELETE so a session that started running between the read and the
/// delete survives. Returns the number of metadata rows removed.
async fn delete_conversations_tx(
    tx: &TxGuard<'_>,
    ids: &[Value],
    extra_params: &[Value],
    guard: &str,
) -> Result<u64> {
    if ids.is_empty() {
        return Ok(0);
    }
    let placeholders = vec!["?"; ids.len()].join(", ");
    let mut params = ids.to_vec();
    params.extend_from_slice(extra_params);
    // The guard is re-applied through `session_metadata`, which carries every column it names
    // (`sessions` has no `last_activity`); the id list is the same set the SELECT read.
    tx.execute(
        &format!(
            "DELETE FROM sessions WHERE agent_id IN ({placeholders}) \
             AND agent_id IN (SELECT agent_id FROM session_metadata WHERE {guard})"
        ),
        params.clone(),
    )
    .await?;
    let deleted = tx
        .execute(
            &format!("DELETE FROM session_metadata WHERE agent_id IN ({placeholders}) AND {guard}"),
            params,
        )
        .await?;
    Ok(deleted)
}

/// Forget everything a purged conversation leaves behind in process memory. A sweep ends the
/// conversation without `delete`, so the transcript snapshot — which `delete` leaves to the run's
/// own deregistration — is dropped here.
fn forget_swept(agent_id: &str, workspace: Option<&str>) {
    crate::agent::registry::AGENT_REGISTRY.forget(agent_id);
    crate::tools::computer::end_session(agent_id);
    crate::agent::message_router::forget_announced_media_failures(agent_id);
    crate::session::unreadable::forget(agent_id);
    if let Some(workspace) = workspace {
        crate::workspace_index::release_path_named_engine(workspace);
    }
}

/// The subset of the candidate sessions that stay protected: ticket stage sessions (engineer and
/// sanitation, the `~custom` role suffix included) whose ticket is not terminal. A round slot folds
/// `_{idx}_{suffix}` into its ticket key and is never caught by the rule. Fail-closed: a missing
/// ticket row or an unreadable phase keeps the session protected; a stale-snapshot conflict is
/// propagated so the cleanup rolls back and retries.
async fn protected_stage_sessions(
    tx: &TxGuard<'_>,
    candidates: &[(String, Option<String>)],
) -> Result<std::collections::HashSet<String>> {
    let mut stage_candidates = Vec::new();
    for (agent_id, _) in candidates {
        let Some(address) = crate::address::AgentAddress::parse(agent_id) else {
            continue;
        };
        let Some(key) = address.stage_session_key() else {
            continue;
        };
        stage_candidates.push((
            agent_id,
            key.ticket.to_string(),
            key.round_slot_base.map(str::to_string),
        ));
    }
    if stage_candidates.is_empty() {
        return Ok(std::collections::HashSet::new());
    }
    let mut keys: Vec<String> = Vec::with_capacity(stage_candidates.len() * 2);
    for (_, ticket, base) in &stage_candidates {
        keys.push(ticket.clone());
        if let Some(base) = base {
            keys.push(base.clone());
        }
    }
    keys.sort_unstable();
    keys.dedup();
    let placeholders = db::sql_in_placeholders(keys.len());
    let params: Vec<Value> = keys.into_iter().map(Value::Text).collect();
    let rows = match tx
        .query(
            &format!("SELECT id, phase FROM tickets WHERE id IN ({placeholders})"),
            params,
        )
        .await
    {
        Ok(rows) => rows,
        // The transaction's snapshot is stale: propagate so the cleanup rolls back and retries.
        Err(e) if db::is_busy_snapshot_error(&e) => return Err(e.into()),
        Err(e) => {
            tracing::warn!(
                error = %e,
                "Stage-session phase read failed — keeping the stage sessions protected"
            );
            return Ok(stage_candidates
                .into_iter()
                .map(|(agent_id, _, _)| agent_id.clone())
                .collect());
        }
    };
    let phases: std::collections::HashMap<String, Option<crate::pipeline::board::TicketPhase>> =
        rows.iter()
            .filter_map(|row| {
                let id = row.get::<String>(0).ok()?;
                let phase = row.get::<String>(1).ok().and_then(|raw| raw.parse().ok());
                Some((id, phase))
            })
            .collect();
    let mut protected = std::collections::HashSet::new();
    for (agent_id, ticket, round_slot_base) in stage_candidates {
        let stays_protected = match phases.get(&ticket) {
            Some(Some(phase)) if phase.is_terminal() => false,
            Some(_) => true,
            // A round slot of an existing ticket is not a stage session; a missing ticket row
            // fails closed.
            None => !round_slot_base.is_some_and(|base| phases.contains_key(&base)),
        };
        if stays_protected {
            protected.insert(agent_id.clone());
        }
    }
    Ok(protected)
}

/// Delete transient (background-only) sessions inactive past [`TRANSIENT_SESSION_TTL_HOURS`],
/// returning the number of deleted metadata rows; both tables go in one transaction, and the purged
/// rows' launch folders are released with them.
///
/// The SQL predicate below is safety-critical and shared by both DELETEs: a session referenced by
/// any `agents` row or named by a record's `conversation_agent_id` is never purged — those are the
/// protection markers. Ticket stage sessions of a non-terminal ticket are protected too, derived
/// from the ticket's phase and the session address ([`protected_stage_sessions`]).
pub async fn cleanup_old_transient_sessions() -> Result<u64> {
    let cutoff = (Utc::now() - ChronoDuration::hours(TRANSIENT_SESSION_TTL_HOURS)).to_rfc3339();
    let session_store = store();

    let likes = crate::address::TRANSIENT_AGENT_ID_PREFIXES
        .iter()
        .map(|_| "agent_id LIKE ?")
        .collect::<Vec<_>>()
        .join(" OR ");
    let prefix_patterns = format!("({likes})");

    let (deleted, purged) = db::with_busy_snapshot_retry(&session_store.conn, |tx| {
        let cutoff = cutoff.clone();
        let prefix_patterns = prefix_patterns.clone();
        Box::pin(async move {
            let mut build_params = vec![Value::Text(cutoff)];
            build_params.extend(
                crate::address::TRANSIENT_AGENT_ID_PREFIXES
                    .iter()
                    .map(|prefix| Value::Text(format!("{prefix}%"))),
            );
            // A session with a live agent is never purged: a stage or maintainer waiting for its
            // rounds and workers keeps it.
            let (live_in, live_params) =
                crate::agent::registry::AgentRegistry::live_agent_in("agent_id");
            let live_predicate = live_in.map_or_else(String::new, |p| format!(" AND NOT ({p})"));
            build_params.extend(live_params);

            // Both tables go in one transaction, and the purged rows' launch folders are released
            // with them: the purge ends a conversation without `delete`, so it forgets everything
            // `delete` forgets and the transcript snapshot `delete` leaves to the run.
            let safety_predicate = format!(
                "last_activity < ? AND {prefix_patterns} AND {PROTECTED_SESSION_PREDICATE} \
                 AND {PROTECTED_SESSION_GUARD}{live_predicate}"
            );

            // The launch folders of the rows about to go: a one-off custom-role run's engine is
            // referenced by nothing else, and this bulk purge ends such a session without `delete`.
            let candidates: Vec<(String, Option<String>)> = tx
                .query(
                    &format!(
                        "SELECT agent_id, workspace_name FROM session_metadata WHERE {safety_predicate}"
                    ),
                    build_params.clone(),
                )
                .await?
                .iter()
                .filter_map(|row| {
                    let agent_id = row.get::<String>(0).ok()?;
                    let workspace = row.get::<Option<String>>(1).ok().flatten();
                    Some((agent_id, workspace))
                })
                .collect();
            let protected = protected_stage_sessions(tx, &candidates).await?;
            let purged: Vec<(String, Option<String>)> = candidates
                .into_iter()
                .filter(|(agent_id, _)| !protected.contains(agent_id))
                .collect();

            let ids: Vec<Value> = purged
                .iter()
                .map(|(agent_id, _)| Value::Text(agent_id.clone()))
                .collect();
            let deleted =
                delete_conversations_tx(tx, &ids, &build_params, &safety_predicate).await?;
            Ok((deleted, purged))
        })
    })
    .await?;

    for (agent_id, workspace) in purged {
        forget_swept(&agent_id, workspace.as_deref());
    }

    Ok(deleted)
}

/// Delete named-branch conversations inactive past [`BRANCH_SESSION_TTL_DAYS`], returning the
/// number of deleted metadata rows.
///
/// A branch is a worker branch (`worker_{name}`) or a custom role's NAMED branch
/// (`role_{role}:{identifier}`); a custom role's own conversation (`role_{role}`, no identifier) is
/// its durable memory and is never swept here. Both tables go in one transaction, and what the purge
/// forgets afterwards is what `delete` forgets: the launch folder's engine, the computer tool's
/// session, the announced media failures and the unreadable facts.
///
/// The safety predicate is the same one the transient purge uses: a conversation with a live agent,
/// with a roster row, named by a record's conversation pointer, with a launched job aimed at it, or
/// with a deferred envelope waiting for it is never removed.
///
/// `pub` rather than crate-visible: the binary's own cleanup loop (its `session-cleanup` task)
/// calls it, and the binary is a separate crate.
pub async fn cleanup_stale_branches() -> Result<u64> {
    let cutoff = (Utc::now() - ChronoDuration::days(BRANCH_SESSION_TTL_DAYS)).to_rfc3339();
    let session_store = store();

    let (deleted, stale, ids_params) =
        db::with_busy_snapshot_retry(&session_store.conn, |tx| {
            let cutoff = cutoff.clone();
            Box::pin(async move {
            // The two branch families as SQL prefilters — the exact shape is decided in Rust,
            // through the one addressing type, so `role_{name}` (no identifier) can never be swept
            // by a LIKE accident.
            let (live_in, live_params) =
                crate::agent::registry::AgentRegistry::live_agent_in("agent_id");
            let live_predicate = live_in.map_or_else(String::new, |p| format!(" AND NOT ({p})"));
            let mut select_params = vec![Value::Text(cutoff.clone())];
            select_params.extend(live_params.iter().cloned());
            let safety_predicate = format!(
                "last_activity < ? AND (agent_id LIKE 'worker_%' OR agent_id LIKE 'role_%:%') \
                 AND {PROTECTED_SESSION_GUARD}{live_predicate}"
            );

            let stale: Vec<(String, Option<String>)> = tx
                .query(
                    &format!(
                        "SELECT agent_id, workspace_name FROM session_metadata WHERE {safety_predicate}"
                    ),
                    select_params,
                )
                .await?
                .iter()
                .filter_map(|row| {
                    let agent_id = row.get::<String>(0).ok()?;
                    let is_branch = crate::address::AgentAddress::parse(&agent_id)
                        .is_some_and(|address| address.is_branch());
                    is_branch.then(|| (agent_id, row.get::<Option<String>>(1).ok().flatten()))
                })
                .collect();

            let ids_params: Vec<Value> = stale
                .iter()
                .map(|(agent_id, _)| Value::Text(agent_id.clone()))
                .collect();
            // The row-based guard is re-applied at the DELETE, not only at the SELECT: a branch
            // that started running between the two reads must not be removed from under its agent.
            // The live-agent list is the snapshot taken above; an agent that registers later is
            // caught by the `agents` row it writes. The guard also excludes a branch with a
            // waiting envelope, so no `pending_jobs` delete is needed.
            let guard = format!("{PROTECTED_SESSION_GUARD}{live_predicate}");
            let deleted = delete_conversations_tx(tx, &ids_params, &live_params, &guard).await?;
            if !stale.is_empty() {
                let numbered = (1..=ids_params.len())
                    .map(|index| format!("?{index}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                let job_predicate =
                    format!("target_agent_id IN ({numbered}) AND status <> 'launched'");
                // The swept branches' own records go with them; a launched row is never touched,
                // so a round that started between the two reads keeps its record.
                tx.execute(
                    &format!("DELETE FROM jobs WHERE {job_predicate}"),
                    ids_params.clone(),
                )
                .await?;
            }
            Ok((deleted, stale, ids_params))
            })
        })
        .await?;

    // One read after the commit decides what to forget; a fault there must not turn a committed
    // sweep into an error, so nothing is forgotten and the committed count is returned.
    let surviving: std::collections::BTreeSet<String> = if stale.is_empty() {
        std::collections::BTreeSet::new()
    } else {
        let ids = vec!["?"; stale.len()].join(", ");
        match session_store
            .conn
            .query(
                &format!("SELECT agent_id FROM session_metadata WHERE agent_id IN ({ids})"),
                ids_params,
            )
            .await
        {
            Ok(rows) => rows
                .iter()
                .filter_map(|row| row.get::<String>(0).ok())
                .collect(),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "stale-branch sweep could not read which conversations survived — forgetting none"
                );
                return Ok(deleted);
            }
        }
    };

    for (agent_id, workspace) in stale {
        // A conversation the guard kept is not swept, so nothing of it is forgotten either.
        if surviving.contains(&agent_id) {
            continue;
        }
        forget_swept(&agent_id, workspace.as_deref());
    }

    Ok(deleted)
}

/// Normalize a routed user identity, enforcing the never-empty-user invariant: the seeded `admin`
/// name for an empty input, otherwise the input unchanged. `context` labels the caller in the warn
/// canary. This is the single source of the `admin` fallback, shared by the ID chokepoint
/// ([`crate::address::AgentAddress::Direct`]) and the delivery-payload layers.
pub(crate) fn normalize_user_name<'a>(user_name: &'a str, context: &str) -> &'a str {
    if user_name.is_empty() {
        tracing::warn!(
            context = %context,
            "empty user_name — falling back to seeded 'admin'",
        );
        crate::users::ADMIN_USER_NAME
    } else {
        user_name
    }
}

/// Clear the session for a user/role/workspace.
pub async fn clear_session(user_name: &str, role: &str, ws_name: &str) -> anyhow::Result<String> {
    let agent_id = crate::address::AgentAddress::routed(user_name, role, ws_name).id();
    crate::session::store().delete(&agent_id).await?;
    Ok("Session cleared. Starting fresh.".to_string())
}

/// Whether a custom role's `name` may not be used: it IS a built-in agent-address namespace word,
/// or begins its address family (prefix including the `_`), so the role's id cannot read as a
/// built-in one. The `_` is part of an address, not the SQL `LIKE` wildcard the user-name escaper
/// defends against: `ticket`, `role` and the `ticket_*` / `role_*` families are refused, while
/// `ticketx`, `rolex` and `roleplay` shadow nothing.
#[must_use]
pub(crate) fn custom_role_name_is_reserved(name: &str) -> bool {
    reserved_custom_role_prefixes().any(|prefix| {
        let word = prefix.trim_end_matches('_');
        name.eq_ignore_ascii_case(word)
            || crate::address::starts_with_ignore_ascii_case(name, prefix)
    })
}

/// Every agent-id prefix a custom role name must not shadow, with its `_`. Deduped: `rolerun_` is
/// both a transient and a custom-role prefix.
pub(crate) fn reserved_custom_role_prefixes() -> impl Iterator<Item = &'static str> {
    let mut seen = std::collections::BTreeSet::new();
    crate::address::non_user_facing_agent_id_prefixes()
        .chain([
            crate::address::CUSTOM_ROLE_AGENT_ID_PREFIX,
            crate::address::CUSTOM_ROLE_RUN_AGENT_ID_PREFIX,
        ])
        .filter(move |prefix| seen.insert(*prefix))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    static TEST_ID: AtomicU32 = AtomicU32::new(0);

    fn unique_key() -> String {
        format!("s{}", TEST_ID.fetch_add(1, Ordering::Relaxed))
    }

    fn launch_record(
        id: &str,
        role: crate::Role,
        name: &str,
        identifier: Option<&str>,
        agent_id: &str,
    ) -> crate::Launch {
        crate::Launch {
            id: Some(id.to_string()),
            role,
            name: name.to_string(),
            identifier: identifier.map(str::to_string),
            prompt: String::new(),
            tools: Vec::new(),
            agent_id: agent_id.to_string(),
            reply_to: None,
            chain: None,
            extract: None,
            workspace_name: "test_ws".to_string(),
            user_name: "tester".to_string(),
            channel: "gui".to_string(),
            suppressed: false,
        }
    }

    /// Build a freshly-initialized [`Session`] with the fixed test arguments (Assistant role, no
    /// ticket, "gui"/"tester", no round_ts). `msg` may be empty (recovery-retry semantics) or a
    /// real user turn.
    async fn session_with_init(agent_id: &str, msg: &str, ws: &crate::Workspace) -> Session {
        let mut session = Session::default();
        session.init(agent_id).await.unwrap();
        session
            .append_turn_message(
                agent_id,
                msg,
                None,
                None,
                false,
                ws,
                &crate::Role::Assistant,
                &crate::work_unit::WorkUnit::Turn,
                "gui",
                "tester",
                None,
                true,
            )
            .await
            .unwrap();
        session
    }

    /// The checked readers back the GUI: a query/decode failure must be an `Err`; the infallible
    /// readers degrade and skip.
    #[tokio::test]
    async fn checked_readers_propagate_undecodable_rows() {
        crate::util::test::init_test_stores().await;
        let k = unique_key();
        store()
            .batch_append(&k, &[ChatMessage::user("hello")])
            .await
            .unwrap();

        let checked = store().load_checked(&k).await.unwrap();
        assert_eq!(checked.len(), 1);
        assert_eq!(checked[0].content, "hello");
        let listed = store().list_sessions_with_metadata_checked().await.unwrap();
        assert!(listed.iter().any(|s| s.agent_id == k));

        store()
            .conn
            .execute(
                "INSERT INTO sessions (agent_id, role, content, created_at) \
                 VALUES (?1, 'bogus', 'x', ?2)",
                params![k.as_str(), db::now()],
            )
            .await
            .unwrap();
        assert!(
            store().load_checked(&k).await.is_err(),
            "undecodable row must be an error for the checked reader"
        );
        assert_eq!(
            store().load(&k).await.len(),
            1,
            "the infallible reader keeps its skip-undecodable-rows contract"
        );
    }

    // Denormalized message_count consistency: the list reads counts from
    // `session_metadata.message_count`, which must match COUNT(s.id) exactly across every write
    // path.

    #[tokio::test]
    #[serial_test::serial(transient_purge, handover_records)]
    async fn message_count_ttl_cleanup_and_delete_remove_counts_with_sessions() {
        crate::util::test::init_test_stores().await;

        let transient = format!("ticket_{}", unique_key());
        store()
            .batch_append_with_context(
                &transient,
                &[ChatMessage::user("u1")],
                BatchMetadata::context("test_channel", "test_user", "test_ws", "engineer"),
            )
            .await
            .unwrap();
        store()
            .batch_append(&transient, &[ChatMessage::assistant("a1")])
            .await
            .unwrap();
        assert!(store().delete(&transient).await.unwrap());
        assert!(
            !store()
                .list_sessions_with_metadata()
                .await
                .iter()
                .any(|s| s.agent_id == transient),
            "deleted session (and its count) must leave the list"
        );

        let stale = format!("ticket_{}", unique_key());
        store()
            .batch_append_with_context(
                &stale,
                &[ChatMessage::user("u1")],
                BatchMetadata::context("test_channel", "test_user", "test_ws", "engineer"),
            )
            .await
            .unwrap();
        store()
            .batch_append(
                &stale,
                &[ChatMessage::assistant("a1"), ChatMessage::assistant("a2")],
            )
            .await
            .unwrap();
        // Backdate past the TTL window — the literal is deliberate, so a widened window fails here.
        let past = (chrono::Utc::now() - chrono::Duration::hours(3)).to_rfc3339();
        store()
            .conn
            .execute(
                "UPDATE session_metadata SET last_activity = ?1 WHERE agent_id = ?2",
                crate::db::params![past, stale.as_str()],
            )
            .await
            .unwrap();

        let fresh = format!("ticket_{}", unique_key());
        store()
            .batch_append_with_context(
                &fresh,
                &[ChatMessage::user("u1")],
                BatchMetadata::context("test_channel", "test_user", "test_ws", "engineer"),
            )
            .await
            .unwrap();

        let deleted = cleanup_old_transient_sessions().await.unwrap();
        assert!(deleted >= 1, "TTL cleanup must remove the stale session");
        let remaining = store().list_sessions_with_metadata().await;
        assert!(
            !remaining.iter().any(|s| s.agent_id == stale),
            "TTL-cleaned session (and its count) must leave the list"
        );
        assert!(
            remaining.iter().any(|s| s.agent_id == fresh),
            "a transient session inside the TTL window must survive"
        );
    }

    /// A transient session with durable work of its own is never purged, however old its traffic.
    /// The three purge tests share one key: a purge scans the whole store, so one running while a
    /// sibling writes its protecting row deletes it out from under the assertion.
    #[tokio::test]
    #[serial_test::serial(transient_purge, handover_records)]
    async fn a_suspended_waits_transient_session_survives_the_ttl_purge() {
        crate::util::test::init_test_stores().await;
        let conn = &store().conn;
        let with_round = format!("maintainer_{}", unique_key());
        let with_result = format!("maintainer_{}", unique_key());
        for id in [&with_round, &with_result] {
            store()
                .batch_append_with_context(
                    id,
                    &[ChatMessage::user("waiting for the round")],
                    BatchMetadata::context("test_channel", "test_user", "test_ws", "maintainer"),
                )
                .await
                .unwrap();
            // Backdate past the TTL window: the age is not what saves it.
            let past = (Utc::now() - ChronoDuration::hours(3)).to_rfc3339();
            conn.execute(
                "UPDATE session_metadata SET last_activity = ?1 WHERE agent_id = ?2",
                crate::db::params![past, id.as_str()],
            )
            .await
            .unwrap();
        }
        for (job_id, target) in [
            ("ttl_suspended_round", &with_round),
            ("ttl_queued_round", &with_result),
        ] {
            crate::jobs::spawn_job(
                conn,
                job_id,
                "the round's task",
                "ttl_ws",
                "caller-user",
                "gui",
                crate::Role::Maintainer,
                &[],
                &crate::jobs::SpawnChild::Analyze,
                crate::jobs::Dispatch {
                    target: Some(target),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        }
        crate::jobs::complete_durable_job(
            "ttl_queued_round",
            "the round's findings".to_string(),
            crate::agent::message_router::MessageKind::AnalyzeToolResult,
            crate::Role::Maintainer,
            "caller-user",
            "gui",
            "ttl_ws",
            None,
            Some(&with_result),
        )
        .await;

        cleanup_old_transient_sessions().await.unwrap();

        let remaining = store().list_sessions_with_metadata().await;
        assert!(
            remaining.iter().any(|s| s.agent_id == with_round),
            "a session with a round still running is kept"
        );
        assert!(
            remaining.iter().any(|s| s.agent_id == with_result),
            "a session with an undelivered result is kept"
        );
        conn.execute(
            "DELETE FROM jobs WHERE id IN ('ttl_suspended_round', 'ttl_queued_round')",
            crate::db::params![],
        )
        .await
        .unwrap();
        conn.execute(
            "DELETE FROM pending_jobs WHERE id = 'ttl_queued_round'",
            crate::db::params![],
        )
        .await
        .unwrap();
    }

    /// A transient conversation named by a record's pointer survives the TTL purge while the record
    /// exists — settled records included, until their retention purge — and is purged once the
    /// record row is gone.
    #[tokio::test]
    #[serial_test::serial(transient_purge, handover_records)]
    async fn a_record_conversation_survives_the_ttl_purge_until_the_record_is_purged() {
        crate::util::test::init_test_stores().await;
        let conn = &store().conn;
        let conversation = format!("ticket_{}", unique_key());
        store()
            .batch_append_with_context(
                &conversation,
                &[ChatMessage::user("waiting for the record")],
                BatchMetadata::context("test_channel", "test_user", "test_ws", "engineer"),
            )
            .await
            .unwrap();
        let past = (Utc::now() - ChronoDuration::hours(3)).to_rfc3339();
        conn.execute(
            "UPDATE session_metadata SET last_activity = ?1 WHERE agent_id = ?2",
            crate::db::params![past, conversation.as_str()],
        )
        .await
        .unwrap();
        let record = format!("ttl_record_{}", unique_key());
        conn.execute(
            "INSERT INTO jobs (id, kind, status, workspace_name, role, created_at, updated_at, \
             conversation_agent_id) \
             VALUES (?1, 'turn', 'done', 'ttl_ws', 'assistant', ?2, ?2, ?3)",
            crate::db::params![record.as_str(), crate::db::now(), conversation.as_str()],
        )
        .await
        .unwrap();

        cleanup_old_transient_sessions().await.unwrap();
        assert!(
            store()
                .list_sessions_with_metadata()
                .await
                .iter()
                .any(|s| s.agent_id == conversation),
            "a settled record still protects its answering conversation"
        );

        conn.execute(
            "DELETE FROM jobs WHERE id = ?1",
            crate::db::params![record.as_str()],
        )
        .await
        .unwrap();
        cleanup_old_transient_sessions().await.unwrap();
        assert!(
            !store()
                .list_sessions_with_metadata()
                .await
                .iter()
                .any(|s| s.agent_id == conversation),
            "once the record row is gone its conversation is purged"
        );
    }

    /// Ticket stage sessions stay protected while their ticket is non-terminal and are swept once
    /// it is terminal; a custom-role suffix is a stage session, a round slot is not, and a missing
    /// ticket row fails closed.
    #[tokio::test]
    #[serial_test::serial(transient_purge, handover_records)]
    async fn stage_sessions_are_protected_by_their_ticket_phase_and_swept_when_terminal() {
        crate::util::test::init_management_test_stores().await;
        let conn = &store().conn;
        let key = unique_key();
        let ws = crate::util::test::create_test_workspace(
            &format!("/tmp/test_ws_stage_phase_{key}"),
            &format!("stage_phase_ws_{key}"),
        )
        .await;
        let ticket_id = crate::util::test::make_ticket(
            crate::pipeline::board::store(),
            &ws,
            "Stage protection",
            crate::pipeline::board::TicketPhase::InDevelopment,
        )
        .await;
        let engineer = crate::jobs::stage_session_id(&ticket_id, "engineer");
        let custom = crate::jobs::stage_session_id(&ticket_id, "sanitation~cleaner");
        let round_slot = crate::address::AgentAddress::ticket(
            format!("{ticket_id}_0_{}", crate::generate_suffix()),
            "engineer",
        )
        .id();
        let missing_ticket = crate::jobs::stage_session_id(
            &format!("missing_{key}"),
            crate::Role::Sanitation.as_str(),
        );
        let stage_sessions = [&engineer, &custom, &missing_ticket];
        for agent_id in stage_sessions
            .iter()
            .copied()
            .chain(std::iter::once(&round_slot))
        {
            store()
                .batch_append_with_context(
                    agent_id,
                    &[ChatMessage::user("stage work")],
                    BatchMetadata::context("test_channel", "test_user", "test_ws", "engineer"),
                )
                .await
                .unwrap();
            let past = (Utc::now() - ChronoDuration::hours(3)).to_rfc3339();
            conn.execute(
                "UPDATE session_metadata SET last_activity = ?1 WHERE agent_id = ?2",
                crate::db::params![past, agent_id.as_str()],
            )
            .await
            .unwrap();
        }

        cleanup_old_transient_sessions().await.unwrap();
        let remaining = store().list_sessions_with_metadata().await;
        for protected in stage_sessions {
            assert!(
                remaining.iter().any(|s| &s.agent_id == protected),
                "{protected} stays protected while its ticket can still move"
            );
        }
        assert!(
            !remaining.iter().any(|s| s.agent_id == round_slot),
            "a round slot is not a stage session and is swept"
        );

        conn.execute(
            "UPDATE tickets SET phase = 'done', last_transition_actor = 'test' WHERE id = ?1",
            crate::db::params![ticket_id.as_str()],
        )
        .await
        .unwrap();
        cleanup_old_transient_sessions().await.unwrap();
        let remaining = store().list_sessions_with_metadata().await;
        for swept in [&engineer, &custom] {
            assert!(
                !remaining.iter().any(|s| &s.agent_id == swept),
                "{swept} is swept once its ticket is terminal"
            );
        }
        assert!(
            remaining.iter().any(|s| s.agent_id == missing_ticket),
            "a stage session with no ticket row stays protected"
        );
    }

    /// The transient TTL is for background rounds alone: an Assistant's, a Manager's and a
    /// continuous custom role's OWN conversation are durable, and the purge's predicate excludes
    /// them by name so a future prefix change cannot sweep them. A transient round of the same age
    /// goes, which is what proves the purge ran.
    #[tokio::test]
    #[serial_test::serial(transient_purge, handover_records)]
    async fn the_transient_ttl_never_touches_a_durable_conversation() {
        crate::util::test::init_test_stores().await;
        let conn = &store().conn;
        let assistant = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        let guest_assistant = crate::address::AgentAddress::assistant("guest-one").id();
        let manager = crate::address::AgentAddress::manager(unique_key()).id();
        // A continuous custom role's own conversation: `role_{name}`, no `:` identifier.
        let role =
            crate::address::AgentAddress::custom_role(&format!("cont{}", unique_key()), None).id();
        // A transient round of the same age: it must go, so the purge provably ran.
        let transient = crate::address::AgentAddress::analyze(&unique_key(), "").id();
        for id in [&assistant, &guest_assistant, &manager, &role, &transient] {
            store()
                .batch_append_with_context(
                    id,
                    &[ChatMessage::user("a durable turn")],
                    BatchMetadata::context("gui", "tester", "ttl_ws", "assistant"),
                )
                .await
                .unwrap();
            // Backdated past the TTL window: age is not what saves them.
            let past = (Utc::now() - ChronoDuration::hours(3)).to_rfc3339();
            conn.execute(
                "UPDATE session_metadata SET last_activity = ?1 WHERE agent_id = ?2",
                crate::db::params![past, id.as_str()],
            )
            .await
            .unwrap();
        }

        cleanup_old_transient_sessions().await.unwrap();

        let remaining = store().list_sessions_with_metadata().await;
        assert!(
            !remaining.iter().any(|s| s.agent_id == transient),
            "the purge runs: a transient round of the same age is removed"
        );
        for id in [&assistant, &guest_assistant, &manager, &role] {
            assert!(
                remaining.iter().any(|s| &s.agent_id == id),
                "the transient TTL must never remove a durable conversation ({id})"
            );
        }
    }

    /// The week sweep expires an idle branch and nothing else: a branch a live agent, a launched
    /// job or a deferred envelope still holds is kept, and so is a continuous role's own
    /// conversation — it is the role's memory, not a branch.
    #[tokio::test]
    #[serial_test::serial(transient_purge, handover_records)]
    async fn the_week_sweep_expires_an_idle_branch_but_not_a_held_one() {
        crate::util::test::init_test_stores().await;
        let conn = &store().conn;
        let idle = crate::address::AgentAddress::worker_branch(unique_key()).id();
        let live = crate::address::AgentAddress::worker_branch(unique_key()).id();
        let queued = crate::address::AgentAddress::custom_role(
            &format!("sweeper{}", unique_key()),
            Some(&unique_key()),
        )
        .id();
        let noted = crate::address::AgentAddress::worker_branch(unique_key()).id();
        let own =
            crate::address::AgentAddress::custom_role(&format!("keeper{}", unique_key()), None)
                .id();
        let branches = [&idle, &live, &queued, &noted, &own];
        for id in branches {
            store()
                .batch_append_with_context(
                    id,
                    &[ChatMessage::user("branch work")],
                    BatchMetadata::context("gui", "tester", "sweep_ws", "worker"),
                )
                .await
                .unwrap();
            // Backdated past the week window — the literal is deliberate, so a widened window
            // fails here.
            let past = (Utc::now() - ChronoDuration::days(8)).to_rfc3339();
            conn.execute(
                "UPDATE session_metadata SET last_activity = ?1 WHERE agent_id = ?2",
                crate::db::params![past, id.as_str()],
            )
            .await
            .unwrap();
        }

        // A running branch is never swept out from under its agent.
        let (dir, ws) = crate::util::test::temp_workspace(&[]);
        let generation = crate::util::test::register_running_agent(
            &live,
            crate::Role::Worker,
            &ws,
            crate::work_unit::WorkUnit::launch(live.clone()),
        );
        // A branch a launched job targets is waiting for its round.
        crate::jobs::spawn_job(
            conn,
            "sweep_launched_round",
            "the round's task",
            &ws.name,
            "caller-user",
            "gui",
            crate::Role::Worker,
            &[],
            &crate::jobs::SpawnChild::Analyze,
            crate::jobs::Dispatch {
                target: Some(&queued),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        // A branch with a deferred envelope still has a note waiting for it.
        conn.execute(
            "INSERT INTO pending_jobs (id, target_agent_id, envelope, created_at, launch_id) \
             VALUES (?1, ?2, ?3, ?4, NULL)",
            crate::db::params![
                "sweep_noted_pending",
                noted.as_str(),
                "{}",
                crate::db::now()
            ],
        )
        .await
        .unwrap();

        let deleted = cleanup_stale_branches().await.unwrap();
        assert!(deleted >= 1, "the sweep must remove the idle branch");

        let remaining = store().list_sessions_with_metadata().await;
        assert!(
            !remaining.iter().any(|s| s.agent_id == idle),
            "an idle branch past the week must be swept"
        );
        for id in [&live, &queued, &noted, &own] {
            assert!(
                remaining.iter().any(|s| &s.agent_id == id),
                "a held or durable conversation must survive the sweep ({id})"
            );
        }
        let left = crate::jobs::list_pending_jobs(conn).await.unwrap();
        assert!(
            !left.iter().any(|row| row.target_agent_id == idle),
            "a swept branch's deferred envelopes go with it"
        );

        crate::agent::registry::AGENT_REGISTRY.deregister(&live, generation);
        conn.execute(
            "DELETE FROM jobs WHERE id = 'sweep_launched_round'",
            crate::db::params![],
        )
        .await
        .unwrap();
        conn.execute(
            "DELETE FROM pending_jobs WHERE id = 'sweep_noted_pending'",
            crate::db::params![],
        )
        .await
        .unwrap();
        drop(dir);
    }

    /// A provider write must never create the metadata row: an upsert would give an empty session a
    /// conversation the Sessions list decodes (and resurrect one `/clear` removed). An unmatched
    /// write advances nothing, so the next model call retries it once the first append has created
    /// the row.
    #[tokio::test]
    async fn an_unmatched_provider_write_records_nothing_and_is_retried() {
        crate::util::test::init_test_stores().await;
        let k = unique_key();
        let stored = crate::providers::selection::StoredProvider {
            model: "claude-sonnet-4".to_string(),
            provider: "anthropic".to_string(),
        };

        assert!(
            !store().set_provider(&k, Some(&stored)).await.unwrap(),
            "a session with no metadata row must report the write landed nowhere"
        );
        let mut session = Session::default();
        session.init(&k).await.unwrap();
        session.set_provider(&k, Some(stored.clone())).await;
        assert_eq!(
            session.provider(),
            None,
            "an unmatched write advances nothing, so the next model call writes it again"
        );

        let rows: i64 = store()
            .conn
            .query(
                "SELECT COUNT(*) FROM session_metadata WHERE agent_id = ?1",
                params![k.as_str()],
            )
            .await
            .unwrap()[0]
            .get(0)
            .unwrap();
        assert_eq!(
            rows, 0,
            "no provider write may create a session_metadata row"
        );
    }

    /// The session list reads a branch's role and identifier through the current launch pointer.
    #[tokio::test]
    async fn session_list_reports_custom_role_and_branch_from_the_launch_pointer() {
        crate::util::test::init_test_stores().await;
        let k = unique_key();
        let role_name = format!("lister{k}");
        let branch = crate::address::AgentAddress::custom_role(&role_name, Some("night")).id();
        let worker_branch = crate::address::AgentAddress::worker_branch(k.clone()).id();
        for id in [&branch, &worker_branch] {
            store()
                .batch_append_with_context(
                    id,
                    &[ChatMessage::user("work")],
                    BatchMetadata::context("gui", "tester", "test_ws", "custom"),
                )
                .await
                .unwrap();
        }
        let custom = launch_record(
            &format!("launch_custom_{k}"),
            crate::Role::Custom,
            &role_name,
            Some("night"),
            &branch,
        );
        let worker = launch_record(
            &format!("launch_worker_{k}"),
            crate::Role::Worker,
            "",
            Some(&k),
            &worker_branch,
        );
        crate::util::test::save_launch_on_branch(&custom, &branch).await;
        crate::util::test::save_launch_on_branch(&worker, &worker_branch).await;

        let listed = store().list_sessions_with_metadata().await;
        let custom_row = listed
            .iter()
            .find(|s| s.agent_id == branch)
            .expect("the custom-role branch is listed");
        assert_eq!(custom_row.custom_role.as_deref(), Some(role_name.as_str()));
        assert_eq!(custom_row.custom_identifier.as_deref(), Some("night"));
        let worker_row = listed
            .iter()
            .find(|s| s.agent_id == worker_branch)
            .expect("the worker branch is listed");
        assert_eq!(
            worker_row.custom_role, None,
            "a worker launch names no custom role"
        );
        assert_eq!(worker_row.custom_identifier.as_deref(), Some(k.as_str()));
        assert_eq!(
            crate::launch_record::branches_of_role(&store().conn, &role_name)
                .await
                .unwrap(),
            vec![branch],
            "the role's branch list follows the launch pointer too"
        );
    }

    /// A superseded launch is released with the latest user message binding it held: the pointer
    /// may move first at handover while the old message still refers to it, and the new message's
    /// append replaces the binding so the sweep can reclaim the old launch.
    #[tokio::test]
    #[serial_test::serial(handover_records)]
    async fn a_superseded_launch_is_purged_once_its_message_binding_is_replaced() {
        crate::util::test::init_test_stores().await;
        let conn = &store().conn;
        let k = unique_key();
        let branch = crate::address::AgentAddress::worker_branch(k.clone()).id();
        let old_id = format!("launch_old_{k}");
        let new_id = format!("launch_new_{k}");
        let old = launch_record(&old_id, crate::Role::Worker, "", Some(&k), &branch);
        let new = launch_record(&new_id, crate::Role::Worker, "", Some(&k), &branch);
        crate::util::test::save_launch_on_branch(&old, &branch).await;
        let mut first = ChatMessage::user("first");
        first.pending_job_id = Some(old_id.clone());
        store()
            .batch_append_with_context(
                &branch,
                &[first],
                BatchMetadata::context("gui", "tester", "test_ws", "worker")
                    .launch_id(Some(&old_id)),
            )
            .await
            .unwrap();
        // Handover advances the pointer while the old user message still binds the old launch.
        crate::util::test::save_launch_on_branch(&new, &branch).await;
        assert!(
            crate::launch_record::get(conn, &old_id)
                .await
                .unwrap()
                .is_some(),
            "the old launch stays while the latest user message still binds it"
        );
        let mut second = ChatMessage::user("second");
        second.pending_job_id = Some(new_id.clone());
        store()
            .batch_append_with_context(
                &branch,
                &[second],
                BatchMetadata::context("gui", "tester", "test_ws", "worker")
                    .launch_id(Some(&new_id)),
            )
            .await
            .unwrap();
        crate::launch_record::purge_orphans(conn).await.unwrap();
        assert!(
            crate::launch_record::get(conn, &old_id)
                .await
                .unwrap()
                .is_none(),
            "the sweep reclaims the superseded launch once its latest message binding is replaced"
        );
        assert!(
            crate::launch_record::get(conn, &new_id)
                .await
                .unwrap()
                .is_some(),
            "the current launch remains"
        );

        // A non-branch conversation keeps no pointer; its superseded turn launch is still
        // referenced only by the latest user message and is released when that message is replaced.
        let manager = crate::address::AgentAddress::manager("test_ws").id();
        let old_manager_id = format!("launch_manager_old_{k}");
        let new_manager_id = format!("launch_manager_new_{k}");
        let old_manager = launch_record(&old_manager_id, crate::Role::Manager, "", None, &manager);
        let new_manager = launch_record(&new_manager_id, crate::Role::Manager, "", None, &manager);
        crate::launch_record::save(conn, &old_manager)
            .await
            .unwrap();
        let mut first = ChatMessage::user("first");
        first.pending_job_id = Some(old_manager_id.clone());
        store()
            .batch_append_with_context(
                &manager,
                &[first],
                BatchMetadata::context("gui", "tester", "test_ws", "manager"),
            )
            .await
            .unwrap();
        crate::launch_record::save(conn, &new_manager)
            .await
            .unwrap();
        let mut second = ChatMessage::user("second");
        second.pending_job_id = Some(new_manager_id.clone());
        store()
            .batch_append_with_context(
                &manager,
                &[second],
                BatchMetadata::context("gui", "tester", "test_ws", "manager"),
            )
            .await
            .unwrap();
        crate::launch_record::purge_orphans(conn).await.unwrap();
        assert!(
            crate::launch_record::get(conn, &old_manager_id)
                .await
                .unwrap()
                .is_none(),
            "the sweep reclaims a non-branch turn launch when its message binding is replaced"
        );
        assert!(
            crate::launch_record::get(conn, &new_manager_id)
                .await
                .unwrap()
                .is_some(),
            "the current non-branch launch remains"
        );
    }

    /// The dead-session list keeps a pending chain envelope's target even under an excluded
    /// prefix, because its pending envelope is the step's durable record.
    #[tokio::test]
    async fn list_excluding_keeps_a_pending_chain_target() {
        crate::util::test::init_test_stores().await;
        let k = unique_key();
        let agent = format!("rolerun_{k}");
        store()
            .conn
            .execute(
                "INSERT INTO session_metadata \
                 (agent_id, last_activity, message_count) \
                 VALUES (?1, ?2, 0)",
                params![agent.as_str(), db::now()],
            )
            .await
            .unwrap();
        let chain = crate::launch::Chain {
            id: format!("kept_chain_{k}"),
            task: "draft it".to_string(),
            user: "tester".to_string(),
            channel: "gui".to_string(),
            workspace: "test_ws".to_string(),
            inherited: None,
            current: crate::launch::Step {
                addressee: crate::tools::send::Addressee::Role,
                place: None,
                branch: None,
                name: Some(k.clone()),
                extract: None,
            },
            step: 1,
            next: Vec::new(),
            suppressed: false,
        };
        let record = crate::launch::record_id(&chain.id, chain.step);
        let launch = crate::Launch {
            id: Some(record.clone()),
            role: crate::Role::Custom,
            name: k.clone(),
            identifier: None,
            prompt: String::new(),
            tools: Vec::new(),
            agent_id: agent.clone(),
            reply_to: None,
            chain: Some(Box::new(chain)),
            extract: None,
            workspace_name: "test_ws".to_string(),
            user_name: "tester".to_string(),
            channel: "gui".to_string(),
            suppressed: false,
        };
        let mut job = crate::agent::message_router::AgentJob::new(
            "step",
            "test_ws",
            "tester",
            "gui",
            crate::agent::message_router::MessageKind::UserMessage,
            crate::Role::Custom,
        );
        job.launch_id = Some(record.clone());
        job.launch_own = true;
        crate::util::test::save_launch_with_pending(&launch, &record, &agent, &job, Some(&record))
            .await;

        let excluded = store()
            .list_sessions_with_metadata_excluding(&["rolerun_"], &[])
            .await
            .unwrap();
        assert!(
            !excluded.iter().any(|s| s.agent_id == agent),
            "the excluded prefix alone hides the session"
        );
        let targets = crate::jobs::pending_chain_targets().await.unwrap();
        let listed = store()
            .list_sessions_with_metadata_excluding(&["rolerun_"], &targets)
            .await
            .unwrap();
        assert!(
            listed.iter().any(|s| s.agent_id == agent),
            "the pending chain target is listed despite its excluded prefix"
        );
    }

    /// A branch whose launch is still in the outbox is never swept, regardless of its age, and its
    /// launch record goes when the sweep takes the branch.
    #[tokio::test]
    #[serial_test::serial(transient_purge, handover_records)]
    async fn session_cleanup_keeps_a_branch_whose_launch_is_pending() {
        crate::util::test::init_test_stores().await;
        let conn = &store().conn;
        let k = unique_key();
        let branch = crate::address::AgentAddress::worker_branch(format!("held{k}")).id();
        store()
            .batch_append_with_context(
                &branch,
                &[ChatMessage::user("waiting")],
                BatchMetadata::context("gui", "tester", "sweep_ws", "worker"),
            )
            .await
            .unwrap();
        let past = (Utc::now() - ChronoDuration::days(8)).to_rfc3339();
        conn.execute(
            "UPDATE session_metadata SET last_activity = ?1 WHERE agent_id = ?2",
            params![past, branch.as_str()],
        )
        .await
        .unwrap();
        let launch = launch_record(
            &format!("pending_launch_{k}"),
            crate::Role::Worker,
            "",
            Some(&format!("held{k}")),
            &branch,
        );
        crate::util::test::save_launch_on_branch(&launch, &branch).await;
        let mut job = crate::agent::message_router::AgentJob::new(
            "waiting",
            "sweep_ws",
            crate::users::ADMIN_USER_NAME,
            "gui",
            crate::agent::message_router::MessageKind::UserMessage,
            crate::Role::Worker,
        );
        job.launch_id.clone_from(&launch.id);
        job.launch_own = true;
        conn.execute(
            "INSERT INTO pending_jobs (id, target_agent_id, envelope, created_at, launch_id) \
             VALUES (?1, '', ?2, ?3, ?1)",
            params![
                launch.id.as_deref().expect("launch id"),
                serde_json::to_string(&job).unwrap(),
                db::now()
            ],
        )
        .await
        .unwrap();

        cleanup_stale_branches().await.unwrap();
        assert!(
            store()
                .list_sessions_with_metadata()
                .await
                .iter()
                .any(|s| s.agent_id == branch),
            "a branch with a pending launch survives the sweep"
        );

        conn.execute(
            "DELETE FROM pending_jobs WHERE id = ?1",
            params![launch.id.as_deref().expect("launch id")],
        )
        .await
        .unwrap();
        cleanup_stale_branches().await.unwrap();
        assert!(
            !store()
                .list_sessions_with_metadata()
                .await
                .iter()
                .any(|s| s.agent_id == branch),
            "once the pending launch is gone the branch is swept"
        );
        crate::launch_record::purge_orphans(conn).await.unwrap();
        let left = conn
            .query(
                "SELECT id FROM launches WHERE id = ?1",
                params![launch.id.as_deref().expect("launch id")],
            )
            .await
            .unwrap();
        assert!(
            left.is_empty(),
            "the swept branch's orphaned launch record is purged"
        );
    }

    #[tokio::test]
    async fn finalize_appends_only_new_assistant_answer() {
        crate::util::test::init_test_stores().await;
        let k = unique_key();
        store()
            .batch_append(
                &k,
                &[
                    ChatMessage::system("prompt"),
                    ChatMessage::user("u1"),
                    ChatMessage::assistant("a1"),
                ],
            )
            .await
            .unwrap();
        let ws = crate::workspace::test_ws_named("/_test_finalize_guard", "finalize_test");
        let mut session = session_with_init(&k, "", &ws).await;

        // No new assistant output this turn → the persisted trailing answer must not be
        // re-appended.
        assert_eq!(
            session.finalize(&k).await.unwrap(),
            SessionFlush::NoUnpersistedTail
        );
        assert_eq!(store().load(&k).await.len(), 3);

        session.push_assistant("a2".to_string());
        assert_eq!(session.finalize(&k).await.unwrap(), SessionFlush::Flushed);
        let msgs = store().load(&k).await;
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[3].content, "a2");
    }

    /// A failed incoming-message persist queues the gap; the next successful persist flushes it
    /// ahead of its own batch, and an aborted turn still flushes it at the end.
    #[tokio::test]
    async fn failed_drain_gap_flushed_by_later_persist() {
        crate::util::test::init_test_stores().await;
        let k = unique_key();
        store()
            .batch_append(
                &k,
                &[
                    ChatMessage::system("prompt"),
                    ChatMessage::user("u1"),
                    ChatMessage::assistant("a1"),
                ],
            )
            .await
            .unwrap();
        let ws = crate::workspace::test_ws_named("/_test_gap_flush", "gap_flush");
        let mut session = session_with_init(&k, "", &ws).await;

        session.push_messages_unpersisted(&[ChatMessage::user("C1")]);

        session
            .persist_messages(
                &k,
                &[
                    ChatMessage::assistant("A"),
                    ChatMessage::tool_result("t1", "R1"),
                ],
            )
            .await
            .unwrap();

        session.push_assistant("final".into());
        session.finalize(&k).await.unwrap();

        let msgs = store().load(&k).await;
        let contents: Vec<&str> = msgs.iter().map(|m| m.content.as_str()).collect();
        assert_eq!(
            contents,
            [
                "prompt",
                "u1",
                "a1",
                "C1",
                "A",
                "{\"tool_call_id\":\"t1\",\"content\":\"R1\"}",
                "final"
            ]
        );

        let aborted = unique_key();
        store()
            .batch_append(
                &aborted,
                &[ChatMessage::system("prompt"), ChatMessage::user("u1")],
            )
            .await
            .unwrap();
        let mut session = session_with_init(&aborted, "", &ws).await;
        session.push_messages_unpersisted(&[ChatMessage::user("C1")]);
        session.finalize(&aborted).await.unwrap();

        let contents: Vec<String> = store()
            .load(&aborted)
            .await
            .into_iter()
            .map(|m| m.content)
            .collect();
        assert_eq!(contents, ["prompt", "u1", "C1"]);
    }

    fn tool_frame(id: &str) -> ChatMessage {
        ChatMessage::assistant(
            crate::providers::reasoning::assistant_replay_payload(
                None,
                &[ToolCall {
                    id: id.to_string(),
                    name: "shell".to_string(),
                    arguments: serde_json::json!({}),
                }],
                None,
            )
            .to_string(),
        )
    }

    #[test]
    fn midrun_retention_keeps_recent_complete_tool_rounds_without_system_blocks() {
        let mut history = vec![ChatMessage::system("context"), ChatMessage::user("task")];
        for i in 0..20 {
            history.push(tool_frame(&format!("call_{i}")));
            history.push(ChatMessage::tool_result(&format!("call_{i}"), "result"));
        }
        let retained = select_midrun_retention_window(&history);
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
        let retained = select_midrun_retention_window(&history);
        assert!(
            is_tool_call_frame(&retained[0]),
            "cutting inside a frame's results must pull its assistant frame back in"
        );
        assert_eq!(retained.len(), MIDRUN_RETENTION_MESSAGES + 1);
    }

    #[test]
    fn midrun_retention_keeps_the_current_turns_envelope_bound_user_rows() {
        let mut launch = ChatMessage::user("implement the feature");
        launch.turn_id = Some("turn-1".to_string());
        launch.pending_job_id = Some("pending-1".to_string());
        let mut injected = ChatMessage::user("a comment arrived mid-turn");
        injected.turn_id = Some("turn-1".to_string());
        injected.pending_job_id = Some("pending-2".to_string());
        let mut old_image =
            ChatMessage::user("<injected-tool-result-image>\n[IMAGE:data:image/png;base64,x]");
        old_image.turn_id = Some("turn-1".to_string());
        let mut history = vec![ChatMessage::system("context"), launch, old_image, injected];
        for i in 0..30 {
            history.push(tool_frame(&format!("call_{i}")));
            history.push(ChatMessage::tool_result(&format!("call_{i}"), "result"));
        }
        let retained = select_midrun_retention_window(&history);
        assert_eq!(retained[0].content, "implement the feature");
        assert_eq!(retained[1].content, "a comment arrived mid-turn");
        assert!(
            !retained
                .iter()
                .any(|m| m.content.contains("<injected-tool-result-image>")),
            "an old unbound user row is dropped with the rest of the history"
        );
        assert!(is_tool_call_frame(&retained[2]));
    }

    #[test]
    fn midrun_retention_keeps_short_histories_and_skips_the_system_block() {
        let history = vec![
            ChatMessage::system("context"),
            ChatMessage::user("task"),
            ChatMessage::assistant("answer"),
        ];
        let retained = select_midrun_retention_window(&history);
        assert_eq!(
            retained.iter().map(|m| m.role).collect::<Vec<_>>(),
            vec![ChatRole::User, ChatRole::Assistant]
        );
    }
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
    let parsed = serde_json::from_str::<serde_json::Value>(&message.content).ok();

    if message.role == ChatRole::Assistant
        && let Some(value) = parsed.as_ref()
        // Native-frame gate: producers always emit a "content" or "tool_calls" key; bare JSON
        // answers carry neither and stay plain text.
        && (value.get("content").is_some() || value.get("tool_calls").is_some())
    {
        let content = value
            .get("content")
            .and_then(serde_json::Value::as_str)
            .map(ToString::to_string);

        let (r, rc, rd) =
            crate::providers::reasoning::json_lossless_assistant_reasoning_fields(value);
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
mod answer_text_tests {
    use super::*;

    #[test]
    fn an_assistant_answer_text_drops_frames_and_decodes_payloads() {
        let tool_frame = crate::providers::reasoning::assistant_replay_payload(
            Some("calling a tool"),
            &[ToolCall {
                id: "call_1".to_string(),
                name: "read".to_string(),
                arguments: serde_json::json!({"path": "a"}),
            }],
            None,
        )
        .to_string();
        assert_eq!(
            SessionStore::assistant_answer_text(ChatRole::Assistant, &tool_frame),
            None,
            "a tool-call frame is not an answer"
        );
        let reasoned =
            crate::providers::reasoning::assistant_replay_payload(Some("the answer"), &[], None)
                .to_string();
        assert_eq!(
            SessionStore::assistant_answer_text(ChatRole::Assistant, &reasoned).as_deref(),
            Some("the answer"),
            "a native payload yields its bare text"
        );
        assert_eq!(
            SessionStore::assistant_answer_text(ChatRole::Assistant, "plain").as_deref(),
            Some("plain")
        );
        assert_eq!(
            SessionStore::assistant_answer_text(ChatRole::User, "plain"),
            None
        );
    }

    #[tokio::test]
    async fn a_round_task_counts_persisted_only_for_its_own_job_before_an_answer() {
        crate::util::test::init_test_stores().await;
        let agent = format!("unanswered_turn_{}", crate::generate_suffix());
        let conn = &crate::session::store().conn;
        let stored = crate::session::user_msg_with_ts("the task", None).content;
        crate::util::test::seed_session_row_with_round(
            conn,
            &agent,
            "user",
            &stored,
            Some("turn_round"),
            Some("round_job"),
        )
        .await;
        assert!(
            crate::session::store()
                .round_task_persisted(&agent, "round_job")
                .await,
            "a timestamp-wrapped task message is this round's landed task"
        );
        assert!(
            !crate::session::store()
                .round_task_persisted(&agent, "other_job")
                .await,
            "another round's task does not match"
        );
        crate::util::test::seed_session_row_with_identity(
            conn,
            &agent,
            "assistant",
            "the answer",
            Some("turn_round"),
            None,
        )
        .await;
        assert!(
            !crate::session::store()
                .round_task_persisted(&agent, "round_job")
                .await,
            "an answered turn is not a re-drive"
        );
        crate::util::test::seed_session_row_with_round(
            conn,
            &agent,
            "user",
            "a re-derived task",
            Some("turn_next"),
            Some("next_round"),
        )
        .await;
        crate::util::test::seed_session_row_with_identity(
            conn,
            &agent,
            "assistant",
            "an intermediate answer",
            Some("turn_next"),
            None,
        )
        .await;
        crate::util::test::seed_session_row_with_identity(
            conn,
            &agent,
            "user",
            "a comment that arrived mid-turn",
            Some("turn_next"),
            None,
        )
        .await;
        assert!(
            crate::session::store()
                .round_task_persisted(&agent, "next_round")
                .await,
            "an intermediate answer the turn continued past does not close the round"
        );
        assert!(
            crate::session::store()
                .completed_answer_for(&agent, "next_round")
                .await
                .expect("read the unfinished turn")
                .is_none(),
            "an intermediate answer is not the turn's final answer"
        );
        let tool_frame = crate::providers::reasoning::assistant_replay_payload(
            Some("calling a tool"),
            &[ToolCall {
                id: "call_1".to_string(),
                name: "read".to_string(),
                arguments: serde_json::json!({"path": "a"}),
            }],
            None,
        )
        .to_string();
        crate::util::test::seed_session_row_with_identity(
            conn,
            &agent,
            "assistant",
            &tool_frame,
            Some("turn_next"),
            None,
        )
        .await;
        assert!(
            crate::session::store()
                .round_task_persisted(&agent, "next_round")
                .await,
            "a turn interrupted at a tool frame is still a re-drive"
        );
        crate::util::test::seed_session_row_with_identity(
            conn,
            &agent,
            "assistant",
            "the final answer",
            Some("turn_next"),
            None,
        )
        .await;
        assert!(
            !crate::session::store()
                .round_task_persisted(&agent, "next_round")
                .await,
            "the final answer closes the round"
        );
        assert_eq!(
            crate::session::store()
                .completed_answer_for(&agent, "next_round")
                .await
                .expect("read the finished turn")
                .as_deref(),
            Some("the final answer")
        );
        crate::util::test::seed_session_row_with_identity(
            conn,
            &agent,
            "user",
            "a pending message in a stage turn",
            Some("turn_next"),
            Some("pending_in_stage"),
        )
        .await;
        assert_eq!(
            crate::session::store()
                .pending_job_ids_in_turn(&agent, "next_round")
                .await
                .expect("read the turn's pending envelopes"),
            vec!["pending_in_stage".to_string()],
            "a stage round marker is not a pending envelope"
        );
    }

    #[tokio::test]
    async fn a_pre_binding_stage_task_is_adopted_only_after_its_job_started() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let old = "2020-01-01T00:00:00+00:00";

        let agent = format!("legacy_round_{suffix}");
        let job = format!("legacy_round_job_{suffix}");
        conn.execute(
            "INSERT INTO jobs (id, kind, status, workspace_name, role, created_at, updated_at) \
             VALUES (?1, 'in_development', 'launched', 'ws', 'engineer', ?2, ?2)",
            params![job.as_str(), old],
        )
        .await
        .expect("seed the phase job");
        crate::util::test::seed_session_row_with_identity(
            conn,
            &agent,
            "user",
            "the legacy task",
            Some("turn_legacy"),
            None,
        )
        .await;
        assert!(
            crate::session::store()
                .round_task_persisted(&agent, &job)
                .await,
            "a pre-binding task row is adopted and the round resumes"
        );
        let bound = conn
            .query_optional(
                "SELECT round_job_id FROM sessions WHERE agent_id = ?1 AND turn_id = 'turn_legacy'",
                params![agent.as_str()],
                |row| row.get::<Option<String>>(0),
            )
            .await
            .expect("read the bound row")
            .flatten();
        assert_eq!(
            bound.as_deref(),
            Some(job.as_str()),
            "the row is stamped with the job"
        );

        let earlier_agent = format!("legacy_round_earlier_{suffix}");
        let later_job = format!("legacy_round_job_later_{suffix}");
        conn.execute(
            "INSERT INTO sessions (agent_id, role, content, created_at, turn_id) \
             VALUES (?1, 'user', 'an old task', ?2, 'turn_old_job')",
            params![earlier_agent.as_str(), old],
        )
        .await
        .expect("seed the earlier round's task");
        conn.execute(
            "INSERT INTO jobs (id, kind, status, workspace_name, role, created_at, updated_at) \
             VALUES (?1, 'in_development', 'launched', 'ws', 'engineer', ?2, ?2)",
            params![later_job.as_str(), crate::db::now().as_str()],
        )
        .await
        .expect("seed the later phase job");
        assert!(
            !crate::session::store()
                .round_task_persisted(&earlier_agent, &later_job)
                .await,
            "an earlier round's unanswered task is not adopted by a new job"
        );

        let pre_turn_agent = format!("legacy_round_pre_turn_{suffix}");
        let pre_turn_job = format!("legacy_round_job_pre_turn_{suffix}");
        conn.execute(
            "INSERT INTO jobs (id, kind, status, workspace_name, role, created_at, updated_at) \
             VALUES (?1, 'in_development', 'launched', 'ws', 'engineer', ?2, ?2)",
            params![pre_turn_job.as_str(), old],
        )
        .await
        .expect("seed the pre-turn phase job");
        conn.execute(
            "INSERT INTO sessions (agent_id, role, content, created_at) \
             VALUES (?1, 'user', 'a pre-turn task', ?2)",
            params![pre_turn_agent.as_str(), crate::db::now().as_str()],
        )
        .await
        .expect("seed the pre-turn task");
        assert!(
            crate::session::store()
                .round_task_persisted(&pre_turn_agent, &pre_turn_job)
                .await,
            "a pre-turn-id task row is adopted and given a turn"
        );
        let turn = conn
            .query_optional(
                "SELECT turn_id FROM sessions WHERE agent_id = ?1",
                params![pre_turn_agent.as_str()],
                |row| row.get::<Option<String>>(0),
            )
            .await
            .expect("read the adopted turn")
            .flatten();
        assert!(turn.is_some(), "the adopted task carries a turn id");
    }
}
