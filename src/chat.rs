//! The chat layer over the one message log: a user's visible log, its state, and sending.
//!
//! A user's chat is their `assistant` conversation; the visible log is `messages` rows where the
//! user is a party — their own request rows (`sender = user:<name>`, `is_request = true`,
//! addressed to their `assistant` conversation, on a chat surface) and rows to them (`addressee =
//! user:<name>`, any channel but the silent `agents_api`). Log order is the row's own time
//! (`created_at`, compared parsed) then its id; threads are chains of the row link (`parent` when
//! present, else `reply_to`) to a root.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use anyhow::{Context as _, Result};
use serde_json::Value;

use crate::agent_messages::{self, AgentMessage, NewMessage, SYSTEM};
use crate::channels::{ChannelMessage, DeliveryRef, ReplyReference};
use crate::conversations::{self, Conversation, Kind, NewConversation};
use crate::db::{self, Connection};

/// The chat API channel: `mahbot chat send as` / `mahbot chat send to`. Chat — visible, mirrored.
pub(crate) const CHANNEL_CHAT_API: &str = "chat_api";
/// The silent agents API channel: `mahbot agents send`. Not chat: not in the log, not delivered,
/// not broadcast.
pub(crate) const CHANNEL_AGENTS_API: &str = "agents_api";
/// Rows one `history`/GUI read returns by default.
pub(crate) const DEFAULT_LIMIT: i64 = 30;
/// The most rows one explicit request may return.
pub(crate) const MAX_LIMIT: i64 = 1000;

pub(crate) const DIRECTION_USER: &str = "user";
pub(crate) const DIRECTION_AGENT: &str = "agent";
pub(crate) const DIRECTION_SYSTEM: &str = "system";

/// Whether `channel` is the silent channel: a row on it is not chat (no visible log entry, no
/// delivery, no broadcast).
#[must_use]
pub(crate) fn is_silent_channel(channel: &str) -> bool {
    channel == CHANNEL_AGENTS_API
}

/// The visible-log predicate over `messages`: `?1` is `user:<name>`, `?2` the user's Assistant
/// conversation id. The one rule every reader of the log uses — the log itself, its anchors, the
/// reply-to check and the media sweep.
#[must_use]
pub(crate) fn visible_sql() -> String {
    format!(
        "(sender = ?1 AND is_request = 1 AND addressee = ?2 AND channel <> '' \
          AND channel <> '{CHANNEL_AGENTS_API}') \
         OR (addressee = ?1 AND channel <> '{CHANNEL_AGENTS_API}')"
    )
}

/// The divider a human-readable rendition shows between a message's burst parts.
pub(crate) const BURST_DIVIDER: &str = "\n\n---\n\n";

/// Split one stored message into its burst parts at the service separator.
#[must_use]
pub(crate) fn burst_parts(text: &str) -> Vec<&str> {
    text.split(crate::channels::GROUP_PART_SEPARATOR).collect()
}

/// One message's text for a human: burst parts separated by their own divider line, the service
/// separator line never shown.
#[must_use]
pub(crate) fn human_text(text: &str) -> String {
    burst_parts(text).join(BURST_DIVIDER)
}

/// One visible log row, as the GUI and `mahbot chat history` show it.
#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub id: i64,
    /// `user`, `agent` or `system`.
    pub direction: &'static str,
    /// The bubble text: the enrichment's display copy when there is one, else the row's text.
    pub display: String,
    pub created_at: String,
    pub finished_at: Option<String>,
    pub channel: String,
    pub status: String,
    pub reply_to: Option<i64>,
    /// The root row id of this row's thread.
    pub thread: i64,
    /// The sender conversation's role (`Conversation::role()`), absent for user/system rows.
    pub role: Option<String>,
}

/// The user's Assistant conversation, looked up and never created.
async fn assistant_of(conn: &Connection, user: &str) -> Result<Option<Conversation>> {
    conversations::find_named(conn, &NewConversation::new(Kind::Assistant).account(user)).await
}

/// Refuse an account that does not exist: `history`, `state` and `send` all address a real one.
async fn require_account(user: &str) -> Result<()> {
    anyhow::ensure!(
        crate::users::account_exists(user).await,
        "no account named `{user}`"
    );
    Ok(())
}

/// Whether `row` belongs to `user`'s chat in any way (visible or not): the user's own row, a row
/// to the user, or a row addressed to the user's Assistant conversation.
fn belongs_to_chat(row: &AgentMessage, user: &str, assistant: Option<&Conversation>) -> bool {
    let user_addr = agent_messages::user_sender(user);
    row.sender == user_addr
        || row.addressee == user_addr
        || assistant.is_some_and(|conv| row.addressee == conv.id)
}

/// The row `id` when it is a visible row of `user`'s chat: a missing, invisible or foreign row is
/// `None`. The one rule for quoting a row into a bubble or the model prompt.
pub(crate) async fn visible_row(
    conn: &Connection,
    user: &str,
    id: i64,
) -> Result<Option<AgentMessage>> {
    let assistant = assistant_of(conn, user).await?;
    let assistant_id = assistant.as_ref().map_or("", |conv| conv.id.as_str());
    let rows = conn
        .query(
            &format!(
                "SELECT {} FROM messages WHERE id = ?3 AND ({})",
                agent_messages::MESSAGE_COLUMNS,
                visible_sql()
            ),
            db::params![agent_messages::user_sender(user), assistant_id, id],
        )
        .await?;
    match rows.first() {
        Some(row) => Ok(Some(agent_messages::from_row(row)?)),
        None => Ok(None),
    }
}

/// The row's own time as an instant (a missing or unreadable time sorts oldest).
fn instant(created_at: &str) -> Option<chrono::DateTime<chrono::Utc>> {
    db::parse_utc_timestamp(created_at).ok()
}

/// The bubble text of a row: the enrichment's display copy per part when it carries one, else the
/// row's own text. A single work part covers the whole text, even when the user typed the burst
/// separator line themselves.
fn display_text(row: &AgentMessage) -> String {
    let Some(parts) = row
        .work
        .as_ref()
        .and_then(|work| work.get("parts"))
        .and_then(Value::as_array)
    else {
        return row.text.clone();
    };
    let raw = burst_parts(&row.text);
    if parts.len() == 1 && raw.len() > 1 {
        return parts[0]
            .get("display")
            .and_then(Value::as_str)
            .map_or_else(|| row.text.clone(), str::to_string);
    }
    if parts.len() != raw.len() {
        return row.text.clone();
    }
    raw.iter()
        .enumerate()
        .map(|(index, part)| {
            parts[index]
                .get("display")
                .and_then(Value::as_str)
                .unwrap_or(part)
                .to_string()
        })
        .collect::<Vec<_>>()
        .join(crate::channels::GROUP_PART_SEPARATOR)
}

/// The role of the conversation that sent `row`, when a conversation sent it.
async fn sender_role(
    conn: &Connection,
    cache: &mut HashMap<String, Option<String>>,
    sender: &str,
) -> Result<Option<String>> {
    if agent_messages::is_system(sender) || agent_messages::sender_user(sender).is_some() {
        return Ok(None);
    }
    if let Some(role) = cache.get(sender) {
        return Ok(role.clone());
    }
    let role = conversations::get(conn, sender)
        .await?
        .and_then(|conv| conv.role())
        .map(|role| role.as_str().to_string());
    cache.insert(sender.to_string(), role.clone());
    Ok(role)
}

/// The thread root of row `start`: walk the row link (`parent`, else `reply_to`) to a row with no
/// link, a link to a missing row, or a cycle.
async fn thread_root(conn: &Connection, cache: &mut HashMap<i64, i64>, start: i64) -> Result<i64> {
    let mut chain = Vec::new();
    let mut seen = HashSet::new();
    let mut current = start;
    let root = loop {
        if let Some(&root) = cache.get(&current) {
            break root;
        }
        if !seen.insert(current) {
            break current;
        }
        chain.push(current);
        let link = conn
            .query_optional(
                "SELECT parent, reply_to FROM messages WHERE id = ?1",
                db::params![current],
                |row| {
                    Ok::<_, anyhow::Error>((row.get::<Option<i64>>(0)?, row.get::<Option<i64>>(1)?))
                },
            )
            .await?;
        let Some((parent, reply_to)) = link else {
            break current;
        };
        let Some(next) = parent.or(reply_to) else {
            break current;
        };
        let exists = conn
            .query("SELECT 1 FROM messages WHERE id = ?1", db::params![next])
            .await?;
        if exists.is_empty() {
            break current;
        }
        current = next;
    };
    for id in chain {
        cache.insert(id, root);
    }
    Ok(root)
}

/// The thread root and completion time of one stored row, as a history read reports them.
pub(crate) async fn row_metadata(row_id: i64) -> Result<(i64, Option<String>)> {
    let conn = &crate::session::store().conn;
    let mut cache = HashMap::new();
    let thread = thread_root(conn, &mut cache, row_id).await?;
    let finished_at = agent_messages::get(conn, row_id)
        .await?
        .and_then(|row| row.finished_at);
    Ok((thread, finished_at))
}

/// The visible log of `user` as ordered row ids, oldest first (by parsed `created_at`, tie id).
async fn visible_ids(conn: &Connection, user: &str, assistant_id: &str) -> Result<Vec<i64>> {
    let rows = conn
        .query(
            &format!(
                "SELECT id, created_at FROM messages WHERE {}",
                visible_sql()
            ),
            db::params![agent_messages::user_sender(user), assistant_id],
        )
        .await
        .context("read the visible chat log")?;
    let mut entries: Vec<(i64, Option<chrono::DateTime<chrono::Utc>>)> =
        Vec::with_capacity(rows.len());
    for row in &rows {
        let id: i64 = row.get(0)?;
        let created_at: String = row.get(1)?;
        entries.push((id, instant(&created_at)));
    }
    entries.sort_by(|left, right| left.1.cmp(&right.1).then_with(|| left.0.cmp(&right.0)));
    Ok(entries.into_iter().map(|(id, _)| id).collect())
}

/// Every row of the thread rooted at `root`: the root and every row whose link chain leads to it.
async fn thread_members(conn: &Connection, root: i64) -> Result<HashSet<i64>> {
    let mut seen = HashSet::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let children = conn
            .query_map_strict(
                "SELECT id FROM messages WHERE parent = ?1 OR reply_to = ?1",
                db::params![id],
                |row| row.get::<i64>(0),
            )
            .await?;
        stack.extend(children);
    }
    Ok(seen)
}

/// Turn ordered row ids into the log's [`ChatMessage`]s, decorating only the rows asked for: their
/// thread root, sender role and bubble text.
pub(crate) async fn decorate(conn: &Connection, ids: &[i64]) -> Result<Vec<ChatMessage>> {
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    let rows = conn
        .query(
            &format!(
                "SELECT {} FROM messages WHERE id IN ({})",
                agent_messages::MESSAGE_COLUMNS,
                db::sql_in_placeholders(ids.len())
            ),
            ids.iter()
                .map(|id| db::Value::from(*id))
                .collect::<Vec<_>>(),
        )
        .await
        .context("read the chat log rows")?;
    let mut by_id: HashMap<i64, AgentMessage> = HashMap::with_capacity(rows.len());
    for row in &rows {
        let row = agent_messages::from_row(row).context("read a chat log row")?;
        by_id.insert(row.id, row);
    }
    let mut threads: HashMap<i64, i64> = HashMap::new();
    let mut roles: HashMap<String, Option<String>> = HashMap::new();
    let mut out = Vec::with_capacity(ids.len());
    for id in ids {
        let Some(row) = by_id.get(id) else {
            continue;
        };
        let thread = thread_root(conn, &mut threads, row.id).await?;
        let role = sender_role(conn, &mut roles, &row.sender).await?;
        out.push(ChatMessage {
            id: row.id,
            direction: direction_of(row),
            display: display_text(row),
            created_at: row.created_at.clone(),
            finished_at: row.finished_at.clone(),
            channel: row.channel.clone(),
            status: row.status.as_str().to_string(),
            reply_to: row.reply_to,
            thread,
            role,
        });
    }
    Ok(out)
}

/// A visible row's direction: the user's own request is `user`, a row from `system` is `system`,
/// anything else is an `agent` answer.
fn direction_of(row: &AgentMessage) -> &'static str {
    if agent_messages::sender_user(&row.sender).is_some() && row.is_request {
        DIRECTION_USER
    } else if agent_messages::is_system(&row.sender) {
        DIRECTION_SYSTEM
    } else {
        DIRECTION_AGENT
    }
}

/// One `history` query.
#[derive(Debug, Clone)]
pub(crate) struct HistoryQuery {
    pub user: String,
    pub limit: Option<i64>,
    pub before: Option<i64>,
    pub after: Option<i64>,
    pub thread: Option<i64>,
}

/// Read `user`'s visible log by the one rule: default the last 30, `--limit` up to 1000,
/// `--before`/`--after` by position in the log, `--thread` one thread (any row of it).
pub(crate) async fn history(query: &HistoryQuery) -> Result<Vec<ChatMessage>> {
    if let Some(limit) = query.limit
        && !(1..=MAX_LIMIT).contains(&limit)
    {
        anyhow::bail!("--limit must be between 1 and {MAX_LIMIT}");
    }
    let limit = usize::try_from(query.limit.unwrap_or(DEFAULT_LIMIT)).unwrap_or(30);
    require_account(&query.user).await?;
    let conn = &crate::session::store().conn;
    let assistant = assistant_of(conn, &query.user).await?;
    let assistant_id = assistant.as_ref().map_or("", |conv| conv.id.as_str());
    let order = visible_ids(conn, &query.user, assistant_id).await?;
    let position = |id: i64, name: &str| -> Result<usize> {
        order
            .iter()
            .position(|candidate| *candidate == id)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "no visible message with id {id} in {}'s chat ({name})",
                    query.user
                )
            })
    };
    let after_pos = query.after.map(|id| position(id, "--after")).transpose()?;
    let before_pos = query
        .before
        .map(|id| position(id, "--before"))
        .transpose()?;
    let members = match query.thread {
        Some(anchor_id) => {
            let anchor = agent_messages::get(conn, anchor_id).await?.ok_or_else(|| {
                anyhow::anyhow!("no message with id {anchor_id} in {}'s chat", query.user)
            })?;
            if !belongs_to_chat(&anchor, &query.user, assistant.as_ref()) {
                anyhow::bail!("message {anchor_id} is not part of {}'s chat", query.user);
            }
            let mut cache = HashMap::new();
            let root = thread_root(conn, &mut cache, anchor_id).await?;
            Some(thread_members(conn, root).await?)
        }
        None => None,
    };
    let mut selected: Vec<i64> = order
        .into_iter()
        .enumerate()
        .filter(|(index, id)| {
            after_pos.is_none_or(|pos| *index > pos)
                && before_pos.is_none_or(|pos| *index < pos)
                && members.as_ref().is_none_or(|members| members.contains(id))
        })
        .map(|(_, id)| id)
        .collect();
    if selected.len() > limit {
        if query.after.is_some() {
            selected.truncate(limit);
        } else {
            selected.drain(..selected.len() - limit);
        }
    }
    decorate(conn, &selected).await
}

/// The chat state of one user: whether a turn runs, active rows, whether its agent is live, last
/// activity and the transcript counters.
#[derive(Debug, Clone)]
pub(crate) struct ChatState {
    pub user: String,
    pub conversation: Option<String>,
    pub activity_at: Option<String>,
    pub turn_running: bool,
    /// The Assistant conversation has a live turn or agent run right now.
    pub live: bool,
    pub active_rows: Vec<AgentMessage>,
    pub message_count: i64,
    pub token_length: i64,
    pub context_block_len: i64,
}

/// Read `user`'s chat state; a guest without an Assistant conversation has no chat yet (nothing is
/// created).
pub(crate) async fn state(user: &str) -> Result<ChatState> {
    require_account(user).await?;
    let conn = &crate::session::store().conn;
    let mut state = ChatState {
        user: user.to_string(),
        conversation: None,
        activity_at: None,
        turn_running: false,
        live: false,
        active_rows: Vec::new(),
        message_count: 0,
        token_length: 0,
        context_block_len: 0,
    };
    let Some(assistant) = assistant_of(conn, user).await? else {
        return Ok(state);
    };
    state.conversation = Some(assistant.id.clone());
    state.activity_at = Some(assistant.activity_at.clone());
    state.turn_running = crate::agent::conversation_loop::is_turn_live(&assistant.id);
    state.live = crate::agent::conversation_loop::is_live(&assistant.id);
    state.active_rows = agent_messages::unfinished_for(conn, &assistant.id).await?;
    if let Some(row) = conn
        .query_optional(
            "SELECT message_count, token_length, context_block_len \
             FROM session_metadata WHERE agent_id = ?1",
            db::params![assistant.id.as_str()],
            |row| {
                Ok::<_, anyhow::Error>((
                    row.get::<Option<i64>>(0)?.unwrap_or(0),
                    row.get::<Option<i64>>(1)?.unwrap_or(0),
                    row.get::<Option<i64>>(2)?.unwrap_or(0),
                ))
            },
        )
        .await?
    {
        state.message_count = row.0;
        state.token_length = row.1;
        state.context_block_len = row.2;
    }
    Ok(state)
}

/// The last typing state per account, fed by the channel typing broadcast.
static TYPING: std::sync::LazyLock<std::sync::Mutex<HashMap<String, bool>>> =
    std::sync::LazyLock::new(|| std::sync::Mutex::new(HashMap::new()));

/// Record an account's live typing state (the single typing cue).
pub(crate) fn note_typing(user: &str, is_typing: bool) {
    if let Ok(mut map) = TYPING.lock() {
        map.insert(user.to_string(), is_typing);
    }
}

/// Whether the account's assistant is typing right now.
#[must_use]
pub(crate) fn is_typing(user: &str) -> bool {
    TYPING
        .lock()
        .ok()
        .and_then(|map| map.get(user).copied())
        .unwrap_or(false)
}

/// What one `send as` / `send to` produced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SendOutcome {
    Accepted {
        row_id: i64,
    },
    /// The idempotency key was already accepted in this direction and account.
    Duplicate {
        row_id: i64,
    },
}

/// One `send as` / `send to` request.
#[derive(Debug, Clone)]
pub(crate) struct SendArgs {
    pub user: String,
    pub text: String,
    pub reply_to: Option<i64>,
    pub idempotency_key: Option<String>,
}

/// The inbound dedup key of a `chat send to`: direction `to` keeps it apart from the surface's
/// `send as` keys.
fn send_to_inbound_key(account: &str, key: &str) -> String {
    format!("inbound:{CHANNEL_CHAT_API}:{account}:to:{key}")
}

/// The inbound identity of a local surface send (`gui`, `voice`, `chat_api`): direction `as` keeps
/// it apart from `send to` and from every channel's own intake key.
#[must_use]
pub(crate) fn surface_inbound_id(account: &str, key: &str) -> String {
    format!("inbound:{CHANNEL_CHAT_API}:{account}:as:{key}")
}

/// The inbound identity of one channel send: `inbound:<channel>:<intake_account>:<key>`, the
/// channel's own composite intake key (an empty scope when the channel has no ledger account).
#[must_use]
pub(crate) fn channel_inbound_id(channel: &str, intake_account: Option<&str>, key: &str) -> String {
    format!(
        "inbound:{channel}:{}:{key}",
        intake_account.unwrap_or_default()
    )
}

/// Look up a row already accepted under `inbound_id`.
async fn row_by_inbound(conn: &Connection, inbound_id: &str) -> Result<Option<i64>> {
    conn.query_optional(
        "SELECT id FROM messages WHERE inbound_id = ?1 LIMIT 1",
        db::params![inbound_id],
        |row| row.get::<i64>(0),
    )
    .await
}

/// Insert one row inside the caller's transaction; a repeated `inbound_id` yields the already
/// accepted row's id as a [`SendOutcome::Duplicate`].
async fn insert_or_duplicate_tx(
    tx: &crate::db::TxGuard<'_>,
    msg: &NewMessage,
    inbound_id: Option<&str>,
) -> Result<SendOutcome> {
    if let Some(row_id) = agent_messages::insert_tx(tx, msg).await? {
        return Ok(SendOutcome::Accepted { row_id });
    }
    let existing = tx
        .query(
            "SELECT id FROM messages WHERE inbound_id = ?1 LIMIT 1",
            db::params![inbound_id],
        )
        .await?;
    let Some(row) = existing.first() else {
        anyhow::bail!("the repeated inbound id {inbound_id:?} has no stored row");
    };
    Ok(SendOutcome::Duplicate {
        row_id: row.get::<i64>(0)?,
    })
}

/// Refuse a `--reply-to` that is not a visible row of `user`'s chat.
pub(crate) async fn validate_reply_to(
    conn: &Connection,
    user: &str,
    reply_to: Option<i64>,
) -> Result<Option<i64>> {
    let Some(id) = reply_to else {
        return Ok(None);
    };
    let exists = conn
        .query("SELECT 1 FROM messages WHERE id = ?1", db::params![id])
        .await?;
    anyhow::ensure!(
        !exists.is_empty(),
        "no message with id {id} in {user}'s chat"
    );
    let assistant = assistant_of(conn, user).await?;
    let assistant_id = assistant.as_ref().map_or("", |conv| conv.id.as_str());
    let visible = conn
        .query(
            &format!(
                "SELECT 1 FROM messages WHERE id = ?3 AND ({})",
                visible_sql()
            ),
            db::params![agent_messages::user_sender(user), assistant_id, id],
        )
        .await?;
    anyhow::ensure!(
        !visible.is_empty(),
        "message {id} is not a visible message of {user}'s chat"
    );
    Ok(Some(id))
}

/// Broadcast one row's live event after commit.
fn broadcast_row(
    row: &AgentMessage,
    user: &str,
    content: &str,
    direction: crate::ChatDirection,
    role: Option<String>,
    correlation: Option<String>,
) {
    crate::channels::broadcast_chat_event(
        row.id,
        user,
        content,
        direction,
        &row.channel,
        row.status.as_str(),
        role,
        &crate::users::personal_workspace_name(user),
        correlation,
        row.reply_to,
        &row.created_at,
    );
}

/// The reply reference a row makes when replied to: the author's name or role label and a
/// normalized snippet of its text.
pub(crate) async fn reply_reference_of(
    conn: &Connection,
    row: &AgentMessage,
) -> Result<ReplyReference> {
    let author = if let Some(user) = agent_messages::sender_user(&row.sender) {
        user.to_string()
    } else if agent_messages::is_system(&row.sender) {
        "System".to_string()
    } else if let Some(conv) = conversations::get(conn, &row.sender).await? {
        conv.role_label()
    } else {
        "Agent".to_string()
    };
    Ok(ReplyReference::new(
        author.replace(['<', '>'], ""),
        crate::util::normalize_reply_text(&human_text(&display_text(row))),
    ))
}

/// After commit, broadcast one accepted user row to the GUI and mirror it to the user's other
/// channels, recording the delivered message ids on the row. Best-effort: a read or transport
/// failure is logged and never turns the accepted message into an error. `mirror` carries the
/// text to mirror.
pub(crate) async fn announce_user_row(
    conn: &Connection,
    row: &AgentMessage,
    user: &str,
    display: &str,
    mirror: &ChannelMessage,
    correlation: Option<String>,
) {
    broadcast_row(
        row,
        user,
        display,
        crate::ChatDirection::User,
        None,
        correlation,
    );
    let mut mirror_msg = mirror.clone();
    if let Some(target) = row.reply_to {
        match reply_reference_of_id(conn, target).await {
            Ok(reference) => mirror_msg.reply_reference = reference,
            Err(error) => {
                tracing::warn!(row_id = row.id, target, %error, "Failed to build a mirror reply quote");
            }
        }
    }
    let refs = crate::channels::mirror_to_user_channels(&mirror_msg).await;
    append_channel_refs(row.id, refs).await;
}

/// After commit, broadcast one user request row's new status to live chat subscribers. Only a
/// user's own request row on a live chat surface carries a status; every other row and a silent
/// channel are skipped. Called when a request row settles (`done` / `failed`): the other statuses
/// render no caption, so the GUI never goes stale without them.
pub(crate) fn announce_row_status(row: &AgentMessage, status: agent_messages::Status) {
    let Some(user) = agent_messages::sender_user(&row.sender) else {
        return;
    };
    if !row.is_request || row.channel.is_empty() || is_silent_channel(&row.channel) {
        return;
    }
    crate::channels::broadcast_chat_status(
        row.id,
        user,
        status.as_str(),
        &crate::users::personal_workspace_name(user),
    );
}

/// The reply reference of row `id`, when that row still exists.
async fn reply_reference_of_id(conn: &Connection, id: i64) -> Result<Option<ReplyReference>> {
    let Some(row) = agent_messages::get(conn, id).await? else {
        return Ok(None);
    };
    Ok(Some(reply_reference_of(conn, &row).await?))
}

/// After an accepted user row commits: read it back, broadcast it to the GUI and mirror it to the
/// user's other channels, then wake the assistant conversation. Best-effort: a read or transport
/// failure is logged and never turns the accepted message into an error or skips the wake.
pub(crate) async fn finish_accepted(
    conn: &Connection,
    row_id: i64,
    conv_id: &str,
    user: &str,
    display: &str,
    mirror: &ChannelMessage,
    correlation: Option<String>,
) {
    match agent_messages::get(conn, row_id).await {
        Ok(Some(row)) => {
            if !is_silent_channel(&row.channel) {
                announce_user_row(conn, &row, user, display, mirror, correlation).await;
            }
        }
        Ok(None) => {}
        Err(error) => tracing::warn!(row_id, %error, "Failed to read an accepted message row"),
    }
    agent_messages::wake(conv_id);
}

/// `mahbot chat send to`: a row to the user from `system` (`channel = chat_api`), terminal at once.
pub(crate) async fn send_to(args: &SendArgs) -> Result<SendOutcome> {
    anyhow::ensure!(!args.text.trim().is_empty(), "the message is empty");
    require_account(&args.user).await?;
    let conn = &crate::session::store().conn;
    let inbound_id = args
        .idempotency_key
        .as_deref()
        .map(|key| send_to_inbound_key(&args.user, key));
    if let Some(id) = inbound_id.as_deref()
        && let Some(row_id) = row_by_inbound(conn, id).await?
    {
        return Ok(SendOutcome::Duplicate { row_id });
    }
    let reply_to = validate_reply_to(conn, &args.user, args.reply_to).await?;
    let user = args.user.clone();
    let text = args.text.clone();
    let outcome = crate::db::write_tx(conn, move |tx| {
        let user = user.clone();
        let text = text.clone();
        let inbound_id = inbound_id.clone();
        Box::pin(async move {
            let message = NewMessage::new(agent_messages::user_sender(&user), SYSTEM, text)
                .request(false)
                .workspace(crate::users::personal_workspace_name(&user))
                .account(user.as_str())
                .channel(CHANNEL_CHAT_API)
                .reply_to(reply_to)
                .inbound_id(inbound_id.clone())
                .terminal();
            insert_or_duplicate_tx(tx, &message, inbound_id.as_deref()).await
        })
    })
    .await?;
    let SendOutcome::Accepted { row_id } = outcome else {
        return Ok(outcome);
    };
    match agent_messages::get(conn, row_id).await {
        Ok(Some(row)) => {
            let (arrived, lost, refs) =
                crate::channels::deliver_row(crate::channels::RowDelivery {
                    message_id: row_id,
                    user: &args.user,
                    text: &args.text,
                    channel: CHANNEL_CHAT_API,
                    status: row.status.as_str(),
                    direction: crate::ChatDirection::System,
                    role: None,
                    correlation: None,
                    reply_to: row.reply_to,
                    timestamp: &row.created_at,
                    workspaces: &[],
                })
                .await;
            append_channel_refs(row_id, refs).await;
            crate::agent::conversation_loop::announce_media_failures(&args.user, arrived, lost)
                .await;
        }
        Ok(None) => {}
        Err(error) => tracing::warn!(row_id, %error, "Failed to read a sent chat row"),
    }
    Ok(SendOutcome::Accepted { row_id })
}

/// One resolved attachment of a chat send: a head media object's staged file.
pub(crate) struct SendAttachment {
    pub kind: crate::surface::MediaKind,
    pub path: std::path::PathBuf,
    /// The staging directory name the file sits in (`attachment_dirs`).
    pub staging_dir: String,
}

/// One part of a chat send: its text, its resolved attachments, and the channel's quoted reply
/// reference.
pub(crate) struct SendPart {
    pub text: String,
    pub attachments: Vec<SendAttachment>,
    pub reply_reference: Option<ReplyReference>,
}

/// One unified chat send: the single write path for the GUI, the CLI, channels and wake-word.
pub(crate) struct SendRequest {
    pub user: String,
    /// The origin channel (`gui`, `chat_api`, `voice`, a transport's name).
    pub channel: String,
    pub parts: Vec<SendPart>,
    pub reply_to: Option<i64>,
    /// The fully-qualified inbound id derived from the caller's idempotency key, if any.
    pub inbound_id: Option<String>,
    pub correlation: Option<String>,
    pub attachment_limit: Option<u64>,
    /// Whether a failed send leaves the media it consumed in place (a surface client retries with
    /// the same references) rather than discarding the copies enrichment made (a channel re-stages
    /// from its ledger payload).
    pub retain_media_on_failure: bool,
}

/// What one unified send produced.
pub(crate) struct SendResult {
    pub outcome: SendOutcome,
    /// Enrichment notices for the sender, already persisted and broadcast head-side.
    pub notices: Vec<String>,
}

/// The row already accepted under `inbound_id`, if any.
pub(crate) async fn accepted_row_for_inbound(inbound_id: &str) -> Result<Option<i64>> {
    let conn = &crate::session::store().conn;
    row_by_inbound(conn, inbound_id).await
}

/// Remove the workspace copies enrichment saved when the send did not accept the message.
async fn remove_created_copies(paths: &[PathBuf]) {
    for path in paths {
        if let Err(error) = tokio::fs::remove_file(path).await
            && error.kind() != std::io::ErrorKind::NotFound
        {
            tracing::warn!(
                path = %path.display(),
                %error,
                "Failed to remove a send's saved copy"
            );
        }
    }
}

/// Remove the workspace copies enrichment made when a failed send leaves nothing for the sender to
/// retry with.
async fn discard_failed_copies(args: &SendRequest, created: &[PathBuf]) {
    if !args.retain_media_on_failure {
        remove_created_copies(created).await;
    }
}

/// The unified chat send: enrich every part (attachments, media, audio, voice), durably accept the
/// row, broadcast/mirror it and post the enrichment notices. The single write path for every
/// sender.
#[expect(clippy::too_many_lines)]
pub(crate) async fn send_chat(args: &SendRequest) -> Result<SendResult> {
    let workspace = crate::users::resolve_workspace_for_user_name(&args.user);
    let personal = crate::users::personal_workspace_name(&args.user);
    let conn = &crate::session::store().conn;
    // A reply target must be a visible row of this user's chat; refuse before enrichment consumes
    // or moves any staged media.
    let reply_to_row = validate_reply_to(conn, &args.user, args.reply_to).await?;
    let mut links = crate::channels::LinkBudget::per_message();
    let mut incoming_parts = Vec::with_capacity(args.parts.len());
    let mut pending_notices: Vec<String> = Vec::new();
    let mut created_copies: Vec<PathBuf> = Vec::new();
    let mut raw_parts = Vec::with_capacity(args.parts.len());
    for part in &args.parts {
        let markers = part
            .attachments
            .iter()
            .map(|attachment| {
                let token = attachment.kind.marker().token();
                format!("[{token}:{}]", attachment.path.display())
            })
            .collect::<Vec<_>>()
            .join("\n");
        let blocks: Vec<&str> = [
            (!markers.is_empty()).then_some(markers.as_str()),
            (!part.text.is_empty()).then_some(part.text.as_str()),
        ]
        .into_iter()
        .flatten()
        .filter(|block| !block.is_empty())
        .collect();
        let raw = blocks.join("\n\n");
        if raw.trim().is_empty() {
            continue;
        }
        raw_parts.push(raw.clone());
        let mut msg = ChannelMessage::new(&args.user, &args.channel, raw.clone());
        msg.workspace = workspace.name.clone();
        msg.attachment_limit = args.attachment_limit;
        msg.reply_reference = part.reply_reference.clone();
        let mut dirs: Vec<String> = Vec::new();
        for attachment in &part.attachments {
            if !dirs.contains(&attachment.staging_dir) {
                dirs.push(attachment.staging_dir.clone());
            }
        }
        msg.attachment_dirs = dirs;
        let enriched = crate::channels::enrich_message(&mut msg, Some(workspace.as_path())).await;
        let display_enriched = msg
            .display_content
            .clone()
            .unwrap_or_else(|| msg.content.clone());
        let display = if display_enriched == raw {
            raw.clone()
        } else {
            crate::util::strip_data_uris(&display_enriched)
        };
        pending_notices.extend(enriched.notices);
        created_copies.extend(enriched.created);
        incoming_parts.push(
            crate::channels::prepare_part(&mut msg, &raw, display, &mut links, enriched.model)
                .await,
        );
    }
    anyhow::ensure!(!incoming_parts.is_empty(), "the message is empty");
    let content = raw_parts
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .join(crate::channels::GROUP_PART_SEPARATOR);
    let work = crate::channels::incoming_work(&incoming_parts);

    #[cfg(test)]
    if crate::util::test::take_store_failure("chat_send") {
        discard_failed_copies(args, &created_copies).await;
        anyhow::bail!("injected chat send failure");
    }

    let inbound_id = args.inbound_id.clone();
    let user = args.user.clone();
    let channel = args.channel.clone();
    let personal_tx = personal.clone();
    let content_tx = content.clone();
    let inbound_id_tx = inbound_id.clone();
    let work_tx = work;
    let written = crate::db::write_tx(conn, move |tx| {
        let user = user.clone();
        let channel = channel.clone();
        let personal = personal_tx.clone();
        let content = content_tx.clone();
        let inbound_id = inbound_id_tx.clone();
        let work = work_tx.clone();
        Box::pin(async move {
            let assistant = agent_messages::assistant_conversation_tx(tx, &user).await?;
            let message = NewMessage::new(
                assistant.id.clone(),
                agent_messages::user_sender(&user),
                content,
            )
            .request(true)
            .workspace(personal)
            .account(user.as_str())
            .channel(channel)
            .work(work)
            .reply_to(reply_to_row)
            .inbound_id(inbound_id.clone());
            let outcome = insert_or_duplicate_tx(tx, &message, inbound_id.as_deref()).await?;
            Ok::<(String, SendOutcome), anyhow::Error>((assistant.id, outcome))
        })
    })
    .await;
    let (conv_id, outcome) = match written {
        Ok(result) => result,
        Err(error) => {
            discard_failed_copies(args, &created_copies).await;
            return Err(error);
        }
    };
    let row_id = match outcome {
        SendOutcome::Duplicate { .. } => {
            remove_created_copies(&created_copies).await;
            return Ok(SendResult {
                outcome,
                notices: Vec::new(),
            });
        }
        SendOutcome::Accepted { row_id } => row_id,
    };
    let display = incoming_parts
        .iter()
        .map(|part| part.display.as_str())
        .collect::<Vec<_>>()
        .join(crate::channels::GROUP_PART_SEPARATOR);
    let mut mirror_msg = ChannelMessage::new(&args.user, &args.channel, display.clone());
    mirror_msg.workspace = personal.clone();
    mirror_msg.reply_reference = incoming_parts
        .first()
        .and_then(|part| part.msg.reply_reference.clone());
    finish_accepted(
        conn,
        row_id,
        &conv_id,
        &args.user,
        &display,
        &mirror_msg,
        args.correlation.clone(),
    )
    .await;
    let mut notices = Vec::with_capacity(pending_notices.len());
    for notice in pending_notices {
        crate::channels::post_notice(&args.user, &args.channel, &notice, Some(row_id)).await;
        notices.push(notice);
    }
    Ok(SendResult {
        outcome: SendOutcome::Accepted { row_id },
        notices,
    })
}

/// Append delivered message ids to a row's `channel_refs`, best-effort after commit.
pub(crate) async fn append_channel_refs(row_id: i64, refs: Vec<DeliveryRef>) {
    if refs.is_empty() {
        return;
    }
    let conn = &crate::session::store().conn;
    let result = crate::db::write_tx(conn, move |tx| {
        let refs = refs.clone();
        Box::pin(async move {
            let existing = tx
                .query(
                    "SELECT channel_refs FROM messages WHERE id = ?1",
                    db::params![row_id],
                )
                .await?;
            let Some(row) = existing.first() else {
                return Ok::<(), anyhow::Error>(());
            };
            let raw: Option<String> = row.get(0)?;
            let mut list: Vec<Value> = raw
                .as_deref()
                .filter(|raw| !raw.is_empty())
                .and_then(|raw| serde_json::from_str::<Vec<Value>>(raw).ok())
                .unwrap_or_default();
            for reference in &refs {
                if let Ok(value) = serde_json::to_value(reference) {
                    list.push(value);
                }
            }
            tx.execute(
                "UPDATE messages SET channel_refs = ?1 WHERE id = ?2",
                db::params![serde_json::to_string(&list)?, row_id],
            )
            .await?;
            Ok(())
        })
    })
    .await;
    if let Err(error) = result {
        tracing::warn!(row_id, error = %error, "Failed to record a row's channel deliveries");
    }
}

/// Whether one `channel_refs` JSON list names the delivery `(channel, chat, message_id)`.
fn channel_ref_matches(raw: &str, channel: &str, chat: &str, message_id: i64) -> bool {
    let Ok(list) = serde_json::from_str::<Vec<Value>>(raw) else {
        return false;
    };
    list.iter().any(|entry| {
        entry.get("channel").and_then(Value::as_str) == Some(channel)
            && entry.get("chat").and_then(Value::as_str) == Some(chat)
            && entry.get("message_id").and_then(Value::as_i64) == Some(message_id)
    })
}

/// Find the user's row a channel reply answers, by `(channel, chat, message_id)` among the rows
/// the user is a party to; `None` when no delivery matches.
pub(crate) async fn row_for_channel_ref(
    conn: &Connection,
    user: &str,
    channel: &str,
    chat: &str,
    message_id: i64,
) -> Result<Option<i64>> {
    let user_addr = agent_messages::user_sender(user);
    let rows = conn
        .query(
            "SELECT id, channel_refs FROM messages \
             WHERE channel_refs IS NOT NULL AND (sender = ?1 OR addressee = ?1) \
             ORDER BY id DESC",
            db::params![user_addr.as_str()],
        )
        .await?;
    for row in &rows {
        let id: i64 = row.get(0)?;
        let raw: Option<String> = row.get(1)?;
        if raw
            .as_deref()
            .is_some_and(|raw| channel_ref_matches(raw, channel, chat, message_id))
        {
            return Ok(Some(id));
        }
    }
    Ok(None)
}

/// The text of a settled row for display: a row to the user's answer is its `text`; every other
/// row's answer is its `answer`.
#[must_use]
pub(crate) fn row_answer_text(row: &AgentMessage) -> String {
    if agent_messages::sender_user(&row.addressee).is_some() {
        return row.text.clone();
    }
    row.answer.clone().unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent_messages::NewMessage;
    use serde_json::json;

    async fn insert(msg: NewMessage) -> i64 {
        let conn = &crate::session::store().conn;
        crate::db::write_tx(conn, move |tx| {
            let msg = msg.clone();
            Box::pin(async move {
                Ok::<i64, anyhow::Error>(agent_messages::insert_tx(tx, &msg).await?.unwrap_or(0))
            })
        })
        .await
        .expect("insert message")
    }

    async fn assistant_for(user: &str) -> Conversation {
        let conn = &crate::session::store().conn;
        crate::db::write_tx(conn, |tx| {
            let user = user.to_string();
            Box::pin(async move { agent_messages::assistant_conversation_tx(tx, &user).await })
        })
        .await
        .expect("assistant conversation")
    }

    #[test]
    fn burst_parts_split_the_service_separator_and_human_text_uses_a_divider() {
        let text = format!(
            "first{}second{}third",
            crate::channels::GROUP_PART_SEPARATOR,
            crate::channels::GROUP_PART_SEPARATOR
        );
        assert_eq!(burst_parts(&text), ["first", "second", "third"]);
        assert_eq!(human_text(&text), "first\n\n---\n\nsecond\n\n---\n\nthird");
        assert_eq!(human_text("plain"), "plain");
    }

    #[tokio::test]
    async fn history_returns_the_visible_log_in_order_with_filters() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let user = format!("chat_log_{}", crate::generate_id());
        crate::users::store()
            .add_user(&user)
            .await
            .expect("add user");
        let admin = user.as_str();
        let assistant = assistant_for(admin).await;
        let personal = crate::users::personal_workspace_name(admin);
        let first = insert(
            NewMessage::new(
                assistant.id.clone(),
                agent_messages::user_sender(admin),
                "one",
            )
            .request(true)
            .workspace(personal.clone())
            .account(admin)
            .channel("gui"),
        )
        .await;
        let answer = insert(
            NewMessage::new(
                agent_messages::user_sender(admin),
                assistant.id.clone(),
                "two",
            )
            .request(false)
            .workspace(personal.clone())
            .account(admin)
            .channel("gui")
            .parent(Some(first))
            .terminal(),
        )
        .await;
        let reply = insert(
            NewMessage::new(
                assistant.id.clone(),
                agent_messages::user_sender(admin),
                "three",
            )
            .request(true)
            .workspace(personal.clone())
            .account(admin)
            .channel("telegram")
            .reply_to(Some(answer)),
        )
        .await;
        // Invisible rows: an automation request (empty channel), a silent row to the user, and a
        // row to the user on the silent channel.
        let automation = insert(
            NewMessage::new(assistant.id.clone(), SYSTEM, "automation")
                .request(true)
                .workspace(personal.clone())
                .account(admin),
        )
        .await;
        let _silent_to_user = insert(
            NewMessage::new(
                agent_messages::user_sender(admin),
                assistant.id.clone(),
                "silent",
            )
            .request(false)
            .workspace(personal.clone())
            .account(admin)
            .channel(CHANNEL_AGENTS_API)
            .terminal(),
        )
        .await;
        let notice_answer = insert(
            NewMessage::new(
                agent_messages::user_sender(admin),
                assistant.id.clone(),
                "answer to automation",
            )
            .request(false)
            .workspace(personal.clone())
            .account(admin)
            .parent(Some(automation))
            .terminal(),
        )
        .await;

        let all = history(&HistoryQuery {
            user: admin.to_string(),
            limit: None,
            before: None,
            after: None,
            thread: None,
        })
        .await
        .expect("history");
        let ids: Vec<i64> = all.iter().map(|message| message.id).collect();
        assert_eq!(
            ids,
            [first, answer, reply, notice_answer],
            "visible rows only, in order"
        );
        assert_eq!(all[0].direction, DIRECTION_USER);
        assert_eq!(all[1].direction, DIRECTION_AGENT);
        assert_eq!(all[1].role.as_deref(), Some("assistant"));
        assert_eq!(
            all[3].direction, DIRECTION_AGENT,
            "the automation answer is visible"
        );
        assert_eq!(all[3].channel, "", "an empty-channel answer is visible");
        assert_eq!(all[2].reply_to, Some(answer));
        assert_eq!(
            all[2].thread, first,
            "a reply joins the thread of the row it answers"
        );

        let last_one = history(&HistoryQuery {
            user: admin.to_string(),
            limit: Some(1),
            before: None,
            after: None,
            thread: None,
        })
        .await
        .unwrap();
        assert_eq!(last_one.len(), 1);
        assert_eq!(last_one[0].id, notice_answer);

        let after_first = history(&HistoryQuery {
            user: admin.to_string(),
            limit: Some(2),
            before: None,
            after: Some(first),
            thread: None,
        })
        .await
        .unwrap();
        let ids: Vec<i64> = after_first.iter().map(|message| message.id).collect();
        assert_eq!(
            ids,
            [answer, reply],
            "after takes the first N after the anchor"
        );

        let before_reply = history(&HistoryQuery {
            user: admin.to_string(),
            limit: None,
            before: Some(reply),
            after: None,
            thread: None,
        })
        .await
        .unwrap();
        let ids: Vec<i64> = before_reply.iter().map(|message| message.id).collect();
        assert_eq!(
            ids,
            [first, answer],
            "before takes the rows older than the anchor"
        );

        let thread = history(&HistoryQuery {
            user: admin.to_string(),
            limit: None,
            before: None,
            after: None,
            thread: Some(automation),
        })
        .await
        .unwrap();
        let ids: Vec<i64> = thread.iter().map(|message| message.id).collect();
        assert_eq!(
            ids,
            [notice_answer],
            "an invisible automation root anchors its thread"
        );

        assert!(
            history(&HistoryQuery {
                user: admin.to_string(),
                limit: Some(0),
                before: None,
                after: None,
                thread: None,
            })
            .await
            .is_err()
        );
        assert!(
            history(&HistoryQuery {
                user: admin.to_string(),
                limit: Some(MAX_LIMIT + 1),
                before: None,
                after: None,
                thread: None,
            })
            .await
            .is_err()
        );
        assert!(
            history(&HistoryQuery {
                user: admin.to_string(),
                limit: None,
                before: Some(automation),
                after: None,
                thread: None,
            })
            .await
            .is_err(),
            "an invisible anchor is not a --before anchor"
        );
    }

    #[tokio::test]
    async fn send_to_is_idempotent_per_direction_and_account() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let admin = crate::users::ADMIN_USER_NAME;
        let args = SendArgs {
            user: admin.to_string(),
            text: "a message from outside".to_string(),
            reply_to: None,
            idempotency_key: Some("key-1".to_string()),
        };
        let first = send_to(&args).await.expect("send to");
        let SendOutcome::Accepted { row_id } = first else {
            panic!("first send must be accepted");
        };
        let row = agent_messages::get(&crate::session::store().conn, row_id)
            .await
            .unwrap()
            .expect("row");
        assert_eq!(row.sender, SYSTEM);
        assert_eq!(row.addressee, agent_messages::user_sender(admin));
        assert_eq!(row.channel, CHANNEL_CHAT_API);
        assert!(!row.is_request);
        assert_eq!(row.status, agent_messages::Status::Done);
        assert!(row.finished_at.is_some());

        let repeat = send_to(&args).await.expect("repeat send to");
        assert_eq!(repeat, SendOutcome::Duplicate { row_id });
        assert_ne!(
            surface_inbound_id(admin, "key-1"),
            send_to_inbound_key(admin, "key-1"),
            "a send-to key never collides with a surface send-as key"
        );
        assert_eq!(
            surface_inbound_id(admin, "key-1"),
            format!("inbound:chat_api:{admin}:as:key-1")
        );
        assert_eq!(
            channel_inbound_id("telegram", Some("bot-7"), "1_2"),
            "inbound:telegram:bot-7:1_2",
            "a channel's intake key keeps its pre-upgrade composite form"
        );
        assert_eq!(
            channel_inbound_id("slack", None, "7"),
            "inbound:slack::7",
            "an account-less channel keeps its pre-upgrade key form"
        );

        let bad_reply = send_to(&SendArgs {
            reply_to: Some(999_999_999),
            idempotency_key: None,
            ..args.clone()
        })
        .await;
        assert!(bad_reply.is_err(), "an unknown reply-to is refused");
    }

    #[tokio::test]
    async fn duplicate_send_after_enrichment_removes_its_saved_copies() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let user = format!("chat_dup_{}", crate::generate_id());
        crate::users::store()
            .add_user(&user)
            .await
            .expect("add user");
        let assistant = assistant_for(&user).await;
        let inbound_id = format!("inbound:telegram::{}", crate::generate_id());
        insert(
            NewMessage::new(
                assistant.id.clone(),
                agent_messages::user_sender(&user),
                "already accepted",
            )
            .request(true)
            .workspace(crate::users::personal_workspace_name(&user))
            .account(&user)
            .channel("telegram")
            .inbound_id(Some(inbound_id.clone())),
        )
        .await;
        let (dir, dir_name) = crate::staging::create_dir("telegram")
            .await
            .expect("staging dir");
        let file = dir.join("note.txt");
        tokio::fs::write(&file, b"hello")
            .await
            .expect("write staged");
        let result = send_chat(&SendRequest {
            user: user.clone(),
            channel: "telegram".to_string(),
            parts: vec![SendPart {
                text: format!("[FILE:{}]", file.display()),
                attachments: vec![SendAttachment {
                    kind: crate::surface::MediaKind::File,
                    path: file,
                    staging_dir: dir_name,
                }],
                reply_reference: None,
            }],
            reply_to: None,
            inbound_id: Some(inbound_id),
            correlation: None,
            attachment_limit: None,
            retain_media_on_failure: false,
        })
        .await
        .expect("send");
        assert!(matches!(result.outcome, SendOutcome::Duplicate { .. }));
        let uploads = crate::users::resolve_workspace_for_user_name(&user)
            .as_path()
            .join(crate::users::UPLOADS_DIR);
        let remaining: Vec<_> = std::fs::read_dir(&uploads)
            .map(|entries| entries.map(|entry| entry.unwrap().path()).collect())
            .unwrap_or_default();
        assert!(
            remaining.is_empty(),
            "a duplicate send removes the copy enrichment made: {remaining:?}"
        );
    }

    #[tokio::test]
    async fn assistant_delivery_passes_personal_and_relayed_workspace_roots() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let user = format!("media_roots_{}", crate::generate_id());
        crate::users::store()
            .add_user(&user)
            .await
            .expect("add user");
        let (spy, sent) = crate::util::test::SpyChannel::new("spy_media_roots_flow");
        crate::channels::CHANNEL_REGISTRY
            .get_or_init(crate::channels::ChannelRegistry::default)
            .register(std::sync::Arc::new(spy) as std::sync::Arc<dyn crate::channels::Channel>);
        crate::users::store()
            .bind_channel(&user, "spy_media_roots_flow", "chat-1")
            .await
            .expect("bind channel");
        crate::users::store()
            .update_channel_contact("spy_media_roots_flow", "chat-1", "chat-1")
            .await
            .expect("channel contact");

        let relay_path =
            crate::util::test::test_root().join(format!("relay_{}", crate::generate_id()));
        let relay_name = format!("relay_ws_{}", crate::generate_id());
        let relay = crate::util::test::create_test_workspace(
            relay_path.to_string_lossy().as_ref(),
            &relay_name,
        )
        .await;
        let personal_name = crate::users::personal_workspace_name(&user);
        let assistant = assistant_for(&user).await;
        insert(
            NewMessage::new(
                assistant.id.clone(),
                agent_messages::user_sender(&user),
                "first",
            )
            .request(true)
            .workspace(personal_name.clone())
            .account(&user)
            .channel("spy_media_roots_flow"),
        )
        .await;
        insert(
            NewMessage::new(
                assistant.id.clone(),
                agent_messages::user_sender(&user),
                "relayed",
            )
            .request(true)
            .workspace(relay_name.clone())
            .account(&user)
            .channel("spy_media_roots_flow"),
        )
        .await;
        agent_messages::drain(&assistant.id).await.expect("drain");
        let deliveries = agent_messages::complete_turn(
            &assistant.id,
            agent_messages::TurnResult::answered("[FILE:work/report.txt]"),
        )
        .await
        .expect("complete turn");
        crate::agent::conversation_loop::perform_deliveries(deliveries).await;

        let sent = sent.lock().expect("spy sent");
        assert_eq!(sent.len(), 1);
        assert_eq!(
            sent[0].file_roots,
            vec![
                crate::stored_workspace_path(&crate::users::personal_workspace_path(&user)),
                std::path::PathBuf::from(relay.path),
            ],
            "the personal workspace and the relayed workspace both anchor the delivery"
        );
    }

    #[tokio::test]
    async fn an_unknown_account_is_refused_by_history_and_state() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let missing = format!("nobody_{}", crate::generate_id());
        assert!(
            history(&HistoryQuery {
                user: missing.clone(),
                limit: None,
                before: None,
                after: None,
                thread: None,
            })
            .await
            .is_err(),
            "an unknown account is not an empty chat"
        );
        assert!(state(&missing).await.is_err());
    }

    #[tokio::test]
    async fn history_shows_the_bubble_display_copy_when_enrichment_has_one() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let user = format!("chat_display_{}", crate::generate_id());
        crate::users::store()
            .add_user(&user)
            .await
            .expect("add user");
        let assistant = assistant_for(&user).await;
        let work = json!({ "parts": [{ "display": "look [IMAGE:/durable/a.png]" }] });
        let id = insert(
            NewMessage::new(
                assistant.id.clone(),
                agent_messages::user_sender(&user),
                "look [IMAGE:/staged/a.png]",
            )
            .request(true)
            .workspace(crate::users::personal_workspace_name(&user))
            .account(&user)
            .channel("gui")
            .work(Some(work)),
        )
        .await;
        let messages = history(&HistoryQuery {
            user: user.clone(),
            limit: None,
            before: None,
            after: None,
            thread: None,
        })
        .await
        .expect("history");
        assert_eq!(messages[0].id, id);
        assert_eq!(messages[0].display, "look [IMAGE:/durable/a.png]");
        let stored = agent_messages::get(&crate::session::store().conn, id)
            .await
            .unwrap()
            .expect("stored row");
        assert_eq!(stored.text, "look [IMAGE:/staged/a.png]");
    }
    #[tokio::test]
    async fn state_reports_no_chat_yet_for_a_guest_without_a_conversation() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let guest = format!("guest_{}", crate::generate_id());
        crate::users::store()
            .add_user(&guest)
            .await
            .expect("add guest");
        let state = state(&guest).await.expect("state");
        assert!(state.conversation.is_none());
        assert_eq!(state.message_count, 0);
        assert!(!state.turn_running);
        assert!(state.active_rows.is_empty());
        assert!(
            crate::conversations::find_named(
                &crate::session::store().conn,
                &NewConversation::new(Kind::Assistant).account(&guest),
            )
            .await
            .unwrap()
            .is_none(),
            "state creates no conversation"
        );
    }

    #[tokio::test]
    async fn channel_refs_round_trip_finds_the_row_a_channel_reply_answers() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let user = format!("chat_refs_{}", crate::generate_id());
        crate::users::store()
            .add_user(&user)
            .await
            .expect("add user");
        let assistant = assistant_for(&user).await;
        let id = insert(
            NewMessage::new(
                assistant.id.clone(),
                agent_messages::user_sender(&user),
                "answer",
            )
            .request(false)
            .workspace(crate::users::personal_workspace_name(&user))
            .account(&user)
            .channel("gui")
            .terminal(),
        )
        .await;
        append_channel_refs(
            id,
            vec![DeliveryRef::new(
                "telegram",
                "-1001",
                Some("7".to_string()),
                42,
            )],
        )
        .await;
        let conn = &crate::session::store().conn;
        let lookup = |message_id: i64| {
            let user = user.clone();
            async move {
                row_for_channel_ref(conn, &user, "telegram", "-1001", message_id)
                    .await
                    .expect("lookup")
            }
        };
        assert_eq!(lookup(42).await, Some(id));
        assert_eq!(lookup(43).await, None);
    }

    #[tokio::test]
    async fn a_typed_burst_separator_with_one_work_part_shows_the_work_display() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let user = format!("chat_typed_sep_{}", crate::generate_id());
        crate::users::store()
            .add_user(&user)
            .await
            .expect("add user");
        let assistant = assistant_for(&user).await;
        let display = format!(
            "look [IMAGE:/durable/a.png]{}second",
            crate::channels::GROUP_PART_SEPARATOR
        );
        let work = json!({ "parts": [{ "display": display, "model": "MODEL" }] });
        let id = insert(
            NewMessage::new(
                assistant.id.clone(),
                agent_messages::user_sender(&user),
                format!(
                    "look [IMAGE:/staged/a.png]{}second",
                    crate::channels::GROUP_PART_SEPARATOR
                ),
            )
            .request(true)
            .workspace(crate::users::personal_workspace_name(&user))
            .account(&user)
            .channel("gui")
            .work(Some(work)),
        )
        .await;
        let messages = history(&HistoryQuery {
            user,
            limit: None,
            before: None,
            after: None,
            thread: None,
        })
        .await
        .expect("history");
        assert_eq!(messages[0].id, id);
        assert_eq!(messages[0].display, display);
        assert_eq!(
            human_text(&messages[0].display),
            "look [IMAGE:/durable/a.png]\n\n---\n\nsecond"
        );
    }
}
