//! The durable launch record (`launches` table): the **single home** of every launch fact.
//!
//! One row per launch, keyed by the launch id (the same id its outbox row carries). It holds the
//! role-definition snapshot taken at launch (name, identifier, prompt, tools), the destination
//! address, the asker reference, the extract schema, the chain membership/state, the launch-time
//! context (workspace, user, channel) and the suppression choice. The outbox (`pending_jobs`), a
//! job row and a branch session point at it by id; none of them keeps a copy.
//!
//! A row lives while something refers to it — a queued envelope (including a non-launch envelope
//! pinning it), a job row, a branch session pointer or message binding, another launch's asker
//! reference, or its chain record — and unreferenced rows are reclaimed by the sweep
//! ([`purge_orphans`]).

use std::collections::{HashMap, HashSet};

use anyhow::{Context, Result};

use crate::db::{self, Connection, Row, TxGuard, Value, params};
use crate::{Asker, Launch, Role};

// The one ordered launch-record column list: the SELECT lists and compile-time decode indices
// both read it, so a schema column cannot be added or reordered in one place and missed in
// another.
crate::columns! {
    LAUNCH_COLUMNS [LC] {
        ID            => "l.id",
        ROLE          => "l.role",
        NAME          => "l.name",
        IDENTIFIER    => "l.identifier",
        PROMPT        => "l.prompt",
        TOOLS         => "l.tools",
        AGENT_ID      => "l.agent_id",
        ASKER         => "l.asker",
        WORKSPACE_NAME => "l.workspace_name",
        USER_NAME     => "l.user_name",
        CHANNEL       => "l.channel",
        EXTRACT       => "l.extract",
        CHAIN         => "l.chain",
        SUPPRESSED    => "l.suppressed",
    }
}

/// The one SQL expression for a launch's destination falling back to a non-launch outbox row's
/// own target: launch rows leave `pending_jobs.target_agent_id` empty and derive it from the
/// record.
pub(crate) fn address_or_launch_sql(table_alias: &str, column: &str) -> String {
    format!("COALESCE(NULLIF(l.agent_id, ''), NULLIF({table_alias}.{column}, ''))")
}

const INSERT_SQL: &str = "INSERT INTO launches \
     (id, role, name, identifier, prompt, tools, agent_id, asker, asker_agent_id, \
      asker_launch_id, workspace_name, user_name, channel, extract, chain, chain_id, \
      suppressed, created_at) \
     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, \
      ?17, ?18) \
     ON CONFLICT(id) DO NOTHING";

fn text_or_null(value: Option<String>) -> Value {
    value.map_or(Value::Null, Value::Text)
}

fn insert_values(launch: &Launch) -> Result<Vec<Value>> {
    let id = launch
        .id
        .as_deref()
        .context("a launch record needs a durable id")?;
    let tools = serde_json::to_string(&launch.tools).context("serialize launches.tools")?;
    let asker = launch
        .reply_to
        .as_ref()
        .map(serde_json::to_string)
        .transpose()
        .context("serialize launches.asker")?;
    let asker_agent_id = launch.reply_to.as_ref().map(|asker| asker.agent_id.clone());
    let asker_launch_id = launch
        .reply_to
        .as_ref()
        .and_then(|asker| asker.launch_id.clone());
    let extract = launch
        .extract
        .as_ref()
        .map(crate::extract::Extract::canonical);
    let chain = launch
        .chain
        .as_ref()
        .map(serde_json::to_string)
        .transpose()
        .context("serialize launches.chain")?;
    let chain_id = launch.chain.as_ref().map(|chain| chain.id.clone());
    Ok(vec![
        Value::Text(id.to_string()),
        Value::Text(launch.role.as_str().to_string()),
        Value::Text(launch.name.clone()),
        text_or_null(launch.identifier.clone()),
        Value::Text(launch.prompt.clone()),
        Value::Text(tools),
        Value::Text(launch.agent_id.clone()),
        text_or_null(asker),
        text_or_null(asker_agent_id),
        text_or_null(asker_launch_id),
        Value::Text(launch.workspace_name.clone()),
        Value::Text(launch.user_name.clone()),
        Value::Text(launch.channel.clone()),
        text_or_null(extract),
        text_or_null(chain),
        text_or_null(chain_id),
        Value::Integer(i64::from(launch.suppressed)),
        Value::Text(db::now()),
    ])
}

/// A launch record whose stored columns cannot be decoded — distinct from a storage read fault,
/// so the consumer refuses the one unreadable item instead of wedging the queue on it forever.
#[derive(Debug)]
struct CorruptLaunchRecord(anyhow::Error);

impl std::fmt::Display for CorruptLaunchRecord {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "unreadable launch record: {}", self.0)
    }
}

impl std::error::Error for CorruptLaunchRecord {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.0.root_cause())
    }
}

/// Whether a launch read failure is an unreadable stored row rather than a transient store fault.
pub(crate) fn is_corrupt_error(error: &anyhow::Error) -> bool {
    error
        .chain()
        .any(<dyn std::error::Error + 'static>::is::<CorruptLaunchRecord>)
}

fn decode_launch(row: &Row) -> Result<Launch> {
    decode_launch_inner(row).map_err(|error| anyhow::Error::new(CorruptLaunchRecord(error)))
}

fn decode_launch_inner(row: &Row) -> Result<Launch> {
    let role_text: String = row.get(COL_LC_ROLE)?;
    let role = role_text
        .parse::<Role>()
        .with_context(|| format!("unknown launch role '{role_text}'"))?;
    let tools_raw: String = row.get(COL_LC_TOOLS)?;
    let tools: Vec<String> =
        serde_json::from_str(&tools_raw).context("launches.tools is unreadable")?;
    let asker = row
        .get::<Option<String>>(COL_LC_ASKER)?
        .map(|raw| serde_json::from_str::<Asker>(&raw))
        .transpose()
        .context("launches.asker is unreadable")?
        .map(Box::new);
    let extract = crate::extract::Extract::from_stored(row.get::<Option<String>>(COL_LC_EXTRACT)?)?;
    let chain = row
        .get::<Option<String>>(COL_LC_CHAIN)?
        .map(|raw| {
            serde_json::from_str::<crate::launch::Chain>(&raw)
                .context("launches.chain is unreadable")
        })
        .transpose()?
        .map(Box::new);
    Ok(Launch {
        id: Some(row.get(COL_LC_ID)?),
        role,
        name: row.get(COL_LC_NAME)?,
        identifier: row.get(COL_LC_IDENTIFIER)?,
        prompt: row.get(COL_LC_PROMPT)?,
        tools,
        agent_id: row.get(COL_LC_AGENT_ID)?,
        reply_to: asker,
        chain,
        extract,
        workspace_name: row.get(COL_LC_WORKSPACE_NAME)?,
        user_name: row.get(COL_LC_USER_NAME)?,
        channel: row.get(COL_LC_CHANNEL)?,
        suppressed: row.get::<i64>(COL_LC_SUPPRESSED)? != 0,
    })
}

/// Persist `launch` by its id; a replay of the same launch never creates a second record.
pub(crate) async fn save(conn: &Connection, launch: &Launch) -> Result<()> {
    let id = launch.id.as_deref().unwrap_or("<missing>");
    conn.execute(INSERT_SQL, insert_values(launch)?)
        .await
        .with_context(|| format!("save launch record {id}"))?;
    Ok(())
}

/// [`save`] inside a caller-owned transaction.
pub(crate) async fn save_tx(tx: &TxGuard<'_>, launch: &Launch) -> Result<()> {
    let id = launch.id.as_deref().unwrap_or("<missing>");
    tx.execute(INSERT_SQL, insert_values(launch)?)
        .await
        .with_context(|| format!("save launch record {id}"))?;
    Ok(())
}

/// Replace an existing launch record with a fresh snapshot, inside a caller-owned transaction.
pub(crate) async fn replace_tx(tx: &TxGuard<'_>, launch: &Launch) -> Result<()> {
    let id = launch
        .id
        .as_deref()
        .context("a launch record needs a durable id")?;
    tx.execute("DELETE FROM launches WHERE id = ?1", params![id])
        .await
        .with_context(|| format!("clear the previous launch record {id}"))?;
    save_tx(tx, launch).await
}

/// The whole durable record `id`, or `None` when none stands under that id.
pub(crate) async fn get(conn: &Connection, id: &str) -> Result<Option<Launch>> {
    let rows = conn
        .query(
            &format!("SELECT {LAUNCH_COLUMNS} FROM launches l WHERE l.id = ?1"),
            params![id],
        )
        .await
        .context("read a launch record")?;
    rows.first().map(decode_launch).transpose()
}

/// [`get`] inside a caller-owned transaction.
pub(crate) async fn get_tx(tx: &TxGuard<'_>, id: &str) -> Result<Option<Launch>> {
    let rows = tx
        .query(
            &format!("SELECT {LAUNCH_COLUMNS} FROM launches l WHERE l.id = ?1"),
            params![id],
        )
        .await
        .context("read a launch record")?;
    rows.first().map(decode_launch).transpose()
}

/// Whether a launch record stands under `id`, without decoding its payload.
pub(crate) async fn exists(conn: &Connection, id: &str) -> Result<bool> {
    Ok(conn
        .query_optional("SELECT 1 FROM launches WHERE id = ?1", params![id], |_| {
            Ok::<(), anyhow::Error>(())
        })
        .await
        .context("check a launch record")?
        .is_some())
}

/// Detach every launch belonging to `chain_id` so the sweep can reclaim the unreferenced ones.
/// Launches still referenced by a session, queued envelope or job row survive the sweep.
pub(crate) async fn detach_chain_launches_tx(tx: &TxGuard<'_>, chain_id: &str) -> Result<()> {
    tx.execute(
        "UPDATE launches SET chain_id = NULL WHERE chain_id = ?1",
        params![chain_id],
    )
    .await
    .context("detach a chain's launches")?;
    Ok(())
}

/// The launch a branch session is currently working on, through its session pointer.
pub(crate) async fn session_launch(conn: &Connection, agent_id: &str) -> Result<Option<Launch>> {
    let launch_id: Option<String> = conn
        .query_optional(
            "SELECT launch_id FROM session_metadata WHERE agent_id = ?1",
            params![agent_id],
            |row| row.get::<Option<String>>(0),
        )
        .await
        .context("read a session's launch pointer")?
        .flatten();
    let Some(launch_id) = launch_id else {
        return Ok(None);
    };
    get(conn, &launch_id).await
}

/// The launch a recovered conversation was working on, and where it came from.
pub(crate) struct RecoveryLaunch {
    pub launch: Option<Launch>,
    /// The pending envelope bound to the last user message, when it has one.
    pub pending_id: Option<String>,
    /// The launch is the conversation's own launch envelope (or legacy message binding), so a
    /// recovery keeps its full chain/extract/suppression.
    pub bound_to_message: bool,
    /// A queued non-launch envelope pinned this launch as its delegation view.
    pub pinned_from_envelope: bool,
}

impl RecoveryLaunch {
    /// Whether the retry job must carry the launch id to the consumer.
    pub(crate) fn pin_on_retry(&self) -> bool {
        self.bound_to_message || self.pinned_from_envelope
    }
}

/// The pending envelope of the newest turn's owning message and its launch references.
struct RecoveryPending {
    id: String,
    launch_id: Option<String>,
    pinned_launch_id: Option<String>,
}

/// The pending envelope of the newest turn's owning message, chosen by boot replay's ownership
/// rule except that a reclaimed envelope still owns its turn: its id remains the turn's settlement
/// and report identity. A stage round marker blocks a note from owning the turn but is not itself
/// a pending envelope.
async fn recovery_pending_id(conn: &Connection, agent_id: &str) -> Result<Option<RecoveryPending>> {
    let (turn_id, envelopes) = crate::session::newest_turn_pending_ids(conn, agent_id)
        .await
        .context("read a recovered conversation's newest turn")?;
    if turn_id.is_some() {
        let kinds = HashMap::new();
        let launch_contracts = HashMap::new();
        let owner = crate::jobs::owning_envelope(envelopes.iter().map(|entry| {
            (
                entry.id.as_str(),
                crate::jobs::envelope_role(&kinds, &launch_contracts, entry, true),
            )
        }));
        let Some(owner) = owner else {
            return Ok(None);
        };
        let refs = conn
            .query_optional(
                "SELECT launch_id, pinned_launch_id FROM pending_jobs WHERE id = ?1",
                params![owner],
                |row| {
                    Ok::<_, anyhow::Error>((
                        row.get::<Option<String>>(0)?,
                        row.get::<Option<String>>(1)?,
                    ))
                },
            )
            .await
            .context("read a recovered conversation's pending envelope")?;
        let (launch_id, pinned_launch_id) = refs.unwrap_or((None, None));
        return Ok(Some(RecoveryPending {
            id: owner.to_string(),
            launch_id,
            pinned_launch_id,
        }));
    }
    let legacy = conn
        .query_optional(
            "SELECT s.pending_job_id, p.launch_id, p.pinned_launch_id FROM sessions s \
             LEFT JOIN pending_jobs p ON p.id = s.pending_job_id \
             WHERE s.agent_id = ?1 AND s.role = 'user' AND s.pending_job_id IS NOT NULL \
             ORDER BY s.id DESC LIMIT 1",
            params![agent_id],
            |row| {
                Ok::<_, anyhow::Error>((
                    row.get::<Option<String>>(0)?,
                    row.get::<Option<String>>(1)?,
                    row.get::<Option<String>>(2)?,
                ))
            },
        )
        .await
        .context("read a recovered conversation's last launch binding")?;
    Ok(legacy.and_then(|(id, launch_id, pinned_launch_id)| {
        id.map(|id| RecoveryPending {
            id,
            launch_id,
            pinned_launch_id,
        })
    }))
}

/// The launch a recovered conversation was working on: the launch of the newest turn's owning
/// envelope (a mid-turn note shares the turn but owns no launch), else the branch session's
/// current launch pointer as a delegation view — no chain, extract or suppression inherited.
pub(crate) async fn launch_for_recovery(
    conn: &Connection,
    agent_id: &str,
) -> Result<RecoveryLaunch> {
    let pending = recovery_pending_id(conn, agent_id).await?;
    let pending_id = pending.as_ref().map(|pending| pending.id.clone());
    let from_pending = if let Some(pending) = pending.as_ref() {
        match (
            pending.launch_id.as_deref(),
            pending.pinned_launch_id.as_deref(),
        ) {
            (Some(launch_id), _) => Some((get(conn, launch_id).await?, true, false)),
            (None, Some(pinned)) => Some((
                get(conn, pinned)
                    .await?
                    .map(|launch| launch.delegation_snapshot()),
                false,
                true,
            )),
            _ => get(conn, &pending.id)
                .await?
                .map(|launch| (Some(launch), true, false)),
        }
    } else {
        None
    };
    if let Some((launch, bound_to_message, pinned_from_envelope)) = from_pending {
        return Ok(RecoveryLaunch {
            launch,
            pending_id,
            bound_to_message,
            pinned_from_envelope,
        });
    }
    Ok(RecoveryLaunch {
        launch: session_launch(conn, agent_id)
            .await?
            .map(|launch| launch.delegation_snapshot()),
        pending_id,
        bound_to_message: false,
        pinned_from_envelope: false,
    })
}

/// Advance the pointer of a session that already exists. A pending-only branch has no session row
/// yet: the first message appends the pointer atomically with the row, so stopping it leaves no
/// context-less empty session behind. Returns whether a row was pointed. The launch it replaces is
/// reclaimed by the sweep once nothing else refers to it.
pub(crate) async fn point_existing_session_launch_tx(
    tx: &TxGuard<'_>,
    agent_id: &str,
    launch_id: &str,
) -> Result<bool> {
    let updated = tx
        .execute(
            "UPDATE session_metadata SET launch_id = ?1 WHERE agent_id = ?2",
            params![launch_id, agent_id],
        )
        .await
        .context("record a session's current launch")?;
    Ok(updated > 0)
}

/// Point a test session at its launch, creating its metadata row when the fixture has none.
#[cfg(test)]
pub(crate) async fn set_session_launch_tx(
    tx: &TxGuard<'_>,
    agent_id: &str,
    launch_id: &str,
) -> Result<()> {
    let now = db::now();
    tx.upsert_row(
        "UPDATE session_metadata SET launch_id = ?1 WHERE agent_id = ?2",
        || params![launch_id, agent_id],
        "INSERT INTO session_metadata (agent_id, last_activity, launch_id) \
         VALUES (?1, ?2, ?3) ON CONFLICT(agent_id) DO NOTHING",
        params![agent_id, now.as_str(), launch_id],
    )
    .await
    .context("record a session's current launch")?;
    Ok(())
}

/// Clear the schema a launch's answer was delivered under: its fragment is spent.
pub(crate) async fn clear_extract(conn: &Connection, id: &str) -> Result<()> {
    conn.execute(
        "UPDATE launches SET extract = NULL WHERE id = ?1",
        params![id],
    )
    .await
    .context("clear a spent launch schema")?;
    Ok(())
}

/// The branches launched with the custom role named `name`, through the launch records'
/// snapshots: only custom-role addresses kept alive by a session, a queued launch envelope or a
/// queued envelope pinning the launch, never an internal ticket stage or a launch kept alive only
/// by a settled job receipt. The one branch query shared by role deletion and agent resolution.
pub(crate) async fn branches_of_role(conn: &Connection, name: &str) -> Result<Vec<String>> {
    let rows = conn
        .query(
            "SELECT DISTINCT l.agent_id FROM launches l \
             WHERE l.role = ?1 AND l.name = ?2 \
             AND (EXISTS (SELECT 1 FROM session_metadata sm WHERE sm.agent_id = l.agent_id) \
               OR EXISTS (SELECT 1 FROM pending_jobs p \
                          WHERE p.id = l.id OR p.launch_id = l.id \
                             OR p.pinned_launch_id = l.id)) \
             ORDER BY l.agent_id",
            params![Role::Custom.as_str(), name],
        )
        .await
        .context("list a custom role's launch branches")?;
    let mut branches = Vec::with_capacity(rows.len());
    for row in &rows {
        let agent_id: String = row.get(0)?;
        if crate::address::AgentAddress::parse(&agent_id)
            .is_some_and(|address| address.is_custom_role())
        {
            branches.push(agent_id);
        }
    }
    Ok(branches)
}

/// The launch of the pending outbox row `id`, when that row carries a launch.
pub(crate) async fn pending_launch(conn: &Connection, id: &str) -> Result<Option<Launch>> {
    conn.query_optional(
        &format!(
            "SELECT {LAUNCH_COLUMNS} FROM launches l \
             JOIN pending_jobs p ON p.launch_id = l.id WHERE p.id = ?1"
        ),
        params![id],
        decode_launch,
    )
    .await
    .context("read a pending launch record")
}

/// Every pending launch of `agent_id`, oldest first.
pub(crate) async fn pending_launches_for(conn: &Connection, agent_id: &str) -> Result<Vec<Launch>> {
    let rows = conn
        .query(
            &format!(
                "SELECT {LAUNCH_COLUMNS} FROM launches l \
                 JOIN pending_jobs p ON p.launch_id = l.id \
                 WHERE l.agent_id = ?1 ORDER BY p.created_at, p.id"
            ),
            params![agent_id],
        )
        .await
        .context("list a conversation's pending launches")?;
    rows.iter().map(decode_launch).collect()
}

/// Every pending launch row, oldest first.
pub(crate) async fn all_pending_launches(conn: &Connection) -> Result<Vec<Launch>> {
    let rows = conn
        .query(
            &format!(
                "SELECT {LAUNCH_COLUMNS} FROM launches l \
                 JOIN pending_jobs p ON p.launch_id = l.id ORDER BY p.created_at, p.id"
            ),
            (),
        )
        .await
        .context("list pending launch records")?;
    rows.iter().map(decode_launch).collect()
}

/// Every pending launch whose asker is `caller`, oldest first: the dispatches a conversation is
/// waiting on, read from the launch records rather than from serialized envelope text.
pub(crate) async fn pending_dispatches_asked_by(
    conn: &Connection,
    caller: &str,
) -> Result<Vec<Launch>> {
    let rows = conn
        .query(
            &format!(
                "SELECT {LAUNCH_COLUMNS} FROM launches l \
                 JOIN pending_jobs p ON p.launch_id = l.id \
                 WHERE l.asker_agent_id = ?1 ORDER BY p.created_at, p.id"
            ),
            params![caller],
        )
        .await
        .context("list pending dispatches asked by a conversation")?;
    rows.iter().map(decode_launch).collect()
}

/// Which of `agent_ids` had `caller` as their asker, through the launch records.
pub(crate) async fn branches_asked_by(
    conn: &Connection,
    caller: &str,
    agent_ids: &[String],
) -> Result<HashSet<String>> {
    let mut asked = HashSet::new();
    if agent_ids.is_empty() {
        return Ok(asked);
    }
    let placeholders = (0..agent_ids.len())
        .map(|index| format!("?{}", index + 2))
        .collect::<Vec<_>>()
        .join(", ");
    let mut values = vec![Value::Text(caller.to_string())];
    values.extend(agent_ids.iter().cloned().map(Value::Text));
    let rows = conn
        .query(
            &format!(
                "{}SELECT DISTINCT l.agent_id FROM launches l \
                 WHERE l.asker_agent_id = ?1 AND l.agent_id IN ({placeholders}) \
                 AND l.id IN (SELECT id FROM kept)",
                kept_launches_cte_sql()
            ),
            values,
        )
        .await
        .context("read the asker of the branches asked about")?;
    for row in rows {
        if let Ok(agent_id) = row.get::<String>(0) {
            asked.insert(agent_id);
        }
    }
    Ok(asked)
}

/// The row families whose rows can keep a launch alive. The sweep builds its root reference
/// predicate from this one classification, so a new reference column cannot be forgotten in one
/// hand-mirrored guard.
#[derive(Debug, Clone, Copy)]
pub(crate) enum LaunchRefRow {
    Pending,
    Job,
    SessionMetadata,
    Message,
}

impl LaunchRefRow {
    const fn table(self) -> &'static str {
        match self {
            Self::Pending => "pending_jobs",
            Self::Job => "jobs",
            Self::SessionMetadata => "session_metadata",
            Self::Message => "sessions",
        }
    }

    const fn columns(self) -> &'static [&'static str] {
        match self {
            Self::Pending => &["launch_id", "pinned_launch_id"],
            Self::Job | Self::SessionMetadata => &["launch_id"],
            Self::Message => &["pending_job_id"],
        }
    }

    const fn chain_aware(self) -> bool {
        matches!(self, Self::Job)
    }
}

fn qualified_column(alias: &str, name: &str) -> String {
    if alias.is_empty() {
        name.to_string()
    } else {
        format!("{alias}.{name}")
    }
}

/// The SQL predicate that a row of `row` references the launch named by `id_expr`.
fn launch_targets_sql(row: LaunchRefRow, alias: &str, id_expr: &str) -> String {
    let columns = row
        .columns()
        .iter()
        .map(|column| format!("{} = {id_expr}", qualified_column(alias, column)))
        .collect::<Vec<_>>()
        .join(" OR ");
    if row.chain_aware() {
        format!(
            "({columns} OR ({} = '{}' AND EXISTS (SELECT 1 FROM launches target \
             WHERE target.id = {id_expr} AND target.chain_id = {})))",
            qualified_column(alias, "kind"),
            crate::jobs::CHAIN_KIND,
            qualified_column(alias, "id")
        )
    } else {
        format!("({columns})")
    }
}

/// Whether any surviving root row still references the launch named by `id_expr`.
fn launch_referenced_sql(id_expr: &str) -> String {
    let mut clauses = Vec::new();
    for (row, alias) in [
        (LaunchRefRow::Pending, "p"),
        (LaunchRefRow::Job, "j"),
        (LaunchRefRow::SessionMetadata, "sm"),
    ] {
        clauses.push(format!(
            "EXISTS (SELECT 1 FROM {} {alias} WHERE {})",
            row.table(),
            launch_targets_sql(row, alias, id_expr)
        ));
    }
    clauses.push(format!(
        "EXISTS (SELECT 1 FROM sessions s WHERE s.role = 'user' AND s.id = \
         (SELECT MAX(s2.id) FROM sessions s2 WHERE s2.agent_id = s.agent_id AND s2.role = 'user') \
         AND {})",
        launch_targets_sql(LaunchRefRow::Message, "s", id_expr)
    ));
    format!("({})", clauses.join(" OR "))
}

/// The recursive keep-set shared by the sweep and its readers: a launch survives when a root row
/// refers to it, plus every asker ancestor of a kept launch. A launch whose only mention is its
/// own asker reference seeds nothing and is not kept.
fn kept_launches_cte_sql() -> String {
    format!(
        "WITH RECURSIVE kept(id) AS ( \
         SELECT l.id FROM launches l WHERE {} \
         UNION SELECT l.asker_launch_id FROM launches l JOIN kept k ON l.id = k.id \
         WHERE l.asker_launch_id IS NOT NULL ) ",
        launch_referenced_sql("l.id")
    )
}

fn purge_sql() -> String {
    format!(
        "{}DELETE FROM launches WHERE id NOT IN (SELECT id FROM kept)",
        kept_launches_cte_sql()
    )
}

/// Delete launch records nothing refers to any more — the mark-and-sweep housekeeping loop
/// ([`crate::jobs::purge_expired_records`]) runs on its periodic pass.
pub(crate) async fn purge_orphans(conn: &Connection) -> Result<u64> {
    conn.execute(&purge_sql(), ())
        .await
        .context("purge unreferenced launch records")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn launch_id(launch: &Launch) -> &str {
        launch.id.as_deref().expect("test launch id")
    }

    fn sample(id: &str) -> Launch {
        Launch {
            id: Some(id.to_string()),
            role: Role::Custom,
            name: "briefer".to_string(),
            identifier: Some("night".to_string()),
            prompt: "brief it".to_string(),
            tools: vec!["edit".to_string()],
            agent_id: crate::address::AgentAddress::custom_role("briefer", Some("night")).id(),
            reply_to: Some(Box::new(Asker {
                launch_id: Some("asking_launch".to_string()),
                agent_id: "role_writer".to_string(),
                role: Role::Custom,
                name: "writer".to_string(),
                identifier: None,
                workspace: "ws".to_string(),
            })),
            chain: None,
            extract: None,
            workspace_name: "ws".to_string(),
            user_name: "admin".to_string(),
            channel: "gui".to_string(),
            suppressed: false,
        }
    }

    #[serial_test::serial(handover_records)]
    #[tokio::test]
    async fn a_launch_record_round_trips_and_a_replay_keeps_one_row() {
        crate::util::test::init_test_stores().await;
        let conn = &crate::session::store().conn;
        let launch = sample("lr_round_trip");
        let tx = conn.begin_tx().await.expect("begin the round-trip launch");
        save_tx(&tx, &launch).await.expect("save the launch");
        save_tx(&tx, &launch).await.expect("a replay is idempotent");
        let rows = tx
            .query("SELECT id FROM launches WHERE id = 'lr_round_trip'", ())
            .await
            .unwrap();
        assert_eq!(rows.len(), 1, "one launch id, one record");
        let read = get_tx(&tx, "lr_round_trip")
            .await
            .unwrap()
            .expect("the launch reads back");
        tx.commit().await.expect("commit the round-trip launch");
        assert_eq!(read.name, "briefer");
        assert_eq!(read.identifier.as_deref(), Some("night"));
        assert_eq!(read.prompt, "brief it");
        assert_eq!(read.tools, ["edit"]);
        assert_eq!(
            read.reply_to
                .as_deref()
                .map(|asker| asker.agent_id.as_str()),
            Some("role_writer")
        );
        assert_eq!(
            read.reply_to
                .as_deref()
                .and_then(|asker| asker.launch_id.clone()),
            Some("asking_launch".to_string())
        );
    }

    #[serial_test::serial(handover_records)]
    #[tokio::test]
    async fn a_session_points_at_its_launch_and_purge_waits_for_the_last_reference() {
        crate::util::test::init_test_stores().await;
        let conn = &crate::session::store().conn;
        let launch = sample("lr_pointer");
        let branch = launch.agent_id.clone();
        crate::util::test::save_launch_on_branch(&launch, &branch).await;
        assert_eq!(
            session_launch(conn, &branch)
                .await
                .unwrap()
                .and_then(|launch| launch.id),
            Some("lr_pointer".to_string())
        );
        purge_orphans(conn).await.unwrap();
        assert!(
            get(conn, "lr_pointer").await.unwrap().is_some(),
            "a session's pointer keeps the launch alive"
        );
        conn.execute(
            "DELETE FROM session_metadata WHERE agent_id = ?1",
            params![branch.as_str()],
        )
        .await
        .unwrap();
        purge_orphans(conn).await.unwrap();
        assert!(
            get(conn, "lr_pointer").await.unwrap().is_none(),
            "the launch goes with its last reference"
        );
    }

    #[serial_test::serial(handover_records)]
    #[tokio::test]
    async fn advancing_a_session_pointer_releases_the_replaced_launch_for_the_sweep() {
        crate::util::test::init_test_stores().await;
        let conn = &crate::session::store().conn;
        let first = sample("lr_pointer_replaced");
        let branch = first.agent_id.clone();
        crate::util::test::save_launch_on_branch(&first, &branch).await;
        let mut next = sample("lr_pointer_current");
        next.agent_id.clone_from(&branch);
        let tx = conn.begin_tx().await.unwrap();
        save_tx(&tx, &next).await.unwrap();
        assert!(
            point_existing_session_launch_tx(&tx, &branch, launch_id(&next))
                .await
                .unwrap()
        );
        tx.commit().await.unwrap();
        purge_orphans(conn).await.unwrap();
        assert!(
            get(conn, "lr_pointer_replaced").await.unwrap().is_none(),
            "after the pointer advances the replaced launch is no longer referenced and the sweep reclaims it"
        );
        assert!(
            get(conn, "lr_pointer_current").await.unwrap().is_some(),
            "the pointer keeps the current launch alive through the sweep"
        );
        assert_eq!(
            session_launch(conn, &branch)
                .await
                .unwrap()
                .and_then(|launch| launch.id),
            Some("lr_pointer_current".to_string())
        );
    }

    #[serial_test::serial(handover_records)]
    #[tokio::test]
    async fn role_deletion_finds_every_branch_launched_with_that_role() {
        crate::util::test::init_test_stores().await;
        let conn = &crate::session::store().conn;
        let role = format!("briefer_{}", crate::generate_suffix());
        let mut first = sample("lr_role_first");
        first.name.clone_from(&role);
        first.identifier = Some("one".to_string());
        first.agent_id = crate::address::AgentAddress::custom_role(&role, Some("one")).id();
        let mut second = first.clone();
        second.id = Some("lr_role_second".to_string());
        second.identifier = Some("two".to_string());
        second.agent_id = crate::address::AgentAddress::custom_role(&role, Some("two")).id();
        crate::util::test::save_launch_on_branch(&first, &first.agent_id).await;
        crate::util::test::save_launch_on_branch(&second, &second.agent_id).await;
        let mut staged = first.clone();
        staged.id = Some("lr_role_stage".to_string());
        staged.agent_id = crate::address::AgentAddress::ticket(
            "ticket_stage_role",
            format!("engineer~{}", role.replace('_', ".")),
        )
        .id();
        crate::util::test::save_launch_on_branch(&staged, &staged.agent_id).await;
        let mut gone = first.clone();
        gone.id = Some("lr_role_gone".to_string());
        gone.identifier = Some("gone".to_string());
        gone.agent_id = crate::address::AgentAddress::custom_role(&role, Some("gone")).id();
        save(conn, &gone).await.unwrap();
        let mut pinned_only = first.clone();
        pinned_only.id = Some("lr_role_pinned".to_string());
        pinned_only.identifier = Some("pinned".to_string());
        pinned_only.agent_id =
            crate::address::AgentAddress::custom_role(&role, Some("pinned")).id();
        let tx = conn.begin_tx().await.unwrap();
        crate::launch_record::save_tx(&tx, &pinned_only)
            .await
            .unwrap();
        tx.execute(
            "INSERT INTO pending_jobs (id, target_agent_id, pinned_launch_id, envelope, created_at) \
             VALUES ('lr_role_pinned_env', '', ?1, '{}', ?2)",
            params![launch_id(&pinned_only), db::now()],
        )
        .await
        .unwrap();
        tx.commit().await.unwrap();
        let branches = branches_of_role(conn, &role).await.unwrap();
        assert_eq!(branches.len(), 3);
        assert!(branches.contains(&first.agent_id));
        assert!(branches.contains(&second.agent_id));
        assert!(branches.contains(&pinned_only.agent_id));
        assert!(!branches.contains(&staged.agent_id));
        assert!(!branches.contains(&gone.agent_id));
        assert!(branches_of_role(conn, "other").await.unwrap().is_empty());
    }

    #[serial_test::serial(handover_records)]
    #[tokio::test]
    async fn purge_keeps_only_the_latest_user_message_binding() {
        crate::util::test::init_test_stores().await;
        let conn = &crate::session::store().conn;
        let branch = crate::address::AgentAddress::worker_branch(format!(
            "lr_latest_binding_{}",
            crate::generate_suffix()
        ))
        .id();
        let old = sample("lr_msg_old");
        let ancestor = sample("lr_msg_ancestor");
        let mut new = sample("lr_msg_new");
        if let Some(asker) = new.reply_to.as_mut() {
            asker.launch_id.clone_from(&ancestor.id);
        }
        let now = db::now();
        let tx = conn.begin_tx().await.unwrap();
        save_tx(&tx, &old).await.unwrap();
        save_tx(&tx, &ancestor).await.unwrap();
        save_tx(&tx, &new).await.unwrap();
        tx.execute(
            "INSERT INTO sessions (agent_id, role, content, created_at, pending_job_id) \
             VALUES (?1, 'user', 'old', ?2, ?3)",
            params![branch.as_str(), now.as_str(), launch_id(&old)],
        )
        .await
        .unwrap();
        tx.execute(
            "INSERT INTO sessions (agent_id, role, content, created_at, pending_job_id) \
             VALUES (?1, 'user', 'new', ?2, ?3)",
            params![branch.as_str(), now.as_str(), launch_id(&new)],
        )
        .await
        .unwrap();
        tx.commit().await.unwrap();
        purge_orphans(conn).await.unwrap();
        assert!(
            get(conn, launch_id(&old)).await.unwrap().is_none(),
            "an older message binding does not keep a launch alive"
        );
        assert!(
            get(conn, launch_id(&new)).await.unwrap().is_some(),
            "the latest user message binds its launch"
        );
        assert!(
            get(conn, launch_id(&ancestor)).await.unwrap().is_some(),
            "a kept launch's asker ancestor stays alive"
        );
    }

    #[serial_test::serial(handover_records)]
    #[tokio::test]
    async fn recovery_falls_back_to_a_delegation_snapshot_of_the_session_launch() {
        crate::util::test::init_test_stores().await;
        let conn = &crate::session::store().conn;
        let mut launch = sample("lr_recovery");
        let branch = crate::address::AgentAddress::worker_branch(format!(
            "lr_recovery_{}",
            crate::generate_suffix()
        ))
        .id();
        launch.agent_id.clone_from(&branch);
        launch.suppressed = true;
        launch.chain = Some(Box::new(crate::launch::Chain {
            id: "lr_recovery_chain".to_string(),
            task: "draft it".to_string(),
            user: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "gui".to_string(),
            workspace: "ws".to_string(),
            inherited: None,
            current: crate::launch::Step::worker(),
            step: 1,
            next: Vec::new(),
            suppressed: false,
        }));
        launch.extract = Some(
            crate::extract::Extract::from_text(r#"{"type":"string"}"#).expect("a valid schema"),
        );
        crate::util::test::save_launch_on_branch(&launch, &branch).await;

        let fallback = launch_for_recovery(conn, &branch)
            .await
            .unwrap()
            .launch
            .expect("the session pointer recovers the launch");
        assert_eq!(fallback.id, launch.id);
        assert!(!fallback.suppressed, "the fallback drops suppression");
        assert!(fallback.chain.is_none(), "the fallback drops the chain");
        assert!(fallback.extract.is_none(), "the fallback drops the extract");

        conn.execute(
            "INSERT INTO sessions (agent_id, role, content, created_at, pending_job_id) \
             VALUES (?1, 'user', 'hi', ?2, ?3)",
            params![branch.as_str(), db::now().as_str(), launch_id(&launch)],
        )
        .await
        .unwrap();
        let bound = launch_for_recovery(conn, &branch)
            .await
            .unwrap()
            .launch
            .expect("the message binding recovers the launch");
        assert!(bound.suppressed, "a message binding keeps the full launch");
        assert!(bound.chain.is_some());
        assert!(bound.extract.is_some());
    }

    #[serial_test::serial(handover_records)]
    #[tokio::test]
    async fn recovery_uses_the_launch_pinned_by_the_recovered_envelope_not_the_current_pointer() {
        crate::util::test::init_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let branch =
            crate::address::AgentAddress::worker_branch(format!("lr_pinned_{suffix}")).id();
        let mut pinned = sample(&format!("lr_pinned_old_{suffix}"));
        pinned.agent_id.clone_from(&branch);
        pinned.identifier = Some(format!("lr_pinned_{suffix}"));
        pinned.suppressed = true;
        pinned.extract =
            Some(crate::extract::Extract::from_text(r#"{"type":"string"}"#).expect("a schema"));
        let mut current = sample(&format!("lr_pinned_new_{suffix}"));
        current.agent_id.clone_from(&branch);
        current.identifier = pinned.identifier.clone();
        let envelope_id = format!("lr_pinned_env_{suffix}");
        let tx = conn.begin_tx().await.unwrap();
        save_tx(&tx, &pinned).await.unwrap();
        save_tx(&tx, &current).await.unwrap();
        set_session_launch_tx(&tx, &branch, launch_id(&current))
            .await
            .unwrap();
        tx.execute(
            "INSERT INTO pending_jobs (id, target_agent_id, pinned_launch_id, envelope, created_at) \
             VALUES (?1, ?2, ?3, '{}', ?4)",
            params![
                envelope_id.as_str(),
                branch.as_str(),
                launch_id(&pinned),
                db::now().as_str(),
            ],
        )
        .await
        .unwrap();
        tx.execute(
            "INSERT INTO sessions (agent_id, role, content, created_at, pending_job_id) \
             VALUES (?1, 'user', 'reply', ?2, ?3)",
            params![branch.as_str(), db::now().as_str(), envelope_id.as_str()],
        )
        .await
        .unwrap();
        tx.commit().await.unwrap();
        let recovered = launch_for_recovery(conn, &branch).await.unwrap();
        let launch = recovered.launch.expect("the envelope's pinned launch");
        assert_eq!(
            launch.id, pinned.id,
            "the envelope's launch wins over the pointer"
        );
        assert!(!launch.suppressed, "a pinned delegation drops suppression");
        assert!(launch.extract.is_none(), "and the schema");
        assert!(recovered.pinned_from_envelope);
        assert_eq!(recovered.pending_id.as_deref(), Some(envelope_id.as_str()));
    }

    #[serial_test::serial(handover_records)]
    #[tokio::test]
    async fn recovery_refuses_a_dangling_envelope_launch_instead_of_the_session_pointer() {
        crate::util::test::init_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let branch =
            crate::address::AgentAddress::worker_branch(format!("lr_dangling_{suffix}")).id();
        let mut current = sample(&format!("lr_dangling_current_{suffix}"));
        current.agent_id.clone_from(&branch);
        let envelope_id = format!("lr_dangling_env_{suffix}");
        let tx = conn.begin_tx().await.unwrap();
        save_tx(&tx, &current).await.unwrap();
        set_session_launch_tx(&tx, &branch, launch_id(&current))
            .await
            .unwrap();
        tx.execute(
            "INSERT INTO pending_jobs (id, target_agent_id, launch_id, envelope, created_at) \
             VALUES (?1, ?2, ?3, '{}', ?4)",
            params![
                envelope_id.as_str(),
                branch.as_str(),
                "missing_envelope_launch",
                db::now().as_str(),
            ],
        )
        .await
        .unwrap();
        tx.execute(
            "INSERT INTO sessions (agent_id, role, content, created_at, pending_job_id) \
             VALUES (?1, 'user', 'reply', ?2, ?3)",
            params![branch.as_str(), db::now().as_str(), envelope_id.as_str()],
        )
        .await
        .unwrap();
        tx.commit().await.unwrap();
        let recovered = launch_for_recovery(conn, &branch).await.unwrap();
        assert!(
            recovered.launch.is_none(),
            "a dangling envelope launch is refused rather than replaced by the session pointer"
        );
        assert!(recovered.bound_to_message);
    }

    #[serial_test::serial(handover_records)]
    #[tokio::test]
    async fn a_queued_non_launch_envelope_keeps_its_pinned_launch_alive() {
        crate::util::test::init_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let launch = sample(&format!("lr_pinned_keep_{suffix}"));
        let envelope_id = format!("lr_pinned_keep_env_{suffix}");
        let tx = conn.begin_tx().await.unwrap();
        save_tx(&tx, &launch).await.unwrap();
        tx.execute(
            "INSERT INTO pending_jobs (id, target_agent_id, pinned_launch_id, envelope, created_at) \
             VALUES (?1, 'branch_target', ?2, '{}', ?3)",
            params![envelope_id.as_str(), launch_id(&launch), db::now().as_str()],
        )
        .await
        .unwrap();
        tx.commit().await.unwrap();
        purge_orphans(conn).await.unwrap();
        assert!(
            get(conn, launch_id(&launch)).await.unwrap().is_some(),
            "the queued envelope keeps the launch it pins"
        );
        conn.execute(
            "DELETE FROM pending_jobs WHERE id = ?1",
            params![envelope_id.as_str()],
        )
        .await
        .unwrap();
        purge_orphans(conn).await.unwrap();
        assert!(
            get(conn, launch_id(&launch)).await.unwrap().is_none(),
            "once consumed, the launch goes with its last reference"
        );
    }

    #[serial_test::serial(handover_records)]
    #[tokio::test]
    async fn branches_asked_by_hides_an_unreferenced_launch_awaiting_the_sweep() {
        crate::util::test::init_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let caller = format!("lr_asker_{suffix}");
        let mut stale = sample(&format!("lr_asked_stale_{suffix}"));
        stale.agent_id = format!("lr_branch_stale_{suffix}");
        if let Some(asker) = stale.reply_to.as_mut() {
            asker.agent_id.clone_from(&caller);
            asker.launch_id = None;
        }
        let mut live = stale.clone();
        live.id = Some(format!("lr_asked_live_{suffix}"));
        live.agent_id = format!("lr_branch_live_{suffix}");
        let env_id = format!("lr_asked_env_{suffix}");
        let tx = conn.begin_tx().await.unwrap();
        save_tx(&tx, &stale).await.unwrap();
        save_tx(&tx, &live).await.unwrap();
        tx.execute(
            "INSERT INTO pending_jobs (id, target_agent_id, launch_id, envelope, created_at) \
             VALUES (?1, '', ?2, '{}', ?3)",
            params![env_id.as_str(), launch_id(&live), db::now().as_str()],
        )
        .await
        .unwrap();
        tx.commit().await.unwrap();
        let agent_ids = vec![stale.agent_id.clone(), live.agent_id.clone()];
        let asked = branches_asked_by(conn, &caller, &agent_ids).await.unwrap();
        assert!(
            asked.contains(&live.agent_id),
            "a referenced launch is still a branch the caller asked"
        );
        assert!(
            !asked.contains(&stale.agent_id),
            "a launch awaiting the sweep is hidden from readers"
        );
        purge_orphans(conn).await.unwrap();
        assert!(
            get(conn, launch_id(&stale)).await.unwrap().is_none(),
            "the sweep reclaims the unreferenced launch"
        );
        assert!(
            get(conn, launch_id(&live)).await.unwrap().is_some(),
            "the referenced launch survives the sweep"
        );
    }

    #[serial_test::serial(handover_records)]
    #[tokio::test]
    async fn recovery_skips_a_reclaimed_mid_turn_note_for_the_turns_owning_envelope() {
        crate::util::test::init_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let branch = crate::address::AgentAddress::worker_branch(format!("lr_note_{suffix}")).id();
        let owner_id = format!("lr_owner_{suffix}");
        let note_id = format!("lr_note_env_{suffix}");
        let owner = crate::agent::message_router::AgentJob::new(
            "the task".to_string(),
            "ws".to_string(),
            "admin".to_string(),
            "gui",
            crate::agent::message_router::MessageKind::UserMessage,
            crate::Role::Worker,
        );
        let tx = conn.begin_tx().await.unwrap();
        tx.execute(
            crate::jobs::PENDING_JOB_INSERT_SQL,
            crate::jobs::pending_job_params(&owner_id, &owner, &branch, None, &db::now())
                .expect("encode the owning envelope"),
        )
        .await
        .unwrap();
        for (content, pending, note) in [
            ("the task".to_string(), Some(owner_id.as_str()), 0_i64),
            (
                crate::agent::format_note_message("analyst", "remember"),
                Some(note_id.as_str()),
                1,
            ),
        ] {
            tx.execute(
                "INSERT INTO sessions (agent_id, role, content, created_at, turn_id, pending_job_id, note) \
                 VALUES (?1, 'user', ?2, ?3, 'turn_note', ?4, ?5)",
                params![branch.as_str(), content, db::now().as_str(), pending, note],
            )
            .await
            .unwrap();
        }
        tx.commit().await.unwrap();
        let recovered = launch_for_recovery(conn, &branch).await.unwrap();
        assert_eq!(
            recovered.pending_id.as_deref(),
            Some(owner_id.as_str()),
            "a reclaimed mid-turn note is not the turn's owning envelope"
        );
        crate::jobs::delete_pending_job(conn, &owner_id)
            .await
            .unwrap();
        let reclaimed = launch_for_recovery(conn, &branch).await.unwrap();
        assert_eq!(
            reclaimed.pending_id.as_deref(),
            Some(owner_id.as_str()),
            "a reclaimed envelope keeps the turn's settlement identity"
        );
    }

    #[serial_test::serial(handover_records)]
    #[tokio::test]
    async fn recovery_recognises_a_reclaimed_pre_flag_note_by_its_frame() {
        crate::util::test::init_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let branch =
            crate::address::AgentAddress::worker_branch(format!("lr_legacy_note_{suffix}")).id();
        let owner_id = format!("lr_legacy_owner_{suffix}");
        let note_id = format!("lr_legacy_note_env_{suffix}");
        for (content, pending) in [
            ("the task".to_string(), Some(owner_id.as_str())),
            (
                crate::agent::format_note_message("analyst", "remember"),
                Some(note_id.as_str()),
            ),
        ] {
            conn.execute(
                "INSERT INTO sessions (agent_id, role, content, created_at, turn_id, \
                 pending_job_id, note) VALUES (?1, 'user', ?2, ?3, 'turn_legacy_note', ?4, 0)",
                params![branch.as_str(), content, db::now().as_str(), pending],
            )
            .await
            .unwrap();
        }
        let recovered = launch_for_recovery(conn, &branch).await.unwrap();
        assert_eq!(
            recovered.pending_id.as_deref(),
            Some(owner_id.as_str()),
            "a reclaimed pre-flag note is recognised by its frame, not taken for the turn's owner"
        );
    }

    #[tokio::test]
    async fn recovery_uses_the_note_envelope_for_a_notes_only_turn() {
        crate::util::test::init_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let branch =
            crate::address::AgentAddress::worker_branch(format!("lr_note_only_{suffix}")).id();
        let note_id = format!("lr_note_only_env_{suffix}");
        let mut note = crate::agent::message_router::AgentJob::new(
            crate::agent::format_note_message("analyst", "remember"),
            "ws".to_string(),
            "admin".to_string(),
            "gui",
            crate::agent::message_router::MessageKind::AgentNote,
            crate::Role::Worker,
        );
        note.pending_job_id = Some(note_id.clone());
        let tx = conn.begin_tx().await.unwrap();
        tx.execute(
            crate::jobs::PENDING_JOB_INSERT_SQL,
            crate::jobs::pending_job_params(&note_id, &note, &branch, None, &db::now())
                .expect("encode the note envelope"),
        )
        .await
        .unwrap();
        tx.execute(
            "INSERT INTO sessions (agent_id, role, content, created_at, turn_id, pending_job_id, note) \
             VALUES (?1, 'user', ?2, ?3, 'turn_note_only', ?4, 1)",
            params![
                branch.as_str(),
                note.content.as_str(),
                db::now().as_str(),
                note_id.as_str()
            ],
        )
        .await
        .unwrap();
        tx.commit().await.unwrap();
        let recovered = launch_for_recovery(conn, &branch).await.unwrap();
        assert_eq!(
            recovered.pending_id.as_deref(),
            Some(note_id.as_str()),
            "a notes-only turn's owning envelope is its newest note"
        );
        crate::jobs::delete_pending_job(conn, &note_id)
            .await
            .unwrap();
    }
}
