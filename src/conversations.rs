//! Who a conversation is: one row of `conversations` per conversation, addressed by an opaque
//! NanoID.
//!
//! A conversation is the durable subject of every message and every piece of work: its `kind`
//! decides whether a model loop consumes it (a model-loop conversation) or code does (a code kind),
//! its `role` and `account` give the turn its identity, and `activity_at` is the one clock the TTL
//! sweep and the media sweep read.

use crate::db::{self, Connection, Row, TxGuard, params};
use anyhow::{Context as _, Result};

/// The one table.
pub(crate) const TABLE: &str = "conversations";

/// The 14 kinds of conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub(crate) enum Kind {
    Assistant,
    Manager,
    Branch,
    Role,
    RoleBranch,
    RoleRun,
    Stage,
    StageSlot,
    Run,
    RunAgent,
    Chain,
    Cleanup,
    Maintainer,
    Discovery,
}

impl Kind {
    pub(crate) const ALL: [Self; 14] = [
        Self::Assistant,
        Self::Manager,
        Self::Branch,
        Self::Role,
        Self::RoleBranch,
        Self::RoleRun,
        Self::Stage,
        Self::StageSlot,
        Self::Run,
        Self::RunAgent,
        Self::Chain,
        Self::Cleanup,
        Self::Maintainer,
        Self::Discovery,
    ];

    #[must_use]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Assistant => "assistant",
            Self::Manager => "manager",
            Self::Branch => "branch",
            Self::Role => "role",
            Self::RoleBranch => "role-branch",
            Self::RoleRun => "role-run",
            Self::Stage => "stage",
            Self::StageSlot => "stage-slot",
            Self::Run => "run",
            Self::RunAgent => "run-agent",
            Self::Chain => "chain",
            Self::Cleanup => "cleanup",
            Self::Maintainer => "maintainer",
            Self::Discovery => "discovery",
        }
    }

    #[must_use]
    pub(crate) fn parse(raw: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.as_str() == raw)
    }

    /// A model loop consumes a model-loop conversation at its round boundaries; a code kind is
    /// driven by its own engine.
    #[must_use]
    pub(crate) const fn is_code(self) -> bool {
        matches!(self, Self::Stage | Self::Run | Self::Chain)
    }

    #[must_use]
    pub(crate) const fn is_model_loop(self) -> bool {
        !self.is_code()
    }

    /// A model-loop conversation spawned solely for its parent code conversation's work: a stage
    /// slot or a run's sub-agent. It belongs to that code row's work tree; every other model-loop
    /// conversation (Manager, Assistant, role, branch, cleanup, maintainer, discovery, and the
    /// leaf role run created per send) only receives notes or work steps.
    #[must_use]
    pub(crate) const fn is_owned_work(self) -> bool {
        matches!(self, Self::StageSlot | Self::RunAgent)
    }

    /// Only the Assistant and the Manager compact their session after a round's answer has been
    /// delivered.
    #[must_use]
    pub(crate) const fn compacts_after_round(self) -> bool {
        matches!(self, Self::Assistant | Self::Manager)
    }

    /// The conversation's inactivity window in hours, or `None` for a durable conversation.
    #[must_use]
    pub(crate) const fn ttl_hours(self) -> Option<i64> {
        match self {
            Self::Stage
            | Self::StageSlot
            | Self::Run
            | Self::RunAgent
            | Self::Chain
            | Self::Cleanup
            | Self::Maintainer
            | Self::Discovery
            | Self::RoleRun => Some(2),
            Self::Branch | Self::RoleBranch => Some(7 * 24),
            Self::Assistant | Self::Manager | Self::Role => None,
        }
    }

    /// The role a conversation of this kind runs as, when the kind alone fixes it. A `run` and a
    /// `stage-slot` read their role from the row's `role` column instead.
    #[must_use]
    pub(crate) fn derived_role(self, role_column: &str) -> Option<crate::Role> {
        let builtin = |name: &str| name.parse::<crate::Role>().ok();
        match self {
            Self::Cleanup => Some(crate::Role::Sanitation),
            Self::Maintainer => Some(crate::Role::Maintainer),
            Self::Discovery => Some(crate::Role::Discovery),
            Self::Branch => Some(crate::Role::Worker),
            Self::Assistant => Some(crate::Role::Assistant),
            Self::Manager => Some(crate::Role::Manager),
            Self::Role | Self::RoleBranch | Self::RoleRun => Some(crate::Role::Custom),
            Self::Stage | Self::Chain => None,
            Self::Run | Self::StageSlot => {
                Some(builtin(role_column).unwrap_or(crate::Role::Custom))
            }
            Self::RunAgent => Some(match role_column {
                "analyst" => crate::Role::Analyst,
                _ => crate::Role::Worker,
            }),
        }
    }
}

/// One `conversations` row. Empty strings stand for an absent optional column, so the named key is
/// a plain tuple comparison.
#[derive(Debug, Clone)]
pub(crate) struct Conversation {
    pub id: String,
    pub kind: Kind,
    pub role: String,
    pub name: String,
    pub workspace: String,
    pub scope: String,
    pub account: String,
    pub ticket: String,
    pub activity_at: String,
}

crate::columns! {
    CONVERSATION_COLUMNS [CV] {
        ID          => "id",
        KIND        => "kind",
        ROLE        => "role",
        NAME        => "name",
        WORKSPACE   => "workspace",
        SCOPE       => "scope",
        ACCOUNT     => "account",
        TICKET      => "ticket",
        ACTIVITY_AT => "activity_at"
    }
}

fn from_row(row: &Row) -> Result<Conversation> {
    let kind_raw: String = row.get(COL_CV_KIND)?;
    let kind = Kind::parse(&kind_raw)
        .ok_or_else(|| anyhow::anyhow!("unknown conversation kind '{kind_raw}'"))?;
    Ok(Conversation {
        id: row.get(COL_CV_ID)?,
        kind,
        role: row.get(COL_CV_ROLE)?,
        name: row.get(COL_CV_NAME)?,
        workspace: row.get(COL_CV_WORKSPACE)?,
        scope: row.get(COL_CV_SCOPE)?,
        account: row.get(COL_CV_ACCOUNT)?,
        ticket: row.get(COL_CV_TICKET)?,
        activity_at: row.get(COL_CV_ACTIVITY_AT)?,
    })
}

impl Conversation {
    /// The role the conversation's turn runs as. A code kind has none.
    #[must_use]
    pub(crate) fn role(&self) -> Option<crate::Role> {
        self.kind.derived_role(&self.role)
    }

    /// The folder the conversation works in: a managed workspace's name, or `personal:<account>`
    /// for the Assistant (whose `workspace` column is empty).
    #[must_use]
    pub(crate) fn folder(&self) -> String {
        if self.kind == Kind::Assistant {
            format!("personal:{}", self.account)
        } else {
            self.workspace.clone()
        }
    }

    /// The role label the conversation's answers carry (chat history, GUI): the custom role's own
    /// name where the conversation runs one, otherwise the derived builtin role.
    #[must_use]
    pub(crate) fn role_label(&self) -> String {
        match self.kind {
            Kind::Role | Kind::RoleBranch | Kind::RoleRun => self.role.clone(),
            Kind::StageSlot | Kind::Run if !self.role.is_empty() => self.role.clone(),
            _ => self.role().map_or_else(
                || self.kind.as_str().to_string(),
                |role| role.as_str().to_string(),
            ),
        }
    }

    /// A human-readable label naming the conversation and the field that disambiguates it, used
    /// wherever a sender is shown to a model or a person instead of the opaque id.
    #[must_use]
    pub(crate) fn describe(&self) -> String {
        let of_workspace = |prefix: &str, fallback: &str| {
            if self.workspace.is_empty() {
                fallback.to_string()
            } else {
                format!("{prefix} `{}`", self.workspace)
            }
        };
        match self.kind {
            Kind::Assistant => {
                if crate::users::is_admin_name(&self.account) {
                    format!("the assistant of `{}`", self.account)
                } else {
                    format!("the guest assistant of `{}`", self.account)
                }
            }
            Kind::Manager => of_workspace("the Manager of", "the Manager"),
            Kind::Branch => format!("branch `{}`", self.name),
            Kind::Role => format!("custom role `{}`", self.role),
            Kind::RoleBranch => format!("custom role `{}` (branch `{}`)", self.role, self.name),
            Kind::RoleRun => format!("one-off custom role `{}`", self.role),
            Kind::Stage => {
                if !self.role.is_empty() {
                    format!("the {} stage", self.role)
                } else if !self.ticket.is_empty() {
                    format!("the stage of ticket `{}`", self.ticket)
                } else {
                    "the stage".to_string()
                }
            }
            Kind::StageSlot => {
                if self.role.is_empty() {
                    "the stage slot".to_string()
                } else {
                    format!("the {} stage slot", self.role)
                }
            }
            Kind::Run => {
                if self.role.is_empty() {
                    "the run".to_string()
                } else {
                    format!("the {} run", self.role)
                }
            }
            Kind::RunAgent => {
                if self.role.is_empty() {
                    "the run agent".to_string()
                } else {
                    format!("the {} run agent", self.role)
                }
            }
            Kind::Chain => "the chain conversation".to_string(),
            Kind::Cleanup => "the cleanup conversation".to_string(),
            Kind::Maintainer => of_workspace("the maintainer of", "the maintainer"),
            Kind::Discovery => of_workspace("the discovery of", "the discovery"),
        }
    }
}

/// The fields a new conversation is created from.
#[derive(Debug, Clone)]
pub(crate) struct NewConversation {
    pub kind: Kind,
    pub role: String,
    pub name: String,
    pub workspace: String,
    pub scope: String,
    pub account: String,
    pub ticket: String,
}

impl NewConversation {
    #[must_use]
    pub(crate) fn new(kind: Kind) -> Self {
        Self {
            kind,
            role: String::new(),
            name: String::new(),
            workspace: String::new(),
            scope: String::new(),
            account: String::new(),
            ticket: String::new(),
        }
    }
    #[must_use]
    pub(crate) fn role(mut self, role: impl Into<String>) -> Self {
        self.role = role.into();
        self
    }
    #[must_use]
    pub(crate) fn name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }
    #[must_use]
    pub(crate) fn workspace(mut self, workspace: impl Into<String>) -> Self {
        self.workspace = workspace.into();
        self
    }
    #[must_use]
    pub(crate) fn scope(mut self, scope: impl Into<String>) -> Self {
        self.scope = scope.into();
        self
    }
    #[must_use]
    pub(crate) fn account(mut self, account: impl Into<String>) -> Self {
        self.account = account.into();
        self
    }
    #[must_use]
    pub(crate) fn ticket(mut self, ticket: impl Into<String>) -> Self {
        self.ticket = ticket.into();
        self
    }
}

/// Read a conversation by id.
pub(crate) async fn get(conn: &Connection, id: &str) -> Result<Option<Conversation>> {
    conn.query_optional(
        &format!("SELECT {CONVERSATION_COLUMNS} FROM {TABLE} WHERE id = ?1"),
        params![id],
        from_row,
    )
    .await
}

/// Read a conversation by id inside a transaction.
pub(crate) async fn get_tx(tx: &TxGuard<'_>, id: &str) -> Result<Option<Conversation>> {
    tx.query(
        &format!("SELECT {CONVERSATION_COLUMNS} FROM {TABLE} WHERE id = ?1"),
        params![id],
    )
    .await?
    .first()
    .map(from_row)
    .transpose()
}

/// Read a named conversation by its unique key.
pub(crate) async fn find_named(
    conn: &Connection,
    spec: &NewConversation,
) -> Result<Option<Conversation>> {
    conn.query_optional(
        &format!(
            "SELECT {CONVERSATION_COLUMNS} FROM {TABLE} \
             WHERE kind = ?1 AND account = ?2 AND scope = ?3 AND name = ?4 AND role = ?5 \
               AND ticket = ?6"
        ),
        params![
            spec.kind.as_str(),
            spec.account.as_str(),
            spec.scope.as_str(),
            spec.name.as_str(),
            spec.role.as_str(),
            spec.ticket.as_str()
        ],
        from_row,
    )
    .await
}

/// Create a conversation with a fresh id, touching its activity clock.
pub(crate) async fn create_tx(tx: &TxGuard<'_>, spec: &NewConversation) -> Result<Conversation> {
    let id = crate::generate_id();
    let now = db::now();
    tx.execute(
        &format!(
            "INSERT INTO {TABLE} \
             (id, kind, role, name, workspace, scope, account, ticket, activity_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)"
        ),
        params![
            id.as_str(),
            spec.kind.as_str(),
            spec.role.as_str(),
            spec.name.as_str(),
            spec.workspace.as_str(),
            spec.scope.as_str(),
            spec.account.as_str(),
            spec.ticket.as_str(),
            now.as_str()
        ],
    )
    .await?;
    Ok(Conversation {
        id,
        kind: spec.kind,
        role: spec.role.clone(),
        name: spec.name.clone(),
        workspace: spec.workspace.clone(),
        scope: spec.scope.clone(),
        account: spec.account.clone(),
        ticket: spec.ticket.clone(),
        activity_at: now,
    })
}

/// Create a conversation with a fresh id on its own transaction (tests and seeding only — every
/// production producer creates its conversation inside the transaction that writes its first row).
#[cfg(test)]
#[expect(clippy::similar_names)]
pub(crate) async fn create(spec: &NewConversation) -> Result<Conversation> {
    let conn = &crate::session::store().conn;
    let tx = conn.begin_tx().await?;
    let conv = create_tx(&tx, spec).await?;
    tx.commit().await?;
    Ok(conv)
}

/// Read a named conversation by its unique key inside a transaction.
pub(crate) async fn find_named_tx(
    tx: &TxGuard<'_>,
    spec: &NewConversation,
) -> Result<Option<Conversation>> {
    tx.query(
        &format!(
            "SELECT {CONVERSATION_COLUMNS} FROM {TABLE} \
             WHERE kind = ?1 AND account = ?2 AND scope = ?3 AND name = ?4 AND role = ?5 \
               AND ticket = ?6"
        ),
        params![
            spec.kind.as_str(),
            spec.account.as_str(),
            spec.scope.as_str(),
            spec.name.as_str(),
            spec.role.as_str(),
            spec.ticket.as_str()
        ],
    )
    .await?
    .first()
    .map(from_row)
    .transpose()
}

/// The ticket's stage conversation, when one exists.
pub(crate) async fn find_stage_tx(tx: &TxGuard<'_>, ticket: &str) -> Result<Option<Conversation>> {
    tx.query(
        &format!(
            "SELECT {CONVERSATION_COLUMNS} FROM {TABLE} \
             WHERE kind = 'stage' AND ticket = ?1 LIMIT 1"
        ),
        params![ticket],
    )
    .await?
    .first()
    .map(from_row)
    .transpose()
}

/// Whether `err` (or a cause in its chain) is a unique-index violation.
pub(crate) fn is_unique_violation(err: &anyhow::Error) -> bool {
    err.chain().any(|cause| {
        cause.downcast_ref::<turso::Error>().is_some_and(|e| {
            let (turso::Error::Constraint(message) | turso::Error::Error(message)) = e else {
                return false;
            };
            message.contains("UNIQUE")
        })
    })
}

/// Return the named conversation for `spec`, creating it when absent. Check and insert run in one
/// transaction; the unique index `conversations_named` is the atomic claim. A concurrent insert
/// that wins the index is caught and the winning row re-read.
pub(crate) async fn ensure_named_tx(
    tx: &TxGuard<'_>,
    spec: &NewConversation,
) -> Result<Conversation> {
    if let Some(existing) = find_named_tx(tx, spec).await? {
        return Ok(existing);
    }
    match create_tx(tx, spec).await {
        Ok(conv) => Ok(conv),
        Err(err) if is_unique_violation(&err) => {
            if let Some(existing) = find_named_tx(tx, spec).await? {
                Ok(existing)
            } else {
                Err(err)
            }
        }
        Err(err) => Err(err),
    }
}

/// [`ensure_named_tx`] on its own transaction.
pub(crate) async fn ensure_named(spec: &NewConversation) -> Result<Conversation> {
    let conn = &crate::session::store().conn;
    let spec = spec.clone();
    crate::db::write_tx(conn, move |tx| {
        let spec = spec.clone();
        Box::pin(async move { ensure_named_tx(tx, &spec).await })
    })
    .await
}

/// Bump a conversation's activity clock inside the caller's transaction.
pub(crate) async fn touch_tx(tx: &TxGuard<'_>, id: &str) -> Result<()> {
    tx.execute(
        &format!("UPDATE {TABLE} SET activity_at = ?1 WHERE id = ?2"),
        params![db::now().as_str(), id],
    )
    .await?;
    Ok(())
}

/// Delete a conversation together with its session metadata, sessions and personal changes,
/// stopping its unfinished rows inside the same transaction first. Returns the conversations whose
/// live turns to signal after commit (the conversation and its work tree; recipients of a stopped
/// note or step are deliberately excluded); the caller signals them, then runs [`after_delete`].
pub(crate) async fn delete_tx(tx: &TxGuard<'_>, id: &str) -> Result<Vec<String>> {
    let mut stopped =
        crate::agent_messages::stop_for_addressee_tx(tx, id, Some("the conversation was deleted"))
            .await?;
    crate::agent_messages::extend_distinct(
        &mut stopped,
        crate::agent_messages::stop_by_sender_tx(tx, id, Some("the conversation was deleted"))
            .await?,
    );
    tx.execute(
        "DELETE FROM session_personal_changes WHERE agent_id = ?1",
        params![id],
    )
    .await?;
    tx.execute("DELETE FROM sessions WHERE agent_id = ?1", params![id])
        .await?;
    tx.execute(
        "DELETE FROM session_metadata WHERE agent_id = ?1",
        params![id],
    )
    .await?;
    tx.execute(&format!("DELETE FROM {TABLE} WHERE id = ?1"), params![id])
        .await?;
    Ok(stopped)
}

/// The post-commit side effects of deleting a conversation: tell its loop (a paused loop exits on
/// its next wake) and drop its in-memory media-failure dedup state.
pub(crate) fn after_delete(id: &str) {
    crate::agent::conversation_loop::notify_loop(id);
    crate::agent::conversation_loop::forget_media_failures(id);
}

/// The one alive guard, shared by the TTL sweep, the chrome keep-set and session deletion: a
/// conversation is alive while it has an unfinished row (`queued` / `running`) as addressee or
/// sender, or it is a child (slot / sub-agent / step) of an active code conversation's top-level
/// row. The in-process live turn is checked beside it.
const GUARD_ALIVE_SQL: &str = "SELECT c.id FROM conversations c WHERE \
     EXISTS (SELECT 1 FROM messages m \
             WHERE (m.addressee = c.id OR m.sender = c.id) \
               AND m.status IN ('queued', 'running')) \
     OR EXISTS (SELECT 1 FROM messages m \
                WHERE m.addressee = c.id AND m.is_request = 1 AND m.parent IN ( \
                  SELECT p.id FROM messages p \
                  JOIN conversations pc ON pc.id = p.addressee \
                  WHERE pc.kind IN ('stage', 'run', 'chain') \
                    AND p.parent IS NULL AND p.status IN ('queued', 'running')))";

/// Whether the conversation is alive by the one guard (a live turn or an unfinished row).
pub(crate) async fn is_alive(connection: &Connection, conv: &Conversation) -> Result<bool> {
    if live_turn(conv) {
        return Ok(true);
    }
    let rows = connection
        .query(
            &format!("SELECT id FROM ({GUARD_ALIVE_SQL}) WHERE id = ?1 LIMIT 1"),
            params![conv.id.as_str()],
        )
        .await
        .context("read a conversation's guard")?;
    Ok(!rows.is_empty())
}

/// Whether a turn or code body is live for the conversation in process memory.
fn live_turn(conv: &Conversation) -> bool {
    crate::agent::conversation_loop::is_live(&conv.id)
}

/// [`is_alive`] inside the caller's transaction (a task holding a `TxGuard` must not read through
/// the connection).
pub(crate) async fn is_alive_tx(tx: &TxGuard<'_>, conv: &Conversation) -> Result<bool> {
    if live_turn(conv) {
        return Ok(true);
    }
    let rows = tx
        .query(
            &format!("SELECT id FROM ({GUARD_ALIVE_SQL}) WHERE id = ?1 LIMIT 1"),
            params![conv.id.as_str()],
        )
        .await
        .context("read a conversation's guard")?;
    Ok(!rows.is_empty())
}

/// Every conversation alive right now by the one guard (the chrome keep-set and any sweep).
pub(crate) async fn alive_ids(conn: &Connection) -> Result<Vec<String>> {
    let mut ids = conn
        .query_map_strict(GUARD_ALIVE_SQL, (), |row| row.get::<String>(0))
        .await
        .context("read the live conversations")?;
    for id in crate::agent::conversation_loop::live_conversation_ids() {
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    Ok(ids)
}

/// Delete conversations past their kind's TTL and not alive, returning the number removed. Both
/// tables and the conversation go in one transaction.
#[expect(clippy::similar_names)]
pub(crate) async fn cleanup_expired() -> Result<u64> {
    let conn = &crate::session::store().conn;
    let kinds = Kind::ALL
        .iter()
        .filter(|k| k.ttl_hours().is_some())
        .map(|k| format!("'{}'", k.as_str()))
        .collect::<Vec<_>>()
        .join(",");
    let rows = conn
        .query(
            &format!("SELECT {CONVERSATION_COLUMNS} FROM {TABLE} WHERE kind IN ({kinds})"),
            (),
        )
        .await
        .context("list conversations for TTL cleanup")?;
    let now = chrono::Utc::now();
    let mut expired = Vec::new();
    for row in &rows {
        let conv = from_row(row)?;
        let Some(hours) = conv.kind.ttl_hours() else {
            continue;
        };
        let Ok(activity) = chrono::DateTime::parse_from_rfc3339(&conv.activity_at) else {
            continue;
        };
        if now - activity.with_timezone(&chrono::Utc) < chrono::Duration::hours(hours) {
            continue;
        }
        if is_alive(conn, &conv).await? {
            continue;
        }
        expired.push(conv.id);
    }
    let mut removed = 0u64;
    for id in expired {
        let conversation_id = id.clone();
        // Re-check under the write lock so a conversation that woke between read and delete stays.
        let deleted = crate::db::write_tx(conn, move |tx| {
            let id = id.clone();
            Box::pin(async move {
                let Some(conv) = get_tx(tx, &id).await? else {
                    return Ok(None);
                };
                let Some(hours) = conv.kind.ttl_hours() else {
                    return Ok(None);
                };
                let stale =
                    chrono::DateTime::parse_from_rfc3339(&conv.activity_at).is_ok_and(|t| {
                        now - t.with_timezone(&chrono::Utc) >= chrono::Duration::hours(hours)
                    });
                if !stale || is_alive_tx(tx, &conv).await? {
                    return Ok(None);
                }
                let stopped = delete_tx(tx, &id).await?;
                Ok(Some(stopped))
            })
        })
        .await?;
        if let Some(stopped) = deleted {
            crate::agent_messages::signal_stopped(&stopped);
            after_delete(&conversation_id);
            removed += 1;
        }
    }
    Ok(removed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conversation(kind: Kind, account: &str, workspace: &str) -> Conversation {
        Conversation {
            id: "conv_test".to_string(),
            kind,
            role: String::new(),
            name: String::new(),
            workspace: workspace.to_string(),
            scope: String::new(),
            account: account.to_string(),
            ticket: String::new(),
            activity_at: String::new(),
        }
    }

    #[test]
    fn every_kind_round_trips_through_its_token() {
        assert_eq!(Kind::ALL.len(), 14, "all 14 kinds are enumerated");
        let mut tokens = std::collections::HashSet::new();
        for kind in Kind::ALL {
            let token = kind.as_str();
            assert!(tokens.insert(token), "tokens are unique: {token}");
            assert_eq!(Kind::parse(token), Some(kind));
            assert_eq!(kind.is_model_loop(), !kind.is_code());
        }
        assert_eq!(Kind::parse("not-a-kind"), None);
        assert_eq!(Kind::parse(" Branch"), None, "tokens are exact");
    }

    #[test]
    fn derived_role_maps_every_kind_and_its_role_column() {
        use crate::Role;
        let fixed = [
            (Kind::Cleanup, "", Some(Role::Sanitation)),
            (Kind::Maintainer, "", Some(Role::Maintainer)),
            (Kind::Discovery, "", Some(Role::Discovery)),
            (Kind::Branch, "", Some(Role::Worker)),
            (Kind::Assistant, "", Some(Role::Assistant)),
            (Kind::Manager, "", Some(Role::Manager)),
            (Kind::Role, "", Some(Role::Custom)),
            (Kind::RoleBranch, "", Some(Role::Custom)),
            (Kind::RoleRun, "", Some(Role::Custom)),
            (Kind::Stage, "engineer", None),
            (Kind::Chain, "worker", None),
        ];
        for (kind, role_column, expected) in fixed {
            assert_eq!(
                kind.derived_role(role_column),
                expected,
                "{}",
                kind.as_str()
            );
        }
        for kind in [Kind::Run, Kind::StageSlot] {
            assert_eq!(
                kind.derived_role("analyst"),
                Some(Role::Analyst),
                "{} reads its role column",
                kind.as_str()
            );
            assert_eq!(kind.derived_role("engineer"), Some(Role::Engineer));
            assert_eq!(
                kind.derived_role(""),
                Some(Role::Custom),
                "an unknown or empty role column is custom"
            );
        }
        assert_eq!(Kind::RunAgent.derived_role("analyst"), Some(Role::Analyst));
        assert_eq!(Kind::RunAgent.derived_role("worker"), Some(Role::Worker));
        assert_eq!(Kind::RunAgent.derived_role(""), Some(Role::Worker));
    }

    #[test]
    fn ttl_hours_covers_every_kind() {
        for kind in Kind::ALL {
            let expected = match kind {
                Kind::Stage
                | Kind::StageSlot
                | Kind::Run
                | Kind::RunAgent
                | Kind::Chain
                | Kind::Cleanup
                | Kind::Maintainer
                | Kind::Discovery
                | Kind::RoleRun => Some(2),
                Kind::Branch | Kind::RoleBranch => Some(7 * 24),
                Kind::Assistant | Kind::Manager | Kind::Role => None,
            };
            assert_eq!(kind.ttl_hours(), expected, "{}", kind.as_str());
        }
    }

    #[test]
    fn describe_names_each_kind_and_its_disambiguating_field() {
        let with = |kind: Kind, role: &str, name: &str, workspace: &str, account: &str| {
            let mut conv = conversation(kind, account, workspace);
            conv.role = role.to_string();
            conv.name = name.to_string();
            conv
        };

        assert_eq!(
            with(Kind::Assistant, "", "", "", "admin").describe(),
            "the assistant of `admin`"
        );
        assert_eq!(
            with(Kind::Assistant, "", "", "", "guest").describe(),
            "the guest assistant of `guest`"
        );
        assert_eq!(
            with(Kind::Manager, "", "", "ws", "admin").describe(),
            "the Manager of `ws`"
        );
        assert_eq!(
            with(Kind::Manager, "", "", "", "admin").describe(),
            "the Manager"
        );
        assert_eq!(
            with(Kind::Branch, "", "feature", "ws", "admin").describe(),
            "branch `feature`"
        );
        assert_eq!(
            with(Kind::Role, "reviewer", "", "ws", "admin").describe(),
            "custom role `reviewer`"
        );
        assert_eq!(
            with(Kind::RoleBranch, "reviewer", "feature", "ws", "admin").describe(),
            "custom role `reviewer` (branch `feature`)"
        );
        assert_eq!(
            with(Kind::RoleRun, "reviewer", "", "ws", "admin").describe(),
            "one-off custom role `reviewer`"
        );
        assert_eq!(
            with(Kind::Stage, "Analysis", "", "ws", "admin").describe(),
            "the Analysis stage"
        );
        assert_eq!(
            with(Kind::StageSlot, "analyst", "", "ws", "admin").describe(),
            "the analyst stage slot"
        );
        assert_eq!(
            with(Kind::StageSlot, "", "", "ws", "admin").describe(),
            "the stage slot"
        );
        assert_eq!(
            with(Kind::Run, "analyst", "", "ws", "admin").describe(),
            "the analyst run"
        );
        assert_eq!(
            with(Kind::RunAgent, "worker", "", "ws", "admin").describe(),
            "the worker run agent"
        );
        assert_eq!(
            with(Kind::Chain, "", "", "ws", "admin").describe(),
            "the chain conversation"
        );
        assert_eq!(
            with(Kind::Cleanup, "", "", "ws", "admin").describe(),
            "the cleanup conversation"
        );
        assert_eq!(
            with(Kind::Maintainer, "", "", "ws", "admin").describe(),
            "the maintainer of `ws`"
        );
        assert_eq!(
            with(Kind::Discovery, "", "", "ws", "admin").describe(),
            "the discovery of `ws`"
        );
    }

    #[test]
    fn folder_is_personal_for_the_assistant_and_the_workspace_for_others() {
        let assistant = conversation(Kind::Assistant, "alice", "");
        assert_eq!(assistant.folder(), "personal:alice");
        for kind in Kind::ALL
            .into_iter()
            .filter(|kind| *kind != Kind::Assistant)
        {
            let conv = conversation(kind, "alice", "project");
            assert_eq!(conv.folder(), "project", "{}", kind.as_str());
        }
    }

    #[tokio::test]
    async fn named_conversations_enforce_the_unique_key_and_share_the_branch_namespace() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_id();
        let account = format!("conv_account_{suffix}");
        let name = format!("branch_{suffix}");
        let branch = NewConversation::new(Kind::Branch)
            .name(&name)
            .account(&account)
            .workspace("ws");
        let created = create(&branch).await.expect("branch created");
        assert_eq!(
            find_named(conn, &branch)
                .await
                .expect("find_named")
                .map(|conv| conv.id),
            Some(created.id.clone())
        );
        let ensured = ensure_named(&branch).await.expect("existing is reused");
        assert_eq!(ensured.id, created.id);

        let other_account = format!("conv_other_{suffix}");
        let duplicate = NewConversation::new(Kind::Branch)
            .name(&name)
            .account(&other_account)
            .workspace("ws");
        assert!(
            ensure_named(&duplicate).await.is_err(),
            "two branch rows with the same name conflict"
        );
        assert!(
            create(&duplicate).await.is_err(),
            "create also refuses the duplicate branch name"
        );

        let role_branch = NewConversation::new(Kind::RoleBranch)
            .name(&name)
            .role("writer")
            .account(&account)
            .workspace("ws");
        assert!(
            create(&role_branch).await.is_err(),
            "branch and role-branch share the name namespace"
        );

        let tx = conn.begin_tx().await.expect("begin cleanup tx");
        delete_tx(&tx, &created.id).await.expect("delete branch");
        tx.commit().await.expect("commit cleanup");
    }

    #[tokio::test]
    async fn delete_tx_removes_sessions_metadata_and_personal_changes() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conn = &crate::session::store().conn;
        let account = format!("delete_account_{}", crate::generate_id());
        let conversation = create(&NewConversation::new(Kind::Assistant).account(&account))
            .await
            .expect("conversation created");
        let now = db::now();
        conn.execute(
            "INSERT INTO sessions (agent_id, role, content, created_at) \
             VALUES (?1, 'user', 'hello', ?2)",
            params![conversation.id.clone(), now.clone()],
        )
        .await
        .expect("seed session row");
        conn.execute(
            "INSERT INTO session_metadata (agent_id, last_activity, message_count) \
             VALUES (?1, ?2, 1)",
            params![conversation.id.clone(), now],
        )
        .await
        .expect("seed metadata");
        conn.execute(
            "INSERT INTO session_personal_changes (agent_id, baseline) VALUES (?1, '{}')",
            params![conversation.id.clone()],
        )
        .await
        .expect("seed personal changes");

        let tx = conn.begin_tx().await.expect("begin delete tx");
        delete_tx(&tx, &conversation.id)
            .await
            .expect("delete conversation");
        tx.commit().await.expect("commit delete");

        for (table, column) in [
            (TABLE, "id"),
            ("sessions", "agent_id"),
            ("session_metadata", "agent_id"),
            ("session_personal_changes", "agent_id"),
        ] {
            let rows = conn
                .query(
                    &format!("SELECT 1 FROM {table} WHERE {column} = ?1"),
                    params![conversation.id.clone()],
                )
                .await
                .expect("read remaining rows");
            assert!(rows.is_empty(), "{table} rows are removed");
        }
    }

    #[tokio::test]
    async fn delete_tx_stops_the_conversations_unfinished_rows() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_id();
        let conversation =
            create(&NewConversation::new(Kind::Assistant).account(format!("delete_rows_{suffix}")))
                .await
                .expect("conversation created");
        let other = create(
            &NewConversation::new(Kind::Assistant).account(format!("delete_other_{suffix}")),
        )
        .await
        .expect("other conversation created");
        let addressee_row = insert_row(conn, &conversation.id, "user:alice", None, "queued").await;
        let sender_row = insert_row(conn, &other.id, &conversation.id, None, "running").await;

        let tx = conn.begin_tx().await.expect("begin delete tx");
        delete_tx(&tx, &conversation.id)
            .await
            .expect("delete conversation");
        tx.commit().await.expect("commit delete");

        for row_id in [addressee_row, sender_row] {
            let row = crate::agent_messages::get(conn, row_id)
                .await
                .expect("read row")
                .expect("row exists");
            assert_eq!(row.status, crate::agent_messages::Status::Stopped);
            assert_eq!(row.reason.as_deref(), Some("the conversation was deleted"));
        }
    }

    async fn insert_note_row(
        conn: &Connection,
        addressee: &str,
        sender: &str,
        parent: Option<i64>,
        status: &str,
    ) -> i64 {
        insert_row_with(conn, addressee, sender, parent, status, 0).await
    }

    async fn create_in(account: &str, spec: NewConversation) -> Conversation {
        create(&spec.account(account).workspace("ws"))
            .await
            .expect("conversation created")
    }

    async fn age_conversation(conn: &Connection, id: &str) {
        let old = (chrono::Utc::now() - chrono::Duration::hours(3)).to_rfc3339();
        conn.execute(
            "UPDATE conversations SET activity_at = ?1 WHERE id = ?2",
            params![old, id],
        )
        .await
        .expect("age conversation");
    }

    async fn remove_test_rows(conn: &Connection, ids: &[String]) {
        for id in ids {
            conn.execute(
                "DELETE FROM messages WHERE addressee = ?1 OR sender = ?1",
                params![id.as_str()],
            )
            .await
            .expect("delete message rows");
        }
        for id in ids {
            let tx = conn.begin_tx().await.expect("begin cleanup tx");
            delete_tx(&tx, id).await.expect("delete conversation");
            tx.commit().await.expect("commit cleanup");
        }
    }

    #[tokio::test]
    async fn cleanup_expired_stops_only_the_expired_runs_tree() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conn = &crate::session::store().conn;
        let account = format!("ttl_run_{}", crate::generate_id());
        let manager = create_in(&account, NewConversation::new(Kind::Manager)).await;
        let expired_run = create_in(&account, NewConversation::new(Kind::Run)).await;
        let active_run = create_in(&account, NewConversation::new(Kind::Run)).await;
        let active_agent = create_in(&account, NewConversation::new(Kind::RunAgent)).await;
        let expired_agent = create_in(&account, NewConversation::new(Kind::RunAgent)).await;

        let run_row = insert_row(conn, &expired_run.id, &manager.id, None, "done").await;
        let run_note =
            insert_note_row(conn, &manager.id, &expired_run.id, Some(run_row), "done").await;
        let agent_row = insert_row(
            conn,
            &expired_agent.id,
            &expired_run.id,
            Some(run_row),
            "done",
        )
        .await;
        let agent_note =
            insert_note_row(conn, &expired_agent.id, &manager.id, None, "queued").await;
        let active_row = insert_row(conn, &active_run.id, &manager.id, None, "queued").await;
        let active_agent_row = insert_row(
            conn,
            &active_agent.id,
            &active_run.id,
            Some(active_row),
            "queued",
        )
        .await;
        let manager_row = insert_row(
            conn,
            &manager.id,
            &format!("user:{account}"),
            None,
            "queued",
        )
        .await;

        age_conversation(conn, &expired_run.id).await;
        let removed = cleanup_expired().await.expect("ttl sweep");
        assert!(removed >= 1, "the expired run is removed");
        assert!(
            get(conn, &expired_run.id).await.expect("read").is_none(),
            "the expired run conversation is deleted"
        );

        let row = crate::agent_messages::get(conn, agent_note)
            .await
            .expect("read")
            .expect("row");
        assert_eq!(
            row.status,
            crate::agent_messages::Status::Stopped,
            "the delivery note addressed to the run's owned run-agent is stopped"
        );
        assert_eq!(row.reason.as_deref(), Some("the conversation was deleted"));

        for (row_id, label) in [
            (active_row, "fresh run"),
            (active_agent_row, "fresh run agent"),
            (manager_row, "manager work"),
        ] {
            let row = crate::agent_messages::get(conn, row_id)
                .await
                .expect("read")
                .expect("row");
            assert_eq!(
                row.status,
                crate::agent_messages::Status::Queued,
                "{label} keeps running"
            );
            assert_eq!(row.reason, None, "{label} is not marked as deleted");
        }
        for row_id in [run_row, run_note, agent_row] {
            let row = crate::agent_messages::get(conn, row_id)
                .await
                .expect("read")
                .expect("row");
            assert_eq!(
                row.status,
                crate::agent_messages::Status::Done,
                "finished rows are untouched"
            );
        }
        assert!(get(conn, &active_run.id).await.expect("read").is_some());
        assert!(get(conn, &manager.id).await.expect("read").is_some());

        remove_test_rows(
            conn,
            &[
                manager.id,
                expired_run.id,
                active_run.id,
                active_agent.id,
                expired_agent.id,
            ],
        )
        .await;
    }

    #[tokio::test]
    async fn cleanup_expired_stops_only_the_expired_chains_tree() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conn = &crate::session::store().conn;
        let account = format!("ttl_chain_{}", crate::generate_id());
        let manager = create_in(&account, NewConversation::new(Kind::Manager)).await;
        let branch = create_in(
            &account,
            NewConversation::new(Kind::Branch).name(format!("ttl_branch_{account}")),
        )
        .await;
        let expired_chain = create_in(&account, NewConversation::new(Kind::Chain)).await;
        let active_run = create_in(&account, NewConversation::new(Kind::Run)).await;

        let chain_row = insert_row(conn, &expired_chain.id, &manager.id, None, "done").await;
        let step_row =
            insert_row(conn, &branch.id, &expired_chain.id, Some(chain_row), "done").await;
        let chain_note = insert_note_row(
            conn,
            &manager.id,
            &expired_chain.id,
            Some(chain_row),
            "done",
        )
        .await;
        let branch_row = insert_row(conn, &branch.id, &manager.id, None, "queued").await;
        let active_row = insert_row(conn, &active_run.id, &manager.id, None, "queued").await;

        age_conversation(conn, &expired_chain.id).await;
        let removed = cleanup_expired().await.expect("ttl sweep");
        assert!(removed >= 1, "the expired chain is removed");
        assert!(
            get(conn, &expired_chain.id).await.expect("read").is_none(),
            "the expired chain conversation is deleted"
        );

        for (row_id, label) in [
            (branch_row, "branch work"),
            (active_row, "manager's active run"),
        ] {
            let row = crate::agent_messages::get(conn, row_id)
                .await
                .expect("read")
                .expect("row");
            assert_eq!(
                row.status,
                crate::agent_messages::Status::Queued,
                "{label} keeps running"
            );
            assert_eq!(row.reason, None, "{label} is not marked as deleted");
        }
        for row_id in [chain_row, step_row, chain_note] {
            let row = crate::agent_messages::get(conn, row_id)
                .await
                .expect("read")
                .expect("row");
            assert_eq!(
                row.status,
                crate::agent_messages::Status::Done,
                "finished rows are untouched"
            );
        }
        assert!(get(conn, &branch.id).await.expect("read").is_some());
        assert!(get(conn, &manager.id).await.expect("read").is_some());

        remove_test_rows(
            conn,
            &[manager.id, branch.id, expired_chain.id, active_run.id],
        )
        .await;
    }

    #[tokio::test]
    async fn delete_tx_stops_a_runs_owned_children_and_its_own_note_only() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conn = &crate::session::store().conn;
        let account = format!("del_run_{}", crate::generate_id());
        let manager = create_in(&account, NewConversation::new(Kind::Manager)).await;
        let run = create_in(&account, NewConversation::new(Kind::Run)).await;
        let agent = create_in(&account, NewConversation::new(Kind::RunAgent)).await;

        let run_row = insert_row(conn, &run.id, &manager.id, None, "queued").await;
        let agent_row = insert_row(conn, &agent.id, &run.id, Some(run_row), "queued").await;
        let note = insert_note_row(conn, &manager.id, &run.id, Some(run_row), "queued").await;
        let manager_row = insert_row(
            conn,
            &manager.id,
            &format!("user:{account}"),
            None,
            "queued",
        )
        .await;

        let tx = conn.begin_tx().await.expect("begin delete tx");
        let stopped = delete_tx(&tx, &run.id).await.expect("delete run");
        tx.commit().await.expect("commit delete");

        assert!(stopped.contains(&run.id), "the deleted run is signalled");
        assert!(
            stopped.contains(&agent.id),
            "its owned run-agent is signalled"
        );
        assert!(
            !stopped.contains(&manager.id),
            "the note's recipient is not signalled"
        );
        for (row_id, label) in [
            (run_row, "run row"),
            (agent_row, "run-agent row"),
            (note, "own delivery note"),
        ] {
            let row = crate::agent_messages::get(conn, row_id)
                .await
                .expect("read")
                .expect("row");
            assert_eq!(
                row.status,
                crate::agent_messages::Status::Stopped,
                "{label} is stopped"
            );
            assert_eq!(row.reason.as_deref(), Some("the conversation was deleted"));
        }
        let row = crate::agent_messages::get(conn, manager_row)
            .await
            .expect("read")
            .expect("row");
        assert_eq!(
            row.status,
            crate::agent_messages::Status::Queued,
            "the recipient's work keeps running"
        );
        assert_eq!(row.reason, None);

        remove_test_rows(conn, &[manager.id, run.id, agent.id]).await;
    }

    #[tokio::test]
    async fn delete_tx_stops_a_chains_step_rows_without_stopping_the_recipient() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conn = &crate::session::store().conn;
        let account = format!("del_chain_{}", crate::generate_id());
        let manager = create_in(&account, NewConversation::new(Kind::Manager)).await;
        let branch = create_in(
            &account,
            NewConversation::new(Kind::Branch).name(format!("del_branch_{account}")),
        )
        .await;
        let chain = create_in(&account, NewConversation::new(Kind::Chain)).await;

        let chain_row = insert_row(conn, &chain.id, &manager.id, None, "queued").await;
        let step_row = insert_row(conn, &branch.id, &chain.id, Some(chain_row), "queued").await;
        let branch_row = insert_row(conn, &branch.id, &manager.id, None, "queued").await;
        let manager_row = insert_row(
            conn,
            &manager.id,
            &format!("user:{account}"),
            None,
            "queued",
        )
        .await;

        let tx = conn.begin_tx().await.expect("begin delete tx");
        let stopped = delete_tx(&tx, &chain.id).await.expect("delete chain");
        tx.commit().await.expect("commit delete");

        assert!(
            stopped.contains(&chain.id),
            "the deleted chain is signalled"
        );
        assert!(
            !stopped.contains(&branch.id),
            "the step's recipient is not signalled"
        );
        assert!(!stopped.contains(&manager.id));
        for (row_id, label) in [(chain_row, "chain row"), (step_row, "step row")] {
            let row = crate::agent_messages::get(conn, row_id)
                .await
                .expect("read")
                .expect("row");
            assert_eq!(
                row.status,
                crate::agent_messages::Status::Stopped,
                "{label} is stopped"
            );
            assert_eq!(row.reason.as_deref(), Some("the conversation was deleted"));
        }
        for (row_id, label) in [(branch_row, "branch work"), (manager_row, "manager work")] {
            let row = crate::agent_messages::get(conn, row_id)
                .await
                .expect("read")
                .expect("row");
            assert_eq!(
                row.status,
                crate::agent_messages::Status::Queued,
                "{label} keeps running"
            );
            assert_eq!(row.reason, None, "{label} is not marked as deleted");
        }
        assert!(get(conn, &branch.id).await.expect("read").is_some());

        remove_test_rows(conn, &[manager.id, branch.id, chain.id]).await;
    }

    #[tokio::test]
    async fn delete_tx_signals_an_owned_grandchild_ordered_by_a_slot() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conn = &crate::session::store().conn;
        let account = format!("del_nested_{}", crate::generate_id());
        let stage = create_in(
            &account,
            NewConversation::new(Kind::Stage).ticket(format!("ticket_{account}")),
        )
        .await;
        let slot = create_in(&account, NewConversation::new(Kind::StageSlot)).await;
        let nested_run = create_in(&account, NewConversation::new(Kind::Run)).await;
        let nested_agent = create_in(&account, NewConversation::new(Kind::RunAgent)).await;

        let stage_row = insert_row(conn, &stage.id, "system", None, "queued").await;
        let slot_row = insert_row(conn, &slot.id, &stage.id, Some(stage_row), "queued").await;
        let run_row = insert_row(conn, &nested_run.id, &slot.id, None, "queued").await;
        let agent_row = insert_row(
            conn,
            &nested_agent.id,
            &nested_run.id,
            Some(run_row),
            "queued",
        )
        .await;

        let tx = conn.begin_tx().await.expect("begin delete tx");
        let stopped = delete_tx(&tx, &stage.id).await.expect("delete stage");
        tx.commit().await.expect("commit delete");

        for id in [&stage.id, &slot.id, &nested_run.id, &nested_agent.id] {
            assert!(stopped.contains(id), "{id} is signalled");
        }
        for row_id in [stage_row, slot_row, run_row, agent_row] {
            let row = crate::agent_messages::get(conn, row_id)
                .await
                .expect("read")
                .expect("row");
            assert_eq!(row.status, crate::agent_messages::Status::Stopped);
            assert_eq!(row.reason.as_deref(), Some("the conversation was deleted"));
        }
        remove_test_rows(conn, &[stage.id, slot.id, nested_run.id, nested_agent.id]).await;
    }

    async fn insert_row(
        conn: &Connection,
        addressee: &str,
        sender: &str,
        parent: Option<i64>,
        status: &str,
    ) -> i64 {
        insert_row_with(conn, addressee, sender, parent, status, 1).await
    }

    async fn insert_row_with(
        conn: &Connection,
        addressee: &str,
        sender: &str,
        parent: Option<i64>,
        status: &str,
        is_request: i64,
    ) -> i64 {
        let now = db::now();
        conn.execute(
            "INSERT INTO messages \
         (parent, addressee, sender, text, is_request, status, created_at, updated_at) \
         VALUES (?1, ?2, ?3, 'probe', ?4, ?5, ?6, ?6)",
            params![parent, addressee, sender, is_request, status, now],
        )
        .await
        .expect("insert message row");
        let rows = conn
            .query(
                "SELECT id FROM messages WHERE addressee = ?1 AND parent IS ?2 AND is_request = ?3 \
             ORDER BY id DESC LIMIT 1",
                params![addressee, parent, is_request],
            )
            .await
            .expect("read inserted row id");
        rows[0].get::<i64>(0).expect("row id")
    }

    #[tokio::test]
    async fn the_alive_guard_tracks_unfinished_rows_and_code_children() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_id();
        let unfinished = create(
            &NewConversation::new(Kind::Assistant).account(format!("alive_addressee_{suffix}")),
        )
        .await
        .expect("unfinished addressee");
        let sender = create(
            &NewConversation::new(Kind::Assistant).account(format!("alive_sender_{suffix}")),
        )
        .await
        .expect("unfinished sender");
        let finished = create(
            &NewConversation::new(Kind::Assistant).account(format!("alive_finished_{suffix}")),
        )
        .await
        .expect("finished conversation");
        let parent = create(
            &NewConversation::new(Kind::Stage)
                .name(format!("alive_stage_{suffix}"))
                .account(format!("alive_parent_{suffix}")),
        )
        .await
        .expect("active code conversation");
        let child =
            create(&NewConversation::new(Kind::Assistant).account(format!("alive_child_{suffix}")))
                .await
                .expect("child conversation");
        let note_target =
            create(&NewConversation::new(Kind::Assistant).account(format!("alive_note_{suffix}")))
                .await
                .expect("note target conversation");

        let addressee_row = insert_row(conn, &unfinished.id, "user:alice", None, "queued").await;
        let sender_row = insert_row(conn, "someone_else", &sender.id, None, "running").await;
        let finished_row = insert_row(conn, &finished.id, "user:alice", None, "done").await;
        let parent_row = insert_row(conn, &parent.id, "system", None, "running").await;
        let child_row = insert_row(conn, &child.id, "system", Some(parent_row), "done").await;
        let note_row =
            insert_note_row(conn, &note_target.id, "system", Some(parent_row), "done").await;

        assert!(
            is_alive(conn, &unfinished).await.expect("guard"),
            "an unfinished row as addressee is alive"
        );
        assert!(
            is_alive(conn, &sender).await.expect("guard"),
            "an unfinished row as sender is alive"
        );
        assert!(
            !is_alive(conn, &finished).await.expect("guard"),
            "a finished row is not alive"
        );
        assert!(
            is_alive(conn, &child).await.expect("guard"),
            "a child of an active code top-level row is alive"
        );
        assert!(
            !is_alive(conn, &note_target).await.expect("guard"),
            "a delivery note is not a work child of the code row"
        );

        let alive = alive_ids(conn).await.expect("alive ids");
        for id in [&unfinished.id, &sender.id, &parent.id, &child.id] {
            assert!(alive.contains(id), "{id} is alive");
        }
        assert!(
            !alive.contains(&finished.id),
            "the finished one is not alive"
        );

        conn.execute(
            "UPDATE messages SET status = 'done' WHERE id = ?1",
            params![parent_row],
        )
        .await
        .expect("finish parent row");
        assert!(
            !is_alive(conn, &child).await.expect("guard"),
            "the child stops being alive once its code parent row finishes"
        );

        conn.execute(
            "DELETE FROM messages WHERE id IN (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                addressee_row,
                sender_row,
                finished_row,
                parent_row,
                child_row,
                note_row
            ],
        )
        .await
        .expect("clean up message rows");
        for id in [
            &unfinished.id,
            &sender.id,
            &finished.id,
            &parent.id,
            &child.id,
            &note_target.id,
        ] {
            let tx = conn.begin_tx().await.expect("begin cleanup tx");
            delete_tx(&tx, id).await.expect("delete conversation");
            tx.commit().await.expect("commit cleanup");
        }
    }

    fn with_role(kind: Kind, role: &str) -> Conversation {
        let mut conv = conversation(kind, "acct", "ws");
        conv.role = role.to_string();
        conv
    }

    #[test]
    fn role_label_uses_the_custom_role_name_or_the_derived_role() {
        for kind in [Kind::Role, Kind::RoleBranch, Kind::RoleRun] {
            assert_eq!(
                with_role(kind, "writer").role_label(),
                "writer",
                "{}",
                kind.as_str()
            );
        }
        assert_eq!(
            with_role(Kind::StageSlot, "engineer").role_label(),
            "engineer"
        );
        assert_eq!(with_role(Kind::Run, "analyst").role_label(), "analyst");
        assert_eq!(with_role(Kind::RunAgent, "analyst").role_label(), "analyst");
        assert_eq!(with_role(Kind::RunAgent, "").role_label(), "worker");
        assert_eq!(
            conversation(Kind::Branch, "acct", "ws").role_label(),
            "worker"
        );
        assert_eq!(
            conversation(Kind::Assistant, "acct", "").role_label(),
            "assistant"
        );
        assert_eq!(
            conversation(Kind::Manager, "acct", "ws").role_label(),
            "manager"
        );
        assert_eq!(
            conversation(Kind::Cleanup, "acct", "ws").role_label(),
            "sanitation"
        );
        assert_eq!(
            conversation(Kind::Discovery, "acct", "ws").role_label(),
            "discovery"
        );
        assert_eq!(
            conversation(Kind::Maintainer, "acct", "ws").role_label(),
            "maintainer"
        );
    }

    #[test]
    fn role_label_falls_back_to_the_kind_for_code_kinds_without_a_role() {
        assert_eq!(
            conversation(Kind::Stage, "acct", "ws").role_label(),
            "stage"
        );
        assert_eq!(
            conversation(Kind::Chain, "acct", "ws").role_label(),
            "chain"
        );
        assert_eq!(with_role(Kind::Run, "").role_label(), "custom");
        assert_eq!(with_role(Kind::StageSlot, "").role_label(), "custom");
    }

    #[tokio::test]
    async fn is_alive_tx_matches_is_alive_for_unfinished_rows() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_id();
        let conv =
            create(&NewConversation::new(Kind::Assistant).account(format!("alive_tx_{suffix}")))
                .await
                .expect("conversation");
        assert!(!is_alive(conn, &conv).await.expect("guard"));
        let row = insert_row(conn, &conv.id, "user:alice", None, "queued").await;
        assert!(is_alive(conn, &conv).await.expect("guard"));
        let tx = conn.begin_tx().await.expect("begin tx");
        assert!(is_alive_tx(&tx, &conv).await.expect("guard in tx"));
        tx.commit().await.expect("commit tx");
        conn.execute("DELETE FROM messages WHERE id = ?1", params![row])
            .await
            .expect("delete row");
        let tx = conn.begin_tx().await.expect("begin cleanup tx");
        delete_tx(&tx, &conv.id).await.expect("delete conversation");
        tx.commit().await.expect("commit cleanup");
    }
}
