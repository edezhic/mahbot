//! The MCP connection records: one row per named server, in the consolidated domain store.
//!
//! The row holds no secret. A connection's environment values, static token, OAuth client and
//! tokens live in the configuration table under `mcp:<server>:…` keys (see [`super::credentials`]);
//! the row holds only the environment's KEY NAMES, so a listing can print it whole.

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::db;

crate::define_store! {
    pub(crate) static MCP_SERVERS: McpServerStore,
    expect = "MCP_SERVERS not initialized — call init_all_stores() first",
}

// `created_at` / `updated_at` stay in the table as audit columns the debug surface reads; this
// store never selects them.
crate::columns! {
    MCP_SERVER_COLUMNS [MS] {
        NAME           => "name",
        KIND           => "kind",
        TARGET         => "target",
        ARGS           => "args",
        ENV_KEYS       => "env_keys",
        STATE          => "state",
        LAST_ERROR     => "last_error",
        TOOLS          => "tools",
        RESOURCES      => "resources",
        PROMPTS        => "prompts",
        DISABLED_TOOLS => "disabled_tools",
        ERA            => "era",
        LAST_STARTED_AT => "last_started_at",
    }
}

/// Whether a connection is remote (a URL) or local (a command on this machine).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServerKind {
    Remote,
    Local,
}

impl ServerKind {
    #[must_use]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Remote => "remote",
            Self::Local => "local",
        }
    }

    pub(crate) fn parse(value: &str) -> Result<Self> {
        match value {
            "remote" => Ok(Self::Remote),
            "local" => Ok(Self::Local),
            other => anyhow::bail!("unknown connection kind '{other}'"),
        }
    }
}

/// A connection's state. `expired` is not one of these: an expired sign-in is a failure whose
/// reason says it expired.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServerState {
    /// The last start succeeded and its catalogue is current.
    Connected,
    /// OAuth is needed before the server can be reached.
    AwaitingSignIn,
    /// Never started, or not started since the product last booted.
    NotStarted,
    /// The last start or call failed; [`ServerRow::last_error`] carries the reason.
    Failed,
    /// The owner turned it off; it is neither started nor reachable.
    Disabled,
}

impl ServerState {
    #[must_use]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Connected => "connected",
            Self::AwaitingSignIn => "awaiting_sign_in",
            Self::NotStarted => "not_started",
            Self::Failed => "failed",
            Self::Disabled => "disabled",
        }
    }

    /// The words every surface prints.
    #[must_use]
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Connected => "connected",
            Self::AwaitingSignIn => "awaiting sign-in",
            Self::NotStarted => "not started",
            Self::Failed => "failed",
            Self::Disabled => "disabled",
        }
    }

    pub(crate) fn parse(value: &str) -> Result<Self> {
        match value {
            "connected" => Ok(Self::Connected),
            "awaiting_sign_in" => Ok(Self::AwaitingSignIn),
            "not_started" => Ok(Self::NotStarted),
            "failed" => Ok(Self::Failed),
            "disabled" => Ok(Self::Disabled),
            other => anyhow::bail!("unknown connection state '{other}'"),
        }
    }
}

/// One tool a server offers, as the last successful start reported it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct ToolInfo {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default)]
    pub input_schema: serde_json::Value,
}

/// One resource a server offers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct ResourceInfo {
    pub uri: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
}

/// One prompt template a server offers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct PromptInfo {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default)]
    pub arguments: Vec<PromptArgumentInfo>,
}

/// One argument a prompt template accepts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct PromptArgumentInfo {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default)]
    pub required: bool,
}

/// What a start reports about a connection, written to the record in one statement: the catalogue it
/// read, the era it negotiated, and the state that catalogue leaves — `connected` when it was read,
/// `failed` or `awaiting sign-in` when it was not, with the reason.
pub(crate) struct Catalogue {
    pub era: String,
    pub tools: Vec<ToolInfo>,
    pub resources: Vec<ResourceInfo>,
    pub prompts: Vec<PromptInfo>,
    pub state: ServerState,
    pub error: Option<String>,
}

impl Catalogue {
    /// A connection whose catalogue was read and held nothing.
    #[cfg(test)]
    pub(crate) fn empty() -> Self {
        Self {
            era: "2026-07-28".to_string(),
            tools: Vec::new(),
            resources: Vec::new(),
            prompts: Vec::new(),
            state: ServerState::Connected,
            error: None,
        }
    }
}

/// One connection record.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ServerRow {
    pub name: String,
    pub kind: ServerKind,
    /// A URL for a remote connection; the command for a local one.
    pub target: String,
    /// The local command's arguments.
    pub args: Vec<String>,
    /// The environment variable NAMES a local command is given. Values are credentials.
    pub env_keys: Vec<String>,
    pub state: ServerState,
    pub last_error: Option<String>,
    pub tools: Vec<ToolInfo>,
    pub resources: Vec<ResourceInfo>,
    pub prompts: Vec<PromptInfo>,
    pub disabled_tools: Vec<String>,
    /// The protocol revision the last successful handshake negotiated.
    pub era: Option<String>,
    pub last_started_at: Option<String>,
}

impl ServerRow {
    /// The tools the model may call: everything the server reported except the switched-off ones.
    #[must_use]
    pub(crate) fn enabled_tools(&self) -> Vec<&ToolInfo> {
        self.tools
            .iter()
            .filter(|tool| !self.disabled_tools.contains(&tool.name))
            .collect()
    }

    /// The count the status list and the catalogue show.
    #[must_use]
    pub(crate) fn enabled_tool_count(&self) -> usize {
        self.enabled_tools().len()
    }
}

/// The standing a write has. An owner action — a command, a disable, a removal, a sign-out — writes
/// unconditionally; a background writer — a start, a call, a token refresh, a sign-in — writes only
/// while the record and the credential it began with are still the ones in force, so its late result
/// can never undo what the owner did.
///
/// Every state, catalogue and token writer takes one, so no path can write without stating which it
/// is: the guard is a parameter, not a step each writer has to remember. The record's structural
/// writes — an `add`, an `update`, a `remove`, an enable, a tool switch — are the owner's commands
/// and are only reachable from them, so they need no claim.
#[derive(Debug, Clone)]
pub(crate) struct WriteClaim {
    name: String,
    /// `None` is the owner's own action.
    background: Option<Claim>,
}

#[derive(Debug, Clone)]
struct Claim {
    /// The credential generation the writer began with ([`super::credentials::epoch`]).
    epoch: u64,
    /// The record the writer began with.
    record: Fingerprint,
}

/// What a claim compares: everything that makes a record describe one particular server.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Fingerprint {
    kind: ServerKind,
    target: String,
    args: Vec<String>,
    env_keys: Vec<String>,
}

impl Fingerprint {
    fn of(row: &ServerRow) -> Self {
        Self {
            kind: row.kind,
            target: row.target.clone(),
            args: row.args.clone(),
            env_keys: row.env_keys.clone(),
        }
    }
}

impl WriteClaim {
    /// The owner's own action.
    pub(crate) fn action(name: &str) -> Self {
        Self {
            name: name.to_string(),
            background: None,
        }
    }

    /// A background writer's claim, captured from the record it began with.
    pub(crate) fn background(row: &ServerRow) -> Self {
        Self {
            name: row.name.clone(),
            background: Some(Claim {
                epoch: super::credentials::epoch(&row.name),
                record: Fingerprint::of(row),
            }),
        }
    }

    /// The connection this write is about.
    #[must_use]
    pub(crate) fn name(&self) -> &str {
        &self.name
    }
}

/// A counter bumped after every write. [`super::watch_store`] is its one subscriber: it rebuilds the
/// Settings snapshot and repaints, so no caller has to ask and the store never reaches into the
/// presentation layer to do it.
static REVISION: std::sync::OnceLock<tokio::sync::watch::Sender<u64>> = std::sync::OnceLock::new();

fn revision() -> &'static tokio::sync::watch::Sender<u64> {
    REVISION.get_or_init(|| tokio::sync::watch::channel(0).0)
}

/// A receiver that yields once per store write.
pub(crate) fn subscribe() -> tokio::sync::watch::Receiver<u64> {
    revision().subscribe()
}

fn bump() {
    revision().send_modify(|revision| *revision += 1);
}

/// Whether a write with this standing may land now: an owner action always may; a background claim
/// only while the record still describes the same server and the credential has not moved.
pub(crate) async fn claim_holds(claim: &WriteClaim) -> bool {
    let Some(background) = &claim.background else {
        return true;
    };
    if super::credentials::epoch(claim.name()) != background.epoch {
        return false;
    }
    store()
        .get(claim.name())
        .await
        .ok()
        .flatten()
        .is_some_and(|row| {
            background.record == Fingerprint::of(&row) && row.state != ServerState::Disabled
        })
}

fn json_vec<T: Serialize>(value: &T) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| "[]".to_string())
}

fn parse_vec<T: for<'de> Deserialize<'de>>(raw: &str) -> Vec<T> {
    serde_json::from_str(raw).unwrap_or_default()
}

impl McpServerStore {
    /// Every connection, ordered by name.
    pub(crate) async fn list(&self) -> Result<Vec<ServerRow>> {
        let sql = format!("SELECT {MCP_SERVER_COLUMNS} FROM mcp_servers ORDER BY name ASC");
        let rows = self.conn.query(&sql, db::params![]).await?;
        rows.iter().map(row_from).collect()
    }

    /// One connection by name.
    pub(crate) async fn get(&self, name: &str) -> Result<Option<ServerRow>> {
        let sql = format!("SELECT {MCP_SERVER_COLUMNS} FROM mcp_servers WHERE name = ?1");
        let rows = self.conn.query(&sql, db::params![name]).await?;
        rows.first().map(row_from).transpose()
    }

    /// One connection by name, refused when there is none.
    pub(crate) async fn require(&self, name: &str) -> Result<ServerRow> {
        self.get(name)
            .await?
            .ok_or_else(|| anyhow::anyhow!("no MCP server named '{name}'"))
    }

    /// Whether a connection of that name exists.
    pub(crate) async fn exists(&self, name: &str) -> Result<bool> {
        Ok(self.get(name).await?.is_some())
    }

    /// Insert a new connection, or replace the target, arguments and environment of an existing
    /// one while keeping its identity, per-tool switches and grants. The catalogue starts fresh:
    /// the one the record held described the old target. `created_at` is kept on update.
    ///
    /// The engine's own `INSERT ... ON CONFLICT ... DO UPDATE` aborts under change capture (see
    /// [`db::Connection::upsert_row`]), so the update runs first and the insert only creates.
    pub(crate) async fn upsert(
        &self,
        name: &str,
        kind: ServerKind,
        target: &str,
        args: &[String],
        env_keys: &[String],
    ) -> Result<()> {
        let now = db::now();
        // A reconfiguration starts fresh — the catalogue the record held described the old target —
        // while a disabled connection stays disabled. The state is decided in the statement, so a
        // `disable` racing this command is not overwritten by it.
        self.conn
            .upsert_row(
                "UPDATE mcp_servers SET kind = ?2, target = ?3, args = ?4, env_keys = ?5, \
                 state = CASE WHEN state = ?6 THEN state ELSE ?7 END, last_error = NULL, \
                 tools = '[]', resources = '[]', prompts = '[]', era = NULL, \
                 last_started_at = NULL, updated_at = ?8 WHERE name = ?1",
                || {
                    db::params![
                        name,
                        kind.as_str(),
                        target,
                        json_vec(&args),
                        json_vec(&env_keys),
                        ServerState::Disabled.as_str(),
                        ServerState::NotStarted.as_str(),
                        now.as_str(),
                    ]
                },
                "INSERT INTO mcp_servers \
                 (name, kind, target, args, env_keys, state, last_error, tools, resources, prompts, \
                  disabled_tools, era, last_started_at, created_at, updated_at) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, NULL, '[]', '[]', '[]', '[]', NULL, NULL, ?7, ?7) \
                 ON CONFLICT(name) DO NOTHING",
                db::params![
                    name,
                    kind.as_str(),
                    target,
                    json_vec(&args),
                    json_vec(&env_keys),
                    ServerState::NotStarted.as_str(),
                    now.as_str(),
                ],
            )
            .await?;
        bump();
        Ok(())
    }

    /// Delete a connection. The caller drops its credentials and grants.
    pub(crate) async fn remove(&self, name: &str) -> Result<bool> {
        let changed = self
            .conn
            .execute("DELETE FROM mcp_servers WHERE name = ?1", db::params![name])
            .await?;
        if changed > 0 {
            bump();
        }
        Ok(changed > 0)
    }

    /// Set a connection's state and last error, if `owner` still holds it. A disabled connection
    /// stays disabled — the statement names that state, so the rule is where it applies — and a
    /// start or a sign-in that was in flight when the owner switched it off cannot turn it back on.
    /// Returns whether the write landed.
    pub(crate) async fn set_state(
        &self,
        owner: &WriteClaim,
        state: ServerState,
        last_error: Option<&str>,
    ) -> Result<bool> {
        if !claim_holds(owner).await {
            return Ok(false);
        }
        let disabled = ServerState::Disabled.as_str();
        let changed = self
            .conn
            .execute(
                &format!(
                    "UPDATE mcp_servers SET state = ?2, last_error = ?3, updated_at = ?4 \
                     WHERE name = ?1 AND (state <> '{disabled}' OR ?2 = '{disabled}')"
                ),
                db::params![owner.name(), state.as_str(), last_error, db::now()],
            )
            .await?;
        if changed > 0 {
            bump();
        }
        Ok(changed > 0)
    }

    /// A connection whose live handle was dropped is "not started" again: the record must not keep
    /// saying `connected` when nothing holds a connection, or `tools` would print the catalogue of a
    /// server that is not running. The catalogue stays — it is what the last start reported — and
    /// any other state (a sign-in, a failure, a disable) is left alone.
    ///
    /// This is the one write that needs no [`WriteClaim`]: it can only demote `connected`, and every
    /// owner action either leaves that state already or deletes the row.
    pub(crate) async fn mark_not_started_if_connected(&self, name: &str) -> Result<bool> {
        let connected = ServerState::Connected.as_str();
        let changed = self
            .conn
            .execute(
                &format!(
                    "UPDATE mcp_servers SET state = ?2, updated_at = ?3 \
                     WHERE name = ?1 AND state = '{connected}'"
                ),
                db::params![name, ServerState::NotStarted.as_str(), db::now()],
            )
            .await?;
        if changed > 0 {
            bump();
        }
        Ok(changed > 0)
    }

    /// Turn a disabled connection back on. This is the one write that may leave the disabled
    /// state — everything else leaves a disabled connection alone.
    pub(crate) async fn enable(&self, name: &str) -> Result<()> {
        self.conn
            .execute(
                "UPDATE mcp_servers SET state = ?2, last_error = NULL, updated_at = ?3 \
                 WHERE name = ?1",
                db::params![name, ServerState::NotStarted.as_str(), db::now()],
            )
            .await?;
        bump();
        Ok(())
    }

    /// Record what a start reported — the catalogue and the era, and in the same statement the state
    /// that catalogue leaves — if `owner` still holds the connection. A start whose tool list failed
    /// records that as the state, so the record is never briefly "connected" with a catalogue nobody
    /// could read; a connection the owner disabled or reconfigured while it was starting keeps the
    /// owner's state. Returns whether the write landed.
    pub(crate) async fn set_catalogue(
        &self,
        owner: &WriteClaim,
        catalogue: &Catalogue,
    ) -> Result<bool> {
        if !claim_holds(owner).await {
            return Ok(false);
        }
        let disabled = ServerState::Disabled.as_str();
        let changed = self
            .conn
            .execute(
                &format!(
                    "UPDATE mcp_servers SET state = ?2, last_error = ?3, tools = ?4, \
                     resources = ?5, prompts = ?6, era = ?7, last_started_at = ?8, updated_at = ?8 \
                     WHERE name = ?1 AND state <> '{disabled}'"
                ),
                db::params![
                    owner.name(),
                    catalogue.state.as_str(),
                    catalogue.error.as_deref(),
                    json_vec(&catalogue.tools),
                    json_vec(&catalogue.resources),
                    json_vec(&catalogue.prompts),
                    catalogue.era.as_str(),
                    db::now(),
                ],
            )
            .await?;
        if changed > 0 {
            bump();
        }
        Ok(changed > 0)
    }

    /// Turn one tool off or on, keeping the rest of the record.
    pub(crate) async fn set_tool_enabled(
        &self,
        name: &str,
        tool: &str,
        enabled: bool,
    ) -> Result<()> {
        let mut row = self.require(name).await?;
        row.disabled_tools.retain(|entry| entry != tool);
        if !enabled {
            row.disabled_tools.push(tool.to_string());
        }
        self.conn
            .execute(
                "UPDATE mcp_servers SET disabled_tools = ?2, updated_at = ?3 WHERE name = ?1",
                db::params![name, json_vec(&row.disabled_tools), db::now()],
            )
            .await?;
        bump();
        Ok(())
    }

    /// Reset the states a restart invalidates. A connection that was live is "not started" — a
    /// local server has to be started again on first use. A remote connection's sign-in that was
    /// RUNNING becomes a failure that says it was interrupted; one that was merely waiting for a
    /// sign-in no flow had started keeps waiting, because that is still the truth. A local
    /// connection has no sign-in, so it only loses the state that never applied to it.
    pub(crate) async fn reset_after_restart(&self) -> Result<()> {
        self.conn
            .execute(
                "UPDATE mcp_servers SET state = ?1, last_error = NULL WHERE state = ?2",
                db::params![
                    ServerState::NotStarted.as_str(),
                    ServerState::Connected.as_str()
                ],
            )
            .await?;
        // The message names the connection, so it is written per row rather than once.
        let interrupted = self
            .conn
            .query(
                "SELECT name FROM mcp_servers WHERE state = ?1 AND kind = ?2 AND last_error = ?3",
                db::params![
                    ServerState::AwaitingSignIn.as_str(),
                    ServerKind::Remote.as_str(),
                    super::SIGN_IN_IN_PROGRESS,
                ],
            )
            .await?;
        for row in &interrupted {
            let name: String = row.get(0)?;
            self.conn
                .execute(
                    "UPDATE mcp_servers SET state = ?1, last_error = ?2 WHERE name = ?3",
                    db::params![
                        ServerState::Failed.as_str(),
                        format!(
                            "the sign-in was interrupted by a restart — run {}",
                            super::sign_in_command(&name)
                        ),
                        name,
                    ],
                )
                .await?;
        }
        self.conn
            .execute(
                "UPDATE mcp_servers SET state = ?1, last_error = NULL WHERE state = ?2 AND kind = ?3",
                db::params![
                    ServerState::NotStarted.as_str(),
                    ServerState::AwaitingSignIn.as_str(),
                    ServerKind::Local.as_str(),
                ],
            )
            .await?;
        bump();
        Ok(())
    }
}
fn row_from(row: &db::Row) -> Result<ServerRow> {
    Ok(ServerRow {
        name: row.get(COL_MS_NAME)?,
        kind: ServerKind::parse(&row.get::<String>(COL_MS_KIND)?)?,
        target: row.get(COL_MS_TARGET)?,
        args: parse_vec(&row.get::<String>(COL_MS_ARGS)?),
        env_keys: parse_vec(&row.get::<String>(COL_MS_ENV_KEYS)?),
        state: ServerState::parse(&row.get::<String>(COL_MS_STATE)?)?,
        last_error: row.get(COL_MS_LAST_ERROR)?,
        tools: parse_vec(&row.get::<String>(COL_MS_TOOLS)?),
        resources: parse_vec(&row.get::<String>(COL_MS_RESOURCES)?),
        prompts: parse_vec(&row.get::<String>(COL_MS_PROMPTS)?),
        disabled_tools: parse_vec(&row.get::<String>(COL_MS_DISABLED_TOOLS)?),
        era: row.get(COL_MS_ERA)?,
        last_started_at: row.get(COL_MS_LAST_STARTED_AT)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::test::STORE_LOCK;

    /// The owner's own write, as every test in this module makes.
    fn owner(name: &str) -> WriteClaim {
        WriteClaim::action(name)
    }

    /// A background write whose claim has moved on is refused by the store itself: an owner action
    /// that landed while a start, a call or a refresh was in flight keeps its state, because the
    /// guard is a parameter of every writer rather than a step each one remembers.
    #[tokio::test]
    async fn a_stale_background_write_is_refused() {
        crate::util::test::init_test_stores().await;
        let _guard = STORE_LOCK.lock().await;
        let name = "mcp-store-stale-write";
        let _ = store().remove(name).await;
        store()
            .upsert(
                name,
                ServerKind::Remote,
                "https://example.test/mcp",
                &[],
                &[],
            )
            .await
            .expect("insert");
        let claim = WriteClaim::background(&store().require(name).await.expect("read"));
        assert!(
            store()
                .set_catalogue(&claim, &Catalogue::empty())
                .await
                .expect("catalogue"),
            "a claim nothing has disturbed writes"
        );

        // The owner disables the connection: the claim taken before that owns nothing any more.
        store()
            .set_state(&owner(name), ServerState::Disabled, None)
            .await
            .expect("disable");
        assert!(
            !store()
                .set_state(&claim, ServerState::Connected, None)
                .await
                .expect("state"),
            "a stale claim cannot write a state"
        );
        assert!(
            !store()
                .set_catalogue(&claim, &Catalogue::empty())
                .await
                .expect("catalogue"),
            "a stale claim cannot write a catalogue"
        );
        let row = store().require(name).await.expect("read");
        assert_eq!(row.state, ServerState::Disabled, "the owner's state stands");

        // A credential an owner action replaced invalidates the claim just as a disable does.
        store().enable(name).await.expect("enable");
        store()
            .set_state(&owner(name), ServerState::Connected, None)
            .await
            .expect("connected");
        let claim = WriteClaim::background(&store().require(name).await.expect("read"));
        crate::mcp::credentials::bump_epoch(name);
        assert!(
            !store()
                .set_state(&claim, ServerState::Failed, Some("a stale start"))
                .await
                .expect("state"),
            "a claim taken before the credential moved writes nothing"
        );
        assert_eq!(
            store().require(name).await.expect("read").state,
            ServerState::Connected
        );
        let _ = store().remove(name).await;
    }

    /// A connection whose live handle is gone is not `connected` any more: the record and the
    /// connection never disagree, so `tools` starts the server again instead of printing the
    /// catalogue of one that is not running. The catalogue and every other state are left alone.
    #[tokio::test]
    async fn a_dropped_connection_is_no_longer_connected() {
        crate::util::test::init_test_stores().await;
        let _guard = STORE_LOCK.lock().await;
        let name = "mcp-store-dropped";
        let _ = store().remove(name).await;
        store()
            .upsert(
                name,
                ServerKind::Remote,
                "https://example.test/mcp",
                &[],
                &[],
            )
            .await
            .expect("insert");
        store()
            .set_catalogue(
                &owner(name),
                &Catalogue {
                    tools: vec![ToolInfo {
                        name: "t".to_string(),
                        description: None,
                        input_schema: serde_json::json!({"type": "object"}),
                    }],
                    ..Catalogue::empty()
                },
            )
            .await
            .expect("catalogue");
        assert!(
            store()
                .mark_not_started_if_connected(name)
                .await
                .expect("mark")
        );
        let row = store().get(name).await.expect("read").expect("present");
        assert_eq!(row.state, ServerState::NotStarted);
        assert_eq!(
            row.tools.len(),
            1,
            "the catalogue the last start reported stays"
        );
        assert!(
            !store()
                .mark_not_started_if_connected(name)
                .await
                .expect("mark"),
            "a connection that is not connected is left alone"
        );

        // A sign-in is not a live connection: dropping one must not turn awaiting into not started.
        store()
            .set_state(&owner(name), ServerState::AwaitingSignIn, Some("waiting"))
            .await
            .expect("awaiting");
        assert!(
            !store()
                .mark_not_started_if_connected(name)
                .await
                .expect("mark")
        );
        assert_eq!(
            store().require(name).await.expect("read").state,
            ServerState::AwaitingSignIn
        );
        let _ = store().remove(name).await;
    }

    /// One test, not two, and under the store lock: `reset_after_restart` rewrites every row, so a
    /// sibling could reset the row this one is asserting on.
    #[tokio::test]
    async fn a_connection_round_trips_keeps_its_switches_and_resets_on_restart() {
        crate::util::test::init_test_stores().await;
        let _guard = STORE_LOCK.lock().await;
        let name = "mcp-store-round-trip";
        let _ = store().remove(name).await;
        store()
            .upsert(
                name,
                ServerKind::Local,
                "uvx",
                &["pkg".to_string()],
                &["TOKEN".to_string()],
            )
            .await
            .expect("insert");
        let row = store().get(name).await.expect("read").expect("present");
        assert_eq!(row.kind, ServerKind::Local);
        assert_eq!(row.state, ServerState::NotStarted);
        assert_eq!(row.args, vec!["pkg".to_string()]);
        assert_eq!(row.env_keys, vec!["TOKEN".to_string()]);

        store()
            .set_catalogue(
                &owner(name),
                &Catalogue {
                    tools: vec![ToolInfo {
                        name: "t".to_string(),
                        description: Some("a tool".to_string()),
                        input_schema: serde_json::json!({"type": "object"}),
                    }],
                    ..Catalogue::empty()
                },
            )
            .await
            .expect("catalogue");
        let row = store().get(name).await.expect("read").expect("present");
        assert_eq!(row.state, ServerState::Connected);
        assert_eq!(row.era.as_deref(), Some("2026-07-28"));
        assert_eq!(row.enabled_tool_count(), 1);

        store()
            .set_tool_enabled(name, "t", false)
            .await
            .expect("switch off");
        assert_eq!(
            store()
                .get(name)
                .await
                .expect("read")
                .expect("present")
                .enabled_tool_count(),
            0
        );

        // Reconfiguring keeps the per-tool switch but starts the catalogue fresh.
        store()
            .upsert(
                name,
                ServerKind::Local,
                "uvx",
                &["pkg".to_string()],
                &["TOKEN".to_string()],
            )
            .await
            .expect("update");
        let row = store().get(name).await.expect("read").expect("present");
        assert_eq!(row.state, ServerState::NotStarted);
        assert!(row.disabled_tools.contains(&"t".to_string()));

        // An interrupted sign-in becomes a failure that says so, never a permanent "awaiting".
        // Only a remote connection has a sign-in: a local one returns to not started.
        store()
            .set_state(&owner(name), ServerState::AwaitingSignIn, None)
            .await
            .expect("awaiting");
        store().reset_after_restart().await.expect("reset");
        let row = store().get(name).await.expect("read").expect("present");
        assert_eq!(row.state, ServerState::NotStarted);
        assert!(row.last_error.is_none());

        let remote = "mcp-store-round-trip-remote";
        let _ = store().remove(remote).await;
        store()
            .upsert(
                remote,
                ServerKind::Remote,
                "https://example.test/mcp",
                &[],
                &[],
            )
            .await
            .expect("insert remote");
        // A sign-in that was RUNNING becomes a failure that says it was interrupted...
        store()
            .set_state(
                &owner(remote),
                ServerState::AwaitingSignIn,
                Some(crate::mcp::SIGN_IN_IN_PROGRESS),
            )
            .await
            .expect("awaiting");
        store().reset_after_restart().await.expect("reset");
        let row = store().get(remote).await.expect("read").expect("present");
        assert_eq!(row.state, ServerState::Failed);
        assert!(
            row.last_error.as_deref().is_some_and(|error| {
                error.contains("interrupted") && error.contains(remote) && !error.contains("<name>")
            }),
            "an interrupted sign-in is a failure that says so, naming the connection: {:?}",
            row.last_error
        );

        // ...while one that was merely waiting keeps waiting: no flow ever started, so nothing was
        // interrupted.
        store()
            .set_state(
                &owner(remote),
                ServerState::AwaitingSignIn,
                Some("the server requires a sign-in — run `mahbot mcp login --server mcp-store-round-trip-remote`"),
            )
            .await
            .expect("awaiting");
        store().reset_after_restart().await.expect("reset");
        let row = store().get(remote).await.expect("read").expect("present");
        assert_eq!(row.state, ServerState::AwaitingSignIn);
        let _ = store().remove(remote).await;

        assert!(store().remove(name).await.expect("remove"));
        assert!(store().get(name).await.expect("read").is_none());
        assert!(
            store().require(name).await.is_err(),
            "a missing connection is refused by name"
        );
    }

    /// A reconfiguration replaces the target and clears the catalogue that described the old one,
    /// while the per-tool switches and a disabled state survive it. This is the path
    /// `mahbot mcp update` takes, and it runs under change capture like every write on the domain
    /// store.
    #[tokio::test]
    async fn a_reconfiguration_replaces_the_target_and_keeps_the_switches() {
        let (store, _tmp) = crate::open_test_store!(McpServerStore, "mcp");
        store
            .upsert("s", ServerKind::Remote, "https://a.test/mcp", &[], &[])
            .await
            .expect("insert");
        store
            .set_catalogue(
                &owner("s"),
                &Catalogue {
                    tools: vec![
                        ToolInfo {
                            name: "t".to_string(),
                            description: None,
                            input_schema: serde_json::json!({"type": "object"}),
                        },
                        ToolInfo {
                            name: "keep".to_string(),
                            description: None,
                            input_schema: serde_json::json!({"type": "object"}),
                        },
                    ],
                    ..Catalogue::empty()
                },
            )
            .await
            .expect("catalogue");
        store
            .set_tool_enabled("s", "t", false)
            .await
            .expect("switch off");
        store
            .set_state(&owner("s"), ServerState::Disabled, None)
            .await
            .expect("disable");
        store
            .upsert("s", ServerKind::Remote, "https://b.test/mcp", &[], &[])
            .await
            .expect("reconfigure");
        let row = store.get("s").await.expect("read").expect("present");
        assert_eq!(row.target, "https://b.test/mcp");
        assert!(row.tools.is_empty(), "the old target's catalogue is gone");
        assert_eq!(
            row.disabled_tools,
            vec!["t".to_string()],
            "a per-tool switch survives the reconfiguration"
        );
        assert_eq!(
            row.state,
            ServerState::Disabled,
            "a disabled connection stays disabled across a reconfiguration"
        );
    }

    /// A disable that lands while a start is in flight is not undone by it: the state write and the
    /// catalogue write both leave a disabled row alone.
    #[tokio::test]
    async fn a_disabled_connection_is_not_switched_back_on_by_a_start() {
        let (store, _tmp) = crate::open_test_store!(McpServerStore, "mcp");
        store
            .upsert("s", ServerKind::Remote, "https://a.test/mcp", &[], &[])
            .await
            .expect("insert");
        store
            .set_state(&owner("s"), ServerState::Disabled, None)
            .await
            .expect("disable");
        store
            .set_catalogue(&owner("s"), &Catalogue::empty())
            .await
            .expect("catalogue");
        store
            .set_state(&owner("s"), ServerState::Connected, None)
            .await
            .expect("connect");
        let row = store.get("s").await.expect("read").expect("present");
        assert_eq!(row.state, ServerState::Disabled);
        assert!(
            row.era.is_none(),
            "a disabled connection takes no catalogue"
        );
    }
}
