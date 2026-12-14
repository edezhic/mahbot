//! The MCP connection records: one row per named server, in the consolidated domain store. The row
//! holds no secret — environment values, tokens and OAuth live in the configuration table under
//! `mcp:<server>:…` keys ([`super::credentials`]) — only the environment's KEY NAMES.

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

/// A connection's state. A sign-in the server no longer accepts is a failure, not a state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServerState {
    Connected,
    AwaitingSignIn,
    NotStarted,
    Failed,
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct ToolInfo {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default)]
    pub input_schema: serde_json::Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct ResourceInfo {
    pub uri: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct PromptInfo {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default)]
    pub arguments: Vec<PromptArgumentInfo>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct PromptArgumentInfo {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default)]
    pub required: bool,
}

/// What a start reports about a connection, written in one statement: the catalogue, the era and
/// the state it leaves — `connected` when the catalogue was read, `failed` or `awaiting sign-in`
/// when it was not, with the reason.
pub(crate) struct Catalogue {
    pub era: String,
    pub tools: Vec<ToolInfo>,
    pub resources: Vec<ResourceInfo>,
    pub prompts: Vec<PromptInfo>,
    pub state: ServerState,
    pub error: Option<String>,
}

impl Catalogue {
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

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ServerRow {
    pub name: String,
    pub kind: ServerKind,
    pub target: String,
    pub args: Vec<String>,
    /// The environment variable NAMES a local command is given; values are credentials.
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
    #[must_use]
    pub(crate) fn enabled_tools(&self) -> Vec<&ToolInfo> {
        self.tools
            .iter()
            .filter(|tool| !self.disabled_tools.contains(&tool.name))
            .collect()
    }

    #[must_use]
    pub(crate) fn enabled_tool_count(&self) -> usize {
        self.enabled_tools().len()
    }
}

/// The standing a write has. An owner action — a command, a disable, a removal, a sign-out — writes
/// unconditionally; a background writer — a start, a call, a refresh, a sign-in — writes only while
/// the record and credential it began with are still in force, so its late result can never undo
/// what the owner did.
///
/// Every state, catalogue and token writer takes one; the guard is a parameter, not a step each
/// writer must remember. Structural writes are the owner's commands and need no claim.
#[derive(Debug, Clone)]
pub(crate) struct WriteClaim {
    name: String,
    background: Option<Claim>,
}

#[derive(Debug, Clone)]
struct Claim {
    epoch: u64,
    record: Fingerprint,
}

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
    pub(crate) fn action(name: &str) -> Self {
        Self {
            name: name.to_string(),
            background: None,
        }
    }

    pub(crate) fn background(row: &ServerRow) -> Self {
        Self {
            name: row.name.clone(),
            background: Some(Claim {
                epoch: super::credentials::epoch(&row.name),
                record: Fingerprint::of(row),
            }),
        }
    }

    #[must_use]
    pub(crate) fn name(&self) -> &str {
        &self.name
    }
}

/// A counter bumped after every write; [`super::watch_store`] rebuilds the Settings snapshot and
/// repaints, so no caller asks.
static REVISION: std::sync::OnceLock<tokio::sync::watch::Sender<u64>> = std::sync::OnceLock::new();

fn revision() -> &'static tokio::sync::watch::Sender<u64> {
    REVISION.get_or_init(|| tokio::sync::watch::channel(0).0)
}

pub(crate) fn subscribe() -> tokio::sync::watch::Receiver<u64> {
    revision().subscribe()
}

fn bump() {
    revision().send_modify(|revision| *revision += 1);
}

/// Whether a write with this standing may land: an owner action always; a background claim only
/// while the record still describes the same server.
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
    pub(crate) async fn list(&self) -> Result<Vec<ServerRow>> {
        let sql = format!("SELECT {MCP_SERVER_COLUMNS} FROM mcp_servers ORDER BY name ASC");
        let rows = self.conn.query(&sql, db::params![]).await?;
        rows.iter().map(row_from).collect()
    }

    pub(crate) async fn get(&self, name: &str) -> Result<Option<ServerRow>> {
        let sql = format!("SELECT {MCP_SERVER_COLUMNS} FROM mcp_servers WHERE name = ?1");
        let rows = self.conn.query(&sql, db::params![name]).await?;
        rows.first().map(row_from).transpose()
    }

    pub(crate) async fn require(&self, name: &str) -> Result<ServerRow> {
        self.get(name)
            .await?
            .ok_or_else(|| anyhow::anyhow!("no MCP server named '{name}'"))
    }

    pub(crate) async fn exists(&self, name: &str) -> Result<bool> {
        Ok(self.get(name).await?.is_some())
    }

    /// Insert a new connection, or replace the target, arguments and environment of an existing one
    /// while keeping its identity, per-tool switches and grants; the catalogue starts fresh and
    /// `created_at` is kept on update. The engine's `ON CONFLICT ... DO UPDATE` aborts under change
    /// capture, so the update runs first and the insert only creates.
    pub(crate) async fn upsert(
        &self,
        name: &str,
        kind: ServerKind,
        target: &str,
        args: &[String],
        env_keys: &[String],
    ) -> Result<()> {
        let now = db::now();
        // A reconfiguration starts fresh — the catalogue described the old target — while a
        // disabled connection stays disabled, decided in the statement so a racing `disable` is not
        // overwritten.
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
    /// stays disabled: the statement names that state, so a start in flight cannot turn it back on.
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

    /// A connection whose live handle was dropped is "not started" again, or `tools` would print
    /// the catalogue of a server that is not running; the catalogue stays. The one write needing no
    /// [`WriteClaim`]: it can only demote `connected`, and every owner action either leaves that
    /// state already or deletes the row.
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

    /// Turn a disabled connection back on — the one write that may leave the disabled state.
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

    /// Record what a start reported — the catalogue, the era and the state it leaves — if `owner`
    /// still holds the connection. A failed tool list is recorded as that state, so the record is
    /// never briefly "connected" with an unreadable catalogue.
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

    /// Reset the states a restart invalidates: a live connection is "not started" again, a remote
    /// one left `awaiting sign-in` keeps waiting (no flow is running), and a local one only loses
    /// the state that never applied to it.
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

    fn owner(name: &str) -> WriteClaim {
        WriteClaim::action(name)
    }

    /// A background write whose claim has moved on is refused by the store itself: the guard is a
    /// parameter of every writer, not a step each one remembers.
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

    /// One test, not two, and under the store lock: `reset_after_restart` rewrites every row.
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
        store()
            .set_state(
                &owner(remote),
                ServerState::AwaitingSignIn,
                Some("'mcp-store-round-trip-remote' must be signed in — run `mahbot mcp login --server mcp-store-round-trip-remote`"),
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

    /// A reconfiguration replaces the target and clears the old catalogue, while the per-tool
    /// switches and a disabled state survive — the path `mahbot mcp update` takes.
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

    /// A disable that lands while a start is in flight is not undone by it: both writes leave a
    /// disabled row alone.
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
