//! Connections to Model Context Protocol servers, remote or local, as tools.
//!
//! A connection is a named server with a state ([`ServerState`]), a catalogue of what it reported,
//! per-tool switches and the era it negotiated. Credentials live in the configuration table
//! ([`credentials`]), never in the record.
//!
//! The model reaches connections through one always-present tool ([`crate::tools::McpTool`]) and a
//! catalogue block ([`catalogue`]); adding, removing, enabling, signing in and granting are the
//! command line's work, so the native tool array never changes shape.
//!
//! A local server starts on first use, not at boot; a dead one is restarted by the next call, and
//! all are stopped on shutdown and before a self-update ([`supervisor`]).

pub(crate) mod catalogue;
pub(crate) mod client;
pub(crate) mod consent;
pub(crate) mod credentials;
pub(crate) mod oauth;
pub(crate) mod registry;
pub(crate) mod render;
pub(crate) mod store;
// Also used by boot and closing.
pub mod supervisor;
pub(crate) mod transport;

pub(crate) use store::{ServerKind, ServerState};

use std::sync::{Arc, LazyLock, OnceLock};

use arc_swap::ArcSwap;

use crate::util::UnwrapPoison as _;

/// The fixed callback port: providers register this exact URI, so another is refused.
pub(crate) const CALLBACK_PORT: u16 = 53117;
/// `127.0.0.1`, never `localhost` or `::1`: the redirect URI is compared literally.
pub(crate) const CALLBACK_HOST: &str = "127.0.0.1";
/// The one redirect URI, as the metadata and every registration send it.
pub(crate) static CALLBACK_URL: LazyLock<String> =
    LazyLock::new(|| format!("http://{CALLBACK_HOST}:{CALLBACK_PORT}/callback"));

/// The metadata document: its `client_id` is this exact address.
pub(crate) const CLIENT_METADATA_URL: &str = "https://mahbot.com/mcp-client.json";

/// The client name every registration and handshake reports.
pub(crate) const CLIENT_NAME: &str = "MahBot";

/// The metadata body, minus the `client_id` its published copy adds.
#[must_use]
pub(crate) fn client_metadata() -> serde_json::Value {
    serde_json::json!({
        "client_name": CLIENT_NAME,
        "client_uri": "https://mahbot.com",
        "redirect_uris": [CALLBACK_URL.as_str()],
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "token_endpoint_auth_method": "none",
        "scope": "mcp",
    })
}

/// The sign-in command, spelled once for every instruction.
#[must_use]
pub(crate) fn sign_in_command(server: &str) -> String {
    format!("`mahbot mcp login --server {server}`")
}

/// The sentence every surface opens with while a connection awaits sign-in; a scheduled check reads
/// it, so the wording is fixed.
#[must_use]
pub(crate) fn sign_in_required(server: &str) -> String {
    format!(
        "'{server}' must be signed in — run {}",
        sign_in_command(server)
    )
}

/// Replaces a refused static token, with a placeholder for the owner's value.
#[must_use]
pub(crate) fn replace_token_command(server: &str) -> String {
    format!("`mahbot mcp update --server {server} --token <value>`")
}

/// The refusal a switched-off connection gets.
#[must_use]
pub(crate) fn disabled_refusal(server: &str) -> String {
    format!("'{server}' is disabled — enable it first")
}

/// Reported when a local server asks for Node and cannot find it.
pub(crate) const NEEDS_NODE_HINT: &str = "needs Node";

/// Reported when a Python server finds no `uvx`.
pub(crate) const NEEDS_UVX_HINT: &str = "uvx is missing";

/// Which connections a dispatcher may reach: the Assistant all, a guest the granted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum McpScope {
    All,
    Granted(Vec<String>),
}

impl McpScope {
    /// Whether the scope reaches a connection.
    #[must_use]
    pub(crate) fn reaches(&self, name: &str) -> bool {
        match self {
            Self::All => true,
            Self::Granted(names) => names.iter().any(|granted| granted == name),
        }
    }
}

/// One row of the Settings list: name, state, tool count, last error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ServerSummary {
    pub name: String,
    pub state: ServerState,
    pub tool_count: usize,
    pub last_error: Option<String>,
}

/// The snapshot the window renders, rebuilt by [`watch_store`].
static STATUS: OnceLock<ArcSwap<Vec<ServerSummary>>> = OnceLock::new();

fn status_cell() -> &'static ArcSwap<Vec<ServerSummary>> {
    STATUS.get_or_init(|| ArcSwap::from_pointee(Vec::new()))
}

/// An `Arc` clone the window renders from.
#[must_use]
pub(crate) fn status_snapshot() -> Arc<Vec<ServerSummary>> {
    status_cell().load_full()
}

/// Rebuild the snapshot from the store and repaint.
async fn refresh_status_snapshot() {
    let summaries = match store::store().list().await {
        Ok(rows) => rows
            .into_iter()
            .map(|row| ServerSummary {
                tool_count: row.enabled_tool_count(),
                name: row.name,
                state: row.state,
                last_error: row.last_error,
            })
            .collect(),
        Err(error) => {
            tracing::warn!(error = %error, "failed to read the MCP server list");
            Vec::new()
        }
    };
    status_cell().store(Arc::new(summaries));
    // The runtime subscription turns this into a repaint, whoever wrote the record.
    crate::runtime_events::publish();
}

/// A string reduced to what a file name may hold.
#[must_use]
pub(crate) fn safe_name(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// The one sign-in flow running now; a second `login` is refused.
static SIGN_IN: std::sync::Mutex<Option<SignInFlow>> = std::sync::Mutex::new(None);

struct SignInFlow {
    server: String,
    /// Tells this flow from a later one for the same connection, so a cancelled flow's end cannot
    /// free its successor's slot.
    id: u64,
    cancel: tokio_util::sync::CancellationToken,
}

/// Take the single sign-in slot, or `None` when one is already running.
pub(crate) fn begin_sign_in(name: &str) -> Option<(u64, tokio_util::sync::CancellationToken)> {
    let mut slot = SIGN_IN.lock().unwrap_poison();
    if slot.is_some() {
        return None;
    }
    let id = next_sign_in_id();
    let cancel = tokio_util::sync::CancellationToken::new();
    *slot = Some(SignInFlow {
        server: name.to_string(),
        id,
        cancel: cancel.clone(),
    });
    Some((id, cancel))
}

fn next_sign_in_id() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Release the slot when the flow with this id ends; never another flow's.
pub(crate) fn end_sign_in(name: &str, id: u64) {
    let mut slot = SIGN_IN.lock().unwrap_poison();
    if slot
        .as_ref()
        .is_some_and(|flow| flow.server == name && flow.id == id)
    {
        *slot = None;
    }
}

/// Stop the flow for `name` and release the slot, so `logout`, `remove`, `disable` and `update`
/// cannot be raced by it.
pub(crate) fn cancel_sign_in(name: &str) -> bool {
    let mut slot = SIGN_IN.lock().unwrap_poison();
    match slot.take_if(|flow| flow.server == name) {
        Some(flow) => {
            flow.cancel.cancel();
            true
        }
        None => false,
    }
}

/// The connection whose sign-in is running, if any.
#[must_use]
pub(crate) fn sign_in_server() -> Option<String> {
    SIGN_IN
        .lock()
        .unwrap_poison()
        .as_ref()
        .map(|flow| flow.server.clone())
}

/// Keep the Settings list current: the store bumps a revision after every write.
pub(crate) async fn watch_store() {
    // Subscribe before publishing: a write during the first rebuild bumps the revision watched.
    let mut revision = store::subscribe();
    refresh_status_snapshot().await;
    let shutdown = crate::shutdown::shutdown_token();
    loop {
        tokio::select! {
            changed = revision.changed() => {
                if changed.is_err() {
                    return;
                }
            }
            () = shutdown.cancelled() => return,
        }
        refresh_status_snapshot().await;
    }
}

/// Turn a connection on or off; idempotent.
pub(crate) async fn set_enabled(name: &str, enabled: bool) -> anyhow::Result<()> {
    let row = store::store().require(name).await?;
    if enabled {
        if row.state != ServerState::Disabled {
            return Ok(());
        }
        client::forget_all(name).await;
        store::store().enable(name).await?;
    } else {
        if row.state == ServerState::Disabled {
            return Ok(());
        }
        client::forget_all(name).await;
        cancel_sign_in(name);
        store::store()
            .set_state(
                &store::WriteClaim::action(name),
                ServerState::Disabled,
                None,
            )
            .await?;
    }
    Ok(())
}

/// Remove a connection, its credentials, its error log and every grant of it.
pub(crate) async fn remove(name: &str) -> anyhow::Result<()> {
    let row = store::store().require(name).await?;
    // A running flow must not write tokens for a record that is going, nor a refresh the
    // credentials this removal drops.
    cancel_sign_in(name);
    credentials::bump_epoch(name);
    client::forget_all(name).await;
    client::remove_log(name);
    credentials::clear_all(&store::WriteClaim::action(name), &row.env_keys).await?;
    // Grants go before the row, or `mcp:<name>` grants would name a connection that no longer
    // exists.
    crate::tools::grants::revoke_everywhere(&crate::tools::grants::connection_entry(name)).await?;
    store::store().remove(name).await?;
    Ok(())
}
