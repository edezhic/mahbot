//! The MCP client: connections to Model Context Protocol servers, remote or local, as tools.
//!
//! One connection is a named server — a URL or a command run on this machine — with a state
//! ([`ServerState`]), a catalogue of what it last reported (tools, resources, prompt templates),
//! per-tool switches, and the era it negotiated. Credentials never live in the connection record:
//! they are per-connection keys in the configuration table (see [`credentials`]), so every listing
//! can print the record whole and never a secret.
//!
//! The model reaches every connection through one always-present tool ([`crate::tools::McpTool`])
//! with four actions — describe, call, read a resource, get a prompt — and a session-start
//! catalogue block ([`catalogue`]). Adding, removing, enabling, signing in and granting are the
//! command line's work (`mahbot mcp …`), never the model's, so the native tool array never changes
//! shape when a connection does; describing a tool and calling it are both surfaces', so a script
//! acts on an answer of its own. The official registry's search is [`registry`], and what a result
//! looks like — spilled files, media markers, or the whole answer and the path a non-text part went
//! to — is [`render`].
//!
//! A local server starts on first use, not at boot, and one that has died is started again by the
//! next call that needs it; its error output is a file under the storage root whose tail is quoted
//! in the state. Every local server is stopped on shutdown and before a self-update, and one
//! the product left behind is reaped on the next start ([`supervisor`]). Decoded media is written to
//! `generated/mcp` in the account's personal folder, where the ordinary media sweep already cleans
//! it; a spilled answer goes to the caller's own `generated/mcp`, where its `read` can reach it.

pub(crate) mod catalogue;
pub(crate) mod client;
pub(crate) mod consent;
pub(crate) mod credentials;
pub(crate) mod oauth;
pub(crate) mod registry;
pub(crate) mod render;
pub(crate) mod store;
// Local-server supervision, also reachable from the binary's boot and closing paths.
pub mod supervisor;
pub(crate) mod transport;

pub(crate) use store::{ServerKind, ServerState};

use std::sync::{Arc, OnceLock};

use arc_swap::ArcSwap;

use crate::util::UnwrapPoison as _;

/// The fixed loopback callback port. Providers register this exact redirect URI, so a second port
/// would not be honoured; a taken port fails the sign-in with that reason instead.
pub(crate) const CALLBACK_PORT: u16 = 53117;
/// The loopback host the sign-in listener binds. `127.0.0.1`, never `localhost` or `::1`: the
/// redirect URI is compared literally by providers.
pub(crate) const CALLBACK_HOST: &str = "127.0.0.1";
/// The one redirect URI, as the client metadata document and every registration sends it.
pub(crate) const CALLBACK_URL: &str = "http://127.0.0.1:53117/callback";

/// The public client metadata document: its `client_id` is this exact address, so it is also the
/// `client_id` the metadata-document registration step sends.
pub(crate) const CLIENT_METADATA_URL: &str = "https://mahbot.com/mcp-client.json";

/// The client name every registration and handshake reports.
pub(crate) const CLIENT_NAME: &str = "MahBot";

/// The client metadata document's content: the body the protocol's metadata-document registration
/// step sends, and the fields `mcp-client.json` publishes (which adds the `client_id`).
#[must_use]
pub(crate) fn client_metadata() -> serde_json::Value {
    serde_json::json!({
        "client_name": CLIENT_NAME,
        "client_uri": "https://mahbot.com",
        "redirect_uris": [CALLBACK_URL],
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "token_endpoint_auth_method": "none",
        "scope": "mcp",
    })
}

/// The command that starts a sign-in, spelled once for every instruction that names it.
#[must_use]
pub(crate) fn sign_in_command(server: &str) -> String {
    format!("`mahbot mcp login --server {server}`")
}

/// The sentence every surface opens with when a connection waits for a sign-in — the contract a
/// script matches on, and the state `mahbot mcp status` reports. One wording, because a scheduled
/// check reads the answer and not the exit code.
#[must_use]
pub(crate) fn sign_in_required(server: &str) -> String {
    format!(
        "'{server}' must be signed in — run {}",
        sign_in_command(server)
    )
}

/// The command that replaces a refused static token, with a placeholder for the value only its
/// owner has — spelled once for every instruction.
#[must_use]
pub(crate) fn replace_token_command(server: &str) -> String {
    format!("`mahbot mcp update --server {server} --token <value>`")
}

/// The refusal a switched-off connection gets, spelled once for every surface that names it.
#[must_use]
pub(crate) fn disabled_refusal(server: &str) -> String {
    format!("'{server}' is disabled — enable it first")
}

/// The failure a local server's error text is reported as when it asks for Node and cannot find
/// it. Detected from the package's own declaration or the process's own error text.
pub(crate) const NEEDS_NODE_HINT: &str = "needs Node";

/// The failure a Python server reports when `uvx` is not installed.
pub(crate) const NEEDS_UVX_HINT: &str = "uvx is missing";

/// Which connections a dispatcher may reach: the owner's Assistant reaches every one; a guest or a
/// custom role reaches exactly the connections granted to it.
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

/// One row of the Settings status list and the catalogue: the connection's name, state, tool count
/// and last error, and nothing else. No credential is ever part of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ServerSummary {
    pub name: String,
    pub state: ServerState,
    pub tool_count: usize,
    pub last_error: Option<String>,
}

/// The live status snapshot the window reads at render time. Rebuilt at boot and after every store
/// write by [`watch_store`], which publishes [`crate::runtime_events::RuntimeEvent::Mcp`] so the
/// open Settings page repaints; the GUI never opens a store.
static STATUS: OnceLock<ArcSwap<Vec<ServerSummary>>> = OnceLock::new();

fn status_cell() -> &'static ArcSwap<Vec<ServerSummary>> {
    STATUS.get_or_init(|| ArcSwap::from_pointee(Vec::new()))
}

/// The current status list, cheapest possible: an `Arc` clone the window renders from.
#[must_use]
pub(crate) fn status_snapshot() -> Arc<Vec<ServerSummary>> {
    status_cell().load_full()
}

/// Rebuild the status snapshot from the store and repaint the window. Called once at boot by the
/// supervisor and thereafter by [`watch_store`], so nothing else has to ask.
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
    // The window renders this snapshot at paint time; the dashboard's runtime subscription turns
    // this one event into a repaint, whoever wrote the record.
    crate::runtime_events::publish(crate::runtime_events::RuntimeEvent::Mcp);
}

/// A string reduced to what a file name may hold — a connection name (whose own grammar is
/// stricter), a mime type or a label a generated file is named from.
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

/// The one sign-in flow running right now: its connection and the token that stops it. One at a
/// time — a second `login` says so, and `status` reports "in progress" only for that connection.
static SIGN_IN: std::sync::Mutex<Option<SignInFlow>> = std::sync::Mutex::new(None);

struct SignInFlow {
    server: String,
    /// Distinguishes this flow from a later one for the same connection, so a cancelled flow's end
    /// cannot release a slot its successor holds.
    id: u64,
    cancel: tokio_util::sync::CancellationToken,
}

/// Take the single sign-in slot for `name`, returning the flow's id and the token that stops it,
/// or `None` when one is already running.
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

/// Release the slot when the flow with this id ends. A slot another flow holds is never released.
pub(crate) fn end_sign_in(name: &str, id: u64) {
    let mut slot = SIGN_IN.lock().unwrap_poison();
    if slot
        .as_ref()
        .is_some_and(|flow| flow.server == name && flow.id == id)
    {
        *slot = None;
    }
}

/// Stop the flow for `name` and release the slot, reporting whether one was running: `logout`,
/// `remove`, `disable` and `update` use it so a flow cannot write tokens for a connection that was
/// signed out, taken away, switched off or reconfigured.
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

/// Keep the Settings list current. The store bumps a revision after every write — a start, a call, a
/// sign-in, a CLI command, a removal — and this is the one place that rebuilds the snapshot and
/// repaints the window, so no caller has to remember and the store never reaches up here to ask.
pub(crate) async fn watch_store() {
    // Subscribe first, then publish: a write that lands during the first rebuild bumps the revision
    // this receiver watches, so the rebuild that follows cannot miss it.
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

/// Turn one connection on or off, as the Settings list and `mahbot mcp enable|disable` do. Both
/// are idempotent: turning on a connection that is already on leaves it and its live connection
/// alone.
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

/// Remove one connection, its credentials, its error log and every grant of it, as the Settings
/// list and `mahbot mcp remove` do.
pub(crate) async fn remove(name: &str) -> anyhow::Result<()> {
    let row = store::store().require(name).await?;
    // A flow still running must not write tokens for a record that is about to go, and a start or
    // refresh in flight must not write the credentials this removal drops.
    cancel_sign_in(name);
    credentials::bump_epoch(name);
    client::forget_all(name).await;
    client::remove_log(name);
    credentials::clear_all(&store::WriteClaim::action(name), &row.env_keys).await?;
    // Grants go before the row: a failure here leaves a connection that can still be removed
    // again, where the reverse order would leave `mcp:<name>` grants naming a connection that no
    // longer exists — inherited by a later `add` of the same name.
    crate::tools::grants::revoke_everywhere(&crate::tools::grants::connection_entry(name)).await?;
    store::store().remove(name).await?;
    Ok(())
}
