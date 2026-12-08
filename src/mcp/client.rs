//! The connection itself: one live client per server, started on first use and restarted with
//! backoff when it dies, with every call bounded by its own timeout.
//!
//! Era negotiation is explicit: the current revision ([`ProtocolVersion::V_2026_07_28`]) is probed
//! first, and the older `initialize` handshake ([`ProtocolVersion::V_2025_11_25`]) is the fallback —
//! never a default. A server reachable only over the retired 2024-11-05 transport is refused before
//! a handshake is attempted, with a reason that names it.
//!
//! This module owns the connection and the four dispatcher actions; what a result looks like —
//! spilled files, media markers, resource contents — is [`super::render`].

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::OnceLock;
use std::time::Duration;

use anyhow::{Context as _, Result};
use rmcp::RoleClient;
use rmcp::model::{
    CallToolRequestParams, ClientCapabilities, ClientConfig, GetPromptRequestParams,
    Implementation, JsonObject, ProtocolVersion, ReadResourceRequestParams,
};
use rmcp::service::{ClientLifecycleMode, ClientServiceExt as _, Peer, RunningService};

use super::render;
use super::store::{self, ServerKind, ServerRow};
use super::{credentials, transport};

/// How long a start may take before the connection reports a timeout: the handshake, including
/// TLS, and one catalogue list.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

/// The bound on one catalogue list. A server that answers the handshake and then hangs must not
/// hold the start: the list it never answers is left as the last one recorded.
const CATALOGUE_TIMEOUT: Duration = Duration::from_secs(10);

/// The bound on one call. Every call has its own, so a hung server never holds the turn.
const CALL_TIMEOUT: Duration = Duration::from_secs(120);

/// The bound on closing one connection. A server that keeps its stream open must not hold the
/// closing path — shutdown and a self-update both await it.
const CLOSE_TIMEOUT: Duration = Duration::from_secs(5);

/// One live connection. The service loop and the local process are kept alive here; a call only
/// clones the [`Peer`].
pub(crate) struct Connection {
    peer: Peer<RoleClient>,
    /// Kept for its lifetime: dropping it closes the service loop.
    service: tokio::sync::Mutex<Option<RunningService<RoleClient, ClientConfig>>>,
    /// A local server's child, kept so a stop can reach its process group.
    child: tokio::sync::Mutex<Option<LocalProcess>>,
    /// Set by [`Connection::stop`], so the exit monitor knows a child's death was intentional.
    stopped: std::sync::atomic::AtomicBool,
}

struct LocalProcess {
    name: String,
    child: tokio::process::Child,
    pid: u32,
    log_path: PathBuf,
}

/// The cache of live connections, keyed by name.
static CONNECTIONS: OnceLock<tokio::sync::Mutex<HashMap<String, Arc<Connection>>>> =
    OnceLock::new();

fn connections() -> &'static tokio::sync::Mutex<HashMap<String, Arc<Connection>>> {
    CONNECTIONS.get_or_init(|| tokio::sync::Mutex::new(HashMap::new()))
}

/// Consecutive restart attempts per server, for the backoff.
static RESTART_ATTEMPTS: OnceLock<tokio::sync::Mutex<HashMap<String, u32>>> = OnceLock::new();

fn restart_attempts() -> &'static tokio::sync::Mutex<HashMap<String, u32>> {
    RESTART_ATTEMPTS.get_or_init(|| tokio::sync::Mutex::new(HashMap::new()))
}

/// The client identity every handshake reports.
fn client_config() -> ClientConfig {
    ClientConfig::new(
        ClientCapabilities::default(),
        Implementation::new(super::CLIENT_NAME, env!("CARGO_PKG_VERSION")),
    )
}

/// The explicit era negotiation: the current revision first, the older handshake as the fallback.
fn lifecycle() -> ClientLifecycleMode {
    ClientLifecycleMode::Auto {
        preferred_versions: vec![ProtocolVersion::V_2026_07_28],
        legacy_version: Some(ProtocolVersion::V_2025_11_25),
    }
}

/// Drop a cached connection, stopping a local child first. A later call reconnects, and pays the
/// backoff the last failures earned. The record stops saying `connected` — nothing holds a
/// connection any more — while keeping the catalogue the last start reported.
pub(crate) async fn forget(name: &str) {
    // The map guard is released before the stop: a server holding its stream open must not hold
    // every other connection's lookup behind it.
    let removed = connections().lock().await.remove(name);
    if let Some(connection) = removed {
        connection.stop().await;
    }
    mark_dropped(name).await;
}

/// The live connection for `name`, when one is cached and its service loop is still running. One
/// whose loop ended on its own — a remote transport closed, a local child gone — is dropped here, so
/// the record's `connected` never outlives the connection that justified it and no call is handed a
/// dead peer.
async fn live(name: &str) -> Option<Arc<Connection>> {
    let cached = connections().lock().await.get(name).cloned()?;
    if !cached.is_closed().await {
        return Some(cached);
    }
    let mut map = connections().lock().await;
    if map
        .get(name)
        .is_some_and(|entry| Arc::ptr_eq(entry, &cached))
    {
        map.remove(name);
    }
    drop(map);
    cached.stop().await;
    mark_dropped(name).await;
    None
}

/// Leave a record that says `connected` as `not started` when nothing holds a connection any more.
/// The record and the live connection never disagree, and the store's own change signal repaints
/// the Settings list, so no caller has to remember a second step.
async fn mark_dropped(name: &str) {
    if let Err(error) = store::store().mark_not_started_if_connected(name).await {
        tracing::warn!(server = %name, error = %error, "failed to record that the MCP connection stopped");
    }
}

/// Drop a cached connection and the failure counter behind it. A record that is removed, disabled
/// or reconfigured must not hand its old backoff to the connection that replaces it. The connect
/// lock entry stays: a start in flight holds a clone, and a new entry would let a second start open
/// the same server twice.
pub(crate) async fn forget_all(name: &str) {
    forget(name).await;
    restart_attempts().lock().await.remove(name);
}

/// Stop every live connection. Called on the closing path, where the checkpoint that follows
/// expects no writer and the next boot's [`store::reset_after_restart`] repairs the records.
pub(crate) async fn stop_all() {
    let all: Vec<Arc<Connection>> = connections().lock().await.drain().map(|(_, v)| v).collect();
    for connection in all {
        connection.stop().await;
    }
}

/// Stop every live connection and record that nothing holds them. For the one exit that may not
/// happen: a self-update whose exec fails leaves the process running, where the next boot's reset
/// never runs and the records would keep saying `connected`.
pub(crate) async fn stop_all_and_demote() {
    let all: Vec<(String, Arc<Connection>)> = connections().lock().await.drain().collect();
    for (name, connection) in all {
        connection.stop().await;
        mark_dropped(&name).await;
    }
}

impl Connection {
    /// Whether this connection's service loop has ended: the transport closed, the child died, or
    /// the connection was stopped. A peer that cannot run a call must not be handed out.
    async fn is_closed(&self) -> bool {
        self.service
            .lock()
            .await
            .as_ref()
            .is_none_or(rmcp::service::RunningService::is_closed)
    }

    async fn stop(&self) {
        self.stopped
            .store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(mut child) = self.child.lock().await.take() {
            child.stop();
        }
        // Bounded: a server holding a stream open must not hold the closing path with it.
        if let Some(mut service) = self.service.lock().await.take() {
            let _ = service.close_with_timeout(CLOSE_TIMEOUT).await;
        }
    }
}

impl LocalProcess {
    fn stop(&mut self) {
        #[cfg(unix)]
        {
            // The whole group: the server may have started helpers of its own.
            if let Ok(pid) = i32::try_from(self.pid) {
                unsafe {
                    libc::kill(-pid, libc::SIGTERM);
                }
            }
        }
        #[cfg(not(unix))]
        {
            // Windows has no process group here; the direct child is killed below.
            let _ = self.pid;
        }
        let _ = self.child.start_kill();
        super::supervisor::clear_record(&self.name);
    }
}

/// Per-connection connect locks: a slow or dead server must not hold every other connection's
/// start behind it.
static CONNECT_LOCKS: OnceLock<tokio::sync::Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>> =
    OnceLock::new();

fn connect_locks() -> &'static tokio::sync::Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>> {
    CONNECT_LOCKS.get_or_init(|| tokio::sync::Mutex::new(HashMap::new()))
}

/// The lock that serialises starts of one connection. It is never dropped from the map: a start in
/// flight holds a clone, and a new entry would let a second start open the same server twice.
async fn connect_lock(name: &str) -> Arc<tokio::sync::Mutex<()>> {
    let mut locks = connect_locks().lock().await;
    Arc::clone(
        locks
            .entry(name.to_string())
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(()))),
    )
}

/// How often the exit monitor looks at a local server's child. One process per connection, so a
/// cheap poll is enough to keep the state honest.
const EXIT_POLL: Duration = Duration::from_secs(2);

/// Watch a local server's child and, when it dies on its own, drop the connection and report the
/// failure with the tail of its error output. A stop this product asked for is not a death, and a
/// credential the owner changed while the child was dying owns the state.
fn spawn_exit_monitor(
    name: &str,
    connection: std::sync::Weak<Connection>,
    owner: store::WriteClaim,
) {
    let name = name.to_string();
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(EXIT_POLL).await;
            let Some(connection) = connection.upgrade() else {
                return;
            };
            if connection
                .stopped
                .load(std::sync::atomic::Ordering::Relaxed)
            {
                return;
            }
            let exited = {
                let mut child = connection.child.lock().await;
                match child.as_mut() {
                    Some(process) => matches!(process.child.try_wait(), Ok(Some(_))),
                    None => return,
                }
            };
            if !exited {
                continue;
            }
            let current = connections()
                .lock()
                .await
                .get(&name)
                .is_some_and(|cached| Arc::ptr_eq(cached, &connection));
            drop(connection);
            // An owner action that changed the credential or the record while the child was dying
            // owns the state; this death is about a connection that is no longer the one in force.
            if !current || !store::claim_holds(&owner).await {
                return;
            }
            forget(&name).await;
            let suffix = match log_path(&name) {
                Ok(path) => tail_suffix(&path).await,
                Err(_) => String::new(),
            };
            let reason = format!("the local server exited{suffix}");
            let _ = store::store()
                .set_state(&owner, super::ServerState::Failed, Some(&reason))
                .await;
            return;
        }
    });
}

/// Start (or return) the live connection for `name`.
pub(crate) async fn connect(name: &str) -> Result<Arc<Connection>> {
    if let Some(existing) = live(name).await {
        return Ok(existing);
    }
    let lock = connect_lock(name).await;
    let _guard = lock.lock().await;
    if let Some(existing) = live(name).await {
        return Ok(existing);
    }
    let row = store::store().require(name).await?;
    anyhow::ensure!(
        row.state != super::ServerState::Disabled,
        "'{name}' is disabled — enable it first"
    );
    // The record and the credential this whole start belongs to: one claim, captured before the
    // start reads anything, so a credential change that lands mid-start is seen by every write the
    // start makes — and a start that used a credential the owner has since replaced abandons.
    let claim = store::WriteClaim::background(&row);
    let connection = Arc::new(open(&row, &claim).await?);
    connections()
        .lock()
        .await
        .insert(name.to_string(), Arc::clone(&connection));
    // A stop that ran while this start was opening found nothing to take: a connection begun after
    // shutdown began must not outlive it, so this start takes its own back.
    if crate::shutdown::shutdown_token().is_cancelled() {
        take_back(name, &connection).await;
        mark_dropped(name).await;
        anyhow::bail!("the product is shutting down");
    }
    // A disable, a removal or a reconfiguration that landed while this start finished owns the
    // connection: a disabled server must not keep a live child behind a record that says it is off.
    // Only this start's own entry is taken back — an owner action may already have replaced it.
    if !store::claim_holds(&claim).await {
        take_back(name, &connection).await;
        mark_dropped(name).await;
        anyhow::bail!("'{name}' changed while it was starting — try again");
    }
    if row.kind == ServerKind::Local {
        spawn_exit_monitor(name, Arc::downgrade(&connection), claim);
    }
    Ok(connection)
}

/// Take this start's own entry out of the cache and stop it, unless an owner action already
/// replaced the entry.
async fn take_back(name: &str, connection: &Arc<Connection>) {
    let mut cached = connections().lock().await;
    if cached
        .get(name)
        .is_some_and(|cached| Arc::ptr_eq(cached, connection))
    {
        cached.remove(name);
        drop(cached);
        connection.stop().await;
    }
}

/// Open the connection, honouring the backoff the previous failures earned.
async fn open(row: &ServerRow, claim: &store::WriteClaim) -> Result<Connection> {
    let attempt = {
        let mut attempts = restart_attempts().lock().await;
        let attempt = *attempts.get(&row.name).unwrap_or(&0);
        *attempts.entry(row.name.clone()).or_insert(0) += 1;
        attempt
    };
    if attempt > 0 {
        let backoff = Duration::from_millis(100 * 2u64.pow(attempt.min(5)));
        tokio::time::sleep(backoff).await;
    }
    match open_once(row, claim).await {
        Ok(connection) => {
            restart_attempts().lock().await.remove(&row.name);
            Ok(connection)
        }
        Err(StartFailure {
            error,
            sign_in_required,
            stale,
        }) => {
            // The record was reconfigured under this start: its state belongs to the new target,
            // which has not been started yet.
            if stale {
                return Err(error);
            }
            // An owner action — a sign-out, a replacement token, a reconfiguration, a disable —
            // landed while this start was failing. Its state stands; this start's diagnosis does
            // not get to replace it. A sign-in flow for this connection owns the state until it
            // ends, and reports its own outcome.
            if !store::claim_holds(claim).await
                || super::sign_in_server().as_deref() == Some(row.name.as_str())
            {
                return Err(error);
            }
            // A server that answers an authorization challenge while no static token is configured
            // is waiting for a sign-in, not broken. A static token that is refused is a failure
            // whose reason says what to do with it, never the transport's own text.
            let static_token = credentials::load(&row.name)
                .await
                .is_ok_and(|credentials| credentials.token.is_some());
            let awaiting = sign_in_required && !static_token;
            let state = if awaiting || row.state == super::ServerState::AwaitingSignIn {
                super::ServerState::AwaitingSignIn
            } else {
                super::ServerState::Failed
            };
            let reason = if awaiting {
                format!(
                    "the server requires a sign-in — run `mahbot mcp login --server {}`",
                    row.name
                )
            } else if sign_in_required {
                format!(
                    "the server refused the static token — replace it with `mahbot mcp update \
                     --server {} --token`",
                    row.name
                )
            } else {
                error.to_string()
            };
            let _ = store::store().set_state(claim, state, Some(&reason)).await;
            // The caller's error is the same friendly sentence the state carries, not the raw
            // transport text: a 401 on the first connect is an instruction, not a diagnosis.
            Err(anyhow::anyhow!(reason))
        }
    }
}

/// Why a start failed: the error, whether the server answered an authorization challenge — the
/// connection needs a sign-in rather than a fix — and whether the record changed under the start.
struct StartFailure {
    error: anyhow::Error,
    sign_in_required: bool,
    stale: bool,
}

impl From<anyhow::Error> for StartFailure {
    fn from(error: anyhow::Error) -> Self {
        Self {
            error,
            sign_in_required: false,
            stale: false,
        }
    }
}

/// Whether a server answered a request with JSON-RPC's `method not found`: it does not offer that
/// kind of thing at all, which is a catalogue of none rather than a failure.
fn is_method_not_found(error: &rmcp::service::ServiceError) -> bool {
    matches!(
        error,
        rmcp::service::ServiceError::McpError(data)
            if data.code == rmcp::model::ErrorCode::METHOD_NOT_FOUND
    )
}

async fn open_once(
    row: &ServerRow,
    claim: &store::WriteClaim,
) -> std::result::Result<Connection, StartFailure> {
    let (service, child) = match row.kind {
        ServerKind::Remote => (open_remote(row, claim).await?, None),
        ServerKind::Local => open_local(row).await?,
    };
    let era = service.peer().peer_info().map_or_else(
        || "unknown".to_string(),
        |info| info.protocol_version.as_str().to_string(),
    );
    let peer = service.peer().clone();
    let catalogue = read_catalogue(&peer, row).await;
    // A record reconfigured, switched off or signed out while this start was opening keeps neither
    // the connection nor the catalogue: the new target has its own, a disabled one must stay off,
    // and the credential this start used no longer applies.
    if !store::claim_holds(claim).await {
        return Err(abandon_start(row, child).await);
    }
    // One statement: a start whose tool list could not be read records that failure as its state
    // rather than passing through "connected" with a catalogue nobody could read. The write carries
    // the start's claim, so an owner action that landed since leaves the owner's state standing.
    let written = store::store()
        .set_catalogue(
            claim,
            &era,
            &catalogue.tools,
            &catalogue.resources,
            &catalogue.prompts,
            catalogue.tools_error.as_deref(),
        )
        .await;
    match written {
        Ok(true) => {}
        // The claim went stale between the check above and the statement: the owner's record is not
        // ours to describe any more.
        Ok(false) => return Err(abandon_start(row, child).await),
        Err(error) => {
            // The child this start launched is ours to end: dropping it would kill the direct
            // process and leave whatever it started behind.
            if let Some(mut process) = child {
                process.stop();
            }
            return Err(error.into());
        }
    }
    // The check and the statement are two steps: an owner action can land between them, and the
    // state it wrote must not be left claiming a connection this start will not hand back.
    if !store::claim_holds(claim).await {
        return Err(abandon_start(row, child).await);
    }
    Ok(Connection {
        peer,
        service: tokio::sync::Mutex::new(Some(service)),
        child: tokio::sync::Mutex::new(child),
        stopped: std::sync::atomic::AtomicBool::new(false),
    })
}

/// End a start that lost the race to an owner action: its child is stopped and the record drops to
/// `not started` when it still says `connected`, so nothing claims a connection that is not there.
async fn abandon_start(row: &ServerRow, child: Option<LocalProcess>) -> StartFailure {
    if let Some(mut process) = child {
        process.stop();
        super::supervisor::clear_record(&row.name);
    }
    mark_dropped(&row.name).await;
    StartFailure {
        error: anyhow::anyhow!("'{}' changed while it was starting — try again", row.name),
        sign_in_required: false,
        stale: true,
    }
}

/// What a start reported, before it is written to the record.
struct Catalogue {
    tools: Vec<store::ToolInfo>,
    resources: Vec<store::ResourceInfo>,
    prompts: Vec<store::PromptInfo>,
    /// Why the tools list could not be read, when it could not: the start records that as its
    /// state rather than passing through `connected` with a catalogue nobody could read.
    tools_error: Option<String>,
}

/// Read the catalogue a connected server reports. Each list is bounded, and one that fails or times
/// out keeps what the record already held — a server that answers the handshake and then hangs must
/// not lose the catalogue it reported before.
async fn read_catalogue(peer: &Peer<RoleClient>, row: &ServerRow) -> Catalogue {
    let (tools, tools_error) =
        match tokio::time::timeout(CATALOGUE_TIMEOUT, peer.list_all_tools()).await {
            Ok(Ok(tools)) => (
                tools
                    .into_iter()
                    .map(|tool| store::ToolInfo {
                        name: tool.name.to_string(),
                        description: tool.description.as_ref().map(ToString::to_string),
                        input_schema: serde_json::Value::Object((*tool.input_schema).clone()),
                    })
                    .collect::<Vec<_>>(),
                None,
            ),
            // A server that answers the tools list with `method not found` offers no tools — a
            // resources-only server is not a broken one.
            Ok(Err(error)) if is_method_not_found(&error) => (Vec::new(), None),
            Ok(Err(error)) => (
                row.tools.clone(),
                Some(format!("listing the tools failed: {error}")),
            ),
            Err(_) => (
                row.tools.clone(),
                Some("listing the tools timed out".to_string()),
            ),
        };
    let resources = match tokio::time::timeout(CATALOGUE_TIMEOUT, peer.list_all_resources()).await {
        Ok(Ok(resources)) => resources
            .into_iter()
            .map(|resource| store::ResourceInfo {
                uri: resource.uri,
                name: resource.name,
                description: resource.description,
                mime_type: resource.mime_type,
            })
            .collect::<Vec<_>>(),
        _ => row.resources.clone(),
    };
    let prompts = match tokio::time::timeout(CATALOGUE_TIMEOUT, peer.list_all_prompts()).await {
        Ok(Ok(prompts)) => prompts
            .into_iter()
            .map(|prompt| store::PromptInfo {
                name: prompt.name,
                description: prompt.description,
                arguments: prompt
                    .arguments
                    .unwrap_or_default()
                    .into_iter()
                    .map(|argument| store::PromptArgumentInfo {
                        name: argument.name,
                        description: argument.description,
                        required: argument.required.unwrap_or(false),
                    })
                    .collect(),
            })
            .collect::<Vec<_>>(),
        _ => row.prompts.clone(),
    };
    Catalogue {
        tools,
        resources,
        prompts,
        tools_error,
    }
}

async fn open_remote(
    row: &ServerRow,
    claim: &store::WriteClaim,
) -> std::result::Result<RunningService<RoleClient, ClientConfig>, StartFailure> {
    transport::validate_server_url(&row.target)?;
    let credentials = credentials::load(&row.name).await?;
    let auth_header = super::oauth::access_token(claim, &credentials).await?;
    let mut config =
        rmcp::transport::streamable_http_client::StreamableHttpClientTransportConfig::with_uri(
            row.target.clone(),
        );
    config.auth_header = auth_header;
    let client = crate::util::http::build_streaming_http_client();
    let transport = rmcp::transport::StreamableHttpClientTransport::with_client(client, config);
    let service = tokio::time::timeout(
        CONNECT_TIMEOUT,
        client_config().serve_with_lifecycle(transport, lifecycle()),
    )
    .await
    .map_err(|_| StartFailure {
        error: anyhow::anyhow!("the server at {} did not answer in time", row.target),
        sign_in_required: false,
        stale: false,
    })?;
    match service {
        Ok(service) => Ok(service),
        Err(error) => {
            // A handshake the server refused is checked for the retired transport before the raw
            // error is reported, so the reason names what the server actually speaks. The probe is
            // one GET, and it runs only on a failure that is not an authorization challenge — a
            // server that wants a credential has not told us which transport it speaks.
            let retired = !error.is_authorization_required()
                && transport::is_retired_transport(&row.target).await;
            if retired {
                return Err(StartFailure {
                    error: anyhow::anyhow!(
                        "the server at {} speaks only the retired 2024-11-05 HTTP+SSE transport, \
                         which this client does not speak — it must offer the current Streamable \
                         HTTP transport",
                        row.target
                    ),
                    sign_in_required: false,
                    stale: false,
                });
            }
            Err(StartFailure {
                sign_in_required: error.is_authorization_required(),
                error: anyhow::anyhow!(
                    "could not connect to {}: {}",
                    row.target,
                    plain_failure(&error)
                ),
                stale: false,
            })
        }
    }
}

/// A transport failure as one plain sentence. rmcp's own text names its transport type and the
/// request phase around the cause, which says nothing to an owner; the innermost cause does.
fn plain_failure(error: &dyn std::fmt::Display) -> String {
    let text = error.to_string();
    let cause = text.rsplit("error: ").next().unwrap_or(&text);
    let cause = cause.split(", when ").next().unwrap_or(cause);
    crate::util::truncate(cause.trim(), 200)
}

async fn open_local(
    row: &ServerRow,
) -> Result<(
    RunningService<RoleClient, ClientConfig>,
    Option<LocalProcess>,
)> {
    let invocation = transport::local_invocation(&row.target, &row.args)?;
    // The package's own declaration is the first evidence; the process's error text below is the
    // second, and nothing is guessed.
    if let Some(hint) = transport::missing_prerequisite(&invocation, &row.target).await {
        anyhow::bail!("{hint}");
    }
    let environment = credentials::environment(&row.name, &row.env_keys).await?;
    let log_path = log_path(&row.name)?;
    let mut child = transport::spawn_local(&invocation, &environment, None)?;
    // A child with no id has already exited; its process group cannot be signalled, and pid 0 would
    // name the daemon's own group.
    let Some(pid) = child.id() else {
        anyhow::bail!("{} exited as soon as it started", invocation.describe());
    };
    let stdin = child.stdin.take().context("the local server's stdin")?;
    let stdout = child.stdout.take().context("the local server's stdout")?;
    if let Some(stderr) = child.stderr.take() {
        spawn_stderr_reader(row.name.clone(), stderr, log_path.clone());
    }
    let process = LocalProcess {
        name: row.name.clone(),
        child,
        pid,
        log_path,
    };
    super::supervisor::write_record(&row.name, pid);
    let result = tokio::time::timeout(
        CONNECT_TIMEOUT,
        client_config().serve_with_lifecycle((stdout, stdin), lifecycle()),
    )
    .await;
    let service = match result {
        Ok(Ok(service)) => service,
        Ok(Err(error)) => {
            let hint = tail(&process.log_path).await;
            let reason = if transport::stderr_needs_node(&hint) {
                super::NEEDS_NODE_HINT.to_string()
            } else if transport::stderr_needs_uvx(&hint) {
                super::NEEDS_UVX_HINT.to_string()
            } else if hint.trim().is_empty() {
                format!("could not start {}: {error}", invocation.describe())
            } else {
                format!("could not start {}: {error}: {hint}", invocation.describe())
            };
            let mut process = process;
            process.stop();
            anyhow::bail!(reason);
        }
        Err(_) => {
            let mut process = process;
            process.stop();
            anyhow::bail!(
                "{} did not answer in time{}",
                invocation.describe(),
                tail_suffix(&process.log_path).await
            );
        }
    };
    Ok((service, Some(process)))
}

/// The most a local server's error file may hold before its oldest half is dropped, so a
/// crash-looping server cannot grow it without limit.
const LOG_LIMIT: u64 = 64 * 1024;
const LOG_KEEP: usize = 32 * 1024;

/// Read a local server's stderr into its error file, keeping the file bounded.
fn spawn_stderr_reader(name: String, stderr: tokio::process::ChildStderr, path: PathBuf) {
    tokio::spawn(async move {
        use tokio::io::{AsyncBufReadExt as _, AsyncWriteExt as _};
        let mut lines = tokio::io::BufReader::new(stderr).lines();
        let mut written = tokio::fs::metadata(&path)
            .await
            .map_or(0, |metadata| metadata.len());
        let mut file = match tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .await
        {
            Ok(file) => file,
            Err(error) => {
                tracing::warn!(server = %name, error = %error, "failed to open the MCP error log");
                return;
            }
        };
        while let Ok(Some(line)) = lines.next_line().await {
            let mut bytes = line.into_bytes();
            bytes.push(b'\n');
            if written + u64::try_from(bytes.len()).unwrap_or(u64::MAX) > LOG_LIMIT {
                // Keep the newest half: the state quotes the latest lines, and the older ones are
                // what a crash loop repeats.
                if let Ok(all) = tokio::fs::read(&path).await {
                    let start = all.len().saturating_sub(LOG_KEEP);
                    let _ = tokio::fs::write(&path, &all[start..]).await;
                    written = u64::try_from(all.len() - start).unwrap_or(u64::MAX);
                }
            }
            if file.write_all(&bytes).await.is_ok() {
                written += u64::try_from(bytes.len()).unwrap_or(u64::MAX);
            }
        }
    });
}

/// The directory a local server's error file lives in.
fn log_dir() -> Option<PathBuf> {
    Some(crate::config::storage_root()?.join("mcp").join("logs"))
}

/// The error log a local server's stderr goes to, created on first use.
fn log_path(name: &str) -> Result<PathBuf> {
    let dir = log_dir().ok_or_else(|| anyhow::anyhow!("the storage root is not resolved"))?;
    std::fs::create_dir_all(&dir).with_context(|| format!("failed to create {}", dir.display()))?;
    Ok(dir.join(format!("{}.log", super::safe_name(name))))
}

/// The tail of a local server's error file, for the state's reason. Only the newest bytes are
/// read: the file may be the whole history of a crash loop.
async fn tail(path: &std::path::Path) -> String {
    use tokio::io::{AsyncReadExt as _, AsyncSeekExt as _};
    let Ok(mut file) = tokio::fs::File::open(path).await else {
        return String::new();
    };
    let len = file.metadata().await.map_or(0, |metadata| metadata.len());
    let start = len.saturating_sub(8 * 1024);
    if file.seek(std::io::SeekFrom::Start(start)).await.is_err() {
        return String::new();
    }
    let mut buffer = Vec::new();
    if file.read_to_end(&mut buffer).await.is_err() {
        return String::new();
    }
    let text = String::from_utf8_lossy(&buffer);
    let lines: Vec<&str> = text.lines().rev().take(5).collect();
    lines.into_iter().rev().collect::<Vec<_>>().join("\n")
}

async fn tail_suffix(path: &std::path::Path) -> String {
    let tail = tail(path).await;
    if tail.trim().is_empty() {
        String::new()
    } else {
        format!(": {tail}")
    }
}

/// Delete a local server's error file. Called when the connection is removed, so a connection
/// re-added under the same name does not inherit the old server's history. A connection that never
/// started has no file and no directory is created for it.
pub(crate) fn remove_log(name: &str) {
    if let Some(dir) = log_dir() {
        let _ = std::fs::remove_file(dir.join(format!("{}.log", super::safe_name(name))));
    }
}

/// The tool detail the model asks for, from the last successful start's catalogue.
pub(crate) async fn describe_tool(server: &str, tool: &str) -> Result<String> {
    let row = ensure_usable(server).await?;
    anyhow::ensure!(
        !row.disabled_tools.iter().any(|disabled| disabled == tool),
        "tool '{tool}' of '{server}' is switched off"
    );
    let tool = row
        .tools
        .iter()
        .find(|entry| entry.name == tool)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "'{server}' reports no tool named '{tool}'{}",
                if row.state == super::ServerState::NotStarted {
                    " — describe the server without a tool name to start it and list its tools"
                } else {
                    ""
                }
            )
        })?;
    let schema =
        serde_json::to_string_pretty(&tool.input_schema).unwrap_or_else(|_| "{}".to_string());
    Ok(render::defuse(&format!(
        "{}\n\nArguments (JSON Schema):\n{schema}",
        tool.description.as_deref().unwrap_or("(no description)")
    )))
}

/// The whole catalogue of one connection, starting it on first use. This is the model's way in
/// when the session-start block had nothing to show: a connection added or granted mid-session has
/// no catalogue until something asks for it, and asking is a call that needs the server.
pub(crate) async fn describe_server(server: &str) -> Result<String> {
    let row = ensure_usable(server).await?;
    if row.state == super::ServerState::Failed {
        // A failed start is tried again from scratch, so the catalogue is re-read.
        forget(&row.name).await;
    }
    connect(&row.name).await?;
    Ok(render::defuse(&super::catalogue::full(
        &store::store().require(server).await?,
    )))
}

/// Call one tool. Every call has its own timeout, so a hung server never holds the turn. An
/// oversized result is spilled under the caller's own `generated/mcp`.
pub(crate) async fn call_tool(
    server: &str,
    tool: &str,
    arguments: Option<JsonObject>,
    output_dir: &std::path::Path,
) -> Result<String> {
    let row = ensure_usable(server).await?;
    anyhow::ensure!(
        !row.disabled_tools.iter().any(|disabled| disabled == tool),
        "tool '{tool}' of '{server}' is switched off"
    );
    let mut params = CallToolRequestParams::new(tool.to_string());
    params.arguments = arguments;
    // The record and the credential this call belongs to: a call outlives an owner action, and its
    // failure must not be written over what that action said.
    let owner = store::WriteClaim::background(&row);
    let connection = connect(&row.name).await?;
    let result = match tokio::time::timeout(CALL_TIMEOUT, connection.peer.call_tool(params)).await {
        Ok(Ok(result)) => result,
        Ok(Err(error)) => {
            return Err(call_failure(server, &format!("calling '{tool}'"), &owner, error).await);
        }
        Err(_) => return Err(timed_out(server, &format!("calling '{tool}'")).await),
    };
    render::call_result(output_dir, server, tool, result).await
}

/// Read one resource. Every call has its own timeout.
pub(crate) async fn read_resource(
    server: &str,
    uri: &str,
    output_dir: &std::path::Path,
) -> Result<String> {
    let row = ensure_usable(server).await?;
    let owner = store::WriteClaim::background(&row);
    let connection = connect(&row.name).await?;
    let params = ReadResourceRequestParams::new(uri.to_string());
    let result =
        match tokio::time::timeout(CALL_TIMEOUT, connection.peer.read_resource(params)).await {
            Ok(Ok(result)) => result,
            Ok(Err(error)) => {
                return Err(call_failure(server, &format!("reading '{uri}'"), &owner, error).await);
            }
            Err(_) => return Err(timed_out(server, &format!("reading '{uri}'")).await),
        };
    let mut parts = Vec::new();
    let mut budget = render::MediaBudget::new();
    for contents in result.contents {
        parts.push(render::resource_contents(output_dir, server, contents, &mut budget).await?);
    }
    Ok(render::spill(output_dir, server, "resource", &parts.join("\n")).await)
}

/// Get one prompt template's content. Every call has its own timeout.
pub(crate) async fn get_prompt(
    server: &str,
    prompt: &str,
    arguments: Option<JsonObject>,
    output_dir: &std::path::Path,
) -> Result<String> {
    let row = ensure_usable(server).await?;
    let owner = store::WriteClaim::background(&row);
    let connection = connect(&row.name).await?;
    let mut params = GetPromptRequestParams::new(prompt.to_string());
    params.arguments = arguments;
    let result = match tokio::time::timeout(CALL_TIMEOUT, connection.peer.get_prompt(params)).await
    {
        Ok(Ok(result)) => result,
        Ok(Err(error)) => {
            return Err(
                call_failure(server, &format!("getting prompt '{prompt}'"), &owner, error).await,
            );
        }
        Err(_) => return Err(timed_out(server, &format!("getting prompt '{prompt}'")).await),
    };
    let mut parts = Vec::new();
    let mut budget = render::MediaBudget::new();
    if let Some(description) = result.description {
        // The server's own words: a marker in them must not name a local file as an attachment.
        parts.push(render::defuse(&description));
    }
    for message in result.messages {
        let role = format!("{:?}", message.role).to_ascii_lowercase();
        let content =
            render::content_block(output_dir, server, message.content, &mut budget).await?;
        parts.push(format!("[{role}]\n{content}"));
    }
    Ok(render::spill(output_dir, server, "prompt", &parts.join("\n\n")).await)
}

/// A call that timed out leaves a peer that accepted the request and stopped answering: the
/// connection is dropped, so the next call reconnects instead of waiting the same timeout again.
async fn timed_out(server: &str, what: &str) -> anyhow::Error {
    forget(server).await;
    anyhow::anyhow!(
        "{what} on '{server}' timed out — the connection was dropped; the next call reconnects"
    )
}

/// Turn a failed call into the answer its caller gets. A transport that closed or refused the
/// request drops the cached connection, so the next call starts fresh instead of failing forever;
/// a request the server may have received is never re-sent — the protocol has no idempotency key —
/// so the answer says the outcome is unknown. A call the owner changed the connection under —
/// a sign-out, a replacement token, a reconfiguration, a disable — writes no state: that action
/// owns it.
async fn call_failure(
    server: &str,
    what: &str,
    owner: &store::WriteClaim,
    error: rmcp::service::ServiceError,
) -> anyhow::Error {
    if !store::claim_holds(owner).await {
        return anyhow::anyhow!(
            "{what} on '{server}' failed: the connection changed while the call ran — try again"
        );
    }
    if error.is_authorization_required() {
        forget(server).await;
        // A static token the server refuses is a failure to report, not a sign-in to start.
        if credentials::load(server)
            .await
            .is_ok_and(|credentials| credentials.token.is_some())
        {
            let reason = format!(
                "the server refused the static token — replace it with `mahbot mcp update --server \
                 {server} --token`"
            );
            let _ = store::store()
                .set_state(owner, super::ServerState::Failed, Some(&reason))
                .await;
            return anyhow::anyhow!("{what} on '{server}' failed: {reason}");
        }
        let reason =
            format!("the server requires a sign-in — run `mahbot mcp login --server {server}`");
        let _ = store::store()
            .set_state(owner, super::ServerState::AwaitingSignIn, Some(&reason))
            .await;
        return anyhow::anyhow!(
            "{what} on '{server}' needs a sign-in — run `mahbot mcp login --server {server}`"
        );
    }
    if matches!(
        error,
        rmcp::service::ServiceError::TransportClosed
            | rmcp::service::ServiceError::TransportSend(_)
    ) {
        forget(server).await;
        return anyhow::anyhow!(
            "the connection to '{server}' closed while {what} — the server may not have run it; \
             check the result before trying again"
        );
    }
    anyhow::anyhow!("{what} on '{server}' failed: {error}")
}

async fn ensure_usable(server: &str) -> Result<ServerRow> {
    let row = store::store().require(server).await?;
    anyhow::ensure!(
        row.state != super::ServerState::Disabled,
        "'{server}' is disabled — enable it first"
    );
    anyhow::ensure!(
        row.state != super::ServerState::AwaitingSignIn,
        "'{server}' is awaiting sign-in — run `mahbot mcp login --server {server}`"
    );
    Ok(row)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::test::STORE_LOCK;

    /// A start belongs to the record and the credential it began with: once either moves, its
    /// outcome — a catalogue, a cached connection, a diagnosis — must not be written back.
    #[tokio::test]
    async fn a_start_is_stale_once_the_record_or_the_credential_moves() {
        crate::util::test::init_test_stores().await;
        let _guard = STORE_LOCK.lock().await;
        let name = "mcp-client-stale";
        let store = store::store();
        let _ = store.remove(name).await;
        store
            .upsert(
                name,
                ServerKind::Remote,
                "https://example.test/mcp",
                &[],
                &[],
            )
            .await
            .expect("insert");
        let row = store.require(name).await.expect("read");
        let owner = store::WriteClaim::background(&row);
        assert!(store::claim_holds(&owner).await, "nothing moved yet");

        credentials::bump_epoch(name);
        assert!(
            !store::claim_holds(&owner).await,
            "an owner action moves the credential generation"
        );

        let owner = store::WriteClaim::background(&row);
        store
            .upsert(name, ServerKind::Remote, "https://other.test/mcp", &[], &[])
            .await
            .expect("reconfigure");
        assert!(
            !store::claim_holds(&owner).await,
            "a new target is not the one this start opened"
        );
        let _ = store.remove(name).await;
    }

    /// The era negotiation is explicit: the current revision is preferred and the older handshake
    /// is the declared fallback — never a default the transport picks.
    #[test]
    fn era_negotiation_names_both_revisions() {
        let ClientLifecycleMode::Auto {
            preferred_versions,
            legacy_version,
        } = lifecycle()
        else {
            panic!("the client must negotiate explicitly, never leave it to a default");
        };
        assert_eq!(preferred_versions, vec![ProtocolVersion::V_2026_07_28]);
        assert_eq!(legacy_version, Some(ProtocolVersion::V_2025_11_25));
    }

    /// A tool the owner switched off is refused by the dispatcher itself, before any connection
    /// is opened.
    #[tokio::test]
    async fn a_switched_off_tool_is_refused_before_any_connection() {
        crate::util::test::init_test_stores().await;
        let _guard = STORE_LOCK.lock().await;
        let name = "mcp-client-switched-off";
        let store = store::store();
        let _ = store.remove(name).await;
        store
            .upsert(name, ServerKind::Local, "uvx", &["pkg".to_string()], &[])
            .await
            .expect("insert");
        store
            .set_catalogue(
                &store::WriteClaim::action(name),
                "2026-07-28",
                &[store::ToolInfo {
                    name: "t".to_string(),
                    description: None,
                    input_schema: serde_json::json!({"type": "object"}),
                }],
                &[],
                &[],
                None,
            )
            .await
            .expect("catalogue");
        store
            .set_tool_enabled(name, "t", false)
            .await
            .expect("switch off");
        let dir = tempfile::TempDir::new().expect("a temp dir");
        let error = call_tool(name, "t", None, dir.path())
            .await
            .expect_err("a switched-off tool");
        assert!(error.to_string().contains("switched off"), "{error}");
        // `describe` refuses it too: a switched-off tool has no schema the model may read.
        let error = describe_tool(name, "t").await.expect_err("switched off");
        assert!(error.to_string().contains("switched off"), "{error}");
        let _ = store.remove(name).await;
    }

    /// A disabled or awaiting connection is refused with the sentence that says what to do — by
    /// every dispatcher action, `describe` included.
    #[tokio::test]
    async fn a_connection_that_cannot_be_used_says_why() {
        crate::util::test::init_test_stores().await;
        let _guard = STORE_LOCK.lock().await;
        let name = "mcp-client-unusable";
        let store = store::store();
        let _ = store.remove(name).await;
        store
            .upsert(
                name,
                ServerKind::Remote,
                "https://example.test/mcp",
                &[],
                &[],
            )
            .await
            .expect("insert");
        let dir = tempfile::TempDir::new().expect("a temp dir");

        // Awaiting first: a disabled connection is sticky, so it is the last state this test sets.
        for state in [
            super::super::ServerState::AwaitingSignIn,
            super::super::ServerState::Disabled,
        ] {
            store
                .set_state(&store::WriteClaim::action(name), state, None)
                .await
                .expect("set the state");
            let wanted = state.label();
            let error = call_tool(name, "t", None, dir.path())
                .await
                .expect_err("an unusable connection");
            assert!(error.to_string().contains(wanted), "{error}");
            let error = describe_tool(name, "t")
                .await
                .expect_err("an unusable connection");
            assert!(error.to_string().contains(wanted), "{error}");
        }
        let _ = store.remove(name).await;
    }
}
