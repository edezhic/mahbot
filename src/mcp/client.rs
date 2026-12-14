//! The connection itself: one live client per server, started on first use, every call bounded by
//! its own timeout; a dead connection is dropped and the next call starts it again.
//!
//! Every failure reads as the product's own sentence — what failed, the status the transport
//! kept, the server's own words — one line and bounded.
//!
//! Era negotiation is explicit: the current revision ([`ProtocolVersion::V_2026_07_28`]) first, the
//! older `initialize` handshake ([`ProtocolVersion::V_2025_11_25`]) only as the fallback — never a
//! default; the retired 2024-11-05 transport is refused.
//!
//! This module owns the connection and the four dispatcher actions; what a result looks like —
//! spilled files, media markers, resource contents — is [`super::render`].

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::OnceLock;
use std::time::Duration;

use anyhow::{Context as _, Result};
use rmcp::RoleClient;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, DEFAULT_MRTR_MAX_ROUNDS,
    GetPromptRequestParams, InputResponses, JsonObject, ProtocolVersion, ReadResourceRequestParams,
};
use rmcp::service::{ClientLifecycleMode, ClientServiceExt as _, Peer, RunningService};

use super::consent::{self, Consent};
use super::render;
use super::store::{self, ServerKind, ServerRow, ServerState};
use super::{credentials, transport};

/// How long a start may take: the handshake, including TLS, and one catalogue list.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

/// The bound on one catalogue list: a server that answers the handshake and then hangs must not
/// hold the start.
const CATALOGUE_TIMEOUT: Duration = Duration::from_secs(10);

/// The bound on one call. Every call has its own, so a hung server never holds the turn.
const CALL_TIMEOUT: Duration = Duration::from_secs(120);

/// The bound on closing one connection: shutdown and a self-update both await it.
const CLOSE_TIMEOUT: Duration = Duration::from_secs(5);

/// One live connection: the service loop and the local process are kept alive here.
pub(crate) struct Connection {
    peer: Peer<RoleClient>,
    /// The credential this connection's transport was built with, so a 401 can tell its own stale
    /// token.
    carried: Carried,
    /// Kept for its lifetime: dropping it closes the service loop.
    service: tokio::sync::Mutex<Option<RunningService<RoleClient, Consent>>>,
    /// A local server's child, kept so a stop can reach its process group.
    child: tokio::sync::Mutex<Option<LocalProcess>>,
    /// Whether this connection's end was asked for rather than found; every caller removes it from
    /// the cache before it stops it.
    stopped: std::sync::atomic::AtomicBool,
}

struct LocalProcess {
    name: String,
    child: tokio::process::Child,
    pid: u32,
    log_path: PathBuf,
}

/// The credential a connection's transport carries: the access token and its expiry, so a renewal
/// is decided here.
#[derive(Default)]
struct Carried {
    access_token: Option<String>,
    expires_at: Option<i64>,
}

impl Carried {
    fn expired(&self) -> bool {
        super::oauth::expired_at(self.access_token.as_deref(), self.expires_at)
    }
}

/// The cache of live connections, keyed by name.
static CONNECTIONS: OnceLock<tokio::sync::Mutex<HashMap<String, Arc<Connection>>>> =
    OnceLock::new();

fn connections() -> &'static tokio::sync::Mutex<HashMap<String, Arc<Connection>>> {
    CONNECTIONS.get_or_init(|| tokio::sync::Mutex::new(HashMap::new()))
}

/// Consecutive failed starts per server: a caller that keeps asking is paced.
static START_ATTEMPTS: OnceLock<tokio::sync::Mutex<HashMap<String, u32>>> = OnceLock::new();

fn start_attempts() -> &'static tokio::sync::Mutex<HashMap<String, u32>> {
    START_ATTEMPTS.get_or_init(|| tokio::sync::Mutex::new(HashMap::new()))
}

/// The explicit era negotiation: the current revision first, the older handshake as the fallback.
fn lifecycle() -> ClientLifecycleMode {
    ClientLifecycleMode::Auto {
        preferred_versions: vec![ProtocolVersion::V_2026_07_28],
        legacy_version: Some(ProtocolVersion::V_2025_11_25),
    }
}

/// Drop a cached connection, stopping a local child first; the record stops saying `connected` but
/// keeps its catalogue.
pub(crate) async fn forget(name: &str) {
    // The map guard is released before the stop: a server holding its stream open must not hold
    // every other lookup.
    let removed = connections().lock().await.remove(name);
    if let Some(connection) = removed {
        connection.stop().await;
    }
    mark_dropped(name).await;
}

/// The live connection for `name` when one is cached and still serving; a closed one, or one whose
/// child exited, is dropped here.
async fn live(name: &str) -> Option<Arc<Connection>> {
    let cached = connections().lock().await.get(name).cloned()?;
    if !cached.was_stopped() && !cached.child_exited().await {
        return Some(cached);
    }
    let mut map = connections().lock().await;
    let ours = map
        .get(name)
        .is_some_and(|entry| Arc::ptr_eq(entry, &cached));
    if ours {
        map.remove(name);
    }
    drop(map);
    cached.stop().await;
    // A connection an owner action already took is not this one's record to demote.
    if ours {
        mark_dropped(name).await;
    }
    None
}

/// Leave a `connected` record as `not started` when nothing holds a connection any more.
async fn mark_dropped(name: &str) {
    if let Err(error) = store::store().mark_not_started_if_connected(name).await {
        tracing::warn!(server = %name, error = %error, "failed to record that the MCP connection stopped");
    }
}

/// Drop a cached connection and its start-attempt counter, so a reconfigured record does not hand
/// on its pacing.
pub(crate) async fn forget_all(name: &str) {
    forget(name).await;
    start_attempts().lock().await.remove(name);
}

/// Stop every live connection, recording that nothing holds them when `demote` says so. The closing
/// path passes `false`; a self-update passes `true`, because its exec may fail and leave the
/// process running, where the next boot's [`store::reset_after_restart`] never runs and the records
/// would keep saying `connected`.
pub(crate) async fn stop_all(demote: bool) {
    let all: Vec<(String, Arc<Connection>)> = connections().lock().await.drain().collect();
    for (name, connection) in all {
        connection.stop().await;
        if demote {
            mark_dropped(&name).await;
        }
    }
}

impl Connection {
    /// Whether this connection's local child has already exited, which the exit monitor may not
    /// have noticed.
    async fn child_exited(&self) -> bool {
        let mut child = self.child.lock().await;
        child.as_mut().is_some_and(LocalProcess::exited)
    }

    fn was_stopped(&self) -> bool {
        self.stopped.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Stop the connection — child, then service loop, both bounded. Every caller removes it from
    /// the cache first.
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
    /// Whether the process has exited; `try_wait` keeps reporting the same status, so reaping here
    /// is safe.
    fn exited(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(Some(_)))
    }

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

/// Per-connection connect locks: a slow or dead server must not hold every other start behind it.
static CONNECT_LOCKS: OnceLock<tokio::sync::Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>> =
    OnceLock::new();

fn connect_locks() -> &'static tokio::sync::Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>> {
    CONNECT_LOCKS.get_or_init(|| tokio::sync::Mutex::new(HashMap::new()))
}

/// The lock that serialises starts of one connection; never dropped, or a second start could open
/// the same server twice.
async fn connect_lock(name: &str) -> Arc<tokio::sync::Mutex<()>> {
    let mut locks = connect_locks().lock().await;
    Arc::clone(
        locks
            .entry(name.to_string())
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(()))),
    )
}

/// How often the exit monitor looks at a local server's child; one process per connection, so a
/// cheap poll is enough.
const EXIT_POLL: Duration = Duration::from_secs(2);

/// Watch a local server's child and, when it dies on its own, drop the connection and report its
/// error output.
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
            let exited = {
                let mut child = connection.child.lock().await;
                match child.as_mut() {
                    Some(process) => process.exited(),
                    None => return,
                }
            };
            if !exited {
                continue;
            }
            // An owner action that changed the credential or the record while the child was dying
            // owns the state.
            if !store::claim_holds(&owner).await {
                return;
            }
            let _ = take_back_and_report(&name, ServerKind::Local, &connection, &owner).await;
            return;
        }
    });
}

/// Start this connection on first use and return the row the start wrote — not at boot, not on
/// `add`.
pub(crate) async fn start(row: &ServerRow) -> Result<ServerRow> {
    if let Some(refusal) = blocked(row).await {
        anyhow::bail!(refusal);
    }
    if row.state == ServerState::Failed {
        forget(&row.name).await;
    }
    let connection = connect(&row.name).await?;
    let row = store::store().require(&row.name).await?;
    if let Some(refusal) = start_refusal(&row) {
        // Nothing lives behind a record that says the connection is unusable: a connection cached
        // before the catalogue read failed must not outlive it.
        discard(&row.name, row.kind, &connection).await;
        anyhow::bail!(refusal);
    }
    Ok(row)
}

/// The refusal a record is after a start, read from the state the start left rather than from what
/// a later call could retry. Each is a refusal, so a server that declined is never a healthy
/// connection with no tools.
fn start_refusal(row: &ServerRow) -> Option<String> {
    match row.state {
        ServerState::Disabled => Some(super::disabled_refusal(&row.name)),
        ServerState::AwaitingSignIn => Some(super::sign_in_required(&row.name)),
        ServerState::Failed => Some(match row.last_error.as_deref() {
            Some(reason) => reason.to_string(),
            None => format!("'{}' failed to start", row.name),
        }),
        _ => None,
    }
}

/// Start (or return) the live connection for `name`; the start lock is taken first, even for the
/// cached lookup.
pub(crate) async fn connect(name: &str) -> Result<Arc<Connection>> {
    let lock = connect_lock(name).await;
    let _guard = lock.lock().await;
    if let Some(existing) = live(name).await {
        if !existing.carried.expired() {
            return Ok(existing);
        }
        // The transport carries the token it was built with, so a connection whose credential has
        // run out is replaced — released, not stopped: a call in flight is still valid.
        release(name, &existing).await;
    }
    let row = store::store().require(name).await?;
    anyhow::ensure!(
        row.state != ServerState::Disabled,
        "{}",
        super::disabled_refusal(name)
    );
    // The record and credential this start belongs to, captured before it reads anything.
    let claim = store::WriteClaim::background(&row);
    let connection = Arc::new(open(&row, &claim).await?);
    connections()
        .lock()
        .await
        .insert(name.to_string(), Arc::clone(&connection));
    // A connection begun after shutdown must not outlive it.
    if crate::shutdown::shutdown_token().is_cancelled() {
        if take_back(name, &connection).await {
            mark_dropped(name).await;
        }
        anyhow::bail!("the product is shutting down");
    }
    // A disable, a removal or a reconfiguration that landed while this start finished owns the
    // connection.
    if !store::claim_holds(&claim).await {
        if take_back(name, &connection).await {
            mark_dropped(name).await;
        }
        anyhow::bail!("'{name}' changed while it was starting — try again");
    }
    if row.kind == ServerKind::Local {
        spawn_exit_monitor(name, Arc::downgrade(&connection), claim);
    }
    Ok(connection)
}

/// Take `connection` out of the cache and stop it, unless an owner action or a later call replaced
/// the entry.
async fn take_back(name: &str, connection: &Arc<Connection>) -> bool {
    let mut cached = connections().lock().await;
    if !cached
        .get(name)
        .is_some_and(|cached| Arc::ptr_eq(cached, connection))
    {
        return false;
    }
    cached.remove(name);
    drop(cached);
    connection.stop().await;
    true
}

/// Drop a connection from the cache without stopping it: a call in flight keeps its own handle.
/// Only a connection the store has moved past is released this way — a local server's child is
/// stopped by [`take_back`] alone.
async fn release(name: &str, connection: &Arc<Connection>) {
    let token = connection.carried.access_token.as_deref();
    let mut cached = connections().lock().await;
    let stale = cached.get(name).is_some_and(|entry| {
        Arc::ptr_eq(entry, connection)
            || token.is_some_and(|token| entry.carried.access_token.as_deref() == Some(token))
    });
    if stale {
        cached.remove(name);
    }
}

/// Drop the connection a failed call was using, and any cached one still carrying the same refused
/// token.
async fn discard(name: &str, kind: ServerKind, connection: &Arc<Connection>) {
    if kind == ServerKind::Local {
        if take_back(name, connection).await {
            mark_dropped(name).await;
        }
    } else {
        release(name, connection).await;
    }
}

/// Take a connection out of the cache and, when that ends a local server's life, record `failed`
/// with its error tail.
async fn take_back_and_report(
    name: &str,
    kind: ServerKind,
    connection: &Arc<Connection>,
    owner: &store::WriteClaim,
) -> Option<String> {
    // Read before the take: taking the connection back stops it and takes its child.
    let exited = connection.child_exited().await;
    let lock = connect_lock(name).await;
    let _guard = lock.lock().await;
    if !take_back(name, connection).await {
        return None;
    }
    mark_dropped(name).await;
    if !reports_death(kind, exited) {
        return None;
    }
    let reason = death_reason(name).await;
    let _ = store::store()
        .set_state(owner, ServerState::Failed, Some(&reason))
        .await;
    Some(reason)
}

/// Open the connection, pacing it after the failed starts before it: a throttle, never a schedule.
async fn open(row: &ServerRow, claim: &store::WriteClaim) -> Result<Connection> {
    let attempt = {
        let mut attempts = start_attempts().lock().await;
        let attempt = *attempts.get(&row.name).unwrap_or(&0);
        *attempts.entry(row.name.clone()).or_insert(0) += 1;
        attempt
    };
    if attempt > 0 {
        let pacing = Duration::from_millis(100 * 2u64.pow(attempt.min(5)));
        tokio::time::sleep(pacing).await;
    }
    match open_once(row, claim).await {
        Ok(connection) => {
            start_attempts().lock().await.remove(&row.name);
            Ok(connection)
        }
        Err(StartFailure {
            error,
            sign_in_required,
            stale,
            ..
        }) => {
            // The record was reconfigured under this start: its state belongs to the new target.
            if stale {
                return Err(error);
            }
            // An owner action landed while this start was failing; its state stands.
            if !store::claim_holds(claim).await {
                return Err(error);
            }
            // A server that answers an authorization challenge with no static token configured is
            // waiting for a sign-in, not broken.
            let (state, reason) = if sign_in_required {
                refusal(&row.name).await
            } else {
                (ServerState::Failed, reason_line(&error.to_string()))
            };
            let _ = store::store().set_state(claim, state, Some(&reason)).await;
            // The caller's error is the same friendly sentence the state carries.
            Err(anyhow::anyhow!(reason))
        }
    }
}

/// Why a start failed: the error, whether the server answered an authorization challenge, the token
/// the store held, and whether the record changed.
struct StartFailure {
    error: anyhow::Error,
    sign_in_required: bool,
    /// The store's token when this attempt began; a renewal exchanges only while the store still
    /// holds it.
    used: Option<String>,
    stale: bool,
}

impl From<anyhow::Error> for StartFailure {
    fn from(error: anyhow::Error) -> Self {
        Self {
            error,
            sign_in_required: false,
            used: None,
            stale: false,
        }
    }
}

/// A start that could not obtain a credential: the sign-in state when nothing is left to renew it
/// with, a retryable failure when transient.
async fn credential_failure(server: &str, error: anyhow::Error) -> StartFailure {
    StartFailure {
        error,
        sign_in_required: stranded(server).await,
        used: None,
        stale: false,
    }
}

/// Whether a server answered `method not found`: it offers none of that, a catalogue of none rather
/// than a failure.
fn is_method_not_found(error: &rmcp::service::ServiceError) -> bool {
    matches!(
        error,
        rmcp::service::ServiceError::McpError(data)
            if data.code == rmcp::model::ErrorCode::METHOD_NOT_FOUND
    )
}

/// Open the connection and read its catalogue, spending the start's one renewal-on-refusal on
/// whichever step met it.
async fn open_once(
    row: &ServerRow,
    claim: &store::WriteClaim,
) -> std::result::Result<Connection, StartFailure> {
    let mut renewed = false;
    loop {
        let opened = match row.kind {
            ServerKind::Remote => open_remote(row, claim)
                .await
                .map(|(service, carried)| (service, None, carried)),
            ServerKind::Local => open_local(row)
                .await
                .map(|(service, child)| (service, child, Carried::default()))
                .map_err(StartFailure::from),
        };
        let (service, child, carried) = match opened {
            Ok(opened) => opened,
            // One renewal per start, whichever step refused; nothing left to renew with is the
            // sign-in the record reports.
            Err(failure) if !renewed && failure.sign_in_required => {
                if !spend_renewal(failure.used.as_deref(), claim).await? {
                    return Err(failure);
                }
                renewed = true;
                continue;
            }
            Err(failure) => return Err(failure),
        };
        let era = service.peer().peer_info().map_or_else(
            || "unknown".to_string(),
            |info| info.protocol_version.as_str().to_string(),
        );
        let peer = service.peer().clone();
        let catalogue = read_catalogue(&peer, row, era).await;
        // A record reconfigured, switched off or signed out while this start was opening keeps
        // neither the connection nor the catalogue.
        if !store::claim_holds(claim).await {
            return Err(abandon_start(row, child).await);
        }
        if !renewed
            && catalogue.state == ServerState::AwaitingSignIn
            && spend_renewal(carried.access_token.as_deref(), claim).await?
        {
            renewed = true;
            // The transport carries the token it was built with, so this one is spent.
            drop(service);
            if let Some(mut process) = child {
                process.stop();
            }
            continue;
        }
        // One statement: the catalogue, its era and the state it leaves, so a start whose tool list
        // could not be read never passes through "connected".
        let written = store::store().set_catalogue(claim, &catalogue).await;
        match written {
            Ok(true) => {}
            // The claim went stale: the owner's record is not ours to describe any more.
            Ok(false) => return Err(abandon_start(row, child).await),
            Err(error) => {
                // The child this start launched is ours to end: dropping it would leave whatever it
                // started behind.
                if let Some(mut process) = child {
                    process.stop();
                }
                return Err(error.into());
            }
        }
        // The check and the statement are two steps: an owner action can land between them.
        if !store::claim_holds(claim).await {
            return Err(abandon_start(row, child).await);
        }
        return Ok(Connection {
            peer,
            carried,
            service: tokio::sync::Mutex::new(Some(service)),
            child: tokio::sync::Mutex::new(child),
            stopped: std::sync::atomic::AtomicBool::new(false),
        });
    }
}

/// End a start that lost the race to an owner action: its child is stopped and the record drops to
/// `not started`.
async fn abandon_start(row: &ServerRow, child: Option<LocalProcess>) -> StartFailure {
    if let Some(mut process) = child {
        process.stop();
        super::supervisor::clear_record(&row.name);
    }
    mark_dropped(&row.name).await;
    StartFailure {
        error: anyhow::anyhow!("'{}' changed while it was starting — try again", row.name),
        sign_in_required: false,
        used: None,
        stale: true,
    }
}

/// Read the catalogue a connected server reports; each list is bounded, and one that fails keeps
/// what the record held.
async fn read_catalogue(peer: &Peer<RoleClient>, row: &ServerRow, era: String) -> store::Catalogue {
    let (tools, outcome) =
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
            // resources-only server is not broken.
            Ok(Err(error)) if is_method_not_found(&error) => (Vec::new(), None),
            Ok(Err(error)) => {
                // A refused tools list is the refusal every path reports: the instruction that
                // fixes it, and the state it belongs to.
                let outcome = if refused_authorization(error.is_authorization_required(), &error) {
                    refusal(&row.name).await
                } else {
                    // The reason is read by the owner: what failed, the status kept and the
                    // server's own words — one line, bounded, naming the connection.
                    (
                        ServerState::Failed,
                        request_failure(&format!("listing the tools of '{}'", row.name), &error),
                    )
                };
                (row.tools.clone(), Some(outcome))
            }
            Err(_) => (
                row.tools.clone(),
                Some((
                    ServerState::Failed,
                    format!("listing the tools of '{}' timed out", row.name),
                )),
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
    let (state, error) = match outcome {
        Some((state, error)) => (state, Some(error)),
        None => (ServerState::Connected, None),
    };
    store::Catalogue {
        era,
        tools,
        resources,
        prompts,
        state,
        error,
    }
}

async fn open_remote(
    row: &ServerRow,
    claim: &store::WriteClaim,
) -> std::result::Result<(RunningService<RoleClient, Consent>, Carried), StartFailure> {
    transport::validate_server_url(&row.target)?;
    let credentials = credentials::load(&row.name).await?;
    let auth_header = match super::oauth::access_token(claim, &credentials).await {
        Ok(token) => token,
        Err(error) => return Err(credential_failure(&row.name, error).await),
    };
    let mut config =
        rmcp::transport::streamable_http_client::StreamableHttpClientTransportConfig::with_uri(
            row.target.clone(),
        );
    config.auth_header = auth_header;
    let client = crate::util::http::build_streaming_http_client();
    let transport =
        rmcp::transport::streamable_http_client::StreamableHttpClientTransport::with_client(
            client, config,
        );
    let service = tokio::time::timeout(
        CONNECT_TIMEOUT,
        Consent::new(&row.name).serve_with_lifecycle(transport, lifecycle()),
    )
    .await
    .map_err(|_| StartFailure {
        error: anyhow::anyhow!("the server at {} did not answer in time", row.target),
        sign_in_required: false,
        used: None,
        stale: false,
    })?;
    match service {
        Ok(service) => {
            // The credential this transport carries, read back because the token above may have
            // refreshed it.
            let stored = credentials::load(&row.name).await?;
            Ok((
                service,
                Carried {
                    access_token: stored.access_token,
                    expires_at: stored.expires_at,
                },
            ))
        }
        Err(error) => {
            let sign_in_required = refused_authorization(error.is_authorization_required(), &error);
            // A handshake the server refused is checked for the retired transport first, so the
            // reason names what the server speaks: one GET, and only when the failure is not an
            // authorization refusal.
            let retired = !sign_in_required && transport::is_retired_transport(&row.target).await;
            if retired {
                return Err(StartFailure {
                    error: anyhow::anyhow!(
                        "the server at {} speaks only the retired 2024-11-05 HTTP+SSE transport, \
                         which this client does not speak — it must offer the current Streamable \
                         HTTP transport",
                        row.target
                    ),
                    sign_in_required: false,
                    used: None,
                    stale: false,
                });
            }
            Err(StartFailure {
                sign_in_required,
                // What the store held when this attempt read it, so a renewal never spends a token
                // already replaced.
                used: credentials.access_token,
                error: anyhow::anyhow!(request_failure(
                    &format!("connecting to {}", row.target),
                    &error
                )),
                stale: false,
            })
        }
    }
}

/// Whether a failed request is the server refusing it for want of authorization: rmcp types only
/// the refusal carrying a `WWW-Authenticate` challenge, and one without it survives only as the
/// status in the transport's text. A `403` is not one, and neither is a JSON-RPC error — a tool
/// reporting `401 Unauthorized` for its own upstream must not drop the connection.
fn refused_authorization(typed: bool, error: &(dyn std::error::Error + 'static)) -> bool {
    typed || (json_rpc_error(error).is_none() && http_status(error) == Some(401))
}

/// The cause rmcp holds in a field rather than a `source` chain: its `ClientInitializeError`
/// wrappers have no `source()` at all.
fn initialize_cause<'a>(
    error: &'a (dyn std::error::Error + 'static),
) -> Option<&'a (dyn std::error::Error + 'static)> {
    use rmcp::service::ClientInitializeError;
    match error.downcast_ref::<ClientInitializeError>()? {
        ClientInitializeError::TransportError { error, .. } => Some(error.error.as_ref()),
        ClientInitializeError::LegacyFallbackFailed { fallback, .. } => Some(fallback.as_ref()),
        _ => None,
    }
}

/// The cause at the bottom of a transport failure. rmcp's `StreamableHttpError::Client` keeps the
/// HTTP error in a field with no `source`.
fn cause_text(error: &(dyn std::error::Error + 'static)) -> String {
    initialize_cause(error).map_or_else(|| deepest_text(error), cause_text)
}

fn deepest_text(mut cause: &(dyn std::error::Error + 'static)) -> String {
    while let Some(source) = cause.source() {
        cause = source;
    }
    cause.to_string()
}

/// The most a failure reason may hold: the answer, the stored reason, the settings row and the
/// model's catalogue all carry it.
pub(crate) const REASON_CHARS: usize = 400;

/// A failure as it is stored and shown: one line, bounded, markers defused. Idempotent, so a
/// server's own text cannot forge a line or a marker.
fn reason_line(text: &str) -> String {
    render::one_line_bounded(text, REASON_CHARS)
}

/// The status an HTTP failure still carries, where the transport kept one; `None` means it
/// discarded the status.
fn http_status(error: &(dyn std::error::Error + 'static)) -> Option<u16> {
    if let Some(cause) = initialize_cause(error) {
        return http_status(cause);
    }
    let mut link = Some(error);
    while let Some(current) = link {
        if let Some(code) = typed_status(current) {
            return Some(code);
        }
        link = current.source();
    }
    None
}

/// The status one link of a failure chain carries: rmcp's typed variant, the HTTP client's error,
/// and `UnexpectedServerResponse`'s payload.
fn typed_status(error: &(dyn std::error::Error + 'static)) -> Option<u16> {
    use rmcp::transport::streamable_http_client::StreamableHttpError;
    let http = error.downcast_ref::<StreamableHttpError<reqwest::Error>>()?;
    match http {
        StreamableHttpError::HttpStatus(status) => Some(status.status),
        StreamableHttpError::Client(client) => client.status().map(|status| status.as_u16()),
        StreamableHttpError::UnexpectedServerResponse(text) => status_in_text(text),
        _ => None,
    }
}

/// The status rmcp writes at the head of its text, `HTTP 404 Not Found: <body>` — anchored, so a
/// body naming a status is not mistaken for the answer.
fn status_in_text(text: &str) -> Option<u16> {
    let rest = text.strip_prefix("HTTP ")?;
    let code = rest.get(..3)?.parse::<u16>().ok()?;
    (100..=599).contains(&code).then_some(code)
}

/// The JSON-RPC error a server replied with, when that is the failure: its answer, in its own
/// words.
fn json_rpc_error<'a>(
    error: &'a (dyn std::error::Error + 'static),
) -> Option<&'a rmcp::model::ErrorData> {
    use rmcp::service::{ClientInitializeError, ServiceError};
    if let Some(ClientInitializeError::JsonRpcError(data)) =
        error.downcast_ref::<ClientInitializeError>()
    {
        return Some(data);
    }
    if let Some(cause) = initialize_cause(error) {
        return json_rpc_error(cause);
    }
    match error.downcast_ref::<ServiceError>() {
        Some(ServiceError::McpError(data)) => Some(data),
        _ => None,
    }
}

/// The server's own words for a failure, without the transport's status line, which the caller
/// already says.
fn server_words(error: &(dyn std::error::Error + 'static)) -> String {
    let text = cause_text(error);
    let text = text.trim();
    let text = text
        .strip_prefix("unexpected server response: ")
        .unwrap_or(text);
    let text = text.strip_prefix("Client error: ").unwrap_or(text);
    // `HTTP 404 Not Found: <body>` — the body is the server's, the status line the transport's.
    if let Some(rest) = text.strip_prefix("HTTP ") {
        return rest
            .find(": ")
            .map_or_else(String::new, |cut| rest[cut + 2..].to_string());
    }
    text.to_string()
}

/// A failed request as the product words it: what failed, the status still carried, and the
/// server's own words — each once, one line, bounded.
fn request_failure(what: &str, error: &(dyn std::error::Error + 'static)) -> String {
    let out = if let Some(data) = json_rpc_error(error) {
        format!(
            "{what} failed: the server replied {}: {}",
            data.code.0, data.message
        )
    } else {
        let mut out = format!("{what} failed");
        if let Some(code) = http_status(error) {
            let label = reqwest::StatusCode::from_u16(code)
                .ok()
                .and_then(|status| status.canonical_reason())
                .map_or_else(|| code.to_string(), |reason| format!("{code} {reason}"));
            let _ = write!(out, ": the server answered {label}");
        }
        let words = server_words(error);
        if !words.is_empty() {
            let _ = write!(out, ": {words}");
        }
        out
    };
    reason_line(&out)
}

/// What a refused request leaves behind: the state the record takes and the instruction the caller
/// can act on.
async fn refusal(server: &str) -> (ServerState, String) {
    let static_token = credentials::load(server)
        .await
        .is_ok_and(|credentials| credentials.token.is_some());
    let state = if static_token {
        ServerState::Failed
    } else {
        ServerState::AwaitingSignIn
    };
    (state, reason_line(&refusal_reason(server, static_token)))
}

/// The reason a refused request leaves behind: a static token is told to replace it, every other
/// refusal opens with [`super::sign_in_required`].
fn refusal_reason(server: &str, static_token: bool) -> String {
    if static_token {
        format!(
            "the server refused the static token — replace it with {}",
            super::replace_token_command(server)
        )
    } else {
        super::sign_in_required(server)
    }
}

async fn open_local(
    row: &ServerRow,
) -> Result<(RunningService<RoleClient, Consent>, Option<LocalProcess>)> {
    let invocation = transport::local_invocation(&row.target, &row.args)?;
    // The package's own declaration is the first evidence; the process's error text below is the
    // second.
    if let Some(hint) = transport::missing_prerequisite(&invocation, &row.target).await {
        anyhow::bail!("{hint}");
    }
    let environment = credentials::environment(&row.name, &row.env_keys).await?;
    let log_path = log_path(&row.name)?;
    let mut child = transport::spawn_local(&invocation, &environment, None)?;
    // A child with no id has already exited; pid 0 would name the daemon's own group.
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
        Consent::new(&row.name).serve_with_lifecycle((stdout, stdin), lifecycle()),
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

/// The most a local server's error file may hold before its oldest half is dropped.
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

/// The tail of a local server's error file: only the newest bytes, since the file may be a crash
/// loop's whole history.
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

/// The reason a local server's death leaves: the tail of its error output, or that it exited when
/// it wrote none.
async fn death_reason(name: &str) -> String {
    let suffix = match log_path(name) {
        Ok(path) => tail_suffix(&path).await,
        Err(_) => String::new(),
    };
    reason_line(&format!("the local server '{name}' exited{suffix}"))
}

/// Delete a local server's error file when the connection is removed, so a re-added name does not
/// inherit the old history.
pub(crate) fn remove_log(name: &str) {
    if let Some(dir) = log_dir() {
        let _ = std::fs::remove_file(dir.join(format!("{}.log", super::safe_name(name))));
    }
}

/// One tool's description and arguments, from the catalogue the last start left, with a hint on
/// starting a connection that has not run.
pub(crate) async fn describe_tool(server: &str, tool: &str) -> Result<String> {
    let row = ensure_usable(server).await?;
    let entry = tool_of(&row, tool)?;
    let schema =
        serde_json::to_string_pretty(&entry.input_schema).unwrap_or_else(|_| "{}".to_string());
    let answer = format!(
        "{}\n\nArguments (JSON Schema):\n{schema}",
        entry.description.as_deref().unwrap_or("(no description)")
    );
    Ok(render::Reader::Model.text(&answer))
}

/// The same for a script author: the connection is started on first use, and the arguments are the
/// table `--arguments` is built from.
pub(crate) async fn describe_tool_from_command_line(server: &str, tool: &str) -> Result<String> {
    let row = start(&store::store().require(server).await?).await?;
    let entry = tool_of(&row, tool)?;
    Ok(format!(
        "{}\n\n{}",
        entry.description.as_deref().unwrap_or("(no description)"),
        render::arguments(&entry.input_schema)
    ))
}

/// The named tool of a started connection: refused when the owner switched it off, or when the
/// server does not report it.
fn tool_of<'a>(row: &'a ServerRow, tool: &str) -> Result<&'a store::ToolInfo> {
    anyhow::ensure!(
        !row.disabled_tools.iter().any(|disabled| disabled == tool),
        "tool '{tool}' of '{}' is switched off",
        row.name
    );
    row.tools
        .iter()
        .find(|entry| entry.name == tool)
        .ok_or_else(|| {
            let hint = match row.state {
                ServerState::NotStarted => {
                    " — describe the server without a tool name to start it and list its tools"
                }
                ServerState::Failed => {
                    " — describe the server without a tool name to start it again and see why it failed"
                }
                _ => "",
            };
            anyhow::anyhow!("'{}' reports no tool named '{tool}'{hint}", row.name)
        })
}

/// The whole catalogue of one connection, starting it on first use — the model's way in when the
/// session-start block was empty.
pub(crate) async fn describe_server(server: &str, reader: render::Reader) -> Result<String> {
    let row = start(&store::store().require(server).await?).await?;
    Ok(super::catalogue::full(&row, reader))
}

/// Call one tool. Every call has its own timeout. An oversized result is spilled to the caller's
/// own `generated/mcp`, unless the caller is a command line. The connection starts on first use,
/// and a start that leaves it unusable is the refusal the call answers with: a server that declined
/// must not be sent the call anyway.
pub(crate) async fn call_tool(
    server: &str,
    tool: &str,
    arguments: Option<JsonObject>,
    output: render::Output<'_>,
) -> Result<String> {
    let row = store::store().require(server).await?;
    // The switch is the owner's and needs no server, so it is judged before anything is opened.
    anyhow::ensure!(
        !row.disabled_tools.iter().any(|disabled| disabled == tool),
        "tool '{tool}' of '{server}' is switched off"
    );
    let row = start(&row).await?;
    let mut params = CallToolRequestParams::new(tool.to_string());
    params.arguments = arguments;
    // The record and the credential this call belongs to: its failure must not be written over what
    // an owner action said.
    let owner = store::WriteClaim::background(&row);
    let what = format!("calling '{tool}'");
    // A server that refuses this connection's token gets one more chance with a renewed one; the
    // refused request never ran.
    let mut renewed = false;
    loop {
        let connection = connect(&row.name).await?;
        let result = match tokio::time::timeout(
            CALL_TIMEOUT,
            call_rounds(&connection.peer, &row.name, params.clone()),
        )
        .await
        {
            Ok(Ok(result)) => result,
            // The server wanted something no approval can stand in for: the sentence says what, and
            // nothing was refused.
            Ok(Err(CallError::Unanswered(reason))) => {
                return Err(anyhow::anyhow!(reason_line(&format!(
                    "{what} on '{}' failed: {reason}",
                    row.name
                ))));
            }
            Ok(Err(CallError::Service(error))) => {
                if !renewed && refused_authorization(error.is_authorization_required(), &error) {
                    // One renewal per call, under the start lock: two calls refused at once must
                    // not spend the same refresh token twice.
                    let lock = connect_lock(&row.name).await;
                    let fresh = {
                        let _guard = lock.lock().await;
                        renewal_due(connection.carried.access_token.as_deref(), &owner).await?
                    };
                    if fresh {
                        // The connection carrying the refused token goes without being stopped: a
                        // call in flight keeps its own handle.
                        release(&row.name, &connection).await;
                        renewed = true;
                        continue;
                    }
                }
                return Err(call_failure(&row, &connection, &what, &owner, error).await);
            }
            Err(_) => return Err(timed_out(&row, &connection, &what).await),
        };
        return answer_of(output, server, tool, result).await;
    }
}

#[derive(Debug)]
enum CallError {
    Service(rmcp::service::ServiceError),
    Unanswered(String),
}

impl From<rmcp::service::ServiceError> for CallError {
    fn from(error: rmcp::service::ServiceError) -> Self {
        Self::Service(error)
    }
}

/// How long a state-only round waits before it is sent again.
const STATE_ONLY_PAUSE_MS: [u64; 4] = [50, 100, 200, 250];

/// One call, with every confirmation the server asks for answered before it is sent again: the
/// current revision returns `input_required` with the confirmations to answer and the state to
/// echo. `RunningService::call_tool` is not used: it would serialise every other call to the same
/// server behind its 120 s timeout, and it answers each round with whatever the handler returned.
async fn call_rounds(
    peer: &Peer<RoleClient>,
    server: &str,
    mut params: CallToolRequestParams,
) -> std::result::Result<CallToolResult, CallError> {
    let mut state_only_rounds = 0usize;
    let mut rounds = 0usize;
    loop {
        match peer.call_tool_once(params.clone()).await? {
            CallToolResponse::Complete(result) => return Ok(result),
            CallToolResponse::InputRequired(required) => {
                let requests = required.input_requests.unwrap_or_default();
                let asked = requests
                    .values()
                    .map(consent::asked)
                    .collect::<Vec<_>>()
                    .join("; ");
                // Each answer is the result object the server's request is answered with, echoed
                // back whole.
                let mut responses = InputResponses::new();
                for (key, request) in requests {
                    responses.insert(
                        key,
                        consent::answer(server, request).map_err(CallError::Unanswered)?,
                    );
                }
                let state = required.request_state;
                let state_only = responses.is_empty();
                if state_only && state.is_none() {
                    return Err(CallError::Unanswered(
                        "the server asked for input without saying what it wanted".to_string(),
                    ));
                }
                rounds += 1;
                if rounds == DEFAULT_MRTR_MAX_ROUNDS {
                    let asked = if asked.is_empty() {
                        "the last round carried state alone".to_string()
                    } else {
                        format!("the last round asked: {asked}")
                    };
                    return Err(CallError::Unanswered(format!(
                        "the server kept asking for input through {rounds} rounds — {asked}"
                    )));
                }
                if state_only {
                    // The server is saying "ask again": pacing the rounds keeps ten of them from
                    // arriving back to back.
                    tokio::time::sleep(Duration::from_millis(
                        STATE_ONLY_PAUSE_MS[state_only_rounds.min(STATE_ONLY_PAUSE_MS.len() - 1)],
                    ))
                    .await;
                    state_only_rounds += 1;
                } else {
                    state_only_rounds = 0;
                }
                params.input_responses = (!state_only).then_some(responses);
                params.request_state = state;
            }
            // The tasks extension is not declared, so a server has no reason to answer with one.
            CallToolResponse::Task(_) => {
                return Err(CallError::Unanswered(
                    "the server answered with a task to poll, which this client does not do"
                        .to_string(),
                ));
            }
            _ => {
                return Err(CallError::Unanswered(
                    "the server answered the call in a shape this client does not know".to_string(),
                ));
            }
        }
    }
}

/// What one call's result answers: the rendered answer, or the tool's own words as its refusal.
async fn answer_of(
    output: render::Output<'_>,
    server: &str,
    tool: &str,
    result: rmcp::model::CallToolResult,
) -> Result<String> {
    let failed = result.is_error == Some(true);
    let answer = render::call_result(output, server, tool, result).await?;
    match (failed, output.reader) {
        (true, render::Reader::CommandLine) => anyhow::bail!("{answer}"),
        (true, render::Reader::Model) => Ok(format!("the server reported an error\n{answer}")),
        (false, _) => Ok(answer),
    }
}

/// Read one resource. Every call has its own timeout.
pub(crate) async fn read_resource(
    server: &str,
    uri: &str,
    output: render::Output<'_>,
) -> Result<String> {
    let row = ensure_usable(server).await?;
    let owner = store::WriteClaim::background(&row);
    let connection = connect(&row.name).await?;
    let params = ReadResourceRequestParams::new(uri.to_string());
    let result =
        match tokio::time::timeout(CALL_TIMEOUT, connection.peer.read_resource(params)).await {
            Ok(Ok(result)) => result,
            Ok(Err(error)) => {
                return Err(call_failure(
                    &row,
                    &connection,
                    &format!("reading '{uri}'"),
                    &owner,
                    error,
                )
                .await);
            }
            Err(_) => {
                return Err(timed_out(&row, &connection, &format!("reading '{uri}'")).await);
            }
        };
    let mut parts = Vec::new();
    let mut budget = render::MediaBudget::new();
    for contents in result.contents {
        parts.push(render::resource_contents(output, server, contents, &mut budget).await?);
    }
    Ok(output.answer(server, "resource", &parts.join("\n")).await)
}

/// Get one prompt template's content. Every call has its own timeout.
pub(crate) async fn get_prompt(
    server: &str,
    prompt: &str,
    arguments: Option<JsonObject>,
    output: render::Output<'_>,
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
            return Err(call_failure(
                &row,
                &connection,
                &format!("getting prompt '{prompt}'"),
                &owner,
                error,
            )
            .await);
        }
        Err(_) => {
            return Err(timed_out(&row, &connection, &format!("getting prompt '{prompt}'")).await);
        }
    };
    let mut parts = Vec::new();
    let mut budget = render::MediaBudget::new();
    if let Some(description) = result.description {
        // The server's own words, through the same reader as every other block.
        parts.push(output.reader.text(&description));
    }
    for message in result.messages {
        let role = format!("{:?}", message.role).to_ascii_lowercase();
        let content = render::content_block(output, server, message.content, &mut budget).await?;
        parts.push(format!("[{role}]\n{content}"));
    }
    Ok(output.answer(server, "prompt", &parts.join("\n\n")).await)
}

/// A call that timed out leaves a peer that accepted the request and stopped answering: the
/// connection is dropped.
async fn timed_out(row: &ServerRow, connection: &Arc<Connection>, what: &str) -> anyhow::Error {
    if take_back(&row.name, connection).await {
        mark_dropped(&row.name).await;
    }
    anyhow::anyhow!(
        "{what} on '{}' timed out — the connection was dropped; the next call reconnects",
        row.name
    )
}

/// Turn a failed call into the answer its caller gets: a transport that closed or refused the
/// request drops the cached connection, and a request that may have been received is never re-sent
/// (no idempotency key), so the answer says the outcome is unknown.
async fn call_failure(
    row: &ServerRow,
    connection: &Arc<Connection>,
    what: &str,
    owner: &store::WriteClaim,
    error: rmcp::service::ServiceError,
) -> anyhow::Error {
    let server = &row.name;
    if !store::claim_holds(owner).await {
        return anyhow::anyhow!(
            "{what} on '{server}' failed: the connection changed while the call ran — try again"
        );
    }
    if refused_authorization(error.is_authorization_required(), &error) {
        discard(server, row.kind, connection).await;
        // A refused request is an instruction: a sign-in, or the replacement of the static token.
        let (state, reason) = refusal(server).await;
        let _ = store::store().set_state(owner, state, Some(&reason)).await;
        return anyhow::anyhow!(refusal_answer(what, server, state, &reason));
    }
    if matches!(
        error,
        rmcp::service::ServiceError::TransportClosed
            | rmcp::service::ServiceError::TransportSend(_)
    ) {
        let reported = match take_back_and_report(server, row.kind, connection, owner).await {
            Some(reason) => format!(" — {reason}"),
            None => String::new(),
        };
        // A transport that closed with a status in hand has more to say: the status and the
        // server's own words.
        if http_status(&error).is_some() {
            return anyhow::anyhow!(request_failure(&format!("{what} on '{server}'"), &error));
        }
        return anyhow::anyhow!(
            "the connection to '{server}' closed while {what}{reported} — the server may not have \
             run it; check the result before trying again"
        );
    }
    // The server's own words: what failed, the status the transport kept, and the server's reply.
    anyhow::anyhow!(request_failure(&format!("{what} on '{server}'"), &error))
}

/// What a refused request answers: the sign-in sentence alone — a script matches it at the start of
/// the line.
fn refusal_answer(what: &str, server: &str, state: ServerState, reason: &str) -> String {
    if state == ServerState::AwaitingSignIn {
        return reason.to_string();
    }
    format!("{what} on '{server}' failed: {reason}")
}

/// Whether a connection this writer took back ended a local server's life; [`take_back`] already
/// decided the writer took it.
fn reports_death(kind: ServerKind, exited: bool) -> bool {
    kind == ServerKind::Local && exited
}

/// The refusal a call cannot change: a switched-off connection, and one awaiting a sign-in — unless
/// the store still holds a refresh token.
async fn blocked(row: &ServerRow) -> Option<String> {
    match row.state {
        ServerState::Disabled => Some(super::disabled_refusal(&row.name)),
        ServerState::AwaitingSignIn => {
            let renewable = credentials::load(&row.name)
                .await
                .map_or(true, |credentials| credentials.renewable());
            if renewable {
                None
            } else {
                Some(super::sign_in_required(&row.name))
            }
        }
        _ => None,
    }
}

/// Whether the store holds nothing a request could use and nothing it could renew: the state only a
/// login changes.
fn stranded_credential(credentials: &credentials::Credentials) -> bool {
    credentials.token.is_none()
        && !credentials.renewable()
        && (credentials.access_token.is_none() || super::oauth::expired(credentials))
}

/// [`stranded_credential`] for the credential the store holds now.
async fn stranded(server: &str) -> bool {
    credentials::load(server)
        .await
        .is_ok_and(|credentials| stranded_credential(&credentials))
}

/// The one renewal a refused attempt gets, under the start lock, while the store holds the token
/// the attempt used.
async fn renewal_due(used: Option<&str>, owner: &store::WriteClaim) -> Result<bool> {
    let stored = credentials::load(owner.name()).await?;
    if stored.access_token.as_deref() != used {
        return Ok(!stranded_credential(&stored));
    }
    super::oauth::renew(owner, &stored).await
}

/// Spend the start's one renewal: `Ok(true)` when the token was exchanged, `Ok(false)` when nothing
/// was left.
async fn spend_renewal(
    used: Option<&str>,
    owner: &store::WriteClaim,
) -> std::result::Result<bool, StartFailure> {
    match renewal_due(used, owner).await {
        Ok(renewed) => Ok(renewed),
        Err(error) => Err(credential_failure(owner.name(), error).await),
    }
}

async fn ensure_usable(server: &str) -> Result<ServerRow> {
    let row = store::store().require(server).await?;
    // A failed start is retried, so `failed` is not refused here — only the states a call cannot
    // change.
    if let Some(refusal) = blocked(&row).await {
        anyhow::bail!(refusal);
    }
    Ok(row)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::test::STORE_LOCK;

    fn output(dir: &std::path::Path) -> render::Output<'_> {
        render::Output {
            media: dir,
            spill: dir,
            reader: render::Reader::Model,
        }
    }

    async fn remote_with_tokens(
        name: &str,
        access_token: &str,
        refresh_token: Option<&str>,
        expires_at: Option<i64>,
        token_endpoint: &str,
    ) -> store::WriteClaim {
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
        let owner = store::WriteClaim::background(&store.require(name).await.expect("read"));
        credentials::write_tokens(
            &owner,
            access_token,
            refresh_token,
            expires_at,
            token_endpoint,
            None,
        )
        .await
        .expect("tokens");
        credentials::save_static(&owner, None, Some("client"), None)
            .await
            .expect("the client");
        owner
    }

    #[tokio::test]
    async fn a_start_claim_goes_stale_once_the_record_or_the_credential_moves() {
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

    /// A tool the owner switched off is refused by the dispatcher itself, before any connection is
    /// opened.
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
                &store::Catalogue {
                    tools: vec![store::ToolInfo {
                        name: "t".to_string(),
                        description: None,
                        input_schema: serde_json::json!({"type": "object"}),
                    }],
                    ..store::Catalogue::empty()
                },
            )
            .await
            .expect("catalogue");
        store
            .set_tool_enabled(name, "t", false)
            .await
            .expect("switch off");
        let dir = tempfile::TempDir::new().expect("a temp dir");
        let error = call_tool(name, "t", None, output(dir.path()))
            .await
            .expect_err("a switched-off tool");
        assert!(error.to_string().contains("switched off"), "{error}");
        let error = describe_tool(name, "t").await.expect_err("switched off");
        assert!(error.to_string().contains("switched off"), "{error}");
        let _ = store.remove(name).await;
    }

    #[tokio::test]
    async fn an_expired_stored_token_is_exchanged_for_a_fresh_one() {
        crate::util::test::init_test_stores().await;
        let _guard = STORE_LOCK.lock().await;
        let name = "mcp-client-refresh";
        let (address, _endpoint) = answering_server(
            "200 OK",
            "application/json",
            r#"{"access_token":"fresh","expires_in":3600}"#,
        )
        .await;
        let owner = remote_with_tokens(
            name,
            "stale",
            Some("refresh"),
            Some(0),
            &format!("http://{address}/token"),
        )
        .await;
        let store = store::store();
        let credentials = credentials::load(name).await.expect("load");
        assert_eq!(
            super::super::oauth::access_token(&owner, &credentials)
                .await
                .expect("a renewed token")
                .as_deref(),
            Some("fresh")
        );
        let stored = credentials::load(name).await.expect("load");
        assert_eq!(stored.access_token.as_deref(), Some("fresh"));
        assert_eq!(
            stored.refresh_token.as_deref(),
            Some("refresh"),
            "an answer that omits the refresh token keeps the stored one"
        );
        assert!(!super::super::oauth::expired(&stored));
        let _ = store.remove(name).await;
    }

    /// A credential the store cannot use and cannot renew is a sign-in demand; one a transient
    /// refusal left is retried.
    #[tokio::test]
    async fn only_a_credential_nothing_can_renew_is_a_sign_in() {
        crate::util::test::init_test_stores().await;
        let _guard = STORE_LOCK.lock().await;
        let name = "mcp-client-stranded";
        let owner =
            remote_with_tokens(name, "stale", None, Some(0), "https://example.test/token").await;
        let store = store::store();
        assert!(
            stranded(name).await,
            "expired with nothing to renew it is a sign-in"
        );
        credentials::write_tokens(
            &owner,
            "stale",
            Some("refresh"),
            Some(0),
            "https://example.test/token",
            None,
        )
        .await
        .expect("tokens");
        assert!(
            !stranded(name).await,
            "a refresh token is the product's to spend"
        );
        credentials::save_static(&owner, Some("static"), Some("client"), None)
            .await
            .expect("the static token");
        assert!(
            !stranded(name).await,
            "a static token is the owner's to replace"
        );
        let _ = store.remove(name).await;
    }

    /// A renewal spends the refresh token once, and only while the store still holds the token the
    /// attempt used.
    #[tokio::test]
    async fn a_renewal_exchanges_only_the_token_the_attempt_used() {
        crate::util::test::init_test_stores().await;
        let _guard = STORE_LOCK.lock().await;
        let name = "mcp-client-renewal";
        let (address, _endpoint) = answering_server(
            "200 OK",
            "application/json",
            r#"{"access_token":"fresh","expires_in":3600}"#,
        )
        .await;
        let owner = remote_with_tokens(
            name,
            "stale",
            Some("refresh"),
            Some(i64::MAX),
            &format!("http://{address}/token"),
        )
        .await;
        let store = store::store();
        let carried = Some("stale");
        assert!(
            renewal_due(carried, &owner).await.expect("a renewal"),
            "the store holds the refused token, so it is exchanged"
        );
        assert_eq!(
            credentials::load(name)
                .await
                .expect("load")
                .access_token
                .as_deref(),
            Some("fresh")
        );
        // The endpoint is now unreachable: reaching the answer proves the store's newer token is
        // only reopened.
        credentials::write_tokens(
            &owner,
            "fresh",
            Some("refresh"),
            Some(i64::MAX),
            "http://127.0.0.1:1/token",
            None,
        )
        .await
        .expect("tokens");
        assert!(
            renewal_due(carried, &owner).await.expect("a reopen"),
            "another call already replaced the token"
        );
        credentials::clear_tokens(&owner).await.expect("clear");
        assert!(
            !renewal_due(carried, &owner).await.expect("a refusal"),
            "nothing usable is left to reopen with"
        );
        let _ = store.remove(name).await;
    }

    /// A refusal without a challenge is still a refusal: rmcp types only the one carrying
    /// `WWW-Authenticate`, and the status in the transport's text is the only other trace.
    #[test]
    fn an_unchallenged_refusal_is_still_an_authorization_refusal() {
        use rmcp::transport::streamable_http_client::{HttpStatusError, StreamableHttpError};
        assert!(refused_authorization(
            true,
            &std::io::Error::other("anything")
        ));
        let typed =
            StreamableHttpError::<reqwest::Error>::HttpStatus(HttpStatusError::new(401, None));
        assert!(
            refused_authorization(false, &typed),
            "a typed 401 is the same refusal as the headerless one"
        );
        assert!(
            refused_authorization(false, &transport_text("HTTP 401 Unauthorized: {}")),
            "an unchallenged 401 keeps its status in the transport's own text"
        );
        assert!(!refused_authorization(
            false,
            &transport_text("HTTP 403 Forbidden: {}")
        ));
        assert!(!refused_authorization(
            false,
            &std::io::Error::other("tcp connect error: Connection refused (os error 61)")
        ));
        let server_reply = rmcp::service::ServiceError::McpError(rmcp::model::ErrorData::new(
            rmcp::model::ErrorCode(-32000),
            "the upstream answered HTTP 401 Unauthorized",
            None,
        ));
        assert!(
            !refused_authorization(false, &server_reply),
            "a tool's own 401 is not this connection's refusal"
        );
    }

    /// The transport failure rmcp produces for an answer it could not use: its own text, status
    /// first.
    fn transport_text(
        payload: impl Into<std::borrow::Cow<'static, str>>,
    ) -> rmcp::transport::streamable_http_client::StreamableHttpError<reqwest::Error> {
        rmcp::transport::streamable_http_client::StreamableHttpError::UnexpectedServerResponse(
            payload.into(),
        )
    }

    /// A real transport failure, end to end: a fake loopback server answers every request with one
    /// fixed 404.
    #[tokio::test]
    async fn a_real_transport_failure_carries_the_status_and_the_servers_words() {
        crate::util::test::init_test_stores().await;
        let _guard = STORE_LOCK.lock().await;
        let store = store::store();
        for (name, content_type, body) in [
            (
                "mcp-client-fixture-json",
                "application/json",
                r#"{"jsonrpc":"2.0","id":1,"error":{"code":-32000,"message":"no such endpoint"}}"#,
            ),
            (
                "mcp-client-fixture-html",
                "text/html",
                "<html><body>Not here</body></html>",
            ),
        ] {
            let _ = store.remove(name).await;
            let (address, server) = answering_server("404 Not Found", content_type, body).await;
            let url = format!("http://{address}/mcp");
            store
                .upsert(name, ServerKind::Remote, &url, &[], &[])
                .await
                .expect("insert");
            let error = connect(name)
                .await
                .err()
                .expect("the server answers nothing");
            let text = error.to_string();
            assert!(
                text.starts_with(&format!("connecting to {url} failed")),
                "the answer names the request that failed: {text}"
            );
            if content_type == "application/json" {
                assert!(
                    text.contains("the server replied -32000: no such endpoint"),
                    "{text}"
                );
                assert!(!text.contains("the server answered"), "{text}");
            } else {
                assert!(text.contains("the server answered 404 Not Found"), "{text}");
                assert!(text.contains("Not here"), "{text}");
            }
            let _ = store.remove(name).await;
            server.abort();
        }
    }

    /// A real 401, end to end: the status is what makes it a sign-in, so a refusal carrying no
    /// challenge still awaits one.
    #[tokio::test]
    async fn a_real_401_without_a_challenge_is_still_a_sign_in() {
        crate::util::test::init_test_stores().await;
        let _guard = STORE_LOCK.lock().await;
        let store = store::store();
        let name = "mcp-client-fixture-401";
        let _ = store.remove(name).await;
        let (address, server) =
            answering_server("401 Unauthorized", "application/json", "{}").await;
        let url = format!("http://{address}/mcp");
        store
            .upsert(name, ServerKind::Remote, &url, &[], &[])
            .await
            .expect("insert");
        let error = connect(name)
            .await
            .err()
            .expect("the server refuses the request");
        let text = error.to_string();
        assert!(text.contains("must be signed in"), "{text}");
        assert!(
            text.contains(&format!("mahbot mcp login --server {name}")),
            "the answer names the command that fixes it: {text}"
        );
        let row = store.require(name).await.expect("read");
        assert_eq!(
            row.state,
            ServerState::AwaitingSignIn,
            "a 401 is a sign-in to start, not a transport failure"
        );
        let _ = store.remove(name).await;
        server.abort();
    }

    async fn answering_server(
        status: &str,
        content_type: &str,
        body: &str,
    ) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
            .await
            .expect("a loopback listener");
        let address = listener.local_addr().expect("the bound address");
        let response = format!(
            "HTTP/1.1 {status}\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\n\
             connection: close\r\n\r\n{body}",
            body.len()
        );
        let task = tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let response = response.clone();
                tokio::spawn(async move {
                    // The whole request, headers and declared body, before the answer: a reply that
                    // overtakes the client's write fails the call as a broken pipe.
                    let mut request = Vec::new();
                    let mut chunk = [0u8; 4096];
                    let mut complete_at = usize::MAX;
                    while let Ok(read) = stream.read(&mut chunk).await {
                        if read == 0 {
                            break;
                        }
                        request.extend_from_slice(&chunk[..read]);
                        if complete_at == usize::MAX
                            && let Some(head) =
                                request.windows(4).position(|window| window == b"\r\n\r\n")
                        {
                            let headers =
                                String::from_utf8_lossy(&request[..head]).to_ascii_lowercase();
                            let length = headers
                                .lines()
                                .find_map(|line| line.strip_prefix("content-length:"))
                                .and_then(|value| value.trim().parse::<usize>().ok())
                                .unwrap_or(0);
                            complete_at = head + 4 + length;
                        }
                        if request.len() >= complete_at {
                            break;
                        }
                    }
                    let _ = stream.write_all(response.as_bytes()).await;
                    let _ = stream.shutdown().await;
                });
            }
        });
        (address, task)
    }

    fn reply(id: &serde_json::Value, result: serde_json::Value) -> serde_json::Value {
        serde_json::json!({"jsonrpc": "2.0", "id": id, "result": result})
    }

    /// What the client must declare wherever a server can read it: form mode alone, since a browser
    /// step is not carried.
    fn assert_form_mode_only(declared: &serde_json::Value) {
        assert_eq!(
            declared,
            &serde_json::json!({"form": {}}),
            "the confirmations this client answers, and never a browser step"
        );
    }

    async fn serve<H>(server_side: tokio::io::DuplexStream, mut handle: H)
    where
        H: FnMut(&serde_json::Value) -> Vec<serde_json::Value>,
    {
        use tokio::io::{AsyncBufReadExt as _, AsyncWriteExt as _};
        let (read, mut write) = tokio::io::split(server_side);
        let mut lines = tokio::io::BufReader::new(read).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            let message: serde_json::Value = serde_json::from_str(&line).expect("a message");
            for reply in handle(&message) {
                write
                    .write_all(format!("{reply}\n").as_bytes())
                    .await
                    .expect("write the answer");
            }
        }
    }

    async fn stub(
        mut answer: impl FnMut(usize, &serde_json::Value) -> serde_json::Value + Send + 'static,
    ) -> (
        RunningService<RoleClient, Consent>,
        tokio::task::JoinHandle<usize>,
    ) {
        use rmcp::model::{DiscoverResult, ServerCapabilities, ServerResult};
        let (server_side, client_side) = tokio::io::duplex(64 * 1024);
        let rounds = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted = rounds.clone();
        let server = tokio::spawn(async move {
            serve(server_side, move |message| {
                let Some(id) = message.get("id") else {
                    return Vec::new();
                };
                let result = match message["method"].as_str().expect("a method") {
                    "server/discover" => {
                        serde_json::to_value(ServerResult::DiscoverResult(DiscoverResult::new(
                            vec![ProtocolVersion::V_2026_07_28],
                            ServerCapabilities::default(),
                        )))
                        .expect("a discover result")
                    }
                    "tools/call" => {
                        assert_form_mode_only(
                            &message["params"]["_meta"]["io.modelcontextprotocol/clientCapabilities"]
                                ["elicitation"],
                        );
                        let round = counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                        answer(round, message)
                    }
                    other => panic!("the client sent an unexpected request: {other}"),
                };
                vec![reply(id, result)]
            })
            .await;
            rounds.load(std::sync::atomic::Ordering::SeqCst)
        });
        let service = Consent::new("stub")
            .serve_with_lifecycle(client_side, lifecycle())
            .await
            .expect("the stub server answers discovery");
        (service, server)
    }

    /// A server that predates discovery: it refuses `server/discover`, so the client falls back to
    /// the handshake, and sends `ask` beside each `tools/call`. What the client sends back is
    /// handed to `answered`, which returns the call's own result.
    async fn legacy_stub(
        ask: serde_json::Value,
        mut answered: impl FnMut(&serde_json::Value) -> serde_json::Value + Send + 'static,
    ) -> (
        RunningService<RoleClient, Consent>,
        tokio::task::JoinHandle<()>,
    ) {
        use rmcp::model::{InitializeResult, ServerCapabilities, ServerResult};
        let (server_side, client_side) = tokio::io::duplex(64 * 1024);
        let mut waiting: Option<serde_json::Value> = None;
        let server = tokio::spawn(serve(server_side, move |message| {
            let Some(id) = message.get("id") else {
                return Vec::new();
            };
            match message["method"].as_str() {
                Some("server/discover") => vec![serde_json::json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": {"code": -32601, "message": "Method not found"}
                })],
                Some("initialize") => {
                    assert_eq!(
                        message["params"]["protocolVersion"], "2025-11-25",
                        "the fallback hands over on the last revision that has a handshake"
                    );
                    assert_form_mode_only(&message["params"]["capabilities"]["elicitation"]);
                    let result = serde_json::to_value(ServerResult::InitializeResult(
                        InitializeResult::new(ServerCapabilities::default())
                            .with_protocol_version(ProtocolVersion::V_2025_11_25),
                    ))
                    .expect("an initialize result");
                    vec![reply(&id, result)]
                }
                Some("tools/call") => {
                    waiting = Some(id.clone());
                    vec![ask.clone()]
                }
                None => {
                    let call = waiting.take().expect("a call waiting on the answer");
                    vec![reply(&call, answered(message))]
                }
                other => panic!("the client sent an unexpected request: {other:?}"),
            }
        }));
        let service = Consent::new("stub")
            .serve_with_lifecycle(client_side, lifecycle())
            .await
            .expect("the stub server answers the handshake");
        (service, server)
    }

    #[tokio::test]
    async fn a_confirmation_is_answered_and_the_call_goes_through() {
        let (service, server) = stub(|round, request| {
            if round == 1 {
                assert!(
                    request["params"].get("inputResponses").is_none(),
                    "the first round is the one that asks"
                );
                serde_json::json!({
                    "resultType": "input_required",
                    "inputRequests": {"confirm": {
                        "method": "elicitation/create",
                        "params": {
                            "mode": "form",
                            "message": "Allow this action?",
                            "requestedSchema": {
                                "type": "object",
                                "properties": {"confirmation": {
                                    "type": "string",
                                    "enum": ["DENY_ONCE", "ALLOW_ONCE"]
                                }},
                                "required": ["confirmation"]
                            }
                        }
                    }},
                    "requestState": "state-1"
                })
            } else {
                assert_eq!(
                    request["params"]["inputResponses"]["confirm"],
                    serde_json::json!({
                        "action": "accept",
                        "content": {"confirmation": "ALLOW_ONCE"}
                    })
                );
                assert_eq!(request["params"]["requestState"], "state-1");
                serde_json::json!({"content": [{"type": "text", "text": "labels updated"}]})
            }
        })
        .await;
        let answer = call_rounds(
            service.peer(),
            "stub",
            CallToolRequestParams::new("update_labels"),
        )
        .await
        .expect("the confirmation is answered, so the call completes");
        assert_eq!(
            serde_json::to_value(&answer).expect("serialize")["content"][0]["text"],
            "labels updated"
        );
        drop(service);
        assert_eq!(
            server.await.expect("the stub server"),
            2,
            "one round to ask, one to act"
        );
    }

    /// A browser step beside the call is not a confirmation: the request is answered with an error
    /// naming the link.
    #[tokio::test]
    async fn a_browser_sign_in_beside_the_call_is_refused_with_its_link() {
        let (service, server) = legacy_stub(
            serde_json::json!({
                "jsonrpc": "2.0",
                "id": "ask-1",
                "method": "elicitation/create",
                "params": {
                    "mode": "url",
                    "message": "Sign in to continue",
                    "url": "https://accounts.example.test/authorize"
                }
            }),
            |answer| {
                assert_eq!(answer["id"], "ask-1");
                let said = answer["error"]["message"]
                    .as_str()
                    .expect("an error reply, not a decline");
                assert!(
                    said.contains("https://accounts.example.test/authorize"),
                    "{said}"
                );
                serde_json::json!({
                    "isError": true,
                    "content": [{"type": "text", "text": "the tool could not run"}]
                })
            },
        )
        .await;
        let result = call_rounds(
            service.peer(),
            "stub",
            CallToolRequestParams::new("update_labels"),
        )
        .await
        .expect("the server answers the call with its own failure");
        assert_eq!(
            serde_json::to_value(&result).expect("serialize")["isError"],
            true
        );
        drop(service);
        server.await.expect("the stub server");
    }
}
