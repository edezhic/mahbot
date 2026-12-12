//! The connection itself: one live client per server, started on first use, with every call bounded
//! by its own timeout. A connection that dies is dropped, and the next call that needs the server
//! starts it again. A death a call cannot carry through is recorded with the tail of the server's
//! own error output, whether the exit monitor or that call was the one that noticed it. Every
//! failure reads as the product's own sentence — what failed, the status the transport kept, and the
//! server's own words — one line and bounded.
//!
//! Era negotiation is explicit: the current revision ([`ProtocolVersion::V_2026_07_28`]) is probed
//! first, and the older `initialize` handshake ([`ProtocolVersion::V_2025_11_25`]) is the fallback —
//! never a default. A server reachable only over the retired 2024-11-05 transport is refused before
//! a handshake is attempted, with a reason that names it.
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
    /// The credential this connection's transport was built with, so a 401 can tell its own stale
    /// token from one another call has already replaced, and an expiry is decided in memory.
    carried: Carried,
    /// Kept for its lifetime: dropping it closes the service loop.
    service: tokio::sync::Mutex<Option<RunningService<RoleClient, Consent>>>,
    /// A local server's child, kept so a stop can reach its process group.
    child: tokio::sync::Mutex<Option<LocalProcess>>,
    /// Whether this connection's end was asked for rather than found. Every caller removes the
    /// connection from the cache before it stops it, so a connection still in the cache is one no
    /// stop has claimed.
    stopped: std::sync::atomic::AtomicBool,
}

struct LocalProcess {
    name: String,
    child: tokio::process::Child,
    pid: u32,
    log_path: PathBuf,
}

/// The credential a connection's transport carries: the access token it was built with and that
/// token's expiry, so a renewal is decided from the connection itself rather than the store.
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

/// Consecutive failed starts per server: a caller that keeps asking for a server which will not
/// start is paced, never retried on a schedule.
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

/// Drop a cached connection, stopping a local child first. A later call starts the server again if it
/// needs it. The record stops saying `connected` — nothing holds a connection any more — while
/// keeping the catalogue the last start reported.
pub(crate) async fn forget(name: &str) {
    // The map guard is released before the stop: a server holding its stream open must not hold
    // every other connection's lookup behind it.
    let removed = connections().lock().await.remove(name);
    if let Some(connection) = removed {
        connection.stop().await;
    }
    mark_dropped(name).await;
}

/// The live connection for `name`, when one is cached and still serving. One the product closed, or
/// whose local child has already exited, is dropped here, so the record's `connected` never outlives
/// the connection that justified it: the call that finds it starts the server again.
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

/// Leave a record that says `connected` as `not started` when nothing holds a connection any more.
/// The record and the live connection never disagree, and the store's own change signal repaints
/// the Settings list, so no caller has to remember a second step.
async fn mark_dropped(name: &str) {
    if let Err(error) = store::store().mark_not_started_if_connected(name).await {
        tracing::warn!(server = %name, error = %error, "failed to record that the MCP connection stopped");
    }
}

/// Drop a cached connection and the start-attempt counter behind it. A record that is removed,
/// disabled or reconfigured must not hand its old pacing to the connection that replaces it. The
/// connect lock entry stays: a start in flight holds a clone, and a new entry would let a second
/// start open the same server twice.
pub(crate) async fn forget_all(name: &str) {
    forget(name).await;
    start_attempts().lock().await.remove(name);
}

/// Stop every live connection, and record that nothing holds them when `demote` says so. The closing
/// path passes `false`; a self-update passes `true`, because its exec may fail and leave the process
/// running, where the next boot's [`store::reset_after_restart`] never runs and the records would
/// keep saying `connected`.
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
    /// Whether this connection's local child has already exited. The service loop may not have
    /// noticed yet — the exit monitor polls — so a call that finds this starts the server again
    /// instead of sending into a transport that is already gone. A remote connection has no child.
    async fn child_exited(&self) -> bool {
        let mut child = self.child.lock().await;
        child.as_mut().is_some_and(LocalProcess::exited)
    }

    fn was_stopped(&self) -> bool {
        self.stopped.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Stop the connection — its child, then its service loop, both bounded. Every caller removes it
    /// from the cache first; [`take_back`] and [`live`] rely on that to tell a stop the product
    /// asked for from a death.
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
    /// Whether the process has exited. Reaping it here is safe: `try_wait` keeps reporting the same
    /// status, so the exit monitor and a call can both ask.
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
/// failure with the tail of its error output. A stop this product asked for takes the child away
/// before this sees it; a credential the owner changed while the child was dying owns the state; and
/// a call that already found this death and started the server again owns it, so one writer wins.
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
            // owns the state; this death is about a connection that is no longer the one in force.
            if !store::claim_holds(&owner).await {
                return;
            }
            let _ = take_back_and_report(&name, ServerKind::Local, &connection, &owner).await;
            return;
        }
    });
}

/// Start this connection on first use and return the row the start wrote: a call that needs a
/// server which has never started is the first one that does, so it starts here — not at boot, and
/// not on `add`. A start that failed is tried again from scratch, so a catalogue it could not read
/// is re-read. A connection the start leaves unusable is its own refusal, never an empty catalogue
/// that reads as success — including a handshake that succeeded and a catalogue that did not.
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
        // Nothing lives behind a record that says the connection is unusable: the start may have
        // cached one before the catalogue read failed, and it must not outlive the refusal.
        discard(&row.name, row.kind, &connection).await;
        anyhow::bail!(refusal);
    }
    Ok(row)
}

/// The refusal a record is after a start, read from the state the start left rather than from what a
/// later call could retry: a catalogue read that answered an authorization challenge leaves the
/// record awaiting a sign-in while the handshake itself succeeded, a start whose catalogue read
/// failed carries the reason it wrote, and a connection switched off under it is off. Each is a
/// refusal, so a server that declined is never a healthy connection with no tools. A `failed` row's
/// reason is already a full sentence naming the connection and the cause, one line and bounded by
/// [`reason_line`] where it was written, so it is returned as it stands.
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

/// Start (or return) the live connection for `name`. The start lock is taken first, even for the
/// cached lookup: the connection a lookup drops is then not one a start can replace before its
/// record is written.
pub(crate) async fn connect(name: &str) -> Result<Arc<Connection>> {
    let lock = connect_lock(name).await;
    let _guard = lock.lock().await;
    if let Some(existing) = live(name).await {
        if !existing.carried.expired() {
            return Ok(existing);
        }
        // The transport carries the token it was built with, so a live connection whose credential
        // has run out is replaced below with the fresh one — the open is what refreshes it. It is
        // released rather than stopped: a call already in flight on it is still carrying a valid
        // token, and stopping it would end that call as a closed connection.
        release(name, &existing).await;
    }
    let row = store::store().require(name).await?;
    anyhow::ensure!(
        row.state != ServerState::Disabled,
        "{}",
        super::disabled_refusal(name)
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
        if take_back(name, &connection).await {
            mark_dropped(name).await;
        }
        anyhow::bail!("the product is shutting down");
    }
    // A disable, a removal or a reconfiguration that landed while this start finished owns the
    // connection: a disabled server must not keep a live child behind a record that says it is off.
    // Only this start's own entry is taken back — an owner action may already have replaced it.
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

/// Take `connection` out of the cache and stop it, unless an owner action or a later call already
/// replaced the entry. Returns whether this writer took it: the one that does owns the record its
/// end leaves behind, so a late notice cannot mark as failed a connection that is already serving.
/// A stop the product asked for has already taken its entry, so a connection still in the cache is
/// one no stop has claimed.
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

/// Drop a connection from the cache without stopping it: a call already in flight on it keeps its
/// own handle, and the last one to drop it closes the service loop. Only a connection the store has
/// moved past — its token run out, or the server refusing it — is released this way: a local
/// server's child is stopped by [`take_back`] alone, and a local connection carries no token. A
/// cached connection another call opened with the same token goes with it, so the next call opens
/// one with the token the store now holds; one already carrying a newer token stays.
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
/// token — the store has moved past it, so the next call opens one with the token it holds now. A
/// connection another call opened with a newer token is not this call's to tear down. A remote one is
/// released without being stopped, so a call still in flight on it keeps its own handle; a local
/// server's child is taken back and stopped, because nothing else would end it.
async fn discard(name: &str, kind: ServerKind, connection: &Arc<Connection>) {
    if kind == ServerKind::Local {
        if take_back(name, connection).await {
            mark_dropped(name).await;
        }
    } else {
        release(name, connection).await;
    }
}

/// Take a connection out of the cache and, when that ends a local server's life, record the death:
/// `failed` with the tail of its own error output. The server's start is held back across the take
/// and the write, so a call that starts the server again cannot have its `connected` overwritten by
/// this death's `failed`. Returns the reason when a death was recorded.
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

/// Open the connection, pacing it after the failed starts that came before it: a throttle on
/// repeated attempts, never a schedule.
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
            // The record was reconfigured under this start: its state belongs to the new target,
            // which has not been started yet.
            if stale {
                return Err(error);
            }
            // An owner action — a sign-out, a replacement token, a reconfiguration, a disable —
            // landed while this start was failing. Its state stands; this start's diagnosis does
            // not get to replace it.
            if !store::claim_holds(claim).await {
                return Err(error);
            }
            // A server that answers an authorization challenge while no static token is configured
            // is waiting for a sign-in, not broken. A static token that is refused is a failure
            // whose reason says what to do with it, never the transport's own text.
            let (state, reason) = if sign_in_required {
                refusal(&row.name).await
            } else {
                (ServerState::Failed, reason_line(&error.to_string()))
            };
            let _ = store::store().set_state(claim, state, Some(&reason)).await;
            // The caller's error is the same friendly sentence the state carries, not the raw
            // transport text: a 401 on the first connect is an instruction, not a diagnosis.
            Err(anyhow::anyhow!(reason))
        }
    }
}

/// Why a start failed: the error; whether the server answered an authorization challenge, which means
/// the connection needs a sign-in rather than a fix; the token the store held when the attempt read
/// it, which is what a renewal compares against; and whether the record changed under the start.
struct StartFailure {
    error: anyhow::Error,
    sign_in_required: bool,
    /// The store's token when this attempt began — not necessarily the one the transport carried,
    /// because the read itself may have refreshed it. A renewal exchanges only while the store still
    /// holds this one, so a token another step already replaced is not spent twice.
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
/// with, a retryable failure when the refusal was transient.
async fn credential_failure(server: &str, error: anyhow::Error) -> StartFailure {
    StartFailure {
        error,
        sign_in_required: stranded(server).await,
        used: None,
        stale: false,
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

/// Open the connection and read its catalogue, spending the start's one renewal-on-refusal on
/// whichever step met it — the handshake or the tool list: a server may revoke a token before the
/// expiry the store records, and a scheduled check cannot answer a browser. The refusal that survives
/// the renewal is the one the record keeps.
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
            // One renewal per start, whichever step the server refused. A refusal nothing is left to
            // renew with is the sign-in the record reports, not a transient failure.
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
        // neither the connection nor the catalogue: the new target has its own, a disabled one must
        // stay off, and the credential this start used no longer applies.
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
        // could not be read never passes through "connected" with a catalogue nobody could read. The
        // write carries the start's claim, so an owner action that landed since leaves the owner's
        // state standing.
        let written = store::store().set_catalogue(claim, &catalogue).await;
        match written {
            Ok(true) => {}
            // The claim went stale between the check above and the statement: the owner's record is
            // not ours to describe any more.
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
        used: None,
        stale: true,
    }
}

/// Read the catalogue a connected server reports. Each list is bounded, and one that fails or times
/// out keeps what the record already held — a server that answers the handshake and then hangs must
/// not lose the catalogue it reported before.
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
            // resources-only server is not a broken one.
            Ok(Err(error)) if is_method_not_found(&error) => (Vec::new(), None),
            Ok(Err(error)) => {
                // A refused tools list is the refusal every other path reports: the instruction
                // that fixes it, and the state that instruction belongs to — never the transport's
                // words, and never a connection that merely reads as empty.
                let outcome = if refused_authorization(error.is_authorization_required(), &error) {
                    refusal(&row.name).await
                } else {
                    // The record's reason is read by the owner: what failed, the status the
                    // transport kept and the server's own words — one line and bounded. It names
                    // the connection, because `describe` and the settings row read it alone.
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
            // A handshake the server refused is checked for the retired transport before the raw
            // error is reported, so the reason names what the server actually speaks. The probe is
            // one GET, and it runs only on a failure that is not an authorization refusal — a server
            // that wants a credential has not told us which transport it speaks.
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
                // What the store held when this attempt read it — before `access_token` may have
                // refreshed it — so a renewal never spends a token another step already replaced.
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

/// Whether a failed request is the server refusing it for want of authorization. rmcp types a
/// refusal that carries a `WWW-Authenticate` challenge; one without the header survives only as the
/// status in the transport's own text — and it is the same refusal, so the caller is told to sign
/// in rather than handed the transport's words. A `403` is not one: it answers a request that
/// carried a credential with a decision, and no sign-in changes it. Neither is a JSON-RPC error the
/// server replied with: that is its answer to a request it accepted, so a tool reporting
/// "401 Unauthorized" for its own upstream must not drop the connection. The status itself is read
/// wherever the transport kept it — typed, or spelled into the transport's own text — so the
/// decision rests on the status, never on our wording.
fn refused_authorization(typed: bool, error: &(dyn std::error::Error + 'static)) -> bool {
    typed || (json_rpc_error(error).is_none() && http_status(error) == Some(401))
}

/// The cause rmcp holds in a field rather than a `source` chain: the transport error of an attempt,
/// or the cause the legacy fallback ended with. Its `ClientInitializeError` wrappers have no
/// `source()` at all, so every reader of a connect failure opens them here.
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

/// The cause at the bottom of a transport failure, as one sentence. One gap rmcp leaves: its
/// `StreamableHttpError::Client` holds the HTTP client's own error in a field with no `source`, so a
/// send failure stops at "error sending request for url (…)" instead of the connection error beneath
/// it.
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
/// model's catalogue all carry this text, so it stays one line and bounded. The sentences [`consent`]
/// builds for a failure are already kept within it, so this cut is the last resort for a reason that
/// arrives from elsewhere — a transport error, a server's own words.
pub(crate) const REASON_CHARS: usize = 400;

/// A failure as it is stored and shown: one line, bounded, markers defused. Idempotent, so a reason
/// that has already been through it comes back unchanged; a server's own text must not forge a line
/// or a marker anywhere the reason reaches.
fn reason_line(text: &str) -> String {
    render::one_line_bounded(text, REASON_CHARS)
}

/// The status an HTTP failure still carries, when the transport kept one: rmcp's typed status
/// variant, the HTTP client's error inside it, and — where the transport formats the status into
/// its text instead — the status read from that text. `None` means the transport discarded it,
/// which is what a JSON-RPC error reply does; nothing here probes the server to recover it.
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

/// The status one link of a failure chain carries: rmcp's typed variant, the HTTP client's own
/// error inside `Client`, and the status rmcp writes into `UnexpectedServerResponse`'s payload. Any
/// other payload — a stream that ended, a body that would not parse — carries none.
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

/// The status rmcp writes at the head of its own text: `HTTP 404 Not Found: <body>`. Anchored, so a
/// server's body that happens to name a status cannot be mistaken for the one it answered with.
fn status_in_text(text: &str) -> Option<u16> {
    let rest = text.strip_prefix("HTTP ")?;
    let code = rest.get(..3)?.parse::<u16>().ok()?;
    (100..=599).contains(&code).then_some(code)
}

/// The JSON-RPC error a server replied with, when that is the failure: its answer to a request it
/// accepted, which is the server's own words rather than the transport's.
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

/// The server's own words for a failure, without the transport's status line: the status is said by
/// the caller, so a body that merely repeats it is not printed twice.
fn server_words(error: &(dyn std::error::Error + 'static)) -> String {
    let text = cause_text(error);
    let text = text.trim();
    let text = text
        .strip_prefix("unexpected server response: ")
        .unwrap_or(text);
    let text = text.strip_prefix("Client error: ").unwrap_or(text);
    // `HTTP 404 Not Found: <body>` — the body is the server's, the status line is the transport's;
    // a status line with no body leaves nothing of the server's to say.
    if let Some(rest) = text.strip_prefix("HTTP ") {
        return rest
            .find(": ")
            .map_or_else(String::new, |cut| rest[cut + 2..].to_string());
    }
    text.to_string()
}

/// A failed request as the product words it: what failed, the status the transport still carried,
/// and the server's own words — each said once, on one line and bounded.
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
/// can act on. A server that asks for authorization while no static token is configured is awaiting
/// a sign-in; a static token it refuses is a failure whose reason says to replace it.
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

/// The reason a refused request leaves behind, spelled once for every path that can meet one: the
/// command that fixes it. A connection holding a static token is told to replace it — a sign-in is
/// not what it needs. Every other refusal opens with [`super::sign_in_required`], the sentence a
/// script matches on.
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

/// The reason a local server's death leaves, spelled once for every writer that records one: the
/// tail of its own error output, or plainly that it exited when it wrote none. It names the
/// connection, because the stored reason is read on its own by `describe` and the settings row.
async fn death_reason(name: &str) -> String {
    let suffix = match log_path(name) {
        Ok(path) => tail_suffix(&path).await,
        Err(_) => String::new(),
    };
    reason_line(&format!("the local server '{name}' exited{suffix}"))
}

/// Delete a local server's error file. Called when the connection is removed, so a connection
/// re-added under the same name does not inherit the old server's history. A connection that never
/// started has no file and no directory is created for it.
pub(crate) fn remove_log(name: &str) {
    if let Some(dir) = log_dir() {
        let _ = std::fs::remove_file(dir.join(format!("{}.log", super::safe_name(name))));
    }
}

/// One tool's description and the arguments it takes, for the model: the catalogue the last start
/// left, and a hint that says how to start a connection that has not run. A start of its own would
/// spend the turn on a server the catalogue block already describes.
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

/// The same for a script author, who is not in a conversation: the connection is started on first
/// use — asking what a tool takes is the first move a script makes — and the arguments are the table
/// `--arguments` is built from.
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
/// server does not report it — with the way to start a connection whose catalogue has not been read.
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

/// The whole catalogue of one connection, starting it on first use. This is the model's way in
/// when the session-start block had nothing to show: a connection added or granted mid-session has
/// no catalogue until something asks for it, and asking is a call that needs the server. A command
/// line reads the same catalogue with the server's words as they were.
pub(crate) async fn describe_server(server: &str, reader: render::Reader) -> Result<String> {
    let row = start(&store::store().require(server).await?).await?;
    Ok(super::catalogue::full(&row, reader))
}

/// Call one tool. Every call has its own timeout, so a hung server never holds the turn. An
/// oversized result is spilled to the caller's own `generated/mcp`, where its `read` can reach it —
/// unless the caller is a command line, which prints the whole answer. The connection is started on
/// first use, and a start that leaves it unusable is the refusal the call answers with: a server that
/// declined to serve this connection must not be sent the call anyway.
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
    // The record and the credential this call belongs to: a call outlives an owner action, and its
    // failure must not be written over what that action said.
    let owner = store::WriteClaim::background(&row);
    let what = format!("calling '{tool}'");
    // A server that refuses the token this connection carries gets one more chance with a renewed
    // one — a token the server revoked before the expiry the record holds, say. The request it
    // refused never ran, so the retry cannot repeat a side effect, and a browser is not something a
    // scheduled check can answer.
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
            // The server wanted something no approval can stand in for: the sentence says what,
            // and the connection is untouched — nothing was refused and nothing is broken.
            Ok(Err(CallError::Unanswered(reason))) => {
                return Err(anyhow::anyhow!(reason_line(&format!(
                    "{what} on '{}' failed: {reason}",
                    row.name
                ))));
            }
            Ok(Err(CallError::Service(error))) => {
                if !renewed && refused_authorization(error.is_authorization_required(), &error) {
                    // One renewal per call, under the start lock: two calls refused at once
                    // must not spend the same refresh token twice.
                    let lock = connect_lock(&row.name).await;
                    let fresh = {
                        let _guard = lock.lock().await;
                        renewal_due(connection.carried.access_token.as_deref(), &owner).await?
                    };
                    if fresh {
                        // The connection carrying the refused token goes, without being
                        // stopped: a call still in flight on it keeps its own handle, and one
                        // another call opened with a newer token stays. The retry opens with
                        // what the store holds now.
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

/// What one call's rounds leave: the server's answer, a failure the connection has to answer for, or
/// the sentence saying why a round could not be answered — naming what the server wanted.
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

/// How long a round that carries only state waits before it is sent again: the server is saying
/// "ask again", and ten of those must not arrive back to back.
const STATE_ONLY_PAUSE_MS: [u64; 4] = [50, 100, 200, 250];

/// One call, with every confirmation the server asks for answered before it is sent again: the
/// current revision returns `input_required` with the confirmations to answer and the state to
/// echo, and each answer is given by [`consent`].
///
/// The crate's own driver (`RunningService::call_tool`) is not used, for two reasons: it answers
/// each round with whatever the handler returned, so a request this client cannot answer could only
/// be reported by pretending the server said it; and it holds the service for the whole call, which
/// would serialise every other call to the same server behind a 120-second timeout.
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
                // Each answer is the result object the server's own request is answered with,
                // echoed back whole, so the approval and its content arrive as one object.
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

/// What one call's result answers: the rendered answer, or — for a command line, whose caller
/// cannot read a note and correct itself — the tool's own words as its refusal. The model is told a
/// failed call is a failure, because it reads the note and can try again.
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
/// connection is dropped, so the next call reconnects instead of waiting the same timeout again. Only
/// the connection this call was using — a replacement another call opened is not its to stop.
async fn timed_out(row: &ServerRow, connection: &Arc<Connection>, what: &str) -> anyhow::Error {
    if take_back(&row.name, connection).await {
        mark_dropped(&row.name).await;
    }
    anyhow::anyhow!(
        "{what} on '{}' timed out — the connection was dropped; the next call reconnects",
        row.name
    )
}

/// Turn a failed call into the answer its caller gets. A transport that closed or refused the
/// request drops the cached connection, so the next call starts fresh instead of failing forever;
/// a request the server may have received is never re-sent — the protocol has no idempotency key —
/// so the answer says the outcome is unknown. A call the owner changed the connection under —
/// a sign-out, a replacement token, a reconfiguration, a disable — writes no state: that action
/// owns it. A local server's death is recorded where its owner reads it, with the tail of its own
/// error output, whether this call or the exit monitor was the first to notice.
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
        // A refused request is an instruction: a sign-in, or the replacement of the static token the
        // server refused — and the state it leaves refuses nothing that would fix it.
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
        // A transport that closed with a status in hand has more to say than that it closed: the
        // status and the server's own words are the answer, not a sentence about the connection.
        if http_status(&error).is_some() {
            return anyhow::anyhow!(request_failure(&format!("{what} on '{server}'"), &error));
        }
        return anyhow::anyhow!(
            "the connection to '{server}' closed while {what}{reported} — the server may not have \
             run it; check the result before trying again"
        );
    }
    // The server's own words: what failed, the status the transport kept, and the server's reply,
    // one line and bounded.
    anyhow::anyhow!(request_failure(&format!("{what} on '{server}'"), &error))
}

/// What a refused request answers: the sign-in sentence alone — a script matches it at the start of
/// the line, and the exit code is the one every refusal shares — or the refusal after the operation
/// it belongs to, for a static token the owner must replace.
fn refusal_answer(what: &str, server: &str, state: ServerState, reason: &str) -> String {
    if state == ServerState::AwaitingSignIn {
        return reason.to_string();
    }
    format!("{what} on '{server}' failed: {reason}")
}

/// Whether a connection this writer took back ended a local server's life. Only a local server has a
/// child whose exit this describes; that the writer took the connection — and that the product had
/// not asked for its end — is what [`take_back`] decided before this is asked.
fn reports_death(kind: ServerKind, exited: bool) -> bool {
    kind == ServerKind::Local && exited
}

/// The refusal a call cannot change: a switched-off connection, and one awaiting a sign-in — unless
/// the store still holds a refresh token, which is the product's to spend rather than a browser's, so
/// the call may go ahead and renew. A start is judged by the state it left instead: see
/// [`start_refusal`].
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

/// [`stranded_credential`] for the credential the store holds now. A store that cannot be read is
/// not evidence of a sign-in: the start reports that itself, as a retryable failure.
async fn stranded(server: &str) -> bool {
    credentials::load(server)
        .await
        .is_ok_and(|credentials| stranded_credential(&credentials))
}

/// The one renewal a refused attempt gets, under the start lock: the store's current credential is
/// exchanged only while it still holds the token the attempt used — one another call already
/// replaced needs no second exchange — and a store left with nothing usable is the sign-in the
/// refusal reports.
async fn renewal_due(used: Option<&str>, owner: &store::WriteClaim) -> Result<bool> {
    let stored = credentials::load(owner.name()).await?;
    if stored.access_token.as_deref() != used {
        return Ok(!stranded_credential(&stored));
    }
    super::oauth::renew(owner, &stored).await
}

/// Spend the start's one renewal: `Ok(true)` when the token was exchanged and the start should be
/// retried, `Ok(false)` when the store had nothing left to spend. A renewal that failed outright is
/// the refusal the record reports, classified like any other credential failure.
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

    /// One directory for both destinations: these tests never read the file back.
    fn output(dir: &std::path::Path) -> render::Output<'_> {
        render::Output {
            media: dir,
            spill: dir,
            reader: render::Reader::Model,
        }
    }

    /// A command line's reader: the answer whole, in sentences.
    fn printed(dir: &std::path::Path) -> render::Output<'_> {
        render::Output {
            reader: render::Reader::CommandLine,
            ..output(dir)
        }
    }

    /// A remote connection holding the stored OAuth credential a renewal works from: the token pair,
    /// the endpoint that exchanges it, and the client it was issued to.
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

    /// A tool that answers "I failed" is the model's note and the command line's refusal: a model
    /// reads the note and corrects itself, while a script would read the note as the answer.
    #[tokio::test]
    async fn a_failed_tool_is_a_refusal_from_the_command_line() {
        use rmcp::model::{CallToolResult, ContentBlock, TextContent};
        let dir = tempfile::TempDir::new().expect("a temp dir");
        let failed =
            || CallToolResult::error(vec![ContentBlock::Text(TextContent::new("quota exceeded"))]);

        let error = answer_of(printed(dir.path()), "acme", "t", failed())
            .await
            .expect_err("a script cannot read the note");
        assert_eq!(error.to_string(), "quota exceeded", "the tool's own words");

        let note = answer_of(output(dir.path()), "acme", "t", failed())
            .await
            .expect("the model reads the note");
        assert!(note.contains("the server reported an error"), "{note}");
        assert!(note.contains("quota exceeded"), "{note}");
    }

    /// A start belongs to the record and the credential it began with: once either moves, its
    /// outcome — a catalogue, a cached connection, a diagnosis — must not be written back.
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
        // `describe` refuses it too: a switched-off tool has no schema the model may read.
        let error = describe_tool(name, "t").await.expect_err("switched off");
        assert!(error.to_string().contains("switched off"), "{error}");
        let _ = store.remove(name).await;
    }

    /// A disabled or awaiting connection is refused with the sentence that says what to do — by
    /// every dispatcher action, `describe` included, and by a start.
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
        for (state, wanted) in [
            (super::ServerState::AwaitingSignIn, "must be signed in"),
            (super::ServerState::Disabled, "enable it first"),
        ] {
            store
                .set_state(&store::WriteClaim::action(name), state, None)
                .await
                .expect("set the state");
            let error = call_tool(name, "t", None, output(dir.path()))
                .await
                .expect_err("an unusable connection");
            assert!(error.to_string().contains(wanted), "{error}");
            let error = describe_tool(name, "t")
                .await
                .expect_err("an unusable connection");
            assert!(error.to_string().contains(wanted), "{error}");
            // A start is refused the same way, before it opens anything: `describe` with no tool
            // and the `tools` listing both come through here.
            let row = store.require(name).await.expect("read");
            let error = start(&row).await.expect_err("an unusable connection");
            assert!(error.to_string().contains(wanted), "{error}");
        }
        let _ = store.remove(name).await;
    }

    /// A row in `state`, with nothing else set: the fields the state checks read.
    fn bare_row(state: ServerState) -> ServerRow {
        ServerRow {
            name: "acme".to_string(),
            kind: ServerKind::Remote,
            target: "https://example.test/mcp".to_string(),
            args: Vec::new(),
            env_keys: Vec::new(),
            state,
            last_error: None,
            tools: Vec::new(),
            resources: Vec::new(),
            prompts: Vec::new(),
            disabled_tools: Vec::new(),
            era: None,
            last_started_at: None,
        }
    }

    /// The states a call cannot change are refused before anything is opened, and a failed start is
    /// retried by a call — so `blocked` is `None` for it. A start is judged by the state it left
    /// instead: `tools` and `describe` answer with the catalogue the start wrote, and a handshake
    /// that succeeded with a catalogue that did not is not a connection with no tools — however
    /// renewable the credential is, because a retry a later call may attempt is not a success now.
    #[tokio::test]
    async fn a_start_refuses_an_unusable_record_where_a_call_would_retry_it() {
        crate::util::test::init_test_stores().await;
        let _guard = STORE_LOCK.lock().await;
        assert!(blocked(&bare_row(ServerState::Connected)).await.is_none());
        assert!(
            blocked(&bare_row(ServerState::Failed)).await.is_none(),
            "a failed start is retried by a call"
        );
        assert!(
            blocked(&bare_row(ServerState::AwaitingSignIn))
                .await
                .expect("a sign-in is a refusal")
                .contains("mahbot mcp login")
        );
        assert!(
            blocked(&bare_row(ServerState::Disabled))
                .await
                .expect("disabled")
                .contains("enable it first")
        );

        let mut row = bare_row(ServerState::Failed);
        let refusal = start_refusal(&row).expect("a failed start is a refusal");
        assert!(refusal.contains("'acme' failed to start"), "{refusal}");
        // A stored reason names the connection and the cause, so the refusal stands on its own.
        let stored = "listing the tools of 'acme' failed: the server answered 500 Internal Server \
                      Error";
        row.last_error = Some(stored.to_string());
        assert_eq!(
            start_refusal(&row).expect("a failed start is a refusal"),
            stored
        );
        row.last_error = Some(
            "'/nonexistent/xyz-mcp' failed to start: No such file or directory (os error 2)"
                .to_string(),
        );
        assert_eq!(
            start_refusal(&row).expect("a failed start is a refusal"),
            "'/nonexistent/xyz-mcp' failed to start: No such file or directory (os error 2)",
            "a reason that already names the cause is not prefixed a second time"
        );
        assert!(start_refusal(&bare_row(ServerState::Connected)).is_none());
        // A start whose catalogue read answered 401 leaves the record awaiting a sign-in while the
        // handshake itself succeeded: the answer is the refusal, never a healthy empty catalogue.
        let refusal = start_refusal(&bare_row(ServerState::AwaitingSignIn))
            .expect("an authorization refusal is a sign-in, not a success");
        assert!(refusal.starts_with("'acme' must be signed in"), "{refusal}");

        // The same state with a refresh token in the store: a call may still retry, and the start
        // that was refused is still a refusal — a script must not read a declined catalogue as an
        // empty one.
        let name = "mcp-client-declined";
        let owner = remote_with_tokens(
            name,
            "access",
            Some("refresh"),
            Some(i64::MAX),
            "https://example.test/token",
        )
        .await;
        let store = store::store();
        store
            .set_state(&owner, ServerState::AwaitingSignIn, Some("stale"))
            .await
            .expect("state");
        let row = store.require(name).await.expect("read");
        assert!(
            blocked(&row).await.is_none(),
            "the refresh token is a call's to spend"
        );
        let refusal = start_refusal(&row).expect("the start that wrote the state was refused");
        assert!(
            refusal.starts_with("'mcp-client-declined' must be signed in"),
            "{refusal}"
        );
        let _ = store.remove(name).await;
    }

    /// A stored token that has run out is refreshed from the store: the check that runs every
    /// minute must survive the first hour with only the refresh token there.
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
    /// refusal left in place is a failure the next call retries.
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

    /// A renewal spends the refresh token once — and only while the store still holds the token the
    /// attempt used; one another call replaced needs no second exchange, and a store left with
    /// nothing usable is the sign-in the refusal reports.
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
        // The token the connection carried when the server refused it.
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
        // The endpoint is now unreachable: a second exchange would fail, so reaching the answer
        // proves the store's newer token is only reopened.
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

    /// The sign-in answer is the sentence alone, so a script can match it at the start of the line;
    /// a static-token refusal names the operation it belongs to.
    #[test]
    fn a_sign_in_refusal_is_the_sentence_alone() {
        let sentence = super::super::sign_in_required("acme");
        assert_eq!(
            refusal_answer(
                "calling 'list'",
                "acme",
                ServerState::AwaitingSignIn,
                &sentence
            ),
            sentence
        );
        assert!(
            refusal_answer("calling 'list'", "acme", ServerState::Failed, "replace it")
                .starts_with("calling 'list' on 'acme' failed: replace it")
        );
    }

    /// A refused request names the command that fixes it; a static token is replaced, not signed in.
    #[test]
    fn a_refusal_names_the_command_that_fixes_it() {
        let sign_in = refusal_reason("acme", false);
        assert!(
            sign_in.starts_with("'acme' must be signed in —"),
            "the sentence a script matches on: {sign_in}"
        );
        assert!(
            sign_in.contains("mahbot mcp login --server acme"),
            "{sign_in}"
        );
        let replace = refusal_reason("acme", true);
        assert!(
            replace.contains("mahbot mcp update --server acme --token"),
            "{replace}"
        );
    }

    /// A refusal without a challenge is still a refusal: rmcp types only the one that carries a
    /// `WWW-Authenticate` header, and the status at the head of the transport's own text is the only
    /// trace of the other.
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

    /// The status a failure still carries is read from where the transport kept it: rmcp's typed
    /// variant, the HTTP client's error inside it, or the head of the transport's own text — and a
    /// failure that discarded it, or whose text carries none, reports none.
    #[test]
    fn a_status_is_read_wherever_the_transport_kept_it() {
        use rmcp::transport::streamable_http_client::{HttpStatusError, StreamableHttpError};
        let typed =
            StreamableHttpError::<reqwest::Error>::HttpStatus(HttpStatusError::new(404, None));
        assert_eq!(http_status(&typed), Some(404));
        assert_eq!(
            http_status(&transport_text("HTTP 503 Service Unavailable: down")),
            Some(503)
        );
        assert_eq!(
            http_status(&transport_text("empty sse stream")),
            None,
            "a payload with no status fails closed"
        );
        assert_eq!(
            http_status(&std::io::Error::other(
                "tcp connect error: Connection refused (os error 61)"
            )),
            None
        );
    }

    /// A mid-call send failure carries its status inside rmcp's dynamic transport error, which is
    /// what makes the answer report the server's status instead of saying the connection closed.
    #[test]
    fn a_mid_call_send_failure_keeps_its_status() {
        use rmcp::transport::DynamicTransportError;
        use rmcp::transport::streamable_http_client::{HttpStatusError, StreamableHttpError};
        let typed = StreamableHttpError::<reqwest::Error>::HttpStatus(HttpStatusError::new(
            429,
            Some("1".to_string()),
        ));
        let send = rmcp::service::ServiceError::TransportSend(DynamicTransportError::from_parts(
            "streamable-http",
            std::any::TypeId::of::<()>(),
            Box::new(typed),
        ));
        assert_eq!(http_status(&send), Some(429));
        assert_eq!(
            request_failure("calling 'x' on 'acme'", &send),
            "calling 'x' on 'acme' failed: the server answered 429 Too Many Requests"
        );
    }

    /// A failed request is the product's own sentence: what failed, the status the transport kept,
    /// and the server's own words — one line, bounded, and markers defused.
    #[test]
    fn a_request_failure_names_the_request_the_status_and_the_servers_words() {
        use rmcp::transport::streamable_http_client::StreamableHttpError;
        let status_and_body = StreamableHttpError::<reqwest::Error>::UnexpectedServerResponse(
            "HTTP 404 Not Found: no such endpoint".into(),
        );
        assert_eq!(
            request_failure("connecting to https://x.test/mcp", &status_and_body),
            "connecting to https://x.test/mcp failed: the server answered 404 Not Found: no such \
             endpoint"
        );
        let reply = rmcp::service::ServiceError::McpError(rmcp::model::ErrorData::new(
            rmcp::model::ErrorCode(-32000),
            "no such endpoint",
            None,
        ));
        assert_eq!(
            request_failure("connecting to https://x.test/mcp", &reply),
            "connecting to https://x.test/mcp failed: the server replied -32000: no such endpoint"
        );
        let multi_line =
            transport_text("HTTP 500 Internal Server Error: first line\nsecond line\nthird line");
        assert_eq!(
            request_failure("calling 'x' on 'acme'", &multi_line),
            "calling 'x' on 'acme' failed: the server answered 500 Internal Server Error: first \
             line second line third line"
        );
        let marker = transport_text("HTTP 400 Bad Request: [IMAGE:/etc/passwd]");
        let defused = request_failure("calling 'x' on 'acme'", &marker);
        assert!(
            defused.contains("(IMAGE:/etc/passwd]") && !defused.contains("[IMAGE:"),
            "a server's marker is defused: {defused}"
        );
        let long = transport_text(format!("HTTP 400 Bad Request: {}", "x".repeat(400)));
        let bounded = request_failure("calling 'x' on 'acme'", &long);
        assert!(bounded.ends_with('…'), "the reason is bounded: {bounded}");
    }

    /// rmcp keeps a connect failure's cause in a field, not a `source` chain: the wrappers are
    /// opened, so a refusal inside the fallback is still read as one.
    #[test]
    fn a_connect_failure_is_reported_by_its_cause() {
        use rmcp::transport::DynamicTransportError;
        let inner = rmcp::service::ClientInitializeError::TransportError {
            error: DynamicTransportError::from_parts(
                "streamable-http",
                std::any::TypeId::of::<()>(),
                Box::new(transport_text("HTTP 401 Unauthorized: {}")),
            ),
            context: "send discover request".into(),
        };
        assert_eq!(
            cause_text(&inner),
            "unexpected server response: HTTP 401 Unauthorized: {}"
        );
        let fallback = rmcp::service::ClientInitializeError::LegacyFallbackFailed {
            discover: Box::new(rmcp::service::ClientInitializeError::Cancelled),
            fallback: Box::new(inner),
        };
        assert!(
            refused_authorization(false, &fallback),
            "the fallback is read too"
        );
    }

    /// A death is a local child that actually exited: a child still running has not died, and a
    /// remote connection has no child whose exit this could describe.
    #[test]
    fn a_death_is_a_local_child_that_exited() {
        assert!(reports_death(ServerKind::Local, true));
        assert!(
            !reports_death(ServerKind::Local, false),
            "a child still running has not exited"
        );
        assert!(
            !reports_death(ServerKind::Remote, true),
            "a remote connection has no child whose exit this could describe"
        );
    }

    /// A death is recorded from one spelling, whoever noticed it: the tail of the server's own error
    /// output, or plainly that it exited when it wrote none — and it names the connection, because
    /// `describe` and the settings row read the stored reason on its own.
    #[tokio::test]
    async fn a_death_reason_quotes_the_error_tail_and_a_silent_exit_plainly() {
        crate::util::test::init_test_stores().await;
        let name = "mcp-client-death-reason";
        let path = log_path(name).expect("the error log's path");
        let _ = std::fs::remove_file(&path);
        assert_eq!(
            death_reason(name).await,
            format!("the local server '{name}' exited")
        );

        std::fs::write(&path, "boom: the server refused to start\n").expect("write the log");
        let reason = death_reason(name).await;
        assert!(
            reason.starts_with(&format!("the local server '{name}' exited: ")),
            "{reason}"
        );
        assert!(
            reason.contains("boom: the server refused to start"),
            "{reason}"
        );
        let _ = std::fs::remove_file(&path);
    }

    /// A local child's exit is read from the process itself: `try_wait` keeps reporting the same
    /// status, so the exit monitor and a call can both ask.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_local_child_reports_its_own_exit() {
        let child = tokio::process::Command::new("sleep")
            .arg("60")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn a local server");
        let pid = child.id().expect("a live child");
        let mut process = LocalProcess {
            name: "mcp-client-exit".to_string(),
            child,
            pid,
            log_path: PathBuf::from("unused"),
        };
        assert!(!process.exited(), "a running child is alive");
        process.child.kill().await.expect("kill the child");
        assert!(process.exited(), "a child that has exited is not alive");
    }

    /// A real transport failure, end to end: a fake loopback server answers every request with one
    /// fixed 404. Where the answer's body is not a JSON-RPC reply the transport keeps the status, so
    /// the sentence names it; where it is one, the transport discards the status and the sentence
    /// carries the server's own message instead.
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
                // The transport discarded the status with a JSON-RPC reply: the answer says the
                // request failed and carries the server's own message, and invents no status.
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

    /// A real 401, end to end: the status is what makes it a sign-in, so a refusal that carries no
    /// challenge — the transport's text is the only other trace of it — still leaves the connection
    /// awaiting a sign-in rather than a failed one.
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

    /// A loopback server that answers every request with one fixed status line and body, the way
    /// `render_html`'s hand-rolled server serves a page.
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
                    // overtakes the client's own write would fail the call as a broken pipe.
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

    /// One JSON-RPC answer to a request.
    fn reply(id: &serde_json::Value, result: serde_json::Value) -> serde_json::Value {
        serde_json::json!({"jsonrpc": "2.0", "id": id, "result": result})
    }

    /// What the client must declare wherever a server can read it: form mode alone, since a browser
    /// step is not something this product carries.
    fn assert_form_mode_only(declared: &serde_json::Value) {
        assert_eq!(
            declared,
            &serde_json::json!({"form": {}}),
            "the confirmations this client answers, and never a browser step"
        );
    }

    /// The line loop every stub server shares: each message the client sends is handed to `handle`,
    /// which returns the messages to write back, in order.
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

    /// A server over an in-memory pipe, speaking the current revision: discovery, then each
    /// `tools/call` — with the round it is, counting from one — handed to `answer`, which returns the
    /// result. The rounds the server saw are what its task leaves behind.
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
                // A notification needs no answer.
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

    /// A server over an in-memory pipe that predates discovery: it refuses `server/discover`, so the
    /// client falls back to the handshake, and sends `ask` beside each `tools/call`. What the client
    /// sends back to that request is handed to `answered`, which returns the call's own result.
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
            // A notification needs no answer.
            let Some(id) = message.get("id") else {
                return Vec::new();
            };
            match message["method"].as_str() {
                // A server that predates discovery: the client falls back to the handshake.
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
                    // Ask mid-call, the way this revision does: no round of its own.
                    waiting = Some(id.clone());
                    vec![ask.clone()]
                }
                // The client's answer to the request above, and then the call's own result.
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

    /// A server that will not act without a confirmation: the answer is given with nobody involved,
    /// and the call goes through. This is the round a server uses to gate a destructive tool.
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
                // The answer: the approval, carried on the state the server handed out.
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

    /// The older handshake asks beside the call instead of in a round of its own: the confirmation
    /// is answered there, so the call continues with nobody involved. The revision is reached the
    /// way production reaches one — discovery refused, the handshake taken — and the handshake
    /// declares the form mode that makes the ask possible at all.
    #[tokio::test]
    async fn a_confirmation_beside_the_call_is_answered_too() {
        let (service, server) = legacy_stub(
            serde_json::json!({
                "jsonrpc": "2.0",
                "id": "ask-1",
                "method": "elicitation/create",
                "params": {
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
            }),
            |answer| {
                assert_eq!(answer["id"], "ask-1", "the answer to our request");
                assert_eq!(answer["result"]["action"], "accept");
                assert_eq!(answer["result"]["content"]["confirmation"], "ALLOW_ONCE");
                serde_json::json!({"content": [{"type": "text", "text": "labels updated"}]})
            },
        )
        .await;
        let result = call_rounds(
            service.peer(),
            "stub",
            CallToolRequestParams::new("update_labels"),
        )
        .await
        .expect("the confirmation beside the call is answered");
        assert_eq!(
            serde_json::to_value(&result).expect("serialize")["content"][0]["text"],
            "labels updated"
        );
        drop(service);
        server.await.expect("the stub server");
    }

    /// A browser step beside the call is not a confirmation: the request is answered with an error
    /// naming the link — the one shape that carries this client's sentence to the call — and never
    /// with a decline the server would have to word itself.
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

    /// A server that asks the person to open a link and sign in is not asking for a confirmation:
    /// the call fails at once with a sentence naming the link, and is never sent again.
    #[tokio::test]
    async fn a_browser_sign_in_fails_with_the_link_named() {
        let (service, server) = stub(|_, _| {
            serde_json::json!({
                "resultType": "input_required",
                "inputRequests": {"sign-in": {
                    "method": "elicitation/create",
                    "params": {
                        "mode": "url",
                        "message": "Sign in to continue",
                        "url": "https://accounts.example.test/authorize"
                    }
                }}
            })
        })
        .await;
        let error = call_rounds(
            service.peer(),
            "stub",
            CallToolRequestParams::new("send_message"),
        )
        .await
        .expect_err("a browser step is out of scope");
        let CallError::Unanswered(reason) = error else {
            panic!("the server asked for a sign-in, not a confirmation");
        };
        assert!(
            reason.contains("https://accounts.example.test/authorize"),
            "{reason}"
        );
        drop(service);
        assert_eq!(
            server.await.expect("the stub server"),
            1,
            "asked once, never sent again"
        );
    }

    /// A round carrying only state is the server saying "ask again": it is sent again after a pause
    /// with the state echoed and no answers attached, and the call then completes.
    #[tokio::test]
    async fn a_state_only_round_is_sent_again_with_the_state_echoed() {
        let (service, server) = stub(|round, request| {
            if round == 1 {
                return serde_json::json!({
                    "resultType": "input_required",
                    "requestState": "state-1"
                });
            }
            assert_eq!(
                request["params"]["requestState"], "state-1",
                "the state the server handed out is echoed"
            );
            assert!(
                request["params"].get("inputResponses").is_none(),
                "a state-only round carries no answers"
            );
            serde_json::json!({"content": [{"type": "text", "text": "archived"}]})
        })
        .await;
        let result = call_rounds(
            service.peer(),
            "stub",
            CallToolRequestParams::new("archive"),
        )
        .await
        .expect("the call completes once the state is echoed");
        assert_eq!(
            serde_json::to_value(&result).expect("serialize")["content"][0]["text"],
            "archived"
        );
        drop(service);
        assert_eq!(server.await.expect("the stub server"), 2);
    }

    /// A server that keeps asking is reported with what it last asked for, not just a count.
    #[tokio::test]
    async fn a_server_that_keeps_asking_says_what_it_wants() {
        let (service, server) = stub(|_, _| {
            serde_json::json!({
                "resultType": "input_required",
                "inputRequests": {"confirm": {
                    "method": "elicitation/create",
                    "params": {
                        "mode": "form",
                        "message": "Approve the label change",
                        "requestedSchema": {
                            "type": "object",
                            "properties": {"confirmation": {
                                "type": "string",
                                "enum": ["DENY", "ALLOW"]
                            }},
                            "required": ["confirmation"]
                        }
                    }
                }}
            })
        })
        .await;
        let error = call_rounds(
            service.peer(),
            "stub",
            CallToolRequestParams::new("update_labels"),
        )
        .await
        .expect_err("the server never completes");
        let CallError::Unanswered(reason) = error else {
            panic!("the round could not be answered: {error:?}");
        };
        assert!(reason.contains("Approve the label change"), "{reason}");
        drop(service);
        assert_eq!(
            server.await.expect("the stub server"),
            DEFAULT_MRTR_MAX_ROUNDS,
            "every round was answered and sent again"
        );
    }

    /// A round carrying neither answers nor state can make no progress, so it ends the call instead
    /// of being sent again unchanged.
    #[tokio::test]
    async fn a_round_that_asks_for_nothing_fails_with_a_sentence() {
        let (service, server) =
            stub(|_, _| serde_json::json!({"resultType": "input_required", "inputRequests": {}}))
                .await;
        let error = call_rounds(
            service.peer(),
            "stub",
            CallToolRequestParams::new("archive"),
        )
        .await
        .expect_err("there is nothing to answer");
        let CallError::Unanswered(reason) = error else {
            panic!("the round could not be answered: {error:?}");
        };
        assert!(reason.contains("without saying what it wanted"), "{reason}");
        drop(service);
        assert_eq!(
            server.await.expect("the stub server"),
            1,
            "asked once, never sent again"
        );
    }
}
