//! The peer engine: the long-lived listener, its beacon fetch and the per-peer runners.
//!
//! One supervisor task opens the library's `Machine` (fetching and pinning the beacon document
//! unless it is unreachable, when the machine still opens without a beacon so established direct
//! pairs keep working), runs `Machine::run`, and keeps one `Peer::run` per paired peer alive. A
//! listener failure is logged and re-opened; it never crashes the service. While no machine is
//! ready, operations that need the peer engine answer "peers unavailable"; reading stored peers,
//! descriptions and rights mirrors still works. A changed beacon address or a recovered beacon
//! rebuilds the machine without a service restart, deferred while a pairing attempt is in flight.

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use mahbot_peers::identity::Fingerprint;
use mahbot_peers::peer::{
    BeaconConfig, Binding, Deliveries, Floor, INVITATION_LIFETIME, Machine, MachineConfig,
    MessageProvider, NoFloor, Outcomes, Recovery, RightsConfig,
};
use serde::Deserialize;

use crate::db::Connection;
use crate::util::UnwrapPoison;

use super::Wake;
use super::addresses::local_declared_addresses;
use super::bridge::{PeerCallbacks, PeerStorage, PeersBridge, SystemMoment};
use super::rights::{self, MessagingRightState};
use super::store;

/// How long between supervisor inspections of the beacon address and listener health.
const TICK: Duration = Duration::from_secs(2);
/// How long to wait before re-opening a machine whose open failed or whose listener stopped.
const OPEN_RETRY: Duration = Duration::from_secs(30);
/// How long between beacon fetches while the machine runs without one.
const BEACON_RETRY: Duration = Duration::from_secs(60);
/// How long between per-peer runner reconciliations and a stopped runner's retry.
const RECONCILE_EVERY: Duration = Duration::from_secs(10);
/// How long between outbound-row retention sweeps.
const SWEEP_EVERY: Duration = Duration::from_secs(3600);
/// How long between retries of terminal outcomes still waiting for their owner notice.
const OUTCOME_DRAIN: Duration = Duration::from_secs(10);

static ENGINE: OnceLock<Arc<PeersEngine>> = OnceLock::new();

/// The dedicated thread and single-threaded runtime the library's futures run on: a synchronous
/// library callback blocks this thread while the storage bridge answers it, never the service's
/// executor. No product database future runs here: one holding the store's write lock while a
/// callback on this same thread waits for the storage bridge would deadlock the listener.
struct LibraryRuntime {
    handle: tokio::runtime::Handle,
    stop: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
}

impl LibraryRuntime {
    fn spawn() -> Result<Arc<Self>> {
        let (ready_tx, ready_rx) =
            std::sync::mpsc::sync_channel::<std::result::Result<tokio::runtime::Handle, String>>(1);
        let (stop_tx, stop_rx) = tokio::sync::oneshot::channel();
        std::thread::Builder::new()
            .name("mahbot-peers-net".to_string())
            .spawn(move || {
                let runtime = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(runtime) => runtime,
                    Err(error) => {
                        let _ = ready_tx.send(Err(error.to_string()));
                        return;
                    }
                };
                if ready_tx.send(Ok(runtime.handle().clone())).is_err() {
                    return;
                }
                runtime.block_on(async move {
                    let _ = stop_rx.await;
                });
            })
            .map_err(|error| anyhow!("starting the peers library runtime failed: {error}"))?;
        let handle = ready_rx
            .recv()
            .map_err(|_| anyhow!("the peers library runtime stopped while starting"))?
            .map_err(|error| anyhow!("the peers library runtime failed to start: {error}"))?;
        Ok(Arc::new(Self {
            handle,
            stop: Mutex::new(Some(stop_tx)),
        }))
    }

    fn handle(&self) -> &tokio::runtime::Handle {
        &self.handle
    }

    fn shutdown(&self) {
        if let Some(stop) = self.stop.lock().unwrap_poison().take() {
            let _ = stop.send(());
        }
    }
}

impl Drop for LibraryRuntime {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// The responder task watching one invitation token: a fresh invitation replaces it because a token
/// no responder watches could never be accepted.
pub(crate) struct ResponderSlot {
    token: String,
    handle: tokio::task::JoinHandle<()>,
    expires_at: Instant,
}

/// Releases an invitation token's reserve when its accept ceremony ends, however it ends.
pub(crate) struct InitiatingGuard {
    engine: Arc<PeersEngine>,
    token: String,
}

impl Drop for InitiatingGuard {
    fn drop(&mut self) {
        self.engine
            .initiating
            .lock()
            .unwrap_poison()
            .remove(&self.token);
    }
}

/// Stop the peer listener before the stores are checkpointed on shutdown.
pub(crate) fn shutdown_now() {
    if let Some(engine) = ENGINE.get() {
        engine.shutdown_now();
    }
}

/// The running engine, if the service has started it.
#[must_use]
pub(crate) fn global() -> Option<Arc<PeersEngine>> {
    ENGINE.get().cloned()
}

/// Start the peer service future (called from the service's background set). A failure to set up
/// the storage worker or library runtime is logged and leaves peer operations unavailable; it
/// never panics the boot.
pub(crate) fn start_service() -> impl std::future::Future<Output = ()> + Send + 'static {
    let engine = ENGINE.get().cloned().or_else(|| {
        let Some(store) = super::store::PEERS.get() else {
            tracing::error!("the peer listener cannot start: the peers store is not initialized");
            return None;
        };
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            tracing::error!("the peer listener cannot start outside a runtime");
            return None;
        };
        let Some(root) = crate::config::storage_root() else {
            tracing::error!("the peer listener cannot start: the storage root is unknown");
            return None;
        };
        let wake = Wake::production(handle.clone());
        let bridge = match PeersBridge::spawn(store.conn.clone(), root, wake.clone()) {
            Ok(bridge) => bridge,
            Err(error) => {
                tracing::error!(error = %error, "peer operations are unavailable");
                return None;
            }
        };
        let library = match LibraryRuntime::spawn() {
            Ok(library) => library,
            Err(error) => {
                tracing::error!(error = %error, "peer operations are unavailable");
                return None;
            }
        };
        let engine = Arc::new(PeersEngine::new(
            store.conn.clone(),
            bridge,
            handle,
            wake,
            library,
        ));
        let _ = ENGINE.set(engine.clone());
        Some(engine)
    });
    async move {
        if let Some(engine) = engine {
            engine.run().await;
        }
    }
}

/// One pending owner confirmation: the six-symbol code shown to the owner and the channel that
/// resolves the library's `Person::ask`.
pub(crate) struct PendingConfirmation {
    pub(crate) id: u64,
    pub(crate) symbols: String,
    /// The invitation token of the ceremony this confirmation belongs to.
    pub(crate) token: String,
    pub(crate) sender: tokio::sync::oneshot::Sender<bool>,
}

/// The shared engine state.
pub(crate) struct PeersEngine {
    pub(crate) conn: Connection,
    bridge: Arc<PeersBridge>,
    storage: Arc<PeerStorage>,
    callbacks: Arc<PeerCallbacks>,
    pub(crate) service: tokio::runtime::Handle,
    /// Wakes the assistant's conversation loop on the service runtime.
    wake: Wake,
    /// The library's own runtime thread; library futures and their callbacks live here.
    library: Arc<LibraryRuntime>,
    status: Mutex<EngineStatus>,
    /// Pending pairing confirmations by fingerprint.
    pub(crate) pending: Mutex<HashMap<String, PendingConfirmation>>,
    /// Next pending-confirmation id.
    pub(crate) next_confirmation_id: AtomicU64,
    /// Pairing tasks (invite/accept ceremonies) to abort on a machine rebuild.
    pub(crate) pairing_handles: Mutex<Vec<tokio::task::JoinHandle<()>>>,
    /// How many pairing ceremonies are in flight; a beacon rebuild defers while non-zero.
    pub(crate) pairing_active: AtomicUsize,
    /// The active responder-side ceremony watching this machine's current invitation.
    responder: Mutex<Option<ResponderSlot>>,
    /// Invitation tokens with an accept ceremony in flight, so a duplicate accept cannot start a
    /// second pairing to the same invitation.
    initiating: Mutex<HashSet<String>>,
    /// Invitation tokens a pairing flight has already used, until their expiry.
    consumed_invitations: Mutex<HashMap<String, Instant>>,
    /// Peers whose product row and initial right were reconciled in this process.
    reconciled: Mutex<HashSet<String>>,
    /// Nudges the reconcile loop after a pairing completes.
    notify: tokio::sync::Notify,
}

/// The status stored under the engine's lock.
#[derive(Clone)]
struct EngineStatus {
    machine: Option<Arc<Machine>>,
    unavailable: Option<String>,
    generation: u64,
    beacon_url: Option<String>,
    /// The fingerprint pinned by the last successful fetch; kept through a later outage for display.
    beacon_pinned: Option<String>,
    /// The last observed reason the beacon could not be reached; `None` while it is healthy.
    beacon_error: Option<String>,
    /// Whether the running machine was opened with a beacon (a failure then comes from the
    /// library's beacon session rather than the supervisor's own fetch).
    beacon_in_use: bool,
    /// Whether this generation's listener task ended; set when that task stops.
    stopped: bool,
}

impl EngineStatus {
    /// Stop the listener generation with `reason` as the unavailability cause.
    fn stop_listener(&mut self, reason: &str) {
        self.machine = None;
        self.generation = 0;
        self.beacon_in_use = false;
        self.stopped = false;
        self.unavailable = Some(reason.to_string());
    }

    /// Why pairing cannot start because the beacon is unavailable, if it cannot.
    fn beacon_unavailable_reason(&self) -> Option<String> {
        if let Some(error) = &self.beacon_error {
            return Some(error.clone());
        }
        if self.beacon_pinned.is_some() {
            return None;
        }
        Some("the beacon has not been fetched yet".to_string())
    }
}

/// Marks the listener generation stopped when the machine's run task ends, normally or by panic.
struct ListenerStop {
    engine: Arc<PeersEngine>,
    generation: u64,
}

impl Drop for ListenerStop {
    fn drop(&mut self) {
        let mut status = self.engine.status.lock().unwrap_poison();
        if status.generation == self.generation {
            status.stopped = true;
            status.unavailable =
                Some("the peer listener stopped unexpectedly and is restarting".to_string());
        }
    }
}

impl PeersEngine {
    fn new(
        conn: Connection,
        bridge: Arc<PeersBridge>,
        service: tokio::runtime::Handle,
        wake: Wake,
        library: Arc<LibraryRuntime>,
    ) -> Self {
        let callbacks = Arc::new(PeerCallbacks::new(bridge.clone()));
        let storage = Arc::new(PeerStorage::new(bridge.clone()));
        Self {
            conn,
            bridge,
            storage,
            callbacks,
            service,
            wake,
            library,
            status: Mutex::new(EngineStatus {
                machine: None,
                unavailable: Some("the peer listener is not running".to_string()),
                generation: 0,
                beacon_url: None,
                beacon_pinned: None,
                beacon_error: None,
                beacon_in_use: false,
                stopped: false,
            }),
            pending: Mutex::new(HashMap::new()),
            next_confirmation_id: AtomicU64::new(1),
            pairing_handles: Mutex::new(Vec::new()),
            pairing_active: AtomicUsize::new(0),
            responder: Mutex::new(None),
            initiating: Mutex::new(HashSet::new()),
            consumed_invitations: Mutex::new(HashMap::new()),
            reconciled: Mutex::new(HashSet::new()),
            notify: tokio::sync::Notify::new(),
        }
    }

    /// One consistent read of the listener and beacon state.
    fn view(&self) -> EngineStatus {
        self.status.lock().unwrap_poison().clone()
    }

    /// Whether a pairing ceremony is in flight right now.
    pub(crate) fn pairing_in_flight(&self) -> bool {
        self.pairing_active.load(Ordering::SeqCst) > 0
    }

    /// The running machine, or a clear "peers unavailable" error.
    pub(crate) fn ready_machine(&self) -> Result<Arc<Machine>> {
        let view = self.view();
        if view.stopped {
            bail!("peers unavailable: the peer listener stopped unexpectedly");
        }
        match &view.machine {
            Some(machine) => Ok(machine.clone()),
            None => bail!(
                "peers unavailable: {}",
                view.unavailable
                    .as_deref()
                    .unwrap_or("the peer listener is not running")
            ),
        }
    }

    /// Run synchronous work against the ready machine on a blocking thread.
    pub(crate) async fn with_machine<T: Send + 'static>(
        &self,
        work: impl FnOnce(Arc<Machine>) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let machine = self.ready_machine()?;
        Self::run_on_machine(machine, work).await
    }

    /// Run synchronous work against a machine handle on a blocking thread.
    pub(crate) async fn run_on_machine<T: Send + 'static>(
        machine: Arc<Machine>,
        work: impl FnOnce(Arc<Machine>) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        tokio::task::spawn_blocking(move || work(machine))
            .await
            .map_err(|error| anyhow!("the peer engine task failed: {error}"))?
    }

    /// Run one library future on the library's own runtime thread.
    pub(crate) async fn run_library<T: Send + 'static>(
        &self,
        work: impl Future<Output = T> + Send + 'static,
    ) -> Result<T> {
        self.library
            .handle()
            .spawn(work)
            .await
            .map_err(|error| anyhow!("the peer library task failed: {error}"))
    }

    /// The library runtime handle, for spawning long-lived library tasks.
    pub(crate) fn library_handle(&self) -> &tokio::runtime::Handle {
        self.library.handle()
    }

    /// Keep the responder task watching `token`: an existing watcher for the same token is kept,
    /// otherwise the previous one is aborted and `spawn` starts a new task. Returns whether a task
    /// was started.
    pub(crate) fn ensure_responder(
        &self,
        token: &str,
        spawn: impl FnOnce() -> tokio::task::JoinHandle<()>,
    ) -> bool {
        let stale = {
            let mut slot = self.responder.lock().unwrap_poison();
            if slot
                .as_ref()
                .is_some_and(|entry| entry.token == token && !entry.handle.is_finished())
            {
                return false;
            }
            let stale = slot.take();
            *slot = Some(ResponderSlot {
                token: token.to_string(),
                handle: spawn(),
                expires_at: Instant::now() + INVITATION_LIFETIME,
            });
            stale
        };
        if let Some(stale) = stale {
            stale.handle.abort();
        }
        true
    }

    /// Mark an invitation token consumed once a pairing flight has used it, so neither side offers
    /// or joins it again before it expires.
    pub(crate) fn mark_invitation_consumed(&self, token: &str) {
        let until = Instant::now() + INVITATION_LIFETIME;
        self.consumed_invitations().insert(token.to_string(), until);
    }

    /// Whether a pairing attempt already used this invitation token.
    pub(crate) fn invitation_consumed(&self, token: &str) -> bool {
        self.consumed_invitations().contains_key(token)
    }

    /// The consumed-invitation map with expired entries swept.
    fn consumed_invitations(&self) -> std::sync::MutexGuard<'_, HashMap<String, Instant>> {
        let mut consumed = self.consumed_invitations.lock().unwrap_poison();
        let now = Instant::now();
        consumed.retain(|_, until| *until > now);
        consumed
    }

    /// The token of a responder still watching its invitation before it expires and before a
    /// joining flight used it, if any: the active invitation `peers invite` shows again instead
    /// of minting a replacement.
    pub(crate) fn active_invitation(&self) -> Option<String> {
        let slot = self.responder.lock().unwrap_poison();
        let entry = slot.as_ref()?;
        (Self::responder_live(entry) && !self.invitation_consumed(&entry.token))
            .then(|| entry.token.clone())
    }

    /// Whether a live responder's invitation was already claimed by a pairing ceremony now in
    /// progress.
    pub(crate) fn invitation_claimed(&self) -> bool {
        let slot = self.responder.lock().unwrap_poison();
        slot.as_ref().is_some_and(|entry| {
            Self::responder_live(entry) && self.invitation_consumed(&entry.token)
        })
    }

    /// Whether the responder's in-flight ceremony is waiting for the owner's confirmation.
    pub(crate) fn invitation_confirmation_pending(&self) -> bool {
        let token = {
            let slot = self.responder.lock().unwrap_poison();
            match slot.as_ref() {
                Some(entry) if Self::responder_live(entry) => entry.token.clone(),
                _ => return false,
            }
        };
        self.pending
            .lock()
            .unwrap_poison()
            .values()
            .any(|pending| pending.token == token)
    }

    fn responder_live(entry: &ResponderSlot) -> bool {
        !entry.handle.is_finished() && Instant::now() < entry.expires_at
    }

    /// Reserve an invitation token for one in-flight accept ceremony; `None` while another
    /// ceremony for the same token is running.
    pub(crate) fn reserve_initiating(self: &Arc<Self>, token: &str) -> Option<InitiatingGuard> {
        if !self
            .initiating
            .lock()
            .unwrap_poison()
            .insert(token.to_string())
        {
            return None;
        }
        Some(InitiatingGuard {
            engine: self.clone(),
            token: token.to_string(),
        })
    }

    /// Drop the responder watching the current invitation, so the next invitation starts fresh.
    /// A pending owner confirmation is answered "declined" instead of dropped, so the ceremony
    /// reports its outcome to the owner; only a responder with no pending question is aborted.
    pub(crate) fn abort_responder(&self) {
        let Some(slot) = self.responder.lock().unwrap_poison().take() else {
            return;
        };
        let pending = self.take_pending_for_token(&slot.token);
        if pending.is_empty() {
            slot.handle.abort();
        }
        for entry in pending {
            let _ = entry.sender.send(false);
        }
    }

    /// Remove every pending confirmation belonging to `token`.
    fn take_pending_for_token(&self, token: &str) -> Vec<PendingConfirmation> {
        let mut pending = self.pending.lock().unwrap_poison();
        let keys: Vec<String> = pending
            .iter()
            .filter(|(_, entry)| entry.token == token)
            .map(|(key, _)| key.clone())
            .collect();
        keys.into_iter()
            .filter_map(|key| pending.remove(&key))
            .collect()
    }

    /// Clear the responder slot when its task ended, provided it still watches `token`.
    pub(crate) fn clear_responder(&self, token: &str) {
        let mut slot = self.responder.lock().unwrap_poison();
        if slot.as_ref().is_some_and(|entry| entry.token == token) {
            slot.take();
        }
    }

    /// A one-line state of the listener and beacon for the `beacon` operation.
    pub(crate) fn beacon_status(&self) -> String {
        let view = self.view();
        let listener = match (&view.machine, &view.unavailable) {
            (Some(_), _) if view.stopped => {
                "unavailable: the peer listener stopped unexpectedly and is restarting".to_string()
            }
            (Some(_), _) => "running".to_string(),
            (None, Some(reason)) => format!("unavailable: {reason}"),
            (None, None) => "starting".to_string(),
        };
        let url = view
            .beacon_url
            .clone()
            .unwrap_or_else(|| "not fetched yet".to_string());
        match (&view.beacon_pinned, &view.beacon_error) {
            (Some(pinned), Some(error)) => format!(
                "peer listener: {listener}\nbeacon: {url} (pinned fingerprint {pinned}; \
                 unavailable: {error})"
            ),
            (Some(pinned), None) => {
                format!("peer listener: {listener}\nbeacon: {url} (pinned fingerprint {pinned})")
            }
            (None, Some(error)) => {
                format!("peer listener: {listener}\nbeacon: {url} (unavailable: {error})")
            }
            (None, None) => format!("peer listener: {listener}\nbeacon: {url}"),
        }
    }

    /// Why pairing cannot start because the beacon is unavailable, if it cannot.
    pub(crate) fn beacon_unavailable_reason(&self) -> Option<String> {
        self.view().beacon_unavailable_reason()
    }

    /// Record a beacon failure reported by the library's own session for a beacon-backed machine.
    pub(crate) fn note_beacon_failure(&self, error: &str) {
        let mut status = self.status.lock().unwrap_poison();
        if status.machine.is_some() && status.beacon_in_use {
            status.beacon_error = Some(error.to_string());
        }
    }

    /// Insert an assistant notice and wake the assistant when a row was written.
    pub(crate) async fn notice(&self, content: String, inbound_id: Option<String>) -> Result<()> {
        if let Some(conversation) =
            store::insert_peer_notice(&self.conn, content, inbound_id).await?
        {
            self.wake.wake(&conversation);
        }
        Ok(())
    }

    async fn sweep_outgoing_if_due(&self, swept_at: &mut Option<Instant>, machine: &Arc<Machine>) {
        if swept_at.is_some_and(|at| at.elapsed() < SWEEP_EVERY) {
            return;
        }
        *swept_at = Some(Instant::now());
        let machine = machine.clone();
        let pending = tokio::task::spawn_blocking(move || -> Option<HashSet<String>> {
            let paired = paired_fingerprints(&machine);
            let mut pending = HashSet::new();
            for peer in paired {
                let envelopes = machine.messages().pending(&peer).ok()?;
                for envelope in envelopes {
                    pending.insert(envelope.wire_id());
                }
            }
            Some(pending)
        })
        .await
        .ok()
        .flatten();
        let Some(pending) = pending else {
            // Without the queue list a queued row would be indistinguishable from a delivered one.
            return;
        };
        let cutoff = (chrono::Utc::now()
            - chrono::Duration::seconds(store::OUTGOING_RETENTION_SECS))
        .to_rfc3339();
        if let Err(error) = store::sweep_outgoing(&self.conn, &cutoff, &pending).await {
            tracing::warn!(error = %error, "the outgoing peer message sweep failed");
        }
    }

    async fn run(self: Arc<Self>) {
        Supervisor::new(self).run().await;
    }

    async fn reconcile_loop(self: Arc<Self>, machine: Arc<Machine>) {
        let mut runners: tokio::task::JoinSet<tokio::task::Id> = tokio::task::JoinSet::new();
        let mut running: HashMap<tokio::task::Id, String> = HashMap::new();
        loop {
            if crate::shutdown::shutdown_token().is_cancelled() {
                break;
            }
            if self.view().stopped {
                break;
            }
            while let Some(joined) = runners.try_join_next() {
                match joined {
                    Ok(id) => {
                        running.remove(&id);
                    }
                    Err(error) => {
                        running.remove(&error.id());
                        if error.is_panic() {
                            tracing::warn!("a peer runner task panicked; it will be restarted");
                        }
                    }
                }
            }
            let state_machine = machine.clone();
            let paired = tokio::task::spawn_blocking(move || paired_fingerprints(&state_machine))
                .await
                .unwrap_or_default();
            for fingerprint in paired {
                let fingerprint_string = fingerprint.to_string();
                if !running.values().any(|fp| fp == &fingerprint_string) {
                    let runner_machine = machine.clone();
                    let fp = fingerprint_string.clone();
                    let library = self.library_handle().clone();
                    let handle = runners.spawn_on(
                        async move {
                            run_peer(runner_machine, fp).await;
                            tokio::task::id()
                        },
                        &library,
                    );
                    running.insert(handle.id(), fingerprint_string);
                }
                if let Err(error) = self.reconcile_peer(&machine, &fingerprint, true).await {
                    tracing::warn!(peer = %fingerprint, error = %error, "failed to reconcile a paired peer");
                }
            }
            tokio::select! {
                _ = crate::shutdown::sleep_or_shutdown(RECONCILE_EVERY) => {}
                () = self.notify.notified() => {}
            }
        }
        runners.abort_all();
    }

    /// Ensure a paired peer has its product row, the default «переписка» right when it was never
    /// granted, and (when `announce_name`) the naming ask when the peer is still unnamed. Runs
    /// once per peer per process (idempotent in the database, so a crash between pairing and this
    /// step is repaired on the next start).
    pub(crate) async fn reconcile_peer(
        self: &Arc<Self>,
        machine: &Arc<Machine>,
        fingerprint: &Fingerprint,
        announce_name: bool,
    ) -> Result<()> {
        let fp = fingerprint.to_string();
        {
            let mut reconciled = self.reconciled.lock().unwrap_poison();
            if reconciled.contains(&fp) {
                return Ok(());
            }
            reconciled.insert(fp.clone());
        }
        let result = self
            .reconcile_peer_inner(machine, fingerprint, &fp, announce_name)
            .await;
        if result.is_err() {
            self.reconciled.lock().unwrap_poison().remove(&fp);
        }
        result
    }

    async fn reconcile_peer_inner(
        &self,
        machine: &Arc<Machine>,
        fingerprint: &Fingerprint,
        fp: &str,
        announce_name: bool,
    ) -> Result<()> {
        store::ensure_peer_row(&self.conn, fp).await?;
        let machine = machine.clone();
        let fp_parsed = *fingerprint;
        let live = tokio::task::spawn_blocking(move || -> Result<bool> {
            let rights = machine.rights();
            let pair = rights::ensure_bound_pair(rights, &fp_parsed)?;
            match rights::messaging_right_state(rights, &pair)? {
                MessagingRightState::Absent => {
                    rights::grant_messaging_right(rights, &pair)?;
                    Ok(true)
                }
                MessagingRightState::Live => Ok(true),
                MessagingRightState::Off => Ok(false),
            }
        })
        .await
        .map_err(|error| anyhow!("the peer rights task failed: {error}"))??;
        store::set_peer_messaging(&self.conn, fp, live).await?;
        if announce_name
            && let Some(row) = store::peer_by_fingerprint(&self.conn, fp).await?
            && row.name.is_none()
        {
            let content = crate::prompt::substitute(
                &crate::prompt::load_prompt("peers_paired.md"),
                &[("{{peer}}", &row.name_or_fingerprint())],
            );
            self.notice(content, Some(format!("peer-paired:{fp}")))
                .await?;
        }
        Ok(())
    }

    /// Called after a pairing ceremony reaches a terminal outcome or error.
    pub(crate) async fn pairing_finished(
        self: &Arc<Self>,
        machine: &Arc<Machine>,
        result: Result<mahbot_peers::peer::Outcome, mahbot_peers::peer::PairError>,
        report_error: bool,
    ) {
        use mahbot_peers::peer::Outcome;
        match result {
            Ok(Outcome::Paired { peer, .. }) => {
                if let Err(error) = self.reconcile_peer(machine, &peer, true).await {
                    tracing::warn!(peer = %peer, error = %error, "failed to reconcile the newly paired peer");
                }
                self.notify.notify_waiters();
            }
            Ok(Outcome::AlreadyPaired { peer }) => {
                if let Err(error) = self.reconcile_peer(machine, &peer, false).await {
                    tracing::warn!(peer = %peer, error = %error, "failed to reconcile the paired peer");
                }
                self.pair_outcome_notice(format!(
                    "Already paired with {peer} — nothing new was paired; the existing pair and its \
                     rights are unchanged."
                ))
                .await;
                self.notify.notify_waiters();
            }
            Ok(Outcome::Rejected { peer }) => {
                let _ = store::record_peer_attempt(&self.conn, &peer.to_string()).await;
                self.pair_outcome_notice(format!(
                    "Pairing with {peer} was declined on this side — nothing is paired. A \
                     repeated rejection count can lock pairing with this peer; `peers unlock` \
                     clears it."
                ))
                .await;
            }
            Ok(Outcome::PeerRejected { peer }) => {
                let _ = store::record_peer_attempt(&self.conn, &peer.to_string()).await;
                self.pair_outcome_notice(format!(
                    "The other side declined pairing with {peer} — nothing is paired."
                ))
                .await;
            }
            Ok(_) => {}
            Err(error) => {
                if matches!(
                    &error,
                    mahbot_peers::peer::PairError::Beacon(_)
                        | mahbot_peers::peer::PairError::NoBeacon
                ) {
                    self.note_beacon_failure(&error.to_string());
                }
                if let Some(peer) = pair_error_peer(&error) {
                    let _ = store::record_peer_attempt(&self.conn, &peer.to_string()).await;
                }
                if report_error {
                    let outcome = match &error {
                        mahbot_peers::peer::PairError::InvitationSpent
                        | mahbot_peers::peer::PairError::InvitationExpired => {
                            "The invitation is no \
                         longer valid — it was already used or expired; nothing new is paired. \
                         If it already completed, the existing pair and its rights are unchanged."
                                .to_string()
                        }
                        error => {
                            let hint =
                                if matches!(error, mahbot_peers::peer::PairError::Closed { .. }) {
                                    " Clear the pairing lock with the `peers` tool action `unlock` \
                                 and try again."
                                } else {
                                    ""
                                };
                            format!("Pairing did not complete: {error}. Nothing is paired.{hint}")
                        }
                    };
                    self.pair_outcome_notice(outcome).await;
                } else {
                    tracing::info!(error = %error, "the invitation ended without a pairing attempt");
                }
            }
        }
    }

    async fn pair_outcome_notice(&self, outcome: String) {
        let content = crate::prompt::substitute(
            &crate::prompt::load_prompt("peers_pair_result.md"),
            &[("{{outcome}}", &outcome)],
        );
        let inbound = format!("peer-pair-result:{:016x}", rand::random::<u64>());
        if let Err(error) = self.notice(content, Some(inbound)).await {
            tracing::warn!(error = %error, "failed to insert a pairing outcome notice");
        }
    }

    /// Stop the listener and drop the machine before the stores are checkpointed on shutdown.
    pub(crate) fn shutdown_now(&self) {
        self.abort_pairing_tasks();
        self.status
            .lock()
            .unwrap_poison()
            .stop_listener("the peer listener stopped");
        self.notify.notify_waiters();
        self.library.shutdown();
    }

    pub(crate) fn prune_pairing_handles(&self) {
        self.pairing_handles
            .lock()
            .unwrap_poison()
            .retain(|handle| !handle.is_finished());
    }

    fn abort_pairing_tasks(&self) {
        let handles = std::mem::take(&mut *self.pairing_handles.lock().unwrap_poison());
        let responder = self.responder.lock().unwrap_poison().take();
        self.pending.lock().unwrap_poison().clear();
        for handle in handles {
            handle.abort();
        }
        if let Some(responder) = responder {
            responder.handle.abort();
        }
    }

    fn clear_machine(&self, generation: u64, reason: &str) {
        let mut status = self.status.lock().unwrap_poison();
        if status.generation == generation || generation == 0 {
            status.stop_listener(reason);
        }
    }

    pub(crate) fn set_machine(
        &self,
        machine: Arc<Machine>,
        generation: u64,
        url: &str,
        beacon_in_use: bool,
    ) {
        let mut status = self.status.lock().unwrap_poison();
        status.machine = Some(machine);
        status.unavailable = None;
        status.generation = generation;
        status.stopped = false;
        status.beacon_url = Some(url.to_string());
        status.beacon_in_use = beacon_in_use;
    }

    fn set_machine_unavailable(&self, reason: &str) {
        self.status.lock().unwrap_poison().stop_listener(reason);
    }

    fn set_beacon_ok(&self, url: &str, pinned: String) {
        let mut status = self.status.lock().unwrap_poison();
        status.beacon_url = Some(url.to_string());
        status.beacon_pinned = Some(pinned);
        status.beacon_error = None;
    }

    fn set_beacon_error(&self, url: &str, error: Option<String>) {
        let mut status = self.status.lock().unwrap_poison();
        // A pin belongs to the URL that answered it; a changed address must not display the old
        // fingerprint under the new address.
        if status.beacon_url.as_deref() != Some(url) {
            status.beacon_pinned = None;
        }
        status.beacon_url = Some(url.to_string());
        status.beacon_error = error;
    }

    pub(crate) async fn open_machine(&self, beacon: Option<BeaconConfig>) -> Result<Arc<Machine>> {
        let storage = self.storage.clone();
        let callbacks = self.callbacks.clone();
        let rights = rights::rights_config()?;
        let binding = rights::binding()?;
        self.library
            .handle()
            .spawn(async move {
                open_machine_on_runtime(storage, callbacks, beacon, rights, binding).await
            })
            .await
            .map_err(|error| anyhow!("the peer machine open task failed: {error}"))?
    }
}

/// The supervisor loop: it opens the machine, keeps the beacon answer current and replaces the
/// listener when the beacon address changes or a recovered beacon gives the running machine a
/// beacon it did not have. Rebuilds wait for an in-flight pairing ceremony.
struct Supervisor {
    engine: Arc<PeersEngine>,
    tasks: tokio::task::JoinSet<()>,
    serial: u64,
    generation: u64,
    beacon_checked_at: Option<Instant>,
    open_attempted_at: Option<Instant>,
    swept_at: Option<Instant>,
    outcomes_drained_at: Option<Instant>,
    /// A beacon fetched while a pairing ceremony was in flight, tied to the URL it came from.
    pending_beacon: Option<(String, BeaconConfig)>,
}

impl Supervisor {
    fn new(engine: Arc<PeersEngine>) -> Self {
        Self {
            engine,
            tasks: tokio::task::JoinSet::new(),
            serial: 0,
            generation: 0,
            beacon_checked_at: None,
            open_attempted_at: None,
            swept_at: None,
            outcomes_drained_at: None,
            pending_beacon: None,
        }
    }

    async fn run(mut self) {
        while !crate::shutdown::shutdown_token().is_cancelled() {
            self.reap_tasks();
            self.engine.prune_pairing_handles();
            self.drain_outcomes_if_due().await;
            self.tick().await;
            let _ = crate::shutdown::sleep_or_shutdown(TICK).await;
        }
        self.stop().await;
    }

    fn reap_tasks(&mut self) {
        while let Some(joined) = self.tasks.try_join_next() {
            if let Err(error) = joined
                && error.is_panic()
            {
                tracing::error!("a peers background task panicked");
            }
        }
    }

    async fn drain_outcomes_if_due(&mut self) {
        if self
            .outcomes_drained_at
            .is_some_and(|at| at.elapsed() < OUTCOME_DRAIN)
        {
            return;
        }
        self.outcomes_drained_at = Some(Instant::now());
        match self.engine.bridge.drain_outcomes().await {
            Ok(wakes) => self.engine.wake.wake_all(wakes),
            Err(error) => {
                tracing::warn!(error = %error, "pending peer outcomes could not be delivered yet");
            }
        }
    }

    async fn tick(&mut self) {
        let view = self.engine.view();
        let url = crate::config::CONFIG.peer_beacon();
        let running_url = (view.generation != 0)
            .then_some(view.beacon_url.as_deref())
            .flatten();
        let url_changed = running_url != Some(url.as_str());
        if url_changed {
            self.pending_beacon = None;
        }
        if view.generation != 0
            && !view.stopped
            && let Some(machine) = &view.machine
        {
            self.engine
                .sweep_outgoing_if_due(&mut self.swept_at, machine)
                .await;
        }

        // Healthy machine: retry an unavailable or never-fetched beacon, rebuilding only when a
        // fetch answers (with a new pin for a beacon-backed machine, or a first beacon for one
        // opened without); a failed fetch keeps the running machine and its pairs alive. A fetch
        // that answered while a pairing ceremony was in flight is applied once the ceremony ends.
        if view.generation != 0 && !view.stopped && !url_changed {
            let pending = self
                .pending_beacon
                .as_ref()
                .is_some_and(|(pending_url, _)| pending_url == &url);
            let retry_due = pending
                || ((!view.beacon_in_use || view.beacon_error.is_some())
                    && self
                        .beacon_checked_at
                        .is_none_or(|at| at.elapsed() >= BEACON_RETRY));
            if !retry_due || self.engine.pairing_in_flight() {
                return;
            }
            if !pending {
                self.beacon_checked_at = Some(Instant::now());
                let Some(fetched) = fetch_beacon_or_shutdown(&url).await else {
                    return;
                };
                match fetched {
                    Ok(beacon) => {
                        let pinned = beacon.pinned().to_string();
                        if view.beacon_in_use && view.beacon_pinned.as_deref() == Some(&pinned) {
                            self.engine.set_beacon_ok(&url, pinned);
                            tracing::info!(url = %url, "the peer beacon is reachable again");
                            return;
                        }
                        self.pending_beacon = Some((url.clone(), beacon));
                    }
                    Err(error) => {
                        let detail = format!("{error:#}");
                        tracing::debug!(url = %url, error = %detail, "the peer beacon is still unreachable");
                        self.engine.set_beacon_error(&url, Some(detail));
                        return;
                    }
                }
            }
        }

        // A rebuild is due. An in-flight pairing attempt — including one that started while the
        // beacon was being fetched — is not aborted for a beacon refresh or an address change; a
        // stopped listener cannot wait for it.
        if view.generation != 0 {
            if self.engine.pairing_in_flight() && !view.stopped {
                return;
            }
            tracing::info!(generation = view.generation, "reopening the peer listener");
            self.tasks.abort_all();
            while self.tasks.join_next().await.is_some() {}
            self.engine.abort_pairing_tasks();
            self.engine
                .clear_machine(view.generation, "the peer listener is restarting");
            self.generation = 0;
        }

        if self
            .open_attempted_at
            .is_some_and(|at| at.elapsed() < OPEN_RETRY)
        {
            return;
        }
        self.open_attempted_at = Some(Instant::now());
        self.beacon_checked_at = Some(Instant::now());
        self.open_and_spawn(&url).await;
    }

    async fn open_and_spawn(&mut self, url: &str) {
        let beacon = match self.pending_beacon.take() {
            Some((pending_url, beacon)) if pending_url.as_str() == url => {
                self.engine.set_beacon_ok(url, beacon.pinned().to_string());
                Some(beacon)
            }
            _ => match fetch_beacon_or_shutdown(url).await {
                None => return,
                Some(Ok(beacon)) => {
                    self.engine.set_beacon_ok(url, beacon.pinned().to_string());
                    Some(beacon)
                }
                Some(Err(error)) => {
                    let detail = format!("{error:#}");
                    tracing::warn!(url = %url, error = %detail, "the peer beacon is unreachable; opening the peer listener without it — established pairs keep working and pairing is unavailable until it answers");
                    self.engine.set_beacon_error(url, Some(detail));
                    None
                }
            },
        };
        if crate::shutdown::shutdown_token().is_cancelled() {
            return;
        }
        let has_beacon = beacon.is_some();
        match self.engine.open_machine(beacon).await {
            Ok(machine) => {
                self.serial += 1;
                let generation = self.serial;
                self.generation = generation;
                self.engine
                    .set_machine(machine.clone(), generation, url, has_beacon);
                self.open_attempted_at = None;
                let engine = self.engine.clone();
                let running = machine.clone();
                let library = self.engine.library_handle().clone();
                self.tasks.spawn_on(
                    async move {
                        let _stopped = ListenerStop {
                            engine: engine.clone(),
                            generation,
                        };
                        running.run().await;
                        tracing::warn!("the peer listener stopped");
                    },
                    &library,
                );
                let engine = self.engine.clone();
                self.tasks.spawn(async move {
                    let _stopped = ListenerStop {
                        engine: engine.clone(),
                        generation,
                    };
                    engine.reconcile_loop(machine).await;
                });
                tracing::info!(
                    generation,
                    beacons = has_beacon,
                    "the peer listener is running"
                );
            }
            Err(error) => {
                let detail = format!("{error:#}");
                tracing::warn!(error = %detail, "the peer listener failed to open");
                self.engine.set_machine_unavailable(&detail);
            }
        }
    }

    async fn stop(mut self) {
        self.tasks.abort_all();
        while self.tasks.join_next().await.is_some() {}
        self.engine.abort_pairing_tasks();
        self.engine
            .clear_machine(self.generation, "the peer listener stopped");
    }
}

/// Open the library's machine on the library runtime, where quinn spawns its endpoint driver and
/// the blocking open's storage callbacks are answered by the bridge without touching the service.
async fn open_machine_on_runtime(
    storage: Arc<PeerStorage>,
    callbacks: Arc<PeerCallbacks>,
    beacon: Option<BeaconConfig>,
    rights: RightsConfig,
    binding: Binding,
) -> Result<Arc<Machine>> {
    let runtime: Arc<dyn mahbot_peers::peer::Runtime> = Arc::new(quinn::TokioRuntime);
    let socket = std::net::UdpSocket::bind("0.0.0.0:0").context("binding the peer UDP socket")?;
    let port = socket
        .local_addr()
        .context("reading the peer UDP socket address")?
        .port();
    let socket = runtime
        .wrap_udp_socket(socket)
        .context("wrapping the peer UDP socket")?;
    let declared = local_declared_addresses(port);
    tokio::task::spawn_blocking(move || {
        let floor: Arc<dyn Floor> = Arc::new(NoFloor);
        let mut config =
            MachineConfig::new(storage, socket, runtime, Arc::new(SystemMoment), floor)
                .rights(rights)
                .binding(binding)
                .declared(declared);
        if let Some(beacon) = beacon {
            config = config.beacon(beacon);
        }
        let deliveries: Arc<dyn Deliveries> = callbacks.clone();
        let outcomes: Arc<dyn Outcomes> = callbacks.clone();
        let provider: Arc<dyn MessageProvider> = callbacks;
        config = config
            .deliveries(deliveries)
            .outcomes(outcomes)
            .provider(provider);
        Machine::open(config).map_err(|error| anyhow!("{error}"))
    })
    .await
    .map_err(|error| anyhow!("the peer machine open task failed: {error}"))?
}

/// Keep one peer's runner alive until the peer is no longer paired or the machine goes away. A
/// runner that ended is restarted only once its cause is gone: the library's recovery projection
/// no longer reads `Stopped` and the peer is eligible to run again.
async fn run_peer(machine: Arc<Machine>, fingerprint: String) {
    let Some(parsed) = Fingerprint::from_hex(&fingerprint) else {
        return;
    };
    loop {
        if crate::shutdown::shutdown_token().is_cancelled() {
            return;
        }
        let paired = machine.state().peers.iter().any(|peer| peer.peer == parsed);
        if !paired {
            return;
        }
        match machine.peer(&parsed) {
            Ok(peer) => {
                let stopped = peer
                    .state()
                    .is_some_and(|state| matches!(state.recovery, Recovery::Stopped { .. }));
                if stopped {
                    tracing::debug!(
                        peer = %fingerprint,
                        "the peer runner is stopped in the library; waiting for its cause to clear"
                    );
                } else if peer.run().await.is_none() {
                    return;
                } else {
                    tracing::info!(peer = %fingerprint, "the peer runner stopped; retrying when its cause clears");
                }
            }
            Err(refusal) => {
                tracing::debug!(peer = %fingerprint, refusal = %refusal, "the peer is not runnable right now");
            }
        }
        if !crate::shutdown::sleep_or_shutdown(RECONCILE_EVERY).await {
            return;
        }
    }
}

/// The list of paired peer fingerprints in a machine state.
fn paired_fingerprints(machine: &Arc<Machine>) -> Vec<Fingerprint> {
    machine
        .state()
        .peers
        .into_iter()
        .map(|peer| peer.peer)
        .collect()
}

fn pair_error_peer(error: &mahbot_peers::peer::PairError) -> Option<Fingerprint> {
    use mahbot_peers::peer::PairError;
    match error {
        PairError::Closed { peer }
        | PairError::FlightTimeout { peer, .. }
        | PairError::Stale { peer }
        | PairError::AttemptExpired { peer }
        | PairError::WrongSender { expected: peer, .. }
        | PairError::WrongAddressee { got: peer, .. } => Some(*peer),
        _ => None,
    }
}

#[derive(Deserialize)]
struct BeaconDocument {
    address: String,
    fingerprint: String,
}

/// Fetch the beacon unless shutdown is signalled first.
async fn fetch_beacon_or_shutdown(url: &str) -> Option<Result<BeaconConfig>> {
    crate::shutdown::race_shutdown(fetch_beacon(url)).await.ok()
}

/// Fetch the beacon document (its QUIC address and pinned identity fingerprint) through the
/// product's guarded HTTP boundary.
async fn fetch_beacon(url: &str) -> Result<BeaconConfig> {
    let client = crate::util::http::beacon_http_client();
    let response = crate::util::http::get_guarded(client, url)
        .await
        .with_context(|| format!("fetching the beacon document from {url}"))?;
    if !response.status().is_success() {
        bail!("the beacon at {url} answered {}", response.status());
    }
    let document: BeaconDocument = response
        .json()
        .await
        .with_context(|| format!("parsing the beacon document from {url}"))?;
    let address: SocketAddr = document.address.trim().parse().map_err(|error| {
        anyhow!(
            "the beacon's address '{}' is not host:port ({error})",
            document.address
        )
    })?;
    let fingerprint = Fingerprint::from_hex(document.fingerprint.trim())
        .ok_or_else(|| anyhow!("the beacon's fingerprint is not 64 hex characters"))?;
    Ok(BeaconConfig::new(address, fingerprint))
}

/// A fully wired engine over a temporary database, for tests that never open a network socket.
#[cfg(test)]
pub(crate) async fn test_engine() -> (Arc<PeersEngine>, tempfile::TempDir) {
    let tmp = tempfile::TempDir::new().expect("temp dir");
    let store = store::PeersStore::open(tmp.path())
        .await
        .expect("open peers store");
    let handle = tokio::runtime::Handle::current();
    let wake = Wake::recording(handle.clone(), Arc::new(Mutex::new(Vec::new())));
    let bridge = PeersBridge::spawn(store.conn.clone(), tmp.path().to_path_buf(), wake.clone())
        .expect("spawn the storage bridge");
    let library = LibraryRuntime::spawn().expect("spawn the library runtime");
    let engine = Arc::new(PeersEngine::new(store.conn, bridge, handle, wake, library));
    (engine, tmp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::peers::RIGHT_LABEL;

    #[tokio::test]
    async fn an_offline_machine_opens_without_a_beacon_and_reports_pairing_unavailable() {
        let (engine, tmp) = test_engine().await;
        engine.set_beacon_error(
            "https://example.invalid/beacon.json",
            Some("the beacon is unreachable".to_string()),
        );
        let machine = engine
            .open_machine(None)
            .await
            .expect("open the machine without a beacon");
        engine.set_machine(machine, 1, "https://example.invalid/beacon.json", false);
        assert!(engine.ready_machine().is_ok());
        let reason = engine.beacon_unavailable_reason().expect("unavailable");
        assert!(reason.contains("unreachable"), "{reason}");
        engine.shutdown_now();
        drop(engine);
        drop(tmp);
    }

    #[tokio::test]
    async fn a_beacon_failure_is_not_reported_as_reachable() {
        let (engine, tmp) = test_engine().await;
        let machine = engine
            .open_machine(None)
            .await
            .expect("open the machine without a beacon");
        engine.set_machine(machine, 1, "https://mahbot.com/beacon.json", true);
        engine.set_beacon_ok("https://mahbot.com/beacon.json", "ab".repeat(32));
        assert!(engine.beacon_unavailable_reason().is_none());

        engine.note_beacon_failure("the beacon session was lost");
        let reason = engine.beacon_unavailable_reason().expect("unavailable");
        assert!(reason.contains("session was lost"), "{reason}");
        assert!(!reason.contains("reachable again"), "{reason}");

        engine.set_beacon_ok("https://mahbot.com/beacon.json", "ab".repeat(32));
        assert!(engine.beacon_unavailable_reason().is_none());
        engine.shutdown_now();
        drop(engine);
        drop(tmp);
    }

    #[tokio::test]
    async fn a_no_beacon_pairing_failure_is_reported_as_unavailable() {
        let (engine, tmp) = test_engine().await;
        let machine = engine
            .open_machine(None)
            .await
            .expect("open the machine without a beacon");
        engine.set_machine(machine.clone(), 1, "https://mahbot.com/beacon.json", true);
        engine.set_beacon_ok("https://mahbot.com/beacon.json", "ab".repeat(32));
        assert!(engine.beacon_unavailable_reason().is_none());
        engine
            .pairing_finished(
                &machine,
                Err(mahbot_peers::peer::PairError::NoBeacon),
                false,
            )
            .await;
        let reason = engine.beacon_unavailable_reason().expect("unavailable");
        assert!(reason.contains("beacon"), "{reason}");
        engine.shutdown_now();
        drop(engine);
        drop(tmp);
    }

    #[tokio::test]
    async fn a_changed_beacon_url_drops_the_old_pinned_fingerprint_and_keeps_the_cause() {
        let (engine, tmp) = test_engine().await;
        engine.set_beacon_ok("https://old.example/beacon.json", "ab".repeat(32));
        engine.set_beacon_error(
            "https://new.example/beacon.json",
            Some("fetching the beacon document from https://new.example/beacon.json: connection refused".to_string()),
        );
        let status = engine.beacon_status();
        assert!(
            status.contains("https://new.example/beacon.json"),
            "{status}"
        );
        assert!(!status.contains("pinned fingerprint"), "{status}");
        let reason = engine.beacon_unavailable_reason().expect("unavailable");
        assert!(reason.contains("connection refused"), "{reason}");
        assert!(engine.ready_machine().is_err());
        engine.shutdown_now();
        drop(engine);
        drop(tmp);
    }

    #[tokio::test]
    async fn a_consumed_invitation_is_not_offered_again() {
        let (engine, tmp) = test_engine().await;
        let stub = || tokio::spawn(std::future::pending::<()>());
        assert!(engine.ensure_responder("token-a", stub));
        assert_eq!(engine.active_invitation().as_deref(), Some("token-a"));
        engine.mark_invitation_consumed("token-a");
        assert!(engine.active_invitation().is_none());
        assert!(engine.invitation_consumed("token-a"));
        assert!(engine.ensure_responder("token-b", stub));
        engine.abort_responder();
        assert!(engine.active_invitation().is_none());
        assert!(engine.ensure_responder("token-b", stub));
        engine.shutdown_now();
        drop(engine);
        drop(tmp);
    }

    #[tokio::test]
    async fn a_fresh_invitation_replaces_the_responder_watching_the_old_token() {
        let (engine, tmp) = test_engine().await;
        let stub = || tokio::spawn(std::future::pending::<()>());
        assert!(engine.ensure_responder("token-a", stub));
        assert_eq!(engine.active_invitation().as_deref(), Some("token-a"));
        assert!(!engine.ensure_responder("token-a", stub));
        assert!(engine.ensure_responder("token-b", stub));
        assert_eq!(engine.active_invitation().as_deref(), Some("token-b"));
        engine.clear_responder("token-a");
        assert!(
            engine.active_invitation().is_some(),
            "a stale guard must not clear the new responder"
        );
        engine.clear_responder("token-b");
        assert!(engine.active_invitation().is_none());
        engine.shutdown_now();
        drop(engine);
        drop(tmp);
    }

    #[tokio::test]
    async fn a_claimed_invitation_is_in_progress_and_reports_a_confirmation_only_while_pending() {
        let (engine, tmp) = test_engine().await;
        let stub = || tokio::spawn(std::future::pending::<()>());
        assert!(engine.ensure_responder("token-a", stub));
        assert!(!engine.invitation_claimed());
        assert!(!engine.invitation_confirmation_pending());
        engine.mark_invitation_consumed("token-a");
        assert!(engine.invitation_claimed());
        assert!(
            !engine.invitation_confirmation_pending(),
            "the ceremony is in progress but the owner is not being asked yet"
        );
        let (sender, _receiver) = tokio::sync::oneshot::channel();
        engine.pending.lock().unwrap_poison().insert(
            "cc".repeat(32),
            PendingConfirmation {
                id: 1,
                symbols: "ABCDEF".to_string(),
                token: "token-a".to_string(),
                sender,
            },
        );
        assert!(engine.invitation_confirmation_pending());
        engine.pending.lock().unwrap_poison().clear();
        assert!(!engine.invitation_confirmation_pending());
        assert!(engine.invitation_claimed());
        engine.shutdown_now();
        drop(engine);
        drop(tmp);
    }

    struct BeaconSide {
        engine: Arc<PeersEngine>,
        _tmp: tempfile::TempDir,
        machine: Arc<Machine>,
    }

    async fn side_on_beacon(
        beacon: &crate::peers::test_beacon::TestBeacon,
        url: &str,
    ) -> BeaconSide {
        let (engine, tmp) = test_engine().await;
        let machine = engine
            .open_machine(Some(beacon.config()))
            .await
            .expect("open the machine with the local beacon");
        engine.set_machine(machine.clone(), 1, url, true);
        engine.set_beacon_ok(url, beacon.fingerprint.clone());
        let running = machine.clone();
        engine
            .library_handle()
            .spawn(async move { running.run().await });
        BeaconSide {
            engine,
            _tmp: tmp,
            machine,
        }
    }

    async fn wait_for(what: &str, mut ready: impl FnMut() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(15);
        while !ready() {
            assert!(Instant::now() < deadline, "timed out waiting for {what}");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    fn start_peer_runner(side: &BeaconSide, peer: &Fingerprint) {
        let runner = side.machine.peer(peer).expect("the peer is paired");
        side.engine.library_handle().spawn(async move {
            let _ = runner.run().await;
        });
    }

    async fn wait_for_peer_text(side: &BeaconSide, sender: &Fingerprint, text: &str) {
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            let rows = side
                .engine
                .conn
                .query(
                    "SELECT sender, channel, is_request FROM messages WHERE text = ?1",
                    crate::db::params![text],
                )
                .await
                .expect("read delivered peer messages");
            if let Some(row) = rows.first() {
                assert_eq!(
                    row.get::<String>(0).expect("sender"),
                    crate::agent_messages::peer_sender(&sender.to_string())
                );
                assert_eq!(
                    row.get::<String>(1).expect("channel"),
                    crate::peers::PEER_CHANNEL
                );
                assert_eq!(row.get::<i64>(2).expect("is_request"), 1);
                return;
            }
            let state = side.machine.peer(sender).ok().and_then(|peer| peer.state());
            assert!(
                Instant::now() < deadline,
                "timed out waiting for peer text '{text}'; peer state {state:?}"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    /// Whether this host declares a non-loopback interface address a local datagram can reach:
    /// the precondition for a direct pair on one host, where both machines dial the same
    /// declared addresses.
    fn local_direct_dial_possible() -> bool {
        for address in local_declared_addresses(0) {
            let ip = address.ip();
            let Ok(listener) = std::net::UdpSocket::bind(SocketAddr::new(ip, 0)) else {
                continue;
            };
            let Ok(target) = listener.local_addr() else {
                continue;
            };
            let any = if ip.is_ipv4() { "0.0.0.0:0" } else { "[::]:0" };
            let Ok(sender) = std::net::UdpSocket::bind(any) else {
                continue;
            };
            let _ = listener.set_read_timeout(Some(Duration::from_millis(200)));
            if sender.send_to(b"probe", target).is_err() {
                continue;
            }
            let mut buf = [0u8; 8];
            if matches!(listener.recv_from(&mut buf), Ok((4, _))) {
                return true;
            }
        }
        false
    }

    #[tokio::test]
    async fn a_local_beacon_pairs_two_machines_through_the_product_api() {
        let beacon = crate::peers::test_beacon::spawn();
        let url = "http://127.0.0.1/beacon.json";
        let first = side_on_beacon(&beacon, url).await;
        let second = side_on_beacon(&beacon, url).await;
        let first_api = crate::peers::api::Api::for_engine(&first.engine);
        let second_api = crate::peers::api::Api::for_engine(&second.engine);
        wait_for("both machines to register with the beacon", || {
            first.machine.state().registration == Some(mahbot_peers::peer::Registration::Registered)
                && second.machine.state().registration
                    == Some(mahbot_peers::peer::Registration::Registered)
        })
        .await;

        let invitation = first_api.invite(false).await.expect("create an invitation");
        let token = invitation
            .lines()
            .map(str::trim)
            .find(|line| line.starts_with("mahbot-invite:"))
            .expect("the invitation token")
            .to_string();
        let shown_again = first_api
            .invite(false)
            .await
            .expect("show the active invitation again");
        assert!(
            shown_again.contains(&token),
            "an active invitation is shown again, not replaced: {shown_again}"
        );
        second_api.accept(&token).expect("accept the invitation");
        let duplicate = second_api.accept(&token).expect("duplicate accept");
        assert!(
            duplicate.contains("already being paired"),
            "a duplicate accept does not start a second pairing: {duplicate}"
        );
        wait_for("both owners to be asked to confirm", || {
            !first.engine.pending.lock().unwrap_poison().is_empty()
                && !second.engine.pending.lock().unwrap_poison().is_empty()
        })
        .await;

        let answer = first_api.confirm(None).expect("confirm first");
        assert!(answer.contains("Confirmed"), "{answer}");
        let answer = second_api.confirm(None).expect("confirm second");
        assert!(answer.contains("Confirmed"), "{answer}");
        let first_fingerprint = first.machine.identity();
        let second_fingerprint = second.machine.identity();
        wait_for("both machines to record the pair", || {
            first
                .machine
                .state()
                .peers
                .iter()
                .any(|peer| peer.peer == second_fingerprint)
                && second
                    .machine
                    .state()
                    .peers
                    .iter()
                    .any(|peer| peer.peer == first_fingerprint)
        })
        .await;

        let used = second_api
            .accept(&token)
            .expect_err("a used invitation is refused");
        assert!(used.to_string().contains("already used"), "{used}");
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let first_list = first_api.list().await.expect("first list");
            let second_list = second_api.list().await.expect("second list");
            if first_list.contains(&second_fingerprint.to_string())
                && second_list.contains(&first_fingerprint.to_string())
            {
                assert!(
                    first_list.contains(&format!("{RIGHT_LABEL}: on")),
                    "{first_list}"
                );
                assert!(
                    second_list.contains(&format!("{RIGHT_LABEL}: on")),
                    "{second_list}"
                );
                assert!(!first_list.contains("stored state only"), "{first_list}");
                break;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for the paired peers in the list"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        first_api
            .describe(
                &second_fingerprint.to_string(),
                Some("Second"),
                Some("other owner's laptop"),
            )
            .await
            .expect("describe the peer");
        let listed = first_api.list().await.expect("list after describe");
        assert!(listed.contains("Second"), "{listed}");
        assert!(listed.contains("other owner's laptop"), "{listed}");

        start_peer_runner(&first, &second_fingerprint);
        start_peer_runner(&second, &first_fingerprint);
        let sent = first_api
            .send("Second", "hello over the local beacon")
            .await
            .expect("send over the local beacon");
        assert!(sent.contains("queued"), "{sent}");
        wait_for_peer_text(&second, &first_fingerprint, "hello over the local beacon").await;

        if local_direct_dial_possible() {
            drop(beacon);
            let sent = first_api
                .send("Second", "hello without the beacon")
                .await
                .expect("queue a direct message");
            assert!(sent.contains("queued"), "{sent}");
            wait_for_peer_text(&second, &first_fingerprint, "hello without the beacon").await;
        }

        first.engine.shutdown_now();
        second.engine.shutdown_now();
    }

    #[tokio::test]
    async fn fetch_beacon_uses_the_shared_url_screen() {
        let error = format!(
            "{:#}",
            fetch_beacon("file:///etc/passwd")
                .await
                .expect_err("file URL refused")
        );
        assert!(error.contains("file:// URLs are not allowed"), "{error}");
        let error = format!(
            "{:#}",
            fetch_beacon("http://169.254.169.254/latest/meta-data")
                .await
                .expect_err("link-local metadata refused")
        );
        assert!(error.contains("denied"), "{error}");
    }

    #[tokio::test]
    async fn fetch_beacon_reads_and_validates_a_local_beacon_document() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
            .await
            .expect("bind local beacon");
        let addr = listener.local_addr().expect("local address");
        let fingerprint = "cd".repeat(32);
        let body = format!("{{\"address\":\"127.0.0.1:4433\",\"fingerprint\":\"{fingerprint}\"}}");
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.expect("accept beacon request");
            let mut request = [0u8; 1024];
            let _ = socket.read(&mut request).await;
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
                 connection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = socket.write_all(response.as_bytes()).await;
        });
        let url = format!("http://{addr}/beacon.json");
        let beacon = fetch_beacon(&url).await.expect("fetch the local beacon");
        assert_eq!(beacon.address().to_string(), "127.0.0.1:4433");
        assert_eq!(beacon.pinned().to_string(), fingerprint);
        let error = format!(
            "{:#}",
            fetch_beacon(&url)
                .await
                .expect_err("the one-shot server is gone")
        );
        assert!(
            error.contains("fetching the beacon document from"),
            "{error}"
        );
    }
}
