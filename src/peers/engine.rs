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
use std::path::{Path, PathBuf};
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
use super::attachments;
use super::bridge::{PeerCallbacks, PeerStorage, PeersBridge, SystemMoment};
use super::rights::{self, MessagingRightState};
use super::store;
use super::store::ForgetCleanup;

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

/// How many weak gate entries may accumulate before dead ones are pruned.
const GATE_PRUNE_THRESHOLD: usize = 64;

/// The process-wide forget fence shared by boot-time inbound recovery and the peer service, so a
/// forget also fences work accepted before the service started.
static SERVICE_FENCE: OnceLock<Arc<PeerFence>> = OnceLock::new();

#[must_use]
pub(crate) fn service_fence() -> Arc<PeerFence> {
    SERVICE_FENCE
        .get_or_init(|| Arc::new(PeerFence::default()))
        .clone()
}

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
        let fence = service_fence();
        let bridge = match PeersBridge::spawn_with_fence(
            store.conn.clone(),
            root.clone(),
            wake.clone(),
            fence.clone(),
        ) {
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
            fence,
            handle,
            wake,
            library,
            root,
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

/// Per-peer forget fencing: a gate serializes a forget with that peer's reconcile, pairing and
/// preparation work, an accept gate fences incoming acceptance during cleanup without blocking the
/// bridge worker's library callbacks, and a sequence number fences work that started before a
/// forget. Per-peer entries are held weakly and stale forget marks are pruned once no tracked work
/// started before them remains, so the maps do not grow with peer churn.
#[derive(Clone)]
pub(crate) struct PeerFence {
    inner: Arc<PeerFenceInner>,
}

struct PeerFenceInner {
    gates: Mutex<HashMap<String, std::sync::Weak<tokio::sync::Mutex<()>>>>,
    accept_gates: Mutex<HashMap<String, std::sync::Weak<tokio::sync::RwLock<()>>>>,
    seq: AtomicU64,
    /// How many tracked pieces of work started at each sequence; zero entries are removed.
    active: Mutex<HashMap<u64, usize>>,
    forgotten_at: Mutex<HashMap<String, u64>>,
    /// Pairing ceremonies in flight, keyed by a unique session id.
    pairings: Mutex<HashMap<u64, PairingEntry>>,
    /// Next pairing session id.
    pairing_seq: AtomicU64,
}

struct PairingEntry {
    /// The forget sequence when the ceremony started.
    started: u64,
    /// The peer the ceremony is pairing with, once the owner confirmed it.
    peer: Option<String>,
}

impl Default for PeerFence {
    fn default() -> Self {
        Self {
            inner: Arc::new(PeerFenceInner {
                gates: Mutex::new(HashMap::new()),
                accept_gates: Mutex::new(HashMap::new()),
                seq: AtomicU64::new(0),
                active: Mutex::new(HashMap::new()),
                forgotten_at: Mutex::new(HashMap::new()),
                pairings: Mutex::new(HashMap::new()),
                pairing_seq: AtomicU64::new(0),
            }),
        }
    }
}

/// The per-peer forget gate held across a cleanup: the guard is the proof that the peer's forget
/// gate is held, so cleanup entry points cannot be called without it.
pub(crate) struct ForgetGate {
    peer: String,
    _guard: tokio::sync::OwnedMutexGuard<()>,
}

impl ForgetGate {
    #[track_caller]
    pub(crate) fn check_peer(&self, fp: &str) {
        assert_eq!(
            self.peer, fp,
            "the peer forget gate is held for another peer"
        );
    }
}

impl PeerFence {
    /// The per-peer async gate: held across a forget and across that peer's other work.
    #[must_use]
    pub(crate) fn gate(&self, fp: &str) -> Arc<tokio::sync::Mutex<()>> {
        Self::shared_gate(&self.inner.gates, fp, || tokio::sync::Mutex::new(()))
    }

    /// Hold the per-peer forget gate for one operation.
    pub(crate) async fn lock_forget_gate(&self, fp: &str) -> ForgetGate {
        let gate = self.gate(fp);
        let guard = gate.lock_owned().await;
        ForgetGate {
            peer: fp.to_string(),
            _guard: guard,
        }
    }

    /// The per-peer fence between incoming acceptance and forget: acceptance holds a read guard
    /// across staging and its row insert, while forget holds the write guard across cleanup.
    #[must_use]
    pub(crate) fn accept_gate(&self, fp: &str) -> Arc<tokio::sync::RwLock<()>> {
        Self::shared_gate(
            &self.inner.accept_gates,
            fp,
            || tokio::sync::RwLock::new(()),
        )
    }

    /// Record a pairing ceremony started at `started` and get the guard that clears the record
    /// when the ceremony's work ends.
    pub(crate) fn pairing_session(&self, started: u64) -> PairingSession {
        let id = self.inner.pairing_seq.fetch_add(1, Ordering::SeqCst) + 1;
        self.inner.pairings.lock().unwrap_poison().insert(
            id,
            PairingEntry {
                started,
                peer: None,
            },
        );
        PairingSession {
            fence: self.clone(),
            id,
        }
    }

    /// Note the peer the ceremony with session id `session` is pairing with.
    pub(crate) fn track_pairing_peer(&self, session: u64, fp: &str) {
        if let Some(entry) = self.inner.pairings.lock().unwrap_poison().get_mut(&session) {
            entry.peer = Some(fp.to_string());
        }
    }

    /// Whether a pairing ceremony with `fp` that started after its last forget is in flight.
    /// A ceremony that began before a forget is stale and cannot accept a zero-row delivery.
    #[must_use]
    pub(crate) fn pairing_with(&self, fp: &str) -> bool {
        let started: Vec<u64> = self
            .inner
            .pairings
            .lock()
            .unwrap_poison()
            .values()
            .filter(|entry| entry.peer.as_deref() == Some(fp))
            .map(|entry| entry.started)
            .collect();
        started
            .into_iter()
            .any(|started| !self.forgotten_since(fp, started))
    }

    /// Whether any pairing ceremony with `fp` is still in flight, stale or fresh. Reconcile leaves
    /// the peer to the ceremony's outcome instead of racing it.
    #[must_use]
    pub(crate) fn pairing_for(&self, fp: &str) -> bool {
        self.inner
            .pairings
            .lock()
            .unwrap_poison()
            .values()
            .any(|entry| entry.peer.as_deref() == Some(fp))
    }

    /// One weak per-peer gate entry, created on first use and pruned at the threshold.
    fn shared_gate<T>(
        gates: &Mutex<HashMap<String, std::sync::Weak<T>>>,
        fp: &str,
        make: impl FnOnce() -> T,
    ) -> Arc<T> {
        let mut gates = gates.lock().unwrap_poison();
        if let Some(gate) = gates.get(fp).and_then(std::sync::Weak::upgrade) {
            return gate;
        }
        if gates.len() >= GATE_PRUNE_THRESHOLD {
            gates.retain(|_, gate| gate.strong_count() > 0);
        }
        let gate = Arc::new(make());
        gates.insert(fp.to_string(), Arc::downgrade(&gate));
        gate
    }

    /// Start one piece of work whose later forget check must not be missed while it runs. The
    /// ticket keeps forget marks it started before alive until it drops.
    #[must_use]
    pub(crate) fn begin_work(&self) -> ForgetTicket {
        // Lock active before reading the sequence: prune_forgotten finds the earliest active start
        // under the same lock, so a work item that reads a pre-forget sequence is registered
        // before its forget mark can be pruned.
        let mut active = self.inner.active.lock().unwrap_poison();
        let started = self.inner.seq.load(Ordering::SeqCst);
        *active.entry(started).or_insert(0) += 1;
        drop(active);
        ForgetTicket {
            fence: self.clone(),
            started,
        }
    }

    /// Record that `fp` was forgotten now; the guard restores the previous mark unless committed.
    pub(crate) fn mark_forgotten<'a>(&'a self, fp: &str) -> ForgottenMark<'a> {
        let seq = self.inner.seq.fetch_add(1, Ordering::SeqCst) + 1;
        let previous = self
            .inner
            .forgotten_at
            .lock()
            .unwrap_poison()
            .insert(fp.to_string(), seq);
        ForgottenMark {
            fence: self,
            fp: fp.to_string(),
            previous,
            committed: false,
        }
    }

    /// Whether `fp` was forgotten after a piece of work that started at `started`.
    #[must_use]
    pub(crate) fn forgotten_since(&self, fp: &str, started: u64) -> bool {
        self.inner
            .forgotten_at
            .lock()
            .unwrap_poison()
            .get(fp)
            .is_some_and(|forgotten| *forgotten > started)
    }

    fn restore_forgotten(&self, fp: &str, previous: Option<u64>) {
        let mut forgotten = self.inner.forgotten_at.lock().unwrap_poison();
        if let Some(seq) = previous {
            forgotten.insert(fp.to_string(), seq);
        } else {
            forgotten.remove(fp);
        }
    }

    /// Drop marks no tracked work can still observe: a mark at or before the earliest active
    /// start is only visible to work that started no later than it, and none such is alive.
    fn prune_forgotten(&self) {
        let earliest = self
            .inner
            .active
            .lock()
            .unwrap_poison()
            .keys()
            .min()
            .copied();
        let mut forgotten = self.inner.forgotten_at.lock().unwrap_poison();
        if let Some(earliest) = earliest {
            forgotten.retain(|_, seq| *seq > earliest);
        } else {
            forgotten.clear();
        }
    }
}

/// A tracked start: dropping it releases the start so stale forget marks can be pruned.
pub(crate) struct ForgetTicket {
    fence: PeerFence,
    started: u64,
}

/// Clears a pairing ceremony's in-flight record on drop, so a panic cannot leave it behind.
pub(crate) struct PairingSession {
    fence: PeerFence,
    id: u64,
}

impl PairingSession {
    /// This ceremony's unique session id, for tracking the peer it pairs with.
    #[must_use]
    pub(crate) fn id(&self) -> u64 {
        self.id
    }
}

impl Drop for PairingSession {
    fn drop(&mut self) {
        self.fence
            .inner
            .pairings
            .lock()
            .unwrap_poison()
            .remove(&self.id);
    }
}

impl ForgetTicket {
    /// The forget sequence when this work started.
    #[must_use]
    pub(crate) fn started(&self) -> u64 {
        self.started
    }
}

impl Drop for ForgetTicket {
    fn drop(&mut self) {
        {
            let mut active = self.fence.inner.active.lock().unwrap_poison();
            if let Some(count) = active.get_mut(&self.started) {
                *count -= 1;
                if *count == 0 {
                    active.remove(&self.started);
                }
            }
        }
        self.fence.prune_forgotten();
    }
}

/// A forget mark that restores the previous fencing state when dropped uncommitted.
pub(crate) struct ForgottenMark<'a> {
    fence: &'a PeerFence,
    fp: String,
    previous: Option<u64>,
    committed: bool,
}

impl ForgottenMark<'_> {
    /// Keep the new mark: the peer really was forgotten. Advancing the sequence past the forget
    /// window also fences work that started while the forget was running.
    pub(crate) fn commit(mut self) {
        let seq = self.fence.inner.seq.fetch_add(1, Ordering::SeqCst) + 1;
        self.fence
            .inner
            .forgotten_at
            .lock()
            .unwrap_poison()
            .insert(self.fp.clone(), seq);
        self.committed = true;
        self.fence.prune_forgotten();
    }
}

impl Drop for ForgottenMark<'_> {
    fn drop(&mut self) {
        if !self.committed {
            self.fence.restore_forgotten(&self.fp, self.previous);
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
    /// The pairing session that will track this peer once the owner confirms.
    pub(crate) pairing_session: u64,
}

/// The shared engine state.
pub(crate) struct PeersEngine {
    pub(crate) conn: Connection,
    /// The storage root the engine keeps its peer files under.
    root: PathBuf,
    pub(crate) bridge: Arc<PeersBridge>,
    /// The shared per-peer forget fence.
    fence: Arc<PeerFence>,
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
    /// Serializes machine opens; a temporary machine holds it until it is dropped so a concurrent
    /// listener open cannot create a second live machine over the same identity and storage.
    machine_open: Arc<tokio::sync::Mutex<()>>,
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
    /// Why this machine cannot receive peer attachments, `None` while the directory is ready.
    incoming_attachments_error: Option<String>,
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
        fence: Arc<PeerFence>,
        service: tokio::runtime::Handle,
        wake: Wake,
        library: Arc<LibraryRuntime>,
        root: PathBuf,
    ) -> Self {
        let callbacks = Arc::new(PeerCallbacks::new(bridge.clone()));
        let storage = Arc::new(PeerStorage::new(bridge.clone()));
        Self {
            conn,
            root,
            bridge,
            fence,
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
                incoming_attachments_error: None,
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
            machine_open: Arc::new(tokio::sync::Mutex::new(())),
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

    /// The storage root the engine keeps its peer files under.
    #[must_use]
    pub(crate) fn storage_root(&self) -> &Path {
        &self.root
    }

    /// The shared forget fence.
    #[must_use]
    pub(crate) fn fence(&self) -> &PeerFence {
        &self.fence
    }

    /// Resolve any pending confirmation for `fp` negatively; a stale ceremony must not write.
    pub(crate) fn cancel_pending_for(&self, fp: &str) {
        if let Some(entry) = self.pending.lock().unwrap_poison().remove(fp) {
            let _ = entry.sender.send(false);
        }
    }

    /// Drop `fp` from the reconciled set so pairing it again reconciles from scratch.
    pub(crate) fn clear_reconciled(&self, fp: &str) {
        self.reconciled.lock().unwrap_poison().remove(fp);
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
        // List the outgoing rows before taking the library queue snapshot below: a row listed here
        // with a wire id was queued before the listing, so the later snapshot still carries that
        // wire id while the message is pending. A send queued after the listing is absent here,
        // so its fresh directory is unknown below and kept by the orphan-age rule.
        let rows = match store::outgoing_rows(&self.conn).await {
            Ok(rows) => Some(rows),
            Err(error) => {
                tracing::warn!(error = %error, "the outgoing peer attachments sweep failed");
                None
            }
        };
        let Some(pending) = library_pending(&self.conn, machine).await else {
            // Without every queue listed a queued row would look delivered.
            return;
        };
        // Queued rows without a recorded wire id keep their files until row retention deletes
        // them: their message may still sit in the library's queue after a failed wire-id write.
        let cutoff = (chrono::Utc::now()
            - chrono::Duration::seconds(store::OUTGOING_RETENTION_SECS))
        .to_rfc3339();
        if let Err(error) = store::sweep_outgoing(&self.conn, &cutoff, &pending).await {
            tracing::warn!(error = %error, "the outgoing peer message sweep failed");
        }
        let outgoing = rows.map(|rows| outgoing_dir_liveness(rows, &pending, &cutoff));
        let root = self.root.clone();
        // The directory sweeps read and remove many files: keep them off the supervisor's async
        // loop, like the library queue snapshot above.
        let _ = tokio::task::spawn_blocking(move || {
            attachments::sweep_incoming_dir(&root);
            if let Some((live, known)) = outgoing {
                attachments::sweep_outgoing_dirs(&root, &live, &known);
            }
        })
        .await;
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
            let paired_strings: HashSet<String> = paired.iter().map(ToString::to_string).collect();
            self.retry_orphan_cleanups(&machine, &paired_strings).await;
            for fingerprint in paired {
                let fingerprint_string = fingerprint.to_string();
                let cleanup = match store::forget_cleanup(&self.conn, &fingerprint_string).await {
                    Ok(cleanup) => cleanup,
                    Err(error) => {
                        tracing::warn!(
                            peer = %fingerprint_string,
                            error = %error,
                            "reading a peer's forget cleanup failed"
                        );
                        continue;
                    }
                };
                if self.fence().pairing_for(&fingerprint_string) {
                    // The ceremony that records this pair is still running; it reconciles a fresh
                    // pair itself and erases a stale one, so reconcile must not race it. A pending
                    // product cleanup still retries now instead of waiting for the ceremony's
                    // confirmation timeout; a stale erase waits for the ceremony's outcome.
                    if cleanup == Some(ForgetCleanup::Product) {
                        self.retry_pending_cleanup(&machine, &fingerprint).await;
                    }
                    continue;
                }
                if cleanup == Some(ForgetCleanup::ErasePair) {
                    // A stale library pair recorded after a forget: erase it and never reconcile.
                    self.retry_pending_cleanup(&machine, &fingerprint).await;
                    continue;
                }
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

    /// Retry durable cleanups whose peer is no longer paired in the library, so a product cleanup
    /// interrupted after the library forgot the peer still converges.
    async fn retry_orphan_cleanups(&self, machine: &Arc<Machine>, paired: &HashSet<String>) {
        let markers = match store::forget_cleanup_fingerprints(&self.conn).await {
            Ok(markers) => markers,
            Err(error) => {
                tracing::warn!(
                    error = %error,
                    "reading pending peer forget cleanups failed"
                );
                return;
            }
        };
        for fingerprint_string in markers {
            if paired.contains(&fingerprint_string) {
                continue;
            }
            let Some(fingerprint) = Fingerprint::from_hex(&fingerprint_string) else {
                continue;
            };
            self.retry_pending_cleanup(machine, &fingerprint).await;
        }
    }

    /// Retry a pending forget cleanup under the peer's forget gate; the marker stays for the next
    /// pass when the retry fails.
    async fn retry_pending_cleanup(&self, machine: &Arc<Machine>, fingerprint: &Fingerprint) {
        let gate = self
            .fence()
            .lock_forget_gate(&fingerprint.to_string())
            .await;
        super::forget::retry_cleanup_locked(self, machine, fingerprint, &gate).await;
    }

    /// Ensure a paired peer has its product row, the default messaging right when it was never
    /// granted, and (when `announce_name`) the naming ask when the peer is still unnamed. Runs
    /// once per peer per process (idempotent in the database, so a crash between pairing and this
    /// step is repaired on the next start).
    pub(crate) async fn reconcile_peer(
        self: &Arc<Self>,
        machine: &Arc<Machine>,
        fingerprint: &Fingerprint,
        announce_name: bool,
    ) -> Result<()> {
        let gate = self
            .fence()
            .lock_forget_gate(&fingerprint.to_string())
            .await;
        self.reconcile_peer_guarded(machine, fingerprint, announce_name, &gate)
            .await
    }

    /// Reconcile one peer under the forget gate the caller holds.
    async fn reconcile_peer_guarded(
        &self,
        machine: &Arc<Machine>,
        fingerprint: &Fingerprint,
        announce_name: bool,
        gate: &ForgetGate,
    ) -> Result<()> {
        let fp = fingerprint.to_string();
        if let Some(cleanup) = store::forget_cleanup(&self.conn, &fp).await? {
            if cleanup == ForgetCleanup::ErasePair && self.fence().pairing_for(&fp) {
                return Ok(());
            }
            // A forgotten peer awaiting cleanup: retry it and leave reconcile for a later pass
            // when it failed. A stale pair is never reconciled; a re-paired peer continues from a
            // clean product slate once its cleanup finishes.
            let cleaned =
                super::forget::run_cleanup_locked(self, machine, fingerprint, cleanup, gate).await;
            if !cleaned || cleanup == ForgetCleanup::ErasePair {
                return Ok(());
            }
        }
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
        store::ensure_peer_row(&self.conn, fp).await?;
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

    /// Mark a freshly re-paired peer for any leftover product cleanup from an earlier forget, or
    /// when it already has product records. The earlier pairing notice's dedupe id is cleared then
    /// so it cannot swallow this pairing's notice.
    async fn mark_leftover_cleanup(&self, fp: &str) {
        let marker_pending = match store::forget_cleanup(&self.conn, fp).await {
            Ok(cleanup) => cleanup.is_some(),
            Err(error) => {
                tracing::warn!(
                    peer = %fp,
                    error = %error,
                    "reading a re-paired peer's forget cleanup failed"
                );
                true
            }
        };
        let leftover = marker_pending
            || store::peer_has_records(&self.conn, fp)
                .await
                .unwrap_or(true);
        if leftover
            && let Err(error) =
                store::mark_forget_cleanup(&self.conn, fp, ForgetCleanup::Product).await
        {
            tracing::warn!(
                peer = %fp,
                error = %error,
                "marking a re-paired peer's leftover cleanup failed"
            );
        }
    }

    /// Finish a pending erase cleanup for a peer whose ceremony found it already paired; returns
    /// whether one was pending.
    async fn finish_pending_erase(
        &self,
        machine: &Arc<Machine>,
        peer: &Fingerprint,
        gate: &ForgetGate,
    ) -> bool {
        let fp = peer.to_string();
        if !matches!(
            store::forget_cleanup(&self.conn, &fp).await,
            Ok(Some(ForgetCleanup::ErasePair))
        ) {
            return false;
        }
        super::forget::run_cleanup_locked(self, machine, peer, ForgetCleanup::ErasePair, gate)
            .await;
        true
    }

    /// Called after a pairing ceremony reaches a terminal outcome or error.
    pub(crate) async fn pairing_finished(
        self: &Arc<Self>,
        machine: &Arc<Machine>,
        result: Result<mahbot_peers::peer::Outcome, mahbot_peers::peer::PairError>,
        report_error: bool,
        started: u64,
    ) {
        use mahbot_peers::peer::Outcome;
        let named_peer = pairing_result_peer(&result);
        let gate = match named_peer {
            Some(peer) => {
                let fp = peer.to_string();
                let gate = self.fence().lock_forget_gate(&fp).await;
                if self.fence().forgotten_since(&fp, started) {
                    // The ceremony recorded its library pair after the owner forgot the peer:
                    // erase the stale pair and its product state, keeping the marker for reconcile
                    // when the erase fails.
                    super::forget::run_cleanup_locked(
                        self,
                        machine,
                        &peer,
                        ForgetCleanup::ErasePair,
                        &gate,
                    )
                    .await;
                    return;
                }
                Some(gate)
            }
            None => None,
        };
        match result {
            Ok(Outcome::Paired { peer, .. }) => {
                let gate = gate.as_ref().expect("a paired outcome names its peer");
                self.mark_leftover_cleanup(&peer.to_string()).await;
                if let Err(error) = self
                    .reconcile_peer_guarded(machine, &peer, true, gate)
                    .await
                {
                    tracing::warn!(peer = %peer, error = %error, "failed to reconcile the newly paired peer");
                }
                self.notify.notify_waiters();
            }
            Ok(Outcome::AlreadyPaired { peer }) => {
                let gate = gate.as_ref().expect("a paired outcome names its peer");
                // A pending erase means a forget of this peer is still unfinished: finish it
                // instead of reporting the pair it is about to erase as unchanged.
                if self.finish_pending_erase(machine, &peer, gate).await {
                    self.notify.notify_waiters();
                    return;
                }
                if let Err(error) = self
                    .reconcile_peer_guarded(machine, &peer, false, gate)
                    .await
                {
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
                self.report_pair_failure(error, named_peer, report_error)
                    .await;
            }
        }
    }

    /// Report a finished ceremony's error: beacon state, attempt row, and the owner notice when
    /// this side reports failures.
    async fn report_pair_failure(
        &self,
        error: mahbot_peers::peer::PairError,
        named_peer: Option<Fingerprint>,
        report_error: bool,
    ) {
        if matches!(
            &error,
            mahbot_peers::peer::PairError::Beacon(_) | mahbot_peers::peer::PairError::NoBeacon
        ) {
            self.note_beacon_failure(&error.to_string());
        }
        if let Some(peer) = named_peer {
            let _ = store::record_peer_attempt(&self.conn, &peer.to_string()).await;
        }
        if !report_error {
            tracing::info!(error = %error, "the invitation ended without a pairing attempt");
            return;
        }
        let outcome = match &error {
            mahbot_peers::peer::PairError::InvitationSpent
            | mahbot_peers::peer::PairError::InvitationExpired => "The invitation is no \
                 longer valid — it was already used or expired; nothing new is paired. If it \
                 already completed, the existing pair and its rights are unchanged."
                .to_string(),
            error => {
                let hint = if matches!(error, mahbot_peers::peer::PairError::Closed { .. }) {
                    " Clear the pairing lock with the `peers` tool action `unlock` and try again."
                } else {
                    ""
                };
                format!("Pairing did not complete: {error}. Nothing is paired.{hint}")
            }
        };
        self.pair_outcome_notice(outcome).await;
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

    /// Open a listener machine and publish its attachment state, for tests that drive the
    /// supervisor's open directly.
    #[cfg(test)]
    pub(crate) async fn open_machine(&self, beacon: Option<BeaconConfig>) -> Result<Arc<Machine>> {
        let _open = self.machine_open.lock().await;
        self.open_machine_locked(beacon, true).await
    }

    /// The running listener's machine, or a temporary one opened under the machine-open lock
    /// while no listener runs. A temporary machine holds that lock until dropped, so a listener
    /// opening meanwhile waits instead of creating a second live machine over the same identity
    /// and storage, and its open never publishes over the listener's attachment state.
    pub(crate) async fn local_machine(&self) -> Result<LocalMachine> {
        if let Ok(machine) = self.ready_machine() {
            return Ok(LocalMachine::Running(machine));
        }
        let open = self.machine_open.clone().lock_owned().await;
        if let Ok(machine) = self.ready_machine() {
            return Ok(LocalMachine::Running(machine));
        }
        tracing::info!(
            "the peer listener is not running; opening a temporary machine for a local operation"
        );
        let machine = self.open_machine_locked(None, false).await?;
        Ok(LocalMachine::Temporary(TemporaryMachine {
            machine,
            _open: open,
        }))
    }

    async fn open_machine_locked(
        &self,
        beacon: Option<BeaconConfig>,
        publish_status: bool,
    ) -> Result<Arc<Machine>> {
        let storage = self.storage.clone();
        let callbacks = self.callbacks.clone();
        let rights = rights::rights_config()?;
        let binding = rights::binding()?;
        let (attachments_dir, attachments_error) = match attachments::ensure_incoming_dir(
            &self.root,
        ) {
            Ok(dir) => (Some(dir), None),
            Err(error) => {
                tracing::warn!(
                    error = %error,
                    "the peer attachments directory is unavailable; incoming attachments will be refused"
                );
                (None, Some(error.to_string()))
            }
        };
        if publish_status {
            self.status
                .lock()
                .unwrap_poison()
                .incoming_attachments_error = attachments_error;
        }
        self.library
            .handle()
            .spawn(async move {
                open_machine_on_runtime(
                    storage,
                    callbacks,
                    beacon,
                    rights,
                    binding,
                    attachments_dir,
                )
                .await
            })
            .await
            .map_err(|error| anyhow!("the peer machine open task failed: {error}"))?
    }

    /// Why this machine cannot receive peer attachments, `None` while its directory is ready.
    #[must_use]
    pub(crate) fn incoming_attachments_unavailable(&self) -> Option<String> {
        self.status
            .lock()
            .unwrap_poison()
            .incoming_attachments_error
            .clone()
    }
}

/// A machine to run one local operation against: the listener's running machine when there is
/// one, otherwise a temporary machine holding the machine-open lock until it is dropped.
pub(crate) enum LocalMachine {
    Running(Arc<Machine>),
    Temporary(TemporaryMachine),
}

impl LocalMachine {
    #[must_use]
    pub(crate) fn machine(&self) -> &Arc<Machine> {
        match self {
            Self::Running(machine) => machine,
            Self::Temporary(temporary) => temporary.machine(),
        }
    }
}

/// A temporary machine kept alive together with the machine-open lock it was opened under; its
/// fields drop in order, so the machine closes before the lock is released.
pub(crate) struct TemporaryMachine {
    machine: Arc<Machine>,
    _open: tokio::sync::OwnedMutexGuard<()>,
}

impl TemporaryMachine {
    #[must_use]
    fn machine(&self) -> &Arc<Machine> {
        &self.machine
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
        let (machine, generation) = {
            // Hold the machine-open lock through publication so a local temporary open cannot
            // see no running machine between this open and set_machine.
            let _open = self.engine.machine_open.lock().await;
            match self.engine.open_machine_locked(beacon, true).await {
                Ok(machine) => {
                    self.serial += 1;
                    let generation = self.serial;
                    self.generation = generation;
                    self.engine
                        .set_machine(machine.clone(), generation, url, has_beacon);
                    self.open_attempted_at = None;
                    (machine, generation)
                }
                Err(error) => {
                    let detail = format!("{error:#}");
                    tracing::warn!(error = %detail, "the peer listener failed to open");
                    self.engine.set_machine_unavailable(&detail);
                    return;
                }
            }
        };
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
    attachments_dir: Option<PathBuf>,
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
        if let Some(dir) = attachments_dir {
            config = config.attachments(dir);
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

/// The wire ids still queued by the library for every peer this machine knows, or `None` when the
/// peer list or any peer's queue could not be read: an incomplete listing must never make a
/// queued message look delivered.
async fn library_pending(conn: &Connection, machine: &Arc<Machine>) -> Option<HashSet<String>> {
    let state = machine.state();
    if state.unread.is_some()
        || state.trouble.is_some()
        || state.peers.iter().any(|peer| peer.trouble.is_some())
    {
        return None;
    }
    let mut fingerprints: Vec<Fingerprint> =
        state.peers.into_iter().map(|peer| peer.peer).collect();
    for row in store::list_peers(conn).await.ok()? {
        if let Some(fingerprint) = Fingerprint::from_hex(&row.fingerprint)
            && !fingerprints.contains(&fingerprint)
        {
            fingerprints.push(fingerprint);
        }
    }
    let machine = machine.clone();
    tokio::task::spawn_blocking(move || -> Option<HashSet<String>> {
        let mut pending = HashSet::new();
        for peer in fingerprints {
            let envelopes = machine.messages().pending(&peer).ok()?;
            for envelope in envelopes {
                pending.insert(envelope.wire_id());
            }
        }
        Some(pending)
    })
    .await
    .ok()
    .flatten()
}

/// Split the outgoing rows into the directories still keeping attachments and every row's
/// directory name; the liveness rule itself is [`store::OutgoingRow::keeps_attachments`].
fn outgoing_dir_liveness(
    rows: Vec<store::OutgoingRow>,
    pending: &HashSet<String>,
    retention_cutoff: &str,
) -> (HashSet<String>, HashSet<String>) {
    let mut live = HashSet::new();
    let mut known = HashSet::new();
    for row in rows {
        if row.keeps_attachments(pending, retention_cutoff) {
            live.insert(row.id.clone());
        }
        known.insert(row.id);
    }
    (live, known)
}

/// The peer a pairing result names, when it names one.
fn pairing_result_peer(
    result: &Result<mahbot_peers::peer::Outcome, mahbot_peers::peer::PairError>,
) -> Option<Fingerprint> {
    use mahbot_peers::peer::Outcome;
    match result {
        Ok(
            Outcome::Paired { peer, .. }
            | Outcome::AlreadyPaired { peer }
            | Outcome::Rejected { peer }
            | Outcome::PeerRejected { peer },
        ) => Some(*peer),
        Ok(_) => None,
        Err(error) => pair_error_peer(error),
    }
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
    let root = tmp.path().to_path_buf();
    let fence = Arc::new(PeerFence::default());
    let bridge = PeersBridge::spawn_with_fence(
        store.conn.clone(),
        root.clone(),
        wake.clone(),
        fence.clone(),
    )
    .expect("spawn the storage bridge");
    let library = LibraryRuntime::spawn().expect("spawn the library runtime");
    let engine = Arc::new(PeersEngine::new(
        store.conn, bridge, fence, handle, wake, library, root,
    ));
    (engine, tmp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::peers::MESSAGING_RIGHT;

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
    async fn a_blocked_attachments_dir_is_reported_as_unavailable() {
        let (engine, tmp) = test_engine().await;
        let peers_dir = tmp.path().join("peers");
        std::fs::create_dir_all(&peers_dir).expect("create peers dir");
        std::fs::write(peers_dir.join("attachments"), b"blocked").expect("block attachments dir");
        let machine = engine
            .open_machine(None)
            .await
            .expect("open the machine without incoming attachments");
        engine.set_machine(machine, 1, "https://example.invalid/beacon.json", false);
        assert!(engine.ready_machine().is_ok());
        assert!(
            engine.incoming_attachments_unavailable().is_some(),
            "the blocked attachments directory is reported"
        );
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
                0,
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
                pairing_session: 0,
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

    async fn wait_until<T>(
        what: &str,
        timeout: Duration,
        mut probe: impl AsyncFnMut() -> Option<T>,
    ) -> T {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(value) = probe().await {
                return value;
            }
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
        let what = format!("peer text '{text}'");
        wait_until(&what, Duration::from_secs(20), async || {
            let rows = side
                .engine
                .conn
                .query(
                    "SELECT sender, channel, is_request FROM messages WHERE text = ?1",
                    crate::db::params![text],
                )
                .await
                .expect("read delivered peer messages");
            let row = rows.first()?;
            assert_eq!(
                row.get::<String>(0).expect("sender"),
                crate::agent_messages::peer_sender(&sender.to_string())
            );
            assert_eq!(
                row.get::<String>(1).expect("channel"),
                crate::peers::PEER_CHANNEL
            );
            assert_eq!(row.get::<i64>(2).expect("is_request"), 1);
            Some(())
        })
        .await;
    }

    fn wire_id_from_answer(answer: &str) -> String {
        answer
            .split("(peer message id ")
            .nth(1)
            .and_then(|rest| rest.split(')').next())
            .expect("the send answer names the wire id")
            .to_string()
    }

    async fn wait_for_queued_row(side: &BeaconSide, inbound_id: &str) -> (String, Option<String>) {
        let what = format!("queued peer row {inbound_id}");
        wait_until(&what, Duration::from_secs(20), async || {
            let rows = side
                .engine
                .conn
                .query(
                    "SELECT status, text, work FROM messages WHERE inbound_id = ?1",
                    crate::db::params![inbound_id],
                )
                .await
                .expect("read delivered peer message");
            let row = rows.first()?;
            (row.get::<String>(0).ok()? == "queued").then(|| {
                (
                    row.get::<String>(1).expect("text"),
                    row.get::<Option<String>>(2).expect("work"),
                )
            })
        })
        .await
    }

    async fn wait_for_prepared_attachment_row(
        side: &BeaconSide,
        inbound_id: &str,
    ) -> (String, serde_json::Value) {
        let (text, work) = wait_for_queued_row(side, inbound_id).await;
        let work = work.expect("prepared row work");
        (text, serde_json::from_str(&work).expect("work JSON"))
    }

    async fn wait_for_peer_notice(side: &BeaconSide) -> String {
        wait_until(
            "a delivery failure notice",
            Duration::from_secs(20),
            async || {
                let rows = side
                    .engine
                    .conn
                    .query(
                        "SELECT text FROM messages WHERE inbound_id LIKE 'peer-outcome:%' LIMIT 1",
                        (),
                    )
                    .await
                    .expect("read peer outcome notice");
                rows.first()
                    .map(|row| row.get::<String>(0).expect("notice text"))
            },
        )
        .await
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

    struct PairedSides {
        first: BeaconSide,
        second: BeaconSide,
        first_api: crate::peers::api::Api,
        second_api: crate::peers::api::Api,
        first_fingerprint: Fingerprint,
        second_fingerprint: Fingerprint,
    }

    async fn pair_sides(beacon: &crate::peers::test_beacon::TestBeacon, url: &str) -> PairedSides {
        let first = side_on_beacon(beacon, url).await;
        let second = side_on_beacon(beacon, url).await;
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

        let used = wait_until(
            "the used invitation to be refused",
            Duration::from_secs(10),
            async || match second_api.accept(&token) {
                Ok(message) if message.contains("already being paired") => None,
                Ok(message) => panic!("a used invitation was accepted: {message}"),
                Err(error) => Some(error),
            },
        )
        .await;
        assert!(used.to_string().contains("already used"), "{used}");
        let (first_list, second_list) = wait_until(
            "the paired peers in the list",
            Duration::from_secs(10),
            async || {
                let first_list = first_api.list().await.expect("first list");
                let second_list = second_api.list().await.expect("second list");
                (first_list.contains(&second_fingerprint.to_string())
                    && second_list.contains(&first_fingerprint.to_string()))
                .then_some((first_list, second_list))
            },
        )
        .await;
        assert!(
            first_list.contains(&format!("{MESSAGING_RIGHT}: on")),
            "{first_list}"
        );
        assert!(
            second_list.contains(&format!("{MESSAGING_RIGHT}: on")),
            "{second_list}"
        );
        assert!(!first_list.contains("stored state only"), "{first_list}");
        assert!(!first_list.contains("route:"), "{first_list}");

        PairedSides {
            first,
            second,
            first_api,
            second_api,
            first_fingerprint,
            second_fingerprint,
        }
    }

    async fn running_paired_sides() -> (crate::peers::test_beacon::TestBeacon, PairedSides) {
        let beacon = crate::peers::test_beacon::spawn();
        let url = "http://127.0.0.1/beacon.json";
        let paired = pair_sides(&beacon, url).await;
        paired
            .first_api
            .describe(
                &paired.second_fingerprint.to_string(),
                Some("Second"),
                Some("other owner's laptop"),
            )
            .await
            .expect("describe the peer");
        start_peer_runner(&paired.first, &paired.second_fingerprint);
        start_peer_runner(&paired.second, &paired.first_fingerprint);
        (beacon, paired)
    }

    async fn invite_and_confirm_again(
        first: &BeaconSide,
        first_api: &crate::peers::api::Api,
        second: &BeaconSide,
        second_api: &crate::peers::api::Api,
    ) {
        let invitation = first_api.invite(true).await.expect("fresh invitation");
        let token = invitation
            .lines()
            .map(str::trim)
            .find(|line| line.starts_with("mahbot-invite:"))
            .expect("the fresh invitation token")
            .to_string();
        second_api
            .accept(&token)
            .expect("accept the fresh invitation");
        wait_for("both owners to be asked to confirm again", || {
            !first.engine.pending.lock().unwrap_poison().is_empty()
                && !second.engine.pending.lock().unwrap_poison().is_empty()
        })
        .await;
        assert!(
            first_api
                .confirm(None)
                .expect("confirm first")
                .contains("Confirmed")
        );
        assert!(
            second_api
                .confirm(None)
                .expect("confirm second")
                .contains("Confirmed")
        );
    }

    async fn wait_for_fresh_pairing(
        first: &BeaconSide,
        first_api: &crate::peers::api::Api,
        second_fingerprint: &Fingerprint,
        old_notice: i64,
    ) {
        let listed = wait_until(
            "the re-paired peer listed fresh with messaging on",
            Duration::from_secs(10),
            async || {
                let listed = first_api.list().await.expect("list after re-pairing");
                (listed.contains(&second_fingerprint.to_string())
                    && listed.contains("unnamed peer")
                    && listed.contains(&format!("{MESSAGING_RIGHT}: on")))
                .then_some(listed)
            },
        )
        .await;
        assert!(
            !listed.contains("Second"),
            "the stale row was cleaned before reconciling the fresh pair: {listed}"
        );
        let fresh = store::peer_by_fingerprint(&first.engine.conn, &second_fingerprint.to_string())
            .await
            .expect("read the fresh row")
            .expect("the fresh product row exists");
        assert!(fresh.name.is_none());
        assert!(fresh.messaging);
        let new_notice = wait_until(
            "the new pairing-completed notice",
            Duration::from_secs(10),
            async || {
                first
                    .engine
                    .conn
                    .query(
                        "SELECT id FROM messages WHERE inbound_id = ?1",
                        crate::db::params![format!("peer-paired:{second_fingerprint}")],
                    )
                    .await
                    .expect("read the new pairing notice")
                    .first()
                    .map(|row| row.get::<i64>(0).unwrap())
            },
        )
        .await;
        assert_ne!(
            new_notice, old_notice,
            "the earlier pairing notice must not swallow the new one"
        );
        let old = first
            .engine
            .conn
            .query(
                "SELECT inbound_id FROM messages WHERE id = ?1",
                crate::db::params![old_notice],
            )
            .await
            .expect("read the old pairing notice");
        assert_eq!(old.len(), 1, "the earlier pairing notice stays in history");
        assert_eq!(old[0].get::<Option<String>>(0).unwrap(), None);
    }

    async fn wait_prepared_model(
        receiver: &BeaconSide,
        sender_fp: &Fingerprint,
        sent: &str,
    ) -> (String, crate::util::ModelText) {
        let wire_id = wire_id_from_answer(sent);
        let inbound_id = format!("peer-in:{sender_fp}:{wire_id}");
        let (row_text, work) = wait_for_prepared_attachment_row(receiver, &inbound_id).await;
        let model = crate::util::ModelText::from_json(&work["parts"][0]["model"])
            .expect("prepared model segments");
        (row_text, model)
    }

    fn admin_uploads() -> PathBuf {
        crate::users::personal_workspace_path(crate::users::ADMIN_USER_NAME)
            .join(crate::users::UPLOADS_DIR)
    }

    async fn send_with_markers(
        api: &crate::peers::api::Api,
        workspace: &Path,
        markers: &str,
        text: &str,
    ) -> String {
        let message = if text.is_empty() {
            markers.to_string()
        } else {
            format!("{markers}\n{text}")
        };
        let roots = [workspace.to_path_buf()];
        let rule = crate::channels::marker_rule::MarkerRule::new(true, &roots);
        let sent = api
            .send("Second", &message, &rule)
            .await
            .expect("send attachments");
        assert!(sent.contains("queued"), "{sent}");
        sent
    }

    #[tokio::test]
    async fn a_local_beacon_pairs_two_machines_and_exchanges_text() {
        let (
            _beacon,
            PairedSides {
                first,
                second,
                first_api,
                first_fingerprint,
                ..
            },
        ) = running_paired_sides().await;

        let listed = wait_until(
            "the live route in the list",
            Duration::from_secs(10),
            async || {
                let listed = first_api.list().await.expect("list after describe");
                (listed.contains("\n  route: direct")
                    || listed.contains("\n  route: via the beacon"))
                .then_some(listed)
            },
        )
        .await;
        assert!(listed.contains("Second"), "{listed}");
        assert!(listed.contains("other owner's laptop"), "{listed}");
        assert!(
            listed.contains(&format!("{MESSAGING_RIGHT}: on")),
            "{listed}"
        );
        let sent = first_api
            .send(
                "Second",
                "hello over the local beacon",
                &crate::channels::marker_rule::MarkerRule::new(true, &[]),
            )
            .await
            .expect("send over the local beacon");
        assert!(sent.contains("queued"), "{sent}");
        wait_for_peer_text(&second, &first_fingerprint, "hello over the local beacon").await;

        let error = first_api
            .send(
                "Second",
                "[FILE:missing.txt]",
                &crate::channels::marker_rule::MarkerRule::new(true, &[]),
            )
            .await
            .expect_err("nothing left to send is refused");
        assert!(
            error.to_string().starts_with("Nothing was sent to Second"),
            "{error}"
        );

        if local_direct_dial_possible() {
            drop(_beacon);
            let sent = first_api
                .send(
                    "Second",
                    "hello without the beacon",
                    &crate::channels::marker_rule::MarkerRule::new(true, &[]),
                )
                .await
                .expect("queue a direct message");
            assert!(sent.contains("queued"), "{sent}");
            wait_for_peer_text(&second, &first_fingerprint, "hello without the beacon").await;
        }
        first.engine.shutdown_now();
        second.engine.shutdown_now();
    }

    #[tokio::test]
    async fn a_local_beacon_gates_text_and_attachments_by_the_messaging_right() {
        let (
            _beacon,
            PairedSides {
                first,
                second,
                first_api,
                second_api,
                first_fingerprint,
                ..
            },
        ) = running_paired_sides().await;

        let suffix = crate::generate_id();
        let ws = tempfile::TempDir::new().expect("attachment workspace");
        let uploads = admin_uploads();
        let receiver_rows = || async {
            let rows = second
                .engine
                .conn
                .query(
                    "SELECT COUNT(*) FROM messages WHERE sender = ?1",
                    crate::db::params![crate::agent_messages::peer_sender(
                        &first_fingerprint.to_string()
                    )],
                )
                .await
                .expect("count delivered peer rows");
            rows[0].get::<i64>(0).unwrap()
        };
        let rows_before_revoke = receiver_rows().await;
        let revoked = second_api
            .revoke(&first_fingerprint.to_string(), None)
            .await
            .expect("revoke messaging");
        assert!(revoked.contains("Revoked"), "{revoked}");
        let blocked = ws.path().join(format!("blocked-{suffix}.txt"));
        std::fs::write(&blocked, b"blocked body").expect("write blocked report");
        send_with_markers(
            &first_api,
            ws.path(),
            &format!("[FILE:{}]", blocked.display()),
            "",
        )
        .await;
        let notice = wait_for_peer_notice(&first).await;
        assert!(notice.contains("not delivered"), "{notice}");
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(
            receiver_rows().await,
            rows_before_revoke,
            "a revoked receiver records no new row"
        );

        let granted = second_api
            .grant(&first_fingerprint.to_string(), None)
            .await
            .expect("grant messaging again");
        assert!(granted.contains("Granted"), "{granted}");
        let sent = first_api
            .send(
                "Second",
                "hello after grant",
                &crate::channels::marker_rule::MarkerRule::new(true, &[]),
            )
            .await
            .expect("send after grant");
        assert!(sent.contains("queued"), "{sent}");
        wait_for_peer_text(&second, &first_fingerprint, "hello after grant").await;

        let regranted = ws.path().join(format!("regranted-{suffix}.txt"));
        std::fs::write(&regranted, b"after grant body").expect("write regranted report");
        let sent = send_with_markers(
            &first_api,
            ws.path(),
            &format!("[FILE:{}]", regranted.display()),
            "after grant with attachment",
        )
        .await;
        assert!(sent.contains("Attached files: 1."), "{sent}");
        let (row_text, model) = wait_prepared_model(&second, &first_fingerprint, &sent).await;
        assert!(
            row_text.contains("after grant with attachment"),
            "{row_text}"
        );
        assert!(
            model
                .plain()
                .contains(&format!("[FILE:{}", uploads.display())),
            "{}",
            model.plain()
        );
        first.engine.shutdown_now();
        second.engine.shutdown_now();
    }

    #[tokio::test]
    async fn a_local_beacon_carries_attachments_and_keeps_literal_markers_inert() {
        let (
            _beacon,
            PairedSides {
                first,
                second,
                first_api,
                first_fingerprint,
                ..
            },
        ) = running_paired_sides().await;

        let ws = tempfile::TempDir::new().expect("attachment workspace");
        let suffix = crate::generate_id();
        let photo_path = ws.path().join(format!("photo-{suffix}.png"));
        let report_path = ws.path().join(format!("report-{suffix}.txt"));
        std::fs::write(&photo_path, crate::util::test::solid_png(2, 2)).expect("write photo");
        std::fs::write(&report_path, b"report body").expect("write report");
        let uploads = admin_uploads();
        let markers = format!(
            "[IMAGE:{}]\n[FILE:{}]",
            photo_path.display(),
            report_path.display()
        );
        let sent =
            send_with_markers(&first_api, ws.path(), &markers, "hello with attachments").await;
        assert!(sent.contains("Attached files: 2."), "{sent}");
        let (row_text, model) = wait_prepared_model(&second, &first_fingerprint, &sent).await;
        assert!(row_text.contains("hello with attachments"), "{row_text}");
        let plain = model.plain();
        assert!(plain.contains("[IMAGE:data:image/png;base64,"), "{plain}");
        assert!(plain.contains("hello with attachments"), "{plain}");
        assert!(
            !plain.contains(&photo_path.display().to_string())
                && !plain.contains(&report_path.display().to_string()),
            "the sender's marker paths are replaced by the enriched attachments: {plain}"
        );
        assert!(
            plain.contains(&format!("[FILE:{}", uploads.display())),
            "{plain}"
        );
        assert!(
            model.segments().iter().any(|segment| {
                segment.trust == crate::util::model_text::Trust::Untrusted
                    && segment.text.contains("hello with attachments")
            }),
            "peer text reaches the model as untrusted segments"
        );

        // An attachments-only message (no peer text) is accepted and enriched too.
        let only_path = ws.path().join(format!("only-{suffix}.txt"));
        std::fs::write(&only_path, b"only body").expect("write only report");
        let sent = send_with_markers(
            &first_api,
            ws.path(),
            &format!("[FILE:{}]", only_path.display()),
            "",
        )
        .await;
        let (only_text, only_model) = wait_prepared_model(&second, &first_fingerprint, &sent).await;
        assert!(only_text.contains("[FILE:"), "{only_text}");
        assert!(
            only_model
                .plain()
                .contains(&format!("[FILE:{}", uploads.display())),
            "{}",
            only_model.plain()
        );

        // A literal marker in the peer's text is never resolved: send it untouched from the
        // sender's message store so the sender's own marker parser does not strip it.
        let inert_text = "inert [FILE:/etc/hosts] stays text";
        let inert_reference = format!("{:032x}", rand::random::<u128>());
        let second_fingerprint = second.machine.identity();
        store::insert_outgoing(
            &first.engine.conn,
            &second_fingerprint.to_string(),
            &inert_reference,
            inert_text,
            &[],
        )
        .await
        .expect("insert the literal-marker outgoing row");
        let envelope = PeersEngine::run_on_machine(first.machine.clone(), {
            let reference = inert_reference.clone();
            move |machine| {
                machine
                    .send(&second_fingerprint, reference)
                    .map_err(|error| anyhow::anyhow!("{error}"))
            }
        })
        .await
        .expect("queue the literal-marker message");
        let inert_inbound = format!("peer-in:{first_fingerprint}:{}", envelope.wire_id());
        let (delivered_text, delivered_work) = wait_for_queued_row(&second, &inert_inbound).await;
        assert!(
            crate::channels::marker_rule::markers_in_text(&delivered_text).is_empty(),
            "peer text never becomes a live marker: {delivered_text}"
        );
        assert_eq!(
            crate::channels::marker_rule::unescape_markers(&delivered_text).replace('\u{2061}', ""),
            inert_text,
            "the display reads as the peer wrote it"
        );
        assert!(
            delivered_work.is_none(),
            "a text-only peer message carries no work or attachments"
        );

        // The body limit is checked before attachments are copied or fetched.
        let outgoing_root = first.engine.storage_root().join("peers").join("outgoing");
        let dirs_before = std::fs::read_dir(&outgoing_root)
            .map(|entries| entries.count())
            .unwrap_or(0);
        let oversized = format!(
            "{}[FILE:{}]",
            "x".repeat(mahbot_peers::peer::MAX_BODY_BYTES),
            report_path.display()
        );
        let roots = [ws.path().to_path_buf()];
        let rule = crate::channels::marker_rule::MarkerRule::new(true, &roots);
        let error = first_api
            .send("Second", &oversized, &rule)
            .await
            .expect_err("an over-limit message is refused");
        assert!(error.to_string().contains("body limit"), "{error}");
        assert_eq!(
            std::fs::read_dir(&outgoing_root)
                .map(|entries| entries.count())
                .unwrap_or(0),
            dirs_before,
            "an over-limit send creates no outgoing attachment directory"
        );
        first.engine.shutdown_now();
        second.engine.shutdown_now();
    }

    #[tokio::test]
    #[serial_test::serial(ffmpeg_live, ffmpeg_releases)]
    async fn a_local_beacon_delivers_audio_video_and_voice_attachments() {
        let (
            _beacon,
            PairedSides {
                first,
                second,
                first_api,
                first_fingerprint,
                ..
            },
        ) = running_paired_sides().await;

        let ws = tempfile::TempDir::new().expect("media workspace");
        let suffix = crate::generate_id();
        let audio_path = ws.path().join(format!("sound-{suffix}.oga"));
        let video_path = ws.path().join(format!("clip-{suffix}.mp4"));
        let voice_path = ws.path().join(format!("voice-{suffix}.oga"));
        std::fs::write(&audio_path, b"fake audio content").expect("write audio");
        let mp4_header: &[u8] = &[
            0x00, 0x00, 0x00, 0x18, 0x66, 0x74, 0x79, 0x70, 0x69, 0x73, 0x6F, 0x6D, 0x00, 0x00,
            0x00, 0x00, 0x69, 0x73, 0x6F, 0x6D, 0x69, 0x73, 0x6F, 0x32,
        ];
        std::fs::write(&video_path, mp4_header).expect("write video");
        std::fs::write(&voice_path, b"fake voice content").expect("write voice");
        let markers = format!(
            "[AUDIO:{}]\n[VIDEO:{}]\n[VOICE:{}]",
            audio_path.display(),
            video_path.display(),
            voice_path.display()
        );
        let sent = send_with_markers(&first_api, ws.path(), &markers, "media from peer").await;
        assert!(sent.contains("Attached files: 3."), "{sent}");
        let wire_id = wire_id_from_answer(&sent);
        let inbound_id = format!("peer-in:{first_fingerprint}:{wire_id}");
        let (row_text, work) = wait_for_prepared_attachment_row(&second, &inbound_id).await;
        assert!(row_text.contains("media from peer"), "{row_text}");
        let model = crate::util::ModelText::from_json(&work["parts"][0]["model"])
            .expect("prepared model segments");
        let plain = model.plain();
        assert_eq!(
            plain.matches("[Saved audio:").count(),
            2,
            "both the audio and the voice attachment are saved: {plain}"
        );
        assert!(plain.contains("[Saved video:"), "{plain}");
        assert!(plain.contains("media from peer"), "{plain}");
        assert!(
            !plain.contains(&audio_path.display().to_string())
                && !plain.contains(&video_path.display().to_string())
                && !plain.contains(&voice_path.display().to_string()),
            "the sender's marker paths are replaced by the enriched attachments: {plain}"
        );
        assert!(
            model.segments().iter().any(|segment| {
                segment.trust == crate::util::model_text::Trust::Untrusted
                    && segment.text.contains("media from peer")
            }),
            "peer text reaches the model as untrusted segments"
        );
        first.engine.shutdown_now();
        second.engine.shutdown_now();
    }

    #[test]
    fn outgoing_dir_liveness_keeps_queued_rows_until_the_library_no_longer_carries_them() {
        let now = chrono::Utc::now();
        let recent = (now - chrono::Duration::days(29)).to_rfc3339();
        let stale = (now - chrono::Duration::days(31)).to_rfc3339();
        let cutoff = (now - chrono::Duration::days(30)).to_rfc3339();
        let row =
            |id: &str, wire: Option<&str>, state: &str, created_at: &str| store::OutgoingRow {
                id: id.to_string(),
                envelope_id: wire.map(str::to_string),
                state: state.to_string(),
                created_at: created_at.to_string(),
                settled_at: None,
            };
        let rows = vec![
            row("queued-pending", Some("wire-pending"), "queued", &stale),
            row("queued-unlinked-recent", None, "queued", &recent),
            row("queued-unlinked-stale", None, "queued", &stale),
            row("queued-delivered", Some("wire-gone"), "queued", &stale),
            row("failed", Some("wire-pending"), "failed", &stale),
        ];
        let pending: HashSet<String> = ["wire-pending".to_string()].into_iter().collect();
        let (live, known) = outgoing_dir_liveness(rows, &pending, &cutoff);
        assert!(live.contains("queued-pending"));
        assert!(live.contains("queued-unlinked-recent"));
        assert!(!live.contains("queued-unlinked-stale"));
        assert!(!live.contains("queued-delivered"));
        assert!(!live.contains("failed"));
        assert_eq!(known.len(), 5);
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

    #[tokio::test]
    async fn forgetting_a_peer_removes_it_from_the_list_and_repairing_starts_fresh() {
        let (
            _beacon,
            PairedSides {
                first,
                second,
                first_api,
                second_api,
                first_fingerprint,
                second_fingerprint,
            },
        ) = running_paired_sides().await;

        let listed = first_api.list().await.expect("list");
        assert!(listed.contains("Second"), "{listed}");
        assert!(listed.contains(&second_fingerprint.to_string()), "{listed}");
        let attempts: i64 = first
            .engine
            .conn
            .query(
                "SELECT COUNT(*) FROM peer_attempts WHERE peer = ?1",
                crate::db::params![second_fingerprint.to_string()],
            )
            .await
            .expect("read pairing attempts")
            .first()
            .unwrap()
            .get(0)
            .unwrap();
        assert_eq!(
            attempts, 1,
            "a fresh pairing does not run forget-cleanup over its own attempt record"
        );
        let notice_rows = first
            .engine
            .conn
            .query(
                "SELECT id FROM messages WHERE inbound_id = ?1",
                crate::db::params![format!("peer-paired:{second_fingerprint}")],
            )
            .await
            .expect("read the pairing notice");
        let old_notice: i64 = notice_rows
            .first()
            .expect("the pairing notice exists")
            .get(0)
            .unwrap();

        let forgot = first_api
            .forget(&second_fingerprint.to_string())
            .await
            .expect("forget the peer");
        assert_eq!(
            forgot,
            "Forgot Second — the pair and its stored records on this machine are gone. The other \
             side is not notified; pairing again later starts fresh."
        );

        let listed = first_api.list().await.expect("list after forget");
        assert!(
            !listed.contains(&second_fingerprint.to_string()),
            "{listed}"
        );
        assert!(!listed.contains("Second"), "{listed}");

        let rule = crate::channels::marker_rule::MarkerRule::new(true, &[]);
        let error = first_api
            .send("Second", "hello after forget", &rule)
            .await
            .expect_err("a forgotten peer is an unknown peer");
        assert!(
            error.to_string().contains("no paired peer 'Second'"),
            "{error}"
        );

        let sent = second_api
            .send(&first_fingerprint.to_string(), "after forget", &rule)
            .await
            .expect("the far side still queues a message");
        assert!(sent.contains("queued"), "{sent}");
        let second_list = second_api
            .list()
            .await
            .expect("the far side keeps its record");
        assert!(
            second_list.contains(&first_fingerprint.to_string()),
            "{second_list}"
        );
        tokio::time::sleep(Duration::from_millis(500)).await;
        let received: i64 = first
            .engine
            .conn
            .query(
                "SELECT COUNT(*) FROM messages WHERE text = ?1",
                crate::db::params!["after forget"],
            )
            .await
            .expect("read incoming messages")
            .first()
            .unwrap()
            .get(0)
            .unwrap();
        assert_eq!(
            received, 0,
            "an incoming message from a forgotten peer is refused"
        );
        // The far side keeps its record and is not notified: pairing the same peer again from
        // this side alone must still start a fresh pair here.
        invite_and_confirm_again(&first, &first_api, &second, &second_api).await;
        wait_for_fresh_pairing(&first, &first_api, &second_fingerprint, old_notice).await;
        first.engine.shutdown_now();
        second.engine.shutdown_now();
    }

    #[tokio::test]
    async fn a_failed_stale_pairing_erase_is_retried_without_resurrection() {
        let (
            _beacon,
            PairedSides {
                first,
                second,
                second_fingerprint,
                ..
            },
        ) = running_paired_sides().await;
        let fp = second_fingerprint.to_string();
        let ticket = first.engine.fence().begin_work();
        let started = ticket.started();
        first.engine.fence().mark_forgotten(&fp).commit();
        first
            .engine
            .conn
            .execute(
                "DELETE FROM peers WHERE fingerprint = ?1",
                crate::db::params![fp.clone()],
            )
            .await
            .expect("simulate the product purge");
        store::clear_pairing_notice_dedupe(&first.engine.conn, &fp)
            .await
            .expect("clear the old notice dedupe");
        first
            .engine
            .conn
            .execute("DROP TABLE peer_storage", ())
            .await
            .expect("break the library's storage");

        first
            .engine
            .pairing_finished(
                &first.machine,
                Ok(mahbot_peers::peer::Outcome::Paired {
                    peer: second_fingerprint,
                    address: None,
                    role: mahbot_peers::peer::Role::Initiator,
                }),
                false,
                started,
            )
            .await;
        assert_eq!(
            store::forget_cleanup(&first.engine.conn, &fp)
                .await
                .unwrap(),
            Some(ForgetCleanup::ErasePair),
            "a failed library erase leaves a durable erase marker for reconcile"
        );
        let machine = first.engine.ready_machine().expect("ready machine");
        first
            .engine
            .reconcile_peer(&machine, &second_fingerprint, true)
            .await
            .expect("reconcile skips the failed erase instead of failing");
        assert!(
            store::peer_by_fingerprint(&first.engine.conn, &fp)
                .await
                .expect("read peer row")
                .is_none(),
            "reconcile never recreates the forgotten peer's product row"
        );
        assert_eq!(
            pairing_notice_count(&first, &fp).await,
            0,
            "reconcile never inserts a pairing notice for the forgotten peer"
        );

        first
            .engine
            .conn
            .execute(
                "CREATE TABLE peer_storage (key TEXT PRIMARY KEY NOT NULL, value BLOB NOT NULL)",
                (),
            )
            .await
            .expect("restore the library's storage");
        first
            .engine
            .reconcile_peer(&machine, &second_fingerprint, true)
            .await
            .expect("the retried erase succeeds");
        drop(ticket);
        assert!(
            store::forget_cleanup(&first.engine.conn, &fp)
                .await
                .unwrap()
                .is_none(),
            "the retried erase finished"
        );
        assert!(
            store::peer_by_fingerprint(&first.engine.conn, &fp)
                .await
                .expect("read peer row")
                .is_none(),
            "no product row is resurrected by the retry"
        );
        assert_eq!(
            pairing_notice_count(&first, &fp).await,
            0,
            "no pairing notice is resurrected by the retry"
        );
        let fresh = first
            .engine
            .open_machine(None)
            .await
            .expect("open a fresh machine");
        assert!(
            !fresh
                .state()
                .peers
                .iter()
                .any(|peer| peer.peer == second_fingerprint),
            "the retried erase removes the stale library pair"
        );
        drop(fresh);
        drop(machine);
        first.engine.shutdown_now();
        second.engine.shutdown_now();
    }

    async fn pairing_notice_count(side: &BeaconSide, fp: &str) -> i64 {
        side.engine
            .conn
            .query(
                "SELECT COUNT(*) FROM messages WHERE inbound_id = ?1",
                crate::db::params![format!("peer-paired:{fp}")],
            )
            .await
            .expect("read pairing notice count")
            .first()
            .expect("count row")
            .get(0)
            .expect("count")
    }

    #[tokio::test]
    async fn forgetting_without_a_listener_erases_the_library_pair() {
        let (
            _beacon,
            PairedSides {
                first,
                second,
                first_api,
                second_fingerprint,
                ..
            },
        ) = running_paired_sides().await;
        first
            .engine
            .status
            .lock()
            .unwrap_poison()
            .stop_listener("the peer listener is not running");
        assert!(first.engine.ready_machine().is_err());

        let answer = first_api
            .forget(&second_fingerprint.to_string())
            .await
            .expect("forget the peer without a listener");
        assert!(answer.starts_with("Forgot Second"), "{answer}");
        assert!(
            store::peer_by_fingerprint(&first.engine.conn, &second_fingerprint.to_string())
                .await
                .unwrap()
                .is_none()
        );
        let machine = first
            .engine
            .open_machine(None)
            .await
            .expect("open a fresh machine");
        assert!(
            !machine
                .state()
                .peers
                .iter()
                .any(|peer| peer.peer == second_fingerprint),
            "the library pair was erased through the temporary machine"
        );
        assert_eq!(
            machine.identity(),
            first.machine.identity(),
            "the machine identity is untouched"
        );
        drop(machine);
        first.engine.shutdown_now();
        second.engine.shutdown_now();
    }

    #[tokio::test]
    async fn a_live_pair_survives_a_library_storage_failure_during_forget_and_retries() {
        let (
            _beacon,
            PairedSides {
                first,
                second,
                first_api,
                second_fingerprint,
                ..
            },
        ) = running_paired_sides().await;
        let fp = second_fingerprint.to_string();
        first
            .engine
            .conn
            .execute("ALTER TABLE peer_storage RENAME TO peer_storage_hidden", ())
            .await
            .expect("hide the library's storage");

        let error = first_api
            .forget(&fp)
            .await
            .expect_err("a library storage failure refuses the forget")
            .to_string();
        assert!(error.contains("could not forget Second"), "{error}");
        assert!(
            store::peer_by_fingerprint(&first.engine.conn, &fp)
                .await
                .expect("read peer row")
                .is_some(),
            "the product side stays for the retry"
        );

        first
            .engine
            .conn
            .execute("ALTER TABLE peer_storage_hidden RENAME TO peer_storage", ())
            .await
            .expect("restore the library's storage");
        let answer = first_api.forget(&fp).await.expect("retry forget");
        assert!(answer.starts_with("Forgot Second"), "{answer}");
        assert!(
            store::peer_by_fingerprint(&first.engine.conn, &fp)
                .await
                .expect("read peer row")
                .is_none()
        );
        let machine = first
            .engine
            .open_machine(None)
            .await
            .expect("open a fresh machine");
        assert!(
            !machine
                .state()
                .peers
                .iter()
                .any(|peer| peer.peer == second_fingerprint),
            "the retry erased the library pair"
        );
        drop(machine);
        first.engine.shutdown_now();
        second.engine.shutdown_now();
    }

    #[tokio::test]
    async fn concurrent_forget_and_reconcile_never_resurrect_a_peer() {
        let (
            _beacon,
            PairedSides {
                first,
                second,
                first_api,
                second_fingerprint,
                ..
            },
        ) = running_paired_sides().await;
        let fp = second_fingerprint.to_string();
        first.engine.reconciled.lock().unwrap_poison().remove(&fp);
        let machine = first.engine.ready_machine().expect("ready machine");
        let (forgot, _) = tokio::join!(
            first_api.forget(&fp),
            first
                .engine
                .reconcile_peer(&machine, &second_fingerprint, true)
        );
        let forgot = forgot.expect("forget the peer");
        assert!(forgot.starts_with("Forgot Second"), "{forgot}");
        let _ = first
            .engine
            .reconcile_peer(&machine, &second_fingerprint, true)
            .await;
        assert!(
            store::peer_by_fingerprint(&first.engine.conn, &fp)
                .await
                .expect("read peer row")
                .is_none(),
            "reconcile never recreates a forgotten peer's row"
        );
        assert_eq!(
            pairing_notice_count(&first, &fp).await,
            0,
            "reconcile never recreates a forgotten peer's pairing notice"
        );
        first.engine.shutdown_now();
        second.engine.shutdown_now();
    }

    #[tokio::test]
    async fn forgetting_suppresses_delivery_failed_notices_for_queued_messages() {
        let beacon = crate::peers::test_beacon::spawn();
        let url = "http://127.0.0.1/beacon.json";
        let PairedSides {
            first,
            second,
            first_api,
            second_fingerprint,
            ..
        } = pair_sides(&beacon, url).await;
        let rule = crate::channels::marker_rule::MarkerRule::new(true, &[]);
        let sent = first_api
            .send(
                &second_fingerprint.to_string(),
                "queued before forget",
                &rule,
            )
            .await
            .expect("queue a message without a peer runner");
        assert!(sent.contains("queued"), "{sent}");
        let queued: i64 = first
            .engine
            .conn
            .query(
                "SELECT COUNT(*) FROM peer_outgoing WHERE peer = ?1",
                crate::db::params![second_fingerprint.to_string()],
            )
            .await
            .expect("read outgoing rows")
            .first()
            .unwrap()
            .get(0)
            .unwrap();
        assert_eq!(queued, 1);
        // A pre-130 row has no peer recorded; its wire id still links it to this peer's queue.
        let legacy_ref: String = first
            .engine
            .conn
            .query(
                "SELECT id FROM peer_outgoing WHERE peer = ?1",
                crate::db::params![second_fingerprint.to_string()],
            )
            .await
            .expect("read the queued row")
            .first()
            .unwrap()
            .get(0)
            .unwrap();
        first
            .engine
            .conn
            .execute(
                "UPDATE peer_outgoing SET peer = NULL WHERE id = ?1",
                crate::db::params![legacy_ref.clone()],
            )
            .await
            .expect("clear the recorded peer");
        let legacy_dir = attachments::create_outgoing_dir(first.engine.storage_root(), &legacy_ref)
            .expect("legacy outgoing dir");
        std::fs::write(legacy_dir.join("file.txt"), b"legacy").expect("write legacy attachment");

        let forgot = first_api
            .forget(&second_fingerprint.to_string())
            .await
            .expect("forget the peer");
        assert!(forgot.starts_with("Forgot "), "{forgot}");
        let remaining: i64 = first
            .engine
            .conn
            .query("SELECT COUNT(*) FROM peer_outgoing", ())
            .await
            .expect("read outgoing rows after forget")
            .first()
            .unwrap()
            .get(0)
            .unwrap();
        assert_eq!(remaining, 0, "the legacy NULL-peer queued row is removed");
        assert!(!legacy_dir.exists(), "its attachment folder is removed");
        first
            .engine
            .bridge
            .drain_outcomes()
            .await
            .expect("drain outcomes after forget");
        let outcomes: i64 = first
            .engine
            .conn
            .query(
                "SELECT COUNT(*) FROM messages WHERE inbound_id LIKE ?1",
                crate::db::params![format!("peer-outcome:{second_fingerprint}:%")],
            )
            .await
            .expect("read outcome notices")
            .first()
            .unwrap()
            .get(0)
            .unwrap();
        assert_eq!(
            outcomes, 0,
            "a forgotten peer's dropped queued message emits no failure notice"
        );
        let pending: i64 = first
            .engine
            .conn
            .query(
                "SELECT COUNT(*) FROM peer_outcomes WHERE peer = ?1",
                crate::db::params![second_fingerprint.to_string()],
            )
            .await
            .expect("read outcome rows")
            .first()
            .unwrap()
            .get(0)
            .unwrap();
        assert_eq!(pending, 0);
        first.engine.shutdown_now();
        second.engine.shutdown_now();
    }

    #[test]
    fn an_uncommitted_forget_mark_is_rolled_back_on_drop() {
        let fence = PeerFence::default();
        let ticket = fence.begin_work();
        let started = ticket.started();
        {
            let _mark = fence.mark_forgotten("aa");
            assert!(fence.forgotten_since("aa", started));
        }
        assert!(!fence.forgotten_since("aa", started));
        fence.mark_forgotten("aa").commit();
        assert!(
            fence.forgotten_since("aa", started),
            "active work keeps the mark"
        );
        drop(ticket);
        assert!(
            !fence.forgotten_since("aa", started),
            "the mark is pruned once no work older than it remains"
        );
    }

    #[tokio::test]
    async fn reconcile_retries_an_orphaned_cleanup_whose_peer_is_not_paired() {
        let (engine, tmp) = test_engine().await;
        let machine = engine
            .open_machine(None)
            .await
            .expect("open the machine without a beacon");
        engine.set_machine(
            machine.clone(),
            1,
            "https://example.invalid/beacon.json",
            false,
        );
        let product = "d1".repeat(32);
        store::ensure_peer_row(&engine.conn, &product)
            .await
            .expect("insert peer row");
        let reference = "outgoing-orphan";
        store::insert_outgoing(&engine.conn, &product, reference, "hi", &[])
            .await
            .expect("insert outgoing");
        let outgoing = attachments::create_outgoing_dir(engine.storage_root(), reference)
            .expect("outgoing dir");
        std::fs::write(outgoing.join("file.txt"), b"x").expect("write attachment");
        store::mark_forget_cleanup(&engine.conn, &product, ForgetCleanup::Product)
            .await
            .expect("mark the orphaned product cleanup");

        let erase = "d2".repeat(32);
        store::ensure_peer_row(&engine.conn, &erase)
            .await
            .expect("insert peer row");
        store::mark_forget_cleanup(&engine.conn, &erase, ForgetCleanup::ErasePair)
            .await
            .expect("mark the orphaned erase cleanup");

        engine
            .retry_orphan_cleanups(&machine, &HashSet::new())
            .await;
        assert!(
            store::peer_by_fingerprint(&engine.conn, &product)
                .await
                .expect("read peer row")
                .is_none(),
            "the orphaned product cleanup removes its row"
        );
        assert!(!outgoing.exists());
        assert!(
            store::forget_cleanup(&engine.conn, &product)
                .await
                .expect("read cleanup marker")
                .is_none()
        );
        assert!(
            store::peer_by_fingerprint(&engine.conn, &erase)
                .await
                .expect("read peer row")
                .is_none(),
            "an orphaned erase cleanup converges on a library pair already gone"
        );
        assert!(
            store::forget_cleanup(&engine.conn, &erase)
                .await
                .expect("read cleanup marker")
                .is_none()
        );
        engine.shutdown_now();
        drop(engine);
        drop(tmp);
    }

    #[tokio::test]
    async fn a_stale_cleanup_marker_cannot_purge_a_freshly_repaired_peer() {
        let (engine, tmp) = test_engine().await;
        let machine = engine
            .open_machine(None)
            .await
            .expect("open the machine without a beacon");
        engine.set_machine(
            machine.clone(),
            1,
            "https://example.invalid/beacon.json",
            false,
        );
        let fp = "d4".repeat(32);
        store::mark_forget_cleanup(&engine.conn, &fp, ForgetCleanup::Product)
            .await
            .expect("mark the stale cleanup");
        let guard = engine.fence().lock_forget_gate(&fp).await;
        let runner = {
            let engine = engine.clone();
            let machine = machine.clone();
            let fingerprint = Fingerprint::from_hex(&fp).expect("fingerprint");
            tokio::spawn(async move {
                engine.retry_pending_cleanup(&machine, &fingerprint).await;
            })
        };
        tokio::task::yield_now().await;
        store::clear_forget_cleanup(&engine.conn, &fp)
            .await
            .expect("clear the stale marker");
        store::ensure_peer_row(&engine.conn, &fp)
            .await
            .expect("insert the fresh peer row");
        store::update_peer(&engine.conn, &fp, Some("Fresh"), None)
            .await
            .expect("name the fresh peer");
        drop(guard);
        runner.await.expect("join the retry");

        let row = store::peer_by_fingerprint(&engine.conn, &fp)
            .await
            .expect("read peer row")
            .expect("the fresh peer row stays");
        assert_eq!(row.name.as_deref(), Some("Fresh"));
        engine.shutdown_now();
        drop(engine);
        drop(tmp);
    }

    #[tokio::test]
    async fn a_stale_erase_marker_waits_for_a_fresh_pairing_ceremony() {
        let (engine, tmp) = test_engine().await;
        let machine = engine
            .open_machine(None)
            .await
            .expect("open the machine without a beacon");
        engine.set_machine(
            machine.clone(),
            1,
            "https://example.invalid/beacon.json",
            false,
        );
        let fp = "d5".repeat(32);
        store::ensure_peer_row(&engine.conn, &fp)
            .await
            .expect("insert peer row");
        store::mark_forget_cleanup(&engine.conn, &fp, ForgetCleanup::ErasePair)
            .await
            .expect("mark the stale erase");
        let ticket = engine.fence().begin_work();
        let session = engine.fence().pairing_session(ticket.started());
        engine.fence().track_pairing_peer(session.id(), &fp);
        let fingerprint = Fingerprint::from_hex(&fp).expect("fingerprint");
        engine.retry_pending_cleanup(&machine, &fingerprint).await;
        assert_eq!(
            store::forget_cleanup(&engine.conn, &fp)
                .await
                .expect("read cleanup marker"),
            Some(ForgetCleanup::ErasePair),
            "the erase waits for the in-flight pairing"
        );
        assert!(
            store::peer_by_fingerprint(&engine.conn, &fp)
                .await
                .expect("read peer row")
                .is_some(),
            "the fresh pairing's row is not purged"
        );
        engine.mark_leftover_cleanup(&fp).await;
        assert_eq!(
            store::forget_cleanup(&engine.conn, &fp)
                .await
                .expect("read cleanup marker"),
            Some(ForgetCleanup::Product),
            "a fresh pair downgrades the stale erase to product cleanup"
        );
        drop(session);
        drop(ticket);
        engine.shutdown_now();
        drop(engine);
        drop(tmp);
    }

    #[tokio::test]
    async fn a_temporary_machine_holds_the_open_lock_and_leaves_the_live_attachment_state() {
        let (engine, tmp) = test_engine().await;
        engine
            .status
            .lock()
            .unwrap_poison()
            .incoming_attachments_error = Some("the listener's reason".to_string());
        let machine = engine
            .local_machine()
            .await
            .expect("open a temporary machine");
        assert!(matches!(&machine, LocalMachine::Temporary(_)));
        assert!(
            engine.machine_open.try_lock().is_err(),
            "a temporary machine holds the machine-open lock until it is dropped"
        );
        assert_eq!(
            engine.incoming_attachments_unavailable().as_deref(),
            Some("the listener's reason"),
            "a temporary open leaves the live attachment state alone"
        );
        drop(machine);
        assert!(
            engine.machine_open.try_lock().is_ok(),
            "dropping the temporary machine releases the machine-open lock"
        );
        engine.shutdown_now();
        drop(engine);
        drop(tmp);
    }
}
