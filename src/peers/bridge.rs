//! The synchronous-to-async bridge for the peer library's callbacks, and the sealing of the
//! library's records at rest.
//!
//! `mahbot-peers` calls `Storage`, `MessageProvider`, `Deliveries` and `Outcomes` synchronously on
//! whatever thread runs its work, and those calls may block on the host's own worker thread. One
//! dedicated OS thread with a single-threaded runtime owns every database call from those
//! callbacks: a caller queues a request and waits for its reply; no library lock or product
//! transaction is held across the boundary. Database work that wakes the admin assistant is
//! re-spawned onto the service runtime, never run on the worker.
//!
//! The library's records (`peer_storage`) are sealed with AES-256-GCM under a key file kept beside
//! the store (not inside any database), bound to the record key as additional authenticated data.
//! `mahbot debug`, change-capture rows and copies of the database therefore hold only ciphertext.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc as std_mpsc;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Result;
use aws_lc_rs::aead::{AES_256_GCM, Aad, LessSafeKey, Nonce, UnboundKey};
use aws_lc_rs::rand::{SecureRandom, SystemRandom};
use mahbot_peers::peer::{
    Acceptance, Deliveries, Delivery, MAX_RECORD_VALUE_BYTES, MessageFields, MessageOutcome,
    MessageOutcomeReason, MessageProvider, Moment, Outcomes, Storage, StorageError, Timestamp,
};

use super::engine::PeerFence;
use super::{Wake, attachments, inbound, store};
use crate::db::Connection;

const BLOB_VERSION: u8 = 1;
const NONCE_LEN: usize = 12;
const TAG_LEN: usize = 16;
const KEY_LEN: usize = 32;
const KEY_DIR: &str = "peers";
const KEY_FILE: &str = "storage.key";
/// How many outcomes the worker keeps in memory while the database refuses to record them.
const MAX_HELD_OUTCOMES: usize = 256;

type Reply<T> = std_mpsc::Sender<T>;

/// One database request queued for the worker thread.
enum Request {
    StorageRead {
        key: String,
        reply: Reply<std::result::Result<Option<Vec<u8>>, String>>,
    },
    StorageWrite {
        key: String,
        value: Vec<u8>,
        reply: Reply<std::result::Result<(), String>>,
    },
    StorageDelete {
        key: String,
        reply: Reply<std::result::Result<(), String>>,
    },
    StorageList {
        prefix: String,
        reply: Reply<std::result::Result<Vec<String>, String>>,
    },
    ProviderFields {
        reference: String,
        reply: Reply<Option<MessageFields>>,
    },
    Deliver {
        sender: String,
        wire_id: String,
        text: String,
        attachments: Vec<inbound::IncomingFile>,
        metadata: Option<String>,
        reply: Reply<bool>,
    },
    Outcome {
        peer: String,
        wire_id: String,
        reference: String,
        reason: MessageOutcomeReason,
        reply: Reply<()>,
    },
    DrainOutcomes {
        reply: Reply<std::result::Result<Vec<String>, String>>,
    },
    PurgePeer {
        peer: String,
        reply: Reply<()>,
    },
}

/// The handle every library callback holds: the worker's request channel.
pub(crate) struct PeersBridge {
    requests: std_mpsc::Sender<Request>,
}

impl PeersBridge {
    /// Start the test worker with its own fence.
    #[cfg(test)]
    pub(crate) fn spawn(conn: Connection, root: PathBuf, wake: Wake) -> Result<Arc<Self>> {
        Self::spawn_with_fence(conn, root, wake, Arc::new(PeerFence::default()))
    }

    /// Start the worker over `conn` with a caller-supplied fence, so boot-time recovery and the
    /// service share one fence.
    pub(crate) fn spawn_with_fence(
        conn: Connection,
        root: PathBuf,
        wake: Wake,
        fence: Arc<PeerFence>,
    ) -> Result<Arc<Self>> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|error| {
                anyhow::anyhow!("starting the peers storage worker runtime failed: {error}")
            })?;
        let (requests, receiver) = std_mpsc::channel::<Request>();
        let queue_fence = fence.clone();
        let worker_fence = fence;
        let (prepare, prepare_queue) =
            tokio::sync::mpsc::unbounded_channel::<inbound::PendingInbound>();
        let queue_conn = conn.clone();
        let queue_wake = wake.clone();
        wake.handle().spawn(async move {
            inbound::run_prepare_queue(queue_conn, prepare_queue, queue_wake, queue_fence).await;
        });
        let worker_prepare = prepare.clone();
        std::thread::Builder::new()
            .name("mahbot-peers-store".to_string())
            .spawn(move || {
                let mut worker = Worker::new(conn, root, wake, worker_prepare, worker_fence);
                for request in receiver {
                    let handled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        worker.handle(request, &runtime);
                    }));
                    if handled.is_err() {
                        tracing::error!("the peers storage worker panicked on one request");
                    }
                }
            })
            .map_err(|error| {
                anyhow::anyhow!("starting the peers storage worker failed: {error}")
            })?;
        Ok(Arc::new(Self { requests }))
    }

    /// Drop the worker's held outcomes for `peer` (called after the library forget succeeded).
    pub(crate) fn purge_peer(&self, peer: &str) {
        self.call(
            |reply| Request::PurgePeer {
                peer: peer.to_string(),
                reply,
            },
            || {},
        );
    }

    /// Queue one request and wait for its reply. Every request is idempotent, so when the worker
    /// panics and drops its reply sender the request is offered again once before falling back.
    fn call<R>(&self, make: impl Fn(Reply<R>) -> Request, fallback: impl FnOnce() -> R) -> R {
        for _ in 0..2 {
            let (reply, receiver) = std_mpsc::channel();
            if self.requests.send(make(reply)).is_err() {
                break;
            }
            if let Ok(answer) = receiver.recv() {
                return answer;
            }
        }
        fallback()
    }

    fn storage_read(&self, key: &str) -> std::result::Result<Option<Vec<u8>>, StorageError> {
        self.call(
            |reply| Request::StorageRead {
                key: key.to_string(),
                reply,
            },
            || Err("the peers storage worker stopped".to_string()),
        )
        .map_err(StorageError::new)
    }

    fn storage_write(&self, key: &str, value: &[u8]) -> std::result::Result<(), StorageError> {
        if value.len() > MAX_RECORD_VALUE_BYTES {
            return Err(StorageError::new(format!(
                "the value is {} bytes, above the library's {MAX_RECORD_VALUE_BYTES}-byte ceiling",
                value.len()
            )));
        }
        self.call(
            |reply| Request::StorageWrite {
                key: key.to_string(),
                value: value.to_vec(),
                reply,
            },
            || Err("the peers storage worker stopped".to_string()),
        )
        .map_err(StorageError::new)
    }

    fn storage_delete(&self, key: &str) -> std::result::Result<(), StorageError> {
        self.call(
            |reply| Request::StorageDelete {
                key: key.to_string(),
                reply,
            },
            || Err("the peers storage worker stopped".to_string()),
        )
        .map_err(StorageError::new)
    }

    fn storage_list(&self, prefix: &str) -> std::result::Result<Vec<String>, StorageError> {
        self.call(
            |reply| Request::StorageList {
                prefix: prefix.to_string(),
                reply,
            },
            || Err("the peers storage worker stopped".to_string()),
        )
        .map_err(StorageError::new)
    }

    fn provider_fields(&self, reference: &str) -> Option<MessageFields> {
        self.call(
            |reply| Request::ProviderFields {
                reference: reference.to_string(),
                reply,
            },
            || None,
        )
    }

    fn deliver(
        &self,
        sender: &str,
        wire_id: &str,
        text: &str,
        attachments: &[inbound::IncomingFile],
        metadata: Option<&str>,
    ) -> bool {
        self.call(
            |reply| Request::Deliver {
                sender: sender.to_string(),
                wire_id: wire_id.to_string(),
                text: text.to_string(),
                attachments: attachments.to_vec(),
                metadata: metadata.map(str::to_string),
                reply,
            },
            || false,
        )
    }

    fn outcome(&self, peer: &str, wire_id: &str, reference: &str, reason: MessageOutcomeReason) {
        self.call(
            |reply| Request::Outcome {
                peer: peer.to_string(),
                wire_id: wire_id.to_string(),
                reference: reference.to_string(),
                reason,
                reply,
            },
            || {
                tracing::warn!(
                    peer,
                    wire_id,
                    "the peers storage worker did not answer; a terminal delivery outcome was lost \
                     before its owner notice"
                );
            },
        );
    }

    /// Settle every queued outcome — including outcomes the database could not take earlier —
    /// through the worker. Returns the conversations to wake.
    pub(crate) async fn drain_outcomes(self: &Arc<Self>) -> Result<Vec<String>> {
        let bridge = self.clone();
        tokio::task::spawn_blocking(move || {
            bridge.call(
                |reply| Request::DrainOutcomes { reply },
                || Err("the peers storage worker stopped".to_string()),
            )
        })
        .await
        .map_err(|error| anyhow::anyhow!("the peer outcome drain task failed: {error}"))?
        .map_err(anyhow::Error::msg)
    }
}

/// The library's `Storage` over the product database.
pub(crate) struct PeerStorage {
    bridge: Arc<PeersBridge>,
}

impl PeerStorage {
    pub(crate) fn new(bridge: Arc<PeersBridge>) -> Self {
        Self { bridge }
    }
}

impl Storage for PeerStorage {
    fn read(&self, key: &str) -> std::result::Result<Option<Vec<u8>>, StorageError> {
        self.bridge.storage_read(key)
    }

    fn write(&self, key: &str, value: &[u8]) -> std::result::Result<(), StorageError> {
        self.bridge.storage_write(key, value)
    }

    fn delete(&self, key: &str) -> std::result::Result<(), StorageError> {
        self.bridge.storage_delete(key)
    }

    fn list(&self, prefix: &str) -> std::result::Result<Vec<String>, StorageError> {
        self.bridge.storage_list(prefix)
    }
}

/// The product's synchronous callbacks over the same worker: message fields, delivery of incoming
/// messages, and terminal outcomes.
pub(crate) struct PeerCallbacks {
    bridge: Arc<PeersBridge>,
}

impl PeerCallbacks {
    pub(crate) fn new(bridge: Arc<PeersBridge>) -> Self {
        Self { bridge }
    }
}

impl MessageProvider for PeerCallbacks {
    fn fields(&self, reference: &str) -> Option<MessageFields> {
        self.bridge.provider_fields(reference)
    }
}

impl Deliveries for PeerCallbacks {
    fn deliver(&self, delivery: Delivery) -> Acceptance {
        let Delivery {
            sender,
            envelope,
            text,
            attachments,
            metadata,
            ..
        } = delivery;
        let attachments: Vec<inbound::IncomingFile> = attachments
            .into_iter()
            .map(|attachment| inbound::IncomingFile {
                name: attachment.published,
                path: attachment.path,
            })
            .collect();
        let accepted = self.bridge.deliver(
            &sender.to_string(),
            &envelope.wire_id(),
            &text,
            &attachments,
            metadata.as_deref(),
        );
        if accepted {
            Acceptance::Taken
        } else {
            Acceptance::Refused
        }
    }
}

impl Outcomes for PeerCallbacks {
    fn outcome(&self, outcome: MessageOutcome) {
        self.bridge.outcome(
            &outcome.peer.to_string(),
            &outcome.id.uuid_text(),
            &outcome.reference,
            outcome.reason,
        );
    }
}

/// The system clock for the library's records.
pub(crate) struct SystemMoment;

impl Moment for SystemMoment {
    fn now(&self) -> Timestamp {
        let seconds = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        Timestamp::from_unix_seconds(seconds)
    }
}

/// The one worker thread's state.
struct Worker {
    conn: Connection,
    root: PathBuf,
    key: Option<[u8; KEY_LEN]>,
    wake: Wake,
    prepare: tokio::sync::mpsc::UnboundedSender<inbound::PendingInbound>,
    /// Outcomes the database could not take yet; kept here until a later drain records them.
    held_outcomes: Vec<store::PendingOutcome>,
    /// The shared per-peer forget fence.
    fence: Arc<PeerFence>,
}

impl Worker {
    fn new(
        conn: Connection,
        root: PathBuf,
        wake: Wake,
        prepare: tokio::sync::mpsc::UnboundedSender<inbound::PendingInbound>,
        fence: Arc<PeerFence>,
    ) -> Self {
        Self {
            conn,
            root,
            key: None,
            wake,
            prepare,
            held_outcomes: Vec::new(),
            fence,
        }
    }

    #[expect(clippy::too_many_lines)] // one arm per request kind
    fn handle(&mut self, request: Request, runtime: &tokio::runtime::Runtime) {
        match request {
            Request::StorageRead { key, reply } => {
                let result = self.key_bytes().and_then(|key_bytes| {
                    let raw = runtime
                        .block_on(store::storage_get(&self.conn, &key))
                        .map_err(|error| error.to_string())?;
                    raw.map(|bytes| open_record(&key_bytes, &key, &bytes))
                        .transpose()
                });
                let _ = reply.send(result);
            }
            Request::StorageWrite { key, value, reply } => {
                let result = self.key_bytes().and_then(|key_bytes| {
                    let sealed = seal_record(&key_bytes, &key, &value)?;
                    runtime
                        .block_on(store::storage_put(&self.conn, &key, sealed))
                        .map_err(|error| error.to_string())
                });
                let _ = reply.send(result);
            }
            Request::StorageDelete { key, reply } => {
                let result = runtime
                    .block_on(store::storage_delete(&self.conn, &key))
                    .map_err(|error| error.to_string());
                let _ = reply.send(result);
            }
            Request::StorageList { prefix, reply } => {
                let result = runtime
                    .block_on(store::storage_list(&self.conn, &prefix))
                    .map_err(|error| error.to_string());
                let _ = reply.send(result);
            }
            Request::ProviderFields { reference, reply } => {
                let answer = runtime
                    .block_on(store::outgoing_fields(&self.conn, &reference))
                    .ok()
                    .flatten()
                    .map(|(text, stored)| {
                        let metadata = attachments::kinds_metadata(
                            &stored.iter().map(|(_, kind)| *kind).collect::<Vec<_>>(),
                        );
                        MessageFields {
                            text,
                            attachments: stored
                                .into_iter()
                                .map(|(path, _)| PathBuf::from(path))
                                .collect(),
                            metadata,
                        }
                    });
                let _ = reply.send(answer);
            }
            Request::Deliver {
                sender,
                wire_id,
                text,
                attachments,
                metadata,
                reply,
            } => {
                let files = attachments.len();
                match runtime.block_on(inbound::accept_inbound(
                    &self.conn,
                    &sender,
                    &wire_id,
                    text,
                    attachments,
                    metadata.as_deref(),
                    &self.fence,
                )) {
                    Ok(inbound::Accepted::UnknownPeer) => {
                        tracing::info!(
                            peer = %sender,
                            "refused an incoming peer message from an unknown or forgotten peer"
                        );
                        let _ = reply.send(false);
                    }
                    Ok(inbound::Accepted::Duplicate) => {
                        let _ = reply.send(true);
                    }
                    Ok(inbound::Accepted::Pending(pending)) => {
                        tracing::info!(peer = %sender, files, "accepted an incoming peer message");
                        if let Err(error) = self.prepare.send(pending) {
                            tracing::warn!(
                                peer = %sender,
                                "the peer inbound preparation queue stopped; queueing the message \
                                 without enrichment"
                            );
                            runtime.block_on(inbound::settle_pending_plain(
                                &self.conn,
                                error.0.content,
                                &self.wake,
                            ));
                        }
                        let _ = reply.send(true);
                    }
                    Err(error) => {
                        tracing::warn!(peer = %sender, error = %error, "failed to record an incoming peer message");
                        let _ = reply.send(false);
                    }
                }
            }
            Request::Outcome {
                peer,
                wire_id,
                reference,
                reason,
                reply,
            } => {
                self.handle_outcome(peer, wire_id, reference, reason, runtime);
                let _ = reply.send(());
            }
            Request::DrainOutcomes { reply } => {
                let _ = reply.send(self.flush_outcomes(runtime));
            }
            Request::PurgePeer { peer, reply } => {
                self.held_outcomes.retain(|outcome| outcome.peer != peer);
                let _ = reply.send(());
            }
        }
    }

    /// Hold one terminal outcome, then settle every held and queued one. An outcome the database
    /// cannot take now stays held for the next drain.
    fn handle_outcome(
        &mut self,
        peer: String,
        wire_id: String,
        reference: String,
        reason: MessageOutcomeReason,
        runtime: &tokio::runtime::Runtime,
    ) {
        if matches!(reason, MessageOutcomeReason::Forgotten) {
            // A forgotten pair's dropped messages are a deliberate owner removal: never record them
            // or emit a delivery-failed notice, even if the library forget later fails and the peer
            // row is still there when a drain runs.
            return;
        }
        hold_outcome(
            &mut self.held_outcomes,
            store::PendingOutcome {
                peer,
                wire_id,
                reference,
                reason: reason.as_str().to_string(),
            },
        );
        match self.flush_outcomes(runtime) {
            Ok(wakes) => self.wake.wake_all(wakes),
            Err(error) => tracing::warn!(
                error = %error,
                "settling a peer message outcome failed; it stays queued for the next drain"
            ),
        }
    }

    /// Settle every queued outcome: first offer the held outcomes to the database, then settle
    /// every row in `peer_outcomes`. A row the database still refuses stays queued.
    fn flush_outcomes(
        &mut self,
        runtime: &tokio::runtime::Runtime,
    ) -> std::result::Result<Vec<String>, String> {
        let mut still_held = Vec::new();
        for outcome in self.held_outcomes.drain(..) {
            // A peer whose forget gate is held is being forgotten: hold its outcomes and settle
            // nothing for it until the forget finishes.
            let Ok(_forget) = self.fence.gate(&outcome.peer).try_lock_owned() else {
                hold_outcome(&mut still_held, outcome);
                continue;
            };
            let paired = match runtime.block_on(peer_still_paired(&self.conn, &outcome.peer)) {
                Ok(paired) => paired,
                Err(error) => {
                    tracing::warn!(
                        peer = %outcome.peer,
                        error = %error,
                        "a held peer message outcome could not be checked yet; it stays held"
                    );
                    hold_outcome(&mut still_held, outcome);
                    continue;
                }
            };
            if !paired {
                continue;
            }
            let recorded = runtime.block_on(store::enqueue_outcome(
                &self.conn,
                &outcome.peer,
                &outcome.wire_id,
                &outcome.reference,
                &outcome.reason,
            ));
            if let Err(error) = recorded {
                tracing::warn!(
                    peer = %outcome.peer,
                    error = %error,
                    "a held peer message outcome could not be recorded yet; it stays held"
                );
                hold_outcome(&mut still_held, outcome);
            }
        }
        self.held_outcomes = still_held;
        runtime
            .block_on(settle_queued_outcomes(&self.conn, &self.root, &self.fence))
            .map_err(|error| error.to_string())
    }

    fn key_bytes(&mut self) -> std::result::Result<[u8; KEY_LEN], String> {
        if let Some(key) = self.key {
            return Ok(key);
        }
        let key = load_or_create_key(&self.root)?;
        self.key = Some(key);
        Ok(key)
    }
}

/// Whether a peer still has its paired product row and no pending forget cleanup. The caller
/// holds the peer's forget gate so a forget cannot start between this check and the outcome being
/// recorded or settled. A late callback for a peer that was forgotten must not recreate
/// bookkeeping or a notice.
async fn peer_still_paired(conn: &Connection, peer: &str) -> Result<bool> {
    if store::forget_cleanup(conn, peer).await?.is_some() {
        return Ok(false);
    }
    Ok(store::peer_by_fingerprint(conn, peer).await?.is_some())
}

/// Keep an outcome the database refused, deduplicated by `(peer, wire_id)` and capped so a
/// database outage cannot grow the queue without bound.
fn hold_outcome(held: &mut Vec<store::PendingOutcome>, outcome: store::PendingOutcome) {
    if let Some(existing) = held
        .iter_mut()
        .find(|entry| entry.peer == outcome.peer && entry.wire_id == outcome.wire_id)
    {
        *existing = outcome;
        return;
    }
    if held.len() >= MAX_HELD_OUTCOMES {
        let dropped = held.remove(0);
        tracing::warn!(
            peer = %dropped.peer,
            wire_id = %dropped.wire_id,
            "the held peer outcomes cap is full; dropping the oldest outcome"
        );
    }
    held.push(outcome);
}

/// Deliver every queued terminal outcome: settle its outgoing row and deduplicated owner notice.
/// Returns the conversations to wake; a failed row stays queued for the next pass. Each peer's
/// forget gate is held across the check and commit, so a concurrent forget can never race a
/// notice into existence for the peer it is forgetting.
async fn settle_queued_outcomes(
    conn: &Connection,
    root: &Path,
    fence: &PeerFence,
) -> Result<Vec<String>> {
    let mut wakes = Vec::new();
    for outcome in store::pending_outcomes(conn).await? {
        let Ok(_forget) = fence.gate(&outcome.peer).try_lock_owned() else {
            continue;
        };
        if !peer_still_paired(conn, &outcome.peer).await? {
            store::delete_outcome(conn, &outcome.peer, &outcome.wire_id).await?;
            attachments::remove_outgoing_dir(root, &outcome.reference);
            continue;
        }
        let content = outcome_notice_content(conn, &outcome).await?;
        let inbound_id = format!("peer-outcome:{}:{}", outcome.peer, outcome.wire_id);
        if let Some(conversation) =
            store::settle_outcome(conn, &outcome, content, inbound_id).await?
        {
            wakes.push(conversation);
        }
        attachments::remove_outgoing_dir(root, &outcome.reference);
    }
    Ok(wakes)
}

async fn outcome_notice_content(
    conn: &Connection,
    outcome: &store::PendingOutcome,
) -> Result<String> {
    let peer_display = store::peer_by_fingerprint(conn, &outcome.peer)
        .await?
        .map_or_else(
            || store::unnamed_peer_display(&outcome.peer),
            |row| row.name_or_fingerprint(),
        );
    let reason_text = reason_phrase(&outcome.reason);
    Ok(crate::prompt::substitute(
        &crate::prompt::load_prompt("peers_delivery_failed.md"),
        &[("{{peer}}", &peer_display), ("{{reason}}", &reason_text)],
    ))
}

/// Human wording for a terminal message outcome, used in the notice to the owner.
fn reason_phrase(spelling: &str) -> String {
    match spelling {
        "product" => "the peer's product refused the message".to_string(),
        "rights" => "the peer's side refused it — the messaging right may not be granted, or \
             may be withdrawn or ended on their side"
            .to_string(),
        "not-supplied" => "the peer does not accept messages".to_string(),
        "floor" => "the peer's policy refused the message".to_string(),
        "unreadable" => "the peer could not read the message".to_string(),
        "trust_withdrawn" => "the peer withdrew trust on their side".to_string(),
        "unfillable" => "the message's text was no longer available on this machine".to_string(),
        "invalid" => "the message's fields failed validation".to_string(),
        "attachment" => "the message's attachments failed to send".to_string(),
        other => other.to_string(),
    }
}

/// The sealing key file's path under the store root.
fn key_path(root: &Path) -> PathBuf {
    root.join(KEY_DIR).join(KEY_FILE)
}

/// Read the sealing key, creating the key file (0600, directory 0700) on first use.
fn load_or_create_key(root: &Path) -> std::result::Result<[u8; KEY_LEN], String> {
    let path = key_path(root);
    if let Ok(text) = std::fs::read_to_string(&path) {
        return decode_key(text.trim());
    }
    let dir = path
        .parent()
        .ok_or_else(|| "peer key path has no parent".to_string())?;
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder
        .create(dir)
        .map_err(|error| format!("cannot create the peer key directory: {error}"))?;
    let mut bytes = [0u8; KEY_LEN];
    SystemRandom::new()
        .fill(&mut bytes)
        .map_err(|_| "the system randomness source is unavailable".to_string())?;
    let encoded = crate::util::hex_string(&bytes);
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    match options.open(&path) {
        Ok(mut file) => {
            use std::io::Write;
            file.write_all(encoded.as_bytes())
                .and_then(|()| file.sync_all())
                .map_err(|error| format!("cannot write the peer key file: {error}"))?;
            Ok(bytes)
        }
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            let text = std::fs::read_to_string(&path)
                .map_err(|error| format!("cannot read the peer key file: {error}"))?;
            decode_key(text.trim())
        }
        Err(error) => Err(format!("cannot create the peer key file: {error}")),
    }
}

fn decode_key(text: &str) -> std::result::Result<[u8; KEY_LEN], String> {
    if text.len() != KEY_LEN * 2 {
        return Err("the peer key file is not 32 hex-encoded bytes".to_string());
    }
    let mut bytes = [0u8; KEY_LEN];
    let (chunks, _) = text.as_bytes().as_chunks::<2>();
    for (index, chunk) in chunks.iter().enumerate() {
        let pair = std::str::from_utf8(chunk)
            .map_err(|_| "the peer key file has non-ASCII characters".to_string())?;
        bytes[index] =
            u8::from_str_radix(pair, 16).map_err(|_| "the peer key file is not hex".to_string())?;
    }
    Ok(bytes)
}

fn aead_key(bytes: &[u8; KEY_LEN]) -> std::result::Result<LessSafeKey, String> {
    UnboundKey::new(&AES_256_GCM, bytes)
        .map(LessSafeKey::new)
        .map_err(|_| "the peer storage key was refused by AES-GCM".to_string())
}

/// Seal one record: `[version][nonce][ciphertext||tag]`, with the record key as AAD.
fn seal_record(
    key: &[u8; KEY_LEN],
    record: &str,
    plain: &[u8],
) -> std::result::Result<Vec<u8>, String> {
    let aead = aead_key(key)?;
    let nonce_bytes = rand::random::<u128>().to_le_bytes();
    let mut nonce = [0u8; NONCE_LEN];
    nonce.copy_from_slice(&nonce_bytes[..NONCE_LEN]);
    let mut body = plain.to_vec();
    aead.seal_in_place_append_tag(
        Nonce::assume_unique_for_key(nonce),
        Aad::from(record.as_bytes()),
        &mut body,
    )
    .map_err(|_| "sealing a peer record failed".to_string())?;
    let mut sealed = Vec::with_capacity(1 + NONCE_LEN + body.len());
    sealed.push(BLOB_VERSION);
    sealed.extend_from_slice(&nonce);
    sealed.extend_from_slice(&body);
    Ok(sealed)
}

/// Open one sealed record, authenticating the record key it is stored under.
fn open_record(
    key: &[u8; KEY_LEN],
    record: &str,
    sealed: &[u8],
) -> std::result::Result<Vec<u8>, String> {
    if sealed.len() < 1 + NONCE_LEN + TAG_LEN {
        return Err("a peer record is too short to be sealed".to_string());
    }
    if sealed[0] != BLOB_VERSION {
        return Err("a peer record carries an unknown sealing version".to_string());
    }
    let aead = aead_key(key)?;
    let mut nonce = [0u8; NONCE_LEN];
    nonce.copy_from_slice(&sealed[1..=NONCE_LEN]);
    let mut body = sealed[1 + NONCE_LEN..].to_vec();
    let plain = aead
        .open_in_place(
            Nonce::assume_unique_for_key(nonce),
            Aad::from(record.as_bytes()),
            &mut body,
        )
        .map_err(|_| "a peer record failed authentication".to_string())?;
    Ok(plain.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::channels::MediaMarkerKind;

    fn key() -> [u8; KEY_LEN] {
        [7u8; KEY_LEN]
    }

    #[test]
    fn a_sealed_record_opens_only_under_its_own_key_and_record() {
        let sealed = seal_record(&key(), "identity", b"secret bytes").expect("seal");
        assert!(!sealed.windows(6).any(|window| window == b"secret"));
        assert_eq!(
            open_record(&key(), "identity", &sealed).expect("open"),
            b"secret bytes"
        );
        assert!(open_record(&key(), "other-record", &sealed).is_err());
        let mut wrong = key();
        wrong[0] ^= 0xff;
        assert!(open_record(&wrong, "identity", &sealed).is_err());
        let mut tampered = sealed.clone();
        tampered[20] ^= 0x01;
        assert!(open_record(&key(), "identity", &tampered).is_err());
    }

    #[test]
    fn key_file_is_created_once_with_private_permissions() {
        let tmp = tempfile::TempDir::new().unwrap();
        let first = load_or_create_key(tmp.path()).expect("create key");
        let second = load_or_create_key(tmp.path()).expect("read key");
        assert_eq!(first, second);
        let path = key_path(tmp.path());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "key file must be private");
        }
        assert!(path.exists());
    }

    #[tokio::test]
    async fn storage_seals_values_and_lists_prefixes() {
        let tmp = tempfile::TempDir::new().unwrap();
        let store = crate::peers::store::PeersStore::open(tmp.path())
            .await
            .expect("open peers store");
        let root = tmp.path().join("root");
        let (wake, _recorded) = crate::peers::recording_wake();
        let bridge =
            PeersBridge::spawn(store.conn.clone(), root, wake).expect("spawn the storage bridge");
        let storage = PeerStorage {
            bridge: bridge.clone(),
        };
        storage
            .write("identity", b"private identity material")
            .expect("write");
        storage
            .write("peer/a/record", b"peer record")
            .expect("write");
        assert_eq!(
            storage.read("identity").expect("read"),
            Some(b"private identity material".to_vec())
        );
        let mut keys = storage.list("peer/").expect("list");
        keys.sort();
        assert_eq!(keys, vec!["peer/a/record".to_string()]);
        storage.delete("peer/a/record").expect("delete");
        assert_eq!(storage.read("peer/a/record").expect("read"), None);
        storage.delete("peer/a/record").expect("idempotent delete");
        // The database itself holds ciphertext only.
        let raw = store
            .conn
            .query("SELECT value FROM peer_storage WHERE key = 'identity'", ())
            .await
            .expect("raw read");
        let blob: Vec<u8> = raw[0].get(0).expect("blob");
        assert!(!blob.windows(8).any(|window| window == b"identity"));
        assert_ne!(blob, b"private identity material");
    }

    fn request_delivery(
        bridge: &PeersBridge,
        sender: &str,
        wire_id: &str,
        text: &str,
        attachments: Vec<inbound::IncomingFile>,
        metadata: Option<String>,
    ) -> bool {
        let (reply, answered) = std_mpsc::channel();
        bridge
            .requests
            .send(Request::Deliver {
                sender: sender.to_string(),
                wire_id: wire_id.to_string(),
                text: text.to_string(),
                attachments,
                metadata,
                reply,
            })
            .expect("queue a delivery");
        answered.recv().expect("reply")
    }

    fn files_named(dir: &std::path::Path, name: &str) -> usize {
        let mut count = 0;
        let mut pending = vec![dir.to_path_buf()];
        while let Some(current) = pending.pop() {
            let Ok(entries) = std::fs::read_dir(&current) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    pending.push(path);
                } else if path.file_name().and_then(std::ffi::OsStr::to_str) == Some(name) {
                    count += 1;
                }
            }
        }
        count
    }

    async fn wait_for_prepared_row(
        store: &crate::peers::store::PeersStore,
        inbound_id: &str,
    ) -> (String, serde_json::Value) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        loop {
            let rows = store
                .conn
                .query(
                    "SELECT status, text, work FROM messages WHERE inbound_id = ?1",
                    crate::db::params![inbound_id],
                )
                .await
                .expect("read staged row");
            if let Some(row) = rows.first()
                && row.get::<String>(0).unwrap() == "queued"
            {
                let text: String = row.get(1).unwrap();
                let work: String = row.get::<Option<String>>(2).unwrap().expect("work");
                return (text, serde_json::from_str(&work).expect("work JSON"));
            }
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for the prepared row"
            );
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    }

    #[tokio::test]
    async fn incoming_peer_message_is_an_agent_addressed_request_row_deduped_per_peer_by_wire_id() {
        let tmp = tempfile::TempDir::new().unwrap();
        let store = crate::peers::store::PeersStore::open(tmp.path())
            .await
            .expect("open peers store");
        let (wake, recorded) = crate::peers::recording_wake();
        let bridge = PeersBridge::spawn(store.conn.clone(), tmp.path().join("root"), wake)
            .expect("spawn bridge");
        let fp = "aa".repeat(32);
        let other = "cc".repeat(32);
        store::ensure_peer_row(&store.conn, &fp)
            .await
            .expect("ensure peer row");
        store::ensure_peer_row(&store.conn, &other)
            .await
            .expect("ensure other peer row");
        assert!(
            request_delivery(&bridge, &fp, "wire-1", "hello owner", Vec::new(), None),
            "first delivery is accepted"
        );
        assert!(
            request_delivery(&bridge, &fp, "wire-1", "hello owner", Vec::new(), None),
            "a redelivery is taken without inserting a second row"
        );
        assert!(
            request_delivery(&bridge, &other, "wire-1", "hi owner", Vec::new(), None),
            "the dedupe key is scoped per peer, so another sender's wire id is accepted"
        );
        crate::peers::wait_for_wakes(&recorded, 2).await;
        assert_eq!(
            recorded.lock().unwrap().len(),
            2,
            "the two accepted deliveries wake the assistant and the duplicate does not"
        );
        let inbound_id = format!("peer-in:{fp}:wire-1");
        let rows = store
            .conn
            .query(
                "SELECT sender, addressee, channel, account, is_request, status, text, work \
                 FROM messages WHERE inbound_id = ?1",
                crate::db::params![inbound_id],
            )
            .await
            .expect("read row");
        assert_eq!(rows.len(), 1);
        assert_eq!(
            rows[0].get::<String>(0).unwrap(),
            crate::agent_messages::peer_sender(&fp)
        );
        assert_eq!(
            rows[0].get::<String>(2).unwrap(),
            crate::peers::PEER_CHANNEL
        );
        assert_eq!(rows[0].get::<String>(3).unwrap(), "admin");
        assert_eq!(rows[0].get::<i64>(4).unwrap(), 1);
        assert_eq!(rows[0].get::<String>(5).unwrap(), "queued");
        assert_eq!(rows[0].get::<String>(6).unwrap(), "hello owner");
        assert!(rows[0].get::<Option<String>>(7).unwrap().is_none());
        let conv = store
            .conn
            .query(
                "SELECT id FROM conversations WHERE kind = 'assistant' AND account = 'admin'",
                (),
            )
            .await
            .expect("conversation");
        assert_eq!(
            rows[0].get::<String>(1).unwrap(),
            conv[0].get::<String>(0).unwrap()
        );
        // The peer row is not a conversation sender and never appears as the user's own request.
        assert!(!crate::agent_messages::is_conversation_sender(
            &crate::agent_messages::peer_sender(&fp)
        ));
        drop(bridge);
    }

    #[tokio::test]
    async fn a_terminal_outcome_updates_the_row_and_dedups_its_notice() {
        let tmp = tempfile::TempDir::new().unwrap();
        let store = crate::peers::store::PeersStore::open(tmp.path())
            .await
            .expect("open peers store");
        let fp = "bb".repeat(32);
        store::ensure_peer_row(&store.conn, &fp)
            .await
            .expect("ensure peer row");
        store::insert_outgoing(&store.conn, &fp, "ref-1", "hi peer", &[])
            .await
            .expect("insert outgoing");
        store::enqueue_outcome(&store.conn, &fp, "wire-2", "ref-1", "rights")
            .await
            .expect("queue outcome");
        let first = settle_queued_outcomes(&store.conn, tmp.path(), &PeerFence::default())
            .await
            .expect("drain");
        assert_eq!(
            first.len(),
            1,
            "the first drain wakes the owner's assistant"
        );
        store::enqueue_outcome(&store.conn, &fp, "wire-2", "ref-1", "rights")
            .await
            .expect("repeat outcome");
        let second = settle_queued_outcomes(&store.conn, tmp.path(), &PeerFence::default())
            .await
            .expect("repeat drain");
        assert!(second.is_empty(), "the notice is deduplicated");
        let rows = store
            .conn
            .query("SELECT state FROM peer_outgoing WHERE id = 'ref-1'", ())
            .await
            .expect("outgoing row");
        assert_eq!(rows[0].get::<String>(0).unwrap(), "failed");
        let inbound_id = format!("peer-outcome:{fp}:wire-2");
        let notices = store
            .conn
            .query(
                "SELECT COUNT(*) FROM messages WHERE inbound_id = ?1",
                crate::db::params![inbound_id],
            )
            .await
            .expect("notice count");
        assert_eq!(notices[0].get::<i64>(0).unwrap(), 1);
        let queued = store
            .conn
            .query("SELECT COUNT(*) FROM peer_outcomes", ())
            .await
            .expect("outcome queue");
        assert_eq!(
            queued[0].get::<i64>(0).unwrap(),
            0,
            "settled outcomes leave the queue"
        );
    }

    #[tokio::test]
    async fn an_attachment_outcome_notice_names_the_failed_attachments() {
        let tmp = tempfile::TempDir::new().unwrap();
        let store = crate::peers::store::PeersStore::open(tmp.path())
            .await
            .expect("open peers store");
        let fp = "ee".repeat(32);
        store::ensure_peer_row(&store.conn, &fp)
            .await
            .expect("ensure peer row");
        store::insert_outgoing(&store.conn, &fp, "ref-att", "with photo", &[])
            .await
            .expect("insert outgoing");
        store::enqueue_outcome(&store.conn, &fp, "wire-att", "ref-att", "attachment")
            .await
            .expect("queue outcome");
        let _ = settle_queued_outcomes(&store.conn, tmp.path(), &PeerFence::default())
            .await
            .expect("drain");
        let notices = store
            .conn
            .query(
                "SELECT text FROM messages WHERE inbound_id = ?1",
                crate::db::params![format!("peer-outcome:{fp}:wire-att")],
            )
            .await
            .expect("notice row");
        let notice: String = notices[0].get(0).unwrap();
        assert!(notice.contains("was not delivered"), "{notice}");
        assert!(
            notice.contains("the message's attachments failed to send"),
            "{notice}"
        );
    }

    #[tokio::test]
    async fn incoming_attachments_are_staged_prepared_and_deduped_per_peer() {
        let tmp = tempfile::TempDir::new().unwrap();
        let store = crate::peers::store::PeersStore::open(tmp.path())
            .await
            .expect("open peers store");
        let source = tempfile::TempDir::new().unwrap();
        let suffix = crate::generate_id();
        let photo_name = format!("photo-{suffix}.png");
        let report_name = format!("report-{suffix}.txt");
        let photo_path = source.path().join(&photo_name);
        let report_path = source.path().join(&report_name);
        tokio::fs::write(&photo_path, crate::util::test::solid_png(2, 2))
            .await
            .expect("write photo");
        tokio::fs::write(&report_path, b"report body")
            .await
            .expect("write report");
        let (wake, recorded) = crate::peers::recording_wake();
        let bridge = PeersBridge::spawn(store.conn.clone(), tmp.path().join("root"), wake)
            .expect("spawn bridge");
        let fp = "dd".repeat(32);
        store::ensure_peer_row(&store.conn, &fp)
            .await
            .expect("ensure peer row");
        let metadata = attachments::kinds_metadata(&[
            crate::channels::MediaMarkerKind::Image,
            crate::channels::MediaMarkerKind::File,
        ]);
        let files = || {
            vec![
                inbound::IncomingFile {
                    name: photo_name.clone(),
                    path: photo_path.clone(),
                },
                inbound::IncomingFile {
                    name: report_name.clone(),
                    path: report_path.clone(),
                },
            ]
        };
        assert!(
            request_delivery(
                &bridge,
                &fp,
                "wire-att",
                "with a file hello",
                files(),
                metadata.clone(),
            ),
            "an attachment delivery is now accepted"
        );
        let inbound_id = format!("peer-in:{fp}:wire-att");
        let (text, work) = wait_for_prepared_row(&store, &inbound_id).await;
        assert!(text.contains("with a file hello"), "{text}");
        let model = crate::util::ModelText::from_json(&work["parts"][0]["model"])
            .expect("prepared model segments");
        let plain = model.plain();
        assert!(plain.contains("[IMAGE:data:image/png;base64,"), "{plain}");
        assert!(plain.contains("with a file hello"), "{plain}");
        crate::peers::wait_for_wakes(&recorded, 1).await;
        let uploads = crate::users::personal_workspace_path(crate::users::ADMIN_USER_NAME)
            .join(crate::users::UPLOADS_DIR);
        assert_eq!(
            files_named(&uploads, &report_name),
            1,
            "the prepared attachment is copied once"
        );
        // A redelivery of the same wire id is taken but copies and inserts nothing new.
        assert!(
            request_delivery(
                &bridge,
                &fp,
                "wire-att",
                "with a file hello",
                files(),
                metadata,
            ),
            "a redelivery is taken"
        );
        let rows = store
            .conn
            .query(
                "SELECT COUNT(*) FROM messages WHERE inbound_id = ?1",
                crate::db::params![inbound_id],
            )
            .await
            .expect("count accepted rows");
        assert_eq!(rows[0].get::<i64>(0).unwrap(), 1);
        tokio::task::yield_now().await;
        assert_eq!(
            recorded.lock().unwrap().len(),
            1,
            "a redelivery does not wake the assistant again"
        );
        // The unique staged name has no leftover copy under the staging root, and the redelivery
        // copied no second workspace upload.
        assert!(
            crate::peers::staged_files_named(&photo_name).is_empty(),
            "the staged copy is discarded after preparation"
        );
        assert_eq!(
            files_named(&uploads, &report_name),
            1,
            "a redelivery copies no second attachment"
        );
        drop(bridge);
    }

    #[tokio::test]
    async fn queued_attachment_paths_survive_a_restart_and_are_offered_by_the_provider() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        let store = crate::peers::store::PeersStore::open(root)
            .await
            .expect("open peers store");
        let source = tempfile::TempDir::new().unwrap();
        let png = crate::util::test::solid_png(2, 2);
        let source_path = source.path().join("photo.png");
        tokio::fs::write(&source_path, png)
            .await
            .expect("write photo");
        let dir = attachments::create_outgoing_dir(root, "ref-restart").expect("outgoing dir");
        let saved = attachments::copy_into(&source_path, &dir, "photo.png")
            .await
            .expect("copy attachment");
        store::insert_outgoing(
            &store.conn,
            &"ff".repeat(32),
            "ref-restart",
            "with photo",
            &[(saved.to_string_lossy().into_owned(), MediaMarkerKind::Image)],
        )
        .await
        .expect("insert outgoing");
        store::mark_outgoing_queued(&store.conn, "ref-restart", "wire-restart")
            .await
            .expect("mark queued");
        drop(store);

        let reopened = crate::peers::store::PeersStore::open(root)
            .await
            .expect("reopen peers store");
        let (wake, _recorded) = crate::peers::recording_wake();
        let bridge = PeersBridge::spawn(reopened.conn.clone(), root.to_path_buf(), wake)
            .expect("spawn bridge after restart");
        let fields = bridge
            .provider_fields("ref-restart")
            .expect("the provider still fills the queued message after a restart");
        assert_eq!(fields.text, "with photo");
        assert_eq!(fields.attachments, vec![saved.clone()]);
        let metadata: serde_json::Value =
            serde_json::from_str(fields.metadata.as_deref().expect("kinds metadata"))
                .expect("metadata JSON");
        assert_eq!(metadata["kinds"], serde_json::json!(["image"]));
        assert!(saved.is_file(), "the durable attachment copy still exists");
        drop(bridge);
        drop(reopened);
    }

    #[tokio::test]
    async fn a_late_outcome_for_a_forgotten_peer_creates_no_bookkeeping_or_notice() {
        let tmp = tempfile::TempDir::new().unwrap();
        let store = crate::peers::store::PeersStore::open(tmp.path())
            .await
            .expect("open peers store");
        let fp = "ab".repeat(32);
        let (wake, _recorded) = crate::peers::recording_wake();
        let bridge = PeersBridge::spawn(store.conn.clone(), tmp.path().to_path_buf(), wake)
            .expect("spawn bridge");
        bridge.outcome(
            &fp,
            "wire-late",
            "ref-late",
            MessageOutcomeReason::Forgotten,
        );
        bridge.drain_outcomes().await.expect("drain late outcome");
        let outcomes: i64 = store
            .conn
            .query("SELECT COUNT(*) FROM peer_outcomes", ())
            .await
            .expect("count outcomes")[0]
            .get(0)
            .unwrap();
        assert_eq!(
            outcomes, 0,
            "no outcome row is recreated for an unknown peer"
        );
        let notices: i64 = store
            .conn
            .query(
                "SELECT COUNT(*) FROM messages WHERE inbound_id LIKE 'peer-outcome:%'",
                (),
            )
            .await
            .expect("count notices")[0]
            .get(0)
            .unwrap();
        assert_eq!(notices, 0, "no notice mentions the forgotten peer");
        drop(bridge);
    }

    #[tokio::test]
    async fn forgotten_and_orphan_outcomes_leave_no_rows_and_no_notices() {
        let tmp = tempfile::TempDir::new().unwrap();
        let store = crate::peers::store::PeersStore::open(tmp.path())
            .await
            .expect("open peers store");
        let fp = "ac".repeat(32);
        store::ensure_peer_row(&store.conn, &fp)
            .await
            .expect("insert a peer row");
        let (wake, _recorded) = crate::peers::recording_wake();
        let bridge = PeersBridge::spawn(store.conn.clone(), tmp.path().to_path_buf(), wake)
            .expect("spawn bridge");

        // A forgotten message's outcome is never a delivery-failed notice, even while the peer row
        // still exists (as it can after a failed library forget).
        bridge.outcome(
            &fp,
            "wire-dropped",
            "ref-dropped",
            MessageOutcomeReason::Forgotten,
        );
        bridge.drain_outcomes().await.expect("drain the outcome");

        // An outcome row whose peer row is gone is removed instead of being re-read forever.
        let orphan = "ad".repeat(32);
        store::ensure_peer_row(&store.conn, &orphan)
            .await
            .expect("insert the orphan's peer row");
        store::enqueue_outcome(&store.conn, &orphan, "wire-orphan", "ref-orphan", "rights")
            .await
            .expect("enqueue an outcome");
        let orphan_dir =
            attachments::create_outgoing_dir(tmp.path(), "ref-orphan").expect("outgoing dir");
        std::fs::write(orphan_dir.join("file.txt"), b"orphan").expect("write orphan file");
        store
            .conn
            .execute(
                "DELETE FROM peers WHERE fingerprint = ?1",
                crate::db::params![orphan],
            )
            .await
            .expect("remove the peer row");
        bridge.drain_outcomes().await.expect("drain the orphan");
        bridge.drain_outcomes().await.expect("drain again");

        // A peer with a pending forget cleanup marker is treated as forgotten even while its
        // product row still waits for a retried cleanup.
        let marked = "af".repeat(32);
        store::ensure_peer_row(&store.conn, &marked)
            .await
            .expect("insert the marked peer's row");
        store::enqueue_outcome(&store.conn, &marked, "wire-marked", "ref-marked", "rights")
            .await
            .expect("enqueue the marked peer's outcome");
        let marked_dir =
            attachments::create_outgoing_dir(tmp.path(), "ref-marked").expect("outgoing dir");
        std::fs::write(marked_dir.join("file.txt"), b"marked").expect("write marked file");
        store::mark_forget_cleanup(&store.conn, &marked, store::ForgetCleanup::Product)
            .await
            .expect("record the cleanup marker");
        bridge
            .drain_outcomes()
            .await
            .expect("drain the marked outcome");
        assert!(
            !marked_dir.exists(),
            "an outcome of a forgotten peer removes its outgoing directory"
        );

        let outcomes: i64 = store
            .conn
            .query("SELECT COUNT(*) FROM peer_outcomes", ())
            .await
            .expect("count outcomes")[0]
            .get(0)
            .unwrap();
        assert_eq!(outcomes, 0, "no outcome row survives");
        let notices: i64 = store
            .conn
            .query(
                "SELECT COUNT(*) FROM messages WHERE inbound_id LIKE 'peer-outcome:%'",
                (),
            )
            .await
            .expect("count notices")[0]
            .get(0)
            .unwrap();
        assert_eq!(notices, 0, "no notice mentions a forgotten peer");
        assert!(
            !orphan_dir.exists(),
            "an orphan outcome removes its outgoing attachment directory"
        );
        drop(bridge);
    }
}
