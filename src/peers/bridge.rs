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

use crate::db::Connection;

use super::{PEER_CHANNEL, Wake, store};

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
        has_attachments: bool,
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
}

/// The handle every library callback holds: the worker's request channel.
pub(crate) struct PeersBridge {
    requests: std_mpsc::Sender<Request>,
}

impl PeersBridge {
    /// Start the dedicated worker thread over `conn`, sealing records under `root`'s peer key.
    pub(crate) fn spawn(conn: Connection, root: PathBuf, wake: Wake) -> Result<Arc<Self>> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|error| {
                anyhow::anyhow!("starting the peers storage worker runtime failed: {error}")
            })?;
        let (requests, receiver) = std_mpsc::channel::<Request>();
        std::thread::Builder::new()
            .name("mahbot-peers-store".to_string())
            .spawn(move || {
                let mut worker = Worker::new(conn, root, wake);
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

    fn deliver(&self, sender: &str, wire_id: &str, text: &str, has_attachments: bool) -> bool {
        self.call(
            |reply| Request::Deliver {
                sender: sender.to_string(),
                wire_id: wire_id.to_string(),
                text: text.to_string(),
                has_attachments,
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
        let accepted = self.bridge.deliver(
            &delivery.sender.to_string(),
            &delivery.envelope.wire_id(),
            &delivery.text,
            !delivery.attachments.is_empty(),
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
    /// Outcomes the database could not take yet; kept here until a later drain records them.
    held_outcomes: Vec<store::PendingOutcome>,
}

impl Worker {
    fn new(conn: Connection, root: PathBuf, wake: Wake) -> Self {
        Self {
            conn,
            root,
            key: None,
            wake,
            held_outcomes: Vec::new(),
        }
    }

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
                    .block_on(store::outgoing_text(&self.conn, &reference))
                    .ok()
                    .flatten()
                    .map(|text| MessageFields {
                        text,
                        attachments: Vec::new(),
                        metadata: None,
                    });
                let _ = reply.send(answer);
            }
            Request::Deliver {
                sender,
                wire_id,
                text,
                has_attachments,
                reply,
            } => {
                if has_attachments {
                    tracing::info!(peer = %sender, "refusing an incoming peer message with attachments — text only");
                    let _ = reply.send(false);
                    return;
                }
                match runtime.block_on(deliver_inbound(&self.conn, &sender, &wire_id, text)) {
                    Ok(conversation) => {
                        if let Some(conversation) = conversation {
                            self.wake.wake(&conversation);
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
                self.handle_outcome(peer, wire_id, reference, reason.as_str(), runtime);
                let _ = reply.send(());
            }
            Request::DrainOutcomes { reply } => {
                let _ = reply.send(self.flush_outcomes(runtime));
            }
        }
    }

    /// Record one terminal outcome, then settle every queued one. An outcome the database
    /// cannot take now is held in memory and offered again on the next drain.
    fn handle_outcome(
        &mut self,
        peer: String,
        wire_id: String,
        reference: String,
        reason: &str,
        runtime: &tokio::runtime::Runtime,
    ) {
        let outcome = store::PendingOutcome {
            peer,
            wire_id,
            reference,
            reason: reason.to_string(),
        };
        match runtime.block_on(store::enqueue_outcome(
            &self.conn,
            &outcome.peer,
            &outcome.wire_id,
            &outcome.reference,
            &outcome.reason,
        )) {
            Ok(()) => match self.flush_outcomes(runtime) {
                Ok(wakes) => self.wake.wake_all(wakes),
                Err(error) => tracing::warn!(
                    peer = %outcome.peer,
                    error = %error,
                    "a recorded peer message outcome could not be settled yet; it stays queued \
                     for the next drain"
                ),
            },
            Err(error) => {
                tracing::warn!(
                    peer = %outcome.peer,
                    error = %error,
                    "a peer message outcome could not be recorded yet; it is held for the next \
                     drain"
                );
                hold_outcome(&mut self.held_outcomes, outcome);
            }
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
            .block_on(settle_queued_outcomes(&self.conn))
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

/// Insert one incoming peer message as an agent-addressed request row to the admin Assistant;
/// returns the conversation to wake, or `None` for a duplicate inbound id.
async fn deliver_inbound(
    conn: &Connection,
    sender: &str,
    wire_id: &str,
    text: String,
) -> Result<Option<String>> {
    let inbound_id = format!("peer-in:{sender}:{wire_id}");
    store::insert_admin_message(
        conn,
        crate::agent_messages::peer_sender(sender),
        text,
        Some(PEER_CHANNEL),
        Some(inbound_id),
    )
    .await
}

/// Deliver every queued terminal outcome: settle its outgoing row and deduplicated owner notice.
/// Returns the conversations to wake; a failed row stays queued for the next pass.
async fn settle_queued_outcomes(conn: &Connection) -> Result<Vec<String>> {
    let mut wakes = Vec::new();
    for outcome in store::pending_outcomes(conn).await? {
        let content = outcome_notice_content(conn, &outcome).await?;
        let inbound_id = format!("peer-outcome:{}:{}", outcome.peer, outcome.wire_id);
        if let Some(conversation) =
            store::settle_outcome(conn, &outcome, content, inbound_id).await?
        {
            wakes.push(conversation);
        }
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
        "rights" => "the peer's side refused it — the peer may have revoked the «переписка» \
             (messaging) right on their side"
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
        let wake = Wake::recording(
            tokio::runtime::Handle::current(),
            Arc::new(std::sync::Mutex::new(Vec::new())),
        );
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

    #[tokio::test]
    async fn incoming_peer_message_is_an_agent_addressed_request_row_deduped_per_peer_by_wire_id() {
        let tmp = tempfile::TempDir::new().unwrap();
        let store = crate::peers::store::PeersStore::open(tmp.path())
            .await
            .expect("open peers store");
        let fp = "aa".repeat(32);
        let other = "cc".repeat(32);
        let first = deliver_inbound(&store.conn, &fp, "wire-1", "hello owner".to_string())
            .await
            .expect("deliver");
        assert!(first.is_some(), "first delivery wakes the assistant");
        let second = deliver_inbound(&store.conn, &fp, "wire-1", "hello owner".to_string())
            .await
            .expect("duplicate deliver");
        assert!(second.is_none(), "a redelivery inserts no second row");
        let from_other = deliver_inbound(&store.conn, &other, "wire-1", "hi owner".to_string())
            .await
            .expect("another peer's delivery");
        assert!(
            from_other.is_some(),
            "the dedupe key is scoped per peer, so another sender's wire id is accepted"
        );
        let inbound_id = format!("peer-in:{fp}:wire-1");
        let rows = store
            .conn
            .query(
                "SELECT sender, addressee, channel, account, is_request, status, text \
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
        assert_eq!(rows[0].get::<String>(2).unwrap(), PEER_CHANNEL);
        assert_eq!(rows[0].get::<String>(3).unwrap(), "admin");
        assert_eq!(rows[0].get::<i64>(4).unwrap(), 1);
        assert_eq!(rows[0].get::<String>(5).unwrap(), "queued");
        assert_eq!(rows[0].get::<String>(6).unwrap(), "hello owner");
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
    }

    #[tokio::test]
    async fn a_terminal_outcome_updates_the_row_and_dedups_its_notice() {
        let tmp = tempfile::TempDir::new().unwrap();
        let store = crate::peers::store::PeersStore::open(tmp.path())
            .await
            .expect("open peers store");
        let fp = "bb".repeat(32);
        store::insert_outgoing(&store.conn, "ref-1", "hi peer")
            .await
            .expect("insert outgoing");
        store::enqueue_outcome(&store.conn, &fp, "wire-2", "ref-1", "rights")
            .await
            .expect("queue outcome");
        let first = settle_queued_outcomes(&store.conn).await.expect("drain");
        assert_eq!(
            first.len(),
            1,
            "the first drain wakes the owner's assistant"
        );
        store::enqueue_outcome(&store.conn, &fp, "wire-2", "ref-1", "rights")
            .await
            .expect("repeat outcome");
        let second = settle_queued_outcomes(&store.conn)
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
    async fn incoming_attachments_are_refused_while_text_is_accepted() {
        let tmp = tempfile::TempDir::new().unwrap();
        let store = crate::peers::store::PeersStore::open(tmp.path())
            .await
            .expect("open peers store");
        let recorded = Arc::new(std::sync::Mutex::new(Vec::new()));
        let wake = Wake::recording(tokio::runtime::Handle::current(), recorded.clone());
        let bridge = PeersBridge::spawn(store.conn.clone(), tmp.path().join("root"), wake)
            .expect("spawn bridge");
        let fp = "dd".repeat(32);
        let (reply, answered) = std_mpsc::channel();
        bridge
            .requests
            .send(Request::Deliver {
                sender: fp.clone(),
                wire_id: "wire-att".to_string(),
                text: "with a file".to_string(),
                has_attachments: true,
                reply,
            })
            .expect("queue an attachment delivery");
        assert!(!answered.recv().expect("reply"));
        let inbound_id = format!("peer-in:{fp}:wire-att");
        let rows = store
            .conn
            .query(
                "SELECT COUNT(*) FROM messages WHERE inbound_id = ?1",
                crate::db::params![inbound_id.clone()],
            )
            .await
            .expect("count refused rows");
        assert_eq!(rows[0].get::<i64>(0).unwrap(), 0);

        let (reply, answered) = std_mpsc::channel();
        bridge
            .requests
            .send(Request::Deliver {
                sender: fp,
                wire_id: "wire-att".to_string(),
                text: "text only".to_string(),
                has_attachments: false,
                reply,
            })
            .expect("queue a text delivery");
        assert!(answered.recv().expect("reply"));
        let rows = store
            .conn
            .query(
                "SELECT COUNT(*) FROM messages WHERE inbound_id = ?1",
                crate::db::params![inbound_id],
            )
            .await
            .expect("count accepted rows");
        assert_eq!(rows[0].get::<i64>(0).unwrap(), 1);
        for _ in 0..100 {
            if !recorded.lock().unwrap().is_empty() {
                break;
            }
            tokio::task::yield_now().await;
        }
        assert_eq!(
            recorded.lock().unwrap().len(),
            1,
            "only the accepted text delivery wakes the assistant"
        );
        drop(bridge);
    }
}
