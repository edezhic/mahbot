//! IPC endpoint of the `mahbot debug` read-only CLI, and of the command-line operation channel.
//!
//! Single-process mode holds the store's flock, so the CLI cannot open a live store; the running
//! instance instead serves read-only SQL over a local socket (Unix-domain socket, or a named pipe
//! on Windows).
//!
//! Four request shapes share it, all length-prefixed JSON (`[u32 LE payload_len][payload]`): a
//! diagnostic query (`IpcRequest` with no `call` → `QueryResponse`), a command-line operation (the
//! frame carries `call` → `CallReply`), a typed surface request (the frame carries `surface` →
//! [`SurfaceReply`], the same queries and commands the GUI main page uses), and a second launch
//! asking the running copy to raise its window — or, when the running copy has no window and the
//! launch is itself windowed, to shut down so the launch can take over as the windowed instance
//! ([`crate::window_requests`]).
//!
//! A frame that carries a `call` is an operation; a diagnostic query names a physical store
//! (`core` or `logs`; `raise` asks for a window raise and queries nothing), and an unknown store is
//! refused as before. The call channel is same-user-only like the diagnostic one, and FAIL-CLOSED:
//! if the socket could not be restricted to the instance's own user, queries keep working and
//! operations are refused.
//!
//! Neither side gives up on an accepted operation: the instance answers every call it took (holding
//! a flight guard the graceful drain waits for) and the client reads that answer unbounded; only
//! the wait for the product to come up is bounded — queries to [`crate::db::read_limit`],
//! operations to [`ipc_bound_timeout`]. A tool is served by name only when a [`crate::cli`] family
//! fronts it; `ask` has its own branch ([`crate::ask`]).
//!
//! Write enforcement is the store's own: [`crate::db::reader_refusal`]'s forms are refused on
//! either path — a read-only connection (`PRAGMA query_only = 1`) on a store that serves reads, the
//! writing connection under one hold of its mutex on one that does not. The client adds
//! [`crate::db::debug::validate_read_only`].

use std::path::{Path, PathBuf};
use std::time::Duration;

use interprocess::local_socket::tokio::prelude::*;
use interprocess::local_socket::traits::Stream as _;
use interprocess::local_socket::{GenericFilePath, ListenerOptions, Name};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tracing::{debug, warn};

use crate::db::{ReadonlyRows, Value};

/// Max rows per query (LIMIT+1 semantics).
pub(crate) const IPC_ROW_LIMIT: usize = 10_000;

#[cfg(not(windows))]
const IPC_SOCKET_FILE_NAME: &str = "mahbot-debug.sock";
/// Windows pipe prefix: the namespace is global and `GenericFilePath` needs it.
#[cfg(windows)]
const IPC_PIPE_PREFIX: &str = r"\\.\pipe\mahbot-debug-";

/// Retry window of the OPERATION channel while an instance holds the lock but has not bound yet
/// (boot, self-update); only undelivered attempts are retried. Queries use
/// [`crate::db::read_limit`].
const IPC_BOUND_TIMEOUT_SECS: u64 = 15;

/// [`IPC_BOUND_TIMEOUT_SECS`], overridable via `MAHBOT_IPC_BOUND_TIMEOUT_SECS` (0 = one attempt).
pub(crate) fn ipc_bound_timeout() -> std::time::Duration {
    crate::util::env_duration_secs("MAHBOT_IPC_BOUND_TIMEOUT_SECS", IPC_BOUND_TIMEOUT_SECS)
}

/// Backoff (ms) until the socket is bound.
const IPC_RETRY_BACKOFF_MS: [u64; 6] = [50, 100, 200, 400, 800, 1600];

const FRAME_LEN: usize = std::mem::size_of::<u32>();

/// Max frame payload (bytes), enforced on read against a multi-GiB allocation. Sized for a
/// base64-encoded upload of the product's largest file (50 MiB → ~67 MiB) with headroom.
const MAX_FRAME_LEN: usize = 128 * 1024 * 1024;

/// Resolve the endpoint: a socket file under the storage root, or a Windows pipe scoped to that
/// location. Both sides call this.
#[must_use]
fn socket_path(storage_root: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        use sha2::{Digest, Sha256};

        // Digest of the location: a pipe name allows no backslash, is case-insensitive and must
        // stay under 256 chars. 16 hex chars of SHA-256 over the canonicalized, lowercased path.
        let resolved =
            std::fs::canonicalize(storage_root).unwrap_or_else(|_| storage_root.to_path_buf());
        let digest = crate::util::hex_string(&Sha256::digest(
            resolved.to_string_lossy().to_lowercase().as_bytes(),
        ));
        PathBuf::from(format!("{IPC_PIPE_PREFIX}{}", &digest[..16]))
    }
    #[cfg(not(windows))]
    {
        storage_root.join(IPC_SOCKET_FILE_NAME)
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "t", content = "v", rename_all = "snake_case")]
pub(crate) enum WireValue {
    Null,
    Integer(i64),
    /// serde_json writes non-finite floats as `null`; map it back so NaN round-trips.
    Real(#[serde(deserialize_with = "de_real")] f64),
    Text(String),
    Blob(String),
}

/// A finite JSON number, or `null` (NaN/Inf) as `NaN`.
fn de_real<'de, D>(d: D) -> std::result::Result<f64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v = <Option<f64> as serde::Deserialize>::deserialize(d)?;
    Ok(v.unwrap_or(f64::NAN))
}

impl WireValue {
    pub(crate) fn from_turso(v: &Value) -> Self {
        match v {
            Value::Null => WireValue::Null,
            Value::Integer(i) => WireValue::Integer(*i),
            Value::Real(f) => WireValue::Real(*f),
            Value::Text(s) => WireValue::Text(s.clone()),
            Value::Blob(b) => WireValue::Blob(crate::util::base64_encode(b)),
        }
    }

    pub(crate) fn to_turso(&self) -> Value {
        match self {
            WireValue::Null => Value::Null,
            WireValue::Integer(i) => Value::Integer(*i),
            WireValue::Real(f) => Value::Real(*f),
            WireValue::Text(s) => Value::Text(s.clone()),
            WireValue::Blob(b) => Value::Blob(crate::util::base64_decode(b).unwrap_or_default()),
        }
    }

    /// As [`crate::db::format_cell`] prints it.
    #[must_use]
    pub(crate) fn format(&self) -> String {
        crate::db::format_cell(&self.to_turso())
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct IpcRequest {
    pub store: String, // "core"/"logs" (physical stores), "raise" (window raise), or empty on a call frame
    pub sql: String,
    #[serde(default)]
    pub params: Vec<WireValue>,
    /// Operation shape only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call: Option<CallRequest>,
    /// Surface shape only: a typed surface request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface: Option<crate::surface::SurfaceRequest>,
    /// Raise shape only: a launch that is itself windowed asks a windowless running copy to shut
    /// down gracefully so this launch can take over as the windowed instance. Absent on a legacy
    /// request, which only ever asks for a raise.
    #[serde(default)]
    pub takeover: bool,
}

/// The answer to a surface request over the local IPC channel. The response stays raw JSON so a
/// newer or older peer's answer shape can never make the envelope unreadable.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, Default)]
pub(crate) struct SurfaceReply {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// The request was not taken on (starting or shutting down): nothing ran, a retry is safe.
    #[serde(default)]
    pub retry: bool,
    /// The instance can never serve it (unrestricted socket, failed boot): not retried.
    #[serde(default)]
    pub unavailable: bool,
    /// The head answered the request with an error from its dispatcher rather than the request
    /// being lost, so the request is no longer in flight. This does not promise the operation had
    /// no partial side effects; for a chat send, an error means the message was not accepted, so
    /// the uploads it named are unsent and may be discarded.
    #[serde(default)]
    pub definite_refusal: bool,
}

/// One attempt at a surface request over the local IPC channel.
pub(crate) enum SurfaceAttempt {
    Answered(SurfaceReply),
    NotServed(String),
    Severed(anyhow::Error),
}

/// A second launch's value: not a store, nothing queried — it asks this copy to raise its window
/// ([`crate::window_requests`]).
const RAISE_STORE: &str = "raise";

/// One operation: the addressed name (a tool, or `ask`) and its arguments.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct CallRequest {
    pub tool: String,
    pub args: serde_json::Value,
    /// Where produced files go, resolved by the caller; a command-line operand no tool sees. Only
    /// the producing families send one and only the file-writing tools read it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_dir: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum CallOutcome {
    Done,
    /// Only part was done, and the answer says which; still a failure for the caller.
    Partial,
    /// The tool errored and nothing ran; its answer goes on the answer stream.
    Refused,
    /// Taken on and did not go through; `answer` is the reason, for the diagnostic stream. `ask`
    /// uses it for every failure that has no answer to print.
    Failed,
    /// Not taken right now (starting, shutting down); nothing ran, a retry is safe.
    NotAccepted,
    /// The instance can never serve operations (an unrestricted socket, a failed boot), fronts no
    /// family for this tool, or is not ready.
    Unavailable,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct CallReply {
    pub outcome: CallOutcome,
    pub answer: String,
}

impl CallReply {
    fn with(outcome: CallOutcome, answer: impl Into<String>) -> Self {
        Self {
            outcome,
            answer: answer.into(),
        }
    }

    pub(crate) fn done(answer: impl Into<String>) -> Self {
        Self::with(CallOutcome::Done, answer)
    }

    /// Carried out in part.
    pub(crate) fn partial(answer: impl Into<String>) -> Self {
        Self::with(CallOutcome::Partial, answer)
    }

    pub(crate) fn refused(answer: impl Into<String>) -> Self {
        Self::with(CallOutcome::Refused, answer)
    }

    /// Taken on and did not go through.
    pub(crate) fn failed(answer: impl Into<String>) -> Self {
        Self::with(CallOutcome::Failed, answer)
    }

    /// Not taken; nothing ran, a retry is safe.
    pub(crate) fn not_accepted(answer: impl Into<String>) -> Self {
        Self::with(CallOutcome::NotAccepted, answer)
    }

    /// Cannot be taken right now, nothing ran; its sentence says whether a later attempt may help.
    pub(crate) fn unavailable(answer: impl Into<String>) -> Self {
        Self::with(CallOutcome::Unavailable, answer)
    }
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub(crate) struct QueryResponse {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<WireValue>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default)]
    pub truncated: bool,
    /// Raise shape only: the running copy has no window and is shutting down so the requesting
    /// launch can take over as the windowed instance.
    #[serde(default)]
    pub takeover: bool,
}

async fn write_frame<S>(stream: &mut S, payload: &[u8]) -> std::io::Result<()>
where
    S: AsyncWrite + Unpin,
{
    let len = u32::try_from(payload.len())
        .map_err(|_| std::io::Error::other("payload too large for IPC frame"))?;
    stream.write_all(&len.to_le_bytes()).await?;
    stream.write_all(payload).await?;
    stream.flush().await
}

async fn read_frame<S>(stream: &mut S) -> std::io::Result<Vec<u8>>
where
    S: AsyncRead + Unpin,
{
    let mut len_buf = [0u8; FRAME_LEN];
    stream.read_exact(&mut len_buf).await?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len > MAX_FRAME_LEN {
        return Err(std::io::Error::other(format!(
            "IPC frame too large: {len} bytes (max {MAX_FRAME_LEN})"
        )));
    }
    let mut payload = vec![0u8; len];
    stream.read_exact(&mut payload).await?;
    Ok(payload)
}

fn response_from_rows(rows: ReadonlyRows) -> QueryResponse {
    QueryResponse {
        columns: rows.columns,
        rows: rows
            .rows
            .into_iter()
            .map(|row| row.iter().map(WireValue::from_turso).collect())
            .collect(),
        error: None,
        truncated: rows.truncated,
        takeover: false,
    }
}

fn response_error(msg: &str) -> QueryResponse {
    QueryResponse {
        error: Some(msg.to_string()),
        ..Default::default()
    }
}

/// Serialize a response into a frame and write it. (serde_json emits `null`, not an error, for
/// non-finite floats, so this never fails for these types.)
async fn write_json_frame<S, T>(stream: &mut S, message: &T) -> std::io::Result<()>
where
    S: AsyncWrite + Unpin,
    T: serde::Serialize,
{
    let payload = serde_json::to_vec(message).map_err(std::io::Error::other)?;
    write_frame(stream, &payload).await
}

/// The one malformed-frame answer, so every undecodable request reads the same.
fn malformed_response(e: impl std::fmt::Display) -> QueryResponse {
    response_error(&format!("malformed IPC request: {e}"))
}

/// Why an unrestricted endpoint serves no operations: the channel can carry a side effect.
const UNRESTRICTED_CHANNEL: &str =
    "the command-line channel could not be restricted to this machine's own user";

/// The answer when the socket could not be restricted.
fn unrestricted_answer() -> String {
    format!(
        "{UNRESTRICTED_CHANNEL}, so operations are not served through it (diagnostic queries are \
         unaffected)"
    )
}

/// Serve one typed surface request: the same startup gate as the operation channel, then the
/// head dispatcher.
async fn surface_reply(surface: crate::surface::SurfaceRequest) -> SurfaceReply {
    if let Some(refusal) = crate::cli::wait_for_service().await.refusal() {
        return SurfaceReply {
            error: Some(refusal.message.to_string()),
            unavailable: refusal.unavailable,
            retry: refusal.retry,
            ..SurfaceReply::default()
        };
    }
    match crate::surface::head::handle(surface).await {
        Ok(response) => match serde_json::to_value(&response) {
            Ok(response) => SurfaceReply {
                response: Some(response),
                ..SurfaceReply::default()
            },
            Err(error) => SurfaceReply {
                error: Some(format!("the answer could not be encoded: {error}")),
                ..SurfaceReply::default()
            },
        },
        Err(error) => SurfaceReply {
            error: Some(error),
            definite_refusal: true,
            ..SurfaceReply::default()
        },
    }
}

async fn handle_connection(
    mut stream: LocalSocketStream,
    log_store: std::sync::Arc<crate::logs::LogStore>,
    serve_calls: bool,
) -> anyhow::Result<()> {
    let payload = read_frame(&mut stream).await?;
    let req: IpcRequest = match serde_json::from_slice(&payload) {
        Ok(req) => req,
        Err(e) => {
            let resp = malformed_response(e);
            write_json_frame(&mut stream, &resp).await?;
            return Ok(());
        }
    };

    // A second launch asks this copy to raise its window; a windowed one asks a copy without a
    // window to shut down so it can take over. Not served during a drain or exit.
    if req.store == RAISE_STORE {
        let resp = if !serve_calls {
            response_error(&raise_line(UNRESTRICTED_CHANNEL))
        } else if crate::shutdown::aborting() {
            response_error(&raise_line(shutting_down_reason()))
        } else if !crate::window_requests::windowed() {
            if req.takeover && crate::shutdown::begin_takeover() {
                let accepted = QueryResponse {
                    takeover: true,
                    ..Default::default()
                };
                write_json_frame(&mut stream, &accepted).await?;
                return Ok(());
            }
            // A plain raise gets the no-window line; a takeover that lost the claim to a concurrent
            // launch is told the instance is already draining to restart.
            if req.takeover {
                response_error(&raise_line(shutting_down_reason()))
            } else {
                response_error(&service_line())
            }
        } else {
            match crate::window_requests::raise().await {
                Ok(()) => QueryResponse::default(),
                Err(reason) => response_error(&raise_line(&reason)),
            }
        };
        write_json_frame(&mut stream, &resp).await?;
        return Ok(());
    }

    // Surface shape: a typed request served by the head dispatcher.
    if let Some(surface) = req.surface {
        let _flight = serve_calls.then(crate::cli::instance::hold_flight);
        let reply = if serve_calls {
            surface_reply(surface).await
        } else {
            SurfaceReply {
                error: Some(unrestricted_answer()),
                unavailable: true,
                ..SurfaceReply::default()
            }
        };
        write_json_frame(&mut stream, &reply).await?;
        return Ok(());
    }

    // Operation shape: the frame carries a `call`.
    if let Some(call) = req.call {
        // One guard covers the whole flight, so a drain or update hand-off cannot end the process
        // with an accepted operation unanswered.
        let _flight = serve_calls.then(crate::cli::instance::hold_flight);
        let reply = if serve_calls {
            crate::cli::instance::execute(call).await
        } else {
            CallReply::unavailable(unrestricted_answer())
        };
        write_json_frame(&mut stream, &reply).await?;
        return Ok(());
    }

    let conn = match req.store.as_str() {
        "logs" => Some(log_store.conn.clone()),
        "core" => crate::db::DOMAIN_CONN.get().cloned(),
        other => {
            let resp = response_error(&format!(
                "unknown store '{other}' (expected \"core\" or \"logs\")"
            ));
            write_json_frame(&mut stream, &resp).await?;
            return Ok(());
        }
    };

    let resp = match conn {
        Some(conn) => {
            let params: Vec<Value> = req.params.iter().map(WireValue::to_turso).collect();
            match conn.query_readonly(&req.sql, params, IPC_ROW_LIMIT).await {
                Ok(rows) => response_from_rows(rows),
                Err(e) => response_error(&format!("{e}")),
            }
        }
        None => response_error("the requested store is not initialized"),
    };

    write_json_frame(&mut stream, &resp).await?;
    Ok(())
}

/// Spawn the instance-side listener; call after `DOMAIN_CONN` / `LOG_STORE` are set.
pub async fn run_ipc_listener(
    storage_root: &std::path::Path,
    log_store: std::sync::Arc<crate::logs::LogStore>,
) {
    let socket = socket_path(storage_root);

    let name: Name<'static> = match socket.as_path().to_fs_name::<GenericFilePath>() {
        Ok(name) => name.into_owned(),
        Err(e) => {
            warn!(
                error = %e,
                socket = %socket.display(),
                "ipc: cannot build socket name; debug IPC disabled"
            );
            return;
        }
    };

    let mut opts = ListenerOptions::new();
    opts = opts.name(name).try_overwrite(true);

    let listener = match opts.create_tokio() {
        Ok(l) => l,
        Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => {
            warn!(
                error = %e,
                socket = %socket.display(),
                "ipc: socket already in use (another instance?); debug IPC disabled"
            );
            return;
        }
        Err(e) => {
            warn!(
                error = %e,
                socket = %socket.display(),
                "ipc: cannot bind debug socket; debug IPC disabled"
            );
            return;
        }
    };
    // Owner-only perms: `ListenerOptions::mode` `fchmod`s the fd and fails on macOS UDS, so `chmod`
    // by path. Whether it took decides whether OPERATIONS are served.
    #[cfg(unix)]
    let serve_calls = {
        use std::os::unix::fs::PermissionsExt;
        match std::fs::set_permissions(&socket, std::fs::Permissions::from_mode(0o600)) {
            Ok(()) => true,
            Err(e) => {
                warn!(
                    error = %e,
                    socket = %socket.display(),
                    "ipc: failed to restrict debug socket perms — diagnostics keep working, \
                     command-line operations are refused"
                );
                false
            }
        }
    };
    #[cfg(not(unix))]
    let serve_calls = true;
    debug!(socket = %socket.display(), "ipc: debug query listener running");
    let shutdown = crate::shutdown::shutdown_token();

    loop {
        tokio::select! {
            () = shutdown.cancelled() => {
                debug!("ipc: shutdown — closing debug query listener");
                break;
            }
            accepted = listener.accept() => {
                match accepted {
                    Ok(stream) => {
                        let store = log_store.clone();
                        tokio::spawn(async move {
                            if let Err(e) = handle_connection(stream, store, serve_calls).await {
                                debug!(error = %e, "ipc: connection handling error");
                            }
                        });
                    }
                    Err(e) => {
                        warn!(error = %e, "ipc: accept error");
                    }
                }
            }
        }
    }
}

/// One read-only attempt. Only a never-delivered attempt is worth sending again.
enum Attempt {
    Answered(QueryResponse),
    /// Never established.
    NotDelivered(String),
    /// Sent, unanswered.
    NoAnswer,
    /// Sent, exchange broke.
    Broken(String),
}

/// Connect, send, wait what is left of the budget. The connect is OUTSIDE the wait, so a refusal
/// reads as "nothing delivered", and the wait is read after it, so an attempt cannot overrun the
/// budget by the connect's own duration.
async fn ipc_query_once(
    root: &Path,
    req: &IpcRequest,
    read: crate::db::read_limit::Read<'_>,
) -> Attempt {
    let socket = socket_path(root);
    let name = match socket.as_path().to_fs_name::<GenericFilePath>() {
        Ok(name) => name,
        Err(e) => return Attempt::NotDelivered(e.to_string()),
    };
    let mut stream = match LocalSocketStream::connect(name).await {
        Ok(stream) => stream,
        Err(e) => return Attempt::NotDelivered(e.to_string()),
    };
    let payload = match serde_json::to_vec(req) {
        Ok(payload) => payload,
        Err(e) => return Attempt::Broken(e.to_string()),
    };
    // A budget spent during the connect cannot be waited on, and a zero wait is not an immediate
    // failure for the timer — its first poll can let an answer through — so it is the limit
    // outright, as `NoAnswer`, since a connect succeeded and the query must not be sent again.
    let wait = read.remaining();
    if wait.is_zero() {
        return Attempt::NoAnswer;
    }
    match tokio::time::timeout(wait, async {
        write_frame(&mut stream, &payload).await?;
        let p = read_frame(&mut stream).await?;
        Ok::<QueryResponse, anyhow::Error>(serde_json::from_slice(&p)?)
    })
    .await
    {
        // A write timeout is `NoAnswer`: nothing is resent after a possible delivery.
        Err(_elapsed) => Attempt::NoAnswer,
        Ok(Err(e)) => Attempt::Broken(format!("{e:#}")),
        Ok(Ok(resp)) => Attempt::Answered(resp),
    }
}

/// Backoff for `attempt` (0-based), clamped.
pub(crate) fn retry_backoff(attempt: usize) -> Duration {
    Duration::from_millis(IPC_RETRY_BACKOFF_MS[attempt.min(IPC_RETRY_BACKOFF_MS.len() - 1)])
}

/// Client wording when the location is held but the channel cannot be reached: a bare OS error
/// would read as "the store is gone" rather than "an instance is running, its store left alone".
fn channel_unreachable(socket: &Path) -> String {
    format!(
        "a mahbot instance is running against this storage location and holds its stores, but its \
         debug channel at {} could not be reached — the live store was left untouched",
        socket.display()
    )
}

/// [`channel_unreachable`] with the transport's error appended.
fn unreachable(socket: &Path, detail: &str) -> anyhow::Error {
    anyhow::anyhow!("{}: {detail}", channel_unreachable(socket))
}

/// The failure for a budget spent before another attempt, or the limit's own if none ran.
fn not_attempted(undelivered: Option<&str>, spent: anyhow::Error, socket: &Path) -> anyhow::Error {
    undelivered.map_or(spent, |detail| unreachable(socket, detail))
}

/// What a finished attempt means to the retry loop — one classification for both clients.
enum AttemptOutcome {
    Answer(QueryResponse),
    /// Never taken: retry after the backoff, carrying the error for a budget that runs out first.
    Resend(String),
    /// Not sent again.
    Report(anyhow::Error),
}

/// Classify one attempt, framing everything but the limit's own failure with
/// [`channel_unreachable`].
fn classify(
    attempt: Attempt,
    read: crate::db::read_limit::Read<'_>,
    socket: &Path,
) -> AttemptOutcome {
    match attempt {
        // Not an answer.
        Attempt::Answered(resp) => {
            if read.remaining().is_zero() {
                AttemptOutcome::Report(read.timeout())
            } else {
                AttemptOutcome::Answer(resp)
            }
        }
        // Retryable while budget remains.
        Attempt::NotDelivered(e) => {
            if read.remaining().is_zero() {
                AttemptOutcome::Report(unreachable(socket, &e))
            } else {
                AttemptOutcome::Resend(e)
            }
        }
        // Sent, so never resent: the limit's own failure.
        Attempt::NoAnswer => AttemptOutcome::Report(read.timeout()),
        Attempt::Broken(e) => AttemptOutcome::Report(unreachable(socket, &e)),
    }
}

/// Bounded-retry async client for `mahbot debug` while the location is held but the socket is not
/// yet bound; use it only when the probe reports
/// [`Held`](crate::util::lock::InstanceLockState::Held). It runs under the command's read budget
/// ([`crate::db::read_limit`]), resends only a never-delivered attempt, and leaves arming the
/// limit's process-ending half to the caller.
pub(crate) async fn ipc_query_with_wait(
    storage_root: &Path,
    req: &IpcRequest,
    read: crate::db::read_limit::Read<'_>,
) -> anyhow::Result<QueryResponse> {
    let socket = socket_path(storage_root);
    // Transport error of the last never-delivered attempt.
    let mut undelivered: Option<String> = None;
    let mut attempt = 0usize;
    loop {
        // Per attempt, before another query goes out.
        if let Err(spent) = read.check() {
            return Err(not_attempted(undelivered.as_deref(), spent, &socket));
        }
        match classify(ipc_query_once(storage_root, req, read).await, read, &socket) {
            AttemptOutcome::Answer(resp) => return Ok(resp),
            AttemptOutcome::Resend(e) => {
                undelivered = Some(e);
                // Never sleep past the budget, so the read ends at the limit.
                tokio::time::sleep(retry_backoff(attempt).min(read.remaining())).await;
                attempt += 1;
            }
            AttemptOutcome::Report(e) => return Err(e),
        }
    }
}

/// Synchronous twin of [`ipc_query_with_wait`] for `bench-openrouter`'s config resolution, which
/// cannot await. Same rules, plus this is the only end a wedged exchange has where local sockets
/// carry no timeout (Windows pipes).
pub(crate) fn ipc_query_sync(
    storage_root: &Path,
    req: &IpcRequest,
    read: crate::db::read_limit::Read<'_>,
) -> anyhow::Result<QueryResponse> {
    let socket = socket_path(storage_root);
    let mut undelivered: Option<String> = None;
    let mut attempt = 0usize;
    loop {
        // Budget spent before another query.
        if let Err(spent) = read.check() {
            return Err(not_attempted(undelivered.as_deref(), spent, &socket));
        }
        match classify(ipc_query_sync_once(storage_root, req, read), read, &socket) {
            AttemptOutcome::Answer(resp) => return Ok(resp),
            AttemptOutcome::Resend(e) => {
                undelivered = Some(e);
                // Never sleep past the budget.
                std::thread::sleep(retry_backoff(attempt).min(read.remaining()));
                attempt += 1;
            }
            AttemptOutcome::Report(e) => return Err(e),
        }
    }
}

fn ipc_query_sync_once(
    storage_root: &Path,
    req: &IpcRequest,
    read: crate::db::read_limit::Read<'_>,
) -> Attempt {
    let mut stream = match connect_sync(storage_root) {
        Ok(stream) => stream,
        Err(e) => return Attempt::NotDelivered(e),
    };
    // Read AFTER the connect, so its duration cannot overrun the budget; a spent budget is
    // `NoAnswer` (a zero OS timeout means "no timeout").
    let wait = read.remaining();
    if wait.is_zero() {
        return Attempt::NoAnswer;
    }
    // Best-effort bound: socket timeouts turn a wedged read into the limit's own failure, but
    // Windows pipes carry none — the caller's watchdog really ends it.
    let _ = stream.set_recv_timeout(Some(wait));
    let _ = stream.set_send_timeout(Some(wait));
    match exchange_sync(&mut stream, req) {
        // A timed-out send or read gets the same answer as the async client's: the limit.
        Err(e) if timed_out(&e) => Attempt::NoAnswer,
        Err(e) => Attempt::Broken(e.to_string()),
        Ok(payload) => match serde_json::from_slice(&payload) {
            Ok(resp) => Attempt::Answered(resp),
            Err(e) => Attempt::Broken(e.to_string()),
        },
    }
}

fn connect_sync(storage_root: &Path) -> Result<interprocess::local_socket::Stream, String> {
    let socket = socket_path(storage_root);
    let name = socket
        .as_path()
        .to_fs_name::<GenericFilePath>()
        .map_err(|e| e.to_string())?;
    // `Stream::connect` is on the sync trait, not the enum: call it fully-qualified.
    <interprocess::local_socket::Stream as interprocess::local_socket::traits::Stream>::connect(
        name,
    )
    .map_err(|e| e.to_string())
}

/// One frame out, one frame in.
fn exchange_sync(
    stream: &mut interprocess::local_socket::Stream,
    req: &IpcRequest,
) -> std::io::Result<Vec<u8>> {
    let payload = serde_json::to_vec(req).map_err(std::io::Error::other)?;
    write_frame_sync(stream, &payload)?;
    read_frame_sync(stream)
}

/// True for a socket timeout's error on this platform.
fn timed_out(e: &std::io::Error) -> bool {
    matches!(
        e.kind(),
        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
    )
}

fn write_frame_sync(stream: &mut impl std::io::Write, payload: &[u8]) -> std::io::Result<()> {
    let len = u32::try_from(payload.len())
        .map_err(|_| std::io::Error::other("payload too large for IPC frame"))?;
    stream.write_all(&len.to_le_bytes())?;
    stream.write_all(payload)?;
    stream.flush()
}

fn read_frame_sync(stream: &mut impl std::io::Read) -> std::io::Result<Vec<u8>> {
    let mut len_buf = [0u8; FRAME_LEN];
    stream.read_exact(&mut len_buf)?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len > MAX_FRAME_LEN {
        return Err(std::io::Error::other(format!(
            "IPC frame too large: {len} bytes (max {MAX_FRAME_LEN})"
        )));
    }
    let mut payload = vec![0u8; len];
    stream.read_exact(&mut payload)?;
    Ok(payload)
}

/// What a second launch's ask to the running copy came to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RaiseOutcome {
    /// The running copy's window came forward; this launch is done.
    Raised,
    /// The running copy has no window and is shutting down gracefully: this launch takes over as
    /// the windowed instance once the lock is released.
    Takeover,
}

/// Ask the running instance to bring its window forward — the one request a second launch makes.
/// `Ok(RaiseOutcome::Takeover)` means the running copy has no window, was asked to shut down and
/// will release the lock for this launch to take over; `Err` is the complete one-line sentence the
/// launch prints.
///
/// `takeover` is the launching process's own window mode: a windowed launch may take over from a
/// windowless copy, while a headless one only ever asks for a raise. Only a takeover retries an
/// unreachable channel — an instance still booting has not bound it yet — within
/// [`ipc_bound_timeout`]; a plain raise makes one short attempt, since a launch must not wait on
/// an instance that is booting, wedged, shutting down or ignorant of the request.
pub fn raise_window(storage_root: &Path, takeover: bool) -> Result<RaiseOutcome, String> {
    /// Bound on the exchange once connected; it outlasts the instance's own wait for its interface.
    const ANSWER_SLACK: Duration = Duration::from_secs(2);

    let wait = channel_wait(takeover) + crate::window_requests::ANSWER_WAIT + ANSWER_SLACK;
    raise_window_within(storage_root, takeover, wait)
}

/// How long the launch retries an unreachable channel: a takeover waits for an instance still
/// binding its channel, while a plain raise tries once.
fn channel_wait(takeover: bool) -> Duration {
    if takeover {
        ipc_bound_timeout()
    } else {
        Duration::ZERO
    }
}

/// [`raise_window`] with the bound named, so a test need not sit out the real one.
fn raise_window_within(
    storage_root: &Path,
    takeover: bool,
    wait: Duration,
) -> Result<RaiseOutcome, String> {
    // On a thread of its own: a Windows pipe carries no I/O timeout, and a wedged instance must not
    // hang the launch.
    let (sent, answer) = std::sync::mpsc::channel();
    let root = storage_root.to_path_buf();
    let spawned = std::thread::Builder::new()
        .name("launch-raise".to_string())
        .spawn(move || {
            let _ = sent.send(ask_raise(&root, takeover));
        });
    if spawned.is_err() {
        return Err(raise_line(crate::window_requests::NO_ANSWER));
    }
    answer
        .recv_timeout(wait)
        .unwrap_or_else(|_| Err(raise_line(crate::window_requests::NO_ANSWER)))
}

/// The launch's one line for a window that did not come forward.
fn raise_line(reason: &str) -> String {
    format!("MahBot is already running, but its window could not be brought forward: {reason}.")
}

/// The launch's line for a running copy with no window. It still leaves through the refusal
/// channel (`not-raised:`, exit 1).
fn service_line() -> String {
    "MahBot is already running without a window.".to_string()
}

/// Why a running copy that is draining cannot raise its window: a takeover in progress says so.
fn shutting_down_reason() -> &'static str {
    if crate::shutdown::exit_trigger() == Some(crate::shutdown::TAKEOVER_TRIGGER) {
        crate::window_requests::RESTARTING
    } else {
        crate::window_requests::SHUTTING_DOWN
    }
}

fn ask_raise(storage_root: &Path, takeover: bool) -> Result<RaiseOutcome, String> {
    let deadline = std::time::Instant::now() + channel_wait(takeover);
    let mut attempt = 0usize;
    let mut stream = loop {
        match connect_sync(storage_root) {
            Ok(stream) => break stream,
            Err(_) if std::time::Instant::now() < deadline => {
                let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                std::thread::sleep(retry_backoff(attempt).min(remaining));
                attempt += 1;
            }
            Err(_) => return Err(raise_line(crate::window_requests::NO_ANSWER)),
        }
    };
    #[cfg(windows)]
    grant_foreground(&stream);
    let request = IpcRequest {
        store: RAISE_STORE.to_string(),
        sql: String::new(),
        params: Vec::new(),
        call: None,
        takeover,
        surface: None,
    };
    let Ok(payload) = exchange_sync(&mut stream, &request) else {
        return Err(raise_line(crate::window_requests::NO_ANSWER));
    };
    let Ok(response) = serde_json::from_slice::<QueryResponse>(&payload) else {
        return Err(raise_line(crate::window_requests::NO_ANSWER));
    };
    // The instance's answer is the whole sentence.
    match response.error {
        Some(sentence) => Err(sentence),
        None if response.takeover => Ok(RaiseOutcome::Takeover),
        None => Ok(RaiseOutcome::Raised),
    }
}

/// Hand the running instance the foreground right, and only it. Windows refuses a foreground change
/// from a process that does not already own the foreground; the connection's peer is the one that
/// may, and `ASFW_ANY` would grant every process on the machine.
#[cfg(windows)]
fn grant_foreground(stream: &interprocess::local_socket::Stream) {
    use interprocess::local_socket::traits::StreamCommon as _;
    use windows_sys::Win32::UI::WindowsAndMessaging::AllowSetForegroundWindow;

    // A peer pid that cannot be read costs only the grant; the raise's answer says whether it
    // happened.
    let Ok(creds) = stream.peer_creds() else {
        return;
    };
    let Some(pid) = creds.pid() else {
        return;
    };
    // SAFETY: no pointers; the call only grants the foreground right to that one process.
    let _ = unsafe { AllowSetForegroundWindow(pid) };
}

pub(crate) enum CallAttempt {
    /// The instance answered; see the reply.
    Answered(CallReply),
    /// The instance never took it on: nothing ran, and it may be served later. Carries a COMPLETE
    /// caller-facing reason, never re-wrapped.
    NotServed(String),
    /// No decodable answer, so whether the operation ran is unknown: the diagnostic stays neutral
    /// and it must never be sent again.
    Severed(anyhow::Error),
}

/// Classify one reply frame. A `CallReply` is the answer — except [`NotAccepted`], which means the
/// instance did not take it on, so it reads as "nothing ran, may be served later".
///
/// [`NotAccepted`]: CallOutcome::NotAccepted
fn classify_reply(payload: &[u8]) -> CallAttempt {
    if let Ok(reply) = serde_json::from_slice::<CallReply>(payload) {
        return match reply.outcome {
            CallOutcome::NotAccepted => CallAttempt::NotServed(reply.answer),
            _ => CallAttempt::Answered(reply),
        };
    }
    CallAttempt::Severed(anyhow::anyhow!(
        "the instance answered in a form this command cannot read"
    ))
}

/// Wording for an operation that could not be handed over, PRE-WRITE only: the location is held, so
/// a bare OS error would read as "no product". Once a frame is out the instance's answer passes
/// through.
fn call_not_served(socket: &Path, detail: &str) -> String {
    format!(
        "the running product's command-line channel at {} did not take the operation on: \
         {detail} — nothing ran, so it may be tried again once the instance is up",
        socket.display()
    )
}

/// One attempt's transport result, before a caller interprets its payload.
enum Exchange {
    /// A reply frame was read.
    Reply(Vec<u8>),
    /// The request was never handed over: nothing ran, safe to retry.
    NotServed(String),
    /// The request went out, but no readable answer came back.
    Severed(anyhow::Error),
}

/// Connect, write one frame, then read the answer with NO timeout. The write is the point of no
/// return — an incomplete frame is never executed — so a connect, serialization or write failure is
/// `NotServed` and may be retried, while a sent frame never is.
async fn exchange(storage_root: &Path, request: &IpcRequest) -> Exchange {
    let socket = socket_path(storage_root);
    let name = match socket.as_path().to_fs_name::<GenericFilePath>() {
        Ok(name) => name,
        Err(e) => return Exchange::NotServed(call_not_served(&socket, &e.to_string())),
    };
    let mut stream = match LocalSocketStream::connect(name).await {
        Ok(stream) => stream,
        Err(e) => return Exchange::NotServed(call_not_served(&socket, &e.to_string())),
    };
    let payload = match serde_json::to_vec(request) {
        Ok(payload) => payload,
        Err(e) => return Exchange::NotServed(call_not_served(&socket, &e.to_string())),
    };
    if let Err(e) = write_frame(&mut stream, &payload).await {
        return Exchange::NotServed(call_not_served(&socket, &e.to_string()));
    }
    match read_frame(&mut stream).await {
        Ok(payload) => Exchange::Reply(payload),
        Err(e) => Exchange::Severed(
            anyhow::Error::new(e).context("the answer could not be read off the exchange"),
        ),
    }
}

/// Retry `attempt` while `retryable` says nothing ran (or the product said so), over
/// [`ipc_bound_timeout`]; a settled attempt is returned as it is.
async fn retry_with_wait<T>(
    mut attempt: impl AsyncFnMut() -> T,
    retryable: impl Fn(&T) -> bool,
) -> T {
    let deadline = std::time::Instant::now() + ipc_bound_timeout();
    let mut count = 0usize;
    loop {
        let outcome = attempt().await;
        if !retryable(&outcome) || std::time::Instant::now() >= deadline {
            return outcome;
        }
        tokio::time::sleep(retry_backoff(count)).await;
        count += 1;
    }
}

/// One attempt: connect, write the frame, then read the answer with NO timeout.
async fn ipc_call_once(storage_root: &Path, call: &CallRequest) -> CallAttempt {
    let request = IpcRequest {
        store: String::new(),
        // Never reached on the operation shape.
        sql: String::new(),
        params: Vec::new(),
        call: Some(call.clone()),
        takeover: false,
        surface: None,
    };
    match exchange(storage_root, &request).await {
        Exchange::Reply(payload) => classify_reply(&payload),
        Exchange::NotServed(reason) => CallAttempt::NotServed(reason),
        Exchange::Severed(error) => CallAttempt::Severed(error),
    }
}

/// Client: run one operation against the instance at `storage_root`. Retries ONLY while the
/// operation is known not to have run: a connect or frame-write failure, and a reply whose outcome
/// is [`NotAccepted`]. The window is [`ipc_bound_timeout()`] with [`retry_backoff`]; expiry yields
/// [`NotServed`](CallAttempt::NotServed), always a COMPLETE caller-facing sentence, while
/// [`Unavailable`](CallOutcome::Unavailable) comes back AT ONCE as
/// [`Answered`](CallAttempt::Answered). A sent frame is NEVER written again: the answer is read
/// with NO timeout, and a broken or undecodable reply is [`Severed`](CallAttempt::Severed).
/// Deliberately not via [`ipc_query_with_wait`], whose read budget an operation must not inherit.
/// [`NotAccepted`]: CallOutcome::NotAccepted
pub(crate) async fn ipc_call_with_wait(storage_root: &Path, call: &CallRequest) -> CallAttempt {
    retry_with_wait(
        || ipc_call_once(storage_root, call),
        |attempt| matches!(attempt, CallAttempt::NotServed(_)),
    )
    .await
}

/// One attempt at a surface request: connect, write the frame, read the answer with no timeout.
async fn ipc_surface_once(
    storage_root: &Path,
    request: &crate::surface::SurfaceRequest,
) -> SurfaceAttempt {
    let request = IpcRequest {
        store: String::new(),
        sql: String::new(),
        params: Vec::new(),
        call: None,
        surface: Some(request.clone()),
        takeover: false,
    };
    match exchange(storage_root, &request).await {
        Exchange::Reply(payload) => match serde_json::from_slice::<SurfaceReply>(&payload) {
            Ok(reply) => SurfaceAttempt::Answered(reply),
            Err(e) => SurfaceAttempt::Severed(
                anyhow::Error::new(e).context("the surface answer could not be read"),
            ),
        },
        Exchange::NotServed(reason) => SurfaceAttempt::NotServed(reason),
        Exchange::Severed(error) => SurfaceAttempt::Severed(error),
    }
}

/// Client: run one surface request against the instance at `storage_root`. Retries only a
/// never-delivered attempt or a reply that says nothing ran (`retry`), over
/// [`ipc_bound_timeout()`]; a sent frame is never written again unless the product said it did not
/// take it on.
pub(crate) async fn ipc_surface_with_wait(
    storage_root: &Path,
    request: &crate::surface::SurfaceRequest,
) -> SurfaceAttempt {
    retry_with_wait(
        || ipc_surface_once(storage_root, request),
        |attempt| match attempt {
            SurfaceAttempt::Answered(reply) => reply.retry,
            SurfaceAttempt::NotServed(_) => true,
            SurfaceAttempt::Severed(_) => false,
        },
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `WireValue` round-trips through `from_turso`/`to_turso`, and a REAL NaN must come back
    /// as `NaN` (serde_json emits `null`).
    #[test]
    fn wire_value_round_trips() {
        use crate::db::Value;
        for (value, wire) in [
            (Value::Integer(42), WireValue::Integer(42)),
            (Value::Real(1.5), WireValue::Real(1.5)),
            (
                Value::Text("hi".to_string()),
                WireValue::Text("hi".to_string()),
            ),
            (Value::Null, WireValue::Null),
        ] {
            assert_eq!(WireValue::from_turso(&value), wire, "from_turso");
            assert_eq!(wire.to_turso(), value, "to_turso");
        }
        let blob = vec![0x00u8, 0xDE, 0xAD];
        let wire = WireValue::from_turso(&Value::Blob(blob.clone()));
        assert_eq!(wire.to_turso(), Value::Blob(blob));
        assert_eq!(wire.format(), "00dead");
        assert_eq!(WireValue::Null.format(), "");

        // A non-finite REAL goes out as `null`.
        let payload = serde_json::to_vec(&WireValue::Real(f64::NAN)).unwrap();
        match serde_json::from_slice::<WireValue>(&payload).unwrap() {
            WireValue::Real(f) => {
                assert!(f.is_nan(), "non-finite REAL must round-trip as NaN");
            }
            other => panic!("expected Real, got {other:?}"),
        }
    }

    /// End-to-end: the listener serves a read-only query over the local socket.
    #[tokio::test]
    async fn ipc_query_serves_readonly_queries_end_to_end() {
        let (store, dir) = crate::open_test_store!(crate::logs::LogStore, "log");
        // The instance's own connection, outside the listener task.
        let instance_conn = store.conn.clone();
        let store_arc = std::sync::Arc::new(store);
        store_arc
            .conn
            .execute_batch(
                "INSERT INTO logs (timestamp, level, target, message) \
                 VALUES ('2026-01-01T00:00:00Z', 'INFO', 'test', 'hello');",
            )
            .await
            .unwrap();

        let root = dir.path().to_path_buf();
        let listener_root = root.clone();
        let listener = tokio::spawn(async move {
            crate::db::ipc::run_ipc_listener(&listener_root, store_arc).await;
        });

        let req = IpcRequest {
            store: "logs".to_string(),
            sql: "SELECT COUNT(*) FROM logs".to_string(),
            params: Vec::new(),
            call: None,
            takeover: false,
            surface: None,
        };
        let budget = crate::db::read_limit::Budget::start();
        let read = crate::db::read_limit::Read::over_channel("logs", &budget);
        let resp = crate::db::ipc::ipc_query_with_wait(&root, &req, read)
            .await
            .expect("IPC query must reach the listener");
        assert!(resp.error.is_none(), "no error expected: {:?}", resp.error);
        assert_eq!(resp.columns, vec!["COUNT(*)"]);
        assert_eq!(resp.rows, vec![vec![WireValue::Integer(1)]]);
        assert!(!resp.truncated);

        // Engine write enforcement: query_only=ON rejects a write.
        let write_req = IpcRequest {
            store: "logs".to_string(),
            sql: "CREATE TABLE nope (id INTEGER)".to_string(),
            params: Vec::new(),
            call: None,
            takeover: false,
            surface: None,
        };
        let write_resp = crate::db::ipc::ipc_query_with_wait(&root, &write_req, read)
            .await
            .expect("IPC write attempt must reach the listener");
        assert!(
            write_resp.error.is_some(),
            "a write statement must be rejected by query_only=ON"
        );

        // The forms a reader refuses are refused here too, where the writing connection serves the
        // query; the CLI never lets one out, so this probe speaks the protocol.
        let checkpoint_req = IpcRequest {
            store: "logs".to_string(),
            sql: "PRAGMA wal_checkpoint(TRUNCATE)".to_string(),
            params: Vec::new(),
            call: None,
            takeover: false,
            surface: None,
        };
        let checkpoint_resp = crate::db::ipc::ipc_query_with_wait(&root, &checkpoint_req, read)
            .await
            .expect("IPC checkpoint attempt must reach the listener");
        assert!(
            checkpoint_resp
                .error
                .as_deref()
                .is_some_and(|e| e.contains("refused on a read-only connection")),
            "the compaction must be refused on the writing-connection path too: {:?}",
            checkpoint_resp.error
        );

        // The pragma is set and reset around each query, so the instance's own writes are never
        // left disabled.
        let instance_write = instance_conn
            .execute_batch(
                "INSERT INTO logs (timestamp, level, target, message) \
                 VALUES ('2026-01-01T00:00:01Z', 'INFO', 'test', 'after the read-only query');",
            )
            .await;
        assert!(
            instance_write.is_ok(),
            "the read-only query must leave the connection able to write: {instance_write:?}"
        );

        listener.abort();
        let _ = listener.await;
    }

    /// A hand-rolled listener for the client tests: it accepts EVERY connection, reads one request
    /// frame, then answers with `answer` after its delay — or never. Streams are held and
    /// connections counted, so a test can prove a taken request was not resent. It binds before
    /// returning, so a one-attempt client finds it on both platforms.
    fn test_listener(
        root: &Path,
        answer: Option<(Duration, QueryResponse)>,
    ) -> (
        std::thread::JoinHandle<()>,
        std::sync::mpsc::Sender<()>,
        std::sync::Arc<std::sync::atomic::AtomicUsize>,
    ) {
        use interprocess::local_socket::traits::Listener as _;

        let socket = socket_path(root);
        let accepted = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let accepted_in_server = accepted.clone();
        let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
        let (bound_tx, bound_rx) = std::sync::mpsc::channel::<()>();
        let server = std::thread::spawn(move || {
            let name = socket
                .as_path()
                .to_fs_name::<GenericFilePath>()
                .expect("socket name");
            let mut opts = ListenerOptions::new();
            opts = opts.name(name).try_overwrite(true);
            let listener = opts.create_sync().expect("bind the client-test listener");
            // Nonblocking accept, so EVERY connection is counted and the loop still sees the stop
            // signal; the accepted streams stay blocking.
            listener
                .set_nonblocking(interprocess::local_socket::ListenerNonblockingMode::Accept)
                .expect("nonblocking accept");
            let _ = bound_tx.send(());
            let mut held = Vec::new();
            loop {
                match listener.accept() {
                    Ok(mut stream) => {
                        accepted_in_server.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        let _ = read_frame_sync(&mut stream);
                        if let Some((after, response)) = &answer {
                            std::thread::sleep(*after);
                            let body = serde_json::to_vec(response).expect("serialize the answer");
                            let _ = write_frame_sync(&mut stream, &body);
                        }
                        held.push(stream);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        if stop_rx.recv_timeout(Duration::from_millis(10)).is_ok() {
                            break;
                        }
                    }
                    Err(e) => panic!("accept failed: {e}"),
                }
            }
        });
        bound_rx.recv().expect("the listener thread must bind");
        (server, stop_tx, accepted)
    }

    /// A spent budget is reported, never raced against: at zero the client must fail before opening
    /// an exchange, since a zero wait can still let a fast answer through. The limit is held for
    /// this thread alone ([`crate::db::read_limit::HeldLimit`]).
    #[tokio::test]
    async fn a_spent_budget_never_reaches_the_instance() {
        let _held = crate::db::read_limit::HeldLimit::ms(0);
        let dir = tempfile::TempDir::new().expect("temp dir for the socket");
        let (server, stop, accepted) = test_listener(dir.path(), None);

        let budget = crate::db::read_limit::Budget::start();
        let read = crate::db::read_limit::Read::over_channel("logs", &budget);
        let req = IpcRequest {
            store: "logs".to_string(),
            sql: "SELECT COUNT(*) FROM logs".to_string(),
            params: Vec::new(),
            call: None,
            takeover: false,
            surface: None,
        };
        let err = crate::db::ipc::ipc_query_with_wait(dir.path(), &req, read)
            .await
            .expect_err("a spent budget must fail the read");
        let text = err.to_string();
        assert!(
            text.contains("'logs'"),
            "the failure names the target: {text}"
        );
        assert!(
            text.contains("0s read limit"),
            "the failure names the limit: {text}"
        );

        let _ = stop.send(());
        server.join().expect("the listener thread must end");
        assert_eq!(
            accepted.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "a spent budget must not send the query at all"
        );
    }

    /// A query the instance TOOK but never answered fails with the read limit's wording, never as
    /// an unreachable channel, and is never resent. The quarter second it runs under is held for
    /// this thread alone ([`crate::db::read_limit::HeldLimit`]).
    #[tokio::test]
    async fn a_query_a_silent_instance_took_fails_with_the_read_limit_and_is_not_resent() {
        let _held = crate::db::read_limit::HeldLimit::ms(crate::db::read_limit::TEST_LIMIT_MS);
        let dir = tempfile::TempDir::new().expect("temp dir for the socket");
        let (server, stop, accepted) = test_listener(dir.path(), None);

        let budget = crate::db::read_limit::Budget::start();
        let read = crate::db::read_limit::Read::over_channel("logs", &budget);
        let req = IpcRequest {
            store: "logs".to_string(),
            sql: "SELECT COUNT(*) FROM logs".to_string(),
            params: Vec::new(),
            call: None,
            takeover: false,
            surface: None,
        };
        let err = crate::db::ipc::ipc_query_with_wait(dir.path(), &req, read)
            .await
            .expect_err("a query the instance took but never answered must fail");
        let text = err.to_string();
        assert!(
            text.contains("logs"),
            "the failure names the target: {text}"
        );
        assert!(
            text.contains("read limit"),
            "the failure names the limit: {text}"
        );
        assert!(
            text.contains(crate::db::read_limit::ENV),
            "the failure names the knob: {text}"
        );
        assert!(
            !text.contains("could not be reached"),
            "a taken query must not be reported as an unreachable channel: {text}"
        );

        let _ = stop.send(());
        server.join().expect("the silent listener thread must end");
        assert_eq!(
            accepted.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "a query the instance took must never be sent again"
        );
    }

    /// End-to-end: the same listener serves the OPERATION shape, and the tool named is one no
    /// family fronts — which proves the frame is not served as a diagnostic query.
    #[tokio::test]
    async fn ipc_call_serves_an_operation_frame_end_to_end() {
        // This bare listener declares itself ready (the signal `bootstrap_mahbot` sends).
        crate::cli::mark_ready();
        let (store, dir) = crate::open_test_store!(crate::logs::LogStore, "log");
        let root = dir.path().to_path_buf();
        let listener_root = root.clone();
        let listener = tokio::spawn(async move {
            crate::db::ipc::run_ipc_listener(&listener_root, std::sync::Arc::new(store)).await;
        });

        let call = CallRequest {
            tool: "no_such_tool".to_string(),
            args: serde_json::json!({}),
            output_dir: None,
        };
        match crate::db::ipc::ipc_call_with_wait(&root, &call).await {
            CallAttempt::Answered(reply) => {
                assert_eq!(
                    reply.outcome,
                    CallOutcome::Unavailable,
                    "answer: {}",
                    reply.answer
                );
                assert!(
                    reply.answer.contains("no_such_tool"),
                    "the refusal must name the tool: {}",
                    reply.answer
                );
                assert!(
                    reply.answer.contains("nothing ran"),
                    "the refusal must say nothing ran: {}",
                    reply.answer
                );
            }
            _ => panic!("the operation frame must be served as an operation"),
        }

        listener.abort();
        let _ = listener.await;
    }

    /// Spawn a listener with no window layer installed (a windowless instance) and wait until its
    /// channel answers — the one probe both platforms share.
    async fn windowless_listener() -> (tempfile::TempDir, tokio::task::JoinHandle<()>) {
        let (store, dir) = crate::open_test_store!(crate::logs::LogStore, "log");
        let root = dir.path().to_path_buf();
        let listener_root = root.clone();
        let listener = tokio::spawn(async move {
            crate::db::ipc::run_ipc_listener(&listener_root, std::sync::Arc::new(store)).await;
        });
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while connect_sync(&root).is_err() {
            assert!(
                std::time::Instant::now() < deadline,
                "the test listener never bound its socket"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        (dir, listener)
    }

    /// A launch that finds a windowless instance is told exactly that — not that it is a service.
    /// A headless launch only asks for a raise, so the instance stays up. `drain`: no drain under
    /// way. `window_requests`: no test installed the window layer.
    #[serial_test::serial(drain, window_requests)]
    // The launch's own blocking client, on its own thread.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_launch_that_finds_a_windowless_instance_is_told_there_is_no_window() {
        let (dir, listener) = windowless_listener().await;
        let root = dir.path();

        let sentence = raise_window_within(root, false, Duration::from_secs(5))
            .expect_err("a windowless instance has no window to raise");
        assert!(
            sentence.contains("without a window") && !sentence.contains("as a service"),
            "the launch is told what it found: {sentence}"
        );
        assert!(
            !crate::shutdown::is_draining(),
            "a raise alone must not shut the running instance down"
        );

        listener.abort();
        let _ = listener.await;
    }

    /// A windowed launch asks a windowless instance to shut down gracefully and takes over; a
    /// second launch during that drain is told it is restarting into a windowed instance.
    #[serial_test::serial(drain, window_requests)]
    // The launch's own blocking client, on its own thread.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_windowed_launch_takes_over_a_windowless_instance() {
        let _drain = crate::util::test::DrainGuard::clear_on_drop();
        let (dir, listener) = windowless_listener().await;
        let root = dir.path();

        assert_eq!(
            raise_window_within(root, true, Duration::from_secs(5)),
            Ok(RaiseOutcome::Takeover),
            "a windowed launch takes over from a windowless instance"
        );
        assert!(crate::shutdown::is_draining(), "the old instance drains");
        assert_eq!(
            crate::shutdown::exit_trigger(),
            Some(crate::shutdown::TAKEOVER_TRIGGER)
        );

        let mut stream = connect_sync(root).expect("the listener is still reachable");
        let request = IpcRequest {
            store: RAISE_STORE.to_string(),
            sql: String::new(),
            params: Vec::new(),
            call: None,
            takeover: true,
            surface: None,
        };
        let payload = exchange_sync(&mut stream, &request).expect("the listener must answer");
        let response: QueryResponse = serde_json::from_slice(&payload).expect("a query answer");
        let sentence = response
            .error
            .expect("a draining instance takes no second takeover");
        assert!(
            sentence.contains("shutting down to restart into a windowed instance"),
            "the second launch is told what is happening: {sentence}"
        );

        listener.abort();
        let _ = listener.await;
    }
}
