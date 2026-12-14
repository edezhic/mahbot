//! The server process: where its pieces live, how it is started, probed, adopted, stopped and kept
//! from piling up on disk.
//!
//! One server per bot, always. A process that outlived the daemon is found through its record file,
//! and the record's process start identity proves it is the one this product started: a pid alone
//! is reused across a reboot. A port proves even less, so it is only taken from a proven record,
//! and a fresh one is chosen right before each spawn. A process that proves itself and answers is
//! adopted; one that proves itself and does not answer is stopped; one that cannot be proven is
//! left alone and its record dropped. A second poller on the same token splits the bot's updates —
//! the failure this module exists to prevent.

use std::path::PathBuf;
use std::time::Duration;

use serde::{Deserialize, Serialize};

const READY_TIMEOUT: Duration = Duration::from_secs(30);

const STOP_GRACE: Duration = Duration::from_secs(10);

/// The cheapest possible health request: a connection and one HTTP line with a short bound. A path
/// outside `/bot…` never creates a bot client, so probing costs the platform nothing and cannot log
/// the bot in anywhere.
const PROBE_TIMEOUT: Duration = Duration::from_secs(3);

/// Bounded here rather than at the server's 2 GB default.
const LOG_MAX_BYTES: u64 = 64 * 1024 * 1024;

/// Swept by age so they cannot grow without bound; a day is far longer than any ingest takes.
const STATE_FILE_RETENTION: Duration = Duration::from_hours(24);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct Instance {
    pub(super) pid: u32,
    pub(super) port: u16,
    #[serde(default)]
    pub(super) version: Option<String>,
    #[serde(default)]
    pub(super) credentials: String,
    #[serde(default)]
    pub(super) start: u64,
}

struct Owned {
    child: tokio::process::Child,
    pid: u32,
}

static OWNED: std::sync::OnceLock<tokio::sync::Mutex<Option<Owned>>> = std::sync::OnceLock::new();

fn owned() -> &'static tokio::sync::Mutex<Option<Owned>> {
    OWNED.get_or_init(|| tokio::sync::Mutex::new(None))
}

static ENSURE: std::sync::OnceLock<tokio::sync::Mutex<()>> = std::sync::OnceLock::new();

fn ensure_lock() -> &'static tokio::sync::Mutex<()> {
    ENSURE.get_or_init(|| tokio::sync::Mutex::new(()))
}

pub(super) fn root() -> Option<PathBuf> {
    Some(
        crate::config::default_config_dir()
            .ok()?
            .join("telegram-bot-api"),
    )
}

/// TDLib's own state, kept stable across binary updates so the bot's session survives one.
pub(super) fn state_dir() -> Option<PathBuf> {
    Some(root()?.join("state"))
}

/// Where the server keeps downloaded payloads (`--files-dir`), one directory per bot token.
fn files_dir() -> Option<PathBuf> {
    Some(root()?.join("files"))
}

const FILES_DIR_ENV: &str = "MAHBOT_TGAPI_FILES_DIR";

/// The only place a local hand-over may come from, so a malformed answer can neither copy nor
/// delete anything that is not the server's.
pub(super) fn download_root() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os(FILES_DIR_ENV) {
        return Some(PathBuf::from(dir));
    }
    files_dir()
}

/// Downloads land under `--files-dir`, uploads in `--temp-dir`; the TDLib database beside them is
/// never walked.
fn payload_dirs() -> Vec<PathBuf> {
    [files_dir(), temp_dir()].into_iter().flatten().collect()
}

fn temp_dir() -> Option<PathBuf> {
    Some(root()?.join("tmp"))
}

fn log_path() -> Option<PathBuf> {
    Some(root()?.join("server.log"))
}

/// The child's own stderr before `--log` is opened: truncated at every start, so it holds the last
/// launch.
fn stderr_path() -> Option<PathBuf> {
    Some(root()?.join("server.stderr.log"))
}

fn record_path() -> Option<PathBuf> {
    Some(root()?.join("server.json"))
}

pub(super) fn read_record() -> Option<Instance> {
    let body = std::fs::read_to_string(record_path()?).ok()?;
    serde_json::from_str(&body).ok()
}

/// A torn record is one no later start can read, which lets a second poller start beside a live
/// one.
fn write_record(instance: &Instance) -> Result<(), String> {
    let Some(path) = record_path() else {
        return Err("the server's record path is unavailable".to_string());
    };
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("the server's directory could not be created ({})", e.kind()))?;
    }
    let body = serde_json::to_vec(instance)
        .map_err(|_| "the server's record could not be encoded".to_string())?;
    let tmp = path.with_extension("json.new");
    std::fs::write(&tmp, body)
        .map_err(|e| format!("the server's record could not be written ({})", e.kind()))?;
    std::fs::rename(&tmp, &path)
        .map_err(|e| format!("the server's record could not be placed ({})", e.kind()))
}

fn clear_record() {
    if let Some(path) = record_path() {
        let _ = std::fs::remove_file(path);
    }
}

pub(super) fn credentials_fingerprint(api_id: &str, api_hash: &str) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(api_id.as_bytes());
    hasher.update(b":");
    hasher.update(api_hash.as_bytes());
    crate::util::hex_string(&hasher.finalize())
}

/// All a liveness check needs is "something speaking HTTP is listening".
pub(super) async fn probe(port: u16) -> bool {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let Ok(Ok(mut stream)) = tokio::time::timeout(
        PROBE_TIMEOUT,
        tokio::net::TcpStream::connect(("127.0.0.1", port)),
    )
    .await
    else {
        return false;
    };
    let request = b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    if tokio::time::timeout(PROBE_TIMEOUT, stream.write_all(request))
        .await
        .is_err()
    {
        return false;
    }
    let mut head = [0u8; 5];
    matches!(
        tokio::time::timeout(PROBE_TIMEOUT, stream.read_exact(&mut head)).await,
        Ok(Ok(_))
    ) && &head == b"HTTP/"
}

/// The listener reserves the number and is dropped before the server binds it, so this proves only
/// that the port was free at that moment. The server fails to start rather than serving elsewhere;
/// the record's process identity is what the rest of the module trusts.
fn pick_port() -> Result<u16, String> {
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0))
        .map_err(|e| format!("no loopback port could be reserved ({})", e.kind()))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("the reserved port could not be read ({})", e.kind()))?
        .port();
    drop(listener);
    Ok(port)
}

/// The Bot API version it implements, so a mismatch with what the product expects is diagnosable.
pub(super) async fn reported_version() -> Option<String> {
    reported_version_at(&super::install::binary_path()?).await
}

/// `None` when the binary cannot run there. Also the only proof that a copied file is a usable
/// executable: a checksum-valid artifact can still fail on a missing library, and this tells the
/// two apart before it replaces a working copy.
pub(super) async fn reported_version_at(path: &std::path::Path) -> Option<String> {
    let mut command = tokio::process::Command::new(path);
    #[cfg(target_os = "windows")]
    command.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
    command
        .arg("--version")
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    let output = tokio::time::timeout(Duration::from_secs(10), command.output())
        .await
        .ok()?
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let mut text = String::from_utf8_lossy_owned(output.stderr);
    text.push_str(&String::from_utf8_lossy(&output.stdout));
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    lines
        .iter()
        .find(|line| line.starts_with("Bot API "))
        .or(lines.first())
        .map(|line| (*line).to_string())
}

/// An absent binary is fetched, an orphan adopted, and only then a new process started.
pub(super) async fn ensure(credentials: &str) -> Result<Instance, String> {
    // Serialized: the boot path and the supervisor ask at once, and two answers to "is it running"
    // start a second process.
    let _guard = ensure_lock().lock().await;
    if let Some(instance) = read_record()
        && instance.credentials == credentials
        && verify(&instance)
        && probe(instance.port).await
    {
        tracing::info!(
            port = instance.port,
            "telegram-bot-api: adopting the running server"
        );
        return Ok(instance);
    }

    // Ours but not answering, or started with previous credentials: gone before a second exists.
    stop().await;
    if let Some(left) = read_record() {
        // Two pollers on the token split the updates, so the start waits instead.
        return Err(format!(
            "the previous server process (pid {}) is still running, so a second one was not started",
            left.pid
        ));
    }

    if !super::install::present() {
        super::install::install(super::install::latest().await?).await?;
    }
    let version = if let Some(version) = reported_version().await {
        version
    } else {
        // A copy that checksums right but cannot run is not installed: reinstalling is the only
        // repair, since the update check has no version to compare.
        tracing::warn!("telegram-bot-api: the installed server cannot run; reinstalling");
        super::install::install(super::install::latest().await?).await?;
        reported_version()
            .await
            .ok_or_else(|| "the server binary could not be started".to_string())?
    };

    let port = pick_port()?;
    let (pid, start) = spawn(port).await?;
    // Recorded before it is ready: an exit skipping destructors would leave a process no later
    // start could find, and the next one would add a second poller.
    if let Err(reason) = write_record(&Instance {
        pid,
        port,
        version: Some(version.clone()),
        credentials: credentials.to_string(),
        start,
    }) {
        stop().await;
        return Err(reason);
    }

    let deadline = tokio::time::Instant::now() + READY_TIMEOUT;
    loop {
        // Both facts, in this order: the process must still be ours when its port answers, else
        // something took the port.
        if probe(port).await && exit_status().await.is_none() {
            break;
        }
        if let Some(status) = exit_status().await {
            let reason = startup_failure(&format!("it exited with {status}"));
            stop().await;
            return Err(reason);
        }
        if tokio::time::Instant::now() >= deadline {
            let reason = startup_failure("no answer on its port");
            stop().await;
            return Err(reason);
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }

    Ok(Instance {
        pid,
        port,
        version: Some(version),
        credentials: credentials.to_string(),
        start,
    })
}

/// Credentials come from the environment, so `api_hash` never reaches the process list.
async fn spawn(port: u16) -> Result<(u32, u64), String> {
    let Some(state) = state_dir() else {
        return Err("the server's working directory is unavailable".to_string());
    };
    let Some(files) = files_dir() else {
        return Err("the server's files directory is unavailable".to_string());
    };
    let Some(log) = log_path() else {
        return Err("the server's log path is unavailable".to_string());
    };
    for dir in [Some(state.clone()), Some(files.clone()), temp_dir()]
        .into_iter()
        .flatten()
    {
        tokio::fs::create_dir_all(&dir).await.map_err(|e| {
            format!(
                "the server's working directory could not be created ({})",
                e.kind()
            )
        })?;
    }
    if let Some(dir) = log.parent() {
        let _ = tokio::fs::create_dir_all(dir).await;
    }
    let stderr = match stderr_path().and_then(|path| {
        std::fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(path)
            .ok()
    }) {
        Some(file) => std::process::Stdio::from(file),
        None => std::process::Stdio::null(),
    };

    let Some(root) = root() else {
        return Err("the install directory is unavailable".to_string());
    };
    let Some(binary) = super::install::binary_path() else {
        return Err("the install directory is unavailable".to_string());
    };
    let (api_id, api_hash) = super::credentials();
    let mut command = tokio::process::Command::new(binary);
    #[cfg(target_os = "windows")]
    command.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
    // A session of its own on unix, so a hangup aimed at the service's session cannot reach the
    // helper.
    // SAFETY: `setsid` is async-signal-safe and is the only thing run between fork and
    // exec; the child is freshly forked, so it is not a group leader.
    #[cfg(unix)]
    unsafe {
        command.pre_exec(|| {
            if libc::setsid() == -1 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    command
        .current_dir(&root)
        .arg("--local")
        .arg("--http-ip-address")
        .arg("127.0.0.1")
        .arg("--http-port")
        .arg(port.to_string())
        .arg("--dir")
        .arg(&state)
        .arg("--files-dir")
        .arg(&files)
        .arg("--temp-dir")
        .arg(temp_dir().unwrap_or_else(|| state.clone()))
        .arg("--log")
        .arg(&log)
        .arg("--log-max-file-size")
        .arg(LOG_MAX_BYTES.to_string())
        .arg("--verbosity")
        .arg("1")
        // Read once at launch and cached for half an hour; the environment keeps them out of `ps`
        // (a same-user process can still read `/proc/<pid>/environ`).
        .env("TELEGRAM_API_ID", &api_id)
        .env("TELEGRAM_API_HASH", &api_hash)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(stderr)
        .kill_on_drop(false);
    let child = command
        .spawn()
        .map_err(|e| format!("the server binary could not be started ({})", e.kind()))?;
    let pid = child
        .id()
        .ok_or_else(|| "the server reported no process id".to_string())?;
    *owned().lock().await = Some(Owned { child, pid });
    // It is stopped while it is still ours to stop: unidentified, it could never be proven ours
    // again.
    let Some(start) = crate::util::process_identity(pid) else {
        let child = owned().lock().await.take();
        if let Some(Owned { mut child, .. }) = child {
            let _ = child.start_kill();
            let _ = child.wait().await;
        }
        return Err("the server process could not be identified, so it was stopped".to_string());
    };
    Ok((pid, start))
}

/// The last lines the process wrote when it died on its own — the only record of the real reason.
fn startup_failure(reason: &str) -> String {
    let tail = [stderr_path(), log_path()]
        .into_iter()
        .flatten()
        .find_map(|path| {
            let bytes = std::fs::read(path).ok()?;
            let start = bytes.len().saturating_sub(2048);
            let text = String::from_utf8_lossy(&bytes[start..]).trim().to_string();
            let line = text.lines().next_back()?.trim().to_string();
            (!line.is_empty()).then_some(line)
        })
        .unwrap_or_default();
    if tail.is_empty() {
        format!("the server did not become ready ({reason})")
    } else {
        format!("the server did not become ready ({reason}): {tail}")
    }
}

async fn exit_status() -> Option<std::process::ExitStatus> {
    let mut guard = owned().lock().await;
    let owned = guard.as_mut()?;
    owned.child.try_wait().unwrap_or_default()
}

/// Only the start time says "this is still the process we started".
fn verify(instance: &Instance) -> bool {
    instance.start != 0 && crate::util::process_identity(instance.pid) == Some(instance.start)
}

pub(super) async fn alive(instance: &Instance) -> bool {
    verify(instance) && probe(instance.port).await
}

/// Adopt one that proves itself and answers, stop one that does not, and leave no record pointing
/// at either.
pub(super) async fn adopt_or_reap() {
    let Some(instance) = read_record() else {
        return;
    };
    if !verify(&instance) {
        // Whatever that pid names now, it is not this product's server: neither signalled nor
        // handed the token.
        tracing::debug!(
            pid = instance.pid,
            "telegram-bot-api: the record names no process this product started"
        );
        clear_record();
        return;
    }
    if probe(instance.port).await {
        tracing::info!(
            port = instance.port,
            "telegram-bot-api: adopting the running server"
        );
        return;
    }
    tracing::info!("telegram-bot-api: stopping a server left by a previous run");
    terminate_pid(instance.pid).await;
    clear_record();
}

pub(super) async fn stop() {
    stop_process().await;
    // The endpoint names a port nothing serves: a listener would get a base for an absent server.
    super::clear_endpoint();
}

/// The published endpoint is the caller's.
async fn stop_process() {
    if let Some(Owned { child, pid }) = owned().lock().await.take() {
        // Its pid cannot be reused until reaped, so this is the one path that may signal without
        // the record.
        stop_child(child, pid).await;
        clear_record();
        return;
    }
    let Some(instance) = read_record() else {
        return;
    };
    // Never signal a pid the record cannot prove: after a reboot it may name any process of this
    // user.
    if !verify(&instance) {
        tracing::debug!(
            pid = instance.pid,
            "telegram-bot-api: the record names no process this product started"
        );
        clear_record();
        return;
    }
    terminate_pid(instance.pid).await;
    if process_alive(instance.pid) {
        tracing::warn!(
            pid = instance.pid,
            "telegram-bot-api: the server outlived its stop"
        );
    } else {
        clear_record();
    }
}

/// Unix gets `SIGTERM`, which the server handles by closing its TDLib state; Windows has nothing
/// gentler than `TerminateProcess`. The timeout and unconditional kill are the fallback.
async fn stop_child(mut child: tokio::process::Child, pid: u32) {
    // Reading its status reaps it, and a reaped pid can belong to an unrelated process.
    if matches!(child.try_wait(), Ok(None)) {
        signal_terminate(pid);
    }
    if tokio::time::timeout(STOP_GRACE, child.wait())
        .await
        .is_err()
    {
        tracing::warn!("telegram-bot-api: the server did not stop in time");
        let _ = child.start_kill();
        let _ = child.wait().await;
    }
}

/// For a process this daemon did not start (adopted or orphaned).
async fn terminate_pid(pid: u32) {
    if !process_alive(pid) {
        return;
    }
    signal_terminate(pid);
    if wait_until_gone(pid, STOP_GRACE).await {
        return;
    }
    signal_kill(pid);
    // A following start must not put a second poller beside one still shutting down: the kill is
    // waited out.
    if !wait_until_gone(pid, STOP_GRACE).await {
        tracing::warn!(pid, "telegram-bot-api: the server survived its kill");
    }
}

async fn wait_until_gone(pid: u32, bound: Duration) -> bool {
    let deadline = tokio::time::Instant::now() + bound;
    loop {
        if !process_alive(pid) {
            return true;
        }
        if tokio::time::Instant::now() >= deadline {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// A pid is reused across a reboot, so an adopted child's identity is settled by
/// [`crate::util::process_identity`].
fn process_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    #[cfg(unix)]
    {
        // `kill(pid, 0)` asks whether the process exists without touching it; EPERM still means it
        // exists.
        let alive = unsafe { libc::kill(i32::try_from(pid).unwrap_or(i32::MAX), 0) } == 0;
        alive || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Threading::{
            OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
        };
        let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if handle.is_null() {
            return false;
        }
        unsafe { CloseHandle(handle) };
        true
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = pid;
        false
    }
}

fn signal_terminate(pid: u32) {
    #[cfg(unix)]
    if let Ok(pid) = i32::try_from(pid) {
        unsafe { libc::kill(pid, libc::SIGTERM) };
    }
    #[cfg(not(unix))]
    signal_kill(pid);
}

fn signal_kill(pid: u32) {
    #[cfg(unix)]
    if let Ok(pid) = i32::try_from(pid) {
        unsafe { libc::kill(pid, libc::SIGKILL) };
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Threading::{
            OpenProcess, PROCESS_TERMINATE, TerminateProcess,
        };
        let handle = unsafe { OpenProcess(PROCESS_TERMINATE, 0, pid) };
        if !handle.is_null() {
            unsafe {
                TerminateProcess(handle, 1);
                CloseHandle(handle);
            }
        }
    }
}

/// For when the owner goes back to the cloud, where none of it means anything; the owner is told
/// first.
pub(super) async fn remove_state() {
    stop().await;
    let Some(root) = root() else { return };
    match tokio::fs::remove_dir_all(&root).await {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => tracing::warn!(error = %e, "telegram-bot-api: could not remove its state"),
    }
}

/// Its log needs nothing here — `--log-max-file-size` is the server's own bound, and rewriting a
/// log a live process holds open would corrupt it. Only [`payload_dirs`] are walked.
pub(super) async fn sweep_state_files() {
    for dir in payload_dirs() {
        let mut pending = vec![dir];
        while let Some(dir) = pending.pop() {
            let Ok(mut entries) = tokio::fs::read_dir(&dir).await else {
                continue;
            };
            while let Ok(Some(entry)) = entries.next_entry().await {
                let Ok(kind) = entry.file_type().await else {
                    continue;
                };
                if kind.is_dir() {
                    pending.push(entry.path());
                    continue;
                }
                let old = entry
                    .metadata()
                    .await
                    .and_then(|meta| meta.modified())
                    .ok()
                    .and_then(|modified| modified.elapsed().ok())
                    .is_some_and(|age| age > STATE_FILE_RETENTION);
                if old {
                    let _ = tokio::fs::remove_file(entry.path()).await;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_record_proves_itself_only_with_the_start_time_of_its_process() {
        let pid = std::process::id();
        let start =
            crate::util::process_identity(pid).expect("the current process has a start time");
        let record = Instance {
            pid,
            port: 1,
            version: None,
            credentials: String::new(),
            start,
        };
        assert!(verify(&record));

        // A record without a start time proves nothing: matching pids say nothing.
        assert!(!verify(&Instance {
            start: 0,
            ..record.clone()
        }));
        assert!(!verify(&Instance {
            start: start + 1,
            ..record
        }));
    }
}
