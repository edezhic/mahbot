//! Accepted limits: junk an older build left in the machine-wide system temp directory is never
//! reclaimed (it belongs to every user), and a caller capped below the floor stays daily.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;

use crate::util::UnwrapPoison;
#[cfg(windows)]
use crate::util::token::{copy_sid, open_process_token, token_sid};
use anyhow::Result;
use chrono::{DateTime, Duration as ChronoDuration, Utc};

/// The pinned private temp root, set once by [`init_temp_root`].
static TEMP_ROOT: OnceLock<PathBuf> = OnceLock::new();

/// The pre-pin OS temp dir (the darwin user temp dir on macOS, the user's own temp directory on
/// Windows), captured before the env pin so the readonly guard and the cleaner keep it as a root of
/// their own: bare macOS `mktemp` ignores `TMPDIR` and lands there.
static LEGACY_TEMP_DIR: OnceLock<PathBuf> = OnceLock::new();

/// The temp variable names this platform uses, in precedence order; keyed on `windows` rather than
/// `unix` because the per-user-temp story is the Windows one, so any other target keeps the
/// historical `TMPDIR`.
#[cfg(windows)]
const TEMP_ENV_VARS: &[&str] = &["TMP", "TEMP"];
#[cfg(not(windows))]
const TEMP_ENV_VARS: &[&str] = &["TMPDIR"];

#[must_use]
fn temp_root() -> Option<&'static Path> {
    TEMP_ROOT.get().map(PathBuf::as_path)
}

/// The pre-pin OS temp dir on every platform, when captured.
#[must_use]
pub(crate) fn legacy_temp_dir() -> Option<&'static Path> {
    LEGACY_TEMP_DIR.get().map(PathBuf::as_path)
}

/// The owner's own per-user temp folder, resolved when asked — never the inherited `TMPDIR`. On
/// macOS the darwin user temp dir, keyed on the calling uid; `None` where the platform has no
/// separate per-user folder (on Windows `TMP`/`TEMP` are already the user's own).
#[must_use]
pub(crate) fn owner_user_temp_dir() -> Option<PathBuf> {
    #[cfg(test)]
    {
        if let Some(held) = OWNER_TEMP_DIR.with(|cell| cell.borrow().clone()) {
            return Some(held);
        }
    }
    #[cfg(target_os = "macos")]
    {
        darwin_user_temp_dir()
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

#[cfg(target_os = "macos")]
fn darwin_user_temp_dir() -> Option<PathBuf> {
    use std::os::unix::ffi::OsStringExt as _;

    // `confstr` answers the size it needs, NUL included, and truncates what does not fit; the size
    // one call learns can go stale, so a larger answer re-runs.
    let mut size = 0;
    loop {
        let mut buf = vec![0_u8; size];
        // SAFETY: `buf` is a live allocation of `buf.len()` bytes that `confstr` writes at most
        // that many of, NUL-terminating what it copies.
        let written = unsafe {
            libc::confstr(
                libc::_CS_DARWIN_USER_TEMP_DIR,
                buf.as_mut_ptr().cast(),
                buf.len(),
            )
        };
        if written == 0 {
            return None;
        }
        if written > size {
            size = written;
            continue;
        }
        if written <= 1 {
            // A lone NUL names no folder — and an empty root would match every path.
            return None;
        }
        buf.truncate(written);
        if buf.last() == Some(&0) {
            buf.pop();
        }
        return Some(PathBuf::from(std::ffi::OsString::from_vec(buf)));
    }
}

#[cfg(test)]
thread_local! {
    static OWNER_TEMP_DIR: std::cell::RefCell<Option<PathBuf>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(crate) struct OwnerTempDirGuard {
    previous: Option<PathBuf>,
}

#[cfg(test)]
impl Drop for OwnerTempDirGuard {
    fn drop(&mut self) {
        let previous = self.previous.take();
        OWNER_TEMP_DIR.with(|cell| *cell.borrow_mut() = previous);
    }
}

/// Holds `dir` as [`owner_user_temp_dir`]'s answer on the thread that takes this guard; the value
/// held before is restored on drop, so nested guards nest.
#[cfg(test)]
pub(crate) fn hold_owner_temp_dir_for_test(dir: &Path) -> OwnerTempDirGuard {
    let previous = OWNER_TEMP_DIR.with(|cell| cell.replace(Some(dir.to_path_buf())));
    OwnerTempDirGuard { previous }
}

/// The temp value handed to shell children and the read-only guard: the pinned root, else the
/// platform's own temp location.
#[must_use]
pub(crate) fn shell_tmpdir() -> String {
    temp_root().map_or_else(temp_baseline, |p| p.to_string_lossy().into_owned())
}

/// [`shell_tmpdir`]'s fallback when no private root is pinned: the historical `"/tmp"` baseline,
/// which is where a unix consumer that ignores `TMPDIR` lands anyway.
#[cfg(unix)]
fn temp_baseline() -> String {
    "/tmp".to_string()
}

#[cfg(not(unix))]
fn temp_baseline() -> String {
    std::env::temp_dir().to_string_lossy().into_owned()
}

/// Every [`TEMP_ENV_VARS`] name bound to [`shell_tmpdir`], so environment, guard and the cleaner's
/// own root cannot drift apart.
#[must_use]
pub(crate) fn shell_temp_vars() -> Vec<(String, String)> {
    let value = shell_tmpdir();
    TEMP_ENV_VARS
        .iter()
        .map(|name| ((*name).to_string(), value.clone()))
        .collect()
}

/// Initialize the private temp root and pin the platform's temp environment to it.
///
/// Must run at the very start of startup, BEFORE config and any temp use, and AFTER every dispatch
/// that must not create the root (read-only `debug`, `__grep-engine`, `__env-dump`,
/// `bench-openrouter`, `chrome`, `audio`, `-h`/`-V`).
///
/// Failure modes (fail loudly): a non-absolute OS temp dir; the root existing as a non-directory, a
/// link or reparse point, or something not ours (squatting — also the second-OS-user guard); and a
/// group/other mode where re-chmod fails — a loose mode on OUR OWN verified path is self-healed to
/// 0700 rather than bricking startup.
pub fn init_temp_root() -> anyhow::Result<()> {
    let legacy = std::env::temp_dir();
    let root = private_temp_root(&legacy)?;

    // Exclusive create (`create_dir` fails when the path exists, which is also how reuse is
    // detected). The restriction is applied explicitly on unix because `create_dir` honors the
    // umask; on Windows the root inherits the per-user temp directory's DACL (the accepted 0700
    // approximation).
    match std::fs::create_dir(&root) {
        Ok(()) => {
            #[cfg(unix)]
            restrict_private_root(&root)?;
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => verify_private_root(&root)?,
        Err(e) => anyhow::bail!("temp root {}: create failed: {e}", root.display()),
    }

    let _ = TEMP_ROOT.set(root.clone());
    let _ = LEGACY_TEMP_DIR.set(legacy);

    // Pin the temp environment from the SAME pair the shell children and the guard are handed, so
    // the three agree by construction.
    // SAFETY: single-threaded startup.
    unsafe {
        for (name, value) in shell_temp_vars() {
            std::env::set_var(name, value);
        }
    }
    tracing::info!(root = %root.display(), "Pinned daemon temp root");
    Ok(())
}

/// The private temp root this platform derives from the OS temp dir it is handed.
///
/// On unix the fixed shared `/tmp/mahbot`, deliberately independent of the OS temp dir: a relative
/// `TMPDIR` is then harmless and the root does not move with the environment. The root is also one
/// of the cleaner's scan roots. No `-{uid}` suffix — single-user deployment — and the ownership
/// check makes a shared path safe.
#[cfg(unix)]
#[expect(clippy::unnecessary_wraps)] // one signature and one call site for both platforms
fn private_temp_root(_os_temp: &Path) -> Result<PathBuf> {
    Ok(PathBuf::from("/tmp/mahbot"))
}

/// The private temp root off unix: the platform's temp location joined with `mahbot` — the calling
/// user's own temp directory, hence user-only through the inherited DACL. Never the machine-wide
/// `C:\Windows\Temp` and never under the storage root the cleaner must not scan. The OS temp dir
/// must be absolute, or the root would derive from the cwd.
#[cfg(not(unix))]
fn private_temp_root(os_temp: &Path) -> Result<PathBuf> {
    anyhow::ensure!(
        os_temp.is_absolute(),
        "OS temp dir {} is not an absolute path — refusing to derive the private temp root from it",
        os_temp.display()
    );
    Ok(os_temp.join("mahbot"))
}

#[cfg(unix)]
fn restrict_private_root(root: &Path) -> Result<()> {
    std::fs::set_permissions(root, std::os::unix::fs::PermissionsExt::from_mode(0o700))
        .map_err(|e| anyhow::anyhow!("temp root {}: chmod 0700 failed: {e}", root.display()))
}

/// Verify an existing root (reuse after a previous boot): a real directory, not a link/reparse
/// point, owned by us, with unix's loose mode self-healed.
fn verify_private_root(root: &Path) -> Result<()> {
    let meta = std::fs::symlink_metadata(root)
        .map_err(|e| anyhow::anyhow!("temp root {}: stat failed: {e}", root.display()))?;
    if is_link_like(&meta) {
        anyhow::bail!(
            "temp root {} is a link or reparse point — refusing to use it",
            root.display()
        );
    }
    if !meta.is_dir() {
        anyhow::bail!(
            "temp root {} exists and is not a directory — refusing to use it",
            root.display()
        );
    }
    anyhow::ensure!(
        is_owned_by_current_user(root)?,
        "temp root {} is not owned by the current user — refusing a squatted path",
        root.display()
    );
    // Off unix the restriction is the inherited DACL: no mode to heal.
    #[cfg(unix)]
    self_heal_loose_mode(root, &meta)?;
    Ok(())
}

/// Whether `meta` describes a link: a symlink on unix, a reparse point on Windows. The Windows arm
/// reads the RAW attribute, because a symlink-only check would let a junction through.
#[cfg(windows)]
#[must_use]
fn is_link_like(meta: &std::fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt as _;
    let reparse_point = windows_sys::Win32::Storage::FileSystem::FILE_ATTRIBUTE_REPARSE_POINT;
    meta.file_attributes() & reparse_point != 0
}

#[cfg(not(windows))]
#[must_use]
fn is_link_like(meta: &std::fs::Metadata) -> bool {
    meta.file_type().is_symlink()
}

#[cfg(unix)]
fn is_owned_by_current_user(root: &Path) -> Result<bool> {
    use std::os::unix::fs::MetadataExt as _;
    let meta = std::fs::symlink_metadata(root)
        .map_err(|e| anyhow::anyhow!("temp root {}: stat failed: {e}", root.display()))?;
    Ok(meta.uid() == unsafe { libc::geteuid() })
}

/// Accepted limit: those two SIDs are the *elevated* token's own, so a root created by an elevated
/// run is owned by `BUILTIN\Administrators` and a later non-elevated run refuses loudly, needing
/// `<temp>\mahbot` removed by hand.
#[cfg(windows)]
fn is_owned_by_current_user(root: &Path) -> Result<bool> {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::Security::{TokenOwner, TokenUser};

    let owner = file_owner_sid(root)?;
    let token = open_process_token()?;
    let user = token_sid(token, TokenUser);
    let default_owner = token_sid(token, TokenOwner);
    // SAFETY: `token` is the handle `open_process_token` produced and both SID byte vectors were
    // already copied out of it.
    unsafe { CloseHandle(token) };
    if owner == user? {
        return Ok(true);
    }
    Ok(default_owner.is_ok_and(|sid| sid == owner))
}

#[cfg(windows)]
fn file_owner_sid(root: &Path) -> Result<Vec<u8>> {
    use windows_sys::Win32::Security::{
        GetFileSecurityW, GetSecurityDescriptorOwner, OWNER_SECURITY_INFORMATION,
    };

    let Some(mut wide) = crate::util::wide_path(root) else {
        anyhow::bail!(
            "temp root {}: path contains an interior NUL",
            root.display()
        );
    };
    wide.push(0);
    let mut needed = 0_u32;
    // First pass: expected to fail with ERROR_INSUFFICIENT_BUFFER, only `needed` is used.
    // SAFETY: a null descriptor with length 0 is the documented size query.
    unsafe {
        GetFileSecurityW(
            wide.as_ptr(),
            OWNER_SECURITY_INFORMATION,
            std::ptr::null_mut(),
            0,
            std::ptr::addr_of_mut!(needed),
        );
    }
    if needed == 0 {
        return Err(anyhow::anyhow!(
            "GetFileSecurityW({}) size query failed: {}",
            root.display(),
            std::io::Error::last_os_error()
        ));
    }
    // u64 units so the descriptor is naturally aligned for the API.
    let mut descriptor = vec![0_u64; needed.div_ceil(8) as usize];
    // SAFETY: `descriptor` is a writable allocation of at least `needed` bytes.
    let ok = unsafe {
        GetFileSecurityW(
            wide.as_ptr(),
            OWNER_SECURITY_INFORMATION,
            descriptor.as_mut_ptr().cast(),
            needed,
            std::ptr::addr_of_mut!(needed),
        )
    };
    if ok == 0 {
        return Err(anyhow::anyhow!(
            "GetFileSecurityW({}) failed: {}",
            root.display(),
            std::io::Error::last_os_error()
        ));
    }
    let mut owner = std::ptr::null_mut();
    let mut defaulted = 0;
    // SAFETY: `descriptor` holds the descriptor written above; `owner` points INTO it, so the SID
    // is copied out below while it is still alive.
    let ok = unsafe {
        GetSecurityDescriptorOwner(
            descriptor.as_mut_ptr().cast(),
            std::ptr::addr_of_mut!(owner),
            std::ptr::addr_of_mut!(defaulted),
        )
    };
    if ok == 0 {
        return Err(anyhow::anyhow!(
            "GetSecurityDescriptorOwner({}) failed: {}",
            root.display(),
            std::io::Error::last_os_error()
        ));
    }
    copy_sid(owner)
}

/// The loose-mode self-heal (unix only): a loose mode on OUR OWN path is a previous boot's
/// create-time chmod failure, not a squatter — ownership was already proved. Re-chmod 0700 rather
/// than bricking startup.
#[cfg(unix)]
fn self_heal_loose_mode(root: &Path, meta: &std::fs::Metadata) -> Result<()> {
    use std::os::unix::fs::MetadataExt as _;
    let mode = meta.mode() & 0o777;
    if mode & 0o077 != 0 {
        std::fs::set_permissions(root, std::os::unix::fs::PermissionsExt::from_mode(0o700))
            .map_err(|e| {
                anyhow::anyhow!(
                    "temp root {} has group/other permissions (mode {mode:o}) and re-chmod 0700 failed: {e}",
                    root.display()
                )
            })?;
        tracing::warn!(
            root = %root.display(),
            mode = format_args!("{mode:o}"),
            "Temp root had loose permissions — re-chmod 0700 (self-heal, path owned by self)"
        );
    }
    Ok(())
}

struct CleanupRoot {
    path: PathBuf,
    private: bool,
}

/// The candidate roots for a process whose OS temp dir is `os_temp`: the private root this platform
/// derives from it, that temp dir itself, and (unix only) the two literals a bare `mktemp` reaches
/// without consulting the environment.
///
/// One builder for the cleaner's roots and for [`cleanup_scan_roots_unpinned`], so the two cannot
/// disagree about where cleanup may act.
#[must_use]
fn cleanup_root_candidates(os_temp: &Path) -> Vec<CleanupRoot> {
    let mut roots = Vec::new();
    if let Ok(private) = private_temp_root(os_temp) {
        roots.push(CleanupRoot {
            path: private,
            private: true,
        });
    }
    roots.push(CleanupRoot {
        path: os_temp.to_path_buf(),
        private: false,
    });
    #[cfg(unix)]
    roots.extend([
        CleanupRoot {
            path: PathBuf::from("/tmp"),
            private: false,
        },
        CleanupRoot {
            path: PathBuf::from("/private/tmp"),
            private: false,
        },
    ]);
    roots
}

/// Select the scanner's roots in scan order — the private root derived from the pre-pin OS temp
/// dir, that temp dir itself, then (unix only) `/tmp` and `/private/tmp`.
#[must_use]
fn cleanup_scan_roots() -> Vec<CleanupRoot> {
    let os_temp = legacy_temp_dir().map_or_else(std::env::temp_dir, Path::to_path_buf);
    cleanup_roots_from(cleanup_root_candidates(&os_temp))
}

/// The places the product's temp cleanup is responsible for, as a process that NEVER pinned the
/// temp environment sees them — the command line's destination check, which must refuse a directory
/// whose files its cleaner would later sweep.
///
/// The pre-pin OS temp dir here is this process's own `std::env::temp_dir()`, the lookup the
/// daemon's pre-pin value comes from.
#[must_use]
pub(crate) fn cleanup_scan_roots_unpinned() -> Vec<PathBuf> {
    cleanup_roots_from(cleanup_root_candidates(&std::env::temp_dir()))
        .into_iter()
        .map(|root| root.path)
        .collect()
}

/// Resolve candidates into usable roots: a non-directory is dropped, a resolved path keeps the
/// plain spelling the cleaner's shell is given, and duplicates collapse keeping the FIRST.
#[must_use]
fn cleanup_roots_from(candidates: Vec<CleanupRoot>) -> Vec<CleanupRoot> {
    let mut roots: Vec<CleanupRoot> = Vec::new();
    for candidate in candidates {
        let Ok(resolved) = std::fs::canonicalize(&candidate.path) else {
            continue;
        };
        let path = crate::util::strip_verbatim_prefix(&resolved);
        if !path.is_dir() || roots.iter().any(|root| root.path == path) {
            continue;
        }
        roots.push(CleanupRoot {
            path,
            private: candidate.private,
        });
    }
    roots
}

/// Where a BARE `mktemp -d` lands on this platform: on macOS it ignores `TMPDIR` and uses
/// `_CS_DARWIN_USER_TEMP_DIR`, asked for now rather than taken from the pre-pin capture, which an
/// already-pinned inherited `TMPDIR` would have made wrong. The readonly guard's synthetic mktemp
/// anchor must match this.
#[must_use]
pub(crate) fn bare_mktemp_landing_root() -> PathBuf {
    #[cfg(target_os = "macos")]
    {
        if let Some(owner) = owner_user_temp_dir() {
            return owner;
        }
        if let Some(legacy) = legacy_temp_dir() {
            return legacy.to_path_buf();
        }
    }
    std::env::temp_dir()
}

/// How often the cadence loop wakes to check whether the cleanup is due; the due test is wall-clock
/// based, so this only bounds how late a due run may start.
const TEMP_CLEANUP_WAKE: Duration = Duration::from_mins(30);

const GIB: u64 = 1 << 30;

const TEMP_CLEANUP_LOW_FREE_FLOOR: u64 = 10 * GIB;
const TEMP_CLEANUP_RECOVERED_FREE_FLOOR: u64 = 15 * GIB;
const TEMP_CLEANUP_LOW_FREE_PCT: u64 = 10;
const TEMP_CLEANUP_RECOVERED_FREE_PCT: u64 = 15;

/// `config_kv` key holding the cleanup's last-run start (RFC 3339), preserved by the config orphan
/// purge.
pub(crate) const TEMP_CLEANUP_LAST_RUN_KV_KEY: &str = "temp_cleanup_last_run_at";
/// `config_kv` key holding the sticky hysteresis mode (`"daily"`/`"weekly"`).
pub(crate) const TEMP_CLEANUP_MODE_KV_KEY: &str = "temp_cleanup_mode";

/// In-memory mirror of the latest dispatch (wall clock): the persisted `config_kv` timestamp is the
/// cross-restart record, this keeps a failing config write from re-dispatching every tick.
static LAST_DISPATCH: std::sync::Mutex<Option<DateTime<Utc>>> = std::sync::Mutex::new(None);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CleanupMode {
    Daily,
    Weekly,
}

impl CleanupMode {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Daily => "daily",
            Self::Weekly => "weekly",
        }
    }

    fn parse(raw: &str) -> Option<Self> {
        match raw {
            "daily" => Some(Self::Daily),
            "weekly" => Some(Self::Weekly),
            _ => None,
        }
    }

    fn interval(self) -> ChronoDuration {
        match self {
            Self::Daily => ChronoDuration::days(1),
            Self::Weekly => ChronoDuration::days(7),
        }
    }
}

fn daily_entry_threshold(capacity: u64) -> u64 {
    (capacity.saturating_mul(TEMP_CLEANUP_LOW_FREE_PCT) / 100).max(TEMP_CLEANUP_LOW_FREE_FLOOR)
}

fn weekly_return_threshold(capacity: u64) -> u64 {
    (capacity.saturating_mul(TEMP_CLEANUP_RECOVERED_FREE_PCT) / 100)
        .max(TEMP_CLEANUP_RECOVERED_FREE_FLOOR)
}

/// Apply the hysteresis: below the entry threshold always daily, above the (higher) return
/// threshold always weekly, and in between the current mode sticks.
fn mode_after_free(current: CleanupMode, free: u64, capacity: u64) -> CleanupMode {
    if free < daily_entry_threshold(capacity) {
        CleanupMode::Daily
    } else if free > weekly_return_threshold(capacity) {
        CleanupMode::Weekly
    } else {
        current
    }
}

async fn stored_cleanup_mode(store: Option<&crate::config_db::ConfigStore>) -> CleanupMode {
    let Some(store) = store else {
        return CleanupMode::Weekly;
    };
    match store.get_kv(TEMP_CLEANUP_MODE_KV_KEY).await {
        Ok(Some(raw)) => CleanupMode::parse(&raw).unwrap_or_else(|| {
            tracing::warn!(value = %raw, "Unrecognized temp cleaner mode — using weekly");
            CleanupMode::Weekly
        }),
        Ok(None) => CleanupMode::Weekly,
        Err(e) => {
            tracing::warn!(error = %e, "Failed to read temp cleaner mode — using weekly");
            CleanupMode::Weekly
        }
    }
}

/// Parse a persisted last-run timestamp. `None` (missing or unparseable — fail-open) makes the
/// cleanup due.
fn parse_last_run(raw: &str) -> Option<DateTime<Utc>> {
    match crate::db::parse_utc_timestamp(raw) {
        Ok(last) => Some(last),
        Err(e) => {
            tracing::warn!(value = %raw, error = %e, "Unparseable temp cleaner last run — treating as due");
            None
        }
    }
}

fn temp_cleanup_due(
    last_run_at: Option<DateTime<Utc>>,
    mode: CleanupMode,
    now: DateTime<Utc>,
) -> bool {
    match last_run_at {
        None => true,
        Some(last) => now.signed_duration_since(last) >= mode.interval(),
    }
}

/// The cleaner's dedicated cadence loop, spawned once from the background-task set and decoupled
/// from every other periodic loop so its frequency follows free disk space alone.
pub async fn run_temp_cleanup_loop() {
    loop {
        // Sleep BEFORE the first check: a cleaner run must never compete with startup (store opens,
        // provider warmup, boot recovery).
        if !crate::shutdown::sleep_or_shutdown_or_drain(TEMP_CLEANUP_WAKE).await {
            break;
        }
        temp_cleanup_tick().await;
    }
}

async fn temp_cleanup_tick() {
    let store = crate::config_db::CONFIG_STORE.get();
    let current = stored_cleanup_mode(store).await;
    let mode = match crate::util::with_block_in_place(|| {
        crate::util::disk::free_and_capacity(&std::env::temp_dir())
    }) {
        Some((free, capacity)) => mode_after_free(current, free, capacity),
        None => current,
    };
    if mode != current
        && let Some(store) = store
    {
        if let Err(e) = store.set_kv(TEMP_CLEANUP_MODE_KV_KEY, mode.as_str()).await {
            tracing::warn!(error = %e, "Failed to persist temp cleaner mode");
        }
        tracing::info!(mode = mode.as_str(), "Temp cleaner cadence mode changed");
    }

    let persisted = match store {
        Some(store) => match store.get_kv(TEMP_CLEANUP_LAST_RUN_KV_KEY).await {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!(error = %e, "Failed to read temp cleaner last run — treating as due");
                None
            }
        },
        None => None,
    };
    let last_run = [
        persisted.as_deref().and_then(parse_last_run),
        *LAST_DISPATCH.lock().unwrap_poison(),
    ]
    .into_iter()
    .flatten()
    .max();
    if !temp_cleanup_due(last_run, mode, Utc::now()) {
        return;
    }
    // A tick with no target is skipped WITHOUT recording a run, so the next tick retries once a
    // root appears.
    let roots = crate::util::with_block_in_place(cleanup_scan_roots);
    if roots.is_empty() {
        tracing::debug!("Temp cleaner has no existing scan root — skipping this pass");
        return;
    }
    if let Err(e) = dispatch_temp_cleanup(&roots).await {
        tracing::warn!(error = %e, "Temp cleaner dispatch failed");
    }
}

const TEMP_CLEANUP_PROMPT_KEY: &str = "sanitation/temp_cleanup.md";

#[must_use]
fn render_scan_roots(roots: &[CleanupRoot]) -> String {
    roots
        .iter()
        .enumerate()
        .map(|(idx, root)| {
            let role = if root.private {
                "the daemon's own private temp root"
            } else {
                "an OS temp area the daemon and its shells use"
            };
            format!("{}. `{}` — {role}", idx + 1, root.path.display())
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[must_use]
fn render_temp_cleanup_prompt(roots: &[CleanupRoot]) -> String {
    let tools = crate::prompt::load_prompt(if cfg!(windows) {
        "sanitation/temp_cleanup_tools_windows.md"
    } else {
        "sanitation/temp_cleanup_tools_unix.md"
    });
    crate::prompt::substitute(
        &crate::prompt::load_prompt(TEMP_CLEANUP_PROMPT_KEY),
        &[
            ("{{scan_roots}}", &render_scan_roots(roots)),
            ("{{platform_tools}}", tools.trim_end()),
        ],
    )
}

/// Dispatch the cleaner: place one cleanup row (`sender = system`, `is_request = false`) into a
/// one-off `cleanup` conversation. Only one temp cleanup runs at a time — a new row is placed only
/// when the previous temp cleanup row has finished. Also sweeps orphan run folders older than 24 h
/// (a folder without an active run row and without a cleanup row).
async fn dispatch_temp_cleanup(roots: &[CleanupRoot]) -> Result<()> {
    let conn = &crate::session::store().conn;
    sweep_orphan_run_folders(conn).await;
    crate::surface::media::sweep_missing_uploads().await;

    let temp_root = roots[0].path.display().to_string();
    let prompt = render_temp_cleanup_prompt(roots);
    let placed = crate::db::write_tx(conn, move |tx| {
        let temp_root = temp_root.clone();
        let prompt = prompt.clone();
        Box::pin(async move {
            crate::agent_messages::place_cleanup_tx(
                tx,
                "temp",
                &temp_root,
                crate::users::ADMIN_USER_NAME,
                &temp_root,
                &prompt,
            )
            .await
        })
    })
    .await?;
    let Some((conv_id, row_id)) = placed else {
        tracing::debug!("Temp cleaner: a temp cleanup is already active — skipping this pass");
        return Ok(());
    };
    crate::agent_messages::wake(&conv_id);
    let now = Utc::now();
    *LAST_DISPATCH.lock().unwrap_poison() = Some(now);
    if let Some(store) = crate::config_db::CONFIG_STORE.get()
        && let Err(e) = store
            .set_kv(TEMP_CLEANUP_LAST_RUN_KV_KEY, &now.to_rfc3339())
            .await
    {
        tracing::warn!(error = %e, "Failed to record temp cleaner run start");
    }
    tracing::info!(cleanup = %conv_id, row = row_id, "Temp cleaner row placed");
    Ok(())
}

/// Remove per-run folders under the research temp base older than 24 h that no active run row and
/// no active cleanup row references. No startup sweep: the periodic temp sweep runs it.
async fn sweep_orphan_run_folders(conn: &crate::db::Connection) {
    let Ok(mut entries) = tokio::fs::read_dir(crate::run_folders::base_dir()).await else {
        return;
    };
    let cutoff = std::time::SystemTime::now() - std::time::Duration::from_hours(24);
    let active_cleanups = conn
        .query_map_strict(
            "SELECT m.work FROM messages m \
             JOIN conversations c ON c.id = m.addressee \
             WHERE c.kind = 'cleanup' AND m.status IN ('queued', 'running')",
            (),
            |row| row.get::<Option<String>>(0),
        )
        .await
        .unwrap_or_default();
    while let Ok(Some(entry)) = entries.next_entry().await {
        let path = entry.path();
        let Ok(metadata) = entry.metadata().await else {
            continue;
        };
        if !metadata.is_dir() {
            continue;
        }
        let modified = metadata.modified().ok();
        if modified.is_none_or(|modified| modified > cutoff) {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        let active_run = conn
            .query(
                "SELECT 1 FROM messages WHERE addressee = ?1 AND parent IS NULL \
                 AND status IN ('queued', 'running') LIMIT 1",
                crate::db::params![name.as_str()],
            )
            .await
            .map_or(true, |rows| !rows.is_empty());
        if active_run {
            continue;
        }
        let path_text = path.display().to_string();
        let cleanup_active = active_cleanups.iter().flatten().any(|work| {
            serde_json::from_str::<serde_json::Value>(work)
                .ok()
                .and_then(|v| {
                    v.get("exec_dir")
                        .and_then(|d| d.as_str())
                        .map(|d| d == path_text)
                })
                .unwrap_or(false)
        });
        if cleanup_active {
            continue;
        }
        if let Err(e) = tokio::fs::remove_dir_all(&path).await {
            tracing::warn!(folder = %path.display(), error = %e, "Orphan run-folder sweep failed");
        } else {
            tracing::info!(folder = %path.display(), "Swept an orphan run folder");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_private_root_refuses_a_non_directory() {
        let dir = tempfile::tempdir().expect("temp dir");
        let file = dir.path().join("mahbot");
        std::fs::write(&file, b"not a directory").expect("write file");

        let err = verify_private_root(&file).expect_err("a regular file must be refused");
        assert!(err.to_string().contains("not a directory"), "{err}");
    }

    #[cfg(unix)]
    #[test]
    fn verify_private_root_refuses_a_symlink() {
        let dir = tempfile::tempdir().expect("temp dir");
        let target = dir.path().join("target");
        std::fs::create_dir(&target).expect("create target");
        let link = dir.path().join("mahbot");
        std::os::unix::fs::symlink(&target, &link).expect("symlink");

        // Refused as a link: `symlink_metadata` never follows it, so the daemon cannot be moved out
        // of the temp area by one. (A Windows junction IS a directory by attribute, hence the
        // reparse-point check there.)
        let err = verify_private_root(&link).expect_err("a symlink must be refused");
        assert!(err.to_string().contains("link or reparse point"), "{err}");
    }

    #[cfg(unix)]
    #[test]
    fn verify_private_root_self_heals_a_loose_mode() {
        use std::os::unix::fs::MetadataExt as _;
        let dir = tempfile::tempdir().expect("temp dir");
        let root = dir.path().join("mahbot");
        std::fs::create_dir(&root).expect("create root");
        std::fs::set_permissions(&root, std::os::unix::fs::PermissionsExt::from_mode(0o755))
            .expect("chmod");

        verify_private_root(&root).expect("a loose mode on our own path is self-healed");
        let mode = std::fs::metadata(&root).expect("stat root").mode() & 0o777;
        assert_eq!(mode, 0o700);
    }

    #[test]
    fn mode_after_free_applies_hysteresis() {
        let small = 50 * GIB;
        let big = 460 * GIB;
        assert_eq!(daily_entry_threshold(small), 10 * GIB);
        assert_eq!(weekly_return_threshold(small), 15 * GIB);
        assert_eq!(daily_entry_threshold(big), 46 * GIB);
        assert_eq!(weekly_return_threshold(big), 69 * GIB);

        assert_eq!(
            mode_after_free(CleanupMode::Weekly, 5 * GIB, small),
            CleanupMode::Daily
        );
        assert_eq!(
            mode_after_free(CleanupMode::Daily, 20 * GIB, small),
            CleanupMode::Weekly
        );
        assert_eq!(
            mode_after_free(CleanupMode::Daily, 12 * GIB, small),
            CleanupMode::Daily
        );
        assert_eq!(
            mode_after_free(CleanupMode::Weekly, 12 * GIB, small),
            CleanupMode::Weekly
        );
    }

    #[cfg(unix)]
    struct FolderGuard(std::path::PathBuf);

    #[cfg(unix)]
    impl Drop for FolderGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[cfg(unix)]
    fn backdate_folder(path: &std::path::Path) {
        let file = std::fs::File::open(path).expect("open folder");
        file.set_modified(std::time::SystemTime::now() - std::time::Duration::from_hours(25))
            .expect("backdate folder");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn orphan_run_folder_older_than_a_day_is_removed() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let base = crate::run_folders::base_dir();
        tokio::fs::create_dir_all(&base).await.unwrap();
        let folder = base.join(format!("run-{}", crate::generate_id()));
        tokio::fs::create_dir_all(&folder).await.unwrap();
        let _guard = FolderGuard(folder.clone());
        backdate_folder(&folder);
        sweep_orphan_run_folders(&crate::session::store().conn).await;
        assert!(
            !folder.exists(),
            "an unreferenced old run folder is removed"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn run_folder_referenced_by_an_active_run_row_is_kept() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let base = crate::run_folders::base_dir();
        tokio::fs::create_dir_all(&base).await.unwrap();
        let folder = base.join(format!("run-{}", crate::generate_id()));
        tokio::fs::create_dir_all(&folder).await.unwrap();
        let _guard = FolderGuard(folder.clone());
        backdate_folder(&folder);
        let name = folder.file_name().unwrap().to_string_lossy().to_string();
        let now = crate::db::now();
        let conn = &crate::session::store().conn;
        conn.execute(
            "INSERT INTO messages \
             (addressee, sender, text, workspace, status, created_at, updated_at) \
             VALUES (?1, 'user:admin', 'run', 'ws', 'queued', ?2, ?2)",
            crate::db::params![name.as_str(), now.as_str()],
        )
        .await
        .unwrap();
        sweep_orphan_run_folders(conn).await;
        assert!(folder.exists(), "an active run row keeps its folder");
        conn.execute(
            "DELETE FROM messages WHERE addressee = ?1 AND text = 'run'",
            crate::db::params![name.as_str()],
        )
        .await
        .unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn run_folder_referenced_by_an_active_cleanup_row_is_kept() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let base = crate::run_folders::base_dir();
        tokio::fs::create_dir_all(&base).await.unwrap();
        let folder = base.join(format!("run-{}", crate::generate_id()));
        tokio::fs::create_dir_all(&folder).await.unwrap();
        let _guard = FolderGuard(folder.clone());
        backdate_folder(&folder);
        let path_text = folder.display().to_string();
        let conv_id = format!("cleanup-{}", crate::generate_id());
        let now = crate::db::now();
        let conn = &crate::session::store().conn;
        conn.execute(
            "INSERT INTO conversations (id, kind, workspace, account, activity_at) \
             VALUES (?1, 'cleanup', 'temp', 'admin', ?2)",
            crate::db::params![conv_id.as_str(), now.as_str()],
        )
        .await
        .unwrap();
        let work = serde_json::json!({ "exec_dir": path_text }).to_string();
        conn.execute(
            "INSERT INTO messages \
             (addressee, sender, text, workspace, status, work, created_at, updated_at) \
             VALUES (?1, 'system', 'cleanup', 'temp', 'queued', ?2, ?3, ?3)",
            crate::db::params![conv_id.as_str(), work.as_str(), now.as_str()],
        )
        .await
        .unwrap();
        sweep_orphan_run_folders(conn).await;
        assert!(folder.exists(), "an active cleanup row keeps its folder");
        conn.execute(
            "DELETE FROM messages WHERE addressee = ?1",
            crate::db::params![conv_id.as_str()],
        )
        .await
        .unwrap();
        conn.execute(
            "DELETE FROM conversations WHERE id = ?1",
            crate::db::params![conv_id.as_str()],
        )
        .await
        .unwrap();
    }
}
