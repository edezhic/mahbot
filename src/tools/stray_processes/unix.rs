//! macOS and Linux process discovery and signalling for [`super`].
//!
//! Linux reads `/proc` directly and macOS the kernel's own process interface (libproc); both give
//! the process table, each process's working directory and the files it holds open, so the open-file
//! relation is answered per process on both. macOS command lines come from one `ps` run, because
//! libproc exposes no command line.
//!
//! Another user's working directory, executable and descriptors are not ours to read, and such a
//! process is not noted one by one: the product's agents run as this user, so a leftover of theirs
//! is readable. Only a process of our own whose descriptor table refuses to be read is reported, so
//! an answer is hedged only when a leftover of ours could really be hidden.

use std::path::{Path, PathBuf};
#[cfg(target_os = "macos")]
use std::process::Stdio;
#[cfg(target_os = "macos")]
use std::time::Duration;

use anyhow::{Context, Result};

use super::{Held, Proc, Table};

/// The bound on the one external probe (`ps`), so a wedged one cannot hold the tool call.
#[cfg(target_os = "macos")]
const PROBE_TIMEOUT: Duration = Duration::from_secs(30);

#[cfg(target_os = "linux")]
#[expect(clippy::unused_async)]
pub(super) async fn table() -> Result<Table> {
    if boot_ms().is_none() {
        return Err(anyhow::anyhow!(
            "the system boot time could not be read from /proc/stat, so process start times \
             cannot be derived"
        ));
    }
    let entries = std::fs::read_dir("/proc").context("reading /proc")?;
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let Some(pid) = entry
            .file_name()
            .to_str()
            .and_then(|name| name.parse::<u32>().ok())
        else {
            continue;
        };
        let Some((parent, start_ms)) = stat(pid) else {
            continue;
        };
        out.push(Proc {
            pid,
            ppid: parent,
            start_ms,
            command: cmdline(pid),
            cwd: read_link(&format!("/proc/{pid}/cwd")),
            exe: read_link(&format!("/proc/{pid}/exe")),
            holds: false,
        });
    }
    Ok(Table {
        procs: out,
        probes: Vec::new(),
    })
}

#[cfg(target_os = "macos")]
pub(super) async fn table() -> Result<Table> {
    let listing = output("/bin/ps", &["-axww", "-o", "pid=,ppid=,command="]).await?;
    let mut out = Vec::new();
    for line in listing.lines() {
        let Some((pid, parent, command)) = parse_ps(line) else {
            continue;
        };
        // A process whose start time cannot be read is another identity's or a zombie, and neither
        // is the product's leftover: `identity` fails for exactly that set on this platform.
        let Some(start_ms) = identity(pid) else {
            continue;
        };
        out.push(Proc {
            pid,
            ppid: parent,
            start_ms,
            command,
            cwd: cwd(pid),
            exe: exe_path(pid),
            holds: false,
        });
    }
    Ok(Table {
        procs: out,
        probes: Vec::new(),
    })
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub(super) async fn table() -> Result<Table> {
    Err(anyhow::anyhow!(
        "process inspection is not implemented on this platform"
    ))
}

#[cfg(target_os = "linux")]
#[expect(clippy::unused_async)]
pub(super) async fn holders(procs: &[Proc], target: &Path) -> Result<Held> {
    use std::os::unix::fs::MetadataExt;

    let target = target.to_string_lossy();
    let mut held = Held::none();
    // A process running as another user cannot hold a file in this user's own temp area, and its
    // descriptor table is not ours to read; only an unreadable process of our own narrows the
    // answer.
    let me = std::fs::metadata("/proc/self").ok().map(|meta| meta.uid());
    for proc in procs {
        let fds = match std::fs::read_dir(format!("/proc/{}/fd", proc.pid)) {
            Ok(fds) => fds,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => {
                let ours = me.is_some_and(|me| {
                    std::fs::metadata(format!("/proc/{}", proc.pid))
                        .is_ok_and(|meta| meta.uid() == me)
                });
                if ours {
                    held.unknown += 1;
                }
                continue;
            }
        };
        for fd in fds.flatten() {
            let Ok(link) = std::fs::read_link(fd.path()) else {
                continue;
            };
            if super::under_text(&link.to_string_lossy(), &target) {
                held.pids.insert(proc.pid);
                break;
            }
        }
    }
    Ok(held)
}

#[cfg(target_os = "macos")]
#[expect(clippy::unused_async)]
pub(super) async fn holders(procs: &[Proc], target: &Path) -> Result<Held> {
    let target = target.to_string_lossy();
    // SAFETY: `geteuid` is a read-only query with no arguments to misuse.
    let me = unsafe { libc::geteuid() };
    let mut held = Held::none();
    for proc in procs {
        match open_files(proc.pid) {
            Some(paths) => {
                if paths
                    .iter()
                    .any(|path| super::under_text(&path.to_string_lossy(), &target))
                {
                    held.pids.insert(proc.pid);
                }
            }
            // A process that has gone, is a zombie or is another user's is not narrowed evidence;
            // one of ours that refuses its descriptor table is.
            None => {
                if bsd_info(proc.pid)
                    .is_some_and(|info| info.pbi_status != libc::SZOMB && info.pbi_uid == me)
                {
                    held.unknown += 1;
                }
            }
        }
    }
    Ok(held)
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub(super) async fn holders(_procs: &[Proc], _target: &Path) -> Result<Held> {
    Err(anyhow::anyhow!(
        "the open-file probe is not implemented on this platform"
    ))
}

/// The start time of a live process, or `None` when it is gone (or a zombie). This is the one
/// fact the stop loop needs: liveness and the identity witness in a single platform call.
#[cfg(target_os = "linux")]
pub(super) fn identity(pid: u32) -> Option<u64> {
    let stat = crate::util::proc_table::stat_fields(pid)?;
    if stat.state == 'Z' {
        return None;
    }
    start_ms(stat.start_ticks)
}

/// Clock ticks since boot as an epoch instant — the one conversion the table, `identity` and the
/// `started` witness `list` prints all share.
#[cfg(target_os = "linux")]
fn start_ms(ticks: u64) -> Option<u64> {
    let boot = boot_ms()?;
    Some(boot.saturating_add(ticks.saturating_mul(1000) / clk_tck().max(1)))
}

#[cfg(target_os = "macos")]
pub(super) fn identity(pid: u32) -> Option<u64> {
    let info = bsd_info(pid)?;
    (info.pbi_status != libc::SZOMB).then(|| {
        info.pbi_start_tvsec
            .saturating_mul(1000)
            .saturating_add(info.pbi_start_tvusec / 1000)
    })
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub(super) fn identity(_pid: u32) -> Option<u64> {
    None
}

#[expect(clippy::unused_async)]
pub(super) async fn signal(pid: u32, force: bool) {
    if let Ok(pid) = libc::pid_t::try_from(pid) {
        let signal = if force { libc::SIGKILL } else { libc::SIGTERM };
        // SAFETY: `kill` only delivers a signal to the pid; a refusal is reported by the caller's
        // liveness check rather than raised here.
        unsafe { libc::kill(pid, signal) };
    }
}

#[cfg(target_os = "linux")]
fn stat(pid: u32) -> Option<(u32, u64)> {
    let stat = crate::util::proc_table::stat_fields(pid)?;
    Some((stat.ppid, start_ms(stat.start_ticks)?))
}

#[cfg(target_os = "linux")]
fn cmdline(pid: u32) -> String {
    let raw = std::fs::read(format!("/proc/{pid}/cmdline")).unwrap_or_default();
    let text = String::from_utf8_lossy(&raw).replace('\0', " ");
    let text = text.trim().to_owned();
    if text.is_empty() {
        std::fs::read_to_string(format!("/proc/{pid}/comm"))
            .map(|comm| comm.trim().to_owned())
            .unwrap_or_default()
    } else {
        text
    }
}

#[cfg(target_os = "linux")]
fn read_link(path: &str) -> Option<PathBuf> {
    let target = std::fs::read_link(path).ok()?;
    let text = target.to_string_lossy();
    let text = text.strip_suffix(" (deleted)").unwrap_or(&text);
    Some(PathBuf::from(text))
}

#[cfg(target_os = "linux")]
fn boot_ms() -> Option<u64> {
    use std::sync::OnceLock;

    // Only the success is memoised, so a transient read failure is retried on the next call rather
    // than disabling the tool for the life of the process.
    static BOOT: OnceLock<u64> = OnceLock::new();
    if let Some(boot) = BOOT.get() {
        return Some(*boot);
    }
    let boot = std::fs::read_to_string("/proc/stat")
        .ok()
        .and_then(|stat| {
            stat.lines()
                .find_map(|line| {
                    line.strip_prefix("btime ")
                        .and_then(|value| value.trim().parse::<u64>().ok())
                })
                .map(|secs| secs.saturating_mul(1000))
        })?;
    Some(*BOOT.get_or_init(|| boot))
}

#[cfg(target_os = "linux")]
fn clk_tck() -> u64 {
    // SAFETY: `sysconf` is a read-only query with no arguments to misuse.
    let ticks = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
    u64::try_from(ticks).unwrap_or(100).max(1)
}

#[cfg(target_os = "macos")]
fn bsd_info(pid: u32) -> Option<libc::proc_bsdinfo> {
    let id = libc::c_int::try_from(pid).ok()?;
    let mut info: libc::proc_bsdinfo = unsafe { std::mem::zeroed() };
    let size = libc::c_int::try_from(std::mem::size_of::<libc::proc_bsdinfo>()).ok()?;
    // SAFETY: `info` is a live `proc_bsdinfo` and `size` is its own size, which is the shape the
    // call requires for this flavor.
    let read = unsafe {
        libc::proc_pidinfo(
            id,
            libc::PROC_PIDTBSDINFO,
            0,
            std::ptr::addr_of_mut!(info).cast(),
            size,
        )
    };
    (read == size).then_some(info)
}

#[cfg(target_os = "macos")]
fn exe_path(pid: u32) -> Option<PathBuf> {
    /// `PROC_PIDPATHINFO_MAXSIZE`.
    const MAX: usize = 4096;
    let id = libc::c_int::try_from(pid).ok()?;
    let mut buffer = vec![0_u8; MAX];
    // SAFETY: `buffer` is live for `MAX` bytes, which is the length the call is given.
    let size = u32::try_from(MAX).expect("the path buffer size fits in u32");
    let len = unsafe { libc::proc_pidpath(id, buffer.as_mut_ptr().cast(), size) };
    if len <= 0 {
        return None;
    }
    buffer.truncate(usize::try_from(len).ok()?);
    Some(PathBuf::from(String::from_utf8_lossy(&buffer).into_owned()))
}

/// The working directory libproc reports for `pid`; `None` for another user's process, which is not
/// ours to read.
#[cfg(target_os = "macos")]
fn cwd(pid: u32) -> Option<PathBuf> {
    let id = libc::c_int::try_from(pid).ok()?;
    let mut info: libc::proc_vnodepathinfo = unsafe { std::mem::zeroed() };
    let want = libc::c_int::try_from(std::mem::size_of::<libc::proc_vnodepathinfo>()).ok()?;
    // SAFETY: `info` is a live `proc_vnodepathinfo` and `want` is its own size, the shape the call
    // requires for this flavor.
    let read = unsafe {
        libc::proc_pidinfo(
            id,
            libc::PROC_PIDVNODEPATHINFO,
            0,
            std::ptr::addr_of_mut!(info).cast(),
            want,
        )
    };
    (read == want).then(|| vnode_path(&info.pvi_cdir))
}

/// The path of every file `pid` holds open, or `None` when its descriptor table is not ours to read.
#[cfg(target_os = "macos")]
fn open_files(pid: u32) -> Option<Vec<PathBuf>> {
    /// A descriptor table larger than this is not one process's; the growth stops rather than
    /// allocating without bound.
    const MAX_TABLE: libc::c_int = 8 * 1024 * 1024;

    let id = libc::c_int::try_from(pid).ok()?;
    let mut size = libc::PROC_PIDLISTFD_SIZE * 64;
    let fds = loop {
        let mut buffer = vec![0_u8; usize::try_from(size).ok()?];
        // SAFETY: `buffer` is live for `size` bytes, which is the length the call is given.
        let read = unsafe {
            libc::proc_pidinfo(
                id,
                libc::PROC_PIDLISTFDS,
                0,
                buffer.as_mut_ptr().cast(),
                size,
            )
        };
        if read <= 0 {
            return None;
        }
        if read < size {
            let count = usize::try_from(read).ok()? / std::mem::size_of::<libc::proc_fdinfo>();
            // SAFETY: the kernel wrote `count` whole `proc_fdinfo` records into the buffer.
            let fds = unsafe {
                std::slice::from_raw_parts(buffer.as_ptr().cast::<libc::proc_fdinfo>(), count)
            };
            break fds.to_vec();
        }
        size = size.checked_mul(2).filter(|size| *size <= MAX_TABLE)?;
    };
    Some(
        fds.iter()
            .filter(|fd| fd.proc_fdtype == u32::try_from(libc::PROX_FDTYPE_VNODE).unwrap_or(1))
            .filter_map(|fd| fd_path(id, fd.proc_fd))
            .collect(),
    )
}

/// The path one descriptor holds open. `PROC_PIDFDVNODEPATHINFO` has no `libc` binding, so its
/// layout is spelled here: the file info the kernel fills, then the vnode path.
#[cfg(target_os = "macos")]
fn fd_path(pid: libc::c_int, fd: i32) -> Option<PathBuf> {
    /// `PROC_PIDFDVNODEPATHINFO`.
    const FLAVOR: libc::c_int = 2;

    #[repr(C)]
    struct FileInfo {
        open_flags: u32,
        status: u32,
        offset: i64,
        kind: i32,
        guard_flags: u32,
    }
    #[repr(C)]
    struct VnodeFdInfoWithPath {
        info: FileInfo,
        path: libc::vnode_info_path,
    }

    let mut info: VnodeFdInfoWithPath = unsafe { std::mem::zeroed() };
    let want = libc::c_int::try_from(std::mem::size_of::<VnodeFdInfoWithPath>()).ok()?;
    // SAFETY: `info` is a live `VnodeFdInfoWithPath` and `want` is its own size, the shape the call
    // requires for this flavor.
    let read =
        unsafe { libc::proc_pidfdinfo(pid, fd, FLAVOR, std::ptr::addr_of_mut!(info).cast(), want) };
    (read == want).then(|| vnode_path(&info.path))
}

/// The NUL-terminated path libc's `vnode_info_path` carries. A file unlinked while it is held still
/// reports the path it was opened at, so a holder from a deleted tree is found.
#[cfg(target_os = "macos")]
fn vnode_path(path: &libc::vnode_info_path) -> PathBuf {
    let mut text = Vec::new();
    for &byte in path.vip_path.as_flattened() {
        if byte == 0 {
            break;
        }
        text.push(byte.cast_unsigned());
    }
    PathBuf::from(String::from_utf8_lossy(&text).into_owned())
}

#[cfg(target_os = "macos")]
fn parse_ps(line: &str) -> Option<(u32, u32, String)> {
    let trimmed = line.trim_start();
    let pid_end = trimmed.find(char::is_whitespace)?;
    let pid = trimmed[..pid_end].parse().ok()?;
    let rest = trimmed[pid_end..].trim_start();
    let parent_end = rest.find(char::is_whitespace)?;
    let parent = rest[..parent_end].parse().ok()?;
    let command = rest[parent_end..].trim_start().to_owned();
    Some((pid, parent, command))
}

/// One external probe's standard output. `ps` writes its answer and exits zero; a non-zero exit with
/// nothing on either stream is read as "nothing matched", while a spawn failure, a timeout, or a
/// non-zero exit that still produced output or a diagnostic is an error — a partial listing must
/// never be read as complete.
#[cfg(target_os = "macos")]
async fn output(program: &str, args: &[&str]) -> Result<String> {
    let mut command = tokio::process::Command::new(program);
    command
        .args(args)
        .env("LC_ALL", "C")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let output = tokio::time::timeout(PROBE_TIMEOUT, command.output())
        .await
        .map_err(|_| {
            anyhow::anyhow!(
                "`{program}` did not finish within {} seconds",
                PROBE_TIMEOUT.as_secs()
            )
        })?
        .with_context(|| format!("running `{program}`"))?;
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr);
    if output.status.success() || (stdout.trim().is_empty() && stderr.trim().is_empty()) {
        return Ok(stdout);
    }
    let code = output.status.code().map_or_else(
        || "killed by a signal".to_string(),
        |code| format!("exit code {code}"),
    );
    let detail = if stderr.trim().is_empty() {
        "partial output"
    } else {
        stderr.trim()
    };
    Err(anyhow::anyhow!(
        "`{program}` did not complete ({code}): {detail}"
    ))
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    #[cfg(target_os = "macos")]
    #[test]
    fn a_ps_line_splits_into_pid_parent_and_command() {
        let (pid, parent, command) =
            parse_ps("  123     1 /usr/bin/python3 -m http.server 8000").expect("a ps line");
        assert_eq!(pid, 123);
        assert_eq!(parent, 1);
        assert_eq!(command, "/usr/bin/python3 -m http.server 8000");
    }

    /// One `Proc` for this test process, the only one the holder probe is given.
    #[cfg(target_os = "macos")]
    fn ourselves() -> Proc {
        let pid = std::process::id();
        Proc {
            pid,
            ppid: 0,
            start_ms: identity(pid).expect("this process has a start time"),
            command: String::new(),
            cwd: None,
            exe: None,
            holds: false,
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn the_working_directory_of_this_process_is_readable() {
        let cwd = cwd(std::process::id()).expect("this process's working directory");
        let here = std::fs::canonicalize(std::env::current_dir().expect("a working directory"))
            .expect("a canonical working directory");
        assert_eq!(cwd, here);
    }

    #[cfg(target_os = "macos")]
    #[tokio::test]
    async fn a_file_this_process_holds_open_is_found_under_its_directory() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let dir = std::fs::canonicalize(dir.path()).expect("a canonical temp dir");
        let held = std::fs::File::create(dir.join("held.txt")).expect("a file to hold");
        let found = holders(&[ourselves()], &dir).await.expect("the probe");
        assert!(
            found.pids.contains(&std::process::id()),
            "the holder is found"
        );
        assert_eq!(found.unknown, 0);
        assert!(found.partial.is_none());
        drop(held);
    }

    #[cfg(target_os = "macos")]
    #[tokio::test]
    async fn a_file_held_from_a_deleted_tree_is_still_found() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let dir = std::fs::canonicalize(dir.path()).expect("a canonical temp dir");
        let held = std::fs::File::create(dir.join("held.txt")).expect("a file to hold");
        std::fs::remove_dir_all(&dir).expect("the tree is removed while the file is held");
        let found = holders(&[ourselves()], &dir).await.expect("the probe");
        assert!(
            found.pids.contains(&std::process::id()),
            "a holder from a deleted tree is still found"
        );
        drop(held);
    }
}
