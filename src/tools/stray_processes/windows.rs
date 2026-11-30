//! Windows process discovery and signalling for [`super`].
//!
//! Windows does not expose another process's working directory through supported means, so
//! belonging is established from what the process runs (its image path and command line), the
//! files it holds open, and who spawned it. The process table comes from one Toolhelp snapshot,
//! start times from `GetProcessTimes` (the identity witness the tool passes back), command lines
//! from the documented WMI `Win32_Process` class through PowerShell, and held files from the
//! Restart Manager — the API Windows itself uses to ask which processes are using a file.
//!
//! There is no graceful termination signal for a console process. The ask is `taskkill` without
//! `/F`, and a process that does not go is ended with `TerminateProcess`.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use anyhow::{Context, Result};

use super::{Held, Partial, Probe, Proc, Table};

/// The bound on the one external probe (PowerShell's WMI query).
const PROBE_TIMEOUT: Duration = Duration::from_secs(20);

/// The bound on one process's `taskkill` ask, which posts a termination event and returns.
const ASK_TIMEOUT: Duration = Duration::from_secs(3);

/// The most files one Restart Manager probe registers. A temp artifact is small; a whole drive
/// would make the probe useless rather than thorough.
const MAX_HELD_FILES: usize = 2048;

/// A `FILETIME` counts 100 ns from 1601-01-01; 1970-01-01 is this many of them later.
const EPOCH_OFFSET_100NS: u64 = 116_444_736_000_000_000;

pub(super) async fn table() -> Result<Table> {
    let Some(entries) = crate::util::proc_table::process_table() else {
        return Err(anyhow::anyhow!("the process table could not be read"));
    };
    let (commands, failure) = command_lines().await;
    let mut out = Vec::new();
    for (pid, ppid) in entries {
        if pid == 0 {
            continue;
        }
        // A process whose start time cannot be read is a protected system process or another
        // identity's, and neither is the product's leftover: the product's agents run as this user,
        // so a leftover of theirs opens.
        let Some(start_ms) = identity(pid) else {
            continue;
        };
        let exe = image_path(pid);
        let command = commands
            .get(&pid)
            .cloned()
            .or_else(|| exe.as_ref().map(|path| path.display().to_string()))
            .unwrap_or_default();
        out.push(Proc {
            pid,
            ppid,
            start_ms,
            command,
            cwd: None,
            exe,
            holds: false,
        });
    }
    let mut probes = Vec::new();
    if let Some(reason) = failure {
        probes.push(Probe::CommandLines(reason));
    }
    Ok(Table { procs: out, probes })
}

/// The pids the Restart Manager reports as using a file under `target`. The Restart Manager answers
/// with the holder pids itself, so the table is not consulted.
#[expect(clippy::unused_async)]
pub(super) async fn holders(_procs: &[Proc], target: &Path) -> Result<Held> {
    use windows_sys::Win32::Foundation::ERROR_MORE_DATA;
    use windows_sys::Win32::System::RestartManager::{
        CCH_RM_SESSION_KEY, RM_PROCESS_INFO, RmEndSession, RmGetList, RmRegisterResources,
        RmStartSession,
    };

    let walk = files_under(target)?;
    if walk.gone {
        return Ok(Held {
            partial: Some(Partial::Gone),
            ..Held::none()
        });
    }
    let files: Vec<Vec<u16>> = walk.files.iter().map(|path| wide(path)).collect();
    if files.is_empty() {
        return Ok(Held {
            partial: walk.truncated.then_some(Partial::Truncated),
            ..Held::none()
        });
    }
    let names: Vec<*const u16> = files.iter().map(Vec::as_ptr).collect();
    let mut handle = 0_u32;
    let mut key = [0_u16; (CCH_RM_SESSION_KEY + 1) as usize];
    // SAFETY: `handle` and `key` are live and sized as the call documents.
    if unsafe { RmStartSession(&raw mut handle, 0, key.as_mut_ptr()) } != 0 {
        return Err(anyhow::anyhow!(
            "the Restart Manager session could not be opened"
        ));
    }
    // SAFETY: the names are live NUL-terminated wide strings and the counts match the arrays.
    let registered = unsafe {
        RmRegisterResources(
            handle,
            u32::try_from(names.len()).unwrap_or(u32::MAX),
            names.as_ptr(),
            0,
            std::ptr::null(),
            0,
            std::ptr::null(),
        )
    };
    let result = if registered != 0 {
        Err(anyhow::anyhow!(
            "the Restart Manager refused the file list (error {registered})"
        ))
    } else {
        let mut needed = 0_u32;
        let mut count = 0_u32;
        let mut reasons = 0_u32;
        // SAFETY: the first call only asks how many entries are needed.
        let asked = unsafe {
            RmGetList(
                handle,
                &raw mut needed,
                &raw mut count,
                std::ptr::null_mut(),
                &raw mut reasons,
            )
        };
        let mut out = HashSet::new();
        let mut failure = None;
        if asked == ERROR_MORE_DATA && needed > 0 {
            let mut infos: Vec<RM_PROCESS_INFO> =
                vec![unsafe { std::mem::zeroed() }; needed as usize];
            count = needed;
            // SAFETY: `infos` holds `count` entries, which the call is told.
            let listed = unsafe {
                RmGetList(
                    handle,
                    &raw mut needed,
                    &raw mut count,
                    infos.as_mut_ptr(),
                    &raw mut reasons,
                )
            };
            if listed == 0 {
                for info in infos.iter().take(count as usize) {
                    out.insert(info.Process.dwProcessId);
                }
            } else {
                failure = Some(anyhow::anyhow!(
                    "the Restart Manager could not list the holders (error {listed})"
                ));
            }
        } else if asked != 0 && asked != ERROR_MORE_DATA {
            // `ERROR_SUCCESS` means nothing holds the files; anything else is a probe failure the
            // answer must not read as "nothing holds them".
            failure = Some(anyhow::anyhow!(
                "the Restart Manager could not list the holders (error {asked})"
            ));
        }
        failure.map_or(
            Ok(Held {
                pids: out,
                partial: walk.truncated.then_some(Partial::Truncated),
                ..Held::none()
            }),
            Err,
        )
    };
    // SAFETY: `handle` came from the call above and is ended exactly once.
    unsafe { RmEndSession(handle) };
    result
}

/// The start time of a live process, or `None` when it is gone. This is the one fact the stop loop
/// needs: liveness and the identity witness in a single open of the process.
pub(super) fn identity(pid: u32) -> Option<u64> {
    use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, STILL_ACTIVE};
    use windows_sys::Win32::System::Threading::{
        GetExitCodeProcess, GetProcessTimes, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
    };

    // SAFETY: a plain open by pid for the one right the queries document.
    let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if handle.is_null() {
        return None;
    }
    let mut code = 0_u32;
    // SAFETY: `handle` is live and `code` is a live `u32` the call writes.
    let asked = unsafe { GetExitCodeProcess(handle, &raw mut code) };
    if asked == 0 || code != u32::try_from(STILL_ACTIVE).unwrap_or(259) {
        // SAFETY: `handle` came from the open above and is not used again.
        unsafe { CloseHandle(handle) };
        return None;
    }
    let mut creation = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let mut exit = creation;
    let mut kernel = creation;
    let mut user = creation;
    // SAFETY: `handle` is live and all four time buffers are sized as the call requires.
    let asked = unsafe {
        GetProcessTimes(
            handle,
            &raw mut creation,
            &raw mut exit,
            &raw mut kernel,
            &raw mut user,
        )
    };
    // SAFETY: `handle` came from the open above and is not used again.
    unsafe { CloseHandle(handle) };
    if asked == 0 {
        return None;
    }
    let ticks = (u64::from(creation.dwHighDateTime) << 32) | u64::from(creation.dwLowDateTime);
    Some(ticks.saturating_sub(EPOCH_OFFSET_100NS) / 10_000)
}

pub(super) async fn signal(pid: u32, force: bool) {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{
        CREATE_NO_WINDOW, OpenProcess, PROCESS_TERMINATE, TerminateProcess,
    };

    if force {
        // SAFETY: a plain open by pid for the one right the termination documents.
        let handle = unsafe { OpenProcess(PROCESS_TERMINATE, 0, pid) };
        if !handle.is_null() {
            // SAFETY: `handle` is live and came from the open above; it is closed after.
            unsafe {
                TerminateProcess(handle, 1);
                CloseHandle(handle);
            }
        }
        return;
    }
    let mut command = tokio::process::Command::new("taskkill");
    command
        .creation_flags(CREATE_NO_WINDOW)
        .args(["/PID", &pid.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    // `taskkill` posts the termination event and returns; the bound only keeps a wedged one from
    // stalling a large tree past the grace the caller waits.
    let _ = tokio::time::timeout(ASK_TIMEOUT, command.status()).await;
}

/// Command lines for every process, from the documented WMI class. An unavailable or failing
/// PowerShell leaves the map empty; the image path still says what each process runs.
async fn command_lines() -> (HashMap<u32, String>, Option<String>) {
    use windows_sys::Win32::System::Threading::CREATE_NO_WINDOW;

    let script = "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; \
                  Get-CimInstance Win32_Process -Property ProcessId,CommandLine | \
                  ConvertTo-Json -Compress";
    let mut command = tokio::process::Command::new("powershell");
    command
        .creation_flags(CREATE_NO_WINDOW)
        .args(["-NoProfile", "-NonInteractive", "-Command", script])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    let output = match tokio::time::timeout(PROBE_TIMEOUT, command.output()).await {
        Ok(Ok(output)) => output,
        Ok(Err(e)) => {
            return (
                HashMap::new(),
                Some(format!("the WMI query could not run: {e}")),
            );
        }
        Err(_) => {
            return (
                HashMap::new(),
                Some(format!(
                    "the WMI query did not finish within {} seconds",
                    PROBE_TIMEOUT.as_secs()
                )),
            );
        }
    };
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(&output.stdout) else {
        return (
            HashMap::new(),
            Some("the WMI query returned unreadable output".to_string()),
        );
    };
    let mut lines = HashMap::new();
    let mut push = |entry: &serde_json::Value| {
        let Some(pid) = entry
            .get("ProcessId")
            .and_then(serde_json::Value::as_u64)
            .and_then(|pid| u32::try_from(pid).ok())
        else {
            return;
        };
        if let Some(line) = entry.get("CommandLine").and_then(serde_json::Value::as_str) {
            lines.insert(pid, line.to_owned());
        }
    };
    match &value {
        serde_json::Value::Array(entries) => entries.iter().for_each(&mut push),
        entry => push(entry),
    }
    (lines, None)
}

fn image_path(pid: u32) -> Option<PathBuf> {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{
        OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION, QueryFullProcessImageNameW,
    };

    // SAFETY: a plain open by pid for the one right the query documents.
    let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if handle.is_null() {
        return None;
    }
    let mut buffer = vec![0_u16; 32_768];
    let mut len = u32::try_from(buffer.len()).ok()?;
    // SAFETY: `handle` is live and `buffer` holds `len` wide characters.
    let asked = unsafe { QueryFullProcessImageNameW(handle, 0, buffer.as_mut_ptr(), &raw mut len) };
    // SAFETY: `handle` came from the call above and is not used again.
    unsafe { CloseHandle(handle) };
    if asked == 0 {
        return None;
    }
    buffer.truncate(usize::try_from(len).ok()?);
    Some(PathBuf::from(String::from_utf16_lossy(&buffer)))
}

/// What the file walk found, and what it could not see.
struct Walk {
    files: Vec<PathBuf>,
    /// The walk stopped at [`MAX_HELD_FILES`]; files beyond it were not named.
    truncated: bool,
    /// The artifact no longer exists, so no file under it can be named.
    gone: bool,
}

/// The regular files under `target`, without following links or reparse points and capped at
/// [`MAX_HELD_FILES`]. A directory that cannot be read fails the probe, a link is not walked (so the
/// answer must say it cannot tell), and a walk that hits the cap or finds the artifact gone reports
/// itself as partial: a short list must never let the answer claim a process holds nothing.
fn files_under(target: &Path) -> Result<Walk> {
    let mut walk = Walk {
        files: Vec::new(),
        truncated: false,
        gone: false,
    };
    let metadata = match std::fs::symlink_metadata(target) {
        Ok(metadata) => metadata,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            walk.gone = true;
            return Ok(walk);
        }
        Err(e) => {
            return Err(e).with_context(|| format!("{} could not be inspected", target.display()));
        }
    };
    if is_link(&metadata) {
        return Err(anyhow::anyhow!(
            "{} is a link or reparse point, so the files under it cannot be named",
            target.display()
        ));
    }
    if metadata.is_file() {
        walk.files.push(target.to_path_buf());
        return Ok(walk);
    }
    let mut pending = vec![target.to_path_buf()];
    'walk: while let Some(directory) = pending.pop() {
        if walk.files.len() >= MAX_HELD_FILES {
            walk.truncated = true;
            break;
        }
        let entries = std::fs::read_dir(&directory)
            .with_context(|| format!("the directory {} could not be read", directory.display()))?;
        for entry in entries {
            if walk.files.len() >= MAX_HELD_FILES {
                walk.truncated = true;
                break 'walk;
            }
            let entry = entry.with_context(|| {
                format!("the directory {} could not be read", directory.display())
            })?;
            let metadata = std::fs::symlink_metadata(entry.path())
                .with_context(|| format!("{} could not be inspected", entry.path().display()))?;
            if is_link(&metadata) {
                continue;
            }
            if metadata.is_dir() {
                pending.push(entry.path());
            } else if metadata.is_file() {
                walk.files.push(entry.path());
            }
        }
    }
    Ok(walk)
}

fn is_link(metadata: &std::fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;

    /// `FILE_ATTRIBUTE_REPARSE_POINT`.
    const REPARSE_POINT: u32 = 0x400;
    metadata.file_attributes() & REPARSE_POINT != 0
}

fn wide(path: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;

    path.as_os_str().encode_wide().chain([0]).collect()
}
