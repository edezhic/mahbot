//! Local-server supervision: start on first use, reap what a dead product left behind, and stop
//! every child on shutdown or before a self-update.
//!
//! A record file under `<storage root>/mcp/` names each started child by pid and process start
//! time. The pid alone proves nothing — it is reused across a reboot — so a record whose start
//! time no longer matches is dropped without signalling anything. This is the same adoption
//! contract the Telegram Bot API child uses.
//!
//! Sanitation never treats these processes as garbage: they are the product's own supervised
//! children, not leftovers of a workspace artifact.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use super::store;

/// The record a started local server leaves so the next start can find it.
#[derive(Debug, Serialize, Deserialize)]
struct Record {
    pid: u32,
    start: u64,
}

fn record_dir() -> Option<PathBuf> {
    let root = crate::config::storage_root()?;
    let dir = root.join("mcp");
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir)
}

fn record_path(name: &str) -> Option<PathBuf> {
    Some(record_dir()?.join(format!("{}.json", super::safe_name(name))))
}

/// Record a just-started local server.
pub(crate) fn write_record(name: &str, pid: u32) {
    let Some(path) = record_path(name) else {
        return;
    };
    let Some(start) = crate::util::process_identity(pid) else {
        return;
    };
    if let Ok(json) = serde_json::to_vec(&Record { pid, start }) {
        let _ = std::fs::write(path, json);
    }
}

/// Forget a stopped local server's record.
pub(crate) fn clear_record(name: &str) {
    if let Some(path) = record_path(name) {
        let _ = std::fs::remove_file(path);
    }
}

/// The supervisor's boot work: reap what a previous run left, reset the states a restart
/// invalidates, then publish the first status snapshot and keep it current for the rest of the run.
/// Stopping the children is the closing path's job ([`stop_for_exit`], called from the binary's
/// shutdown and before a self-update), so this never waits on them.
pub async fn run_supervisor() {
    reap_orphans();
    if let Err(error) = store::store().reset_after_restart().await {
        tracing::warn!(error = %error, "failed to reset MCP connection states");
    }
    super::watch_store().await;
}

/// Stop every local server on the closing path. The checkpoint that follows expects no writer, and
/// the next boot's `reset_after_restart` turns the records back to `not started`.
pub async fn stop_for_exit() {
    super::client::stop_all().await;
}

/// Stop every local server before a self-update and record that nothing holds them, so a process
/// that survives a failed exec does not keep claiming a connection.
pub async fn stop_for_update() {
    super::client::stop_all_and_demote().await;
}

/// Kill the local servers a previous run started and did not stop.
fn reap_orphans() {
    if let Some(dir) = record_dir() {
        reap_orphans_in(&dir);
    }
}

/// Reap every record in `dir` whose process is still the one it names.
fn reap_orphans_in(dir: &std::path::Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        let Ok(record) = serde_json::from_slice::<Record>(&bytes) else {
            let _ = std::fs::remove_file(&path);
            continue;
        };
        if crate::util::process_identity(record.pid) == Some(record.start) {
            kill_orphan(record.pid);
        }
        let _ = std::fs::remove_file(&path);
    }
}

#[cfg(unix)]
fn kill_orphan(pid: u32) {
    if let Ok(pid) = i32::try_from(pid) {
        unsafe {
            libc::kill(-pid, libc::SIGKILL);
            libc::kill(pid, libc::SIGKILL);
        }
    }
}

#[cfg(target_os = "windows")]
fn kill_orphan(pid: u32) {
    use std::os::windows::process::CommandExt as _;
    let _ = std::process::Command::new("taskkill")
        .args(["/PID", &pid.to_string(), "/T", "/F"])
        .creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status();
}

#[cfg(not(any(unix, target_os = "windows")))]
fn kill_orphan(pid: u32) {
    let _ = pid;
}

#[cfg(all(test, unix))]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;

    /// The one place that signals a recorded process: a record whose start time still matches
    /// reaps its process, and one that does not signals nothing — a pid is reused, so the start
    /// time is the only evidence that the process is the one the record names.
    #[test]
    fn a_verified_record_reaps_and_a_mismatched_one_does_not() {
        let dir = tempfile::TempDir::new().expect("a temp dir");
        let mut reaped = std::process::Command::new("sleep")
            .arg("30")
            .spawn()
            .expect("a child");
        let start = crate::util::process_identity(reaped.id()).expect("a live child");
        write(dir.path(), "reaped", reaped.id(), start);

        let mut spared = std::process::Command::new("sleep")
            .arg("30")
            .spawn()
            .expect("a child");
        write(dir.path(), "spared", spared.id(), start.wrapping_add(1));

        reap_orphans_in(dir.path());

        assert!(
            exited(&mut reaped),
            "a record whose process identity still matches is reaped"
        );
        assert!(
            spared.try_wait().expect("a wait").is_none(),
            "a record whose start time no longer matches signals nothing"
        );
        assert!(
            !dir.path().join("reaped.json").exists(),
            "a reaped record is removed"
        );
        let _ = spared.kill();
        let _ = spared.wait();
    }

    fn write(dir: &std::path::Path, name: &str, pid: u32, start: u64) {
        let record = serde_json::to_vec(&Record { pid, start }).expect("a record");
        std::fs::write(dir.join(format!("{name}.json")), record).expect("a record file");
    }

    fn exited(child: &mut std::process::Child) -> bool {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if child.try_wait().expect("a wait").is_some() {
                return true;
            }
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}
