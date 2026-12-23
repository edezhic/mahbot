//! Local-server supervision: start on first use, reap what a dead run left behind, stop every child
//! on shutdown or before a self-update.
//!
//! A record file under `<storage root>/mcp/` names each child by pid and start time. The pid alone
//! proves nothing — it is reused across a reboot — so a mismatched record is dropped without
//! signalling.
//!
//! Sanitation never treats these as garbage: they are the product's own supervised children.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use super::store;

/// A started server's pid and process start time.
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
    Some(record_dir()?.join(format!("{}.json", crate::util::safe_file_component(name))))
}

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

pub(crate) fn clear_record(name: &str) {
    if let Some(path) = record_path(name) {
        let _ = std::fs::remove_file(path);
    }
}

/// Boot work: reap what a previous run left, reset what a restart invalidates, then keep the status
/// snapshot current; stopping children is the closing path's job.
pub async fn run_supervisor() {
    reap_orphans();
    if let Err(error) = store::store().reset_after_restart().await {
        tracing::warn!(error = %error, "failed to reset MCP connection states");
    }
    super::watch_store().await;
}

/// Stop every local server on the closing path.
pub async fn stop_for_exit() {
    super::client::stop_all(false).await;
}

/// Stop every local server before a self-update, recording that nothing holds them.
pub async fn stop_for_update() {
    super::client::stop_all(true).await;
}

fn reap_orphans() {
    if let Some(dir) = record_dir() {
        reap_orphans_in(&dir);
    }
}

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

    /// A matching start time reaps; a mismatched one signals nothing.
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
