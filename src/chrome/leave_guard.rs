//! The leave-page guard a driven page runs before its own script: it drops only the page's
//! cancellation of its own departure, because creating the confirmation activates the tab and
//! raises Chrome before automation can answer. [`apply`] installs it on every chrome-use spawn,
//! session tabs only — the owner's pages keep their confirmations.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use tracing::warn;

/// Embedded: the disk copy cannot drift from what a page runs.
const GUARD: &str = include_str!("../../assets/chrome/leave-guard.js");

const GUARD_DIR: &str = "chrome";

const GUARD_FILE: &str = "leave-guard.js";

/// Name it in `AGENT_BROWSER_INIT_SCRIPTS` per spawn, after the inherited namespace is cleared —
/// the daemon it starts reads it.
pub(crate) fn apply(cmd: &mut tokio::process::Command) {
    if let Some(path) = script() {
        cmd.env("AGENT_BROWSER_INIT_SCRIPTS", path);
    }
}

/// Materialized once per process; `None` when unwritable, so chrome-use runs unguarded rather than
/// failing the call. A failure is retried next spawn but warned once.
fn script() -> Option<&'static Path> {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    static FAILING: AtomicBool = AtomicBool::new(false);
    if let Some(path) = PATH.get() {
        return Some(path);
    }
    match materialize() {
        Ok(path) => {
            FAILING.store(false, Ordering::Relaxed);
            Some(PATH.get_or_init(|| path).as_path())
        }
        Err(e) => {
            if !FAILING.swap(true, Ordering::Relaxed) {
                warn!("chrome runs without the leave-page guard: {e}");
            }
            None
        }
    }
}

fn materialize() -> std::io::Result<PathBuf> {
    static ATTEMPT: AtomicU32 = AtomicU32::new(0);
    let root = crate::config::storage_root()
        .ok_or_else(|| std::io::Error::other("the storage root is not resolved"))?;
    let dir = root.join(GUARD_DIR);
    std::fs::create_dir_all(&dir)?;
    let path = dir.join(GUARD_FILE);
    // A new binary may ship a different guard: reuse an unchanged file, replace a stale one, the
    // rename keeping the swap atomic.
    if std::fs::read_to_string(&path).is_ok_and(|current| current == GUARD) {
        return Ok(path);
    }
    let attempt = ATTEMPT.fetch_add(1, Ordering::Relaxed);
    let temp = dir.join(format!(".{GUARD_FILE}.{}.{attempt}", std::process::id()));
    if let Err(e) = std::fs::write(&temp, GUARD).and_then(|()| std::fs::rename(&temp, &path)) {
        let _ = std::fs::remove_file(&temp);
        return Err(e);
    }
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_guard_is_written_under_the_storage_root_and_a_stale_copy_is_replaced() {
        let root = crate::config::storage_root().expect("the test root is resolved");
        let path = materialize().expect("the guard is written");
        assert_eq!(path, root.join(GUARD_DIR).join(GUARD_FILE));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), GUARD);

        std::fs::write(&path, "an older guard").unwrap();
        assert_eq!(materialize().unwrap(), path);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), GUARD);
    }
}
