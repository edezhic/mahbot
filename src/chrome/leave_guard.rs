//! The leave-page guard a page the product drives runs before any of its own script: it drops only
//! the page's cancellation of its own departure, because creating the confirmation activates the
//! tab and raises Chrome before the automation side can answer.
//!
//! [`apply`] names it in `AGENT_BROWSER_INIT_SCRIPTS` on every chrome-use spawn, so the helper
//! registers it when it connects the browser — the owner's already-running one included — and
//! replays it onto every tab the session opens: no round trip per action and no tab of its own.
//! Only a session's own tabs get it, so the owner's own pages keep their confirmations; a tab the
//! helper kept across its own idle exit carries none until it is replaced, and no page is reloaded
//! to install it.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use tracing::warn;

/// The guard's source, embedded so the running copy and the bytes the page runs cannot drift.
const GUARD: &str = include_str!("../../assets/chrome/leave-guard.js");

/// The directory under the storage root the guard is written to.
const GUARD_DIR: &str = "chrome";

/// The file chrome-use reads the guard from.
const GUARD_FILE: &str = "leave-guard.js";

/// Name the guard in `AGENT_BROWSER_INIT_SCRIPTS` on one chrome-use spawn. Applied after the
/// inherited browser-control namespace is cleared, so this is the value the child — and the
/// daemon it starts, which is what reads it — sees.
pub(crate) fn apply(cmd: &mut tokio::process::Command) {
    if let Some(path) = script() {
        cmd.env("AGENT_BROWSER_INIT_SCRIPTS", path);
    }
}

/// The guard's file, materialized once per process. `None` when the storage root is unresolved or
/// the file cannot be written: chrome-use then runs without the guard — a lost guarantee, never a
/// failed call. Only success is remembered, so a failure is retried on the next spawn and reported
/// where it starts, not on every spawn.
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
    // A new binary may ship a different guard, so an unchanged file is reused and a stale one is
    // replaced; the rename makes the swap atomic for a daemon reading the file at that moment.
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

        // A stale copy is replaced rather than reused.
        std::fs::write(&path, "an older guard").unwrap();
        assert_eq!(materialize().unwrap(), path);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), GUARD);
    }
}
