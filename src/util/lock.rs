//! Shared lock utilities for single-instance enforcement.
//!
//! [`try_flock`] locks the WHOLE file through std's [`File::try_lock`], which owns the byte range
//! and the contention mapping: that is what keeps a whole-file Windows range from overlapping
//! another handle's.
//!
//! The probes report a tri-state: "the probe could not tell" is never "no instance holds the
//! location". The lock file is created before the stores are opened, so its absence means Free.
//! The lock is released by an explicit [`File::unlock`] or, at the latest, when the last
//! handle closes (`Drop`, `process::exit`, abrupt termination), so there is no stale-lock scenario.
//! [`crate::self_update`] unlocks explicitly before spawning its replacement, since Windows
//! documents the unlock on close as slow.

use std::fs::{File, TryLockError};
use std::io;
use std::path::{Path, PathBuf};

/// The standard `mahbot.lock` path under `storage_root`.
#[must_use]
pub(crate) fn lock_file_path(storage_root: &Path) -> PathBuf {
    storage_root.join("mahbot.lock")
}

/// Non-blocking exclusive whole-file lock: `Ok(true)` acquired, `Ok(false)` held, `Err` OS error.
pub(crate) fn try_flock(file: &File) -> io::Result<bool> {
    match file.try_lock() {
        Ok(()) => Ok(true),
        Err(TryLockError::WouldBlock) => Ok(false),
        Err(TryLockError::Error(e)) => Err(e),
    }
}

/// The instance lock's verdict on a location.
pub(crate) enum InstanceLockState {
    /// Nothing holds it: a direct read-only open is safe.
    Free,
    /// An instance is running.
    Held,
    /// The probe could not tell; never treat it as [`Free`](InstanceLockState::Free).
    Unknown(io::Error),
}

/// Refusal clause for the read-only CLI paths; the consumer appends punctuation.
pub(crate) fn lock_state_unknown(root: &Path, e: &io::Error) -> String {
    format!(
        "cannot tell whether a mahbot instance holds {} ({e}); the live store was left untouched \
         instead of being opened directly",
        root.display()
    )
}

/// Probe the instance lock once: a missing lock file is [`Free`](InstanceLockState::Free), and a
/// held lock means the caller must NOT open the live stores directly but route read-only queries
/// through the debug IPC endpoint.
fn instance_lock_state(storage_root: &Path) -> InstanceLockState {
    let lock_path = lock_file_path(storage_root);
    let file = match std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&lock_path)
    {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return InstanceLockState::Free,
        Err(e) => return InstanceLockState::Unknown(e),
    };
    match try_flock(&file) {
        Ok(true) => {
            // Release explicitly rather than leave it to the close; a failed unlock only defers it.
            let _ = file.unlock();
            InstanceLockState::Free
        }
        Ok(false) => InstanceLockState::Held,
        Err(e) => InstanceLockState::Unknown(e),
    }
}

/// Re-check count/interval for [`instance_lock_state_settled`].
const LOCK_SETTLE_RECHECKS: usize = 3;
const LOCK_SETTLE_INTERVAL: std::time::Duration = std::time::Duration::from_millis(100);

/// Instance-up probe for read-only CLI fallbacks: re-probes over a short window.
///
/// [`Held`](InstanceLockState::Held) wins outright, keeping the caller from direct-opening a live
/// store during the self-update handoff. [`Free`](InstanceLockState::Free) needs the whole window
/// free; a remembered [`Unknown`](InstanceLockState::Unknown) outranks it, never downgraded.
#[must_use]
pub(crate) fn instance_lock_state_settled(storage_root: &Path) -> InstanceLockState {
    let mut unknown = None;
    for i in 0..=LOCK_SETTLE_RECHECKS {
        match instance_lock_state(storage_root) {
            InstanceLockState::Held => return InstanceLockState::Held,
            InstanceLockState::Free => {}
            InstanceLockState::Unknown(e) => unknown = Some(e),
        }
        if i < LOCK_SETTLE_RECHECKS {
            std::thread::sleep(LOCK_SETTLE_INTERVAL);
        }
    }
    unknown.map_or(InstanceLockState::Free, InstanceLockState::Unknown)
}
