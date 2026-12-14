//! The staging root: the files one inbound message owns, and the only place they may be read,
//! copied or deleted. A channel writes them under `root`/`dir_name`, records that directory name in
//! [`crate::channels::ChannelMessage::attachment_dirs`], and every consumer refuses a path outside
//! it. The root sits in the temp root the daemon pins, and the product's own temp sweep reclaims
//! what a crash leaves behind.

use std::path::{Path, PathBuf};
use std::time::Duration;

/// The staging root's name below the temp root.
pub const ROOT_DIR: &str = "mahbot_files";

/// The staging root's name before the rename.
const LEGACY_ROOT_DIR: &str = "mahbot_telegram_files";

/// Age at which a pre-rename staging entry counts as abandoned. The temp root is shared by every
/// instance on the machine, so another instance's live entry looks exactly like a leftover — age is
/// the only thing that tells them apart, and a message's files are read within the run that owns
/// them, whose longest bound is the round timeout.
const LEGACY_ENTRY_MAX_AGE: Duration = Duration::from_hours(24);

/// The staging root; `cfg(test)` resolves below the test root, never a live daemon's dir.
#[must_use]
pub fn root() -> PathBuf {
    #[cfg(test)]
    {
        crate::util::test::test_root().join(ROOT_DIR)
    }
    #[cfg(not(test))]
    {
        std::env::temp_dir().join(ROOT_DIR)
    }
}

/// Reclaim the pre-rename staging root a previous build left behind. Called once at boot, after the
/// temp root is pinned: the old name is read by nothing, so leaving it would keep media there for
/// ever — but the root is shared, so only what is provably abandoned goes.
pub fn remove_legacy_root() {
    reclaim_legacy_root(&legacy_root(), LEGACY_ENTRY_MAX_AGE);
}

fn legacy_root() -> PathBuf {
    root().with_file_name(LEGACY_ROOT_DIR)
}

/// Remove every entry of `legacy` untouched for `max_age`, then the directory itself.
fn reclaim_legacy_root(legacy: &Path, max_age: Duration) {
    let Ok(entries) = std::fs::read_dir(legacy) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !abandoned(&path, max_age) {
            continue;
        }
        // A link is removed as the link it is, never followed.
        let is_dir = path.symlink_metadata().is_ok_and(|meta| meta.is_dir());
        let _ = if is_dir {
            std::fs::remove_dir_all(&path)
        } else {
            std::fs::remove_file(&path)
        };
    }
    // Succeeds only when every entry was reclaimed: a live entry keeps the root.
    let _ = std::fs::remove_dir(legacy);
}

/// Whether nothing at or below `path` was modified within `max_age`.
///
/// `symlink_metadata`: a link is a leaf, never a tree to walk.
fn abandoned(path: &Path, max_age: Duration) -> bool {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return false;
    };
    let untouched = meta
        .modified()
        .is_ok_and(|at| at.elapsed().is_ok_and(|age| age >= max_age));
    untouched
        && (!meta.is_dir()
            || std::fs::read_dir(path).is_ok_and(|entries| {
                entries
                    .flatten()
                    .all(|entry| abandoned(&entry.path(), max_age))
            }))
}

/// One message's attachment directory name, unique per message.
#[must_use]
pub fn dir_name(scope: &str, id: i64) -> String {
    format!("msg_{scope}_{id}")
}

/// The only shape [`dir_name`] generates; `attachment_dirs` is a public field, and a relative name
/// would target the shared root.
#[must_use]
pub fn is_dir_name(name: &str) -> bool {
    !name.is_empty() && name != "." && name != ".." && !name.contains(std::path::is_separator)
}

/// The staging root as the filesystem resolves it; `None` when absent.
pub async fn canonical_root() -> Option<PathBuf> {
    tokio::fs::canonicalize(root()).await.ok()
}

/// Whether `path` is a file inside one of `dirs` below the staging root.
///
/// The containment predicate for reading, copying and deleting: it demands the exact owning
/// directory, so a hand-typed `[FILE:/etc/passwd]` stays inert.
pub async fn is_staged(path: &Path, dirs: &[String]) -> bool {
    if dirs.is_empty() {
        return false;
    }
    let Some(root) = canonical_root().await else {
        return false;
    };
    // The parent fallback covers ONLY a path that is not there at all, so a symlink pointing
    // outside the root is never rescued.
    let candidate = match tokio::fs::canonicalize(path).await {
        Ok(canonical) => canonical,
        Err(_) => match path.parent() {
            Some(parent) => match tokio::fs::canonicalize(parent).await {
                Ok(canonical) => canonical,
                Err(_) => return false,
            },
            None => return false,
        },
    };
    let Ok(relative) = candidate.strip_prefix(&root) else {
        return false;
    };
    // Exact match: a prefix comparison would accept a sibling directory too.
    relative
        .components()
        .next()
        .and_then(|component| component.as_os_str().to_str())
        .is_some_and(|dir| dirs.iter().any(|staged| staged == dir))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_directory_name_never_escapes_the_root() {
        assert!(is_dir_name("msg_1_2"));
        assert!(!is_dir_name(""));
        assert!(!is_dir_name("."));
        assert!(!is_dir_name(".."));
        assert!(!is_dir_name("a/b"));
    }

    /// A link inside the legacy tree is a leaf, never a tree to walk: one pointing back at the root
    /// would otherwise be followed into itself.
    #[cfg(unix)]
    #[test]
    fn a_link_inside_the_legacy_root_is_reclaimed_as_a_link() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let legacy = dir.path().join(LEGACY_ROOT_DIR);
        std::fs::create_dir_all(&legacy).expect("the legacy root");
        let link = legacy.join("loop");
        std::os::unix::fs::symlink(&legacy, &link).expect("a link back at the root");

        reclaim_legacy_root(&legacy, Duration::ZERO);
        assert!(!legacy.exists(), "the link is removed, never followed");
    }
}
