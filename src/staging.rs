//! The staging root: where a surface puts the files one inbound message owns, and the only place
//! the product may read, copy and delete on that message's behalf.
//!
//! Neutral by design — the root is named for the product, not for a transport. A channel that
//! receives attachments writes them under [`root`]`/`[`dir_name`]` and records that directory name
//! in [`crate::channels::ChannelMessage::attachment_dirs`]; everything that later touches those
//! files — enrichment, the desktop composer, the temp sweeper — refuses any path outside the
//! directory it was told about, so one message's media is never another's to read.
//!
//! The root sits inside the temp root the daemon pins, and the product's own temp sweep reclaims
//! what a crash leaves behind.

use std::path::{Path, PathBuf};
use std::time::Duration;

/// The staging root's own name below the temp root.
pub const ROOT_DIR: &str = "mahbot_files";

/// The staging root's name before it was named for the product.
const LEGACY_ROOT_DIR: &str = "mahbot_telegram_files";

/// How long a pre-rename staging entry has to have gone untouched to count as abandoned. The temp
/// root is shared by every instance on the machine, so another instance's live entry looks exactly
/// like a leftover — age is the only thing that tells them apart, and a message's files are read
/// within the run that owns them, whose longest bound is the round timeout.
const LEGACY_ENTRY_MAX_AGE: Duration = Duration::from_hours(24);

/// The staging root. Under `cfg(test)` it resolves below the process-level test root: a test
/// process can inherit the daemon's pinned `TMPDIR`, and a fixture must never touch a live
/// daemon's directory.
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
/// temp root is pinned: the old name is not one anything reads, so leaving it is leaving media in
/// the temp root for ever — but the temp root is shared, so only what is provably abandoned goes.
pub fn remove_legacy_root() {
    reclaim_legacy_root(&legacy_root(), LEGACY_ENTRY_MAX_AGE);
}

fn legacy_root() -> PathBuf {
    root().with_file_name(LEGACY_ROOT_DIR)
}

/// Remove every entry of `legacy` that nothing has touched for `max_age`, then the directory itself
/// when nothing is left in it.
fn reclaim_legacy_root(legacy: &Path, max_age: Duration) {
    let Ok(entries) = std::fs::read_dir(legacy) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !abandoned(&path, max_age) {
            continue;
        }
        // A link is removed as the link it is, never followed into a tree that is not ours.
        let is_dir = path.symlink_metadata().is_ok_and(|meta| meta.is_dir());
        let _ = if is_dir {
            std::fs::remove_dir_all(&path)
        } else {
            std::fs::remove_file(&path)
        };
    }
    // Succeeds only when every entry was reclaimed: a live instance's entry keeps the root too.
    let _ = std::fs::remove_dir(legacy);
}

/// Whether nothing at or below `path` has been modified within `max_age` — a directory counts only
/// when it and everything it holds are, so one live file keeps the directory it sits in.
///
/// `symlink_metadata`: a link is a leaf, never a tree to walk, so a self-referential one cannot make
/// this recurse for ever.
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

/// The name of the directory holding one message's attachments: unique per message, so containment
/// can compare against the name the producer created.
#[must_use]
pub fn dir_name(scope: &str, id: i64) -> String {
    format!("msg_{scope}_{id}")
}

/// The only shape [`dir_name`] generates. [`crate::channels::ChannelMessage::attachment_dirs`] is a
/// public field, and an empty or relative name would make a removal target the shared root instead
/// of a directory inside it.
#[must_use]
pub fn is_dir_name(name: &str) -> bool {
    !name.is_empty() && name != "." && name != ".." && !name.contains(std::path::is_separator)
}

/// The staging root as the filesystem resolves it, or `None` when it does not exist (then nothing
/// can be in scope).
pub async fn canonical_root() -> Option<PathBuf> {
    tokio::fs::canonicalize(root()).await.ok()
}

/// Whether `path` is a file inside one of `dirs` below the staging root.
///
/// The containment predicate for reading, copying and deleting: it demands the exact owning
/// directory, so another message's attachment, or a hand-typed `[FILE:/etc/passwd]`, is inert text
/// that is never read, copied or deleted.
pub async fn is_staged(path: &Path, dirs: &[String]) -> bool {
    if dirs.is_empty() {
        return false;
    }
    let Some(root) = canonical_root().await else {
        return false;
    };
    // A path that exists must canonicalize inside the root on its own; the parent fallback applies
    // ONLY to a path that is not there at all (an attachment deleted before enrichment, in the
    // per-message directory the download created for it). A symlink planted in a per-message
    // directory but pointing outside the root exists, so the fallback never rescues it and the
    // marker is left inert.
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
    // Exact match: a prefix comparison would also accept a sibling directory of the same message.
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

    /// The temp root is shared by every instance on the machine, so a pre-rename entry a running
    /// instance still owns looks exactly like a leftover: only an entry nothing has touched for the
    /// full age goes, and the root itself goes only once nothing is left in it.
    #[test]
    fn a_legacy_entry_is_reclaimed_only_once_it_is_old() {
        let legacy = legacy_root();
        let _ = std::fs::remove_dir_all(&legacy);
        let owned = legacy.join("msg_telegram_1");
        std::fs::create_dir_all(&owned).expect("a legacy entry");
        std::fs::write(owned.join("photo.jpg"), b"x").expect("its file");

        reclaim_legacy_root(&legacy, Duration::from_hours(1));
        assert!(
            owned.join("photo.jpg").is_file(),
            "a fresh entry may belong to an instance that is still running"
        );

        reclaim_legacy_root(&legacy, Duration::ZERO);
        assert!(
            !legacy.exists(),
            "an abandoned entry is reclaimed, and the empty root with it"
        );
    }

    /// A link inside the legacy tree is a leaf, never a tree to walk: a link pointing back at the
    /// root would otherwise be followed into itself at boot. It is reclaimed as the link it is.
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
