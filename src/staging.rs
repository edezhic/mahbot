//! The staging root: the files one inbound message owns, and the only place they may be read,
//! copied or deleted. A channel writes them under `root`/`dir_name`, records that directory name in
//! [`crate::channels::ChannelMessage::attachment_dirs`], and every consumer refuses a path outside
//! it. The root sits in the temp root the daemon pins, and the product's own temp sweep reclaims
//! what a crash leaves behind.

use std::path::{Path, PathBuf};

/// The staging root's name below the temp root.
pub const ROOT_DIR: &str = "mahbot_files";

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

/// Create one message's attachment directory under the staging root, answering its path and the
/// directory name a message records in `attachment_dirs`.
pub async fn create_dir(scope: &str) -> std::io::Result<(PathBuf, String)> {
    let root = root();
    tokio::fs::create_dir_all(&root).await?;
    let base = dir_name(
        scope,
        i64::try_from(crate::util::unix_millis()).unwrap_or(i64::MAX),
    );
    let dir = crate::util::create_unique_dir(&root, &base).await?;
    let name = dir
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or(base.as_str())
        .to_string();
    Ok((dir, name))
}

/// The staging root as the filesystem resolves it; `None` when absent.
pub async fn canonical_root() -> Option<PathBuf> {
    tokio::fs::canonicalize(root()).await.ok()
}

/// The staging directory `path` sits in, when its parent names one.
#[must_use]
pub fn dir_name_of(path: &Path) -> Option<String> {
    path.parent()
        .and_then(Path::file_name)
        .and_then(std::ffi::OsStr::to_str)
        .filter(|dir| is_dir_name(dir))
        .map(str::to_string)
}

/// Delete a staged upload's file and its now-empty staging directory. A path outside the staging
/// root is left alone; returns whether the staged file is gone.
pub async fn remove_upload(path: &Path) -> bool {
    let Some(dir) = dir_name_of(path) else {
        return false;
    };
    if !is_staged(path, std::slice::from_ref(&dir)).await {
        return false;
    }
    match tokio::fs::remove_file(path).await {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(_) => return false,
    }
    let _ = tokio::fs::remove_dir(root().join(dir)).await;
    true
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

    #[tokio::test]
    async fn remove_upload_leaves_a_workspace_file_alone() {
        let dir = crate::util::test::test_root().join(format!("ws_{}", crate::generate_id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("report.txt");
        std::fs::write(&file, b"keep").unwrap();
        assert!(!remove_upload(&file).await);
        assert!(file.exists());
    }
}
