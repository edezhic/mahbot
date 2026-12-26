//! Per-run temp folders: a deep-research run's scratch folder, its path and its removal.
//!
//! A run's folder lives under `<temp_dir()>/mahbot-research/{conversation_id}`, inside the
//! readonly-shell's allowed temp roots. Only folders under that base are ever removed.

use std::path::{Component, Path, PathBuf};

/// The base directory holding all per-run folders, under the daemon's temp dir.
#[must_use]
pub(crate) fn base_dir() -> PathBuf {
    std::env::temp_dir().join("mahbot-research")
}

/// The per-run folder for the run conversation `run_id`.
#[must_use]
pub(crate) fn run_root_path(run_id: &str) -> PathBuf {
    base_dir().join(run_id)
}

/// Whether `path` is a direct child of `base`: one normal component below it, so a `..` escape
/// (`<base>/..`) or a nested path is refused.
fn is_direct_child(path: &Path, base: &Path) -> bool {
    let Ok(relative) = path.strip_prefix(base) else {
        return false;
    };
    let mut components = relative.components();
    matches!(components.next(), Some(Component::Normal(_))) && components.next().is_none()
}

/// Remove a finished run's folder, after the cleanup that reads its command dump has settled.
/// Anything outside the research base is never touched: the folder must be a direct child of the
/// base.
pub(crate) async fn free_run_folder(folder: &str) {
    let path = Path::new(folder);
    if !is_direct_child(path, &base_dir()) {
        return;
    }
    if let Err(e) = tokio::fs::remove_dir_all(path).await
        && e.kind() != std::io::ErrorKind::NotFound
    {
        tracing::warn!(folder = %folder, error = %e, "Failed to remove a run folder");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_direct_child_of_the_base_is_a_run_folder() {
        let base = Path::new("/tmp/mahbot-research");
        assert!(is_direct_child(
            Path::new("/tmp/mahbot-research/run-1"),
            base
        ));
        assert!(!is_direct_child(Path::new("/tmp/mahbot-research/.."), base));
        assert!(!is_direct_child(
            Path::new("/tmp/mahbot-research/run-1/.."),
            base
        ));
        assert!(!is_direct_child(Path::new("/tmp/mahbot-research"), base));
        assert!(!is_direct_child(Path::new("/tmp/other/run-1"), base));
        assert!(!is_direct_child(
            Path::new("/tmp/mahbot-research/run-1/sub"),
            base
        ));
    }
}
