//! Per-workspace draft plans folders: a shared area outside the workspace where the admin
//! Assistant and that workspace's Manager work out upcoming features before tickets are filed.
//!
//! Each managed workspace owns one folder under the product's storage root (`plans/<workspace>`).
//! The Manager reaches it only through plans-bound tools and a synthetic workspace whose root is
//! that folder; the admin Assistant edits it with its ordinary tools. The folder is created on
//! workspace add (and reset so a re-added workspace starts empty) and removed with the workspace.

use std::path::{Path, PathBuf};

use crate::Workspace;

/// The root holding every workspace's plans folder.
#[must_use]
pub(crate) fn plans_root() -> PathBuf {
    crate::config::storage_root()
        .unwrap_or_else(|| std::env::temp_dir().join("mahbot_plans"))
        .join("plans")
}

/// The plans folder of `workspace`, or `None` when the canonical folder-name rule refuses the name.
#[must_use]
pub(crate) fn folder_path(workspace: &str) -> Option<PathBuf> {
    crate::util::folder_name::folder_name_problem(workspace)
        .is_none()
        .then(|| plans_root().join(workspace))
}

/// The plans folder of `workspace`, or an error when the canonical folder-name rule refuses the name.
fn checked_folder(workspace: &str) -> anyhow::Result<PathBuf> {
    if let Some(problem) = crate::util::folder_name::folder_name_problem(workspace) {
        anyhow::bail!("invalid workspace name for a plans folder: {workspace:?} ({problem})");
    }
    Ok(plans_root().join(workspace))
}

/// Canonicalize `path`, anchoring the missing tail on its deepest existing ancestor so a symlinked
/// storage-root base still resolves before the plans folder itself exists.
fn resolved_path(path: &Path) -> PathBuf {
    crate::util::with_block_in_place(|| {
        let mut suffix = Vec::new();
        let mut current = path;
        loop {
            if let Ok(canonical) = std::fs::canonicalize(current) {
                let mut resolved = crate::util::strip_verbatim_prefix(&canonical);
                for part in suffix.iter().rev() {
                    resolved.push(part);
                }
                return resolved;
            }
            let Some(parent) = current.parent() else {
                return path.to_path_buf();
            };
            if let Some(name) = current.file_name() {
                suffix.push(name.to_os_string());
            }
            current = parent;
        }
    })
}

/// The plans root resolved through its deepest existing ancestor, so containment holds before the
/// folder exists and across a symlinked storage-root base.
#[must_use]
pub(crate) fn canonical_root() -> PathBuf {
    resolved_path(&plans_root())
}

/// Whether a workspace at `workspace_path` would contain the plans root or lie inside it, so the
/// plans folder could not stay outside the workspace repository.
#[must_use]
pub(crate) fn overlaps_workspace(workspace_path: &Path) -> bool {
    let root = canonical_root();
    let workspace = resolved_path(workspace_path);
    workspace.starts_with(&root) || root.starts_with(&workspace)
}

/// Why `ws` has no plans folder — its path overlaps the plans root, or the canonical folder-name
/// rule refuses its name. `None` when it has one.
#[must_use]
pub(crate) fn folder_refusal(ws: &Workspace) -> Option<&'static str> {
    if overlaps_workspace(ws.as_path()) {
        return Some("it overlaps the plans root");
    }
    crate::util::folder_name::folder_name_problem(&ws.name)
}

/// The plans folder of `ws`, or `None` when [`folder_refusal`] refuses it (a legacy workspace added
/// before the add-time guard).
#[must_use]
pub(crate) fn folder_for(ws: &Workspace) -> Option<PathBuf> {
    if folder_refusal(ws).is_some() {
        return None;
    }
    folder_path(&ws.name)
}

/// Ensure the plans folder of `ws` exists, returning it — `None` when [`folder_refusal`] refuses it.
pub(crate) async fn ensure_for(ws: &Workspace) -> anyhow::Result<Option<PathBuf>> {
    if folder_for(ws).is_none() {
        return Ok(None);
    }
    ensure(&ws.name).await.map(Some)
}

/// Ensure the plans folder a plans-bound synthetic workspace points at exists.
pub(crate) async fn ensure_bound(ws: &Workspace) -> anyhow::Result<()> {
    tokio::fs::create_dir_all(ws.as_path())
        .await
        .map_err(|e| anyhow::anyhow!("failed to create {}: {e}", ws.as_path().display()))
}

/// Ensure the plans folder of `workspace` exists, returning its path.
pub(crate) async fn ensure(workspace: &str) -> anyhow::Result<PathBuf> {
    let folder = checked_folder(workspace)?;
    tokio::fs::create_dir_all(&folder)
        .await
        .map_err(|e| anyhow::anyhow!("failed to create {}: {e}", folder.display()))?;
    Ok(folder)
}

/// Reset `workspace`'s plans folder to an empty folder — used on workspace add so a re-added
/// workspace starts empty.
pub(crate) async fn reset(workspace: &str) -> anyhow::Result<()> {
    let folder = checked_folder(workspace)?;
    // Drop any stale plans search engine before replacing the folder.
    drop_engine(workspace);
    remove_folder(&folder, "reset").await?;
    tokio::fs::create_dir_all(&folder)
        .await
        .map_err(|e| anyhow::anyhow!("failed to create {}: {e}", folder.display()))
}

/// Remove `workspace`'s plans folder; a folder that is already gone is not an error.
pub(crate) async fn remove(workspace: &str) -> anyhow::Result<()> {
    let folder = checked_folder(workspace)?;
    // Drop the plans search engine before the folder so its watcher cannot hold the directory.
    drop_engine(workspace);
    remove_folder(&folder, "remove").await
}

/// Remove `folder`, treating an already absent folder as success.
async fn remove_folder(folder: &Path, action: &str) -> anyhow::Result<()> {
    match tokio::fs::remove_dir_all(folder).await {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(anyhow::anyhow!(
            "failed to {action} {}: {e}",
            folder.display()
        )),
    }
}

/// Drop `workspace`'s plans search engine when the registry is up.
fn drop_engine(workspace: &str) {
    if crate::workspace_index::registry_initialized() {
        crate::workspace_index::remove_engine(&engine_name(workspace));
    }
}

/// Backfill plans folders for every managed workspace; a failure is logged, never fatal.
pub async fn ensure_all() {
    let workspaces = match crate::workspace::store().list().await {
        Ok(workspaces) => workspaces,
        Err(e) => {
            tracing::warn!(error = %e, "Failed to list workspaces for plans folder backfill");
            return;
        }
    };
    for ws in workspaces {
        if ws.name.starts_with("personal:") {
            continue;
        }
        if let Some(reason) = folder_refusal(&ws) {
            tracing::warn!(
                workspace_name = %ws.name,
                reason,
                "Skipping plans folder for the workspace"
            );
            continue;
        }
        if let Err(e) = ensure(&ws.name).await {
            tracing::warn!(
                workspace_name = %ws.name,
                error = %e,
                "Failed to ensure plans folder"
            );
        }
    }
}

/// The search-engine key of a workspace's plans folder. A colon cannot occur in a managed
/// workspace name, so this can never collide with the project engine key.
#[must_use]
pub(crate) fn engine_name(workspace: &str) -> String {
    format!("plans:{workspace}")
}

/// The synthetic workspace rooted at `ws`'s plans folder, bound to the plans search engine.
#[must_use]
pub(crate) fn workspace(ws: &Workspace) -> Option<Workspace> {
    let folder = folder_for(ws)?;
    Some(Workspace::ephemeral_run(&engine_name(&ws.name), &folder))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_name(prefix: &str) -> String {
        format!("{prefix}_{}", crate::generate_id())
    }

    #[test]
    fn folder_path_rejects_unsafe_names() {
        let root = plans_root();
        assert_eq!(
            folder_path("project_one"),
            Some(root.join("project_one")),
            "a safe name maps to its folder under the plans root"
        );
        for bad in ["", "..", "a/b", "bad\0name", "con", "NUL", "trailing."] {
            assert!(
                folder_path(bad).is_none(),
                "{bad:?} must not name a plans folder"
            );
        }
    }

    #[test]
    fn engine_name_is_colon_prefixed_and_workspace_uses_the_plans_root() {
        let name = unique_name("plans_ws");
        assert_eq!(engine_name(&name), format!("plans:{name}"));
        let ws = crate::workspace::test_ws_named("/somewhere/else", &name);
        let plans_ws = workspace(&ws).expect("safe workspace name has a plans workspace");
        assert_eq!(plans_ws.name, engine_name(&name));
        assert_eq!(
            std::path::Path::new(&plans_ws.path),
            folder_path(&name).expect("safe name").as_path()
        );
    }

    #[test]
    fn workspace_refuses_a_workspace_overlapping_the_plans_root() {
        let root = plans_root();
        let enclosing = root.parent().expect("plans root has a parent");
        let ws = crate::workspace::test_ws_named(&enclosing.to_string_lossy(), "overlap_ws");
        assert!(workspace(&ws).is_none());
    }

    #[cfg(unix)]
    #[test]
    fn resolved_path_follows_a_symlinked_base_before_the_tail_exists() {
        let dir = tempfile::TempDir::new().unwrap();
        let link = dir.path().join("link");
        std::os::unix::fs::symlink(dir.path(), &link).unwrap();
        let resolved = resolved_path(&link.join("missing/plans"));
        assert_eq!(
            resolved,
            crate::stored_workspace_path(dir.path()).join("missing/plans")
        );
    }
}
