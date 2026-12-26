//! The optional `workspace` argument of `agents send`: a holder that declares it can point work at
//! a chosen folder instead of its own workspace.
//!
//! Resolution is exact and every refusal is explicit — a workspace that resolves to nothing usable
//! never falls back to the caller's own workspace. A value is either a managed workspace named
//! exactly (case-sensitively), a `personal:<user>` key, or an absolute existing directory.
//!
//! A managed workspace is entered from outside its pipeline only through its Manager: a caller that
//! works inside one (a stage-slot or a role staffed there) may name it, or a directory inside it,
//! through `allow_managed`. The filesystem root and the product's own data directory are refused.
//! Guardrails, not a security boundary — the shell is unchanged.

use crate::Workspace;
use anyhow::{Context as _, Result};
use sha2::{Digest as _, Sha256};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum DelegationKind {
    /// The read-only analyst round.
    Analyze,
    /// A worker dispatch.
    Worker,
}

fn managed_at(managed: &[Workspace], dir: &Path) -> Option<Workspace> {
    managed.iter().find(|ws| dir == ws.as_path()).cloned()
}

/// Whether `allowed` may enter the managed workspace `managed_name`: only when that managed
/// workspace is the allowed one itself.
fn within_allowed(allowed: Option<&Workspace>, managed_name: &str) -> bool {
    allowed.is_some_and(|allowed| allowed.name == managed_name)
}

/// The managed workspace containing `path`, deepest first: a managed workspace nested inside
/// another is still its own.
fn containing_managed<'a>(managed: &'a [Workspace], path: &Path) -> Option<&'a Workspace> {
    let path = crate::stored_workspace_path(path);
    managed
        .iter()
        .filter(|ws| {
            let root = crate::stored_workspace_path(ws.as_path());
            path == root || crate::util::is_within(&path, &root)
        })
        .max_by_key(|ws| crate::stored_workspace_path(ws.as_path()).as_os_str().len())
}

/// Written once so every refusal reads the same.
struct Refusal {
    subject: String,
    /// The reason as it reads after the subject or folder: `is the filesystem root`.
    why: String,
    hint: &'static str,
}

impl Refusal {
    fn into_error(self) -> anyhow::Error {
        anyhow::anyhow!("usage: {} {} — hint: {}", self.subject, self.why, self.hint)
    }
}

/// The managed workspace `raw` names, by its exact name or by the directory that is it.
pub(crate) async fn resolve_managed_workspace(raw: &str) -> Result<Workspace> {
    let raw = raw.trim();
    if !raw.is_empty() {
        let expanded = crate::util::expand_tilde(raw);
        if expanded.is_absolute() {
            let dir = canonical_dir(raw, &expanded)?;
            if let Some(ws) = managed_at(&stored_workspaces().await?, &dir) {
                return Ok(ws);
            }
        } else if let Some(ws) = crate::workspace::get_by_name(raw).await? {
            return Ok(ws);
        }
    }
    Err(refuse_not_managed(raw))
}

fn refuse_not_managed(raw: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "usage: workspace \"{raw}\" is not a managed workspace — hint: pass a managed workspace's \
         name or its own folder; personal workspaces have no Manager"
    )
}

pub(crate) async fn resolve(
    kind: DelegationKind,
    raw: &str,
    allow_managed: Option<&Workspace>,
) -> Result<Option<Workspace>> {
    let raw = raw.trim();
    if raw.is_empty() {
        return Ok(None);
    }
    resolve_place(kind, raw, allow_managed).await.map(Some)
}

async fn resolve_place(
    kind: DelegationKind,
    raw: &str,
    allow_managed: Option<&Workspace>,
) -> Result<Workspace> {
    let expanded = crate::util::expand_tilde(raw);
    if !expanded.is_absolute() {
        let Some(ws) = crate::workspace::get_by_name(raw).await? else {
            return Err(refuse_unresolvable(kind, raw));
        };
        if within_allowed(allow_managed, &ws.name) {
            return Ok(ws);
        }
        return Err(refuse_managed_workspace(raw, &ws.name).into_error());
    }

    let dir = canonical_dir(raw, &expanded)?;
    let managed = stored_workspaces().await?;
    if let Some(ws) = managed_at(&managed, &dir) {
        if within_allowed(allow_managed, &ws.name) {
            return Ok(ws);
        }
        return Err(refuse_managed_workspace(raw, &ws.name).into_error());
    }
    if let Some(ws) = containing_managed(&managed, &dir) {
        if within_allowed(allow_managed, &ws.name) {
            return Ok(dir_workspace(&dir));
        }
        return Err(refuse_inside(raw, &ws.name).into_error());
    }
    if let Some(root) = data_dir(&dir) {
        return Err(refuse_data_dir(raw, &root).into_error());
    }
    Ok(dir_workspace(&dir))
}

async fn stored_workspaces() -> Result<Vec<Workspace>> {
    crate::workspace::store()
        .list()
        .await
        .context("list managed workspaces")
}

fn canonical_dir(raw: &str, expanded: &Path) -> Result<PathBuf> {
    let (exists, is_dir) = path_state(expanded);
    if !exists {
        return Err(refuse_missing(raw).into_error());
    }
    if !is_dir {
        return Err(refuse_not_a_directory(raw).into_error());
    }
    let canonical = crate::stored_workspace_path(expanded);
    if canonical.parent().is_none() {
        return Err(refuse_root(raw).into_error());
    }
    Ok(canonical)
}

fn path_state(path: &Path) -> (bool, bool) {
    crate::util::with_block_in_place(|| (path.exists(), path.is_dir()))
}

fn refuse_missing(raw: &str) -> Refusal {
    Refusal {
        subject: format!("workspace path \"{raw}\""),
        why: "does not exist".to_string(),
        hint: "pass an absolute path to an existing directory",
    }
}

fn refuse_not_a_directory(raw: &str) -> Refusal {
    Refusal {
        subject: format!("workspace path \"{raw}\""),
        why: "is a file, not a directory".to_string(),
        hint: "pass an absolute path to a directory",
    }
}

fn refuse_root(raw: &str) -> Refusal {
    Refusal {
        subject: format!("workspace \"{raw}\""),
        why: "is the filesystem root".to_string(),
        hint: "pass a project directory instead",
    }
}

/// The product's own data directory when `dir` lies inside it OUTSIDE the personal workspaces — the
/// `userspaces` container itself is not a legitimate place. The storage root is derived as the
/// personal root's parent, so the rule lives in one place ([`crate::users::userspaces_root`]).
fn data_dir(dir: &Path) -> Option<PathBuf> {
    let personal = crate::stored_workspace_path(&crate::users::userspaces_root());
    let root = crate::stored_workspace_path(personal.parent()?);
    if dir != personal && crate::util::is_within(dir, &personal) {
        return None;
    }
    crate::util::is_within(dir, &root).then_some(root)
}

/// The prefix of a synthetic directory workspace, impossible in a managed workspace name.
const DIR_WORKSPACE_PREFIX: &str = "dir-";

/// `dir-<basename>-<hash of the canonical path>`. The embedded `-` is impossible in a managed
/// workspace name (`validate_name` allows only letters and underscores), so a name-keyed surface —
/// the search index above all — can never hand this directory a managed workspace's state; the path
/// hash keeps two directories apart. Deterministic, so a resumed round re-derives the same
/// identity, and the short key is only an in-memory identity, never a durable launch address.
fn dir_workspace(canonical: &Path) -> Workspace {
    let digest = Sha256::digest(canonical.to_string_lossy().as_bytes());
    let hash = crate::util::hex_string(&digest[..6]);
    let base: String = canonical
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
        .take(32)
        .collect();
    let base = if base.is_empty() { "dir" } else { &base };
    Workspace::ephemeral_run(&format!("{DIR_WORKSPACE_PREFIX}{base}-{hash}"), canonical)
}

fn refuse_unresolvable(kind: DelegationKind, raw: &str) -> anyhow::Error {
    match kind {
        DelegationKind::Analyze => anyhow::anyhow!(
            "usage: workspace \"{raw}\" is not a managed workspace and is not an absolute path — \
             hint: pass the exact name of a managed workspace, or an absolute path to an \
             existing directory"
        ),
        DelegationKind::Worker => anyhow::anyhow!(
            "usage: workspace \"{raw}\" is not an absolute path — hint: this tool only runs in a \
             directory outside the managed workspaces (a managed workspace name never works \
             here); pass an absolute path to an existing directory"
        ),
    }
}

pub(crate) const THROUGH_THE_BOARD: &str = "work in a managed workspace goes through that workspace's board \
     and its Manager, never through this tool; pass an absolute path to a directory outside the \
     managed workspaces";

fn refuse_managed_workspace(raw: &str, workspace: &str) -> Refusal {
    Refusal {
        subject: format!("workspace \"{raw}\""),
        why: format!("is the managed workspace \"{workspace}\""),
        hint: THROUGH_THE_BOARD,
    }
}

fn refuse_inside(raw: &str, workspace: &str) -> Refusal {
    Refusal {
        subject: format!("workspace path \"{raw}\""),
        why: format!("is inside the managed workspace \"{workspace}\""),
        hint: THROUGH_THE_BOARD,
    }
}

fn refuse_data_dir(raw: &str, root: &Path) -> Refusal {
    Refusal {
        subject: format!("workspace path \"{raw}\""),
        why: format!("is inside MahBot's own data directory ({})", root.display()),
        hint: "pass a project directory instead; a personal workspace directory is allowed",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::test::{create_test_workspace, init_test_stores, test_root};

    fn canon(path: &Path) -> PathBuf {
        crate::util::strip_verbatim_prefix(&std::fs::canonicalize(path).unwrap())
    }

    async fn add_managed_workspace(dir: &Path, name: &str) -> String {
        let stored = format!("{}{}", dir.display(), std::path::MAIN_SEPARATOR);
        create_test_workspace(&stored, name).await;
        stored
    }

    #[tokio::test]
    async fn unresolvable_places_are_each_refused_clearly() {
        init_test_stores().await;
        let dir = tempfile::tempdir().unwrap();
        let canonical = canon(dir.path());

        let not_managed = resolve(DelegationKind::Analyze, "no_such_ws", None)
            .await
            .expect_err("a name that is not a managed workspace")
            .to_string();
        assert!(not_managed.starts_with("usage:"), "{not_managed}");
        assert!(
            not_managed.contains("not a managed workspace"),
            "{not_managed}"
        );

        let worker_not_managed = resolve(DelegationKind::Worker, "no_such_ws", None)
            .await
            .expect_err("a workspace name that is not managed, for the worker")
            .to_string();
        assert!(
            worker_not_managed.starts_with("usage:"),
            "{worker_not_managed}"
        );
        assert!(
            worker_not_managed.contains("never works here"),
            "{worker_not_managed}"
        );
        assert!(
            !worker_not_managed.contains("not a managed workspace"),
            "the worker's hint must not offer the managed-name form: {worker_not_managed}"
        );

        let relative = resolve(DelegationKind::Analyze, "sub/dir", None)
            .await
            .expect_err("relative value")
            .to_string();
        assert!(relative.starts_with("usage:"), "{relative}");
        assert!(relative.contains("not an absolute path"), "{relative}");

        let missing_path = canonical.join("does-not-exist");
        let missing = resolve(DelegationKind::Worker, missing_path.to_str().unwrap(), None)
            .await
            .expect_err("missing absolute path")
            .to_string();
        assert_eq!(
            missing,
            format!(
                "usage: workspace path \"{}\" does not exist — hint: pass an absolute path to an \
                 existing directory",
                missing_path.display()
            ),
            "the caller's own refusal names the folder once"
        );

        let file = canonical.join("a-file.txt");
        std::fs::write(&file, "x").unwrap();
        let file_err = resolve(DelegationKind::Worker, file.to_str().unwrap(), None)
            .await
            .expect_err("a file workspace")
            .to_string();
        assert_eq!(
            file_err,
            format!(
                "usage: workspace path \"{}\" is a file, not a directory — hint: pass an absolute path \
                 to a directory",
                file.display()
            ),
            "and neither does this one"
        );

        let unknown = resolve(DelegationKind::Analyze, "5", None)
            .await
            .expect_err("an unresolvable value")
            .to_string();
        assert!(unknown.starts_with("usage:"), "{unknown}");
    }

    #[tokio::test]
    async fn worker_refuses_the_data_directory_but_allows_personal_workspaces() {
        init_test_stores().await;
        let probe = test_root().join("data-probe-dir");
        std::fs::create_dir_all(&probe).unwrap();
        let err = resolve(DelegationKind::Worker, probe.to_str().unwrap(), None)
            .await
            .expect_err("the data directory is refused for the worker")
            .to_string();
        assert!(err.starts_with("usage:"), "{err}");
        assert!(err.contains("data directory"), "{err}");

        let container = test_root().join("userspaces");
        std::fs::create_dir_all(&container).unwrap();
        let err = resolve(DelegationKind::Worker, container.to_str().unwrap(), None)
            .await
            .expect_err("the userspaces container itself is refused for the worker")
            .to_string();
        assert!(err.starts_with("usage:"), "{err}");
        assert!(err.contains("data directory"), "{err}");

        let personal = test_root().join("userspaces").join("delegation-probe");
        std::fs::create_dir_all(&personal).unwrap();
        let ws = resolve(DelegationKind::Worker, personal.to_str().unwrap(), None)
            .await
            .expect("a personal workspace directory is allowed")
            .expect("a target is present");
        assert!(ws.name.starts_with("dir-"), "got {}", ws.name);
    }

    #[tokio::test]
    async fn managed_workspace_subdirectories_follow_the_containment_rule() {
        init_test_stores().await;
        let project = tempfile::tempdir().unwrap();
        let canonical = canon(project.path());
        let stored = add_managed_workspace(&canonical, "ws_subdir_containment").await;
        let allowed = crate::workspace::get_by_name("ws_subdir_containment")
            .await
            .unwrap()
            .expect("the managed workspace is stored");
        let other_dir = tempfile::tempdir().unwrap();
        let other_canonical = canon(other_dir.path());
        add_managed_workspace(&other_canonical, "ws_subdir_other").await;
        let other_nested = other_canonical.join("inner");
        std::fs::create_dir(&other_nested).unwrap();
        let nested = canonical.join("inner");
        std::fs::create_dir(&nested).unwrap();
        let nested_str = nested.to_string_lossy().into_owned();
        // A managed workspace nested inside the allowed one is still its own policy, not the
        // outer workspace's.
        let child_managed = canonical.join("managed_child");
        std::fs::create_dir(&child_managed).unwrap();
        add_managed_workspace(&child_managed, "ws_subdir_nested_child").await;
        let child_nested = child_managed.join("inner");
        std::fs::create_dir(&child_nested).unwrap();

        for kind in [DelegationKind::Analyze, DelegationKind::Worker] {
            let err = resolve(kind, &stored, None)
                .await
                .expect_err("a managed workspace is refused without an allowance")
                .to_string();
            assert!(err.contains("is the managed workspace"), "{kind:?}: {err}");
            assert!(err.contains("Manager"), "{kind:?}: {err}");

            let err = resolve(kind, &nested_str, None)
                .await
                .expect_err("a directory inside a managed workspace is refused")
                .to_string();
            assert!(
                err.contains("is inside the managed workspace \"ws_subdir_containment\""),
                "{kind:?}: {err}"
            );

            let named = resolve(kind, "ws_subdir_containment", Some(&allowed))
                .await
                .expect("a pipeline stage may name its own managed workspace")
                .expect("a workspace is present");
            assert_eq!(named.name, allowed.name, "{kind:?}");

            let inside = resolve(kind, &nested_str, Some(&allowed))
                .await
                .expect("a pipeline stage may work in a directory inside its own workspace")
                .expect("a workspace is present");
            assert!(inside.name.starts_with("dir-"), "{kind:?}: {}", inside.name);
            assert_eq!(inside.path, nested_str, "{kind:?}");

            let err = resolve(kind, &other_nested.to_string_lossy(), Some(&allowed))
                .await
                .expect_err("another managed workspace's directory stays refused")
                .to_string();
            assert!(err.contains("ws_subdir_other"), "{kind:?}: {err}");

            let err = resolve(kind, &child_nested.to_string_lossy(), Some(&allowed))
                .await
                .expect_err("a managed workspace nested inside the allowed one stays refused")
                .to_string();
            assert!(err.contains("ws_subdir_nested_child"), "{kind:?}: {err}");
        }
    }
}
