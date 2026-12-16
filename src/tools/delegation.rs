//! The optional `place` argument of the dispatch and research engines behind `agents`: a holder
//! that declares it can point a round at a chosen directory instead of its own workspace.
//!
//! Resolution is exact and every refusal is explicit — a place that resolves to nothing usable
//! never falls back to the caller's own workspace. A value is either a managed workspace named
//! exactly (case-sensitively) or an absolute existing directory.
//!
//! The resolved directory becomes the round's EXECUTION workspace while its durable delivery key
//! stays the caller's own workspace name (`jobs.workspace_name`), so the result lands in the
//! conversation that asked.
//!
//! A round refuses a managed workspace and anything inside one: a managed workspace is entered from
//! outside only through its Manager. A pipeline stage's own dispatch — a worker's or a quick
//! research round's — may name the workspace it works a ticket of, or a directory inside it. It
//! also refuses the filesystem root and the product's own data directory. Guardrails, not a security
//! boundary — the shell is unchanged.
//!
//! A chain step that names no folder inherits the nearest earlier step's, with the refusals
//! addressed to that step: the folder was never written there.

use crate::Workspace;
use anyhow::{Context as _, Result, bail};
use serde_json::Value;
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

/// Who addressed a folder to the resolver; the checks are the same and only the refusal differs.
#[derive(Clone, Copy)]
pub(crate) enum Provenance<'a> {
    /// The caller named it in its own `place`.
    Named,
    /// Where the step stands (`at`) and what it runs as (`runs`), so the refusal can name it.
    Inherited { at: (usize, usize), runs: &'a str },
}

impl Provenance<'_> {
    fn inherited(self, folder: &str, why: &str) -> Option<anyhow::Error> {
        let Self::Inherited {
            at: (index, total),
            runs,
        } = self
        else {
            return None;
        };
        Some(anyhow::anyhow!(
            "usage: step {index} of {total} runs as {runs}, and the folder it would inherit \
             \"{folder}\" {why} — hint: name a folder on that step that {runs} can work in, or do \
             not chain it"
        ))
    }
}

/// Written once so the caller's voice and an inherited folder's cannot drift apart.
struct Refusal<'a> {
    folder: &'a str,
    subject: String,
    /// The reason as it reads after the subject or folder: `is the filesystem root`.
    why: String,
    hint: &'static str,
}

impl Refusal<'_> {
    fn say(self, provenance: Provenance<'_>) -> anyhow::Error {
        if let Some(refusal) = provenance.inherited(self.folder, &self.why) {
            return refusal;
        }
        anyhow::anyhow!("usage: {} {} — hint: {}", self.subject, self.why, self.hint)
    }
}

/// The managed workspace `raw` names, by its exact name or by the directory that is it.
pub(crate) async fn resolve_managed_workspace(raw: &str) -> Result<Workspace> {
    let raw = raw.trim();
    if !raw.is_empty() {
        let expanded = crate::util::expand_tilde(raw);
        if expanded.is_absolute() {
            let dir = canonical_dir(raw, &expanded, Provenance::Named)?;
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
        "usage: place \"{raw}\" is not a managed workspace — hint: pass a managed workspace's \
         name or its own folder; personal workspaces have no Manager"
    )
}

pub(crate) async fn resolve(
    kind: DelegationKind,
    args: &Value,
    allow_managed: Option<&Workspace>,
) -> Result<Option<Workspace>> {
    let raw = super::get_opt_str_strict(args, "place")?.map(str::trim);
    let Some(raw) = raw.filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    resolve_place(kind, raw, Provenance::Named, allow_managed)
        .await
        .map(Some)
}

/// A folder handed on by name becomes the directory it names first, so one folder spelled either
/// way gets one answer. It is resolved by the rule a worker's own `place` gets, and every refusal
/// names the step instead of a `place` it never wrote.
pub(crate) async fn resolve_inherited(
    address: &str,
    provenance: Provenance<'_>,
) -> Result<Workspace> {
    let Some(workspace) = crate::users::resolve_workspace(address).await? else {
        return Err(refuse_missing(address).say(provenance));
    };
    resolve_place(DelegationKind::Worker, &workspace.path, provenance, None).await
}

async fn resolve_place(
    kind: DelegationKind,
    raw: &str,
    provenance: Provenance<'_>,
    allow_managed: Option<&Workspace>,
) -> Result<Workspace> {
    let expanded = crate::util::expand_tilde(raw);
    if !expanded.is_absolute() {
        let Some(ws) = crate::workspace::get_by_name(raw).await? else {
            return Err(refuse_unresolvable(kind, raw));
        };
        if crate::launch::within_allowed(allow_managed, &ws.name) {
            return Ok(ws);
        }
        return Err(refuse_managed_workspace(raw, &ws.name).say(provenance));
    }

    let dir = canonical_dir(raw, &expanded, provenance)?;
    let managed = stored_workspaces().await?;
    if let Some(ws) = managed_at(&managed, &dir) {
        if crate::launch::within_allowed(allow_managed, &ws.name) {
            return Ok(ws);
        }
        return Err(refuse_managed_workspace(raw, &ws.name).say(provenance));
    }
    if let Some(ws) = crate::launch::containing_managed(&managed, &dir) {
        if crate::launch::within_allowed(allow_managed, &ws.name) {
            return Ok(dir_workspace(&dir));
        }
        return Err(refuse_inside(raw, &ws.name).say(provenance));
    }
    if let Some(root) = data_dir(&dir) {
        return Err(refuse_data_dir(raw, &root).say(provenance));
    }
    Ok(dir_workspace(&dir))
}

pub(crate) async fn workspace_at_dir(dir: &str) -> Result<Workspace> {
    let path = Path::new(dir);
    let (_, is_dir) = path_state(path);
    if !is_dir {
        bail!("the place directory {dir} is no longer available");
    }
    let canonical = crate::stored_workspace_path(path);
    match managed_at(&stored_workspaces().await?, &canonical) {
        Some(ws) => Ok(ws),
        None => Ok(dir_workspace(&canonical)),
    }
}

async fn stored_workspaces() -> Result<Vec<Workspace>> {
    crate::workspace::store()
        .list()
        .await
        .context("list managed workspaces")
}

fn canonical_dir(raw: &str, expanded: &Path, provenance: Provenance<'_>) -> Result<PathBuf> {
    let (exists, is_dir) = path_state(expanded);
    if !exists {
        return Err(refuse_missing(raw).say(provenance));
    }
    if !is_dir {
        return Err(refuse_not_a_directory(raw).say(provenance));
    }
    let canonical = crate::stored_workspace_path(expanded);
    if canonical.parent().is_none() {
        return Err(refuse_root(raw).say(provenance));
    }
    Ok(canonical)
}

fn path_state(path: &Path) -> (bool, bool) {
    crate::util::with_block_in_place(|| (path.exists(), path.is_dir()))
}

fn refuse_missing(raw: &str) -> Refusal<'_> {
    Refusal {
        folder: raw,
        subject: format!("place path \"{raw}\""),
        why: "does not exist".to_string(),
        hint: "pass an absolute path to an existing directory",
    }
}

fn refuse_not_a_directory(raw: &str) -> Refusal<'_> {
    Refusal {
        folder: raw,
        subject: format!("place path \"{raw}\""),
        why: "is a file, not a directory".to_string(),
        hint: "pass an absolute path to a directory",
    }
}

fn refuse_root(raw: &str) -> Refusal<'_> {
    Refusal {
        folder: raw,
        subject: format!("place \"{raw}\""),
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

/// Its lifetime is bounded by the run that served it: a one-off directory must never keep a picker
/// and a file watcher alive forever. Two rounds in one directory share a `dir-…` name, so releasing
/// early only costs a picker re-scan; a round cut by drain keeps its engine for the resume.
pub(crate) fn release_exec_engine(exec: &Workspace) {
    if !exec.name.starts_with(DIR_WORKSPACE_PREFIX)
        || !crate::workspace_index::registry_initialized()
    {
        return;
    }
    crate::workspace_index::remove_engine(&exec.name);
}

/// The synthetic name is a pure function of the canonical path, so this reaches the engine even
/// when the directory is gone. A managed workspace's engine is not touched.
pub(crate) fn release_placed_engine(dir: &str) {
    let canonical = crate::stored_workspace_path(Path::new(dir));
    release_exec_engine(&dir_workspace(&canonical));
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
            "usage: place \"{raw}\" is not a managed workspace and is not an absolute path — \
             hint: pass the exact name of a managed workspace, or an absolute path to an \
             existing directory"
        ),
        DelegationKind::Worker => anyhow::anyhow!(
            "usage: place \"{raw}\" is not an absolute path — hint: this tool only runs in a \
             directory outside the managed workspaces (a managed workspace name never works \
             here); pass an absolute path to an existing directory"
        ),
    }
}

pub(crate) const THROUGH_THE_BOARD: &str = "work in a managed workspace goes through that workspace's board \
     and its Manager, never through this tool; pass an absolute path to a directory outside the \
     managed workspaces";

fn refuse_managed_workspace<'a>(raw: &'a str, workspace: &str) -> Refusal<'a> {
    Refusal {
        folder: raw,
        subject: format!("place \"{raw}\""),
        why: format!("is the managed workspace \"{workspace}\""),
        hint: THROUGH_THE_BOARD,
    }
}

fn refuse_inside<'a>(raw: &'a str, workspace: &str) -> Refusal<'a> {
    Refusal {
        folder: raw,
        subject: format!("place path \"{raw}\""),
        why: format!("is inside the managed workspace \"{workspace}\""),
        hint: THROUGH_THE_BOARD,
    }
}

fn refuse_data_dir<'a>(raw: &'a str, root: &Path) -> Refusal<'a> {
    Refusal {
        folder: raw,
        subject: format!("place path \"{raw}\""),
        why: format!("is inside MahBot's own data directory ({})", root.display()),
        hint: "pass a project directory instead; a personal workspace directory is allowed",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::test::{create_test_workspace, init_management_test_stores, test_root};
    use serde_json::json;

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
        init_management_test_stores().await;
        let dir = tempfile::tempdir().unwrap();
        let canonical = canon(dir.path());

        let not_managed = resolve(
            DelegationKind::Analyze,
            &json!({ "place": "no_such_ws" }),
            None,
        )
        .await
        .expect_err("a name that is not a managed workspace")
        .to_string();
        assert!(not_managed.starts_with("usage:"), "{not_managed}");
        assert!(
            not_managed.contains("not a managed workspace"),
            "{not_managed}"
        );

        let worker_not_managed = resolve(
            DelegationKind::Worker,
            &json!({ "place": "no_such_ws" }),
            None,
        )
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

        let relative = resolve(
            DelegationKind::Analyze,
            &json!({ "place": "sub/dir" }),
            None,
        )
        .await
        .expect_err("relative value")
        .to_string();
        assert!(relative.starts_with("usage:"), "{relative}");
        assert!(relative.contains("not an absolute path"), "{relative}");

        let missing_path = canonical.join("does-not-exist");
        let missing = resolve(
            DelegationKind::Worker,
            &json!({ "place": missing_path.to_str().unwrap() }),
            None,
        )
        .await
        .expect_err("missing absolute path")
        .to_string();
        assert_eq!(
            missing,
            format!(
                "usage: place path \"{}\" does not exist — hint: pass an absolute path to an \
                 existing directory",
                missing_path.display()
            ),
            "the caller's own refusal names the folder once"
        );

        let file = canonical.join("a-file.txt");
        std::fs::write(&file, "x").unwrap();
        let file_err = resolve(
            DelegationKind::Worker,
            &json!({ "place": file.to_str().unwrap() }),
            None,
        )
        .await
        .expect_err("a file place")
        .to_string();
        assert_eq!(
            file_err,
            format!(
                "usage: place path \"{}\" is a file, not a directory — hint: pass an absolute path \
                 to a directory",
                file.display()
            ),
            "and neither does this one"
        );

        let non_string = resolve(DelegationKind::Analyze, &json!({ "place": 5 }), None)
            .await
            .expect_err("a non-string place")
            .to_string();
        assert!(non_string.starts_with("usage:"), "{non_string}");
        assert!(non_string.contains("must be a string"), "{non_string}");
    }

    #[tokio::test]
    async fn worker_refuses_the_data_directory_but_allows_personal_workspaces() {
        init_management_test_stores().await;
        let probe = test_root().join("data-probe-dir");
        std::fs::create_dir_all(&probe).unwrap();
        let err = resolve(
            DelegationKind::Worker,
            &json!({ "place": probe.to_str().unwrap() }),
            None,
        )
        .await
        .expect_err("the data directory is refused for the worker")
        .to_string();
        assert!(err.starts_with("usage:"), "{err}");
        assert!(err.contains("data directory"), "{err}");

        let container = test_root().join("userspaces");
        std::fs::create_dir_all(&container).unwrap();
        let err = resolve(
            DelegationKind::Worker,
            &json!({ "place": container.to_str().unwrap() }),
            None,
        )
        .await
        .expect_err("the userspaces container itself is refused for the worker")
        .to_string();
        assert!(err.starts_with("usage:"), "{err}");
        assert!(err.contains("data directory"), "{err}");

        let personal = test_root().join("userspaces").join("delegation-probe");
        std::fs::create_dir_all(&personal).unwrap();
        let ws = resolve(
            DelegationKind::Worker,
            &json!({ "place": personal.to_str().unwrap() }),
            None,
        )
        .await
        .expect("a personal workspace directory is allowed")
        .expect("a target is present");
        assert!(ws.name.starts_with("dir-"), "got {}", ws.name);
    }

    #[tokio::test]
    async fn managed_workspace_subdirectories_follow_the_containment_rule() {
        init_management_test_stores().await;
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
            let err = resolve(kind, &json!({ "place": stored }), None)
                .await
                .expect_err("a managed workspace is refused without an allowance")
                .to_string();
            assert!(err.contains("is the managed workspace"), "{kind:?}: {err}");
            assert!(err.contains("Manager"), "{kind:?}: {err}");

            let err = resolve(kind, &json!({ "place": nested_str }), None)
                .await
                .expect_err("a directory inside a managed workspace is refused")
                .to_string();
            assert!(
                err.contains("is inside the managed workspace \"ws_subdir_containment\""),
                "{kind:?}: {err}"
            );

            let named = resolve(
                kind,
                &json!({ "place": "ws_subdir_containment" }),
                Some(&allowed),
            )
            .await
            .expect("a pipeline stage may name its own managed workspace")
            .expect("a place is present");
            assert_eq!(named.name, allowed.name, "{kind:?}");

            let inside = resolve(kind, &json!({ "place": nested_str }), Some(&allowed))
                .await
                .expect("a pipeline stage may work in a directory inside its own workspace")
                .expect("a place is present");
            assert!(inside.name.starts_with("dir-"), "{kind:?}: {}", inside.name);
            assert_eq!(inside.path, nested_str, "{kind:?}");

            let err = resolve(
                kind,
                &json!({ "place": other_nested.to_string_lossy() }),
                Some(&allowed),
            )
            .await
            .expect_err("another managed workspace's directory stays refused")
            .to_string();
            assert!(err.contains("ws_subdir_other"), "{kind:?}: {err}");

            let err = resolve(
                kind,
                &json!({ "place": child_nested.to_string_lossy() }),
                Some(&allowed),
            )
            .await
            .expect_err("a managed workspace nested inside the allowed one stays refused")
            .to_string();
            assert!(err.contains("ws_subdir_nested_child"), "{kind:?}: {err}");
        }
    }

    fn inherited() -> Provenance<'static> {
        Provenance::Inherited {
            at: (2, 3),
            runs: "a worker",
        }
    }

    #[tokio::test]
    async fn an_inherited_folder_a_worker_cannot_work_in_is_refused() {
        init_management_test_stores().await;
        let probe = test_root().join("inherited-probe");
        std::fs::create_dir_all(&probe).unwrap();
        let project = tempfile::tempdir().unwrap();
        let canonical = canon(project.path());
        add_managed_workspace(&canonical, "ws_inherited_nested").await;
        let nested = canonical.join("inner");
        std::fs::create_dir(&nested).unwrap();
        for (address, needle) in [
            (
                tempfile::tempdir()
                    .unwrap()
                    .path()
                    .join("gone")
                    .to_string_lossy()
                    .into_owned(),
                "does not exist",
            ),
            ("/".to_string(), "filesystem root"),
            (probe.to_string_lossy().into_owned(), "data directory"),
            (
                nested.to_string_lossy().into_owned(),
                "inside the managed workspace \"ws_inherited_nested\"",
            ),
        ] {
            let err = resolve_inherited(&address, inherited())
                .await
                .expect_err("a worker cannot work there")
                .to_string();
            assert!(err.starts_with("usage:"), "{err}");
            assert!(err.contains(needle), "{address}: {err}");
            assert!(err.contains("step 2 of 3"), "{err}");
            assert!(err.contains("hint:"), "{err}");
        }
    }
}
