//! The `files` tool: move, rename and delete inside the caller's own personal workspace.
//!
//! A guest Assistant has no shell, so this is its only way to arrange what it produced
//! (`generated/`) and what arrived (`uploads/`) into folders of its own that the media sweep never
//! visits; the admin's Assistant has a shell, so the tool is a guest's alone.
//!
//! Every operation is a real rename or removal, so the frame is enforced on both sides: the source
//! is resolved without following a symlink, the destination is refused inside the product's own
//! folders, and a taken name is refused rather than replaced — best-effort, since the probe and the
//! rename are two syscalls (see [`place`]).

use std::ffi::OsStr;
use std::path::{Component, Path, PathBuf};

use super::string_property;
use anyhow::Result;
use async_trait::async_trait;
use serde_json::json;

use super::path::{
    closed_area, is_root_memory_file, resolve_workspace_relative, under_root_memory,
};
use crate::users::{ARCHIVE_DIR, GENERATED_DIR, UPLOADS_DIR};
use crate::{Tool, Workspace};

/// Folders that are not operands, though what they hold is; none is a destination.
const SERVICE_AREAS: &[&str] = &[GENERATED_DIR, UPLOADS_DIR, ARCHIVE_DIR];

/// Whether the media sweep empties `relative`: the temporary `generated/` and `uploads/` areas;
/// `archive/` is never swept.
fn is_swept(relative: &Path) -> bool {
    let Some(area) = first_area(relative) else {
        return false;
    };
    area != ARCHIVE_DIR
}

/// Entries a partly failed delete names.
const REMAINS_NAMED: usize = 20;

pub(crate) struct FilesTool;

#[async_trait]
impl Tool for FilesTool {
    fn name(&self) -> &'static str {
        "files"
    }

    fn parameters_schema(&self) -> serde_json::Value {
        super::tool_params_schema(
            &json!({
                "operation": {
                    "type": "string",
                    "enum": ["move", "rename", "delete"],
                    "description": "What to do with `path`: move it into a folder, rename it in place, or delete it for good."
                },
                "path": string_property(
                    "The one file or folder to act on, relative to your workspace root (`~` is \
                     that root)."
                ),
                "to": string_property(
                    "`move` only: the destination folder, created when missing; `~` and `.` are \
                     your workspace root, an empty value its top level, and `archive` today's \
                     dated shelf. `..` is refused."
                ),
                "name": string_property("The new name: required by `rename`, optional for `move`.")
            }),
            &["operation", "path"],
        )
    }

    async fn execute(&self, ws: &Workspace, args: serde_json::Value) -> Result<String> {
        if !crate::users::is_personal_workspace(&ws.name) {
            anyhow::bail!(
                "cannot use files: it arranges the caller's own personal workspace, and `{}` is \
                 not one",
                ws.name
            );
        }
        let path = arg(&args, "path");
        if path.is_empty() {
            anyhow::bail!("`path` must name the one file or folder to act on");
        }
        let root = crate::stored_workspace_path(ws.as_path());
        let source = resolve_item(&root, &path).await?;
        match arg(&args, "operation").as_str() {
            "move" => move_item(&root, &source, &args).await,
            "rename" => rename_item(&root, &source, &args).await,
            "delete" => delete_item(&root, &source).await,
            "" => anyhow::bail!("`operation` is required: one of `move`, `rename`, `delete`"),
            other => anyhow::bail!(
                "unknown operation `{other}`: `operation` is one of `move`, `rename`, `delete`"
            ),
        }
    }
}

struct Item {
    relative: PathBuf,
    absolute: PathBuf,
}

fn arg(args: &serde_json::Value, key: &str) -> String {
    args.get(key)
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .trim()
        .to_string()
}

/// Resolve one operand without following a symlink.
async fn resolve_item(root: &Path, spelled: &str) -> Result<Item> {
    let relative = workspace_relative(root, spelled)?;
    refuse_symlinks(root, &relative).await?;
    Ok(Item {
        absolute: root.join(&relative),
        relative,
    })
}

/// The workspace-relative spelling every file tool uses.
fn workspace_relative(root: &Path, spelled: &str) -> Result<PathBuf> {
    resolve_workspace_relative(root, spelled)
        .map_err(|_| anyhow::anyhow!("{spelled} is outside your personal workspace"))
}

/// Refuse a path through a symlink: the operation would act on what it points at, and a link in a
/// destination chain would route out of the frame.
async fn refuse_symlinks(root: &Path, relative: &Path) -> Result<()> {
    let mut current = root.to_path_buf();
    for component in relative.components() {
        current.push(component);
        if tokio::fs::symlink_metadata(&current)
            .await
            .is_ok_and(|meta| meta.file_type().is_symlink())
        {
            anyhow::bail!(
                "refused: {} is a symlink — this tool moves, renames and deletes real items and \
                 never follows a link to do it",
                current.display()
            );
        }
    }
    Ok(())
}

/// The service area the first component names, ignoring case.
fn first_area(relative: &Path) -> Option<&'static str> {
    let first = relative.components().next()?.as_os_str().to_str()?;
    SERVICE_AREAS
        .iter()
        .copied()
        .find(|area| area.eq_ignore_ascii_case(first))
}

/// The service area this exact path names, not what it holds.
fn exact_area(relative: &Path) -> Option<&'static str> {
    let area = first_area(relative)?;
    let mut components = relative.components();
    components.next();
    components.next().is_none().then_some(area)
}

/// Refusals shared by every operation on an existing item.
async fn refuse_source(source: &Item, verb: &str) -> Result<()> {
    if source.relative.as_os_str().is_empty() {
        anyhow::bail!("cannot {verb}: that is the workspace itself");
    }
    if is_root_memory_file(&source.relative) {
        anyhow::bail!(
            "cannot {verb} {}: the memory is corrected, not moved aside — edit the stale part out \
             of it instead",
            crate::prompt::MEMORY_FILE
        );
    }
    if let Some(area) = closed_area(&source.relative) {
        anyhow::bail!(
            "cannot {verb} {}: `{area}/` is kept by the product and closed to this tool",
            source.relative.display()
        );
    }
    if let Some(area) = exact_area(&source.relative) {
        anyhow::bail!(
            "cannot {verb} {area}/: that is one of the workspace's own folders — act on what is \
             inside it instead"
        );
    }
    if tokio::fs::symlink_metadata(&source.absolute).await.is_err() {
        anyhow::bail!(
            "cannot {verb} {}: no such file or folder",
            source.relative.display()
        );
    }
    Ok(())
}

/// Refuse a destination name the product keeps for itself.
fn refuse_reserved(target: &Path) -> Result<()> {
    if let Some(area) = closed_area(target) {
        anyhow::bail!(
            "cannot put it there: `{area}/` is kept by the product and closed to this tool"
        );
    }
    if is_root_memory_file(target) {
        anyhow::bail!(
            "cannot put it there: `{}` is the workspace's own memory file — correct it in place \
             instead",
            crate::prompt::MEMORY_FILE
        );
    }
    if under_root_memory(target) {
        anyhow::bail!(
            "cannot put it there: `{}` is the workspace's memory file, not a folder",
            crate::prompt::MEMORY_FILE
        );
    }
    Ok(())
}

/// Nothing lands in a swept temporary folder (`generated/`, `uploads/`), and `archive/` is entered
/// only through its own destination.
fn refuse_destination(source: &Path, target: &Path) -> Result<()> {
    refuse_reserved(target)?;
    let Some(area) = first_area(target) else {
        return Ok(());
    };
    if is_swept(target) {
        anyhow::bail!(
            "cannot put it there: `{area}/` is a temporary folder the media sweep empties — move \
             the item into a folder of your own instead"
        );
    }
    if area == ARCHIVE_DIR && first_area(source) != Some(ARCHIVE_DIR) {
        anyhow::bail!(
            "cannot put it there: `archive/` takes an item through the `archive` destination, which \
             shelves it under today's date"
        );
    }
    Ok(())
}

/// One bare component, no folder and no `..`.
fn bare_name(name: &str) -> Result<String> {
    let mut components = Path::new(name).components();
    match (components.next(), components.next()) {
        (Some(Component::Normal(only)), None) => Ok(only.to_string_lossy().into_owned()),
        _ => anyhow::bail!("`name` must be a bare name with no folder in it, got `{name}`"),
    }
}

fn optional_name(args: &serde_json::Value) -> Result<Option<String>> {
    let name = arg(args, "name");
    if name.is_empty() {
        return Ok(None);
    }
    bare_name(&name).map(Some)
}

/// Whether `target` lands inside `source` on real paths, measured from the deepest existing
/// ancestor.
async fn moves_inside(source: &Path, target: &Path) -> bool {
    let Ok(real_source) = tokio::fs::canonicalize(source).await else {
        return false;
    };
    let mut ancestor = target.parent();
    while let Some(path) = ancestor {
        if let Ok(real) = tokio::fs::canonicalize(path).await {
            return real.starts_with(&real_source);
        }
        ancestor = path.parent();
    }
    false
}

/// Whether two spellings name the same entry: a case-only rename is not a collision.
async fn same_entry(left: &Path, right: &Path) -> bool {
    match (
        tokio::fs::canonicalize(left).await,
        tokio::fs::canonicalize(right).await,
    ) {
        (Ok(left), Ok(right)) => left == right,
        _ => false,
    }
}

/// Move one item into a folder of the caller's choosing, or onto the archive shelf.
async fn move_item(root: &Path, source: &Item, args: &serde_json::Value) -> Result<String> {
    refuse_source(source, "move").await?;
    let to = arg(args, "to");
    let folder = workspace_relative(root, &to)?;
    let name = optional_name(args)?;
    let archive = folder
        .to_str()
        .is_some_and(|spelled| spelled.eq_ignore_ascii_case(ARCHIVE_DIR));
    let mut target = if archive {
        // An item already on the shelf is shelved under its bare name, not nested again; anything
        // else keeps its relative path underneath as provenance.
        let mirrored = if first_area(&source.relative) == Some(ARCHIVE_DIR) {
            PathBuf::from(source.relative.file_name().unwrap_or_default())
        } else {
            source.relative.clone()
        };
        PathBuf::from(ARCHIVE_DIR)
            .join(crate::usage::local_day())
            .join(mirrored)
    } else {
        let target_name: &OsStr = match &name {
            Some(name) => OsStr::new(name),
            None => source.relative.file_name().unwrap_or_default(),
        };
        folder.join(target_name)
    };
    if archive && let Some(name) = &name {
        target.set_file_name(name);
    }
    if archive {
        refuse_reserved(&target)?;
    } else {
        refuse_destination(&source.relative, &target)?;
    }
    place(root, source, &target, "move").await?;
    Ok(format!(
        "Moved {} → {}",
        source.relative.display(),
        target.display()
    ))
}

async fn rename_item(root: &Path, source: &Item, args: &serde_json::Value) -> Result<String> {
    refuse_source(source, "rename").await?;
    if is_swept(&source.relative) {
        anyhow::bail!(
            "cannot rename {}: that is inside a temporary folder the media sweep empties — move the \
             item into a folder of your own under the name you want instead",
            source.relative.display()
        );
    }
    let name = arg(args, "name");
    if name.is_empty() {
        anyhow::bail!("`name` must be the new name of the item");
    }
    let target = source
        .relative
        .parent()
        .unwrap_or(Path::new(""))
        .join(bare_name(&name)?);
    if target == source.relative {
        anyhow::bail!(
            "cannot rename {}: that is its current name",
            source.relative.display()
        );
    }
    refuse_destination(&source.relative, &target)?;
    place(root, source, &target, "rename").await?;
    Ok(format!(
        "Renamed {} → {}",
        source.relative.display(),
        target.display()
    ))
}

/// The directories a `create_dir_all` under `dir` would create, innermost first.
async fn missing_dirs(dir: Option<&Path>) -> Vec<PathBuf> {
    let mut missing = Vec::new();
    let mut probe = dir;
    while let Some(path) = probe {
        if tokio::fs::symlink_metadata(path).await.is_ok() {
            break;
        }
        missing.push(path.to_path_buf());
        probe = path.parent();
    }
    missing
}

/// Remove the directories this call created, deepest first; only emptiness lets one go.
async fn remove_created_dirs(created: &[PathBuf]) {
    for dir in created {
        let _ = tokio::fs::remove_dir(dir).await;
    }
}

/// The move itself: a taken destination is a refusal, a folder never lands inside itself, the
/// destination folder is created when missing. The probe and the rename are two syscalls, so a name
/// created between them is replaced.
async fn place(root: &Path, source: &Item, target: &Path, verb: &str) -> Result<()> {
    let absolute = root.join(target);
    if absolute == source.absolute {
        anyhow::bail!(
            "cannot {verb} {}: it is already at that path",
            source.relative.display()
        );
    }
    let is_dir = tokio::fs::symlink_metadata(&source.absolute)
        .await
        .is_ok_and(|meta| meta.is_dir());
    if is_dir && moves_inside(&source.absolute, &absolute).await {
        anyhow::bail!(
            "cannot {verb} {}: a folder cannot be moved inside itself",
            source.relative.display()
        );
    }
    if tokio::fs::symlink_metadata(&absolute).await.is_ok()
        && !same_entry(&source.absolute, &absolute).await
    {
        anyhow::bail!(
            "cannot {verb} {}: {} already exists — choose another name",
            source.relative.display(),
            target.display()
        );
    }
    refuse_symlinks(root, target).await?;
    let created = missing_dirs(absolute.parent()).await;
    if let Some(parent) = absolute.parent()
        && let Err(e) = tokio::fs::create_dir_all(parent).await
    {
        remove_created_dirs(&created).await;
        anyhow::bail!(
            "cannot {verb} {}: the destination folder cannot be created: {e}",
            source.relative.display()
        );
    }
    if let Err(e) = tokio::fs::rename(&source.absolute, &absolute).await {
        remove_created_dirs(&created).await;
        anyhow::bail!("cannot {verb} {}: {e}", source.relative.display());
    }
    Ok(())
}

/// Delete one item for good; there is no bin, so a partial failure says what is left.
async fn delete_item(root: &Path, source: &Item) -> Result<String> {
    refuse_source(source, "delete").await?;
    let is_dir = tokio::fs::symlink_metadata(&source.absolute)
        .await
        .is_ok_and(|meta| meta.is_dir());
    let outcome = if is_dir {
        tokio::fs::remove_dir_all(&source.absolute).await
    } else {
        tokio::fs::remove_file(&source.absolute).await
    };
    let Err(error) = outcome else {
        return Ok(if is_dir {
            format!(
                "Deleted {} — the folder and everything inside it",
                source.relative.display()
            )
        } else {
            format!("Deleted {}", source.relative.display())
        });
    };
    let mut remains = Vec::new();
    collect_remaining(&source.absolute, &mut remains, REMAINS_NAMED + 1);
    if remains.is_empty() {
        return Ok(format!("Deleted {}", source.relative.display()));
    }
    let more = remains.len() > REMAINS_NAMED;
    remains.truncate(REMAINS_NAMED);
    let listed: Vec<String> = remains
        .iter()
        .filter_map(|path| path.strip_prefix(root).ok())
        .map(|path| path.display().to_string())
        .collect();
    anyhow::bail!(
        "deleting {} did not finish: {error}; still there: {}{}",
        source.relative.display(),
        listed.join(", "),
        if more { ", …" } else { "" }
    )
}

/// Collect up to `cap` entries still present under `path`, the path included; never follow a link.
fn collect_remaining(path: &Path, out: &mut Vec<PathBuf>, cap: usize) {
    if out.len() >= cap {
        return;
    }
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return;
    };
    out.push(path.to_path_buf());
    if !meta.is_dir() {
        return;
    }
    let Ok(entries) = std::fs::read_dir(path) else {
        return;
    };
    for entry in entries.flatten() {
        collect_remaining(&entry.path(), out, cap);
        if out.len() >= cap {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn workspace_at(root: &Path, name: &str) -> Workspace {
        crate::workspace::test_ws_named(&root.to_string_lossy(), name)
    }

    async fn run(ws: &Workspace, args: serde_json::Value) -> anyhow::Result<String> {
        FilesTool.execute(ws, args).await
    }

    fn read(root: &Path, relative: &str) -> String {
        std::fs::read_to_string(root.join(relative)).unwrap()
    }

    fn seed(root: &Path) {
        for (name, body) in [
            ("MEMORY.md", "memory"),
            ("notes/old.md", "old"),
            ("notes/keep.md", "keep"),
            ("generated/pic.png", "picture"),
            ("uploads/inbox.pdf", "attachment"),
            ("drafts/inner/draft.md", "nested"),
        ] {
            let path = root.join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, body).unwrap();
        }
    }

    fn setup() -> (tempfile::TempDir, std::path::PathBuf, Workspace) {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        seed(&root);
        let ws = workspace_at(&root, "personal:alice");
        (dir, root, ws)
    }

    #[tokio::test]
    async fn move_takes_files_out_of_the_swept_folders() {
        let (_dir, root, ws) = setup();
        run(
            &ws,
            json!({"operation": "move", "path": "generated/pic.png", "to": "album"}),
        )
        .await
        .unwrap();
        run(
            &ws,
            json!({"operation": "move", "path": "uploads/inbox.pdf", "to": "album", "name": "letter.pdf"}),
        )
        .await
        .unwrap();
        assert_eq!(read(&root, "album/pic.png"), "picture");
        assert_eq!(read(&root, "album/letter.pdf"), "attachment");
        assert!(!root.join("generated/pic.png").exists());
        assert!(!root.join("uploads/inbox.pdf").exists());
    }

    #[tokio::test]
    async fn rename_is_in_place_and_refused_inside_the_swept_folders() {
        let (_dir, root, ws) = setup();
        assert_eq!(
            run(
                &ws,
                json!({"operation": "rename", "path": "notes/old.md", "name": "new.md"})
            )
            .await
            .unwrap(),
            "Renamed notes/old.md → notes/new.md"
        );
        assert_eq!(read(&root, "notes/new.md"), "old");

        for swept in ["generated/pic.png", "uploads/inbox.pdf"] {
            let err = run(
                &ws,
                json!({"operation": "rename", "path": swept, "name": "renamed.bin"}),
            )
            .await
            .expect_err("a swept folder takes no rename");
            assert!(err.to_string().contains("temporary"), "{err}");
            assert!(root.join(swept).exists(), "{swept} must be untouched");
        }
    }

    #[tokio::test]
    async fn voice_messages_is_ordinary_uploads_content() {
        let (_dir, root, ws) = setup();
        let recording = root.join("uploads/voice-messages/rec.oga");
        std::fs::create_dir_all(recording.parent().unwrap()).unwrap();
        std::fs::write(&recording, "voice").unwrap();
        let err = run(
            &ws,
            json!({"operation": "rename", "path": "uploads/voice-messages/rec.oga", "name": "kept.oga"}),
        )
        .await
        .expect_err("a recording is refused a rename like any other upload");
        assert!(err.to_string().contains("temporary"), "{err}");
        run(
            &ws,
            json!({"operation": "move", "path": "uploads/voice-messages/rec.oga", "to": "notes"}),
        )
        .await
        .unwrap();
        assert_eq!(read(&root, "notes/rec.oga"), "voice");
    }

    #[tokio::test]
    async fn remaining_names_the_leftovers_without_following_links() {
        #[cfg_attr(not(unix), expect(unused_variables))]
        let (_dir, root, ws) = setup();
        let mut remains = Vec::new();
        collect_remaining(&root.join("drafts"), &mut remains, 20);
        assert_eq!(remains.len(), 3, "{remains:?}");

        let mut capped = Vec::new();
        collect_remaining(&root.join("drafts"), &mut capped, 2);
        assert_eq!(capped.len(), 2, "{capped:?}");

        #[cfg(unix)]
        {
            let outside = tempfile::tempdir().unwrap();
            std::fs::write(outside.path().join("precious.md"), "x").unwrap();
            std::os::unix::fs::symlink(outside.path(), root.join("drafts/escape")).unwrap();
            let mut remains = Vec::new();
            collect_remaining(&root.join("drafts"), &mut remains, 20);
            assert_eq!(remains.len(), 4, "{remains:?}");
            assert!(
                remains
                    .iter()
                    .all(|path| !path.to_string_lossy().contains("precious")),
                "a link is named, never followed: {remains:?}"
            );

            // Deleting the folder takes the link, never what it points at.
            run(&ws, json!({"operation": "delete", "path": "drafts"}))
                .await
                .unwrap();
            assert!(outside.path().join("precious.md").exists());
        }
    }

    /// A taken destination is refused; a case-only rename still works.
    #[tokio::test]
    async fn a_taken_destination_is_refused_and_a_case_only_rename_still_works() {
        let (_dir, root, ws) = setup();
        let err = run(
            &ws,
            json!({"operation": "move", "path": "notes/keep.md", "to": "notes", "name": "old.md"}),
        )
        .await
        .expect_err("a taken name is a refusal");
        assert!(err.to_string().contains("already exists"), "{err}");
        assert_eq!(read(&root, "notes/old.md"), "old");
        assert_eq!(read(&root, "notes/keep.md"), "keep");

        run(
            &ws,
            json!({"operation": "rename", "path": "notes/keep.md", "name": "Keep.md"}),
        )
        .await
        .unwrap();
        let names: Vec<String> = std::fs::read_dir(root.join("notes"))
            .unwrap()
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect();
        assert!(names.contains(&"Keep.md".to_string()), "{names:?}");
        assert!(!names.contains(&"keep.md".to_string()), "{names:?}");
    }

    /// `compactions/` is ordinary user material to the guest `files` tool: it may delete from it
    /// and move into it.
    #[tokio::test]
    async fn compactions_is_an_ordinary_folder() {
        let (_dir, root, ws) = setup();
        std::fs::create_dir_all(root.join("compactions")).unwrap();
        std::fs::write(root.join("compactions/dump.md"), "dump").unwrap();
        run(
            &ws,
            json!({"operation": "delete", "path": "compactions/dump.md"}),
        )
        .await
        .unwrap();
        assert!(!root.join("compactions/dump.md").exists());
        run(
            &ws,
            json!({"operation": "move", "path": "notes/old.md", "to": "compactions"}),
        )
        .await
        .unwrap();
        assert_eq!(read(&root, "compactions/old.md"), "old");
    }

    /// The source frame: workspace, memory, product folders, closed areas, symlinks, outside.
    #[tokio::test]
    async fn refusals_cover_the_root_the_memory_the_closed_areas_and_symlinks() {
        #[cfg_attr(not(unix), expect(unused_variables))]
        let (_dir, root, ws) = setup();
        let refused = |err: anyhow::Error, expected: &str| {
            assert!(
                err.to_string().contains(expected),
                "expected `{expected}`, got: {err}"
            );
        };

        refused(
            run(&ws, json!({"operation": "delete", "path": "."}))
                .await
                .unwrap_err(),
            "the workspace itself",
        );
        refused(
            run(&ws, json!({"operation": "delete", "path": "MEMORY.md"}))
                .await
                .unwrap_err(),
            "the memory is corrected",
        );
        for folder in ["generated", "uploads", "archive", "GENERATED"] {
            refused(
                run(&ws, json!({"operation": "delete", "path": folder}))
                    .await
                    .unwrap_err(),
                "one of the workspace's own folders",
            );
        }
        for closed in [
            "shared/tool.ts",
            ".git/config",
            ".hyperframes/state",
            ".secrets/key",
        ] {
            refused(
                run(&ws, json!({"operation": "delete", "path": closed}))
                    .await
                    .unwrap_err(),
                "closed to this tool",
            );
        }
        refused(
            run(
                &ws,
                json!({"operation": "move", "path": "notes/old.md", "to": "../escape"}),
            )
            .await
            .unwrap_err(),
            "outside your personal workspace",
        );
        refused(
            run(
                &ws,
                json!({"operation": "rename", "path": "notes/old.md", "name": "a/b.md"}),
            )
            .await
            .unwrap_err(),
            "bare name",
        );

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(root.join("notes/old.md"), root.join("link.md")).unwrap();
            refused(
                run(&ws, json!({"operation": "delete", "path": "link.md"}))
                    .await
                    .unwrap_err(),
                "is a symlink",
            );
        }
    }

    /// The destination frame: no swept folder, no archive without its destination, no link.
    #[tokio::test]
    async fn destinations_never_enter_the_swept_folders_the_memory_or_a_symlink() {
        let (_dir, root, ws) = setup();
        let refused = |err: anyhow::Error, expected: &str| {
            assert!(
                err.to_string().contains(expected),
                "expected `{expected}`, got: {err}"
            );
        };

        for destination in [
            "generated",
            "uploads",
            "generated/nested",
            "archive/2026-01-01",
        ] {
            refused(
                run(
                    &ws,
                    json!({"operation": "move", "path": "notes/old.md", "to": destination}),
                )
                .await
                .unwrap_err(),
                "cannot put it there",
            );
        }
        refused(
            run(&ws, json!({"operation": "move", "path": "notes/old.md", "to": ".", "name": "generated"}))
                .await
                .unwrap_err(),
            "cannot put it there",
        );
        refused(
            run(&ws, json!({"operation": "move", "path": "notes/old.md", "to": ".", "name": "memory.md"}))
                .await
                .unwrap_err(),
            "memory file",
        );
        refused(
            run(
                &ws,
                json!({"operation": "move", "path": "notes/old.md", "to": "MEMORY.md"}),
            )
            .await
            .unwrap_err(),
            "memory file",
        );
        assert!(!root.join("MEMORY.md").is_dir());

        #[cfg(unix)]
        {
            // A link in the destination chain is refused before anything is created through it.
            std::os::unix::fs::symlink(root.join("generated"), root.join("into")).unwrap();
            refused(
                run(
                    &ws,
                    json!({"operation": "move", "path": "notes/old.md", "to": "into"}),
                )
                .await
                .unwrap_err(),
                "is a symlink",
            );
            assert!(root.join("notes/old.md").exists());
            assert!(!root.join("generated/old.md").exists());
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_failed_move_leaves_no_created_folders_behind() {
        let (_dir, root, ws) = setup();
        let too_long = format!("{}.md", "x".repeat(256));
        run(
            &ws,
            json!({"operation": "move", "path": "notes/old.md", "to": "album/deep", "name": too_long}),
        )
        .await
        .expect_err("a name past NAME_MAX cannot be created");
        assert!(
            !root.join("album").exists(),
            "the folders this call made must be gone"
        );

        // The folder's own creation can stop after the levels above the failing one.
        let unreachable = format!("vault/{}/inner", "y".repeat(256));
        let err = run(
            &ws,
            json!({"operation": "move", "path": "notes/old.md", "to": unreachable}),
        )
        .await
        .expect_err("a folder name past NAME_MAX cannot be created");
        assert!(
            err.to_string().contains("cannot be created"),
            "the folder itself must be what failed, got: {err}"
        );
        assert!(
            !root.join("vault").exists(),
            "the level made before the failure must be gone too"
        );
        assert!(
            root.join("notes/old.md").exists(),
            "the source must stay put"
        );

        // A folder that was already there is not this call's to remove.
        std::fs::create_dir_all(root.join("album/deep")).unwrap();
        std::fs::write(root.join("album/deep/keep.md"), "keep").unwrap();
        let _ = run(
            &ws,
            json!({"operation": "move", "path": "notes/keep.md", "to": "album/deep", "name": too_long}),
        )
        .await;
        assert_eq!(read(&root, "album/deep/keep.md"), "keep");
        assert!(root.join("album/deep").exists());
    }

    /// A managed workspace has no personal folder to arrange, and the tool says so.
    #[tokio::test]
    async fn the_tool_only_serves_a_personal_workspace() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        std::fs::write(root.join("x.md"), "x").unwrap();
        let ws = workspace_at(&root, "proj");
        let err = run(&ws, json!({"operation": "delete", "path": "x.md"}))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("is not one"), "{err}");
    }
}
