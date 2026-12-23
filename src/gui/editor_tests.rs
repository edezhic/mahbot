//! Editor tests: text matching, selection, buffer operations, file-backed editing.

use super::*;
use crate::gui::editor_widget::EditorBuffer;

fn fs_entry(name: &str, full_path: &str, is_dir: bool) -> FsEntry {
    FsEntry {
        name: name.to_string(),
        full_path: full_path.to_string(),
        is_dir,
        error: None,
    }
}

#[test]
fn test_validate_file_content() {
    let big = || vec![b'a'; usize::try_from(MAX_FILE_SIZE).unwrap() + 1];
    let big_bytes = big();
    let mut big_with_null = big();
    big_with_null.push(0);
    let cases: &[(&[u8], Option<&str>)] = &[
        (b"", None),
        (b"hello world", None),
        ("Привет мир 👋".as_bytes(), None),
        (&big_bytes, Some("File too large")),
        (b"hello\0world", Some("Binary file detected")),
        (&big_with_null, Some("File too large")),
    ];
    for &(bytes, expected) in cases {
        match expected {
            Some(prefix) => {
                let err = validate_file_content(bytes).unwrap_err();
                assert!(err.starts_with(prefix), "unexpected error: {err}");
            }
            None => assert!(validate_file_content(bytes).is_ok()),
        }
    }
}

#[test]
fn test_build_tab_records_dirty_content() {
    let tabs = |is_dirty: bool| {
        vec![Tab {
            path: "/tmp/foo.md".to_string(),
            file_name: "foo.md".to_string(),
            is_dirty,
            line_ending: LineEnding::Lf,
        }]
    };
    let mut tab_contents = HashMap::new();
    let buffer = EditorBuffer::with_text("unsaved edits", None);
    tab_contents.insert(
        "/tmp/foo.md".to_string(),
        TabData {
            content: buffer,
            undo_stack: RefCell::new(UndoStack::new()),
            find_replace_state: None,
            saved_text_hash: 0,
        },
    );
    let records = build_tab_records(&tabs(true), 0, &tab_contents);
    assert_eq!(records.len(), 1, "dirty tab: record count");
    assert!(records[0].is_dirty, "dirty tab: flag kept");
    assert_eq!(
        records[0].dirty_content.as_deref(),
        Some("unsaved edits"),
        "dirty tab: unsaved content persisted"
    );

    let records = build_tab_records(&tabs(false), 0, &HashMap::new());
    assert!(
        records[0].dirty_content.is_none(),
        "clean tab: no content stored"
    );
}

#[test]
fn test_save_result_ignores_stale_save() {
    let mut state = EditorState::new();
    let path = "/tmp/stale.md".to_string();
    state.tabs.push(Tab {
        path: path.clone(),
        file_name: "stale.md".to_string(),
        is_dirty: true,
        line_ending: LineEnding::Lf,
    });
    state.tab_contents.insert(
        path.clone(),
        TabData {
            content: EditorBuffer::with_text("edited after save started", None),
            undo_stack: RefCell::new(UndoStack::new()),
            find_replace_state: None,
            saved_text_hash: hash_text("on disk"),
        },
    );
    let saved_hash = hash_text("saved snapshot");
    let _ = state.save_result(&path, Ok(()), saved_hash);
    assert!(
        state.tabs[0].is_dirty,
        "stale save must not clear dirty flag"
    );
}

#[test]
fn test_failed_saved_tabs_restore_blocks_persistence() {
    let mut state = EditorState::new();
    state.selected_workspace_name = Some("ws".to_string());

    let _ = state.saved_tabs_loaded(Err("db down".to_string()), state.saved_tabs_gen);
    let err = state
        .tabs_error
        .as_deref()
        .expect("a failed restore is recorded");
    assert!(err.starts_with("db down"), "got: {err}");
    assert!(
        err.contains(TABS_SAVE_PAUSED),
        "the shown failure must state the paused saving: {err}"
    );
    assert!(!state.session_initialized);
    assert!(state.try_save_current_tabs().is_none());

    state.session_initialized = true;
    assert!(state.try_save_current_tabs().is_none());

    let _ = state.saved_tabs_loaded(Ok(Vec::new()), state.saved_tabs_gen);
    assert!(state.tabs_error.is_none());
    assert!(state.session_initialized);
}

fn make_editor_with_tree() -> EditorState {
    let mut state = EditorState::new();
    state.selected_workspace_path = Some("/tmp".to_string());
    state.dir_entries.insert(
        String::new(),
        vec![
            fs_entry("src", "src", true),
            fs_entry("Cargo.toml", "Cargo.toml", false),
        ],
    );
    state.dir_entries.insert(
        "src".to_string(),
        vec![fs_entry("main.rs", "src/main.rs", false)],
    );
    state.rebuild_tree();
    state
}

fn setup_rename_state(state: &mut EditorState, input_text: &str) {
    state.selected_workspace_path = Some("/tmp".to_string());
    let _ = state.update(EditorMessage::RenameRequested("Cargo.toml".into()));
    if let Some(ModalKind::Rename(ref mut rt)) = state.active_modal {
        rt.input_text.set_text(input_text);
    }
}

/// Set up a rename with `input`, submit it, and assert the error.
fn assert_rename_rejects(name: &str, input: &str, expected: Option<&'static str>) {
    let mut state = make_editor_with_tree();
    setup_rename_state(&mut state, input);
    let _ = state.update(EditorMessage::RenameSubmit);
    let err = match &state.active_modal {
        Some(ModalKind::Rename(rt)) => rt.error.as_deref(),
        _ => None,
    };
    assert_eq!(err, expected, "case {name}: rejection of {input:?}");
}

#[test]
fn test_rename_validation() {
    const SEPARATOR: &str = "Name cannot contain path separators";
    let cases = [
        ("empty", "   ", Some("Name cannot be empty")),
        ("slash", "foo/bar.rs", Some(SEPARATOR)),
        ("backslash", "foo\\bar.rs", Some(SEPARATOR)),
        ("nul", "foo\0bar.rs", Some(SEPARATOR)),
        ("dot", ".", Some("Invalid name")),
        ("dot_dot", "..", Some("Invalid name")),
    ];
    for &(name, input, expected) in &cases {
        assert_rename_rejects(name, input, expected);
    }
}

#[test]
fn test_rename_validation_target_already_exists() {
    let tmp_dir = tempfile::tempdir().unwrap();
    let ws = tmp_dir.path().to_string_lossy().to_string();
    let existing = tmp_dir.path().join("existing.txt");
    std::fs::write(&existing, "").unwrap();

    let mut state = make_editor_with_tree();
    state.selected_workspace_path = Some(ws.clone());
    let _ = state.update(EditorMessage::RenameRequested("Cargo.toml".into()));
    if let Some(ModalKind::Rename(ref mut rt)) = state.active_modal {
        rt.input_text.set_text("existing.txt");
    }
    let _ = state.update(EditorMessage::RenameSubmit);
    let err = match &state.active_modal {
        Some(ModalKind::Rename(rt)) => rt.error.as_deref(),
        _ => None,
    };
    assert_eq!(
        err,
        Some("A file or directory with that name already exists")
    );
}

#[test]
fn test_rename_destination_occupied_predicate() {
    let tmp = tempfile::tempdir().unwrap();
    let src = tmp.path().join("Foo.txt");
    std::fs::write(&src, "x").unwrap();
    let other = tmp.path().join("other.txt");
    std::fs::write(&other, "y").unwrap();

    assert!(!rename_destination_is_occupied(
        &src,
        &tmp.path().join("missing.txt")
    ));
    assert!(rename_destination_is_occupied(&src, &other));
    assert!(
        !rename_destination_is_occupied(&src, &src),
        "the source itself is not a collision"
    );
    // A case variant is either the same entry (case-insensitive FS) or absent (case-sensitive).
    assert!(!rename_destination_is_occupied(
        &src,
        &tmp.path().join("foo.txt")
    ));
    assert!(
        rename_destination_is_occupied(&tmp.path().join("gone.txt"), &other),
        "a missing source cannot match an existing destination"
    );
}

#[cfg(unix)]
#[test]
fn test_rename_destination_symlink_is_occupied() {
    let tmp = tempfile::tempdir().unwrap();
    let src = tmp.path().join("real.txt");
    std::fs::write(&src, "x").unwrap();
    let link = tmp.path().join("link.txt");
    std::os::unix::fs::symlink(&src, &link).unwrap();
    assert!(
        rename_destination_is_occupied(&src, &link),
        "a symlink to the source is a distinct directory entry"
    );
    let dangling = tmp.path().join("dangling.txt");
    std::os::unix::fs::symlink(tmp.path().join("nowhere"), &dangling).unwrap();
    assert!(
        rename_destination_is_occupied(&src, &dangling),
        "a dangling symlink still occupies the destination"
    );
}

#[test]
fn test_rename_case_only_accepted_on_case_insensitive_fs() {
    let tmp_dir = tempfile::tempdir().unwrap();
    std::fs::write(tmp_dir.path().join("CaseProbe.txt"), "").unwrap();
    if !tmp_dir.path().join("caseprobe.txt").exists() {
        return; // Case-sensitive filesystem: the case-only branch is already reachable.
    }
    std::fs::write(tmp_dir.path().join("Foo.txt"), "x").unwrap();
    let mut state = make_editor_with_tree();
    state.selected_workspace_path = Some(tmp_dir.path().to_string_lossy().to_string());
    let _ = state.update(EditorMessage::RenameRequested("Foo.txt".into()));
    if let Some(ModalKind::Rename(ref mut rt)) = state.active_modal {
        rt.input_text.set_text("foo.txt");
    }
    let _ = state.update(EditorMessage::RenameSubmit);
    assert!(
        state.active_modal.is_none(),
        "case-only rename must not be rejected as already existing"
    );
}

#[test]
fn test_rename_unchanged_name_is_noop() {
    let tmp_dir = tempfile::tempdir().unwrap();
    let file = tmp_dir.path().join("same.txt");
    std::fs::write(&file, "x").unwrap();
    let mut state = make_editor_with_tree();
    state.selected_workspace_path = Some(tmp_dir.path().to_string_lossy().to_string());
    let _ = state.update(EditorMessage::RenameRequested("same.txt".into()));
    let _ = state.update(EditorMessage::RenameSubmit);
    assert!(state.active_modal.is_none());
    assert_eq!(std::fs::read_to_string(&file).unwrap(), "x");
}

#[tokio::test]
async fn test_create_item_never_overwrites_existing() {
    let tmp = tempfile::tempdir().unwrap();

    let existing = tmp.path().join("note.txt");
    std::fs::write(&existing, "keep me").unwrap();
    assert_eq!(
        create_item_on_disk(&existing, false).await.unwrap_err(),
        "A file or directory with that name already exists"
    );
    assert_eq!(std::fs::read_to_string(&existing).unwrap(), "keep me");

    let fresh = tmp.path().join("fresh.txt");
    create_item_on_disk(&fresh, false).await.unwrap();
    assert!(fresh.exists());

    let dir = tmp.path().join("dir");
    create_item_on_disk(&dir, true).await.unwrap();
    assert_eq!(
        create_item_on_disk(&dir, true).await.unwrap_err(),
        "A file or directory with that name already exists"
    );
}

#[test]
fn test_rename_stale_generation_discarded() {
    let mut state = make_editor_with_tree();
    state.selected_workspace_path = Some("/tmp".to_string());
    state.file_tree.expanded_dirs.insert("src".to_string());
    state.rebuild_tree();

    // A non-root path, so RenameCompleted's staleness check (non-empty parent dir only) runs.
    let _ = state.update(EditorMessage::RenameRequested("src/main.rs".into()));
    if let Some(ModalKind::Rename(ref mut rt)) = state.active_modal {
        rt.input_text.set_text("lib.rs");
    }
    let _ = state.update(EditorMessage::RenameSubmit);

    // A stale RenameCompleted carrying dir_entries Ok(vec![]): if the guard fails, the "src"
    // children are lost.
    let task = state.update(EditorMessage::RenameCompleted {
        old_path: "src/main.rs".into(),
        new_path: "src/lib.rs".into(),
        is_dir: false,
        result: Ok(()),
        dir_entries: Ok(vec![]),
        rename_gen: 0, // stale — doesn't match dir_generations["src"]
    });
    let _ = task;
    let src_entries = state.dir_entries.get("src");
    assert!(
        src_entries.is_some(),
        "dir_entries[\"src\"] should still exist"
    );
    if let Some(entries) = src_entries {
        assert_eq!(entries.len(), 1, "should still have one entry");
        assert_eq!(entries[0].name, "main.rs");
        assert_eq!(entries[0].full_path, "src/main.rs");
    }
    assert_eq!(state.selected_file, None);
}

#[test]
fn test_open_file_in_editor_relative_selection_and_generation() {
    let mut state = make_editor_with_tree();
    let abs = "/tmp/src/main.rs";

    // Quick-open and global-search pass the workspace-relative tree key.
    let _ = state.open_file_in_editor("src/main.rs", None);
    assert_eq!(state.selected_file.as_deref(), Some("src/main.rs"));
    let first_gen = state.file_generations.get(abs).copied().unwrap();
    assert_eq!(state.generation, first_gen);

    // A second load for the same path supersedes the first generation.
    let _ = state.open_file_in_editor("src/main.rs", None);
    let second_gen = state.file_generations.get(abs).copied().unwrap();
    assert_ne!(first_gen, second_gen);
    assert_eq!(state.generation, second_gen);

    let _ = state.update(EditorMessage::FileLoaded {
        path: abs.to_string(),
        r#gen: first_gen,
        result: Err("stale".to_string()),
    });
    assert!(state.tabs.is_empty(), "stale generation must be discarded");

    let _ = state.update(EditorMessage::FileLoaded {
        path: abs.to_string(),
        r#gen: second_gen,
        result: Ok(FileLoadData {
            path: abs.to_string(),
            text: "fn main() {}\n".to_string(),
            line_ending: LineEnding::Lf,
        }),
    });
    assert_eq!(state.tabs.len(), 1);

    // Reopening an already-open tab still selects its tree node.
    state.selected_file = None;
    let _ = state.open_file_in_editor("src/main.rs", None);
    assert_eq!(state.selected_file.as_deref(), Some("src/main.rs"));
}

/// The absolute helpers are component-wise: a trailing base separator matches.
#[test]
fn test_abs_path_helpers_are_component_wise() {
    assert!(is_within_abs("C:/ws/a.txt", "C:/ws/"));

    let moved = |rest: &str| {
        Path::new("C:/moved")
            .join(rest)
            .to_string_lossy()
            .into_owned()
    };

    assert_eq!(
        rebase_abs_path("C:/ws/a.txt", "C:/ws", "C:/moved"),
        Some(moved("a.txt"))
    );
    assert_eq!(
        rebase_abs_path("C:/ws", "C:/ws", "C:/moved"),
        Some("C:/moved".to_string())
    );
    assert_eq!(rebase_abs_path("C:/other/a.txt", "C:/ws", "C:/moved"), None);

    let mut map = HashMap::from([
        ("C:/ws/a.txt".to_string(), 1),
        ("C:/other.txt".to_string(), 2),
    ]);
    rekey_abs_map(&mut map, "C:/ws", "C:/moved");
    assert_eq!(
        map,
        HashMap::from([(moved("a.txt"), 1), ("C:/other.txt".to_string(), 2)]),
        "only what lies under the moved directory is re-keyed"
    );

    let mut toasts = HashSet::from(["C:/ws/a.txt".to_string(), "C:/other".to_string()]);
    rekey_abs_set(&mut toasts, "C:/ws", "C:/moved");
    assert_eq!(
        toasts,
        HashSet::from([moved("a.txt"), "C:/other".to_string()])
    );
}

fn make_editor_with_expanded_subdir() -> EditorState {
    let mut state = make_editor_with_tree();
    state.file_tree.expanded_dirs.insert("src".to_string());
    state.file_tree.expanded_dirs.insert("src/sub".to_string());
    state.dir_entries.insert(
        "src/sub".to_string(),
        vec![fs_entry("deep.rs", "src/sub/deep.rs", false)],
    );
    state
        .dir_entries
        .get_mut("src")
        .unwrap()
        .push(fs_entry("sub", "src/sub", true));
    state.loading_dirs.insert("src/sub".to_string());
    state.dir_generations.insert("src".to_string(), 3);
    state.dir_generations.insert("src/sub".to_string(), 7);
    state.selected_file = Some("src/sub/deep.rs".to_string());
    state.all_workspace_files = vec![
        "Cargo.toml".to_string(),
        "src/main.rs".to_string(),
        "src/sub/deep.rs".to_string(),
    ];
    state
        .file_mtimes
        .insert("/tmp/src/main.rs".to_string(), std::time::SystemTime::now());
    state
        .file_generations
        .insert("/tmp/src/main.rs".to_string(), 1);
    state
        .deleted_file_toasted
        .insert("/tmp/src/main.rs".to_string());
    state
}

#[test]
fn test_forget_directory_prunes_path_descendants_and_root() {
    let mut state = make_editor_with_expanded_subdir();
    state.dir_generations.insert(String::new(), 9); // the root gen must survive
    state.forget_directory("src");

    assert!(state.file_tree.expanded_dirs.is_empty());
    assert!(!state.dir_entries.contains_key("src"));
    assert!(!state.dir_entries.contains_key("src/sub"));
    assert!(state.loading_dirs.is_empty());
    assert!(!state.dir_generations.contains_key("src"));
    assert!(!state.dir_generations.contains_key("src/sub"));
    assert_eq!(state.dir_generations.get(""), Some(&9));
    assert_eq!(state.selected_file, None);
    assert_eq!(state.all_workspace_files, vec!["Cargo.toml".to_string()]);

    let root_entries = state.dir_entries.get("").unwrap();
    assert_eq!(root_entries.len(), 1);
    assert_eq!(root_entries[0].full_path, "Cargo.toml");

    assert!(state.file_mtimes.is_empty());
    assert!(state.file_generations.is_empty());
    assert!(state.deleted_file_toasted.is_empty());

    state.rebuild_tree();
    assert!(
        !state
            .file_tree
            .visible_tree_nodes
            .iter()
            .any(|(p, _)| p == "src")
    );

    state
        .file_mtimes
        .insert("/tmp/Cargo.toml".to_string(), std::time::SystemTime::now());
    state
        .file_generations
        .insert("/tmp/Cargo.toml".to_string(), 4);
    state
        .deleted_file_toasted
        .insert("/tmp/Cargo.toml".to_string());
    state.forget_directory("");

    assert!(state.dir_entries.is_empty());
    assert!(state.file_tree.expanded_dirs.is_empty());
    assert!(state.loading_dirs.is_empty());
    assert!(state.dir_generations.is_empty());
    assert_eq!(state.selected_file, None);
    assert!(state.all_workspace_files.is_empty());
    assert!(state.file_mtimes.is_empty());
    assert!(state.file_generations.is_empty());
    assert!(state.deleted_file_toasted.is_empty());

    state.rebuild_tree();
    assert!(state.file_tree.nodes.is_empty());
    assert!(state.file_tree.visible_tree_nodes.is_empty());
}

#[test]
fn test_confirm_delete_dir_defers_prune_until_success() {
    // ConfirmDelete starts remove_dir_all but must NOT prune yet: a failed delete must leave the
    // tree intact. The prune happens in DirDeleted, so an untouched tree at delete-start is the
    // proxy for the failure path.
    let mut state = make_editor_with_expanded_subdir();
    state.active_modal = Some(ModalKind::DeleteConfirm(DeleteConfirmTarget {
        path: "src".to_string(),
        is_dir: true,
        dirty_tab_count: 0,
        abs_path: "/tmp/src".to_string(),
    }));

    let _ = state.update(EditorMessage::ConfirmDelete);

    // Modal closed, all tree/cache state survives.
    assert!(state.active_modal.is_none());
    assert!(state.file_tree.expanded_dirs.contains("src"));
    assert!(state.file_tree.expanded_dirs.contains("src/sub"));
    assert!(state.dir_entries.contains_key("src"));
    assert!(state.dir_entries.contains_key("src/sub"));
    assert_eq!(state.selected_file.as_deref(), Some("src/sub/deep.rs"));
    assert_eq!(state.all_workspace_files.len(), 3);
    assert!(state.file_mtimes.contains_key("/tmp/src/main.rs"));
    assert!(state.file_generations.contains_key("/tmp/src/main.rs"));

    assert!(!state.dir_generations.contains_key(""));
    assert_eq!(state.dir_generations.len(), 2); // fixture: "src" and "src/sub"
}

fn find_node<'a>(nodes: &'a [widgets::TreeNode], path: &str) -> &'a widgets::TreeNode {
    find_in_tree(nodes, path).unwrap_or_else(|| panic!("node not found in tree: {path}"))
}

fn find_in_tree<'a>(nodes: &'a [widgets::TreeNode], path: &str) -> Option<&'a widgets::TreeNode> {
    for node in nodes {
        if node.full_path == path {
            return Some(node);
        }
        if let Some(found) = find_in_tree(&node.children, path) {
            return Some(found);
        }
    }
    None
}

#[test]
fn test_ignore_dimming_survives_collapse_and_expand() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let ws = dir.path();
    // A dummy `.git` satisfies `require_git` — no `git init` needed.
    std::fs::create_dir(ws.join(".git")).unwrap();
    std::fs::write(ws.join(".gitignore"), "secret/\n").unwrap();
    std::fs::create_dir(ws.join("secret")).unwrap();
    std::fs::write(ws.join("secret/hidden.txt"), "x").unwrap();
    std::fs::write(ws.join("visible.txt"), "x").unwrap();

    let mut matcher = build_ignore_matcher(ws);
    assert!(matcher.is_some());

    let mut dir_entries = HashMap::new();
    dir_entries.insert(
        String::new(),
        vec![
            fs_entry("secret", "secret", true),
            fs_entry("visible.txt", "visible.txt", false),
        ],
    );
    dir_entries.insert(
        "secret".into(),
        vec![fs_entry("hidden.txt", "secret/hidden.txt", false)],
    );

    let expanded = HashSet::from(["secret".to_string()]);
    let mut nodes = build_hierarchical_tree(&dir_entries, &expanded, "");
    stamp_ignored_nodes(&mut nodes, &mut matcher);
    assert!(find_node(&nodes, "secret").ignored);
    assert!(find_node(&nodes, "secret/hidden.txt").ignored);
    assert!(!find_node(&nodes, "visible.txt").ignored);

    let collapsed = HashSet::new();
    let mut nodes = build_hierarchical_tree(&dir_entries, &collapsed, "");
    stamp_ignored_nodes(&mut nodes, &mut matcher);
    assert!(find_node(&nodes, "secret").ignored);

    let mut nodes = build_hierarchical_tree(&dir_entries, &expanded, "");
    stamp_ignored_nodes(&mut nodes, &mut matcher);
    assert!(find_node(&nodes, "secret").ignored);
    assert!(find_node(&nodes, "secret/hidden.txt").ignored);
}

#[test]
fn test_matcher_covers_subdirectory_of_repo() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let root = dir.path();
    std::fs::create_dir(root.join(".git")).unwrap();
    std::fs::create_dir(root.join("sub")).unwrap();
    std::fs::write(root.join("sub/hidden.txt"), "x").unwrap();
    std::fs::write(root.join("sub/kept.txt"), "x").unwrap();
    std::fs::write(root.join(".gitignore"), "sub/hidden.txt\n").unwrap();

    let ws = root.join("sub");
    let mut matcher = build_ignore_matcher(&ws).unwrap();
    assert!(
        matcher.matched("hidden.txt", false).is_ignore(),
        "parent repo .gitignore should apply to a subdirectory workspace"
    );
    assert!(
        !matcher.matched("kept.txt", false).is_ignore(),
        "a non-matching file should not be ignored"
    );

    // No `.git` in the ancestry means nothing is dimmed (require_git).
    std::fs::remove_dir_all(root.join(".git")).unwrap();
    let mut matcher = build_ignore_matcher(&ws).unwrap();
    assert!(
        !matcher.matched("hidden.txt", false).is_ignore(),
        "no .git in the repo ancestry means nothing is dimmed"
    );
}

/// Rewrite the file after a pause, for coarse mtimes.
fn bump_file_mtime(path: &Path) {
    std::thread::sleep(Duration::from_millis(20));
    std::fs::write(path, "changed\n").unwrap();
}

fn make_editor_with_git_ws() -> (tempfile::TempDir, EditorState) {
    let dir = tempfile::tempdir().expect("create temp dir");
    let ws = dir.path();
    let git_dir = ws.join(".git");
    std::fs::create_dir(&git_dir).unwrap();
    std::fs::create_dir(git_dir.join("logs")).unwrap();
    std::fs::write(git_dir.join("index"), "").unwrap();
    std::fs::write(git_dir.join("logs/HEAD"), "").unwrap();

    let mut state = EditorState::new();
    state.selected_workspace_name = Some("ws".to_string());
    state.selected_workspace_path = Some(ws.to_string_lossy().to_string());
    state.git_dir = find_git_dir(ws);
    (dir, state)
}

#[test]
fn test_git_status_update_re_latches_mtimes() {
    let (dir, mut state) = make_editor_with_git_ws();
    let ws = dir.path();
    let index = ws.join(".git").join("index");

    let _ = state.update(EditorMessage::CheckGitDirty);
    assert!(!state.git_status_loading);
    assert!(state.git_dirty_mtimes.is_some());

    // Staging grew: a distinct `.git/index` mtime.
    bump_file_mtime(&index);
    let _ = state.update(EditorMessage::CheckGitDirty);
    assert!(
        state.git_status_loading,
        "an index mtime change must request a git-status refresh"
    );

    let mut statuses = HashMap::new();
    statuses.insert("src/main.rs".to_string(), GitFileStatus::Modified);
    let _ = state.update(EditorMessage::GitStatusUpdated {
        workspace: Some("ws".to_string()),
        statuses,
    });
    assert!(state.git_status_cache.contains_key("src/main.rs"));
    assert!(
        !state.git_status_loading,
        "GitStatusUpdated clears the guard"
    );

    // The handler re-latched the changed mtimes, so the next probe sees no delta and must not
    // re-trigger.
    let _ = state.update(EditorMessage::CheckGitDirty);
    assert!(
        !state.git_status_loading,
        "re-latched baseline must not re-trigger the detector"
    );
}
