//! Between-turns change report for a user's personal workspace (at the head of every Assistant
//! turn's message) and for a workspace's plans folder (at the head of its Manager's messages),
//! [`prepend_changes`], so neither answers from stale knowledge.
//!
//! The observed state is `session_personal_changes`, a child of the session's `session_metadata`
//! row, written only when it changes and deleted with that row — never inside the watched folder,
//! which stays the user's alone. [`refresh_after_turn`] rewrites it at the end of the Assistant's
//! or Manager's own turn, so it absorbs everything that moved during that turn — the product's
//! writes and equally a user edit made meanwhile; the block never claims the user made a change,
//! and between turns the report is exact.
//!
//! Cost: one plain walk per observation, carrying size and mtime so an unchanged file is never
//! read. Tens of thousands of entries measure ~0.12–0.15 s; a turn pays one walk on the reply path
//! and one at its end, and the folder's first observation does read every file once
//! ([`establish`]).
//!
//! What the folder's git rules exclude is not the user's material: [`Rules`] answers that while the
//! set is gathered (a plans folder hides nothing). The session-start `<workspace-structure>`
//! picture ([`personal_folder_picture`]) walks through the same [`watched_walk`], so the two
//! blocks can never describe different material.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ignore::{IncrementalIgnore, WalkBuilder};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::util::UnwrapPoison;
use crate::{Role, Workspace};

/// One entry's fingerprint. `digest` is `None` when the content was not read (a newly seen path) or
/// could not be (above [`HASH_MAX_BYTES`], an I/O error, not a regular file); [`diff`] says what
/// that means.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct FileState {
    size: u64,
    mtime_ns: i64,
    digest: Option<u64>,
}

/// Relative path → fingerprint; `BTreeMap` keeps the JSON stable, so a diff is a string comparison.
type Snapshot = BTreeMap<String, FileState>;

/// Files at or below this size are hashed whole; a larger one is judged by its stamp alone, so a
/// multi-gigabyte blob is never read. The price: a touch of such a file reads as a change — the
/// lesser evil against missing a real edit deep inside one.
const HASH_MAX_BYTES: u64 = 64 * 1024 * 1024;

const READ_BUFFER_BYTES: usize = 64 * 1024;

/// A stamp the platform refused to report. Not a fact about the file, so it can never decide a
/// comparison: such a file is read and its content decides.
const STAMP_UNKNOWN: i64 = i64::MIN;

/// Hash the whole content of `path` — never the mtime or size. The first 8 bytes of SHA-256 tell
/// one revision from another far beyond what a folder can hold and keep the baseline small. `None`
/// on any I/O error.
fn digest_of(path: &Path) -> Option<u64> {
    let mut file = std::fs::File::open(path).ok()?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; READ_BUFFER_BYTES];
    loop {
        let n = file.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut head = [0u8; 8];
    head.copy_from_slice(&digest[..8]);
    Some(u64::from_be_bytes(head))
}

/// A file's mtime in nanoseconds since the epoch, or [`STAMP_UNKNOWN`] when the platform reports
/// none (a stamp before 1970, or one outside `i64`).
fn mtime_ns(meta: &std::fs::Metadata) -> i64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .and_then(|d| i64::try_from(d.as_nanos()).ok())
        .unwrap_or(STAMP_UNKNOWN)
}

/// Which watched folder this observation is for: the Assistant's personal workspace (whose
/// product-owned areas and git rules are hidden) or a workspace's plans folder (whose files are
/// all watched, with only the OS and git housekeeping pruned).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FolderKind {
    Personal,
    Plans,
}

impl FolderKind {
    /// The prompt asset for this folder's change report.
    fn changes_asset(self) -> &'static str {
        match self {
            Self::Personal => "context/personal_changes.md",
            Self::Plans => "context/plans_changes.md",
        }
    }
}

/// Whether the walker should skip `entry` and, for a directory, its whole subtree: only what the
/// product or the OS keeps is pruned (`.git`, `.DS_Store`); a user's dotfile is the user's
/// material. In a personal folder the product's own root items (`MEMORY.md`, `generated/`,
/// `uploads/`, `notes/`, `archive/`, `compactions/`) are never watched — `archive/` holds only what
/// the assistant retired and `compactions/` only its compaction dumps — and the `shared/` catalogue
/// ([`is_owner_personal_folder`]) is product material only in the folder that holds it. A plans
/// folder has none of those product areas, so only `.DS_Store` and `.git` directories are skipped.
///
/// This predicate and [`Rules`] define the watched material: [`scan`] and
/// [`personal_folder_picture`] both walk through [`watched_walk`]. The sibling enumerations
/// ([`crate::tools::custom`], `research_cleanup`) are named here so a new product-owned path lands
/// in both places.
fn is_skipped(entry: &ignore::DirEntry, owner_folder: bool, kind: FolderKind) -> bool {
    if entry.depth() == 0 {
        return false; // the watched root itself
    }
    let Some(name) = entry.file_name().to_str() else {
        return false;
    };
    if name == ".DS_Store" {
        return true;
    }
    if name == ".git" && entry.file_type().is_some_and(|t| t.is_dir()) {
        return true;
    }
    if kind == FolderKind::Personal && entry.depth() == 1 {
        if name == crate::prompt::MEMORY_FILE {
            return true;
        }
        if entry.file_type().is_some_and(|t| t.is_dir()) {
            if crate::users::PRODUCT_DIRS.contains(&name) {
                return true;
            }
            if name == crate::users::SHARED_DIR && owner_folder {
                return true;
            }
        }
    }
    false
}

const MAX_PICTURED_FOLDERS: usize = 40;

/// A folder's own git ignore rules for one observation: what git would ignore inside this folder by
/// the rules that live in it, so a folder holding no repository hides nothing. The index outranks a
/// rule; hiding fails open. A plans folder hides nothing — its files are all watched material.
#[derive(Clone)]
struct Rules {
    root: PathBuf,
    kind: FolderKind,
    state: Arc<Mutex<RulesState>>,
}

#[derive(Default)]
struct RulesState {
    matchers: HashMap<PathBuf, IncrementalIgnore>,
    governing: HashMap<PathBuf, Option<PathBuf>>,
    /// Repository → the paths its index tracks; `None` when git cannot answer.
    tracked: HashMap<PathBuf, Option<BTreeSet<String>>>,
}

impl Rules {
    fn new(root: &Path, kind: FolderKind) -> Self {
        Self {
            root: root.to_path_buf(),
            kind,
            state: Arc::new(Mutex::new(RulesState::default())),
        }
    }

    /// Whether the walk should hide `entry`, so report and picture cannot disagree.
    fn hides(&self, entry: &ignore::DirEntry) -> bool {
        let Ok(rel) = entry.path().strip_prefix(&self.root) else {
            return false;
        };
        if rel.as_os_str().is_empty() {
            return false;
        }
        self.hidden(rel, entry.file_type().is_some_and(|t| t.is_dir()))
    }

    fn hidden(&self, rel: &Path, is_dir: bool) -> bool {
        if self.kind == FolderKind::Plans {
            return false;
        }
        self.state
            .lock()
            .unwrap_poison()
            .hidden(&self.root, rel, is_dir)
    }
}

/// The one walk over `rules`' folder: [`scan`] and [`personal_folder_picture`] both use it, so the
/// report and the picture can never watch different material.
fn watched_walk(rules: &Rules) -> ignore::Walk {
    let kind = rules.kind;
    let owner_folder = kind == FolderKind::Personal && is_owner_personal_folder(&rules.root);
    let walk_rules = rules.clone();
    WalkBuilder::new(&rules.root)
        .standard_filters(false)
        .follow_links(false)
        .filter_entry(move |entry| {
            !is_skipped(entry, owner_folder, kind) && !walk_rules.hides(entry)
        })
        .build()
}

impl RulesState {
    /// Whether `rel` is hidden: a rule excludes it and git does not track it.
    fn hidden(&mut self, root: &Path, rel: &Path, is_dir: bool) -> bool {
        if self.excluded(root, rel, is_dir) && self.tracked(root, rel, is_dir) == Some(false) {
            return true;
        }
        // A directory above `rel` can be hidden by a different repository.
        let Some(governing) = self.repository(root, rel) else {
            return false;
        };
        let mut above = rel.parent();
        while let Some(dir) = above.filter(|dir| !dir.as_os_str().is_empty()) {
            if self.repository(root, dir).as_deref() != Some(governing.as_path())
                && self.excluded(root, dir, true)
                && self.tracked(root, dir, true) == Some(false)
            {
                return true;
            }
            above = dir.parent();
        }
        false
    }

    /// Whether the rules alone exclude `rel` — no index, so a path the folder lost is judged alike.
    fn excluded(&mut self, root: &Path, rel: &Path, is_dir: bool) -> bool {
        let Some(repo) = self.repository(root, rel) else {
            return false;
        };
        let in_repo = rel.strip_prefix(&repo).unwrap_or(rel);
        self.matchers
            .entry(repo.clone())
            .or_insert_with(|| build_matcher(&root.join(&repo)))
            .matched(in_repo, is_dir)
            .is_ignore()
    }

    /// Whether git tracks `rel` (or, for a directory, anything beneath it).
    fn tracked(&mut self, root: &Path, rel: &Path, is_dir: bool) -> Option<bool> {
        let repo = self.repository(root, rel)?;
        let tracked = self
            .tracked
            .entry(repo.clone())
            .or_insert_with(|| load_tracked(&root.join(&repo)))
            .as_ref()?;
        let key = slash_path(rel.strip_prefix(&repo).unwrap_or(rel))?;
        if tracked.contains(&key) {
            return Some(true);
        }
        if !is_dir {
            return Some(false);
        }
        let prefix = format!("{key}/");
        Some(
            tracked
                .range(prefix.clone()..)
                .next()
                .is_some_and(|path| path.starts_with(&prefix)),
        )
    }

    /// The closest directory at or above `rel`'s parent holding a `.git` entry, never above `root`
    /// — `None` outside every repository. Cached per level, so the walk asks once per directory.
    fn repository(&mut self, root: &Path, rel: &Path) -> Option<PathBuf> {
        let dir = rel.parent().unwrap_or(Path::new("")).to_path_buf();
        if let Some(known) = self.governing.get(&dir) {
            return known.clone();
        }
        let found = if crate::git::commands::is_git_repo(&root.join(&dir)) {
            Some(dir.clone())
        } else if dir.as_os_str().is_empty() {
            None
        } else {
            self.repository(root, &dir)
        };
        self.governing.insert(dir, found.clone());
        found
    }
}

/// One repository's rules: `standard_filters(false)` turns off parents, global excludes, `.ignore`
/// files and the hidden class, while `require_git` stays at its default so `.gitignore` and
/// `.git/info/exclude` apply exactly where git applies them.
fn build_matcher(repo: &Path) -> IncrementalIgnore {
    let mut builder = WalkBuilder::new(repo);
    builder
        .standard_filters(false)
        .git_ignore(true)
        .git_exclude(true);
    builder
        .build_matchers()
        .pop()
        .expect("a walk root always yields its matcher")
}

fn load_tracked(repo: &Path) -> Option<BTreeSet<String>> {
    let Some(tracked) = crate::git::commands::tracked_paths(repo) else {
        tracing::debug!(
            repo = %repo.display(),
            "personal-workspace repository index unreadable — its ignored paths stay visible"
        );
        return None;
    };
    Some(tracked.into_iter().collect())
}

/// `path`'s components joined by `/` — the spelling git prints and always uses, so a tracked set
/// and a walked path compare the same on every platform. `None` for a non-UTF-8 path.
fn slash_path(path: &Path) -> Option<String> {
    let mut out = String::new();
    for component in path.components() {
        if !out.is_empty() {
            out.push('/');
        }
        out.push_str(component.as_os_str().to_str()?);
    }
    Some(out)
}

/// The session-start picture of `root`: its immediate folders with their file counts. No path is
/// named and no contents are read — metadata alone; `None` when `root` does not exist yet or holds
/// nothing of the user's, silent rather than empty.
pub(crate) fn personal_folder_picture(root: &Path) -> Option<String> {
    if let Err(e) = std::fs::read_dir(root) {
        if e.kind() == std::io::ErrorKind::NotFound {
            return None; // not created yet is not a fault
        }
        tracing::warn!(root = %root.display(), error = %e, "personal-workspace folder unreadable");
        return None;
    }
    let rules = Rules::new(root, FolderKind::Personal);
    let mut folders: BTreeMap<String, usize> = BTreeMap::new();
    let mut root_files = 0usize;
    for result in watched_walk(&rules) {
        let entry = match result {
            Ok(entry) => entry,
            Err(e) => {
                tracing::warn!(error = %e, "personal-workspace walk error");
                continue;
            }
        };
        if entry.depth() == 0 {
            continue; // the folder itself
        }
        let path = entry.path();
        let Ok(rel) = path.strip_prefix(root) else {
            continue;
        };
        let Some(rel) = rel.to_str() else {
            continue; // a non-UTF-8 path is not material the report carries either
        };
        let Ok(meta) = std::fs::metadata(path).or_else(|_| std::fs::symlink_metadata(path)) else {
            continue; // an entry whose metadata cannot be read is not counted
        };
        if meta.is_dir() {
            // A real child directory is the user's folder even when it holds nothing.
            if entry.depth() == 1 && entry.file_type().is_some_and(|t| t.is_dir()) {
                folders.entry(rel.to_string()).or_default();
            }
            continue;
        }
        match rel.split_once(std::path::MAIN_SEPARATOR) {
            Some((folder, _)) => *folders.entry(folder.to_string()).or_default() += 1,
            None => root_files += 1,
        }
    }
    if folders.is_empty() && root_files == 0 {
        return None; // only kept-aside areas, or nothing at all
    }
    Some(render_personal_folder_lines(&folders, root_files))
}

fn counted(n: usize, noun: &str) -> String {
    if n == 1 {
        format!("1 {noun}")
    } else {
        format!("{n} {noun}s")
    }
}

/// One `- <name>/ — <n> files` line per folder, capped at [`MAX_PICTURED_FOLDERS`].
fn render_personal_folder_lines(folders: &BTreeMap<String, usize>, root_files: usize) -> String {
    let mut out = String::new();
    for (name, count) in folders.iter().take(MAX_PICTURED_FOLDERS) {
        let _ = writeln!(out, "- {name}/ — {}", counted(*count, "file"));
    }
    let left = folders.len().saturating_sub(MAX_PICTURED_FOLDERS);
    if left > 0 {
        let _ = writeln!(out, "…and {} not named", counted(left, "folder"));
    }
    let _ = write!(
        out,
        "{} directly in the folder",
        counted(root_files, "file")
    );
    out
}

/// The path below the userspaces root when `path` lies inside it, compared canonically because
/// `Path::starts_with` is lexical and a storage root behind a symlink (macOS's `/tmp` →
/// `/private/tmp`) would never match a raw prefix.
fn under_userspaces(path: &Path) -> Option<PathBuf> {
    let root = crate::stored_workspace_path(&crate::users::userspaces_root());
    crate::stored_workspace_path(path)
        .strip_prefix(root)
        .ok()
        .map(Path::to_path_buf)
}

/// The account whose personal folder `path` is or lies in.
fn personal_account_in(path: &Path) -> Option<String> {
    under_userspaces(path)?
        .components()
        .next()?
        .as_os_str()
        .to_str()
        .map(str::to_string)
}

/// Whether `root` is the owner's own personal folder, whose `shared/` is product material. Only the
/// owner's own folder counts — a guest's own `shared/` stays watched — and the path is taken as it
/// stands rather than canonically on purpose: canonicalizing moves an account folder that is itself
/// a link out of the userspaces tree, which would stop pruning the catalogue that does live there.
fn is_owner_personal_folder(root: &Path) -> bool {
    let Ok(rel) = root.strip_prefix(crate::users::userspaces_root()) else {
        return false;
    };
    let mut parts = rel.components();
    let account = parts.next().and_then(|c| c.as_os_str().to_str());
    parts.next().is_none() && account.is_some_and(crate::users::is_admin_name)
}

/// Dig the offending path out of an `ignore` walk error: it lives in the public `WithPath` variant,
/// wrapped by `WithLineNumber`/`WithDepth`, as `ignore` 0.4.33 exposes no `path()` accessor.
fn error_path(err: &ignore::Error) -> Option<&Path> {
    match err {
        ignore::Error::WithPath { path, .. } => Some(path),
        ignore::Error::WithLineNumber { err, .. } | ignore::Error::WithDepth { err, .. } => {
            error_path(err)
        }
        _ => None,
    }
}

/// The previous entries a walk error at `rel` must preserve: `rel` itself (a file) and, when `rel`
/// is a directory, every key beneath it. Snapshot keys are platform-native relative paths, so the
/// directory boundary is `rel` plus the platform separator; a sibling like `rel.txt` is not swept
/// in.
fn frozen<'a>(
    previous: &'a Snapshot,
    rel: &str,
    sep: char,
) -> impl Iterator<Item = (&'a String, &'a FileState)> {
    let prefix = format!("{rel}{sep}");
    previous.get_key_value(rel).into_iter().chain(
        previous
            .range(prefix.clone()..)
            .take_while(move |(path, _)| path.starts_with(&prefix)),
    )
}

/// Copy `rel`'s previous state — and, for a directory prefix, every previous entry beneath it —
/// into `out`, so a transient walk error can never read as the user deleting files.
fn freeze(previous: Option<&Snapshot>, rel: &str, out: &mut Snapshot) {
    let Some(previous) = previous else {
        return;
    };
    for (path, state) in frozen(previous, rel, std::path::MAIN_SEPARATOR) {
        out.insert(path.clone(), state.clone());
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Scan {
    Report,
    Refresh,
    /// The establishment's walk: [`Scan::Refresh`] plus an unreadable baseline re-fingerprinted.
    Whole,
}

impl Scan {
    fn stores(self) -> bool {
        !matches!(self, Self::Report)
    }
}

/// Walk `root` and fingerprint every entry, reusing a stored digest when size and stamp match;
/// `None` when the walk fails open. Directories are not entries of their own, so an added empty
/// directory is not reported; the walk never descends into a symlink, so replacing a real directory
/// with a link reports the files behind it as removed.
fn scan(root: &Path, previous: Option<&Snapshot>, mode: Scan, rules: &Rules) -> Option<Snapshot> {
    let stores = mode.stores();
    if std::fs::read_dir(root).is_err() {
        // Fail open — no report, no baseline, and never a blocked turn.
        tracing::warn!(root = %root.display(), "personal-workspace folder unreadable");
        return None;
    }
    let mut out = Snapshot::new();
    let whole_walk = mode == Scan::Whole;
    let stop = crate::shutdown::shutdown_token();
    for result in watched_walk(rules) {
        // A forced stop gives up a whole-folder walk rather than hold the exit.
        if whole_walk && stop.is_cancelled() {
            return None;
        }
        let entry = match result {
            Ok(entry) => entry,
            Err(e) => {
                // A root-level walk error means the folder itself went unreadable — fail open.
                if e.depth() == Some(0) {
                    return None;
                }
                // A deeper error misses that path (for a directory: its subtree) — freeze it.
                let Some(rel) = error_path(&e)
                    .and_then(|path| path.strip_prefix(root).ok())
                    .and_then(Path::to_str)
                else {
                    // The path is unrecoverable, so what was missed is unknowable — fail open.
                    tracing::warn!(error = %e, "personal-workspace walk error without a path");
                    return None;
                };
                tracing::warn!(
                    path = %rel,
                    error = %e,
                    "personal-workspace walk error — freezing its previous state"
                );
                freeze(previous, rel, &mut out);
                continue;
            }
        };
        if entry.depth() == 0 {
            continue;
        }
        let path = entry.path();
        let Ok(rel) = path.strip_prefix(root) else {
            continue;
        };
        let Some(rel) = rel.to_str() else {
            continue; // a non-UTF-8 path cannot be listed or diffed
        };
        // `std::fs::metadata` follows symlinks, so a symlinked file is fingerprinted by its target.
        let meta = std::fs::metadata(path).or_else(|_| std::fs::symlink_metadata(path));
        let Ok(meta) = meta else {
            tracing::warn!(
                path = %path.display(),
                "personal-workspace entry metadata unreadable — freezing its previous state"
            );
            freeze(previous, rel, &mut out);
            continue;
        };
        if meta.is_dir() {
            continue; // directories are implied by the paths below them
        }
        let size = meta.len();
        let mtime = mtime_ns(&meta);
        let digest = if meta.is_file() {
            match previous.and_then(|prev| prev.get(rel)) {
                Some(prev)
                    if prev.size == size && prev.mtime_ns == mtime && mtime != STAMP_UNKNOWN =>
                {
                    prev.digest
                }
                // A report keeps nothing, and `diff` consults no digest for an added or resized
                // path.
                None if !stores => None,
                Some(prev) if !stores && prev.size != size => None,
                _ if size > HASH_MAX_BYTES => None,
                // A moved stamp, or none reported, is decided by content.
                _ => digest_of(path),
            }
        } else {
            None
        };
        out.insert(
            rel.to_string(),
            FileState {
                size,
                mtime_ns: mtime,
                digest,
            },
        );
    }
    Some(out)
}

#[derive(Debug, Default)]
struct Changes {
    added: Vec<String>,
    changed: Vec<String>,
    removed: Vec<String>,
}

/// Classify `current` against `previous` (a rename shows as removed + added). A path in both is
/// `changed` when its size differs or its digest says otherwise; a missing digest (either side) is
/// reported rather than skipped, because missing a real edit is the worse failure.
///
/// A recorded path the walk no longer produces is `removed` unless the folder's rules hide it
/// ([`Rules::hidden`]); a tracked path is never hidden, so deleting one is still reported.
fn diff(previous: &Snapshot, current: &Snapshot, rules: &Rules) -> Changes {
    let mut changes = Changes::default();
    for (path, cur) in current {
        match previous.get(path) {
            None => changes.added.push(path.clone()),
            Some(prev) => {
                let same_content = matches!(
                    (prev.digest, cur.digest),
                    (Some(before), Some(after)) if before == after
                );
                let moved = prev.mtime_ns != cur.mtime_ns
                    || prev.mtime_ns == STAMP_UNKNOWN
                    || cur.mtime_ns == STAMP_UNKNOWN;
                if prev.size != cur.size || (moved && !same_content) {
                    changes.changed.push(path.clone());
                }
            }
        }
    }
    for path in previous.keys() {
        if !current.contains_key(path) && !rules.hidden(Path::new(path), false) {
            changes.removed.push(path.clone());
        }
    }
    changes
}

const MAX_LISTED_ENTRIES: usize = 40;

const MAX_BLOCK_CHARS: usize = 2 * 1024;

/// Hard byte guard for the rendered lines: UTF-8 takes at most four bytes per character, so a
/// block within [`MAX_BLOCK_CHARS`] always fits.
const MAX_BLOCK_BYTES: usize = MAX_BLOCK_CHARS * 4;

/// Render the change block with `asset`, or `None` when nothing changed.
fn render(changes: &Changes, asset: &str) -> Option<String> {
    let groups = [
        ("added: ", &changes.added),
        ("changed: ", &changes.changed),
        ("removed: ", &changes.removed),
    ];
    let total: usize = groups.iter().map(|(_, list)| list.len()).sum();
    if total == 0 {
        return None;
    }

    let mut lines = String::new();
    let mut chars = 0usize;
    let mut shown = 0usize;
    let mut capped = false;
    for (label, list) in groups {
        let mut names: Vec<&str> = Vec::new();
        let mut cost = chars;
        for name in list {
            if shown >= MAX_LISTED_ENTRIES {
                capped = true;
                break;
            }
            let add = name.chars().count()
                + if names.is_empty() {
                    label.chars().count() + 1
                } else {
                    2
                };
            if cost + add > MAX_BLOCK_CHARS {
                capped = true;
                break;
            }
            cost += add;
            names.push(name);
            shown += 1;
        }
        if !names.is_empty() {
            let line = format!("{label}{}", names.join(", "));
            chars += line.chars().count() + 1;
            let _ = writeln!(lines, "{line}");
        }
        if capped {
            break;
        }
    }
    // Hard byte guard: a block within MAX_BLOCK_CHARS characters always fits.
    if lines.len() > MAX_BLOCK_BYTES {
        lines = crate::util::truncate_bytes(&lines, MAX_BLOCK_BYTES).to_string();
    }
    if total > shown {
        let _ = write!(lines, "…and {} more", total - shown);
    }

    let template = crate::prompt::load_prompt(asset);
    Some(crate::prompt::substitute(
        &template,
        &[("{{changes}}", lines.trim_end())],
    ))
}

/// Prepend the between-turns change report to `msg`: the Assistant's personal-workspace report or
/// the Manager's workspace plans-folder report; unchanged for other roles and when there is nothing
/// to say. This is the only prepend site the message-append path uses, and it resolves the folder
/// through [`watched_folder`] exactly like [`refresh_after_turn`], so the block can only describe a
/// folder whose baseline is also the one being advanced.
pub(crate) async fn prepend_changes(
    msg: &str,
    workspace: &Workspace,
    role: &Role,
    conversation_id: &str,
) -> String {
    let Some((agent_id, root, kind)) = watched_folder(workspace, role, true, conversation_id).await
    else {
        return msg.to_string();
    };
    prepend_for(msg, &agent_id, root, kind).await
}

/// The watched folder of `role` — its conversation key, root and kind: the Assistant's personal
/// folder or a workspace's plans folder. `create_plans` creates a missing plans folder (prepend);
/// without it a folder the product never created is left alone (refresh). `None` for other roles
/// or when the folder cannot be resolved.
async fn watched_folder(
    workspace: &Workspace,
    role: &Role,
    create_plans: bool,
    conversation_id: &str,
) -> Option<(String, PathBuf, FolderKind)> {
    match role {
        Role::Assistant => {
            let user_name = personal_account_of(workspace)?;
            Some((
                conversation_id.to_string(),
                crate::users::personal_workspace_path(&user_name),
                FolderKind::Personal,
            ))
        }
        Role::Manager => {
            let root = if create_plans {
                // A failure to create fails open.
                crate::plans::ensure_for(workspace).await.ok()??
            } else {
                crate::plans::folder_for(workspace)?
            };
            Some((conversation_id.to_string(), root, FolderKind::Plans))
        }
        _ => None,
    }
}

/// Prepend the report for one folder whose baseline is stored under `agent_id`.
async fn prepend_for(msg: &str, agent_id: &str, root: PathBuf, kind: FolderKind) -> String {
    // The first observation is still walking: report nothing rather than a delta from an unsettled
    // baseline.
    if ESTABLISHING.lock().unwrap_poison().contains_key(agent_id) {
        return msg.to_string();
    }
    let Some(Some(stored)) = crate::session::store()
        .personal_changes_baseline(agent_id)
        .await
    else {
        return msg.to_string();
    };
    let scanned = tokio::task::spawn_blocking(move || {
        let previous: Snapshot = match serde_json::from_str(&stored) {
            Ok(previous) => previous,
            Err(e) => {
                tracing::warn!(%e, "Unparseable personal-changes baseline — skipping the report");
                return None;
            }
        };
        // One `Rules` for the whole observation: the walk and the removal filter judge alike.
        let rules = Rules::new(&root, kind);
        let current = scan(&root, Some(&previous), Scan::Report, &rules)?;
        Some(diff(&previous, &current, &rules))
    })
    .await;
    let Some(Some(changes)) = scanned.ok() else {
        return msg.to_string();
    };
    match render(&changes, kind.changes_asset()) {
        Some(block) => format!("{block}\n\n{msg}"),
        None => msg.to_string(),
    }
}

/// Absorb into the baseline whatever the product itself did inside a watched folder, so a later
/// report cannot blame the user for it. Gated: only a recorded turn of the Assistant (its personal
/// folder) or a Manager (its workspace's plans folder).
pub(crate) async fn refresh_after_turn(
    role: &Role,
    workspace: &Workspace,
    recorded: bool,
    conversation_id: &str,
) {
    if !recorded {
        return;
    }
    let Some((agent_id, root, kind)) =
        watched_folder(workspace, role, false, conversation_id).await
    else {
        return;
    };
    refresh(&agent_id, root, kind).await;
}

fn personal_account_of(workspace: &Workspace) -> Option<String> {
    let user_name = personal_account_in(Path::new(&workspace.path))
        .or_else(|| crate::users::personal_user_name(&workspace.name).map(str::to_string))?;
    crate::users::is_valid_personal_user_name(&user_name).then_some(user_name)
}

/// Refresh the stored baseline for one watched folder; the write lands on the baseline's own child
/// row, so an account with no metadata row never gets a phantom one — and is not walked at all. A
/// baseline that is missing or unreadable hands off to [`establish`].
async fn refresh(agent_id: &str, root: PathBuf, kind: FolderKind) {
    // A turn ending during the first observation is absorbed by its next walk.
    if request_another_walk(agent_id) {
        return;
    }
    match refresh_plan(agent_id).await {
        RefreshPlan::Skip => {}
        RefreshPlan::Establish => establish(agent_id.to_string(), root, kind),
        RefreshPlan::Observe(stored) => {
            match observe(root.clone(), Some(stored), Scan::Refresh, kind).await {
                Observation::Fresh(json) => store_baseline(agent_id, &json).await,
                Observation::Settled => {}
                Observation::Unusable => establish(agent_id.to_string(), root, kind),
            }
        }
    }
}

/// What one refresh pass does from the baseline stored under `agent_id`.
enum RefreshPlan {
    /// No `session_metadata` row: the baseline could never be recorded.
    Skip,
    /// The session has no baseline yet: fingerprint the folder from scratch.
    Establish,
    /// Walk incrementally against the stored baseline.
    Observe(String),
}

async fn refresh_plan(agent_id: &str) -> RefreshPlan {
    match crate::session::store()
        .personal_changes_baseline(agent_id)
        .await
    {
        None => RefreshPlan::Skip,
        Some(None) => RefreshPlan::Establish,
        Some(Some(stored)) => RefreshPlan::Observe(stored),
    }
}

/// Fingerprint a watched folder for the first time, off the reply path; [`ESTABLISHING`] keeps a
/// burst of turns from stacking whole-folder walks and records that a turn ended since the last
/// walk, so one more (incremental) walk runs before the window closes.
fn establish(agent_id: String, root: PathBuf, kind: FolderKind) {
    let establishing = {
        let mut establishing = ESTABLISHING.lock().unwrap_poison();
        if let Some(in_flight) = establishing.get_mut(&agent_id) {
            in_flight.again = true;
            return;
        }
        let owner = NEXT_OWNER.fetch_add(1, Ordering::Relaxed);
        establishing.insert(
            agent_id.clone(),
            InFlight {
                again: false,
                owner,
            },
        );
        Establishing {
            key: agent_id.clone(),
            owner,
        }
    };
    tokio::spawn(async move {
        let owner = establishing.owner;
        // Compare against what is stored NOW, keeping an observed folder on the incremental walk.
        let Some(mut previous) = crate::session::store()
            .personal_changes_baseline(&agent_id)
            .await
        else {
            return; // no metadata row: there would be nothing to record
        };
        loop {
            // A walk that stores nothing still owes the window a last check.
            if let Observation::Fresh(json) =
                observe(root.clone(), previous.clone(), Scan::Whole, kind).await
            {
                store_baseline(&agent_id, &json).await;
                previous = Some(json);
            }
            if !take_again_or_finish(&agent_id, owner) {
                return;
            }
        }
    });
}

/// One watched folder's first observation in flight, and whether a turn has ended since its last
/// walk.
struct InFlight {
    /// A turn ended since the last walk, so one more observation is owed.
    again: bool,
    owner: u64,
}

static ESTABLISHING: std::sync::Mutex<BTreeMap<String, InFlight>> =
    std::sync::Mutex::new(BTreeMap::new());

/// Hands each observation the token that owns its [`ESTABLISHING`] mark.
static NEXT_OWNER: AtomicU64 = AtomicU64::new(0);

/// If an observation is in flight, record that a turn has ended since its last walk.
fn request_another_walk(key: &str) -> bool {
    let mut establishing = ESTABLISHING.lock().unwrap_poison();
    match establishing.get_mut(key) {
        Some(in_flight) => {
            in_flight.again = true;
            true
        }
        None => false,
    }
}

/// Under one lock: `true` while `owner`'s observation must keep observing, `false` when the window
/// can close, which also clears the mark.
fn take_again_or_finish(key: &str, owner: u64) -> bool {
    let mut establishing = ESTABLISHING.lock().unwrap_poison();
    match establishing.get_mut(key) {
        Some(in_flight) if in_flight.owner != owner => false,
        Some(in_flight) if in_flight.again => {
            in_flight.again = false;
            true
        }
        Some(_) => {
            establishing.remove(key);
            false
        }
        None => false,
    }
}

/// Clears the [`ESTABLISHING`] mark it set however the observation ends — window closing, an early
/// return, a panic, or a runtime that drops the spawned future — or the account would stay silent
/// and never get a baseline.
struct Establishing {
    key: String,
    owner: u64,
}

impl Drop for Establishing {
    fn drop(&mut self) {
        let mut establishing = ESTABLISHING.lock().unwrap_poison();
        if establishing
            .get(&self.key)
            .is_some_and(|in_flight| in_flight.owner == self.owner)
        {
            establishing.remove(&self.key);
        }
    }
}

enum Observation {
    Fresh(String),
    Settled,
    /// The stored baseline cannot be read, so the folder must be fingerprinted from scratch.
    Unusable,
}

/// `stored` is the baseline the walk compares against; `None` makes this the first observation.
async fn observe(
    root: PathBuf,
    stored: Option<String>,
    mode: Scan,
    kind: FolderKind,
) -> Observation {
    tokio::task::spawn_blocking(move || {
        let previous: Snapshot = match stored.as_deref() {
            None => Snapshot::new(),
            Some(stored) => match serde_json::from_str(stored) {
                Ok(previous) => previous,
                Err(e) => {
                    tracing::warn!(%e, "Unreadable personal-changes baseline");
                    if mode != Scan::Whole {
                        return Observation::Unusable;
                    }
                    Snapshot::new()
                }
            },
        };
        // `None` is an unwalkable folder (already warned about inside `scan`).
        let Some(current) = scan(&root, Some(&previous), mode, &Rules::new(&root, kind)) else {
            return Observation::Settled;
        };
        let json = match serde_json::to_string(&current) {
            Ok(json) => json,
            Err(e) => {
                tracing::warn!(%e, "Failed to serialize personal-changes baseline");
                return Observation::Settled;
            }
        };
        if stored.as_deref() == Some(json.as_str()) {
            Observation::Settled
        } else {
            Observation::Fresh(json)
        }
    })
    .await
    .unwrap_or(Observation::Settled)
}

async fn store_baseline(agent_id: &str, json: &str) {
    if let Err(e) = crate::session::store()
        .update_personal_changes(agent_id, json)
        .await
    {
        tracing::warn!(
            agent_id = %agent_id,
            error = %e,
            "Failed to persist personal-changes baseline"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn refresh_starts_a_first_observation_for_a_session_without_a_baseline() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let store = crate::session::store();

        let absent = format!("personal_changes_absent_{}", crate::generate_id());
        assert!(matches!(refresh_plan(&absent).await, RefreshPlan::Skip));

        let fresh = format!("personal_changes_fresh_{}", crate::generate_id());
        let stored = format!("personal_changes_stored_{}", crate::generate_id());
        for id in [&fresh, &stored] {
            store
                .conn
                .execute(
                    "INSERT INTO session_metadata (agent_id, last_activity, message_count) \
                     VALUES (?1, ?2, 0)",
                    crate::db::params![id.as_str(), crate::db::now()],
                )
                .await
                .expect("seed session metadata");
        }
        store
            .conn
            .execute(
                "INSERT INTO session_personal_changes (agent_id, baseline) VALUES (?1, ?2)",
                crate::db::params![stored.as_str(), "{}"],
            )
            .await
            .expect("seed baseline");

        assert!(matches!(refresh_plan(&fresh).await, RefreshPlan::Establish));
        assert!(matches!(
            refresh_plan(&stored).await,
            RefreshPlan::Observe(baseline) if baseline == "{}"
        ));

        for id in [&fresh, &stored] {
            store
                .conn
                .execute(
                    "DELETE FROM session_metadata WHERE agent_id = ?1",
                    crate::db::params![id.as_str()],
                )
                .await
                .expect("cleanup session metadata");
        }
    }

    #[test]
    fn freeze_preserves_a_directory_subtree_and_its_exact_entry() {
        let state = FileState {
            size: 1,
            mtime_ns: 0,
            digest: None,
        };
        for sep in ['/', '\\'] {
            let a = format!("dir{sep}a.txt");
            let b = format!("dir{sep}sub{sep}b");
            let previous: Snapshot = ["dir", &a, &b, "dir.txt", "other"]
                .into_iter()
                .map(|path| (path.to_string(), state.clone()))
                .collect();

            let mut got: Vec<&str> = frozen(&previous, "dir", sep)
                .map(|(path, _)| path.as_str())
                .collect();
            got.sort_unstable();
            let mut want = vec!["dir", a.as_str(), b.as_str()];
            want.sort_unstable();
            assert_eq!(got, want);
        }

        let previous: Snapshot = ["dir", "dir.txt"]
            .into_iter()
            .map(|path| (path.to_string(), state.clone()))
            .collect();
        let mut out = Snapshot::new();
        freeze(Some(&previous), "dir", &mut out);
        assert!(out.contains_key("dir"));
    }
}
