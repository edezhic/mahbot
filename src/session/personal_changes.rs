//! Between-turns change report for a user's personal workspace: what was added, changed
//! or removed there between turns, at the head of the message every Assistant turn
//! answers ([`prepend_changes`]) — an automation's, a notice's or a delegation's
//! included — so it never answers from stale knowledge.
//!
//! The observed state is a row of its own, `session_personal_changes`, a child of the
//! Assistant's `session_metadata` row ([`crate::address::AgentAddress::Assistant`]), written
//! only when it changes and deleted with that row — never inside the watched folder,
//! which stays the user's alone. [`refresh_after_turn`] rewrites it at the end of the
//! Assistant's own turn, so it absorbs everything that moved during that turn, the
//! product's writes and equally a user edit made meanwhile. Telling writers apart would
//! cost more than that window is worth, and the block never claims the user made a
//! change; between turns the report is exact.
//!
//! Cost: one plain walk per observation, carrying size and mtime so an unchanged file is
//! never read ([`scan`] says what is read, [`diff`] what that decides). Tens of thousands
//! of entries measure ~0.12–0.15 s; a turn pays one walk on the reply path and one at its
//! end, reading content only for files whose stamp moved. The folder's first observation
//! does read every file once ([`establish`]) and the account gets no block while it runs.
//!
//! What the folder's own git rules exclude is not the user's material: [`Rules`] answers
//! that while the set is gathered, so an ignored path never enters the delta and never
//! reads as removed. The session-start `<workspace-structure>` picture
//! ([`personal_folder_picture`]) walks the same predicate ([`is_skipped`]) and rules, so
//! the two blocks can never describe different material.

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

/// One entry's fingerprint. `digest` is `None` when the content was not read (a newly
/// seen path) or could not be (above [`HASH_MAX_BYTES`], an I/O error, not a regular
/// file); [`diff`] says what that means.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct FileState {
    size: u64,
    mtime_ns: i64,
    digest: Option<u64>,
}

/// Relative path → fingerprint. `BTreeMap` keeps the JSON stable, so "did anything move?"
/// is a string comparison.
type Snapshot = BTreeMap<String, FileState>;

/// Files at or below this size are hashed whole; a larger one is judged by its stamp
/// alone, so multi-gigabyte blobs are never read. The price: a mere touch of such a file
/// reads as a change — the lesser evil against missing a real edit deep inside one.
const HASH_MAX_BYTES: u64 = 64 * 1024 * 1024;

/// Read buffer for streaming a file through the hasher.
const READ_BUFFER_BYTES: usize = 64 * 1024;

/// A stamp the platform refused to report. Not a fact about the file, so it can never
/// decide a comparison: such a file is read and its content decides.
const STAMP_UNKNOWN: i64 = i64::MIN;

/// Hash the whole content of `path` — never the mtime or size. The first 8 bytes of
/// SHA-256 tell one revision from another far beyond what a folder can hold and keep the
/// baseline small. `None` on any I/O error.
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

/// A file's mtime in nanoseconds since the epoch, or [`STAMP_UNKNOWN`] when the platform
/// reports none (a stamp before 1970, or one outside `i64`).
fn mtime_ns(meta: &std::fs::Metadata) -> i64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .and_then(|d| i64::try_from(d.as_nanos()).ok())
        .unwrap_or(STAMP_UNKNOWN)
}

/// Whether the walker should skip `entry` and, for a directory, its whole subtree. Only
/// what the product or the OS keeps there is pruned at any depth: `.git`, `.compaction` and
/// macOS's `.DS_Store`. A user's dotfile (`.env`, `.gitignore`, `.config/`) is the user's
/// material, reported unless the folder's git rules hide it ([`Rules`]); the product's own
/// root items (`MEMORY.md`, `generated/`, `uploads/`, `notes/`, `archive/`) are never
/// watched — `archive/` holds only what the assistant retired, so a move into it is
/// bookkeeping, not a change.
///
/// This predicate and [`Rules`] together define the user's file material in a personal
/// folder: [`scan`] and [`personal_folder_picture`] both walk through them. The `shared/`
/// catalogue ([`is_owner_personal_folder`]) is product material only in the folder that
/// holds it; the sibling enumerations ([`crate::tools::custom`], `research_cleanup`) are
/// named here so a new product-owned path lands in both places.
fn is_skipped(entry: &ignore::DirEntry, owner_folder: bool) -> bool {
    if entry.depth() == 0 {
        return false; // the watched root itself
    }
    let Some(name) = entry.file_name().to_str() else {
        return false;
    };
    if name == ".DS_Store" {
        return true;
    }
    if matches!(name, ".git" | ".compaction") && entry.file_type().is_some_and(|t| t.is_dir()) {
        return true;
    }
    if entry.depth() == 1 {
        if name == crate::prompt::MEMORY_FILE {
            return true;
        }
        if entry.file_type().is_some_and(|t| t.is_dir()) {
            if matches!(name, "generated" | "uploads" | "notes" | "archive") {
                return true;
            }
            // The custom-tool catalogue lives in the owner's folder alone; elsewhere
            // `shared/` is that user's own material, whose edits must be reported.
            if name == "shared" && owner_folder {
                return true;
            }
        }
    }
    false
}

/// Hard cap on how many child folders the picture names; the rest are summarized as a
/// count, so the block never grows with the folder.
const MAX_PICTURED_FOLDERS: usize = 40;

/// A folder's own git ignore rules for one observation — a cheap clonable handle, since [`scan`]
/// hands a clone to its walk's entry filter and still asks the same cached answers for the delta.
///
/// What is hidden is what git would ignore inside this folder, by the rules that live in it:
/// every repository it holds contributes its `.gitignore` files and `.git/info/exclude` at the
/// boundaries git applies — a nested repository's rules replace the outer one's inside it, so
/// each gets a matcher of its own. Nothing above the folder applies (no parent `.gitignore`, no
/// `core.excludesFile`, no global or system excludes); `.ignore` files are not git rules and
/// hidden files are not an ignored class. A folder holding no repository hides nothing.
///
/// The index outranks a rule: a path git still tracks is never hidden, and hiding fails open —
/// an unreadable index leaves paths visible rather than risk dropping a tracked one. That index
/// is the only git this module runs, and only for a path a rule would hide.
///
/// Everything is built on first use and cached for this observation: a matcher never notices an
/// ignore file edited mid-observation; the next starts clean.
#[derive(Clone)]
struct Rules {
    root: PathBuf,
    state: Arc<Mutex<RulesState>>,
}

#[derive(Default)]
struct RulesState {
    /// Repository (folder-relative) → the matcher over its own rules.
    matchers: HashMap<PathBuf, IncrementalIgnore>,
    /// Directory → the repository governing it; `None` outside every repository. Asked once
    /// per directory, not per entry.
    governing: HashMap<PathBuf, Option<PathBuf>>,
    /// Repository → the paths its index tracks, repository-relative as git spells them.
    /// `None` when git could not answer.
    tracked: HashMap<PathBuf, Option<BTreeSet<String>>>,
}

impl Rules {
    fn new(root: &Path) -> Self {
        Self {
            root: root.to_path_buf(),
            state: Arc::new(Mutex::new(RulesState::default())),
        }
    }

    /// Whether the walk should hide `entry` — [`RulesState::hidden`] on its folder-relative
    /// path. Every walk prunes through this, so the report and the picture cannot disagree.
    /// An entry outside the folder (or the folder itself) is never hidden.
    fn hides(&self, entry: &ignore::DirEntry) -> bool {
        let Ok(rel) = entry.path().strip_prefix(&self.root) else {
            return false;
        };
        if rel.as_os_str().is_empty() {
            return false;
        }
        self.hidden(rel, entry.file_type().is_some_and(|t| t.is_dir()))
    }

    /// Whether `rel` (folder-relative) is hidden by the folder's own rules.
    fn hidden(&self, rel: &Path, is_dir: bool) -> bool {
        self.state
            .lock()
            .unwrap_poison()
            .hidden(&self.root, rel, is_dir)
    }
}

impl RulesState {
    /// Whether `rel` (folder-relative) is hidden: a path some repository's rules exclude and git
    /// does not track. A path git could not be asked about stays visible (see [`Rules`]).
    fn hidden(&mut self, root: &Path, rel: &Path, is_dir: bool) -> bool {
        if self.excluded(root, rel, is_dir) && self.tracked(root, rel, is_dir) == Some(false) {
            return true;
        }
        // A directory above `rel` can be hidden by a different repository than the one
        // governing `rel` (a nested repository inside a folder its enclosing one ignores),
        // and the walk prunes there. Only a directory whose repository differs is asked:
        // within one repository the matcher already weighed every ancestor.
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

    /// Whether the rules alone exclude `rel` — no index consulted, so a path the folder no
    /// longer holds is judged by the same rules that hid it.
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

    /// Whether git tracks `rel` (or, for a directory, anything beneath it); `None` when the
    /// index cannot be read.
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
        // A directory is kept when anything beneath it is tracked: its own entry is not in
        // the index, the files under it are.
        let prefix = format!("{key}/");
        Some(
            tracked
                .range(prefix.clone()..)
                .next()
                .is_some_and(|path| path.starts_with(&prefix)),
        )
    }

    /// The closest directory at or above `rel`'s parent holding a `.git` entry, never above
    /// `root` — `None` outside every repository. Cached per level, so the walk asks once per
    /// directory it enters.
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

/// The matcher for the rules inside one repository: `standard_filters(false)` turns off parents,
/// global excludes, `.ignore` files and the hidden class, while `require_git` stays at its
/// default so `.gitignore` and `.git/info/exclude` apply exactly where git applies them.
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

/// The paths `repo`'s index tracks, repository-relative as git spells them, or `None` when
/// git cannot answer (its own doc says what that covers).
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

/// `path`'s components joined by `/` — the spelling git prints and always uses, so a
/// tracked set and a walked path compare the same on every platform. `None` for a non-UTF-8 path.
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

/// The session-start picture of `root`: the folders directly inside it, each with the number
/// of files it holds at any depth, plus how many files sit directly in the folder itself. No
/// path is named and no contents are read — metadata alone.
///
/// The material counted is exactly what the report watches: the same walk, predicate and
/// rules. `None` when `root` does not exist yet (personal folders are created lazily), cannot
/// be opened, or holds nothing of the user's — silent rather than empty. A walk error deeper
/// inside warns and continues, leaving the counts what could be counted.
pub(crate) fn personal_folder_picture(root: &Path) -> Option<String> {
    if let Err(e) = std::fs::read_dir(root) {
        if e.kind() == std::io::ErrorKind::NotFound {
            return None; // not created yet is not a fault
        }
        tracing::warn!(root = %root.display(), error = %e, "personal-workspace folder unreadable");
        return None;
    }
    let owner_folder = is_owner_personal_folder(root);
    let rules = Rules::new(root);
    let mut folders: BTreeMap<String, usize> = BTreeMap::new();
    let mut root_files = 0usize;
    for result in WalkBuilder::new(root)
        .standard_filters(false)
        .follow_links(false)
        .filter_entry(move |entry| !is_skipped(entry, owner_folder) && !rules.hides(entry))
        .build()
    {
        let entry = match result {
            Ok(entry) => entry,
            Err(e) => {
                // The folder itself was probed readable above, so an error here is about one
                // path: the other folders are still pictured.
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
            // A real immediate child directory is the user's folder even when nothing
            // countable sits inside it; a link to a directory is neither recorded nor
            // descended into.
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

/// "1 file" / "3 files" — the plural a count line needs.
fn counted(n: usize, noun: &str) -> String {
    if n == 1 {
        format!("1 {noun}")
    } else {
        format!("{n} {noun}s")
    }
}

/// One `- <name>/ — <n> files` line per folder, name-sorted and capped at
/// [`MAX_PICTURED_FOLDERS`], the rest summarized as a count, then the files sitting directly
/// in the folder.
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

/// The path below the userspaces root when `path` lies inside it. Both sides are compared
/// canonically ([`crate::stored_workspace_path`]) because `Path::starts_with` is lexical and a
/// storage root behind a symlink (macOS's `/tmp` → `/private/tmp`) would never match a raw prefix.
fn under_userspaces(path: &Path) -> Option<PathBuf> {
    let root = crate::stored_workspace_path(&crate::users::userspaces_root());
    crate::stored_workspace_path(path)
        .strip_prefix(root)
        .ok()
        .map(Path::to_path_buf)
}

/// The account whose personal folder `path` is or lies in — a delegated round, a targeted
/// project round and a custom-role launch all work below it, and a managed workspace placed
/// inside one counts: the first component below the userspaces root, which is the name
/// [`crate::users::personal_workspace_path`] builds every folder from.
fn personal_account_in(path: &Path) -> Option<String> {
    under_userspaces(path)?
        .components()
        .next()?
        .as_os_str()
        .to_str()
        .map(str::to_string)
}

/// Whether `root` is the owner's own personal folder — the one holding the product's custom-tool
/// catalogue ([`crate::tools::custom`]), so its `shared/` is product material.
///
/// A walk's root is always [`crate::users::userspaces_root`] joined with the account name, so
/// undoing the join names the account; the comparison is component-wise
/// ([`Path::strip_prefix`]) and the account is tested with [`crate::users::is_admin_name`]. Only
/// the owner's own folder counts: no folder named after the owner anywhere else, or below the
/// real one, is the product's, and a guest's own `shared/` stays watched.
///
/// The path is taken as it stands rather than canonically ([`under_userspaces`]) on purpose:
/// canonicalizing moves an account folder that is itself a link out of the userspaces tree, which
/// would stop pruning the catalogue that does live there (the walk follows such a root).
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

/// Copy `rel`'s previous state — and, for a directory prefix, every previous entry beneath
/// it — into `out`, so a transient error can never read as the user deleting files and a
/// later successful observation still reports the real change. The snapshot is a sorted
/// `BTreeMap`, so the `rel/` subtree is one contiguous `range`.
fn freeze(previous: Option<&Snapshot>, rel: &str, out: &mut Snapshot) {
    let Some(previous) = previous else {
        return;
    };
    if let Some(state) = previous.get(rel) {
        out.insert(rel.to_string(), state.clone());
    }
    // Keys beginning with `rel/` sort contiguously between `rel/` and `rel0` ('0' is the
    // byte just past '/'), so the range cannot spill into a sibling like `rel.txt`.
    for (path, state) in previous.range(format!("{rel}/")..format!("{rel}0")) {
        out.insert(path.clone(), state.clone());
    }
}

/// The owner of the personal folder the turn ran in ([`personal_user_of`]), refused when the name
/// cannot address a folder. `None` for a turn in no personal folder.
fn personal_user_of(workspace: &Workspace) -> Option<String> {
    personal_account_in(Path::new(&workspace.path))
        .or_else(|| crate::users::personal_user_name(&workspace.name).map(str::to_string))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Scan {
    /// The turn's report: nothing is stored, so only what [`diff`] consults is read.
    Report,
    /// A refresh: every entry it keeps is fingerprinted, so a later touch stays decidable.
    Refresh,
    /// The establishment's walk ([`establish`]) — [`Scan::Refresh`] plus the two liberties a
    /// walk off the reply path may take: an unreadable baseline is re-fingerprinted from
    /// scratch, and a forced stop is honoured instead of holding the exit for a folder-wide read.
    Whole,
}

impl Scan {
    /// Whether the walk's result is stored (a report's is not).
    fn stores(self) -> bool {
        !matches!(self, Self::Report)
    }
}

/// Walk `root` and fingerprint every entry, reusing a stored digest when the size and a
/// reported stamp both match exactly. `None` when `root` is not a readable directory or a walk
/// error's path cannot be recovered (fail-open); every other entry the walk could not observe
/// keeps its previous state ([`freeze`]).
///
/// Directories are not entries of their own — implied by the paths below them — so an added
/// empty directory is not reported. The walk never descends into a symlink, so the files
/// behind a directory link stay out of the snapshot: replacing a real directory with a link
/// therefore reports those files as removed.
///
/// The entry filter prunes the product's own material ([`is_skipped`]) and whatever the
/// folder's git rules hide ([`Rules`]) — the filter [`personal_folder_picture`] walks through
/// too. Filtering there keeps an ignored path out of the delta, not merely out of its
/// rendering. `mode` decides what is read ([`Scan`]) and nothing else.
fn scan(root: &Path, previous: Option<&Snapshot>, mode: Scan, rules: &Rules) -> Option<Snapshot> {
    let stores = mode.stores();
    if std::fs::read_dir(root).is_err() {
        // Fail open — no report, no baseline, and never a blocked turn.
        tracing::warn!(root = %root.display(), "personal-workspace folder unreadable");
        return None;
    }
    let mut out = Snapshot::new();
    let whole_walk = mode == Scan::Whole;
    let owner_folder = is_owner_personal_folder(root);
    let walk_rules = rules.clone();
    // Cloned once: the loop runs per entry, and a large folder would clone the token tens of
    // thousands of times.
    let stop = crate::shutdown::shutdown_token();
    for result in WalkBuilder::new(root)
        .standard_filters(false)
        .follow_links(false)
        .filter_entry(move |entry| !is_skipped(entry, owner_folder) && !walk_rules.hides(entry))
        .build()
    {
        // A forced stop gives up a whole-folder walk rather than hold the exit for a
        // folder-wide read. The token, not `aborting()`: a graceful drain lets in-flight work
        // finish, and the drain's own watch fires the token when the foreground work drains.
        if whole_walk && stop.is_cancelled() {
            return None;
        }
        let entry = match result {
            Ok(entry) => entry,
            Err(e) => {
                // A root-level walk error means the folder itself went unreadable after the
                // probe — fail open, not a half-walk that would look like mass deletion.
                if e.depth() == Some(0) {
                    return None;
                }
                // A deeper error misses that path (for a directory: its subtree) — freeze it.
                let Some(rel) = error_path(&e)
                    .and_then(|path| path.strip_prefix(root).ok())
                    .and_then(Path::to_str)
                else {
                    // The path is unrecoverable, so what was missed is unknowable — fail open
                    // rather than report a partial walk.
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
        // `std::fs::metadata` follows symlinks (the walker does not descend into them),
        // matching the read tool: a symlinked file is fingerprinted by its target. A dangling
        // one falls back to the link itself, so the user's replacement is reported rather than
        // silently missed.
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
                // An unchanged, reported stamp means the same bytes: reuse it.
                Some(prev)
                    if prev.size == size && prev.mtime_ns == mtime && mtime != STAMP_UNKNOWN =>
                {
                    prev.digest
                }
                // A report keeps nothing, and `diff` consults no digest for a path it has
                // never seen (`added`) or whose size moved (`changed`).
                None if !stores => None,
                Some(prev) if !stores && prev.size != size => None,
                // Above the cap the stamp is all there is to compare.
                _ if size > HASH_MAX_BYTES => None,
                // Everything else — a stamp that moved under an unchanged size, and a stamp
                // the platform will not report — is decided by the content.
                _ => digest_of(path),
            }
        } else {
            // A FIFO, device or socket is never opened, hashed or waited on; its stamp is all
            // the walk has, and recording it still reports the user replacing a file with one.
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

/// The three sorted change classes between two snapshots.
#[derive(Debug, Default)]
struct Changes {
    added: Vec<String>,
    changed: Vec<String>,
    removed: Vec<String>,
}

/// Classify `current` against `previous` (a rename shows as removed + added). A path in both
/// is `changed` when its size differs — airtight — or cannot be shown to hold the same bytes:
/// its stamp moved, or the platform reports none, and its digest says otherwise. Equal digests
/// mean a touch (not reported); a digest missing on either side (above [`HASH_MAX_BYTES`], not
/// a regular file, read failure) cannot be compared, and such a file is reported rather than
/// silently never. An entry above the cap under an unreportable stamp is the one case with no
/// evidence at all, and follows the same preference: reported, because missing a real edit is
/// the worse failure. Iterating the `BTreeMap`s keeps each list sorted.
///
/// A recorded path the walk no longer produces is `removed` unless the folder's rules hide it
/// ([`Rules::hidden`]): an ignored path leaves the report silently, whether a rule was added
/// since or the baseline itself predates this filtering. A tracked path is never hidden, so
/// deleting one is still reported, and a path that stopped being ignored is absent from the
/// baseline — it comes back as `added`.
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

/// Hard entry cap across all three classes; the tail summarizes the rest.
const MAX_LISTED_ENTRIES: usize = 40;

/// Secondary stop condition on the rendered block size, in bytes.
const MAX_BLOCK_BYTES: usize = 2 * 1024;

/// Render the change block, or `None` when nothing changed. Classes render added → changed →
/// removed, one per line, stopping at the entry or byte cap; everything left out is summarized
/// by a final `…and N more` line.
fn render(changes: &Changes) -> Option<String> {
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
    let mut shown = 0usize;
    let mut capped = false;
    for (label, list) in groups {
        let mut names: Vec<&str> = Vec::new();
        let mut cost = lines.len();
        for name in list {
            if shown >= MAX_LISTED_ENTRIES {
                capped = true;
                break;
            }
            let add = name.len() + if names.is_empty() { label.len() } else { 2 };
            if cost + add > MAX_BLOCK_BYTES {
                capped = true;
                break;
            }
            cost += add;
            names.push(name);
            shown += 1;
        }
        if !names.is_empty() {
            let _ = writeln!(lines, "{label}{}", names.join(", "));
        }
        if capped {
            break;
        }
    }
    if total > shown {
        let _ = write!(lines, "…and {} more", total - shown);
    }

    let asset = crate::prompt::load_prompt("context/personal_changes.md");
    Some(crate::prompt::substitute(
        &asset,
        &[("{{changes}}", lines.trim_end())],
    ))
}

/// Prepend the between-turns change report for `workspace`'s personal folder to
/// the Assistant's user message `msg`; `msg` comes back unchanged for every other
/// role, and whenever there is nothing to say: no personal folder, no baseline (or
/// no session row at all), nothing changed, or an unresolvable/unwalkable folder —
/// fail-open throughout. This is the only gate and the only prepend site the
/// message-append path uses, and it resolves the folder exactly like
/// [`refresh_after_turn`], so the block can only ever describe a folder whose
/// baseline is also the one being advanced.
pub(crate) async fn prepend_changes(msg: &str, workspace: &Workspace, role: &Role) -> String {
    if !matches!(role, Role::Assistant) {
        return msg.to_string();
    }
    let Some(user_name) = personal_account_of(workspace) else {
        return msg.to_string();
    };
    // The folder's first observation is still walking, or a turn that ended
    // during it has not been absorbed yet: report nothing rather than a delta
    // from a baseline that is not settled (see `establish`).
    if ESTABLISHING.lock().unwrap_poison().contains_key(&user_name) {
        return msg.to_string();
    }
    let agent_id = crate::address::AgentAddress::assistant(&user_name).id();
    // `None` (no session row, no baseline recorded yet, or a read error) means
    // there is nothing to compare against — never fabricate a report from one.
    let Some(Some(stored)) = crate::session::store()
        .personal_changes_baseline(&agent_id)
        .await
    else {
        return msg.to_string();
    };
    let root = crate::users::personal_workspace_path(&user_name);
    // Decoding the baseline, walking the folder and reading what moved all run on
    // the blocking pool: the baseline is megabytes of JSON and the walk is I/O.
    let scanned = tokio::task::spawn_blocking(move || {
        let previous: Snapshot = match serde_json::from_str(&stored) {
            Ok(previous) => previous,
            Err(e) => {
                tracing::warn!(%e, "Unparseable personal-changes baseline — skipping the report");
                return None;
            }
        };
        // One `Rules` for the whole observation: the walk and the removal filter
        // judge by the same rules, and the index is read at most once.
        let rules = Rules::new(&root);
        let current = scan(&root, Some(&previous), Scan::Report, &rules)?;
        Some(diff(&previous, &current, &rules))
    })
    .await;
    let Some(Some(changes)) = scanned.ok() else {
        return msg.to_string();
    };
    match render(&changes) {
        Some(block) => format!("{block}\n\n{msg}"),
        None => msg.to_string(),
    }
}

/// Absorb into the baseline whatever the product itself did inside a personal workspace,
/// so a later report cannot blame the user for it.
///
/// Gated like the report it serves: only the Assistant's own turn ([`Role::Assistant`]),
/// only one whose user message was recorded (an undelivered report must leave its changes
/// pending), and only when the turn ran in that user's personal folder. A delegated round
/// or custom-role launch running there advances nothing — absorbing a hand edit the user
/// made between messages would be worse than letting such a round's writes surface later.
pub(crate) async fn refresh_after_turn(role: &Role, workspace: &Workspace, recorded: bool) {
    if !recorded || !matches!(role, Role::Assistant) {
        return;
    }
    let Some(user_name) = personal_account_of(workspace) else {
        return;
    };
    refresh(&user_name).await;
}

/// The owner of the personal folder the turn ran in ([`personal_user_of`]), refused when
/// the name cannot address a folder. `None` for a turn in no personal folder, which leaves
/// an ordinary managed workspace untouched.
fn personal_account_of(workspace: &Workspace) -> Option<String> {
    let user_name = personal_user_of(workspace)?;
    crate::users::is_valid_personal_user_name(&user_name).then_some(user_name)
}

/// Refresh the stored baseline for `user_name`'s personal workspace; the name comes from
/// [`personal_account_of`], so it can address a folder. The write lands on the baseline's own
/// child row, whose foreign key rejects it while the session's row is absent
/// (`SessionStore::update_personal_changes`), so an account with no Assistant metadata row is
/// never given a phantom one — and, since that write is what the walk exists for, such an
/// account is not walked at all. An unwalkable folder is a silent no-op and the write is
/// skipped when nothing moved. A baseline that is missing or unreadable hands off to [`establish`].
///
/// Two turns in the same folder (an automation overlapping a user turn) can interleave their
/// read-write here; either write is a fresh observation, so the loser costs staleness, not a
/// wrong report.
async fn refresh(user_name: &str) {
    // A turn ending while the folder's first observation still runs is absorbed by that
    // observation's next walk (see `establish`).
    if request_another_walk(user_name) {
        return;
    }
    let agent_id = crate::address::AgentAddress::assistant(user_name).id();
    // `None` is no session row at all: the baseline could never be recorded.
    let Some(stored) = crate::session::store()
        .personal_changes_baseline(&agent_id)
        .await
    else {
        return;
    };
    if stored.is_none() {
        establish(user_name, agent_id);
        return;
    }
    match observe(
        crate::users::personal_workspace_path(user_name),
        stored,
        Scan::Refresh,
    )
    .await
    {
        Observation::Fresh(json) => store_baseline(user_name, &agent_id, &json).await,
        Observation::Settled => {}
        Observation::Unusable => establish(user_name, agent_id),
    }
}

/// Fingerprint `user_name`'s folder for the first time — the one observation that reads and
/// hashes every file — off the reply path: the user never waits and no block is rendered while
/// it runs ([`prepend_changes`]). A change during that short window is absorbed silently, the
/// same accepted class as one an in-flight turn absorbs.
///
/// [`ESTABLISHING`] carries the window: it marks the account as being observed, keeps a burst
/// of turns from stacking identical whole-folder walks, and records that a turn ended since
/// the last walk — those writes are not in the observation, so one more (incremental) walk
/// runs before the window closes.
///
/// A baseline write that keeps failing (a broken store) leaves no baseline, so every later
/// turn retries — off the reply path, logged, still silent, recovering automatically.
fn establish(user_name: &str, agent_id: String) {
    let user_name = user_name.to_string();
    let root = crate::users::personal_workspace_path(&user_name);
    // Built next to the insert that sets the mark and moved into the task below — see
    // [`Establishing`].
    let establishing = {
        let mut establishing = ESTABLISHING.lock().unwrap_poison();
        // Already observing: this turn's writes are not in the last walk, so ask for one more
        // (the loop below) rather than walking here too. Both under one lock, so two turns
        // cannot both start an observation.
        if let Some(in_flight) = establishing.get_mut(&user_name) {
            in_flight.again = true;
            return;
        }
        let owner = NEXT_OWNER.fetch_add(1, Ordering::Relaxed);
        establishing.insert(
            user_name.clone(),
            InFlight {
                again: false,
                owner,
            },
        );
        Establishing {
            user_name: user_name.clone(),
            owner,
        }
    };
    tokio::spawn(async move {
        // Holding the guard for the task's lifetime keeps the mark set until the observation
        // really ends; its owner is the only mark this task may close.
        let owner = establishing.owner;
        // What the caller read may have moved on (a predecessor stored its observation, or
        // another turn's establishment did): comparing against what is stored NOW keeps a
        // folder already observed on the incremental walk and leaves the whole-folder read to
        // the folder nobody has observed yet.
        let Some(mut previous) = crate::session::store()
            .personal_changes_baseline(&agent_id)
            .await
        else {
            return; // no metadata row: there would be nothing to record
        };
        loop {
            // A walk that stores nothing still owes the window its last check: a turn that
            // ended while it ran has writes this observation does not hold.
            if let Observation::Fresh(json) =
                observe(root.clone(), previous.clone(), Scan::Whole).await
            {
                store_baseline(&user_name, &agent_id, &json).await;
                previous = Some(json);
            }
            if !take_again_or_finish(&user_name, owner) {
                return;
            }
        }
    });
}

/// An account's first observation in flight, and whether a turn has ended since its last walk.
/// While an account is in here the block stays silent for it ([`prepend_changes`]).
struct InFlight {
    /// A turn ended since the last walk, so one more observation is owed.
    again: bool,
    /// Which observation set the mark (see [`Establishing`]).
    owner: u64,
}

/// Accounts being observed right now.
static ESTABLISHING: std::sync::Mutex<BTreeMap<String, InFlight>> =
    std::sync::Mutex::new(BTreeMap::new());

/// Hands each observation the token that owns its [`ESTABLISHING`] mark.
static NEXT_OWNER: AtomicU64 = AtomicU64::new(0);

/// If an observation is in flight, record that a turn has ended since its last walk — those
/// writes are not in it, so it runs one more before the window closes.
fn request_another_walk(user_name: &str) -> bool {
    let mut establishing = ESTABLISHING.lock().unwrap_poison();
    match establishing.get_mut(user_name) {
        Some(in_flight) => {
            in_flight.again = true;
            true
        }
        None => false,
    }
}

/// Under one lock: `true` while `owner`'s observation must keep observing (a turn ended since
/// its last walk, the request consumed), `false` when the window can close, which also clears
/// the mark so the block resumes. Taking the request and clearing the mark together keeps a
/// turn ending in between from being lost; a mark another observation owns is left alone.
fn take_again_or_finish(user_name: &str, owner: u64) -> bool {
    let mut establishing = ESTABLISHING.lock().unwrap_poison();
    match establishing.get_mut(user_name) {
        Some(in_flight) if in_flight.owner != owner => false,
        Some(in_flight) if in_flight.again => {
            in_flight.again = false;
            true
        }
        Some(_) => {
            establishing.remove(user_name);
            false
        }
        None => false,
    }
}

/// Clears the [`ESTABLISHING`] mark it set however the observation ends — window closing, an
/// early return, a panic, or a runtime that drops the spawned future — or the account would
/// stay silent and never get a baseline.
struct Establishing {
    user_name: String,
    owner: u64,
}

impl Drop for Establishing {
    fn drop(&mut self) {
        let mut establishing = ESTABLISHING.lock().unwrap_poison();
        // A later observation for the same account may already own a fresh mark: that one is
        // not this guard's to clear.
        if establishing
            .get(&self.user_name)
            .is_some_and(|in_flight| in_flight.owner == self.owner)
        {
            establishing.remove(&self.user_name);
        }
    }
}

enum Observation {
    /// An observation to store as the baseline.
    Fresh(String),
    /// Nothing to store: the folder could not be walked, or it moved in no way
    /// the stored baseline does not already record.
    Settled,
    /// The stored baseline cannot be read, so the folder has to be fingerprinted
    /// from scratch — the one observation that must not happen on the reply path.
    Unusable,
}

/// `stored` is the baseline the walk compares against; `None` is none stored (a session
/// predating the baseline), whose empty previous snapshot makes this the first observation.
async fn observe(root: PathBuf, stored: Option<String>, mode: Scan) -> Observation {
    // Decoding the baseline, walking and re-encoding all run on the blocking pool: the
    // baseline is megabytes of JSON.
    tokio::task::spawn_blocking(move || {
        let previous: Snapshot = match stored.as_deref() {
            None => Snapshot::new(),
            Some(stored) => match serde_json::from_str(stored) {
                Ok(previous) => previous,
                Err(e) => {
                    // An unreadable baseline has to be re-fingerprinted from scratch — which
                    // only the establishment's walk may pay ([`Scan::Whole`]); a refresh hands
                    // the case back to it.
                    tracing::warn!(%e, "Unreadable personal-changes baseline");
                    if mode != Scan::Whole {
                        return Observation::Unusable;
                    }
                    Snapshot::new()
                }
            },
        };
        // `None` is an unwalkable folder (already warned about inside `scan`).
        let Some(current) = scan(&root, Some(&previous), mode, &Rules::new(&root)) else {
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

async fn store_baseline(user_name: &str, agent_id: &str, json: &str) {
    if let Err(e) = crate::session::store()
        .update_personal_changes(agent_id, json)
        .await
    {
        tracing::warn!(
            user = %user_name,
            error = %e,
            "Failed to persist personal-changes baseline"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::test::{init_git_repo, init_temp_repo};

    /// The rendered picture read back — the block the assistant sees rather than the map
    /// behind it.
    fn pictured_folders(picture: &str) -> (BTreeMap<String, usize>, usize) {
        let count_of = |rest: &str| {
            rest.split_once(' ')
                .expect("a count and a noun")
                .0
                .parse::<usize>()
                .expect("a number")
        };
        let mut folders = BTreeMap::new();
        let mut direct = 0;
        for line in picture.lines() {
            if let Some(rest) = line.strip_prefix("- ") {
                let (name, count) = rest.split_once("/ — ").expect("a folder line");
                folders.insert(name.to_string(), count_of(count));
            } else {
                direct = count_of(
                    line.split_once(" directly in the folder")
                        .expect("the direct-file line")
                        .0,
                );
            }
        }
        (folders, direct)
    }

    #[test]
    fn scan_diff_classifies_added_changed_removed() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        for (name, body) in [
            ("a.txt", "aaa"),
            ("b.txt", "bbb"),
            ("c.txt", "ccc"),
            ("d.txt", "ddd"),
        ] {
            std::fs::write(root.join(name), body).unwrap();
        }
        let before = scan(root, None, Scan::Refresh, &Rules::new(root)).unwrap();

        // Let the mtime clock advance so a rewrite is observable on a coarse filesystem.
        std::thread::sleep(std::time::Duration::from_millis(20));

        std::fs::write(root.join("a.txt"), "aaa-edited").unwrap(); // content changed
        std::fs::write(root.join("b.txt"), "bbb").unwrap(); // identical bytes (touch)
        std::fs::write(root.join("e.txt"), "eee").unwrap(); // new
        std::fs::rename(root.join("c.txt"), root.join("c2.txt")).unwrap(); // rename
        std::fs::remove_file(root.join("d.txt")).unwrap(); // delete

        let after = scan(root, Some(&before), Scan::Refresh, &Rules::new(root)).unwrap();
        let changes = diff(&before, &after, &Rules::new(root));
        assert_eq!(
            changes.added,
            vec!["c2.txt".to_string(), "e.txt".to_string()]
        );
        assert_eq!(changes.changed, vec!["a.txt".to_string()]);
        assert_eq!(
            changes.removed,
            vec!["c.txt".to_string(), "d.txt".to_string()]
        );

        // The report's scan stores nothing, so it reads only what `diff` consults: a size change
        // decides on the size alone, while the one identical-size rewrite (b.txt) is read.
        let report = scan(root, Some(&before), Scan::Report, &Rules::new(root)).unwrap();
        let report_changes = diff(&before, &report, &Rules::new(root));
        assert_eq!(report_changes.changed, vec!["a.txt".to_string()]);
        assert_eq!(
            report["a.txt"].digest, None,
            "a size change must not cost a read on the report path"
        );
        assert!(
            report["b.txt"].digest.is_some(),
            "an identical-size rewrite must still be read"
        );

        // A folder the walk cannot even open is fail-open: no report, no baseline, never a
        // blocked turn.
        assert!(
            scan(
                &root.join("gone"),
                None,
                Scan::Refresh,
                &Rules::new(&root.join("gone"))
            )
            .is_none()
        );
    }

    /// Adding an ignore rule is invisible: a recorded path the rules now exclude is not
    /// reported as removed, and a path that stops being ignored comes back as added.
    #[test]
    fn a_new_ignore_rule_never_reports_a_removal() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        init_git_repo(root);
        std::fs::write(root.join(".gitignore"), "# no rules yet\n").unwrap();
        std::fs::write(root.join("kept.txt"), "kept").unwrap();
        std::fs::write(root.join("noise.log"), "noise").unwrap();
        std::fs::create_dir(root.join("build")).unwrap();
        std::fs::write(root.join("build/a.o"), "noise").unwrap();
        std::fs::write(root.join("build/b.o"), "noise").unwrap();
        let before = scan(root, None, Scan::Refresh, &Rules::new(root)).unwrap();
        assert!(before.contains_key("noise.log"), "{before:?}");

        // The rule is added: the paths it covers leave the change set silently.
        std::fs::write(root.join(".gitignore"), "*.log\nbuild/\n").unwrap();
        let after = scan(root, Some(&before), Scan::Report, &Rules::new(root)).unwrap();
        assert!(!after.contains_key("noise.log"), "{after:?}");
        assert!(!after.contains_key("build/a.o"), "{after:?}");
        let changes = diff(&before, &after, &Rules::new(root));
        assert!(
            changes.removed.is_empty(),
            "an ignored path may never read as removed: {changes:?}"
        );

        // A baseline recorded under the rule does not carry those paths, so lifting the rule
        // reports them as new — never as a resurrection.
        let under_rule = scan(root, Some(&before), Scan::Refresh, &Rules::new(root)).unwrap();
        std::fs::write(root.join(".gitignore"), "# rule lifted\n").unwrap();
        let lifted = scan(root, Some(&under_rule), Scan::Report, &Rules::new(root)).unwrap();
        assert_eq!(
            diff(&under_rule, &lifted, &Rules::new(root)).added,
            vec![
                "build/a.o".to_string(),
                "build/b.o".to_string(),
                "noise.log".to_string()
            ]
        );
    }

    /// A tracked path is never hidden by a pattern: the index is git's own answer to the
    /// ignore question, and a tracked file keeps its directory in the walk.
    #[test]
    fn rules_never_hide_a_tracked_path() {
        let (_dir, root) = init_temp_repo();
        std::fs::write(root.join(".gitignore"), "*.log\nbuild/\n").unwrap();
        std::fs::write(root.join("keep.log"), "tracked").unwrap();
        std::fs::write(root.join("skip.log"), "untracked").unwrap();
        std::fs::create_dir(root.join("build")).unwrap();
        std::fs::write(root.join("build/keep.txt"), "tracked").unwrap();
        std::fs::write(root.join("build/skip.txt"), "untracked").unwrap();
        for path in ["keep.log", "build/keep.txt"] {
            let status = std::process::Command::new("git")
                .args(["add", "-f", path])
                .current_dir(&root)
                .status()
                .expect("git add");
            assert!(status.success(), "git add -f {path}");
        }

        let snapshot = scan(&root, None, Scan::Refresh, &Rules::new(&root)).unwrap();
        assert!(snapshot.contains_key("keep.log"), "{snapshot:?}");
        assert!(
            snapshot.contains_key("build/keep.txt"),
            "a tracked file keeps its ignored directory: {snapshot:?}"
        );
        assert!(!snapshot.contains_key("skip.log"), "{snapshot:?}");
        assert!(!snapshot.contains_key("build/skip.txt"), "{snapshot:?}");

        // A tracked file that is deleted is reported: it is gone, and the pattern it matches
        // never overrides the index.
        std::fs::remove_file(root.join("keep.log")).unwrap();
        let after = scan(&root, Some(&snapshot), Scan::Report, &Rules::new(&root)).unwrap();
        assert_eq!(
            diff(&snapshot, &after, &Rules::new(&root)).removed,
            vec!["keep.log".to_string()]
        );
    }

    /// `shared/` is product material in the owner's own personal folder alone — the folder the
    /// product resolves from the owner's account — so writes into the catalogue never reach the
    /// block, while a folder that merely carries the owner's name (anywhere but the userspaces
    /// root, or below the real folder) and a guest's own `shared/` stay the user's material.
    #[test]
    fn scan_prunes_shared_in_the_owners_own_folder_alone() {
        let owner = crate::users::personal_workspace_path(crate::users::ADMIN_USER_NAME);
        // The shapes a walk's root can be: the owner's own folder, spelled as the product
        // builds it or with a `.` component appended (the comparison is component-wise).
        assert!(is_owner_personal_folder(&owner));
        assert!(is_owner_personal_folder(&owner.join(".")));
        assert!(!is_owner_personal_folder(&crate::users::userspaces_root()));
        assert!(!is_owner_personal_folder(&owner.join("nested")));
        let outside = tempfile::TempDir::new().unwrap();
        assert!(!is_owner_personal_folder(outside.path()));

        // The owner's own folder: its `shared/` is the product's catalogue.
        let catalogue = owner.join("shared");
        std::fs::create_dir_all(&catalogue).unwrap();
        // Non-runnable extensions, so the probes stay invisible to the custom-tool discovery
        // other tests run against this folder.
        let catalogue_probe = crate::util::test::ProbeFile(catalogue.join("installed_probe.txt"));
        let personal_probe = crate::util::test::ProbeFile(owner.join("personal_changes_probe.txt"));
        std::fs::write(&catalogue_probe.0, "one").unwrap();
        std::fs::write(&personal_probe.0, "one").unwrap();

        let owner_snapshot = scan(&owner, None, Scan::Refresh, &Rules::new(&owner)).unwrap();
        assert!(
            owner_snapshot.contains_key("personal_changes_probe.txt"),
            "the owner's own material stays watched: {owner_snapshot:?}"
        );
        assert!(
            !owner_snapshot
                .keys()
                .any(|path| path.starts_with("shared/")),
            "the catalogue is the product's own: {owner_snapshot:?}"
        );

        // A guest's own folder keeps its `shared/`.
        let guest = crate::users::userspaces_root().join("pc_shared_guest");
        std::fs::create_dir_all(guest.join("shared")).unwrap();
        std::fs::write(guest.join("shared/own.txt"), "one").unwrap();
        let guest_snapshot = scan(&guest, None, Scan::Refresh, &Rules::new(&guest)).unwrap();
        assert_eq!(
            guest_snapshot.keys().cloned().collect::<Vec<_>>(),
            vec!["shared/own.txt".to_string()],
            "another account's `shared/` is that account's own material"
        );
        std::fs::remove_dir_all(&guest).unwrap();

        // A folder that merely carries the owner's name is not the product's own.
        let lookalike = outside.path().join(crate::users::ADMIN_USER_NAME);
        std::fs::create_dir_all(lookalike.join("shared")).unwrap();
        std::fs::write(lookalike.join("shared/own.txt"), "one").unwrap();
        let lookalike_snapshot =
            scan(&lookalike, None, Scan::Refresh, &Rules::new(&lookalike)).unwrap();
        assert_eq!(
            lookalike_snapshot.keys().cloned().collect::<Vec<_>>(),
            vec!["shared/own.txt".to_string()],
            "only the product's own folder holds the catalogue"
        );
    }

    /// An entry the walk cannot stat keeps its previous state instead of reading as a
    /// deletion, and the `rel/` range copy takes its whole subtree without spilling into a
    /// sibling that merely shares the prefix.
    #[test]
    fn freeze_keeps_the_prefix_subtree_and_no_sibling() {
        let mut previous = Snapshot::new();
        for path in ["dir", "dir/a.txt", "dir/sub/b.txt", "dir.txt", "other.txt"] {
            previous.insert(
                path.to_string(),
                FileState {
                    size: 1,
                    mtime_ns: 2,
                    digest: Some(3),
                },
            );
        }
        let mut out = Snapshot::new();
        freeze(Some(&previous), "dir", &mut out);
        assert_eq!(
            out.keys().cloned().collect::<Vec<_>>(),
            vec![
                "dir".to_string(),
                "dir/a.txt".to_string(),
                "dir/sub/b.txt".to_string(),
            ],
            "the frozen prefix must take its subtree, and only it"
        );

        // With no previous observation there is nothing to keep.
        let mut fresh = Snapshot::new();
        freeze(None, "dir", &mut fresh);
        assert!(fresh.is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn scan_never_opens_a_fifo() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        std::fs::write(root.join("ok.txt"), "ok").unwrap();
        let fifo = root.join("pipe");
        let c_path = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
        // SAFETY: `c_path` is a valid NUL-terminated path; `mkfifo` only mints
        // the node.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o644) }, 0);

        // A regression that opens the FIFO blocks in `File::open` forever; the timeout turns
        // that hang into a failure instead of a stuck suite.
        let (tx, rx) = std::sync::mpsc::channel();
        let root = root.to_path_buf();
        std::thread::spawn(move || {
            let _ = tx.send(scan(&root, None, Scan::Refresh, &Rules::new(&root)));
        });
        let snapshot = rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("a FIFO must not block the scan")
            .expect("the folder is readable");
        assert!(snapshot.contains_key("ok.txt"));
        let pipe = snapshot
            .get("pipe")
            .expect("a FIFO is an entry the folder holds and must be observed");
        assert_eq!(pipe.digest, None, "a FIFO must never be hashed");
    }

    /// The picture counts exactly the material the report watches: a parallel [`scan`] of the
    /// same root names the same child folders with the same counts, and the files at the root
    /// are the direct count.
    #[test]
    fn personal_folder_picture_counts_exactly_what_the_report_watches() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        // Not the owner's folder, so `shared/` here is the user's material: the catalogue name
        // is pruned in the owner's folder alone.
        assert!(!is_owner_personal_folder(root));
        init_git_repo(root);
        for dir in [
            ".compaction",
            "generated",
            "uploads",
            "notes",
            "archive/2026-01-01",
            "archive",
            "album/deep",
            "album",
            ".config",
            "empty",
            "shared",
            "cache/deep",
        ] {
            std::fs::create_dir_all(root.join(dir)).unwrap();
        }
        // Kept-aside material: never named and never counted.
        for path in [
            ".git/config",
            ".compaction/dump.md",
            "generated/big.bin",
            "uploads/u.png",
            "notes/topic.md",
            "archive/2026-01-01/old.md",
            "MEMORY.md",
            ".DS_Store",
            "album/.DS_Store",
        ] {
            std::fs::write(root.join(path), "one").unwrap();
        }
        // The user's own material, dotfiles included unless the folder's rules exclude them:
        // this is a repository, so `secret.txt` and `cache/` are gone from both blocks while
        // `.env` stays.
        std::fs::write(root.join(".gitignore"), "secret.txt\ncache/\n").unwrap();
        for path in [
            "album/one.jpg",
            "album/deep/two.jpg",
            ".config/settings.toml",
            "shared/s.txt",
            "top.txt",
            ".env",
            "secret.txt",
            "cache/one.bin",
        ] {
            std::fs::write(root.join(path), "one").unwrap();
        }
        // A link to a directory is neither named nor descended into — the report records no
        // material behind one either.
        #[cfg(unix)]
        std::os::unix::fs::symlink(root.join("album"), root.join("linked")).unwrap();

        let picture = personal_folder_picture(root).expect("picture");
        let snapshot =
            scan(root, None, Scan::Refresh, &Rules::new(root)).expect("the report's own walk");
        let mut watched: BTreeMap<String, usize> = BTreeMap::new();
        let mut watched_direct = 0usize;
        for key in snapshot.keys() {
            match key.split_once(std::path::MAIN_SEPARATOR) {
                Some((folder, _)) => *watched.entry(folder.to_string()).or_default() += 1,
                None => watched_direct += 1,
            }
        }

        let (pictured, pictured_direct) = pictured_folders(&picture);

        assert_eq!(watched_direct, 3, "{snapshot:?}");
        assert!(!snapshot.contains_key("secret.txt"), "{snapshot:?}");
        assert!(snapshot.contains_key(".env"), "{snapshot:?}");
        assert_eq!(pictured_direct, watched_direct);
        // The empty folder is the user's folder although the report records no material in it
        // (directories are implied by the paths below them).
        assert_eq!(pictured.get("empty"), Some(&0));
        assert_eq!(pictured.len(), watched.len() + 1);
        for (folder, count) in &watched {
            assert_eq!(pictured.get(folder), Some(count), "{folder} in {picture}");
        }
        for hidden in [
            "generated",
            "uploads",
            "notes",
            "archive",
            ".git",
            ".compaction",
            "MEMORY.md",
            "linked",
            "cache", // an ignored folder is pruned whole by both blocks
        ] {
            assert!(!picture.contains(hidden), "{hidden} in {picture}");
        }
    }
}
