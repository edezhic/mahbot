//! Git subprocess wrappers — run git commands and parse porcelain/numstat output. Diff output
//! parsing lives in [`crate::git::diff_parse`].

use anyhow::Context;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use tracing::warn;

use crate::tools::shell::{internal_env_pairs, program_command};
use crate::util::unquote_c_style;

#[derive(Debug, Clone)]
pub struct CommitInfo {
    pub hash: String,
    pub lines_added: i64,
    pub lines_removed: i64,
}

impl CommitInfo {
    #[must_use]
    pub fn short_hash(&self) -> &str {
        self.hash.get(..7).unwrap_or(&self.hash)
    }
}

/// Maximum size (1 MiB) for reading an untracked file into line counts; larger ones are skipped.
const MAX_UNTRACKED_SIZE: u64 = 1024 * 1024;

/// Cap on untracked files classified per snapshot refresh.
const MAX_UNTRACKED_FILES_COUNTED: usize = 500;
/// Cap on bytes read from untracked files per snapshot refresh.
const MAX_UNTRACKED_BYTES_READ: u64 = 10 * 1024 * 1024;

/// Whether the directory holds a `.git` entry (a file for worktrees, a directory otherwise).
#[must_use]
pub fn is_git_repo(path: &Path) -> bool {
    path.join(".git").exists()
}

/// Make `path` a repository unless it already is one; best-effort, so a failure only warns.
pub(crate) async fn init_repo_if_absent(path: &Path) {
    if is_git_repo(path) {
        return;
    }
    match run_git_output(path, &["init", "-q"]).await {
        Ok(output) if output.status.success() => {}
        Ok(_) => warn!(path = %path.display(), "git init failed (git may not be installed)"),
        Err(e) => warn!(path = %path.display(), error = %e, "git init failed"),
    }
}

/// Run `git show -m <hash> ... --format=` — the diff a historical commit introduced; `-m` splits
/// merges.
pub(crate) async fn run_git_show_diff(repo_path: &Path, hash: &str) -> anyhow::Result<String> {
    run_git_command(
        repo_path,
        &[
            "show",
            "-m",
            hash,
            "--no-color",
            "--find-renames",
            "--format=",
        ],
    )
    .await
}

/// Run `git status --porcelain --untracked-files=normal`.
pub async fn run_git_status(repo_path: &Path) -> anyhow::Result<String> {
    run_git_command(
        repo_path,
        &["status", "--porcelain", "--untracked-files=normal"],
    )
    .await
}

/// Run `git show <ref>:<path>`; `None` when the file is absent there, or when git fails. Callers
/// build the ref themselves (`{hash}` or `{hash}~1`).
pub async fn run_git_show(repo_path: &Path, file_path: &str, commit_ref: &str) -> Option<String> {
    let show_arg = format!("{commit_ref}:{file_path}");
    run_git_command(repo_path, &["show", &show_arg]).await.ok()
}

/// Resolve the repository top-level (the `.git`-containing ancestor of `repo_path`, which may be a
/// subdirectory). Deliberately not `git rev-parse --show-toplevel`: discovery runs the
/// dubious-ownership check this exists to satisfy. The result is canonicalized, Windows verbatim
/// prefix dropped.
pub(crate) fn resolve_git_top_level(repo_path: &Path) -> Option<PathBuf> {
    let dir = repo_path.ancestors().find(|dir| is_git_repo(dir))?;
    Some(crate::util::strip_verbatim_prefix(
        &std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf()),
    ))
}

/// Inject the repo top-level as `safe.directory` via the `GIT_CONFIG_*` env form — never the user's
/// gitconfig, never `*`.
fn inject_safe_directory(cmd: &mut std::process::Command, repo_path: &Path) {
    let Some(top_level) = resolve_git_top_level(repo_path) else {
        return;
    };
    cmd.env("GIT_CONFIG_COUNT", "1");
    cmd.env("GIT_CONFIG_KEY_0", "safe.directory");
    cmd.env("GIT_CONFIG_VALUE_0", top_level.as_path());
}

/// Create a `git` [`std::process::Command`] with the product's internal environment — the shared
/// setup of every git subprocess here. The environment is cleared and re-populated from
/// [`internal_env_pairs`] to prevent credential leakage (CWE-200), plus `LC_ALL=C`. `repo_root`'s
/// top-level is injected as `safe.directory`; pass `None` for repo-agnostic calls.
fn git_std_command(repo_root: Option<&Path>) -> std::process::Command {
    // `program_command` applies the pairs it names `git` under. No directory is passed: the
    // internal list is absolute, so a later `current_dir` cannot change the program.
    let mut cmd = program_command("git", &internal_env_pairs(), None);
    cmd.env("LC_ALL", "C");
    if let Some(path) = repo_root {
        inject_safe_directory(&mut cmd, path);
    }
    cmd
}

/// Create a [`tokio::process::Command`] for `git` — the only async entry point here.
fn git_command(repo_root: Option<&Path>) -> tokio::process::Command {
    git_std_command(repo_root).into()
}

/// Every UTF-8 path `repo`'s index holds — git's own answer to "is this path tracked?", which no
/// ignore rule overrides. `None` when git cannot answer. Synchronous on purpose, with
/// `GIT_OPTIONAL_LOCKS=0` so the read cannot lock.
pub(crate) fn tracked_paths(repo: &Path) -> Option<Vec<String>> {
    let mut cmd = git_std_command(Some(repo));
    cmd.current_dir(repo)
        // `core.fsmonitor` would run a command this repository's own config names; a passive read
        // of the index never needs that.
        .args(["-c", "core.fsmonitor=false", "ls-files", "-z", "--cached"])
        .env("GIT_OPTIONAL_LOCKS", "0")
        .stdin(Stdio::null())
        .stderr(Stdio::null());
    let output = cmd.output().ok()?;
    if !output.status.success() {
        return None;
    }
    Some(
        output
            .stdout
            .split(|&byte| byte == 0)
            .filter_map(|path| std::str::from_utf8(path).ok())
            .filter(|path| !path.is_empty())
            .map(str::to_string)
            .collect(),
    )
}

/// Run a git command and return the raw [`std::process::Output`], exit code uninterpreted.
pub(crate) async fn run_git_output(
    repo_path: &Path,
    args: &[&str],
) -> anyhow::Result<std::process::Output> {
    run_git_output_env(repo_path, &[], args).await
}

/// [`run_git_output`] with extra environment variables (e.g. a throwaway index file).
async fn run_git_output_env(
    repo_path: &Path,
    env: &[(&str, &OsStr)],
    args: &[&str],
) -> anyhow::Result<std::process::Output> {
    let mut cmd = git_command(Some(repo_path));
    for (name, value) in env {
        cmd.env(name, value);
    }
    cmd.args(args).current_dir(repo_path);
    // Tokio's `output()` inherits stdin (std's nulls it); the null stdin keeps any command that
    // reads it (`hash-object --stdin`) from waiting on interactive input, giving it immediate EOF.
    cmd.stdin(Stdio::null());
    cmd.output()
        .await
        .with_context(|| format!("Failed to run git {}", args.join(" ")))
}

/// Run a git command and return stdout as a string, erroring on a non-zero exit status.
pub async fn run_git_command(repo_path: &Path, args: &[&str]) -> anyhow::Result<String> {
    run_git_command_env(repo_path, &[], args).await
}

/// [`run_git_command`] with extra environment variables set (a throwaway index, say).
async fn run_git_command_env(
    repo_path: &Path,
    env: &[(&str, &OsStr)],
    args: &[&str],
) -> anyhow::Result<String> {
    let output = run_git_output_env(repo_path, env, args).await?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        anyhow::bail!("git {} failed: {stderr}", args.join(" "));
    }

    Ok(String::from_utf8_lossy_owned(output.stdout))
}

/// Run a git command and return its trimmed stdout.
async fn run_git_trimmed(repo_path: &Path, args: &[&str]) -> anyhow::Result<String> {
    Ok(run_git_command(repo_path, args).await?.trim().to_string())
}

/// Whether `git status --porcelain` output holds any unstaged change: a line whose worktree column
/// (byte 1) is non-space. Byte-level rather than a record parse, so an entry whose path no parser
/// accepts still counts.
#[must_use]
pub fn has_unstaged_changes(porcelain: &str) -> bool {
    porcelain.lines().any(|line| {
        let line = line.trim_end();
        if line.is_empty() {
            return false;
        }
        // Worktree column (byte 1): non-space for `??`, ` M`, `MM`, ` D`; space for `M `.
        line.as_bytes().get(1).is_some_and(|&b| b != b' ')
    })
}

/// Stage all changes via `git add -A`; nothing is committed.
pub async fn run_git_add_all(repo_path: &Path) -> anyhow::Result<String> {
    run_git_command(repo_path, &["add", "-A"]).await
}

/// Run `git rev-parse HEAD`; errors when HEAD cannot be resolved.
pub async fn run_git_head(repo_path: &Path) -> anyhow::Result<String> {
    run_git_trimmed(repo_path, &["rev-parse", "HEAD"]).await
}

/// Run `git write-tree` — the exact staged content.
pub async fn run_git_write_tree(repo_path: &Path) -> anyhow::Result<String> {
    run_git_trimmed(repo_path, &["write-tree"]).await
}

/// The current content identity of the working tree: `(HEAD, tree)`, the tree being what `git add
/// -A` would stage.
pub async fn run_git_worktree_identity(repo_path: &Path) -> anyhow::Result<(String, String)> {
    let dir = tempfile::tempdir().context("Failed to create a throwaway git index")?;
    let index = dir.path().join("index");
    // Seed from the repository's own index: unseeded, a tracked path matched by `.gitignore` is
    // dropped, so the tree would disagree with a real `git add -A`.
    if let Ok(path) = run_git_trimmed(repo_path, &["rev-parse", "--git-path", "index"]).await {
        let path = repo_path.join(path);
        if let Err(e) = tokio::fs::copy(&path, &index).await
            && e.kind() != std::io::ErrorKind::NotFound
        {
            warn!(error = %e, path = %path.display(), "Could not seed the throwaway git index");
        }
    }
    let env = [("GIT_INDEX_FILE", index.as_os_str())];
    run_git_command_env(repo_path, &env, &["add", "-A"]).await?;
    let tree = run_git_command_env(repo_path, &env, &["write-tree"])
        .await?
        .trim()
        .to_string();
    Ok((run_git_head(repo_path).await?, tree))
}

/// `git add -A`, commit, then read the SHA and the line stats.
pub async fn run_git_commit(repo_path: &Path, message: &str) -> anyhow::Result<CommitInfo> {
    run_git_add_all(repo_path).await?;

    run_git_command(repo_path, &["commit", "-m", message])
        .await
        .context("Failed to commit changes")?;

    // The full object id from `rev-parse`, not an abbreviation.
    let hash = match run_git_head(repo_path).await {
        Ok(hash) => hash,
        Err(e) => {
            warn!(
                error = %e,
                "git rev-parse HEAD failed after successful commit — commit exists, returning unknown hash"
            );
            return Ok(CommitInfo {
                hash: "unknown".into(),
                lines_added: 0,
                lines_removed: 0,
            });
        }
    };

    // Line stats from `--numstat`, trying HEAD~1..HEAD first.
    let (lines_added, lines_removed) =
        if let Ok(stats) = numstat_totals(repo_path, &["HEAD~1..HEAD"]).await {
            stats
        } else if let Ok(base) = run_git_empty_tree(repo_path).await {
            // HEAD~1 does not exist (first commit) — diff against this repository's empty tree.
            numstat_totals(repo_path, &[&base, "HEAD"])
                .await
                .unwrap_or((0, 0))
        } else {
            (0, 0)
        };
    Ok(CommitInfo {
        hash,
        lines_added,
        lines_removed,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NumstatEntry {
    pub additions: Option<i64>,
    pub deletions: Option<i64>,
    pub path: String,
}

/// Parse `git diff --numstat` / `git show --numstat` output; lines without three tab-separated
/// fields are skipped, and non-numeric counts become 0.
#[must_use]
pub fn parse_numstat_lines(stdout: &str) -> Vec<NumstatEntry> {
    stdout
        .lines()
        .filter_map(|line| {
            let (additions, rest) = line.trim().split_once('\t')?;
            let (deletions, path) = rest.split_once('\t')?;
            // Binary files print "-\t-\t<path>": if either field is "-", treat both as None. Git
            // always prints both, but the mixed case is handled conservatively.
            let (additions, deletions) = if additions == "-" || deletions == "-" {
                (None, None)
            } else {
                (
                    Some(additions.parse().unwrap_or(0)),
                    Some(deletions.parse().unwrap_or(0)),
                )
            };
            Some(NumstatEntry {
                additions,
                deletions,
                path: path.to_string(),
            })
        })
        .collect()
}

/// Run `git diff --numstat <range...>` and sum the line stats across all files.
async fn numstat_totals(repo_path: &Path, range: &[&str]) -> anyhow::Result<(i64, i64)> {
    let mut args = vec!["diff", "--numstat"];
    args.extend_from_slice(range);
    let entries = parse_numstat_lines(&run_git_command(repo_path, &args).await?);
    Ok((
        entries.iter().filter_map(|entry| entry.additions).sum(),
        entries.iter().filter_map(|entry| entry.deletions).sum(),
    ))
}

pub async fn git_is_installed() -> bool {
    let mut cmd = git_command(None);
    cmd.arg("--version");
    cmd.output().await.is_ok_and(|o| o.status.success())
}

async fn run_git_empty_tree(repo_path: &Path) -> anyhow::Result<String> {
    run_git_trimmed(repo_path, &["hash-object", "-t", "tree", "--stdin"]).await
}

/// Aggregate working-tree diff statistics for the board and pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiffStats {
    /// Total lines added (tracked diff + line-counted untracked text files).
    pub added: i64,
    /// Total lines removed (tracked diff only).
    pub removed: i64,
}

/// Run `git diff --numstat -z --find-renames <base>` and sum its line totals; `-z` keeps paths
/// NUL-delimited and unquoted.
async fn run_git_worktree_numstat(repo_path: &Path, base: &str) -> anyhow::Result<(i64, i64)> {
    let stdout = run_git_command(
        repo_path,
        &["diff", "--numstat", "-z", "--find-renames", base],
    )
    .await?;
    Ok(parse_numstat_z(&stdout))
}

/// Parse `git diff --numstat -z` output into `(added, removed)` line totals. A rename or copy
/// prints an empty path field followed by the old and new paths as two extra NUL fields.
fn parse_numstat_z(stdout: &str) -> (i64, i64) {
    let mut fields = stdout.split('\0');
    let mut added = 0i64;
    let mut removed = 0i64;
    while let Some(field) = fields.next() {
        if field.is_empty() {
            continue;
        }
        let mut parts = field.splitn(3, '\t');
        let field_added = parts
            .next()
            .and_then(|v| v.parse::<i64>().ok())
            .unwrap_or(0);
        let field_removed = parts
            .next()
            .and_then(|v| v.parse::<i64>().ok())
            .unwrap_or(0);
        let Some(path) = parts.next() else {
            continue;
        };
        if path.is_empty() {
            let (Some(_old), Some(_new)) = (fields.next(), fields.next()) else {
                break;
            };
        }
        added += field_added;
        removed += field_removed;
    }
    (added, removed)
}

/// Working-tree snapshot for the board and pipeline: aggregate diff stats and whether HEAD is
/// unborn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GitWorktreeSnapshot {
    /// Aggregate line stats: tracked numstat plus line-counted untracked text files.
    pub stats: DiffStats,
    /// The repo has no commits (unborn HEAD): changes are measured against the empty tree.
    pub unborn_head: bool,
}

/// Sum the line counts of untracked `??` paths, bounded by the file and byte caps.
async fn classify_untracked_changes(repo_root: &Path, untracked: &[String]) -> i64 {
    let mut added = 0i64;
    let mut files_processed = 0usize;
    let mut bytes_read = 0u64;
    for path in untracked {
        if files_processed >= MAX_UNTRACKED_FILES_COUNTED || bytes_read >= MAX_UNTRACKED_BYTES_READ
        {
            continue;
        }
        let full_path = repo_root.join(path);
        let Ok(meta) = tokio::fs::metadata(&full_path).await else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        files_processed += 1;
        if meta.len() > MAX_UNTRACKED_SIZE {
            continue;
        }
        if bytes_read + meta.len() > MAX_UNTRACKED_BYTES_READ {
            continue;
        }
        let Ok(content) = tokio::fs::read(&full_path).await else {
            continue;
        };
        bytes_read += meta.len();
        // Invalid UTF-8 without a null byte is still binary, never text.
        if content.contains(&0) {
            continue;
        }
        let Ok(text) = String::from_utf8(content) else {
            continue;
        };
        #[expect(clippy::cast_possible_wrap)] // line count fits i64
        let lines = text.lines().count() as i64;
        added += lines;
    }
    added
}

/// Capture working-tree stats for a repository path. A `git status` failure is fatal: broken or
/// missing git never yields a snapshot.
pub async fn run_git_worktree_snapshot(repo_path: &Path) -> anyhow::Result<GitWorktreeSnapshot> {
    let repo_root =
        resolve_git_top_level(repo_path).context("Failed to resolve the repository top-level")?;
    // `-uall` names individual files inside untracked directories rather than collapsing them to
    // `dir/`.
    let porcelain = run_git_command(
        &repo_root,
        &["status", "--porcelain", "--untracked-files=all"],
    )
    .await?;
    let untracked = parse_untracked_from_porcelain(&porcelain);

    let (tracked_added, tracked_removed, unborn_head) =
        match run_git_worktree_numstat(&repo_root, "HEAD").await {
            Ok((added, removed)) => (added, removed, false),
            // `run_git_head` separates an unborn HEAD from other numstat failures — an unborn repo
            // still yields the full change set.
            Err(_) if run_git_head(&repo_root).await.is_err() => {
                let base = run_git_empty_tree(&repo_root).await?;
                let (added, removed) = run_git_worktree_numstat(&repo_root, &base)
                    .await
                    .context("Failed to compute working-tree diff stats")?;
                (added, removed, true)
            }
            Err(e) => return Err(e.context("Failed to compute working-tree diff stats")),
        };

    let untracked_added = classify_untracked_changes(&repo_root, &untracked).await;
    Ok(GitWorktreeSnapshot {
        stats: DiffStats {
            added: tracked_added + untracked_added,
            removed: tracked_removed,
        },
        unborn_head,
    })
}

/// Get `commit_hash`'s subject via `git log -1 --format=%s <hash>`.
pub async fn run_git_commit_message(repo_path: &Path, commit_hash: &str) -> anyhow::Result<String> {
    run_git_trimmed(repo_path, &["log", "-1", "--format=%s", commit_hash]).await
}

/// List new or untracked files: untracked (`??`) and staged-as-new (`A`) entries.
pub(crate) async fn list_new_or_untracked_files(repo_path: &Path) -> anyhow::Result<Vec<String>> {
    let porcelain = run_git_status(repo_path).await?;
    Ok(parse_new_files_from_porcelain(&porcelain))
}

/// One parsed `git status --porcelain` record: both status columns and the path.
///
/// `<XY><space><path>`. Git C-quotes a path that needs it, quoting each side of a rename pair
/// independently, so the path comes back unquoted and a rename yields its **destination**. A record
/// too short to hold a path, or one whose escapes do not decode, yields `None` and is skipped.
struct PorcelainRecord {
    index: char,
    worktree: char,
    path: String,
}

/// Parse one `git status --porcelain` record — see [`PorcelainRecord`].
fn parse_porcelain_record(line: &str) -> Option<PorcelainRecord> {
    let mut chars = line.chars();
    let index = chars.next()?;
    let worktree = chars.next()?;
    if chars.next()? != ' ' {
        return None;
    }
    let field = chars.as_str();
    if field.is_empty() {
        return None;
    }
    let path = if index == 'R' || index == 'C' || worktree == 'R' || worktree == 'C' {
        split_rename_paths(field)?
    } else {
        unquote_c_style(field)?
    };
    Some(PorcelainRecord {
        index,
        worktree,
        path,
    })
}

/// The paths of the records `select` accepts, in git's order.
fn parse_porcelain_paths(
    porcelain: &str,
    mut select: impl FnMut(&PorcelainRecord) -> bool,
) -> Vec<String> {
    porcelain
        .lines()
        .filter_map(parse_porcelain_record)
        .filter(|record| select(record))
        .map(|record| record.path)
        .collect()
}

/// The destination path of a rename or copy record, from its `<old> -> <new>` field.
///
/// The delimiter is the first ` -> ` outside a quoted span: git quotes each side independently, so
/// neither "starts quoted" nor "the last ` -> ` wins" identifies it. `None` when there is no
/// delimiter or the destination is not a path.
fn split_rename_paths(field: &str) -> Option<String> {
    let mut quoted = false;
    let mut escaped = false;
    for (at, c) in field.char_indices() {
        if escaped {
            escaped = false;
        } else if quoted && c == '\\' {
            escaped = true;
        } else if c == '"' {
            quoted = !quoted;
        } else if !quoted && let Some(destination) = field[at..].strip_prefix(" -> ") {
            return unquote_c_style(destination).filter(|path| !path.is_empty());
        }
    }
    None
}

/// New/added file paths: `??` and index-column `A` records; ` A` (intent-to-add) is excluded.
#[must_use]
fn parse_new_files_from_porcelain(porcelain: &str) -> Vec<String> {
    parse_porcelain_paths(porcelain, |record| {
        record.index == 'A' || (record.index == '?' && record.worktree == '?')
    })
}

/// Untracked file paths: `??` records only; a trailing-slash entry is a nested repository.
#[must_use]
fn parse_untracked_from_porcelain(porcelain: &str) -> Vec<String> {
    parse_porcelain_paths(porcelain, |record| {
        record.index == '?' && record.worktree == '?' && !record.path.ends_with('/')
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::test::{GIT_IDENTITY, init_temp_repo_unstored};

    #[tokio::test]
    async fn worktree_identity_is_read_only_and_matches_a_real_add() {
        let (_dir, repo_path) = init_temp_repo_unstored();
        std::fs::write(repo_path.join("tracked.txt"), b"changed\n").unwrap();
        std::fs::write(repo_path.join("untracked.txt"), b"new\n").unwrap();

        let status_before = run_git_status(&repo_path).await.unwrap();
        let index_before = run_git_write_tree(&repo_path).await.unwrap();
        let (head, tree) = run_git_worktree_identity(&repo_path).await.unwrap();

        assert_eq!(
            status_before,
            run_git_status(&repo_path).await.unwrap(),
            "the reading must not change the working-tree status",
        );
        assert_eq!(
            index_before,
            run_git_write_tree(&repo_path).await.unwrap(),
            "the reading must not touch the repository's own index",
        );

        run_git_add_all(&repo_path).await.unwrap();
        assert_eq!(
            tree,
            run_git_write_tree(&repo_path).await.unwrap(),
            "the identity must be what a real add -A stages",
        );
        assert_eq!(head, run_git_head(&repo_path).await.unwrap());
    }

    #[tokio::test]
    async fn worktree_identity_seeds_a_split_index_and_ignored_tracked_paths() {
        let (_dir, repo_path) = init_temp_repo_unstored();
        let status = std::process::Command::new("git")
            .args(["update-index", "--split-index"])
            .current_dir(&repo_path)
            .status()
            .expect("git update-index");
        assert!(status.success());
        std::fs::write(repo_path.join(".gitignore"), b"test.txt\n").unwrap();
        std::fs::write(repo_path.join("test.txt"), b"v2\n").unwrap();
        std::fs::write(repo_path.join("untracked.txt"), b"new\n").unwrap();

        let (_, tree) = run_git_worktree_identity(&repo_path).await.unwrap();
        run_git_add_all(&repo_path).await.unwrap();
        assert_eq!(
            tree,
            run_git_write_tree(&repo_path).await.unwrap(),
            "the identity must be what a real add -A stages",
        );
    }

    /// Build a git command with a hermetic config environment: `safe.directory` must come only from
    /// the injected `GIT_CONFIG_*` env, never from the developer's gitconfig (which may list the
    /// repo or use `*`). `GIT_TEST_ASSUME_DIFFERENT_OWNER=1` simulates a foreign owner without
    /// root.
    fn hermetic_git_command(repo_root: Option<&Path>) -> tokio::process::Command {
        let mut cmd = git_command(repo_root);
        cmd.env("GIT_CONFIG_GLOBAL", "/dev/null");
        cmd.env("GIT_CONFIG_NOSYSTEM", "1");
        cmd.env("GIT_TEST_ASSUME_DIFFERENT_OWNER", "1");
        cmd
    }

    #[tokio::test]
    async fn test_safe_directory_injection_bypasses_dubious_ownership() {
        let (_dir, repo_path) = init_temp_repo_unstored();

        let mut cmd = hermetic_git_command(Some(&repo_path));
        cmd.arg("status").arg("--porcelain").current_dir(&repo_path);
        let out = cmd.output().await.expect("run git status");
        assert!(
            out.status.success(),
            "git status must succeed with safe.directory injected: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[tokio::test]
    async fn test_without_safe_directory_fails_dubious_ownership() {
        let (_dir, repo_path) = init_temp_repo_unstored();

        let mut cmd = hermetic_git_command(None);
        cmd.arg("status").arg("--porcelain").current_dir(&repo_path);
        let out = cmd.output().await.expect("run git status");
        assert!(
            !out.status.success(),
            "git must refuse dubious ownership without safe.directory injection"
        );
    }

    #[tokio::test]
    async fn test_safe_directory_injects_top_level_for_subdir_workspace() {
        let (_dir, repo_path) = init_temp_repo_unstored();
        let subdir = repo_path.join("src");
        std::fs::create_dir(&subdir).expect("create subdir");

        let mut cmd = hermetic_git_command(Some(&subdir));
        cmd.arg("status").arg("--porcelain").current_dir(&subdir);
        let out = cmd.output().await.expect("run git status");
        assert!(
            out.status.success(),
            "git from a repo subdir must match the repo top-level safe.directory: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    #[tokio::test]
    async fn test_run_git_worktree_snapshot_with_changes() {
        let (_dir, repo_path) = init_temp_repo_unstored();
        std::fs::write(
            repo_path.join("test.txt"),
            b"line1\nline2 modified\nline3\nline4\n",
        )
        .expect("write modified file");
        let snap = run_git_worktree_snapshot(&repo_path)
            .await
            .expect("worktree snapshot");
        assert_eq!(snap.stats.added, 2, "two lines added (modified + new line)");
        assert_eq!(snap.stats.removed, 1, "one line removed (line2)");
        assert!(!snap.unborn_head);
    }

    #[tokio::test]
    async fn test_run_git_worktree_snapshot_skips_binary_and_oversized_untracked_files() {
        let (_dir, repo_path) = init_temp_repo_unstored();
        std::fs::write(repo_path.join("binary.bin"), b"line1\nline2\x00\n")
            .expect("write binary file");
        let size = usize::try_from(MAX_UNTRACKED_SIZE).expect("cap fits usize") + 1;
        std::fs::write(repo_path.join("large.bin"), vec![b'a'; size]).expect("write large file");

        let snap = run_git_worktree_snapshot(&repo_path)
            .await
            .expect("worktree snapshot");
        assert_eq!(snap.stats.added, 0, "neither file is line-counted");
        assert_eq!(snap.stats.removed, 0, "no removed lines");
    }

    #[expect(clippy::cast_possible_wrap)] // MAX_UNTRACKED_FILES_COUNTED is a small compile-time cap
    #[tokio::test]
    async fn test_run_git_worktree_snapshot_bounded_file_count_cap() {
        let (_dir, repo_path) = init_temp_repo_unstored();

        std::fs::create_dir_all(repo_path.join("big_dir")).expect("create directory");
        for i in 0..(MAX_UNTRACKED_FILES_COUNTED + 50) {
            std::fs::write(
                repo_path.join("big_dir").join(format!("f{i}")),
                format!("x{i}\n"),
            )
            .expect("write counted file");
        }

        let snap = run_git_worktree_snapshot(&repo_path)
            .await
            .expect("worktree snapshot");
        assert_eq!(
            snap.stats.added, MAX_UNTRACKED_FILES_COUNTED as i64,
            "only the first cap files are line-counted"
        );
        assert_eq!(snap.stats.removed, 0);
    }

    #[tokio::test]
    async fn test_run_git_worktree_snapshot_gitignore_respected_in_directory() {
        let (_dir, repo_path) = init_temp_repo_unstored();

        // Committed so the `.gitignore` is not itself counted as untracked.
        std::fs::write(repo_path.join(".gitignore"), b"ignored.log\n").expect("write gitignore");
        run_git_command(&repo_path, &["add", ".gitignore"])
            .await
            .expect("git add .gitignore");
        let mut commit = GIT_IDENTITY.to_vec();
        commit.extend(["commit", "-q", "-m", "add .gitignore"]);
        git_ok(&repo_path, &commit);

        std::fs::create_dir_all(repo_path.join("new_dir")).expect("create directory");
        std::fs::write(repo_path.join("new_dir/keep.rs"), b"aa\nbb\n").expect("write kept file");
        std::fs::write(repo_path.join("new_dir/ignored.log"), b"ignored\n")
            .expect("write ignored file");

        let snap = run_git_worktree_snapshot(&repo_path)
            .await
            .expect("worktree snapshot");
        assert_eq!(
            snap.stats.added, 2,
            "gitignored file inside a directory is not counted"
        );
        assert_eq!(snap.stats.removed, 0);
    }

    #[tokio::test]
    async fn test_run_git_worktree_snapshot_unborn_head() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let repo_path = dir.path().to_path_buf();
        let status = std::process::Command::new("git")
            .args(["init", "-q"])
            .current_dir(&repo_path)
            .status()
            .expect("git init");
        assert!(status.success());

        std::fs::write(repo_path.join("first.rs"), b"fn main() {}\n")
            .expect("write untracked file");
        std::fs::write(repo_path.join("staged.rs"), b"a\nb\n").expect("write staged file");
        run_git_command(&repo_path, &["add", "staged.rs"])
            .await
            .expect("git add staged file");

        let snap = run_git_worktree_snapshot(&repo_path)
            .await
            .expect("worktree snapshot");
        assert_eq!(
            snap.stats.added, 3,
            "staged and untracked lines both counted despite unborn HEAD"
        );
        assert_eq!(snap.stats.removed, 0);
        assert!(snap.unborn_head, "unborn HEAD must be flagged");
    }

    fn git_ok(repo_path: &Path, args: &[&str]) -> std::process::Output {
        let output = std::process::Command::new("git")
            .args(args)
            .current_dir(repo_path)
            .output()
            .expect("run git");
        assert!(
            output.status.success(),
            "git {} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr)
        );
        output
    }

    #[test]
    fn parse_numstat_lines_skips_short_lines_and_defaults_non_numeric_counts() {
        let entries = parse_numstat_lines(
            "12\t3\tsrc/main.rs\n-\t-\tassets/logo.png\nbad line\n7\tx\tweird.rs\n\n",
        );
        assert_eq!(
            entries,
            vec![
                NumstatEntry {
                    additions: Some(12),
                    deletions: Some(3),
                    path: "src/main.rs".to_string(),
                },
                NumstatEntry {
                    additions: None,
                    deletions: None,
                    path: "assets/logo.png".to_string(),
                },
                NumstatEntry {
                    additions: Some(7),
                    deletions: Some(0),
                    path: "weird.rs".to_string(),
                },
            ]
        );
    }

    /// The untracked mode is pinned so the owner's `status.showUntrackedFiles` cannot decide what
    /// the pipeline sees.
    #[tokio::test]
    async fn status_readers_pin_the_untracked_mode() {
        let (_dir, repo_path) = init_temp_repo_unstored();
        std::fs::create_dir(repo_path.join("sub")).unwrap();
        std::fs::write(repo_path.join("sub/file.txt"), b"new\n").unwrap();
        // A nested repository is listed as its collapsed directory entry.
        let nested = repo_path.join("nested");
        std::fs::create_dir(&nested).unwrap();
        run_git_command(&nested, &["init", "-q"]).await.unwrap();
        run_git_command(&repo_path, &["config", "status.showUntrackedFiles", "no"])
            .await
            .unwrap();

        let porcelain = run_git_status(&repo_path).await.unwrap();
        assert!(
            porcelain.lines().any(|line| line == "?? sub/"),
            "untracked files must stay visible with the owner's mode off:\n{porcelain}"
        );

        assert_eq!(
            list_new_or_untracked_files(&repo_path).await.unwrap(),
            ["nested/", "sub/"],
            "the listing must keep the collapsed directory entry, not read as empty"
        );
    }
}
