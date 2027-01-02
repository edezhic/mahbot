//! Path validation and resolution for tool file operations.
//!
//! The boundary is the tool's [`PathAccess`], fixed when a role's toolset is built: workspace-only,
//! a workspace's plans folder, the pipeline roles' read allowlist, or unrestricted.
//!
//! Three rules: the live stores are refused by location ([`StoreFile`]) for every read and write; a
//! write never puts a directory where the workspace keeps its memory ([`refuse_memory_directory`]);
//! a managed workspace is refused, for the unrestricted writer only. The photo tool resolves
//! through [`resolve_tool_path_with_base`] alone, so none applies to it.

use anyhow::Context;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

/// What a file tool may reach. Fixed when a role's toolset is built ([`crate::Role::tools`]), never
/// per call.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PathAccess {
    Workspace,
    /// The Manager's plans-bound tools: the workspace's plans folder alone, like [`Self::Workspace`]
    /// but without the workspace memory-file rule and with plans-folder refusal wording.
    Plans,
    /// The pipeline roles and every general read: the workspace plus the read allowlist; for
    /// writes, [`Self::Workspace`].
    Allowlisted,
    /// The admin Assistant: any path the shell could name, minus [`StoreFile`] and
    /// [`unrestricted_write_refusal`].
    Unrestricted,
}

/// The folder name a bounded path access frames its refusals with.
fn access_frame(access: PathAccess) -> &'static str {
    if access == PathAccess::Plans {
        "plans folder"
    } else {
        "workspace"
    }
}

/// True when `s` contains glob metacharacters (`*`, `?`, `[`, and optionally `]`). The read tool
/// counts a lone `]` as a glob signal; the shell sandbox does not.
#[must_use]
pub(crate) fn contains_glob(s: &str, include_close_bracket: bool) -> bool {
    s.contains(['*', '?', '[']) || (include_close_bracket && s.contains(']'))
}

/// Shell-quote for POSIX: single quotes, an embedded `'` as `'\''`, so nothing expands.
pub(crate) fn shell_quote(s: &str) -> String {
    let escaped = s.replace('\'', "'\\''");
    format!("'{escaped}'")
}

/// Canonicalize the parent of `path` and rejoin the original name: symlinks settle, the final
/// component is kept because the file may not exist yet, and the verbatim prefix is dropped.
/// Errors when there is no parent or file name, or canonicalization fails.
async fn canonicalize_parent_and_join(path: &Path) -> std::io::Result<PathBuf> {
    let parent = path.parent().ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "no parent directory")
    })?;
    let name = path
        .file_name()
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "no file name"))?;
    let canon_parent = tokio::fs::canonicalize(parent).await?;
    Ok(crate::util::strip_verbatim_prefix(&canon_parent).join(name))
}

/// Fallback when `canonicalize` returns `NotFound` but the lexical path is a directory.
async fn resolve_directory_read_fallback(full_path: &Path) -> Option<PathBuf> {
    let meta = tokio::fs::symlink_metadata(full_path).await.ok()?;
    if !meta.is_dir() {
        return None;
    }

    let resolved = canonicalize_parent_and_join(full_path).await.ok()?;
    if tokio::fs::symlink_metadata(&resolved)
        .await
        .is_ok_and(|m| m.is_dir())
    {
        return Some(resolved);
    }

    Some(full_path.to_path_buf())
}

/// Resolve and validate a file target for write/edit operations.
///
/// Below [`PathAccess::Unrestricted`] the write stays inside the workspace, checked before and
/// after canonicalization (the extra *read* paths are not writable), and a directory at the root
/// memory file's name is refused first ([`refuse_memory_directory`]). Only the parent is
/// canonicalized, and an existing symlink target is refused; `ensure_parent` creates the parent
/// directories before that. [`PathAccess::Unrestricted`] resolves the file the write would really
/// land in ([`resolve_unrestricted_write`]).
pub(crate) async fn resolve_write_target(
    workspace_root: &Path,
    path: &str,
    ensure_parent: bool,
    access: PathAccess,
) -> anyhow::Result<PathBuf> {
    let full_path = resolve_tool_path_with_base(path, workspace_root, access)?;

    if access != PathAccess::Plans {
        refuse_memory_directory(workspace_root, &full_path, path)?;
    }

    if access == PathAccess::Unrestricted {
        return resolve_unrestricted_write(workspace_root, &full_path, path, ensure_parent).await;
    }

    // The live stores are refused by location for every holder, before anything is created.
    if let Some(StoreFile::Live) = product_store_file(&full_path) {
        return Err(live_store_refusal("write to", path));
    }

    // Pre-canonicalization check — the workspace frame, no extra allowed paths
    if !is_path_safe_for_workspace(path, workspace_root) {
        let frame = access_frame(access);
        anyhow::bail!(
            "forbidden: cannot write to {path}: outside the {frame} — hint: writes are only \
             allowed inside the {frame} ({}); use a path under it",
            workspace_root.display()
        );
    }

    let Some(parent) = full_path.parent() else {
        anyhow::bail!("Invalid path: missing parent directory");
    };

    if ensure_parent {
        tokio::fs::create_dir_all(parent)
            .await
            .context("Failed to create parent directories")?;
    }

    let resolved_target = canonicalize_parent_and_join(&full_path)
        .await
        .context("Failed to resolve file path")?;

    // Post-canonicalization half of the store rule: a symlinked parent is invisible in the
    // spelling.
    if let Some(StoreFile::Live) = product_store_file(&resolved_target) {
        return Err(live_store_refusal("write to", path));
    }

    let Some(resolved_parent) = resolved_target.parent() else {
        anyhow::bail!("Invalid canonicalized path: missing parent directory");
    };

    if !is_path_safe_for_workspace(&resolved_parent.to_string_lossy(), workspace_root) {
        let frame = access_frame(access);
        anyhow::bail!(
            "forbidden: cannot write to {}: resolves outside the {frame} — hint: writes are \
             only allowed inside the {frame} ({}); check for symlinks pointing outside it",
            resolved_parent.display(),
            workspace_root.display()
        );
    }

    // Explicit symlink refusal (read resolves symlinks via canonicalize instead)
    if let Ok(meta) = tokio::fs::symlink_metadata(&resolved_target).await
        && meta.file_type().is_symlink()
    {
        let frame = access_frame(access);
        anyhow::bail!(
            "forbidden: cannot write to {}: it is a symlink — hint: write to the symlink's \
             resolved target directly, provided it stays inside the {frame}",
            resolved_target.display()
        );
    }

    refuse_non_regular_target(&resolved_target, path).await?;

    Ok(resolved_target)
}

/// The workspace's memory is a file, never a folder: a directory under its name would make the
/// memory unwritable and silently skipped. Refused for every caller.
fn refuse_memory_directory(
    workspace_root: &Path,
    full_path: &Path,
    requested: &str,
) -> anyhow::Result<()> {
    let full = normalize_path(&crate::util::strip_verbatim_prefix(full_path));
    let frame = normalize_path(&crate::util::strip_verbatim_prefix(workspace_root));
    if full.strip_prefix(&frame).is_ok_and(under_root_memory) {
        anyhow::bail!(
            "forbidden: cannot write to {requested}: `{}` is the workspace's memory file, not a \
             folder — hint: write inside a directory of its own",
            crate::prompt::MEMORY_FILE
        );
    }
    Ok(())
}

/// Refuse a target that exists as anything but a regular file: no bounded read, and nobody writes
/// over a directory.
async fn refuse_non_regular_target(resolved_target: &Path, requested: &str) -> anyhow::Result<()> {
    if let Ok(meta) = tokio::fs::symlink_metadata(resolved_target).await
        && !meta.is_file()
    {
        anyhow::bail!(
            "forbidden: cannot write to {requested}: {} already exists and is not a regular file \
             — hint: only a regular file can be written; create a file inside a directory instead \
             of over it",
            resolved_target.display()
        );
    }
    Ok(())
}

/// Resolve a write for the admin's Assistant: any path the shell could name, minus the product's
/// store files and the managed workspaces. The deepest existing ancestor is canonicalized first.
async fn resolve_unrestricted_write(
    own_workspace: &Path,
    full_path: &Path,
    requested: &str,
    ensure_parent: bool,
) -> anyhow::Result<PathBuf> {
    let resolved = resolve_through_existing_ancestor(full_path)
        .await
        .with_context(|| format!("Failed to resolve file path: {}", full_path.display()))?;
    // A dangling final component is a link the walk cannot settle: follow it to the file it names.
    let resolved = follow_final_links(resolved).await?;

    // The list is read before anything is judged, so an unreadable one is a refusal.
    let managed = managed_workspace_paths(requested).await?;
    // Only the resolved file is judged, never the spelling it came in as.
    if let Some(err) = unrestricted_write_refusal(own_workspace, &resolved, requested, &managed) {
        return Err(err);
    }

    refuse_non_regular_target(&resolved, requested).await?;

    if ensure_parent && let Some(parent) = resolved.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .context("Failed to create parent directories")?;
    }

    Ok(resolved)
}

/// The refusal an admin write meets, or `None`: both are by location, never content.
/// `own_workspace` outranks the managed-workspace rule.
fn unrestricted_write_refusal(
    own_workspace: &Path,
    candidate: &Path,
    requested: &str,
    managed: &[(String, PathBuf)],
) -> Option<anyhow::Error> {
    match product_store_file(candidate) {
        Some(StoreFile::Live) => return Some(live_store_refusal("write to", requested)),
        Some(StoreFile::Copy) => {
            return Some(anyhow::anyhow!(
                "forbidden: cannot write to {requested}: it is a copy the service keeps of its own \
                 databases — hint: only the service's own copies are closed; every other database \
                 (its format notwithstanding) is an ordinary file"
            ));
        }
        None => {}
    }
    if is_within_ignoring_case(candidate, &crate::util::canonical_or_self(own_workspace)) {
        return None;
    }
    // The shared plans folders stay writable for the admin Assistant even when a managed workspace
    // encloses the storage root.
    if is_within_ignoring_case(candidate, &crate::plans::canonical_root()) {
        return None;
    }
    managed
        .iter()
        .find(|(_, path)| is_within_ignoring_case(candidate, path))
        .map(|(name, _)| {
            anyhow::anyhow!(
                "forbidden: cannot write to {requested}: it is inside the managed workspace \
                 '{name}' — hint: work in a project belongs to that project's manager; \
                 the admin's own workspace and any other folder stay writable"
            )
        })
}

/// The managed workspaces, by name and path. An unreadable list is an error, never empty: a write
/// that cannot see which areas are managed is refused.
async fn managed_workspace_paths(requested: &str) -> anyhow::Result<Vec<(String, PathBuf)>> {
    managed_workspace_paths_from(crate::users::managed_workspaces().await, requested)
}

/// [`managed_workspace_paths`] over an already-read list, so the refusal is decided store-free.
fn managed_workspace_paths_from(
    read: anyhow::Result<Vec<crate::Workspace>>,
    requested: &str,
) -> anyhow::Result<Vec<(String, PathBuf)>> {
    read.map(|managed| {
        managed
            .into_iter()
            .map(|ws| (ws.name, PathBuf::from(ws.path)))
            .collect()
    })
    .map_err(|e| {
        anyhow::anyhow!(
            "forbidden: cannot write to {requested}: the managed workspaces cannot be \
             read ({e}) — hint: the refusal is the safe answer for a write; retry once the \
             product's own stores are available"
        )
    })
}

/// Canonicalize the deepest existing ancestor of `path` and re-append what lies below it. A `..`
/// behind a symlinked component settles through the filesystem, as the shell settles it.
async fn resolve_through_existing_ancestor(path: &Path) -> std::io::Result<PathBuf> {
    let components: Vec<std::path::Component<'_>> = path.components().collect();
    let mut last_error = None;
    for keep in (1..=components.len()).rev() {
        let mut ancestor = PathBuf::new();
        for component in &components[..keep] {
            ancestor.push(component.as_os_str());
        }
        match tokio::fs::canonicalize(&ancestor).await {
            Ok(resolved) => {
                let mut out = crate::util::strip_verbatim_prefix(&resolved);
                for component in &components[keep..] {
                    out.push(component.as_os_str());
                }
                return Ok(normalize_path(&out));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => last_error = Some(e),
            Err(e) => return Err(e),
        }
    }
    Err(last_error.unwrap_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("no existing ancestor for {}", path.display()),
        )
    }))
}

/// How many links a resolved path may end in before the chain is refused as a loop.
const MAX_FINAL_LINKS: usize = 32;

/// Settle a symlink chain at the END of `resolved`, which [`resolve_through_existing_ancestor`]
/// cannot canonicalize. Nothing is created.
async fn follow_final_links(resolved: PathBuf) -> std::io::Result<PathBuf> {
    let mut resolved = resolved;
    for _ in 0..MAX_FINAL_LINKS {
        match tokio::fs::symlink_metadata(&resolved).await {
            Ok(meta) if meta.file_type().is_symlink() => {
                let target = tokio::fs::read_link(&resolved).await?;
                let next = match resolved.parent() {
                    Some(parent) if !target.is_absolute() => parent.join(&target),
                    _ => target,
                };
                resolved = resolve_through_existing_ancestor(&next).await?;
            }
            _ => return Ok(resolved),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        format!(
            "too many levels of symbolic links resolving {} — hint: break the link loop and \
             retry",
            resolved.display()
        ),
    ))
}

/// Resolve and validate a file path for read operations.
///
/// `access` decides the boundary ([`check_path_read_allowed`]), checked before and after
/// canonicalization. Anything but a regular file or a directory is refused for every role: no
/// bounded read exists for a device, socket or channel. It canonicalizes the **full path**.
pub(crate) async fn resolve_read_target(
    workspace_root: &Path,
    path: &str,
    access: PathAccess,
) -> anyhow::Result<PathBuf> {
    let full_path = resolve_tool_path_with_base(path, workspace_root, access)?;

    // Pre-canonicalization check — allows EXTRA_READ_ALLOWED paths outside the workspace.
    check_path_read_allowed(path, workspace_root, access)?;

    let resolved_path = match tokio::fs::canonicalize(&full_path).await {
        Ok(resolved) => crate::util::strip_verbatim_prefix(&resolved),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            resolve_directory_read_fallback(&full_path)
                .await
                .ok_or_else(|| anyhow::anyhow!("File not found: {}", full_path.display()))?
        }
        Err(e) => {
            return Err(match e.kind() {
                std::io::ErrorKind::PermissionDenied => {
                    anyhow::anyhow!("Permission denied: {}", full_path.display())
                }
                _ => anyhow::anyhow!("Failed to resolve file path: {}: {e}", full_path.display()),
            });
        }
    };

    check_path_read_allowed(&resolved_path.to_string_lossy(), workspace_root, access)?;

    // Anything but a regular file or a directory has no bounded read, whatever the policy.
    let meta = tokio::fs::metadata(&resolved_path)
        .await
        .map_err(|e| anyhow::anyhow!("Failed to read {}: {e}", resolved_path.display()))?;
    if !meta.is_file() && !meta.is_dir() {
        anyhow::bail!(
            "forbidden: cannot read {path}: {} is neither a regular file nor a directory — hint: \
             the read tool reads regular files and lists directories only",
            resolved_path.display()
        );
    }

    Ok(resolved_path)
}

/// Resolve a file a tool's own output refers to, or `None` when it must not be loaded:
/// [`resolve_read_target`]'s gate on both spellings, plus a regular file and the size limit
/// ([`super::MAX_FILE_SIZE_BYTES`]). Silent by design.
pub(crate) fn resolve_reference_target(
    candidate: &Path,
    workspace_root: &Path,
    access: PathAccess,
) -> Option<PathBuf> {
    check_path_read_allowed(&candidate.to_string_lossy(), workspace_root, access).ok()?;
    let resolved = crate::util::strip_verbatim_prefix(&std::fs::canonicalize(candidate).ok()?);
    check_path_read_allowed(&resolved.to_string_lossy(), workspace_root, access).ok()?;
    let meta = std::fs::metadata(&resolved).ok()?;
    (meta.is_file() && meta.len() <= super::MAX_FILE_SIZE_BYTES).then_some(resolved)
}

/// Lexically normalize a path by resolving `.` and `..` with no I/O.
///
/// - `RootDir` is the root anchor; `CurDir` is dropped.
/// - `ParentDir` pops the last `Normal`; with none left an absolute path drops it (it cannot go
///   above root) while a relative path keeps it.
///
/// # Limitations
///
/// Symlinks are not resolved, so a link inside an allowed root that points outside it is not
/// detectable here; a Windows `Prefix` (`C:`) is an anchor `..` cannot escape.
#[must_use]
pub(crate) fn normalize_path(path: &Path) -> PathBuf {
    use std::path::Component;

    let mut normalized: Vec<Component<'_>> = Vec::new();
    let mut is_absolute = false;

    for component in path.components() {
        match component {
            Component::RootDir => {
                is_absolute = true;
                normalized.push(component);
            }
            Component::Prefix(prefix) => {
                is_absolute = true;
                normalized.push(Component::Prefix(prefix));
            }
            Component::CurDir => {
                // `.` is the directory the path is already in, so it contributes nothing.
            }
            Component::Normal(_) => {
                normalized.push(component);
            }
            Component::ParentDir => {
                if let Some(last) = normalized.last() {
                    if matches!(last, Component::Normal(_)) {
                        normalized.pop();
                    } else {
                        // Nothing to pop: a leading `..` survives only on a relative path.
                        if !is_absolute {
                            normalized.push(component);
                        }
                    }
                } else {
                    // An empty path: a leading `..` survives only on a relative path.
                    if !is_absolute {
                        normalized.push(component);
                    }
                }
            }
        }
    }

    let mut result = PathBuf::new();
    for component in &normalized {
        result.push(component.as_os_str());
    }
    result
}

/// Whether `path`, tilde-expanded and lexically normalized, is under any of `roots`. Normalization
/// follows expansion, so `../` cannot escape by lexical traversal; the comparison is
/// [`crate::util::is_within`], which settles the spelling on both sides.
pub(crate) fn is_path_under_roots(path: &Path, roots: &[PathBuf]) -> bool {
    let expanded = crate::util::expand_tilde(&path.to_string_lossy());
    let normalized = normalize_path(&expanded);
    roots
        .iter()
        .any(|root| crate::util::is_within(&normalized, root))
}

/// Directories the product keeps to itself at any depth: `.git`, the HyperFrames state, the secret
/// store.
const CLOSED_DIRS: &[&str] = &[".git", ".hyperframes", ".secrets"];

/// The custom-tool catalogue's own directory, closed at the top level of a workspace only.
const CLOSED_TOP_DIR: &str = crate::users::SHARED_DIR;

/// The product-owned area a workspace-relative path lies in: [`CLOSED_DIRS`] at any depth,
/// `shared/` at the top. Those tools refuse these, case-insensitively.
#[must_use]
pub(crate) fn closed_area(relative: &Path) -> Option<&'static str> {
    for (depth, component) in relative.components().enumerate() {
        let Some(name) = component.as_os_str().to_str() else {
            continue;
        };
        if depth == 0 && name.eq_ignore_ascii_case(CLOSED_TOP_DIR) {
            return Some(CLOSED_TOP_DIR);
        }
        if let Some(closed) = CLOSED_DIRS
            .iter()
            .find(|dir| dir.eq_ignore_ascii_case(name))
        {
            return Some(closed);
        }
    }
    None
}

struct OwnerTempFolders {
    lexical: PathBuf,
    canonical: Option<PathBuf>,
}

impl OwnerTempFolders {
    /// The folder as the platform answers it now, so the answer is never a captured one.
    fn resolve() -> Option<Self> {
        let lexical = crate::temp::owner_user_temp_dir()?;
        let canonical = std::fs::canonicalize(&lexical)
            .ok()
            .filter(|canonical| *canonical != lexical);
        Some(Self { lexical, canonical })
    }

    fn push_roots(self, roots: &mut Vec<PathBuf>) {
        for root in [Some(self.lexical), self.canonical].into_iter().flatten() {
            if !roots.contains(&root) {
                roots.push(root);
            }
        }
    }

    fn contains(&self, path: &Path) -> bool {
        is_path_under_roots(path, std::slice::from_ref(&self.lexical))
            || self
                .canonical
                .as_ref()
                .is_some_and(|canonical| is_path_under_roots(path, std::slice::from_ref(canonical)))
    }

    fn is_spelling(&self, path: &Path) -> bool {
        paths_same_or_canonical(path, &self.lexical)
            || self
                .canonical
                .as_ref()
                .is_some_and(|canonical| paths_same_or_canonical(path, canonical))
    }
}

/// The canonical temp/scratch roots the read-only shell guard judges against; the owner's folder is
/// resolved per call, being keyed on the uid.
#[must_use]
pub(crate) fn allowed_temp_roots() -> Vec<PathBuf> {
    let mut roots = ALLOWED_TEMP_ROOTS.clone();
    if let Some(owner) = OwnerTempFolders::resolve() {
        owner.push_roots(&mut roots);
    }
    roots
}

fn is_path_in_extra_allowed(path: &Path) -> bool {
    is_path_under_roots(path, &EXTRA_READ_ALLOWED)
        || OwnerTempFolders::resolve().is_some_and(|owner| owner.contains(path))
}

fn paths_same_or_canonical(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

/// Whether `path` is an OS temp root itself. Permissive about spellings, but the macOS per-user
/// folder only for the owner: another user's is their scratch.
fn is_os_temp_root(path: &Path) -> bool {
    let check_path = crate::util::expand_tilde(&path.to_string_lossy());

    if paths_same_or_canonical(&check_path, &std::env::temp_dir()) {
        return true;
    }

    for var in ["TMPDIR", "TEMP", "TMP"] {
        if let Ok(val) = std::env::var(var) {
            let env_path = PathBuf::from(val);
            if paths_same_or_canonical(&check_path, &env_path) {
                return true;
            }
        }
    }

    #[cfg(unix)]
    {
        for prefix in ["/tmp", "/private/tmp", "/var/tmp"] {
            if paths_same_or_canonical(&check_path, Path::new(prefix)) {
                return true;
            }
        }
    }

    OwnerTempFolders::resolve().is_some_and(|owner| owner.is_spelling(&check_path))
}

pub(crate) fn format_spill_filename() -> String {
    format!("spill_{:04x}.txt", rand::random::<u16>())
}

/// Whether `name` is a mahbot shell spill/full log name: `spill_XXXX.txt` or `.full.log`.
fn is_mahbot_spill_filename(name: &str) -> bool {
    if name.ends_with(".full.log") {
        return true;
    }
    name.strip_circumfix("spill_", ".txt")
        .is_some_and(|hex| hex.len() == 4 && hex.chars().all(|c| c.is_ascii_hexdigit()))
}

fn is_mahbot_spill_shaped(path: &Path) -> bool {
    if !path.is_absolute() {
        return false;
    }
    let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    if !is_mahbot_spill_filename(file_name) {
        return false;
    }
    path.parent()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        == Some(".agent")
}

/// Whether `path`'s grandparent directory is an OS temp/scratch root — the "on OS temp" half of
/// the spill check, e.g. `/tmp` for `/tmp/.agent/spill_ab12.txt`. The shape check is separate
/// ([`is_mahbot_spill_shaped`]).
fn is_grandparent_temp_root(path: &Path) -> bool {
    path.parent()
        .and_then(|p| p.parent())
        .is_some_and(is_os_temp_root)
}

/// Sidecar suffixes of a store file — its write-ahead log and journal siblings, refused with it.
const STORE_SIDECAR_SUFFIXES: &[&str] = &["-wal", "-shm", "-journal"];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum StoreFile {
    /// One of the two live stores. The service holds whole-file locks on them, so opening one, even
    /// briefly to read a header, silently releases those locks for the process's life. Never
    /// opened.
    Live,
    /// A copy the service keeps for itself; static, so readable, and refused only by the
    /// unrestricted writer.
    Copy,
}

/// Whether `path` is inside `base`, comparing every component without ASCII case: the rules are
/// location rules on volumes that compare names without case. On a case-sensitive volume this
/// over-refuses behind a refusal (accepted).
#[must_use]
fn is_within_ignoring_case(candidate: &Path, base: &Path) -> bool {
    let candidate = crate::util::strip_verbatim_prefix(candidate);
    let base = crate::util::strip_verbatim_prefix(base);
    let mut candidate = candidate.components();
    let mut base = base.components();
    loop {
        match (candidate.next(), base.next()) {
            (_, None) => return true,
            (Some(candidate), Some(base)) => {
                if !candidate.as_os_str().eq_ignore_ascii_case(base.as_os_str()) {
                    return false;
                }
            }
            (None, Some(_)) => return false,
        }
    }
}

/// A path's spelling normalised the way every store-path check compares it.
fn store_candidate(path: &Path) -> PathBuf {
    normalize_path(&crate::util::expand_tilde(&path.to_string_lossy()))
}

/// The store file `candidate` spells by location and name: inside `root`'s store directory — in
/// its written or canonical spelling — under a store name. Location and name only; the file is
/// not touched.
fn store_file_by_location(root: &Path, candidate: &Path) -> Option<StoreFile> {
    let db_dir = crate::db::store_dir(root);
    let in_store_dir = is_within_ignoring_case(candidate, &db_dir)
        || is_within_ignoring_case(candidate, &crate::util::canonical_or_self(&db_dir));
    in_store_dir.then(|| store_name_at(candidate)).flatten()
}

/// Classify `path` as one of the product's store files — by location and name, and by file
/// identity so a hard link or symlink to a live store under another name is caught too. Location
/// and name are checked lexically first; an existing path is canonicalised once, so a symlinked
/// store directory or a symlink under another name is classified by what it really names, and a
/// copy-shaped name that aliases a live store is still refused. Identity comes from `stat`/an
/// attributes-only handle; the file is never opened for reading or writing.
fn store_file_at(root: &Path, path: &Path) -> Option<StoreFile> {
    let candidate = store_candidate(path);
    let lexical = store_file_by_location(root, &candidate);
    if lexical == Some(StoreFile::Live) {
        return Some(StoreFile::Live);
    }
    let Ok(canonical) = std::fs::canonicalize(&candidate) else {
        return lexical;
    };
    let canonical = crate::util::strip_verbatim_prefix(&canonical);
    let named = store_file_by_location(root, &canonical);
    if named == Some(StoreFile::Live) || is_live_store_identity(root, &canonical) {
        return Some(StoreFile::Live);
    }
    named.or(lexical)
}

/// The store file a path's location-independent name spells: only the two live stores and their
/// journal tails are live; copies and retired families are [`StoreFile::Copy`].
fn store_name_at(path: &Path) -> Option<StoreFile> {
    let name = path.file_name()?.to_str()?;
    let base = STORE_SIDECAR_SUFFIXES
        .iter()
        .find_map(|suffix| crate::util::strip_suffix_ignoring_case(name, suffix))
        .unwrap_or(name);
    let lowered = base.to_ascii_lowercase();
    // `{store}.db` is a live store — only the two the service runs on.
    if let Some(stem) = lowered.strip_suffix(".db")
        && (stem == crate::db::CONSOLIDATED_DB_NAME || stem == crate::db::LOG_DB_NAME)
    {
        return Some(StoreFile::Live);
    }
    // `{store}.db.{copy}` is a copy of ANY store, retired names included. The naming contract is
    // `db::debug`'s, so a copy is recognised through it.
    if let Some((_, rest)) = lowered.split_once(".db")
        && rest.starts_with(crate::db::REBUILD_TEMP_MARKER)
    {
        return Some(StoreFile::Copy);
    }
    crate::db::debug::parse_family_name(base).map(|_| StoreFile::Copy)
}

#[cfg(unix)]
type FileIdentity = (u64, u64);
#[cfg(windows)]
type FileIdentity = (u32, u64);
#[cfg(not(any(unix, windows)))]
type FileIdentity = ();

/// The filesystem identity and link count of `path`, or `None` when it does not exist. Read
/// without opening the file for data: a `stat` on unix, an attributes-only shared handle on
/// Windows.
#[cfg(unix)]
fn file_identity(path: &Path) -> Option<(FileIdentity, u64)> {
    use std::os::unix::fs::MetadataExt as _;
    let meta = std::fs::metadata(path).ok()?;
    Some(((meta.dev(), meta.ino()), meta.nlink()))
}

/// The filesystem identity and link count of `path`: volume serial and file index.
#[cfg(windows)]
fn file_identity(path: &Path) -> Option<(FileIdentity, u64)> {
    use std::os::windows::ffi::OsStrExt as _;
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, CreateFileW, FILE_FLAG_BACKUP_SEMANTICS, FILE_SHARE_DELETE,
        FILE_SHARE_READ, FILE_SHARE_WRITE, GetFileInformationByHandle, OPEN_EXISTING,
    };
    let wide: Vec<u16> = path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    // Zero desired access asks for attributes and identity only: no data is read or written and
    // other handles keep their share access.
    // SAFETY: `wide` is a NUL-terminated path alive for the call and the handle is closed below.
    let handle = unsafe {
        CreateFileW(
            wide.as_ptr(),
            0,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            std::ptr::null(),
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS,
            std::ptr::null_mut(),
        )
    };
    if handle == INVALID_HANDLE_VALUE {
        return None;
    }
    let mut info = BY_HANDLE_FILE_INFORMATION::default();
    // SAFETY: `handle` is valid and `info` is a writable `BY_HANDLE_FILE_INFORMATION`.
    let ok = unsafe { GetFileInformationByHandle(handle, &mut info) };
    // SAFETY: `handle` is valid and not used again.
    unsafe { CloseHandle(handle) };
    (ok != 0).then(|| {
        (
            (
                info.dwVolumeSerialNumber,
                (u64::from(info.nFileIndexHigh) << 32) | u64::from(info.nFileIndexLow),
            ),
            u64::from(info.nNumberOfLinks),
        )
    })
}

#[cfg(not(any(unix, windows)))]
fn file_identity(_path: &Path) -> Option<(FileIdentity, u64)> {
    None
}

/// Whether `candidate` is the same underlying file as one of the two live stores or a journal tail
/// of one, reached by a hard link under another name. Symlinks are classified by canonical path.
fn is_live_store_identity(root: &Path, candidate: &Path) -> bool {
    let Some((identity, links)) = file_identity(candidate) else {
        return false;
    };
    links >= 2 && live_store_identity_matches(root, identity)
}

/// Whether `identity` names one of the two live stores or a journal tail of one.
fn live_store_identity_matches(root: &Path, candidate: FileIdentity) -> bool {
    for name in [crate::db::CONSOLIDATED_DB_NAME, crate::db::LOG_DB_NAME] {
        let db_path = crate::db::store_db_path(root, name);
        for suffix in std::iter::once("").chain(STORE_SIDECAR_SUFFIXES.iter().copied()) {
            let mut live = db_path.clone().into_os_string();
            live.push(suffix);
            if file_identity(Path::new(&live)).is_some_and(|(identity, _)| identity == candidate) {
                return true;
            }
        }
    }
    false
}

/// The identity of an existing file reachable by another name — a hard link — from `metadata` the
/// caller already read (a stat on Windows when the link count cannot be read from it), or `None`
/// when the file has a single link and no hard link can name it.
#[cfg(unix)]
fn hard_link_identity(_path: &Path, metadata: &std::fs::Metadata) -> Option<FileIdentity> {
    use std::os::unix::fs::MetadataExt as _;
    (metadata.nlink() >= 2).then(|| (metadata.dev(), metadata.ino()))
}

#[cfg(windows)]
fn hard_link_identity(path: &Path, _metadata: &std::fs::Metadata) -> Option<FileIdentity> {
    file_identity(path).and_then(|(identity, links)| (links >= 2).then_some(identity))
}

#[cfg(not(any(unix, windows)))]
fn hard_link_identity(_path: &Path, _metadata: &std::fs::Metadata) -> Option<FileIdentity> {
    None
}

/// Whether the existing canonical file at `path`, whose `metadata` the caller already read, is one
/// of the live stores or a sidecar of one: by location and name, or by identity for a hard link
/// under another name. Never opens the file.
pub(crate) fn is_live_store_at(path: &Path, metadata: &std::fs::Metadata) -> bool {
    let Some(root) = crate::config::storage_root() else {
        return false;
    };
    let canonical = crate::util::strip_verbatim_prefix(path);
    if store_file_by_location(&root, &canonical) == Some(StoreFile::Live) {
        return true;
    }
    hard_link_identity(&canonical, metadata)
        .is_some_and(|identity| live_store_identity_matches(&root, identity))
}

/// [`store_file_at`] against the running storage root; `None` when the root cannot be resolved.
fn product_store_file(path: &Path) -> Option<StoreFile> {
    store_file_at(&crate::config::storage_root()?, path)
}

/// The live-store refusal, worded once so the read and write sides cannot drift.
fn live_store_refusal(action: &str, path: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "forbidden: cannot {action} {path}: it is one of the product's own live databases, or a \
         journal tail of one — hint: the service holds locks on them, and opening one from inside \
         the running service silently releases those locks for the rest of the process; the \
         product's own data is read through its debug surface (`mahbot debug`, or the admin's \
         `debug` tool) instead"
    )
}

/// True when `path` names one of the two live stores or a sidecar of one, directly, through a
/// symlink, or through a hard link under another name — by location, name and file identity; it
/// never opens the file for reading or writing.
pub(crate) fn is_live_store_path(path: &Path) -> bool {
    matches!(product_store_file(path), Some(StoreFile::Live))
}

/// Whether `path`'s spelling alone places it at one of the live stores or a sidecar inside the
/// store directory — no access to the file itself; catches a store path before it exists.
pub(crate) fn is_live_store_spelling(path: &Path) -> bool {
    let Some(root) = crate::config::storage_root() else {
        return false;
    };
    store_file_by_location(&root, &store_candidate(path)) == Some(StoreFile::Live)
}

/// The same refusal for a caller that hands a local file to something else (the browser's attach).
pub(crate) fn live_store_denial(path: &Path, action: &str) -> Option<anyhow::Error> {
    is_live_store_path(path).then(|| live_store_refusal(action, &path.to_string_lossy()))
}

/// Whether `path` exists once resolved as a read resolves it.
pub(crate) async fn literal_path_exists(
    workspace_root: &Path,
    path: &str,
    access: PathAccess,
) -> bool {
    let Ok(full_path) = resolve_tool_path_with_base(path, workspace_root, access) else {
        return false;
    };
    tokio::fs::try_exists(full_path).await.unwrap_or(false)
}

/// Whether a read of `path` is a wildcard listing: it carries glob metacharacters (`* ? [ ]`) AND
/// names nothing. A file whose own name holds one (`report[1].txt`) is ordinary.
pub(crate) async fn is_wildcard_read(
    workspace_root: &Path,
    path: &str,
    access: PathAccess,
) -> bool {
    contains_glob(path, true) && !literal_path_exists(workspace_root, path, access).await
}

/// Check a path against the read policy of `access`: the live stores are refused, then
/// [`PathAccess::Workspace`] allows the workspace alone, [`PathAccess::Unrestricted`] anything, and
/// [`PathAccess::Allowlisted`] the workspace plus [`EXTRA_READ_ALLOWED`] and spills.
fn check_path_read_allowed(
    path: &str,
    workspace_root: &Path,
    access: PathAccess,
) -> anyhow::Result<()> {
    // The live stores are refused by location, before anything is opened; copies are ordinary
    // files.
    if let Some(StoreFile::Live) = product_store_file(Path::new(path)) {
        return Err(live_store_refusal("read", path));
    }

    if access == PathAccess::Unrestricted {
        return Ok(());
    }

    if access == PathAccess::Workspace || access == PathAccess::Plans {
        if is_path_safe_for_workspace(path, workspace_root) {
            return Ok(());
        }
        let frame = access_frame(access);
        anyhow::bail!(
            "forbidden: cannot read {path}: outside the {frame} — hint: in this mode only \
             paths inside the {frame} ({}) are readable",
            workspace_root.display()
        );
    }

    let path_buf = Path::new(path);

    // Spill files are readable on a temp root only; a spill-shaped path elsewhere is refused.
    if is_mahbot_spill_shaped(path_buf) {
        if !is_grandparent_temp_root(path_buf) {
            anyhow::bail!(
                "forbidden: cannot read {path}: spill-shaped paths are only readable from an OS \
                 temp root — hint: use the exact background-session output path the shell tool \
                 returned"
            );
        }
        return Ok(());
    }

    if !is_path_safe_for_workspace(path, workspace_root) && !is_path_in_extra_allowed(path_buf) {
        anyhow::bail!(
            "forbidden: cannot read {path}: outside the allowed read envelope — hint: reads are \
             allowed inside the workspace root ({}) and whitelisted system directories (OS temp \
             roots, dependency caches, toolchain/SDK sources); use a path under one of those",
            workspace_root.display()
        );
    }
    Ok(())
}

/// Push `raw` and its canonical spelling into `dirs`: on macOS the `/tmp` → `/private/tmp` link
/// means both must match in [`resolve_read_target`]'s checks.
fn add_path_with_canonical(dirs: &mut Vec<PathBuf>, raw: PathBuf) {
    if dirs.contains(&raw) {
        return;
    }
    match std::fs::canonicalize(&raw) {
        Ok(canonical) => {
            if !dirs.contains(&canonical) {
                dirs.push(canonical.clone());
            }
            if canonical != raw {
                dirs.push(raw);
            }
        }
        Err(_) => {
            dirs.push(raw);
        }
    }
}

const XDG_SUBDIR_TO_ENV: &[(&str, &str)] = &[
    (".cache/", "XDG_CACHE_HOME"),
    (".config/", "XDG_CONFIG_HOME"),
    (".local/share/", "XDG_DATA_HOME"),
    (".local/state/", "XDG_STATE_HOME"),
];

/// The `$XDG_*` spelling of a `~`-prefixed path under an XDG subdirectory, or `None` when there is
/// no known subdirectory or no variable.
fn xdg_variant_path(tilde_path: &str) -> Option<String> {
    xdg_variant_path_with(|var| std::env::var(var).ok(), tilde_path)
}

/// [`xdg_variant_path`] over `get`, so tests need not mutate the environment.
#[must_use]
fn xdg_variant_path_with(get: impl Fn(&str) -> Option<String>, tilde_path: &str) -> Option<String> {
    for (xdg_subdir, env_var) in XDG_SUBDIR_TO_ENV {
        if let Some(suffix) = tilde_path
            .strip_prefix("~/")
            .and_then(|p| p.strip_prefix(xdg_subdir))
            && let Some(xdg_dir) = get(env_var)
        {
            let xdg_dir = xdg_dir.trim_end_matches('/');
            return Some(format!("{xdg_dir}/{suffix}"));
        }
    }
    None
}

/// Roots spelled by an environment variable, mapped to the subpaths allowed beneath them; empty
/// means the whole prefix.
const ENV_DERIVED_ROOTS: &[(&str, &[&str])] = &[
    ("CARGO_HOME", &["registry/src/", "git/checkouts/"]),
    ("RUSTUP_HOME", &["toolchains/"]),
    ("GOMODCACHE", &[""]),
    ("GOPATH", &["pkg/mod/"]),
    ("GRADLE_USER_HOME", &["caches/"]),
    ("JAVA_HOME", &["include/"]),
    ("GOROOT", &["src/"]),
    ("ProgramData", &["chocolatey/lib"]),
    (
        "SystemDrive",
        &[
            "msys64/mingw64/include",
            "msys64/ucrt64/include",
            "msys64/clang64/include",
            "msys64/usr/include",
        ],
    ),
    ("ProgramFiles(x86)", &["Windows Kits"]),
    ("ProgramFiles", &["Microsoft Visual Studio"]),
];

/// I/O-free env-derived read-allowed paths, `<value><sep><subpath>` per subpath. The separator is
/// explicit because several values are a bare drive prefix (`C:`). An unset variable adds nothing.
#[must_use]
fn env_derived_allowed_paths(get: impl Fn(&str) -> Option<String>) -> Vec<String> {
    let sep = std::path::MAIN_SEPARATOR;
    let mut paths = Vec::new();
    for &(var, subpaths) in ENV_DERIVED_ROOTS {
        let Some(value) = get(var) else {
            continue;
        };
        let value = value.trim_end_matches(['\\', '/']);
        if value.is_empty() {
            continue;
        }
        for &subpath in subpaths {
            let relative = subpath.replace('/', std::path::MAIN_SEPARATOR_STR);
            if relative.is_empty() {
                paths.push(value.to_string());
            } else {
                paths.push(format!("{value}{sep}{relative}"));
            }
        }
    }
    paths
}

/// Enumerate `<root>/<child>/<suffix>` JVM header roots: system JVM trees are scoped to `include/`
/// headers. An absent root adds nothing.
fn jvm_include_roots(root: &str, suffix: &str) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    entries
        .filter_map(std::io::Result::ok)
        .map(|entry| entry.path().join(suffix))
        .collect()
}

/// Extra read-allowed roots: dependency caches, toolchain and SDK sources, package-manager stores.
/// `~` expands at init; a path missing here never matches a read.
const EXTRA_ALLOWED_RAW_PATHS: &[&str] = &[
    "~/.cargo/registry/src/",
    "~/.cargo/git/checkouts/",
    "~/.rustup/toolchains/",
    "~/.local/lib/",
    "~/Library/Python/",
    "~/AppData/Roaming/Python/",
    "~/AppData/Local/Programs/Python/",
    "/usr/local/lib/",
    "/usr/lib/",
    "/Library/Frameworks/Python.framework/Versions/",
    "/opt/homebrew/lib/",
    "~/anaconda3/",
    "~/miniconda3/",
    "/opt/anaconda3/",
    "/opt/miniconda3/",
    "~/AppData/Local/conda/",
    "~/.cache/pypoetry/",
    "~/Library/Caches/pypoetry/",
    "~/AppData/Local/pypoetry/",
    "~/.local/share/virtualenvs/",
    "~/.cache/pipenv/",
    "~/Library/Caches/pipenv/",
    "~/AppData/Local/pipenv/",
    "~/.cache/uv/",
    "~/.local/share/uv/",
    "~/AppData/Local/uv/",
    "~/.rye/",
    "~/.bun/install/cache/",
    "~/.local/share/pnpm/",
    "~/Library/pnpm/",
    "~/AppData/Local/pnpm/",
    "~/AppData/Roaming/npm/",
    "~/.npm/",
    "~/.nvm/",
    "~/.volta/",
    "~/.cache/yarn/",
    "~/Library/Caches/Yarn/",
    "~/AppData/Local/Yarn/",
    "~/.pnpm-store/",
    "~/go/pkg/mod/",
    "/usr/local/go/",
    "/opt/homebrew/opt/go/",
    "/usr/local/opt/go/",
    // JDK `src.zip` is intentionally NOT readable: archives are not extracted by the read tool.
    "~/.m2/repository/",
    "~/.gradle/caches/",
    // System JVM locations are scoped to `include/` via `jvm_include_roots`, not whole-tree.
    "~/.gem/",
    "~/.local/share/gem/",
    "~/.bundle/",
    "~/.composer/",
    "~/.cache/composer/",
    "~/Library/Caches/composer/",
    "~/AppData/Local/composer/",
    "~/.conan/",
    "~/.conan2/",
    "/usr/local/Cellar/",
    "/opt/homebrew/Cellar/",
    "/usr/local/Homebrew/Library/Taps/",
    "/usr/include/",
    "/usr/local/include/",
    "/opt/homebrew/include/",
    "/opt/homebrew/opt/",
    "/opt/homebrew/Frameworks/",
    "/usr/local/opt/",
    "/usr/local/Frameworks/",
    // The Windows installs live under the system drive, so they come from [`ENV_DERIVED_ROOTS`].
    "/Applications/Xcode.app/Contents/Developer/",
    "/Library/Developer/CommandLineTools/",
    "~/.swiftpm/",
    "~/Library/Developer/Xcode/DerivedData/",
    "~/.pub-cache/",
    "~/.hex/",
    "~/.mix/",
    "~/.cabal/",
    "~/.local/state/cabal/",
    "~/.stack/",
    "~/AppData/Local/stack/",
    "~/AppData/Roaming/stack/",
    "~/.luarocks/",
    "~/.cache/luarocks/",
    "~/Library/Caches/luarocks/",
    "~/AppData/Local/luarocks/",
    "~/Library/R/",
    "~/R/",
    "~/Documents/R/",
    "~/.opam/",
    "~/.julia/",
    "/nix/store/",
    "/opt/local/",
    "~/.local/pipx/",
];

/// Allowed roots for scratch/temp files, shared by the read allowlists and the read-only shell
/// policy.
static ALLOWED_TEMP_ROOTS: LazyLock<Vec<PathBuf>> = LazyLock::new(|| {
    let mut dirs = Vec::new();
    add_path_with_canonical(&mut dirs, std::env::temp_dir());
    // The unix shared temp directories; elsewhere they are not temp roots at all.
    #[cfg(unix)]
    {
        add_path_with_canonical(&mut dirs, PathBuf::from("/tmp"));
        add_path_with_canonical(&mut dirs, PathBuf::from("/private/tmp"));
        add_path_with_canonical(&mut dirs, PathBuf::from("/var/tmp"));
    }
    add_path_with_canonical(&mut dirs, std::env::temp_dir().join(".agent"));
    // The legacy (pre-pin) OS temp dir, captured before the daemon pinned the temp environment to
    // the private root. The read allowlist and the cleaner's scan roots (`crate::temp`) use the
    // same value, so the guard's coverage stays as broad as before the pin.
    if let Some(legacy) = crate::temp::legacy_temp_dir() {
        add_path_with_canonical(&mut dirs, legacy.to_path_buf());
        add_path_with_canonical(&mut dirs, legacy.join(".agent"));
    }
    dirs
});

/// Paths under any of these are readable: temp roots, dependency caches, SDK headers. Both
/// spellings are included, since [`resolve_read_target`] validates before and after
/// canonicalization. Entries are canonicalized at init (macOS `/tmp` → `/private/tmp`), `~` entries
/// are expanded and skipped when `$HOME` is unset, and an XDG-convention entry also yields its
/// `$XDG_*` variant ([`ENV_DERIVED_ROOTS`]).
static EXTRA_READ_ALLOWED: LazyLock<Vec<PathBuf>> = LazyLock::new(|| {
    let mut dirs = ALLOWED_TEMP_ROOTS.clone();

    for raw_path in EXTRA_ALLOWED_RAW_PATHS {
        if raw_path.starts_with('~') {
            let expanded = crate::util::expand_tilde(raw_path);
            if expanded.to_string_lossy().starts_with('~') {
                continue;
            }
            add_path_with_canonical(&mut dirs, expanded);

            if let Some(xdg_path) = xdg_variant_path(raw_path) {
                add_path_with_canonical(&mut dirs, PathBuf::from(xdg_path));
            }
        } else {
            add_path_with_canonical(&mut dirs, PathBuf::from(raw_path));
        }
    }

    for raw_path in env_derived_allowed_paths(|var| std::env::var(var).ok()) {
        add_path_with_canonical(&mut dirs, PathBuf::from(raw_path));
    }

    // System JVM `include/` header roots, enumerated one level so the JDK trees stay scoped.
    for header_root in
        jvm_include_roots("/Library/Java/JavaVirtualMachines", "Contents/Home/include")
            .into_iter()
            .chain(jvm_include_roots("/usr/lib/jvm", "include"))
    {
        add_path_with_canonical(&mut dirs, header_root);
    }

    dirs
});

/// Whether `path` is safe within `workspace_root`: purely lexical, no I/O, so it cannot see symlink
/// escapes — the caller owns the post-canonicalization check.
#[must_use]
fn is_path_safe_for_workspace(path: &str, workspace_root: &Path) -> bool {
    let path = path.trim();
    if path.is_empty() {
        return true; // empty after trim → relative, safe
    }
    if path == "~" {
        return true;
    }
    if path.contains('\0') {
        return false;
    }
    if Path::new(path)
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return false;
    }
    if path.starts_with('~') && !path.starts_with("~/") {
        return false;
    }
    let expanded_path = crate::util::expand_tilde(path);
    if expanded_path.is_absolute() {
        // Lexical prefix check, no I/O. A prefix that is a symlink into the workspace may be
        // rejected here; harmless, since the post-canonicalization checks catch escapes.
        crate::util::is_within(&expanded_path, workspace_root)
    } else {
        true
    }
}

/// Resolve a user path segment against `workspace_root`. A bare `~` is the workspace root, except
/// for [`PathAccess::Unrestricted`], whose `~` is the shell's home; `~user` is refused there.
pub(crate) fn resolve_tool_path_with_base(
    path: &str,
    workspace_root: &Path,
    access: PathAccess,
) -> anyhow::Result<PathBuf> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return Ok(workspace_root.to_path_buf());
    }

    if access == PathAccess::Unrestricted {
        if is_foreign_tilde(trimmed) {
            anyhow::bail!(
                "forbidden: cannot resolve {path}: `~user` is not expanded — hint: only `~` and \
                 `~/…` are, and they mean your own home directory; spell another user's path \
                 absolutely"
            );
        }
        if trimmed.starts_with('~') {
            let home = crate::util::expand_tilde(trimmed);
            if !home.is_absolute() {
                anyhow::bail!(
                    "forbidden: cannot resolve {path}: no home directory is set — hint: spell the \
                     path absolutely"
                );
            }
            return Ok(home);
        }
    } else if trimmed == "~" {
        return Ok(workspace_root.to_path_buf());
    }

    let expanded = crate::util::expand_tilde(trimmed);
    if expanded.is_absolute() {
        return Ok(expanded);
    }
    Ok(workspace_root.join(expanded))
}

/// A `~`-prefixed spelling that names another user (`~user…`) rather than the caller's own home.
/// Only `/` counts as the tilde separator, so `~\…` is foreign too.
fn is_foreign_tilde(path: &str) -> bool {
    path.starts_with('~') && path != "~" && !path.starts_with("~/")
}

/// Whether the workspace-relative path is the root memory file itself, in any spelling the volume
/// accepts.
#[must_use]
pub(crate) fn is_root_memory_file(relative: &Path) -> bool {
    let mut components = relative.components();
    let first = components.next().and_then(|c| c.as_os_str().to_str());
    first.is_some_and(|name| name.eq_ignore_ascii_case(crate::prompt::MEMORY_FILE))
        && components.next().is_none()
}

/// Whether the path runs through the root memory file's name, so a write would put a directory
/// where the memory lives. Only the top level is protected.
#[must_use]
pub(crate) fn under_root_memory(relative: &Path) -> bool {
    let mut components = relative.components();
    let first = components.next().and_then(|c| c.as_os_str().to_str());
    first.is_some_and(|name| name.eq_ignore_ascii_case(crate::prompt::MEMORY_FILE))
        && components.next().is_some()
}

/// Resolve a spelled path into the workspace frame for a workspace-only caller, returning its
/// relative spelling: `~` is the root, `~user` and `..` are refused.
pub(crate) fn resolve_workspace_relative(
    workspace_root: &Path,
    spelled: &str,
) -> anyhow::Result<PathBuf> {
    if !is_path_safe_for_workspace(spelled, workspace_root) {
        anyhow::bail!("{spelled} is outside the workspace");
    }
    let full = resolve_tool_path_with_base(spelled, workspace_root, PathAccess::Workspace)?;
    normalize_path(&full)
        .strip_prefix(normalize_path(workspace_root))
        .map(Path::to_path_buf)
        .map_err(|_| anyhow::anyhow!("{spelled} is outside the workspace"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn compaction_dumps_folder_is_not_a_closed_area() {
        assert_eq!(closed_area(Path::new("compactions/compaction-a.md")), None);
        assert_eq!(closed_area(Path::new(".compaction/compaction-a.md")), None);
        assert_eq!(closed_area(Path::new("nested/compactions/x.md")), None);
        assert_eq!(closed_area(Path::new(".git/config")), Some(".git"));
    }

    #[expect(clippy::too_many_lines)]
    #[test]
    fn is_path_safe_for_workspace_all_cases() {
        struct Case {
            name: &'static str,
            path: &'static str,
            safe: bool,
        }

        // Most security invariants are workspace-independent, so a minimal "." base suffices.
        let dot_cases = [
            Case {
                name: "traversal_etc_passwd",
                path: "../etc/passwd",
                safe: false,
            },
            Case {
                name: "traversal_via_foo",
                path: "foo/../etc/passwd",
                safe: false,
            },
            Case {
                name: "my_dot_dot_file",
                path: "my..file.txt",
                safe: true,
            },
            Case {
                name: "null_byte",
                path: "file\0.txt",
                safe: false,
            },
            Case {
                name: "proc_self_root",
                path: "/proc/self/root/etc/passwd",
                safe: false,
            },
            Case {
                name: "docker_socket",
                path: "/var/run/docker.sock",
                safe: false,
            },
            Case {
                name: "home_ssh_key_outside_workspace",
                path: "~/.ssh/id_rsa",
                safe: false,
            },
            Case {
                name: "home_gnupg_outside_workspace",
                path: "~/.gnupg/secring.gpg",
                safe: false,
            },
            Case {
                name: "tilde_user_ssh",
                path: "~root/.ssh/id_rsa",
                safe: false,
            },
            Case {
                name: "tilde_nobody",
                path: "~nobody",
                safe: false,
            },
            Case {
                name: "root_slash",
                path: "/",
                safe: false,
            },
            Case {
                name: "anything_absolute",
                path: "/anything",
                safe: false,
            },
            Case {
                name: "absolute_tmp",
                path: "/tmp",
                safe: false,
            },
            Case {
                name: "absolute_var_log",
                path: "/var/log",
                safe: false,
            },
            Case {
                name: "whitespace_absolute",
                path: "  /etc/passwd",
                safe: false,
            },
            Case {
                name: "tab_absolute",
                path: "\t/etc/passwd",
                safe: false,
            },
            Case {
                name: "whitespace_tilde_user",
                path: "  ~root/.ssh/id_rsa",
                safe: false,
            },
            Case {
                name: "whitespace_traversal",
                path: "  ../foo",
                safe: false,
            },
            Case {
                name: "whitespace_only_empty",
                path: "  ",
                safe: true,
            },
            Case {
                name: "bare_tilde",
                path: "~",
                safe: true,
            },
            Case {
                name: "leading_whitespace_tilde",
                path: "  ~",
                safe: true,
            },
            Case {
                name: "trailing_whitespace_tilde",
                path: "~  ",
                safe: true,
            },
            Case {
                name: "both_whitespace_tilde",
                path: "  ~  ",
                safe: true,
            },
        ];
        let base = Path::new(".");
        for case in &dot_cases {
            assert_eq!(
                is_path_safe_for_workspace(case.path, base),
                case.safe,
                "case: {}",
                case.name
            );
        }

        let tmp = TempDir::new().expect("tempdir");
        let ws = tmp.path().to_path_buf();

        // Absolute path inside the workspace (only expressible at runtime)
        assert!(
            is_path_safe_for_workspace(ws.join("test.txt").to_str().unwrap(), &ws),
            "absolute path inside workspace should be safe"
        );

        let ws_cases = [
            Case {
                name: "relative_in_workspace",
                path: "relative.txt",
                safe: true,
            },
            Case {
                name: "relative_src_main",
                path: "src/main.rs",
                safe: true,
            },
            Case {
                name: "relative_deep_nested",
                path: "deep/nested/dir/file.txt",
                safe: true,
            },
            Case {
                name: "dot_gitignore",
                path: ".gitignore",
                safe: true,
            },
            Case {
                name: "dot_env",
                path: ".env",
                safe: true,
            },
            Case {
                name: "empty_string",
                path: "",
                safe: true,
            },
            Case {
                name: "ws_traversal_etc_passwd",
                path: "../etc/passwd",
                safe: false,
            },
            Case {
                name: "double_traversal_ssh",
                path: "../../root/.ssh/id_rsa",
                safe: false,
            },
            Case {
                name: "triple_traversal_shadow",
                path: "foo/../../../etc/shadow",
                safe: false,
            },
            Case {
                name: "dot_dot_alone",
                path: "..",
                safe: false,
            },
            Case {
                name: "bare_tilde_in_workspace",
                path: "~",
                safe: true,
            },
        ];
        for case in &ws_cases {
            assert_eq!(
                is_path_safe_for_workspace(case.path, &ws),
                case.safe,
                "case: {}",
                case.name
            );
        }

        // Paths outside the workspace must be blocked — the extra-read bypass is read-only.
        {
            let temp_file = std::env::temp_dir().join("test-spill.txt");
            assert!(
                !is_path_safe_for_workspace(temp_file.to_str().unwrap(), &ws),
                "Temp file should be blocked by base check"
            );
        }
        if let Ok(home) = std::env::var("HOME") {
            let dep_path = format!("{home}/.cargo/registry/src/crate-0.1.0/src/lib.rs");
            assert!(
                !is_path_safe_for_workspace(&dep_path, &ws),
                "Dependency path should be blocked by base check"
            );
        }
    }

    /// Containment is judged in one spelling, so a candidate differing from the root only by the
    /// Windows verbatim prefix is accepted, while a path outside the root is refused.
    #[test]
    fn containment_accepts_either_spelling_but_is_case_sensitive() {
        assert!(crate::util::is_within(
            Path::new("C:/ws/a/b"),
            Path::new(r"\\?\C:/ws")
        ));
        assert!(crate::util::is_within(
            Path::new(r"\\?\C:/ws/a/b"),
            Path::new("C:/ws")
        ));
        assert!(!crate::util::is_within(
            Path::new(r"\\?\C:/other"),
            Path::new("C:/ws")
        ));
        // Name components compare exactly, so a differently-cased directory is a sibling. The drive
        // letter cannot witness this: Windows folds it, unix does not.
        assert!(!crate::util::is_within(
            Path::new("C:/ws/Docs/a"),
            Path::new("C:/ws/docs")
        ));
    }

    #[test]
    fn location_containment_is_case_blind() {
        assert!(is_within_ignoring_case(
            Path::new("/Storage/DB/Core.db"),
            Path::new("/storage/db")
        ));
        assert!(is_within_ignoring_case(
            Path::new(r"\\?\C:/ws/a/b"),
            Path::new("C:/WS")
        ));
        assert!(!is_within_ignoring_case(
            Path::new("/storage/db-other/core.db"),
            Path::new("/storage/db")
        ));
        assert!(!is_within_ignoring_case(
            Path::new("/other/core.db"),
            Path::new("/storage/db")
        ));
    }

    #[test]
    fn is_path_under_allowed_temp_covers_common_roots() {
        let roots = allowed_temp_roots();
        let temp = std::env::temp_dir();
        let spill = temp.join(".agent/spill_test.txt");
        assert!(is_path_under_roots(&temp.join("scratch.txt"), &roots));
        assert!(is_path_under_roots(&spill, &roots));
        assert!(is_path_under_roots(Path::new("/tmp/out.txt"), &roots));
        assert!(is_path_under_roots(Path::new("/var/tmp/out.txt"), &roots));
        assert!(!is_path_under_roots(Path::new("relative.txt"), &roots));
        assert!(!is_path_under_roots(Path::new("/etc/passwd"), &roots));
        assert!(
            !is_path_under_roots(Path::new("/tmp/../etc/passwd"), &roots),
            "Path traversal via /tmp/../etc/passwd must be blocked"
        );
        assert!(
            !is_path_under_roots(Path::new("/tmp/../../../etc/passwd"), &roots),
            "Deep path traversal must be blocked"
        );
        assert!(
            is_path_under_roots(Path::new("/tmp/../tmp/file.txt"), &roots),
            "Traversal back into temp should be allowed"
        );
    }

    /// The owner folder is resolved per call, not captured when the `LazyLock` first ran.
    #[test]
    fn allowed_temp_roots_resolves_the_owner_folder_at_each_call() {
        let first = TempDir::new().expect("tempdir");
        let second = TempDir::new().expect("tempdir");

        let held = crate::temp::hold_owner_temp_dir_for_test(first.path());
        assert!(allowed_temp_roots().contains(&first.path().to_path_buf()));
        drop(held);

        let _held = crate::temp::hold_owner_temp_dir_for_test(second.path());
        assert!(allowed_temp_roots().contains(&second.path().to_path_buf()));
        assert!(!allowed_temp_roots().contains(&first.path().to_path_buf()));
    }

    #[test]
    fn check_path_read_allowed_all_cases() {
        struct Case {
            name: &'static str,
            path: String,
            allowed: bool,
        }

        // A `TempDir` sits under the per-user temp folder, itself a temp root, so a spill there is
        // readable.
        let workspace = PathBuf::from("/mahbot-test-workspace");

        let mut cases: Vec<Case> = Vec::new();

        let spill = std::env::temp_dir().join(".agent/spill_ab12.txt");
        cases.push(Case {
            name: "temp_agent_spill",
            path: spill.to_string_lossy().to_string(),
            allowed: true,
        });
        let full_log = std::env::temp_dir().join(".agent/12345_cargo_check.full.log");
        cases.push(Case {
            name: "full_log_spill",
            path: full_log.to_string_lossy().to_string(),
            allowed: true,
        });

        let in_workspace = workspace.join(".agent/spill_ab12.txt");
        cases.push(Case {
            name: "workspace_spill_rejected",
            path: in_workspace.to_string_lossy().to_string(),
            allowed: false,
        });
        cases.push(Case {
            name: "etc_passwd_rejected",
            path: "/etc/passwd".to_string(),
            allowed: false,
        });
        cases.push(Case {
            name: "var_tmp_allowed",
            path: "/var/tmp/mahbot-test.txt".to_string(),
            allowed: true,
        });

        for case in &cases {
            let result = check_path_read_allowed(&case.path, &workspace, PathAccess::Allowlisted);
            assert_eq!(
                result.is_ok(),
                case.allowed,
                "case: {} — path: {}",
                case.name,
                case.path
            );
        }

        // Inline rather than table-driven: it relies on the Unix-only spelling.
        #[cfg(unix)]
        {
            let outside = PathBuf::from("/usr/local/.agent/spill_ab12.txt");
            assert!(
                check_path_read_allowed(
                    &outside.to_string_lossy(),
                    &workspace,
                    PathAccess::Allowlisted
                )
                .is_err(),
                "non-temp spill-shaped path should be rejected"
            );
        }
    }

    /// The per-user temp folder is the owner's own: the same spill shape is readable under the
    /// folder the seam reports and refused under any other.
    #[test]
    fn only_the_owners_per_user_temp_folder_is_readable() {
        let dir = TempDir::new().expect("tempdir");
        let workspace = dir.path().join("workspace");
        let owner = PathBuf::from("/var/folders/aa/bb/T");
        let _held = crate::temp::hold_owner_temp_dir_for_test(&owner);

        assert!(is_os_temp_root(&owner), "the owner's folder is a temp root");
        let own_spill = owner.join(".agent/spill_cd34.txt");
        assert!(
            check_path_read_allowed(
                &own_spill.to_string_lossy(),
                &workspace,
                PathAccess::Allowlisted
            )
            .is_ok(),
            "a spill under the owner's own per-user temp folder is readable"
        );
        let own_file = owner.join("scratch.txt");
        assert!(
            check_path_read_allowed(
                &own_file.to_string_lossy(),
                &workspace,
                PathAccess::Allowlisted
            )
            .is_ok(),
            "an ordinary file under the owner's own per-user temp folder is readable"
        );

        let other_user = PathBuf::from("/var/folders/xx/yy/T");
        assert!(
            !is_os_temp_root(&other_user),
            "another user's per-user folder is not a temp root of ours"
        );
        let other_spill = other_user.join(".agent/spill_cd34.txt");
        assert!(
            check_path_read_allowed(
                &other_spill.to_string_lossy(),
                &workspace,
                PathAccess::Allowlisted
            )
            .is_err(),
            "the same shape under another user's folder is refused"
        );
    }

    /// The owner folder must match in both spellings — on macOS `/var/folders/…` is
    /// `/private/var/folders/…` once resolved.
    #[cfg(unix)]
    #[test]
    fn the_owner_temp_folder_matches_in_both_spellings() {
        let dir = TempDir::new().expect("tempdir");
        let real = dir.path().join("T");
        std::fs::create_dir(&real).expect("owner temp dir");
        let spelled = dir.path().join("T-link");
        std::os::unix::fs::symlink(&real, &spelled).expect("symlink");
        let _held = crate::temp::hold_owner_temp_dir_for_test(&spelled);

        let canonical = std::fs::canonicalize(&real).expect("canonical");
        assert_ne!(canonical, spelled, "the two spellings must differ here");
        assert!(is_path_in_extra_allowed(&spelled.join("f")));
        assert!(is_path_in_extra_allowed(&canonical.join("f")));
    }

    #[test]
    fn access_levels_each_reach_what_they_should() {
        let tmp = TempDir::new().expect("tempdir");
        let workspace = tmp.path().to_path_buf();
        let outside = "/etc/passwd";
        let dependency = "~/.cargo/registry/src/crate-0.1.0/src/lib.rs";
        let credential = "~/.ssh/id_rsa";

        // The guest Assistant reaches the workspace and nothing else.
        assert!(check_path_read_allowed("src/main.rs", &workspace, PathAccess::Workspace).is_ok());
        for path in [outside, dependency, credential, "/tmp/note.txt"] {
            assert!(
                check_path_read_allowed(path, &workspace, PathAccess::Workspace).is_err(),
                "the workspace-only read must refuse {path}"
            );
        }

        // A pipeline role reaches the workspace and its dependency caches, even a credential-shaped
        // name.
        for path in ["src/main.rs", dependency, "src/id_rsa"] {
            assert!(
                check_path_read_allowed(path, &workspace, PathAccess::Allowlisted).is_ok(),
                "the general read must allow {path}"
            );
        }
        assert!(
            check_path_read_allowed(outside, &workspace, PathAccess::Allowlisted).is_err(),
            "the general read stays inside its envelope"
        );
        assert!(
            check_path_read_allowed(credential, &workspace, PathAccess::Allowlisted).is_err(),
            "a credential place outside the envelope stays out of a pipeline role's reach"
        );

        for path in [
            outside,
            dependency,
            credential,
            "/tmp/note.txt",
            "../sibling/file.txt",
            "~/.aws/credentials",
        ] {
            assert!(
                check_path_read_allowed(path, &workspace, PathAccess::Unrestricted).is_ok(),
                "the unrestricted read must allow {path}"
            );
        }
    }

    /// A store file is recognised from its name and place, never its contents: the live stores and
    /// their tails are refused, the recovery copies recognised as copies, everything else is
    /// ordinary.
    #[test]
    fn store_files_are_classified_by_name_and_place() {
        let root = Path::new("/storage");
        let db = root.join("db");

        for name in [
            "core.db",
            "logs.db",
            "core.db-wal",
            "logs.db-wal",
            "core.db-shm",
            "logs.db-journal",
            "Core.db",
            "CORE.DB",
            "core.DB-wal",
            "Logs.Db-SHM",
        ] {
            assert_eq!(
                store_file_at(root, &db.join(name)),
                Some(StoreFile::Live),
                "{name} is a live store's own file"
            );
        }

        for name in [
            "core.db.quarantine-20260101T101010Z-42",
            "core.db.quarantine-20260101T101010Z-42-1",
            "logs.db.quarantine-20260101T101010Z-42-wal",
            "core.db.pre-reindex-20260101T101010Z-42",
            "core.db.pre-reindex-20260101T101010Z-42-wal",
            "core.db.rebuild-20260101T101010Z",
            "Core.db.Quarantine-20260101t101010z-42",
            "LOGS.DB.Pre-Reindex-20260101T101010z-42",
            "board.db.quarantine-20260101T101010Z-42",
            "sessions.db.pre-reindex-20260101T101010Z-42",
            "stats.db.rebuild-20260101T101010Z",
        ] {
            assert_eq!(
                store_file_at(root, &db.join(name)),
                Some(StoreFile::Copy),
                "{name} is a copy the service keeps of its own store"
            );
        }

        for name in [
            "config.db",
            ".DS_Store",
            "core.db.quarantine-nonsense",
            "some_other.db",
            "core.txt",
            // A retired store name is not a live store: it is an ordinary file.
            "board.db",
            "board.db-wal",
            "sessions.db",
        ] {
            assert_eq!(
                store_file_at(root, &db.join(name)),
                None,
                "{name} is an ordinary file"
            );
        }

        // The directory's own spelling does not decide either.
        assert_eq!(
            store_file_at(root, &root.join("DB/core.db")),
            Some(StoreFile::Live),
            "a store file under a differently-cased store directory is the same file"
        );

        // Outside `db/`, the same names mean nothing.
        assert_eq!(store_file_at(root, &root.join("core.db")), None);
        assert_eq!(
            store_file_at(root, &root.join("models/core.db")),
            None,
            "a store name outside the store directory is an ordinary file"
        );
    }

    /// A hard link or symlink to a live store is the same file, whatever it is called.
    #[cfg(unix)]
    #[test]
    fn a_live_store_is_refused_by_file_identity_under_another_name() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        std::fs::create_dir_all(root.join("db")).unwrap();
        let db = root.join("db").join("core.db");
        std::fs::write(&db, b"live").unwrap();
        let hard_link = root.join("harmless.txt");
        std::fs::hard_link(&db, &hard_link).unwrap();
        assert_eq!(store_file_at(root, &hard_link), Some(StoreFile::Live));
        let symlink = root.join("alias.txt");
        std::os::unix::fs::symlink(&db, &symlink).unwrap();
        assert_eq!(store_file_at(root, &symlink), Some(StoreFile::Live));
        // A symlink inside the store directory under a non-store name and a copy-shaped name that
        // aliases the live store are the same file.
        let inner_link = root.join("db").join("inner-alias.txt");
        std::os::unix::fs::symlink(&db, &inner_link).unwrap();
        assert_eq!(store_file_at(root, &inner_link), Some(StoreFile::Live));
        let copy_alias = root.join("db").join("core.db.rebuild-20260101T101010Z");
        std::fs::hard_link(&db, &copy_alias).unwrap();
        assert_eq!(store_file_at(root, &copy_alias), Some(StoreFile::Live));
        let wal = root.join("db").join("logs.db-wal");
        std::fs::write(&wal, b"wal").unwrap();
        let wal_link = root.join("tail.txt");
        std::fs::hard_link(&wal, &wal_link).unwrap();
        assert_eq!(store_file_at(root, &wal_link), Some(StoreFile::Live));
        let copy = root.join("copy.txt");
        std::fs::write(&copy, b"live").unwrap();
        assert_eq!(
            store_file_at(root, &copy),
            None,
            "equal bytes are not the same file"
        );
    }

    /// The read refusal is wired to the running storage root for every level — a product invariant.
    #[test]
    fn live_stores_are_refused_at_every_access_level() {
        let root = crate::config::storage_root().expect("the test root always resolves");
        let tmp = TempDir::new().expect("tempdir");
        let workspace = tmp.path().to_path_buf();

        for name in [
            "core.db",
            "logs.db",
            "core.db-wal",
            "Core.db",
            "core.DB-WAL",
        ] {
            let path = root.join("db").join(name);
            let path = path.to_string_lossy().to_string();
            for access in [
                PathAccess::Workspace,
                PathAccess::Allowlisted,
                PathAccess::Unrestricted,
            ] {
                let err = check_path_read_allowed(&path, &workspace, access)
                    .expect_err("a live store must be refused");
                assert!(
                    err.to_string().contains("live databases"),
                    "{name} at {access:?}: {err}"
                );
            }
        }

        // A copy is readable — only writing to it is refused.
        let copy = root.join("db/core.db.quarantine-20260101T101010Z-42");
        assert!(
            check_path_read_allowed(
                &copy.to_string_lossy(),
                &workspace,
                PathAccess::Unrestricted
            )
            .is_ok(),
            "a snapshot is an ordinary read"
        );
    }

    /// The admin's write refusals, the only two: the store files and the managed workspaces, with
    /// the own folder outranking the second.
    #[test]
    fn unrestricted_write_refusals() {
        let own = Path::new("/storage/userspaces/admin");
        let project = PathBuf::from("/work/proj");
        let managed = vec![("proj".to_string(), project.clone())];

        let err =
            unrestricted_write_refusal(own, &project.join("src/main.rs"), "src/main.rs", &managed)
                .expect("a write inside a project must be refused");
        assert!(err.to_string().contains("'proj'"), "{err}");
        assert!(
            err.to_string().contains("manager"),
            "the refusal must name the route: {err}"
        );

        // The volume compares names without case, so a differently-cased project spelling is
        // refused too.
        let err = unrestricted_write_refusal(
            own,
            &PathBuf::from("/WORK/Proj/src/main.rs"),
            "src/main.rs",
            &managed,
        )
        .expect("a differently-cased project spelling must be refused");
        assert!(err.to_string().contains("'proj'"), "{err}");

        // Everything else is an ordinary file: another tree, another user's folder, a database of
        // any kind.
        for allowed in [
            "/work/other/src/main.rs",
            "/storage/userspaces/bob/notes.md",
            "/home/bob/user.db",
            "/var/lib/postgresql/data/base.db",
        ] {
            assert!(
                unrestricted_write_refusal(own, Path::new(allowed), "x", &managed).is_none(),
                "{allowed} must be writable"
            );
        }

        let nested = project.join("personal");
        assert!(
            unrestricted_write_refusal(&nested, &nested.join("MEMORY.md"), "MEMORY.md", &managed)
                .is_none(),
            "the admin's own workspace stays writable inside a managed workspace"
        );
        assert!(
            unrestricted_write_refusal(
                &nested,
                &project.join("shared.txt"),
                "shared.txt",
                &managed
            )
            .is_some(),
            "a sibling of the admin's own folder is still the project's"
        );

        // The plans root stays writable even when a managed workspace encloses the storage root.
        let plans_root = crate::plans::canonical_root();
        let enclosing = plans_root.parent().expect("plans root has a parent");
        let enclosing_managed = vec![("home".to_string(), enclosing.to_path_buf())];
        assert!(
            unrestricted_write_refusal(
                own,
                &plans_root.join("ws/plan.md"),
                "plan.md",
                &enclosing_managed
            )
            .is_none(),
            "the plans folder is writable under an enclosing managed workspace"
        );
    }

    #[tokio::test]
    async fn unrestricted_write_consults_the_managed_workspaces() {
        crate::util::test::init_test_stores().await;
        let (dir, own) = test_workspace().await;
        let project_dir = TempDir::new().expect("tempdir");
        let project = tokio::fs::canonicalize(project_dir.path())
            .await
            .expect("the project directory resolves");
        crate::util::test::create_test_workspace(&project.to_string_lossy(), "path-policy-project")
            .await;

        // Refused, naming the project and the route, and creating nothing on the way.
        let inside = project.join("src/main.rs");
        let err = resolve_write_target(
            &own,
            &inside.to_string_lossy(),
            true,
            PathAccess::Unrestricted,
        )
        .await
        .expect_err("a write inside a managed workspace must be refused");
        assert!(err.to_string().contains("path-policy-project"), "{err}");
        assert!(err.to_string().contains("manager"), "{err}");
        assert!(
            !project.join("src").exists(),
            "a refused write creates nothing"
        );

        let through = project.join("../elsewhere/new.txt");
        let resolved = resolve_write_target(
            &own,
            &through.to_string_lossy(),
            false,
            PathAccess::Unrestricted,
        )
        .await
        .expect("a write that only passes through the project lands outside it");
        assert!(!resolved.starts_with(&project), "{resolved:?}");

        drop((dir, project_dir));
    }

    /// An unreadable managed workspace list refuses the write; the admin's own memory is closed
    /// with it.
    #[test]
    fn an_unreadable_managed_workspace_list_refuses_the_write() {
        let read = Err(anyhow::anyhow!("the workspace store is not open"));
        let err = managed_workspace_paths_from(read, "notes/todo.md")
            .expect_err("an unreadable list must refuse the write");
        let message = err.to_string();
        assert!(
            message.starts_with("forbidden: cannot write to notes/todo.md"),
            "{message}"
        );
        assert!(message.contains("cannot be read"), "{message}");
        assert!(message.contains("retry once"), "{message}");
    }

    /// The live stores and their tails are refused, the copies too, and nothing is opened to decide
    /// it.
    #[test]
    fn unrestricted_write_refuses_store_files() {
        let root = crate::config::storage_root().expect("the test root always resolves");
        let own = TempDir::new().expect("tempdir");
        let own = own.path();
        let managed: Vec<(String, PathBuf)> = Vec::new();

        for name in [
            "core.db",
            "logs.db",
            "core.db-wal",
            "logs.db-shm",
            "Core.db",
            "LOGS.DB",
        ] {
            let candidate = root.join("db").join(name);
            let err = unrestricted_write_refusal(own, &candidate, name, &managed)
                .expect("a live store must be refused");
            assert!(err.to_string().contains("live databases"), "{name}: {err}");
        }

        for name in [
            "core.db.quarantine-20260101T101010Z-42",
            "logs.db.pre-reindex-20260101T101010Z-42",
            "core.db.rebuild-20260101T101010Z",
            "Core.db.Quarantine-20260101t101010z-42",
            "board.db.quarantine-20260101T101010Z-42",
        ] {
            let candidate = root.join("db").join(name);
            let err = unrestricted_write_refusal(own, &candidate, name, &managed)
                .expect("a copy the service keeps must be refused");
            assert!(
                err.to_string().contains("a copy the service keeps"),
                "{name}: {err}"
            );
        }
    }

    /// A `~` reading for the admin alone: the home directory. Other accesses keep the workspace
    /// root, and `~user` is refused.
    #[tokio::test]
    async fn tilde_is_the_home_directory_for_the_admin_only() {
        let Some(home) = std::env::var_os("HOME").map(PathBuf::from) else {
            return;
        };
        let home = tokio::fs::canonicalize(&home)
            .await
            .expect("the home directory resolves");
        let (dir, ws) = test_workspace().await;

        assert_eq!(
            resolve_read_target(&ws, "~", PathAccess::Unrestricted)
                .await
                .expect("the admin's `~` is readable"),
            home,
            "the admin's bare `~` is the home directory"
        );
        assert_eq!(
            resolve_read_target(&ws, "~", PathAccess::Allowlisted)
                .await
                .expect("`~` is the workspace root for every other access"),
            ws,
        );
        assert_eq!(
            resolve_read_target(&ws, "~/..", PathAccess::Unrestricted)
                .await
                .expect("`~/…` reads from the home directory"),
            home.parent().expect("the home directory has a parent"),
        );

        // Another user's `~` never becomes `$HOME/user`: it is refused, with the way out.
        for access in [PathAccess::Unrestricted, PathAccess::Allowlisted] {
            let read = resolve_read_target(&ws, "~other/notes.md", access).await;
            let err = read.expect_err("`~user` must be refused");
            if access == PathAccess::Unrestricted {
                assert!(err.to_string().contains("absolutely"), "{err}");
            }
            let err = resolve_write_target(&ws, "~other/notes.md", false, access)
                .await
                .expect_err("`~user` must be refused for writes too");
            if access == PathAccess::Unrestricted {
                assert!(err.to_string().contains("absolutely"), "{err}");
            }
        }

        drop(dir);
    }

    /// The admin's write reaches what the frame refuses everyone else and creates parents on the
    /// way.
    #[tokio::test]
    async fn unrestricted_write_reaches_outside_without_leaving_traces() {
        crate::util::test::init_test_stores().await;
        let (dir, own) = test_workspace().await;
        let outside = TempDir::new().expect("tempdir");
        let outside = tokio::fs::canonicalize(outside.path())
            .await
            .expect("the temp dir resolves");

        let target = own.join("..").join("elsewhere/deep/new.txt");
        let resolved = resolve_write_target(
            &own,
            &target.to_string_lossy(),
            true,
            PathAccess::Unrestricted,
        )
        .await
        .expect("an unrestricted write reaches outside the workspace");
        assert!(resolved.ends_with("elsewhere/deep/new.txt"), "{resolved:?}");
        assert!(resolved.is_absolute(), "the `..` was settled: {resolved:?}");
        tokio::fs::write(&resolved, "hello").await.unwrap();

        // The admin's own workspace and another owner's database — an ordinary file for all that.
        for path in [own.join("MEMORY.md"), outside.join("user.db")] {
            let resolved = resolve_write_target(
                &own,
                &path.to_string_lossy(),
                true,
                PathAccess::Unrestricted,
            )
            .await
            .unwrap_or_else(|e| panic!("{} must be writable: {e}", path.display()));
            tokio::fs::write(&resolved, "written").await.unwrap();
            assert!(resolved.exists(), "{resolved:?}");
        }

        drop((dir, outside));
    }

    /// Every symlink the admin's write meets is settled by the file the write would land in: a
    /// dangling link is followed, and a link to a live store is refused.
    #[cfg(unix)]
    #[tokio::test]
    async fn unrestricted_write_settles_every_symlink_by_its_target() {
        use std::os::unix::fs::symlink;
        crate::util::test::init_test_stores().await;
        let (dir, own) = test_workspace().await;
        let outside = TempDir::new().expect("tempdir");
        let outside = tokio::fs::canonicalize(outside.path())
            .await
            .expect("the temp dir resolves");

        let keys = outside.join("keys");
        tokio::fs::create_dir_all(&keys).await.unwrap();
        symlink(&keys, own.join("link-to-keys")).unwrap();
        let via_link = own.join("link-to-keys/id_rsa");
        let resolved = resolve_write_target(
            &own,
            &via_link.to_string_lossy(),
            true,
            PathAccess::Unrestricted,
        )
        .await
        .expect("a symlink into a private-key folder is writable");
        assert_eq!(resolved, keys.join("id_rsa"));
        tokio::fs::write(&resolved, "PRIVATE KEY BODY")
            .await
            .unwrap();

        let through_link = own.join("link-to-keys/../through-link.txt");
        let resolved = resolve_write_target(
            &own,
            &through_link.to_string_lossy(),
            false,
            PathAccess::Unrestricted,
        )
        .await
        .expect("a `..` behind a symlinked component is settled by the filesystem");
        assert_eq!(
            resolved,
            outside.join("through-link.txt"),
            "the `..` is the link target's parent, not the link's"
        );

        // A link whose target does not exist yet is followed to that target; the link is left
        // alone.
        let dangling = own.join("not-yet.txt");
        symlink(outside.join("made-by-link.txt"), &dangling).unwrap();
        let resolved = resolve_write_target(
            &own,
            &dangling.to_string_lossy(),
            true,
            PathAccess::Unrestricted,
        )
        .await
        .expect("a dangling link is followed to the file it names");
        assert_eq!(resolved, outside.join("made-by-link.txt"));
        // The link is not what gets written: the file the link names is.
        tokio::fs::write(&resolved, "through the link")
            .await
            .unwrap();
        assert_eq!(
            tokio::fs::read_link(&dangling)
                .await
                .expect("the link is still there"),
            outside.join("made-by-link.txt")
        );
        assert_eq!(
            tokio::fs::read_to_string(&dangling).await.unwrap(),
            "through the link",
            "reading the link reaches the file the write landed in"
        );

        // The same link aimed at a live store is refused, and nothing is created on the way.
        let root = crate::config::storage_root().expect("the test root always resolves");
        let store_dir = root.join("db");
        let linked_dir = own.join("link-to-store");
        symlink(&store_dir, &linked_dir).unwrap();
        let err = resolve_write_target(
            &own,
            &linked_dir.join("sub/core.db").to_string_lossy(),
            true,
            PathAccess::Unrestricted,
        )
        .await
        .expect_err("a live store is refused through a link too");
        assert!(err.to_string().contains("live databases"), "{err}");
        assert!(
            !store_dir.join("sub").exists(),
            "a refused write must not create directories"
        );

        let file_link = own.join("store-link.db");
        symlink(store_dir.join("core.db"), &file_link).unwrap();
        let err = resolve_write_target(
            &own,
            &file_link.to_string_lossy(),
            false,
            PathAccess::Unrestricted,
        )
        .await
        .expect_err("a link to a live store is refused too");
        assert!(err.to_string().contains("live databases"), "{err}");

        drop((dir, outside));
    }

    /// Create a temporary workspace and its canonical path; the `TempDir` guard must stay alive.
    async fn test_workspace() -> (TempDir, PathBuf) {
        let tmp = TempDir::new().expect("tempdir");
        let ws_raw = tmp.path().join("ws");
        tokio::fs::create_dir(&ws_raw).await.unwrap();
        let ws = tokio::fs::canonicalize(&ws_raw).await.unwrap();
        (tmp, ws)
    }

    /// The root memory file is never a folder; a deeper `MEMORY.md` stays an ordinary name.
    #[tokio::test]
    async fn the_memory_file_never_becomes_a_directory() {
        let (_tmp, ws) = test_workspace().await;
        for spelled in [
            "MEMORY.md/notes.md",
            "memory.md/notes.md",
            "./MEMORY.md/notes.md",
            "notes/../MEMORY.md/notes.md",
        ] {
            let err = resolve_write_target(&ws, spelled, true, PathAccess::Workspace)
                .await
                .unwrap_err();
            assert!(err.to_string().contains("memory file"), "{err}");
            assert!(
                !ws.join("MEMORY.md").exists(),
                "nothing may be created at the memory file's place"
            );
        }

        let deeper = resolve_write_target(&ws, "notes/MEMORY.md", true, PathAccess::Workspace)
            .await
            .expect("a deeper MEMORY.md is an ordinary file name");
        assert!(deeper.ends_with("notes/MEMORY.md"), "{deeper:?}");
        let memory = resolve_write_target(&ws, "MEMORY.md", false, PathAccess::Workspace)
            .await
            .expect("the memory file itself stays writable");
        assert_eq!(memory, ws.join("MEMORY.md"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn resolve_write_target_symlink_refusal() {
        let (_tmp, ws) = test_workspace().await;
        let link = ws.join("malicious_link.txt");
        std::os::unix::fs::symlink("/etc/passwd", &link).unwrap();

        let result =
            resolve_write_target(&ws, "malicious_link.txt", false, PathAccess::Workspace).await;
        assert!(result.is_err(), "Should refuse to write through symlink");
        let err = result.unwrap_err();
        assert!(
            err.to_string().contains("it is a symlink"),
            "Error should mention the symlink refusal: {err}"
        );
    }
}
