//! Path validation and resolution for tool file operations.
//!
//! The boundary itself is the tool's [`PathAccess`], fixed when a role's toolset is
//! built: the guest Assistant's workspace-only frame, the pipeline roles' read
//! allowlist (temp files, dependency caches) and the admin Assistant's unrestricted access.
//!
//! Two product rules hold for every tool that resolves or writes a path here: the service's own live
//! stores are refused by location ([`StoreFile`]) for every read and every write, and a write never
//! puts a directory where the workspace keeps its memory ([`refuse_memory_directory`]). A write is
//! also refused inside a managed workspace, but that rule binds only the unrestricted writer
//! ([`unrestricted_write_refusal`]). The photo tool resolves through
//! [`resolve_tool_path_with_base`] alone, so none of the three applies to it: its paths are
//! unrestricted for every caller, by an owner-approved decision.

use anyhow::Context;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

/// What a file tool may reach. The level is fixed when a role's toolset is built
/// ([`crate::Role::tools`]), never per call.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PathAccess {
    Workspace,
    /// The pipeline roles, and every general read: the workspace plus the read allowlist
    /// (dependency caches, SDK headers, temp roots, spill files). Writes have no extra
    /// allowed paths, so this reads as [`Self::Workspace`] for them.
    Allowlisted,
    /// The admin Assistant: any path the shell could name, minus the two places the product keeps to
    /// itself (see [`StoreFile`] and [`unrestricted_write_refusal`]). The photo tool names this level
    /// for every caller but resolves through [`resolve_tool_path_with_base`] alone, so neither
    /// refusal is applied to it.
    Unrestricted,
}

/// True when `s` contains glob metacharacters (`*`, `?`, `[`, and optionally `]`).
/// `include_close_bracket` preserves per-site semantics: the read tool treats a lone
/// `]` as a glob signal, the shell readonly sandbox does not.
#[must_use]
pub(crate) fn contains_glob(s: &str, include_close_bracket: bool) -> bool {
    s.contains(['*', '?', '[']) || (include_close_bracket && s.contains(']'))
}

/// Shell-quote a string for safe interpolation into a POSIX shell command: single quotes,
/// with an embedded `'` escaped as `'\''`. Single quotes suppress all expansion, so spaces,
/// `$`, backticks, backslashes and glob characters pass through literally.
pub(crate) fn shell_quote(s: &str) -> String {
    let escaped = s.replace('\'', "'\\''");
    format!("'{escaped}'")
}

/// Canonicalize the parent directory of `path` and join the original file name — the
/// strategy shared by [`resolve_directory_read_fallback`] and [`resolve_write_target`]: the
/// parent is canonicalized (settling symlinks in the directory chain) while the final
/// component is preserved, since the file may not exist yet.
///
/// Errors when `path` has no parent or file name component, or canonicalization fails. The
/// verbatim prefix is dropped ([`crate::util::strip_verbatim_prefix`]).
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

/// Fallback directory resolution when full-path [`canonicalize`] fails with `NotFound` but
/// the lexical path still exists as a directory: parent canonicalization plus the final
/// component, so existing directories are listable even without a trailing `/`.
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
/// For every access but [`PathAccess::Unrestricted`], validation is
/// [`is_path_safe_for_workspace`] (pre- and post-canonicalization): the write stays inside
/// the workspace, where the extra *read* paths are not writable either. Whatever the access, a
/// path that would put a directory at the root memory file's name is refused first
/// ([`refuse_memory_directory`]).
///
/// 1. Canonicalize the **parent** directory only — the file itself may not exist yet.
/// 2. Symlink check: if the target exists and is a symlink, refuse (reading resolves
///    through symlinks safely).
/// 3. If `ensure_parent` is `true`, creates parent directories before canonicalizing.
///
/// [`PathAccess::Unrestricted`] instead reaches anything the shell could, minus two places,
/// and resolves the file the write would really land in ([`resolve_unrestricted_write`]).
pub(crate) async fn resolve_write_target(
    workspace_root: &Path,
    path: &str,
    ensure_parent: bool,
    access: PathAccess,
) -> anyhow::Result<PathBuf> {
    let full_path = resolve_tool_path_with_base(path, workspace_root, access)?;

    refuse_memory_directory(workspace_root, &full_path, path)?;

    if access == PathAccess::Unrestricted {
        return resolve_unrestricted_write(workspace_root, &full_path, path, ensure_parent).await;
    }

    // The live stores are an invariant of the product, not a rule of a role: refused by
    // location for every holder, before anything is created.
    if let Some(StoreFile::Live) = product_store_file(&full_path) {
        return Err(live_store_refusal("write to", path));
    }

    // Pre-canonicalization check — the workspace frame, no extra allowed paths
    if !is_path_safe_for_workspace(path, workspace_root) {
        anyhow::bail!(
            "forbidden: cannot write to {path}: outside the workspace — hint: writes are only \
             allowed inside the workspace root ({}); use a path under it",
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

    // The post-canonicalization half of the store rule: a parent that is a symlink into the
    // store directory is not visible in the spelling, and the resolved file is what is opened.
    if let Some(StoreFile::Live) = product_store_file(&resolved_target) {
        return Err(live_store_refusal("write to", path));
    }

    // Re-extract canonicalized parent for the post-canonicalization security check.
    let Some(resolved_parent) = resolved_target.parent() else {
        anyhow::bail!("Invalid canonicalized path: missing parent directory");
    };

    if !is_path_safe_for_workspace(&resolved_parent.to_string_lossy(), workspace_root) {
        anyhow::bail!(
            "forbidden: cannot write to {}: resolves outside the workspace — hint: writes are \
             only allowed inside the workspace root ({}); check for symlinks pointing outside it",
            resolved_parent.display(),
            workspace_root.display()
        );
    }

    // Explicit symlink refusal (read resolves symlinks via canonicalize instead)
    if let Ok(meta) = tokio::fs::symlink_metadata(&resolved_target).await
        && meta.file_type().is_symlink()
    {
        anyhow::bail!(
            "forbidden: cannot write to {}: it is a symlink — hint: write to the symlink's \
             resolved target directly, provided it stays inside the workspace",
            resolved_target.display()
        );
    }

    refuse_non_regular_target(&resolved_target, path).await?;

    Ok(resolved_target)
}

/// The workspace's memory is a file, never a folder: a write under its name would create a
/// directory where the memory must live, after which the memory can never be written again and
/// the workspace context silently skips it. Refused for every caller, before anything is created.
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

/// Refuse a write whose target already exists as anything but a regular file: a device, a
/// socket or a FIFO has no bounded read, and a directory is not what any caller writes over.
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

/// Resolve a write for the admin's Assistant: any path the shell could name, minus two
/// places — the product's own store files, and the managed workspaces, whose work belongs to
/// their own Manager.
///
/// The decision is made on the file the write would really land in: the deepest existing
/// ancestor is canonicalized, so every symlink and `..` on the way is settled before the
/// checks read the path. Nothing is created until every check has passed.
async fn resolve_unrestricted_write(
    own_workspace: &Path,
    full_path: &Path,
    requested: &str,
    ensure_parent: bool,
) -> anyhow::Result<PathBuf> {
    let resolved = resolve_through_existing_ancestor(full_path)
        .await
        .with_context(|| format!("Failed to resolve file path: {}", full_path.display()))?;
    // A dangling final component is a link the walk above cannot settle: it is followed to
    // the file it names, which is the file the write really lands in.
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

/// The refusal a write of the admin's Assistant meets, or `None` when it is allowed. Both
/// refusals are by location, neither by content. `own_workspace` — the admin's own working
/// folder — outranks the managed-workspace rule, so a personal folder inside one stays writable.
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

/// The managed workspaces, by name and path. An unreadable list is an error, never an empty
/// one: a write that cannot see which areas belong to managed workspaces is refused rather
/// than guessed at. Accepted consequence: while the stores are unavailable, the admin cannot
/// write into its own memory either.
async fn managed_workspace_paths(requested: &str) -> anyhow::Result<Vec<(String, PathBuf)>> {
    managed_workspace_paths_from(crate::users::managed_workspaces().await, requested)
}

/// [`managed_workspace_paths`] over an already-read list, so the unreadable-list refusal is
/// decided without the store.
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

/// Canonicalize the deepest existing ancestor of `path` and re-append the components below
/// it — the resolution a target that does not exist yet needs. Nothing is created on disk.
///
/// The walk keeps the caller's own spelling: a `..` behind a symlinked component is settled
/// by the filesystem, as the shell settles it. Only the components below the deepest existing
/// ancestor are resolved lexically. Where a component on the way is a *dangling* symlink, no
/// ancestor including it canonicalizes and the tail stays lexical. Both the checks and the
/// write use the same resolved path, so no boundary is crossed.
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

/// How many links a resolved path may end in before the chain is refused, as the shell
/// refuses a link loop.
const MAX_FINAL_LINKS: usize = 32;

/// Settle a chain of symlinks at the END of `resolved` — the part
/// [`resolve_through_existing_ancestor`] cannot canonicalize because the file does not exist
/// yet. Each link is replaced by the file it points at and resolved in turn, so the returned
/// path is not a link (or does not exist at all). Nothing is created.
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
/// `access` decides the boundary (see [`check_path_read_allowed`]), checked pre- and
/// post-canonicalization. Whatever the access, a path that is neither a regular file nor a
/// directory is refused: the read tool holds no bounded read for a device, a socket or a channel.
///
/// Unlike [`resolve_write_target`] it canonicalizes the **full path** (the file must exist),
/// has no parent creation, and refuses no symlink explicitly — `canonicalize` resolves them,
/// so the post-canonicalization check catches escapes.
pub(crate) async fn resolve_read_target(
    workspace_root: &Path,
    path: &str,
    access: PathAccess,
) -> anyhow::Result<PathBuf> {
    let full_path = resolve_tool_path_with_base(path, workspace_root, access)?;

    // Pre-canonicalization check — allows EXTRA_READ_ALLOWED paths (temp files,
    // dependency source directories) outside the workspace
    check_path_read_allowed(path, workspace_root, access)?;

    // Canonicalize full path (file must exist), which resolves symlinks.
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

    // The read tool opens regular files and lists directories. Anything else has no bounded
    // read and is refused for every role: the refusal is about what the tool can hold open,
    // not about policy.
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

/// Resolve a file a tool's own output refers to — a resource a drawing points at, a nested
/// drawing — to a path that may be loaded, or `None` when it must not be loaded at all.
///
/// The same gate [`resolve_read_target`] puts in front of a read, on both spellings, plus the
/// two facts a read needs: a regular file and the caller's own size limit
/// ([`super::MAX_FILE_SIZE_BYTES`]). Silent by design: a resource that fails any of this is
/// refused by not being read.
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

/// Lexically normalize a path by resolving `.` and `..` components without filesystem
/// access (no I/O): no symlink resolution, no existence check, no canonicalization.
///
/// - `RootDir` components establish the root anchor; `CurDir` (`.`) components are dropped.
/// - `ParentDir` (`..`) pops the last `Normal` component; with no `Normal` left an absolute
///   path drops the `..` (it cannot go above root) while a relative path preserves it.
///
/// # Limitations
///
/// - Does not resolve symlinks: a link inside an allowed root that points outside it is not
///   detectable here — only filesystem-level canonicalization can see the escape.
/// - A Windows `Prefix` component (`C:`, `\\?\C:`) is carried through as an absolute anchor —
///   `..` cannot escape past it — and is otherwise left untouched, verbatim spelling included.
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
                // Skip `.` components
            }
            Component::Normal(_) => {
                normalized.push(component);
            }
            Component::ParentDir => {
                if let Some(last) = normalized.last() {
                    if matches!(last, Component::Normal(_)) {
                        normalized.pop();
                    } else {
                        // Last component is RootDir, Prefix, or another ParentDir:
                        // absolute paths drop the `..`, relative ones keep it as a prefix.
                        if !is_absolute {
                            normalized.push(component);
                        }
                    }
                } else {
                    // Empty normalized — relative path starting with `..`.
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

/// Check whether a path is under any of the given roots, after tilde expansion and lexical
/// normalization. A leading `~` is expanded to the user's home before comparing against the
/// (already-expanded) roots.
///
/// Normalization happens *after* tilde expansion, so `../` segments introduced either way
/// cannot escape the allowed roots by lexical traversal. The comparison is
/// [`crate::util::is_within`], which settles the spelling on both sides.
pub(crate) fn is_path_under_roots(path: &Path, roots: &[PathBuf]) -> bool {
    let expanded = crate::util::expand_tilde(&path.to_string_lossy());
    let normalized = normalize_path(&expanded);
    roots
        .iter()
        .any(|root| crate::util::is_within(&normalized, root))
}

/// Directories the product keeps to itself inside any workspace, at any depth: the repository's
/// own `.git`, the compaction store, the HyperFrames renderer's state and the secret store.
const CLOSED_DIRS: &[&str] = &[".git", ".compaction", ".hyperframes", ".secrets"];

/// The custom-tool catalogue's own directory, closed at the top level of a workspace only.
const CLOSED_TOP_DIR: &str = "shared";

/// The product-owned area a workspace-relative path lies in, if any: [`CLOSED_DIRS`] at any
/// depth and `shared/` at the top. What the product keeps for itself is never moved, removed or
/// attached to a generation, so the tools that do those refuse these. The match ignores case: a
/// case-insensitive volume spells one folder many ways.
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

/// The owner's own per-user temp folder in the spellings it appears under: the lexical one
/// (`/var/folders/…`) and, where the filesystem resolves it elsewhere, its canonical twin
/// (`/private/var/folders/…`). Keyed on the calling uid, not on `TMPDIR`.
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

    /// Both spellings, without repeating a root the list already holds.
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

    /// Whether `path` is the folder itself, in either spelling — not merely nested under it.
    fn is_spelling(&self, path: &Path) -> bool {
        paths_same_or_canonical(path, &self.lexical)
            || self
                .canonical
                .as_ref()
                .is_some_and(|canonical| paths_same_or_canonical(path, canonical))
    }
}

/// The canonical temp/scratch roots the read-only shell guard judges a path against, with the
/// owner's own per-user temp folder resolved at each call rather than captured once in the
/// `LazyLock`: it is keyed on the calling uid, not on `TMPDIR`. The read path resolves it at
/// need ([`is_path_in_extra_allowed`]).
#[must_use]
pub(crate) fn allowed_temp_roots() -> Vec<PathBuf> {
    let mut roots = ALLOWED_TEMP_ROOTS.clone();
    if let Some(owner) = OwnerTempFolders::resolve() {
        owner.push_roots(&mut roots);
    }
    roots
}

/// Whether `path` is readable by the allowlist alone: [`EXTRA_READ_ALLOWED`], or the owner's own
/// per-user temp folder, resolved here so no caller has to hold the answer.
fn is_path_in_extra_allowed(path: &Path) -> bool {
    is_path_under_roots(path, &EXTRA_READ_ALLOWED)
        || OwnerTempFolders::resolve().is_some_and(|owner| owner.contains(path))
}

/// Whether two paths refer to the same file or directory: direct structural equality, else
/// both canonicalized and compared. `false` if either cannot be canonicalized.
fn paths_same_or_canonical(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

/// Whether `path` is an OS temp directory root (not merely nested under temp).
///
/// Deliberately permissive about spellings — `std::env::temp_dir()`, the temp environment
/// variables and the unix literals — but the macOS per-user folder is accepted only for the
/// owner: its path is keyed on the calling uid, so another user's `/var/folders/XX/YY/T` is that
/// user's scratch area, never ours.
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

    // The macOS per-user temp root (`/var/folders/XX/YY/T`), the owner's own only. Another
    // user's folder is keyed on their uid, so it never matches.
    OwnerTempFolders::resolve().is_some_and(|owner| owner.is_spelling(&check_path))
}

/// Format a spill filename with a random 4-digit hex identifier.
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

/// Whether `path` has the spill filename and `.agent` parent layout (ignoring temp root).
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

/// Whether the grandparent directory of `path` is an OS temp/scratch root — the "on OS temp"
/// half of the spill-file check, e.g. `/tmp` for `/tmp/.agent/spill_ab12.txt`. The shape
/// check is separate (see [`is_mahbot_spill_shaped`]).
fn is_grandparent_temp_root(path: &Path) -> bool {
    path.parent()
        .and_then(|p| p.parent())
        .is_some_and(is_os_temp_root)
}

/// Sidecar suffixes of a store file — the write-ahead log and its journal siblings. They
/// belong to the store and are refused with it.
const STORE_SIDECAR_SUFFIXES: &[&str] = &["-wal", "-shm", "-journal"];

/// A store file of the product, identified by its location alone.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum StoreFile {
    /// One of the two live stores. The service holds whole-file locks on them, so opening one
    /// from inside the service — briefly, to read a header, to find out whether it is a
    /// database — silently releases those locks for the rest of the process's life. Never
    /// opened, by any tool, for any reason.
    Live,
    /// A copy the service keeps for itself: the quarantine and pre-reindex families, and the
    /// rebuild's own temp file. Static, so it is readable as an ordinary file; only the
    /// unrestricted writer's refusal covers it.
    Copy,
}

/// Whether `path` is inside `base`, comparing every component without ASCII case.
///
/// The store and project rules are location rules, and the volumes they run on compare file
/// names without case, while a canonicalized path keeps the spelling the caller typed — so a
/// differently-cased spelling of a protected place is that place. On a case-sensitive volume
/// the comparison over-refuses where it backs a refusal (accepted — a rule that limits rather
/// than fences the shell) and over-permits where it backs the admin's own-folder exemption.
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

/// Classify `path` as one of the product's own store files under the store directory — **by
/// location and name only**, and without case. Deciding what a file is by opening it is
/// exactly what the live-store rule forbids, so the store file itself is never opened.
fn store_file_at(root: &Path, path: &Path) -> Option<StoreFile> {
    // The store directory is matched in both spellings: a caller's resolved path carries the
    // canonical one (`/private/tmp` where the root is spelled `/tmp`).
    let db_dir = crate::db::store_dir(root);
    let candidate = normalize_path(&crate::util::expand_tilde(&path.to_string_lossy()));
    let under = is_within_ignoring_case(&candidate, &db_dir)
        || std::fs::canonicalize(&db_dir)
            .is_ok_and(|canonical| is_within_ignoring_case(&candidate, &canonical));
    if !under {
        return None;
    }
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
    // `{store}.db.{copy}` is a copy of ANY store, since the service quarantines a retired
    // name exactly as it quarantines a live one. The naming contract is `db::debug`'s, so a
    // copy is recognised through it rather than through a second spelling.
    if let Some((_, rest)) = lowered.split_once(".db")
        && rest.starts_with(crate::db::REBUILD_TEMP_MARKER)
    {
        return Some(StoreFile::Copy);
    }
    crate::db::debug::parse_family_name(base).map(|_| StoreFile::Copy)
}

/// [`store_file_at`] against the running storage root. `None` when the root cannot be
/// resolved at all — a case a running service cannot be in.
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
         `mahbot_debug` tool) instead"
    )
}

/// The same refusal for a caller outside this module that hands a local file to something
/// else — the browser's attach — and must not open a live store on the way.
pub(crate) fn live_store_denial(path: &Path, action: &str) -> Option<anyhow::Error> {
    matches!(product_store_file(path), Some(StoreFile::Live))
        .then(|| live_store_refusal(action, &path.to_string_lossy()))
}

/// Whether `path` names an existing file or directory once resolved the way a read resolves
/// it — the test that tells a literal name carrying glob metacharacters from a pattern.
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

/// Whether a read of `path` is a wildcard listing rather than a read of the file it names:
/// the path carries glob metacharacters (`* ? [ ]`) AND names nothing.
///
/// A file whose own name holds one (`report[1].txt`) is an ordinary path the shell could
/// name, so the read takes it and only a pattern that names no file falls through.
pub(crate) async fn is_wildcard_read(
    workspace_root: &Path,
    path: &str,
    access: PathAccess,
) -> bool {
    contains_glob(path, true) && !literal_path_exists(workspace_root, path, access).await
}

/// Check that a path is allowed by the read policy of `access`.
///
/// Every level is refused the product's own live stores. Beyond that, [`PathAccess::Workspace`]
/// allows the workspace alone, [`PathAccess::Unrestricted`] anything, and
/// [`PathAccess::Allowlisted`] the workspace plus [`EXTRA_READ_ALLOWED`] and spill files on a
/// temp root.
fn check_path_read_allowed(
    path: &str,
    workspace_root: &Path,
    access: PathAccess,
) -> anyhow::Result<()> {
    // The live stores are an invariant of the product, not a rule of a role: refused by
    // location, before anything is opened. Copies are ordinary files and pass.
    if let Some(StoreFile::Live) = product_store_file(Path::new(path)) {
        return Err(live_store_refusal("read", path));
    }

    if access == PathAccess::Unrestricted {
        return Ok(());
    }

    if access == PathAccess::Workspace {
        if is_path_safe_for_workspace(path, workspace_root) {
            return Ok(());
        }
        anyhow::bail!(
            "forbidden: cannot read {path}: outside the workspace — hint: in this mode only \
             paths inside the workspace root ({}) are readable",
            workspace_root.display()
        );
    }

    let path_buf = Path::new(path);

    // Spill files on an OS temp root are allowed unconditionally; a spill-shaped path that is
    // NOT on a temp root is rejected.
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

/// Helper for [`EXTRA_READ_ALLOWED`] initialization: canonicalizes `raw` and pushes both the
/// canonical and raw paths (if they differ) into `dirs`. On macOS the `/tmp` → `/private/tmp`
/// link means both spellings must match during [`resolve_read_target`]'s checks.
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

/// Map of XDG subdirectory (under `~`) to the corresponding environment variable, used to
/// generate alternative paths when e.g. `$XDG_CACHE_HOME` is set elsewhere.
const XDG_SUBDIR_TO_ENV: &[(&str, &str)] = &[
    (".cache/", "XDG_CACHE_HOME"),
    (".config/", "XDG_CONFIG_HOME"),
    (".local/share/", "XDG_DATA_HOME"),
    (".local/state/", "XDG_STATE_HOME"),
];

/// For a `~`-prefixed path that starts with an XDG subdirectory (e.g. `~/.cache/pypoetry/`),
/// generate the alternative path using the corresponding XDG variable if it is set and
/// different from the default. `None` when the path starts with no known subdirectory or the
/// variable is unset.
fn xdg_variant_path(tilde_path: &str) -> Option<String> {
    xdg_variant_path_with(|var| std::env::var(var).ok(), tilde_path)
}

/// Pure, getter-driven variant of [`xdg_variant_path`]: reads environment values through
/// `get` so tests need not mutate the process environment.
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

/// Roots whose location is spelled by an environment variable, mapped to the subpaths
/// allowed beneath them: toolchain homes whose default sits under HOME and can be relocated,
/// and the Windows system roots whose defaults hard-code the system drive. A subpath is a
/// `/`-separated component list joined with the host's own separator; an empty subpath means
/// the whole variable prefix is allowed.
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

/// Pure, I/O-free construction of env-derived read-allowed paths: for each `(var, subpaths)`
/// in [`ENV_DERIVED_ROOTS`], when `get(var)` yields a non-empty value, emit
/// `<value><sep><subpath>` per subpath (an empty subpath yields the bare, trimmed value). The
/// separator is explicit because several values are a bare drive prefix (`C:`), which is
/// drive-RELATIVE and would not join. An unset or empty variable contributes nothing: fail
/// closed rather than allowlist a fabricated root.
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

/// Enumerate `<root>/<child>/<suffix>` JVM header roots at init: the system JVM locations
/// are scoped to `include/` headers only, so the JDK directories must be walked one level.
/// Nothing is added when the root doesn't exist (fail closed).
fn jvm_include_roots(root: &str, suffix: &str) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    entries
        .filter_map(std::io::Result::ok)
        .map(|entry| entry.path().join(suffix))
        .collect()
}

/// Extra read-allowed roots: dependency caches, toolchain and SDK sources, package-manager
/// stores. `~`-prefixed entries are expanded at init; paths that don't exist on this platform
/// are harmless (they never match a read).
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
    // System JVM locations are NOT whole-tree allowlisted — they are scoped to `include/`
    // headers via init-time enumeration (`jvm_include_roots`).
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
    // The Windows installs of these normally live under the system drive, so they are derived
    // from [`ENV_DERIVED_ROOTS`] rather than hard-coded here.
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

/// Allowed filesystem roots for scratch/temp files (single source of truth), used by the
/// read-path allowlists and the read-only shell redirect / scratch-write policy.
static ALLOWED_TEMP_ROOTS: LazyLock<Vec<PathBuf>> = LazyLock::new(|| {
    let mut dirs = Vec::new();
    add_path_with_canonical(&mut dirs, std::env::temp_dir());
    // The unix shared temp directories: elsewhere they are not temp roots at all, and (never
    // canonicalizing) they would sit in the allowlist as raw paths.
    #[cfg(unix)]
    {
        add_path_with_canonical(&mut dirs, PathBuf::from("/tmp"));
        add_path_with_canonical(&mut dirs, PathBuf::from("/private/tmp"));
        add_path_with_canonical(&mut dirs, PathBuf::from("/var/tmp"));
    }
    // Explicit spill directory (usually under `temp_dir()`; documents intent).
    add_path_with_canonical(&mut dirs, std::env::temp_dir().join(".agent"));
    // The legacy (pre-pin) OS temp dir — captured before the daemon pinned the temp
    // environment to the private root: on Windows the user's own temp directory, and on
    // macOS whatever `TMPDIR` held before the pin (the per-user folder unless an already
    // pinned `TMPDIR` was inherited; `crate::temp::owner_user_temp_dir` is the authoritative
    // per-user answer). The read allowlist and the cleaner's scan roots (`crate::temp`) use
    // this same value, so the guard's coverage stays as broad as before the pin.
    if let Some(legacy) = crate::temp::legacy_temp_dir() {
        add_path_with_canonical(&mut dirs, legacy.to_path_buf());
        add_path_with_canonical(&mut dirs, legacy.join(".agent"));
    }
    dirs
});

/// Paths under any of these directories are allowed for reading (temp dir, dependency
/// caches, SDK headers, etc.). Paths are canonicalized at init to handle symlinks (macOS
/// `/tmp` → `/private/tmp`), and both the canonical and raw forms are included because
/// [`resolve_read_target`] validates the path twice, before and after canonicalization.
///
/// `~`-prefixed entries are expanded at init; with `$HOME` unset they are skipped. Entries
/// following XDG conventions also generate variants from the corresponding `$XDG_*`
/// variable, and roots carried by an environment variable are emitted from its value (see
/// [`ENV_DERIVED_ROOTS`]).
static EXTRA_READ_ALLOWED: LazyLock<Vec<PathBuf>> = LazyLock::new(|| {
    let mut dirs = ALLOWED_TEMP_ROOTS.clone();

    // Dependency source directories (cross-platform)
    for raw_path in EXTRA_ALLOWED_RAW_PATHS {
        if raw_path.starts_with('~') {
            let expanded = crate::util::expand_tilde(raw_path);
            // Skip if expansion didn't work (HOME unset → literal ~ kept)
            if expanded.to_string_lossy().starts_with('~') {
                continue;
            }
            add_path_with_canonical(&mut dirs, expanded);

            // XDG variant (e.g. ~/.cache/pypoetry → $XDG_CACHE_HOME/pypoetry)
            if let Some(xdg_path) = xdg_variant_path(raw_path) {
                add_path_with_canonical(&mut dirs, PathBuf::from(xdg_path));
            }
        } else {
            add_path_with_canonical(&mut dirs, PathBuf::from(raw_path));
        }
    }

    // Env-derived roots (whole-prefix replacement, e.g. $CARGO_HOME/registry/src).
    for raw_path in env_derived_allowed_paths(|var| std::env::var(var).ok()) {
        add_path_with_canonical(&mut dirs, PathBuf::from(raw_path));
    }

    // System JVM `include/` header roots: enumerated one level at init, so the JDK trees are
    // scoped to headers only. Nothing is added when the root is absent (fail closed).
    for header_root in
        jvm_include_roots("/Library/Java/JavaVirtualMachines", "Contents/Home/include")
            .into_iter()
            .chain(jvm_include_roots("/usr/lib/jvm", "include"))
    {
        add_path_with_canonical(&mut dirs, header_root);
    }

    dirs
});

/// Check whether `path` is safe to access within the given `workspace_root`.
///
/// The central security gate for all file-path operations: a purely lexical check — no
/// filesystem I/O — so it cannot detect symlink escapes. The caller is responsible for the
/// post-canonicalization validation (see [`resolve_read_target`] and
/// [`resolve_write_target`]). The comparison runs through [`crate::util::is_within`], so a
/// stored root and a canonicalized candidate differing only by the Windows verbatim prefix
/// still match.
#[must_use]
fn is_path_safe_for_workspace(path: &str, workspace_root: &Path) -> bool {
    let path = path.trim();
    if path.is_empty() {
        return true; // empty after trim → relative, safe
    }
    // Bare tilde is shorthand for workspace root (see resolve_tool_path_with_base)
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
        // Lexical prefix check — no sync I/O. `workspace_root` is pre-canonicalized when the
        // workspace is added, so an absolute path whose prefix is a symlink into the workspace
        // (e.g. /tmp/… for a real /private/tmp/… on macOS) may be rejected here; that is
        // harmless, since the post-canonicalization checks catch any escape.
        crate::util::is_within(&expanded_path, workspace_root)
    } else {
        // Relative path without parent-dir components — always safe
        true
    }
}

/// Resolve a user path segment against `workspace_root`.
///
/// A bare `~` means the workspace root — except for [`PathAccess::Unrestricted`], whose `~` is the
/// shell's: the user's home directory, bare or with a path under it. `~user` is refused there
/// rather than answered with `$HOME/user`, which is not the file the shell would name.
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

/// A `~`-prefixed spelling that names another user (`~user…`) rather than the caller's own
/// home — [`crate::util::expand_tilde`] would answer it with `$HOME/user…`.
fn is_foreign_tilde(path: &str) -> bool {
    path.starts_with('~') && path != "~" && !path.starts_with("~/")
}

/// Whether the workspace-relative path is the root memory file itself, in any spelling the
/// volume accepts.
#[must_use]
pub(crate) fn is_root_memory_file(relative: &Path) -> bool {
    let mut components = relative.components();
    let first = components.next().and_then(|c| c.as_os_str().to_str());
    first.is_some_and(|name| name.eq_ignore_ascii_case(crate::prompt::MEMORY_FILE))
        && components.next().is_none()
}

/// Whether the path runs through the root memory file's name, so a write would put a directory
/// where the workspace keeps its memory. Only the top level is protected: `notes/MEMORY.md` is
/// an ordinary file name.
#[must_use]
pub(crate) fn under_root_memory(relative: &Path) -> bool {
    let mut components = relative.components();
    let first = components.next().and_then(|c| c.as_os_str().to_str());
    first.is_some_and(|name| name.eq_ignore_ascii_case(crate::prompt::MEMORY_FILE))
        && components.next().is_some()
}

/// Resolve a spelled path into the workspace frame for a workspace-only caller, returning its
/// workspace-relative spelling. The spelling is the read and edit tools' own: `~` is the
/// workspace root, `~user` and `..` are refused, and an absolute path must already be inside
/// `workspace_root`.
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

        // Workspace-relative cases need a real TempDir: they exercise workspace scope.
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

        // Paths outside the workspace (even temp and dependency paths) must be blocked — the
        // extra-read bypass is read-only.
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

    /// Containment is judged in one spelling, so a candidate differing from the root only by
    /// the Windows verbatim prefix is still accepted — in both directions — while a path
    /// outside the root is refused. The separator is a forward slash so the assertion means
    /// the same thing on both platforms.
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
        // Ordinary name components are compared exactly — no case folding — so a
        // differently-cased directory is a sibling. The drive letter cannot witness this:
        // Windows folds it while parsing a path, unix compares it as an ordinary component.
        assert!(!crate::util::is_within(
            Path::new("C:/ws/Docs/a"),
            Path::new("C:/ws/docs")
        ));
    }

    /// The location rules' own comparison: same shape as [`crate::util::is_within`] but
    /// case-blind, so a differently-cased spelling of a protected place is that place — the
    /// bypass a byte-exact comparison left open.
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
        // A sibling that merely shares the name prefix is still outside, in either spelling.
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

    /// The owner folder is resolved at each call, not captured when the `LazyLock` first ran: a
    /// value the seam changes between calls is visible on the next one.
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

        // A workspace root outside every temp root: a `TempDir` sits under the per-user temp
        // folder, which is a temp root of its own, so a spill there is readable by design.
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

        // Non-temp spill-shaped path outside the workspace must be rejected. Inline rather than
        // table-driven because it relies on the Unix-only spelling.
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
    /// folder the seam reports and refused under any other. The value is driven through the seam
    /// so the verdict never depends on the host's real folder.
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

    /// The read tool checks a path before and after canonicalizing it, so the owner folder has to
    /// match in both spellings — on macOS `/var/folders/…` is `/private/var/folders/…` once
    /// resolved. A symlinked spelling keeps this independent of the host's real folder.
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

        // A pipeline role reaches the workspace and its dependency caches — including a name
        // that used to be a credential denial, inside the workspace.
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

        // The admin Assistant reaches the machine — `..`, symlinks and "forbidden" names
        // included, all of which the other levels refuse.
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

    /// A store file is recognised from its name and its place, never from its contents: the
    /// two live stores and their tails are refused, the recovery copies are recognised as
    /// copies, and everything else in the directory — a stale `config.db`, a retired store
    /// name — is an ordinary file. Name and place are matched without case.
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
            // The same files as the volume sees them.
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
            // The same copies as the volume sees them.
            "Core.db.Quarantine-20260101t101010z-42",
            "LOGS.DB.Pre-Reindex-20260101T101010z-42",
            // A copy of ANY store: a retired store name is quarantined like a live one.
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
            // A retired store name is not a live store: everything else in the directory is
            // an ordinary file.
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

    /// The read refusal is wired to the running storage root for every access level — the
    /// product invariant, not a rule of a role.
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

    /// The admin's write refusals, which are the only two: the product's own store files, and
    /// the managed workspaces — with the admin's own folder outranking the second rule.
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

        // The volume compares names without case, so a differently-cased spelling of the
        // project is the same place and must be refused too.
        let err = unrestricted_write_refusal(
            own,
            &PathBuf::from("/WORK/Proj/src/main.rs"),
            "src/main.rs",
            &managed,
        )
        .expect("a differently-cased project spelling must be refused");
        assert!(err.to_string().contains("'proj'"), "{err}");

        // Everything else is an ordinary file: another tree, another user's folder, and a
        // database of any kind — the product's own stores excepted, and only by location.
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

        // The admin's own folder outranks the project rule, even inside a managed workspace.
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
    }

    /// The project rule end to end, through the store the managed workspaces are read from.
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

        // A write inside the project is refused, naming the project and the route, and
        // creates nothing on the way.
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

        // What decides is the file the write lands in: a spelling that only passes through
        // the project on its way out is an ordinary write.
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

    /// An unreadable managed workspace list refuses the write with a plain message — the
    /// accepted price is that the admin's own memory is closed with it.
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

    /// The store half of the same rule: the live stores and their tails are refused, the
    /// copies too, and nothing is opened to decide any of it.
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

    /// A `~` reading, for the admin's Assistant alone: the home directory, bare or with a path
    /// under it. Every other access keeps the workspace-root reading, and `~user` is refused
    /// with the way out.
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

    /// The admin's write reaches what the frame refuses everyone else, creates parents on the
    /// way, and leaves nothing behind when it is refused.
    #[tokio::test]
    async fn unrestricted_write_reaches_outside_without_leaving_traces() {
        crate::util::test::init_test_stores().await;
        let (dir, own) = test_workspace().await;
        let outside = TempDir::new().expect("tempdir");
        let outside = tokio::fs::canonicalize(outside.path())
            .await
            .expect("the temp dir resolves");

        // A `..` spelling and a brand-new tree outside the workspace.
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

        // The admin's own workspace and a database of someone else's — the same format as the
        // product's, and an ordinary file for all that.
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
    /// link into a private-key folder is writable, a `..` behind a link follows the target, a
    /// dangling link is followed to the file it names, and a link to a live store is refused.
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

        // `..` behind a symlinked component is the filesystem's to settle: the write lands
        // beside the link's target, not beside the link.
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

        // A link whose target does not exist yet is followed to that target: the shell would
        // create it through the link, so the link itself is left alone.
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

        // A link as the final component is the same question: what counts is the file the
        // write would land in.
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

    /// Create a temporary workspace and return `(TempDir, canonical_ws_path)`; the guard must
    /// be held alive for the test duration.
    async fn test_workspace() -> (TempDir, PathBuf) {
        let tmp = TempDir::new().expect("tempdir");
        let ws_raw = tmp.path().join("ws");
        tokio::fs::create_dir(&ws_raw).await.unwrap();
        let ws = tokio::fs::canonicalize(&ws_raw).await.unwrap();
        (tmp, ws)
    }

    /// The root memory file is never a folder: a write that runs through its name is refused
    /// before any directory is created, while a deeper `MEMORY.md` stays an ordinary name.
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
        // Create a symlink at the file target location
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
