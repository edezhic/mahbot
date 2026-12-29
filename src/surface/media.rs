//! Head-side media objects: an id, kind, name, mime, size and modification time addressing a file
//! on the head. A client only ever uploads bytes into an object and fetches bytes by its id; it
//! never sees a path.
//!
//! The id is derived from the canonical path, so the same file always has the same id and a
//! message's reference stays resolvable across restarts. A swept or missing file returns a clear
//! error; an unsent upload lives under the staging root and is reclaimed by the product's temp
//! sweep.

use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result};
use sha2::{Digest, Sha256};

use super::types::{MediaBytes, MediaKind, MediaRef, MediaSource, MediaUpload};

/// Canonical path → stable media id.
#[must_use]
fn id_for_path(path: &Path) -> String {
    let canonical = crate::util::canonical_or_self(path);
    let digest = crate::util::hex_string(&Sha256::digest(canonical.to_string_lossy().as_bytes()));
    format!("m{}", &digest[..20])
}

/// A best-effort mime type from the file name's extension; `None` when unknown.
#[must_use]
pub(crate) fn mime_for_name(name: &str) -> Option<String> {
    let mime = crate::util::mime_for_extension(Path::new(name));
    (mime != "application/octet-stream").then(|| mime.to_string())
}

/// The error prefix when a media id does not resolve to an existing head object.
const MISSING_MEDIA_PREFIX: &str = "no media with id";

/// The error text when a media id does not resolve to an existing head object.
pub(crate) fn missing_media_error(media_id: &str) -> String {
    format!("{MISSING_MEDIA_PREFIX} '{media_id}'")
}

/// Whether a surface error says the media id is absent (rather than a transient failure).
#[must_use]
pub(crate) fn is_missing_media_error(message: &str) -> bool {
    message.contains(MISSING_MEDIA_PREFIX)
}

fn file_modified_millis(metadata: &std::fs::Metadata) -> Option<u64> {
    let time = metadata.modified().ok()?;
    let since = time.duration_since(std::time::UNIX_EPOCH).ok()?;
    Some(u64::try_from(since.as_millis()).unwrap_or(u64::MAX))
}

/// The declared mime type of a `data:` URI, or `None` when it declares none.
#[must_use]
pub(crate) fn mime_for_data_uri(uri: &str) -> Option<String> {
    let rest = uri.strip_prefix("data:")?;
    let end = rest.find([';', ',']).unwrap_or(rest.len());
    let declared = rest[..end].trim();
    (!declared.is_empty()).then(|| declared.to_string())
}

/// Whether `path` resolves inside `root`: traversal and symlink escapes are refused.
fn is_within_root(path: &Path, root: &Path) -> bool {
    let (Some(path), Some(root)) = (
        resolved_for_containment(path),
        resolved_for_containment(root),
    ) else {
        return false;
    };
    crate::util::is_within(&path, &root)
}

/// Canonicalize the deepest existing ancestor and fold the missing tail lexically, so a `..` in a
/// path that does not exist yet cannot pass a containment check. A symlink in the folded tail is
/// refused: it could not be resolved now (a dangling symlink) and might later point outside `root`.
fn resolved_for_containment(path: &Path) -> Option<PathBuf> {
    let (mut canonical, tail) = crate::util::canonical_ancestor_and_tail(path)?;
    for component in tail.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                canonical.pop();
            }
            other => {
                canonical.push(other.as_os_str());
                if std::fs::symlink_metadata(&canonical)
                    .is_ok_and(|meta| meta.file_type().is_symlink())
                {
                    return None;
                }
            }
        }
    }
    Some(canonical)
}

crate::columns! {
    MEDIA_COLUMNS [MO] {
        ID   => "id",
        PATH => "path",
        KIND => "kind",
        NAME => "name",
        MIME => "mime",
        SIZE => "size",
    }
}

fn media_from_row(row: &crate::db::Row) -> Result<(MediaRef, PathBuf)> {
    let id: String = row.get(COL_MO_ID)?;
    let path: String = row.get(COL_MO_PATH)?;
    let kind: String = row.get(COL_MO_KIND)?;
    let name: String = row.get(COL_MO_NAME)?;
    let mime: Option<String> = row.get(COL_MO_MIME)?;
    let size: i64 = row.get(COL_MO_SIZE)?;
    let kind = MediaKind::parse(&kind).unwrap_or(MediaKind::File);
    let path = PathBuf::from(path);
    Ok((
        MediaRef {
            id,
            kind,
            name,
            mime,
            size: u64::try_from(size).unwrap_or(0),
            modified: 0,
            source: MediaSource::Head,
        },
        path,
    ))
}

/// Register `path` as a head media object and return its reference. Idempotent by path.
pub(crate) async fn register_file(
    path: &Path,
    kind: MediaKind,
    name: Option<&str>,
    mime: Option<&str>,
) -> Result<MediaRef> {
    let canonical = crate::util::canonical_or_self(path);
    let path_str = canonical.to_string_lossy().to_string();
    let id = id_for_path(&canonical);
    let name = name.map_or_else(
        || crate::util::file_name_or_path(&path_str).to_string(),
        str::to_string,
    );
    let mime = mime.map(str::to_string).or_else(|| mime_for_name(&name));
    let metadata = std::fs::metadata(&canonical).ok();
    let size = metadata.as_ref().map_or(0, std::fs::Metadata::len);
    let modified = metadata
        .as_ref()
        .and_then(file_modified_millis)
        .unwrap_or(0);
    let conn = &crate::session::store().conn;
    // Idempotent by path: the stored row is the source of truth, so no process cache goes stale.
    if let Some((existing, existing_path)) = conn
        .query_optional(
            &format!("SELECT {MEDIA_COLUMNS} FROM media_objects WHERE id = ?1"),
            crate::db::params![id.as_str()],
            media_from_row,
        )
        .await?
        && existing_path == canonical
        && existing.kind == kind
        && existing.name == name
        && existing.mime == mime
        && existing.size == size
    {
        return Ok(MediaRef {
            modified,
            ..existing
        });
    }
    let kind_token = kind.as_str().to_string();
    let now = crate::db::now();
    let size_tx = i64::try_from(size).unwrap_or(i64::MAX);
    conn.upsert_row(
        "UPDATE media_objects SET path = ?2, kind = ?3, name = ?4, mime = ?5, size = ?6 \
         WHERE id = ?1",
        || {
            crate::db::params![
                id.clone(),
                path_str.clone(),
                kind_token.clone(),
                name.clone(),
                mime.clone(),
                size_tx
            ]
        },
        "INSERT INTO media_objects (id, path, kind, name, mime, size, created_at) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7) ON CONFLICT(id) DO NOTHING",
        crate::db::params![
            id.clone(),
            path_str.clone(),
            kind_token.clone(),
            name.clone(),
            mime.clone(),
            size_tx,
            now
        ],
    )
    .await?;
    Ok(MediaRef {
        id,
        kind,
        name,
        mime,
        size,
        modified,
        source: MediaSource::Head,
    })
}

/// Register a workspace-local file as a head media object; a path outside every root in `roots`
/// (including a traversal or symlink escape) is refused and returns `None`.
pub(crate) async fn register_local(
    path: &Path,
    roots: &[PathBuf],
    kind: MediaKind,
    name: &str,
) -> Result<Option<MediaRef>> {
    if !roots.iter().any(|root| is_within_root(path, root)) || !path.is_file() {
        return Ok(None);
    }
    register_file(path, kind, Some(name), None).await.map(Some)
}

/// Store uploaded bytes under a fresh staging directory and register the media object.
pub(crate) async fn upload(upload: MediaUpload) -> Result<MediaRef> {
    let MediaUpload {
        kind,
        name,
        mime,
        bytes,
    } = upload;
    let name = crate::util::file_name_or_path(name.trim());
    anyhow::ensure!(!name.is_empty(), "a media upload needs a name");
    anyhow::ensure!(
        u64::try_from(bytes.len()).unwrap_or(u64::MAX) <= crate::util::FILE_MAX_BYTES,
        "the file is too large to upload"
    );
    let (dir, _) = crate::staging::create_dir("surface")
        .await
        .context("could not create an upload directory")?;
    // The staged copy keeps the user's file name (sanitized), so the workspace copy enrichment
    // makes keeps it too.
    let safe = crate::util::neutralized_name(name);
    let file_name = if safe.is_empty() || safe == "." || safe == ".." {
        crate::generate_id()
    } else {
        safe
    };
    let file_path = dir.join(file_name);
    tokio::fs::write(&file_path, &bytes)
        .await
        .context("could not write the uploaded media")?;
    register_file(&file_path, kind, Some(name), mime.as_deref()).await
}

/// Resolve one media id to its reference and head path.
pub(crate) async fn resolve(media_id: &str) -> Result<(MediaRef, PathBuf)> {
    let conn = &crate::session::store().conn;
    conn.query_optional(
        &format!("SELECT {MEDIA_COLUMNS} FROM media_objects WHERE id = ?1"),
        crate::db::params![media_id],
        media_from_row,
    )
    .await?
    .ok_or_else(|| anyhow::anyhow!("{}", missing_media_error(media_id)))
}

/// Drop an orphaned row and report the object cleanly absent.
async fn missing_media(media_id: &str) -> anyhow::Error {
    remove_row(media_id).await;
    anyhow::anyhow!("{}", missing_media_error(media_id))
}

/// Read a head media object's bytes by id.
pub(crate) async fn fetch(media_id: &str) -> Result<MediaBytes> {
    use tokio::io::AsyncReadExt;
    let (mut media, path) = resolve(media_id).await?;
    let mut file = match tokio::fs::File::open(&path).await {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(missing_media(media_id).await);
        }
        Err(error) => {
            return Err(error).with_context(|| format!("could not read media '{}'", media.name));
        }
    };
    let metadata = match file.metadata().await {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(missing_media(media_id).await);
        }
        Err(error) => {
            return Err(error).with_context(|| format!("could not read media '{}'", media.name));
        }
    };
    if !metadata.is_file() {
        return Err(missing_media(media_id).await);
    }
    anyhow::ensure!(
        metadata.len() <= crate::util::FILE_MAX_BYTES,
        "media '{}' is too large to fetch",
        media.name
    );
    media.size = metadata.len();
    media.modified = file_modified_millis(&metadata).unwrap_or(0);
    // Read at most one byte past the cap: a file that grows after the stat cannot be read whole.
    let mut bytes = Vec::new();
    match (&mut file)
        .take(crate::util::FILE_MAX_BYTES + 1)
        .read_to_end(&mut bytes)
        .await
    {
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(missing_media(media_id).await);
        }
        // A transient read failure leaves the row in place so the object stays resolvable.
        Err(error) => {
            return Err(error).with_context(|| format!("could not read media '{}'", media.name));
        }
    }
    anyhow::ensure!(
        u64::try_from(bytes.len()).unwrap_or(u64::MAX) <= crate::util::FILE_MAX_BYTES,
        "media '{}' is too large to fetch",
        media.name
    );
    Ok(MediaBytes { media, bytes })
}

/// Discard an unsent staged upload: its file, staging directory and row. A media object that is
/// not a staged upload keeps its file and row, unless its file is already gone and only the stale
/// row remains.
pub(crate) async fn discard_upload(media_id: &str) {
    let Ok((media, path)) = resolve(media_id).await else {
        return;
    };
    if crate::staging::remove_upload(&path).await || !path.exists() {
        remove_row(&media.id).await;
    }
}

/// Forget a media object (its file is left to its owner or the temp sweep).
pub(crate) async fn remove_row(media_id: &str) {
    let conn = &crate::session::store().conn;
    if let Err(error) = conn
        .execute(
            "DELETE FROM media_objects WHERE id = ?1",
            crate::db::params![media_id],
        )
        .await
    {
        tracing::warn!(media_id, %error, "could not remove a media object");
    }
}

/// Delete media rows for uploads whose staged file is gone, so a swept upload is cleanly absent
/// instead of lingering as an unresolvable object. Only paths under the staging root are swept: a
/// workspace file belongs to its workspace.
pub(crate) async fn sweep_missing_uploads() {
    let Some(root) = crate::staging::canonical_root().await else {
        return;
    };
    let conn = &crate::session::store().conn;
    let rows = conn
        .query_map_strict("SELECT id, path FROM media_objects", (), |row| {
            Ok::<_, turso::Error>((row.get::<String>(0)?, row.get::<String>(1)?))
        })
        .await
        .unwrap_or_default();
    for (id, path) in rows {
        let path = PathBuf::from(path);
        if !crate::util::is_within(&path, &root) {
            continue;
        }
        if tokio::fs::metadata(&path)
            .await
            .is_ok_and(|metadata| metadata.is_file())
        {
            continue;
        }
        remove_row(&id).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[tokio::test]
    async fn a_dangling_symlink_inside_the_workspace_is_refused() {
        let root =
            crate::util::test::test_root().join(format!("media_root_{}", crate::generate_id()));
        let outside =
            crate::util::test::test_root().join(format!("media_out_{}", crate::generate_id()));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        let link = root.join("link.txt");
        std::os::unix::fs::symlink(outside.join("later.txt"), &link).unwrap();
        assert!(
            register_local(&link, &[root], MediaKind::File, "link.txt")
                .await
                .expect("containment check")
                .is_none(),
            "a dangling symlink must not be registered"
        );
    }

    #[tokio::test]
    async fn re_registering_a_file_keeps_its_modified_time() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let dir =
            crate::util::test::test_root().join(format!("media_mod_{}", crate::generate_id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("doc.txt");
        std::fs::write(&file, b"body").unwrap();
        let first = register_file(&file, MediaKind::File, None, None)
            .await
            .expect("register");
        assert!(first.modified > 0, "the head file has a modification time");
        let second = register_file(&file, MediaKind::File, None, None)
            .await
            .expect("re-register");
        assert_eq!(second.modified, first.modified);
    }

    #[tokio::test]
    async fn fetching_a_swept_upload_reports_it_absent() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let dir =
            crate::util::test::test_root().join(format!("media_swept_{}", crate::generate_id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("gone.txt");
        std::fs::write(&file, b"body").unwrap();
        let reference = register_file(&file, MediaKind::File, None, None)
            .await
            .expect("register");
        std::fs::remove_file(&file).unwrap();
        let error = fetch(&reference.id)
            .await
            .expect_err("swept file is absent");
        assert!(error.to_string().contains("no media with id"), "{error}");
        assert!(
            resolve(&reference.id).await.is_err(),
            "the orphaned row is removed"
        );
    }
}
