//! Boot pre-flight shape classifier for the two physical stores, in default single-process mode.
//!
//! Stage 1, before either store is opened: [`classify_store_shape`] stats a data file and reads its
//! 18-byte header — absent is a first launch, passing is eligible, anything else is a
//! [`ShapeDefect`] and the service refuses to start. Stage 2 is open-level
//! ([`crate::db::open_store`]): a present file must open AND carry the product's schema. An
//! existing data file is never replaced, re-created or emptied. A store that opens with the
//! product's schema and passes the data-preserving repairs boots even when `quick_check` reports a
//! condition those repairs deliberately leave report-only.
//!
//! The lock rule. The engine holds a whole-file `fcntl` `F_WRLCK` record lock on a store's main
//! file and its `-wal` until exit, and POSIX drops every record lock when ANY descriptor this
//! process holds for that file closes — the engine never re-takes it. So the running service never
//! opens a store file: facts come from a stat ([`wal_size`]) or the engine, and [`read_db_header`]
//! is for the boot bring-up only.

use std::path::Path;

use tracing::warn;

/// A data file's shape, classified before any store is opened.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StoreShape {
    /// No data file — a first launch; the store is created.
    Absent,
    Present,
    /// Fails the shape check: the service refuses to start, the file untouched.
    Unusable(ShapeDefect),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ShapeDefect {
    /// 0 bytes — never usable, never back-filled from a surviving journal.
    ZeroBytes,
    /// Shorter than a valid header.
    TooShort(u64),
    /// Could not be read (I/O failure other than NotFound).
    Unreadable,
    BadMagic,
    /// The page-size field is not a power of two in [512, 65536].
    BadPageSize,
}

impl ShapeDefect {
    /// For the refusal record and the start-failure screen.
    #[must_use]
    pub(crate) fn reason(self) -> String {
        match self {
            Self::ZeroBytes => "the data file is empty (0 bytes)".to_string(),
            Self::TooShort(n) => {
                format!("the data file is too short for a valid header ({n} bytes)")
            }
            Self::Unreadable => "the data file could not be read".to_string(),
            Self::BadMagic => "the data file does not carry the SQLite header magic".to_string(),
            Self::BadPageSize => "the SQLite header carries an invalid page size".to_string(),
        }
    }

    /// An environment condition, not evidence about the data, so never recorded as damage.
    #[must_use]
    pub(crate) fn is_environment_caused(self) -> bool {
        matches!(self, Self::Unreadable)
    }
}

/// A `-wal` of this size holds no frames, so anything larger does.
pub(crate) const WAL_HEADER_BYTES: u64 = 32;

/// A stat-only size: 0 when absent, `Err` when unreadable.
pub(crate) fn stat_size(path: &Path) -> std::io::Result<u64> {
    match std::fs::metadata(path) {
        Ok(meta) => Ok(meta.len()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(0),
        Err(e) => Err(e),
    }
}

/// The store's `-wal` size, stat-only; a failed stat reads as 0, the conservative side.
#[must_use]
pub(super) fn wal_size(db_path: &Path) -> u64 {
    stat_size(&crate::db::wal_path(db_path)).unwrap_or(0)
}

/// `<db path>-needs-integrity-scan`: the periodic round must not repair under live readers, so the
/// next start scans first.
fn integrity_scan_marker(db_path: &Path) -> std::path::PathBuf {
    std::path::PathBuf::from(format!("{}-needs-integrity-scan", db_path.display()))
}

/// Record that the store owes an integrity scan; best-effort, and the failure record already holds
/// the finding.
pub(crate) fn note_integrity_scan_owed(db_path: &Path) {
    if let Err(e) = std::fs::write(integrity_scan_marker(db_path), b"") {
        warn!(error = %e, "could not mark the store as owing an integrity scan");
    }
}

/// Whether a previous run failed and no scan has cleared the marker.
#[must_use]
pub(crate) fn integrity_scan_owed(db_path: &Path) -> bool {
    integrity_scan_marker(db_path).exists()
}

/// The scan completed every repair. Best-effort: a marker that cannot be removed costs one more
/// scan.
pub(crate) fn clear_integrity_scan_owed(db_path: &Path) {
    if let Err(e) = std::fs::remove_file(integrity_scan_marker(db_path))
        && e.kind() != std::io::ErrorKind::NotFound
    {
        warn!(error = %e, "could not clear the store's integrity-scan marker");
    }
}

/// Classify a data file's shape: absent, present, or unusable with the defect.
#[must_use]
pub(crate) fn classify_store_shape(db_path: &Path) -> StoreShape {
    let meta = match std::fs::metadata(db_path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return StoreShape::Absent,
        Err(_) => return StoreShape::Unusable(ShapeDefect::Unreadable),
    };
    let size = meta.len();
    if size == 0 {
        return StoreShape::Unusable(ShapeDefect::ZeroBytes);
    }
    if size < DB_HEADER_MIN_SIZE {
        return StoreShape::Unusable(ShapeDefect::TooShort(size));
    }
    let Some(header) = read_db_header(db_path) else {
        return StoreShape::Unusable(ShapeDefect::Unreadable);
    };
    if &header[..16] != DB_HEADER_MAGIC {
        return StoreShape::Unusable(ShapeDefect::BadMagic);
    }
    if !db_page_size_valid(&header) {
        return StoreShape::Unusable(ShapeDefect::BadPageSize);
    }
    StoreShape::Present
}

/// Main header magic (first 16 bytes of every `.db` file).
const DB_HEADER_MAGIC: &[u8; 16] = b"SQLite format 3\0";
/// Minimum size to carry a header.
pub(crate) const DB_HEADER_MIN_SIZE: u64 = 100;

/// Read the 18-byte header; `None` on I/O failure. This OPENS the main file, so boot only.
pub(crate) fn read_db_header(db_path: &Path) -> Option<[u8; 18]> {
    use std::io::Read;
    let mut header = [0u8; 18];
    let mut file = std::fs::File::open(db_path).ok()?;
    file.read_exact(&mut header).ok()?;
    Some(header)
}

/// A power of two in [512, 65536]; 65536 is encoded as raw 1.
#[must_use]
pub(crate) fn db_page_size_valid(header: &[u8; 18]) -> bool {
    let raw = u16::from_be_bytes([header[16], header[17]]);
    let page_size = if raw == 1 { 65_536 } else { u32::from(raw) };
    (512..=65_536).contains(&page_size) && page_size.is_power_of_two()
}

#[must_use]
pub(crate) fn db_header_valid(header: &[u8; 18]) -> bool {
    &header[..16] == DB_HEADER_MAGIC && db_page_size_valid(header)
}

#[derive(Debug)]
pub(crate) struct UnusableStore {
    /// Physical store name (`core` or `logs`).
    pub store: &'static str,
    pub db_path: std::path::PathBuf,
    pub defect: ShapeDefect,
}

/// Boot pre-flight: classify every store's data file before either opens, returning every unusable
/// one so the refusal names them all. Read-only.
#[must_use]
pub(crate) fn scan_store_shapes(root: &Path) -> Vec<UnusableStore> {
    let mut unusable = Vec::new();
    for (name, _) in crate::db::iter_checkpoint_stores() {
        let db_path = crate::db::store_db_path(root, name);
        if let StoreShape::Unusable(defect) = classify_store_shape(&db_path) {
            unusable.push(UnusableStore {
                store: name,
                db_path,
                defect,
            });
        }
    }
    unusable
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(path: &std::path::Path, bytes: &[u8]) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    }

    fn valid_header(page_size: u16) -> Vec<u8> {
        let mut db = vec![0u8; 4096];
        db[..16].copy_from_slice(b"SQLite format 3\0");
        db[16..18].copy_from_slice(&page_size.to_be_bytes());
        db
    }

    #[test]
    fn classify_store_shape_classifies_synthetic_file_sets() {
        let dir = std::env::temp_dir().join(format!("wal_guard_shape_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let db_path = dir.join("db/core.db");
        let wal = dir.join("db/core.db-wal");

        // Present: valid magic + a page size in range.
        write(&db_path, &valid_header(4096));
        assert_eq!(classify_store_shape(&db_path), StoreShape::Present);

        // Unusable: truncated file — shorter than a valid header.
        write(&db_path, &[0u8; 64]);
        assert_eq!(
            classify_store_shape(&db_path),
            StoreShape::Unusable(ShapeDefect::TooShort(64))
        );

        // Unusable: 0 bytes, even with a non-empty WAL — never durable.
        write(&db_path, &[]);
        write(&wal, &[0u8; 512]);
        assert_eq!(
            classify_store_shape(&db_path),
            StoreShape::Unusable(ShapeDefect::ZeroBytes)
        );
        let _ = std::fs::remove_file(&wal);

        // Absent: no data file at all — a genuine first launch.
        let _ = std::fs::remove_file(&db_path);
        assert_eq!(classify_store_shape(&db_path), StoreShape::Absent);

        // Unusable: >=100 bytes without the SQLite magic.
        write(&db_path, &[0x42; 128]);
        assert_eq!(
            classify_store_shape(&db_path),
            StoreShape::Unusable(ShapeDefect::BadMagic)
        );

        // Unusable: valid magic with a zero page-size field.
        let mut bad_page = valid_header(4096);
        bad_page[16..18].copy_from_slice(&0u16.to_be_bytes());
        write(&db_path, &bad_page);
        assert_eq!(
            classify_store_shape(&db_path),
            StoreShape::Unusable(ShapeDefect::BadPageSize)
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `metadata` succeeds (a stat needs no read permission) while the header read fails.
    #[cfg(unix)]
    #[test]
    fn classify_store_shape_reports_an_unreadable_file() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("wal_guard_unreadable_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let db_path = dir.join("db/core.db");
        write(&db_path, &valid_header(4096));
        std::fs::set_permissions(&db_path, std::fs::Permissions::from_mode(0o000)).unwrap();
        if std::fs::read(&db_path).is_ok() {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }

        assert_eq!(
            classify_store_shape(&db_path),
            StoreShape::Unusable(ShapeDefect::Unreadable),
        );

        std::fs::set_permissions(&db_path, std::fs::Permissions::from_mode(0o644)).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
