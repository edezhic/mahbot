//! The recursive walk of regular files under a personal workspace's `notes/` folder (and a
//! workspace's plans folder), shared by the session-start listings and the nightly memory-inventory
//! trigger.

use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use ignore::WalkBuilder;

/// Most note paths the session-start listing renders before collapsing the rest into one line.
pub(crate) const MAX_LISTED_NOTES: usize = 20;

/// Notes above this many files make the nightly memory-inventory reminder due.
pub(crate) const NOTES_TIDY_TRIGGER_FILES: usize = 10;

pub(crate) fn tidy_due(count: usize) -> bool {
    count > NOTES_TIDY_TRIGGER_FILES
}

struct NoteFile {
    path: String,
    modified: SystemTime,
    date: String,
}

/// `time` as a local `YYYY-MM-DD` date, or `None` when chrono cannot represent it.
fn local_date(time: SystemTime) -> Option<String> {
    let (secs, nanos) = match time.duration_since(UNIX_EPOCH) {
        Ok(d) => (i64::try_from(d.as_secs()).ok()?, d.subsec_nanos()),
        Err(e) => {
            let d = e.duration();
            let secs = i64::try_from(d.as_secs()).ok()?;
            if d.subsec_nanos() == 0 {
                (secs.checked_neg()?, 0)
            } else {
                (
                    secs.checked_neg()?.checked_sub(1)?,
                    1_000_000_000 - d.subsec_nanos(),
                )
            }
        }
    };
    chrono::DateTime::<chrono::Utc>::from_timestamp(secs, nanos).map(|dt| {
        dt.with_timezone(&chrono::Local)
            .format("%Y-%m-%d")
            .to_string()
    })
}

/// Walk `folder` recursively for regular files, newest first (ties by path). Paths are rendered
/// relative to `base`. A missing, non-directory or symlinked folder yields nothing; hidden files
/// count, directory symlinks are not followed, and file symlinks are counted through their
/// target's metadata.
fn walk_under(base: &Path, folder: &Path) -> Vec<NoteFile> {
    if !std::fs::symlink_metadata(folder).is_ok_and(|m| m.is_dir()) {
        return Vec::new();
    }
    let mut files = Vec::new();
    for result in WalkBuilder::new(folder)
        .standard_filters(false)
        .follow_links(false)
        .build()
    {
        let Ok(entry) = result else {
            continue;
        };
        if entry.depth() == 0 {
            continue;
        }
        let path = entry.path();
        let Ok(rel) = path.strip_prefix(base) else {
            continue;
        };
        let Some(rel) = rel.to_str() else {
            continue;
        };
        let Ok(meta) = std::fs::metadata(path).or_else(|_| std::fs::symlink_metadata(path)) else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let Ok(modified) = meta.modified() else {
            continue;
        };
        let Some(date) = local_date(modified) else {
            continue;
        };
        files.push(NoteFile {
            path: rel.replace(std::path::MAIN_SEPARATOR, "/"),
            modified,
            date,
        });
    }
    files.sort_by(|a, b| {
        b.modified
            .cmp(&a.modified)
            .then_with(|| a.path.cmp(&b.path))
    });
    files
}

/// Walk `folder` itself, rendering paths relative to it.
fn walk(folder: &Path) -> Vec<NoteFile> {
    walk_under(folder, folder)
}

pub(crate) fn count(root: &Path) -> usize {
    walk_under(root, &root.join(crate::users::NOTES_DIR)).len()
}

/// Render a listing: at most [`MAX_LISTED_NOTES`] lines `- {path} — {YYYY-MM-DD}` (local date),
/// then one `…and N more` line when more exist.
fn render_listing(files: &[NoteFile]) -> Option<String> {
    if files.is_empty() {
        return None;
    }
    let total = files.len();
    let mut lines: Vec<String> = files
        .iter()
        .take(MAX_LISTED_NOTES)
        .map(|file| format!("- {} — {}", file.path, file.date))
        .collect();
    if total > MAX_LISTED_NOTES {
        lines.push(format!("…and {} more", total - MAX_LISTED_NOTES));
    }
    Some(lines.join("\n"))
}

/// Render `folder`'s files with paths relative to the folder itself.
pub(crate) fn listing_folder(folder: &Path) -> Option<String> {
    render_listing(&walk(folder))
}

/// Render the session-start `<personal-notes>` body: at most [`MAX_LISTED_NOTES`] lines
/// `- {path} — {YYYY-MM-DD}` (local date), then one `…and N more` line when more exist.
pub(crate) fn listing(root: &Path) -> Option<String> {
    render_listing(&walk_under(root, &root.join(crate::users::NOTES_DIR)))
}

#[cfg(test)]
mod tests {
    use std::fs::FileTimes;
    use std::time::{Duration, SystemTime};

    use chrono::TimeZone;

    use super::*;

    fn local_noon(year: i32, month: u32, day: u32) -> SystemTime {
        let naive = chrono::NaiveDate::from_ymd_opt(year, month, day)
            .unwrap()
            .and_hms_opt(12, 0, 0)
            .unwrap();
        chrono::Local
            .from_local_datetime(&naive)
            .single()
            .unwrap()
            .into()
    }

    fn write_at(root: &Path, rel: &str, modified: SystemTime) {
        let path = root.join(rel);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        let file = std::fs::File::create(&path).unwrap();
        file.set_times(FileTimes::new().set_modified(modified))
            .unwrap();
    }

    #[test]
    fn missing_and_empty_notes_folders_have_no_listing() {
        let root = tempfile::TempDir::new().unwrap();
        assert!(listing(root.path()).is_none());
        assert_eq!(count(root.path()), 0);

        std::fs::create_dir_all(root.path().join("notes")).unwrap();
        assert!(listing(root.path()).is_none());
        assert_eq!(count(root.path()), 0);
    }

    #[test]
    fn listing_is_newest_first_with_local_dates_and_path_tie_break() {
        let root = tempfile::TempDir::new().unwrap();
        let newest = local_noon(2026, 3, 10);
        let middle = local_noon(2026, 3, 9);
        let oldest = local_noon(2026, 3, 8);
        write_at(root.path(), "notes/oldest.md", oldest);
        write_at(root.path(), "notes/sub/nested.md", newest);
        write_at(root.path(), "notes/middle.md", middle);
        write_at(root.path(), "notes/b.md", local_noon(2026, 3, 7));
        write_at(root.path(), "notes/a.md", local_noon(2026, 3, 7));

        let rendered = listing(root.path()).unwrap();
        assert_eq!(
            rendered,
            "- notes/sub/nested.md — 2026-03-10\n\
             - notes/middle.md — 2026-03-09\n\
             - notes/oldest.md — 2026-03-08\n\
             - notes/a.md — 2026-03-07\n\
             - notes/b.md — 2026-03-07"
        );
    }

    #[test]
    fn listing_caps_at_twenty_and_says_how_many_more() {
        let root = tempfile::TempDir::new().unwrap();
        let base = local_noon(2026, 1, 1);
        for i in 0..23 {
            let modified = base + Duration::from_secs(i * 60);
            write_at(root.path(), &format!("notes/note-{i:02}.md"), modified);
        }
        let rendered = listing(root.path()).unwrap();
        let lines: Vec<&str> = rendered.lines().collect();
        assert_eq!(lines.len(), 21);
        assert_eq!(lines[0], "- notes/note-22.md — 2026-01-01");
        assert_eq!(lines[19], "- notes/note-03.md — 2026-01-01");
        assert_eq!(lines[20], "…and 3 more");
        assert!(!rendered.contains("note-02.md"));
        assert_eq!(count(root.path()), 23);
    }

    #[test]
    fn hidden_files_are_listed_and_counted() {
        let root = tempfile::TempDir::new().unwrap();
        write_at(root.path(), "notes/.hidden.md", local_noon(2026, 2, 2));
        let rendered = listing(root.path()).unwrap();
        assert_eq!(rendered, "- notes/.hidden.md — 2026-02-02");
        assert_eq!(count(root.path()), 1);
    }

    #[cfg(unix)]
    #[test]
    fn directory_symlinks_are_neither_listed_nor_descended() {
        let root = tempfile::TempDir::new().unwrap();
        write_at(root.path(), "notes/real.md", local_noon(2026, 2, 2));
        let outside = root.path().join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        write_at(root.path(), "outside/secret.md", local_noon(2026, 2, 3));
        std::os::unix::fs::symlink(&outside, root.path().join("notes/linked")).unwrap();
        let rendered = listing(root.path()).unwrap();
        assert!(rendered.contains("notes/real.md"), "{rendered}");
        assert!(!rendered.contains("secret.md"), "{rendered}");
        assert!(!rendered.contains("linked"), "{rendered}");
        assert_eq!(count(root.path()), 1);
    }

    #[test]
    fn listing_folder_renders_paths_relative_to_the_folder() {
        let root = tempfile::TempDir::new().unwrap();
        write_at(root.path(), "plans/feature.md", local_noon(2026, 4, 1));
        write_at(root.path(), "plans/sub/notes.md", local_noon(2026, 4, 2));
        let rendered = listing_folder(&root.path().join("plans")).unwrap();
        assert_eq!(
            rendered,
            "- sub/notes.md — 2026-04-02\n- feature.md — 2026-04-01"
        );
    }

    #[test]
    fn tidy_due_boundary() {
        assert!(!tidy_due(0));
        assert!(!tidy_due(10));
        assert!(tidy_due(11));
    }
}
