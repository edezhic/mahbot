//! Periodic sweep of generated/uploads media no media-keeping session mentions, once a file's own
//! mtime is a day old: a fresh artifact is never touched, and an unreadable or future stamp keeps
//! the file.

use crate::db::params;
use crate::tools::shell::is_live_spill_name;
use anyhow::Result;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

/// Per-tick scan budget (bytes of session content) for the media-keeping scan.
const MEDIA_SCAN_BUDGET_BYTES: usize = 10 * 1024 * 1024;
/// Age floor for a media deletion: only a file whose OWN mtime is at least this old is a candidate.
/// A batch of intermediates (video frames, conversion passes) is named only partly in the chat, so
/// the rest must outlive the tick that produced them; personal `generated`/`uploads` hold fresh
/// media for a day as the accepted consequence.
const MEDIA_MIN_AGE: Duration = Duration::from_hours(24);
const MEDIA_VIDEO_EXTS: &[&str] = &[".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"];
/// The top-level trees of a user's personal folder the sweep deletes from.
pub(crate) use crate::users::SWEPT_MEDIA_DIRS;
/// Per-user keep-scan cursor (in-memory; a restart resets it). A tokio Mutex: the guard is held
/// across awaits (DB + fs), so the cleanup-loop future must stay `Send`.
static MEDIA_CURSORS: tokio::sync::Mutex<Option<HashMap<String, MediaCursor>>> =
    tokio::sync::Mutex::const_new(None);

#[derive(Default)]
struct MediaCursor {
    /// Agent id → `session_metadata.last_activity` at scan time, keyed by content VERSION rather
    /// than index or bare id: a session whose content grew must be re-scanned before the deletion
    /// pass, since deleting against a stale keep-set is the unsafe direction.
    scanned: HashMap<String, String>,
    /// Agent id → stripped content contribution. REPLACED on re-scan, never re-appended: an active
    /// session would otherwise duplicate its whole history into the keep-set each tick.
    session_content: HashMap<String, String>,
    content: String,
    /// Set when the accumulated content hit the hard cap: the set is incomplete, so the sweep is
    /// disabled.
    overflowed: bool,
}

#[cfg(test)]
async fn reset_media_cursors() {
    if let Some(map) = MEDIA_CURSORS.lock().await.as_mut() {
        map.clear();
    }
}

/// Remove every raw `data:` URI blob from session content, leaving nothing behind. Unlike
/// [`crate::util::strip_data_uris`], which replaces `[IMAGE:...]` markers with a byte-count note,
/// this drops the payload entirely so it cannot spoof filename matching.
fn strip_data_uri_payloads(content: &str) -> String {
    static RE: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"data:[A-Za-z0-9+/=:;,._-]+").expect("data URI regex compiles")
    });
    RE.replace_all(content, "").into_owned()
}

/// Recursively enumerate REGULAR files under `dir` (missing dir → empty). Entry-level symlinks are
/// skipped ENTIRELY: a symlinked directory planted inside generated/uploads must not be traversed,
/// or the deletion pass would collect real files OUTSIDE the userspace root. A top-level
/// generated/uploads dir that is itself a symlink is guarded by the caller (`read_dir` would
/// resolve it). Runs on the blocking pool — the sweep runs on the async runtime.
async fn list_files(dir: &Path) -> Vec<PathBuf> {
    let dir = dir.to_path_buf();
    tokio::task::spawn_blocking(move || {
        fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
            let Ok(rd) = std::fs::read_dir(dir) else {
                return;
            };
            for entry in rd.flatten() {
                // `DirEntry::file_type` does NOT follow symlinks.
                let Ok(ft) = entry.file_type() else {
                    continue;
                };
                let path = entry.path();
                if ft.is_dir() {
                    walk(&path, out);
                } else if ft.is_file() {
                    out.push(path);
                }
            }
        }
        let mut out = Vec::new();
        walk(&dir, &mut out);
        out
    })
    .await
    .unwrap_or_default()
}

/// Media-keeping sessions for a user: the `session_metadata` rows (agent id + `last_activity`,
/// most-recent-first) whose role can generate or upload media into the user's own folder —
/// `assistant` and `custom` — a custom role in the owner's personal folder writes into that
/// folder's `generated`/`uploads` tree, so its sessions keep those files alive too. A DB error is
/// returned, NOT swallowed as empty (an empty keep-set would satisfy full coverage and delete every
/// file), and a row that fails to decode fails the whole read for the same reason.
async fn media_keeping_session_ids(user_name: &str) -> anyhow::Result<Vec<(String, String)>> {
    crate::session::store()
        .conn
        .query_map_strict(
            "SELECT agent_id, last_activity FROM session_metadata \
             WHERE role IN ('assistant', 'custom') AND user_name = ?1 ORDER BY last_activity DESC",
            params![user_name],
            |r| Ok::<_, ::turso::Error>((r.get::<String>(0)?, r.get::<String>(1)?)),
        )
        .await
}

/// One media-keeping session's message content. A read failure must not masquerade as an empty
/// session — nor may a silently dropped bad row: the session still counts as scanned, so coverage
/// would complete without its mentions and its files would be deleted.
async fn media_keeping_session_content(agent_id: &str) -> anyhow::Result<String> {
    let contents = crate::session::store()
        .conn
        .query_map_strict(
            "SELECT content FROM sessions WHERE agent_id = ?1 ORDER BY id ASC",
            params![agent_id],
            |r| r.get::<String>(0),
        )
        .await?;
    Ok(contents.join("\n"))
}

pub async fn sweep_media() -> Result<u64> {
    sweep_media_at(&crate::users::userspaces_root()).await
}

pub(crate) async fn sweep_media_at(userspaces_root: &Path) -> Result<u64> {
    sweep_media_at_budgeted(userspaces_root, MEDIA_SCAN_BUDGET_BYTES).await
}

/// Budgeted variant — tests inject a tiny per-tick budget to drive the scan cursor.
async fn sweep_media_at_budgeted(userspaces_root: &Path, budget_bytes: usize) -> Result<u64> {
    let mut deleted = 0u64;
    let mut budget = budget_bytes;
    let mut guard = MEDIA_CURSORS.lock().await;
    let cursor_map = guard.get_or_insert_with(HashMap::new);
    let Ok(mut user_dirs) = tokio::fs::read_dir(userspaces_root).await else {
        return Ok(0);
    };
    // Prune cursors of users whose userspace dir vanished.
    let mut seen_users: HashSet<String> = HashSet::new();
    let mut complete_pass = true;
    loop {
        let user_entry = match user_dirs.next_entry().await {
            Ok(Some(e)) => e,
            Ok(None) => break,
            // A single entry-read failure (OS temp race) must not fail the whole sweep.
            Err(e) => {
                complete_pass = false;
                tracing::warn!(error = %e, "Media sweep: read_dir entry failed — skipping");
                continue;
            }
        };
        let user_path = user_entry.path();
        let Ok(file_type) = user_entry.file_type().await else {
            // Transient stat error — this user was never scanned.
            complete_pass = false;
            continue;
        };
        if !file_type.is_dir() {
            continue;
        }
        let Some(user_name) = user_path
            .file_name()
            .and_then(|n| n.to_str())
            .map(std::string::ToString::to_string)
        else {
            // Unrepresentable dir name — never scanned, so never swept.
            complete_pass = false;
            continue;
        };
        seen_users.insert(user_name.clone());
        // No overflowed early-skip here: `sweep_user_media` must run so the session-deletion reset
        // (a /clear re-enables an overflowed user) can fire, and it checks overflow after that.
        if budget == 0 {
            complete_pass = false;
            break; // budget exhausted — continue on the next tick
        }
        deleted += sweep_user_media(&user_name, &user_path, &mut budget, cursor_map).await;
    }
    if complete_pass {
        cursor_map.retain(|u, _| seen_users.contains(u));
    }
    Ok(deleted)
}

async fn sweep_user_media(
    user_name: &str,
    user_path: &Path,
    budget: &mut usize,
    cursors: &mut HashMap<String, MediaCursor>,
) -> u64 {
    let cursor = cursors.entry(user_name.to_string()).or_default();
    // Fail-open on DB trouble: a transient read failure must not stop the sweep.
    let Ok(session_ids) = media_keeping_session_ids(user_name).await else {
        tracing::warn!(user = %user_name, "Media sweep: session query failed — user skipped for this tick");
        return 0;
    };
    // A DELETED session (e.g. /clear) invalidates the accumulated keep-set: its mentions would
    // otherwise keep files forever. Reset the cursor so the remaining base is re-scanned from
    // scratch (reorders/additions never reset), and reset the overflowed flag too, so /clear
    // re-enables an overflowed user's sweep.
    let ids_now: HashSet<&str> = session_ids.iter().map(|(id, _)| id.as_str()).collect();
    if cursor
        .scanned
        .keys()
        .any(|id| !ids_now.contains(id.as_str()))
    {
        cursor.scanned.clear();
        cursor.session_content.clear();
        cursor.content.clear();
        cursor.overflowed = false;
    }
    // No assistant sessions → nothing was ever scanned → delete nothing.
    if session_ids.is_empty() {
        tracing::debug!(user = %user_name, "Media sweep: no media-keeping sessions — files kept");
        return 0;
    }
    // Overflowed keep-set (incomplete evidence): the safe direction is to delete nothing.
    if cursor.overflowed {
        return 0;
    }

    // Scan phase: advance through the session base within the tick budget. An unchanged session is
    // skipped without a DB re-read; `total` tracks the keep-set size incrementally, since
    // `cursor.content.len()` is stale until the rebuild below.
    let mut total = cursor.content.len();
    let mut changed = false;
    for (id, activity) in &session_ids {
        if cursor
            .scanned
            .get(id)
            .is_some_and(|saved| saved == activity)
        {
            continue;
        }
        if *budget == 0 {
            break;
        }
        let Ok(content) = media_keeping_session_content(id).await else {
            tracing::warn!(user = %user_name, "Media sweep: session read failed — user skipped for this tick");
            return 0;
        };
        *budget = budget.saturating_sub(content.len());
        let stripped = strip_data_uri_payloads(&content);
        // REPLACE this session's prior contribution (a grown session re-scans fully).
        let prior = cursor.session_content.get(id).map_or(0, String::len);
        let new_total = total - prior + stripped.len();
        if new_total > MEDIA_SCAN_BUDGET_BYTES * 4 {
            // Hard cap on the accumulated keep-set: the set is now incomplete, so mark overflowed
            // and disable this user's sweep (dropping old content could delete mentioned files).
            // Record the overflowing session in `scanned` too, so a later /clear of it triggers the
            // deletion-reset that clears the flag.
            cursor.overflowed = true;
            cursor.scanned.insert(id.clone(), activity.clone());
            break;
        }
        total = new_total;
        cursor.session_content.insert(id.clone(), stripped);
        cursor.scanned.insert(id.clone(), activity.clone());
        changed = true;
    }
    // Rebuild the keep-set ONCE after the scan loop.
    if changed {
        cursor.content = cursor
            .session_content
            .values()
            .cloned()
            .collect::<Vec<_>>()
            .join("\n");
    }
    // Full coverage only when EVERY session's stored activity matches the current one — a session
    // whose content grew but was not re-scanned leaves this false, so the deletion pass never runs
    // against a stale keep-set. Derived, never stored: a persisted flag would let a later
    // early-skip path delete on a stale keep-set.
    let covered = session_ids
        .iter()
        .all(|(id, activity)| cursor.scanned.get(id) == Some(activity));

    if !covered || cursor.overflowed {
        return 0;
    }
    sweep_unmentioned_files(user_path, &cursor.content).await
}

/// The deletion phase of a covered user's sweep: remove every unmentioned, old enough file.
async fn sweep_unmentioned_files(user_path: &Path, content: &str) -> u64 {
    // Basename uniqueness across this user's generated+uploads union.
    let mut base_counts: HashMap<String, usize> = HashMap::new();
    let mut files: Vec<PathBuf> = Vec::new();
    for dir in SWEPT_MEDIA_DIRS {
        let d = user_path.join(dir);
        // `symlink_metadata` (no-follow): a top-level generated/uploads symlink must not be walked.
        // `read_dir` would resolve it, and the per-entry no-follow in `list_files` cannot catch it.
        let Ok(md) = tokio::fs::symlink_metadata(&d).await else {
            continue;
        };
        if md.file_type().is_symlink() {
            continue;
        }
        for f in list_files(&d).await {
            if let Some(b) = f.file_name().and_then(|n| n.to_str()) {
                *base_counts.entry(b.to_string()).or_default() += 1;
            }
            files.push(f);
        }
    }
    // Lowercase the keep-set ONCE — the video case-insensitive match shares it.
    let content_lower = content.to_ascii_lowercase();
    // One clock read for the pass; the age floor is checked per file.
    let now = SystemTime::now();
    let mut deleted = 0u64;
    for f in files {
        if !past_age_floor(&f, now).await {
            continue;
        }
        if is_kept(&f, content, &content_lower, &base_counts) {
            continue;
        }
        // A live run's file is named in no stored session yet: ask at the last moment.
        if f.file_name().is_some_and(is_live_spill_name) {
            continue;
        }
        match tokio::fs::remove_file(&f).await {
            Ok(()) => deleted += 1,
            Err(e) => {
                tracing::warn!(file = %f.display(), error = %e, "Media sweep: delete failed");
            }
        }
    }
    deleted
}

/// Is `file` at least [`MEDIA_MIN_AGE`] old by its OWN mtime? An unreadable or future stamp keeps
/// the file.
async fn past_age_floor(file: &Path, now: SystemTime) -> bool {
    tokio::fs::symlink_metadata(file)
        .await
        .ok()
        .and_then(|md| md.modified().ok())
        .and_then(|modified| now.duration_since(modified).ok())
        .is_some_and(|age| age >= MEDIA_MIN_AGE)
}

/// Keep-detection for one file: mentioned by basename when that basename is unique in the user's
/// generated+uploads union. An AMBIGUOUS basename is KEPT — a bare-basename mention cannot be
/// attributed to one duplicate, so deleting either could destroy a mentioned file. Video extensions
/// match case-insensitively. Absolute-path mentions need no separate check: any path mention
/// contains the basename.
fn is_kept(
    file: &Path,
    content: &str,
    content_lower: &str,
    base_counts: &HashMap<String, usize>,
) -> bool {
    let Some(base) = file.file_name().and_then(|n| n.to_str()) else {
        return true; // unrepresentable name — keep (safe)
    };
    if base_counts.get(base) != Some(&1) {
        return true; // ambiguous basename — keep (over-keep is the safe direction)
    }
    if content.contains(base) {
        return true;
    }
    let lower_base = base.to_ascii_lowercase();
    MEDIA_VIDEO_EXTS.iter().any(|e| lower_base.ends_with(e)) && content_lower.contains(&lower_base)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::SystemTime;

    #[test]
    fn strip_data_uri_payloads_drops_raw_blobs() {
        let content = "kept [IMAGE:data:image/png;base64,AAAA] and data:audio/wav;base64,BBBB tail";
        assert_eq!(strip_data_uri_payloads(content), "kept [IMAGE:] and  tail");
        assert_eq!(strip_data_uri_payloads("plain"), "plain");
    }

    async fn init_stores() {
        crate::util::test::init_management_test_stores().await;
    }

    async fn media_fixture(user: &str) -> tempfile::TempDir {
        init_stores().await;
        let userspaces = tempfile::tempdir().unwrap();
        for sub in ["generated", "uploads"] {
            tokio::fs::create_dir_all(userspaces.path().join(user).join(sub))
                .await
                .unwrap();
        }
        userspaces
    }

    fn set_mtime(path: &Path, when: SystemTime) {
        std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .unwrap()
            .set_modified(when)
            .unwrap();
    }

    fn backdate(path: &Path) {
        set_mtime(
            path,
            SystemTime::now() - MEDIA_MIN_AGE - Duration::from_mins(1),
        );
    }

    async fn write_gen_files(userspaces: &Path, user: &str, names: &[&str]) -> Vec<PathBuf> {
        let gdir = userspaces.join(user).join("generated");
        let mut out = Vec::with_capacity(names.len());
        for n in names {
            let p = gdir.join(n);
            tokio::fs::write(&p, "x").await.unwrap();
            backdate(&p);
            out.push(p);
        }
        out
    }

    #[tokio::test]
    #[serial_test::serial(media_sweep)] // shared MEDIA_CURSORS static + session store
    async fn sweep_media_keeps_mentioned_and_removes_unmentioned_after_full_scan() {
        let userspaces = media_fixture("alice").await;
        let up = userspaces.path().join("alice").join("uploads");
        let files =
            write_gen_files(userspaces.path(), "alice", &["image_1.png", "image_2.png"]).await;
        let mentioned = &files[0];
        let orphan = &files[1];
        let upload_orphan = up.join("photo_1.jpg");
        tokio::fs::write(&upload_orphan, "x").await.unwrap();
        backdate(&upload_orphan);

        let session = format!("[IMAGE:{}]", mentioned.canonicalize().unwrap().display());
        insert_assistant_session("assistant_a", "alice", &session).await;

        reset_media_cursors().await;
        let n = sweep_media_at(userspaces.path()).await.unwrap();
        assert_eq!(n, 2, "both unmentioned files deleted");
        assert!(mentioned.exists(), "mentioned file kept");
        assert!(!orphan.exists());
        assert!(!upload_orphan.exists());

        tokio::fs::write(&orphan, "x").await.unwrap();
        backdate(orphan);
        let image3 = files[0].parent().unwrap().join("image_3.png");
        tokio::fs::write(&image3, "x").await.unwrap();
        backdate(&image3);
        let conn = &crate::session::store().conn;
        let now = crate::db::now();
        conn.execute(
            "INSERT INTO sessions (agent_id, role, content, created_at) \
             VALUES ('assistant_a', 'assistant', ?1, ?2)",
            params![
                format!("[IMAGE:{}]", orphan.canonicalize().unwrap().display()),
                now
            ],
        )
        .await
        .unwrap();
        reset_media_cursors().await;
        let n = sweep_media_at(userspaces.path()).await.unwrap();
        assert_eq!(n, 1, "only the unmentioned image_3 deleted");
        assert!(orphan.exists(), "now-mentioned orphan kept");
    }
    async fn insert_assistant_session(agent_id: &str, user: &str, content: &str) {
        let conn = &crate::session::store().conn;
        let now = crate::db::now();
        conn.execute(
            "INSERT INTO session_metadata (agent_id, last_activity, user_name, workspace_name, role) \
             VALUES (?1, ?2, ?3, ?4, 'assistant')",
            params![
                agent_id,
                now.clone(),
                user,
                crate::users::personal_workspace_name(user)
            ],
        )
        .await
        .unwrap();
        conn.execute(
            "INSERT INTO sessions (agent_id, role, content, created_at) \
             VALUES (?1, 'assistant', ?2, ?3)",
            params![agent_id, content, now],
        )
        .await
        .unwrap();
    }
    #[tokio::test]
    #[serial_test::serial(media_sweep)] // shared MEDIA_CURSORS static + session store
    async fn sweep_media_gates_deletion_on_full_coverage() {
        let userspaces = media_fixture("gates").await;
        let files = write_gen_files(
            userspaces.path(),
            "gates",
            &["f_a.png", "f_b.png", "f_c.png"],
        )
        .await;
        insert_assistant_session(
            "assistant_g1",
            "gates",
            &format!("[IMAGE:{}]", files[0].canonicalize().unwrap().display()),
        )
        .await;
        insert_assistant_session(
            "assistant_g2",
            "gates",
            &format!("[IMAGE:{}]", files[1].canonicalize().unwrap().display()),
        )
        .await;
        reset_media_cursors().await;

        let n = sweep_media_at_budgeted(userspaces.path(), 1).await.unwrap();
        assert_eq!(n, 0, "no deletion before full coverage");
        assert!(files[2].exists());

        let n = sweep_media_at_budgeted(userspaces.path(), 1).await.unwrap();
        assert_eq!(n, 1, "unmentioned f_c deleted after full coverage");
        assert!(files[0].exists());
        assert!(files[1].exists());
        assert!(!files[2].exists());
    }

    #[tokio::test]
    #[serial_test::serial(media_sweep)] // shared MEDIA_CURSORS static + session store
    async fn sweep_media_keep_set_is_per_user() {
        let userspaces = media_fixture("pualice").await;
        let alice_files = write_gen_files(
            userspaces.path(),
            "pualice",
            &["alice_1.png", "alice_2.png"],
        )
        .await;
        let bgen = userspaces.path().join("pubob").join("generated");
        tokio::fs::create_dir_all(&bgen).await.unwrap();
        let bf = bgen.join("bob_pic.png");
        tokio::fs::write(&bf, "x").await.unwrap();
        backdate(&bf);
        insert_assistant_session(
            "assistant_iso1",
            "pualice",
            "a log line with no file mentions",
        )
        .await;
        insert_assistant_session(
            "assistant_iso2",
            "pubob",
            &format!(
                "[IMAGE:{}]",
                alice_files[0].canonicalize().unwrap().display()
            ),
        )
        .await;
        insert_assistant_session(
            "assistant_iso3",
            "pubob",
            &format!("[IMAGE:{}]", bf.canonicalize().unwrap().display()),
        )
        .await;
        reset_media_cursors().await;
        let n = sweep_media_at(userspaces.path()).await.unwrap();
        assert_eq!(
            n, 2,
            "alice's files deleted — bob's mention is out of zone; bob's own kept"
        );
        assert!(!alice_files[0].exists());
        assert!(!alice_files[1].exists());
        assert!(bf.exists(), "bob's mentioned file kept");
    }

    #[tokio::test]
    #[serial_test::serial(media_sweep)] // shared MEDIA_CURSORS static + session store
    async fn sweep_media_rescans_grown_session_before_deleting() {
        let userspaces = media_fixture("grow").await;
        let files = write_gen_files(
            userspaces.path(),
            "grow",
            &["f_a.png", "f_b.png", "f_c.png"],
        )
        .await;
        insert_assistant_session(
            "assistant_grow1",
            "grow",
            &format!("[IMAGE:{}]", files[0].canonicalize().unwrap().display()),
        )
        .await;
        insert_assistant_session(
            "assistant_grow2",
            "grow",
            &format!("[IMAGE:{}]", files[1].canonicalize().unwrap().display()),
        )
        .await;
        let conn = &crate::session::store().conn;
        conn.execute(
            "UPDATE session_metadata SET last_activity = ?1 WHERE agent_id = 'assistant_grow1'",
            params![(chrono::Utc::now() - chrono::Duration::hours(1)).to_rfc3339()],
        )
        .await
        .unwrap();
        reset_media_cursors().await;

        assert_eq!(
            sweep_media_at_budgeted(userspaces.path(), 1).await.unwrap(),
            0,
            "no deletion before full coverage"
        );
        assert!(files[2].exists());

        // grow2's content GROWS after it was scanned: a new version must be re-scanned.
        conn.execute(
            "INSERT INTO sessions (agent_id, role, content, created_at) \
             VALUES ('assistant_grow2', 'assistant', ?1, ?2)",
            params![
                format!("[IMAGE:{}]", files[2].canonicalize().unwrap().display()),
                crate::db::now()
            ],
        )
        .await
        .unwrap();
        conn.execute(
            "UPDATE session_metadata SET last_activity = ?1 WHERE agent_id = 'assistant_grow2'",
            params![crate::db::now()],
        )
        .await
        .unwrap();

        // Tick 2 (budget 1 byte): grow2 (changed activity) is re-scanned first.
        assert_eq!(
            sweep_media_at_budgeted(userspaces.path(), 1).await.unwrap(),
            0
        );
        assert!(
            files[2].exists(),
            "mention in the grown session not yet scanned"
        );
        // Re-scan REPLACES the session's prior contribution, never appends to it.
        let cursors = MEDIA_CURSORS.lock().await;
        let c = cursors
            .as_ref()
            .expect("cursor map initialized")
            .get("grow")
            .expect("grow cursor");
        let fb_mention = format!("[IMAGE:{}]", files[1].canonicalize().unwrap().display());
        assert_eq!(
            c.content.matches(&fb_mention).count(),
            1,
            "re-scan replaced, not re-appended"
        );
        drop(cursors);
        assert_eq!(
            sweep_media_at_budgeted(userspaces.path(), 1).await.unwrap(),
            0,
            "all three files mentioned — nothing to delete"
        );
        assert!(files[0].exists());
        assert!(files[1].exists());
        assert!(
            files[2].exists(),
            "file mentioned in the grown session kept"
        );
    }

    #[tokio::test]
    #[serial_test::serial(media_sweep)] // shared MEDIA_CURSORS static + session store
    async fn sweep_media_basename_unique_across_dirs() {
        let userspaces = media_fixture("base").await;
        let up = userspaces.path().join("base").join("uploads");
        tokio::fs::create_dir_all(&up).await.unwrap();
        let g = userspaces
            .path()
            .join("base")
            .join("generated")
            .join("pic.png");
        let u = up.join("pic.png");
        tokio::fs::write(&g, "x").await.unwrap();
        tokio::fs::write(&u, "x").await.unwrap();
        backdate(&g);
        backdate(&u);
        // A bare basename mention is ambiguous (duplicate across the union), so both are kept.
        insert_assistant_session("assistant_b1", "base", "here is pic.png").await;
        reset_media_cursors().await;
        let n = sweep_media_at(userspaces.path()).await.unwrap();
        assert_eq!(n, 0, "ambiguous basename keeps both files");
        assert!(g.exists());
        assert!(u.exists());

        insert_assistant_session(
            "assistant_b2",
            "base",
            &format!("[IMAGE:{}]", u.canonicalize().unwrap().display()),
        )
        .await;
        reset_media_cursors().await;
        let n = sweep_media_at(userspaces.path()).await.unwrap();
        assert_eq!(
            n, 0,
            "ambiguous duplicate kept even when only one is mentioned"
        );
        assert!(g.exists());
        assert!(u.exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    #[serial_test::serial(media_sweep)] // shared MEDIA_CURSORS static + session store
    async fn sweep_media_does_not_follow_symlinks() {
        use std::os::unix::fs::symlink;
        let userspaces = media_fixture("sym").await;
        // A symlinked directory INSIDE generated/ pointing OUTSIDE the userspace root: traversal
        // must not follow it, or the deletion pass would collect real files outside the root,
        // violating "never delete a file whose mention was not scanned". The symlink itself is
        // never a deletion candidate (skipped by the no-follow walk). The victim is backdated: a
        // fresh one would be spared by the age floor, hiding a follow-walk.
        let outside = tempfile::tempdir().unwrap();
        let victim = outside.path().join("victim.png");
        tokio::fs::write(&victim, "x").await.unwrap();
        backdate(&victim);
        let link = userspaces
            .path()
            .join("sym")
            .join("generated")
            .join("linked");
        symlink(outside.path(), &link).unwrap();
        let files = write_gen_files(userspaces.path(), "sym", &["kept.png", "orphan.png"]).await;
        insert_assistant_session(
            "assistant_sym",
            "sym",
            &format!("[IMAGE:{}]", files[0].canonicalize().unwrap().display()),
        )
        .await;
        reset_media_cursors().await;
        let n = sweep_media_at(userspaces.path()).await.unwrap();
        assert_eq!(n, 1, "orphan deleted; symlink and outside victim untouched");
        assert!(files[0].exists(), "mentioned file kept");
        assert!(!files[1].exists(), "unmentioned file deleted");
        assert!(victim.exists(), "file outside the userspace root untouched");
        assert!(link.exists(), "symlink itself kept");
    }

    #[cfg(unix)]
    #[tokio::test]
    #[serial_test::serial(media_sweep)] // shared MEDIA_CURSORS static + session store
    async fn sweep_media_skips_top_level_symlinked_dir() {
        use std::os::unix::fs::symlink;
        let userspaces = media_fixture("topsym").await;
        // The generated/ dir ITSELF is a symlink to an outside root: never walked.
        let outside = tempfile::tempdir().unwrap();
        let victim = outside.path().join("victim.png");
        tokio::fs::write(&victim, "x").await.unwrap();
        backdate(&victim);
        let gen_dir = userspaces.path().join("topsym").join("generated");
        tokio::fs::remove_dir_all(&gen_dir).await.unwrap();
        symlink(outside.path(), &gen_dir).unwrap();
        let up = userspaces.path().join("topsym").join("uploads");
        let kept = up.join("kept.png");
        let orphan = up.join("orphan.png");
        tokio::fs::write(&kept, "x").await.unwrap();
        tokio::fs::write(&orphan, "x").await.unwrap();
        backdate(&kept);
        backdate(&orphan);
        insert_assistant_session(
            "assistant_topsym",
            "topsym",
            &format!("[IMAGE:{}]", kept.canonicalize().unwrap().display()),
        )
        .await;
        reset_media_cursors().await;
        let n = sweep_media_at(userspaces.path()).await.unwrap();
        assert_eq!(n, 1, "orphan deleted; symlinked generated tree untouched");
        assert!(kept.exists(), "mentioned uploads file kept");
        assert!(!orphan.exists(), "unmentioned uploads file deleted");
        assert!(
            victim.exists(),
            "file behind the top-level symlink untouched"
        );
        assert!(gen_dir.exists(), "top-level symlink itself kept");
    }
}
