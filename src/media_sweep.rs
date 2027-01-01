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
    /// Conversation id → `conversations.activity_at` at scan time, keyed by content VERSION rather
    /// than index or bare id: a session whose content grew must be re-scanned before the deletion
    /// pass, since deleting against a stale keep-set is the unsafe direction.
    scanned: HashMap<String, String>,
    /// Agent id → stripped content contribution. REPLACED on re-scan, never re-appended: an active
    /// session would otherwise duplicate its whole history into the keep-set each tick.
    session_content: HashMap<String, String>,
    /// Agent id → transcript row count at scan time: an overflowed keep-set is re-enabled only when
    /// a transcript shrank (`/clear` empties it), never when it grew.
    counts: HashMap<String, i64>,
    content: String,
    /// Set when the accumulated content hit the hard cap: the set is incomplete, so the sweep is
    /// disabled.
    overflowed: bool,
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

/// Recursively enumerate REGULAR files and directories under `dir` (missing dir → empty).
/// Entry-level symlinks are skipped ENTIRELY: a symlinked directory planted inside generated/uploads
/// must not be traversed, or the deletion pass would collect real files OUTSIDE the userspace root.
/// A top-level generated/uploads dir that is itself a symlink is guarded by the caller (`read_dir`
/// would resolve it). Runs on the blocking pool — the sweep runs on the async runtime.
#[derive(Default)]
struct Walked {
    files: Vec<PathBuf>,
    dirs: Vec<PathBuf>,
}

async fn list_entries(dir: &Path) -> Walked {
    let dir = dir.to_path_buf();
    tokio::task::spawn_blocking(move || {
        fn walk(dir: &Path, files: &mut Vec<PathBuf>, dirs: &mut Vec<PathBuf>) {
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
                    dirs.push(path.clone());
                    walk(&path, files, dirs);
                } else if ft.is_file() {
                    files.push(path);
                }
            }
        }
        let mut files = Vec::new();
        let mut dirs = Vec::new();
        walk(&dir, &mut files, &mut dirs);
        Walked { files, dirs }
    })
    .await
    .unwrap_or_default()
}

/// Media-keeping conversations for a user, keyed by `activity_at`: the user's Assistant
/// (`kind='assistant' AND account=<user>`) and any conversation of a custom role
/// (`role IN (SELECT name FROM custom_roles)` — including `stage-slot` and `run`), which writes
/// into the owner's `generated`/`uploads` tree too. A DB error is returned, NOT swallowed as empty
/// (an empty keep-set would satisfy full coverage and delete every file).
/// Each media-keeping conversation of `user_name`: its id, `activity_at` and transcript row count.
async fn media_keeping_session_ids(user_name: &str) -> anyhow::Result<Vec<(String, String, i64)>> {
    crate::session::store()
        .conn
        .query_map_strict(
            "SELECT c.id, c.activity_at, COALESCE(m.message_count, 0) FROM conversations c \
             LEFT JOIN session_metadata m ON m.agent_id = c.id \
             WHERE c.account = ?1 \
               AND (c.kind = 'assistant' OR c.role IN (SELECT name FROM custom_roles)) \
             ORDER BY c.activity_at DESC",
            params![user_name],
            |r| {
                Ok::<_, ::turso::Error>((
                    r.get::<String>(0)?,
                    r.get::<String>(1)?,
                    r.get::<i64>(2)?,
                ))
            },
        )
        .await
}

/// One media-keeping session's message content: its transcript rows, plus — for the user's
/// Assistant conversation — every visible `messages` row's `text` and `work`. A read failure must
/// not masquerade as an empty session — nor may a silently dropped bad row: the session still
/// counts as scanned, so coverage would complete without its mentions and its files would be
/// deleted.
async fn media_keeping_session_content(agent_id: &str) -> anyhow::Result<String> {
    let conn = &crate::session::store().conn;
    let mut parts = conn
        .query_map_strict(
            "SELECT content FROM sessions WHERE agent_id = ?1 ORDER BY id ASC",
            params![agent_id],
            |r| r.get::<String>(0),
        )
        .await?;
    // Only the Assistant conversation holds the user's visible log; custom-role rows are not part
    // of it (their delivered answers land as rows to the user, covered here).
    let accounts = conn
        .query_map_strict(
            "SELECT account FROM conversations WHERE id = ?1 AND kind = 'assistant'",
            params![agent_id],
            |r| r.get::<String>(0),
        )
        .await?;
    if let Some(account) = accounts.first() {
        let rows = conn
            .query_map_strict(
                &format!(
                    "SELECT text || COALESCE(work, '') FROM messages WHERE {} ORDER BY id ASC",
                    crate::chat::visible_sql()
                ),
                params![crate::agent_messages::user_sender(account), agent_id],
                |r| r.get::<String>(0),
            )
            .await?;
        parts.extend(rows);
    }
    Ok(parts.join("\n"))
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
    // A DELETED conversation invalidates the accumulated keep-set: its mentions would otherwise
    // keep files forever. So does a transcript that SHRANK while the keep-set is overflowed:
    // `/clear` empties it, and without the reset an overflowed user's sweep would stay disabled
    // forever. A growing transcript (any turn moves `activity_at`) must not reset it — the scan
    // would restart and overflow again on every tick. Only the scanned entries are compared: an
    // overflowed cursor has not reached the sessions after the overflowing one, and a newly added
    // conversation never resets.
    let current: HashMap<&str, &str> = session_ids
        .iter()
        .map(|(id, activity, _)| (id.as_str(), activity.as_str()))
        .collect();
    let counts: HashMap<&str, i64> = session_ids
        .iter()
        .map(|(id, _, count)| (id.as_str(), *count))
        .collect();
    let removed = cursor
        .scanned
        .keys()
        .any(|id| !current.contains_key(id.as_str()));
    let shrunk = cursor.overflowed
        && cursor.scanned.keys().any(|id| {
            counts
                .get(id.as_str())
                .is_some_and(|now| *now < cursor.counts.get(id).copied().unwrap_or(0))
        });
    if removed || shrunk {
        cursor.scanned.clear();
        cursor.counts.clear();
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
    let mut rescanned = false;
    for (id, activity, count) in &session_ids {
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
            // shrink-reset that clears the flag.
            cursor.overflowed = true;
            cursor.scanned.insert(id.clone(), activity.clone());
            cursor.counts.insert(id.clone(), *count);
            break;
        }
        total = new_total;
        cursor.session_content.insert(id.clone(), stripped);
        cursor.scanned.insert(id.clone(), activity.clone());
        cursor.counts.insert(id.clone(), *count);
        rescanned = true;
    }
    // Rebuild the keep-set ONCE after the scan loop.
    if rescanned {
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
        .all(|(id, activity, _)| cursor.scanned.get(id) == Some(activity));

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
    // One clock read for the pass; the age floor is checked per file and directory.
    let now = SystemTime::now();
    let mut old_dirs: Vec<PathBuf> = Vec::new();
    for dir in SWEPT_MEDIA_DIRS {
        let d = user_path.join(dir);
        // `symlink_metadata` (no-follow): a top-level generated/uploads symlink must not be walked.
        // `read_dir` would resolve it, and the per-entry no-follow in `list_entries` cannot catch it.
        let Ok(md) = tokio::fs::symlink_metadata(&d).await else {
            continue;
        };
        if md.file_type().is_symlink() {
            continue;
        }
        let walked = list_entries(&d).await;
        // Old empty subfolders are collected before the file pass: deleting a file updates its
        // folder's mtime, so the folder's own age must be read from before that.
        for path in walked.dirs {
            if past_age_floor(&path, now).await {
                old_dirs.push(path);
            }
        }
        for f in walked.files {
            if let Some(b) = f.file_name().and_then(|n| n.to_str()) {
                *base_counts.entry(b.to_string()).or_default() += 1;
            }
            files.push(f);
        }
    }
    // Lowercase the keep-set ONCE — the video case-insensitive match shares it.
    let content_lower = content.to_ascii_lowercase();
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
    // Deepest first: a subfolder left empty by the deletion pass goes with its parent.
    for dir in old_dirs.into_iter().rev() {
        if is_empty_dir(&dir).await
            && let Err(e) = tokio::fs::remove_dir(&dir).await
        {
            tracing::debug!(dir = %dir.display(), error = %e, "Media sweep: folder delete failed");
        }
    }
    deleted
}

/// Whether `dir` currently holds no entries.
async fn is_empty_dir(dir: &Path) -> bool {
    let Ok(mut entries) = tokio::fs::read_dir(dir).await else {
        return false;
    };
    matches!(entries.next_entry().await, Ok(None))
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

    #[test]
    fn is_kept_uses_unique_basenames_and_case_insensitive_video_match() {
        let unique = HashMap::from([("pic.png".to_string(), 1usize)]);
        let pic = Path::new("/u/generated/pic.png");
        assert!(is_kept(pic, "here is pic.png", "here is pic.png", &unique));
        assert!(!is_kept(pic, "no mention", "no mention", &unique));

        let ambiguous = HashMap::from([("pic.png".to_string(), 2usize)]);
        assert!(
            is_kept(pic, "no mention", "no mention", &ambiguous),
            "an ambiguous basename is kept even when unmentioned"
        );

        let video_counts = HashMap::from([("clip.MP4".to_string(), 1usize)]);
        let video = Path::new("/u/generated/clip.MP4");
        assert!(
            is_kept(video, "see clip.mp4", "see clip.mp4", &video_counts),
            "video extensions match case-insensitively"
        );
        let image = Path::new("/u/generated/Pic.PNG");
        let image_counts = HashMap::from([("Pic.PNG".to_string(), 1usize)]);
        assert!(
            !is_kept(image, "see pic.png", "see pic.png", &image_counts),
            "a non-video basename stays case-sensitive"
        );
    }

    async fn init_stores() -> tokio::sync::MutexGuard<'static, ()> {
        crate::util::test::lock_and_init_test_stores().await
    }

    async fn reset_media_cursors() {
        MEDIA_CURSORS.lock().await.take();
    }

    async fn insert_session_content(agent_id: &str, content: &str) {
        let conn = &crate::session::store().conn;
        conn.execute(
            "INSERT INTO sessions (agent_id, role, content, created_at) \
             VALUES (?1, 'user', ?2, ?3)",
            params![agent_id.to_string(), content.to_string(), crate::db::now()],
        )
        .await
        .expect("insert session row");
        // Keep the transcript-derived message count in step, as `Session` does.
        let updated = conn
            .execute(
                "UPDATE session_metadata SET message_count = message_count + 1 WHERE agent_id = ?1",
                params![agent_id.to_string()],
            )
            .await
            .expect("bump message count");
        if updated == 0 {
            conn.execute(
                "INSERT INTO session_metadata (agent_id, last_activity, message_count) \
                 VALUES (?1, ?2, 1)",
                params![agent_id.to_string(), crate::db::now()],
            )
            .await
            .expect("insert session metadata");
        }
    }

    async fn assistant_conversation(user: &str) -> crate::conversations::Conversation {
        crate::conversations::create(
            &crate::conversations::NewConversation::new(crate::conversations::Kind::Assistant)
                .account(user),
        )
        .await
        .expect("assistant conversation")
    }

    async fn cleanup_conversations(ids: &[String]) {
        let conn = &crate::session::store().conn;
        for id in ids {
            let tx = conn.begin_tx().await.expect("begin cleanup tx");
            crate::conversations::delete_tx(&tx, id)
                .await
                .expect("delete conversation");
            tx.commit().await.expect("commit cleanup");
        }
    }

    #[tokio::test]
    #[serial_test::serial(media_sweep)]
    async fn media_keeping_session_ids_selects_assistant_and_custom_role_conversations() {
        let _guard = init_stores().await;
        let suffix = crate::generate_id();
        let user = format!("keep_user_{suffix}");
        let other = format!("keep_other_{suffix}");
        let role_name = format!("mediarole{suffix}");
        let conn = &crate::session::store().conn;
        conn.execute(
            "INSERT INTO custom_roles (name, prompt, tools, behavior) \
             VALUES (?1, 'p', '[]', 'one_off')",
            params![role_name.clone()],
        )
        .await
        .expect("insert custom role");
        let assistant = assistant_conversation(&user).await;
        let custom = crate::conversations::create(
            &crate::conversations::NewConversation::new(crate::conversations::Kind::Branch)
                .name(format!("keep_branch_{suffix}"))
                .account(&user)
                .role(&role_name),
        )
        .await
        .expect("custom-role conversation");
        let other_user = assistant_conversation(&other).await;
        let plain_branch = crate::conversations::create(
            &crate::conversations::NewConversation::new(crate::conversations::Kind::Branch)
                .name(format!("plain_branch_{suffix}"))
                .account(&user)
                .role("not_a_custom_role"),
        )
        .await
        .expect("plain branch conversation");

        insert_session_content(&assistant.id, "assistant mentions").await;
        insert_session_content(&assistant.id, "more").await;
        insert_session_content(&custom.id, "custom mentions").await;
        insert_session_content(&other_user.id, "other mentions").await;
        insert_session_content(&plain_branch.id, "plain mentions").await;

        let rows = media_keeping_session_ids(&user)
            .await
            .expect("keep set query");
        let ids: HashSet<&str> = rows.iter().map(|(id, _, _)| id.as_str()).collect();
        assert!(ids.contains(assistant.id.as_str()));
        assert!(ids.contains(custom.id.as_str()));
        assert!(!ids.contains(other_user.id.as_str()));
        assert!(!ids.contains(plain_branch.id.as_str()));

        assert_eq!(
            media_keeping_session_content(&assistant.id)
                .await
                .expect("session content"),
            "assistant mentions\nmore"
        );

        cleanup_conversations(&[
            assistant.id.clone(),
            custom.id.clone(),
            other_user.id.clone(),
            plain_branch.id.clone(),
        ])
        .await;
        conn.execute(
            "DELETE FROM custom_roles WHERE name = ?1",
            params![role_name],
        )
        .await
        .expect("clean up custom role");
    }

    async fn media_fixture(user: &str) -> tempfile::TempDir {
        let userspaces = tempfile::tempdir().expect("tempdir");
        for sub in ["generated", "uploads"] {
            tokio::fs::create_dir_all(userspaces.path().join(user).join(sub))
                .await
                .expect("create userspace dir");
        }
        userspaces
    }

    fn backdate(path: &Path) {
        let when = SystemTime::now() - MEDIA_MIN_AGE - Duration::from_mins(1);
        std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .expect("open media file")
            .set_modified(when)
            .expect("set mtime");
    }

    fn backdate_dir(path: &Path) {
        let when = SystemTime::now() - MEDIA_MIN_AGE - Duration::from_mins(1);
        #[cfg(windows)]
        let dir = {
            use std::os::windows::fs::OpenOptionsExt as _;
            // A directory handle needs backup semantics, file-write-attributes access and shared
            // delete/read/write access for SetFileTime.
            const FILE_WRITE_ATTRIBUTES: u32 = 0x0100;
            const FILE_SHARE_READ_WRITE_DELETE: u32 = 0x0000_0007;
            const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
            std::fs::OpenOptions::new()
                .access_mode(FILE_WRITE_ATTRIBUTES)
                .share_mode(FILE_SHARE_READ_WRITE_DELETE)
                .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
                .open(path)
        };
        #[cfg(not(windows))]
        let dir = std::fs::File::open(path);
        dir.expect("open media dir")
            .set_modified(when)
            .expect("set dir mtime");
    }

    async fn write_gen_file(userspaces: &Path, user: &str, name: &str) -> PathBuf {
        let path = userspaces.join(user).join("generated").join(name);
        tokio::fs::write(&path, "x").await.expect("write file");
        backdate(&path);
        path
    }

    #[tokio::test]
    #[serial_test::serial(media_sweep)]
    async fn sweep_media_keeps_mentioned_and_removes_unmentioned_after_full_scan() {
        let _guard = init_stores().await;
        let suffix = crate::generate_id();
        let user = format!("sweep_user_{suffix}");
        let userspaces = media_fixture(&user).await;
        let mentioned = write_gen_file(userspaces.path(), &user, "image_1.png").await;
        let orphan = write_gen_file(userspaces.path(), &user, "image_2.png").await;
        let fresh = userspaces
            .path()
            .join(&user)
            .join("generated")
            .join("fresh.png");
        tokio::fs::write(&fresh, "x")
            .await
            .expect("write fresh file");
        let upload_orphan = userspaces
            .path()
            .join(&user)
            .join("uploads")
            .join("photo_1.jpg");
        tokio::fs::write(&upload_orphan, "x")
            .await
            .expect("write upload");
        backdate(&upload_orphan);

        let conv = assistant_conversation(&user).await;
        insert_session_content(
            &conv.id,
            &format!("[IMAGE:{}]", mentioned.canonicalize().unwrap().display()),
        )
        .await;
        reset_media_cursors().await;
        let deleted = sweep_media_at(userspaces.path()).await.expect("sweep");
        assert_eq!(deleted, 2, "unmentioned generated and upload files deleted");
        assert!(mentioned.exists(), "mentioned file kept");
        assert!(!orphan.exists(), "unmentioned generated file deleted");
        assert!(!upload_orphan.exists(), "unmentioned upload deleted");
        assert!(fresh.exists(), "a fresh file under the age floor is kept");

        cleanup_conversations(std::slice::from_ref(&conv.id)).await;
    }

    #[tokio::test]
    #[serial_test::serial(media_sweep)]
    async fn sweep_removes_only_old_empty_media_subfolders() {
        let _guard = init_stores().await;
        let suffix = crate::generate_id();
        let user = format!("sweep_dirs_user_{suffix}");
        let userspaces = media_fixture(&user).await;
        let uploads = userspaces.path().join(&user).join("uploads");
        let old_empty = uploads.join("peer_old_empty");
        let old_filled = uploads.join("peer_old_filled");
        let fresh_empty = uploads.join("peer_fresh_empty");
        for dir in [&old_empty, &old_filled, &fresh_empty] {
            tokio::fs::create_dir_all(dir)
                .await
                .expect("create upload subfolder");
        }
        let old_file = old_filled.join("old.png");
        tokio::fs::write(&old_file, "x")
            .await
            .expect("write old upload");
        backdate(&old_file);
        backdate_dir(&old_empty);
        backdate_dir(&old_filled);

        let conv = assistant_conversation(&user).await;
        insert_session_content(&conv.id, "nothing mentioned").await;
        reset_media_cursors().await;
        let deleted = sweep_media_at(userspaces.path()).await.expect("sweep");
        assert_eq!(deleted, 1);
        assert!(!old_file.exists(), "the old unmentioned upload is deleted");
        assert!(
            !old_empty.exists(),
            "an old empty peer upload folder is removed"
        );
        assert!(
            !old_filled.exists(),
            "a folder left empty by the deletion pass is removed"
        );
        assert!(
            fresh_empty.exists(),
            "a fresh empty folder under the age floor is kept"
        );
        cleanup_conversations(std::slice::from_ref(&conv.id)).await;
    }

    #[tokio::test]
    #[serial_test::serial(media_sweep)]
    async fn voice_messages_follow_the_upload_keep_rule() {
        let _guard = init_stores().await;
        let suffix = crate::generate_id();
        let user = format!("voice_keep_user_{suffix}");
        let userspaces = media_fixture(&user).await;
        let voice_dir = userspaces
            .path()
            .join(&user)
            .join("uploads")
            .join(crate::users::VOICE_MESSAGES_DIR);
        tokio::fs::create_dir_all(&voice_dir)
            .await
            .expect("voice dir");
        let mentioned = voice_dir.join("upload_1.ogg");
        let orphan = voice_dir.join("upload_2.ogg");
        for path in [&mentioned, &orphan] {
            tokio::fs::write(path, "x").await.expect("write recording");
            backdate(path);
        }
        let conv = assistant_conversation(&user).await;
        insert_session_content(
            &conv.id,
            &format!("[VOICE:{}]", mentioned.canonicalize().unwrap().display()),
        )
        .await;
        reset_media_cursors().await;
        let deleted = sweep_media_at(userspaces.path()).await.expect("sweep");
        assert_eq!(deleted, 1);
        assert!(
            mentioned.exists(),
            "a mentioned voice recording is kept like any other upload"
        );
        assert!(
            !orphan.exists(),
            "an unmentioned old voice recording is swept like any other upload"
        );
        cleanup_conversations(std::slice::from_ref(&conv.id)).await;
    }

    #[tokio::test]
    #[serial_test::serial(media_sweep)]
    async fn an_overflowed_keep_set_does_not_reset_on_an_unscanned_session() {
        let _guard = init_stores().await;
        let suffix = crate::generate_id();
        let user = format!("overflow_user_{suffix}");
        let userspaces = media_fixture(&user).await;
        let role_name = format!("overflowrole{suffix}");
        let conn = &crate::session::store().conn;
        conn.execute(
            "INSERT INTO custom_roles (name, prompt, tools, behavior) \
             VALUES (?1, 'p', '[]', 'one_off')",
            params![role_name.clone()],
        )
        .await
        .expect("insert custom role");
        let conv = assistant_conversation(&user).await;
        // A newer custom-role conversation the overflowing scan never reached: it is not in
        // `scanned`, and its presence must not reset the overflowed cursor every tick.
        let unscanned = crate::conversations::create(
            &crate::conversations::NewConversation::new(crate::conversations::Kind::Branch)
                .name(format!("overflow_branch_{suffix}"))
                .account(&user)
                .role(&role_name),
        )
        .await
        .expect("custom-role conversation");
        insert_session_content(&conv.id, "old mentions").await;
        insert_session_content(&unscanned.id, "newer mentions").await;
        let activity = crate::conversations::get(conn, &conv.id)
            .await
            .expect("read conversation")
            .expect("the conversation exists")
            .activity_at;
        {
            let mut guard = MEDIA_CURSORS.lock().await;
            let cursor = guard
                .get_or_insert_with(HashMap::new)
                .entry(user.clone())
                .or_default();
            cursor.overflowed = true;
            cursor.scanned.insert(conv.id.clone(), activity);
            cursor.counts.insert(conv.id.clone(), 1);
            cursor
                .session_content
                .insert(conv.id.clone(), "old mentions".to_string());
            cursor.content = "old mentions".to_string();
        }
        let _ = sweep_media_at(userspaces.path()).await.expect("sweep");
        {
            let guard = MEDIA_CURSORS.lock().await;
            let cursor = guard.as_ref().expect("cursors").get(&user).expect("user");
            assert!(
                cursor.overflowed,
                "an unscanned session does not reset an overflowed keep-set"
            );
        }
        // A growing scanned transcript (any turn moves `activity_at` and the message count) must
        // not reset the cursor either, or the scan would restart and overflow on every tick.
        insert_session_content(&conv.id, "one more message").await;
        let _ = sweep_media_at(userspaces.path()).await.expect("sweep");
        {
            let guard = MEDIA_CURSORS.lock().await;
            let cursor = guard.as_ref().expect("cursors").get(&user).expect("user");
            assert!(
                cursor.overflowed,
                "a growing transcript does not reset an overflowed keep-set"
            );
        }
        cleanup_conversations(&[conv.id.clone(), unscanned.id.clone()]).await;
        conn.execute(
            "DELETE FROM custom_roles WHERE name = ?1",
            params![role_name],
        )
        .await
        .expect("clean up custom role");
        reset_media_cursors().await;
    }

    #[tokio::test]
    #[serial_test::serial(media_sweep)]
    async fn clearing_the_transcript_resets_an_overflowed_keep_set() {
        let _guard = init_stores().await;
        let suffix = crate::generate_id();
        let user = format!("clear_user_{suffix}");
        let userspaces = media_fixture(&user).await;
        let conv = assistant_conversation(&user).await;
        insert_session_content(&conv.id, "old mentions").await;
        let activity = crate::conversations::get(&crate::session::store().conn, &conv.id)
            .await
            .expect("read conversation")
            .expect("the conversation exists")
            .activity_at;
        {
            let mut guard = MEDIA_CURSORS.lock().await;
            let cursor = guard
                .get_or_insert_with(HashMap::new)
                .entry(user.clone())
                .or_default();
            cursor.overflowed = true;
            cursor.scanned.insert(conv.id.clone(), activity);
            cursor.counts.insert(conv.id.clone(), 1);
            cursor
                .session_content
                .insert(conv.id.clone(), "old mentions".to_string());
            cursor.content = "old mentions".to_string();
        }
        crate::session::clear_conversation(&conv.id)
            .await
            .expect("clear");
        let _ = sweep_media_at(userspaces.path()).await.expect("sweep");
        {
            let guard = MEDIA_CURSORS.lock().await;
            let cursor = guard.as_ref().expect("cursors").get(&user).expect("user");
            assert!(!cursor.overflowed, "a cleared transcript resets overflow");
            assert_eq!(
                cursor.content, "",
                "the cleared transcript contributes nothing"
            );
        }
        cleanup_conversations(std::slice::from_ref(&conv.id)).await;
        reset_media_cursors().await;
    }

    async fn insert_message(
        account: &str,
        addressee: &str,
        sender: &str,
        channel: &str,
        is_request: bool,
        text: &str,
        work: Option<&str>,
    ) {
        let now = crate::db::now();
        crate::session::store()
            .conn
            .execute(
                "INSERT INTO messages \
                 (account, addressee, sender, text, channel, is_request, work, status, \
                  created_at, updated_at) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 'done', ?8, ?8)",
                params![
                    account.to_string(),
                    addressee.to_string(),
                    sender.to_string(),
                    text.to_string(),
                    channel.to_string(),
                    i64::from(is_request),
                    work.map(str::to_string),
                    now,
                ],
            )
            .await
            .expect("insert message row");
    }

    #[tokio::test]
    #[serial_test::serial(media_sweep)]
    async fn sweep_keeps_files_mentioned_in_visible_messages_and_ignores_silent_rows() {
        let _guard = init_stores().await;
        let suffix = crate::generate_id();
        let user = format!("msg_user_{suffix}");
        let userspaces = media_fixture(&user).await;
        let text_kept = write_gen_file(userspaces.path(), &user, "text_kept.png").await;
        let work_kept = write_gen_file(userspaces.path(), &user, "work_kept.png").await;
        let silent = write_gen_file(userspaces.path(), &user, "silent.png").await;
        let conv = assistant_conversation(&user).await;
        let user_addr = format!("user:{user}");
        let work =
            serde_json::json!({"attachments": [work_kept.display().to_string()]}).to_string();
        insert_message(
            &user,
            &conv.id,
            &user_addr,
            "gui",
            true,
            &format!("see {}", text_kept.display()),
            None,
        )
        .await;
        insert_message(
            &user,
            &user_addr,
            "assistant",
            "telegram",
            false,
            "attachment",
            Some(&work),
        )
        .await;
        insert_message(
            &user,
            &user_addr,
            "assistant",
            "agents_api",
            false,
            &format!("see {}", silent.display()),
            None,
        )
        .await;
        reset_media_cursors().await;
        let deleted = sweep_media_at(userspaces.path()).await.expect("sweep");
        assert_eq!(deleted, 1, "only the silent-channel-only file is deleted");
        assert!(text_kept.exists(), "path in visible text keeps the file");
        assert!(
            work_kept.exists(),
            "path in visible work JSON keeps the file"
        );
        assert!(!silent.exists(), "agents_api row is not visible");
        crate::session::store()
            .conn
            .execute(
                "DELETE FROM messages WHERE account = ?1",
                params![user.as_str()],
            )
            .await
            .expect("clean up messages");
        cleanup_conversations(std::slice::from_ref(&conv.id)).await;
        reset_media_cursors().await;
    }
}
