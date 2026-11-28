//! The record a panic leaves behind: what it said, where it happened, on which thread.
//!
//! Two deaths left nothing else behind. A panic the interface contained
//! ([`crate::shutdown::contain_panics`]) was kept off stderr and reported nowhere; a panic that
//! cannot unwind out of its frame ends the process through the abort path, which writes one line
//! to stderr and exits. Either way the message, the place and the thread were gone.
//!
//! Three constraints shape it, all of them from where the hook runs:
//!
//! - it runs before unwinding and, for the fatal kind, before the abort — so the record is
//!   appended to `<storage root>/panic.log` with one `write_all`, the only write that needs
//!   neither a runtime nor a store lock;
//! - it can run before the logs store is open (window creation happens first) — so the file is
//!   the source, and [`drain`] moves it into `logs` once the store is live;
//! - the thread that panics may hold any store or queue lock — so nothing here waits for one.
//!
//! Unlike [`crate::db::failure_record`]'s `error.log`, which files the failures the service handles
//! once per condition and keeps them, this file is transient: it holds what the hook could write
//! with nothing else available, and [`drain`] empties it.
//!
//! A row is WARN: retention never prunes it, the Issues view shows it, and it is inserted straight
//! into the store, so `RUST_LOG` cannot filter it away. Identical repeats within one drain — every
//! page of a malformed document — collapse into one row carrying how many they were, so a flood
//! stays readable instead of filing a never-pruned row per page; a conversion that outlasts a
//! drain files one row per drain, which shows it went on.
//!
//! The record reaches `logs` when [`drain`] runs: at the next start, and within [`DRAIN_INTERVAL`]
//! of a panic the running service survives. The fatal kind leaves no exit path to run, so the next
//! start is its only route — and a start that never opens the store (a refused store shape, a
//! failed open) leaves the file where it is instead of losing it. A short-lived frontend
//! (`mahbot debug`, `mahbot document`) does not drain at all: its record waits for the daemon.
//!
//! A death that cannot unwind files two rows: the panic's own, carrying message, place and thread,
//! and the runtime's note that the panic could not unwind, whose place is the runtime's. Only the
//! first identifies the death; the second says why it ended the process.
//!
//! The abort path itself is untouched: the process still ends quietly, with the same exit code and
//! no report of its own.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use crate::logs::LogEntry;

/// The record file under the storage root: appended by the hook, drained into the log store.
const RECORD_FILE: &str = "panic.log";

/// Prefix of a file a drain has claimed. A drain renames [`RECORD_FILE`] apart before reading it,
/// so a panic landing mid-drain starts a fresh file instead of racing the removal.
const DRAIN_PREFIX: &str = "panic.log.drain-";

/// Distinguishes the drain files one process claims; a leftover from an earlier process carries
/// that process's own pid.
static DRAIN_SEQ: AtomicU32 = AtomicU32::new(0);

/// Whether a drain failure has been said on stderr already ([`report_drain_failure`]).
static REPORTED_FAILURE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Bound on the record file: a panic loop the drain cannot keep up with must not fill the disk.
/// Past the bound the file starts over, marked by a row of its own ([`dropped`]) — the record
/// raised just before an abort is the one that matters, so the oldest are what is given up.
const MAX_RECORD_BYTES: u64 = 1 << 20;

/// How often the running service moves a record into the store.
const DRAIN_INTERVAL: std::time::Duration = std::time::Duration::from_secs(5);

/// The row's `target` — the surface that produced it.
const TARGET: &str = "mahbot::panic";

/// What a panic payload that is not text reads as.
const NOT_TEXT: &str = "<a panic payload that is not text>";

/// Install the process panic hook: every panic — contained or not — leaves a record, and a panic
/// the interface does not contain keeps the stderr report it has always printed.
pub fn install() {
    install_at(crate::config::storage_root());
}

/// [`install`] against an explicit root. A root that cannot be resolved still leaves the hook in
/// place for its stderr half; only the record is lost.
fn install_at(root: Option<PathBuf>) {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let contained = crate::shutdown::panic_is_contained();
        if let Some(root) = root.as_deref() {
            append(root, &entry(info, contained));
        }
        if contained {
            return;
        }
        crate::boot::timestamped_stderr(&info.to_string());
        previous(info);
    }));
}

/// The row one panic leaves: the message it carried, the place it was raised, the thread it was
/// raised on, and whether the interface contained it.
fn entry(info: &std::panic::PanicHookInfo<'_>, contained: bool) -> LogEntry {
    let thread = std::thread::current();
    let name = thread
        .name()
        .map_or_else(|| format!("{:?}", thread.id()), str::to_owned);
    LogEntry {
        timestamp: crate::db::now(),
        level: "WARN".to_string(),
        target: TARGET.to_string(),
        message: info.payload_as_str().unwrap_or(NOT_TEXT).to_string(),
        fields: serde_json::json!({
            "location": info.location().map_or_else(|| "unknown".to_string(), ToString::to_string),
            "thread": name,
            "contained": contained,
        }),
        ..LogEntry::default()
    }
}

/// Append one record to the root's record file — the single write the hook makes.
///
/// Best-effort by contract: a panic raised here would abort the process before anything is
/// written, so every failure is dropped rather than propagated.
fn append(root: &Path, record: &LogEntry) {
    let path = root.join(RECORD_FILE);
    let Some(mut line) = line_of(record) else {
        return;
    };
    let _ = std::fs::create_dir_all(root);
    if std::fs::metadata(&path).is_ok_and(|m| m.len() > MAX_RECORD_BYTES) {
        // Truncated, not removed: an appender in another process keeps writing to this inode and
        // the drain keeps reading it. The marker is what says the bound cost something.
        let _ = std::fs::OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(&path);
        if let Some(marker) = line_of(&dropped()) {
            line.insert_str(0, &marker);
        }
    }
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        let _ = file.write_all(line.as_bytes());
    }
}

/// One record as the line the file holds, newline included.
fn line_of(record: &LogEntry) -> Option<String> {
    let mut line = serde_json::to_string(record).ok()?;
    line.push('\n');
    Some(line)
}

/// The row a bound hit leaves behind: what the truncation cost is the one thing the next drain
/// must be able to say.
fn dropped() -> LogEntry {
    LogEntry {
        timestamp: crate::db::now(),
        level: "WARN".to_string(),
        target: TARGET.to_string(),
        message: "earlier panic records were dropped: the record file reached its bound"
            .to_string(),
        fields: serde_json::json!({}),
        ..LogEntry::default()
    }
}

/// Move every record the root holds into the log store as WARN rows, and remove a file only once
/// its rows are committed: a record the drain read is delivered at least once, and a process that
/// dies between the insert and the removal writes its rows again at the next drain. A file that
/// cannot be read is left where it is and retried. The one record that can be missed is one a panic
/// appends in the instant between a claim and its read. Returns how many rows it inserted. Two
/// callers: the boot ([`crate::boot::open_stores`]) and [`run_drain_loop`].
pub(crate) async fn drain(store: &crate::logs::LogStore, root: &Path) -> anyhow::Result<u64> {
    let mut records = Vec::new();
    let mut drained = Vec::new();
    for file in claim(root) {
        let Some(parsed) = read_records(&file) else {
            continue;
        };
        records.extend(parsed);
        drained.push(file);
    }
    let records = collapse(records);
    if !records.is_empty() {
        store.insert_batch(&records).await?;
    }
    remove(&drained);
    Ok(records.len() as u64)
}

/// The running service's drain, as a background task: a contained panic leaves the process alive,
/// so its record has no restart to reach the store by.
pub async fn run_drain_loop(store: std::sync::Arc<crate::logs::LogStore>) {
    let Some(root) = crate::config::storage_root() else {
        return;
    };
    loop {
        // The boot drain has just run: sleeping first keeps a failure it reported from being said
        // again a second later.
        if !crate::shutdown::sleep_or_shutdown_or_drain(DRAIN_INTERVAL).await {
            return;
        }
        // Every tick lists the root: a failed drain leaves a claimed file behind and no live
        // record file to signal it, so a shortcut on `panic.log` alone would strand it.
        if let Err(e) = drain(&store, &root).await {
            report_drain_failure(&e);
        }
    }
}

/// Say a drain failure once per process, on stderr: the records stay on disk for the next attempt,
/// and a drain that never succeeds is the one failure this record cannot show — so it is said
/// once, not once per tick, and both the boot and the loop say it through here.
pub(crate) fn report_drain_failure(error: &anyhow::Error) {
    if REPORTED_FAILURE.swap(true, Ordering::Relaxed) {
        return;
    }
    crate::boot::timestamped_stderr(&format!("panic record not yet in the store: {error:#}"));
}

/// One row per distinct panic in a drain: a document whose every page panics would otherwise file
/// a never-pruned row per page. A repeat is one row carrying how many it was, stamped at the last.
fn collapse(records: Vec<LogEntry>) -> Vec<LogEntry> {
    let mut rows: Vec<LogEntry> = Vec::new();
    let mut seen: std::collections::HashMap<(String, String, serde_json::Value), usize> =
        std::collections::HashMap::new();
    for record in records {
        let key = (
            record.target.clone(),
            record.message.clone(),
            record.fields.clone(),
        );
        match seen.entry(key) {
            std::collections::hash_map::Entry::Occupied(slot) => {
                let row = &mut rows[*slot.get()];
                row.timestamp = record.timestamp;
                // A record line can carry `fields` that are not an object (a damaged line), and
                // `Value`'s index-assignment panics on those — inside the boot, where nothing
                // contains it.
                if let Some(fields) = row.fields.as_object_mut() {
                    let occurrences = fields
                        .get("occurrences")
                        .and_then(serde_json::Value::as_u64);
                    fields.insert(
                        "occurrences".to_string(),
                        (occurrences.unwrap_or(1) + 1).into(),
                    );
                }
            }
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(rows.len());
                rows.push(record);
            }
        }
    }
    rows
}

/// Claim the record files: [`RECORD_FILE`] is renamed into the drain namespace so a panic landing
/// mid-drain starts a fresh file instead of racing the removal, and a drain an earlier process
/// never finished is claimed as it lies. The listing is complete before the rename, so a directory
/// entry added during it cannot be claimed twice.
fn claim(root: &Path) -> Vec<PathBuf> {
    let Ok(dir) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut claimed = Vec::new();
    let mut live = None;
    for entry in dir.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if name.starts_with(DRAIN_PREFIX) {
            claimed.push(path);
        } else if name == RECORD_FILE {
            live = Some(path);
        }
    }
    if let Some(live) = live {
        let seq = DRAIN_SEQ.fetch_add(1, Ordering::Relaxed);
        let target = root.join(format!("{DRAIN_PREFIX}{}-{seq}", std::process::id()));
        // An occupied name is left for the next drain, which picks a fresh one: overwriting it
        // would lose the records it already holds.
        if !target.exists() && std::fs::rename(&live, &target).is_ok() {
            claimed.push(target);
        }
    }
    claimed
}

/// The records one claimed file holds, or `None` when the file could not be read — the caller then
/// keeps it for the next attempt rather than discarding what it never saw. A line that does not
/// parse is skipped, and the file is read as bytes so a line cut mid-character — by a full disk, or
/// by the abort that was recording it — costs that line alone rather than every record beside it.
fn read_records(path: &Path) -> Option<Vec<LogEntry>> {
    let bytes = std::fs::read(path).ok()?;
    Some(
        bytes
            .split(|byte| *byte == b'\n')
            .filter_map(|line| serde_json::from_slice(line).ok())
            .collect(),
    )
}

fn remove(files: &[PathBuf]) {
    for file in files {
        let _ = std::fs::remove_file(file);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logs::LogStore;

    /// The panic hook is process-global: every test here that installs one is marked
    /// `serial(panic_record)`. This guard puts the hook that was installed before the test back,
    /// even when an assertion fails — a hook left installed would keep writing records into a
    /// directory that no longer exists.
    struct RestoreHook(
        Option<std::sync::Arc<dyn Fn(&std::panic::PanicHookInfo<'_>) + Send + Sync>>,
    );

    impl Drop for RestoreHook {
        fn drop(&mut self) {
            if let Some(previous) = self.0.take() {
                std::panic::set_hook(Box::new(move |info| previous(info)));
            }
        }
    }

    /// Replace the process hook with one that counts the panics carrying `marker` in `reported`
    /// and hands every other panic to the previous hook, so a parallel test keeps its report. The
    /// returned guard restores that previous hook.
    fn counting_hook(marker: &'static str, reported: &'static AtomicU32) -> RestoreHook {
        let previous: std::sync::Arc<dyn Fn(&std::panic::PanicHookInfo<'_>) + Send + Sync> =
            std::sync::Arc::from(std::panic::take_hook());
        let forwarded = std::sync::Arc::clone(&previous);
        std::panic::set_hook(Box::new(move |info| {
            if info.payload_as_str() == Some(marker) {
                reported.fetch_add(1, Ordering::Relaxed);
            } else {
                forwarded(info);
            }
        }));
        RestoreHook(Some(previous))
    }

    /// Every record this test raised, by its message — never every record in the file, because
    /// another test running beside this one may have panicked too.
    fn records_saying(root: &Path, message: &str) -> Vec<LogEntry> {
        read_records(&root.join(RECORD_FILE))
            .unwrap_or_default()
            .into_iter()
            .filter(|record| record.message == message)
            .collect()
    }

    /// Rows in the store carrying `message`.
    async fn stored(store: &LogStore, message: &str) -> i64 {
        store
            .conn
            .query_row(
                "SELECT COUNT(*) FROM logs WHERE message = ?1",
                crate::db::params![message],
                |row| row.get::<i64>(0),
            )
            .await
            .unwrap_or_else(|e| panic!("count the rows saying {message}: {e}"))
    }

    /// The `fields` JSON of the row carrying `message`.
    async fn stored_fields(store: &LogStore, message: &str) -> String {
        store
            .conn
            .query_row(
                "SELECT fields FROM logs WHERE message = ?1",
                crate::db::params![message],
                |row| row.get::<String>(0),
            )
            .await
            .unwrap_or_else(|e| panic!("read the fields of {message}: {e}"))
    }

    /// The point of the change: a panic the interface contains still leaves what it said, where it
    /// happened and on which thread — and still prints nothing.
    #[test]
    #[serial_test::serial(panic_record)]
    fn a_contained_panic_leaves_a_record_and_no_report() {
        const MARKER: &str = "mahbot: contained-panic record marker";
        static REPORTED: AtomicU32 = AtomicU32::new(0);
        let root = tempfile::TempDir::new().expect("hermetic root");
        let _restore = counting_hook(MARKER, &REPORTED);
        install_at(Some(root.path().to_path_buf()));

        assert!(
            crate::shutdown::contain_panics(|| panic!("{MARKER}")).is_err(),
            "the panic is still returned to the caller"
        );

        assert_eq!(
            REPORTED.load(Ordering::Relaxed),
            0,
            "a contained panic must not reach the report: one document conversion would print a \
             line per failed page"
        );
        let records = records_saying(root.path(), MARKER);
        assert_eq!(records.len(), 1, "one panic, one record");
        let record = &records[0];
        assert_eq!(
            record.level, "WARN",
            "WARN is never pruned and the Issues view shows it"
        );
        assert_eq!(record.target, TARGET);
        assert_eq!(record.fields["contained"], true);
        assert!(
            record.fields["location"]
                .as_str()
                .is_some_and(|location| location.starts_with(concat!(file!(), ":"))),
            "the record must name the place: {}",
            record.fields["location"]
        );
        assert_eq!(
            record.fields["thread"].as_str(),
            std::thread::current().name(),
            "the record must name the thread that panicked"
        );
    }

    /// The other half: a panic the interface does not contain keeps the report it has always
    /// printed, and its record says the service did not contain it.
    #[test]
    #[serial_test::serial(panic_record)]
    fn a_panic_the_interface_does_not_contain_still_reports() {
        const MARKER: &str = "mahbot: uncontained-panic record marker";
        static REPORTED: AtomicU32 = AtomicU32::new(0);
        let root = tempfile::TempDir::new().expect("hermetic root");
        let _restore = counting_hook(MARKER, &REPORTED);
        install_at(Some(root.path().to_path_buf()));

        assert!(std::panic::catch_unwind(|| panic!("{MARKER}")).is_err());

        assert_eq!(
            REPORTED.load(Ordering::Relaxed),
            1,
            "an uncontained panic still reaches the report"
        );
        let records = records_saying(root.path(), MARKER);
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].fields["contained"], false);
    }

    /// A record as the hook writes it: a WARN row carrying where and on which thread.
    fn record(message: &str) -> LogEntry {
        LogEntry {
            level: "WARN".to_string(),
            target: TARGET.to_string(),
            message: message.to_string(),
            fields: serde_json::json!({
                "location": "src/a.rs:1:2",
                "thread": "main",
                "contained": false,
            }),
            ..LogEntry::default()
        }
    }

    /// A record written before the store existed — the window-creation panic — lands in `logs` at
    /// the next boot, whole and only once.
    #[tokio::test]
    async fn the_drain_moves_every_record_into_the_store_once() {
        let (store, _dir) = crate::open_test_store!(LogStore, "log");
        let root = tempfile::TempDir::new().expect("hermetic root");
        for message in ["first", "second"] {
            append(root.path(), &record(message));
        }

        assert_eq!(drain(&store, root.path()).await.expect("drain"), 2);
        for message in ["first", "second"] {
            assert_eq!(stored(&store, message).await, 1, "{message}");
        }
        let fields = stored_fields(&store, "first").await;
        for part in ["src/a.rs:1:2", "main"] {
            assert!(
                fields.contains(part),
                "the stored row must keep what the record carried ({part}): {fields}"
            );
        }
        assert!(
            !root.path().join(RECORD_FILE).exists(),
            "a drained record must not be read twice"
        );
        assert_eq!(drain(&store, root.path()).await.expect("second drain"), 0);
        assert_eq!(stored(&store, "first").await, 1);

        // A drain an earlier process never finished is claimed where it lies.
        let leftover = root.path().join(format!("{DRAIN_PREFIX}1-0"));
        let line = serde_json::to_string(&record("leftover")).expect("serialize a record");
        std::fs::write(&leftover, format!("{line}\n")).expect("write a leftover drain file");
        assert_eq!(drain(&store, root.path()).await.expect("leftover drain"), 1);
        assert_eq!(stored(&store, "leftover").await, 1);
        assert!(!leftover.exists(), "a drained leftover is removed");
    }

    /// A record cut short — a full disk mid-write, or the abort that was recording it — must not
    /// cost the records beside it, and a cut inside a multi-byte character must not cost the whole
    /// file.
    #[tokio::test]
    async fn a_cut_short_record_does_not_cost_the_others() {
        let (store, _dir) = crate::open_test_store!(LogStore, "log");
        let root = tempfile::TempDir::new().expect("hermetic root");
        append(root.path(), &record("whole"));
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(root.path().join(RECORD_FILE))
            .expect("reopen the record file");
        // Cut inside a multi-byte character: the line is not valid UTF-8, not just invalid JSON.
        let cut = &"😀".as_bytes()[..2];
        file.write_all(cut).expect("write a cut-short record");

        assert_eq!(drain(&store, root.path()).await.expect("drain"), 1);
        assert_eq!(stored(&store, "whole").await, 1);
    }

    /// A file that cannot be read is kept, not deleted: a transient failure must not discard the
    /// records the next tick would have moved.
    #[tokio::test]
    async fn a_file_that_cannot_be_read_is_kept_for_the_next_drain() {
        let (store, _dir) = crate::open_test_store!(LogStore, "log");
        let root = tempfile::TempDir::new().expect("hermetic root");
        // A directory in the drain namespace: claiming it succeeds, reading it cannot.
        let unreadable = root.path().join(format!("{DRAIN_PREFIX}1-0"));
        std::fs::create_dir(&unreadable).expect("make an unreadable claim");

        assert_eq!(drain(&store, root.path()).await.expect("drain"), 0);
        assert!(
            unreadable.exists(),
            "a file that could not be read must be left for the next attempt"
        );
    }

    /// Every page of a malformed document panics: one never-pruned row per page would bury the
    /// Issues view, so identical repeats are one row carrying how many they were.
    #[tokio::test]
    async fn identical_records_collapse_into_one_row_carrying_their_count() {
        let (store, _dir) = crate::open_test_store!(LogStore, "log");
        let root = tempfile::TempDir::new().expect("hermetic root");
        for message in ["page", "page", "page", "other"] {
            append(root.path(), &record(message));
        }

        assert_eq!(drain(&store, root.path()).await.expect("drain"), 2);
        assert_eq!(stored(&store, "page").await, 1);
        let fields = stored_fields(&store, "page").await;
        assert!(
            fields.contains(r#""occurrences":3"#),
            "the row must say how many panics it stands for: {fields}"
        );
        assert!(
            !stored_fields(&store, "other").await.contains("occurrences"),
            "a panic that happened once carries no count"
        );
    }

    /// A panic loop the drain cannot keep up with is bounded: the file starts over, and the row
    /// that says so reaches the store beside the record that triggered the restart.
    #[tokio::test]
    async fn a_record_file_over_its_bound_starts_over_and_says_so() {
        let (store, _dir) = crate::open_test_store!(LogStore, "log");
        let root = tempfile::TempDir::new().expect("hermetic root");
        let fill = usize::try_from(MAX_RECORD_BYTES + 1).expect("the bound fits a usize");
        std::fs::write(root.path().join(RECORD_FILE), vec![b'x'; fill]).expect("fill the file");
        append(root.path(), &record("after the bound"));

        assert_eq!(drain(&store, root.path()).await.expect("drain"), 2);
        assert_eq!(stored(&store, "after the bound").await, 1);
        assert_eq!(stored(&store, &dropped().message).await, 1);
    }

    /// A damaged record line whose `fields` are not an object must not take the drain down with it:
    /// the drain runs inside the boot, where nothing contains a panic.
    #[tokio::test]
    async fn a_record_whose_fields_are_not_an_object_still_drains() {
        let (store, _dir) = crate::open_test_store!(LogStore, "log");
        let root = tempfile::TempDir::new().expect("hermetic root");
        let damaged = r#"{"timestamp":"2026-01-01T00:00:00+00:00","level":"WARN","target":"mahbot::panic","message":"damaged","fields":"not an object"}"#;
        std::fs::write(
            root.path().join(RECORD_FILE),
            format!("{damaged}\n{damaged}\n"),
        )
        .expect("write damaged lines");

        assert_eq!(drain(&store, root.path()).await.expect("drain"), 1);
        assert_eq!(stored(&store, "damaged").await, 1);
    }

    /// Marker for the spawned child: it raises the fatal panic instead of running the suite.
    const CHILD_ENV: &str = "MAHBOT_PANIC_RECORD_CHILD";

    /// The message the child's fatal panic carries.
    const FATAL_MARKER: &str = "mahbot: fatal-panic record marker";

    /// The death this record exists for: a panic that cannot unwind out of its frame aborts the
    /// process, so the record has to be on disk before that — nothing runs afterwards. The child
    /// installs the product's fatal-signal handler, as the product does, so this exercises the real
    /// abort path and ends quietly instead of leaving a system crash report per suite run.
    ///
    /// The wait is bounded and the child's streams are discarded: a test that waits on a child must
    /// not be able to outlive the suite, and a pipe nobody drains is one way it would.
    #[test]
    fn a_panic_that_cannot_unwind_is_recorded_before_the_process_aborts() {
        let root = tempfile::TempDir::new().expect("hermetic root");
        let mut child =
            std::process::Command::new(std::env::current_exe().expect("test binary path"))
                .args(["--ignored", "--nocapture", "fatal_panic_child"])
                .env(CHILD_ENV, root.path())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
                .expect("spawn the fatal-panic child");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        let status = loop {
            if let Some(status) = child.try_wait().expect("poll the fatal-panic child") {
                break status;
            }
            if std::time::Instant::now() > deadline {
                let _ = child.kill();
                let _ = child.wait();
                panic!("the fatal-panic child did not end within 60s");
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        };
        assert!(
            !status.success(),
            "a panic that cannot unwind must end the child: {status}"
        );
        #[cfg(unix)]
        assert_eq!(
            status.code(),
            Some(1),
            "the handler's quiet exit: the same code the abort has always ended with"
        );

        let records = records_saying(root.path(), FATAL_MARKER);
        assert_eq!(
            records.len(),
            1,
            "the fatal panic must leave exactly one record, not one per abort-path re-entry"
        );
        assert_eq!(records[0].level, "WARN");
        assert!(
            records[0].fields["location"]
                .as_str()
                .is_some_and(|location| location.starts_with(concat!(file!(), ":"))),
            "the record must name the place: {}",
            records[0].fields["location"]
        );
        assert!(
            records[0].fields["thread"]
                .as_str()
                .is_some_and(|thread| !thread.is_empty()),
            "the record must name the thread: {}",
            records[0].fields["thread"]
        );
    }

    #[test]
    #[ignore = "driven by the driver above, in a child process"]
    fn fatal_panic_child() {
        /// A panic cannot unwind out of an `extern "C"` frame: the process aborts.
        extern "C" fn cannot_unwind() {
            panic!("{FATAL_MARKER}");
        }

        let Some(root) = std::env::var_os(CHILD_ENV) else {
            return; // `--ignored` by hand: there is nothing to raise
        };
        // The hook the product installs, not a copy of it, so this covers the real path.
        install_at(Some(PathBuf::from(root)));
        // The real abort path, so the record is proven to be on disk before the handler's `_exit`
        // — which flushes nothing — and the child dies the way the product dies: quietly, with no
        // system crash report for the handler to pre-empt.
        crate::shutdown::install_fatal_signal_handlers();
        cannot_unwind();
    }
}
