//! Cross-process verification of the store locks: that the running service holds them, and that it
//! refuses to run without them. The engine's whole-file record locks belong to the taking process,
//! so only a foreign client can observe one (wal_guard's lock rule). [`verify`] boots the real
//! stores, drives the real paths that used to lose the lock (the periodic inspection round and the
//! engine-produced pre-reindex snapshot), then has a stock `sqlite3` read and write both stores'
//! main files: both must be refused as locked and the store directory's metadata fingerprint must
//! be unchanged. That refusal is the whole-file lock on the MAIN file — a lock left only on a
//! `-wal` would not show up. The pre-shrink gate ([`crate::db::shrink_gate::shrink_allowed`]) is
//! another path that must not cost the lock: [`verify`] runs it on every live store through the
//! store's own maintenance connection and requires it to allow the shrink, after which the foreign
//! probes prove the lock survived that connection's creation and probe.
//! [`tests::a_store_held_by_another_process_refuses_the_boot`] covers the other half: while a
//! foreign process holds a store's lock, bring-up must refuse — recorded on the boot-diagnostic
//! channel — rather than open what it cannot lock. Its siblings cover a store file that exists but
//! is unusable (refused before either store is opened, both left untouched, every unusable store
//! named in the durable record) and the environment-caused variant: a real permission failure is
//! recorded as an environment condition, never as damage (skipped as root, where mode 000 denies
//! nothing). Unix-only, driven by this module's own test drivers, which re-execute the test binary
//! as the second process. The foreign probes need the stock `sqlite3` CLI and are skipped without
//! it (the evidence line says so in place of their results): the project's test run must never
//! depend on a tool that may be absent.

use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result, ensure};

use crate::db::test_support::{PROBES, probe_store, sqlite3_available};

/// Bound on the settle passes [`verify`] spends emptying the change record: each takes at most a
/// batch, and a child that just booted the real stores cannot have captured more than a few.
const DRAIN_SETTLE_PASSES: usize = 8;

/// Boot the real stores, exercise the real inspection/snapshot paths, then prove from a foreign
/// process that every store is locked. Returns the evidence lines on success.
async fn verify() -> Result<String> {
    crate::config::load_or_init().await?;
    let root = crate::config::CONFIG
        .try_storage_root()
        .context("verify: config::load_or_init() did not set the storage root")?;
    // This check boots real stores — migrating them and possibly quarantining family files — so
    // it must only be pointed at a fresh hermetic root. The `db` directory is created by the
    // first store open and nothing else, so its existence marks someone's install: refuse
    // rather than touch it.
    let store_dir = super::store_dir(&root);
    ensure!(
        !store_dir.exists(),
        "refusing to run against an existing store root ({}) — this check writes to the \
         root it is given and must be pointed at a fresh hermetic $HOME",
        store_dir.display(),
    );
    // The daemon's own bring-up, driven verbatim (see `boot::open_stores`) so a boot-order
    // change cannot silently weaken this check.
    crate::boot::open_stores().await?;

    // The real snapshot path on the live consolidated connection, here to exercise the path
    // (the probe below catches a regression): a reintroduced in-process open would still
    // succeed, it would just cost the lock.
    let conn = super::DOMAIN_CONN
        .get()
        .context("the consolidated store connection is not initialized")?;
    let snapshot = super::snapshot_store_via_engine(
        conn,
        &super::store_db_path(&root, super::CONSOLIDATED_DB_NAME),
    )
    .await?;

    // Settle both background writers instead of sleeping past their timers: the log writer batches
    // on a 500 ms timer, and the change drainer polls the store's own change record and prunes what
    // it consumed. Either one landing inside the probe window would move a store's main file under
    // the fingerprint the probes are checked against. The flush returns once the batch is written;
    // the drain passes below take the drainer's own lock, so they return once no pass is in flight.
    // Neither stops the other's timer — what they establish is the state at this moment.
    crate::logs::flush_log_writer().await;
    // One pass consumes at most a batch, so pass until the record is empty — up to
    // DRAIN_SETTLE_PASSES, since a store that keeps producing changes must not hold the probe off.
    // The fingerprint below must not be taken while the drainer still holds changes to prune.
    for _ in 0..DRAIN_SETTLE_PASSES {
        let consumed = crate::db::cdc::drain_once(conn)
            .await
            .context("the change drainer could not be settled before the foreign probes")?;
        if consumed == 0 {
            break;
        }
    }

    // The real inspection round — the other path that historically dropped the lock — runs last
    // on purpose: it folds the settled WAL immediately before the gate probe and fingerprint,
    // so the engine's auto-checkpoint cannot move a store inside the probe window. Repeated
    // because the rounds differ: the first folds a settled WAL, later ones inspect the folded
    // state.
    for _ in 0..3 {
        crate::db::checkpoint::periodic_checkpoint_and_verify().await;
    }

    // The pre-shrink gate must not cost the lock either (a stat-only probe plus one pragma in
    // the product). It runs through the store's own maintenance connection, so this proves the
    // lock survives that connection's creation and probe.
    let mut gated = Vec::new();
    for (name, store_conn) in super::iter_checkpoint_stores() {
        let Some(store_conn) = store_conn else {
            continue;
        };
        let maintenance = store_conn
            .maintenance()
            .await
            .context("the store did not give the check a maintenance connection")?;
        ensure!(
            crate::db::shrink_gate::shrink_allowed(&maintenance, name, Some(&root)).await,
            "the pre-shrink gate refused a healthy store ({name})",
        );
        gated.push(name);
    }

    let before = dir_fingerprint(&store_dir)?;
    let probes = if sqlite3_available() {
        let mut refusals = Vec::new();
        for (name, _) in super::iter_checkpoint_stores() {
            let store = super::store_db_path(&root, name);
            for (kind, sql) in PROBES {
                refusals.push(format!("{name} {kind}: {}", probe_store(&store, sql)?));
            }
        }
        refusals.join("\n")
    } else {
        "foreign-client probes SKIPPED: no stock sqlite3 on PATH".to_string()
    };
    let after = dir_fingerprint(&store_dir)?;
    ensure!(
        before == after,
        "the store file set (or a main store file) changed under the foreign probes:\n  \
         before: {before:?}\n  after:  {after:?}",
    );

    Ok(format!(
        "store-lock check: ok on {}\nsnapshot: {}\npre-shrink gate allowed on {}\n{probes}\nstore directory unchanged ({})",
        std::env::consts::OS,
        snapshot.display(),
        gated.join(", "),
        store_dir.display(),
    ))
}

/// One store-directory entry: the name of every entry, plus size and mtime for the MAIN files.
#[derive(Debug, PartialEq)]
struct EntryFingerprint {
    name: String,
    size: Option<u64>,
    mtime: Option<std::time::SystemTime>,
}

/// Path-based fingerprint of a store directory, metadata only — it must never open a store file,
/// since opening and closing one is exactly the regression the check exists to catch. Sidecars
/// carry no size/mtime, so the service's own `-wal` writes cannot look like a foreign write; a
/// foreign client is caught by the name set and by the main files' size+mtime.
fn dir_fingerprint(dir: &Path) -> Result<Vec<EntryFingerprint>> {
    let mut fingerprint = Vec::new();
    for entry in std::fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let entry = entry?;
        let metadata = entry.metadata()?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let main = Path::new(&name).extension().is_some_and(|e| e == "db");
        let (size, mtime) = if main {
            (Some(metadata.len()), metadata.modified().ok())
        } else {
            (None, None)
        };
        fingerprint.push(EntryFingerprint { name, size, mtime });
    }
    fingerprint.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(fingerprint)
}

#[cfg(test)]
mod tests {
    use std::os::fd::AsRawFd;

    use super::*;
    use crate::util::UnwrapPoison;

    /// Marker for the spawned child: it runs the check instead of the suite's tests.
    const CHILD_ENV: &str = "MAHBOT_STORE_LOCK_CHECK_CHILD";

    /// Child mode for [`a_store_held_by_another_process_refuses_the_boot`]: boots the store
    /// bring-up against the `HOME` the driver prepared.
    const BOOT_CHILD_ENV: &str = "MAHBOT_STORE_BOOT_CHILD";

    /// A command for one of the child modes, with `HOME` at the hermetic root the driver prepared.
    fn child(home: &tempfile::TempDir) -> Command {
        let mut command = Command::new(std::env::current_exe().expect("test binary path"));
        command.env("HOME", home.path());
        command
    }

    /// How long a child may run before it is killed: each one boots or refuses in seconds, and the
    /// harness must never wait on one that wedged — these drivers hold the blocking env lock while
    /// it runs, so a stuck child would park every later test that needs the same lock.
    const CHILD_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

    /// Run `command` to completion, collecting its output like [`Command::output`] but killing it at
    /// [`CHILD_TIMEOUT`] so a wedged child fails the test instead of hanging the run.
    fn bounded_output(command: &mut Command) -> std::process::Output {
        fn drain(stream: impl std::io::Read + Send + 'static) -> std::thread::JoinHandle<Vec<u8>> {
            let mut stream = stream;
            std::thread::spawn(move || {
                let mut buf = Vec::new();
                let _ = std::io::Read::read_to_end(&mut stream, &mut buf);
                buf
            })
        }

        let mut child = command
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn the child");
        let stdout = drain(child.stdout.take().expect("piped stdout"));
        let stderr = drain(child.stderr.take().expect("piped stderr"));
        let deadline = std::time::Instant::now() + CHILD_TIMEOUT;
        let mut timed_out = false;
        let status = loop {
            if let Some(status) = child.try_wait().expect("poll the child") {
                break status;
            }
            if std::time::Instant::now() >= deadline {
                timed_out = true;
                let _ = child.kill();
                break child.wait().expect("reap the killed child");
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        };
        let output = std::process::Output {
            status,
            stdout: stdout.join().expect("join the stdout reader"),
            stderr: stderr.join().expect("join the stderr reader"),
        };
        assert!(
            !timed_out,
            "the child did not finish within {CHILD_TIMEOUT:?}:\n{}",
            child_text(&output)
        );
        output
    }

    /// The open-lock retry policy the boot child runs under: one retry a hundredth of a second
    /// after the first try, instead of the production ten retries half a second apart. The child
    /// is this test binary, so `db::open_lock_retry_policy` reads these; what the test asserts is
    /// the refusal, and the retry logic itself stays covered at the production policy by its own
    /// unit tests (`db::the_open_lock_retry_policy_is_ten_retries_half_a_second_apart`).
    const BOOT_CHILD_OPEN_LOCK_RETRIES: &str = "1";
    const BOOT_CHILD_OPEN_LOCK_RETRY_MS: &str = "10";

    /// Run the store bring-up in a child: creates the stores on a fresh root, and must refuse a
    /// root whose store another process holds.
    fn boot_stores(home: &tempfile::TempDir) -> std::process::Output {
        let mut command = child(home);
        command
            .args(["--ignored", "--nocapture", "store_boot_child"])
            .env(BOOT_CHILD_ENV, "1")
            .env(
                crate::db::ENV_OPEN_LOCK_RETRIES,
                BOOT_CHILD_OPEN_LOCK_RETRIES,
            )
            .env(
                crate::db::ENV_OPEN_LOCK_RETRY_MS,
                BOOT_CHILD_OPEN_LOCK_RETRY_MS,
            );
        bounded_output(&mut command)
    }

    /// The `core.db*` entries of a store directory (see [`dir_fingerprint`]).
    fn core_family(dir: &Path) -> Result<Vec<EntryFingerprint>> {
        Ok(dir_fingerprint(dir)?
            .into_iter()
            .filter(|entry| entry.name.starts_with("core.db"))
            .collect())
    }

    /// The child's stdout and stderr as one string (the harness reports a panicking test on
    /// stderr).
    fn child_text(output: &std::process::Output) -> String {
        format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        )
    }

    /// Take the engine's own lock on `store` (fcntl `F_SETLK`, `F_WRLCK`, whole file) and
    /// return the descriptor that owns it, so the lock lives until the file is dropped. This
    /// process never boots the stores, which makes it the foreign process a boot must refuse.
    fn hold_store_lock(store: &Path) -> std::fs::File {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(store)
            .expect("open the store to lock");
        let mut lock: libc::flock = unsafe { std::mem::zeroed() };
        lock.l_type = libc::c_short::try_from(libc::F_WRLCK).expect("F_WRLCK fits a c_short");
        lock.l_whence = libc::c_short::try_from(libc::SEEK_SET).expect("SEEK_SET fits a c_short");
        // `l_start`/`l_len` stay 0: from the start of the file to its end, the
        // same range the engine locks.
        let locked = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_SETLK, &lock) };
        assert_eq!(
            locked,
            0,
            "taking the store lock failed: {}",
            std::io::Error::last_os_error()
        );
        file
    }

    /// The check as the project's tests run it: a separate process is the whole point (a
    /// process cannot observe its own record locks), so this re-executes the test binary with
    /// the marker set and asserts on the evidence the child prints. The filter names
    /// [`store_lock_check_child`]; a rename would make the child run nothing and this driver
    /// fail on the missing evidence line.
    #[test]
    fn live_stores_stay_locked_for_a_foreign_client() {
        // The child inherits this process's environment, so hold the env lock
        // for the whole run: `util::test::set_env_var` callers take that same
        // lock, and a change set at the wrong instant would boot the child
        // under it.
        let _env = crate::util::test::env_lock().lock().unwrap_poison();
        let home = tempfile::TempDir::new().expect("hermetic home");
        let mut command = child(&home);
        command
            .args(["--ignored", "--nocapture", "store_lock_check_child"])
            .env(CHILD_ENV, "1");
        let output = bounded_output(&mut command);
        let text = child_text(&output);
        assert!(
            output.status.success(),
            "store-lock check failed ({}):\n{text}",
            output.status,
        );
        assert!(
            text.contains("store-lock check: ok"),
            "the separate process must report the check's evidence:\n{text}"
        );
    }

    /// The other half of the guarantee, end to end across two processes: while another process
    /// holds the engine's own lock on a store's main file, bring-up must refuse — not
    /// quarantine or replace what it cannot open — and record the refusal on the
    /// boot-diagnostic channel.
    #[test]
    fn a_store_held_by_another_process_refuses_the_boot() {
        let _env = crate::util::test::env_lock().lock().unwrap_poison();
        let home = tempfile::TempDir::new().expect("hermetic home");
        let created = boot_stores(&home);
        let text = String::from_utf8_lossy_owned(created.stdout);
        assert!(
            created.status.success(),
            "the stores must be created first:\n{text}"
        );

        let store_dir = home.path().join(".mahbot/db");
        // Held for the rest of the test (POSIX record locks live until the
        // descriptor is closed): this process is the foreign one, since only the
        // boot children ever open these stores.
        let _holder = hold_store_lock(&store_dir.join("core.db"));

        let before = core_family(&store_dir).expect("fingerprint the core store");
        let refused = boot_stores(&home);
        let text = child_text(&refused);
        assert!(
            !refused.status.success(),
            "a store another process holds must refuse the boot:\n{text}"
        );
        assert!(
            text.to_lowercase().contains("locked"),
            "the refusal must name the lock, not something else:\n{text}"
        );
        assert!(
            text.contains("refusing to start: a store is locked by another process"),
            "the refusal must be RECORDED on the boot-diagnostic channel (stderr), not only \
             returned to the GUI:\n{text}"
        );
        assert_eq!(
            before,
            core_family(&store_dir).expect("fingerprint the core store"),
            "a store that cannot be opened must be left exactly as it is",
        );
    }

    /// A store file that exists but is unusable refuses the boot before either store is opened: the
    /// logs store is never created, the unusable file is left byte-for-byte and
    /// timestamp-for-timestamp as it was, and the refusal lands in the storage root's durable
    /// record.
    #[test]
    fn an_unusable_store_file_refuses_the_boot() {
        let _env = crate::util::test::env_lock().lock().unwrap_poison();
        let home = tempfile::TempDir::new().expect("hermetic home");
        let root = home.path().join(".mahbot");
        let store_dir = root.join("db");
        std::fs::create_dir_all(&store_dir).expect("create the store dir");
        // A present but empty data file: not a recoverable state, and the boot
        // must refuse rather than back the journal into it or build a schema.
        std::fs::write(store_dir.join("core.db"), []).expect("write the empty store");
        let before = core_family(&store_dir).expect("fingerprint the core store");

        let refused = boot_stores(&home);
        let text = child_text(&refused);
        assert!(
            !refused.status.success(),
            "an unusable store file must refuse the boot:\n{text}"
        );
        assert!(
            text.contains("refusing to start: store 'core' is not usable"),
            "the refusal must name the store and the reason:\n{text}"
        );
        assert!(
            !store_dir.join("logs.db").exists(),
            "the gate must run before the logs store is opened — nothing may be created",
        );
        assert_eq!(
            before,
            core_family(&store_dir).expect("fingerprint the core store"),
            "the refused store must be left completely untouched",
        );
        let record = std::fs::read_to_string(root.join("error.log")).expect("error.log");
        assert!(
            record.contains("MahBot start-up refusal")
                && record.contains("store: core")
                && record.contains("the data file is empty"),
            "the refusal must be recorded durably:\n{record}"
        );
    }

    /// A store the process cannot read refuses the boot like any other unusable file, recorded
    /// as environment-caused: the file is intact and the cause outside it, so it must never be
    /// filed as damage. Skipped as root, where mode 000 denies nothing.
    #[test]
    fn an_unreadable_store_file_refuses_the_boot_as_an_environment_cause() {
        use std::os::unix::fs::PermissionsExt;

        if unsafe { libc::geteuid() } == 0 {
            println!("skipped: running as root, mode 000 does not deny access");
            return;
        }
        let _env = crate::util::test::env_lock().lock().unwrap_poison();
        let home = tempfile::TempDir::new().expect("hermetic home");
        let root = home.path().join(".mahbot");
        let store_dir = root.join("db");
        std::fs::create_dir_all(&store_dir).expect("create the store dir");
        // Long enough to carry a header (512 bytes), so the defect is the read and not the
        // size: a store the process may not open, not a damaged one.
        let core = store_dir.join("core.db");
        std::fs::write(&core, [0x42; 512]).expect("write the store");
        std::fs::set_permissions(&core, std::fs::Permissions::from_mode(0o000))
            .expect("make the store unreadable");
        let before = core_family(&store_dir).expect("fingerprint the core store");

        let refused = boot_stores(&home);
        let text = child_text(&refused);
        assert!(
            !refused.status.success(),
            "a store the process cannot read must refuse the boot:\n{text}"
        );
        assert!(
            text.contains("refusing to start: store 'core' is not usable"),
            "the refusal must name the store and the reason:\n{text}"
        );
        assert_eq!(
            before,
            core_family(&store_dir).expect("fingerprint the core store"),
            "the refused store must be left completely untouched",
        );
        let record = std::fs::read_to_string(root.join("error.log")).expect("error.log written");
        assert!(
            record.contains("MahBot start-up refusal")
                && record.contains("store: core")
                && record.contains(crate::db::failure_record::ENVIRONMENT_CAUSE),
            "a refusal caused by the environment must say so, never read as damage:\n{record}"
        );
    }

    /// Both physical stores unusable: the refusal names every one of them in the diagnostic
    /// output and in the durable record, and neither is touched.
    #[test]
    fn both_unusable_stores_are_named_in_the_durable_record() {
        let _env = crate::util::test::env_lock().lock().unwrap_poison();
        let home = tempfile::TempDir::new().expect("hermetic home");
        let root = home.path().join(".mahbot");
        let store_dir = root.join("db");
        std::fs::create_dir_all(&store_dir).expect("create the store dir");
        std::fs::write(store_dir.join("core.db"), []).expect("write the empty core store");
        std::fs::write(store_dir.join("logs.db"), [0x42; 128]).expect("write the bad logs store");
        let before = dir_fingerprint(&store_dir).expect("fingerprint the store dir");

        let refused = boot_stores(&home);
        let text = child_text(&refused);
        assert!(
            !refused.status.success(),
            "unusable stores must refuse the boot:\n{text}"
        );
        for store in ["core", "logs"] {
            assert!(
                text.contains(&format!("refusing to start: store '{store}' is not usable")),
                "the refusal must name the {store} store:\n{text}"
            );
        }
        let record = std::fs::read_to_string(root.join("error.log")).expect("error.log");
        assert!(
            record.contains("store: core") && record.contains("store: logs"),
            "the durable record must name both damaged stores:\n{record}"
        );
        assert_eq!(
            before,
            dir_fingerprint(&store_dir).expect("fingerprint the store dir"),
            "both refused stores must be left completely untouched",
        );
    }

    /// Boots the stores for the child's `HOME` — the setup and refusal half of
    /// [`a_store_held_by_another_process_refuses_the_boot`].
    #[test]
    #[ignore = "driven by a_store_held_by_another_process_refuses_the_boot"]
    fn store_boot_child() {
        if std::env::var_os(BOOT_CHILD_ENV).is_none() {
            return;
        }
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("current-thread runtime");
        let booted = runtime.block_on(async {
            crate::config::load_or_init().await?;
            crate::boot::open_stores().await.map(|_| ())
        });
        match booted {
            Ok(()) => println!("store boot: ok"),
            Err(e) => panic!("store boot FAILED: {e:#}"),
        }
    }

    /// Runs in the spawned child only; `#[ignore]` keeps it out of an ordinary test run, where
    /// the driver above is the entry point.
    #[test]
    #[ignore = "driven by the driver above, in a child process"]
    fn store_lock_check_child() {
        if std::env::var_os(CHILD_ENV).is_none() {
            return; // `--ignored` by hand: there is nothing to check
        }
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("current-thread runtime");
        let evidence = runtime
            .block_on(verify())
            .unwrap_or_else(|e| panic!("store-lock check FAILED: {e:#}"));
        println!("{evidence}");
    }
}
