//! Cross-process verification of the store locks: that the service holds them and refuses to run
//! without them. Whole-file record locks belong to the taking process, so only a foreign client can
//! observe one. [`verify`] boots the real stores through [`crate::boot::open_stores`] (the daemon's
//! own order), drives the paths that used to lose the lock, then has a stock `sqlite3` read and
//! write each main file: both must be refused as locked and the fingerprint unchanged — the lock is
//! on the MAIN file, one left only on a `-wal` would not show. While a foreign process holds a
//! store's lock, bring-up must refuse — not quarantine or replace what it cannot open — and record
//! it on the boot-diagnostic channel. The pre-shrink gate
//! ([`crate::db::shrink_gate::shrink_allowed`]) is another path that must not cost the lock: it is
//! run on every live store through that store's maintenance connection, and the probes prove the
//! lock survived it. Unix-only; the probes need the stock `sqlite3` CLI and are skipped without it.

use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result, ensure};

use crate::db::test_support::{PROBES, probe_store, sqlite3_available};

/// Bound on the settle passes [`verify`] spends emptying the change record.
const DRAIN_SETTLE_PASSES: usize = 8;

/// Boot the real stores, exercise the inspection and snapshot paths, then prove every store locked.
async fn verify() -> Result<String> {
    crate::config::load_or_init().await?;
    let root = crate::config::CONFIG
        .try_storage_root()
        .context("verify: config::load_or_init() did not set the storage root")?;
    // Boots real stores — migrating them and possibly quarantining family files — so only a fresh
    // hermetic root: `db` is created by the first store open and nothing else, so it marks
    // someone's install.
    let store_dir = super::store_dir(&root);
    ensure!(
        !store_dir.exists(),
        "refusing to run against an existing store root ({}) — this check writes to the \
         root it is given and must be pointed at a fresh hermetic $HOME",
        store_dir.display(),
    );
    // The daemon's own bring-up, verbatim, so a boot-order change cannot weaken this check.
    crate::boot::open_stores().await?;

    // The real snapshot path, here to exercise it: an in-process open would still succeed, it would
    // just cost the lock.
    let conn = super::DOMAIN_CONN
        .get()
        .context("the consolidated store connection is not initialized")?;
    let snapshot = super::snapshot_store_via_engine(
        conn,
        &super::store_db_path(&root, super::CONSOLIDATED_DB_NAME),
    )
    .await?;

    // Settle both background writers: either landing in the probe window would move a main file
    // under the fingerprint. Neither stops the other's timer — what they establish is the state at
    // this moment.
    crate::logs::flush_log_writer().await;
    // One pass consumes a batch; a store that keeps producing changes must not hold the probe off.
    for _ in 0..DRAIN_SETTLE_PASSES {
        let consumed = crate::db::cdc::drain_once(conn)
            .await
            .context("the change drainer could not be settled before the foreign probes")?;
        if consumed == 0 {
            break;
        }
    }

    // The inspection round runs last on purpose: it folds the settled WAL right before the probe,
    // so the auto-checkpoint cannot move a store inside the window.
    for _ in 0..3 {
        crate::db::checkpoint::periodic_checkpoint_and_verify().await;
    }

    // The pre-shrink gate must not cost the lock either: it runs through the store's own
    // maintenance connection.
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

/// One directory entry: the name, plus size and mtime for MAIN files.
#[derive(Debug, PartialEq)]
struct EntryFingerprint {
    name: String,
    size: Option<u64>,
    mtime: Option<std::time::SystemTime>,
}

/// Metadata-only fingerprint: it must never open a store file, which is exactly the regression it
/// catches. Sidecars carry no size/mtime, so the service's own `-wal` writes cannot look foreign.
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

    /// Child mode: boots the bring-up against the driver's `HOME`.
    const BOOT_CHILD_ENV: &str = "MAHBOT_STORE_BOOT_CHILD";

    fn child(home: &tempfile::TempDir) -> Command {
        let mut command = Command::new(std::env::current_exe().expect("test binary path"));
        command.env("HOME", home.path());
        command
    }

    /// How long a child may run: the drivers hold the blocking env lock, so a stuck child would
    /// park every later test needing it.
    const CHILD_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

    /// Like [`Command::output`], but kills the child at [`CHILD_TIMEOUT`] so a wedged one fails the
    /// test.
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

    /// The boot child's open-lock retry policy: one retry 10 ms after the first, instead of the
    /// production ten half a second apart.
    const BOOT_CHILD_OPEN_LOCK_RETRIES: &str = "1";
    const BOOT_CHILD_OPEN_LOCK_RETRY_MS: &str = "10";

    /// Run the bring-up in a child: creates the stores on a fresh root, refuses one another process
    /// holds.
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

    /// The `core.db*` entries of a store directory.
    fn core_family(dir: &Path) -> Result<Vec<EntryFingerprint>> {
        Ok(dir_fingerprint(dir)?
            .into_iter()
            .filter(|entry| entry.name.starts_with("core.db"))
            .collect())
    }

    /// The child's stdout and stderr as one string.
    fn child_text(output: &std::process::Output) -> String {
        format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        )
    }

    /// Take the engine's own lock on `store` (fcntl `F_SETLK`, `F_WRLCK`, whole file) and keep the
    /// descriptor: this process never boots the stores, so it is the foreign one.
    fn hold_store_lock(store: &Path) -> std::fs::File {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(store)
            .expect("open the store to lock");
        let mut lock: libc::flock = unsafe { std::mem::zeroed() };
        lock.l_type = libc::c_short::try_from(libc::F_WRLCK).expect("F_WRLCK fits a c_short");
        lock.l_whence = libc::c_short::try_from(libc::SEEK_SET).expect("SEEK_SET fits a c_short");
        // `l_start`/`l_len` stay 0: the whole file, the range the engine locks.
        let locked = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_SETLK, &lock) };
        assert_eq!(
            locked,
            0,
            "taking the store lock failed: {}",
            std::io::Error::last_os_error()
        );
        file
    }

    /// A process cannot observe its own record locks, so this re-executes the test binary and
    /// asserts on the evidence the child prints; the filter names [`store_lock_check_child`].
    #[test]
    fn live_stores_stay_locked_for_a_foreign_client() {
        // The child inherits this environment, so hold the env lock `set_env_var` callers take.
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

    /// The other half: while another process holds a store's lock, bring-up must refuse — not
    /// quarantine or replace what it cannot open — and record it on the boot channel.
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
        // Held for the rest of the test: POSIX record locks live until the descriptor closes.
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

    /// Boots the stores for the child's `HOME`.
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

    /// Runs in the spawned child only.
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
