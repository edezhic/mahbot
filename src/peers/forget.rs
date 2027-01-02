//! Forgetting a paired peer: erase the library's records, the product's stored records and the
//! files kept for the pair, with in-flight pairing work fenced off so nothing recreates the peer
//! after it is gone. The conversation history stays, and the other side is not notified.

use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

use anyhow::Context as _;
use mahbot_peers::identity::Fingerprint;
use mahbot_peers::peer::Machine;

use super::attachments;
use super::engine::{ForgetGate, PeersEngine};
use super::inbound;
use super::rights;
use super::store::{self, ForgetCleanup};

/// What one forget came to.
pub(crate) enum ForgetOutcome {
    Forgotten,
    StorageFailure,
}

/// Why a pair erase stopped.
pub(crate) enum EraseFailure {
    /// The library erase did not run; the pair and its pending cleanup stay for a retry.
    Library(anyhow::Error),
    /// The library pair is gone but the product cleanup still owes a pass.
    Product(anyhow::Error),
}

impl EraseFailure {
    pub(crate) fn error(&self) -> &anyhow::Error {
        match self {
            Self::Library(error) | Self::Product(error) => error,
        }
    }
}

/// Permanently forget one paired peer on this machine: the library's pair and records, the
/// product's rows, and every file kept for the pair. A failure leaves the product's rows and files
/// for a retry; a library side already forgotten converges on the product cleanup.
pub(crate) async fn forget_peer(
    engine: &Arc<PeersEngine>,
    fingerprint: &Fingerprint,
    gate: ForgetGate,
) -> ForgetOutcome {
    let fp = fingerprint.to_string();
    gate.check_peer(&fp);
    // The caller holds the peer's forget gate before the machine-open lock a temporary machine
    // takes; a listener open waiting on the machine-open lock never waits on a forget gate, so the
    // two locks cannot deadlock.
    let machine = match engine.local_machine().await {
        Ok(machine) => machine,
        Err(error) => {
            tracing::warn!(
                peer = %fp,
                error = %error,
                "opening a machine to forget the peer failed"
            );
            return ForgetOutcome::StorageFailure;
        }
    };
    // Wait for acceptances already inserting this peer's rows, then fence new ones out until
    // cleanup finishes. Acceptance refuses a held fence instead of waiting, so the bridge worker
    // stays free for the library callbacks a forget emits.
    let accept_gate = engine.fence().accept_gate(&fp);
    let _accept = accept_gate.write().await;
    let mark = engine.fence().mark_forgotten(&fp);
    let erased = erase_pair_locked(engine, machine.machine(), fingerprint, &gate).await;
    // Drop the machine explicitly so a temporary listener-less machine closes its socket and tasks
    // before the caller reports the forget done.
    drop(machine);
    if let Err(error) = erased {
        if matches!(&error, EraseFailure::Product(_)) {
            mark.commit();
        }
        tracing::warn!(
            peer = %fp,
            error = %format!("{:#}", error.error()),
            "forgetting a peer failed"
        );
        return ForgetOutcome::StorageFailure;
    }
    mark.commit();
    ForgetOutcome::Forgotten
}

/// Retry the durable cleanup a peer still owes under the forget gate the caller holds, re-reading
/// its marker under that gate so a stale value cannot act on a freshly re-paired peer. An
/// `ErasePair` cleanup waits while a pairing ceremony with this peer is in flight (the ceremony
/// finishes it: it erases a stale pair or reconciles a fresh one), so a fresh pairing is never
/// erased. Logs a failure and leaves the marker for the next reconcile pass; returns whether the
/// cleanup finished.
pub(crate) async fn retry_cleanup_locked(
    engine: &PeersEngine,
    machine: &Arc<Machine>,
    fingerprint: &Fingerprint,
    gate: &ForgetGate,
) -> bool {
    let fp = fingerprint.to_string();
    gate.check_peer(&fp);
    let pending = match store::forget_cleanup(&engine.conn, &fp).await {
        Ok(Some(pending)) => pending,
        Ok(None) => return true,
        Err(error) => {
            tracing::warn!(
                peer = %fp,
                error = %error,
                "reading a peer's forget cleanup failed"
            );
            return false;
        }
    };
    if pending == ForgetCleanup::ErasePair && engine.fence().pairing_for(&fp) {
        return false;
    }
    run_cleanup_locked(engine, machine, fingerprint, pending, gate).await
}

/// Run one cleanup pass under the caller's forget gate and the accept write gate so a new
/// delivery cannot slip in while files and rows are removed. Logs a failure and leaves the marker
/// for the next reconcile pass; returns whether the cleanup finished.
pub(crate) async fn run_cleanup_locked(
    engine: &PeersEngine,
    machine: &Arc<Machine>,
    fingerprint: &Fingerprint,
    pending: ForgetCleanup,
    gate: &ForgetGate,
) -> bool {
    let fp = fingerprint.to_string();
    gate.check_peer(&fp);
    let accept_gate = engine.fence().accept_gate(&fp);
    let _accept = accept_gate.write().await;
    let result = match pending {
        ForgetCleanup::ErasePair => erase_pair_locked(engine, machine, fingerprint, gate).await,
        ForgetCleanup::Product => finish_product_cleanup(engine, &fp, gate)
            .await
            .map_err(EraseFailure::Product),
    };
    match result {
        Ok(()) => true,
        Err(error) => {
            tracing::warn!(
                peer = %fp,
                error = %format!("{:#}", error.error()),
                "retrying a forgotten peer's cleanup failed; reconcile will retry"
            );
            false
        }
    }
}

/// The shared erase path of a forget and a stale pairing, under the caller's forget gate: mark
/// the durable `ErasePair` cleanup before the library call so a failure or crash at any point
/// leaves reconcile retrying the erase instead of reconciling the pair, forget the library pair
/// (`NotPaired` converges on the product cleanup), then downgrade the marker to `Product` and
/// finish the product cleanup, whose purge also clears the marker.
async fn erase_pair_locked(
    engine: &PeersEngine,
    machine: &Arc<Machine>,
    fingerprint: &Fingerprint,
    gate: &ForgetGate,
) -> Result<(), EraseFailure> {
    let fp = fingerprint.to_string();
    gate.check_peer(&fp);
    store::mark_forget_cleanup(&engine.conn, &fp, ForgetCleanup::ErasePair)
        .await
        .map_err(EraseFailure::Library)?;
    adopt_legacy_outgoing(engine, machine, fingerprint).await?;
    let parsed = *fingerprint;
    PeersEngine::run_on_machine(machine.clone(), move |machine| {
        rights::forget_pair(machine.rights(), &parsed)
    })
    .await
    .map_err(EraseFailure::Library)?;
    engine.cancel_pending_for(&fp);
    // The library pair is gone; from here on the cleanup owes product work only, so an
    // interrupted pass retries the product cleanup instead of erasing a newly paired library
    // state.
    store::mark_forget_cleanup(&engine.conn, &fp, ForgetCleanup::Product)
        .await
        .map_err(EraseFailure::Product)?;
    finish_product_cleanup(engine, &fp, gate)
        .await
        .map_err(EraseFailure::Product)?;
    Ok(())
}

/// Attribute pre-130 outgoing rows that have no peer recorded: a row whose recorded wire id is
/// still in this peer's library queue belongs to the pair about to be forgotten, so the cleanup
/// plan finds its row and attachment folder. Runs before the library forget clears the queue.
async fn adopt_legacy_outgoing(
    engine: &PeersEngine,
    machine: &Arc<Machine>,
    fingerprint: &Fingerprint,
) -> Result<(), EraseFailure> {
    let parsed = *fingerprint;
    let envelopes = PeersEngine::run_on_machine(machine.clone(), move |machine| {
        machine
            .messages()
            .pending(&parsed)
            .map_err(|error| anyhow::anyhow!("reading the peer's queued messages failed: {error}"))
    })
    .await
    .map_err(EraseFailure::Library)?;
    let wire_ids: HashSet<String> = envelopes
        .into_iter()
        .map(|envelope| envelope.wire_id())
        .collect();
    store::adopt_legacy_outgoing(&engine.conn, &fingerprint.to_string(), &wire_ids)
        .await
        .map_err(EraseFailure::Library)
}

/// Finish the product-side half of a forget whose library pair is already gone under the forget
/// gate the caller holds: forget the peer from the reconciled set, clear the earlier pairing
/// notice's dedupe id, drop the held outcomes, remove the peer's files, then erase its rows and
/// clear its cleanup marker in one transaction. A failure leaves the rows and marker for a retry,
/// and the caller retries the whole pass before reconciling a re-paired peer.
async fn finish_product_cleanup(
    engine: &PeersEngine,
    fp: &str,
    gate: &ForgetGate,
) -> anyhow::Result<()> {
    gate.check_peer(fp);
    engine.clear_reconciled(fp);
    store::clear_pairing_notice_dedupe(&engine.conn, fp).await?;
    let bridge = engine.bridge.clone();
    let purge_peer = fp.to_string();
    tokio::task::spawn_blocking(move || bridge.purge_peer(&purge_peer))
        .await
        .context("the task purging the peer's held outcomes failed")?;
    let plan = store::peer_forget_plan(&engine.conn, fp)
        .await
        .context("reading a peer's stored records for forget failed")?;
    cleanup_files(engine.storage_root(), &plan).await?;
    store::purge_peer(&engine.conn, fp, &plan)
        .await
        .context("erasing a peer's stored records failed")?;
    Ok(())
}

/// Remove the files a peer's records owned: queued attachment copies, incoming uploads folders
/// and staging directories. A failure leaves the rows for a retry to finish. The library's own
/// hidden transfer partials are named by a scheme private to it, so leftovers are left to the
/// incoming directory's age sweep.
async fn cleanup_files(root: &Path, plan: &store::ForgetPlan) -> anyhow::Result<()> {
    let root = root.to_path_buf();
    let outgoing_ids = plan.outgoing_ids.clone();
    tokio::task::spawn_blocking(move || {
        for outgoing_id in &outgoing_ids {
            attachments::try_remove_outgoing_dir(&root, outgoing_id).with_context(|| {
                format!("removing the outgoing attachment folder {outgoing_id}")
            })?;
        }
        anyhow::Ok(())
    })
    .await
    .map_err(|error| anyhow::anyhow!("the outgoing attachment cleanup task failed: {error}"))??;
    for inbound_id in &plan.inbound_ids {
        inbound::try_clear_peer_uploads(&inbound::peer_upload_subdir(inbound_id))
            .await
            .with_context(|| format!("removing the uploads folder of {inbound_id}"))?;
    }
    for staging_dir in &plan.staging_dirs {
        inbound::try_discard_staging_dir(staging_dir)
            .await
            .with_context(|| format!("removing the staging folder {staging_dir}"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::peers::api::Api;
    use crate::peers::store;
    use mahbot_peers::identity::Fingerprint;

    async fn ready_engine() -> (Arc<PeersEngine>, tempfile::TempDir) {
        let (engine, tmp) = crate::peers::engine::test_engine().await;
        let machine = engine
            .open_machine(None)
            .await
            .expect("open the machine without a beacon");
        engine.set_machine(machine, 1, "https://example.invalid/beacon.json", false);
        (engine, tmp)
    }

    #[tokio::test]
    async fn forget_removes_the_pairs_records_files_and_notice_dedupe() {
        let (engine, tmp) = ready_engine().await;
        let root = engine.storage_root().to_path_buf();
        let fp = "aa".repeat(32);
        let other = "bb".repeat(32);
        let fingerprint = Fingerprint::from_hex(&fp).expect("fingerprint");
        let identity_before = engine.ready_machine().unwrap().identity().to_string();

        store::ensure_peer_row(&engine.conn, &fp).await.unwrap();
        store::update_peer(&engine.conn, &fp, Some("Alice"), Some("the other owner"))
            .await
            .unwrap();
        store::ensure_peer_row(&engine.conn, &other).await.unwrap();
        store::set_peer_messaging(&engine.conn, &other, true)
            .await
            .unwrap();
        store::record_peer_attempt(&engine.conn, &fp).await.unwrap();
        store::record_peer_attempt(&engine.conn, &other)
            .await
            .unwrap();

        // A queued outgoing message with its attachment copies, a legacy outgoing row referenced
        // only by an outcome, and an outcome row.
        let outgoing_ref = "outgoing-alice";
        let other_ref = "outgoing-other";
        let legacy_ref = "outgoing-legacy";
        store::insert_outgoing(&engine.conn, &fp, outgoing_ref, "hi", &[])
            .await
            .unwrap();
        store::insert_outgoing(&engine.conn, &other, other_ref, "hi other", &[])
            .await
            .unwrap();
        engine
            .conn
            .execute(
                "INSERT INTO peer_outgoing (id, text, state, created_at) \
                 VALUES (?1, 'legacy', 'queued', ?2)",
                crate::db::params![legacy_ref, crate::db::now()],
            )
            .await
            .unwrap();
        store::enqueue_outcome(&engine.conn, &fp, "wire-alice", outgoing_ref, "rights")
            .await
            .unwrap();
        store::enqueue_outcome(&engine.conn, &fp, "wire-legacy", legacy_ref, "rights")
            .await
            .unwrap();
        store::enqueue_outcome(&engine.conn, &other, "wire-other", other_ref, "rights")
            .await
            .unwrap();
        let peer_outgoing_dir = attachments::create_outgoing_dir(&root, outgoing_ref).unwrap();
        std::fs::write(peer_outgoing_dir.join("file.txt"), b"alice").unwrap();
        let other_outgoing_dir = attachments::create_outgoing_dir(&root, other_ref).unwrap();
        std::fs::write(other_outgoing_dir.join("file.txt"), b"other").unwrap();

        // The old pairing-completed notice row keeps its history but loses its dedupe id.
        store::insert_peer_notice(
            &engine.conn,
            "paired notice".to_string(),
            Some(format!("peer-paired:{fp}")),
        )
        .await
        .unwrap();
        let notice_rows = engine
            .conn
            .query(
                "SELECT id FROM messages WHERE inbound_id = ?1",
                crate::db::params![format!("peer-paired:{fp}")],
            )
            .await
            .unwrap();
        let old_notice_id: i64 = notice_rows[0].get(0).unwrap();

        // An incoming message with an unfinished preparation: staging dir and uploads folder.
        let wire_uuid = "123e4567-e89b-12d3-a456-426614174000";
        let inbound_id = format!("peer-in:{fp}:{wire_uuid}");
        let staging_name = format!("msg_peer_forget_{}", crate::generate_id());
        let staging_dir = crate::staging::root().join(&staging_name);
        std::fs::create_dir_all(&staging_dir).unwrap();
        std::fs::write(staging_dir.join("note.txt"), b"staged").unwrap();
        let work = serde_json::json!({
            crate::agent_messages::PREPARING_WORK_KEY: {
                "staging_dir": staging_name,
                "files": []
            }
        });
        assert!(
            store::insert_peer_inbound(
                &engine.conn,
                crate::agent_messages::peer_sender(&fp),
                "hello".to_string(),
                Some(work),
                inbound_id.clone(),
            )
            .await
            .unwrap()
            .is_some()
        );
        let upload_subdir = inbound::peer_upload_subdir(&inbound_id);
        let uploads_dir = crate::users::personal_workspace_path(crate::users::ADMIN_USER_NAME)
            .join(crate::users::UPLOADS_DIR)
            .join(&upload_subdir);
        std::fs::create_dir_all(&uploads_dir).unwrap();
        std::fs::write(uploads_dir.join("note.txt"), b"uploaded").unwrap();

        let gate = engine.fence().lock_forget_gate(&fp).await;
        let outcome = forget_peer(&engine, &fingerprint, gate).await;
        assert!(matches!(outcome, ForgetOutcome::Forgotten));

        assert!(
            store::peer_by_fingerprint(&engine.conn, &fp)
                .await
                .unwrap()
                .is_none()
        );
        let other_row = store::peer_by_fingerprint(&engine.conn, &other)
            .await
            .unwrap()
            .expect("the other peer stays");
        assert!(other_row.messaging);
        let outgoing_ids: Vec<String> = engine
            .conn
            .query("SELECT id FROM peer_outgoing ORDER BY id", ())
            .await
            .unwrap()
            .iter()
            .map(|row| row.get::<String>(0).unwrap())
            .collect();
        assert_eq!(outgoing_ids, vec![other_ref.to_string()]);
        let outcomes: i64 = engine
            .conn
            .query(
                "SELECT COUNT(*) FROM peer_outcomes WHERE peer = ?1",
                crate::db::params![fp.clone()],
            )
            .await
            .unwrap()[0]
            .get(0)
            .unwrap();
        assert_eq!(outcomes, 0);
        let attempts: i64 = engine
            .conn
            .query(
                "SELECT COUNT(*) FROM peer_attempts WHERE peer = ?1",
                crate::db::params![fp.clone()],
            )
            .await
            .unwrap()[0]
            .get(0)
            .unwrap();
        assert_eq!(attempts, 0);
        let other_attempts: i64 = engine
            .conn
            .query(
                "SELECT COUNT(*) FROM peer_attempts WHERE peer = ?1",
                crate::db::params![other],
            )
            .await
            .unwrap()[0]
            .get(0)
            .unwrap();
        assert_eq!(other_attempts, 1);

        let notice = engine
            .conn
            .query(
                "SELECT text, inbound_id FROM messages WHERE id = ?1",
                crate::db::params![old_notice_id],
            )
            .await
            .unwrap();
        assert_eq!(
            notice.len(),
            1,
            "the old pairing notice row stays as history"
        );
        assert_eq!(notice[0].get::<String>(0).unwrap(), "paired notice");
        assert_eq!(notice[0].get::<Option<String>>(1).unwrap(), None);

        let incoming: i64 = engine
            .conn
            .query(
                "SELECT COUNT(*) FROM messages WHERE inbound_id = ?1",
                crate::db::params![inbound_id],
            )
            .await
            .unwrap()[0]
            .get(0)
            .unwrap();
        assert_eq!(incoming, 1, "incoming conversation history stays");

        assert!(!peer_outgoing_dir.exists());
        assert!(!uploads_dir.exists());
        assert!(!staging_dir.exists());
        assert!(other_outgoing_dir.exists(), "another peer's files stay");
        assert_eq!(
            engine.ready_machine().unwrap().identity().to_string(),
            identity_before,
            "the machine identity is untouched"
        );
        drop(tmp);
    }

    #[tokio::test]
    async fn not_paired_with_a_product_row_converges_and_reports_exact_wording() {
        let (engine, _tmp) = ready_engine().await;
        let fp = "cc".repeat(32);
        store::ensure_peer_row(&engine.conn, &fp).await.unwrap();
        store::update_peer(&engine.conn, &fp, Some("Alice"), None)
            .await
            .unwrap();
        store::mark_forget_cleanup(&engine.conn, &fp, ForgetCleanup::Product)
            .await
            .unwrap();
        let api = Api::for_engine(&engine);
        let answer = api.forget("Alice").await.unwrap();
        assert_eq!(
            answer,
            "Forgot Alice — the pair and its stored records on this machine are gone. The other \
             side is not notified; pairing again later starts fresh."
        );
        assert!(
            store::peer_by_fingerprint(&engine.conn, &fp)
                .await
                .unwrap()
                .is_none()
        );
        assert!(
            store::forget_cleanup(&engine.conn, &fp)
                .await
                .unwrap()
                .is_none(),
            "the product purge clears the cleanup marker with the rows"
        );

        let error = api.forget("nobody").await.unwrap_err().to_string();
        assert_eq!(
            error,
            "no paired peer 'nobody' — `peers list` shows the paired peers by name and \
             fingerprint"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_file_cleanup_failure_is_reported_and_a_retry_finishes_the_cleanup() {
        use std::os::unix::fs::PermissionsExt as _;

        let (engine, tmp) = ready_engine().await;
        let root = engine.storage_root().to_path_buf();
        let fp = "ff".repeat(32);
        store::ensure_peer_row(&engine.conn, &fp).await.unwrap();
        store::update_peer(&engine.conn, &fp, Some("Alice"), None)
            .await
            .unwrap();
        let outgoing_ref = "outgoing-alice";
        store::insert_outgoing(&engine.conn, &fp, outgoing_ref, "hi", &[])
            .await
            .unwrap();
        let outgoing_dir =
            attachments::create_outgoing_dir(&root, outgoing_ref).expect("outgoing dir");
        std::fs::write(outgoing_dir.join("file.txt"), b"alice").unwrap();
        std::fs::set_permissions(&outgoing_dir, std::fs::Permissions::from_mode(0o500))
            .expect("lock the outgoing folder");

        let api = Api::for_engine(&engine);
        let error = api.forget("Alice").await.unwrap_err().to_string();
        assert_eq!(
            error,
            "could not forget Alice — storage failure; try `forget` again."
        );
        assert!(
            store::peer_by_fingerprint(&engine.conn, &fp)
                .await
                .unwrap()
                .is_some(),
            "the product row stays for the retry"
        );
        assert!(outgoing_dir.exists());

        std::fs::set_permissions(&outgoing_dir, std::fs::Permissions::from_mode(0o700))
            .expect("unlock the outgoing folder");
        let answer = api.forget("Alice").await.unwrap();
        assert!(answer.starts_with("Forgot Alice"), "{answer}");
        assert!(
            store::peer_by_fingerprint(&engine.conn, &fp)
                .await
                .unwrap()
                .is_none()
        );
        assert!(!outgoing_dir.exists());
        drop(tmp);
    }

    #[tokio::test]
    async fn a_pairing_attempt_alone_is_not_a_forget_leftover() {
        let (engine, _tmp) = ready_engine().await;
        let fp = "ab".repeat(32);
        store::record_peer_attempt(&engine.conn, &fp).await.unwrap();
        assert!(
            !store::peer_has_records(&engine.conn, &fp).await.unwrap(),
            "a fresh ceremony's attempt row does not trigger forget cleanup"
        );
        engine.shutdown_now();
    }
}
