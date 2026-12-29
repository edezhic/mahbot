//! The intake ledger: the product's durable record of what a channel's inbound stream handed over.
//!
//! At-least-once, deduplicated by this record and not by a stream position: an update is written
//! here before the intake acknowledges it or lets it go, and only an event the record holds is
//! handed on. A held event is settled only once the pipeline has durably accepted the message it
//! carried, so a stop between the hand-over and that write leaves it for the next run. Telegram
//! confirms a prefix of its stream per poll, so an event whose record cannot be written stays
//! unconfirmed and is offered again.
//!
//! A row holds the update itself, never an attachment's bytes, and drops the payload once the event
//! is resolved, keeping only the decision, so a re-offer after a restart is recognised as dealt
//! with — except an event closed because nothing in it could be read, whose body is kept for the
//! whole retention window ([`Intake::settle_keeping_payload`]). A row is keyed by the event's
//! `update_id` and the bot account's own identity, so a rotated token still recovers. A run takes
//! over only events it is not itself handling, and leaves one it cannot decide about now held,
//! payload and all; a replaced listener's frame is awaited first (`stop_listeners`), so what it is
//! still handing on is never taken over.

use anyhow::Result;
use serde_json::Value;
use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use crate::channels::BurstRecord;
use crate::db;

crate::define_store! {
    pub(crate) static INTAKE_LEDGER: IntakeLedgerStore,
    expect = "INTAKE_LEDGER not initialized — call init_all_stores() first",
}

/// How long a row is kept, in either state: long enough that an update the platform still holds
/// unconfirmed (roughly a day) comes back recognised as done, far short of the week after which
/// `update_id` is reused. A held row is kept because its payload is what a later run takes the
/// event up from, but a row held past the bound is swept and its event dropped.
pub(crate) const RETENTION_HOURS: i64 = 48;

/// The `telegram_intake.state` value of an event that is held and not settled.
const IN_PROGRESS: &str = "in_progress";

/// The `telegram_intake.state` value of a settled event — handed on, or deliberately not answered.
const DONE: &str = "done";

const BURST_RETENTION_DAYS: i64 = 30;

impl IntakeLedgerStore {
    /// Drop every recorded event and burst. Switching Bot API server invalidates the whole record:
    /// the two servers number updates independently, so a row from one would make a fresh event of
    /// the other's look handled. Called only after the listener has drained. `channel` names whose
    /// events these are; the purge is the whole ledger's because it holds one channel's events
    /// today — a second channel's stage scopes it.
    pub(crate) async fn purge_all(&self, channel: &str) -> Result<()> {
        tracing::info!(
            channel,
            "intake ledger: clearing every recorded event and burst"
        );
        self.conn
            .execute("DELETE FROM telegram_intake", db::params![])
            .await?;
        self.conn
            .execute("DELETE FROM telegram_bursts", db::params![])
            .await?;
        // A changed Bot API server renumbers update ids, so the old Telegram inbound identities no
        // longer deduplicate anything: reset only those (chat API keys and GUI ids stay).
        self.conn
            .execute(
                "UPDATE messages SET inbound_id = NULL WHERE inbound_id LIKE 'inbound:telegram:%'",
                db::params![],
            )
            .await?;
        Ok(())
    }

    /// Drop rows older than the retention bound: a resolved row ages from its decision, a held one
    /// from its arrival, so a row no run settled does not outlive the record. This is the
    /// process-wide sweep, the one operation not scoped to a listener's account.
    pub(crate) async fn age_out(&self, channel: &str) -> Result<u64> {
        let cutoff = (chrono::Utc::now() - chrono::Duration::hours(RETENTION_HOURS)).to_rfc3339();
        let events = self
            .conn
            .execute(
                "DELETE FROM telegram_intake WHERE COALESCE(decided_at, created_at) < ?1",
                db::params![cutoff],
            )
            .await?;
        let bursts = self
            .conn
            .execute(
                "DELETE FROM telegram_bursts WHERE released_at < ?1",
                db::params![
                    (chrono::Utc::now() - chrono::Duration::days(BURST_RETENTION_DAYS))
                        .to_rfc3339()
                ],
            )
            .await?;
        let dropped = events + bursts;
        if dropped > 0 {
            tracing::debug!(channel, dropped, "intake ledger: aged rows out");
        }
        Ok(dropped)
    }
}

/// Drop every recorded event and burst — see [`IntakeLedgerStore::purge_all`].
pub(crate) async fn purge_all(channel: &str) -> Result<()> {
    store().purge_all(channel).await
}

impl IntakeLedgerStore {
    /// Settle these events for `account_id` once the pipeline has durably accepted them, regardless
    /// of the listener run that originally claimed them.
    pub(crate) async fn settle_events(&self, account_id: &str, ids: &[i64]) -> Result<()> {
        self.resolve_events(account_id, ids, false).await
    }

    /// Return these events to the record unclaimed for `account_id`, so a later poll takes them up
    /// again after a transient failure left the message unhandled. Only rows still claimed by
    /// `claim` are released: an older task never clears a newer claim. Without a claim only
    /// unclaimed in-progress rows are released; a claimed row is left to its claim holder. The
    /// payload stays — it is what the retry reads.
    pub(crate) async fn release_events(
        &self,
        account_id: &str,
        claim: Option<&str>,
        ids: &[i64],
    ) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let mut values = Vec::with_capacity(ids.len() + 3);
        values.push(db::Value::from(account_id));
        values.push(db::Value::from(IN_PROGRESS));
        let claim_filter = if let Some(claim) = claim {
            values.push(db::Value::from(claim));
            "AND claimed_by = ? "
        } else {
            "AND claimed_by IS NULL "
        };
        values.extend(ids.iter().copied().map(db::Value::from));
        self.conn
            .execute(
                &format!(
                    "UPDATE telegram_intake SET claimed_by = NULL \
                     WHERE account_id = ? AND state = ? {claim_filter}\
                       AND update_id IN ({})",
                    db::sql_in_placeholders(ids.len())
                ),
                values,
            )
            .await?;
        Ok(())
    }

    /// Write the decision for these events in one statement, so a unit settles whole or not at all:
    /// half-settled album members would read as a duplicate on a later start. The payload goes
    /// unless the caller keeps it.
    async fn resolve_events(
        &self,
        account_id: &str,
        ids: &[i64],
        keep_payload: bool,
    ) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let mut values = Vec::with_capacity(ids.len() + 3);
        values.push(db::Value::from(DONE));
        values.push(db::Value::from(db::now()));
        values.push(db::Value::from(account_id));
        values.extend(ids.iter().copied().map(db::Value::from));
        let drop_payload = if keep_payload { "" } else { ", payload = NULL" };
        self.conn
            .execute(
                &format!(
                    "UPDATE telegram_intake SET state = ?, decided_at = ?{drop_payload} \
                     WHERE account_id = ? AND update_id IN ({})",
                    db::sql_in_placeholders(ids.len())
                ),
                values,
            )
            .await?;
        Ok(())
    }
}

/// One run's handle onto the ledger: the channel whose events it takes, the identity it claims them
/// under, and the platform account.
#[derive(Clone)]
pub(crate) struct Intake {
    store: IntakeLedgerStore,
    channel: &'static str,
    claim: Arc<str>,
    pub(crate) account_id: Arc<str>,
    /// Held events whose payload could not be taken up, warned about once per run.
    warned_unreadable: Arc<Mutex<HashSet<i64>>>,
}

impl Intake {
    /// The ledger `store` for `channel`, claimed under `claim` for the platform account
    /// `account_id` this run speaks for.
    pub(crate) fn new(
        store: IntakeLedgerStore,
        channel: &'static str,
        claim: Arc<str>,
        account_id: &str,
    ) -> Self {
        Self {
            store,
            channel,
            claim,
            account_id: Arc::from(account_id),
            warned_unreadable: Arc::new(Mutex::new(HashSet::new())),
        }
    }

    /// Take the durable hold on one unit of a polled batch, claiming it for this run.
    ///
    /// A unit — an album's members together, every other update on its own — is written in ONE
    /// statement, so a member whose write fails leaves its album unrecorded rather than handing the
    /// rest on as unrelated messages. An update the platform never identified arrives as a null
    /// `update_id` that `NOT NULL` rejects. An event the record already holds is left out of the
    /// answer, not an error: the platform re-offers a batch until the position moves.
    pub(crate) async fn hold(&self, updates: &[&Value]) -> Result<Vec<i64>> {
        if updates.is_empty() {
            return Ok(Vec::new());
        }
        // One value group per update: `account_id`, `update_id`, `state`, `payload`, `created_at`,
        // `claimed_by`, and a literal NULL for `decided_at`.
        let mut values = Vec::with_capacity(updates.len() * 6);
        for update in updates {
            values.push(db::Value::from(self.account_id.as_ref()));
            values.push(db::Value::from(update["update_id"].as_i64()));
            values.push(db::Value::from(IN_PROGRESS));
            values.push(db::Value::from(serde_json::to_string(update)?));
            values.push(db::Value::from(db::now()));
            values.push(db::Value::from(self.claim.as_ref()));
        }
        let rows = self
            .store
            .conn
            .execute_rows(
                &format!(
                    "INSERT INTO telegram_intake \
                     (account_id, update_id, state, payload, created_at, decided_at, claimed_by) \
                     VALUES {} ON CONFLICT(account_id, update_id) DO NOTHING \
                     RETURNING update_id",
                    vec!["(?, ?, ?, ?, ?, NULL, ?)"; updates.len()].join(", ")
                ),
                values,
            )
            .await?;
        rows.into_iter()
            .map(|row| row.get::<i64>(0).map_err(anyhow::Error::from))
            .collect()
    }

    /// Settle these events and log a decision that cannot be written. The hand-over cannot be
    /// atomic with this write, so a failure is decided as a crash in that instant is: the event
    /// stays held and a later run takes it up again — a second handling, never a lost event.
    pub(crate) async fn settle(&self, ids: &[i64]) -> bool {
        self.settle_decision(ids, false).await
    }

    /// Settle these events but keep the update body: an event closed because nothing in it could be
    /// read is the only case where the body is the evidence of what arrived. No run takes up a
    /// settled event, so a kept body is a record, not a replay.
    pub(crate) async fn settle_keeping_payload(&self, ids: &[i64]) -> bool {
        self.settle_decision(ids, true).await
    }

    /// The one settle, keeping or dropping the body; an empty id list counts as settled.
    async fn settle_decision(&self, ids: &[i64], keep_payload: bool) -> bool {
        if ids.is_empty() {
            return true;
        }
        if let Err(err) = self
            .store
            .resolve_events(self.account_id.as_ref(), ids, keep_payload)
            .await
        {
            tracing::warn!(
                channel = self.channel,
                ?ids,
                %err,
                "intake ledger: could not settle an event"
            );
            return false;
        }
        true
    }

    /// Write the durable record of a released burst, and log one that cannot be written. Fail-open:
    /// nothing downstream reads it, so a failure must not cost the message its hand-over.
    pub(crate) async fn record_burst(&self, record: &BurstRecord) {
        #[expect(clippy::cast_possible_wrap)] // a released group holds at most `MAX_PARTS` parts
        let parts = record.parts as i64;
        let written = self
            .store
            .conn
            .execute(
                "INSERT INTO telegram_bursts \
                 (account_id, user_name, reply_target, parts, released_by, released_at, part_times) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                db::params![
                    self.account_id.as_ref(),
                    record.user_name.as_str(),
                    record.reply_target.as_str(),
                    parts,
                    record.released_by,
                    record.released_at.as_str(),
                    record.part_times.as_str()
                ],
            )
            .await;
        if let Err(err) = written {
            tracing::warn!(
                channel = self.channel,
                %err,
                "intake ledger: could not write a released burst"
            );
        }
    }

    /// Take up the events this account holds and this run is not already handling — what a previous
    /// run or a released transient failure left behind — claimed and read in ONE statement, so two
    /// runs never take up the same event. A row whose payload is missing, unparseable or carries no
    /// integer `update_id` is skipped: nothing this intake writes can be in that state, so the guard
    /// is for a row another revision wrote, and the retention sweep removes it.
    pub(crate) async fn take_over(&self) -> Result<Vec<Value>> {
        let rows = self
            .store
            .conn
            .execute_rows(
                "UPDATE telegram_intake SET claimed_by = ?1 \
                 WHERE account_id = ?2 AND state = ?3 \
                   AND (claimed_by IS NULL OR claimed_by <> ?1) \
                 RETURNING update_id, payload",
                db::params![self.claim.as_ref(), self.account_id.as_ref(), IN_PROGRESS],
            )
            .await?;
        let mut events = Vec::with_capacity(rows.len());
        for row in rows {
            let id = row.get::<i64>(0)?;
            let takeable = row
                .get::<Option<String>>(1)?
                .and_then(|payload| serde_json::from_str::<Value>(&payload).ok())
                .filter(|update| update["update_id"].as_i64().is_some());
            if let Some(update) = takeable {
                events.push(update);
            } else if self
                .warned_unreadable
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(id)
            {
                tracing::warn!(
                    channel = self.channel,
                    account_id = %self.account_id,
                    update_id = id,
                    "intake ledger: a held event's payload cannot be taken up"
                );
            }
        }
        // The rows come back in no guaranteed order; the platform orders by `update_id`, and an
        // album's members must regroup in the user's send order.
        events.sort_by_key(|update: &Value| update["update_id"].as_i64());
        Ok(events)
    }
}

#[cfg(test)]
pub(crate) struct BurstRow {
    pub(crate) user_name: String,
    pub(crate) parts: i64,
    pub(crate) released_by: String,
    pub(crate) part_times: Vec<serde_json::Value>,
}

#[cfg(test)]
impl IntakeLedgerStore {
    pub(crate) async fn held_ids(&self, account_id: &str) -> Vec<i64> {
        self.conn
            .query(
                "SELECT update_id FROM telegram_intake WHERE account_id = ?1 AND state = ?2",
                db::params![account_id, IN_PROGRESS],
            )
            .await
            .expect("read the ledger")
            .into_iter()
            .map(|row| row.get::<i64>(0).expect("update_id"))
            .collect()
    }

    pub(crate) async fn payload_of(&self, account_id: &str, update_id: i64) -> Option<String> {
        self.conn
            .query(
                "SELECT payload FROM telegram_intake WHERE account_id = ?1 AND update_id = ?2",
                db::params![account_id, update_id],
            )
            .await
            .expect("read the ledger")
            .into_iter()
            .next()
            .and_then(|row| row.get::<Option<String>>(0).ok().flatten())
    }

    pub(crate) async fn claimed_by(&self, account_id: &str, update_id: i64) -> Option<String> {
        self.conn
            .query(
                "SELECT claimed_by FROM telegram_intake WHERE account_id = ?1 AND update_id = ?2",
                db::params![account_id, update_id],
            )
            .await
            .expect("read the ledger")
            .into_iter()
            .next()
            .and_then(|row| row.get::<Option<String>>(0).ok().flatten())
    }

    pub(crate) async fn bursts(&self) -> Vec<BurstRow> {
        self.conn
            .query(
                "SELECT user_name, parts, released_by, part_times FROM telegram_bursts ORDER BY id",
                (),
            )
            .await
            .expect("read the burst record")
            .into_iter()
            .map(|row| BurstRow {
                user_name: row.get::<String>(0).expect("user_name"),
                parts: row.get::<i64>(1).expect("parts"),
                released_by: row.get::<String>(2).expect("released_by"),
                part_times: serde_json::from_str(&row.get::<String>(3).expect("part_times"))
                    .expect("part_times is JSON"),
            })
            .collect()
    }

    /// Move a row's timestamps to `at` — a check's way of putting a row past the retention bound.
    /// Both are moved, so a settled row and a held one age alike.
    pub(crate) async fn backdate(&self, update_id: Option<i64>, at: &str) {
        match update_id {
            Some(id) => self
                .conn
                .execute(
                    "UPDATE telegram_intake SET decided_at = ?1, created_at = ?1 WHERE update_id = ?2",
                    db::params![at, id],
                )
                .await,
            None => self
                .conn
                .execute(
                    "UPDATE telegram_intake SET decided_at = ?1, created_at = ?1",
                    db::params![at],
                )
                .await,
        }
        .expect("backdate the row");
    }

    /// Make the events table unwritable the way a broken store is — renamed away, so a write fails
    /// as on a store missing the table.
    pub(crate) async fn hide_events(&self) {
        self.conn
            .execute(
                "ALTER TABLE telegram_intake RENAME TO telegram_intake_hidden",
                (),
            )
            .await
            .expect("make the ledger unwritable");
    }

    pub(crate) async fn restore_events(&self) {
        self.conn
            .execute(
                "ALTER TABLE telegram_intake_hidden RENAME TO telegram_intake",
                (),
            )
            .await
            .expect("restore the ledger");
    }

    pub(crate) async fn drop_events(&self) {
        self.conn
            .execute("DROP TABLE telegram_intake", ())
            .await
            .expect("drop the ledger's events table");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const CHANNEL: &str = "test";

    async fn test_store() -> (IntakeLedgerStore, tempfile::TempDir) {
        crate::open_test_store!(IntakeLedgerStore, "intake_ledger")
    }

    fn intake(store: &IntakeLedgerStore, claim: &str, account: &str) -> Intake {
        Intake::new(store.clone(), CHANNEL, Arc::from(claim), account)
    }

    /// A settled event never comes back; one closed because nothing in it could be read keeps its
    /// body until the sweep takes the row.
    #[tokio::test]
    async fn a_settled_event_keeps_its_body_only_when_asked() {
        let (store, _tmp) = test_store().await;
        let kept = json!({ "update_id": 11, "message": { "rich_message": { "blocks": [] } } });
        let dropped = json!({ "update_id": 12, "message": { "text": "hi" } });
        let run = intake(&store, "run-a", "1");
        run.hold(&[&kept, &dropped]).await.expect("hold");

        run.settle_keeping_payload(&[11]).await;
        run.settle(&[12]).await;
        assert!(
            intake(&store, "run-b", "1")
                .take_over()
                .await
                .expect("take over")
                .is_empty(),
            "a settled event is never taken up again, body or not"
        );
        assert_eq!(
            store.payload_of("1", 11).await.as_deref(),
            Some(&*kept.to_string())
        );
        assert_eq!(store.payload_of("1", 12).await, None);
    }

    /// A release is scoped to the claim that took the event: an older run never clears a newer
    /// run's claim, while the claim holder's release returns the event to the record.
    #[tokio::test]
    async fn a_release_is_scoped_to_the_claim_that_took_the_event() {
        let (store, _tmp) = test_store().await;
        let event = json!({ "update_id": 21, "message": { "text": "retry" } });
        let run = intake(&store, "run-a", "1");
        run.hold(&[&event]).await.expect("hold");
        assert!(
            run.take_over().await.expect("take over").is_empty(),
            "a run does not take up an event it already claimed"
        );
        assert_eq!(
            intake(&store, "run-b", "1")
                .take_over()
                .await
                .expect("take over")
                .len(),
            1
        );
        assert_eq!(
            store.claimed_by("1", 21).await.as_deref(),
            Some("run-b"),
            "the newer run holds the claim"
        );
        store
            .release_events("1", Some("run-a"), &[21])
            .await
            .expect("release succeeds");
        assert_eq!(
            store.claimed_by("1", 21).await.as_deref(),
            Some("run-b"),
            "an older run's release never clears a newer claim"
        );
        store
            .release_events("1", Some("run-b"), &[21])
            .await
            .expect("release succeeds");
        assert_eq!(
            store.claimed_by("1", 21).await,
            None,
            "the claim holder's release unclaims the event"
        );
        store
            .release_events("1", None, &[21])
            .await
            .expect("claim-less release succeeds");
        assert_eq!(
            store.claimed_by("1", 21).await,
            None,
            "a release without a claim leaves an unclaimed event unclaimed"
        );
        assert_eq!(
            run.take_over()
                .await
                .expect("take over")
                .iter()
                .filter_map(|update| update["update_id"].as_i64())
                .collect::<Vec<_>>(),
            vec![21],
            "a released event is taken up again"
        );
        store
            .release_events("1", None, &[21])
            .await
            .expect("claim-less release succeeds");
        assert_eq!(
            store.claimed_by("1", 21).await.as_deref(),
            Some("run-a"),
            "a release without a claim never clears another run's claim"
        );
    }

    /// A second hold for the same event reports that the record already holds it rather than
    /// failing, while two messages alike but for the platform's id are two events, and so is the
    /// same id under two accounts: the key is the id per account, not the content.
    #[tokio::test]
    async fn the_record_tells_events_apart_by_the_id_the_platform_gave_them() {
        let (store, _tmp) = test_store().await;
        let first = json!({ "update_id": 9, "message": { "from": { "id": 5 }, "text": "hi" } });
        let second = json!({ "update_id": 10, "message": { "from": { "id": 5 }, "text": "hi" } });
        assert_eq!(
            intake(&store, "run-a", "1")
                .hold(&[&first, &second])
                .await
                .expect("first hold"),
            vec![9, 10]
        );
        assert!(
            intake(&store, "run-b", "1")
                .hold(&[&first])
                .await
                .expect("second hold")
                .is_empty(),
            "a second hold must report that the record already holds the event"
        );
        let recovered: Vec<i64> = intake(&store, "run-b", "1")
            .take_over()
            .await
            .expect("take over")
            .iter()
            .filter_map(|update| update["update_id"].as_i64())
            .collect();
        assert_eq!(recovered, vec![9, 10]);

        intake(&store, "run-a", "2")
            .hold(&[&json!({ "update_id": 9 })])
            .await
            .expect("hold under the other account");
        assert_eq!(
            intake(&store, "run-c", "1")
                .take_over()
                .await
                .expect("take over the first account")
                .len(),
            2
        );
        assert_eq!(
            intake(&store, "run-c", "2")
                .take_over()
                .await
                .expect("take over the other account")
                .len(),
            1
        );
    }

    /// One unit is recorded in one statement, so a member that cannot be written leaves its unit
    /// unrecorded rather than recorded in parts.
    #[tokio::test]
    async fn a_unit_is_recorded_whole_or_not_at_all() {
        let (store, _tmp) = test_store().await;
        let run_a = intake(&store, "run-a", "1");
        let first = json!({ "update_id": 4, "message": { "media_group_id": "g" } });
        let second = json!({ "update_id": 5, "message": { "media_group_id": "g" } });
        // An update with no identity of its own reaches the store as a null `update_id`, which `NOT
        // NULL` refuses inside the unit's one statement — so neither member is recorded.
        let unidentified = json!({ "message": { "media_group_id": "g" } });
        run_a
            .hold(&[&first, &unidentified])
            .await
            .expect_err("an update without an id cannot be recorded");
        assert!(
            intake(&store, "run-b", "1")
                .take_over()
                .await
                .expect("take over")
                .is_empty()
        );

        assert_eq!(
            run_a.hold(&[&first, &second]).await.expect("hold both"),
            vec![4, 5]
        );
    }

    /// The bound covers a row in either state: a resolved row ages from its decision, a held one
    /// from its arrival. The burst record is swept on its own bound, in days rather than hours.
    #[tokio::test]
    async fn age_out_drops_what_passed_its_own_bound() {
        let (store, _tmp) = test_store().await;
        let run_a = intake(&store, "run-a", "1");
        for id in [1, 2, 3] {
            run_a
                .hold(&[&json!({ "update_id": id })])
                .await
                .expect("hold");
        }
        run_a.settle(&[1]).await;

        let record = |released_at: String| BurstRecord {
            user_name: "alice".to_string(),
            reply_target: "999".to_string(),
            parts: 2,
            released_by: "extended_window",
            released_at,
            part_times: "[]".to_string(),
        };
        let now = chrono::Utc::now();
        let fresh = now.to_rfc3339();
        run_a
            .record_burst(&record(
                (now - chrono::Duration::days(BURST_RETENTION_DAYS + 1)).to_rfc3339(),
            ))
            .await;
        run_a.record_burst(&record(fresh.clone())).await;

        let old = (now - chrono::Duration::hours(RETENTION_HOURS + 1)).to_rfc3339();
        // One row ages from its decision and the other from its arrival, so both go past the bound.
        store.backdate(Some(1), &old).await;
        store.backdate(Some(3), &old).await;

        assert_eq!(store.age_out(CHANNEL).await.expect("age_out"), 3);
        // Only the freshly held row survives.
        let held: Vec<i64> = intake(&store, "run-b", "1")
            .take_over()
            .await
            .expect("take over")
            .iter()
            .filter_map(|update| update["update_id"].as_i64())
            .collect();
        assert_eq!(held, vec![2]);

        let rows = store
            .conn
            .query("SELECT released_at FROM telegram_bursts", ())
            .await
            .expect("read the burst record");
        let kept: Vec<String> = rows
            .into_iter()
            .map(|row| row.get::<String>(0).expect("released_at"))
            .collect();
        assert_eq!(kept, vec![fresh]);
    }
}
