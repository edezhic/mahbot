//! The built-in low-disk notice: free space below 5% of the temp root's volume capacity tells the
//! admin assistant to start cleaning there, reminded on a widening ladder (`15 min → 1 h → 12 h →
//! 24 h → 24 h …`) until the space comes back; nothing is cleaned here — the decision belongs to
//! the assistant it addresses.
//!
//! The ladder is persisted in `config_kv` ([`LADDER_KV_KEY`]) so a restart neither resets the
//! cadence nor repeats early. It commits in the same transaction as the pending notice, so a crash
//! never leaves the ladder advanced without the notice, nor delivers one twice.

use std::path::Path;
use std::sync::Mutex;
use std::time::Duration;

use chrono::{DateTime, Duration as ChronoDuration, Utc};
use tracing::{debug, info, warn};

use crate::util::UnwrapPoison;

/// How often the cadence loop wakes — frequent enough for the first rung to land on time.
const WAKE: Duration = Duration::from_mins(1);

/// Free space below this percentage of capacity is low.
const LOW_FREE_PCT: u64 = 5;

/// Prompt asset carrying the fixed notice text.
const NOTICE_PROMPT_KEY: &str = "disk_space_notice.md";

/// `config_kv` key holding the ladder.
pub(crate) const LADDER_KV_KEY: &str = "disk_notice_ladder";

/// One escalation's progress; absent means no crossing is in progress.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Ladder {
    /// Deliveries since free space last came back above the threshold; `0` is the record a
    /// recovery leaves behind.
    deliveries: u32,
    /// Wall clock the interval counts from — a recovery also stamps it, without a delivery.
    delivered_at: DateTime<Utc>,
}

impl Ladder {
    fn encode(self) -> String {
        format!("{}@{}", self.deliveries, self.delivered_at.to_rfc3339())
    }

    fn parse(raw: &str) -> Option<Self> {
        let (deliveries, at) = raw.split_once('@')?;
        Some(Self {
            deliveries: deliveries.parse().ok()?,
            delivered_at: crate::db::parse_utc_timestamp(at).ok()?,
        })
    }

    /// The wait after each notice: 15 minutes, one hour, 12 hours, then 24 hours.
    fn next_due_in(self) -> ChronoDuration {
        match self.deliveries {
            0 => ChronoDuration::zero(),
            1 => ChronoDuration::minutes(15),
            2 => ChronoDuration::hours(1),
            3 => ChronoDuration::hours(12),
            _ => ChronoDuration::hours(24),
        }
    }

    /// Wall-clock: a record ahead of the clock waits for it.
    fn is_due(self, now: DateTime<Utc>) -> bool {
        now.signed_duration_since(self.delivered_at) >= self.next_due_in()
    }

    /// One rung further from `now`: a machine down across several rungs delivers one notice.
    fn advanced(self, now: DateTime<Utc>) -> Self {
        Self {
            deliveries: self.deliveries.saturating_add(1),
            delivered_at: now,
        }
    }

    /// Space is back: the next crossing starts over at the first rung.
    fn recovered(now: DateTime<Utc>) -> Self {
        Self {
            deliveries: 0,
            delivered_at: now,
        }
    }

    fn delivered(now: DateTime<Utc>) -> Self {
        Self {
            deliveries: 1,
            delivered_at: now,
        }
    }
}

/// The last state this process settled; the persisted record wins across restarts.
static MIRROR: Mutex<Option<Ladder>> = Mutex::new(None);

/// The low-disk notice's cadence loop, spawned once; the next boot resumes from the record.
pub async fn run_low_disk_notice_loop() {
    // Boot waits for the reply channels: a self-hosted start opens before its server is published.
    if !crate::channels::wait_for_user_delivery().await {
        return;
    }
    loop {
        tick().await;
        if !crate::shutdown::sleep_or_shutdown_or_drain(WAKE).await {
            break;
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    Idle,
    Rearm,
    Notice(Ladder),
}

/// What a tick does with one reading: unreadable freezes, healthy re-arms, low delivers one notice.
fn step(
    free: u64,
    capacity: u64,
    ladder: Option<Ladder>,
    can_run: bool,
    now: DateTime<Utc>,
) -> Step {
    if capacity == 0 {
        return Step::Idle;
    }
    if !below_threshold(free, capacity) {
        return if ladder.is_some_and(|ladder| ladder.deliveries > 0) {
            Step::Rearm
        } else {
            Step::Idle
        };
    }
    if !can_run || !ladder.is_none_or(|ladder| ladder.is_due(now)) {
        return Step::Idle;
    }
    Step::Notice(ladder.map_or_else(|| Ladder::delivered(now), |ladder| ladder.advanced(now)))
}

async fn tick() {
    let Some(store) = crate::config_db::CONFIG_STORE.get() else {
        return;
    };
    // The daemon pins its temp environment to the private root.
    let temp_root = std::env::temp_dir();
    let Some((free, capacity)) =
        crate::util::with_block_in_place(|| crate::util::disk::free_and_capacity(&temp_root))
    else {
        return;
    };
    let persisted = match store.get_kv(LADDER_KV_KEY).await {
        Ok(Some(raw)) => {
            let ladder = Ladder::parse(&raw);
            if ladder.is_none() {
                // A row this build cannot read is no escalation: drop it rather than re-read it.
                debug!(value = %raw, "Unparseable low-disk notice state — dropped");
                if let Err(e) = store.delete_kv(LADDER_KV_KEY).await {
                    debug!(error = %e, "Failed to drop the unparseable low-disk notice state");
                }
            }
            ladder
        }
        Ok(None) => None,
        Err(e) => {
            warn!(error = %e, "Failed to read the low-disk notice state — no notice is produced");
            return;
        }
    };
    let ladder = [persisted, *MIRROR.lock().unwrap_poison()]
        .into_iter()
        .flatten()
        .max_by_key(|ladder| ladder.delivered_at);
    let now = Utc::now();

    match step(
        free,
        capacity,
        ladder,
        crate::config::assistant_can_run(),
        now,
    ) {
        Step::Idle => {}
        Step::Rearm => {
            settle(store, Ladder::recovered(now)).await;
            debug!(
                "Free space is back above the low-disk threshold — the notice ladder is re-armed"
            );
        }
        Step::Notice(ladder) => {
            deliver(store, free, capacity, &temp_root, ladder).await;
        }
    }
}

/// Whether free space is below the notice's share.
fn below_threshold(free: u64, capacity: u64) -> bool {
    free < capacity.saturating_mul(LOW_FREE_PCT) / 100
}

/// Hand the notice to the admin assistant's ordinary queue, committing the pending notice and the
/// advanced ladder in one transaction; nothing committed means the next tick retries.
async fn deliver(
    store: &crate::config_db::ConfigStore,
    free: u64,
    capacity: u64,
    temp_root: &Path,
    ladder: Ladder,
) {
    let tx = match store.conn.begin_tx().await {
        Ok(tx) => tx,
        Err(e) => {
            warn!(error = %e, "Failed to record the low-disk notice state — retrying on the next tick");
            return;
        }
    };
    let result = async {
        let (conv_id, _) = crate::agent_messages::insert_notice_tx(
            &tx,
            crate::users::ADMIN_USER_NAME,
            render_notice(free, capacity, temp_root),
        )
        .await?;
        crate::config_db::set_kv_in_tx(&tx, LADDER_KV_KEY, &ladder.encode()).await?;
        tx.commit().await?;
        Ok::<_, anyhow::Error>(conv_id)
    }
    .await;
    match result {
        Ok(conv_id) => {
            *MIRROR.lock().unwrap_poison() = Some(ladder);
            crate::agent_messages::wake(&conv_id);
            info!(
                free,
                capacity, "Low disk space notice delivered to the admin assistant"
            );
        }
        Err(e) => {
            warn!(
                error = %e,
                "Failed to record the low-disk notice state — retrying on the next tick"
            );
        }
    }
}

/// Make `ladder` current: the mirror first, then the durable record.
async fn settle(store: &crate::config_db::ConfigStore, ladder: Ladder) {
    *MIRROR.lock().unwrap_poison() = Some(ladder);
    if let Err(e) = store.set_kv(LADDER_KV_KEY, &ladder.encode()).await {
        warn!(error = %e, "Failed to record the low-disk notice state");
    }
}

fn render_notice(free: u64, capacity: u64, temp_root: &Path) -> String {
    let free_text = crate::tools::listing::human_readable_size(free);
    let capacity_text = crate::tools::listing::human_readable_size(capacity);
    let temp_root_text = temp_root.display().to_string();
    crate::prompt::substitute(
        &crate::prompt::load_prompt(NOTICE_PROMPT_KEY),
        &[
            ("{{free}}", &free_text),
            ("{{capacity}}", &capacity_text),
            ("{{temp_root}}", &temp_root_text),
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(minutes: i64) -> DateTime<Utc> {
        DateTime::from_timestamp(0, 0).expect("epoch") + ChronoDuration::minutes(minutes)
    }

    fn notice(step: Step) -> Ladder {
        match step {
            Step::Notice(ladder) => ladder,
            other => panic!("expected a notice, got {other:?}"),
        }
    }

    #[test]
    fn one_low_reading_delivers_one_notice_per_rung() {
        let (free, capacity) = (40, 1000);
        let mut ladder = None;
        let mut delivered_at = 0;
        for (made, wait_minutes) in [
            (1, 0),
            (2, 15),
            (3, 60),
            (4, 12 * 60),
            (5, 24 * 60),
            (6, 24 * 60),
        ] {
            if made > 1 {
                assert_eq!(
                    step(
                        free,
                        capacity,
                        ladder,
                        true,
                        at(delivered_at + wait_minutes - 1)
                    ),
                    Step::Idle,
                    "rung {made} waited too little"
                );
            }
            let delivered = notice(step(
                free,
                capacity,
                ladder,
                true,
                at(delivered_at + wait_minutes),
            ));
            assert_eq!(delivered.deliveries, made, "each notice advances one rung");
            ladder = Some(delivered);
            delivered_at += wait_minutes;
        }
        assert_eq!(
            step(free, capacity, ladder, false, at(delivered_at + 24 * 60)),
            Step::Idle,
            "an installation that cannot run a turn stays silent"
        );
    }
}
