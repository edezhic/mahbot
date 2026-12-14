//! The command-line surface's own session record: which sessions `mahbot chrome` created, when each
//! was last used, and which are marked as kept.
//!
//! chrome-use keeps no lifetime for a named session and lists only live daemons, so this JSON file
//! at the storage root supplies both.
//!
//! ## The lifetime
//!
//! A session this CLI creates lives [`LIFETIME_MINUTES`] minutes after its last use; a later call
//! with the same name restarts the clock. When it runs out the session is closed with `session
//! stop`, which closes the tabs it CREATED and leaves the adopted ones. Three triggers: every CLI
//! invocation sweeps first, the chrome watchdog sweeps at its upkeep tick, and chrome-use gets the
//! same number as its group-cleanup backstop ([`backstop_ms`], `AGENT_BROWSER_GROUP_CLEANUP_MS`,
//! deferred by the helper while other browser work is live).
//!
//! No sweep closes a session a call is using: the call adds a mark naming its process
//! ([`note_use`]) and removes it ([`note_end`]). A mark is live only while its process exists and
//! its deadline has not passed, so a crashed call cannot pin a session.
//!
//! ## The keep mark
//!
//! `--keep` gives a session no lifetime, and only the call that CREATES it can set the mark. It is
//! sticky, every sweep skips it, and only `mahbot chrome session stop` ends it. A session is
//! refused the mark when neither this record nor chrome-use's live-daemon list has it.
//!
//! ## One lock, held across a close
//!
//! Every read and write goes through one whole-file lock ([`Ledger`]), held off the async worker
//! where there is one, and the expiry sweep keeps it across its `session stop` so a call for that
//! session waits out the close. An unconfirmed close is retried up to [`CLOSE_ATTEMPT_LIMIT`], then
//! the record is dropped rather than ask a browser side that stays down forever. A close that never
//! reached the helper (no binary to run) asked nothing and is not counted: its record waits for the
//! helper to return.
//!
//! Fail-open: no storage root, or an unreadable file, is an empty record — deliberately the
//! opposite of `util::lock`'s probes, which gate the live stores. It takes the lock blocking (std's
//! [`File::lock`]), which [`crate::util::lock`] does not offer.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use tracing::{debug, info, warn};

use crate::chrome::lock_json::LockedJson;
use crate::tools::chrome_daemon::SessionRecovery;

/// Lifetime of a session this CLI created, after its last use.
pub(crate) const LIFETIME_MINUTES: u64 = 10;

const LIFETIME_MS: u64 = LIFETIME_MINUTES * 60_000;

/// How long a mark is honoured whatever the process table says: the backstop for a pid the system
/// handed to another process.
const IN_FLIGHT_TTL_MS: u64 = 60 * 60 * 1000;

/// Unconfirmed closes before the record is dropped; the sweep runs often enough that a gone browser
/// side settles within a few passes.
const CLOSE_ATTEMPT_LIMIT: u32 = 5;

const SESSIONS_FILE_NAME: &str = "chrome-cli-sessions.json";
const LOCK_FILE_NAME: &str = "chrome-cli-sessions.lock";

#[derive(Debug, Serialize, Deserialize)]
struct SessionRecord {
    last_used_ms: u64,
    #[serde(default)]
    kept: bool,
    #[serde(default)]
    unconfirmed_closes: u32,
    /// The calls using this session now: one mark per process, so two concurrent calls on one name
    /// cannot clear each other's.
    #[serde(default)]
    in_flight: Vec<InFlight>,
}

/// A call in progress: its process and when the mark goes stale.
#[derive(Debug, Serialize, Deserialize)]
struct InFlight {
    pid: u32,
    until_ms: u64,
}

impl InFlight {
    fn new(now: u64) -> Self {
        Self {
            pid: std::process::id(),
            until_ms: now.saturating_add(IN_FLIGHT_TTL_MS),
        }
    }

    /// Whether the call can still be running: its process exists and its deadline has not passed.
    fn is_live(&self, now: u64) -> bool {
        now < self.until_ms && crate::util::process_alive(self.pid)
    }
}

type Records = BTreeMap<String, SessionRecord>;

pub(crate) struct SessionRow {
    pub(crate) name: String,
    pub(crate) kept: bool,
    pub(crate) idle_seconds: u64,
}

pub(crate) struct UseOutcome {
    pub(crate) created: bool,
    pub(crate) marked: bool,
    /// The session carries the mark afterwards.
    pub(crate) kept: bool,
}

struct Ledger(LockedJson<Records>);

impl Ledger {
    /// Take the record under its whole-file lock, deliberately held across another process's close
    /// — a wait the helper moves off the async worker.
    fn open() -> Option<Self> {
        LockedJson::open(SESSIONS_FILE_NAME, LOCK_FILE_NAME).map(Self)
    }

    fn persist(&self) {
        self.0.persist();
    }

    /// The record, for a caller that consumes it.
    fn into_records(self) -> Records {
        self.0.value
    }
}

impl std::ops::Deref for Ledger {
    type Target = Records;

    fn deref(&self) -> &Records {
        &self.0.value
    }
}

impl std::ops::DerefMut for Ledger {
    fn deref_mut(&mut self) -> &mut Records {
        &mut self.0.value
    }
}

pub(crate) fn backstop_ms(kept: bool) -> u64 {
    if kept { 0 } else { LIFETIME_MS }
}

pub(crate) fn display_name(full: &str) -> &str {
    full.strip_prefix(crate::chrome::CLI_SESSION_PREFIX)
        .unwrap_or(full)
}

/// The refusal line for a keep request on a session without the mark.
pub(crate) fn mark_refusal(name: &str) -> String {
    let name = display_name(name);
    format!(
        "session {name} already exists without the keep mark — stop it with \
         `mahbot chrome session stop {name}` and start it again"
    )
}

fn record_use(record: &mut SessionRecord, now: u64) {
    record.last_used_ms = now;
    record.unconfirmed_closes = 0;
}

fn apply_use(
    records: &mut Records,
    name: &str,
    keep: bool,
    now: u64,
) -> Result<UseOutcome, String> {
    if let Some(record) = records.get_mut(name) {
        if keep && !record.kept {
            return Err(mark_refusal(name));
        }
        record_use(record, now);
        return Ok(UseOutcome {
            created: false,
            marked: false,
            kept: record.kept,
        });
    }
    records.insert(
        name.to_string(),
        SessionRecord {
            last_used_ms: now,
            kept: keep,
            unconfirmed_closes: 0,
            in_flight: Vec::new(),
        },
    );
    Ok(UseOutcome {
        created: true,
        marked: keep,
        kept: keep,
    })
}

fn due_for_close(records: &Records, now: u64) -> Option<String> {
    records
        .iter()
        .filter(|(_, record)| !record.kept)
        // A live mark is the only reason needed.
        .filter(|(_, record)| !record.in_flight.iter().any(|mark| mark.is_live(now)))
        .filter(|(_, record)| now.saturating_sub(record.last_used_ms) >= LIFETIME_MS)
        .min_by_key(|(_, record)| record.last_used_ms)
        .map(|(name, _)| name.clone())
}

/// Refuse a keep request the record rules out, changing nothing; `Ok(true)` when it holds the
/// session.
pub(crate) fn check_keep(name: &str, keep: bool) -> Result<bool, String> {
    if !keep {
        return Ok(false);
    }
    let Some(ledger) = Ledger::open() else {
        return Ok(false);
    };
    match ledger.get(name) {
        Some(record) if !record.kept => Err(mark_refusal(name)),
        other => Ok(other.is_some()),
    }
}

pub(crate) fn note_use(name: &str, keep: bool) -> Result<UseOutcome, String> {
    let Some(mut ledger) = Ledger::open() else {
        return Ok(UseOutcome {
            created: false,
            marked: false,
            kept: keep,
        });
    };
    let now = crate::util::unix_millis();
    let outcome = apply_use(&mut ledger, name, keep, now)?;
    if let Some(record) = ledger.get_mut(name) {
        let pid = std::process::id();
        record.in_flight.retain(|mark| mark.pid != pid);
        record.in_flight.push(InFlight::new(now));
    }
    ledger.persist();
    Ok(outcome)
}

/// The call is done: its mark goes and the lifetime's clock restarts from here.
pub(crate) fn note_end(name: &str) {
    let Some(mut ledger) = Ledger::open() else {
        return;
    };
    let pid = std::process::id();
    let Some(record) = ledger.get_mut(name) else {
        return;
    };
    let marks = record.in_flight.len();
    record.in_flight.retain(|mark| mark.pid != pid);
    if record.in_flight.len() == marks {
        return;
    }
    record.last_used_ms = crate::util::unix_millis();
    ledger.persist();
}

/// `session status` counts as a later call: restart the lifetime and say whether the mark is set.
pub(crate) fn touch(name: &str) -> Option<bool> {
    let mut ledger = Ledger::open()?;
    let kept = {
        let record = ledger.get_mut(name)?;
        record_use(record, crate::util::unix_millis());
        record.kept
    };
    ledger.persist();
    Some(kept)
}

pub(crate) fn recorded_names() -> BTreeSet<String> {
    Ledger::open().map_or_else(BTreeSet::new, |ledger| {
        ledger.into_records().into_keys().collect()
    })
}

pub(crate) fn forget(name: &str) {
    let Some(mut ledger) = Ledger::open() else {
        return;
    };
    if ledger.remove(name).is_some() {
        ledger.persist();
    }
}

/// The recorded sessions by the name a person reads ([`display_name`]).
pub(crate) fn list() -> Vec<SessionRow> {
    let now = crate::util::unix_millis();
    Ledger::open().map_or_else(Vec::new, |ledger| {
        ledger
            .into_records()
            .into_iter()
            .map(|(name, record)| SessionRow {
                name: display_name(&name).to_string(),
                kept: record.kept,
                idle_seconds: now.saturating_sub(record.last_used_ms) / 1000,
            })
            .collect()
    })
}

/// Close the oldest non-kept session at least [`LIFETIME_MS`] old. An unconfirmed close keeps the
/// record for the next pass and drops it after [`CLOSE_ATTEMPT_LIMIT`].
pub(crate) async fn sweep_expired() {
    let Some(mut ledger) = Ledger::open() else {
        return;
    };
    let now = crate::util::unix_millis();
    // A mark left by a call that is gone is no evidence of anything: drop it.
    let mut changed = prune_stale_marks(&mut ledger, now);
    let Some(name) = due_for_close(&ledger, now) else {
        if changed {
            ledger.persist();
        }
        return;
    };
    match crate::tools::chrome_daemon::stop_session_by_name(&name).await {
        SessionRecovery::Stopped => {
            ledger.remove(&name);
            changed = true;
            info!(session = %name, "closed an idle chrome session");
        }
        SessionRecovery::NotStarted => {
            debug!(session = %name, "idle chrome session not closed: chrome-use could not be started");
        }
        SessionRecovery::Unanswered => {
            let given_up = ledger.get_mut(&name).is_some_and(|record| {
                record.unconfirmed_closes = record.unconfirmed_closes.saturating_add(1);
                record.unconfirmed_closes >= CLOSE_ATTEMPT_LIMIT
            });
            changed = true;
            if given_up {
                ledger.remove(&name);
                // The record is gone, so the session is: drop the pin with it.
                crate::chrome::profile::forget(&name);
                warn!(
                    session = %name,
                    "idle chrome session close not confirmed — dropping its record"
                );
            } else {
                debug!(
                    session = %name,
                    "idle chrome session close not confirmed — retried on the next sweep"
                );
            }
        }
    }
    if changed {
        ledger.persist();
    }
}

/// Drop every mark whose call is gone; `due_for_close` ignores them already, so no outcome changes.
/// `true` when something went.
fn prune_stale_marks(records: &mut Records, now: u64) -> bool {
    let mut pruned = false;
    for record in records.values_mut() {
        let marks = record.in_flight.len();
        record.in_flight.retain(|mark| mark.is_live(now));
        pruned |= record.in_flight.len() != marks;
    }
    pruned
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(last_used_ms: u64, kept: bool) -> SessionRecord {
        SessionRecord {
            last_used_ms,
            kept,
            unconfirmed_closes: 0,
            in_flight: Vec::new(),
        }
    }

    #[test]
    fn a_call_mark_is_set_at_creation_and_guards_the_session_while_it_runs() {
        {
            let case = "a marked session is never due while its call runs";
            let mut records = Records::new();
            let mut busy = record(0, false);
            busy.in_flight = vec![InFlight::new(0)];
            records.insert("mahbot-chrome-busy".to_string(), busy);
            assert_eq!(
                due_for_close(&records, LIFETIME_MS),
                None,
                "case {case}: a live mark keeps the session, however old it is"
            );

            // Past its own deadline, a mark is stale whatever the process table says.
            let mut expired = record(0, false);
            expired.in_flight = vec![InFlight {
                pid: std::process::id(),
                until_ms: 1,
            }];
            records.insert("mahbot-chrome-expired".to_string(), expired);
            assert_eq!(
                due_for_close(&records, LIFETIME_MS).as_deref(),
                Some("mahbot-chrome-expired"),
                "case {case}: an expired mark is stale whatever the process table says"
            );
        }

        {
            let case = "the mark is set only by the call that creates the session";
            let mut records = Records::new();
            let created = apply_use(&mut records, "mahbot-chrome-a", true, 10).unwrap();
            assert!(
                created.created && created.marked && created.kept,
                "case {case}: the call that creates a session marks and keeps it"
            );
            let later = apply_use(&mut records, "mahbot-chrome-a", false, 20).unwrap();
            assert!(
                !later.marked && later.kept,
                "case {case}: a later call neither re-marks nor un-keeps the session"
            );
            assert_eq!(
                records["mahbot-chrome-a"].last_used_ms, 20,
                "case {case}: a later call still refreshes the use"
            );

            let plain = apply_use(&mut records, "mahbot-chrome-b", false, 30).unwrap();
            assert!(
                !plain.marked && !plain.kept,
                "case {case}: a call that creates no session marks none"
            );
            assert!(
                apply_use(&mut records, "mahbot-chrome-b", true, 40).is_err(),
                "case {case}: only the call that created a session may mark it"
            );
            assert!(
                apply_use(&mut records, "mahbot-chrome-a", true, 50).is_ok(),
                "case {case}: the creating call may mark its own session again"
            );
        }
    }
}
