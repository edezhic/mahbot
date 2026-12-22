//! Closing the browser tabs one chrome session created — through the extension's own ledger, never
//! through chrome-use's endpoint-bound `.created-targets.json`. Names are whatever a caller
//! recorded, matched exactly against live tab-group titles.
//!
//! chrome-use's per-session record is bound to the relay endpoint it was written under: re-mint it
//! (Chrome restart, re-pairing, extension re-install) and a `session stop` through it closes
//! nothing, while the extension's `ownedTabs` ledger is endpoint-independent. `tabs.remove` refuses
//! the WHOLE call unless every id is one the extension holds: the ledger decides which ids may be
//! asked for, the exact title match ([`group_ids_titled`]) what is asked for, and closure is
//! verified from the browser's own answers ([`verify`]).
//!
//! A call naming no session gets one derived from the working directory, whose daemon opens an
//! `about:blank` group in the owner's real browser. Every call here names a session: one pass per
//! Chrome profile, each reading through a name the work already has. [`OWN_SESSION`] is the
//! fallback for a pass with nothing to borrow ([`release_own_session`]).
//!
//! ## Honest limits
//!
//! - No ownership door (no extension, one disabled, an older ab-connect) leaves only chrome-use's
//!   `session stop` by name ([`stop_by_name`]): its sole verdict is the helper's report, every
//!   failure stays a retry, and nothing can enumerate groups — a host-level gap reported once
//!   ([`ownership_door_missing`]). An unreachable relay is NOT that gap.
//! - chrome-use groups agent tabs per project root (`✦ <project>`), so no live title carries a
//!   session name and every recorded name settles as gone. The match is exact, so a renamed group
//!   is invisible here; a rename that keeps [`AGENT_TAB_PREFIX`] is still reclaimed by the release
//!   module's sweep.
//! - Ownership lives only in the installed extension, so tabs an updated or re-installed one no
//!   longer holds are reported unclosable, never guessed at.
//! - The ledger is ids only, so created and adopted tabs cannot be told apart. Scope — a title this
//!   product minted, ids the extension holds — is what keeps the close off the owner's own tabs.
//! - A close the browser answered and left standing is [`RetryLeg::LeftOpen`]; every other failure
//!   stays [`RetryLeg::Silent`], and the caller concludes unclosable only after its policy's count
//!   of those.
//! - A mis-shaped element in any envelope read makes that whole answer unreadable
//!   ([`parse_live_groups`] / [`parse_tabs_by_group`] / [`parse_owned_tabs`]): one host-level fact,
//!   filed once ([`saw_unreadable_answer`]), and every name it would settle stays a retry.
//! - A wedged borrowed session fails every read of the pass, and chrome-use replaces the worker
//!   itself. This route never stops a session a run may own; the one page a read can add is
//!   chrome-use's own, closed with its group unless that namespace is protected or the ledger lost
//!   it.
//! - A pass with no name to borrow reads in [`OWN_SESSION`], shown and let go in that pass.

use super::chrome_daemon::{ExtensionState, NoVerdict, extension_state_from, run_cli_json_at};
use crate::tools::chrome::AGENT_TAB_PREFIX;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use tracing::debug;

const TAB_READ_TIMEOUT: Duration = Duration::from_secs(15);

/// The share of a pass one phase of three browser reads is owed, each allowed [`TAB_READ_TIMEOUT`].
/// Stops get only what is left beyond it, so none can starve the reads that decide for every name.
pub(crate) const READ_PHASE_RESERVE: Duration = TAB_READ_TIMEOUT.saturating_mul(3);

const MIN_EXTENSION_VERSION: semver::Version = semver::Version::new(0, 5, 25);

/// Why one name is not settled yet: a silent leg establishes nothing, a left-open leg is the
/// browser's own answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RetryLeg {
    /// The browser or the helper never answered, so the name is simply tried again.
    Silent,
    /// The browser answered this run's close and left the tabs standing — a removal refused as not
    /// the extension's own ([`remove_answered`]), or success with an owned tab still there
    /// ([`verify`]).
    LeftOpen,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TabOutcome {
    Gone,
    /// Established: no route closes these tabs; the record stops retrying, the reclaim sweep keeps
    /// looking.
    Unclosable,
    /// The browser side did not settle it; retried later.
    Retry(RetryLeg),
}

/// What `extension status` reports about the door: the relay's live version, else the installed
/// one. The envelope's `installed` flag is NEITHER — that is the host manifest, written on every
/// start.
#[derive(Default, Clone)]
struct ExtensionStatus {
    live: Option<semver::Version>,
    installed: Option<semver::Version>,
    absent: bool,
    disabled: bool,
}

impl ExtensionStatus {
    /// Whether this host provably has no ownership door: an extension installed but disabled, one
    /// older than the gate, or one reported absent. An unreachable relay still reports a usable
    /// extension.
    fn door_missing(&self) -> bool {
        if self.disabled {
            return true;
        }
        let too_old = |version: &semver::Version| *version < MIN_EXTENSION_VERSION;
        match (&self.live, &self.installed) {
            (Some(live), _) => too_old(live),
            (None, Some(installed)) => too_old(installed),
            (None, None) => self.absent,
        }
    }
}

/// Whether `name`'s session belongs to a run that owns it again RIGHT NOW. Asked before each act,
/// because the reads before take seconds.
pub(crate) type OwnedAgain<'a> = &'a (dyn Fn(&str) -> bool + Send + Sync);

/// The chrome-use session this module's own reads run in; it must stay a name
/// [`crate::tools::chrome_daemon::is_mahbot_session_name`] sweeps, or a pass dying early strands
/// its group.
pub(crate) const OWN_SESSION: &str = "mahbot-chrome-ephemeral-tabs";

/// Every call this module has made through [`OWN_SESSION`], and the count a let-go already covered:
/// a pass owes the teardown exactly when a call happened since, and both let-gos advance it.
static DOOR_CALLS: AtomicU64 = AtomicU64::new(0);
static DOOR_RELEASED: AtomicU64 = AtomicU64::new(0);
/// Calls in flight right now: a let-go must never stop the session under one, so it defers to the
/// next pass.
static DOOR_IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);
/// Calls the browser answered successfully: a scratch group exists only if one did, since every
/// call runs with chrome-use's relay self-heal suppressed ([`own_scratch_group_possible`]).
static DOOR_ANSWERED: AtomicU64 = AtomicU64::new(0);
/// Whether an answer carried no decision this route can take ([`NoVerdict::Unreadable`]): a
/// mis-shaped element, no envelope, or neither verdict nor reason. The caller files one host-level
/// notice ([`saw_unreadable_answer`]).
static UNREADABLE_ANSWER: AtomicBool = AtomicBool::new(false);

/// Holds one [`DOOR_IN_FLIGHT`] count for as long as one call runs: dropped however the call ends,
/// so the count can never block a later let-go.
struct DoorCallInFlight;

impl Drop for DoorCallInFlight {
    fn drop(&mut self) {
        DOOR_IN_FLIGHT.fetch_sub(1, Ordering::SeqCst);
    }
}

/// One browser call through `session`: the session the work already has, so a pass with a name to
/// borrow mints none of ours (the counts above are [`OWN_SESSION`]'s alone). A session that is gone
/// is started by this call, chrome-use opening the page its daemon works in.
async fn door_call(
    cli: &Path,
    args: &[&str],
    session: &str,
    timeout: Duration,
) -> Result<Value, NoVerdict> {
    let ours = session == OWN_SESSION;
    // Only for a call of ours: a discarded guard still runs its `Drop` and underflows the count.
    let _in_flight = if ours {
        DOOR_CALLS.fetch_add(1, Ordering::SeqCst);
        DOOR_IN_FLIGHT.fetch_add(1, Ordering::SeqCst);
        Some(DoorCallInFlight)
    } else {
        None
    };
    let result = run_cli_json_at(cli, args, Some(session), timeout).await;
    if ours && result.is_ok() {
        DOOR_ANSWERED.fetch_add(1, Ordering::SeqCst);
    }
    result
}

/// Whether a scratch group could exist at all: true once the browser answered one of our calls
/// ([`DOOR_ANSWERED`]).
pub(crate) fn own_scratch_group_possible() -> bool {
    DOOR_ANSWERED.load(Ordering::SeqCst) > 0
}

pub(crate) fn saw_unreadable_answer() -> bool {
    UNREADABLE_ANSWER.load(Ordering::SeqCst)
}

/// Test-only: forget an unreadable answer so it cannot leak into another test's pass.
#[cfg(test)]
pub(crate) fn reset_unreadable_answer() {
    UNREADABLE_ANSWER.store(false, Ordering::SeqCst);
}

/// Let go of the session this module's own reads ran in: close the `about:blank` group its first
/// command opened through the extension's own door, then drop the chrome-use record with `--force`.
/// When the door did not confirm, the caller queues the name and asks the graceful stop — the one
/// route that closes the tabs a session created.
///
/// `true` when nothing of ours is known to be left: nothing owed, no call since the last let-go, a
/// call in flight, or the group confirmed gone. `false` means the reads ran and the browser did not
/// confirm. Passes CAN overlap (the driver and the shutdown flush), so a stop can land under a read
/// an overlapping pass just started, leaving those names retries.
pub(crate) async fn release_own_session(cli: &Path, deadline: Instant) -> bool {
    if DOOR_IN_FLIGHT.load(Ordering::SeqCst) != 0
        || DOOR_CALLS.load(Ordering::SeqCst) == DOOR_RELEASED.load(Ordering::SeqCst)
    {
        return true;
    }
    let gone = close_own_scratch_group(cli, deadline).await;
    if gone {
        // The marker is taken BEFORE the stop: the stop takes the daemon down, and a call an
        // overlapping pass starts in between would mint a new scratch group there.
        DOOR_RELEASED.fetch_max(DOOR_CALLS.load(Ordering::SeqCst), Ordering::SeqCst);
        // The ledger route took the group's tabs, so only chrome-use's record is left; `--force`
        // clears it without asking the browser again (a graceful stop on a session whose tab is
        // gone fails with "ownership was preserved").
        if let Some(timeout) = spawn_budget(deadline, crate::chrome::SESSION_STOP_TIMEOUT)
            && let Err(verdict) = run_cli_json_at(
                cli,
                &["session", "stop", "--force"],
                Some(OWN_SESSION),
                timeout,
            )
            .await
        {
            debug!(
                reason = %verdict.text(),
                "the browser-read session's record could not be dropped"
            );
        }
    }
    // An unconfirmed group is NOT stopped here: the caller's let-go step asks the graceful stop in
    // this same pass, and two `session stop` children on one session would race.
    gone
}

/// Close the scratch group [`OWN_SESSION`]'s daemon opened through the extension's own door, and
/// say whether the browser confirms it gone — `false` for a leg that answered nothing, and for a
/// group holding a tab the extension does not hold. No door-less fallback: the ledger decides which
/// ids may be removed, and the browser's own re-read ([`groups_gone`]) is the proof.
async fn close_own_scratch_group(cli: &Path, deadline: Instant) -> bool {
    let door = Door {
        cli,
        session: OWN_SESSION,
        deadline,
    };
    let Ok(groups) = read_live_groups(door).await else {
        return false;
    };
    let ids = group_ids_titled(&groups, OWN_SESSION);
    if ids.is_empty() {
        return true; // never opened, or already gone
    }
    let Ok((owned, tabs)) = read_ownership(door).await else {
        return false;
    };
    let targets = owned_group_tabs(&ids, &tabs, &owned);
    if targets.is_empty() {
        return false;
    }
    let _ = remove_tabs(door, &targets).await;
    // Success of the call is not proof: the browser's own answer is.
    groups_gone(door, &ids).await
}

/// Close the tabs of `names`, one outcome per name. `deadline` bounds the sequence: a call with no
/// budget left is not spawned. One pass per profile: an `extension call` reaches only its session's
/// profile.
pub(crate) async fn close_sessions(
    cli: &Path,
    names: &[String],
    deadline: Instant,
    owned_again: OwnedAgain<'_>,
) -> Vec<(String, TabOutcome)> {
    if names.is_empty() {
        return Vec::new();
    }
    let mut groups: BTreeMap<Option<String>, Vec<String>> = BTreeMap::new();
    let pins = crate::chrome::profile::pins();
    for name in names {
        groups
            .entry(pins.get(name).map(|profile| profile.dir.clone()))
            .or_default()
            .push(name.clone());
    }
    let mut outcomes = Vec::with_capacity(names.len());
    for group in groups.into_values() {
        outcomes.extend(close_group(cli, &group, deadline, owned_again).await);
    }
    outcomes
}

/// One profile's share of a close pass: every read and act runs through the group's first name,
/// which carries the profile the group is in.
async fn close_group(
    cli: &Path,
    names: &[String],
    deadline: Instant,
    owned_again: OwnedAgain<'_>,
) -> Vec<(String, TabOutcome)> {
    // The group's first name carries the profile. A group always has one, but this also runs from a
    // detached eviction where a panic would be silent, so the empty case ends the pass.
    let Some(session) = names.first().map(String::as_str) else {
        return Vec::new();
    };
    let door = Door {
        cli,
        session,
        deadline,
    };
    let mut outcomes: Vec<Option<TabOutcome>> = vec![None; names.len()];

    // The LIVE enumeration, and the only one: `extension state`'s `groups` map is the extension's
    // in-memory name→id map — empty after a service-worker restart — never the live group list.
    let groups = match read_live_groups(door).await {
        Ok(groups) => groups,
        Err(reason) => {
            let all_names: Vec<usize> = (0..names.len()).collect();
            fallback_outcomes(door, names, &all_names, &reason, owned_again, &mut outcomes).await;
            return zip_outcomes(names, outcomes);
        }
    };

    let matched: Vec<Vec<i64>> = names
        .iter()
        .map(|name| group_ids_titled(&groups, name))
        .collect();
    for (i, group_ids) in matched.iter().enumerate() {
        if group_ids.is_empty() {
            // No live group left nothing to close (a group with no tabs no longer exists), so the
            // common case settles here, on the one read.
            outcomes[i] = Some(TabOutcome::Gone);
        }
    }
    if matched.iter().all(Vec::is_empty) {
        return zip_outcomes(names, outcomes);
    }

    let (owned, tabs) = match read_ownership(door).await {
        Ok(ownership) => ownership,
        Err(reason) => {
            let affected: Vec<usize> = matched
                .iter()
                .enumerate()
                .filter_map(|(i, ids)| (!ids.is_empty()).then_some(i))
                .collect();
            fallback_outcomes(door, names, &affected, &reason, owned_again, &mut outcomes).await;
            return zip_outcomes(names, outcomes);
        }
    };

    let taken_back: Vec<bool> = names.iter().map(|name| owned_again(name)).collect();
    let plan = plan_removal(&matched, &tabs, &owned, &taken_back);
    for (i, settled) in plan.settled.iter().enumerate().filter(|(_, s)| s.is_some()) {
        outcomes[i].clone_from(settled);
    }

    if !plan.verifying.is_empty() {
        remove_and_verify(door, &matched, &plan, &owned, &mut outcomes).await;
    }

    // No name is called unclosable on one read: each gets the session's own route and a second read
    // of the browser first.
    let unclosable: Vec<usize> = outcomes
        .iter()
        .enumerate()
        .filter(|(_, outcome)| matches!(outcome, Some(TabOutcome::Unclosable)))
        .map(|(i, _)| i)
        .collect();
    if !unclosable.is_empty() {
        confirm_unclosable(
            door,
            names,
            &matched,
            &unclosable,
            owned_again,
            &mut outcomes,
        )
        .await;
    }
    zip_outcomes(names, outcomes)
}

/// Titles of every live tab group whose name starts with [`AGENT_TAB_PREFIX`]. `Err` carries the
/// reason the browser could not be asked.
pub(crate) async fn agent_group_names(
    cli: &Path,
    session: &str,
    deadline: Instant,
) -> Result<Vec<String>, NoVerdict> {
    let door = Door {
        cli,
        session,
        deadline,
    };
    let groups = read_live_groups(door).await?;
    Ok(groups
        .into_iter()
        .map(|group| group.title)
        .filter(|title| title.starts_with(AGENT_TAB_PREFIX))
        .collect())
}

/// Let go of a session chrome-use's own record still claims: one `chrome-use` child per name takes
/// the daemon down, and the verb follows what the name still waits for.
///
/// A settled run's session is bookkeeping — its tabs went through the ledger — so `session stop
/// --force` drops the record; a GRACEFUL stop on such a record fails with "ownership was preserved"
/// and keeps it. [`OWN_SESSION`] is here for the opposite reason: only the graceful stop reaches
/// tabs the ledger lost.
///
/// One sequential child each, so `deadline` can cut the sequence short.
pub(crate) async fn forget_settled_sessions(
    cli: &Path,
    names: &[String],
    deadline: Instant,
    owned_again: OwnedAgain<'_>,
) -> LetGoOutcome {
    let mut outcome = LetGoOutcome::default();
    for (index, name) in names.iter().enumerate() {
        if owned_again(name) {
            outcome.owned.push(name.clone());
            continue;
        }
        // The verb each name still waits for: a settled run's session has only its record left, the
        // scratch session may still have its group.
        let ours = name == OWN_SESSION;
        let stop: &[&str] = if ours {
            &["session", "stop"]
        } else {
            &["session", "stop", "--force"]
        };
        if ours && DOOR_IN_FLIGHT.load(Ordering::SeqCst) != 0 {
            // A call of ours is running in this session: a stop now would end it under that call.
            // Deferred, not failed — nothing is owed until that call and the let-go step behind it.
            outcome.busy.push(name.clone());
            continue;
        }
        // The calls this stop covers, read before it runs: one an overlapping pass starts meanwhile
        // is that pass's to let go.
        let calls_before_stop = ours.then(|| DOOR_CALLS.load(Ordering::SeqCst));
        let Some(timeout) = spawn_budget(deadline, crate::chrome::SESSION_STOP_TIMEOUT) else {
            outcome.deferred.extend(names[index..].iter().cloned());
            return outcome;
        };
        // Whether this stop got its whole bound, read off the budget above: a helper whose daemon
        // is up answers well inside it, but only a whole one's failure may be charged.
        let whole = timeout == crate::chrome::SESSION_STOP_TIMEOUT;
        match run_cli_json_at(cli, stop, Some(name), timeout).await {
            // The helper settled the session: its record is gone and, for the scratch session, its
            // group too — the reads covered are no longer owed. `fetch_max`, so an overlapping pass
            // is not pulled back.
            Ok(_) => {
                if let Some(calls) = calls_before_stop {
                    DOOR_RELEASED.fetch_max(calls, Ordering::SeqCst);
                }
                outcome.settled.push(name.clone());
            }
            Err(verdict) => {
                if whole {
                    // Its whole bound and still not settled: the record is there, so the name comes
                    // back for the caller to queue.
                    debug!(
                        name = %name,
                        reason = %verdict.text(),
                        "a settled chrome session could not be let go"
                    );
                    outcome.tried.push(name.clone());
                } else {
                    // Cut short: the name is kept but not charged for an answer never heard
                    // ([`LetGoOutcome::deferred`]).
                    debug!(
                        name = %name,
                        reason = %verdict.text(),
                        "a settled chrome session's stop was cut to the pass's remaining budget"
                    );
                    outcome.deferred.push(name.clone());
                }
            }
        }
    }
    outcome
}

/// What one [`forget_settled_sessions`] sequence came to: one class per name it did not let go of,
/// and the names it did.
#[derive(Default)]
pub(crate) struct LetGoOutcome {
    /// Names the helper settled: the record is gone (and its group, for [`OWN_SESSION`]), so
    /// nothing is owed.
    pub(crate) settled: Vec<String>,
    /// Names a `session stop` ran for with its whole bound and did not settle — the only ones
    /// charged a failed attempt.
    pub(crate) tried: Vec<String>,
    /// Names whose session a run owns again: stopping one would end that run's session, so they are
    /// not ours to retry.
    pub(crate) owned: Vec<String>,
    /// Names the pass could not give a stop its whole bound: budget spent before spawning, or a
    /// stop cut short. Nothing may be charged — deferred, not failed.
    pub(crate) deferred: Vec<String>,
    /// [`OWN_SESSION`] while a call of ours runs in it: nothing is owed until that call and its
    /// pass's let-go step are done.
    pub(crate) busy: Vec<String>,
}

/// One pass's browser side: the chrome-use binary, the session every read and removal runs in
/// ([`close_sessions`] chooses it), and the shared deadline.
#[derive(Debug, Clone, Copy)]
struct Door<'a> {
    cli: &'a Path,
    session: &'a str,
    deadline: Instant,
}

impl Door<'_> {
    /// One browser read within this pass's deadline, noting an unreadable answer as it passes.
    async fn read(&self, args: &[&str]) -> Result<Value, NoVerdict> {
        let timeout = spawn_budget(self.deadline, TAB_READ_TIMEOUT).ok_or(NoVerdict::TimedOut)?;
        door_call(self.cli, args, self.session, timeout)
            .await
            .map_err(note_unreadable)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct LiveGroup {
    id: i64,
    title: String,
}

pub(crate) fn spawn_budget(deadline: Instant, cap: Duration) -> Option<Duration> {
    let remaining = deadline.saturating_duration_since(Instant::now());
    (!remaining.is_zero()).then(|| remaining.min(cap))
}

/// The bound for a `session stop` whose failure may be charged: its whole
/// [`crate::chrome::SESSION_STOP_TIMEOUT`] while `deadline` holds that much, `None` otherwise — a
/// stop cut short would read as a route tried when it was not, so both callers defer on `None`.
/// [`release_own_session`] and [`forget_settled_sessions`] spawn through [`spawn_budget`] instead;
/// the latter charges only a stop that got its whole bound.
fn stop_budget(deadline: Instant) -> Option<Duration> {
    let remaining = deadline.saturating_duration_since(Instant::now());
    (remaining >= crate::chrome::SESSION_STOP_TIMEOUT)
        .then_some(crate::chrome::SESSION_STOP_TIMEOUT)
}

/// Whether a failed call says nothing about the tabs rather than deciding them: it never got past
/// the browser side's own structure — the transport, the daemon, a wrapper, a refusal not about
/// ownership — or it was cut off at our own bound ([`NoVerdict::TimedOut`]).
fn proved_nothing_about_the_tabs(reason: &NoVerdict) -> bool {
    match reason {
        NoVerdict::TimedOut | NoVerdict::SpawnFailure | NoVerdict::Unreadable => true,
        NoVerdict::Reported(message) => crate::chrome::contract::unreached_browser_error(message),
    }
}

/// Note a [`NoVerdict::Unreadable`] as it passes: the answer carried no decision this route can
/// take, which the caller owes the owner as a fact about the host ([`saw_unreadable_answer`]).
fn note_unreadable(reason: NoVerdict) -> NoVerdict {
    if matches!(reason, NoVerdict::Unreadable) {
        UNREADABLE_ANSWER.store(true, Ordering::SeqCst);
    }
    reason
}

/// A name this pass could not settle. The cause is logged at `debug!` — not durable — and only the
/// leg travels: the caller owes one Issues row per left-open name.
fn retry(leg: RetryLeg, cause: &str) -> TabOutcome {
    debug!(
        cause,
        "chrome tab close not settled — retrying on a later pass"
    );
    TabOutcome::Retry(leg)
}

/// Leave every name in `indexes` a retry with the same `cause`: one browser read that did not
/// happen decides for every name at once.
fn retry_all(
    outcomes: &mut [Option<TabOutcome>],
    indexes: impl IntoIterator<Item = usize>,
    cause: &str,
) {
    for index in indexes {
        outcomes[index] = Some(retry(RetryLeg::Silent, cause));
    }
}

async fn read_live_groups(door: Door<'_>) -> Result<Vec<LiveGroup>, NoVerdict> {
    let envelope = door
        .read(&["extension", "call", "tabGroups.query", "{}"])
        .await?;
    parse_live_groups(&envelope).map_err(note_unreadable)
}

/// Whether none of `group_ids` is in the browser's live group list — the browser's own answer to
/// "did the removal take", never the call's exit status.
async fn groups_gone(door: Door<'_>, group_ids: &[i64]) -> bool {
    read_live_groups(door)
        .await
        .is_ok_and(|live| live.iter().all(|group| !group_ids.contains(&group.id)))
}

async fn read_ownership(
    door: Door<'_>,
) -> Result<(HashSet<i64>, HashMap<i64, Vec<i64>>), NoVerdict> {
    let owned = read_owned_tabs(door).await?;
    let tabs = read_tabs_by_group(door).await?;
    Ok((owned, tabs))
}

async fn read_owned_tabs(door: Door<'_>) -> Result<HashSet<i64>, NoVerdict> {
    let envelope = door.read(&["extension", "state"]).await?;
    parse_owned_tabs(&envelope).map_err(note_unreadable)
}

async fn read_tabs_by_group(door: Door<'_>) -> Result<HashMap<i64, Vec<i64>>, NoVerdict> {
    let envelope = door
        .read(&["extension", "call", "tabs.query", "{}"])
        .await?;
    parse_tabs_by_group(&envelope).map_err(note_unreadable)
}

/// Ask chrome-use what the browser side says about itself. `None` for every leg that answered
/// nothing readable — the caller then treats the door as "cannot establish".
async fn read_extension_status(door: Door<'_>) -> Option<ExtensionStatus> {
    let envelope = door.read(&["extension", "status"]).await.ok()?;
    Some(parse_extension_status(&envelope))
}

pub(crate) async fn ownership_door_missing(cli: &Path, session: &str, deadline: Instant) -> bool {
    read_extension_status(Door {
        cli,
        session,
        deadline,
    })
    .await
    .is_some_and(|status| status.door_missing())
}

/// Remove `tab_ids` in one call. The ids are the call's single argument — a nested array, because
/// the extension spreads the JSON as `chrome.tabs.remove`'s positional arguments, so `[[1,2]]` is
/// one argument while `[1,2]` would be a tab id and a callback.
async fn remove_tabs(door: Door<'_>, tab_ids: &[i64]) -> Result<(), NoVerdict> {
    let timeout = spawn_budget(door.deadline, TAB_READ_TIMEOUT).ok_or(NoVerdict::TimedOut)?;
    let payload = serde_json::to_string(&[tab_ids]).expect("an array of tab ids always serializes");
    door_call(
        door.cli,
        &["extension", "call", "tabs.remove", &payload],
        door.session,
        timeout,
    )
    .await
    .map(|_| ())
}

/// The extension's own words when it refuses a `tabs.remove`, relayed verbatim through the helper's
/// error field: `call: tabs.remove refused — tab N is not owned by this relay …`. Only this
/// fragment counts as the browser answering; a rephrase upstream degrades the leg to
/// [`RetryLeg::Silent`].
const REFUSAL_FRAGMENT: &str = "not owned by this relay";

/// Whether a failed `tabs.remove` was the browser answering about the tabs or a leg that proved
/// nothing: an unconnected relay, a wedged daemon, a capability or CLI rejection, a cut-off call
/// and an unreadable answer all settle nothing.
fn remove_answered(reason: &NoVerdict) -> bool {
    let NoVerdict::Reported(message) = reason else {
        return false;
    };
    message.contains(REFUSAL_FRAGMENT)
}

/// Hand [`RemovalPlan::tab_ids`] to the browser's removal door, then settle every
/// [`RemovalPlan::verifying`] name from the fresh read ([`verify`]): the call's success is never
/// proof.
async fn remove_and_verify(
    door: Door<'_>,
    matched: &[Vec<i64>],
    plan: &RemovalPlan,
    owned: &HashSet<i64>,
    outcomes: &mut [Option<TabOutcome>],
) {
    let remove_leg = match remove_tabs(door, &plan.tab_ids).await {
        Ok(()) => RetryLeg::LeftOpen,
        Err(reason) => {
            // A failed call closes nothing but is not a verdict either — the browser's answers
            // still decide. A ledger that no longer holds these tabs is a verdict even here; tabs
            // it still lists leave it a retry.
            debug!(
                reason = %reason.text(),
                "chrome tabs.remove did not go through — reading the browser again"
            );
            if remove_answered(&reason) {
                RetryLeg::LeftOpen
            } else {
                RetryLeg::Silent
            }
        }
    };
    verify(door, matched, &plan.verifying, owned, remove_leg, outcomes).await;
}

/// The fallback for an answer this module could not get: a host with no ownership door takes
/// chrome-use's `session stop` by name for the names in `indices`; any other outcome leaves them
/// `Retry`. The door is probed once per failing profile group ([`ownership_door_missing`]).
async fn fallback_outcomes(
    door: Door<'_>,
    names: &[String],
    indices: &[usize],
    reason: &NoVerdict,
    owned_again: OwnedAgain<'_>,
    outcomes: &mut [Option<TabOutcome>],
) {
    if ownership_door_missing(door.cli, door.session, door.deadline).await {
        stop_by_name(door, names, indices, owned_again, outcomes).await;
        return;
    }
    retry_all(outcomes, indices.iter().copied(), reason.text());
}

/// The extension cannot answer ownership queries, so close each session the only way left:
/// chrome-use's `session stop` by name, in [`rotated_order`]. A stop reported as done settles the
/// name — success means every tab it CREATED is closed — while every failure stays a retry.
async fn stop_by_name(
    door: Door<'_>,
    names: &[String],
    indices: &[usize],
    owned_again: OwnedAgain<'_>,
    outcomes: &mut [Option<TabOutcome>],
) {
    for slot in rotated_order(indices.len()) {
        let index = indices[slot];
        let name = &names[index];
        if owned_again(name) {
            outcomes[index] = Some(retry(RetryLeg::Silent, "the run owns its session again"));
            continue;
        }
        let Some(timeout) = stop_budget(door.deadline) else {
            outcomes[index] = Some(retry(
                RetryLeg::Silent,
                "the attempt budget no longer holds a whole stop",
            ));
            continue;
        };
        outcomes[index] = Some(
            match run_cli_json_at(door.cli, &["session", "stop"], Some(name), timeout).await {
                Ok(_) => TabOutcome::Gone,
                Err(verdict) => retry(RetryLeg::Silent, verdict.text()),
            },
        );
    }
}

/// Verify a removal from the browser's own answers: re-read the live groups and, for a name whose
/// groups survive, the tabs still in them, read by [`settled_by_tabs`] — the reading the removal
/// was planned with, so a name cannot mean one thing before the call and another after.
/// `remove_leg` is the browser's answer about the call that did not close every tab.
async fn verify(
    door: Door<'_>,
    matched: &[Vec<i64>],
    verifying: &[usize],
    owned: &HashSet<i64>,
    remove_leg: RetryLeg,
    outcomes: &mut [Option<TabOutcome>],
) {
    let live = match read_live_groups(door).await {
        Ok(groups) => groups,
        Err(reason) => {
            retry_all(outcomes, verifying.iter().copied(), reason.text());
            return;
        }
    };
    let live_ids: HashSet<i64> = live.into_iter().map(|group| group.id).collect();

    let mut surviving: Vec<(usize, Vec<i64>)> = Vec::new();
    for &i in verifying {
        let group_ids: Vec<i64> = matched[i]
            .iter()
            .copied()
            .filter(|id| live_ids.contains(id))
            .collect();
        if group_ids.is_empty() {
            outcomes[i] = Some(TabOutcome::Gone);
        } else {
            surviving.push((i, group_ids));
        }
    }
    if surviving.is_empty() {
        return;
    }

    let tabs = match read_tabs_by_group(door).await {
        Ok(tabs) => tabs,
        Err(reason) => {
            retry_all(outcomes, surviving.iter().map(|(i, _)| *i), reason.text());
            return;
        }
    };
    for (i, group_ids) in surviving {
        // A group still holding a tab the extension owns was not closed; one holding only tabs it
        // does not own is a leftover no route can close; one whose tabs all left is simply gone.
        outcomes[i] = Some(match settled_by_tabs(&tabs_of(&group_ids, &tabs), owned) {
            Some(settled) => settled,
            None => retry(remove_leg, "the browser did not remove the session's tabs"),
        });
    }
}

/// Where the next rotated stop order starts, shared by the confirmation ([`confirm_unclosable`])
/// and the door-less fallback ([`stop_by_name`]). Process-wide and monotonic: nothing in it is per
/// name.
static STOP_ROTATION: AtomicUsize = AtomicUsize::new(0);

/// The order one pass asks its stops in — one further along on every call. A pass's stop slice fits
/// about one stop, so a stable order would spend it on the same leading names while the tail never
/// got its turn; on a door-less host that tail is exactly what would be left open.
fn rotated_order(len: usize) -> impl Iterator<Item = usize> {
    let rotation = if len == 0 {
        0
    } else {
        STOP_ROTATION.fetch_add(1, Ordering::Relaxed) % len
    };
    (0..len).map(move |offset| (offset + rotation) % len)
}

/// The last word before a name is called a leftover no route can close.
///
/// The ledger holds none of the tabs in that name's group, which is why no `tabs.remove` may be
/// asked for them. Two things can be true instead: chrome-use's own per-session record
/// (endpoint-bound, but it may still match) can close the tabs it created, and the ledger read may
/// simply have failed. So the other route is asked once and the browser read again: only an answer
/// that REPEATS is the verdict.
async fn confirm_unclosable(
    door: Door<'_>,
    names: &[String],
    matched: &[Vec<i64>],
    indexes: &[usize],
    owned_again: OwnedAgain<'_>,
    outcomes: &mut [Option<TabOutcome>],
) {
    // The stops are best-effort extra routes and their answers are not read: the reads below decide
    // every name except those a cut-short stop left queued.
    let stops_until = door
        .deadline
        .checked_sub(READ_PHASE_RESERVE)
        .unwrap_or(door.deadline);
    let order: Vec<usize> = rotated_order(indexes.len())
        .map(|offset| indexes[offset])
        .collect();
    // The names the reads must NOT conclude: one whose run owns the session again, one whose stop
    // proved nothing. Both stay queued — a route that may close it has not been tried.
    let mut keep_queued: HashSet<usize> = HashSet::new();
    for (position, &i) in order.iter().enumerate() {
        // The reads took seconds; stopping a session is what ends the run driving it if one is
        // back, so the session's own route is asked only while that run is still gone.
        if owned_again(&names[i]) {
            outcomes[i] = Some(retry(RetryLeg::Silent, "the run owns its session again"));
            keep_queued.insert(i);
            continue;
        }
        let Some(timeout) = stop_budget(stops_until) else {
            for &j in &order[position..] {
                outcomes[j] = Some(retry(
                    RetryLeg::Silent,
                    "the pass's stop slice no longer holds a whole stop",
                ));
                keep_queued.insert(j);
            }
            break;
        };
        // Whatever this call answers is not the verdict: a host WITH the door has the browser as
        // its authority, so this is one more route tried — and a failure that proved nothing is not
        // even that.
        match run_cli_json_at(door.cli, &["session", "stop"], Some(&names[i]), timeout).await {
            Err(verdict) if proved_nothing_about_the_tabs(&verdict) => {
                outcomes[i] = Some(retry(
                    RetryLeg::Silent,
                    "the session's own stop proved nothing about the tabs",
                ));
                keep_queued.insert(i);
            }
            Err(verdict) => debug!(
                name = %names[i],
                reason = %verdict.text(),
                "the session's own stop route did not close its tabs"
            ),
            Ok(_) => {}
        }
    }
    // Nothing left to read for: every name here is already answered as a retry, and the concluding
    // loop skips exactly those, so the three reads would decide nothing.
    if keep_queued.len() == indexes.len() {
        return;
    }
    let (owned, tabs) = match read_ownership(door).await {
        Ok(ownership) => ownership,
        Err(reason) => {
            retry_all(outcomes, indexes.iter().copied(), reason.text());
            return;
        }
    };
    let live = match read_live_groups(door).await {
        Ok(live) => live,
        Err(reason) => {
            retry_all(outcomes, indexes.iter().copied(), reason.text());
            return;
        }
    };
    let live_ids: HashSet<i64> = live.into_iter().map(|group| group.id).collect();
    for &i in indexes {
        // A name a run took back while this ran, or one whose stop proved nothing, is NOT read from
        // the browser: that would write a verdict about tabs a live run owns, or one no route was
        // tried for.
        if keep_queued.contains(&i) {
            continue;
        }
        let group_ids: Vec<i64> = matched[i]
            .iter()
            .copied()
            .filter(|id| live_ids.contains(id))
            .collect();
        outcomes[i] = Some(match settled_by_tabs(&tabs_of(&group_ids, &tabs), &owned) {
            Some(settled) => settled,
            None => retry(
                RetryLeg::Silent,
                "the browser still holds a tab the extension owns",
            ),
        });
    }
}

struct RemovalPlan {
    /// One slot per requested name: known outcomes, `None` where the remove call must settle it.
    settled: Vec<Option<TabOutcome>>,
    tab_ids: Vec<i64>,
    verifying: Vec<usize>,
}

fn group_ids_titled(groups: &[LiveGroup], title: &str) -> Vec<i64> {
    groups
        .iter()
        .filter(|group| group.title == title)
        .map(|group| group.id)
        .collect()
}

/// What the browser's own answer ALREADY settles about one name's tabs: `None` while a tab the
/// extension owns is still there. Shared by [`plan_removal`] and [`verify`] so one answer is never
/// read two ways.
fn settled_by_tabs(tabs: &[i64], owned: &HashSet<i64>) -> Option<TabOutcome> {
    if tabs.is_empty() {
        return Some(TabOutcome::Gone);
    }
    if tabs.iter().all(|tab| !owned.contains(tab)) {
        return Some(TabOutcome::Unclosable);
    }
    None
}

fn plan_removal(
    matched: &[Vec<i64>],
    tabs_by_group: &HashMap<i64, Vec<i64>>,
    owned: &HashSet<i64>,
    taken_back: &[bool],
) -> RemovalPlan {
    let mut settled: Vec<Option<TabOutcome>> = vec![None; matched.len()];
    let mut tab_ids: Vec<i64> = Vec::new();
    let mut seen: HashSet<i64> = HashSet::new();
    let mut verifying: Vec<usize> = Vec::new();
    for (i, group_ids) in matched.iter().enumerate() {
        if group_ids.is_empty() {
            // No live group of that title: nothing to close, whoever owns the name — and the
            // liveness re-check below must not turn that into a retry.
            settled[i] = Some(TabOutcome::Gone);
            continue;
        }
        if taken_back[i] {
            settled[i] = Some(retry(RetryLeg::Silent, "the run owns its sessions again"));
            continue;
        }
        let tabs = tabs_of(group_ids, tabs_by_group);
        if let Some(outcome) = settled_by_tabs(&tabs, owned) {
            settled[i] = Some(outcome);
            continue;
        }
        for tab in owned_group_tabs(group_ids, tabs_by_group, owned) {
            if seen.insert(tab) {
                tab_ids.push(tab);
            }
        }
        verifying.push(i);
    }
    RemovalPlan {
        settled,
        tab_ids,
        verifying,
    }
}

fn tabs_of(group_ids: &[i64], tabs_by_group: &HashMap<i64, Vec<i64>>) -> Vec<i64> {
    let mut tabs: Vec<i64> = group_ids
        .iter()
        .filter_map(|id| tabs_by_group.get(id))
        .flatten()
        .copied()
        .collect();
    tabs.sort_unstable();
    tabs.dedup();
    tabs
}

/// The tabs of `group_ids` the extension's ledger holds — the only ids `tabs.remove` may be asked
/// for, since it refuses the whole call otherwise.
fn owned_group_tabs(
    group_ids: &[i64],
    tabs_by_group: &HashMap<i64, Vec<i64>>,
    owned: &HashSet<i64>,
) -> Vec<i64> {
    tabs_of(group_ids, tabs_by_group)
        .into_iter()
        .filter(|tab| owned.contains(tab))
        .collect()
}

/// One `(name, outcome)` per requested name, in the order given. Every name is decided by now; a
/// gap is a bug, so a missing or undecided slot comes back as a retry — a panic here kills the
/// release task for the whole boot. Extra outcomes beyond `names.len()` are ignored.
fn zip_outcomes(names: &[String], outcomes: Vec<Option<TabOutcome>>) -> Vec<(String, TabOutcome)> {
    let mut outcomes = outcomes.into_iter();
    names
        .iter()
        .cloned()
        .map(|name| {
            let outcome = outcomes.next().flatten().unwrap_or_else(|| {
                retry(
                    RetryLeg::Silent,
                    "this pass left a requested name undecided",
                )
            });
            (name, outcome)
        })
        .collect()
}

fn data_array<'a>(envelope: &'a Value, key: &str) -> Result<&'a [Value], NoVerdict> {
    envelope
        .get("data")
        .and_then(|data| data.get(key))
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .ok_or(NoVerdict::Unreadable)
}

/// The live group list out of a `tabGroups.query` envelope. `Err` when the answer carried no
/// readable list — a refusal, never "nothing exists" — or a group has no integer `id` or no string
/// `title`: a group dropped silently would read as gone, the one verdict this route must never
/// invent.
fn parse_live_groups(envelope: &Value) -> Result<Vec<LiveGroup>, NoVerdict> {
    data_array(envelope, "result")?
        .iter()
        .map(|group| {
            Ok(LiveGroup {
                id: group
                    .get("id")
                    .and_then(Value::as_i64)
                    .ok_or(NoVerdict::Unreadable)?,
                title: group
                    .get("title")
                    .and_then(Value::as_str)
                    .ok_or(NoVerdict::Unreadable)?
                    .to_string(),
            })
        })
        .collect()
}

/// The extension's `ownedTabs` ledger. Only the ledger is read: `data.groups` in the same answer is
/// the extension's in-memory name→id map, empty after a service-worker restart, never the live
/// group list. A non-integer element makes the whole answer unreadable — a swallowed entry would
/// read as a tab the extension does not hold.
fn parse_owned_tabs(envelope: &Value) -> Result<HashSet<i64>, NoVerdict> {
    data_array(envelope, "ownedTabs")?
        .iter()
        .map(|tab| tab.as_i64().ok_or(NoVerdict::Unreadable))
        .collect()
}

/// The tabs out of a `tabs.query` envelope, indexed by group; `groupId` `-1` is an ungrouped tab,
/// which belongs to no session's group. A tab with no integer `id` or `groupId` makes the whole
/// answer unreadable.
fn parse_tabs_by_group(envelope: &Value) -> Result<HashMap<i64, Vec<i64>>, NoVerdict> {
    let mut by_group: HashMap<i64, Vec<i64>> = HashMap::new();
    for tab in data_array(envelope, "result")? {
        let id = tab
            .get("id")
            .and_then(Value::as_i64)
            .ok_or(NoVerdict::Unreadable)?;
        let group = tab
            .get("groupId")
            .and_then(Value::as_i64)
            .ok_or(NoVerdict::Unreadable)?;
        if group >= 0 {
            by_group.entry(group).or_default().push(id);
        }
    }
    Ok(by_group)
}

/// What the browser side reports about the door out of an `extension status` envelope: the live and
/// installed versions (see [`ExtensionStatus`]), the absent flag — the CLI's explicit null, read by
/// [`extension_state_from`] so the rule has one home — and whether it is installed but disabled.
fn parse_extension_status(envelope: &Value) -> ExtensionStatus {
    let version = |value: Option<&Value>| {
        value
            .and_then(Value::as_str)
            .and_then(|raw| semver::Version::parse(raw).ok())
    };
    let data = envelope.get("data");
    let state = extension_state_from(envelope);
    ExtensionStatus {
        live: version(data.and_then(|data| data.get("liveExtensionVersion"))),
        installed: version(
            data.and_then(|data| data.get("chromeExtension"))
                .and_then(|extension| extension.get("version")),
        ),
        absent: state == ExtensionState::Absent,
        disabled: state == ExtensionState::Disabled,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The order rotates one name further on every call, so a single-stop slice does not spend
    /// itself on the same leading name; a lone name is always itself.
    #[test]
    #[serial_test::serial(chrome_release)]
    fn rotated_order_moves_the_start_by_one_each_call() {
        let len = 5;
        let first: Vec<usize> = rotated_order(len).collect();
        let second: Vec<usize> = rotated_order(len).collect();
        assert_eq!(
            second,
            (0..len)
                .map(|offset| (offset + first[0] + 1) % len)
                .collect::<Vec<_>>(),
            "one step further along than the call before it"
        );
        assert_eq!(rotated_order(1).collect::<Vec<_>>(), vec![0]);
    }

    #[test]
    fn zip_outcomes_retries_missing_and_undecided_slots() {
        let names = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let outcomes = vec![Some(TabOutcome::Gone), None];
        let zipped = zip_outcomes(&names, outcomes);
        assert_eq!(zipped.len(), names.len());
        assert_eq!(zipped[0], ("a".to_string(), TabOutcome::Gone));
        for (name, outcome) in &zipped[1..] {
            assert_eq!(outcome, &TabOutcome::Retry(RetryLeg::Silent), "{name}");
        }
        // Extra outcomes beyond the requested names are ignored.
        let extra = zip_outcomes(
            &names[..1],
            vec![Some(TabOutcome::Gone), Some(TabOutcome::Gone)],
        );
        assert_eq!(extra.len(), 1);
    }

    #[test]
    fn names_match_group_titles_exactly() {
        let groups = vec![
            LiveGroup {
                id: 1,
                title: "agent-tab-aaaa-bbbb-a".to_string(),
            },
            LiveGroup {
                id: 2,
                title: "agent-tab-aaaa-bbbb-a".to_string(),
            },
            LiveGroup {
                id: 3,
                title: "not-a-session".to_string(),
            },
        ];
        let names = [
            "agent-tab-aaaa-bbbb-a".to_string(),
            "agent-tab-aaaa-bbbb-a-renamed".to_string(),
        ];
        assert_eq!(group_ids_titled(&groups, &names[0]), vec![1, 2]);
        assert!(group_ids_titled(&groups, &names[1]).is_empty());
    }

    #[test]
    fn the_plan_settles_every_group_by_what_the_browser_holds() {
        {
            let case = "plan splits gone unclosable and closeable";
            let tabs_by_group =
                HashMap::from([(10, vec![100, 101]), (11, vec![200]), (12, vec![300])]);
            let owned: HashSet<i64> = [100, 200].into_iter().collect();
            // name 0: no group -> Gone; name 1: owned tab in group -> closeable name 2: only unheld
            // tabs -> Unclosable
            let matched = vec![vec![], vec![10], vec![12]];
            let plan = plan_removal(&matched, &tabs_by_group, &owned, &[false; 3]);
            assert_eq!(plan.settled[0], Some(TabOutcome::Gone), "case {case}");
            assert_eq!(plan.settled[1], None, "case {case}");
            assert_eq!(plan.settled[2], Some(TabOutcome::Unclosable), "case {case}");
            assert_eq!(plan.tab_ids, vec![100], "case {case}");
            assert_eq!(plan.verifying, vec![1], "case {case}");
        }
        {
            let case = "a group with no tabs is gone";
            let tabs_by_group = HashMap::new();
            let owned: HashSet<i64> = [100].into_iter().collect();
            let plan = plan_removal(&[vec![10]], &tabs_by_group, &owned, &[false]);
            assert_eq!(plan.settled[0], Some(TabOutcome::Gone), "case {case}");
            assert!(plan.tab_ids.is_empty(), "case {case}");
            assert!(plan.verifying.is_empty(), "case {case}");
        }
    }

    #[test]
    fn a_name_taken_back_mid_pass_leaves_a_live_group_alone() {
        let tabs_by_group = HashMap::from([(10, vec![100])]);
        let owned: HashSet<i64> = [100].into_iter().collect();
        let plan = plan_removal(&[vec![10]], &tabs_by_group, &owned, &[true]);
        assert_eq!(
            plan.settled[0],
            Some(TabOutcome::Retry(RetryLeg::Silent)),
            "the caller keeps its record and closes nothing"
        );
        assert!(plan.tab_ids.is_empty());
        assert!(plan.verifying.is_empty());

        // A name with no live group is gone whoever owns it: the re-check is about tabs to leave
        // alone, and there are none.
        let absent = plan_removal(&[vec![]], &tabs_by_group, &owned, &[true]);
        assert_eq!(absent.settled[0], Some(TabOutcome::Gone));
    }

    /// Only the extension's own refusal sentence is the browser answering about the tabs. A
    /// structured error that says nothing about them — a relay, daemon or wrapper, a CLI rejection,
    /// a timeout — proves nothing.
    #[test]
    fn only_the_extensions_own_refusal_counts_as_an_answered_close() {
        let refusal = NoVerdict::Reported(
            "call: tabs.remove refused — tab 7 is not owned by this relay (agent-created or \
             adopted tabs only)"
                .to_string(),
        );
        assert!(remove_answered(&refusal));
        assert!(!proved_nothing_about_the_tabs(&refusal));
        for never in [
            NoVerdict::Reported("relay isn't connected".to_string()),
            NoVerdict::Reported("Browser not launched".to_string()),
            NoVerdict::Reported(
                "could not drive your Chrome through the ab-connect extension".to_string(),
            ),
            NoVerdict::Reported(
                "extension call requires ab-connect 0.5.25 or newer (the extension did not \
                 announce the `call` capability)"
                    .to_string(),
            ),
            NoVerdict::Reported("CDP command timed out after 30s: ABExt.call".to_string()),
            NoVerdict::TimedOut,
            NoVerdict::SpawnFailure,
            NoVerdict::Unreadable,
        ] {
            assert!(
                !remove_answered(&never),
                "{never:?} must not read as a refusal"
            );
            assert!(
                proved_nothing_about_the_tabs(&never),
                "{never:?} must prove nothing about the tabs"
            );
        }
    }
}
