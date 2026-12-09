//! Automation persistence and fire routing for the Assistant session: the
//! `add_automation` / `list_automations` / `remove_automation` tools and the periodic sweep that
//! routes due automations back into the Assistant's own session as user-role messages.
//!
//! An automation optionally carries a [`StoredTrigger`] — one tool plus its arguments, either a
//! shared-folder script or a built-in the arming role's own set holds — which at fire time runs as
//! the automation's owner in the owner's personal workspace, and only what the check reported
//! decides whether the Assistant is woken at all. [`TriggerOutcome`] is the one statement of what a
//! check that did not report cleanly costs.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::sync::LazyLock;
use std::time::Duration;

use anyhow::Context as _;
use anyhow::Result;
use chrono::{DateTime, Duration as ChronoDuration};

use crate::Workspace;
use crate::db;
use crate::tools::custom::AccountTools;
use crate::tools::custom::{CallRefusal, ScriptGrant};
use crate::tools::shell::ProgramOutcome;
use crate::util::UnwrapPoison;

crate::define_store! {
    pub(crate) static AUTOMATIONS: AutomationStore,
    expect = "AUTOMATIONS not initialized — call init_all_stores() first",
}

crate::columns! {
    AUTOMATION_COLUMNS [AUTOMATION] {
        ID                  => "id",
        SESSION_ID          => "session_id",
        USER_NAME           => "user_name",
        KIND                => "kind",
        TEXT                => "text",
        TRIGGER             => "trigger",
        ROLE                => "role",
        IDENTIFIER          => "identifier",
        WORKSPACE           => "workspace",
        INTERVAL_SECONDS    => "interval_seconds",
        NEXT_FIRE_AT        => "next_fire_at",
        UNFINISHED_ATTEMPTS => "unfinished_attempts",
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Automation {
    pub id: String,
    pub session_id: String,
    /// The raw (un-escaped) user the automation belongs to.
    pub user_name: String,
    pub kind: String,
    pub text: String,
    pub trigger: Option<StoredTrigger>,
    pub role: Option<String>,
    pub identifier: Option<String>,
    /// The folder the role's launch runs in (a managed workspace name, a `personal:{user}` key,
    /// or an absolute path); `None` = the owner's personal folder.
    pub workspace: Option<String>,
    pub interval_seconds: Option<i64>,
    /// RFC3339 UTC next fire time: the moment the pending occurrence is due for. A retry never
    /// moves it.
    pub next_fire_at: String,
    /// Attempts in a row that did not finish in time; drives the one-time "not producing a
    /// result" notice and the LATE note of the report that finally arrives.
    pub unfinished_attempts: i64,
}

impl Automation {
    /// The automation's custom-role target as the listing surfaces show it, with the branch and
    /// folder only when recorded. `None` for an automation that wakes the Assistant.
    pub(crate) fn role_target(&self) -> Option<String> {
        let role = self.role.as_deref()?;
        let mut out = format!("addressed to custom role \"{role}\"");
        if let Some(identifier) = &self.identifier {
            let _ = write!(out, " (branch \"{identifier}\")");
        }
        if let Some(workspace) = &self.workspace {
            let _ = write!(out, " in {workspace}");
        }
        Some(out)
    }
}

/// The custom role an automation is addressed to (none wakes the Assistant, as before).
pub(crate) struct AutomationTarget {
    pub role: String,
    pub identifier: Option<String>,
    pub workspace: Option<String>,
}

/// An automation's trigger: one tool plus the arguments it receives.
///
/// The tool is named exactly as a `custom` call names it, or as a built-in is named, and must be
/// one the armer's own entitlement reaches — a script its record names, or a tool its own set
/// holds; one tool per automation — no chains. Arguments are stored as the tool's declared
/// parameters, checked against its own schema when the automation is armed.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct Trigger {
    pub tool: String,
    /// Defaulted so a row written without the key still decodes; the product always stores it.
    #[serde(default)]
    pub args: serde_json::Map<String, serde_json::Value>,
    /// Whether [`Self::tool`] names a built-in tool rather than a shared-folder script, settled when
    /// the automation was armed. Recorded because the two namespaces overlap: a script that has
    /// since been deleted must report itself broken rather than quietly become the built-in of the
    /// same name. Defaulted so every row written before the bit was recorded keeps firing exactly as
    /// it did — a script was the only thing a trigger could name then.
    #[serde(default)]
    pub builtin: bool,
    /// The custom role whose record entitled the check, or `None` when the account's own Assistant
    /// armed it. Recorded so the fire-time check rebuilds the very set the arming check built: a
    /// role's grants are narrower than the owner's Assistant set, and the check fires with the
    /// owner's identity. Defaulted so an older row is entitled as the account's Assistant.
    #[serde(default)]
    pub entitled_by_role: Option<String>,
}

impl Trigger {
    fn encode(&self) -> String {
        serde_json::to_string(self).expect("a trigger is always serializable")
    }

    /// The trigger as the assistant sees it — the tool's name and its arguments as compact
    /// JSON, nothing but the name when it has none.
    fn render(&self) -> String {
        if self.args.is_empty() {
            return self.tool.clone();
        }
        let args = serde_json::to_string(&self.args)
            .expect("a trigger's arguments are always serializable");
        format!("{} {args}", self.tool)
    }
}

/// The `trigger` column's content for one automation: the check that was stored there, or a
/// value that cannot be read as one. A stored check that cannot be read is a check that cannot
/// run — it wakes the assistant with the reason and takes the automation with it, rather than
/// quietly becoming a plain automation that keeps firing with its check dropped.
#[derive(Debug, Clone)]
pub(crate) enum StoredTrigger {
    /// The decoded check: the tool to run and the arguments it receives.
    Tool(Trigger),
    /// A value in the column that is not a stored check.
    Unreadable,
}

/// What the notice and the `<user-automations>` summary show in place of a stored check that
/// cannot be read.
const UNREADABLE_TRIGGER: &str = "(unreadable stored check)";

impl StoredTrigger {
    /// Decode a stored `trigger` column value. Only this module writes the column, so a value
    /// that does not decode is not a state the product produces — it reads as
    /// [`Self::Unreadable`] all the same, because the fire path's rule is about what can be read.
    fn decode(raw: &str) -> Self {
        match serde_json::from_str(raw) {
            Ok(trigger) => Self::Tool(trigger),
            Err(_) => Self::Unreadable,
        }
    }

    /// How a stored trigger is shown to the assistant — the confirmation when it is armed, the
    /// `list_automations` line and the `<user-automations>` summary: the tool's name followed by
    /// its arguments, nothing but the name when it has none, and a marker when there is nothing
    /// readable to show.
    pub(crate) fn render(&self) -> String {
        match self {
            Self::Tool(trigger) => trigger.render(),
            Self::Unreadable => UNREADABLE_TRIGGER.to_string(),
        }
    }

    /// The check's tool name alone — the automation card's headline — or the marker.
    pub(crate) fn name(&self) -> &str {
        match self {
            Self::Tool(trigger) => &trigger.tool,
            Self::Unreadable => UNREADABLE_TRIGGER,
        }
    }
}

fn automation_from_row(row: &db::Row) -> Result<Automation, ::turso::Error> {
    Ok(Automation {
        id: row.get(COL_AUTOMATION_ID)?,
        session_id: row.get(COL_AUTOMATION_SESSION_ID)?,
        user_name: row.get(COL_AUTOMATION_USER_NAME)?,
        kind: row.get(COL_AUTOMATION_KIND)?,
        text: row.get(COL_AUTOMATION_TEXT)?,
        trigger: stored_trigger(row)?,
        role: row.get(COL_AUTOMATION_ROLE)?,
        identifier: row.get(COL_AUTOMATION_IDENTIFIER)?,
        workspace: row.get(COL_AUTOMATION_WORKSPACE)?,
        interval_seconds: row.get(COL_AUTOMATION_INTERVAL_SECONDS)?,
        next_fire_at: row.get(COL_AUTOMATION_NEXT_FIRE_AT)?,
        unfinished_attempts: row.get(COL_AUTOMATION_UNFINISHED_ATTEMPTS)?,
    })
}

/// Read a row's `trigger` column: `None` when it is NULL, otherwise the stored check. Only text
/// can be the stored check this product writes, so anything else reads as
/// [`StoredTrigger::Unreadable`] — which must not fail the sweep or leave the automation firing
/// with its check dropped.
fn stored_trigger(row: &db::Row) -> Result<Option<StoredTrigger>, ::turso::Error> {
    match row.get_value(COL_AUTOMATION_TRIGGER)? {
        db::Value::Null => Ok(None),
        db::Value::Text(raw) => Ok(Some(StoredTrigger::decode(&raw))),
        _ => Ok(Some(StoredTrigger::Unreadable)),
    }
}

/// Maximum number of active automations allowed per session.
const MAX_ACTIVE_AUTOMATIONS: i64 = 50;

/// Upper bound on an automation's whole stored trigger, in characters. Keeps an over-large
/// trigger from bloating the notification envelope or the `<user-automations>` summary.
const MAX_AUTOMATION_TRIGGER_CHARS: usize = 2000;

/// Upper bound on a periodic interval (~292 years): keeps the total swept advance within a
/// representable [`DateTime`] range, so the O(1) periodic skip saturates instead of overflowing.
/// Also rejects absurd intervals as caller errors at creation.
const MAX_PERIOD_SECS: i64 = i64::MAX / 1_000_000_000;

/// The sweep's tick: how long the loop waits between passes. The first tick after start is also
/// the overdue scan.
const SWEEP_TICK: Duration = Duration::from_secs(1);

/// A firing later than its scheduled time by more than this is MISSED, and its notice says so:
/// 30 sweep ticks. One tick can overrun (its due batch is fired one automation at a time, each
/// with a durable write), so a firing past the bound did not come from a routine tick.
#[expect(clippy::cast_possible_wrap)] // 30 ticks fit i64 by many orders
const MISSED_FIRING_TOLERANCE: ChronoDuration =
    ChronoDuration::seconds(30 * SWEEP_TICK.as_secs() as i64);

/// Cool-down before an occurrence whose attempt did not finish in time is tried again: short
/// enough that a starved machine gets the check back quickly, long enough that retries cannot
/// pile up into a burst.
const RETRY_COOLDOWN_SECS: i64 = 60;

/// Consecutive attempts that did not finish in time before the assistant is told — once — that
/// the check is not producing a result.
const UNFINISHED_NOTICE_ATTEMPTS: i64 = 3;

/// Whether a firing at `now` was MISSED — the scheduled time had already passed by more than
/// [`MISSED_FIRING_TOLERANCE`] when it fired. `scheduled` is the time the firing belongs to: the
/// value as it stood before the state advance.
///
/// Fail-soft: a scheduled time that cannot be read as a time is not a missed firing, and neither
/// is one still in the future — a firing error would leave a due automation re-firing every tick.
fn is_missed_firing(now: &str, scheduled: &str) -> bool {
    let (Ok(now), Ok(scheduled)) = (
        db::parse_utc_timestamp(now),
        db::parse_utc_timestamp(scheduled),
    ) else {
        return false;
    };
    now.signed_duration_since(scheduled) > MISSED_FIRING_TOLERANCE
}

/// How the firing a notice belongs to was timed, as the notice says it.
enum Timing {
    /// On time: the occurrence fired when it was scheduled to.
    Due,
    /// Fired long after the automation was due — the product was not running then.
    Missed,
    /// Earlier attempts at this occurrence did not finish and the report that finally arrived
    /// is late for it.
    Late,
}

/// The opening line of the notices that carry the automation's own text: what the automation is
/// and how its firing was timed. Exactly one timing statement, so a report that arrives after
/// retries is announced as late instead of stacking a second lateness note. Every timing names
/// the occurrence's own due moment, which no retry moves.
fn automation_line(automation: &Automation, timing: &Timing) -> String {
    let asset = match timing {
        Timing::Due => "automation_due.md",
        Timing::Missed => "automation_missed.md",
        Timing::Late => "automation_late.md",
    };
    crate::prompt::substitute(
        &crate::prompt::load_prompt(asset),
        &[
            ("{{text}}", &automation.text),
            ("{{fire_at}}", &automation.next_fire_at),
        ],
    )
}

/// The timing a notice states. Only a report can be late: a report that settles
/// an occurrence whose earlier attempts did not finish says so instead of the
/// missed-firing note, and a broken check's notice reads as it always has.
fn trigger_timing(automation: &Automation, missed: bool, reported: bool) -> Timing {
    if reported && automation.unfinished_attempts > 0 {
        Timing::Late
    } else if missed {
        Timing::Missed
    } else {
        Timing::Due
    }
}

/// Format an RFC3339 timestamp for display as `"{local} local time ({utc} UTC)"`.
pub(crate) fn format_fire_time(timestamp: &str) -> Result<String> {
    let dt = DateTime::parse_from_rfc3339(timestamp)?;
    let local = dt
        .with_timezone(&chrono::Local)
        .format("%Y-%m-%d %H:%M:%S %Z");
    let utc = dt.with_timezone(&chrono::Utc).format("%Y-%m-%d %H:%M:%S");
    Ok(format!("{local} local time ({utc} UTC)"))
}

/// Validate an automation's optional custom-role target before it is stored: only the
/// administrator may address an automation to a custom role, the role must exist, the branch
/// identifier and folder must resolve to what will be stored, and a role-addressed automation's
/// text is the launch message — so it must not be empty and cannot carry a check. Returns the
/// role, branch identifier and folder address to store.
async fn validate_automation_target(
    user_name: &str,
    text: &str,
    target: Option<AutomationTarget>,
    has_trigger: bool,
) -> Result<(Option<String>, Option<String>, Option<String>)> {
    let Some(target) = target else {
        return Ok((None, None, None));
    };
    anyhow::ensure!(
        crate::users::is_admin_name(user_name),
        "usage: only the administrator may address an automation to a custom role"
    );
    anyhow::ensure!(
        crate::custom_role::get(&target.role).await?.is_some(),
        "no custom role named '{}'",
        target.role
    );
    let identifier = target
        .identifier
        .map(|id| id.trim().to_string())
        .filter(|id| !id.is_empty());
    if let Some(id) = &identifier {
        crate::custom_role::validate_identifier(id)?;
    }
    let workspace = match target
        .workspace
        .map(|w| w.trim().to_string())
        .filter(|w| !w.is_empty())
    {
        None => None,
        Some(raw) => Some(
            crate::launch::launch_workspace(Some(raw.as_str()))
                .await?
                .name,
        ),
    };
    anyhow::ensure!(
        !has_trigger,
        "usage: a role-addressed automation's text IS the role's launch message, so its \
         check cannot be combined with a role target"
    );
    anyhow::ensure!(
        !text.trim().is_empty(),
        "usage: a role-addressed automation's text is the role's launch message, so it must not be empty"
    );
    Ok((Some(target.role), identifier, workspace))
}

/// The session an automation call actually acts on: a custom-role caller's automations
/// live on the owner's Assistant session, the caller's own id otherwise.
/// A custom role runs at the owner's strength, and a plain automation it arms is still an owner
/// automation delivered to the assistant — so `add`/`list`/`remove` resolve the owner's assistant
/// session for such a caller, never the role's own branch (which would hold an automation it
/// could never see or cancel).
#[must_use]
pub(crate) fn owner_automation_session(agent_id: &str, user_name: &str) -> String {
    if crate::address::AgentAddress::parse(agent_id).is_some_and(|address| address.is_custom_role())
    {
        crate::address::AgentAddress::assistant(user_name.to_owned()).id()
    } else {
        agent_id.to_string()
    }
}

/// Create a new automation for a session.
///
/// Exactly one of `fire_at` (one-shot) or `interval_seconds` (periodic) must be provided.
/// One-shot fire times are normalized to RFC3339 UTC and must be in the future; periodic
/// intervals must be at least 5 seconds. At most [`MAX_ACTIVE_AUTOMATIONS`] active automations
/// may exist per session.
///
/// `target` addresses the automation to a custom role instead of the Assistant: only the
/// administrator may do that, the role must exist, and the automation carries no trigger — its
/// text IS the role's launch message.
pub(crate) async fn add_automation(
    session_id: &str,
    user_name: &str,
    text: &str,
    fire_at: Option<&str>,
    interval_seconds: Option<u64>,
    trigger: Option<Trigger>,
    target: Option<AutomationTarget>,
) -> Result<Automation> {
    // A role-addressed automation the owner's own Assistant never sees belongs on the
    // assistant's session: a custom role may hold the automation tools, but a plain automation
    // it arms is still an owner automation.
    let session_id = owner_automation_session(session_id, user_name);

    // Validate the target before touching the DB: a broken target must never be
    // armed. A role-addressed automation's text is the launch message, so a trigger
    // can never ride along and the text must be non-empty.
    let (role, identifier, workspace) =
        validate_automation_target(user_name, text, target, trigger.is_some()).await?;

    // Validate an optional trigger before touching the DB: the whole stored
    // trigger — the tool's name together with its arguments — is bounded.
    let encoded_trigger = trigger.as_ref().map(Trigger::encode);
    if let Some(encoded) = &encoded_trigger {
        anyhow::ensure!(
            encoded.chars().count() <= MAX_AUTOMATION_TRIGGER_CHARS,
            "Automation trigger too long: the stored trigger — the tool name plus its arguments as JSON — is limited to {MAX_AUTOMATION_TRIGGER_CHARS} characters; shorten the arguments"
        );
    }

    let normalized_fire_at = fire_at
        .map(|f| {
            db::parse_utc_timestamp(f)
                .map(|dt| dt.to_rfc3339())
                .with_context(|| format!("Invalid RFC3339/ISO-8601 fire time: {f} — pass a UTC timestamp like 2026-08-28T10:30:00Z"))
        })
        .transpose()?;

    let (kind, interval_secs, next_fire_at) = match (&normalized_fire_at, interval_seconds) {
        (Some(fire), None) => {
            anyhow::ensure!(
                db::parse_utc_timestamp(fire)? > db::parse_utc_timestamp(&db::now())?,
                "Cannot set an automation for a time in the past: pass a future RFC3339/ISO-8601 UTC time (convert the user's local time to UTC)"
            );
            ("one-shot", None, fire.clone())
        }
        (None, Some(interval)) => {
            anyhow::ensure!(
                interval >= 5,
                "Period must be at least 5 seconds: raise `interval_seconds`"
            );
            let interval_secs = i64::try_from(interval)
                .ok()
                .filter(|v| *v <= MAX_PERIOD_SECS)
                .with_context(|| "Period must be at most 292 years")?;
            // Periodic: first fire one interval from now (no immediate fire, no backlog
            // payout). An absurd interval saturates to a far-future time rather than panicking
            // on a DateTime overflow.
            let start = db::parse_utc_timestamp(&db::now())?;
            let next = start
                .checked_add_signed(ChronoDuration::seconds(interval_secs))
                .unwrap_or(DateTime::<chrono::Utc>::MAX_UTC);
            ("periodic", Some(interval_secs), next.to_rfc3339())
        }
        _ => anyhow::bail!(
            "Exactly one of fire_at or interval_seconds must be provided: pass `fire_at` for a one-shot automation or `interval_seconds` for a periodic one, never both"
        ),
    };

    let rows = store()
        .conn
        .query(
            "SELECT COUNT(*) FROM automations WHERE session_id = ?1 AND status = 'active'",
            db::params![session_id.as_str()],
        )
        .await?;
    let count: i64 = rows.first().map(|r| r.get(0)).transpose()?.unwrap_or(0);
    anyhow::ensure!(
        count < MAX_ACTIVE_AUTOMATIONS,
        "Automation limit reached (maximum {MAX_ACTIVE_AUTOMATIONS} active automations): remove one with `remove_automation` before adding another"
    );

    let id = crate::generate_id();
    let created_at = db::now();
    store()
        .conn
        .execute(
            "INSERT INTO automations \
             (id, session_id, user_name, kind, text, fire_at, interval_seconds, next_fire_at, status, created_at, trigger, role, identifier, workspace) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 'active', ?9, ?10, ?11, ?12, ?13)",
            db::params![
                id.clone(),
                session_id.as_str(),
                user_name,
                kind,
                text,
                normalized_fire_at.clone(),
                interval_secs,
                next_fire_at.clone(),
                created_at.clone(),
                encoded_trigger.clone(),
                role.clone(),
                identifier.clone(),
                workspace.clone(),
            ],
        )
        .await?;

    Ok(Automation {
        id,
        session_id,
        user_name: user_name.to_string(),
        kind: kind.to_string(),
        text: text.to_string(),
        trigger: trigger.map(StoredTrigger::Tool),
        role,
        identifier,
        workspace,
        interval_seconds: interval_secs,
        next_fire_at,
        unfinished_attempts: 0,
    })
}

pub(crate) async fn list_automations(session_id: &str) -> Result<Vec<Automation>> {
    let sql = format!(
        "SELECT {AUTOMATION_COLUMNS} FROM automations \
         WHERE session_id = ?1 AND status = 'active' \
         ORDER BY next_fire_at ASC"
    );
    let rows = store().conn.query(&sql, db::params![session_id]).await?;
    Ok(rows
        .iter()
        .map(automation_from_row)
        .collect::<Result<_, _>>()?)
}

/// List the active automations for a user across all their sessions, ordered by next fire time
/// — the user-wide view backing the Assistant's system-prompt automation snapshot.
pub(crate) async fn list_user_automations(user_name: &str) -> Result<Vec<Automation>> {
    let sql = format!(
        "SELECT {AUTOMATION_COLUMNS} FROM automations \
         WHERE user_name = ?1 AND status = 'active' \
         ORDER BY next_fire_at ASC"
    );
    let rows = store().conn.query(&sql, db::params![user_name]).await?;
    Ok(rows
        .iter()
        .map(automation_from_row)
        .collect::<Result<_, _>>()?)
}

/// Every active automation of every owner, ordered by owner name, then next fire time, then id
/// — the read backing the automations page. The id settles ties, so rows sharing an owner and a
/// fire time keep the same order from read to read.
pub(crate) async fn list_all_active_automations() -> Result<Vec<Automation>> {
    let sql = format!(
        "SELECT {AUTOMATION_COLUMNS} FROM automations \
         WHERE status = 'active' \
         ORDER BY user_name ASC, next_fire_at ASC, id ASC"
    );
    let rows = store().conn.query(&sql, db::params![]).await?;
    Ok(rows
        .iter()
        .map(automation_from_row)
        .collect::<Result<_, _>>()?)
}

pub(crate) async fn remove_automation(session_id: &str, id: &str) -> Result<Option<Automation>> {
    let sql = format!(
        "SELECT {AUTOMATION_COLUMNS} FROM automations \
         WHERE id = ?1 AND session_id = ?2 AND status = 'active'"
    );
    let rows = store()
        .conn
        .query(&sql, db::params![id, session_id])
        .await?;
    let Some(row) = rows.first() else {
        return Ok(None);
    };
    let automation = automation_from_row(row)?;
    // The SELECT and the UPDATE are separate statements, so a concurrent second removal can
    // pass the SELECT too and report it twice; the UPDATE is idempotent, so the duplicate report
    // is not a wrong outcome.
    store()
        .conn
        .execute(
            "UPDATE automations SET status = 'removed' WHERE id = ?1 AND session_id = ?2",
            db::params![id, session_id],
        )
        .await?;
    Ok(Some(automation))
}

/// Mark every ACTIVE automation addressed to `role_name` as `'removed'`; returns the number
/// changed.
#[expect(clippy::cast_possible_truncation)] // u64 row count fits usize on all supported targets
pub(crate) async fn delete_automations_for_role(role_name: &str) -> Result<usize> {
    let changed = store()
        .conn
        .execute(
            "UPDATE automations SET status = 'removed' WHERE role = ?1 AND status = 'active'",
            db::params![role_name],
        )
        .await?;
    Ok(changed as usize)
}

/// Soft-delete an automation regardless of its status (idempotent). Unlike
/// [`remove_automation`] this has no `status = 'active'` gate, so it also deletes an
/// already-fired one-shot. Used whenever a check is broken — a run that failed and one that
/// could not run alike, never one that merely ran past its time limit.
async fn delete_automation_after_run(automation: &Automation) -> Result<()> {
    store()
        .conn
        .execute(
            "UPDATE automations SET status = 'removed' WHERE id = ?1 AND session_id = ?2",
            db::params![automation.id.as_str(), automation.session_id.as_str()],
        )
        .await?;
    Ok(())
}

/// The due automations at `now`, ordered by next fire time: every occurrence that is due and
/// whose retry cool-down, if it is waiting for one, has passed. A waiting automation is not due
/// before its `retry_at`, and no other automation's wait holds it back.
///
/// The read and each automation's later state advance are separate statements, so a second sweep
/// overlapping this one can fire the same automation twice; a triggered automation's attempt slot
/// ([`claim_attempt_slot`]) makes a repeated firing of the same occurrence a no-op.
async fn due_automations(now: &str) -> Result<Vec<Automation>> {
    let sql = format!(
        "SELECT {AUTOMATION_COLUMNS} FROM automations \
         WHERE status = 'active' AND next_fire_at <= ?1 \
         AND (retry_at IS NULL OR retry_at <= ?1) \
         ORDER BY next_fire_at ASC"
    );
    let rows = store().conn.query(&sql, db::params![now]).await?;
    Ok(rows
        .iter()
        .map(automation_from_row)
        .collect::<Result<_, _>>()?)
}

/// Route a due automation into the Assistant's own session and settle it.
///
/// A role-addressed automation wakes that custom role instead; the Assistant wakes otherwise — a
/// triggered automation takes its attempt slot and runs its custom tool (see
/// [`fire_trigger_automation`]); a plain one delivers its text as the notice. The notice is a
/// user-role message into the calling assistant's own session (`automation.session_id`, resolved
/// directly — never re-derived from the id, which would double-escape colliding user names). A
/// plain or role-addressed one-shot is terminalized (`status='fired'`) and a periodic one advances
/// `next_fire_at` past every missed whole period.
async fn fire_automation(automation: &Automation) -> Result<()> {
    if automation.role.is_some() {
        return fire_custom_role_automation(automation).await;
    }
    // Judged at the firing instant — the scheduled time before the firing moves anything —
    // never when the notice is composed: a slow check, or a notice delivered late although the
    // firing was on time, is not a missed firing.
    let missed = is_missed_firing(&db::now(), &automation.next_fire_at);
    match &automation.trigger {
        Some(trigger) => {
            fire_trigger_automation(automation, trigger, missed);
            Ok(())
        }
        None => fire_plain_automation(automation, missed).await,
    }
}

/// Wake the custom role an automation is addressed to, with the automation's text as the launch
/// message. A role that has since been deleted removes the automation and tells the owner through
/// his Assistant: a broken automation must never keep firing. A store failure is not a verdict
/// about the role — the automation stays armed and the next sweep retries.
///
/// Any other launch failure of a ONE-SHOT automation is terminal: it is removed and the owner is
/// told why. A PERIODIC automation instead advances its state like a completed fire and stays
/// armed, so a transient failure loses no automation and retries at its next scheduled time.
async fn fire_custom_role_automation(automation: &Automation) -> Result<()> {
    let role = automation.role.as_deref().unwrap_or_default();
    let (reason, removed) = if crate::custom_role::get(role).await?.is_none() {
        ("the custom role no longer exists".to_string(), true)
    } else {
        // The launch runs in the folder the automation was armed for; one that no longer
        // resolves is a launch failure like any other. A frozen workspace and a held folder are
        // typed refusals, handled below as a wait rather than a failure.
        let launched = match crate::launch::launch_workspace(automation.workspace.as_deref()).await
        {
            Ok(workspace) => {
                crate::launch::custom_role(
                    role,
                    &automation.text,
                    automation.identifier.as_deref(),
                    &workspace,
                    None,
                    crate::launch::BusyFolder::Refuse,
                    None,
                    crate::agent::message_router::AnsweredFor::Nobody,
                    // An automation always delivers: only the command line can ask for none.
                    false,
                )
                .await
            }
            Err(e) => Err(e),
        };
        match launched {
            Ok(_) => {
                // The launch is already persisted durably before it is routed (see
                // `launch::custom_role`), so the state advance runs after, as on the plain path.
                advance_automation_state(automation, &db::now()).await?;
                return Ok(());
            }
            Err(e) if crate::launch::waits_for_later(&e) => {
                // A freeze or another writer's hold: no caller to refuse, so the fire waits and the
                // next sweep retries — a one-shot automation stays armed. Expected on every sweep
                // while the condition lasts, so it is not an info line.
                tracing::debug!(
                    automation = %automation.id,
                    role = %role,
                    "Automation's workspace is paused or its folder held — waiting for the next sweep"
                );
                return Ok(());
            }
            Err(e) if crate::db::is_store_error(&e) => {
                // A store failure says nothing about the role: leave the automation armed and let
                // the next sweep retry, instead of disarming a working one on a transient error.
                tracing::warn!(
                    automation = %automation.id,
                    role = %role,
                    error = %e,
                    "Store failure launching a custom-role automation — automation left armed"
                );
                return Err(e);
            }
            Err(e) => {
                tracing::warn!(
                    automation = %automation.id,
                    role = %role,
                    error = %e,
                    "Failed to launch a custom role automation"
                );
                if automation.kind == "one-shot" {
                    (e.to_string(), true)
                } else {
                    // A periodic automation must survive a transient launch failure: advance
                    // its state like a completed fire so it retries at its next scheduled time
                    // instead of every sweep tick.
                    advance_automation_state(automation, &db::now()).await?;
                    (e.to_string(), false)
                }
            }
        }
    };
    if removed {
        delete_automation_after_run(automation).await?;
    }
    let workspace_line = match &automation.workspace {
        Some(workspace) => format!(" in {workspace}"),
        None => String::new(),
    };
    let outcome = if removed {
        "The automation was removed."
    } else {
        "The automation stays armed and will fire again at its next scheduled time."
    };
    let content = crate::prompt::substitute(
        &crate::prompt::load_prompt("automation_role_notification.md"),
        &[
            ("{{text}}", &automation.text),
            ("{{role}}", role),
            ("{{workspace_line}}", &workspace_line),
            ("{{reason}}", &reason),
            ("{{outcome}}", outcome),
        ],
    );
    deliver_automation_notification(automation, content).await;
    Ok(())
}

/// Deliver a plain (untriggered) automation notice and advance its state. The durable envelope
/// is persisted BEFORE advancing state (see [`deliver_automation_notification`]): a crash between
/// the two replays the notice at boot and leaves the automation due, so it is never lost.
async fn fire_plain_automation(automation: &Automation, missed: bool) -> Result<()> {
    let now = db::now();
    let content = crate::prompt::substitute(
        &crate::prompt::load_prompt("automation_notification.md"),
        &[(
            "{{automation_line}}",
            &automation_line(automation, &trigger_timing(automation, missed, false)),
        )],
    );
    deliver_automation_notification(automation, content).await;
    advance_automation_state(automation, &now).await?;
    Ok(())
}

/// Deliver an automation's notice into the calling assistant's session, logging a lost durable
/// copy against the automation it came from.
///
/// Delivery is sourced from the stored raw user and session id, so the notice targets the right
/// personal session regardless of agent-ID escaping.
async fn deliver_automation_notification(automation: &Automation, content: String) {
    if let Err(e) = crate::agent::message_router::deliver_assistant_notice(
        &automation.session_id,
        &automation.user_name,
        content,
    )
    .await
    {
        tracing::warn!(
            automation = %automation.id,
            error = %e,
            "Failed to persist automation delivery — routing best-effort"
        );
    }
}

/// Advance an automation's stored state past `now`: one-shot → `status='fired'`; periodic →
/// `next_fire_at` past every missed whole period, so a schedule that waited out retries resumes
/// on its own grid instead of replaying them. The retry state goes with it: the attempt that got
/// here completed. Both writes take an active row only, so an automation removed while its check
/// ran stays removed.
async fn advance_automation_state(automation: &Automation, now: &str) -> Result<()> {
    if automation.kind == "one-shot" {
        store()
            .conn
            .execute(
                "UPDATE automations SET status = 'fired', retry_at = NULL, unfinished_attempts = 0 \
                 WHERE id = ?1 AND status = 'active'",
                db::params![automation.id.as_str()],
            )
            .await?;
    } else {
        let next = next_periodic_fire(
            now,
            &automation.next_fire_at,
            periodic_interval(automation)?,
        )?;
        store()
            .conn
            .execute(
                "UPDATE automations SET next_fire_at = ?1, retry_at = NULL, unfinished_attempts = 0 \
                 WHERE id = ?2 AND status = 'active'",
                db::params![next, automation.id.as_str()],
            )
            .await?;
    }
    Ok(())
}

/// The interval a periodic automation advances by, refusing a stored row with no valid one.
fn periodic_interval(automation: &Automation) -> Result<i64> {
    let interval = automation.interval_seconds.unwrap_or(0);
    anyhow::ensure!(
        interval > 0,
        "Periodic automation {} has no valid interval",
        automation.id
    );
    Ok(interval)
}

/// Automations whose check is running in this process, keyed by id — the guard keeping one
/// attempt at a time.
static ATTEMPTS_IN_FLIGHT: LazyLock<std::sync::Mutex<HashSet<String>>> =
    LazyLock::new(|| std::sync::Mutex::new(HashSet::new()));

/// Take the automation's one in-process attempt slot. `None` while a previous attempt is still
/// running; the returned slot frees it on drop, including when a spawned task is dropped
/// unpolled, because the slot is taken before the spawn. Nothing here is durable: a restarted
/// process has no attempt in flight, so the automation is simply due again.
fn claim_attempt_slot(automation_id: &str) -> Option<AttemptSlot> {
    let inserted = ATTEMPTS_IN_FLIGHT
        .lock()
        .unwrap_poison()
        .insert(automation_id.to_string());
    inserted.then(|| AttemptSlot(automation_id.to_string()))
}

fn attempt_in_flight(automation_id: &str) -> bool {
    ATTEMPTS_IN_FLIGHT
        .lock()
        .unwrap_poison()
        .contains(automation_id)
}

struct AttemptSlot(String);

impl Drop for AttemptSlot {
    fn drop(&mut self) {
        ATTEMPTS_IN_FLIGHT.lock().unwrap_poison().remove(&self.0);
    }
}

/// Fire a triggered automation: take its attempt slot and spawn a detached task that runs the
/// stored check and settles the attempt.
///
/// The slot is taken before the spawn, so however slow the check is — and whether or not the task
/// is ever polled — the sweep cannot start a second attempt for the same automation. The rest of
/// the sweep is unaffected: a waiting automation holds back nothing but itself.
///
/// `missed` is the firing's lateness, decided before the check starts: how long the check itself
/// takes is not lateness.
fn fire_trigger_automation(automation: &Automation, trigger: &StoredTrigger, missed: bool) {
    let Some(slot) = claim_attempt_slot(&automation.id) else {
        return;
    };
    tokio::spawn(run_automation_trigger_task(
        slot,
        automation.clone(),
        trigger.clone(),
        missed,
    ));
}

/// What one trigger evaluation produced, as the notification and the automation's state see it.
///
/// This is where the one rule about a failing check lives, and every path that reaches a verdict
/// forms it here: **only [`Self::Broken`] takes an automation with it, and only a fact about the
/// check itself may produce it** — its name, its entitlement, its stored arguments, or the exit
/// status of its own program. Everything a check merely *ran into* — a runtime not up, a store that
/// could not be read, a tool reporting its own failure, a stop that is not its own verdict — is
/// [`Self::Unfinished`]: retried and marked, never deleted.
enum TriggerOutcome {
    /// The check ran and reported nothing at all — the automation stays armed, nothing is
    /// delivered.
    Silent,
    /// A program the check ran: its own outcome.
    Ran(ProgramOutcome),
    /// A tool the check named: the text it answered with.
    Answered(String),
    /// The check can never work again: the reason the assistant is shown, and the automation is
    /// removed.
    Broken(String),
    /// The check could not produce a result now: nothing is delivered, the occurrence stays
    /// pending, and the third attempt in a row says once that the check is not producing a result.
    Unfinished,
}

impl TriggerOutcome {
    /// The wake decision over one finished run of `tool`: only a clean run that reported nothing
    /// stays silent. Everything else wakes the assistant — except a run the machine stopped, which
    /// is not a verdict about the check.
    fn from_run(tool: &str, outcome: ProgramOutcome) -> Self {
        // A stop is the machine's own word, never the check's: the ceiling, the memory watchdog and
        // a process that would not start all say the run did not happen, so the check is retried
        // rather than deleted (see [`crate::tools::shell::ProgramOutcome::stopped`]).
        if outcome.stopped() {
            return Self::unfinished(tool, outcome.stop_reason());
        }
        if outcome.success && !outcome.has_output {
            Self::Silent
        } else {
            Self::Ran(outcome)
        }
    }

    /// A check that could not produce a result *now*, with the reason logged against the tool that
    /// names it. The verdict itself is [`Self::Unfinished`] by definition; this exists so the
    /// reason has one place to go instead of each branch logging its own.
    fn unfinished(tool: &str, reason: &str) -> Self {
        tracing::debug!(trigger = tool, reason, "Automation check deferred");
        Self::Unfinished
    }
}

/// The tool a trigger names: a shared-folder script through the `custom` dispatcher, or a built-in
/// tool from the crate's registry.
enum TriggerTool {
    /// A script, already resolved against the caller's availability and declared arguments.
    Script(crate::tools::custom::ResolvedCall),
    /// A registry tool, built under the grants of whoever armed the check.
    Builtin(Box<dyn crate::Tool>),
}

/// What a check armed by one role may reach: that role's own scripts and built-in tools, built once
/// so the arm-time and fire-time checks are the very same set. Both facts are read in [`Self::of`]
/// from the one account the check is armed for, so the script reach and the built-in set cannot
/// disagree, and no call can be entitled under a different account's grants.
///
/// [`Self::of`] answers `Ok(None)` when a recorded role's record has gone: it entitles nothing, and
/// falling back to the account's wider grants would hand the check a tool nobody checked.
pub(crate) struct Entitlement {
    /// A custom role's declared tools; `None` for the account's own Assistant.
    role_tools: Option<Vec<String>>,
    /// The account's admin flag and grant list — which of the gated built-in tools it holds, and the
    /// scripts it may reach. The default (a guest with nothing granted) for a custom role, whose
    /// record is its whole set.
    account: AccountTools,
}

impl Entitlement {
    /// Read the entitlement of a check armed by `role` for `user`: a recorded role's own record, or
    /// the account's admin flag and grant list. A failed read is an error, never a narrower set.
    pub(crate) async fn of(user: &str, role: Option<&str>) -> Result<Option<Self>> {
        let Some(role) = role else {
            return Ok(Some(Self {
                role_tools: None,
                account: AccountTools::of_checked(user).await?,
            }));
        };
        let Some(record) = crate::custom_role::get(role).await? else {
            return Ok(None);
        };
        Ok(Some(Self {
            role_tools: Some(record.tools),
            account: AccountTools::default(),
        }))
    }

    /// What this entitlement reaches in the admin's shared folder — the question asked before the
    /// folder is read, so a refusal cannot reveal what the folder holds.
    pub(crate) fn scripts(&self) -> ScriptGrant {
        if let Some(held) = &self.role_tools {
            return ScriptGrant::Role(crate::tools::grants::scripts_of(held));
        }
        ScriptGrant::Account(self.account.clone())
    }

    /// The built-in tools this entitlement holds, built exactly as that role's own turn builds them,
    /// so entitlement and the tool that fires are one construction.
    pub(crate) fn tools(&self) -> Vec<Box<dyn crate::Tool>> {
        crate::Role::check_tools(&self.account, self.role_tools.as_deref())
    }
}

/// Resolve a trigger's tool for `user`, dispatching on the bit settled when it was armed: a script
/// trigger is a script and nothing else — one that has since gone is refused, never quietly
/// answered by the built-in of the same name — and a built-in is a built-in.
///
/// Each kind reads only what it needs — a built-in never asks the folder, a script never builds the
/// built-in set — and the folder is read once, here, so a read that failed is the check's own
/// "could not run now" rather than an empty folder. A script is resolved under the entitlement's own
/// rule, exactly as a `custom` call is; a built-in is looked up in the set that entitled the check
/// when it was armed ([`Trigger::entitled_by_role`]), built by the same construction, so the variant
/// that runs is the variant that was checked, with the arguments the arming path accepted.
async fn resolve_trigger_tool(
    user: &str,
    trigger: &Trigger,
) -> Result<TriggerTool, TriggerOutcome> {
    let tool = trigger.tool.as_str();
    // A store that could not be asked says nothing about the check: it waits, rather than being
    // deleted for a read that failed once.
    let unresolvable = |error: anyhow::Error| {
        TriggerOutcome::unfinished(tool, &format!("the check could not be resolved: {error}"))
    };
    let Some(entitlement) = Entitlement::of(user, trigger.entitled_by_role.as_deref())
        .await
        .map_err(unresolvable)?
    else {
        // The recorded role's record is gone: it entitles nothing, and the check can never run
        // again.
        return Err(no_longer_available(tool));
    };
    if !trigger.builtin {
        let listings = match crate::tools::custom::list_tool_listings().await {
            Ok(listings) => listings,
            Err(error) => {
                return Err(TriggerOutcome::unfinished(
                    tool,
                    &format!("the shared folder could not be read: {error}"),
                ));
            }
        };
        let grant = entitlement.scripts();
        return grant
            .resolve_in(&listings, tool, &trigger.args, true)
            .map(TriggerTool::Script)
            .map_err(|refusal| broken(tool, refusal));
    }
    let found = entitlement
        .tools()
        .into_iter()
        .find(|held| held.name() == tool);
    let held = found.is_some();
    match found.filter(|held| held.is_advertised()) {
        Some(held) => {
            // The arguments the arming path accepted are the ones stored: a release that changed a
            // tool's parameters leaves a call that can never run, which is the same fact about the
            // check a script's changed arguments are — not a run that failed.
            crate::tools::automations::refuse_unusable_arguments(
                held.as_ref(),
                &serde_json::Value::Object(trigger.args.clone()),
                "a stored check's arguments are fixed when it is armed",
            )
            .map_err(|error| arguments_no_longer_fit(tool, &error))?;
            Ok(TriggerTool::Builtin(held))
        }
        None => Err(builtin_refusal(tool, held)),
    }
}

/// Why a built-in a check names cannot run: whether the armer's own set still holds it.
///
/// A tool the set holds but this machine cannot serve right now — a runtime being installed, a
/// daemon that is down — is waited for: only the owner can tell that from one that will never come
/// back, and the third attempt in a row tells them once. A name the set no longer holds — a
/// withdrawn grant, or a tool this build does not carry — can never work again.
fn builtin_refusal(tool: &str, held: bool) -> TriggerOutcome {
    if held {
        TriggerOutcome::unfinished(tool, "the tool is not available on this machine right now")
    } else {
        no_longer_available(tool)
    }
}

/// A script refusal as the broken check it is: the script has gone, its header became unusable, or
/// its declared arguments changed under the stored call.
fn broken(tool: &str, refusal: CallRefusal) -> TriggerOutcome {
    match refusal {
        CallRefusal::Arguments(error) => arguments_no_longer_fit(tool, &error),
        CallRefusal::Unavailable { .. } | CallRefusal::Builtin { .. } => no_longer_available(tool),
        CallRefusal::Name { .. } | CallRefusal::NotUsable { .. } => {
            TriggerOutcome::Broken(format!("the tool \"{tool}\" is no longer usable"))
        }
    }
}

/// The reason a check can no longer reach the tool it names: a withdrawn grant, a custom role whose
/// record is gone, or a tool this build no longer carries. One fact, one sentence, for a script and
/// a built-in alike.
fn no_longer_available(tool: &str) -> TriggerOutcome {
    TriggerOutcome::Broken(format!("the tool \"{tool}\" is no longer available to you"))
}

/// The reason a stored check can never run again: the tool's declared interface changed under the
/// call that was armed. One fact for both namespaces, so a script and a built-in answer alike.
fn arguments_no_longer_fit(tool: &str, error: &anyhow::Error) -> TriggerOutcome {
    TriggerOutcome::Broken(format!(
        "the stored arguments no longer fit \"{tool}\" — {error}"
    ))
}

/// Run one trigger: resolve the named tool for the automation's owner — the same availability
/// rule, folder lookup and argument contract a normal `custom` call applies, with arguments the
/// tool does not declare refused rather than ignored, or a built-in tool by name — then run it in
/// the owner's personal workspace, a script hearing that owner as its caller.
///
/// A built-in tool has no program behind it: its answer is what it reported, and an empty answer is
/// the silent case. A tool that reported a failure is not a broken check — the failure is the tool's
/// own (a provider that is down, a machine with no desktop, a runtime mid-install).
async fn run_trigger(ws: &Workspace, user: &str, trigger: &Trigger) -> TriggerOutcome {
    let tool = trigger.tool.as_str();
    let target = match resolve_trigger_tool(user, trigger).await {
        Ok(target) => target,
        // Resolution forms the verdict itself: what it could not settle is already `Broken` or
        // `Unfinished`.
        Err(verdict) => return verdict,
    };

    // A background check has no agent turn behind it, so the acting user is scoped here for the
    // tools that read it — the same identity an agent's own call would carry — and a script is told
    // the account that owns the automation, which is the only caller fact a trigger has.
    let identity = crate::tools::custom::Identity::of_account(user);
    crate::agent::CURRENT_TOOL_USER_NAME
        .scope(user.to_string(), async {
            match target {
                // The call was resolved above: the script runs as it was resolved, never
                // re-resolved from the folder.
                TriggerTool::Script(call) => {
                    match crate::tools::custom::run_resolved(ws, &call, &identity).await {
                        Ok(outcome) => TriggerOutcome::from_run(tool, outcome),
                        // The script could not be started at all — the managed runtime is missing
                        // or the process would not spawn. Neither is a verdict about the check.
                        Err(error) => TriggerOutcome::unfinished(tool, &error.to_string()),
                    }
                }
                TriggerTool::Builtin(builtin) => {
                    match builtin
                        .execute(ws, serde_json::Value::Object(trigger.args.clone()))
                        .await
                    {
                        Ok(answer) if answer.trim().is_empty() => TriggerOutcome::Silent,
                        Ok(answer) => TriggerOutcome::Answered(answer),
                        Err(error) => TriggerOutcome::unfinished(tool, &error.to_string()),
                    }
                }
            }
        })
        .await
}

/// Run a triggered automation's stored check in the owner's personal workspace and settle the
/// attempt (see [`settle_trigger_attempt`]). The slot is held until this task finishes.
async fn run_automation_trigger_task(
    _slot: AttemptSlot,
    automation: Automation,
    trigger: StoredTrigger,
    missed: bool,
) {
    let outcome = match &trigger {
        StoredTrigger::Tool(check) => {
            let ws = crate::users::personal_workspace_struct(&automation.user_name);
            run_trigger(&ws, &automation.user_name, check).await
        }
        // A stored check that cannot be read can never run: nothing is run, the reason goes to the
        // assistant with the automation, and the row is removed rather than retried forever.
        StoredTrigger::Unreadable => {
            TriggerOutcome::Broken("the stored check cannot be read".to_string())
        }
    };

    if let Err(e) = settle_trigger_attempt(&automation, &trigger, outcome, missed).await {
        // The occurrence is untouched: its due time stands and no cool-down was set, so the
        // next sweep runs the check again.
        tracing::warn!(automation = %automation.id, error = %e, "Failed to settle an automation check");
    }
}

/// Settle one finished attempt against its automation: what a check produced is delivered, a broken
/// check is delivered with its reason and the automation soft-deleted, and one that could not run is
/// left pending. This match is the only place an automation is removed, so
/// [`TriggerOutcome::Broken`] is the only way to lose one.
async fn settle_trigger_attempt(
    automation: &Automation,
    trigger: &StoredTrigger,
    outcome: TriggerOutcome,
    missed: bool,
) -> Result<()> {
    match &outcome {
        TriggerOutcome::Unfinished => return defer_trigger_attempt(automation, trigger).await,
        TriggerOutcome::Silent
        | TriggerOutcome::Answered(_)
        | TriggerOutcome::Ran(ProgramOutcome { success: true, .. }) => {}
        TriggerOutcome::Ran(_) | TriggerOutcome::Broken(_) => {
            // Track whether the delete actually committed — the notification must not claim a
            // deletion that didn't happen.
            let deletion = delete_automation_after_run(automation).await;
            if let Some(content) =
                trigger_notification(automation, trigger, &outcome, Some(&deletion), missed)
            {
                deliver_automation_notification(automation, content).await;
            }
            // A deletion that did not commit leaves the automation due, so the broken check would
            // notify on every sweep. Advancing bounds it to one more firing per occurrence.
            if deletion.is_err() {
                advance_automation_state(automation, &db::now()).await?;
            }
            return Ok(());
        }
    }
    // Delivered before the state advance, so a crash in between replays the report rather than
    // losing it.
    if let Some(content) = trigger_notification(automation, trigger, &outcome, None, missed) {
        deliver_automation_notification(automation, content).await;
    }
    advance_automation_state(automation, &db::now()).await
}

/// Keep the occurrence pending after an attempt that did not finish in time: nothing is
/// delivered, the check is retried after the cool-down, and the third attempt in a row says once
/// that the check is not producing a result.
///
/// `next_fire_at` is left alone — it is the occurrence's own due moment, which a late report is
/// announced with — so the wait lives in `retry_at`. The write is guarded on the occurrence the
/// attempt ran for, so a concurrent reschedule is never overwritten.
async fn defer_trigger_attempt(automation: &Automation, trigger: &StoredTrigger) -> Result<()> {
    let attempt = automation.unfinished_attempts + 1;
    let retry_at = (db::parse_utc_timestamp(&db::now())?
        + ChronoDuration::seconds(RETRY_COOLDOWN_SECS))
    .to_rfc3339();
    let changed = store()
        .conn
        .execute(
            "UPDATE automations SET retry_at = ?1, unfinished_attempts = ?2 \
             WHERE id = ?3 AND session_id = ?4 AND status = 'active' AND next_fire_at = ?5",
            db::params![
                retry_at,
                attempt,
                automation.id.as_str(),
                automation.session_id.as_str(),
                automation.next_fire_at.as_str(),
            ],
        )
        .await?;
    if changed == 0 {
        return Ok(());
    }
    // The counter is what makes the notice one-time, so it is written before the notice goes
    // out: a crash in the gap loses one notice rather than repeating it.
    if attempt == UNFINISHED_NOTICE_ATTEMPTS {
        let content = crate::prompt::substitute(
            &crate::prompt::load_prompt("automation_trigger_unfinished.md"),
            &[
                ("{{text}}", &automation.text),
                ("{{trigger}}", &trigger.render()),
            ],
        );
        deliver_automation_notification(automation, content).await;
    }
    Ok(())
}

/// Decide the delivery for a finished trigger evaluation: `None` stays silent (the check reported
/// nothing, or did not finish in time); `Some` is the rendered `<automation-notification>` with the
/// automation's text, the trigger, the status line, the deletion note and the check's output.
/// `deletion` carries the result of [`delete_automation_after_run`], `None` when none was
/// attempted; `missed` is the firing's lateness.
fn trigger_notification(
    automation: &Automation,
    trigger: &StoredTrigger,
    outcome: &TriggerOutcome,
    deletion: Option<&Result<()>>,
    missed: bool,
) -> Option<String> {
    let (status, output) = match outcome {
        TriggerOutcome::Silent | TriggerOutcome::Unfinished => return None,
        TriggerOutcome::Ran(outcome) => {
            let status = if outcome.success {
                format!("The check exited successfully ({}).", outcome.detail)
            } else {
                format!("The check FAILED ({}).", outcome.detail)
            };
            let shown = if !outcome.output.is_empty() {
                crate::util::truncate_sandwich(
                    &outcome.output,
                    crate::util::TOOL_OUTPUT_BUDGET_BYTES,
                    "check output",
                )
            } else if outcome.has_output {
                // Escape-only output: reported, so it woke the assistant, but nothing readable
                // survives the ANSI strip — the notice must not call that "no output".
                "(output was not printable)".to_string()
            } else {
                "(no output)".to_string()
            };
            (status, format!("\n\n{shown}"))
        }
        TriggerOutcome::Broken(reason) => {
            (format!("The check could not run: {reason}."), String::new())
        }
        // A built-in tool has no program to exit: it reports in words, and the notice says so
        // rather than inventing a status the tool never gave.
        TriggerOutcome::Answered(answer) => (
            "The check reported:".to_string(),
            format!(
                "\n\n{}",
                crate::util::truncate_sandwich(
                    answer,
                    crate::util::TOOL_OUTPUT_BUDGET_BYTES,
                    "check output",
                )
            ),
        ),
    };
    let deletion_line = match deletion {
        None => String::new(),
        Some(Ok(())) => crate::prompt::load_prompt("automation_trigger_deletion.md"),
        Some(Err(_)) => crate::prompt::load_prompt("automation_trigger_deletion_failed.md"),
    };
    // Only a delivered result can be late for its occurrence — a broken check's notice reads
    // as it always has.
    let reported = matches!(outcome, TriggerOutcome::Answered(_))
        || matches!(outcome, TriggerOutcome::Ran(run) if run.success);
    let timing = trigger_timing(automation, missed, reported);
    Some(crate::prompt::substitute(
        &crate::prompt::load_prompt("automation_trigger_notification.md"),
        &[
            ("{{automation_line}}", &automation_line(automation, &timing)),
            ("{{trigger}}", &trigger.render()),
            ("{{trigger_status}}", &status),
            ("{{trigger_deletion}}", &deletion_line),
            ("{{trigger_output}}", &output),
        ],
    ))
}

/// Compute the next fire time for a periodic automation: advance `next_fire` past
/// `now` by whole periods (O(1), saturating on overflow). Never loops over
/// downtime and never panics on an absurd interval.
fn next_periodic_fire(now: &str, next_fire: &str, interval_secs: i64) -> Result<String> {
    let now_dt = db::parse_utc_timestamp(now)?;
    let next = db::parse_utc_timestamp(next_fire)?;
    let elapsed = now_dt.signed_duration_since(next).num_seconds();
    let to_skip = elapsed.div_euclid(interval_secs).saturating_add(1);
    // Cap the single advance (interval × skipped periods) so it stays within a
    // representable DateTime range and cannot overflow/panic the sweep.
    let add_secs = interval_secs.saturating_mul(to_skip).min(MAX_PERIOD_SECS);
    let next = next
        .checked_add_signed(ChronoDuration::seconds(add_secs))
        .unwrap_or(DateTime::<chrono::Utc>::MAX_UTC);
    Ok(next.to_rfc3339())
}

/// The automations a sweep pass may start, up to `batch_limit`: those due and not
/// already running here. A running check is skipped before the batch is cut, so
/// a long check never takes a slot from a waiting automation; the automation's own slot
/// ([`claim_attempt_slot`]) stays the authority on never starting twice.
fn startable(due: Vec<Automation>, batch_limit: usize) -> Vec<Automation> {
    due.into_iter()
        .filter(|automation| !attempt_in_flight(&automation.id))
        .take(batch_limit)
        .collect()
}

/// Fire up to `batch_limit` due automations, continuing past individual failures so
/// one bad automation cannot block the rest of the sweep.
async fn run_automation_sweep(batch_limit: usize) -> Result<()> {
    let due = startable(due_automations(&db::now()).await?, batch_limit);
    let mut fired = 0usize;
    let mut failed = 0usize;
    for automation in due {
        match fire_automation(&automation).await {
            Ok(()) => fired += 1,
            Err(e) => {
                failed += 1;
                tracing::warn!(automation = %automation.id, error = %e, "Failed to fire automation");
            }
        }
    }
    if fired > 0 || failed > 0 {
        tracing::debug!(fired, failed, "automation sweep complete");
    }
    Ok(())
}

/// Cancellable automation-sweep loop: sleep, then fire due automations on each tick.
/// The first tick acts as the boot-time overdue scan.
pub async fn run_automation_sweep_loop() {
    loop {
        if !crate::shutdown::sleep_or_shutdown_or_drain(SWEEP_TICK).await {
            break;
        }
        if let Err(e) = run_automation_sweep(50).await {
            tracing::warn!(error = %e, "automation sweep failed");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::test::ProbeFile;

    /// A firing is MISSED only when it lands well past its scheduled time: a
    /// routine tick's own delay never counts, and a scheduled time that cannot
    /// be read is not a miss either — that would fail the firing of an automation
    /// that stays due, re-firing it every tick.
    #[test]
    fn missed_firing_needs_a_firing_far_past_its_scheduled_time() {
        let scheduled = "2026-09-04T12:00:00+00:00";
        assert!(!is_missed_firing("2026-09-04T12:00:00+00:00", scheduled));
        assert!(!is_missed_firing("2026-09-04T12:00:05+00:00", scheduled));
        assert!(!is_missed_firing("2026-09-04T12:00:30+00:00", scheduled));
        assert!(
            is_missed_firing("2026-09-04T12:01:00+00:00", scheduled),
            "a firing a minute late is past the tolerance"
        );
        assert!(
            is_missed_firing("2026-09-04T23:00:00+00:00", scheduled),
            "an overnight gap must be reported as missed"
        );
        assert!(!is_missed_firing("2026-09-04T12:00:00+00:00", "not-a-time"));
        assert!(!is_missed_firing("2026-09-04T11:00:00+00:00", scheduled));
    }

    /// The opening line is what the notice says about its own timing: today's
    /// wording when the firing happened on time, the missed statement with the
    /// scheduled time when it fired late, and the late statement — one of the
    /// two, never both — naming the occurrence when a retried check finally reported.
    #[test]
    fn automation_line_states_exactly_one_timing() {
        let automation = trigger_automation();
        assert_eq!(
            automation_line(&automation, &Timing::Due),
            "Your automation \"check the thing\" is due now \
             (scheduled for 2026-09-04T12:00:00+00:00)."
        );
        let missed = automation_line(&automation, &Timing::Missed);
        assert!(missed.contains("was MISSED"), "got: {missed}");
        assert!(
            missed.contains("2026-09-04T12:00:00+00:00"),
            "the scheduled time must be named: {missed}"
        );
        assert!(
            missed.contains("Tell the user"),
            "the assistant must be told to pass it on: {missed}"
        );
        assert!(
            !missed.contains("due now"),
            "a missed firing must not read as current: {missed}"
        );

        let due_at = "2026-09-04T12:00:00+00:00";
        let late = automation_line(&automation, &Timing::Late);
        assert!(late.contains("LATE"), "got: {late}");
        assert!(
            late.contains(due_at),
            "the moment it was due for must be named: {late}"
        );
        assert!(
            !late.contains("MISSED") && !late.contains("due now"),
            "a late report is one statement, not a stack of lateness: {late}"
        );
    }

    /// The sweep's one-step advance: 25s past a 10s-periodic fire lands on the
    /// next whole period (not per-period looping, so long downtime costs one
    /// step), and an interval near `i64::MAX` saturates to a far-future fire time
    /// instead of panicking the sweep on a `DateTime` add.
    #[test]
    fn next_periodic_fire_advances_in_one_step_and_saturates_absurd_interval() {
        let out = next_periodic_fire("2026-08-28T00:00:25Z", "2026-08-28T00:00:00Z", 10).unwrap();
        assert_eq!(out, "2026-08-28T00:00:30+00:00");

        let out =
            next_periodic_fire("2026-08-28T00:00:00Z", "2026-08-28T00:00:00Z", i64::MAX).unwrap();
        let parsed = db::parse_utc_timestamp(&out).unwrap();
        assert!(
            parsed > db::parse_utc_timestamp("2026-08-28T00:00:00Z").unwrap(),
            "advance must move past now, got {out}"
        );
    }

    #[tokio::test]
    async fn add_automation_rejects_past_one_shot() {
        let err = add_automation(
            "session-a",
            "alice",
            "remind me",
            Some("2020-01-01T00:00:00Z"),
            None,
            None,
            None,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("past"), "got: {err}");
    }

    /// The periodic interval is bounded at both ends: below the floor is refused,
    /// and so is one no `DateTime` can add.
    #[tokio::test]
    async fn add_automation_bounds_the_periodic_interval() {
        let err = add_automation("session-a", "alice", "remind me", None, Some(4), None, None)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("at least 5 seconds"), "got: {err}");

        let err = add_automation(
            "session-a",
            "alice",
            "remind me",
            None,
            Some(u64::MAX),
            None,
            None,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("at most 292 years"), "got: {err}");
    }

    #[tokio::test]
    async fn add_automation_requires_exactly_one_of_fire_at_or_interval() {
        // Neither provided.
        let err = add_automation("session-a", "alice", "remind me", None, None, None, None)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("Exactly one"), "got: {err}");

        // Both provided.
        let err = add_automation(
            "session-a",
            "alice",
            "remind me",
            Some("2099-01-01T00:00:00Z"),
            Some(60),
            None,
            None,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("Exactly one"), "got: {err}");
    }

    #[tokio::test]
    async fn add_automation_enforces_active_cap() {
        crate::util::test::init_test_stores().await;
        let session = "cap-session";
        for i in 0..MAX_ACTIVE_AUTOMATIONS {
            let fire = format!("2099-01-01T00:00:{i:02}Z");
            add_automation(
                session,
                "alice",
                &format!("automation {i}"),
                Some(&fire),
                None,
                None,
                None,
            )
            .await
            .unwrap();
        }
        let err = add_automation(
            session,
            "alice",
            "one too many",
            Some("2099-01-01T00:01:00Z"),
            None,
            None,
            None,
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string()
                .contains(&format!("maximum {MAX_ACTIVE_AUTOMATIONS}")),
            "got: {err}"
        );
    }

    /// A trigger's args, as the map `json!` builds for them.
    fn args_of(value: &serde_json::Value) -> serde_json::Map<String, serde_json::Value> {
        value.as_object().cloned().unwrap_or_default()
    }

    /// The stored trigger — the tool's name together with its arguments — is
    /// bounded as a whole, so a short-name/over-long-args trigger and a
    /// long-name/empty-args one are both refused.
    #[tokio::test]
    async fn add_automation_rejects_overlong_trigger() {
        crate::util::test::init_test_stores().await;
        let overlong = |trigger: Trigger| async move {
            add_automation(
                "session-a",
                "alice",
                "remind me",
                Some("2099-01-01T00:00:00Z"),
                None,
                Some(trigger),
                None,
            )
            .await
            .unwrap_err()
            .to_string()
        };

        let err = overlong(Trigger {
            tool: "weather".to_string(),
            args: args_of(
                &serde_json::json!({ "city": "x".repeat(MAX_AUTOMATION_TRIGGER_CHARS + 1) }),
            ),
            builtin: false,
            entitled_by_role: None,
        })
        .await;
        assert!(err.contains("too long"), "got: {err}");

        // The name counts too: these arguments alone are far inside the bound.
        let err = overlong(Trigger {
            tool: "x".repeat(MAX_AUTOMATION_TRIGGER_CHARS),
            args: args_of(&serde_json::json!({ "city": "Minsk" })),
            builtin: false,
            entitled_by_role: None,
        })
        .await;
        assert!(err.contains("too long"), "got: {err}");
    }

    fn weather_trigger() -> Trigger {
        let mut args = serde_json::Map::new();
        args.insert("city".to_string(), serde_json::json!("Minsk"));
        Trigger {
            tool: "weather".to_string(),
            args,
            builtin: false,
            entitled_by_role: None,
        }
    }

    fn trigger_automation() -> Automation {
        Automation {
            id: "automation-trigger".to_string(),
            session_id: "assistant:alice".to_string(),
            user_name: "alice".to_string(),
            kind: "periodic".to_string(),
            text: "check the thing".to_string(),
            trigger: Some(StoredTrigger::Tool(weather_trigger())),
            role: None,
            identifier: None,
            workspace: None,
            interval_seconds: Some(60),
            next_fire_at: "2026-09-04T12:00:00+00:00".to_string(),
            unfinished_attempts: 0,
        }
    }

    /// A finished run as the wake decision and the notice see it: `output` is
    /// what survives the ANSI strip, `has_output` what the raw streams emitted.
    fn ran(success: bool, detail: &str, output: &str, has_output: bool) -> ProgramOutcome {
        ProgramOutcome {
            success,
            detail: detail.to_string(),
            output: output.to_string(),
            has_output,
            stop: None,
        }
    }

    /// The retry rule is applied where the verdict is formed, not in each branch that reaches it: a
    /// built-in that reports its own failure and a run the machine stopped are both *not* verdicts
    /// about the check, so the automation survives them. Only a check's own exit status or a name
    /// it no longer has takes it with it.
    #[tokio::test]
    async fn a_check_that_failed_to_run_is_retried_rather_than_deleted() {
        crate::util::test::init_management_test_stores().await;
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let ws = crate::workspace::test_ws(tmp.path());

        // A built-in reporting its own failure — a file that is not there — says nothing about
        // whether the check works.
        let trigger = Trigger {
            tool: "read".to_string(),
            args: serde_json::Map::from_iter([(
                "path".to_string(),
                serde_json::json!("definitely-not-here.txt"),
            )]),
            builtin: true,
            entitled_by_role: None,
        };
        assert!(
            matches!(
                run_trigger(&ws, crate::users::ADMIN_USER_NAME, &trigger).await,
                TriggerOutcome::Unfinished
            ),
            "a built-in's own failure must not delete the automation"
        );

        // Every stop is the machine's word, never the check's — the ceiling, the memory watchdog,
        // and a process that would not start.
        for stop in [
            crate::tools::shell::Stop::Timeout,
            crate::tools::shell::Stop::Spawn,
            crate::tools::shell::Stop::Memory,
        ] {
            let stopped = ProgramOutcome {
                stop: Some(stop),
                ..ran(false, "stopped", "", false)
            };
            assert!(
                matches!(
                    TriggerOutcome::from_run("check", stopped),
                    TriggerOutcome::Unfinished
                ),
                "{stop:?} is not a verdict about the check"
            );
        }

        // A check's own non-zero exit is its verdict, and still wakes the owner and removes it.
        assert!(matches!(
            TriggerOutcome::from_run("check", ran(false, "exit status 2", "boom", true)),
            TriggerOutcome::Ran(_)
        ));
    }

    /// A trigger may name a built-in tool: it resolves through the registry, fires with its own
    /// arguments, and its answer is what the check reported — never a fabricated program status for
    /// a tool that ran no program.
    #[tokio::test]
    async fn a_registry_tool_runs_as_a_trigger_and_answers_in_words() {
        crate::util::test::init_management_test_stores().await;
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let ws = crate::workspace::test_ws(tmp.path());
        let trigger = Trigger {
            tool: "sleep".to_string(),
            args: serde_json::Map::new(),
            builtin: true,
            entitled_by_role: None,
        };

        let outcome = run_trigger(&ws, crate::users::ADMIN_USER_NAME, &trigger).await;
        let TriggerOutcome::Answered(answer) = &outcome else {
            panic!("a built-in tool must answer rather than report a run");
        };
        assert!(answer.contains("Zzz"), "got: {answer}");

        // The notice says what happened: the tool reported, and no exit status is invented.
        let content = trigger_notification(
            &trigger_automation(),
            &StoredTrigger::Tool(trigger),
            &outcome,
            None,
            false,
        )
        .expect("an answer must be delivered");
        assert!(content.contains("The check reported:"), "got: {content}");
        assert!(content.contains("Zzz"), "got: {content}");
        assert!(!content.contains("exit status"), "got: {content}");
    }

    /// A built-in trigger is entitled at fire time as well: a check whose owner no longer holds the
    /// tool is refused rather than run.
    #[tokio::test]
    async fn a_builtin_the_owner_does_not_hold_is_refused_at_fire_time() {
        crate::util::test::init_management_test_stores().await;
        seed_owner("automation_builtin_guest").await;
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let ws = crate::workspace::test_ws(tmp.path());

        // `say` is the admin Assistant's own voice: a guest's role never grants it.
        let trigger = Trigger {
            tool: "say".to_string(),
            args: serde_json::Map::new(),
            builtin: true,
            entitled_by_role: None,
        };
        match run_trigger(&ws, "automation_builtin_guest", &trigger).await {
            TriggerOutcome::Broken(reason) => assert!(
                reason.contains("no longer available to you"),
                "got: {reason}"
            ),
            _ => panic!("a tool the owner does not hold must not run"),
        }
    }

    /// A grant is read fresh at fire time, so a gated built-in the account has since lost is the
    /// same broken check as one it never held: the reason names the loss rather than a failed run,
    /// and the automation goes with it.
    #[tokio::test]
    async fn a_gated_builtin_a_guest_lost_is_a_broken_check() {
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let guest = "automation_lost_grant_guest";
        // A non-admin account: the owner holds every gated built-in unconditionally, so only a
        // guest's set depends on the grant list.
        let store = crate::users::store();
        store
            .add_user(guest)
            .await
            .expect("create the guest account");
        store
            .add_grant(guest, "image_gen")
            .await
            .expect("record the grant");

        let held = |tools: Vec<Box<dyn crate::Tool>>| -> bool {
            tools.iter().any(|tool| tool.name() == "image_gen")
        };
        assert!(
            held(
                Entitlement::of(guest, None)
                    .await
                    .expect("a readable store answers")
                    .expect("the account's own Assistant is an entitlement")
                    .tools()
            ),
            "a guest granted `image_gen` is entitled to it"
        );

        store
            .remove_grant(guest, "image_gen")
            .await
            .expect("revoke the grant");
        let trigger = Trigger {
            tool: "image_gen".to_string(),
            args: serde_json::Map::new(),
            builtin: true,
            entitled_by_role: None,
        };
        match resolve_trigger_tool(guest, &trigger).await {
            Err(TriggerOutcome::Broken(reason)) => assert!(
                reason.contains("no longer available to you"),
                "a lost grant is a broken check, got: {reason}"
            ),
            _ => panic!("a built-in the account no longer holds must not resolve"),
        }
        assert!(
            !held(
                Entitlement::of(guest, None)
                    .await
                    .expect("a readable store answers")
                    .expect("the account's own Assistant is an entitlement")
                    .tools()
            ),
            "a freshly read entitlement must no longer hold `image_gen`"
        );
    }

    /// The recorded bit is what keeps the two namespaces apart: a check armed as a script stays a
    /// script, so one that has gone reports itself broken instead of quietly firing the built-in of
    /// the same name. A script whose header became unusable is refused at arming time
    /// (`tools::automations::arming_refuses_a_broken_script_instead_of_the_builtin_of_the_same_name`).
    #[tokio::test]
    async fn a_gone_script_check_does_not_become_the_builtin_of_the_same_name() {
        crate::util::test::init_management_test_stores().await;
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let ws = crate::workspace::test_ws(tmp.path());
        let dir = crate::tools::custom::shared_dir();
        std::fs::create_dir_all(&dir).expect("create the shared folder");
        let script = |tool: &str| Trigger {
            tool: tool.to_string(),
            args: serde_json::Map::new(),
            builtin: false,
            entitled_by_role: None,
        };

        // `image_gen` is a built-in the admin's Assistant holds, and no script of that name exists:
        // the bit is the only thing keeping the gone script's trigger from reaching it. A script
        // whose header is unusable is a separate question, refused when it is armed (see
        // `tools::automations::arming_refuses_a_broken_script_instead_of_the_builtin_of_the_same_name`).
        match run_trigger(&ws, crate::users::ADMIN_USER_NAME, &script("image_gen")).await {
            TriggerOutcome::Broken(reason) => {
                assert!(reason.contains("no longer usable"), "got: {reason}");
            }
            _ => panic!("a deleted script must report itself broken, not fire the built-in"),
        }
    }

    /// A row written before the bit was recorded carries no such field, and a script was the only
    /// thing a trigger could name then: it decodes as a script, which is what keeps it firing as the
    /// script it named.
    #[test]
    fn a_stored_trigger_without_the_bit_is_a_script() {
        let stored: Trigger = serde_json::from_str(r#"{"tool":"weather","args":{}}"#)
            .expect("a row from before the bit was recorded decodes");
        assert!(!stored.builtin, "an older row names a script");
        let builtin: Trigger = serde_json::from_str(r#"{"tool":"sleep","args":{},"builtin":true}"#)
            .expect("a built-in row decodes");
        assert!(builtin.builtin);
    }

    /// A built-in's stored arguments are fixed when it is armed, and a release that changes the
    /// tool's parameters leaves a call that can never run: the same verdict a script's changed
    /// arguments get, not a run that failed and is retried for ever.
    #[tokio::test]
    async fn a_builtins_stored_arguments_that_no_longer_fit_are_a_broken_check() {
        crate::util::test::init_management_test_stores().await;
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let ws = crate::workspace::test_ws(tmp.path());
        let trigger = Trigger {
            tool: "read".to_string(),
            args: serde_json::Map::from_iter([(
                "no_such_field".to_string(),
                serde_json::json!("x"),
            )]),
            builtin: true,
            entitled_by_role: None,
        };

        match run_trigger(&ws, crate::users::ADMIN_USER_NAME, &trigger).await {
            TriggerOutcome::Broken(reason) => {
                assert!(reason.contains("no longer fit"), "got: {reason}");
                assert!(reason.contains("no_such_field"), "got: {reason}");
            }
            _ => panic!("arguments that cannot run are the check's verdict"),
        }
    }

    /// The set that entitled a trigger at arming is the set it fires under: a custom role's own
    /// narrower grants, never the owner's wider Assistant set — the check runs with the owner's
    /// identity, so a tool the role does not hold would run with privileges it never had.
    #[tokio::test]
    async fn a_custom_roles_trigger_is_fired_under_its_own_grants() {
        crate::util::test::init_management_test_stores().await;
        crate::custom_role::create(
            "firing_role",
            "Watch the machine.",
            &["read".to_string()],
            crate::custom_role::CustomRoleBehavior::OneOff,
        )
        .await
        .expect("create the role");
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let ws = crate::workspace::test_ws(tmp.path());

        // `say` is the admin Assistant's own voice and no custom role is ever offered it.
        let trigger = Trigger {
            tool: "say".to_string(),
            args: serde_json::Map::from_iter([(
                "text".to_string(),
                serde_json::json!("still here"),
            )]),
            builtin: true,
            entitled_by_role: Some("firing_role".to_string()),
        };
        match run_trigger(&ws, crate::users::ADMIN_USER_NAME, &trigger).await {
            TriggerOutcome::Broken(reason) => {
                assert!(
                    reason.contains("no longer available to you"),
                    "got: {reason}"
                );
            }
            _ => panic!("a tool the arming role does not hold must not run"),
        }

        // The account's own Assistant holds it, so the refusal above is the role's narrower record
        // and not the tool: the same check is entitled there, and the test says so without running
        // the voice aloud.
        let account = crate::automations::Entitlement::of(crate::users::ADMIN_USER_NAME, None)
            .await
            .expect("the account's entitlement can be read")
            .expect("an account always has a set")
            .tools();
        assert!(
            account.iter().any(|tool| tool.name() == "say"),
            "the owner's own Assistant holds the voice"
        );
    }

    /// A grant withdrawn from the role that armed the check is honoured at fire time: the check is
    /// refused rather than run under the owner's identity.
    #[tokio::test]
    async fn a_grant_withdrawn_from_the_arming_role_refuses_the_check() {
        crate::util::test::init_management_test_stores().await;
        crate::custom_role::create(
            "withdrawn_role",
            "Watch the machine.",
            &["read".to_string(), "sleep".to_string()],
            crate::custom_role::CustomRoleBehavior::OneOff,
        )
        .await
        .expect("create the role");
        crate::custom_role::update("withdrawn_role", None, Some(&["sleep".to_string()]), None)
            .await
            .expect("withdraw the grant");
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let ws = crate::workspace::test_ws(tmp.path());
        let trigger = Trigger {
            tool: "read".to_string(),
            args: serde_json::Map::from_iter([(
                "path".to_string(),
                serde_json::json!("README.md"),
            )]),
            builtin: true,
            entitled_by_role: Some("withdrawn_role".to_string()),
        };

        match run_trigger(&ws, crate::users::ADMIN_USER_NAME, &trigger).await {
            TriggerOutcome::Broken(reason) => {
                assert!(
                    reason.contains("no longer available to you"),
                    "got: {reason}"
                );
            }
            _ => panic!("a withdrawn grant must refuse the check"),
        }
    }

    /// A check whose tool cannot run *right now* is waited for, and only one that can never work
    /// again is broken: that distinction is what decides whether an automation survives a firing, so
    /// it is stated once and tested as the table it is.
    #[test]
    fn a_check_that_cannot_run_right_now_is_waited_for_not_deleted() {
        // The runtime is still being installed: the check waits, and the third attempt says once
        // that it is not producing a result.
        assert!(matches!(
            builtin_refusal("document", true),
            TriggerOutcome::Unfinished
        ));
        // The armer's set no longer holds it — a withdrawn grant, or a tool this build does not
        // carry: the check can never work again.
        let TriggerOutcome::Broken(reason) = builtin_refusal("document", false) else {
            panic!("a gone tool must not be retried");
        };
        assert!(
            reason.contains("no longer available to you"),
            "got: {reason}"
        );
    }

    /// One notice per outcome, and every notch of its wording: a clean run's success line with
    /// its output and today's due-now line, escape-only output reported as reported, a check that
    /// could not run with its reason and the deletion note, and a late firing announced as missed
    /// on every outcome a firing produces.
    #[test]
    fn trigger_notification_renders_each_outcome() {
        let automation = trigger_automation();
        let trigger = StoredTrigger::Tool(weather_trigger());

        let content = trigger_notification(
            &automation,
            &trigger,
            &TriggerOutcome::Ran(ran(true, "exit status 0", "all good", true)),
            None,
            false,
        )
        .unwrap();
        assert!(content.contains("<automation-notification>"));
        assert!(content.contains("check the thing"));
        assert!(content.contains("weather {\"city\":\"Minsk\"}"));
        assert!(content.contains("exited successfully (exit status 0)"));
        assert!(content.contains("all good"));
        assert!(
            !content.contains("DELETED"),
            "clean path must not report a deletion"
        );
        assert!(
            content.contains("is due now (scheduled for 2026-09-04T12:00:00+00:00)."),
            "a firing on time keeps today's wording: {content}"
        );

        // Output that strips away to nothing is still reported, so the notice must not label
        // it "no output".
        let content = trigger_notification(
            &automation,
            &trigger,
            &TriggerOutcome::Ran(ran(true, "exit status 0", "", true)),
            None,
            false,
        )
        .unwrap();
        assert!(content.contains("not printable"), "got: {content}");
        assert!(!content.contains("(no output)"), "got: {content}");

        // A built-in tool answers in words: the notice says the check reported, and the answer is
        // the body — no program ran, so no exit status is invented for it.
        let content = trigger_notification(
            &automation,
            &trigger,
            &TriggerOutcome::Answered("all quiet on the deploy".to_string()),
            None,
            false,
        )
        .unwrap();
        assert!(content.contains("The check reported:"), "got: {content}");
        assert!(
            content.contains("all quiet on the deploy"),
            "got: {content}"
        );
        assert!(!content.contains("exit status"), "got: {content}");
        assert!(!content.contains("DELETED"), "got: {content}");
        assert!(
            content.contains("is due now (scheduled for 2026-09-04T12:00:00+00:00)."),
            "an answer is a result like any other: {content}"
        );

        // An answer is a delivered result, so a report that finally arrives after retries is late
        // for its occurrence — one lateness statement, never two.
        let retried = Automation {
            unfinished_attempts: 3,
            ..trigger_automation()
        };
        let content = trigger_notification(
            &retried,
            &trigger,
            &TriggerOutcome::Answered("all quiet".to_string()),
            None,
            true,
        )
        .unwrap();
        assert!(content.contains("LATE"), "got: {content}");
        assert!(!content.contains("MISSED"), "got: {content}");

        let content = trigger_notification(
            &automation,
            &trigger,
            &TriggerOutcome::Broken("the tool \"weather\" is no longer usable".into()),
            Some(&Ok(())),
            false,
        )
        .unwrap();
        assert!(
            content.contains("no longer usable"),
            "the reason must reach the assistant: {content}"
        );
        assert!(content.contains("weather {\"city\":\"Minsk\"}"));
        assert!(content.contains("DELETED"), "got: {content}");
        assert!(
            !content.contains("FAILED"),
            "a check that never ran did not fail: {content}"
        );

        for outcome in [
            TriggerOutcome::Ran(ran(true, "exit status 0", "all good", true)),
            TriggerOutcome::Ran(ran(false, "exit status 2", "boom", true)),
            TriggerOutcome::Broken("the tool \"weather\" is no longer usable".to_string()),
        ] {
            let content =
                trigger_notification(&automation, &trigger, &outcome, None, true).unwrap();
            assert!(content.contains("was MISSED"), "got: {content}");
            assert!(
                content.contains("2026-09-04T12:00:00+00:00"),
                "got: {content}"
            );
            assert!(!content.contains("due now"), "got: {content}");
        }
    }

    /// The reversal the trigger exists for: only a clean run that reported nothing stays silent.
    #[test]
    fn wake_decision_reads_only_whether_the_run_reported_anything() {
        let silent = |outcome| matches!(outcome, TriggerOutcome::Silent);
        assert!(
            silent(TriggerOutcome::from_run(
                "check",
                ran(true, "exit status 0", "", false)
            )),
            "a clean run that said nothing must not wake"
        );
        // Any output wakes — including output that merely resembles a credential.
        assert!(!silent(TriggerOutcome::from_run(
            "check",
            ran(true, "exit status 0", "key: sk-live-1234", true)
        )));
        assert!(!silent(TriggerOutcome::from_run(
            "check",
            ran(true, "exit status 0", "", true)
        )));
        assert!(!silent(TriggerOutcome::from_run(
            "check",
            ran(false, "exit status 2", "", false)
        )));
    }

    /// A broken check's notice reads as it always has, even when it settles an occurrence that
    /// waited through retries: no lateness note. Only a delivered result can be late, and the
    /// moment it names is the occurrence's own scheduled time, never the retry instant.
    #[test]
    fn a_broken_check_after_retries_is_not_late_and_names_its_scheduled_time() {
        let automation = Automation {
            unfinished_attempts: 3,
            ..trigger_automation()
        };
        let trigger = StoredTrigger::Tool(weather_trigger());
        for outcome in [
            TriggerOutcome::Ran(ran(false, "exit status 2", "boom", true)),
            TriggerOutcome::Broken("the tool \"weather\" is no longer usable".to_string()),
        ] {
            let content =
                trigger_notification(&automation, &trigger, &outcome, Some(&Ok(())), true)
                    .expect("a broken check always notifies");
            assert!(!content.contains("LATE"), "got: {content}");
            assert!(
                content.contains("was MISSED — it was scheduled for 2026-09-04T12:00:00+00:00"),
                "the occurrence's own scheduled time must be named: {content}"
            );
        }
    }

    /// A failed check always wakes, empty output included, and the notice
    /// reports whether the automation was actually removed.
    #[test]
    fn trigger_notification_wakes_on_failure_and_reports_the_deletion_outcome() {
        let automation = trigger_automation();
        let trigger = StoredTrigger::Tool(weather_trigger());
        let outcome = TriggerOutcome::Ran(ran(false, "exit status 2", "", false));

        let deleted =
            trigger_notification(&automation, &trigger, &outcome, Some(&Ok(())), false).unwrap();
        assert!(deleted.contains("FAILED (exit status 2)"), "got: {deleted}");
        assert!(deleted.contains("(no output)"), "got: {deleted}");
        assert!(deleted.contains("DELETED"), "got: {deleted}");

        let failed = trigger_notification(
            &automation,
            &trigger,
            &outcome,
            Some(&Err(anyhow::anyhow!("db down"))),
            false,
        )
        .unwrap();
        assert!(failed.contains("FAILED"), "got: {failed}");
        assert!(failed.contains("delete"), "got: {failed}");
        assert!(
            !failed.contains("was DELETED"),
            "must not claim a successful deletion: {failed}"
        );
    }

    /// An automations row's status, for the fire-time assertions that a non-clean
    /// check took the automation out of service.
    async fn automation_status(id: &str) -> String {
        store()
            .conn
            .query(
                "SELECT status FROM automations WHERE id = ?1",
                db::params![id],
            )
            .await
            .unwrap()
            .first()
            .map(|r| r.get(0))
            .transpose()
            .unwrap()
            .expect("automation row must exist")
    }

    /// The moment the automation's retried occurrence may run, `None` when nothing
    /// is waiting — read straight from the row, as the sweep's own filter is.
    async fn automation_retry_at(id: &str) -> Option<String> {
        store()
            .conn
            .query(
                "SELECT retry_at FROM automations WHERE id = ?1",
                db::params![id],
            )
            .await
            .unwrap()
            .first()
            .map(|row| row.get::<Option<String>>(0))
            .transpose()
            .unwrap()
            .flatten()
    }

    /// The row as the next sweep would read it.
    async fn active_automation(session_id: &str, id: &str) -> Automation {
        list_automations(session_id)
            .await
            .unwrap()
            .into_iter()
            .find(|automation| automation.id == id)
            .expect("an active automation row")
    }

    async fn is_due(id: &str) -> bool {
        due_automations(&db::now())
            .await
            .unwrap()
            .iter()
            .any(|automation| automation.id == id)
    }

    fn seconds_from_now(timestamp: &str) -> i64 {
        db::parse_utc_timestamp(timestamp)
            .unwrap()
            .signed_duration_since(db::parse_utc_timestamp(&db::now()).unwrap())
            .num_seconds()
    }

    /// Make the automation's occurrence overdue, as a sweep's read would find it.
    async fn make_overdue(id: &str) {
        store()
            .conn
            .execute(
                "UPDATE automations SET next_fire_at = ?1 WHERE id = ?2",
                db::params!["2020-01-01T00:00:00+00:00", id],
            )
            .await
            .unwrap();
    }

    /// One attempt at a time, and a waiting automation holds back nothing but itself:
    /// an automation whose check is running has no second attempt, a deferred
    /// occurrence is not due before its cool-down, and every other automation keeps
    /// firing at its own due time meanwhile.
    #[tokio::test]
    async fn one_attempt_at_a_time_and_a_waiting_automation_waits_only_for_itself() {
        let session = "assistant:automation-one-attempt-it";
        let (waiting, _rx) = arm_trigger_automation(
            session,
            "automation-waiting",
            "no_such_automation_tool",
            serde_json::Map::new(),
        )
        .await;
        let neighbour = add_automation(
            session,
            "automation-neighbour",
            "the other check",
            None,
            Some(3600),
            Some(weather_trigger()),
            None,
        )
        .await
        .expect("arm a second triggered automation");
        make_overdue(&waiting.id).await;
        make_overdue(&neighbour.id).await;
        assert!(
            is_due(&waiting.id).await && is_due(&neighbour.id).await,
            "both occurrences are due"
        );

        // The attempt in flight holds the automation's only slot: a second one never
        // starts, however long the check runs.
        let slot =
            claim_attempt_slot(&waiting.id).expect("the attempt takes the automation's slot");
        assert!(
            claim_attempt_slot(&waiting.id).is_none(),
            "a second attempt of the same automation must not start"
        );
        drop(slot);

        let due = active_automation(session, &waiting.id).await;
        settle_trigger_attempt(
            &due,
            &StoredTrigger::Tool(weather_trigger()),
            TriggerOutcome::Unfinished,
            false,
        )
        .await
        .unwrap();
        let deferred = active_automation(session, &waiting.id).await;
        let retry_at = automation_retry_at(&waiting.id)
            .await
            .expect("a wait is recorded");
        let retry_in = seconds_from_now(&retry_at);
        assert!(
            (50..=70).contains(&retry_in),
            "the retry must be about a minute out, got {retry_in}s"
        );
        assert_eq!(
            deferred.next_fire_at, due.next_fire_at,
            "the wait never moves the occurrence's own due moment"
        );
        assert!(
            !is_due(&waiting.id).await,
            "a waiting automation is not due before its retry"
        );
        assert!(
            is_due(&neighbour.id).await,
            "a waiting automation must not hold back the others"
        );

        // Once the cool-down has passed the occurrence is due again — with no
        // state but the row's, so a restart in between changes nothing.
        store()
            .conn
            .execute(
                "UPDATE automations SET retry_at = ?1 WHERE id = ?2",
                db::params!["2020-01-01T00:00:00+00:00", waiting.id.as_str()],
            )
            .await
            .unwrap();
        assert!(
            is_due(&waiting.id).await,
            "the retry becomes due when its cool-down passes"
        );
        crate::agent::message_router::unregister_agent(session);
    }

    /// The whole chain, from a program the ceiling really stops to the notice
    /// the retry finally produces: the stop keeps the automation (nothing delivered,
    /// a retry about a minute out, the occurrence's own due moment intact) and
    /// the report of the later attempt arrives late, naming that moment.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_check_stopped_by_its_ceiling_keeps_the_automation_and_its_report_is_late() {
        let session = "assistant:automation-ceiling-it";
        let (automation, mut rx) = arm_trigger_automation(
            session,
            "automation-ceiling",
            "no_such_automation_tool",
            serde_json::Map::new(),
        )
        .await;
        let due_at = automation.next_fire_at.clone();
        let trigger = StoredTrigger::Tool(weather_trigger());
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let ws = crate::workspace::test_ws(tmp.path());

        let stopped = crate::tools::shell::run_program_outcome_within(
            ws.as_path(),
            std::path::Path::new("/bin/sh"),
            &["-c".to_string(), "echo started; sleep 30".to_string()],
            &[],
            // A fifth of a second against a thirty-second program: the ceiling is what stops the
            // run either way, and the assertion below only needs the run to still be alive when it
            // fires.
            Duration::from_millis(200),
        )
        .await;
        assert!(
            stopped.timed_out(),
            "the fifth-of-a-second ceiling must stop the run"
        );
        settle_trigger_attempt(
            &automation,
            &trigger,
            TriggerOutcome::from_run("check", stopped),
            false,
        )
        .await
        .unwrap();

        assert!(
            rx.try_recv().is_err(),
            "nothing is delivered for an attempt that did not finish"
        );
        // A restart between the two attempts keeps everything the report needs:
        // the wait lives in the row read back here, and a fresh process has no
        // attempt in flight.
        assert!(
            !attempt_in_flight(&automation.id),
            "a restarted process has no attempt in flight"
        );
        let waiting = active_automation(session, &automation.id).await;
        assert_eq!(
            automation_status(&automation.id).await,
            "active",
            "a one-shot whose check did not finish is not consumed"
        );
        assert_eq!(waiting.unfinished_attempts, 1);
        assert_eq!(waiting.next_fire_at, due_at);
        assert!(
            seconds_from_now(
                &automation_retry_at(&automation.id)
                    .await
                    .expect("a wait is recorded")
            ) > 0,
            "the occurrence is kept and its retry is scheduled"
        );

        // The retry reports: one notification, late, for the occurrence's own
        // due moment. A retried firing is past the missed-firing tolerance too,
        // so the two lateness statements must not stack.
        settle_trigger_attempt(
            &waiting,
            &trigger,
            TriggerOutcome::Ran(ran(true, "exit status 0", "found it", true)),
            true,
        )
        .await
        .unwrap();
        let job = rx.try_recv().expect("the late report must be delivered");
        assert!(job.content.contains("LATE"), "got: {}", job.content);
        assert!(
            !job.content.contains("MISSED"),
            "one lateness statement, not two: {}",
            job.content
        );
        assert!(
            job.content.contains(&due_at),
            "the moment it was due for must be named: {}",
            job.content
        );
        assert!(job.content.contains("found it"));
        crate::agent::message_router::unregister_agent(session);
    }

    /// A failed run is a broken check, not a check that did not finish: it
    /// removes the automation, says FAILED, and leaves nothing due to re-fire.
    #[tokio::test]
    async fn a_failed_check_removes_the_automation_and_never_refires() {
        let session = "assistant:automation-failed-it";
        let (automation, mut rx) = arm_trigger_automation(
            session,
            "automation-failed",
            "no_such_automation_tool",
            serde_json::Map::new(),
        )
        .await;
        make_overdue(&automation.id).await;
        let due = active_automation(session, &automation.id).await;

        settle_trigger_attempt(
            &due,
            &StoredTrigger::Tool(weather_trigger()),
            TriggerOutcome::Ran(ran(false, "exit status 2", "boom", true)),
            false,
        )
        .await
        .unwrap();

        let job = rx.try_recv().expect("a broken check must notify");
        assert!(
            job.content.contains("FAILED (exit status 2)"),
            "got: {}",
            job.content
        );
        assert!(job.content.contains("DELETED"), "got: {}", job.content);
        assert_eq!(automation_status(&automation.id).await, "removed");
        assert!(
            !is_due(&automation.id).await,
            "a broken check must never re-fire"
        );
        crate::agent::message_router::unregister_agent(session);
    }

    /// A check that answered is a delivered result, not a broken check: the answer reaches the
    /// assistant and the automation stays armed on its own schedule.
    #[tokio::test]
    async fn an_answered_check_delivers_its_answer_and_keeps_the_automation() {
        let session = "assistant:automation-answered-it";
        let mut automation =
            arm_periodic_trigger_automation(session, "automation-answered", 3600).await;
        let mut rx = crate::agent::message_router::register_agent(session);
        let trigger = StoredTrigger::Tool(Trigger {
            tool: "sleep".to_string(),
            args: serde_json::Map::new(),
            builtin: true,
            entitled_by_role: None,
        });
        make_overdue(&automation.id).await;
        automation = active_automation(session, &automation.id).await;

        settle_trigger_attempt(
            &automation,
            &trigger,
            TriggerOutcome::Answered("all quiet".to_string()),
            false,
        )
        .await
        .unwrap();

        let job = rx.try_recv().expect("an answer must be delivered");
        assert!(
            job.content.contains("The check reported:"),
            "got: {}",
            job.content
        );
        assert!(job.content.contains("all quiet"), "got: {}", job.content);
        assert!(
            !job.content.contains("DELETED"),
            "an answer is not a broken check: {}",
            job.content
        );
        assert_eq!(automation_status(&automation.id).await, "active");
        crate::agent::message_router::unregister_agent(session);
    }

    /// A sweep pass skips an automation whose check is already running before it cuts
    /// its batch, so a long check never takes a slot from a waiting automation; the
    /// automation's own slot stays the authority on not starting twice.
    #[test]
    fn a_running_check_does_not_take_a_sweep_slot() {
        let running = Automation {
            id: "automation-slot-running".to_string(),
            ..trigger_automation()
        };
        let waiting = Automation {
            id: "automation-slot-waiting".to_string(),
            ..trigger_automation()
        };
        let slot = claim_attempt_slot(&running.id).expect("the running check holds its slot");

        let picked = startable(vec![running.clone(), waiting.clone()], 1);
        assert_eq!(picked.len(), 1, "the batch keeps its full size");
        assert_eq!(
            picked[0].id, waiting.id,
            "the running check is skipped, not counted"
        );
        assert!(
            !attempt_in_flight(&waiting.id),
            "picking an automation takes no slot; its firing does"
        );
        drop(slot);
    }

    /// Three attempts in a row that did not finish wake the assistant once, with
    /// a notice that says the check is not producing a result — and the automation
    /// keeps being retried without repeating the notice until an attempt
    /// completes, which starts the count over.
    #[tokio::test]
    async fn three_unfinished_attempts_notify_once_and_the_automation_keeps_retrying() {
        let session = "assistant:automation-stuck-it";
        let trigger = StoredTrigger::Tool(weather_trigger());
        let mut automation =
            arm_periodic_trigger_automation(session, "automation-stuck", 3600).await;
        let mut rx = crate::agent::message_router::register_agent(session);

        for attempt in 1..=4 {
            settle_trigger_attempt(&automation, &trigger, TriggerOutcome::Unfinished, false)
                .await
                .unwrap();
            automation = active_automation(session, &automation.id).await;
            assert_eq!(automation.unfinished_attempts, attempt);
            if attempt == UNFINISHED_NOTICE_ATTEMPTS {
                let job = rx
                    .try_recv()
                    .expect("the third unfinished attempt must notify");
                assert!(
                    job.content.contains("not producing a result"),
                    "got: {}",
                    job.content
                );
                assert!(
                    !job.content.contains("DELETED"),
                    "this is not the deletion notice: {}",
                    job.content
                );
            } else {
                assert!(rx.try_recv().is_err(), "attempt {attempt} must stay silent");
            }
        }
        assert_eq!(
            automation_status(&automation.id).await,
            "active",
            "a check that never finishes never removes its automation"
        );

        // A completing attempt clears the count, so the notice needs three more
        // unfinished attempts in a row and does not fire again before that.
        settle_trigger_attempt(&automation, &trigger, TriggerOutcome::Silent, false)
            .await
            .unwrap();
        automation = active_automation(session, &automation.id).await;
        assert_eq!(automation.unfinished_attempts, 0);
        assert!(
            automation_retry_at(&automation.id).await.is_none(),
            "a completed check leaves no wait"
        );
        for attempt in 1..UNFINISHED_NOTICE_ATTEMPTS {
            settle_trigger_attempt(&automation, &trigger, TriggerOutcome::Unfinished, false)
                .await
                .unwrap();
            automation = active_automation(session, &automation.id).await;
            assert_eq!(
                automation.unfinished_attempts, attempt,
                "the count restarted"
            );
            assert!(
                rx.try_recv().is_err(),
                "the count restarted, so no notice arrives yet"
            );
        }
        crate::agent::message_router::unregister_agent(session);
    }

    /// A periodic automation whose check completes resumes its normal schedule from
    /// the occurrence the retries settled: no burst of the occurrences missed
    /// while it waited, and no stale retry state left behind.
    #[tokio::test]
    async fn a_completed_check_resumes_the_periodic_schedule() {
        let session = "assistant:automation-resume-it";
        let automation = arm_periodic_trigger_automation(session, "automation-resume", 60).await;
        let mut rx = crate::agent::message_router::register_agent(session);
        let trigger = StoredTrigger::Tool(weather_trigger());
        // Long overdue, as an occurrence that waited out retries is: the resume
        // has to advance past every period missed meanwhile in one step.
        make_overdue(&automation.id).await;
        let due = active_automation(session, &automation.id).await;
        let due_at = due.next_fire_at.clone();

        settle_trigger_attempt(&due, &trigger, TriggerOutcome::Unfinished, false)
            .await
            .unwrap();
        let retry = active_automation(session, &automation.id).await;
        assert!(
            automation_retry_at(&automation.id).await.is_some(),
            "a waiting automation records the retry it owes"
        );
        settle_trigger_attempt(&retry, &trigger, TriggerOutcome::Silent, false)
            .await
            .unwrap();

        let resumed = active_automation(session, &automation.id).await;
        assert!(automation_retry_at(&automation.id).await.is_none());
        assert_eq!(resumed.unfinished_attempts, 0);
        let next_in = seconds_from_now(&resumed.next_fire_at);
        assert!(
            (0..=60).contains(&next_in),
            "the next occurrence is one period out at most, got {next_in}s"
        );
        let due = db::parse_utc_timestamp(&due_at).unwrap();
        let next = db::parse_utc_timestamp(&resumed.next_fire_at).unwrap();
        assert_eq!(
            next.signed_duration_since(due).num_seconds() % 60,
            0,
            "the schedule resumes on its own grid: {} from {due_at}",
            resumed.next_fire_at
        );
        assert!(
            rx.try_recv().is_err(),
            "a silent check must not wake the assistant"
        );
        crate::agent::message_router::unregister_agent(session);
    }

    /// Arm a periodic trigger automation for `owner`, firing every `period_secs`,
    /// under the agent `session_id`.
    async fn arm_periodic_trigger_automation(
        session_id: &str,
        owner: &str,
        period_secs: u64,
    ) -> Automation {
        seed_owner(owner).await;
        add_automation(
            session_id,
            owner,
            "poll the thing",
            None,
            Some(period_secs),
            Some(weather_trigger()),
            None,
        )
        .await
        .expect("arm a periodic trigger automation")
    }

    /// Arm one one-shot trigger automation for `owner` under the agent `session_id`
    /// and return it with the receiver its notification will be routed to.
    async fn arm_trigger_automation(
        session_id: &str,
        owner: &str,
        tool: &str,
        args: serde_json::Map<String, serde_json::Value>,
    ) -> (
        Automation,
        tokio::sync::mpsc::UnboundedReceiver<crate::agent::message_router::AgentJob>,
    ) {
        seed_owner(owner).await;
        let rx = crate::agent::message_router::register_agent(session_id);
        let automation = add_automation(
            session_id,
            owner,
            "poll the thing",
            Some("2099-01-01T00:00:00Z"),
            None,
            Some(Trigger {
                tool: tool.to_string(),
                args,
                builtin: false,
                entitled_by_role: None,
            }),
            None,
        )
        .await
        .expect("arm the trigger automation");
        (automation, rx)
    }

    /// The initialized user store with a row for `name`: availability is settled
    /// against it, so every automation owner needs one.
    async fn seed_owner(name: &str) -> &'static crate::users::UserStore {
        crate::util::test::init_management_test_stores().await;
        let store = crate::users::USER_STORE
            .get()
            .expect("user store initialized");
        store.add_user(name).await.unwrap();
        store
    }

    /// Write `name.ts` into the catalogue folder the tests read (the admin's
    /// `shared/`), removed again when the guard drops.
    fn catalogue_probe(name: &str, header: &str) -> ProbeFile {
        let dir = crate::tools::custom::shared_dir();
        std::fs::create_dir_all(&dir).expect("create the shared folder");
        let probe = ProbeFile(dir.join(format!("{name}.ts")));
        std::fs::write(&probe.0, header).expect("write the probe tool");
        probe
    }

    /// The next job routed into `rx`, bounded: a route that never arrives must fail the test
    /// instead of parking a harness worker for the rest of the run.
    async fn next_notice(
        rx: &mut tokio::sync::mpsc::UnboundedReceiver<crate::agent::message_router::AgentJob>,
    ) -> crate::agent::message_router::AgentJob {
        tokio::time::timeout(std::time::Duration::from_secs(30), rx.recv())
            .await
            .expect("the notice must route in time")
            .expect("the notice must route")
    }

    /// Fire `automation`, wait for the notification the assistant must receive, and
    /// assert the automation was taken out of service. Returns the notification.
    async fn fire_and_collect_notification(
        automation: &Automation,
        session_id: &str,
        rx: &mut tokio::sync::mpsc::UnboundedReceiver<crate::agent::message_router::AgentJob>,
    ) -> String {
        fire_automation(automation).await.unwrap();
        let job = next_notice(rx).await;
        crate::agent::message_router::unregister_agent(session_id);
        assert!(job.content.contains("DELETED"), "got: {}", job.content);
        assert_eq!(
            automation_status(&automation.id).await,
            "removed",
            "a check that cannot run must not re-fire"
        );
        job.content
    }

    /// Fire-time integration: a plain automation routes its notice into the
    /// assistant's session and terminalizes the one-shot.
    #[tokio::test]
    async fn fire_plain_automation_delivers_its_text_and_terminalizes_the_one_shot() {
        crate::util::test::init_management_test_stores().await;
        // A registered receiver captures the routed job deterministically —
        // no consumer loop (and no agent run) is spawned.
        let mut rx = crate::agent::message_router::register_agent("assistant:automation-plain-it");
        let automation = add_automation(
            "assistant:automation-plain-it",
            "automation-plain",
            "check the deploy",
            Some("2099-01-01T00:00:00Z"),
            None,
            None,
            None,
        )
        .await
        .unwrap();

        fire_automation(&automation).await.unwrap();

        let job = next_notice(&mut rx).await;
        assert!(job.content.contains("<automation-notification>"));
        assert!(job.content.contains("check the deploy"));
        assert!(
            !job.content.contains("MISSED"),
            "a firing on time must not claim it was missed: {}",
            job.content
        );
        crate::agent::message_router::unregister_agent("assistant:automation-plain-it");

        assert_eq!(
            automation_status(&automation.id).await,
            "fired",
            "one-shot must be terminalized"
        );
    }

    /// Fire-time integration: an automation the sweep reaches long after its
    /// scheduled time — a start after the product was down, a machine that was
    /// suspended — reaches the user as missed, naming the occurrence that was
    /// due rather than the next one the state advance has already written.
    #[tokio::test]
    async fn fire_late_automation_says_the_firing_was_missed() {
        crate::util::test::init_management_test_stores().await;
        let session = "assistant:automation-late-it";
        let mut rx = crate::agent::message_router::register_agent(session);
        let automation = add_automation(
            session,
            "automation-late",
            "check the deploy",
            None,
            Some(3600),
            None,
            None,
        )
        .await
        .unwrap();
        // Make it due with its scheduled time long past, and fire the row the
        // sweep's own read selects.
        store()
            .conn
            .execute(
                "UPDATE automations SET next_fire_at = ?1 WHERE id = ?2",
                db::params!["2020-01-01T00:00:00Z", automation.id.as_str()],
            )
            .await
            .unwrap();
        let due = due_automations(&db::now()).await.unwrap();
        let stored = due
            .iter()
            .find(|candidate| candidate.id == automation.id)
            .expect("the automation must be due");

        fire_automation(stored).await.unwrap();

        let job = next_notice(&mut rx).await;
        crate::agent::message_router::unregister_agent(session);
        assert!(
            job.content
                .contains("scheduled for 2020-01-01T00:00:00Z, which had already passed"),
            "the occurrence that was missed must be the one named: {}",
            job.content
        );
        assert_eq!(
            automation_status(&automation.id).await,
            "active",
            "a periodic automation survives its firing"
        );
    }

    /// A role target with no branch and no workspace.
    fn role_target(role: &str) -> AutomationTarget {
        AutomationTarget {
            role: role.to_string(),
            identifier: None,
            workspace: None,
        }
    }

    /// The refusal from arming a role-addressed automation under `user`.
    async fn try_arm_role(user: &str, role: &str, trigger: Option<Trigger>) -> String {
        add_automation(
            "assistant:role-target-it",
            user,
            "run it",
            Some("2099-01-01T00:00:00Z"),
            None,
            trigger,
            Some(role_target(role)),
        )
        .await
        .unwrap_err()
        .to_string()
    }

    /// Arming a role-addressed automation fails closed: only the admin may address a
    /// role, the role must exist, and the automation's text (the role's launch
    /// message) cannot also carry a trigger.
    #[tokio::test]
    async fn add_automation_validates_a_role_target_before_storing_it() {
        crate::util::test::init_test_stores().await;

        let err = try_arm_role("alice", "analyst", None).await;
        assert!(err.contains("only the administrator"), "got: {err}");

        let err = try_arm_role(crate::users::ADMIN_USER_NAME, "no_such_role", None).await;
        assert!(
            err.contains("no custom role named 'no_such_role'"),
            "got: {err}"
        );

        crate::custom_role::create(
            "automation_role_probe",
            "do it",
            &[],
            crate::custom_role::CustomRoleBehavior::Continuous,
        )
        .await
        .unwrap();
        let err = try_arm_role(
            crate::users::ADMIN_USER_NAME,
            "automation_role_probe",
            Some(weather_trigger()),
        )
        .await;
        assert!(
            err.contains("cannot be combined with a role target"),
            "got: {err}"
        );
    }

    /// Fire-time integration: an automation addressed to a custom role launches that
    /// role's branch with the automation's text as its launch message, then
    /// terminalizes the one-shot.
    #[tokio::test]
    async fn fire_role_automation_launches_the_role_and_terminalizes_the_automation() {
        crate::util::test::init_management_test_stores().await;
        crate::custom_role::create(
            "automation_runner",
            "do the thing",
            &[],
            crate::custom_role::CustomRoleBehavior::Continuous,
        )
        .await
        .unwrap();
        let automation = add_automation(
            &crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME.to_owned()).id(),
            crate::users::ADMIN_USER_NAME,
            "run the runner",
            Some("2099-01-01T00:00:00Z"),
            None,
            None,
            Some(role_target("automation_runner")),
        )
        .await
        .unwrap();

        let branch = crate::address::AgentAddress::custom_role("automation_runner", None).id();
        let mut rx = crate::agent::message_router::register_agent(&branch);
        fire_automation(&automation).await.unwrap();
        let job = rx
            .recv()
            .await
            .expect("the role's branch must receive the launch message");
        crate::agent::message_router::unregister_agent(&branch);
        assert_eq!(job.content, "run the runner");
        assert_eq!(
            automation_status(&automation.id).await,
            "fired",
            "one-shot must be terminalized"
        );
    }

    /// Fire-time integration: a role deleted after arming takes its automation with
    /// it — the owner is told through his Assistant and the automation is removed.
    #[tokio::test]
    async fn fire_role_automation_reports_a_deleted_role_and_removes_the_automation() {
        crate::util::test::init_management_test_stores().await;
        crate::custom_role::create(
            "automation_vanishing",
            "do the thing",
            &[],
            crate::custom_role::CustomRoleBehavior::Continuous,
        )
        .await
        .unwrap();
        let automation = add_automation(
            &crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME.to_owned()).id(),
            crate::users::ADMIN_USER_NAME,
            "wake the role",
            Some("2099-01-01T00:00:00Z"),
            None,
            None,
            Some(role_target("automation_vanishing")),
        )
        .await
        .unwrap();
        // Remove the record out of band, leaving the armed automation behind.
        crate::custom_role::CUSTOM_ROLES
            .get()
            .expect("custom role store")
            .conn
            .execute(
                "DELETE FROM custom_roles WHERE name = ?1",
                db::params!["automation_vanishing"],
            )
            .await
            .unwrap();

        let mut rx = crate::agent::message_router::register_agent(&automation.session_id);
        fire_automation(&automation).await.unwrap();
        let job = next_notice(&mut rx).await;
        crate::agent::message_router::unregister_agent(&automation.session_id);
        assert!(job.content.contains("<automation-notification>"));
        assert!(
            job.content.contains("automation_vanishing"),
            "got: {}",
            job.content
        );
        assert!(
            job.content.contains("no longer exists"),
            "got: {}",
            job.content
        );
        assert_eq!(automation_status(&automation.id).await, "removed");
    }

    /// `delete_automations_for_role` soft-deletes exactly the role's ACTIVE automations.
    #[tokio::test]
    async fn delete_automations_for_role_soft_deletes_only_its_active_automations() {
        crate::util::test::init_management_test_stores().await;
        crate::custom_role::create(
            "automation_cleanup",
            "done",
            &[],
            crate::custom_role::CustomRoleBehavior::Continuous,
        )
        .await
        .unwrap();
        let automation = add_automation(
            &crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME.to_owned()).id(),
            crate::users::ADMIN_USER_NAME,
            "one",
            Some("2099-01-01T00:00:00Z"),
            None,
            None,
            Some(role_target("automation_cleanup")),
        )
        .await
        .unwrap();
        // A plain automation of another owner must survive.
        let plain = add_automation(
            "assistant:automation-cleanup-it",
            "automation-cleanup-user",
            "two",
            Some("2099-01-01T00:00:00Z"),
            None,
            None,
            None,
        )
        .await
        .unwrap();

        assert_eq!(
            delete_automations_for_role("automation_cleanup")
                .await
                .unwrap(),
            1
        );
        assert_eq!(automation_status(&automation.id).await, "removed");
        assert_eq!(automation_status(&plain.id).await, "active");
        // Idempotent: nothing left to remove.
        assert_eq!(
            delete_automations_for_role("automation_cleanup")
                .await
                .unwrap(),
            0
        );
    }

    /// Fire-time integration: a check that cannot run is a notice that says why
    /// and an automation that goes with it — a tool the catalogue no longer has,
    /// a grant taken away between arming and firing, arguments the tool's
    /// rewritten header no longer declares, and a stored check that cannot be
    /// read at all.
    #[tokio::test]
    async fn fire_trigger_automation_reports_each_unrunnable_check_and_removes_the_automation() {
        let (automation, mut rx) = arm_trigger_automation(
            "assistant:automation-gone-it",
            crate::users::ADMIN_USER_NAME,
            "no_such_automation_tool",
            serde_json::Map::new(),
        )
        .await;
        let content =
            fire_and_collect_notification(&automation, "assistant:automation-gone-it", &mut rx)
                .await;
        assert!(content.contains("<automation-notification>"));
        assert!(content.contains("poll the thing"));
        assert!(
            content.contains("no_such_automation_tool"),
            "got: {content}"
        );
        // A name the catalogue no longer has: the stored check names a script, so this is a script
        // that is gone.
        assert!(content.contains("no longer usable"), "got: {content}");

        // A grant taken away between arming and firing is its own refusal: the
        // tool itself stays fine — it is only the grant that goes.
        let owner = "revoked_grant_guest";
        let users = seed_owner(owner).await;
        users
            .add_grant(owner, "automation_grant_probe")
            .await
            .unwrap();
        let (automation, mut rx) = arm_trigger_automation(
            "assistant:automation-revoked-it",
            owner,
            "automation_grant_probe",
            serde_json::Map::new(),
        )
        .await;
        let _probe = catalogue_probe("automation_grant_probe", "// @description Probe.\n");
        users
            .remove_grant(owner, "automation_grant_probe")
            .await
            .unwrap();
        let content =
            fire_and_collect_notification(&automation, "assistant:automation-revoked-it", &mut rx)
                .await;
        assert!(
            content.contains("no longer available to you"),
            "got: {content}"
        );

        // The tool's header no longer declares the parameter the trigger stored.
        let (automation, mut rx) = arm_trigger_automation(
            "assistant:automation-args-it",
            crate::users::ADMIN_USER_NAME,
            "automation_args_probe",
            args_of(&serde_json::json!({ "city": "Minsk" })),
        )
        .await;
        let _probe = catalogue_probe("automation_args_probe", "// @description Probe.\n");
        let content =
            fire_and_collect_notification(&automation, "assistant:automation-args-it", &mut rx)
                .await;
        assert!(content.contains("no longer fit"), "got: {content}");
        assert!(
            content.contains("[ignored arguments: city]"),
            "got: {content}"
        );

        // Replace the stored check with a value that is not one, and make the
        // automation due so the sweep's own read path is what fires it.
        let session = "assistant:automation-unreadable-it";
        let (automation, mut rx) = arm_trigger_automation(
            session,
            crate::users::ADMIN_USER_NAME,
            "automation_unreadable_probe",
            serde_json::Map::new(),
        )
        .await;
        store()
            .conn
            .execute(
                "UPDATE automations SET trigger = ?1, next_fire_at = ?2 WHERE id = ?3",
                db::params![
                    "not a stored check",
                    "2020-01-01T00:00:00Z",
                    automation.id.as_str()
                ],
            )
            .await
            .unwrap();
        let due = due_automations(&db::now()).await.unwrap();
        let stored = due
            .iter()
            .find(|candidate| candidate.id == automation.id)
            .expect("the automation must be due");

        let content = fire_and_collect_notification(stored, session, &mut rx).await;
        assert!(content.contains("cannot be read"), "got: {content}");
        assert!(
            content.contains("unreadable stored check"),
            "the notice must show a marker where the check would be: {content}"
        );
    }
}
