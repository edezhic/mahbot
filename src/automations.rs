//! Automation persistence and fire routing for the Assistant session: the `automations` tool's
//! three actions and the periodic sweep that routes due automations back into the Assistant's own
//! session as user-role messages. An automation optionally carries a [`StoredTrigger`] — one tool
//! plus its arguments, run at fire time as the owner in the owner's personal workspace.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::sync::LazyLock;
use std::time::Duration;

use anyhow::Context as _;
use anyhow::Result;
use chrono::{
    DateTime, Duration as ChronoDuration, LocalResult, NaiveDateTime, NaiveTime, TimeZone, Utc,
};

use crate::Workspace;
use crate::db;
use crate::tools::custom::AccountTools;
use crate::tools::custom::{CallRefusal, ScriptGrant};
use crate::tools::shell::ProgramOutcome;
use crate::util::{UnwrapPoison, one_line};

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
        DAILY_TIME          => "daily_time",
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
    /// The folder the role's launch runs in (a `personal:{user}` key or a folder path); `None` =
    /// the owner's personal folder.
    pub workspace: Option<String>,
    pub interval_seconds: Option<i64>,
    /// Local `HH:MM` daily time for kind `"daily"`.
    pub daily_time: Option<String>,
    /// RFC3339 UTC next fire time: the moment the pending occurrence is due for.
    pub next_fire_at: String,
    /// Attempts in a row that did not finish in time; drives the one-time "not producing a result"
    /// notice and the LATE note of the report that finally arrives.
    pub unfinished_attempts: i64,
}

impl Automation {
    /// The automation's custom-role target as the listing surfaces show it, with the branch and
    /// folder only when recorded.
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

    /// The schedule as the listing surfaces show it: the kind, plus the daily local time or periodic
    /// interval when recorded.
    pub(crate) fn schedule_label(&self) -> String {
        if let Some(time) = &self.daily_time {
            return format!("{} at {time} local", self.kind);
        }
        match self.interval_seconds {
            Some(interval) => format!("{} (every {interval} seconds)", self.kind),
            None => self.kind.clone(),
        }
    }

    /// The line both the `automations` tool's `list` and the Assistant's context snapshot show:
    /// `- <id>, <schedule>, <text>, next fire: <fire>[, trigger: ...][, addressed to ...]`.
    pub(crate) fn list_line(&self) -> String {
        let fire =
            format_fire_time(&self.next_fire_at).unwrap_or_else(|_| self.next_fire_at.clone());
        let mut out = format!(
            "- {}, {}, {}, next fire: {fire}",
            self.id,
            self.schedule_label(),
            one_line(&self.text),
        );
        if let Some(trigger) = &self.trigger {
            let _ = write!(out, ", trigger: {}", trigger.render());
        }
        if let Some(target) = self.role_target() {
            let _ = write!(out, ", {target}");
        }
        out
    }
}

/// When an automation fires: once at an absolute time, every interval, or daily at a local time.
#[derive(Debug, Clone)]
pub(crate) enum Schedule {
    /// RFC3339/ISO-8601 one-shot fire time (normalized to UTC on arm).
    OneShot(String),
    /// Periodic interval in seconds (minimum 5).
    Periodic(u64),
    /// Local time of day (`HH:MM`, 24-hour) fired once every day.
    Daily(String),
}

/// The custom role an automation is addressed to (none wakes the Assistant, as before).
pub(crate) struct AutomationTarget {
    pub role: String,
    pub identifier: Option<String>,
    pub workspace: Option<String>,
}

/// An automation's trigger: one tool plus the arguments it receives. The tool is named as a
/// `custom` call or a built-in names it, and must be one the armer's own entitlement reaches; one
/// tool per automation — no chains.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct Trigger {
    pub tool: String,
    pub args: serde_json::Map<String, serde_json::Value>,
    /// Whether [`Self::tool`] names a built-in rather than a shared-folder script, settled when the
    /// automation was armed. Recorded because the two namespaces overlap: a script since deleted
    /// must report itself broken rather than quietly become the built-in of the same name.
    pub builtin: bool,
    /// The custom role whose record entitled the check, or `None` when the account's own Assistant
    /// armed it: the fire-time check rebuilds the very set the arming check built.
    pub entitled_by_role: Option<String>,
}

impl Trigger {
    fn encode(&self) -> String {
        serde_json::to_string(self).expect("a trigger is always serializable")
    }

    /// The trigger as the assistant sees it — the tool's name and its arguments as compact JSON,
    /// nothing but the name when it has none.
    fn render(&self) -> String {
        if self.args.is_empty() {
            return self.tool.clone();
        }
        let args = serde_json::to_string(&self.args)
            .expect("a trigger's arguments are always serializable");
        format!("{} {args}", self.tool)
    }
}

/// The `trigger` column's content for one automation: the check stored there, or a value that
/// cannot be read as one — which wakes the assistant with the reason and takes the automation with
/// it.
#[derive(Debug, Clone)]
pub(crate) enum StoredTrigger {
    Tool(Trigger),
    /// A value in the column that is not a stored check.
    Unreadable,
}

/// What the notice and the `<user-automations>` summary show in place of a stored check that cannot
/// be read.
const UNREADABLE_TRIGGER: &str = "(unreadable stored check)";

impl StoredTrigger {
    /// Decode a stored `trigger` column value.
    fn decode(raw: &str) -> Self {
        match serde_json::from_str(raw) {
            Ok(trigger) => Self::Tool(trigger),
            Err(_) => Self::Unreadable,
        }
    }

    /// How a stored trigger is shown to the assistant: the tool's name followed by its arguments.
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
        daily_time: row.get(COL_AUTOMATION_DAILY_TIME)?,
        next_fire_at: row.get(COL_AUTOMATION_NEXT_FIRE_AT)?,
        unfinished_attempts: row.get(COL_AUTOMATION_UNFINISHED_ATTEMPTS)?,
    })
}

/// Read a row's `trigger` column: `None` when NULL, otherwise the stored check.
fn stored_trigger(row: &db::Row) -> Result<Option<StoredTrigger>, ::turso::Error> {
    match row.get_value(COL_AUTOMATION_TRIGGER)? {
        db::Value::Null => Ok(None),
        db::Value::Text(raw) => Ok(Some(StoredTrigger::decode(&raw))),
        _ => Ok(Some(StoredTrigger::Unreadable)),
    }
}

const MAX_ACTIVE_AUTOMATIONS: i64 = 50;

/// Upper bound on an automation's whole stored trigger, in characters.
const MAX_AUTOMATION_TRIGGER_CHARS: usize = 2000;

/// Upper bound on a periodic interval (~292 years): keeps the total swept advance within a
/// representable [`DateTime`] range, so the O(1) periodic skip saturates instead of overflowing.
const MAX_PERIOD_SECS: i64 = i64::MAX / 1_000_000_000;

/// The sweep's tick: how long the loop waits between passes.
const SWEEP_TICK: Duration = Duration::from_secs(1);

/// A firing later than its scheduled time by more than this is MISSED: 30 sweep ticks.
#[expect(clippy::cast_possible_wrap)] // 30 ticks fit i64 by many orders
const MISSED_FIRING_TOLERANCE: ChronoDuration =
    ChronoDuration::seconds(30 * SWEEP_TICK.as_secs() as i64);

/// Cool-down before an occurrence whose attempt did not finish in time is tried again: short enough
/// that a starved machine gets the check back quickly, long enough that retries cannot pile up into
/// a burst.
const RETRY_COOLDOWN_SECS: i64 = 60;

/// Consecutive attempts that did not finish in time before the assistant is told — once — that the
/// check is not producing a result.
const UNFINISHED_NOTICE_ATTEMPTS: i64 = 3;

/// Whether a firing at `now` was MISSED: the scheduled time had already passed by more than
/// [`MISSED_FIRING_TOLERANCE`]. `scheduled` is the time the firing belongs to — the value as it
/// stood before the state advance.
///
/// Fail-soft: a scheduled time that cannot be read is not a missed firing, nor is one still in the
/// future — a firing error would leave a due automation re-firing every tick.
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
    Due,
    Missed,
    /// Earlier attempts at this occurrence did not finish and the report that finally arrived is
    /// late for it.
    Late,
}

/// The opening line of the notices that carry the automation's own text: what it is and how its
/// firing was timed.
fn automation_line(automation: &Automation, timing: &Timing) -> String {
    let asset = match timing {
        Timing::Due => "automation_due.md",
        Timing::Missed => "automation_missed.md",
        Timing::Late => "automation_late.md",
    };
    let text = one_line(&automation.text);
    crate::prompt::substitute(
        &crate::prompt::load_prompt(asset),
        &[
            ("{{text}}", &text),
            ("{{fire_at}}", &automation.next_fire_at),
        ],
    )
}

/// The timing a notice states.
fn trigger_timing(automation: &Automation, missed: bool, reported: bool) -> Timing {
    if reported && automation.unfinished_attempts > 0 {
        Timing::Late
    } else if missed {
        Timing::Missed
    } else {
        Timing::Due
    }
}

pub(crate) fn format_fire_time(timestamp: &str) -> Result<String> {
    let dt = DateTime::parse_from_rfc3339(timestamp)?;
    let local = dt
        .with_timezone(&chrono::Local)
        .format("%Y-%m-%d %H:%M:%S %Z");
    let utc = dt.with_timezone(&chrono::Utc).format("%Y-%m-%d %H:%M:%S");
    Ok(format!("{local} local time ({utc} UTC)"))
}

/// Validate an automation's optional custom-role target before it is stored: only the administrator
/// may address an automation to a custom role, the role must exist, and the text is then the launch
/// message — non-empty and carrying no check.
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
        crate::custom_role::validate_branch(id, "a custom role branch")?;
    }
    let workspace = match target
        .workspace
        .map(|w| w.trim().to_string())
        .filter(|w| !w.is_empty())
    {
        None => None,
        Some(raw) => {
            let resolved = crate::launch::launch_workspace(Some(raw.as_str())).await?;
            if let Some(managed) = crate::launch::managed_name_of(&resolved).await? {
                return Err(crate::launch::ManagedWorkspaceEntry {
                    workspace: managed,
                    subject: "a role-addressed automation",
                }
                .into());
            }
            Some(resolved.name)
        }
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

/// The session an automation call acts on: a custom-role caller's automations live on the owner's
/// Assistant session, the caller's own id otherwise — a role's own branch would hold an automation
/// it could never see or cancel.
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
/// At most [`MAX_ACTIVE_AUTOMATIONS`] may be active per session.
///
/// `target` addresses the automation to a custom role: administrator only, and its text IS the
/// role's launch message.
pub(crate) async fn add_automation(
    session_id: &str,
    user_name: &str,
    text: &str,
    schedule: Schedule,
    trigger: Option<Trigger>,
    target: Option<AutomationTarget>,
) -> Result<Automation> {
    // A role-addressed automation the owner's own Assistant never sees belongs on the assistant's
    // session: a custom role may hold the automation tools, but a plain automation it arms is still
    // an owner automation.
    let session_id = owner_automation_session(session_id, user_name);

    // Validate the target before touching the DB: a broken target must never be armed.
    let (role, identifier, workspace) =
        validate_automation_target(user_name, text, target, trigger.is_some()).await?;

    // Validate an optional trigger before touching the DB: the whole stored trigger — the tool's
    // name together with its arguments — is bounded.
    let encoded_trigger = trigger.as_ref().map(Trigger::encode);
    if let Some(encoded) = &encoded_trigger {
        anyhow::ensure!(
            encoded.chars().count() <= MAX_AUTOMATION_TRIGGER_CHARS,
            "Automation trigger too long: the stored trigger — the tool name plus its arguments as JSON — is limited to {MAX_AUTOMATION_TRIGGER_CHARS} characters; shorten the arguments"
        );
    }

    let (kind, interval_secs, daily_time, next_fire_at) = match schedule {
        Schedule::OneShot(fire) => {
            let fire = db::parse_utc_timestamp(&fire)
                .map(|dt| dt.to_rfc3339())
                .with_context(|| format!("Invalid RFC3339/ISO-8601 fire time: {fire} — pass a UTC timestamp like 2026-08-28T10:30:00Z"))?;
            anyhow::ensure!(
                db::parse_utc_timestamp(&fire)? > db::parse_utc_timestamp(&db::now())?,
                "Cannot set an automation for a time in the past: pass a future RFC3339/ISO-8601 UTC time (convert the user's local time to UTC)"
            );
            ("one-shot", None, None, fire)
        }
        Schedule::Periodic(interval) => {
            anyhow::ensure!(
                interval >= 5,
                "Period must be at least 5 seconds: raise `interval_seconds`"
            );
            let interval_secs = i64::try_from(interval)
                .ok()
                .filter(|v| *v <= MAX_PERIOD_SECS)
                .with_context(|| "Period must be at most 292 years")?;
            // Periodic: first fire one interval from now (no immediate fire, no backlog payout).
            let start = db::parse_utc_timestamp(&db::now())?;
            let next = start
                .checked_add_signed(ChronoDuration::seconds(interval_secs))
                .unwrap_or(DateTime::<chrono::Utc>::MAX_UTC);
            ("periodic", Some(interval_secs), None, next.to_rfc3339())
        }
        Schedule::Daily(raw) => {
            let time = parse_daily_time(&raw)?;
            let normalized = time.format("%H:%M").to_string();
            let next = next_daily_fire(&db::now(), &normalized)?;
            ("daily", None, Some(normalized), next)
        }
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
        "Automation limit reached (maximum {MAX_ACTIVE_AUTOMATIONS} active automations): remove one with the `automations` tool's `remove` action before adding another"
    );

    let id = crate::generate_id();
    let created_at = db::now();
    store()
        .conn
        .execute(
            "INSERT INTO automations \
             (id, session_id, user_name, kind, text, interval_seconds, daily_time, next_fire_at, status, created_at, trigger, role, identifier, workspace) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 'active', ?9, ?10, ?11, ?12, ?13)",
            db::params![
                id.clone(),
                session_id.as_str(),
                user_name,
                kind,
                text,
                interval_secs,
                daily_time.clone(),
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
        daily_time,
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
    store()
        .conn
        .query_map_strict(&sql, db::params![session_id], automation_from_row)
        .await
}

/// List the active automations for a user across all their sessions, ordered by next fire time —
/// the user-wide view backing the Assistant's system-prompt automation snapshot.
pub(crate) async fn list_user_automations(user_name: &str) -> Result<Vec<Automation>> {
    let sql = format!(
        "SELECT {AUTOMATION_COLUMNS} FROM automations \
         WHERE user_name = ?1 AND status = 'active' \
         ORDER BY next_fire_at ASC"
    );
    store()
        .conn
        .query_map_strict(&sql, db::params![user_name], automation_from_row)
        .await
}

/// Every active automation of every owner, ordered by owner name, then next fire time, then id —
/// the read backing the automations page.
pub(crate) async fn list_all_active_automations() -> Result<Vec<Automation>> {
    let sql = format!(
        "SELECT {AUTOMATION_COLUMNS} FROM automations \
         WHERE status = 'active' \
         ORDER BY user_name ASC, next_fire_at ASC, id ASC"
    );
    store()
        .conn
        .query_map_strict(&sql, db::params![], automation_from_row)
        .await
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
    // The SELECT and the UPDATE are separate statements, so a concurrent second removal can pass
    // the SELECT too and report it twice; the UPDATE is idempotent, so the duplicate report is not
    // a wrong outcome.
    mark_automation_removed(&automation).await?;
    Ok(Some(automation))
}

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

/// Soft-delete an automation regardless of status (idempotent).
async fn mark_automation_removed(automation: &Automation) -> Result<()> {
    store()
        .conn
        .execute(
            "UPDATE automations SET status = 'removed' WHERE id = ?1 AND session_id = ?2",
            db::params![automation.id.as_str(), automation.session_id.as_str()],
        )
        .await?;
    Ok(())
}

/// The due automations at `now`, ordered by next fire time: every due occurrence whose retry
/// cool-down, if it is waiting for one, has passed. The read and each state advance are separate
/// statements, so an overlapping sweep can fire the same automation twice; the attempt slot makes
/// that a no-op.
async fn due_automations(now: &str) -> Result<Vec<Automation>> {
    let sql = format!(
        "SELECT {AUTOMATION_COLUMNS} FROM automations \
         WHERE status = 'active' AND next_fire_at <= ?1 \
         AND (retry_at IS NULL OR retry_at <= ?1) \
         ORDER BY next_fire_at ASC"
    );
    store()
        .conn
        .query_map_strict(&sql, db::params![now], automation_from_row)
        .await
}

/// Route a due automation into the Assistant's own session and settle it. A role-addressed
/// automation wakes that custom role instead; the Assistant wakes otherwise — a triggered one takes
/// its attempt slot and runs its check, a plain one delivers its text as the notice.
async fn fire_automation(automation: &Automation) -> Result<()> {
    if automation.role.is_some() {
        return fire_custom_role_automation(automation).await;
    }
    // Judged at the firing instant — the scheduled time before the firing moves anything — never
    // when the notice is composed: a slow check, or a notice delivered late although the firing was
    // on time, is not a missed firing.
    let missed = is_missed_firing(&db::now(), &automation.next_fire_at);
    match &automation.trigger {
        Some(trigger) => {
            fire_trigger_automation(automation, trigger, missed);
            Ok(())
        }
        None => fire_plain_automation(automation, missed).await,
    }
}

/// Wake the custom role an automation is addressed to, with its text as the launch message.
#[expect(clippy::too_many_lines)] // every launch-failure class has its own state advance and notice
async fn fire_custom_role_automation(automation: &Automation) -> Result<()> {
    const ARMED_OUTCOME: &str = "The automation stays armed and will fire again at its next \
                                  scheduled time.";
    const FIRED_OUTCOME: &str = "The automation was marked fired and will not fire again.";
    const REMOVED_OUTCOME: &str = "The automation was removed.";
    let role = automation.role.as_deref().unwrap_or_default();
    let (reason, removed, outcome) = if crate::custom_role::get(role).await?.is_none() {
        (
            "the custom role no longer exists".to_string(),
            true,
            REMOVED_OUTCOME,
        )
    } else {
        // The launch runs in the folder the automation was armed for; one that no longer resolves
        // is a launch failure like any other.
        let launched = match crate::launch::launch_workspace(automation.workspace.as_deref()).await
        {
            Ok(workspace) => {
                crate::launch::custom_role(
                    role,
                    &automation.text,
                    automation.identifier.as_deref(),
                    &workspace,
                    None,
                    None,
                    None,
                    None,
                    None,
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
            // A role-addressed automation pointed at a managed workspace from outside its pipeline
            // is refused and kept, never deleted: a periodic one stays armed for its next period,
            // a one-shot is marked fired, and its record survives either way.
            Err(e)
                if e.downcast_ref::<crate::launch::ManagedWorkspaceEntry>()
                    .is_some() =>
            {
                tracing::warn!(
                    automation = %automation.id,
                    role = %role,
                    error = %e,
                    "Automation refused: a managed workspace is entered only through its Manager"
                );
                advance_automation_state(automation, &db::now()).await?;
                let outcome = if automation.kind == "one-shot" {
                    FIRED_OUTCOME
                } else {
                    ARMED_OUTCOME
                };
                (e.to_string(), false, outcome)
            }
            Err(e) if crate::launch::is_paused(&e) => {
                // A freeze: no caller to refuse, so the fire waits and the next sweep retries — a
                // one-shot automation stays armed.
                tracing::debug!(
                    automation = %automation.id,
                    role = %role,
                    "Automation's workspace is paused — waiting for the next sweep"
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
                    (e.to_string(), true, REMOVED_OUTCOME)
                } else {
                    // A periodic automation must survive a transient launch failure: advance its
                    // state like a completed fire so it retries at its next scheduled time instead
                    // of every sweep tick.
                    advance_automation_state(automation, &db::now()).await?;
                    (e.to_string(), false, ARMED_OUTCOME)
                }
            }
        }
    };
    if removed {
        mark_automation_removed(automation).await?;
    }
    let workspace_line = match &automation.workspace {
        Some(workspace) => format!(" in {workspace}"),
        None => String::new(),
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

/// Deliver a plain notice and advance its state. The durable envelope is persisted before the
/// advance (see [`deliver_automation_notification`]): a crash between the two replays the notice at
/// boot and leaves the automation due, so it is never lost.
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

/// Deliver an automation's notice into the calling assistant's session, logging a lost durable copy
/// against the automation it came from.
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
            "Failed to persist automation delivery — nothing was routed"
        );
    }
}

/// Advance an automation's stored state past `now`: one-shot → `status='fired'`; periodic →
/// `next_fire_at` past every missed whole period, so a schedule that waited out retries resumes on
/// its own grid; daily → the next future local occurrence.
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
        return Ok(());
    }
    let next = match automation.kind.as_str() {
        "daily" => {
            let raw_time = automation.daily_time.as_deref().with_context(|| {
                format!("Daily automation {} has no valid daily_time", automation.id)
            })?;
            next_daily_fire(now, raw_time)?
        }
        _ => next_periodic_fire(
            now,
            &automation.next_fire_at,
            periodic_interval(automation)?,
        )?,
    };
    store()
        .conn
        .execute(
            "UPDATE automations SET next_fire_at = ?1, retry_at = NULL, unfinished_attempts = 0 \
             WHERE id = ?2 AND status = 'active'",
            db::params![next, automation.id.as_str()],
        )
        .await?;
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

/// Automations whose check is running in this process, keyed by id — the guard keeping one attempt
/// at a time.
static ATTEMPTS_IN_FLIGHT: LazyLock<std::sync::Mutex<HashSet<String>>> =
    LazyLock::new(|| std::sync::Mutex::new(HashSet::new()));

/// Take the automation's one in-process attempt slot; `None` while a previous attempt is still
/// running.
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
/// stored check and settles the attempt. The slot is taken before the spawn, so however slow the
/// check is the sweep cannot start a second attempt.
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

/// What one trigger evaluation produced. **A failed [`Self::Ran`] check and a [`Self::Broken`] check
/// each take an automation with them, and only a fact about the check itself may produce either** —
/// its name, its entitlement, its arguments, or its own exit status.
enum TriggerOutcome {
    /// The check ran and reported nothing at all — the automation stays armed, nothing is
    /// delivered.
    Silent,
    /// A program the check ran: its own outcome. A failed run removes the automation.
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
    fn from_run(tool: &str, outcome: ProgramOutcome) -> Self {
        // A stop is the machine's own word, never the check's: the check is retried rather than
        // deleted.
        if outcome.stopped() {
            return Self::unfinished(tool, outcome.stop_reason());
        }
        if outcome.success && !outcome.has_output {
            Self::Silent
        } else {
            Self::Ran(outcome)
        }
    }

    fn unfinished(tool: &str, reason: &str) -> Self {
        tracing::debug!(trigger = tool, reason, "Automation check deferred");
        Self::Unfinished
    }
}

/// The tool a trigger names: a shared-folder script through the `custom` dispatcher, or a built-in
/// tool from the crate's registry.
enum TriggerTool {
    Script(crate::tools::custom::ResolvedCall),
    /// A registry tool, built under the grants of whoever armed the check.
    Builtin(Box<dyn crate::Tool>),
}

/// What a check armed by one role may reach: that role's scripts and built-in tools, built once so
/// the arm-time and fire-time checks are the same set. [`Self::of`] reads both facts from the one
/// account the check is armed for, so the script reach and the built-in set cannot disagree and no
/// call can be entitled under a different account's grants.
///
/// [`Self::of`] answers `Ok(None)` when a recorded role's record has gone: it entitles nothing, and
/// falling back to the account's wider grants would hand the check a tool nobody checked.
pub(crate) struct Entitlement {
    /// A custom role's declared tools; `None` for the account's own Assistant.
    role_tools: Option<Vec<String>>,
    /// The account's admin flag and grant list — which of the gated built-in tools it holds, and
    /// the scripts it may reach.
    account: AccountTools,
}

impl Entitlement {
    /// Read the entitlement of a check armed by `role` for `user`: a recorded role's own record, or
    /// the account's admin flag and grant list. A role's own narrower set, never the account's
    /// wider grants — the check runs with the owner's identity, so a tool the role does not hold
    /// would run with privileges it never had. A failed read is an error, never a narrower set.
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

    /// The built-in tools this entitlement holds, built exactly as that role's own turn builds
    /// them, so entitlement and the tool that fires are one construction.
    pub(crate) fn tools(&self) -> Vec<Box<dyn crate::Tool>> {
        crate::Role::check_tools(&self.account, self.role_tools.as_deref())
    }
}

/// Resolve a trigger's tool for `user`, dispatching on the bit settled when it was armed: a script
/// trigger is a script and nothing else, and a built-in is a built-in. The folder is read once,
/// here, so a failed read is the check's own "could not run now".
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

/// Why a built-in a check names cannot run: whether the armer's own set still holds it. A tool the
/// set holds but this machine cannot serve now is waited for — the third attempt in a row tells the
/// owner once.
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
/// record is gone, or a tool this build no longer carries.
fn no_longer_available(tool: &str) -> TriggerOutcome {
    TriggerOutcome::Broken(format!("the tool \"{tool}\" is no longer available to you"))
}

/// The reason a stored check can never run again: the tool's declared interface changed under the
/// call that was armed.
fn arguments_no_longer_fit(tool: &str, error: &anyhow::Error) -> TriggerOutcome {
    TriggerOutcome::Broken(format!(
        "the stored arguments no longer fit \"{tool}\" — {error}"
    ))
}

/// Run one trigger: resolve the named tool for the automation's owner — the same availability rule,
/// folder lookup and argument contract a `custom` call applies, with undeclared arguments refused —
/// or a built-in by name, then run it in the owner's personal workspace. A built-in's answer is
/// what it reported, and an empty answer is the silent case.
async fn run_trigger(ws: &Workspace, user: &str, trigger: &Trigger) -> TriggerOutcome {
    let tool = trigger.tool.as_str();
    let target = match resolve_trigger_tool(user, trigger).await {
        Ok(target) => target,
        // Resolution forms the verdict itself: what it could not settle is already `Broken` or
        // `Unfinished`.
        Err(verdict) => return verdict,
    };

    // A background check has no agent turn behind it, so the acting user and usage role are scoped
    // here (usage accounting attributes paid media generation to the role whose record entitled
    // the check, else the account's own Assistant), and a script is told the account that owns the
    // automation. The diagnostics attribution task-local is deliberately left untouched.
    let identity = crate::tools::custom::Identity::of_account(user);
    let usage_role = trigger
        .entitled_by_role
        .clone()
        .unwrap_or_else(|| crate::Role::Assistant.as_str().to_string());
    crate::agent::CURRENT_TOOL_USER_NAME
        .scope(user.to_string(), async {
            crate::agent::CURRENT_USAGE_ROLE
                .scope(Some(usage_role), async {
                    match target {
                        // The call was resolved above: the script runs as it was resolved, never
                        // re-resolved from the folder.
                        TriggerTool::Script(call) => {
                            match crate::tools::custom::run_resolved(ws, &call, &identity).await {
                                Ok(outcome) => TriggerOutcome::from_run(tool, outcome),
                                // The script could not be started at all — the managed runtime is
                                // missing or the process would not spawn.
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
        })
        .await
}

/// Run a triggered automation's stored check in the owner's personal workspace and settle the
/// attempt (see [`settle_trigger_attempt`]).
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
        // The occurrence is untouched: its due time stands and no cool-down was set, so the next
        // sweep runs the check again.
        tracing::warn!(automation = %automation.id, error = %e, "Failed to settle an automation check");
    }
}

/// Settle one finished attempt against its automation: what a check produced is delivered, a failed
/// run or a broken check is delivered with its status and the automation soft-deleted, and one that
/// could not run is left pending.
async fn settle_trigger_attempt(
    automation: &Automation,
    trigger: &StoredTrigger,
    outcome: TriggerOutcome,
    missed: bool,
) -> Result<()> {
    let deletion = match &outcome {
        TriggerOutcome::Unfinished => return defer_trigger_attempt(automation, trigger).await,
        TriggerOutcome::Silent
        | TriggerOutcome::Answered(_)
        | TriggerOutcome::Ran(ProgramOutcome { success: true, .. }) => None,
        TriggerOutcome::Ran(_) | TriggerOutcome::Broken(_) => {
            Some(mark_automation_removed(automation).await)
        }
    };
    // Delivered before the state advance, so a crash in between replays the report rather than
    // losing it; a deletion that did not commit leaves the automation due, so the failed or broken
    // check would notify on every sweep.
    if let Some(content) =
        trigger_notification(automation, trigger, &outcome, deletion.as_ref(), missed)
    {
        deliver_automation_notification(automation, content).await;
    }
    if !matches!(deletion, Some(Ok(()))) {
        advance_automation_state(automation, &db::now()).await?;
    }
    Ok(())
}

/// Keep the occurrence pending after an attempt that did not finish in time: nothing is delivered,
/// the check retries after the cool-down, and the third attempt in a row says once that the check
/// is not producing a result. `next_fire_at` is left alone — the wait lives in `retry_at`, guarded
/// on the occurrence the attempt ran for.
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
    // The counter is what makes the notice one-time, so it is written before the notice goes out: a
    // crash in the gap loses one notice rather than repeating it.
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

/// Decide the delivery for a finished evaluation: `None` stays silent; `Some` is the rendered
/// `<automation-notification>` with the text, the trigger, the status line, the deletion note and
/// the check's output. `deletion` carries the result of [`mark_automation_removed`], `None` when
/// none was attempted; `missed` is the firing's lateness.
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
    // Only a delivered result can be late for its occurrence — a broken check's notice reads as it
    // always has.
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

/// Parse a strict 24-hour `HH:MM` local time.
fn parse_daily_time(raw: &str) -> Result<NaiveTime> {
    let invalid = || {
        anyhow::anyhow!(
            "Invalid daily time `{raw}`: pass a 24-hour local time as HH:MM, e.g. 09:00"
        )
    };
    let bytes = raw.as_bytes();
    if bytes.len() != 5 || bytes[2] != b':' {
        return Err(invalid());
    }
    if !bytes[..2].iter().all(u8::is_ascii_digit) || !bytes[3..].iter().all(u8::is_ascii_digit) {
        return Err(invalid());
    }
    let hour: u32 = raw[..2].parse().map_err(|_| invalid())?;
    let minute: u32 = raw[3..].parse().map_err(|_| invalid())?;
    NaiveTime::from_hms_opt(hour, minute, 0).ok_or_else(invalid)
}

/// Resolve a local wall-clock datetime: a normal slot is itself; an ambiguous one (DST fall-back
/// fold) resolves to its first occurrence; a nonexistent one (DST spring-forward gap) resolves to
/// the first valid instant after the gap.
fn resolve_local<Tz: TimeZone>(tz: &Tz, naive: NaiveDateTime) -> DateTime<Tz> {
    match tz.from_local_datetime(&naive) {
        LocalResult::Single(dt) => dt,
        LocalResult::Ambiguous(earliest, _) => earliest,
        LocalResult::None => first_valid_after(tz, naive),
    }
}

/// The first instant whose local wall clock is at or past `naive` — the gap case. Offsets lie
/// within ±14h, so [naive-15h, naive+13h] brackets the transition; binary search finds the first
/// second past it.
fn first_valid_after<Tz: TimeZone>(tz: &Tz, naive: NaiveDateTime) -> DateTime<Tz> {
    let naive_utc = naive.and_utc().timestamp();
    let mut lo = naive_utc - 15 * 3600;
    let mut hi = naive_utc + 13 * 3600;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let local = DateTime::from_timestamp(mid, 0)
            .expect("bracketed timestamp is in range")
            .with_timezone(tz)
            .naive_local();
        if local >= naive {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    DateTime::from_timestamp(lo, 0)
        .expect("bracketed timestamp is in range")
        .with_timezone(tz)
}

/// The next occurrence of `time` strictly after `now`, in `tz`'s local time: today's slot if it
/// still lies ahead, otherwise tomorrow's.
fn next_daily_occurrence<Tz: TimeZone>(
    tz: &Tz,
    now: DateTime<Utc>,
    time: NaiveTime,
) -> DateTime<Utc> {
    let today = now.with_timezone(tz).date_naive();
    let mut candidate = resolve_local(tz, today.and_time(time));
    if candidate.with_timezone(&Utc) <= now {
        let tomorrow = today.succ_opt().unwrap_or(today);
        candidate = resolve_local(tz, tomorrow.and_time(time));
    }
    candidate.with_timezone(&Utc)
}

pub(crate) fn next_daily_fire(now: &str, daily_time: &str) -> Result<String> {
    let now = db::parse_utc_timestamp(now)?;
    let time = parse_daily_time(daily_time)?;
    Ok(next_daily_occurrence(&chrono::Local, now, time).to_rfc3339())
}

/// Compute the next fire time for a periodic automation: advance `next_fire` past `now` by whole
/// periods (O(1), saturating on overflow).
fn next_periodic_fire(now: &str, next_fire: &str, interval_secs: i64) -> Result<String> {
    let now_dt = db::parse_utc_timestamp(now)?;
    let next = db::parse_utc_timestamp(next_fire)?;
    let elapsed = now_dt.signed_duration_since(next).num_seconds();
    let to_skip = elapsed.div_euclid(interval_secs).saturating_add(1);
    // Cap the single advance (interval × skipped periods) so it stays within a representable
    // DateTime range and cannot overflow/panic the sweep.
    let add_secs = interval_secs.saturating_mul(to_skip).min(MAX_PERIOD_SECS);
    let next = next
        .checked_add_signed(ChronoDuration::seconds(add_secs))
        .unwrap_or(DateTime::<chrono::Utc>::MAX_UTC);
    Ok(next.to_rfc3339())
}

/// The automations a sweep pass may start, up to `batch_limit`: those due and not already running
/// here. A running check is skipped before the batch is cut, so a long check never takes a slot
/// from a waiting automation.
fn startable(due: Vec<Automation>, batch_limit: usize) -> Vec<Automation> {
    due.into_iter()
        .filter(|automation| !attempt_in_flight(&automation.id))
        .take(batch_limit)
        .collect()
}

/// Re-anchor active daily automations whose future firing was computed under a different host
/// timezone: the next firing is the chosen local time in the current timezone.
async fn reanchor_daily_automations(now: &str) -> Result<()> {
    let sql = format!(
        "SELECT {AUTOMATION_COLUMNS} FROM automations \
         WHERE status = 'active' AND kind = 'daily' AND next_fire_at > ?1"
    );
    let rows = store().conn.query(&sql, db::params![now]).await?;
    let now_dt = db::parse_utc_timestamp(now)?;
    for row in &rows {
        let automation = automation_from_row(row)?;
        let Some(raw_time) = automation.daily_time.as_deref() else {
            continue;
        };
        let Ok(time) = parse_daily_time(raw_time) else {
            continue;
        };
        let expected = next_daily_occurrence(&chrono::Local, now_dt, time);
        if db::parse_utc_timestamp(&automation.next_fire_at).ok() == Some(expected) {
            continue;
        }
        store()
            .conn
            .execute(
                "UPDATE automations SET next_fire_at = ?1 \
                 WHERE id = ?2 AND status = 'active' AND next_fire_at > ?3",
                db::params![expected.to_rfc3339(), automation.id.as_str(), now],
            )
            .await?;
    }
    Ok(())
}

/// Fire up to `batch_limit` due automations, continuing past individual failures so one bad
/// automation cannot block the rest of the sweep.
async fn run_automation_sweep(batch_limit: usize) -> Result<()> {
    let now = db::now();
    reanchor_daily_automations(&now).await?;
    let due = startable(due_automations(&now).await?, batch_limit);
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
pub async fn run_automation_sweep_loop() {
    loop {
        if !crate::shutdown::sleep_or_shutdown_or_drain(SWEEP_TICK).await {
            break;
        }
        // The assistant's automations wait until the assistant is configured.
        if !crate::config::assistant_can_run() {
            continue;
        }
        if let Err(e) = run_automation_sweep(50).await {
            tracing::warn!(error = %e, "automation sweep failed");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{FixedOffset, NaiveDate};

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
    async fn add_automation_enforces_active_cap() {
        crate::util::test::init_test_stores().await;
        let session = "cap-session";
        for i in 0..MAX_ACTIVE_AUTOMATIONS {
            let fire = format!("2099-01-01T00:00:{i:02}Z");
            add_automation(
                session,
                "alice",
                &format!("automation {i}"),
                Schedule::OneShot(fire.clone()),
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
            Schedule::OneShot("2099-01-01T00:01:00Z".to_string()),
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
            daily_time: None,
            next_fire_at: "2026-09-04T12:00:00+00:00".to_string(),
            unfinished_attempts: 0,
        }
    }

    #[test]
    fn list_line_puts_the_trigger_before_the_role_target() {
        let mut automation = trigger_automation();
        automation.role = Some("weather_watcher".to_string());
        automation.identifier = Some("main".to_string());
        automation.workspace = Some("personal:alice".to_string());
        let line = automation.list_line();
        let trigger_at = line.find(", trigger: weather ").expect("trigger");
        let target_at = line
            .find(
                ", addressed to custom role \"weather_watcher\" (branch \"main\") in personal:alice",
            )
            .expect("target");
        assert!(trigger_at < target_at, "got: {line}");

        automation.next_fire_at = "not-a-timestamp".to_string();
        assert!(
            automation
                .list_line()
                .contains("next fire: not-a-timestamp"),
            "a malformed fire time falls back to the raw value"
        );
    }

    fn ran(success: bool, detail: &str, output: &str, has_output: bool) -> ProgramOutcome {
        ProgramOutcome {
            success,
            detail: detail.to_string(),
            output: output.to_string(),
            has_output,
            stop: None,
        }
    }

    /// The retry rule is applied where the verdict is formed: a built-in reporting its own failure
    /// and a run the machine stopped are both *not* verdicts about the check, so the automation
    /// survives.
    #[tokio::test]
    async fn a_check_that_failed_to_run_is_retried_rather_than_deleted() {
        crate::util::test::init_management_test_stores().await;
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let ws = crate::workspace::test_ws(tmp.path());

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

        assert!(matches!(
            TriggerOutcome::from_run("check", ran(false, "exit status 2", "boom", true)),
            TriggerOutcome::Ran(_)
        ));
    }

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

    #[tokio::test]
    async fn a_builtin_the_owner_does_not_hold_is_refused_at_fire_time() {
        crate::util::test::init_management_test_stores().await;
        seed_owner("automation_builtin_guest").await;
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let ws = crate::workspace::test_ws(tmp.path());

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

    /// The recorded bit keeps the two namespaces apart: a check armed as a script stays a script,
    /// so one that has gone reports itself broken instead of firing the built-in of the same name.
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

        match run_trigger(&ws, crate::users::ADMIN_USER_NAME, &script("image_gen")).await {
            TriggerOutcome::Broken(reason) => {
                assert!(reason.contains("no longer usable"), "got: {reason}");
            }
            _ => panic!("a deleted script must report itself broken, not fire the built-in"),
        }
    }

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
            Schedule::Periodic(3600),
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

    #[tokio::test]
    async fn a_completed_check_resumes_the_periodic_schedule() {
        let session = "assistant:automation-resume-it";
        let automation = arm_periodic_trigger_automation(session, "automation-resume", 60).await;
        let mut rx = crate::agent::message_router::register_agent(session);
        let trigger = StoredTrigger::Tool(weather_trigger());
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
            Schedule::Periodic(period_secs),
            Some(weather_trigger()),
            None,
        )
        .await
        .expect("arm a periodic trigger automation")
    }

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
            Schedule::OneShot("2099-01-01T00:00:00Z".to_string()),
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

    async fn seed_owner(name: &str) -> &'static crate::users::UserStore {
        crate::util::test::init_management_test_stores().await;
        let store = crate::users::USER_STORE
            .get()
            .expect("user store initialized");
        store.add_user(name).await.unwrap();
        store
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

    #[tokio::test]
    async fn fire_plain_automation_delivers_its_text_and_terminalizes_the_one_shot() {
        crate::util::test::init_management_test_stores().await;
        let mut rx = crate::agent::message_router::register_agent("assistant:automation-plain-it");
        let automation = add_automation(
            "assistant:automation-plain-it",
            "automation-plain",
            "check the deploy",
            Schedule::OneShot("2099-01-01T00:00:00Z".to_string()),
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

    #[tokio::test]
    async fn fire_late_automation_says_the_firing_was_missed() {
        crate::util::test::init_management_test_stores().await;
        let session = "assistant:automation-late-it";
        let mut rx = crate::agent::message_router::register_agent(session);
        let automation = add_automation(
            session,
            "automation-late",
            "check the deploy",
            Schedule::Periodic(3600),
            None,
            None,
        )
        .await
        .unwrap();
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

    fn role_target(role: &str) -> AutomationTarget {
        AutomationTarget {
            role: role.to_string(),
            identifier: None,
            workspace: None,
        }
    }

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
            Schedule::OneShot("2099-01-01T00:00:00Z".to_string()),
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

    async fn point_at_workspace(automation: &mut Automation, workspace: &str) {
        automation.workspace = Some(workspace.to_string());
        store()
            .conn
            .execute(
                "UPDATE automations SET workspace = ?1 WHERE id = ?2",
                db::params![workspace, automation.id.as_str()],
            )
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn a_role_automation_refused_for_a_managed_workspace_reports_its_real_state() {
        crate::util::test::init_management_test_stores().await;
        crate::custom_role::create(
            "managed_refused_runner",
            "do the thing",
            &[],
            crate::custom_role::CustomRoleBehavior::Continuous,
        )
        .await
        .unwrap();
        let managed = crate::util::test::managed_workspace(
            "automation-managed-refused",
            "automation_managed_ws",
        )
        .await;
        let session = "assistant:automation-managed-refused";
        let nested =
            crate::stored_workspace_path(std::path::Path::new(&managed.path)).join("inner");
        std::fs::create_dir_all(&nested).unwrap();
        let err = add_automation(
            session,
            crate::users::ADMIN_USER_NAME,
            "run inside",
            Schedule::OneShot("2099-01-01T00:00:00Z".to_string()),
            None,
            Some(AutomationTarget {
                role: "managed_refused_runner".to_string(),
                identifier: None,
                workspace: Some(nested.to_string_lossy().into_owned()),
            }),
        )
        .await
        .expect_err("a directory inside a managed workspace is refused at arm time");
        assert!(
            err.downcast_ref::<crate::launch::ManagedWorkspaceEntry>()
                .is_some(),
            "{err}"
        );
        let mut rx = crate::agent::message_router::register_agent(session);
        let target = || AutomationTarget {
            role: "managed_refused_runner".to_string(),
            identifier: None,
            workspace: None,
        };

        let mut one_shot = add_automation(
            session,
            crate::users::ADMIN_USER_NAME,
            "run once",
            Schedule::OneShot("2099-01-01T00:00:00Z".to_string()),
            None,
            Some(target()),
        )
        .await
        .unwrap();
        point_at_workspace(&mut one_shot, &managed.name).await;
        fire_automation(&one_shot).await.unwrap();
        let notice = next_notice(&mut rx).await;
        assert!(
            notice.content.contains("marked fired") && !notice.content.contains("stays armed"),
            "a refused one-shot is fired, not left armed: {}",
            notice.content
        );
        assert_eq!(
            automation_status(&one_shot.id).await,
            "fired",
            "the one-shot is marked fired and its record survives"
        );

        let mut periodic = add_automation(
            session,
            crate::users::ADMIN_USER_NAME,
            "run often",
            Schedule::Periodic(3600),
            None,
            Some(target()),
        )
        .await
        .unwrap();
        point_at_workspace(&mut periodic, &managed.name).await;
        fire_automation(&periodic).await.unwrap();
        let notice = next_notice(&mut rx).await;
        assert!(
            notice.content.contains("stays armed") && !notice.content.contains("marked fired"),
            "a refused periodic automation stays armed for its next period: {}",
            notice.content
        );
        assert_eq!(
            automation_status(&periodic.id).await,
            "active",
            "the periodic automation survives its refusal"
        );
        crate::agent::message_router::unregister_agent(session);
    }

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
            Schedule::OneShot("2099-01-01T00:00:00Z".to_string()),
            None,
            Some(role_target("automation_cleanup")),
        )
        .await
        .unwrap();
        let plain = add_automation(
            "assistant:automation-cleanup-it",
            "automation-cleanup-user",
            "two",
            Schedule::OneShot("2099-01-01T00:00:00Z".to_string()),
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
        assert_eq!(
            delete_automations_for_role("automation_cleanup")
                .await
                .unwrap(),
            0
        );
    }

    #[test]
    fn parse_daily_time_accepts_strict_hh_mm_only() {
        for valid in ["00:00", "09:00", "23:59"] {
            assert!(parse_daily_time(valid).is_ok(), "{valid}");
        }
        for invalid in ["9:00", "25:00", "09:60", "0900", "09:00:00"] {
            let err = parse_daily_time(invalid).unwrap_err().to_string();
            assert!(err.contains("Invalid daily time"), "{invalid}: got {err}");
        }
    }

    #[derive(Clone)]
    struct TestZone {
        before: FixedOffset,
        after: FixedOffset,
        transition: DateTime<Utc>,
    }

    impl TestZone {
        fn offset_at(&self, utc: DateTime<Utc>) -> FixedOffset {
            if utc < self.transition {
                self.before
            } else {
                self.after
            }
        }

        fn valid_offsets(&self, local: &NaiveDateTime) -> Vec<(DateTime<Utc>, FixedOffset)> {
            let mut valid = Vec::new();
            for offset in [self.before, self.after] {
                let Some(candidate) = offset.from_local_datetime(local).single() else {
                    continue;
                };
                let utc = candidate.with_timezone(&Utc);
                if self.offset_at(utc) == offset {
                    valid.push((utc, offset));
                }
            }
            valid.sort_by_key(|(utc, _)| *utc);
            valid.dedup_by_key(|(utc, _)| *utc);
            valid
        }
    }

    impl TimeZone for TestZone {
        type Offset = FixedOffset;

        fn from_offset(offset: &Self::Offset) -> Self {
            Self {
                before: *offset,
                after: *offset,
                transition: DateTime::<Utc>::UNIX_EPOCH,
            }
        }

        fn offset_from_local_date(&self, local: &NaiveDate) -> LocalResult<Self::Offset> {
            self.offset_from_local_datetime(&local.and_time(NaiveTime::MIN))
        }

        fn offset_from_local_datetime(&self, local: &NaiveDateTime) -> LocalResult<Self::Offset> {
            let valid = self.valid_offsets(local);
            match valid.as_slice() {
                [] => LocalResult::None,
                [(_, offset)] => LocalResult::Single(*offset),
                [(_, earliest), .., (_, latest)] => LocalResult::Ambiguous(*earliest, *latest),
            }
        }

        fn offset_from_utc_date(&self, utc: &NaiveDate) -> Self::Offset {
            self.offset_from_utc_datetime(&utc.and_time(NaiveTime::MIN))
        }

        fn offset_from_utc_datetime(&self, utc: &NaiveDateTime) -> Self::Offset {
            self.offset_at(utc.and_utc())
        }
    }

    fn test_zone(before_hours: i32, after_hours: i32, transition: DateTime<Utc>) -> TestZone {
        TestZone {
            before: FixedOffset::east_opt(before_hours * 3600).unwrap(),
            after: FixedOffset::east_opt(after_hours * 3600).unwrap(),
            transition,
        }
    }

    fn utc_at(year: i32, month: u32, day: u32, hour: u32, minute: u32) -> DateTime<Utc> {
        Utc.with_ymd_and_hms(year, month, day, hour, minute, 0)
            .unwrap()
    }

    #[test]
    fn daily_time_in_a_spring_forward_gap_fires_at_the_first_valid_instant() {
        // 2026-03-08 02:00 EST (UTC-5) jumps to 03:00 EDT (UTC-4).
        let zone = test_zone(-5, -4, utc_at(2026, 3, 8, 7, 0));
        let time = NaiveTime::from_hms_opt(2, 30, 0).unwrap();
        let now = utc_at(2026, 3, 8, 6, 0);
        let first = next_daily_occurrence(&zone, now, time);
        assert_eq!(
            first,
            utc_at(2026, 3, 8, 7, 0),
            "a nonexistent 02:30 fires at the first valid instant after the gap"
        );
        let next = next_daily_occurrence(&zone, first, time);
        assert_eq!(next, utc_at(2026, 3, 9, 6, 30), "then advances to tomorrow");
    }

    #[test]
    fn daily_time_in_a_fall_back_fold_fires_once_at_its_first_occurrence() {
        // 2026-11-01 02:00 EDT (UTC-4) falls back to 01:00 EST (UTC-5).
        let zone = test_zone(-4, -5, utc_at(2026, 11, 1, 6, 0));
        let time = NaiveTime::from_hms_opt(1, 30, 0).unwrap();
        let now = utc_at(2026, 11, 1, 4, 0);
        let first = next_daily_occurrence(&zone, now, time);
        assert_eq!(
            first,
            utc_at(2026, 11, 1, 5, 30),
            "an ambiguous 01:30 fires at its first occurrence"
        );
        let next = next_daily_occurrence(&zone, first, time);
        assert_eq!(
            next,
            utc_at(2026, 11, 2, 6, 30),
            "then advances to tomorrow"
        );
        let during_second_occurrence = utc_at(2026, 11, 1, 6, 15);
        assert_eq!(
            next_daily_occurrence(&zone, during_second_occurrence, time),
            next,
            "the second occurrence must not fire again"
        );
    }

    #[test]
    fn next_daily_fire_is_future_and_parseable() {
        let now = db::now();
        let next = next_daily_fire(&now, "09:00").unwrap();
        let now = db::parse_utc_timestamp(&now).unwrap();
        let next = db::parse_utc_timestamp(&next).unwrap();
        let delta = next.signed_duration_since(now);
        assert!(delta > ChronoDuration::zero(), "must be in the future");
        assert!(
            delta <= ChronoDuration::hours(25),
            "must be within a day, got {delta}"
        );
    }

    #[tokio::test]
    async fn daily_automation_arms_and_lists_with_local_time() {
        crate::util::test::init_test_stores().await;
        let session = "daily-arm-session";
        let automation = add_automation(
            session,
            "alice",
            "morning check",
            Schedule::Daily("09:00".to_string()),
            None,
            None,
        )
        .await
        .unwrap();
        assert_eq!(automation.kind, "daily");
        assert_eq!(automation.daily_time.as_deref(), Some("09:00"));
        assert_eq!(automation.schedule_label(), "daily at 09:00 local");
        let next = db::parse_utc_timestamp(&automation.next_fire_at).unwrap();
        assert!(next > db::parse_utc_timestamp(&db::now()).unwrap());
        assert_eq!(
            next.with_timezone(&chrono::Local)
                .format("%H:%M")
                .to_string(),
            "09:00"
        );
        let listed = list_automations(session).await.unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].schedule_label(), "daily at 09:00 local");
    }

    #[tokio::test]
    async fn missed_daily_automation_fires_once_and_advances_past_missed_days() {
        crate::util::test::init_management_test_stores().await;
        let session = "assistant:automation-daily-missed-it";
        let mut rx = crate::agent::message_router::register_agent(session);
        let automation = add_automation(
            session,
            "automation-daily-missed",
            "daily check",
            Schedule::Daily("09:00".to_string()),
            None,
            None,
        )
        .await
        .unwrap();
        store()
            .conn
            .execute(
                "UPDATE automations SET next_fire_at = ?1 WHERE id = ?2",
                db::params!["2020-01-01T09:00:00Z", automation.id.as_str()],
            )
            .await
            .unwrap();
        let due = due_automations(&db::now()).await.unwrap();
        let stored = due
            .iter()
            .find(|candidate| candidate.id == automation.id)
            .expect("the daily automation must be due");

        fire_automation(stored).await.unwrap();

        let job = next_notice(&mut rx).await;
        crate::agent::message_router::unregister_agent(session);
        assert!(job.content.contains("MISSED"), "{}", job.content);
        let stored = active_automation(session, &automation.id).await;
        assert_eq!(stored.daily_time.as_deref(), Some("09:00"));
        let next = db::parse_utc_timestamp(&stored.next_fire_at).unwrap();
        assert!(next > db::parse_utc_timestamp(&db::now()).unwrap());
        assert!(
            !is_due(&automation.id).await,
            "missed days are not replayed"
        );
    }

    #[tokio::test]
    async fn advancing_a_daily_automation_clears_retry_state() {
        crate::util::test::init_test_stores().await;
        let session = "daily-advance-session";
        let automation = add_automation(
            session,
            "alice",
            "daily",
            Schedule::Daily("09:00".to_string()),
            None,
            None,
        )
        .await
        .unwrap();
        store()
            .conn
            .execute(
                "UPDATE automations SET retry_at = ?1, unfinished_attempts = 2 WHERE id = ?2",
                db::params!["2099-01-01T00:00:00+00:00", automation.id.as_str()],
            )
            .await
            .unwrap();
        let stored = active_automation(session, &automation.id).await;
        let now = db::now();
        advance_automation_state(&stored, &now).await.unwrap();
        let advanced = active_automation(session, &automation.id).await;
        assert!(automation_retry_at(&automation.id).await.is_none());
        assert_eq!(advanced.unfinished_attempts, 0);
        assert_eq!(
            advanced.next_fire_at,
            next_daily_fire(&now, "09:00").unwrap()
        );
        let missing_time = Automation {
            daily_time: None,
            ..stored
        };
        let err = advance_automation_state(&missing_time, &now)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("has no valid daily_time"),
            "got: {err}"
        );
        let no_interval = Automation {
            kind: "periodic".to_string(),
            interval_seconds: None,
            ..missing_time
        };
        let err = advance_automation_state(&no_interval, &now)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("has no valid interval"),
            "got: {err}"
        );
    }

    #[tokio::test]
    async fn reanchor_restores_a_daily_automations_local_time() {
        crate::util::test::init_test_stores().await;
        let session = "daily-reanchor-session";
        let automation = add_automation(
            session,
            "alice",
            "daily",
            Schedule::Daily("09:00".to_string()),
            None,
            None,
        )
        .await
        .unwrap();
        store()
            .conn
            .execute(
                "UPDATE automations SET next_fire_at = ?1 WHERE id = ?2",
                db::params!["2099-01-01T00:00:00+00:00", automation.id.as_str()],
            )
            .await
            .unwrap();
        let now = db::now();
        reanchor_daily_automations(&now).await.unwrap();
        let stored = active_automation(session, &automation.id).await;
        assert_eq!(stored.next_fire_at, next_daily_fire(&now, "09:00").unwrap());
    }
}
