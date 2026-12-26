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

/// Read automations matching a literal `WHERE ... ORDER BY ...` suffix.
async fn select_automations(
    where_and_order: &str,
    params: impl db::IntoParams + Send + 'static,
) -> Result<Vec<Automation>> {
    let sql = format!("SELECT {AUTOMATION_COLUMNS} FROM automations {where_and_order}");
    store()
        .conn
        .query_map_strict(&sql, params, automation_from_row)
        .await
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
        anyhow::ensure!(
            !crate::targets::branch_name_conflict(id, &target.role).await?,
            "the branch name '{id}' is already taken by another conversation"
        );
    }
    let workspace = match target
        .workspace
        .map(|w| w.trim().to_string())
        .filter(|w| !w.is_empty())
    {
        None => None,
        Some(raw) => {
            let resolved = crate::users::resolve_workspace(&raw)
                .await?
                .ok_or_else(|| anyhow::anyhow!("no workspace or folder named '{raw}'"))?;
            anyhow::ensure!(
                crate::workspace::get_by_name(&resolved.name)
                    .await?
                    .is_none(),
                "usage: a role-addressed automation cannot run in managed workspace '{}' — a \
                 managed workspace is entered only through its Manager",
                resolved.name
            );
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

/// Create a new automation for an owner conversation.
///
/// At most [`MAX_ACTIVE_AUTOMATIONS`] may be active per session. The owner conversation (the
/// account's Assistant, or the addressed custom role) is created immediately.
///
/// `target` addresses the automation to a custom role: administrator only, and its text IS the
/// role's launch message.
#[expect(clippy::too_many_lines)]
pub(crate) async fn add_automation(
    user_name: &str,
    text: &str,
    schedule: Schedule,
    trigger: Option<Trigger>,
    target: Option<AutomationTarget>,
) -> Result<Automation> {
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

    let id = crate::generate_id();
    let created_at = db::now();
    let user_owned = user_name.to_string();
    let text_owned = text.to_string();
    let role_owned = role.clone();
    let workspace_owned = workspace.clone();
    let id_owned = id.clone();
    let created_owned = created_at.clone();
    let next_fire_owned = next_fire_at.clone();
    let daily_owned = daily_time.clone();
    let trigger_owned = encoded_trigger.clone();
    let identifier_owned = identifier.clone();
    // The owner conversation appears immediately, in the same transaction as the automation row:
    // a Continuous role's role conversation IS the firing target; a OneOff role resolves every
    // firing into a fresh `role-run`, so the owner is the account's Assistant.
    let session_id = crate::db::write_tx(&store().conn, move |tx| {
        let user_owned = user_owned.clone();
        let text_owned = text_owned.clone();
        let role_owned = role_owned.clone();
        let workspace_owned = workspace_owned.clone();
        let id_owned = id_owned.clone();
        let created_owned = created_owned.clone();
        let next_fire_owned = next_fire_owned.clone();
        let daily_owned = daily_owned.clone();
        let trigger_owned = trigger_owned.clone();
        let identifier_owned = identifier_owned.clone();
        Box::pin(async move {
            let owner = if let Some(role_name) = role_owned.as_deref() {
                let one_off = crate::custom_role::get_tx(tx, role_name)
                    .await?
                    .is_some_and(|role| {
                        role.behavior == crate::custom_role::CustomRoleBehavior::OneOff
                    });
                if one_off {
                    crate::conversations::ensure_named_tx(
                        tx,
                        &crate::conversations::NewConversation::new(
                            crate::conversations::Kind::Assistant,
                        )
                        .account(user_owned.as_str()),
                    )
                    .await?
                } else {
                    crate::conversations::ensure_named_tx(
                        tx,
                        &crate::conversations::NewConversation::new(
                            crate::conversations::Kind::Role,
                        )
                        .role(role_name)
                        .workspace(workspace_owned.clone().unwrap_or_else(|| {
                            crate::users::personal_workspace_name(&user_owned)
                        }))
                        .account(user_owned.as_str()),
                    )
                    .await?
                }
            } else {
                crate::conversations::ensure_named_tx(
                    tx,
                    &crate::conversations::NewConversation::new(
                        crate::conversations::Kind::Assistant,
                    )
                    .account(user_owned.as_str()),
                )
                .await?
            };
            let rows = tx
                .query(
                    "SELECT COUNT(*) FROM automations WHERE session_id = ?1 AND status = 'active'",
                    db::params![owner.id.as_str()],
                )
                .await?;
            let count: i64 = rows.first().map(|r| r.get(0)).transpose()?.unwrap_or(0);
            anyhow::ensure!(
                count < MAX_ACTIVE_AUTOMATIONS,
                "Automation limit reached (maximum {MAX_ACTIVE_AUTOMATIONS} active automations): remove one with the `automations` tool's `remove` action before adding another"
            );
            tx.execute(
                "INSERT INTO automations \
                 (id, session_id, user_name, kind, text, interval_seconds, daily_time, next_fire_at, status, created_at, trigger, role, identifier, workspace) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 'active', ?9, ?10, ?11, ?12, ?13)",
                db::params![
                    id_owned.as_str(),
                    owner.id.as_str(),
                    user_owned.as_str(),
                    kind,
                    text_owned.as_str(),
                    interval_secs,
                    daily_owned.as_deref(),
                    next_fire_owned.as_str(),
                    created_owned.as_str(),
                    trigger_owned.as_deref(),
                    role_owned.as_deref(),
                    identifier_owned.as_deref(),
                    workspace_owned.as_deref(),
                ],
            )
            .await?;
            Ok::<String, anyhow::Error>(owner.id)
        })
    })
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

/// List the active automations for a user across all their sessions, ordered by next fire time —
/// the user-wide view backing the Assistant's system-prompt automation snapshot.
pub(crate) async fn list_user_automations(user_name: &str) -> Result<Vec<Automation>> {
    select_automations(
        "WHERE user_name = ?1 AND status = 'active' ORDER BY next_fire_at ASC",
        db::params![user_name],
    )
    .await
}

/// Remove one active automation belonging to `owner_account`, whatever conversation owns it (an
/// Assistant or a custom role's own conversation).
pub(crate) async fn remove_user_automation(
    owner_account: &str,
    id: &str,
) -> Result<Option<Automation>> {
    let Some(automation) = select_automations(
        "WHERE id = ?1 AND user_name = ?2 AND status = 'active'",
        db::params![id, owner_account],
    )
    .await?
    .pop() else {
        return Ok(None);
    };
    // The SELECT and the UPDATE are separate statements, so a concurrent second removal can pass
    // the SELECT too and report it twice; the UPDATE is idempotent, so the duplicate report is not
    // a wrong outcome.
    mark_automation_removed(&automation).await?;
    Ok(Some(automation))
}

/// Soft-delete an automation regardless of status (idempotent).
async fn mark_automation_removed(automation: &Automation) -> Result<()> {
    let conn = &store().conn;
    let automation = automation.clone();
    crate::db::write_tx(conn, move |tx| {
        let automation = automation.clone();
        Box::pin(async move { mark_automation_removed_tx(tx, &automation).await })
    })
    .await
}

/// The due automations at `now`, ordered by next fire time: every due occurrence whose retry
/// cool-down, if it is waiting for one, has passed. The read and each state advance are separate
/// statements, so an overlapping sweep can fire the same automation twice; a triggered one's
/// attempt slot makes a duplicate firing while the first attempt is in flight a no-op.
async fn due_automations(now: &str) -> Result<Vec<Automation>> {
    select_automations(
        "WHERE status = 'active' AND next_fire_at <= ?1 \
         AND (retry_at IS NULL OR retry_at <= ?1) \
         ORDER BY next_fire_at ASC",
        db::params![now],
    )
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

/// The workspace an automation's owner conversation runs in.
fn owner_workspace(automation: &Automation) -> String {
    automation
        .workspace
        .clone()
        .unwrap_or_else(|| crate::users::personal_workspace_name(&automation.user_name))
}

/// The owner conversation a notification row is addressed to, inside `tx`: every role-addressed
/// automation routes through [`fire_custom_role_automation`] instead.
async fn notification_target_tx(
    tx: &crate::db::TxGuard<'_>,
    automation: &Automation,
) -> Result<crate::conversations::Conversation> {
    crate::agent_messages::assistant_conversation_tx(tx, &automation.user_name).await
}

/// Insert an automation notice into its owner's conversation inside `tx`; returns the conversation
/// id to wake after commit.
async fn insert_notification_tx(
    tx: &crate::db::TxGuard<'_>,
    automation: &Automation,
    content: String,
) -> Result<String> {
    let workspace = owner_workspace(automation);
    let target = notification_target_tx(tx, automation).await?;
    let message = crate::agent_messages::NewMessage::new(
        target.id.clone(),
        crate::agent_messages::user_sender(&automation.user_name),
        content,
    )
    .request(true)
    .workspace(workspace)
    .account(&automation.user_name);
    crate::agent_messages::insert_tx(tx, &message).await?;
    Ok(target.id)
}

/// Insert a role-automation refusal notice (`is_request = false`) into the owner's Assistant inside
/// `tx`; returns the conversation id to wake after commit.
async fn insert_role_notice_tx(
    tx: &crate::db::TxGuard<'_>,
    automation: &Automation,
    role: &str,
    reason: &str,
    outcome: &str,
) -> Result<String> {
    let workspace_line = match &automation.workspace {
        Some(workspace) => format!(" in {workspace}"),
        None => String::new(),
    };
    let content = crate::prompt::substitute(
        &crate::prompt::load_prompt("automation_role_notice.md"),
        &[
            ("{{text}}", &automation.text),
            ("{{role}}", role),
            ("{{workspace_line}}", &workspace_line),
            ("{{reason}}", reason),
            ("{{outcome}}", outcome),
        ],
    );
    let (conv_id, _) =
        crate::agent_messages::insert_notice_tx(tx, &automation.user_name, content).await?;
    Ok(conv_id)
}

/// The outcome line a role-automation refusal notice names.
const ARMED_OUTCOME: &str =
    "The automation stays armed and will fire again at its next scheduled time.";
const FIRED_OUTCOME: &str = "The automation was marked fired and will not fire again.";
const REMOVED_OUTCOME: &str = "The automation was removed.";

/// Refuse one role-automation firing: a notice to the owner's Assistant naming `reason`, and the
/// automation removed (`remove`) or advanced to its next scheduled firing. Returns the conversation
/// id to wake after commit.
async fn refuse_role_automation_tx(
    tx: &crate::db::TxGuard<'_>,
    automation: &Automation,
    role: &str,
    reason: &str,
    remove: bool,
) -> Result<String> {
    let outcome = if remove {
        REMOVED_OUTCOME
    } else if automation.kind == "one-shot" {
        FIRED_OUTCOME
    } else {
        ARMED_OUTCOME
    };
    let wake = insert_role_notice_tx(tx, automation, role, reason, outcome).await?;
    if remove {
        mark_automation_removed_tx(tx, automation).await?;
    } else {
        advance_automation_state_tx(tx, automation, &db::now()).await?;
    }
    Ok(wake)
}

/// Wake the custom role an automation is addressed to, with its text as the launch message.
async fn fire_custom_role_automation(automation: &Automation) -> Result<()> {
    let role = automation.role.as_deref().unwrap_or_default().to_string();
    let conn = &crate::session::store().conn;
    let automation = automation.clone();
    let wake = crate::db::write_tx(conn, move |tx| {
        let automation = automation.clone();
        let role = role.clone();
        Box::pin(async move {
            let role_exists = crate::custom_role::get_tx(tx, &role).await?.is_some();
            if !role_exists {
                return refuse_role_automation_tx(
                    tx,
                    &automation,
                    &role,
                    "the custom role no longer exists",
                    true,
                )
                .await;
            }
            let managed_workspace = match automation.workspace.as_deref() {
                Some(workspace) => !tx
                    .query(
                        "SELECT 1 FROM workspaces WHERE name = ?1 LIMIT 1",
                        db::params![workspace],
                    )
                    .await?
                    .is_empty(),
                None => false,
            };
            if managed_workspace {
                let workspace_name = automation.workspace.as_deref().unwrap_or_default();
                let reason = format!(
                    "a role-addressed automation cannot run in managed workspace \
                     '{workspace_name}' — a managed workspace is entered only through its Manager"
                );
                return refuse_role_automation_tx(tx, &automation, &role, &reason, false).await;
            }
            let workspace = owner_workspace(&automation);
            let target = match crate::targets::resolve_tx(
                tx,
                &crate::targets::Target::Role {
                    role: role.clone(),
                    branch: automation.identifier.clone(),
                    workspace: workspace.clone(),
                    account: automation.user_name.clone(),
                },
            )
            .await
            {
                Ok(target) => target,
                // The branch name was claimed by another conversation: a permanent refusal, not a
                // retry on every sweep tick — the owner is told and the automation removed.
                Err(e) if crate::targets::is_name_taken(&e) => {
                    let reason = format!(
                        "the branch name '{}' is already taken by another conversation",
                        automation.identifier.as_deref().unwrap_or_default()
                    );
                    return refuse_role_automation_tx(tx, &automation, &role, &reason, true).await;
                }
                Err(e) => return Err(e),
            };
            let missed = is_missed_firing(&db::now(), &automation.next_fire_at);
            let text = if missed {
                automation_line(&automation, &Timing::Missed)
            } else {
                automation.text.clone()
            };
            let message = crate::agent_messages::NewMessage::new(
                target.id.clone(),
                crate::agent_messages::user_sender(&automation.user_name),
                text,
            )
            .request(true)
            .workspace(workspace)
            .account(&automation.user_name);
            crate::agent_messages::insert_tx(tx, &message).await?;
            advance_automation_state_tx(tx, &automation, &db::now()).await?;
            Ok(target.id)
        })
    })
    .await?;
    crate::agent_messages::wake(&wake);
    Ok(())
}

/// Deliver a plain notice and advance its state in one transaction.
async fn fire_plain_automation(automation: &Automation, missed: bool) -> Result<()> {
    let now = db::now();
    let content = automation_line(automation, &trigger_timing(automation, missed, false));
    let conn = &crate::session::store().conn;
    let automation = automation.clone();
    let wake = crate::db::write_tx(conn, move |tx| {
        let automation = automation.clone();
        let content = content.clone();
        let now = now.clone();
        Box::pin(async move {
            let target = insert_notification_tx(tx, &automation, content).await?;
            advance_automation_state_tx(tx, &automation, &now).await?;
            Ok(target)
        })
    })
    .await?;
    crate::agent_messages::wake(&wake);
    Ok(())
}

/// Mark an automation removed inside the caller's transaction.
async fn mark_automation_removed_tx(
    tx: &crate::db::TxGuard<'_>,
    automation: &Automation,
) -> Result<()> {
    tx.execute(
        "UPDATE automations SET status = 'removed' WHERE id = ?1 AND session_id = ?2",
        db::params![automation.id.as_str(), automation.session_id.as_str()],
    )
    .await?;
    Ok(())
}

/// Advance an automation's stored state inside the caller's transaction.
async fn advance_automation_state_tx(
    tx: &crate::db::TxGuard<'_>,
    automation: &Automation,
    now: &str,
) -> Result<()> {
    if automation.kind == "one-shot" {
        tx.execute(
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
    tx.execute(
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
    let Some(held) = entitlement
        .tools()
        .into_iter()
        .find(|held| held.name() == tool)
    else {
        return Err(no_longer_available(tool));
    };
    if !held.is_advertised() {
        // A tool the set holds but this machine cannot serve now is waited for — the third attempt
        // in a row tells the owner once.
        return Err(TriggerOutcome::unfinished(
            tool,
            "the tool is not available on this machine right now",
        ));
    }
    // The arguments the arming path accepted are the ones stored: a release that changed a tool's
    // parameters leaves a call that can never run, which is the same fact about the check a
    // script's changed arguments are — not a run that failed.
    crate::tools::automations::refuse_unusable_arguments(
        held.as_ref(),
        &serde_json::Value::Object(trigger.args.clone()),
        "a stored check's arguments are fixed when it is armed",
    )
    .map_err(|error| arguments_no_longer_fit(tool, &error))?;
    Ok(TriggerTool::Builtin(held))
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
    if matches!(&outcome, TriggerOutcome::Unfinished) {
        return defer_trigger_attempt(automation, trigger).await;
    }
    let remove = matches!(&outcome, TriggerOutcome::Ran(run) if !run.success)
        || matches!(&outcome, TriggerOutcome::Broken(_));
    let content_none = if remove {
        None
    } else {
        trigger_notification(automation, trigger, &outcome, None, missed)
    };
    let content_removed = if remove {
        trigger_notification(automation, trigger, &outcome, Some(&Ok(())), missed)
    } else {
        None
    };
    let content_failed = if remove {
        trigger_notification(
            automation,
            trigger,
            &outcome,
            Some(&Err(anyhow::anyhow!("the automation removal failed"))),
            missed,
        )
    } else {
        None
    };
    let now = db::now();
    let conn = &crate::session::store().conn;
    let automation = automation.clone();
    let wake_target = crate::db::write_tx(conn, move |tx| {
        let automation = automation.clone();
        let content_none = content_none.clone();
        let content_removed = content_removed.clone();
        let content_failed = content_failed.clone();
        let now = now.clone();
        Box::pin(async move {
            let deletion = if remove {
                Some(mark_automation_removed_tx(tx, &automation).await)
            } else {
                None
            };
            // The notification and the state advance commit together: a crash can neither replay
            // the report nor lose it. The advance runs even when removal failed, so a failed or
            // broken check moves on rather than re-notifying every sweep.
            let content = match &deletion {
                Some(Ok(())) => content_removed,
                Some(Err(_)) => content_failed,
                None => content_none,
            };
            let mut wake_target = None;
            if let Some(content) = content {
                wake_target = Some(insert_notification_tx(tx, &automation, content).await?);
            }
            if !matches!(deletion, Some(Ok(()))) {
                advance_automation_state_tx(tx, &automation, &now).await?;
            }
            Ok(wake_target)
        })
    })
    .await?;
    if let Some(target) = wake_target {
        crate::agent_messages::wake(&target);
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
    let conn = &crate::session::store().conn;
    let automation = automation.clone();
    let trigger = trigger.clone();
    let wake_target = crate::db::write_tx(conn, move |tx| {
        let automation = automation.clone();
        let trigger = trigger.clone();
        let retry_at = retry_at.clone();
        Box::pin(async move {
            let changed = tx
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
                return Ok(None);
            }
            // The counter is what makes the notice one-time, so it is written before the notice
            // goes out: a crash in the gap loses one notice rather than repeating it.
            let mut wake_target = None;
            if attempt == UNFINISHED_NOTICE_ATTEMPTS {
                let content = crate::prompt::substitute(
                    &crate::prompt::load_prompt("automation_trigger_unfinished.md"),
                    &[
                        ("{{text}}", &automation.text),
                        ("{{trigger}}", &trigger.render()),
                    ],
                );
                wake_target = Some(insert_notification_tx(tx, &automation, content).await?);
            }
            Ok(wake_target)
        })
    })
    .await?;
    if let Some(target) = wake_target {
        crate::agent_messages::wake(&target);
    }
    Ok(())
}

/// Decide the delivery for a finished evaluation: `None` stays silent; `Some` is the rendered
/// `<automation-notification>` with the text, the trigger, the status line, the deletion note and
/// the check's output. `deletion` carries the result of [`mark_automation_removed_tx`], `None` when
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
                    crate::util::TOOL_OUTPUT_BUDGET_CHARS,
                    "check output",
                )
            } else if outcome.has_output {
                // Escape-only output: reported, so it woke the assistant, but nothing readable
                // survives the ANSI strip — the notice must not call that "no output".
                "(output was not printable)".to_string()
            } else {
                "(no output)".to_string()
            };
            (status, format!("\n{shown}"))
        }
        TriggerOutcome::Broken(reason) => {
            (format!("The check could not run: {reason}."), String::new())
        }
        // A built-in tool has no program to exit: it reports in words, and the notice says so
        // rather than inventing a status the tool never gave.
        TriggerOutcome::Answered(answer) => (
            "The check reported:".to_string(),
            format!(
                "\n{}",
                crate::util::truncate_sandwich(
                    answer,
                    crate::util::TOOL_OUTPUT_BUDGET_CHARS,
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
    let hour: u32 = raw[..2].parse()?;
    let minute: u32 = raw[3..].parse()?;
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
    let automations = select_automations(
        "WHERE status = 'active' AND kind = 'daily' AND next_fire_at > ?1",
        db::params![now],
    )
    .await?;
    let now_dt = db::parse_utc_timestamp(now)?;
    for automation in &automations {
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

    fn sample_automation() -> Automation {
        Automation {
            id: "a1".into(),
            session_id: "s1".into(),
            user_name: "admin".into(),
            kind: "daily".into(),
            text: "say hello".into(),
            trigger: None,
            role: None,
            identifier: None,
            workspace: None,
            interval_seconds: None,
            daily_time: Some("09:00".into()),
            next_fire_at: "2026-01-02T09:00:00Z".into(),
            unfinished_attempts: 0,
        }
    }

    #[test]
    fn trigger_encoding_and_decoding_round_trips() {
        let mut args = serde_json::Map::new();
        args.insert("cmd".to_string(), serde_json::json!("echo hi"));
        let trigger = Trigger {
            tool: "shell".to_string(),
            args,
            builtin: true,
            entitled_by_role: Some("qa".to_string()),
        };
        let encoded = trigger.encode();
        let decoded = StoredTrigger::decode(&encoded);
        assert_eq!(decoded.render(), trigger.render());
        assert!(decoded.render().contains("shell"));
        assert!(decoded.render().contains("echo hi"));
        let empty = Trigger {
            tool: "read".to_string(),
            args: serde_json::Map::new(),
            builtin: true,
            entitled_by_role: None,
        };
        assert_eq!(empty.render(), "read");
        assert_eq!(
            StoredTrigger::decode("not json").render(),
            "(unreadable stored check)"
        );
    }

    #[test]
    fn daily_time_parsing_accepts_only_hh_mm() {
        assert_eq!(
            parse_daily_time("09:30").unwrap(),
            NaiveTime::from_hms_opt(9, 30, 0).unwrap()
        );
        for bad in ["9:30", "24:00", "12:60", "noon", "09:3"] {
            assert!(parse_daily_time(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn next_daily_fire_is_strictly_after_now() {
        let now = "2026-01-01T00:00:00Z";
        let next = next_daily_fire(now, "12:00").unwrap();
        let next_dt = db::parse_utc_timestamp(&next).unwrap();
        let now_dt = db::parse_utc_timestamp(now).unwrap();
        assert!(next_dt > now_dt);
        assert!(next_dt <= now_dt + ChronoDuration::hours(25));
        assert_eq!(
            next_dt
                .with_timezone(&chrono::Local)
                .format("%H:%M")
                .to_string(),
            "12:00"
        );
    }

    #[test]
    fn format_fire_time_reports_local_and_utc() {
        let text = format_fire_time("2026-01-01T12:34:56Z").unwrap();
        assert!(text.contains("2026-01-01 12:34:56"), "{text}");
        assert!(text.contains("UTC"), "{text}");
        assert!(format_fire_time("not a time").is_err());
    }

    #[test]
    fn automation_list_line_includes_schedule_trigger_and_role_target() {
        let mut automation = sample_automation();
        automation.trigger = Some(StoredTrigger::Tool(Trigger {
            tool: "read".to_string(),
            args: serde_json::Map::new(),
            builtin: true,
            entitled_by_role: None,
        }));
        automation.role = Some("qa".to_string());
        automation.identifier = Some("branch".to_string());
        automation.workspace = Some("personal:admin".to_string());
        let line = automation.list_line();
        assert!(
            line.starts_with("- a1, daily at 09:00 local, say hello, next fire: "),
            "{line}"
        );
        assert!(line.contains(", trigger: read"), "{line}");
        assert!(
            line.contains("addressed to custom role \"qa\" (branch \"branch\") in personal:admin"),
            "{line}"
        );
        automation.daily_time = None;
        automation.interval_seconds = Some(60);
        assert_eq!(automation.schedule_label(), "daily (every 60 seconds)");
    }

    #[tokio::test]
    async fn schedules_refuse_bad_intervals_and_past_times() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let err = add_automation(
            crate::users::ADMIN_USER_NAME,
            "t",
            Schedule::Periodic(1),
            None,
            None,
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.contains("at least 5"), "{err}");
        let err = add_automation(
            crate::users::ADMIN_USER_NAME,
            "t",
            Schedule::OneShot("2000-01-01T00:00:00Z".to_string()),
            None,
            None,
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.contains("past"), "{err}");
    }

    #[tokio::test]
    async fn plain_automation_is_listed_and_removed_by_its_account() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let automation = add_automation(
            crate::users::ADMIN_USER_NAME,
            "ping",
            Schedule::Periodic(60),
            None,
            None,
        )
        .await
        .unwrap();
        let listed = list_user_automations(crate::users::ADMIN_USER_NAME)
            .await
            .unwrap();
        assert!(listed.iter().any(|a| a.id == automation.id));
        assert!(
            remove_user_automation("someone_else", &automation.id)
                .await
                .unwrap()
                .is_none(),
            "another account cannot remove it"
        );
        assert!(
            remove_user_automation(crate::users::ADMIN_USER_NAME, &automation.id)
                .await
                .unwrap()
                .is_some()
        );
        let listed = list_user_automations(crate::users::ADMIN_USER_NAME)
            .await
            .unwrap();
        assert!(!listed.iter().any(|a| a.id == automation.id));
        store()
            .conn
            .execute(
                "DELETE FROM automations WHERE id = ?1",
                db::params![automation.id.as_str()],
            )
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn role_automation_is_listed_and_removed_by_its_account() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let role_name = format!("prole_{}", crate::generate_id().replace('-', "_"));
        crate::custom_role::create(
            &role_name,
            "p",
            &[],
            crate::custom_role::CustomRoleBehavior::Continuous,
        )
        .await
        .unwrap();
        let automation = add_automation(
            crate::users::ADMIN_USER_NAME,
            "launch",
            Schedule::Periodic(60),
            None,
            Some(AutomationTarget {
                role: role_name.clone(),
                identifier: None,
                workspace: None,
            }),
        )
        .await
        .unwrap();
        let owner =
            crate::conversations::get(&crate::session::store().conn, &automation.session_id)
                .await
                .unwrap()
                .expect("the role conversation exists");
        assert_eq!(owner.kind, crate::conversations::Kind::Role);
        assert_eq!(owner.role, role_name);
        let listed = list_user_automations(crate::users::ADMIN_USER_NAME)
            .await
            .unwrap();
        assert!(listed.iter().any(|a| a.id == automation.id));
        let removed = remove_user_automation(crate::users::ADMIN_USER_NAME, &automation.id)
            .await
            .unwrap();
        assert!(removed.is_some());
        let listed = list_user_automations(crate::users::ADMIN_USER_NAME)
            .await
            .unwrap();
        assert!(!listed.iter().any(|a| a.id == automation.id));
        store()
            .conn
            .execute(
                "DELETE FROM automations WHERE id = ?1",
                db::params![automation.id.as_str()],
            )
            .await
            .unwrap();
        crate::custom_role::store()
            .conn
            .execute(
                "DELETE FROM custom_roles WHERE name = ?1",
                db::params![role_name.as_str()],
            )
            .await
            .unwrap();
        crate::session::store()
            .conn
            .execute(
                "DELETE FROM conversations WHERE id = ?1",
                db::params![automation.session_id.as_str()],
            )
            .await
            .unwrap();
    }

    /// An armed trigger automation owned by the admin Assistant.
    async fn trigger_automation(text: &str) -> (Automation, StoredTrigger) {
        let trigger = Trigger {
            tool: "read".to_string(),
            args: serde_json::Map::new(),
            builtin: true,
            entitled_by_role: None,
        };
        let automation = add_automation(
            crate::users::ADMIN_USER_NAME,
            text,
            Schedule::Periodic(60),
            Some(trigger),
            None,
        )
        .await
        .expect("arm a trigger automation");
        let stored = automation.trigger.clone().expect("stored trigger");
        (automation, stored)
    }

    async fn reload_automation(id: &str) -> Automation {
        select_automations("WHERE id = ?1", db::params![id])
            .await
            .expect("read automation")
            .pop()
            .expect("the automation row exists")
    }

    async fn notice_rows(automation: &Automation) -> Vec<crate::agent_messages::AgentMessage> {
        crate::agent_messages::rows_for(&crate::session::store().conn, &automation.session_id)
            .await
            .expect("read the owner's rows")
    }

    async fn cleanup_automation(automation: &Automation) {
        let conn = &crate::session::store().conn;
        conn.execute(
            "DELETE FROM agent_messages WHERE addressee = ?1",
            db::params![automation.session_id.as_str()],
        )
        .await
        .expect("delete owner rows");
        conn.execute(
            "DELETE FROM automations WHERE id = ?1",
            db::params![automation.id.as_str()],
        )
        .await
        .expect("delete automation");
        conn.execute(
            "DELETE FROM conversations WHERE id = ?1",
            db::params![automation.session_id.as_str()],
        )
        .await
        .expect("delete owner conversation");
    }

    #[tokio::test]
    async fn a_failed_check_notifies_and_soft_deletes_the_automation() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let (automation, trigger) = trigger_automation("watch the build").await;
        let outcome = TriggerOutcome::Ran(ProgramOutcome {
            success: false,
            detail: "exit status 2".to_string(),
            output: "boom".to_string(),
            has_output: true,
            stop: None,
        });
        settle_trigger_attempt(&automation, &trigger, outcome, false)
            .await
            .expect("settle the failed check");
        let rows = notice_rows(&automation).await;
        let notice = rows.last().expect("a notice row");
        assert!(
            notice.text.contains("The check FAILED (exit status 2)."),
            "{}",
            notice.text
        );
        assert!(notice.text.contains("boom"), "{}", notice.text);
        assert!(
            notice.text.contains("The automation was DELETED"),
            "{}",
            notice.text
        );
        let status: String = store()
            .conn
            .query(
                "SELECT status FROM automations WHERE id = ?1",
                db::params![automation.id.as_str()],
            )
            .await
            .expect("read status")
            .first()
            .and_then(|row| row.get::<String>(0).ok())
            .unwrap_or_default();
        assert_eq!(
            status, "removed",
            "a failed check soft-deletes the automation"
        );
        cleanup_automation(&automation).await;
    }

    #[tokio::test]
    async fn a_broken_check_notifies_and_soft_deletes_the_automation() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let (automation, trigger) = trigger_automation("watch the build").await;
        let outcome =
            TriggerOutcome::Broken("the tool \"gone\" is no longer available".to_string());
        settle_trigger_attempt(&automation, &trigger, outcome, false)
            .await
            .expect("settle the broken check");
        let rows = notice_rows(&automation).await;
        let notice = rows.last().expect("a notice row");
        assert!(
            notice.text.contains("The check could not run:"),
            "{}",
            notice.text
        );
        assert!(
            notice.text.contains("The automation was DELETED"),
            "{}",
            notice.text
        );
        let status: String = store()
            .conn
            .query(
                "SELECT status FROM automations WHERE id = ?1",
                db::params![automation.id.as_str()],
            )
            .await
            .expect("read status")
            .first()
            .and_then(|row| row.get::<String>(0).ok())
            .unwrap_or_default();
        assert_eq!(
            status, "removed",
            "a broken check soft-deletes the automation"
        );
        cleanup_automation(&automation).await;
    }

    #[tokio::test]
    async fn an_unfinished_check_retries_and_warns_once_after_three_attempts() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let (automation, trigger) = trigger_automation("watch the build").await;
        let mut current = automation.clone();
        for attempt in 1..=UNFINISHED_NOTICE_ATTEMPTS {
            settle_trigger_attempt(&current, &trigger, TriggerOutcome::Unfinished, false)
                .await
                .expect("defer the unfinished check");
            current = reload_automation(&automation.id).await;
            assert_eq!(current.unfinished_attempts, attempt);
            let notices = notice_rows(&automation).await;
            if attempt < UNFINISHED_NOTICE_ATTEMPTS {
                assert!(notices.is_empty(), "no notice before the third attempt");
            } else {
                assert_eq!(notices.len(), 1, "the third attempt warns once");
                assert!(
                    notices[0].text.contains("three attempts in a row"),
                    "{}",
                    notices[0].text
                );
            }
        }
        let status: String = store()
            .conn
            .query(
                "SELECT status FROM automations WHERE id = ?1",
                db::params![automation.id.as_str()],
            )
            .await
            .expect("read status")
            .first()
            .and_then(|row| row.get::<String>(0).ok())
            .unwrap_or_default();
        assert_eq!(status, "active", "an unfinished check stays armed");
        cleanup_automation(&automation).await;
    }

    #[tokio::test]
    async fn a_late_report_says_the_firing_was_missed() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let (automation, trigger) = trigger_automation("watch the build").await;
        settle_trigger_attempt(&automation, &trigger, TriggerOutcome::Unfinished, false)
            .await
            .expect("defer once");
        let current = reload_automation(&automation.id).await;
        settle_trigger_attempt(
            &current,
            &trigger,
            TriggerOutcome::Answered("all clear".to_string()),
            false,
        )
        .await
        .expect("settle the late report");
        let rows = notice_rows(&automation).await;
        let notice = rows.last().expect("a notice row");
        assert!(notice.text.contains("is LATE"), "{}", notice.text);
        assert!(notice.text.contains("all clear"), "{}", notice.text);
        let after = reload_automation(&automation.id).await;
        assert_eq!(
            after.unfinished_attempts, 0,
            "the report clears the retries"
        );
        cleanup_automation(&automation).await;
    }

    #[test]
    fn an_answered_check_notice_has_one_blank_line_before_the_answer() {
        let (automation, trigger) = (
            sample_automation(),
            StoredTrigger::Tool(Trigger {
                tool: "read".to_string(),
                args: serde_json::Map::new(),
                builtin: true,
                entitled_by_role: None,
            }),
        );
        let notice = trigger_notification(
            &automation,
            &trigger,
            &TriggerOutcome::Answered("trigger-ok".to_string()),
            None,
            false,
        )
        .expect("a notice");
        assert!(
            notice.contains("The check reported:\n\ntrigger-ok"),
            "{notice}"
        );
        assert!(!notice.contains("The check reported:\n\n\n"), "{notice}");
    }

    #[test]
    fn a_silent_check_and_a_stopped_run_deliver_nothing() {
        let (automation, trigger) = (
            sample_automation(),
            StoredTrigger::Tool(Trigger {
                tool: "read".to_string(),
                args: serde_json::Map::new(),
                builtin: true,
                entitled_by_role: None,
            }),
        );
        assert!(
            trigger_notification(&automation, &trigger, &TriggerOutcome::Silent, None, false)
                .is_none()
        );
        let stopped = ProgramOutcome {
            success: false,
            detail: "timed out after 600s".to_string(),
            output: String::new(),
            has_output: false,
            stop: Some(crate::tools::shell::Stop::Timeout),
        };
        assert!(
            matches!(
                TriggerOutcome::from_run("shell", stopped),
                TriggerOutcome::Unfinished
            ),
            "a stopped run is retried, never treated as a failed check"
        );
    }

    #[tokio::test]
    async fn a_role_automation_that_finds_its_folder_managed_refuses_and_notifies_the_owner() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let suffix = crate::generate_id().replace('-', "_");
        let role_name = format!("mrole_{suffix}");
        crate::custom_role::create(
            &role_name,
            "p",
            &[],
            crate::custom_role::CustomRoleBehavior::Continuous,
        )
        .await
        .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let raw = dir.path().to_str().unwrap().to_string();
        // Armed while the folder is an unmanaged directory; it becomes a managed workspace later.
        let automation = add_automation(
            crate::users::ADMIN_USER_NAME,
            "launch",
            Schedule::Periodic(60),
            None,
            Some(AutomationTarget {
                role: role_name.clone(),
                identifier: None,
                workspace: Some(raw.clone()),
            }),
        )
        .await
        .unwrap();
        let ws_name = automation
            .workspace
            .clone()
            .expect("the resolved folder name");
        crate::util::test::create_test_workspace(&ws_name, &ws_name).await;
        fire_custom_role_automation(&automation).await.unwrap();
        let admin = crate::conversations::find_named(
            &crate::session::store().conn,
            &crate::conversations::NewConversation::new(crate::conversations::Kind::Assistant)
                .account(crate::users::ADMIN_USER_NAME),
        )
        .await
        .unwrap()
        .expect("the admin assistant conversation");
        let notices = crate::agent_messages::rows_for(&crate::session::store().conn, &admin.id)
            .await
            .unwrap();
        assert!(
            notices
                .iter()
                .any(|row| row.text.contains("managed workspace")),
            "the owner is told the folder is managed"
        );
        let status: String = store()
            .conn
            .query(
                "SELECT status FROM automations WHERE id = ?1",
                db::params![automation.id.as_str()],
            )
            .await
            .unwrap()[0]
            .get(0)
            .unwrap();
        assert_eq!(status, "active", "a periodic automation stays armed");
        crate::session::store()
            .conn
            .execute(
                "DELETE FROM agent_messages WHERE addressee = ?1",
                db::params![admin.id.as_str()],
            )
            .await
            .unwrap();
        crate::session::store()
            .conn
            .execute(
                "DELETE FROM workspaces WHERE name = ?1",
                db::params![ws_name.as_str()],
            )
            .await
            .unwrap();
        store()
            .conn
            .execute(
                "DELETE FROM automations WHERE id = ?1",
                db::params![automation.id.as_str()],
            )
            .await
            .unwrap();
        crate::custom_role::store()
            .conn
            .execute(
                "DELETE FROM custom_roles WHERE name = ?1",
                db::params![role_name.as_str()],
            )
            .await
            .unwrap();
        crate::session::store()
            .conn
            .execute(
                "DELETE FROM conversations WHERE id = ?1",
                db::params![automation.session_id.as_str()],
            )
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn a_one_off_role_automation_fires_into_a_fresh_role_run() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let suffix = crate::generate_id().replace('-', "_");
        let role_name = format!("orole_{suffix}");
        crate::custom_role::create(
            &role_name,
            "p",
            &[],
            crate::custom_role::CustomRoleBehavior::OneOff,
        )
        .await
        .unwrap();
        let automation = add_automation(
            crate::users::ADMIN_USER_NAME,
            "go",
            Schedule::Periodic(60),
            None,
            Some(AutomationTarget {
                role: role_name.clone(),
                identifier: None,
                workspace: None,
            }),
        )
        .await
        .unwrap();
        let owner =
            crate::conversations::get(&crate::session::store().conn, &automation.session_id)
                .await
                .unwrap()
                .expect("the owner conversation exists");
        assert_eq!(
            owner.kind,
            crate::conversations::Kind::Assistant,
            "a one-off role's automation owner is the account's assistant"
        );
        fire_custom_role_automation(&automation).await.unwrap();
        let rows = crate::session::store()
            .conn
            .query(
                "SELECT m.id, c.id FROM agent_messages m \
                 JOIN conversations c ON c.id = m.addressee \
                 WHERE c.kind = 'role-run' AND c.role = ?1",
                db::params![role_name.as_str()],
            )
            .await
            .unwrap();
        assert_eq!(rows.len(), 1, "the firing started one role run");
        let run_id: String = rows[0].get(1).unwrap();
        let run_rows = crate::agent_messages::rows_for(&crate::session::store().conn, &run_id)
            .await
            .unwrap();
        assert_eq!(run_rows.len(), 1);
        assert_eq!(run_rows[0].text, "go");
        crate::session::store()
            .conn
            .execute(
                "DELETE FROM agent_messages WHERE addressee = ?1",
                db::params![run_id.as_str()],
            )
            .await
            .unwrap();
        crate::session::store()
            .conn
            .execute(
                "DELETE FROM conversations WHERE id = ?1",
                db::params![run_id.as_str()],
            )
            .await
            .unwrap();
        store()
            .conn
            .execute(
                "DELETE FROM automations WHERE id = ?1",
                db::params![automation.id.as_str()],
            )
            .await
            .unwrap();
        crate::custom_role::store()
            .conn
            .execute(
                "DELETE FROM custom_roles WHERE name = ?1",
                db::params![role_name.as_str()],
            )
            .await
            .unwrap();
        crate::session::store()
            .conn
            .execute(
                "DELETE FROM conversations WHERE id = ?1",
                db::params![automation.session_id.as_str()],
            )
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn a_role_automation_with_a_taken_branch_name_is_refused_and_removed() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let suffix = crate::generate_id().replace('-', "_");
        let role_name = format!("trole_{suffix}");
        crate::custom_role::create(
            &role_name,
            "p",
            &[],
            crate::custom_role::CustomRoleBehavior::Continuous,
        )
        .await
        .unwrap();
        let taken = format!("taken_{suffix}");
        crate::conversations::create(
            &crate::conversations::NewConversation::new(crate::conversations::Kind::Branch)
                .name(&taken)
                .account(crate::users::ADMIN_USER_NAME)
                .workspace("ws"),
        )
        .await
        .unwrap();
        // Arming time: the shared branch namespace already holds the name.
        let err = add_automation(
            crate::users::ADMIN_USER_NAME,
            "go",
            Schedule::Periodic(60),
            None,
            Some(AutomationTarget {
                role: role_name.clone(),
                identifier: Some(taken.clone()),
                workspace: None,
            }),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.contains("already taken"), "{err}");

        // Fire time: a name claimed after arming is a permanent refusal — the owner is told and
        // the automation removed instead of retrying on every sweep tick.
        let automation = add_automation(
            crate::users::ADMIN_USER_NAME,
            "go",
            Schedule::Periodic(60),
            None,
            Some(AutomationTarget {
                role: role_name.clone(),
                identifier: Some(format!("later_{suffix}")),
                workspace: None,
            }),
        )
        .await
        .unwrap();
        crate::conversations::create(
            &crate::conversations::NewConversation::new(crate::conversations::Kind::Branch)
                .name(&format!("later_{suffix}"))
                .account(crate::users::ADMIN_USER_NAME)
                .workspace("ws"),
        )
        .await
        .unwrap();
        fire_custom_role_automation(&automation).await.unwrap();
        let status: String = store()
            .conn
            .query_map_strict(
                "SELECT status FROM automations WHERE id = ?1",
                db::params![automation.id.as_str()],
                |row| row.get::<String>(0),
            )
            .await
            .unwrap()
            .into_iter()
            .next()
            .unwrap_or_default();
        assert_eq!(status, "removed", "the collided automation is removed");
        let assistant = crate::conversations::find_named(
            &crate::session::store().conn,
            &crate::conversations::NewConversation::new(crate::conversations::Kind::Assistant)
                .account(crate::users::ADMIN_USER_NAME),
        )
        .await
        .unwrap()
        .expect("the admin assistant conversation");
        let notices = crate::agent_messages::rows_for(&crate::session::store().conn, &assistant.id)
            .await
            .unwrap();
        assert!(
            notices.iter().any(|row| row.text.contains("already taken")),
            "the owner is told about the refusal"
        );
        // The admin assistant conversation is shared with other tests: remove the notice rows this
        // test placed in it.
        for row in &notices {
            crate::session::store()
                .conn
                .execute(
                    "DELETE FROM agent_messages WHERE id = ?1",
                    db::params![row.id],
                )
                .await
                .unwrap();
        }
        store()
            .conn
            .execute(
                "DELETE FROM automations WHERE id = ?1",
                db::params![automation.id.as_str()],
            )
            .await
            .unwrap();
        crate::session::store()
            .conn
            .execute(
                "DELETE FROM conversations WHERE name IN (?1, ?2)",
                db::params![taken.as_str(), format!("later_{suffix}").as_str()],
            )
            .await
            .unwrap();
        crate::custom_role::store()
            .conn
            .execute(
                "DELETE FROM custom_roles WHERE name = ?1",
                db::params![role_name.as_str()],
            )
            .await
            .unwrap();
    }
}
