//! Workspace storage — persisted workspace metadata and contexts, plus workspace analysis: a
//! Discovery agent explores a new workspace and produces role-specific context summaries.

use crate::Role;
use crate::Workspace;
use crate::WorkspaceStatus;
use crate::agent::role::DIAGNOSTICS_ROLE;
use crate::agent::run_default_agent;
use crate::config_db::ConfigStore;
use crate::db::{self, Value};
use crate::outcome::Outcome;
use crate::util::UnwrapPoison;
use crate::workspace_profile::{ProfileRead, ProfileState};
use anyhow::{Context, Result};
use chrono::{DateTime, Timelike, Utc};
use futures_util::future::join_all;
use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;
use std::time::{Duration, Instant};
use strum::IntoEnumIterator;
use tracing::warn;

crate::define_store! {
    pub static WORKSPACES: WorkspaceStore,
    expect = "workspace::WORKSPACES not initialized — call init_all_stores() first",
}

pub async fn get_by_name(name: &str) -> Result<Option<Workspace>> {
    store().get_by_name(name).await
}

// `discovery_generation` and `diagnostics_generation` are read through `get_generation`'s
// single-column SELECT and the claim's `RETURNING`, so they are not in this list.
crate::columns! {
    WORKSPACE_COLUMNS [WS] {
        NAME                  => "name",
        PATH                  => "path",
        STATUS                => "status",
        MAINTENANCE_ENABLED    => "maintenance",
        PAUSED                => "paused",
        MAINTAINER_LAST_RUN_AT  => "maintainer_last_run_at",
        DIAGNOSTICS           => "diagnostics",
        LAST_ANALYZED_COMMIT   => "last_analyzed_commit",
        PROFILE_CONFIRMED      => "profile_confirmed",
        PROFILE                => "profile",
    }
}

crate::columns! {
    EDITOR_TAB_COLUMNS [ET] {
        FILE_PATH    => "file_path",
        TAB_ORDER    => "tab_order",
        IS_ACTIVE    => "is_active",
        IS_DIRTY     => "is_dirty",
        DIRTY_CONTENT => "dirty_content",
    }
}

#[derive(Clone, Copy)]
struct GenerationColumn {
    name: &'static str,
    log_label: &'static str,
}

impl GenerationColumn {
    const DISCOVERY: Self = Self {
        name: "discovery_generation",
        log_label: "Discovery",
    };
    const DIAGNOSTICS: Self = Self {
        name: "diagnostics_generation",
        log_label: "Diagnostics",
    };
}

/// Check the generation counter for `column`: `true` while the calling task is still the latest (OK
/// to proceed), `false` when a newer run bumped it (stale — do not proceed).
async fn check_generation(
    storage: &WorkspaceStore,
    workspace_name: &str,
    generation: i64,
    column: GenerationColumn,
    label: &str,
) -> bool {
    let current_gen = storage
        .get_generation(workspace_name, column)
        .await
        .unwrap_or(generation + 1);
    if current_gen != generation {
        tracing::warn!(
            workspace_name,
            captured_gen = generation,
            current_gen,
            label = %label,
            "{} generation mismatch — skipping stale write",
            column.log_label
        );
        return false;
    }
    true
}

/// Run workspace discovery for one role. `discovery_generation` is the counter captured at spawn
/// time: a mismatch before writing means a newer [`WorkspaceStore::rediscover`] made it stale.
async fn run_workspace_discovery(
    ws: &Workspace,
    role: Role,
    discovery_generation: i64,
) -> Result<(), DiscoveryRunError> {
    run_discovery_task(
        ws,
        role.discovery_prompt(),
        discovery_generation,
        Some(role.as_str()),
    )
    .await
}

async fn run_general_discovery(
    ws: &Workspace,
    discovery_generation: i64,
) -> Result<(), DiscoveryRunError> {
    run_discovery_task(
        ws,
        crate::prompt::load_prompt("discovery/general.md"),
        discovery_generation,
        None,
    )
    .await
}

/// Shared discovery execution: run the Discovery agent on `prompt`, guard against stale writes,
/// then persist. `role` is `None` for the general context, `Some(name)` for a role-keyed one.
async fn run_discovery_task(
    ws: &Workspace,
    prompt: String,
    discovery_generation: i64,
    role: Option<&str>,
) -> Result<(), DiscoveryRunError> {
    let label = role.unwrap_or("general");
    let storage = WORKSPACES
        .get()
        .context("WORKSPACES not initialized")?
        .clone();

    tracing::info!(workspace_name = ws.name, role = %label, "Starting workspace discovery");

    let agent_id = crate::address::AgentAddress::discovery(&ws.name, label).id();
    let (agent, response) = run_default_agent(
        &agent_id,
        Role::Discovery,
        ws,
        &prompt,
        false,
        None,
        crate::work_unit::WorkUnit::Turn,
    )
    .await;
    let Some(response) = response else {
        return Err(discovery_no_response_error(&agent, "Discovery"));
    };

    let content = response.trim().to_string();
    if content.is_empty() {
        return Err(DiscoveryRunError::fatal(anyhow::anyhow!(
            "Empty response for '{label}'"
        )));
    }

    if !check_generation(
        &storage,
        &ws.name,
        discovery_generation,
        GenerationColumn::DISCOVERY,
        "context",
    )
    .await
    {
        return Ok(());
    }

    let result = match role {
        Some(r) => storage.set_context(&ws.name, r, &content).await,
        None => storage.set_general_context(&ws.name, &content).await,
    };
    if let Err(e) = result {
        tracing::error!(workspace_name = ws.name, role = %label, error = %e, "Failed to store context");
        return Err(DiscoveryRunError::fatal(e));
    }

    tracing::info!(workspace_name = ws.name, role = %label, "Workspace discovery for {label} completed");
    Ok(())
}

/// Run diagnostics discovery: a Discovery agent scans build files for the format, lint, type-check,
/// build and test commands. `diagnostics_generation` guards stale writes; a failure leaves the
/// existing data untouched.
async fn run_workspace_diagnostics(
    ws: &Workspace,
    diagnostics_generation: i64,
) -> Result<(), DiscoveryRunError> {
    let storage = WORKSPACES
        .get()
        .context("WORKSPACES not initialized")?
        .clone();

    tracing::info!(workspace_name = ws.name, "Starting diagnostics discovery");

    let agent_id = crate::address::AgentAddress::discovery(&ws.name, DIAGNOSTICS_ROLE).id();

    let prompt = crate::prompt::load_prompt("discovery/diagnostics.md");

    let (mut agent, response) = run_default_agent(
        &agent_id,
        Role::Discovery,
        ws,
        &prompt,
        false,
        None,
        crate::work_unit::WorkUnit::Turn,
    )
    .await;
    if response.is_none() {
        return Err(discovery_no_response_error(&agent, "Diagnostics discovery"));
    }

    let extraction_prompt = crate::prompt::load_prompt("extraction/diagnostics.md");

    // Prefix-cache preservation: `extract_verdict` uses the agent's own parameters with no
    // response_format override, so the request shares the Discovery loop's prefix.
    let cmds: crate::DiagnosticsCommands = agent
        .extract_verdict(&extraction_prompt, None, None)
        .await
        .map_err(|e| DiscoveryRunError::classified(&agent, anyhow::Error::from(e)))?;

    if !check_generation(
        &storage,
        &ws.name,
        diagnostics_generation,
        GenerationColumn::DIAGNOSTICS,
        DIAGNOSTICS_ROLE,
    )
    .await
    {
        return Ok(());
    }

    storage.set_diagnostics(&ws.name, &cmds).await?;

    tracing::info!(
        workspace_name = ws.name,
        format = ?cmds.format,
        lint = ?cmds.lint,
        build = ?cmds.build,
        unit_test = ?cmds.unit_test,
        "Diagnostics discovery completed"
    );
    Ok(())
}

/// Apply the final status once all role discoveries and diagnostics have finished. Separate so
/// tests can check the status invariants without running real agents.
///
/// `Done` sets `ready`; `Failed` sets `failed` (terminal); `Deferred` sets `pending` and arms the
/// pickup cooldown. None touches `paused`: that column means the owner (or a stage death) stopped
/// the workspace, so a freeze that landed while discovery ran stays in force. Every write is
/// skipped when a newer [`WorkspaceStore::rediscover`] bumped the generation.
async fn finalize_discovery(
    storage: &WorkspaceStore,
    ws_name: &str,
    ws_path: &str,
    discovery_generation: i64,
    outcome: Outcome,
    errors: &[String],
) {
    if !check_generation(
        storage,
        ws_name,
        discovery_generation,
        GenerationColumn::DISCOVERY,
        "final status",
    )
    .await
    {
        return;
    }

    match outcome {
        Outcome::Done => {
            // Success — any prior provider-failure cooldown is obsolete.
            clear_pending_pickup_cooldown(ws_name);

            // Capture the current git HEAD for nightly re-analysis detection; a failing git command
            // (no repo, no commits) stores NULL, not an error.
            let commit_hash = crate::git::commands::run_git_head(std::path::Path::new(ws_path))
                .await
                .ok();

            if let Err(e) = storage
                .exec_update_with_updated_at(
                    "status = ?, last_analyzed_commit = ?",
                    vec![
                        Value::from(WorkspaceStatus::Ready.to_string()),
                        Value::from(commit_hash.as_deref()),
                    ],
                    ws_name,
                )
                .await
            {
                tracing::warn!(
                    workspace = ws_name,
                    error = %e,
                    "Failed to update workspace status after discovery",
                );
            }

            tracing::info!(
                workspace_name = ws_name,
                "Workspace analysis complete — all roles ready"
            );
        }
        Outcome::Failed => {
            let msg = errors.join("; ");
            clear_pending_pickup_cooldown(ws_name);
            if let Err(e) = storage.set_status(ws_name, &WorkspaceStatus::Failed).await {
                // A failed write strands it in `analyzing` until boot recovery — log, not silent.
                tracing::warn!(
                    workspace = ws_name,
                    error = %e,
                    "Failed to mark workspace Failed after fatal discovery failure"
                );
            }
            tracing::warn!(workspace_name = ws_name, error = %msg, "Workspace analysis failed");
        }
        Outcome::Deferred => {
            // Every failure was provider-class: back to pending, retried after the cooldown. The
            // cooldown is armed BEFORE the status write, so no poll sees `pending` unarmed and
            // spawns a duplicate run.
            record_pending_pickup_cooldown(ws_name);
            if let Err(e) = storage.set_status(ws_name, &WorkspaceStatus::Pending).await {
                // A failed write strands it in `analyzing`, cooldown armed, until boot recovery.
                tracing::warn!(
                    workspace = ws_name,
                    error = %e,
                    "Failed to return workspace to Pending after provider-class failure"
                );
            }
            tracing::warn!(
                workspace_name = ws_name,
                error = %errors.join("; "),
                "Workspace analysis stalled on provider failure — pending pickup retry after cooldown"
            );
        }
        Outcome::Running | Outcome::Empty | Outcome::Stopped | Outcome::Superseded => {}
    }
}

/// Two-bucket classification of a discovery failure. `Transient` is provider-class (auth 401/403,
/// quota, transport/5xx, shutdown/cancel): the workspace returns to Pending and the pickup retries
/// after an in-memory cooldown. `Fatal` is genuine: the workspace goes Failed, terminal. Panics
/// never reach here.
#[derive(Debug, Clone, Copy, PartialEq)]
enum DiscoveryFailureKind {
    Transient,
    Fatal,
}

/// A discovery failure carrying its two-bucket classification, so the parallel discovery tasks can
/// aggregate mixed outcomes with "any fatal → Failed" without string matching.
#[derive(Debug)]
struct DiscoveryRunError {
    kind: DiscoveryFailureKind,
    error: anyhow::Error,
}

impl DiscoveryRunError {
    fn transient(error: anyhow::Error) -> Self {
        Self {
            kind: DiscoveryFailureKind::Transient,
            error,
        }
    }

    fn fatal(error: anyhow::Error) -> Self {
        Self {
            kind: DiscoveryFailureKind::Fatal,
            error,
        }
    }

    fn classified(agent: &crate::Agent, error: anyhow::Error) -> Self {
        match classify_discovery_failure(agent, Some(&error)) {
            DiscoveryFailureKind::Transient => Self::transient(error),
            DiscoveryFailureKind::Fatal => Self::fatal(error),
        }
    }
}

impl std::fmt::Display for DiscoveryRunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.error)
    }
}

/// Default `?` conversion: an unclassified plain error (DB failure, missing global) is genuine.
/// Agent-run failures go through [`DiscoveryRunError::classified`], the only path yielding
/// `transient`.
impl From<anyhow::Error> for DiscoveryRunError {
    fn from(error: anyhow::Error) -> Self {
        Self::fatal(error)
    }
}

/// Classify a failed discovery run into the two-bucket scheme, mirroring
/// [`crate::agent::failure_classification`]'s ordering: drain/shutdown/cancellation are transient
/// (a cancelled discovery returns to Pending, not terminal Failed); a typed
/// [`crate::retry::RetryExhausted`] class decides provider-vs-genuine; everything else is fatal.
/// `InvalidRequest`/`ContentRejection`/`Guardrail` are transient — config-fixable or clearable by a
/// repaired request — while `Parse`/validation is fatal: the provider answered, so the defect is
/// ours.
fn classify_discovery_failure(
    agent: &crate::Agent,
    error: Option<&anyhow::Error>,
) -> DiscoveryFailureKind {
    if agent.cut_short() {
        return DiscoveryFailureKind::Transient;
    }
    let class = agent
        .failure_class
        .or_else(|| error.and_then(crate::agent::failure_class_from_error));
    let Some(class) = class else {
        return DiscoveryFailureKind::Fatal;
    };
    match class {
        crate::retry::FailureClass::Transport
        | crate::retry::FailureClass::Unavailable
        | crate::retry::FailureClass::TruncatedEnvelope
        | crate::retry::FailureClass::NoResponse
        | crate::retry::FailureClass::TruncatedOutput
        | crate::retry::FailureClass::InvalidRequest
        | crate::retry::FailureClass::ContentRejection
        | crate::retry::FailureClass::Guardrail
        | crate::retry::FailureClass::Deadline
        | crate::retry::FailureClass::Shutdown => DiscoveryFailureKind::Transient,
        crate::retry::FailureClass::Parse
        | crate::retry::FailureClass::OutOfRangeScore
        | crate::retry::FailureClass::SchemaMismatch
        | crate::retry::FailureClass::Membership
        | crate::retry::FailureClass::Completeness
        | crate::retry::FailureClass::ContradictionAgents
        | crate::retry::FailureClass::ValidationOther => DiscoveryFailureKind::Fatal,
    }
}

/// Fold one discovery sub-run result into the aggregate [`Outcome`] shared by the role, general and
/// diagnostics sites: any error degrades `Done`, any fatal forces `Failed`, and the error string is
/// recorded (with `prefix`).
fn fold_discovery_result(
    outcome: &mut Outcome,
    errors: &mut Vec<String>,
    result: Result<(), DiscoveryRunError>,
    prefix: &str,
) {
    if let Err(e) = result {
        errors.push(format!("{prefix}{e}"));
        if e.kind == DiscoveryFailureKind::Fatal {
            *outcome = Outcome::Failed;
        } else if *outcome == Outcome::Done {
            *outcome = Outcome::Deferred;
        }
    }
}

fn discovery_no_response_error(agent: &crate::Agent, task_label: &str) -> DiscoveryRunError {
    DiscoveryRunError::classified(
        agent,
        anyhow::anyhow!(
            "{task_label} agent returned no response: {}",
            agent.failure_reason("unknown error")
        ),
    )
}

/// Base cooldown for the first provider-class discovery failure (15 min).
const PENDING_PICKUP_COOLDOWN_BASE_MINS: u64 = 15;
/// Ceiling for the escalating pickup cooldown (4 h).
const PENDING_PICKUP_COOLDOWN_MAX_MINS: u64 = 240;

/// Escalating cooldown for the `attempts`-th consecutive provider-class failure: 15 min, 30 min, 1
/// h, 2 h, then 4 h forever. Memory-only by design: a restart may retry once immediately.
fn pending_pickup_cooldown_duration(attempts: u32) -> Duration {
    let exponent = attempts.saturating_sub(1).min(4);
    let minutes = (PENDING_PICKUP_COOLDOWN_BASE_MINS * 2u64.pow(exponent))
        .min(PENDING_PICKUP_COOLDOWN_MAX_MINS);
    Duration::from_mins(minutes)
}

#[derive(Debug, Clone, Copy)]
struct PickupCooldown {
    /// Instant before which the pickup step must not claim the workspace.
    deadline: Instant,
    attempts: u32,
}

/// In-memory cooldown map: workspace name → state.
static PENDING_PICKUP_COOLDOWNS: OnceLock<std::sync::Mutex<HashMap<String, PickupCooldown>>> =
    OnceLock::new();

fn pending_pickup_cooldowns() -> &'static std::sync::Mutex<HashMap<String, PickupCooldown>> {
    PENDING_PICKUP_COOLDOWNS.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

/// Arm the escalating cooldown for a provider-class failure, so the pickup waits before claiming
/// `ws_name` again. Success, manual rediscover, delete and re-add reset it; a stale entry left by a
/// concurrent delete is harmless.
fn record_pending_pickup_cooldown(ws_name: &str) {
    let mut map = pending_pickup_cooldowns().lock().unwrap_poison();
    let attempts = map.get(ws_name).map_or(0, |c| c.attempts) + 1;
    let deadline = Instant::now() + pending_pickup_cooldown_duration(attempts);
    map.insert(ws_name.to_string(), PickupCooldown { deadline, attempts });
}

/// Clear the cooldown for a workspace — also resets the escalation counter.
fn clear_pending_pickup_cooldown(ws_name: &str) {
    pending_pickup_cooldowns()
        .lock()
        .unwrap_poison()
        .remove(ws_name);
}

/// Whether the pickup must wait out a cooldown before claiming `ws_name`. Expired entries are
/// deliberately retained: the `attempts` escalation counter must survive expiry.
pub(crate) fn pending_pickup_cooldown_active(ws_name: &str) -> bool {
    let map = pending_pickup_cooldowns().lock().unwrap_poison();
    map.get(ws_name)
        .is_some_and(|c| Instant::now() < c.deadline)
}

/// Spawn `future` in a panic-guarded sub-task and await it, logging a workspace-level error if it
/// panics or is cancelled. It only logs: a non-prompt panic leaves the row in `analyzing`, which
/// `reclassify_analyzing_to_pending` recovers at the next startup.
async fn spawn_panic_guarded(
    ws_name: &str,
    task: &str,
    future: impl std::future::Future<Output = ()> + Send + 'static,
) {
    let inner = tokio::spawn(future);
    if let Err(e) = inner.await {
        let kind = if e.is_panic() { "panic" } else { "cancelled" };
        tracing::error!(
            workspace_name = %ws_name,
            kind = kind,
            error = %e,
            "{task} task failed",
        );
    }
}

/// Spawn a background task running per-role and general context discovery, and diagnostics
/// discovery unless `discover_diagnostics` is `false`. `discovery_generation` is captured at spawn
/// time and guards stale writes.
pub fn spawn_workspace_discovery(
    ws: &Workspace,
    discovery_generation: i64,
    discover_diagnostics: bool,
) {
    let ws = ws.clone();
    tokio::spawn(async move {
        let ws_name = ws.name.clone();
        let inner_ws_name = ws_name.clone();
        let inner_ws_path = ws.path.clone();
        let inner = async move {
            let role_futures: Vec<_> = Role::iter()
                .filter(|r| crate::agent::role::role_info(r).has_discovery)
                .map(|role| {
                    let ws = ws.clone();
                    async move { run_workspace_discovery(&ws, role, discovery_generation).await }
                })
                .collect();

            let (role_results, general_result, diagnostics_result) = if discover_diagnostics {
                // The diagnostics generation for the guard, independent of `discovery_generation`:
                // `set_diagnostics`/`rediscover_diagnostics` bump one, `rediscover` the other.
                let diag_gen = match WORKSPACES.get() {
                    Some(s) => s
                        .get_generation(&inner_ws_name, GenerationColumn::DIAGNOSTICS)
                        .await
                        .unwrap_or(0),
                    None => 0,
                };
                tokio::join!(
                    join_all(role_futures),
                    run_general_discovery(&ws, discovery_generation),
                    run_workspace_diagnostics(&ws, diag_gen),
                )
            } else {
                let (roles, general) = tokio::join!(
                    join_all(role_futures),
                    run_general_discovery(&ws, discovery_generation),
                );
                (roles, general, Ok(()))
            };

            let mut outcome = Outcome::Done;
            let mut errors: Vec<String> = Vec::new();

            for result in role_results {
                fold_discovery_result(&mut outcome, &mut errors, result, "");
            }

            fold_discovery_result(&mut outcome, &mut errors, general_result, "");
            fold_discovery_result(
                &mut outcome,
                &mut errors,
                diagnostics_result,
                "Diagnostics discovery failed: ",
            );

            let Some(storage) = WORKSPACES.get() else {
                tracing::error!("WORKSPACES not initialized during final status update");
                return;
            };

            finalize_discovery(
                storage,
                &inner_ws_name,
                &inner_ws_path,
                discovery_generation,
                outcome,
                &errors,
            )
            .await;
        };

        spawn_panic_guarded(&ws_name, "spawn_workspace_discovery", Box::pin(inner)).await;
    });
}

/// Spawn a background task running diagnostics discovery only — no per-role context discovery. Used
/// by the GUI's "Re-discover diagnostics".
fn spawn_diagnostics_discovery(ws: &Workspace, diagnostics_generation: i64) {
    let ws = ws.clone();
    tokio::spawn(async move {
        let ws_name = ws.name.clone();

        let inner = async move {
            if let Err(e) = run_workspace_diagnostics(&ws, diagnostics_generation).await {
                tracing::error!(
                    workspace_name = %ws.name,
                    error = %e,
                    "Diagnostics rediscovery failed",
                );
            }
        };

        spawn_panic_guarded(&ws_name, "spawn_diagnostics_discovery", inner).await;
    });
}

/// The longest workspace name [`validate_name`] admits.
pub(crate) const MAX_NAME_LEN: usize = 40;

fn validate_name(name: &str) -> Result<()> {
    if name.is_empty() {
        anyhow::bail!("Workspace name must not be empty");
    }
    if name.len() > MAX_NAME_LEN {
        anyhow::bail!("Workspace name must not exceed {MAX_NAME_LEN} characters");
    }
    if !name.chars().all(|c| c.is_ascii_alphabetic() || c == '_') {
        anyhow::bail!("Workspace name must contain only ASCII letters (a-z, A-Z) and underscores");
    }
    if !name.starts_with(|c: char| c.is_ascii_alphabetic()) {
        anyhow::bail!("Workspace name must start with a letter");
    }
    if let Some(problem) = crate::util::folder_name::folder_name_problem(name) {
        anyhow::bail!("Workspace name cannot be used because {problem}");
    }
    Ok(())
}

/// Append the platform's separator to a managed workspace's root unless it already ends with one. A
/// drive or volume root already carries one, which is what keeps it absolute (`C:\`, not `C:`).
fn ensure_trailing_separator(mut path: String) -> String {
    if !path.ends_with(std::path::MAIN_SEPARATOR) {
        path.push(std::path::MAIN_SEPARATOR);
    }
    path
}

/// Canonicalize a user-provided path for storage: expand `~`, resolve it, drop the verbatim prefix
/// and append the trailing separator. The error message is meant for the user.
fn canonicalize_workspace_path(raw: &str) -> Result<String, String> {
    let expanded = crate::util::expand_tilde(raw);

    let canonical = crate::util::with_block_in_place(|| {
        std::fs::canonicalize(&expanded).map_err(|e| {
            if expanded.exists() {
                format!("Cannot access path '{}': {e}", expanded.display())
            } else {
                format!("Path does not exist: {}", expanded.display())
            }
        })
    })?;

    if !canonical.is_dir() {
        return Err(format!("Path is not a directory: {}", canonical.display()));
    }

    Ok(ensure_trailing_separator(
        crate::util::strip_verbatim_prefix(&canonical)
            .to_string_lossy()
            .to_string(),
    ))
}

/// Synthesize a workspace from an absolute path to an existing directory, so a custom-role launch
/// can name *any* folder as its workspace. `None` unless `name` is an absolute path that exists and
/// is a directory. The name is the canonical path itself, NOT the `dir-…` short key a delegation
/// round uses: it is the durable key a launch is recorded under, and the launch must resolve after
/// a restart.
#[must_use]
pub(crate) fn synthesize_from_path(name: &str) -> Option<Workspace> {
    let path = Path::new(name);
    if !path.is_absolute() {
        return None;
    }
    let (exists, is_dir) = crate::util::with_block_in_place(|| (path.exists(), path.is_dir()));
    if !exists || !is_dir {
        return None;
    }
    let canonical = crate::stored_workspace_path(path);
    let address = canonical.to_string_lossy().to_string();
    Some(Workspace::ephemeral_run(&address, &canonical))
}

fn workspace_from_row(row: &db::Row) -> anyhow::Result<Workspace> {
    Ok(Workspace {
        name: row.get(COL_WS_NAME)?,
        path: row.get(COL_WS_PATH)?,
        status: row
            .get::<String>(COL_WS_STATUS)?
            .parse::<WorkspaceStatus>()?,
        maintenance_enabled: row.get::<bool>(COL_WS_MAINTENANCE_ENABLED)?,
        paused: row.get::<bool>(COL_WS_PAUSED)?,
        maintainer_last_run_at: row.get::<Option<String>>(COL_WS_MAINTAINER_LAST_RUN_AT)?,
        diagnostics: row.get::<Option<String>>(COL_WS_DIAGNOSTICS)?,
        last_analyzed_commit: row.get::<Option<String>>(COL_WS_LAST_ANALYZED_COMMIT)?,
        profile_confirmed: row.get::<bool>(COL_WS_PROFILE_CONFIRMED)?,
        profile: row.get::<Option<String>>(COL_WS_PROFILE)?,
    })
}

const UNCONFIRMED_PROFILE_WAIT: &str = "waiting for its profile to be confirmed";

/// The workspace's status as the owner is shown it in one listing line: an unconfirmed profile or
/// a confirmed profile this build cannot read. The invalid-profile report never stops the
/// pipeline.
#[must_use]
pub(crate) fn status_reason(read: &ProfileRead) -> Option<String> {
    match read.state {
        // One short phrase, because a listing line carries it — the fuller status, including how to
        // confirm, is what `workspace profile` prints.
        ProfileState::Unconfirmed => Some(UNCONFIRMED_PROFILE_WAIT.to_string()),
        ProfileState::Invalid(_) => {
            Some("its confirmed profile is invalid — running on the default".to_string())
        }
        ProfileState::Confirmed => None,
    }
}

/// Whether the workspace is paused as it stands now — the live read every run a pause stops takes
/// at the moment it starts, so a pause landing between a decision and the work stops it. `false`
/// for a name with no managed row: a personal workspace cannot be paused.
pub(crate) async fn paused_now(name: &str) -> anyhow::Result<bool> {
    let Some(store) = WORKSPACES.get() else {
        return Ok(false);
    };
    let mut attempt = 0;
    loop {
        attempt += 1;
        match store
            .conn
            .query_optional(
                "SELECT paused FROM workspaces WHERE name = ?1",
                db::params![name],
                |row| row.get::<i64>(0),
            )
            .await
        {
            Ok(paused) => return Ok(paused == Some(1)),
            Err(e) if attempt == 1 => {
                tracing::debug!(
                    workspace = name,
                    error = %e,
                    "Retrying the workspace's pause read",
                );
            }
            Err(e) => {
                return Err(e).with_context(|| format!("reading the pause of workspace '{name}'"));
            }
        }
    }
}

/// Why the pipeline starts nothing at all in this workspace, whatever the ticket: only an
/// unconfirmed profile (an invalid one is reported, and the workspace runs on the default).
#[must_use]
pub(crate) fn pipeline_gate(read: &ProfileRead) -> Option<&'static str> {
    match read.state {
        ProfileState::Unconfirmed => Some(UNCONFIRMED_PROFILE_WAIT),
        ProfileState::Invalid(_) | ProfileState::Confirmed => None,
    }
}

/// What a paused workspace does to the work in it: one clause, so a launch, a chain step and a run
/// the freeze stopped all say the same thing. Reading outside a ticket (a discovery pass, research
/// analysts) runs in a paused workspace.
pub(crate) const PAUSED_REFUSAL: &str =
    "is paused — ticket rounds, launches and chain steps wait here until it is resumed";

impl WorkspaceStore {
    /// UPDATE `workspaces` setting `set_clause` plus `updated_at = now` for one named row. Returns
    /// the affected-row count, so a caller can refuse `0` instead of reporting a write that never
    /// happened.
    async fn exec_update_with_updated_at(
        &self,
        set_clause: &str,
        set_params: Vec<db::Value>,
        name: &str,
    ) -> Result<u64> {
        let sql = format!("UPDATE workspaces SET {set_clause}, updated_at = ? WHERE name = ?");
        let mut params = set_params;
        params.push(Value::from(db::now()));
        params.push(Value::from(name));
        Ok(self.conn.execute(&sql, params).await?)
    }

    /// Insert a new workspace with status `pending`; the discovery spawn is deferred to the poll's
    /// pickup step, so "workspace added before the key" no longer flips to Failed. The new row is
    /// not paused: its `pending` status keeps the pipeline out, so a freeze stays in force. Its
    /// shared plans folder is reset to empty.
    pub async fn add(&self, name: &str, path: &str) -> Result<Workspace> {
        validate_name(name)?;
        let path = canonicalize_workspace_path(path).map_err(|e| anyhow::anyhow!("{e}"))?;
        // The plans folder lives under the storage root and must stay outside the repository.
        anyhow::ensure!(
            !crate::plans::overlaps_workspace(Path::new(&path)),
            "the folder {path} overlaps the product's plans folder — choose a folder outside it"
        );
        // A folder or name already managed is refused with the workspace that holds it: the
        // engine's UNIQUE error names a column, not something a person can act on. The same text
        // reaches a tool caller, a terminal caller and a desktop toast, so it says what is wrong
        // only. Names are compared case-insensitively because the plans folders key on them.
        let managed = self.list().await?;
        if let Some(existing) = managed.iter().find(|ws| ws.path == path) {
            anyhow::bail!(
                "the folder {path} is already managed as workspace '{}'",
                existing.name
            );
        }
        if let Some(existing) = managed.iter().find(|ws| ws.name.eq_ignore_ascii_case(name)) {
            anyhow::bail!("a workspace named '{}' already exists", existing.name);
        }
        let now = db::now();
        let pending = WorkspaceStatus::Pending.to_string();
        let ws = self
            .conn
            .execute_one(
                &format!(
                    "INSERT INTO workspaces (name, path, status, created_at, updated_at, paused) \
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6) RETURNING {WORKSPACE_COLUMNS}"
                ),
                db::params![name, path, pending, now.clone(), now.clone(), 0],
                workspace_from_row,
            )
            .await?;
        // No discovery spawn here: the pickup step claims the pending workspace once the provider
        // is configured. Clear any stale cooldown from a previously-deleted same-name row.
        clear_pending_pickup_cooldown(name);
        // A re-added workspace starts with an empty shared plans folder; a failed reset never
        // fails the add.
        if let Err(e) = crate::plans::reset(name).await {
            tracing::warn!(
                workspace_name = name,
                error = %e,
                "Failed to reset the plans folder on workspace add"
            );
        }
        // The folder becomes a repository so the pipeline can commit its work: an existing one is
        // left alone, a failed init never fails the add, and the init runs after the INSERT but
        // before the index, so the engine is built with the repository in place.
        crate::git::commands::init_repo_if_absent(std::path::Path::new(&ws.path)).await;
        if let Err(e) =
            crate::workspace_index::get_or_init_engine(name, std::path::Path::new(&ws.path))
        {
            tracing::warn!(workspace_name = name, error = %e, "Failed to init search engine on workspace add");
        }
        Ok(ws)
    }

    /// List all workspaces ordered by name.
    pub async fn list(&self) -> Result<Vec<Workspace>> {
        self.conn
            .query_map_strict_cached(
                &format!("SELECT {WORKSPACE_COLUMNS} FROM workspaces ORDER BY name"),
                db::params![],
                workspace_from_row,
            )
            .await
    }

    pub async fn get_by_name(&self, name: &str) -> Result<Option<Workspace>> {
        self.conn
            .query_optional_cached(
                &format!("SELECT {WORKSPACE_COLUMNS} FROM workspaces WHERE name = ?1"),
                db::params![name],
                workspace_from_row,
            )
            .await
    }

    /// The managed workspace whose folder is `path` — a caller may name a workspace by path. Rows
    /// store the canonical path with a trailing separator, so the candidate is normalized the same.
    pub async fn get_by_path(&self, path: &str) -> Result<Option<Workspace>> {
        let canonical = ensure_trailing_separator(
            crate::stored_workspace_path(std::path::Path::new(path))
                .to_string_lossy()
                .to_string(),
        );
        self.conn
            .query_optional_cached(
                &format!("SELECT {WORKSPACE_COLUMNS} FROM workspaces WHERE path = ?1"),
                db::params![canonical],
                workspace_from_row,
            )
            .await
    }

    /// Delete a workspace by name. The shared plans folder is removed first (fail-closed: a failed
    /// removal aborts the deletion), then context rows are cascaded, the Manager's session and its
    /// plans-changes baseline are deleted, the admin's `selected_workspace` is resolved onto
    /// [`crate::users::fallback_workspace_name`]'s pick, and every other user's selection naming it
    /// is cleared. The research runs are cancelled and swept first, and the job rows and undelivered
    /// stop notices are deleted in the workspace-row transaction. Returns the admin's active
    /// project.
    pub async fn delete(&self, name: &str) -> Result<Option<String>> {
        // Fail-closed: boot SKIPS jobs whose workspace is unresolvable, so a failed abandon
        // followed by a deleted row would orphan them permanently. The deletion aborts instead.
        let swept = crate::jobs::abandon_workspace_research_runs(name).await?;
        // Fail-closed: a plans folder that cannot be removed aborts the deletion before the row is
        // gone.
        crate::plans::remove(name).await?;
        let manager_id = crate::address::AgentAddress::manager(name).id();
        // Evict a live Manager conversation so it cannot append stale rows after the deletion.
        crate::agent::registry::AGENT_REGISTRY.cancel_by_agent_id(&manager_id);
        crate::agent::message_router::unregister_agent(&manager_id);
        crate::agent::registry::AGENT_REGISTRY.forget(&manager_id);
        let tx = self.conn.begin_tx().await?;
        tx.execute("DELETE FROM workspaces WHERE name = ?1", db::params![name])
            .await?;
        tx.execute(
            "DELETE FROM sessions WHERE agent_id = ?1",
            db::params![manager_id.as_str()],
        )
        .await?;
        tx.execute(
            "DELETE FROM session_metadata WHERE agent_id = ?1",
            db::params![manager_id.as_str()],
        )
        .await?;
        tx.execute(
            "UPDATE users SET selected_workspace = NULL WHERE selected_workspace = ?1",
            db::params![name],
        )
        .await?;
        let surviving = tx
            .query_map_strict("SELECT name FROM workspaces", db::params![], |row| {
                row.get::<String>(0)
            })
            .await?;
        let next = crate::users::fallback_workspace_name(surviving.iter().map(String::as_str));
        tx.execute(
            "UPDATE users SET selected_workspace = ?1 WHERE name = ?2 AND \
             (selected_workspace IS NULL \
              OR selected_workspace NOT IN (SELECT name FROM workspaces))",
            db::params![next, crate::users::ADMIN_USER_NAME],
        )
        .await?;
        let active_now = tx
            .query_map_strict(
                "SELECT selected_workspace FROM users WHERE name = ?1",
                db::params![crate::users::ADMIN_USER_NAME],
                |row| row.get::<Option<String>>(0),
            )
            .await?
            .into_iter()
            .next()
            .flatten();
        // Remaining job rows go with the workspace row in ONE atomic commit; CASCADE removes their
        // rosters.
        let remaining = tx
            .execute(
                "DELETE FROM jobs WHERE workspace_name = ?1",
                db::params![name],
            )
            .await?;
        tx.execute(
            "DELETE FROM pause_notices WHERE workspace_name = ?1",
            db::params![name],
        )
        .await?;
        tx.commit().await?;
        if swept > 0 || remaining > 0 {
            tracing::info!(
                workspace_name = name,
                swept_runs = swept,
                remaining_jobs = remaining,
                "abandoned workspace jobs"
            );
        }
        crate::workspace_index::remove_engine(name);
        clear_pending_pickup_cooldown(name);
        Ok(active_now)
    }

    pub async fn set_status(&self, name: &str, status: &WorkspaceStatus) -> Result<()> {
        self.exec_update_with_updated_at("status = ?", vec![Value::from(status.to_string())], name)
            .await
            .map(|_| ())
    }

    /// Atomically claim a pending workspace for its first discovery: `pending` → `analyzing`,
    /// returning the live `discovery_generation` from the same statement so a concurrent
    /// `rediscover` cannot race it. `Ok(None)` when the row was no longer pending — the caller must
    /// not spawn.
    pub(crate) async fn claim_pending_for_discovery(&self, name: &str) -> Result<Option<i64>> {
        self.conn
            .execute_optional(
                "UPDATE workspaces SET status = ?, updated_at = ? \
                 WHERE name = ? AND status = ? RETURNING discovery_generation",
                db::params![
                    WorkspaceStatus::Analyzing.to_string(),
                    db::now(),
                    name,
                    WorkspaceStatus::Pending.to_string()
                ],
                |row| row.get(0),
            )
            .await
    }

    /// Boot recovery: discovery leaves no job rows, so a workspace still `analyzing` at startup
    /// means a crashed run. Reclassify it to `pending`. Returns the number reclassified.
    pub async fn reclassify_analyzing_to_pending(&self) -> Result<u64> {
        let affected = self
            .conn
            .execute(
                "UPDATE workspaces SET status = ?, updated_at = ? WHERE status = ?",
                db::params![
                    WorkspaceStatus::Pending.to_string(),
                    db::now(),
                    WorkspaceStatus::Analyzing.to_string()
                ],
            )
            .await?;
        if affected > 0 {
            tracing::info!(
                count = affected,
                "Boot recovery: reclassified stranded analyzing workspaces to pending"
            );
        }
        Ok(affected)
    }

    /// Set or clear the maintenance toggle; a name with no row is an error (see `set_paused`).
    pub async fn set_maintenance_enabled(&self, name: &str, enabled: bool) -> Result<()> {
        let val: i64 = i64::from(enabled);
        // Enabling clears last_run_at so the maintainer runs on the next poll cycle.
        let set_clause = if enabled {
            "maintenance = ?, maintainer_last_run_at = NULL"
        } else {
            "maintenance = ?"
        };
        let affected = self
            .exec_update_with_updated_at(set_clause, vec![Value::from(val)], name)
            .await?;
        anyhow::ensure!(
            affected > 0,
            "No managed workspace exists under the name '{name}'."
        );
        if enabled {
            tracing::info!(workspace = name, "Maintainer enabled");
        } else {
            // Cancel any running maintainer so it stops creating tickets.
            if let Some(ws) = self.get_by_name(name).await? {
                crate::agent::registry::AGENT_REGISTRY
                    .cancel_by_role_and_workspace_path(Role::Maintainer.as_str(), &ws.path);
            }
            tracing::info!(workspace = name, "Maintainer disabled");
        }
        Ok(())
    }

    /// Record that the owner accepted this workspace's profile: what is confirmed is the settings
    /// as they stand, not a snapshot of the values.
    pub async fn confirm_profile(&self, name: &str) -> Result<u64> {
        let affected = self
            .exec_update_with_updated_at("profile_confirmed = 1", Vec::new(), name)
            .await?;
        anyhow::ensure!(
            affected > 0,
            "No managed workspace exists under the name '{name}'."
        );
        Ok(affected)
    }

    /// Store the fields the owner customised; `None` returns every field to the default.
    pub async fn set_profile(&self, name: &str, profile: Option<&str>) -> Result<u64> {
        let affected = self
            .exec_update_with_updated_at("profile = ?", vec![Value::from(profile)], name)
            .await?;
        anyhow::ensure!(
            affected > 0,
            "No managed workspace exists under the name '{name}'."
        );
        Ok(affected)
    }

    /// Set or clear the pipeline pause toggle. A name with no row is an error rather than a silent
    /// no-op: every caller reports the toggle as applied.
    ///
    /// Pausing is [`Self::pause_with_record`] with nothing to record, so there is one pause write;
    /// resuming is the plain update, followed by the two re-drives a resume owes.
    pub async fn set_paused(&self, name: &str, paused: bool) -> Result<()> {
        if paused {
            let stopped = self.pause_with_record(name, async |_, _| Ok(())).await?;
            anyhow::ensure!(
                stopped.is_some(),
                "No managed workspace exists under the name '{name}'."
            );
            return Ok(());
        }
        let affected = self
            .exec_update_with_updated_at("paused = ?", vec![Value::from(0)], name)
            .await?;
        anyhow::ensure!(
            affected > 0,
            "No managed workspace exists under the name '{name}'."
        );
        let ws = self.get_by_name(name).await?.ok_or_else(|| {
            anyhow::anyhow!("No managed workspace exists under the name '{name}'.")
        })?;
        // Clear the cooperative pause-stop flags so a resumed workspace does not freeze them.
        crate::agent::registry::AGENT_REGISTRY
            .clear_workspace_pause(&ws)
            .await;
        // The turns a pause kept are envelopes, not rounds: deliver them here.
        match crate::jobs::replay_pending_for_workspace(name).await {
            Ok(0) => {}
            Ok(delivered) => tracing::info!(
                workspace = name,
                delivered,
                "Delivered the turns a pause kept",
            ),
            Err(e) => tracing::warn!(
                workspace = name,
                error = %e,
                "Failed to deliver the turns a pause kept",
            ),
        }
        // The freeze stopped rounds mid-flight; resuming re-drives exactly those.
        match crate::jobs::resumable_for_workspace(name).await {
            Ok(jobs) => crate::pipeline::resume_jobs(jobs).await,
            Err(e) => tracing::warn!(
                workspace = name,
                error = %e,
                "Failed to re-drive the rounds a resume should pick up",
            ),
        }
        tracing::info!(workspace = name, "Workspace pipeline resumed");
        Ok(())
    }

    /// The one pause write: pause the workspace and run `record` in the SAME transaction, so a
    /// pause is never committed without the write that explains it — a stage death's notice.
    /// Returns whether this call performed the pause, or `None` when no such workspace exists. A
    /// workspace already paused is not paused again, but the cooperative freeze is signalled for it
    /// too.
    pub(crate) async fn pause_with_record(
        &self,
        name: &str,
        record: impl AsyncFnOnce(&db::TxGuard<'_>, bool) -> Result<()>,
    ) -> Result<Option<bool>> {
        let tx = self.conn.begin_tx().await?;
        let row = tx
            .query_map_strict(
                "SELECT paused, path FROM workspaces WHERE name = ?1",
                db::params![name.to_string()],
                |row| Ok::<_, anyhow::Error>((row.get::<i64>(0)?, row.get::<String>(1)?)),
            )
            .await?
            .into_iter()
            .next();
        let Some((paused, path)) = row else {
            tx.rollback().await?;
            return Ok(None);
        };
        let stopped = paused == 0;
        if stopped {
            tx.execute(
                "UPDATE workspaces SET paused = 1, updated_at = ?1 WHERE name = ?2",
                db::params![db::now(), name.to_string()],
            )
            .await?;
        }
        record(&tx, stopped).await?;
        tx.commit().await?;
        let workspace = crate::Workspace {
            name: name.to_string(),
            path,
            ..Default::default()
        };
        crate::agent::registry::AGENT_REGISTRY
            .cancel_by_workspace_pause(&workspace)
            .await;
        if stopped {
            tracing::info!(workspace = name, "Workspace pipeline paused");
        }
        Ok(Some(stopped))
    }

    /// Pause every managed workspace — the `mahbot paused` startup mode. Each row goes through
    /// [`Self::set_paused`]; rows already paused are untouched. Returns the number paused.
    pub async fn pause_all(&self) -> Result<usize> {
        let workspaces = self.list().await?;
        for ws in &workspaces {
            if !ws.paused {
                self.set_paused(&ws.name, true).await?;
            }
        }
        Ok(workspaces.len())
    }

    pub async fn set_maintainer_last_run_at(&self, name: &str, last_run_at: &str) -> Result<()> {
        self.exec_update_with_updated_at(
            "maintainer_last_run_at = ?",
            vec![Value::from(last_run_at)],
            name,
        )
        .await
        .map(|_| ())
    }

    pub(crate) async fn set_maintainer_recommendations(
        &self,
        name: &str,
        json: Option<&str>,
    ) -> Result<()> {
        self.exec_update_with_updated_at(
            "maintainer_recommendations = ?",
            vec![Value::from(json)],
            name,
        )
        .await
        .map(|_| ())
    }

    pub(crate) async fn get_maintainer_recommendations(
        &self,
        name: &str,
    ) -> Result<Option<String>> {
        Ok(self
            .conn
            .query_optional(
                "SELECT maintainer_recommendations FROM workspaces WHERE name = ?1",
                db::params![name],
                |row| row.get::<Option<String>>(0),
            )
            .await?
            .flatten())
    }

    /// Store discovered commands; the generation bump makes an in-flight discovery's write stale.
    pub(crate) async fn set_diagnostics(
        &self,
        name: &str,
        commands: &crate::DiagnosticsCommands,
    ) -> Result<()> {
        let json = serde_json::to_string(commands)?;
        self.exec_update_with_updated_at(
            "diagnostics = ?, diagnostics_generation = diagnostics_generation + 1",
            vec![Value::from(json)],
            name,
        )
        .await
        .map(|_| ())
    }

    pub(crate) async fn get_diagnostics(
        &self,
        name: &str,
    ) -> Result<Option<crate::DiagnosticsCommands>> {
        // query_optional + flatten preserves the NULL-vs-missing conflation: a NULL diagnostics
        // column and a missing row both yield None.
        let json: Option<String> = self
            .conn
            .query_optional(
                "SELECT diagnostics FROM workspaces WHERE name = ?1",
                db::params![name],
                |row| row.get::<Option<String>>(0),
            )
            .await?
            .flatten();
        Ok(json.map(|json| serde_json::from_str(&json)).transpose()?)
    }

    /// Clear all context rows (role-keyed and the general NULL-role one) for a workspace, so stale
    /// entries from a previous discovery do not persist.
    async fn clear_contexts(&self, name: &str) -> Result<()> {
        self.conn
            .execute(
                "DELETE FROM workspace_contexts WHERE workspace_name = ?1",
                db::params![name],
            )
            .await?;
        Ok(())
    }

    async fn get_generation(&self, name: &str, column: GenerationColumn) -> Result<i64> {
        self.conn
            .query_row(
                &format!("SELECT {} FROM workspaces WHERE name = ?1", column.name),
                db::params![name],
                |row| row.get(0),
            )
            .await
            .map_err(Into::into)
    }

    /// Trigger re-analysis: status back to `analyzing`, stale per-role contexts cleared, and
    /// analysis spawned with a fresh generation counter. Unlike [`Self::rediscover_diagnostics`] it
    /// does **not** clear diagnostics — they are preserved, and diagnostics discovery runs only
    /// when none exist yet. Manual Re-analyze bypasses the pickup cooldown, so any cooldown is
    /// cleared. The pause column is left alone and nothing refuses a re-analysis: reading is
    /// outside the freeze.
    pub async fn rediscover(&self, name: &str) -> Result<()> {
        let ws = self
            .get_by_name(name)
            .await?
            .ok_or_else(|| anyhow::anyhow!("Workspace {name} not found"))?;

        // Bump the discovery generation so a still-running task sees the mismatch and skips its
        // writes. NOTE: diagnostics is deliberately NOT cleared — user-managed ones survive.
        self.exec_update_with_updated_at(
            "discovery_generation = discovery_generation + 1, status = ?",
            vec![Value::from(WorkspaceStatus::Analyzing.to_string())],
            name,
        )
        .await?;

        clear_pending_pickup_cooldown(name);

        // Clear stale per-role context entries so old tasks cannot leave partial data behind.
        self.clear_contexts(name).await?;
        let generation = self
            .get_generation(name, GenerationColumn::DISCOVERY)
            .await?;
        // Discover diagnostics only on a never-analyzed workspace (the pickup's own rule).
        let discover_diagnostics = ws.diagnostics.is_none();
        spawn_workspace_discovery(&ws, generation, discover_diagnostics);

        Ok(())
    }

    /// Re-discover diagnostics commands for an existing workspace, without re-running per-role
    /// context discovery: bump the diagnostics generation (invalidating in-flight tasks), clear the
    /// current diagnostics, and spawn a diagnostics-only discovery. It touches no status, pause,
    /// per-role context or discovery generation.
    pub async fn rediscover_diagnostics(&self, name: &str) -> Result<()> {
        let ws = self
            .get_by_name(name)
            .await?
            .ok_or_else(|| anyhow::anyhow!("Workspace {name} not found"))?;

        // Bump diagnostics_generation and clear diagnostics so the fresh discovery starts from
        // scratch; the bump also cancels in-flight tasks. `discovery_generation` is untouched.
        self.exec_update_with_updated_at(
            "diagnostics_generation = diagnostics_generation + 1, diagnostics = NULL",
            vec![],
            name,
        )
        .await?;

        let generation = self
            .get_generation(name, GenerationColumn::DIAGNOSTICS)
            .await?;
        spawn_diagnostics_discovery(&ws, generation);

        Ok(())
    }

    pub async fn get_context(&self, name: &str, role: &str) -> Result<Option<String>> {
        self.conn
            .query_optional(
                "SELECT content FROM workspace_contexts WHERE workspace_name = ?1 AND role = ?2",
                db::params![name, role],
                |row| row.get::<String>(0),
            )
            .await
    }

    pub(crate) async fn set_context(&self, name: &str, role: &str, content: &str) -> Result<()> {
        self.conn
            .upsert_row(
                "UPDATE workspace_contexts SET content = ?1 \
                 WHERE workspace_name = ?2 AND role = ?3",
                || db::params![content, name, role],
                "INSERT INTO workspace_contexts (workspace_name, role, content) VALUES (?1, ?2, ?3) \
                 ON CONFLICT(workspace_name, role) DO NOTHING",
                db::params![name, role, content],
            )
            .await?;
        Ok(())
    }

    /// Get the general (non-role) workspace context, or `None` when discovery has not produced one
    /// yet.
    pub async fn get_general_context(&self, name: &str) -> Result<Option<String>> {
        self.conn
            .query_optional(
                "SELECT content FROM workspace_contexts WHERE workspace_name = ?1 AND role IS NULL",
                db::params![name],
                |row| row.get::<String>(0),
            )
            .await
    }

    /// Upsert the general (non-role) workspace context. The partial unique index guarantees at most
    /// one NULL-role row per workspace.
    pub(crate) async fn set_general_context(&self, name: &str, content: &str) -> Result<()> {
        self.conn
            .upsert_row(
                "UPDATE workspace_contexts SET content = ?1 \
                 WHERE workspace_name = ?2 AND role IS NULL",
                || db::params![content, name],
                "INSERT INTO workspace_contexts (workspace_name, role, content) VALUES (?1, NULL, ?2) \
                 ON CONFLICT(workspace_name) WHERE role IS NULL DO NOTHING",
                db::params![name, content],
            )
            .await?;
        Ok(())
    }

    /// Save the current set of open editor tabs for a workspace. Replaces all existing records for
    /// this workspace.
    pub async fn save_editor_tabs(&self, name: &str, tabs: &[EditorTabRecord]) -> Result<()> {
        let tx = self.conn.begin_tx().await?;
        tx.execute(
            "DELETE FROM editor_tabs WHERE workspace_name = ?1",
            db::params![name],
        )
        .await?;
        for tab in tabs {
            tx.execute(
                "INSERT INTO editor_tabs (workspace_name, file_path, tab_order, is_active, is_dirty, dirty_content) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                db::params![
                    name,
                    tab.file_path.clone(),
                    i64::try_from(tab.tab_order).unwrap_or(i64::MAX),
                    i64::from(tab.is_active),
                    i64::from(tab.is_dirty),
                    tab.dirty_content.clone(),
                ],
            )
            .await?;
        }
        tx.commit().await?;
        Ok(())
    }

    pub async fn load_editor_tabs(&self, name: &str) -> Result<Vec<EditorTabRecord>> {
        let rows = self.conn
            .query_map(
                &format!("SELECT {EDITOR_TAB_COLUMNS} FROM editor_tabs WHERE workspace_name = ?1 ORDER BY tab_order"),
                db::params![name],
                |row| -> std::result::Result<EditorTabRecord, String> {
                    Ok(EditorTabRecord {
                        file_path: row
                            .get::<String>(COL_ET_FILE_PATH)
                            .map_err(|e| format!("failed to read file_path: {e}"))?,
                        tab_order: usize::try_from(
                            row.get::<i64>(COL_ET_TAB_ORDER)
                                .map_err(|e| format!("failed to read tab_order: {e}"))?,
                        )
                        .unwrap_or(0),
                        is_active: row
                            .get::<bool>(COL_ET_IS_ACTIVE)
                            .map_err(|e| format!("failed to read is_active: {e}"))?,
                        is_dirty: row
                            .get::<bool>(COL_ET_IS_DIRTY)
                            .map_err(|e| format!("failed to read is_dirty: {e}"))?,
                        dirty_content: row
                            .get::<Option<String>>(COL_ET_DIRTY_CONTENT)
                            .map_err(|e| format!("failed to read dirty_content: {e}"))?,
                    })
                },
            )
            .await?;
        let mut tabs = Vec::new();
        for row in rows {
            let tab = row.map_err(|e| anyhow::anyhow!("Failed to parse editor tab row: {e}"))?;
            if tab.file_path.is_empty() || tab.file_path.trim().is_empty() {
                // Defense-in-depth: `file_path` is NOT NULL and DB errors propagate, but an empty
                // string could still appear — skip rather than resolve to the workspace root.
                warn!(
                    workspace = %name,
                    tab_order = tab.tab_order,
                    "Skipping editor tab with empty file_path — would resolve to workspace root"
                );
                continue;
            }
            tabs.push(tab);
        }
        Ok(tabs)
    }
}

/// A single editor tab record for persistence.
#[derive(Debug, Clone)]
pub struct EditorTabRecord {
    pub file_path: String,
    pub tab_order: usize,
    pub is_active: bool,
    pub is_dirty: bool,
    /// Unsaved buffer text when `is_dirty` is true.
    pub dirty_content: Option<String>,
}

/// The `config_kv` key holding the RFC 3339 UTC timestamp of the last nightly pass start. Not a
/// `workspaces` column: rows are deleted during rediscovery, so the stamp must outlive that churn.
pub(crate) const NIGHTLY_DISCOVERY_LAST_PASS_KV_KEY: &str = "nightly_discovery_last_pass_at";

/// Returns `true` when the given local hour falls within the nightly re-analysis window (2:00–3:00
/// AM, inclusive of 2, exclusive of 3).
fn is_nightly_check_hour(local_hour: u32) -> bool {
    (2..3).contains(&local_hour)
}

/// Whether the rolling 7-day gate allows a nightly pass: no pass recorded yet, an unparseable
/// timestamp (fail-open — the pass-start write self-heals it), or at least 7 × 24 h of wall-clock
/// time since the recorded start (DST-safe). A future timestamp blocks the pass.
fn nightly_gate_allows(last_pass_at: Option<&str>, now: DateTime<Utc>) -> bool {
    match last_pass_at {
        None => true,
        Some(raw) => match db::parse_utc_timestamp(raw) {
            Ok(last) => now.signed_duration_since(last) >= chrono::Duration::days(7),
            Err(e) => {
                warn!(
                    nightly_discovery_last_pass_at = %raw,
                    error = %e,
                    "Failed to parse nightly discovery last-pass timestamp, letting through"
                );
                true
            }
        },
    }
}

/// Evaluate the 7-day gate and, when the pass is allowed, record the pass start in `config_kv`
/// BEFORE any workspace processing: a pass that starts counts even if it finds nothing. A read
/// failure fails open; a pass-start write failure fails closed.
async fn nightly_gate_should_run(config_store: Option<&ConfigStore>) -> bool {
    // Fail-open on read.
    let last_pass_at = if let Some(store) = config_store {
        match store.get_kv(NIGHTLY_DISCOVERY_LAST_PASS_KV_KEY).await {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "Nightly check: failed to read last-pass timestamp — running pass ungated"
                );
                None
            }
        }
    } else {
        tracing::warn!("Nightly check: CONFIG_STORE not initialized — running pass ungated");
        None
    };

    if !nightly_gate_allows(last_pass_at.as_deref(), Utc::now()) {
        tracing::debug!("Nightly check: last pass is less than 7 days old — skipping this night");
        return false;
    }

    // Record the pass start. Fail-closed: skip the pass when the timestamp cannot be recorded.
    if let Some(store) = config_store {
        let started_at = db::now();
        if let Err(e) = store
            .set_kv(NIGHTLY_DISCOVERY_LAST_PASS_KV_KEY, &started_at)
            .await
        {
            tracing::warn!(
                error = %e,
                "Nightly check: failed to record pass start — skipping this pass"
            );
            return false;
        }
    }

    true
}

/// Returns `true` when rediscovery should be triggered because the workspace has new git commits
/// relative to its stored analysis state.
fn has_new_commits(last_analyzed_commit: Option<&str>, current_hash: &str) -> bool {
    match last_analyzed_commit {
        Some(stored) => stored != current_hash,
        None => true,
    }
}

/// Run the nightly re-analysis loop: wake every 30 minutes and, inside the 2:00–3:00 AM local
/// window, rediscover each Ready workspace whose HEAD differs from the stored analysis commit. The
/// pass is gated to at most one per 7 days; missed windows do not accumulate. An empty pass still
/// counts — the stamp is written before the pass — so the next waits for the next eligible night.
/// Workspaces are processed sequentially; a non-git workspace or one whose path is gone is skipped.
pub async fn run_nightly_check_loop() {
    let interval = Duration::from_mins(30);
    let shutdown = crate::shutdown::shutdown_token();

    loop {
        if !crate::shutdown::sleep_or_shutdown_or_drain(interval).await {
            break;
        }

        if !is_nightly_check_hour(chrono::Local::now().hour()) {
            continue;
        }

        // Rolling frequency gate: at most one pass per 7 days, measured from pass start.
        if !nightly_gate_should_run(crate::config_db::CONFIG_STORE.get()).await {
            continue;
        }

        let store = if let Some(s) = WORKSPACES.get() {
            s.clone()
        } else {
            tracing::warn!("Nightly check: WORKSPACES not initialized");
            continue;
        };

        let workspaces = match store.list().await {
            Ok(list) => list,
            Err(e) => {
                tracing::warn!(error = %e, "Nightly check: failed to list workspaces");
                continue;
            }
        };

        // Process Ready workspaces sequentially to avoid LLM resource spikes.
        for ws in &workspaces {
            if shutdown.is_cancelled() {
                break;
            }

            // A paused workspace is re-analysed like any other: discovery reads the folder.
            if ws.status != WorkspaceStatus::Ready {
                continue;
            }

            let repo_path = std::path::Path::new(&ws.path);

            let current_hash = match crate::git::commands::run_git_head(repo_path).await {
                Ok(hash) => hash,
                Err(e) => {
                    // Non-git workspace, no commits, or git not available — skip.
                    tracing::debug!(
                        workspace = %ws.name,
                        error = %e,
                        "Nightly check: git rev-parse HEAD failed — skipping workspace",
                    );
                    continue;
                }
            };

            let should_rediscover =
                has_new_commits(ws.last_analyzed_commit.as_deref(), &current_hash);

            if !should_rediscover {
                tracing::debug!(
                    workspace = %ws.name,
                    "Nightly check: no new commits — skipping",
                );
                continue;
            }

            tracing::info!(
                workspace = %ws.name,
                "Nightly check: new commits detected — triggering rediscover",
            );

            if let Err(e) = store.rediscover(&ws.name).await {
                tracing::warn!(
                    workspace = %ws.name,
                    error = %e,
                    "Nightly check: rediscover failed",
                );
                continue;
            }

            await_discovery(&store, &ws.name, &shutdown).await;
        }
    }
}

/// Wait for a discovery pass to finish before the nightly loop moves on: status polled every 10
/// seconds, with a generous 4-hour deadline.
async fn await_discovery(
    store: &WorkspaceStore,
    name: &str,
    shutdown: &tokio_util::sync::CancellationToken,
) {
    let deadline = std::time::Instant::now() + Duration::from_hours(4);
    loop {
        if shutdown.is_cancelled() {
            return;
        }
        if std::time::Instant::now() >= deadline {
            tracing::warn!(
                workspace = %name,
                "Nightly check: discovery timed out — proceeding to next workspace",
            );
            return;
        }
        tokio::time::sleep(Duration::from_secs(10)).await;
        match store.get_by_name(name).await {
            Ok(Some(current)) if current.status != WorkspaceStatus::Analyzing => return,
            Ok(_) => {}
            Err(e) => {
                tracing::warn!(
                    workspace = %name,
                    error = %e,
                    "Nightly check: failed to poll workspace status",
                );
                return;
            }
        }
    }
}

#[cfg(test)]
#[must_use]
pub fn test_ws(path: impl AsRef<std::path::Path>) -> Workspace {
    Workspace::from_path(path.as_ref())
}

#[cfg(test)]
#[must_use]
pub fn test_ws_named(path: &str, name: &str) -> Workspace {
    Workspace {
        name: name.to_string(),
        path: path.to_string(),
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    async fn test_store() -> (WorkspaceStore, TempDir) {
        crate::open_test_store!(WorkspaceStore, "workspace")
    }

    async fn insert_direct(
        store: &WorkspaceStore,
        name: &str,
        path: &str,
        paused: bool,
        maintenance_enabled: bool,
        discovery_generation: i64,
        diagnostics_generation: i64,
    ) -> Workspace {
        let now = crate::db::now();
        let paused_int: i64 = i64::from(paused);
        let maint_int: i64 = i64::from(maintenance_enabled);
        store
            .conn
            .execute(
                "INSERT INTO workspaces (name, path, created_at, updated_at, paused, maintenance, discovery_generation, diagnostics_generation, profile_confirmed) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 1)",
                crate::db::params![name, path, now.clone(), now.clone(), paused_int, maint_int, discovery_generation, diagnostics_generation],
            )
            .await
            .expect("insert workspace");
        Workspace {
            name: name.to_string(),
            path: path.to_string(),
            status: WorkspaceStatus::Pending,
            maintenance_enabled,
            paused,
            maintainer_last_run_at: None,
            diagnostics: None,
            last_analyzed_commit: None,
            profile_confirmed: true,
            profile: None,
        }
    }

    #[tokio::test]
    async fn pause_all_pauses_every_managed_workspace() {
        let (store, _tmp) = test_store().await;
        insert_direct(&store, "all_ready", "/tmp/all_ready", false, false, 0, 0).await;
        insert_direct(&store, "all_paused", "/tmp/all_paused", true, false, 0, 0).await;

        assert_eq!(store.pause_all().await.unwrap(), 2);
        for name in ["all_ready", "all_paused"] {
            let ws = store.get_by_name(name).await.unwrap().expect("exists");
            assert!(ws.paused, "{name} must be paused");
        }
    }

    #[tokio::test]
    async fn a_finished_discovery_leaves_a_pause_in_force() {
        for (suffix, generation) in [("gen0", 0), ("gen1", 1)] {
            let (store, _tmp) = test_store().await;
            insert_direct(
                &store,
                suffix,
                &format!("/tmp/{suffix}"),
                true,
                false,
                generation,
                generation,
            )
            .await;
            finalize_discovery(
                &store,
                suffix,
                &format!("/tmp/{suffix}"),
                generation,
                Outcome::Done,
                &[],
            )
            .await;

            let ws = store
                .get_by_name(suffix)
                .await
                .expect("fetch")
                .expect("exists");
            assert!(
                ws.paused,
                "a pause set before the round finished must survive it (gen {generation})"
            );
            assert_eq!(
                ws.status,
                WorkspaceStatus::Ready,
                "Status should be 'ready'"
            );
        }
    }

    #[tokio::test]
    async fn finalize_discovery_stale_generation_skips_writes() {
        let (store, _tmp) = test_store().await;
        insert_direct(&store, "stale", "/tmp/stale", true, false, 0, 0).await;

        store
            .exec_update_with_updated_at("discovery_generation = 1", vec![], "stale")
            .await
            .expect("bump generation");

        finalize_discovery(&store, "stale", "/tmp/stale", 0, Outcome::Done, &[]).await;

        let ws = store
            .get_by_name("stale")
            .await
            .expect("fetch")
            .expect("exists");
        assert!(
            ws.paused,
            "Should stay paused — writes skipped by generation guard"
        );
        assert_eq!(
            ws.status,
            WorkspaceStatus::Pending,
            "Status should remain unchanged — writes skipped"
        );
    }

    #[tokio::test]
    #[serial_test::serial(config_persist)] // swaps the process-global CONFIG
    async fn add_persists_and_returns_the_workspace_row() {
        let (store, _tmp) = test_store().await;
        let dir = TempDir::new().expect("temp dir for workspace path");

        crate::workspace_index::init_global();
        let _ = crate::config::CONFIG.try_set_storage_root(crate::util::test::test_root().clone());
        crate::config::CONFIG.swap(crate::config::ConfigData::STRUCT_FIELDS_DEFAULT);

        let ws = store
            .add("add_test", dir.path().to_str().unwrap())
            .await
            .expect("add workspace");

        assert!(
            !ws.paused,
            "add() must return an unpaused Workspace: its status, not a pause, keeps the \
             pipeline out until discovery completes"
        );
        assert_eq!(
            ws.status,
            WorkspaceStatus::Pending,
            "add() must return a Workspace with status = pending — \
             discovery is deferred to the pickup step until the provider is configured"
        );
        assert!(
            !ws.maintenance_enabled,
            "add() must return a Workspace with maintenance_enabled = false"
        );

        assert_eq!(
            std::fs::canonicalize(&ws.path).expect("the platform must resolve the stored root"),
            std::fs::canonicalize(dir.path()).expect("canonicalize the managed dir"),
            "the stored root must resolve to the managed directory"
        );
        assert!(
            !ws.path.contains(r"\\?\"),
            "no consumer may receive the platform's verbatim form: {:?}",
            ws.path
        );
        assert!(
            ws.path.ends_with(std::path::MAIN_SEPARATOR),
            "a managed root keeps the trailing separator it has always been \
             shown with: {:?}",
            ws.path
        );

        let fetched = store
            .get_by_name("add_test")
            .await
            .expect("fetch")
            .expect("exists");
        assert!(
            !fetched.paused,
            "Persisted workspace must not be born paused"
        );
        assert_eq!(
            fetched.status,
            WorkspaceStatus::Pending,
            "Persisted workspace must have status = pending"
        );
    }

    #[tokio::test]
    #[serial_test::serial(config_persist)] // swaps the process-global CONFIG
    async fn add_refuses_a_folder_or_name_that_is_already_managed() {
        let (store, _tmp) = test_store().await;
        let first = TempDir::new().expect("temp dir for the managed folder");
        let second = TempDir::new().expect("temp dir for the second folder");
        crate::workspace_index::init_global();
        let _ = crate::config::CONFIG.try_set_storage_root(crate::util::test::test_root().clone());
        crate::config::CONFIG.swap(crate::config::ConfigData::STRUCT_FIELDS_DEFAULT);

        store
            .add("dup_test", first.path().to_str().unwrap())
            .await
            .expect("the first add lands");

        let same_folder = store
            .add("dup_other", first.path().to_str().unwrap())
            .await
            .expect_err("the folder is already managed");
        assert!(
            same_folder
                .to_string()
                .contains("already managed as workspace 'dup_test'"),
            "got: {same_folder}"
        );
        let same_name = store
            .add("dup_test", second.path().to_str().unwrap())
            .await
            .expect_err("the name is already taken");
        assert!(
            same_name
                .to_string()
                .contains("a workspace named 'dup_test' already exists"),
            "got: {same_name}"
        );
        assert_eq!(
            store.list().await.expect("list").len(),
            1,
            "a refused add leaves no row behind"
        );
    }

    #[tokio::test]
    #[serial_test::serial(config_persist)] // swaps the process-global CONFIG
    async fn add_initialises_a_repository_only_when_the_folder_has_none() {
        let (store, _tmp) = test_store().await;
        crate::workspace_index::init_global();
        let _ = crate::config::CONFIG.try_set_storage_root(crate::util::test::test_root().clone());
        crate::config::CONFIG.swap(crate::config::ConfigData::STRUCT_FIELDS_DEFAULT);

        let fresh = TempDir::new().expect("temp dir for workspace path");
        store
            .add("add_git_fresh", fresh.path().to_str().unwrap())
            .await
            .expect("add workspace");
        let entries: Vec<_> = std::fs::read_dir(fresh.path())
            .expect("read the added folder")
            .map(|entry| entry.expect("entry").file_name())
            .collect();
        assert_eq!(
            entries,
            [std::ffi::OsString::from(".git")],
            "`git init` must be all the add creates in the folder"
        );
        assert!(
            crate::git::commands::run_git_command(fresh.path(), &["rev-parse", "HEAD"])
                .await
                .is_err(),
            "the initialised repository must have no commit"
        );

        let (_repo, repo_path) = crate::util::test::init_temp_repo();
        let head_before = crate::git::commands::run_git_command(&repo_path, &["rev-parse", "HEAD"])
            .await
            .expect("read HEAD before the add");
        store
            .add("add_git_existing", repo_path.to_str().unwrap())
            .await
            .expect("add existing repository");
        let head_after = crate::git::commands::run_git_command(&repo_path, &["rev-parse", "HEAD"])
            .await
            .expect("read HEAD after the add");
        assert_eq!(
            head_before, head_after,
            "an existing repository must be left exactly as it was"
        );
    }

    #[tokio::test]
    async fn claim_pending_for_discovery_is_atomic_and_returns_live_generation() {
        let (store, _tmp) = test_store().await;
        insert_direct(&store, "pickup", "/tmp/pickup", false, false, 3, 0).await;

        let generation = store
            .claim_pending_for_discovery("pickup")
            .await
            .expect("claim")
            .expect("pending row should be claimable");
        assert_eq!(generation, 3, "must return the live discovery_generation");

        let ws = store
            .get_by_name("pickup")
            .await
            .expect("fetch")
            .expect("exists");
        assert_eq!(
            ws.status,
            WorkspaceStatus::Analyzing,
            "claim must transition pending → analyzing"
        );
        assert!(
            !ws.paused,
            "the claim does not pause: the analyzing status is what keeps the pipeline out"
        );

        let second = store
            .claim_pending_for_discovery("pickup")
            .await
            .expect("claim");
        assert!(
            second.is_none(),
            "a non-pending row must not be claimable twice"
        );
    }

    #[tokio::test]
    async fn delete_resolves_the_admin_selection_and_clears_guests() {
        // `delete()` abandons jobs through the session store; that is a no-op — selection only.
        crate::util::test::init_test_stores().await;
        let (store, _tmp) = test_store().await;
        crate::workspace_index::init_global();
        for name in ["doomed_ws", "survivor_a", "survivor_b", "survivor_c"] {
            insert_direct(&store, name, &format!("/tmp/{name}"), false, false, 0, 0).await;
        }

        for (name, ws) in [
            ("alice", Some("doomed_ws")),
            ("bob", Some("doomed_ws")),
            ("carol", Some("other_ws")),
            ("dave", None),
            (crate::users::ADMIN_USER_NAME, Some("doomed_ws")),
        ] {
            store
                .conn
                .execute(
                    "INSERT INTO users (name, selected_workspace) VALUES (?1, ?2)",
                    crate::db::params![name, ws],
                )
                .await
                .expect("seed user");
        }

        assert_eq!(
            store.delete("doomed_ws").await.expect("delete workspace"),
            Some("survivor_a".to_string())
        );

        assert!(
            store.get_by_name("doomed_ws").await.unwrap().is_none(),
            "the workspace row must be deleted"
        );

        for name in ["alice", "bob"] {
            let selected = selected_workspace(&store, name).await;
            assert_eq!(selected, None, "{name}'s selection must be cleared");
        }
        assert_eq!(
            selected_workspace(&store, crate::users::ADMIN_USER_NAME)
                .await
                .as_deref(),
            Some("survivor_a")
        );

        assert_eq!(
            selected_workspace(&store, "carol").await.as_deref(),
            Some("other_ws")
        );
        assert_eq!(selected_workspace(&store, "dave").await, None);

        assert_eq!(
            store.delete("survivor_c").await.expect("delete workspace"),
            Some("survivor_a".to_string())
        );
        assert_eq!(
            selected_workspace(&store, crate::users::ADMIN_USER_NAME)
                .await
                .as_deref(),
            Some("survivor_a")
        );

        store
            .conn
            .execute(
                "UPDATE users SET selected_workspace = NULL WHERE name = ?1",
                crate::db::params![crate::users::ADMIN_USER_NAME],
            )
            .await
            .expect("clear the admin selection");
        assert_eq!(
            store.delete("survivor_b").await.expect("delete workspace"),
            Some("survivor_a".to_string())
        );

        assert_eq!(
            store.delete("survivor_a").await.expect("delete workspace"),
            None
        );
        assert_eq!(
            selected_workspace(&store, crate::users::ADMIN_USER_NAME).await,
            None
        );
    }

    async fn selected_workspace(store: &WorkspaceStore, name: &str) -> Option<String> {
        store
            .conn
            .query_optional(
                "SELECT selected_workspace FROM users WHERE name = ?1",
                crate::db::params![name],
                |row| row.get::<Option<String>>(0),
            )
            .await
            .expect("query user workspace")
            .flatten()
    }

    #[test]
    fn an_invalid_confirmed_profile_is_reported_to_the_owner_but_never_gates_the_pipeline() {
        let ws = Workspace {
            profile: Some("not json".to_string()),
            profile_confirmed: true,
            ..test_ws_named("/tmp/ws_invalid_profile", "ws_invalid_profile")
        };
        let reported = status_reason(&crate::workspace_profile::read(&ws))
            .expect("the owner is told the profile is invalid");
        assert!(
            reported.contains("confirmed profile is invalid") && reported.contains("default"),
            "got: {reported}"
        );
        assert!(
            pipeline_gate(&crate::workspace_profile::read(&ws)).is_none(),
            "an invalid profile never stops the workspace"
        );
    }
    #[tokio::test]
    async fn add_creates_plans_folder_and_delete_removes_it_with_manager_state() {
        crate::util::test::init_test_stores().await;
        let (store, _tmp) = test_store().await;
        crate::workspace_index::init_global();
        let name = "plans_lifecycle_ws";
        let first = TempDir::new().unwrap();
        store
            .add(name, first.path().to_str().unwrap())
            .await
            .expect("add workspace");
        let plans = crate::plans::folder_path(name).expect("safe workspace name");
        assert!(plans.is_dir(), "add creates the plans folder");
        std::fs::write(plans.join("draft.md"), "draft").unwrap();
        crate::workspace_index::get_or_init_engine(&crate::plans::engine_name(name), &plans)
            .expect("plans engine");

        let manager_id = crate::address::AgentAddress::manager(name).id();
        let now = crate::db::now();
        let conn = &store.conn;
        conn.execute(
            "INSERT INTO session_metadata (agent_id, last_activity, message_count) \
             VALUES (?1, ?2, 0)",
            crate::db::params![manager_id.as_str(), now.clone()],
        )
        .await
        .unwrap();
        conn.execute(
            "INSERT INTO sessions (agent_id, role, content, created_at) \
             VALUES (?1, 'user', 'hi', ?2)",
            crate::db::params![manager_id.as_str(), now],
        )
        .await
        .unwrap();
        conn.execute(
            "INSERT INTO session_personal_changes (agent_id, baseline) VALUES (?1, '{}')",
            crate::db::params![manager_id.as_str()],
        )
        .await
        .unwrap();

        store.delete(name).await.expect("delete workspace");
        assert!(!plans.exists(), "delete removes the plans folder");
        let session = conn
            .query_optional(
                "SELECT agent_id FROM sessions WHERE agent_id = ?1",
                crate::db::params![manager_id.as_str()],
                |row| row.get::<String>(0),
            )
            .await
            .unwrap();
        assert!(session.is_none(), "the Manager's session rows are gone");
        let meta = conn
            .query_optional(
                "SELECT agent_id FROM session_metadata WHERE agent_id = ?1",
                crate::db::params![manager_id.as_str()],
                |row| row.get::<String>(0),
            )
            .await
            .unwrap();
        assert!(meta.is_none(), "the Manager's session metadata is gone");
        let baseline = conn
            .query_optional(
                "SELECT agent_id FROM session_personal_changes WHERE agent_id = ?1",
                crate::db::params![manager_id.as_str()],
                |row| row.get::<String>(0),
            )
            .await
            .unwrap();
        assert!(baseline.is_none(), "the plans-changes baseline is gone");
        assert!(
            crate::workspace_index::get_engine_by_name(&crate::plans::engine_name(name)).is_none(),
            "the plans engine is released"
        );

        let second = TempDir::new().unwrap();
        store
            .add(name, second.path().to_str().unwrap())
            .await
            .expect("re-add workspace");
        assert!(
            plans.is_dir(),
            "a re-added workspace gets its plans folder back"
        );
        assert!(
            std::fs::read_dir(&plans).unwrap().next().is_none(),
            "a re-added workspace starts with an empty plans folder"
        );
    }

    #[tokio::test]
    async fn add_refuses_a_path_overlapping_plans_and_case_insensitive_duplicate_names() {
        crate::util::test::init_test_stores().await;
        let (store, _tmp) = test_store().await;
        crate::workspace_index::init_global();

        let enclosing = crate::plans::plans_root()
            .parent()
            .expect("plans root has a parent")
            .to_path_buf();
        let err = store
            .add("overlap_ws", enclosing.to_str().unwrap())
            .await
            .expect_err("a folder enclosing the plans root is refused");
        assert!(
            err.to_string()
                .contains("overlaps the product's plans folder"),
            "got: {err}"
        );

        let first = TempDir::new().unwrap();
        let second = TempDir::new().unwrap();
        let name = "case_ws";
        store
            .add(name, first.path().to_str().unwrap())
            .await
            .expect("add workspace");
        let err = store
            .add(&name.to_ascii_uppercase(), second.path().to_str().unwrap())
            .await
            .expect_err("a case-only duplicate name is refused");
        assert!(err.to_string().contains("already exists"), "got: {err}");
        store.delete(name).await.expect("delete workspace");
    }

    #[tokio::test]
    async fn add_refuses_a_reserved_device_name() {
        crate::util::test::init_test_stores().await;
        let (store, _tmp) = test_store().await;
        crate::workspace_index::init_global();
        let dir = TempDir::new().unwrap();
        for name in ["con", "PRN", "aux", "nul"] {
            let err = store
                .add(name, dir.path().to_str().unwrap())
                .await
                .expect_err("a reserved device name is refused");
            assert!(
                err.to_string().contains("reserves for a device"),
                "got: {err}"
            );
            assert_eq!(
                crate::plans::folder_path(name),
                None,
                "{name:?} must not name a plans folder"
            );
        }
    }
}
