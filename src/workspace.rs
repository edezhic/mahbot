//! Workspace storage — persisted workspace metadata and contexts, plus workspace analysis: a
//! Discovery agent explores a new workspace and produces role-specific context summaries.

use crate::Role;
use crate::Workspace;
use crate::WorkspaceStatus;
use crate::agent::role::DIAGNOSTICS_ROLE;
use crate::config_db::ConfigStore;
use crate::db::{self, Value};
use crate::util::UnwrapPoison;
use crate::workspace_profile::{ProfileRead, ProfileState};
use anyhow::{Context, Result};
use chrono::{DateTime, Timelike, Utc};
use std::collections::HashMap;
use std::path::Path;
use std::sync::LazyLock;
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
        CONTEXT_COLLECTED_AT   => "context_collected_at",
        CONTEXT_COLLECTED_COMMIT => "context_collected_commit",
        PROFILE_CONFIRMED      => "profile_confirmed",
        PROFILE                => "profile",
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

/// Read `column` for `workspace_name`, attaching the workspace and column to a store error.
async fn read_generation(
    storage: &WorkspaceStore,
    workspace_name: &str,
    column: GenerationColumn,
) -> Result<i64> {
    storage
        .get_generation(workspace_name, column)
        .await
        .with_context(|| {
            format!(
                "failed to read {} for workspace '{workspace_name}'",
                column.name
            )
        })
}

/// When and on which commit a discovery pass started: captured as the pass places its rows, so a
/// successful completion records what the pass actually read rather than what HEAD is at settle.
#[derive(Clone)]
struct PassProvenance {
    collected_at: String,
    collected_commit: Option<String>,
}

impl PassProvenance {
    fn from_work(work: &serde_json::Value) -> Option<Self> {
        let collected_at = work.get("collected_at")?.as_str()?.to_string();
        let collected_commit = work
            .get("collected_commit")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string);
        Some(Self {
            collected_at,
            collected_commit,
        })
    }
}

/// Place one discovery row inside `tx` (`sender = system`, `is_request = false`) into the
/// workspace's named discovery conversation and return the conversation id. `generation` guards the
/// answer's write against the row's own column; `pass` is the discovery generation of the pass the
/// row belongs to (absent for a standalone diagnostics refresh, which never moves the status), and
/// `provenance` the pass-start capture that completion records as the context's provenance.
async fn place_discovery_row_tx(
    tx: &crate::db::TxGuard<'_>,
    workspace: &str,
    label: &str,
    prompt: &str,
    generation: i64,
    pass: Option<i64>,
    provenance: Option<&PassProvenance>,
) -> Result<String> {
    let conversation = crate::conversations::ensure_named_tx(
        tx,
        &crate::conversations::NewConversation::new(crate::conversations::Kind::Discovery)
            .scope(workspace)
            .name(label)
            .workspace(workspace)
            .account(crate::users::ADMIN_USER_NAME),
    )
    .await?;
    let mut work = serde_json::json!({ "generation": generation });
    if let Some(pass) = pass {
        work["pass"] = serde_json::json!(pass);
    }
    if let Some(provenance) = provenance {
        work["collected_at"] = serde_json::json!(provenance.collected_at);
        if let Some(commit) = &provenance.collected_commit {
            work["collected_commit"] = serde_json::json!(commit);
        }
    }
    if label == DIAGNOSTICS_ROLE {
        // The diagnostics answer is transformed into the commands JSON by the row's schema, and its
        // extraction instruction says what each command is and how multi-language projects chain.
        work["schema"] = diagnostics_schema();
        work["guidance"] =
            serde_json::json!(crate::prompt::load_prompt("extraction/diagnostics.md"));
    }
    let message = crate::agent_messages::NewMessage::new(
        conversation.id.clone(),
        crate::agent_messages::SYSTEM,
        prompt.to_string(),
    )
    .request(false)
    .workspace(workspace)
    .work(Some(work));
    crate::agent_messages::insert_tx(tx, &message).await?;
    Ok(conversation.id)
}

/// The `work.schema` of a diagnostics discovery row: the answer is transformed into the
/// [`crate::DiagnosticsCommands`] JSON before the row settles.
fn diagnostics_schema() -> serde_json::Value {
    let command = serde_json::json!({ "type": ["string", "null"] });
    serde_json::json!({
        "type": "object",
        "properties": {
            "format": command,
            "format_check": command,
            "lint": command,
            "lint_fix": command,
            "type_check": command,
            "build": command,
            "unit_test": command,
        },
        "required": [
            "format", "format_check", "lint", "lint_fix", "type_check", "build", "unit_test"
        ],
        "additionalProperties": false,
    })
}

/// Persist one discovery conversation's answer after its turn committed. A pass row's answer is
/// stored by [`settle_discovery_pass`] — it writes every done row of the pass once the pass is
/// terminal — so only a standalone row (no `pass`, a diagnostics refresh) is written here.
/// `work` is the settled row's own work (its generation and, for a pass row, the pass it belongs
/// to); a row whose generation no longer matches the workspace's current generation is stale and
/// writes nothing. A DB error propagates — the workspace stays `analyzing` and the minute sweep
/// retries the pass; an answer that cannot be stored fails its row (a genuine failure of the
/// pass).
pub(crate) async fn persist_discovery_answer(
    conv: &crate::conversations::Conversation,
    row_id: i64,
    answer: Option<&str>,
    work: Option<&serde_json::Value>,
) -> Result<()> {
    let workspace = if conv.scope.is_empty() {
        conv.workspace.as_str()
    } else {
        conv.scope.as_str()
    };
    if workspace.is_empty() {
        return Ok(());
    }
    let label = conv.name.as_str();
    let storage = WORKSPACES
        .get()
        .context("WORKSPACES not initialized")?
        .clone();
    let Some(ws) = storage.get_by_name(workspace).await? else {
        return Ok(());
    };
    let generation = work
        .and_then(|work| work.get("generation"))
        .and_then(serde_json::Value::as_i64);
    let Some(generation) = generation else {
        tracing::warn!(
            workspace_name = workspace,
            label = %label,
            "Discovery row carries no generation — skipping stale write"
        );
        return Ok(());
    };
    let column = if label == DIAGNOSTICS_ROLE {
        GenerationColumn::DIAGNOSTICS
    } else {
        GenerationColumn::DISCOVERY
    };
    let current = read_generation(&storage, workspace, column).await?;
    if current != generation {
        tracing::warn!(
            workspace_name = workspace,
            captured_gen = generation,
            current_gen = current,
            label = %label,
            "{} generation mismatch — skipping stale write",
            column.log_label
        );
        return Ok(());
    }
    let pass = work
        .and_then(|work| work.get("pass"))
        .and_then(serde_json::Value::as_i64);
    if let Some(pass) = pass {
        return settle_discovery_pass(&storage, workspace, &ws.path, pass).await;
    }
    if let AnswerWrite::Rejected(reason) =
        write_discovery_answer(&storage, workspace, label, answer).await?
    {
        fail_discovery_row(row_id, &reason).await?;
    }
    Ok(())
}

/// What storing one discovery answer produced.
enum AnswerWrite {
    Stored,
    /// The answer could not be read as the workspace data it stands for: a genuine failure of the
    /// row.
    Rejected(String),
}

/// Store one discovery conversation's answer into the workspace's context (or diagnostics). A DB
/// error propagates; an answer that cannot be read is [`AnswerWrite::Rejected`].
async fn write_discovery_answer(
    storage: &WorkspaceStore,
    workspace: &str,
    label: &str,
    answer: Option<&str>,
) -> Result<AnswerWrite> {
    let text = answer.unwrap_or("").trim();
    if label == DIAGNOSTICS_ROLE {
        let Ok(cmds) = crate::util::json::parse_fenced_json::<crate::DiagnosticsCommands>(text)
        else {
            return Ok(AnswerWrite::Rejected(
                "diagnostics discovery did not return the expected JSON".to_string(),
            ));
        };
        storage.set_diagnostics(workspace, &cmds).await?;
    } else if text.is_empty() {
        return Ok(AnswerWrite::Rejected(format!(
            "discovery returned an empty answer for '{label}'"
        )));
    } else if label == "general" {
        storage.set_general_context(workspace, text).await?;
    } else {
        storage.set_context(workspace, label, text).await?;
    }
    Ok(AnswerWrite::Stored)
}

/// Fail a settled discovery row whose answer could not be stored, so its pass sees a genuine
/// failure instead of a `done` row.
async fn fail_discovery_row(row_id: i64, reason: &str) -> Result<()> {
    let conn = &crate::session::store().conn;
    let reason = reason.to_string();
    crate::db::write_tx(conn, move |tx| {
        let reason = reason.clone();
        Box::pin(async move {
            crate::agent_messages::fail_done_row_tx(tx, row_id, &reason).await?;
            Ok::<(), anyhow::Error>(())
        })
    })
    .await
}

/// The aggregate outcome of one discovery pass, once every row of it is terminal.
enum DiscoveryPassOutcome {
    Done,
    /// Every failure was provider-class: the workspace returns to `pending` and the pickup retries
    /// after the cooldown.
    Deferred,
    /// At least one genuine failure: the workspace goes `failed`, terminal.
    Failed,
}

/// One discovery conversation's latest row, as the pass aggregation sees it.
struct DiscoveryRow {
    id: i64,
    label: String,
    status: String,
    answer: Option<String>,
    transient: bool,
}

/// Settle one discovery pass from the latest row of every discovery conversation of the workspace:
/// nothing moves while a row of the pass is unfinished. Every `done` row's answer is stored into
/// the workspace (idempotent; a DB error propagates so the minute sweep retries), an answer that
/// cannot be stored fails its row, and the pass outcome then moves an `analyzing` workspace:
/// `done` → `ready` with the analysed commit and the pass-start collection provenance, a
/// provider-class failure → `pending` with the pickup cooldown armed, a genuine failure → `failed`.
async fn settle_discovery_pass(
    storage: &WorkspaceStore,
    ws_name: &str,
    ws_path: &str,
    pass: i64,
) -> Result<()> {
    let current = read_generation(storage, ws_name, GenerationColumn::DISCOVERY).await?;
    if current != pass {
        return Ok(());
    }
    let (mut rows, provenance) = pass_rows(ws_name, pass).await?;
    if rows
        .iter()
        .any(|row| row.status == "queued" || row.status == "running")
    {
        return Ok(());
    }
    for row in &mut rows {
        if row.status != "done" {
            continue;
        }
        if let AnswerWrite::Rejected(reason) =
            write_discovery_answer(storage, ws_name, &row.label, row.answer.as_deref()).await?
        {
            fail_discovery_row(row.id, &reason).await?;
            row.status = "failed".to_string();
            row.transient = false;
        }
    }
    if let Some(outcome) = discovery_pass_outcome(&rows) {
        apply_discovery_outcome(storage, ws_name, ws_path, outcome, provenance).await?;
    }
    Ok(())
}

/// The latest row of every discovery conversation of `ws_name` that belongs to `pass`, and the
/// pass-start provenance its rows carry. A row of another pass (or a standalone diagnostics refresh
/// with no pass) never shadows the pass's own row.
async fn pass_rows(
    ws_name: &str,
    pass: i64,
) -> Result<(Vec<DiscoveryRow>, Option<PassProvenance>)> {
    let rows = crate::session::store()
        .conn
        .query(
            "SELECT m.id, m.addressee, c.name, m.status, m.answer, m.work FROM messages m \
             JOIN conversations c ON c.id = m.addressee \
             WHERE c.kind = 'discovery' AND c.scope = ?1 ORDER BY m.id",
            db::params![ws_name],
        )
        .await?;
    let mut latest: HashMap<String, DiscoveryRow> = HashMap::new();
    let mut provenance: Option<PassProvenance> = None;
    for row in &rows {
        let work = row
            .get::<Option<String>>(5)
            .ok()
            .flatten()
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok());
        let row_pass = work
            .as_ref()
            .and_then(|work| work.get("pass"))
            .and_then(serde_json::Value::as_i64);
        if row_pass != Some(pass) {
            continue;
        }
        if provenance.is_none() {
            provenance = work.as_ref().and_then(PassProvenance::from_work);
        }
        let transient = work
            .as_ref()
            .and_then(|work| work.get("transient"))
            .and_then(serde_json::Value::as_bool)
            == Some(true);
        latest.insert(
            row.get(1)?,
            DiscoveryRow {
                id: row.get(0)?,
                label: row.get(2)?,
                status: row.get(3)?,
                answer: row.get(4).ok().flatten(),
                transient,
            },
        );
    }
    Ok((latest.into_values().collect(), provenance))
}

/// Move an `analyzing` workspace to the state `outcome` names.
async fn apply_discovery_outcome(
    storage: &WorkspaceStore,
    ws_name: &str,
    ws_path: &str,
    outcome: DiscoveryPassOutcome,
    provenance: Option<PassProvenance>,
) -> Result<()> {
    let Some(ws) = storage.get_by_name(ws_name).await? else {
        return Ok(());
    };
    if ws.status != WorkspaceStatus::Analyzing {
        return Ok(());
    }
    match outcome {
        DiscoveryPassOutcome::Done => {
            let commit_hash = crate::git::commands::run_git_head(Path::new(ws_path))
                .await
                .ok();
            // A pass whose rows predate the provenance capture falls back to the settle-time
            // snapshot rather than leaving a previous pass's provenance on fresh context.
            let (collected_at, collected_commit) = provenance.map_or_else(
                || (db::now(), commit_hash.clone()),
                |p| (p.collected_at, p.collected_commit),
            );
            let changed = storage
                .conn
                .execute(
                    "UPDATE workspaces SET status = ?, last_analyzed_commit = ?, \
                     context_collected_at = ?, context_collected_commit = ?, updated_at = ? \
                     WHERE name = ? AND status = ?",
                    db::params![
                        WorkspaceStatus::Ready.to_string(),
                        commit_hash.as_deref(),
                        collected_at,
                        collected_commit.as_deref(),
                        db::now(),
                        ws_name,
                        WorkspaceStatus::Analyzing.to_string()
                    ],
                )
                .await?;
            if changed > 0 {
                clear_pending_pickup_cooldown(ws_name);
                tracing::info!(
                    workspace_name = ws_name,
                    "Workspace analysis complete — ready"
                );
            }
        }
        DiscoveryPassOutcome::Deferred => {
            // Arm the cooldown BEFORE the status write, so no poll sees `pending` unarmed and
            // spawns a duplicate pass.
            record_pending_pickup_cooldown(ws_name);
            set_analyzing_status(storage, ws_name, &WorkspaceStatus::Pending).await?;
        }
        DiscoveryPassOutcome::Failed => {
            if set_analyzing_status(storage, ws_name, &WorkspaceStatus::Failed).await? {
                clear_pending_pickup_cooldown(ws_name);
            }
        }
    }
    Ok(())
}

/// The aggregate outcome of a pass's rows: `None` while any is unfinished (or no row belongs to
/// the pass), `Failed` on any genuine (non-provider-class) failure, `Deferred` on provider-class
/// failures only, else `Done`.
fn discovery_pass_outcome(pass_rows: &[DiscoveryRow]) -> Option<DiscoveryPassOutcome> {
    if pass_rows.is_empty()
        || pass_rows
            .iter()
            .any(|row| row.status == "queued" || row.status == "running")
    {
        return None;
    }
    if pass_rows
        .iter()
        .any(|row| row.status != "done" && !(row.status == "failed" && row.transient))
    {
        return Some(DiscoveryPassOutcome::Failed);
    }
    if pass_rows.iter().any(|row| row.status != "done") {
        return Some(DiscoveryPassOutcome::Deferred);
    }
    Some(DiscoveryPassOutcome::Done)
}

/// The minute sweep's safety net: every `analyzing` workspace whose current discovery pass is
/// fully terminal is settled here, retrying a finalization that failed on a transient DB error.
pub(crate) async fn finalize_pending_discovery_passes() {
    let Some(storage) = WORKSPACES.get() else {
        return;
    };
    let Ok(workspaces) = storage.list().await else {
        return;
    };
    for ws in workspaces {
        if ws.status != WorkspaceStatus::Analyzing {
            continue;
        }
        let Ok(pass) = read_generation(storage, &ws.name, GenerationColumn::DISCOVERY).await else {
            continue;
        };
        if let Err(e) = settle_discovery_pass(storage, &ws.name, &ws.path, pass).await {
            tracing::warn!(
                workspace = %ws.name,
                error = %e,
                "Failed to settle a discovery pass"
            );
        }
    }
}

/// Move an `analyzing` workspace to `status`; a workspace that already left `analyzing` is left
/// alone (a concurrent completion or a manual rediscover wins). Returns whether it moved.
async fn set_analyzing_status(
    storage: &WorkspaceStore,
    ws_name: &str,
    status: &WorkspaceStatus,
) -> Result<bool> {
    let changed = storage
        .conn
        .execute(
            "UPDATE workspaces SET status = ?, updated_at = ? WHERE name = ? AND status = ?",
            db::params![
                status.to_string(),
                db::now(),
                ws_name,
                WorkspaceStatus::Analyzing.to_string()
            ],
        )
        .await?;
    Ok(changed > 0)
}

/// Run diagnostics discovery: a Discovery agent scans build files for the format, lint, type-check,
/// build and test commands. `diagnostics_generation` guards stale writes; a failure leaves the
/// existing data untouched and no pass status moves.
async fn run_workspace_diagnostics(ws: &Workspace, diagnostics_generation: i64) -> Result<()> {
    tracing::info!(workspace_name = ws.name, "Starting diagnostics discovery");
    let prompt = crate::prompt::load_prompt("discovery/diagnostics.md");
    let workspace = ws.name.clone();
    let conversation = crate::db::write_tx(&crate::session::store().conn, move |tx| {
        let workspace = workspace.clone();
        let prompt = prompt.clone();
        Box::pin(async move {
            place_discovery_row_tx(
                tx,
                &workspace,
                DIAGNOSTICS_ROLE,
                &prompt,
                diagnostics_generation,
                None,
                None,
            )
            .await
        })
    })
    .await?;
    crate::agent_messages::wake(&conversation);
    Ok(())
}

/// Base cooldown for the first provider-class discovery failure (15 min).
const PENDING_PICKUP_COOLDOWN_BASE_MINS: u64 = 15;
/// Ceiling for the escalating pickup cooldown (4 h).
const PENDING_PICKUP_COOLDOWN_MAX_MINS: u64 = 240;

/// Escalating cooldown for the `attempts`-th consecutive provider-class failure: 15 min, 30 min, 1
/// h, 2 h, then 4 h forever. Memory-only by design: a restart may retry once immediately.
fn pending_pickup_cooldown_duration(attempts: u32) -> Duration {
    let max_doublings =
        (PENDING_PICKUP_COOLDOWN_MAX_MINS / PENDING_PICKUP_COOLDOWN_BASE_MINS).ilog2();
    let exponent = attempts.saturating_sub(1).min(max_doublings);
    Duration::from_mins(PENDING_PICKUP_COOLDOWN_BASE_MINS * 2u64.pow(exponent))
}

#[derive(Debug, Clone, Copy)]
struct PickupCooldown {
    /// Instant before which the pickup step must not claim the workspace.
    deadline: Instant,
    attempts: u32,
}

/// In-memory cooldown map: workspace name → state.
static PENDING_PICKUP_COOLDOWNS: LazyLock<std::sync::Mutex<HashMap<String, PickupCooldown>>> =
    LazyLock::new(|| std::sync::Mutex::new(HashMap::new()));

/// Arm the escalating cooldown for a provider-class failure, so the pickup waits before claiming
/// `ws_name` again. Idempotent while a cooldown is already active, so retries and concurrent
/// settles do not escalate it further. Success, manual rediscover, delete and re-add reset it.
fn record_pending_pickup_cooldown(ws_name: &str) {
    let mut map = PENDING_PICKUP_COOLDOWNS.lock().unwrap_poison();
    let now = Instant::now();
    if map.get(ws_name).is_some_and(|c| now < c.deadline) {
        return;
    }
    let attempts = map.get(ws_name).map_or(0, |c| c.attempts) + 1;
    let deadline = now + pending_pickup_cooldown_duration(attempts);
    map.insert(ws_name.to_string(), PickupCooldown { deadline, attempts });
}

/// Clear the cooldown for a workspace — also resets the escalation counter.
fn clear_pending_pickup_cooldown(ws_name: &str) {
    PENDING_PICKUP_COOLDOWNS
        .lock()
        .unwrap_poison()
        .remove(ws_name);
}

/// Whether the pickup must wait out a cooldown before claiming `ws_name`. Expired entries are
/// deliberately retained: the `attempts` escalation counter must survive expiry.
pub(crate) fn pending_pickup_cooldown_active(ws_name: &str) -> bool {
    let map = PENDING_PICKUP_COOLDOWNS.lock().unwrap_poison();
    map.get(ws_name)
        .is_some_and(|c| Instant::now() < c.deadline)
}

/// Spawn a background task placing one discovery pass — per-role and general context discovery,
/// and diagnostics discovery unless `discover_diagnostics` is `false` — all rows in one
/// transaction so the pass's aggregation cannot see a partial pass, then waking each conversation.
/// `discovery_generation` is the pass's own generation and guards stale writes. A panic is caught
/// and logged: it leaves the workspace in `analyzing`, which `reclassify_analyzing_to_pending`
/// recovers at the next startup.
pub fn spawn_workspace_discovery(
    ws: &Workspace,
    discovery_generation: i64,
    discover_diagnostics: bool,
) {
    let ws = ws.clone();
    let label = format!("Workspace discovery ({})", ws.name);
    tokio::spawn(async move {
        let _ = crate::tools::caught_round(&label, async {
            if let Err(e) =
                place_discovery_pass(&ws, discovery_generation, discover_diagnostics).await
            {
                tracing::warn!(
                    workspace_name = %ws.name,
                    error = %e,
                    "Failed to place the discovery pass rows"
                );
            }
        })
        .await;
    });
}

/// Place every row of one discovery pass in one transaction and wake the conversations after it
/// commits.
async fn place_discovery_pass(
    ws: &Workspace,
    discovery_generation: i64,
    discover_diagnostics: bool,
) -> Result<()> {
    // The diagnostics generation guards the diagnostics write, independent of
    // `discovery_generation`: `set_diagnostics`/`rediscover_diagnostics` bump one, `rediscover` the
    // other.
    let diag_generation = if discover_diagnostics {
        let storage = WORKSPACES.get().context("WORKSPACES not initialized")?;
        Some(read_generation(storage, &ws.name, GenerationColumn::DIAGNOSTICS).await?)
    } else {
        None
    };
    let mut rows: Vec<(&'static str, String, i64)> = Role::iter()
        .filter(|r| crate::agent::role::role_info(r).has_discovery)
        .map(|role| (role.as_str(), role.discovery_prompt(), discovery_generation))
        .collect();
    rows.push((
        "general",
        crate::prompt::load_prompt("discovery/general.md"),
        discovery_generation,
    ));
    if let Some(diag_generation) = diag_generation {
        rows.push((
            DIAGNOSTICS_ROLE,
            crate::prompt::load_prompt("discovery/diagnostics.md"),
            diag_generation,
        ));
    }
    let provenance = PassProvenance {
        collected_at: db::now(),
        collected_commit: crate::git::commands::run_git_head(Path::new(&ws.path))
            .await
            .ok(),
    };
    tracing::info!(
        workspace_name = %ws.name,
        rows = rows.len(),
        "Starting workspace discovery"
    );
    let workspace = ws.name.clone();
    let conversations = crate::db::write_tx(&crate::session::store().conn, move |tx| {
        let workspace = workspace.clone();
        let rows = rows.clone();
        let provenance = provenance.clone();
        Box::pin(async move {
            let mut ids = Vec::with_capacity(rows.len());
            for (label, prompt, generation) in &rows {
                ids.push(
                    place_discovery_row_tx(
                        tx,
                        &workspace,
                        label,
                        prompt,
                        *generation,
                        Some(discovery_generation),
                        Some(&provenance),
                    )
                    .await?,
                );
            }
            Ok::<Vec<String>, anyhow::Error>(ids)
        })
    })
    .await?;
    for id in conversations {
        crate::agent_messages::wake(&id);
    }
    Ok(())
}

/// Spawn a background task running diagnostics discovery only — no per-role context discovery. Used
/// by the GUI's "Re-discover diagnostics".
fn spawn_diagnostics_discovery(ws: &Workspace, diagnostics_generation: i64) {
    let ws = ws.clone();
    let label = format!("Diagnostics discovery ({})", ws.name);
    tokio::spawn(async move {
        let _ = crate::tools::caught_round(&label, async {
            if let Err(e) = run_workspace_diagnostics(&ws, diagnostics_generation).await {
                tracing::error!(
                    workspace_name = %ws.name,
                    error = %e,
                    "Diagnostics rediscovery failed",
                );
            }
        })
        .await;
    });
}

/// The longest workspace name [`validate_name`] admits.
pub(crate) const MAX_NAME_LEN: usize = 40;

fn validate_name(name: &str) -> Result<()> {
    if name.is_empty() {
        anyhow::bail!("Workspace name must not be empty");
    }
    if !name.chars().all(|c| c.is_ascii_alphabetic() || c == '_') {
        anyhow::bail!("Workspace name must contain only ASCII letters (a-z, A-Z) and underscores");
    }
    if name.len() > MAX_NAME_LEN {
        anyhow::bail!("Workspace name must not exceed {MAX_NAME_LEN} characters");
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
        context_collected_at: row.get::<Option<String>>(COL_WS_CONTEXT_COLLECTED_AT)?,
        context_collected_commit: row.get::<Option<String>>(COL_WS_CONTEXT_COLLECTED_COMMIT)?,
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

/// Whether the workspace is paused as it stands now — one live read every run a pause stops takes
/// at the moment it starts, so a pause landing between a decision and the work stops it. `false`
/// when the store is uninitialized or the name has no managed row: a personal workspace cannot be
/// paused. A read error is returned to the caller.
pub(crate) async fn paused_now(name: &str) -> anyhow::Result<bool> {
    #[cfg(test)]
    if crate::util::test::take_store_failure("paused_now") {
        anyhow::bail!("injected store failure");
    }
    let Some(store) = WORKSPACES.get() else {
        return Ok(false);
    };
    let paused = store
        .conn
        .query_optional(
            "SELECT paused FROM workspaces WHERE name = ?1",
            db::params![name],
            |row| row.get::<i64>(0),
        )
        .await
        .with_context(|| format!("reading the pause of workspace '{name}'"))?;
    Ok(paused == Some(1))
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

/// The one wording for a workspace name with no row behind it.
fn no_workspace(name: &str) -> anyhow::Error {
    anyhow::anyhow!("No managed workspace exists under the name '{name}'.")
}

/// Retries the pause transaction on the engine's stale-snapshot conflict (`BusySnapshot`), matching
/// `db::write_tx`: the checkpoint is quick, so a short bounded backoff absorbs the race.
const PAUSE_TX_RETRIES: usize = 4;
const PAUSE_TX_RETRY_DELAY: Duration = Duration::from_millis(100);

/// What a pause record decided inside the pause transaction.
pub(crate) struct PauseRecordOutcome {
    /// Whether the pause applies: `false` rolls the transaction back.
    pub apply: bool,
    /// Conversations whose live turns were stopped: signalled after commit.
    pub stopped: Vec<String>,
}

impl PauseRecordOutcome {
    /// Apply the pause with no conversations stopped.
    #[must_use]
    pub(crate) fn apply() -> Self {
        Self {
            apply: true,
            stopped: Vec::new(),
        }
    }
}

/// The record [`WorkspaceStore::pause_with_record`] runs inside the pause transaction: a boxed
/// future so the pause future stays `Send`.
pub(crate) trait PauseRecord:
    for<'a, 'b> FnMut(
    &'a db::TxGuard<'b>,
) -> std::pin::Pin<
    Box<dyn std::future::Future<Output = Result<PauseRecordOutcome>> + Send + 'a>,
>
{
}
impl<T> PauseRecord for T where
    T: for<'a, 'b> FnMut(
        &'a db::TxGuard<'b>,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<PauseRecordOutcome>> + Send + 'a>,
    >
{
}

/// What [`WorkspaceStore::pause_with_record`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PauseOutcome {
    /// No workspace row exists under that name.
    Missing,
    /// The workspace was already paused; the record ran without re-pausing.
    AlreadyPaused,
    /// The workspace was paused and the record committed.
    Paused,
    /// The record declined to apply the pause: no pause was applied.
    Declined,
}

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

    /// [`Self::exec_update_with_updated_at`] for an owner-facing toggle: a missing row is an error,
    /// so the caller never reports a write that never happened.
    async fn exec_update_existing(
        &self,
        set_clause: &str,
        set_params: Vec<db::Value>,
        name: &str,
    ) -> Result<u64> {
        let affected = self
            .exec_update_with_updated_at(set_clause, set_params, name)
            .await?;
        if affected == 0 {
            return Err(no_workspace(name));
        }
        Ok(affected)
    }

    /// Insert a new workspace with status `pending`; the discovery spawn is deferred to the poll's
    /// pickup step. The row starts unpaused; `pending` keeps the pipeline out until discovery, and
    /// discovery persistence never touches `paused`, so a pause set meanwhile stays in force. Its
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
    /// removal aborts the deletion), then unfinished rows are stopped one at a time (each code row
    /// stops its whole work tree), the manager conversation and its sessions are deleted, and the
    /// workspace row goes in the same transaction.
    pub async fn delete(&self, name: &str) -> Result<()> {
        // Fail-closed: a plans folder that cannot be removed aborts the deletion before the row is
        // gone.
        crate::plans::remove(name).await?;
        let manager = crate::conversations::find_named(
            &self.conn,
            &crate::conversations::NewConversation::new(crate::conversations::Kind::Manager)
                .scope(name)
                .workspace(name)
                .account(crate::users::ADMIN_USER_NAME),
        )
        .await?;
        if let Some(manager) = &manager {
            crate::agent::registry::AGENT_REGISTRY.forget(&manager.id);
        }
        let name_owned = name.to_string();
        let manager_id = manager.as_ref().map(|manager| manager.id.clone());
        let notify_id = manager_id.clone();
        let stopped = crate::db::write_tx(&self.conn, move |tx| {
            let name = name_owned.clone();
            let manager_id = manager_id.clone();
            Box::pin(async move {
                let mut stopped = crate::agent_messages::stop_workspace_rows_tx(
                    tx,
                    &name,
                    Some("the workspace was deleted"),
                )
                .await?;
                tx.execute(
                    "DELETE FROM workspaces WHERE name = ?1",
                    db::params![name.as_str()],
                )
                .await?;
                if let Some(manager_id) = manager_id.as_deref() {
                    crate::agent_messages::extend_distinct(
                        &mut stopped,
                        crate::conversations::delete_tx(tx, manager_id).await?,
                    );
                }
                Ok::<Vec<String>, anyhow::Error>(stopped)
            })
        })
        .await?;
        if let Some(conv_id) = notify_id.as_deref() {
            crate::conversations::after_delete(conv_id);
        }
        crate::agent_messages::signal_stopped(&stopped);
        crate::agent_messages::settle_cleanups().await;
        crate::workspace_index::remove_engine(name);
        clear_pending_pickup_cooldown(name);
        Ok(())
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

    /// Boot recovery: a workspace still `analyzing` with no unfinished discovery row of its pass
    /// means the pass never placed its rows or died between its last row and the final status
    /// write. Reclassify it to `pending` so the pickup starts a fresh pass; a workspace whose rows
    /// are still queued or running resumes through the sweep instead. Returns the number
    /// reclassified.
    pub async fn reclassify_analyzing_to_pending(&self) -> Result<u64> {
        let affected = self
            .conn
            .execute(
                "UPDATE workspaces SET status = ?, updated_at = ? \
                 WHERE status = ? AND NOT EXISTS ( \
                   SELECT 1 FROM messages m JOIN conversations c ON c.id = m.addressee \
                   WHERE c.kind = 'discovery' AND c.scope = workspaces.name \
                     AND m.status IN ('queued', 'running'))",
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
        self.exec_update_existing(set_clause, vec![Value::from(val)], name)
            .await?;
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
        self.exec_update_existing("profile_confirmed = 1", Vec::new(), name)
            .await
    }

    /// Store the fields the owner customised; `None` returns every field to the default.
    pub async fn set_profile(&self, name: &str, profile: Option<&str>) -> Result<u64> {
        self.exec_update_existing("profile = ?", vec![Value::from(profile)], name)
            .await
    }

    /// Set or clear the pipeline pause toggle. A name with no row is an error rather than a silent
    /// no-op: every caller reports the toggle as applied.
    ///
    /// Pausing is [`Self::pause_with_record`] with nothing to record, so there is one pause write;
    /// resuming is the plain update, followed by the wake a resume owes.
    pub async fn set_paused(&self, name: &str, paused: bool) -> Result<()> {
        if paused {
            let (outcome, _) = self
                .pause_with_record(name, |_| {
                    Box::pin(async { Ok(PauseRecordOutcome::apply()) })
                })
                .await?;
            anyhow::ensure!(outcome != PauseOutcome::Missing, no_workspace(name));
            return Ok(());
        }
        self.exec_update_existing("paused = ?", vec![Value::from(0)], name)
            .await?;
        // Unpause wakes every conversation of the workspace with queued or running rows; a running
        // row without a live turn goes back to queued without growing its counter.
        crate::agent::conversation_loop::wake_workspace(name).await;
        tracing::info!(workspace = name, "Workspace pipeline resumed");
        Ok(())
    }

    /// The one pause write: pause the workspace and run `record` in the SAME transaction, so a
    /// pause is never committed without the write that explains it — a stage death's notice.
    /// `record` runs first and a declining outcome must not write: no pause is applied and
    /// [`PauseOutcome::Declined`] is returned (no wake, no log). The pause and its record commit
    /// together, retried on the engine's stale-snapshot conflict (`BusySnapshot`) so a checkpoint
    /// race does not fail the stage-death pause. A workspace already paused is not paused again,
    /// but its live runs are woken for it too. Returns the outcome and the conversations the record
    /// stopped (for the caller to signal after commit).
    pub(crate) async fn pause_with_record(
        &self,
        name: &str,
        mut record: impl PauseRecord,
    ) -> Result<(PauseOutcome, Vec<String>)> {
        // `record` is a boxed future (not an `impl AsyncFn`), so the pause future stays `Send`.
        let mut remaining = PAUSE_TX_RETRIES;
        let (outcome, path, stopped) = loop {
            match self.pause_tx(name, &mut record).await {
                Ok(value) => break value,
                Err(e) if db::is_busy_snapshot(&e) && remaining > 0 => {
                    remaining -= 1;
                    tracing::debug!(
                        attempt = PAUSE_TX_RETRIES - remaining,
                        error = %format!("{e:#}"),
                        "Transaction hit BusySnapshot — rolled back, retrying"
                    );
                    tokio::time::sleep(PAUSE_TX_RETRY_DELAY).await;
                }
                Err(e) => return Err(e),
            }
        };
        let Some(path) = path else {
            return Ok((outcome, stopped));
        };
        let workspace = crate::Workspace {
            name: name.to_string(),
            path,
            ..Default::default()
        };
        // Pause state is read from the store; the wake only lets a waiting turn re-check it promptly.
        crate::agent::registry::AGENT_REGISTRY.signal_workspace_pause(&workspace);
        if outcome == PauseOutcome::Paused {
            tracing::info!(workspace = name, "Workspace pipeline paused");
        }
        Ok((outcome, stopped))
    }

    /// One attempt of [`Self::pause_with_record`]'s transaction: read the row, run the record, then
    /// pause when the workspace was not already paused.
    async fn pause_tx(
        &self,
        name: &str,
        record: &mut impl PauseRecord,
    ) -> Result<(PauseOutcome, Option<String>, Vec<String>)> {
        let tx = self.conn.begin_tx().await?;
        let result: Result<(PauseOutcome, Option<String>, Vec<String>)> = async {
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
                return Ok((PauseOutcome::Missing, None, Vec::new()));
            };
            let record = record(&tx).await?;
            if !record.apply {
                return Ok((PauseOutcome::Declined, None, Vec::new()));
            }
            let stopped = paused == 0;
            if stopped {
                tx.execute(
                    "UPDATE workspaces SET paused = 1, updated_at = ?1 WHERE name = ?2",
                    db::params![db::now(), name.to_string()],
                )
                .await?;
            }
            Ok((
                if stopped {
                    PauseOutcome::Paused
                } else {
                    PauseOutcome::AlreadyPaused
                },
                Some(path),
                record.stopped,
            ))
        }
        .await;
        match result {
            // Nothing to keep when the workspace is gone or the record declined: roll back so a
            // partial record write never commits.
            Ok((outcome @ (PauseOutcome::Missing | PauseOutcome::Declined), path, stopped)) => {
                tx.rollback().await?;
                Ok((outcome, path, stopped))
            }
            Ok(value) => {
                tx.commit().await?;
                Ok(value)
            }
            Err(e) => {
                if let Err(rollback_err) = tx.rollback().await {
                    return Err(
                        e.context(format!("transaction rollback also failed: {rollback_err}"))
                    );
                }
                Err(e)
            }
        }
    }

    /// Pause every managed workspace — the `mahbot paused` startup mode. Every row not already
    /// paused goes through [`Self::set_paused`]. Returns the number of managed workspaces.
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
            .ok_or_else(|| no_workspace(name))?;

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
            .ok_or_else(|| no_workspace(name))?;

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
}

/// The `config_kv` key holding the RFC 3339 UTC timestamp of the last nightly pass start. It is one
/// instance-wide pass timestamp, not a per-workspace property — kept in `config_kv` so a workspace
/// delete/re-add cannot reset the 7-day schedule.
pub(crate) const NIGHTLY_DISCOVERY_LAST_PASS_KV_KEY: &str = "nightly_discovery_last_pass_at";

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

        // The nightly window is 2:00–3:00 AM local time.
        if chrono::Local::now().hour() != 2 {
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

            if ws.last_analyzed_commit.as_deref() == Some(current_hash.as_str()) {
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
            Ok(None) => return,
            Ok(Some(_)) => {}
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

    #[test]
    fn validate_name_accepts_letters_and_underscores_only() {
        assert!(validate_name("good_name").is_ok());
        assert!(validate_name("GoodName").is_ok());
        assert!(validate_name("").is_err());
        assert!(validate_name("1bad").is_err());
        assert!(validate_name("bad-name").is_err());
        assert!(validate_name("has space").is_err());
        assert!(validate_name(&"a".repeat(MAX_NAME_LEN + 1)).is_err());
    }

    #[test]
    fn ensure_trailing_separator_adds_only_when_missing() {
        let sep = std::path::MAIN_SEPARATOR;
        assert_eq!(
            ensure_trailing_separator("/tmp/x".to_string()),
            format!("/tmp/x{sep}")
        );
        let already = format!("/tmp/x{sep}");
        assert_eq!(ensure_trailing_separator(already.clone()), already);
    }

    #[test]
    fn synthesize_from_path_accepts_existing_absolute_directories_only() {
        let dir = tempfile::tempdir().unwrap();
        let existing = synthesize_from_path(dir.path().to_str().unwrap());
        assert!(existing.is_some());
        let missing = dir.path().join("missing");
        assert!(synthesize_from_path(missing.to_str().unwrap()).is_none());
        assert!(synthesize_from_path("relative/path").is_none());
        let file = dir.path().join("file.txt");
        std::fs::write(&file, b"x").unwrap();
        assert!(synthesize_from_path(file.to_str().unwrap()).is_none());
    }

    #[test]
    fn canonicalize_workspace_path_and_personal_name() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = canonicalize_workspace_path(dir.path().to_str().unwrap()).unwrap();
        assert!(canonical.ends_with(std::path::MAIN_SEPARATOR));
        assert!(std::path::Path::new(&canonical).is_dir());
        assert_eq!(
            crate::users::personal_workspace_name("alice"),
            "personal:alice"
        );
        let err = canonicalize_workspace_path("definitely/not/here").unwrap_err();
        assert!(err.contains("does not exist"), "{err}");
    }

    #[tokio::test]
    async fn pause_and_unpause_toggle_paused_now() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let dir = tempfile::tempdir().unwrap();
        let name = format!("ws_pause_{}", crate::generate_id().replace('-', "_"));
        crate::util::test::create_test_workspace(dir.path().to_str().unwrap(), &name).await;
        let store = store();
        assert!(!paused_now(&name).await.unwrap());
        store.set_paused(&name, true).await.unwrap();
        assert!(paused_now(&name).await.unwrap());
        assert_eq!(
            store
                .pause_with_record(&name, |_| {
                    Box::pin(async { Ok(PauseRecordOutcome::apply()) })
                })
                .await
                .unwrap()
                .0,
            PauseOutcome::AlreadyPaused,
            "an already paused workspace is not paused again"
        );
        assert!(paused_now(&name).await.unwrap());
        store.set_paused(&name, false).await.unwrap();
        assert!(!paused_now(&name).await.unwrap());
        store
            .conn
            .execute(
                "DELETE FROM workspaces WHERE name = ?1",
                db::params![name.as_str()],
            )
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn delete_stops_workspace_rows_and_removes_the_row() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let dir = tempfile::tempdir().unwrap();
        let name = format!("ws_delete_{}", crate::generate_id().replace('-', "_"));
        crate::util::test::create_test_workspace(dir.path().to_str().unwrap(), &name).await;
        let now = db::now();
        crate::session::store()
            .conn
            .execute(
                "INSERT INTO messages \
                 (addressee, sender, text, workspace, status, created_at, updated_at) \
                 VALUES ('conv-probe', 'user:admin', 'work', ?1, 'queued', ?2, ?2)",
                db::params![name.as_str(), now.as_str()],
            )
            .await
            .unwrap();
        store().delete(&name).await.unwrap();
        assert!(store().get_by_name(&name).await.unwrap().is_none());
        let rows = crate::session::store()
            .conn
            .query(
                "SELECT status FROM messages WHERE workspace = ?1 AND text = 'work'",
                db::params![name.as_str()],
            )
            .await
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].get::<String>(0).unwrap(), "stopped");
        crate::session::store()
            .conn
            .execute(
                "DELETE FROM messages WHERE text = 'work' AND workspace = ?1",
                db::params![name.as_str()],
            )
            .await
            .unwrap();
    }

    async fn seed_discovery_conversation(
        workspace: &str,
        label: &str,
    ) -> crate::conversations::Conversation {
        crate::conversations::ensure_named(
            &crate::conversations::NewConversation::new(crate::conversations::Kind::Discovery)
                .scope(workspace)
                .name(label)
                .workspace(workspace)
                .account(crate::users::ADMIN_USER_NAME),
        )
        .await
        .expect("discovery conversation")
    }

    async fn seed_discovery_row(
        conv_id: &str,
        workspace: &str,
        generation: i64,
        pass: Option<i64>,
    ) -> (i64, serde_json::Value) {
        let mut work = serde_json::json!({ "generation": generation });
        if let Some(pass) = pass {
            work["pass"] = serde_json::json!(pass);
        }
        let msg = crate::agent_messages::NewMessage::new(
            conv_id,
            crate::agent_messages::SYSTEM,
            "discover",
        )
        .request(false)
        .workspace(workspace)
        .work(Some(work.clone()));
        let id = crate::db::write_tx(&crate::session::store().conn, move |tx| {
            let msg = msg.clone();
            Box::pin(async move { crate::agent_messages::insert_tx(tx, &msg).await })
        })
        .await
        .expect("insert discovery row")
        .expect("row id");
        (id, work)
    }

    async fn set_row_status(id: i64, status: &str, answer: Option<&str>) {
        crate::session::store()
            .conn
            .execute(
                "UPDATE messages SET status = ?1, answer = ?2, finished_at = ?3 \
                 WHERE id = ?4",
                db::params![status, answer, db::now().as_str(), id],
            )
            .await
            .expect("set discovery row status");
    }

    async fn cleanup_discovery(workspace: &str, conv_ids: &[String]) {
        let conn = &crate::session::store().conn;
        for id in conv_ids {
            let tx = conn.begin_tx().await.expect("begin cleanup tx");
            crate::conversations::delete_tx(&tx, id)
                .await
                .expect("delete conversation");
            tx.commit().await.expect("commit cleanup");
            conn.execute(
                "DELETE FROM messages WHERE addressee = ?1",
                db::params![id.as_str()],
            )
            .await
            .expect("delete rows");
        }
        conn.execute(
            "DELETE FROM workspaces WHERE name = ?1",
            db::params![workspace],
        )
        .await
        .expect("delete workspace");
        clear_pending_pickup_cooldown(workspace);
    }

    #[tokio::test]
    async fn discovery_pass_finalizes_ready_only_when_every_row_is_done() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let dir = tempfile::tempdir().unwrap();
        let name = format!("ws_disc_{}", crate::generate_id().replace('-', "_"));
        crate::util::test::create_test_workspace(dir.path().to_str().unwrap(), &name).await;
        let conn = &crate::session::store().conn;
        conn.execute(
            "UPDATE workspaces SET status = 'analyzing', discovery_generation = 5 WHERE name = ?1",
            db::params![name.as_str()],
        )
        .await
        .expect("analyzing workspace");
        let general = seed_discovery_conversation(&name, "general").await;
        let qa = seed_discovery_conversation(&name, "qa").await;
        let (general_row, general_work) = seed_discovery_row(&general.id, &name, 5, Some(5)).await;
        let (qa_row, qa_work) = seed_discovery_row(&qa.id, &name, 5, Some(5)).await;

        set_row_status(general_row, "done", Some("general context")).await;
        persist_discovery_answer(
            &general,
            general_row,
            Some("general context"),
            Some(&general_work),
        )
        .await
        .expect("persist general");
        assert_eq!(
            store().get_by_name(&name).await.unwrap().unwrap().status,
            WorkspaceStatus::Analyzing,
            "one done row does not finish the pass while another row is queued"
        );
        assert!(
            store().get_general_context(&name).await.unwrap().is_none(),
            "a pass row's answer is stored when the pass settles, not per row"
        );

        set_row_status(qa_row, "done", Some("qa context")).await;
        persist_discovery_answer(&qa, qa_row, Some("qa context"), Some(&qa_work))
            .await
            .expect("persist qa");
        assert_eq!(
            store().get_by_name(&name).await.unwrap().unwrap().status,
            WorkspaceStatus::Ready,
            "the last done row finalizes the pass"
        );
        assert_eq!(
            store().get_general_context(&name).await.unwrap().as_deref(),
            Some("general context")
        );
        assert_eq!(
            store().get_context(&name, "qa").await.unwrap().as_deref(),
            Some("qa context")
        );
        cleanup_discovery(&name, &[general.id, qa.id]).await;
    }

    #[tokio::test]
    async fn a_provider_class_discovery_failure_returns_the_workspace_to_pending() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let dir = tempfile::tempdir().unwrap();
        let name = format!("ws_disc_t_{}", crate::generate_id().replace('-', "_"));
        crate::util::test::create_test_workspace(dir.path().to_str().unwrap(), &name).await;
        let conn = &crate::session::store().conn;
        conn.execute(
            "UPDATE workspaces SET status = 'analyzing', discovery_generation = 7 WHERE name = ?1",
            db::params![name.as_str()],
        )
        .await
        .expect("analyzing workspace");
        let general = seed_discovery_conversation(&name, "general").await;
        let qa = seed_discovery_conversation(&name, "qa").await;
        let (general_row, general_work) = seed_discovery_row(&general.id, &name, 7, Some(7)).await;
        let (qa_row, qa_work) = seed_discovery_row(&qa.id, &name, 7, Some(7)).await;
        set_row_status(qa_row, "failed", None).await;
        conn.execute(
            "UPDATE messages SET work = ?1 WHERE id = ?2",
            db::params![
                serde_json::json!({ "generation": 7, "pass": 7, "transient": true }).to_string(),
                qa_row
            ],
        )
        .await
        .expect("mark the failure transient");

        persist_discovery_answer(&qa, qa_row, None, Some(&qa_work))
            .await
            .expect("persist failed qa");
        assert_eq!(
            store().get_by_name(&name).await.unwrap().unwrap().status,
            WorkspaceStatus::Analyzing,
            "the pass is not complete while the general row is still unfinished"
        );
        set_row_status(general_row, "done", Some("general context")).await;
        persist_discovery_answer(
            &general,
            general_row,
            Some("general context"),
            Some(&general_work),
        )
        .await
        .expect("persist general");
        assert_eq!(
            store().get_by_name(&name).await.unwrap().unwrap().status,
            WorkspaceStatus::Pending,
            "only provider-class failures return the workspace to pending"
        );
        assert!(
            pending_pickup_cooldown_active(&name),
            "the pickup cooldown is armed"
        );
        cleanup_discovery(&name, &[general.id, qa.id]).await;
    }

    #[tokio::test]
    async fn a_fatal_discovery_failure_fails_the_workspace_and_a_diagnostics_refresh_moves_nothing()
    {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let dir = tempfile::tempdir().unwrap();
        let name = format!("ws_disc_f_{}", crate::generate_id().replace('-', "_"));
        crate::util::test::create_test_workspace(dir.path().to_str().unwrap(), &name).await;
        let conn = &crate::session::store().conn;
        conn.execute(
            "UPDATE workspaces SET status = 'analyzing', discovery_generation = 3 WHERE name = ?1",
            db::params![name.as_str()],
        )
        .await
        .expect("analyzing workspace");
        let general = seed_discovery_conversation(&name, "general").await;
        let (general_row, general_work) = seed_discovery_row(&general.id, &name, 3, Some(3)).await;
        set_row_status(general_row, "failed", None).await;
        persist_discovery_answer(&general, general_row, None, Some(&general_work))
            .await
            .expect("persist fatal failure");
        assert_eq!(
            store().get_by_name(&name).await.unwrap().unwrap().status,
            WorkspaceStatus::Failed,
            "a genuine failure fails the workspace"
        );

        // A diagnostics refresh of a ready workspace (no pass) never moves its status, even when
        // the diagnostics turn fails.
        conn.execute(
            "UPDATE workspaces SET status = 'ready', diagnostics_generation = 2 WHERE name = ?1",
            db::params![name.as_str()],
        )
        .await
        .expect("ready workspace");
        let diagnostics = seed_discovery_conversation(&name, DIAGNOSTICS_ROLE).await;
        let (diag_row, diag_work) = seed_discovery_row(&diagnostics.id, &name, 2, None).await;
        set_row_status(diag_row, "failed", None).await;
        persist_discovery_answer(&diagnostics, diag_row, None, Some(&diag_work))
            .await
            .expect("persist diagnostics failure");
        assert_eq!(
            store().get_by_name(&name).await.unwrap().unwrap().status,
            WorkspaceStatus::Ready,
            "a diagnostics refresh leaves the workspace ready"
        );
        cleanup_discovery(&name, &[general.id, diagnostics.id]).await;
    }

    #[tokio::test]
    async fn a_discovery_answer_that_cannot_be_stored_still_finalizes_the_pass() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let dir = tempfile::tempdir().unwrap();
        let name = format!("ws_disc_bad_{}", crate::generate_id().replace('-', "_"));
        crate::util::test::create_test_workspace(dir.path().to_str().unwrap(), &name).await;
        let conn = &crate::session::store().conn;
        conn.execute(
            "UPDATE workspaces SET status = 'analyzing', discovery_generation = 4, \
             diagnostics_generation = 2 WHERE name = ?1",
            db::params![name.as_str()],
        )
        .await
        .expect("analyzing workspace");
        let diagnostics = seed_discovery_conversation(&name, DIAGNOSTICS_ROLE).await;
        let (diag_row, diag_work) = seed_discovery_row(&diagnostics.id, &name, 2, Some(4)).await;
        set_row_status(diag_row, "done", Some("not the commands JSON")).await;
        // Not the commands JSON: the row fails, and the pass still finalizes — otherwise the
        // workspace stays `analyzing` forever.
        persist_discovery_answer(
            &diagnostics,
            diag_row,
            Some("not the commands JSON"),
            Some(&diag_work),
        )
        .await
        .expect("persist the unstorable answer");
        assert_eq!(
            store().get_by_name(&name).await.unwrap().unwrap().status,
            WorkspaceStatus::Failed,
            "an unstorable discovery answer fails the pass"
        );
        let row = crate::agent_messages::get(&crate::session::store().conn, diag_row)
            .await
            .expect("read the discovery row")
            .expect("row exists");
        assert_eq!(row.status, crate::agent_messages::Status::Failed);
        cleanup_discovery(&name, &[diagnostics.id]).await;
    }

    #[tokio::test]
    async fn the_sweep_settles_a_pass_whose_finalization_was_missed() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let dir = tempfile::tempdir().unwrap();
        let name = format!("ws_disc_sweep_{}", crate::generate_id().replace('-', "_"));
        crate::util::test::create_test_workspace(dir.path().to_str().unwrap(), &name).await;
        let conn = &crate::session::store().conn;
        conn.execute(
            "UPDATE workspaces SET status = 'analyzing', discovery_generation = 9 WHERE name = ?1",
            db::params![name.as_str()],
        )
        .await
        .expect("analyzing workspace");
        let general = seed_discovery_conversation(&name, "general").await;
        let qa = seed_discovery_conversation(&name, "qa").await;
        let (general_row, _) = seed_discovery_row(&general.id, &name, 9, Some(9)).await;
        let (qa_row, _) = seed_discovery_row(&qa.id, &name, 9, Some(9)).await;
        set_row_status(general_row, "done", Some("general context")).await;
        set_row_status(qa_row, "done", Some("qa context")).await;
        // The turn that settled the last row never finalized the pass.
        finalize_pending_discovery_passes().await;
        assert_eq!(
            store().get_by_name(&name).await.unwrap().unwrap().status,
            WorkspaceStatus::Ready,
            "the sweep settles a pass whose rows are all terminal"
        );
        assert_eq!(
            store().get_context(&name, "qa").await.unwrap().as_deref(),
            Some("qa context"),
            "the answers are stored on the retry too"
        );

        // A pass with an unfinished row is left alone.
        conn.execute(
            "UPDATE workspaces SET status = 'analyzing', discovery_generation = 10 WHERE name = ?1",
            db::params![name.as_str()],
        )
        .await
        .expect("analyzing again");
        let (unfinished, _) = seed_discovery_row(&qa.id, &name, 9, Some(10)).await;
        set_row_status(unfinished, "running", None).await;
        finalize_pending_discovery_passes().await;
        assert_eq!(
            store().get_by_name(&name).await.unwrap().unwrap().status,
            WorkspaceStatus::Analyzing,
            "an unfinished row holds the pass"
        );
        cleanup_discovery(&name, &[general.id, qa.id]).await;
    }

    #[tokio::test]
    async fn a_standalone_diagnostics_row_does_not_shadow_the_pass_row() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let dir = tempfile::tempdir().unwrap();
        let name = format!("ws_disc_shadow_{}", crate::generate_id().replace('-', "_"));
        crate::util::test::create_test_workspace(dir.path().to_str().unwrap(), &name).await;
        let conn = &crate::session::store().conn;
        conn.execute(
            "UPDATE workspaces SET status = 'analyzing', discovery_generation = 5, \
             diagnostics_generation = 2 WHERE name = ?1",
            db::params![name.as_str()],
        )
        .await
        .expect("analyzing workspace");
        let general = seed_discovery_conversation(&name, "general").await;
        let diagnostics = seed_discovery_conversation(&name, DIAGNOSTICS_ROLE).await;
        let (general_row, _) = seed_discovery_row(&general.id, &name, 5, Some(5)).await;
        let (diag_row, _) = seed_discovery_row(&diagnostics.id, &name, 2, Some(5)).await;
        set_row_status(general_row, "done", Some("general context")).await;
        set_row_status(diag_row, "queued", None).await;
        // A standalone diagnostics refresh row (no pass) arrives later and is done.
        let (standalone, _) = seed_discovery_row(&diagnostics.id, &name, 2, None).await;
        let commands = serde_json::json!({
            "format": null,
            "format_check": null,
            "lint": null,
            "lint_fix": null,
            "type_check": null,
            "build": null,
            "unit_test": null,
        })
        .to_string();
        set_row_status(standalone, "done", Some(&commands)).await;
        finalize_pending_discovery_passes().await;
        assert_eq!(
            store().get_by_name(&name).await.unwrap().unwrap().status,
            WorkspaceStatus::Analyzing,
            "the pass's own unfinished diagnostics row holds the pass"
        );
        cleanup_discovery(&name, &[general.id, diagnostics.id]).await;
    }

    #[tokio::test]
    async fn set_analyzing_status_reports_whether_the_workspace_moved() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let dir = tempfile::tempdir().unwrap();
        let name = format!("ws_disc_cas_{}", crate::generate_id().replace('-', "_"));
        crate::util::test::create_test_workspace(dir.path().to_str().unwrap(), &name).await;
        let storage = store();
        assert!(
            !set_analyzing_status(&storage, &name, &WorkspaceStatus::Failed)
                .await
                .unwrap(),
            "a workspace that is not analyzing is left alone"
        );
        assert_eq!(
            storage.get_by_name(&name).await.unwrap().unwrap().status,
            WorkspaceStatus::Pending
        );
        storage
            .conn
            .execute(
                "UPDATE workspaces SET status = 'analyzing' WHERE name = ?1",
                db::params![name.as_str()],
            )
            .await
            .expect("analyzing workspace");
        assert!(
            set_analyzing_status(&storage, &name, &WorkspaceStatus::Failed)
                .await
                .unwrap()
        );
        assert_eq!(
            storage.get_by_name(&name).await.unwrap().unwrap().status,
            WorkspaceStatus::Failed
        );
        storage
            .conn
            .execute(
                "DELETE FROM workspaces WHERE name = ?1",
                db::params![name.as_str()],
            )
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn a_placed_pass_records_its_start_provenance_on_its_rows() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let dir = tempfile::tempdir().unwrap();
        let name = format!("ws_disc_prov_{}", crate::generate_id().replace('-', "_"));
        let ws =
            crate::util::test::create_test_workspace(dir.path().to_str().unwrap(), &name).await;
        let conn = &crate::session::store().conn;
        conn.execute(
            "UPDATE workspaces SET status = 'analyzing', discovery_generation = 1 WHERE name = ?1",
            db::params![name.as_str()],
        )
        .await
        .expect("analyzing workspace");

        place_discovery_pass(&ws, 1, false)
            .await
            .expect("place the pass");
        let rows = conn
            .query(
                "SELECT m.work FROM messages m JOIN conversations c ON c.id = m.addressee \
                 WHERE c.kind = 'discovery' AND c.scope = ?1",
                db::params![name.as_str()],
            )
            .await
            .expect("read the pass rows");
        assert!(!rows.is_empty(), "the pass placed its rows");
        for row in &rows {
            let raw = row
                .get::<Option<String>>(0)
                .unwrap()
                .expect("every row carries work");
            let work: serde_json::Value = serde_json::from_str(&raw).unwrap();
            assert_eq!(work["pass"], 1);
            assert!(
                work["collected_at"]
                    .as_str()
                    .is_some_and(|ts| crate::db::parse_utc_timestamp(ts).is_ok()),
                "the pass-start time is captured: {work}"
            );
            assert!(
                work.get("collected_commit").is_none(),
                "a non-git workspace records no commit: {work}"
            );
        }
        let conv_ids: Vec<String> = conn
            .query(
                "SELECT id FROM conversations WHERE kind = 'discovery' AND scope = ?1",
                db::params![name.as_str()],
            )
            .await
            .expect("read the pass conversations")
            .into_iter()
            .map(|row| row.get::<String>(0).unwrap())
            .collect();
        cleanup_discovery(&name, &conv_ids).await;
    }

    #[tokio::test]
    async fn a_done_pass_records_its_start_provenance_and_a_failed_pass_keeps_it() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let dir = tempfile::tempdir().unwrap();
        let name = format!("ws_disc_prov_{}", crate::generate_id().replace('-', "_"));
        crate::util::test::create_test_workspace(dir.path().to_str().unwrap(), &name).await;
        let conn = &crate::session::store().conn;
        conn.execute(
            "UPDATE workspaces SET status = 'analyzing', discovery_generation = 11 WHERE name = ?1",
            db::params![name.as_str()],
        )
        .await
        .expect("analyzing workspace");
        let general = seed_discovery_conversation(&name, "general").await;
        let (general_row, general_work) =
            seed_discovery_row(&general.id, &name, 11, Some(11)).await;
        conn.execute(
            "UPDATE messages SET work = ?1 WHERE id = ?2",
            db::params![
                serde_json::json!({
                    "generation": 11,
                    "pass": 11,
                    "collected_at": "2026-03-04T05:06:07Z",
                    "collected_commit": "0123456789abcdef0123456789abcdef01234567"
                })
                .to_string(),
                general_row
            ],
        )
        .await
        .expect("seed the pass provenance");
        set_row_status(general_row, "done", Some("general context")).await;
        persist_discovery_answer(
            &general,
            general_row,
            Some("general context"),
            Some(&general_work),
        )
        .await
        .expect("persist the done pass");
        let ws = store().get_by_name(&name).await.unwrap().unwrap();
        assert_eq!(ws.status, WorkspaceStatus::Ready);
        assert_eq!(
            ws.context_collected_at.as_deref(),
            Some("2026-03-04T05:06:07Z")
        );
        assert_eq!(
            ws.context_collected_commit.as_deref(),
            Some("0123456789abcdef0123456789abcdef01234567")
        );

        conn.execute(
            "UPDATE workspaces SET status = 'analyzing', discovery_generation = 12 WHERE name = ?1",
            db::params![name.as_str()],
        )
        .await
        .expect("analyzing again");
        let (failed_row, failed_work) = seed_discovery_row(&general.id, &name, 12, Some(12)).await;
        set_row_status(failed_row, "failed", None).await;
        persist_discovery_answer(&general, failed_row, None, Some(&failed_work))
            .await
            .expect("persist the failed pass");
        let ws = store().get_by_name(&name).await.unwrap().unwrap();
        assert_eq!(ws.status, WorkspaceStatus::Failed);
        assert_eq!(
            ws.context_collected_at.as_deref(),
            Some("2026-03-04T05:06:07Z"),
            "a failed pass does not mark the context as freshly collected"
        );
        assert_eq!(
            ws.context_collected_commit.as_deref(),
            Some("0123456789abcdef0123456789abcdef01234567")
        );
        cleanup_discovery(&name, &[general.id]).await;
    }

    #[tokio::test]
    async fn an_empty_discovery_answer_fails_the_pass() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let dir = tempfile::tempdir().unwrap();
        let name = format!("ws_disc_empty_{}", crate::generate_id().replace('-', "_"));
        crate::util::test::create_test_workspace(dir.path().to_str().unwrap(), &name).await;
        let conn = &crate::session::store().conn;
        conn.execute(
            "UPDATE workspaces SET status = 'analyzing', discovery_generation = 12 WHERE name = ?1",
            db::params![name.as_str()],
        )
        .await
        .expect("analyzing workspace");
        let general = seed_discovery_conversation(&name, "general").await;
        let qa = seed_discovery_conversation(&name, "qa").await;
        let (general_row, _) = seed_discovery_row(&general.id, &name, 12, Some(12)).await;
        let (qa_row, qa_work) = seed_discovery_row(&qa.id, &name, 12, Some(12)).await;
        set_row_status(general_row, "done", None).await;
        set_row_status(qa_row, "done", Some("   \n  ")).await;
        persist_discovery_answer(&qa, qa_row, Some("   \n  "), Some(&qa_work))
            .await
            .expect("persist the empty answers");
        assert_eq!(
            store().get_by_name(&name).await.unwrap().unwrap().status,
            WorkspaceStatus::Failed,
            "empty role or general answers fail the pass"
        );
        assert!(
            store().get_general_context(&name).await.unwrap().is_none(),
            "no empty general context is stored"
        );
        assert!(
            store().get_context(&name, "qa").await.unwrap().is_none(),
            "no empty role context is stored"
        );
        for row_id in [general_row, qa_row] {
            let row = crate::agent_messages::get(conn, row_id)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(row.status, crate::agent_messages::Status::Failed);
            assert_ne!(
                row.work
                    .as_ref()
                    .and_then(|work| work.get("transient"))
                    .and_then(serde_json::Value::as_bool),
                Some(true),
                "an empty answer is a genuine failure"
            );
        }
        cleanup_discovery(&name, &[general.id, qa.id]).await;
    }

    #[test]
    fn cooldown_arming_is_idempotent_while_active() {
        let name = format!("ws_cd_{}", crate::generate_id().replace('-', "_"));
        clear_pending_pickup_cooldown(&name);
        record_pending_pickup_cooldown(&name);
        let first = *PENDING_PICKUP_COOLDOWNS
            .lock()
            .unwrap_poison()
            .get(&name)
            .expect("armed");
        record_pending_pickup_cooldown(&name);
        let second = *PENDING_PICKUP_COOLDOWNS
            .lock()
            .unwrap_poison()
            .get(&name)
            .expect("armed");
        assert_eq!(first.attempts, 1);
        assert_eq!(second.attempts, 1, "an active cooldown does not escalate");
        assert_eq!(first.deadline, second.deadline);

        {
            let mut map = PENDING_PICKUP_COOLDOWNS.lock().unwrap_poison();
            map.get_mut(&name).expect("armed").deadline = Instant::now() - Duration::from_secs(1);
        }
        record_pending_pickup_cooldown(&name);
        let third = *PENDING_PICKUP_COOLDOWNS
            .lock()
            .unwrap_poison()
            .get(&name)
            .expect("armed");
        assert_eq!(
            third.attempts, 2,
            "an expired cooldown escalates on the next failure"
        );
        assert!(pending_pickup_cooldown_active(&name));
        clear_pending_pickup_cooldown(&name);
    }
}
