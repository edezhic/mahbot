//! Dead-session recovery poller: check direct user-agent sessions for silent failure and re-trigger
//! the agent by routing a recovery job through the message router.
//!
//! Three states are dead: an **unanswered user message**, an **unfinished turn** whose last message
//! is a tool result, and a **dangling tool-call frame** whose calls have no results (the re-run's
//! `complete_pending_tool_calls` settles them before the next LLM call).
//!
//! Recovery runs once a minute for `STARTUP_WINDOW` after start, then every `POLL_INTERVAL`, and
//! only for a candidate whose last message is at least `STALE_GRACE_PERIOD` old. The poller skips
//! only the prefixes in [`crate::address::unrecoverable_agent_id_prefixes`]: a workspace Manager
//! and a one-off custom-role run are resumed like any other conversation.
//!
//! Every attempt counts toward the per-session cap whether or not routing succeeded, because the
//! consumer loop gives no success feedback. A deterministic provider refusal fails the same way
//! over the same bytes, so `run_agent` records the tail's signature
//! ([`record_deterministic_failure`]) and the poller skips that session WITHOUT consuming budget
//! until a new message changes the tail.

use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};

use crate::agent::message_router::{AgentJob, MessageKind};
use crate::agent::registry::AGENT_REGISTRY;
use crate::session::SessionContext;
use crate::util::UnwrapPoison;
use crate::{ChatMessage, ChatRole, Role};

/// Interval between poller cycles once the startup window has passed.
const POLL_INTERVAL: Duration = Duration::from_mins(10);

/// Interval between poller cycles during the startup window.
const STARTUP_POLL_INTERVAL: Duration = Duration::from_mins(1);

/// How long after start the poller keeps `STARTUP_POLL_INTERVAL`.
const STARTUP_WINDOW: Duration = Duration::from_mins(5);

/// Maximum consecutive recovery attempts before giving up on a session.
const MAX_RETRIES: u8 = 10;

/// Base backoff in minutes, doubled per consecutive failure and capped at `MAX_BACKOFF_MINUTES`.
const BASE_BACKOFF_MINUTES: i64 = 10;

const MAX_BACKOFF_MINUTES: i64 = 40;

/// Grace period: recover only if the session's last candidate message is at least this old, so
/// agents still spawning are not raced.
const STALE_GRACE_PERIOD: Duration = Duration::from_mins(2);

struct RetryState {
    attempt_count: u8,
    /// When the last attempt was routed; `None` for an entry carrying only a deterministic-failure
    /// record.
    last_attempt_at: Option<DateTime<Utc>>,
    backoff_minutes: i64,
    /// Signature of the history tail at the last deterministic (refusal) failure, if any.
    deterministic_signature: Option<u64>,
    /// The exhausted entry's pending launch was already abandoned, so a later poll does not query
    /// it again.
    abandoned: bool,
}

impl RetryState {
    fn fresh() -> Self {
        Self {
            attempt_count: 0,
            last_attempt_at: None,
            backoff_minutes: BASE_BACKOFF_MINUTES,
            deterministic_signature: None,
            abandoned: false,
        }
    }
}

/// Per-session recovery bookkeeping, in memory only: a restart treats every session as fresh. An
/// entry goes when the session self-heals and persists once `MAX_RETRIES` is exhausted.
struct DeadSessionTracker {
    inner: Mutex<HashMap<String, RetryState>>,
}

impl DeadSessionTracker {
    fn new() -> Self {
        Self {
            inner: Mutex::new(HashMap::new()),
        }
    }

    /// Whether this entry's retries ran out and its pending launches still need abandoning.
    fn needs_abandon(&self, agent_id: &str) -> bool {
        self.inner
            .lock()
            .unwrap_poison()
            .get(agent_id)
            .is_some_and(|state| state.attempt_count >= MAX_RETRIES && !state.abandoned)
    }

    /// Record that the exhausted entry's launches were fully abandoned, so a later poll does not
    /// query them again.
    fn mark_abandoned(&self, agent_id: &str) {
        if let Some(state) = self.inner.lock().unwrap_poison().get_mut(agent_id) {
            state.abandoned = true;
        }
    }

    /// Whether the session may be retried: under the retry cap AND the adaptive backoff has
    /// elapsed.
    fn should_retry(&self, agent_id: &str) -> bool {
        let map = self.inner.lock().unwrap_poison();
        match map.get(agent_id) {
            Some(state) => {
                if state.attempt_count >= MAX_RETRIES {
                    return false;
                }
                state
                    .last_attempt_at
                    .is_none_or(|at| (Utc::now() - at).num_minutes() >= state.backoff_minutes)
            }
            None => true,
        }
    }

    /// Record a recovery attempt (increments the counter, updates the backoff).
    fn record_attempt(&self, agent_id: &str) {
        let mut map = self.inner.lock().unwrap_poison();
        let state = map
            .entry(agent_id.to_string())
            .or_insert_with(RetryState::fresh);
        state.attempt_count += 1;
        state.last_attempt_at = Some(Utc::now());
        state.backoff_minutes = (state.backoff_minutes * 2).min(MAX_BACKOFF_MINUTES);
    }

    /// Remove the tracking entry for a session that no longer needs recovery — the self-heal paths,
    /// stale cleanup and permanent abandon. The cap counts *consecutive* failures.
    fn cleanup(&self, agent_id: &str) {
        self.inner.lock().unwrap_poison().remove(agent_id);
    }

    /// Remember the history tail `agent_id` failed on, when the failure was deterministic. A no-op
    /// for a missing tail and for a conversation the poller never resumes.
    pub(crate) fn record_deterministic_failure(&self, agent_id: &str, last: Option<&ChatMessage>) {
        let Some(last) = last else {
            return;
        };
        if is_unrecoverable(agent_id) {
            return;
        }
        self.inner
            .lock()
            .unwrap_poison()
            .entry(agent_id.to_string())
            .or_insert_with(RetryState::fresh)
            .deterministic_signature = Some(history_signature(last.role, &last.content));
    }

    /// Whether a recorded deterministic failure already covers this exact tail — the poller's skip
    /// rule. `false` when nothing was recorded.
    fn unchanged_since_deterministic_failure(
        &self,
        agent_id: &str,
        last_role: ChatRole,
        tail_content: &str,
    ) -> bool {
        self.inner
            .lock()
            .unwrap_poison()
            .get(agent_id)
            .and_then(|state| state.deterministic_signature)
            .is_some_and(|signature| signature == history_signature(last_role, tail_content))
    }

    /// Drop the record — the history changed, so the next attempt is a different request.
    fn forget_deterministic_failure(&self, agent_id: &str) {
        let mut map = self.inner.lock().unwrap_poison();
        if let Some(state) = map.get_mut(agent_id) {
            state.deterministic_signature = None;
            if state.attempt_count == 0 {
                map.remove(agent_id);
            }
        }
    }

    /// Drop records whose session no longer exists: a session deleted outright never returns to
    /// drop its own. `live` is every eligible session this cycle.
    fn prune_deterministic_failures(&self, live: &HashSet<&str>) {
        self.inner.lock().unwrap_poison().retain(|agent_id, state| {
            state.deterministic_signature.is_none() || live.contains(agent_id.as_str())
        });
    }
}

static DEAD_SESSION_TRACKER: std::sync::LazyLock<DeadSessionTracker> =
    std::sync::LazyLock::new(DeadSessionTracker::new);

/// [`DeadSessionTracker::record_deterministic_failure`] for the agent runner.
pub(crate) fn record_deterministic_failure(agent_id: &str, last: Option<&ChatMessage>) {
    DEAD_SESSION_TRACKER.record_deterministic_failure(agent_id, last);
}

/// The signature of one history message: its role and content. Not the whole history — the tail is
/// what a recovery re-sends last.
fn history_signature(role: ChatRole, content: &str) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    // `Hash` for `str` writes the bytes plus a terminator, so role and content cannot run into each
    // other into the same digest.
    role.hash(&mut hasher);
    content.hash(&mut hasher);
    hasher.finish()
}

/// Whether the poller's SQL filter excludes this id: a background round or stage family.
fn is_unrecoverable(agent_id: &str) -> bool {
    crate::address::AgentAddress::parse(agent_id).is_some_and(|address| address.is_unrecoverable())
}

/// Run the recovery poller. The first cycle is a minute in, never immediate — this task starts
/// before `init_message_pipeline`, so a scan could route a recovery into a half-built pipeline.
pub async fn run_dead_session_recovery_loop() {
    let started = Instant::now();
    loop {
        let interval = if started.elapsed() < STARTUP_WINDOW {
            STARTUP_POLL_INTERVAL
        } else {
            POLL_INTERVAL
        };
        if !crate::shutdown::sleep_or_shutdown_or_drain(interval).await {
            break;
        }
        if let Err(e) = recover_dead_sessions().await {
            tracing::warn!(error = %e, "Dead session recovery poller failed");
        }
    }
}

/// Classify a session by its last persisted message role (and, for an `Assistant` tail, its raw
/// content). Candidates: a `User` tail (never answered); a `Tool` tail (a result was committed but
/// the run was cut before the reply — safe to resume, since there is no user-facing cancel path, so
/// it cannot mean cancelled); and an `Assistant` tail that is a dangling tool-call frame. Healthy:
/// any other `Assistant` content, and a `System` tail.
fn is_recovery_candidate(last_role: ChatRole, last_content: &str) -> bool {
    match last_role {
        ChatRole::User | ChatRole::Tool => true,
        ChatRole::Assistant => super::is_dangling_tool_call_frame(last_role, last_content),
        ChatRole::System => false,
    }
}

/// Check all sessions for dead direct user-agent sessions and route recovery jobs.
#[expect(clippy::too_many_lines)] // the poller's ordered candidate checks
async fn recover_dead_sessions() -> anyhow::Result<()> {
    let now = Utc::now();

    // SQL-side filtering keeps excluded sessions from being loaded. A chain step is always listed
    // through its pending envelope — a one-off role's `rolerun_` conversation is its step's durable
    // record.
    let chain_targets = crate::jobs::pending_chain_targets().await?;
    let excluded: Vec<&str> = crate::address::unrecoverable_agent_id_prefixes().collect();
    let sessions = crate::session::store()
        .list_sessions_with_metadata_excluding(&excluded, &chain_targets)
        .await?;

    let mut pending_worker_branches: Option<HashSet<String>> = None;
    for session in &sessions {
        let agent_id = &session.agent_id;

        let Some((last_role, tail_content)) = crate::session::store()
            .get_last_message_tail(agent_id)
            .await
        else {
            DEAD_SESSION_TRACKER.cleanup(agent_id);
            continue; // empty session — clean up any stale tracker entry
        };
        let age = now - session.last_activity;
        let grace = chrono::Duration::from_std(STALE_GRACE_PERIOD)
            .expect("STALE_GRACE_PERIOD fits in chrono::Duration");
        if !is_recovery_candidate(last_role, &tail_content) {
            // An assistant reply that is not a dangling frame, or a system message, means the turn
            // completed: clean up the retry entry and the failure record.
            DEAD_SESSION_TRACKER.cleanup(agent_id);
            // A healthy worker branch can still carry a launch whose report failed to persist at
            // boot; retry only branches that actually have one, after the cheap checks.
            if is_worker_branch(agent_id) && !AGENT_REGISTRY.contains(agent_id) && age >= grace {
                if pending_worker_branches.is_none() {
                    pending_worker_branches = Some(
                        match crate::jobs::pending_stage_worker_branches().await {
                            Ok(branches) => branches,
                            Err(e) => {
                                tracing::warn!(
                                    error = %e,
                                    "Dead session recovery: failed to list branches with pending worker launches"
                                );
                                HashSet::new()
                            }
                        },
                    );
                }
                if pending_worker_branches
                    .as_ref()
                    .is_some_and(|branches| branches.contains(agent_id))
                    && let Err(e) = crate::jobs::reconcile_stage_worker_launches(agent_id).await
                {
                    tracing::warn!(
                        agent_id = %agent_id,
                        error = %e,
                        "Dead session recovery: failed to retry a worker branch's pending launches"
                    );
                }
            }
            continue;
        }
        // A deterministic failure over the SAME tail would be refused again byte for byte: skip it
        // without touching the budget.
        if DEAD_SESSION_TRACKER.unchanged_since_deterministic_failure(
            agent_id,
            last_role,
            &tail_content,
        ) {
            tracing::debug!(
                agent_id = %agent_id,
                role = %last_role,
                "Dead session recovery: unchanged history after a deterministic failure — \
                 skipping (the same request would be refused again)"
            );
            continue;
        }
        DEAD_SESSION_TRACKER.forget_deterministic_failure(agent_id);
        if AGENT_REGISTRY.contains(agent_id) {
            // Agent is still running (or was just spawned).
            continue;
        }

        if age < grace {
            // Too recent — give the agent time to start.
            continue;
        }

        if crate::session::store().get_sleep_ended(agent_id).await {
            // The agent ended its turn via `sleep`: an intentional stop while waiting for input,
            // not a crash — never recover it, and reset any stale retry budget.
            forget_after_abandon(agent_id).await;
            continue;
        }

        // A branch launch stopped before it produced anything must never be auto-restarted, and
        // does not consume budget: a later fresh launch clears the mark. Any launch record still
        // pending under that mark is abandoned before the stop short-circuits the cycle.
        if session.launch_stopped {
            forget_after_abandon(agent_id).await;
            continue;
        }

        if !DEAD_SESSION_TRACKER.should_retry(agent_id) {
            // Retries exhausted: release a stage that would otherwise wait for this branch. A
            // failed store write is retried on a later poll; a backoff wait leaves the launch
            // pending.
            if DEAD_SESSION_TRACKER.needs_abandon(agent_id) && forget_after_abandon(agent_id).await
            {
                DEAD_SESSION_TRACKER.mark_abandoned(agent_id);
            }
            continue;
        }

        // Recover: retrieve the session context and validate it. Permanent data issues (missing
        // context, invalid role) are non-recoverable — abandon what they launched, clean up and
        // move on without consuming budget. A read fault is not a verdict: try again on a later
        // cycle.
        let ctx = match crate::session::store().get_session_context(agent_id).await {
            Ok(Some(ctx)) => ctx,
            Ok(None) => {
                forget_after_abandon(agent_id).await;
                tracing::warn!(
                    agent_id = %agent_id,
                    "Dead session recovery: no context found \
                     (corrupted data) — skipping permanently"
                );
                continue;
            }
            Err(e) => {
                tracing::warn!(
                    agent_id = %agent_id,
                    error = %e,
                    "Dead session recovery: could not read the session context — retrying later"
                );
                DEAD_SESSION_TRACKER.record_attempt(agent_id);
                continue;
            }
        };

        let Ok(role) = ctx.role.parse::<Role>() else {
            forget_after_abandon(agent_id).await;
            tracing::warn!(
                agent_id = %agent_id,
                role = %ctx.role,
                "Dead session recovery: invalid role in session context — \
                 skipping permanently"
            );
            continue;
        };

        // A paused workspace is a strict freeze: recovery waits for the unpause, the Manager's
        // interrupted turn included.
        if paused_workspace_blocks(&ctx).await {
            continue;
        }

        // Phase 2: route the recovery job. `false` means the branch is permanently un-recoverable
        // (its role record is gone): drop the tracker entry.
        if attempt_recovery(agent_id, &ctx, role).await {
            DEAD_SESSION_TRACKER.record_attempt(agent_id);
        } else {
            forget_after_abandon(agent_id).await;
        }
    }

    // A session deleted outright never returns to drop its own record.
    let live: HashSet<&str> = sessions
        .iter()
        .map(|session| session.agent_id.as_str())
        .collect();
    DEAD_SESSION_TRACKER.prune_deterministic_failures(&live);

    Ok(())
}

/// The pause guard: a paused workspace is a strict freeze, so interrupted work is never
/// auto-resumed (unpausing re-drives it), the Manager's own turn included.
async fn paused_workspace_blocks(ctx: &SessionContext) -> bool {
    match crate::launch::paused_named(&ctx.workspace_name).await {
        Ok(true) => {
            tracing::debug!(
                workspace = %ctx.workspace_name,
                "Dead session recovery: workspace paused — skipping"
            );
            true
        }
        Ok(false) => false,
        Err(e) => {
            tracing::warn!(
                workspace = %ctx.workspace_name,
                error = %e,
                "Dead session recovery: workspace lookup failed — skipping this cycle"
            );
            true
        }
    }
}

/// Caller must have already called
/// [`get_session_context`](super::SessionStore::get_session_context).
async fn attempt_recovery(agent_id: &str, ctx: &SessionContext, role: Role) -> bool {
    let recovery = match crate::launch_record::launch_for_recovery(
        &crate::session::store().conn,
        agent_id,
    )
    .await
    {
        Ok(recovery) => recovery,
        Err(e) => {
            tracing::warn!(
                agent_id = %agent_id,
                error = %e,
                "Dead session recovery: could not read the conversation's launch record — retrying later"
            );
            return true;
        }
    };
    let pin_on_retry = recovery.pin_on_retry();
    let launch = recovery.launch;
    let pending_message_id = recovery.pending_id;
    let role = launch.as_ref().map_or(role, |launch| launch.role);
    // Execution-time invariant: pinned roles (Assistant) never run outside the user's personal
    // workspace, even on recovery; a pinned role with an empty user is a permanent data condition.
    let Some(workspace_name) =
        crate::users::enforce_personal_pinning(role, &ctx.workspace_name, &ctx.user_name)
    else {
        tracing::error!(
            agent_id = %agent_id,
            role = %role.as_str(),
            workspace = %ctx.workspace_name,
            "Dead session recovery: pinned role with empty user — refusing to route unpinned"
        );
        return false;
    };

    match recovered_chain(agent_id, launch.as_ref()).await {
        ChainStep::Resume => {}
        ChainStep::Retire => return false,
    }

    let launch = match recovered_launch(agent_id, launch, role).await {
        RecoveredLaunch::Launch(launch) => launch,
        RecoveredLaunch::Refuse => return false,
        RecoveredLaunch::Retry => return true,
    };

    tracing::info!(
        agent_id = %agent_id,
        role = %role.as_str(),
        workspace = %workspace_name,
        user = %ctx.user_name,
        channel = %ctx.channel,
        "Dead session recovery: routing retry job"
    );

    // `reply_target` is not in session metadata: the recovery response is persisted to chat_history
    // and broadcast to the GUI, but may not reach unregistered chat users. The launch record is the
    // single source for the asker, extract, chain, suppression and role definition.
    //
    // The turn's own envelope id is carried so the recovered turn settles its record with the real
    // answer and queues its report under it; a reclaimed envelope leaves it only as the settlement
    // id (`envelope_wanted` lets a recovery retry run without its row).
    let pending_job_id = match pending_message_id {
        Some(id) => Some(id),
        None if role == Role::Worker && is_worker_branch(agent_id) => {
            match crate::jobs::stage_worker_launch_ids(agent_id).await {
                Ok(ids) => ids.into_iter().next(),
                Err(e) => {
                    tracing::warn!(
                        agent_id = %agent_id,
                        error = %e,
                        "Dead session recovery: could not read the branch's pending launch — retrying later"
                    );
                    return true;
                }
            }
        }
        None => None,
    };
    let mut job = AgentJob::new(
        String::new(),
        workspace_name,
        ctx.user_name.clone(),
        ctx.channel.clone(),
        MessageKind::RecoveryRetry,
        role,
    );
    job.pending_job_id = pending_job_id;
    job.launch_own = recovery.bound_to_message;
    job.launch_id = if pin_on_retry {
        launch.as_ref().and_then(|launch| launch.id.clone())
    } else {
        None
    };

    crate::agent::message_router::route(agent_id, job);
    true
}

enum RecoveredLaunch {
    /// The launch record to route, `None` for a built-in role that has none.
    Launch(Option<Box<crate::Launch>>),
    /// Nothing to run, ever: a deleted role or a conversation that lost its launch record.
    Refuse,
    /// The store could not be read: count the attempt and let the backoff retry later.
    Retry,
}

/// Resolve a recovered branch's launch record. A custom-role branch is resumable only while its
/// live role exists, and always runs with the launch's snapshot; a chain step that cannot run ends
/// its chain loudly.
async fn recovered_launch(
    agent_id: &str,
    launch: Option<crate::Launch>,
    role: Role,
) -> RecoveredLaunch {
    if role == Role::Custom {
        let Some(launch) = launch else {
            tracing::warn!(
                agent_id = %agent_id,
                "Dead session recovery: custom-role session without a launch record — skipping permanently"
            );
            return RecoveredLaunch::Refuse;
        };
        return match crate::custom_role::get(&launch.name).await {
            Ok(Some(_)) => RecoveredLaunch::Launch(Some(Box::new(launch))),
            Ok(None) => {
                tracing::warn!(
                    agent_id = %agent_id,
                    role = %launch.name,
                    "Dead session recovery: custom role no longer exists — skipping permanently"
                );
                if let Some(chain) = launch.chain.as_deref() {
                    crate::tools::chain::fail(chain, "the step's custom role no longer exists")
                        .await;
                }
                RecoveredLaunch::Refuse
            }
            Err(e) => {
                tracing::warn!(
                    agent_id = %agent_id,
                    role = %launch.name,
                    error = %e,
                    "Dead session recovery: custom role lookup failed — skipping this cycle"
                );
                RecoveredLaunch::Retry
            }
        };
    }
    if role == Role::Worker && is_worker_branch(agent_id) {
        let Some(launch) = launch else {
            tracing::warn!(
                agent_id = %agent_id,
                "Dead session recovery: worker branch session without a launch record — skipping permanently"
            );
            return RecoveredLaunch::Refuse;
        };
        return RecoveredLaunch::Launch(Some(Box::new(launch)));
    }
    RecoveredLaunch::Launch(launch.map(Box::new))
}

enum ChainStep {
    /// It resumes as the conversation's launch record says.
    Resume,
    /// It must not run: the chain was stopped, or its record cannot be read.
    Retire,
}

/// Decide from the conversation's launch record. A delegation fallback has no chain, so it always
/// resumes as a plain turn. A chain step resumes WITH its chain, so its answer is handed on instead
/// of reaching the owner. A step whose chain's durable row reads stopped — or cannot be read — must
/// not run again.
async fn recovered_chain(agent_id: &str, launch: Option<&crate::Launch>) -> ChainStep {
    let Some(chain) = launch.and_then(|launch| launch.chain.as_deref()) else {
        return ChainStep::Resume;
    };
    if crate::jobs::chain_stopped(&chain.id).await == Some(false) {
        return ChainStep::Resume;
    }
    retire_chain_step(agent_id).await;
    ChainStep::Retire
}

/// Take one conversation out of its chain step for good: the deliberate-stop mark keeps recovery
/// away, and the pointer goes.
async fn retire_chain_step(agent_id: &str) {
    if let Err(e) = crate::jobs::retire_chain_session(agent_id).await {
        tracing::warn!(
            agent_id = %agent_id,
            error = %e,
            "Failed to retire a chain step's conversation"
        );
    }
}

/// Whether an agent id is a worker branch's — asked of the one addressing type.
fn is_worker_branch(agent_id: &str) -> bool {
    crate::address::AgentAddress::parse(agent_id)
        .is_some_and(|address| address.branch_name().is_some())
}

/// Abandon a recovered worker branch's kept launch records; other conversations have none.
async fn abandon_stage_worker_launches(agent_id: &str) -> bool {
    if !is_worker_branch(agent_id) {
        return true;
    }
    crate::jobs::abandon_stage_worker_launch(agent_id).await
}

/// Abandon what a permanently un-recoverable branch launched and forget its tracker entry once the
/// abandon really succeeded; a failed store write is retried on a later poll.
async fn forget_after_abandon(agent_id: &str) -> bool {
    if abandon_stage_worker_launches(agent_id).await {
        DEAD_SESSION_TRACKER.cleanup(agent_id);
        true
    } else {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::super::BatchMetadata;
    use super::*;

    fn test_launch(
        id: &str,
        role: Role,
        name: &str,
        identifier: Option<&str>,
        agent_id: &str,
        workspace: &str,
    ) -> crate::Launch {
        crate::Launch {
            id: Some(id.to_string()),
            role,
            name: name.to_string(),
            identifier: identifier.map(str::to_string),
            prompt: String::new(),
            tools: Vec::new(),
            agent_id: agent_id.to_string(),
            reply_to: None,
            chain: None,
            extract: None,
            workspace_name: workspace.to_string(),
            user_name: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "gui".to_string(),
            suppressed: false,
        }
    }

    fn universal_context(channel: &str, workspace: &str, role: Role) -> SessionContext {
        SessionContext {
            channel: channel.to_string(),
            user_name: crate::users::ADMIN_USER_NAME.to_string(),
            workspace_name: workspace.to_string(),
            role: role.as_str().to_string(),
        }
    }

    async fn seed_pending_launch(launch: &crate::Launch, target: &str) {
        let conn = &crate::session::store().conn;
        let mut job = AgentJob::new(
            "pending launch",
            launch.workspace_name.clone(),
            launch.user_name.clone(),
            launch.channel.clone(),
            MessageKind::UserMessage,
            launch.role,
        );
        job.launch_id.clone_from(&launch.id);
        job.launch_own = true;
        let envelope = serde_json::to_string(&job).unwrap();
        let id = launch.id.as_deref().expect("launch id");
        let tx = conn.begin_tx().await.expect("begin a test pending launch");
        crate::launch_record::save_tx(&tx, launch).await.unwrap();
        tx.execute(
            "INSERT INTO pending_jobs (id, target_agent_id, envelope, created_at, launch_id) \
             VALUES (?1, ?2, ?3, ?4, ?1)",
            crate::db::params![id, target, envelope, crate::db::now()],
        )
        .await
        .unwrap();
        tx.commit().await.unwrap();
    }

    /// Append a user message bound to `launch`, as the launch's own outbox envelope would.
    async fn bind_user_message(launch: &crate::Launch, branch: &str) {
        seed_pending_launch(launch, branch).await;
        crate::session::store()
            .batch_append_with_context(
                branch,
                &[ChatMessage::user("the task")],
                BatchMetadata::context(
                    "gui",
                    crate::users::ADMIN_USER_NAME,
                    &launch.workspace_name,
                    launch.role.as_str(),
                ),
            )
            .await
            .unwrap();
        crate::session::store()
            .conn
            .execute(
                "UPDATE sessions SET pending_job_id = ?1 WHERE agent_id = ?2 AND role = 'user'",
                crate::db::params![launch.id.as_deref().expect("launch id"), branch],
            )
            .await
            .unwrap();
    }

    /// A recovered stage-dispatched worker keeps the pending launch record boot replay kept: its
    /// report is queued under that record and settles it when the stage consumes it.
    #[tokio::test]
    #[serial_test::serial(handover_records)]
    async fn a_recovered_stage_worker_reports_under_its_kept_launch() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("recovered_stage_worker")
                .to_string_lossy(),
            &format!("recovered_stage_worker_ws_{suffix}"),
        )
        .await;
        let stage_id = crate::address::AgentAddress::ticket(
            format!("recovered_{suffix}"),
            Role::Engineer.as_str(),
        )
        .id();
        let asker = crate::Asker {
            launch_id: Some(format!("stage_launch_{suffix}")),
            agent_id: stage_id.clone(),
            role: Role::Engineer,
            name: String::new(),
            identifier: None,
            workspace: ws.name.clone(),
        };
        let branch =
            crate::address::AgentAddress::worker_branch(format!("recovered_{suffix}")).id();
        let identifier = format!("recovered_{suffix}");
        let content = "the stage's task";
        let launch_id = format!("stage_worker_launch_{suffix}");
        let mut launch = test_launch(
            &launch_id,
            Role::Worker,
            "",
            Some(&identifier),
            &branch,
            &ws.name,
        );
        launch.reply_to = Some(Box::new(asker));
        seed_pending_launch(&launch, &branch).await;
        crate::session::store()
            .batch_append_with_context(
                &branch,
                &[ChatMessage::user(content)],
                BatchMetadata::context(
                    "gui",
                    crate::users::ADMIN_USER_NAME,
                    ws.name.as_str(),
                    Role::Worker.as_str(),
                ),
            )
            .await
            .unwrap();
        conn.execute(
            "UPDATE sessions SET pending_job_id = ?1 WHERE agent_id = ?2 AND role = 'user'",
            crate::db::params![launch_id.as_str(), branch.as_str()],
        )
        .await
        .unwrap();

        let ctx = universal_context("gui", &ws.name, Role::Worker);
        let mut rx = crate::agent::message_router::register_agent(&branch);
        assert!(
            attempt_recovery(&branch, &ctx, Role::Worker).await,
            "a stage worker branch is recoverable"
        );
        let retry = rx.try_recv().expect("the retry job is routed");
        assert_eq!(
            retry.pending_job_id.as_deref(),
            Some(launch_id.as_str()),
            "the recovered turn reports and settles under the kept launch"
        );
        assert_eq!(
            retry.launch_id.as_deref(),
            Some(launch_id.as_str()),
            "the recovered turn reads its launch record"
        );
        crate::agent::message_router::unregister_agent(&branch);
        conn.execute(
            "DELETE FROM pending_jobs WHERE id = ?1",
            crate::db::params![launch_id.as_str()],
        )
        .await
        .unwrap();
    }

    /// A handover the caller asked to deliver nowhere keeps that choice on its launch record across
    /// recovery of its own message, so the retried turn reads the same choice.
    #[tokio::test]
    #[serial_test::serial(handover_records)]
    async fn a_suppressed_handover_stays_suppressed_through_recovery() {
        crate::util::test::init_management_test_stores().await;
        let suffix = crate::generate_suffix();
        let branch = crate::address::AgentAddress::worker_branch(format!("quiet_{suffix}")).id();
        let folder = crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME);
        let launch = {
            let mut launch = test_launch(
                &format!("quiet_launch_{suffix}"),
                Role::Worker,
                "",
                Some(&format!("quiet_{suffix}")),
                &branch,
                &folder,
            );
            launch.channel = "cli".to_string();
            launch.suppressed = true;
            launch
        };
        bind_user_message(&launch, &branch).await;

        let ctx = universal_context("cli", &folder, Role::Worker);
        let mut rx = crate::agent::message_router::register_agent(&branch);
        assert!(
            attempt_recovery(&branch, &ctx, Role::Worker).await,
            "a worker branch is recoverable"
        );
        let job = rx.try_recv().expect("the retry job is routed");
        assert_eq!(
            job.launch_id.as_deref(),
            Some(launch.id.as_deref().expect("launch id")),
            "the retry points at the launch that carries the delivery choice"
        );
        let recovered = crate::launch_record::get(
            &crate::session::store().conn,
            launch.id.as_deref().expect("launch id"),
        )
        .await
        .unwrap()
        .expect("the launch record is still there");
        assert!(
            recovered.suppressed,
            "the retry keeps the caller's delivery choice"
        );
        crate::agent::message_router::unregister_agent(&branch);
        crate::session::store()
            .conn
            .execute(
                "DELETE FROM pending_jobs WHERE id = ?1",
                crate::db::params![launch.id.as_deref().expect("launch id")],
            )
            .await
            .unwrap();
        crate::session::store().delete(&branch).await.unwrap();
    }

    /// A chain step bound to its own message, which the owner stopped, is never resumed.
    #[tokio::test]
    #[serial_test::serial(drain)]
    async fn a_stopped_chain_step_is_never_resumed() {
        crate::util::test::init_management_test_stores().await;
        let suffix = crate::generate_suffix();
        let identifier = format!("stopped_{suffix}");
        let branch = crate::address::AgentAddress::worker_branch(identifier.clone()).id();
        let workspace = crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME);
        let chain = crate::launch::Chain {
            id: format!("stopped_step_{suffix}"),
            task: "draft it".to_string(),
            user: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "gui".to_string(),
            workspace: workspace.clone(),
            inherited: None,
            current: crate::launch::Step {
                addressee: crate::tools::send::Addressee::WorkerBranch,
                place: None,
                branch: Some(identifier.clone()),
                name: None,
                extract: None,
            },
            step: 1,
            next: Vec::new(),
            suppressed: false,
        };
        let mut launch = test_launch(
            &format!("stopped_launch_{suffix}"),
            Role::Worker,
            "",
            Some(&identifier),
            &branch,
            &workspace,
        );
        launch.chain = Some(Box::new(chain.clone()));
        crate::jobs::open_chain_record(&chain)
            .await
            .expect("open the chain's record row");
        crate::tools::chain::stop(&chain.id)
            .await
            .expect("stop the chain");
        bind_user_message(&launch, &branch).await;

        let ctx = universal_context("gui", &workspace, Role::Worker);
        let mut rx = crate::agent::message_router::register_agent(&branch);
        assert!(
            !attempt_recovery(&branch, &ctx, Role::Worker).await,
            "a stopped chain step is not resumed"
        );
        assert!(
            rx.try_recv().is_err(),
            "and nothing is routed into its conversation"
        );
        assert!(
            crate::session::store().get_launch_stopped(&branch).await,
            "the stopped conversation is never restarted by the poller"
        );
        crate::agent::message_router::unregister_agent(&branch);
        crate::session::store()
            .conn
            .execute(
                "DELETE FROM pending_jobs WHERE id = ?1",
                crate::db::params![launch.id.as_deref().expect("launch id")],
            )
            .await
            .unwrap();
        crate::session::store().delete(&branch).await.unwrap();
    }

    /// A later note/reply whose session pointer still names a completed chain step recovers as a
    /// delegation: no chain step, no spent schema, no suppression, and the owner's chain stays
    /// untouched.
    #[tokio::test]
    #[serial_test::serial(handover_records)]
    async fn a_session_pointer_fallback_recovers_as_a_delegation() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let identifier = format!("fallback_{suffix}");
        let branch = crate::address::AgentAddress::worker_branch(identifier.clone()).id();
        let workspace = crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME);
        let chain = crate::launch::Chain {
            id: format!("done_chain_{suffix}"),
            task: "draft it".to_string(),
            user: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "gui".to_string(),
            workspace: workspace.clone(),
            inherited: None,
            current: crate::launch::Step {
                addressee: crate::tools::send::Addressee::WorkerBranch,
                place: None,
                branch: Some(identifier.clone()),
                name: None,
                extract: None,
            },
            step: 1,
            next: Vec::new(),
            suppressed: false,
        };
        crate::jobs::open_chain_record(&chain)
            .await
            .expect("open the completed chain's record");
        crate::jobs::settle_record_answered(
            &chain.id,
            crate::outcome::Outcome::Done,
            Some("the final answer"),
        )
        .await;
        let mut launch = test_launch(
            &format!("fallback_launch_{suffix}"),
            Role::Worker,
            "",
            Some(&identifier),
            &branch,
            &workspace,
        );
        launch.chain = Some(Box::new(chain.clone()));
        launch.extract = Some(
            crate::extract::Extract::from_text(r#"{"type":"string"}"#).expect("a valid schema"),
        );
        launch.suppressed = true;
        crate::util::test::save_launch_on_branch(&launch, &branch).await;

        let ctx = universal_context("gui", &workspace, Role::Worker);
        let mut rx = crate::agent::message_router::register_agent(&branch);
        assert!(
            attempt_recovery(&branch, &ctx, Role::Worker).await,
            "a later turn on the branch is recoverable"
        );
        let job = rx.try_recv().expect("the retry job is routed");
        assert!(
            job.launch_id.is_none(),
            "the fallback routes as a delegation, not the stored chain launch"
        );
        let fallback = crate::launch_record::launch_for_recovery(conn, &branch)
            .await
            .unwrap()
            .launch
            .expect("the session pointer resolves");
        assert!(fallback.chain.is_none(), "the chain step is not resumed");
        assert!(
            fallback.extract.is_none(),
            "the spent schema is not resumed"
        );
        assert!(!fallback.suppressed, "the later turn is not suppressed");
        let (status, _, _) = crate::util::test::record_row(&chain.id)
            .await
            .expect("the chain's record stands");
        assert_eq!(
            status,
            crate::outcome::Outcome::Done.as_str(),
            "the owner's completed chain stays untouched"
        );
        crate::agent::message_router::unregister_agent(&branch);
        crate::session::store().delete(&branch).await.unwrap();
        conn.execute(
            "DELETE FROM jobs WHERE id = ?1",
            crate::db::params![chain.id.as_str()],
        )
        .await
        .unwrap();
    }

    /// A launch bound to the conversation's last user message still resumes its chain and extract.
    #[tokio::test]
    #[serial_test::serial(handover_records)]
    async fn a_message_bound_launch_resumes_its_chain_and_extract() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let identifier = format!("bound_{suffix}");
        let branch = crate::address::AgentAddress::worker_branch(identifier.clone()).id();
        let workspace = crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME);
        let chain = crate::launch::Chain {
            id: format!("bound_chain_{suffix}"),
            task: "draft it".to_string(),
            user: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "gui".to_string(),
            workspace: workspace.clone(),
            inherited: None,
            current: crate::launch::Step {
                addressee: crate::tools::send::Addressee::WorkerBranch,
                place: None,
                branch: Some(identifier.clone()),
                name: None,
                extract: None,
            },
            step: 1,
            next: Vec::new(),
            suppressed: false,
        };
        let mut launch = test_launch(
            &format!("bound_launch_{suffix}"),
            Role::Worker,
            "",
            Some(&identifier),
            &branch,
            &workspace,
        );
        launch.chain = Some(Box::new(chain.clone()));
        launch.extract = Some(
            crate::extract::Extract::from_text(r#"{"type":"string"}"#).expect("a valid schema"),
        );
        bind_user_message(&launch, &branch).await;

        let ctx = universal_context("gui", &workspace, Role::Worker);
        let mut rx = crate::agent::message_router::register_agent(&branch);
        assert!(
            attempt_recovery(&branch, &ctx, Role::Worker).await,
            "the launch's own turn is recoverable"
        );
        let job = rx.try_recv().expect("the retry job is routed");
        assert_eq!(
            job.launch_id.as_deref(),
            Some(launch.id.as_deref().expect("launch id")),
            "the retry keeps the message-bound launch"
        );
        let bound = crate::launch_record::launch_for_recovery(conn, &branch)
            .await
            .unwrap()
            .launch
            .expect("the message binds the launch");
        assert!(
            bound.chain.is_some(),
            "the chain step resumes with its chain"
        );
        assert!(
            bound.extract.is_some(),
            "and with the schema its answer needs"
        );
        crate::agent::message_router::unregister_agent(&branch);
        conn.execute(
            "DELETE FROM pending_jobs WHERE id = ?1",
            crate::db::params![launch.id.as_deref().expect("launch id")],
        )
        .await
        .unwrap();
        crate::session::store().delete(&branch).await.unwrap();
    }

    /// An edit to the live custom role between launch and recovery never changes the recovered
    /// prompt, tools or branch identifier: the launch record's snapshot is the definition.
    #[tokio::test]
    #[serial_test::serial(handover_records)]
    async fn a_custom_role_edit_between_launch_and_recovery_keeps_the_launch_snapshot() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let name = format!("snap{suffix}");
        crate::custom_role::create(
            &name,
            "live prompt",
            &["read".to_string()],
            crate::custom_role::CustomRoleBehavior::Continuous,
        )
        .await
        .unwrap();
        let workspace = crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME);
        let branch = crate::address::AgentAddress::custom_role(&name, Some("night")).id();
        let launch_id = format!("snapshot_launch_{suffix}");
        let mut launch = test_launch(
            &launch_id,
            Role::Custom,
            &name,
            Some("night"),
            &branch,
            &workspace,
        );
        launch.prompt = "snapshot prompt".to_string();
        launch.tools = vec!["read".to_string()];
        crate::util::test::save_launch_on_branch(&launch, &branch).await;
        let edited_tools = ["search".to_string()];
        crate::custom_role::update(&name, Some("edited prompt"), Some(&edited_tools), None)
            .await
            .unwrap();

        let ctx = universal_context("gui", &workspace, Role::Custom);
        let mut rx = crate::agent::message_router::register_agent(&branch);
        assert!(
            attempt_recovery(&branch, &ctx, Role::Custom).await,
            "a live custom role branch is recoverable"
        );
        let job = rx.try_recv().expect("the retry job is routed");
        assert_eq!(job.role, Role::Custom);
        assert!(
            job.launch_id.is_none(),
            "the session-pointer fallback routes as a delegation"
        );
        let recovered = crate::launch_record::launch_for_recovery(conn, &branch)
            .await
            .unwrap()
            .launch
            .expect("the session pointer resolves its snapshot");
        assert_eq!(recovered.prompt, "snapshot prompt");
        assert_eq!(recovered.tools, vec!["read".to_string()]);
        assert_eq!(recovered.identifier.as_deref(), Some("night"));
        crate::agent::message_router::unregister_agent(&branch);
        crate::session::store().delete(&branch).await.unwrap();
        conn.execute(
            "DELETE FROM custom_roles WHERE name = ?1",
            crate::db::params![name.as_str()],
        )
        .await
        .unwrap();
    }

    /// A deleted custom role refuses recovery every time, without routing a turn.
    #[tokio::test]
    #[serial_test::serial(handover_records)]
    async fn a_deleted_custom_role_is_refused_consistently() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let name = format!("gone{suffix}");
        crate::custom_role::create(
            &name,
            "prompt",
            &[],
            crate::custom_role::CustomRoleBehavior::Continuous,
        )
        .await
        .unwrap();
        let workspace = crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME);
        let branch = crate::address::AgentAddress::custom_role(&name, Some("night")).id();
        let launch = test_launch(
            &format!("gone_launch_{suffix}"),
            Role::Custom,
            &name,
            Some("night"),
            &branch,
            &workspace,
        );
        crate::util::test::save_launch_on_branch(&launch, &branch).await;
        conn.execute(
            "DELETE FROM custom_roles WHERE name = ?1",
            crate::db::params![name.as_str()],
        )
        .await
        .unwrap();

        let ctx = universal_context("gui", &workspace, Role::Custom);
        let mut rx = crate::agent::message_router::register_agent(&branch);
        for attempt in 0..2 {
            assert!(
                !attempt_recovery(&branch, &ctx, Role::Custom).await,
                "a deleted role is refused (attempt {attempt})"
            );
            assert!(
                rx.try_recv().is_err(),
                "a deleted role routes nothing (attempt {attempt})"
            );
        }
        crate::agent::message_router::unregister_agent(&branch);
        crate::session::store().delete(&branch).await.unwrap();
    }

    /// A worker branch with a launch record recovers from the record's identifier before its first
    /// turn, without any identifier on the session row.
    #[tokio::test]
    #[serial_test::serial(handover_records)]
    async fn a_worker_branch_recovers_from_its_launch_record_before_its_first_turn() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let identifier = format!("first_{suffix}");
        let branch = crate::address::AgentAddress::worker_branch(identifier.clone()).id();
        let workspace = crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME);
        let launch = test_launch(
            &format!("first_launch_{suffix}"),
            Role::Worker,
            "",
            Some(&identifier),
            &branch,
            &workspace,
        );
        crate::util::test::save_launch_on_branch(&launch, &branch).await;

        let ctx = universal_context("gui", &workspace, Role::Worker);
        let mut rx = crate::agent::message_router::register_agent(&branch);
        assert!(
            attempt_recovery(&branch, &ctx, Role::Worker).await,
            "a worker branch with a launch identifier is recoverable"
        );
        let job = rx.try_recv().expect("the retry job is routed");
        assert_eq!(job.role, Role::Worker);
        assert!(
            job.launch_id.is_none(),
            "the session-pointer fallback resolves through the branch delegation view"
        );
        let recovered = crate::launch_record::launch_for_recovery(conn, &branch)
            .await
            .unwrap()
            .launch
            .expect("the session pointer resolves");
        assert_eq!(recovered.identifier.as_deref(), Some(identifier.as_str()));
        crate::agent::message_router::unregister_agent(&branch);
        crate::session::store().delete(&branch).await.unwrap();
    }

    /// A deterministic failure over the tail the poller still sees is skipped without consuming
    /// budget; a new message makes the session a candidate again.
    #[test]
    // Serialized with the poller tests: `recover_dead_sessions` prunes records whose session the
    // test DB does not list, and this test's ids are not in it.
    #[serial_test::serial(provider, drain)]
    fn deterministic_failure_over_an_unchanged_tail_is_skipped() {
        let agent_id = "test_deterministic_engineer";
        let tail = ChatMessage::user("stuck question");

        assert!(
            !DEAD_SESSION_TRACKER.unchanged_since_deterministic_failure(
                agent_id,
                ChatRole::User,
                &tail.content
            ),
            "no record yet — the session is recoverable"
        );

        record_deterministic_failure(agent_id, Some(&tail));
        assert!(
            DEAD_SESSION_TRACKER.unchanged_since_deterministic_failure(
                agent_id,
                ChatRole::User,
                &tail.content
            ),
            "the same tail must be skipped"
        );
        assert!(DEAD_SESSION_TRACKER.should_retry(agent_id));
        assert_eq!(
            DEAD_SESSION_TRACKER
                .inner
                .lock()
                .unwrap_poison()
                .get(agent_id)
                .map(|state| state.attempt_count),
            Some(0),
            "the skip must not record a recovery attempt"
        );

        assert!(
            !DEAD_SESSION_TRACKER.unchanged_since_deterministic_failure(
                agent_id,
                ChatRole::User,
                "a new question"
            ),
            "a changed tail must be recovered"
        );
        assert!(
            !DEAD_SESSION_TRACKER.unchanged_since_deterministic_failure(
                agent_id,
                ChatRole::Assistant,
                &tail.content
            ),
            "the role is part of the signature"
        );

        DEAD_SESSION_TRACKER.forget_deterministic_failure(agent_id);
        assert!(!DEAD_SESSION_TRACKER.unchanged_since_deterministic_failure(
            agent_id,
            ChatRole::User,
            &tail.content
        ));

        for excluded in ["analyze_test_det", "ticket_test_det"] {
            record_deterministic_failure(excluded, Some(&tail));
            assert!(
                !DEAD_SESSION_TRACKER.unchanged_since_deterministic_failure(
                    excluded,
                    ChatRole::User,
                    &tail.content
                ),
                "{excluded} must not be recorded"
            );
        }
        // A Manager and a one-off custom-role run ARE resumed, so their deterministic failures are
        // tracked too.
        for recoverable in ["manager_test_det", "rolerun_briefer:abc123"] {
            record_deterministic_failure(recoverable, Some(&tail));
            assert!(
                DEAD_SESSION_TRACKER.unchanged_since_deterministic_failure(
                    recoverable,
                    ChatRole::User,
                    &tail.content
                ),
                "{recoverable} must be recorded"
            );
            DEAD_SESSION_TRACKER.forget_deterministic_failure(recoverable);
        }
        record_deterministic_failure("test_deterministic_no_tail", None);
        assert!(!DEAD_SESSION_TRACKER.unchanged_since_deterministic_failure(
            "test_deterministic_no_tail",
            ChatRole::User,
            ""
        ));
    }

    // The process-global test DB, retry tracker and agent registry; each test carries the serial
    // keys for the globals it touches.

    /// Seed a direct session whose tail is a dangling emission-time worker tool-call frame plus the
    /// caller-owned launched job; returns the `job_id`.
    async fn seed_dangling_durable_session(agent_id: &str, ws: &crate::Workspace) -> String {
        let conn = &crate::session::store().conn;

        let frame = crate::providers::reasoning::assistant_replay_payload(
            Some(""),
            &[crate::ToolCall {
                id: "call_worker_e2e".to_string(),
                name: "send".to_string(),
                arguments: serde_json::json!({"message": "do the work", "addressee": "worker"}),
            }],
            None,
        )
        .to_string();
        crate::session::store()
            .append_messages(
                agent_id,
                &[
                    crate::ChatMessage::user("do the work"),
                    crate::ChatMessage::assistant(frame),
                ],
                false,
                BatchMetadata::context("gui", "e2e_user", ws.name.as_str(), "engineer"),
            )
            .await
            .unwrap();

        let past = (chrono::Utc::now() - chrono::Duration::minutes(10)).to_rfc3339();
        conn.execute(
            "UPDATE session_metadata SET last_activity = ?1 WHERE agent_id = ?2",
            crate::db::params![past, agent_id],
        )
        .await
        .unwrap();

        let job_id = format!("dangling_worker_{}", crate::generate_suffix());
        crate::util::test::seed_handover_record(
            &job_id,
            crate::Role::Engineer,
            agent_id,
            &ws.name,
            crate::outcome::Outcome::Running,
        )
        .await;
        let session_rows = conn
            .query(
                "SELECT role FROM sessions WHERE agent_id = ?1 ORDER BY id",
                crate::db::params![agent_id],
            )
            .await
            .unwrap();
        let roles: Vec<String> = session_rows
            .iter()
            .map(|r| r.get::<String>(0).unwrap())
            .collect();
        assert_eq!(
            roles,
            vec!["user", "assistant"],
            "frame persisted with NO tool-result row: {roles:?}"
        );

        job_id
    }

    /// A live agent blocks recovery at the registry gate: the job is NOT resumed and no attempt is
    /// recorded.
    #[tokio::test]
    #[serial_test::serial(provider, drain)] // serializes the process-global fake provider (providers::PROVIDER) + shutdown drain flag
    async fn live_running_session_is_not_recovered() {
        crate::util::test::init_test_stores().await;
        let ws = crate::util::test::create_test_workspace(
            "/tmp/dead_session_live_ws",
            "dead_session_live_ws",
        )
        .await;
        let agent_id = format!("e2e_user_{}_engineer", ws.name);
        let conn = &crate::session::store().conn;
        let job_id = seed_dangling_durable_session(&agent_id, &ws).await;

        let generation = crate::util::test::register_running_agent(
            &agent_id,
            crate::Role::Engineer,
            &ws,
            crate::work_unit::WorkUnit::Turn,
        );

        recover_dead_sessions().await.unwrap();

        let jobs = conn
            .query(
                "SELECT status FROM jobs WHERE id = ?1",
                crate::db::params![job_id.clone()],
            )
            .await
            .unwrap();
        assert_eq!(jobs.len(), 1, "job must not be terminalized");
        assert_eq!(jobs[0].get::<String>(0).unwrap(), "launched");
        assert!(
            DEAD_SESSION_TRACKER.should_retry(&agent_id),
            "no recovery attempt recorded for a live session"
        );

        AGENT_REGISTRY.deregister(&agent_id, generation);

        conn.execute(
            "DELETE FROM sessions WHERE agent_id = ?1",
            crate::db::params![agent_id.clone()],
        )
        .await
        .unwrap();
        conn.execute(
            "DELETE FROM session_metadata WHERE agent_id = ?1",
            crate::db::params![agent_id.as_str()],
        )
        .await
        .unwrap();
        conn.execute(
            "DELETE FROM jobs WHERE id = ?1",
            crate::db::params![job_id.clone()],
        )
        .await
        .unwrap();
    }

    /// Recovery of a queued non-launch envelope pins the launch that envelope named, not the
    /// session's newer current pointer.
    #[tokio::test]
    #[serial_test::serial(handover_records)]
    async fn a_recovery_uses_the_pinned_envelopes_launch_over_the_current_pointer() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let identifier = format!("pinned_{suffix}");
        let branch = crate::address::AgentAddress::worker_branch(identifier.clone()).id();
        let workspace = crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME);
        let pinned = test_launch(
            &format!("pinned_old_{suffix}"),
            Role::Worker,
            "",
            Some(&identifier),
            &branch,
            &workspace,
        );
        let current = test_launch(
            &format!("pinned_new_{suffix}"),
            Role::Worker,
            "",
            Some(&identifier),
            &branch,
            &workspace,
        );
        let envelope_id = format!("pinned_env_{suffix}");
        let tx = conn.begin_tx().await.expect("begin a pinned test launch");
        crate::launch_record::save_tx(&tx, &pinned).await.unwrap();
        crate::launch_record::save_tx(&tx, &current).await.unwrap();
        crate::launch_record::set_session_launch_tx(
            &tx,
            &branch,
            current.id.as_deref().expect("launch id"),
        )
        .await
        .unwrap();
        tx.execute(
            "INSERT INTO pending_jobs (id, target_agent_id, pinned_launch_id, envelope, created_at) \
             VALUES (?1, ?2, ?3, '{}', ?4)",
            crate::db::params![
                envelope_id.as_str(),
                branch.as_str(),
                pinned.id.as_deref().expect("launch id"),
                crate::db::now().as_str(),
            ],
        )
        .await
        .unwrap();
        tx.execute(
            "INSERT INTO sessions (agent_id, role, content, created_at, pending_job_id) \
             VALUES (?1, 'user', 'reply', ?2, ?3)",
            crate::db::params![
                branch.as_str(),
                crate::db::now().as_str(),
                envelope_id.as_str(),
            ],
        )
        .await
        .unwrap();
        tx.commit().await.unwrap();
        let ctx = universal_context("gui", &workspace, Role::Worker);
        let mut rx = crate::agent::message_router::register_agent(&branch);
        assert!(attempt_recovery(&branch, &ctx, Role::Worker).await);
        let job = rx.try_recv().expect("the retry job is routed");
        assert_eq!(
            job.launch_id.as_deref(),
            Some(pinned.id.as_deref().expect("launch id")),
            "the envelope's pinned launch is kept, not the session's pointer"
        );
        assert_eq!(
            job.pending_job_id.as_deref(),
            Some(envelope_id.as_str()),
            "the recovery consumes the recovered envelope"
        );
        crate::agent::message_router::unregister_agent(&branch);
        crate::session::store().delete(&branch).await.unwrap();
        conn.execute(
            "DELETE FROM pending_jobs WHERE id = ?1",
            crate::db::params![envelope_id.as_str()],
        )
        .await
        .unwrap();
        crate::launch_record::purge_orphans(conn).await.unwrap();
    }

    /// A workspace Manager's interrupted turn is recovered like any other conversation's.
    #[tokio::test]
    #[serial_test::serial(handover_records)]
    async fn a_manager_turn_is_recovered() {
        crate::util::test::init_management_test_stores().await;
        let workspace = "manager_recovery_ws";
        let manager = crate::address::AgentAddress::manager(workspace).id();
        let ctx = universal_context("gui", workspace, Role::Manager);
        let mut rx = crate::agent::message_router::register_agent(&manager);
        assert!(
            attempt_recovery(&manager, &ctx, Role::Manager).await,
            "a Manager turn is recoverable"
        );
        let job = rx.try_recv().expect("the retry job is routed");
        assert_eq!(job.role, Role::Manager);
        assert_eq!(job.kind, MessageKind::RecoveryRetry);
        crate::agent::message_router::unregister_agent(&manager);
    }

    /// A one-off custom-role run whose turn was interrupted resumes with its launch record.
    #[tokio::test]
    #[serial_test::serial(handover_records)]
    async fn a_one_off_custom_role_run_is_recovered() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let name = format!("oneoff{suffix}");
        crate::custom_role::create(
            &name,
            "do the one thing",
            &[],
            crate::custom_role::CustomRoleBehavior::OneOff,
        )
        .await
        .unwrap();
        let workspace = crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME);
        let branch = crate::address::AgentAddress::custom_role_run(&name).id();
        let launch_id = format!("oneoff_launch_{suffix}");
        let launch = test_launch(&launch_id, Role::Custom, &name, None, &branch, &workspace);
        bind_user_message(&launch, &branch).await;

        let ctx = universal_context("gui", &workspace, Role::Custom);
        let mut rx = crate::agent::message_router::register_agent(&branch);
        assert!(
            attempt_recovery(&branch, &ctx, Role::Custom).await,
            "a one-off custom-role run is recoverable"
        );
        let job = rx.try_recv().expect("the retry job is routed");
        assert_eq!(job.role, Role::Custom);
        assert_eq!(job.pending_job_id.as_deref(), Some(launch_id.as_str()));
        assert_eq!(job.launch_id.as_deref(), Some(launch_id.as_str()));
        crate::agent::message_router::unregister_agent(&branch);
        conn.execute(
            "DELETE FROM pending_jobs WHERE id = ?1",
            crate::db::params![launch_id.as_str()],
        )
        .await
        .unwrap();
        crate::session::store().delete(&branch).await.unwrap();
    }
}
