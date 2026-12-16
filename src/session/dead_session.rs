//! Dead-session recovery poller: check direct user-agent sessions for silent failure and re-trigger
//! the agent by routing a recovery job through the message router.
//!
//! Three states are dead: an **unanswered user message**, an **unfinished turn** whose last message
//! is a tool result, and a **dangling tool-call frame** whose calls have no results (the re-run's
//! `complete_pending_tool_calls` settles them before the next LLM call).
//!
//! Recovery runs once a minute for `STARTUP_WINDOW` after start, then every `POLL_INTERVAL`, and
//! only for a candidate whose last message is at least `STALE_GRACE_PERIOD` old. The poller skips
//! `manager_*` and every prefix in [`crate::address::TRANSIENT_AGENT_ID_PREFIXES`]; a custom role's
//! continuable `role_*` branch IS recovered.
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
    /// for a missing tail and for a non-user-facing id.
    pub(crate) fn record_deterministic_failure(&self, agent_id: &str, last: Option<&ChatMessage>) {
        let Some(last) = last else {
            return;
        };
        if is_non_user_facing(agent_id) {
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

/// Whether the poller's SQL filter excludes this id: a workspace Manager, or a transient kind.
fn is_non_user_facing(agent_id: &str) -> bool {
    crate::address::AgentAddress::parse(agent_id)
        .is_some_and(|address| address.is_non_user_facing())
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
    let sessions = crate::session::store()
        .list_sessions_with_metadata_excluding(
            &crate::address::non_user_facing_agent_id_prefixes().collect::<Vec<&str>>(),
            &chain_targets,
        )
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

        // A paused workspace is a strict freeze: recovery waits for the unpause. The Manager's own
        // triage is the one exemption.
        if role != Role::Manager && paused_workspace_blocks(&ctx).await {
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
/// auto-resumed (unpausing re-drives it). The caller exempts only the Manager.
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

    let chain = match recovered_chain(agent_id, ctx).await {
        ChainStep::Resume(chain) => chain,
        ChainStep::Retire => return false,
    };

    let launch = match recovered_launch(agent_id, ctx, role, chain.as_deref()).await {
        RecoveredLaunch::Launch(launch) => launch.map(|launch| *launch),
        RecoveredLaunch::Refuse => return false,
        RecoveredLaunch::Retry => return true,
    };

    // Recovery retry: `RecoveryRetry` with empty content, so the agent runs against the existing
    // history — no boilerplate message, no emoji feedback. A handover the caller asked to deliver
    // nowhere keeps that choice; a read fault proves nothing about it, so the retry waits.
    let suppressed = match crate::jobs::suppressed_for_conversation(agent_id).await {
        Ok(suppressed) => suppressed,
        Err(e) => {
            tracing::warn!(
                agent_id = %agent_id,
                error = %e,
                "Dead session recovery: could not read the handover's delivery choice — retrying later"
            );
            return true;
        }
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
    // and broadcast to the GUI, but may not reach unregistered chat users. A recovered worker
    // branch's asker travels on its launch above (`Launch::reply_to`), read by the report path.
    let pending_job_id = if role == Role::Worker && is_worker_branch(agent_id) {
        let tail_pending = match crate::session::store()
            .last_user_pending_job_id(agent_id)
            .await
        {
            Ok(id) => id,
            Err(e) => {
                tracing::warn!(
                    agent_id = %agent_id,
                    error = %e,
                    "Dead session recovery: could not read the branch's last launch binding — retrying later"
                );
                return true;
            }
        };
        match crate::jobs::stage_worker_launch_ids(agent_id).await {
            Ok(ids) => tail_pending
                .filter(|id| ids.contains(id))
                .or_else(|| ids.into_iter().next()),
            Err(e) => {
                tracing::warn!(
                    agent_id = %agent_id,
                    error = %e,
                    "Dead session recovery: could not read the branch's pending launch — retrying later"
                );
                return true;
            }
        }
    } else {
        None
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
    job.custom_role = launch;
    // A recovered turn transforms its answer exactly as the interrupted one would have.
    job.extract.clone_from(&ctx.extract);
    job.suppressed = suppressed;

    crate::agent::message_router::route(agent_id, job);
    true
}

enum RecoveredLaunch {
    /// The launch to route, `None` for a built-in role. Boxed because a launch carries a
    /// [`serde_json::Value`].
    Launch(Option<Box<crate::Launch>>),
    /// Nothing to run, ever: a deleted role or a conversation that lost its role name.
    Refuse,
    /// The store could not be read: count the attempt and let the backoff retry later.
    Retry,
}

/// Rebuild a recovered branch's launch from its conversation's record. A custom-role branch is
/// resumable only while its record exists; a chain step that cannot run ends its chain loudly.
async fn recovered_launch(
    agent_id: &str,
    ctx: &SessionContext,
    role: Role,
    chain: Option<&crate::launch::Chain>,
) -> RecoveredLaunch {
    if role == Role::Custom {
        let Some(name) = ctx.custom_role.as_deref() else {
            tracing::warn!(
                agent_id = %agent_id,
                "Dead session recovery: custom-role session without a role name — skipping permanently"
            );
            if let Some(chain) = chain {
                crate::tools::chain::fail(chain, "the step's conversation lost its role name")
                    .await;
            }
            return RecoveredLaunch::Refuse;
        };
        return match crate::custom_role::get(name).await {
            Ok(Some(record)) => RecoveredLaunch::Launch(Some(Box::new(crate::Launch {
                role: Role::Custom,
                name: name.to_string(),
                identifier: ctx.custom_identifier.clone(),
                prompt: record.prompt,
                tools: record.tools,
                agent_id: agent_id.to_string(),
                // The conversation that asked for this role's answer, so it returns there.
                reply_to: ctx.reply_to.clone().map(Box::new),
                chain: chain.cloned().map(Box::new),
                extract: ctx.extract.clone(),
            }))),
            Ok(None) => {
                tracing::warn!(
                    agent_id = %agent_id,
                    role = %name,
                    "Dead session recovery: custom role no longer exists — skipping permanently"
                );
                if let Some(chain) = chain {
                    crate::tools::chain::fail(chain, "the step's custom role no longer exists")
                        .await;
                }
                RecoveredLaunch::Refuse
            }
            Err(e) => {
                tracing::warn!(
                    agent_id = %agent_id,
                    role = %name,
                    error = %e,
                    "Dead session recovery: custom role lookup failed — skipping this cycle"
                );
                RecoveredLaunch::Retry
            }
        };
    }
    if role == Role::Worker && is_worker_branch(agent_id) {
        let Some(branch) = ctx.custom_identifier.clone() else {
            tracing::warn!(
                agent_id = %agent_id,
                "Dead session recovery: worker branch session without a recorded branch name — skipping permanently"
            );
            if let Some(chain) = chain {
                crate::tools::chain::fail(chain, "the step's conversation lost its branch name")
                    .await;
            }
            return RecoveredLaunch::Refuse;
        };
        return RecoveredLaunch::Launch(Some(Box::new(crate::Launch {
            role: Role::Worker,
            name: String::new(),
            identifier: Some(branch),
            prompt: String::new(),
            tools: Vec::new(),
            agent_id: agent_id.to_string(),
            // The conversation that asked for this branch's work, so its report returns there.
            reply_to: ctx.reply_to.clone().map(Box::new),
            chain: chain.cloned().map(Box::new),
            extract: ctx.extract.clone(),
        })));
    }
    RecoveredLaunch::Launch(None)
}

enum ChainStep {
    /// It resumes as this chain's step — `None` for a conversation that is no chain step at all.
    Resume(Option<Box<crate::launch::Chain>>),
    /// It must not run: the chain was stopped, or its record cannot be read.
    Retire,
}

/// Decide from the conversation's own chain record. A chain step resumes WITH its chain, so its
/// answer is handed on instead of reaching the owner. A step the owner stopped must not run again.
async fn recovered_chain(agent_id: &str, ctx: &SessionContext) -> ChainStep {
    match ctx.chain.as_deref() {
        None => ChainStep::Resume(None),
        Some(chain) if !crate::tools::chain::stopped(chain) => {
            ChainStep::Resume(Some(Box::new(chain.clone())))
        }
        Some(_) => {
            retire_chain_step(agent_id).await;
            ChainStep::Retire
        }
    }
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
        let asker = crate::util::test::stage_asker(&stage_id, &ws.name);
        let branch =
            crate::address::AgentAddress::worker_branch(format!("recovered_{suffix}")).id();
        let content = "the stage's task";
        let job = crate::util::test::worker_launch_job(
            content,
            &ws.name,
            &branch,
            &format!("recovered_{suffix}"),
            Some(asker.clone()),
        );
        let launch_id = format!("stage_worker_launch_{suffix}");
        conn.execute(
            crate::jobs::PENDING_JOB_INSERT_SQL,
            crate::jobs::pending_job_params(&launch_id, &job, None, &crate::db::now())
                .expect("encode the worker launch"),
        )
        .await
        .expect("seed the worker launch");
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "user",
            content,
            Some("turn_recovered"),
            Some(&launch_id),
        )
        .await;

        let ctx = SessionContext {
            channel: "gui".to_string(),
            user_name: crate::users::ADMIN_USER_NAME.to_string(),
            workspace_name: ws.name.clone(),
            role: Role::Worker.as_str().to_string(),
            custom_role: None,
            custom_identifier: Some(format!("recovered_{suffix}")),
            reply_to: Some(asker),
            chain: None,
            extract: None,
        };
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
        crate::agent::message_router::unregister_agent(&branch);
        crate::jobs::delete_pending_job(conn, &launch_id)
            .await
            .expect("clean up the kept launch");
    }

    /// A handover the caller asked to deliver nowhere keeps that choice across recovery: the
    /// retried turn delivers nothing either.
    #[tokio::test]
    #[serial_test::serial(handover_records)]
    async fn a_suppressed_handover_stays_suppressed_through_recovery() {
        crate::util::test::init_management_test_stores().await;
        let branch = crate::address::AgentAddress::worker_branch("quiet".to_owned()).id();
        let folder = crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME);
        let record = crate::agent::message_router::AgentJob {
            content: "do it quietly".to_string(),
            workspace_name: folder.clone(),
            user_name: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "cli".to_string(),
            kind: MessageKind::AgentMessage,
            role: Role::Worker,
            reply_target: None,
            pending_job_id: None,
            pause_notice_id: None,
            originating_workspace: None,
            custom_role: None,
            reply_to_custom: None,
            urgent: false,
            extract: None,
            suppressed: true,
        };
        crate::jobs::open_handover_record("quiet_handover", &record, &branch)
            .await
            .expect("the handover's record row");

        let ctx = SessionContext {
            channel: "cli".to_string(),
            user_name: crate::users::ADMIN_USER_NAME.to_string(),
            workspace_name: folder,
            role: Role::Worker.as_str().to_string(),
            custom_role: None,
            custom_identifier: Some("quiet".to_string()),
            reply_to: None,
            chain: None,
            extract: None,
        };
        let mut rx = crate::agent::message_router::register_agent(&branch);
        assert!(
            attempt_recovery(&branch, &ctx, Role::Worker).await,
            "a worker branch is recoverable"
        );
        let job = rx.try_recv().expect("the retry job is routed");
        assert!(
            job.suppressed,
            "the retry keeps the caller's delivery choice"
        );
        crate::agent::message_router::unregister_agent(&branch);
        crate::jobs::delete_round_rows(&crate::session::store().conn, "quiet_handover")
            .await
            .expect("clean up this test's record");
    }

    /// A step of a chain the owner stopped is never resumed.
    #[tokio::test]
    #[serial_test::serial(drain)]
    async fn a_stopped_chain_step_is_never_resumed() {
        crate::util::test::init_management_test_stores().await;
        let branch = crate::address::AgentAddress::worker_branch("stopped".to_owned()).id();
        let workspace = crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME);
        let chain = crate::launch::Chain {
            id: "stopped_step".to_string(),
            task: "draft it".to_string(),
            user: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "gui".to_string(),
            workspace: workspace.clone(),
            inherited: None,
            current: crate::launch::Step {
                addressee: crate::tools::send::Addressee::WorkerBranch,
                place: None,
                branch: Some("stopped".to_string()),
                name: None,
                extract: None,
            },
            step: 1,
            next: Vec::new(),
            suppressed: false,
        };
        crate::session::store()
            .set_branch(&branch, None, Some("stopped"), None, None)
            .await
            .expect("the conversation records its branch");
        let mut job =
            crate::util::test::worker_launch_job("the step", &workspace, &branch, "stopped", None);
        job.custom_role.as_mut().unwrap().chain = Some(Box::new(chain.clone()));
        crate::agent::message_router::persist_pending(
            &job,
            crate::launch::record_id(&chain.id, chain.step),
        )
        .await
        .expect("the conversation's chain step envelope");
        let ctx = SessionContext {
            channel: "gui".to_string(),
            user_name: crate::users::ADMIN_USER_NAME.to_string(),
            workspace_name: workspace,
            role: Role::Worker.as_str().to_string(),
            custom_role: None,
            custom_identifier: Some("stopped".to_string()),
            reply_to: None,
            chain: Some(Box::new(chain.clone())),
            extract: None,
        };
        crate::tools::chain::stop(&chain.id)
            .await
            .expect("stop the chain");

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

        for excluded in ["manager_test_det", "analyze_test_det", "ticket_test_det"] {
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
        record_deterministic_failure("test_deterministic_no_tail", None);
        assert!(!DEAD_SESSION_TRACKER.unchanged_since_deterministic_failure(
            "test_deterministic_no_tail",
            ChatRole::User,
            ""
        ));
    }

    // Four tests share the process-global test DB, retry tracker and agent registry; each carries
    // the serial keys for the globals it touches.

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
        let worker = format!("dangling_worker_slot_{}", crate::generate_suffix());
        crate::jobs::spawn_job(
            conn,
            &job_id,
            "do the work",
            &ws.name,
            "e2e_user",
            "gui",
            crate::Role::Engineer,
            &[crate::jobs::NewAgent {
                agent_id: worker,
                kind: crate::jobs::AgentKind::Turn,
                idx: Some(0),
                task: "do the work".to_string(),
            }],
            &crate::jobs::SpawnChild::Analyze,
            crate::jobs::Dispatch {
                dispatcher: Some(agent_id),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        conn.execute(
            "UPDATE jobs SET kind = ?2 WHERE id = ?1",
            crate::db::params![job_id.clone(), crate::jobs::TURN_KIND],
        )
        .await
        .unwrap();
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

        let roster = crate::jobs::list_agents_for_job(conn, &job_id)
            .await
            .unwrap();
        assert_eq!(roster.len(), 1, "a worker round spawns one worker");
        crate::jobs::write_agent_outcome(
            conn,
            &job_id,
            &roster[0].agent_id,
            crate::outcome::Outcome::Done,
            Some("WORKER_RAW"),
        )
        .await
        .unwrap();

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
        for row in conn
            .query(
                "SELECT agent_id FROM agents WHERE job_id = ?1",
                crate::db::params![job_id.clone()],
            )
            .await
            .unwrap()
        {
            let a_id: String = row.get(0).unwrap();
            conn.execute(
                "DELETE FROM agents WHERE job_id = ?1 AND agent_id = ?2",
                crate::db::params![job_id.clone(), a_id],
            )
            .await
            .unwrap();
        }
        conn.execute(
            "DELETE FROM jobs WHERE id = ?1",
            crate::db::params![job_id.clone()],
        )
        .await
        .unwrap();
    }
}
