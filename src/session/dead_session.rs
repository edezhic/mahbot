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
}

impl RetryState {
    fn fresh() -> Self {
        Self {
            attempt_count: 0,
            last_attempt_at: None,
            backoff_minutes: BASE_BACKOFF_MINUTES,
            deterministic_signature: None,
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
async fn recover_dead_sessions() -> anyhow::Result<()> {
    let now = Utc::now();

    // SQL-side filtering keeps excluded sessions from being loaded. A chain step is always listed —
    // a one-off role's `rolerun_` conversation is its step's durable record.
    let sessions = crate::session::store()
        .list_sessions_with_metadata_excluding(
            &crate::address::non_user_facing_agent_id_prefixes().collect::<Vec<&str>>(),
        )
        .await?;

    for session in &sessions {
        let agent_id = &session.agent_id;

        let Some((last_role, tail_content)) = crate::session::store()
            .get_last_message_tail(agent_id)
            .await
        else {
            DEAD_SESSION_TRACKER.cleanup(agent_id);
            continue; // empty session — clean up any stale tracker entry
        };
        if !is_recovery_candidate(last_role, &tail_content) {
            // An assistant reply that is not a dangling frame, or a system message, means the turn
            // completed: clean up the retry entry and the failure record.
            DEAD_SESSION_TRACKER.cleanup(agent_id);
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

        let age = now - session.last_activity;
        let grace = chrono::Duration::from_std(STALE_GRACE_PERIOD)
            .expect("STALE_GRACE_PERIOD fits in chrono::Duration");
        if age < grace {
            // Too recent — give the agent time to start.
            continue;
        }

        if crate::session::store().get_sleep_ended(agent_id).await {
            // The agent ended its turn via `sleep`: an intentional stop while waiting for input,
            // not a crash — never recover it, and reset any stale retry budget.
            DEAD_SESSION_TRACKER.cleanup(agent_id);
            continue;
        }

        // A branch launch stopped before it produced anything must never be auto-restarted, and
        // does not consume budget: a later fresh launch clears the mark.
        if session.launch_stopped {
            DEAD_SESSION_TRACKER.cleanup(agent_id);
            continue;
        }

        if !DEAD_SESSION_TRACKER.should_retry(agent_id) {
            // Retries exhausted (the entry persists for good) or the backoff has not elapsed: skip
            // silently.
            continue;
        }

        // Recover: retrieve the session context and validate it. Permanent data issues (missing
        // context, invalid role) are non-recoverable — clean up and move on without consuming
        // budget.
        let Some(ctx) = crate::session::store().get_session_context(agent_id).await else {
            DEAD_SESSION_TRACKER.cleanup(agent_id);
            tracing::warn!(
                agent_id = %agent_id,
                "Dead session recovery: no context found \
                 (corrupted data) — skipping permanently"
            );
            continue;
        };

        let Ok(role) = ctx.role.parse::<Role>() else {
            DEAD_SESSION_TRACKER.cleanup(agent_id);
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
            DEAD_SESSION_TRACKER.cleanup(agent_id);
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
    match crate::workspace::get_by_name(&ctx.workspace_name).await {
        Ok(Some(ws)) if ws.paused => {
            tracing::debug!(
                workspace = %ctx.workspace_name,
                "Dead session recovery: workspace paused — skipping"
            );
            true
        }
        Ok(_) => false,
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

    let job = AgentJob {
        content: String::new(),
        workspace_name,
        user_name: ctx.user_name.clone(),
        channel: ctx.channel.clone(),
        kind: MessageKind::RecoveryRetry,
        role,
        // `reply_target` is not in session metadata: the recovery response is persisted to
        // chat_history and broadcast to the GUI, but may not reach unregistered chat users.
        reply_target: None,
        pending_job_id: None,
        pause_notice_id: None,
        originating_workspace: None,
        custom_role: launch,
        // A recovered worker branch's asker travels on its launch above (`Launch::reply_to`), read
        // by the report path; this field's remaining user is the Manager leg.
        reply_to_custom: None,
        urgent: false,
        // A recovered turn transforms its answer exactly as the interrupted one would have.
        extract: ctx.extract.clone(),
        suppressed,
    };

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
        // The branch name is the recorded identifier, or — when that write failed — the agent id's
        // own suffix, which is the same name.
        let branch = ctx.custom_identifier.clone().or_else(|| {
            crate::address::AgentAddress::parse(agent_id)
                .and_then(|address| address.branch_name().map(str::to_string))
        });
        return RecoveredLaunch::Launch(Some(Box::new(crate::Launch {
            role: Role::Worker,
            name: String::new(),
            identifier: branch,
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
    match &ctx.chain {
        crate::launch::Stored::Ordinary => ChainStep::Resume(None),
        crate::launch::Stored::Step(chain) if !crate::tools::chain::stopped(chain) => {
            ChainStep::Resume(Some(chain.clone()))
        }
        crate::launch::Stored::Step(_) => {
            retire_chain_step(agent_id).await;
            ChainStep::Retire
        }
        crate::launch::Stored::Unreadable(_) => {
            // The address itself is what could not be read, so the failure names the conversation's
            // own kind: a role when it has a role name, a worker branch otherwise.
            let step = match ctx.custom_role.as_deref() {
                Some(name) => crate::launch::Step {
                    addressee: crate::tools::send::Addressee::Role,
                    place: None,
                    branch: ctx.custom_identifier.clone(),
                    name: Some(name.to_string()),
                    extract: None,
                },
                None => crate::launch::Step {
                    branch: ctx.custom_identifier.clone(),
                    ..crate::launch::Step::worker()
                },
            };
            crate::tools::chain::abandon_unreadable(&ctx.chain, &step, &ctx.workspace_name, None)
                .await;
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

#[cfg(test)]
mod tests {
    use super::super::BatchMetadata;
    use super::*;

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
            chain: crate::launch::Stored::Ordinary,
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
            .set_branch(&branch, None, Some("stopped"), None, Some(&chain), None)
            .await
            .expect("the conversation records the chain it is a step of");
        let ctx = SessionContext {
            channel: "gui".to_string(),
            user_name: crate::users::ADMIN_USER_NAME.to_string(),
            workspace_name: workspace,
            role: Role::Worker.as_str().to_string(),
            custom_role: None,
            custom_identifier: Some("stopped".to_string()),
            reply_to: None,
            chain: crate::launch::Stored::Step(Box::new(chain.clone())),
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

        let _drain = crate::util::test::DrainGuard::begin();
        let res = crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some(agent_id.to_string()), async {
                crate::tools::SyncDurableCore::Worker
                    .run_sync_dispatch(ws, "do the work", crate::Role::Engineer)
                    .await
            })
            .await;
        crate::shutdown::drain_clear();
        let err = res.expect_err("drain must cut the sync worker dispatch");
        assert!(
            err.downcast_ref::<crate::tools::CallSuspended>().is_some(),
            "CallSuspended carrier expected: {err:#}"
        );

        let jobs = conn
            .query(
                &format!(
                    "SELECT id, status, caller_agent_id FROM jobs WHERE caller_agent_id = ?1 AND \
                     kind = '{}'",
                    crate::jobs::IMPLEMENT_KIND
                ),
                crate::db::params![agent_id],
            )
            .await
            .unwrap();
        assert_eq!(jobs.len(), 1, "one launched worker job");
        assert_eq!(jobs[0].get::<String>(1).unwrap(), "launched");
        assert_eq!(
            jobs[0].get::<String>(2).unwrap(),
            agent_id,
            "job is caller-owned by the session pin"
        );
        let job_id = jobs[0].get::<String>(0).unwrap();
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

    /// Full poller e2e: a dangling worker frame is classified as a candidate, the re-run routes a
    /// RecoveryRetry, `complete_pending_tool_calls` resumes the job LLM-free, and only then does
    /// the round call the model — exactly once.
    #[tokio::test]
    #[serial_test::serial(provider, drain)] // serializes the process-global fake provider (providers::PROVIDER) + shutdown drain flag
    async fn recovery_resumes_dangling_durable_job_end_to_end() {
        // The shared management store is reset by other tests; hold it for the whole recovery so
        // the poller is never starved of the rows this test seeded.
        let _store = crate::util::test::STORE_LOCK.lock().await;
        let fake = std::sync::Arc::new(
            crate::util::test::FakeProvider::new()
                .ok("Recovery round: analysis resumed and complete."),
        );
        let _seam = crate::util::test::install_retry_seam_dyn(fake.clone());
        crate::util::test::init_management_test_stores().await;
        let _ = crate::channels::CHANNEL_REGISTRY.set(crate::channels::ChannelRegistry::default());
        let ws = crate::util::test::create_test_workspace(
            "/tmp/dead_session_e2e_ws",
            "dead_session_e2e_ws",
        )
        .await;
        let agent_id = format!("e2e_user_{}_engineer", ws.name);
        let conn = &crate::session::store().conn;
        let job_id = seed_dangling_durable_session(&agent_id, &ws).await;

        // Recover: classify the dangling-frame session, route a RecoveryRetry.
        recover_dead_sessions().await.unwrap();

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        loop {
            let jobs = conn
                .query(
                    "SELECT id FROM jobs WHERE id = ?1",
                    crate::db::params![job_id.clone()],
                )
                .await
                .unwrap();
            let tail = crate::session::store()
                .get_last_message_tail(&agent_id)
                .await;
            let tail_role = tail.as_ref().map(|(role, _)| *role);
            let tail_has_reply = tail
                .as_ref()
                .is_some_and(|(_, content)| content.contains("Recovery round"));
            if jobs.is_empty() && tail_role == Some(crate::ChatRole::Assistant) && tail_has_reply {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "recovery did not complete within 60s: jobs={jobs:?} \
                 tail_role={tail_role:?} tail_has_reply={tail_has_reply}",
            );
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }

        let last2 = conn
            .query(
                "SELECT role, content FROM sessions WHERE agent_id = ?1 ORDER BY id DESC LIMIT 2",
                crate::db::params![agent_id.as_str()],
            )
            .await
            .unwrap();
        assert_eq!(last2.len(), 2, "tail has tool-result + reply: {last2:?}");
        let reply_row = &last2[0];
        let tool_row = &last2[1];
        assert_eq!(tool_row.get::<String>(0).unwrap(), "tool");
        let payload: crate::ToolResultPayload =
            serde_json::from_str(&tool_row.get::<String>(1).unwrap()).unwrap();
        assert_eq!(payload.tool_call_id, "call_worker_e2e");
        assert!(
            payload.content.contains("WORKER_RAW"),
            "checkpointed outcome recorded: {}",
            payload.content
        );
        assert!(
            reply_row
                .get::<String>(1)
                .unwrap()
                .contains("Recovery round"),
            "recovery round reply persisted"
        );
        // The durable resume sub-phase is LLM-free and the recovery round calls the model once. The
        // fake is the process's, so the count is taken over the requests carrying THIS round's
        // checkpoint: a task another test leaked into the runtime is not this round's call.
        let ours = fake
            .request_messages
            .lock()
            .unwrap()
            .iter()
            .filter(|messages| messages.contains("WORKER_RAW"))
            .count();
        assert_eq!(
            ours, 1,
            "durable resume sub-phase was LLM-free; the recovery round called the model once"
        );
        let pending_jobs = conn
            .query(
                "SELECT id FROM pending_jobs WHERE id = ?1",
                crate::db::params![job_id.clone()],
            )
            .await
            .unwrap();
        assert!(pending_jobs.is_empty(), "no envelope pending after resume");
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
            None,
            None,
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
