//! Dead-session recovery poller: periodically check all direct user-agent sessions for silent
//! failure and re-trigger the agent by routing a recovery job through the message router.
//!
//! Three states are treated as dead: an **unanswered user message** (user sent one, no agent
//! responded, none running); an **unfinished turn** whose last persisted message is a tool result
//! (the run was cut before its final reply — recovery re-runs from the history it already has); and
//! a **dangling tool-call frame**, persisted at emission time, whose calls have no results (the
//! recovery re-run's `complete_pending_tool_calls` step settles them deterministically before the
//! next LLM call).
//!
//! Recovery is checked once a minute for `STARTUP_WINDOW` after start — when a restart matters —
//! and every `POLL_INTERVAL` afterwards, since an agent lost under a running process is rare. A
//! candidate is recovered only once its last message is at least `STALE_GRACE_PERIOD` old, so an
//! interrupted turn resumes ~two minutes after it was cut.
//!
//! The poller skips `manager_*` (Manager has its own lifecycle) plus every prefix in
//! [`crate::address::TRANSIENT_AGENT_ID_PREFIXES`] — the union returned by
//! [`crate::address::non_user_facing_agent_id_prefixes`]; a custom role's continuable `role_*`
//! branch IS recovered. Only direct user-agent sessions (`{user}_{ws}_{role}`, or the deduped
//! `{user}_personal:{role}`) and custom roles' continuable branches are eligible.
//!
//! Retry safety: every recovery attempt counts toward the per-session retry cap regardless of
//! whether routing succeeded, because the consumer loop gives no success feedback — the agent runs
//! asynchronously, so routing success is not recovery success. A persistently failing agent hits
//! `MAX_RETRIES` after roughly six hours of adaptive backoff (first wait ~20 min, ~40 min per
//! subsequent attempt) and is given up; a session becoming healthy is detected on the next poll
//! cycle, when the last message is an assistant reply.
//!
//! Deterministic failures: a provider refusal ([`crate::retry::FailureClass::is_deterministic`] —
//! invalid request, content rejection, guardrail) fails the same way over the same bytes, so
//! restarting the agent on an unchanged history can only produce the same refusal. `run_agent`
//! records the signature of the history tail at failure time
//! ([`record_deterministic_failure`]); while the tail still matches, the poller skips the session
//! WITHOUT consuming retry budget — it is not a transient outage, so backoff and the cap are the
//! wrong instrument. Any new message changes the tail, drops the record, and makes the session a
//! candidate again; a session deleted outright has its record pruned on the next cycle.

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

/// Base backoff in minutes, doubled on each consecutive failure and capped at
/// `MAX_BACKOFF_MINUTES` — the effective minimum delay between attempts (the `or_insert` default
/// already starts doubled).
const BASE_BACKOFF_MINUTES: i64 = 10;

const MAX_BACKOFF_MINUTES: i64 = 40;

/// Grace period: only attempt recovery if the session's last candidate message (user message,
/// terminal tool frame, or dangling tool-call frame) is at least this old, so agents still spawning
/// or loading are not raced.
const STALE_GRACE_PERIOD: Duration = Duration::from_mins(2);

struct RetryState {
    attempt_count: u8,
    /// When the last recovery attempt was routed; `None` for an entry that only carries a
    /// deterministic-failure record, which has no attempt and so no backoff.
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

/// Per-session recovery bookkeeping, in memory only — a restart drops the tracker, which is
/// consistent with treating every session as fresh (the retry counter starts at zero).
///
/// An entry appears on the first attempt (`record_attempt`) or on a deterministic failure
/// (`record_deterministic_failure`), is removed by `cleanup()` when the session self-heals — the
/// cap counts *consecutive* failures per episode — and persists once `MAX_RETRIES` is exhausted, so
/// `should_retry` stays `false` for the rest of the daemon's life. The signature is a
/// [`std::collections::hash_map::DefaultHasher`] digest, so cross-process stability is irrelevant.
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

    /// Remove the tracking entry for a session that no longer needs recovery — called on the
    /// self-heal paths (a completed assistant reply, or a turn ended by the `sleep` tool), on
    /// stale-entry cleanup and on permanent abandon (missing session context, invalid role). The
    /// cap counts *consecutive* failures per episode, so a session that fails, recovers or is
    /// abandoned, then fails again gets a fresh budget. Safe for untracked sessions (no-op).
    fn cleanup(&self, agent_id: &str) {
        self.inner.lock().unwrap_poison().remove(agent_id);
    }

    /// Remember the history tail `agent_id` failed on, when the failure class was deterministic.
    /// A no-op for a missing tail (nothing to compare later, and a session that never recorded a
    /// message cannot be re-sent) and for a non-user-facing agent id: the poller never restarts
    /// those, so recording them would only grow the map with entries no reader consults.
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

    /// Whether a recorded deterministic failure already covers this exact history tail — the
    /// poller's skip rule. `false` when nothing was recorded (or the record was dropped): the
    /// session is a candidate again.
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

    /// Drop the record — the history changed, so the next attempt is a different request. An entry
    /// that holds nothing but the record goes with it.
    fn forget_deterministic_failure(&self, agent_id: &str) {
        let mut map = self.inner.lock().unwrap_poison();
        if let Some(state) = map.get_mut(agent_id) {
            state.deterministic_signature = None;
            if state.attempt_count == 0 {
                map.remove(agent_id);
            }
        }
    }

    /// Drop records whose session no longer exists — a session deleted outright never returns to
    /// drop its own. `live` is every eligible session this poll cycle; an entry that carries no
    /// record (a live session's retry budget, exhausted or not) is left alone.
    fn prune_deterministic_failures(&self, live: &HashSet<&str>) {
        self.inner.lock().unwrap_poison().retain(|agent_id, state| {
            state.deterministic_signature.is_none() || live.contains(agent_id.as_str())
        });
    }
}

static DEAD_SESSION_TRACKER: std::sync::LazyLock<DeadSessionTracker> =
    std::sync::LazyLock::new(DeadSessionTracker::new);

/// [`DeadSessionTracker::record_deterministic_failure`] for the agent runner, which holds no
/// tracker handle.
pub(crate) fn record_deterministic_failure(agent_id: &str, last: Option<&ChatMessage>) {
    DEAD_SESSION_TRACKER.record_deterministic_failure(agent_id, last);
}

/// The signature of one history message: its role and content. Deliberately not the whole
/// history — the tail is what a recovery re-sends last, and any appended message changes it.
fn history_signature(role: ChatRole, content: &str) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    // `Hash` for `str` writes the bytes plus a terminator, so role and content cannot run into each
    // other into the same digest.
    role.hash(&mut hasher);
    content.hash(&mut hasher);
    hasher.finish()
}

/// Whether the poller's SQL filter excludes this id: a workspace Manager, or any transient kind —
/// asked of the one addressing type. The SQL filter above is the case-insensitive `LIKE` match;
/// this is the same question of the exact spelling every stored id has.
fn is_non_user_facing(agent_id: &str) -> bool {
    crate::address::AgentAddress::parse(agent_id)
        .is_some_and(|address| address.is_non_user_facing())
}

/// Run the dead-session recovery poller loop: once a minute for the first `STARTUP_WINDOW`, then
/// every `POLL_INTERVAL`. The first cycle is a minute in, never immediate —
/// `spawn_background_tasks` starts this task before `init_message_pipeline`, so an immediate scan
/// could route a recovery into a half-built pipeline. Cooperative shutdown via
/// [`crate::shutdown::sleep_or_shutdown_or_drain`], single-failure isolation via `tracing::warn!`.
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
/// content): is it a dead-session recovery candidate?
///
/// Candidates: a `User` tail (the user sent a message and the agent never answered); a `Tool` tail
/// (a tool result was committed but the run was cut before the final reply — resuming is safe
/// because the codebase has no user-facing cancel path, so this cannot mean "cancelled"); and an
/// `Assistant` tail that is a dangling emission-time tool-call frame (`last_content` = the tail
/// row's raw content), whose non-empty calls mean unresolved — exactly what
/// `complete_pending_tool_calls` settles.
///
/// Healthy: an `Assistant` tail with any other content (the turn completed) and a `System` tail (no
/// in-flight turn). `last_content` is only consulted for the `Assistant` arm.
fn is_recovery_candidate(last_role: ChatRole, last_content: &str) -> bool {
    match last_role {
        ChatRole::User | ChatRole::Tool => true,
        ChatRole::Assistant => super::is_dangling_tool_call_frame(last_role, last_content),
        ChatRole::System => false,
    }
}

/// Check all sessions for dead direct user-agent sessions and route recovery jobs where needed.
async fn recover_dead_sessions() -> anyhow::Result<()> {
    let now = Utc::now();

    // SQL-side filtering keeps excluded sessions (manager_ and every transient prefix
    // prefix) from being loaded; the per-session `get_last_message_tail` reads below are
    // lightweight (indexed `ORDER BY id DESC LIMIT 1`) and run only for eligible sessions. A custom
    // role's continuable `role_` branch is deliberately not excluded, and a chain step is always
    // listed — a one-off role's `rolerun_` conversation is its step's whole durable record.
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
            // is complete — the agent already responded. Clean up the retry-tracking entry so a
            // future failure starts with a fresh budget (consecutive-failure-per-episode), and drop
            // any deterministic-failure record: the session self-healed.
            DEAD_SESSION_TRACKER.cleanup(agent_id);
            continue;
        }
        // A deterministic (refusal) failure over the SAME tail would be refused again byte for
        // byte, so skip it without touching the budget; any new message changes the tail, which is
        // a different request and worth one attempt (and drops the record below).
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
            // The agent ended its turn via the `sleep` tool: that tail is an intentional stop while
            // waiting for input, not a crash — never recover it. Unmarked tool tails (real
            // crash/drain cuts) keep recovering. The session has self-healed, so reset any stale
            // retry budget from an earlier episode.
            DEAD_SESSION_TRACKER.cleanup(agent_id);
            continue;
        }

        // A branch launch stopped before it produced anything must never be auto-restarted. It does
        // NOT consume retry budget: clean up any stale tracker entry and skip, and a later fresh
        // launch re-enables recovery by clearing the mark (see `Agent::work`).
        if session.launch_stopped {
            DEAD_SESSION_TRACKER.cleanup(agent_id);
            continue;
        }

        if !DEAD_SESSION_TRACKER.should_retry(agent_id) {
            // Either the session exhausted its retries (the entry persists
            // in the tracker permanently, blocking future attempts) or the
            // adaptive backoff hasn't elapsed yet (will be rechecked on the
            // next poll cycle).  Either way — silently skip.
            continue;
        }

        // Recover!
        //
        // Phase 1: retrieve session context and validate it.  Permanent
        // data issues (missing context, invalid role) are non-recoverable —
        // clean up the tracker entry and move on without consuming the
        // retry budget.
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

        // The freeze reaches every writer in the workspace: a paused workspace's recovery waits for
        // the unpause, which is what re-drives the work. The Manager's own triage is the one
        // exemption — its notice is what explains the pause.
        if role != Role::Manager && paused_workspace_blocks(&ctx).await {
            continue;
        }

        // Phase 2: route the recovery job (fire-and-forget mpsc send).
        // Failures in Phase 1 (missing context, invalid role) are NOT
        // counted — they are permanent data issues that will never
        // resolve with retries. A `false` return means the branch is
        // permanently un-recoverable (its custom-role record is gone): drop
        // the tracker entry rather than consuming retry budget on it.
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

/// The pause guard: a paused workspace is a strict freeze, so auto-resuming interrupted work the
/// owner explicitly paused must not happen (unpausing re-drives via the puller / the next user
/// prompt). Every writer in the workspace is covered — a ticket-less custom-role or worker branch
/// included — and the caller exempts only the Manager. A failed workspace lookup skips the cycle.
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
    // Execution-time invariant: pinned roles (Assistant) never
    // run outside the user's personal workspace, even on recovery. A pinned
    // role with an empty user has no personal identity — a permanent data
    // condition, like the other permanent-data refusals below: refuse the
    // retry for good.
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

    // Recovery retry: uses `RecoveryRetry` kind with empty content so the
    // agent runs against the EXISTING session history (which already contains
    // the user's original message).  No boilerplate message is injected, and
    // no emoji error feedback is sent on retry failures — the emoji fires
    // only once on the original failure.
    //
    // A handover the caller asked to have delivered nowhere keeps that choice across the retry, so
    // no restart path delivers what the caller refused. A read fault proves nothing about that
    // choice: the retry waits rather than risk delivering.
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
        // reply_target is not available from session metadata — the recovery response is persisted
        // to chat_history and broadcast via the GUI channel, but may not reach unregistered
        // chat users. An accepted limitation.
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

/// The launch a recovered branch continues, or why there is none.
enum RecoveredLaunch {
    /// The launch to route, `None` for a built-in role that needs none. Boxed because a launch
    /// carries a [`serde_json::Value`], whose own size is a dependency's to decide.
    Launch(Option<Box<crate::Launch>>),
    /// Nothing to run, ever: a deleted role or a conversation that lost its role name.
    Refuse,
    /// The store could not be read: count the attempt and let the backoff retry later.
    Retry,
}

/// Rebuild a recovered branch's launch from its conversation's record. A custom-role branch is
/// resumable only while its record still exists: the record owns the authorial prompt and the tool
/// subset, so a deleted role leaves nothing to run — and a chain step that cannot run ends its chain
/// loudly rather than leaving the caller waiting for an answer that never comes. A worker branch
/// carries no record: its branch name is enough.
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
                // The conversation that asked for this role's answer, so it returns there instead
                // of the owner's Assistant (an absent/NULL column leaves it `None`).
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
            // The conversation that asked for this branch's work, so its report returns there
            // instead of the admin's Assistant (an absent/NULL column leaves it `None`, as for
            // every existing session).
            reply_to: ctx.reply_to.clone().map(Box::new),
            chain: chain.cloned().map(Box::new),
            extract: ctx.extract.clone(),
        })));
    }
    RecoveredLaunch::Launch(None)
}

/// Whether a recovered conversation continues its chain step.
enum ChainStep {
    /// It resumes as this chain's step — `None` for a conversation that is no chain step at all.
    Resume(Option<Box<crate::launch::Chain>>),
    /// It must not run: the chain was stopped, or its record cannot be read.
    Retire,
}

/// Decide from the conversation's own chain record. A chain step resumes WITH its chain, so its
/// answer is handed on instead of reaching the owner — and the pointer on the conversation is the
/// step's whole durable record, which is what lets a role or worker-branch step survive a restart
/// whose boot replay reclaimed its queued envelope. A step the owner stopped must not run again,
/// and a record that cannot be read hands nothing on at all: the caller is told, and the
/// conversation retired.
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

/// Take one conversation out of its chain step for good: the deliberate-stop mark keeps automatic
/// recovery away from the dangling turn, and the pointer goes so a later launch there is an
/// ordinary branch again.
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

    /// A custom branch with no role record (or a session that never recorded one) has no prompt and
    /// no tool set: `attempt_recovery` abandons it rather than spending retry budget on a turn that
    /// could never run.
    #[tokio::test]
    async fn attempt_recovery_abandons_a_custom_branch_without_a_role_record() {
        crate::util::test::init_test_stores().await;
        let ctx = SessionContext {
            channel: "gui".to_string(),
            user_name: crate::users::ADMIN_USER_NAME.to_string(),
            workspace_name: crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME),
            role: crate::Role::Custom.as_str().to_string(),
            custom_role: None,
            custom_identifier: None,
            reply_to: None,
            chain: crate::launch::Stored::Ordinary,
            extract: None,
        };
        assert!(
            !attempt_recovery("role_test_launchless", &ctx, Role::Custom).await,
            "a custom session without a recorded role is permanently un-recoverable"
        );
        let deleted = SessionContext {
            custom_role: Some("ghost_role".to_string()),
            ..ctx
        };
        assert!(
            !attempt_recovery("role_test_ghost", &deleted, Role::Custom).await,
            "a branch whose custom role was deleted is permanently un-recoverable"
        );
    }

    /// A chain step whose custom role was deleted ends its chain loudly: the caller gets the one
    /// step-numbered failure instead of the chain going silent.
    #[tokio::test]
    #[serial_test::serial(drain)]
    async fn a_deleted_role_ends_its_chain_loudly() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("dead_chain_role")
                .to_string_lossy(),
            "dead_chain_role_ws",
        )
        .await;
        let chain = crate::launch::Chain {
            id: "deadrole".to_string(),
            task: "draft it".to_string(),
            user: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "gui".to_string(),
            workspace: ws.name.clone(),
            inherited: None,
            current: crate::launch::Step {
                addressee: crate::tools::send::Addressee::Role,
                place: None,
                branch: None,
                name: Some("ghost_role".to_string()),
                extract: None,
            },
            step: 1,
            next: Vec::new(),
            suppressed: false,
        };
        let ctx = SessionContext {
            channel: "gui".to_string(),
            user_name: crate::users::ADMIN_USER_NAME.to_string(),
            workspace_name: ws.name.clone(),
            role: Role::Custom.as_str().to_string(),
            custom_role: Some("ghost_role".to_string()),
            custom_identifier: None,
            reply_to: None,
            chain: crate::launch::Stored::Step(Box::new(chain.clone())),
            extract: None,
        };
        let admin =
            crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME.to_owned()).id();
        let mut admin_rx = crate::agent::message_router::register_agent(&admin);

        assert!(
            !attempt_recovery("role_test_ghost_chain", &ctx, Role::Custom).await,
            "the step cannot run"
        );

        let job = tokio::time::timeout(std::time::Duration::from_secs(2), admin_rx.recv())
            .await
            .expect("the chain's failure is delivered")
            .expect("the failure envelope");
        assert!(
            job.content
                .contains("Step 1 of 1 failed: the step's custom role no longer exists"),
            "{}",
            job.content
        );
        crate::agent::message_router::unregister_agent(&admin);
    }

    /// A one-off custom role's chain step resumes WITH its chain: the step has no round of its own,
    /// so its `rolerun_` conversation is its whole durable record, and a restart that resumed it as
    /// an ordinary delegation would deliver the intermediate answer to the owner.
    #[tokio::test]
    async fn a_one_off_role_step_resumes_with_its_chain() {
        crate::util::test::init_management_test_stores().await;
        crate::custom_role::create(
            "oneoff_editor",
            "you edit",
            &[],
            crate::custom_role::CustomRoleBehavior::OneOff,
        )
        .await
        .expect("create the step's role");
        let workspace = crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME);
        let chain = crate::launch::Chain {
            id: "oneoff_step".to_string(),
            task: "draft it".to_string(),
            user: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "gui".to_string(),
            workspace: workspace.clone(),
            inherited: None,
            current: crate::launch::Step {
                addressee: crate::tools::send::Addressee::Role,
                place: None,
                branch: None,
                name: Some("oneoff_editor".to_string()),
                extract: None,
            },
            step: 1,
            next: Vec::new(),
            suppressed: false,
        };
        let conversation = crate::address::AgentAddress::custom_role_run("oneoff_editor").id();
        let ctx = SessionContext {
            channel: "gui".to_string(),
            user_name: crate::users::ADMIN_USER_NAME.to_string(),
            workspace_name: workspace,
            role: Role::Custom.as_str().to_string(),
            custom_role: Some("oneoff_editor".to_string()),
            custom_identifier: None,
            reply_to: None,
            chain: crate::launch::Stored::Step(Box::new(chain.clone())),
            extract: None,
        };
        let mut rx = crate::agent::message_router::register_agent(&conversation);
        assert!(
            attempt_recovery(&conversation, &ctx, Role::Custom).await,
            "a one-off role's chain step is recoverable"
        );
        let job = rx.try_recv().expect("the retry job is routed");
        assert_eq!(job.kind, MessageKind::RecoveryRetry);
        let launch = job.custom_role.expect("the step's launch is rebuilt");
        assert_eq!(
            launch.chain.as_ref().map(|chain| chain.step),
            Some(1),
            "the resumed step carries its chain, so its answer is handed on"
        );
        assert_eq!(
            launch.agent_id, conversation,
            "and it continues in the conversation the step was mid-turn in"
        );
        crate::agent::message_router::unregister_agent(&conversation);
        crate::jobs::delete_chain_rows(&chain.id)
            .await
            .expect("clean up this test's chain");
    }

    /// A worker branch survives a restart: the poller rebuilds its launch from the recorded branch
    /// name — no role record needed — and re-routes the unfinished turn with the conversation that
    /// asked restored, so the report returns there instead of the admin's Assistant.
    #[tokio::test]
    async fn attempt_recovery_rebuilds_a_worker_branch_with_its_asker() {
        crate::util::test::init_management_test_stores().await;
        let branch = crate::address::AgentAddress::worker_branch("night".to_owned()).id();
        let asker_folder = crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME);
        let ctx = SessionContext {
            channel: "gui".to_string(),
            user_name: crate::users::ADMIN_USER_NAME.to_string(),
            workspace_name: asker_folder.clone(),
            role: Role::Worker.as_str().to_string(),
            custom_role: None,
            custom_identifier: Some("night".to_string()),
            reply_to: Some(crate::agent::message_router::Asker {
                launch: crate::Launch {
                    role: Role::Custom,
                    name: "briefer".to_string(),
                    identifier: Some("hourly".to_string()),
                    prompt: "you brief".to_string(),
                    tools: Vec::new(),
                    agent_id: crate::address::AgentAddress::custom_role("briefer", Some("hourly"))
                        .id(),
                    reply_to: None,
                    chain: None,
                    extract: None,
                },
                workspace: asker_folder,
            }),
            chain: crate::launch::Stored::Ordinary,
            extract: None,
        };
        let mut rx = crate::agent::message_router::register_agent(&branch);
        assert!(
            attempt_recovery(&branch, &ctx, Role::Worker).await,
            "a worker branch is recoverable"
        );
        let job = rx.try_recv().expect("the retry job is routed");
        assert_eq!(job.kind, MessageKind::RecoveryRetry);
        assert_eq!(job.role, Role::Worker);
        let launch = job
            .custom_role
            .expect("a worker branch's job carries its launch");
        assert_eq!(launch.role, Role::Worker);
        assert_eq!(launch.identifier.as_deref(), Some("night"));
        assert_eq!(
            launch
                .reply_to
                .as_ref()
                .map(|reply| reply.launch.name.as_str()),
            Some("briefer"),
            "the asking conversation is restored, so the report returns there"
        );
    }

    /// A handover the caller asked to have delivered nowhere keeps that choice across dead-session
    /// recovery: the retried turn delivers nothing either, so no restart path hands the caller a
    /// result it refused.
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

    /// A role or worker-branch step survives a restart on its conversation ALONE: the boot replay
    /// reclaims its queued envelope as already appended, so `session_metadata.chain` is the only
    /// record left — and it is enough for the poller to resume the step WITH its chain.
    #[tokio::test]
    async fn a_branch_step_survives_a_restart_on_its_conversation_alone() {
        crate::util::test::init_management_test_stores().await;
        let branch = crate::address::AgentAddress::worker_branch("editor".to_owned()).id();
        let workspace = crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME);
        let chain = crate::launch::Chain {
            id: "recovered".to_string(),
            task: "draft it".to_string(),
            user: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "gui".to_string(),
            workspace: workspace.clone(),
            inherited: None,
            current: crate::launch::Step {
                addressee: crate::tools::send::Addressee::WorkerBranch,
                place: None,
                branch: Some("editor".to_string()),
                name: None,
                extract: None,
            },
            step: 1,
            next: vec![crate::launch::Step {
                addressee: crate::tools::send::Addressee::Worker,
                place: None,
                branch: None,
                name: None,
                extract: None,
            }],
            suppressed: false,
        };
        // No `jobs` row and no queued envelope: the conversation is the step's whole record.
        crate::session::store()
            .set_branch(&branch, None, Some("editor"), None, Some(&chain), None)
            .await
            .expect("the conversation records the chain it is a step of");
        let ctx = SessionContext {
            channel: "gui".to_string(),
            user_name: crate::users::ADMIN_USER_NAME.to_string(),
            workspace_name: workspace,
            role: Role::Worker.as_str().to_string(),
            custom_role: None,
            custom_identifier: Some("editor".to_string()),
            reply_to: None,
            chain: crate::launch::Stored::Step(Box::new(chain.clone())),
            extract: None,
        };
        let mut rx = crate::agent::message_router::register_agent(&branch);
        assert!(
            attempt_recovery(&branch, &ctx, Role::Worker).await,
            "a chain step is recoverable — it continues from where it was"
        );
        let job = rx.try_recv().expect("the retry job is routed");
        let launch = job
            .custom_role
            .expect("a worker branch's job carries its launch");
        assert_eq!(
            launch.chain.as_ref().map(|chain| chain.step),
            Some(1),
            "the recovered turn carries its chain, so its answer is handed on"
        );
        crate::agent::message_router::unregister_agent(&branch);
        crate::jobs::delete_chain_rows(&chain.id)
            .await
            .expect("clean up this test's chain");
    }

    /// An ordinary send's schema survives a restart on its conversation: the recovered turn still
    /// knows what its answer was asked to look like and runs the transformation again (fail-open,
    /// so a replay can still forward the answer unchanged).
    #[tokio::test]
    async fn an_ordinary_send_recovers_with_its_schema() {
        crate::util::test::init_management_test_stores().await;
        let branch = crate::address::AgentAddress::worker_branch("shaped".to_owned()).id();
        let workspace = crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME);
        let extract = crate::extract::Extract::from_text(
            r#"{"type":"object","properties":{"summary":{"type":"string"}},"required":["summary"]}"#,
        )
        .expect("the schema is accepted");
        crate::session::store()
            .set_branch(&branch, None, Some("shaped"), None, None, Some(&extract))
            .await
            .expect("the conversation records the schema its answer must come back as");
        let ctx = SessionContext {
            channel: "gui".to_string(),
            user_name: crate::users::ADMIN_USER_NAME.to_string(),
            workspace_name: workspace,
            role: Role::Worker.as_str().to_string(),
            custom_role: None,
            custom_identifier: Some("shaped".to_string()),
            reply_to: None,
            chain: crate::launch::Stored::Ordinary,
            extract: Some(extract.clone()),
        };
        let mut rx = crate::agent::message_router::register_agent(&branch);
        assert!(
            attempt_recovery(&branch, &ctx, Role::Worker).await,
            "an ordinary branch turn is recoverable"
        );
        let job = rx.try_recv().expect("the retry job is routed");
        let launch = job
            .custom_role
            .expect("a worker branch's job carries its launch");
        assert_eq!(
            launch.extract.as_ref(),
            Some(&extract),
            "the recovered turn still knows the schema its answer must match"
        );
        crate::agent::message_router::unregister_agent(&branch);
    }

    /// A step of a chain the owner stopped is never resumed: the poller leaves the conversation
    /// alone instead of rebuilding an ordinary delegation whose answer would reach the owner.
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

    /// A step whose stored chain cannot be read is abandoned loudly: the caller is told the chain
    /// stopped, and the conversation is retired so nothing retries it.
    #[tokio::test]
    #[serial_test::serial(drain)]
    async fn an_unreadable_chain_step_is_abandoned_loudly() {
        crate::util::test::init_management_test_stores().await;
        let branch = crate::address::AgentAddress::worker_branch("corrupt".to_owned()).id();
        let workspace = crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME);
        crate::session::store()
            .set_branch(&branch, None, Some("corrupt"), None, None, None)
            .await
            .expect("the conversation exists");
        let ctx = SessionContext {
            channel: "gui".to_string(),
            user_name: crate::users::ADMIN_USER_NAME.to_string(),
            workspace_name: workspace,
            role: Role::Worker.as_str().to_string(),
            custom_role: None,
            custom_identifier: Some("corrupt".to_string()),
            reply_to: None,
            chain: crate::launch::Stored::Unreadable(None),
            extract: None,
        };
        let mut rx = crate::agent::message_router::register_agent(&branch);
        let admin =
            crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME.to_owned()).id();
        let mut admin_rx = crate::agent::message_router::register_agent(&admin);

        assert!(
            !attempt_recovery(&branch, &ctx, Role::Worker).await,
            "an unreadable chain step is abandoned"
        );
        assert!(rx.try_recv().is_err(), "nothing is routed into it");
        let job = admin_rx
            .try_recv()
            .expect("the caller is told the chain stopped");
        assert!(job.content.contains("could not be read"), "{}", job.content);
        assert!(
            crate::session::store().get_launch_stopped(&branch).await,
            "the abandoned conversation is never restarted"
        );
        crate::agent::message_router::unregister_agent(&branch);
        crate::agent::message_router::unregister_agent(&admin);
    }

    #[test]
    fn test_is_recovery_candidate_classification() {
        // User tail: user sent a message, agent never answered → candidate.
        assert!(is_recovery_candidate(ChatRole::User, ""));
        // Tool tail: committed tool frame without a following assistant reply
        // (turn cut by a drain/restart) → candidate — the recovery re-run
        // continues from the tool result already in the history.
        assert!(is_recovery_candidate(ChatRole::Tool, ""));
        // Assistant tail — only a dangling emission-time tool-call frame is a
        // candidate (interruption mid-tool-round); anything else is healthy.
        assert!(!is_recovery_candidate(
            ChatRole::Assistant,
            "plain assistant reply"
        ));
        assert!(!is_recovery_candidate(
            ChatRole::Assistant,
            r#"{"answer": 42}"#
        ));
        // Emission-time tool-call frame with calls (the real dangling tail
        // encoding) → candidate.
        let frame = crate::providers::reasoning::assistant_replay_payload(
            Some(""),
            &[crate::ToolCall {
                id: "call_frame".into(),
                name: "read".into(),
                arguments: serde_json::json!({"path": "a.txt"}),
            }],
            None,
        )
        .to_string();
        assert!(is_recovery_candidate(ChatRole::Assistant, &frame));
        // Hand-crafted EMPTY-calls frame → healthy (must not false-positive;
        // `assistant_replay_payload` with an empty slice omits the key
        // entirely, hence the hand-crafted JSON).
        assert!(!is_recovery_candidate(
            ChatRole::Assistant,
            r#"{"content":"","tool_calls":[]}"#
        ));
        assert!(!is_recovery_candidate(
            ChatRole::Assistant,
            "not json at all"
        ));
        assert!(!is_recovery_candidate(ChatRole::System, ""));
    }

    #[test]
    fn test_dead_session_tracker_exhaustion_is_permanent() {
        let tracker = DeadSessionTracker::new();
        let agent_id = "test_permanent_engineer";

        // First attempt is allowed for a brand-new session; immediately
        // after recording it, backoff blocks the retry.
        assert!(tracker.should_retry(agent_id));
        tracker.record_attempt(agent_id);
        assert!(!tracker.should_retry(agent_id));

        // Record the remaining attempts (simulating elapsed backoff).
        for _ in 2..=MAX_RETRIES {
            tracker.record_attempt(agent_id);
        }

        // Once the cap is reached, should_retry returns false permanently — the entry stays in the
        // map and no removal mechanism resets the counter (a previous one had a critical bug and
        // was deliberately removed).
        assert!(
            !tracker.should_retry(agent_id),
            "should be blocked after {MAX_RETRIES} attempts"
        );

        // Backdate the last attempt far past any possible backoff: the cap alone, not backoff
        // timing, must block further retries.
        if let Some(state) = tracker.inner.lock().unwrap_poison().get_mut(agent_id) {
            state.last_attempt_at = Some(Utc::now() - chrono::Duration::hours(24));
        }
        assert!(
            !tracker.should_retry(agent_id),
            "cap must block even after the backoff has long elapsed"
        );

        // The entry persists with the cap reached — distinguishing a cap-blocked session from one
        // merely waiting out its backoff.
        assert_eq!(
            tracker
                .inner
                .lock()
                .unwrap_poison()
                .get(agent_id)
                .map(|s| s.attempt_count),
            Some(MAX_RETRIES)
        );
    }

    /// The tracker's per-session budget at every entry point: a first attempt is allowed, recording
    /// it backs the retry off, cleanup forgets the session (allowing a fresh start on the same
    /// tracker), and a daemon restart begins from an empty tracker.
    #[test]
    fn dead_session_tracker_backoff_cleanup_and_restart_reset() {
        let tracker = DeadSessionTracker::new();
        let agent_id = "test_backoff_engineer";

        assert!(tracker.should_retry(agent_id));
        tracker.record_attempt(agent_id);

        assert!(!tracker.should_retry(agent_id));

        tracker.cleanup(agent_id);
        assert!(tracker.should_retry(agent_id));

        tracker.record_attempt(agent_id);
        let tracker2 = DeadSessionTracker::new();
        assert!(
            tracker2.should_retry(agent_id),
            "should be fresh after simulated restart"
        );
    }

    /// A deterministic (refusal) failure over the history tail the poller still sees is skipped
    /// without consuming retry budget — restarting would re-send the bytes the provider already
    /// refused. Any new message changes the tail, which makes the session a candidate again; a
    /// non-user-facing id and a missing tail record nothing at all.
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
        // Skipping consumes NO retry budget: only the signature is recorded, so a later real
        // recovery still starts with the full budget.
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

        // A new message (or a different role) is a different request: recovered as today.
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

        // The poller drops the record once it moves past it.
        DEAD_SESSION_TRACKER.forget_deterministic_failure(agent_id);
        assert!(!DEAD_SESSION_TRACKER.unchanged_since_deterministic_failure(
            agent_id,
            ChatRole::User,
            &tail.content
        ));

        // A non-user-facing id is never restarted by the poller, so recording it would only grow
        // the map with an entry no reader consults.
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
        // No tail at failure time: nothing to compare a later tail against.
        record_deterministic_failure("test_deterministic_no_tail", None);
        assert!(!DEAD_SESSION_TRACKER.unchanged_since_deterministic_failure(
            "test_deterministic_no_tail",
            ChatRole::User,
            ""
        ));
    }

    // Four tests share the process-global test DB, retry tracker and agent registry, and all
    // but `sleep_ended_session_is_not_recovered` also depend on the drain flag, so each carries
    // the serial_test keys for the globals it touches (`provider` for the fake provider,
    // `drain` for the shutdown drain flag).

    /// Seed a direct session whose tail is a dangling emission-time worker tool-call frame plus
    /// the caller-owned launched durable job, checkpointed as if a prior run completed the worker
    /// round; returns the `job_id`. Shared scaffolding for the e2e/live/paused recovery tests: it
    /// persists the frame and context, backdates `last_activity` past the grace period, drives the
    /// sync `send` worker dispatch under a drain (leaving the job `launched` with the call
    /// result-less), then checkpoints the roster outcome as the durable resume input.
    async fn seed_dangling_durable_session(agent_id: &str, ws: &crate::Workspace) -> String {
        let conn = &crate::session::store().conn;

        // Emission-time frame: the caller's session durably records the worker
        // call BEFORE the drain-cut execution leaves its result absent.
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

        // Backdate the session so the recovery grace period passes.
        let past = (chrono::Utc::now() - chrono::Duration::minutes(10)).to_rfc3339();
        conn.execute(
            "UPDATE session_metadata SET last_activity = ?1 WHERE agent_id = ?2",
            crate::db::params![past, agent_id],
        )
        .await
        .unwrap();

        // Drive the sync worker dispatch under the caller's task-local pin with
        // an active drain: it leaves the durable job launched (DrainCut).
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

        // The frame row is persisted, NO tool-result row, job launched caller-owned.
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

        // Simulate the durable checkpoint: the worker slot reconstructed as Done with its
        // outcome, so the resume is LLM-free.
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

    /// Full poller e2e: a dangling emission-time worker frame (drain-cut mid-tool-round) is
    /// classified as a recovery candidate, the recovery re-run routes a RecoveryRetry, the
    /// consumer's universal `complete_pending_tool_calls` resumes the durable job LLM-free, and
    /// only then does the recovery round call the model once — asserted to exactly one
    /// fingerprint.
    #[tokio::test]
    #[serial_test::serial(provider, drain)] // serializes the process-global fake provider (providers::PROVIDER) + shutdown drain flag
    // Joins the `provider` group (its serial key guards the global fake provider, `drain` the
    // shutdown drain flag) so two per-test runtimes never drive the shared global stores
    // concurrently.
    async fn recovery_resumes_dangling_durable_job_end_to_end() {
        let fake = std::sync::Arc::new(
            crate::util::test::FakeProvider::new()
                .ok("Recovery round: analysis resumed and complete."),
        );
        let _seam = crate::util::test::install_retry_seam_dyn(fake.clone());
        crate::util::test::init_management_test_stores().await;
        // The router's consumer-loop path (typing setup / unregistered delivery) needs the
        // channel registry; a default (empty) one is enough — no telegram channel exists
        // and the recovery response is persisted without a transport.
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

        // Poll until the resumed job is terminalized AND the session tail is
        // the recovery-round assistant reply.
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

        // Final: tool result sits right before the reply, carrying the original
        // call id and the checkpointed outcome; EXACTLY one model call (the
        // durable resume sub-phase was LLM-free); no pending envelope remains.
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
        assert_eq!(
            fake.request_fingerprints.lock().unwrap().len(),
            1,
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

    /// A live (registered) agent blocks recovery at the registry gate: the dangling durable job is
    /// NOT resumed and no attempt is recorded, so the session is still eligible on a later cycle.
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

        // The live agent blocked Condition 2 before Phase 2: no resume, no
        // attempt recorded.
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

        // Clean up the seeded dangling session + launched job so a LATER
        // `recover_dead_sessions` (e.g. the paused test, serialized after us
        // by the serial key) does not route a recovery for this leftover
        // candidate and consume the shared fake provider mid-flight.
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

    /// A paused workspace freezes dangling-frame resumption: the pause guard
    /// skips the session before routing (no budget consumed, no job resumed).
    #[tokio::test]
    #[serial_test::serial(provider, drain)] // serializes the process-global fake provider (providers::PROVIDER) + shutdown drain flag
    async fn paused_workspace_dangling_frame_is_not_recovered() {
        crate::util::test::init_management_test_stores().await;
        let ws = crate::util::test::create_test_workspace(
            "/tmp/dead_session_paused_ws",
            "dead_session_paused_ws",
        )
        .await;
        let agent_id = format!("e2e_user_{}_engineer", ws.name);
        let conn = &crate::session::store().conn;
        let job_id = seed_dangling_durable_session(&agent_id, &ws).await;

        // Pause the workspace — the strict freeze that must not be auto-resumed.
        conn.execute(
            "UPDATE workspaces SET paused = 1 WHERE name = ?1",
            crate::db::params![ws.name],
        )
        .await
        .unwrap();

        recover_dead_sessions().await.unwrap();

        // The pause guard skipped before Phase 2: no resume, no attempt recorded.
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
            "no recovery attempt recorded for a paused workspace"
        );
    }

    /// A sleep-ended session is excluded from recovery: the tool tail is an
    /// intentional turn end (the Assistant waiting for new input), so the
    /// poller must not re-invoke it or consume retry budget. Unmarked tool
    /// tails (real crash/drain cuts) keep recovering as before.
    #[tokio::test]
    #[serial_test::serial(provider)] // see recovery_resumes_dangling_durable_job_end_to_end
    async fn sleep_ended_session_is_not_recovered() {
        crate::util::test::init_test_stores().await;
        let ws = crate::util::test::create_test_workspace(
            "/tmp/dead_session_sleep_ws",
            "dead_session_sleep_ws",
        )
        .await;
        let agent_id = format!("e2e_user_{}_engineer", ws.name);
        let conn = &crate::session::store().conn;

        // Tool tail: a committed tool result is the last row — a recovery
        // candidate for unmarked sessions.
        crate::session::store()
            .append_messages(
                &agent_id,
                &[
                    crate::ChatMessage::user("hello"),
                    crate::ChatMessage::tool_result("call_sleep", "Zzz..."),
                ],
                false,
                BatchMetadata::context("gui", "e2e_user", ws.name.as_str(), "assistant"),
            )
            .await
            .unwrap();
        let past = (chrono::Utc::now() - chrono::Duration::minutes(10)).to_rfc3339();
        conn.execute(
            "UPDATE session_metadata SET last_activity = ?1 WHERE agent_id = ?2",
            crate::db::params![past, agent_id.as_str()],
        )
        .await
        .unwrap();
        crate::session::store()
            .set_sleep_ended(&agent_id, true)
            .await
            .unwrap();

        recover_dead_sessions().await.unwrap();

        // Condition 4 skipped the session BEFORE the retry-budget guard: no
        // attempt recorded, the flag survives the poll cycle.
        assert!(
            DEAD_SESSION_TRACKER.should_retry(&agent_id),
            "no recovery attempt recorded for a sleep-ended session"
        );
        assert!(
            crate::session::store().get_sleep_ended(&agent_id).await,
            "sleep-ended flag must survive the poll cycle"
        );

        // Clean up the seeded candidate so a LATER recover_dead_sessions
        // (serialized after us by the serial key) does not route a recovery
        // for this leftover session.
        conn.execute(
            "DELETE FROM sessions WHERE agent_id = ?1",
            crate::db::params![agent_id.as_str()],
        )
        .await
        .unwrap();
        conn.execute(
            "DELETE FROM session_metadata WHERE agent_id = ?1",
            crate::db::params![agent_id.as_str()],
        )
        .await
        .unwrap();
    }
}
