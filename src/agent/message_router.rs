//! Agent-ID-based message router: every agent instance gets its own
//! [`mpsc::UnboundedSender`] in a global [`HashMap`] keyed by unique agent ID, so
//! jobs reach their consumer directly and no agent ever blocks another.
//!
//! Producers are user chat, ticket transitions, sub-agent results, boot-time replay
//! and dead-session recovery; the router stays agnostic to the job's origin.
//! [`AgentJob`] carries the [`Role`] so the router never parses agent IDs.

use futures_util::FutureExt;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, LazyLock, Mutex, OnceLock, RwLock};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::{debug, error, info, warn};

use crate::agent::registry::ParentKey;
use crate::channels::{
    Channel, ChannelMessage, RefusedMarker, SendFailure, SendMessage,
    broadcast_and_persist_agent_response, spawn_scoped_typing_task, stop_typing,
};
use crate::db;
use crate::outcome::Outcome;
use crate::users::UserRecord;
use crate::util::UnwrapPoison;
use crate::{ChatEvent, Role};

/// Emoji sent when an agent finishes with no response (LLM error, retry exhaustion,
/// context overflow) — never when cancelled or shutting down. Language-agnostic.
const AGENT_FAILURE_EMOJI: &str = "🤖⚠️🔄";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MessageKind {
    /// User-typed message (chat or inline-button callback); for Manager the
    /// ticket_chronicle timeline drains before the agent runs, for no other role.
    UserMessage,
    /// Ticket transition notification; only enqueued for the Manager role.
    TicketNotify,
    /// An async AnalyzeTool sub-agent's result, injected back into the caller's session;
    /// a round its caller cancels produces none.
    AnalyzeToolResult,
    /// An async single-run worker dispatch's result (`send` `worker`), injected back into
    /// the caller's session; also the kind a worker branch reports under.
    ImplementResult,
    /// An async deep analysis run's result (`analyze` at `deep` depth) — one envelope per run.
    ResearchResult,
    /// Ticket comment added mid-work: through the agent's inbox, never a consumer loop.
    TicketComment,
    /// Dead-session recovery retry: routes without appending a user message, and suppresses
    /// the emoji, which fires once on the original failure.
    RecoveryRetry,
    /// An assistant's message into a workspace Manager's session (`<assistant-message>`
    /// envelope), durable so the Manager's chronicle/CDC drain applies. Not
    /// `UserMessage`: the failure-emoji gate must structurally exclude it.
    AgentMessage,
    /// Durable auto-delivery of a Manager's answer into the admin's Assistant
    /// (`<manager-message>`): the job's workspace is the admin's personal one, while
    /// `originating_workspace` and the envelope's `workspace` attribute name the source,
    /// keeping its file references authorized. The serde alias keeps pre-unification
    /// `ManagerReply` rows replayable at boot.
    #[serde(alias = "ManagerReply")]
    ManagerNotify,
    /// A custom-role branch's answer or failure, routed into the asking conversation
    /// (`<custom-role-message>`): the admin's Assistant when that branch was the asker,
    /// else the asking custom role's branch. Durable through `stamp_and_route`; not
    /// `UserMessage`, so the failure-emoji gate excludes it.
    CustomRoleNotify,
    /// A one-way handover from the owner's Assistant into a guest's own Assistant
    /// (`<owner-assistant-message>`): the job runs AS that guest in their personal
    /// workspace and answers into the guest's channels, nothing returns to the sender.
    /// `originating_workspace` stays unset, so the guest's workspace is the only root its
    /// RELATIVE media markers resolve in.
    GuestMessage,
    /// A guest's capability report into the owner's Assistant (`<guest-report>`): the job
    /// runs AS the owner, in the owner's personal workspace, and the answer reaches the
    /// owner's own channels — that is the guest raising a gap with the owner. Not
    /// `UserMessage`: the report is not the owner's message, and the failure-emoji gate must
    /// structurally exclude it, so a guest can never make the owner's phone flash a failure.
    GuestReport,
}

/// A field this build does not know makes the envelope unreadable rather than silently dropped, so
/// a job that carried a schema never comes back as an ordinary one returning prose.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentJob {
    pub content: String,
    pub workspace_name: String,
    /// Sender identity — used for per-user response delivery.
    pub user_name: String,
    pub channel: String,
    pub kind: MessageKind,
    /// The agent's [`Role`], embedded so the router never parses agent IDs.
    pub role: Role,
    /// Original reply target (e.g. a chat id), used by
    /// [`deliver_unregistered_user_response`] when the users DB has no record.
    pub reply_target: Option<String>,
    /// Durable pending_jobs row id. The consumer deletes the row only after `run_agent`
    /// returns — the at-least-once delivery boundary.
    #[serde(default)]
    pub pending_job_id: Option<String>,
    /// The `pause_notices` row this job delivers (see [`crate::pipeline::notice`]). Such a
    /// delivery is confirmed only by a turn that ran to completion, so a failed turn leaves the
    /// row for the delivery loop to retry; every other job carries `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pause_notice_id: Option<String>,
    /// For relayed jobs, the workspace the relayed content originated in, so its media
    /// markers resolve and deliver from where they were produced.
    #[serde(default)]
    pub originating_workspace: Option<String>,
    /// The branch launch this job runs ([`Role::Custom`] or [`Role::Worker`]);
    /// `#[serde(default)]` keeps persisted envelopes decodable at boot replay.
    #[serde(default)]
    pub custom_role: Option<crate::Launch>,
    /// The conversation a forwarded reply must return to when the caller was a custom
    /// role (see [`route_manager_reply_to_custom`]); a worker branch carries its asker on
    /// the launch instead ([`crate::Launch::reply_to`]) — one carrier per fact.
    #[serde(default)]
    pub reply_to_custom: Option<Asker>,
    /// The user marked the message urgent: it must not wait behind the running turn.
    /// Only a surface a user types into sets it ([`route_user_message`]).
    #[serde(default)]
    pub urgent: bool,
    /// The schema this job's answer must come back as, when its caller asked for one
    /// ([`crate::extract`]). A branch carries it on its launch instead ([`crate::Launch::extract`]);
    /// the manager leg, which has no launch, carries it here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extract: Option<crate::extract::Extract>,
    /// The caller asked that this work's result be delivered nowhere: no notice, no turn, no
    /// failure. Only the command line's `send` sets it, and the answer stays readable by the id
    /// the dispatch printed. `#[serde(default)]` keeps a persisted envelope deliverable.
    #[serde(default)]
    pub suppressed: bool,
}

/// The conversation that asked for a forwarded reply — the asking branch's launch and
/// the folder its turn ran in, so an answer returns there instead of the admin's
/// Assistant. Carried by `crate::Launch::reply_to` and `AgentJob::reply_to_custom`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Asker {
    /// The asking branch's launch, so the reply re-enters that conversation.
    pub launch: crate::Launch,
    pub workspace: String,
}

impl AgentJob {
    /// The chain this job is a step of, when it is one — carried by the branch launch.
    #[must_use]
    pub(crate) fn chain(&self) -> Option<&crate::launch::Chain> {
        self.custom_role
            .as_ref()
            .and_then(|launch| launch.chain.as_deref())
    }

    /// The schema this job's answer must come back as, when it asked for one — on the branch
    /// launch when there is one, else on the job itself (the manager leg).
    #[must_use]
    pub(crate) fn answer_extract(&self) -> Option<&crate::extract::Extract> {
        self.custom_role
            .as_ref()
            .and_then(|launch| launch.extract.as_ref())
            .or(self.extract.as_ref())
    }
}

static ROUTER: OnceLock<RwLock<HashMap<String, Consumer>>> = OnceLock::new();

/// How long an announced urgent message has to reach the queue before the turn cut for
/// it answers what it already has: generous, because its attachments are still being
/// understood while the turn holds; bounded, so a hand-over that never arrives cannot
/// stall the queue.
const URGENT_ARRIVAL_SECS: u64 = 600;

struct Consumer {
    jobs: mpsc::UnboundedSender<AgentJob>,
    urgent: Arc<UrgentArrivals>,
}

/// Urgent messages announced for one agent and not yet handed to its queue, with the
/// token that ends each wait: the consumer cuts its running turn and holds the next.
#[derive(Default)]
struct UrgentArrivals {
    announced: std::sync::Mutex<Vec<(tokio::time::Instant, CancellationToken)>>,
    changed: tokio::sync::Notify,
}

impl UrgentArrivals {
    /// An urgent message for this agent is on its way: cut the running turn and wait.
    fn announce(&self) -> UrgentAnnouncement {
        let token = CancellationToken::new();
        self.announced
            .lock()
            .unwrap_poison()
            .push((tokio::time::Instant::now(), token.clone()));
        // `notify_waiters`, not `notify_one`: only a consumer that is watching — one with
        // a turn running — is cut.
        self.changed.notify_waiters();
        UrgentAnnouncement(token)
    }

    /// The announcements outstanding now — what a turn cut at this instant waits for.
    /// Taking them means one is never waited for twice.
    fn take(&self) -> Vec<(tokio::time::Instant, CancellationToken)> {
        std::mem::take(&mut *self.announced.lock().unwrap_poison())
    }
}

/// An urgent message announced for an agent, owned by the task staging it: dropping
/// it ends the wait it started — after the hand-over, or because that task died.
#[must_use]
pub struct UrgentAnnouncement(CancellationToken);

impl Drop for UrgentAnnouncement {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

/// Initialise the global router table once the Tokio runtime is active; consumers are
/// spawned lazily on first [`route`].
pub fn init_global() -> anyhow::Result<()> {
    ROUTER
        .set(RwLock::new(HashMap::new()))
        .map_err(|_| anyhow::anyhow!("ROUTER already initialised"))?;
    Ok(())
}

/// Cut the turn `agent_id` runs right now because a user's urgent message is on its way:
/// the cut lands before anything about that message is understood (see
/// [`route_user_message`]). `None` when the agent has no consumer at all.
#[must_use]
pub fn announce_urgent(agent_id: &str) -> Option<UrgentAnnouncement> {
    let table = ROUTER.get()?.read().unwrap_poison();
    table
        .get(agent_id)
        .map(|consumer| consumer.urgent.announce())
}

/// Route a job to the consumer for `agent_id`. Fast path: a read lock, a lookup and a
/// send. Slow path (agent not yet registered): write lock, new channel, spawn a
/// [`consumer_loop`], store the sender, forward the job — double-checked against races.
pub fn route(agent_id: &str, job: AgentJob) {
    // A chain step's group is visible from the moment the step is enqueued — while it waits in
    // another conversation's queue, and for one replayed at boot — not only once it starts.
    if let Some(chain) = job.chain() {
        crate::tools::chain::keep_visible(chain);
    }
    {
        let map = ROUTER
            .get()
            .expect("ROUTER not initialised — call init_global() first");
        let guard = map.read().unwrap_poison();
        if let Some(consumer) = guard.get(agent_id) {
            if consumer.jobs.send(job).is_err() {
                error!(agent_id = %agent_id, "Router: consumer dropped — failed to route job");
            }
            return;
        }
    }

    let map = ROUTER
        .get()
        .expect("ROUTER not initialised — call init_global() first");
    let mut guard = map.write().unwrap_poison();

    // Double-check: another task may have registered the agent meanwhile.
    if let Some(consumer) = guard.get(agent_id) {
        if consumer.jobs.send(job).is_err() {
            error!(agent_id = %agent_id, "Router: consumer dropped (double-check) — failed to route job");
        }
        return;
    }

    let (tx, rx) = mpsc::unbounded_channel::<AgentJob>();
    let urgent = Arc::new(UrgentArrivals::default());
    let urgent_for_consumer = Arc::clone(&urgent);
    let agent_id_for_consumer = agent_id.to_string();
    let agent_id_for_cleanup = agent_id_for_consumer.clone();

    tokio::spawn(async move {
        // catch_unwind so a panic does not leave a dead sender in the router table and
        // lose this agent ID's messages for good.
        #[expect(clippy::large_futures)] // one consumer per agent, spawned once
        let result = std::panic::AssertUnwindSafe(consumer_loop(
            agent_id_for_consumer,
            rx,
            urgent_for_consumer,
        ))
        .catch_unwind()
        .await;

        // Always clean up the router entry — runs on both normal exit and panic.
        if let Some(map) = ROUTER.get() {
            let mut guard = map.write().unwrap_poison();
            guard.remove(&agent_id_for_cleanup);
        }

        if let Err(panic) = result {
            error!(
                agent_id = %agent_id_for_cleanup,
                "Consumer loop panicked — entry removed from router table",
            );
            error!(agent_id = %agent_id_for_cleanup, panic = %crate::util::panic_message(&*panic), "Consumer loop panic message");
        } else {
            debug!(
                agent_id = %agent_id_for_cleanup,
                "Consumer loop exited — removed from router table",
            );
        }
    });

    if tx.send(job).is_err() {
        error!(agent_id = %agent_id, "Router: brand-new consumer dropped immediately — failed to route job");
    }

    guard.insert(agent_id.to_string(), Consumer { jobs: tx, urgent });
}

/// The `MessageKind::UserMessage` envelope every owner-side producer builds; fields such a
/// message never carries stay at their defaults, `urgent` included.
fn user_message_job(
    content: String,
    workspace_name: String,
    user_name: String,
    channel: String,
    role: Role,
    reply_target: Option<String>,
) -> AgentJob {
    AgentJob {
        content,
        workspace_name,
        user_name,
        channel,
        kind: MessageKind::UserMessage,
        role,
        reply_target,
        pending_job_id: None,
        pause_notice_id: None,
        originating_workspace: None,
        custom_role: None,
        reply_to_custom: None,
        urgent: false,
        extract: None,
        suppressed: false,
    }
}

/// The agent ID [`route_user_message`] computes, for a caller that must reach the agent
/// before the message does ([`announce_urgent`]).
#[must_use]
pub fn user_message_agent_id(user_name: &str, role: Role, workspace_name: &str) -> String {
    // The same normalization `route_user_message` applies, so the two can never
    // name different agents for one message.
    let user_name = crate::session::normalize_user_name(user_name, "route_user_message");
    crate::address::AgentAddress::routed(user_name, role.as_str(), workspace_name).id()
}

/// Route a user message to the agent for `role` in a workspace, resolving the agent ID
/// exactly as [`user_message_agent_id`] does; broadcast, persistence and enrichment stay
/// at the call sites. `urgent` (see `crate::util::take_urgent`) cuts the running turn
/// and brings everything already waiting with it instead of queueing behind it.
///
/// At-least-once: Manager-bound messages are persisted to `pending_jobs` BEFORE routing,
/// so a crash between the two replays the row at boot (dedup prevents a double append);
/// non-Manager ones are covered only by the dead-session poller. During the graceful
/// drain the message is persisted but NOT routed — boot replay reclaims the row.
pub async fn route_user_message(
    content: String,
    workspace_name: String,
    user_name: String,
    channel: String,
    role: Role,
    reply_target: Option<String>,
    urgent: bool,
) {
    // Invariant: the routed user identity is never empty — an admin account is always
    // seeded. Normalized once here so the agent ID key and the delivery payload always
    // name the same person, never a bare "_ws_role" key.
    let user_name =
        crate::session::normalize_user_name(&user_name, "route_user_message").to_string();
    let agent_id =
        crate::address::AgentAddress::routed(&user_name, role.as_str(), &workspace_name).id();

    let mut job = user_message_job(
        content,
        workspace_name,
        user_name,
        channel,
        role,
        reply_target,
    );
    job.urgent = urgent;

    if job.role == Role::Manager {
        stamp_and_route(job, &agent_id, "manager message").await;
        return;
    }
    route(&agent_id, job);
}

// Persist `job` to `pending_jobs` under `id` and stamp that id onto it — the at-least-once
// boundary. A chain step passes its deterministic id, so a hand-off replayed after it committed
// finds the same row; every other envelope gets a fresh one. An `Err` is a failed write, not a
// dropped message.
async fn persist_and_stamp(job: &mut AgentJob, id: String) -> anyhow::Result<()> {
    persist_pending(job, id.clone()).await?;
    job.pending_job_id = Some(id);
    Ok(())
}

// Who answers for a durable handover: what a failed `pending_jobs` write means is
// the PRODUCER's choice, never the message's.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum AnsweredFor {
    // Nobody is told about this handover's failure — an agent, whose own turn is durable
    // already, or a background sweep: the failed write is logged and the envelope routed.
    Nobody,
    /// The producer's caller is told: the failure is returned with NOTHING routed, since a
    /// caller that is answered and gone the moment the producer returns — the command line, a
    /// tool result — must never hear of a delivery that was not made durable.
    Caller,
}

// Hand one durable envelope over under `answered_for`'s contract — the ONE handover body:
// persist to `pending_jobs`, then route unless a drain began after the write (the row is
// left to boot replay; the drain must not be raced with a live route). Only a
// [`Caller`](AnsweredFor::Caller) handover returns `Err`; any other failure is
// logged and routed best-effort — the price of never dropping a failed write.
//
// Returns the id the acknowledgement prints, when this handover opened a record — the command
// line's own, never an agent's, a chain step's or the one-way `guest` address's.
pub(crate) async fn hand_over(
    mut job: AgentJob,
    target: &str,
    producer: &str,
    answered_for: AnsweredFor,
) -> anyhow::Result<Option<String>> {
    // A chain step's record id is deterministic, so the step's row is the one its own id names —
    // `chain::hand_on` checks that row before dispatching, and a replay can never start the step
    // twice.
    let id = job.chain().map_or_else(crate::generate_id, |chain| {
        crate::launch::record_id(&chain.id, chain.step)
    });
    let persisted = match persist_and_stamp(&mut job, id.clone()).await {
        Ok(()) => true,
        Err(e) => {
            if answered_for == AnsweredFor::Caller {
                warn!(
                    error = %e,
                    producer,
                    "the handover could not be made durable — refused",
                );
                return Err(e.context("the handover could not be made durable"));
            }
            warn!(
                error = %e,
                producer,
                "Failed to persist the handover — routing best-effort (at-most-once)",
            );
            false
        }
    };
    // The command line's own handover opens the record its id answers — the dispatch row itself:
    // a `turn` job plus the roster row naming the conversation that will hold its answer. Written
    // after the durable row exists, so a handover that could not be made durable records nothing,
    // and before the work leaves, so a completion that arrives first cannot be missed. A chain's
    // record is the chain's own id, opened where the chain starts, and the one-way `guest` address
    // answers nothing, so neither opens one.
    let opened = persisted
        && crate::agent::tool_command_line()
        && job.chain().is_none()
        && job.kind != MessageKind::GuestMessage;
    if opened && let Err(e) = crate::jobs::open_handover_record(&id, &job, target).await {
        // The handover must not fail for its record: the acknowledgement still returns the id,
        // and the status reports `unknown`.
        warn!(id, error = %e, "Failed to open a command-line send's record row");
    }
    // Computed once: the id is the acknowledgement's, whichever way this handover ends.
    let acknowledged = opened.then_some(id);
    if crate::shutdown::aborting() && persisted {
        return Ok(acknowledged);
    }
    route(target, job);
    Ok(acknowledged)
}

/// [`hand_over`] under [`AnsweredFor::Nobody`]: a failed write is logged and the envelope
/// routed best-effort rather than dropped.
pub(crate) async fn stamp_and_route(job: AgentJob, target: &str, producer: &str) {
    let _ = hand_over(job, target, producer, AnsweredFor::Nobody).await;
}

/// Build the `<assistant-message>` envelope job addressed to the workspace
/// Manager (`MessageKind::AgentMessage`, durable).
fn agent_message_job(
    content: String,
    workspace_name: String,
    user_name: &str,
    asker: Option<Asker>,
    extract: Option<crate::extract::Extract>,
) -> AgentJob {
    let user_name =
        crate::session::normalize_user_name(user_name, "route_agent_message_to_manager")
            .to_string();
    AgentJob {
        content,
        workspace_name,
        user_name,
        channel: "gui".to_string(),
        kind: MessageKind::AgentMessage,
        role: Role::Manager,
        reply_target: None,
        pending_job_id: None,
        pause_notice_id: None,
        originating_workspace: None,
        custom_role: None,
        reply_to_custom: asker,
        urgent: false,
        extract,
        suppressed: false,
    }
}

/// Route an assistant agent's message into the workspace Manager's session
/// ([`MessageKind::AgentMessage`]). A custom role's `asker` carries the asking branch,
/// answered through [`route_manager_reply_to_custom`]; a non-custom caller's answer
/// auto-delivers via [`route_manager_notify`]. `suppressed` is the command line's delivery choice,
/// carried onto the job so the answer it produces reaches no conversation.
#[expect(clippy::too_many_arguments)] // one positional argument per fact
pub(crate) async fn route_agent_message_to_manager(
    content: String,
    workspace_name: String,
    user_name: String,
    target: &str,
    asker: Option<Asker>,
    extract: Option<crate::extract::Extract>,
    answered_for: AnsweredFor,
    suppressed: bool,
) -> anyhow::Result<Option<String>> {
    let mut job = agent_message_job(content, workspace_name, &user_name, asker, extract);
    job.suppressed = suppressed;
    hand_over(job, target, "agent message", answered_for).await
}

/// Hand one message from the owner's Assistant to a guest's own Assistant
/// ([`MessageKind::GuestMessage`], durable) — one-way, nothing addressed back to the
/// sender. The job runs AS the guest, so pinning and delivery give it the guest's own
/// toolset, conversation and channels; `tools::send` wrapped the text already.
pub(crate) async fn route_guest_message(
    content: String,
    guest_name: &str,
    target: &str,
    answered_for: AnsweredFor,
) -> anyhow::Result<()> {
    let job = AgentJob {
        content,
        workspace_name: crate::users::personal_workspace_name(guest_name),
        user_name: guest_name.to_string(),
        // History-attribution tag only: the answer is broadcast to all of the
        // guest's channel bindings, so no single transport is claimed here.
        channel: "gui".to_string(),
        kind: MessageKind::GuestMessage,
        role: Role::Assistant,
        reply_target: None,
        pending_job_id: None,
        pause_notice_id: None,
        // No root of the sender's rides along: relative markers in the guest's
        // answer resolve in the guest's own workspace.
        originating_workspace: None,
        custom_role: None,
        reply_to_custom: None,
        urgent: false,
        extract: None,
        suppressed: false,
    };
    hand_over(job, target, "guest message", answered_for)
        .await
        .map(|_| ())
}

/// Hand one message from the COMMAND LINE to the owner's own assistant as an ordinary
/// incoming message — broadcast to the GUI, persisted to `chat_history`, mirrored to his
/// other bound channels — attributed to [`crate::cli::CHANNEL`], never in the message itself, so
/// a shell-sent message can be told from a typed (`gui`) or spoken (`voice`) one. The
/// durable handover comes FIRST and the history copy second, the opposite of the other
/// producers: the conversation must not show a message the caller was told did not get
/// through. `Err` (no owner, or a failed write) REFUSES the handover.
pub(crate) async fn deliver_command_line_message(
    content: String,
    target: &str,
) -> anyhow::Result<Option<String>> {
    // The owner the CALL carries, never a second copy of the constant: the command line
    // scopes the identity it acts with ([`crate::cli::instance`]). Checked rather than
    // defaulted — an empty identity would address a `personal:` workspace that does not exist.
    let user_name = crate::agent::tool_user_name();
    anyhow::ensure!(
        !user_name.is_empty(),
        "No user identity available — a message the command line sends must name the owner it \
         comes from."
    );
    let workspace = crate::users::personal_workspace_name(&user_name);

    let job = user_message_job(
        content.clone(),
        workspace.clone(),
        user_name.clone(),
        crate::cli::CHANNEL.to_string(),
        Role::Assistant,
        None,
    );
    let id = hand_over(job, target, "command-line message", AnsweredFor::Caller).await?;

    let mut message = ChannelMessage::new(user_name, crate::cli::CHANNEL, content.clone());
    message.workspace = workspace;
    crate::channels::broadcast_and_persist_incoming_message(&message, &content, &content).await;

    Ok(id)
}

// Persist an envelope to `pending_jobs`, addressed by its own identity (no dispatching session
// recorded a target here). Used by every durable producer.
pub(crate) async fn persist_pending(job: &AgentJob, id: String) -> anyhow::Result<()> {
    let now = db::now();
    crate::session::store()
        .conn
        .execute(
            crate::jobs::PENDING_JOB_INSERT_SQL,
            crate::jobs::pending_job_params(&id, job, None, &now)?,
        )
        .await?;
    Ok(())
}

/// Deliver a durable notice into an Assistant session: persist to `pending_jobs` BEFORE
/// routing (a crash after persisting replays it at boot), then route. `agent_id` is the
/// resolved session key — automation delivery passes the stored id, since re-deriving it would
/// double-escape colliding user names. An `Err` is a failed persistence.
pub(crate) async fn deliver_assistant_notice(
    agent_id: &str,
    user_name: &str,
    content: String,
) -> anyhow::Result<()> {
    let mut job = assistant_notice_job(content, user_name);
    let durable = persist_and_stamp(&mut job, crate::generate_id()).await;
    route(agent_id, job);
    durable
}

// The envelope a notice addressed to an Assistant carries; both delivery paths
// build it here so the fields match an incoming message's.
fn assistant_notice_job(content: String, user_name: &str) -> AgentJob {
    user_message_job(
        content,
        // The user's own personal workspace — the Assistant is pinned there.
        crate::users::personal_workspace_name(user_name),
        user_name.to_string(),
        // History-attribution tag only — the reply is broadcast to all of the
        // user's channel bindings, so no single transport is claimed here.
        "gui".to_string(),
        Role::Assistant,
        None,
    )
}

/// Post a notice into an Assistant's ordinary queue with no `pending_jobs` row — the
/// at-most-once sibling of [`deliver_assistant_notice`], for a producer that owns its own
/// bookkeeping: settle the record after this returns if a repeat is affordable, else before.
pub(crate) fn post_assistant_notice(agent_id: &str, user_name: &str, content: String) {
    route(agent_id, assistant_notice_job(content, user_name));
}

/// Hand a guest's capability report to the OWNER's Assistant ([`MessageKind::GuestReport`],
/// durable): the job runs as the owner in his personal workspace, so it holds his toolset and
/// its answer reaches his own channels — the guest raising a gap with him, nothing back to the
/// guest. `content` is already framed and escaped by [`crate::guest_report`].
///
/// [`AnsweredFor::Caller`]: the guest's tool result is answered and gone the moment this
/// returns, so a report that could not be written down is refused with NOTHING routed rather
/// than handed over at-most-once.
pub(crate) async fn deliver_guest_report(content: String) -> anyhow::Result<()> {
    let job = admin_assistant_job(content, MessageKind::GuestReport, None);
    let target = crate::jobs::envelope_target(&job);
    hand_over(job, &target, "guest report", AnsweredFor::Caller)
        .await
        .map(|_| ())
}

/// Register an agent without a consumer loop and hand back the receiver (`llm_loop` drains
/// it with `try_recv()`); the stored sender lets [`try_route`] deliver mid-work messages.
/// Pair it with [`unregister_agent`] — `run_agent`'s exit guard calls it on every path.
pub fn register_agent(agent_id: &str) -> mpsc::UnboundedReceiver<AgentJob> {
    let (tx, rx) = mpsc::unbounded_channel::<AgentJob>();
    let map = ROUTER
        .get()
        .expect("ROUTER not initialised — call init_global() first");
    let mut guard = map.write().unwrap_poison();
    guard.insert(
        agent_id.to_string(),
        Consumer {
            jobs: tx,
            urgent: Arc::new(UrgentArrivals::default()),
        },
    );
    rx
}

/// Unregister an agent from the router table: [`try_route`] then returns `false` for
/// it. Safe when the agent was never registered.
pub fn unregister_agent(agent_id: &str) {
    let Some(map) = ROUTER.get() else { return };
    let mut guard = map.write().unwrap_poison();
    guard.remove(agent_id);
}
/// Try to route a job to a previously registered agent: `true` when delivered, `false`
/// when not (the caller may then persist the job for the next dispatch). Never spawns a
/// consumer — the fast path for mid-work delivery.
pub fn try_route(agent_id: &str, job: AgentJob) -> bool {
    let Some(map) = ROUTER.get() else {
        return false;
    };
    let guard = map.read().unwrap_poison();
    guard
        .get(agent_id)
        .is_some_and(|consumer| consumer.jobs.send(job).is_ok())
}

// The turn a queue forms: everything already waiting up to and including the first urgent
// message, answered together with the urgent one last — else the one job at the front.
// Everything behind that urgent message, a second urgent included, is the next turn's.
fn take_turn_batch(waiting: &mut std::collections::VecDeque<AgentJob>) -> Vec<AgentJob> {
    match waiting.iter().position(|job| job.urgent) {
        Some(at) => waiting.drain(..=at).collect(),
        None => waiting.drain(..1).collect(),
    }
}

/// Split a validated batch by its delivery choice: what this turn answers, and what waits for a
/// turn of its own. One turn answers its whole batch with one answer, so a suppressed handover must
/// never ride a turn that exists for another reason — a batch that mixes the two choices is
/// answered in two turns. The turn's own choice is the last item's, the urgent message it exists
/// for.
fn split_by_delivery(queued: Vec<AgentJob>, turn: bool) -> (Vec<AgentJob>, Vec<AgentJob>) {
    queued.into_iter().partition(|item| item.suppressed == turn)
}

// Hold the turn about to start for the urgent messages announced before it: their cut was
// taken at staging, so they are still on their way and must be answered last, with everything
// already waiting. The wait ends when the message is handed over or its staging task is gone,
// and is bounded from the announcement; a shutdown or drain ends it at once. `false` means the
// consumer must stop.
async fn hold_for_urgent(
    waiting: &mut std::collections::VecDeque<AgentJob>,
    urgent: &UrgentArrivals,
    rx: &mut mpsc::UnboundedReceiver<AgentJob>,
    shutdown: &CancellationToken,
    agent_id: &str,
    hold: std::time::Duration,
) -> bool {
    // Only what was announced before this turn started is waited for: a later
    // announcement either lands in this turn's queue or cuts the turn after the wait.
    let awaiting = urgent.take();
    let Some(deadline) = awaiting
        .iter()
        .map(|(announced, _)| *announced + hold)
        .min()
    else {
        return true;
    };
    loop {
        let settled = async {
            for (_, token) in &awaiting {
                token.cancelled().await;
            }
        };
        let pulled = tokio::select! {
            pulled = tokio::time::timeout_at(deadline, rx.recv()) => pulled,
            () = settled => break,
            () = shutdown.cancelled() => return false,
            () = crate::shutdown::drain_wait() => return false,
        };
        match pulled {
            Ok(Some(job)) => {
                waiting.push_back(job);
                // A queue that never empties must not postpone the turn past the
                // window: the deadline is checked here because `timeout_at` polls
                // the receive first and a steady stream would never reach it.
                if tokio::time::Instant::now() >= deadline {
                    break;
                }
            }
            // The queue closed: the caller's next receive sees it.
            Ok(None) => return true,
            Err(_) => {
                // A message that settled as the window ran out was handed over
                // after all — only one that is still awaited never arrived.
                if awaiting.iter().any(|(_, token)| !token.is_cancelled()) {
                    warn!(
                        agent_id = %agent_id,
                        "Message router: announced urgent message never arrived — answering what is queued",
                    );
                }
                break;
            }
        }
    }
    // The message that ended the wait was handed to the queue before its
    // announcement dropped, so take what is already here with it.
    while let Ok(job) = rx.try_recv() {
        waiting.push_back(job);
    }
    true
}

/// The consumer task for one agent: one turn at a time in queue order, an urgent message
/// cutting the running turn and answered by the next one (see [`AgentJob::urgent`]). The
/// wrapper in [`route`] removes the router entry on exit and on panic.
#[expect(clippy::too_many_lines)]
async fn consumer_loop(
    agent_id: String,
    mut rx: mpsc::UnboundedReceiver<AgentJob>,
    urgent: Arc<UrgentArrivals>,
) {
    let shutdown = crate::shutdown::shutdown_token();
    let urgent_hold = std::time::Duration::from_secs(URGENT_ARRIVAL_SECS);
    // Jobs that reached this queue while a turn was running: the next turn's
    // items, in queue order.
    let mut waiting: std::collections::VecDeque<AgentJob> = std::collections::VecDeque::new();

    loop {
        if shutdown.is_cancelled() {
            info!(agent_id = %agent_id, "Message router: shutting down — queue drained");
            break;
        }
        // Shutdown/drain: stop pulling after the current job. The job already
        // pulled in the previous iteration completes its round.
        if crate::shutdown::aborting() {
            info!(agent_id = %agent_id, "Message router: draining — no new jobs pulled");
            break;
        }

        if waiting.is_empty() {
            let job = tokio::select! {
                job = rx.recv() => match job {
                    Some(job) => job,
                    None => break,
                },
                () = shutdown.cancelled() => {
                    info!(agent_id = %agent_id, "Message router: shutting down (global shutdown)");
                    break;
                }
            };
            waiting.push_back(job);
        }
        // Everything else the queue already holds is gathered now, so an urgent message
        // among them starts ONE turn with them instead of interrupting a turn already begun.
        while let Ok(job) = rx.try_recv() {
            waiting.push_back(job);
        }
        // An announced urgent message is still being staged: wait for the message itself
        // and answer it last. A shutdown or drain ends this loop here, as the guards would.
        if !hold_for_urgent(
            &mut waiting,
            &urgent,
            &mut rx,
            &shutdown,
            agent_id.as_str(),
            urgent_hold,
        )
        .await
            || crate::shutdown::aborting()
        {
            info!(agent_id = %agent_id, "Message router: draining — no new jobs pulled");
            break;
        }
        // The batch ends with the first urgent message it holds — taken last, after
        // everything already waiting; what is behind it is a later arrival with its own turn.
        let batch = take_turn_batch(&mut waiting);

        // Execution-time normalization every job of the batch goes through (role, the
        // pinned-role rule, the custom-role guard); a refused job is confirmed and dropped,
        // so it cannot take the rest of the batch with it.
        let mut validated: Vec<AgentJob> = Vec::with_capacity(batch.len());
        for mut item in batch {
            // TicketComment jobs NEVER reach the consumer loop — `try_route()` delivers them
            // to agents draining in `llm_loop`. One arriving here means a misuse of `route()`.
            if item.kind == MessageKind::TicketComment {
                warn!(
                    agent_id = %agent_id,
                    "Consumer loop received TicketComment — was try_route() used instead of route()? Discarding",
                );
                confirm_pending_delivery(&item).await;
                continue;
            }

            // A launch and the role are one fact: derive the role from the launch FIRST, so
            // a job built without the derivation cannot smuggle a launch past the guards.
            item.role = item.role.for_launch(item.custom_role.as_ref());

            // Execution-time invariant: pinned roles (Assistant) never run outside the user's
            // personal workspace, whatever the producer stored; empty-user envelopes are refused.
            let Some(pinned_ws) = crate::users::enforce_personal_pinning(
                item.role,
                &item.workspace_name,
                &item.user_name,
            ) else {
                error!(
                    agent_id = %agent_id,
                    role = %item.role.as_str(),
                    workspace = %item.workspace_name,
                    "Message router: pinned role with empty user — refusing to run unpinned, skipping job"
                );
                crate::jobs::settle_dropped(
                    item.pending_job_id.as_deref(),
                    "the handover names no user it could run as",
                )
                .await;
                confirm_pending_delivery(&item).await;
                continue;
            };
            item.workspace_name = pinned_ws;

            // A custom-role job is meaningless without its launch, and a branch whose record
            // was since deleted must never resume with a definition that no longer exists (a
            // round it dispatched may still complete after the delete). Both are refused in
            // this one funnel, the durable row reclaimed so boot replay cannot resurrect them.
            if item.role == Role::Custom {
                let refusal = match item.custom_role.as_ref() {
                    None => Some("the job carries no custom-role launch"),
                    Some(launch) => match crate::custom_role::get(&launch.name).await {
                        Ok(Some(_)) => None,
                        Ok(None) => Some("the custom role no longer exists"),
                        Err(e) => {
                            // A transient read failure is not a verdict about the role:
                            // run the turn and let the error surface where it needs the store.
                            warn!(
                                agent_id = %agent_id,
                                role = %launch.name,
                                error = %e,
                                "Message router: custom role lookup failed — running the turn anyway",
                            );
                            None
                        }
                    },
                };
                if let Some(refusal) = refusal {
                    warn!(
                        agent_id = %agent_id,
                        reason = %refusal,
                        "Message router: refusing a custom-role job",
                    );
                    // A chain step that cannot run stops its chain — never a silent drop. The
                    // chain's failure IS the delivery, and `chain::fail` drops the chain's rows,
                    // this job's pending envelope included.
                    if let Some(chain) = item.chain() {
                        crate::tools::chain::fail(chain, refusal).await;
                        continue;
                    }
                    crate::jobs::settle_dropped(item.pending_job_id.as_deref(), refusal).await;
                    confirm_pending_delivery(&item).await;
                    continue;
                }
            }
            // The owner may have stopped the chain while this step waited in this conversation's
            // queue: a stopped step does not run its turn.
            if item.chain().is_some_and(crate::tools::chain::stopped) {
                confirm_pending_delivery(&item).await;
                continue;
            }
            validated.push(item);
        }
        // The turn's identity — surface, user, channel, reply target — is the last item's:
        // the urgent message is what the turn answers, the items before it its messages.
        let Some(job) = validated.pop() else {
            continue;
        };
        // One turn answers its whole batch with one answer, and a suppressed handover must never
        // ride a turn that exists for another reason. So a batch that mixes the two delivery
        // choices is answered in two turns: this one takes the items whose choice matches the
        // turn's own (the last item's — the urgent message the turn exists for), and the others go
        // back to the front of the queue, in order, for a turn of their own.
        let (queued, deferred) = split_by_delivery(validated, job.suppressed);
        for item in deferred.into_iter().rev() {
            waiting.push_front(item);
        }
        let suppressed = job.suppressed;

        debug!(
            agent_id = %agent_id,
            workspace = %job.workspace_name,
            user = %job.user_name,
            kind = ?job.kind,
            messages = queued.len() + 1,
            "Message router: processing job",
        );

        let ws = match crate::users::resolve_workspace(&job.workspace_name).await {
            Ok(Some(ws)) => ws,
            Ok(None) => {
                error!(
                    agent_id = %agent_id,
                    workspace = %job.workspace_name,
                    "Message router: workspace not found — skipping job",
                );
                for item in queued.iter().chain(std::iter::once(&job)) {
                    report_unrunnable_branch(item).await;
                    crate::jobs::settle_dropped(
                        item.pending_job_id.as_deref(),
                        "the handover's workspace no longer exists",
                    )
                    .await;
                }
                continue;
            }
            Err(e) => {
                error!(
                    agent_id = %agent_id,
                    workspace = %job.workspace_name,
                    error = %e,
                    "Message router: failed to look up workspace — skipping job",
                );
                continue;
            }
        };

        // The job's own workspace, plus the one relayed content originated in when it differs:
        // relative `[IMAGE:]`/`[AUDIO:]`/`[VIDEO:]` targets resolve against them and `[FILE:]`
        // is confined to them. A failed lookup only narrows the roots.
        let mut file_roots = vec![std::path::PathBuf::from(&ws.path)];
        if let Some(origin) = job.originating_workspace.as_deref()
            && origin != job.workspace_name
        {
            match crate::users::resolve_workspace(origin).await {
                Ok(Some(origin_ws)) => file_roots.push(std::path::PathBuf::from(&origin_ws.path)),
                Ok(None) => debug!(
                    workspace = %origin,
                    "Message router: originating workspace not found — marker roots narrowed",
                ),
                Err(e) => debug!(
                    workspace = %origin,
                    error = %e,
                    "Message router: originating workspace lookup failed — marker roots narrowed",
                ),
            }
        }

        let role = job.role;

        // Non-Manager roles deliver to the triggering user. Manager, Custom and Worker branch
        // answers relay to the admin's Assistant (or the asking branch) through their envelopes.
        let users: Vec<UserRecord> = if matches!(role, Role::Manager | Role::Custom | Role::Worker)
        {
            Vec::new()
        } else {
            match resolve_single_user(&job.user_name).await {
                Some(user) => vec![user],
                None => Vec::new(),
            }
        };

        let typing_tasks = setup_typing(&users).await;
        broadcast_typing(&users, &job.workspace_name, true);

        // Each item the turn answers becomes its own message, in queue order; the
        // job that ended the batch (the urgent one) is last.
        let message = match (role, job.kind) {
            (Role::Manager, MessageKind::UserMessage | MessageKind::AgentMessage) => {
                // Flush the CDC drainer so a transition committed moments ago is materialized
                // before the manager reads it (delayed, not lost, if skipped).
                if let Err(e) =
                    crate::db::cdc::drain_once(&crate::pipeline::board::store().conn).await
                {
                    tracing::warn!(error = %e, "CDC flush before Manager user message failed");
                }
                let drained = crate::pipeline::chronicle::drain(&job.workspace_name).await;
                if drained.is_empty() {
                    job.content.clone()
                } else {
                    format!("{drained}\n{content}", content = job.content)
                }
            }
            _ => job.content.clone(),
        };
        let mut messages: Vec<String> = queued.iter().map(|item| item.content.clone()).collect();
        messages.push(message);

        // The admin gets the Assistant's widened toolset and role prompt; everyone else runs the
        // guest Assistant. The turn reads the account's admin flag from the store itself.
        // The Running Agents grouping: a branch launch is one conversation keyed by its own
        // agent id, labelled with its role and branch; everything else is a plain turn.
        let work = match (&job.custom_role, job.chain()) {
            // Every step of one chain is one group, labelled by the chain's original task.
            (_, Some(chain)) => crate::work_unit::WorkUnit::Chain {
                id: chain.id.clone(),
                label: chain.task.clone(),
            },
            (Some(launch), None) => crate::work_unit::WorkUnit::Launch {
                id: launch.agent_id.clone(),
                label: crate::launch::display_label(
                    launch.role,
                    &launch.name,
                    launch.identifier.as_deref(),
                ),
            },
            (None, None) => crate::work_unit::WorkUnit::Turn,
        };
        // The turn answers every message of the batch. Two things cut it: an announcement
        // (taken at staging, so it never waits for that message's own attachments) and an
        // urgent job handed straight to the queue — neither while stopping or draining. What
        // reaches the queue meanwhile is the next turn's, so the urgent one is answered last.
        let message_refs: Vec<&str> = messages.iter().map(String::as_str).collect();
        let mut queue_open = true;
        // The turn's own calls group under the same key its agents are registered with.
        let answer_parent = work.parent();
        let mut turn = std::pin::pin!(crate::agent::run_agent(
            agent_id.clone(),
            role,
            &ws,
            work,
            &message_refs,
            job.user_name.clone(),
            job.channel.clone(),
            None,
            false,
            None,
            job.custom_role.clone().map(crate::agent::RunAs::Launch),
        ));
        // `interrupt` is a no-op when the run has already concluded or has not registered
        // itself yet; that message is then answered by the next turn as usual.
        let (mut agent, response) = loop {
            tokio::select! {
                done = &mut turn => break done,
                pulled = rx.recv(), if queue_open => match pulled {
                    Some(next) => {
                        let urgent_job = next.urgent;
                        waiting.push_back(next);
                        if urgent_job && !crate::shutdown::aborting() {
                            crate::agent::registry::AGENT_REGISTRY.interrupt(&agent_id);
                        }
                    }
                    None => queue_open = false,
                },
                () = urgent.changed.notified(), if !crate::shutdown::aborting() => {
                    crate::agent::registry::AGENT_REGISTRY.interrupt(&agent_id);
                },
            }
        };

        for (cancel, handle) in typing_tasks {
            cancel.cancel();
            stop_typing(handle).await;
        }
        broadcast_typing(&users, &job.workspace_name, false);

        // A chain step's answer goes on to the next step, or comes back as the chain's final
        // answer. A turn that produced no answer at all is a failure inside a chain — a failed
        // turn, one cut short, or one that ended in a sleep — and the reason is the agent's own,
        // never a generic sentence. A deliberate stop or a cancel delivers nothing, and a step a
        // workspace freeze cut short ends its chain quietly: stopped, not failed.
        if let Some(chain) = job.chain() {
            if agent.is_paused_frozen() {
                crate::tools::chain::stop_quietly(chain).await;
            } else if !agent.cut_short() {
                let reason = agent.failure_reason("the step ended without an answer");
                crate::tools::chain::settle(chain, Some(&agent_id), response.as_deref(), &reason)
                    .await;
            }
            // A drain keeps the step's record for the next boot, exactly as a worker step's row
            // is kept: the chain must not die with neither an advance nor a failure.
            if !crate::shutdown::aborting() {
                confirm_pending_delivery(&job).await;
                confirm_turn_delivery(&queued).await;
            }
            agent.maybe_summarize_after_delivery().await;
            continue;
        }

        let Some(response) = response else {
            // A workspace freeze stops the turn without failing it: the pending envelope and its
            // record stay, exactly as a drain leaves them — nothing is reported as a failure. The
            // owner is told the message is kept, and resuming the workspace answers it
            // (`set_paused` replays the envelopes it kept, including one whose message already
            // landed) — no restart, and no waiting for the recovery poller.
            if agent.is_paused_frozen() {
                if job.kind == MessageKind::UserMessage {
                    deliver_unregistered_user_response(
                        crate::prompt::load_prompt("paused_turn.md").trim(),
                        &job,
                        &role,
                        &file_roots,
                    )
                    .await;
                }
                continue;
            }
            // The record is the same truth as the ticket history: a handover that produced no
            // answer must not read as running. A deliberate stop — a cancel or a drain — ends the
            // record without delivering a failure notice. A handover still queued when a drain
            // stops the consumer never reaches this arm — its record stays `running` and the boot
            // replay completes it.
            let reason = agent.failure_reason("the turn ended without an answer");
            fail_turn_outcomes(&agent, &job, &queued, &reason).await;
            // A custom role's failure produces no answer: deliver the durable failure notice to
            // the admin's Assistant — never the emoji, never anything to the owner. A worker
            // branch's failure goes into the asking conversation, guarded the same way. A caller
            // that asked for no delivery is told nothing here either: its record carries the
            // failure, and that is the whole of what it asked to receive.
            if !suppressed {
                if role == Role::Custom {
                    if !agent.cut_short() {
                        let name = job
                            .custom_role
                            .as_ref()
                            .map(|c| c.name.as_str())
                            .unwrap_or_default();
                        let identifier = job
                            .custom_role
                            .as_ref()
                            .and_then(|c| c.identifier.as_deref());
                        let asker = asker_of(&job).await;
                        route_custom_role_message(
                            crate::prompt::load_prompt("custom_role_failure.md").trim(),
                            name,
                            &job.workspace_name,
                            identifier,
                            asker.as_ref(),
                        )
                        .await;
                    }
                } else if let Some(launch) = worker_branch_launch(&job) {
                    if !agent.cut_short() {
                        route_worker_branch_message(
                            crate::prompt::load_prompt("worker_failure.md").trim(),
                            launch,
                            &ws.path,
                        )
                        .await;
                    }
                }
                // The emoji only for a UserMessage job whose agent truly failed; internal kinds get
                // no feedback. A deliberate stop — a cancel, a drain or a workspace pause — emits
                // nothing.
                else if job.kind == MessageKind::UserMessage && !agent.cut_short() {
                    deliver_unregistered_user_response(
                        AGENT_FAILURE_EMOJI,
                        &job,
                        &role,
                        &file_roots,
                    )
                    .await;
                }
            }
            confirm_pending_delivery(&job).await;
            confirm_turn_delivery(&queued).await;
            continue;
        };

        // A turn that delivers nothing: a sleep ended it deliberately, or an urgent message
        // cut it — the phrase is in the session, the chat and every bound channel get nothing
        // (no empty bubble, no emoji). The at-least-once pending-jobs boundary is still
        // confirmed.
        if agent.sleep_ended || agent.turn_state.interrupted {
            // A sleep ended the turn deliberately: nothing to report is `done_no_answer`, not a
            // failure. An urgent message cut it instead, and the answer it was writing is
            // abandoned — the handover failed rather than finished.
            if agent.sleep_ended {
                finish_turn_outcomes(&agent_id, &job, &queued, "").await;
                confirm_pause_notices(&job, &queued).await;
            } else {
                fail_turn_outcomes(
                    &agent,
                    &job,
                    &queued,
                    "the turn was cut short before it answered",
                )
                .await;
            }
            confirm_turn_delivery(&queued).await;
            confirm_pending_delivery(&job).await;
            continue;
        }

        // A schema the caller asked for replaces the answer with the JSON document that matches
        // it; a transformation that fails forwards the whole answer unchanged, so the step's work
        // is never lost.
        let Some(response) =
            answer_to_deliver(&job, &agent, &agent_id, answer_parent, response).await
        else {
            // A cancelled turn's record ends as the failure it is: no answer was produced.
            fail_turn_outcomes(
                &agent,
                &job,
                &queued,
                &agent.failure_reason("the turn ended without an answer"),
            )
            .await;
            confirm_turn_delivery(&queued).await;
            confirm_pending_delivery(&job).await;
            continue;
        };

        // The answer is final and unwrapped here, so the record and the conversation carry the same
        // text — the conversation gets it wrapped in an envelope for the non-`assistant` addresses.
        finish_turn_outcomes(&agent_id, &job, &queued, &response).await;
        confirm_pause_notices(&job, &queued).await;

        // Manager: a durable `<manager-message>` into the admin's Assistant, or back into the
        // asking branch. Custom role: `<custom-role-message>`. Worker branch: `<worker-report>`
        // into the asking conversation. Other roles: broadcast to the user's channel bindings,
        // with the unregistered-user fallback. A caller that asked for no delivery gets none: the
        // answer is on its record, and nothing reaches any conversation.
        if !suppressed {
            match role {
                Role::Manager => match job.reply_to_custom.clone() {
                    Some(reply) => {
                        route_manager_reply_to_custom(&response, &job.workspace_name, &reply).await;
                    }
                    None => route_manager_notify(&response, &job.workspace_name).await,
                },
                Role::Custom => {
                    let launch = job.custom_role.as_ref();
                    let name = launch.map_or("", |c| c.name.as_str());
                    let identifier = launch.and_then(|c| c.identifier.as_deref());
                    let asker = asker_of(&job).await;
                    if !response.is_empty() {
                        route_custom_role_message(
                            &response,
                            name,
                            &job.workspace_name,
                            identifier,
                            asker.as_ref(),
                        )
                        .await;
                    }
                }
                // A Worker job reaches the consumer loop only as a worker branch (a plain worker
                // sub-agent is run by the dispatching tool, never routed), so the launch is always
                // there — reporting its absence rather than dropping the report silently.
                Role::Worker => {
                    if let Some(launch) = worker_branch_launch(&job) {
                        if !response.is_empty() {
                            route_worker_branch_message(&response, launch, &ws.path).await;
                        }
                    } else {
                        error!(
                            agent_id = %agent_id,
                            "Message router: worker job carries no worker-branch launch — report dropped",
                        );
                    }
                }
                _ => {
                    if users.is_empty() {
                        deliver_unregistered_user_response(&response, &job, &role, &file_roots)
                            .await;
                    } else {
                        deliver_single_user_response(
                            &response,
                            &users[0],
                            &job,
                            &role,
                            &file_roots,
                        )
                        .await;
                    }
                }
            }
        }
        // The schema a step asked for is spent the moment its answer is delivered.
        clear_spent_schema(&job, &agent_id).await;
        confirm_turn_delivery(&queued).await;
        confirm_pending_delivery(&job).await;

        // A long-lived chat role's session over a summary trigger compacts here, after this
        // reply is delivered and its pending row confirmed (a crash during the compaction then
        // cannot replay a delivered job), in the pause before the user's next message.
        agent.maybe_summarize_after_delivery().await;
    }
}

/// The schema a turn asked for is spent once its answer is delivered: the step is over, so the
/// recorded state must not shape a later turn — or a recovery — that asked for none.
async fn clear_spent_schema(job: &AgentJob, agent_id: &str) {
    if job.answer_extract().is_none() {
        return;
    }
    if let Err(e) = crate::session::store().clear_extract(agent_id).await {
        warn!(agent_id = %agent_id, error = %e, "Failed to clear the spent schema");
    }
}

/// The answer a turn delivers, and the shape it came back in: its JSON form when the job asked for
/// a schema, else the answer itself. `None` when the agent was stopped — the answer is discarded
/// then, exactly as a stopped turn's is, and a turn already stopped when the transformation would
/// begin spends no call on it. The transformation runs where the turn ran (this conversation's
/// recorded model and provider) and appears in Running Agents under the turn's own group. A
/// graceful drain is not a stop: the round already completed, so its answer is delivered.
async fn answer_to_deliver(
    job: &AgentJob,
    agent: &crate::Agent,
    agent_id: &str,
    parent: Option<ParentKey>,
    answer: String,
) -> Option<String> {
    let Some(extract) = job.answer_extract() else {
        return Some(answer);
    };
    if agent.is_cancelled() {
        return None;
    }
    let transformed = crate::extract::answer_as_json(
        Some(extract),
        &crate::extract::StepContext {
            role: job.role,
            workspace: &job.workspace_name,
            conversation: Some(agent_id),
            parent,
        },
        &answer,
    )
    .await;
    (!agent.cut_short()).then_some(transformed)
}

/// The launch of a worker-branch job: `Some` only when the job carries a launch whose role
/// is [`Role::Worker`]. A plain worker sub-agent never reaches the consumer loop.
fn worker_branch_launch(job: &AgentJob) -> Option<&crate::Launch> {
    job.custom_role
        .as_ref()
        .filter(|launch| launch.role == Role::Worker)
}

// A workspace-stop notice is consumed ONLY by a turn that ran to completion — whether or not the
// Manager said anything in it. A turn that failed, was cancelled or was cut short leaves the row
// for the delivery loop to retry, so a notice is never lost to the same outage that stopped the
// workspace. Every job of the turn is confirmed: a batched turn answers each of its messages.
async fn confirm_pause_notices(job: &AgentJob, queued: &[AgentJob]) {
    for item in queued.iter().chain(std::iter::once(job)) {
        if let Some(id) = item.pause_notice_id.as_deref() {
            crate::pipeline::notice::confirm_delivered(id).await;
        }
    }
}

// Consumer-confirmed delivery: delete the durable pending_jobs row after the agent ran
// (at-least-once — created before routing, reclaimed only here or by boot replay), also on the
// refusal paths. One sync retry, then log-and-continue: duplicate re-delivery at next boot is
// bounded and accepted. Never called on workspace-not-found for a built-in role, so such a row
// re-routes and skips at every boot until the workspace returns; accepted.
async fn confirm_pending_delivery(job: &AgentJob) {
    let Some(id) = job.pending_job_id.as_deref() else {
        return;
    };
    for attempt in 0..2 {
        match crate::jobs::delete_pending_job(&crate::session::store().conn, id).await {
            Ok(()) => return,
            Err(e) if attempt == 0 => {
                warn!(
                    pending_job = %id,
                    error = %e,
                    "Failed to confirm pending delivery — retrying once",
                );
            }
            Err(e) => {
                warn!(
                    pending_job = %id,
                    error = %e,
                    "Pending delivery confirm failed — duplicate re-delivery at next boot accepted",
                );
            }
        }
    }
}

/// Confirm the turn's earlier items too: each carries its own durable pending row (the same
/// at-least-once boundary), so a turn answering several messages reclaims them all.
async fn confirm_turn_delivery(queued: &[AgentJob]) {
    for item in queued {
        confirm_pending_delivery(item).await;
    }
}

/// The command-line handovers a turn answered: its own job and those of the messages it carried. One
/// turn answers them all at once, so each record is settled with the same outcome and the same
/// answer — the bare text that turn produced, after extraction and before the envelope its
/// recipient's conversation receives. A handover's id is the id of the row it names, and the guarded
/// write is what decides whether that row is still there.
fn turn_record_ids<'a>(job: &'a AgentJob, queued: &'a [AgentJob]) -> Vec<&'a str> {
    queued
        .iter()
        .chain(std::iter::once(job))
        .filter_map(|item| item.pending_job_id.as_deref())
        .collect()
}

/// Complete the records of the handovers this turn answered with its one answer. An ordinary turn
/// settles the records whose ids it printed; only a recovery retry — the one turn that knows just
/// its own agent id — settles by the conversation as well, with the same answer it delivered.
async fn finish_turn_outcomes(agent_id: &str, job: &AgentJob, queued: &[AgentJob], answer: &str) {
    let state = if answer.trim().is_empty() {
        Outcome::Empty
    } else {
        Outcome::Done
    };
    let answer = (state == Outcome::Done).then_some(answer);
    if job.kind == MessageKind::RecoveryRetry {
        crate::jobs::settle_conversation(agent_id, state, None, answer).await;
    }
    for id in turn_record_ids(job, queued) {
        crate::jobs::settle_record_answered(id, state, answer).await;
    }
}

/// End the records of the handovers this turn ended without an answer: a deliberate stop is
/// recorded as stopped, never as a failed launch. Settled the same way as
/// [`finish_turn_outcomes`] — by id, and by the conversation only for a recovery retry.
async fn fail_turn_outcomes(
    agent: &crate::Agent,
    job: &AgentJob,
    queued: &[AgentJob],
    reason: &str,
) {
    let state = if agent.cut_short() {
        Outcome::Stopped
    } else {
        Outcome::Failed
    };
    if job.kind == MessageKind::RecoveryRetry {
        crate::jobs::settle_conversation(&agent.agent_id, state, Some(reason), None).await;
    }
    for id in turn_record_ids(job, queued) {
        crate::jobs::settle_record(id, state, Some(reason)).await;
    }
}

// Report a branch job whose launch names a folder that is gone: reported to the admin's
// Assistant (or the asking branch), naming branch and folder, never to the owner or a guest
// — and the pending row is reclaimed with the notice, because the failure IS the delivery.
// Only the positively-gone case reports: a transient store failure keeps the plain skip, and
// a built-in role's row is deliberately kept so it re-routes when the workspace returns.
async fn report_unrunnable_branch(job: &AgentJob) {
    if let Some(chain) = job.chain() {
        // The chain's failure IS the delivery, and `chain::fail` drops every row of the chain —
        // this step's pending envelope included.
        crate::tools::chain::fail(chain, "the step's folder no longer exists").await;
        return;
    }
    // A caller that asked for no delivery is told nothing: the row is reclaimed and the failure
    // stays where it happened.
    if job.suppressed {
        confirm_pending_delivery(job).await;
        return;
    }
    let Some(launch) = job.custom_role.as_ref() else {
        return;
    };
    if launch.role == Role::Worker {
        route_worker_branch_message(
            crate::prompt::load_prompt("worker_failure.md").trim(),
            launch,
            &job.workspace_name,
        )
        .await;
    } else {
        let asker = asker_of(job).await;
        route_custom_role_message(
            crate::prompt::load_prompt("custom_role_failure.md").trim(),
            &launch.name,
            &job.workspace_name,
            launch.identifier.as_deref(),
            asker.as_ref(),
        )
        .await;
    }
    confirm_pending_delivery(job).await;
}

/// Start a live "typing…" indication on every channel each user is bound to and can show one on,
/// returning the tasks so the caller can cancel them with the turn.
///
/// One task per (channel, address): a channel whose [`Channel::capabilities`] has no `typing` is
/// skipped, and so is an address two users share, so one turn never shows two indications on the
/// same chat. A channel that cannot name the user an address is skipped too — the address is the
/// channel's to produce, never a shape assumed here.
async fn setup_typing(
    users: &[UserRecord],
) -> Vec<(CancellationToken, tokio::task::JoinHandle<()>)> {
    let mut typing_tasks = Vec::new();
    let mut seen_targets = HashSet::new();

    for user in users {
        for binding in &user.channels {
            let Some(reply_target) = &binding.reply_target else {
                continue;
            };
            let Some(channel) = crate::channels::channel_registry().get(&binding.channel) else {
                continue;
            };
            if !channel.capabilities().typing
                || !seen_targets.insert((binding.channel.clone(), reply_target.clone()))
            {
                continue;
            }
            let Some(recipient) = channel.resolve_recipient(&user.name, reply_target) else {
                continue;
            };

            if let Err(e) = channel.start_typing(&recipient).await {
                debug!(
                    channel = %binding.channel,
                    "Message router: start_typing failed: {e}"
                );
            }

            let cancel = CancellationToken::new();
            let handle =
                spawn_scoped_typing_task(recipient, binding.channel.clone(), cancel.clone());
            typing_tasks.push((cancel, handle));
        }
    }

    typing_tasks
}

fn broadcast_typing(users: &[UserRecord], workspace: &str, is_typing: bool) {
    if let Some(tx) = crate::CHAT_BROADCAST.get() {
        for user in users {
            let _ = tx.send(ChatEvent::Typing {
                user_name: user.name.clone(),
                is_typing,
                workspace: workspace.to_string(),
            });
        }
    }
}

enum DeliverOutcome {
    /// Sent; the markers this transport refused, if any.
    Sent(Vec<RefusedMarker>),
    Unresolvable,
    /// Transport send failed, carrying the refusals collected before the failure.
    Failed(SendFailure),
}

/// The refusals one response's delivery collected, split by what became of the message that
/// carried them: a message the owner received lost only the attachment, one that never reached
/// them lost the reply itself.
#[derive(Default)]
struct Refusals {
    arrived: Vec<RefusedMarker>,
    lost: Vec<RefusedMarker>,
}

/// Resolve the recipient and send `response` on `channel`, returning the outcome so each
/// delivery function applies its own per-variant logging: resolve-miss handling and error
/// wording differ between manager / single-user / unregistered delivery.
async fn deliver_on_channel(
    channel: &dyn Channel,
    user_name: &str,
    reply_target: &str,
    response: &str,
    file_roots: &[std::path::PathBuf],
) -> DeliverOutcome {
    let Some(recipient) = channel.resolve_recipient(user_name, reply_target) else {
        return DeliverOutcome::Unresolvable;
    };
    match crate::channels::deliver(
        channel,
        &SendMessage::new(response, recipient).file_roots(file_roots.to_vec()),
    )
    .await
    {
        Ok(outcome) => DeliverOutcome::Sent(outcome.refused),
        Err(failure) => DeliverOutcome::Failed(failure),
    }
}

// The one spelling of the admin-pinning rule every relay-to-the-owner route shares: a job
// for the single admin's Assistant, in that admin's personal workspace, on `gui`, with no
// reply target and no branch. The admin is a constant identity, so no account-store hiccup can
// drop an envelope; the consumer re-validates the invariant.
fn admin_assistant_job(
    content: String,
    kind: MessageKind,
    originating_workspace: Option<&str>,
) -> AgentJob {
    AgentJob {
        content,
        workspace_name: crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME),
        user_name: crate::users::ADMIN_USER_NAME.to_string(),
        channel: "gui".to_string(),
        kind,
        role: Role::Assistant,
        reply_target: None,
        pending_job_id: None,
        pause_notice_id: None,
        originating_workspace: originating_workspace.map(str::to_string),
        custom_role: None,
        reply_to_custom: None,
        urgent: false,
        extract: None,
        suppressed: false,
    }
}

/// The content of a `<manager-message>` envelope for `response` produced in
/// `source_workspace`, or `None` for an empty response.
fn manager_message_content(response: &str, source_workspace: &str) -> Option<String> {
    if response.is_empty() {
        return None;
    }
    Some(crate::prompt::substitute(
        &crate::prompt::load_prompt("manager_message.md"),
        &[
            (
                "{{workspace}}",
                crate::tools::envelope_attr(source_workspace).as_str(),
            ),
            ("{{message}}", response),
        ],
    ))
}

/// Auto-delivery hook: EVERY Manager response is additionally routed as a durable
/// `<manager-message>` envelope into the admin's Assistant session. `source_workspace` rides in
/// the job's `originating_workspace` and in the envelope's `workspace` attribute, so a marker in
/// the response stays authorized. Empty responses deliver nothing.
async fn route_manager_notify(response: &str, source_workspace: &str) {
    let Some(content) = manager_message_content(response, source_workspace) else {
        return;
    };
    let job = admin_assistant_job(content, MessageKind::ManagerNotify, Some(source_workspace));
    let target = crate::jobs::envelope_target(&job);
    stamp_and_route(job, &target, "manager notify envelope").await;
}

/// A job delivered into the conversation that asked for it instead of the admin's
/// Assistant: the destination comes from `asker`, the envelope from `kind`, and
/// `originating_workspace` from the folder the content was produced in, so a file or media marker
/// in it is validated there rather than against the asker's own folder.
fn branch_job(
    content: String,
    asker: &Asker,
    kind: MessageKind,
    originating_workspace: Option<&str>,
) -> AgentJob {
    AgentJob {
        content,
        workspace_name: asker.workspace.clone(),
        user_name: crate::users::ADMIN_USER_NAME.to_string(),
        channel: "gui".to_string(),
        kind,
        role: Role::Custom,
        reply_target: None,
        pending_job_id: None,
        pause_notice_id: None,
        originating_workspace: originating_workspace.map(str::to_string),
        custom_role: Some(asker.launch.clone()),
        reply_to_custom: None,
        urgent: false,
        extract: None,
        suppressed: false,
    }
}

/// Deliver a Manager's answer back into the custom-role branch that asked for it — the
/// mirror image of the analyze and worker result envelopes: the job carries the branch
/// address and the folder the asking turn ran in, tagged `<manager-message>` because that is
/// the shape `send`'s `manager` addressee promises its caller.
async fn route_manager_reply_to_custom(response: &str, source_workspace: &str, asker: &Asker) {
    let Some(content) = manager_message_content(response, source_workspace) else {
        return;
    };
    let job = branch_job(
        content,
        asker,
        MessageKind::ManagerNotify,
        Some(source_workspace),
    );
    let target = crate::jobs::envelope_target(&job);
    stamp_and_route(job, &target, "manager reply envelope").await;
}

/// The `<custom-role-message>` envelope — one shape for a role's answer, its failure notice and a
/// chain's delivery.
fn custom_role_envelope(
    role: &str,
    workspace: &str,
    identifier: Option<&str>,
    message: &str,
) -> String {
    crate::prompt::substitute(
        &crate::prompt::load_prompt("custom_role_message.md"),
        &[
            ("{{role}}", crate::tools::envelope_attr(role).as_str()),
            (
                "{{workspace}}",
                crate::tools::envelope_attr(workspace).as_str(),
            ),
            (
                "{{branch_attr}}",
                crate::tools::branch_attr(identifier).as_str(),
            ),
            ("{{message}}", message),
        ],
    )
}

/// Deliver a custom role's message — its answer, or the notice that its launch produced none —
/// into the conversation that asked: the asking branch when the launch carries one, else the admin
/// Assistant's session. `source_workspace` travels in `originating_workspace`, so a file/media
/// reference in the answer is validated against the folder it was produced in; `identifier` names
/// the branch when the launch ran on one.
async fn route_custom_role_message(
    message: &str,
    role_name: &str,
    source_workspace: &str,
    identifier: Option<&str>,
    asker: Option<&Asker>,
) {
    let content = custom_role_envelope(role_name, source_workspace, identifier, message);
    let job = match asker {
        Some(asker) => branch_job(
            content,
            asker,
            MessageKind::CustomRoleNotify,
            Some(source_workspace),
        ),
        None => admin_assistant_job(
            content,
            MessageKind::CustomRoleNotify,
            Some(source_workspace),
        ),
    };
    let target = crate::jobs::envelope_target(&job);
    stamp_and_route(job, &target, "custom role envelope").await;
}

/// Deliver a worker branch's message — its report, or the notice that its turn produced no answer
/// — into the conversation that asked for it: the asking custom role's branch when the launch
/// carries an asker, else the admin Assistant's session. Both carry the `<worker-report>` envelope,
/// naming the folder the turn ran in (its resolved PATH, not the branch's durable address) and its
/// branch.
async fn route_worker_branch_message(message: &str, launch: &crate::Launch, folder: &str) {
    let content =
        crate::tools::build_worker_envelope(folder, launch.identifier.as_deref(), message);
    route_worker_report(content, launch.reply_to.as_deref()).await;
}

/// Route one `<worker-report>` envelope to the conversation that asked for it — the asking branch
/// when there is one, else the owner's Assistant. Neither arm sets `originating_workspace`: a worker
/// report must carry exactly the file-delivery roots the single-run worker's report carries — its
/// own workspace alone.
async fn route_worker_report(content: String, asker: Option<&Asker>) {
    let job = match asker {
        Some(asker) => branch_job(content, asker, MessageKind::ImplementResult, None),
        None => admin_assistant_job(content, MessageKind::ImplementResult, None),
    };
    let target = crate::jobs::envelope_target(&job);
    stamp_and_route(job, &target, "worker branch report envelope").await;
}

/// Deliver a chain's message to the conversation the chain was started from — the owner's own
/// Assistant, since only its surface can start a chain — in the same envelope that step's addressee
/// already uses: a `<worker-report>` for a worker or a branch, a `<custom-role-message>` for a role.
/// Intermediate answers never reach it.
pub(crate) async fn deliver_chain_message(
    step: &crate::launch::Step,
    message: &str,
    folder: &str,
    workspace: &str,
) {
    if step.addressee == crate::tools::send::Addressee::Role {
        // A role's answer is produced in its own folder, so its media markers resolve there — the
        // same root the non-chain envelope carries. Nothing asked for it, so it goes to the owner's
        // Assistant.
        route_custom_role_message(
            message,
            step.name.as_deref().unwrap_or_default(),
            workspace,
            step.branch.as_deref(),
            None,
        )
        .await;
        return;
    }
    // A worker's report names its folder in the envelope instead, as every worker report does.
    let content = crate::tools::build_worker_envelope(folder, step.branch.as_deref(), message);
    route_worker_report(content, None).await;
}

/// The conversation that asked for a custom role's answer, when it still exists: the asking
/// branch, or the owner's Assistant when nothing launched the role or its launcher is gone.
async fn asker_of(job: &AgentJob) -> Option<Asker> {
    let asker = job.custom_role.as_ref()?.reply_to.as_deref()?;
    asker_alive(asker).await.then(|| asker.clone())
}

/// Whether the conversation that asked for an answer can still receive it: its role definition (for
/// a custom role) still exists, and its own conversation has not been purged — a one-off run's goes
/// after its TTL. Otherwise the answer falls back to the owner's Assistant instead of landing in a
/// conversation nothing reads.
async fn asker_alive(asker: &Asker) -> bool {
    // A deleted role has nothing to run; a transient read failure is not a verdict.
    if asker.launch.role == Role::Custom
        && matches!(crate::custom_role::get(&asker.launch.name).await, Ok(None))
    {
        return false;
    }
    crate::session::store()
        .session_exists(&asker.launch.agent_id)
        .await
        // A read fault is not a verdict: the answer still goes to the asker.
        .unwrap_or(true)
}

/// Transport-deliver `response` to every channel binding of `users` (broadcast and
/// chat_history persistence happen at the call sites). Logs an unresolvable recipient (warn —
/// persisted but not transport-delivered) and a transport failure (error) per binding.
/// `workspace` names the workspace in the no-channels diagnostic. Returns the markers the
/// transports refused, split by whether the message that carried them reached the owner, so the
/// caller can tell the conversation that wrote it what actually happened.
async fn deliver_response_over_channels(
    response: &str,
    users: &[UserRecord],
    role: Role,
    workspace: &str,
    file_roots: &[std::path::PathBuf],
) -> Refusals {
    let mut refusals = Refusals::default();
    let channels = crate::channels::channel_registry().list();
    if channels.is_empty() {
        let user_names = users
            .iter()
            .map(|u| u.name.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        error!(
            role = %role,
            workspace = %workspace,
            users = %user_names,
            "Message router: no channels registered"
        );
        return refusals;
    }

    for (channel_name, channel) in &channels {
        for user in users {
            for binding in &user.channels {
                if binding.channel != *channel_name {
                    continue;
                }
                let reply_target = binding.reply_target.as_deref().unwrap_or(&user.name);
                match deliver_on_channel(
                    channel.as_ref(),
                    &user.name,
                    reply_target,
                    response,
                    file_roots,
                )
                .await
                {
                    DeliverOutcome::Failed(failure) => {
                        error!(
                            channel = %channel_name,
                            user = %user.name,
                            "Message router [{role}]: failed to send response to {}: {failure}",
                            user.name,
                        );
                        let group = if failure.delivered {
                            &mut refusals.arrived
                        } else {
                            &mut refusals.lost
                        };
                        group.extend(failure.refused);
                    }
                    DeliverOutcome::Unresolvable => warn!(
                        channel = %channel_name,
                        user = %user.name,
                        "Message router [{role}]: cannot resolve recipient on {} for {} — \
                         response was persisted but not delivered via transport",
                        channel_name,
                        user.name,
                    ),
                    DeliverOutcome::Sent(refused_here) => refusals.arrived.extend(refused_here),
                }
            }
        }
    }
    refusals
}

/// Deliver a response to a single registered user, broadcasting it to ALL of the user's
/// channel bindings through [`deliver_response_over_channels`], which walks every registered
/// channel with that binding's own reply_target, so a user bound on several channels sees the
/// reply on all of them. `job.reply_target` does not scope delivery for registered users.
async fn deliver_single_user_response(
    response: &str,
    user: &UserRecord,
    job: &AgentJob,
    role: &Role,
    file_roots: &[std::path::PathBuf],
) {
    let channel = job.channel.as_str();
    broadcast_and_persist_agent_response(
        &user.name,
        channel,
        response,
        role.as_str().to_string(),
        &job.workspace_name,
        Some(crate::generate_id()),
    )
    .await;

    let refusals = deliver_response_over_channels(
        response,
        std::slice::from_ref(user),
        *role,
        &job.workspace_name,
        file_roots,
    )
    .await;
    announce_refused_attachments(job, refusals.arrived, Delivery::Arrived);
    announce_refused_attachments(job, refusals.lost, Delivery::Lost);
}

/// Deliver a response to an unregistered user (no [`UserRecord`] in the users DB), falling
/// back to the originating channel with `job.reply_target` (or `job.user_name`) as the reply
/// target, so the original message's target (e.g. a chat id) is preserved. Also used
/// by the binary for inline confirmations via raw `reply_target` passthrough.
///
/// Broadcast + persisted first, so it reaches the GUI chat history even if the transport
/// fails. `file_roots` anchors and confines media markers as in
/// [`deliver_single_user_response`]; an empty slice names no workspace, so no relative marker
/// and no `[FILE:...]` is authorized — what the inline-confirmation caller passes.
pub async fn deliver_unregistered_user_response(
    response: &str,
    job: &AgentJob,
    role: &Role,
    file_roots: &[std::path::PathBuf],
) {
    let ch = job.channel.as_str();

    // Invariant: never persist/reply under an empty user — seed 'admin'
    // (covers inline confirmations like the clear-session reply path).
    let user_name =
        crate::session::normalize_user_name(&job.user_name, "deliver_unregistered_user_response");

    broadcast_and_persist_agent_response(
        user_name,
        ch,
        response,
        role.as_str().to_string(),
        &job.workspace_name,
        Some(crate::generate_id()),
    )
    .await;

    let Some(chan) = crate::channels::channel_registry().get(ch) else {
        return;
    };

    // Use reply_target from the original message when available (e.g. a chat id).
    let reply_target = job.reply_target.as_deref().unwrap_or(user_name);
    match deliver_on_channel(chan.as_ref(), user_name, reply_target, response, file_roots).await {
        DeliverOutcome::Unresolvable => warn!(
            workspace = %job.workspace_name,
            user = %user_name,
            channel = %ch,
            "Message router [{role}]: cannot resolve recipient for unregistered user — \
             response was persisted but not delivered via transport",
        ),
        DeliverOutcome::Failed(failure) => {
            error!(
                channel = %ch,
                user = %user_name,
                "Message router [{role}]: failed to send response to unregistered user: {failure}",
            );
            announce_refused_attachments(job, failure.refused, Delivery::of(failure.delivered));
        }
        DeliverOutcome::Sent(refused) => {
            announce_refused_attachments(job, refused, Delivery::Arrived);
        }
    }
}

/// The prompt asset carrying the note a conversation receives when a reply it wrote named
/// attachments the transport could not deliver.
const MEDIA_FAILURE_NOTE_ASSET: &str = "media_failure_note.md";
/// The same note when the reply itself never reached the owner: the text still has to be
/// delivered, not just the file.
const MEDIA_FAILURE_NOTE_UNDELIVERED_ASSET: &str = "media_failure_note_undelivered.md";

/// What became of the message that carried a refused marker: the owner received the reply
/// without the attachment, or never received the reply. The note tells the two apart — in the
/// second case the text still has to be delivered, not just the file.
#[derive(Clone, Copy)]
enum Delivery {
    Arrived,
    Lost,
}

impl Delivery {
    fn of(delivered: bool) -> Self {
        if delivered { Self::Arrived } else { Self::Lost }
    }
}

/// How many failed markers one conversation remembers as announced. Past this the oldest is
/// forgotten: a conversation that accumulated this many distinct failures has a problem a note
/// stream cannot fix.
const ANNOUNCED_MEDIA_FAILURES_PER_CONVERSATION: usize = 64;

/// Targets already announced to a conversation, in arrival order. In memory: a restart announces
/// at most once more, which is cheaper than a durable table for a notice whose whole point is not
/// to repeat itself.
static ANNOUNCED_MEDIA_FAILURES: LazyLock<Mutex<HashMap<String, VecDeque<String>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Forget what `agent_id`'s conversation has been told about failed attachments: the session store
/// calls it when a conversation's session ends (deleted or reset, including the bulk purge), so a
/// new conversation is told about the same failure again.
pub(crate) fn forget_announced_media_failures(agent_id: &str) {
    ANNOUNCED_MEDIA_FAILURES
        .lock()
        .unwrap_poison()
        .remove(agent_id);
}

/// Tell the conversation that wrote `refused` which of its attachments could not be delivered: one
/// note listing every failure not already announced to it. A repeat of an announced target is left
/// unannounced — the conversation has already been told. The note says whether the reply itself
/// arrived.
fn announce_refused_attachments(job: &AgentJob, refused: Vec<RefusedMarker>, delivery: Delivery) {
    if refused.is_empty() {
        return;
    }
    let role = job.role;
    let agent_id = user_message_agent_id(&job.user_name, role, &job.workspace_name);
    let fresh: Vec<RefusedMarker> = {
        let mut announced = ANNOUNCED_MEDIA_FAILURES.lock().unwrap_poison();
        let entry = announced.entry(agent_id.clone()).or_default();
        refused
            .into_iter()
            .filter(|failure| {
                if entry.contains(&failure.marker) {
                    return false;
                }
                entry.push_back(failure.marker.clone());
                if entry.len() > ANNOUNCED_MEDIA_FAILURES_PER_CONVERSATION {
                    entry.pop_front();
                }
                true
            })
            .collect()
    };
    if fresh.is_empty() {
        return;
    }
    let failures = fresh
        .iter()
        .map(|failure| format!("- {}: {}", failure.marker, failure.reason))
        .collect::<Vec<_>>()
        .join("\n");
    let content = crate::prompt::substitute(
        &crate::prompt::load_prompt(match delivery {
            Delivery::Arrived => MEDIA_FAILURE_NOTE_ASSET,
            Delivery::Lost => MEDIA_FAILURE_NOTE_UNDELIVERED_ASSET,
        }),
        &[("{{failures}}", &failures)],
    );
    // The note runs in the same conversation, with the same relayed origin, so a path it quotes
    // resolves exactly as the reply that wrote it did.
    let mut notice = user_message_job(
        content,
        job.workspace_name.clone(),
        job.user_name.clone(),
        "gui".to_string(),
        role,
        None,
    );
    notice
        .originating_workspace
        .clone_from(&job.originating_workspace);
    route(&agent_id, notice);
}

/// Resolve a single user by name with a targeted query instead of loading all users.
async fn resolve_single_user(user_name: &str) -> Option<UserRecord> {
    let store = crate::users::USER_STORE.get()?;
    match store.find_by_name(user_name).await {
        Ok(Some(user)) => Some(user),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Role;
    use crate::channels::{GuiChannel, SendOutcome};
    use crate::tools::custom::AccountTools;
    use std::sync::Arc;

    /// An urgent message never overtakes what already waited, nor pulls a later arrival.
    #[test]
    fn a_turn_ends_with_its_urgent_message_and_leaves_later_arrivals() {
        let job = |content: &str, urgent: bool| {
            let mut job = make_job(Role::Assistant, "ws", "alice", "gui");
            job.content = content.to_string();
            job.urgent = urgent;
            job
        };
        let contents = |batch: &[AgentJob]| -> Vec<String> {
            batch.iter().map(|job| job.content.clone()).collect()
        };

        let mut waiting: std::collections::VecDeque<_> =
            [job("one", false), job("two", false)].into();
        assert_eq!(contents(&take_turn_batch(&mut waiting)), ["one"]);
        assert_eq!(waiting.len(), 1, "the rest keeps its turn");

        let mut waiting: std::collections::VecDeque<_> = [
            job("one", false),
            job("two", false),
            job("urgent", true),
            job("later", false),
        ]
        .into();
        let batch = take_turn_batch(&mut waiting);
        assert_eq!(contents(&batch), ["one", "two", "urgent"]);
        assert_eq!(waiting.len(), 1, "a later arrival is not pulled forward");

        let mut waiting: std::collections::VecDeque<_> = [job("urgent", true)].into();
        assert_eq!(contents(&take_turn_batch(&mut waiting)), ["urgent"]);
        assert!(waiting.is_empty());

        let mut waiting: std::collections::VecDeque<_> = [
            job("urgent-a", true),
            job("urgent-b", true),
            job("later", false),
        ]
        .into();
        assert_eq!(contents(&take_turn_batch(&mut waiting)), ["urgent-a"]);
        assert_eq!(contents(&take_turn_batch(&mut waiting)), ["urgent-b"]);
        assert_eq!(contents(&take_turn_batch(&mut waiting)), ["later"]);
    }

    /// One turn answers its whole batch with one answer, so a suppressed handover never rides a
    /// turn that exists for another reason: the batch is split by delivery choice, and the group
    /// that does not match the turn's own waits for a turn of its own.
    #[test]
    fn a_batch_is_split_by_its_delivery_choice() {
        let job = |content: &str, suppressed: bool| {
            let mut job = make_job(Role::Assistant, "ws", "alice", "gui");
            job.content = content.to_string();
            job.suppressed = suppressed;
            job
        };
        let contents = |batch: &[AgentJob]| -> Vec<String> {
            batch.iter().map(|job| job.content.clone()).collect()
        };

        // A delivering turn does not answer a suppressed handover queued behind it.
        let (answered, deferred) =
            split_by_delivery(vec![job("quiet", true), job("loud", false)], false);
        assert_eq!(contents(&answered), ["loud"]);
        assert_eq!(
            contents(&deferred),
            ["quiet"],
            "the suppressed handover gets its own turn, where nothing is delivered"
        );

        // And a suppressed turn answers only its own: a delivering handover queued with it is
        // never silenced by it.
        let (answered, deferred) =
            split_by_delivery(vec![job("loud", false), job("quiet", true)], true);
        assert_eq!(contents(&answered), ["quiet"]);
        assert_eq!(contents(&deferred), ["loud"]);
    }

    #[tokio::test]
    #[serial_test::serial(drain)] // the hold observes the process-global drain flag
    async fn a_pending_announcement_holds_the_turn_for_its_message() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let urgent = UrgentArrivals::default();
        let announcement = urgent.announce();
        let sender = tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            let _ = tx.send(job_with_content("ordinary", false));
            let _ = tx.send(job_with_content("urgent", true));
            drop(announcement);
        });

        let mut waiting = std::collections::VecDeque::new();
        let kept = hold_for_urgent(
            &mut waiting,
            &urgent,
            &mut rx,
            &CancellationToken::new(),
            "test",
            std::time::Duration::from_secs(30),
        )
        .await;
        sender.await.expect("the sender must not panic");

        assert!(kept, "the hold ended on its own message, not on a stop");
        let contents: Vec<&str> = waiting.iter().map(|job| job.content.as_str()).collect();
        assert_eq!(contents, ["ordinary", "urgent"]);
    }

    /// A hand-over that never arrives is given up after its window; a staging task that is
    /// gone ends the wait at once.
    #[tokio::test]
    #[serial_test::serial(drain)] // the hold observes the process-global drain flag
    async fn an_announcement_that_never_arrives_is_given_up() {
        let (_tx, mut rx) = mpsc::unbounded_channel();
        let urgent = UrgentArrivals::default();
        let shutdown = CancellationToken::new();
        let hold = std::time::Duration::from_millis(50);
        let mut waiting = std::collections::VecDeque::new();

        let _lost = urgent.announce();
        let started = std::time::Instant::now();
        assert!(hold_for_urgent(&mut waiting, &urgent, &mut rx, &shutdown, "test", hold).await);
        assert!(
            started.elapsed() >= hold,
            "the announced message had its whole window"
        );
        assert!(waiting.is_empty());
        assert!(
            urgent.take().is_empty(),
            "the wait gave the announcement up"
        );

        // The staging task is gone before the hand-over: nothing is coming.
        let gone = urgent.announce();
        drop(gone);
        let started = std::time::Instant::now();
        assert!(
            tokio::time::timeout(
                std::time::Duration::from_secs(5),
                hold_for_urgent(
                    &mut waiting,
                    &urgent,
                    &mut rx,
                    &shutdown,
                    "test",
                    std::time::Duration::from_secs(600)
                )
            )
            .await
            .expect("a hand-over that will never arrive must not hold the queue")
        );
        assert!(
            started.elapsed() < std::time::Duration::from_secs(1),
            "a hand-over that will never arrive must not hold the queue"
        );
        assert!(urgent.take().is_empty(), "and nothing is left outstanding");
    }

    #[tokio::test]
    #[serial_test::serial(drain)]
    async fn a_drain_ends_the_urgent_hold() {
        let (_tx, mut rx) = mpsc::unbounded_channel();
        let urgent = UrgentArrivals::default();
        let _announcement = urgent.announce();
        let mut waiting = std::collections::VecDeque::new();

        let _drain = crate::util::test::DrainGuard::begin();
        let kept = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            hold_for_urgent(
                &mut waiting,
                &urgent,
                &mut rx,
                &CancellationToken::new(),
                "test",
                std::time::Duration::from_secs(600),
            ),
        )
        .await
        .expect("a drain ends the hold");
        crate::shutdown::drain_clear();

        assert!(!kept, "a drain stops the consumer, so nothing holds it");
    }

    #[tokio::test]
    async fn announce_urgent_reaches_the_addressed_consumer() {
        let _ = init_global();
        let agent_id = format!("_test_announce_{}", crate::generate_suffix());
        let _rx = register_agent(&agent_id);
        let other = format!("_test_announce_other_{}", crate::generate_suffix());
        let _other_rx = register_agent(&other);

        let announcement = announce_urgent(&agent_id).expect("the consumer is running");

        let arrivals = |id: &str| -> Arc<UrgentArrivals> {
            Arc::clone(
                &ROUTER
                    .get()
                    .expect("router initialised")
                    .read()
                    .unwrap_poison()
                    .get(id)
                    .expect("consumer registered")
                    .urgent,
            )
        };
        assert_eq!(
            arrivals(&agent_id).take().len(),
            1,
            "the addressed consumer waits for the message"
        );
        assert!(
            arrivals(&other).take().is_empty(),
            "another agent's consumer is untouched"
        );

        // No consumer: the next turn started for that agent answers it; not an error.
        assert!(
            announce_urgent(&format!(
                "_test_announce_absent_{}",
                crate::generate_suffix()
            ))
            .is_none()
        );

        drop(announcement);
        unregister_agent(&agent_id);
        unregister_agent(&other);
    }

    fn job_with_content(content: &str, urgent: bool) -> AgentJob {
        AgentJob {
            content: content.to_string(),
            urgent,
            ..make_job(Role::Assistant, "ws", "alice", "gui")
        }
    }

    fn make_job(role: Role, workspace: &str, user: &str, channel: &str) -> AgentJob {
        AgentJob {
            content: String::new(),
            workspace_name: workspace.to_string(),
            user_name: user.to_string(),
            channel: channel.to_string(),
            kind: MessageKind::UserMessage,
            role,
            reply_target: None,
            pending_job_id: None,
            pause_notice_id: None,
            originating_workspace: None,
            custom_role: None,
            reply_to_custom: None,
            urgent: false,
            extract: None,
            suppressed: false,
        }
    }

    /// A workspace-stop notice is consumed by a turn that ran to completion — every notice the
    /// batch carried, whether or not the Manager said anything — and never by a turn that failed.
    #[serial_test::serial(pause_notice)]
    #[tokio::test]
    async fn a_completed_turn_consumes_every_notice_of_its_batch() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let cause = crate::pipeline::notice::Cause::Panic("provider down".to_string());
        let still_there = |id: &'static str| async move {
            crate::session::store()
                .conn
                .query_optional(
                    "SELECT 1 FROM pause_notices WHERE id = ?1",
                    crate::db::params![id.to_string()],
                    |_| Ok::<_, std::convert::Infallible>(()),
                )
                .await
                .expect("read the notice")
                .is_some()
        };
        for id in ["consumed_turn", "consumed_queued", "kept_after_failure"] {
            crate::pipeline::notice::record_for_test(id, "notice_ws", &format!("job_{id}"), &cause)
                .await;
        }
        let mut job = make_job(Role::Manager, "notice_ws", "system", "");
        job.pause_notice_id = Some("consumed_turn".to_string());
        let mut carried = make_job(Role::Manager, "notice_ws", "system", "");
        carried.pause_notice_id = Some("consumed_queued".to_string());
        let mut failed = make_job(Role::Manager, "notice_ws", "system", "");
        failed.pause_notice_id = Some("kept_after_failure".to_string());

        confirm_pause_notices(&job, std::slice::from_ref(&carried)).await;

        assert!(
            !still_there("consumed_turn").await,
            "the turn's own notice is consumed"
        );
        assert!(
            !still_there("consumed_queued").await,
            "a carried notice is consumed too"
        );
        assert!(
            still_there("kept_after_failure").await,
            "a turn that failed never consumes a notice"
        );
    }

    /// One turn answers every message of its batch, so every command-line handover it carried is
    /// settled with that one answer; an id with no record is untouched.
    #[serial_test::serial(handover_records)]
    #[tokio::test]
    async fn a_turn_settles_every_handover_it_answered() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let ws = crate::workspace::test_ws("/tmp/settle_ws");
        let mut job = make_job(Role::Assistant, "settle_ws", "alice", "cli");
        job.pending_job_id = Some("settle_turn_job".to_string());
        let mut carried = make_job(Role::Assistant, "settle_ws", "alice", "cli");
        carried.pending_job_id = Some("settle_queued_job".to_string());
        let mut schema_asking = make_job(Role::Assistant, "settle_ws", "alice", "cli");
        schema_asking.pending_job_id = Some("settle_schema_job".to_string());
        schema_asking.extract = Some(
            crate::extract::Extract::from_text(r#"{"type":"object"}"#)
                .expect("the schema is accepted"),
        );
        let mut stranger = make_job(Role::Assistant, "settle_ws", "alice", "gui");
        stranger.pending_job_id = Some("settle_no_record".to_string());
        let settled = ["settle_turn_job", "settle_queued_job", "settle_schema_job"];
        let target = crate::jobs::envelope_target(&job);
        for (id, carried) in [
            ("settle_turn_job", &job),
            ("settle_queued_job", &carried),
            ("settle_schema_job", &schema_asking),
        ] {
            crate::jobs::open_handover_record(id, carried, &target)
                .await
                .expect("the handover's record row");
        }
        let batch = vec![carried, schema_asking, stranger];
        // The turn answered, so the conversation holds the answer the records report.
        crate::util::test::seed_session_row(
            &crate::session::store().conn,
            &target,
            "assistant",
            "the answer",
        )
        .await;

        finish_turn_outcomes(&target, &job, &batch, "the answer").await;
        for id in settled {
            let (status, _, _) = crate::util::test::record_row(id)
                .await
                .expect("the handover opened one");
            assert_eq!(status, crate::outcome::Outcome::Done.as_str(), "{id}");
        }

        // The same handovers, re-armed as a new run and then answered with nothing: a finished turn
        // with nothing to report, never a failure.
        for id in settled {
            crate::session::store()
                .conn
                .execute(
                    "UPDATE jobs SET status = 'launched', reason = NULL WHERE id = ?1",
                    crate::db::params![id],
                )
                .await
                .expect("re-arm the record row");
        }
        finish_turn_outcomes(&target, &job, &batch, "  \n").await;
        for id in settled {
            let (status, _, _) = crate::util::test::record_row(id)
                .await
                .expect("the handover opened one");
            assert_eq!(
                status,
                crate::outcome::Outcome::Empty.as_str(),
                "{id}: an empty answer is done_no_answer"
            );
        }

        // And once more, ended without an answer at all.
        for id in settled {
            crate::session::store()
                .conn
                .execute(
                    "UPDATE jobs SET status = 'launched', reason = NULL WHERE id = ?1",
                    crate::db::params![id],
                )
                .await
                .expect("re-arm the record row");
        }
        let agent = crate::Agent::new(
            "settle_agent".to_string(),
            Role::Worker,
            &ws,
            crate::work_unit::WorkUnit::Turn,
            "admin".to_string(),
            "gui".to_string(),
            AccountTools::default(),
            None,
        );
        fail_turn_outcomes(&agent, &job, &batch, "the turn failed").await;
        for id in settled {
            let (status, reason, _) = crate::util::test::record_row(id)
                .await
                .expect("the handover opened one");
            assert_eq!(status, crate::outcome::Outcome::Failed.as_str(), "{id}");
            assert_eq!(reason.as_deref(), Some("the turn failed"), "{id}");
        }
        assert!(
            crate::util::test::record_row("settle_no_record")
                .await
                .is_none(),
            "an id with no record is untouched"
        );
    }

    /// A recovery retry knows only its own conversation, and the answer it delivered is what the
    /// handover's record keeps: a caller polling an id that was answered after a restart reads the
    /// same text it received, never "finished without an answer".
    #[serial_test::serial(handover_records)]
    #[tokio::test]
    async fn a_recovered_turn_settles_its_handover_with_the_answer_it_delivered() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let mut job = make_job(Role::Assistant, "recovery_ws", "alice", "cli");
        job.kind = MessageKind::RecoveryRetry;
        let target = crate::jobs::envelope_target(&job);
        crate::jobs::open_handover_record("recovered_turn_job", &job, &target)
            .await
            .expect("the handover's record row");

        finish_turn_outcomes(&target, &job, &[], "the recovered answer").await;

        let (status, _, answer) = crate::util::test::record_row("recovered_turn_job")
            .await
            .expect("the handover's record stands");
        assert_eq!(status, crate::outcome::Outcome::Done.as_str());
        assert_eq!(
            answer.as_deref(),
            Some("the recovered answer"),
            "the record keeps the text the caller received"
        );
        crate::jobs::delete_round_rows(&crate::session::store().conn, "recovered_turn_job")
            .await
            .expect("clean up this test's record");
    }

    /// A delivered step's schema does not outlive it: the conversation stops carrying one, so a
    /// later dead-session recovery cannot rebuild the launch with a schema that turn never asked
    /// for. A turn that carried none leaves whatever the row says alone.
    #[tokio::test]
    async fn a_delivered_steps_schema_does_not_outlive_it() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let agent_id = crate::address::AgentAddress::worker_branch("extract-spent".to_owned()).id();
        let extract = crate::extract::Extract::from_text(
            r#"{"type":"object","properties":{"a":{"type":"string"}}}"#,
        )
        .expect("the schema is accepted");
        crate::session::store()
            .set_branch(&agent_id, None, Some("spent"), None, None, Some(&extract))
            .await
            .expect("the conversation records the schema");

        let stored = || async {
            let rows = crate::session::store()
                .conn
                .query(
                    "SELECT extract FROM session_metadata WHERE agent_id = ?1",
                    crate::db::params![agent_id.as_str()],
                )
                .await
                .expect("read the conversation's row");
            rows.first()
                .and_then(|row| row.get::<Option<String>>(0).ok().flatten())
        };

        // A turn with no schema of its own leaves the recorded one alone.
        let plain = make_job(Role::Worker, "ws", "admin", "gui");
        clear_spent_schema(&plain, &agent_id).await;
        assert_eq!(
            stored().await,
            Some(extract.canonical()),
            "a turn that asked for no schema does not clear another's"
        );

        // The delivering turn's schema is spent.
        let mut shaped = plain;
        shaped.extract = Some(extract);
        clear_spent_schema(&shaped, &agent_id).await;
        assert_eq!(
            stored().await,
            None,
            "the step is over, so the conversation carries no schema"
        );
    }

    /// A turn stopped before the transformation begins spends no call on an answer it would only
    /// discard; the mid-transformation stop is covered through the real dispatch in
    /// `tools::implement` (`a_stop_during_the_transformation_delivers_nothing`).
    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_stopped_turn_spends_no_transformation_and_delivers_nothing() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = Arc::new(crate::util::test::FakeProvider::new().ok(r#"{"a":"one"}"#));
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let ws = crate::workspace::test_ws("/tmp/test_ws_extract_stop");
        let agent = crate::Agent::new(
            "extract_stop_agent".to_string(),
            Role::Worker,
            &ws,
            crate::work_unit::WorkUnit::Turn,
            "admin".to_string(),
            "gui".to_string(),
            AccountTools::default(),
            None,
        );
        let mut job = make_job(Role::Worker, &ws.name, "admin", "gui");
        job.extract = Some(
            crate::extract::Extract::from_text(
                r#"{"type":"object","properties":{"a":{"type":"string"}}}"#,
            )
            .expect("the schema is accepted"),
        );

        assert_eq!(
            answer_to_deliver(&job, &agent, "conv", None, "the answer".into()).await,
            Some(r#"{"a":"one"}"#.to_string()),
            "the JSON document replaces the answer"
        );
        assert_eq!(fake.request_fingerprints.lock().unwrap().len(), 1);

        agent.stop.fire(crate::stop::StopReason::Cancelled);
        assert_eq!(
            answer_to_deliver(&job, &agent, "conv", None, "the answer".into()).await,
            None,
            "a stopped turn delivers nothing"
        );
        assert_eq!(
            fake.request_fingerprints.lock().unwrap().len(),
            1,
            "a turn already stopped spends no transformation call"
        );
    }

    /// A chain step a workspace freeze cut short ends its chain quietly: the step was stopped, not
    /// failed, so its durable record goes (nothing is left `running` for a boot replay to re-drive)
    /// and the caller is told nothing — a failure message here would report work that never failed.
    #[tokio::test]
    #[serial_test::serial(provider, drain, handover_records)]
    async fn a_frozen_chain_step_ends_its_chain_quietly() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let _ = init_global();
        crate::channels::CHANNEL_REGISTRY.get_or_init(crate::channels::ChannelRegistry::default);
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        // The first call is held so the freeze lands while the round is in flight; the tool-call
        // answer sends the loop back to its round top, where the pause is seen.
        let gate = Arc::new(tokio::sync::Notify::new());
        let fake = Arc::new(
            crate::util::test::FakeProvider::new()
                .ok_tool_call("read")
                .ok("never reached")
                .hold_call(1, gate.clone()),
        );
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("frozen_chain_step")
                .to_string_lossy(),
            "frozen_chain_step_ws",
        )
        .await;
        let chain = crate::launch::Chain {
            id: "frozen_step_chain".to_string(),
            task: "draft it".to_string(),
            user: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "gui".to_string(),
            workspace: ws.name.clone(),
            inherited: None,
            current: crate::launch::Step {
                addressee: crate::tools::send::Addressee::WorkerBranch,
                place: None,
                branch: Some("frozen_step".to_string()),
                name: None,
                extract: None,
            },
            step: 1,
            next: Vec::new(),
            suppressed: false,
        };
        let admin =
            crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME.to_owned()).id();
        let mut admin_rx = register_agent(&admin);
        crate::jobs::open_chain_record(&chain)
            .await
            .expect("the chain's record row");

        crate::launch::worker_branch(
            &ws,
            "frozen_step",
            "do the work",
            None,
            None,
            crate::launch::BusyFolder::Chain(&chain),
            None,
            AnsweredFor::Nobody,
            false,
        )
        .await
        .expect("the step is dispatched");
        assert_eq!(
            crate::jobs::chain_has_records(&chain.id, [1]).await,
            Some(true),
            "the queued envelope is the running step's record",
        );

        // The round is in flight: freeze the workspace, then let the held call answer.
        for _ in 0..500 {
            if !fake.request_fingerprints.lock().unwrap().is_empty() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        crate::agent::registry::AGENT_REGISTRY.cancel_by_workspace_pause(&ws.name);
        gate.notify_one();

        for _ in 0..500 {
            if crate::jobs::chain_has_records(&chain.id, [1]).await == Some(false) {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert_eq!(
            crate::jobs::chain_has_records(&chain.id, [1]).await,
            Some(false),
            "the frozen step's record goes, so nothing is left running to re-drive",
        );
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(200), admin_rx.recv())
                .await
                .is_err(),
            "a stopped step delivers nothing — the caller is never told of a failure",
        );
        let (status, reason, _) = crate::util::test::record_row(&chain.id)
            .await
            .expect("the chain's record stands");
        assert_eq!(
            status,
            crate::outcome::Outcome::Stopped.as_str(),
            "the record says the chain was stopped, not failed and not still launched",
        );
        assert_eq!(
            reason.as_deref(),
            Some(crate::agent::PAUSED_REASON),
            "and why",
        );
        unregister_agent(&admin);
    }

    /// The durable worker round — the other kind of chain step — settles the same way: a freeze
    /// that cut it short ends the chain quietly instead of delivering the failure the round would
    /// otherwise report to the caller.
    #[tokio::test]
    #[serial_test::serial(provider, drain, handover_records)]
    async fn a_frozen_worker_round_ends_its_chain_quietly() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let _ = init_global();
        crate::channels::CHANNEL_REGISTRY.get_or_init(crate::channels::ChannelRegistry::default);
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let gate = Arc::new(tokio::sync::Notify::new());
        let fake = Arc::new(
            crate::util::test::FakeProvider::new()
                .ok_tool_call("read")
                .ok("never reached")
                .hold_call(1, gate.clone()),
        );
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("frozen_worker_round")
                .to_string_lossy(),
            "frozen_worker_round_ws",
        )
        .await;
        let chain = crate::launch::Chain {
            id: "frozen_worker_round_chain".to_string(),
            task: "draft it".to_string(),
            user: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "gui".to_string(),
            workspace: ws.name.clone(),
            inherited: None,
            current: crate::launch::Step::worker(),
            step: 1,
            next: Vec::new(),
            suppressed: false,
        };
        let admin =
            crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME.to_owned()).id();
        let mut admin_rx = register_agent(&admin);
        crate::jobs::open_chain_record(&chain)
            .await
            .expect("the chain's record row");

        crate::tools::chain::dispatch(&chain, "do the work", &ws, AnsweredFor::Nobody)
            .await
            .expect("the step is dispatched");
        assert_eq!(
            crate::jobs::chain_has_records(&chain.id, [1]).await,
            Some(true),
            "the round's rows are the running step's record",
        );

        // The round is in flight: freeze the workspace, then let the held call answer.
        for _ in 0..500 {
            if !fake.request_fingerprints.lock().unwrap().is_empty() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        crate::agent::registry::AGENT_REGISTRY.cancel_by_workspace_pause(&ws.name);
        gate.notify_one();

        for _ in 0..500 {
            if crate::jobs::chain_has_records(&chain.id, [1]).await == Some(false) {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert_eq!(
            crate::jobs::chain_has_records(&chain.id, [1]).await,
            Some(false),
            "the frozen step's record goes, so nothing is left running to re-drive",
        );
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(200), admin_rx.recv())
                .await
                .is_err(),
            "a stopped step delivers nothing — the caller is never told of a failure",
        );
        let (status, reason, _) = crate::util::test::record_row(&chain.id)
            .await
            .expect("the chain's record stands");
        assert_eq!(
            status,
            crate::outcome::Outcome::Stopped.as_str(),
            "the record says the chain was stopped, not failed and not still launched",
        );
        assert_eq!(
            reason.as_deref(),
            Some(crate::agent::PAUSED_REASON),
            "and why",
        );
        unregister_agent(&admin);
    }

    /// A freeze that lands before a turn starts still reaches it: the run reads the pause live at
    /// its own start, delivers the paused-turn notice, and keeps the envelope and its record — so
    /// the message is answered when the workspace is resumed instead of the turn writing a frozen
    /// tree.
    #[tokio::test]
    #[serial_test::serial(provider, drain, handover_records)]
    async fn a_turn_dispatched_after_a_freeze_delivers_the_paused_notice() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let _ = init_global();
        crate::channels::CHANNEL_REGISTRY.get_or_init(crate::channels::ChannelRegistry::default);
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = Arc::new(crate::util::test::FakeProvider::new().ok("never reached"));
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("frozen_before_turn")
                .to_string_lossy(),
            "frozen_before_turn_ws",
        )
        .await;
        // The freeze is already in force when the turn is dequeued: no agent is registered yet, so
        // `cancel_by_workspace_pause` has nothing to reach.
        crate::workspace::store()
            .conn
            .execute(
                "UPDATE workspaces SET paused = 1 WHERE name = ?1",
                crate::db::params![ws.name.as_str()],
            )
            .await
            .expect("freeze the workspace");

        let agent_id = format!("frozen_turn_{}", crate::generate_suffix());
        let mut job = make_job(Role::Worker, &ws.name, "admin", "gui");
        job.pending_job_id = Some("frozen_before_turn_job".to_string());
        crate::jobs::open_handover_record("frozen_before_turn_job", &job, &agent_id)
            .await
            .expect("the handover's record row");
        persist_pending(&job, "frozen_before_turn_job".to_string())
            .await
            .expect("the handover's envelope");

        // Nothing is registered yet, so this route starts the agent's consumer — the freeze is
        // already in force when its first turn is dequeued.
        route(&agent_id, job);

        let notice = crate::prompt::load_prompt("paused_turn.md")
            .trim()
            .to_string();
        let mut delivered = false;
        for _ in 0..500 {
            let found = crate::channels::chat_history::store()
                .conn
                .query_optional(
                    "SELECT 1 FROM chat_history WHERE workspace = ?1 AND content = ?2 LIMIT 1",
                    crate::db::params![ws.name.as_str(), notice.as_str()],
                    |_| Ok::<(), anyhow::Error>(()),
                )
                .await
                .expect("read the chat history");
            if found.is_some() {
                delivered = true;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert!(delivered, "the paused-turn notice reaches the owner");
        assert!(
            !fake.ran_turn(&agent_id),
            "a frozen turn never reaches the model",
        );
        let kept = crate::session::store()
            .conn
            .query_optional(
                "SELECT 1 FROM pending_jobs WHERE id = ?1 LIMIT 1",
                crate::db::params!["frozen_before_turn_job"],
                |_| Ok::<(), anyhow::Error>(()),
            )
            .await
            .expect("read the envelope")
            .is_some();
        assert!(kept, "the envelope stays for the resume");
        let (status, _, _) = crate::util::test::record_row("frozen_before_turn_job")
            .await
            .expect("the record stands");
        assert_eq!(
            status,
            crate::outcome::Outcome::Running.as_str(),
            "the record is kept too — nothing failed"
        );
        // The consumer this route started has nothing left to answer: drop its entry so the loop
        // exits instead of waiting on a sender for the rest of the run.
        if let Some(map) = ROUTER.get() {
            map.write().unwrap_poison().remove(&agent_id);
        }
    }

    /// A freeze refuses an ordinary writer's turn and admits the Manager's: the notice that
    /// explains the pause is a Manager turn delivered into the frozen workspace, so a gate that
    /// refused every role would drop the explanation forever.
    #[tokio::test]
    #[serial_test::serial(provider, drain, handover_records)]
    async fn a_paused_workspace_refuses_a_worker_turn_and_admits_the_manager() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let _ = init_global();
        crate::channels::CHANNEL_REGISTRY.get_or_init(crate::channels::ChannelRegistry::default);
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = Arc::new(crate::util::test::FakeProvider::new().ok("the answer"));
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("paused_roles")
                .to_string_lossy(),
            "paused_roles_ws",
        )
        .await;
        crate::workspace::store()
            .conn
            .execute(
                "UPDATE workspaces SET paused = 1 WHERE name = ?1",
                crate::db::params![ws.name.as_str()],
            )
            .await
            .expect("freeze the workspace");

        // A worker turn is refused before it reaches the model, and told why.
        let worker = format!("paused_worker_{}", crate::generate_suffix());
        let mut job = make_job(Role::Worker, &ws.name, "admin", "gui");
        job.content = "do the work".to_string();
        route(&worker, job);
        let notice = crate::prompt::load_prompt("paused_turn.md")
            .trim()
            .to_string();
        let mut told = false;
        for _ in 0..500 {
            let found = crate::channels::chat_history::store()
                .conn
                .query_optional(
                    "SELECT 1 FROM chat_history WHERE workspace = ?1 AND content = ?2 LIMIT 1",
                    crate::db::params![ws.name.as_str(), notice.as_str()],
                    |_| Ok::<(), anyhow::Error>(()),
                )
                .await
                .expect("read the chat history");
            if found.is_some() {
                told = true;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert!(told, "a refused worker turn is told why");
        assert!(
            !fake.ran_turn(&worker),
            "a frozen worker turn never reaches the model",
        );

        // The Manager's own triage is the one exemption: the pause notice is one of its turns.
        let manager = format!("paused_manager_{}", crate::generate_suffix());
        let mut job = make_job(Role::Manager, &ws.name, "admin", "gui");
        job.content = "why is this workspace paused?".to_string();
        route(&manager, job);
        let mut ran = false;
        for _ in 0..500 {
            if fake.ran_turn(&manager) {
                ran = true;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert!(ran, "the Manager's triage is the freeze's one exemption");

        if let Some(map) = ROUTER.get() {
            let mut map = map.write().unwrap_poison();
            map.remove(&worker);
            map.remove(&manager);
        }
    }

    /// A chain step dequeued into a frozen workspace ends its chain quietly: the step was stopped,
    /// not failed, so its record goes and nothing is left `launched` for a replay that only runs at
    /// boot — and the caller is told nothing.
    #[tokio::test]
    #[serial_test::serial(provider, drain, handover_records)]
    async fn a_chain_step_dequeued_into_a_freeze_ends_its_chain_quietly() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let _ = init_global();
        crate::channels::CHANNEL_REGISTRY.get_or_init(crate::channels::ChannelRegistry::default);
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = Arc::new(crate::util::test::FakeProvider::new().ok("never reached"));
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("frozen_queued_chain")
                .to_string_lossy(),
            "frozen_queued_chain_ws",
        )
        .await;
        crate::workspace::store()
            .conn
            .execute(
                "UPDATE workspaces SET paused = 1 WHERE name = ?1",
                crate::db::params![ws.name.as_str()],
            )
            .await
            .expect("freeze the workspace");
        let chain = crate::launch::Chain {
            id: "queued_step_chain".to_string(),
            task: "draft it".to_string(),
            user: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "gui".to_string(),
            workspace: ws.name.clone(),
            inherited: None,
            current: crate::launch::Step {
                addressee: crate::tools::send::Addressee::WorkerBranch,
                place: None,
                branch: Some("queued_step".to_string()),
                name: None,
                extract: None,
            },
            step: 1,
            next: Vec::new(),
            suppressed: false,
        };
        crate::jobs::open_chain_record(&chain)
            .await
            .expect("the chain's record row");

        // The step's envelope as the dispatch leaves it: its record id, its launch carrying the
        // chain, aimed at the branch's conversation.
        let branch = crate::address::AgentAddress::WorkerBranch {
            branch: "queued_step".to_string(),
        }
        .id();
        let mut job = make_job(Role::Worker, &ws.name, crate::users::ADMIN_USER_NAME, "gui");
        job.content = "do the work".to_string();
        job.custom_role = Some(crate::Launch {
            role: Role::Worker,
            name: String::new(),
            identifier: None,
            prompt: String::new(),
            tools: Vec::new(),
            agent_id: branch.clone(),
            reply_to: None,
            chain: Some(Box::new(chain.clone())),
            extract: None,
        });
        let record = crate::launch::record_id(&chain.id, 1);
        job.pending_job_id = Some(record.clone());
        persist_pending(&job, record.clone())
            .await
            .expect("the step's envelope");
        route(&branch, job);

        let mut stopped = false;
        for _ in 0..500 {
            if crate::jobs::chain_has_records(&chain.id, [1]).await == Some(false) {
                stopped = true;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert!(stopped, "the queued step's record goes");
        let (status, reason, _) = crate::util::test::record_row(&chain.id)
            .await
            .expect("the chain's record stands");
        assert_eq!(
            status,
            crate::outcome::Outcome::Stopped.as_str(),
            "the chain was stopped, not failed and not left launched",
        );
        assert_eq!(
            reason.as_deref(),
            Some(crate::agent::PAUSED_REASON),
            "and why",
        );
        assert!(!fake.ran_turn(&branch), "the step never reached the model");
        // The envelope went with the chain, so nothing is left for the boot replay.
        let kept = crate::session::store()
            .conn
            .query_optional(
                "SELECT 1 FROM pending_jobs WHERE id = ?1 LIMIT 1",
                crate::db::params![record.as_str()],
                |_| Ok::<(), anyhow::Error>(()),
            )
            .await
            .expect("read the envelope")
            .is_some();
        assert!(!kept, "the step's envelope goes with its chain");
        if let Some(map) = ROUTER.get() {
            map.write().unwrap_poison().remove(&branch);
        }
    }

    #[tokio::test]
    async fn test_route_creates_consumer_entry() {
        let _ = init_global();
        let id = "_test_ua_creates_entry";

        route(id, make_job(Role::Assistant, "", "", ""));

        let map = ROUTER.get().unwrap();
        let guard = map.read().unwrap_poison();
        assert!(guard.contains_key(id));
        drop(guard);

        let map = ROUTER.get().unwrap();
        let mut guard = map.write().unwrap_poison();
        guard.remove(id);
    }

    /// The consumer exits when the channel's last sender is dropped, and its cleanup
    /// wrapper removes the router entry: a dummy sender is re-inserted after the drop so
    /// the removal proves the wrapper ran.
    #[tokio::test]
    async fn test_consumer_loop_exits_gracefully_on_sender_drop() {
        let _ = init_global();
        let id = "_test_ua_on_close";

        route(id, make_job(Role::Assistant, "", "", ""));

        assert!(
            ROUTER
                .get()
                .unwrap()
                .read()
                .unwrap_poison()
                .contains_key(id),
            "consumer should be registered after first route",
        );

        // Remove and drop the ONLY sender — this closes the channel.
        let dropped_tx = ROUTER
            .get()
            .unwrap()
            .write()
            .unwrap_poison()
            .remove(id)
            .expect("sender should exist");
        drop(dropped_tx);

        // A dummy sender for the cleanup wrapper to remove once the consumer exits.
        let (dummy_tx, _) = mpsc::unbounded_channel::<AgentJob>();
        ROUTER.get().unwrap().write().unwrap_poison().insert(
            id.to_string(),
            Consumer {
                jobs: dummy_tx,
                urgent: Arc::new(UrgentArrivals::default()),
            },
        );

        let deadline = tokio::time::Instant::now() + tokio::time::Duration::from_secs(2);
        let mut cleaned_up = false;
        while tokio::time::Instant::now() < deadline {
            if !ROUTER
                .get()
                .unwrap()
                .read()
                .unwrap_poison()
                .contains_key(id)
            {
                cleaned_up = true;
                break;
            }
            tokio::time::sleep(tokio::time::Duration::from_millis(10)).await;
        }

        assert!(
            cleaned_up,
            "consumer should have exited and its cleanup wrapper should have removed the entry",
        );
    }

    /// A path that is a managed workspace's own folder resolves to that workspace, not to a
    /// path-named area over the same tree, so a launch by path keeps its notes, pause state
    /// and search engine.
    #[tokio::test]
    #[serial_test::serial(provider)]
    async fn test_resolve_workspace_path_of_managed_workspace() {
        crate::util::test::init_management_test_stores().await;
        let dir = tempfile::tempdir().expect("create temp dir");
        let canonical = std::fs::canonicalize(dir.path()).expect("canonicalize temp dir");
        // The spelling `workspace::add` writes: canonical, trailing separator.
        let stored = format!(
            "{}{}",
            canonical.to_string_lossy(),
            std::path::MAIN_SEPARATOR
        );
        crate::util::test::create_test_workspace(&stored, "path_resolved_ws").await;

        let resolved = crate::users::resolve_workspace(&dir.path().to_string_lossy())
            .await
            .expect("resolve should succeed")
            .expect("a folder that is a managed workspace resolves");

        assert_eq!(resolved.name, "path_resolved_ws");
    }

    /// Unique to these delivery tests, so the spy never collides with a real channel a parallel
    /// test of a transport may have registered.
    const TEST_SPY_CHANNEL: &str = "__test_spy_channel";

    async fn setup_response_test_infra() {
        crate::util::test::init_management_test_stores().await;
        let _ = crate::channels::CHANNEL_REGISTRY.set(crate::channels::ChannelRegistry::default());
        let (gui_channel, _gui_tx) = GuiChannel::new();
        crate::channels::channel_registry().register(Arc::new(gui_channel));
    }

    // The broadcast outcome is asserted through the spy channel below: the real transports
    // are no-ops at this level, so a path that only "completes without panic" proves nothing.

    /// The reply reaches every channel the user is bound to, whatever channel the job
    /// originated on.
    #[tokio::test]
    #[serial_test::serial(provider)]
    async fn test_deliver_single_user_broadcasts_to_all_bindings() {
        setup_response_test_infra().await;

        let store = crate::users::USER_STORE.get().unwrap();
        store
            .bind_channel("admin", "gui", "admin")
            .await
            .expect("bind admin to gui channel");

        // Register a spy channel under a unique name so it is always ours.
        let (spy, sent) = crate::util::test::SpyChannel::new(TEST_SPY_CHANNEL);
        crate::channels::channel_registry().register(Arc::new(spy) as Arc<dyn Channel>);
        store
            .bind_channel("admin", TEST_SPY_CHANNEL, "admin")
            .await
            .expect("bind admin to spy channel");

        let user = resolve_single_user("admin").await.unwrap();

        let job = AgentJob {
            content: "hello".to_string(),
            workspace_name: "default".to_string(),
            user_name: "admin".to_string(),
            channel: "gui".to_string(),
            kind: MessageKind::UserMessage,
            role: Role::Assistant,
            reply_target: None,
            pending_job_id: None,
            pause_notice_id: None,
            originating_workspace: None,
            custom_role: None,
            reply_to_custom: None,
            urgent: false,
            extract: None,
            suppressed: false,
        };

        deliver_single_user_response(
            "broadcast to all bindings",
            &user,
            &job,
            &Role::Assistant,
            &[],
        )
        .await;

        let captured = sent.lock().unwrap_poison();
        assert!(
            !captured.is_empty(),
            "spy channel should have captured at least one broadcast send",
        );
    }

    /// A refused marker is announced once to the conversation that wrote it: the note names the
    /// marker and its reason and carries the conversation's own workspace and relayed origin. A
    /// repeat of the same target is recorded by the transport and not announced again.
    #[tokio::test]
    #[serial_test::serial(provider)]
    async fn a_refused_marker_is_announced_once_to_the_conversation_that_wrote_it() {
        let _ = init_global();
        let user = format!("_media_note_{}", crate::generate_suffix());
        let workspace = crate::users::personal_workspace_name(&user);
        let agent_id = user_message_agent_id(&user, Role::Assistant, &workspace);
        let mut rx = register_agent(&agent_id);
        let mut job = make_job(Role::Assistant, &workspace, &user, "gui");
        job.originating_workspace = Some("project".to_string());
        let failure = RefusedMarker::new("[FILE:generated/report.pdf]", "file not found.");

        announce_refused_attachments(&job, vec![failure.clone()], Delivery::Arrived);

        let notice = rx.try_recv().expect("the conversation is told");
        assert!(notice.content.contains("[FILE:generated/report.pdf]"));
        assert!(notice.content.contains("file not found."));
        assert_eq!(notice.workspace_name, workspace);
        assert_eq!(notice.originating_workspace.as_deref(), Some("project"));

        announce_refused_attachments(&job, vec![failure], Delivery::Arrived);
        assert!(
            rx.try_recv().is_err(),
            "a target already announced is not announced again"
        );

        forget_announced_media_failures(&agent_id);
        unregister_agent(&agent_id);
    }

    /// A transport that refuses the markers it was given and, with `failure`, reports the send as
    /// failed after delivering (or not delivering) the body — every result a note has to survive.
    struct RefusingChannel {
        name: &'static str,
        refused: Vec<RefusedMarker>,
        /// `Some(delivered)`: the send failed, and the body did or did not reach the owner first.
        failure: Option<bool>,
    }

    #[async_trait::async_trait]
    impl Channel for RefusingChannel {
        async fn send(&self, _message: &SendMessage) -> Result<SendOutcome, SendFailure> {
            if let Some(delivered) = self.failure {
                return Err(SendFailure::new(anyhow::anyhow!("transport down"))
                    .delivered(delivered)
                    .refused(self.refused.clone()));
            }
            Ok(SendOutcome::refused(self.refused.clone()))
        }

        async fn listen(
            &self,
            _tx: tokio::sync::mpsc::Sender<ChannelMessage>,
        ) -> anyhow::Result<()> {
            Ok(())
        }

        fn name(&self) -> &'static str {
            self.name
        }

        /// The account is bound to this channel with a reply target, so the channel addresses it —
        /// a double that resolved nothing would be skipped before its refusals ever happened.
        fn resolve_recipient(&self, _user_name: &str, reply_target: &str) -> Option<String> {
            Some(reply_target.to_string())
        }
    }

    /// A refused marker travels from the send result to the note the conversation receives, and the
    /// note says what happened to the reply: it arrived without the attachment, or it never arrived.
    #[tokio::test]
    #[serial_test::serial(provider)]
    async fn a_refused_marker_reaches_the_note_whatever_the_send_did() {
        setup_response_test_infra().await;

        for (spy_name, failure, phrase) in [
            ("__test_refusing_channel", None, "reached the owner without"),
            (
                "__test_failing_after_body_channel",
                Some(true),
                "reached the owner without",
            ),
            (
                "__test_failing_channel",
                Some(false),
                "did not receive that reply",
            ),
        ] {
            crate::channels::channel_registry().register(Arc::new(RefusingChannel {
                name: spy_name,
                refused: vec![RefusedMarker::new(
                    "[FILE:generated/report.pdf]",
                    "file not found.",
                )],
                failure,
            }) as Arc<dyn Channel>);

            let user_name = format!("_media_join_{}", crate::generate_suffix());
            let workspace = crate::users::personal_workspace_name(&user_name);
            let agent_id = user_message_agent_id(&user_name, Role::Assistant, &workspace);
            let mut rx = register_agent(&agent_id);
            let job = make_job(Role::Assistant, &workspace, &user_name, "gui");
            let user = crate::users::UserRecord {
                name: user_name.clone(),
                selected_workspace: None,
                granted_tools: Vec::new(),
                channels: vec![crate::users::ChannelBinding {
                    channel: spy_name.to_string(),
                    identifier: user_name.clone(),
                    reply_target: Some("chat-1".to_string()),
                }],
            };

            deliver_single_user_response(
                "Here it is [FILE:generated/report.pdf]",
                &user,
                &job,
                &Role::Assistant,
                &[],
            )
            .await;

            let note = rx.try_recv().expect("the conversation is told");
            assert!(note.content.contains("[FILE:generated/report.pdf]"));
            assert!(note.content.contains("file not found."));
            assert!(note.content.contains(phrase), "{}", note.content);

            unregister_agent(&agent_id);
            forget_announced_media_failures(&agent_id);
        }
    }

    /// A conversation's announcement memory ends with its session: after the session is deleted,
    /// the same failure is news again to the new conversation.
    #[tokio::test]
    #[serial_test::serial(provider)]
    async fn a_deleted_session_is_told_about_the_same_failure_again() {
        setup_response_test_infra().await;

        let user = format!("_media_life_{}", crate::generate_suffix());
        let workspace = crate::users::personal_workspace_name(&user);
        let agent_id = user_message_agent_id(&user, Role::Assistant, &workspace);
        let mut rx = register_agent(&agent_id);
        let job = make_job(Role::Assistant, &workspace, &user, "gui");
        let failure = RefusedMarker::new("[FILE:generated/report.pdf]", "file not found.");

        announce_refused_attachments(&job, vec![failure.clone()], Delivery::Arrived);
        rx.try_recv().expect("the conversation is told");

        announce_refused_attachments(&job, vec![failure.clone()], Delivery::Arrived);
        assert!(rx.try_recv().is_err(), "a repeat is not announced");

        crate::session::store()
            .delete(&agent_id)
            .await
            .expect("delete the session");

        announce_refused_attachments(&job, vec![failure], Delivery::Arrived);
        assert!(rx.try_recv().is_ok(), "a new conversation is told again");

        unregister_agent(&agent_id);
        forget_announced_media_failures(&agent_id);
    }

    /// A Manager response persists one durable `<manager-message>` envelope for the admin's
    /// personal Assistant, carrying the FULL untruncated response with the source workspace
    /// in `originating_workspace` and in the envelope attribute. Empty responses persist
    /// nothing. Cleans up the row it created so boot replay never sees it.
    #[tokio::test]
    #[serial_test::serial(provider)]
    async fn manager_notify_delivers_to_admin_assistant() {
        setup_response_test_infra().await;
        let target =
            crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME.to_owned()).id();

        // Snapshot existing rows so cleanup removes ONLY rows this test created.
        let before: HashSet<String> = crate::jobs::list_pending_jobs(&crate::session::store().conn)
            .await
            .expect("list pending")
            .into_iter()
            .map(|r| r.id)
            .collect();

        // Empty response: nothing persisted.
        route_manager_notify("", "team_ws").await;
        // Real response: one durable envelope with the full content.
        let response = "FULL RESPONSE BODY — must survive verbatim §1 ✓";
        route_manager_notify(response, "team_ws").await;

        let conn = &crate::session::store().conn;
        let pending = crate::jobs::list_pending_jobs(conn)
            .await
            .expect("list pending");
        // Scoped to the rows this test created: the global store is written by parallel
        // tests too, so a bare count for the target session would include other tests' rows.
        let matching: Vec<_> = pending
            .iter()
            .filter(|r| r.target_agent_id == target && !before.contains(&r.id))
            .collect();
        assert_eq!(
            matching.len(),
            1,
            "exactly one notify row for the admin's assistant"
        );
        let deserialized: AgentJob =
            serde_json::from_str(&matching[0].envelope).expect("envelope deserializes to AgentJob");
        assert_eq!(deserialized.kind, MessageKind::ManagerNotify);
        assert_eq!(
            deserialized.workspace_name,
            crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME)
        );
        assert_eq!(deserialized.user_name, crate::users::ADMIN_USER_NAME);
        assert_eq!(
            deserialized.originating_workspace.as_deref(),
            Some("team_ws"),
            "the relayed job must name the source workspace so its [FILE:...] \
             markers stay authorized"
        );
        assert!(
            deserialized
                .content
                .contains("<manager-message workspace=\"team_ws\">")
                && deserialized.content.contains(response),
            "envelope must carry the source workspace and the FULL response: {}",
            deserialized.content
        );

        // Pre-unification ManagerReply rows must stay replayable (serde alias).
        let legacy: AgentJob = serde_json::from_str(
            r#"{"content":"<manager-reply workspace=\"old_ws\">hi</manager-reply>","workspace_name":"personal:alice","user_name":"alice","channel":"gui","kind":"ManagerReply","role":"Assistant","reply_target":null}"#,
        )
        .expect("legacy ManagerReply row deserializes");
        assert_eq!(legacy.kind, MessageKind::ManagerNotify);
        assert_eq!(
            legacy.originating_workspace, None,
            "a legacy row without the field must default to no originating workspace"
        );

        for row in pending.iter().filter(|r| !before.contains(&r.id)) {
            crate::jobs::delete_pending_job(conn, &row.id)
                .await
                .expect("delete pending row");
        }
    }

    #[tokio::test]
    async fn test_register_agent_try_route_found() {
        let _ = init_global();
        let agent_id = "_test_register_agent_found";

        let _rx = register_agent(agent_id);
        let job = make_job(Role::Assistant, "hello", "user", "gui");
        assert!(
            try_route(agent_id, job),
            "try_route should return true for a registered agent",
        );

        unregister_agent(agent_id);
    }

    #[tokio::test]
    async fn test_try_route_agent_not_found() {
        let _ = init_global();
        let agent_id = "_test_try_route_not_found";

        let job = make_job(Role::Assistant, "hello", "user", "gui");
        assert!(
            !try_route(agent_id, job),
            "try_route should return false for an unregistered agent",
        );
    }

    #[tokio::test]
    async fn test_try_route_receiver_dropped() {
        let _ = init_global();
        let agent_id = "_test_try_route_dropped";

        let rx = register_agent(agent_id);
        drop(rx);

        let job = make_job(Role::Assistant, "hello", "user", "gui");
        assert!(
            !try_route(agent_id, job),
            "try_route should return false when receiver is dropped",
        );

        unregister_agent(agent_id);
    }

    #[tokio::test]
    async fn test_unregister_agent_removes_entry() {
        let _ = init_global();
        let agent_id = "_test_unregister_agent_removes";

        let _rx = register_agent(agent_id);
        unregister_agent(agent_id);

        let job = make_job(Role::Assistant, "hello", "user", "gui");
        assert!(
            !try_route(agent_id, job),
            "try_route should return false after unregister_agent",
        );
    }

    /// A custom role's answer is an internal envelope for the admin's personal Assistant —
    /// never the owner's channels — persisted as one durable `<custom-role-message>` row
    /// naming the folder the launch ran in, so a marker in it can be relayed out. Cleans up
    /// the row it created.
    #[tokio::test]
    #[serial_test::serial(provider)]
    async fn custom_role_notify_targets_the_admin_assistant() {
        setup_response_test_infra().await;
        let conn = &crate::session::store().conn;
        let target =
            crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME.to_owned()).id();

        let before: HashSet<String> = crate::jobs::list_pending_jobs(conn)
            .await
            .expect("list pending")
            .into_iter()
            .map(|r| r.id)
            .collect();

        // One durable envelope for a finished role.
        route_custom_role_message(
            "the answer",
            "reviewer",
            "/data/proj",
            Some("feature"),
            None,
        )
        .await;

        let pending = crate::jobs::list_pending_jobs(conn)
            .await
            .expect("list pending");
        let matching: Vec<_> = pending
            .iter()
            .filter(|r| r.target_agent_id == target && !before.contains(&r.id))
            .collect();
        assert_eq!(
            matching.len(),
            1,
            "exactly one notify row for the admin's assistant"
        );
        let job: AgentJob =
            serde_json::from_str(&matching[0].envelope).expect("envelope deserializes to AgentJob");
        assert_eq!(job.kind, MessageKind::CustomRoleNotify);
        assert_eq!(job.role, Role::Assistant);
        assert_eq!(job.user_name, crate::users::ADMIN_USER_NAME);
        assert!(
            job.custom_role.is_none(),
            "the notify job carries no branch launch of its own"
        );
        assert_eq!(
            job.originating_workspace.as_deref(),
            Some("/data/proj"),
            "the folder the launch ran in is the answer's file-delivery root"
        );
        assert_eq!(crate::jobs::envelope_target(&job), target);
        assert!(
            job.content.starts_with(
                "<custom-role-message role=\"reviewer\" workspace=\"/data/proj\" branch=\"feature\">"
            ) && job.content.contains("the answer"),
            "the envelope names the role, the folder and the branch, and carries \
             the answer: {}",
            job.content
        );

        for row in pending.iter().filter(|r| !before.contains(&r.id)) {
            crate::jobs::delete_pending_job(conn, &row.id)
                .await
                .expect("delete pending row");
        }
    }

    /// The `<worker-report>` envelope names the folder PATH the turn ran in (never the
    /// branch's durable address) and its `branch` when named, and the delivered job carries
    /// NO `originating_workspace` — no `[FILE:...]` root the single run lacks.
    #[tokio::test]
    #[serial_test::serial(provider)]
    async fn worker_branch_report_matches_the_single_run_shape() {
        setup_response_test_infra().await;

        let before: HashSet<String> = crate::jobs::list_pending_jobs(&crate::session::store().conn)
            .await
            .expect("list pending")
            .into_iter()
            .map(|r| r.id)
            .collect();

        let launch = crate::Launch {
            role: Role::Worker,
            name: String::new(),
            identifier: Some("feature".to_string()),
            prompt: String::new(),
            tools: Vec::new(),
            agent_id: crate::address::AgentAddress::worker_branch("feature".to_owned()).id(),
            reply_to: None,
            chain: None,
            extract: None,
        };
        // The branch's durable ADDRESS (what a folder-less branch records) — the
        // report must name the resolved folder path instead of it.
        let mut job = make_job(Role::Worker, "personal:admin", "admin", "gui");
        job.custom_role = Some(launch.clone());

        let assistant_agent =
            crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME.to_owned()).id();
        let mut assistant_rx = register_agent(&assistant_agent);
        let mut branch_rx = register_agent(&launch.agent_id);

        // No asking custom role: the report lands in the admin's Assistant session.
        route_worker_branch_message("did the thing", &launch, "/data/folder").await;
        let delivered = assistant_rx
            .try_recv()
            .expect("the report is delivered to the admin's assistant");
        assert_eq!(delivered.kind, MessageKind::ImplementResult);
        assert!(
            delivered
                .content
                .contains("<worker-report folder=\"/data/folder\" branch=\"feature\">"),
            "the report names the folder PATH and the branch: {}",
            delivered.content
        );
        assert!(
            !delivered.content.contains("personal:admin"),
            "the branch's durable address must never stand in for the folder path: {}",
            delivered.content
        );
        assert!(
            delivered.originating_workspace.is_none(),
            "a worker report carries no extra file-delivery root: {:?}",
            delivered.originating_workspace
        );

        // A folder name carrying a quote or angle bracket cannot deform the envelope: the
        // three characters that could end the attribute are escaped.
        route_worker_branch_message("did the thing", &launch, "/data/we\"ird<dir>").await;
        let hostile = assistant_rx
            .try_recv()
            .expect("the report is delivered to the admin's assistant");
        assert!(
            hostile.content.starts_with(
                "<worker-report folder=\"/data/we&quot;ird&lt;dir&gt;\" branch=\"feature\">"
            ),
            "a model-chosen folder must not be able to deform the envelope: {}",
            hostile.content
        );

        // An ordinary name that happens to carry an apostrophe or an ampersand
        // is NOT distorted: the model is told a folder it can hand back.
        route_worker_branch_message("did the thing", &launch, "/data/o'brien & co").await;
        let ordinary = assistant_rx
            .try_recv()
            .expect("the report is delivered to the admin's assistant");
        assert!(
            ordinary
                .content
                .starts_with("<worker-report folder=\"/data/o'brien & co\" branch=\"feature\">"),
            "a folder name must read back as the folder it names: {}",
            ordinary.content
        );

        // An asking custom role's branch: same shape, no extra root. The asker travels on
        // the LAUNCH, its single carrier, which is what the report reads.
        let asking = crate::Launch {
            reply_to: Some(Box::new(Asker {
                launch: launch.clone(),
                workspace: "role_ws".to_string(),
            })),
            ..launch.clone()
        };
        route_worker_branch_message("did the thing again", &asking, "/data/folder").await;
        let re_delivered = branch_rx
            .try_recv()
            .expect("the report re-enters the asking branch");
        assert_eq!(re_delivered.workspace_name, "role_ws");
        assert!(
            re_delivered.originating_workspace.is_none(),
            "the asking-branch arm carries no extra file-delivery root either: {:?}",
            re_delivered.originating_workspace
        );

        unregister_agent(&assistant_agent);
        unregister_agent(&launch.agent_id);

        let pending = crate::jobs::list_pending_jobs(&crate::session::store().conn)
            .await
            .expect("list pending");
        for row in pending.iter().filter(|r| !before.contains(&r.id)) {
            crate::jobs::delete_pending_job(&crate::session::store().conn, &row.id)
                .await
                .expect("delete pending row");
        }
    }

    /// A user with no row still gets the reply: sent through the originating channel and
    /// persisted under the seeded user, so an unregistered sender is never silently dropped.
    #[tokio::test]
    #[serial_test::serial(provider)]
    async fn test_deliver_unregistered_user_response() {
        // Its own channel name: the registry is process-global, so sharing the
        // other delivery test's spy would route the reply to whichever spy
        // registered last.
        let spy_name = "__test_spy_unregistered_user";
        setup_response_test_infra().await;
        let (spy, sent) = crate::util::test::SpyChannel::new(spy_name);
        crate::channels::channel_registry().register(Arc::new(spy) as Arc<dyn Channel>);

        let job = AgentJob {
            content: "hello from unregistered user".to_string(),
            workspace_name: "default".to_string(),
            user_name: "unregistered_alice".to_string(),
            channel: spy_name.to_string(),
            kind: MessageKind::UserMessage,
            role: Role::Assistant,
            reply_target: Some("chat_123".to_string()),
            pending_job_id: None,
            pause_notice_id: None,
            originating_workspace: None,
            custom_role: None,
            reply_to_custom: None,
            urgent: false,
            extract: None,
            suppressed: false,
        };

        deliver_unregistered_user_response(
            "response to unregistered user",
            &job,
            &Role::Assistant,
            &[],
        )
        .await;

        let captured = sent.lock().unwrap_poison();
        assert!(
            captured.iter().any(|msg| msg.recipient == "chat_123"
                && msg.content.contains("response to unregistered user")),
            "the reply must reach the originating channel's reply target, got: {captured:?}"
        );
    }

    /// A custom role's answer returns to the agent that launched it, and only falls back to the
    /// owner's Assistant when nothing launched it or its launcher is gone. The owner no longer
    /// sees a role-to-role answer.
    #[tokio::test]
    #[serial_test::serial(provider)]
    async fn a_roles_answer_returns_to_the_role_that_launched_it() {
        setup_response_test_infra().await;
        crate::custom_role::create(
            "briefer",
            "you brief",
            &[],
            crate::custom_role::CustomRoleBehavior::Continuous,
        )
        .await
        .expect("create the asking role");
        let asker_launch = crate::Launch {
            role: Role::Custom,
            name: "briefer".to_string(),
            identifier: None,
            prompt: "you brief".to_string(),
            tools: Vec::new(),
            agent_id: crate::address::AgentAddress::custom_role("briefer", None).id(),
            reply_to: None,
            chain: None,
            extract: None,
        };
        let asker = Asker {
            launch: asker_launch.clone(),
            workspace: crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME),
        };
        let mut asker_rx = register_agent(&asker_launch.agent_id);
        let admin =
            crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME.to_owned()).id();
        let mut admin_rx = register_agent(&admin);

        // The role's answer was produced in its own folder, which travels with the envelope: a
        // `[FILE:]` marker in it is validated there, not against the asking branch's folder.
        let produced_in = "personal:editor_place";
        route_custom_role_message("the answer", "editor", produced_in, None, Some(&asker)).await;

        let job = tokio::time::timeout(std::time::Duration::from_secs(2), asker_rx.recv())
            .await
            .expect("the launcher receives the answer")
            .expect("the answer envelope");
        assert!(job.content.contains("the answer"));
        assert_eq!(
            job.originating_workspace.as_deref(),
            Some(produced_in),
            "the folder the answer was produced in rides with it"
        );
        assert_eq!(job.workspace_name, asker.workspace);
        assert!(
            admin_rx.try_recv().is_err(),
            "the owner no longer sees an intermediate answer"
        );
        unregister_agent(&asker_launch.agent_id);
        unregister_agent(&admin);

        // A launcher whose record is gone falls back to the owner's Assistant.
        let ghost = Asker {
            launch: crate::Launch {
                name: "ghost_role".to_string(),
                ..asker_launch
            },
            workspace: asker.workspace,
        };
        let mut job = make_job(Role::Custom, "personal:admin", "admin", "gui");
        job.custom_role = Some(crate::Launch {
            reply_to: Some(Box::new(ghost)),
            ..job.custom_role.unwrap_or_else(|| crate::Launch {
                role: Role::Custom,
                name: "editor".to_string(),
                identifier: None,
                prompt: String::new(),
                tools: Vec::new(),
                agent_id: crate::address::AgentAddress::custom_role("editor", None).id(),
                reply_to: None,
                chain: None,
                extract: None,
            })
        });
        assert!(
            asker_of(&job).await.is_none(),
            "a deleted launcher falls back to the owner's Assistant"
        );

        // A launcher whose conversation was purged (a one-off run after its TTL) has nowhere to
        // receive the answer either, so it falls back the same way.
        let mut job = make_job(Role::Custom, "personal:admin", "admin", "gui");
        job.custom_role = Some(crate::Launch {
            role: Role::Custom,
            name: "editor".to_string(),
            identifier: None,
            prompt: String::new(),
            tools: Vec::new(),
            agent_id: crate::address::AgentAddress::custom_role("editor", None).id(),
            reply_to: Some(Box::new(Asker {
                launch: crate::Launch {
                    role: Role::Custom,
                    name: "briefer".to_string(),
                    identifier: None,
                    prompt: String::new(),
                    tools: Vec::new(),
                    agent_id: "rolerun_purged_away".to_string(),
                    reply_to: None,
                    chain: None,
                    extract: None,
                },
                workspace: "personal:admin".to_string(),
            })),
            chain: None,
            extract: None,
        });
        assert!(
            asker_of(&job).await.is_none(),
            "a purged launcher's conversation falls back to the owner's Assistant"
        );
    }
}
