//! Agent-ID-keyed router: one unbounded [`mpsc`] channel per agent instance, so a job reaches its
//! consumer directly and no agent ever blocks another.

use futures_util::FutureExt;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, LazyLock, Mutex, OnceLock, RwLock};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::{debug, error, info, warn};

use crate::channels::{
    Channel, ChannelMessage, RefusedMarker, SendFailure, SendMessage,
    broadcast_and_persist_agent_response, spawn_scoped_typing_task, stop_typing,
};
use crate::db;
use crate::outcome::Outcome;
use crate::users::UserRecord;
use crate::util::UnwrapPoison;
use crate::work_unit::WorkUnit;
use crate::{ChatEvent, Role};

/// Emoji for a turn that produced no answer — never for a cancel or shutdown.
const AGENT_FAILURE_EMOJI: &str = "🤖⚠️🔄";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MessageKind {
    /// User-typed message; only the Manager drains the ticket_chronicle first.
    UserMessage,
    /// Ticket transition; Manager only.
    TicketNotify,
    /// Async AnalyzeTool result, injected into the caller's session.
    AnalyzeToolResult,
    /// Async single-run worker dispatch's result (`dispatch` `worker`), into the caller's session.
    ImplementResult,
    /// Async deep research run's result — one envelope per run.
    ResearchResult,
    /// Mid-work ticket comment: through the agent's inbox, never a consumer loop.
    TicketComment,
    /// Dead-session recovery retry: no user message, no emoji (it fired already).
    RecoveryRetry,
    /// An assistant's message into a workspace Manager's session. Not `UserMessage`, so no failure
    /// emoji.
    AgentMessage,
    /// Durable auto-delivery of a Manager's answer into the admin's Assistant.
    ManagerNotify,
    /// A custom-role branch's answer or failure, routed into the asking conversation. Not
    /// `UserMessage`, so the failure-emoji gate excludes it.
    CustomRoleNotify,
    /// One-way handover into a guest's own Assistant: runs AS that guest. `originating_workspace`
    /// stays unset, so only the guest's workspace resolves its relative markers.
    GuestMessage,
    /// A guest's capability report into the owner's Assistant: runs AS the owner in his personal
    /// workspace, so it answers into his own channels. Not `UserMessage`, so a guest can never make
    /// the owner's phone flash a failure.
    GuestReport,
    /// A note one agent sends into another's conversation: framed as a note from a named agent
    /// ([`crate::agent::format_note_message`]), never as a request from the user.
    AgentNote,
}

/// The durable handover envelope. An unknown field makes the envelope unreadable rather than
/// silently dropped; the legacy `urgent` mark older builds persisted is accepted and ignored.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentJob {
    pub content: String,
    pub workspace_name: String,
    pub user_name: String,
    pub channel: String,
    pub kind: MessageKind,
    /// The agent's [`Role`], embedded so the router never parses agent IDs.
    pub role: Role,
    pub reply_target: Option<String>,
    /// Durable `pending_jobs` row id; deleted only after `run_agent` returns — the at-least-once
    /// boundary.
    pub pending_job_id: Option<String>,
    /// The `pause_notices` row this job delivers: confirmed only by a turn that ran to completion,
    /// so a failed turn leaves it to retry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pause_notice_id: Option<String>,
    /// For relayed jobs, where the content originated, so its media markers resolve there.
    pub originating_workspace: Option<String>,
    /// The durable launch record this envelope refers to: its own launch handover when
    /// `launch_own`, or the delegation view a queued reply/result runs under otherwise; `None` when
    /// no launch is involved. A non-launch outbox row keeps its own target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub launch_id: Option<String>,
    /// Whether `launch_id` is this envelope's own launch (the full snapshot: chain, extract,
    /// suppression) or a delegation view of someone else's launch (no chain/extract/suppression).
    #[serde(default)]
    pub launch_own: bool,
    /// Recovered channel deliveries already performed for this envelope, keyed by binding and a
    /// history marker, so a replay waiting for a slow transport never duplicates what already
    /// reached another channel or chat history.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub delivered_bindings: Vec<String>,
    /// The removed `urgent` mark older builds persisted: accepted on read and ignored, never
    /// written back.
    #[serde(default, rename = "urgent", skip_serializing)]
    pub legacy_urgent: bool,
}

/// The conversation that asked for a forwarded reply: a reference to its launch/address, kept
/// beside the launch record ([`crate::Asker`]).
pub use crate::Asker;

impl AgentJob {
    /// The one handover envelope constructor: every default field is `None`, and the caller sets
    /// only what its handover carries.
    #[must_use]
    pub(crate) fn new(
        content: impl Into<String>,
        workspace_name: impl Into<String>,
        user_name: impl Into<String>,
        channel: impl Into<String>,
        kind: MessageKind,
        role: Role,
    ) -> Self {
        Self {
            content: content.into(),
            workspace_name: workspace_name.into(),
            user_name: user_name.into(),
            channel: channel.into(),
            kind,
            role,
            reply_target: None,
            pending_job_id: None,
            pause_notice_id: None,
            originating_workspace: None,
            launch_id: None,
            launch_own: false,
            delivered_bindings: Vec::new(),
            legacy_urgent: false,
        }
    }
}

static ROUTER: OnceLock<RwLock<HashMap<String, Consumer>>> = OnceLock::new();

struct Consumer {
    jobs: mpsc::UnboundedSender<AgentJob>,
    /// The conversation's note inbox. `None` for a consumer-less registration, whose `jobs` sender
    /// already is that inbox.
    notes: Option<Arc<NoteInbox>>,
}

/// Notes and mid-turn messages addressed to a conversation whose turns run under a consumer loop.
/// A running turn drains [`Self::pending`] before each model call; a message that arrives while no
/// turn runs wakes the loop, which starts the next turn with it.
#[derive(Default)]
pub(crate) struct NoteInbox {
    pub(crate) pending: std::sync::Mutex<Vec<AgentJob>>,
    changed: tokio::sync::Notify,
    /// Set when the consumer loop exits, so a note sent into a dead inbox is routed afresh instead
    /// of sitting unread.
    closed: std::sync::atomic::AtomicBool,
}

impl NoteInbox {
    /// Push a note unless the consumer has closed: the closed check and the push share the lock
    /// `close` takes, so a note can never land in a dead inbox.
    fn push(&self, job: AgentJob) -> Result<(), Box<AgentJob>> {
        let mut pending = self.pending.lock().unwrap_poison();
        if self.is_closed() {
            return Err(Box::new(job));
        }
        pending.push(job);
        Ok(())
    }

    fn close(&self) {
        let _pending = self.pending.lock().unwrap_poison();
        self.closed.store(true, std::sync::atomic::Ordering::SeqCst);
        self.changed.notify_waiters();
    }

    fn is_closed(&self) -> bool {
        self.closed.load(std::sync::atomic::Ordering::SeqCst)
    }
}

/// The pending-envelope identities one injected message carries, for outcome settlement and
/// confirmation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct TurnRecord {
    pub(crate) pending_job_id: Option<String>,
    pub(crate) pause_notice_id: Option<String>,
    /// A mid-turn note joins the turn but owns none of its answer or delivery.
    pub(crate) note: bool,
}

impl TurnRecord {
    pub(crate) fn of(job: &AgentJob) -> Option<Self> {
        (job.pending_job_id.is_some() || job.pause_notice_id.is_some()).then(|| Self {
            pending_job_id: job.pending_job_id.clone(),
            pause_notice_id: job.pause_notice_id.clone(),
            note: job.kind == MessageKind::AgentNote,
        })
    }
}

/// An answer the agent delivered mid-turn, before continuing with messages that arrived while it
/// was generated: the consumer loop delivers it and settles the records it answered.
#[derive(Debug)]
pub(crate) struct TurnAnswer {
    pub(crate) text: String,
    pub(crate) records: Vec<TurnRecord>,
    pub(crate) file_roots: Vec<std::path::PathBuf>,
}

/// Initialise the global table; consumers spawn lazily on first [`route`].
pub fn init_global() -> anyhow::Result<()> {
    ROUTER
        .set(RwLock::new(HashMap::new()))
        .map_err(|_| anyhow::anyhow!("ROUTER already initialised"))?;
    Ok(())
}

/// Route a job to `agent_id`'s consumer, spawning one under a write lock (double-checked) when it
/// is not registered. `false` when a consumer exists but has already gone away — nothing took the
/// job, which only a caller that must know its message landed reads.
pub fn route(agent_id: &str, job: AgentJob) -> bool {
    {
        let map = ROUTER
            .get()
            .expect("ROUTER not initialised — call init_global() first");
        let guard = map.read().unwrap_poison();
        if let Some(consumer) = guard.get(agent_id) {
            if consumer.jobs.send(job).is_err() {
                error!(agent_id = %agent_id, "Router: consumer dropped — failed to route job");
                return false;
            }
            return true;
        }
    }

    let map = ROUTER
        .get()
        .expect("ROUTER not initialised — call init_global() first");
    let mut guard = map.write().unwrap_poison();
    send_or_spawn_locked(&mut guard, agent_id, job)
}

/// Send to the registered consumer, replacing a dead sender with a fresh consumer loop.
fn send_or_spawn_locked(
    guard: &mut HashMap<String, Consumer>,
    agent_id: &str,
    job: AgentJob,
) -> bool {
    if let Some(consumer) = guard.get(agent_id) {
        match consumer.jobs.send(job) {
            Ok(()) => return true,
            Err(mpsc::error::SendError(job)) => {
                guard.remove(agent_id);
                return spawn_consumer_locked(guard, agent_id, job);
            }
        }
    }
    spawn_consumer_locked(guard, agent_id, job)
}

/// Route to a live consumer, replacing a registration whose receiver is gone (a consumer-less run
/// that ended) with a fresh consumer loop.
fn route_replacing_stale(agent_id: &str, job: AgentJob) -> bool {
    let map = ROUTER
        .get()
        .expect("ROUTER not initialised — call init_global() first");
    let mut guard = map.write().unwrap_poison();
    if guard.get(agent_id).is_some_and(|consumer| {
        consumer
            .notes
            .as_ref()
            .is_some_and(|inbox| inbox.is_closed())
    }) {
        guard.remove(agent_id);
    }
    send_or_spawn_locked(&mut guard, agent_id, job)
}

/// Close a consumer's note inbox and remove its registration only while it still owns that inbox,
/// preserving a replacement consumer-less registration; returns the notes left in the inbox.
fn close_consumer_inbox(agent_id: &str, inbox: &Arc<NoteInbox>) -> Vec<AgentJob> {
    let Some(map) = ROUTER.get() else {
        return Vec::new();
    };
    let mut guard = map.write().unwrap_poison();
    inbox.close();
    let leftover = std::mem::take(&mut *inbox.pending.lock().unwrap_poison());
    if guard.get(agent_id).is_some_and(|consumer| {
        consumer
            .notes
            .as_ref()
            .is_some_and(|registered| Arc::ptr_eq(registered, inbox))
    }) {
        guard.remove(agent_id);
    }
    leftover
}

/// Insert a fresh consumer loop for `agent_id` and hand it `job`; the caller holds the write lock.
fn spawn_consumer_locked(
    guard: &mut HashMap<String, Consumer>,
    agent_id: &str,
    job: AgentJob,
) -> bool {
    let (tx, rx) = mpsc::unbounded_channel::<AgentJob>();
    let inbox = Arc::new(NoteInbox::default());
    let inbox_for_consumer = Arc::clone(&inbox);
    let inbox_for_close = Arc::clone(&inbox);
    let agent_id_for_consumer = agent_id.to_string();
    let agent_id_for_cleanup = agent_id_for_consumer.clone();

    // Registered BEFORE the loop starts and before the first job is sent: the loop is handed this
    // same inbox, and a turn must find it already in the table.
    guard.insert(
        agent_id.to_string(),
        Consumer {
            jobs: tx.clone(),
            notes: Some(Arc::clone(&inbox)),
        },
    );
    crate::agent::registry::AGENT_REGISTRY.attach_note_sink(agent_id, NoteSink::Buffer(inbox));

    tokio::spawn(async move {
        // catch_unwind, so a panic does not leave a dead sender in the table and lose this agent's
        // messages.
        let result = std::panic::AssertUnwindSafe(consumer_loop(
            agent_id_for_consumer,
            rx,
            inbox_for_consumer,
        ))
        .catch_unwind()
        .await;

        let leftover = close_consumer_inbox(&agent_id_for_cleanup, &inbox_for_close);
        if !crate::shutdown::aborting() {
            for job in leftover {
                route_replacing_stale(&agent_id_for_cleanup, job);
            }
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
        return false;
    }
    true
}

/// The `UserMessage` envelope every owner-side producer builds; fields such a message never
/// carries stay at their defaults.
fn user_message_job(
    content: String,
    workspace_name: String,
    user_name: String,
    channel: String,
    role: Role,
    reply_target: Option<String>,
) -> AgentJob {
    let mut job = AgentJob::new(
        content,
        workspace_name,
        user_name,
        channel,
        MessageKind::UserMessage,
        role,
    );
    job.reply_target = reply_target;
    job
}

/// The agent ID [`route_user_message_with_id`] computes.
#[must_use]
pub fn user_message_agent_id(user_name: &str, role: Role, workspace_name: &str) -> String {
    // The same normalization `route_user_message_with_id` applies, so both name one agent.
    let user_name = crate::session::normalize_user_name(user_name, "route_user_message");
    crate::address::AgentAddress::routed(user_name, role.as_str(), workspace_name).id()
}

/// Whether the durable envelope `id` was already accepted for `agent_id`: either a pending job row
/// or a landed session message names it. Read failures are logged and treated as not known.
pub async fn envelope_known(agent_id: &str, id: &str) -> bool {
    let known = crate::session::store()
        .conn
        .query_optional(
            "SELECT EXISTS(SELECT 1 FROM pending_jobs WHERE id = ?1) \
             OR EXISTS(SELECT 1 FROM sessions WHERE agent_id = ?2 AND pending_job_id = ?1)",
            db::params![id, agent_id],
            |row| row.get::<i64>(0),
        )
        .await;
    match known {
        Ok(Some(value)) => value != 0,
        Ok(None) => false,
        Err(err) => {
            warn!(
                %err,
                agent_id,
                id,
                "Message router: could not check whether an envelope is already accepted"
            );
            false
        }
    }
}

/// Route a user message to `role`'s agent in a workspace, resolving the ID as
/// [`user_message_agent_id`] does. `pending_id` is the caller-checked durable envelope identity of
/// an accepted message; `None` mints a fresh one.
///
/// Every role is persisted BEFORE routing (a crash between the two replays the row at boot). During
/// a drain the message is persisted but NOT routed.
pub async fn route_user_message_with_id(
    content: String,
    workspace_name: String,
    user_name: String,
    channel: String,
    role: Role,
    reply_target: Option<String>,
    pending_id: Option<String>,
) -> anyhow::Result<()> {
    // Invariant: the routed identity is never empty (an admin is always seeded) and is normalized
    // once, so key and payload name the same person.
    let user_name =
        crate::session::normalize_user_name(&user_name, "route_user_message").to_string();
    let agent_id =
        crate::address::AgentAddress::routed(&user_name, role.as_str(), &workspace_name).id();

    let job = user_message_job(
        content,
        workspace_name,
        user_name,
        channel,
        role,
        reply_target,
    );

    if job.role == Role::Manager {
        let launch = handover_launch(&job, &agent_id, None);
        hand_over_with_launch_id(launch, job, &agent_id, "manager message", pending_id).await?;
        return Ok(());
    }
    let id = pending_id.unwrap_or_else(crate::generate_id);
    hand_over_with_id(job, &agent_id, "user message", id).await?;
    Ok(())
}

// Persist `job` to `pending_jobs` under `id` and stamp it — the at-least-once boundary.
pub(crate) async fn persist_and_stamp(
    job: &mut AgentJob,
    id: String,
    target: &str,
) -> anyhow::Result<()> {
    persist_pending(job, id.clone(), target).await?;
    job.pending_job_id = Some(id);
    Ok(())
}

// What a failed `pending_jobs` write means is the PRODUCER's choice, never the message's.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum AnsweredFor {
    // Nobody is told: the failed write is logged and the envelope routed anyway.
    Nobody,
    /// The producer's caller is told, with NOTHING routed: it must never hear of a delivery that
    /// was not durable.
    Caller,
}

// The durable handover body for a non-launch outbox envelope: persist, then route unless a drain
// began after the write (the row is left to boot replay). Only a
// [`Caller`](AnsweredFor::Caller) handover returns `Err`; any other failure is logged and routed
// best-effort.
pub(crate) async fn hand_over(
    job: AgentJob,
    target: &str,
    producer: &str,
    answered_for: AnsweredFor,
) -> anyhow::Result<Option<String>> {
    hand_over_as(job, target, producer, answered_for, crate::generate_id()).await
}

/// [`hand_over`] under a caller-chosen durable envelope identity. A failed write is returned, never
/// swallowed, so the caller's acceptance record stays for a retry.
pub(crate) async fn hand_over_with_id(
    job: AgentJob,
    target: &str,
    producer: &str,
    id: String,
) -> anyhow::Result<Option<String>> {
    hand_over_as(job, target, producer, AnsweredFor::Caller, id).await
}

/// Hand over a launch: the launch record and its pure outbox envelope are persisted together in
/// one atomic write, and a branch destination's session pointer moves to this launch at launch
/// time. A failed write commits neither and fails the handover.
pub(crate) async fn hand_over_with_launch(
    launch: crate::Launch,
    job: AgentJob,
    target: &str,
    producer: &str,
) -> anyhow::Result<Option<String>> {
    hand_over_with_launch_id(launch, job, target, producer, None).await
}

/// [`hand_over_with_launch`] under a caller-chosen durable envelope identity (ignored for a chain,
/// whose step id is deterministic).
async fn hand_over_with_launch_id(
    mut launch: crate::Launch,
    mut job: AgentJob,
    target: &str,
    producer: &str,
    pending_id: Option<String>,
) -> anyhow::Result<Option<String>> {
    let id = launch.chain.as_ref().map_or_else(
        || pending_id.unwrap_or_else(crate::generate_id),
        |chain| crate::launch::record_id(&chain.id, chain.step),
    );
    launch.id = Some(id.clone());
    job.launch_id = Some(id.clone());
    job.launch_own = true;

    let conn = &crate::session::store().conn;
    let persists_pointer = crate::address::is_launch_branch_id(target);
    let persisted_result: anyhow::Result<()> = async {
        let tx = conn.begin_tx().await?;
        if launch.chain.is_some() {
            // A re-issued chain keeps its deterministic step ids: replace the previous run's
            // snapshot in place so references to the step stay valid.
            crate::launch_record::replace_tx(&tx, &launch).await?;
        } else {
            crate::launch_record::save_tx(&tx, &launch).await?;
        }
        let now = db::now();
        tx.execute(
            crate::jobs::PENDING_JOB_INSERT_SQL,
            crate::jobs::pending_job_params(&id, &job, "", Some(id.as_str()), &now)?,
        )
        .await?;
        if persists_pointer {
            crate::launch_record::point_existing_session_launch_tx(&tx, target, &id).await?;
        }
        tx.commit().await?;
        Ok(())
    }
    .await;
    if let Err(e) = persisted_result {
        warn!(
            error = %e,
            producer,
            "the launch handover could not be made durable — refused",
        );
        return Err(e.context("the handover could not be made durable"));
    }
    job.pending_job_id = Some(id.clone());
    // The command line's handover opens the record its id answers: the record row naming its
    // conversation, written after the durable row exists and before the work leaves, so a
    // completion cannot be missed. A chain and the one-way `guest` address open none.
    let opened = crate::agent::tool_command_line()
        && launch.chain.is_none()
        && job.kind != MessageKind::GuestMessage;
    if opened
        && let Err(e) =
            crate::jobs::open_handover_record(&id, &job, target, Some(id.as_str())).await
    {
        warn!(id, error = %e, "Failed to open a command-line dispatch's record row");
    }
    let acknowledged = opened.then_some(id);
    if crate::shutdown::aborting() {
        return Ok(acknowledged);
    }
    if crate::jobs::is_awaited_result(&job, target) {
        return Ok(acknowledged);
    }
    route(target, job);
    Ok(acknowledged)
}

/// A launch's non-branch skeleton, carrying the job's dispatch role and context.
fn handover_launch(job: &AgentJob, target: &str, reply_to: Option<Asker>) -> crate::Launch {
    crate::Launch {
        id: None,
        role: job.role,
        name: String::new(),
        identifier: None,
        prompt: String::new(),
        tools: Vec::new(),
        agent_id: target.to_string(),
        reply_to: reply_to.map(Box::new),
        chain: None,
        extract: None,
        workspace_name: job.workspace_name.clone(),
        user_name: job.user_name.clone(),
        channel: job.channel.clone(),
        suppressed: false,
    }
}

/// The handover body for a non-launch outbox envelope: persist under its own identity, then route
/// unless a drain began after the write.
async fn hand_over_as(
    mut job: AgentJob,
    target: &str,
    producer: &str,
    answered_for: AnsweredFor,
    id: String,
) -> anyhow::Result<Option<String>> {
    let persisted = match persist_and_stamp(&mut job, id.clone(), target).await {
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
    if crate::shutdown::aborting() && persisted {
        return Ok(None);
    }
    if persisted && crate::jobs::is_awaited_result(&job, target) {
        return Ok(None);
    }
    route(target, job);
    Ok(None)
}

/// [`hand_over`] under [`AnsweredFor::Nobody`]: a failed write is logged and the envelope routed
/// best-effort.
pub(crate) async fn stamp_and_route(job: AgentJob, target: &str, producer: &str) {
    let _ = hand_over(job, target, producer, AnsweredFor::Nobody).await;
}

/// Build the `<assistant-message>` envelope addressed to the workspace Manager.
fn agent_message_job(content: String, workspace_name: String, user_name: &str) -> AgentJob {
    let user_name =
        crate::session::normalize_user_name(user_name, "route_agent_message_to_manager")
            .to_string();
    AgentJob::new(
        content,
        workspace_name,
        user_name,
        "gui",
        MessageKind::AgentMessage,
        Role::Manager,
    )
}

/// Route an assistant agent's message into the workspace Manager's session; `asker` carries the
/// asking branch and `suppressed` the command line's delivery choice, so the answer it produces
/// reaches no conversation.
pub(crate) async fn route_agent_message_to_manager(
    content: String,
    workspace_name: String,
    user_name: String,
    target: &str,
    asker: Option<Asker>,
    extract: Option<crate::extract::Extract>,
    suppressed: bool,
) -> anyhow::Result<Option<String>> {
    let job = agent_message_job(content, workspace_name, &user_name);
    let mut launch = handover_launch(&job, target, asker);
    launch.extract = extract;
    launch.suppressed = suppressed;
    hand_over_with_launch(launch, job, target, "agent message").await
}

/// Hand one message to a guest's own Assistant, one-way: the job runs AS the guest, so it gets the
/// guest's toolset, conversation and channels.
pub(crate) async fn route_guest_message(
    content: String,
    guest_name: &str,
    target: &str,
) -> anyhow::Result<()> {
    // History-attribution tag only: the answer is broadcast to all of the guest's channel bindings.
    // No root of the sender's rides along: relative markers resolve in the guest's workspace.
    let job = AgentJob::new(
        content,
        crate::users::personal_workspace_name(guest_name),
        guest_name.to_string(),
        "gui",
        MessageKind::GuestMessage,
        Role::Assistant,
    );
    let launch = handover_launch(&job, target, None);
    hand_over_with_launch(launch, job, target, "guest message")
        .await
        .map(|_| ())
}

/// Hand one message from the COMMAND LINE to the owner's own assistant as an ordinary incoming
/// message, attributed to [`crate::cli::CHANNEL`] rather than in the text, so a shell-sent message
/// is told from a typed (`gui`) or spoken (`voice`) one. The durable handover comes FIRST, the
/// history copy second: the conversation must not show a message the caller was told did not get
/// through. `Err` (no owner, or a failed write) REFUSES the handover.
pub(crate) async fn deliver_command_line_message(
    content: String,
    target: &str,
) -> anyhow::Result<Option<String>> {
    // The owner the CALL carries, never a second copy of the constant. Checked rather than
    // defaulted — an empty identity would address a workspace that does not exist.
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
    let launch = handover_launch(&job, target, None);
    let id = hand_over_with_launch(launch, job, target, "command-line message").await?;

    let mut message = ChannelMessage::new(user_name, crate::cli::CHANNEL, content.clone());
    message.workspace = workspace;
    crate::channels::broadcast_and_persist_incoming_message(&message, &content, &content).await;

    Ok(id)
}

// Persist a non-launch outbox envelope to `pending_jobs` by its own identity.
pub(crate) async fn persist_pending(
    job: &AgentJob,
    id: String,
    target: &str,
) -> anyhow::Result<()> {
    let now = db::now();
    let conn = &crate::session::store().conn;
    let params = crate::jobs::pending_job_params(&id, job, target, None, &now)?;
    conn.execute(crate::jobs::PENDING_JOB_INSERT_SQL, params)
        .await?;
    Ok(())
}

/// Deliver a durable notice into an Assistant session: persist in its own transaction, commit,
/// then route. `agent_id` is the resolved session key — re-deriving it would double-escape
/// colliding names. An `Err` is a failed persistence, and nothing is routed.
pub(crate) async fn deliver_assistant_notice(
    agent_id: &str,
    user_name: &str,
    content: String,
) -> anyhow::Result<()> {
    let job = commit_assistant_notice(
        &crate::session::store().conn,
        agent_id,
        user_name,
        content,
        async |_| Ok(()),
    )
    .await?;
    route_persisted_notice(agent_id, job);
    Ok(())
}

/// Persist an Assistant notice into `pending_jobs` and commit it together with whatever condition
/// marker `mark` writes in the same transaction, so a marker and the notice it stands for commit
/// together or not at all. Returns the committed envelope; `Err` means nothing committed.
pub(crate) async fn commit_assistant_notice(
    conn: &crate::db::Connection,
    agent_id: &str,
    user_name: &str,
    content: String,
    mark: impl AsyncFnOnce(&crate::db::TxGuard<'_>) -> anyhow::Result<()>,
) -> anyhow::Result<AgentJob> {
    let id = crate::generate_id();
    let mut job = assistant_notice_job(content, user_name);
    job.pending_job_id = Some(id.clone());
    let tx = conn.begin_tx().await?;
    let now = db::now();
    tx.execute(
        crate::jobs::PENDING_JOB_INSERT_SQL,
        crate::jobs::pending_job_params(&id, &job, agent_id, None, &now)?,
    )
    .await?;
    mark(&tx).await?;
    tx.commit().await?;
    Ok(job)
}

/// Route a notice already committed to `pending_jobs`, unless a drain began — boot replay delivers
/// a row left behind then.
pub(crate) fn route_persisted_notice(agent_id: &str, job: AgentJob) {
    if crate::shutdown::aborting() {
        return;
    }
    route(agent_id, job);
}

/// The envelope both delivery paths build, so its fields match an incoming message's.
fn assistant_notice_job(content: String, user_name: &str) -> AgentJob {
    user_message_job(
        content,
        // The user's own personal workspace — the Assistant is pinned there.
        crate::users::personal_workspace_name(user_name),
        user_name.to_string(),
        "gui".to_string(),
        Role::Assistant,
        None,
    )
}

/// Hand a guest's capability report to the OWNER's Assistant: the job runs as the owner in his
/// personal workspace, so it holds his toolset and answers into his own channels. `content` is
/// already framed and escaped by [`crate::guest_report`].
///
/// [`AnsweredFor::Caller`]: a report that could not be written down is refused, nothing routed.
pub(crate) async fn deliver_guest_report(content: String) -> anyhow::Result<()> {
    let job = admin_assistant_job(content, MessageKind::GuestReport, None);
    let target = admin_assistant_id();
    hand_over(job, &target, "guest report", AnsweredFor::Caller)
        .await
        .map(|_| ())
}

/// The admin Assistant's address: the fallback destination for any report whose asker is gone.
fn admin_assistant_id() -> String {
    crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id()
}

/// Register an agent without a consumer loop and hand back the receiver (`llm_loop` drains it with
/// `try_recv()`); the stored sender lets [`try_route`] deliver mid-work messages.
pub fn register_agent(agent_id: &str) -> mpsc::UnboundedReceiver<AgentJob> {
    let (tx, rx) = mpsc::unbounded_channel::<AgentJob>();
    let map = ROUTER
        .get()
        .expect("ROUTER not initialised — call init_global() first");
    let mut guard = map.write().unwrap_poison();
    guard.insert(
        agent_id.to_string(),
        Consumer {
            jobs: tx.clone(),
            notes: None,
        },
    );
    crate::agent::registry::AGENT_REGISTRY.attach_note_sink(agent_id, NoteSink::Queue);
    rx
}

/// Unregister an agent: [`try_route`] then returns `false` for it. Safe when it was never
/// registered.
pub fn unregister_agent(agent_id: &str) {
    let Some(map) = ROUTER.get() else { return };
    let mut guard = map.write().unwrap_poison();
    guard.remove(agent_id);
}
/// Try to route a job to a registered agent: `true` when delivered, `false` when not. Never spawns
/// a consumer.
pub fn try_route(agent_id: &str, job: AgentJob) -> bool {
    let Some(map) = ROUTER.get() else {
        return false;
    };
    let guard = map.read().unwrap_poison();
    guard
        .get(agent_id)
        .is_some_and(|consumer| consumer.jobs.send(job).is_ok())
}

/// The note buffer of a conversation whose turns run under a consumer loop. `None` when the agent
/// is not registered, or is registered consumer-less — its `jobs` sender already is its inbox.
pub(crate) fn note_buffer(agent_id: &str) -> Option<Arc<NoteInbox>> {
    let table = ROUTER.get()?.read().unwrap_poison();
    table
        .get(agent_id)
        .and_then(|consumer| consumer.notes.clone())
}

/// The envelope a note becomes, whichever path delivers it: framed once here, so it reads as a note
/// from its sender at a mid-work drain and in a turn of its own alike.
fn note_job(
    sender: &str,
    content: &str,
    workspace_name: String,
    user_name: String,
    channel: String,
    role: Role,
) -> AgentJob {
    AgentJob::new(
        crate::agent::format_note_message(sender, content),
        workspace_name,
        user_name,
        channel,
        MessageKind::AgentNote,
        role,
    )
}

/// The live delivery sink for a note: a buffered inbox wakes a waiting loop and a running turn
/// drains it before its next model call; a consumer-less conversation takes the note on its queue.
#[derive(Clone)]
pub(crate) enum NoteSink {
    Buffer(Arc<NoteInbox>),
    Queue,
}

pub(crate) fn note_sink(agent_id: &str) -> Option<NoteSink> {
    let table = ROUTER.get()?.read().unwrap_poison();
    let consumer = table.get(agent_id)?;
    Some(match &consumer.notes {
        Some(inbox) => NoteSink::Buffer(Arc::clone(inbox)),
        None => NoteSink::Queue,
    })
}

/// Hand a persisted note to its conversation's current sink; when no consumer is live, route it as
/// a job so the next turn of that conversation picks it up. During a drain nothing is routed: the
/// durable row waits for boot replay.
fn deliver_note(agent_id: &str, job: AgentJob) -> bool {
    if crate::shutdown::aborting() {
        return false;
    }
    match note_sink(agent_id) {
        Some(NoteSink::Buffer(inbox)) => match inbox.push(job) {
            Ok(()) => {
                inbox.changed.notify_one();
                true
            }
            Err(job) => route_replacing_stale(agent_id, *job),
        },
        Some(NoteSink::Queue) => route_replacing_stale(agent_id, job),
        None => route(agent_id, job),
    }
}

/// What a refused note is, named as the address it was sent to — `None` for an address the
/// managed-workspace rule does not cover (the Manager and other sanctioned conversations).
fn note_subject(agent_id: &str) -> Option<&'static str> {
    match crate::address::AgentAddress::parse(agent_id)? {
        crate::address::AgentAddress::WorkerBranch { .. } => Some("a note to a worker branch"),
        crate::address::AgentAddress::CustomRole {
            identifier: Some(_),
            ..
        } => Some("a note to a custom role branch"),
        crate::address::AgentAddress::CustomRole { .. }
        | crate::address::AgentAddress::CustomRoleRun { .. } => Some("a note to a custom role"),
        _ => None,
    }
}

/// Hand one agent's note into a conversation that reads its messages mid-work: `true` when the note
/// was taken, `false` when the target is not running and the caller must start it through a launch
/// instead. A branch or custom role in a managed workspace takes a note only from its own pipeline,
/// the same rule a launch applies; the Manager and other non-branch conversations are the sanctioned
/// route.
///
/// The note is persisted before it is sent, then handed to the conversation's current sink — or
/// routed as a job when no consumer is live — so a note that lands just as a turn ends becomes the
/// next turn. A note that could not be sent is replayed at boot. The note is taken in arrival
/// order, never deduplicated: the same note sent twice is two notes, because two identical notes
/// are two things the sender meant to say.
pub(crate) async fn route_note(
    agent_id: &str,
    sender: &str,
    content: &str,
    allow_managed: Option<&crate::Workspace>,
) -> anyhow::Result<bool> {
    let subject = note_subject(agent_id);
    // The managed workspace list is read before the lookup; the check and the build then run on
    // one live entry under the registry lock, so nothing can be swapped in between them. With no
    // workspace state to consult a guarded note fails closed.
    let managed = match subject {
        Some(_) => Some(crate::launch::managed_workspaces().await?),
        None => None,
    };
    let user_name = crate::address::AgentAddress::parse(agent_id)
        .and_then(|address| address.user_name().map(str::to_string))
        .unwrap_or_default();
    let taken = crate::agent::registry::AGENT_REGISTRY.take_note(agent_id, |target| {
        if let Some(subject) = subject {
            crate::launch::refuse_managed_entry_in(
                managed.as_deref().unwrap_or(&[]),
                &target.workspace_name,
                std::path::Path::new(&target.workspace_path),
                allow_managed,
                subject,
            )?;
        }
        // A role this build cannot name is not a role to invent: the caller falls back to a launch.
        let Ok(role) = target.role.parse::<Role>() else {
            return Ok(None);
        };
        Ok(Some(note_job(
            sender,
            content,
            target.workspace_name.clone(),
            // The note runs as the conversation's OWN account — never its sender's, which is a role
            // token and would re-pin a running Assistant to a phantom user's workspace.
            user_name.clone(),
            "gui".to_string(),
            role,
        )))
    })?;
    let Some(mut job) = taken else {
        return Ok(false);
    };
    let persisted = match persist_and_stamp(&mut job, crate::generate_id(), agent_id).await {
        Ok(()) => true,
        Err(err) => {
            warn!(
                %err,
                agent_id,
                "Failed to persist a note — sending it best-effort (at-most-once)"
            );
            false
        }
    };
    let sent = deliver_note(agent_id, job);
    Ok(persisted || sent)
}

/// Queue a note as the next turn of a conversation that already exists but is not running — the
/// same door every other message addressed to it takes. `false` only when nothing is recorded for
/// it or the note could be neither persisted nor routed. A ticket's stage agent never reaches
/// here: the tool refuses it, because the board owns its life.
pub async fn queue_note(
    agent_id: &str,
    sender: &str,
    content: &str,
    allow_managed: Option<&crate::Workspace>,
) -> anyhow::Result<bool> {
    let record = match crate::session::store().note_context(agent_id).await {
        Some(record) => record,
        None => match crate::session::NoteContext::of(agent_id) {
            Some(record) => record,
            None => return Ok(false),
        },
    };
    if let Some(subject) = note_subject(agent_id) {
        crate::launch::refuse_managed_entry_at(
            &record.workspace_name,
            std::path::Path::new(&record.workspace_name),
            allow_managed,
            subject,
        )
        .await?;
    }
    let mut job = note_job(
        sender,
        content,
        record.workspace_name,
        record.user_name,
        record.channel,
        record.role,
    );
    let persisted = match persist_and_stamp(&mut job, crate::generate_id(), agent_id).await {
        Ok(()) => true,
        Err(err) => {
            warn!(
                %err,
                agent_id,
                "Failed to persist a queued note — routing it best-effort (at-most-once)"
            );
            false
        }
    };
    let routed = route(agent_id, job);
    Ok(persisted || routed)
}

/// Move the notes that outlived their turn into the queue as the next turns of this conversation,
/// each carrying the last turn's envelope — its role, folder, account, channel and launch reference —
/// so a note to a branch runs as that branch instead of an anonymous turn. A note references that
/// launch as a delegation view (`launch_own` stays false), so chain, extraction and suppression
/// remain with the launch's own outbox envelope. A note left in the inbox when its turn ended is
/// reshaped; every other message keeps its own envelope.
fn adopt_notes(
    inbox: &NoteInbox,
    shape: Option<&AgentJob>,
    waiting: &mut std::collections::VecDeque<AgentJob>,
) {
    for mut note in std::mem::take(&mut *inbox.pending.lock().unwrap_poison()) {
        if note.kind == MessageKind::AgentNote
            && let Some(turn) = shape
        {
            note.role = turn.role;
            note.workspace_name.clone_from(&turn.workspace_name);
            note.user_name.clone_from(&turn.user_name);
            note.channel.clone_from(&turn.channel);
            note.launch_id.clone_from(&turn.launch_id);
            note.launch_own = false;
        }
        waiting.push_back(note);
    }
}

/// Wait for a note addressed to a conversation that has nothing else queued.
async fn note_arrived(inbox: &NoteInbox) {
    inbox.changed.notified().await;
}

/// One validated job with the launch record its turn resolves to, when it has one.
struct ResolvedJob {
    job: AgentJob,
    launch: Option<crate::Launch>,
}

/// Whether a turn owns an execution contract — a chain step, an extract schema, a suppressed
/// launch, or a launch that answers its own asker — and so runs as a single-job turn that absorbs
/// nothing. Only a turn that owns its launch can carry such a contract: a delegation-view reference
/// never does. An own launch whose record could not be resolved stays a turn of its own.
pub(crate) fn is_contract_launch(launch: Option<&crate::Launch>, launch_own: bool) -> bool {
    if !launch_own {
        return false;
    }
    launch.is_none_or(|launch| {
        launch.chain.is_some()
            || launch.extract.is_some()
            || launch.suppressed
            || launch.reply_to.is_some()
    })
}

/// Whether a job's own content is non-empty and not whitespace-only.
fn has_message_content(job: &AgentJob) -> bool {
    !job.content.trim().is_empty()
}

/// Whether a job joins a running conversational turn at the nearest round boundary. A service job
/// and a job whose own launch carries a turn contract keep their own turn; a delegation-view launch
/// reference, a bare handover and a surface launch handover do not.
fn is_conversational(job: &AgentJob, launch: Option<&crate::Launch>) -> bool {
    job.kind != MessageKind::RecoveryRetry
        && has_message_content(job)
        && !is_contract_launch(launch, job.launch_own)
}

/// The content an incoming message is injected with: a ticket comment is framed, a Manager
/// user/agent message carries the drained chronicle of its own workspace, everything else is
/// already framed by its producer.
pub(crate) async fn incoming_content(job: &AgentJob) -> String {
    // A ticket comment's role is the commenter's, not the receiver's: frame it before any role
    // match can mistake it for the receiving agent's own message.
    if job.kind == MessageKind::TicketComment {
        return crate::agent::format_comment_message(&job.user_name, &job.content);
    }
    if job.role == Role::Manager
        && matches!(
            job.kind,
            MessageKind::UserMessage | MessageKind::AgentMessage
        )
    {
        // Flush the CDC drainer so a transition committed moments ago is materialized before
        // the manager reads it.
        if let Err(e) = crate::db::cdc::drain_once(&crate::pipeline::board::store().conn).await {
            tracing::warn!(error = %e, "CDC flush before Manager user message failed");
        }
        let drained = crate::pipeline::chronicle::drain(&job.workspace_name).await;
        if !drained.is_empty() {
            return format!("{drained}\n{content}", content = job.content);
        }
    }
    job.content.clone()
}

/// The workspace roots of every message a turn carries: each message resolves its relative
/// `[IMAGE:]`/`[AUDIO:]`/`[VIDEO:]` markers and confines `[FILE:]` to its own workspace and the
/// workspace its content originated in, never to the turn envelope's alone.
#[derive(Default)]
struct TurnFileRoots {
    roots: Vec<std::path::PathBuf>,
}

impl TurnFileRoots {
    fn add(&mut self, path: &str) {
        self.add_path(std::path::PathBuf::from(path));
    }

    fn add_path(&mut self, path: std::path::PathBuf) {
        if !self.roots.contains(&path) {
            self.roots.push(path);
        }
    }

    fn extend_paths(&mut self, paths: &[std::path::PathBuf]) {
        for path in paths {
            if !self.roots.contains(path) {
                self.roots.push(path.clone());
            }
        }
    }

    async fn add_workspace(&mut self, workspace_name: &str) {
        if let Some(path) = resolve_workspace_root(workspace_name).await {
            self.add_path(path);
        }
    }

    async fn add_job(&mut self, job: &AgentJob) {
        add_job_roots(&mut self.roots, job).await;
    }
}

/// Extend `roots` with the workspace and originating workspace of one message.
pub(crate) async fn add_job_roots(roots: &mut Vec<std::path::PathBuf>, job: &AgentJob) {
    for name in std::iter::once(job.workspace_name.as_str()).chain(
        job.originating_workspace
            .as_deref()
            .filter(|origin| *origin != job.workspace_name),
    ) {
        if let Some(path) = resolve_workspace_root(name).await
            && !roots.contains(&path)
        {
            roots.push(path);
        }
    }
}

async fn resolve_workspace_root(workspace_name: &str) -> Option<std::path::PathBuf> {
    match crate::users::resolve_workspace(workspace_name).await {
        Ok(Some(ws)) => Some(std::path::PathBuf::from(ws.path)),
        Ok(None) => {
            debug!(
                workspace = %workspace_name,
                "Message router: workspace not found — marker root skipped",
            );
            None
        }
        Err(e) => {
            debug!(
                workspace = %workspace_name,
                error = %e,
                "Message router: workspace lookup failed — marker root skipped",
            );
            None
        }
    }
}

/// The users a turn answers: non-branch roles deliver to the triggering user; Manager, Custom and
/// Worker branch answers relay through their envelopes.
async fn turn_users(job: &AgentJob) -> Vec<UserRecord> {
    if matches!(job.role, Role::Manager) || job.role.launch_branch_kind().is_some() {
        return Vec::new();
    }
    resolve_single_user(&job.user_name)
        .await
        .into_iter()
        .collect()
}

/// The workspace roots a turn's messages carry: the resolved folder, the one the content
/// originated in when it differs, and every queued message's own workspace.
async fn turn_file_roots(job: &AgentJob, ws_path: &str, queued: &[&AgentJob]) -> TurnFileRoots {
    let mut roots = TurnFileRoots::default();
    roots.add(ws_path);
    if let Some(origin) = job.originating_workspace.as_deref()
        && origin != job.workspace_name
    {
        roots.add_workspace(origin).await;
    }
    for item in queued {
        roots.add_job(item).await;
    }
    roots
}

/// The file roots and resolved users one turn's delivery context shares.
async fn turn_delivery_inputs(
    job: &AgentJob,
    ws_path: &str,
    queued: &[&AgentJob],
) -> (TurnFileRoots, Vec<UserRecord>) {
    (
        turn_file_roots(job, ws_path, queued).await,
        turn_users(job).await,
    )
}

/// The outcome of validating one job before its turn or its mid-turn injection.
enum Validated {
    Valid(Box<ResolvedJob>),
    /// Refused, withdrawn or unreadable: already settled and confirmed, drop it.
    Discard,
    /// A transient launch-record read fault: keep the job for a later retry.
    Retry(Box<AgentJob>),
}

/// Execution-time normalization every job goes through before it runs or joins a turn; a refused
/// job is settled and confirmed here, so it can never take the rest of the batch.
#[expect(clippy::too_many_lines)]
async fn validate_job(agent_id: &str, mut item: AgentJob) -> Validated {
    // A report whose record was stopped after it was routed is withdrawn: the durable row is the
    // authority, and `stop` deleted it, so this copy must not arrive.
    if !crate::jobs::envelope_wanted(&item).await {
        info!(
            agent_id = %agent_id,
            pending_job = ?item.pending_job_id,
            "Message router: the envelope was withdrawn — discarding",
        );
        confirm_pending_delivery(&item).await;
        return Validated::Discard;
    }
    // TicketComment jobs NEVER reach the consumer loop — `try_route()` delivers them to agents
    // draining in `llm_loop`.
    if item.kind == MessageKind::TicketComment {
        warn!(
            agent_id = %agent_id,
            "Consumer loop received TicketComment — was try_route() used instead of route()? Discarding",
        );
        confirm_pending_delivery(&item).await;
        return Validated::Discard;
    }

    let launch = match resolve_launch_for_job(agent_id, &item).await {
        Ok(launch) => launch,
        Err(e) if crate::launch_record::is_corrupt_error(&e) => {
            // An unreadable stored row can never resolve: refuse this item alone instead of
            // wedging the conversation and starving every later queued message.
            warn!(
                agent_id = %agent_id,
                pending_job = ?item.pending_job_id,
                error = %e,
                "Message router: unreadable launch record — dropping the job",
            );
            crate::jobs::settle_dropped(
                item.pending_job_id.as_deref(),
                "its launch record is unreadable",
            )
            .await;
            confirm_pending_delivery(&item).await;
            return Validated::Discard;
        }
        Err(e) => {
            warn!(
                agent_id = %agent_id,
                pending_job = ?item.pending_job_id,
                error = %e,
                "Message router: could not resolve a job's launch — keeping the job queued",
            );
            return Validated::Retry(Box::new(item));
        }
    };
    // An internal custom-role stage is not a durable launch: its reply runs as the shipped base
    // role named by the stage address pin, never a live-role lookup.
    if launch.is_none()
        && item.role == Role::Custom
        && let Some(stage_role) = crate::address::AgentAddress::parse(agent_id)
            .and_then(|address| address.ticket_staffed_role())
    {
        item.role = stage_role;
    }
    // A launch and the role are one fact: derive the role from the launch FIRST, so a job cannot
    // smuggle a launch past the guards.
    item.role = item.role.for_launch(launch.as_ref());

    // Execution-time invariant: pinned roles (Assistant) never run outside the user's personal
    // workspace; empty-user envelopes are refused.
    let Some(pinned_ws) =
        crate::users::enforce_personal_pinning(item.role, &item.workspace_name, &item.user_name)
    else {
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
        return Validated::Discard;
    };
    item.workspace_name = pinned_ws;

    // A custom-role job is meaningless without its launch, and a branch whose record was since
    // deleted must never resume with a definition that is gone. Both are refused here.
    let worker_branch_expected =
        item.launch_id.is_some() || crate::address::is_launch_branch_id(agent_id);
    if item.role == Role::Custom || (item.role == Role::Worker && worker_branch_expected) {
        let refusal = match launch.as_ref() {
            None => Some(if item.role == Role::Custom {
                "the job carries no custom-role launch"
            } else {
                "the job carries no worker-branch launch"
            }),
            Some(launch) if item.role == Role::Custom => {
                match crate::custom_role::get(&launch.name).await {
                    Ok(Some(_)) => None,
                    Ok(None) => Some("the custom role no longer exists"),
                    Err(e) => {
                        // A transient read failure is not a verdict: run the turn and let the error
                        // surface later.
                        warn!(
                            agent_id = %agent_id,
                            role = %launch.name,
                            error = %e,
                            "Message router: custom role lookup failed — running the turn anyway",
                        );
                        None
                    }
                }
            }
            Some(_) => None,
        };
        if let Some(refusal) = refusal {
            warn!(
                agent_id = %agent_id,
                reason = %refusal,
                "Message router: refusing a branch job",
            );
            // A chain step that cannot run stops its chain — never a silent drop: the chain's
            // failure IS the delivery, and `chain::fail` drops its rows, this job's envelope
            // included.
            if let Some(chain) = launch.as_ref().and_then(|l| l.chain.as_deref()) {
                crate::tools::chain::fail(chain, refusal).await;
                return Validated::Discard;
            }
            crate::jobs::settle_dropped(item.pending_job_id.as_deref(), refusal).await;
            confirm_pending_delivery(&item).await;
            return Validated::Discard;
        }
    }
    if let Some(chain) = launch.as_ref().and_then(|l| l.chain.as_deref())
        && crate::jobs::chain_stopped(&chain.id).await != Some(false)
    {
        confirm_pending_delivery(&item).await;
        return Validated::Discard;
    }
    Validated::Valid(Box::new(ResolvedJob { job: item, launch }))
}

/// What a consumer loop waiting on an empty queue gets next.
#[expect(clippy::large_enum_variant)] // one job per pull, moved into the queue and never copied
enum Next {
    Job(AgentJob),
    /// A note arrived and must become the next turn.
    Note,
    Stop,
}

/// The next job of a conversation with nothing queued: one from the queue, a wake for a note that
/// arrived meanwhile, or the end of the loop.
async fn next_job(
    rx: &mut mpsc::UnboundedReceiver<AgentJob>,
    inbox: &NoteInbox,
    shutdown: &CancellationToken,
) -> Next {
    tokio::select! {
        job = rx.recv() => job.map_or(Next::Stop, Next::Job),
        () = shutdown.cancelled() => Next::Stop,
        () = note_arrived(inbox) => Next::Note,
    }
}

/// The Running Agents group a turn belongs to: a chain step or a branch launch is a group, while a
/// plain built-in turn stays a singleton.
fn turn_work(turn_launch: Option<&crate::Launch>) -> crate::work_unit::WorkUnit {
    let Some(launch) = turn_launch else {
        return crate::work_unit::WorkUnit::Turn;
    };
    if let Some(chain) = launch.chain.as_deref() {
        return crate::work_unit::WorkUnit::Chain {
            id: chain.id.clone(),
            label: chain.task.clone(),
        };
    }
    if launch.role.launch_branch_kind().is_some() {
        return crate::work_unit::WorkUnit::Launch {
            id: launch.agent_id.clone(),
            label: crate::launch::display_label(
                launch.role,
                &launch.name,
                launch.identifier.as_deref(),
            ),
        };
    }
    crate::work_unit::WorkUnit::Turn
}

/// The launch a job runs under: its referenced launch record (the full snapshot when the job says
/// `launch_own`, else the delegation view with no chain/extract/suppression), else the branch
/// session's current launch snapshot as a delegation view, else none.
async fn resolve_launch_for_job(
    agent_id: &str,
    job: &AgentJob,
) -> anyhow::Result<Option<crate::Launch>> {
    let conn = &crate::session::store().conn;
    let launch = if let Some(launch_id) = job.launch_id.as_deref() {
        match crate::launch_record::get(conn, launch_id).await? {
            Some(launch) if job.launch_own => Some(launch),
            Some(launch) => Some(launch.delegation_snapshot()),
            None => None,
        }
    } else if crate::address::is_launch_branch_id(agent_id) {
        crate::launch_record::session_launch(conn, agent_id)
            .await?
            .map(|launch| launch.delegation_snapshot())
    } else {
        None
    };
    Ok(launch)
}

/// Aborts the turn task if the consumer that owns it unwinds, so an orphaned turn never races a
/// retry under the same agent id.
struct TurnAbortGuard(tokio::task::AbortHandle);

impl Drop for TurnAbortGuard {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// The consumer task for one agent: one turn at a time in queue order. Conversational messages
/// join the running turn at its nearest round boundary; a contract-bearing launch runs alone.
#[expect(clippy::too_many_lines)]
async fn consumer_loop(
    agent_id: String,
    mut rx: mpsc::UnboundedReceiver<AgentJob>,
    inbox: Arc<NoteInbox>,
) {
    let shutdown = crate::shutdown::shutdown_token();
    let mut waiting: std::collections::VecDeque<AgentJob> = std::collections::VecDeque::new();
    // The last turn's envelope: a note that outlived its turn runs as the next turn of the SAME
    // conversation — its branch, folder and account — never as an anonymous one.
    let mut shape: Option<AgentJob> = None;
    let mut resolve_backoff_ms: u64 = 250;

    loop {
        if shutdown.is_cancelled() {
            info!(agent_id = %agent_id, "Message router: shutting down — queue drained");
            break;
        }
        // Shutdown/drain: stop pulling after the current job; the one already pulled completes.
        if crate::shutdown::aborting() {
            info!(agent_id = %agent_id, "Message router: draining — no new jobs pulled");
            break;
        }

        // A note pushed while no turn was draining it becomes the next turn of this conversation,
        // in arrival order.
        adopt_notes(&inbox, shape.as_ref(), &mut waiting);

        if waiting.is_empty() {
            match next_job(&mut rx, &inbox, &shutdown).await {
                Next::Job(job) => waiting.push_back(job),
                Next::Note => continue,
                Next::Stop => {
                    if shutdown.is_cancelled() {
                        info!(agent_id = %agent_id, "Message router: shutting down (global shutdown)");
                    }
                    break;
                }
            }
        }
        while let Ok(job) = rx.try_recv() {
            waiting.push_back(job);
        }

        // Validate the leading jobs to form this turn: a contract-bearing or service job runs
        // alone, while conversational jobs of any envelope batch in arrival order.
        let mut validated: Vec<ResolvedJob> = Vec::new();
        let mut requeued = false;
        while let Some(item) = waiting.pop_front() {
            match validate_job(&agent_id, item).await {
                Validated::Discard => {}
                Validated::Retry(item) => {
                    waiting.push_front(*item);
                    for resolved in validated.drain(..).rev() {
                        waiting.push_front(resolved.job);
                    }
                    requeued = true;
                    break;
                }
                Validated::Valid(resolved) => {
                    let resolved = *resolved;
                    let conversational = is_conversational(&resolved.job, resolved.launch.as_ref());
                    if !validated.is_empty() && !conversational {
                        waiting.push_front(resolved.job);
                        break;
                    }
                    validated.push(resolved);
                    if !conversational {
                        break;
                    }
                }
            }
        }
        if requeued {
            // The batch was requeued for a transient read: back off instead of spinning, keeping
            // the original batch order intact.
            let delay = resolve_backoff_ms;
            resolve_backoff_ms = (delay * 2).min(5_000);
            tokio::select! {
                () = shutdown.cancelled() => break,
                () = tokio::time::sleep(std::time::Duration::from_millis(delay)) => {}
            }
            continue;
        }
        resolve_backoff_ms = 250;
        // The answer's destination — surface, user, channel, reply target — is the last item's;
        // every message keeps its own origin for framing and file roots.
        let Some(ResolvedJob {
            job,
            launch: turn_launch,
        }) = validated.pop()
        else {
            continue;
        };
        shape = Some(job.clone());
        let suppressed = turn_launch.as_ref().is_some_and(|l| l.suppressed);
        let queued = validated;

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
                for (item, launch) in queued
                    .iter()
                    .map(|item| (&item.job, item.launch.as_ref()))
                    .chain(std::iter::once((&job, turn_launch.as_ref())))
                {
                    report_unrunnable_branch(item, launch).await;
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

        // Mid-turn messages extend this root set as they arrive.
        let queued_jobs: Vec<&AgentJob> = queued.iter().map(|item| &item.job).collect();
        let (mut file_roots, users) = turn_delivery_inputs(&job, &ws.path, &queued_jobs).await;

        let role = job.role;

        let typing_tasks = setup_typing(&users).await;
        broadcast_typing(&users, &job.workspace_name, true);

        // Each item the turn answers becomes its own message, in queue order.
        let mut messages: Vec<String> = Vec::with_capacity(queued.len() + 1);
        for item in &queued {
            messages.push(incoming_content(&item.job).await);
        }
        messages.push(incoming_content(&job).await);

        // The admin gets the Assistant's widened toolset and role prompt; everyone else the guest
        // Assistant. A branch launch is one Running Agents group; a built-in turn stays plain.
        let work = turn_work(turn_launch.as_ref());
        let mut pending_job_ids: Vec<Option<&str>> = queued
            .iter()
            .map(|item| item.job.pending_job_id.as_deref())
            .collect();
        pending_job_ids.push(job.pending_job_id.as_deref());
        let initial_records: Vec<TurnRecord> = queued
            .iter()
            .map(|item| &item.job)
            .chain(std::iter::once(&job))
            .filter_map(TurnRecord::of)
            .collect();
        let mut pending_initial_records = initial_records.clone();
        let (answer_tx, mut answer_rx) = mpsc::unbounded_channel::<TurnAnswer>();
        let mut queue_open = true;
        let answer_work = (work != WorkUnit::Turn).then(|| work.clone());
        let turn_messages = messages;
        let turn_pending: Vec<Option<String>> = pending_job_ids
            .iter()
            .map(|id| id.map(str::to_string))
            .collect();
        let turn_notes: Vec<bool> = queued
            .iter()
            .map(|item| item.job.kind == MessageKind::AgentNote)
            .chain(std::iter::once(job.kind == MessageKind::AgentNote))
            .collect();
        let turn_ws = ws.clone();
        let spawn_launch = turn_launch.clone();
        let turn_agent_id = agent_id.clone();
        let turn_user = job.user_name.clone();
        let turn_channel = job.channel.clone();
        let advances_pointer = job.launch_own;
        // The turn runs on its own task: the select handlers below touch the same stores, and in
        // one task the turn's open writer transaction would deadlock or refuse their reads. The
        // guard aborts it if the consumer unwinds, so no orphaned turn can race a retry.
        let mut turn = tokio::spawn(async move {
            let message_refs: Vec<&str> = turn_messages.iter().map(String::as_str).collect();
            let pending_ids: Vec<Option<&str>> =
                turn_pending.iter().map(Option::as_deref).collect();
            crate::agent::run_agent_with_sources(
                turn_agent_id,
                role,
                &turn_ws,
                work,
                &message_refs,
                &pending_ids,
                &turn_notes,
                None,
                turn_user,
                turn_channel,
                None,
                false,
                None,
                spawn_launch.map(|launch| crate::agent::RunAs::Launch {
                    launch,
                    advances_pointer,
                }),
                Some(answer_tx),
            )
            .await
        });
        let _turn_abort = TurnAbortGuard(turn.abort_handle());
        let delivery = TurnDelivery {
            agent_id: &agent_id,
            job: &job,
            role,
            turn_launch: turn_launch.as_ref(),
            users: &users,
            ws_path: &ws.path,
            queued: &queued,
            recovered: false,
        };
        let contract_turn = is_contract_launch(turn_launch.as_ref(), job.launch_own);
        let mut intermediate_kept: Vec<String> = Vec::new();
        let mut answered = false;
        let joined = loop {
            tokio::select! {
                done = &mut turn => break done,
                Some(answer) = answer_rx.recv() => {
                    deliver_intermediate(
                        &delivery,
                        answer,
                        &mut pending_initial_records,
                        &mut file_roots,
                        &mut intermediate_kept,
                    )
                    .await;
                    answered = true;
                }
                pulled = rx.recv(), if queue_open => match pulled {
                    Some(next) => {
                        if contract_turn {
                            waiting.push_back(next);
                        } else {
                            handle_mid_turn_job(
                                &agent_id,
                                &mut file_roots,
                                &inbox,
                                &mut waiting,
                                next,
                            )
                            .await;
                        }
                    }
                    None => queue_open = false,
                },
            }
        };
        let (mut agent, response) = match joined {
            Ok(pair) => pair,
            Err(e) if e.is_panic() => {
                stop_typing_tasks(typing_tasks).await;
                broadcast_typing(&users, &job.workspace_name, false);
                std::panic::resume_unwind(e.into_panic())
            }
            Err(e) => {
                warn!(agent_id = %agent_id, error = %e, "Message router: turn task ended unexpectedly");
                stop_typing_tasks(typing_tasks).await;
                broadcast_typing(&users, &job.workspace_name, false);
                continue;
            }
        };
        // Roots of every message the turn drained itself (notes, ticket comments, awaited results).
        file_roots.extend_paths(&agent.file_roots);
        // Answers sent just before the turn finished still go out before its final one.
        while let Ok(answer) = answer_rx.try_recv() {
            deliver_intermediate(
                &delivery,
                answer,
                &mut pending_initial_records,
                &mut file_roots,
                &mut intermediate_kept,
            )
            .await;
            answered = true;
        }

        stop_typing_tasks(typing_tasks).await;
        broadcast_typing(&users, &job.workspace_name, false);

        // The records this turn's messages carry: the batch it started with plus every message it
        // drained mid-turn.
        let all_records: Vec<TurnRecord> = initial_records
            .iter()
            .cloned()
            .chain(agent.turn_records.iter().cloned())
            .collect();
        let mut remaining_records: Vec<TurnRecord> = std::mem::take(&mut pending_initial_records);
        remaining_records.append(&mut agent.unanswered_records);

        // A chain step's answer goes on to the next step, or comes back as the chain's final
        // answer. A turn that produced no answer is a failure inside a chain. A deliberate stop
        // delivers nothing; a step a freeze cut short ends its chain quietly.
        if let Some(chain) = turn_launch.as_ref().and_then(|l| l.chain.as_deref()) {
            let settled = if agent.is_paused_frozen() {
                crate::tools::chain::stop_quietly(chain).await;
                true
            } else if agent.cut_short() {
                true
            } else {
                let reason = agent.failure_reason("the step ended without an answer");
                crate::tools::chain::settle(chain, Some(&agent_id), response.as_deref(), &reason)
                    .await
            };
            // A drain keeps the step's record for the next boot: the chain must not die with
            // neither an advance nor a failure. A step whose notice could not be queued durably
            // keeps its pending envelope too, so a later replay retries the delivery.
            if !crate::shutdown::aborting() {
                let mut kept = intermediate_kept;
                if !settled && let Some(id) = job.pending_job_id.as_deref() {
                    kept.push(id.to_string());
                }
                confirm_records_delivery(&all_records, &kept).await;
            }
            agent.maybe_summarize_after_delivery().await;
            continue;
        }

        let Some(response) = response else {
            // A turn cut by a drain or force-cancel keeps its records and pending envelopes: the
            // session is durable, so boot replay and dead-session recovery finish the work.
            if matches!(
                agent.stop(),
                Some(crate::stop::StopReason::Drain | crate::stop::StopReason::Shutdown)
            ) {
                tracing::info!(
                    agent_id = %agent_id,
                    "Message router: turn cut by drain/shutdown — keeping its work for recovery"
                );
                continue;
            }
            // A workspace freeze stops the turn without failing it: the pending envelope and its
            // record stay, and nothing is reported as a failure. Resuming the workspace answers it
            // — no restart, no recovery poller.
            if agent.is_paused_frozen() {
                if !answered && job.kind == MessageKind::UserMessage {
                    deliver_unregistered_user_response(
                        crate::prompt::load_prompt("paused_turn.md").trim(),
                        &job,
                        &role,
                        &file_roots.roots,
                    )
                    .await;
                }
                continue;
            }
            // The record is the same truth as the ticket history: a handover that produced no
            // answer must not read as running, and a deliberate stop ends it without a delivery
            // notice. One still queued when a drain stops the consumer keeps `running` and boot
            // replay completes it.
            let reason = agent.failure_reason("the turn ended without an answer");
            fail_turn_outcomes(&agent, &job, &remaining_records, &reason).await;
            // A custom role's failure produces no answer: deliver the durable notice to the admin's
            // Assistant — never the emoji, never anything to the owner. A worker branch's failure
            // goes into the asking conversation.
            let mut kept_launches = intermediate_kept;
            if !suppressed {
                if role == Role::Custom {
                    if !agent.cut_short()
                        && let Some(launch) = turn_launch.as_ref()
                    {
                        let asker = asker_of(launch).await;
                        if !route_custom_role_message(
                            crate::prompt::load_prompt("custom_role_failure.md").trim(),
                            &launch.name,
                            &job.workspace_name,
                            launch.identifier.as_deref(),
                            asker.as_ref(),
                            job.pending_job_id.as_deref(),
                        )
                        .await
                            && let Some(id) = job.pending_job_id.as_deref()
                        {
                            kept_launches.push(id.to_string());
                        }
                    }
                } else if let Some(launch) = turn_launch
                    .as_ref()
                    .filter(|launch| launch.role == Role::Worker)
                {
                    if !agent.cut_short() {
                        kept_launches.extend(
                            route_worker_branch_reports(
                                &agent_id,
                                &worker_failure_text(),
                                launch,
                                &ws.path,
                                &job,
                                &queued,
                                false,
                            )
                            .await,
                        );
                    }
                }
                // The emoji only for a `UserMessage` job whose agent truly failed; internal kinds
                // get no feedback, and a deliberate stop emits nothing.
                else if job.kind == MessageKind::UserMessage && !agent.cut_short() {
                    deliver_unregistered_user_response(
                        AGENT_FAILURE_EMOJI,
                        &job,
                        &role,
                        &file_roots.roots,
                    )
                    .await;
                }
            }
            confirm_records_delivery(&all_records, &kept_launches).await;
            continue;
        };

        // A turn that delivers nothing: a sleep ended it deliberately — the channels get nothing,
        // but the at-least-once boundary is still confirmed.
        if agent.sleep_ended {
            settle_answer_outcome(&agent_id, &job, &remaining_records, "").await;
            confirm_pause_notices_records(&remaining_records).await;
            confirm_records_delivery(&all_records, &intermediate_kept).await;
            continue;
        }

        // A schema the caller asked for replaces the answer with the JSON document that matches it;
        // a transformation that fails forwards the whole answer unchanged.
        let Some(response) = answer_to_deliver(
            &job,
            turn_launch.as_ref(),
            &agent,
            &agent_id,
            answer_work,
            response,
        )
        .await
        else {
            if matches!(
                agent.stop(),
                Some(crate::stop::StopReason::Drain | crate::stop::StopReason::Shutdown)
            ) {
                tracing::info!(
                    agent_id = %agent_id,
                    "Message router: answer cut by drain/shutdown — keeping its work for recovery"
                );
                continue;
            }
            fail_turn_outcomes(
                &agent,
                &job,
                &remaining_records,
                &agent.failure_reason("the turn ended without an answer"),
            )
            .await;
            confirm_records_delivery(&all_records, &intermediate_kept).await;
            continue;
        };

        // The answer is final and unwrapped here, so the record and the conversation carry the same
        // text.
        // Manager: a durable `<manager-message>` into the admin's Assistant or back into the asking
        // branch. Custom role: `<custom-role-message>`. Worker branch: `<worker-report>`.
        let mut kept_launches = intermediate_kept;
        kept_launches.extend(
            delivery
                .deliver_answer(&response, &remaining_records, true, &file_roots.roots)
                .await,
        );
        // The schema a step asked for is spent the moment its answer is delivered.
        clear_spent_schema(turn_launch.as_ref(), &queued).await;
        confirm_records_delivery(&all_records, &kept_launches).await;

        // A long-lived chat role's session over a summary trigger compacts here, after this reply
        // is delivered and its pending row confirmed, in the pause before the user's next message.
        agent.maybe_summarize_after_delivery().await;
    }
    inbox.close();
}

/// The delivery context one turn's answers share: its envelope, role, launch and users.
struct TurnDelivery<'a> {
    agent_id: &'a str,
    job: &'a AgentJob,
    role: Role,
    turn_launch: Option<&'a crate::Launch>,
    users: &'a [UserRecord],
    ws_path: &'a str,
    queued: &'a [ResolvedJob],
    /// Delivering a turn whose answer was persisted by a stopped process: a report already queued
    /// for the record is not queued again.
    recovered: bool,
}

impl TurnDelivery<'_> {
    /// A recovered turn's report already queued for its record is not queued again.
    async fn report_already_known(&self, asker: Option<&Asker>, record: Option<&str>) -> bool {
        if !self.recovered {
            return false;
        }
        let Some(record) = record else {
            return false;
        };
        report_known(&report_target(asker), record).await
    }

    /// Deliver one answer through the turn's own envelope; returns launch records whose report
    /// could not be persisted. The final answer of a worker branch reports under every launch the
    /// turn answers, an intermediate one under its own record. A suppressed launch delivers
    /// nothing.
    async fn deliver(
        &self,
        answer: &str,
        record: Option<&str>,
        final_answer: bool,
        file_roots: &[std::path::PathBuf],
    ) -> Vec<String> {
        if self.turn_launch.is_some_and(|launch| launch.suppressed) {
            return Vec::new();
        }
        let mut kept = Vec::new();
        match self.role {
            Role::Manager => {
                let asker = match self.turn_launch.and_then(|l| l.reply_to.as_deref()) {
                    Some(asker) if asker_alive(asker).await => Some(asker.clone()),
                    _ => None,
                };
                if self.report_already_known(asker.as_ref(), record).await {
                    return kept;
                }
                let delivered = match asker {
                    Some(reply) => {
                        route_manager_reply_to_custom(
                            answer,
                            &self.job.workspace_name,
                            &reply,
                            record,
                        )
                        .await
                    }
                    None => route_manager_notify(answer, &self.job.workspace_name, record).await,
                };
                if !delivered && let Some(record) = record {
                    kept.push(record.to_string());
                }
            }
            Role::Custom => {
                if let Some(launch) = self.turn_launch {
                    let asker = asker_of(launch).await;
                    if !answer.is_empty() {
                        if self.report_already_known(asker.as_ref(), record).await {
                            return kept;
                        }
                        let delivered = route_custom_role_message(
                            answer,
                            &launch.name,
                            &self.job.workspace_name,
                            launch.identifier.as_deref(),
                            asker.as_ref(),
                            record,
                        )
                        .await;
                        if !delivered && let Some(record) = record {
                            kept.push(record.to_string());
                        }
                    }
                }
            }
            Role::Worker => {
                if let Some(launch) = self.turn_launch.filter(|l| l.role == Role::Worker) {
                    if !answer.is_empty() {
                        if final_answer {
                            kept.extend(
                                route_worker_branch_reports(
                                    self.agent_id,
                                    answer,
                                    launch,
                                    self.ws_path,
                                    self.job,
                                    self.queued,
                                    self.recovered,
                                )
                                .await,
                            );
                        } else if !route_worker_branch_message(answer, launch, self.ws_path, record)
                            .await
                            && let Some(record) = record
                        {
                            kept.push(record.to_string());
                        }
                    }
                } else {
                    error!(
                        agent_id = %self.agent_id,
                        "Message router: worker job carries no worker-branch launch — report dropped",
                    );
                }
            }
            _ => {
                if self.users.is_empty() {
                    deliver_unregistered_user_response(answer, self.job, &self.role, file_roots)
                        .await;
                } else {
                    deliver_single_user_response(
                        answer,
                        &self.users[0],
                        self.job,
                        &self.role,
                        file_roots,
                    )
                    .await;
                }
            }
        }
        kept
    }

    /// Settle the records one answer covers, deliver it through the turn's envelope, and confirm
    /// the covered pending rows.
    async fn deliver_answer(
        &self,
        answer: &str,
        records: &[TurnRecord],
        final_answer: bool,
        file_roots: &[std::path::PathBuf],
    ) -> Vec<String> {
        settle_answer_outcome(self.agent_id, self.job, records, answer).await;
        confirm_pause_notices_records(records).await;
        let mut record = None;
        for candidate in records.iter().rev() {
            let Some(id) = candidate.pending_job_id.as_deref() else {
                continue;
            };
            if !candidate.note {
                record = Some(id);
                break;
            }
            record.get_or_insert(id);
        }
        let kept = self.deliver(answer, record, final_answer, file_roots).await;
        confirm_records_delivery(records, &kept).await;
        kept
    }
}

/// Deliver one answer the turn produced before continuing, extending the turn's file roots and
/// settling/confirming every record that answer covers.
async fn deliver_intermediate(
    delivery: &TurnDelivery<'_>,
    answer: TurnAnswer,
    pending_initial_records: &mut Vec<TurnRecord>,
    file_roots: &mut TurnFileRoots,
    intermediate_kept: &mut Vec<String>,
) {
    file_roots.extend_paths(&answer.file_roots);
    let mut records = std::mem::take(pending_initial_records);
    records.extend(answer.records);
    intermediate_kept.extend(
        delivery
            .deliver_answer(&answer.text, &records, false, &file_roots.roots)
            .await,
    );
}

/// Stop every typing indicator task a turn started.
async fn stop_typing_tasks(tasks: Vec<(CancellationToken, tokio::task::JoinHandle<()>)>) {
    for (cancel, handle) in tasks {
        cancel.cancel();
        stop_typing(handle).await;
    }
}

/// Validate a message that arrived while a turn was running and either inject it into that turn's
/// inbox (extending the turn's file roots) or queue it for a turn of its own.
async fn handle_mid_turn_job(
    agent_id: &str,
    file_roots: &mut TurnFileRoots,
    inbox: &NoteInbox,
    waiting: &mut std::collections::VecDeque<AgentJob>,
    job: AgentJob,
) {
    match validate_job(agent_id, job).await {
        Validated::Discard => {}
        Validated::Retry(job) => waiting.push_back(*job),
        Validated::Valid(resolved) => {
            let resolved = *resolved;
            if is_conversational(&resolved.job, resolved.launch.as_ref()) {
                file_roots.add_job(&resolved.job).await;
                inbox.pending.lock().unwrap_poison().push(resolved.job);
                inbox.changed.notify_one();
            } else {
                waiting.push_back(resolved.job);
            }
        }
    }
}

/// The schema a turn asked for is spent once its answer is delivered: it must not shape a later
/// turn — or a recovery — that asked for none. Each launch's own record settles its own schema.
async fn clear_spent_schema(turn_launch: Option<&crate::Launch>, queued: &[ResolvedJob]) {
    let conn = &crate::session::store().conn;
    let mut ids: Vec<String> = Vec::new();
    for launch in turn_launch
        .into_iter()
        .chain(queued.iter().filter_map(|item| item.launch.as_ref()))
    {
        if launch.extract.is_some()
            && let Some(id) = launch.id.as_deref()
            && !ids.iter().any(|known| known == id)
        {
            ids.push(id.to_string());
        }
    }
    for id in ids {
        if let Err(e) = crate::launch_record::clear_extract(conn, &id).await {
            warn!(launch = %id, error = %e, "Failed to clear the spent schema");
        }
    }
}

/// The answer a turn delivers and the shape it came back in: its JSON form when the job asked for a
/// schema, else the answer itself. `None` when the agent was stopped — the answer is discarded
/// then, and a drain is not a stop.
async fn answer_to_deliver(
    job: &AgentJob,
    launch: Option<&crate::Launch>,
    agent: &crate::Agent,
    agent_id: &str,
    parent: Option<WorkUnit>,
    answer: String,
) -> Option<String> {
    let Some(extract) = launch.and_then(|launch| launch.extract.as_ref()) else {
        return Some(answer);
    };
    if agent.is_cancelled() {
        return None;
    }
    let transformed = crate::extract::answer_as_json(
        Some(extract),
        &crate::extract::StepContext {
            role: job.role,
            usage_role: launch.and_then(crate::Launch::custom_role_name),
            usage_user: (job.role == Role::Assistant).then_some(job.user_name.as_str()),
            workspace: &job.workspace_name,
            conversation: Some(agent_id),
            parent,
        },
        &answer,
    )
    .await;
    (!agent.cut_short()).then_some(transformed)
}

/// The `<worker-report>` notice a failed worker turn reports, shared by the live turn and recovery.
pub(crate) fn worker_failure_text() -> String {
    crate::prompt::load_prompt("worker_failure.md")
        .trim()
        .to_string()
}

// A workspace-stop notice is consumed ONLY by a turn that ran to completion, whether or not the
// Manager said anything. A failed or cut-short turn leaves the row to the delivery loop.
async fn confirm_pause_notices_records(records: &[TurnRecord]) {
    for id in records
        .iter()
        .filter_map(|record| record.pause_notice_id.as_deref())
    {
        crate::pipeline::notice::confirm_delivered(id).await;
    }
}

// Consumer-confirmed delivery: delete the durable `pending_jobs` row after the agent ran, also on
// the refusal paths. One sync retry, then log-and-continue: a duplicate re-delivery at next boot is
// accepted. A built-in role's workspace-not-found row is never confirmed, so it re-routes and skips
// at every boot until the workspace returns.
pub(crate) async fn confirm_pending_delivery(job: &AgentJob) {
    let Some(id) = job.pending_job_id.as_deref() else {
        return;
    };
    confirm_pending_id(id, &[]).await;
}

async fn confirm_pending_id(id: &str, kept_launches: &[String]) {
    if kept_launches.iter().any(|record| record == id) {
        return;
    }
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

/// Confirm every message the turn carried: each carries its own durable pending row.
async fn confirm_records_delivery(records: &[TurnRecord], kept_launches: &[String]) {
    for id in records
        .iter()
        .filter_map(|record| record.pending_job_id.as_deref())
    {
        confirm_pending_id(id, kept_launches).await;
    }
}

/// Settle the records whose messages were injected into a turn that is ending on pause: the
/// generated answer covers them, so they are settled and their pending rows confirmed rather than
/// replayed on unpause.
pub(crate) async fn settle_paused_records(records: &[TurnRecord], answer: &str) {
    settle_answer_records(records, answer).await;
    confirm_pause_notices_records(records).await;
    confirm_records_delivery(records, &[]).await;
}

/// Settle the records one delivered answer answered. A recovery retry settles only the records
/// whose launch messages share its own answered turn — an answer never crosses to another record
/// of the same conversation.
async fn settle_answer_outcome(
    agent_id: &str,
    job: &AgentJob,
    records: &[TurnRecord],
    answer: &str,
) {
    if job.kind == MessageKind::RecoveryRetry {
        settle_recovery_records(agent_id, job, Outcome::Done, None, Some(answer)).await;
    }
    settle_answer_records(records, answer).await;
}

/// Settle the records a recovered turn's answer owns: its own record id and every record whose
/// launch message shares that turn.
async fn settle_recovery_records(
    agent_id: &str,
    job: &AgentJob,
    state: Outcome,
    reason: Option<&str>,
    answer: Option<&str>,
) {
    let Some(id) = job.pending_job_id.as_deref() else {
        return;
    };
    let mut ids = vec![id.to_string()];
    if let Ok(more) = crate::session::store()
        .pending_job_ids_in_turn(agent_id, id)
        .await
    {
        ids.extend(more);
    }
    ids.sort_unstable();
    ids.dedup();
    for id in ids {
        match state {
            Outcome::Done => {
                crate::jobs::settle_record_answered(&id, Outcome::Done, answer).await;
            }
            _ => crate::jobs::settle_record(&id, state, reason).await,
        }
    }
}

async fn settle_answer_records(records: &[TurnRecord], answer: &str) {
    for id in records
        .iter()
        .filter_map(|record| record.pending_job_id.as_deref())
    {
        crate::jobs::settle_record_answered(id, Outcome::Done, Some(answer)).await;
    }
}

/// End the records of the handovers this turn ended without an answer: a deliberate stop is
/// recorded as stopped, never as a failed launch.
async fn fail_turn_outcomes(
    agent: &crate::Agent,
    job: &AgentJob,
    records: &[TurnRecord],
    reason: &str,
) {
    let state = if agent.cut_short() {
        Outcome::Stopped
    } else {
        Outcome::Failed
    };
    if job.kind == MessageKind::RecoveryRetry {
        settle_recovery_records(&agent.agent_id, job, state, Some(reason), None).await;
    }
    for id in records
        .iter()
        .filter_map(|record| record.pending_job_id.as_deref())
    {
        crate::jobs::settle_record(id, state, Some(reason)).await;
    }
}

// Report a branch job whose launch names a folder that is gone: to the admin's Assistant (or the
// asking branch), never to the owner or a guest — the failure IS the delivery. Only the
// positively-gone case reports: a transient store failure keeps the plain skip, and a built-in
// role's row is kept so it re-routes when the workspace returns.
async fn report_unrunnable_branch(job: &AgentJob, launch: Option<&crate::Launch>) {
    if let Some(chain) = launch.and_then(|l| l.chain.as_deref()) {
        // The chain's failure IS the delivery, and `chain::fail` drops every row of the chain.
        crate::tools::chain::fail(chain, "the step's folder no longer exists").await;
        return;
    }
    // A caller that asked for no delivery is told nothing: the row is reclaimed.
    if launch.is_some_and(|l| l.suppressed) {
        confirm_pending_delivery(job).await;
        return;
    }
    let Some(launch) = launch.filter(|launch| launch.role.launch_branch_kind().is_some()) else {
        return;
    };
    if launch.role.launch_branch_kind() == Some(crate::launch::LaunchBranchKind::Worker) {
        if !route_worker_branch_message(
            &worker_failure_text(),
            launch,
            &job.workspace_name,
            job.pending_job_id.as_deref(),
        )
        .await
        {
            return;
        }
    } else {
        let asker = asker_of(launch).await;
        if !route_custom_role_message(
            crate::prompt::load_prompt("custom_role_failure.md").trim(),
            &launch.name,
            &job.workspace_name,
            launch.identifier.as_deref(),
            asker.as_ref(),
            job.pending_job_id.as_deref(),
        )
        .await
        {
            return;
        }
    }
    confirm_pending_delivery(job).await;
}

/// Start a live "typing…" indication on every channel each user is bound to and can show one on,
/// returning the tasks so the caller can cancel them with the turn.
///
/// One task per (channel, address): a channel with no `typing` capability is skipped, and so is an
/// address two users share. A channel that cannot resolve the user an address is skipped too, the
/// address being the channel's to produce.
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

/// The refusals one delivery collected, split by what became of the message that carried them: a
/// message the owner received lost only the attachment, one that never reached them lost the reply.
#[derive(Default)]
struct Refusals {
    arrived: Vec<RefusedMarker>,
    lost: Vec<RefusedMarker>,
}

impl Refusals {
    fn merge(&mut self, other: Self) {
        self.arrived.extend(other.arrived);
        self.lost.extend(other.lost);
    }
}

/// Resolve the recipient and send `response` on `channel`, returning the outcome so each delivery
/// function logs it in its own wording.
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

// The one spelling of the admin-pinning rule: a job for the single admin's Assistant, in his
// personal workspace, on `gui`, with no reply target and no branch. A constant identity, so no
// account-store hiccup can drop an envelope.
pub(crate) fn admin_assistant_job(
    content: String,
    kind: MessageKind,
    originating_workspace: Option<&str>,
) -> AgentJob {
    let mut job = AgentJob::new(
        content,
        crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME),
        crate::users::ADMIN_USER_NAME.to_string(),
        "gui",
        kind,
        Role::Assistant,
    );
    job.originating_workspace = originating_workspace.map(str::to_string);
    job
}

/// The content of a `<manager-message>` envelope for `response` produced in `source_workspace`, or
/// `None` for an empty response.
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

/// Auto-delivery hook: EVERY Manager response is also routed as a durable `<manager-message>` into
/// the admin's Assistant, with `source_workspace` so its markers stay authorized. `record` is the
/// record it reports on, so `stop` can withdraw it. `false` when the durable write failed.
async fn route_manager_notify(
    response: &str,
    source_workspace: &str,
    record: Option<&str>,
) -> bool {
    let Some(content) = manager_message_content(response, source_workspace) else {
        return true;
    };
    let job = admin_assistant_job(content, MessageKind::ManagerNotify, Some(source_workspace));
    deliver_report_durable(
        job,
        &admin_assistant_id(),
        record,
        "manager notify envelope",
    )
    .await
    .is_ok()
}

/// A job delivered into the conversation that asked for it: the destination is the asker's own
/// address, and it runs as the asker under the asking branch's launch snapshot, pinned by the
/// asker's launch id so a reply or report never inherits whichever launch last moved the session
/// pointer.
fn branch_job(
    content: String,
    asker: &Asker,
    kind: MessageKind,
    originating_workspace: Option<&str>,
) -> AgentJob {
    let mut job = AgentJob::new(
        content,
        asker.workspace.clone(),
        crate::users::ADMIN_USER_NAME.to_string(),
        "gui",
        kind,
        asker.role,
    );
    job.originating_workspace = originating_workspace.map(str::to_string);
    job.launch_id.clone_from(&asker.launch_id);
    job
}

/// Deliver a Manager's answer back into the custom-role branch that asked for it, tagged
/// `<manager-message>` as `dispatch`'s `manager` addressee promises. `record` is the record it
/// reports on, so `stop` can withdraw it. `false` when the durable write failed.
async fn route_manager_reply_to_custom(
    response: &str,
    source_workspace: &str,
    asker: &Asker,
    record: Option<&str>,
) -> bool {
    let Some(content) = manager_message_content(response, source_workspace) else {
        return true;
    };
    let job = branch_job(
        content,
        asker,
        MessageKind::ManagerNotify,
        Some(source_workspace),
    );
    deliver_report_durable(job, &asker.agent_id, record, "manager reply envelope")
        .await
        .is_ok()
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

/// Deliver a custom role's message — its answer, or the notice that its launch produced none — into
/// the conversation that asked: the asking branch, else the admin Assistant. `source_workspace`
/// travels in `originating_workspace`, so a file or media reference is validated against the folder
/// it was produced in. `record` is the record it reports on, so `stop` can withdraw it. `false`
/// when the durable write failed.
async fn route_custom_role_message(
    message: &str,
    role_name: &str,
    source_workspace: &str,
    identifier: Option<&str>,
    asker: Option<&Asker>,
    record: Option<&str>,
) -> bool {
    let (job, target) =
        custom_role_report_job(role_name, source_workspace, identifier, message, asker);
    deliver_report_durable(job, &target, record, "custom role envelope")
        .await
        .is_ok()
}

/// The conversation a report answers: the asking branch, else the admin Assistant.
fn report_target(asker: Option<&Asker>) -> String {
    asker.map_or_else(admin_assistant_id, |asker| asker.agent_id.clone())
}

/// The `<custom-role-message>` job for one custom role's `message` and the conversation it answers.
fn custom_role_report_job(
    role_name: &str,
    source_workspace: &str,
    identifier: Option<&str>,
    message: &str,
    asker: Option<&Asker>,
) -> (AgentJob, String) {
    let content = custom_role_envelope(role_name, source_workspace, identifier, message);
    match asker {
        Some(asker) => (
            branch_job(
                content,
                asker,
                MessageKind::CustomRoleNotify,
                Some(source_workspace),
            ),
            asker.agent_id.clone(),
        ),
        None => (
            admin_assistant_job(
                content,
                MessageKind::CustomRoleNotify,
                Some(source_workspace),
            ),
            admin_assistant_id(),
        ),
    }
}

/// Deliver a worker branch's message — its report, or the notice that its turn produced no answer —
/// into the conversation that asked: the asking custom role's branch, else the admin Assistant.
/// Returns false when the launch record must stay pending because its awaited report failed to
/// persist.
async fn route_worker_branch_message(
    message: &str,
    launch: &crate::Launch,
    folder: &str,
    record: Option<&str>,
) -> bool {
    let (job, target) = worker_report_envelope(launch, message, folder);
    route_worker_branch_envelope(job, &target, record).await
}

/// Route one already-built worker report envelope under its record (or as a plain handover).
async fn route_worker_branch_envelope(job: AgentJob, target: &str, record: Option<&str>) -> bool {
    let Some(record) = record else {
        stamp_and_route(job, target, "worker branch report envelope").await;
        return true;
    };
    if let Err(e) = queue_worker_report(job, target, record).await {
        warn!(
            pending_job = record,
            error = %e,
            "Failed to queue a worker branch's report — keeping its launch record",
        );
        return false;
    }
    true
}

/// The `<worker-report>` job for one worker branch's `message` built in `folder`, with the
/// conversation that asked for it.
fn worker_report_envelope(
    launch: &crate::Launch,
    message: &str,
    folder: &str,
) -> (AgentJob, String) {
    let job = worker_report_job(
        folder,
        launch.identifier.as_deref(),
        message,
        launch.reply_to.as_deref(),
    );
    let target = launch
        .reply_to
        .as_ref()
        .map_or_else(admin_assistant_id, |asker| asker.agent_id.clone());
    (job, target)
}

/// The `<worker-report>` job for `message` built in `folder` addressed to `asker`, else the admin's
/// Assistant. Neither arm sets `originating_workspace`.
fn worker_report_job(
    folder: &str,
    identifier: Option<&str>,
    message: &str,
    asker: Option<&Asker>,
) -> AgentJob {
    let content = crate::tools::build_worker_envelope(folder, identifier, message);
    match asker {
        Some(asker) => branch_job(content, asker, MessageKind::ImplementResult, None),
        None => admin_assistant_job(content, MessageKind::ImplementResult, None),
    }
}

/// Persist a worker report under its launch record and route it unless a waiting session consumes
/// the queued row. A report that cannot be persisted is refused: the launch stays pending and its
/// recovery retry keeps the stage waiting.
async fn queue_worker_report(job: AgentJob, target: &str, record: &str) -> anyhow::Result<()> {
    deliver_report_durable(job, target, Some(record), "worker branch report").await
}

/// Deliver a worker branch's final response under every launch the turn answers, each report
/// routed to the asker that made that launch. Returns the launch records whose awaited report could
/// not be persisted and therefore must not be confirmed. A normal turn reports under the launches
/// its batch carried and every launch whose launch message shares the answered turn; a recovered
/// turn reports each pending launch from its own persisted answer.
async fn route_worker_branch_reports(
    agent_id: &str,
    message: &str,
    turn_launch: &crate::Launch,
    folder: &str,
    job: &AgentJob,
    queued: &[ResolvedJob],
    recovered: bool,
) -> Vec<String> {
    if job.kind == MessageKind::RecoveryRetry {
        return route_recovered_worker_reports(agent_id, message, turn_launch, folder, job).await;
    }
    let mut targets: Vec<(String, crate::Launch)> = Vec::new();
    for (item, item_launch) in queued
        .iter()
        .map(|item| (&item.job, item.launch.as_ref()))
        .chain(std::iter::once((job, Some(turn_launch))))
    {
        let Some(record) = item.pending_job_id.as_deref() else {
            continue;
        };
        if item.kind == MessageKind::AgentNote {
            continue;
        }
        if targets.iter().any(|(known, _)| known == record) {
            continue;
        }
        if let Some(launch) = item_launch.filter(|launch| launch.role == Role::Worker) {
            targets.push((record.to_string(), launch.clone()));
        }
    }
    if let Some(record) = job.pending_job_id.as_deref() {
        match crate::session::store()
            .pending_job_ids_in_turn(agent_id, record)
            .await
        {
            Ok(records) => {
                for record in records {
                    if targets.iter().any(|(known, _)| known == &record) {
                        continue;
                    }
                    match crate::jobs::pending_worker_launch(&record).await {
                        Ok(Some(launch)) => targets.push((record, launch)),
                        Ok(None) => {}
                        Err(e) => {
                            tracing::warn!(
                                agent_id = %agent_id,
                                pending_job = %record,
                                error = %e,
                                "Failed to read a launch sharing the answered turn",
                            );
                        }
                    }
                }
            }
            Err(e) => tracing::warn!(
                agent_id = %agent_id,
                error = %e,
                "Failed to list the launches sharing the answered turn",
            ),
        }
    }
    if targets.is_empty() {
        if recovered && let Some(record) = job.pending_job_id.as_deref() {
            targets.push((record.to_string(), turn_launch.clone()));
        } else {
            route_worker_branch_message(message, turn_launch, folder, None).await;
            return Vec::new();
        }
    }
    let mut kept = Vec::new();
    for (record, launch) in &targets {
        let (report_job, target) = worker_report_envelope(launch, message, folder);
        if recovered && report_known(&target, record).await {
            continue;
        }
        if !route_worker_branch_envelope(report_job, &target, Some(record)).await {
            kept.push(record.clone());
        }
    }
    kept
}

/// A recovered worker turn reports each pending launch from that launch's own persisted answer.
async fn route_recovered_worker_reports(
    agent_id: &str,
    message: &str,
    turn_launch: &crate::Launch,
    folder: &str,
    job: &AgentJob,
) -> Vec<String> {
    let mut kept = Vec::new();
    let pending = match crate::jobs::stage_worker_launch_ids(agent_id).await {
        Ok(ids) => ids,
        Err(e) => {
            warn!(
                agent_id = %agent_id,
                error = %e,
                "Failed to read a recovered worker branch's pending launches — routing the \
                 recovered report",
            );
            let record = job.pending_job_id.as_deref();
            if !route_worker_branch_message(message, turn_launch, folder, record).await
                && let Some(record) = record
            {
                kept.push(record.to_string());
            }
            return kept;
        }
    };
    if pending.is_empty() {
        let record = job.pending_job_id.as_deref();
        let own_was_launch = match record {
            Some(id) => crate::launch_record::get(&crate::session::store().conn, id)
                .await
                .ok()
                .flatten()
                .is_some(),
            None => false,
        };
        if let Some(record) = record.filter(|_| own_was_launch) {
            // The launch's own record names this turn: report under it unless the report was
            // already queued or delivered.
            let (report_job, target) = worker_report_envelope(turn_launch, message, folder);
            if !report_known(&target, record).await
                && !route_worker_branch_envelope(report_job, &target, Some(record)).await
            {
                kept.push(record.to_string());
            }
        } else {
            route_worker_branch_message(message, turn_launch, folder, None).await;
        }
        return kept;
    }
    for record in pending {
        let launch = match crate::jobs::pending_worker_launch(&record).await {
            Ok(Some(launch)) => launch,
            Ok(None) => continue,
            Err(e) => {
                warn!(
                    agent_id = %agent_id,
                    pending_job = %record,
                    error = %e,
                    "Failed to read a recovered worker branch's pending launch — routing \
                     with the recovered launch",
                );
                turn_launch.clone()
            }
        };
        let own = job.pending_job_id.as_deref() == Some(record.as_str());
        let answer = match crate::jobs::recovered_worker_answer(agent_id, &record).await {
            crate::jobs::RecoveredAnswer::Completed(answer) => answer,
            crate::jobs::RecoveredAnswer::Missing | crate::jobs::RecoveredAnswer::Unreadable
                if own =>
            {
                message.to_string()
            }
            crate::jobs::RecoveredAnswer::Missing | crate::jobs::RecoveredAnswer::Unreadable => {
                kept.push(record);
                continue;
            }
        };
        let (report_job, target) = worker_report_envelope(&launch, &answer, folder);
        if report_known(&target, &record).await {
            continue;
        }
        if !route_worker_branch_envelope(report_job, &target, Some(&record)).await {
            kept.push(record);
        }
    }
    kept
}

/// The report a recovered branch launch's persisted answer becomes: the worker report or the
/// custom-role message, with the role's failure text when the turn produced no answer.
async fn recovered_report_envelope(
    launch: &crate::Launch,
    answer: &str,
    folder: &str,
) -> Option<(AgentJob, String, &'static str)> {
    if launch.suppressed {
        return None;
    }
    let empty = answer.trim().is_empty();
    match launch.role {
        Role::Worker => {
            let failure = worker_failure_text();
            let text = if empty { failure.as_str() } else { answer };
            let (job, target) = worker_report_envelope(launch, text, folder);
            Some((job, target, "worker branch report"))
        }
        Role::Custom => {
            let failure = crate::prompt::load_prompt("custom_role_failure.md")
                .trim()
                .to_string();
            let text = if empty { failure.as_str() } else { answer };
            let asker = asker_of(launch).await;
            let (job, target) = custom_role_report_job(
                &launch.name,
                &launch.workspace_name,
                launch.identifier.as_deref(),
                text,
                asker.as_ref(),
            );
            Some((job, target, "custom role envelope"))
        }
        _ => None,
    }
}

/// Queue a recovered worker branch's report from the answer its conversation already holds. Boot
/// replay calls this for a kept stage-worker launch whose branch finalized before the process died;
/// a waiting stage consumes the report through its normal wait loop, and a failed write keeps the
/// launch record for the recovery scan to retry.
pub(crate) async fn recover_worker_report(
    launch: &crate::Launch,
    record: &str,
    folder: &str,
    answer: &str,
) -> anyhow::Result<()> {
    let Some((job, target, _)) = recovered_report_envelope(launch, answer, folder).await else {
        return Ok(());
    };
    if report_known(&target, record).await {
        return Ok(());
    }
    queue_worker_report(job, &target, record).await
}

/// Whether the report `record` produces is already queued or already landed in `target`.
async fn report_known(target: &str, record: &str) -> bool {
    envelope_known(target, &crate::jobs::report_id(record)).await
}

/// Whether a chain step's final/failure notice (delivered to the owner's Assistant under the step
/// record's id) is already queued or landed for the chain run that opened at `opened_at`. A row
/// older than the chain belongs to a previous run of the same deterministic chain identity.
pub(crate) async fn chain_notice_known(step_record: &str, opened_at: &str) -> bool {
    let report = crate::jobs::report_id(step_record);
    let admin = admin_assistant_id();
    let known = crate::session::store()
        .conn
        .query_optional(
            "SELECT EXISTS(SELECT 1 FROM pending_jobs WHERE id = ?1 AND created_at >= ?3) \
             OR EXISTS(SELECT 1 FROM sessions WHERE agent_id = ?2 AND pending_job_id = ?1 \
                       AND created_at >= ?3)",
            db::params![report, admin, opened_at],
            |row| row.get::<i64>(0),
        )
        .await;
    match known {
        Ok(Some(value)) => value != 0,
        Ok(None) => false,
        Err(err) => {
            warn!(
                %err,
                step = step_record,
                "Message router: could not check whether a chain notice is already accepted"
            );
            false
        }
    }
}

/// Queue the report of a branch launch whose turn finalized before the process stopped: the
/// answer is already persisted, so the report is built from it instead of re-running the turn.
/// `record` is the launch's own envelope id; a report already queued or delivered is left alone.
pub(crate) async fn recover_launch_report(
    launch: &crate::Launch,
    record: &str,
    answer: &str,
) -> anyhow::Result<()> {
    let Some(folder) = crate::users::resolve_workspace(&launch.workspace_name)
        .await
        .ok()
        .flatten()
        .map(|ws| ws.path)
    else {
        anyhow::bail!(
            "recovered launch {} cannot be reported — workspace {} is gone",
            launch.agent_id,
            launch.workspace_name
        );
    };
    let Some((job, target, producer)) = recovered_report_envelope(launch, answer, &folder).await
    else {
        return Ok(());
    };
    if report_known(&target, record).await {
        return Ok(());
    }
    deliver_report_durable(job, &target, Some(record), producer).await
}

const RECOVERED_HISTORY_KEY: &str = "history";

fn binding_delivery_key(user_name: &str, binding: &crate::users::ChannelBinding) -> String {
    format!(
        "{user_name}\u{1f}{}\u{1f}{}\u{1f}{:?}",
        binding.channel, binding.identifier, binding.reply_target
    )
}

async fn persist_recovered_delivery(job: &AgentJob) {
    let Some(id) = job.pending_job_id.as_deref() else {
        return;
    };
    let Ok(json) = serde_json::to_string(job) else {
        return;
    };
    if let Err(e) = crate::session::store()
        .conn
        .execute(
            "UPDATE pending_jobs SET envelope = ?2 WHERE id = ?1",
            db::params![id, json],
        )
        .await
    {
        warn!(
            pending_job = %id,
            error = %e,
            "Failed to record recovered channel progress — a later replay may repeat a delivery"
        );
    }
}

/// Persist a recovered answer into the conversation history once, before any channel transport
/// attempt; `delivered_bindings` remembers it so a replay never duplicates the history row.
async fn persist_recovered_history(job: &mut AgentJob, user_name: &str, answer: &str) {
    if job
        .delivered_bindings
        .iter()
        .any(|key| key == RECOVERED_HISTORY_KEY)
    {
        return;
    }
    broadcast_and_persist_agent_response(
        user_name,
        &job.channel,
        answer,
        job.role.as_str().to_string(),
        &job.workspace_name,
    )
    .await;
    job.delivered_bindings
        .push(RECOVERED_HISTORY_KEY.to_string());
}

/// Deliver a recovered answer for an unregistered sender through its originating channel.
async fn deliver_recovered_unregistered_channel(
    job: &mut AgentJob,
    answer: &str,
    roots: &[std::path::PathBuf],
) -> Vec<String> {
    let record = job.pending_job_id.clone();
    let keep = || record.clone().into_iter().collect::<Vec<_>>();
    let channel_name = job.channel.clone();
    let user_name =
        crate::session::normalize_user_name(&job.user_name, "deliver_recovered_answer").to_string();
    let readiness = crate::channels::channel_readiness(&channel_name);
    persist_recovered_history(job, &user_name, answer).await;
    match readiness {
        crate::channels::ChannelReadiness::Ready(channel) => {
            let reply_target = job.reply_target.as_deref().unwrap_or(&user_name);
            let (_, refusals) = send_on_channel(
                channel.as_ref(),
                &channel_name,
                &user_name,
                reply_target,
                answer,
                job.role,
                roots,
            )
            .await;
            announce_refusals(job, refusals);
        }
        crate::channels::ChannelReadiness::Starting => {
            persist_recovered_delivery(job).await;
            return keep();
        }
        crate::channels::ChannelReadiness::Retired => {}
    }
    Vec::new()
}

/// Deliver a recovered channel answer without blocking boot: reachable channels get it now,
/// declared-but-unregistered channels keep the envelope for a later replay, and already-delivered
/// bindings are skipped so the retry never repeats what reached another channel.
async fn deliver_recovered_channel_answer(
    job: &mut AgentJob,
    answer: &str,
    roots: &[std::path::PathBuf],
    users: &[UserRecord],
) -> Vec<String> {
    if users.is_empty() {
        return deliver_recovered_unregistered_channel(job, answer, roots).await;
    }
    let record = job.pending_job_id.clone();
    let keep = || record.clone().into_iter().collect::<Vec<_>>();
    persist_recovered_history(job, &users[0].name, answer).await;
    let (refusals, delivered, starting) =
        deliver_to_bindings(answer, users, job.role, roots, &job.delivered_bindings).await;
    announce_refusals(job, refusals);
    job.delivered_bindings.extend(delivered);
    if starting {
        persist_recovered_delivery(job).await;
        return keep();
    }
    Vec::new()
}

/// Deliver an answer the stopped process persisted before its hand-over ran, through the same
/// destination the live turn would have used (user channels, Manager notify, custom-role report).
/// Returns the record ids whose report could not be queued durably, so the caller keeps their
/// envelopes for a later replay.
pub(crate) async fn deliver_recovered_answer(
    job: &mut AgentJob,
    target: &str,
    launch: Option<&crate::Launch>,
    answer: &str,
) -> Vec<String> {
    if answer.trim().is_empty() {
        return Vec::new();
    }
    let record = job.pending_job_id.clone();
    let keep = || record.clone().into_iter().collect::<Vec<_>>();
    let derived = if launch.is_none() {
        resolve_launch_for_job(target, job)
            .await
            .ok()
            .flatten()
            .map(|launch| launch.delegation_snapshot())
    } else {
        None
    };
    let launch = launch.or(derived.as_ref());
    if launch.is_some_and(|launch| launch.suppressed) {
        return Vec::new();
    }
    let Some(ws_path) = crate::users::resolve_workspace(&job.workspace_name)
        .await
        .ok()
        .flatten()
        .map(|ws| ws.path)
    else {
        warn!(
            workspace = %job.workspace_name,
            "Recovered answer kept — its workspace no longer exists"
        );
        return keep();
    };
    let (roots, users) = turn_delivery_inputs(job, &ws_path, &[]).await;
    if !matches!(job.role, Role::Manager | Role::Custom | Role::Worker) {
        return deliver_recovered_channel_answer(job, answer, &roots.roots, &users).await;
    }
    let delivery = TurnDelivery {
        agent_id: target,
        job,
        role: job.role,
        turn_launch: launch,
        users: &users,
        ws_path: &ws_path,
        queued: &[],
        recovered: true,
    };
    delivery
        .deliver(answer, record.as_deref(), true, &roots.roots)
        .await
}

/// Queue a report durably: a failed write is returned, never swallowed, so the caller can keep its
/// record for a later replay.
async fn deliver_report_durable(
    job: AgentJob,
    target: &str,
    record: Option<&str>,
    producer: &str,
) -> anyhow::Result<()> {
    match record {
        Some(record) => hand_over_as(
            job,
            target,
            producer,
            AnsweredFor::Caller,
            crate::jobs::report_id(record),
        )
        .await
        .map(|_| ()),
        None => hand_over(job, target, producer, AnsweredFor::Caller)
            .await
            .map(|_| ()),
    }
}

/// Deliver a chain's message to the conversation the chain was started from — the owner's
/// Assistant, since only its surface can start a chain — in the envelope that step's addressee
/// already uses: `<worker-report>` for a worker or a branch, `<custom-role-message>` for a role.
/// Intermediate answers never reach it. A failed durable write is returned so the chain keeps the
/// step record and retries on replay.
pub(crate) async fn deliver_chain_message(
    step: &crate::launch::Step,
    message: &str,
    folder: &str,
    workspace: &str,
    record: Option<&str>,
) -> anyhow::Result<()> {
    if step.addressee == crate::tools::send::Addressee::Role {
        // A role's answer is produced in its own folder, so its media markers resolve there.
        let (job, target) = custom_role_report_job(
            step.name.as_deref().unwrap_or_default(),
            workspace,
            step.branch.as_deref(),
            message,
            None,
        );
        deliver_report_durable(job, &target, record, "custom role envelope").await
    } else {
        deliver_report_durable(
            worker_report_job(folder, step.branch.as_deref(), message, None),
            &admin_assistant_id(),
            record,
            "worker branch report envelope",
        )
        .await
    }
}

/// The conversation that asked for a custom role's answer, when it still exists: the asking branch,
/// else the owner's Assistant.
async fn asker_of(launch: &crate::Launch) -> Option<Asker> {
    let asker = launch.reply_to.as_deref()?;
    asker_alive(asker).await.then(|| asker.clone())
}

/// Whether the conversation that asked for an answer can still receive it: its role definition
/// still exists, and its conversation has not been purged. Otherwise the answer falls back to the
/// owner's Assistant instead of landing in a conversation nothing reads.
async fn asker_alive(asker: &Asker) -> bool {
    let (role, name) = match asker.launch_id.as_deref() {
        Some(id) => match crate::launch_record::get(&crate::session::store().conn, id).await {
            Ok(Some(launch)) => (launch.role, launch.name),
            Ok(None) => return false,
            Err(e) => {
                warn!(launch = %id, error = %e, "Failed to read an asker's launch record");
                (asker.role, asker.name.clone())
            }
        },
        None => (asker.role, asker.name.clone()),
    };
    // A deleted role has nothing to run; a transient read failure is not a verdict.
    if role == Role::Custom && matches!(crate::custom_role::get(&name).await, Ok(None)) {
        return false;
    }
    crate::session::store()
        .session_exists(&asker.agent_id)
        .await
        // A read fault is not a verdict: the answer still goes to the asker.
        .unwrap_or(true)
}

/// Send `response` through one resolved channel, logging the outcome in the one wording every
/// delivery path shares. Returns whether the message reached the owner and the refused markers.
async fn send_on_channel(
    channel: &dyn Channel,
    channel_name: &str,
    user_name: &str,
    reply_target: &str,
    response: &str,
    role: Role,
    file_roots: &[std::path::PathBuf],
) -> (Delivery, Refusals) {
    let mut refusals = Refusals::default();
    let delivery =
        match deliver_on_channel(channel, user_name, reply_target, response, file_roots).await {
            DeliverOutcome::Failed(failure) => {
                error!(
                    channel = %channel_name,
                    user = %user_name,
                    "Message router [{role}]: failed to send response to {user_name}: {failure}",
                );
                let delivery = Delivery::of(failure.delivered);
                if failure.delivered {
                    refusals.arrived = failure.refused;
                } else {
                    refusals.lost = failure.refused;
                }
                delivery
            }
            DeliverOutcome::Unresolvable => {
                warn!(
                    channel = %channel_name,
                    user = %user_name,
                    "Message router [{role}]: cannot resolve recipient on {channel_name} for \
                     {user_name} — response was persisted but not delivered via transport",
                );
                Delivery::Lost
            }
            DeliverOutcome::Sent(refused) => {
                refusals.arrived = refused;
                Delivery::Arrived
            }
        };
    (delivery, refusals)
}

/// Announce every refused attachment in `refusals` to the conversation that wrote the reply.
fn announce_refusals(job: &AgentJob, refusals: Refusals) {
    announce_refused_attachments(job, refusals.arrived, Delivery::Arrived);
    announce_refused_attachments(job, refusals.lost, Delivery::Lost);
}

/// Transport-deliver `response` to every channel binding of `users` (broadcast and chat_history
/// persistence happen at the call sites): a ready channel receives it now, a declared-but-
/// unregistered one is reported as `starting`, a retired one is skipped, and a binding whose
/// delivery key is already in `delivered` is skipped. Returns the refused markers, the delivery
/// keys the message reached, and whether any binding is still starting.
async fn deliver_to_bindings(
    response: &str,
    users: &[UserRecord],
    role: Role,
    file_roots: &[std::path::PathBuf],
    delivered: &[String],
) -> (Refusals, Vec<String>, bool) {
    let mut refusals = Refusals::default();
    let mut newly_delivered = Vec::new();
    let mut starting = false;
    for user in users {
        for binding in &user.channels {
            let key = binding_delivery_key(&user.name, binding);
            if delivered.contains(&key) {
                continue;
            }
            let channel = match crate::channels::channel_readiness(&binding.channel) {
                crate::channels::ChannelReadiness::Ready(channel) => channel,
                crate::channels::ChannelReadiness::Starting => {
                    starting = true;
                    continue;
                }
                crate::channels::ChannelReadiness::Retired => continue,
            };
            let reply_target = binding.reply_target.as_deref().unwrap_or(&user.name);
            let (delivery, refused) = send_on_channel(
                channel.as_ref(),
                &binding.channel,
                &user.name,
                reply_target,
                response,
                role,
                file_roots,
            )
            .await;
            refusals.merge(refused);
            if matches!(delivery, Delivery::Arrived) {
                newly_delivered.push(key);
            }
        }
    }
    (refusals, newly_delivered, starting)
}

/// Deliver a response to a single registered user, broadcasting it to ALL of the user's channel
/// bindings; `job.reply_target` does not scope delivery for registered users.
async fn deliver_single_user_response(
    response: &str,
    user: &UserRecord,
    job: &AgentJob,
    role: &Role,
    file_roots: &[std::path::PathBuf],
) {
    broadcast_and_persist_agent_response(
        &user.name,
        job.channel.as_str(),
        response,
        role.as_str().to_string(),
        &job.workspace_name,
    )
    .await;
    let (refusals, _, _) =
        deliver_to_bindings(response, std::slice::from_ref(user), *role, file_roots, &[]).await;
    announce_refusals(job, refusals);
}

/// Deliver a response to an unregistered user (no [`UserRecord`]), falling back to the originating
/// channel with `job.reply_target` (or `job.user_name`), so the original message's target (e.g. a
/// chat id) is preserved. Also used for inline confirmations.
///
/// Broadcast + persisted first, so it reaches the GUI chat history even if the transport fails. An
/// empty `file_roots` names no workspace, so no relative marker and no `[FILE:...]` is authorized —
/// what the inline-confirmation caller passes.
pub async fn deliver_unregistered_user_response(
    response: &str,
    job: &AgentJob,
    role: &Role,
    file_roots: &[std::path::PathBuf],
) {
    let ch = job.channel.as_str();

    // Invariant: never persist/reply under an empty user — seed 'admin'.
    let user_name =
        crate::session::normalize_user_name(&job.user_name, "deliver_unregistered_user_response");

    broadcast_and_persist_agent_response(
        user_name,
        ch,
        response,
        role.as_str().to_string(),
        &job.workspace_name,
    )
    .await;

    let crate::channels::ChannelReadiness::Ready(channel) = crate::channels::channel_readiness(ch)
    else {
        return;
    };

    // Use reply_target from the original message when available (e.g. a chat id).
    let reply_target = job.reply_target.as_deref().unwrap_or(user_name);
    let (_, refusals) = send_on_channel(
        channel.as_ref(),
        ch,
        user_name,
        reply_target,
        response,
        *role,
        file_roots,
    )
    .await;
    announce_refusals(job, refusals);
}

/// The prompt asset carrying the note a conversation receives when a reply it wrote named
/// attachments the transport could not deliver.
const MEDIA_FAILURE_NOTE_ASSET: &str = "media_failure_note.md";
/// The same note when the reply itself never reached the owner.
const MEDIA_FAILURE_NOTE_UNDELIVERED_ASSET: &str = "media_failure_note_undelivered.md";

/// What became of the message that carried a refused marker: the owner received the reply without
/// the attachment, or never received the reply.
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

/// How many failed markers one conversation remembers as announced; past this the oldest is
/// forgotten.
const ANNOUNCED_MEDIA_FAILURES_PER_CONVERSATION: usize = 64;

/// Targets already announced to a conversation, in arrival order. In memory: a restart announces at
/// most once more.
static ANNOUNCED_MEDIA_FAILURES: LazyLock<Mutex<HashMap<String, VecDeque<String>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Forget what `agent_id`'s conversation has been told about failed attachments: the session store
/// calls it when a session ends.
pub(crate) fn forget_announced_media_failures(agent_id: &str) {
    ANNOUNCED_MEDIA_FAILURES
        .lock()
        .unwrap_poison()
        .remove(agent_id);
}

/// Tell the conversation that wrote `refused` which attachments could not be delivered: one note
/// listing every failure not already announced to it.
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
    // The note runs in the same conversation with the same relayed origin, so a path it quotes
    // resolves like the reply's.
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

/// A targeted lookup, not the whole user list: this runs on every delivered turn.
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

    fn make_job(role: Role, workspace: &str, user: &str, channel: &str) -> AgentJob {
        AgentJob {
            delivered_bindings: Vec::new(),
            legacy_urgent: false,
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
            launch_id: None,
            launch_own: false,
        }
    }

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

        let records: Vec<TurnRecord> = [carried, job.clone()]
            .iter()
            .filter_map(TurnRecord::of)
            .collect();
        confirm_pause_notices_records(&records).await;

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
        let mut stranger = make_job(Role::Assistant, "settle_ws", "alice", "gui");
        stranger.pending_job_id = Some("settle_no_record".to_string());
        let settled = ["settle_turn_job", "settle_queued_job", "settle_schema_job"];
        let target = crate::agent::message_router::user_message_agent_id(
            &job.user_name,
            job.role,
            &job.workspace_name,
        );
        for (id, carried) in [
            ("settle_turn_job", &job),
            ("settle_queued_job", &carried),
            ("settle_schema_job", &schema_asking),
        ] {
            crate::jobs::open_handover_record(id, carried, &target, None)
                .await
                .expect("the handover's record row");
        }
        let batch: Vec<TurnRecord> = [carried, schema_asking, stranger, job.clone()]
            .into_iter()
            .filter_map(|job| TurnRecord::of(&job))
            .collect();
        // The turn answered, so the conversation holds the answer the records report.
        crate::util::test::seed_session_row(
            &crate::session::store().conn,
            &target,
            "assistant",
            "the answer",
        )
        .await;

        settle_answer_outcome(&target, &job, &batch, "the answer").await;
        for id in settled {
            let (status, _, _) = crate::util::test::record_row(id)
                .await
                .expect("the handover opened one");
            assert_eq!(status, crate::outcome::Outcome::Done.as_str(), "{id}");
        }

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
        settle_answer_outcome(&target, &job, &batch, "  \n").await;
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

    #[serial_test::serial(handover_records)]
    #[tokio::test]
    async fn a_recovered_turn_settles_its_handover_with_the_answer_it_delivered() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let mut job = make_job(Role::Assistant, "recovery_ws", "alice", "cli");
        job.kind = MessageKind::RecoveryRetry;
        job.pending_job_id = Some("recovered_turn_job".to_string());
        let target = crate::agent::message_router::user_message_agent_id(
            &job.user_name,
            job.role,
            &job.workspace_name,
        );
        crate::jobs::open_handover_record("recovered_turn_job", &job, &target, None)
            .await
            .expect("the handover's record row");
        // A second record sharing the conversation is NOT this turn's: its answer never attaches
        // to it.
        crate::jobs::open_handover_record("other_conversation_record", &job, &target, None)
            .await
            .expect("the other record's row");

        settle_answer_outcome(&target, &job, &[], "the recovered answer").await;

        let (status, _, answer) = crate::util::test::record_row("recovered_turn_job")
            .await
            .expect("the handover's record stands");
        assert_eq!(status, crate::outcome::Outcome::Done.as_str());
        assert_eq!(
            answer.as_deref(),
            Some("the recovered answer"),
            "the record keeps the text the caller received"
        );
        let (other_status, _, other_answer) =
            crate::util::test::record_row("other_conversation_record")
                .await
                .expect("the other record stands");
        assert_eq!(
            other_status,
            crate::outcome::Outcome::Running.as_str(),
            "an answer belongs only to the record that owns the turn"
        );
        assert_eq!(other_answer, None);
        for id in ["recovered_turn_job", "other_conversation_record"] {
            crate::jobs::delete_round_rows(&crate::session::store().conn, id)
                .await
                .expect("clean up this test's record");
        }
    }

    /// An Assistant notice is a durable envelope before it is routed: a stop after the hand-over
    /// leaves it for boot replay instead of dropping it.
    #[serial_test::serial(handover_records)]
    #[tokio::test]
    async fn an_assistant_notice_is_persisted_before_it_is_routed() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let _ = init_global();
        let admin = admin_assistant_id();
        let mut rx = register_agent(&admin);
        deliver_assistant_notice(
            &admin,
            crate::users::ADMIN_USER_NAME,
            "the durable notice".to_string(),
        )
        .await
        .expect("the notice is handed over durably");
        let job = rx.try_recv().expect("the notice is routed");
        let id = job
            .pending_job_id
            .clone()
            .expect("the notice carries its envelope id");
        let present = crate::session::store()
            .conn
            .query_optional(
                "SELECT 1 FROM pending_jobs WHERE id = ?1 LIMIT 1",
                db::params![id.as_str()],
                |_| Ok::<(), anyhow::Error>(()),
            )
            .await
            .expect("read the pending notice")
            .is_some();
        assert!(present, "the notice is durable before it is routed");
        unregister_agent(&admin);
        crate::jobs::delete_pending_job(&crate::session::store().conn, &id)
            .await
            .expect("clean up the pending notice");
    }

    #[tokio::test]
    async fn a_delivered_steps_schema_does_not_outlive_it() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let extract = crate::extract::Extract::from_text(
            r#"{"type":"object","properties":{"a":{"type":"string"}}}"#,
        )
        .expect("the schema is accepted");

        let other_agent =
            crate::address::AgentAddress::worker_branch("extract-other".to_owned()).id();
        let mut other = crate::util::test::launch(Role::Worker, &other_agent);
        other.extract = Some(extract.clone());
        let other_id =
            crate::util::test::save_test_launch_on_branch(&mut other, &other_agent).await;

        clear_spent_schema(None, &[]).await;
        assert!(
            crate::launch_record::get(conn, &other_id)
                .await
                .expect("read the other launch")
                .expect("the other launch stands")
                .extract
                .is_some(),
            "a turn that asked for no schema does not clear another's"
        );

        let shaped_agent =
            crate::address::AgentAddress::worker_branch("extract-shaped".to_owned()).id();
        let mut shaped_launch = crate::util::test::launch(Role::Worker, &shaped_agent);
        shaped_launch.extract = Some(extract);
        let shaped_id =
            crate::util::test::save_test_launch_on_branch(&mut shaped_launch, &shaped_agent).await;
        clear_spent_schema(Some(&shaped_launch), &[]).await;
        assert!(
            crate::launch_record::get(conn, &shaped_id)
                .await
                .expect("read the spent launch")
                .expect("the spent launch stands")
                .extract
                .is_none(),
            "the step is over, so its launch carries no schema"
        );
    }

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
        let job = make_job(Role::Worker, &ws.name, "admin", "gui");
        let mut launch = crate::util::test::launch(Role::Worker, &ws.name);
        launch.extract = Some(
            crate::extract::Extract::from_text(
                r#"{"type":"object","properties":{"a":{"type":"string"}}}"#,
            )
            .expect("the schema is accepted"),
        );

        assert_eq!(
            answer_to_deliver(
                &job,
                Some(&launch),
                &agent,
                "conv",
                None,
                "the answer".into()
            )
            .await,
            Some(r#"{"a":"one"}"#.to_string()),
            "the JSON document replaces the answer"
        );
        assert_eq!(fake.request_fingerprints.lock().unwrap().len(), 1);

        agent.stop.fire(crate::stop::StopReason::Cancelled);
        assert_eq!(
            answer_to_deliver(
                &job,
                Some(&launch),
                &agent,
                "conv",
                None,
                "the answer".into()
            )
            .await,
            None,
            "a stopped turn delivers nothing"
        );
        assert_eq!(
            fake.request_fingerprints.lock().unwrap().len(),
            1,
            "a turn already stopped spends no transformation call"
        );
    }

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
        // answer sends the loop back to its round top.
        let gate = Arc::new(tokio::sync::Notify::new());
        let fake = Arc::new(
            crate::util::test::FakeProvider::new()
                .ok_tool_call("read")
                .ok("never reached")
                .hold_call(1, gate.clone()),
        );
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let ws = crate::users::personal_workspace_struct(crate::users::ADMIN_USER_NAME);
        std::fs::create_dir_all(&ws.path).unwrap();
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
            None,
            Some(&chain),
            None,
            false,
        )
        .await
        .expect("the step is dispatched");
        assert_eq!(
            crate::jobs::chain_has_records(&chain.id, [1]).await,
            Some(true),
            "the queued envelope is the running step's record",
        );

        for _ in 0..500 {
            if !fake.request_fingerprints.lock().unwrap().is_empty() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        crate::agent::registry::AGENT_REGISTRY
            .cancel_by_workspace_pause(&ws)
            .await;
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
        // The freeze is already in force when the turn is dequeued: no agent is registered yet.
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
        crate::jobs::open_handover_record("frozen_before_turn_job", &job, &agent_id, None)
            .await
            .expect("the handover's record row");
        persist_pending(&job, "frozen_before_turn_job".to_string(), &agent_id)
            .await
            .expect("the handover's envelope");

        // Nothing is registered yet, so this route starts the agent's consumer.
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
        // The consumer this route started has nothing left to answer: drop its entry.
        if let Some(map) = ROUTER.get() {
            map.write().unwrap_poison().remove(&agent_id);
        }
    }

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

    /// The consumer cleanup must not remove a replacement consumer-less registration (a stage's
    /// round slot) that overwrote its entry, while still removing its own.
    #[tokio::test]
    async fn test_consumer_cleanup_preserves_a_replacement_registration() {
        let _ = init_global();
        let id = "_test_ua_on_close";
        let own = Arc::new(NoteInbox::default());

        let (dummy_tx, _dummy_rx) = mpsc::unbounded_channel::<AgentJob>();
        ROUTER.get().unwrap().write().unwrap_poison().insert(
            id.to_string(),
            Consumer {
                jobs: dummy_tx,
                notes: None,
            },
        );
        let _ = close_consumer_inbox(id, &own);
        assert!(
            ROUTER
                .get()
                .unwrap()
                .read()
                .unwrap_poison()
                .get(id)
                .is_some_and(|consumer| consumer.notes.is_none()),
            "the replacement consumer-less registration stays in the table",
        );

        let (own_tx, _own_rx) = mpsc::unbounded_channel::<AgentJob>();
        ROUTER.get().unwrap().write().unwrap_poison().insert(
            id.to_string(),
            Consumer {
                jobs: own_tx,
                notes: Some(Arc::clone(&own)),
            },
        );
        let _ = close_consumer_inbox(id, &own);
        assert!(
            !ROUTER
                .get()
                .unwrap()
                .read()
                .unwrap_poison()
                .contains_key(id),
            "a consumer still owning its inbox is removed",
        );
    }

    /// A recovered channel answer persists chat history at once, keeps its envelope while a
    /// declared transport is starting, and delivers once that transport registers without repeating
    /// the history row.
    #[tokio::test]
    #[serial_test::serial(provider, channel_registry)]
    async fn a_recovered_answer_keeps_its_envelope_until_a_declared_channel_registers() {
        setup_response_test_infra().await;
        let registry = crate::channels::channel_registry();
        let channel_name = "__test_recovered_declared_channel";
        registry.declare(channel_name);
        let suffix = crate::generate_suffix();
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("recovered_channel")
                .to_string_lossy(),
            &format!("recovered_channel_ws_{suffix}"),
        )
        .await;
        let user = format!("recovered_unregistered_{suffix}");
        let record = format!("recovered_channel_{suffix}");
        let mut job = make_job(Role::Assistant, &ws.name, &user, channel_name);
        job.content = "question".to_string();
        job.pending_job_id = Some(record.clone());
        let conn = &crate::session::store().conn;
        conn.execute(
            crate::jobs::PENDING_JOB_INSERT_SQL,
            crate::jobs::pending_job_params(&record, &job, "assistant_target", None, &db::now())
                .expect("encode the envelope"),
        )
        .await
        .expect("seed the pending envelope");
        let mut job = crate::jobs::pending_envelope(conn, &record)
            .await
            .expect("read the pending envelope")
            .expect("the row stands")
            .0;

        let kept =
            deliver_recovered_answer(&mut job, "assistant_target", None, "the recovered answer")
                .await;
        assert_eq!(
            kept,
            vec![record.clone()],
            "the starting channel keeps the envelope"
        );
        assert!(
            crate::jobs::pending_envelope(conn, &record)
                .await
                .expect("read the pending envelope")
                .is_some(),
            "the pending row still stands for the later delivery"
        );
        let count_history = || async {
            conn.query_optional(
                "SELECT COUNT(*) FROM chat_history WHERE user_name = ?1 \
                 AND direction = 'agent' AND content = ?2",
                db::params![user.as_str(), "the recovered answer"],
                |row| row.get::<i64>(0),
            )
            .await
            .expect("count chat history")
            .unwrap_or(0)
        };
        assert_eq!(count_history().await, 1, "chat history is persisted once");

        let (spy, sent) = crate::util::test::SpyChannel::new(channel_name);
        registry.register(Arc::new(spy) as Arc<dyn Channel>);
        let mut job = crate::jobs::pending_envelope(conn, &record)
            .await
            .expect("read the pending envelope")
            .expect("the row stands")
            .0;
        let kept =
            deliver_recovered_answer(&mut job, "assistant_target", None, "the recovered answer")
                .await;
        assert!(
            kept.is_empty(),
            "the registered channel consumes the envelope"
        );
        assert!(
            sent.lock()
                .unwrap_poison()
                .iter()
                .any(|message| message.content.contains("the recovered answer")),
            "the recovered answer reaches the newly registered channel"
        );
        assert_eq!(
            count_history().await,
            1,
            "the retry does not repeat chat history"
        );
        registry.unregister_if(&registry.get(channel_name).expect("the spy is registered"));
        registry.undeclare(channel_name);
        let _ = crate::jobs::delete_pending_job(conn, &record).await;
    }

    /// A recovered answer for a registered account: the ready binding receives it once, the
    /// envelope stays while another binding's channel is still starting, and the retry reaches
    /// only the binding that had not received it — without repeating chat history.
    #[tokio::test]
    #[serial_test::serial(provider, channel_registry)]
    async fn a_recovered_answer_for_a_registered_user_skips_the_binding_already_served() {
        const READY: &str = "__test_recovered_ready_channel";
        const STARTING: &str = "__test_recovered_starting_channel";
        setup_response_test_infra().await;
        let registry = crate::channels::channel_registry();
        registry.declare(STARTING);
        let (ready_spy, ready_sent) = crate::util::test::SpyChannel::new(READY);
        registry.register(Arc::new(ready_spy) as Arc<dyn Channel>);
        let suffix = crate::generate_suffix();
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("recovered_registered")
                .to_string_lossy(),
            &format!("recovered_registered_ws_{suffix}"),
        )
        .await;
        let user = format!("recovered_registered_{suffix}");
        let record = format!("recovered_registered_env_{suffix}");
        let conn = &crate::session::store().conn;
        conn.execute(
            "INSERT INTO users (name) VALUES (?1)",
            db::params![user.as_str()],
        )
        .await
        .expect("seed the account");
        let store = crate::users::USER_STORE.get().expect("the user store");
        store
            .bind_channel(&user, READY, &user)
            .await
            .expect("bind the ready channel");
        store
            .bind_channel(&user, STARTING, &user)
            .await
            .expect("bind the starting channel");
        let mut job = make_job(Role::Assistant, &ws.name, &user, READY);
        job.content = "question".to_string();
        job.pending_job_id = Some(record.clone());
        conn.execute(
            crate::jobs::PENDING_JOB_INSERT_SQL,
            crate::jobs::pending_job_params(&record, &job, "assistant_target", None, &db::now())
                .expect("encode the envelope"),
        )
        .await
        .expect("seed the pending envelope");
        let count_history = || async {
            conn.query_optional(
                "SELECT COUNT(*) FROM chat_history WHERE user_name = ?1 \
                 AND direction = 'agent' AND content = ?2",
                db::params![user.as_str(), "the recovered answer"],
                |row| row.get::<i64>(0),
            )
            .await
            .expect("count chat history")
            .unwrap_or(0)
        };
        let count_sent = |sent: &Arc<std::sync::Mutex<Vec<crate::channels::SendMessage>>>| {
            sent.lock()
                .unwrap_poison()
                .iter()
                .filter(|message| message.content.contains("the recovered answer"))
                .count()
        };

        let mut job = crate::jobs::pending_envelope(conn, &record)
            .await
            .expect("read the pending envelope")
            .expect("the row stands")
            .0;
        let kept =
            deliver_recovered_answer(&mut job, "assistant_target", None, "the recovered answer")
                .await;
        assert_eq!(
            kept,
            vec![record.clone()],
            "the starting binding keeps the envelope"
        );
        assert_eq!(
            count_sent(&ready_sent),
            1,
            "the ready binding is served once"
        );
        assert_eq!(count_history().await, 1, "chat history is persisted once");

        let (starting_spy, starting_sent) = crate::util::test::SpyChannel::new(STARTING);
        registry.register(Arc::new(starting_spy) as Arc<dyn Channel>);
        let mut job = crate::jobs::pending_envelope(conn, &record)
            .await
            .expect("read the pending envelope")
            .expect("the row stands")
            .0;
        let kept =
            deliver_recovered_answer(&mut job, "assistant_target", None, "the recovered answer")
                .await;
        assert!(
            kept.is_empty(),
            "the now-registered channel consumes the envelope"
        );
        assert_eq!(
            count_sent(&ready_sent),
            1,
            "the binding that already received it is not sent it again"
        );
        assert_eq!(
            count_sent(&starting_sent),
            1,
            "the newly registered binding receives it"
        );
        assert_eq!(
            count_history().await,
            1,
            "the retry does not repeat chat history"
        );

        registry.unregister_if(&registry.get(READY).expect("the ready spy is registered"));
        registry.unregister_if(
            &registry
                .get(STARTING)
                .expect("the starting spy is registered"),
        );
        registry.undeclare(STARTING);
        let _ = crate::jobs::delete_pending_job(conn, &record).await;
        let _ = conn
            .execute(
                "DELETE FROM user_channels WHERE user_name = ?1",
                db::params![user.as_str()],
            )
            .await;
        let _ = conn
            .execute(
                "DELETE FROM users WHERE name = ?1",
                db::params![user.as_str()],
            )
            .await;
    }

    /// A path that is a managed workspace's own folder resolves to that workspace.
    #[tokio::test]
    #[serial_test::serial(provider)]
    async fn test_resolve_workspace_path_of_managed_workspace() {
        crate::util::test::init_management_test_stores().await;
        let dir = tempfile::tempdir().expect("create temp dir");
        let canonical = std::fs::canonicalize(dir.path()).expect("canonicalize temp dir");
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

    // The broadcast outcome is asserted through the spy channel below: the real transports are
    // no-ops at this level.

    #[tokio::test]
    #[serial_test::serial(provider)]
    async fn test_deliver_single_user_broadcasts_to_all_bindings() {
        setup_response_test_infra().await;

        let store = crate::users::USER_STORE.get().unwrap();
        store
            .bind_channel("admin", "gui", "admin")
            .await
            .expect("bind admin to gui channel");

        let (spy, sent) = crate::util::test::SpyChannel::new(TEST_SPY_CHANNEL);
        crate::channels::channel_registry().register(Arc::new(spy) as Arc<dyn Channel>);
        store
            .bind_channel("admin", TEST_SPY_CHANNEL, "admin")
            .await
            .expect("bind admin to spy channel");

        let user = resolve_single_user("admin").await.unwrap();

        let job = AgentJob {
            delivered_bindings: Vec::new(),
            legacy_urgent: false,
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
            launch_id: None,
            launch_own: false,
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

    /// A transport that refuses the markers it was given and, with `failure`, reports the send as
    /// failed.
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

        /// The account is bound to this channel with a reply target, so the channel addresses it.
        fn resolve_recipient(&self, _user_name: &str, reply_target: &str) -> Option<String> {
            Some(reply_target.to_string())
        }
    }

    /// A refused marker travels from the send result to the note the conversation receives.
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

    /// A note to a conversation that reads its own messages mid-work — a pipeline stage agent's
    /// inbox — arrives in order, and the same note twice is two notes: nothing deduplicates them.
    /// A conversation that is not running reads nothing.
    #[tokio::test]
    #[serial_test::serial(drain)]
    async fn a_note_to_a_consumerless_conversation_arrives_in_order_and_is_never_deduplicated() {
        crate::util::test::init_management_test_stores().await;
        let (_dir, ws) = crate::util::test::temp_workspace(&[]);
        let agent_id = crate::address::AgentAddress::ticket(
            format!("note{}", crate::generate_suffix()),
            Role::Engineer.as_str(),
        )
        .id();
        let generation = crate::util::test::register_running_agent(
            &agent_id,
            Role::Engineer,
            &ws,
            crate::work_unit::WorkUnit::Turn,
        );
        let mut rx = register_agent(&agent_id);

        assert!(
            route_note(&agent_id, "analyst", "the ticket was re-scoped", None)
                .await
                .expect("a note is answered"),
            "a running conversation takes the note"
        );
        assert!(
            route_note(&agent_id, "analyst", "the ticket was re-scoped", None)
                .await
                .expect("a note is answered"),
            "the same note twice is two notes"
        );
        assert!(
            route_note(&agent_id, "reviewer", "and the tests pass", None)
                .await
                .expect("a note is answered"),
            "the next note is taken too"
        );

        let first = rx.try_recv().expect("the first note is queued");
        let second = rx.try_recv().expect("the repeat is queued as its own note");
        let third = rx.try_recv().expect("the third note is queued");
        for job in [&first, &second, &third] {
            assert_eq!(job.kind, MessageKind::AgentNote);
        }
        assert_eq!(
            first.content,
            crate::agent::format_note_message("analyst", "the ticket was re-scoped"),
            "the note reads as a note from its sender, framed once by the router"
        );
        assert_eq!(
            second.content, first.content,
            "no dedup: the repeat is kept"
        );
        assert!(
            third.content.contains("reviewer"),
            "each note carries its own sender"
        );

        // A conversation that is not running has nothing to read the note.
        assert!(
            !route_note(&format!("{agent_id}-gone"), "analyst", "a note", None)
                .await
                .expect("a note is answered"),
            "nothing reads a note addressed to no one"
        );

        unregister_agent(&agent_id);
        crate::agent::registry::AGENT_REGISTRY.deregister(&agent_id, generation);
    }

    /// A note that outlived the turn that would have drained it runs as the next turn of the SAME
    /// conversation: its branch, folder, account and launch travel with it, so it is neither
    /// refused as a launch-less custom role nor run as an anonymous worker turn. The chain and the
    /// extraction that ran here do not travel: a note is no step of that chain and answers into no
    /// schema.
    #[tokio::test]
    async fn a_note_that_outlives_its_turn_runs_as_the_branch_that_asked() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let inbox = NoteInbox::default();
        let extract = crate::extract::Extract::from_arg(&serde_json::json!({"type": "object"}))
            .expect("a schema");
        let mut launch = crate::util::test::launch(Role::Custom, "role_writer:draft");
        launch.name = "writer".to_string();
        launch.identifier = Some("draft".to_string());
        launch.chain = Some(Box::new(crate::launch::Chain {
            id: "chain-1".to_string(),
            task: "the task".to_string(),
            user: "owner".to_string(),
            channel: "gui".to_string(),
            workspace: "myproj".to_string(),
            inherited: None,
            current: crate::launch::Step::worker(),
            step: 0,
            next: Vec::new(),
            suppressed: false,
        }));
        launch.extract = Some(extract);
        launch.suppressed = true;
        let branch_agent = launch.agent_id.clone();
        let launch_id =
            crate::util::test::save_test_launch_on_branch(&mut launch, &branch_agent).await;
        let mut shape = make_job(Role::Custom, "myproj", "owner", "gui");
        shape.launch_id = Some(launch_id.clone());
        let note = note_job(
            "analyst",
            "keep going",
            String::new(),
            String::new(),
            String::new(),
            Role::Worker,
        );
        inbox.pending.lock().unwrap_poison().push(note);

        let mut waiting = std::collections::VecDeque::new();
        adopt_notes(&inbox, Some(&shape), &mut waiting);
        let adopted = waiting.pop_front().expect("the note becomes the next turn");
        assert_eq!(
            adopted.role,
            Role::Custom,
            "it runs as the branch, not a worker"
        );
        assert_eq!(adopted.workspace_name, "myproj", "in the branch's folder");
        assert_eq!(adopted.user_name, "owner", "as the branch's own account");
        assert_eq!(adopted.channel, "gui");
        assert_eq!(
            adopted.launch_id.as_deref(),
            Some(launch_id.as_str()),
            "the launch travels, so the branch's report returns to its asker"
        );
        let resolved = resolve_launch_for_job("role_writer:draft", &adopted)
            .await
            .expect("resolve the note's launch")
            .expect("the note carries a launch");
        assert!(
            resolved.chain.is_none(),
            "a note is no step of the chain that ran here"
        );
        assert!(
            resolved.extract.is_none(),
            "a note answers into no schema of the dispatch that ran here"
        );
        assert!(!resolved.suppressed, "a note is never suppressed");
        assert_eq!(adopted.kind, MessageKind::AgentNote);
        assert!(
            inbox.pending.lock().unwrap_poison().is_empty(),
            "the buffer is drained, not copied"
        );

        // Nothing has run yet: the note keeps the shape the router gave it.
        inbox.pending.lock().unwrap_poison().push(note_job(
            "analyst",
            "keep going",
            "myproj".to_string(),
            "owner".to_string(),
            "gui".to_string(),
            Role::Worker,
        ));
        let mut waiting = std::collections::VecDeque::new();
        adopt_notes(&inbox, None, &mut waiting);
        assert_eq!(waiting.pop_front().map(|job| job.role), Some(Role::Worker));
    }

    /// A reply runs as its asker under the asking launch's snapshot: a non-envelope job drops the
    /// chain, extract and suppression, while the launch's own outbox row and a recovery retry keep
    /// the full launch.
    #[tokio::test]
    async fn a_reply_runs_under_the_askers_launch_snapshot_not_its_chain() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let asker_agent = crate::address::AgentAddress::custom_role("writer", Some("draft")).id();
        let mut asker_launch = crate::util::test::launch(Role::Custom, &asker_agent);
        asker_launch.name = "writer".to_string();
        asker_launch.identifier = Some("draft".to_string());
        asker_launch.workspace_name = "myproj".to_string();
        asker_launch.chain = Some(Box::new(crate::launch::Chain {
            id: "reply_chain".to_string(),
            task: "the task".to_string(),
            user: "owner".to_string(),
            channel: "gui".to_string(),
            workspace: "myproj".to_string(),
            inherited: None,
            current: crate::launch::Step::worker(),
            step: 0,
            next: Vec::new(),
            suppressed: false,
        }));
        asker_launch.extract = Some(
            crate::extract::Extract::from_arg(&serde_json::json!({"type": "object"}))
                .expect("a schema"),
        );
        asker_launch.suppressed = true;
        let launch_id =
            crate::util::test::save_test_launch_on_branch(&mut asker_launch, &asker_agent).await;
        let asker = Asker::of(&asker_launch, "myproj");

        let job = branch_job(
            "the answer".to_string(),
            &asker,
            MessageKind::CustomRoleNotify,
            Some("produced"),
        );
        assert_eq!(job.role, Role::Custom, "the reply runs as its asker");
        assert_eq!(job.launch_id.as_deref(), Some(launch_id.as_str()));
        let resolved = resolve_launch_for_job(&asker_agent, &job)
            .await
            .expect("resolve the reply's launch")
            .expect("the reply carries a launch");
        assert_eq!(resolved.name, "writer", "it is the asker's snapshot");
        assert!(resolved.chain.is_none(), "the chain stays with the step");
        assert!(resolved.extract.is_none(), "the schema stays with the step");
        assert!(!resolved.suppressed, "a reply is never suppressed");

        let mut envelope = job.clone();
        envelope.pending_job_id = Some(launch_id.clone());
        envelope.launch_own = true;
        let full = resolve_launch_for_job(&asker_agent, &envelope)
            .await
            .expect("resolve the launch's own envelope")
            .expect("the envelope carries a launch");
        assert!(full.chain.is_some(), "the outbox envelope keeps its chain");
        assert!(
            full.extract.is_some(),
            "the outbox envelope keeps its schema"
        );
        assert!(full.suppressed, "the outbox envelope keeps its suppression");

        let mut retry = job.clone();
        retry.kind = MessageKind::RecoveryRetry;
        retry.launch_own = true;
        let recovered = resolve_launch_for_job(&asker_agent, &retry)
            .await
            .expect("resolve the retry's launch")
            .expect("the retry carries a launch");
        assert!(
            recovered.chain.is_some(),
            "a recovery retry keeps the launch"
        );

        let mut asker_without_launch = asker;
        asker_without_launch.launch_id = None;
        let unlaunched = branch_job(
            "the answer".to_string(),
            &asker_without_launch,
            MessageKind::CustomRoleNotify,
            None,
        );
        assert_eq!(
            unlaunched.role,
            Role::Custom,
            "an asker without a launch is still its own role"
        );
        assert!(unlaunched.launch_id.is_none());
    }

    /// A failed launch handover commits neither the launch record nor its envelope.
    #[serial_test::serial(handover_records)]
    #[tokio::test]
    async fn a_failed_launch_handover_commits_neither_launch_nor_envelope() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let suffix = crate::generate_suffix();
        let chain = crate::launch::Chain {
            id: format!("failed_handover_chain_{suffix}"),
            task: "draft it".to_string(),
            user: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "gui".to_string(),
            workspace: "failed_handover_ws".to_string(),
            inherited: None,
            current: crate::launch::Step::worker(),
            step: 1,
            next: Vec::new(),
            suppressed: false,
        };
        let record = crate::launch::record_id(&chain.id, 1);
        // Occupy the deterministic envelope id so the handover's own INSERT collides.
        let blocker = make_job(Role::Worker, "failed_handover_ws", "admin", "gui");
        conn.execute(
            crate::jobs::PENDING_JOB_INSERT_SQL,
            crate::jobs::pending_job_params(&record, &blocker, "", None, &crate::db::now())
                .expect("encode the blocking envelope"),
        )
        .await
        .expect("seed the blocking envelope");
        let target = crate::address::AgentAddress::worker_branch(format!("closed_{suffix}")).id();
        let mut launch = crate::util::test::launch(Role::Worker, &target);
        launch.chain = Some(Box::new(chain));
        let job = make_job(Role::Worker, "failed_handover_ws", "admin", "gui");
        hand_over_with_launch(launch, job, &target, "test launch")
            .await
            .expect_err("the colliding envelope fails the handover");
        assert!(
            crate::launch_record::get(conn, &record)
                .await
                .unwrap()
                .is_none(),
            "the launch record rolls back with the failed envelope"
        );
        let rows = conn
            .query(
                "SELECT id FROM pending_jobs WHERE id = ?1",
                crate::db::params![record.as_str()],
            )
            .await
            .unwrap();
        assert_eq!(rows.len(), 1, "only the blocking envelope remains");
    }

    /// A note pushed while the loop has nothing queued wakes it, so it starts the next turn instead
    /// of waiting for one.
    #[tokio::test]
    async fn a_note_wakes_a_loop_that_has_nothing_queued() {
        crate::util::test::init_management_test_stores().await;
        let (_dir, ws) = crate::util::test::temp_workspace(&[]);
        let agent_id = crate::address::AgentAddress::worker_branch(format!(
            "wake{}",
            crate::generate_suffix()
        ))
        .id();
        let generation = crate::util::test::register_running_agent(
            &agent_id,
            Role::Worker,
            &ws,
            crate::work_unit::WorkUnit::Turn,
        );
        let inbox = Arc::new(NoteInbox::default());
        let (tx, mut rx) = mpsc::unbounded_channel();
        ROUTER
            .get()
            .expect("ROUTER initialised")
            .write()
            .unwrap_poison()
            .insert(
                agent_id.clone(),
                Consumer {
                    jobs: tx,
                    notes: Some(Arc::clone(&inbox)),
                },
            );
        crate::agent::registry::AGENT_REGISTRY
            .attach_note_sink(&agent_id, NoteSink::Buffer(Arc::clone(&inbox)));

        // Nothing is queued, so the loop is waiting on exactly this future; the note the router
        // takes wakes it instead of waiting for a turn.
        let shutdown = CancellationToken::new();
        let waiting = Arc::clone(&inbox);
        let wake = tokio::spawn(async move { next_job(&mut rx, &waiting, &shutdown).await });
        assert!(
            route_note(&agent_id, "analyst", "wake up", None)
                .await
                .expect("a note is answered")
        );
        let next = tokio::time::timeout(std::time::Duration::from_secs(5), wake)
            .await
            .expect("the note wakes a loop that has nothing queued")
            .expect("the loop's own future");
        assert!(matches!(next, Next::Note));
        let mut waiting = std::collections::VecDeque::new();
        adopt_notes(&inbox, None, &mut waiting);
        assert_eq!(
            waiting.pop_front().map(|job| job.content),
            Some(crate::agent::format_note_message("analyst", "wake up")),
            "the note the wake announced is the turn it starts"
        );

        unregister_agent(&agent_id);
        crate::agent::registry::AGENT_REGISTRY.deregister(&agent_id, generation);
    }

    /// A conversation whose turns run under a consumer loop has no inbox of its own: the note waits
    /// in its buffer for the running turn's next round, never in the turn queue.
    #[tokio::test]
    async fn a_note_to_a_loop_run_conversation_waits_in_its_buffer_for_the_next_round() {
        crate::util::test::init_management_test_stores().await;
        let (_dir, ws) = crate::util::test::temp_workspace(&[]);
        let agent_id = crate::address::AgentAddress::worker_branch(format!(
            "noted-buffer{}",
            crate::generate_suffix()
        ))
        .id();
        let generation = crate::util::test::register_running_agent(
            &agent_id,
            Role::Worker,
            &ws,
            crate::work_unit::WorkUnit::Turn,
        );
        let inbox = Arc::new(NoteInbox::default());
        let (tx, mut rx) = mpsc::unbounded_channel();
        ROUTER
            .get()
            .expect("ROUTER initialised")
            .write()
            .unwrap_poison()
            .insert(
                agent_id.clone(),
                Consumer {
                    jobs: tx,
                    notes: Some(Arc::clone(&inbox)),
                },
            );
        crate::agent::registry::AGENT_REGISTRY
            .attach_note_sink(&agent_id, NoteSink::Buffer(Arc::clone(&inbox)));

        assert!(
            route_note(&agent_id, "analyst", "first", None)
                .await
                .expect("a note is answered")
        );
        assert!(
            route_note(&agent_id, "analyst", "first", None)
                .await
                .expect("a note is answered"),
            "the same note twice is two notes"
        );

        let queued: Vec<AgentJob> = std::mem::take(&mut *inbox.pending.lock().unwrap_poison());
        assert_eq!(queued.len(), 2, "both notes wait for the next round");
        assert!(queued.iter().all(|job| job.kind == MessageKind::AgentNote));
        assert_eq!(
            queued[0].content,
            crate::agent::format_note_message("analyst", "first")
        );
        assert!(
            rx.try_recv().is_err(),
            "a note is injected at the next round boundary, never queued as a turn"
        );

        unregister_agent(&agent_id);
        crate::agent::registry::AGENT_REGISTRY.deregister(&agent_id, generation);
    }

    /// A conversation's announcement memory ends with its session.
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
    /// Assistant, carrying the FULL response.
    #[tokio::test]
    #[serial_test::serial(provider)]
    async fn manager_notify_delivers_to_admin_assistant() {
        setup_response_test_infra().await;
        let target =
            crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME.to_owned()).id();
        let suffix = crate::generate_suffix();
        let workspace = format!("team_ws_{suffix}");
        let response = format!("FULL RESPONSE BODY — must survive verbatim §1 ✓ {suffix}");
        let record = format!("manager_record_{suffix}");

        route_manager_notify("", &workspace, None).await;
        route_manager_notify(&response, &workspace, None).await;

        let conn = &crate::session::store().conn;
        let pending = crate::jobs::list_pending_jobs(conn)
            .await
            .expect("list pending");
        // Scoped to the rows this test created: the global store is written by parallel tests too,
        // so a bare count for the target session would include other tests' rows.
        let matching: Vec<_> = pending
            .iter()
            .filter(|r| {
                r.target_agent_id == target
                    && r.envelope.contains(&suffix)
                    && r.envelope.contains(&response)
            })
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
            Some(workspace.as_str()),
            "the relayed job must name the source workspace so its [FILE:...] \
             markers stay authorized"
        );
        assert!(
            deserialized
                .content
                .contains(&format!("<manager-message workspace=\"{workspace}\">"))
                && deserialized.content.contains(&response),
            "envelope must carry the source workspace and the FULL response: {}",
            deserialized.content
        );

        // A Manager that answered a record files its message under that record, so the id the
        // caller was given is the id `stop` withdraws the message by.
        route_manager_notify(&response, &workspace, Some(&record)).await;
        assert!(
            crate::jobs::pending_envelope(conn, &crate::jobs::report_id(&record))
                .await
                .expect("read the queued report")
                .is_some(),
            "the manager message waits under the record it reports on"
        );

        for row in pending.iter().filter(|r| r.envelope.contains(&suffix)) {
            crate::jobs::delete_pending_job(conn, &row.id)
                .await
                .expect("delete pending row");
        }
        crate::jobs::delete_pending_job(conn, &crate::jobs::report_id(&record))
            .await
            .expect("delete the record's report");
    }

    /// A user with no row still gets the reply: sent through the originating channel and persisted
    /// under the seeded user, so an unregistered sender is never dropped.
    #[tokio::test]
    #[serial_test::serial(provider)]
    async fn test_deliver_unregistered_user_response() {
        // Its own channel name: the registry is process-global, so sharing the other delivery
        // test's spy would route the reply to whichever spy registered last.
        let spy_name = "__test_spy_unregistered_user";
        setup_response_test_infra().await;
        let (spy, sent) = crate::util::test::SpyChannel::new(spy_name);
        crate::channels::channel_registry().register(Arc::new(spy) as Arc<dyn Channel>);

        let job = AgentJob {
            delivered_bindings: Vec::new(),
            legacy_urgent: false,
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
            launch_id: None,
            launch_own: false,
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

    /// A custom role's answer returns to the agent that launched it.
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
        let mut asker_launch = crate::util::test::launch(
            Role::Custom,
            &crate::address::AgentAddress::custom_role("briefer", None).id(),
        );
        asker_launch.name = "briefer".to_string();
        asker_launch.prompt = "you brief".to_string();
        asker_launch.id = Some("briefer_asker_launch".to_string());
        let asker = Asker::of(
            &asker_launch,
            crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME),
        );
        let mut asker_rx = register_agent(&asker_launch.agent_id);
        let admin =
            crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME.to_owned()).id();
        let mut admin_rx = register_agent(&admin);

        // The role's answer was produced in its own folder, which travels with the envelope: a
        // `[FILE:]` marker in it is validated there, not against the asking branch's folder.
        let produced_in = "personal:editor_place";
        route_custom_role_message(
            "the answer",
            "editor",
            produced_in,
            None,
            Some(&asker),
            None,
        )
        .await;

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

        let ghost = Asker {
            launch_id: Some("deleted_launcher_launch".to_string()),
            agent_id: crate::address::AgentAddress::custom_role("ghost_role", None).id(),
            role: Role::Custom,
            name: "ghost_role".to_string(),
            identifier: None,
            workspace: asker.workspace.clone(),
        };
        let editor = crate::util::test::launch(
            Role::Custom,
            &crate::address::AgentAddress::custom_role("editor", None).id(),
        );
        let with_ghost = crate::Launch {
            reply_to: Some(Box::new(ghost)),
            ..editor.clone()
        };
        assert!(
            asker_of(&with_ghost).await.is_none(),
            "a deleted launcher falls back to the owner's Assistant"
        );

        // A launcher whose conversation was purged (a one-off run after its TTL) has nowhere to
        // receive the answer either, so it falls back the same way.
        let purged = crate::util::test::launch(Role::Custom, "rolerun_purged_away");
        let purged_asker = Asker {
            launch_id: None,
            agent_id: purged.agent_id.clone(),
            role: Role::Custom,
            name: "briefer".to_string(),
            identifier: None,
            workspace: "personal:admin".to_string(),
        };
        let with_purged = crate::Launch {
            reply_to: Some(Box::new(purged_asker)),
            ..editor
        };
        assert!(
            asker_of(&with_purged).await.is_none(),
            "a purged launcher's conversation falls back to the owner's Assistant"
        );
    }

    /// A worker turn reports under every launch it carried, and a recovered branch whose launches
    /// already settled queues no duplicate under a stale record.
    #[serial_test::serial(handover_records)]
    #[tokio::test]
    async fn a_batched_worker_turn_reports_under_every_launch() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let suffix = crate::generate_suffix();
        let stage_a = crate::address::AgentAddress::ticket(
            format!("batch_stage_a_{suffix}"),
            Role::Engineer.as_str(),
        )
        .id();
        let stage_b = crate::address::AgentAddress::ticket(
            format!("batch_stage_b_{suffix}"),
            Role::Engineer.as_str(),
        )
        .id();
        let branch = crate::address::AgentAddress::worker_branch(format!("batch_{suffix}")).id();
        let launch_b = crate::util::test::worker_launch(
            &branch,
            &format!("batch_{suffix}"),
            Some(crate::util::test::stage_asker(&stage_b, "batch_ws")),
        );
        let launch_a = crate::util::test::worker_launch(
            &branch,
            &format!("batch_{suffix}"),
            Some(crate::util::test::stage_asker(&stage_a, "batch_ws")),
        );
        let mut job = make_job(Role::Worker, "batch_ws", "admin", "gui");
        job.pending_job_id = Some("batch_record_b".to_string());
        let mut earlier_job = job.clone();
        earlier_job.pending_job_id = Some("batch_record_a".to_string());
        let earlier = ResolvedJob {
            job: earlier_job,
            launch: Some(launch_a),
        };
        route_worker_branch_reports(
            &branch,
            "the answer",
            &launch_b,
            "/tmp",
            &job,
            &[earlier],
            false,
        )
        .await;
        for (record, expected) in [
            ("batch_record_a", stage_a),
            ("batch_record_b", stage_b.clone()),
        ] {
            let report = crate::jobs::report_id(record);
            let (_, target) = crate::jobs::pending_envelope(&crate::session::store().conn, &report)
                .await
                .expect("read the queued report")
                .expect("the batched turn reports under {record}");
            assert_eq!(
                target, expected,
                "the report for {record} returns to the asker that made it"
            );
            crate::jobs::delete_pending_job(&crate::session::store().conn, &report)
                .await
                .expect("clean up the report");
        }

        let mut retry = make_job(Role::Worker, "batch_ws", "admin", "gui");
        retry.kind = MessageKind::RecoveryRetry;
        retry.pending_job_id = Some("batch_stale_record".to_string());
        route_worker_branch_reports(
            &branch,
            "late answer",
            &launch_b,
            "/tmp",
            &retry,
            &[],
            false,
        )
        .await;
        assert!(
            crate::jobs::pending_envelope(
                &crate::session::store().conn,
                &crate::jobs::report_id("batch_stale_record"),
            )
            .await
            .expect("read the stale report slot")
            .is_none(),
            "a settled launch gets no duplicate report under its stale id"
        );
    }

    /// A launch whose message shares the answered turn but was not among the turn's own queued
    /// jobs still gets its own report — routed to the asker that made that launch.
    #[serial_test::serial(handover_records, recover_from_restart)]
    #[tokio::test]
    async fn a_turn_reports_a_pending_launch_sharing_its_turn() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let suffix = crate::generate_suffix();
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join(format!("share_turn_{suffix}"))
                .to_string_lossy(),
            &format!("share_turn_ws_{suffix}"),
        )
        .await;
        crate::workspace::store()
            .set_paused(&ws.name, true)
            .await
            .expect("hold the workspace so no replay consumes the seeded launch");
        let stage_a = crate::address::AgentAddress::ticket(
            format!("share_stage_a_{suffix}"),
            Role::Engineer.as_str(),
        )
        .id();
        let stage_b = crate::address::AgentAddress::ticket(
            format!("share_stage_b_{suffix}"),
            Role::Engineer.as_str(),
        )
        .id();
        let branch = crate::address::AgentAddress::worker_branch(format!("share_{suffix}")).id();
        let record_a = format!("share_launch_a_{suffix}");
        let record_b = format!("share_launch_b_{suffix}");
        let conn = &crate::session::store().conn;
        let mut launch_a = crate::util::test::worker_launch(
            &branch,
            &format!("share_{suffix}"),
            Some(crate::util::test::stage_asker(&stage_a, &ws.name)),
        );
        let mut launch_b = crate::util::test::worker_launch(
            &branch,
            &format!("share_{suffix}"),
            Some(crate::util::test::stage_asker(&stage_b, &ws.name)),
        );
        launch_a.id = Some(record_a.clone());
        launch_b.id = Some(record_b.clone());
        for launch in [&mut launch_a, &mut launch_b] {
            launch.workspace_name.clone_from(&ws.name);
            launch.user_name = crate::users::ADMIN_USER_NAME.to_string();
            launch.channel = "gui".to_string();
        }
        let mut job_a = make_job(Role::Worker, &ws.name, "admin", "gui");
        job_a.launch_id = Some(record_a.clone());
        job_a.launch_own = true;
        let mut job_b = make_job(Role::Worker, &ws.name, "admin", "gui");
        job_b.launch_id = Some(record_b.clone());
        job_b.launch_own = true;
        job_b.pending_job_id = Some(record_b.clone());
        let tx = conn.begin_tx().await.expect("begin the turn's launches");
        for (launch, record, job) in [
            (&launch_a, record_a.as_str(), &job_a),
            (&launch_b, record_b.as_str(), &job_b),
        ] {
            crate::launch_record::save_tx(&tx, launch)
                .await
                .expect("save the launch");
            tx.execute(
                crate::jobs::PENDING_JOB_INSERT_SQL,
                crate::jobs::pending_job_params(record, job, "", Some(record), &crate::db::now())
                    .expect("encode the launch"),
            )
            .await
            .expect("seed the launch");
        }
        tx.commit().await.expect("commit the turn's launches");
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "user",
            "task a",
            Some("turn_shared"),
            Some(&record_a),
        )
        .await;
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "user",
            "task b",
            Some("turn_shared"),
            Some(&record_b),
        )
        .await;
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "assistant",
            "shared answer",
            Some("turn_shared"),
            None,
        )
        .await;

        assert_eq!(
            crate::session::store()
                .pending_job_ids_in_turn(&branch, &record_b)
                .await
                .unwrap(),
            vec![record_a.clone(), record_b.clone()]
        );
        let pending_rows = crate::jobs::list_pending_jobs(&crate::session::store().conn)
            .await
            .unwrap();
        let pending_ids: Vec<&str> = pending_rows.iter().map(|row| row.id.as_str()).collect();
        assert!(
            crate::jobs::pending_worker_launch(&record_a)
                .await
                .unwrap()
                .is_some(),
            "the seeded launch is still pending; rows: {pending_ids:?}"
        );
        route_worker_branch_reports(
            &branch,
            "shared answer",
            &launch_b,
            "/tmp",
            &job_b,
            &[],
            false,
        )
        .await;

        for (record, expected) in [(&record_a, stage_a), (&record_b, stage_b)] {
            let report = crate::jobs::report_id(record);
            let (_, target) = crate::jobs::pending_envelope(conn, &report)
                .await
                .expect("read the queued report")
                .expect("the shared turn reports under the launch");
            assert_eq!(target, expected);
            crate::jobs::delete_pending_job(conn, &report)
                .await
                .expect("clean up the report");
        }
        crate::jobs::delete_pending_job(conn, &record_a)
            .await
            .expect("clean up the seeded launch");
    }

    /// A report for a waiting stage whose queue write failed is refused, never routed: the live
    /// turn keeps its launch pending for the recovery retry, which persists it once for the stage
    /// to consume.
    #[serial_test::serial(handover_records)]
    #[tokio::test]
    async fn an_unpersisted_awaited_report_keeps_its_launch_pending() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let target =
            crate::address::AgentAddress::ticket("unpersisted_report", Role::Engineer.as_str())
                .id();
        let branch = crate::address::AgentAddress::worker_branch("unpersisted_branch").id();
        let asker = crate::util::test::stage_asker(&target, "report_ws");
        let mut launch =
            crate::util::test::worker_launch(&branch, "unpersisted_branch", Some(asker));
        let record = "unpersisted_awaited_report";
        launch.id = Some(record.to_string());
        launch.workspace_name = "report_ws".to_string();
        launch.user_name = crate::users::ADMIN_USER_NAME.to_string();
        launch.channel = "gui".to_string();
        let report = crate::jobs::report_id(record);
        let mut launch_job = make_job(Role::Worker, "report_ws", "admin", "gui");
        launch_job.launch_id = Some(record.to_string());
        launch_job.launch_own = true;
        launch_job.pending_job_id = Some(record.to_string());
        crate::util::test::save_launch_with_pending(&launch, record, "", &launch_job, Some(record))
            .await;
        let mut existing = make_job(Role::Assistant, "report_ws", "admin", "gui");
        let existing_target =
            crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        persist_and_stamp(&mut existing, report.clone(), &existing_target)
            .await
            .expect("seed the colliding pending row");
        let mut inbox = register_agent(&target);
        let kept = route_worker_branch_reports(
            &branch,
            "the answer",
            &launch,
            "/tmp",
            &launch_job,
            &[],
            false,
        )
        .await;
        assert_eq!(
            kept,
            [record.to_string()],
            "the failed write keeps the launch"
        );
        assert!(
            inbox.try_recv().is_err(),
            "an unpersisted awaited report is never routed"
        );
        confirm_pending_id(
            launch_job
                .pending_job_id
                .as_deref()
                .expect("the job's record"),
            &kept,
        )
        .await;
        assert!(
            crate::jobs::pending_worker_launch(record)
                .await
                .expect("read the launch")
                .is_some(),
            "the live turn leaves the launch pending for the retry"
        );
        crate::jobs::delete_pending_job(&crate::session::store().conn, &report)
            .await
            .expect("clear the collision");
        assert!(
            route_worker_branch_reports(
                &branch,
                "the answer",
                &launch,
                "/tmp",
                &launch_job,
                &[],
                false,
            )
            .await
            .is_empty(),
            "the retry persists the report"
        );
        assert!(
            crate::jobs::pending_envelope(&crate::session::store().conn, &report)
                .await
                .expect("read the queued report")
                .is_some(),
            "the report is queued once for the waiting stage"
        );
        assert!(
            inbox.try_recv().is_err(),
            "the waiting stage consumes the durable row"
        );
        crate::jobs::delete_pending_job(&crate::session::store().conn, &report)
            .await
            .expect("clean up the queued report");
        crate::jobs::delete_pending_job(&crate::session::store().conn, record)
            .await
            .expect("clean up the launch");
        unregister_agent(&target);
    }

    /// A recovered branch with two launches reports each launch's own answer to its own asker.
    #[serial_test::serial(handover_records)]
    #[tokio::test]
    async fn a_recovered_branch_reports_each_launch_to_its_own_asker() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let suffix = crate::generate_suffix();
        let stage_a = crate::address::AgentAddress::ticket(
            format!("rec_stage_a_{suffix}"),
            Role::Engineer.as_str(),
        )
        .id();
        let stage_b = crate::address::AgentAddress::ticket(
            format!("rec_stage_b_{suffix}"),
            Role::Engineer.as_str(),
        )
        .id();
        let branch = crate::address::AgentAddress::worker_branch(format!("rec_{suffix}")).id();
        let mut launch_a = crate::util::test::worker_launch(
            &branch,
            &format!("rec_{suffix}"),
            Some(crate::util::test::stage_asker(&stage_a, "rec_ws")),
        );
        let mut launch_b = crate::util::test::worker_launch(
            &branch,
            &format!("rec_{suffix}"),
            Some(crate::util::test::stage_asker(&stage_b, "rec_ws")),
        );
        let record_a = format!("rec_launch_a_{suffix}");
        let record_b = format!("rec_launch_b_{suffix}");
        launch_a.id = Some(record_a.clone());
        launch_b.id = Some(record_b.clone());
        let conn = &crate::session::store().conn;
        for (record, launch) in [(&record_a, &mut launch_a), (&record_b, &mut launch_b)] {
            launch.workspace_name = "rec_ws".to_string();
            launch.user_name = crate::users::ADMIN_USER_NAME.to_string();
            launch.channel = "gui".to_string();
            let mut job = make_job(Role::Worker, "rec_ws", "admin", "gui");
            job.launch_id = Some(record.clone());
            job.launch_own = true;
            crate::util::test::save_launch_with_pending(
                launch,
                record,
                "",
                &job,
                Some(record.as_str()),
            )
            .await;
        }
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "user",
            "task a",
            Some("turn_a"),
            Some(&record_a),
        )
        .await;
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "assistant",
            "answer a",
            Some("turn_a"),
            None,
        )
        .await;
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "user",
            "task b",
            Some("turn_b"),
            Some(&record_b),
        )
        .await;
        crate::util::test::seed_session_row_with_identity(
            conn,
            &branch,
            "assistant",
            "answer b",
            Some("turn_b"),
            None,
        )
        .await;
        let mut retry = make_job(Role::Worker, "rec_ws", "admin", "gui");
        retry.kind = MessageKind::RecoveryRetry;
        retry.pending_job_id = Some(record_b.clone());
        route_worker_branch_reports(&branch, "answer b", &launch_b, "/tmp", &retry, &[], false)
            .await;
        for (record, expected, answer) in [
            (&record_a, stage_a, "answer a"),
            (&record_b, stage_b, "answer b"),
        ] {
            let report = crate::jobs::report_id(record);
            let (envelope, target) = crate::jobs::pending_envelope(conn, &report)
                .await
                .expect("read the report")
                .expect("the recovered launch has its own report");
            assert_eq!(
                target, expected,
                "the report for {record} reaches its own asker"
            );
            assert!(
                envelope.content.contains(answer),
                "the report for {record} carries its own answer: {}",
                envelope.content
            );
            crate::jobs::delete_pending_job(conn, &report)
                .await
                .expect("clean up the report");
            crate::jobs::delete_pending_job(conn, record)
                .await
                .expect("clean up the launch");
        }
    }

    #[test]
    fn a_plain_builtin_turn_stays_a_singleton_group() {
        let mut launch = crate::util::test::launch(Role::Manager, "manager_ws");
        assert!(
            matches!(turn_work(Some(&launch)), crate::work_unit::WorkUnit::Turn),
            "a built-in turn is not a branch launch group"
        );
        launch.role = Role::Custom;
        launch.name = "writer".to_string();
        launch.identifier = Some("night".to_string());
        assert!(
            matches!(
                turn_work(Some(&launch)),
                crate::work_unit::WorkUnit::Launch { .. }
            ),
            "a custom-role branch is a launch group"
        );
        launch.chain = Some(Box::new(crate::launch::Chain {
            id: "turn_work_chain".to_string(),
            task: "draft it".to_string(),
            user: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "gui".to_string(),
            workspace: "manager_ws".to_string(),
            inherited: None,
            current: crate::launch::Step::worker(),
            step: 1,
            next: Vec::new(),
            suppressed: false,
        }));
        assert!(
            matches!(
                turn_work(Some(&launch)),
                crate::work_unit::WorkUnit::Chain { .. }
            ),
            "a chain step stays a chain group"
        );
    }

    #[test]
    fn conversational_messages_and_contract_launches_are_classified() {
        let job = |kind: MessageKind, content: &str| {
            let mut job = make_job(Role::Worker, "ws", "admin", "gui");
            job.kind = kind;
            job.content = content.to_string();
            job
        };
        let plain = job(MessageKind::UserMessage, "hello");
        assert!(is_conversational(&plain, None));
        let mut launched = plain.clone();
        launched.launch_id = Some("launch_handover".to_string());
        assert!(
            is_conversational(&launched, None),
            "a delegation-view launch reference does not own a turn contract"
        );
        let mut owned = plain.clone();
        owned.launch_own = true;
        assert!(
            !is_conversational(&owned, None),
            "a job carrying its own unresolved launch never shares a turn"
        );
        let skeleton = crate::util::test::launch(Role::Manager, "manager_ws");
        assert!(
            is_conversational(&owned, Some(&skeleton)),
            "a bare Manager message handover joins a turn"
        );
        let mut surface = crate::util::test::launch(Role::Worker, "worker_branch");
        surface.identifier = Some("worker_branch".to_string());
        assert!(
            is_conversational(&owned, Some(&surface)),
            "a surface launch handover joins a running branch turn"
        );
        let mut branch = crate::util::test::launch(Role::Worker, "worker_branch");
        branch.identifier = Some("worker_branch".to_string());
        branch.reply_to = Some(Box::new(crate::Asker::of(
            &crate::util::test::launch(Role::Manager, "manager_ws"),
            "ws",
        )));
        assert!(
            !is_conversational(&owned, Some(&branch)),
            "an asker-contract branch launch runs as its own single-job turn"
        );
        assert!(
            is_conversational(&plain, Some(&branch)),
            "a branch-routed delegation view joins the running branch turn"
        );
        let mut asker = crate::util::test::launch(Role::Manager, "manager_ws");
        asker.reply_to = Some(Box::new(crate::Asker::of(
            &crate::util::test::launch(Role::Worker, "worker_ws"),
            "ws",
        )));
        assert!(
            !is_conversational(&owned, Some(&asker)),
            "an anonymous handover with its own asker is contract-bearing"
        );
        assert!(
            is_conversational(&plain, Some(&asker)),
            "a delegation view keeps its branch's reply route, not a turn contract"
        );
        let mut launch = crate::util::test::launch(Role::Worker, "worker_branch");
        launch.suppressed = true;
        assert!(!is_conversational(&owned, Some(&launch)));
        launch.suppressed = false;
        launch.extract =
            Some(crate::extract::Extract::from_text(r#"{"type":"object"}"#).expect("a schema"));
        assert!(!is_conversational(&owned, Some(&launch)));
        assert!(!is_conversational(
            &job(MessageKind::RecoveryRetry, ""),
            None
        ));
        assert!(!is_conversational(&job(MessageKind::UserMessage, ""), None));
        assert!(
            !is_conversational(&job(MessageKind::UserMessage, "  \n\t"), None),
            "a whitespace-only message is not injected as an empty user message"
        );
        assert!(is_conversational(
            &job(MessageKind::AnalyzeToolResult, "findings"),
            None
        ));
        assert!(is_conversational(
            &job(MessageKind::TicketNotify, "moved"),
            None
        ));
        assert!(is_conversational(
            &job(MessageKind::GuestReport, "report"),
            None
        ));
        assert!(is_conversational(
            &job(MessageKind::ManagerNotify, "notified"),
            None
        ));
        assert!(is_conversational(
            &job(MessageKind::CustomRoleNotify, "role answered"),
            None
        ));
        assert!(is_conversational(
            &job(MessageKind::ImplementResult, "worker done"),
            None
        ));
    }

    async fn chat_history_has(workspace: &str, content: &str) -> bool {
        crate::channels::chat_history::store()
            .conn
            .query_optional(
                "SELECT 1 FROM chat_history WHERE workspace = ?1 AND content = ?2 LIMIT 1",
                crate::db::params![workspace, content],
                |_| Ok::<(), anyhow::Error>(()),
            )
            .await
            .expect("read the chat history")
            .is_some()
    }

    fn inbox_pending_len(agent_id: &str) -> usize {
        ROUTER
            .get()
            .expect("router initialised")
            .read()
            .unwrap_poison()
            .get(agent_id)
            .and_then(|consumer| consumer.notes.as_ref())
            .map_or(0, |inbox| inbox.pending.lock().unwrap_poison().len())
    }

    async fn wait_for_inbox(agent_id: &str, expected: usize) {
        for _ in 0..500 {
            if inbox_pending_len(agent_id) >= expected {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        panic!(
            "expected {expected} pending inbox messages, got {}",
            inbox_pending_len(agent_id)
        );
    }

    async fn wait_for_requests(fake: &crate::util::test::FakeProvider, count: usize) {
        for _ in 0..500 {
            if fake.request_fingerprints.lock().unwrap().len() >= count {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        panic!("expected {count} model requests");
    }

    /// A real user-surface turn absorbs real result and notify envelopes of other envelopes at
    /// the next round boundary, and every absorbed message keeps its own file roots.
    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_user_turn_absorbs_real_result_and_notify_envelopes_mid_turn() {
        const SPY: &str = "__test_real_envelopes_spy";
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let _ = init_global();
        let registry = crate::channels::CHANNEL_REGISTRY
            .get_or_init(crate::channels::ChannelRegistry::default);
        let (spy, sent) = crate::util::test::SpyChannel::new(SPY);
        registry.register(Arc::new(spy) as Arc<dyn crate::channels::Channel>);
        crate::users::USER_STORE
            .get()
            .expect("user store")
            .bind_channel("admin", SPY, "admin")
            .await
            .expect("bind the spy channel");
        let suffix = crate::generate_suffix();
        let first_answer = format!("first answer {suffix}");
        let second_answer = format!("second answer {suffix}");
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let gate = Arc::new(tokio::sync::Notify::new());
        let fake = Arc::new(
            crate::util::test::FakeProvider::new()
                .ok(&first_answer)
                .ok(&second_answer)
                .hold_call(1, Arc::clone(&gate)),
        );
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let source_name = format!("real_env_source_{suffix}");
        let source_ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join(&source_name)
                .to_string_lossy(),
            &source_name,
        )
        .await;
        let admin_id = admin_assistant_id();
        let admin_ws = "personal:admin";
        // Clear a stale registration an earlier test may have left behind.
        unregister_agent(&admin_id);
        route_user_message_with_id(
            "first question".to_string(),
            admin_ws.to_string(),
            "admin".to_string(),
            "telegram".to_string(),
            Role::Assistant,
            Some("tg_chat_1".to_string()),
            None,
        )
        .await
        .expect("route the user-surface turn");
        wait_for_requests(&fake, 1).await;

        let result_job_id = format!("real_result_{suffix}");
        crate::jobs::spawn_job(
            &crate::session::store().conn,
            &result_job_id,
            "analyst task",
            admin_ws,
            "admin",
            "gui",
            Role::Assistant,
            &[crate::jobs::NewAgent {
                agent_id: format!("{result_job_id}_analyst"),
                kind: crate::jobs::AgentKind::Analyst,
                idx: Some(0),
                task: "analyst task".to_string(),
            }],
            &crate::jobs::SpawnChild::Analyze,
            crate::jobs::Dispatch {
                target: Some(admin_id.as_str()),
                ..Default::default()
            },
        )
        .await
        .expect("seed the analyst round");
        let result = crate::jobs::complete_durable_job(
            &result_job_id,
            format!("analyst findings {suffix}"),
            MessageKind::AnalyzeToolResult,
            Role::Assistant,
            "admin",
            "gui",
            admin_ws,
            None,
            Some(admin_id.as_str()),
        )
        .await;
        assert!(
            result.pending_job_id.is_some(),
            "the analyst result is queued durably"
        );
        crate::jobs::deliver_result(result, &admin_id).await;

        route_manager_notify(&format!("manager findings {suffix}"), &source_ws.name, None).await;
        route_custom_role_message(
            &format!("custom findings {suffix}"),
            "writer",
            &source_ws.name,
            None,
            None,
            None,
        )
        .await;
        route_user_message_with_id(
            format!("cross-surface follow-up {suffix}"),
            admin_ws.to_string(),
            "admin".to_string(),
            "cli".to_string(),
            Role::Assistant,
            Some("cli_target".to_string()),
            None,
        )
        .await
        .expect("route the cross-surface follow-up");
        let mut delegation_launch = crate::util::test::launch(Role::Assistant, &admin_id);
        delegation_launch.id = Some(format!("delegation_launch_{suffix}"));
        delegation_launch.reply_to = Some(Box::new(Asker {
            launch_id: None,
            agent_id: admin_id.clone(),
            role: Role::Assistant,
            name: String::new(),
            identifier: None,
            workspace: admin_ws.to_string(),
        }));
        let tx = crate::session::store()
            .conn
            .begin_tx()
            .await
            .expect("begin the delegation launch write");
        crate::launch_record::save_tx(&tx, &delegation_launch)
            .await
            .expect("save the delegation launch");
        tx.commit().await.expect("commit the delegation launch");
        let mut delegation_result = user_message_job(
            format!("delegation view result {suffix}"),
            admin_ws.to_string(),
            "admin".to_string(),
            "gui".to_string(),
            Role::Assistant,
            None,
        );
        delegation_result.launch_id = delegation_launch.id.clone();
        delegation_result.launch_own = false;
        route(&admin_id, delegation_result);
        let handover_id = format!("real_handover_{suffix}");
        let mut handover = user_message_job(
            format!("recorded follow-up {suffix}"),
            admin_ws.to_string(),
            "admin".to_string(),
            "telegram".to_string(),
            Role::Assistant,
            Some("tg_chat_1".to_string()),
        );
        handover.pending_job_id = Some(handover_id.clone());
        persist_pending(&handover, handover_id.clone(), &admin_id)
            .await
            .expect("persist the handover envelope");
        crate::jobs::open_handover_record(&handover_id, &handover, &admin_id, None)
            .await
            .expect("open the handover record");
        assert!(
            route(&admin_id, handover),
            "the handover record's message routes to the running turn"
        );

        wait_for_inbox(&admin_id, 6).await;
        gate.notify_one();

        let mut delivered = (false, false);
        for _ in 0..500 {
            delivered = (
                chat_history_has(admin_ws, &first_answer).await,
                chat_history_has(admin_ws, &second_answer).await,
            );
            if delivered.0 && delivered.1 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert_eq!(
            delivered,
            (true, true),
            "the turn delivers the answer it had and continues with the absorbed messages"
        );
        let messages = fake.request_messages.lock().unwrap().clone();
        assert_eq!(
            messages.len(),
            2,
            "one continuation call carries every absorbed message"
        );
        let second = &messages[1];
        assert!(
            second.contains("analyst findings"),
            "the analyst result joins the running turn: {second}"
        );
        assert!(
            second.contains("manager findings"),
            "the manager notify joins the running turn: {second}"
        );
        assert!(
            second.contains("custom findings"),
            "the custom-role notify joins the running turn: {second}"
        );
        assert!(
            second.contains("cross-surface follow-up"),
            "the cross-surface follow-up joins the running turn: {second}"
        );
        assert!(
            second.contains("delegation view result"),
            "a delegation-view result joins the running turn: {second}"
        );
        assert!(
            second.contains("recorded follow-up"),
            "the handover record's message joins the running turn: {second}"
        );
        let mut confirmed = false;
        for _ in 0..500 {
            if !crate::util::test::pending_row_exists(&result_job_id).await
                && !crate::util::test::pending_row_exists(&handover_id).await
            {
                confirmed = true;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert!(
            confirmed,
            "the delivered result's and the handover's pending rows are confirmed"
        );
        let (status, _, answer) = crate::util::test::record_row(&handover_id)
            .await
            .expect("the handover record stands");
        assert_eq!(status, crate::outcome::Outcome::Done.as_str());
        assert_eq!(
            answer.as_deref(),
            Some(second_answer.as_str()),
            "the answer that covered the mid-turn message settles its record"
        );

        let admin_path = std::path::PathBuf::from(
            crate::users::resolve_workspace(admin_ws)
                .await
                .expect("resolve the admin workspace")
                .expect("the personal workspace")
                .path,
        );
        let source_path = std::path::PathBuf::from(&source_ws.path);
        let sent = sent.lock().unwrap_poison();
        let answer = sent
            .iter()
            .find(|m| m.content.contains(&second_answer))
            .expect("the final answer is sent to the user's channel");
        assert!(
            answer.file_roots.contains(&admin_path),
            "the turn's own workspace root is present: {:?}",
            answer.file_roots
        );
        assert!(
            answer.file_roots.contains(&source_path),
            "the absorbed message's originating workspace root is present: {:?}",
            answer.file_roots
        );

        unregister_agent(&admin_id);
        crate::jobs::delete_round_rows(&crate::session::store().conn, &result_job_id)
            .await
            .expect("clean up the result record");
        crate::jobs::delete_round_rows(&crate::session::store().conn, &handover_id)
            .await
            .expect("clean up the handover record");
        let conn = &crate::session::store().conn;
        for row in crate::jobs::list_pending_jobs(conn)
            .await
            .expect("list pending")
            .into_iter()
            .filter(|r| r.id.contains(&suffix) || r.envelope.contains(&suffix))
        {
            crate::jobs::delete_pending_job(conn, &row.id)
                .await
                .expect("clean up the pending row");
        }
        let _ = crate::users::USER_STORE
            .get()
            .expect("user store")
            .unbind_channel("admin", SPY, "admin")
            .await;
    }

    /// A user message handed to a running custom-role branch joins its turn at the next round
    /// boundary, exactly as a note or result does.
    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_user_message_joins_a_running_custom_role_branch_mid_turn() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let _ = init_global();
        let _ = crate::channels::CHANNEL_REGISTRY
            .get_or_init(crate::channels::ChannelRegistry::default);
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let suffix = crate::generate_suffix();
        let role_name = format!("branch_role_{suffix}");
        crate::custom_role::create(
            &role_name,
            "answer briefly",
            &[],
            crate::custom_role::CustomRoleBehavior::Continuous,
        )
        .await
        .expect("create the custom role");
        let first_answer = format!("first branch answer {suffix}");
        let second_answer = format!("second branch answer {suffix}");
        let gate = Arc::new(tokio::sync::Notify::new());
        let fake = Arc::new(
            crate::util::test::FakeProvider::new()
                .ok(&first_answer)
                .ok(&second_answer)
                .hold_call(1, Arc::clone(&gate)),
        );
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let ws_name = format!("custom_branch_turn_{suffix}");
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join(&ws_name)
                .to_string_lossy(),
            &ws_name,
        )
        .await;
        let branch = crate::address::AgentAddress::custom_role(&role_name, Some("draft")).id();
        let admin_id = admin_assistant_id();
        let mut admin_rx = register_agent(&admin_id);
        let launch = || {
            let mut launch = crate::util::test::launch(Role::Custom, &branch);
            launch.name.clone_from(&role_name);
            launch.identifier = Some("draft".to_string());
            launch.prompt = "answer briefly".to_string();
            launch.workspace_name.clone_from(&ws.name);
            launch.user_name = crate::users::ADMIN_USER_NAME.to_string();
            launch.channel = "gui".to_string();
            launch
        };
        let first = AgentJob::new(
            format!("first branch message {suffix}"),
            ws.name.clone(),
            crate::users::ADMIN_USER_NAME,
            "gui",
            MessageKind::UserMessage,
            Role::Custom,
        );
        hand_over_with_launch(launch(), first, &branch, "test custom branch")
            .await
            .expect("hand over the first branch message");
        wait_for_requests(&fake, 1).await;
        let second = AgentJob::new(
            format!("second branch message {suffix}"),
            ws.name.clone(),
            crate::users::ADMIN_USER_NAME,
            "gui",
            MessageKind::UserMessage,
            Role::Custom,
        );
        hand_over_with_launch(launch(), second, &branch, "test custom branch follow-up")
            .await
            .expect("hand over the second branch message");
        wait_for_inbox(&branch, 1).await;
        gate.notify_one();
        wait_for_requests(&fake, 2).await;
        let messages = fake.request_messages.lock().unwrap().clone();
        assert_eq!(
            messages.len(),
            2,
            "the surface launch handover joins the running branch turn"
        );
        assert!(
            messages[1].contains("second branch message"),
            "the branch turn continues with the user message: {}",
            messages[1]
        );
        let _ = admin_rx.try_recv();
        unregister_agent(&branch);
        unregister_agent(&admin_id);
        let conn = &crate::session::store().conn;
        for row in crate::jobs::list_pending_jobs(conn)
            .await
            .expect("list pending")
            .into_iter()
            .filter(|r| r.envelope.contains(&suffix))
        {
            crate::jobs::delete_pending_job(conn, &row.id)
                .await
                .expect("clean up the pending row");
        }
    }

    /// A Manager's real user turn absorbs a real ticket notification at its next round boundary.
    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_manager_turn_absorbs_a_real_ticket_notify_mid_turn() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let _ = init_global();
        let _ = crate::channels::CHANNEL_REGISTRY
            .get_or_init(crate::channels::ChannelRegistry::default);
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let suffix = crate::generate_suffix();
        let first_answer = format!("first answer {suffix}");
        let second_answer = format!("second answer {suffix}");
        let gate = Arc::new(tokio::sync::Notify::new());
        let fake = Arc::new(
            crate::util::test::FakeProvider::new()
                .ok(&first_answer)
                .ok(&second_answer)
                .hold_call(1, Arc::clone(&gate)),
        );
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let ws_name = format!("real_env_manager_{suffix}");
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join(&ws_name)
                .to_string_lossy(),
            &ws_name,
        )
        .await;
        let manager_id = crate::address::AgentAddress::manager(ws.name.clone()).id();
        let admin_id = admin_assistant_id();
        let mut admin_rx = register_agent(&admin_id);
        route_user_message_with_id(
            format!("manager question {suffix}"),
            ws.name.clone(),
            "admin".to_string(),
            "telegram".to_string(),
            Role::Manager,
            Some("tg_manager_1".to_string()),
            None,
        )
        .await
        .expect("route the manager turn");
        wait_for_requests(&fake, 1).await;
        stamp_and_route(
            AgentJob::new(
                format!("ticket moved {suffix}"),
                ws.name.clone(),
                String::new(),
                String::new(),
                MessageKind::TicketNotify,
                Role::Manager,
            ),
            &manager_id,
            "ticket-notify",
        )
        .await;
        route_user_message_with_id(
            format!("manager follow-up {suffix}"),
            ws.name.clone(),
            "admin".to_string(),
            "telegram".to_string(),
            Role::Manager,
            Some("tg_manager_2".to_string()),
            None,
        )
        .await
        .expect("route the manager follow-up");
        wait_for_inbox(&manager_id, 2).await;
        gate.notify_one();

        let mut notified = Vec::new();
        for _ in 0..2 {
            let job = tokio::time::timeout(std::time::Duration::from_secs(2), admin_rx.recv())
                .await
                .expect("a manager notification arrives")
                .expect("the notification envelope");
            notified.push(job.content);
        }
        assert!(
            notified
                .iter()
                .any(|content| content.contains("second answer")),
            "the manager's final answer is delivered: {notified:?}"
        );
        let messages = fake.request_messages.lock().unwrap().clone();
        assert_eq!(
            messages.len(),
            2,
            "the ticket notify and follow-up continue the running manager turn"
        );
        assert!(
            messages[1].contains("ticket moved"),
            "the ticket notify joins the manager turn: {}",
            messages[1]
        );
        assert!(
            messages[1].contains("manager follow-up"),
            "the manager user follow-up joins its running turn: {}",
            messages[1]
        );

        unregister_agent(&manager_id);
        unregister_agent(&admin_id);
        let conn = &crate::session::store().conn;
        for row in crate::jobs::list_pending_jobs(conn)
            .await
            .expect("list pending")
            .into_iter()
            .filter(|r| r.id.contains(&suffix) || r.envelope.contains(&suffix))
        {
            crate::jobs::delete_pending_job(conn, &row.id)
                .await
                .expect("clean up the pending row");
        }
    }

    /// A contract-bearing launch stays its own single-job turn and absorbs no conversational
    /// message while it runs; the message waits for its own turn.
    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_contract_launch_stays_its_own_turn_and_absorbs_nothing() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let _ = init_global();
        let _ = crate::channels::CHANNEL_REGISTRY
            .get_or_init(crate::channels::ChannelRegistry::default);
        let suffix = crate::generate_suffix();
        let first_answer = format!("first answer {suffix}");
        let contract_answer = format!("contract answer {suffix}");
        let follow_up_answer = format!("follow-up answer {suffix}");
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let gate = Arc::new(tokio::sync::Notify::new());
        let fake = Arc::new(
            crate::util::test::FakeProvider::new()
                .ok(&first_answer)
                .ok(&contract_answer)
                .ok(&follow_up_answer)
                .hold_call(2, Arc::clone(&gate)),
        );
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let admin_id = admin_assistant_id();
        let admin_ws = "personal:admin";
        // Clear a stale registration an earlier test may have left behind.
        unregister_agent(&admin_id);
        route_user_message_with_id(
            "first question".to_string(),
            admin_ws.to_string(),
            "admin".to_string(),
            "telegram".to_string(),
            Role::Assistant,
            Some("tg_chat_1".to_string()),
            None,
        )
        .await
        .expect("route the first turn");
        for _ in 0..500 {
            if chat_history_has(admin_ws, &first_answer).await {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert!(
            chat_history_has(admin_ws, &first_answer).await,
            "the first turn completes before the contract job"
        );

        let mut launch = crate::util::test::launch(Role::Assistant, &admin_id);
        launch.reply_to = Some(Box::new(Asker {
            launch_id: None,
            agent_id: admin_id.clone(),
            role: Role::Assistant,
            name: String::new(),
            identifier: None,
            workspace: admin_ws.to_string(),
        }));
        launch.workspace_name = admin_ws.to_string();
        launch.user_name = "admin".to_string();
        launch.channel = "telegram".to_string();
        let launch_id = crate::util::test::save_test_launch_on_branch(&mut launch, &admin_id).await;
        let mut contract = user_message_job(
            "contract message".to_string(),
            admin_ws.to_string(),
            "admin".to_string(),
            "telegram".to_string(),
            Role::Assistant,
            Some("tg_chat_1".to_string()),
        );
        contract.launch_id = Some(launch_id);
        contract.launch_own = true;
        route(&admin_id, contract);
        wait_for_requests(&fake, 2).await;
        route_user_message_with_id(
            "follow-up while contract runs".to_string(),
            admin_ws.to_string(),
            "admin".to_string(),
            "telegram".to_string(),
            Role::Assistant,
            Some("tg_chat_1".to_string()),
            None,
        )
        .await
        .expect("route the follow-up");
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        assert_eq!(
            inbox_pending_len(&admin_id),
            0,
            "a contract-bearing turn absorbs no message into its inbox"
        );
        gate.notify_one();
        for _ in 0..500 {
            if chat_history_has(admin_ws, &follow_up_answer).await {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert!(
            chat_history_has(admin_ws, &contract_answer).await,
            "the contract turn delivers its own answer"
        );
        assert!(
            chat_history_has(admin_ws, &follow_up_answer).await,
            "the follow-up waits and runs as its own turn"
        );
        let messages = fake.request_messages.lock().unwrap().clone();
        assert_eq!(
            messages.len(),
            3,
            "the contract turn and the follow-up each made their own model call"
        );
        assert!(messages[1].contains("contract message"));
        assert!(messages[2].contains("follow-up while contract runs"));
        unregister_agent(&admin_id);
    }

    #[test]
    fn a_legacy_urgent_envelope_is_read_and_never_written_again() {
        let job = make_job(Role::Assistant, "ws", "alice", "gui");
        let mut legacy = serde_json::to_value(&job).expect("encode");
        legacy["urgent"] = serde_json::json!(true);
        let parsed: AgentJob = serde_json::from_value(legacy).expect("legacy urgent mark accepted");
        assert_eq!(parsed.content, job.content);
        assert!(
            !serde_json::to_string(&job)
                .expect("encode")
                .contains("urgent"),
            "the removed urgent mark is never written again"
        );
        let mut unknown = serde_json::to_value(&job).expect("encode");
        unknown["not_a_field"] = serde_json::json!(1);
        assert!(
            serde_json::from_value::<AgentJob>(unknown).is_err(),
            "unknown fields stay refused"
        );
    }

    /// A Manager user message's injected content still carries its own workspace's drained chronicle
    /// ahead of the message.
    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_manager_message_content_prepends_its_workspace_chronicle() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let ws = format!("manager_chronicle_{}", crate::generate_suffix());
        assert!(
            crate::pipeline::chronicle::drain(&ws).await.is_empty(),
            "the first drain seeds the workspace cursor"
        );
        crate::session::store()
            .conn
            .execute(
                "INSERT INTO ticket_chronicle (ticket_id, workspace_name, source_phase, \
                 target_phase, at, actor) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                crate::db::params![
                    "t1",
                    ws.as_str(),
                    "in_development",
                    "verification",
                    crate::db::now(),
                    "engineer"
                ],
            )
            .await
            .expect("insert a chronicle row");
        let mut job = make_job(Role::Manager, &ws, "", "gui");
        job.content = "what happened?".to_string();

        let content = incoming_content(&job).await;

        assert!(
            content.starts_with("<ticket-updates>"),
            "the chronicle block is prepended: {content}"
        );
        assert!(
            content.ends_with("what happened?"),
            "the Manager's own message follows the block: {content}"
        );
    }
}
