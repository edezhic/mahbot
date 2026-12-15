//! One agent's turn: from a routed job to a finalized session through every tool round in between,
//! plus the role/toolset metadata a turn is built from (`run_agent`, `run_default_agent`).
//! Submodules own what a running agent reads and publishes (`role`, `registry`, `message_router`,
//! `skills`, `extraction`, `maintainer`) — not the conversation store of [`crate::session`].

use std::sync::Arc;
use std::time::Instant;

use anyhow::Context;
use tracing::Instrument;

use crate::providers::reasoning::assistant_replay_payload;
use crate::session::Session;
use crate::stop::StopReason;
use crate::tools::custom::AccountTools;
use crate::tools::{
    ImagePayload, ToolExecutionOutcome, find_tool, format_tool_failure_feedback,
    normalize_tool_call,
};
use crate::util::UnwrapPoison;
use crate::{Agent, ChatMessage, ChatRequest, ChatResponse, Tool, ToolCall};

pub(crate) mod extraction;
pub mod maintainer;
pub mod message_router;
pub mod registry;
pub(crate) mod role;
mod round_wait;
pub(crate) mod skills;

// Set once per tool batch (per `execute_tool_group` round), not per individual tool `execute()`,
// and read synchronously — before any `tokio::spawn` boundary when the value must cross one.
// Background agents (management, maintainer, workspace) fall back to an empty string.
/// Synchronous read of [`CURRENT_TOOL_USER_NAME`]; the task-local contract above applies.
pub(crate) fn tool_user_name() -> String {
    CURRENT_TOOL_USER_NAME
        .try_with(String::clone)
        .unwrap_or_default()
}

/// The role this turn runs as, named the way a person names it: a custom role's OWN name, a
/// built-in role's token otherwise; `custom` is never reported. Empty outside an agent run.
pub(crate) fn tool_role_name() -> String {
    let launch = CURRENT_TOOL_CUSTOM_LAUNCH
        .try_with(std::clone::Clone::clone)
        .unwrap_or(None);
    match launch {
        Some(launch) if launch.role == crate::Role::Custom && !launch.name.is_empty() => {
            launch.name
        }
        _ => CURRENT_TOOL_AGENT_TRACKING
            .try_with(|tracking| tracking.as_ref().map(|tracking| tracking.role.clone()))
            .unwrap_or(None)
            .unwrap_or_default(),
    }
}

/// The calling agent's session id alone — the identity a session-scoped action needs when the user
/// is not part of it: a Manager session driven by ticket notifications has no user name, so
/// [`tool_identity`] refuses those turns.
pub(crate) fn tool_agent_id() -> anyhow::Result<String> {
    current_agent_id()
        .context("No agent identity available — the tool must run in an agent session.")
}

/// Identity of the agent executing a tool call: `(agent_id, user_name)`. Errors outside a user
/// session.
pub(crate) fn tool_identity() -> anyhow::Result<(String, String)> {
    let user_name = tool_user_name();
    let agent_id = current_agent_id()
        .filter(|_| !user_name.is_empty())
        .context("No agent identity available — the tool must run in a user session.")?;
    Ok((agent_id, user_name))
}

/// The calling agent's session id as the task-local carries it: `None` outside an agent run and for
/// the empty id.
pub(crate) fn current_agent_id() -> Option<String> {
    CURRENT_TOOL_AGENT_ID
        .try_with(Option::clone)
        .ok()
        .flatten()
        .filter(|agent_id| !agent_id.is_empty())
}

/// The calling agent's group — the identity its own run occupies its workspace folder with, so a
/// launch it hands that folder is not a second writer. `None` outside an agent run.
pub(crate) fn tool_group() -> Option<String> {
    let agent_id = current_agent_id()?;
    let parent = CURRENT_TOOL_PARENT_KEY
        .try_with(Option::clone)
        .ok()
        .flatten();
    Some(crate::agent::registry::group_key(
        parent.as_ref(),
        &agent_id,
    ))
}

#[derive(Default)]
pub(crate) struct ToolRecordAttribution {
    pub agent_id: String,
    pub agent_role: String,
    pub ticket: String,
}

/// The attribution [`crate::logs::record_warn_row`] rows carry: empty outside an agent run, ticket
/// empty when the run has none.
pub(crate) fn tool_record_attribution() -> ToolRecordAttribution {
    let identity = CURRENT_TOOL_AGENT_TRACKING
        .try_with(|tracking| {
            tracking
                .as_ref()
                .map(|tracking| (tracking.role.clone(), tracking.ticket.clone()))
        })
        .ok()
        .flatten();
    let Some((agent_role, ticket)) = identity else {
        return ToolRecordAttribution::default();
    };
    ToolRecordAttribution {
        agent_id: CURRENT_TOOL_AGENT_ID
            .try_with(Option::clone)
            .unwrap_or_default()
            .unwrap_or_default(),
        agent_role,
        ticket,
    }
}

/// Synchronous read of [`CURRENT_TOOL_CHANNEL`]. Same contract as [`tool_user_name`].
pub(crate) fn tool_channel() -> String {
    CURRENT_TOOL_CHANNEL
        .try_with(String::clone)
        .unwrap_or_default()
}

pub(crate) fn tool_command_line() -> bool {
    CURRENT_TOOL_COMMAND_LINE
        .try_with(|flag| *flag)
        .unwrap_or(false)
}

/// Synchronous read of [`CURRENT_TOOL_CUSTOM_LAUNCH`] as a DELEGATION must carry it: a tool that
/// dispatches a durable round reads it before its `tokio::spawn` boundary.
///
/// The chain is stripped — it is the STEP's own record, so a chain-step role that launches another
/// agent must not hand it on. The step's `extract` goes with it, or every report-triggered turn of
/// that branch would be transformed into a schema its caller never asked of it.
pub(crate) fn tool_delegation_launch() -> Option<crate::Launch> {
    CURRENT_TOOL_CUSTOM_LAUNCH
        .try_with(std::clone::Clone::clone)
        .unwrap_or(None)
        .map(|mut launch| {
            launch.chain = None;
            launch.extract = None;
            launch
        })
}

pub(crate) fn tool_output_dir() -> Option<std::path::PathBuf> {
    CURRENT_TOOL_OUTPUT_DIR
        .try_with(std::clone::Clone::clone)
        .unwrap_or(None)
}

tokio::task_local! {
    pub(crate) static CURRENT_TOOL_USER_NAME: String;
    pub(crate) static CURRENT_TOOL_CHANNEL: String;
    /// Whether THIS call is the command line's own — `mahbot agents dispatch …` in the instance
    /// with no agent session behind it. Set ONLY by [`crate::cli::instance`]; never inferred from
    /// values a call carries, since other executors carry the same ones.
    pub(crate) static CURRENT_TOOL_COMMAND_LINE: bool;
    /// The caller's DIRECT PARENT INVOCATION key, so tools that spawn sub-agents (`agents`) land in
    /// the caller's Running Agents group. `None` = workspace singleton.
    pub(crate) static CURRENT_TOOL_PARENT_KEY: Option<crate::agent::registry::ParentKey>;
    pub(crate) static CURRENT_TOOL_PARENT_LABEL: Option<String>;
    /// The caller's background shell session registry, so the shell tool (Full roles only)
    /// registers sessions that are force-killed when the agent drops. `None` outside an agent run.
    pub(crate) static CURRENT_TOOL_BACKGROUND_SESSIONS:
        Option<std::sync::Arc<crate::tools::shell::BackgroundSessions>>;
    /// The caller's id, so the shell tool attributes its spill files to it; `None` outside a run.
    pub(crate) static CURRENT_TOOL_AGENT_ID: Option<String>;
    pub(crate) static CURRENT_TOOL_AGENT_TRACKING:
        Option<crate::agent::registry::AgentTracking>;
    /// The caller's custom-role launch, so a tool dispatching a durable round carries its branch
    /// address into the envelope and job row.
    pub(crate) static CURRENT_TOOL_CUSTOM_LAUNCH: Option<crate::Launch>;
    /// Where a command-line call's produced files must land — set ONLY by [`crate::cli::instance`].
    /// `None` means the tool's own workspace directory.
    pub(crate) static CURRENT_TOOL_OUTPUT_DIR: Option<std::path::PathBuf>;
}

/// Maximum number of completed tool rounds before the agent loop bails out.
///
/// A tool round is the LLM call(s) that returned tool calls plus execution and commit of that
/// group. The counter increments only after a committed group; the final-answer call and the
/// image-rejection strip `continue` do not, so an agent can make more LLM calls than this cap.
///
/// **DO NOT REDUCE without benchmarking against real ticket tool-round distributions.** 1000 is
/// deliberate: legitimate work consumes hundreds of rounds and hitting the cap is EXTREMELY rare —
/// a safety net. Lowering it fails long-running agents mid-task.
const MAX_TOOL_ROUNDS: usize = 1000;

/// Retry-exhaustion marker carried by the context of an exhausted `llm_call`/`summarize`.
const RETRY_EXHAUSTION_MARKER: &str = "exhausted retry budget";

/// Attempts for the summarization call when the model answers with a tool call instead of a summary
/// — re-sent verbatim, so attempts stay byte-identical and the call is never executed.
const SUMMARIZE_ATTEMPTS: u32 = 3;

/// The interrupted turn's whole entry in the session — the only place the interruption is recorded.
const URGENT_INTERRUPT_ENTRY: &str = "interrupted by the user";

/// The result a call the urgent interrupt cut is settled with: an ordinary tool result — not a
/// failure — claiming no knowledge of the call's effect.
fn interrupted_outcome() -> ToolExecutionOutcome {
    ToolExecutionOutcome {
        output: crate::prompt::load_prompt("tool_interrupted.md")
            .trim()
            .to_string(),
        success: true,
        image_payloads: Vec::new(),
        text_is_content: false,
        preserve_text: false,
        suspended: false,
        ends_turn: false,
    }
}

/// Boxed future returned by [`Agent::complete_pending_tool_calls`]: naming the box breaks the async
/// opaque-type Send cycle between `agent` and `tools::analyze`.
type CompletePendingToolCallsFuture<'a> =
    std::pin::Pin<Box<dyn std::future::Future<Output = anyhow::Result<bool>> + Send + 'a>>;

/// Count DISTINCT data-URI image markers in the session's user messages — the second summarization
/// trigger. The `data:image/` pre-gate keeps the scan cheap and is a deliberate superset.
fn session_image_marker_count(history: &[ChatMessage]) -> usize {
    crate::session::image_cap::user_image_values(history)
        .filter(|value| value.starts_with("data:image/"))
        .collect::<std::collections::HashSet<_>>()
        .len()
}

/// An [`ImagePayload`] derived from a real on-disk `[IMAGE:path]` marker in a successful tool
/// output that supplied none. It fails open for a missing or non-raster path (e.g. an SVG), and the
/// marker still stands in the tool result.
async fn derive_image_payload_from_marker(output: &str) -> Option<ImagePayload> {
    crate::tools::image_payloads_from_markers(output, 1)
        .await
        .pop()
}

/// Format a tool's outcome for persistence and derive its fresh image payloads — the shared
/// "outcome → content" step of [`Agent::commit_tool_results`] and resume-completion re-execution.
///
/// `text_is_content` keeps the annotations as an appendix and its markers literal; a claim is
/// replaced by them. `format_output` (or the truncation fallback) runs first, then the outcome's
/// own payloads take precedence over one derived from an on-disk marker, and the dedup key `seen`
/// decides fresh/attached.
async fn tool_result_content(
    tools: &[Box<dyn Tool>],
    call_name: &str,
    outcome: ToolExecutionOutcome,
    seen: &mut Option<std::collections::HashSet<String>>,
    history: &[ChatMessage],
) -> (String, Vec<ImagePayload>) {
    let formatted = if outcome.preserve_text {
        outcome.output.clone()
    } else {
        match find_tool(tools, call_name) {
            Some(t) => t.format_output(&outcome.output),
            None => crate::util::truncate_tool_output(&outcome.output),
        }
    };

    // The outcome's own payloads (read, image_gen) take precedence; otherwise derive one from a
    // real on-disk marker, but only from a claim. Fails open: a non-rasterizable path yields no
    // payload.
    let mut payloads: Vec<ImagePayload> = outcome.image_payloads;
    if payloads.is_empty() && !outcome.text_is_content && outcome.success {
        payloads.extend(derive_image_payload_from_marker(&outcome.output).await);
    }
    if payloads.is_empty() {
        return (formatted, Vec::new());
    }

    let seen = seen.get_or_insert_with(|| crate::session::image_cap::sent_picture_values(history));
    let mut fresh = Vec::with_capacity(payloads.len());
    let mut annotations = Vec::with_capacity(payloads.len());
    for payload in payloads {
        if seen.insert(payload.data_uri.clone()) {
            annotations.push(payload.attached_annotation());
            fresh.push(payload);
        } else {
            annotations.push(payload.already_attached_annotation());
        }
    }
    let annotation_block = annotations.join("\n");
    let output = if outcome.text_is_content {
        format!("{formatted}\n{annotation_block}")
    } else {
        annotation_block
    };
    (output, fresh)
}

/// The single synthetic User-role message carrying a round's fresh tool images; `None` when the
/// round attached nothing.
fn injected_images_message(
    agent_id: &str,
    role: crate::Role,
    payloads: Vec<ImagePayload>,
) -> Option<ChatMessage> {
    if payloads.is_empty() {
        return None;
    }
    let mut markers = Vec::with_capacity(payloads.len());
    for payload in payloads {
        tracing::debug!(
            agent_id,
            %role,
            path = %payload.path,
            "Injecting tool image as a synthetic user message"
        );
        markers.push(format!("[IMAGE:{}]", payload.data_uri));
    }
    Some(ChatMessage::user(crate::util::injected_image_user_message(
        &markers,
    )))
}

/// A stage staffed by a custom role: the launch carrying the role's own instructions and tools, and
/// whether those tools can change the tree — which decides the stage's folder hold.
pub(crate) struct StaffedRun {
    pub launch: crate::Launch,
    pub edits_tree: bool,
}

pub(crate) enum RunAs {
    /// A branch role's launch: its record's tool subset, and no stage.
    Launch(crate::Launch),
    /// A stage staffed by a custom role: its launch and whether its tools edit the tree.
    Staffed(StaffedRun),
}

/// One-pass derivation of a role's advertised tools and their specs — the single source for
/// [`Agent::new`] and [`role_tool_specs`], so the frozen replay can never drift from the live tools
/// (KV-cache byte identity). The caller owns the run-scoped chrome tracker, released at the run's
/// end. `account` decides the gated built-ins a guest holds; `launch` is a branch role's launch
/// (its record's tool subset), `None` for built-ins.
#[must_use]
pub(crate) fn role_tools_and_specs(
    role: crate::Role,
    ws: &crate::Workspace,
    account: &AccountTools,
    chrome_sessions: std::sync::Arc<crate::tools::chrome::ChromeRunSessions>,
    launch: Option<&crate::Launch>,
) -> (Vec<Box<dyn Tool>>, Vec<crate::ToolSpec>) {
    // A custom role's set is its record's chosen subset of the admin Assistant's tools.
    let tools: Vec<Box<dyn Tool>> = if role == crate::Role::Custom {
        crate::Role::custom_role_tools(
            launch.map(|c| c.tools.as_slice()).unwrap_or_default(),
            &chrome_sessions,
        )
    } else {
        role.tools(ws, account, chrome_sessions)
    }
    .into_iter()
    .filter(|t| t.is_advertised())
    .collect();
    let tool_specs = tools.iter().map(|t| t.spec()).collect();
    (tools, tool_specs)
}

#[must_use]
pub(crate) fn role_tool_specs(
    role: crate::Role,
    ws: &crate::Workspace,
    account: &AccountTools,
) -> Vec<crate::ToolSpec> {
    role_tools_and_specs(
        role,
        ws,
        account,
        std::sync::Arc::new(crate::tools::chrome::ChromeRunSessions::default()),
        None,
    )
    .1
}

/// A role's derived chat-request params: the model and reasoning effort every call of that role
/// shares.
pub(crate) struct RoleChatParams {
    pub model: String,
    pub reasoning_effort: Option<String>,
}

/// Derive a role's chat-request params — the single source shared by [`chat_request`],
/// [`crate::pipeline::verdict::synthesis_request`] and
/// [`crate::tools::analyze::consolidate_findings`]. Consumers keep their own `max_tokens`, `tools`,
/// `provider` and `meta`, so the call sites share no KV-cache prefix.
#[must_use]
pub(crate) fn role_chat_params(role: crate::Role) -> RoleChatParams {
    RoleChatParams {
        model: crate::config::CONFIG.role_model(role),
        reasoning_effort: Some(
            crate::agent::role::role_info(&role)
                .default_reasoning_effort
                .to_string(),
        ),
    }
}

/// Build the byte-relevant chat params (model, tools, reasoning_effort, max_tokens) for a role. The
/// provider is the caller's; `meta` stays empty here and is attached by every call site that sends
/// the request — it is both the stats row and the conversation identity a provider may need on the
/// wire, and never part of the body.
#[must_use]
pub(crate) fn chat_request(
    role: crate::Role,
    tool_specs: Option<Vec<crate::ToolSpec>>,
    messages: Vec<ChatMessage>,
) -> ChatRequest {
    let RoleChatParams {
        model,
        reasoning_effort,
    } = role_chat_params(role);
    ChatRequest {
        messages,
        tools: tool_specs,
        model,
        max_tokens: Some(crate::DEFAULT_MAX_TOKENS),
        reasoning_effort,
        provider: None,
        meta: None,
    }
}

impl Agent {
    /// Create an agent (tools from [`crate::Role::tools`]) and register it with
    /// [`crate::agent::registry::AGENT_REGISTRY`]; deregistered on [`Drop`].
    ///
    /// `work` is what this invocation works for — the registry card's grouping key and label are
    /// read from it. `run` is who the run is made as beyond `role`, attached to the session so the
    /// system prompt is assembled from it. `account` gates the built-in tools a guest holds.
    #[must_use]
    #[expect(clippy::too_many_arguments)] // one positional arg per construction field; callers use literals
    pub(crate) fn new(
        agent_id: String,
        role: crate::Role,
        ws: &crate::Workspace,
        work: crate::work_unit::WorkUnit,
        user_name: String,
        channel: String,
        account: AccountTools,
        run: Option<RunAs>,
    ) -> Self {
        let (launch, stage_edits) = match run {
            Some(RunAs::Launch(launch)) => (Some(launch), None),
            Some(RunAs::Staffed(run)) => (Some(run.launch), Some(run.edits_tree)),
            None => (None, None),
        };
        let chrome_sessions = crate::tools::chrome::ChromeRunSessions::for_run(&agent_id);
        let (tools, tool_specs) = role_tools_and_specs(
            role,
            ws,
            &account,
            std::sync::Arc::clone(&chrome_sessions),
            launch.as_ref(),
        );

        let stop = Arc::new(crate::stop::Stop::default());
        let parent_key = work.parent();
        let parent_label = work.label().map(str::to_string);
        // The folder's hold: a shipped role follows its own line; a custom-role stage answers with
        // that role's own tools.
        let edits_tree = stage_edits.unwrap_or_else(|| crate::work_unit::role_edits_tree(role));
        let holds_folder =
            crate::work_unit::holds_folder_for(parent_key.as_ref(), role.as_str(), edits_tree);
        // Registration-time manual-cancel check: a sub-agent whose cancel signal already fired must
        // never run a round — even when it registers AFTER the registry's cancel sweep (the
        // late-register race).
        if let Some(
            crate::agent::registry::ParentKey::Research(run_id)
            | crate::agent::registry::ParentKey::AnalyzeRound(run_id),
        ) = &parent_key
            && crate::stop::cancelled(run_id)
        {
            stop.fire(StopReason::Cancelled);
        }
        let role_name = launch
            .as_ref()
            .filter(|launch| launch.role == crate::Role::Custom && !launch.name.is_empty())
            .map(|launch| launch.name.clone());
        let generation = crate::agent::registry::AGENT_REGISTRY.register(
            agent_id.clone(),
            role.to_string(),
            role_name,
            work.ticket_id().map(str::to_string),
            ws,
            Arc::clone(&stop),
            parent_key,
            parent_label,
            holds_folder,
        );

        // A fresh live-transcript snapshot holder for this run, so the Running Agents GUI reads the
        // in-memory conversation.
        let mut session = Session::default();
        session.attach_transcript(
            crate::session::TRANSCRIPT_REGISTRY.register(agent_id.clone(), generation),
        );
        session.launch = launch;
        session.staffs_stage = stage_edits.is_some();
        session.account = account;

        Self {
            agent_id,
            role,
            session,
            workspace: Arc::new(ws.clone()),
            tools,
            tool_specs,
            stop,
            work,
            generation,
            tool_stats: std::sync::Mutex::new(Vec::new()),
            user_name,
            channel,
            incoming_rx: None,
            note_inbox: None,
            provider: crate::providers::selection::ProviderSelection::default(),
            round_ts: None,
            first_call_notify: None,
            failure: None,
            failure_class: None,
            failure_attempts: None,
            run_failure: None,
            sleep_ended: false,
            turn_recorded: false,
            turn_state: crate::TurnState::default(),
            background_sessions: std::sync::Arc::new(
                crate::tools::shell::BackgroundSessions::default(),
            ),
            chrome_sessions,
        }
    }
}

impl Drop for Agent {
    fn drop(&mut self) {
        if self.generation > 0 {
            crate::agent::registry::AGENT_REGISTRY.deregister(&self.agent_id, self.generation);
            crate::session::TRANSCRIPT_REGISTRY.deregister(&self.agent_id, self.generation);
        }
        // Teardown kill: background shell sessions must not outlive the agent — force-kill only, no
        // grace.
        self.background_sessions.terminate_all();
    }
}

/// Why a dangling call is settled rather than re-executed, or `None` when re-running it is safe.
///
/// A retired tool name is settled under its new home. So is a call whose re-run would duplicate
/// work the product cannot take back: a dispatch (the async ones have no durable round to resume),
/// a research round (acknowledged only after its round is durable), a note (it would arrive twice),
/// a document action (the same file would be produced twice) and an automation being armed.
fn settle_instead_of_rerun(name: &str, args: &serde_json::Value) -> Option<String> {
    let replacement = match name {
        "send" => Some("agents"),
        // Page drawing moved to `read`, which has no action; every other `document` action writes.
        "document" => Some(
            if args.get("action").and_then(serde_json::Value::as_str) == Some("render") {
                "read"
            } else {
                "edit"
            },
        ),
        "add_automation" | "list_automations" | "remove_automation" => Some("automations"),
        "mahbot_config" => Some("config"),
        "mahbot_debug" => Some("debug"),
        _ => None,
    };
    if let Some(replacement) = replacement {
        return Some(format!(
            "`{name}` no longer exists — it is `{replacement}` now; this recorded call was \
             settled, not run again"
        ));
    }
    let action = args.get("action").and_then(serde_json::Value::as_str);
    match (name, action) {
        ("agents", Some("research")) => Some(
            "This research round was interrupted and settled rather than run again, so its \
             findings may never arrive; dispatch it again if it is still needed."
                .to_string(),
        ),
        ("agents", Some("dispatch")) => Some(
            "This dispatch was interrupted and settled rather than run again, so its answer may \
             never arrive; dispatch it again if it is still needed."
                .to_string(),
        ),
        ("agents", Some("message")) => Some(
            "This note was interrupted and settled rather than run again, so it may not have \
             reached its agent; send it again if it is still needed."
                .to_string(),
        ),
        ("edit", _) => Some(
            "This edit was interrupted and settled rather than run again, so the file may be \
             unchanged or already written; read it before repeating the edit."
                .to_string(),
        ),
        ("automations", Some("add")) => Some(
            "This automation was interrupted and settled rather than run again, so it may not be \
             armed; list your automations before arming it again."
                .to_string(),
        ),
        _ => None,
    }
}

/// Render a board ticket comment as a user-visible message, shared by live delivery and the resume
/// catch-up.
fn format_comment_message(user_name: &str, content: &str) -> String {
    format!("[Comment from {user_name} on ticket]: {content}")
}

/// Render a note another agent sent into this conversation, so the model reads it as what it is —
/// a note from a named agent, not a request from the user. Shared by the mid-turn drain, the
/// branch's next turn and a branch a note starts ([`crate::launch::note`]), so one note reads the
/// same wherever it lands.
pub(crate) fn format_note_message(sender: &str, content: &str) -> String {
    // The asset is a sentence, not a document: its trailing newline is the file's, not the note's.
    let frame = crate::prompt::load_prompt("agent_note.md");
    // Masked like a ticket comment's text: a note is written by another agent, and a control token
    // in it must not reach the receiving model's framing.
    let content = crate::util::control_token::neutralize(content);
    crate::prompt::substitute(
        frame.trim_end(),
        &[("{{sender}}", sender), ("{{content}}", content.as_ref())],
    )
}

/// What a run records when a workspace pause cut it short: one sentence for every record that
/// answers "why did this stop".
pub(crate) const PAUSED_REASON: &str = "the workspace was paused before this run answered";

impl Agent {
    /// Hand the tool stats to the telemetry queue, then persist the final assistant message. An
    /// empty unpersisted tail is logged: INFO after a drain cut, DEBUG after the `sleep` tool, INFO
    /// otherwise.
    pub async fn finalize_session(&mut self) -> anyhow::Result<()> {
        let stats = {
            let mut guard = self.tool_stats.lock().unwrap_poison();
            std::mem::take(&mut *guard)
        };
        if !stats.is_empty() {
            crate::telemetry::enqueue(crate::telemetry::TelemetryRecord::ToolCalls(
                crate::telemetry::ToolCallBatch {
                    source: crate::stats::CallSource::Agent,
                    agent_id: self.agent_id.clone(),
                    role: self.role.as_str().to_string(),
                    workspace: self.workspace.path.clone(),
                    recorded_at: crate::db::now(),
                    records: stats,
                },
            ));
        }

        // Cancelled (stop or shutdown): no assistant message is expected, so skip finalization.
        if self.is_cancelled() || crate::shutdown::shutdown_token().is_cancelled() {
            tracing::debug!(
                agent_id = %self.agent_id,
                role = %self.role,
                workspace = %self.workspace.name,
                ticket = self.work.ticket_id(),
                "Session finalize skipped (agent cancelled or shutdown)"
            );
            return Ok(());
        }

        match self.session.finalize(&self.agent_id).await? {
            crate::session::SessionFlush::Flushed => {}
            crate::session::SessionFlush::NoUnpersistedTail => {
                if crate::shutdown::is_draining() {
                    // Drain cut the turn right after the last commit: expected and lossless.
                    tracing::info!(
                        agent_id = %self.agent_id,
                        role = %self.role,
                        workspace = %self.workspace.name,
                        ticket = self.work.ticket_id(),
                        "Session finalize no-op: turn cut by graceful drain — \
                         committed frames are durable; resumes at boot or on the next user message"
                    );
                } else if self.sleep_ended {
                    // Sleep tool: results are durable and the Assistant is intentionally silent —
                    // normal.
                    tracing::debug!(
                        agent_id = %self.agent_id,
                        role = %self.role,
                        workspace = %self.workspace.name,
                        ticket = self.work.ticket_id(),
                        "Session finalize no-op: turn ended via sleep — waiting for new input"
                    );
                } else {
                    // Genuine anomaly: no persisted output outside a drain. Keep the byte-identical
                    // message so external correlation keeps working.
                    tracing::info!(
                        agent_id = %self.agent_id,
                        role = %self.role,
                        workspace = %self.workspace.name,
                        ticket = self.work.ticket_id(),
                        "finalize called but no new assistant message in history"
                    );
                }
            }
        }
        // A turn whose first model call ran before the session had a `session_metadata` row
        // recorded no provider; `finalize` has just created it, so the choice lands now.
        self.persist_provider().await;
        Ok(())
    }

    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.stop.is_fired(StopReason::Cancelled)
    }

    /// The run was cut short rather than failing: a cancellation, a shutdown or a drain, or a
    /// cooperative workspace-pause freeze. Never reported as a failure.
    #[must_use]
    pub fn cut_short(&self) -> bool {
        self.stop().is_some_and(StopReason::is_aborting)
    }

    /// The run's stop reason, read from [`crate::stop::Stop`] — the one precedence order, with the
    /// pause read from its immutable record and the drain and shutdown checked first.
    #[must_use]
    pub(crate) fn stop(&self) -> Option<StopReason> {
        self.stop.reason()
    }

    /// IMMUTABLE bail-time record of a cooperative workspace-pause freeze: set once at the
    /// LLM-round boundary and never cleared, so a finalizer can tell a frozen run from a failure.
    #[must_use]
    pub(crate) fn is_paused_frozen(&self) -> bool {
        self.stop.is_fired(StopReason::Paused)
    }

    /// Failure reason, read from [`Self::stop`] so it can never disagree with the classifier.
    #[must_use]
    pub(crate) fn failure_reason(&self, fallback: &str) -> String {
        match self.stop() {
            Some(StopReason::Shutdown | StopReason::Drain) => "service shutting down".to_string(),
            Some(StopReason::Cancelled) => "agent cancelled".to_string(),
            Some(StopReason::Paused) => PAUSED_REASON.to_string(),
            Some(StopReason::Interrupted) | None => {
                self.failure.clone().unwrap_or_else(|| fallback.to_string())
            }
        }
    }

    /// Whether the last run failed technically — the gate for the destructive reset path.
    #[must_use]
    pub(crate) fn failed_technically(&self) -> bool {
        matches!(self.run_failure, Some(crate::RunFailure::Technical))
    }

    /// The shutdown/drain bail guard: the session is durable, so a cut round resumes when
    /// re-driven.
    fn bail_on_shutdown() -> anyhow::Result<()> {
        if crate::shutdown::aborting() {
            anyhow::bail!(
                "Agent round cut short by shutdown/drain — session is durable; resumes when re-driven"
            );
        }
        Ok(())
    }

    fn log_drain_cut(tool: &str) {
        tracing::info!(tool = %tool, "Drain-cut during resume-completion — leaving calls dangling");
    }

    /// Show `label` on the agent's card while an observational LLM call runs — those register no
    /// non-agent row.
    fn activity_guard(&self, label: &'static str) -> crate::agent::registry::ActivityGuard {
        crate::agent::registry::AGENT_REGISTRY.activity_started(
            &self.agent_id,
            self.generation,
            label,
        )
    }

    /// Run a complete agent turn: session init, the work loop under shutdown cancellation,
    /// finalize. `messages` arrives in arrival order; each is its own user message, while the
    /// per-turn blocks ride the first one only.
    pub async fn work(&mut self, messages: &[&str], resume: bool) -> anyhow::Result<String> {
        let span = tracing::info_span!(
            "agent",
            agent_id = %self.agent_id,
            role = %self.role,
            workspace = %self.workspace.name,
            ticket = self.work.ticket_id()
        );
        self.run_turn(messages, resume).instrument(span).await
    }

    async fn run_turn(&mut self, messages: &[&str], resume: bool) -> anyhow::Result<String> {
        // The freeze, read live at the one point every run it stops passes: a pause that landed
        // after this run was decided stops it here, before the work starts. The pause is wider than
        // the folder's hold — it stops every round on a ticket, the reading analysis and
        // verification stages included, while a discovery pass, a research round and a research
        // run's analysts run on.
        //
        // A pause that cannot be read is no pause at all: nothing would lift it, so it is the fault
        // it is.
        if crate::work_unit::stops_on_pause(self.work.parent().as_ref(), self.role.as_str()) {
            match crate::workspace::paused_now(&self.workspace.name).await {
                Ok(false) => {}
                Ok(true) => {
                    // The immutable record, so every finalizer classifies this as obeying the
                    // pause.
                    self.stop.obey_pause();
                    return Err(anyhow::Error::new(crate::launch::WorkspacePaused {
                        workspace: self.workspace.name.clone(),
                    }));
                }
                Err(e) => {
                    return Err(e.context("could not read the workspace's pause before the run"));
                }
            }
        }
        // Whether the turn's message lands decides whether it may advance a personal folder's
        // change baseline.
        self.turn_recorded = false;
        // Load the session WITHOUT the turn message: completion below must settle dangling calls
        // BEFORE the new message lands.
        self.session.init(&self.agent_id).await?;

        // The provider this conversation holds: the one stored with the session, kept while it
        // serves the model and its outage is young, re-selected otherwise.
        self.adopt_session_provider().await;

        // Re-engaging (any job kind): clear a stale sleep-ended flag BEFORE this turn, so a crash
        // mid-round is still recovered by the dead-session poller.
        if self.role.is_long_lived_chat()
            && crate::session::store()
                .get_sleep_ended(&self.agent_id)
                .await
            && let Err(e) = crate::session::store()
                .set_sleep_ended(&self.agent_id, false)
                .await
        {
            tracing::warn!(
                agent_id = %self.agent_id,
                error = %e,
                "Failed to clear sleep-ended flag"
            );
        }

        // A branch launch also clears the persisted deliberate-stop mark, fail-soft like the sleep
        // mark.
        if self.session.launch.is_some()
            && crate::session::store()
                .get_launch_stopped(&self.agent_id)
                .await
            && let Err(e) = crate::session::store()
                .set_launch_stopped(&self.agent_id, false)
                .await
        {
            tracing::warn!(
                agent_id = %self.agent_id,
                error = %e,
                "Failed to clear launch-stopped flag"
            );
        }

        // Universal resume-completion: settle the last tool-call frame's result-less calls BEFORE
        // any LLM call, ungated — drain mid-call, hard crash and stage re-drive all converge here.
        self.turn_state.settled_tool_results = if crate::shutdown::aborting() {
            false
        } else {
            self.complete_pending_tool_calls().await?
        };

        // The index the turn's messages start at: a compaction below must keep every one of them.
        let turn_start = self.session.history().len();
        if messages.iter().any(|msg| !msg.is_empty()) {
            self.session
                .append_turn_messages(
                    &self.agent_id,
                    messages,
                    &self.workspace,
                    &self.role,
                    &self.work,
                    &self.channel,
                    &self.user_name,
                    self.round_ts.as_deref(),
                )
                .await?;
            self.turn_recorded = true;
        }

        // Pre-maybe_summarize drain check: a dispatch starting during the drain must not
        // destructively compact an over-threshold session.
        Self::bail_on_shutdown()?;
        // Pre-maybe_summarize cancel check: an agent stopped before its first model call must not
        // spend a summarization call on itself.
        if self.is_cancelled() {
            anyhow::bail!("Agent cancelled");
        }

        self.inject_outstanding_comments(resume, messages).await;

        // Mandatory: destructive over-threshold compaction is SKIPPED on resumed turns AND on turns
        // that just settled dangling results — the pre-crash trail must survive (do NOT infer
        // resume from an empty message), and compacting right after settling would drop the settled
        // result.
        if !resume && !self.turn_state.settled_tool_results {
            self.maybe_summarize(turn_start).await;
        }

        let shutdown = crate::shutdown::shutdown_token();
        let response_result = tokio::select! {
            () = shutdown.cancelled() => {
                Err(anyhow::anyhow!("Shutting down"))
            }
            result = self.llm_loop() => result,
        };

        // Always finalize, even on global shutdown: persist progress.
        if let Err(e) = self.finalize_session().await {
            tracing::error!(error = %e, "Session finalize failed");
        }

        let response = response_result?;
        Ok(response)
    }

    /// Universal resume-completion: settle the last tool-call frame's result-less calls BEFORE any
    /// LLM call, on every role/path. Durable sync rounds owned by this session pin are
    /// slot-resumed, everything else re-executed; only rounds the frame itself dispatched are
    /// bindable. Settlement and terminalization commit in ONE transaction, so a crash rolls back
    /// both and the next cycle re-settles idempotently.
    ///
    /// Intentionally ungated: drain mid-call, hard crash and stage re-drive all converge here.
    /// Completed calls are never re-run. Returns `true` when anything settled — the gate both
    /// summarization checks skip a resume-like turn from.
    #[expect(clippy::too_many_lines)] // deliberate: one cohesive resume+settle path
    fn complete_pending_tool_calls(&mut self) -> CompletePendingToolCallsFuture<'_> {
        Box::pin(async move {
            let Some(frame) = self.session.pending_tool_frame() else {
                return Ok(false);
            };
            let calls = frame.calls;
            tracing::info!(
                agent_id = %self.agent_id,
                role = %self.role,
                count = calls.len(),
                "Completing pending tool calls before the LLM call"
            );

            let conn = &crate::session::store().conn;
            // Launched jobs, fetched ONCE (newest-first) and CONSUMED per call, so two same-kind
            // calls bind DISTINCT jobs; each call takes the OLDEST remaining one.
            let pool = crate::jobs::find_owned_launched_jobs(conn, &self.agent_id).await?;
            // Bind only rounds THIS frame dispatched: the frame row precedes its calls, so its own
            // rounds are strictly newer, while a leftover from an earlier frame is older. The split
            // is frame OWNERSHIP.
            let (pre_frame, mut owned) = match crate::session::store()
                .last_assistant_created_at(&self.agent_id)
                .await?
                .and_then(|frame| crate::db::parse_utc_timestamp(&frame).ok())
            {
                Some(frame) => pool.into_iter().partition(|j| {
                    crate::db::parse_utc_timestamp(&j.created_at).is_ok_and(|c| c < frame)
                }),
                // No frame row to anchor against: NOTHING is bindable, so every call is re-run.
                None => (pool, Vec::new()),
            };
            if !pre_frame.is_empty() {
                tracing::info!(
                    agent_id = %self.agent_id,
                    count = pre_frame.len(),
                    "Abandoning launched rounds this frame did not dispatch"
                );
            }

            let mut pairs: Vec<(String, String)> = Vec::with_capacity(calls.len());
            let mut follow_up: Vec<ChatMessage> = Vec::new();
            let mut terminalize: Vec<String> = Vec::new();
            // Fresh images of the resumed round, injected as ONE message after the loop.
            let mut fresh_images: Vec<ImagePayload> = Vec::new();
            let mut seen_data_uris: Option<std::collections::HashSet<String>> = None;

            for call in calls {
                // Durable-resume attempt: the JOBS ROW is the source of truth. A terminal job
                // yields content, a DrainCut stops the completion, a gone job surfaces a short
                // note.
                let mut resumed_content: Option<String> = None;
                if let Some(core) =
                    crate::tools::SyncDurableCore::from_call(&call.name, &call.arguments)
                    && let Some(pos) = owned.iter().rposition(|j| j.kind == core.kind_str())
                {
                    // `rposition`, not `position`: the FIRST call must bind the OLDEST matching
                    // job.
                    let job = owned.swap_remove(pos);
                    let outcome = core.resume_sync_core(&self.workspace, &job.id, true).await;
                    match outcome {
                        Ok(crate::jobs::SyncResumeOutcome::Terminal(_, _, res)) => {
                            terminalize.push(job.id);
                            resumed_content = Some(match res {
                                Ok(text) => text,
                                Err(e) => e.to_string(),
                            });
                        }
                        Ok(crate::jobs::SyncResumeOutcome::DrainCut) => {
                            Self::log_drain_cut(&call.name);
                            return Ok(false);
                        }
                        Ok(crate::jobs::SyncResumeOutcome::Gone) => {
                            // Explicitly abandoned (session /clear, workspace deletion): the row is
                            // gone, so do NOT push onto `terminalize`.
                            tracing::info!(
                                job = %job.id,
                                "Job row gone (explicitly abandoned) — surfacing note instead of re-executing"
                            );
                            resumed_content = Some(
                                "The durable job behind this call was explicitly abandoned — \
                                 no result is available. Re-issue the call if the work is still needed."
                                    .to_string(),
                            );
                        }
                        Err(e) => {
                            // An INFRA failure must fail the round rather than spawn a duplicate
                            // fresh job.
                            tracing::error!(
                                job = %job.id,
                                error = %e,
                                "Resume-core infra failure — failing the round"
                            );
                            return Err(e).context("resume-core infra failure");
                        }
                    }
                } else if call.name == "analyze" {
                    // A recorded `analyze` call is acknowledged only after its round is durable, so
                    // a call left dangling was never acknowledged: it is settled with a note and
                    // never dispatched again.
                    let cancel = crate::tools::analyze::is_cancel_call(&call.arguments);
                    resumed_content = Some(if cancel {
                        "This analyze cancel was interrupted before it ran — the round it named \
                         was not cancelled, and its analysis still arrives as an \
                         <analyze-tool-result> message."
                            .to_string()
                    } else {
                        "This analyze call was interrupted before it was acknowledged — no second \
                         round was dispatched for it. Any analysis it did dispatch arrives as an \
                         <analyze-tool-result> message."
                            .to_string()
                    });
                }

                let formatted = if let Some(content) = resumed_content {
                    find_tool(&self.tools, &call.name)
                        .map(|t| t.format_output(&content))
                        .unwrap_or(content)
                } else if call.name == "sleep"
                    && let Some(reason) =
                        sleep_rejection_reason(frame.has_text, frame.call_count > 1)
                {
                    // Sleep-delivery guard on the resume path: re-executing the sleep would settle
                    // a "Zzz..." result over text the user never saw.
                    tracing::warn!(
                        agent_id = %self.agent_id,
                        tool = %call.name,
                        reason,
                        "Sleep call rejected during resume-completion"
                    );
                    self.push_tool_call_record(
                        call.name.clone(),
                        &call.arguments,
                        0,
                        false,
                        Some(reason.to_string()),
                    );
                    Self::failure_outcome(&call.name, &call.arguments, reason)
                        .0
                        .output
                } else if let Some(reason) = settle_instead_of_rerun(&call.name, &call.arguments) {
                    // A call that must never run twice is settled, never re-executed: nothing is
                    // dispatched twice and no document is produced twice.
                    self.push_tool_call_record(
                        call.name.clone(),
                        &call.arguments,
                        0,
                        false,
                        Some(reason.clone()),
                    );
                    reason
                } else {
                    let outcome = self
                        .in_tool_context(async {
                            self.execute_tool(&call.name, call.arguments.clone()).await
                        })
                        .await;
                    if outcome.suspended {
                        Self::log_drain_cut(&call.name);
                        return Ok(false);
                    }
                    let (formatted, fresh_payloads) = tool_result_content(
                        &self.tools,
                        &call.name,
                        outcome,
                        &mut seen_data_uris,
                        self.session.history(),
                    )
                    .await;
                    fresh_images.extend(fresh_payloads);
                    formatted
                };
                pairs.push((call.id, formatted));
            }

            if let Some(message) = injected_images_message(&self.agent_id, self.role, fresh_images)
            {
                follow_up.push(message);
            }

            // Settle + terminalize + abandon in ONE transaction: a crash rolls back BOTH, so the
            // next cycle re-settles idempotently.
            if !pairs.is_empty() || !follow_up.is_empty() {
                let tx = conn
                    .begin_tx()
                    .await
                    .context("begin settle+terminalize tx")?;
                let settled = crate::session::store()
                    .settle_tool_results_tx(&tx, &self.agent_id, &pairs, &follow_up)
                    .await
                    .context("settle resumed results")?;
                for id in terminalize {
                    tx.execute(
                        "DELETE FROM jobs WHERE id = ?1",
                        crate::db::params![id.as_str()],
                    )
                    .await
                    .with_context(|| format!("terminalize job {id}"))?;
                }
                // Everything this frame cannot own is abandoned with the settle. Repeating a
                // cut-mid-flight call is the accepted cost; a crossed report is not.
                for job in pre_frame.iter().chain(owned.iter()) {
                    tx.execute(
                        "DELETE FROM jobs WHERE id = ?1",
                        crate::db::params![job.id.as_str()],
                    )
                    .await
                    .with_context(|| format!("abandon job {}", job.id))?;
                }
                tx.commit().await.context("commit settle+terminalize tx")?;
                self.session
                    .mirror_settled(settled)
                    .context("mirror settled results")?;
            }
            Ok(!pairs.is_empty() || !follow_up.is_empty())
        })
    }

    async fn llm_loop(&mut self) -> anyhow::Result<String> {
        let mut tool_rounds = 0usize;
        loop {
            if self.is_cancelled() {
                anyhow::bail!("Agent cancelled");
            }
            // Cooperative workspace-pause (strict freeze): the round ends here, no new LLM call
            // starts. The pause does NOT fire the cancel token, so an in-flight round completes and
            // commits first.
            if self.stop.pause_requested() {
                self.stop.obey_pause();
                return Err(anyhow::Error::new(crate::launch::WorkspacePaused {
                    workspace: self.workspace.name.clone(),
                }));
            }
            // Shutdown/drain: checked at round top, after the previous group's commit, so the
            // current group completes and no new LLM call starts.
            Self::bail_on_shutdown()?;
            // Urgent-message interrupt: not a cancellation — the turn ends here, every result
            // already committed, with the phrase as its only session entry. Checked after
            // shutdown/drain (their priority is unchanged) and before another model call.
            if self.stop.is_fired(StopReason::Interrupted) {
                return Ok(self.end_interrupted_turn());
            }
            if tool_rounds >= MAX_TOOL_ROUNDS {
                anyhow::bail!(
                    "Agent exceeded maximum of {MAX_TOOL_ROUNDS} tool rounds \
                         — model may be stuck in a tool-calling loop"
                );
            }

            // Messages arrive as user messages with a descriptive prefix, so the model understands
            // their source.
            self.drain_incoming_messages().await;

            // Leader-stagger signal: fired after the FIRST LLM call completes, success or failure —
            // fail-open; Notify's stored permit covers a fire-before-wait race. Raced against the
            // urgent interrupt: cutting a request means dropping it.
            let interrupt = self.stop.interrupt_token();
            let llm_result = tokio::select! {
                biased;
                () = interrupt.cancelled() => return Ok(self.end_interrupted_turn()),
                result = self.llm_call() => result,
            };
            if tool_rounds == 0
                && let Some(notify) = &self.first_call_notify
            {
                notify.notify_one();
            }

            // The downcast is taken into a local first — `anyhow::Chain` is not `Send` and must not
            // be held across the await.
            let retry_exhaustion = llm_result.as_ref().err().and_then(|e| {
                e.chain()
                    .find_map(|cause| cause.downcast_ref::<crate::retry::RetryExhausted>())
            });
            // History repairs for a refusal class: an input-image rejection strips the image from
            // the most recent user message, a content refusal neutralizes leaked control tokens.
            // Each reports `false` when nothing changed, so a no-op cannot skip `tool_rounds += 1`.
            if let Some(exhausted) = retry_exhaustion
                && (self.strip_rejected_input_image(exhausted).await
                    || self.neutralize_leaked_control_tokens(exhausted).await)
            {
                continue;
            }

            let PreparedAssistantTurn {
                display_text,
                tool_calls,
                history_content,
                raw_text,
            } = prepare_assistant_turn(
                llm_result.with_context(|| llm_step_failure_context(&self.session, tool_rounds))?,
            );

            if tool_calls.is_empty() {
                self.session.push_assistant(history_content);
                return Ok(display_text);
            }

            // EMISSION-TIME DURABILITY: the assistant frame and its tool calls are committed BEFORE
            // the calls execute — a crash or drain mid-execution leaves them recorded with results
            // absent.
            self.session
                .persist_messages(
                    &self.agent_id,
                    &[ChatMessage::assistant(history_content.clone())],
                )
                .await?; // Sleep-delivery guard: a sleep call in a round with
            // accompanying raw text or bundled with other tool calls is rejected (see
            // `execute_tool_round`) instead of silently swallowing the text or ending the run.
            let has_sleep = tool_calls.iter().any(|c| c.name == "sleep");
            let sleep_rejection = has_sleep
                .then(|| sleep_rejection_reason(!raw_text.trim().is_empty(), tool_calls.len() > 1))
                .flatten();
            let all_outcomes = self.execute_tool_round(&tool_calls, sleep_rejection).await;

            // A call the interrupt cut (`None`) is settled with the fixed synthetic result, in its
            // own place, so every call ends with a result contiguous with it.
            let cut = all_outcomes.iter().any(Option::is_none);
            let all_outcomes: Vec<ToolExecutionOutcome> = all_outcomes
                .into_iter()
                .map(|outcome| outcome.unwrap_or_else(interrupted_outcome))
                .collect();

            let sleep_ended = all_outcomes.iter().any(|o| o.success && o.ends_turn);

            self.commit_tool_results(&tool_calls, all_outcomes).await?;

            // Sleep stop: a successful `sleep` ends the run gracefully AFTER this round — every
            // result above is committed.
            if sleep_ended {
                self.sleep_ended = true;
                if let Err(e) = crate::session::store()
                    .set_sleep_ended(&self.agent_id, true)
                    .await
                {
                    tracing::warn!(
                        agent_id = %self.agent_id,
                        error = %e,
                        "Failed to persist sleep-ended flag — a stale tool-tail session may be re-recovered (accepted)"
                    );
                }
                return Ok(String::new());
            }

            // The cut round's results are committed, so the interruption ends the turn here instead
            // of another round.
            if cut || self.stop.is_fired(StopReason::Interrupted) {
                return Ok(self.end_interrupted_turn());
            }

            tool_rounds += 1;
        }
    }

    /// End this turn on an urgent-message interrupt: record the phrase as the session entry and
    /// hand back an empty reply. [`TurnState::interrupted`] keeps the router from delivering
    /// anything, and the interrupted answer is abandoned.
    fn end_interrupted_turn(&mut self) -> String {
        self.session
            .push_assistant(URGENT_INTERRUPT_ENTRY.to_string());
        self.turn_state.interrupted = true;
        String::new()
    }

    /// Execute a batch of tool calls respecting side-effect ordering: consecutive read-only calls
    /// run in parallel, a side-effecting call runs alone. Outcomes stay one-to-one with
    /// `tool_calls`; `None` is a call the urgent interrupt cut.
    async fn execute_tool_group(
        &self,
        tool_calls: &[ToolCall],
    ) -> Vec<Option<ToolExecutionOutcome>> {
        let side_flags: Vec<bool> = tool_calls
            .iter()
            .map(|call| {
                find_tool(&self.tools, &call.name)
                    .is_none_or(|tool| tool.side_effects(&call.arguments))
            })
            .collect();

        let mut outcomes: Vec<Option<ToolExecutionOutcome>> = Vec::with_capacity(tool_calls.len());
        let mut i = 0usize;

        self.in_tool_context(async {
            while i < tool_calls.len() {
                if side_flags[i] {
                    let outcome = self
                        .race_interrupt(
                            self.execute_tool(&tool_calls[i].name, tool_calls[i].arguments.clone()),
                        )
                        .await;
                    outcomes.push(outcome);
                    i += 1;
                } else {
                    let group_start = i;
                    while i < tool_calls.len() && !side_flags[i] {
                        i += 1;
                    }
                    let group_calls = &tool_calls[group_start..i];

                    // The whole group runs in parallel, each call raced on its own, so a returned
                    // call keeps its real result while cut siblings settle as interrupted.
                    let group_outcomes: Vec<_> =
                        futures_util::future::join_all(group_calls.iter().map(|call| {
                            self.race_interrupt(
                                self.execute_tool(&call.name, call.arguments.clone()),
                            )
                        }))
                        .await;

                    outcomes.extend(group_outcomes);
                }
            }
        })
        .await;

        outcomes
    }

    /// Run one tool call against the urgent interrupt: `None` when the cut came first, which drops
    /// the call and its whole process tree. Biased on the call, so one completing in the same
    /// instant keeps its result.
    async fn race_interrupt<F>(&self, call: F) -> Option<ToolExecutionOutcome>
    where
        F: std::future::Future<Output = ToolExecutionOutcome>,
    {
        if self.stop.is_fired(StopReason::Interrupted) {
            return None;
        }
        let interrupt = self.stop.interrupt_token();
        tokio::select! {
            biased;
            outcome = call => Some(outcome),
            () = interrupt.cancelled() => None,
        }
    }

    /// Execute one tool round under the sleep-delivery guard: with a rejection active, every
    /// `sleep` call is intercepted BEFORE execution and settled as a synthetic failure at its own
    /// position.
    async fn execute_tool_round(
        &self,
        tool_calls: &[ToolCall],
        sleep_rejection: Option<&'static str>,
    ) -> Vec<Option<ToolExecutionOutcome>> {
        let Some(reason) = sleep_rejection else {
            return self.execute_tool_group(tool_calls).await;
        };

        let rejected = tool_calls.iter().filter(|c| c.name == "sleep").count();
        tracing::info!(
            agent_id = %self.agent_id,
            role = %self.role,
            rejected,
            reason,
            "Sleep call rejected — must run alone in a text-free round"
        );

        let sibling_calls: Vec<ToolCall> = tool_calls
            .iter()
            .filter(|c| c.name != "sleep")
            .cloned()
            .collect();
        let mut sibling_outcomes = self.execute_tool_group(&sibling_calls).await.into_iter();

        let mut outcomes: Vec<Option<ToolExecutionOutcome>> = Vec::with_capacity(tool_calls.len());
        for call in tool_calls {
            if call.name == "sleep" {
                self.push_tool_call_record(
                    call.name.clone(),
                    &call.arguments,
                    0,
                    false,
                    Some(reason.to_string()),
                );
                outcomes.push(Some(
                    Self::failure_outcome(&call.name, &call.arguments, reason).0,
                ));
            } else {
                outcomes.push(
                    sibling_outcomes
                        .next()
                        .expect("non-sleep outcomes align one-to-one"),
                );
            }
        }
        outcomes
    }

    /// Run `fut` under this agent's `CURRENT_TOOL_*` task-locals, scoped once per tool batch so
    /// concurrent read-only tools never interleave their user context.
    async fn in_tool_context<T>(&self, fut: impl std::future::Future<Output = T>) -> T {
        let user_name = self.user_name.clone();
        let channel = self.channel.clone();
        let parent_key = self.work.parent();
        let parent_label = self.work.label().map(str::to_string);
        let background_sessions = Some(self.background_sessions.clone());
        let agent_id = Some(self.agent_id.clone());
        let agent_tracking = Some(crate::agent::registry::AgentTracking {
            role: self.role.as_str().to_string(),
            ticket: self
                .work
                .ticket_id()
                .map(str::to_string)
                .unwrap_or_default(),
        });
        let launch = self.session.launch.clone();
        CURRENT_TOOL_USER_NAME
            .scope(user_name, async {
                CURRENT_TOOL_CHANNEL
                    .scope(channel, async {
                        CURRENT_TOOL_PARENT_KEY
                            .scope(parent_key, async {
                                CURRENT_TOOL_PARENT_LABEL
                                    .scope(parent_label, async {
                                        CURRENT_TOOL_BACKGROUND_SESSIONS
                                            .scope(background_sessions, async {
                                                CURRENT_TOOL_AGENT_ID
                                                    .scope(agent_id, async {
                                                        CURRENT_TOOL_AGENT_TRACKING
                                                            .scope(agent_tracking, async {
                                                                CURRENT_TOOL_CUSTOM_LAUNCH
                                                                    .scope(launch, fut)
                                                                    .await
                                                            })
                                                            .await
                                                    })
                                                    .await
                                            })
                                            .await
                                    })
                                    .await
                            })
                            .await
                    })
                    .await
            })
            .await
    }

    /// Construct a failure outcome tuple for an error reason.
    ///
    /// The reason is used verbatim in the feedback text and returned as the recorded error.
    #[must_use]
    fn failure_outcome(
        call_name: &str,
        call_arguments: &serde_json::Value,
        reason: &str,
    ) -> (ToolExecutionOutcome, String) {
        (
            ToolExecutionOutcome {
                output: format_tool_failure_feedback(call_name, call_arguments, reason),
                success: false,
                image_payloads: Vec::new(),
                text_is_content: false,
                preserve_text: false,
                suspended: false,
                ends_turn: false,
            },
            reason.to_string(),
        )
    }

    /// Record one tool invocation into the in-memory stats (sent to telemetry at finalization);
    /// arguments go through [`crate::stats::recorded_arguments`], with the tool's own answer for a
    /// call that carries a credential first.
    fn push_tool_call_record(
        &self,
        tool_name: String,
        arguments: &serde_json::Value,
        duration_ms: i64,
        success: bool,
        error_message: Option<String>,
    ) {
        let recorded = crate::tools::find_tool(&self.tools, &tool_name)
            .and_then(|tool| tool.recorded_arguments(arguments));
        let arguments = crate::stats::recorded_arguments(recorded.as_ref().unwrap_or(arguments));
        let mut guard = self.tool_stats.lock().unwrap_poison();
        guard.push(crate::ToolCallRecord {
            tool_name,
            arguments,
            duration_ms,
            success,
            error_message,
        });
    }

    #[expect(clippy::too_many_lines)]
    async fn execute_tool(
        &self,
        call_name: &str,
        call_arguments: serde_json::Value,
    ) -> ToolExecutionOutcome {
        // Pre-flight cancellation check: a side-effecting tool must not run after a Stop.
        if self.is_cancelled() {
            let reason = "Agent cancelled — tool execution skipped";
            tracing::debug!(
                tool = %call_name,
                "Agent cancelled — skipping tool execution"
            );
            return Self::failure_outcome(call_name, &call_arguments, reason).0;
        }

        let start = Instant::now();
        let (tool_name, tool_arguments) = normalize_tool_call(call_name, call_arguments);
        if tool_name != call_name {
            tracing::debug!(
                original = %call_name,
                normalized = %tool_name,
                "Repaired tool call name"
            );
        }

        let (outcome, error_reason) = match find_tool(&self.tools, &tool_name) {
            None => {
                let reason = format!("Unknown tool: {tool_name}");
                let duration = start.elapsed();
                tracing::debug!(
                    tool = %tool_name,
                    duration_ms = duration.as_millis(),
                    success = false,
                    "Unknown tool call"
                );
                Self::failure_outcome(&tool_name, &tool_arguments, &reason)
            }
            Some(tool) => {
                let exec_result = tool
                    .execute_with_payloads(&self.workspace, tool_arguments.clone())
                    .await;
                let duration = start.elapsed();
                match exec_result {
                    Ok(result) => {
                        let output_text = if result.text.is_empty() {
                            String::from("(no output)")
                        } else {
                            result.text
                        };
                        tracing::debug!(
                            tool = %tool_name,
                            duration_ms = duration.as_millis(),
                            "Tool execution completed"
                        );
                        (
                            ToolExecutionOutcome {
                                output: output_text,
                                success: true,
                                image_payloads: result.image_payloads,
                                text_is_content: result.text_is_content,
                                preserve_text: result.preserve_text,
                                suspended: false,
                                ends_turn: tool.ends_turn_on_success(),
                            },
                            String::new(),
                        )
                    }
                    Err(e) => {
                        // Drain-cut suspension: the tool's durable work was deliberately left
                        // launched for deterministic resume. `suspended` makes the result commit
                        // SKIP it.
                        if e.downcast_ref::<crate::tools::CallSuspended>().is_some() {
                            tracing::debug!(
                                tool = %tool_name,
                                duration_ms = duration.as_millis(),
                                success = false,
                                suspended = true,
                                "Tool execution drain-cut — durable work left launched"
                            );
                            (
                                ToolExecutionOutcome {
                                    output: String::new(),
                                    success: false,
                                    image_payloads: Vec::new(),
                                    text_is_content: false,
                                    preserve_text: false,
                                    suspended: true,
                                    ends_turn: false,
                                },
                                String::new(),
                            )
                        } else {
                            let (outcome, error_reason) = Self::failure_outcome(
                                &tool_name,
                                &tool_arguments,
                                &crate::tools::tool_failure_reason(&tool_name, &e.to_string()),
                            );
                            tracing::debug!(
                                tool = %tool_name,
                                duration_ms = duration.as_millis(),
                                success = false,
                                "Tool execution error: {error_reason}"
                            );
                            (outcome, error_reason)
                        }
                    }
                }
            }
        };

        let elapsed_ms = start.elapsed().as_millis();
        let duration_ms = i64::try_from(elapsed_ms).unwrap_or(0);
        self.push_tool_call_record(
            tool_name,
            &tool_arguments,
            duration_ms,
            outcome.success,
            (!error_reason.is_empty()).then_some(error_reason),
        );
        outcome
    }

    async fn llm_call(&mut self) -> anyhow::Result<ChatResponse> {
        let messages = self.session.history().to_vec();
        let request = self.build_chat_request(messages.clone(), "agent");

        let policy = crate::retry::RetryPolicy::current();
        let result = crate::retry::agent_chat(request, &mut self.provider, &policy).await;
        // Recorded before the error path can return: a run that moved off a dead provider ends on
        // the new one.
        self.persist_provider().await;
        let response = result.with_context(|| format!("LLM call {RETRY_EXHAUSTION_MARKER}"))?;

        // Reasoning-only stop: recovered here, before any promotion, persistence or display.
        let recovered = self
            .recover_if_reasoning_only_stop(messages, response, Self::AGENT_REASONING_RECOVERY)
            .await;
        self.persist_provider().await;
        let response = recovered?;

        // Only a response actually returned to the loop updates the session length: failures
        // propagate above.
        self.record_session_usage(&response).await;
        Ok(response)
    }

    /// Apply a history repair through the session store, one row at a time: `true` when at least
    /// one row's content actually changed.
    ///
    /// The no-loop guard lives here: the caller `continue`s only on `true`, and `continue` skips
    /// `tool_rounds += 1`, so a repair that changes nothing must report `false` or the loop spins
    /// unbounded.
    async fn rewrite_history_rows(&mut self, rewrites: Vec<(usize, String)>, what: &str) -> bool {
        let mut rewritten = 0usize;
        for (index, content) in rewrites {
            if self.session.history()[index].content == content {
                tracing::debug!(
                    agent_id = %self.agent_id,
                    role = %self.role,
                    index,
                    what,
                    "History repair produced no change — treating as a no-op"
                );
                continue;
            }
            match self
                .session
                .rewrite_message(&self.agent_id, index, content)
                .await
            {
                Ok(crate::session::RewriteOutcome::Rewritten) => rewritten += 1,
                Ok(crate::session::RewriteOutcome::UnpersistedTailNoop) => {
                    tracing::debug!(
                        agent_id = %self.agent_id,
                        role = %self.role,
                        index,
                        what,
                        "Repair target is in the unpersisted tail — conservative no-op"
                    );
                }
                Err(e) => {
                    tracing::error!(
                        agent_id = %self.agent_id,
                        role = %self.role,
                        index,
                        what,
                        error = %e,
                        "Failed to persist a history repair — keeping the original error path"
                    );
                }
            }
        }
        if rewritten == 0 {
            return false;
        }
        tracing::info!(
            agent_id = %self.agent_id,
            role = %self.role,
            what,
            count = rewritten,
            "Repaired the session history — continuing the normal loop"
        );
        true
    }

    /// Detect a provider input-image content-inspection rejection and durably strip the image from
    /// the most recent user message, then let the normal loop continue. The stripped leader's next
    /// request diverges from its followers' byte-stable prefix — fail-open, and moot for direct
    /// chat. The retried call re-runs the tool-round-0 `notify_one`, but the stagger's single
    /// waiter has consumed it: the extra permit is dropped, no follower released twice.
    async fn strip_rejected_input_image(
        &mut self,
        exhausted: &crate::retry::RetryExhausted,
    ) -> bool {
        let Some(index) = crate::session::image_strip::detect_input_image_rejection(
            exhausted,
            self.session.history(),
        ) else {
            return false;
        };
        let reason = crate::session::image_strip::extract_provider_reason(exhausted);
        let stripped = crate::session::image_strip::strip_image_markers(
            &self.session.history()[index].content,
            reason.as_deref(),
        );
        self.rewrite_history_rows(vec![(index, stripped)], "input image strip")
            .await
    }

    /// Neutralize every leaked model control token in the history after a provider refusal of the
    /// request's content.
    async fn neutralize_leaked_control_tokens(
        &mut self,
        exhausted: &crate::retry::RetryExhausted,
    ) -> bool {
        let rewrites = crate::session::control_token_strip::leaked_token_rewrites(
            exhausted,
            self.session.history(),
        );
        if rewrites.is_empty() {
            return false;
        }
        self.rewrite_history_rows(rewrites, "control token neutralize")
            .await
    }

    /// Bounded continuation recovery for the reasoning-only-stop class (empty content, no parsed
    /// tool calls): re-request with the thinking attached as the assistant's reasoning plus a
    /// continuation prompt. **Appended-only** — a transport failure NEVER grows the tail (the next
    /// attempt re-sends the PREVIOUS request byte-identically), so the prefix stays cache-stable,
    /// and the tail lives only in the re-request list.
    ///
    /// Bounded by [`crate::retry::RetryPolicy::continuation`], checked against
    /// [`crate::shutdown::aborting`] and the cancel token between attempts. Exhaustion returns a
    /// [`crate::retry::RetryExhausted`] with `last_raw: None` and a class from the last failure
    /// ([`crate::retry::FailureClass::NoResponse`], or `Shutdown` when the global abort fired) —
    /// the thinking text is never embedded.
    async fn recover_reasoning_only_stop(
        &mut self,
        base: Vec<ChatMessage>,
        first: ChatResponse,
        purpose: &'static str,
    ) -> Result<ChatResponse, crate::retry::RetryExhausted> {
        let policy = crate::retry::RetryPolicy::continuation();
        let operation_started = Instant::now();
        let nudge = crate::prompt::load_prompt("resume_unfinished_turn.md")
            .trim()
            .to_string();
        let mut failures: Vec<crate::retry::RetryFailureRecord> = Vec::new();
        let mut last_request: Option<ChatRequest> = None;
        let mut operation: Option<crate::stats::LlmOperationCtx> = None;

        // Seed the tail with the FIRST in-class response's reasoning + the continuation nudge. Each
        // LATER in-class response appends its own pair, so a transport failure never duplicates the
        // thinking.
        let mut tail: Vec<ChatMessage> = vec![
            ChatMessage::assistant(
                assistant_replay_payload(None, &[], first.reasoning.as_ref()).to_string(),
            ),
            ChatMessage::user(nudge.clone()),
        ];
        // True when a new pair was appended since the last request was built: otherwise the
        // previous one is re-sent verbatim (a retryable transport error must not pick up a
        // concurrent config hot-reload).
        let mut tail_grew = true;

        for attempt in 1..=policy.max_attempts {
            let attempt_started = Instant::now();
            if crate::shutdown::aborting() {
                failures.push(crate::retry::RetryFailureRecord::new_simple(
                    crate::retry::FailureClass::Shutdown,
                    &anyhow::anyhow!("global shutdown or drain during continuation recovery"),
                    None,
                ));
                break;
            }
            if self.is_cancelled() {
                break;
            }

            let request = if tail_grew {
                tail_grew = false;
                let mut messages = base.clone();
                messages.extend(tail.iter().cloned());
                let built = self.build_chat_request(messages, purpose);
                if operation.is_none() {
                    operation = crate::stats::LlmOperationCtx::from_request(&built);
                }
                last_request = Some(built.clone());
                built
            } else {
                last_request
                    .clone()
                    .expect("the first iteration always builds a request")
            };

            match crate::providers::chat_scoped(request.clone()).await {
                // Still thinking with no answer — record the attempt, append the NEW reasoning as
                // the next tail pair, and continue.
                Ok(resp) if is_reasoning_only_stop(&resp) => {
                    let rec = crate::retry::RetryFailureRecord::with_metadata(
                        crate::retry::FailureClass::NoResponse,
                        &anyhow::anyhow!(
                            "model returned only reasoning with no answer \
                             (continuation attempt {attempt})"
                        ),
                        resp.finish_reason.clone(),
                        None,
                    );
                    record_continuation_failure(operation.as_ref(), attempt, &rec, attempt_started);
                    failures.push(rec);
                    tail.push(ChatMessage::assistant(
                        assistant_replay_payload(None, &[], resp.reasoning.as_ref()).to_string(),
                    ));
                    tail.push(ChatMessage::user(nudge.clone()));
                    tail_grew = true;
                }
                Ok(resp) => {
                    crate::stats::record_llm_success(&request, operation_started, attempt, &resp);
                    return Ok(resp);
                }
                // Provider failure — break on non-retryable (a payload-rejecting 400 must not burn
                // the budget).
                Err(err) => {
                    record_continuation_failure(
                        operation.as_ref(),
                        attempt,
                        &err.record,
                        attempt_started,
                    );
                    failures.push(err.record);
                    if !err.class.is_retryable() {
                        break;
                    }
                    // A provider that has been down for the whole window: this attempt and every
                    // rebuild below continue on the next available one.
                    if let Some(request) = last_request.as_mut() {
                        crate::retry::switch_provider(
                            err.class,
                            &mut self.provider,
                            request,
                            operation.as_mut(),
                        );
                    }
                }
            }
        }

        let final_class = failures
            .last()
            .map_or(crate::retry::FailureClass::NoResponse, |r| r.class);
        let exhausted = crate::retry::RetryExhausted::with_last_raw(failures, final_class, None);
        match last_request {
            Some(request) => crate::retry::fail_exhausted(&request, operation_started, exhausted),
            None => Err(exhausted),
        }
    }

    const AGENT_REASONING_RECOVERY: ReasoningOnlyStopRecovery = ReasoningOnlyStopRecovery {
        purpose: "agent-continuation",
        exhausted_ctx: "model returned only reasoning without an answer after continuation attempts",
    };

    const SUMMARIZE_REASONING_RECOVERY: ReasoningOnlyStopRecovery = ReasoningOnlyStopRecovery {
        purpose: "summarize-continuation",
        exhausted_ctx: "summarization continuation exhausted — failing open with full history",
    };

    /// Recover a reasoning-only stop via the bounded continuation, or pass the response through
    /// unchanged.
    ///
    /// On exhaustion the error carries `recovery.exhausted_ctx`: the agent loop fails the turn
    /// safely, while summarize fails open with the full history.
    async fn recover_if_reasoning_only_stop(
        &mut self,
        messages: Vec<ChatMessage>,
        response: ChatResponse,
        recovery: ReasoningOnlyStopRecovery,
    ) -> anyhow::Result<ChatResponse> {
        if !is_reasoning_only_stop(&response) {
            return Ok(response);
        }
        self.recover_reasoning_only_stop(messages, response, recovery.purpose)
            .await
            .map_err(|e| anyhow::Error::new(e).context(recovery.exhausted_ctx))
    }

    /// Record the provider-reported session length after a SUCCESSFUL agent-purpose call:
    /// `input_tokens + output_tokens`. A compaction clears the value with the history it replaces.
    async fn record_session_usage(&mut self, response: &ChatResponse) {
        let Some(usage) = &response.usage else {
            return;
        };
        let (Some(input), Some(output)) = (usage.input_tokens, usage.output_tokens) else {
            return;
        };
        let token_length = input.saturating_add(output);

        self.session.set_token_length(Some(token_length));
        if let Err(e) = crate::session::store()
            .set_token_length(&self.agent_id, Some(token_length))
            .await
        {
            tracing::warn!(
                agent_id = %self.agent_id,
                error = %e,
                "Failed to persist session token length — in-memory value may drift from the store until the next successful call"
            );
        }
    }

    /// Persist tool results and push them into memory for the next round. The assistant frame is
    /// already durable from EMISSION time, so this writes ONLY the result rows. Takes `outcomes` by
    /// value: their payloads are MOVED into the injected image message.
    async fn commit_tool_results(
        &mut self,
        tool_calls: &[ToolCall],
        outcomes: Vec<ToolExecutionOutcome>,
    ) -> anyhow::Result<()> {
        let tools = &self.tools;

        let mut seen_data_uris: Option<std::collections::HashSet<String>> = None;

        let mut fresh_image_payloads: Vec<ImagePayload> = Vec::new();

        let mut db_messages = Vec::with_capacity(outcomes.len());
        for (call, outcome) in tool_calls.iter().zip(outcomes) {
            if outcome.suspended {
                continue;
            }
            let (output, fresh_payloads) = tool_result_content(
                tools,
                &call.name,
                outcome,
                &mut seen_data_uris,
                self.session.history(),
            )
            .await;
            fresh_image_payloads.extend(fresh_payloads);

            db_messages.push(ChatMessage::tool_result(&call.id, &output));
        }

        if let Some(message) =
            injected_images_message(&self.agent_id, self.role, fresh_image_payloads)
        {
            db_messages.push(message);
        }

        if db_messages.is_empty() {
            return Ok(());
        }

        self.session
            .persist_messages(&self.agent_id, &db_messages)
            .await
            .map_err(|e| anyhow::anyhow!("Failed to persist tool results: {e}"))?;

        Ok(())
    }

    /// Drain the messages routed into this run — ticket comments from its inbox, and the notes the
    /// router pushed for it — into the session history, at the start of each tool round before the
    /// LLM call. Persisted AND pushed to memory so they survive a crash.
    async fn drain_incoming_messages(&mut self) {
        let mut messages = Vec::new();
        // A note the router pushed into this conversation's inbox: injected here, at the next step,
        // in arrival order.
        if let Some(inbox) = &self.note_inbox {
            let pending: Vec<crate::agent::message_router::AgentJob> =
                std::mem::take(&mut *inbox.pending.lock().unwrap_poison());
            messages.extend(
                pending
                    .into_iter()
                    .map(|job| crate::session::user_msg_with_ts(&job.content, None)),
            );
        }
        if let Some(rx) = &mut self.incoming_rx {
            loop {
                match rx.try_recv() {
                    Ok(job) => {
                        // A note is already framed as a note from its sender by the router.
                        let content = match job.kind {
                            crate::agent::message_router::MessageKind::TicketComment => {
                                format_comment_message(&job.user_name, &job.content)
                            }
                            _ => job.content,
                        };
                        messages.push(crate::session::user_msg_with_ts(&content, None));
                    }
                    Err(tokio::sync::mpsc::error::TryRecvError::Empty) => break,
                    Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => {
                        self.incoming_rx = None;
                        break;
                    }
                }
            }
        }

        if messages.is_empty() {
            return;
        }

        // Fail-open: the comment is already in the board DB, so log and continue.
        self.persist_messages_fail_open(&messages).await;
    }

    /// Persist fail-open: on failure they still reach the memory and the tail.
    async fn persist_messages_fail_open(&mut self, messages: &[ChatMessage]) {
        if let Err(e) = self
            .session
            .persist_messages(&self.agent_id, messages)
            .await
        {
            tracing::warn!(
                agent_id = %self.agent_id,
                error = %e,
                "Failed to persist messages to session DB — continuing without persistence",
            );
            self.session.push_messages_unpersisted(messages);
        }
    }

    /// Inject board comments a resumed stage round has not seen: it starts with an empty message
    /// and would miss comments added after the boot snapshot. Gated to `resume` + empty `msg`.
    async fn inject_outstanding_comments(&mut self, resume: bool, messages: &[&str]) {
        if !resume || messages.iter().any(|msg| !msg.is_empty()) {
            return;
        }

        // Only a round that holds the board row re-reads the board: a round dispatched inside a
        // ticket takes its comments from the live channel.
        let Some(ticket_id) = self.work.ticket().map(|t| t.id.clone()) else {
            return;
        };

        // Fresh snapshot — the boot get_ticket is stale. Snapshot the board FIRST, then drain: one
        // routed after the drain can still arrive twice.
        let comments = match crate::pipeline::board::store()
            .get_comments(&ticket_id)
            .await
        {
            Ok(comments) => comments,
            Err(e) => {
                tracing::warn!(
                    agent_id = %self.agent_id,
                    ticket = %ticket_id,
                    error = %e,
                    "Failed to read board comments for resume catch-up — skipping this round",
                );
                return;
            }
        };
        if comments.is_empty() {
            return;
        }

        self.drain_incoming_messages().await;

        let new_messages: Vec<_> = {
            let history = self.session.history();
            comments
                .iter()
                .filter(|c| {
                    !c.content.trim().is_empty()
                        && !history.iter().any(|m| m.content.contains(&c.content))
                })
                .map(|c| {
                    crate::session::user_msg_with_ts(
                        &format_comment_message(&c.role, &c.content),
                        None,
                    )
                })
                .collect()
        };
        if new_messages.is_empty() {
            return;
        }

        self.persist_messages_fail_open(&new_messages).await;
        tracing::info!(
            agent_id = %self.agent_id,
            role = %self.role,
            ticket = %ticket_id,
            count = new_messages.len(),
            "Injected outstanding board comments into resumed stage-agent session",
        );
    }

    /// Build a [`ChatRequest`] from the messages with the agent's current model, tools,
    /// reasoning-effort and held provider. Model, tools and reasoning-effort are resolved each
    /// call, so a hot-reload is reflected immediately; the provider is NOT — only an outage
    /// outlasting [`crate::providers::selection::MOVE_AFTER`] moves it. Every call site for the
    /// same conversation *must* use the same parameter sources, or the provider recomputes the
    /// whole KV-cache prefix. The request never carries more pictures than
    /// [`crate::session::SUMMARIZATION_IMAGE_COUNT`]: the oldest step aside in place
    /// ([`crate::session::image_cap`]), so the conversation itself is untouched.
    fn build_chat_request(
        &mut self,
        mut messages: Vec<ChatMessage>,
        purpose: &'static str,
    ) -> ChatRequest {
        crate::session::image_cap::apply(&mut messages, Some(self.session.image_count()));
        let mut request = chat_request(self.role, Some(self.tool_specs.clone()), messages);
        self.provider.apply(&mut request);
        request.meta = Some(crate::ChatRequestMeta {
            purpose,
            agent_id: self.agent_id.clone(),
            role: self.role.as_str().to_string(),
            workspace: self.workspace.name.clone(),
            ticket_id: self.work.ticket_id().map(str::to_string),
        });
        request
    }

    /// Keep the conversation's stored provider in step with the run's, writing only when it
    /// changed. Fail- soft: a failed write costs the next run a re-selection, never this run its
    /// provider.
    async fn persist_provider(&mut self) {
        let stored = self.provider.stored();
        if stored.as_ref() == self.session.provider() {
            return;
        }
        self.session.set_provider(&self.agent_id, stored).await;
    }

    /// Take the provider the conversation holds, re-selected only when its outage has outlasted the
    /// window.
    pub(crate) async fn adopt_session_provider(&mut self) {
        if let Some(stored) = self.session.provider().cloned() {
            self.provider = crate::providers::selection::ProviderSelection::resolve(
                &stored.model,
                Some(&stored),
            );
        }
        self.persist_provider().await;
    }

    /// Extract a structured verdict with the hardened scoped retry loop. KV-cache: params come from
    /// [`Self::build_chat_request`], so attempts are byte-identical except the parse-failure
    /// re-prompt. `validate` runs fail-closed and a rejected value is re-prompted as a parse
    /// failure — `None` for plain extraction. `policy_override` gives fail-open callers a shorter
    /// schedule.
    pub(crate) async fn extract_verdict<T: serde::de::DeserializeOwned>(
        &mut self,
        extraction_prompt: &str,
        validate: Option<&crate::ExtractionValidator<T>>,
        policy_override: Option<&crate::retry::RetryPolicy>,
    ) -> Result<T, crate::retry::RetryExhausted> {
        let _activity = self.activity_guard("extracting");
        let params = self.build_chat_request(vec![], "extraction");
        crate::agent::extraction::retry_extract_structured_scoped(
            self.session.history(),
            extraction_prompt,
            &params,
            validate,
            policy_override,
        )
        .await
    }

    /// Summarise the session history. KV-cache: the request is built once and re-sent verbatim, so
    /// every attempt is byte-identical except the provider.
    ///
    /// A tool call is not a summary: it carries no text, so it is re-asked (`SUMMARIZE_ATTEMPTS` in
    /// total) and never executed. Exhaustion raises the empty-response error, so
    /// [`Self::maybe_summarize`] fails open.
    pub(crate) async fn summarize(&mut self) -> anyhow::Result<String> {
        let _activity = self.activity_guard("summarizing");
        let mut history = self.session.history().to_vec();
        history.push(crate::ChatMessage::user(self.role.summary_prompt()));

        let mut request = self.build_chat_request(history.clone(), "summarize");
        let policy = crate::retry::RetryPolicy::current();

        for _ in 1..=SUMMARIZE_ATTEMPTS {
            self.provider.pin(&mut request);
            let chat_resp = crate::retry::agent_chat(request.clone(), &mut self.provider, &policy)
                .await
                .with_context(|| format!("summarization LLM call {RETRY_EXHAUSTION_MARKER}"))?;

            // Reasoning-only stop: the same bounded continuation as the agent loop; on exhaustion,
            // fail open.
            let chat_resp = self
                .recover_if_reasoning_only_stop(
                    history.clone(),
                    chat_resp,
                    Self::SUMMARIZE_REASONING_RECOVERY,
                )
                .await?;

            if let Some(ref u) = chat_resp.usage {
                tracing::debug!(
                    input_tokens = u.input_tokens,
                    cached_input_tokens = u.cached_input_tokens,
                    output_tokens = u.output_tokens,
                    "Summarization token usage",
                );
            }

            if let Some(summary_text) = chat_resp.text.filter(|t| !t.trim().is_empty()) {
                return Ok(crate::util::truncate(&summary_text, 32_000));
            }
            // No summary text — a tool-call answer. Re-ask, or leave the loop with the error.
        }

        anyhow::bail!("summarization produced empty response")
    }

    /// Check the summarization triggers and summarise if necessary: the provider-reported session
    /// token length over [`SUMMARIZATION_THRESHOLD`], or [`SUMMARIZATION_IMAGE_COUNT`] distinct
    /// data-URI images. A FAILED call never updates the recorded length, and a `None` length only
    /// disables the token trigger.
    async fn maybe_summarize(&mut self, turn_start: usize) {
        let token_length = self.session.token_length();
        let image_count = session_image_marker_count(self.session.history());
        tracing::debug!(
            agent_id = %self.agent_id,
            role = %self.role,
            token_length,
            image_count,
            "Session token length / image count",
        );
        let Some(trigger) = summarization_trigger(token_length, image_count) else {
            return;
        };
        tracing::info!(
            agent_id = %self.agent_id,
            role = %self.role,
            token_length,
            image_count,
            "Session exceeded summarization trigger ({trigger})",
        );
        match self.summarize().await {
            Ok(summary) => {
                self.session
                    .apply_summary(
                        &self.agent_id,
                        &summary,
                        &self.workspace,
                        &self.role,
                        &self.work,
                        &self.user_name,
                        turn_start,
                    )
                    .await;
            }
            Err(e) => {
                tracing::warn!(
                    error_chain = %crate::util::failure_detail(&format!("{e:#}"), "summarization failure"),
                    "Summarization failed — continuing with full history"
                );
            }
        }
        // The ladder may move the run off a dead provider; written here because a cancelled or
        // draining turn ends without another model call.
        self.persist_provider().await;
    }

    /// Compact a long-lived chat role's session (Assistant, Manager, custom) right after its reply
    /// was delivered, so the user's next message does not wait.
    ///
    /// [`Self::maybe_summarize`] keeps the same limit, triggers, prompt, result and retention
    /// policy, and its pre-turn call in [`Self::work`] stays the safety net for everything this
    /// skips.
    pub(crate) async fn maybe_summarize_after_delivery(&mut self) {
        if !self.role.is_long_lived_chat()
            || self.turn_state.settled_tool_results
            || self.is_cancelled()
            || crate::shutdown::aborting()
        {
            return;
        }
        self.maybe_summarize(self.session.history().len()).await;
    }
}

/// Which trigger fires, if any: strict `>` for the token threshold but `>=` for the image count —
/// the asymmetry is deliberate.
#[must_use]
fn summarization_trigger(token_length: Option<u64>, image_count: usize) -> Option<&'static str> {
    if token_length.is_some_and(|t| t > crate::session::SUMMARIZATION_THRESHOLD) {
        Some("token threshold")
    } else if image_count >= crate::session::SUMMARIZATION_IMAGE_COUNT {
        Some("image count")
    } else {
        None
    }
}

/// Parameters for a reasoning-only-stop recovery: the telemetry purpose tag and the context
/// attached to the exhaustion error, as named fields so they cannot be swapped at a call site.
struct ReasoningOnlyStopRecovery {
    purpose: &'static str,
    exhausted_ctx: &'static str,
}

struct PreparedAssistantTurn {
    display_text: String,
    tool_calls: Vec<ToolCall>,
    history_content: String,
    /// The raw response text, the faithful carrier of accompanying text in tool rounds. Reasoning
    /// never reaches this builder.
    raw_text: String,
}

/// The "reasoning-only stop" class: empty content (think tags stripped) with no parsed tool calls,
/// REGARDLESS of finish reason. Degenerate members — fully empty responses and think-tag-only
/// content — are consciously in class: a silent `Ok("")` resolves there or fails the turn safely.
#[must_use]
pub(crate) fn is_reasoning_only_stop(response: &ChatResponse) -> bool {
    response.tool_calls.is_empty() && response.text.as_deref().is_none_or(|t| t.trim().is_empty())
}

/// Persist one continuation-attempt failure row when the operation is metadata-tracked (fail-open).
fn record_continuation_failure(
    operation: Option<&crate::stats::LlmOperationCtx>,
    attempt: u32,
    rec: &crate::retry::RetryFailureRecord,
    attempt_started: Instant,
) {
    if let Some(op) = operation {
        crate::stats::record_llm_attempt_failure(op, attempt, rec, Some(attempt_started));
    }
}

/// Context for a failed LLM step: the run-local round counter plus session depth — a resumed
/// long-lived session must not read as freshly started. The token segment is omitted when unknown.
fn llm_step_failure_context(session: &Session, tool_rounds: usize) -> String {
    let tokens = session
        .token_length()
        .map_or_else(String::new, |t| format!(", {t} tokens"));
    format!(
        "LLM step failed at tool round {tool_rounds} (run-local counter; \
         session history: {} messages{tokens})",
        session.history().len(),
    )
}

fn prepare_assistant_turn(response: ChatResponse) -> PreparedAssistantTurn {
    let response_text = response.text_or_empty().to_string();
    let raw_text = response_text.clone();
    let tool_calls = response.tool_calls;
    let reasoning = response.reasoning.as_ref();

    // The payload captures the model's original response.
    let json_payload =
        assistant_replay_payload(Some(&response_text), &tool_calls, reasoning).to_string();

    // Plain answer, reasoning+text, or tool calls. Reasoning-only responses never arrive here.
    let (display_text, history_content) = match (tool_calls.is_empty(), reasoning.is_some()) {
        (true, false) => (response_text.clone(), response_text),
        (true, true) => (response_text, json_payload),
        (false, _) => (String::new(), json_payload),
    };

    PreparedAssistantTurn {
        display_text,
        tool_calls,
        history_content,
        raw_text,
    }
}

/// Rejection message for a `sleep` call made in a round with accompanying raw text.
const SLEEP_WITH_TEXT_REJECTION: &str = "sleep must be called alone: your text was NOT delivered — text written in any round that contains a tool call never reaches the user. If that text was meant for the user, resend it as a plain-text round with no tool calls and no sleep call: that round ends your turn and delivers it. If it was not meant for the user, call sleep alone, with no text and no other tool call.";

const SLEEP_BUNDLED_REJECTION: &str = "sleep must be called alone: it was bundled with other tool calls. Call sleep in its own round with no other tool calls — and no text, since text written in a tool round is never delivered to the user.";

/// Sleep-delivery guard: a `sleep` call must run alone in a text-free round, or it swallows the
/// accompanying text or ends the run silently. `None` when legal.
#[must_use]
fn sleep_rejection_reason(has_text: bool, bundled: bool) -> Option<&'static str> {
    if has_text {
        Some(SLEEP_WITH_TEXT_REJECTION)
    } else if bundled {
        Some(SLEEP_BUNDLED_REJECTION)
    } else {
        None
    }
}

/// Round-scoped options for parallel-round members: `round_ts` pins the first user message's
/// timestamp (byte-identical task messages), and `first_call_notify` is the leader-stagger signal.
#[derive(Clone)]
pub(crate) struct RoundOpts {
    pub(crate) round_ts: String,
    pub(crate) first_call_notify: Option<std::sync::Arc<tokio::sync::Notify>>,
}

/// Fail-open bound on the leader-stagger wait — a safety cap, not the expected wait (first calls
/// take ~4-6 s). Overridable via env for tuning; tests use [`crate::util::test::stagger_wait`]
/// instead, since the pipeline tests hold the store lock and must not take the env lock.
const DEFAULT_STAGGER_WAIT_SECS: u64 = 8;

fn leader_stagger_wait() -> std::time::Duration {
    #[cfg(test)]
    if let Some(wait) = crate::util::test::stagger_wait_override() {
        return wait;
    }
    crate::util::env_duration_secs("MAHBOT_STAGGER_WAIT_SECS", DEFAULT_STAGGER_WAIT_SECS)
}

/// Spawn a round's members with a leader-stagger: member 0 starts immediately, the rest once the
/// leader's first LLM call completes or the bounded wait elapses. The wait is fail-open and
/// interrupted by shutdown or drain.
///
/// Single-member rounds are a no-op stagger, and boot-resumed rounds (`resume = true`) skip it:
/// their sessions already diverged. Only the leader carries the first-call signal, which has a
/// single waiter, so `notify_one()` releases all followers and its stored permit covers a
/// fire-before-wait race `notify_waiters()` would lose.
pub(crate) async fn spawn_staggered_round<T, Fut, F>(
    members: Vec<F>,
    resume: bool,
) -> Vec<tokio::task::JoinHandle<T>>
where
    T: Send + 'static,
    Fut: std::future::Future<Output = T> + Send + 'static,
    F: FnOnce(RoundOpts) -> Fut + Send + 'static,
{
    let mut members = members.into_iter();
    let Some(leader) = members.next() else {
        return Vec::new();
    };
    let followers: Vec<F> = members.collect();
    let round_ts = crate::session::render_timestamp();
    if resume || followers.is_empty() {
        let opts = RoundOpts {
            round_ts,
            first_call_notify: None,
        };
        let mut handles = Vec::with_capacity(followers.len() + 1);
        handles.push(tokio::spawn(leader(opts.clone())));
        handles.extend(followers.into_iter().map(|m| tokio::spawn(m(opts.clone()))));
        return handles;
    }
    let notify = std::sync::Arc::new(tokio::sync::Notify::new());
    let mut handles = vec![tokio::spawn(leader(RoundOpts {
        round_ts: round_ts.clone(),
        first_call_notify: Some(notify.clone()),
    }))];
    let follower_opts = RoundOpts {
        round_ts,
        first_call_notify: None,
    };
    let shutdown = crate::shutdown::shutdown_token();
    tokio::select! {
        () = notify.notified() => {}
        () = tokio::time::sleep(leader_stagger_wait()) => {}
        () = shutdown.cancelled() => {}
        () = crate::shutdown::drain_wait() => {}
    }
    // Drain/shutdown arms still spawn the followers: their Session::init append pre-seeds the
    // session so boot resume's has_session guard skips the re-append.
    handles.extend(
        followers
            .into_iter()
            .map(|m| tokio::spawn(m(follower_opts.clone()))),
    );
    handles
}

/// Everything a run releases for its own temporary use when it ends: its spill files, its per-agent
/// computer registry entries, and the chrome sessions it opened. A `Drop` rather than trailing
/// statements, because a run cut off mid-flight never reaches one.
///
/// Accepted limit: a run still working at process exit, or killed outright, queues nothing. The
/// reclaim pass still sweeps the browser's live `agent-tab-*` groups and closes any namespace no
/// guard claims.
struct RunEndCleanup {
    agent_id: String,
    chrome: std::sync::Arc<crate::tools::chrome::ChromeRunSessions>,
    /// Whether [`RunEndCleanup::ended`] held the release back for a resumed segment.
    held: bool,
}

impl RunEndCleanup {
    fn new(
        agent_id: String,
        chrome: std::sync::Arc<crate::tools::chrome::ChromeRunSessions>,
    ) -> Self {
        Self {
            agent_id,
            chrome,
            held: false,
        }
    }

    /// Record how the run ended — which ends hold the release back is
    /// [`crate::tools::chrome_release::holds_run_end`]'s rule.
    fn ended(&mut self, classification: &str) {
        self.held = crate::tools::chrome_release::holds_run_end(classification);
    }
}

impl Drop for RunEndCleanup {
    fn drop(&mut self) {
        // Owner-deletes-at-end: remove this run's spill files (the run is over).
        crate::tools::shell::cleanup_agent_spills(&self.agent_id);
        // Drop what this turn's computer use owns; app/window ids last for the session.
        crate::tools::computer::cleanup_turn_state(&self.agent_id);
        // Hand the chrome sessions to the release queue under the run's own agent id, so a leftover
        // report names its run.
        crate::tools::chrome_release::queue_run_session_release(
            &self.chrome,
            self.held,
            &self.agent_id,
        );
    }
}

/// Core agent lifecycle: create the agent (auto-registered with its own CancellationToken), run
/// work, handle cancellation and errors. Returns the agent even on failure, with the response only
/// on success. **Cancellation safety**: a completed `Ok` result is never discarded on cancel cause
/// — downstream consumers decide how a cancelled run's result is handled. `user_name` and `channel`
/// identify the message's origin, so tools route sub-agent results to the right user; `work` is
/// what this run works for; `run` is who the run is made as beyond `role` (see [`Agent::new`]);
/// `messages` arrives in arrival order. A guest Assistant's account grant list is read here, at the
/// one point every run is built.
#[expect(clippy::too_many_arguments)]
pub(crate) async fn run_agent(
    agent_id: String,
    role: crate::Role,
    ws: &crate::Workspace,
    work: crate::work_unit::WorkUnit,
    messages: &[&str],
    user_name: String,
    channel: String,
    incoming_rx: Option<
        tokio::sync::mpsc::UnboundedReceiver<crate::agent::message_router::AgentJob>,
    >,
    resume: bool,
    round: Option<RoundOpts>,
    run: Option<RunAs>,
) -> (Agent, Option<String>) {
    // Unregister from the message router on EVERY exit path, a mid-work panic included — a leaked
    // entry keeps routing comments to a dead agent.
    struct UnregisterOnDrop(String);
    impl Drop for UnregisterOnDrop {
        fn drop(&mut self) {
            crate::agent::message_router::unregister_agent(&self.0);
        }
    }
    let _router_guard = incoming_rx
        .is_some()
        .then(|| UnregisterOnDrop(agent_id.clone()));
    // A conversation whose turns run under a consumer loop has no inbox of its own: the router
    // pushes a note into this inbox, which every tool round drains.
    let note_inbox = crate::agent::message_router::note_buffer(&agent_id);
    // The account's grant list decides which of the gated built-in tools a guest holds.
    let account = if role == crate::Role::Assistant {
        AccountTools::of(&user_name).await
    } else {
        AccountTools::default()
    };
    let mut agent = Agent::new(agent_id, role, ws, work, user_name, channel, account, run);
    agent.incoming_rx = incoming_rx;
    agent.note_inbox = note_inbox;
    if let Some(round) = round {
        agent.round_ts = Some(round.round_ts);
        agent.first_call_notify = round.first_call_notify;
    }
    // Everything this run owns is released by this guard, on every path.
    let mut run_end = RunEndCleanup::new(
        agent.agent_id.clone(),
        std::sync::Arc::clone(&agent.chrome_sessions),
    );
    let first = agent.work(messages, resume).await;
    let result = agent.run_with_rounds(first).await;

    // Absorb the product's own writes into a personal folder before the turn ends, or a later
    // change report blames the user for them.
    crate::session::personal_changes::refresh_after_turn(
        &agent.role,
        &agent.workspace,
        agent.turn_recorded,
    )
    .await;

    // A completed Ok is kept regardless of cancel cause — the token may have fired just as work()
    // finished.
    match result {
        Ok(response) => (agent, Some(response)),
        Err(e) => {
            // Capture the full chain, so dispatchers report the real cause.
            agent.failure = Some(format!("{e:#}"));
            agent.failure_class = failure_class_from_error(&e);
            agent.failure_attempts = failure_attempts_from_error(&e);
            // A refusal class fails the same way over the same bytes: remember the durable history
            // tail so the dead-session poller can tell "the history changed" from "restarting would
            // re-send exactly what was refused".
            if agent
                .failure_class
                .is_some_and(crate::retry::FailureClass::is_deterministic)
            {
                crate::session::dead_session::record_deterministic_failure(
                    &agent.agent_id,
                    agent.session.persisted_tail(),
                );
            }
            let classification = failure_classification(&agent, Some(&e));
            // Only a stop that ABORTS the run is cooperative. An urgent interrupt ends the turn and
            // leaves the run to carry on, so a turn that errored after one failed like any other.
            let stopped = agent.stop().is_some_and(StopReason::is_aborting)
                || crate::launch::is_cooperative_end(&e);
            agent.run_failure = Some(if stopped {
                crate::RunFailure::CooperativeStop
            } else {
                crate::RunFailure::Technical
            });
            run_end.ended(classification);
            let error_chain = crate::util::failure_detail(&format!("{e:#}"), "agent failure log");
            // Cooperative ends and a deliberate cancel get the same treatment; the classification
            // above decides which log fires.
            if stopped {
                tracing::debug!(
                    agent_id = %agent.agent_id,
                    workspace = %ws.name,
                    role = %role,
                    ticket = agent.work.ticket_id(),
                    classification,
                    error_chain,
                    "Agent stopped by a non-failure cancellation"
                );
            } else {
                tracing::error!(
                    agent_id = %agent.agent_id,
                    workspace = %ws.name,
                    role = %role,
                    ticket = agent.work.ticket_id(),
                    classification,
                    error_chain,
                    "Agent failed"
                );
            }
            (agent, None)
        }
    }
}

/// Default dispatch: empty user/channel, no inbox. `resume` selects the slot-resume primitive
/// (empty committed-tail continuation, summarization skipped). `work` is what the run works for —
/// [`WorkUnit::Turn`](crate::work_unit::WorkUnit::Turn) for a workspace singleton.
pub(crate) async fn run_default_agent(
    agent_id: &str,
    role: crate::Role,
    ws: &crate::Workspace,
    message: &str,
    resume: bool,
    round: Option<RoundOpts>,
    work: crate::work_unit::WorkUnit,
) -> (Agent, Option<String>) {
    run_agent(
        agent_id.to_string(),
        role,
        ws,
        work,
        &[message],
        String::new(),
        String::new(),
        None,
        resume,
        round,
        None,
    )
    .await
}

/// The [`crate::retry::RetryExhausted`] carried by an error chain, when the error is
/// provider-classified.
fn retry_exhausted(error: &anyhow::Error) -> Option<&crate::retry::RetryExhausted> {
    error
        .chain()
        .find_map(|cause| cause.downcast_ref::<crate::retry::RetryExhausted>())
}

/// The attempts the failing call made before giving up, `None` when the error is not
/// provider-classified.
pub(crate) fn failure_attempts_from_error(error: &anyhow::Error) -> Option<usize> {
    retry_exhausted(error).map(|exhausted| exhausted.failures.len())
}

/// The typed provider failure class, `None` when the error is not provider-classified.
pub(crate) fn failure_class_from_error(
    error: &anyhow::Error,
) -> Option<crate::retry::FailureClass> {
    retry_exhausted(error).map(|exhausted| exhausted.final_class)
}

/// Stable failure classification for the agent-failure log. The stop reason comes from
/// [`Agent::stop`] — one derivation, one precedence — and only a run nothing stopped is classified
/// by its error. The global shutdown token fires on any stop request and on a completed drain, so
/// it must never be mislabeled an internal cancel. Whether the run counts as a technical failure is
/// [`Agent::stop`]'s answer, never a label comparison — and only a stop that ABORTS the run names
/// the ending: an interrupt ended a turn, not the run, so a turn that then failed is classified by
/// its own error.
fn failure_classification(agent: &Agent, error: Option<&anyhow::Error>) -> &'static str {
    if let Some(stop) = agent.stop().filter(|stop| stop.is_aborting()) {
        stop.label()
    } else if let Some(class) = error.and_then(failure_class_from_error) {
        class.label()
    } else {
        "runtime"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Tool;
    use crate::tools::chrome_release;
    use crate::util::test::{
        FakeProvider, install_fake_provider, install_test_retry_policy, job_row_exists,
        pending_row_exists,
    };
    use async_trait::async_trait;
    use std::path::Path;

    struct TestTool {
        output: String,
    }

    /// A chain is the STEP's own record, never a delegation's: a chain-step role that launches
    /// another agent must not hand the chain on with its caller identity.
    #[tokio::test]
    async fn a_delegation_never_carries_the_launching_steps_chain() {
        let chain = crate::launch::Chain {
            id: "strip".to_string(),
            task: "draft it".to_string(),
            user: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "gui".to_string(),
            workspace: crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME),
            inherited: None,
            current: crate::launch::Step {
                addressee: crate::tools::send::Addressee::Worker,
                place: None,
                branch: None,
                name: None,
                extract: None,
            },
            step: 1,
            next: Vec::new(),
            suppressed: false,
        };
        let launch = crate::Launch {
            role: crate::Role::Custom,
            name: "copywriter".to_string(),
            identifier: None,
            prompt: "write it".to_string(),
            tools: Vec::new(),
            agent_id: crate::address::AgentAddress::custom_role("copywriter", None).id(),
            reply_to: None,
            chain: Some(Box::new(chain)),
            extract: Some(
                crate::extract::Extract::from_text(r#"{"type":"string"}"#)
                    .expect("the schema is accepted"),
            ),
        };
        let carried = CURRENT_TOOL_CUSTOM_LAUNCH
            .scope(Some(launch), async { tool_delegation_launch() })
            .await
            .expect("the caller's launch is read");
        assert_eq!(carried.name, "copywriter", "the branch identity travels");
        assert!(
            carried.chain.is_none(),
            "a delegation carries no chain, so its answer is the step's own"
        );
        assert!(
            carried.extract.is_none(),
            "nor the step's schema: a report-triggered turn is not the step's answer"
        );
    }

    #[async_trait]
    impl Tool for TestTool {
        fn name(&self) -> &'static str {
            "test_tool"
        }

        fn description(&self) -> String {
            "test".into()
        }

        fn parameters_schema(&self) -> serde_json::Value {
            serde_json::json!({})
        }

        async fn execute(
            &self,
            _ws: &crate::Workspace,
            _args: serde_json::Value,
        ) -> anyhow::Result<String> {
            Ok(self.output.clone())
        }
    }

    fn make_agent(tools: Vec<Box<dyn Tool>>) -> Agent {
        make_agent_with_role(tools, crate::Role::Engineer)
    }

    fn make_agent_with_role(tools: Vec<Box<dyn Tool>>, role: crate::Role) -> Agent {
        let tool_specs = tools.iter().map(|t| t.spec()).collect();
        Agent {
            agent_id: "test-agent".into(),
            role,
            session: Session::default(),
            workspace: std::sync::Arc::new(crate::Workspace::default()),
            tools,
            tool_specs,
            stop: std::sync::Arc::new(crate::stop::Stop::default()),
            work: crate::work_unit::WorkUnit::Turn,
            generation: 0,
            tool_stats: std::sync::Mutex::new(Vec::new()),
            user_name: String::new(),
            channel: String::new(),
            incoming_rx: None,
            note_inbox: None,
            provider: crate::providers::selection::ProviderSelection::default(),
            round_ts: None,
            first_call_notify: None,
            failure: None,
            failure_class: None,
            failure_attempts: None,
            run_failure: None,
            sleep_ended: false,
            turn_recorded: false,
            turn_state: crate::TurnState::default(),
            background_sessions: std::sync::Arc::new(
                crate::tools::shell::BackgroundSessions::default(),
            ),
            chrome_sessions: std::sync::Arc::new(crate::tools::chrome::ChromeRunSessions::default()),
        }
    }

    fn make_agent_on(tools: Vec<Box<dyn Tool>>, agent_id: &str, ws: crate::Workspace) -> Agent {
        let mut agent = make_agent_with_role(tools, crate::Role::Engineer);
        agent.agent_id = agent_id.to_string();
        agent.workspace = std::sync::Arc::new(ws);
        agent
    }

    #[test]
    #[serial_test::serial(drain)] // the drain flag is process-global
    fn a_drain_names_the_stop_even_with_the_token_fired() {
        crate::shutdown::drain_clear();
        let agent = make_agent(Vec::new());
        agent.stop.fire(StopReason::Cancelled);
        assert_eq!(agent.stop(), Some(StopReason::Cancelled));

        let _drain = crate::util::test::DrainGuard::begin();
        let stop = agent.stop();
        crate::shutdown::drain_clear();
        assert_eq!(
            stop,
            Some(StopReason::Drain),
            "the drain outranks a cancel too, and would outrank a fired token"
        );
    }

    #[test]
    #[serial_test::serial(drain)] // serializes the process-global drain flag
    fn failure_classification_recovers_retry_exhaustion() {
        // Serialize against the drain-flag writers: failure_classification reads the process-global
        // flag first.
        let exhausted = crate::retry::RetryExhausted::with_last_raw(
            vec![],
            crate::retry::FailureClass::InvalidRequest,
            None,
        );
        let err = anyhow::Error::new(exhausted).context("LLM call exhausted retry budget");
        // The {:#} chain must keep the marker engineer_failure_notice matches.
        assert!(format!("{err:#}").contains("exhausted retry budget"));

        let agent = make_agent(vec![]);
        assert_eq!(
            failure_classification(&agent, Some(&err)),
            "invalid_request",
            "RetryExhausted final_class must be recovered from the chain",
        );

        // Non-retry-loop errors (I/O, tool, panic) fall back to runtime.
        let runtime_err = anyhow::anyhow!("tool panicked");
        assert_eq!(
            failure_classification(&agent, Some(&runtime_err)),
            "runtime"
        );

        // An internal cancellation fires the generic token and must classify as an internal cancel.
        let internally_cancelled = make_agent(vec![]);
        internally_cancelled.stop.fire(StopReason::Cancelled);
        assert_eq!(
            failure_classification(&internally_cancelled, Some(&runtime_err)),
            "internal_cancel"
        );
        assert_eq!(
            failure_classification(&internally_cancelled, None),
            "internal_cancel"
        );
    }

    #[test]
    #[serial_test::serial(drain)] // serializes the process-global drain flag
    fn an_interrupted_turn_that_then_failed_is_a_failure() {
        crate::shutdown::drain_clear();
        let agent = make_agent(vec![]);
        agent.stop.fire(StopReason::Interrupted);
        let err = anyhow::anyhow!("tool panicked");
        assert_eq!(
            failure_classification(&agent, Some(&err)),
            "runtime",
            "the turn was cut, then the run failed: the error names the ending"
        );
        assert_eq!(
            agent.stop(),
            Some(StopReason::Interrupted),
            "the cut is still the turn's own record"
        );
        assert!(
            !agent.cut_short(),
            "an interrupt ends a turn and leaves the run to carry on"
        );
    }

    #[tokio::test]
    #[serial_test::serial(drain)] // serializes the process-global drain flag
    async fn failure_classification_recognizes_drain() {
        let agent = make_agent(vec![]);
        assert_eq!(failure_classification(&agent, None), "runtime");
        let _drain = crate::util::test::DrainGuard::begin();
        assert_eq!(
            failure_classification(&agent, None),
            "drain",
            "a drained agent must classify as drain, never failure",
        );
        // A per-agent cancel during drain still classifies as drain (checked first).
        agent.stop.fire(StopReason::Cancelled);
        assert_eq!(failure_classification(&agent, None), "drain");
        // Restore isolation: the drain flag is process-global, and the token must never be fired
        // from a test.
        crate::shutdown::drain_clear();
    }

    struct MediaTestTool {
        name: &'static str,
        output: String,
    }

    #[async_trait]
    impl Tool for MediaTestTool {
        fn name(&self) -> &'static str {
            self.name
        }

        fn description(&self) -> String {
            "media test tool".into()
        }

        fn parameters_schema(&self) -> serde_json::Value {
            serde_json::json!({})
        }

        async fn execute(
            &self,
            _ws: &crate::Workspace,
            _args: serde_json::Value,
        ) -> anyhow::Result<String> {
            Ok(self.output.clone())
        }
    }

    /// Three real PNGs on disk, their display paths and the one answer naming them all.
    fn three_rendered_pictures(dir: &Path) -> (Vec<String>, String) {
        let pictures: Vec<String> = ["first.png", "second.png", "third.png"]
            .iter()
            .map(|name| {
                let path = dir.join(name);
                std::fs::write(&path, crate::util::test::noisy_png(4, 4)).expect("write png");
                std::fs::canonicalize(&path)
                    .expect("canonicalize")
                    .display()
                    .to_string()
            })
            .collect();
        let rendered = pictures
            .iter()
            .map(|picture| format!("[IMAGE:{picture}]"))
            .collect::<Vec<_>>()
            .join("\n");
        (pictures, rendered)
    }

    async fn turn_answering(agent_id: &str, tool_answer: &str, answer: &str) -> String {
        let tool = Box::new(MediaTestTool {
            name: "media_probe",
            output: tool_answer.to_string(),
        }) as Box<dyn Tool>;
        let fake = std::sync::Arc::new(FakeProvider::new().ok_tool_call("media_probe").ok(answer));
        let provider: std::sync::Arc<dyn crate::Provider> = fake.clone();
        let _provider_guard = install_fake_provider(provider);

        let mut agent = make_agent_with_role(vec![tool], crate::Role::Assistant);
        agent.agent_id = agent_id.to_string();
        agent
            .work(&["draw me three pictures"], false)
            .await
            .expect("turn")
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_reply_that_names_one_of_three_renders_delivers_that_one() {
        crate::util::test::init_test_stores().await;
        let _policy_guard = install_test_retry_policy(crate::retry::tiny_test_policy());

        let dir = tempfile::TempDir::new().expect("tempdir");
        let (pictures, rendered) = three_rendered_pictures(dir.path());
        let answer = format!("The second one is the cut.\n[IMAGE:{}]", pictures[1]);
        let reply = turn_answering("named_render_agent", &rendered, &answer).await;

        assert_eq!(
            reply, answer,
            "the reply reaches the owner exactly as the assistant wrote it"
        );
        assert_eq!(
            reply.matches("[IMAGE:").count(),
            1,
            "the two renders the reply did not name are not delivered: {reply}"
        );
    }

    #[tokio::test]
    async fn execute_tool_skips_when_cancelled() {
        let tool: Box<dyn Tool> = Box::new(TestTool {
            output: "should not run".into(),
        });
        let name = tool.name();
        let agent = make_agent(vec![tool]);
        agent.stop.fire(StopReason::Cancelled);
        let out = agent.execute_tool(name, serde_json::json!({})).await;

        assert!(!out.success, "cancelled agent should not execute tool");
        assert!(
            out.output.contains("Agent cancelled"),
            "failure output should mention cancellation: {}",
            out.output
        );
    }

    /// A note reads as a note from a named agent, so a model never mistakes one for a request from
    /// the user — the framing every delivery path shares.
    #[test]
    fn a_note_is_framed_as_a_note_from_its_sender() {
        let note = format_note_message("analyst", "the ticket was re-scoped");
        assert_eq!(
            note, "[Note from analyst]: the ticket was re-scoped",
            "one sentence, one shape: sender then content"
        );
        // Two senders are two notes, and the same text twice stays two notes.
        assert_ne!(
            note,
            format_note_message("reviewer", "the ticket was re-scoped")
        );
        assert_eq!(
            note,
            format_note_message("analyst", "the ticket was re-scoped")
        );
    }

    #[tokio::test]
    async fn test_drain_incoming_messages_injects_the_job_as_a_user_message() {
        crate::util::test::init_management_test_stores().await;
        let cases = [
            (
                "_test_drain_ticket_comment",
                crate::agent::message_router::MessageKind::TicketComment,
                crate::Role::Manager,
                "manager",
                "Please fix the formatting",
                Some("[Comment from manager on ticket]"),
            ),
            (
                "_test_drain_non_comment",
                crate::agent::message_router::MessageKind::UserMessage,
                crate::Role::Assistant,
                "user",
                "Hello agent",
                None,
            ),
            (
                "_test_drain_agent_note",
                crate::agent::message_router::MessageKind::AgentNote,
                crate::Role::Engineer,
                // A note's sender rides in its own framing, which the router applies once.
                "",
                "[Note from analyst]: The ticket was re-scoped to the CLI",
                Some("[Note from analyst]"),
            ),
        ];
        for (agent_id, kind, role, user_name, content, prefix) in cases {
            let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
            let mut agent = make_agent(vec![]);
            agent.incoming_rx = Some(rx);
            agent.agent_id = agent_id.into();

            let job = crate::agent::message_router::AgentJob {
                content: content.to_string(),
                workspace_name: "test_ws".to_string(),
                user_name: user_name.to_string(),
                channel: String::new(),
                kind,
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
            };
            let _ = tx.send(job);

            agent.drain_incoming_messages().await;

            let history = agent.session.history();
            assert!(!history.is_empty(), "{agent_id}: at least one message");
            let last = history.last().unwrap();
            assert_eq!(
                last.role,
                crate::ChatRole::User,
                "{agent_id}: a drained job is a user message"
            );
            assert!(
                last.content.contains(content),
                "{agent_id}: content is carried: {}",
                last.content,
            );
            if let Some(prefix) = prefix {
                assert!(
                    last.content.contains(prefix),
                    "{agent_id}: comment prefix present: {}",
                    last.content,
                );
            }
        }
    }

    /// A note the router pushed into the running turn's buffer is injected at the next step,
    /// exactly like a ticket comment, and the buffer is left empty for the round after.
    #[tokio::test]
    async fn test_drain_injects_a_buffered_note_at_the_next_step() {
        crate::util::test::init_management_test_stores().await;
        let mut agent = make_agent(vec![]);
        agent.agent_id = "_test_buffered_note".into();
        let inbox = std::sync::Arc::new(crate::agent::message_router::NoteInbox::default());
        inbox
            .pending
            .lock()
            .unwrap_poison()
            .push(crate::agent::message_router::AgentJob {
                content: crate::agent::format_note_message("analyst", "the ticket was re-scoped"),
                workspace_name: "test_ws".to_string(),
                user_name: String::new(),
                channel: String::new(),
                kind: crate::agent::message_router::MessageKind::AgentNote,
                role: crate::Role::Worker,
                reply_target: None,
                pending_job_id: None,
                pause_notice_id: None,
                originating_workspace: None,
                custom_role: None,
                reply_to_custom: None,
                urgent: false,
                extract: None,
                suppressed: false,
            });
        agent.note_inbox = Some(std::sync::Arc::clone(&inbox));

        agent.drain_incoming_messages().await;

        let history = agent.session.history();
        assert!(
            history
                .iter()
                .any(|message| message.content.contains("[Note from analyst]")),
            "the note is a user message in the conversation"
        );
        assert!(
            inbox.pending.lock().unwrap_poison().is_empty(),
            "the inbox is drained by the round that read it"
        );
    }

    async fn make_inject_agent(
        agent_id: &str,
        role: crate::Role,
        ticket: crate::pipeline::board::Ticket,
        seed_content: Option<&str>,
    ) -> Agent {
        if let Some(content) = seed_content {
            let now = crate::db::now();
            crate::session::store()
                .conn
                .execute(
                    "INSERT INTO sessions (agent_id, role, content, created_at) \
                     VALUES (?1, 'user', ?2, ?3)",
                    crate::db::params![agent_id, content, now],
                )
                .await
                .unwrap();
        }
        let mut agent = make_agent_with_role(vec![], role);
        agent.agent_id = agent_id.to_string();
        agent.session.init(agent_id).await.unwrap();
        agent.work = crate::work_unit::WorkUnit::of_ticket(std::sync::Arc::new(ticket));
        agent
    }

    #[tokio::test]
    async fn test_inject_outstanding_comments_dedups_existing_content() {
        crate::util::test::init_management_test_stores().await;
        let ws = crate::workspace::test_ws_named("/tmp/test", "inject_dedup");
        let ticket_id = crate::util::test::make_ticket(
            crate::pipeline::board::store(),
            &ws,
            "Inject Dedup",
            crate::pipeline::board::TicketPhase::InDevelopment,
        )
        .await;
        let content = "the comment content already seen";
        crate::pipeline::board::store()
            .add_comment(&ticket_id, "manager", None, content)
            .await
            .unwrap();
        let ticket =
            crate::util::test::expect_ticket(crate::pipeline::board::store(), &ticket_id).await;

        let seed = format!("[Comment from manager on ticket]: {content}");
        let mut agent = make_inject_agent(
            "inject-dedup-agent",
            crate::Role::Engineer,
            ticket,
            Some(&seed),
        )
        .await;
        agent.inject_outstanding_comments(true, &[""]).await;

        let history = agent.session.history();
        assert_eq!(
            history.len(),
            1,
            "an already-seen comment must not be re-injected",
        );
    }

    #[tokio::test]
    async fn spawn_staggered_round_leader_notify_releases_followers() {
        let handles = crate::agent::spawn_staggered_round(
            (0..3)
                .map(|i| {
                    move |round: crate::agent::RoundOpts| async move {
                        let tag = if i == 0 {
                            round
                                .first_call_notify
                                .expect("leader receives the signal")
                                .notify_one();
                            "leader".to_string()
                        } else {
                            assert!(
                                round.first_call_notify.is_none(),
                                "followers must not receive the signal"
                            );
                            "follower".to_string()
                        };
                        (tag, round.round_ts)
                    }
                })
                .collect(),
            false,
        )
        .await;
        assert_eq!(handles.len(), 3);
        let mut out = Vec::new();
        for h in handles {
            out.push(h.await.unwrap());
        }
        assert!(out.iter().any(|(tag, _)| tag == "leader"));
        assert_eq!(out.iter().filter(|(tag, _)| tag == "follower").count(), 2);
        assert_eq!(
            out.iter()
                .map(|(_, ts)| ts)
                .collect::<std::collections::HashSet<_>>()
                .len(),
            1,
            "all members share one round-fixed timestamp"
        );
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn leader_first_call_failure_still_fires_signal() {
        crate::util::test::init_test_stores().await;
        let _policy_guard = install_test_retry_policy(crate::retry::tiny_test_policy());
        let ws = crate::workspace::test_ws_named("/tmp/ws_leader_fail", "leader_fail");
        let notify = std::sync::Arc::new(tokio::sync::Notify::new());
        let provider = FakeProvider::new()
            .err(crate::retry::FailureClass::Transport, "boom")
            .err(crate::retry::FailureClass::Transport, "boom")
            .err(crate::retry::FailureClass::Transport, "boom");
        let _provider = install_fake_provider(std::sync::Arc::new(provider));
        let (_agent, response) = run_agent(
            "leader_fail_agent".to_string(),
            crate::Role::Analyst,
            &ws,
            crate::work_unit::WorkUnit::Turn,
            &["task"],
            String::new(),
            String::new(),
            None,
            false,
            Some(RoundOpts {
                round_ts: crate::session::render_timestamp(),
                first_call_notify: Some(notify.clone()),
            }),
            None,
        )
        .await;
        assert!(
            response.is_none(),
            "leader round must fail with an exhausted budget"
        );
        tokio::time::timeout(std::time::Duration::from_secs(5), notify.notified())
            .await
            .expect("first-call signal must fire even when the call fails");
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn sleep_call_ends_the_run_gracefully_and_flag_resets_on_reengage() {
        crate::util::test::init_test_stores().await;
        let fake = std::sync::Arc::new(FakeProvider::new().ok_tool_call("sleep").ok("back online"));
        let provider: std::sync::Arc<dyn crate::Provider> = fake.clone();
        let _provider_guard = install_fake_provider(provider);

        let ws = crate::workspace::test_ws_named("/tmp/ws_sleep_stop", "sleep_stop");
        let agent_id = "sleep_stop_agent".to_string();

        let (agent, response) = run_agent(
            agent_id.clone(),
            crate::Role::Assistant,
            &ws,
            crate::work_unit::WorkUnit::Turn,
            &["hello"],
            "sleep_user".to_string(),
            "gui".to_string(),
            None,
            false,
            None,
            None,
        )
        .await;
        assert!(agent.sleep_ended, "sleep must mark the turn sleep-ended");
        assert_eq!(
            response.as_deref(),
            Some(""),
            "the turn must end silently — any text would mean the loop continued"
        );
        assert_eq!(
            fake.request_messages.lock().unwrap().len(),
            1,
            "no LLM call may follow the committed sleep round"
        );
        let (tail_role, tail_content) = crate::session::store()
            .get_last_message_tail(&agent_id)
            .await
            .expect("session must have history");
        assert_eq!(tail_role, crate::ChatRole::Tool);
        assert!(
            tail_content.contains("\"tool_call_id\":\"call_test\"")
                && tail_content.contains("\"content\":\"Zzz...\""),
            "sleep tool result must be committed as a normal tool result: {tail_content}"
        );
        assert!(
            crate::session::store().get_sleep_ended(&agent_id).await,
            "the durable sleep-ended flag must be set"
        );

        let (agent2, response2) = run_agent(
            agent_id.clone(),
            crate::Role::Assistant,
            &ws,
            crate::work_unit::WorkUnit::Turn,
            &["wake up"],
            "sleep_user".to_string(),
            "gui".to_string(),
            None,
            false,
            None,
            None,
        )
        .await;
        assert_eq!(response2.as_deref(), Some("back online"));
        assert!(!agent2.sleep_ended);
        assert!(
            !crate::session::store().get_sleep_ended(&agent_id).await,
            "the flag must be cleared when the session re-engages"
        );
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn sleep_with_text_is_rejected_and_resend_is_delivered() {
        crate::util::test::init_test_stores().await;
        let fake = std::sync::Arc::new(
            FakeProvider::new()
                .ok_text_and_tool_calls("here is the answer", &[("sleep", serde_json::json!({}))])
                .ok("here is the answer"),
        );
        let provider: std::sync::Arc<dyn crate::Provider> = fake.clone();
        let _provider_guard = install_fake_provider(provider);

        let ws = crate::workspace::test_ws_named("/tmp/ws_sleep_text", "sleep_text");
        let agent_id = "sleep_text_agent".to_string();

        let (agent, response) = run_agent(
            agent_id.clone(),
            crate::Role::Assistant,
            &ws,
            crate::work_unit::WorkUnit::Turn,
            &["hello"],
            "sleep_text_user".to_string(),
            "gui".to_string(),
            None,
            false,
            None,
            None,
        )
        .await;

        assert_eq!(
            response.as_deref(),
            Some("here is the answer"),
            "the text must be resent as a plain round after the rejection"
        );
        assert!(!agent.sleep_ended, "a rejected sleep must not end the run");
        assert_eq!(
            fake.request_messages.lock().unwrap().len(),
            2,
            "the rejection round plus the plain resend round"
        );

        let history = agent.session.history();
        let rejection_tools: Vec<String> = history
            .iter()
            .filter(|m| m.role == crate::ChatRole::Tool)
            .map(|m| {
                serde_json::from_str::<crate::ToolResultPayload>(&m.content)
                    .expect("tool message must be a ToolResultPayload")
                    .content
            })
            .collect();
        assert!(
            rejection_tools
                .iter()
                .any(|c| c.contains("NOT delivered") && !c.contains("Zzz...")),
            "the sleep rejection must be committed without a Zzz... result: {rejection_tools:?}"
        );

        assert!(
            !crate::session::store().get_sleep_ended(&agent_id).await,
            "the durable sleep-ended flag must stay clear"
        );
    }

    #[test]
    fn reasoning_only_stop_classification() {
        let reasoning = || {
            Some(crate::Reasoning {
                reasoning: Some("thinking".into()),
                reasoning_content: Some("thinking".into()),
                reasoning_details: None,
            })
        };

        for finish in [None, Some("stop"), Some("length"), Some("tool_calls")] {
            let resp = crate::ChatResponse {
                text: None,
                reasoning: reasoning(),
                finish_reason: finish.map(str::to_string),
                ..crate::ChatResponse::default()
            };
            assert!(is_reasoning_only_stop(&resp), "finish_reason={finish:?}");
        }
        let resp = crate::ChatResponse {
            text: Some(String::new()),
            reasoning: reasoning(),
            ..crate::ChatResponse::default()
        };
        assert!(is_reasoning_only_stop(&resp));
        let resp = crate::ChatResponse {
            text: Some("   \n ".into()),
            ..crate::ChatResponse::default()
        };
        assert!(is_reasoning_only_stop(&resp));
        let resp = crate::ChatResponse::default();
        assert!(is_reasoning_only_stop(&resp));
        let resp = crate::ChatResponse {
            text: None,
            tool_calls: vec![crate::ToolCall {
                id: "t1".into(),
                name: "read".into(),
                arguments: serde_json::json!({}),
            }],
            ..crate::ChatResponse::default()
        };
        assert!(!is_reasoning_only_stop(&resp));
        let resp = crate::ChatResponse {
            text: Some("real answer".into()),
            reasoning: reasoning(),
            ..crate::ChatResponse::default()
        };
        assert!(!is_reasoning_only_stop(&resp));
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn llm_call_recovers_reasoning_only_stop_via_continuation() {
        crate::util::test::init_test_stores().await;
        let _policy_guard = install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = std::sync::Arc::new(
            FakeProvider::new()
                .ok_reasoning_only("draft plan then execute tool", Some("stop"))
                .ok("final answer"),
        );
        let provider: std::sync::Arc<dyn crate::Provider> = fake.clone();
        let _provider_guard = install_fake_provider(provider);

        let mut agent = make_agent(vec![]);
        let resp = agent.llm_call().await.expect("continuation must resolve");
        assert_eq!(resp.text_or_empty(), "final answer");

        let fingerprints = fake.request_fingerprints.lock().unwrap().clone();
        assert_eq!(fingerprints.len(), 2, "original call + one continuation");
        assert!(
            !fingerprints[0].contains("Resume your unfinished turn"),
            "original request must not carry the continuation tail"
        );
        assert!(
            fingerprints[1].contains("Resume your unfinished turn"),
            "continuation request must carry the appended nudge"
        );
        assert!(
            fingerprints[1].contains("draft plan then execute tool"),
            "continuation must echo the previous reasoning as the assistant turn"
        );
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn llm_call_continuation_exhaustion_fails_safely_without_leaking() {
        crate::util::test::init_test_stores().await;
        let _policy_guard = install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = std::sync::Arc::new(
            FakeProvider::new()
                .ok_reasoning_only("secret thinking alpha", Some("stop"))
                .ok_reasoning_only("secret thinking beta", Some("stop"))
                .ok_reasoning_only("secret thinking gamma", Some("stop"))
                .ok_reasoning_only("secret thinking delta", Some("stop")),
        );
        let provider: std::sync::Arc<dyn crate::Provider> = fake.clone();
        let _provider_guard = install_fake_provider(provider);

        let mut agent = make_agent(vec![]);
        let err = agent
            .llm_call()
            .await
            .expect_err("continuation must exhaust");
        let exhausted = err
            .chain()
            .find_map(|c| c.downcast_ref::<crate::retry::RetryExhausted>())
            .expect("RetryExhausted must survive in the error chain");
        assert_eq!(
            exhausted.final_class,
            crate::retry::FailureClass::NoResponse,
            "granular no-response classification"
        );
        assert_eq!(
            exhausted.last_raw, None,
            "no raw text on the exhausted error"
        );
        let last_failure = exhausted
            .failures
            .last()
            .expect("failure trail is non-empty");
        assert_eq!(
            last_failure.finish_reason.as_deref(),
            Some("stop"),
            "in-class NoResponse records carry the response finish_reason into the telemetry trail"
        );
        let rendered = format!("{err:#}");
        assert!(
            !rendered.contains("secret thinking"),
            "the thinking must never leak into the failure error"
        );
        assert!(
            !rendered.contains(RETRY_EXHAUSTION_MARKER),
            "must not be misclassified as LLM provider retry exhaustion"
        );
        assert!(
            agent.session.history().is_empty(),
            "the continuation tail must never reach the session transcript"
        );
        assert_eq!(failure_classification(&agent, Some(&err)), "no_response");
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn llm_call_continuation_transport_error_does_not_duplicate_tail() {
        crate::util::test::init_test_stores().await;
        let _policy_guard = install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = std::sync::Arc::new(
            FakeProvider::new()
                .ok_reasoning_only("thinking 1", Some("stop"))
                .err(crate::retry::FailureClass::Transport, "connection reset")
                .err(crate::retry::FailureClass::Transport, "connection reset")
                .err(crate::retry::FailureClass::Transport, "connection reset"),
        );
        let provider: std::sync::Arc<dyn crate::Provider> = fake.clone();
        let _provider_guard = install_fake_provider(provider);

        let mut agent = make_agent(vec![]);
        let err = agent
            .llm_call()
            .await
            .expect_err("continuation must exhaust");
        let exhausted = err
            .chain()
            .find_map(|c| c.downcast_ref::<crate::retry::RetryExhausted>())
            .expect("RetryExhausted must survive in the error chain");
        assert_eq!(
            exhausted.final_class,
            crate::retry::FailureClass::Transport,
            "final class derives from the last recorded failure, not NoResponse"
        );

        let fingerprints = fake.request_fingerprints.lock().unwrap().clone();
        assert_eq!(
            fingerprints.len(),
            4,
            "original call + 3 continuation attempts"
        );
        assert_eq!(
            fingerprints[1], fingerprints[2],
            "attempt 2 re-sends the byte-identical request after a transport error"
        );
        assert_eq!(fingerprints[2], fingerprints[3]);
        let rendered = format!("{err:#}");
        assert!(
            !rendered.contains("thinking"),
            "the thinking must never leak into the failure error"
        );
    }

    #[tokio::test]
    #[serial_test::serial(drain)] // serializes the process-global drain flag
    async fn recover_reasoning_only_stop_abort_classifies_as_shutdown() {
        let mut agent = make_agent(vec![]);
        let first = crate::ChatResponse {
            text: None,
            reasoning: Some(crate::Reasoning {
                reasoning: Some("thinking".into()),
                reasoning_content: Some("thinking".into()),
                reasoning_details: None,
            }),
            finish_reason: Some("stop".into()),
            ..crate::ChatResponse::default()
        };

        // The drain flag is process-global: set, then restore (never fire the token here).
        let _drain = crate::util::test::DrainGuard::begin();
        let exhausted = agent
            .recover_reasoning_only_stop(vec![], first, "agent-continuation")
            .await
            .expect_err("the drain must break the continuation immediately");
        crate::shutdown::drain_clear();

        assert_eq!(
            exhausted.final_class,
            crate::retry::FailureClass::Shutdown,
            "a global abort must classify as shutdown, never no_response"
        );
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn llm_call_continuation_success_records_only_resolving_usage() {
        crate::util::test::init_test_stores().await;
        let _policy_guard = install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = std::sync::Arc::new(
            FakeProvider::new()
                .ok_reasoning_only_with_usage("thinking a", Some("stop"), 1_000, 500)
                .ok_with_usage("final answer", 200, 300),
        );
        let provider: std::sync::Arc<dyn crate::Provider> = fake.clone();
        let _provider_guard = install_fake_provider(provider);

        let mut agent = make_agent(vec![]);
        let resp = agent.llm_call().await.expect("continuation must resolve");
        assert_eq!(resp.text_or_empty(), "final answer");
        assert_eq!(
            agent.session.token_length(),
            Some(500),
            "only the resolving continuation response (200 + 300) updates the session length"
        );
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn summarize_continuation_exhaustion_fails_open_without_leaking() {
        crate::util::test::init_test_stores().await;
        let _policy_guard = install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = std::sync::Arc::new(
            FakeProvider::new()
                .ok_reasoning_only("summary thinking", Some("stop"))
                .ok_reasoning_only("summary thinking", Some("stop"))
                .ok_reasoning_only("summary thinking", Some("stop"))
                .ok_reasoning_only("summary thinking", Some("stop")),
        );
        let provider: std::sync::Arc<dyn crate::Provider> = fake.clone();
        let _provider_guard = install_fake_provider(provider);

        let mut agent = make_agent(vec![]);
        let err = agent
            .summarize()
            .await
            .expect_err("continuation must exhaust");
        let rendered = format!("{err:#}");
        assert!(
            rendered.contains("summarization"),
            "fail-open path surfaces the summarization error for maybe_summarize"
        );
        assert!(
            !rendered.contains("summary thinking"),
            "the thinking must never leak into the summarization error"
        );
    }

    #[tokio::test]
    #[serial_test::serial(active_models, provider, drain)]
    async fn post_delivery_summarization_compacts_chat_roles_and_clears_the_length() {
        crate::util::test::init_test_stores().await;
        seed_empty_catalogs();
        let _policy_guard = install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = std::sync::Arc::new(FakeProvider::new().ok("the summary"));
        let provider: std::sync::Arc<dyn crate::Provider> = fake.clone();
        let _provider_guard = install_fake_provider(provider);

        let over_threshold = |role| {
            let mut agent = make_agent_with_role(vec![], role);
            agent
                .session
                .set_token_length(Some(crate::session::SUMMARIZATION_THRESHOLD + 1));
            agent
        };
        let calls = || fake.request_fingerprints.lock().unwrap().len();

        for role in [
            crate::Role::Engineer,
            crate::Role::Analyst,
            crate::Role::Worker,
            crate::Role::Maintainer,
        ] {
            over_threshold(role).maybe_summarize_after_delivery().await;
        }

        // A settled turn is resume-like: the window would drop the just-settled result.
        let mut settled = over_threshold(crate::Role::Assistant);
        settled.turn_state.settled_tool_results = true;
        settled.maybe_summarize_after_delivery().await;

        // A cancelled run never spends a summarization call on itself.
        let mut cancelled = over_threshold(crate::Role::Assistant);
        cancelled.stop.fire(StopReason::Cancelled);
        cancelled.maybe_summarize_after_delivery().await;

        // Going down: no destructive compaction during the drain window.
        let _drain = crate::util::test::DrainGuard::begin();
        over_threshold(crate::Role::Assistant)
            .maybe_summarize_after_delivery()
            .await;
        crate::shutdown::drain_clear();

        assert_eq!(
            calls(),
            0,
            "no excluded role or turn may spend a summarization call"
        );

        for (role, agent_id) in [
            (crate::Role::Assistant, "e2e_post_delivery_assistant"),
            (crate::Role::Manager, "e2e_post_delivery_manager"),
            (crate::Role::Custom, "e2e_post_delivery_custom"),
        ] {
            let mut agent = make_agent_with_role(vec![], role);
            agent.agent_id = agent_id.to_string();
            agent.session.push_messages_unpersisted(&[
                ChatMessage::user("hello"),
                ChatMessage::assistant("hi"),
            ]);
            agent
                .record_session_usage(&crate::ChatResponse {
                    usage: Some(crate::ProviderUsage {
                        input_tokens: Some(crate::session::SUMMARIZATION_THRESHOLD),
                        output_tokens: Some(1),
                        ..crate::ProviderUsage::default()
                    }),
                    ..crate::ChatResponse::default()
                })
                .await;
            assert_eq!(
                reload_token_length(agent_id).await,
                Some(crate::session::SUMMARIZATION_THRESHOLD + 1),
                "the over-limit length is the one the next turn loads"
            );

            let before = calls();
            agent.maybe_summarize_after_delivery().await;
            assert_eq!(
                calls(),
                before + 1,
                "an over-limit {role} session must compact here"
            );
            assert_eq!(
                agent.session.token_length(),
                None,
                "the pre-compaction length must be cleared"
            );
            assert_eq!(
                reload_token_length(agent_id).await,
                None,
                "the next turn must compact nothing again"
            );

            agent.session.push_messages_unpersisted(
                &(0..crate::session::SUMMARIZATION_IMAGE_COUNT)
                    .map(|i| ChatMessage::user(format!("[IMAGE:data:image/jpeg;base64,img{i}]")))
                    .collect::<Vec<_>>(),
            );
            let image_count = session_image_marker_count(agent.session.history());
            assert_eq!(
                summarization_trigger(agent.session.token_length(), image_count),
                Some("image count"),
                "the image trigger must be the one firing here"
            );
            agent.maybe_summarize_after_delivery().await;
            assert_eq!(
                calls(),
                before + 2,
                "an over-image-count {role} session must compact here too"
            );
        }
    }

    #[tokio::test]
    async fn the_first_turn_records_its_provider_once_finalize_creates_the_row() {
        use crate::providers::selection;

        crate::util::test::init_test_stores().await;
        let mut agent = make_agent(vec![]);
        agent.agent_id = "provider-first-turn".into();
        let model = crate::config::CONFIG.role_model(agent.role);
        selection::clear_outages(&model);
        let expected = selection::pick(&model)
            .expect("the default routing pins the default chat model to a provider");

        agent.provider = selection::ProviderSelection::resolve(&model, None);
        assert_eq!(agent.provider.slug(), Some(expected.as_str()));
        agent.persist_provider().await;
        assert_eq!(
            crate::session::store().get_provider(&agent.agent_id).await,
            None,
        );

        agent.session.push_messages_unpersisted(&[
            crate::ChatMessage::user("hi"),
            crate::ChatMessage::assistant("hello"),
        ]);
        agent
            .finalize_session()
            .await
            .expect("finalize persists the unpersisted tail");
        let recorded = crate::session::store()
            .get_provider(&agent.agent_id)
            .await
            .map(|stored| stored.provider);
        // The row is real: remove it, so the shared test store is left as this test found it.
        let _ = crate::session::store().delete(&agent.agent_id).await;
        assert_eq!(
            recorded,
            Some(expected),
            "the first turn's provider must not be lost to the next run's re-selection"
        );
    }

    const IMAGE_REJECTION_BODY: &str = r#"{"error":{"message":"Input image data may contain inappropriate content.","code":"data_inspection_failed","type":"invalid_request_error"}}"#;

    /// The recorded session length, as a fresh turn's session init would load it.
    async fn reload_token_length(agent_id: &str) -> Option<u64> {
        let mut session = crate::session::Session::default();
        session.init(agent_id).await.expect("session init");
        session.token_length()
    }

    /// Empty model catalogs, so the active-models block renders nothing and nothing is fetched.
    fn seed_empty_catalogs() {
        crate::tools::media_catalog::image::seed_cache(Some(std::sync::Arc::new(
            crate::tools::media_catalog::image::ImageCatalog::default(),
        )));
        crate::tools::media_catalog::video::seed_cache(Some(std::sync::Arc::new(
            crate::tools::media_catalog::video::VideoCatalog::default(),
        )));
    }

    #[tokio::test]
    #[serial_test::serial(active_models, provider, drain)] // seeds the process-global catalog caches + process-global fake provider + shutdown drain flag
    async fn rejected_input_image_is_stripped_and_run_continues() {
        crate::util::test::init_test_stores().await;
        seed_empty_catalogs();
        let _policy_guard = install_test_retry_policy(crate::retry::tiny_test_policy());

        let agent_id = "e2e_assistant_image_reject";
        let fake = std::sync::Arc::new(
            FakeProvider::new()
                .err_http(400, IMAGE_REJECTION_BODY)
                .ok("The image was rejected by the provider's content check."),
        );
        let provider: std::sync::Arc<dyn crate::Provider> = fake.clone();
        let _provider_guard = install_fake_provider(provider);

        let mut agent = make_agent_with_role(vec![], crate::Role::Assistant);
        agent.agent_id = agent_id.to_string();
        let resp = agent
            .work(&["[IMAGE:/tmp/photo.png] describe this photo"], false)
            .await
            .expect("the run must not fail wholesale on a rejected input image");
        assert_eq!(
            resp,
            "The image was rejected by the provider's content check."
        );

        let messages = fake.request_messages.lock().unwrap().clone();
        assert_eq!(messages.len(), 2, "rejected attempt + normal-loop retry");
        assert!(
            messages[0].contains("[IMAGE:/tmp/photo.png]"),
            "first request carried the image"
        );
        let retried_user = messages[1]
            .split('\u{0}')
            .next_back()
            .expect("retried request has a user segment");
        assert!(
            !retried_user.contains("[IMAGE:"),
            "retried user message no longer carries the image"
        );
        assert!(
            retried_user.contains("rejected by the provider's content-inspection check"),
            "retried user message carries the explanatory phrase"
        );
        assert!(
            retried_user.contains("Input image data may contain inappropriate content."),
            "phrase embeds the provider reason"
        );

        let history = crate::session::store().load(agent_id).await;
        let last_user = history
            .iter()
            .rev()
            .find(|m| m.role == crate::ChatRole::User)
            .expect("user message exists");
        assert!(
            !last_user.content.contains("[IMAGE:"),
            "rejected image durably removed from the session"
        );
        assert!(
            last_user.content.contains("describe this photo"),
            "user's accompanying text preserved"
        );
        assert_eq!(
            history
                .iter()
                .filter(|m| m.role == crate::ChatRole::User)
                .count(),
            1,
            "no separate notification message was added"
        );
    }

    #[tokio::test]
    #[serial_test::serial(active_models, provider, drain)] // seeds the process-global catalog caches + process-global fake provider + shutdown drain flag
    async fn subsequent_failure_after_strip_takes_normal_failure_path() {
        crate::util::test::init_test_stores().await;
        seed_empty_catalogs();
        let _policy_guard = install_test_retry_policy(crate::retry::tiny_test_policy());

        let agent_id = "e2e_assistant_second_failure";
        let fake = std::sync::Arc::new(
            FakeProvider::new()
                .err_http(400, IMAGE_REJECTION_BODY)
                .err_http(400, IMAGE_REJECTION_BODY),
        );
        let provider: std::sync::Arc<dyn crate::Provider> = fake.clone();
        let _provider_guard = install_fake_provider(provider);

        let mut agent = make_agent_with_role(vec![], crate::Role::Assistant);
        agent.agent_id = agent_id.to_string();
        let result = agent
            .work(&["[IMAGE:/tmp/photo.png] describe this photo"], false)
            .await;
        assert!(
            result.is_err(),
            "a second failure after the strip must fail normally"
        );

        let messages = fake.request_messages.lock().unwrap().clone();
        assert_eq!(
            messages.len(),
            2,
            "exactly one strip, then the normal failure"
        );
        let retried_user = messages[1]
            .split('\u{0}')
            .next_back()
            .expect("retried request has a user segment");
        assert!(
            !retried_user.contains("[IMAGE:"),
            "retried user message is already stripped"
        );

        let history = crate::session::store().load(agent_id).await;
        let last_user = history
            .iter()
            .rev()
            .find(|m| m.role == crate::ChatRole::User)
            .expect("user message exists");
        assert!(!last_user.content.contains("[IMAGE:"));
        assert!(
            last_user
                .content
                .contains("rejected by the provider's content-inspection check"),
            "phrase present after a single strip"
        );
    }

    #[tokio::test]
    #[serial_test::serial(active_models, provider, drain)] // seeds the process-global catalog caches + process-global fake provider + shutdown drain flag
    async fn leaked_control_token_in_a_reply_is_neutralized_and_the_round_continues() {
        crate::util::test::init_test_stores().await;
        seed_empty_catalogs();
        let _policy_guard = install_test_retry_policy(crate::retry::tiny_test_policy());

        let agent_id = "e2e_assistant_leaked_token";
        let mut seed = crate::session::Session::default();
        seed.persist_messages(
            agent_id,
            &[
                ChatMessage::system("role description"),
                ChatMessage::user("what is this?"),
                ChatMessage::assistant("it is an <|image|> token"),
            ],
        )
        .await
        .unwrap();

        let fake = std::sync::Arc::new(
            FakeProvider::new()
                .err(
                    crate::retry::FailureClass::ContentRejection,
                    "Input data may not contain model control tokens.",
                )
                .ok("Recovered: the token is gone."),
        );
        let provider: std::sync::Arc<dyn crate::Provider> = fake.clone();
        let _provider_guard = install_fake_provider(provider);

        let mut agent = make_agent_with_role(vec![], crate::Role::Assistant);
        agent.agent_id = agent_id.to_string();
        let resp = agent
            .work(&["and now?"], false)
            .await
            .expect("a leaked token must not fail the run wholesale");
        assert_eq!(resp, "Recovered: the token is gone.");

        let messages = fake.request_messages.lock().unwrap().clone();
        assert_eq!(messages.len(), 2, "refused attempt + normal-loop retry");
        assert!(
            messages[0].contains("<|image|>"),
            "the refused request still carried the token"
        );
        assert!(
            !messages[1].contains("<|"),
            "the retried request carries no token at all"
        );

        let history = crate::session::store().load(agent_id).await;
        assert!(
            history.iter().all(|m| !m.content.contains("<|")),
            "the token is durably gone from the session: {history:?}"
        );
        assert!(
            history
                .iter()
                .any(|m| m.content.contains(crate::util::control_token::PLACEHOLDER)),
            "the reply is preserved with the placeholder in the token's place"
        );
    }

    #[tokio::test]
    async fn leaked_token_in_the_unpersisted_tail_keeps_the_original_failure() {
        crate::util::test::init_test_stores().await;

        let agent_id = "e2e_assistant_leaked_token_tail";
        let mut agent = make_agent_with_role(vec![], crate::Role::Assistant);
        agent.agent_id = agent_id.to_string();
        // Memory only: `push_messages_unpersisted` is the path a failed store append takes.
        agent.session.push_messages_unpersisted(&[
            ChatMessage::system("role description"),
            ChatMessage::assistant("it is an <|image|> token"),
        ]);

        let inner = anyhow::anyhow!("Input data may not contain model control tokens.");
        let exhausted = crate::retry::RetryExhausted::with_last_raw(
            vec![crate::retry::RetryFailureRecord::new_simple(
                crate::retry::FailureClass::ContentRejection,
                &inner,
                None,
            )],
            crate::retry::FailureClass::ContentRejection,
            None,
        );

        assert!(
            !agent.neutralize_leaked_control_tokens(&exhausted).await,
            "an unpersisted tail is a no-op, so the loop must not continue"
        );
        assert_eq!(
            agent.session.history()[1].content,
            "it is an <|image|> token",
            "in-memory history untouched"
        );
        assert!(
            crate::session::store().load(agent_id).await.is_empty(),
            "nothing was written for a tail the store never saw"
        );
    }

    #[test]
    fn summarization_trigger_decides_reason() {
        use crate::session::{SUMMARIZATION_IMAGE_COUNT, SUMMARIZATION_THRESHOLD};
        let just_below = SUMMARIZATION_IMAGE_COUNT - 1;
        assert_eq!(summarization_trigger(None, just_below), None);
        assert_eq!(
            summarization_trigger(None, SUMMARIZATION_IMAGE_COUNT),
            Some("image count")
        );
        assert_eq!(
            summarization_trigger(Some(SUMMARIZATION_THRESHOLD), 0),
            None
        );
        assert_eq!(
            summarization_trigger(Some(SUMMARIZATION_THRESHOLD + 1), 0),
            Some("token threshold")
        );
        assert_eq!(
            summarization_trigger(Some(SUMMARIZATION_THRESHOLD + 1), SUMMARIZATION_IMAGE_COUNT,),
            Some("token threshold")
        );
        assert_eq!(summarization_trigger(Some(1), just_below), None);
        assert_eq!(
            summarization_trigger(Some(1), SUMMARIZATION_IMAGE_COUNT),
            Some("image count")
        );
    }

    #[tokio::test]
    async fn commit_tool_results_dedups_identical_reads_in_same_round() {
        crate::util::test::init_test_stores().await;

        let mut agent = make_agent(vec![]);

        let tool_calls = vec![
            ToolCall {
                id: "callA".into(),
                name: "read".into(),
                arguments: serde_json::json!({"path": "a.png"}),
            },
            ToolCall {
                id: "callB".into(),
                name: "read".into(),
                arguments: serde_json::json!({"path": "a.png"}),
            },
        ];
        let outcomes = vec![
            ToolExecutionOutcome {
                output: "Read image file /a.png (PNG).".into(),
                success: true,
                image_payloads: vec![ImagePayload {
                    path: "/a.png".into(),
                    data_uri: "data:image/jpeg;base64,same".into(),
                    picture_size: (1, 1),
                    copy_size: (1, 1),
                    format: "PNG".into(),
                    recovery_note: None,
                    note: None,
                    source: crate::tools::ImagePayloadSource::Read,
                }],
                text_is_content: false,
                preserve_text: false,
                suspended: false,
                ends_turn: false,
            },
            ToolExecutionOutcome {
                output: "Read image file /a.png (PNG).".into(),
                success: true,
                image_payloads: vec![ImagePayload {
                    path: "/a.png".into(),
                    data_uri: "data:image/jpeg;base64,same".into(),
                    picture_size: (1, 1),
                    copy_size: (1, 1),
                    format: "PNG".into(),
                    recovery_note: None,
                    note: None,
                    source: crate::tools::ImagePayloadSource::Read,
                }],
                text_is_content: false,
                preserve_text: false,
                suspended: false,
                ends_turn: false,
            },
        ];

        agent
            .commit_tool_results(&tool_calls, outcomes)
            .await
            .expect("commit_tool_results must succeed");

        let history = agent.session.history();
        let image_users: Vec<&str> = history
            .iter()
            .filter(|m| {
                m.role == crate::ChatRole::User
                    && m.content.contains("[IMAGE:data:image/jpeg;base64,same]")
            })
            .map(|m| m.content.as_str())
            .collect();
        assert_eq!(
            image_users.len(),
            1,
            "identical reads in one round inject exactly once, got: {image_users:?}"
        );

        let tool_results: Vec<String> = history
            .iter()
            .filter(|m| m.role == crate::ChatRole::Tool)
            .map(|m| {
                let v: serde_json::Value =
                    serde_json::from_str(&m.content).expect("tool result is valid JSON");
                crate::util::json::get_str(&v, "content")
                    .expect("tool result has content")
                    .to_string()
            })
            .collect();
        assert_eq!(tool_results.len(), 2, "two tool results persisted");
        assert!(
            tool_results[0].contains("attached to the conversation as a native image")
                && !tool_results[0].contains("already"),
            "first read claims a fresh attachment: {tool_results:?}"
        );
        assert!(
            tool_results[1].contains("already in the conversation"),
            "second read returns a reference: {tool_results:?}"
        );
    }

    #[tokio::test]
    async fn commit_tool_results_derives_generated_image_and_tags_it() {
        crate::util::test::init_test_stores().await;

        let dir = tempfile::TempDir::new().expect("tempdir");
        let png_path = dir.path().join("generated.png");
        std::fs::write(&png_path, crate::util::test::noisy_png(4, 4)).expect("write png");
        let abs = std::fs::canonicalize(&png_path).expect("canonicalize");

        let tool = Box::new(MediaTestTool {
            name: "media_probe",
            output: String::new(),
        }) as Box<dyn Tool>;
        let mut agent = make_agent(vec![tool]);

        let marker = format!("[IMAGE:{}]", abs.display());
        let tool_calls = vec![ToolCall {
            id: "callgen".into(),
            name: "media_probe".into(),
            arguments: serde_json::json!({}),
        }];
        let outcomes = vec![ToolExecutionOutcome {
            output: marker.clone(),
            success: true,
            image_payloads: Vec::new(),
            text_is_content: false,
            preserve_text: false,
            suspended: false,
            ends_turn: false,
        }];

        agent
            .commit_tool_results(&tool_calls, outcomes)
            .await
            .expect("commit_tool_results must succeed");

        let history = agent.session.history();
        // The derived image is injected as a synthetic user message AFTER the tool result.
        let image_users: Vec<&str> = history
            .iter()
            .filter(|m| {
                m.role == crate::ChatRole::User
                    && m.content.contains("[IMAGE:data:image/jpeg;base64,")
            })
            .map(|m| m.content.as_str())
            .collect();
        assert_eq!(
            image_users.len(),
            1,
            "generated image injected once: {image_users:?}"
        );
        assert!(
            image_users[0]
                .starts_with("<injected-tool-result-image>\n[IMAGE:data:image/jpeg;base64,"),
            "injected image carries the provenance tag: {image_users:?}"
        );

        // The tool-result uses the Generated verb, not "Read".
        let tool_results: Vec<String> = history
            .iter()
            .filter(|m| m.role == crate::ChatRole::Tool)
            .map(|m| {
                let v: serde_json::Value =
                    serde_json::from_str(&m.content).expect("tool result JSON");
                crate::util::json::get_str(&v, "content")
                    .expect("content")
                    .to_string()
            })
            .collect();
        assert_eq!(tool_results.len(), 1);
        assert!(
            tool_results[0].starts_with("Generated image file"),
            "generated annotation: {tool_results:?}"
        );
        assert!(
            !tool_results[0].starts_with("Read image file"),
            "must not be a Read annotation: {tool_results:?}"
        );
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn complete_pending_tool_calls_never_binds_a_job_older_than_its_frame() {
        let fake = std::sync::Arc::new(crate::util::test::FakeProvider::new());
        let _seam = crate::util::test::install_retry_seam_dyn(fake.clone());
        crate::util::test::init_test_stores().await;
        let ws = crate::workspace::test_ws("/tmp/test_ws_frame_window");
        let pin = "frame_window_pin";
        let conn = &crate::session::store().conn;

        let mut session = Session::default();
        let frame = assistant_replay_payload(
            Some(""),
            &[crate::ToolCall {
                id: "call_worker_now".to_string(),
                name: "send".to_string(),
                arguments: serde_json::json!({"message": "the new task", "addressee": "worker"}),
            }],
            None,
        )
        .to_string();
        session
            .persist_messages(
                pin,
                &[
                    ChatMessage::user("code the new task"),
                    ChatMessage::assistant(frame),
                ],
            )
            .await
            .unwrap();

        crate::jobs::spawn_job(
            conn,
            "stale_frame_job",
            "the old task",
            &ws.name,
            "caller-user",
            "telegram",
            crate::Role::Engineer,
            &[crate::jobs::NewAgent {
                agent_id: "stale_frame_job_worker".to_string(),
                kind: crate::jobs::AgentKind::Worker,
                idx: Some(0),
                task: "the old task".to_string(),
            }],
            &crate::jobs::SpawnChild::Implement,
            crate::jobs::Dispatch {
                caller: Some(pin),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        crate::jobs::write_agent_outcome(
            conn,
            "stale_frame_job",
            "stale_frame_job_worker",
            crate::outcome::Outcome::Done,
            Some("STALE_RESULT"),
        )
        .await
        .unwrap();
        conn.execute(
            "UPDATE jobs SET created_at = '2024-01-01T00:00:00+00:00' WHERE id = 'stale_frame_job'",
            crate::db::params![],
        )
        .await
        .unwrap();

        let mut agent = make_agent_on(vec![], pin, ws);
        agent.session = session;
        let settled = agent.complete_pending_tool_calls().await.unwrap();
        assert!(settled, "the call settles a result of its own");

        let mut per_call: std::collections::HashMap<String, String> =
            std::collections::HashMap::new();
        for msg in agent.session.history() {
            if msg.role != crate::ChatRole::Tool {
                continue;
            }
            let payload: crate::ToolResultPayload = serde_json::from_str(&msg.content).unwrap();
            per_call.insert(payload.tool_call_id, payload.content);
        }
        let content = per_call.get("call_worker_now").expect("the call settles");
        assert!(
            !content.contains("STALE_RESULT"),
            "the earlier frame's report must never become this call's result: {content}"
        );

        let jobs = conn
            .query(
                "SELECT id FROM jobs WHERE caller_agent_id = ?1 AND status = 'launched'",
                crate::db::params![pin],
            )
            .await
            .unwrap();
        assert!(
            jobs.is_empty(),
            "the pre-frame row is abandoned with the settle, not left for a later call"
        );
    }

    /// A spill file owned by a test-only agent and a run tracker with one name; hold the dir.
    async fn seed_run_owned_state(
        agent_id: &str,
    ) -> (
        tempfile::TempDir,
        std::path::PathBuf,
        std::sync::Arc<crate::tools::chrome::ChromeRunSessions>,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let spill = dir.path().join("spill.txt");
        std::fs::write(&spill, "spilled output").unwrap();
        CURRENT_TOOL_AGENT_ID
            .scope(Some(agent_id.to_string()), async {
                crate::tools::shell::record_spill_owner(spill.clone());
            })
            .await;
        let sessions = crate::tools::chrome::ChromeRunSessions::for_run(agent_id);
        sessions.track(&format!("{}default", sessions.namespace()));
        (dir, spill, sessions)
    }

    #[tokio::test]
    #[serial_test::serial(chrome_release)]
    async fn run_end_guard_cleans_up_a_dropped_run() {
        let agent_id = format!("run-end-guard-{:016x}", rand::random::<u64>());
        let (_dir, spill, sessions) = seed_run_owned_state(&agent_id).await;
        chrome_release::clear_pending_releases();
        // The hand-off persists its record, and this test has no store of its own.
        let _no_store = chrome_release::no_release_store();

        drop(RunEndCleanup::new(
            agent_id,
            std::sync::Arc::clone(&sessions),
        ));

        assert!(!spill.exists(), "the run's spill file is reclaimed");
        assert_eq!(
            chrome_release::pending_names_and_attempts(),
            vec![(vec![format!("{}default", sessions.namespace())], 0)],
            "the ended run handed its session over for release"
        );
        chrome_release::clear_pending_releases();
    }

    #[tokio::test]
    #[serial_test::serial(chrome_release)]
    async fn an_ended_run_hands_its_sessions_over_and_holds_only_a_resumed_run() {
        use crate::tools::chrome_release::RELEASE_HOLD_REDRIVEN_RUN;

        chrome_release::clear_pending_releases();
        let _no_store = chrome_release::no_release_store();
        let cut_id = format!("run-end-keep-{:016x}", rand::random::<u64>());
        let (_cut_dir, _cut_spill, cut_sessions) = seed_run_owned_state(&cut_id).await;
        let mut cut = RunEndCleanup::new(cut_id, std::sync::Arc::clone(&cut_sessions));
        cut.ended("drain");
        drop(cut);
        assert!(
            chrome_release::pending_release_delays()[0]
                >= RELEASE_HOLD_REDRIVEN_RUN.saturating_sub(std::time::Duration::from_secs(5)),
            "a run the daemon cut off holds its release back for its resumed segment"
        );

        chrome_release::clear_pending_releases();
        let pause_id = format!("run-end-pause-{:016x}", rand::random::<u64>());
        let (_pause_dir, _pause_spill, paused_sessions) = seed_run_owned_state(&pause_id).await;
        let mut paused = RunEndCleanup::new(pause_id, std::sync::Arc::clone(&paused_sessions));
        paused.ended("pause");
        drop(paused);
        assert!(
            chrome_release::pending_release_delays()[0]
                >= RELEASE_HOLD_REDRIVEN_RUN.saturating_sub(std::time::Duration::from_secs(5)),
            "a run frozen by a workspace pause resumes at unpause under its own id"
        );

        chrome_release::clear_pending_releases();
        let final_id = format!("run-end-release-{:016x}", rand::random::<u64>());
        let (_dir, _spill, sessions) = seed_run_owned_state(&final_id).await;
        let mut ended = RunEndCleanup::new(final_id, std::sync::Arc::clone(&sessions));
        ended.ended("transport");
        drop(ended);
        assert!(
            chrome_release::pending_release_delays()[0] < std::time::Duration::from_secs(1),
            "an end that is final releases at once"
        );
        chrome_release::clear_pending_releases();
    }

    struct UrgentTestTool {
        tool_name: &'static str,
        result: String,
        started: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    }

    #[async_trait]
    impl Tool for UrgentTestTool {
        fn name(&self) -> &'static str {
            self.tool_name
        }

        fn description(&self) -> String {
            "test".into()
        }

        fn parameters_schema(&self) -> serde_json::Value {
            serde_json::json!({})
        }

        fn side_effects(&self, _args: &serde_json::Value) -> bool {
            false
        }

        async fn execute(
            &self,
            _ws: &crate::Workspace,
            _args: serde_json::Value,
        ) -> anyhow::Result<String> {
            match &self.started {
                Some(started) => {
                    started.store(true, std::sync::atomic::Ordering::SeqCst);
                    std::future::pending().await
                }
                None => Ok(self.result.clone()),
            }
        }
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn urgent_interrupt_records_the_phrase_and_returns_no_reply() {
        crate::util::test::init_test_stores().await;
        let started = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let fake = std::sync::Arc::new(FakeProvider::new().ok_text_and_tool_calls(
            "",
            &[
                ("quick", serde_json::json!({})),
                ("hang", serde_json::json!({})),
            ],
        ));
        let _provider_guard = install_fake_provider(fake);
        let mut agent = make_agent_with_role(
            vec![
                Box::new(UrgentTestTool {
                    tool_name: "quick",
                    result: "the sibling's own result".into(),
                    started: None,
                }),
                Box::new(UrgentTestTool {
                    tool_name: "hang",
                    result: String::new(),
                    started: Some(std::sync::Arc::clone(&started)),
                }),
            ],
            crate::Role::Engineer,
        );
        agent.agent_id = "e2e_urgent_interrupt".to_string();
        let interrupt = agent.stop.interrupt_token();
        let turn = tokio::spawn(async move {
            let answer = agent.work(&["do two things"], false).await;
            (agent, answer)
        });
        while !started.load(std::sync::atomic::Ordering::SeqCst) {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        interrupt.cancel();

        let (agent, answer) = turn.await.expect("the turn task must not panic");
        assert_eq!(
            answer.expect("an interrupted turn is not a failure"),
            "",
            "the turn hands back no reply: nothing is delivered"
        );
        assert!(
            agent.turn_state.interrupted,
            "the router must skip delivery for this turn"
        );
        assert!(!agent.is_cancelled(), "the interrupt is not a cancellation");

        let history = agent.session.history().to_vec();
        let results: Vec<String> = history
            .iter()
            .filter(|message| message.role == crate::ChatRole::Tool)
            .map(|message| {
                let payload: serde_json::Value =
                    serde_json::from_str(&message.content).expect("tool result is JSON");
                crate::util::json::get_str(&payload, "content")
                    .expect("tool result has content")
                    .to_string()
            })
            .collect();
        assert_eq!(results.len(), 2, "every call of the cut round has a result");
        assert_eq!(
            results[0], "the sibling's own result",
            "a call that had already returned keeps its real result"
        );
        assert_eq!(
            history.last().map(|message| message.content.as_str()),
            Some("interrupted by the user"),
            "the phrase is the session's whole record of the interruption"
        );
        assert!(
            agent.session.pending_tool_frame().is_none(),
            "no call is left dangling for a later turn to replay"
        );
    }

    async fn seed_launched_round(session: &str, job_id: &str) {
        crate::jobs::spawn_job(
            &crate::session::store().conn,
            job_id,
            "the round's task",
            "round_wait_ws",
            "caller-user",
            "gui",
            crate::Role::Engineer,
            &[crate::jobs::NewAgent {
                agent_id: format!("{job_id}_analyst"),
                kind: crate::jobs::AgentKind::Analyst,
                idx: Some(0),
                task: "the round's task".to_string(),
            }],
            &crate::jobs::SpawnChild::Analyze,
            crate::jobs::Dispatch {
                target: Some(session),
                ..Default::default()
            },
        )
        .await
        .expect("seed the launched round");
    }

    async fn queue_result(session: &str, job_id: &str, content: &str) {
        if !job_row_exists(job_id).await {
            seed_launched_round(session, job_id).await;
        }
        crate::jobs::complete_durable_job(
            job_id,
            result_envelope(job_id, content),
            crate::agent::message_router::MessageKind::AnalyzeToolResult,
            crate::Role::Engineer,
            "caller-user",
            "gui",
            "round_wait_ws",
            None,
            Some(session),
            None,
            false,
        )
        .await;
    }

    fn result_envelope(job_id: &str, content: &str) -> String {
        crate::tools::build_async_result_envelope(
            job_id,
            &Ok(content.to_string()),
            "analyze-tool-result",
            None,
        )
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_waiting_session_answers_with_the_result_it_waited_for() {
        crate::util::test::init_test_stores().await;
        let fake = std::sync::Arc::new(
            FakeProvider::new()
                .ok("first answer")
                .ok("second answer")
                .ok("third answer")
                .ok("fourth answer"),
        );
        let _seam = crate::util::test::install_retry_seam_dyn(fake.clone());
        for (session, job_id, expected) in [
            (
                "ticket_waits_1_engineer",
                "waited_result_1",
                "second answer",
            ),
            ("maintainer_waits_ws", "waited_result_2", "fourth answer"),
        ] {
            queue_result(session, job_id, "the round's findings").await;

            let mut agent = make_agent_on(
                vec![],
                session,
                crate::workspace::test_ws("/tmp/test_ws_round_wait"),
            );
            let first = agent.work(&["answer me"], false).await;
            let answer = agent
                .run_with_rounds(first)
                .await
                .expect("the wait ends in an answer");

            assert_eq!(
                answer, expected,
                "{session}: the delivered result's turn is the run's answer"
            );
            assert!(
                !pending_row_exists(job_id).await,
                "{session}: the delivered result's row goes with the turn that consumed it"
            );
        }
        assert_eq!(
            fake.request_fingerprints.lock().unwrap().len(),
            4,
            "each session's first turn and its delivered one called the model"
        );
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn an_answer_is_withheld_while_a_launched_round_is_outstanding() {
        crate::util::test::init_test_stores().await;
        let session = "ticket_withholds_1_engineer";
        let fake = std::sync::Arc::new(FakeProvider::new().ok("first answer").ok("second answer"));
        let _seam = crate::util::test::install_retry_seam_dyn(fake.clone());
        seed_launched_round(session, "outstanding_round").await;
        queue_result(session, "outstanding_round", "the round's findings").await;

        let mut agent = make_agent_on(
            vec![],
            session,
            crate::workspace::test_ws("/tmp/test_ws_round_wait_withheld"),
        );
        let first = agent.work(&["answer me"], false).await;
        let answer = agent.run_with_rounds(first).await;

        assert_eq!(
            answer.expect("the wait ends in an answer"),
            "second answer",
            "the answer is the delivered turn's, never the withheld one"
        );
        assert_eq!(fake.request_fingerprints.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_result_already_in_the_conversation_is_not_injected_twice() {
        crate::util::test::init_test_stores().await;
        let session = "ticket_appended_1_engineer";
        let fake = std::sync::Arc::new(FakeProvider::new());
        let _seam = crate::util::test::install_retry_seam_dyn(fake.clone());
        queue_result(session, "appended_round", "the round's findings").await;
        for message in [
            result_envelope("appended_round", "the round's findings"),
            "Implement ticket Appended".to_string(),
        ] {
            crate::util::test::seed_session_row(
                &crate::session::store().conn,
                session,
                "user",
                &message,
            )
            .await;
        }

        let mut agent = make_agent_on(
            vec![],
            session,
            crate::workspace::test_ws("/tmp/test_ws_round_wait_appended"),
        );
        let answer = agent
            .run_with_rounds(Ok("first answer".to_string()))
            .await
            .expect("the settled result closes the run with the answer it already had");

        assert_eq!(answer, "first answer");
        assert!(
            fake.request_fingerprints.lock().unwrap().is_empty(),
            "the result is never handed to a turn a second time"
        );
        assert!(
            !pending_row_exists("appended_round").await,
            "its row is settled with it"
        );
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_ticket_that_left_its_phase_ends_the_wait_and_cancels_its_rounds() {
        // The board is shared: a concurrent claim must not pick this test's ticket up mid-wait.
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let store = crate::pipeline::board::store();
        let ws = crate::util::test::create_test_workspace(
            "/tmp/test_ws_round_wait_ended",
            "round_wait_ended_ws",
        )
        .await;
        let ticket_id = crate::util::test::make_ticket(
            store,
            &ws,
            "Ended",
            crate::pipeline::board::TicketPhase::InDevelopment,
        )
        .await;
        let session = crate::jobs::session_pin_id(&ticket_id, crate::Role::Engineer.as_str());
        seed_launched_round(&session, "ended_round_running").await;
        queue_result(&session, "ended_round_finished", "stale findings").await;

        let mut snapshot = crate::util::test::expect_ticket(store, &ticket_id).await;
        snapshot.phase = crate::pipeline::board::TicketPhase::Verification;
        let mut agent = make_agent_on(vec![], &session, ws);
        agent.work = crate::work_unit::WorkUnit::of_ticket(std::sync::Arc::new(snapshot));

        let answer = agent.run_with_rounds(Ok("first answer".to_string())).await;

        assert!(
            answer.is_err(),
            "a stage that left its phase closes no answer"
        );
        assert!(
            !job_row_exists("ended_round_running").await,
            "the ended stage's running round is cancelled with it"
        );
        assert!(
            !pending_row_exists("ended_round_finished").await,
            "the ended stage's queued result goes with it"
        );
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_paused_workspace_suspends_the_wait_and_keeps_its_round() {
        crate::util::test::init_management_test_stores().await;
        let ws = crate::util::test::create_test_workspace(
            "/tmp/test_ws_round_wait_paused",
            "round_wait_paused_ws",
        )
        .await;
        let session = "ticket_paused_1_engineer";
        seed_launched_round(session, "paused_round").await;
        queue_result(session, "paused_queued", "the round's findings").await;
        crate::workspace::store()
            .set_paused(&ws.name, true)
            .await
            .expect("pause the workspace");

        let mut agent = make_agent_on(vec![], session, ws.clone());
        let answer = agent.run_with_rounds(Ok("first answer".to_string())).await;

        assert!(
            answer.as_ref().err().is_some_and(crate::launch::is_paused),
            "a pause suspends the wait instead of closing or failing it"
        );
        assert!(
            job_row_exists("paused_round").await,
            "a suspended wait keeps the round it is waiting for"
        );
        assert!(
            pending_row_exists("paused_queued").await,
            "a suspended wait keeps the result it has not delivered yet"
        );
        crate::workspace::store()
            .set_paused(&ws.name, false)
            .await
            .expect("unpause the workspace");
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_drain_suspends_the_wait_without_ending_the_stage() {
        crate::util::test::init_test_stores().await;
        crate::shutdown::drain_clear();
        let session = "ticket_drained_1_engineer";
        seed_launched_round(session, "drained_round").await;

        crate::shutdown::drain_begin();
        let mut agent = make_agent_on(
            vec![],
            session,
            crate::workspace::test_ws("/tmp/test_ws_round_wait_drained"),
        );
        let answer = agent.run_with_rounds(Ok("first answer".to_string())).await;
        crate::shutdown::drain_clear();

        assert!(
            answer
                .as_ref()
                .err()
                .is_some_and(|e| e.downcast_ref::<crate::launch::StageStopped>().is_some()),
            "a drain suspends the wait instead of ending the stage"
        );
        assert!(
            job_row_exists("drained_round").await,
            "a drain does not end the stage: its round is kept for the continuation"
        );
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_drain_that_cut_a_turn_suspends_the_stage() {
        crate::util::test::init_test_stores().await;
        crate::shutdown::drain_clear();
        let session = "ticket_drained_turn_engineer";
        seed_launched_round(session, "drained_turn_round").await;

        crate::shutdown::drain_begin();
        let mut agent = make_agent_on(
            vec![],
            session,
            crate::workspace::test_ws("/tmp/test_ws_round_wait_drained_turn"),
        );
        let answer = agent
            .run_with_rounds(Err(anyhow::anyhow!("the turn was cut by the drain")))
            .await;
        crate::shutdown::drain_clear();

        assert!(
            answer
                .as_ref()
                .err()
                .is_some_and(|e| e.downcast_ref::<crate::launch::StageStopped>().is_some()),
            "a turn the drain cut suspends the stage"
        );
        assert!(
            job_row_exists("drained_turn_round").await,
            "the stage keeps its round instead of cancelling it"
        );
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn the_wait_releases_the_folder_hold_and_takes_it_back() {
        crate::util::test::init_test_stores().await;
        let ws =
            crate::workspace::test_ws_named("/tmp/test_ws_round_wait_hold", "round_wait_hold_ws");
        let session = "ticket_hold_1_engineer";
        let fake = std::sync::Arc::new(FakeProvider::new().ok("second answer"));
        let _seam = crate::util::test::install_retry_seam_dyn(fake);
        seed_launched_round(session, "hold_round").await;

        let mut agent = make_agent_on(vec![], session, ws.clone());
        agent.generation = crate::util::test::register_running_agent(
            session,
            crate::Role::Engineer,
            &ws,
            None,
            None,
        );
        let holds_folder = || {
            crate::agent::registry::AGENT_REGISTRY
                .list()
                .into_iter()
                .find(|handle| handle.agent_id == session)
                .map(|handle| handle.holds_folder)
        };
        assert_eq!(holds_folder(), Some(true), "a writing run holds the folder");

        let waiting = tokio::spawn(async move {
            let answer = agent.run_with_rounds(Ok("first answer".to_string())).await;
            (agent, answer)
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while holds_folder() != Some(false) {
            assert!(
                std::time::Instant::now() < deadline,
                "the wait never released the folder"
            );
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }

        queue_result(session, "hold_round", "the round's findings").await;
        let (agent, answer) = waiting.await.expect("the wait task must not panic");
        assert_eq!(answer.expect("the wait ends in an answer"), "second answer");
        assert_eq!(
            holds_folder(),
            Some(true),
            "the hold is taken back once the wait ends"
        );
        drop(agent);
    }
}
