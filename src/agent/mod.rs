//! One agent's turn: from the rows drained for its conversation to a finalized session through
//! every tool round in between, plus the role/toolset metadata a turn is built from
//! (`run_conversation_turn`). Submodules own what a running agent reads and publishes (`role`,
//! `registry`, `frame`, `conversation_loop`), the code engines (`run_engine`, `chain_engine`), the
//! deep-research machinery (`research`) and the shared reasoning-only continuation (`continuation`)
//! — not the conversation store of [`crate::session`].

use std::sync::Arc;
use std::time::Instant;

use anyhow::Context;
use tracing::Instrument;

use crate::providers::reasoning::assistant_replay_payload;
use crate::session::Session;
use crate::stop::StopReason;
use crate::tools::custom::AccountTools;
use crate::tools::{ImagePayload, ToolExecutionOutcome, find_tool, format_tool_failure_feedback};
use crate::util::UnwrapPoison;
use crate::{Agent, ChatMessage, ChatRequest, ChatResponse, Tool, ToolCall};

pub(crate) mod chain_engine;
pub(crate) mod continuation;
pub(crate) mod conversation_loop;
pub(crate) mod extraction;
pub(crate) mod frame;
pub(crate) mod live_state;
pub mod maintainer;
pub mod registry;
pub(crate) mod research;
pub(crate) mod role;
pub(crate) mod run_engine;
pub(crate) mod skills;

/// Synchronous read of [`CURRENT_TOOL_USER_NAME`].
pub(crate) fn tool_user_name() -> String {
    CURRENT_TOOL_USER_NAME
        .try_with(String::clone)
        .unwrap_or_default()
}

/// The role this turn runs as, named the way a person names it: a custom role's OWN name, a
/// built-in role's token otherwise; `custom` is never reported. Empty outside an agent run.
pub(crate) fn tool_role_name() -> String {
    if let Some(conv) = CURRENT_TOOL_CONVERSATION
        .try_with(std::clone::Clone::clone)
        .ok()
        .flatten()
    {
        return conv.role_label();
    }
    CURRENT_TOOL_AGENT_TRACKING
        .try_with(|tracking| tracking.as_ref().map(|tracking| tracking.role.clone()))
        .unwrap_or(None)
        .unwrap_or_default()
}

/// The role label usage accounting attributes a call to: an explicit automation override, else
/// [`tool_role_name`].
pub(crate) fn tool_usage_role() -> String {
    CURRENT_USAGE_ROLE
        .try_with(Option::clone)
        .ok()
        .flatten()
        .unwrap_or_else(tool_role_name)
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

/// Synchronous read of [`CURRENT_TOOL_CONVERSATION`]: the conversation a tool call runs in. Tools
/// that dispatch work read it before their `tokio::spawn` boundary.
pub(crate) fn tool_conversation() -> Option<crate::conversations::Conversation> {
    CURRENT_TOOL_CONVERSATION
        .try_with(std::clone::Clone::clone)
        .unwrap_or(None)
}

pub(crate) fn tool_output_dir() -> Option<std::path::PathBuf> {
    CURRENT_TOOL_OUTPUT_DIR
        .try_with(std::clone::Clone::clone)
        .unwrap_or(None)
}

/// Synchronous read of [`CURRENT_TOOL_WORKSPACES`]: the workspace keys whose folders anchor a
/// call's outbound media markers. Empty outside an agent run.
pub(crate) fn tool_workspaces() -> Vec<String> {
    CURRENT_TOOL_WORKSPACES
        .try_with(std::clone::Clone::clone)
        .unwrap_or_default()
}

// Set once per tool batch (per `execute_tool_group` round), not per individual tool `execute()`,
// and read synchronously — before any `tokio::spawn` boundary when the value must cross one.
// Background agents (management, maintainer, workspace) fall back to an empty string.
tokio::task_local! {
    pub(crate) static CURRENT_TOOL_USER_NAME: String;
    pub(crate) static CURRENT_TOOL_CHANNEL: String;
    /// Whether THIS call is the command line's own — `mahbot agents send …` in the instance
    /// with no agent session behind it. Set ONLY by [`crate::cli::instance`]; never inferred from
    /// values a call carries, since other executors carry the same ones.
    pub(crate) static CURRENT_TOOL_COMMAND_LINE: bool;
    /// The caller's work — the DIRECT PARENT INVOCATION, with its label and ticket snapshot — so
    /// tools that spawn sub-agents (`agents`) land in the caller's active group on the Agents page.
    pub(crate) static CURRENT_TOOL_WORK: crate::work_unit::WorkUnit;
    /// The caller's background shell session registry, so the shell tool (Full roles only)
    /// registers sessions that are force-killed when the agent drops. `None` outside an agent run.
    pub(crate) static CURRENT_TOOL_BACKGROUND_SESSIONS:
        Option<std::sync::Arc<crate::tools::shell::BackgroundSessions>>;
    /// The caller's id, so the shell tool attributes its spill files to it; `None` outside a run.
    pub(crate) static CURRENT_TOOL_AGENT_ID: Option<String>;
    pub(crate) static CURRENT_TOOL_AGENT_TRACKING:
        Option<crate::agent::registry::AgentTracking>;
    /// The conversation the tool call runs in, so a tool dispatching work carries its identity
    /// (kind, role, account, folder) across the spawn boundary.
    pub(crate) static CURRENT_TOOL_CONVERSATION: Option<crate::conversations::Conversation>;
    /// Usage-accounting role override for a call with no agent turn behind it (an automation
    /// trigger), so diagnostics attribution stays unchanged.
    pub(crate) static CURRENT_USAGE_ROLE: Option<String>;
    /// Where a command-line call's produced files must land — set ONLY by [`crate::cli::instance`].
    /// `None` means the tool's own workspace directory.
    pub(crate) static CURRENT_TOOL_OUTPUT_DIR: Option<std::path::PathBuf>;
    /// The workspace keys whose folders anchor a tool call's outbound media markers.
    pub(crate) static CURRENT_TOOL_WORKSPACES: Vec<String>;
}

/// Tool rounds in one run before a mid-run compaction and round-counter restart.
///
/// A tool round is the LLM call(s) that returned tool calls plus execution and commit of that
/// group. The counter increments only after a committed group; the final-answer call and the
/// image-rejection and control-token repair `continue`s do not. There is no hard round limit: the
/// run compacts, restarts the counter, and continues.
///
/// **DO NOT REDUCE without benchmarking against real ticket tool-round distributions.** 1000 is
/// deliberate: legitimate work consumes hundreds of rounds before this restart fires.
const MIDRUN_COMPACTION_ROUNDS: usize = 1000;

/// Tool rounds skipped after a failed mid-run compaction before it is tried again, so a failure
/// does not re-fire a full-context summary call on every round.
const MIDRUN_COMPACTION_COOLDOWN_ROUNDS: usize = 50;

/// Retry-exhaustion marker carried by the context of an exhausted `llm_call`/`summarize`.
const RETRY_EXHAUSTION_MARKER: &str = "exhausted retry budget";

/// Attempts for the summarization call when the model answers with a tool call instead of a summary
/// — re-sent verbatim, so attempts stay byte-identical and the call is never executed.
const SUMMARIZE_ATTEMPTS: u32 = 3;

/// Boxed future returned by [`Agent::complete_pending_tool_calls`]: naming the box keeps the async
/// future `Send` for the agent's spawned caller.
type CompletePendingToolCallsFuture<'a> =
    std::pin::Pin<Box<dyn std::future::Future<Output = anyhow::Result<bool>> + Send + 'a>>;

/// Count DISTINCT data-URI image markers in the session's user messages — the second compaction
/// trigger. The `data:image/` pre-gate keeps the scan cheap and is a deliberate superset.
fn session_image_marker_count(history: &[ChatMessage]) -> usize {
    crate::session::image_cap::user_image_values(history)
        .filter(|value| crate::util::is_data_image_uri(value))
        .collect::<std::collections::HashSet<_>>()
        .len()
}

/// An [`ImagePayload`] derived from a real on-disk `[IMAGE:path]` marker in a successful tool
/// output that supplied none. It fails open for a missing, refused or non-raster path (e.g. an
/// SVG), and the marker still stands in the tool result.
async fn derive_image_payload_from_marker(
    output: &str,
    rule: &crate::channels::marker_rule::MarkerRule<'_>,
) -> Option<ImagePayload> {
    crate::tools::image_payloads_from_markers(output, 1, rule)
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
    rule: &crate::channels::marker_rule::MarkerRule<'_>,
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
        payloads.extend(derive_image_payload_from_marker(&outcome.output, rule).await);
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

/// A custom role's record together with the accounts whose grants assigned it to them.
pub(crate) struct CustomRoleContext {
    pub role: crate::custom_role::CustomRole,
    pub assigned_accounts: Vec<String>,
}

/// Read the context of a custom-role turn; a missing record leaves it absent, a read fault is
/// reported rather than passed silently.
async fn custom_role_context(name: &str) -> Option<CustomRoleContext> {
    match crate::custom_role::get(name).await {
        Ok(Some(role)) => {
            let assigned_accounts = match crate::users::accounts_assigned_role(name).await {
                Ok(accounts) => accounts,
                Err(error) => {
                    tracing::warn!(
                        role = %name,
                        error = %error,
                        "Failed to read the custom role's assigned accounts"
                    );
                    Vec::new()
                }
            };
            Some(CustomRoleContext {
                role,
                assigned_accounts,
            })
        }
        Ok(None) => None,
        Err(error) => {
            tracing::warn!(
                role = %name,
                error = %error,
                "Failed to read the custom role record"
            );
            None
        }
    }
}

/// One-pass derivation of a role's advertised tools and their specs — the single source for
/// [`Agent::new`], so the frozen replay can never drift from the live tools
/// (KV-cache byte identity). The caller owns the run-scoped chrome tracker, released at the run's
/// end. `account` decides the gated built-ins a guest holds; `custom_role` is a custom role's
/// live record and assigned accounts, `None` for built-ins.
#[must_use]
pub(crate) fn role_tools_and_specs(
    role: crate::Role,
    ws: &crate::Workspace,
    account: &AccountTools,
    chrome_sessions: std::sync::Arc<crate::tools::chrome::ChromeRunSessions>,
    custom_role: Option<&CustomRoleContext>,
) -> (Vec<Box<dyn Tool>>, Vec<crate::ToolSpec>) {
    // A custom role's set is its record's chosen subset of the admin Assistant's tools.
    let tools: Vec<Box<dyn Tool>> = if role == crate::Role::Custom {
        let (custom_tools, assigned_accounts): (&[String], &[String]) =
            custom_role.map_or((&[], &[]), |context| {
                (
                    context.role.tools.as_slice(),
                    context.assigned_accounts.as_slice(),
                )
            });
        crate::Role::custom_role_tools(custom_tools, &chrome_sessions, assigned_accounts)
    } else {
        role.tools(ws, account, chrome_sessions)
    }
    .into_iter()
    .filter(|t| t.is_advertised())
    .collect();
    let tool_specs = tools.iter().map(|t| t.spec()).collect();
    (tools, tool_specs)
}

/// A role's derived chat-request params: the model and reasoning effort every call of that role
/// shares.
pub(crate) struct RoleChatParams {
    pub model: String,
    pub reasoning_effort: Option<String>,
}

/// Derive a role's chat-request params — the single source shared by [`chat_request`] and the
/// engines' slot prompts. Consumers keep their own `max_tokens`, `tools`, `provider` and `meta`, so
/// the call sites share no KV-cache prefix.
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
        slot: crate::config::ModelSlot::of(role),
        max_tokens: Some(crate::DEFAULT_MAX_TOKENS),
        reasoning_effort,
        provider: None,
        meta: None,
    }
}

impl Agent {
    /// Create an agent for a conversation and register it with
    /// [`crate::agent::registry::AGENT_REGISTRY`]; deregistered on [`Drop`].
    #[must_use]
    pub(crate) fn new(
        conversation: crate::conversations::Conversation,
        role: crate::Role,
        ws: &crate::Workspace,
        work: crate::work_unit::WorkUnit,
        channel: String,
        account: AccountTools,
        custom_role: Option<CustomRoleContext>,
    ) -> Self {
        let agent_id = conversation.id.clone();
        let user_name = conversation.account.clone();
        let chrome_sessions = crate::tools::chrome::ChromeRunSessions::for_run(&agent_id);
        let (tools, tool_specs) = role_tools_and_specs(
            role,
            ws,
            &account,
            std::sync::Arc::clone(&chrome_sessions),
            custom_role.as_ref(),
        );

        let stop = Arc::new(crate::stop::Stop::default());
        let pause_wake = Arc::new(tokio::sync::Notify::new());
        let role_name = custom_role
            .as_ref()
            .map(|context| context.role.name.clone());
        let (generation, transcript) = crate::agent::registry::AGENT_REGISTRY.register(
            agent_id.clone(),
            role.to_string(),
            role_name,
            user_name.clone(),
            ws,
            Arc::clone(&stop),
            work.clone(),
            Arc::clone(&pause_wake),
        );

        // A fresh live-transcript snapshot holder for this run, so the Agents page reads the
        // in-memory conversation.
        let mut session = Session::default();
        session.attach_transcript(transcript);
        session.account = account;

        Self {
            agent_id,
            role,
            session,
            workspace: Arc::new(ws.clone()),
            tools,
            tool_specs,
            stop,
            pause_wake,
            work,
            generation,
            tool_stats: std::sync::Mutex::new(Vec::new()),
            user_name,
            channel,
            provider: crate::providers::selection::ProviderSelection::default(),
            round_ts: None,
            first_call_notify: None,
            failure: None,
            failure_class: None,
            failure_attempts: None,
            run_failure: None,
            turn_recorded: false,
            conversation,
            custom_role: custom_role.map(|context| context.role),
            running_rows: Vec::new(),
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
        }
        // Teardown kill: background shell sessions must not outlive the agent — force-kill only, no
        // grace.
        self.background_sessions.terminate_all();
    }
}

/// Why a dangling call is settled rather than re-executed, or `None` when re-running it is safe.
///
/// A call whose re-run would duplicate a local artifact the product cannot take back is settled:
/// an edit (the same file would be produced twice) and an automation being armed. An issued
/// `agents send` or `analysis` is NEVER settled: if its durable row was not written before the
/// stop, re-running it is the only way it is carried out (at-least-once, never dropped).
fn settle_instead_of_rerun(name: &str, args: &serde_json::Value) -> Option<String> {
    let action = args.get("action").and_then(serde_json::Value::as_str);
    match (name, action) {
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

/// What a run records when a workspace pause cut it short: one sentence for every record that
/// answers "why did this stop".
pub(crate) const PAUSED_REASON: &str = "the workspace was paused before this run answered";

/// A cooperative workspace-pause cut the turn at its round boundary.
#[derive(Debug)]
pub(crate) struct WorkspacePaused;

impl std::fmt::Display for WorkspacePaused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(PAUSED_REASON)
    }
}

impl std::error::Error for WorkspacePaused {}

/// How one conversation turn ended, for the loop that settles its rows.
pub(crate) enum TurnOutcome {
    /// The turn produced an answer (possibly empty).
    Answered(String),
    /// The turn failed with a reason; `transient` marks a provider-class failure a later attempt
    /// may clear, and `details` carries its structured failure details when known.
    Failed {
        reason: String,
        transient: bool,
        details: crate::agent_messages::FailureDetails,
    },
    /// The turn stopped cooperatively (pause, drain, stop): its running rows go back to `queued`
    /// without spending an attempt.
    Requeue,
    /// The turn was force-cut (drain cap, forced shutdown): its rows stay `running` so the sweep
    /// counts a death and the retry budget advances.
    Cut,
}

impl Agent {
    /// Hand the tool stats to the telemetry queue, then persist the final assistant message. An
    /// empty unpersisted tail is logged: INFO after a drain cut, DEBUG otherwise.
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
                } else {
                    // No persisted output outside a drain. Keep the byte-identical message.
                    tracing::debug!(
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
    /// cooperative workspace pause. Never reported as a failure.
    #[must_use]
    pub fn cut_short(&self) -> bool {
        self.stop().is_some()
    }

    /// Whether the process force-cancelled this run (drain cap, forced shutdown) rather than a
    /// cooperative stop: a force-cut turn spends an attempt.
    #[must_use]
    fn forced_cut(&self) -> bool {
        self.stop.forced_cut()
    }

    /// The run's stop reason, read from [`crate::stop::Stop`] — the one precedence order: a
    /// deliberate cancel first, then the process pair, then the pause read from its immutable
    /// record.
    #[must_use]
    pub(crate) fn stop(&self) -> Option<StopReason> {
        self.stop.reason()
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
    fn activity_guard(
        &self,
        label: &'static str,
    ) -> crate::agent::registry::ActivityGuard<'static> {
        crate::agent::registry::AGENT_REGISTRY.activity_started(
            &self.agent_id,
            self.generation,
            label,
        )
    }

    /// Publish the start of the current round to the live listing.
    fn round_started(&self) {
        crate::agent::registry::AGENT_REGISTRY.round_started(&self.agent_id, self.generation);
    }

    /// Publish the tool currently executing in the current round.
    fn round_tool_started(&self, tool: &str) {
        crate::agent::registry::AGENT_REGISTRY.round_tool_started(
            &self.agent_id,
            self.generation,
            tool,
        );
    }

    /// Clear the executing tool after the round's tools have finished.
    fn round_tool_finished(&self) {
        crate::agent::registry::AGENT_REGISTRY.round_tool_finished(&self.agent_id, self.generation);
    }

    /// Clear the current round from the live listing.
    fn round_finished(&self) {
        crate::agent::registry::AGENT_REGISTRY.round_finished(&self.agent_id, self.generation);
    }

    /// Run a complete agent turn over the rows already drained for this conversation.
    pub(crate) async fn run_turn(
        &mut self,
        rows: Vec<crate::agent_messages::AgentMessage>,
    ) -> anyhow::Result<String> {
        let span = tracing::info_span!(
            "agent",
            agent_id = %self.agent_id,
            role = %self.role,
            workspace = %self.workspace.name,
            ticket = self.work.ticket_id()
        );
        self.turn(rows).instrument(span).await
    }

    /// Whether the workspace pause holds this turn right now: one store read for the folder the
    /// active row resolves to; a read error counts as not paused.
    async fn pause_requested(&self) -> bool {
        let Some(folder) =
            crate::agent_messages::pause_folder(&self.conversation, self.running_rows.first())
        else {
            return false;
        };
        crate::workspace::paused_now(&folder).await.unwrap_or(false)
    }

    async fn turn(
        &mut self,
        rows: Vec<crate::agent_messages::AgentMessage>,
    ) -> anyhow::Result<String> {
        self.running_rows = rows;
        // The pause, read live at the one point every run it stops passes: a pause that landed
        // after this run was decided stops it here, before the work starts.
        if self.pause_requested().await {
            self.stop.obey_pause();
            return Err(anyhow::Error::new(WorkspacePaused));
        }
        // Whether the turn's message lands decides whether it may advance a personal folder's
        // change baseline.
        self.turn_recorded = false;
        // Load the session WITHOUT the turn message: completion below must settle dangling calls
        // BEFORE the new message lands.
        self.session.init(&self.agent_id).await;

        // The provider this conversation holds: the one stored with the session, kept while it
        // serves the model and its outage is young, re-selected otherwise.
        self.adopt_session_provider().await;

        // Universal resume-completion: settle the last tool-call frame's result-less calls BEFORE
        // any LLM call, ungated — drain mid-call, hard crash and stage re-drive all converge here.
        // Settled results guard the turn-start compaction: the pre-crash trail must survive.
        let settled_tool_results = if crate::shutdown::aborting() {
            false
        } else {
            self.complete_pending_tool_calls().await?
        };

        let appended = self.append_running_rows().await?;
        let mut absorbed_new_message = false;
        // A crash-resumed turn whose frames are all already in the session and whose last frame is
        // the final assistant answer completes from the session without another model call.
        if !appended.appended
            && !self.running_rows.is_empty()
            && let Some(answer) = self.session.last_final_answer()
        {
            if self.conversation.kind == crate::conversations::Kind::StageSlot
                && crate::agent_messages::has_unfinished_ordered(
                    &crate::session::store().conn,
                    &self.agent_id,
                )
                .await
                .unwrap_or(true)
            {
                match self.wait_for_ordered(answer).await? {
                    BoundaryOutcome::Answer(answer) => return Ok(answer),
                    BoundaryOutcome::Continue { new_message } => {
                        absorbed_new_message = new_message;
                    }
                }
            } else {
                return Ok(answer);
            }
        }

        // Pre-compaction drain check: work starting during the drain must not
        // destructively compact an over-threshold session.
        Self::bail_on_shutdown()?;
        // Pre-compaction cancel check: an agent stopped before its first model call must not
        // spend a summary call on itself.
        if self.is_cancelled() {
            anyhow::bail!("Agent cancelled");
        }

        // Pre-turn compaction fires only for a genuinely new incoming message about to be
        // processed — never for a resumed turn without one, and never right after settlement.
        let midrun_cooldown =
            if (appended.new_message && !settled_tool_results) || absorbed_new_message {
                match self.boundary_compact().await {
                    CompactionOutcome::Failed => MIDRUN_COMPACTION_COOLDOWN_ROUNDS,
                    CompactionOutcome::Applied | CompactionOutcome::Noop => 0,
                }
            } else {
                0
            };

        let shutdown = crate::shutdown::shutdown_token();
        let response_result = tokio::select! {
            () = shutdown.cancelled() => {
                Err(anyhow::anyhow!("Shutting down"))
            }
            result = self.llm_loop(midrun_cooldown) => result,
        };
        self.round_finished();

        // Always finalize, even on global shutdown: persist progress.
        if let Err(e) = self.finalize_session().await {
            tracing::error!(error = %e, "Session finalize failed");
        }

        response_result
    }

    /// Append the turn's `running` rows into the session as framed user frames, dedup by row id:
    /// a row already in the session (a crash-resumed turn) is not added twice.
    async fn append_running_rows(&mut self) -> anyhow::Result<AppendedRows> {
        let existing: std::collections::HashSet<i64> = self
            .session
            .history()
            .iter()
            .filter_map(|message| message.message_id)
            .collect();
        let mut fresh: Vec<crate::agent_messages::AgentMessage> = Vec::new();
        for row in &self.running_rows {
            if !existing.contains(&row.id) {
                fresh.push(row.clone());
            }
        }
        if fresh.is_empty() {
            return Ok(AppendedRows {
                appended: false,
                new_message: false,
            });
        }
        let new_message = fresh.iter().any(|row| !row.resumed);
        let pending = if self.role == crate::Role::Manager {
            crate::pipeline::board::drain_manager_updates(&self.workspace.name).await
        } else {
            String::new()
        };
        let mut messages: Vec<ChatMessage> = Vec::with_capacity(fresh.len());
        for (index, row) in fresh.iter().enumerate() {
            let mut content = crate::agent::frame::format_for_model(&self.conversation, row).await;
            if index == 0 && !pending.is_empty() {
                content = format!("{pending}\n{content}");
            }
            let mut message = crate::session::user_msg_with_ts(&content, self.round_ts.as_deref());
            message.message_id = Some(row.id);
            messages.push(message);
        }
        self.session
            .append_user_frames(
                &self.agent_id,
                &messages,
                &self.workspace,
                &self.role,
                &self.conversation,
                self.custom_role.as_ref(),
                &self.work,
            )
            .await?;
        self.turn_recorded = true;
        Ok(AppendedRows {
            appended: true,
            new_message,
        })
    }

    /// A deliberate stop marks rows `stopped` (terminal); the live turn obeys it at the round
    /// boundary: the stopped row stays `stopped`, the turn's other `running` rows go back to
    /// `queued` without spending an attempt.
    async fn check_row_stops(&mut self) -> anyhow::Result<()> {
        if self.running_rows.is_empty() {
            return Ok(());
        }
        let conn = &crate::session::store().conn;
        for row in &self.running_rows {
            if let Ok(Some(current)) = crate::agent_messages::get(conn, row.id).await
                && current.status == crate::agent_messages::Status::Stopped
            {
                self.stop.fire(StopReason::Cancelled);
                anyhow::bail!("Agent stopped");
            }
        }
        Ok(())
    }

    /// The round boundary: drain everything `queued` for this conversation, mark it running, and
    /// append the new frames to the session. Dedup by session message id makes the append
    /// idempotent.
    async fn drain_boundary(&mut self) -> anyhow::Result<AppendedRows> {
        self.check_row_stops().await?;
        let rows = crate::agent_messages::drain(&self.agent_id).await?;
        self.running_rows.extend(rows);
        self.append_running_rows().await
    }

    /// The finish boundary: absorb anything queued (a new message continues the same turn); the
    /// stage-slot is the one conversation that waits for work it ordered. A pause landing here
    /// parks the turn before its answer is delivered; a failed ordered-work read also keeps it
    /// waiting rather than resolving to "no work".
    async fn finish_boundary(&mut self, display_text: String) -> anyhow::Result<BoundaryOutcome> {
        self.check_row_stops().await?;
        if self.is_cancelled() {
            anyhow::bail!("Agent cancelled");
        }
        if self.pause_requested().await {
            self.stop.obey_pause();
            return Err(anyhow::Error::new(WorkspacePaused));
        }
        let appended = self.drain_boundary().await?;
        if appended.appended {
            return Ok(BoundaryOutcome::Continue {
                new_message: appended.new_message,
            });
        }
        if self.conversation.kind == crate::conversations::Kind::StageSlot
            && crate::agent_messages::has_unfinished_ordered(
                &crate::session::store().conn,
                &self.agent_id,
            )
            .await
            .unwrap_or(true)
        {
            return self.wait_for_ordered(display_text).await;
        }
        Ok(BoundaryOutcome::Answer(display_text))
    }

    /// Absorb work at the turn end: return the final answer, or, for a genuinely new incoming
    /// message, run the pre-turn compaction and keep the turn going.
    async fn finish_or_continue(
        &mut self,
        display_text: String,
        tool_rounds: &mut usize,
        cooldown: &mut usize,
    ) -> anyhow::Result<Option<String>> {
        match self.finish_boundary(display_text).await? {
            BoundaryOutcome::Answer(answer) => Ok(Some(answer)),
            BoundaryOutcome::Continue { new_message } => {
                if new_message {
                    self.pre_turn_compact(tool_rounds, cooldown).await;
                }
                Ok(None)
            }
        }
    }

    /// One wait tick of [`Self::wait_for_ordered`]: the 1-second poll, woken early by a workspace
    /// pause signal. Returns `false` when shutdown or drain interrupted the wait.
    async fn ordered_wait_tick(&self) -> bool {
        tokio::select! {
            () = self.pause_wake.notified() => true,
            result = crate::shutdown::sleep_or_shutdown_or_drain(std::time::Duration::from_secs(1)) => result,
        }
    }

    /// A stage slot waits for the work it ordered: its running rows stay running, the answers
    /// arrive as note rows and continue the same turn, and once nothing it ordered is unfinished
    /// the turn's answer settles its rows. A store failure on any read or write keeps waiting for
    /// the next tick instead of resolving to an outcome.
    async fn wait_for_ordered(&mut self, display_text: String) -> anyhow::Result<BoundaryOutcome> {
        let _waiting = self.activity_guard("waiting for its ordered work");
        loop {
            self.check_row_stops().await?;
            if self.is_cancelled() {
                anyhow::bail!("Agent cancelled");
            }
            if self.pause_requested().await {
                self.stop.obey_pause();
                return Err(anyhow::Error::new(WorkspacePaused));
            }
            Self::bail_on_shutdown()?;
            let conn = &crate::session::store().conn;
            // The code kind may have stopped the slot's rows: nothing running means the turn ends.
            match crate::agent_messages::running_for(conn, &self.agent_id).await {
                Ok(running) if running.is_empty() => anyhow::bail!("Agent cancelled"),
                Ok(_) => {}
                Err(e) => {
                    tracing::debug!(
                        agent_id = %self.agent_id,
                        error = %e,
                        "Waiting for ordered work: failed to read running rows — retrying"
                    );
                    if !self.ordered_wait_tick().await {
                        Self::bail_on_shutdown()?;
                    }
                    continue;
                }
            }
            match self.drain_boundary().await {
                Ok(appended) if appended.appended => {
                    return Ok(BoundaryOutcome::Continue {
                        new_message: appended.new_message,
                    });
                }
                Ok(_) => {}
                Err(e) => {
                    tracing::debug!(
                        agent_id = %self.agent_id,
                        error = %e,
                        "Waiting for ordered work: failed to drain — retrying"
                    );
                    if !self.ordered_wait_tick().await {
                        Self::bail_on_shutdown()?;
                    }
                    continue;
                }
            }
            match crate::agent_messages::has_unfinished_ordered(conn, &self.agent_id).await {
                Ok(false) => return Ok(BoundaryOutcome::Answer(display_text)),
                Ok(true) => {}
                Err(e) => {
                    tracing::debug!(
                        agent_id = %self.agent_id,
                        error = %e,
                        "Waiting for ordered work: failed to read ordered work — retrying"
                    );
                    if !self.ordered_wait_tick().await {
                        Self::bail_on_shutdown()?;
                    }
                    continue;
                }
            }
            if !self.ordered_wait_tick().await {
                Self::bail_on_shutdown()?;
            }
        }
    }

    /// Universal resume-completion: settle the last tool-call frame's result-less calls BEFORE any
    /// LLM call, on every role/path. A call only this frame dispatched is settled, never re-run;
    /// settlement commits in ONE transaction, so a crash rolls back and the next cycle re-settles
    /// idempotently.
    ///
    /// Intentionally ungated: drain mid-call, hard crash and stage re-drive all converge here.
    /// Completed calls are never re-run. Returns `true` when anything settled — the turn-start
    /// pre-turn compaction skips such a resumed turn.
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
            let mut pairs: Vec<(String, String)> = Vec::with_capacity(calls.len());
            let mut follow_up: Vec<ChatMessage> = Vec::new();
            // Fresh images of the resumed round, injected as ONE message after the loop.
            let mut fresh_images: Vec<ImagePayload> = Vec::new();
            let mut seen_data_uris: Option<std::collections::HashSet<String>> = None;
            let context = self.tool_marker_context().await;
            let rule = context.rule();

            for call in calls {
                let settled = if call.name == "sleep"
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
                    Some((
                        reason.to_string(),
                        Self::failure_outcome(&call.name, &call.arguments, reason)
                            .0
                            .output,
                    ))
                } else {
                    // A call that must never run twice is settled, never re-executed: nothing is
                    // dispatched twice and no document is produced twice.
                    settle_instead_of_rerun(&call.name, &call.arguments)
                        .map(|reason| (reason.clone(), reason))
                };
                let formatted = if let Some((reason, formatted)) = settled {
                    self.push_tool_call_record(
                        call.name.clone(),
                        &call.arguments,
                        0,
                        false,
                        Some(reason),
                    );
                    formatted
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
                        &rule,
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

            // Settlement commits in ONE transaction: a crash rolls back all of it, so the next
            // cycle re-settles idempotently.
            if !pairs.is_empty() || !follow_up.is_empty() {
                let agent_id = self.agent_id.clone();
                let pairs_owned = pairs.clone();
                let follow_up_owned = follow_up.clone();
                let settled = crate::db::write_tx(conn, move |tx| {
                    let agent_id = agent_id.clone();
                    let pairs = pairs_owned.clone();
                    let follow_up = follow_up_owned.clone();
                    Box::pin(async move {
                        crate::session::store()
                            .settle_tool_results_tx(tx, &agent_id, &pairs, &follow_up)
                            .await
                            .context("settle resumed results")
                    })
                })
                .await
                .context("begin settle+terminalize tx")?;
                self.session
                    .mirror_settled(settled)
                    .context("mirror settled results")?;
            }
            Ok(!pairs.is_empty() || !follow_up.is_empty())
        })
    }

    async fn llm_loop(&mut self, initial_cooldown: usize) -> anyhow::Result<String> {
        let mut tool_rounds = 0usize;
        let mut midrun_compaction_cooldown = initial_cooldown;
        let mut first_call_notified = false;
        // A retry/repair `continue` keeps the round that is already running.
        let mut round_active = false;
        loop {
            if self.is_cancelled() {
                anyhow::bail!("Agent cancelled");
            }
            // Cooperative workspace-pause: the round ends here, no new LLM call starts. The pause
            // is read from the store and does NOT fire the cancel token, so an in-flight round
            // completes and commits first.
            if self.pause_requested().await {
                self.stop.obey_pause();
                return Err(anyhow::Error::new(WorkspacePaused));
            }
            // Shutdown/drain: checked at round top, after the previous group's commit, so the
            // current group completes and no new LLM call starts.
            Self::bail_on_shutdown()?;

            // The round boundary: everything queued for this conversation is absorbed here. A
            // genuinely new message runs the pre-turn compaction check before the round's model
            // call; a row lifted back to `queued` after an interruption is not a new message.
            if self.drain_boundary().await?.new_message {
                self.pre_turn_compact(&mut tool_rounds, &mut midrun_compaction_cooldown)
                    .await;
            }

            // Mid-run compaction: compact and restart the round counter instead of stopping at
            // the round cap or letting the context grow past the mid-run token threshold.
            if self
                .maybe_compact_midrun(tool_rounds, &mut midrun_compaction_cooldown)
                .await
            {
                tool_rounds = 0;
            }

            // The round begins with its model call, after the boundary compaction above.
            if !round_active {
                self.round_started();
                round_active = true;
            }

            // Leader-stagger signal: fired after the FIRST LLM call completes, success or failure —
            // fail-open; Notify's stored permit covers a fire-before-wait race.
            let llm_result = self.llm_call().await;
            if !first_call_notified && let Some(notify) = &self.first_call_notify {
                first_call_notified = true;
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
                self.round_finished();
                round_active = false;
                if let Some(answer) = self
                    .finish_or_continue(
                        display_text,
                        &mut tool_rounds,
                        &mut midrun_compaction_cooldown,
                    )
                    .await?
                {
                    return Ok(answer);
                }
                continue;
            }

            // EMISSION-TIME DURABILITY: the assistant frame and its tool calls are committed BEFORE
            // the calls execute — a crash or drain mid-execution leaves them recorded with results
            // absent.
            self.session
                .persist_messages(
                    &self.agent_id,
                    &[ChatMessage::assistant(history_content.clone())],
                )
                .await?;
            // Sleep-delivery guard: a sleep call in a round with accompanying raw text or bundled
            // with other tool calls is rejected (see `execute_tool_round`) instead of silently
            // swallowing the text or ending the run.
            let has_sleep = tool_calls.iter().any(|c| c.name == "sleep");
            let sleep_rejection = has_sleep
                .then(|| sleep_rejection_reason(!raw_text.trim().is_empty(), tool_calls.len() > 1))
                .flatten();
            let all_outcomes = self.execute_tool_round(&tool_calls, sleep_rejection).await;

            let sleep_ended = all_outcomes.iter().any(|o| o.success && o.ends_turn);

            self.commit_tool_results(&tool_calls, all_outcomes).await?;
            self.round_finished();
            round_active = false;

            // Sleep stop: a successful `sleep` ends the run gracefully AFTER this round — every
            // result above is committed. `sleep` is ordinary completion: the finish boundary still
            // applies (queued messages are absorbed, a stage slot waits for its ordered work), and
            // an empty answer settles the rows `done`.
            if sleep_ended {
                if let Some(answer) = self
                    .finish_or_continue(
                        String::new(),
                        &mut tool_rounds,
                        &mut midrun_compaction_cooldown,
                    )
                    .await?
                {
                    return Ok(answer);
                }
                continue;
            }

            tool_rounds += 1;
        }
    }

    /// The marker context for this turn's tool output: the admin side is unrestricted, a guest is
    /// confined to its workspace roots.
    async fn tool_marker_context(&self) -> crate::channels::marker_rule::MarkerContext {
        let workspaces = crate::agent_messages::turn_media_workspaces(
            &self.conversation,
            self.running_rows.iter().map(|row| row.workspace.as_str()),
        );
        crate::channels::marker_rule::MarkerContext::for_user(&self.user_name, &workspaces).await
    }

    /// Execute a batch of tool calls: every call starts at the same time.
    async fn execute_tool_group(&self, tool_calls: &[ToolCall]) -> Vec<ToolExecutionOutcome> {
        if let Some(call) = tool_calls.last() {
            self.round_tool_started(&call.name);
        }
        let outcomes = self
            .in_tool_context(async {
                futures_util::future::join_all(
                    tool_calls
                        .iter()
                        .map(|call| self.execute_tool(&call.name, call.arguments.clone())),
                )
                .await
            })
            .await;
        if !tool_calls.is_empty() {
            self.round_tool_finished();
        }
        outcomes
    }

    /// Execute one tool round under the sleep-delivery guard: with a rejection active, every
    /// `sleep` call is intercepted BEFORE execution and settled as a synthetic failure at its own
    /// position.
    async fn execute_tool_round(
        &self,
        tool_calls: &[ToolCall],
        sleep_rejection: Option<&'static str>,
    ) -> Vec<ToolExecutionOutcome> {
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

        let mut outcomes: Vec<ToolExecutionOutcome> = Vec::with_capacity(tool_calls.len());
        for call in tool_calls {
            if call.name == "sleep" {
                self.push_tool_call_record(
                    call.name.clone(),
                    &call.arguments,
                    0,
                    false,
                    Some(reason.to_string()),
                );
                outcomes.push(Self::failure_outcome(&call.name, &call.arguments, reason).0);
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
    /// concurrent tools never interleave their user context.
    async fn in_tool_context<T>(&self, fut: impl std::future::Future<Output = T>) -> T {
        let user_name = self.user_name.clone();
        let channel = self.channel.clone();
        let work = self.work.clone();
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
        let conversation = Some(self.conversation.clone());
        let workspaces = crate::agent_messages::turn_media_workspaces(
            &self.conversation,
            self.running_rows.iter().map(|row| row.workspace.as_str()),
        );
        CURRENT_TOOL_USER_NAME
            .scope(user_name, async {
                CURRENT_TOOL_CHANNEL
                    .scope(channel, async {
                        CURRENT_TOOL_WORK
                            .scope(work, async {
                                CURRENT_TOOL_BACKGROUND_SESSIONS
                                    .scope(background_sessions, async {
                                        CURRENT_TOOL_AGENT_ID
                                            .scope(agent_id, async {
                                                CURRENT_TOOL_AGENT_TRACKING
                                                    .scope(agent_tracking, async {
                                                        CURRENT_TOOL_WORKSPACES
                                                            .scope(workspaces, async {
                                                                CURRENT_TOOL_CONVERSATION
                                                                    .scope(conversation, fut)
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
        let tool_name = call_name.to_string();
        let tool_arguments = call_arguments;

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

    /// Recover a reasoning-only stop through the shared bounded continuation
    /// ([`continuation::continue_reasoning_only_stop`]), which keeps the tail appended-only and
    /// cache-stable.
    async fn recover_reasoning_only_stop(
        &mut self,
        base: Vec<ChatMessage>,
        first: ChatResponse,
        purpose: &'static str,
    ) -> Result<ChatResponse, crate::retry::RetryExhausted> {
        let mut host = continuation::AgentContinuation::new(self, base, purpose);
        continuation::continue_reasoning_only_stop(&mut host, first).await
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
        let context = self.tool_marker_context().await;
        let rule = context.rule();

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
                &rule,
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

    /// Build a [`ChatRequest`] from the messages with the agent's current model, tools,
    /// reasoning-effort and held provider. Model, tools and reasoning-effort are resolved each
    /// call, so a hot-reload is reflected immediately; the provider is NOT — only an outage
    /// outlasting [`crate::providers::selection::MOVE_AFTER`] moves it. Every call site for the
    /// same conversation *must* use the same parameter sources, or the provider recomputes the
    /// whole KV-cache prefix. The request never carries more pictures than
    /// [`crate::session::COMPACTION_IMAGE_COUNT`]: the oldest step aside in place
    /// ([`crate::session::image_cap`]), so the conversation itself is untouched.
    fn build_chat_request(
        &mut self,
        mut messages: Vec<ChatMessage>,
        purpose: &'static str,
    ) -> ChatRequest {
        crate::session::image_cap::apply(&mut messages);
        let mut request = chat_request(self.role, Some(self.tool_specs.clone()), messages);
        self.provider.apply(&mut request);
        request.meta = Some(crate::ChatRequestMeta {
            purpose,
            agent_id: self.agent_id.clone(),
            role: self.role.as_str().to_string(),
            usage_role: self.custom_role.as_ref().map(|role| role.name.clone()),
            usage_user: if self.role == crate::Role::Assistant {
                self.user_name.clone()
            } else {
                String::new()
            },
            workspace: self.workspace.name.clone(),
            ticket_id: self.work.ticket_id().map(str::to_string),
        });
        request
    }

    /// Keep the conversation's stored provider in step with the run's, writing only when it
    /// changed. Fail-soft: a write the store did not record leaves the in-memory pin unchanged so
    /// the next call retries, never costs this run its provider.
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
                crate::config::ModelSlot::of(self.role),
                &stored.model,
                Some(&stored),
            );
        }
        self.persist_provider().await;
    }

    /// Summarise `messages` — the content a compaction drops — into one summary text. KV-cache:
    /// the request is built once and re-sent verbatim, so every attempt is byte-identical except
    /// the provider. `mid_run` appends the mid-task instructions so the summary is a working state
    /// the agent resumes from.
    ///
    /// A tool call is not a summary: it carries no text, so it is re-asked (`SUMMARIZE_ATTEMPTS` in
    /// total) and never executed. Exhaustion raises the empty-response error, so callers fail open.
    pub(crate) async fn summarize(
        &mut self,
        messages: &[ChatMessage],
        mid_run: bool,
    ) -> anyhow::Result<String> {
        let _activity = self.activity_guard("compacting");
        let mut history = messages.to_vec();
        let mut prompt = self.role.summary_prompt();
        if mid_run {
            prompt.push('\n');
            prompt.push_str(crate::prompt::load_prompt("context/summary_midrun.md").trim_end());
            prompt.push('\n');
        }
        history.push(crate::ChatMessage::user(prompt));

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
                    "Summary token usage",
                );
            }

            if let Some(summary_text) = chat_resp.text.filter(|t| !t.trim().is_empty()) {
                return Ok(crate::util::truncate(&summary_text, 32_000));
            }
            // No summary text — a tool-call answer. Re-ask, or leave the loop with the error.
        }

        anyhow::bail!("summarization produced empty response")
    }

    /// Run the pre-turn compaction check after a new message was absorbed, aligning the
    /// mid-run state with its outcome.
    async fn pre_turn_compact(&mut self, tool_rounds: &mut usize, cooldown: &mut usize) {
        match self.boundary_compact().await {
            CompactionOutcome::Applied => {
                *tool_rounds = 0;
                *cooldown = 0;
            }
            CompactionOutcome::Failed => {
                *cooldown = MIDRUN_COMPACTION_COOLDOWN_ROUNDS;
            }
            CompactionOutcome::Noop => {}
        }
    }

    /// Run the pre-turn compaction check when eligible: the provider-reported session token length
    /// over [`crate::session::COMPACTION_THRESHOLD`], or
    /// [`crate::session::COMPACTION_IMAGE_COUNT`] distinct data-URI images. A FAILED call never
    /// updates the recorded length, and a `None` length only disables the token trigger.
    async fn boundary_compact(&mut self) -> CompactionOutcome {
        let token_length = self.session.token_length();
        let image_count = session_image_marker_count(self.session.history());
        tracing::debug!(
            agent_id = %self.agent_id,
            role = %self.role,
            token_length,
            image_count,
            "Session token length / image count",
        );
        let Some(trigger) = compaction_trigger(token_length, image_count) else {
            return CompactionOutcome::Noop;
        };
        tracing::debug!(
            agent_id = %self.agent_id,
            role = %self.role,
            token_length,
            image_count,
            "Session exceeded compaction trigger ({trigger})",
        );
        self.compact(false).await
    }

    /// Compact the session when the retention window would shrink it: compute the window on the
    /// current history first and, when it drops no non-system message, return
    /// [`CompactionOutcome::Noop`] without requesting a summary, writing anything or touching token
    /// accounting. Otherwise summarize `window.summarized`, apply the compaction and persist;
    /// fail-open on any failure.
    async fn compact(&mut self, mid_run: bool) -> CompactionOutcome {
        let window = crate::session::select_retention_window(self.session.history());
        if !window.shrinks() {
            tracing::debug!(
                agent_id = %self.agent_id,
                role = %self.role,
                "Nothing to compact — history is context blocks plus the retention window"
            );
            return CompactionOutcome::Noop;
        }
        let outcome = match self.summarize(&window.summarized, mid_run).await {
            Ok(summary) => {
                let applied = self
                    .session
                    .apply_compaction(
                        &self.agent_id,
                        &summary,
                        &window,
                        &self.conversation,
                        self.custom_role.as_ref(),
                        &self.workspace,
                        &self.role,
                        &self.work,
                    )
                    .await;
                if applied {
                    CompactionOutcome::Applied
                } else {
                    tracing::warn!(
                        agent_id = %self.agent_id,
                        role = %self.role,
                        "Compacted history was not persisted — continuing with full history"
                    );
                    CompactionOutcome::Failed
                }
            }
            Err(e) => {
                tracing::warn!(
                    agent_id = %self.agent_id,
                    role = %self.role,
                    error_chain = %crate::util::failure_detail(&format!("{e:#}"), "compaction failure"),
                    "Compaction failed — continuing with full history"
                );
                CompactionOutcome::Failed
            }
        };
        // The ladder may move the run off a dead provider; written here because a cancelled or
        // draining turn ends without another model call.
        self.persist_provider().await;
        outcome
    }

    /// Compact mid-run when due. Returns `true` when the run restarted its round counter, and sets
    /// `cooldown` after a failed attempt so the next one waits instead of re-firing every round.
    async fn maybe_compact_midrun(&mut self, tool_rounds: usize, cooldown: &mut usize) -> bool {
        if *cooldown > 0 {
            *cooldown -= 1;
            return false;
        }
        let Some(trigger) = midrun_compaction_trigger(tool_rounds, self.session.token_length())
        else {
            return false;
        };
        tracing::debug!(
            agent_id = %self.agent_id,
            role = %self.role,
            tool_rounds,
            token_length = self.session.token_length(),
            "Mid-run compaction triggered ({trigger})",
        );
        match self.compact(true).await {
            CompactionOutcome::Applied => true,
            CompactionOutcome::Failed => {
                *cooldown = MIDRUN_COMPACTION_COOLDOWN_ROUNDS;
                false
            }
            CompactionOutcome::Noop => false,
        }
    }
}

/// What [`Agent::append_running_rows`] landed: whether any fresh frame was appended, and whether
/// those frames carry a genuinely new incoming message.
struct AppendedRows {
    /// A fresh frame was appended to the session.
    appended: bool,
    /// At least one fresh frame is a row that has not been resumed (`resumed` stays false until
    /// the row is returned to `queued` after its work started).
    new_message: bool,
}

/// What a boundary check resolved to: absorbed work continues the turn, or the turn ends with its
/// answer.
#[derive(Debug)]
enum BoundaryOutcome {
    /// Absorbed work continues the turn; `new_message` marks a genuinely new incoming message.
    Continue { new_message: bool },
    /// The turn's final answer.
    Answer(String),
}

/// Outcome of a compaction check: nothing to drop, compacted and persisted, or failed open.
enum CompactionOutcome {
    Noop,
    Applied,
    /// Compaction failed open; the full history remains.
    Failed,
}

/// Which trigger fires, if any: strict `>` for the token threshold but `>=` for the image count —
/// the asymmetry is deliberate.
#[must_use]
fn compaction_trigger(token_length: Option<u64>, image_count: usize) -> Option<&'static str> {
    if token_length.is_some_and(|t| t > crate::session::COMPACTION_THRESHOLD) {
        Some("token threshold")
    } else if image_count >= crate::session::COMPACTION_IMAGE_COUNT {
        Some("image count")
    } else {
        None
    }
}

/// Whether a mid-run compaction is due: the session context is strictly above the mid-run token
/// threshold, or the run reached [`MIDRUN_COMPACTION_ROUNDS`] tool rounds. Mid-run has no image
/// trigger — the pre-turn compaction owns that one.
#[must_use]
fn midrun_compaction_trigger(
    tool_rounds: usize,
    token_length: Option<u64>,
) -> Option<&'static str> {
    if token_length.is_some_and(|t| t > crate::session::MIDRUN_COMPACTION_THRESHOLD) {
        Some("mid-run token threshold")
    } else if tool_rounds >= MIDRUN_COMPACTION_ROUNDS {
        Some("tool round threshold")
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

/// Build the agent for a conversation turn: its account tools when the role is the Assistant, the
/// live custom role definition when the role is a custom one, then [`Agent::new`].
async fn build_agent(
    conv: &crate::conversations::Conversation,
    ws: &crate::Workspace,
    role: crate::Role,
    work: crate::work_unit::WorkUnit,
    channel: String,
) -> Agent {
    let account = if role == crate::Role::Assistant {
        AccountTools::of(&conv.account).await
    } else {
        AccountTools::default()
    };
    let custom_role = if role == crate::Role::Custom {
        custom_role_context(&conv.role).await
    } else {
        None
    };
    Agent::new(conv.clone(), role, ws, work, channel, account, custom_role)
}

/// Post-round compaction boundary: after a round's answer has been delivered, compact the
/// conversation's session when its kind compacts after a round. Fail-open: returns immediately on
/// any other kind or when the process is aborting.
pub(crate) async fn post_round_compaction(
    conv: &crate::conversations::Conversation,
    ws: &crate::Workspace,
    role: crate::Role,
    work: &crate::work_unit::WorkUnit,
) {
    if !conv.kind.compacts_after_round() || crate::shutdown::aborting() {
        return;
    }
    let token_length = crate::session::store().get_token_length(&conv.id).await;
    let image_count = session_image_marker_count(&crate::session::store().load(&conv.id).await);
    if compaction_trigger(token_length, image_count).is_none() {
        return;
    }
    let mut agent = build_agent(conv, ws, role, work.clone(), String::new()).await;
    agent.session.init(&agent.agent_id).await;
    agent.adopt_session_provider().await;
    let _ = agent.compact(false).await;
}

/// Run one turn for a conversation over the rows already drained for it.
///
/// The turn runs on its own `Agent` (registered in [`crate::agent::registry`] under the
/// conversation id), absorbs everything queued at its round boundaries, and returns how it ended
/// so the conversation loop settles the rows: an answer, a failure with its reason, or a
/// cooperative stop whose running rows go back to `queued` without spending an attempt.
pub(crate) async fn run_conversation_turn(
    conv: &crate::conversations::Conversation,
    ws: &crate::Workspace,
    role: crate::Role,
    rows: Vec<crate::agent_messages::AgentMessage>,
    work: crate::work_unit::WorkUnit,
) -> TurnOutcome {
    let channel = rows
        .first()
        .map(|row| row.channel.clone())
        .unwrap_or_default();
    let mut agent = build_agent(conv, ws, role, work, channel).await;
    // Everything this run owns is released by this guard, on every path.
    let mut run_end = RunEndCleanup::new(
        agent.agent_id.clone(),
        std::sync::Arc::clone(&agent.chrome_sessions),
    );
    let result = agent.run_turn(rows).await;

    // Absorb the product's own writes into a personal folder before the turn ends, or a later
    // change report blames the user for them.
    crate::session::personal_changes::refresh_after_turn(
        &agent.role,
        &agent.workspace,
        agent.turn_recorded,
        &agent.agent_id,
    )
    .await;

    match result {
        Ok(answer) => {
            if agent.forced_cut() {
                run_end.ended(failure_classification(&agent, None));
                TurnOutcome::Cut
            } else if agent.stop().is_some() || crate::shutdown::aborting() {
                run_end.ended(failure_classification(&agent, None));
                TurnOutcome::Requeue
            } else {
                TurnOutcome::Answered(answer)
            }
        }
        Err(e) => {
            agent.failure = Some(format!("{e:#}"));
            agent.failure_class = failure_class_from_error(&e);
            agent.failure_attempts = failure_attempts_from_error(&e);
            let classification = failure_classification(&agent, Some(&e));
            let stopped = agent.stop().is_some() || crate::shutdown::aborting();
            let forced_cut = agent.forced_cut();
            agent.run_failure = (!stopped).then_some(crate::RunFailure::Technical);
            run_end.ended(classification);
            if forced_cut {
                TurnOutcome::Cut
            } else if stopped {
                tracing::debug!(
                    agent_id = %agent.agent_id,
                    workspace = %ws.name,
                    role = %role,
                    ticket = agent.work.ticket_id(),
                    classification,
                    error = %crate::util::failure_detail(&format!("{e:#}"), "agent failure log"),
                    "Agent stopped by a non-failure cancellation"
                );
                TurnOutcome::Requeue
            } else {
                tracing::error!(
                    agent_id = %agent.agent_id,
                    workspace = %ws.name,
                    role = %role,
                    ticket = agent.work.ticket_id(),
                    classification,
                    error = %crate::util::failure_detail(&format!("{e:#}"), "agent failure log"),
                    "Agent failed"
                );
                TurnOutcome::Failed {
                    reason: format!("{e:#}"),
                    transient: agent
                        .failure_class
                        .is_some_and(crate::retry::FailureClass::is_transient),
                    details: crate::agent_messages::FailureDetails::from_error(&e, "agent failure"),
                }
            }
        }
    }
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
/// [`Agent::stop`]'s answer, never a label comparison.
fn failure_classification(agent: &Agent, error: Option<&anyhow::Error>) -> &'static str {
    if let Some(stop) = agent.stop() {
        stop.label()
    } else if let Some(class) = error.and_then(failure_class_from_error) {
        class.label()
    } else {
        "runtime"
    }
}

/// Drain cap before stragglers are force-cancelled.
pub const DRAIN_CAP_SECS: u64 = 10 * 60;

/// Allowance after the drain cap for the closing steps (browser release, joins, checkpoint).
pub const CLOSING_ALLOWANCE_SECS: u64 = 300;

/// Boot recovery: the message sweep (which lifts dead rows and wakes every queued conversation),
/// then the requeue of paused conversations' running rows whose turn is not live (a process restart
/// or a boot while paused).
pub async fn boot_recovery() {
    conversation_loop::sweep_tick().await;
    conversation_loop::requeue_paused_running().await;
}

/// The every-minute sweep: lift dead running rows, expire conversations and old messages, and wake
/// every conversation with queued rows unless its pause holds them. Paused workspaces are not
/// touched.
pub async fn run_message_sweep_loop() {
    loop {
        if !crate::shutdown::sleep_or_shutdown_or_drain(std::time::Duration::from_mins(1)).await {
            break;
        }
        conversation_loop::sweep_tick().await;
    }
}

/// The periodic media keep-detection sweep (expired conversations and old messages are cleaned by
/// the every-minute message sweep).
pub async fn run_media_sweep_loop() {
    loop {
        if !crate::shutdown::sleep_or_shutdown_or_drain(std::time::Duration::from_mins(10)).await {
            break;
        }
        if let Err(e) = crate::media_sweep::sweep_media().await {
            tracing::warn!(error = %e, "Media sweep failed");
        }
    }
}

/// The drain watch: once the drain flag is set, wait for the agent registry, the code bodies, the
/// live turns and the non-agent calls to go empty; force-cancel stragglers at the cap.
pub async fn run_drain_watch() {
    let token = crate::shutdown::shutdown_token();
    tokio::select! {
        () = crate::shutdown::drain_wait() => {}
        () = token.cancelled() => return,
    }
    if token.is_cancelled() {
        return;
    }
    let started = std::time::Instant::now();
    loop {
        let busy = !registry::AGENT_REGISTRY.list().is_empty()
            || conversation_loop::any_code_live()
            || conversation_loop::any_turn_live()
            || conversation_loop::any_row_preparing()
            || !registry::NON_AGENT_CALLS.is_empty();
        if !busy {
            tracing::info!("Drain complete — no in-flight work; exiting");
            crate::shutdown::force_cancel();
            return;
        }
        if started.elapsed().as_secs() >= DRAIN_CAP_SECS {
            tracing::warn!("Drain cap ({DRAIN_CAP_SECS}s) reached — force-cancelling stragglers");
            registry::AGENT_REGISTRY.shutdown_all();
            crate::shutdown::force_cancel();
            return;
        }
        if !crate::shutdown::sleep_or_shutdown(std::time::Duration::from_millis(200)).await {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::test::FakeProvider;

    fn retry_error(failures: usize, class: crate::retry::FailureClass) -> anyhow::Error {
        let record = crate::retry::RetryFailureRecord::new_simple(
            class,
            &anyhow::anyhow!("attempt failed"),
            None,
        );
        anyhow::Error::new(crate::retry::RetryExhausted {
            failures: vec![record; failures],
            final_class: class,
            detail: "retries exhausted".to_string(),
        })
    }

    #[test]
    fn failure_class_from_error_reads_the_typed_class_from_a_wrapped_error() {
        let error = retry_error(1, crate::retry::FailureClass::Transport)
            .context("the provider call failed");
        assert_eq!(
            failure_class_from_error(&error),
            Some(crate::retry::FailureClass::Transport)
        );
    }

    #[test]
    fn failure_attempts_from_error_counts_the_retry_trail() {
        let error = retry_error(3, crate::retry::FailureClass::Unavailable);
        assert_eq!(failure_attempts_from_error(&error), Some(3));
    }

    #[test]
    fn an_unclassified_error_has_no_failure_class_or_attempts() {
        let error = anyhow::anyhow!("a plain runtime error");
        assert_eq!(failure_class_from_error(&error), None);
        assert_eq!(failure_attempts_from_error(&error), None);
    }

    #[test]
    fn workspace_paused_displays_the_pause_reason() {
        let paused = WorkspacePaused;
        assert_eq!(paused.to_string(), PAUSED_REASON);
        let error: anyhow::Error = anyhow::Error::new(WorkspacePaused);
        assert!(error.to_string().contains(PAUSED_REASON));
    }

    #[test]
    #[serial_test::serial(drain)]
    fn forced_cut_reports_only_a_process_force_cancel() {
        let stop = crate::stop::Stop::default();
        assert!(!stop.forced_cut());
        stop.fire(crate::stop::StopReason::Cancelled);
        assert!(!stop.forced_cut(), "a deliberate cancel is not a force-cut");
        stop.force_cancel();
        assert!(
            !stop.forced_cut(),
            "a deliberate cancel keeps its reason when the process force-cancels"
        );

        let forced = crate::stop::Stop::default();
        forced.force_cancel();
        assert!(forced.forced_cut());
    }

    #[test]
    fn identity_helpers_are_empty_outside_an_agent_run() {
        assert_eq!(tool_user_name(), "");
        assert_eq!(tool_role_name(), "");
        assert_eq!(current_agent_id(), None);
        assert!(tool_agent_id().is_err());
        assert!(tool_identity().is_err());
    }

    #[test]
    fn session_image_marker_count_treats_padded_and_unpadded_forms_as_one() {
        let history = vec![
            ChatMessage::user("[IMAGE:data:image/png;base64,AAAA]"),
            ChatMessage::user("[IMAGE: data:image/png;base64,AAAA]"),
            ChatMessage::user("[IMAGE:/tmp/shot.png]"),
        ];
        assert_eq!(session_image_marker_count(&history), 1);
    }

    async fn slot_agent(
        name: &str,
    ) -> (crate::Workspace, crate::conversations::Conversation, Agent) {
        let ws = crate::util::test::create_test_workspace(&format!("/tmp/{name}"), name).await;
        let conv = crate::conversations::create(
            &crate::conversations::NewConversation::new(crate::conversations::Kind::StageSlot)
                .role("analyst")
                .workspace(ws.name.clone())
                .account(crate::users::ADMIN_USER_NAME)
                .ticket("t1"),
        )
        .await
        .unwrap();
        let agent = Agent::new(
            conv.clone(),
            crate::Role::Analyst,
            &ws,
            crate::work_unit::WorkUnit::Turn,
            "gui".to_string(),
            AccountTools::default(),
            None,
        );
        (ws, conv, agent)
    }

    async fn insert_running_row(conv: &crate::conversations::Conversation, workspace: &str) {
        use crate::agent_messages::{NewMessage, SYSTEM, insert_tx};
        let conn = &crate::session::store().conn;
        let tx = conn.begin_tx().await.unwrap();
        let id = insert_tx(
            &tx,
            &NewMessage::new(conv.id.clone(), SYSTEM, "task")
                .request(true)
                .workspace(workspace.to_string()),
        )
        .await
        .unwrap()
        .unwrap();
        tx.execute(
            "UPDATE messages SET status = 'running' WHERE id = ?1",
            crate::db::params![id],
        )
        .await
        .unwrap();
        tx.commit().await.unwrap();
    }

    #[tokio::test]
    async fn pause_requested_reads_the_store_and_skips_continuing_kinds() {
        use crate::conversations::{Kind, NewConversation};
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let ws =
            crate::util::test::create_test_workspace("/tmp/agent_pause_ws", "agent_pause_ws").await;
        crate::workspace::store()
            .set_paused(&ws.name, true)
            .await
            .unwrap();
        let slot = crate::conversations::create(
            &NewConversation::new(Kind::StageSlot)
                .role("analyst")
                .workspace(ws.name.clone())
                .account(crate::users::ADMIN_USER_NAME),
        )
        .await
        .unwrap();
        let agent = Agent::new(
            slot,
            crate::Role::Analyst,
            &ws,
            crate::work_unit::WorkUnit::Turn,
            "gui".to_string(),
            AccountTools::default(),
            None,
        );
        crate::util::test::fail_next_store_ops("paused_now", 1);
        assert!(
            !agent.pause_requested().await,
            "a pause read error counts as not paused"
        );
        assert!(
            agent.pause_requested().await,
            "the next read sees the workspace pause"
        );

        let manager = crate::conversations::create(
            &NewConversation::new(Kind::Manager)
                .scope(ws.name.clone())
                .workspace(ws.name.clone())
                .account(crate::users::ADMIN_USER_NAME),
        )
        .await
        .unwrap();
        let manager_agent = Agent::new(
            manager,
            crate::Role::Manager,
            &ws,
            crate::work_unit::WorkUnit::Turn,
            "gui".to_string(),
            AccountTools::default(),
            None,
        );
        assert!(
            !manager_agent.pause_requested().await,
            "a continuing kind ignores the workspace pause"
        );
    }

    #[tokio::test]
    async fn a_manager_turn_carries_the_buffered_ticket_updates() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let ws = crate::util::test::create_test_workspace(
            "/tmp/manager_pending_ws",
            "manager_pending_ws",
        )
        .await;
        let conv = crate::conversations::create(
            &crate::conversations::NewConversation::new(crate::conversations::Kind::Manager)
                .scope(ws.name.clone())
                .workspace(ws.name.clone())
                .account(crate::users::ADMIN_USER_NAME),
        )
        .await
        .unwrap();
        let conn = &crate::session::store().conn;
        conn.execute(
            "INSERT INTO ticket_chronicle (ticket_id, workspace_name, source_phase, \
             target_phase, at, actor) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            crate::db::params![
                "t1",
                ws.name.as_str(),
                "in_development",
                "verification",
                crate::db::now().as_str(),
                "engineer"
            ],
        )
        .await
        .unwrap();
        {
            use crate::agent_messages::{NewMessage, SYSTEM, insert_tx};
            let tx = conn.begin_tx().await.unwrap();
            insert_tx(
                &tx,
                &NewMessage::new(conv.id.clone(), SYSTEM, "any message")
                    .request(true)
                    .workspace(ws.name.clone()),
            )
            .await
            .unwrap()
            .unwrap();
            tx.commit().await.unwrap();
        }
        let rows = crate::agent_messages::drain(&conv.id).await.unwrap();
        let mut agent = Agent::new(
            conv.clone(),
            crate::Role::Manager,
            &ws,
            crate::work_unit::WorkUnit::Turn,
            "gui".to_string(),
            AccountTools::default(),
            None,
        );
        agent.running_rows = rows;
        let appended = agent.append_running_rows().await.unwrap();
        assert!(appended.appended);
        assert!(appended.new_message);
        let content = agent
            .session
            .history()
            .iter()
            .map(|message| message.content.clone())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(content.contains("<ticket-updates>"), "{content}");
        assert!(
            content.contains("in_development → verification"),
            "{content}"
        );
        assert!(content.contains("any message"), "{content}");
    }

    #[tokio::test]
    async fn wait_for_ordered_tolerates_a_running_for_read_error() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let (ws, conv, mut agent) = slot_agent("agent_wait_running_for_ws").await;
        insert_running_row(&conv, &ws.name).await;
        crate::util::test::fail_next_store_ops("running_for", 1);
        agent.pause_wake.notify_one();
        let out = agent.wait_for_ordered("answer".to_string()).await.unwrap();
        assert!(matches!(out, BoundaryOutcome::Answer(answer) if answer == "answer"));
    }

    #[tokio::test]
    async fn wait_for_ordered_tolerates_a_drain_error() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let (ws, conv, mut agent) = slot_agent("agent_wait_drain_ws").await;
        insert_running_row(&conv, &ws.name).await;
        crate::util::test::fail_next_store_ops("drain", 1);
        agent.pause_wake.notify_one();
        let out = agent.wait_for_ordered("answer".to_string()).await.unwrap();
        assert!(matches!(out, BoundaryOutcome::Answer(answer) if answer == "answer"));
    }

    #[tokio::test]
    async fn wait_for_ordered_tolerates_a_has_unfinished_ordered_error() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let (ws, conv, mut agent) = slot_agent("agent_wait_ordered_ws").await;
        insert_running_row(&conv, &ws.name).await;
        crate::util::test::fail_next_store_ops("has_unfinished_ordered", 1);
        agent.pause_wake.notify_one();
        let out = agent.wait_for_ordered("answer".to_string()).await.unwrap();
        assert!(matches!(out, BoundaryOutcome::Answer(answer) if answer == "answer"));
    }

    #[tokio::test]
    async fn finish_boundary_keeps_waiting_on_an_ordered_work_read_error() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let (_ws, _conv, mut agent) = slot_agent("agent_finish_ordered_ws").await;
        crate::util::test::fail_next_store_ops("has_unfinished_ordered", 1);
        let err = agent
            .finish_boundary("answer".to_string())
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("Agent cancelled"),
            "a failed ordered-work read enters the wait: {err:#}"
        );
    }

    fn compaction_tool_frame(id: &str) -> ChatMessage {
        compaction_tool_frame_named(id, "shell")
    }

    fn compaction_tool_frame_named(id: &str, name: &str) -> ChatMessage {
        ChatMessage::assistant(
            serde_json::json!({
                "content": null,
                "tool_calls": [{
                    "id": id,
                    "name": name,
                    "arguments": {},
                }],
            })
            .to_string(),
        )
    }

    /// Insert a queued message for the conversation and drain it as the turn's incoming batch.
    async fn fresh_message_batch(
        ws: &crate::Workspace,
        conv: &crate::conversations::Conversation,
        text: &str,
    ) -> Vec<crate::agent_messages::AgentMessage> {
        use crate::agent_messages::{NewMessage, SYSTEM, insert_tx};
        let conn = &crate::session::store().conn;
        let tx = conn.begin_tx().await.unwrap();
        insert_tx(
            &tx,
            &NewMessage::new(conv.id.clone(), SYSTEM, text)
                .request(true)
                .workspace(ws.name.clone())
                .account(conv.account.clone())
                .channel("gui"),
        )
        .await
        .unwrap()
        .unwrap();
        tx.commit().await.unwrap();
        crate::agent_messages::drain(&conv.id).await.unwrap()
    }

    async fn seed_session_history(
        agent_id: &str,
        history: &[ChatMessage],
        token_length: Option<u64>,
    ) {
        let store = crate::session::store();
        store
            .replace_messages(
                agent_id,
                history,
                crate::session::BatchMetadata::default().block_len(Some(1)),
                true,
            )
            .await
            .expect("seed session history");
        store
            .set_token_length(agent_id, token_length)
            .await
            .expect("seed token length");
    }

    async fn compaction_agent(
        name: &str,
        kind: crate::conversations::Kind,
        role: crate::Role,
        account: &str,
    ) -> (crate::Workspace, crate::conversations::Conversation, Agent) {
        let ws = crate::util::test::create_test_workspace(&format!("/tmp/{name}"), name).await;
        let mut spec = crate::conversations::NewConversation::new(kind)
            .workspace(ws.name.clone())
            .account(account);
        if matches!(
            kind,
            crate::conversations::Kind::StageSlot | crate::conversations::Kind::Run
        ) {
            spec = spec.role(role.as_str());
        }
        let conv = crate::conversations::create(&spec)
            .await
            .expect("conversation");
        let agent = Agent::new(
            conv.clone(),
            role,
            &ws,
            crate::work_unit::WorkUnit::Turn,
            "gui".to_string(),
            crate::tools::custom::AccountTools::default(),
            None,
        );
        (ws, conv, agent)
    }

    /// Old context, fourteen conversational turns, a tool round and its injected image, then the
    /// current user message: enough non-system traffic for every compaction window to shrink.
    fn compactable_history() -> Vec<ChatMessage> {
        let mut history = vec![ChatMessage::system("stale context")];
        for i in 0..7 {
            history.push(ChatMessage::user(format!("u{i}")));
            history.push(ChatMessage::assistant(format!("a{i}")));
        }
        history.push(compaction_tool_frame("call_1"));
        history.push(ChatMessage::tool_result("call_1", "old tool output"));
        history.push(ChatMessage::user(format!(
            "{} data:image/png;base64,AAAA",
            crate::util::INJECTED_IMAGE_TAG
        )));
        history.push(ChatMessage::user("last question"));
        history
    }

    fn non_system_contents(history: &[ChatMessage]) -> Vec<&str> {
        history
            .iter()
            .filter(|message| message.role != crate::ChatRole::System)
            .map(|message| message.content.as_str())
            .collect()
    }

    #[test]
    fn compaction_triggers_are_strict_on_tokens_and_inclusive_on_images() {
        assert!(compaction_trigger(Some(crate::session::COMPACTION_THRESHOLD), 0).is_none());
        assert!(compaction_trigger(Some(crate::session::COMPACTION_THRESHOLD + 1), 0).is_some());
        assert!(compaction_trigger(None, crate::session::COMPACTION_IMAGE_COUNT - 1).is_none());
        assert!(compaction_trigger(None, crate::session::COMPACTION_IMAGE_COUNT).is_some());
    }

    #[test]
    fn midrun_compaction_trigger_matches_only_its_thresholds() {
        assert!(
            midrun_compaction_trigger(0, Some(crate::session::MIDRUN_COMPACTION_THRESHOLD))
                .is_none()
        );
        assert!(
            midrun_compaction_trigger(0, Some(crate::session::MIDRUN_COMPACTION_THRESHOLD + 1))
                .is_some()
        );
        assert!(midrun_compaction_trigger(MIDRUN_COMPACTION_ROUNDS - 1, None).is_none());
        assert!(midrun_compaction_trigger(MIDRUN_COMPACTION_ROUNDS, None).is_some());
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn pre_turn_compaction_replaces_a_non_assistant_session_over_the_token_threshold() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = Arc::new(FakeProvider::new().ok("the summary").ok("final answer"));
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let (ws, conv, mut agent) = compaction_agent(
            "compaction_pre_turn_stage",
            crate::conversations::Kind::StageSlot,
            crate::Role::Analyst,
            crate::users::ADMIN_USER_NAME,
        )
        .await;
        let seeded = compactable_history();
        seed_session_history(&conv.id, &seeded, Some(250_000)).await;
        let batch = fresh_message_batch(&ws, &conv, "new question").await;

        let answer = agent.run_turn(batch).await.expect("turn");
        assert_eq!(answer, "final answer");
        assert_eq!(fake.request_fingerprints.lock().unwrap().len(), 2);
        assert!(
            fake.request_fingerprints.lock().unwrap()[0].contains("summarize"),
            "the first call is the summary request"
        );
        {
            let requests = fake.request_messages.lock().unwrap();
            assert!(
                requests[0].contains("stale context"),
                "the summary input carries the old system blocks"
            );
            assert!(
                requests[0].contains("u0"),
                "the summary input carries the dropped conversation"
            );
            assert!(
                !requests[0].contains("last question"),
                "retained messages are not re-summarized"
            );
        }
        let history = agent.session.history();
        assert!(
            !history
                .iter()
                .any(|message| message.content.contains("stale context")),
            "fresh context blocks replace the old system block"
        );
        assert!(
            history.iter().any(|message| {
                message.role == crate::ChatRole::System && message.content.contains("the summary")
            }),
            "the summary system message is present"
        );
        assert!(
            history
                .iter()
                .filter(|message| message.role == crate::ChatRole::System)
                .count()
                > 1,
            "fresh context blocks are regenerated alongside the summary"
        );
        let contents = non_system_contents(history);
        assert_eq!(contents.len(), 11);
        assert_eq!(
            &contents[..9],
            [
                "u3",
                "a3",
                "u4",
                "a4",
                "u5",
                "a5",
                "u6",
                "a6",
                "last question"
            ],
            "only the last ten conversational messages survive the compaction"
        );
        assert!(contents[9].contains("new question"));
        assert_eq!(contents[10], "final answer");
        assert!(
            !history
                .iter()
                .any(|message| message.content.contains("call_1")),
            "tool traffic is dropped"
        );
        assert_eq!(agent.session.token_length(), None);
        assert_eq!(
            crate::session::store().get_token_length(&conv.id).await,
            None,
            "the token length is cleared in the store"
        );
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn pre_turn_compaction_triggers_on_twenty_distinct_images() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = Arc::new(FakeProvider::new().ok("image summary").ok("final answer"));
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let (ws, conv, mut agent) = compaction_agent(
            "compaction_pre_turn_images",
            crate::conversations::Kind::StageSlot,
            crate::Role::Analyst,
            crate::users::ADMIN_USER_NAME,
        )
        .await;
        let mut history = vec![
            ChatMessage::system("stale context"),
            ChatMessage::user("old user"),
            ChatMessage::assistant("old answer"),
        ];
        for i in 0..crate::session::COMPACTION_IMAGE_COUNT {
            history.push(ChatMessage::user(format!(
                "[IMAGE:data:image/png;base64,IMG{i}]"
            )));
        }
        seed_session_history(&conv.id, &history, None).await;
        let batch = fresh_message_batch(&ws, &conv, "new question").await;

        let answer = agent.run_turn(batch).await.expect("turn");
        assert_eq!(answer, "final answer");
        assert_eq!(fake.request_fingerprints.lock().unwrap().len(), 2);
        let history = agent.session.history();
        assert!(
            history.iter().any(|message| {
                message.role == crate::ChatRole::System && message.content.contains("image summary")
            }),
            "the image-count trigger compacts"
        );
        let contents = non_system_contents(history);
        assert!(
            !contents.iter().any(|content| *content == "old user"
                || *content == "old answer"
                || content.contains("IMG0]")),
            "the oldest images and older turns are dropped"
        );
        assert!(contents.iter().any(|content| content.contains("IMG19]")));
        assert_eq!(agent.session.token_length(), None);
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn pre_turn_compaction_is_a_noop_when_nothing_would_be_dropped() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = Arc::new(FakeProvider::new().ok("must not be called"));
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let (_ws, conv, mut agent) = compaction_agent(
            "compaction_pre_turn_noop",
            crate::conversations::Kind::StageSlot,
            crate::Role::Analyst,
            crate::users::ADMIN_USER_NAME,
        )
        .await;
        let mut image_message = String::new();
        for i in 0..crate::session::COMPACTION_IMAGE_COUNT {
            image_message.push_str(&format!("[IMAGE:data:image/png;base64,IMG{i}] "));
        }
        let seeded = vec![
            ChatMessage::system("context"),
            ChatMessage::user(image_message),
        ];
        seed_session_history(&conv.id, &seeded, Some(250_000)).await;
        agent.session.init(&conv.id).await;

        let outcome = agent.boundary_compact().await;
        assert!(matches!(outcome, CompactionOutcome::Noop));
        assert!(
            fake.request_fingerprints.lock().unwrap().is_empty(),
            "no summary request is made"
        );
        assert_eq!(agent.session.history(), seeded.as_slice());
        assert_eq!(agent.session.token_length(), Some(250_000));
        assert_eq!(crate::session::store().load(&conv.id).await, seeded);
        assert_eq!(
            crate::session::store().get_token_length(&conv.id).await,
            Some(250_000)
        );
    }

    /// Seed a history whose last user frame already carries `message_id`, the state of a turn
    /// resumed after an interruption appended its message before stopping.
    fn resumed_history(mut history: Vec<ChatMessage>, message_id: i64) -> Vec<ChatMessage> {
        let mut frame = crate::session::user_msg_with_ts("already in flight", None);
        frame.message_id = Some(message_id);
        history.push(frame);
        history
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_resumed_turn_without_a_new_message_does_not_compact_over_the_token_threshold() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = Arc::new(FakeProvider::new().ok("final answer").ok("summary"));
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let (ws, conv, mut agent) = compaction_agent(
            "compaction_resume_tokens",
            crate::conversations::Kind::StageSlot,
            crate::Role::Analyst,
            crate::users::ADMIN_USER_NAME,
        )
        .await;
        let batch = fresh_message_batch(&ws, &conv, "already in flight").await;
        let history = resumed_history(compactable_history(), batch[0].id);
        seed_session_history(&conv.id, &history, Some(250_000)).await;

        let answer = agent.run_turn(batch).await.expect("turn");
        assert_eq!(answer, "final answer");
        assert_eq!(
            fake.request_fingerprints.lock().unwrap().len(),
            1,
            "the resumed turn makes its model call without a summary request"
        );
        assert!(
            !fake.request_fingerprints.lock().unwrap()[0].contains("summarize"),
            "the first call is the model call, not a summary"
        );
        let history = agent.session.history();
        assert!(
            !history
                .iter()
                .any(|message| message.content.contains("summary")),
            "no summary system message is inserted"
        );
        assert!(non_system_contents(history).contains(&"last question"));
        assert_eq!(agent.session.token_length(), Some(250_000));
        assert_eq!(
            crate::session::store().get_token_length(&conv.id).await,
            Some(250_000),
            "the stored token length is untouched"
        );
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_resumed_turn_without_a_new_message_does_not_compact_on_images() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = Arc::new(FakeProvider::new().ok("final answer").ok("summary"));
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let (ws, conv, mut agent) = compaction_agent(
            "compaction_resume_images",
            crate::conversations::Kind::StageSlot,
            crate::Role::Analyst,
            crate::users::ADMIN_USER_NAME,
        )
        .await;
        let batch = fresh_message_batch(&ws, &conv, "already in flight").await;
        let mut history = vec![
            ChatMessage::system("stale context"),
            ChatMessage::user("old user"),
            ChatMessage::assistant("old answer"),
        ];
        for i in 0..crate::session::COMPACTION_IMAGE_COUNT {
            history.push(ChatMessage::user(format!(
                "[IMAGE:data:image/png;base64,IMG{i}]"
            )));
        }
        let history = resumed_history(history, batch[0].id);
        seed_session_history(&conv.id, &history, None).await;

        let answer = agent.run_turn(batch).await.expect("turn");
        assert_eq!(answer, "final answer");
        assert_eq!(fake.request_fingerprints.lock().unwrap().len(), 1);
        let history = agent.session.history();
        assert!(
            !history.iter().any(|message| {
                message.role == crate::ChatRole::System && message.content.contains("summary")
            }),
            "the image trigger does not fire on a resumed turn"
        );
        let contents = non_system_contents(history);
        assert!(contents.contains(&"old user"));
        assert!(contents.iter().any(|content| content.contains("IMG0]")));
        assert!(contents.iter().any(|content| content.contains("IMG19]")));
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_resumed_turn_after_settling_dangling_tool_results_is_not_compacted() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = Arc::new(FakeProvider::new().ok("final answer").ok("summary"));
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let (ws, conv, mut agent) = compaction_agent(
            "compaction_resume_settled",
            crate::conversations::Kind::StageSlot,
            crate::Role::Analyst,
            crate::users::ADMIN_USER_NAME,
        )
        .await;
        let mut history = compactable_history();
        history.push(compaction_tool_frame_named("call_edit", "edit"));
        seed_session_history(&conv.id, &history, Some(250_000)).await;
        let batch = fresh_message_batch(&ws, &conv, "new question after crash").await;

        let answer = agent.run_turn(batch).await.expect("turn");
        assert_eq!(answer, "final answer");
        assert_eq!(
            fake.request_fingerprints.lock().unwrap().len(),
            1,
            "settling dangling results suppresses the turn-start compaction even with a new message"
        );
        let history = agent.session.history();
        assert!(
            !history.iter().any(|message| {
                message.role == crate::ChatRole::System && message.content.contains("summary")
            }),
            "no summary system message is inserted"
        );
        assert!(
            history
                .iter()
                .any(|message| message.role == crate::ChatRole::Tool),
            "the dangling call was settled into a tool result"
        );
        assert!(
            non_system_contents(history)
                .iter()
                .any(|content| content.contains("new question after crash")),
            "the new message still lands in the session"
        );
        assert_eq!(agent.session.token_length(), Some(250_000));
        assert_eq!(
            crate::session::store().get_token_length(&conv.id).await,
            Some(250_000)
        );
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_row_requeued_before_the_first_append_does_not_compact() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = Arc::new(FakeProvider::new().ok("final answer").ok("summary"));
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let (ws, conv, mut agent) = compaction_agent(
            "compaction_resume_before_append",
            crate::conversations::Kind::StageSlot,
            crate::Role::Analyst,
            crate::users::ADMIN_USER_NAME,
        )
        .await;
        seed_session_history(&conv.id, &compactable_history(), Some(250_000)).await;
        // A row drained for a turn interrupted before its frame landed, then returned to `queued`
        // by a pause or handover without spending an attempt.
        let first = fresh_message_batch(&ws, &conv, "interrupted in flight").await;
        assert!(!first[0].resumed);
        crate::agent_messages::requeue_running(&conv.id)
            .await
            .expect("requeue");
        let batch = crate::agent_messages::drain(&conv.id).await.expect("drain");
        assert!(batch[0].resumed);
        assert_eq!(
            batch[0].retry_count, 0,
            "a planned requeue spends no attempt"
        );

        let answer = agent.run_turn(batch).await.expect("turn");
        assert_eq!(answer, "final answer");
        assert_eq!(
            fake.request_fingerprints.lock().unwrap().len(),
            1,
            "a requeued row is not a new incoming message"
        );
        assert_eq!(agent.session.token_length(), Some(250_000));
        assert_eq!(
            crate::session::store().get_token_length(&conv.id).await,
            Some(250_000)
        );
    }

    fn midrun_in_flight_history() -> Vec<ChatMessage> {
        vec![
            ChatMessage::system("stale context"),
            ChatMessage::user("task"),
            compaction_tool_frame("call_mid"),
            ChatMessage::tool_result("call_mid", "mid tool output"),
            ChatMessage::user(format!(
                "{} data:image/png;base64,BBBB",
                crate::util::INJECTED_IMAGE_TAG
            )),
        ]
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn midrun_compaction_applies_over_the_midrun_token_threshold() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = Arc::new(FakeProvider::new().ok("mid summary"));
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let (_ws, conv, mut agent) = compaction_agent(
            "compaction_midrun_token",
            crate::conversations::Kind::StageSlot,
            crate::Role::Analyst,
            crate::users::ADMIN_USER_NAME,
        )
        .await;
        seed_session_history(
            &conv.id,
            &midrun_in_flight_history(),
            Some(crate::session::MIDRUN_COMPACTION_THRESHOLD + 1),
        )
        .await;
        agent.session.init(&conv.id).await;
        let mut cooldown = 0usize;

        assert!(agent.maybe_compact_midrun(0, &mut cooldown).await);
        assert_eq!(cooldown, 0);
        assert_eq!(fake.request_fingerprints.lock().unwrap().len(), 1);
        let history = agent.session.history();
        assert!(
            history.iter().any(|message| {
                message.role == crate::ChatRole::System && message.content.contains("mid summary")
            }),
            "the summary is present"
        );
        assert_eq!(
            non_system_contents(history),
            ["task"],
            "the last user message stays; the in-flight tool rounds are dropped"
        );
        assert!(
            !history
                .iter()
                .any(|message| message.content.contains("call_mid")),
            "the in-flight tool traffic is gone"
        );
        assert_eq!(agent.session.token_length(), None);
        assert_eq!(
            crate::session::store().get_token_length(&conv.id).await,
            None
        );
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn midrun_compaction_applies_at_the_round_cap_and_restarts_the_counter() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = Arc::new(FakeProvider::new().ok("round summary"));
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let (_ws, conv, mut agent) = compaction_agent(
            "compaction_midrun_rounds",
            crate::conversations::Kind::StageSlot,
            crate::Role::Analyst,
            crate::users::ADMIN_USER_NAME,
        )
        .await;
        seed_session_history(&conv.id, &midrun_in_flight_history(), None).await;
        agent.session.init(&conv.id).await;
        let mut cooldown = 0usize;

        assert!(
            !agent
                .maybe_compact_midrun(MIDRUN_COMPACTION_ROUNDS - 1, &mut cooldown)
                .await
        );
        assert!(fake.request_fingerprints.lock().unwrap().is_empty());
        assert!(
            agent
                .maybe_compact_midrun(MIDRUN_COMPACTION_ROUNDS, &mut cooldown)
                .await,
            "a successful mid-run compaction returns true so llm_loop resets tool_rounds"
        );
        assert_eq!(fake.request_fingerprints.lock().unwrap().len(), 1);
        let history = agent.session.history();
        assert!(history.iter().any(|message| {
            message.role == crate::ChatRole::System && message.content.contains("round summary")
        }));
        assert_eq!(non_system_contents(history), ["task"]);
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn post_round_compaction_compacts_only_the_assistant_and_the_manager() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = Arc::new(
            FakeProvider::new()
                .ok("assistant round summary")
                .ok("manager round summary"),
        );
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());

        let (ws, conv, agent) = compaction_agent(
            "compaction_post_round_assistant",
            crate::conversations::Kind::Assistant,
            crate::Role::Assistant,
            "guest_post_round",
        )
        .await;
        drop(agent);
        seed_session_history(&conv.id, &compactable_history(), Some(250_000)).await;
        post_round_compaction(
            &conv,
            &ws,
            crate::Role::Assistant,
            &crate::work_unit::WorkUnit::Turn,
        )
        .await;
        assert_eq!(fake.request_fingerprints.lock().unwrap().len(), 1);
        let history = crate::session::store().load(&conv.id).await;
        assert!(
            history.iter().any(|message| {
                message.role == crate::ChatRole::System
                    && message.content.contains("assistant round summary")
            }),
            "the Assistant compacts after the round"
        );
        assert_eq!(
            non_system_contents(&history),
            [
                "a2",
                "u3",
                "a3",
                "u4",
                "a4",
                "u5",
                "a5",
                "u6",
                "a6",
                "last question"
            ]
        );
        assert_eq!(
            crate::session::store().get_token_length(&conv.id).await,
            None
        );

        let (ws, conv, agent) = compaction_agent(
            "compaction_post_round_manager",
            crate::conversations::Kind::Manager,
            crate::Role::Manager,
            crate::users::ADMIN_USER_NAME,
        )
        .await;
        drop(agent);
        seed_session_history(&conv.id, &compactable_history(), Some(250_000)).await;
        post_round_compaction(
            &conv,
            &ws,
            crate::Role::Manager,
            &crate::work_unit::WorkUnit::Turn,
        )
        .await;
        assert_eq!(fake.request_fingerprints.lock().unwrap().len(), 2);
        let history = crate::session::store().load(&conv.id).await;
        assert!(history.iter().any(|message| {
            message.role == crate::ChatRole::System
                && message.content.contains("manager round summary")
        }));

        let (ws, conv, agent) = compaction_agent(
            "compaction_post_round_stage",
            crate::conversations::Kind::StageSlot,
            crate::Role::Analyst,
            crate::users::ADMIN_USER_NAME,
        )
        .await;
        drop(agent);
        let untouched = compactable_history();
        seed_session_history(&conv.id, &untouched, Some(250_000)).await;
        post_round_compaction(
            &conv,
            &ws,
            crate::Role::Analyst,
            &crate::work_unit::WorkUnit::Turn,
        )
        .await;
        assert_eq!(
            fake.request_fingerprints.lock().unwrap().len(),
            2,
            "a non-special kind makes no provider call"
        );
        assert_eq!(crate::session::store().load(&conv.id).await, untouched);
        assert_eq!(
            crate::session::store().get_token_length(&conv.id).await,
            Some(250_000)
        );
    }

    struct QueueMessageTool {
        name: &'static str,
        addressee: String,
        text: String,
        ends_turn: bool,
    }

    #[async_trait::async_trait]
    impl crate::Tool for QueueMessageTool {
        fn name(&self) -> &'static str {
            self.name
        }

        fn ends_turn_on_success(&self) -> bool {
            self.ends_turn
        }

        fn description(&self) -> String {
            "Queue a message for the agent's conversation.".to_string()
        }

        fn parameters_schema(&self) -> serde_json::Value {
            serde_json::json!({"type": "object", "properties": {}})
        }

        async fn execute(
            &self,
            ws: &crate::Workspace,
            _args: serde_json::Value,
        ) -> anyhow::Result<String> {
            let conn = &crate::session::store().conn;
            let tx = conn.begin_tx().await?;
            let message = crate::agent_messages::NewMessage::new(
                self.addressee.clone(),
                crate::agent_messages::SYSTEM,
                self.text.clone(),
            )
            .workspace(ws.name.clone())
            .account(crate::users::ADMIN_USER_NAME)
            .channel("gui");
            crate::agent_messages::insert_tx(&tx, &message).await?;
            tx.commit().await?;
            Ok("queued the test message".to_string())
        }
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_message_absorbed_at_a_round_boundary_runs_the_pre_turn_compaction() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let (_ws, conv, mut agent) = compaction_agent(
            "compaction_round_boundary",
            crate::conversations::Kind::StageSlot,
            crate::Role::Analyst,
            crate::users::ADMIN_USER_NAME,
        )
        .await;
        seed_session_history(
            &conv.id,
            &[
                ChatMessage::system("stale context"),
                ChatMessage::user("initial question"),
            ],
            None,
        )
        .await;
        let tool: Box<dyn crate::Tool> = Box::new(QueueMessageTool {
            name: "queue_message_test",
            addressee: conv.id.clone(),
            text: "absorbed message".to_string(),
            ends_turn: false,
        });
        agent.tool_specs.push(crate::ToolSpec {
            name: tool.name().to_string(),
            description: tool.description(),
            parameters: tool.parameters_schema(),
        });
        agent.tools.push(tool);
        let usage = crate::ProviderUsage {
            input_tokens: Some(crate::session::COMPACTION_THRESHOLD + 1),
            output_tokens: Some(1),
            ..crate::ProviderUsage::default()
        };
        let fake = Arc::new(
            FakeProvider::new()
                .response(crate::ChatResponse {
                    text: None,
                    tool_calls: vec![ToolCall {
                        id: "call_1".to_string(),
                        name: "queue_message_test".to_string(),
                        arguments: serde_json::json!({}),
                    }],
                    usage: Some(usage),
                    finish_reason: Some("tool_calls".to_string()),
                    ..crate::ChatResponse::default()
                })
                .ok("absorbed summary")
                .ok("final answer"),
        );
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        agent.session.init(&conv.id).await;

        let answer = agent.llm_loop(0).await.expect("llm loop");
        assert_eq!(answer, "final answer");
        assert_eq!(fake.request_fingerprints.lock().unwrap().len(), 3);
        assert!(
            fake.request_fingerprints.lock().unwrap()[1].contains("summarize"),
            "the second call is the summary request at the round boundary"
        );
        let history = agent.session.history();
        assert!(history.iter().any(|message| {
            message.role == crate::ChatRole::System && message.content.contains("absorbed summary")
        }));
        assert!(history.iter().any(|message| {
            message.role == crate::ChatRole::User && message.content.contains("absorbed message")
        }));
        assert!(
            !history
                .iter()
                .any(|message| message.content.contains("call_1")
                    || message.content.contains("stale context")),
            "the old tool traffic and stale context are gone"
        );
        assert_eq!(agent.session.token_length(), None);
        assert_eq!(
            crate::session::store().get_token_length(&conv.id).await,
            None
        );
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_message_absorbed_at_the_finish_boundary_runs_the_pre_turn_compaction() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let (_ws, conv, mut agent) = compaction_agent(
            "compaction_finish_boundary",
            crate::conversations::Kind::StageSlot,
            crate::Role::Analyst,
            crate::users::ADMIN_USER_NAME,
        )
        .await;
        seed_session_history(&conv.id, &compactable_history(), None).await;
        let gate = Arc::new(tokio::sync::Notify::new());
        let usage = crate::ProviderUsage {
            input_tokens: Some(crate::session::COMPACTION_THRESHOLD + 1),
            output_tokens: Some(1),
            ..crate::ProviderUsage::default()
        };
        let fake = Arc::new(
            FakeProvider::new()
                .hold_call(1, Arc::clone(&gate))
                .response(crate::ChatResponse {
                    text: Some("first answer".to_string()),
                    usage: Some(usage),
                    ..crate::ChatResponse::default()
                })
                .ok("finish summary")
                .ok("final answer"),
        );
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        agent.session.init(&conv.id).await;

        // Queue a message while the answer call is in flight, so the message is absorbed at the
        // finish boundary instead of the round boundary.
        let fake_for_inserter = Arc::clone(&fake);
        let conv_id = conv.id.clone();
        let ws_name = agent.workspace.name.clone();
        let inserter = tokio::spawn(async move {
            while fake_for_inserter
                .request_fingerprints
                .lock()
                .unwrap()
                .is_empty()
            {
                tokio::task::yield_now().await;
            }
            let conn = &crate::session::store().conn;
            let tx = conn.begin_tx().await.unwrap();
            let message = crate::agent_messages::NewMessage::new(
                conv_id,
                crate::agent_messages::SYSTEM,
                "absorbed at finish".to_string(),
            )
            .workspace(ws_name)
            .account(crate::users::ADMIN_USER_NAME)
            .channel("gui");
            crate::agent_messages::insert_tx(&tx, &message)
                .await
                .unwrap();
            tx.commit().await.unwrap();
            gate.notify_one();
        });

        let answer = agent.llm_loop(0).await.expect("llm loop");
        inserter.await.expect("inserter task");
        assert_eq!(answer, "final answer");
        assert_eq!(fake.request_fingerprints.lock().unwrap().len(), 3);
        assert!(
            fake.request_fingerprints.lock().unwrap()[1].contains("summarize"),
            "the second call is the summary request after the finish boundary absorption"
        );
        let history = agent.session.history();
        assert!(history.iter().any(|message| {
            message.role == crate::ChatRole::System && message.content.contains("finish summary")
        }));
        assert!(history.iter().any(|message| {
            message.role == crate::ChatRole::User && message.content.contains("absorbed at finish")
        }));
        assert!(
            !history
                .iter()
                .any(|message| message.content.contains("call_1")
                    || message.content.contains("stale context")),
            "old tool traffic and stale context are gone"
        );
        assert_eq!(agent.session.token_length(), None);
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_resumed_row_absorbed_at_the_finish_boundary_does_not_compact() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let (_ws, conv, mut agent) = compaction_agent(
            "compaction_finish_boundary_resumed",
            crate::conversations::Kind::StageSlot,
            crate::Role::Analyst,
            crate::users::ADMIN_USER_NAME,
        )
        .await;
        seed_session_history(&conv.id, &compactable_history(), None).await;
        let gate = Arc::new(tokio::sync::Notify::new());
        let usage = crate::ProviderUsage {
            input_tokens: Some(crate::session::COMPACTION_THRESHOLD + 1),
            output_tokens: Some(1),
            ..crate::ProviderUsage::default()
        };
        let fake = Arc::new(
            FakeProvider::new()
                .hold_call(1, Arc::clone(&gate))
                .response(crate::ChatResponse {
                    text: Some("first answer".to_string()),
                    usage: Some(usage),
                    ..crate::ChatResponse::default()
                })
                .ok("final answer"),
        );
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        agent.session.init(&conv.id).await;

        // A row interrupted before its frame landed is requeued while the answer call is in flight,
        // so it is absorbed at the finish boundary as a resumed row.
        let fake_for_inserter = Arc::clone(&fake);
        let conv_id = conv.id.clone();
        let ws_name = agent.workspace.name.clone();
        let inserter = tokio::spawn(async move {
            while fake_for_inserter
                .request_fingerprints
                .lock()
                .unwrap()
                .is_empty()
            {
                tokio::task::yield_now().await;
            }
            let conn = &crate::session::store().conn;
            let tx = conn.begin_tx().await.unwrap();
            let message = crate::agent_messages::NewMessage::new(
                conv_id.clone(),
                crate::agent_messages::SYSTEM,
                "absorbed resumed".to_string(),
            )
            .workspace(ws_name)
            .account(crate::users::ADMIN_USER_NAME)
            .channel("gui");
            crate::agent_messages::insert_tx(&tx, &message)
                .await
                .unwrap();
            tx.commit().await.unwrap();
            crate::agent_messages::drain(&conv_id).await.unwrap();
            crate::agent_messages::requeue_running(&conv_id)
                .await
                .unwrap();
            gate.notify_one();
        });

        let answer = agent.llm_loop(0).await.expect("llm loop");
        inserter.await.expect("inserter task");
        assert_eq!(answer, "final answer");
        assert_eq!(fake.request_fingerprints.lock().unwrap().len(), 2);
        assert!(
            !fake
                .request_fingerprints
                .lock()
                .unwrap()
                .iter()
                .any(|fingerprint| fingerprint.contains("summarize")),
            "a resumed row absorbed at the finish boundary runs no summary request"
        );
        let history = agent.session.history();
        assert!(
            history
                .iter()
                .any(|message| message.content.contains("stale context")),
            "the history stays uncompacted"
        );
        assert!(history.iter().any(|message| {
            message.role == crate::ChatRole::User && message.content.contains("absorbed resumed")
        }));
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_message_absorbed_at_the_sleep_boundary_runs_the_pre_turn_compaction() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let (_ws, conv, mut agent) = compaction_agent(
            "compaction_sleep_boundary",
            crate::conversations::Kind::StageSlot,
            crate::Role::Analyst,
            crate::users::ADMIN_USER_NAME,
        )
        .await;
        seed_session_history(&conv.id, &compactable_history(), None).await;
        let tool: Box<dyn crate::Tool> = Box::new(QueueMessageTool {
            name: "sleep",
            addressee: conv.id.clone(),
            text: "absorbed during sleep".to_string(),
            ends_turn: true,
        });
        agent.tool_specs.push(crate::ToolSpec {
            name: tool.name().to_string(),
            description: tool.description(),
            parameters: tool.parameters_schema(),
        });
        agent.tools.push(tool);
        let usage = crate::ProviderUsage {
            input_tokens: Some(crate::session::COMPACTION_THRESHOLD + 1),
            output_tokens: Some(1),
            ..crate::ProviderUsage::default()
        };
        let fake = Arc::new(
            FakeProvider::new()
                .response(crate::ChatResponse {
                    text: None,
                    tool_calls: vec![ToolCall {
                        id: "call_1".to_string(),
                        name: "sleep".to_string(),
                        arguments: serde_json::json!({}),
                    }],
                    usage: Some(usage),
                    finish_reason: Some("tool_calls".to_string()),
                    ..crate::ChatResponse::default()
                })
                .ok("sleep summary")
                .ok("final answer"),
        );
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        agent.session.init(&conv.id).await;

        let answer = agent.llm_loop(0).await.expect("llm loop");
        assert_eq!(answer, "final answer");
        assert_eq!(fake.request_fingerprints.lock().unwrap().len(), 3);
        assert!(
            fake.request_fingerprints.lock().unwrap()[1].contains("summarize"),
            "the second call is the summary request at the sleep boundary"
        );
        let history = agent.session.history();
        assert!(history.iter().any(|message| {
            message.role == crate::ChatRole::System && message.content.contains("sleep summary")
        }));
        assert!(history.iter().any(|message| {
            message.role == crate::ChatRole::User
                && message.content.contains("absorbed during sleep")
        }));
        assert!(
            !history
                .iter()
                .any(|message| message.content.contains("call_1")
                    || message.content.contains("stale context")),
            "the old tool traffic and stale context are gone"
        );
        assert_eq!(agent.session.token_length(), None);
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_failed_compaction_summary_leaves_history_and_token_length_intact() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = Arc::new(FakeProvider::new().err(
            crate::retry::FailureClass::InvalidRequest,
            "summary refused",
        ));
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let (_ws, conv, mut agent) = compaction_agent(
            "compaction_failed_summary",
            crate::conversations::Kind::StageSlot,
            crate::Role::Analyst,
            crate::users::ADMIN_USER_NAME,
        )
        .await;
        let seeded = compactable_history();
        seed_session_history(&conv.id, &seeded, Some(250_000)).await;
        agent.session.init(&conv.id).await;

        let outcome = agent.boundary_compact().await;
        assert!(matches!(outcome, CompactionOutcome::Failed));
        assert_eq!(agent.session.history(), seeded.as_slice());
        assert_eq!(agent.session.token_length(), Some(250_000));
        assert_eq!(crate::session::store().load(&conv.id).await, seeded);
        assert_eq!(
            crate::session::store().get_token_length(&conv.id).await,
            Some(250_000)
        );
    }
}
