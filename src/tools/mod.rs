//! Tool implementations for agent-callable capabilities.

use anyhow::Context;
pub(crate) mod active_models;
pub(crate) mod analyze;
pub(crate) mod automations;
pub mod bun;
pub(crate) mod chain;
pub mod chrome;
pub mod chrome_daemon;
pub(crate) mod chrome_groups;
pub mod chrome_release;
pub(crate) mod chrome_tab_ledger;
pub(crate) mod chrome_tabs;
// Computer-use tool (GUI observe/act); every other platform reaches the stub, never advertised.
pub mod computer;
pub(crate) mod custom;
pub(crate) mod delegation;
pub(crate) mod document;
pub(crate) mod edit;
pub(crate) mod files;
pub(crate) mod grants;
pub(crate) mod hyperframes;
pub(crate) mod image_gen;
pub(crate) mod implement;
pub(crate) mod listing;
pub(crate) mod mahbot_config;
pub(crate) mod mahbot_debug;
pub mod media_catalog;
// The one always-present dispatcher onto every MCP connection.
pub(crate) mod mcp;
pub(crate) mod path;
pub(crate) mod photocraft;
pub(crate) mod read;
pub(crate) mod read_document;
pub(crate) mod read_files;
pub(crate) mod read_page;
pub(crate) mod render;
pub(crate) mod render_html;
pub(crate) mod stray_processes;
// The name-keyed table of every tool a grant can build.
pub mod registry;
pub(crate) mod report_gap;
pub(crate) mod research;
pub(crate) mod say;
pub(crate) mod search;
pub(crate) mod search_archived_tickets;
pub(crate) mod send;
pub(crate) mod shell;
// Raises the browser tab the admin's Assistant is working in, in front of the owner's windows.
pub(crate) mod show_tab;
pub(crate) mod sleep;
pub(crate) mod ticket;
// The on-demand detail behind every tool's short standing description.
pub(crate) mod tool_reference;
pub(crate) mod video_gen;
pub(crate) mod web_search;
pub(crate) mod workspace;

/// Maximum size for edit and search operations and the dashboard editor (10 MB), and the read
/// tool's cap for a non-container read (a container it accepts up to `FILE_MAX_BYTES`, 50 MB).
/// Guards against OOM.
pub(crate) const MAX_FILE_SIZE_BYTES: u64 = 10 * 1024 * 1024;

/// Maximum size for a single reference image: a client-side sanity budget, not a documented
/// OpenRouter number. Base64 adds ~33%, so raw data is capped at 1.5 MB.
const MAX_REFERENCE_IMAGE_BYTES: u64 = 1_500_000;

/// Aggregate budget for the serialized generation request body: the per-image cap does not bound
/// the total, so references are compressed until the body fits.
const MAX_REQUEST_BODY_BYTES: usize = 2_000_000;

/// The provider's documented maximum number of reference images in one request (16). The catalog
/// advertises more, so this also clamps its declared maximum.
pub(crate) const MAX_REFERENCE_IMAGES_PER_REQUEST: usize = 16;

#[expect(clippy::cast_possible_wrap)] // small compile-time cap
#[must_use]
pub(crate) fn effective_reference_max(catalog_max: i64) -> i64 {
    catalog_max.min(MAX_REFERENCE_IMAGES_PER_REQUEST as i64)
}

/// Cap on the values one catalog list renders with, so a future catalog cannot bloat every
/// Assistant turn.
pub(crate) const MAX_LIST_VALUES: usize = 16;

pub(crate) fn join_capped(values: &[String], cap: usize) -> String {
    if values.len() <= cap {
        values.join(", ")
    } else {
        format!("{}, +{} more", values[..cap].join(", "), values.len() - cap)
    }
}

/// Compact durations: a contiguous set renders as "min-max", otherwise as a capped comma list.
/// Duplicates are collapsed before the contiguity check, so `[5,6,6,8]` never renders as "5-8".
#[expect(clippy::cast_possible_wrap)]
pub(crate) fn format_durations(durations: &[i64]) -> String {
    if let [single] = durations {
        return single.to_string();
    }
    let mut distinct: Vec<i64> = durations.to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    if let (Some(&min), Some(&max)) = (distinct.first(), distinct.last())
        && distinct.len() as i64 == max.saturating_sub(min).saturating_add(1)
    {
        return format!("{min}-{max}");
    }
    let values: Vec<String> = distinct.iter().map(i64::to_string).collect();
    join_capped(&values, MAX_LIST_VALUES)
}

/// Argument aliases for file path parameters: `"file"` and `"filename"` are remapped to `"path"` —
/// but not for the document and computer tools, which refuse a stray key.
const PATH_ALIAS_KEYS: &[&str] = &["file", "filename"];

fn check_size_within(meta: &std::fs::Metadata, limit: u64, label: &str) -> anyhow::Result<()> {
    if meta.len() > limit {
        anyhow::bail!("{label}: {} bytes (limit: {limit} bytes)", meta.len());
    }
    Ok(())
}

fn reference_json(references: &[crate::util::ReferenceImage]) -> serde_json::Value {
    serde_json::json!(
        references
            .iter()
            .map(|r| serde_json::json!({
                "type": "image_url",
                "image_url": { "url": r.data_uri() }
            }))
            .collect::<Vec<_>>()
    )
}

const INPUT_REFERENCES_KEY: &str = "input_references";

/// Ensure the final serialized body fits `max_body_bytes` by compressing references one step at a
/// time, largest first: the per-image cap does not bound the total (N refs × cap). The array is
/// re-synced after each step.
pub(crate) fn fit_request_body_budget(
    body: &mut serde_json::Value,
    references: &mut [crate::util::ReferenceImage],
    max_body_bytes: usize,
) -> anyhow::Result<()> {
    if !references.is_empty() {
        body[INPUT_REFERENCES_KEY] = reference_json(references);
    }
    loop {
        if serde_json::to_vec(body)?.len() <= max_body_bytes {
            // The body is final — drop the retained source bytes so they don't sit in memory
            // through the fetch.
            for r in references {
                r.release_source_bytes();
            }
            return Ok(());
        }
        let Some(idx) = references
            .iter()
            .enumerate()
            .filter(|(_, r)| r.has_compression_left())
            .max_by_key(|(_, r)| r.data_uri().len())
            .map(|(i, _)| i)
        else {
            break;
        };
        references[idx].compress_more()?;
        body[INPUT_REFERENCES_KEY] = reference_json(references);
    }
    let body_len = serde_json::to_vec(body)?.len();
    if references.is_empty() {
        anyhow::bail!(
            "Generation request body is too large ({body_len} bytes; limit {max_body_bytes} bytes). \
             Shorten the prompt.",
        );
    }
    let advice = if references.len() > 1 {
        "Reduce the reference image size, the number of references, or the prompt length."
    } else {
        "Reduce the reference image size or shorten the prompt."
    };
    anyhow::bail!(
        "Generation request body is too large ({body_len} bytes after compression; \
         limit {max_body_bytes} bytes). {advice}",
    );
}

pub(crate) use analyze::{AnalyzeDepth, AnalyzeTool};
pub(crate) use automations::{AddAutomationTool, ListAutomationsTool, RemoveAutomationTool};
pub(crate) use chrome::ChromeTool;
pub(crate) use computer::ComputerTool;
pub(crate) use custom::CustomTool;
pub(crate) use document::DocumentTool;
pub(crate) use edit::EditTool;
pub(crate) use files::FilesTool;
pub(crate) use hyperframes::HyperframesTool;
pub(crate) use image_gen::ImageGenTool;
pub(crate) use mahbot_config::MahbotConfigTool;
pub(crate) use mahbot_debug::MahbotDebugTool;
pub(crate) use mcp::McpTool;
pub(crate) use photocraft::PhotocraftTool;
pub(crate) use read::ReadTool;
pub(crate) use report_gap::ReportGapTool;
pub(crate) use say::SayTool;
pub(crate) use search::SearchTool;
pub(crate) use search_archived_tickets::SearchArchivedTicketsTool;
pub(crate) use send::{Addressee, SendTool};
pub(crate) use shell::{ShellMode, ShellTool};
pub(crate) use show_tab::ShowTabTool;
pub(crate) use sleep::SleepTool;
pub(crate) use stray_processes::StrayProcessesTool;
pub(crate) use ticket::{
    AddCommentTool, CreateTicketTool, GetTicketTool, ListTicketsTool, UpdateTicketTool,
};
pub(crate) use tool_reference::ReferenceTool;
pub(crate) use video_gen::VideoGenTool;
pub(crate) use web_search::WebSearchTool;
pub(crate) use workspace::WorkspaceTool;

use crate::agent::message_router::{AgentJob, MessageKind};
use crate::{Tool, Workspace};
use futures_util::FutureExt;
use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::util::json::{
    get_bool, get_object, get_opt_bool, get_opt_i64, get_opt_named_str, get_opt_str,
    get_opt_str_strict, get_opt_u64, get_str, get_str_array, get_usize, wrong_type,
};

/// The shared `message` argument of `analyze` and `send`: required, non-empty once trimmed.
pub(crate) fn get_dispatch_message(args: &serde_json::Value) -> anyhow::Result<&str> {
    let message = get_str(args, "message")?;
    anyhow::ensure!(
        !message.trim().is_empty(),
        "usage: the message must not be empty"
    );
    Ok(message)
}

/// Record one corrected argument at debug level, so a reshaped call stays explainable. The note
/// describes the reshaping only, never the payload text.
pub(crate) fn log_normalization_note(tool: &str, note: &str) {
    tracing::debug!(tool, note, "tool arguments were normalized");
}

pub(crate) fn with_note(text: &str, note: &str) -> String {
    let mut out = text.trim_end().to_string();
    if !out.is_empty() {
        out.push_str("\n\n");
    }
    out.push_str(note);
    out
}

/// Refuse a choice-argument value the holder does not offer, naming what it does: a model can emit
/// a value the declaration never listed.
pub(crate) fn refuse_choice(argument: &str, value: &str, allowed: &[&str]) -> anyhow::Error {
    anyhow::anyhow!(
        "usage: `{argument}` must be one of {} — got \"{value}\"",
        allowed.join(", ")
    )
}

/// Resolve a choice argument against the holder's kinds, in interface order (narrowest first). An
/// absent value takes the narrowest; anything unnamed is refused, never silently narrowed.
pub(crate) fn chosen_kind<T: Copy + PartialEq>(
    args: &serde_json::Value,
    argument: &str,
    held: &[T],
    spelling: impl Fn(T) -> &'static str,
    parse: impl Fn(&str) -> Option<T>,
) -> anyhow::Result<T> {
    debug_assert!(!held.is_empty(), "a holder always has at least one kind");
    match args.get(argument) {
        None | Some(serde_json::Value::Null) => Ok(held[0]),
        Some(serde_json::Value::String(value)) => parse(value)
            .filter(|kind| held.contains(kind))
            .ok_or_else(|| {
                refuse_choice(
                    argument,
                    value,
                    &held.iter().map(|kind| spelling(*kind)).collect::<Vec<_>>(),
                )
            }),
        Some(other) => Err(wrong_type(argument, "a string", other)),
    }
}

/// Build a JSON schema for tool parameters: `properties` in the standard object envelope, with
/// `"required"` added only for a non-empty slice. Tools with non-standard top-level keys should not
/// use it directly.
#[must_use]
pub(crate) fn tool_params_schema(
    properties: &serde_json::Value,
    required: &[&str],
) -> serde_json::Value {
    let mut schema = serde_json::json!({
        "type": "object",
        "properties": properties,
    });
    if !required.is_empty() {
        schema["required"] = serde_json::json!(required);
    }
    schema
}

pub(crate) const REFERENCE_ACTION_HINT: &str =
    "the `reference` action of this tool lists every action and field it accepts";

/// Refuse an argument the tool's own schema does not declare, naming the guessed field: a guessed
/// field would otherwise silently do less than the call asked for. `null` is exempt (a provider may
/// pad omitted arguments). The schema is the only list of what a tool accepts, so this cannot drift
/// from it, and `hint` says where the accepted fields are listed — not every tool has a `reference`
/// action. A tool whose calls need the action envelope resolved is checked there, once.
pub(crate) fn refuse_unknown_fields(
    schema: &serde_json::Value,
    args: &serde_json::Value,
    hint: &str,
) -> anyhow::Result<()> {
    let Some(object) = args.as_object() else {
        return Ok(());
    };
    let declared = schema
        .get("properties")
        .and_then(serde_json::Value::as_object);
    for (key, value) in object {
        if value.is_null() || declared.is_some_and(|declared| declared.contains_key(key)) {
            continue;
        }
        anyhow::bail!("unknown field '{key}' — {hint}");
    }
    Ok(())
}

/// The call a multi-action tool reads, from any of the spellings it documents: the action as a
/// string with its fields beside it, under the action's own key, or nested as `{"action": {"name":
/// {…}}}`.
///
/// The one statement of those spellings: [`crate::Tool::normalized_arguments`]'s default and
/// `document`'s normalizer both resolve through it. A tool whose dispatch reads further spellings
/// is read conservatively: it can under-refuse, never refuse a call the tool would run. A *string*
/// action is left as it is, because the tool is the one that knows whether its own name is there.
pub(crate) fn flatten_action(args: &serde_json::Value) -> anyhow::Result<serde_json::Value> {
    let Some(object) = args.as_object() else {
        return Ok(args.clone());
    };
    let (action, fields) = match object.get("action") {
        None => return Ok(args.clone()),
        Some(serde_json::Value::String(action)) => match object.get(action.as_str()) {
            Some(serde_json::Value::Object(fields)) => (action.as_str(), fields),
            _ => return Ok(args.clone()),
        },
        Some(serde_json::Value::Object(inner)) => {
            let Some((action, fields)) = one_action(inner) else {
                anyhow::bail!("`action` must name exactly one action");
            };
            let Some(fields) = fields.as_object() else {
                anyhow::bail!("`action` must name one action with its arguments");
            };
            (action, fields)
        }
        Some(_) => anyhow::bail!("`action` must name an action"),
    };
    let mut flat = object
        .iter()
        .filter(|(key, _)| key.as_str() != "action" && key.as_str() != action)
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect::<serde_json::Map<String, serde_json::Value>>();
    flat.extend(fields.clone());
    flat.insert("action".to_owned(), serde_json::json!(action));
    Ok(serde_json::Value::Object(flat))
}

/// The action an `action` object names and the arguments it carries: exactly one entry, since a
/// call naming two actions is read by no tool.
pub(crate) fn one_action(
    inner: &serde_json::Map<String, serde_json::Value>,
) -> Option<(&str, &serde_json::Value)> {
    let (action, fields) = inner.iter().next().filter(|_| inner.len() == 1)?;
    Some((action.as_str(), fields))
}

/// Build one `oneOf` action entry: the name in the object envelope with `"additionalProperties":
/// false` that the chrome and computer action schemas use.
#[must_use]
pub(crate) fn action_entry_schema(
    name: &str,
    description: &str,
    required: &[&str],
    properties: &serde_json::Value,
) -> serde_json::Value {
    let mut inner = tool_params_schema(properties, required);
    inner["additionalProperties"] = serde_json::json!(false);

    serde_json::json!({
        "type": "object",
        "properties": {
            (name): inner
        },
        "required": [name],
        "additionalProperties": false,
        "description": description
    })
}

/// Prefix of a failed tool result — shared so the research wrap-up checks the marker this produces.
pub(crate) const TOOL_FAILURE_MARKER: &str = "Tool call failed.";

/// Byte cap for the argument preview, so a multi-byte argument cannot eat the reason's budget.
const TOOL_FAILURE_ARGS_PREVIEW_BYTES: usize = 1_000;

/// What the caller wraps a tool's own fault text with before it reaches
/// [`format_tool_failure_feedback`] — see [`tool_failure_reason`].
const TOOL_FAILURE_REASON_PREFIX: &str = "Error executing ";

#[must_use]
pub(crate) fn tool_failure_reason(tool_name: &str, fault: &str) -> String {
    format!("{TOOL_FAILURE_REASON_PREFIX}{tool_name}: {fault}")
}

/// The room a fault may NOT take inside the delivered result: the wrapper plus everything the
/// formatter spends — the marker, the labels, the tool name, the capped preview.
pub(crate) const fn tool_failure_envelope_bytes(tool_name_len: usize) -> usize {
    TOOL_FAILURE_REASON_PREFIX.len()
        + tool_name_len
        + ": ".len()
        + TOOL_FAILURE_MARKER.len()
        + "\ntool: \narguments: \nreason:\n".len()
        + tool_name_len
        + TOOL_FAILURE_ARGS_PREVIEW_BYTES
}

#[must_use]
pub(crate) fn format_tool_failure_feedback(
    tool_name: &str,
    tool_args: &serde_json::Value,
    reason: &str,
) -> String {
    let args = tool_args.to_string();
    let args_preview = crate::util::cut_bytes(&args, TOOL_FAILURE_ARGS_PREVIEW_BYTES);
    format!(
        "{TOOL_FAILURE_MARKER}\n\
         tool: {tool_name}\n\
         arguments: {args_preview}\n\
         reason:\n{reason}"
    )
}

#[must_use]
pub(crate) fn internal_fault(cause: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "internal: {cause} (mahbot-side fault) — \
         hint: no model action can recover this; a user or engineer must \
         investigate the mahbot service"
    )
}

/// Run one durable round's future and catch a panic in it, logging it against `label` and returning
/// its message. A panicking round never takes the instance with it: `panic = "unwind"` is
/// load-bearing.
pub(crate) async fn caught_round<T>(
    label: &str,
    round: impl std::future::Future<Output = T>,
) -> Result<T, String> {
    // Boxed before it is caught: the future is far larger than `clippy::large_futures` tolerates.
    let round = Box::pin(round);
    match std::panic::AssertUnwindSafe(round).catch_unwind().await {
        Ok(value) => Ok(value),
        Err(panic) => {
            let panic = crate::util::panic_message(&*panic);
            tracing::error!(panic = %panic, "{label} panicked");
            Err(panic)
        }
    }
}

/// Gives back a synthetic `dir-…` exec engine on drop, so a round that unwinds releases it exactly
/// as one that returns does. A managed workspace's own engine is never touched.
struct ExecEngineGuard<'a>(&'a crate::Workspace);

impl Drop for ExecEngineGuard<'_> {
    fn drop(&mut self) {
        crate::tools::delegation::release_exec_engine(self.0);
    }
}

/// Carrier for a tool call whose durable work was drain-cut. NEVER persisted: the frame already
/// recorded the call, so the resume step re-runs it.
#[derive(Debug)]
pub(crate) struct CallSuspended;

impl std::fmt::Display for CallSuspended {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "tool call suspended by shutdown/drain — durable work left launched for deterministic resume"
        )
    }
}

impl std::error::Error for CallSuspended {}

// The job-scoped parameters every durable sync core takes. Beyond `(ws, task)` these are the values
// the sync wrappers read from the task-locals and job row, so the core never touches
// `CURRENT_TOOL_*` itself.

pub(crate) struct CoreJobArgs<'a> {
    pub job_id: &'a str,
    pub caller_role: crate::Role,
    pub user_name: &'a str,
    pub channel: &'a str,
    pub spawn: Option<SpawnRecord<'a>>,
    /// Caller session pin persisted at fresh spawn so the resume-completion step can find
    /// caller-owned launched jobs. Always `None` on resume — the row already carries it.
    pub caller_agent_id: Option<&'a str>,
    /// A checkpoint DB error fails a sync call so it is retried; async and boot-resume warn and go
    /// on.
    pub fail_on_checkpoint_error: bool,
    /// The chain this round is a step of, when it is one — written onto the `jobs` row so a restart
    /// resumes the same chain. It is also the round's Running Agents group.
    pub chain: Option<&'a crate::launch::Chain>,
    /// The schema this round's answer must come back as, when the caller asked for one — written
    /// onto the `jobs` row at spawn so a restart can transform again (fail-open: a replay forwards
    /// the answer unchanged).
    pub extract: Option<&'a crate::extract::Extract>,
}

/// The jobs-row fields a fresh dispatch writes — read ONLY when the call actually spawns, so a
/// resume never hands the chosen directory's name to the delivery key.
pub(crate) struct SpawnRecord<'a> {
    /// The CALLER's own workspace name: the durable delivery key, never the chosen directory.
    pub delivery_name: &'a str,
    /// The directory the round runs in when the caller named one; a restart resumes into it.
    pub exec_dir: Option<&'a str>,
    /// The CALLER's custom-role launch, persisted as `jobs.custom_launch` so a boot resume rebuilds
    /// the envelope. The WHOLE launch travels.
    pub custom_launch: Option<&'a crate::Launch>,
    /// The caller asked for no delivery; a fresh dispatch sets it, a resume reads it off the row.
    pub suppressed: bool,
}

/// The single outcome form of the durable sync cores: `Terminal` wraps a result, `DrainCut` means
/// drain/shutdown (the job stays `launched` for resume), `Cancelled` means the round saw its cancel
/// signal.
pub(crate) enum SyncCoreOutcome {
    Terminal(Result<String, anyhow::Error>),
    DrainCut,
    Cancelled,
}

/// A durable round's answer — what the conversation it is wrapped for receives. The record needs no
/// copy: the answer is the conversation's own last message.
pub(crate) struct Delivered {
    pub answer: String,
}

impl Delivered {
    fn into_answer(self) -> String {
        self.answer
    }
}

/// The durable round cores, behind one interface so the async dispatch, the resume-completion loop
/// and the per-tool wrappers share one body. Only `Worker` is dispatched fresh.
#[derive(Copy, Clone)]
pub(crate) enum SyncDurableCore {
    Analyze,
    Worker,
}

impl SyncDurableCore {
    #[must_use]
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Analyze => "Analyze",
            Self::Worker => "Worker",
        }
    }

    pub(crate) fn kind_str(self) -> &'static str {
        match self {
            Self::Analyze => crate::jobs::SpawnChild::Analyze.kind_str(),
            Self::Worker => crate::jobs::SpawnChild::Implement.kind_str(),
        }
    }

    /// The role the round itself runs as — the model its answer's transformation runs on, never the
    /// caller's role. Its arm keeps the mapping total.
    #[must_use]
    fn role(self) -> crate::Role {
        match self {
            Self::Analyze => crate::Role::Analyst,
            Self::Worker => crate::Role::Worker,
        }
    }

    /// Resolve a dangling tool call to the core that settles it, from the tool plus its choice
    /// argument — never by matching a stored round kind; anything else resolves to `None` and is
    /// re-executed instead. `analyze` never resolves: a call left dangling by a crash was never
    /// acknowledged, so it is settled with a note instead of dispatching again.
    #[must_use]
    pub(crate) fn from_call(name: &str, args: &serde_json::Value) -> Option<Self> {
        // A chain call is never settled as an ordinary round: binding its first step would deliver
        // an intermediate answer and drop the rest. It is re-executed instead.
        if args
            .get(crate::tools::send::FOR_ARG)
            .is_some_and(|value| !value.is_null())
        {
            return None;
        }
        // Each tool's sync form is its narrowest choice: the worker addressee. An absent or null
        // choice is that kind — how a frame predating the merge reconnects to its unfinished round.
        let (core, argument, own_choice) = match name {
            "send" => (Self::Worker, Addressee::ARG, Addressee::Worker.as_str()),
            _ => return None,
        };
        match args.get(argument) {
            None | Some(serde_json::Value::Null) => {}
            Some(serde_json::Value::String(value)) if value == own_choice => {}
            Some(_) => return None,
        }
        Some(core)
    }

    pub(crate) async fn run(
        self,
        ws: &crate::Workspace,
        task: &str,
        args: CoreJobArgs<'_>,
    ) -> anyhow::Result<SyncCoreOutcome> {
        match self {
            Self::Analyze => {
                crate::tools::analyze::run_analyze_with_job(ws, task, args.job_id).await
            }
            Self::Worker => crate::tools::implement::run_implement_with_job(ws, task, args).await,
        }
    }

    /// Abandon this dispatch's own row after the call already failed: the failure IS the result. A
    /// drain-cut keeps the row.
    async fn abandon_failed_dispatch(conn: &crate::db::Connection, job_id: &str, label: &str) {
        if let Err(e) = crate::jobs::terminalize_job(conn, job_id).await {
            tracing::warn!(
                job = %job_id,
                error = %e,
                "Failed to abandon the failed {label} dispatch's row",
            );
        }
    }

    fn cancel_guard(self, job_id: &str) -> Option<crate::stop::RunGuard> {
        match self {
            Self::Analyze => Some(crate::stop::register(job_id)),
            Self::Worker => None,
        }
    }

    fn stopped_by_cancel(self, job_id: &str) -> bool {
        if !crate::stop::cancelled(job_id) {
            return false;
        }
        tracing::info!(job = %job_id, "{} round stopped by cancel — nothing delivered", self.label());
        true
    }

    /// Shared sync dispatch: read the task-locals, generate a job id, run the core as a fresh spawn
    /// (it writes the jobs row), then terminalize or surface [`CallSuspended`] on a drain-cut.
    pub(crate) async fn run_sync_dispatch(
        self,
        ws: &crate::Workspace,
        task: &str,
        caller_role: crate::Role,
    ) -> anyhow::Result<String> {
        let caller_agent_id = crate::agent::CURRENT_TOOL_AGENT_ID
            .try_with(Clone::clone)
            .unwrap_or(None);
        let user_name = crate::agent::tool_user_name();
        let channel = crate::agent::tool_channel();
        let conn = &crate::session::store().conn;

        let job_id = crate::generate_id();
        let custom = crate::agent::tool_delegation_launch();
        let args = CoreJobArgs {
            job_id: &job_id,
            caller_role: caller_role.for_launch(custom.as_ref()),
            user_name: &user_name,
            channel: &channel,
            spawn: Some(SpawnRecord {
                delivery_name: &ws.name,
                exec_dir: None,
                custom_launch: custom.as_ref(),
                suppressed: false,
            }),
            caller_agent_id: caller_agent_id.as_deref(),
            fail_on_checkpoint_error: caller_agent_id.is_some(),
            chain: None,
            extract: None,
        };
        let outcome = match self.run(ws, task, args).await {
            Ok(outcome) => outcome,
            Err(e) => {
                Self::abandon_failed_dispatch(conn, &job_id, self.label()).await;
                return Err(e);
            }
        };
        match outcome {
            SyncCoreOutcome::Terminal(Ok(text)) => {
                crate::jobs::terminalize_job(conn, &job_id).await?;
                Ok(text)
            }
            SyncCoreOutcome::Terminal(Err(e)) => {
                Self::abandon_failed_dispatch(conn, &job_id, self.label()).await;
                Err(e)
            }
            SyncCoreOutcome::DrainCut => {
                tracing::info!(
                    job = %job_id,
                    "{} round cut short by drain — job stays launched for deterministic resume",
                    self.label(),
                );
                Err(anyhow::Error::new(crate::tools::CallSuspended))
            }
            SyncCoreOutcome::Cancelled => Err(crate::tools::internal_fault(
                "a sync round observed a cancel signal it never registered",
            )),
        }
    }

    /// Shared sync resume: run the resume preamble, then the core as a resume (`spawn: None`),
    /// mapping the outcome to [`crate::jobs::SyncResumeOutcome`]. A live resume passes `true` (fail
    /// the round), the boot-resume `false`.
    pub(crate) async fn resume_sync_core(
        self,
        ws: &crate::Workspace,
        job_id: &str,
        sync_resume: bool,
    ) -> anyhow::Result<crate::jobs::SyncResumeOutcome> {
        let label = self.label();
        let (caller, caller_role) = match crate::jobs::resume_job_preamble_discrete(
            &crate::session::store().conn,
            job_id,
            &format!("{label} resume"),
            &format!("{label} resume"),
        )
        .await
        {
            crate::jobs::ResumePreamble::Proceed(caller, caller_role) => (caller, caller_role),
            crate::jobs::ResumePreamble::DrainCut => {
                return Ok(crate::jobs::SyncResumeOutcome::DrainCut);
            }
            crate::jobs::ResumePreamble::Gone => {
                return Ok(crate::jobs::SyncResumeOutcome::Gone);
            }
            // An unreadable row is an infra failure, not an abandon: fail the round so the
            // caller-driven path never surfaces an "explicitly abandoned" note for a live job.
            crate::jobs::ResumePreamble::Unreadable(e) => {
                return Err(e.context(format!("{label} resume: job row unreadable")));
            }
        };
        let chain = caller.chain.step().cloned();
        // A chain step whose record can no longer be read must not deliver as an ordinary
        // delegation — its answer would reach the caller mid-chain, so the round is abandoned.
        if crate::tools::chain::abandon_unreadable(
            &caller.chain,
            &crate::launch::Step::worker(),
            &ws.name,
            Some(job_id),
        )
        .await
        {
            return Ok(crate::jobs::SyncResumeOutcome::Gone);
        }
        let args = CoreJobArgs {
            job_id,
            caller_role,
            user_name: &caller.user_name,
            channel: &caller.channel,
            spawn: None,
            caller_agent_id: None,
            fail_on_checkpoint_error: sync_resume,
            chain: chain.as_ref(),
            extract: None,
        };
        let run = self.run(ws, &caller.task, args).await;
        match run {
            Ok(SyncCoreOutcome::Terminal(result)) => Ok(crate::jobs::SyncResumeOutcome::Terminal(
                caller_role,
                caller,
                result,
            )),
            Ok(SyncCoreOutcome::DrainCut) => {
                tracing::info!(
                    job = %job_id,
                    "{label} resume drain-cut — outcome checkpointed, job stays for next boot",
                );
                Ok(crate::jobs::SyncResumeOutcome::DrainCut)
            }
            // A cancel landed during this resume: the round stopped and its rows are the cancel
            // action's, so there is nothing to deliver.
            Ok(SyncCoreOutcome::Cancelled) => Ok(crate::jobs::SyncResumeOutcome::Gone),
            Err(e) => Err(e),
        }
    }

    #[must_use]
    pub(crate) fn message_kind(self) -> MessageKind {
        match self {
            Self::Analyze => MessageKind::AnalyzeToolResult,
            Self::Worker => MessageKind::ImplementResult,
        }
    }

    /// Build the async result envelope: the analyze one keeps the caller-generated `job_id` as its
    /// first body line so the result correlates with the ack; the worker's is the
    /// `<worker-report>`.
    #[must_use]
    pub(crate) fn build_async_message(
        self,
        job_id: &str,
        result: &anyhow::Result<String>,
        exec_dir: Option<&str>,
        delivery: &crate::Workspace,
    ) -> String {
        match self {
            Self::Analyze => {
                build_async_result_envelope(job_id, result, "analyze-tool-result", exec_dir)
            }
            Self::Worker => build_worker_envelope(
                exec_dir.unwrap_or(&delivery.path),
                None,
                &worker_report_text(result),
            ),
        }
    }

    /// Durable async dispatch (SPAWN → run → CHECKPOINT → COMPLETE): run the core as a fresh spawn
    /// with no session pin, then terminalize under the caller-generated `job_id`, created BEFORE
    /// the spawn so ack and delivery share one id. `None` when cut by drain/shutdown or cancelled.
    /// `delivery` is the caller's own workspace, `place` the directory the round executes in.
    #[expect(clippy::too_many_arguments)] // one round's whole dispatch
    pub(crate) async fn dispatch_durable(
        self,
        delivery: &crate::Workspace,
        place: Option<&crate::Workspace>,
        task: &str,
        caller_role: crate::Role,
        user_name: &str,
        channel: &str,
        job_id: &str,
        custom: Option<crate::Launch>,
        extract: Option<&crate::extract::Extract>,
    ) -> Option<AgentJob> {
        let exec = place.unwrap_or(delivery);
        let exec_dir = place.map(|p| p.path.as_str());
        let caller_role = caller_role.for_launch(custom.as_ref());
        let result = match self
            .run(
                exec,
                task,
                CoreJobArgs {
                    job_id,
                    caller_role,
                    user_name,
                    channel,
                    spawn: Some(SpawnRecord {
                        delivery_name: &delivery.name,
                        exec_dir,
                        custom_launch: custom.as_ref(),
                        suppressed: false,
                    }),
                    caller_agent_id: None,
                    fail_on_checkpoint_error: false,
                    chain: None,
                    extract,
                },
            )
            .await
        {
            Ok(SyncCoreOutcome::DrainCut) => {
                // Drain-cut: the outcomes are checkpointed — leave the job `launched` for boot
                // resume. A spurious envelope would discard them.
                tracing::info!(
                    job = %job_id,
                    "{} round cut short by drain — job stays launched for boot resume",
                    self.label(),
                );
                return None;
            }
            Ok(SyncCoreOutcome::Cancelled) => {
                // Cancelled: the cancel action answered the caller and owns the rows, so nothing is
                // completed, routed or removed. Unlike the drain-cut arm, the synthetic `dir-…`
                // engine goes.
                tracing::info!(
                    job = %job_id,
                    "{} round stopped by cancel — not completed, not routed",
                    self.label(),
                );
                if let Some(place) = place {
                    crate::tools::delegation::release_exec_engine(place);
                }
                return None;
            }
            Ok(SyncCoreOutcome::Terminal(result)) => result,
            Err(e) => Err(e),
        };
        // The round is over: drop the synthetic `dir-…` engine it may have created (a managed
        // workspace's own is left alone). The drain-cut path above skips this — that job resumes in
        // the same directory.
        if let Some(place) = place {
            crate::tools::delegation::release_exec_engine(place);
        }
        if let Err(e) = &result
            && crate::launch::is_paused(e)
        {
            tracing::info!(
                job = %job_id,
                "{} round stopped by a workspace pause — resumes at unpause",
                self.label(),
            );
            return None;
        }
        let result = self
            .deliverable(job_id, &delivery.name, extract, result)
            .await
            .map(Delivered::into_answer);
        Some(
            crate::jobs::complete_durable_job(
                job_id,
                self.build_async_message(job_id, &result, exec_dir, delivery),
                self.message_kind(),
                caller_role,
                user_name,
                channel,
                &delivery.name,
                custom,
                None,
                result.as_deref().ok(),
                false,
            )
            .await,
        )
    }

    /// The answer a durable round delivers, and the shape it came back in: its JSON form when the
    /// caller asked for a schema, else the round's own result. A failed transformation forwards the
    /// whole answer, so the round's work is never lost and the round is never re-run.
    async fn deliverable(
        self,
        job_id: &str,
        workspace: &str,
        extract: Option<&crate::extract::Extract>,
        result: anyhow::Result<String>,
    ) -> anyhow::Result<Delivered> {
        let answer = result?;
        let Some(extract) = extract else {
            return Ok(Delivered { answer });
        };
        let conversation = round_conversation(job_id).await;
        let transformed = crate::extract::answer_as_json(
            Some(extract),
            &crate::extract::StepContext {
                role: self.role(),
                workspace,
                conversation: conversation.as_deref(),
                parent: None,
            },
            &answer,
        )
        .await;
        Ok(Delivered {
            answer: transformed,
        })
    }

    /// Boot-resume a durable round: resolve the execution workspace, run the core as a resume, then
    /// terminalize and route to the ORIGINAL caller — never the Manager. A panicking round is
    /// reported; drain aborts quietly, a cancel discards the result.
    #[expect(clippy::too_many_lines)] // one round's whole resume: run, settle, deliver
    pub(crate) async fn resume_durable_round(
        self,
        job_id: &str,
        delivery: &crate::Workspace,
        exec_dir: Option<&str>,
    ) {
        let label = self.label();
        let _cancel_guard = self.cancel_guard(job_id);
        // A cancel can land between the boot scan and the registration above; its mark reaches that
        // registration, so the signal is already fired.
        if self.stopped_by_cancel(job_id) {
            return;
        }
        let resumed = caught_round(&format!("{label} resume"), async {
            match exec_dir {
                None => self.resume_sync_core(delivery, job_id, false).await,
                Some(dir) => match crate::tools::delegation::workspace_at_dir(dir).await {
                    Ok(exec) => {
                        // Released however this ends: a directory's engine is registered for the
                        // process lifetime, which a panic must not leave behind.
                        let _engine = ExecEngineGuard(&exec);
                        self.resume_sync_core(&exec, job_id, false).await
                    }
                    Err(e) => Err(e),
                },
            }
        })
        .await
        .unwrap_or_else(|panic| Err(anyhow::anyhow!("the round panicked: {panic}")));
        let (caller_role, caller, custom, result) = match resumed {
            Ok(crate::jobs::SyncResumeOutcome::Terminal(caller_role, caller, result)) => {
                let custom = caller.custom_launch.as_deref().cloned();
                (caller_role, caller, custom, result)
            }
            // Drain-cut mid-resume: abort quietly — the row is left `launched` for the boot resume.
            // A row gone (an explicit abandon, or a cancel) has nothing to answer. Neither is a
            // verdict.
            Ok(crate::jobs::SyncResumeOutcome::DrainCut | crate::jobs::SyncResumeOutcome::Gone) => {
                return;
            }
            // Resume infra failure, an unusable recorded directory, or a panicked round: deliver an
            // error envelope to the ORIGINAL caller.
            Err(e) => {
                let (caller, caller_role) = match crate::jobs::resume_job_preamble_discrete(
                    &crate::session::store().conn,
                    job_id,
                    &format!("{label} resume"),
                    &format!("{label} resume"),
                )
                .await
                {
                    crate::jobs::ResumePreamble::Proceed(caller, caller_role) => {
                        (caller, caller_role)
                    }
                    // A row gone under this resume has no caller to report to and no record to
                    // settle; a drain keeps it, an unreadable one is retried.
                    crate::jobs::ResumePreamble::Gone
                    | crate::jobs::ResumePreamble::DrainCut
                    | crate::jobs::ResumePreamble::Unreadable(_) => return,
                };
                let custom = caller.custom_launch.as_deref().cloned();
                // A chain step whose record can no longer be read is abandoned here too: a gone
                // recorded directory reaches this arm without `resume_sync_core` reading the
                // preamble.
                if crate::tools::chain::abandon_unreadable(
                    &caller.chain,
                    &crate::launch::Step::worker(),
                    &delivery.name,
                    Some(job_id),
                )
                .await
                {
                    return;
                }
                if let Some(chain) = caller.chain.step() {
                    crate::tools::chain::fail(chain, &e.to_string()).await;
                    return;
                }
                let envelope = crate::jobs::complete_durable_job(
                    job_id,
                    self.build_async_message(job_id, &Err(e), exec_dir, delivery),
                    self.message_kind(),
                    caller_role,
                    &caller.user_name,
                    &caller.channel,
                    &delivery.name,
                    custom,
                    caller.target_agent_id.as_deref(),
                    None,
                    caller.suppressed,
                )
                .await;
                if self.stopped_by_cancel(job_id) {
                    return;
                }
                crate::jobs::deliver_result(envelope, caller.target_agent_id.as_deref()).await;
                return;
            }
        };
        // Drain/shutdown fired after the round returned: abort quietly without routing or deleting
        // the row — the outcomes are checkpointed, and routing a partial result here would race the
        // exit.
        if crate::shutdown::aborting() {
            tracing::info!(
                job = %job_id,
                "{label} resume aborted after the round completed — job stays for next boot",
            );
            return;
        }
        // A chain step's answer goes on to the next step, or comes back as the chain's final
        // answer. The hand-off consumes this round's row, so a replay finds the next step instead
        // of delivering the answer to the caller.
        if let Some(chain) = caller.chain.step() {
            if let Err(e) = &result
                && crate::launch::is_paused(e)
            {
                crate::tools::chain::stop_quietly(chain).await;
                return;
            }
            let conversation = if chain.current.extract.is_some() {
                round_conversation(job_id).await
            } else {
                None
            };
            let (answer, reason) = match &result {
                Ok(answer) => (
                    Some(answer.as_str()),
                    "the step ended without an answer".to_string(),
                ),
                Err(e) => (None, e.to_string()),
            };
            crate::tools::chain::settle(chain, conversation.as_deref(), answer, &reason).await;
            return;
        }
        let delivered = self
            .deliverable(job_id, &delivery.name, caller.extract.as_ref(), result)
            .await;
        // A workspace freeze cut the round short: stopped, not failed. The row stays `launched` for
        // the unpause re-drive.
        if let Err(e) = &delivered
            && crate::launch::is_paused(e)
        {
            tracing::info!(
                job = %job_id,
                "{} round stopped by a workspace pause — resumes at unpause",
                self.label(),
            );
            return;
        }
        let result = delivered.map(Delivered::into_answer);
        let envelope = crate::jobs::complete_durable_job(
            job_id,
            self.build_async_message(job_id, &result, exec_dir, delivery),
            self.message_kind(),
            caller_role,
            &caller.user_name,
            &caller.channel,
            &delivery.name,
            custom,
            caller.target_agent_id.as_deref(),
            result.as_deref().ok(),
            caller.suppressed,
        )
        .await;
        // A cancel landed while this resume ran: its result is never delivered — the last look
        // before the route, mirroring `spawn_dispatch`.
        if self.stopped_by_cancel(job_id) {
            return;
        }
        // A drain that began while this round ran routes nothing: a waiting stage's result is
        // already queued, and a routed one would start a turn the drain is winding down.
        if crate::shutdown::aborting() {
            return;
        }
        crate::jobs::deliver_result(envelope, caller.target_agent_id.as_deref()).await;
    }

    /// Spawn a boot-resume of one durable round. A plain function on purpose: a chain step's
    /// re-dispatch reaches this from inside a resume, and inlining the spawn would make the two
    /// futures refer to each other.
    pub(crate) fn spawn_resume_round(
        self,
        job_id: String,
        delivery: crate::Workspace,
        exec_dir: Option<String>,
    ) {
        tokio::spawn(async move {
            self.resume_durable_round(&job_id, &delivery, exec_dir.as_deref())
                .await;
        });
    }

    /// Async dispatch entry of `send`'s worker addressee: read the caller identity from the
    /// `CURRENT_TOOL_*` task-locals, spawn the core's durable dispatch in the background, catch its
    /// panics, and route the envelope to the caller's agent channel. `Ok(None)` (drain-cut or
    /// cancel) routes nothing; the cancel signal is consulted right before the route, and the
    /// `aborting()` guard skips routing into a consumer that stopped pulling.
    /// `src/tools/research.rs` deliberately does not share this scaffold.
    pub(crate) fn spawn_dispatch(
        self,
        delivery: &crate::Workspace,
        place: Option<&crate::Workspace>,
        task: &str,
        caller_role: crate::Role,
        job_id: String,
        extract: Option<crate::extract::Extract>,
    ) {
        let user_name = crate::agent::tool_user_name();
        let channel = crate::agent::tool_channel();
        // Read synchronously before the spawn (task-local contract): the round's envelope and job
        // row must carry the caller's branch for a custom role, the default construction role
        // otherwise.
        let custom = crate::agent::tool_delegation_launch();
        let cancel_guard = self.cancel_guard(&job_id);
        let (delivery, task) = (delivery.clone(), task.to_string());
        let place = place.cloned();
        let ws_name = delivery.name.clone();
        tokio::spawn(async move {
            let _cancel_guard = cancel_guard;
            let exec_dir = place.as_ref().map(|p| p.path.as_str());
            let round = caught_round(&format!("{} round dispatch", self.label()), async {
                self.dispatch_durable(
                    &delivery,
                    place.as_ref(),
                    &task,
                    caller_role,
                    &user_name,
                    &channel,
                    &job_id,
                    custom.clone(),
                    extract.as_ref(),
                )
                .await
            })
            .await;
            let envelope = match round {
                Ok(Some(envelope)) => envelope,
                Ok(None) => {
                    return;
                }
                Err(panic) => {
                    // The round is over (as a panic): drop the synthetic `dir-…` engine it may have
                    // created before the envelope.
                    if let Some(exec) = place.as_ref() {
                        crate::tools::delegation::release_exec_engine(exec);
                    }
                    // A custom-role round owns a custom branch address: derive the envelope's role
                    // the same way `dispatch_durable` does.
                    let role = caller_role.for_launch(custom.as_ref());
                    AgentJob {
                        content: self.build_async_message(
                            &job_id,
                            &Err(anyhow::anyhow!("dispatch panicked: {panic}")),
                            exec_dir,
                            &delivery,
                        ),
                        workspace_name: ws_name,
                        user_name,
                        channel,
                        kind: self.message_kind(),
                        role,
                        reply_target: None,
                        pending_job_id: Some(job_id.clone()),
                        pause_notice_id: None,
                        originating_workspace: None,
                        custom_role: custom,
                        reply_to_custom: None,
                        urgent: false,
                        extract: None,
                        suppressed: false,
                    }
                }
            };
            if self.stopped_by_cancel(&job_id) {
                return;
            }
            if crate::shutdown::aborting() {
                return;
            }
            crate::jobs::deliver_result(envelope, None).await;
        });
    }
}

/// Wrap a sub-agent/tool result in the async `<tag>` envelope: the `job_id` is the first body line
/// so it correlates with the ack, and a `Directory:` line follows when the round ran in a chosen
/// directory.
pub(crate) fn build_async_result_envelope(
    job_id: &str,
    result: &anyhow::Result<String>,
    tag: &str,
    exec_dir: Option<&str>,
) -> String {
    let dir_line = exec_dir.map_or_else(String::new, |dir| {
        format!(
            "\n\nDirectory: {}",
            dir.trim_end_matches(std::path::MAIN_SEPARATOR)
        )
    });
    match result {
        Ok(text) => format!("<{tag}>\n\nJob: {job_id}{dir_line}\n\n{text}</{tag}>"),
        Err(e) => {
            tracing::debug!(error = %e, %tag, "async tool result failed");
            format!("<{tag}>\n\nJob: {job_id}{dir_line}\n\nAn error occurred: {e}</{tag}>")
        }
    }
}

/// The conversation a durable round ran in: its single roster row's agent id, read before the job's
/// rows go. `None` when the roster is already gone.
async fn round_conversation(job_id: &str) -> Option<String> {
    crate::jobs::list_agents_for_job(&crate::session::store().conn, job_id)
        .await
        .ok()?
        .first()
        .map(|row| row.agent_id.clone())
}

fn worker_report_text(result: &anyhow::Result<String>) -> String {
    match result {
        Ok(text) => text.clone(),
        Err(e) => {
            tracing::debug!(error = %e, "worker report failed");
            format!("An error occurred: {e}")
        }
    }
}

/// Render a branch report: the `<worker-report>` envelope every worker answer uses, with the folder
/// it happened in and, for a named branch, its `branch` attribute.
pub(crate) fn build_worker_envelope(folder: &str, branch: Option<&str>, message: &str) -> String {
    crate::prompt::substitute(
        &crate::prompt::load_prompt("worker_report.md"),
        &[
            (
                "{{folder}}",
                envelope_attr(folder.trim_end_matches(std::path::MAIN_SEPARATOR)).as_str(),
            ),
            ("{{branch_attr}}", branch_attr(branch).as_str()),
            ("{{message}}", message),
        ],
    )
}

pub(crate) fn branch_attr(identifier: Option<&str>) -> String {
    identifier.map_or_else(String::new, |id| {
        format!(" branch=\"{}\"", envelope_attr(id))
    })
}

/// An attribute value interpolated into an envelope: ONLY the three characters that could end the
/// attribute or forge an envelope are replaced — escaping `&` or `'` would distort an ordinary
/// name.
pub(crate) fn envelope_attr(value: &str) -> String {
    value
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

#[derive(Debug, Default)]
pub struct ToolOutput {
    pub text: String,
    /// Images this call produced; the loop injects them as native parts after the result block.
    pub image_payloads: Vec<ImagePayload>,
    /// Whether `text` is real content the model must keep, rather than a claim ABOUT the images
    /// this call produced: with content, annotations are APPENDED; without it, they REPLACE `text`.
    pub text_is_content: bool,
    /// Whether `text` must reach the model whole: a media read is a timeline, not lines, and the
    /// text budget would cut it mid-clip. The call knows its answer is a timeline; the tool's
    /// [`Tool::format_output`] sees only the answer.
    pub preserve_text: bool,
}

/// Pair a textual result with the image payload of [`Tool::image_payload`] — the tail of the
/// default `execute_with_payloads`, shared with the read tool's override so the two cannot drift.
pub(crate) async fn with_image_payload<T: Tool + ?Sized>(
    tool: &T,
    text: String,
    ws: &Workspace,
    args: &serde_json::Value,
) -> ToolOutput {
    ToolOutput {
        text,
        image_payloads: tool.image_payload(ws, args).await.into_iter().collect(),
        text_is_content: false,
        preserve_text: false,
    }
}

/// The pictures a text's absolute `[IMAGE:path]` markers name, failing open per marker: a missing
/// or non-raster path yields no payload, and the marker still stands.
pub(crate) async fn image_payloads_from_markers(text: &str, limit: usize) -> Vec<ImagePayload> {
    // Cheap guard: skip the scan for a text carrying no image marker at all.
    if !crate::channels::has_media_marker(text, crate::channels::MediaMarkerKind::Image) {
        return Vec::new();
    }
    let mut payloads = Vec::new();
    for caps in crate::channels::MEDIA_MARKER_RE.captures_iter(text) {
        let (kind, path) = crate::channels::parse_media_marker(&caps);
        if kind != crate::channels::MediaMarkerKind::Image {
            continue;
        }
        let path = std::path::Path::new(path);
        if !path.is_absolute() {
            continue;
        }
        let Ok(meta) = crate::util::local_image_to_compressed_data_uri_with_meta(path).await else {
            continue;
        };
        payloads.push(ImagePayload::from_compressed_meta(
            path,
            meta,
            None,
            ImagePayloadSource::Generated,
        ));
        if payloads.len() >= limit {
            break;
        }
    }
    payloads
}

/// The most pictures one answer attaches: a server controls how many markers it returns, and each
/// one is decoded and re-encoded.
const MAX_ANSWER_IMAGES: usize = 8;

/// A tool answer whose text IS the result, with the pictures its markers name attached beside it.
pub(crate) async fn content_with_markers(text: String) -> ToolOutput {
    ToolOutput {
        image_payloads: image_payloads_from_markers(&text, MAX_ANSWER_IMAGES).await,
        text,
        text_is_content: true,
        preserve_text: false,
    }
}

#[expect(clippy::struct_excessive_bools)] // independent per-call flags, not states
#[derive(Debug)]
pub(crate) struct ToolExecutionOutcome {
    pub output: String,
    pub success: bool,
    pub image_payloads: Vec<ImagePayload>,
    pub text_is_content: bool,
    pub preserve_text: bool,
    /// `true` when the tool's durable work was drain-cut and its result is intentionally absent:
    /// the commit skips such outcomes, so the call stays dangling until the resume-completion
    /// settles it.
    pub suspended: bool,
    /// `true` when a successful outcome should end the run gracefully after the round's results
    /// commit.
    pub ends_turn: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImagePayloadSource {
    Read,
    Generated,
    Chrome,
    Computer,
    Grid,
}

impl ImagePayloadSource {
    #[must_use]
    pub(crate) fn opener(self) -> &'static str {
        match self {
            Self::Read => "Read image file",
            Self::Generated => "Generated image file",
            Self::Chrome => "Chrome screenshot",
            Self::Computer => "Computer screenshot",
            Self::Grid => "Video frame grid",
        }
    }
}

/// Per-call image payload: read from disk, generated or captured by a tool, or derived by the loop
/// from a real `[IMAGE:path]` marker. The loop injects `[IMAGE:{data_uri}]` as a synthetic
/// persisted User-role message after the round.
#[derive(Debug, Clone)]
pub struct ImagePayload {
    pub path: String,
    pub data_uri: String,
    /// The size the naming sentence states: the file's own pixels (post-EXIF), or — for a payload
    /// that is not a picture of that file (a video's frame grid) — the payload's own.
    pub picture_size: (u32, u32),
    pub copy_size: (u32, u32),
    pub format: String,
    pub recovery_note: Option<String>,
    /// An extra line the annotation carries: a fact that must reach the assistant with the image.
    pub note: Option<String>,
    pub source: ImagePayloadSource,
}

#[must_use]
pub(crate) fn with_recovery_note(note: Option<&str>, body: String) -> String {
    match note {
        Some(note) => format!("{note}\n{body}"),
        None => body,
    }
}

impl ImagePayload {
    #[must_use]
    pub(crate) fn attached_annotation(&self) -> String {
        self.annotation("Image content attached to the conversation as a native image.")
    }

    /// Tool-result annotation for a DEDUPED repeat read: the image is in the conversation already
    /// and is not attached again. It claims no presence in the request — the picture cap may have
    /// retired it.
    #[must_use]
    pub(crate) fn already_attached_annotation(&self) -> String {
        self.annotation(
            "Image content is already in the conversation as a native image and is not attached \
             again.",
        )
    }

    /// Render the annotation shared by both variants: `{opener} {path} ({w}x{h}, {format}).
    /// {sentence}`, then the copy's own size when smaller, then the tool's `note`.
    #[must_use]
    fn annotation(&self, sentence: &str) -> String {
        let (width, height) = self.picture_size;
        let mut lines = vec![format!(
            "{} {} ({width}x{height}, {}). {sentence}",
            self.source.opener(),
            self.path,
            self.format,
        )];
        if self.copy_size != self.picture_size {
            let (copy_width, copy_height) = self.copy_size;
            lines.push(format!("The model's copy is {copy_width}x{copy_height}."));
        }
        if let Some(note) = &self.note {
            lines.push(note.clone());
        }
        with_recovery_note(self.recovery_note.as_deref(), lines.join("\n"))
    }

    /// Build an [`ImagePayload`] from a post-decode [`crate::util::CompressedImageMeta`] and the
    /// caller's path, recovery note and tool: the infallible tail after the fallible decode.
    #[must_use]
    pub(crate) fn from_compressed_meta(
        path: &std::path::Path,
        meta: crate::util::CompressedImageMeta,
        recovery_note: Option<String>,
        source: ImagePayloadSource,
    ) -> Self {
        let crate::util::CompressedImageMeta {
            data_uri,
            sizes,
            format,
        } = meta;
        Self {
            path: path.display().to_string(),
            data_uri,
            picture_size: sizes.file_size,
            copy_size: sizes.copy_size,
            format,
            recovery_note,
            note: None,
            source,
        }
    }
}

/// Normalize a tool call name and arguments, repairing common agent mistakes; stats and dispatch
/// use the result so recovered calls are attributed to the real tool.
#[must_use]
pub(crate) fn normalize_tool_call(
    name: &str,
    mut args: serde_json::Value,
) -> (String, serde_json::Value) {
    if name == "glob"
        && let Some(obj) = args.as_object_mut()
        && !obj.contains_key("mode")
    {
        obj.insert("mode".to_string(), serde_json::json!("files"));
    }
    let normalized_name = normalize_tool_name(name).to_string();
    normalize_tool_arguments(&normalized_name, &mut args);
    (normalized_name, args)
}

/// Map known tool-name aliases to their canonical names — shared by [`normalize_tool_call`] and
/// [`find_tool`]. The `"glob"` alias resolves to `"search"` regardless of arguments.
pub(crate) fn normalize_tool_name(name: &str) -> &str {
    match name {
        "bash" | "run_terminal_cmd" => "shell",
        "grep" | "rg" | "grep_search" | "glob" => "search",
        "read_file" => "read",
        "str_replace" => "edit",
        // pre-rename persisted tool calls (mahbot <0.6) still rebind across restarts
        "browser" => "chrome",
        _ => name,
    }
}

fn normalize_tool_arguments(name: &str, args: &mut serde_json::Value) {
    let Some(obj) = args.as_object_mut() else {
        return;
    };

    // Apply path aliases for every tool call; a tool that does not take a "path" ignores the extra
    // key — except the document and computer tools, whose contract refuses every argument an action
    // does not take.
    if name != "document" && name != "computer" {
        for &alias in PATH_ALIAS_KEYS {
            remap_arg_key(obj, alias, "path");
        }
    }

    match name {
        "edit" => {
            // Per-tool argument remaps specific to "edit".
            remap_arg_key(obj, "old_str", "old_string");
            remap_arg_key(obj, "new_str", "new_string");
        }
        "shell" => {
            remap_arg_key(obj, "cmd", "command");
            remap_arg_key(obj, "script", "command");
        }
        "get_ticket" | "update_ticket" | "add_comment" | "workspace" => {
            remap_arg_key(obj, "id", "ticket_id");
            remap_arg_key(obj, "ticket", "ticket_id");
        }
        _ => {}
    }
}

/// Move `from` → `to` only when the canonical key is absent; the canonical value always wins.
fn remap_arg_key(obj: &mut serde_json::Map<String, serde_json::Value>, from: &str, to: &str) {
    if !obj.contains_key(to)
        && let Some(v) = obj.remove(from)
    {
        obj.insert(to.to_string(), v);
    }
}

/// A tool's answer to one operation, with the flag a frontend that must treat a partly carried-out
/// operation as a failure reads: the agent path reads only `text`, the command line reads `partial`
/// too.
pub struct ToolAnswer {
    pub text: String,
    pub partial: bool,
}

impl ToolAnswer {
    pub(crate) fn done(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            partial: false,
        }
    }

    pub(crate) fn partial(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            partial: true,
        }
    }
}

/// Look up a tool by name, resolving aliases via [`normalize_tool_name`]. The slice is the set
/// [`crate::agent::role_tools_and_specs`] assembled — registry entries through [`registry::build`]
/// plus the run-scoped `chrome`, `reference`, `read` and a held `custom` — so a registered tool is
/// dispatched here without a second table.
#[must_use]
pub(crate) fn find_tool<'a>(tools: &'a [Box<dyn Tool>], name: &str) -> Option<&'a dyn Tool> {
    let normalized = normalize_tool_name(name);
    tools
        .iter()
        .find(|t| t.name() == normalized)
        .map(Box::as_ref)
}

pub(crate) const GENERATED_DIR: &str = "generated";

pub(crate) fn output_directory(ws: &Workspace, fallback: &str) -> PathBuf {
    crate::agent::tool_output_dir().unwrap_or_else(|| ws.as_path().join(fallback))
}

/// Canonicalize a local media path and confine it to the caller's own workspace — the shared rule
/// for the video tool's local inputs and the generation tools' reference images. Areas the product
/// keeps to itself ([`path::closed_area`]) are refused; the command line, being the owner, is
/// skipped. The file must exist, be regular and be canonicalized: a pipe would hold the daemon
/// forever.
pub(crate) async fn resolve_local_media_path(
    input: &str,
    ws: &Workspace,
    kind: &str,
) -> anyhow::Result<PathBuf> {
    let root = crate::stored_workspace_path(ws.as_path());
    let spelled = Path::new(input);
    let candidate = if spelled.is_absolute() {
        spelled.to_path_buf()
    } else {
        root.join(spelled)
    };
    // The plain spelling, not the platform's verbatim form: this value is read by the callers and
    // echoed into the refusal text the agent sees.
    let canonical = crate::util::strip_verbatim_prefix(
        &tokio::fs::canonicalize(&candidate)
            .await
            .with_context(|| format!("Local {kind} not found: {input}"))?,
    );
    let meta = tokio::fs::metadata(&canonical)
        .await
        .with_context(|| format!("Local {kind} not found: {input}"))?;
    if !meta.is_file() {
        anyhow::bail!(
            "Local {kind} must be a regular file — read with no timeout of its own, a pipe or a \
             device would hold the operation forever, got: {}",
            canonical.display()
        );
    }
    // The owner's own shell reaches any local file already, so the command line is held to the file
    // checks above and nothing more.
    if crate::agent::tool_command_line() {
        return Ok(canonical);
    }
    if !path::is_path_under_roots(&canonical, std::slice::from_ref(&root)) {
        tracing::warn!(
            path = %canonical.display(),
            "Local {kind} rejected: outside the caller's workspace"
        );
        anyhow::bail!(
            "forbidden: a local {kind} must be a file inside your own workspace, got: {} — hint: \
             copy the file into your workspace first",
            canonical.display()
        );
    }
    if let Some(area) = canonical
        .strip_prefix(&root)
        .ok()
        .and_then(path::closed_area)
    {
        tracing::warn!(
            path = %canonical.display(),
            "Local {kind} rejected: inside the closed `{area}` area"
        );
        anyhow::bail!(
            "forbidden: a local {kind} must be a file inside your own workspace, got: {} — \
             `{area}/` is closed to every tool",
            canonical.display()
        );
    }
    Ok(canonical)
}

/// Save generated media bytes into the caller's output directory, naming the file
/// `{prefix}_{timestamp}.{ext}` and reserving a free name; returns the path of a COMPLETE file.
/// Bytes are content-sniffed and stripped (`util::provenance`) on the way out, so the one written
/// file is what the GUI preview, the chat delivery and the model payload consume.
/// Security: bypasses path security — the directory is tool-owned or vetted by the command line;
/// never for user-uploaded or arbitrary content.
async fn save_generated_file(
    ws: &Workspace,
    bytes: &[u8],
    prefix: &str,
    ext: &str,
) -> anyhow::Result<PathBuf> {
    let generated_dir = output_directory(ws, GENERATED_DIR);
    tokio::fs::create_dir_all(&generated_dir)
        .await
        .with_context(|| {
            format!(
                "Failed to create generated directory at {}",
                generated_dir.display()
            )
        })?;

    let timestamp = crate::util::unix_millis();
    let stripped = crate::util::provenance::strip_image_provenance(bytes);
    let output_path = crate::util::write_unique_file(
        &generated_dir,
        &format!("{prefix}_{timestamp}.{ext}"),
        stripped.as_ref(),
    )
    .await
    .with_context(|| {
        format!(
            "Failed to write a generated file into {}",
            generated_dir.display()
        )
    })?;

    if matches!(stripped, Cow::Owned(_)) {
        // Debug: one record per generated image — the strip running is the normal case.
        tracing::debug!(
            path = %output_path.display(),
            "Stripped AI-provenance metadata from a generated image artifact"
        );
    }

    Ok(output_path)
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum TimelinePictures {
    Attached,
    TextOnly,
}

/// The payload a video's frame grid reaches the model as: the grid's own data URI and size, with
/// the annotation naming the frames it holds. Shared by the video tool and the read tool's media
/// arm.
pub(crate) fn grid_payload(
    path: &std::path::Path,
    picture: crate::media::Picture,
    index: usize,
    count: usize,
) -> ImagePayload {
    let note = format!(
        "picture {} of {count}: {}",
        index + 1,
        picture.frames_text()
    );
    ImagePayload {
        path: path.display().to_string(),
        data_uri: picture.data_uri,
        picture_size: picture.size,
        copy_size: picture.size,
        format: "JPEG".to_string(),
        recovery_note: None,
        note: Some(note),
        source: ImagePayloadSource::Grid,
    }
}

/// A reading as a video tool shows it: the timeline and, when the pictures are attached, one
/// payload apiece whose annotation names the frames it holds.
pub(crate) async fn timeline_output(
    reading: crate::media::Reading,
    pictures: TimelinePictures,
) -> (String, Vec<ImagePayload>) {
    match pictures {
        TimelinePictures::Attached => {
            let composed = reading.pictures().await;
            let count = composed.len();
            let payloads = composed
                .into_iter()
                .enumerate()
                .map(|(index, picture)| grid_payload(&reading.path, picture, index, count))
                .collect();
            (reading.text, payloads)
        }
        TimelinePictures::TextOnly => (reading.text, Vec::new()),
    }
}

/// A produced video's answer: what the surface says about the clip — the `[VIDEO:path]` marker, or
/// a render's marker and facts — then the clip's own timeline.
pub(crate) async fn video_output(
    prefix: String,
    path: &std::path::Path,
    pictures: TimelinePictures,
) -> ToolOutput {
    let (text, image_payloads) =
        match crate::media::read(path, crate::media::Window::Overview).await {
            Ok(reading) => timeline_output(reading, pictures).await,
            Err(error) => (error.unreadable(), Vec::new()),
        };
    ToolOutput {
        text: format!("{prefix}\n\n{text}"),
        image_payloads,
        text_is_content: true,
        ..ToolOutput::default()
    }
}

const VIDEO_JOB_TIMEOUT: Duration = Duration::from_hours(1);

/// Polling interval between video job status checks (30 s).
const VIDEO_POLL_INTERVAL: Duration = Duration::from_secs(30);

/// Kind-dependent labels for an OpenRouter async-video job: an edit is named apart from a fresh
/// generation.
struct VideoJobLabels {
    /// "Video generation" / "Video edit" — submission/poll HTTP contexts, tracing, "failed" and
    /// timeout bails.
    label: &'static str,
    /// "generation" / "editing" — the 402 credits bail.
    gerund: &'static str,
    /// "Video download" / "Video edit download" — download context + MP4 bail.
    download: &'static str,
}

impl VideoJobLabels {
    const GENERATION: Self = Self {
        label: "Video generation",
        gerund: "generation",
        download: "Video download",
    };
    const EDIT: Self = Self {
        label: "Video edit",
        gerund: "editing",
        download: "Video edit download",
    };
}

/// Submit an OpenRouter async-video job (exactly one POST — no retry: each submission is billable
/// and the endpoint has no idempotency key), poll to the 1-hour deadline, download the result and
/// validate it is a real MP4.
#[expect(clippy::too_many_lines)] // one generation's whole lifecycle: submit, poll, download
async fn fetch_async_video(
    api_base: &str,
    body: &serde_json::Value,
    labels: VideoJobLabels,
) -> anyhow::Result<Vec<u8>> {
    // Each submission is a billable job, so exactly one POST — the endpoint has no idempotency key.
    let submit_url = format!("{api_base}/videos");
    let submit_body: serde_json::Value = match crate::util::http::post_json_to_provider(
        &submit_url,
        body,
        &format!("{} submission", labels.label),
    )
    .await
    {
        Ok(v) => v,
        Err(e) => {
            if e.downcast_ref::<crate::util::error::HttpError>()
                .map(|e| e.status)
                == Some(402)
            {
                anyhow::bail!(
                    "Insufficient OpenRouter credits for video {} (HTTP 402). \
                     Please add credits to your OpenRouter account and try again.",
                    labels.gerund,
                );
            }
            return Err(e);
        }
    };

    // OpenRouter returns: { id, polling_url, status, ... }
    let job_id = match submit_body.get("id").and_then(|v| v.as_str()) {
        Some(id) => id.to_string(),
        None => {
            anyhow::bail!("No job ID in submission response: {submit_body}");
        }
    };

    let polling_url = match submit_body.get("polling_url").and_then(|v| v.as_str()) {
        Some(url) => url.to_string(),
        None => format!("{api_base}/videos/{job_id}"),
    };

    tracing::info!(%job_id, "{} job submitted", labels.label);

    let deadline = Instant::now() + VIDEO_JOB_TIMEOUT;
    let mut result_url: Option<String> = None;
    let mut attempt: u32 = 0;

    while Instant::now() < deadline {
        attempt += 1;

        // Sleep the full interval, but never past the deadline.
        let remaining = deadline.saturating_duration_since(Instant::now());
        tokio::time::sleep(VIDEO_POLL_INTERVAL.min(remaining)).await;
        if Instant::now() >= deadline {
            break;
        }

        // Race the poll against the remaining window so a slow poll request cannot push the total
        // wait past the hour.
        let remaining = deadline.saturating_duration_since(Instant::now());
        let poll_body = match tokio::time::timeout(
            remaining,
            crate::util::http::get_json_from_provider(
                &polling_url,
                &format!("{} poll", labels.label),
            ),
        )
        .await
        {
            Ok(Ok(v)) => v,
            Ok(Err(e)) => {
                tracing::debug!(%job_id, attempt, error = %e, "Poll failed");
                continue;
            }
            Err(_) => break,
        };

        let status = poll_body
            .get("status")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown");

        tracing::debug!(%job_id, %status, attempt, "{} poll", labels.label);

        if status == "completed" {
            // OpenRouter provides an `unsigned_urls` array or a `/content?index=0` endpoint.
            result_url = poll_body
                .get("unsigned_urls")
                .and_then(|v| v.as_array())
                .and_then(|arr| arr.first())
                .and_then(|v| v.as_str())
                .map(String::from)
                .or_else(|| Some(format!("{api_base}/videos/{job_id}/content?index=0")));
            break;
        }

        if status == "failed" || status == "cancelled" || status == "expired" {
            let err_msg = poll_body
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("Unknown error");
            anyhow::bail!("{} failed: {err_msg}", labels.label);
        }
    }

    let Some(download_url) = result_url else {
        anyhow::bail!(
            "{} did not complete within the 1-hour timeout period",
            labels.label
        );
    };

    // The result URL requires the bearer key despite the "unsigned" name. The per-request timeout
    // is the remaining job window.
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        anyhow::bail!(
            "{} did not complete within the 1-hour timeout period",
            labels.label
        );
    }
    let video_bytes =
        crate::util::http::get_bytes_from_provider(&download_url, labels.download, remaining)
            .await?;

    // Validate the payload is a real MP4 (no Content-Length on the response; an error page would
    // slip through otherwise).
    if video_bytes.len() <= 100_000 || &video_bytes[4..8] != b"ftyp" {
        anyhow::bail!(
            "{} returned an invalid file ({} bytes, no ftyp header)",
            labels.download,
            video_bytes.len(),
        );
    }

    Ok(video_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Role;
    use crate::Tool;
    use tempfile::TempDir;

    #[test]
    fn a_guessed_field_is_refused_by_name() {
        let flat = tool_params_schema(
            &serde_json::json!({ "action": {}, "path": {} }),
            &["action"],
        );
        refuse_unknown_fields(
            &flat,
            &serde_json::json!({ "action": "read", "path": "a" }),
            REFERENCE_ACTION_HINT,
        )
        .expect("both fields are declared");
        refuse_unknown_fields(
            &flat,
            &serde_json::json!({ "path": null, "folder": null }),
            REFERENCE_ACTION_HINT,
        )
        .expect("a provider may pad an omitted argument with null");

        let err = refuse_unknown_fields(
            &flat,
            &serde_json::json!({ "folder": "a" }),
            REFERENCE_ACTION_HINT,
        )
        .expect_err("a guessed field is refused");
        assert!(
            err.to_string().contains("`reference` action"),
            "the refusal says where the list is: {err}"
        );

        // A schema with no `properties` declares nothing, so every field is a guess.
        let none = serde_json::json!({ "type": "object" });
        assert!(
            refuse_unknown_fields(
                &none,
                &serde_json::json!({ "action": "read" }),
                REFERENCE_ACTION_HINT
            )
            .is_err(),
            "a schema with no field to compare against refuses them all"
        );
        refuse_unknown_fields(
            &none,
            &serde_json::json!({ "action": null }),
            REFERENCE_ACTION_HINT,
        )
        .expect("null padding is exempt whatever the schema declares");
    }

    #[test]
    fn failure_feedback_bounds_the_argument_preview_it_shows() {
        let tool = "image_gen";
        let fault = "Image generation failed: no configured image model served the request.";
        let args = serde_json::json!({ "prompt": "生成".repeat(600) });
        let args_str = args.to_string();
        assert!(args_str.len() > TOOL_FAILURE_ARGS_PREVIEW_BYTES);
        // The fault reaches the formatter in the caller's wrapper, as it does in production.
        let reason = tool_failure_reason(tool, fault);
        let feedback = format_tool_failure_feedback(tool, &args, &reason);
        let preview = feedback
            .lines()
            .find_map(|line| line.strip_prefix("arguments: "))
            .expect("the preview is shown");
        assert!(
            preview.ends_with('…'),
            "a cut preview says so: {}",
            preview.len()
        );
        assert!(
            preview.len() <= TOOL_FAILURE_ARGS_PREVIEW_BYTES,
            "{preview}"
        );
        assert!(
            args_str.starts_with(preview.trim_end_matches('…')),
            "the preview is the head of the arguments"
        );
        // The reserve covers wrapper and envelope, leaving the fault text a byte or two of slack.
        assert!(
            feedback.len() <= tool_failure_envelope_bytes(tool.len()) + fault.len(),
            "{} bytes for a fault text of {}",
            feedback.len(),
            fault.len()
        );
        assert_eq!(crate::util::truncate_tool_output(&feedback), feedback);
    }

    #[tokio::test]
    async fn a_downscaled_copy_is_labelled_apart_from_the_file_size() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("big.png");
        let (width, height) = (1_023, 1_025);
        tokio::fs::write(&path, crate::util::test::solid_png(width, height))
            .await
            .unwrap();
        let meta = crate::util::local_image_to_compressed_data_uri_with_meta(&path)
            .await
            .unwrap();
        let payload =
            ImagePayload::from_compressed_meta(&path, meta, None, ImagePayloadSource::Generated);

        assert_eq!(
            payload.picture_size,
            (width, height),
            "the file's own pixels"
        );
        assert_eq!(
            payload.copy_size.1,
            crate::util::INBOUND_IMAGE_MAX_SIDE,
            "the copy is bounded by the attachment cap"
        );
        assert!(
            payload.copy_size.0 < width,
            "the copy is smaller than the file"
        );

        let annotation = payload.attached_annotation();
        assert!(
            annotation.starts_with(&format!(
                "Generated image file {} ({width}x{height}, PNG). Image content attached to the \
                 conversation as a native image.",
                path.display()
            )),
            "the naming sentence states the file's size: {annotation}"
        );
        let (copy_width, copy_height) = payload.copy_size;
        assert!(
            annotation.ends_with(&format!(
                "\nThe model's copy is {copy_width}x{copy_height}."
            )),
            "the copy's size is its own labelled fact: {annotation}"
        );
        assert!(
            payload.already_attached_annotation().ends_with(&format!(
                "\nThe model's copy is {copy_width}x{copy_height}."
            )),
            "a deduped repeat states the copy's size too"
        );
        assert!(
            !annotation.contains(&format!("({copy_width}x{copy_height}, PNG)")),
            "the copy's figure is never printed as the file's: {annotation}"
        );
    }

    /// A picture at or below the cap is attached whole, so it owes no copy clause — the file's size
    /// is the whole story.
    #[tokio::test]
    async fn a_picture_within_the_cap_owes_no_copy_clause() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("small.png");
        let (width, height) = (crate::util::INBOUND_IMAGE_MAX_SIDE, 768);
        tokio::fs::write(&path, crate::util::test::solid_png(width, height))
            .await
            .unwrap();
        let meta = crate::util::local_image_to_compressed_data_uri_with_meta(&path)
            .await
            .unwrap();
        let payload =
            ImagePayload::from_compressed_meta(&path, meta, None, ImagePayloadSource::Generated);

        assert_eq!(payload.picture_size, (width, height));
        assert_eq!(payload.copy_size, (width, height));
        assert_eq!(
            payload.attached_annotation(),
            format!(
                "Generated image file {} ({width}x{height}, PNG). Image content attached to the \
                 conversation as a native image.",
                path.display()
            )
        );
    }

    #[test]
    fn all_media_tools_implement_media_marker() {
        let tools: [(&str, Box<dyn Tool>); 4] = [
            ("ImageGenTool", Box::new(ImageGenTool)),
            ("VideoGenTool", Box::new(VideoGenTool)),
            (
                "DocumentTool",
                Box::new(DocumentTool::new(path::PathAccess::Workspace)),
            ),
            (
                "HyperframesTool",
                Box::new(HyperframesTool::new(path::PathAccess::Workspace)),
            ),
        ];
        for (name, tool) in &tools {
            let marker = tool.media_marker();
            assert!(
                marker.is_some(),
                "{name} should return Some from media_marker()"
            );
            let marker = marker.unwrap();
            assert!(
                marker.starts_with('['),
                "{name} marker {marker:?} should start with '['"
            );
            assert!(
                marker.ends_with(':'),
                "{name} marker {marker:?} should end with ':'"
            );
            let kind = &marker[1..marker.len() - 1]; // strip [ and :
            assert!(
                !kind.is_empty() && kind.chars().all(char::is_uppercase),
                "{name} marker kind {kind:?} should be non-empty uppercase letters"
            );
            let full_marker = format!("{marker}/some/path]");
            assert!(
                crate::channels::MEDIA_MARKER_RE.is_match(&full_marker),
                "{name} marker + path should match MEDIA_MARKER_RE, got: {full_marker:?}"
            );
        }
    }

    #[tokio::test]
    async fn resolve_local_media_path_takes_any_file_for_a_command_line_call() {
        let tmp = TempDir::new().expect("tempdir");
        let ws = crate::Workspace::from_path(tmp.path());
        let write = |name: &str| {
            let path = tmp.path().join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, b"media").unwrap();
            path
        };
        let inside = write("generated/clip.mp4");
        // A second workspace stands for everything the caller does not own.
        let elsewhere = TempDir::new().expect("tempdir");
        let outside = elsewhere.path().join("picture.png");
        std::fs::write(&outside, b"media").unwrap();

        assert!(
            resolve_local_media_path(&outside.to_string_lossy(), &ws, "clip")
                .await
                .is_err(),
            "an agent's call must stay confined to the workspace"
        );
        assert!(
            resolve_local_media_path(&inside.to_string_lossy(), &ws, "clip")
                .await
                .is_ok()
        );

        let taken = crate::agent::CURRENT_TOOL_COMMAND_LINE
            .scope(true, async {
                resolve_local_media_path(&outside.to_string_lossy(), &ws, "clip").await
            })
            .await
            .expect("a command-line call takes the file the caller named");
        assert_eq!(
            taken,
            crate::util::strip_verbatim_prefix(&outside.canonicalize().unwrap()),
            "the resolved path is the caller's own file"
        );

        #[cfg(unix)]
        {
            let fifo = tmp.path().join("generated/pipe.mp4");
            let path = std::ffi::CString::new(fifo.to_string_lossy().as_bytes())
                .expect("a path without a NUL");
            // SAFETY: `mkfifo` takes a NUL-terminated path and a mode.
            if unsafe { libc::mkfifo(path.as_ptr(), 0o600) } == 0 {
                let err = resolve_local_media_path(&fifo.to_string_lossy(), &ws, "clip")
                    .await
                    .expect_err("a pipe is no media input");
                assert!(err.to_string().contains("regular file"), "{err}");
                let err = crate::agent::CURRENT_TOOL_COMMAND_LINE
                    .scope(true, async {
                        resolve_local_media_path(&fifo.to_string_lossy(), &ws, "clip").await
                    })
                    .await
                    .expect_err("a pipe is no media input for the command line either");
                assert!(err.to_string().contains("regular file"), "{err}");
            }
        }
    }

    #[tokio::test]
    async fn resolve_local_media_path_confines_to_the_callers_workspace() {
        let tmp = TempDir::new().expect("tempdir");
        let ws = crate::Workspace::from_path(tmp.path());
        let write = |name: &str| {
            let path = tmp.path().join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, b"media").unwrap();
            path.to_string_lossy().to_string()
        };

        for accepted in [
            "generated/image_1.png",
            "uploads/clip.mp4",
            "album/photo.png",
            "album/2026/clip.mp4",
            "at-the-top.png",
        ] {
            assert!(
                resolve_local_media_path(&write(accepted), &ws, "clip")
                    .await
                    .is_ok(),
                "{accepted} is inside the workspace and must be taken"
            );
        }

        // A relative spelling resolves against the workspace, not the daemon's own directory.
        assert!(
            resolve_local_media_path("album/photo.png", &ws, "clip")
                .await
                .is_ok()
        );

        for closed in ["shared/tool.ts", ".git/photo.png", ".hyperframes/state.png"] {
            let err = resolve_local_media_path(&write(closed), &ws, "clip")
                .await
                .expect_err("a closed area is never a reference");
            assert!(err.to_string().contains("closed to every tool"), "{err}");
        }

        let elsewhere = TempDir::new().expect("tempdir");
        let outside = elsewhere.path().join("clip.mp4");
        std::fs::write(&outside, b"media").unwrap();
        let err = resolve_local_media_path(&outside.to_string_lossy(), &ws, "clip")
            .await
            .expect_err("a file outside the workspace must be refused");
        assert!(
            err.to_string()
                .contains("must be a file inside your own workspace"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain, handover_records)]
    async fn a_frozen_durable_round_stays_launched_for_the_unpause_re_drive() {
        use std::sync::Arc;
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let _ = crate::agent::message_router::init_global();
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
                .join("frozen_durable_round")
                .to_string_lossy(),
            "frozen_durable_round_ws",
        )
        .await;
        let job_id = format!("frozen_round_{}", crate::generate_suffix());
        let worker = format!("frozen_worker_{}", crate::generate_suffix());
        crate::jobs::spawn_job(
            &crate::session::store().conn,
            &job_id,
            "do the work",
            &ws.name,
            crate::users::ADMIN_USER_NAME,
            "cli",
            Role::Assistant,
            &[crate::jobs::NewAgent {
                agent_id: worker,
                kind: crate::jobs::AgentKind::Worker,
                idx: Some(0),
                task: "do the work".to_string(),
            }],
            &crate::jobs::SpawnChild::Implement,
            crate::jobs::Dispatch::default(),
        )
        .await
        .expect("the round's own row");
        let target = crate::jobs::target_agent_id(
            None,
            crate::users::ADMIN_USER_NAME,
            Role::Assistant.as_str(),
            &ws.name,
        );
        let mut report = crate::agent::message_router::register_agent(&target);

        let round = {
            let job_id = job_id.clone();
            let ws = ws.clone();
            tokio::spawn(async move {
                crate::tools::implement::resume_implement_round(&job_id, &ws, None).await;
            })
        };
        for _ in 0..500 {
            if !fake.request_fingerprints.lock().unwrap().is_empty() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        crate::agent::registry::AGENT_REGISTRY.cancel_by_workspace_pause(&ws.name);
        gate.notify_one();
        tokio::time::timeout(std::time::Duration::from_secs(30), round)
            .await
            .expect("the round finishes in time")
            .expect("the round finishes");

        assert!(
            report.try_recv().is_err(),
            "a stopped round delivers no failure envelope — nothing went wrong"
        );
        let resumable = crate::jobs::resumable_for_workspace(&ws.name)
            .await
            .expect("the rounds a resume would re-drive");
        assert!(
            resumable
                .iter()
                .any(|job| matches!(job, crate::jobs::ResumableJob::Implement { job_id: id, .. } if *id == job_id)),
            "the stopped round is exactly what the unpause re-drive resumes"
        );
        crate::agent::message_router::unregister_agent(&target);
    }
}
