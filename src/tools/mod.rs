//! Tool implementations for agent-callable capabilities.

pub(crate) mod active_models;
pub(crate) mod agents;
pub(crate) mod automations;
pub mod bun;
pub mod chrome;
pub mod chrome_daemon;
pub(crate) mod chrome_groups;
pub mod chrome_release;
pub(crate) mod chrome_tab_ledger;
pub(crate) mod chrome_tabs;
// Computer-use tool (GUI observe/act); every other platform reaches the stub, never advertised.
pub mod computer;
pub(crate) mod config;
pub(crate) mod custom;
pub(crate) mod debug;
pub(crate) mod delegation;
pub(crate) mod document;
pub(crate) mod edit;
pub(crate) mod files;
pub(crate) mod grants;
pub(crate) mod hyperframes;
pub(crate) mod image_gen;
pub(crate) mod listing;
pub mod media_catalog;
// The one always-present dispatcher onto every MCP connection.
pub(crate) mod mcp;
pub(crate) mod path;
pub(crate) mod peers;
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
pub(crate) mod users;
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

pub(crate) use agents::{AgentsKind, AgentsTool};
pub(crate) use automations::AutomationsTool;
pub(crate) use chrome::ChromeTool;
pub(crate) use computer::ComputerTool;
pub(crate) use config::ConfigTool;
pub(crate) use custom::CustomTool;
pub(crate) use debug::DebugTool;
pub(crate) use edit::EditTool;
pub(crate) use files::FilesTool;
pub(crate) use hyperframes::HyperframesTool;
pub(crate) use image_gen::ImageGenTool;
pub(crate) use mcp::McpTool;
pub(crate) use peers::PeersTool;
pub(crate) use photocraft::PhotocraftTool;
pub(crate) use read::ReadTool;
pub(crate) use say::SayTool;
pub(crate) use search::SearchTool;
pub(crate) use search_archived_tickets::SearchArchivedTicketsTool;
pub(crate) use shell::{ShellMode, ShellTool};
pub(crate) use show_tab::ShowTabTool;
pub(crate) use sleep::SleepTool;
pub(crate) use stray_processes::StrayProcessesTool;
pub(crate) use ticket::{
    AddCommentTool, CreateTicketTool, GetTicketTool, ListTicketsTool, UpdateTicketTool,
};
pub(crate) use tool_reference::ReferenceTool;
pub(crate) use users::UsersTool;
pub(crate) use video_gen::VideoGenTool;
pub(crate) use web_search::WebSearchTool;
pub(crate) use workspace::WorkspaceTool;

use crate::{Tool, Workspace};
use anyhow::Context as _;
use futures_util::FutureExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::util::json::{
    get_bool, get_object, get_opt_bool, get_opt_i64, get_opt_named_str, get_opt_str,
    get_opt_str_strict, get_opt_u64, get_str, get_str_array, get_usize, wrong_type,
};

/// The `message` argument of `agents send`: required, non-empty once trimmed.
pub(crate) fn get_message(args: &serde_json::Value) -> anyhow::Result<&str> {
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
/// A JSON-schema string property: `type` then `description`, in that order — schemas are
/// model-visible and part of the prompt-cache prefix.
#[must_use]
pub(crate) fn string_property(description: impl Into<String>) -> serde_json::Value {
    serde_json::json!({ "type": "string", "description": description.into() })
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
/// The one statement of those spellings: the document engine's normalizer and the arming check
/// both resolve through it. A tool whose dispatch reads further spellings is read conservatively:
/// it can under-refuse, never refuse a call the tool would run. A *string* action is left as it is;
/// the arming check reads a choice-shaped name against the schema's declared choices.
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

/// Prefix of a failed tool result — the marker `format_tool_failure_feedback` opens with.
pub(crate) const TOOL_FAILURE_MARKER: &str = "Tool call failed.";

/// Character cap for the argument preview inside the failure envelope.
const TOOL_FAILURE_ARGS_PREVIEW_CHARS: usize = 1_000;

/// What the caller wraps a tool's own fault text with before it reaches
/// [`format_tool_failure_feedback`] — see [`tool_failure_reason`].
const TOOL_FAILURE_REASON_PREFIX: &str = "Error executing ";

#[must_use]
pub(crate) fn tool_failure_reason(tool_name: &str, fault: &str) -> String {
    format!("{TOOL_FAILURE_REASON_PREFIX}{tool_name}: {fault}")
}

/// The room a fault may NOT take inside the delivered result: the wrapper plus everything the
/// formatter spends — the marker, the labels, the tool name, the capped preview. Every constant
/// counted here is ASCII, so `.len()` is its character count.
pub(crate) const fn tool_failure_envelope_chars(tool_name_chars: usize) -> usize {
    TOOL_FAILURE_REASON_PREFIX.len()
        + tool_name_chars
        + ": ".len()
        + TOOL_FAILURE_MARKER.len()
        + "\ntool: \narguments: \nreason:\n".len()
        + tool_name_chars
        + TOOL_FAILURE_ARGS_PREVIEW_CHARS
}

/// A provider's own words with live media markers broken to their bare kind, so none becomes a
/// file the tool never produced; markers inside code or escaped stay as written. The failure
/// envelope applies this to every tool's reason, while the stored error text and logs keep the
/// provider's words raw. `mcp::render::defuse` differs: it keeps the path and turns the bracket
/// into a parenthesis for one-line server text.
#[must_use]
pub(crate) fn neutralize_media_markers(text: &str) -> String {
    crate::channels::marker_rule::map_markers(text, |marker| {
        Some(format!("[{}]", marker.kind.token()))
    })
}

/// The failure result the model reads. The reason is neutralised so a provider's reference to a
/// file cannot become an attachment; the tool's own arguments stay as the model sent them.
#[must_use]
pub(crate) fn format_tool_failure_feedback(
    tool_name: &str,
    tool_args: &serde_json::Value,
    reason: &str,
) -> String {
    let args = tool_args.to_string();
    let args_preview = crate::util::cut_chars(&args, TOOL_FAILURE_ARGS_PREVIEW_CHARS);
    let reason = neutralize_media_markers(reason);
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

/// The pictures a text's live `[IMAGE:…]` markers name under `rule`, failing open per marker: a
/// missing, refused or non-raster path yields no payload, and the marker still stands.
pub(crate) async fn image_payloads_from_markers(
    text: &str,
    limit: usize,
    rule: &crate::channels::marker_rule::MarkerRule<'_>,
) -> Vec<ImagePayload> {
    use crate::channels::MediaMarkerKind;
    use crate::channels::marker_rule::{self, ResolvedMarker};
    // Cheap guard: skip the scan for a text carrying no image marker at all.
    if !crate::channels::has_media_marker(text, MediaMarkerKind::Image) {
        return Vec::new();
    }
    let mut payloads = Vec::new();
    for marker in marker_rule::markers_in_text(text) {
        if marker.kind != MediaMarkerKind::Image {
            continue;
        }
        let ResolvedMarker::Local { path, .. } =
            marker_rule::resolve_marker(MediaMarkerKind::Image, marker.target.trim(), rule)
        else {
            continue;
        };
        let Ok(meta) = crate::util::local_image_to_compressed_data_uri_with_meta(&path).await
        else {
            continue;
        };
        payloads.push(ImagePayload::from_compressed_meta(
            &path,
            meta,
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

/// The marker context for text produced in the current tool call: the admin side is unrestricted,
/// a guest is confined to its workspace roots.
async fn tool_marker_context() -> crate::channels::marker_rule::MarkerContext {
    crate::channels::marker_rule::MarkerContext::for_user(
        &crate::agent::tool_user_name(),
        &crate::agent::tool_workspaces(),
    )
    .await
}

/// A tool answer whose text IS the result, with the pictures its markers name attached beside it.
pub(crate) async fn content_with_markers(text: String) -> ToolOutput {
    let context = tool_marker_context().await;
    ToolOutput {
        image_payloads: image_payloads_from_markers(&text, MAX_ANSWER_IMAGES, &context.rule())
            .await,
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
    /// caller's path and tool: the infallible tail after the fallible decode.
    #[must_use]
    pub(crate) fn from_compressed_meta(
        path: &std::path::Path,
        meta: crate::util::CompressedImageMeta,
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
            recovery_note: None,
            note: None,
            source,
        }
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

/// Look up a tool by name. The slice is the set [`crate::agent::role_tools_and_specs`] assembled —
/// registry entries through [`registry::build`] plus the run-scoped `chrome`, `reference`, `read`,
/// `mcp` and a held `custom` — so a registered tool is dispatched here without a second table.
#[must_use]
pub(crate) fn find_tool<'a>(tools: &'a [Box<dyn Tool>], name: &str) -> Option<&'a dyn Tool> {
    tools.iter().find(|t| t.name() == name).map(Box::as_ref)
}

pub(crate) use crate::users::GENERATED_DIR;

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
/// Bytes are written verbatim, so the one written file is what the GUI preview, the chat delivery
/// and the model payload consume.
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
    crate::util::write_unique_file(
        &generated_dir,
        &format!("{prefix}_{timestamp}.{ext}"),
        bytes,
    )
    .await
    .with_context(|| {
        format!(
            "Failed to write a generated file into {}",
            generated_dir.display()
        )
    })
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

/// A provider-completed async-video job: the local day completion was observed on and the
/// download/validation outcome. Completion is reported even when the download fails, so the
/// billed generation can still be accounted.
struct CompletedVideo {
    day: String,
    result: anyhow::Result<Vec<u8>>,
}

/// Submit an OpenRouter async-video job (exactly one POST — no retry: each submission is billable
/// and the endpoint has no idempotency key), poll to the 1-hour deadline, download the result and
/// validate it is a real MP4.
#[expect(clippy::too_many_lines)] // one generation's whole lifecycle: submit, poll, download
async fn fetch_async_video(
    api_base: &str,
    body: &serde_json::Value,
    labels: VideoJobLabels,
) -> anyhow::Result<CompletedVideo> {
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
    let mut completed: Option<(String, String)> = None;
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
            let download_url = poll_body
                .get("unsigned_urls")
                .and_then(|v| v.as_array())
                .and_then(|arr| arr.first())
                .and_then(|v| v.as_str())
                .map_or_else(
                    || format!("{api_base}/videos/{job_id}/content?index=0"),
                    String::from,
                );
            completed = Some((crate::usage::local_day(), download_url));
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

    let Some((day, download_url)) = completed else {
        anyhow::bail!(
            "{} did not complete within the 1-hour timeout period",
            labels.label
        );
    };

    // From here the provider has completed the job, so the caller must account it even if the
    // download or validation fails.
    let result: anyhow::Result<Vec<u8>> = async {
        // The result URL requires the bearer key despite the "unsigned" name. The per-request
        // timeout is the remaining job window.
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

        // Validate the payload is a real MP4 (no Content-Length on the response; an error page
        // would slip through otherwise).
        if video_bytes.len() <= 100_000 || &video_bytes[4..8] != b"ftyp" {
            anyhow::bail!(
                "{} returned an invalid file ({} bytes, no ftyp header)",
                labels.download,
                video_bytes.len(),
            );
        }
        Ok(video_bytes)
    }
    .await;

    Ok(CompletedVideo { day, result })
}

#[cfg(test)]
mod tests {
    use super::*;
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
        let fault = "Image generation failed: no picture was produced.";
        let args = serde_json::json!({ "prompt": "生成".repeat(600) });
        let args_str = args.to_string();
        assert!(args_str.chars().count() > TOOL_FAILURE_ARGS_PREVIEW_CHARS);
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
            preview.chars().count()
        );
        assert!(
            preview.chars().count() <= TOOL_FAILURE_ARGS_PREVIEW_CHARS,
            "{preview}"
        );
        assert!(
            args_str.starts_with(preview.trim_end_matches('…')),
            "the preview is the head of the arguments"
        );
        // The reserve covers wrapper and envelope, leaving the fault text a character or two of slack.
        assert!(
            feedback.chars().count()
                <= tool_failure_envelope_chars(tool.chars().count()) + fault.chars().count(),
            "{} characters for a fault text of {}",
            feedback.chars().count(),
            fault.chars().count()
        );
        assert_eq!(crate::util::truncate_tool_output(&feedback), feedback);
    }

    #[test]
    fn media_marker_neutralisation_breaks_every_kind_and_is_idempotent() {
        assert_eq!(neutralize_media_markers("[FILE:/tmp/x]"), "[FILE]");
        assert_eq!(neutralize_media_markers("[AUDIO:/tmp/a]"), "[AUDIO]");
        assert_eq!(
            neutralize_media_markers("bad [VOICE:/tmp/v] and [IMAGE:/tmp/i]"),
            "bad [VOICE] and [IMAGE]"
        );
        assert_eq!(
            neutralize_media_markers("rate limited, try later"),
            "rate limited, try later"
        );
        let once = neutralize_media_markers("[FILE:/tmp/x] and [VIDEO:/tmp/v]");
        assert_eq!(neutralize_media_markers(&once), once);
        assert_eq!(
            neutralize_media_markers(
                "`[FILE:/tmp/code]`, \\[FILE:/tmp/escaped] and [FILE:/tmp/live]"
            ),
            "`[FILE:/tmp/code]`, \\[FILE:/tmp/escaped] and [FILE]"
        );
    }

    #[tokio::test]
    async fn image_payloads_from_markers_follow_the_shared_rule() {
        let dir = tempfile::tempdir().unwrap();
        let png = dir.path().join("a.png");
        tokio::fs::write(&png, crate::util::test::solid_png(1, 1))
            .await
            .unwrap();
        let admin = crate::channels::marker_rule::MarkerRule::new(true, &[]);
        let text = format!(
            "[IMAGE:{}]\n```\n[IMAGE:{}]\n```",
            png.display(),
            png.display()
        );
        assert_eq!(
            image_payloads_from_markers(&text, 8, &admin).await.len(),
            1,
            "a marker inside code names no picture"
        );
        let guest_root = tempfile::tempdir().unwrap();
        let guest_roots = [guest_root.path().to_path_buf()];
        let guest = crate::channels::marker_rule::MarkerRule::new(false, &guest_roots);
        assert!(
            image_payloads_from_markers(&text, 8, &guest)
                .await
                .is_empty(),
            "a guest marker outside its roots is refused"
        );
        let db = crate::config::storage_root()
            .expect("the test root always resolves")
            .join("db")
            .join("core.db");
        assert!(
            image_payloads_from_markers(&format!("[IMAGE:{}]", db.display()), 8, &admin)
                .await
                .is_empty(),
            "a live database file is refused before any open"
        );
    }

    #[test]
    fn failure_feedback_neutralises_markers_in_the_reason() {
        let tool = "video_gen";
        let reason = tool_failure_reason(tool, "Video generation failed: [FILE:/x] not found");
        let feedback =
            format_tool_failure_feedback(tool, &serde_json::json!({ "prompt": "a cat" }), &reason);
        assert!(
            feedback.ends_with(
                "reason:\nError executing video_gen: Video generation failed: [FILE] not found"
            ),
            "{feedback}"
        );
        assert!(!feedback.contains("[FILE:"), "{feedback}");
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
            ImagePayload::from_compressed_meta(&path, meta, ImagePayloadSource::Generated);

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
            ImagePayload::from_compressed_meta(&path, meta, ImagePayloadSource::Generated);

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
        let tools: [(&str, Box<dyn Tool>); 3] = [
            ("ImageGenTool", Box::new(ImageGenTool)),
            ("VideoGenTool", Box::new(VideoGenTool)),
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
    async fn a_generated_file_is_written_verbatim() {
        let tmp = TempDir::new().expect("tempdir");
        let ws = Workspace::from_path(tmp.path());
        let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        for (kind, payload) in [
            (
                &b"iTXt"[..],
                &b"XML:com.adobe.xmp\0\0\0\0\0DigitalSourceType=trainedAlgorithmicMedia"[..],
            ),
            (&b"caBX"[..], &b"c2pa manifest"[..]),
        ] {
            bytes.extend_from_slice(kind);
            bytes.extend_from_slice(&(payload.len() as u32).to_be_bytes());
            bytes.extend_from_slice(payload);
            bytes.extend_from_slice(&[0, 0, 0, 0]);
        }
        let path = save_generated_file(&ws, &bytes, "image", "png")
            .await
            .expect("save a generated image");
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
    }
}
