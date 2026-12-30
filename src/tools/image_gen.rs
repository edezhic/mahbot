//! The `image_gen` tool: text-to-image and image-to-image through OpenRouter's dedicated Image API,
//! using the one global image model and returning the file paths the reply can embed.

use super::string_property;
use crate::channels::MEDIA_MARKER_RE;
use crate::retry::RETRY_AFTER_MAX_MS;
use crate::tools::media_catalog::image::{ImageModelInfo, resolve_image_model};
use crate::util::error::retry_after_header;
use crate::util::http::{bearer_auth_header, read_error_body};
use crate::{Tool, Workspace};
use async_trait::async_trait;
use base64::{Engine as _, engine::general_purpose::STANDARD};
use futures_util::future::join_all;
use serde_json::json;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// The most pictures one call may ask for — a current limit, not a setting.
const MAX_GENERATIONS: usize = 10;

/// The `image_gen` tool: one global image model serves the call, returning the paths the reply
/// embeds as `[IMAGE:path]`. A refusal or terminal failure ends the call — no other model is tried.
pub struct ImageGenTool;

impl ImageGenTool {
    const NAME: &'static str = "image_gen";
}

#[async_trait]
impl Tool for ImageGenTool {
    fn name(&self) -> &'static str {
        Self::NAME
    }

    fn media_marker(&self) -> Option<&'static str> {
        Some("[IMAGE:")
    }

    fn parameters_schema(&self) -> serde_json::Value {
        super::tool_params_schema(
            &json!({
                "prompt": string_property("The picture to generate."),
                "generations": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": MAX_GENERATIONS,
                    "description": "One entry per picture.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "images": {
                                "type": "array",
                                "items": { "type": "string" },
                                "description": "Reference images for this generation; none makes it text-to-image."
                            },
                            "aspect_ratio": string_property(
                                "This generation's aspect ratio, e.g. `16:9`."
                            ),
                            "size": string_property(
                                "This generation's size, e.g. `1K` or `1024x1024`."
                            )
                        }
                    }
                }
            }),
            &["prompt", "generations"],
        )
    }

    async fn execute(&self, ws: &Workspace, args: serde_json::Value) -> anyhow::Result<String> {
        self.answer(&self.batch(ws, &args, &HttpSender).await?)
    }

    async fn execute_with_payloads(
        &self,
        ws: &Workspace,
        args: serde_json::Value,
    ) -> anyhow::Result<super::ToolOutput> {
        self.output(ws, &args, &HttpSender).await
    }

    async fn execute_answer(
        &self,
        ws: &Workspace,
        args: serde_json::Value,
    ) -> anyhow::Result<super::ToolAnswer> {
        let outcomes = self.batch(ws, &args, &HttpSender).await?;
        Ok(super::ToolAnswer {
            text: self.lone_answer(&outcomes)?,
            partial: false,
        })
    }
}

/// A finished generation: the picture on disk and its pixel size.
#[derive(Debug)]
struct Generated {
    path: PathBuf,
    size: Option<(u32, u32)>,
}

impl Generated {
    /// The picture as a native-image payload; `None` when the file cannot be re-encoded
    /// (fail-open).
    async fn payload(&self) -> Option<super::ImagePayload> {
        let meta = crate::util::local_image_to_compressed_data_uri_with_meta(&self.path)
            .await
            .ok()?;
        Some(super::ImagePayload::from_compressed_meta(
            &self.path,
            meta,
            super::ImagePayloadSource::Generated,
        ))
    }
}

#[derive(Debug)]
enum Produced {
    /// The picture on disk.
    Picture(Generated),
    /// Nothing was produced: the one-line reason every report carries.
    Failed { short: String, full: Option<String> },
}

impl Produced {
    fn failed(reason: impl Into<String>) -> Self {
        Self::Failed {
            short: reason.into(),
            full: None,
        }
    }
}

/// The one outcome a generation cannot own: global shutdown cut it, and the call keeps nothing.
struct Aborted;

struct Prepared {
    info: Option<ImageModelInfo>,
    size: Option<(&'static str, String)>,
    aspect_ratio: Option<String>,
    size_arg: Option<String>,
    references: Vec<crate::util::ReferenceImage>,
}

#[derive(Clone, Copy)]
struct Call<'a> {
    prompt: &'a str,
    model: &'a str,
    url: &'a str,
    auth: &'a str,
    sender: &'a dyn ImageSender,
    lone: bool,
    attribution: &'a (String, String),
}

impl ImageGenTool {
    /// The pictures follow the report, which is CONTENT and must reach the assistant whole.
    async fn output(
        &self,
        ws: &Workspace,
        args: &serde_json::Value,
        sender: &dyn ImageSender,
    ) -> anyhow::Result<super::ToolOutput> {
        let outcomes = self.batch(ws, args, sender).await?;
        Ok(super::ToolOutput {
            text: self.answer(&outcomes)?,
            image_payloads: self.payloads(&outcomes).await,
            text_is_content: true,
            preserve_text: false,
        })
    }

    fn answer(&self, outcomes: &[Produced]) -> anyhow::Result<String> {
        if !outcomes
            .iter()
            .any(|outcome| matches!(outcome, Produced::Picture(_)))
        {
            anyhow::bail!("{}", Self::failure(outcomes));
        }
        Ok(self.report(outcomes))
    }

    /// The report: one line per generation — a marker with its pixel size, or why nothing was
    /// produced.
    fn report(&self, outcomes: &[Produced]) -> String {
        let line_chars = line_chars(outcomes.len(), 0);
        outcomes
            .iter()
            .enumerate()
            .map(|(index, outcome)| {
                crate::util::cut_chars(&self.line(index + 1, outcome), line_chars)
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// The whole-call failure, naming each position with its reason.
    fn failure(outcomes: &[Produced]) -> String {
        if let [Produced::Failed { short, full }] = outcomes {
            let wording = full.as_deref().unwrap_or(short);
            return crate::util::cut_chars(&format!("1. {wording}"), line_chars(1, 0));
        }
        let header = "Image generation failed: no picture was produced.";
        let line_chars = line_chars(outcomes.len(), header.chars().count());
        let mut out = String::from(header);
        for (index, outcome) in outcomes.iter().enumerate() {
            if let Produced::Failed { short, .. } = outcome {
                out.push('\n');
                out.push_str(&crate::util::cut_chars(
                    &format!("{}. {short}", index + 1).replace('\n', " "),
                    line_chars,
                ));
            }
        }
        out
    }

    /// One generation's report line — always exactly one; the picture's size follows the marker.
    fn line(&self, position: usize, outcome: &Produced) -> String {
        let line = match outcome {
            Produced::Picture(generated) => format!("{position}. {}", self.picture_text(generated)),
            Produced::Failed { short, .. } => format!("{position}. failed — {short}"),
        };
        line.replace('\n', " ")
    }

    async fn payloads(&self, outcomes: &[Produced]) -> Vec<super::ImagePayload> {
        let mut payloads = Vec::new();
        for outcome in outcomes {
            if let Produced::Picture(generated) = outcome
                && let Some(payload) = generated.payload().await
            {
                payloads.push(payload);
            }
        }
        payloads
    }

    /// The answer a lone generation's call has always given, never a position prefix.
    fn lone_answer(&self, outcomes: &[Produced]) -> anyhow::Result<String> {
        match outcomes {
            [Produced::Picture(generated)] => Ok(self.picture_text(generated)),
            [Produced::Failed { short, full }] => {
                anyhow::bail!("{}", full.as_deref().unwrap_or(short))
            }
            _ => self.answer(outcomes),
        }
    }

    /// A produced picture's marker and pixel size, stated here because the command line sees only
    /// this.
    fn picture_text(&self, generated: &Generated) -> String {
        let marker = self.format_media_result(&generated.path);
        match generated.size {
            Some((width, height)) => format!("{marker} ({width}x{height})"),
            None => marker,
        }
    }
}

impl ImageGenTool {
    async fn batch(
        &self,
        ws: &Workspace,
        args: &serde_json::Value,
        sender: &dyn ImageSender,
    ) -> anyhow::Result<Vec<Produced>> {
        let prompt = super::get_str(args, "prompt")?;
        let entries = generations_arg(args)?;
        let model = crate::config::CONFIG.image_gen_model();
        let positioned = !crate::agent::tool_command_line();

        let mut prepared = Vec::with_capacity(entries.len());
        for (index, entry) in entries.iter().enumerate() {
            let position = index + 1;
            if !entry.is_object() {
                anyhow::bail!(
                    "usage: generation {position} of \"generations\" must be an object carrying \
                     its own `images`, `aspect_ratio` and `size` — all generations share the \
                     call's `prompt`"
                );
            }
            match self.prepare(ws, entry, &model).await {
                Ok(generation) => prepared.push(generation),
                Err(e) if positioned => {
                    return Err(anyhow::anyhow!("generation {position}: {e}"));
                }
                Err(e) => return Err(e),
            }
        }

        // Image generation always targets OpenRouter: a custom chat endpoint never serves image
        // models.
        let api_base = crate::providers::ensure_base_url(crate::config::DEFAULT_PROVIDER_ENDPOINT);
        let images_url = format!("{api_base}/images");
        let auth = bearer_auth_header().ok_or_else(|| {
            anyhow::anyhow!("Image generation: provider API key is not configured")
        })?;
        let attribution = crate::usage::media_attribution();
        let call = Call {
            prompt,
            model: &model,
            url: &images_url,
            auth: &auth,
            sender,
            // Only a lone generation's call reads the full failure wording.
            lone: prepared.len() == 1,
            attribution: &attribution,
        };

        // A generation that panics mid-flight is its own line, not the batch's
        // (`tools::caught_round`).
        let outcomes: Vec<Result<Produced, Aborted>> =
            join_all(prepared.into_iter().map(|generation| async move {
                let produced = run_generation(ws, generation, &call);
                match crate::tools::caught_round("an image generation", produced).await {
                    Ok(outcome) => outcome,
                    Err(panic) => Ok(Produced::failed(
                        crate::tools::internal_fault(&panic).to_string(),
                    )),
                }
            }))
            .await;

        // A generation the shutdown cut keeps nothing, so neither does the call.
        if outcomes.iter().any(Result::is_err) {
            anyhow::bail!("{SHUTDOWN_ABORTED}");
        }
        Ok(outcomes.into_iter().filter_map(Result::ok).collect())
    }

    /// Prepare one generation before anything is sent: references confined, the model's step
    /// planned, material loaded.
    async fn prepare(
        &self,
        ws: &Workspace,
        entry: &serde_json::Value,
        model: &str,
    ) -> anyhow::Result<Prepared> {
        // A setting is a value or a refusal: a dropped wrong-typed one hides the mistake behind a
        // paid call.
        let aspect_ratio_arg = super::get_opt_named_str(entry, "aspect_ratio")?;
        let size_arg = super::get_opt_named_str(entry, "size")?;
        let images: Vec<String> = super::get_str_array(entry, "images")?;

        // Confine every reference before any other access: `resolve_local_media_path` canonicalizes
        // and stats the path, and refuses one outside the workspace or a closed area before any
        // bytes are read.
        let mut reference_paths = Vec::with_capacity(images.len());
        for img_path in &images {
            reference_paths
                .push(super::resolve_local_media_path(img_path, ws, "reference image").await?);
        }

        let (info, size) = plan_step(model, reference_paths.len(), size_arg).await?;

        // Combined-size pre-flight before loading: per-image ceilings do not bound the total.
        if !reference_paths.is_empty() {
            crate::util::check_reference_total_input(&reference_paths).await?;
        }

        let mut references = Vec::with_capacity(reference_paths.len());
        for path in &reference_paths {
            references.push(
                crate::util::load_reference_image(path, super::MAX_REFERENCE_IMAGE_BYTES).await?,
            );
        }

        let aspect_ratio = request_aspect_ratio(aspect_ratio_arg, &reference_paths, info.is_some());
        Ok(Prepared {
            info,
            size,
            aspect_ratio,
            size_arg: size_arg.map(String::from),
            references,
        })
    }
}

/// The call's generations, read and bounded before anything is spent.
fn generations_arg(args: &serde_json::Value) -> anyhow::Result<&[serde_json::Value]> {
    let Some(serde_json::Value::Array(entries)) = args.get("generations") else {
        anyhow::bail!(
            "usage: missing required argument \"generations\" (expected an array) — hint: pass a \
             list of 1 to {MAX_GENERATIONS} generations, e.g. \
             \"generations\": [{{\"images\": [\"uploads/a.png\"]}}, {{}}] — each carries its own \
             images, aspect ratio and size, and the call's prompt is shared"
        );
    };
    if entries.is_empty() {
        anyhow::bail!("usage: \"generations\" is empty — ask for at least one picture");
    }
    if entries.len() > MAX_GENERATIONS {
        anyhow::bail!(
            "usage: \"generations\" asks for {} pictures, at most {MAX_GENERATIONS} are produced per \
             call — split the batch",
            entries.len()
        );
    }
    Ok(entries)
}

/// The room one line of the tool's text has, counted in characters so a name cannot eat its
/// neighbour's.
fn line_chars(lines: usize, fixed: usize) -> usize {
    let lines = lines.max(1);
    FAILURE_MESSAGE_CHARS
        .saturating_sub(fixed)
        .saturating_sub(lines)
        / lines
}

/// A provider's own words with media markers broken, so none becomes a file this tool never
/// produced.
fn provider_words(text: &str) -> String {
    if !MEDIA_MARKER_RE.is_match(text) {
        return text.to_string();
    }
    MEDIA_MARKER_RE
        .replace_all(text, |caps: &regex::Captures<'_>| {
            format!("[{}]", &caps["kind"])
        })
        .into_owned()
}

/// Run one prepared generation: a failure of any step is this generation's own line.
async fn run_generation(
    ws: &Workspace,
    prepared: Prepared,
    call: &Call<'_>,
) -> Result<Produced, Aborted> {
    let Call {
        prompt,
        model,
        url,
        auth,
        sender,
        lone,
        attribution,
    } = *call;
    let Prepared {
        info,
        size,
        aspect_ratio,
        size_arg,
        mut references,
    } = prepared;
    let has_references = !references.is_empty();

    let body = match build_body(
        model,
        prompt,
        aspect_ratio.as_deref(),
        size,
        &mut references,
        info.as_ref(),
    ) {
        Ok(body) => body,
        Err(e) => {
            tracing::debug!(
                model,
                size = size_arg.as_deref().unwrap_or_default(),
                error = %e,
                "Image generation: request body could not be built"
            );
            return Ok(Produced::failed(e.to_string()));
        }
    };

    // The request is raced against global shutdown so a long generation cannot block process
    // teardown.
    let shutdown = crate::shutdown::shutdown_token();
    let response = tokio::select! {
        () = shutdown.cancelled() => return Err(Aborted),
        outcome = generate_image_with_retries(url, &body, auth, sender) => outcome,
    };
    let response = match response {
        Ok(response) => response,
        Err(AttemptOutcome::Failed(failures)) => {
            let reason = describe_failure(&failures, has_references);
            tracing::info!(model, %reason, "Image generation: model did not serve the request");
            return Ok(Produced::Failed {
                short: provider_words(&reason),
                full: lone
                    .then(|| provider_words(&build_terminal_message(&failures, has_references))),
            });
        }
        Err(AttemptOutcome::Aborted) => return Err(Aborted),
    };

    // The provider produced and billed the response: count it before the local save can fail.
    let images = produced_image_count(&response);
    if images > 0 {
        crate::usage::record_images(
            crate::usage::local_day(),
            model,
            attribution.clone(),
            images,
        )
        .await;
    }

    let path = match save_response(ws, &response).await {
        Ok(path) => path,
        Err(e) => return Ok(Produced::failed(e.to_string())),
    };
    // The written file's own size — what the user receives, not what the provider claimed.
    let size = crate::util::local_raster_dimensions(&path).await;
    tracing::info!(model = %model, "Image generation produced a picture");
    Ok(Produced::Picture(Generated { path, size }))
}

/// How many images a served response actually carries.
fn produced_image_count(response: &serde_json::Value) -> u64 {
    if response.get("error").is_some() {
        return 0;
    }
    response
        .get("data")
        .and_then(serde_json::Value::as_array)
        .map_or(0, |data| {
            data.iter()
                .filter(|entry| {
                    ["b64_json", "url"].iter().any(|key| {
                        entry
                            .get(*key)
                            .and_then(serde_json::Value::as_str)
                            .is_some_and(|value| !value.is_empty())
                    })
                })
                .count() as u64
        })
}

/// Turn one served response into the file the reply embeds: every failure here is billed, never
/// retried.
async fn save_response(ws: &Workspace, response: &serde_json::Value) -> anyhow::Result<PathBuf> {
    let (b64_json, media_type) = extract_response_image(response)
        .map_err(|err| anyhow::anyhow!("Image generation response error: {err}"))?;
    let bytes = match STANDARD.decode(b64_json.as_bytes()) {
        Ok(bytes) => bytes,
        Err(e) => {
            // Malformed base64 — a billed response-processing failure, never retried.
            anyhow::bail!("Failed to decode base64 image data from response: {e}");
        }
    };
    super::save_generated_file(
        ws,
        &bytes,
        "image",
        extension_for_media_type(media_type.as_deref()),
    )
    .await
}

/// Build one model's request body and fit it to the body budget; `info` is `None` on fail-open.
fn build_body(
    model: &str,
    prompt: &str,
    aspect_ratio: Option<&str>,
    size: Option<(&'static str, String)>,
    references: &mut [crate::util::ReferenceImage],
    info: Option<&ImageModelInfo>,
) -> anyhow::Result<serde_json::Value> {
    let mut body = build_request_body(model, prompt, aspect_ratio, size, references, info);
    if let Some(pin) = crate::providers::selection::media_pin(model)
        && let Some(block) = crate::providers::provider_routing_json(&pin)
    {
        body["provider"] = block;
    }
    // Compress further until the request fits the ~2 MB client budget (not a documented
    // OpenRouter number).
    super::fit_request_body_budget(&mut body, references, super::MAX_REQUEST_BODY_BYTES)?;
    Ok(body)
}

/// Decide the model's step before any reference is loaded; `Err` refuses the whole call before
/// anything is sent. Returns the model's declarations (`None` on fail-open) and the size it accepts.
async fn plan_step(
    model: &str,
    reference_count: usize,
    size_arg: Option<&str>,
) -> anyhow::Result<(Option<ImageModelInfo>, Option<(&'static str, String)>)> {
    // The provider's reference ceiling belongs to the REQUEST, so it is refused before the catalog
    // is consulted.
    if reference_count > super::MAX_REFERENCE_IMAGES_PER_REQUEST {
        anyhow::bail!(
            "Image generation supports at most {} reference image(s), got {}. \
             Retry with fewer images.",
            super::MAX_REFERENCE_IMAGES_PER_REQUEST,
            reference_count,
        );
    }

    // Capability comes from the catalog: a membership miss forces one refresh, an outage degrades
    // to fail-open, and a confirmed absent or text-only model refuses the call before it is sent.
    match resolve_image_model(crate::config::DEFAULT_PROVIDER_ENDPOINT, model).await {
        Err(e) => Err(e),
        Ok(None) => {
            if let Some(size) = size_arg {
                tracing::debug!(size, "Image generation: size dropped — catalog unavailable");
            }
            Ok((None, None))
        }
        Ok(Some(info)) => {
            let size = eligibility(model, &info, reference_count, size_arg)?;
            Ok((Some(info), size))
        }
    }
}

/// The reference cap and size checks one model's declarations decide: `Ok` with the size they
/// accept, `Err` with the reason. Only reached for a model whose declarations are known.
fn eligibility(
    model: &str,
    info: &ImageModelInfo,
    references: usize,
    size_arg: Option<&str>,
) -> anyhow::Result<Option<(&'static str, String)>> {
    if references > 0 {
        validate_reference_count(model, info, references)?;
    }
    resolve_size(model, size_arg, info)
}

fn request_aspect_ratio(
    aspect_ratio_arg: Option<&str>,
    reference_paths: &[PathBuf],
    catalog_reached: bool,
) -> Option<String> {
    if catalog_reached {
        Some(resolve_aspect_ratio(aspect_ratio_arg, reference_paths))
    } else {
        aspect_ratio_arg.map(String::from)
    }
}

const FAILURE_ENVELOPE_CHARS: usize =
    crate::tools::tool_failure_envelope_chars(ImageGenTool::NAME.len());

/// The room the tool's text has: the result truncation less everything wrapped around it.
const FAILURE_MESSAGE_CHARS: usize = crate::util::TOOL_OUTPUT_BUDGET_CHARS - FAILURE_ENVELOPE_CHARS;

/// A generation cut short by process shutdown, on the outer race and mid-request alike.
const SHUTDOWN_ABORTED: &str = "Shutting down — image generation aborted";

const DEFAULT_ASPECT_RATIO: &str = "9:16";

const IMAGE_GEN_MAX_ATTEMPTS: u32 = 2;

/// Retry only failures that surface within this window. Generations complete in 92–99 s, so a
/// failure inside it is a prompt transport/availability one; a later one may have completed
/// server-side with the response lost.
const IMAGE_GEN_QUICK_FAILURE_MS: u64 = 60_000;

/// Backoff before the retry when the response carries no Retry-After header.
const IMAGE_GEN_BACKOFF_MS: u64 = 5_000;

/// Classification of one attempt failure, captured at the HTTP boundary so the true cause survives.
enum AttemptFailure {
    /// Client-side timeout: `connect` separates one that never reached the provider from a
    /// full-timeout one.
    Timeout { elapsed_ms: u64, connect: bool },
    /// Transport-level failure: connection refused or reset, no HTTP response.
    Transport { elapsed_ms: u64 },
    Http {
        status: u16,
        body: String,
        retry_after_ms: Option<u64>,
        elapsed_ms: u64,
    },
    /// A 2xx body that could not be read — possibly completed and billed, never retried.
    BodyRead,
    /// A 2xx body that did not parse as JSON.
    Parse { message: String },
}

impl AttemptFailure {
    /// Whether this failure may be retried: prompt, transient ones only.
    fn retryable(&self) -> bool {
        match self {
            Self::Timeout {
                elapsed_ms,
                connect,
            } => {
                // Only connect timeouts are safe: the request never reached the provider.
                *connect && *elapsed_ms < IMAGE_GEN_QUICK_FAILURE_MS
            }
            Self::Transport { elapsed_ms } => *elapsed_ms < IMAGE_GEN_QUICK_FAILURE_MS,
            Self::Http {
                status, elapsed_ms, ..
            } => {
                matches!(status, 429 | 502 | 503 | 524 | 529)
                    && *elapsed_ms < IMAGE_GEN_QUICK_FAILURE_MS
            }
            Self::BodyRead | Self::Parse { .. } => false,
        }
    }

    fn retry_after_ms(&self) -> Option<u64> {
        match self {
            Self::Http { retry_after_ms, .. } => *retry_after_ms,
            _ => None,
        }
    }
}

enum AttemptOutcome {
    /// Every attempt failed; the last failure is the cause.
    Failed(Vec<AttemptFailure>),
    /// Global shutdown raced the attempt.
    Aborted,
}

/// One model's POST — the tool's only outward step, and the seam a test drives.
#[async_trait]
trait ImageSender: Send + Sync {
    async fn post(
        &self,
        url: &str,
        body: &serde_json::Value,
        auth: &str,
    ) -> Result<serde_json::Value, AttemptFailure>;

    /// The retry backoff floor; a check's scripted sender shortens it, since it drives the retry,
    /// not the pause.
    fn backoff_ms(&self) -> u64 {
        IMAGE_GEN_BACKOFF_MS
    }
}

struct HttpSender;

#[async_trait]
impl ImageSender for HttpSender {
    async fn post(
        &self,
        url: &str,
        body: &serde_json::Value,
        auth: &str,
    ) -> Result<serde_json::Value, AttemptFailure> {
        attempt_image_generation(url, body, auth).await
    }
}

/// POST one model's request with bounded retries: prompt failures only (transport,
/// 429/502/503/524/529), backoff, at most one retry, and only inside `IMAGE_GEN_QUICK_FAILURE_MS` —
/// later means a long generation may have been billed. Never retry full-timeout hangs, other 4xx, a
/// body-read failure after a 2xx, or a 200-with-error body.
async fn generate_image_with_retries(
    url: &str,
    body: &serde_json::Value,
    auth: &str,
    sender: &dyn ImageSender,
) -> Result<serde_json::Value, AttemptOutcome> {
    let mut failures: Vec<AttemptFailure> = Vec::new();
    for attempt in 1..=IMAGE_GEN_MAX_ATTEMPTS {
        match sender.post(url, body, auth).await {
            Ok(body) => return Ok(body),
            Err(failure) => {
                let retryable = failure.retryable();
                failures.push(failure);
                if !retryable || attempt == IMAGE_GEN_MAX_ATTEMPTS {
                    return Err(AttemptOutcome::Failed(failures));
                }
                let backoff = sender.backoff_ms();
                let sleep_ms = failures
                    .last()
                    .and_then(AttemptFailure::retry_after_ms)
                    .map_or(backoff, |ms| ms.clamp(backoff, RETRY_AFTER_MAX_MS));
                if !crate::shutdown::sleep_or_shutdown(Duration::from_millis(sleep_ms)).await {
                    return Err(AttemptOutcome::Aborted);
                }
            }
        }
    }
    unreachable!("loop is bounded by IMAGE_GEN_MAX_ATTEMPTS")
}

/// One POST attempt with the dedicated 10-minute client: the parsed 2xx body or a classified
/// failure.
async fn attempt_image_generation(
    url: &str,
    body: &serde_json::Value,
    auth: &str,
) -> Result<serde_json::Value, AttemptFailure> {
    let started = Instant::now();
    let client = crate::util::http::image_gen_http_client();
    let response = match client
        .post(url)
        .header("Authorization", auth)
        .json(body)
        .send()
        .await
    {
        Ok(response) => response,
        Err(e) => {
            let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(0);
            return Err(if e.is_timeout() {
                AttemptFailure::Timeout {
                    elapsed_ms,
                    // A connect timeout never reached the provider (safe to retry); the full
                    // timeout may have completed.
                    connect: e.is_connect(),
                }
            } else {
                tracing::debug!(error = %e, "Image generation transport error");
                AttemptFailure::Transport { elapsed_ms }
            });
        }
    };

    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(0);
    if !response.status().is_success() {
        let status = response.status().as_u16();
        let retry_after_ms = retry_after_header(response.headers());
        let body = read_error_body(response, "Image generation").await;
        return Err(AttemptFailure::Http {
            status,
            body,
            retry_after_ms,
            elapsed_ms,
        });
    }

    let body_text = match response.text().await {
        Ok(text) => text,
        Err(e) => {
            tracing::warn!(error = %e, "Failed to read image generation response body");
            return Err(AttemptFailure::BodyRead);
        }
    };
    let parsed =
        crate::util::http::parse_json_response(&body_text, "Image generation").map_err(|e| {
            AttemptFailure::Parse {
                message: e.to_string(),
            }
        })?;
    Ok(parsed)
}

/// The user-visible terminal error from the failure trail, stating the actual cause.
fn build_terminal_message(failures: &[AttemptFailure], has_references: bool) -> String {
    let last = failures.last().expect("at least one failure");
    let cause = failure_cause(last, has_references);
    let attempts = failures.len();
    let prefix = if attempts > 1 {
        format!("Image generation failed after {attempts} attempt(s): ")
    } else if matches!(last, AttemptFailure::Parse { .. }) {
        // A single-attempt parse failure keeps its message without an extra prefix.
        String::new()
    } else {
        "Image generation failed: ".to_string()
    };
    format!("{prefix}{cause}")
}

fn describe_failure(failures: &[AttemptFailure], has_references: bool) -> String {
    let cause = failure_cause(
        failures.last().expect("at least one failure"),
        has_references,
    );
    if failures.len() > 1 {
        format!("{cause} ({} attempts)", failures.len())
    } else {
        cause
    }
}

/// The cause of one attempt failure — the provider's own explanation, never an invented one.
fn failure_cause(last: &AttemptFailure, has_references: bool) -> String {
    match last {
        // Parse failures already carry a fully-formed message, used verbatim.
        AttemptFailure::Parse { message } => message.clone(),
        AttemptFailure::Timeout {
            elapsed_ms,
            connect,
        } => {
            let secs = elapsed_ms / 1000;
            // Only two combinations are reachable: a connect timeout at the 10 s connect limit, a
            // request timeout at the 10-minute request limit.
            if *connect {
                format!(
                    "connection timed out after {secs} s — the request never reached \
                     the provider"
                )
            } else {
                format!(
                    "request timed out after {secs} s (client-side 10-minute limit) — \
                     the provider may still complete the generation server-side; \
                     not auto-retried"
                )
            }
        }
        AttemptFailure::Transport { elapsed_ms } => {
            if *elapsed_ms >= IMAGE_GEN_QUICK_FAILURE_MS {
                format!(
                    "transport error after {} s — the connection was lost mid-flight; the \
                     generation may have completed and been billed server-side; verify \
                     before retrying",
                    elapsed_ms / 1000,
                )
            } else {
                "transport error — the request did not reach the provider or no response \
                 was received"
                    .to_string()
            }
        }
        AttemptFailure::Http { status, body, .. } => {
            describe_http_failure(*status, body, has_references)
        }
        AttemptFailure::BodyRead => {
            "received a 2xx response but the body could not be read — the generation may \
             have completed and been billed server-side; verify before retrying"
                .to_string()
        }
    }
}

/// Map an HTTP status to the typed provider error description, including the provider's own message
/// when the body parses. The cause is never invented. When the request carried input images
/// (`has_references`), the message hints that the provider may accept fewer references than the
/// catalog declares.
fn describe_http_failure(status: u16, body: &str, has_references: bool) -> String {
    let typed = match status {
        400 => "provider refused the request (HTTP 400)".to_string(),
        402 => "insufficient credits — add credits to the provider account and retry (HTTP 402)"
            .to_string(),
        429 => "rate limit exceeded (HTTP 429)".to_string(),
        502 => "provider unavailable (HTTP 502)".to_string(),
        503 => "provider overloaded (HTTP 503)".to_string(),
        504 => "provider timeout (HTTP 504)".to_string(),
        524 | 529 => format!("edge timeout or overload (HTTP {status})"),
        _ => format!("HTTP {status}"),
    };
    let provider_msg = serde_json::from_str::<serde_json::Value>(body)
        .ok()
        .and_then(|v| crate::util::extract_provider_error_detail(&v));
    let mut described = match provider_msg {
        Some(msg) => format!("{typed}: {msg}"),
        None => typed,
    };
    if status == 400 && has_references {
        described.push_str(
            " If the refusal is about the number of input images, the provider may \
             accept fewer than the catalog declares — retry with fewer images.",
        );
    }
    described
}

/// Build the dedicated Image API body from tool args and the model's declarations; `info` is `None`
/// on the fail-open shape, which sends only user-provided parameters. `size` is the pre-validated
/// [`resolve_size`] result; reference-count validation is the caller's, so this builder trusts the
/// count.
fn build_request_body(
    model: &str,
    prompt: &str,
    aspect_ratio: Option<&str>,
    size: Option<(&'static str, String)>,
    references: &[crate::util::ReferenceImage],
    info: Option<&ImageModelInfo>,
) -> serde_json::Value {
    let mut body = json!({
        "model": model,
        "prompt": prompt,
    });

    if let Some(info) = info {
        if info.declares("aspect_ratio")
            && let Some(ratio) = aspect_ratio
        {
            // "auto" is only valid where the model declares it; otherwise fall back to the safe
            // default.
            let ratio = if ratio == "auto" && !info.enum_contains("aspect_ratio", "auto") {
                DEFAULT_ASPECT_RATIO
            } else {
                ratio
            };
            body["aspect_ratio"] = json!(ratio);
        }
    } else if let Some(ratio) = aspect_ratio {
        // Fail-open: only what the user provided; guessing the size parameter is not an option.
        body["aspect_ratio"] = json!(ratio);
    }

    if !references.is_empty() {
        body[super::INPUT_REFERENCES_KEY] = super::reference_json(references);
    }

    // The size is pre-validated by `resolve_size`, so apply it unconditionally.
    if let Some((key, value)) = size {
        body[key] = json!(value);
    }

    body
}

/// Validate the reference count against the catalog's range, clamped to the provider's ceiling.
/// Runs in [`eligibility`] before any body is built.
fn validate_reference_count(
    model: &str,
    info: &ImageModelInfo,
    count: usize,
) -> anyhow::Result<()> {
    let Some(max) = info
        .range_max("input_references")
        .map(super::effective_reference_max)
    else {
        // The model declares no reference input at all.
        anyhow::bail!(
            "Model `{model}` does not support reference images. \
             Retry without this generation's reference images."
        );
    };
    #[expect(clippy::cast_possible_wrap)]
    if count as i64 <= max {
        return Ok(());
    }
    anyhow::bail!(
        "Model `{model}` supports at most {max} reference image(s), got {count}. \
         Retry with fewer images.",
    )
}

/// Resolve the requested `size` to the request-body key and value the model accepts. The model
/// decides which sizes exist, so an inexpressible value is refused with the ones it supports. A
/// tier (`2K`) is case-insensitive and goes through `resolution` when the model declares it, else
/// `size`; pixels (`1024x1024`) always go through `size`.
fn resolve_size(
    model: &str,
    size: Option<&str>,
    info: &ImageModelInfo,
) -> anyhow::Result<Option<(&'static str, String)>> {
    let Some(size) = size.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };

    let (key, value) = if size.contains(['x', 'X', '×']) {
        ("size", size.to_string())
    } else if info.declares("resolution") {
        ("resolution", size.to_uppercase())
    } else {
        ("size", size.to_uppercase())
    };

    if !info.declares(key) {
        return Err(unsupported_size(model, size, info));
    }
    // A declared enum is the model's own list; another constraint shape declares the parameter
    // unenumerated.
    if let Some(values) = info.enum_values(key)
        && !values.iter().any(|v| v.eq_ignore_ascii_case(&value))
    {
        return Err(unsupported_size(model, size, info));
    }

    Ok(Some((key, value)))
}

/// The refusal for a size the model cannot express: the values it accepts, or that it has none.
fn unsupported_size(model: &str, size: &str, info: &ImageModelInfo) -> anyhow::Error {
    let supported: Vec<&str> = ["resolution", "size"]
        .iter()
        .filter_map(|param| info.enum_values(param))
        .flatten()
        .map(String::as_str)
        .collect();
    if supported.is_empty() {
        anyhow::anyhow!(
            "usage: model `{model}` has no adjustable image size — \
             hint: omit this generation's size"
        )
    } else {
        anyhow::anyhow!(
            "usage: model `{model}` does not support size `{size}` — \
             hint: pass a size it supports: {}",
            supported.join(", ")
        )
    }
}

static CANONICAL_ASPECT_RATIOS: &[(&str, f64)] = &[
    ("1:1", 1.0),
    ("16:9", 16.0 / 9.0),
    ("9:16", 9.0 / 16.0),
    ("4:3", 4.0 / 3.0),
    ("3:4", 3.0 / 4.0),
    ("3:2", 3.0 / 2.0),
    ("2:3", 2.0 / 3.0),
    ("4:5", 4.0 / 5.0),
    ("5:4", 5.0 / 4.0),
    ("1:2", 1.0 / 2.0),
    ("2:1", 2.0 / 1.0),
    ("1:4", 1.0 / 4.0),
    ("4:1", 4.0 / 1.0),
    ("21:9", 21.0 / 9.0),
    ("9:21", 9.0 / 21.0),
    ("1:8", 1.0 / 8.0),
    ("8:1", 8.0 / 1.0),
    ("9:19.5", 9.0 / 19.5),
    ("19.5:9", 19.5 / 9.0),
    ("9:20", 9.0 / 20.0),
    ("20:9", 20.0 / 9.0),
];

fn resolve_aspect_ratio(aspect_ratio: Option<&str>, reference_paths: &[PathBuf]) -> String {
    match aspect_ratio {
        Some(ar) => ar.to_string(),
        None if !reference_paths.is_empty() => {
            let first = &reference_paths[0];
            if let Some(ratio) = detect_aspect_ratio_from_image(first) {
                tracing::debug!(
                    "Auto-detected aspect ratio {ratio} from reference image `{}`",
                    first.display(),
                );
                ratio.to_string()
            } else {
                tracing::debug!(
                    "Could not detect aspect ratio from reference image `{}`, falling back to {DEFAULT_ASPECT_RATIO}",
                    first.display(),
                );
                DEFAULT_ASPECT_RATIO.to_string()
            }
        }
        None => DEFAULT_ASPECT_RATIO.to_string(),
    }
}

/// Closest canonical ratio from a header-only read (PNG/JPEG/WebP); `None` if unreadable or zero.
fn detect_aspect_ratio_from_image(path: &Path) -> Option<&'static str> {
    let (width, height) = image::image_dimensions(path).ok()?;
    find_closest_aspect_ratio(width, height)
}

fn find_closest_aspect_ratio(width: u32, height: u32) -> Option<&'static str> {
    // Guard against zero dimensions (would produce ∞ or panic at division)
    if width == 0 || height == 0 {
        return None;
    }

    let ratio = f64::from(width) / f64::from(height);

    // `min_by`, so when two ratios are equally close the first in declaration order wins.
    CANONICAL_ASPECT_RATIOS
        .iter()
        .min_by(|a, b| {
            let da = (ratio - a.1).abs();
            let db = (ratio - b.1).abs();
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(name, _)| *name)
}

/// Extract the first non-empty `data[].b64_json` payload and its optional `media_type`: raw base64
/// (not a data URI), `media_type` possibly absent (PNG default). `Err` when the body carries a
/// provider `error` object — a billed 200-with-error — or lacks image data.
fn extract_response_image(body: &serde_json::Value) -> anyhow::Result<(String, Option<String>)> {
    if let Some(err) = body.get("error") {
        let err_type = err
            .get("type")
            .and_then(|v| v.as_str())
            .unwrap_or("provider error");
        let message = err
            .get("message")
            .and_then(|v| v.as_str())
            .unwrap_or("no details");
        anyhow::bail!("{err_type}: {message}");
    }
    body.get("data")
        .and_then(|v| v.as_array())
        .and_then(|data| {
            data.iter().find_map(|entry| {
                let b64 = entry.get("b64_json").and_then(|v| v.as_str())?;
                if b64.is_empty() {
                    return None;
                }
                let media_type = entry
                    .get("media_type")
                    .and_then(|v| v.as_str())
                    .map(String::from);
                Some((b64.to_string(), media_type))
            })
        })
        .ok_or_else(|| anyhow::anyhow!("response did not contain image data (data[].b64_json)"))
}

#[must_use]
fn extension_for_media_type(media_type: Option<&str>) -> &'static str {
    match media_type {
        Some("image/jpeg") => "jpg",
        Some("image/webp") => "webp",
        Some("image/svg+xml") => "svg",
        _ => "png",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::media_catalog::image::{ImageCatalog, parse_catalog};
    use crate::util::UnwrapPoison;
    use crate::util::test::ConfigFixture;
    use std::collections::{HashMap, VecDeque};
    use std::sync::{Arc, Mutex};

    /// Fixture catalog: a hybrid model, a recraft-like one, an explicit-pixel one, one over the
    /// cap, a text-only one.
    fn fixture_catalog() -> ImageCatalog {
        parse_catalog(&json!({
            "data": [
                {
                    "id": "qwen/qwen-image-3-pro",
                    "architecture": { "output_modalities": ["image"] },
                    "supported_parameters": {
                        "resolution": { "type": "enum", "values": ["1K", "2K"] },
                        "aspect_ratio": { "type": "enum", "values": ["1:1", "9:16"] },
                        "input_references": { "type": "range", "min": 0, "max": 4 }
                    }
                },
                {
                    "id": "recraft/recraft-v4.1",
                    "architecture": { "output_modalities": ["image"] },
                    "supported_parameters": {
                        "aspect_ratio": { "type": "enum", "values": ["1:1", "9:16", "auto"] },
                        "input_references": { "type": "range", "min": 0, "max": 1 }
                    }
                },
                {
                    "id": "acme/pixels",
                    "architecture": { "output_modalities": ["image"] },
                    "supported_parameters": {
                        "size": { "type": "enum", "values": ["1024x1024", "2048x2048"] }
                    }
                },
                {
                    "id": "huge/refs",
                    "architecture": { "output_modalities": ["image"] },
                    "supported_parameters": {
                        "input_references": { "type": "range", "min": 0, "max": 20 }
                    }
                },
                {
                    "id": "text-only/model",
                    "architecture": { "output_modalities": ["text"] },
                    "supported_parameters": {}
                }
            ]
        }))
        .expect("valid fixture")
    }

    #[tokio::test]
    #[serial_test::serial(active_models, config_persist)]
    async fn a_models_body_carries_its_provider_pin() {
        let _config = ConfigFixture::snapshot();
        let _ = crate::config::CONFIG
            .set_string_field("provider_endpoint", "http://127.0.0.1:11434/v1");
        let mut no_refs: [crate::util::ReferenceImage; 0] = [];

        assert_eq!(
            build_body(
                crate::config::DEFAULT_IMAGE_GEN_MODEL,
                "a cat",
                None,
                None,
                &mut no_refs,
                None
            )
            .expect("a body")["provider"],
            json!({"order": ["google-vertex/global"], "allow_fallbacks": false}),
            "the hand-checked provider is sent, and fallbacks are off"
        );
        assert_eq!(
            build_body(
                "microsoft/mai-image-2.7",
                "a cat",
                None,
                None,
                &mut no_refs,
                None
            )
            .expect("a body")["provider"]["order"],
            json!(["azure"]),
            "a model carries its own pin"
        );

        // The coded pin is a default: a stored per-model order wins.
        let mut overridden = crate::config::CONFIG.snapshot();
        overridden.model_routings = vec![crate::config::ModelRouting {
            model: crate::config::DEFAULT_IMAGE_GEN_MODEL.to_string(),
            provider_order: Some("custom/host".to_string()),
            manager_provider_order: None,
            worker_provider_order: None,
        }];
        crate::config::CONFIG.swap(overridden);
        assert_eq!(
            build_body(
                crate::config::DEFAULT_IMAGE_GEN_MODEL,
                "a cat",
                None,
                None,
                &mut no_refs,
                None
            )
            .expect("a body")["provider"]["order"],
            json!(["custom/host"]),
            "a stored order for the model overrides the coded pin"
        );

        assert!(
            build_body("vendor/unpinned", "a cat", None, None, &mut no_refs, None)
                .expect("a body")
                .get("provider")
                .is_none(),
            "a model with no list keeps the router's own choice"
        );
    }

    struct Scripted {
        answers: Mutex<HashMap<String, VecDeque<Result<serde_json::Value, AttemptFailure>>>>,
        sent: Mutex<Vec<(String, serde_json::Value)>>,
    }

    #[async_trait]
    impl ImageSender for Scripted {
        fn backoff_ms(&self) -> u64 {
            // The retry is what these checks drive; the pause before it has no claim on them.
            1
        }

        async fn post(
            &self,
            url: &str,
            body: &serde_json::Value,
            _auth: &str,
        ) -> Result<serde_json::Value, AttemptFailure> {
            let model = body["model"]
                .as_str()
                .expect("every request body names its model")
                .to_string();
            self.sent
                .lock()
                .unwrap_poison()
                .push((model.clone(), body.clone()));
            let mut answers = self.answers.lock().unwrap_poison();
            let queue = answers
                .get_mut(&model)
                .unwrap_or_else(|| panic!("unscripted image POST to `{model}` ({url})"));
            queue
                .pop_front()
                .unwrap_or_else(|| panic!("scripted answers for `{model}` exhausted ({url})"))
        }
    }

    impl Scripted {
        fn new() -> Self {
            Self {
                answers: Mutex::new(HashMap::new()),
                sent: Mutex::new(Vec::new()),
            }
        }

        fn answer(&self, model: &str, answer: Result<serde_json::Value, AttemptFailure>) {
            self.answers
                .lock()
                .unwrap_poison()
                .entry(model.to_string())
                .or_default()
                .push_back(answer);
        }

        fn models_sent(&self) -> Vec<String> {
            self.sent
                .lock()
                .unwrap_poison()
                .iter()
                .map(|(model, _)| model.clone())
                .collect()
        }

        fn bodies(&self) -> Vec<serde_json::Value> {
            self.sent
                .lock()
                .unwrap_poison()
                .iter()
                .map(|(_, body)| body.clone())
                .collect()
        }
    }

    fn http(status: u16, body: &str) -> AttemptFailure {
        AttemptFailure::Http {
            status,
            body: body.to_string(),
            retry_after_ms: None,
            elapsed_ms: 1_000,
        }
    }

    fn served(b64: &str) -> serde_json::Value {
        json!({"data": [{"b64_json": b64}]})
    }

    #[test]
    fn provider_words_breaks_every_media_marker_kind() {
        assert_eq!(provider_words("[FILE:/tmp/x]"), "[FILE]");
        assert_eq!(provider_words("[AUDIO:/tmp/a]"), "[AUDIO]");
        assert_eq!(
            provider_words("bad [VOICE:/tmp/v] and [IMAGE:/tmp/i]"),
            "bad [VOICE] and [IMAGE]"
        );
        assert_eq!(
            provider_words("rate limited, try later"),
            "rate limited, try later"
        );
    }

    #[test]
    fn produced_image_count_counts_only_served_images() {
        assert_eq!(produced_image_count(&served("abc")), 1);
        assert_eq!(
            produced_image_count(&json!({
                "data": [
                    {"b64_json": "a"},
                    {"b64_json": "b"},
                    {"url": "https://example.test/i.png"}
                ]
            })),
            3
        );
        assert_eq!(
            produced_image_count(&json!({"data": [{"b64_json": ""}]})),
            0
        );
        assert_eq!(
            produced_image_count(&json!({"error": {"message": "no"}})),
            0
        );
    }

    #[tokio::test]
    async fn response_errors_keep_their_wording() {
        let err = extract_response_image(&json!({
            "error": {"type": "content_policy", "message": "nope"}
        }))
        .expect_err("a billed error body is refused");
        assert_eq!(err.to_string(), "content_policy: nope");

        let err = extract_response_image(&json!({"error": {}}))
            .expect_err("a bare error body is refused");
        assert_eq!(err.to_string(), "provider error: no details");

        let err = extract_response_image(&json!({"data": [{"b64_json": ""}]}))
            .expect_err("empty image data is refused");
        assert_eq!(
            err.to_string(),
            "response did not contain image data (data[].b64_json)"
        );

        let dir = tempfile::TempDir::new().expect("tempdir");
        let ws = crate::workspace::test_ws_named(&dir.path().to_string_lossy(), "image-gen-errors");
        let err = save_response(
            &ws,
            &json!({"error": {"type": "content_policy", "message": "nope"}}),
        )
        .await
        .expect_err("a billed error body is refused");
        assert_eq!(
            err.to_string(),
            "Image generation response error: content_policy: nope"
        );
    }

    /// What the model receives for a failure: the caller's wrapper, then the failure envelope.
    fn delivered(failure: &str) -> String {
        crate::tools::format_tool_failure_feedback(
            "image_gen",
            &json!({ "prompt": "生成".repeat(600) }),
            &crate::tools::tool_failure_reason("image_gen", failure),
        )
    }

    fn seed_fixture() {
        crate::tools::media_catalog::image::seed_cache(Some(Arc::new(fixture_catalog())));
    }

    /// Seed the process-global catalog, arming the membership-miss refresh cooldown so later misses
    /// re-check it.
    async fn seed_fixture_catalog() {
        seed_fixture();
        let _ = resolve_image_model(crate::config::DEFAULT_PROVIDER_ENDPOINT, "probe/absent").await;
        seed_fixture();
    }

    #[tokio::test]
    #[serial_test::serial(active_models, config_persist)]
    async fn plan_step_accepts_declared_sizes_and_refuses_before_sending() {
        seed_fixture_catalog().await;

        let (info, size) = plan_step("qwen/qwen-image-3-pro", 1, Some("1K"))
            .await
            .expect("the fixture model accepts 1K");
        assert!(info.is_some());
        assert_eq!(size, Some(("resolution", "1K".to_string())));

        let (_, size) = plan_step("acme/pixels", 0, Some("1024x1024"))
            .await
            .expect("the pixel model accepts an explicit size");
        assert_eq!(size, Some(("size", "1024x1024".to_string())));

        // Too many references for the provider itself: refused before the catalog.
        let err = plan_step("qwen/qwen-image-3-pro", 17, None)
            .await
            .expect_err("the provider cap is 16");
        assert!(
            err.to_string()
                .contains("at most 16 reference image(s), got 17"),
            "{err:#}"
        );

        // The model's own reference cap.
        let err = plan_step("recraft/recraft-v4.1", 2, None)
            .await
            .expect_err("recraft declares at most one reference");
        assert!(
            err.to_string()
                .contains("supports at most 1 reference image(s), got 2"),
            "{err:#}"
        );

        // A size the model cannot express names what it accepts.
        let err = plan_step("recraft/recraft-v4.1", 0, Some("1K"))
            .await
            .expect_err("recraft has no size parameter");
        assert!(
            err.to_string().contains("has no adjustable image size"),
            "{err:#}"
        );

        let err = plan_step("acme/pixels", 0, Some("1K"))
            .await
            .expect_err("acme declares only pixels");
        let message = err.to_string();
        assert!(message.contains("does not support size `1K`"), "{message}");
        assert!(message.contains("1024x1024, 2048x2048"), "{message}");

        // The catalog says the model is text-only, or does not list it at all.
        let err = plan_step("text-only/model", 0, None)
            .await
            .expect_err("text-only is not an image model");
        assert!(
            err.to_string().contains("does not list image output"),
            "{err:#}"
        );

        let err = plan_step("gone/model", 0, None)
            .await
            .expect_err("an unlisted model is refused");
        assert!(
            err.to_string()
                .contains("not in the OpenRouter image-models catalog"),
            "{err:#}"
        );
    }

    #[tokio::test]
    #[serial_test::serial(active_models, config_persist)]
    async fn an_unreachable_catalog_fails_open() {
        crate::tools::media_catalog::image::seed_cache(None);
        let (info, size) = plan_step("qwen/qwen-image-3-pro", 2, Some("1K"))
            .await
            .expect("an unavailable catalog does not refuse the call");
        assert!(info.is_none());
        assert!(size.is_none(), "the size is dropped, not guessed");
    }

    fn generation(
        images: &[String],
        aspect_ratio: Option<&str>,
        size: Option<&str>,
    ) -> serde_json::Value {
        let mut entry = serde_json::Map::new();
        if !images.is_empty() {
            entry.insert("images".to_string(), json!(images));
        }
        if let Some(aspect_ratio) = aspect_ratio {
            entry.insert("aspect_ratio".to_string(), json!(aspect_ratio));
        }
        if let Some(size) = size {
            entry.insert("size".to_string(), json!(size));
        }
        entry.into()
    }

    fn batch_args(generations: &[serde_json::Value]) -> serde_json::Value {
        json!({ "prompt": "retouch the defects", "generations": generations })
    }

    fn batch_config(model: &str) -> ConfigFixture {
        let guard = ConfigFixture::snapshot();
        let _ = crate::config::CONFIG.set_string_field("provider_key", "test-key");
        let _ = crate::config::CONFIG.set_string_field("image_gen_model", model);
        guard
    }

    async fn with_test_stores<T>(call: impl std::future::Future<Output = T>) -> T {
        crate::util::test::init_test_stores().await;
        call.await
    }

    fn uploads_ws(count: usize) -> (tempfile::TempDir, crate::Workspace, Vec<String>) {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let ws = crate::workspace::test_ws_named(&dir.path().to_string_lossy(), "image-gen-batch");
        let uploads = dir.path().join("uploads");
        std::fs::create_dir_all(&uploads).expect("uploads dir");
        let paths = (0..count)
            .map(|index| {
                let path = uploads.join(format!("ref-{index}.png"));
                std::fs::write(&path, crate::util::test::noisy_png(2, 2)).expect("reference");
                path.to_string_lossy().into_owned()
            })
            .collect();
        (dir, ws, paths)
    }

    /// An unusable generation refuses the whole call before a picture is requested.
    #[tokio::test]
    #[serial_test::serial(active_models, config_persist)]
    async fn a_call_is_refused_before_anything_is_spent() {
        crate::util::test::init_test_stores().await;
        seed_fixture_catalog().await;
        let own = "qwen/qwen-image-3-pro";
        let _config = batch_config(own);
        let dir = tempfile::TempDir::new().expect("tempdir");
        let uploads = dir.path().join("uploads");
        std::fs::create_dir_all(&uploads).expect("uploads dir");
        let upload = uploads.join("ref.png");
        std::fs::write(&upload, crate::util::test::noisy_png(2, 2)).expect("reference");
        let upload = upload.to_string_lossy().into_owned();
        // The file exists, but outside the caller's workspace, so no generation may read it.
        let elsewhere = tempfile::TempDir::new().expect("tempdir");
        let outside = elsewhere.path().join("outside.png");
        std::fs::write(&outside, crate::util::test::noisy_png(2, 2)).expect("reference");
        let outside = outside.to_string_lossy().into_owned();
        let mut too_many: Vec<serde_json::Value> = (0..MAX_GENERATIONS)
            .map(|_| generation(&[], None, None))
            .collect();
        too_many.push(generation(&[], None, None));
        let ws =
            crate::workspace::test_ws_named(&dir.path().to_string_lossy(), "image-gen-refused");

        let cases: Vec<(&str, serde_json::Value, &str)> = vec![
            (
                "no generations at all",
                json!({ "prompt": "retouch the defects" }),
                "missing required argument \"generations\"",
            ),
            (
                "an empty list",
                batch_args(&[]),
                "is empty — ask for at least one picture",
            ),
            (
                "more than the limit",
                batch_args(&too_many),
                "at most 10 are produced per call",
            ),
            (
                "an entry that is no generation",
                batch_args(&[generation(&[], None, None), json!("a cat")]),
                "generation 2 of \"generations\" must be an object",
            ),
            (
                "a reference outside the workspace",
                batch_args(&[
                    generation(&[], None, None),
                    generation(std::slice::from_ref(&outside), None, None),
                ]),
                "generation 2: forbidden",
            ),
            (
                "more references than the provider accepts",
                batch_args(&[generation(&vec![upload; 17], None, None)]),
                "generation 1: Image generation supports at most 16 reference image(s)",
            ),
        ];

        let scripted = Scripted::new();
        for (name, args, reason) in cases {
            let err = with_test_stores(ImageGenTool.batch(&ws, &args, &scripted))
                .await
                .err()
                .unwrap_or_else(|| panic!("[{name}] the call must be refused"));
            let message = format!("{err:#}");
            assert!(
                message.contains(reason),
                "[{name}] must name the fault ({reason:?}): {message}"
            );
        }
        assert!(
            scripted.models_sent().is_empty(),
            "nothing may be requested for a refused call: {:?}",
            scripted.models_sent()
        );
    }

    /// A pre-send refusal of the configured model ends the whole call before any POST.
    #[tokio::test]
    #[serial_test::serial(active_models, config_persist)]
    async fn a_pre_send_refusal_spends_nothing() {
        crate::util::test::init_test_stores().await;
        seed_fixture_catalog().await;
        let (_dir, ws, _) = uploads_ws(0);
        let scripted = Scripted::new();
        let _config = batch_config("text-only/model");
        let args = batch_args(&[generation(&[], None, None)]);
        let err = with_test_stores(async { ImageGenTool.batch(&ws, &args, &scripted).await })
            .await
            .expect_err("a pre-send refusal fails the call");
        assert!(
            format!("{err:#}").contains("does not list image output"),
            "{err:#}"
        );
        assert!(
            scripted.models_sent().is_empty(),
            "nothing may be POSTed for a refused call: {:?}",
            scripted.models_sent()
        );
    }

    /// A terminal failure makes one POST and ends the call — no retry, no second model.
    #[tokio::test]
    #[serial_test::serial(active_models, config_persist)]
    async fn a_terminal_failure_never_tries_another_model() {
        crate::util::test::init_test_stores().await;
        seed_fixture_catalog().await;
        let model = "qwen/qwen-image-3-pro";
        let _config = batch_config(model);
        let (_dir, ws, _) = uploads_ws(0);

        for (failure, cause) in [
            (
                http(400, r#"{"error":{"message":"unsupported"}}"#),
                "provider refused the request (HTTP 400)",
            ),
            (
                AttemptFailure::Timeout {
                    elapsed_ms: 600_000,
                    connect: false,
                },
                "timed out after 600 s",
            ),
            (AttemptFailure::BodyRead, "body could not be read"),
        ] {
            let scripted = Scripted::new();
            scripted.answer(model, Err(failure));

            let err = with_test_stores(async {
                let outcomes = ImageGenTool
                    .batch(&ws, &batch_args(&[generation(&[], None, None)]), &scripted)
                    .await?;
                ImageGenTool.answer(&outcomes)
            })
            .await
            .expect_err("a terminal failure is a failed call");

            assert_eq!(
                scripted.models_sent(),
                [model],
                "one POST: no retry, no second model"
            );
            let message = format!("{err:#}");
            assert!(message.contains(cause), "{message}");
        }
    }

    /// A transient failure retries the same model exactly once, then reports the terminal failure.
    #[tokio::test]
    #[serial_test::serial(active_models, config_persist)]
    async fn a_transient_failure_retries_the_same_model_once() {
        crate::util::test::init_test_stores().await;
        seed_fixture_catalog().await;
        let model = "qwen/qwen-image-3-pro";
        let _config = batch_config(model);
        let (_dir, ws, _) = uploads_ws(0);

        let scripted = Scripted::new();
        scripted.answer(
            model,
            Err(http(503, r#"{"error":{"message":"overloaded"}}"#)),
        );
        scripted.answer(
            model,
            Err(http(503, r#"{"error":{"message":"overloaded"}}"#)),
        );

        let err = with_test_stores(async {
            let outcomes = ImageGenTool
                .batch(&ws, &batch_args(&[generation(&[], None, None)]), &scripted)
                .await?;
            ImageGenTool.answer(&outcomes)
        })
        .await
        .expect_err("two transient failures end the call");

        assert_eq!(
            scripted.models_sent(),
            [model, model],
            "exactly two POSTs, both to the same model"
        );
        let message = format!("{err:#}");
        assert!(
            message.contains("Image generation failed after 2 attempt(s): "),
            "{message}"
        );
        assert!(
            message.contains("provider overloaded (HTTP 503)"),
            "{message}"
        );
    }

    /// A transient failure followed by a served response still yields the picture.
    #[tokio::test]
    #[serial_test::serial(active_models, config_persist)]
    async fn a_transient_failure_can_succeed_on_retry() {
        crate::util::test::init_test_stores().await;
        seed_fixture_catalog().await;
        let model = "qwen/qwen-image-3-pro";
        let _config = batch_config(model);
        let (_dir, ws, _) = uploads_ws(0);
        let picture = STANDARD.encode(crate::util::test::noisy_png(4, 4));

        let scripted = Scripted::new();
        scripted.answer(
            model,
            Err(http(429, r#"{"error":{"message":"slow down"}}"#)),
        );
        scripted.answer(model, Ok(served(&picture)));

        let output = with_test_stores(ImageGenTool.output(
            &ws,
            &batch_args(&[generation(&[], None, None)]),
            &scripted,
        ))
        .await
        .expect("the retry produces a picture");

        assert_eq!(scripted.models_sent(), [model, model]);
        assert_eq!(output.image_payloads.len(), 1);
        assert!(output.text.contains("[IMAGE:"), "{}", output.text);
    }

    /// Only the prompt is shared: each body carries its own references, aspect ratio and size.
    #[tokio::test]
    #[serial_test::serial(active_models, config_persist)]
    async fn each_generation_carries_its_own_settings_and_the_prompt_is_shared() {
        crate::util::test::init_test_stores().await;
        seed_fixture_catalog().await;
        let own = "qwen/qwen-image-3-pro";
        let _config = batch_config(own);
        let (_dir, ws, refs) = uploads_ws(1);
        let picture = STANDARD.encode(crate::util::test::noisy_png(4, 4));
        let scripted = Scripted::new();
        scripted.answer(own, Ok(served(&picture)));
        scripted.answer(own, Ok(served(&picture)));
        let args = batch_args(&[
            generation(&refs, Some("1:1"), Some("1K")),
            generation(&[], Some("16:9"), None),
        ]);

        let output = with_test_stores(ImageGenTool.output(&ws, &args, &scripted))
            .await
            .expect("both generations produce a picture");

        // Both generations are dispatched together, so the bodies are read as a set, not by
        // position.
        let bodies = scripted.bodies();
        assert_eq!(bodies.len(), 2, "one request per generation");
        for body in &bodies {
            assert_eq!(
                body["prompt"], "retouch the defects",
                "the prompt is shared"
            );
        }
        let square = bodies
            .iter()
            .find(|body| body["aspect_ratio"] == "1:1")
            .expect("the generation that named 1:1");
        assert_eq!(square["resolution"], "1K");
        assert_eq!(
            square[crate::tools::INPUT_REFERENCES_KEY]
                .as_array()
                .map(Vec::len),
            Some(1),
            "the generation carries its own reference"
        );
        let wide = bodies
            .iter()
            .find(|body| body["aspect_ratio"] == "16:9")
            .expect("the generation that named 16:9");
        assert!(
            wide.get("size").is_none() && wide.get("resolution").is_none(),
            "an unset setting borrows nothing from its sibling: {wide}"
        );
        assert!(
            wide.get(crate::tools::INPUT_REFERENCES_KEY).is_none(),
            "the generation without references asks for a text-to-image picture: {wide}"
        );
        assert_eq!(
            output.image_payloads.len(),
            2,
            "each picture stands on its own"
        );
        assert_eq!(
            output.text.lines().count(),
            2,
            "one line per generation: {}",
            output.text
        );
        assert!(output.text.starts_with("1. [IMAGE:"), "{}", output.text);
        assert!(
            output
                .text
                .lines()
                .nth(1)
                .is_some_and(|line| line.starts_with("2. [IMAGE:")),
            "the answer names the second position: {}",
            output.text
        );
    }

    /// One generation failing costs its siblings nothing: every produced picture arrives, the
    /// report naming all.
    #[tokio::test]
    #[serial_test::serial(active_models, config_persist)]
    async fn a_failed_generation_never_costs_its_siblings() {
        crate::util::test::init_test_stores().await;
        seed_fixture_catalog().await;
        let own = "qwen/qwen-image-3-pro";
        let _config = batch_config(own);
        let (_dir, ws, _) = uploads_ws(0);
        let picture = STANDARD.encode(crate::util::test::noisy_png(4, 4));
        let scripted = Scripted::new();
        scripted.answer(own, Ok(served(&picture)));
        scripted.answer(
            own,
            Err(http(400, r#"{"error":{"message":"unsupported"}}"#)),
        );
        scripted.answer(own, Ok(served(&picture)));

        let output = with_test_stores(ImageGenTool.output(
            &ws,
            &batch_args(&[
                generation(&[], None, None),
                generation(&[], None, None),
                generation(&[], None, None),
            ]),
            &scripted,
        ))
        .await
        .expect("a partly successful call is a success");

        let lines: Vec<&str> = output.text.lines().collect();
        assert_eq!(lines.len(), 3, "one line per generation: {}", output.text);
        assert!(lines[0].starts_with("1. [IMAGE:"), "{}", output.text);
        assert!(
            lines[1].starts_with("2. failed — ") && lines[1].contains("HTTP 400"),
            "the failed generation says why, by position: {}",
            output.text
        );
        assert!(lines[2].starts_with("3. [IMAGE:"), "{}", output.text);
        assert_eq!(
            output.image_payloads.len(),
            2,
            "a sibling's failure never costs a produced picture"
        );
        assert!(
            output.text_is_content,
            "the report is content the annotations must not replace"
        );
        assert!(
            crate::util::truncate_tool_output(&output.text) == output.text,
            "the report fits what a tool result may return: {} characters",
            output.text.chars().count()
        );
    }

    /// A provider-successful generation is counted even when the local save fails.
    #[tokio::test]
    #[serial_test::serial(active_models, config_persist, log_surface)]
    async fn a_provider_success_is_counted_even_when_saving_fails() {
        crate::util::test::init_test_stores().await;
        seed_fixture_catalog().await;
        let own = "qwen/qwen-image-3-pro";
        let _config = batch_config(own);
        let (_dir, ws, _) = uploads_ws(0);
        let (store, _tmp) = crate::open_test_store!(crate::logs::LogStore, "log");
        let _seam = crate::util::test::install_test_log_store(store.clone());
        let scripted = Scripted::new();
        // Invalid base64: the provider produced the image, the local decode fails.
        scripted.answer(own, Ok(served("!!!")));

        let tracking = Some(crate::agent::registry::AgentTracking {
            role: "assistant".to_string(),
            ticket: String::new(),
        });
        let output = crate::agent::CURRENT_TOOL_USER_NAME
            .scope("owner".to_string(), async {
                crate::agent::CURRENT_TOOL_AGENT_TRACKING
                    .scope(tracking, async {
                        with_test_stores(ImageGenTool.output(
                            &ws,
                            &batch_args(&[generation(&[], None, None)]),
                            &scripted,
                        ))
                        .await
                    })
                    .await
            })
            .await;
        assert!(
            output.is_err(),
            "the local save failure still fails the call"
        );

        let rows = store
            .conn
            .query(
                "SELECT role, user_name, image_count FROM usage_daily WHERE model = ?1",
                crate::db::params![own],
            )
            .await
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].get::<String>(0).unwrap(), "assistant");
        assert_eq!(rows[0].get::<String>(1).unwrap(), "owner");
        assert_eq!(rows[0].get::<i64>(2).unwrap(), 1);
    }

    /// The tightest room a call has: ten generations whose lines hold everything the answer owes.
    #[tokio::test]
    #[serial_test::serial(active_models, config_persist)]
    async fn ten_generations_fit_the_tool_result_budget() {
        crate::util::test::init_test_stores().await;
        seed_fixture_catalog().await;
        let own = "qwen/qwen-image-3-pro";
        let _config = batch_config(own);
        let (_dir, ws, _) = uploads_ws(0);
        let picture = STANDARD.encode(crate::util::test::noisy_png(4, 4));
        let refusal = format!(r#"{{"error":{{"message":"{}"}}}}"#, "生".repeat(400));
        let ten: Vec<serde_json::Value> = (0..MAX_GENERATIONS)
            .map(|_| generation(&[], None, None))
            .collect();

        let scripted = Scripted::new();
        for _ in 0..MAX_GENERATIONS {
            scripted.answer(own, Ok(served(&picture)));
        }
        let output = with_test_stores(ImageGenTool.output(&ws, &batch_args(&ten), &scripted))
            .await
            .expect("every generation is served");
        assert_eq!(
            output.image_payloads.len(),
            MAX_GENERATIONS,
            "every picture is attached"
        );
        assert_eq!(
            crate::util::truncate_tool_output(&output.text),
            output.text,
            "the report survives the tool-result budget whole: {} characters",
            output.text.chars().count()
        );
        let lines: Vec<&str> = output.text.lines().collect();
        assert_eq!(lines.len(), MAX_GENERATIONS, "{}", output.text);
        for (index, line) in lines.iter().enumerate() {
            assert!(
                line.starts_with(&format!("{}. [IMAGE:", index + 1)),
                "every position keeps its own line: {line}"
            );
            assert!(
                line.contains("(4x4)"),
                "the picture's own size survives the cut: {line}"
            );
        }

        let failed = Scripted::new();
        for _ in 0..MAX_GENERATIONS {
            failed.answer(own, Err(http(400, &refusal)));
        }
        let err = with_test_stores(async {
            let outcomes = ImageGenTool.batch(&ws, &batch_args(&ten), &failed).await?;
            ImageGenTool.answer(&outcomes)
        })
        .await
        .expect_err("nothing produced is a failed call");
        let delivered = delivered(&format!("{err:#}"));
        assert_eq!(
            crate::util::truncate_tool_output(&delivered),
            delivered,
            "the failure survives the tool-result budget whole: {} characters",
            delivered.chars().count()
        );
        for position in 1..=MAX_GENERATIONS {
            assert!(
                delivered.contains(&format!("\n{position}. ")),
                "position {position} is named: {delivered}"
            );
        }
    }
}
