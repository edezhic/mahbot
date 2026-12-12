//! The `image_gen` tool: text-to-image and image-to-image through OpenRouter's dedicated
//! Image API, walking the account's model picker and returning the file paths the reply can embed.
//!
//! One call carries one prompt shared by up to [`MAX_GENERATIONS`] generations, each with its
//! own reference images, aspect ratio and size. They are dispatched together — a batch is
//! bounded by its slowest picture — and each stands on its own: a generation that produced
//! nothing costs its siblings nothing.

use crate::channels::{MEDIA_MARKER_RE, MediaMarkerKind, has_media_marker};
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

/// Tool for generating images via OpenRouter's dedicated Image API, returning the paths the agent
/// embeds as `[IMAGE:path]`. One attempt walks the account's picker — its own model first, then
/// each other once — until one serves; when another model produced the picture, the result names
/// it and says what happened with the account's own.
pub struct ImageGenTool;

impl ImageGenTool {
    /// The tool's own name — what [`Tool::name`] reports and what the envelope is measured with.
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
                "prompt": {
                    "type": "string",
                    "description": "The picture to generate."
                },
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
                            "aspect_ratio": {
                                "type": "string",
                                "description": "This generation's aspect ratio, e.g. `16:9`."
                            },
                            "size": {
                                "type": "string",
                                "description": "This generation's size, e.g. `1K` or `1024x1024`."
                            }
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

    /// A command-line call is one generation built from its own flags, and reads the
    /// single-picture answer: the marker with the note, or that generation's own failure wording.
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

/// A finished generation: the picture on disk, its own pixel size (the file the user receives —
/// `None` when it holds no decodable raster picture), and the note that must reach the assistant
/// with it (`None` when the account's own model produced it).
struct Generated {
    path: PathBuf,
    size: Option<(u32, u32)>,
    note: Option<String>,
}

impl Generated {
    /// The payload carrying the picture into the conversation as a native image. `None` when
    /// the saved file cannot be re-encoded (fail-open, e.g. an SVG).
    async fn payload(&self) -> Option<super::ImagePayload> {
        let meta = crate::util::local_image_to_compressed_data_uri_with_meta(&self.path)
            .await
            .ok()?;
        Some(super::ImagePayload::from_compressed_meta(
            &self.path,
            meta,
            None,
            super::ImagePayloadSource::Generated,
        ))
    }
}

enum Produced {
    /// The picture on disk.
    Picture(Generated),
    /// Nothing was produced: the one-line reason every report carries, and — for a call asking
    /// for a single picture — the wording such a call has always failed with.
    Failed { short: String, full: Option<String> },
}

impl Produced {
    /// A generation that produced nothing, its one-line reason the whole wording too.
    fn failed(reason: impl Into<String>) -> Self {
        Self::Failed {
            short: reason.into(),
            full: None,
        }
    }
}

/// The one outcome a generation cannot own: global shutdown cut it, and the call keeps nothing.
struct Aborted;

/// One generation of a call, prepared before anything is sent: what its walk needs.
struct Prepared {
    plan: WalkPlan,
    aspect_ratio: Option<String>,
    size_arg: Option<String>,
    references: Vec<crate::util::ReferenceImage>,
}

/// What every generation of a call sends through: the shared prompt, the account's own model,
/// the endpoint and credentials, and whether the call asked for a single picture.
#[derive(Clone, Copy)]
struct Call<'a> {
    prompt: &'a str,
    own_model: &'a str,
    url: &'a str,
    auth: &'a str,
    sender: &'a dyn ImageSender,
    lone: bool,
}

impl ImageGenTool {
    /// Every picture travels with the tool's own result and the report naming them has to
    /// reach the assistant: the report is CONTENT, so the pictures are appended after it.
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

    /// The call's answer: the report of each generation, or the failure naming every position.
    fn answer(&self, outcomes: &[Produced]) -> anyhow::Result<String> {
        if !outcomes
            .iter()
            .any(|outcome| matches!(outcome, Produced::Picture(_)))
        {
            anyhow::bail!("{}", Self::failure(outcomes));
        }
        Ok(self.report(outcomes))
    }

    /// The report the assistant reads: one line per generation, in position order — a produced
    /// picture's marker with the walk's note, or why it produced nothing. Each line is cut to its
    /// share of what a tool result may return, so ten lines never lose a middle generation.
    fn report(&self, outcomes: &[Produced]) -> String {
        let line_bytes = line_bytes(outcomes.len(), 0, WALK_MESSAGE_BYTES);
        outcomes
            .iter()
            .enumerate()
            .map(|(index, outcome)| {
                crate::util::cut_bytes(&self.line(index + 1, outcome), line_bytes)
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// The whole-call failure, naming each position with its own reason.
    /// A lone generation has the room to itself and keeps the full single-picture wording;
    /// siblings share the room and say only what their walk ended with.
    fn failure(outcomes: &[Produced]) -> String {
        if let [Produced::Failed { short, full }] = outcomes {
            let wording = full.as_deref().unwrap_or(short);
            return crate::util::cut_bytes(
                &format!("1. {wording}"),
                line_bytes(1, 0, WALK_MESSAGE_BYTES),
            );
        }
        let header = "Image generation failed: no picture was produced.";
        let line_bytes = line_bytes(outcomes.len(), header.len(), WALK_MESSAGE_BYTES);
        let mut out = String::from(header);
        for (index, outcome) in outcomes.iter().enumerate() {
            if let Produced::Failed { short, .. } = outcome {
                out.push('\n');
                out.push_str(&crate::util::cut_bytes(
                    &format!("{}. {short}", index + 1).replace('\n', " "),
                    line_bytes,
                ));
            }
        }
        out
    }

    /// One generation's report line, by position — always exactly one line. The picture's own size
    /// comes before the walk's note so a cut line never loses it.
    fn line(&self, position: usize, outcome: &Produced) -> String {
        let line = match outcome {
            Produced::Picture(generated) => {
                let picture = self.picture_text(generated);
                match &generated.note {
                    Some(note) => format!("{position}. {picture} {note}"),
                    None => format!("{position}. {picture}"),
                }
            }
            Produced::Failed { short, .. } => format!("{position}. failed — {short}"),
        };
        line.replace('\n', " ")
    }

    /// The pictures as native-image payloads, in position order.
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

    /// The answer a lone generation's call has always given, which the command line reads: the
    /// marker with the note, or that generation's own failure wording, never a position prefix.
    fn lone_answer(&self, outcomes: &[Produced]) -> anyhow::Result<String> {
        match outcomes {
            [Produced::Picture(generated)] => Ok(self.result_text(generated)),
            [Produced::Failed { short, full }] => {
                anyhow::bail!("{}", full.as_deref().unwrap_or(short))
            }
            _ => self.answer(outcomes),
        }
    }

    /// The tool result text for one picture: the delivery marker with the picture's own size, then
    /// the note naming the model when it was not the account's own.
    fn result_text(&self, generated: &Generated) -> String {
        let picture = self.picture_text(generated);
        match &generated.note {
            Some(note) => format!("{picture}\n{note}"),
            None => picture,
        }
    }

    /// A produced picture's marker and its own pixel size — the size of the file the user
    /// receives. Stated in the result itself because the command line reads only the result and
    /// never sees the attachment annotation.
    fn picture_text(&self, generated: &Generated) -> String {
        let marker = self.format_media_result(&generated.path);
        match generated.size {
            Some((width, height)) => format!("{marker} ({width}x{height})"),
            None => marker,
        }
    }
}

impl ImageGenTool {
    /// Run one whole call: every generation prepared first — the call fails before a picture is
    /// requested when one is unusable — then dispatched together, so the batch is bounded by its
    /// slowest generation.
    async fn batch(
        &self,
        ws: &Workspace,
        args: &serde_json::Value,
        sender: &dyn ImageSender,
    ) -> anyhow::Result<Vec<Produced>> {
        let prompt = super::get_str(args, "prompt")?;
        let entries = generations_arg(args)?;
        let user_name = crate::agent::tool_user_name();
        let own_model = crate::users::resolve_image_gen_model(&user_name).await;
        // The other models the account could have picked: the list exactly as configured — a
        // default the picker never showed was never offered to the account, so it is not a
        // candidate (see [`plan_walk`]).
        let picker = crate::config::CONFIG.image_gen_models_raw();
        // The command line builds a batch of one and reads the single-picture wording, so its
        // refusals name no position.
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
            match self.prepare(ws, entry, &own_model, &picker).await {
                Ok(generation) => prepared.push(generation),
                Err(e) if positioned => {
                    return Err(anyhow::anyhow!("generation {position}: {e}"));
                }
                Err(e) => return Err(e),
            }
        }

        // Image generation always targets OpenRouter — a custom chat endpoint never serves
        // image models. A missing key fails preparing the request, so nothing is walked.
        let api_base = crate::providers::ensure_base_url(crate::config::DEFAULT_PROVIDER_ENDPOINT);
        let images_url = format!("{api_base}/images");
        let auth = bearer_auth_header().ok_or_else(|| {
            anyhow::anyhow!("Image generation: provider API key is not configured")
        })?;
        let call = Call {
            prompt,
            own_model: &own_model,
            url: &images_url,
            auth: &auth,
            sender,
            // Only a lone generation's call reads the full walk wording.
            lone: prepared.len() == 1,
        };

        // A generation that panics mid-flight is that generation's own line, not the batch's
        // (see `tools::caught_round` and `tools::internal_fault`).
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

    /// Prepare one generation before anything is sent: references confined, walk planned,
    /// reference material checked and loaded — the single-picture checks, in the same order.
    async fn prepare(
        &self,
        ws: &Workspace,
        entry: &serde_json::Value,
        own_model: &str,
        picker: &[String],
    ) -> anyhow::Result<Prepared> {
        // A setting is a value or a refusal: a wrong-typed or empty one would be dropped and the
        // picture rendered with defaults, hiding the mistake behind a paid generation.
        let aspect_ratio_arg = super::get_opt_named_str(entry, "aspect_ratio")?;
        let size_arg = super::get_opt_named_str(entry, "size")?;
        let images: Vec<String> = super::get_str_array(entry, "images")?;

        // Confine every reference before any other filesystem or provider access: a refused path
        // is never stat'ed or read, and the plan below cannot precede the refusal.
        let mut reference_paths = Vec::with_capacity(images.len());
        for img_path in &images {
            reference_paths
                .push(super::resolve_local_media_path(img_path, ws, "reference image").await?);
        }

        let plan = plan_walk(own_model, reference_paths.len(), size_arg, picker).await?;

        // Combined-size pre-flight before loading any file: the per-image ceilings do not bound
        // the total, and a pathological request must be refused without reading it all in.
        if !reference_paths.is_empty() {
            crate::util::check_reference_total_input(&reference_paths).await?;
        }

        let mut references = Vec::with_capacity(reference_paths.len());
        for path in &reference_paths {
            references.push(
                crate::util::load_reference_image(path, super::MAX_REFERENCE_IMAGE_BYTES).await?,
            );
        }

        let aspect_ratio =
            request_aspect_ratio(aspect_ratio_arg, &reference_paths, plan.catalog_reached);
        Ok(Prepared {
            plan,
            aspect_ratio,
            size_arg: size_arg.map(String::from),
            references,
        })
    }
}

/// The call's generations, read and bounded before anything is spent: required, non-empty, and
/// never longer than [`MAX_GENERATIONS`].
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

/// The room one line of the tool's own text has — a walk's failure, a call's batch report: what a
/// tool result may return, less everything fixed around the lines and the newline each takes,
/// shared out over the lines. Counted in bytes, so a name cannot eat its neighbour's room.
fn line_bytes(lines: usize, fixed: usize, cap: usize) -> usize {
    let lines = lines.max(1);
    let share = WALK_MESSAGE_BYTES
        .saturating_sub(fixed)
        .saturating_sub(lines)
        / lines;
    share.min(cap)
}

/// A provider's own words before they enter the report: media markers broken — a marker the
/// provider wrote must not become a file this tool never produced, because a reply that copies it
/// would deliver that file.
fn provider_words(text: &str) -> String {
    if !has_media_marker(text, MediaMarkerKind::Image) {
        return text.to_string();
    }
    MEDIA_MARKER_RE
        .replace_all(text, |caps: &regex::Captures<'_>| {
            format!("[{}]", &caps["kind"])
        })
        .into_owned()
}

/// Run one prepared generation to its picture, or to why it produced nothing. A failure of any
/// step — walk, response, file — is this generation's own line; only shutdown is the call's.
async fn run_generation(
    ws: &Workspace,
    prepared: Prepared,
    call: &Call<'_>,
) -> Result<Produced, Aborted> {
    let Call {
        prompt,
        own_model,
        url,
        auth,
        sender,
        lone,
    } = *call;
    let Prepared {
        plan,
        aspect_ratio,
        size_arg,
        mut references,
    } = prepared;
    let mut walk = ImageWalk {
        request: RequestMaterial {
            prompt,
            aspect_ratio,
            size_arg: size_arg.as_deref(),
            references: &mut references,
        },
        own_model,
        url,
        auth,
        sender,
        trail: Vec::new(),
        stopped: None,
    };

    // The walk is raced against global shutdown so a long generation cannot block process teardown.
    let shutdown = crate::shutdown::shutdown_token();
    let walked = tokio::select! {
        () = shutdown.cancelled() => return Err(Aborted),
        walked = walk.run(plan.own_step, plan.candidates) => walked,
    };
    let served = match walked {
        Ok(served) => served,
        Err(WalkHalt::Aborted) => return Err(Aborted),
        Err(WalkHalt::Failed(reason)) => return Ok(Produced::failed(reason)),
    };
    let Walked::Served {
        model: served_by,
        response,
    } = served
    else {
        // Nothing served the request: the report gets what the walk ended with.
        return Ok(Produced::Failed {
            short: walk.short_failure(),
            full: lone.then(|| walk.failure_message()),
        });
    };

    let path = match save_response(ws, &response).await {
        Ok(path) => path,
        Err(e) => return Ok(Produced::failed(e.to_string())),
    };
    // The written file's own size — what the user receives, not what the provider claimed.
    let size = crate::util::local_raster_dimensions(&path).await;
    // The record the walk leaves behind: which model produced the picture, so a fallback stays
    // diagnosable afterwards.
    tracing::info!(
        model = %served_by,
        own_model = %own_model,
        "Image generation produced a picture"
    );
    Ok(Produced::Picture(Generated {
        path,
        size,
        note: walk.fallback_note(&served_by),
    }))
}

/// Turn one served response into the file the reply embeds. Every failure here is a
/// response-processing failure, and a billed one: never walked to another model, never retried.
async fn save_response(ws: &Workspace, response: &serde_json::Value) -> anyhow::Result<PathBuf> {
    let (b64_json, media_type) = match extract_response_image(response) {
        Ok(x) => x,
        Err(err) => anyhow::bail!("Image generation response error: {err}"),
    };
    let bytes = match STANDARD.decode(b64_json.as_bytes()) {
        Ok(bytes) => bytes,
        Err(e) => {
            // Malformed base64 — a billed response-processing failure, never walked on.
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

/// The request every model's body is built from: the prompt, the resolved aspect ratio, and the
/// references — already confined, loaded and compressed.
struct RequestMaterial<'a> {
    prompt: &'a str,
    /// The aspect ratio the request resolved to — the user's own argument on a fail-open
    /// attempt. Sent only to a model whose declarations carry the parameter.
    aspect_ratio: Option<String>,
    size_arg: Option<&'a str>,
    references: &'a mut [crate::util::ReferenceImage],
}

enum Step {
    /// Attempt it: the catalog declarations that shape its body — `None` only for the account's
    /// own fail-open attempt — and the size they accept.
    Attempt {
        info: Option<ImageModelInfo>,
        size: Option<(&'static str, String)>,
    },
    Skip(String),
}

enum Visited {
    Skipped(String),
    /// Sent, and this is what came back. A failure that may have been produced and charged
    /// stops the walk, and the walk's stop reason says so.
    Attempted(Vec<AttemptFailure>),
}

enum Walked {
    Served {
        model: String,
        response: serde_json::Value,
    },
    /// Nothing served the request — every visited model's answer is in the walk's trail.
    Unserved,
}

#[derive(Debug)]
enum WalkHalt {
    /// The request itself cannot be sent, with the reason: no other model changes that.
    Failed(String),
    /// Global shutdown cut the walk.
    Aborted,
}

/// What the walk will do, decided before any reference is loaded: the account's own model's
/// step, the other models its picker offers, and whether the catalog was reached.
struct WalkPlan {
    own_step: Step,
    candidates: Vec<String>,
    catalog_reached: bool,
}

/// Decide the walk before any reference is loaded. `Err` refuses the request before anything is
/// sent: the provider's reference ceiling, or the own model refusing with nothing to walk to.
async fn plan_walk(
    own_model: &str,
    reference_count: usize,
    size_arg: Option<&str>,
    picker: &[String],
) -> anyhow::Result<WalkPlan> {
    // The provider's ceiling on how many references a request may carry is a property of the
    // REQUEST, not of any model, so it is refused before the catalog is consulted — and it is
    // the wording when both that ceiling and the own model's lower cap are exceeded.
    if reference_count > super::MAX_REFERENCE_IMAGES_PER_REQUEST {
        anyhow::bail!(
            "Image generation supports at most {} reference image(s), got {}. \
             Retry with fewer images.",
            super::MAX_REFERENCE_IMAGES_PER_REQUEST,
            reference_count,
        );
    }

    // Capability comes from the catalog: a membership miss forces one refresh, an outage
    // degrades to minimal user-provided parameters (fail-open), and a model confirmed absent
    // from a fresh catalog is the walk's first reason instead of the attempt's end.
    let capability = resolve_image_model(crate::config::DEFAULT_PROVIDER_ENDPOINT, own_model).await;
    // Without a reachable catalog no capability can be established, so nothing is walked.
    let catalog_reached = !matches!(capability, Ok(None));
    let own_step = own_step(own_model, capability, reference_count, size_arg);

    // The other models, in picker order, exactly as configured (`image_gen_models_raw`, never
    // the accessor that fills in a default): a default never offered is not a candidate.
    let candidates = if catalog_reached {
        fallback_candidates(own_model, picker)
    } else {
        Vec::new()
    };

    // With nothing else to walk to, a refusal ends the attempt before the request's material is
    // touched, so which of two faults is reported stays as it was.
    if candidates.is_empty()
        && let Step::Skip(reason) = &own_step
    {
        anyhow::bail!("{reason}");
    }
    Ok(WalkPlan {
        own_step,
        candidates,
        catalog_reached,
    })
}

/// The other image models the account could have picked: the picker list in order, with every
/// entry of the model already tried and repeats of any other left out, so each is visited once.
fn fallback_candidates(own_model: &str, picker_list: &[String]) -> Vec<String> {
    let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::from([own_model]);
    picker_list
        .iter()
        .filter(|model| seen.insert(model.as_str()))
        .cloned()
        .collect()
}

/// The account's own model's step, decided as that model was validated before the walk
/// existed: its capability verdict, then the reference cap and the size it accepts. A refusal
/// becomes the walk's first reason instead of the attempt's end.
fn own_step(
    model: &str,
    capability: anyhow::Result<Option<ImageModelInfo>>,
    references: usize,
    size_arg: Option<&str>,
) -> Step {
    let info = match capability {
        Ok(info) => info,
        Err(e) => return Step::Skip(e.to_string()),
    };
    match info {
        // Catalog unreachable: fail-open — no capability is known, nothing is checked, and the
        // requested size is dropped before [`resolve_size`] is consulted.
        None => {
            if let Some(size) = size_arg {
                tracing::debug!(size, "Image generation: size dropped — catalog unavailable");
            }
            Step::Attempt {
                info: None,
                size: None,
            }
        }
        Some(info) => match eligibility(model, &info, references, size_arg, RefusalVoice::OwnModel)
        {
            Err(reason) => Step::Skip(reason),
            Ok(size) => Step::Attempt {
                info: Some(info),
                size,
            },
        },
    }
}

/// Whom a pre-send refusal speaks to. The account's own model's attempt refuses the user, who
/// can put another model in that pick. The walk's line about a model it merely passed over
/// states the fact alone: the account never picked it, so the advice does not apply.
#[derive(Clone, Copy)]
enum RefusalVoice {
    OwnModel,
    Candidate,
}

/// The reference cap and size checks one model's declarations decide: `Ok` with the size they
/// accept when it can serve the request, `Err` with the reason when it cannot. Only reached for
/// a model whose declarations are known (see [`own_step`]).
fn eligibility(
    model: &str,
    info: &ImageModelInfo,
    references: usize,
    size_arg: Option<&str>,
    voice: RefusalVoice,
) -> Result<Option<(&'static str, String)>, String> {
    if references > 0 {
        validate_reference_count(model, info, references, voice)?;
    }
    resolve_size(model, size_arg, info, voice).map_err(|e| e.to_string())
}

/// The aspect ratio the request carries to every model: the value it resolved to when the
/// catalog was reached (auto-detected from the references unless the user named one), and the
/// user's own argument alone on a fail-open attempt.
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

/// The room everything around the tool's own text takes: the wrapper `Agent::execute_tool`
/// raises a fault with, and the failure envelope [`crate::tools::tool_failure_envelope_bytes`]
/// accounts for — derived from those pieces so neither wrapper can drift from this budget.
const WALK_ENVELOPE_BYTES: usize =
    crate::tools::tool_failure_envelope_bytes(ImageGenTool::NAME.len());

/// The room the tool's own text has: what a tool result is truncated to, less everything wrapped
/// around that text.
const WALK_MESSAGE_BYTES: usize = crate::util::TOOL_OUTPUT_BUDGET_BYTES - WALK_ENVELOPE_BYTES;

/// The most room one visited model's line takes, and the most the fallback note gets.
const WALK_ENTRY_MAX_BYTES: usize = 300;

/// The prefix the failure text gives the reason a walk stopped before exhausting its list.
const WALK_STOPPED_PREFIX: &str = "The walk stopped there: ";

/// A generation cut short by process shutdown, on the outer race and mid-walk alike.
const SHUTDOWN_ABORTED: &str = "Shutting down — image generation aborted";

/// A candidate whose capability cannot be judged: the catalog could not be reached.
const CATALOG_UNREACHABLE: &str =
    "the image-models catalog could not be reached, so the model's capability is unknown";

/// A candidate the catalog does not offer for image output — absent, or listed as text-only.
/// The walk says so in its own words: the resolver's message speaks to the account's pick.
const NOT_AN_IMAGE_MODEL: &str = "the image-models catalog does not offer it for image output";

/// The walk over the account's own image model and the others its picker offers: the own model
/// first, then each other once, in picker order, until one serves. Every visited model's answer
/// is kept, so a failure can name what each answered or why it was never sent to.
struct ImageWalk<'a> {
    request: RequestMaterial<'a>,
    own_model: &'a str,
    url: &'a str,
    auth: &'a str,
    /// The POST the walk makes — its only outward step, and the seam a test drives.
    sender: &'a dyn ImageSender,
    trail: Vec<(String, Visited)>,
    /// Why the walk stopped before exhausting the candidates, when it did.
    stopped: Option<String>,
}

impl ImageWalk<'_> {
    async fn run(&mut self, own_step: Step, candidates: Vec<String>) -> Result<Walked, WalkHalt> {
        let own_model = self.own_model;
        if let Some(walked) = self
            .visit(own_model, own_step, !candidates.is_empty())
            .await?
        {
            return Ok(walked);
        }

        for (index, model) in candidates.iter().enumerate() {
            // A visit that left its outcome unknown, or found the request unsendable, set the
            // reason: nothing after it may be tried.
            if self.stopped.is_some() {
                break;
            }
            let more_models = index + 1 < candidates.len();
            let Some(step) = self.candidate_step(model).await else {
                // The catalog's loss is stated on this model's own line; the stop line only
                // says the walk ended here.
                self.trail.push((
                    model.clone(),
                    Visited::Skipped(CATALOG_UNREACHABLE.to_string()),
                ));
                if more_models {
                    self.stopped = Some("the remaining models were not checked".to_string());
                }
                break;
            };
            if let Some(walked) = self.visit(model, step, more_models).await? {
                return Ok(walked);
            }
        }
        Ok(Walked::Unserved)
    }

    /// Prepare one candidate: its declarations checked against the request, so the step to visit
    /// it with is known before anything is sent. `None` when the catalog itself could not be
    /// reached — this model's capability is unknown, and so is every later candidate's.
    async fn candidate_step(&mut self, model: &str) -> Option<Step> {
        let info = match resolve_image_model(crate::config::DEFAULT_PROVIDER_ENDPOINT, model).await
        {
            Ok(Some(info)) => info,
            // The catalog does not list the model, or lists it as text-only: the walk goes on.
            Err(_) => return Some(Step::Skip(NOT_AN_IMAGE_MODEL.to_string())),
            Ok(None) => return None,
        };
        match eligibility(
            model,
            &info,
            self.request.references.len(),
            self.request.size_arg,
            RefusalVoice::Candidate,
        ) {
            Ok(size) => Some(Step::Attempt {
                info: Some(info),
                size,
            }),
            Err(reason) => Some(Step::Skip(reason)),
        }
    }

    /// Visit one model: skip it when it can never be sent the request, otherwise attempt it and
    /// read what came back. `more_models` is whether any model is left after this one, so a stop
    /// is explained only when something was actually left untried.
    async fn visit(
        &mut self,
        model: &str,
        step: Step,
        more_models: bool,
    ) -> Result<Option<Walked>, WalkHalt> {
        let (info, size) = match step {
            Step::Skip(reason) => {
                tracing::debug!(model, %reason, "Image generation: model cannot serve the request");
                self.trail
                    .push((model.to_string(), Visited::Skipped(reason)));
                return Ok(None);
            }
            Step::Attempt { info, size } => (info, size),
        };
        // A body the client-side budget cannot fit is the REQUEST's own limit: no other model
        // changes it. On the own model nothing has been sent, so the attempt is refused; mid-walk
        // the walk stops there, naming the model the request could no longer be built for.
        let body = match self.body(model, info.as_ref(), size) {
            Ok(body) => body,
            Err(e) if model == self.own_model => return Err(WalkHalt::Failed(e.to_string())),
            Err(e) => {
                let reason = e.to_string();
                tracing::warn!(
                    model,
                    %reason,
                    "Image generation: request body too large — no other model is tried"
                );
                self.stopped = Some(format!("`{model}` was not sent to: {reason}"));
                return Ok(None);
            }
        };
        match generate_image_with_retries(self.url, &body, self.auth, self.sender).await {
            Ok(response) => Ok(Some(Walked::Served {
                model: model.to_string(),
                response,
            })),
            Err(AttemptOutcome::WalkOn(failures)) => {
                tracing::info!(
                    model,
                    reason = %describe_failure(&failures, self.has_references()),
                    "Image generation: model did not serve the request"
                );
                self.trail
                    .push((model.to_string(), Visited::Attempted(failures)));
                Ok(None)
            }
            Err(AttemptOutcome::Unknown(failures)) => {
                let reason = describe_failure(&failures, self.has_references());
                tracing::warn!(
                    model,
                    %reason,
                    "Image generation: outcome unknown — no other model is tried"
                );
                if more_models {
                    self.stopped = Some(format!(
                        "`{model}` may have completed and been billed — its outcome is unknown, \
                         so no other model was tried"
                    ));
                }
                self.trail
                    .push((model.to_string(), Visited::Attempted(failures)));
                Ok(None)
            }
            Err(AttemptOutcome::Aborted) => Err(WalkHalt::Aborted),
        }
    }

    /// Build one model's attempt request from its declarations and fit it to the aggregate body
    /// budget. `info` is `None` only for the own model's fail-open attempt, which sends only what
    /// the user provided, with no requested size.
    fn body(
        &mut self,
        model: &str,
        info: Option<&ImageModelInfo>,
        size: Option<(&'static str, String)>,
    ) -> anyhow::Result<serde_json::Value> {
        let mut body = build_request_body(
            model,
            self.request.prompt,
            self.request.aspect_ratio.as_deref(),
            size,
            self.request.references,
            info,
        );
        // The model's own provider pin travels with the call: media always targets OpenRouter, so
        // the chat endpoint cannot switch it off, and the walk's next model carries its own pin.
        if let Some(pin) = crate::providers::selection::media_pin(model)
            && let Some(block) = crate::providers::provider_routing_json(&pin)
        {
            body["provider"] = block;
        }
        // Per-image caps do not bound multi-reference totals, so compress further until the
        // serialized request fits the ~2 MB client-side body budget (not a documented OpenRouter
        // number). The references belong to the REQUEST, so the first fit releases their bytes.
        super::fit_request_body_budget(
            &mut body,
            self.request.references,
            super::MAX_REQUEST_BODY_BYTES,
        )?;
        Ok(body)
    }

    /// Whether the request carries reference images — the refusal hint may only appear when it
    /// does.
    fn has_references(&self) -> bool {
        !self.request.references.is_empty()
    }

    /// What the walk ended with, in one line: why it stopped before trying everything, or else
    /// the last visited model's answer. The full wording is [`Self::failure_message`].
    fn short_failure(&self) -> String {
        let text = if let Some(stopped) = &self.stopped {
            stopped.clone()
        } else {
            let cause = match self.trail.last() {
                Some((_, Visited::Skipped(reason))) => reason.clone(),
                Some((_, Visited::Attempted(failures))) => {
                    describe_failure(failures, self.has_references())
                }
                None => "no model was tried".to_string(),
            };
            // One line cannot carry every answer, so the count stands in for them.
            match self.trail.len() {
                models if models > 1 => {
                    format!("{models} image models tried, the last one: {cause}")
                }
                _ => cause,
            }
        };
        provider_words(&text)
    }

    /// The failure text: with nothing else to walk to, exactly what a lone attempt reported;
    /// otherwise what every visited model answered, what was skipped, and why the walk stopped.
    fn failure_message(&self) -> String {
        let [(_, visited)] = &self.trail[..] else {
            return self.walk_failure();
        };
        let message = match visited {
            Visited::Skipped(reason) => reason.clone(),
            Visited::Attempted(failures) => build_terminal_message(failures, self.has_references()),
        };
        // Stopped at the first model: the lone attempt's message stands, with the reason
        // nothing else was tried after it.
        match &self.stopped {
            Some(stopped) => format!("{message}\n{WALK_STOPPED_PREFIX}{stopped}"),
            None => message,
        }
    }

    /// The failure naming every model the walk visited, cut to the room the model receives.
    fn walk_failure(&self) -> String {
        let header = "Image generation failed: no configured image model served the request.";
        let stop = match &self.stopped {
            Some(stopped) => format!("\n{WALK_STOPPED_PREFIX}{stopped}"),
            None => String::new(),
        };
        let line_bytes = line_bytes(
            self.trail.len(),
            header.len() + stop.len(),
            WALK_ENTRY_MAX_BYTES,
        );

        let mut out = String::from(header);
        for (model, visited) in &self.trail {
            out.push_str(&crate::util::cut_bytes(
                &self.line(model, visited),
                line_bytes,
            ));
        }
        out.push_str(&stop);
        out
    }

    /// One visited model's line: the name, the label marking the account's own pick, and what it
    /// answered or why it was never sent to.
    fn line(&self, model: &str, visited: &Visited) -> String {
        let own = if model == self.own_model {
            " (the account's image model)"
        } else {
            ""
        };
        let described = match visited {
            Visited::Skipped(reason) => format!("not sent to — {reason}"),
            Visited::Attempted(failures) => describe_failure(failures, self.has_references()),
        };
        format!("\n- `{model}`{own}: {described}")
    }

    /// The note the assistant receives with a picture another model produced: which model made
    /// it, and what happened with the account's own model. `None` when that model produced it.
    fn fallback_note(&self, served_by: &str) -> Option<String> {
        if served_by == self.own_model {
            return None;
        }
        let (_, own_visited) = self.trail.first()?;
        let own_fate = match own_visited {
            Visited::Skipped(reason) => format!("was never sent to: {reason}"),
            Visited::Attempted(failures) => format!(
                "did not serve the request: {}",
                describe_failure(failures, self.has_references())
            ),
        };
        // The note carries the provider's own answer into the report, marker-free before it is cut,
        // so a marker in a provider's words never becomes a file (see `provider_words`).
        let fate = crate::util::cut_bytes(&provider_words(&own_fate), WALK_ENTRY_MAX_BYTES);
        let full_stop = if fate.ends_with(['.', '…']) {
            ""
        } else {
            "."
        };
        Some(format!(
            "`{served_by}` produced this picture — the account's image model `{}` {fate}{full_stop}",
            self.own_model,
        ))
    }
}

/// Default aspect ratio: supported by every model in the image-models catalog.
const DEFAULT_ASPECT_RATIO: &str = "9:16";

/// Total POST attempts (first attempt + 1 retry).
const IMAGE_GEN_MAX_ATTEMPTS: u32 = 2;

/// Retry only failures that surface within this window. Generations complete in 92–99 s, so a
/// failure inside it is a prompt transport/availability one, not a cut-off generation — which
/// all-or-nothing billing never charges. Never retry a near-full-timeout attempt: it may have
/// completed server-side with the response lost.
const IMAGE_GEN_QUICK_FAILURE_MS: u64 = 60_000;

/// Backoff before the retry when the response carries no Retry-After header.
const IMAGE_GEN_BACKOFF_MS: u64 = 5_000;

/// Classification of one attempt failure, captured at the HTTP boundary so the true cause
/// survives (a reqwest error's `Display` hides the source chain).
enum AttemptFailure {
    /// Client-side timeout. `connect` distinguishes a connection timeout (never reached the
    /// provider — safe to retry) from the full 10-minute request timeout (may have completed).
    Timeout { elapsed_ms: u64, connect: bool },
    /// Transport-level failure (connection refused/reset, no HTTP response).
    Transport { elapsed_ms: u64 },
    /// Non-2xx HTTP response (provider error).
    Http {
        status: u16,
        body: String,
        retry_after_ms: Option<u64>,
        elapsed_ms: u64,
    },
    /// 2xx response whose body could not be read — the generation may have
    /// completed and been billed server-side; never retried.
    BodyRead,
    /// 2xx body that did not parse as JSON.
    Parse { message: String },
}

impl AttemptFailure {
    /// Whether this failure may be retried: prompt, transient failures only. Body-read and parse
    /// failures never are (billable-ambiguous or non-transient).
    fn retryable(&self) -> bool {
        match self {
            Self::Timeout {
                elapsed_ms,
                connect,
            } => {
                // Only connect timeouts are safe to retry — the request never reached the
                // provider. The elapsed guard is defensive: the 10s connect cap keeps genuine
                // connect timeouts inside the quick-failure window.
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

    /// Whether another configured model may be offered the request after this failure: the cause
    /// is on the side of the chosen model or its provider, or the request never reached the
    /// provider. Every HTTP refusal qualifies whatever it says, since the product does not judge
    /// a refusal from its wording; a transport failure qualifies only inside the quick-failure
    /// window, where nothing can have been generated. A failure whose outcome is unknown — a wait
    /// that ran out, an unreadable answer — never does.
    fn walkable(&self) -> bool {
        match self {
            Self::Http { .. } => true,
            Self::Transport { elapsed_ms }
            | Self::Timeout {
                elapsed_ms,
                connect: true,
            } => *elapsed_ms < IMAGE_GEN_QUICK_FAILURE_MS,
            Self::Timeout { connect: false, .. } | Self::BodyRead | Self::Parse { .. } => false,
        }
    }
}

enum AttemptOutcome {
    /// Walk on: another configured model may still serve the request.
    WalkOn(Vec<AttemptFailure>),
    /// The outcome is unknown — the request may have been produced and charged, so
    /// nothing may re-issue it.
    Unknown(Vec<AttemptFailure>),
    /// Global shutdown raced the attempt.
    Aborted,
}

impl AttemptOutcome {
    /// Classify one model's terminal failure trail (its last failure decides).
    fn of(failures: Vec<AttemptFailure>) -> Self {
        if failures.last().is_some_and(AttemptFailure::walkable) {
            Self::WalkOn(failures)
        } else {
            Self::Unknown(failures)
        }
    }
}

/// One model's POST — the walk's only outward step, and the seam a test drives.
#[async_trait]
trait ImageSender: Send + Sync {
    async fn post(
        &self,
        url: &str,
        body: &serde_json::Value,
        auth: &str,
    ) -> Result<serde_json::Value, AttemptFailure>;

    /// The floor of the retry backoff, [`IMAGE_GEN_BACKOFF_MS`] for the production sender. A
    /// check's scripted sender shortens it: what it drives is the retry itself, not the pause.
    fn backoff_ms(&self) -> u64 {
        IMAGE_GEN_BACKOFF_MS
    }
}

/// The production sender: OpenRouter's dedicated Image API over the 10-minute client.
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

/// POST one model's request with bounded retries.
///
/// Retry policy: auto-retry ONLY prompt failures — transport errors and HTTP
/// 429/502/503/524/529 — with backoff (Retry-After when present, else 5 s) and at most one
/// retry per model. Every
/// retryable arm is additionally gated by `IMAGE_GEN_QUICK_FAILURE_MS`: a failure outside that
/// window means a long generation was in flight, possibly billed, never re-submitted. Never
/// retry: full-timeout hangs, a 4xx outside the retryable statuses (402 = insufficient credits),
/// body-read failures after a 2xx, or 200-with-error bodies.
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
                    return Err(AttemptOutcome::of(failures));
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

/// One image-generation POST attempt with the dedicated 10-minute client.
/// Returns the parsed 2xx body, or a classified failure.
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
                    // request timeout may have completed. `is_connect()` covers DNS and TCP.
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

/// Build the user-visible terminal error from the failure trail, stating the actual cause (timeout
/// vs HTTP status vs transport vs billable-ambiguous). `has_references` lets a refusal carry the
/// reference-count hint only where it could apply.
fn build_terminal_message(failures: &[AttemptFailure], has_references: bool) -> String {
    let last = failures.last().expect("at least one failure");
    let cause = failure_cause(last, has_references);
    let attempts = failures.len();
    let prefix = if attempts > 1 {
        format!("Image generation failed after {attempts} attempt(s): ")
    } else if matches!(last, AttemptFailure::Parse { .. }) {
        // A single-attempt parse failure keeps its fully-formed message
        // without an extra "Image generation failed: " prefix.
        String::new()
    } else {
        "Image generation failed: ".to_string()
    };
    format!("{prefix}{cause}")
}

/// One model's answer as the walk's failure names it: the cause of its terminal
/// attempt, with the attempt count when its own single retry ran.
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

/// The cause of one attempt failure — the provider's own explanation where it gave
/// one, never an invented one.
fn failure_cause(last: &AttemptFailure, has_references: bool) -> String {
    match last {
        // Parse failures already carry a fully-formed message (error context
        // plus a raw-body preview) — used verbatim.
        AttemptFailure::Parse { message } => message.clone(),
        AttemptFailure::Timeout {
            elapsed_ms,
            connect,
        } => {
            let secs = elapsed_ms / 1000;
            // Only two combinations are reachable: a connect timeout fires inside the 10s cap, a
            // request timeout at the full cap.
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

/// Map an HTTP status to the typed provider error description, including the provider's embedded
/// error message when the body is parseable JSON.
///
/// The detail comes from a conservative cascade over the envelope fields providers actually use
/// (`error.message`, then `metadata.raw`, `provider_error_code`, `code`, `type` — see
/// [`crate::util::extract_provider_error_detail`]). The refusal's cause is never invented: an HTTP
/// 400 is reported as a refusal, with the provider's own explanation as the verdict. When the
/// request carried input images (`has_references`), the message adds a conditional hint that the
/// provider may accept fewer references than the catalog declares.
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

/// Build the dedicated Image API request body from tool args and (when available) the model's
/// declared capabilities. `info` is `Some` exactly when the catalog is available and the model
/// passed the capability check; `None` is the fail-open shape, with only user-provided parameters
/// that need no capability check and the size already dropped (see [`own_step`]).
///
/// `size` is the pre-validated [`resolve_size`] result. Reference-count validation is the
/// caller's ([`eligibility`]); this builder trusts the count.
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
            // "auto" is only valid where the model declares it; otherwise
            // fall back to the safe default.
            let ratio = if ratio == "auto" && !info.enum_contains("aspect_ratio", "auto") {
                DEFAULT_ASPECT_RATIO
            } else {
                ratio
            };
            body["aspect_ratio"] = json!(ratio);
        }

        if !references.is_empty() {
            body[super::INPUT_REFERENCES_KEY] = super::reference_json(references);
        }
    } else {
        // Fail-open: only what the user explicitly provided. A requested size never gets here —
        // with no catalog data, guessing the size parameter is not an option.
        if let Some(ratio) = aspect_ratio {
            body["aspect_ratio"] = json!(ratio);
        }
        if !references.is_empty() {
            body[super::INPUT_REFERENCES_KEY] = super::reference_json(references);
        }
    }

    // The size is pre-validated by `resolve_size`, so apply it unconditionally.
    if let Some((key, value)) = size {
        body[key] = json!(value);
    }

    body
}

/// Validate the reference count against the catalog's `input_references` range, clamped to the
/// provider's documented ceiling. Runs in [`eligibility`] before any model's body is built, and is
/// worded for `voice`, exactly as [`unsupported_size`] is.
fn validate_reference_count(
    model: &str,
    info: &ImageModelInfo,
    count: usize,
    voice: RefusalVoice,
) -> Result<(), String> {
    let Some(max) = info
        .range_max("input_references")
        .map(super::effective_reference_max)
    else {
        // The model declares no reference input at all.
        return Err(match voice {
            RefusalVoice::OwnModel => format!(
                "Model `{model}` does not support reference images. \
                 Retry without this generation's reference images."
            ),
            RefusalVoice::Candidate => "does not support reference images".to_string(),
        });
    };
    #[expect(clippy::cast_possible_wrap)]
    if count as i64 <= max {
        return Ok(());
    }
    Err(match voice {
        RefusalVoice::OwnModel => format!(
            "Model `{model}` supports at most {max} reference image(s), got {count}. \
             Retry with fewer images.",
        ),
        RefusalVoice::Candidate => {
            format!("supports at most {max} reference image(s), got {count}")
        }
    })
}

/// Resolve the requested `size` against the model's declared capabilities, returning the
/// request-body key and the normalised value the request must carry.
///
/// The model — not MahBot — decides which sizes exist, so a value it cannot express is refused
/// with the values it does support (or an explicit "no adjustable size") instead of being dropped
/// silently or bounced back as an opaque provider error. A tier (`2K`) is case-insensitive and
/// goes through `resolution` when the model declares it, `size` otherwise; pixels (`1024x1024`)
/// always go through `size`.
fn resolve_size(
    model: &str,
    size: Option<&str>,
    info: &ImageModelInfo,
    voice: RefusalVoice,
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
        return Err(unsupported_size(model, size, info, voice));
    }
    // A declared enum is the model's own list of what it takes; another
    // constraint shape declares the parameter without enumerating values.
    if let Some(values) = info.enum_values(key)
        && !values.iter().any(|v| v.eq_ignore_ascii_case(&value))
    {
        return Err(unsupported_size(model, size, info, voice));
    }

    Ok(Some((key, value)))
}

/// The refusal for a size the model cannot express: the values it accepts, or — with no size
/// parameter declared — a statement that it has no adjustable size, in the voice of `voice`.
fn unsupported_size(
    model: &str,
    size: &str,
    info: &ImageModelInfo,
    voice: RefusalVoice,
) -> anyhow::Error {
    let supported: Vec<&str> = ["resolution", "size"]
        .iter()
        .filter_map(|param| info.enum_values(param))
        .flatten()
        .map(String::as_str)
        .collect();
    // A candidate's line names the model already, so the fact alone is what it adds.
    match (voice, supported.is_empty()) {
        (RefusalVoice::OwnModel, true) => anyhow::anyhow!(
            "usage: model `{model}` has no adjustable image size — \
             hint: omit this generation's size"
        ),
        (RefusalVoice::OwnModel, false) => anyhow::anyhow!(
            "usage: model `{model}` does not support size `{size}` — \
             hint: pass a size it supports: {}",
            supported.join(", ")
        ),
        (RefusalVoice::Candidate, true) => anyhow::anyhow!("has no adjustable image size"),
        (RefusalVoice::Candidate, false) => anyhow::anyhow!(
            "does not support size `{size}` — \
             it accepts: {}",
            supported.join(", ")
        ),
    }
}

/// All canonical aspect ratios supported by OpenRouter, mapped to their float
/// value (width / height). Used to find the closest match when auto-detecting
/// from a reference image.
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

/// Resolve the effective aspect ratio: the user's value, the closest canonical ratio detected
/// from the first reference image, or [`DEFAULT_ASPECT_RATIO`].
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

/// Detect the closest canonical aspect ratio from an image file, reading only the header (no full
/// decode). `None` if the file cannot be read, is an unsupported format (only PNG/JPEG/WebP are
/// compiled in), or has zero dimensions.
fn detect_aspect_ratio_from_image(path: &Path) -> Option<&'static str> {
    let (width, height) = image::image_dimensions(path).ok()?;
    find_closest_aspect_ratio(width, height)
}

/// Find the closest canonical aspect ratio for the given dimensions; `None` if either is zero.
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

/// Why a 2xx image response could not be turned into an image. Both cases
/// mean the attempt completed and was billed server-side — never retried.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ExtractImageError {
    /// The body carries a provider `error` object (a billed 200-with-error).
    Provider { err_type: String, message: String },
    /// The body has no usable `data[].b64_json` payload.
    NoImageData,
}

impl std::fmt::Display for ExtractImageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Provider { err_type, message } => write!(f, "{err_type}: {message}"),
            Self::NoImageData => {
                write!(f, "response did not contain image data (data[].b64_json)")
            }
        }
    }
}

/// Extract the first non-empty `data[].b64_json` payload and its optional `media_type`: raw base64
/// (not a data URI), with `media_type` possibly absent (PNG default). `Err` when the body carries a
/// provider `error` object — a billed 200-with-error — or lacks image data; the variant picks
/// the telemetry class.
fn extract_response_image(
    body: &serde_json::Value,
) -> Result<(String, Option<String>), ExtractImageError> {
    if let Some(err) = body.get("error") {
        let err_type = err
            .get("type")
            .and_then(|v| v.as_str())
            .unwrap_or("provider error");
        let message = err
            .get("message")
            .and_then(|v| v.as_str())
            .unwrap_or("no details");
        return Err(ExtractImageError::Provider {
            err_type: err_type.to_string(),
            message: message.to_string(),
        });
    }
    let Some(data) = body.get("data").and_then(|v| v.as_array()) else {
        return Err(ExtractImageError::NoImageData);
    };
    for entry in data {
        if let Some(b64) = entry.get("b64_json").and_then(|v| v.as_str())
            && !b64.is_empty()
        {
            let media_type = entry
                .get("media_type")
                .and_then(|v| v.as_str())
                .map(String::from);
            return Ok((b64.to_string(), media_type));
        }
    }
    Err(ExtractImageError::NoImageData)
}

/// Map a response media type to a file extension; PNG when absent or unknown.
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
    use crate::util::test::{ConfigFixture, assert_contains_not_contains};
    use std::collections::{HashMap, VecDeque};
    use std::sync::{Arc, Mutex};

    /// Fixture catalog: a hybrid model (resolution + reference caps), a recraft-like model (aspect
    /// ratio only, declares "auto"), an explicit-pixel `size` model, one declaring more references
    /// than the provider accepts, and a text-only model.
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

    /// One tiny 1×1 reference PNG on disk and the `ReferenceImage`s loaded from it.
    struct Refs {
        _dir: tempfile::TempDir,
        paths: Vec<PathBuf>,
        loaded: Vec<crate::util::ReferenceImage>,
    }

    impl Refs {
        fn none() -> Self {
            Self {
                _dir: tempfile::TempDir::new().unwrap(),
                paths: Vec::new(),
                loaded: Vec::new(),
            }
        }
    }

    /// Build `n` real validated reference images from one tiny PNG file.
    async fn refs(n: usize) -> Refs {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("ref.png");
        std::fs::write(&path, crate::util::test::noisy_png(1, 1)).unwrap();
        let mut loaded = Vec::with_capacity(n);
        for _ in 0..n {
            loaded.push(
                crate::util::load_reference_image(&path, super::super::MAX_REFERENCE_IMAGE_BYTES)
                    .await
                    .unwrap(),
            );
        }
        Refs {
            _dir: dir,
            paths: vec![path; n],
            loaded,
        }
    }

    /// Every model's body carries its own provider pin, and the chat endpoint cannot switch it
    /// off: media always targets OpenRouter, so the pin is sent even when chat runs elsewhere.
    #[tokio::test]
    #[serial_test::serial(active_models, config_persist)]
    async fn a_models_body_carries_its_provider_pin() {
        let _config = ConfigFixture::snapshot();
        let _ = crate::config::CONFIG
            .set_string_field("provider_endpoint", "http://127.0.0.1:11434/v1");
        let scripted = Scripted::new();
        let mut walk = ImageWalk {
            request: RequestMaterial {
                prompt: "a cat",
                aspect_ratio: None,
                size_arg: None,
                references: &mut [],
            },
            own_model: crate::config::DEFAULT_IMAGE_GEN_MODEL,
            url: "https://example.invalid/images",
            auth: "Bearer test",
            sender: &scripted,
            trail: Vec::new(),
            stopped: None,
        };

        assert_eq!(
            walk.body(crate::config::DEFAULT_IMAGE_GEN_MODEL, None, None)
                .expect("a body")["provider"],
            json!({"order": ["google-vertex/global"], "allow_fallbacks": false}),
            "the hand-checked provider is sent, and fallbacks are off"
        );
        assert_eq!(
            walk.body("microsoft/mai-image-2.7", None, None)
                .expect("a body")["provider"]["order"],
            json!(["azure"]),
            "each walk step carries its own model's pin"
        );

        // The coded pin is a default, exactly like the chat model's list: a stored per-model order
        // for this model wins.
        let mut overridden = crate::config::CONFIG.snapshot();
        overridden.model_routings = vec![crate::config::ModelRouting {
            model: crate::config::DEFAULT_IMAGE_GEN_MODEL.to_string(),
            provider_order: Some("custom/host".to_string()),
        }];
        crate::config::CONFIG.swap(overridden);
        assert_eq!(
            walk.body(crate::config::DEFAULT_IMAGE_GEN_MODEL, None, None)
                .expect("a body")["provider"]["order"],
            json!(["custom/host"]),
            "a stored order for the model overrides the coded pin"
        );

        assert!(
            walk.body("vendor/unpinned", None, None)
                .expect("a body")
                .get("provider")
                .is_none(),
            "a model with no list keeps the router's own choice"
        );
    }

    /// Scripted answers per model: the walk is driven by exactly the answers the
    /// product would receive, never by a provider.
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

        /// The models POSTed to, in POST order.
        fn models_sent(&self) -> Vec<String> {
            self.sent
                .lock()
                .unwrap_poison()
                .iter()
                .map(|(model, _)| model.clone())
                .collect()
        }

        /// Every POST's body, in POST order.
        fn bodies(&self) -> Vec<serde_json::Value> {
            self.sent
                .lock()
                .unwrap_poison()
                .iter()
                .map(|(_, body)| body.clone())
                .collect()
        }

        /// The body of the last POST made to `model`.
        fn body_for(&self, model: &str) -> serde_json::Value {
            self.sent
                .lock()
                .unwrap_poison()
                .iter()
                .rev()
                .find(|(sent_to, _)| sent_to.as_str() == model)
                .map_or_else(
                    || panic!("no POST was made to `{model}`"),
                    |(_, body)| body.clone(),
                )
        }
    }

    /// An HTTP refusal that came back in 1 s.
    fn http(status: u16, body: &str) -> AttemptFailure {
        AttemptFailure::Http {
            status,
            body: body.to_string(),
            retry_after_ms: None,
            elapsed_ms: 1_000,
        }
    }

    /// A 2xx body carrying one base64 picture.
    fn served(b64: &str) -> serde_json::Value {
        json!({"data": [{"b64_json": b64}]})
    }

    /// A picker list from bare model names.
    fn picker(models: &[&str]) -> Vec<String> {
        models.iter().map(|model| (*model).to_string()).collect()
    }

    /// What the model actually receives for a failure: the wrapper the caller raises
    /// the fault text with, then the failure envelope — with a long multi-byte request
    /// preview in it — as `Agent::execute_tool`'s error arm composes them.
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

    /// Seed the process-global catalog with the fixture, arming the membership-miss refresh
    /// cooldown on the way.
    ///
    /// Resolving a model the snapshot does not list forces one refresh; with no provider key that
    /// refresh fails and records a negative cache entry, wiping the snapshot. Priming the cooldown
    /// once makes every later membership miss re-check the seeded snapshot, as production does.
    async fn seed_fixture_catalog() {
        seed_fixture();
        let _ = resolve_image_model(crate::config::DEFAULT_PROVIDER_ENDPOINT, "probe/absent").await;
        seed_fixture();
    }

    /// The plan `generate` builds for these fixtures.
    async fn plan_for(
        own: &str,
        refs: &Refs,
        size_arg: Option<&str>,
        candidates: &[&str],
    ) -> WalkPlan {
        plan_walk(own, refs.loaded.len(), size_arg, &picker(candidates))
            .await
            .expect("the plan walks")
    }

    /// Run the walk `generate` would run for these fixtures.
    async fn planned_report(
        own: &str,
        size_arg: Option<&str>,
        candidates: &[&str],
        refs: Refs,
        scripted: &Scripted,
    ) -> WalkReport {
        let plan = plan_for(own, &refs, size_arg, candidates).await;
        walk_report(own, plan, size_arg, refs, scripted).await
    }

    /// One walk driven by scripted answers: its outcome and the models POSTed to.
    struct WalkReport {
        walked_is_served: Option<String>,
        failure: Option<String>,
        note: Option<String>,
        sent: Vec<String>,
    }

    /// Run one walk from an explicit plan — for the states [`plan_walk`] never returns
    /// (a catalog that goes unreachable mid-walk, and the walk-only skip the plan
    /// refuses outright).
    async fn walk_report(
        own: &str,
        plan: WalkPlan,
        size_arg: Option<&str>,
        refs: Refs,
        scripted: &Scripted,
    ) -> WalkReport {
        let WalkPlan {
            own_step,
            candidates,
            catalog_reached,
        } = plan;
        let Refs {
            _dir,
            paths,
            loaded,
        } = refs;
        let mut references = loaded;
        // What `generate` resolves for these fixtures — no fixture carries an aspect
        // ratio argument of its own, so it is the detection over the same references.
        let aspect_ratio = request_aspect_ratio(None, &paths, catalog_reached);
        let mut walk = ImageWalk {
            request: RequestMaterial {
                prompt: "a cat",
                aspect_ratio,
                size_arg,
                references: &mut references,
            },
            own_model: own,
            url: "https://example.invalid/images",
            auth: "Bearer test",
            sender: scripted,
            trail: Vec::new(),
            stopped: None,
        };
        let walked = walk
            .run(own_step, candidates)
            .await
            .expect("the walk completes");
        let (walked_is_served, failure, note) = match walked {
            Walked::Served { model, .. } => {
                let note = walk.fallback_note(&model);
                (Some(model), None, note)
            }
            Walked::Unserved => (None, Some(walk.failure_message()), None),
        };
        WalkReport {
            walked_is_served,
            failure,
            note,
            sent: scripted.models_sent(),
        }
    }

    /// The note and a failed generation's reason carry the provider's own words, and they enter
    /// a SUCCESSFUL tool result, which the agent scans for media markers and prints — so marker
    /// shapes are broken where they are built.
    #[tokio::test]
    #[serial_test::serial(active_models)]
    async fn the_fallback_note_breaks_the_providers_media_markers() {
        seed_fixture_catalog().await;
        let own = "qwen/qwen-image-3-pro";
        let fallback = "recraft/recraft-v4.1";
        let scripted = Scripted::new();
        scripted.answer(
            own,
            Err(http(
                400,
                r#"{"error":{"message":"rejected: api_key: sk-live-0123456789, see [IMAGE:/etc/passwd]"}}"#,
            )),
        );
        scripted.answer(fallback, Ok(served("aGVsbG8=")));

        let report = planned_report(own, None, &[fallback], Refs::none(), &scripted).await;

        let note = report.note.expect("a fallback carries the note");
        assert!(
            note.contains("rejected"),
            "the provider's words are kept: {note}"
        );
        assert!(
            !note.contains("[IMAGE:"),
            "a marker in the provider's answer never becomes a file handed to the user: {note}"
        );
    }

    /// One walk whose candidates are skipped before sending: the request, the
    /// candidates and the per-model refusal lines the failure must carry.
    struct CandidateSkipCase {
        name: &'static str,
        own: &'static str,
        size_arg: Option<&'static str>,
        refs: usize,
        candidates: &'static [&'static str],
        /// `(model, reason)` — the model's line must carry the reason.
        expected_lines: &'static [(&'static str, &'static str)],
        contains: &'static [&'static str],
        not_contains: &'static [&'static str],
    }

    #[tokio::test]
    #[serial_test::serial(active_models)]
    async fn walk_skips_candidates_that_cannot_serve_the_request() {
        let cases = [
            CandidateSkipCase {
                name: "missing model, text-only model and a capped reference count",
                own: "qwen/qwen-image-3-pro",
                size_arg: None,
                // Two references: `recraft` declares at most one.
                refs: 2,
                candidates: &["gone/model", "text-only/model", "recraft/recraft-v4.1"],
                expected_lines: &[
                    ("gone/model", NOT_AN_IMAGE_MODEL),
                    ("text-only/model", NOT_AN_IMAGE_MODEL),
                    (
                        "recraft/recraft-v4.1",
                        "supports at most 1 reference image(s), got 2",
                    ),
                ],
                contains: &[
                    "Image generation failed: no configured image model served the request.",
                    // A candidate the walk passed over is not the account's pick to
                    // change: the fact alone, no repeated model name, no remediation.
                    "`recraft/recraft-v4.1`: not sent to — \
                     supports at most 1 reference image(s), got 2",
                ],
                not_contains: &["Set an image-capable model"],
            },
            // A candidate whose declarations cannot express the requested size is
            // skipped with the declaration fact, in the walk's own voice: the
            // `usage:`/`hint:` framing speaks to the user's own pick, which a
            // passed-over model never was.
            CandidateSkipCase {
                name: "two candidates whose declarations cannot express the tier",
                own: "qwen/qwen-image-3-pro",
                // qwen expresses the 1K tier; recraft declares no size parameter at
                // all, and acme declares only explicit pixel values.
                size_arg: Some("1K"),
                refs: 0,
                candidates: &["recraft/recraft-v4.1", "acme/pixels"],
                expected_lines: &[
                    (
                        "recraft/recraft-v4.1",
                        "not sent to — has no adjustable image size",
                    ),
                    ("acme/pixels", "not sent to — does not support size `1K`"),
                ],
                contains: &["it accepts: 1024x1024, 2048x2048"],
                not_contains: &["usage:", "hint:"],
            },
        ];

        seed_fixture_catalog().await;
        for case in &cases {
            let scripted = Scripted::new();
            scripted.answer(
                case.own,
                Err(http(400, r#"{"error":{"message":"unsupported"}}"#)),
            );
            let report = planned_report(
                case.own,
                case.size_arg,
                case.candidates,
                refs(case.refs).await,
                &scripted,
            )
            .await;

            assert_eq!(report.walked_is_served, None, "[{}]", case.name);
            assert_eq!(
                report.sent,
                [case.own],
                "[{}] no candidate may be POSTed to",
                case.name
            );

            let failure = report.failure.expect("nothing served");
            for (model, reason) in case.expected_lines {
                let line = failure
                    .lines()
                    .find(|line| line.contains(model))
                    .unwrap_or_else(|| {
                        panic!("[{}] `{model}` is missing from: {failure}", case.name)
                    });
                assert!(
                    line.contains(reason),
                    "[{}] `{model}` says why it was skipped: {line}",
                    case.name
                );
            }
            assert_contains_not_contains(case.name, &failure, case.contains, case.not_contains);
            // The failure reaches the assistant whole, through the truncation a
            // tool result goes through.
            assert_eq!(
                crate::util::truncate_tool_output(&failure),
                failure,
                "[{}] failure must survive truncation whole",
                case.name
            );
        }
    }

    /// A failure whose outcome is unknown — a wait that ran out, an answer that could
    /// not be read — is never retried and never handed to another model, since the
    /// request may have been produced and billed.
    #[tokio::test]
    #[serial_test::serial(active_models)]
    async fn walk_never_reissues_an_unknown_outcome() {
        seed_fixture_catalog().await;
        let own = "qwen/qwen-image-3-pro";
        let fallback = "recraft/recraft-v4.1";

        for (failure, cause) in [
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
            scripted.answer(own, Err(failure));
            // Would have served — the walk must never reach it.
            scripted.answer(fallback, Ok(served("aGVsbG8=")));

            let report = planned_report(own, None, &[fallback], Refs::none(), &scripted).await;

            assert_eq!(report.walked_is_served, None);
            assert_eq!(report.sent, [own], "one POST: no retry, no walk");

            let failure = report.failure.expect("nothing served");
            assert!(
                failure.starts_with("Image generation failed:"),
                "the single-model formatter reports it: {failure}"
            );
            assert!(failure.contains(cause), "{failure}");
            assert!(
                failure.contains(own),
                "the model that ran out is named: {failure}"
            );
            assert!(
                failure.contains("outcome is unknown"),
                "the stop reason is stated: {failure}"
            );
            assert!(failure.contains("The walk stopped there:"), "{failure}");
        }
    }

    /// Each model is sent a body built from its own catalog declarations — the size
    /// under the key it declares, an aspect ratio only where it declares one, and a
    /// reference-carrying request never turned into a plain generation nor handed to
    /// a model that declares fewer.
    #[tokio::test]
    #[serial_test::serial(active_models)]
    async fn candidate_body_is_built_from_its_own_declarations() {
        seed_fixture_catalog().await;

        // A request carrying one reference and no size: the auto-detected aspect
        // ratio goes only to a model that declares the parameter (qwen does,
        // `huge/refs` does not), and the same reference reaches both.
        let own = "qwen/qwen-image-3-pro";
        let candidate = "huge/refs";
        let scripted = Scripted::new();
        scripted.answer(
            own,
            Err(http(400, r#"{"error":{"message":"unsupported"}}"#)),
        );
        scripted.answer(
            candidate,
            Err(http(400, r#"{"error":{"message":"unsupported"}}"#)),
        );
        let report = planned_report(own, None, &[candidate], refs(1).await, &scripted).await;

        assert_eq!(report.walked_is_served, None);
        assert_eq!(report.sent, [own, candidate]);
        let own_body = scripted.body_for(own);
        // The 1×1 fixture reference auto-detects as 1:1, which qwen declares.
        assert_eq!(own_body["aspect_ratio"], "1:1");
        let body = scripted.body_for(candidate);
        assert!(
            body.get("aspect_ratio").is_none(),
            "huge/refs declares no `aspect_ratio`: {body}"
        );
        assert!(
            body.get("resolution").is_none(),
            "huge/refs declares no `resolution`: {body}"
        );
        assert!(
            body.get("size").is_none(),
            "huge/refs declares no `size`: {body}"
        );
        assert_eq!(body["input_references"].as_array().unwrap().len(), 1);
        assert_eq!(
            body["input_references"], own_body["input_references"],
            "the request keeps carrying the same references"
        );

        // No references: a candidate that declares no aspect ratio gets none.
        let own = "qwen/qwen-image-3-pro";
        let candidate = "acme/pixels";
        let size_arg = Some("1024x1024");
        let scripted = Scripted::new();
        scripted.answer(
            candidate,
            Err(http(400, r#"{"error":{"message":"unsupported"}}"#)),
        );
        let report = planned_report(own, size_arg, &[candidate], Refs::none(), &scripted).await;

        assert_eq!(report.sent, [candidate]);
        let body = scripted.body_for(candidate);
        assert!(
            body.get("aspect_ratio").is_none(),
            "acme/pixels declares no aspect_ratio: {body}"
        );
        assert_eq!(body["size"], "1024x1024");
    }

    /// One generation's own settings — what the answer's position identifies.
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

    /// Everything the picture path reads from the config, restored however the test ends.
    fn batch_config(picker: &str) -> ConfigFixture {
        let guard = ConfigFixture::snapshot();
        let _ = crate::config::CONFIG.set_string_field("provider_key", "test-key");
        let _ = crate::config::CONFIG.set_string_field("image_gen_models", picker);
        guard
    }

    /// Run one call as `user`, whose own image model is `model` — where every walk starts.
    async fn as_account<T>(
        user: &str,
        model: &str,
        call: impl std::future::Future<Output = T>,
    ) -> T {
        crate::util::test::init_test_stores().await;
        crate::users::store()
            .set_image_gen_model(user, model)
            .await
            .expect("the account's own image model is set");
        crate::agent::CURRENT_TOOL_USER_NAME
            .scope(user.to_string(), call)
            .await
    }

    /// A workspace holding `count` reference pictures in its `uploads/` directory.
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

    /// An unusable generation refuses the whole call before a picture is requested, naming the
    /// position at fault.
    #[tokio::test]
    #[serial_test::serial(active_models, config_persist)]
    async fn a_call_is_refused_before_anything_is_spent() {
        crate::util::test::init_test_stores().await;
        seed_fixture_catalog().await;
        let _config = batch_config("");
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
            let err = as_account(
                "image_gen_batch_user",
                "qwen/qwen-image-3-pro",
                ImageGenTool.batch(&ws, &args, &scripted),
            )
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

    /// Only the prompt is shared: each body carries its own references, aspect ratio and size.
    #[tokio::test]
    #[serial_test::serial(active_models, config_persist)]
    async fn each_generation_carries_its_own_settings_and_the_prompt_is_shared() {
        crate::util::test::init_test_stores().await;
        seed_fixture_catalog().await;
        let _config = batch_config("");
        let (_dir, ws, refs) = uploads_ws(1);
        let own = "qwen/qwen-image-3-pro";
        let picture = STANDARD.encode(crate::util::test::noisy_png(4, 4));
        let scripted = Scripted::new();
        scripted.answer(own, Ok(served(&picture)));
        scripted.answer(own, Ok(served(&picture)));
        let args = batch_args(&[
            generation(&refs, Some("1:1"), Some("1K")),
            generation(&[], Some("16:9"), None),
        ]);

        let output = as_account(
            "image_gen_batch_user",
            own,
            ImageGenTool.output(&ws, &args, &scripted),
        )
        .await
        .expect("both generations produce a picture");

        // Both generations are dispatched together, so which request reaches the sender first is no
        // position: the bodies are read as a set.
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

    /// One generation failing costs its siblings nothing: every produced picture arrives, and the
    /// report names every position, the failed one with why it produced nothing.
    #[tokio::test]
    #[serial_test::serial(active_models, config_persist)]
    async fn a_failed_generation_never_costs_its_siblings() {
        crate::util::test::init_test_stores().await;
        seed_fixture_catalog().await;
        let _config = batch_config("");
        let (_dir, ws, _) = uploads_ws(0);
        let own = "qwen/qwen-image-3-pro";
        let picture = STANDARD.encode(crate::util::test::noisy_png(4, 4));
        let scripted = Scripted::new();
        scripted.answer(own, Ok(served(&picture)));
        scripted.answer(
            own,
            Err(http(400, r#"{"error":{"message":"unsupported"}}"#)),
        );
        scripted.answer(own, Ok(served(&picture)));

        let output = as_account(
            "image_gen_batch_user",
            own,
            ImageGenTool.output(
                &ws,
                &batch_args(&[
                    generation(&[], None, None),
                    generation(&[], None, None),
                    generation(&[], None, None),
                ]),
                &scripted,
            ),
        )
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
            "the report fits what a tool result may return: {}",
            output.text.len()
        );
    }

    /// The tightest room a call has: ten generations whose lines hold everything the answer owes,
    /// so nothing is lost to truncation — in the report or in the all-failed message.
    #[tokio::test]
    #[serial_test::serial(active_models, config_persist)]
    async fn ten_generations_fit_the_tool_result_budget() {
        crate::util::test::init_test_stores().await;
        seed_fixture_catalog().await;
        let own = "qwen/qwen-image-3-pro";
        let fallback = "recraft/recraft-v4.1";
        let _config = batch_config(fallback);
        let (_dir, ws, _) = uploads_ws(0);
        let picture = STANDARD.encode(crate::util::test::noisy_png(4, 4));
        let refusal = format!(r#"{{"error":{{"message":"{}"}}}}"#, "x".repeat(400));
        let ten: Vec<serde_json::Value> = (0..MAX_GENERATIONS)
            .map(|_| generation(&[], None, None))
            .collect();

        let scripted = Scripted::new();
        for _ in 0..MAX_GENERATIONS {
            scripted.answer(own, Err(http(400, &refusal)));
            scripted.answer(fallback, Ok(served(&picture)));
        }
        let output = as_account(
            "image_gen_budget_user",
            own,
            ImageGenTool.output(&ws, &batch_args(&ten), &scripted),
        )
        .await
        .expect("every generation is served by the fallback");
        assert_eq!(
            output.image_payloads.len(),
            MAX_GENERATIONS,
            "every picture is attached"
        );
        assert_eq!(
            crate::util::truncate_tool_output(&output.text),
            output.text,
            "the report survives the tool-result budget whole: {} bytes",
            output.text.len()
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
                "the picture's own size survives the cut, ahead of the note: {line}"
            );
        }

        let _empty = batch_config("");
        let failed = Scripted::new();
        for _ in 0..MAX_GENERATIONS {
            failed.answer(own, Err(http(400, &refusal)));
        }
        let err = as_account("image_gen_budget_user", own, async {
            let outcomes = ImageGenTool.batch(&ws, &batch_args(&ten), &failed).await?;
            ImageGenTool.answer(&outcomes)
        })
        .await
        .expect_err("nothing produced is a failed call");
        let delivered = delivered(&format!("{err:#}"));
        assert_eq!(
            crate::util::truncate_tool_output(&delivered),
            delivered,
            "the failure survives the tool-result budget whole: {} bytes",
            delivered.len()
        );
        for position in 1..=MAX_GENERATIONS {
            assert!(
                delivered.contains(&format!("\n{position}. ")),
                "position {position} is named: {delivered}"
            );
        }
    }

    /// The whole path: the own model is refused, another model the picker offers serves the
    /// picture, and the note naming it reaches the assistant — the account keeps its own choice.
    #[tokio::test]
    #[serial_test::serial(active_models, config_persist)]
    async fn fallback_reaches_the_assistant_through_the_real_batch_path() {
        crate::util::test::init_test_stores().await;
        seed_fixture_catalog().await;

        let own = "qwen/qwen-image-3-pro";
        let fallback = "recraft/recraft-v4.1";
        let user = "image_gen_fallback_user";
        crate::users::store()
            .set_image_gen_model(user, own)
            .await
            .expect("the account's own model is set");
        let _config = batch_config(fallback);

        let scripted = Scripted::new();
        scripted.answer(
            own,
            Err(http(400, r#"{"error":{"message":"unsupported"}}"#)),
        );
        scripted.answer(
            fallback,
            Ok(served(&STANDARD.encode(crate::util::test::noisy_png(4, 4)))),
        );

        let (_dir, ws, _) = uploads_ws(0);
        let output = as_account(
            user,
            own,
            ImageGenTool.output(&ws, &batch_args(&[generation(&[], None, None)]), &scripted),
        )
        .await
        .expect("a fallback-covered request is a success");

        assert_eq!(
            scripted.models_sent(),
            [own, fallback],
            "the account's own model first, then the model that served"
        );
        assert!(
            output.text.contains("[IMAGE:"),
            "the marker still reaches the caller: {}",
            output.text
        );
        assert!(
            output.text_is_content,
            "the report is content, not a claim the annotations replace"
        );
        assert!(
            output.text.contains(fallback) && output.text.contains(own),
            "the assistant is told which model produced the picture and what the account's own did: {}",
            output.text
        );
        assert!(
            output.text.contains("did not serve the request"),
            "and what happened with the account's own model: {}",
            output.text
        );
        assert_eq!(output.image_payloads.len(), 1);
        assert_eq!(
            crate::users::resolve_image_gen_model(user).await,
            own,
            "the account keeps its own stored model choice"
        );
    }
}
