//! The `hyperframes` tool: HTML compositions and footage in, ordinary media files out.
//!
//! HyperFrames seeks a paused HTML timeline in a headless Chrome frame by frame and encodes the
//! frames with FFmpeg — the product's own renderer, local, with no per-render cost. The same
//! package also validates compositions, prints timelines, transcribes and synthesizes speech,
//! measures and normalizes sound, and cuts subjects out of video and images.
//!
//! The rules: every input is read through the gate at the caller's [`PathAccess`], every output is
//! written through it; `-c` must stay inside the project folder the vendor finds by walking up to
//! `index.html` ([`project_of`] mirrors that); an output name is claimed by creating it; and the
//! render artifact decides — a playable file is the result whatever the exit status.
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use async_trait::async_trait;
use serde_json::json;

use super::path::PathAccess;
use crate::hyperframes::{
    BackgroundFacts, CheckReport, Finding, Format, Quality, RenderControls, RenderRequest,
    Rendered, TtsFacts,
};
use crate::{Tool, Workspace};

const ALL: [&str; 10] = [
    "instructions",
    "reference",
    "inspect",
    "render",
    "timeline",
    "transcribe",
    "tts",
    "audio",
    "normalize_audio",
    "remove_background",
];

const TOPICS: [&str; 3] = ["authoring", "rendering", "troubleshooting"];

/// The vendor's resolution presets. The composition's aspect ratio must match; any scale of that
/// aspect works, upscaling or downscaling.
const RESOLUTIONS: [&str; 15] = [
    "landscape",
    "portrait",
    "square",
    "landscape-4k",
    "portrait-4k",
    "square-4k",
    "landscape-1440p",
    "portrait-1440p",
    "square-1440p",
    "landscape-720p",
    "portrait-720p",
    "square-720p",
    "landscape-480p",
    "portrait-480p",
    "square-480p",
];

const PRORES_PROFILES: [&str; 5] = ["4444", "hq", "422", "lt", "proxy"];
const CHROMA_SUBSAMPLING: [&str; 2] = ["420", "444"];
const BACKGROUND_QUALITIES: [&str; 3] = ["fast", "balanced", "best"];
const TTS_LANGUAGES: [&str; 9] = [
    "en-us", "en-gb", "es", "fr-fr", "hi", "it", "pt-br", "ja", "zh",
];

const FPS_RULE: &str = "an integer 1-240 or an FFmpeg rational such as 30000/1001";
const WORKERS_RULE: &str = "`auto` or a positive integer";

/// Findings one `inspect` answer lists before it summarizes the rest.
const MAX_FINDINGS: usize = 12;

/// The tool; `access` is fixed when the role's toolset is built.
pub(crate) struct HyperframesTool {
    access: PathAccess,
}

impl HyperframesTool {
    const NAME: &'static str = "hyperframes";

    #[must_use]
    pub(crate) const fn new(access: PathAccess) -> Self {
        Self { access }
    }
}

/// One action's schema entry: the fields it takes and those it cannot do without.
#[expect(clippy::too_many_lines)] // the one place every action's arguments are stated
fn action_schema(action: &str) -> serde_json::Value {
    let composition = json!({
        "type": "string",
        "description": "The composition — an `.html` file, or a project folder holding `index.html`."
    });
    match action {
        "instructions" => super::action_entry_schema(
            "instructions",
            "The field guide for authoring and rendering.",
            &[],
            &json!({}),
        ),
        "reference" => super::action_entry_schema(
            "reference",
            "One deep reference document.",
            &["topic"],
            &json!({
                "topic": {
                    "type": "string",
                    "enum": TOPICS,
                    "description": "The reference document to return."
                }
            }),
        ),
        "inspect" => super::action_entry_schema(
            "inspect",
            "Run the full validation gate without rendering.",
            &["composition"],
            &json!({ "composition": composition }),
        ),
        "render" => super::action_entry_schema(
            "render",
            "Render one video file.",
            &["composition"],
            &json!({
                "composition": composition,
                "output": {
                    "type": "string",
                    "description": "The file to write; an existing file is never overwritten — the next free name is used. Default: a new file in `generated/`."
                },
                "format": {
                    "type": "string",
                    "enum": Format::ALL.iter().map(|format| format.spelling()).collect::<Vec<_>>(),
                    "description": "Default `mp4` (H.264/AAC; with `hdr`, H.265/HEVC). `webm` is VP9/Opus with alpha, `mov` is ProRes (`4444` keeps alpha; other profiles drop it), `gif` is a short silent loop."
                },
                "quality": {
                    "type": "string",
                    "enum": Quality::ALL.iter().map(|quality| quality.spelling()).collect::<Vec<_>>(),
                    "description": "Default `looks` (standard quality at CRF 16). `draft` encodes fast, `delivery` is the cleanest (`high` is the same); `standard` is the standard quality at its default CRF."
                },
                "fps": {
                    "type": "string",
                    "description": format!("Frames per second: {FPS_RULE}. Default: the composition's `data-fps`, else 30.")
                },
                "resolution": {
                    "type": "string",
                    "enum": RESOLUTIONS,
                    "description": "A resolution preset; must match the composition's aspect ratio (any scale works, upscaling or downscaling). Cannot be combined with `hdr`."
                },
                "video_bitrate": {
                    "type": "string",
                    "description": "Target video bitrate such as `10M`; mutually exclusive with `crf`."
                },
                "crf": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 63,
                    "description": "Encoder CRF override, 0-63; mutually exclusive with `video_bitrate`."
                },
                "keyframe_interval": {
                    "type": "number",
                    "description": "Positive number of seconds between keyframes."
                },
                "max_bitrate": {
                    "type": "string",
                    "description": "Peak video bitrate cap such as `8M`."
                },
                "buffer_size": {
                    "type": "string",
                    "description": "Buffer for `max_bitrate`, such as `16M`."
                },
                "prores_profile": {
                    "type": "string",
                    "enum": PRORES_PROFILES,
                    "description": "MOV ProRes profile; default `4444`."
                },
                "chroma_subsampling": {
                    "type": "string",
                    "enum": CHROMA_SUBSAMPLING,
                    "description": "MP4 chroma subsampling; default `420`. `444` is SDR MP4 only."
                },
                "page_motion_blur": {
                    "type": "boolean",
                    "description": "Set `false` to turn authored page motion blur off; omit to keep the composition's setting."
                },
                "workers": {
                    "type": "string",
                    "description": format!("Parallel render workers: {WORKERS_RULE}. Default `auto`, capped at 24.")
                },
                "hdr": {
                    "type": "boolean",
                    "description": "Request HDR output (H.265/HEVC MP4): a composition with no HDR media still renders SDR H.264, and the product's FFmpeg encodes 8-bit HEVC. Needs `format: \"mp4\"`; excludes `resolution`, `sdr` and `chroma_subsampling: \"444\"`."
                },
                "sdr": {
                    "type": "boolean",
                    "description": "Force SDR output. Excludes `hdr`."
                },
                "variables": {
                    "type": "object",
                    "description": "Render-time variables merged over the composition's defaults."
                }
            }),
        ),
        "timeline" => super::action_entry_schema(
            "timeline",
            "Print the project's tracks and clips.",
            &["composition"],
            &json!({ "composition": composition }),
        ),
        "transcribe" => super::action_entry_schema(
            "transcribe",
            "Transcribe speech from an audio or video file.",
            &["input"],
            &json!({
                "input": {
                    "type": "string",
                    "description": "An audio or video file, or an existing transcript (.json/.srt/.vtt)."
                },
                "language": {
                    "type": "string",
                    "description": "Language code such as `en` or `es`."
                }
            }),
        ),
        "tts" => super::action_entry_schema(
            "tts",
            "Generate speech audio from text (needs a system Python 3 with `kokoro-onnx` and `soundfile`).",
            &["text"],
            &json!({
                "text": {
                    "type": "string",
                    "description": "The text to speak."
                },
                "output": {
                    "type": "string",
                    "description": "The `.wav` file to write; an existing file is never overwritten. Default: a new file in `generated/`."
                },
                "voice": {
                    "type": "string",
                    "description": "Voice id; default `af_heart`."
                },
                "speed": {
                    "type": "number",
                    "description": "Speech speed 0.1-3.0; default 1.0."
                },
                "lang": {
                    "type": "string",
                    "enum": TTS_LANGUAGES,
                    "description": "Phonemizer language."
                }
            }),
        ),
        "audio" => super::action_entry_schema(
            "audio",
            "Measure kind, moments, onsets, loudness, silence and envelope in a file.",
            &["input"],
            &json!({
                "input": {
                    "type": "string",
                    "description": "An audio or video file to analyze."
                },
                "only": {
                    "type": "string",
                    "description": "Comma list of measurements; default kind,moments,onsets,loudness,silence,envelope."
                }
            }),
        ),
        "normalize_audio" => super::action_entry_schema(
            "normalize_audio",
            "Set one clip's loudness in a project.",
            &["composition", "target"],
            &json!({
                "composition": {
                    "type": "string",
                    "description": "A project folder holding `index.html`, or a composition file inside one."
                },
                "target": {
                    "type": "string",
                    "description": "The id of the audio or video element whose `data-volume` is set."
                },
                "reference": {
                    "type": "string",
                    "description": "Id of an element whose loudness is preserved; omit to use `lufs`."
                },
                "lufs": {
                    "type": "number",
                    "description": "Integrated loudness target in LUFS; default -16."
                },
                "write": {
                    "type": "boolean",
                    "description": "Persist the gain into index.html; default true."
                }
            }),
        ),
        "remove_background" => super::action_entry_schema(
            "remove_background",
            "Cut a subject out to a transparent video or image.",
            &["input"],
            &json!({
                "input": {
                    "type": "string",
                    "description": "A video (.mp4/.mov/.webm/.mkv) or image (.jpg/.png/.webp)."
                },
                "output": {
                    "type": "string",
                    "description": "The file to write: `.webm`, `.mov` or `.png`; an existing file is never overwritten. Default: a new file in `generated/`."
                },
                "quality": {
                    "type": "string",
                    "enum": BACKGROUND_QUALITIES,
                    "description": "WebM encoder quality; default `balanced`."
                }
            }),
        ),
        _ => unreachable!("every action has a schema"),
    }
}

#[async_trait]
impl Tool for HyperframesTool {
    fn name(&self) -> &'static str {
        Self::NAME
    }

    fn parameters_schema(&self) -> serde_json::Value {
        let mut schema = super::tool_params_schema(
            &json!({
                "action": {
                    "oneOf": ALL.iter().map(|action| action_schema(action)).collect::<Vec<_>>()
                }
            }),
            &["action"],
        );
        schema["additionalProperties"] = json!(false);
        schema
    }

    fn media_marker(&self) -> Option<&'static str> {
        Some("[VIDEO:")
    }

    fn preserve_full_output(&self) -> bool {
        // The instruction documents and a render's timeline must arrive whole.
        true
    }

    async fn execute(&self, ws: &Workspace, args: serde_json::Value) -> anyhow::Result<String> {
        Ok(self
            .answer(ws, args, super::TimelinePictures::TextOnly)
            .await?
            .text)
    }

    /// The render's pictures are attached: it is a video like any other.
    async fn execute_with_payloads(
        &self,
        ws: &Workspace,
        args: serde_json::Value,
    ) -> anyhow::Result<super::ToolOutput> {
        self.answer(ws, args, super::TimelinePictures::Attached)
            .await
    }
}

impl HyperframesTool {
    async fn answer(
        &self,
        ws: &Workspace,
        args: serde_json::Value,
        pictures: super::TimelinePictures,
    ) -> anyhow::Result<super::ToolOutput> {
        let args = super::flatten_action(&args)?;
        crate::tools::automations::refuse_unusable_arguments(
            self,
            &args,
            super::REFERENCE_ACTION_HINT,
        )?;
        let text = match super::get_str(&args, "action")? {
            "instructions" => crate::prompt::load_prompt("tool/hyperframes_instructions.md"),
            "reference" => Self::reference(&args)?,
            "inspect" => self.inspect(ws, &args).await?,
            "timeline" => self.timeline(ws, &args).await?,
            "transcribe" => self.transcribe(ws, &args).await?,
            "tts" => self.tts(ws, &args).await?,
            "audio" => self.audio(ws, &args).await?,
            "normalize_audio" => self.normalize_audio(ws, &args).await?,
            "remove_background" => self.remove_background(ws, &args).await?,
            "render" => return self.render(ws, &args, pictures).await,
            other => anyhow::bail!(
                "usage: unknown action {other:?} — hint: use one of {}",
                ALL.join(", ")
            ),
        };
        Ok(super::content_with_markers(text).await)
    }

    /// `reference` — one deep document, fetched only when the agent asks.
    fn reference(args: &serde_json::Value) -> anyhow::Result<String> {
        let topic = super::get_str(args, "topic")?;
        if !TOPICS.contains(&topic) {
            return Err(super::refuse_choice("topic", topic, &TOPICS));
        }
        Ok(crate::prompt::load_prompt(&format!(
            "tool/hyperframes_{topic}.md"
        )))
    }

    /// `inspect` — the vendor's full validation gate as findings the agent can act on.
    async fn inspect(&self, ws: &Workspace, args: &serde_json::Value) -> anyhow::Result<String> {
        let requested = super::get_str(args, "composition")?;
        let target = self.resolve_composition(ws, requested).await?;
        let resolved = self.project_target(ws, &target).await?;
        let copied =
            if resolved.real_project && !self.may_write_project_state(ws, &resolved.folder).await {
                Some(
                    crate::hyperframes::copy_project(&resolved.folder)
                        .await
                        .map_err(|reason| anyhow::anyhow!(reason))?,
                )
            } else {
                None
            };
        let folder = copied
            .as_ref()
            .map_or_else(|| resolved.folder.clone(), |tmp| tmp.path().to_path_buf());
        let result = crate::hyperframes::check(&folder).await;
        if resolved.real_project && copied.is_none() {
            keep_state_out_of_git(&folder);
        }
        let mut report = result.map_err(|reason| anyhow::anyhow!(reason))?;
        if let Some(original) = &resolved.original_file {
            relabel_findings(&mut report, original);
        }
        Ok(format_report(&report))
    }

    /// Whether `check` may write its state into the real project folder under this caller's access.
    async fn may_write_project_state(&self, ws: &Workspace, project: &Path) -> bool {
        let probe = project.join("index.html");
        let Some(requested) = probe.to_str() else {
            return false;
        };
        super::path::resolve_write_target(ws.as_path(), requested, false, self.access)
            .await
            .is_ok()
    }

    /// `timeline` — the project's tracks and clips as text.
    async fn timeline(&self, ws: &Workspace, args: &serde_json::Value) -> anyhow::Result<String> {
        let requested = super::get_str(args, "composition")?;
        let target = self.resolve_composition(ws, requested).await?;
        let resolved = self.project_target(ws, &target).await?;
        let text = crate::hyperframes::timeline(&resolved.folder)
            .await
            .map_err(|reason| anyhow::anyhow!(reason))?;
        Ok(crate::util::truncate_tool_output(&text))
    }

    /// `transcribe` — speech in a media file to a summary and transcript text.
    async fn transcribe(&self, ws: &Workspace, args: &serde_json::Value) -> anyhow::Result<String> {
        let input = self.resolve_input_file(ws, args, "input").await?;
        let language = super::get_opt_str_strict(args, "language")?;
        let text = crate::hyperframes::transcribe(&input, language)
            .await
            .map_err(|reason| anyhow::anyhow!(reason))?;
        Ok(crate::util::truncate_tool_output(&text))
    }

    /// `tts` — text to a speech audio file.
    async fn tts(&self, ws: &Workspace, args: &serde_json::Value) -> anyhow::Result<String> {
        let text = super::get_str(args, "text")?;
        let voice = super::get_opt_str_strict(args, "voice")?;
        let speed = opt_number(args, "speed")?;
        if let Some(speed) = speed
            && !(0.1..=3.0).contains(&speed)
        {
            anyhow::bail!("usage: `speed` must be between 0.1 and 3.0 — got {speed}");
        }
        let lang = super::get_opt_str_strict(args, "lang")?;
        if let Some(lang) = lang
            && !TTS_LANGUAGES.contains(&lang)
        {
            return Err(super::refuse_choice("lang", lang, &TTS_LANGUAGES));
        }
        let reserved = self
            .reserve_output(
                ws,
                args,
                OutputRule {
                    stem: "tts",
                    allowed: &["wav"],
                    default: "wav",
                    writer: "tts",
                    hint: "name a .wav file or omit output",
                },
            )
            .await?;
        let facts = crate::hyperframes::tts(text, &reserved.path, voice, speed, lang)
            .await
            .map_err(|reason| anyhow::anyhow!(reason))?;
        let output = reserved.keep();
        let size = tokio::fs::metadata(&output)
            .await
            .map_or(0, |meta| meta.len());
        Ok(tts_result(&output, &facts, size))
    }

    /// `audio` — measure onsets, loudness and silence in a file.
    async fn audio(&self, ws: &Workspace, args: &serde_json::Value) -> anyhow::Result<String> {
        let input = self.resolve_input_file(ws, args, "input").await?;
        let only = super::get_opt_str_strict(args, "only")?;
        let text = crate::hyperframes::audio_analysis(&input, only)
            .await
            .map_err(|reason| anyhow::anyhow!(reason))?;
        Ok(crate::util::truncate_tool_output(&text))
    }

    /// `normalize_audio` — set one clip's loudness inside a real project folder.
    async fn normalize_audio(
        &self,
        ws: &Workspace,
        args: &serde_json::Value,
    ) -> anyhow::Result<String> {
        let requested = super::get_str(args, "composition")?;
        let target = super::get_str(args, "target")?;
        let composition = self.resolve_composition(ws, requested).await?;
        let mut project = if composition.is_dir() {
            composition
        } else {
            let root = match self.access {
                PathAccess::Unrestricted => None,
                _ => Some(ws.as_path()),
            };
            let (project, _) =
                project_of(&composition, root, |dir| dir.join("index.html").is_file());
            anyhow::ensure!(
                project.join("index.html").is_file(),
                "usage: normalize_audio needs a project folder holding index.html — hint: pass \
                 the folder, or name a composition inside one"
            );
            project
        };
        let reference = super::get_opt_str_strict(args, "reference")?;
        let lufs = opt_number(args, "lufs")?;
        let write = super::get_opt_bool(args, "write")?.unwrap_or(true);
        if write {
            // Writing `index.html` goes through the write gate, exactly as an edit would.
            let index = project.join("index.html");
            let requested = index.to_str().ok_or_else(|| {
                anyhow::anyhow!("cannot write {}: the path is not UTF-8", index.display())
            })?;
            let resolved =
                super::path::resolve_write_target(ws.as_path(), requested, false, self.access)
                    .await?;
            project = resolved.parent().unwrap_or(&project).to_path_buf();
        }
        let text = crate::hyperframes::normalize_audio(&project, target, reference, lufs, write)
            .await
            .map_err(|reason| anyhow::anyhow!(reason))?;
        Ok(crate::util::truncate_tool_output(&text))
    }

    /// `remove_background` — cut a subject out into a transparent file.
    async fn remove_background(
        &self,
        ws: &Workspace,
        args: &serde_json::Value,
    ) -> anyhow::Result<String> {
        let input = self.resolve_input_file(ws, args, "input").await?;
        let quality = super::get_opt_str_strict(args, "quality")?;
        if let Some(quality) = quality
            && !BACKGROUND_QUALITIES.contains(&quality)
        {
            return Err(super::refuse_choice(
                "quality",
                quality,
                &BACKGROUND_QUALITIES,
            ));
        }
        let default_extension = background_extension_for_input(&input);
        let reserved = self
            .reserve_output(
                ws,
                args,
                OutputRule {
                    stem: "cutout",
                    allowed: &["webm", "mov", "png"],
                    default: default_extension,
                    writer: "remove_background",
                    hint: "name a .webm, .mov or .png file",
                },
            )
            .await?;
        let facts = crate::hyperframes::remove_background(&input, &reserved.path, quality)
            .await
            .map_err(|reason| anyhow::anyhow!(reason))?;
        let output = reserved.keep();
        let size = tokio::fs::metadata(&output)
            .await
            .map_or(0, |meta| meta.len());
        Ok(background_result(&output, &facts, size))
    }

    /// `render` — resolve both sides, hand the vendor one request, answer the file it wrote.
    async fn render(
        &self,
        ws: &Workspace,
        args: &serde_json::Value,
        pictures: super::TimelinePictures,
    ) -> anyhow::Result<super::ToolOutput> {
        let requested = super::get_str(args, "composition")?;
        let controls = render_controls(args)?;
        let target = self.resolve_composition(ws, requested).await?;
        let extension = controls.format.spelling();
        let writer = format!("format {extension}");
        let hint = format!("name a .{extension} file or change format");
        let reserved = self
            .reserve_output(
                ws,
                args,
                OutputRule {
                    stem: "rendered",
                    allowed: &[extension],
                    default: extension,
                    writer: &writer,
                    hint: &hint,
                },
            )
            .await?;
        let (project, composition) = if target.is_dir() {
            (target, None)
        } else {
            // The project follows the caller's access, not the workspace.
            let root = match self.access {
                PathAccess::Unrestricted => None,
                _ => Some(ws.as_path()),
            };
            project_of(&target, root, |dir| dir.join("index.html").is_file())
        };

        let copied = if self.may_write_project_state(ws, &project).await {
            None
        } else {
            Some(
                crate::hyperframes::copy_project(&project)
                    .await
                    .map_err(|reason| anyhow::anyhow!(reason))?,
            )
        };
        let project = copied
            .as_ref()
            .map_or(project, |tmp| tmp.path().to_path_buf());
        let rendered = crate::hyperframes::render(RenderRequest {
            project: &project,
            composition: composition.as_deref(),
            output: &reserved.path,
            controls,
        })
        .await;
        // The ignore file goes in once the renderer made the folder.
        if copied.is_none() {
            keep_state_out_of_git(&project);
        }
        // A failure takes the reservation: the empty file, and any no player could open.
        let rendered = rendered.map_err(|reason| anyhow::anyhow!(reason))?;
        Ok(self
            .rendered_result(
                &reserved.keep(),
                controls.format,
                controls.fps,
                controls.hdr,
                rendered,
                pictures,
            )
            .await)
    }

    /// The folder the vendor's `check` and `timeline` take: a real project folder when there is
    /// one, else a temporary project holding the standalone file as `index.html`.
    async fn project_target(&self, ws: &Workspace, target: &Path) -> anyhow::Result<ProjectTarget> {
        if target.is_dir() {
            return Ok(ProjectTarget {
                folder: target.to_path_buf(),
                _standalone: None,
                real_project: true,
                original_file: None,
            });
        }
        let root = match self.access {
            PathAccess::Unrestricted => None,
            _ => Some(ws.as_path()),
        };
        let (project, _) = project_of(target, root, |dir| dir.join("index.html").is_file());
        if project.join("index.html").is_file() {
            return Ok(ProjectTarget {
                folder: project,
                _standalone: None,
                real_project: true,
                original_file: None,
            });
        }
        let standalone = crate::hyperframes::standalone_project(target)
            .await
            .map_err(|reason| anyhow::anyhow!(reason))?;
        Ok(ProjectTarget {
            folder: standalone.path().to_path_buf(),
            _standalone: Some(standalone),
            real_project: false,
            original_file: target
                .file_name()
                .map(|name| name.to_string_lossy().into_owned()),
        })
    }

    /// A file input read through the caller's access, which must be an existing regular file.
    async fn resolve_input_file(
        &self,
        ws: &Workspace,
        args: &serde_json::Value,
        key: &str,
    ) -> anyhow::Result<PathBuf> {
        let requested = super::get_str(args, key)?;
        let target = super::path::resolve_read_target(ws.as_path(), requested, self.access).await?;
        let meta = tokio::fs::metadata(&target)
            .await
            .map_err(|error| anyhow::anyhow!("cannot read {}: {error}", target.display()))?;
        anyhow::ensure!(
            meta.is_file(),
            "usage: {} is not a regular file — hint: name an existing file",
            target.display()
        );
        Ok(target)
    }

    /// A project folder holding `index.html`, or one HTML file.
    async fn resolve_composition(
        &self,
        ws: &Workspace,
        requested: &str,
    ) -> anyhow::Result<PathBuf> {
        let target = super::path::resolve_read_target(ws.as_path(), requested, self.access).await?;
        let meta = tokio::fs::metadata(&target)
            .await
            .map_err(|error| anyhow::anyhow!("cannot read {}: {error}", target.display()))?;
        if meta.is_dir() {
            anyhow::ensure!(
                target.join("index.html").is_file(),
                "cannot use {requested}: that folder has no index.html — hint: name the \
                 composition file, or a folder holding index.html"
            );
            return Ok(target);
        }
        anyhow::ensure!(
            meta.is_file(),
            "usage: {} is not a regular file or a directory — hint: name an `.html` composition, \
             or a project folder holding index.html",
            target.display()
        );
        Ok(target)
    }

    /// The caller's file adjusted to its extension, or a fresh `<stem>_<millis>.<extension>` in
    /// `generated/` ([`claim`]).
    async fn reserve_output(
        &self,
        ws: &Workspace,
        args: &serde_json::Value,
        rule: OutputRule<'_>,
    ) -> anyhow::Result<Reservation> {
        if let Some(requested) = super::get_opt_str_strict(args, "output")? {
            let path =
                super::path::resolve_write_target(ws.as_path(), requested, true, self.access)
                    .await?;
            return Ok(Reservation::of(
                claim(&with_extension(
                    path,
                    rule.allowed,
                    rule.default,
                    rule.writer,
                    rule.hint,
                )?)
                .await?,
            ));
        }
        let dir = super::output_directory(ws, super::GENERATED_DIR);
        tokio::fs::create_dir_all(&dir)
            .await
            .map_err(|error| anyhow::anyhow!("cannot create {}: {error}", dir.display()))?;
        let name = format!(
            "{}_{}.{}",
            rule.stem,
            crate::util::unix_millis(),
            rule.default
        );
        Ok(Reservation::of(claim(&dir.join(name)).await?))
    }

    /// The answer for a written file: marker, facts, notes, timeline, pictures.
    async fn rendered_result(
        &self,
        output: &Path,
        format: Format,
        fps: Option<&str>,
        hdr: bool,
        rendered: Rendered,
        pictures: super::TimelinePictures,
    ) -> super::ToolOutput {
        let mut prefix = self.format_media_result(output);
        if let Some(video) = rendered.info {
            let (width, height) = video.size;
            let mut sentence = format!(
                "Rendered {:.1} s at {width}×{height}",
                video.duration.as_secs_f64()
            );
            if let Some(fps) = fps.filter(|value| plain_integer(value)) {
                let _ = write!(sentence, ", {fps} fps");
            }
            if let Ok(meta) = tokio::fs::metadata(output).await {
                let _ = write!(
                    sentence,
                    ", {}, {}.",
                    format.spelling().to_uppercase(),
                    super::listing::human_readable_size(meta.len())
                );
                let _ = write!(prefix, "\n\n{sentence}");
            }
        }
        if let Some(note) = rendered.notes {
            let _ = write!(prefix, "\n\n{note}");
        }
        if hdr {
            let _ = write!(
                prefix,
                "\n\nHDR requested: a composition with no HDR media still renders SDR H.264, and \
                 the product's FFmpeg encodes HEVC at 8-bit."
            );
        }
        super::video_output(prefix, output, pictures).await
    }
}

/// Keep the renderer's `.hyperframes` out of git: `git add -A` would commit it.
fn keep_state_out_of_git(project: &Path) {
    let state = project.join(".hyperframes");
    if !state.is_dir() {
        return;
    }
    let ignore = state.join(".gitignore");
    let Ok(mut file) = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&ignore)
    else {
        return;
    };
    if std::io::Write::write_all(&mut file, b"*\n").is_err() {
        // An unfilled file would be skipped later, leaving the state committable: remove it.
        drop(file);
        let _ = std::fs::remove_file(&ignore);
    }
}

/// Which file inside which folder the vendor is given: the nearest ancestor of `file` (never above
/// `root`) that `has_index` accepts, else its own directory; the composition is the file relative
/// to it, `None` when that is `index.html`. `root` bounds the walk because the vendor writes its
/// state into the project folder.
fn project_of(
    file: &Path,
    root: Option<&Path>,
    has_index: impl Fn(&Path) -> bool,
) -> (PathBuf, Option<String>) {
    let own_dir = file.parent().unwrap_or(file);
    let mut dir = own_dir;
    let mut project = own_dir;
    while root.is_none_or(|root| dir.starts_with(root)) {
        if has_index(dir) {
            project = dir;
            break;
        }
        match dir.parent() {
            Some(parent) => dir = parent,
            None => break,
        }
    }
    let relative = file
        .strip_prefix(project)
        .map(|path| {
            path.components()
                .map(|component| component.as_os_str().to_string_lossy())
                .collect::<Vec<_>>()
                .join("/")
        })
        .unwrap_or_default();
    let composition = (!relative.is_empty() && relative != "index.html").then_some(relative);
    (project.to_path_buf(), composition)
}

/// Enforce `allowed` on a caller-named output, appending `default` when it has none. A directory
/// cannot reach here: the write gate refuses a non-regular target.
fn with_extension(
    path: PathBuf,
    allowed: &[&str],
    default: &str,
    writer: &str,
    hint: &str,
) -> anyhow::Result<PathBuf> {
    match path.extension().and_then(std::ffi::OsStr::to_str) {
        Some(existing)
            if allowed
                .iter()
                .any(|extension| existing.eq_ignore_ascii_case(extension)) =>
        {
            Ok(path)
        }
        Some(existing) if !existing.is_empty() => anyhow::bail!(
            "{writer} writes a {} file, but the output is named .{existing} — hint: {hint}",
            extension_list(allowed)
        ),
        _ => Ok(append_extension(path, default)),
    }
}

/// The allowed extensions as one phrase: `.wav`, or `.webm, .mov or .png`.
fn extension_list(allowed: &[&str]) -> String {
    let dotted: Vec<String> = allowed
        .iter()
        .map(|extension| format!(".{extension}"))
        .collect();
    match dotted.split_last() {
        None => String::new(),
        Some((last, [])) => last.clone(),
        Some((last, rest)) => format!("{} or {last}", rest.join(", ")),
    }
}

fn append_extension(path: PathBuf, extension: &str) -> PathBuf {
    let mut named = path.into_os_string();
    named.push(".");
    named.push(extension);
    PathBuf::from(named)
}

fn background_extension_for_input(input: &Path) -> &'static str {
    match input
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("jpg" | "jpeg" | "png" | "webp") => "png",
        _ => "webm",
    }
}

/// Claim `path` for one render: create it now, or take the next free name beside it.
/// `create_unique_file`'s `create_new` is the collision check itself, so two renders naming one
/// output cannot both be handed it.
async fn claim(path: &Path) -> anyhow::Result<PathBuf> {
    let (Some(name), Some(dir)) = (
        path.file_name().and_then(std::ffi::OsStr::to_str),
        path.parent(),
    ) else {
        anyhow::bail!(
            "cannot write {}: name a file with a UTF-8 name inside a folder",
            path.display()
        );
    };
    let (file, claimed) = crate::util::create_unique_file(dir, name)
        .await
        .map_err(|error| anyhow::anyhow!("cannot write {}: {error}", path.display()))?;
    drop(file);
    Ok(claimed)
}

/// The output naming rule one action imposes on a caller-named file.
struct OutputRule<'a> {
    stem: &'a str,
    allowed: &'a [&'a str],
    default: &'a str,
    writer: &'a str,
    hint: &'a str,
}

/// The output name one render holds: the claim creates the empty file, dropping the reservation
/// removes it, so a retry gets the name it asked for rather than `_2`.
struct Reservation {
    path: PathBuf,
}

impl Reservation {
    fn of(path: PathBuf) -> Self {
        Self { path }
    }

    /// The file as the result; taking the path out is what keeps it.
    fn keep(mut self) -> PathBuf {
        std::mem::take(&mut self.path)
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        if !self.path.as_os_str().is_empty() {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// The folder a project-level action runs in, and whether it is a real project on disk.
struct ProjectTarget {
    folder: PathBuf,
    /// Held so a standalone composition's temporary project outlives the run.
    _standalone: Option<tempfile::TempDir>,
    real_project: bool,
    /// The caller's file name when `folder` is a temporary project standing in for a standalone file.
    original_file: Option<String>,
}

fn format_arg(args: &serde_json::Value) -> anyhow::Result<Format> {
    match super::get_opt_str_strict(args, "format")? {
        None => Ok(Format::Mp4),
        Some(value) => Format::parse(value).ok_or_else(|| {
            let allowed: Vec<&str> = Format::ALL.iter().map(|format| format.spelling()).collect();
            super::refuse_choice("format", value, &allowed)
        }),
    }
}

fn quality_arg(args: &serde_json::Value) -> anyhow::Result<Quality> {
    match super::get_opt_str_strict(args, "quality")? {
        None => Ok(Quality::Looks),
        Some(value) => Quality::parse(value).ok_or_else(|| {
            let allowed: Vec<&str> = Quality::ALL
                .iter()
                .map(|quality| quality.spelling())
                .collect();
            super::refuse_choice("quality", value, &allowed)
        }),
    }
}

/// Parse and validate every render control before anything is touched on disk.
#[expect(clippy::too_many_lines)] // one flat argument surface, like `action_schema`
fn render_controls(args: &serde_json::Value) -> anyhow::Result<RenderControls<'_>> {
    let format = format_arg(args)?;
    let quality = quality_arg(args)?;
    let fps = super::get_opt_str_strict(args, "fps")?;
    if let Some(fps) = fps
        && !valid_fps(fps)
    {
        anyhow::bail!("usage: `fps` must be {FPS_RULE} — got \"{fps}\"");
    }
    let resolution = super::get_opt_str_strict(args, "resolution")?;
    if let Some(resolution) = resolution
        && !RESOLUTIONS.contains(&resolution)
    {
        return Err(super::refuse_choice("resolution", resolution, &RESOLUTIONS));
    }
    let video_bitrate = non_empty_arg(args, "video_bitrate")?;
    let crf = match super::get_opt_i64(args, "crf")? {
        None => None,
        Some(value) => {
            let valid = u32::try_from(value).ok().filter(|crf| *crf <= 63);
            Some(valid.ok_or_else(|| {
                anyhow::anyhow!("usage: `crf` must be an integer 0-63 — got {value}")
            })?)
        }
    };
    let prores_profile = super::get_opt_str_strict(args, "prores_profile")?;
    if let Some(profile) = prores_profile
        && !PRORES_PROFILES.contains(&profile)
    {
        return Err(super::refuse_choice(
            "prores_profile",
            profile,
            &PRORES_PROFILES,
        ));
    }
    let keyframe_interval = opt_number(args, "keyframe_interval")?;
    if let Some(interval) = keyframe_interval
        && (!interval.is_finite() || interval <= 0.0)
    {
        anyhow::bail!(
            "usage: `keyframe_interval` must be a positive number of seconds — got {interval}"
        );
    }
    let max_bitrate = non_empty_arg(args, "max_bitrate")?;
    let buffer_size = non_empty_arg(args, "buffer_size")?;
    let chroma_subsampling = super::get_opt_str_strict(args, "chroma_subsampling")?;
    if let Some(chroma) = chroma_subsampling
        && !CHROMA_SUBSAMPLING.contains(&chroma)
    {
        return Err(super::refuse_choice(
            "chroma_subsampling",
            chroma,
            &CHROMA_SUBSAMPLING,
        ));
    }
    let page_motion_blur = super::get_opt_bool(args, "page_motion_blur")?.unwrap_or(true);
    let workers = super::get_opt_str_strict(args, "workers")?;
    if let Some(workers) = workers
        && !valid_workers(workers)
    {
        anyhow::bail!("usage: `workers` must be {WORKERS_RULE} — got \"{workers}\"");
    }
    let hdr = super::get_opt_bool(args, "hdr")?.unwrap_or(false);
    let sdr = super::get_opt_bool(args, "sdr")?.unwrap_or(false);
    if hdr && sdr {
        anyhow::bail!(
            "usage: `hdr` and `sdr` cannot both be set — hint: pick one, or leave both out"
        );
    }
    if hdr && resolution.is_some() {
        anyhow::bail!(
            "usage: `hdr` cannot be combined with `resolution` — hint: HDR output is H.265/HEVC \
             MP4; omit resolution"
        );
    }
    if hdr && format != Format::Mp4 {
        anyhow::bail!(
            "usage: `hdr` needs `format: \"mp4\"` — hint: HDR is an MP4 H.265/HEVC pipeline; \
             drop hdr or use mp4"
        );
    }
    if hdr && chroma_subsampling == Some("444") {
        anyhow::bail!(
            "usage: `hdr` cannot be combined with `chroma_subsampling: \"444\"` — hint: 4:4:4 is \
             SDR MP4 only; drop one of them"
        );
    }
    if crf.is_some() && video_bitrate.is_some() {
        anyhow::bail!(
            "usage: `crf` and `video_bitrate` are mutually exclusive — hint: pass one of them"
        );
    }
    let variables = match args.get("variables") {
        None | Some(serde_json::Value::Null) => None,
        Some(value) if value.is_object() => Some(value),
        Some(value) => return Err(super::wrong_type("variables", "an object", value)),
    };
    Ok(RenderControls {
        format,
        quality,
        fps,
        resolution,
        video_bitrate,
        crf,
        prores_profile,
        keyframe_interval,
        max_bitrate,
        buffer_size,
        chroma_subsampling,
        page_motion_blur,
        workers,
        hdr,
        sdr,
        variables,
    })
}

/// An integer 1-240, or a positive rational such as `30000/1001` whose value is also 1-240.
fn valid_fps(value: &str) -> bool {
    if let Ok(fps) = value.parse::<u32>() {
        return (1..=240).contains(&fps);
    }
    match value.split_once('/') {
        Some((numerator, denominator)) => {
            match (numerator.parse::<u32>(), denominator.parse::<u32>()) {
                (Ok(numerator), Ok(denominator)) if numerator > 0 && denominator > 0 => {
                    let rate = f64::from(numerator) / f64::from(denominator);
                    (1.0..=240.0).contains(&rate)
                }
                _ => false,
            }
        }
        None => false,
    }
}

fn valid_workers(value: &str) -> bool {
    value == "auto" || value.parse::<u32>().is_ok_and(|workers| workers > 0)
}

fn opt_number(args: &serde_json::Value, key: &str) -> anyhow::Result<Option<f64>> {
    match args.get(key) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(value) => value
            .as_f64()
            .map(Some)
            .ok_or_else(|| super::wrong_type(key, "a number", value)),
    }
}

fn non_empty_arg<'a>(args: &'a serde_json::Value, key: &str) -> anyhow::Result<Option<&'a str>> {
    match super::get_opt_str_strict(args, key)? {
        Some(value) if value.trim().is_empty() => anyhow::bail!(
            "usage: `{key}` must not be empty — hint: pass a value such as \"10M\", or omit it"
        ),
        value => Ok(value),
    }
}

/// Digits only: the frame-rate clause is stated only for a plain rate.
fn plain_integer(value: &str) -> bool {
    !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit())
}

/// A standalone composition runs as `index.html` in a temporary project; name the caller's file.
fn relabel_findings(report: &mut CheckReport, original: &str) {
    if original == "index.html" {
        return;
    }
    let relabel = |text: &mut String| {
        if text.contains("index.html") {
            *text = text.replace("index.html", original);
        }
    };
    for finding in &mut report.findings {
        if let Some(file) = finding.file.as_mut() {
            relabel(file);
        }
        relabel(&mut finding.message);
        if let Some(fix) = finding.fix.as_mut() {
            relabel(fix);
        }
    }
}

/// Counts line, browser-skipped note, then at most [`MAX_FINDINGS`] findings.
fn format_report(report: &CheckReport) -> String {
    let mut out = counts_line(report);
    if report.browser_skipped {
        out.push_str(
            "\nbrowser checks did not run: lint reported a fatal error, so runtime, layout, \
             motion, contrast, craft and audio were skipped",
        );
    }
    let mut findings: Vec<&Finding> = report.findings.iter().collect();
    findings.sort_by_key(|finding| severity_rank(&finding.severity));
    for finding in findings.iter().take(MAX_FINDINGS) {
        out.push('\n');
        out.push_str(&finding_line(finding));
    }
    let hidden = findings.len().saturating_sub(MAX_FINDINGS);
    if hidden > 0 {
        let _ = write!(out, "\n…and {hidden} more");
    }
    out
}

/// One counts line, zero counts left out.
fn counts_line(report: &CheckReport) -> String {
    let counts = [
        (report.errors, "error"),
        (report.warnings, "warning"),
        (report.infos, "info"),
    ];
    let stated: Vec<String> = counts
        .into_iter()
        .filter(|(count, _)| *count > 0)
        .map(|(count, noun)| format!("{count} {noun}{}", if count == 1 { "" } else { "s" }))
        .collect();
    let files = format!(
        "{} {}",
        report.files,
        if report.files == 1 { "file" } else { "files" }
    );
    if stated.is_empty() {
        format!("no problems found in {files}")
    } else {
        format!("{} in {files}", stated.join(", "))
    }
}

fn tts_result(output: &Path, facts: &TtsFacts, size: u64) -> String {
    let marker = format!("[AUDIO:{}]", output.to_string_lossy());
    let size = super::listing::human_readable_size(size);
    let sentence = match facts.duration_seconds {
        Some(duration) => format!("Generated {duration:.1} s of speech, WAV, {size}."),
        None => format!("Generated speech, WAV, {size}."),
    };
    format!("{marker}\n\n{sentence}")
}

fn background_result(output: &Path, facts: &BackgroundFacts, size: u64) -> String {
    let marker = if output
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|extension| extension.eq_ignore_ascii_case("png"))
    {
        super::document::produced_file_marker(output)
    } else {
        format!("[VIDEO:{}]", output.to_string_lossy())
    };
    let size = super::listing::human_readable_size(size);
    let mut parts = Vec::new();
    if let Some(frames) = facts.frames {
        parts.push(format!(
            "{frames} {}",
            if frames == 1 { "frame" } else { "frames" }
        ));
    }
    if let Some(duration) = facts.duration_seconds {
        parts.push(format!("{duration:.1} s"));
    }
    let sentence = if parts.is_empty() {
        format!("Removed the background, {size}.")
    } else {
        format!("Removed the background: {}, {size}.", parts.join(", "))
    };
    format!("{marker}\n\n{sentence}")
}

/// One finding: severity, code, location, message, indented fix.
fn finding_line(finding: &Finding) -> String {
    let severity = clean(&finding.severity);
    let code = clean(&finding.code);
    let mut line = if code.is_empty() {
        format!("- {severity}")
    } else {
        format!("- {severity} {code}")
    };
    if let Some(location) = location(finding) {
        let _ = write!(line, " ({location})");
    }
    let message = clean(&finding.message);
    if !message.is_empty() {
        let _ = write!(line, ": {message}");
    }
    if let Some(fix) = finding
        .fix
        .as_deref()
        .map(clean)
        .filter(|fix| !fix.is_empty())
    {
        let _ = write!(line, "\n  fix: {fix}");
    }
    line
}

/// `file:line`, the file reduced to its own name.
fn location(finding: &Finding) -> Option<String> {
    let file = clean(finding.file.as_deref()?);
    if file.is_empty() {
        return None;
    }
    let name = Path::new(file).file_name().map_or_else(
        || file.to_string(),
        |name| name.to_string_lossy().into_owned(),
    );
    Some(match finding.line {
        Some(line) => format!("{name}:{line}"),
        None => name,
    })
}

/// Errors, then warnings, then infos, then anything else.
fn severity_rank(severity: &str) -> u8 {
    match clean(severity) {
        "error" => 0,
        "warning" => 1,
        "info" => 2,
        _ => 3,
    }
}

/// A vendor string without its BOM or leading whitespace.
fn clean(text: &str) -> &str {
    text.trim_start_matches(|character: char| character.is_whitespace() || character == '\u{feff}')
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The state folder is touched only once the renderer made it.
    #[test]
    fn the_state_folder_is_kept_out_of_git_without_replacing_a_file() {
        let dir = tempfile::tempdir().unwrap();
        let project = dir.path();
        let state = project.join(".hyperframes");
        let ignore = state.join(".gitignore");

        keep_state_out_of_git(project);
        assert!(
            !state.exists(),
            "a project the renderer never ran in gets nothing from us"
        );

        std::fs::create_dir_all(&state).unwrap();
        keep_state_out_of_git(project);
        assert_eq!(std::fs::read_to_string(&ignore).unwrap(), "*\n");

        std::fs::write(&ignore, "mine\n").unwrap();
        keep_state_out_of_git(project);
        assert_eq!(
            std::fs::read_to_string(&ignore).unwrap(),
            "mine\n",
            "a file already there stands"
        );
    }

    #[tokio::test]
    async fn claim_never_hands_out_a_taken_name() {
        let dir = tempfile::tempdir().unwrap();
        let requested = dir.path().join("clip.mp4");
        let first = claim(&requested).await.unwrap();
        assert_eq!(first, requested);
        assert!(first.is_file(), "the reservation is the claim itself");
        let second = claim(&requested).await.unwrap();
        assert_eq!(second, dir.path().join("clip_2.mp4"));
        tokio::fs::write(&second, b"a finished render")
            .await
            .unwrap();
        let third = claim(&requested).await.unwrap();
        assert_eq!(third, dir.path().join("clip_3.mp4"));
        assert_eq!(
            tokio::fs::read(&second).await.unwrap(),
            b"a finished render",
            "an existing render is never touched"
        );
    }

    /// A dropped future leaves no empty file.
    #[tokio::test]
    async fn a_dropped_render_leaves_no_reserved_file_behind() {
        let dir = tempfile::tempdir().unwrap();
        let tool = HyperframesTool {
            access: PathAccess::Workspace,
        };
        let ws = Workspace::from_path(dir.path());
        let args = json!({ "output": "clip.mp4" });
        let rule = OutputRule {
            stem: "rendered",
            allowed: &["mp4"],
            default: "mp4",
            writer: "format mp4",
            hint: "name a .mp4 file or change format",
        };
        let reserved = tool
            .reserve_output(&ws, &args, rule)
            .await
            .expect("the name is claimed");
        let path = reserved.path.clone();
        assert!(
            path.is_file(),
            "the reservation exists while the render runs"
        );
        drop(reserved);
        assert!(
            !path.exists(),
            "a dropped render takes its reservation with it"
        );
        let rule = OutputRule {
            stem: "rendered",
            allowed: &["mp4"],
            default: "mp4",
            writer: "format mp4",
            hint: "name a .mp4 file or change format",
        };
        let retried = tool
            .reserve_output(&ws, &args, rule)
            .await
            .expect("the name is free again");
        assert_eq!(retried.path.file_name().unwrap(), "clip.mp4");
        let kept = retried.keep();
        assert!(kept.is_file(), "a delivered render keeps its file");
    }

    #[test]
    fn fps_accepts_integers_and_rationals_in_range() {
        for value in [
            "1",
            "24",
            "30",
            "240",
            "30000/1001",
            "24000/1001",
            "240/1",
            "480/2",
            "1/1",
        ] {
            assert!(valid_fps(value), "{value}");
        }
        for value in [
            "0",
            "241",
            "0/1",
            "1/0",
            "1/240",
            "241/1",
            "481/2",
            "30/0",
            "-30",
            "30.0",
            "30000/1001/2",
            "",
        ] {
            assert!(!valid_fps(value), "{value}");
        }
    }

    #[test]
    fn output_extensions_follow_the_action_and_the_input() {
        let wav = |path: PathBuf| {
            with_extension(
                path,
                &["wav"],
                "wav",
                "tts",
                "name a .wav file or omit output",
            )
        };
        let cutout = |path: PathBuf, default: &str| {
            with_extension(
                path,
                &["webm", "mov", "png"],
                default,
                "remove_background",
                "name a .webm, .mov or .png file",
            )
        };
        assert_eq!(wav(PathBuf::from("a.wav")).unwrap(), PathBuf::from("a.wav"));
        assert_eq!(wav(PathBuf::from("a.WAV")).unwrap(), PathBuf::from("a.WAV"));
        assert_eq!(
            wav(PathBuf::from("speech")).unwrap(),
            PathBuf::from("speech.wav")
        );
        let err = wav(PathBuf::from("speech.mp3")).unwrap_err().to_string();
        assert!(err.contains("tts writes a .wav file"), "got: {err}");

        assert_eq!(
            cutout(PathBuf::from("cut"), "png").unwrap(),
            PathBuf::from("cut.png")
        );
        assert_eq!(
            cutout(PathBuf::from("cut"), "webm").unwrap(),
            PathBuf::from("cut.webm")
        );
        assert_eq!(
            cutout(PathBuf::from("cut.mov"), "webm").unwrap(),
            PathBuf::from("cut.mov")
        );
        let err = cutout(PathBuf::from("cut.gif"), "png")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("remove_background writes a .webm, .mov or .png file"),
            "got: {err}"
        );
        assert_eq!(background_extension_for_input(Path::new("face.JPG")), "png");
        assert_eq!(
            background_extension_for_input(Path::new("clip.mp4")),
            "webm"
        );
    }

    #[tokio::test]
    async fn generated_defaults_and_claims_never_overwrite() {
        let dir = tempfile::tempdir().unwrap();
        let tool = HyperframesTool {
            access: PathAccess::Workspace,
        };
        let ws = Workspace::from_path(dir.path());
        let root = std::fs::canonicalize(dir.path()).unwrap();
        let wav = OutputRule {
            stem: "tts",
            allowed: &["wav"],
            default: "wav",
            writer: "tts",
            hint: "name a .wav file or omit output",
        };
        let first = tool
            .reserve_output(&ws, &json!({}), wav)
            .await
            .unwrap()
            .keep();
        assert!(
            first
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("tts_")
        );
        assert_eq!(first.extension().unwrap(), "wav");
        let wav = OutputRule {
            stem: "tts",
            allowed: &["wav"],
            default: "wav",
            writer: "tts",
            hint: "name a .wav file or omit output",
        };
        let named = tool
            .reserve_output(&ws, &json!({"output": "speech"}), wav)
            .await
            .unwrap();
        assert_eq!(named.path, root.join("speech.wav"));
        let wav = OutputRule {
            stem: "tts",
            allowed: &["wav"],
            default: "wav",
            writer: "tts",
            hint: "name a .wav file or omit output",
        };
        let second = tool
            .reserve_output(&ws, &json!({"output": "speech.wav"}), wav)
            .await
            .unwrap();
        assert_eq!(second.path, root.join("speech_2.wav"));

        let cutout = OutputRule {
            stem: "cutout",
            allowed: &["webm", "mov", "png"],
            default: "png",
            writer: "remove_background",
            hint: "name a .webm, .mov or .png file",
        };
        let cut = tool
            .reserve_output(&ws, &json!({}), cutout)
            .await
            .unwrap()
            .keep();
        assert!(
            cut.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("cutout_")
        );
        assert_eq!(cut.extension().unwrap(), "png");
        let cutout = OutputRule {
            stem: "cutout",
            allowed: &["webm", "mov", "png"],
            default: "webm",
            writer: "remove_background",
            hint: "name a .webm, .mov or .png file",
        };
        let named_cut = tool
            .reserve_output(&ws, &json!({"output": "subject"}), cutout)
            .await
            .unwrap();
        assert_eq!(named_cut.path, root.join("subject.webm"));
    }

    #[tokio::test]
    async fn render_refuses_conflicting_controls_before_touching_files() {
        let dir = tempfile::tempdir().unwrap();
        let tool = HyperframesTool {
            access: PathAccess::Workspace,
        };
        let ws = Workspace::from_path(dir.path());
        for (args, expected) in [
            (
                json!({"action": "render", "composition": "missing.html", "hdr": true, "resolution": "landscape"}),
                "`hdr` cannot be combined with `resolution`",
            ),
            (
                json!({"action": "render", "composition": "missing.html", "hdr": true, "sdr": true}),
                "`hdr` and `sdr` cannot both be set",
            ),
            (
                json!({"action": "render", "composition": "missing.html", "crf": 18, "video_bitrate": "10M"}),
                "`crf` and `video_bitrate` are mutually exclusive",
            ),
            (
                json!({"action": "render", "composition": "missing.html", "hdr": true, "format": "webm"}),
                "`hdr` needs `format: \"mp4\"`",
            ),
            (
                json!({"action": "render", "composition": "missing.html", "hdr": true, "chroma_subsampling": "444"}),
                "`hdr` cannot be combined with `chroma_subsampling: \"444\"`",
            ),
        ] {
            let err = tool
                .answer(&ws, args, crate::tools::TimelinePictures::TextOnly)
                .await
                .unwrap_err()
                .to_string();
            assert!(err.contains(expected), "got: {err}");
        }
    }
}
