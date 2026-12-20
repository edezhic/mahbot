//! HyperFrames (`hyperframes`, Apache-2.0): the renderer behind the product's video tool. It seeks
//! a paused HTML timeline in a headless Chrome, frame by frame, and hands the frames to FFmpeg.
//!
//! The package comes from npm and belongs to the product: the managed bun installs it into the
//! product's configuration directory on first use, and the start-time task brings an installed copy
//! to the newest release. Nothing is fetched until the tool is used, and no failure ever removes a
//! copy that already works. Every invocation is that bun, by absolute path, given the vendor's
//! `mjs` entry first: the vendor's npm shim is never run, since it would start a real Node the
//! product never installs. The renderer gets the product's own tools — its Chrome for Testing
//! headless shell ([`browser`], downloaded once on the first render) and the product's
//! ffmpeg/ffprobe pair, each by absolute path.
//!
//! A render switches the renderer's fast-capture path off with `--experimental-fast-capture=false`:
//! that path draws into a canvas which, from Chrome 155, must be marked `content="drawable"` where
//! the renderer writes `layoutsubtree`, and its check only asks whether `drawElementImage` exists,
//! so it engages and dies mid-capture. A flag rather than the vendor's environment variable, so a
//! release that stops honouring it fails visibly instead of silently drifting onto a path that
//! cannot work here.
//!
//! Telemetry is off on both channels the vendor honours, its skill tree is never installed or
//! registered, its update and auto-install machinery is disabled ([`install`] keeps a copy current),
//! and its cache lives under the product's configuration directory. Every capability the product
//! exposes goes through this module: `check`, `render`, `timeline`, `transcribe`, `tts`, `audio`,
//! `normalize-audio` and `remove-background`. Every run gets the product's install directory as its
//! working directory, never the owner's workspace: bun would load `<cwd>/.env` and
//! `<cwd>/bunfig.toml` from it otherwise. A composition is always an absolute path. The product sets
//! no overall wall-clock ceiling for a render — its length is the composition's — while the
//! renderer's own readiness and protocol timeouts, the memory watchdog, capture bounds and leftover
//! policy still apply ([`crate::tools::shell`]).
//!
//! A render's verdict is its artifact: a file the product's own ffprobe reads is the result,
//! whatever the exit status or printed envelope, and a run that wrote no such file is a failure
//! carrying the renderer's diagnosis. Anything either side said afterwards is a note beside it.

mod browser;
mod install;

use std::ffi::OsString;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::tools::shell::ProgramOutcome;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Format {
    Mp4,
    Webm,
    Mov,
    Gif,
}

impl Format {
    pub(crate) const ALL: [Self; 4] = [Self::Mp4, Self::Webm, Self::Mov, Self::Gif];

    pub(crate) fn parse(value: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|format| format.spelling() == value)
    }

    pub(crate) fn spelling(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::Webm => "webm",
            Self::Mov => "mov",
            Self::Gif => "gif",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Quality {
    Draft,
    Looks,
    Delivery,
    Standard,
    High,
}

impl Quality {
    pub(crate) const ALL: [Self; 5] = [
        Self::Draft,
        Self::Looks,
        Self::Delivery,
        Self::Standard,
        Self::High,
    ];

    pub(crate) fn parse(value: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|quality| quality.spelling() == value)
    }

    pub(crate) fn spelling(self) -> &'static str {
        match self {
            Self::Draft => "draft",
            Self::Looks => "looks",
            Self::Delivery => "delivery",
            Self::Standard => "standard",
            Self::High => "high",
        }
    }
}

pub(crate) struct RenderRequest<'a> {
    pub project: &'a Path,
    pub composition: Option<&'a str>,
    /// The caller has already reserved this name with an empty file, so the renderer's overwrite
    /// replaces the reservation and nothing else.
    pub output: &'a Path,
    pub controls: RenderControls<'a>,
}

/// The validated render controls one `render` call carries.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RenderControls<'a> {
    pub format: Format,
    pub quality: Quality,
    pub fps: Option<&'a str>,
    pub resolution: Option<&'a str>,
    pub video_bitrate: Option<&'a str>,
    pub crf: Option<u32>,
    pub prores_profile: Option<&'a str>,
    pub keyframe_interval: Option<f64>,
    pub max_bitrate: Option<&'a str>,
    pub buffer_size: Option<&'a str>,
    pub chroma_subsampling: Option<&'a str>,
    /// `false` turns authored page motion blur off; `true` leaves the composition's setting alone.
    pub page_motion_blur: bool,
    pub workers: Option<&'a str>,
    pub hdr: bool,
    pub sdr: bool,
    pub variables: Option<&'a serde_json::Value>,
}

/// What a run needs: the bun that starts the vendor, and the environment over the product's own.
struct Runtime {
    bun: PathBuf,
    extra: Vec<(OsString, OsString)>,
    /// Never read: held so the browser's read guard outlives the run, keeping the cache from
    /// removing the build meanwhile.
    shell: Option<browser::Shell>,
}

async fn runtime() -> Result<Runtime, String> {
    let bun = crate::tools::bun::bun_binary_path()
        .ok_or_else(|| "the product's managed bun runtime is not installed".to_string())?;
    install::ensure_installed()
        .await
        .map_err(|reason| format!("the renderer could not be installed: {reason}"))?;
    // The vendor honours both spellings of the opt-out; its skill tree is never installed by us.
    let mut extra: Vec<(OsString, OsString)> = vec![
        ("HYPERFRAMES_NO_TELEMETRY".into(), "1".into()),
        ("DO_NOT_TRACK".into(), "1".into()),
        ("HYPERFRAMES_SKIP_SKILLS".into(), "1".into()),
        ("HYPERFRAMES_NO_UPDATE_CHECK".into(), "1".into()),
        ("HYPERFRAMES_NO_AUTO_INSTALL".into(), "1".into()),
    ];
    // Models and optional packages live under the product's configuration directory.
    if let Ok(config_dir) = crate::config::default_config_dir() {
        let cache = config_dir.join("hyperframes").join("cache");
        let _ = std::fs::create_dir_all(&cache);
        extra.push(("HYPERFRAMES_CACHE_DIR".into(), cache.into_os_string()));
    }
    Ok(Runtime {
        bun,
        extra,
        shell: None,
    })
}

/// `runtime` plus the product's own ffmpeg pair: audio, transcription and media processing need
/// them, but not a browser.
async fn ffmpeg_runtime() -> Result<Runtime, String> {
    let mut runtime = runtime().await?;
    let bin = crate::ffmpeg::binaries()
        .await
        .map_err(|reason| format!("the product's own FFmpeg payload is unavailable: {reason}"))?;
    runtime.extra.push((
        "HYPERFRAMES_FFMPEG_PATH".into(),
        bin.ffmpeg.into_os_string(),
    ));
    runtime.extra.push((
        "HYPERFRAMES_FFPROBE_PATH".into(),
        bin.ffprobe.into_os_string(),
    ));
    Ok(runtime)
}

/// `runtime` plus the product's ffmpeg pair and browser, resolved in the order gaps are reported.
async fn render_runtime() -> Result<Runtime, String> {
    let mut runtime = ffmpeg_runtime().await?;
    let shell = browser::ensure_shell()
        .await
        .map_err(|unavailable| match unavailable {
            browser::Unavailable::Missing(reason) => {
                format!("the renderer's browser is unavailable: {reason}")
            }
            browser::Unavailable::Unchecked(reason) => {
                format!("the renderer's browser could not be checked: {reason}")
            }
        })?;
    runtime.extra.push((
        "HYPERFRAMES_BROWSER_PATH".into(),
        shell.binary.clone().into_os_string(),
    ));
    runtime.shell = Some(shell);
    Ok(runtime)
}

/// Scratch space for one download or install: inside the product's directory, so the rename that
/// places the result stays on one filesystem.
fn scratch(dir: &Path) -> Result<tempfile::TempDir, String> {
    tempfile::Builder::new()
        .prefix(".install-")
        .tempdir_in(dir)
        .map_err(|e| {
            format!(
                "the temporary directory for the download could not be created ({})",
                e.kind()
            )
        })
}

const DOWNLOAD_TIMEOUT: Duration = Duration::from_mins(30);

/// A media-processing run's ceiling: transcription, speech synthesis, audio analysis and background
/// removal can take minutes on a long file.
const MEDIA_TIMEOUT: Duration = Duration::from_mins(30);

/// Twice [`DOWNLOAD_TIMEOUT`], so a scratch tree older than this cannot be a download still
/// running.
const STALE_SCRATCH: Duration = DOWNLOAD_TIMEOUT.saturating_mul(2);

fn reclaim_scratch(dir: &Path) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let abandoned = name.starts_with(".install-")
            && entry
                .metadata()
                .and_then(|meta| meta.modified())
                .ok()
                .and_then(|modified| modified.elapsed().ok())
                .is_some_and(|age| age > STALE_SCRATCH);
        if abandoned {
            crate::util::managed_bin::remove_any(&entry.path());
        }
    }
}

/// Remove the `<something>.old` trees a swap set aside and could not remove itself — on Windows the
/// copy may still be in use. Only a caller whose exclusion serialises every swap creating one may
/// call this: an aside exists between a swap's two renames, where the restore still needs it.
fn reclaim_aside(dir: &Path) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let aside = Path::new(&name)
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("old"));
        if aside {
            crate::util::managed_bin::remove_any(&entry.path());
        }
    }
}

/// Every invocation carries the product's script guards before the vendor's entry point
/// ([`crate::tools::bun::SCRIPT_GUARDS`]): no dependency install (a missing package must fail
/// rather than be fetched mid-render) and no `.env`. The program is the managed bun, run in the
/// product's install directory. `timeout` is the whole run's ceiling: `None` for a render.
async fn run(
    bun: &Path,
    args: &[String],
    extra: &[(OsString, OsString)],
    timeout: Option<Duration>,
) -> Result<ProgramOutcome, String> {
    let cwd = install::dir()?;
    let guarded: Vec<String> = crate::tools::bun::SCRIPT_GUARDS
        .iter()
        .map(|flag| (*flag).to_string())
        .chain(args.iter().cloned())
        .collect();
    Ok(
        crate::tools::shell::run_internal_program_outcome(&cwd, bun, &guarded, extra, timeout)
            .await,
    )
}

/// Run one vendor subcommand under the package's read guard: the entry point is read after the
/// guard, so a swap cannot replace it mid-run.
async fn invoke(
    runtime: &Runtime,
    command: &str,
    rest: Vec<String>,
    timeout: Option<Duration>,
) -> Result<ProgramOutcome, String> {
    let (_held, entry) = install::hold_for_run().await?;
    let mut args = vec![entry.to_string_lossy().into_owned(), command.to_string()];
    args.extend(rest);
    run(&runtime.bun, &args, &runtime.extra, timeout).await
}

/// Invoke a vendor subcommand and turn a non-zero exit or a product stop into its failure message.
async fn invoke_ok(
    runtime: &Runtime,
    command: &str,
    rest: Vec<String>,
    timeout: Option<Duration>,
    subject: &str,
) -> Result<ProgramOutcome, String> {
    let outcome = invoke(runtime, command, rest, timeout).await?;
    if !outcome.success || outcome.stopped() {
        return Err(run_failure(&outcome, subject, timeout));
    }
    Ok(outcome)
}

/// A clean exit can still carry the vendor's failure envelope.
fn refuse_failure_envelope(outcome: &ProgramOutcome, subject: &str) -> Result<(), String> {
    if let Some(failure) = failure_envelope(&outcome.output) {
        return Err(envelope_failure(&failure, subject));
    }
    Ok(())
}

/// What failed, in this module's voice, when the renderer says nothing structured; `CHECK` too.
const RENDER: &str = "the render";
const CHECK: &str = "the check";
const TIMELINE: &str = "the timeline";
const TRANSCRIBE: &str = "the transcription";
const SPEECH: &str = "the speech generation";
const AUDIO: &str = "the audio analysis";
const LOUDNESS: &str = "the loudness normalisation";
const CUTOUT: &str = "the background removal";

/// The composition as the vendor's argument parser sees it: a relative path, so a file named
/// `-scene.html` cannot be read as a flag.
fn composition_argument(composition: &str) -> String {
    if composition.starts_with('-') {
        format!("./{composition}")
    } else {
        composition.to_string()
    }
}

#[derive(Debug)]
pub(crate) struct Rendered {
    pub(crate) info: Option<Video>,
    pub(crate) notes: Option<String>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Video {
    pub(crate) duration: Duration,
    pub(crate) size: (u32, u32),
}

enum Artifact {
    Plays(Video),
    Unplayable,
    Unchecked(String),
}

/// The vendor's argument vector for one render: fixed order so the call is reproducible and
/// testable.
fn render_args(entry: &Path, request: &RenderRequest<'_>) -> Vec<String> {
    let controls = request.controls;
    let mut args = vec![
        entry.to_string_lossy().into_owned(),
        "render".to_string(),
        request.project.to_string_lossy().into_owned(),
    ];
    if let Some(composition) = request.composition {
        args.push("-c".to_string());
        args.push(composition_argument(composition));
    }
    args.push("-o".to_string());
    args.push(request.output.to_string_lossy().into_owned());
    args.push("--format".to_string());
    args.push(controls.format.spelling().to_string());
    args.push("--quality".to_string());
    args.push(controls.quality.spelling().to_string());
    if let Some(fps) = controls.fps {
        args.push("--fps".to_string());
        args.push(fps.to_string());
    }
    if let Some(resolution) = controls.resolution {
        args.push("--resolution".to_string());
        args.push(resolution.to_string());
    }
    if let Some(video_bitrate) = controls.video_bitrate {
        args.push("--video-bitrate".to_string());
        args.push(video_bitrate.to_string());
    }
    if let Some(crf) = controls.crf {
        args.push("--crf".to_string());
        args.push(crf.to_string());
    }
    if let Some(prores_profile) = controls.prores_profile {
        args.push("--prores-profile".to_string());
        args.push(prores_profile.to_string());
    }
    if let Some(keyframe_interval) = controls.keyframe_interval {
        args.push("--keyframe-interval".to_string());
        args.push(keyframe_interval.to_string());
    }
    if let Some(max_bitrate) = controls.max_bitrate {
        args.push("--max-bitrate".to_string());
        args.push(max_bitrate.to_string());
    }
    if let Some(buffer_size) = controls.buffer_size {
        args.push("--buffer-size".to_string());
        args.push(buffer_size.to_string());
    }
    if let Some(chroma_subsampling) = controls.chroma_subsampling {
        args.push("--chroma-subsampling".to_string());
        args.push(chroma_subsampling.to_string());
    }
    if !controls.page_motion_blur {
        args.push("--page-motion-blur".to_string());
        args.push("off".to_string());
    }
    if let Some(workers) = controls.workers {
        args.push("--workers".to_string());
        args.push(workers.to_string());
    }
    if controls.hdr {
        args.push("--hdr".to_string());
    }
    if controls.sdr {
        args.push("--sdr".to_string());
    }
    if let Some(variables) = controls.variables {
        args.push("--variables".to_string());
        args.push(variables.to_string());
    }
    // The capture path this browser cannot run; a flag, not an environment variable, so a release
    // that stops honouring it fails visibly.
    args.push("--experimental-fast-capture=false".to_string());
    args.push("--json".to_string());
    args
}

/// Render one composition into `request.output`. A failed call leaves whatever the render wrote in
/// place.
pub(crate) async fn render(request: RenderRequest<'_>) -> Result<Rendered, String> {
    let runtime = render_runtime().await?;
    let (_held, entry) = install::hold_for_run().await?;
    let args = render_args(&entry, &request);
    let outcome = run(&runtime.bun, &args, &runtime.extra, None).await?;
    // The file decides, not the run: it existed before the run started (reserved), so it is a
    // result only if the render replaced it.
    let artifact = artifact(request.output).await;
    render_verdict(artifact, &outcome, request.output)
}

fn delivery_notes(outcome: &ProgramOutcome) -> Option<String> {
    let late = late_failure(&outcome.output);
    let mut named = None;
    let mut notes = Vec::new();
    if outcome.stopped() {
        notes.push(format!(
            "the product stopped the render after the file was written: {}",
            outcome.stop_reason()
        ));
    } else if let Some(failure) = failure_envelope(&outcome.output) {
        let entry = after_write_failure(&failure);
        // One failure, one sentence: a complaint naming the same failure is not repeated, and the
        // fuller telling is kept. A code with no message is the telling only when no complaint
        // stands in its place.
        let fuller = late.as_ref().filter(|late| {
            same_failure(&entry.message, &late.message)
                && words(&late.message).len() > words(&entry.message).len()
        });
        let entry_tells = !entry.message.is_empty() || late.is_none();
        if let Some(late) = fuller {
            named = Some(late.message.clone());
            notes.push(late.sentence.clone());
        } else if entry_tells {
            named = Some(entry.message);
            notes.push(entry.sentence);
        }
    } else if !outcome.success {
        notes.push(format!(
            "the file was written; the renderer's run ended: {}",
            outcome.detail
        ));
    }
    if let Some(late) = late
        && !named.is_some_and(|named| same_failure(&named, &late.message))
    {
        notes.push(late.sentence);
    }
    (!notes.is_empty()).then(|| notes.join("\n"))
}

/// Whether two tellings name the same failure: the shorter one's words are the longer one's opening
/// or close, whole words only — the vendor prints a post-render failure once as its entry and again
/// in a complaint.
fn same_failure(one: &str, other: &str) -> bool {
    let (one, other) = (words(one), words(other));
    let (shorter, longer) = if one.len() <= other.len() {
        (one, other)
    } else {
        (other, one)
    };
    !shorter.is_empty()
        && (longer.starts_with(shorter.as_slice()) || longer.ends_with(shorter.as_slice()))
}

fn after_write_failure(failure: &Envelope) -> PostWrite {
    let message = one_line(&without_remedies(&failure.message));
    let named = failure.headline(&message);
    let named = if named.trim().is_empty() {
        "no diagnosis".to_string()
    } else {
        crate::util::cut_bytes(&named, NOTE_BUDGET_BYTES)
    };
    PostWrite {
        sentence: format!(
            "the file was written; the renderer reported a failure after the write: {named}"
        ),
        message,
    }
}

fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// `text`'s words, lowercased and punctuation aside — the form two tellings are compared in, so a
/// word cut in half never matches.
fn words(text: &str) -> Vec<String> {
    text.split(|character: char| !character.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_ascii_lowercase)
        .collect()
}

/// The verdict a finished render earns from its artifact alone: a file that plays is the result,
/// with `notes` for what was said after writing it; anything else is the failure `render_failure`
/// describes. A file the probe could not check is kept and noted.
fn render_verdict(
    artifact: Artifact,
    outcome: &ProgramOutcome,
    output: &Path,
) -> Result<Rendered, String> {
    match artifact {
        Artifact::Plays(video) => Ok(Rendered {
            info: Some(video),
            notes: delivery_notes(outcome),
        }),
        Artifact::Unchecked(reason) => {
            let unchecked = format!("this machine could not check the file: {reason}");
            let notes = delivery_notes(outcome);
            Ok(Rendered {
                info: None,
                notes: Some(match notes {
                    Some(note) => format!("{note}\n{unchecked}"),
                    None => unchecked,
                }),
            })
        }
        Artifact::Unplayable => Err(render_failure(outcome, output)),
    }
}

/// What `output` plays as: a non-empty file the product's ffprobe reads with a video stream. A file
/// it cannot read, or one with no video, is no video.
async fn artifact(output: &Path) -> Artifact {
    let non_empty = tokio::fs::metadata(output)
        .await
        .is_ok_and(|meta| meta.len() > 0);
    if !non_empty {
        return Artifact::Unplayable;
    }
    match crate::ffmpeg::probe(output).await {
        Err(crate::ffmpeg::FfmpegError::Unavailable(reason)) => Artifact::Unchecked(reason),
        Err(crate::ffmpeg::FfmpegError::TimedOut) => {
            Artifact::Unchecked("the probe did not finish in time".to_string())
        }
        Ok(info) => match info.dimensions {
            Some(size) => Artifact::Plays(Video {
                duration: info.duration,
                size,
            }),
            None => Artifact::Unplayable,
        },
        Err(_) => Artifact::Unplayable,
    }
}

/// Why a render produced no playable file: the renderer's own failure where it printed one, else
/// the run's verdict and the tail of its output.
fn render_failure(outcome: &ProgramOutcome, output: &Path) -> String {
    if !outcome.success {
        return run_failure(outcome, RENDER, None);
    }
    if let Some(failure) = failure_envelope(&outcome.output) {
        return envelope_failure(&failure, RENDER);
    }
    let mut message = format!(
        "{RENDER} failed: the renderer exited clean but wrote no playable file at {}",
        output.display()
    );
    let tail = without_remedies(&failure_tail(&outcome.output));
    if !tail.is_empty() {
        let _ = write!(message, "\n{tail}");
    }
    crate::util::cut_bytes(&message, MESSAGE_BUDGET_BYTES)
}

pub(crate) struct CheckReport {
    pub(crate) errors: usize,
    pub(crate) warnings: usize,
    pub(crate) infos: usize,
    pub(crate) files: usize,
    pub(crate) browser_skipped: bool,
    pub(crate) findings: Vec<Finding>,
}

pub(crate) struct Finding {
    /// `error`, `warning` or `info`.
    pub(crate) severity: String,
    pub(crate) code: String,
    pub(crate) message: String,
    pub(crate) fix: Option<String>,
    pub(crate) file: Option<String>,
    pub(crate) line: Option<u64>,
}

pub(crate) struct TtsFacts {
    pub(crate) duration_seconds: Option<f64>,
}

pub(crate) struct BackgroundFacts {
    pub(crate) frames: Option<u64>,
    pub(crate) duration_seconds: Option<f64>,
}

pub(crate) async fn check(target: &Path) -> Result<CheckReport, String> {
    let runtime = render_runtime().await?;
    // A check reads and answers, so it is held to the ordinary ceiling — a wedged check must not
    // hold the tool call forever.
    let ceiling = crate::tools::shell::DEFAULT_SHELL_TIMEOUT;
    let outcome = invoke(
        &runtime,
        "check",
        vec![target.to_string_lossy().into_owned(), "--json".to_string()],
        Some(ceiling),
    )
    .await?;
    if let Some(report) = check_report(&outcome.output) {
        return Ok(report);
    }
    // A run the product stopped has no verdict of its own, so it is reported as the stop it was.
    if outcome.stopped() {
        return Err(run_failure(&outcome, CHECK, Some(ceiling)));
    }
    // A failure envelope is the diagnosis whatever the exit status: the vendor answers a clean run
    // with one when it could not check anything.
    refuse_failure_envelope(&outcome, CHECK)?;
    if outcome.success {
        return Err(format!(
            "{CHECK} exited clean but printed no report this tool could read"
        ));
    }
    Err(run_failure(&outcome, CHECK, Some(ceiling)))
}

/// Print the project's tracks and clips as text.
pub(crate) async fn timeline(target: &Path) -> Result<String, String> {
    let runtime = ffmpeg_runtime().await?;
    let ceiling = crate::tools::shell::DEFAULT_SHELL_TIMEOUT;
    let outcome = invoke_ok(
        &runtime,
        "timeline",
        vec![target.to_string_lossy().into_owned()],
        Some(ceiling),
        TIMELINE,
    )
    .await?;
    Ok(outcome.output.trim().to_string())
}

/// Measure where sound lands, its onsets, loudness and silence.
pub(crate) async fn audio_analysis(input: &Path, only: Option<&str>) -> Result<String, String> {
    let runtime = ffmpeg_runtime().await?;
    let mut args = vec![input.to_string_lossy().into_owned()];
    if let Some(only) = only {
        args.push("--only".to_string());
        args.push(only.to_string());
    }
    let outcome = invoke_ok(&runtime, "audio", args, Some(MEDIA_TIMEOUT), AUDIO).await?;
    Ok(outcome.output.trim().to_string())
}

/// Transcribe speech into a summary line and the transcript text.
pub(crate) async fn transcribe(input: &Path, language: Option<&str>) -> Result<String, String> {
    let runtime = ffmpeg_runtime().await?;
    let dir = tempfile::Builder::new()
        .prefix("hyperframes-transcribe-")
        .tempdir_in(crate::temp::shell_tmpdir())
        .map_err(|error| {
            format!(
                "the transcription's temporary directory could not be created ({})",
                error.kind()
            )
        })?;
    let mut args = vec![
        input.to_string_lossy().into_owned(),
        "--dir".to_string(),
        dir.path().to_string_lossy().into_owned(),
    ];
    if let Some(language) = language {
        args.push("--language".to_string());
        args.push(language.to_string());
    }
    args.push("--json".to_string());
    let outcome = invoke_ok(
        &runtime,
        "transcribe",
        args,
        Some(MEDIA_TIMEOUT),
        TRANSCRIBE,
    )
    .await?;
    refuse_failure_envelope(&outcome, TRANSCRIBE)?;
    let Some(summary) = json_answer(&outcome.output) else {
        return Err(format!(
            "{TRANSCRIBE} exited clean but printed no summary this tool could read"
        ));
    };
    let transcript =
        std::fs::read_to_string(dir.path().join("transcript.json")).unwrap_or_default();
    Ok(compose_transcript(&summary, &transcript))
}

/// Generate speech audio from text.
pub(crate) async fn tts(
    text: &str,
    output: &Path,
    voice: Option<&str>,
    speed: Option<f64>,
    lang: Option<&str>,
) -> Result<TtsFacts, String> {
    let runtime = runtime().await?;
    let script = tempfile::Builder::new()
        .prefix("hyperframes-tts-")
        .suffix(".txt")
        .tempfile_in(crate::temp::shell_tmpdir())
        .map_err(|error| {
            format!(
                "the speech generation's temporary file could not be created ({})",
                error.kind()
            )
        })?;
    std::fs::write(script.path(), text)
        .map_err(|error| format!("the speech text could not be written ({})", error.kind()))?;
    let mut args = vec![
        "--text-file".to_string(),
        script.path().to_string_lossy().into_owned(),
        "--output".to_string(),
        output.to_string_lossy().into_owned(),
    ];
    if let Some(voice) = voice {
        args.push("--voice".to_string());
        args.push(voice.to_string());
    }
    if let Some(speed) = speed {
        args.push("--speed".to_string());
        args.push(speed.to_string());
    }
    if let Some(lang) = lang {
        args.push("--lang".to_string());
        args.push(lang.to_string());
    }
    args.push("--json".to_string());
    let outcome = invoke_ok(&runtime, "tts", args, Some(MEDIA_TIMEOUT), SPEECH).await?;
    refuse_failure_envelope(&outcome, SPEECH)?;
    let summary = json_answer(&outcome.output);
    let duration_seconds = summary
        .as_ref()
        .and_then(|summary| summary.get("durationSeconds"))
        .and_then(serde_json::Value::as_f64);
    verify_output(output, SPEECH).await?;
    Ok(TtsFacts { duration_seconds })
}

/// Set one clip's loudness in a project folder.
pub(crate) async fn normalize_audio(
    project: &Path,
    target: &str,
    reference: Option<&str>,
    lufs: Option<f64>,
    write: bool,
) -> Result<String, String> {
    let runtime = ffmpeg_runtime().await?;
    let mut args = vec![
        project.to_string_lossy().into_owned(),
        "--target".to_string(),
        target.to_string(),
    ];
    if let Some(reference) = reference {
        args.push("--reference".to_string());
        args.push(reference.to_string());
    }
    if let Some(lufs) = lufs {
        args.push("--lufs".to_string());
        args.push(lufs.to_string());
    }
    if write {
        args.push("--write".to_string());
    }
    args.push("--json".to_string());
    let ceiling = crate::tools::shell::DEFAULT_SHELL_TIMEOUT;
    let outcome = invoke_ok(&runtime, "normalize-audio", args, Some(ceiling), LOUDNESS).await?;
    Ok(outcome.output.trim().to_string())
}

/// Remove the background from a video or image into a transparent file.
pub(crate) async fn remove_background(
    input: &Path,
    output: &Path,
    quality: Option<&str>,
) -> Result<BackgroundFacts, String> {
    let runtime = ffmpeg_runtime().await?;
    let mut args = vec![
        input.to_string_lossy().into_owned(),
        "--output".to_string(),
        output.to_string_lossy().into_owned(),
    ];
    if let Some(quality) = quality {
        args.push("--quality".to_string());
        args.push(quality.to_string());
    }
    args.push("--json".to_string());
    let outcome = invoke_ok(
        &runtime,
        "remove-background",
        args,
        Some(MEDIA_TIMEOUT),
        CUTOUT,
    )
    .await?;
    refuse_failure_envelope(&outcome, CUTOUT)?;
    let summary = json_answer(&outcome.output);
    let frames = summary
        .as_ref()
        .and_then(|summary| summary.get("framesProcessed"))
        .and_then(serde_json::Value::as_u64);
    let duration_seconds = summary
        .as_ref()
        .and_then(|summary| summary.get("durationSeconds"))
        .and_then(serde_json::Value::as_f64);
    verify_output(output, CUTOUT).await?;
    Ok(BackgroundFacts {
        frames,
        duration_seconds,
    })
}

/// A standalone composition file as a temporary project folder the vendor accepts: the file is
/// copied to `index.html` and its siblings are copied beside it, so relative assets resolve inside
/// the temporary project. Symlinks and heavy build/dependency folders are skipped, and the copy is
/// bounded so a composition in a huge folder cannot fill the temp root.
pub(crate) async fn standalone_project(file: &Path) -> Result<tempfile::TempDir, String> {
    let file = file.to_path_buf();
    tokio::task::spawn_blocking(move || standalone_project_blocking(&file))
        .await
        .map_err(|error| {
            format!("the composition's temporary project could not be prepared ({error})")
        })?
}

fn standalone_project_blocking(file: &Path) -> Result<tempfile::TempDir, String> {
    let tmp = temporary_project()?;
    std::fs::copy(file, tmp.path().join("index.html")).map_err(|error| {
        format!(
            "the composition could not be copied into a temporary project ({})",
            error.kind()
        )
    })?;
    if let Some(parent) = file.parent() {
        let entries = std::fs::read_dir(parent).map_err(|error| {
            format!(
                "the composition's folder could not be read ({})",
                error.kind()
            )
        })?;
        let mut budget = CopyBudget::default();
        for entry in entries {
            let entry = entry.map_err(|error| {
                format!(
                    "the composition's folder could not be read ({})",
                    error.kind()
                )
            })?;
            let name = entry.file_name();
            if skipped_project_entry(&name) || entry.path() == file {
                continue;
            }
            copy_tree(&entry.path(), &tmp.path().join(&name), &mut budget).map_err(|error| {
                format!(
                    "the composition's sibling {} could not be placed in a temporary project ({error})",
                    name.to_string_lossy(),
                )
            })?;
        }
    }
    Ok(tmp)
}

/// A copy of a real project folder for an inspection that may not write into the original.
pub(crate) async fn copy_project(project: &Path) -> Result<tempfile::TempDir, String> {
    let project = project.to_path_buf();
    tokio::task::spawn_blocking(move || copy_project_blocking(&project))
        .await
        .map_err(|error| format!("the project's temporary copy could not be prepared ({error})"))?
}

fn copy_project_blocking(project: &Path) -> Result<tempfile::TempDir, String> {
    let tmp = temporary_project()?;
    let entries = std::fs::read_dir(project)
        .map_err(|error| format!("the project could not be read ({})", error.kind()))?;
    let mut budget = CopyBudget::default();
    for entry in entries {
        let entry =
            entry.map_err(|error| format!("the project could not be read ({})", error.kind()))?;
        let name = entry.file_name();
        if skipped_project_entry(&name) {
            continue;
        }
        copy_tree(&entry.path(), &tmp.path().join(&name), &mut budget).map_err(|error| {
            format!(
                "the project's entry {} could not be copied into a temporary project ({error})",
                name.to_string_lossy(),
            )
        })?;
    }
    Ok(tmp)
}

/// Heavy folders a composition's temporary project never needs.
const SKIPPED_PROJECT_ENTRIES: [&str; 4] = [".hyperframes", ".git", "node_modules", "target"];
/// Bounds on one temporary project copy: a composition in a huge folder must not fill the temp root.
const MAX_PROJECT_COPY_FILES: usize = 20_000;
const MAX_PROJECT_COPY_BYTES: u64 = 512 * 1024 * 1024;

#[derive(Default)]
struct CopyBudget {
    files: usize,
    bytes: u64,
}

fn temporary_project() -> Result<tempfile::TempDir, String> {
    tempfile::Builder::new()
        .prefix("hyperframes-project-")
        .tempdir_in(crate::temp::shell_tmpdir())
        .map_err(|error| {
            format!(
                "the temporary project could not be created ({})",
                error.kind()
            )
        })
}

fn skipped_project_entry(name: &std::ffi::OsStr) -> bool {
    name.to_str()
        .is_some_and(|name| SKIPPED_PROJECT_ENTRIES.contains(&name))
}

fn copy_tree(from: &Path, to: &Path, budget: &mut CopyBudget) -> std::io::Result<()> {
    let meta = std::fs::symlink_metadata(from)?;
    let kind = meta.file_type();
    if kind.is_symlink() {
        return Ok(());
    }
    if kind.is_dir() {
        std::fs::create_dir_all(to)?;
        for entry in std::fs::read_dir(from)? {
            let entry = entry?;
            let name = entry.file_name();
            if skipped_project_entry(&name) {
                continue;
            }
            copy_tree(&entry.path(), &to.join(name), budget)?;
        }
        return Ok(());
    }
    if !kind.is_file() {
        return Ok(());
    }
    let files = budget.files.saturating_add(1);
    let bytes = budget.bytes.saturating_add(meta.len());
    if files > MAX_PROJECT_COPY_FILES || bytes > MAX_PROJECT_COPY_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "the project copy would exceed {} files or {} MiB",
                MAX_PROJECT_COPY_FILES,
                MAX_PROJECT_COPY_BYTES / (1024 * 1024)
            ),
        ));
    }
    budget.files = files;
    budget.bytes = bytes;
    std::fs::copy(from, to).map(|_| ())
}

async fn verify_output(output: &Path, subject: &str) -> Result<(), String> {
    let non_empty = tokio::fs::metadata(output)
        .await
        .is_ok_and(|meta| meta.is_file() && meta.len() > 0);
    if !non_empty {
        return Err(format!(
            "{subject} reported success but wrote no non-empty file at {}",
            output.display()
        ));
    }
    Ok(())
}

fn compose_transcript(summary: &serde_json::Value, transcript: &str) -> String {
    let text = transcript_text(transcript).unwrap_or_default();
    let body = if text.trim().is_empty() {
        "(no speech detected)".to_string()
    } else {
        text.trim().to_string()
    };
    format!("{}\n\n{body}", transcribe_summary(summary))
}

fn transcribe_summary(summary: &serde_json::Value) -> String {
    let mut parts = Vec::new();
    if let Some(words) = summary.get("wordCount").and_then(serde_json::Value::as_u64) {
        parts.push(format!(
            "{words} {}",
            if words == 1 { "word" } else { "words" }
        ));
    }
    if let Some(duration) = summary
        .get("durationSeconds")
        .and_then(serde_json::Value::as_f64)
    {
        parts.push(format!("{duration:.1} s"));
    }
    if let Some(engine) = text(summary, "engine").filter(|value| !value.trim().is_empty()) {
        parts.push(format!("engine {}", engine.trim()));
    }
    if let Some(language) =
        text(summary, "detectedLanguage").filter(|value| !value.trim().is_empty())
    {
        parts.push(format!("language {}", language.trim()));
    }
    if parts.is_empty() {
        "Transcribed.".to_string()
    } else {
        format!("Transcribed {}.", parts.join(", "))
    }
}

/// The words of the renderer's normalized transcript (`[{id, text, start, end}]`) as one line.
fn transcript_text(transcript: &str) -> Option<String> {
    let words: Vec<serde_json::Value> = serde_json::from_str(transcript).ok()?;
    Some(
        words
            .iter()
            .filter_map(|word| text(word, "text"))
            .map(|text| text.trim().to_string())
            .filter(|text| !text.is_empty())
            .collect::<Vec<_>>()
            .join(" "),
    )
}

/// The vendor's JSON answer out of a run's combined output, where stdout arrives before stderr's
/// progress noise. The answer is one document, so every line that starts one is tried in order: the
/// first that parses as an object is the answer.
fn json_answer(output: &str) -> Option<serde_json::Value> {
    let mut at = 0;
    for line in output.split_inclusive('\n') {
        let trimmed = line.trim_start();
        if trimmed.starts_with('{') {
            let start = at + (line.len() - trimmed.len());
            let answer = serde_json::Deserializer::from_str(&output[start..])
                .into_iter::<serde_json::Value>()
                .next();
            if let Some(Ok(value)) = answer
                && value.is_object()
            {
                return Some(value);
            }
        }
        at += line.len();
    }
    None
}

fn check_report(output: &str) -> Option<CheckReport> {
    const SECTIONS: [&str; 7] = [
        "lint", "runtime", "layout", "motion", "contrast", "craft", "audio",
    ];
    let answer = json_answer(output)?;
    if answer.get("error").is_some() {
        return None;
    }
    let is_report = SECTIONS.iter().any(|section| {
        answer
            .get(*section)
            .is_some_and(serde_json::Value::is_object)
    }) || answer.get("browserSkipped").is_some();
    if !is_report {
        return None;
    }
    let count = |value: &serde_json::Value, key: &str| {
        usize::try_from(
            value
                .get(key)
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0),
        )
        .unwrap_or_default()
    };
    let mut errors = 0;
    let mut warnings = 0;
    let mut infos = 0;
    let mut findings = Vec::new();
    for section in SECTIONS {
        let Some(value) = answer.get(section) else {
            continue;
        };
        errors += count(value, "errorCount");
        warnings += count(value, "warningCount");
        infos += count(value, "infoCount");
        if let Some(list) = value.get("findings").and_then(serde_json::Value::as_array) {
            findings.extend(list.iter().map(|finding| {
                Finding {
                    severity: text(finding, "severity").unwrap_or_default(),
                    code: text(finding, "code").unwrap_or_default(),
                    message: text(finding, "message")
                        .map(|message| without_remedies(&message))
                        .unwrap_or_default(),
                    fix: text(finding, "fixHint")
                        .map(|fix| without_remedies(&fix))
                        .filter(|fix| !fix.is_empty()),
                    file: text(finding, "sourceFile").or_else(|| text(finding, "file")),
                    line: finding.get("line").and_then(serde_json::Value::as_u64),
                }
            }));
        }
    }
    let files = answer
        .get("lint")
        .map(|lint| count(lint, "filesScanned"))
        .unwrap_or_default();
    let browser_skipped = answer
        .get("browserSkipped")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    Some(CheckReport {
        errors,
        warnings,
        infos,
        files,
        browser_skipped,
        findings,
    })
}

fn text(value: &serde_json::Value, key: &str) -> Option<String> {
    value
        .get(key)
        .and_then(serde_json::Value::as_str)
        .map(str::to_string)
}

/// The vendor's own remedy sentence for a missing piece never reaches the model: the piece is the
/// product's, so the sentence is ours.
fn machine_side_gap(message: &str) -> Option<&'static str> {
    let lower = message.to_ascii_lowercase();
    if lower.contains("encoder unavailable") {
        return Some(
            "the product's own FFmpeg payload has no encoder for this format on this machine, \
             which is a machine-side gap rather than a composition problem",
        );
    }
    if lower.contains("chrome") && (lower.contains("launch") || lower.contains("not found")) {
        return Some(
            "the product's own browser build could not start, which is a machine-side gap \
             rather than a composition problem",
        );
    }
    if lower.contains("text-to-speech")
        || lower.contains("kokoro-onnx")
        || lower.contains("soundfile")
    {
        return Some(
            "the machine's Python 3 lacks the kokoro-onnx and soundfile packages speech synthesis \
             needs, which is a machine-side gap rather than a composition problem",
        );
    }
    if lower.contains("whisper-cpp") {
        return Some(
            "the renderer's speech-recognition runtime is unavailable on this machine, which is \
             a machine-side gap rather than a composition problem",
        );
    }
    None
}

struct Envelope {
    code: Option<String>,
    message: String,
    hint: Option<String>,
}

impl Envelope {
    /// The entry as one line — `<code>: <message>`, the code alone when the message was only
    /// instructions — from `message` already filtered.
    fn headline(&self, message: &str) -> String {
        match self.code.as_deref().filter(|code| !code.is_empty()) {
            Some(code) if message.is_empty() => code.to_string(),
            Some(code) => format!("{code}: {message}"),
            None => message.to_string(),
        }
    }
}

fn failure_envelope(output: &str) -> Option<Envelope> {
    let answer = json_answer(output)?;
    if answer.get("ok").and_then(serde_json::Value::as_bool) != Some(false) {
        return None;
    }
    let error = answer.get("error")?;
    Some(Envelope {
        code: text(error, "code"),
        message: text(error, "message")?,
        hint: text(error, "hint"),
    })
}

/// A run the product stopped leads with the stop's reason — and one stopped by `ceiling` carries
/// the `timeout:` class. Otherwise the vendor's diagnosis leads ([`envelope_failure`]), else the
/// runner's verdict plus the output's tail.
fn run_failure(outcome: &ProgramOutcome, subject: &str, ceiling: Option<Duration>) -> String {
    if let (true, Some(ceiling)) = (outcome.timed_out(), ceiling) {
        return crate::tools::shell::timeout_sentence(subject, ceiling);
    }
    let envelope = (!outcome.stopped())
        .then(|| failure_envelope(&outcome.output))
        .flatten();
    let Some(failure) = envelope else {
        let tail = without_remedies(&failure_tail(&outcome.output));
        let text = if tail.is_empty() {
            format!("{subject} failed: {}", outcome.detail)
        } else {
            format!("{subject} failed: {}\n{tail}", outcome.detail)
        };
        return crate::util::cut_bytes(&text, MESSAGE_BUDGET_BYTES);
    };
    envelope_failure(&failure, subject)
}

/// The vendor's own failure, in the words an agent needs. `subject` is used only where the vendor
/// left nothing to quote.
///
/// `code` and `message` lead, then `hint`, where a throwing composition script or a missing asset
/// is explained. Remedy lines are removed and a machine-side gap is named in this module's voice.
///
/// The result is held to [`MESSAGE_BUDGET_BYTES`], and the hint pays for itself first: it is the
/// one line that says what to do.
fn envelope_failure(failure: &Envelope, subject: &str) -> String {
    let message = without_remedies(&failure.message);
    let head = failure.headline(&message);
    let diagnosis = format!(
        "{} {}",
        failure.message,
        failure.hint.as_deref().unwrap_or_default()
    );
    let note = machine_side_gap(&diagnosis)
        .map(|note| format!(" — {note}"))
        .unwrap_or_default();
    let hint = failure
        .hint
        .as_deref()
        .filter(|hint| !hint.trim().is_empty())
        .map(without_remedies)
        .filter(|hint| !hint.is_empty())
        .map(|hint| {
            let hint = crate::util::cut_bytes(&hint, HINT_BUDGET_BYTES);
            format!("\n  hint: {hint}")
        })
        .unwrap_or_default();
    let head = crate::util::cut_bytes(
        &head,
        MESSAGE_BUDGET_BYTES.saturating_sub(note.len() + hint.len()),
    );
    let message = format!("{head}{note}{hint}");
    if message.trim().is_empty() {
        return format!("{subject} reported a failure without a diagnosis");
    }
    message
}

/// The last few non-empty lines of a run's output, without progress noise or the JSON answer.
fn failure_tail(output: &str) -> String {
    const LINES: usize = 8;
    let lines: Vec<&str> = output
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('[') && !line.starts_with("(node:"))
        .filter(|line| !line.starts_with('{'))
        .filter(|line| !line.starts_with(SPURIOUS))
        .collect();
    lines[lines.len().saturating_sub(LINES)..].join("\n")
}

/// What the renderer prints on a composition whose folder has no `index.html` even when it rendered
/// the file it was told to — a line that reads as the cause of a failure it had nothing to do with.
/// This tool resolves the project itself.
const SPURIOUS: &str = "No composition found in ";

/// A failure the renderer reported after it had already written the file. The message is kept apart
/// so a failure both shapes name is not said twice ([`delivery_notes`]).
struct PostWrite {
    message: String,
    sentence: String,
}

fn late_failure(output: &str) -> Option<PostWrite> {
    /// The vendor's wordings for "after the result was delivered", and where its message starts.
    const MARKERS: [&str; 2] = [
        "failed (render already succeeded): ",
        "delivered its result): ",
    ];
    let line = output
        .lines()
        .rev()
        .find(|line| MARKERS.iter().any(|marker| line.contains(marker)))?;
    let rest = MARKERS.iter().find_map(|marker| line.split_once(marker))?.1;
    let message = one_line(&without_remedies(rest));
    if message.is_empty() {
        return None;
    }
    Some(PostWrite {
        sentence: format!(
            "the file was written; a step after the render failed: {}",
            crate::util::cut_bytes(&message, NOTE_BUDGET_BYTES)
        ),
        message,
    })
}

/// The separators a clause of the vendor's text ends at; `" ("` opens a parenthetical
/// ([`parenthetical_end`]).
const CLAUSE_ENDS: [&str; 7] = [". ", "; ", ", ", " — ", " - ", ": ", " ("];

/// What a dropped clause's junction may leave at either end, trimmed only where one was removed.
const SEPARATORS: [char; 6] = [' ', ';', ',', ':', '—', '-'];

/// The openers of a clause that conditions what follows, so the comma behind it is not a boundary.
const CONDITIONALS: [&str; 3] = ["if ", "when ", "unless "];

/// The words making `hyperframes <word>` a command line rather than the product's name in a
/// sentence. The vendor CLI is not reachable as a command — every capability goes through this
/// tool — so a hint naming one still sends the reader nowhere. The list is the root of the CLI as
/// HyperFrames 0.10.49 published it.
const VENDOR_COMMANDS: [&str; 58] = [
    "add",
    "audio",
    "auth",
    "auto",
    "beats",
    "benchmark",
    "billing",
    "browser",
    "capture",
    "catalog",
    "catch-up",
    "check",
    "clean",
    "cloud",
    "cloudrun",
    "compare",
    "compositions",
    "diff",
    "docs",
    "doctor",
    "events",
    "feedback",
    "figma",
    "grade-compare",
    "history",
    "info",
    "init",
    "inspect",
    "keyframes",
    "lambda",
    "layout",
    "lint",
    "measure",
    "media-treatment",
    "media-use",
    "memory",
    "models",
    "normalize-audio",
    "open",
    "play",
    "present",
    "preview",
    "publish",
    "remove-background",
    "render",
    "reverse",
    "share",
    "skills",
    "snapshot",
    "telemetry",
    "templates",
    "timeline",
    "transcribe",
    "tts",
    "update",
    "upgrade",
    "usage",
    "validate",
];

const KNOB_LINES: [&str; 2] = ["env:", "cli:"];

const INSTRUCTIONS: [&str; 6] = [
    "install ",
    "please ",
    "reinstall ",
    "run ",
    "try ",
    "scaffold ",
];

const REMEDIES: [&str; 10] = [
    "apt install",
    "apt-get install",
    "brew install",
    "bun add",
    "bunx ",
    "npm i",
    "npx ",
    "pip install",
    "yarn add",
    "--docker",
];

/// `text` without the vendor's instructions, one clause at a time ([`is_advice`]) — a description
/// of what happened is never filtered.
fn without_remedies(text: &str) -> String {
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .filter_map(without_advice)
        .collect::<Vec<_>>()
        .join("\n")
}

/// One line without the instruction clauses, their separators going with them: a hint that says
/// what is wrong and then suggests a container keeps the diagnosis. A parenthetical goes only as a
/// whole.
///
/// A line left with nothing but instructions is answered whole (`Some(line)` for the mixed case,
/// `None` when every clause was advice). Only a clause actually dropped takes punctuation.
fn without_advice(line: &str) -> Option<String> {
    let beginning = line.trim_start().to_ascii_lowercase();
    if KNOB_LINES.iter().any(|knob| beginning.starts_with(knob)) {
        return None;
    }
    let mut kept = String::new();
    let mut gap = false;
    let mut dropped = false;
    let mut start = 0;
    let mut from = 0;
    while let Some((at, end)) = next_clause_end(line, from) {
        if end == " (" {
            match parenthetical_end(line, at) {
                Some(close) if is_advice(&line[at + end.len()..close]) => {
                    dropped = true;
                    if !is_advice(&line[start..at]) {
                        join_kept(&mut kept, &mut gap, &line[start..at]);
                    }
                    gap = true;
                    start = close + 1;
                    from = start;
                }
                kept_parenthetical => {
                    from = kept_parenthetical.map_or(at + end.len(), |close| close + 1);
                }
            }
            continue;
        }
        from = at + end.len();
        if (end == ", " && is_conditional(&line[start..at]))
            || (end == ": " && is_cue(&line[start..at]))
        {
            continue;
        }
        if is_advice(&line[start..at]) {
            dropped = true;
            gap = true;
        } else {
            join_kept(&mut kept, &mut gap, &line[start..at + end.len()]);
        }
        start = at + end.len();
    }
    if is_advice(&line[start..]) {
        dropped = true;
        gap = true;
    } else {
        join_kept(&mut kept, &mut gap, &line[start..]);
    }
    if !dropped {
        return Some(line.to_string());
    }
    // A separator is trimmed only where a dropped clause left it: the punctuation of a kept
    // sentence is the sentence's own.
    let kept = if gap {
        kept.trim_end_matches(SEPARATORS)
    } else {
        kept.trim()
    };
    if kept.is_empty() {
        // Every clause was an instruction — unless the line only carries one inside a sentence the
        // filter could not split, where the printed line is the only answer.
        let opened = opening(line);
        return (!opens_as_instruction(&opened) && !cites_vendor_reference(&opened))
            .then(|| line.to_string());
    }
    // What is left must read as the vendor's own line, not a piece of one: an unbalanced bracket
    // means a clause inside a parenthesis was dropped.
    if is_fragment(kept) || !balanced(kept) {
        return Some(line.to_string());
    }
    Some(kept.to_string())
}

/// Append `text` to what a line keeps; the space a dropped clause took is put back before a word.
fn join_kept(kept: &mut String, gap: &mut bool, text: &str) {
    let text = if *gap {
        text.trim_start_matches(SEPARATORS)
    } else {
        text
    };
    if text.is_empty() {
        return;
    }
    let word_ends = |kept: &str| {
        kept.ends_with(|c: char| c.is_alphanumeric() || matches!(c, ')' | '"' | '\'' | '`'))
    };
    let word_begins = |text: &str| {
        text.starts_with(|c: char| c.is_alphanumeric() || matches!(c, '(' | '"' | '\'' | '`'))
    };
    if *gap && word_ends(kept) && word_begins(text) {
        kept.push(' ');
    }
    kept.push_str(text);
    *gap = false;
}

fn balanced(text: &str) -> bool {
    let mut depth = 0_u32;
    for character in text.chars() {
        match character {
            '(' => depth += 1,
            ')' => match depth.checked_sub(1) {
                Some(shallower) => depth = shallower,
                None => return false,
            },
            _ => {}
        }
    }
    depth == 0
}

fn is_fragment(left: &str) -> bool {
    const CONNECTORS: [&str; 13] = [
        "and", "or", "but", "then", "with", "to", "for", "the", "run", "try", "use", "install",
        "via",
    ];
    left.split_whitespace()
        .next_back()
        .map(|word| word.to_ascii_lowercase().trim_end_matches(',').to_string())
        .is_some_and(|word| CONNECTORS.contains(&word.as_str()))
}

/// Whether a clause is only a cue for what follows — `Run: …`, `Try: …` — so the colon behind it
/// is not a boundary.
fn is_cue(clause: &str) -> bool {
    const CUES: [&str; 5] = ["run", "try", "use", "install", "hint"];
    let clause = clause.trim().to_ascii_lowercase();
    CUES.contains(&clause.as_str())
}

fn is_conditional(clause: &str) -> bool {
    let clause = clause.trim_start().to_ascii_lowercase();
    CONDITIONALS.iter().any(|opener| clause.starts_with(opener))
}

/// The first clause boundary at or after `from`, and the separator it is.
fn next_clause_end(line: &str, from: usize) -> Option<(usize, &'static str)> {
    CLAUSE_ENDS
        .iter()
        .filter_map(|end| line[from..].find(end).map(|at| (from + at, *end)))
        .min_by_key(|(at, _)| *at)
}

/// Where the parenthetical opened at `at` closes, `None` when the line never closes it.
fn parenthetical_end(line: &str, at: usize) -> Option<usize> {
    let opened = at + " (".len();
    line[opened..].find(')').map(|close| opened + close)
}

/// Whether one clause is an instruction — it tells the reader to run or install something. A clause
/// that describes what happened is kept, even one mentioning an install.
fn is_advice(clause: &str) -> bool {
    let clause = opening(clause);
    opens_as_instruction(&clause) || carries_remedy(&clause) || cites_vendor_reference(&clause)
}

/// A pointer to the vendor's skill references, which the product never installs.
fn cites_vendor_reference(clause: &str) -> bool {
    clause.starts_with("see ") && clause.contains("references/")
}

/// Whether text opens as an instruction: the verbs a reader is told to act on, or a vendor command
/// line. Positional, unlike [`carries_remedy`].
fn opens_as_instruction(clause: &str) -> bool {
    INSTRUCTIONS.iter().any(|opener| clause.starts_with(opener))
        || REMEDIES.iter().any(|runner| clause.starts_with(runner))
        || opens_with_command(clause)
}

/// Whether text carries a runner that fetches something. A remedy is a command, so it counts only
/// where its own word ends: `npm i` is an instruction, `npm install` names the vendor's installer.
fn carries_remedy(clause: &str) -> bool {
    REMEDIES.iter().any(|remedy| {
        clause.match_indices(remedy).any(|(at, _)| {
            remedy.ends_with(' ')
                || clause[at + remedy.len()..]
                    .chars()
                    .next()
                    .is_none_or(|next| !next.is_ascii_alphanumeric())
        })
    })
}

/// A clause as an instruction reads it: lowercased, its leading conjunction or condition aside.
fn opening(clause: &str) -> String {
    let clause = clause
        .trim()
        .trim_start_matches(['(', '`', ' '])
        .to_ascii_lowercase();
    let mut clause = strip_connectors(clause);
    if let Some((cue, instruction)) = clause.split_once(": ")
        && is_cue(cue)
    {
        clause = strip_connectors(instruction.to_string());
    }
    if CONDITIONALS.iter().any(|opener| clause.starts_with(opener))
        && let Some((_, consequence)) = clause.split_once(", ")
    {
        clause = strip_connectors(consequence.to_string());
    }
    clause
}

fn strip_connectors(mut clause: String) -> String {
    'outer: loop {
        for connector in ["or ", "and ", "then ", "so "] {
            if let Some(rest) = clause.strip_prefix(connector) {
                clause = rest.to_string();
                continue 'outer;
            }
        }
        return clause;
    }
}

fn opens_with_command(clause: &str) -> bool {
    let Some(rest) = clause.strip_prefix("hyperframes ") else {
        return false;
    };
    let word: String = rest
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '-')
        .collect();
    VENDOR_COMMANDS.contains(&word.as_str())
}

/// How much of a failure message an agent is handed: enough to act on, short enough to stay one
/// message.
const MESSAGE_BUDGET_BYTES: usize = 1200;

/// How much of that budget the vendor's `hint` may take: it outranks the message but leaves room
/// for the code and the first line of what went wrong.
const HINT_BUDGET_BYTES: usize = 800;

const NOTE_BUDGET_BYTES: usize = 400;

/// The boot task: bring an installed copy to the newest npm release. Nothing is installed when the
/// tool has never been used, and a failure never invalidates the working copy.
pub async fn refresh_on_start() {
    install::refresh_on_start().await;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn failed(output: &str) -> ProgramOutcome {
        ProgramOutcome {
            success: false,
            detail: "exit status 1".to_string(),
            output: output.to_string(),
            has_output: true,
            stop: None,
        }
    }

    /// A sweep of our own directory must not take a download in flight with it: the window is the
    /// age of the tree, and a tree a swap set aside goes at once.
    ///
    /// Unix-only: backdating a directory's mtime needs a `File` on it, which Windows does not open.
    #[cfg(unix)]
    #[test]
    fn a_sweep_takes_the_abandoned_scratch_and_the_aside_and_leaves_the_live_one() {
        let dir = tempfile::tempdir().unwrap();
        for name in [".install-live", ".install-dead", "node_modules.old"] {
            std::fs::create_dir_all(dir.path().join(name)).unwrap();
        }
        let dead = std::fs::File::open(dir.path().join(".install-dead")).unwrap();
        dead.set_times(
            std::fs::FileTimes::new().set_modified(
                std::time::SystemTime::now() - STALE_SCRATCH - Duration::from_mins(1),
            ),
        )
        .unwrap();

        reclaim_scratch(dir.path());
        reclaim_aside(dir.path());

        assert!(
            dir.path().join(".install-live").exists(),
            "a download in flight is not ours to remove"
        );
        assert!(
            !dir.path().join(".install-dead").exists(),
            "an abandoned scratch tree goes"
        );
        assert!(
            !dir.path().join("node_modules.old").exists(),
            "a tree a swap set aside goes with it, whatever it was called"
        );
    }

    #[test]
    fn a_failure_envelope_is_not_read_as_a_clean_report() {
        // What the vendor prints when check cannot run at all: zeroed report fields beside an
        // `error`. Read as a report, it would say "no problems found in 0 files" right before a
        // failing render.
        let output = "{\n  \"ok\": false,\n  \"error\": {\"code\": \"runtime_error\", \
                      \"message\": \"No composition found in /w\"},\n  \"findings\": [],\n  \
                      \"errorCount\": 0,\n  \"warningCount\": 0,\n  \"infoCount\": 0,\n  \
                      \"filesScanned\": 0\n}\n";
        assert!(check_report(output).is_none(), "got: {output}");
        let message = run_failure(&failed(output), "the check", None);
        assert!(
            message.starts_with("runtime_error: No composition found in /w"),
            "got: {message}"
        );
    }

    #[test]
    fn the_file_decides_the_render_not_the_run() {
        let unplayable = Path::new("/work/clip.mp4");
        let run = failed("");
        let plays = || {
            Artifact::Plays(Video {
                duration: Duration::from_secs(6),
                size: (1920, 1080),
            })
        };

        let delivered =
            render_verdict(plays(), &run, unplayable).expect("a playable file is a result");
        assert!(
            delivered
                .notes
                .is_some_and(|note| note.contains("exit status 1")),
            "a bad run is noted beside the file it did produce"
        );
        assert_eq!(
            delivered.info.expect("the facts are kept").size,
            (1920, 1080)
        );

        let complained = failed(
            "  [hyperframes] Post-render step 'history' failed (render already succeeded): \
             history.json could not be written\n",
        );
        let delivered = render_verdict(plays(), &complained, unplayable).expect("the file stands");
        assert!(
            delivered.notes.unwrap().contains("history.json"),
            "the note names what failed after the write"
        );

        let delivered = render_verdict(
            Artifact::Unchecked("the probe did not finish in time".to_string()),
            &complained,
            unplayable,
        )
        .expect("a file the machine cannot judge is kept");
        assert!(delivered.info.is_none());
        let note = delivered.notes.expect("the note names what happened");
        assert!(note.contains("history.json"), "got: {note}");
        assert!(
            note.contains("could not check the file"),
            "the note says the file went unchecked: {note}"
        );

        assert_eq!(
            render_verdict(Artifact::Unplayable, &run, unplayable).unwrap_err(),
            "the render failed: exit status 1"
        );
    }

    #[test]
    fn the_filter_never_damages_what_it_keeps() {
        const WORDS: [&str; 28] = [
            "run",
            "hyperframes",
            "doctor",
            "npx",
            "install",
            "the",
            "page",
            "threw",
            "exit",
            "Failed",
            "render",
            "Try",
            "see",
            "docs",
            "retry",
            "asset",
            "check",
            "and",
            "if",
            "clip.mp4",
            "preview,",
            "then",
            "again.",
            ";",
            ":",
            "(",
            ")",
            "exit)",
        ];
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..500 {
            let mut line = String::new();
            for _ in 0..=next() % 10 {
                let word = WORDS[usize::try_from(next() % WORDS.len() as u64).unwrap_or_default()];
                line.push_str(if line.is_empty() { "" } else { " " });
                line.push_str(word);
            }
            let starting_balanced = balanced(&line);
            for kept in without_remedies(&line).lines() {
                assert!(
                    !starting_balanced || balanced(kept) || kept == line,
                    "unbalanced from {line:?}: {kept:?}"
                );
                for word in kept
                    .split(|c: char| !c.is_alphanumeric())
                    .filter(|word| word.len() > 1)
                {
                    assert!(
                        line.contains(word),
                        "invented {word:?} from {line:?}: {kept:?}"
                    );
                }
            }
        }
    }

    /// The budget is spent in the order a reader needs the facts: the machine-side note and the
    /// hint come before the vendor's prose is cut, and its container suggestion — advice this
    /// product never gives — is dropped however long the message runs.
    #[test]
    fn the_note_and_the_hint_are_paid_for_before_the_prose_is_cut() {
        let prose = "prose ".repeat(400);

        let output = format!(
            "{{\"ok\":false,\"error\":{{\"code\":\"runtime_error\",\"message\":\"{prose}\
             MP4 H.264 encoder unavailable\"}}}}\n",
        );
        let message = run_failure(&failed(&output), RENDER, None);
        assert!(message.contains("machine-side gap"), "got: {message}");
        assert!(
            message.len() <= MESSAGE_BUDGET_BYTES + '…'.len_utf8(),
            "got {} bytes",
            message.len()
        );

        let output = format!(
            "{{\"ok\":false,\"error\":{{\"code\":\"runtime_error\",\"message\":\"{prose}\",\
             \"hint\":\"compositions/scene.html:42 — intro is not defined. \
             Try --docker for containerized rendering\"}}}}\n",
        );
        let message = run_failure(&failed(&output), RENDER, None);
        assert!(
            message.starts_with("runtime_error: prose"),
            "the code and message still lead: {message}"
        );
        assert!(
            message.contains("hint: compositions/scene.html:42"),
            "got: {message}"
        );
        assert!(!message.contains("--docker"), "got: {message}");
        assert!(
            message.len() <= MESSAGE_BUDGET_BYTES + '…'.len_utf8(),
            "got {} bytes",
            message.len()
        );
    }

    #[test]
    fn a_check_report_sums_every_section_and_keeps_the_findings() {
        let output = r##"{"ok":false,"strict":false,"browserSkipped":false,
          "lint":{"ok":false,"errorCount":1,"warningCount":1,"infoCount":0,"filesScanned":2,
            "findings":[{"code":"root_missing_dimensions","severity":"error","message":"Missing dimensions. Run npx hyperframes init; see references/review.md.","sourceFile":"index.html","line":4,"fixHint":"Set data-width."}]},
          "runtime":{"ok":false,"errorCount":1,"warningCount":0,"infoCount":0,
            "findings":[{"code":"runtime_error","severity":"error","message":"Page threw","selector":"#root","sourceFile":"compositions/scene.html","time":1.5,"fixHint":"Fix the script."}]},
          "layout":{"ok":true,"errorCount":0,"warningCount":2,"infoCount":1,"findings":[]},
          "motion":{"ok":true,"errorCount":0,"warningCount":0,"infoCount":0,"findings":[]},
          "contrast":{"ok":true,"errorCount":0,"warningCount":0,"infoCount":0,"findings":[]},
          "craft":{"ok":true,"errorCount":0,"warningCount":1,"infoCount":0,"findings":[]},
          "audio":{"ok":true,"errorCount":0,"warningCount":0,"infoCount":0,"findings":[]}}
        "##;
        let report = check_report(output).expect("parsed");
        assert_eq!(report.errors, 2);
        assert_eq!(report.warnings, 4);
        assert_eq!(report.infos, 1);
        assert_eq!(report.files, 2);
        assert!(!report.browser_skipped);
        assert_eq!(report.findings.len(), 2);
        assert_eq!(report.findings[0].code, "root_missing_dimensions");
        assert_eq!(report.findings[0].file.as_deref(), Some("index.html"));
        assert_eq!(report.findings[0].line, Some(4));
        assert!(!report.findings[0].message.contains("npx"));
        assert!(!report.findings[0].message.contains("references/"));
        assert_eq!(report.findings[0].fix.as_deref(), Some("Set data-width."));
        assert_eq!(
            report.findings[1].file.as_deref(),
            Some("compositions/scene.html")
        );
        assert_eq!(report.findings[1].fix.as_deref(), Some("Fix the script."));
    }

    #[test]
    fn a_skipped_browser_check_is_reported_not_read_as_clean() {
        let output = r#"{"ok":false,"strict":false,"browserSkipped":true,
          "lint":{"ok":false,"errorCount":1,"warningCount":0,"infoCount":0,"filesScanned":1,"findings":[]}}"#;
        let report = check_report(output).expect("parsed");
        assert!(report.browser_skipped);
        assert_eq!(report.errors, 1);
        assert_eq!(report.files, 1);
    }

    #[test]
    fn render_args_carry_every_control_in_a_stable_order() {
        let variables = serde_json::json!({"title": "Q4 Report", "theme": "dark"});
        let request = RenderRequest {
            project: Path::new("/work/project"),
            composition: Some("compositions/intro.html"),
            output: Path::new("/work/out/clip.mp4"),
            controls: RenderControls {
                format: Format::Mp4,
                quality: Quality::High,
                fps: Some("30000/1001"),
                resolution: None,
                video_bitrate: Some("10M"),
                crf: None,
                prores_profile: Some("hq"),
                keyframe_interval: Some(2.5),
                max_bitrate: Some("8M"),
                buffer_size: Some("16M"),
                chroma_subsampling: Some("444"),
                page_motion_blur: false,
                workers: Some("4"),
                hdr: false,
                sdr: true,
                variables: Some(&variables),
            },
        };
        let args = render_args(Path::new("/vendor/hyperframes.mjs"), &request);
        let head: Vec<&str> = args[..7].iter().map(String::as_str).collect();
        assert_eq!(
            head,
            vec![
                "/vendor/hyperframes.mjs",
                "render",
                "/work/project",
                "-c",
                "compositions/intro.html",
                "-o",
                "/work/out/clip.mp4",
            ]
        );
        let position = |flag: &str| {
            args.iter()
                .position(|argument| argument == flag)
                .unwrap_or_else(|| panic!("missing {flag} in {args:?}"))
        };
        let expected = [
            "--format",
            "--quality",
            "--fps",
            "--video-bitrate",
            "--prores-profile",
            "--keyframe-interval",
            "--max-bitrate",
            "--buffer-size",
            "--chroma-subsampling",
            "--page-motion-blur",
            "--workers",
            "--sdr",
            "--variables",
            "--experimental-fast-capture=false",
            "--json",
        ];
        let positions: Vec<usize> = expected.iter().map(|flag| position(flag)).collect();
        assert!(
            positions.windows(2).all(|pair| pair[0] < pair[1]),
            "stable order: {positions:?}"
        );
        assert_eq!(
            args[position("--quality") + 1],
            "high",
            "quality passes its own spelling through"
        );
        assert_eq!(args[position("--page-motion-blur") + 1], "off");
        assert_eq!(args[position("--variables") + 1], variables.to_string());
        assert_eq!(
            args.last().map(String::as_str),
            Some("--json"),
            "the JSON flag closes the vector"
        );
    }

    #[test]
    fn transcript_text_reads_the_renderers_normalized_words() {
        let normalized = r#"[{"id":"w0","text":"One","start":0.0,"end":0.4},{"id":"w1","text":"two.","start":0.4,"end":0.8}]"#;
        assert_eq!(transcript_text(normalized).as_deref(), Some("One two."));
        let summary = serde_json::json!({
            "wordCount": 3,
            "durationSeconds": 4.0,
            "engine": "whisper",
            "detectedLanguage": "en"
        });
        let answer = compose_transcript(&summary, normalized);
        assert!(
            answer.starts_with(
                "Transcribed 3 words, 4.0 s, engine whisper, language en.\n\nOne two."
            ),
            "got: {answer}"
        );
        assert!(
            compose_transcript(&summary, "[]").ends_with("(no speech detected)"),
            "an empty transcript says so"
        );
    }

    #[tokio::test]
    async fn standalone_project_copies_the_file_and_its_siblings() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("scene.html"), "<div>scene</div>").unwrap();
        std::fs::write(dir.path().join("logo.png"), b"png").unwrap();
        std::fs::create_dir_all(dir.path().join(".hyperframes")).unwrap();
        let project = standalone_project(&dir.path().join("scene.html"))
            .await
            .unwrap();
        assert_eq!(
            std::fs::read_to_string(project.path().join("index.html")).unwrap(),
            "<div>scene</div>"
        );
        assert_eq!(
            std::fs::read(project.path().join("logo.png")).unwrap(),
            b"png"
        );
        assert!(
            !std::fs::symlink_metadata(project.path().join("logo.png"))
                .unwrap()
                .file_type()
                .is_symlink(),
            "a sibling is a real copy so the vendor accepts its realpath"
        );
        assert!(!project.path().join(".hyperframes").exists());
        assert!(!project.path().join("scene.html").exists());
    }

    #[tokio::test]
    async fn standalone_project_skips_symlinks_and_heavy_folders() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("scene.html"), "<div>scene</div>").unwrap();
        std::fs::create_dir_all(dir.path().join("target")).unwrap();
        std::fs::write(dir.path().join("target/big"), b"x").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(dir.path(), dir.path().join("loop")).unwrap();
        let project = standalone_project(&dir.path().join("scene.html"))
            .await
            .unwrap();
        assert!(!project.path().join("target").exists());
        #[cfg(unix)]
        assert!(!project.path().join("loop").exists());
    }

    #[tokio::test]
    async fn copy_project_refuses_a_copy_over_the_budget() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("index.html"), "x").unwrap();
        let big = std::fs::File::create(dir.path().join("big.bin")).unwrap();
        big.set_len(MAX_PROJECT_COPY_BYTES + 1).unwrap();
        let error = copy_project(dir.path()).await.unwrap_err();
        assert!(error.contains("would exceed"), "{error}");
    }
}
