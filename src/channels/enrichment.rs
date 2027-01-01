//! Channel message enrichment: transforms a [`ChannelMessage`]'s content before the agent pipeline
//! — media markers, link enrichment, file operations.
//!
//! **Containment**: every local read, copy and delete is scoped to the message's own staging
//! directories ([`ChannelMessage::attachment_dirs`], one per message, several for a merged album).
//! A marker naming anything outside them — another chat's attachment, a hand-typed one, a message
//! owning no directory — is inert text: IMAGE/AUDIO/VIDEO degrade to a plain annotation and
//! `[FILE:…]` stays verbatim, so nothing is read, copied or deleted. The desktop composer stages
//! attachments the same way (`gui::attachment`), so a GUI message is enriched exactly like one a
//! transport produced.

use crate::channels::ChannelMessage;
use crate::channels::contract::media_target::{self, MediaTarget};
use crate::channels::{MEDIA_MARKER_RE, MediaMarkerKind, parse_media_marker};
use crate::document::{DocOutcome, INLINE_TEXT_MAX_CHARS, Request, convert_document_file};
use crate::tools::chrome::ChromeTool;
use crate::util::{ModelText, file_name_or_path, is_http_url};
use regex::Regex;
use std::collections::HashSet;
use std::fmt::Write;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// http(s) URLs, up to whitespace, angle brackets or quotes.
static URL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"https?://[^\s<>"']+"#).expect("URL regex must compile"));

/// Link-enricher session counter; the `link-enricher-` prefix is load-bearing
/// (`is_mahbot_session_name` sweeps only sessions starting with it), and unique suffixes keep
/// concurrent runs from sharing a session.
static LINK_ENRICHER_SEQ: AtomicU64 = AtomicU64::new(0);

/// Opens a transcribed message; the role prompts read it as "transcribed from the user's voice".
const AUDIO_ICON: &str = "🔊✍️";

/// An untranscribed recording, in words: the prompts key "transcribed" off [`AUDIO_ICON`], and it
/// carries no `[AUDIO:…]` shape — that grammar is the media markers' own.
const AUDIO_UNTRANSCRIBED: &str = "[Audio could not be transcribed]";

/// What the user is told when a recording could not be transcribed and its copy was kept.
const TRANSCRIPTION_FAILED_SAVED: &str =
    "The voice message could not be transcribed. The recording was saved.";

/// What the user is told when neither the transcript nor a saved copy exists.
const TRANSCRIPTION_FAILED_UNSAVED: &str =
    "The voice message could not be transcribed. The recording could not be saved.";

/// The one definition of the marked-transcript form: it reads the same however it arrived.
#[must_use]
pub(crate) fn marked_transcript(text: &str) -> String {
    format!("{AUDIO_ICON} {text}")
}

/// What one recording turned into.
enum AudioTranscription {
    Words(String),
    Empty,
    Failed,
}

impl AudioTranscription {
    /// The transcript annotation and the user notice, given whether the recording was saved.
    fn resolve(self, saved: bool) -> (Option<String>, Option<String>) {
        match self {
            Self::Words(text) => (Some(text), None),
            Self::Empty => (None, None),
            Self::Failed => (
                None,
                Some(
                    if saved {
                        TRANSCRIPTION_FAILED_SAVED
                    } else {
                        TRANSCRIPTION_FAILED_UNSAVED
                    }
                    .to_string(),
                ),
            ),
        }
    }
}

/// A transcription currently running on the head, so voice availability reports it.
static TRANSCRIBING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Whether any audio or voice transcription is running on the head.
#[must_use]
pub(crate) fn is_transcribing() -> bool {
    TRANSCRIBING.load(std::sync::atomic::Ordering::Acquire) > 0
}

pub(crate) struct TranscribingGuard;

impl TranscribingGuard {
    pub(crate) fn begin() -> Self {
        TRANSCRIBING.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        crate::runtime_events::publish_voice();
        Self
    }
}

impl Drop for TranscribingGuard {
    fn drop(&mut self) {
        TRANSCRIBING.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        crate::runtime_events::publish_voice();
    }
}

/// One recording into words; logs why a failure happened.
async fn transcribe_audio_marker(path: &std::path::Path) -> AudioTranscription {
    let _guard = TranscribingGuard::begin();
    // The 10-minute engine bound: attached audio can be arbitrarily long.
    match crate::speech::transcribe_file_async(path, crate::speech::INFERENCE_TIMEOUT).await {
        Ok(text) => {
            let text = text.trim();
            if text.is_empty() {
                tracing::debug!("Local audio transcription produced no words");
                AudioTranscription::Empty
            } else {
                tracing::debug!("Local audio transcription succeeded");
                AudioTranscription::Words(marked_transcript(text))
            }
        }
        Err(e) => {
            crate::speech::warn_transcription_failure("Local audio transcription", &e);
            AudioTranscription::Failed
        }
    }
}

/// Whether `path` exceeds the transport's `bound` for whole-file reads.
async fn too_large_to_process(path: &std::path::Path, bound: u64) -> bool {
    tokio::fs::metadata(path)
        .await
        .is_ok_and(|meta| meta.len() > bound)
}

struct SavedMedia {
    annotation: String,
    dest: std::path::PathBuf,
}

/// Copy a media file into `uploads/` (or `uploads/<subdir>/`) as `upload_<millis>.<ext>`; `None`
/// on failure. The source's extension is kept; `fallback_ext` names one only where the source has
/// none, so a recording passes `None` and an unknown container is not renamed to one it is not.
async fn save_media_to_workspace(
    media_path: &std::path::Path,
    uploads_dir: Option<&std::path::Path>,
    label: &str,
    fallback_ext: Option<&str>,
    subdir: Option<&str>,
) -> Option<SavedMedia> {
    let dir = uploads_dir?;
    let dir = match subdir {
        Some(subdir) => dir.join(subdir),
        None => dir.to_path_buf(),
    };
    let millis = crate::util::unix_millis();
    let name = match media_path
        .extension()
        .and_then(|e| e.to_str())
        .or(fallback_ext)
    {
        Some(ext) => format!("upload_{millis}.{ext}"),
        None => format!("upload_{millis}"),
    };
    let dest = copy_to_uploads(media_path, &dir, &name).await?;
    Some(SavedMedia {
        annotation: format!("[Saved {label}: {}]", dest.display()),
        dest,
    })
}

/// Copy `src` to `dir`/`name`; `None` on failure. The stored name is neutralized so no path
/// component can carry a marker `]`, a separator or frame angle brackets into model text.
async fn copy_to_uploads(
    src: &std::path::Path,
    dir: &std::path::Path,
    name: &str,
) -> Option<std::path::PathBuf> {
    if let Err(e) = tokio::fs::create_dir_all(dir).await {
        tracing::warn!(
            dir = %dir.display(),
            error = %e,
            "Failed to create the workspace uploads dir"
        );
        return None;
    }
    let name = crate::util::neutralized_name(name);
    let (mut dest, path) = match crate::util::create_unique_file(dir, &name).await {
        Ok(handle) => handle,
        Err(e) => {
            tracing::warn!(
                dir = %dir.display(),
                error = %e,
                "Failed to create a file in the workspace uploads dir"
            );
            return None;
        }
    };
    let copied = async {
        let mut source = tokio::fs::File::open(src).await?;
        tokio::io::copy(&mut source, &mut dest).await?;
        Ok::<_, std::io::Error>(())
    }
    .await;
    if let Err(e) = copied {
        tracing::warn!(
            path = %src.display(),
            error = %e,
            "Failed to copy a file into the workspace uploads dir"
        );
        let _ = tokio::fs::remove_file(&path).await;
        return None;
    }
    Some(path)
}

enum ImageAction {
    /// The marker is unchanged — an HTTP/HTTPS URL has no local file.
    Keep,
    /// `delete_temp`: the source was consumed from this message's attachments.
    Replace {
        /// The model's marker: `[IMAGE:data:…]` (or a trusted annotation when out of scope).
        replacement: ModelText,
        /// The bubble's marker: the durable workspace copy's path when the copy exists, so a
        /// surface renders the picture without an unbounded data URI.
        display_replacement: String,
        upload_annotation: Option<String>,
        /// The workspace copy made for this message, if any.
        created: Option<std::path::PathBuf>,
        delete_temp: bool,
    },
    /// The target is not a decodable local raster. Each caller phrases its own note — a typed
    /// marker reads as an invalid image reference, a document-extracted image as a converter note
    /// about the page, whose path is a temp artifact that must never reach model-visible content.
    /// `delete_temp` is set when the file was in this message's inbound attachments.
    Invalid { delete_temp: bool },
}

/// A data-URI under the encoded-payload cap; over-cap re-encodes, then fails closed.
async fn bounded_image_data_uri(path: &std::path::Path) -> anyhow::Result<String> {
    let uri = crate::util::local_image_to_data_uri(path).await?;
    if uri.len() <= media_target::MAX_DATA_URI_ENCODED_BYTES {
        return Ok(uri);
    }
    tracing::warn!(path = %path.display(), "image data-URI exceeds the encoded-payload cap — re-encoding to a bounded JPEG");
    let reencoded = crate::util::local_image_to_compressed_data_uri_with_meta(path)
        .await?
        .data_uri;
    if reencoded.len() <= media_target::MAX_DATA_URI_ENCODED_BYTES {
        Ok(reencoded)
    } else {
        Err(anyhow::Error::msg(
            "image exceeds the compressed data-URI cap",
        ))
    }
}

/// Handle an IMAGE marker; `delete_temp` says whether the source may be cleaned up.
async fn handle_image(
    path: &str,
    path_obj: &std::path::Path,
    uploads_dir: Option<&std::path::Path>,
    staging_dirs: &[String],
) -> ImageAction {
    if media_target::is_valid_remote_url(path) {
        return ImageAction::Keep;
    }

    if !path_obj.is_file() {
        tracing::warn!(%path, "Image file not found for enrichment");
        return ImageAction::Invalid { delete_temp: false };
    }

    // Containment: only this message's own attachment may be touched.
    if !crate::staging::is_staged(path_obj, staging_dirs).await {
        tracing::warn!(%path, "Image path outside this message's inbound attachments — annotating without copy");
        let replacement = annotated("[Image attached: ", file_name_or_path(path), "]");
        let display_replacement = replacement.plain();
        return ImageAction::Replace {
            display_replacement,
            replacement,
            upload_annotation: None,
            created: None,
            delete_temp: false,
        };
    }

    if !matches!(
        crate::util::with_block_in_place(|| media_target::classify_media_image_target(path)),
        MediaTarget::LocalImage
    ) {
        return ImageAction::Invalid { delete_temp: true };
    }

    let data_uri = match bounded_image_data_uri(path_obj).await {
        Ok(data_uri) => data_uri,
        Err(e) => {
            tracing::warn!(%path, error = %e, "Failed to convert image to data URI");
            return ImageAction::Invalid { delete_temp: true };
        }
    };
    let replacement = ModelText::trusted(format!("[IMAGE:{data_uri}]"));
    // The workspace copy waits until the image converts, so a dead file leaves no junk.
    let saved = save_media_to_workspace(path_obj, uploads_dir, "image", Some("png"), None).await;
    let display_replacement = saved.as_ref().map_or_else(
        || replacement.plain(),
        |saved| format!("[IMAGE:{}]", saved.dest.display()),
    );

    ImageAction::Replace {
        replacement,
        display_replacement,
        upload_annotation: saved.as_ref().map(|saved| saved.annotation.clone()),
        created: saved.map(|saved| saved.dest),
        delete_temp: true,
    }
}

/// What one VIDEO marker turned into.
struct VideoAction {
    replacement: ModelText,
    /// The clip's timeline: the model's with pictures, the bubble's without.
    timeline: Option<Annotation>,
    /// The workspace copy made for this message, if any.
    created: Option<std::path::PathBuf>,
}

impl VideoAction {
    fn annotation(replacement: ModelText) -> Self {
        Self {
            replacement,
            timeline: None,
            created: None,
        }
    }
}

async fn handle_video(
    path: &str,
    path_obj: &std::path::Path,
    uploads_dir: Option<&std::path::Path>,
    staging_dirs: &[String],
) -> VideoAction {
    if is_http_url(path) {
        return VideoAction::annotation(annotated("[Video link: ", path, "]"));
    }
    if !path_obj.is_file() {
        tracing::warn!(%path, "Video file not found for enrichment");
        return VideoAction::annotation(annotated(
            "[Invalid video reference: ",
            file_name_or_path(path),
            "]",
        ));
    }
    if !crate::staging::is_staged(path_obj, staging_dirs).await {
        tracing::warn!(%path, "Video path outside this message's inbound attachments — annotating without copy");
        return VideoAction::annotation(annotated(
            "[Video attached: ",
            file_name_or_path(path),
            "]",
        ));
    }
    if let Some(saved) =
        save_media_to_workspace(path_obj, uploads_dir, "video", Some("mp4"), None).await
    {
        // Read the workspace copy, never the temp file.
        let timeline = Some(video_timeline(&saved.dest).await);
        return VideoAction {
            replacement: ModelText::trusted(saved.annotation),
            timeline,
            created: Some(saved.dest),
        };
    }
    // Copy failed: annotate without a timeline.
    VideoAction {
        replacement: annotated("[Video attached: ", file_name_or_path(path), "]"),
        timeline: None,
        created: None,
    }
}

/// The clip's timeline: the text, each picture's frames, then `[IMAGE:]` markers.
async fn video_timeline(path: &std::path::Path) -> Annotation {
    match crate::media::read(path, crate::media::Window::Overview).await {
        Ok(reading) => {
            let (model, attached) = crate::media::inline(&reading).await;
            Annotation {
                display: attached.then_some(reading.text),
                model,
            }
        }
        Err(error) => Annotation::trusted(error.unreadable()),
    }
}

/// One recording marker handled: the saved copy and its transcription, or `None` when the marker is
/// not an inbound staged file. `transcription` is `None` when the file exceeded the processing
/// bound and was kept unread.
struct Recording {
    saved: Option<SavedMedia>,
    transcription: Option<AudioTranscription>,
}

/// Save a staged recording into `uploads/` (or `uploads/<subdir>/`) and transcribe the saved copy.
/// `None` when the marker is not an inbound staged file.
async fn save_and_transcribe_recording(
    path: &str,
    path_obj: &std::path::Path,
    uploads_dir: Option<&std::path::Path>,
    subdir: Option<&str>,
    staging_dirs: &[String],
    processing_bound: Option<u64>,
) -> Option<Recording> {
    if !path_obj.is_file() || !crate::staging::is_staged(path_obj, staging_dirs).await {
        tracing::warn!(
            %path,
            "Recording marker is not an inbound attachment file — annotating without transcription"
        );
        return None;
    }
    let too_large = match processing_bound {
        Some(bound) => too_large_to_process(path_obj, bound).await,
        None => false,
    };
    // Save first: a failed transcription must not take the file.
    let saved = save_media_to_workspace(path_obj, uploads_dir, "audio", None, subdir).await;
    let transcription = if too_large {
        None
    } else {
        let source = saved
            .as_ref()
            .map_or(path_obj, |saved| saved.dest.as_path());
        Some(transcribe_audio_marker(source).await)
    };
    Some(Recording {
        saved,
        transcription,
    })
}

/// The outcome of handling one AUDIO marker.
struct AudioAction {
    annotation: Annotation,
    /// The workspace copy made for this message, if any.
    created: Option<std::path::PathBuf>,
    /// What the user is told, when the recording failed to transcribe.
    notice: Option<String>,
}

/// Handle an AUDIO marker.
async fn handle_audio(
    path: &str,
    path_obj: &std::path::Path,
    uploads_dir: Option<&std::path::Path>,
    staging_dirs: &[String],
    processing_bound: Option<u64>,
) -> AudioAction {
    let Some(Recording {
        saved,
        transcription,
    }) = save_and_transcribe_recording(
        path,
        path_obj,
        uploads_dir,
        None,
        staging_dirs,
        processing_bound,
    )
    .await
    else {
        return AudioAction {
            annotation: Annotation::trusted(AUDIO_UNTRANSCRIBED),
            created: None,
            notice: None,
        };
    };
    let (transcript, notice) = transcription.map_or((None, None), |t| t.resolve(saved.is_some()));
    AudioAction {
        annotation: audio_annotation(saved.as_ref(), transcript),
        created: saved.as_ref().map(|saved| saved.dest.clone()),
        notice,
    }
}

/// The outcome of handling one VOICE marker: a recording saved in `voice-messages`, transcribed,
/// and kept as a media reference in the bubble.
struct VoiceAction {
    /// The bubble text: the durable `[VOICE:…]` reference plus the transcript when there is one.
    display: String,
    /// The model text: the transcript under the saved-location note, or the note alone.
    model: ModelText,
    /// The workspace copy made for this message, if any.
    created: Option<std::path::PathBuf>,
    /// What the user is told when transcription failed.
    notice: Option<String>,
}

/// Handle a VOICE marker: save the recording in the workspace's `voice-messages` folder under
/// uploads, transcribe the saved copy, and keep the recording referenced in the bubble.
async fn handle_voice(
    path: &str,
    path_obj: &std::path::Path,
    uploads_dir: Option<&std::path::Path>,
    staging_dirs: &[String],
    processing_bound: Option<u64>,
) -> VoiceAction {
    let marker = format!("[VOICE:{path}]");
    let Some(Recording {
        saved,
        transcription,
    }) = save_and_transcribe_recording(
        path,
        path_obj,
        uploads_dir,
        Some(crate::users::VOICE_MESSAGES_DIR),
        staging_dirs,
        processing_bound,
    )
    .await
    else {
        return VoiceAction {
            display: marker,
            model: ModelText::trusted(AUDIO_UNTRANSCRIBED),
            created: None,
            notice: None,
        };
    };
    let (transcript, notice) = transcription.map_or((None, None), |t| t.resolve(saved.is_some()));
    let display = match (&saved, &transcript) {
        (Some(saved), Some(text)) => format!("[VOICE:{}]\n\n{text}", saved.dest.display()),
        (Some(saved), None) => format!("[VOICE:{}]", saved.dest.display()),
        (None, Some(text)) => format!("{marker}\n\n{text}"),
        (None, None) => marker,
    };
    VoiceAction {
        display,
        model: audio_annotation(saved.as_ref(), transcript).model,
        created: saved.as_ref().map(|saved| saved.dest.clone()),
        notice,
    }
}

/// What a recording reads as: the model gets the saved location under the transcript, the bubble
/// the transcript alone. The transcript is untrusted; the product's saved-location note is trusted.
fn audio_annotation(saved: Option<&SavedMedia>, transcript: Option<String>) -> Annotation {
    let Some(transcript) = transcript else {
        return match saved {
            Some(saved) => Annotation::trusted(saved.annotation.clone()),
            None => Annotation::trusted(AUDIO_UNTRANSCRIBED),
        };
    };
    let Some(saved) = saved else {
        return Annotation::untrusted(transcript);
    };
    let mut model = ModelText::untrusted(transcript.clone());
    model.push_trusted("\n");
    model.push_trusted(saved.annotation.clone());
    Annotation {
        model,
        display: Some(transcript),
    }
}

/// An inbound attachment under the staging root, or `None` out of scope.
async fn handle_file(
    path: &str,
    path_obj: &std::path::Path,
    uploads_dir: Option<&std::path::Path>,
    staging_dirs: &[String],
    processing_bound: Option<u64>,
    batch: &mut EnrichmentBatch,
) -> Option<ModelText> {
    if !crate::staging::is_staged(path_obj, staging_dirs).await {
        // The vanished-staging-directory shape: the parent fallback needs that directory.
        tracing::warn!(%path, "File path outside this message's inbound attachment — leaving the marker untouched");
        return None;
    }
    let name = file_name_or_path(path);
    if !path_obj.is_file() {
        if path_obj.exists() {
            return Some(file_note_plain(
                name,
                "the attachment is not a regular file",
            ));
        }
        tracing::warn!(%path, "Inbound attachment missing for enrichment");
        return Some(file_note_plain(
            name,
            "could not be retrieved — the downloaded attachment is missing",
        ));
    }
    let not_saved = || file_note_plain(name, "received, not saved to the workspace");
    let Some(uploads_dir) = uploads_dir else {
        // No workspace path: nowhere to copy and no agent to convert.
        return Some(not_saved());
    };

    let copy = copy_to_uploads(path_obj, uploads_dir, name).await;
    let (replacement, saved) = match copy {
        Some(dest) => {
            batch.created.push(dest.clone());
            (
                ModelText::trusted(format!("[FILE:{}]", dest.display())),
                " — open the saved file directly",
            )
        }
        None => (not_saved(), ""),
    };

    // Above the bound the file could only have come through the local Bot API server.
    if let Some(bound) = processing_bound
        && too_large_to_process(path_obj, bound).await
    {
        batch.annotate(file_note_plain(
            name,
            &format!(
                "received but not converted (larger than the {} MB the bot reads \
                 automatically){saved}",
                bound.div_ceil(1024 * 1024)
            ),
        ));
        return Some(replacement);
    }

    // Extracted images go into the attachment's own directory, which IMAGE containment accepts.
    let out_dir = path_obj.parent().unwrap_or(path_obj);
    match convert_document_file(path_obj, name, out_dir, &Request::default()).await {
        DocOutcome::Text {
            text,
            images,
            notes,
            unshown,
            all_page_text_lost,
            page_text,
            ..
        } => {
            // IMAGE runs first: whether one was delivered decides the no-text sentence.
            let delivered =
                deliver_document_images(name, &images, uploads_dir, staging_dirs, batch).await;
            let images_complete = delivered.kept > 0 && delivered.left_out == 0;
            let has_text = !text.trim().is_empty();
            // The reader failed on every page: naming an absence would report a failure.
            if !all_page_text_lost || has_text {
                let (annotation, created) =
                    extracted_text_annotation(uploads_dir, name, &text, images_complete).await;
                batch.annotations.push(annotation);
                if let Some(path) = created {
                    batch.created.push(path);
                }
            }
            for line in &unshown {
                batch.annotate(file_note(name, ModelText::untrusted(line.as_str())));
            }
            for note in notes {
                batch.annotate(file_note(name, ModelText::untrusted(note)));
            }
            if !page_text && !all_page_text_lost && has_text {
                let note = crate::document::no_text_note(images_complete);
                batch.annotate(file_note_plain(name, note));
            }
        }
        DocOutcome::Unreadable { reason } | DocOutcome::Refused { reason } => {
            batch.annotate(file_note(name, ModelText::untrusted(reason)));
        }
        // Unreachable from the request above; exhaustiveness needs the arm.
        DocOutcome::NeedsRange { .. } => {}
        DocOutcome::Unsupported => {
            batch.annotate(file_note_plain(
                name,
                &format!("received but not converted (unsupported format){saved}"),
            ));
        }
    }
    Some(replacement)
}

/// Counters from delivering a document's extracted pictures through the IMAGE pipeline.
struct DeliveredImages {
    /// How many pictures were delivered.
    kept: usize,
    /// How many pictures the document held beyond the limit.
    left_out: usize,
}

async fn deliver_document_images(
    name: &str,
    images: &[std::path::PathBuf],
    uploads_dir: &std::path::Path,
    staging_dirs: &[String],
    batch: &mut EnrichmentBatch,
) -> DeliveredImages {
    let (pictures, left_out) = crate::document::attachable_pictures(images);
    let mut delivered = DeliveredImages { kept: 0, left_out };
    let mut unreadable = 0usize;
    for image in pictures {
        let image_path = image.to_string_lossy().to_string();
        match handle_image(&image_path, image, Some(uploads_dir), staging_dirs).await {
            ImageAction::Keep => delivered.kept += 1,
            ImageAction::Invalid { delete_temp } => {
                // A temp artifact written by this pass, so the note must not name it.
                unreadable += 1;
                if delete_temp {
                    batch.files_to_delete.push(image.clone());
                }
            }
            ImageAction::Replace {
                replacement,
                display_replacement,
                upload_annotation,
                created,
                delete_temp,
            } => {
                delivered.kept += 1;
                batch.appended_markers.push(replacement);
                batch.appended_display_markers.push(display_replacement);
                if let Some(annotation) = upload_annotation {
                    batch.upload_annotations.push(annotation);
                }
                if let Some(path) = created {
                    batch.created.push(path);
                }
                if delete_temp {
                    batch.files_to_delete.push(image.clone());
                }
            }
        }
    }
    if left_out > 0 {
        // Never delivered: this pass's own temp artifact is consumed here.
        batch
            .files_to_delete
            .extend(images[pictures.len()..].iter().cloned());
        batch.annotate(file_note_plain(
            name,
            &format!(
                "{} pictures in the document; {left_out} left out by the {}-picture limit",
                images.len(),
                crate::document::MAX_READ_PICTURES,
            ),
        ));
    }
    if unreadable > 0 {
        batch.annotate(file_note_plain(
            name,
            &format!("{unreadable} extracted image(s) could not be read"),
        ));
    }
    delivered
}

/// Short text is inlined; longer text spills to `<uploads>/<stem>.extracted.txt`. The extracted
/// text is untrusted; the product's framing note is trusted. Returns the annotation and the spill
/// file when one was written.
async fn extracted_text_annotation(
    uploads_dir: &std::path::Path,
    name: &str,
    text: &str,
    images_complete: bool,
) -> (Annotation, Option<std::path::PathBuf>) {
    let text = text.trim();
    if text.is_empty() {
        return (
            Annotation::from_model(file_note_plain(
                name,
                crate::document::no_text_note(images_complete),
            )),
            None,
        );
    }
    let char_count = text.chars().count();
    if char_count <= INLINE_TEXT_MAX_CHARS {
        let mut annotation = file_note_plain(name, "extracted text follows");
        annotation.push_trusted("\n\n");
        annotation.push_untrusted(text);
        return (Annotation::from_model(annotation), None);
    }
    let spill_name =
        crate::util::neutralized_name(&format!("{}.extracted.txt", crate::util::name_stem(name)));
    let spilled = crate::util::write_unique_file(uploads_dir, &spill_name, text.as_bytes()).await;
    let spill = match spilled {
        Ok(path) => path,
        Err(e) => {
            tracing::warn!(
                dir = %uploads_dir.display(),
                error = %e,
                "Failed to save the extracted document text"
            );
            return (
                Annotation::from_model(file_note_plain(
                    name,
                    "the extracted text could not be saved to the workspace",
                )),
                None,
            );
        }
    };
    let model = file_note_plain(
        name,
        &crate::document::spilled_text_note(char_count, &spill),
    );
    let display = file_note_plain(
        name,
        &crate::document::spilled_text_display_note(char_count, &spill),
    )
    .plain();
    (
        Annotation {
            model,
            display: Some(display),
        },
        Some(spill),
    )
}

/// A product annotation around a user-controlled payload: trusted prefix + untrusted payload +
/// trusted suffix.
fn annotated(prefix: &str, payload: &str, suffix: &str) -> ModelText {
    let mut text = ModelText::trusted(prefix);
    text.push_untrusted(payload);
    text.push_trusted(suffix);
    text
}

/// `[File {name}: {note}]`: the user-controlled name is untrusted; the note carries its own trust.
fn file_note(name: &str, note: ModelText) -> ModelText {
    let mut text = ModelText::trusted("[File ");
    text.push_untrusted(name);
    text.push_trusted(": ");
    text.push(note);
    text.push_trusted("]");
    text
}

/// `[File {name}: {note}]` with a fixed product note (trusted).
fn file_note_plain(name: &str, note: &str) -> ModelText {
    file_note(name, ModelText::trusted(note))
}

struct Annotation {
    model: ModelText,
    /// What the owner's bubble shows instead when it differs; `None` reuses the model text.
    display: Option<String>,
}

impl Annotation {
    fn from_model(model: ModelText) -> Self {
        Self {
            model,
            display: None,
        }
    }

    fn trusted(text: impl Into<String>) -> Self {
        Self {
            model: ModelText::trusted(text),
            display: None,
        }
    }

    fn untrusted(text: impl Into<String>) -> Self {
        Self {
            model: ModelText::untrusted(text),
            display: None,
        }
    }

    fn display_text(&self) -> String {
        self.display.clone().unwrap_or_else(|| self.model.plain())
    }
}

/// Accumulators shared by the per-kind marker handlers.
#[derive(Default)]
struct EnrichmentBatch {
    annotations: Vec<Annotation>,
    upload_annotations: Vec<String>,
    /// `[IMAGE:data:…]` parts a FILE extraction, appended after the loop snapshotted its source.
    appended_markers: Vec<ModelText>,
    /// The bubble's form of [`Self::appended_markers`]: the durable copy's marker.
    appended_display_markers: Vec<String>,
    /// Temp artifacts this pass wrote itself (extracted document pictures), deleted in `finish`.
    files_to_delete: Vec<std::path::PathBuf>,
    /// The workspace copies made for this message, for cleanup if the send is not accepted.
    created: Vec<std::path::PathBuf>,
    /// Plain notices the user should be shown in the chat this message came from.
    notices: Vec<String>,
}

impl EnrichmentBatch {
    fn annotate(&mut self, model: ModelText) {
        self.annotations.push(Annotation::from_model(model));
    }

    /// Delete this pass's own temp artifacts and any now-empty staging directories, then assemble
    /// the content: `body` is the model's, `display_body` the bubble's (data URIs named by their
    /// durable copies). Staged uploads stay for the send path to consume.
    async fn finish(
        self,
        mut body: ModelText,
        mut display_body: String,
        staging_dirs: &[String],
    ) -> (ModelText, Option<String>) {
        for file_path in &self.files_to_delete {
            if let Err(e) = tokio::fs::remove_file(file_path).await
                && e.kind() != std::io::ErrorKind::NotFound
            {
                tracing::warn!(
                    path = %file_path.display(),
                    error = %e,
                    "Failed to delete temp file after enrichment"
                );
            }
        }

        // `remove_dir` removes only an empty directory; anything else waits for the staged uploads'
        // discard.
        let root = crate::staging::root();
        for staging_dir in staging_dirs {
            if !crate::staging::is_dir_name(staging_dir) {
                continue;
            }
            let _ = tokio::fs::remove_dir(root.join(staging_dir)).await;
        }

        if !self.appended_markers.is_empty() {
            body.push_trusted("\n\n");
            for (index, marker) in self.appended_markers.into_iter().enumerate() {
                if index > 0 {
                    body.push_trusted("\n");
                }
                body.push(marker);
            }
        }
        if !self.appended_display_markers.is_empty() {
            let _ = write!(
                display_body,
                "\n\n{}",
                self.appended_display_markers.join("\n")
            );
        }
        if !self.upload_annotations.is_empty() {
            let annotation_block = self.upload_annotations.join("\n");
            body.push_trusted(format!("\n\n{annotation_block}"));
        }

        // Strip the AUDIO and VIDEO markers left in the body: AUDIO is annotation-only and VIDEO
        // has its replacement elsewhere. FILE and IMAGE markers are left as they stand — replaced
        // when handled, or verbatim when out of scope (`[FILE:…]`) or kept (`[IMAGE:…]` URL).
        let cleaned = body.map_text(strip_audio_video_markers).trimmed();
        let cleaned_display = strip_audio_video_markers(&display_body);

        // Prepend the descriptions, keeping marker-shaped text inside a document away from the
        // strip.
        let content = composed(&self.annotations, cleaned);
        let display_text = composed_display(&self.annotations, cleaned_display.trim());
        let display = (display_text != content.plain()).then_some(display_text);
        (content, display)
    }
}

/// Strip the AUDIO and VIDEO markers from one piece of text.
fn strip_audio_video_markers(text: &str) -> String {
    MEDIA_MARKER_RE
        .replace_all(text, |caps: &regex::Captures| {
            if matches!(
                parse_media_marker(caps).0,
                MediaMarkerKind::Audio | MediaMarkerKind::Video
            ) {
                String::new()
            } else {
                caps.get_match().as_str().to_string()
            }
        })
        .into_owned()
}

/// Prepend the annotations before the body: trusted `\n` joins between annotations and trusted
/// `\n\n` before the body.
fn composed(annotations: &[Annotation], body: ModelText) -> ModelText {
    let mut prefix = ModelText::default();
    for (index, annotation) in annotations.iter().enumerate() {
        if index > 0 {
            prefix.push_trusted("\n");
        }
        prefix.push(annotation.model.clone());
    }
    if prefix.is_empty() {
        return body;
    }
    if body.is_empty() {
        return prefix;
    }
    let mut out = prefix;
    out.push_trusted("\n\n");
    out.push(body);
    out
}

fn composed_display(annotations: &[Annotation], body: &str) -> String {
    let prefix = annotations
        .iter()
        .map(Annotation::display_text)
        .collect::<Vec<_>>()
        .join("\n");
    match (prefix.is_empty(), body.is_empty()) {
        (true, _) => body.to_string(),
        (false, true) => prefix,
        (false, false) => format!("{prefix}\n\n{body}"),
    }
}

/// One enriched message: the provenance-tagged model text, the plain notices the user should be
/// shown in the chat this message came from and the workspace copies it made.
pub struct EnrichedMessage {
    pub model: ModelText,
    pub notices: Vec<String>,
    /// Workspace copies created for this message (for cleanup when the send is not accepted).
    pub created: Vec<std::path::PathBuf>,
}

/// Process every media marker in one pass; AUDIO and VIDEO are stripped from the model text, while
/// a VOICE marker stays in the display as the recording reference. `msg.content` and
/// `msg.display_content` carry the plain text, while the returned model text keeps each piece's
/// provenance.
pub async fn enrich_message(
    msg: &mut ChannelMessage,
    workspace_path: Option<&std::path::Path>,
) -> EnrichedMessage {
    enrich_message_into(msg, workspace_path, None).await
}

/// [`enrich_message`] with every copy placed in `upload_subdir`, a subdirectory of the workspace
/// uploads folder: a per-message folder lets a crash-recovered preparation replace its copies
/// instead of adding duplicates.
#[expect(clippy::too_many_lines)]
pub async fn enrich_message_into(
    msg: &mut ChannelMessage,
    workspace_path: Option<&std::path::Path>,
    upload_subdir: Option<&str>,
) -> EnrichedMessage {
    let mut batch = EnrichmentBatch::default();
    let mut body = ModelText::default();
    // The bubble's body in step with `body`: an image names its durable copy instead of a data
    // URI.
    let mut display_body = String::new();
    let uploads_dir = workspace_path.map(|p| {
        let dir = p.join(crate::users::UPLOADS_DIR);
        match upload_subdir.map(crate::util::neutralized_name) {
            Some(sub) if !sub.is_empty() && sub != "." && sub != ".." => dir.join(sub),
            _ => dir,
        }
    });
    let staging_dirs = msg.attachment_dirs.clone();
    // Automatic processing stops at the transport's bound for whole-file reads.
    let processing_bound = msg.attachment_limit;
    let mut cursor = 0usize;

    for caps in MEDIA_MARKER_RE.captures_iter(&msg.content) {
        let whole = caps.get_match();
        let start = whole.start();
        let end = whole.end();
        body.push_untrusted(&msg.content[cursor..start]);
        display_body.push_str(&msg.content[cursor..start]);
        let (kind, path) = parse_media_marker(&caps);
        let path_obj = std::path::Path::new(path);

        // FILE queues its temp file inside `handle_file`.
        match kind {
            MediaMarkerKind::Voice => {
                let VoiceAction {
                    display,
                    model,
                    created,
                    notice,
                } = handle_voice(
                    path,
                    path_obj,
                    uploads_dir.as_deref(),
                    &staging_dirs,
                    processing_bound,
                )
                .await;
                display_body.push_str(&display);
                body.push(model);
                if let Some(path) = created {
                    batch.created.push(path);
                }
                if let Some(notice) = notice {
                    batch.notices.push(notice);
                }
            }
            MediaMarkerKind::File => {
                // `None` = an out-of-scope user-typed marker, left verbatim as untrusted text.
                if let Some(replacement) = handle_file(
                    path,
                    path_obj,
                    uploads_dir.as_deref(),
                    &staging_dirs,
                    processing_bound,
                    &mut batch,
                )
                .await
                {
                    display_body.push_str(&replacement.plain());
                    body.push(replacement);
                } else {
                    body.push_untrusted(whole.as_str());
                    display_body.push_str(whole.as_str());
                }
            }
            MediaMarkerKind::Image => {
                match handle_image(path, path_obj, uploads_dir.as_deref(), &staging_dirs).await {
                    ImageAction::Keep => {
                        // An HTTP/HTTPS URL — no local file to clean up.
                        body.push_untrusted(whole.as_str());
                        display_body.push_str(whole.as_str());
                    }
                    ImageAction::Invalid { .. } => {
                        let replacement =
                            annotated("[Invalid image reference: ", file_name_or_path(path), "]");
                        display_body.push_str(&replacement.plain());
                        body.push(replacement);
                    }
                    ImageAction::Replace {
                        replacement,
                        display_replacement,
                        upload_annotation,
                        created,
                        ..
                    } => {
                        body.push(replacement);
                        display_body.push_str(&display_replacement);
                        if let Some(ann) = upload_annotation {
                            batch.upload_annotations.push(ann);
                        }
                        if let Some(path) = created {
                            batch.created.push(path);
                        }
                    }
                }
            }
            MediaMarkerKind::Audio => {
                let AudioAction {
                    annotation,
                    created,
                    notice,
                } = handle_audio(
                    path,
                    path_obj,
                    uploads_dir.as_deref(),
                    &staging_dirs,
                    processing_bound,
                )
                .await;
                batch.annotations.push(annotation);
                if let Some(path) = created {
                    batch.created.push(path);
                }
                if let Some(notice) = notice {
                    batch.notices.push(notice);
                }
                body.push_untrusted(whole.as_str());
                display_body.push_str(whole.as_str());
            }
            MediaMarkerKind::Video => {
                let VideoAction {
                    replacement,
                    timeline,
                    created,
                } = handle_video(path, path_obj, uploads_dir.as_deref(), &staging_dirs).await;
                display_body.push_str(&replacement.plain());
                body.push(replacement);
                if let Some(timeline) = timeline {
                    batch.annotations.push(timeline);
                }
                if let Some(path) = created {
                    batch.created.push(path);
                }
            }
        }
        cursor = end;
    }
    body.push_untrusted(&msg.content[cursor..]);
    display_body.push_str(&msg.content[cursor..]);

    let notices = std::mem::take(&mut batch.notices);
    let created = std::mem::take(&mut batch.created);
    let (model, display) = batch.finish(body, display_body, &staging_dirs).await;
    msg.display_content = display;
    msg.content = model.plain();
    EnrichedMessage {
        model,
        notices,
        created,
    }
}

fn extract_urls(text: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut result = Vec::new();
    for m in URL_RE.find_iter(text) {
        let url = m
            .as_str()
            .trim_end_matches([',', '.', ')', ']', '}', ':', ';', '!', '?']);
        if seen.insert(url) {
            result.push(url.to_string());
        }
    }
    result
}

/// How many pages one incoming message may make the product fetch.
const MAX_PAGES_PER_MESSAGE: usize = 5;

/// One message's remaining page allowance.
#[derive(Debug)]
pub struct LinkBudget {
    remaining: usize,
}

impl LinkBudget {
    #[must_use]
    pub const fn per_message() -> Self {
        Self {
            remaining: MAX_PAGES_PER_MESSAGE,
        }
    }

    /// Take up to `wanted` pages, returning how many were granted.
    fn take(&mut self, wanted: usize) -> usize {
        let granted = wanted.min(self.remaining);
        self.remaining -= granted;
        granted
    }
}

/// Link summaries for any URLs found, as a prefix; `None` when there is nothing to prepend.
/// Callers share one [`LinkBudget`] across every part of an incoming message, so a burst cannot
/// multiply the pages fetched.
pub async fn enrich_links(content: &str, budget: &mut LinkBudget) -> Option<String> {
    // The cap is in characters: the only bound on page text reaching the model.
    const MAX_TEXT_CHARS: usize = 5000;
    let mut urls = extract_urls(content);
    if urls.is_empty() {
        return None;
    }

    // Gate on the cached daemon advertisement; a stale state passes and the fetch re-discovers
    // liveness.
    if !crate::tools::chrome_daemon::is_advertised()
        || !matches!(
            crate::tools::chrome_daemon::cli_probe().await,
            crate::tools::chrome_daemon::CliStatus::Available
        )
    {
        tracing::debug!("chrome-use not available, skipping link enrichment");
        return None;
    }

    // A failed fetch spends its page, which bounds the work one message can cause.
    urls.truncate(budget.take(urls.len()));
    if urls.is_empty() {
        tracing::debug!("page allowance spent, skipping link enrichment");
        return None;
    }

    let chrome = std::sync::Arc::new(ChromeTool::default());
    let mut tasks = Vec::with_capacity(urls.len());
    for url in &urls {
        let url = url.clone();
        let tab = format!(
            "link-enricher-{}",
            LINK_ENRICHER_SEQ.fetch_add(1, Ordering::Relaxed)
        );
        let chrome = std::sync::Arc::clone(&chrome);
        tasks.push(tokio::spawn(async move {
            let result = chrome.fetch_page_text(&url, &tab).await;
            // Close the tab (best-effort) whatever the outcome.
            chrome.close_session(&tab).await;
            (url, result)
        }));
    }

    let mut enrichments: Vec<String> = Vec::new();
    for task in tasks {
        match task.await {
            Ok((url, Ok(body_text))) => {
                if body_text.trim().is_empty() {
                    // A blank page inserts no empty snippet.
                    tracing::debug!(url, "Link enricher: page text is empty, skipping snippet");
                    continue;
                }
                let snippet = crate::util::cut_chars(&body_text, MAX_TEXT_CHARS);
                enrichments.push(format!("📄 [{url}]\n{snippet}"));
            }
            Ok((url, Err(e))) => {
                tracing::debug!(url, error = %e, "Link enricher: failed to fetch page text");
            }
            Err(e) => {
                tracing::debug!("Link enricher task panicked: {e}");
            }
        }
    }

    if enrichments.is_empty() {
        return None;
    }

    Some(enrichments.join("\n\n"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD;

    const TEST_CHAT_ID: &str = "1";

    /// Carries [`TEST_CHAT_ID`] but no message id, so it owns no inbound attachment.
    fn test_msg(content: &str) -> ChannelMessage {
        let mut message = ChannelMessage::new("test", "test", content);
        message.reply_target = "test".into();
        message.workspace = "test".into();
        message
    }

    /// Every id gets a staging dir.
    fn inbound_album_msg(message_ids: &[i64], content: &str) -> ChannelMessage {
        let mut message = test_msg(content);
        message.attachment_dirs = message_ids
            .iter()
            .map(|id| crate::staging::dir_name(TEST_CHAT_ID, *id))
            .collect();
        message
    }

    fn inbound_msg(message_id: i64, content: &str) -> ChannelMessage {
        inbound_album_msg(&[message_id], content)
    }

    fn staging_root() -> std::path::PathBuf {
        crate::staging::root()
    }

    /// Create the staging root before path canonicalization.
    async fn ensure_staging_dir() {
        tokio::fs::create_dir_all(staging_root()).await.unwrap();
    }

    /// A unique scratch dir with a fake workspace.
    async fn workspace_fixture(prefix: &str) -> (std::path::PathBuf, std::path::PathBuf) {
        let tmp_root = crate::util::test::test_root().join(prefix);
        let ws_path = tmp_root.join("myworkspace");
        tokio::fs::create_dir_all(&ws_path).await.unwrap();
        (tmp_root, ws_path)
    }

    /// A unique scratch dir with a fake workspace and one media file.
    async fn out_of_scope_fixture(
        prefix: &str,
        file_name: &str,
        contents: &[u8],
    ) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf) {
        ensure_staging_dir().await;
        let (tmp_root, ws_path) = workspace_fixture(prefix).await;
        let arbitrary = tmp_root.join(file_name);
        tokio::fs::write(&arbitrary, contents).await.unwrap();
        (tmp_root, ws_path, arbitrary)
    }

    /// The file inside its own staging subdirectory, as a receive path delivers one.
    async fn staging_attachment_fixture(
        chat_id: &str,
        message_id: i64,
        file_name: &str,
        bytes: &[u8],
    ) -> (std::path::PathBuf, std::path::PathBuf) {
        ensure_staging_dir().await;
        let msg_dir = staging_root().join(crate::staging::dir_name(chat_id, message_id));
        tokio::fs::create_dir_all(&msg_dir).await.unwrap();
        let attachment = msg_dir.join(file_name);
        tokio::fs::write(&attachment, bytes).await.unwrap();
        (msg_dir, attachment)
    }

    async fn inbound_attachment_fixture(
        message_id: i64,
        file_name: &str,
        bytes: &[u8],
    ) -> (std::path::PathBuf, std::path::PathBuf) {
        staging_attachment_fixture(TEST_CHAT_ID, message_id, file_name, bytes).await
    }

    async fn inbound_ingest_fixture(
        prefix: &str,
        message_id: i64,
        file_name: &str,
        bytes: &[u8],
    ) -> (
        std::path::PathBuf,
        std::path::PathBuf,
        std::path::PathBuf,
        std::path::PathBuf,
    ) {
        let (tmp_root, ws_path) = workspace_fixture(prefix).await;
        let (msg_dir, attachment) = inbound_attachment_fixture(message_id, file_name, bytes).await;
        (tmp_root, ws_path, msg_dir, attachment)
    }

    /// Discard the staged uploads as the accepted send path does.
    async fn consume_staged(paths: &[&std::path::Path]) {
        for path in paths {
            crate::staging::remove_upload(path).await;
        }
    }

    #[tokio::test]
    async fn uppercase_http_scheme_markers_stay_remote_in_inbound_handling() {
        let image = "HTTPS://example.com/a.png";
        let action = handle_image(image, std::path::Path::new(image), None, &[]).await;
        assert!(matches!(action, ImageAction::Keep));
        let video = "HTTPS://example.com/clip.mp4";
        let action = handle_video(video, std::path::Path::new(video), None, &[]).await;
        assert_eq!(
            action.replacement.plain(),
            "[Video link: HTTPS://example.com/clip.mp4]"
        );
    }

    #[tokio::test]
    async fn enrich_image_valid_file_converts_to_data_uri_and_consumes_temp() {
        let source_bytes = crate::util::test::noisy_png(2, 1);
        let (msg_dir, tmp) = inbound_attachment_fixture(7001, "photo.png", &source_bytes).await;
        let path_str = tmp.to_string_lossy().to_string();

        let mut msg = inbound_msg(7001, &format!("Image: [IMAGE:{path_str}]"));
        enrich_message(&mut msg, None).await;
        assert!(
            tmp.exists(),
            "a failed send keeps the staged upload until the send consumes it"
        );
        consume_staged(&[&tmp]).await;

        assert!(
            msg.content.contains("[IMAGE:data:image/png;base64,"),
            "Expected data URI, got: {}",
            msg.content
        );
        assert!(
            !msg.content.contains(&path_str),
            "Raw file path must not remain in content"
        );
        assert!(
            !tmp.exists(),
            "Temp image file is deleted once the send consumes it"
        );
        assert!(!msg_dir.exists(), "Per-message directory must be deleted");

        let source_bytes = crate::util::test::noisy_png(64, 48);
        let (_msg_dir, tmp) = inbound_attachment_fixture(7006, "art.png", &source_bytes).await;
        let path_str = tmp.to_string_lossy().to_string();
        let mut msg = inbound_msg(7006, &format!("Art: [IMAGE:{path_str}]"));
        enrich_message(&mut msg, None).await;
        consume_staged(&[&tmp]).await;
        let expected = format!(
            "[IMAGE:data:image/png;base64,{}]",
            STANDARD.encode(&source_bytes)
        );
        assert!(
            msg.content.contains(&expected),
            "Image data URI must be byte-identical to the source, got: {}",
            msg.content
        );
        assert!(
            !tmp.exists(),
            "Temp image file is deleted once the send consumes it"
        );
    }

    #[tokio::test]
    async fn enrich_marks_staged_image_trusted_and_typed_markers_untrusted() {
        let source_bytes = crate::util::test::noisy_png(2, 1);
        let (_msg_dir, tmp) = inbound_attachment_fixture(7042, "photo.png", &source_bytes).await;
        let path_str = tmp.to_string_lossy().to_string();
        let raw = format!("Look [IMAGE:{path_str}] and [FILE:/etc/passwd]");

        let mut msg = inbound_msg(7042, &raw);
        let enriched = enrich_message(&mut msg, None).await;

        let segments = enriched.model.segments();
        assert!(
            segments.iter().any(|segment| {
                segment.trust == crate::util::model_text::Trust::Trusted
                    && segment.text.starts_with("[IMAGE:data:image/png;base64,")
            }),
            "the staged image marker must be a trusted segment: {segments:?}"
        );
        assert!(
            segments.iter().any(|segment| {
                segment.trust == crate::util::model_text::Trust::Untrusted
                    && segment.text.contains("Look ")
            }),
            "the surrounding typed text must be untrusted: {segments:?}"
        );
        assert!(
            segments.iter().any(|segment| {
                segment.trust == crate::util::model_text::Trust::Untrusted
                    && segment.text.contains("[FILE:/etc/passwd]")
            }),
            "a typed out-of-scope FILE marker stays untrusted: {segments:?}"
        );
        assert!(
            !segments.iter().any(|segment| {
                segment.trust != crate::util::model_text::Trust::Untrusted
                    && segment.text.contains("[FILE:/etc/passwd]")
            }),
            "no trusted segment may carry the typed FILE marker: {segments:?}"
        );
    }

    #[tokio::test]
    async fn enrich_image_with_workspace_creates_upload_annotation() {
        let (tmp_root, ws_path) = workspace_fixture("test_enrich_ws").await;

        let source_bytes = crate::util::test::noisy_png(2, 1);
        let (_msg_dir, tmp_img) =
            inbound_attachment_fixture(7002, "photo.png", &source_bytes).await;
        let img_path_str = tmp_img.to_string_lossy().to_string();

        let mut msg = inbound_msg(7002, &format!("Image: [IMAGE:{img_path_str}]"));
        enrich_message(&mut msg, Some(ws_path.as_path())).await;
        consume_staged(&[&tmp_img]).await;

        assert!(msg.content.contains("[IMAGE:data:image/png;base64,"));
        assert!(
            msg.content.contains("[Saved image:"),
            "Upload annotation must be present, got: {}",
            msg.content
        );
        let display = msg.display_content.as_deref().expect("the bubble's copy");
        assert!(
            !display.contains("data:image/") && !display.contains("[Saved image:"),
            "the bubble names the durable copy, not the data URI: {display}"
        );
        assert!(
            display.contains(&ws_path.join("uploads").display().to_string()),
            "the bubble's marker names the workspace copy: {display}"
        );
        assert!(
            !tmp_img.exists(),
            "Temp file must be deleted after enrichment"
        );
        let _ = tokio::fs::remove_dir_all(&tmp_root).await;
    }

    // Reaches the process-global ffmpeg install, whose tests own that state.
    #[tokio::test]
    #[serial_test::serial(ffmpeg_releases)]
    async fn enrich_video_with_workspace_copies_and_annotates() {
        let (tmp_root, ws_path) = workspace_fixture("test_enrich_video_ws").await;

        let mp4_header: &[u8] = &[
            0x00, 0x00, 0x00, 0x18, 0x66, 0x74, 0x79, 0x70, 0x69, 0x73, 0x6F, 0x6D, 0x00, 0x00,
            0x00, 0x00, 0x69, 0x73, 0x6F, 0x6D, 0x69, 0x73, 0x6F, 0x32,
        ];
        let (_msg_dir, tmp_video) = inbound_attachment_fixture(7003, "clip.mp4", mp4_header).await;
        let video_path_str = tmp_video.to_string_lossy().to_string();

        let mut msg = inbound_msg(7003, &format!("Edit this clip: [VIDEO:{video_path_str}]"));
        enrich_message(&mut msg, Some(ws_path.as_path())).await;
        consume_staged(&[&tmp_video]).await;

        // The annotation points at the uploads copy, so the agent can feed it to the video tool.
        assert!(
            msg.content.contains("[Saved video:"),
            "Video upload annotation must be present, got: {}",
            msg.content
        );
        assert!(
            msg.content
                .contains(&ws_path.join("uploads").display().to_string()),
            "Annotation must point into workspace uploads, got: {}",
            msg.content
        );
        assert!(
            !msg.content.contains("[VIDEO:"),
            "VIDEO marker must be stripped"
        );
        // A bare header cannot produce a timeline: only the envelope is asserted.
        assert!(
            msg.content.contains("The clip could not be read: "),
            "Timeline failure must be annotated, got: {}",
            msg.content
        );
        assert!(msg.display_content.is_none());
        assert!(
            !tmp_video.exists(),
            "Temp video file must be deleted after enrichment"
        );
        let _ = tokio::fs::remove_dir_all(&tmp_root).await;
    }

    #[tokio::test]
    async fn enrich_image_outside_inbound_attachments_annotates_without_read_or_copy() {
        // An injected marker naming an arbitrary readable file must not be read or deleted.
        let (tmp_root, ws_path, arbitrary) = out_of_scope_fixture(
            "test_enrich_img_outside",
            "secret.png",
            b"top secret image bytes",
        )
        .await;
        let marker = format!("Look at [IMAGE:{}]", arbitrary.display());

        let mut msg = test_msg(&marker);
        enrich_message(&mut msg, Some(ws_path.as_path())).await;

        assert!(
            msg.content.contains("[Image attached: secret.png]"),
            "Out-of-scope path must degrade to a plain-text annotation, got: {}",
            msg.content
        );
        assert!(
            !msg.content.contains("data:image"),
            "No data URI may be produced for out-of-scope paths (would read the file)"
        );
        assert!(!msg.content.contains("[Saved image:"));
        assert!(!msg.content.contains("[IMAGE:"));
        assert!(
            arbitrary.exists(),
            "Source file outside the staging dir must not be deleted"
        );
        assert_eq!(
            tokio::fs::read(&arbitrary).await.unwrap(),
            b"top secret image bytes",
            "Source file contents must be unchanged"
        );
        assert!(
            !ws_path.join("uploads").exists(),
            "No uploads copy may be created for out-of-scope paths"
        );
        let _ = tokio::fs::remove_dir_all(&tmp_root).await;
    }

    /// An in-scope file that is not a decodable raster must never fail open to a junk data URI.
    #[tokio::test]
    async fn enrich_image_that_is_not_a_decodable_raster_never_fails_open_to_a_junk_data_uri() {
        let (_msg_dir, tmp) = inbound_attachment_fixture(7007, "photo.png", b"not an image").await;
        let path_str = tmp.to_string_lossy().to_string();
        let mut msg = inbound_msg(7007, &format!("Photo: [IMAGE:{path_str}]"));
        enrich_message(&mut msg, None).await;
        consume_staged(&[&tmp]).await;
        assert!(
            msg.content.contains("[Invalid image reference: photo.png]"),
            "Non-raster in-scope file must degrade to an invalid reference, got: {}",
            msg.content
        );
        assert!(
            !msg.content.contains("[IMAGE:data:"),
            "No junk data URI may be produced for a non-raster file, got: {}",
            msg.content
        );
        assert!(
            !tmp.exists(),
            "In-scope non-raster temp file must be cleaned up"
        );

        // A truncated PNG: valid magic and IHDR, no decodable payload.
        let img = image::RgbaImage::from_pixel(1, 1, image::Rgba([255, 0, 0, 255]));
        let mut buf = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
            .unwrap();
        let truncated = &buf[..buf.len().min(24)];
        let (_msg_dir, tmp) = inbound_attachment_fixture(7008, "photo.png", truncated).await;
        let path_str = tmp.to_string_lossy().to_string();
        let mut msg = inbound_msg(7008, &format!("Photo: [IMAGE:{path_str}]"));
        enrich_message(&mut msg, None).await;
        consume_staged(&[&tmp]).await;
        assert!(
            msg.content.contains("[Invalid image reference: photo.png]"),
            "Corrupt-but-magic-valid in-scope file must degrade to an invalid reference, got: {}",
            msg.content
        );
        assert!(
            !msg.content.contains("[IMAGE:data:"),
            "No junk data URI may be produced for a corrupt file, got: {}",
            msg.content
        );
        assert!(
            !tmp.exists(),
            "In-scope corrupt temp file must be cleaned up"
        );
    }

    #[tokio::test]
    async fn enrich_audio_saved_to_workspace_when_transcription_fails() {
        let (tmp_root, ws_path) = workspace_fixture("test_enrich_audio_ws").await;

        let bytes: &[u8] = b"fake audio content";
        let (msg_dir, tmp) = inbound_attachment_fixture(7010, "voice.oga", bytes).await;
        let path_str = tmp.to_string_lossy().to_string();

        let mut msg = inbound_msg(7010, &format!("Audio: [AUDIO:{path_str}]"));
        let enriched = enrich_message(&mut msg, Some(ws_path.as_path())).await;
        consume_staged(&[&tmp]).await;
        let notices = enriched.notices;

        // The copy keeps the recording's real container and bytes.
        let uploads = ws_path.join("uploads");
        let saved: Vec<_> = std::fs::read_dir(&uploads)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect();
        assert_eq!(saved.len(), 1, "exactly one saved recording: {saved:?}");
        assert_eq!(
            saved[0].extension().and_then(|e| e.to_str()),
            Some("oga"),
            "the saved file keeps its real container: {saved:?}"
        );
        assert_eq!(tokio::fs::read(&saved[0]).await.unwrap(), bytes);
        assert!(!tmp.exists(), "Temp file is deleted once the copy exists");
        assert!(!msg_dir.exists(), "Per-message directory must be deleted");

        // Nothing was transcribed: both forms are the saved location, no icon.
        assert_eq!(
            msg.content,
            format!("[Saved audio: {}]\n\nAudio:", saved[0].display())
        );
        assert_eq!(msg.display_content, None);
        assert_eq!(notices, vec![TRANSCRIPTION_FAILED_SAVED.to_string()]);

        let _ = tokio::fs::remove_dir_all(&tmp_root).await;
    }

    #[tokio::test]
    async fn enrich_voice_saves_to_voice_messages_and_keeps_the_reference() {
        let (tmp_root, ws_path) = workspace_fixture("test_enrich_voice_ws").await;
        let bytes: &[u8] = b"fake voice content";
        let (msg_dir, tmp) = inbound_attachment_fixture(7011, "voice.oga", bytes).await;
        let path_str = tmp.to_string_lossy().to_string();
        let mut msg = inbound_msg(7011, &format!("[VOICE:{path_str}]"));
        let enriched = enrich_message(&mut msg, Some(ws_path.as_path())).await;
        consume_staged(&[&tmp]).await;
        let notices = enriched.notices;
        let voice_dir = ws_path
            .join("uploads")
            .join(crate::users::VOICE_MESSAGES_DIR);
        let saved: Vec<_> = std::fs::read_dir(&voice_dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect();
        assert_eq!(
            saved.len(),
            1,
            "exactly one recording in voice-messages: {saved:?}"
        );
        assert_eq!(tokio::fs::read(&saved[0]).await.unwrap(), bytes);
        assert!(!tmp.exists(), "the temp recording is deleted once saved");
        assert!(!msg_dir.exists(), "the per-message directory is deleted");
        let display = msg
            .display_content
            .as_deref()
            .expect("the display keeps the voice reference");
        assert!(
            display.starts_with(&format!("[VOICE:{}]", saved[0].display())),
            "{display}"
        );
        assert_eq!(
            msg.content,
            format!("[Saved audio: {}]", saved[0].display())
        );
        assert_eq!(notices, vec![TRANSCRIPTION_FAILED_SAVED.to_string()]);
        let _ = tokio::fs::remove_dir_all(&tmp_root).await;
    }

    #[tokio::test]
    async fn enrich_audio_without_a_saved_copy_reports_that_in_the_notice() {
        let (msg_dir, tmp) = inbound_attachment_fixture(7038, "voice.oga", b"fake audio").await;
        let path_str = tmp.to_string_lossy().to_string();

        let mut msg = inbound_msg(7038, &format!("Audio: [AUDIO:{path_str}]"));
        let notices = enrich_message(&mut msg, None).await.notices;

        assert_eq!(notices, vec![TRANSCRIPTION_FAILED_UNSAVED.to_string()]);
        assert!(
            msg.content.starts_with(AUDIO_UNTRANSCRIBED),
            "the model still sees the untranscribed recording, got: {}",
            msg.content
        );

        let _ = tokio::fs::remove_dir_all(&msg_dir).await;
        let _ = tokio::fs::remove_file(&tmp).await;
    }

    /// Above the bound the recording is saved and never read.
    #[tokio::test]
    async fn enrich_audio_above_processing_bound_is_saved_not_transcribed() {
        let (tmp_root, ws_path) = workspace_fixture("test_enrich_audio_large").await;

        let (msg_dir, tmp) = inbound_attachment_fixture(7027, "song.mp3", b"").await;
        let oversized = 4096;
        std::fs::OpenOptions::new()
            .write(true)
            .open(&tmp)
            .unwrap()
            .set_len(oversized)
            .unwrap();

        let mut msg = inbound_msg(7027, &format!("Song: [AUDIO:{}]", tmp.display()));
        msg.attachment_limit = Some(oversized / 2);
        let enriched = enrich_message(&mut msg, Some(ws_path.as_path())).await;
        consume_staged(&[&tmp]).await;
        let notices = enriched.notices;

        let uploads = ws_path.join("uploads");
        let saved: Vec<_> = std::fs::read_dir(&uploads)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect();
        assert_eq!(saved.len(), 1, "exactly one saved recording: {saved:?}");
        assert_eq!(
            std::fs::metadata(&saved[0]).unwrap().len(),
            oversized,
            "the whole file is kept"
        );
        assert!(!tmp.exists(), "Temp file is deleted once the copy exists");
        assert!(!msg_dir.exists(), "Per-message directory must be deleted");
        assert_eq!(
            msg.content,
            format!("[Saved audio: {}]\n\nSong:", saved[0].display())
        );
        assert_eq!(msg.display_content, None);
        assert!(
            notices.is_empty(),
            "a deliberately unread recording tells the user nothing: {notices:?}"
        );

        let _ = tokio::fs::remove_dir_all(&tmp_root).await;
    }

    #[tokio::test]
    async fn enrich_audio_marker_outside_attachments_does_not_notify() {
        let (tmp_root, ws_path, tmp) =
            out_of_scope_fixture("test_enrich_audio_invalid", "note.oga", b"fake audio").await;
        let mut msg = test_msg(&format!("Audio: [AUDIO:{}]", tmp.display()));
        let notices = enrich_message(&mut msg, Some(ws_path.as_path()))
            .await
            .notices;

        assert!(
            notices.is_empty(),
            "an invalid marker is not a failed recording: {notices:?}"
        );
        assert!(
            msg.content.contains(AUDIO_UNTRANSCRIBED),
            "the marker still annotates as untranscribed, got: {}",
            msg.content
        );

        let _ = tokio::fs::remove_dir_all(&tmp_root).await;
    }

    #[test]
    fn audio_transcription_notifies_only_on_failure() {
        let (transcript, notice) = AudioTranscription::Words(marked_transcript("hi")).resolve(true);
        assert_eq!(transcript.as_deref(), Some("🔊✍️ hi"));
        assert!(notice.is_none());

        let (transcript, notice) = AudioTranscription::Empty.resolve(true);
        assert!(
            transcript.is_none() && notice.is_none(),
            "a silent recording is kept without a notice"
        );
        let (transcript, notice) = AudioTranscription::Empty.resolve(false);
        assert!(transcript.is_none() && notice.is_none());

        let (transcript, notice) = AudioTranscription::Failed.resolve(true);
        assert!(transcript.is_none());
        assert_eq!(notice.as_deref(), Some(TRANSCRIPTION_FAILED_SAVED));

        let (_, notice) = AudioTranscription::Failed.resolve(false);
        assert_eq!(notice.as_deref(), Some(TRANSCRIPTION_FAILED_UNSAVED));
    }

    #[test]
    fn audio_annotation_keeps_the_location_for_the_model_alone() {
        let saved = SavedMedia {
            annotation: "[Saved audio: /ws/uploads/upload_1.oga]".to_string(),
            dest: std::path::PathBuf::from("/ws/uploads/upload_1.oga"),
        };
        let transcript = Some(marked_transcript("hello there"));

        let annotation = audio_annotation(Some(&saved), transcript.clone());
        assert_eq!(
            annotation.model.plain(),
            "🔊✍️ hello there\n[Saved audio: /ws/uploads/upload_1.oga]"
        );
        assert_eq!(annotation.display_text(), "🔊✍️ hello there");
        assert_eq!(
            annotation.model.segments()[0].trust,
            crate::util::model_text::Trust::Untrusted,
            "the transcript is untrusted"
        );
        assert_eq!(
            annotation
                .model
                .segments()
                .last()
                .expect("saved note")
                .trust,
            crate::util::model_text::Trust::Trusted,
            "the saved-location note is trusted"
        );

        // Saved with no transcript: both forms are the saved location, no icon.
        let annotation = audio_annotation(Some(&saved), None);
        assert_eq!(
            annotation.model.plain(),
            "[Saved audio: /ws/uploads/upload_1.oga]"
        );
        assert_eq!(
            annotation.display_text(),
            "[Saved audio: /ws/uploads/upload_1.oga]"
        );

        let annotation = audio_annotation(None, transcript);
        assert_eq!(annotation.model.plain(), "🔊✍️ hello there");
        assert_eq!(annotation.display_text(), "🔊✍️ hello there");
        let annotation = audio_annotation(None, None);
        assert_eq!(annotation.model.plain(), AUDIO_UNTRANSCRIBED);
        assert_eq!(annotation.display_text(), AUDIO_UNTRANSCRIBED);
        assert!(
            !crate::channels::MEDIA_MARKER_RE.is_match(AUDIO_UNTRANSCRIBED),
            "the product's own note must not read as a media marker: {AUDIO_UNTRANSCRIBED}"
        );
    }

    #[tokio::test]
    async fn enrich_file_inlines_text_and_copies_to_uploads() {
        let document = "# Title\n\nHello from a document";
        let (tmp_root, ws_path, msg_dir, attachment) =
            inbound_ingest_fixture("test_enrich_file_md", 7011, "notes.md", document.as_bytes())
                .await;
        let marker = format!("Read [FILE:{}] please", attachment.display());

        let mut msg = inbound_msg(7011, &marker);
        enrich_message(&mut msg, Some(ws_path.as_path())).await;
        consume_staged(&[&attachment]).await;

        let copy = ws_path.join("uploads").join("notes.md");
        assert!(
            msg.content.contains(&format!("[FILE:{}]", copy.display())),
            "Marker must point at the workspace copy, got: {}",
            msg.content
        );
        assert!(
            msg.content.contains("Hello from a document"),
            "Extracted document text must be inline, got: {}",
            msg.content
        );
        assert!(
            !msg.content.contains(&attachment.display().to_string()),
            "The temp path must not survive anywhere, got: {}",
            msg.content
        );
        assert_eq!(
            tokio::fs::read(&copy).await.unwrap(),
            document.as_bytes(),
            "Workspace copy must be byte-identical to the inbound file"
        );
        assert!(!attachment.exists(), "Inbound temp file must be deleted");
        assert!(
            !msg_dir.exists(),
            "Inbound per-message directory must be deleted"
        );
        let _ = tokio::fs::remove_dir_all(&tmp_root).await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn enrich_file_neutralizes_angle_brackets_in_the_workspace_copy_name() {
        let document = "# Title\n\nSafe copy";
        let (tmp_root, ws_path, _msg_dir, attachment) = inbound_ingest_fixture(
            "test_enrich_file_angles",
            7093,
            "notes<1>.txt",
            document.as_bytes(),
        )
        .await;
        let marker = format!("Read [FILE:{}] please", attachment.display());
        let mut msg = inbound_msg(7093, &marker);
        enrich_message(&mut msg, Some(ws_path.as_path())).await;

        let copy = ws_path.join("uploads").join("notes_1_.txt");
        assert!(copy.is_file(), "the workspace copy keeps a frame-safe name");
        assert!(
            msg.content.contains(&format!("[FILE:{}]", copy.display())),
            "Marker must point at the safe copy, got: {}",
            msg.content
        );
        let _ = tokio::fs::remove_dir_all(&tmp_root).await;
    }

    /// A document the reader failed on for every page, yet which still produced text.
    #[tokio::test]
    async fn enrich_file_keeps_text_of_pages_that_fail_after_producing_it() {
        let (tmp_root, ws_path, _msg_dir, attachment) = inbound_ingest_fixture(
            "test_enrich_file_partial_pdf",
            7015,
            "report.pdf",
            &crate::document::test_fixtures::pdf_with_all_pages_failing_midway(),
        )
        .await;
        let marker = format!("Read [FILE:{}] please", attachment.display());

        let mut msg = inbound_msg(7015, &marker);
        enrich_message(&mut msg, Some(ws_path.as_path())).await;

        assert_eq!(
            msg.content.matches("Kept page text long enough").count(),
            2,
            "every page's text must be inline, got: {}",
            msg.content
        );
        assert!(
            msg.content.contains(
                "[File report.pdf: the text of pages 1, 2 could not be read in full (2 of 2 pages)]"
            ),
            "the pages must be named in a delimited note, got: {}",
            msg.content
        );
        assert_eq!(
            msg.content
                .matches("[IMAGE:data:image/jpeg;base64,")
                .count(),
            2,
            "each page that could not be read in full comes back as an image, got: {}",
            msg.content
        );
        assert!(
            !msg.content.contains(crate::document::NO_TEXT_NOTE),
            "delivered text must never be reported as a document without one, got: {}",
            msg.content
        );
        let _ = tokio::fs::remove_dir_all(&tmp_root).await;
    }

    /// More pictures than one read may attach: the first six are delivered, the rest counted.
    #[tokio::test]
    async fn enrich_file_delivers_at_most_six_document_pictures() {
        use crate::document::test_fixtures::zip_fixture;
        const EMPTY_BODY: &[u8] = br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body></w:body></w:document>"#;
        let png = crate::util::test::noisy_png(16, 16);
        let names: Vec<String> = (1..=7)
            .map(|page| format!("word/media/page_{page}.png"))
            .collect();
        let mut entries: Vec<(&str, &[u8])> = vec![("word/document.xml", EMPTY_BODY)];
        entries.extend(names.iter().map(|name| (name.as_str(), png.as_slice())));
        let package = zip_fixture(&entries);
        let (tmp_root, ws_path, msg_dir, attachment) =
            inbound_ingest_fixture("test_enrich_document_pictures", 7041, "scan.docx", &package)
                .await;
        let marker = format!("Read [FILE:{}] please", attachment.display());

        let mut msg = inbound_msg(7041, &marker);
        enrich_message(&mut msg, Some(ws_path.as_path())).await;
        consume_staged(&[&attachment]).await;

        assert_eq!(
            msg.content.matches("[IMAGE:data:image/png;base64,").count(),
            6,
            "one read attaches at most six pictures, got: {}",
            msg.content
        );
        assert!(
            msg.content.contains(
                "[File scan.docx: 7 pictures in the document; 1 left out by the 6-picture limit]"
            ),
            "the answer must count what it left out, got: {}",
            msg.content
        );
        assert!(
            !msg.content.contains(crate::document::NO_TEXT_LAYER_NOTE),
            "a partial delivery is not its whole content provided as images, got: {}",
            msg.content
        );
        assert!(
            !msg_dir.exists(),
            "the per-message directory must be emptied and deleted"
        );
        let _ = tokio::fs::remove_dir_all(&tmp_root).await;
    }

    #[tokio::test]
    async fn enrich_file_long_text_spills_to_extracted_sidecar() {
        let text = "Lorem ipsum dolor sit amet. ".repeat(300);
        assert!(text.chars().count() > INLINE_TEXT_MAX_CHARS);
        let (tmp_root, ws_path, _msg_dir, attachment) =
            inbound_ingest_fixture("test_enrich_file_long", 7012, "long.txt", text.as_bytes())
                .await;
        let marker = format!("Read [FILE:{}]", attachment.display());

        let mut msg = inbound_msg(7012, &marker);
        enrich_message(&mut msg, Some(ws_path.as_path())).await;

        // No inline body — the text goes to a sidecar.
        assert!(
            !msg.content.contains(&text[..200]),
            "Long text must not be inlined, got: {}",
            msg.content
        );
        let uploads_dir = ws_path.join("uploads");
        let mut entries = tokio::fs::read_dir(&uploads_dir).await.unwrap();
        let mut spill = None;
        while let Some(entry) = entries.next_entry().await.unwrap() {
            if entry
                .file_name()
                .to_string_lossy()
                .ends_with(".extracted.txt")
            {
                spill = Some(entry.path());
            }
        }
        let spill = spill.expect("an .extracted.txt sidecar must be written");
        assert!(
            msg.content.contains(&format!(
                "[File long.txt: the extracted text is too long to inline ({} characters); \
                 the full text was saved to {} — read that file.]",
                text.trim().chars().count(),
                spill.display()
            )),
            "Annotation must be a delimited note naming the sidecar, got: {}",
            msg.content
        );
        let display = msg.display_content.as_deref().expect("the bubble's copy");
        assert!(
            !display.contains(&spill.to_string_lossy().to_string()),
            "the bubble names no head path, got: {display}"
        );
        assert!(
            display.contains(&format!(
                "[File long.txt: the extracted text is too long to inline ({} characters); \
                 the full text was saved as {} — read that file.]",
                text.trim().chars().count(),
                crate::util::file_name_or_path(&spill.to_string_lossy()),
            )),
            "the bubble names the sidecar file, got: {display}"
        );
        assert_eq!(
            tokio::fs::read_to_string(&spill).await.unwrap(),
            text.trim(),
            "Sidecar must carry the full extracted text"
        );
        let _ = tokio::fs::remove_dir_all(&tmp_root).await;
    }

    #[tokio::test]
    async fn enrich_file_out_of_scope_marker_left_verbatim() {
        // A `[FILE:...]` marker is also user-typed text: touching what it names would exfiltrate.
        let (tmp_root, ws_path, arbitrary) =
            out_of_scope_fixture("test_enrich_file_outside", "secret.md", b"# top secret").await;
        let marker = format!("Look at [FILE:{}]", arbitrary.display());

        let mut msg = test_msg(&marker);
        enrich_message(&mut msg, Some(ws_path.as_path())).await;

        assert_eq!(
            msg.content, marker,
            "Out-of-scope marker must stay verbatim"
        );
        assert_eq!(
            tokio::fs::read(&arbitrary).await.unwrap(),
            b"# top secret",
            "Source file contents must be unchanged"
        );
        assert!(
            !ws_path.join("uploads").exists(),
            "No uploads copy may be created for out-of-scope paths"
        );
        let _ = tokio::fs::remove_dir_all(&tmp_root).await;
    }

    #[tokio::test]
    async fn enrich_file_album_members_all_ingested() {
        // An album keeps only the first member's message id, so every member's directory is carried
        // over.
        let (tmp_root, ws_path, first_dir, first) =
            inbound_ingest_fixture("test_enrich_file_album", 7017, "first.md", b"# first").await;
        let (second_dir, second) =
            staging_attachment_fixture(TEST_CHAT_ID, 7018, "second.md", b"# second").await;
        let marker = format!(
            "Album [FILE:{}] and [FILE:{}]",
            first.display(),
            second.display()
        );

        let mut msg = inbound_album_msg(&[7017, 7018], &marker);
        enrich_message(&mut msg, Some(ws_path.as_path())).await;
        consume_staged(&[&first, &second]).await;

        let uploads_dir = ws_path.join("uploads");
        for (name, bytes) in [
            ("first.md", &b"# first"[..]),
            ("second.md", &b"# second"[..]),
        ] {
            let copy = uploads_dir.join(name);
            assert!(
                msg.content.contains(&format!("[FILE:{}]", copy.display())),
                "Marker for {name} must point at the workspace copy, got: {}",
                msg.content
            );
            assert_eq!(
                tokio::fs::read(&copy).await.unwrap(),
                bytes,
                "Workspace copy of {name} must be byte-identical to the inbound file"
            );
        }
        for temp in [&first, &second] {
            assert!(
                !msg.content.contains(&temp.display().to_string()),
                "No raw temp path may survive, got: {}",
                msg.content
            );
        }
        assert!(
            !first_dir.exists() && !second_dir.exists(),
            "Both per-message directories must be deleted"
        );
        let _ = tokio::fs::remove_dir_all(&tmp_root).await;
    }

    #[tokio::test]
    async fn enrich_file_vanished_attachment_annotated_and_dir_removed() {
        // The file is gone; the parent fallback still recognizes the staging directory.
        let (tmp_root, ws_path, msg_dir, attachment) =
            inbound_ingest_fixture("test_enrich_file_vanished", 7020, "gone.md", b"# gone").await;
        tokio::fs::remove_file(&attachment).await.unwrap();
        let marker = format!("Read [FILE:{}]", attachment.display());

        let mut msg = inbound_msg(7020, &marker);
        enrich_message(&mut msg, Some(ws_path.as_path())).await;

        assert!(
            msg.content.contains(
                "[File gone.md: could not be retrieved — the downloaded attachment is missing]"
            ),
            "A vanished attachment must be annotated, got: {}",
            msg.content
        );
        assert!(
            !msg_dir.exists(),
            "The now-empty staging directory must be deleted"
        );
        assert!(
            !ws_path.join("uploads").exists(),
            "A vanished attachment must not be copied into the workspace"
        );
        let _ = tokio::fs::remove_dir_all(&tmp_root).await;
    }

    #[test]
    fn extract_urls_trims_trailing_punctuation_and_dedupes_in_order() {
        let text =
            "See (https://example.com/a), https://example.com/a. and https://example.com/b?!";
        assert_eq!(
            extract_urls(text),
            vec![
                "https://example.com/a".to_string(),
                "https://example.com/b".to_string()
            ]
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn enrich_file_symlink_in_inbound_dir_marker_left_verbatim() {
        // A symlink inside the per-message directory but pointing outside the temp root must not be
        // rescued by the parent fallback.
        let (tmp_root, ws_path, outside) =
            out_of_scope_fixture("test_enrich_file_symlink", "secret.md", b"# top secret").await;
        let (msg_dir, _) =
            staging_attachment_fixture(TEST_CHAT_ID, 7019, "placeholder.bin", b"x").await;
        let link = msg_dir.join("link.md");
        std::os::unix::fs::symlink(&outside, &link).expect("plant the symlink");
        let marker = format!("Look at [FILE:{}]", link.display());

        let mut msg = inbound_msg(7019, &marker);
        enrich_message(&mut msg, Some(ws_path.as_path())).await;

        assert_eq!(msg.content, marker, "A symlinked marker must stay verbatim");
        assert_eq!(
            tokio::fs::read(&outside).await.unwrap(),
            b"# top secret",
            "The symlink target must never be read or deleted"
        );
        assert!(
            tokio::fs::symlink_metadata(&link).await.is_ok(),
            "The symlink itself must not be deleted"
        );
        assert!(
            msg_dir.exists(),
            "The per-message directory holding the symlink must not be deleted"
        );
        assert!(
            !ws_path.join("uploads").exists(),
            "No uploads copy may be created through a symlink"
        );
        let _ = tokio::fs::remove_file(&link).await;
        let _ = tokio::fs::remove_dir_all(&msg_dir).await;
        let _ = tokio::fs::remove_dir_all(&tmp_root).await;
    }
}
