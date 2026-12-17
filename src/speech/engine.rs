//! The recogniser: the machine-wide model set behind two tiers, the transcript a recording turns
//! into, and the wake word's window listener.
//!
//! Nothing loads at boot. The listening tier ([`ENCODER`]) is the pair and the window listener over
//! it — all the wake word needs, and the only part kept resident while it is enabled. The full
//! engine ([`TRANSCRIBER`]) adds the tagger, the tokenizer and the recognition graphs, and loads on
//! the first transcription. Both open the one [`shared_pair`], so keeping both loaded never
//! duplicates the weights; [`crate::speech::run_idle_release`] drops the full engine after five
//! idle minutes. The two consumers sit behind separate mutexes: one transcription runs at a time,
//! and a wake-word pass never waits out a transcription.
//!
//! Pieces are cut at a five-second pause, a recording is held to the one language most of its
//! pieces named, and the decode is batched across lanes by default, which costs [`LANE_BATCH_MIB`]
//! for the process's life; pieces of a rung share a prompt pass, which leaves a prompt-graph arena
//! per rung behind. [`crate::speech::pin_environment`] fixes the switches the engine reads.

use crate::util::UnwrapPoison;
use crate::util::model_state::ModelState;
use anyhow::{Context as _, Result};
use mahbot_inference::ced::{CED_MODEL, Tagger};
use mahbot_inference::listen::{Listener, PAIR};
use mahbot_inference::loader::{Pair, Role};
use mahbot_inference::transcribe::{Region, Transcriber};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, Weak};
use std::time::{Duration, Instant};

use crate::speech::decode;
use crate::speech::load::Lazy;
use crate::speech::models::{self, Purpose};

/// The bound on one recognition pass, counted from the moment the caller asks: a read queued behind
/// another waits inside it, never on top. A hung inference must not occupy a blocking thread for
/// ever. A media read's pass has its own, longer bound and takes this as the grace for the piece in
/// flight.
pub(crate) const INFERENCE_TIMEOUT: Duration = Duration::from_mins(10);

/// What a transcript carries where the engine heard speech and read nothing: one marker per run of
/// speech-labelled regions with no words.
pub(crate) const UNTRANSCRIBED: &str = "[untranscribed speech]";

/// The recogniser's own bound on one inference ([`INFERENCE_TIMEOUT`]) was reached. A type rather
/// than a message, so `mahbot audio` can answer it in its own words.
#[derive(Debug)]
pub(crate) struct InferenceTimedOut;

impl std::fmt::Display for InferenceTimedOut {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("speech recognition timed out")
    }
}

impl std::error::Error for InferenceTimedOut {}

/// Whether `error` is the recogniser's own bound ([`InferenceTimedOut`]), however wrapped.
pub(crate) fn is_timeout(error: &anyhow::Error) -> bool {
    error.root_cause().is::<InferenceTimedOut>()
}

/// The product stopped while a pass was queued or running. A type rather than a message, so a
/// caller can tell a stop from a bound.
#[derive(Debug)]
pub(crate) struct Interrupted;

impl std::fmt::Display for Interrupted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the product is stopping")
    }
}

impl std::error::Error for Interrupted {}

/// A piece of a recording the product's own decoder could not read: a fact about the file, not
/// about the reading.
#[derive(Debug)]
pub(crate) struct Unreadable;

impl std::fmt::Display for Unreadable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the sound could not be decoded")
    }
}

impl std::error::Error for Unreadable {}

/// The resident-set ceiling an input is refused against: the engine's default less the
/// recognition state a process keeps resident beside the input. That is the lane batch
/// ([`LANE_BATCH_MIB`]) and the prompt-sharing arenas the engine builds: the fixed group transient
/// ([`PROMPT_SHARE_MIB`]) plus one prompt-graph arena per rung that batches
/// ([`PROMPT_ARENA_MIB`] × [`PROMPT_RUNGS`]), which the platform never returns once freed. The
/// input never counts any of them, so subtracting them makes the figure bound the process.
const CEILING_MIB: u64 = mahbot_inference::guard::DEFAULT_MAX_RSS_MIB
    - LANE_BATCH_MIB
    - PROMPT_SHARE_MIB
    - PROMPT_ARENA_MIB * PROMPT_RUNGS;

/// The lane batch's share of [`CEILING_MIB`]: six key/value planes at the shipped capacity and the
/// lane graph's own arena. Only the process-wide clear gives it back.
const LANE_BATCH_MIB: u64 = 225;

/// The fixed prompt group's share of [`CEILING_MIB`]: four pieces' key/value rows (18–22 MiB each
/// by rung) held until the last of them has been decoded.
const PROMPT_SHARE_MIB: u64 = 90;

/// One rung's prompt-graph arena in [`CEILING_MIB`]: the group's working copy of its key/value
/// rows and activations, never returned once freed. The largest measured across the cut ladder at
/// the lane route's six pieces is 235 MiB at the longest rung (the declared-language re-read
/// carries four pieces and stays below it); rounded up.
const PROMPT_ARENA_MIB: u64 = 240;

/// The rungs the recognition cut ladder can put a piece on; each one that batches leaves a
/// prompt-graph arena behind.
const PROMPT_RUNGS: u64 = mahbot_inference::transcribe::FRAME_RUNGS.len() as u64;

/// The listening tier: the pair and the window listener over it, the only recognition state kept
/// resident while the wake word is enabled.
pub(crate) static ENCODER: Lazy<Listener> = Lazy::new(Purpose::Listening, open_listener);

/// The full engine: the tagger, the tokenizer and the graphs. Loaded by the first transcription and
/// released after five idle minutes.
pub(crate) static TRANSCRIBER: Lazy<Transcriber> =
    Lazy::new(Purpose::Recognition, open_transcriber);

/// The pair, mapped once and shared by both tiers: a second one is a second set of weights on the
/// device. Held weakly.
fn shared_pair() -> Result<Arc<Pair>> {
    static SLOT: Mutex<Option<Weak<Pair>>> = Mutex::new(None);
    let mut slot = SLOT.lock().unwrap_poison();
    if let Some(pair) = slot.as_ref().and_then(Weak::upgrade) {
        return Ok(pair);
    }
    let pair = Arc::new(Pair::of_role(Role::Recognition)?);
    *slot = Some(Arc::downgrade(&pair));
    Ok(pair)
}

/// Map the pair and open the window listener over it, off the async threads: it maps gigabytes.
fn open_listener() -> Result<Listener> {
    let mut listener = Listener::new(shared_pair()?);
    // Build both front ends here, not on their first pass: a pass runs inline on the pipeline's
    // blocking path, and a load reported ready would otherwise compile there.
    for warm in [
        listener.embed_pair(&[], &[]).map(drop),
        listener.embed(&[]).map(drop),
    ] {
        if let Err(e) = warm {
            tracing::warn!("the listening front end did not warm up: {e:#}");
        }
    }
    Ok(listener)
}

fn open_transcriber() -> Result<Transcriber> {
    let pair = shared_pair()?;
    let tagger = Tagger::open(&models::root()?.join(CED_MODEL))?;
    Transcriber::open(pair, tagger, CEILING_MIB)
}

/// Listening's state: nothing preloads, so "not loaded" alone cannot tell a load in flight.
pub(crate) fn listening_state() -> ModelState {
    ENCODER.state()
}

pub(crate) fn is_listening_loaded() -> bool {
    ENCODER.is_loaded()
}

pub(crate) fn is_listening_loading() -> bool {
    ENCODER.is_loading()
}

pub(crate) fn is_listening_failed() -> bool {
    ENCODER.is_failed()
}

#[cfg(test)]
pub(crate) fn test_set_listening_state(state: ModelState) {
    ENCODER.test_set_state(state);
}

/// Retry the listening tier after a `Failed` state, or start it when it has not been asked for yet:
/// a load that failed must never stay off until the owner opens Settings.
pub(crate) fn retry_listening() {
    ENCODER.retry();
}

pub(crate) fn spawn_listening_init() {
    ENCODER.spawn_background_init();
}

pub(crate) fn is_transcriber_failed() -> bool {
    TRANSCRIBER.is_failed()
}

pub(crate) fn retry_transcription() {
    TRANSCRIBER.retry();
}

/// Demand the full engine now: its load overlaps the recording instead of delaying the end.
pub(crate) fn spawn_transcriber_init() {
    TRANSCRIBER.spawn_background_init();
}

pub(crate) async fn ensure_ready_once(announce: impl FnOnce(&Path)) -> Result<()> {
    TRANSCRIBER.ensure_ready_once(announce).await
}

/// One recording into words: the whole file, decoded — here when the codec is one this process
/// reads, else through the product's own ffmpeg — and read by the engine. `timeout` bounds the pass
/// alone.
pub(crate) async fn transcribe_file_async(path: &Path, timeout: Duration) -> Result<String> {
    let (samples, rate) = decode::samples_of(path).await?;
    transcribe_samples(samples, rate, timeout).await
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct Segment {
    pub(crate) start: f64,
    pub(crate) end: f64,
    pub(crate) text: Option<String>,
    pub(crate) label: Option<String>,
}

/// What one pass read: the regions of the pieces it got through, how many of the pieces it was
/// given those were, and why it stopped when a piece could not be read.
pub(crate) struct Read {
    pub(crate) regions: Vec<Segment>,
    pub(crate) pieces: usize,
    /// The piece the pass could not read, with everything before it kept.
    pub(crate) failure: Option<anyhow::Error>,
}

/// Pieces of one recording, each with its start offset, read in one run before `deadline`.
pub(crate) async fn transcribe_pieces(
    pieces: &[(PathBuf, f64)],
    deadline: Instant,
) -> Result<Read> {
    if pieces.is_empty() {
        return Ok(Read {
            regions: Vec::new(),
            pieces: 0,
            failure: None,
        });
    }
    let pieces = pieces
        .iter()
        .map(|(path, offset)| Piece::File {
            path: path.clone(),
            offset: *offset,
        })
        .collect();
    read_pieces(pieces, deadline, INFERENCE_TIMEOUT).await
}

pub(crate) async fn transcribe_samples(
    samples: Vec<f32>,
    rate: u32,
    timeout: Duration,
) -> Result<String> {
    anyhow::ensure!(!samples.is_empty(), "the recording holds no samples");
    let pieces = vec![Piece::Memory { samples, rate }];
    let read = read_pieces(pieces, Instant::now() + timeout, Duration::ZERO).await?;
    Ok(compose(&read.regions))
}

enum Piece {
    File { path: PathBuf, offset: f64 },
    Memory { samples: Vec<f32>, rate: u32 },
}

/// One pass at a time, held by the pass rather than its caller: a caller that reaches its deadline
/// returns, and the pass keeps the engine until it really stops.
static PASS: LazyLock<Arc<tokio::sync::Mutex<()>>> =
    LazyLock::new(|| Arc::new(tokio::sync::Mutex::new(())));

/// Read every piece in one pass over the loaded engine, decoded and transcribed in one blocking
/// task. The pass stops between pieces once `deadline` has passed, so a long recording leaves the
/// rest to the next look.
///
/// `deadline` counts from the caller's ask, so the permit wait is inside it. `grace` is how much
/// longer the one piece in flight may run: a media read allows a piece's own bound because it
/// caches every finished piece, while a caller with nowhere to resume allows none.
async fn read_pieces(pieces: Vec<Piece>, deadline: Instant, grace: Duration) -> Result<Read> {
    // The machine-wide root before anything else, created when it is missing: a path that cannot be
    // created is a failure naming it, never a substitute location.
    let dir = models::root()?;
    // Nothing preloads the engine: the first operation that needs it loads it, or waits out the
    // load a voice press started.
    let Some(transcriber) = TRANSCRIBER.acquire(&dir).await else {
        anyhow::bail!(
            "{}",
            models::unloaded_message(&dir, Purpose::Recognition, is_transcriber_failed())
        );
    };

    let shutdown = crate::shutdown::shutdown_token();
    let pass_guard = tokio::select! {
        pass = PASS.clone().lock_owned() => pass,
        () = shutdown.cancelled() => {
            return Err(anyhow::Error::new(Interrupted));
        }
        () = tokio::time::sleep_until(tokio::time::Instant::from_std(deadline)) => {
            return Err(anyhow::Error::new(InferenceTimedOut));
        }
    };
    if Instant::now() >= deadline {
        return Err(anyhow::Error::new(InferenceTimedOut));
    }
    let has_pieces = !pieces.is_empty();
    let pass = tokio::task::spawn_blocking(move || {
        // The guard rides with the pass, so the engine stays taken until this task really ends.
        let _pass = pass_guard;
        let mut engine = transcriber.lock().unwrap_poison();
        read_all(&mut engine, pieces, deadline)
    });

    // The pass stops at the deadline; the one piece in flight is the grace this wrapper allows.
    let abandon = tokio::time::Instant::from_std(deadline + grace);
    let outcome = tokio::select! {
        joined = tokio::time::timeout_at(abandon, pass) => joined,
        () = shutdown.cancelled() => {
            return Err(anyhow::Error::new(Interrupted));
        }
    };
    match outcome {
        Ok(Ok(read)) if read.pieces == 0 && read.failure.is_some() => {
            let failure = read
                .failure
                .unwrap_or_else(|| anyhow::anyhow!("no piece was read"));
            Err(failure.context("the recording could not be transcribed"))
        }
        // The deadline can pass after the check above but before the first piece starts: that is a
        // timeout, never an empty transcript.
        Ok(Ok(read)) if has_pieces && read.pieces == 0 => {
            Err(anyhow::Error::new(InferenceTimedOut))
        }
        Ok(Ok(read)) => Ok(read),
        Ok(Err(join)) => Err(anyhow::anyhow!("Inference task panicked: {join}")),
        Err(_elapsed) => Err(anyhow::Error::new(InferenceTimedOut)),
    }
}

/// Read every piece over the locked engine, each region moved into the recording's own time base,
/// stopping at `deadline` and at the first unreadable piece.
fn read_all(engine: &mut Transcriber, pieces: Vec<Piece>, deadline: Instant) -> Read {
    let mut read = Read {
        regions: Vec::new(),
        pieces: 0,
        failure: None,
    };
    for piece in pieces {
        if Instant::now() >= deadline {
            break;
        }
        match read_piece(engine, piece) {
            Ok(regions) => {
                read.pieces += 1;
                read.regions.extend(regions);
            }
            Err(error) => {
                read.failure = Some(error);
                break;
            }
        }
    }
    read
}

fn read_piece(engine: &mut Transcriber, piece: Piece) -> Result<Vec<Segment>> {
    let (samples, rate, offset) = match piece {
        Piece::File { path, offset } => {
            let (samples, rate) = decode::decode_file_in_process(&path).map_err(|error| {
                // Temp-file path, not the owner's; the caller gets the typed `Unreadable` failure.
                tracing::warn!(path = %path.display(), %error, "A transcribed piece could not be decoded");
                anyhow::Error::new(Unreadable)
            })?;
            (samples, rate, offset)
        }
        Piece::Memory { samples, rate } => (samples, rate, 0.0),
    };
    if samples.is_empty() {
        return Ok(Vec::new());
    }
    let heard = engine.transcribe(&samples, rate)?;
    Ok(heard
        .regions
        .into_iter()
        .map(|region| segment(offset, heard.sample_rate, region))
        .collect())
}

/// One region of a piece as a segment of the whole recording: the marks moved by the piece's
/// offset.
#[expect(
    clippy::cast_precision_loss,
    reason = "a sample index is exact in f64 far past any recording a machine can hold"
)]
fn segment(offset: f64, rate: u32, region: Region) -> Segment {
    let at = |samples: usize| offset + samples as f64 / f64::from(rate);
    Segment {
        start: at(region.start),
        end: at(region.end),
        text: region.text,
        label: region.label,
    }
}

/// The loaded window listener, or why it is not there. Taking it counts as a use, so an enrolment
/// keeps the tier alive.
fn listener() -> Result<Arc<Mutex<Listener>>> {
    ENCODER
        .engine()
        .context("the listening engine is not loaded")
}

pub(crate) fn embed_clip(samples: &[f32]) -> Result<Vec<f32>> {
    let listener = listener()?;
    let mut listener = listener.lock().unwrap_poison();
    listener.embed(samples)
}

pub(crate) fn embed_pair(first: &[f32], second: &[f32]) -> Result<[Vec<f32>; PAIR]> {
    let listener = listener()?;
    let mut listener = listener.lock().unwrap_poison();
    listener.embed_pair(first, second)
}

pub(crate) fn embed_clips(clips: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let Ok(listener) = listener() else {
        tracing::warn!("embed_clips: the listening engine is not loaded");
        return Vec::new();
    };
    let mut listener = listener.lock().unwrap_poison();
    clips
        .iter()
        .filter_map(|clip| match listener.embed(clip) {
            Ok(embedding) => Some(embedding),
            Err(e) => {
                tracing::warn!(
                    "Failed to embed a {}-sample clip: {e} — skipping",
                    clip.len()
                );
                None
            }
        })
        .collect()
}

/// The words a batch holds, in order, with [`UNTRANSCRIBED`] standing once per run of unread
/// speech.
fn compose(segments: &[Segment]) -> String {
    let mut text = String::new();
    let mut marked = false;
    for segment in segments {
        if let Some(read) = &segment.text {
            push_words(&mut text, read);
            marked = false;
        } else if segment.label.as_deref().is_some_and(is_speech_label) {
            if !marked {
                push_words(&mut text, UNTRANSCRIBED);
            }
            marked = true;
        } else {
            marked = false;
        }
    }
    text
}

fn push_words(into: &mut String, words: &str) {
    let words = words.trim();
    if words.is_empty() {
        return;
    }
    if !into.is_empty() {
        into.push(' ');
    }
    into.push_str(words);
}

/// The labeller's class names that say the audio there is speech or singing. The engine labels
/// every region it read nothing from but no longer exports which classes count as speech, so that
/// call is the product's: a class this list misses renders as background sound.
const SPEECH_LABELS: &[&str] = &[
    "Speech",
    "Male speech, man speaking",
    "Female speech, woman speaking",
    "Child speech, kid speaking",
    "Conversation",
    "Narration, monologue",
    "Babbling",
    "Children shouting",
    "Whispering",
    "Speech synthesizer",
    "Hubbub, speech noise, speech babble",
    "Singing",
    "Choir",
    "Yodeling",
    "Chant",
    "Mantra",
    "Male singing",
    "Female singing",
    "Child singing",
    "Synthetic singing",
    "Rapping",
    "Humming",
    "Vocal music",
    "A capella",
    "Song",
    "Lullaby",
];

/// Whether a tagger label says the audio there is speech or singing — the rule a transcript's
/// marker and a media timeline both follow.
pub(crate) fn is_speech_label(label: &str) -> bool {
    let label = label.trim();
    SPEECH_LABELS
        .iter()
        .any(|class| label.eq_ignore_ascii_case(class))
}

const SILENCE_LABEL: &str = "Silence";

/// Whether a tagger label says the audio there is silence — the counterpart of [`is_speech_label`],
/// kept beside it so a renamed class cannot slip past one of them.
pub(crate) fn is_silence_label(label: &str) -> bool {
    label.trim().eq_ignore_ascii_case(SILENCE_LABEL)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn heard(start: f64, end: f64, text: Option<&str>, label: Option<&str>) -> Segment {
        Segment {
            start,
            end,
            text: text.map(str::to_string),
            label: label.map(str::to_string),
        }
    }

    #[test]
    fn unread_speech_is_marked_once_per_stretch() {
        let text = compose(&[
            heard(0.0, 1.0, Some("hello there"), None),
            heard(1.0, 2.0, None, Some("Speech")),
            heard(2.0, 3.0, None, Some("Male speech, man speaking")),
            heard(3.0, 4.0, Some("how are you"), None),
            heard(4.0, 5.0, None, Some("Speech")),
        ]);
        assert_eq!(
            text,
            format!("hello there {UNTRANSCRIBED} how are you {UNTRANSCRIBED}")
        );
    }

    #[test]
    fn a_recording_the_engine_could_not_read_still_says_so() {
        let text = compose(&[heard(0.0, 1.0, None, Some("Speech"))]);
        assert_eq!(text, UNTRANSCRIBED);
    }
}
