//! Media understanding: one path from a video or a recording to what a model reads.
//!
//! A video is never handed over whole: it is probed, its frames sampled across the clip, its sound
//! track transcribed with timestamps and labelled, and the three rendered as one timeline in time
//! order. A recording takes the same path without frames.
//!
//! Frames reach the model as pictures of four: a 2×2 grid in reading order, each picture labelled
//! with the frames it holds.
//!
//! What a file *is* comes from the probe, never its name ([`is_media_path`] only decides whether
//! the probe is worth a process). The sound track is transcribed whole, in five-minute pieces,
//! once: regions are cached under the storage root ([`transcript`]), keyed by path, size and mtime.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use crate::ffmpeg::{self, ClipInfo, FfmpegError};
use crate::speech::Segment;
use crate::util::ModelText;

mod transcript;

/// How much of a track an overview shows; the rest is read by window.
const OVERVIEW_SECONDS: f64 = 600.0;

/// An overview's frames: one per second, never fewer than eight, spread across the clip.
const OVERVIEW_FRAMES_MIN: u32 = 8;
const OVERVIEW_FRAME_SIDE: u32 = 512;

const WINDOW_FRAMES_PER_SECOND: f64 = 2.0;
const WINDOW_FRAME_SIDE: u32 = 768;

/// The most frames one read attaches, whichever stretch it covers: six pictures of four.
const FRAMES_MAX: u32 = 24;

/// How many frames one picture carries: four, in reading order — left to right, then the next row.
/// The last picture of a read may hold fewer, its remaining cells blank.
const PICTURE_CELLS: usize = 4;

/// How far short of the asked stretch a pass may stop and still count as read.
const COVERAGE_SLACK: f64 = 1.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Video,
    Audio,
}

/// The stretch of a media file a read covers, in seconds.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Window {
    /// The whole clip at overview density: frames spread across all of it, transcript capped at
    /// [`OVERVIEW_SECONDS`].
    Overview,
    /// `start` seconds in, for `length` seconds — to the end when absent.
    Span { start: f64, length: Option<f64> },
}

pub(crate) struct Reading {
    /// The file read, so a surface attaching the pictures cannot be told another.
    pub(crate) path: PathBuf,
    pub(crate) text: String,
    /// The extraction the timeline names, removed on drop.
    strip: Option<ffmpeg::Frames>,
}

pub(crate) struct Picture {
    pub(crate) data_uri: String,
    pub(crate) size: (u32, u32),
    /// The 1-based numbers of the frames this picture holds, in cell order.
    frames: Vec<usize>,
}

impl Picture {
    /// The frames it holds, as the timeline numbers them: `frames 1–4`, or `frames 1–2, 4`.
    pub(crate) fn frames_text(&self) -> String {
        frame_numbers(&self.frames)
    }
}

impl Reading {
    /// The frames in timeline order, each with the second it marks.
    fn frames(&self) -> &[(PathBuf, f64)] {
        self.strip.as_ref().map_or(&[], ffmpeg::Frames::frames)
    }

    /// The frames as the pictures a model reads; a picture with no readable frame is left out.
    pub(crate) async fn pictures(&self) -> Vec<Picture> {
        let mut pictures = Vec::with_capacity(self.frames().len().div_ceil(PICTURE_CELLS));
        for (index, group) in self.frames().chunks(PICTURE_CELLS).enumerate() {
            if let Some(picture) = picture(group, index * PICTURE_CELLS + 1).await {
                pictures.push(picture);
            }
        }
        pictures
    }
}

/// One picture from `group`, whose first frame is numbered `first`; `None` when none could be read.
async fn picture(group: &[(PathBuf, f64)], first: usize) -> Option<Picture> {
    let mut cells = Vec::with_capacity(group.len());
    for (index, (jpeg, _)) in group.iter().enumerate() {
        match tokio::fs::read(jpeg).await {
            Ok(bytes) => cells.push((index, first + index, bytes)),
            Err(error) => tracing::warn!(
                path = %jpeg.display(),
                %error,
                "A frame could not be read"
            ),
        }
    }
    crate::util::with_block_in_place(|| compose(&cells))
}

/// One picture: the cells two by two, JPEG-encoded; `None` when none decoded.
fn compose(cells: &[(usize, usize, Vec<u8>)]) -> Option<Picture> {
    let mut frames = Vec::with_capacity(cells.len());
    for (cell, number, jpeg) in cells {
        match image::load_from_memory(jpeg) {
            Ok(frame) => frames.push((*cell, *number, frame)),
            Err(error) => tracing::warn!(frame = number, %error, "A frame could not be decoded"),
        }
    }
    // One cell size for the grid, so frames keep their aspect ratio.
    let (width, height) = frames
        .iter()
        .fold((0u32, 0u32), |(width, height), (_, _, frame)| {
            (width.max(frame.width()), height.max(frame.height()))
        });
    if width == 0 || height == 0 {
        return None;
    }
    let mut canvas = image::RgbImage::from_pixel(width * 2, height * 2, image::Rgb([0, 0, 0]));
    for (cell, _, frame) in &frames {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "a picture's cell index is 0..4"
        )]
        let (column, row) = ((cell % 2) as u32, (cell / 2) as u32);
        image::imageops::replace(
            &mut canvas,
            &frame.to_rgb8(),
            i64::from(column * width),
            i64::from(row * height),
        );
    }
    let mut jpeg = Vec::new();
    // The frames were cut at this quality, so the grid loses about as much again.
    if let Err(error) =
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, ffmpeg::FRAME_QUALITY)
            .encode_image(&canvas)
    {
        tracing::warn!(%error, "A picture could not be encoded");
        return None;
    }
    Some(Picture {
        data_uri: crate::util::jpeg_data_uri(&jpeg),
        size: canvas.dimensions(),
        frames: frames.iter().map(|(_, number, _)| *number).collect(),
    })
}

/// Which frames each picture holds and the grid's layout: an arriving message has no tool
/// description to carry it.
fn pictures_attached(pictures: &[Picture]) -> String {
    let list = pictures
        .iter()
        .enumerate()
        .map(|(index, picture)| format!("picture {}: {}", index + 1, picture.frames_text()))
        .collect::<Vec<_>>()
        .join("; ");
    format!(
        "The frames are attached as {} {} of four, left to right then the next row — {list}.",
        pictures.len(),
        plural(pictures.len(), "picture", "pictures"),
    )
}

/// Frame numbers as one phrase, runs as ranges: `frames 1–2, 4`.
fn frame_numbers(frames: &[usize]) -> String {
    let list = frames
        .chunk_by(|a, b| *a + 1 == *b)
        .map(|run| {
            let (first, last) = (run[0], run[run.len() - 1]);
            if first == last {
                first.to_string()
            } else {
                format!("{first}–{last}")
            }
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!("{} {list}", plural(frames.len(), "frame", "frames"))
}

/// Why a read could not answer: a file that cannot be decoded is not a missing tool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum MediaError {
    /// The product's own half could not do it.
    Unavailable(String),
    /// The file cannot be read as media at all.
    Undecodable,
    /// The product asked its own media code for something it cannot do.
    Malformed(String),
    /// The file holds neither picture nor sound track.
    NoTracks,
    /// The track is there and could not be recognised.
    SoundTrack(String),
    /// Another read of the same file is still transcribing it.
    Busy,
    Stopping,
    /// A decode ran past its bound.
    TimedOut,
}

impl MediaError {
    /// The failure's own detail, without the sentence [`MediaError::message`] wraps it in.
    fn detail(&self) -> String {
        match self {
            Self::SoundTrack(reason) => reason.clone(),
            other => other.message(),
        }
    }

    /// What a surface says when the clip it produced could not be read: one sentence, so the
    /// arrival paths cannot drift.
    pub(crate) fn unreadable(&self) -> String {
        format!("The clip could not be read: {}.", self.message())
    }

    pub(crate) fn message(&self) -> String {
        match self {
            Self::Unavailable(reason) => {
                format!("the product's own ffmpeg is not usable ({reason})")
            }
            Self::Undecodable => "the file could not be decoded as media".to_string(),
            Self::Malformed(reason) => {
                format!("the product's own media call was malformed ({reason})")
            }
            Self::NoTracks => "the file holds neither a picture nor a sound track".to_string(),
            Self::SoundTrack(reason) => {
                format!("the sound track could not be recognised ({reason})")
            }
            Self::Busy => "another read is still transcribing this file".to_string(),
            // The engine's own words for the condition, so the two cannot drift.
            Self::Stopping => crate::speech::Interrupted.to_string(),
            Self::TimedOut => "the decode ran past its time bound".to_string(),
        }
    }
}

impl From<FfmpegError> for MediaError {
    fn from(error: FfmpegError) -> Self {
        match error {
            FfmpegError::Unavailable(reason) => Self::Unavailable(reason),
            // The probe decides whether a picture or a track is there, so a decode reporting either
            // missing failed.
            FfmpegError::NoVideoTrack | FfmpegError::NoAudioTrack | FfmpegError::Undecodable => {
                Self::Undecodable
            }
            FfmpegError::InvalidOptions(reason) => Self::Malformed(reason.to_string()),
            FfmpegError::TimedOut => Self::TimedOut,
        }
    }
}

/// Whether a path names a container the product reads as media; the probe decides what it holds.
pub(crate) fn is_media_path(path: &Path) -> bool {
    crate::util::is_video_extension(path) || crate::util::is_audio_extension(path)
}

/// Read one media file for `window`. The frames and the track are taken at once, and neither
/// failure sinks the other.
pub(crate) async fn read(path: &Path, window: Window) -> Result<Reading, MediaError> {
    let info = ffmpeg::probe(path).await?;
    let kind = kind_of(&info)?;
    let duration = info.duration.as_secs_f64();
    let span = window.span(duration);
    // A read beginning past the file's end has nothing to decode; the timeline says the second it
    // asked for, not the end it was clamped to.
    if let Some(start) = starts_late(window, duration) {
        return Ok(Reading {
            path: path.to_path_buf(),
            text: past_the_end(path, kind, &info, start),
            strip: None,
        });
    }
    // Boxed: the two passes hold a decode and a transcription apiece, and the read's future must
    // stay small.
    let frame_pass = Box::pin(async {
        match kind {
            Kind::Video => Some(frames(path, window, info.picture_length().as_secs_f64()).await),
            Kind::Audio => None,
        }
    });
    let track = Box::pin(async {
        if info.has_audio {
            Some(transcript::regions(path, &info).await)
        } else {
            None
        }
    });
    let (frame_pass, track) = tokio::join!(frame_pass, track);
    let (strip, frame_failure) = match frame_pass {
        Some(Ok(strip)) => (strip, None),
        Some(Err(error)) => {
            tracing::warn!(
                path = %path.display(),
                reason = %error.message(),
                "A clip's frames could not be taken"
            );
            (None, Some(error))
        }
        None => (None, None),
    };
    let sound = match track {
        Some(transcribed) => match transcribed.failure {
            Some(error) if transcribed.reached <= 0.0 => Sound::Failed(error),
            stopped => Sound::Heard {
                regions: transcribed.regions,
                reached: transcribed.reached,
                stopped,
            },
        },
        None => Sound::Absent,
    };
    let text = render(&Timeline {
        path,
        kind,
        info: &info,
        window,
        span,
        frames: strip.as_ref().map_or(&[], ffmpeg::Frames::frames),
        frame_failure: frame_failure.as_ref(),
        sound: &sound,
    });
    Ok(Reading {
        path: path.to_path_buf(),
        text,
        strip,
    })
}

/// The arrival form: the timeline, the line naming each picture's frames, then those pictures as
/// the `[IMAGE:]` markers the model reads, in that order. Answers whether it attached any.
/// The timeline is untrusted (it carries transcribed speech); the product's picture line and
/// markers are trusted.
pub(crate) async fn inline(reading: &Reading) -> (ModelText, bool) {
    let pictures = reading.pictures().await;
    let mut text = ModelText::untrusted(reading.text.clone());
    if !pictures.is_empty() {
        text.push_trusted(format!("\n{}", pictures_attached(&pictures)));
        for picture in &pictures {
            text.push_trusted(format!("\n[IMAGE:{}]", picture.data_uri));
        }
    }
    (text, !pictures.is_empty())
}

fn kind_of(info: &ClipInfo) -> Result<Kind, MediaError> {
    match (info.dimensions.is_some(), info.has_audio) {
        (true, _) => Ok(Kind::Video),
        (false, true) => Ok(Kind::Audio),
        (false, false) => Err(MediaError::NoTracks),
    }
}

#[derive(Debug, Clone, Copy)]
struct Span {
    start: f64,
    end: f64,
}

impl Span {
    fn length(self) -> f64 {
        (self.end - self.start).max(0.0)
    }
}

impl Window {
    /// The stretch whose transcript this window shows; an overview stops where its cap does.
    fn span(self, duration: f64) -> Span {
        match self {
            Self::Overview => Span {
                start: 0.0,
                end: duration.min(OVERVIEW_SECONDS),
            },
            Self::Span { start, length } => {
                let start = start.clamp(0.0, duration);
                let end = length.map_or(duration, |length| start + length.max(0.0));
                Span {
                    start,
                    end: end.min(duration),
                }
            }
        }
    }

    /// The stretch the frames come from: an overview spreads them across the whole clip.
    fn frame_span(self, duration: f64) -> Span {
        match self {
            Self::Overview => Span {
                start: 0.0,
                end: duration,
            },
            Self::Span { .. } => self.span(duration),
        }
    }
}

struct FramePlan {
    marks: Vec<f64>,
    side: u32,
}

impl FramePlan {
    /// `picture` is how long the picture stream runs: frames spread over that, never over a longer
    /// container.
    fn of(window: Window, picture: f64) -> Self {
        let span = window.frame_span(picture);
        let length = span.length();
        let (side, per_second, min) = match window {
            Window::Overview => (OVERVIEW_FRAME_SIDE, 1.0, OVERVIEW_FRAMES_MIN),
            Window::Span { .. } => (WINDOW_FRAME_SIDE, WINDOW_FRAMES_PER_SECOND, 1),
        };
        // Nothing to spread over — at or past the end, or a length the probe could not give.
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a clip's length in whole frames fits u32 by the count's own ceiling"
        )]
        let count = if length <= 0.0 {
            0
        } else {
            ((length * per_second) as u32).clamp(min, FRAMES_MAX)
        };
        // A zero count yields no marks, so the step only matters when there are frames.
        let step = length / f64::from(count.max(1));
        let mut marks: Vec<f64> = (0..count)
            .map(|index| span.start + f64::from(index) * step)
            .collect();
        if marks.is_empty() && matches!(window, Window::Overview) {
            marks.push(span.start);
        }
        Self { marks, side }
    }
}

async fn frames(
    path: &Path,
    window: Window,
    picture: f64,
) -> Result<Option<ffmpeg::Frames>, MediaError> {
    // Frames are planned over the picture stream, never the container.
    let plan = FramePlan::of(window, picture);
    if plan.marks.is_empty() {
        return Ok(None);
    }
    // A decoder can answer with fewer frames than planned; what it wrote is what the timeline
    // names.
    Ok(Some(
        ffmpeg::extract_frames(
            path,
            ffmpeg::FrameOptions {
                marks: &plan.marks,
                max_side: plan.side,
            },
        )
        .await?,
    ))
}

enum Sound {
    /// The recogniser's regions, the second the pass reached, and why it could not finish.
    Heard {
        regions: Vec<Segment>,
        reached: f64,
        stopped: Option<MediaError>,
    },
    Absent,
    /// The track is there and nothing could be read from it.
    Failed(MediaError),
}

struct Line {
    start: f64,
    end: f64,
    text: String,
}

struct Timeline<'a> {
    path: &'a Path,
    kind: Kind,
    info: &'a ClipInfo,
    window: Window,
    span: Span,
    /// The frames taken, each with the second it marks, in timeline order.
    frames: &'a [(PathBuf, f64)],
    frame_failure: Option<&'a MediaError>,
    sound: &'a Sound,
}

/// The timeline's first line: what the file is, how long, how many frames.
fn header(path: &Path, kind: Kind, info: &ClipInfo, frames: usize) -> String {
    let size = info
        .dimensions
        .map(|(width, height)| format!(", {width}x{height}"))
        .unwrap_or_default();
    let duration = clock(info.duration.as_secs_f64());
    match kind {
        Kind::Video => format!(
            "Video {} — {duration}{size}, {frames} {}",
            path.display(),
            plural(frames, "frame", "frames"),
        ),
        Kind::Audio => format!("Audio {} — {duration}{size}", path.display()),
    }
}

fn past_the_end(path: &Path, kind: Kind, info: &ClipInfo, start: f64) -> String {
    format!(
        "{}\nThe read starts at {}, past the end of the {} file.",
        header(path, kind, info, 0),
        clock(start),
        clock(info.duration.as_secs_f64()),
    )
}

fn starts_late(window: Window, duration: f64) -> Option<f64> {
    match window {
        Window::Span { start, .. } if start >= duration && duration > 0.0 => Some(start),
        _ => None,
    }
}

/// One strip in time order: frames and speech lines with their marks, a sound label where no
/// speech.
fn render(timeline: &Timeline<'_>) -> String {
    let mut out = header(
        timeline.path,
        timeline.kind,
        timeline.info,
        timeline.frames.len(),
    );
    if let Some(error) = timeline.frame_failure {
        let _ = write!(out, "\nThe frames could not be taken: {}.", error.detail());
    }
    match timeline.sound {
        Sound::Absent => out.push_str("\nThis video has no sound track."),
        // The recogniser's own failure is worded as one; anything else says what it was.
        Sound::Failed(error @ MediaError::SoundTrack(_)) => {
            let _ = write!(
                out,
                "\nThe sound track could not be recognised: {}.",
                error.detail()
            );
        }
        Sound::Failed(error) => {
            let _ = write!(
                out,
                "\nThe sound track could not be read: {}.",
                error.message()
            );
        }
        // A piece that could not be read cut this stretch short: the lines before it are here, and
        // this says where it stopped.
        Sound::Heard {
            stopped: Some(error),
            ..
        } if !timeline.read_through() => {
            let _ = write!(
                out,
                "\nThe sound track could not be read past {} of {}: {}.",
                clock(timeline.heard()),
                clock(timeline.track()),
                error.detail()
            );
        }
        Sound::Heard { .. } => {}
    }

    let lines = timeline.lines();
    // A stretch the pass never reached is not a silent one.
    if timeline.sound.is_heard() && lines.is_empty() && timeline.read_through() {
        out.push_str("\nNothing was heard in this stretch.");
    }
    let mut frames = timeline
        .frames
        .iter()
        .map(|(path, at)| (path.as_path(), *at))
        .enumerate()
        .peekable();
    let mut lines = lines.into_iter().peekable();
    while frames.peek().is_some() || lines.peek().is_some() {
        let take_frame = match (frames.peek(), lines.peek()) {
            (Some((_, (_, at))), Some(line)) => *at <= line.start,
            (Some(_), None) => true,
            (None, _) => false,
        };
        if take_frame {
            if let Some((index, (_, at))) = frames.next() {
                let _ = write!(out, "\n{} [frame {}]", mark(at), index + 1);
            }
        } else if let Some(line) = lines.next() {
            // A stretch shorter than the clock's resolution gets one mark, not an empty range.
            let (start, end) = (clock(line.start), clock(line.end));
            if start == end {
                let _ = write!(out, "\n{start} {}", line.text);
            } else {
                let _ = write!(out, "\n{start}–{end} {}", line.text);
            }
        }
    }
    if let Some(cap) = timeline.coverage_note() {
        let _ = write!(out, "\n{cap}");
    }
    out
}

impl Timeline<'_> {
    /// The second the transcript reaches: the track's end when the pass finished, less when it
    /// stopped early.
    fn heard(&self) -> f64 {
        match self.sound {
            Sound::Heard { reached, .. } => *reached,
            Sound::Absent | Sound::Failed(_) => self.span.start,
        }
    }

    fn lines(&self) -> Vec<Line> {
        let Sound::Heard { regions, .. } = self.sound else {
            return Vec::new();
        };
        let mut lines: Vec<Line> = Vec::new();
        for region in regions {
            let start = region.start.max(self.span.start);
            let end = region.end.min(self.span.end);
            if end <= start {
                continue;
            }
            let text = match (&region.text, region.label.as_deref()) {
                (Some(text), _) => text.trim().to_string(),
                (None, Some(label)) if crate::speech::is_speech_label(label) => {
                    crate::speech::UNTRANSCRIBED.to_string()
                }
                // Silence is not a sound: the marks already say it.
                (None, Some(label)) if crate::speech::is_silence_label(label) => continue,
                (None, Some(label)) => format!("({label})"),
                // The engine labels every region no reading produced, so neither label is a pair
                // its contract rules out.
                (None, None) => continue,
            };
            // A run the recogniser cut into pieces is one line.
            match lines.last_mut() {
                Some(last) if last.text == text && last.end >= start => last.end = end,
                _ => lines.push(Line { start, end, text }),
            }
        }
        lines
    }

    /// The note a transcript that stops short carries, so a timeline never implies the rest is
    /// silent: an overview capped at [`OVERVIEW_SECONDS`], or a bounded pass out of time. Measured
    /// against the sound track, never the container.
    fn coverage_note(&self) -> Option<String> {
        if !self.sound.is_heard() || self.sound.stopped() {
            return None;
        }
        // What there is to read in this window, and in the whole track.
        let track = self.track();
        let available = self.span.end.min(track);
        let capped =
            matches!(self.window, Window::Overview) && self.span.end < track - COVERAGE_SLACK;
        (!self.read_through() || capped).then(|| {
            format!(
                "The transcript covers 0:00–{} of {} — read further with offset/limit.",
                clock(self.heard().min(available)),
                clock(track)
            )
        })
    }

    /// Whether the pass reached the end of what this window covers: a stretch is silent only if
    /// read.
    fn read_through(&self) -> bool {
        self.heard() >= self.span.end.min(self.track()) - COVERAGE_SLACK
    }

    /// The sound track's own length, which can be less than the container's.
    fn track(&self) -> f64 {
        self.info.sound_length().as_secs_f64()
    }
}

impl Sound {
    fn is_heard(&self) -> bool {
        matches!(self, Self::Heard { .. })
    }

    /// Whether something the pass could not get past cut the track short.
    fn stopped(&self) -> bool {
        matches!(
            self,
            Self::Heard {
                stopped: Some(_),
                ..
            }
        )
    }
}

fn plural(count: usize, one: &'static str, many: &'static str) -> &'static str {
    if count == 1 { one } else { many }
}

fn clock(seconds: f64) -> String {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a clip's length in whole seconds fits u64"
    )]
    spelled(seconds.max(0.0) as u64)
}

/// A frame's mark: [`clock`] with a tenth added where the whole second cannot tell two frames
/// apart.
fn mark(seconds: f64) -> String {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a clip's length in tenths of a second fits u64"
    )]
    let tenths = (seconds.max(0.0) * 10.0).round() as u64;
    let whole = spelled(tenths / 10);
    match tenths % 10 {
        0 => whole,
        part => format!("{whole}.{part}"),
    }
}

fn spelled(total: u64) -> String {
    let (hours, minutes, seconds) = (total / 3600, total % 3600 / 60, total % 60);
    if hours > 0 {
        format!("{hours}:{minutes:02}:{seconds:02}")
    } else {
        format!("{minutes}:{seconds:02}")
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    fn info(seconds: u64, dimensions: Option<(u32, u32)>, has_audio: bool) -> ClipInfo {
        ClipInfo {
            duration: Duration::from_secs(seconds),
            dimensions,
            has_audio,
            picture: dimensions.map(|_| Duration::from_secs(seconds)),
            sound: has_audio.then_some(Duration::from_secs(seconds)),
            bytes: 1024,
        }
    }

    /// Frames as the renderer sees them: paths and marks, with no extraction behind them.
    fn frame_strip(marks: &[f64]) -> Vec<(PathBuf, f64)> {
        marks
            .iter()
            .map(|at| (PathBuf::from(format!("frame-{at}.jpg")), *at))
            .collect()
    }

    fn heard(start: f64, end: f64, text: Option<&str>, label: Option<&str>) -> Segment {
        Segment {
            start,
            end,
            text: text.map(str::to_string),
            label: label.map(str::to_string),
        }
    }

    fn rendered(
        clip: &ClipInfo,
        window: Window,
        strip: &[(PathBuf, f64)],
        sound: &Sound,
    ) -> String {
        let span = window.span(clip.duration.as_secs_f64());
        render(&Timeline {
            path: Path::new("/clip.mp4"),
            kind: Kind::Video,
            info: clip,
            window,
            span,
            frames: strip,
            frame_failure: None,
            sound,
        })
    }

    #[test]
    fn a_pass_that_stopped_early_says_where_it_stopped() {
        let clip = info(60, Some((640, 360)), true);
        let strip = frame_strip(&[0.0]);
        let sound = Sound::Heard {
            regions: vec![heard(0.0, 10.0, Some("Hi."), None)],
            stopped: None,
            reached: 10.0,
        };
        let text = rendered(&clip, Window::Overview, &strip, &sound);
        assert!(
            text.ends_with(
                "The transcript covers 0:00–0:10 of 1:00 — read further with offset/limit."
            ),
            "{text}"
        );
    }

    #[test]
    fn a_stretch_the_pass_never_reached_is_not_called_silent() {
        let clip = info(60, Some((640, 360)), true);
        let stopped_short = Sound::Heard {
            regions: Vec::new(),
            stopped: None,
            reached: 10.0,
        };
        let text = rendered(
            &clip,
            Window::Overview,
            &frame_strip(&[0.0]),
            &stopped_short,
        );
        assert!(
            !text.contains("Nothing was heard in this stretch."),
            "{text}"
        );

        let silent = Sound::Heard {
            regions: Vec::new(),
            stopped: None,
            reached: 60.0,
        };
        let text = rendered(&clip, Window::Overview, &frame_strip(&[0.0]), &silent);
        assert!(
            text.contains("Nothing was heard in this stretch."),
            "{text}"
        );
    }

    #[test]
    fn a_track_that_could_not_be_read_to_the_end_keeps_its_lines_and_says_where() {
        let clip = info(2530, Some((640, 360)), true);
        let sound = Sound::Heard {
            regions: vec![heard(0.0, 300.0, Some("Hi."), None)],
            stopped: Some(MediaError::SoundTrack(
                "the piece could not be decoded".to_string(),
            )),
            reached: 300.0,
        };
        let text = rendered(&clip, Window::Overview, &frame_strip(&[0.0]), &sound);
        assert!(text.contains("\n0:00–5:00 Hi."), "{text}");
        // One statement of where the pass stopped and how much of the track that is.
        assert!(
            text.contains(
                "The sound track could not be read past 5:00 of 42:10: the piece could not be \
                 decoded."
            ),
            "{text}"
        );
        assert!(!text.contains("The transcript covers"), "{text}");
        assert!(
            !text.contains("Nothing was heard in this stretch."),
            "{text}"
        );
    }

    fn frame_jpeg(colour: [u8; 3]) -> Vec<u8> {
        let mut jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, ffmpeg::FRAME_QUALITY)
            .encode_image(&image::RgbImage::from_pixel(4, 2, image::Rgb(colour)))
            .unwrap();
        jpeg
    }

    /// The cells of one picture: each frame's cell index, its number and its bytes.
    fn cells(frames: &[Vec<u8>]) -> Vec<(usize, usize, Vec<u8>)> {
        frames
            .iter()
            .enumerate()
            .map(|(index, jpeg)| (index, index + 1, jpeg.clone()))
            .collect()
    }

    #[test]
    fn four_frames_go_into_one_picture_in_reading_order() {
        let colours = [[255, 0, 0], [0, 255, 0], [0, 0, 255]];
        let picture = compose(&cells(&colours.map(frame_jpeg))).unwrap();
        assert_eq!(picture.size, (8, 4));
        assert_eq!(picture.frames_text(), "frames 1–3");
        let image = image::load_from_memory(&uri_bytes(&picture.data_uri))
            .unwrap()
            .to_rgb8();
        // Reading order: left to right, then the next row; the fourth cell stays blank.
        for (index, colour) in colours.iter().enumerate() {
            let (column, row) = (
                u32::try_from(index % 2).unwrap(),
                u32::try_from(index / 2).unwrap(),
            );
            assert!(
                near(image.get_pixel(column * 4 + 1, row * 2 + 1).0, *colour),
                "cell {index}: {:?}",
                image.get_pixel(column * 4 + 1, row * 2 + 1).0
            );
        }
        assert!(
            near(image.get_pixel(5, 3).0, [0, 0, 0]),
            "{:?}",
            image.get_pixel(5, 3).0
        );
    }

    /// A frame that cannot be decoded leaves its own cell blank rather than dropping the picture's
    /// other moments.
    #[test]
    fn a_frame_that_cannot_be_decoded_leaves_its_cell_blank() {
        let cells = [
            (0, 1, frame_jpeg([255, 0, 0])),
            (1, 2, b"not a JPEG".to_vec()),
            (2, 3, frame_jpeg([0, 255, 0])),
        ];
        let picture = compose(&cells).unwrap();
        assert_eq!(picture.frames_text(), "frames 1, 3");
        let image = image::load_from_memory(&uri_bytes(&picture.data_uri))
            .unwrap()
            .to_rgb8();
        assert!(near(image.get_pixel(1, 1).0, [255, 0, 0]));
        assert!(near(image.get_pixel(5, 1).0, [0, 0, 0]));
        assert!(near(image.get_pixel(1, 3).0, [0, 255, 0]));
    }

    /// Whether two colours survive a JPEG round trip as the same: the encoder is lossy and
    /// subsamples chroma.
    fn near(actual: [u8; 3], expected: [u8; 3]) -> bool {
        actual
            .iter()
            .zip(expected)
            .all(|(actual, expected)| actual.abs_diff(expected) < 40)
    }

    fn uri_bytes(uri: &str) -> Vec<u8> {
        use base64::Engine as _;
        base64::engine::general_purpose::STANDARD
            .decode(uri.split_once(',').expect("a data URI").1)
            .unwrap()
    }
}
