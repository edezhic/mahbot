//! The product's own ffmpeg and ffprobe: the copy the product installs itself (`install`) and the
//! operations that copy serves. A copy the owner installed is never run: every command is the
//! absolute path of the product's own build, and no `PATH` lookup is ever made.
//!
//! The operations are four: [`probe`], [`extract_frames`] (one JPEG per mark, each fitting a
//! bounded side), [`extract_audio`] (a stretch re-encoded to 16 kHz mono WAV) and
//! [`convert_audio`]. A stretch is asked for as input options, so it is seeked to rather than
//! decoded up to. Each runs under its own [`Duration`], and every output lands in a
//! [`tempfile::TempDir`] under the product's private temp root, carried by the returned guard, so
//! dropping the result removes the files. A first call installs the pair; [`convert_audio`] runs
//! only the copy already in place, so a transcription never downloads a toolchain.
//!
//! Failures are typed and distinct: [`FfmpegError::Unavailable`] is the product's own half not
//! being usable, while [`FfmpegError::Undecodable`], [`FfmpegError::NoVideoTrack`] and
//! [`FfmpegError::NoAudioTrack`] are facts about the file — and none of it can be read off the
//! tools' exit statuses, so a failed decode is settled by asking the file again.

mod install;
mod probe;

pub use install::install_on_start;
pub(crate) use install::installed;

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use tokio::process::Command;

use install::Binaries;

const PROBE_TIMEOUT: Duration = Duration::from_secs(30);

const FRAMES_TIMEOUT: Duration = Duration::from_secs(120);

const AUDIO_TIMEOUT: Duration = Duration::from_secs(300);

/// What `ffprobe` reports — the only entries the parser reads.
const PROBE_ENTRIES: &str = "format=duration:stream=codec_type,width,height,duration\
                            :stream_tags=rotate:stream_side_data=rotation\
                            :stream_disposition=attached_pic";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ClipInfo {
    pub(crate) duration: Duration,
    /// The upright size of the first video stream — rotation applied, as a viewer sees it.
    pub(crate) dimensions: Option<(u32, u32)>,
    pub(crate) has_audio: bool,
    /// The picture stream's own length when declared — it can end before the container does.
    pub(crate) picture: Option<Duration>,
    /// The sound track's own length when declared — it can end before the container does.
    pub(crate) sound: Option<Duration>,
    pub(crate) bytes: u64,
}

impl ClipInfo {
    #[must_use]
    pub(crate) fn sound_length(&self) -> Duration {
        self.sound.unwrap_or(self.duration)
    }

    #[must_use]
    pub(crate) fn picture_length(&self) -> Duration {
        self.picture.unwrap_or(self.duration)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum FfmpegError {
    Unavailable(String),
    NoVideoTrack,
    NoAudioTrack,
    Undecodable,
    TimedOut,
    InvalidOptions(&'static str),
}

#[derive(Debug)]
pub(crate) struct Frames {
    _dir: tempfile::TempDir,
    frames: Vec<(PathBuf, f64)>,
}

impl Frames {
    #[must_use]
    pub(crate) fn frames(&self) -> &[(PathBuf, f64)] {
        &self.frames
    }
}

#[derive(Debug)]
pub(crate) struct Audio {
    _dir: tempfile::TempDir,
    path: PathBuf,
}

impl Audio {
    #[must_use]
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct FrameOptions<'a> {
    pub(crate) marks: &'a [f64],
    pub(crate) max_side: u32,
}

/// The JPEG quality every frame is written at, on ffmpeg's 1–100 scale. A frame is read rather than
/// displayed, which is why 80.
pub(crate) const FRAME_QUALITY: u8 = 80;

/// The mjpeg quantiser for [`FRAME_QUALITY`], on ffmpeg's 2 (best) to 31 (worst) scale — inverted,
/// so 100 lands on 2 and 0 on 31.
const FRAME_QUANTISER: u32 = 31 - FRAME_QUALITY as u32 * 29 / 100;

/// The product's own pair, installed on first use — the crate's one entry to them.
pub(crate) async fn binaries() -> Result<Binaries, String> {
    install::ensure_installed().await
}

pub(crate) async fn probe(path: &Path) -> Result<ClipInfo, FfmpegError> {
    let bin = binaries().await.map_err(FfmpegError::Unavailable)?;
    // `probe_with` carries the bound itself, as every tool run does.
    probe_with(&bin.ffprobe, path).await
}

/// One JPEG per mark, each taken by seeking to it, so a long clip costs a seek apiece rather than a
/// decode of everything before it.
pub(crate) async fn extract_frames(
    input: &Path,
    options: FrameOptions<'_>,
) -> Result<Frames, FfmpegError> {
    if options.marks.is_empty() {
        return Err(FfmpegError::InvalidOptions("no frames were asked for"));
    }
    if options.max_side < 2 {
        return Err(FfmpegError::InvalidOptions(
            "the longest side must be at least two pixels",
        ));
    }

    let bin = binaries().await.map_err(FfmpegError::Unavailable)?;
    let dir = scratch()?;
    let deadline = Instant::now() + FRAMES_TIMEOUT;
    let mut frames = Vec::with_capacity(options.marks.len());
    let mut ran_out = false;
    for (index, at) in options.marks.iter().enumerate() {
        let into = dir.path().join(format!("frame-{index:05}.jpg"));
        // The bound is the whole extraction's, shared out. Running out of it keeps the frames
        // already taken: a long clip is worth what it managed, not nothing.
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            ran_out = true;
            break;
        }
        let args = frame_args(input, *at, Some(&into), options.max_side);
        match run_tool(&bin.ffmpeg, &args, left).await {
            Ok(output) if output.success && tokio::fs::try_exists(&into).await.unwrap_or(false) => {
                frames.push((into, *at));
            }
            // A mark with no picture — past the last frame, or a stream that stops before its
            // container does — is not a frame, and not the read's failure.
            Ok(output) => {
                tracing::debug!("ffmpeg wrote no frame at {at}: {}", output.stderr.trim());
            }
            Err(FfmpegError::TimedOut) => {
                ran_out = true;
                break;
            }
            Err(error) => return Err(error),
        }
    }
    // The bound is the product's own limit, not a fact about the file: what it cut short is the
    // answer, and nothing taken at all is the timeout it is.
    if ran_out {
        return if frames.is_empty() {
            Err(FfmpegError::TimedOut)
        } else {
            Ok(Frames { _dir: dir, frames })
        };
    }
    if frames.is_empty() {
        let replay = Decode::Frames {
            at: options.marks[0],
            side: options.max_side,
        };
        return Err(classify(&bin, input, replay).await);
    }
    Ok(Frames { _dir: dir, frames })
}

/// The audio track of `input` — the whole file, or `window` of it — as 16 kHz mono WAV, through the
/// pair installed on first use.
pub(crate) async fn extract_audio(
    input: &Path,
    window: Option<(Duration, Duration)>,
) -> Result<Audio, FfmpegError> {
    let bin = binaries().await.map_err(FfmpegError::Unavailable)?;
    audio_with(&bin, input, window).await
}

/// The whole of `input` as 16 kHz mono WAV, through the copy already in place — never one fetched:
/// a missing copy is [`FfmpegError::Unavailable`], not an install.
pub(crate) async fn convert_audio(input: &Path) -> Result<Audio, FfmpegError> {
    let Some(bin) = installed() else {
        return Err(FfmpegError::Unavailable(
            "no copy of the product's media toolchain is installed".to_string(),
        ));
    };
    audio_with(&bin, input, None).await
}

async fn audio_with(
    bin: &Binaries,
    input: &Path,
    window: Option<(Duration, Duration)>,
) -> Result<Audio, FfmpegError> {
    tokio::time::timeout(AUDIO_TIMEOUT, async {
        let dir = scratch()?;
        let path = dir.path().join("audio.wav");
        let args = audio_args(input, window, Some(&path));
        let output = run_tool(&bin.ffmpeg, &args, AUDIO_TIMEOUT).await?;
        if !output.success {
            tracing::debug!("ffmpeg extracted no audio: {}", output.stderr.trim());
            return Err(classify(bin, input, Decode::Audio(window)).await);
        }
        Ok(Audio { _dir: dir, path })
    })
    .await
    .map_err(|_| FfmpegError::TimedOut)?
}

/// `ffprobe`'s answer for one file, or [`FfmpegError::Undecodable`] when it cannot be read. The
/// file's size is the one fact `ffprobe` does not report, so it is stat'ed directly.
async fn probe_with(ffprobe: &Path, path: &Path) -> Result<ClipInfo, FfmpegError> {
    let output = run_tool(ffprobe, &probe_args(path), PROBE_TIMEOUT).await?;
    let Some(mut info) = probe::parse(&output.stdout) else {
        tracing::debug!("ffprobe could not read the file: {}", output.stderr.trim());
        return Err(FfmpegError::Undecodable);
    };
    info.bytes = tokio::fs::metadata(path)
        .await
        .map_err(|_| FfmpegError::Undecodable)?
        .len();
    Ok(info)
}

/// The decode an operation was attempting, so a failure can be replayed as it was.
#[derive(Debug, Clone, Copy)]
enum Decode {
    /// One frame at `at` seconds, fitting `side` pixels.
    Frames { at: f64, side: u32 },
    /// The audio track, over the stretch it was asked for.
    Audio(Option<(Duration, Duration)>),
}

/// Why a decode failed: an unreadable file is undecodable, a readable one lacking the track the
/// operation needed says so, and one that decodes fine means the product's own output failed.
///
/// The order matters, and none of it can be read off `ffmpeg`'s exit status: the file is asked
/// instead — its tracks first, then the operation's own decode replayed over the same stretch with
/// nowhere to write, so a file that survives exactly what failed on it failed on the product's
/// side.
async fn classify(bin: &Binaries, input: &Path, decode: Decode) -> FfmpegError {
    let info = match probe_with(&bin.ffprobe, input).await {
        Err(error) => return error,
        Ok(info) => info,
    };
    let (replay, timeout) = match decode {
        Decode::Frames { .. } if info.dimensions.is_none() => return FfmpegError::NoVideoTrack,
        Decode::Audio(_) if !info.has_audio => return FfmpegError::NoAudioTrack,
        Decode::Frames { at, side } => (frame_args(input, at, None, side), FRAMES_TIMEOUT),
        Decode::Audio(window) => (audio_args(input, window, None), AUDIO_TIMEOUT),
    };
    match run_tool(&bin.ffmpeg, &replay, timeout).await {
        Ok(output) if output.success => {
            FfmpegError::Unavailable("the product's own output could not be written".to_string())
        }
        Ok(_) => FfmpegError::Undecodable,
        Err(error) => error,
    }
}

struct Output {
    success: bool,
    stdout: Vec<u8>,
    stderr: String,
}

/// Run one of the product's own tools to completion or to its bound. Nothing is inherited: stdin is
/// null and the output is captured, so a tool can neither read the daemon's terminal nor print into
/// its streams, and a child outliving the bound is killed by dropping the future (`kill_on_drop`).
/// A child killed by a signal says nothing about the file it read, so it is not a finished run —
/// signals are a Unix notion, so the check never fires on Windows.
async fn run_tool(
    program: &Path,
    args: &[OsString],
    timeout: Duration,
) -> Result<Output, FfmpegError> {
    let mut command = Command::new(program);
    // A console program started by a console-less parent gets a visible console of its own; the
    // flag is what keeps a probe from flashing a window on Windows.
    #[cfg(target_os = "windows")]
    command.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
    command
        .args(args)
        .stdin(std::process::Stdio::null())
        .kill_on_drop(true);
    let finished = tokio::time::timeout(timeout, command.output())
        .await
        .map_err(|_| FfmpegError::TimedOut)?
        .map_err(|e| {
            FfmpegError::Unavailable(format!(
                "the product's own {} could not be started ({})",
                tool_name(program),
                e.kind()
            ))
        })?;
    if finished.status.code().is_none() {
        return Err(FfmpegError::Unavailable(format!(
            "the product's own {} was stopped before it finished",
            tool_name(program)
        )));
    }
    Ok(Output {
        success: finished.status.success(),
        stdout: finished.stdout,
        stderr: String::from_utf8_lossy_owned(finished.stderr),
    })
}

fn tool_name(program: &Path) -> String {
    program
        .file_stem()
        .and_then(std::ffi::OsStr::to_str)
        .map_or_else(|| "tool".to_string(), str::to_owned)
}

fn scratch() -> Result<tempfile::TempDir, FfmpegError> {
    tempfile::tempdir().map_err(|e| {
        FfmpegError::Unavailable(format!(
            "the product's own scratch directory could not be created ({})",
            e.kind()
        ))
    })
}

fn probe_args(input: &Path) -> Vec<OsString> {
    vec![
        "-v".into(),
        "error".into(),
        "-print_format".into(),
        "json".into(),
        "-show_entries".into(),
        PROBE_ENTRIES.into(),
        input.into(),
    ]
}

/// The stretch to sample, as input options before `-i`: the decoder starts where it was asked
/// instead of reading everything up to it. Fractional seconds, the form `ffmpeg` parses.
fn window_args(window: Option<(Duration, Duration)>) -> Vec<OsString> {
    window.map_or_else(Vec::new, |(start, length)| {
        vec![
            "-ss".into(),
            format!("{:.3}", start.as_secs_f64()).into(),
            "-t".into(),
            format!("{:.3}", length.as_secs_f64()).into(),
        ]
    })
}

/// One frame at `at` seconds: the seek is an input option, so the decoder starts at the mark and
/// stops after one picture. One fit into a square box, then the even sides the JPEG encoder needs.
/// With `into` absent the same decode runs with nowhere to write — [`classify`]'s replay.
fn frame_args(input: &Path, at: f64, into: Option<&Path>, side: u32) -> Vec<OsString> {
    let filter = format!(
        "scale={side}:{side}:force_original_aspect_ratio=decrease,\
         scale=trunc(iw/2)*2:trunc(ih/2)*2"
    );
    let mut args: Vec<OsString> = vec!["-v".into(), "error".into(), "-nostdin".into(), "-y".into()];
    args.extend([
        "-ss".into(),
        format!("{at:.3}").into(),
        "-i".into(),
        input.into(),
        "-vf".into(),
        filter.into(),
        "-frames:v".into(),
        "1".into(),
    ]);
    match into {
        Some(path) => args.extend([
            "-q:v".into(),
            FRAME_QUANTISER.to_string().into(),
            "-f".into(),
            "image2".into(),
            path.into(),
        ]),
        None => args.extend(["-f".into(), "null".into(), "-".into()]),
    }
    args
}

/// 16 kHz mono signed 16-bit PCM in a WAV container: what the recogniser takes, whatever the source
/// carried. `into` absent is [`classify`]'s replay.
fn audio_args(
    input: &Path,
    window: Option<(Duration, Duration)>,
    into: Option<&Path>,
) -> Vec<OsString> {
    let mut args: Vec<OsString> = vec!["-v".into(), "error".into(), "-nostdin".into(), "-y".into()];
    args.extend(window_args(window));
    args.extend([
        "-i".into(),
        input.into(),
        "-vn".into(),
        "-sn".into(),
        "-dn".into(),
        "-ac".into(),
        "1".into(),
        "-ar".into(),
        "16000".into(),
        "-c:a".into(),
        "pcm_s16le".into(),
    ]);
    match into {
        Some(output) => args.extend(["-f".into(), "wav".into(), output.into()]),
        None => args.extend(["-f".into(), "null".into(), "-".into()]),
    }
    args
}

#[cfg(test)]
pub(crate) use install::ROOT_ENV;

#[cfg(test)]
pub(crate) struct ReleasesHook(Option<std::ffi::OsString>);

#[cfg(test)]
impl ReleasesHook {
    pub(crate) fn at(base: &str) -> Self {
        let previous = std::env::var_os(install::RELEASES_URL_ENV);
        // SAFETY: the caller holds the environment lock, and this guard is dropped before it.
        unsafe { std::env::set_var(install::RELEASES_URL_ENV, base) };
        install::forget_failed_attempt();
        Self(previous)
    }
}

#[cfg(test)]
impl Drop for ReleasesHook {
    fn drop(&mut self) {
        // SAFETY: the environment lock outlives this guard.
        unsafe {
            match self.0.take() {
                Some(previous) => std::env::set_var(install::RELEASES_URL_ENV, previous),
                None => std::env::remove_var(install::RELEASES_URL_ENV),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::process::Command as Std;

    use super::*;

    #[test]
    fn the_replay_is_the_whole_decode_with_nothing_to_write() {
        let input = Path::new("/media/clip.mp4");
        let marks = [2.0, 4.5];
        let options = FrameOptions {
            marks: &marks,
            max_side: 320,
        };
        let at = |args: &[OsString], flag: &str| {
            args.iter()
                .position(|arg| arg.to_str() == Some(flag))
                .unwrap_or_else(|| panic!("{flag} is missing from {args:?}"))
        };

        let frame = frame_args(
            input,
            marks[0],
            Some(Path::new("/scratch/frame-00000.jpg")),
            options.max_side,
        );
        let replay = frame_args(input, marks[0], None, options.max_side);
        assert_eq!(&frame[..frame.len() - 5], &replay[..replay.len() - 3]);
        for args in [frame.as_slice(), replay.as_slice()] {
            assert!(
                at(args, "-ss") < at(args, "-i"),
                "the seek is an input option"
            );
            assert_eq!(args[at(args, "-ss") + 1].to_str(), Some("2.000"));
            assert_eq!(args[at(args, "-frames:v") + 1].to_str(), Some("1"));
        }

        let audio = audio_args(input, None, Some(Path::new("/scratch/audio.wav")));
        let replay = audio_args(input, None, None);
        assert_eq!(&audio[..audio.len() - 3], &replay[..replay.len() - 3]);

        let window = Some((Duration::from_secs(2), Duration::from_millis(1500)));
        let audio = audio_args(input, window, Some(Path::new("/scratch/audio.wav")));
        let replay = audio_args(input, window, None);
        for args in [audio.as_slice(), replay.as_slice()] {
            assert!(at(args, "-ss") < at(args, "-i"));
            assert!(at(args, "-t") < at(args, "-i"));
            assert_eq!(args[at(args, "-ss") + 1].to_str(), Some("2.000"));
            assert_eq!(args[at(args, "-t") + 1].to_str(), Some("1.500"));
        }
        assert_eq!(&audio[..at(&audio, "-i")], &replay[..at(&replay, "-i")]);
    }

    struct Install {
        _home: tempfile::TempDir,
        host: Option<PathBuf>,
        root: PathBuf,
        // Dropped in declaration order: the hook puts the release URL back while the environment
        // lock is still held, so it must be declared before the guard that owns that lock.
        _hook: ReleasesHook,
        _env: crate::util::test::EnvVarGuard,
    }

    impl Install {
        /// A throwaway install root with the release stream pointed at an unreachable host, so
        /// nothing is ever fetched into it; `pair` copies in the host pair `MAHBOT_FFMPEG_LIVE_BIN`
        /// names. The root is process-wide, so a run that uses one is serial.
        fn new(pair: bool) -> Self {
            let home = tempfile::tempdir().expect("temp home");
            let root = home.path().join(".mahbot/ffmpeg");
            let bin = root.join("ffmpeg-v7.1-mahbot.2").join("bin");
            let env = crate::util::test::set_env_var(install::ROOT_ENV, root.to_str());
            let hook = ReleasesHook::at("http://127.0.0.1:1");
            let host =
                pair.then(|| {
                    PathBuf::from(std::env::var_os("MAHBOT_FFMPEG_LIVE_BIN").expect(
                        "MAHBOT_FFMPEG_LIVE_BIN names a directory holding ffmpeg and ffprobe",
                    ))
                });
            if let Some(host) = &host {
                std::fs::create_dir_all(&bin).expect("install directory");
                for tool in ["ffmpeg", "ffprobe"] {
                    std::fs::copy(host.join(tool), bin.join(tool)).expect("copy the stand-in tool");
                }
            }
            Self {
                _home: home,
                host,
                root,
                _hook: hook,
                _env: env,
            }
        }

        /// The host pair the root was filled from.
        fn host(&self) -> &Path {
            self.host.as_deref().expect("the host pair was copied in")
        }
    }

    #[serial_test::serial(ffmpeg_live, ffmpeg_releases)] // relocates the install root, points the release hook
    #[tokio::test]
    async fn a_conversion_never_installs_the_toolchain() {
        let install = Install::new(false);
        let media = tempfile::tempdir().expect("media directory");
        let recording = media.path().join("note.m4a");
        std::fs::write(&recording, b"\0\0\0\x20ftypM4A \0\0\0\0").expect("a recording");
        let error = crate::speech::decode::samples_of(&recording)
            .await
            .expect_err("no decoder here, and no toolchain to convert it");
        assert!(format!("{error:#}").contains("cannot be read"), "{error:#}");
        assert!(
            installed().is_none(),
            "a transcription must not install the pair"
        );
        assert!(!install.root.exists(), "nothing was installed");
    }

    /// Every container the product reads as a sound reaches the recogniser: a one-second sine in
    /// the AAC and ALAC forms of MP4, FLAC, Vorbis in OGG, ADTS AAC, A-law WAV, AIFF and CAF, plus
    /// a plain PCM WAV, which is the in-process path. AMR is not here — the product's ffmpeg has an
    /// AMR decoder and no encoder — and its sniffing is covered by `speech::decode`'s unit tests.
    #[ignore = "requires MAHBOT_FFMPEG_LIVE_BIN: a directory holding a real ffmpeg and ffprobe"]
    #[serial_test::serial(ffmpeg_live)] // relocates the install root, points the release hook
    #[tokio::test]
    async fn every_recording_the_product_reads_reaches_the_recogniser() {
        let install = Install::new(true);
        install::ensure_installed()
            .await
            .expect("the copy in place is used");

        let media = tempfile::tempdir().expect("media directory");
        let sine = ["-f", "lavfi", "-i", "sine=frequency=440:duration=1"];
        let cases: [(&str, &[&str]); 9] = [
            ("note.m4a", &["-c:a", "aac"]),
            ("note-alac.m4a", &["-c:a", "alac"]),
            ("note.flac", &["-c:a", "flac"]),
            // The native Vorbis encoder: this build carries no libvorbis, and it writes two
            // channels only.
            (
                "note-vorbis.ogg",
                &["-ac", "2", "-c:a", "vorbis", "-strict", "-2"],
            ),
            ("note.aac", &["-f", "adts", "-c:a", "aac"]),
            ("note-alaw.wav", &["-c:a", "pcm_alaw"]),
            ("note.aiff", &["-f", "aiff", "-c:a", "pcm_s16be"]),
            ("note.caf", &["-f", "caf", "-c:a", "pcm_s16le"]),
            ("plain.wav", &["-c:a", "pcm_s16le"]),
        ];
        for (name, codec) in cases {
            let path = media.path().join(name);
            let mut args = sine.to_vec();
            args.extend(codec);
            make(install.host(), &path, &args);
            let (samples, rate) = crate::speech::decode::samples_of(&path)
                .await
                .unwrap_or_else(|error| panic!("{name} does not reach the recogniser: {error:#}"));
            assert!(!samples.is_empty(), "{name} produced no audio");
            assert!(rate > 0, "{name} reported a rate of {rate}");
        }
    }

    /// Run a real `ffmpeg` into `output`.
    fn make(host: &Path, output: &Path, args: &[&str]) {
        let mut command = Std::new(host.join("ffmpeg"));
        command.args(["-v", "error", "-y"]).args(args).arg(output);
        let status = command.status().expect("run the stand-in ffmpeg");
        assert!(
            status.success(),
            "the stand-in ffmpeg failed for {output:?}"
        );
    }
}
