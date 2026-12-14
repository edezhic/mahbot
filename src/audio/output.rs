//! The machine's audio output: one shared device and mixer, the flag that says the product is
//! speaking, and the state machine that brings a lost device back.
//!
//! Every sound goes through this one device: a spoken phrase and the wake-word cues each take a
//! player from the shared mixer, so the two mix rather than fight over the output. The device is
//! opened at start, by the speech switch, and by the wake word before a recording — never by a
//! spoken phrase, which is refused while no device is open.
//!
//! A device lost after the open is reported by the stream's own error callback, the only way the
//! product learns of it: the report marks it lost and arms the re-open ladder, which
//! [`run_output_recovery`] climbs while the owner wants sound. The sink is dropped by the next open
//! or by the recovery loop, never by the callback: that runs on the audio thread the drop would
//! join.
//!
//! The speaking flag is what the voice pipeline's echo gate reads: while a phrase plays — and for
//! [`SPEAKING_TAIL`] after it — the pipeline drops microphone audio.

use crate::audio::reopen::Reopen;
use crate::util::UnwrapPoison;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;
use tracing::{debug, info, warn};

const FIRST: Duration = Duration::from_secs(2);
const INTERVAL: Duration = Duration::from_secs(3);

/// How long after playback ends the flag stays raised, so room acoustics and the output buffers
/// cannot reach the microphone.
pub(crate) const SPEAKING_TAIL: Duration = Duration::from_millis(300);

/// The open device and the mixer every player is created from; both are `Send + Sync`.
struct Output {
    _sink: rodio::MixerDeviceSink,
    mixer: rodio::mixer::Mixer,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DeviceState {
    Uninit,
    Ready,
    /// Gone — the stream reported it, or an open failed; the ladder retries while the owner wants
    /// sound.
    Lost {
        cause: LossCause,
        /// Whether an open has been attempted since the loss: a fresh loss may be attempted by the
        /// cue about to play, a failing one belongs to the ladder.
        attempted: bool,
    },
}

/// Why the device is lost; the row names the two differently, because they have different fixes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LossCause {
    Unavailable,
    Refused,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Unplayable {
    Unopened,
    Lost(LossCause),
}

impl Unplayable {
    pub(crate) const fn row_text(self) -> Option<&'static str> {
        match self {
            Self::Unopened => None,
            Self::Lost(LossCause::Unavailable) => Some("No audio output device"),
            Self::Lost(LossCause::Refused) => Some("No access to the audio output"),
        }
    }
}

/// The device and what the product believes about it. A transition reaches [`READY`] through
/// [`with_device`], never from here.
struct Device {
    /// The open sink and mixer; `None` before the first open and after a lost sink is dropped.
    output: Option<Output>,
    state: DeviceState,
    ladder: Reopen,
    /// The identity of the stream behind `output` — 0 while there is none — and the newest stream a
    /// loss was reported for. A report from a replaced stream is a straggler; one from a stream
    /// still being opened is remembered, so the open that follows cannot adopt a dead sink.
    stream: u64,
    lost_stream: u64,
}

impl Device {
    const fn new() -> Self {
        Self {
            output: None,
            state: DeviceState::Uninit,
            ladder: Reopen::new(FIRST, INTERVAL),
            stream: 0,
            lost_stream: 0,
        }
    }

    fn ready(&self) -> bool {
        self.state == DeviceState::Ready
    }

    /// Whether a device the product opened has gone away. False before the first open.
    fn lost(&self) -> bool {
        matches!(self.state, DeviceState::Lost { .. })
    }

    fn unplayable(&self) -> Option<Unplayable> {
        match self.state {
            DeviceState::Ready => None,
            DeviceState::Uninit => Some(Unplayable::Unopened),
            DeviceState::Lost { cause, .. } => Some(Unplayable::Lost(cause)),
        }
    }

    /// Record a device that is not available; returns whether this is the transition, so the log
    /// carries the loss once.
    fn note_lost(&mut self, cause: LossCause) -> bool {
        let transition = !self.lost();
        self.state = DeviceState::Lost {
            cause,
            attempted: false,
        };
        self.ladder.note_lost();
        transition
    }

    fn refused(&self) -> bool {
        matches!(
            self.state,
            DeviceState::Lost {
                cause: LossCause::Refused,
                ..
            }
        )
    }

    /// Record an open that failed: the loss stands and the cue's one attempt is spent. A refusal
    /// ends the ladder — only the owner can grant access — exactly as the microphone's ladder does.
    fn note_attempt_failed(&mut self, cause: LossCause) -> bool {
        let transition = !self.lost();
        self.state = DeviceState::Lost {
            cause,
            attempted: true,
        };
        if cause == LossCause::Refused {
            self.ladder.clear();
        } else {
            self.ladder.note_lost();
        }
        transition
    }

    /// Record a loss the stream with this identity reported: a report from a stream already
    /// replaced is dropped, and so is a repeat, so a host that keeps reporting a dead stream cannot
    /// push the next attempt out.
    fn note_stream_lost(&mut self, stream: u64) -> bool {
        if stream < self.stream || self.lost_stream >= stream {
            return false;
        }
        self.lost_stream = stream;
        self.note_lost(LossCause::Unavailable)
    }

    /// Record a device that opened; the return says whether this is the transition, logged once.
    fn note_open(&mut self) -> bool {
        let transition = self.lost();
        self.state = DeviceState::Ready;
        self.ladder.clear();
        transition
    }

    /// Whether a cue about to play should open the device itself: never opened, or the loss has not
    /// had its attempt yet.
    fn opens_before_recording(&self) -> bool {
        match self.state {
            DeviceState::Uninit => true,
            DeviceState::Lost { attempted, .. } => !attempted,
            DeviceState::Ready => false,
        }
    }

    /// The sink of a device that is not ready, for the caller to drop outside this lock: dropping
    /// it joins the audio thread.
    fn take_dead(&mut self) -> Option<Output> {
        if self.ready() {
            None
        } else {
            self.output.take()
        }
    }

    /// Whether the device should be re-opened now; `wanted` is the owner's switches. Any output
    /// that is not open while sound is wanted takes the ladder here, and only the ladder: a device
    /// nobody has opened stays unopened, and one the OS refuses is not retried either. A switch
    /// turned back on takes the ladder up again, so a loss that outlived it needs no fresh one.
    fn recovery_due(&mut self, wanted: bool) -> bool {
        if !wanted {
            self.ladder.clear();
            return false;
        }
        if !self.ready() && !self.refused() && !self.ladder.armed() {
            self.ladder.note_lost();
        }
        self.ladder.due()
    }
}

static DEVICE: Mutex<Device> = Mutex::new(Device::new());
/// [`DeviceState::Ready`] without the lock: the playback loop polls it twenty times a second, and
/// [`DEVICE`] is the lock the audio thread's error callback takes.
static READY: AtomicBool = AtomicBool::new(false);
/// Serializes device opens — the recovery loop, the wake-word warm-up and the speech switch can all
/// reach one at once.
static OPEN_LOCK: Mutex<()> = Mutex::new(());
/// Identifies each stream the product builds, so a loss report can be traced to its stream.
static STREAM: AtomicU64 = AtomicU64::new(0);

/// Take the device, run one step on it, and publish its readiness to [`READY`] while the guard is
/// still held: a store made after the release could land after a loss recorded in between, leaving
/// the flag claiming a device the state has lost. The step must not block or reach for [`DEVICE`].
fn with_device<T>(step: impl FnOnce(&mut Device) -> T) -> T {
    let mut device = DEVICE.lock().unwrap_poison();
    let answer = step(&mut device);
    READY.store(device.ready(), Ordering::Release);
    answer
}

static SPEAKING: AtomicUsize = AtomicUsize::new(0);

/// Raise the speaking flag for one phrase; it falls when the guard drops. A counter, so overlapping
/// phrases keep the flag up until the last one is over.
pub(crate) struct Speaking(());

impl Speaking {
    pub(crate) fn start() -> Self {
        SPEAKING.fetch_add(1, Ordering::Relaxed);
        Self(())
    }
}

impl Drop for Speaking {
    fn drop(&mut self) {
        SPEAKING.fetch_sub(1, Ordering::Release);
    }
}

pub(crate) fn is_speaking() -> bool {
    SPEAKING.load(Ordering::Acquire) > 0
}

/// Whether an output device is open and the stream has not reported it gone; read from [`READY`],
/// so polling costs no lock.
pub(crate) fn audio_output_ready() -> bool {
    READY.load(Ordering::Acquire)
}

pub(crate) fn audio_output_unplayable() -> Option<Unplayable> {
    DEVICE.lock().unwrap_poison().unplayable()
}

/// Open the OS audio output device on demand (idempotent, best-effort). Both halves block on host
/// threads — the open, and the drop of a dead sink — so a caller that must not block runs it on a
/// blocking thread.
pub(crate) fn ensure_audio_output() {
    if audio_output_ready() {
        return;
    }
    let _guard = OPEN_LOCK.lock().unwrap_poison();
    if audio_output_ready() {
        return;
    }
    // A host without the audio library has no device to open: the answer is the same on every
    // attempt, so nothing is retried.
    if !crate::audio::library_available() {
        return;
    }
    let dead = DEVICE.lock().unwrap_poison().take_dead();
    drop(dead);
    let stream = STREAM.fetch_add(1, Ordering::AcqRel) + 1;
    match open_device(stream) {
        Ok(mut sink) => {
            // The product logs the loss and the recovery itself; the library's stderr line would be
            // noise.
            sink.log_on_drop(false);
            let mixer = sink.mixer().clone();
            let output = Output { _sink: sink, mixer };
            // The check and the adopt are one critical section: a loss reported between them would
            // be overwritten, and a dead sink would stay reported ready.
            let (rejected, recovered) = with_device(|device| {
                if device.lost_stream >= stream {
                    device.note_attempt_failed(LossCause::Unavailable);
                    (Some(output), false)
                } else {
                    device.output = Some(output);
                    device.stream = stream;
                    (None, device.note_open())
                }
            });
            drop(rejected);
            if recovered {
                info!("Audio output recovered — spoken replies and the wake-word cues play again");
            }
        }
        Err(e) => {
            // A refusal is a decision, not a transient: it ends the ladder exactly as the
            // microphone's does.
            note_open_failed(&e);
        }
    }
}

/// Open the device before a recording starts, so the cue that opens the session does not pay a cold
/// open on the detection path. Once attempts are failing they are the ladder's, and a session start
/// adds none.
pub(crate) fn warm_up() {
    let open = DEVICE.lock().unwrap_poison().opens_before_recording();
    if open {
        ensure_audio_output();
    }
}

/// The shared mixer, for playback that is not a spoken phrase; `None` while no device is open.
pub(crate) fn mixer() -> Option<rodio::mixer::Mixer> {
    let device = DEVICE.lock().unwrap_poison();
    if !device.ready() {
        return None;
    }
    device.output.as_ref().map(|output| output.mixer.clone())
}

/// The background task that brings a lost output device back: one tick a second, and the ladder
/// behind it keeps the attempts to one per few seconds.
///
/// This loop is the guarantee, not a net under the other openers: while sound is wanted it opens an
/// output that is not open, whether it went away or was never opened at all. Nothing is attempted
/// while neither speech nor the wake word is on, nor for a device the OS refuses, nor without the
/// audio library, and nothing is logged per attempt. Switching off stops the next attempt, never
/// one already running: the open is a blocking host call, and the device it opened is kept like any
/// other, so switching off never closes one.
pub async fn run_output_recovery() {
    loop {
        if !crate::shutdown::sleep_or_shutdown_or_drain(crate::audio::TICK).await {
            return;
        }
        let wanted = recovery_wanted();
        let (due, dead) = with_device(|device| (device.recovery_due(wanted), device.take_dead()));
        if !due && dead.is_none() {
            continue;
        }
        let _ = tokio::task::spawn_blocking(move || {
            // The dead sink goes even with sound switched off: nothing else would drop it, and the
            // callback that reported the loss must not.
            drop(dead);
            if due && recovery_wanted() {
                ensure_audio_output();
            }
        })
        .await;
    }
}

/// Whether the recovery loop should open the output at all: the owner wants sound, on a host that
/// has the audio library.
fn recovery_wanted() -> bool {
    sound_wanted() && crate::audio::no_audio_on_host().is_none()
}

/// Whether the owner has asked for sound at all: spoken replies, or the wake word whose cues share
/// this device. The wake word's own answer decides.
fn sound_wanted() -> bool {
    crate::speech::synth::is_config_enabled() || crate::audio::voice::wake_word_enabled()
}

/// Record a failed open, logging the loss once per transition — never once per attempt.
fn note_open_failed(err: &rodio::DeviceSinkError) {
    let cause = if refused_access(err) {
        LossCause::Refused
    } else {
        LossCause::Unavailable
    };
    if with_device(|device| device.note_attempt_failed(cause)) {
        warn_lost(err);
    }
}

/// Whether the open failed because the OS refused access rather than because no device is there:
/// the two have different fixes.
fn refused_access(err: &rodio::DeviceSinkError) -> bool {
    use rodio::DeviceSinkError as OpenError;
    let source = match err {
        OpenError::PlayError(e)
        | OpenError::DefaultSinkConfigError(e)
        | OpenError::BuildError(e)
        | OpenError::SupportedConfigsError(e) => e,
        OpenError::NoDevice | OpenError::UnsupportedSampleFormat => return false,
    };
    source.kind() == cpal::ErrorKind::PermissionDenied
}

fn warn_lost(reason: impl std::fmt::Display) {
    warn!("Audio output unavailable — spoken replies and the wake-word cues stay silent: {reason}");
}

/// The stream's own error callback: the one way a device lost after the open is noticed.
#[expect(
    clippy::needless_pass_by_value,
    reason = "the callback the stream is built with takes the error by value"
)]
fn stream_error(stream: u64, err: cpal::Error) {
    if !crate::audio::is_device_loss(err.kind()) {
        // An underrun or a momentarily busy device recovers by itself, and some hosts report one
        // per buffer: the log carries the loss, never the noise.
        debug!("Audio output stream error: {err}");
        return;
    }
    if with_device(|device| device.note_stream_lost(stream)) {
        warn_lost(format_args!("the stream reported it gone: {err}"));
    }
}

/// Open the default output device with this module's error callback, falling back the way the
/// library's own `open_default_sink` does. The ladder is repeated rather than called because the
/// callback has to be this module's.
fn open_device(stream: u64) -> Result<rodio::MixerDeviceSink, rodio::DeviceSinkError> {
    use cpal::traits::{DeviceTrait as _, HostTrait as _};

    rodio::DeviceSinkBuilder::from_default_device()
        .and_then(|builder| {
            builder
                .with_error_callback(move |err| stream_error(stream, err))
                .open_stream()
        })
        .or_else(|original| {
            let Ok(devices) = cpal::default_host().output_devices() else {
                return Err(original);
            };
            devices
                .filter(|device| {
                    device.description().is_ok_and(|description| {
                        description.driver().is_some_and(|driver| driver != "null")
                    })
                })
                .find_map(|device| {
                    rodio::DeviceSinkBuilder::from_device(device)
                        .ok()?
                        .with_error_callback(move |err| stream_error(stream, err))
                        .open_sink_or_fallback()
                        .ok()
                })
                .ok_or(original)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct VoiceSwitch(bool);

    impl Drop for VoiceSwitch {
        fn drop(&mut self) {
            crate::audio::voice::set_enabled(self.0);
        }
    }

    /// A reported loss is what the row and the speech path read: the device stops being ready, the
    /// row says it is gone, the ladder takes the re-open.
    #[test]
    fn a_reported_loss_arms_the_ladder_and_is_logged_once() {
        let mut device = Device::new();
        assert!(
            !device.ready() && !device.lost(),
            "nothing is open and nothing is lost before the first open"
        );
        assert_eq!(
            device.unplayable().and_then(Unplayable::row_text),
            None,
            "the row claims nothing before the first open"
        );

        assert!(
            device.note_lost(LossCause::Unavailable),
            "the first loss is the transition"
        );
        assert!(!device.ready(), "a lost device is never reported ready");
        assert_eq!(
            device.unplayable().and_then(Unplayable::row_text),
            Some("No audio output device"),
            "the row says the device is gone"
        );
        assert!(device.ladder.armed(), "the ladder takes the re-open");

        assert!(
            !device.note_lost(LossCause::Unavailable),
            "a failed attempt repeats the loss, it does not report it again"
        );

        device.note_open();
        assert!(device.ready(), "a device that opened is ready");
        assert_eq!(
            device.unplayable(),
            None,
            "and the row says nothing about a device that is there"
        );
        assert!(!device.ladder.armed(), "the ladder has its device");
        assert!(
            device.note_lost(LossCause::Refused),
            "a loss after a recovery is a fresh transition"
        );
        assert!(!device.ready());
        assert_eq!(
            device.unplayable().and_then(Unplayable::row_text),
            Some("No access to the audio output"),
            "a refusal is named apart from a missing device"
        );
    }

    /// A cue about to play opens a device never opened, and one whose loss has not had its attempt
    /// yet.
    #[test]
    fn a_fresh_loss_may_be_attempted_by_a_cue_about_to_play() {
        let mut device = Device::new();
        assert!(
            device.opens_before_recording(),
            "a device never opened is opened before the cue"
        );

        device.note_lost(LossCause::Unavailable);
        assert!(
            device.opens_before_recording(),
            "a fresh loss is not left to the ladder alone"
        );

        device.note_attempt_failed(LossCause::Unavailable);
        assert!(
            !device.opens_before_recording(),
            "a device whose opens keep failing belongs to the ladder"
        );

        device.note_open();
        assert!(
            !device.opens_before_recording(),
            "an open device needs no warm-up"
        );
    }

    #[test]
    fn a_device_nobody_wants_is_not_retried() {
        let mut device = Device::new();
        device.note_lost(LossCause::Unavailable);
        assert!(!device.recovery_due(false), "an off switch retries nothing");
        assert!(!device.ladder.armed(), "and leaves no ladder behind");

        assert!(
            !device.recovery_due(true),
            "a switch turned back on arms the ladder again, and it is not due yet"
        );
        assert!(device.ladder.armed(), "the loss is still real");

        device.note_open();
        assert!(
            !device.recovery_due(true),
            "a device that is open has nothing to re-open"
        );
        assert!(!device.ladder.armed(), "and arms nothing");
    }

    /// The recovery loop is the guarantee, not a net for one state: an output that was never opened
    /// is opened as surely as one that went away.
    #[test]
    fn an_output_that_was_never_opened_is_armed_for_the_loop() {
        let mut device = Device::new();
        assert!(
            !device.recovery_due(true),
            "the first attempt is not immediate"
        );
        assert!(
            device.ladder.armed(),
            "a device nobody has opened is still the loop's"
        );
        assert!(
            !device.lost() && device.unplayable() == Some(Unplayable::Unopened),
            "and the row still claims nothing about it"
        );
    }

    /// What keeps the recovery loop alive: spoken replies, or a wake word that plays cues through
    /// this device.
    #[test]
    #[serial_test::serial(speech, voice)]
    fn sound_is_wanted_while_a_switch_that_can_act_is_on() {
        use crate::config::CONFIG;

        let _ = crate::audio::voice::init_global();
        let _config = crate::util::test::ConfigFixture::snapshot();
        let _voice = VoiceSwitch(crate::audio::voice::is_enabled());
        let set = |tts: &str, voice: &str| {
            assert!(CONFIG.set_string_field("tts_enabled", tts));
            assert!(CONFIG.set_string_field("voice_enabled", voice));
        };
        crate::audio::voice::set_enabled(false);
        set("", "");
        assert!(!sound_wanted(), "every switch off retries nothing");
        set("true", "");
        assert!(sound_wanted(), "spoken replies want the device");
        crate::audio::voice::set_enabled(true);
        set("", "true");
        assert!(sound_wanted(), "the wake-word cues want it too");
        crate::audio::voice::set_enabled(false);
        assert!(
            !sound_wanted(),
            "a wake word the pipeline has turned off plays no cue"
        );
        set("true", "true");
        assert!(sound_wanted(), "spoken replies still want it");
    }
}
