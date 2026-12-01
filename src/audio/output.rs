//! The machine's audio output: one shared device and mixer, the flag that says the product is
//! speaking, and the state machine that brings a lost device back.
//!
//! Every sound the product makes goes through this one device: a spoken phrase
//! ([`crate::speech::synth`]) and the wake-word recording cues ([`crate::audio::cue`]) each take a
//! player from the shared mixer, so the two mix rather than fight over the output. The device is
//! opened at start when the owner has speech output on
//! ([`crate::audio::open_speech_output_if_enabled`]), by the speech switch, and by the wake word
//! before a recording starts ([`warm_up`]) — never by a spoken phrase, which is refused while no
//! device is open.
//!
//! A device that goes away after the open is reported by the stream's own error callback, which is
//! the only way the product learns of it: nothing enumerates devices or compares names. The report
//! marks the device lost — which is what [`audio_output_ready`] answers and
//! [`audio_output_unplayable`] explains — and arms the re-open ladder ([`crate::audio::reopen`]),
//! which [`run_output_recovery`] climbs while the owner wants sound. A route change the audio layer
//! follows by itself (cpal's `DeviceChanged`, the stream rerouted in place) is not a loss, so
//! nothing latches and there is nothing to re-open. The sink itself is dropped by the next open or
//! by the recovery loop, never by the callback: that runs on the audio thread the drop would join.
//!
//! The speaking flag is what the voice pipeline's echo gate reads: while a spoken phrase plays
//! — and for [`SPEAKING_TAIL`] after it — the pipeline drops microphone audio instead of
//! hearing the product itself. The gate is purely time-based and reads nothing but that flag, so
//! it makes no assumption about the device's rate: the device is opened with its own default
//! config, and 44.1 kHz is only the builder's fallback when the host names no rate.

use crate::audio::reopen::Reopen;
use crate::util::UnwrapPoison;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;
use tracing::{debug, info, warn};

/// The first re-open after a loss, and every later one while the device stays away; the ladder's
/// promise is in [`crate::audio::reopen`].
const FIRST: Duration = Duration::from_secs(2);
const INTERVAL: Duration = Duration::from_secs(3);

/// How long after playback ends the flag stays raised, so room acoustics and the output
/// buffers cannot reach the microphone.
pub(crate) const SPEAKING_TAIL: Duration = Duration::from_millis(300);

/// The open device and the mixer every player is created from. rodio splits the two: the sink
/// owns the host stream, and the mixer is a cheap `Arc`-cloned handle to it. Both are
/// `Send + Sync`, so a future bump that re-introduces a non-`Send` type fails at the `static`.
struct Output {
    _sink: rodio::MixerDeviceSink,
    mixer: rodio::mixer::Mixer,
}

/// What the product knows about the machine's output device: the one answer the settings row, the
/// speech path and the re-open ladder all read.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DeviceState {
    /// Never opened: no device has been asked for yet.
    Uninit,
    /// Open, and the stream has not reported it gone.
    Ready,
    /// Gone — the stream reported it, or an open failed. The ladder retries it while the owner
    /// wants sound.
    Lost {
        cause: LossCause,
        /// Whether an open has been attempted since the loss. A fresh loss may be attempted by the
        /// cue about to play; one whose attempts keep failing belongs to the recovery ladder, so a
        /// session start never adds an attempt to its cadence.
        attempted: bool,
    },
}

/// Why the device is lost; the two are told apart because the row names them differently — a
/// device that is not there and one the OS refuses to open have different fixes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LossCause {
    /// The device went away, or no device could be opened.
    Unavailable,
    /// The OS refused access to the audio device.
    Refused,
}

/// Why nothing can be played out of the machine's output right now: the reason behind
/// [`audio_output_ready`]'s answer, in the words each surface reports it by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Unplayable {
    /// Nothing has been opened yet: nothing is known about the machine's output, so nothing is
    /// claimed about it.
    Unopened,
    /// The device is gone, for the reason given.
    Lost(LossCause),
}

impl Unplayable {
    /// The settings row's words; an unopened device says nothing.
    pub(crate) const fn row_text(self) -> Option<&'static str> {
        match self {
            Self::Unopened => None,
            Self::Lost(LossCause::Unavailable) => Some("No audio output device"),
            Self::Lost(LossCause::Refused) => Some("No access to the audio output"),
        }
    }
}

/// The device and what the product believes about it, in one place so a reader cannot see half of
/// it. A transition reaches [`READY`] through [`with_device`], never from here: a `Device` built
/// anywhere else — as a test does — touches no global.
struct Device {
    /// The open sink and mixer; `None` while the device is not open, and after a loss until the
    /// next open replaces it.
    output: Option<Output>,
    state: DeviceState,
    ladder: Reopen,
    /// The identity of the stream behind `output` — 0 while there is none — and the newest stream a
    /// loss was reported for. A report from a replaced stream is a straggler; one from a stream
    /// still being opened is remembered, so the open that follows it cannot adopt a dead sink.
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

    /// Whether a device the product opened has gone away. False before the first open: nothing is
    /// known about the machine's output yet, so nothing is claimed.
    fn lost(&self) -> bool {
        matches!(self.state, DeviceState::Lost { .. })
    }

    /// Why nothing can be played, or `None` while a device is open.
    fn unplayable(&self) -> Option<Unplayable> {
        match self.state {
            DeviceState::Ready => None,
            DeviceState::Uninit => Some(Unplayable::Unopened),
            DeviceState::Lost { cause, .. } => Some(Unplayable::Lost(cause)),
        }
    }

    /// Record a device that is not available; returns whether this is the transition, so the log
    /// carries the loss once rather than once per attempt.
    fn note_lost(&mut self, cause: LossCause) -> bool {
        let transition = !self.lost();
        self.state = DeviceState::Lost {
            cause,
            attempted: false,
        };
        self.ladder.note_lost();
        transition
    }

    /// Whether the OS refused access: the one loss a retry cannot fix.
    fn refused(&self) -> bool {
        matches!(
            self.state,
            DeviceState::Lost {
                cause: LossCause::Refused,
                ..
            }
        )
    }

    /// Record an open that failed: the loss stands, and the one attempt a cue may take itself is
    /// spent. A refusal ends the ladder — only the owner can grant access, so an attempt would only
    /// repeat the answer — exactly as the microphone's ladder answers the same failure; every other
    /// failure keeps it climbing.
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

    /// Record a loss the stream with this identity reported: the same as [`Self::note_lost`], but a
    /// report from a stream the product has already replaced is dropped, and so is a repeat of one
    /// already recorded — a host that keeps reporting a dead stream must not keep pushing the next
    /// attempt out.
    fn note_stream_lost(&mut self, stream: u64) -> bool {
        if stream < self.stream || self.lost_stream >= stream {
            return false;
        }
        self.lost_stream = stream;
        self.note_lost(LossCause::Unavailable)
    }

    /// Record a device that opened: the ladder has what it was waiting for. Returns whether this is
    /// the transition, so the recovery line is written once and outside the lock.
    fn note_open(&mut self) -> bool {
        let transition = self.lost();
        self.state = DeviceState::Ready;
        self.ladder.clear();
        transition
    }

    /// Whether a cue about to play should open the device itself: it has never been opened, or a
    /// loss has not had its attempt yet, so the start cue is not the one casualty of the first
    /// seconds after the loss.
    fn opens_before_recording(&self) -> bool {
        match self.state {
            DeviceState::Uninit => true,
            DeviceState::Lost { attempted, .. } => !attempted,
            DeviceState::Ready => false,
        }
    }

    /// The sink of a device that is not ready, for the caller to drop outside this lock: dropping
    /// it joins the audio thread, so it must never happen here or in the stream's callback. A
    /// ready device's sink is never handed out.
    fn take_dead(&mut self) -> Option<Output> {
        if self.ready() {
            None
        } else {
            self.output.take()
        }
    }

    /// Whether the device should be re-opened now; `wanted` is the owner's switches. Any output
    /// that is not open while sound is wanted — one that was never opened as much as one that went
    /// away — takes the ladder here, and only the ladder: a device nobody has opened stays
    /// unopened, because nothing is known about it until an open fails or a stream reports it gone.
    /// A device nobody wants is not retried, and one the OS refuses is not either; a switch turned
    /// back on takes the ladder up again, so a loss that outlived it needs no fresh one.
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
/// [`DeviceState::Ready`] without the lock: the playback loop polls it twenty times a second and
/// [`ensure_audio_output`] short-circuits on it, and [`DEVICE`] is the same lock the audio thread's
/// error callback takes. [`DEVICE`] stays the authority; [`with_device`] is the one thing that
/// writes this.
static READY: AtomicBool = AtomicBool::new(false);
/// Serializes device opens — the recovery loop, the wake-word warm-up and the speech switch can all
/// reach one at once — so a costly host call is never raced.
static OPEN_LOCK: Mutex<()> = Mutex::new(());
/// Identifies each stream the product builds, so a loss report can be traced to the stream it came
/// from.
static STREAM: AtomicU64 = AtomicU64::new(0);

/// Take the device, run one step on it, and publish its readiness to [`READY`] while the guard is
/// still held: a store made after the lock is released could land after a loss recorded in between,
/// leaving the flag claiming a device the state has already lost. The step runs under the lock, so
/// it must not block or reach for [`DEVICE`] again.
fn with_device<T>(step: impl FnOnce(&mut Device) -> T) -> T {
    let mut device = DEVICE.lock().unwrap_poison();
    let answer = step(&mut device);
    READY.store(device.ready(), Ordering::Release);
    answer
}

/// The phrases playing right now, plus the ones still inside their tail.
static SPEAKING: AtomicUsize = AtomicUsize::new(0);

/// Raise the speaking flag for one phrase; it falls when the guard drops. A counter rather
/// than a boolean, so overlapping phrases keep the flag up until the last one is over.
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

/// Whether the product is speaking right now, or within [`SPEAKING_TAIL`] of the last phrase.
/// The voice pipeline's echo gate reads this on every platform.
pub(crate) fn is_speaking() -> bool {
    SPEAKING.load(Ordering::Acquire) > 0
}

/// Whether an output device is open and the stream has not reported it gone: the speech path's
/// answer, and it does not depend on the speech engine. Read from [`READY`], so polling it costs
/// no lock.
pub(crate) fn audio_output_ready() -> bool {
    READY.load(Ordering::Acquire)
}

/// Why nothing can be played out of the output device; `None` while a device is open.
pub(crate) fn audio_output_unplayable() -> Option<Unplayable> {
    DEVICE.lock().unwrap_poison().unplayable()
}

/// Open the OS audio output device on demand (idempotent, best-effort). Both halves block on host
/// threads — the open itself, and the drop of the sink a loss left behind, which joins the audio
/// thread the stream's own callback runs on — so a caller that must not block (the recovery loop,
/// the speech switch) runs it on a blocking thread.
pub(crate) fn ensure_audio_output() {
    if audio_output_ready() {
        return;
    }
    let _guard = OPEN_LOCK.lock().unwrap_poison();
    // Re-check inside the guard: another thread may have won the race already.
    if audio_output_ready() {
        return;
    }
    // A host without the audio library has no device to open and no library call to make: the
    // answer is the same whether this is the first attempt or the tenth, so nothing is retried.
    // The settings row and the read-back report the missing library themselves.
    if !crate::audio::library_available() {
        return;
    }
    // The sink a loss left behind is taken under the lock and dropped outside it: its drop joins
    // the audio thread the stream's own callback runs on.
    let dead = DEVICE.lock().unwrap_poison().take_dead();
    drop(dead);
    let stream = STREAM.fetch_add(1, Ordering::AcqRel) + 1;
    match open_device(stream) {
        Ok(mut sink) => {
            // The product logs the loss and the recovery itself; the library's stderr line on
            // every deliberate drop would only be noise around them.
            sink.log_on_drop(false);
            let mixer = sink.mixer().clone();
            let output = Output { _sink: sink, mixer };
            // The check and the adopt are one critical section: a loss reported between them would
            // be overwritten, and every later report from that stream is ignored as a straggler —
            // a dead sink would stay reported ready until the product restarted.
            let (rejected, recovered) = with_device(|device| {
                if device.lost_stream >= stream {
                    // The stream reported itself gone while it was being built: the callback has
                    // already recorded the loss, and the ladder keeps the re-open.
                    device.note_attempt_failed(LossCause::Unavailable);
                    (Some(output), false)
                } else {
                    device.output = Some(output);
                    device.stream = stream;
                    (None, device.note_open())
                }
            });
            // The rejected sink goes outside the lock: dropping it joins the audio thread the
            // callback runs on.
            drop(rejected);
            if recovered {
                info!("Audio output recovered — spoken replies and the wake-word cues play again");
            }
        }
        Err(e) => {
            // A refusal is a decision, not a transient: it ends the ladder exactly as the
            // microphone's does, and only the owner's next attempt (the speech switch) re-opens.
            note_open_failed(&e);
        }
    }
}

/// Open the device before a recording starts, so the cue that opens the session does not pay a cold
/// open on the detection path. A device that was never opened is opened here; so is one whose loss
/// has not had its attempt yet, so the start cue is not lost to the ladder's first window. Once
/// attempts are failing they are the ladder's, and a session start adds none. The call blocks — the
/// open, and the drop of a dead sink riding with it ([`ensure_audio_output`]) — as the microphone
/// open beside it does: the pipeline's own loop does its device work inline.
pub(crate) fn warm_up() {
    let open = DEVICE.lock().unwrap_poison().opens_before_recording();
    if open {
        ensure_audio_output();
    }
}

/// The shared mixer, for playback that is not a spoken phrase. `None` until the device has
/// been opened, and while it is lost.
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
/// This loop is the guarantee, not a net under the other openers: while sound is wanted it opens
/// an output that is not open, whether it went away or was never opened at all. Nothing is
/// attempted while neither speech nor the wake word is on, nor for a device the OS refuses — only
/// the owner can grant that — nor on a host with no audio library, and nothing is logged per
/// attempt: the loss and the recovery are written once each. Switching off stops the next attempt,
/// never one already running: an open is a blocking host call with nothing to interrupt it, and the
/// device it opened is kept like any other — switching off never closes one — so it can still be
/// adopted and write the recovery. Nothing retries after it until a switch is on again.
pub async fn run_output_recovery() {
    loop {
        if !crate::shutdown::sleep_or_shutdown_or_drain(crate::audio::TICK).await {
            return;
        }
        // The decision is cheap and stays here; only the work that blocks goes to a blocking thread
        // — dropping the dead sink joins the audio thread, and an open is a host call that blocks.
        // Most ticks have neither and never leave this one.
        let wanted = recovery_wanted();
        let (due, dead) = with_device(|device| (device.recovery_due(wanted), device.take_dead()));
        if !due && dead.is_none() {
            continue;
        }
        let _ = tokio::task::spawn_blocking(move || {
            // The dead sink goes even with sound switched off: nothing else would drop it, and the
            // callback that reported the loss must not.
            drop(dead);
            // Re-read here, so a switch turned off during the hop stops this attempt too.
            if due && recovery_wanted() {
                ensure_audio_output();
            }
        })
        .await;
    }
}

/// Whether the recovery loop should open the output at all: the owner wants sound, on a host that
/// has the audio library to open a device with. A host without it has nothing to retry — the answer
/// would be the same every second — so the ladder stays unarmed and the row reports the missing
/// library itself.
fn recovery_wanted() -> bool {
    sound_wanted() && crate::audio::no_audio_on_host().is_none()
}

/// Whether the owner has asked for sound at all: spoken replies, or the wake word whose recording
/// cues share this device. The wake word's own answer decides — transcription off, the pipeline's
/// switch off, or an enrolment this build cannot score all mean it plays no cue, so its wish alone
/// must not keep re-opening a device nobody plays through.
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

/// Whether the open failed because the OS refused access, rather than because no device is there:
/// the row says which, because the two have different fixes.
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

/// The one line a loss writes.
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
        // An underrun or a device busy for a moment recovers by itself, and some hosts report one
        // per buffer: the log carries the loss, never the noise around it.
        debug!("Audio output stream error: {err}");
        return;
    }
    if with_device(|device| device.note_stream_lost(stream)) {
        warn_lost(format_args!("the stream reported it gone: {err}"));
    }
}

/// Open the default output device with this module's error callback, falling back the way the
/// library's own `open_default_sink` does — another configuration of the same device, then another
/// device — so a host whose default configuration cannot be built still plays. The ladder is
/// repeated rather than called because the callback has to be this module's.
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

    /// Puts the wake word's pipeline switch back when the test ends, a failed assertion included.
    struct VoiceSwitch(bool);

    impl Drop for VoiceSwitch {
        fn drop(&mut self) {
            crate::audio::voice::set_enabled(self.0);
        }
    }

    /// The echo gate's whole contract: nothing is speaking at rest, one phrase raises the flag,
    /// and a second phrase keeps it raised past the first one's end.
    #[test]
    #[serial_test::serial(speech)]
    fn the_speaking_flag_holds_until_the_last_phrase_ends() {
        assert!(!is_speaking(), "nothing is speaking at rest");
        let first = Speaking::start();
        assert!(is_speaking());
        let second = Speaking::start();
        drop(first);
        assert!(is_speaking(), "a second phrase keeps the flag raised");
        drop(second);
        assert!(!is_speaking(), "the flag falls with the last phrase");
    }

    /// A reported loss is what the row and the speech path read: the device stops being ready, the
    /// row's own answer says it is gone, and the ladder takes the re-open, while the transition —
    /// the one line the log carries — is reported once.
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

    /// A cue about to play opens a device that was never opened, and one whose loss has not had its
    /// attempt yet — the start cue is not lost to the ladder's first window. Once attempts are
    /// failing they are the ladder's, so a session start adds none.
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

    /// The cadence the product promises: a device that came back is in use within seconds, and a
    /// host with none is not hammered. Both delays fit between one and five seconds including the
    /// tick that fires the attempt — measured between attempts, since a host call already running
    /// adds its own length.
    #[test]
    fn every_output_attempt_falls_between_one_and_five_seconds() {
        let floor = Duration::from_secs(1);
        let ceiling = Duration::from_secs(5);
        for delay in [FIRST, INTERVAL] {
            assert!(delay >= floor, "{delay:?} is more often than once a second");
            assert!(
                delay + crate::audio::TICK <= ceiling,
                "{delay:?} plus the tick is a longer gap than five seconds"
            );
        }
    }

    /// The switches are the owner's: a device nobody wants is not retried, and nothing is left
    /// armed behind the off switch. A switch turned back on takes the ladder up again, so a loss
    /// that outlived the off switch does not need a fresh one.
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

    /// The recovery loop is the guarantee, not a net for one state: an output that has never been
    /// opened is armed for the loop while sound is wanted, so nothing depends on boot, the switch or
    /// a cue happening to arrive first — and it is armed without being called a loss, because
    /// nothing is known about a device nobody has opened. (The open itself is a host call, so the
    /// attempt is the loop's and not this test's.)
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

    /// A refusal is a decision, not a transient: it ends the ladder exactly as the microphone's
    /// does — only the owner can grant access — while any other loss keeps it climbing.
    #[test]
    fn a_refused_device_is_not_retried() {
        let mut device = Device::new();
        device.note_attempt_failed(LossCause::Refused);
        assert!(!device.ladder.armed(), "a refusal leaves no ladder behind");
        assert!(!device.recovery_due(true), "and nothing arms it again");
        assert!(!device.ladder.armed());

        device.note_attempt_failed(LossCause::Unavailable);
        assert!(
            device.ladder.armed(),
            "a device that is not there keeps climbing"
        );
    }

    /// A stream that reports itself gone before the open adopted it must not be adopted, and one
    /// that reports it again must not push the next attempt further out; a report from a stream the
    /// product already replaced is a straggler.
    #[test]
    fn a_streams_loss_is_recorded_once_and_never_by_a_replaced_stream() {
        let mut device = Device::new();
        assert!(device.note_stream_lost(1), "the first report is the loss");
        assert!(
            !device.note_stream_lost(1),
            "a repeated report changes nothing"
        );
        assert!(device.ladder.armed());
        assert!(
            device.lost_stream >= 1,
            "the open that follows cannot adopt it"
        );

        device.stream = 2;
        device.note_open();
        assert!(
            !device.note_stream_lost(1),
            "a replaced stream's late report is a straggler"
        );
        assert!(device.ready(), "the fresh device is still ready");
        assert!(device.note_stream_lost(2), "its own stream still reports");
        assert!(!device.ready());
    }

    /// What keeps the recovery loop alive: spoken replies, or a wake word that can really record —
    /// the pipeline's own answer, so a switch it has turned off and an unusable enrolment both
    /// count as no cue. With every switch off nothing is retried, which is what "switch speech off"
    /// has to mean.
    #[test]
    #[serial_test::serial(speech, voice)]
    fn sound_is_wanted_while_a_switch_that_can_act_is_on() {
        use crate::config::CONFIG;

        let _ = crate::audio::voice::init_global();
        let _config = crate::util::test::ConfigFixture::snapshot();
        let _voice = VoiceSwitch(crate::audio::voice::is_enabled());
        let set = |tts: &str, voice: &str, transcription: &str| {
            assert!(CONFIG.set_string_field("tts_enabled", tts));
            assert!(CONFIG.set_string_field("voice_enabled", voice));
            assert!(CONFIG.set_string_field("audio_transcription_use_local", transcription));
        };
        crate::audio::voice::set_enabled(false);
        set("", "", "");
        assert!(!sound_wanted(), "every switch off retries nothing");
        set("true", "", "");
        assert!(sound_wanted(), "spoken replies want the device");
        crate::audio::voice::set_enabled(true);
        set("", "true", "");
        assert!(sound_wanted(), "the wake-word cues want it too");
        set("", "true", "false");
        assert!(
            !sound_wanted(),
            "a wake word that cannot record plays no cue"
        );
        set("true", "true", "false");
        assert!(sound_wanted(), "spoken replies still want it");
    }
}
