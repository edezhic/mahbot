//! Speech: the product's own engines on the inference crate, both directions.
//!
//! Recognition ([`engine`]) turns a recording into words; synthesis ([`synth`]) turns text into a
//! spoken waveform. Both read the same machine-wide model folder ([`models`]) and load lazily
//! through the one lifecycle in [`load`] — nothing loads at boot, and only the set the operation
//! needs is fetched. The model files are hashed once per start, in the background
//! ([`verify_models_once`]), and no load re-hashes them. A fresh install's missing recognition set
//! is fetched at every start, a fetch only, so the engine still opens on first use.
//!
//! Nothing stays resident while idle: [`run_idle_release`] drops an engine unused for five minutes,
//! and once the process is cold hands its memory back with the process-wide clear. Recognition has
//! two tiers, and the wake word keeps only the listening one, sharing the pair's weights.
//!
//! A codec this process cannot decode is converted by the product's own ffmpeg first, where that
//! copy is installed ([`decode`]). Synthesis is the `say` tool; nothing is spoken on its own.

use anyhow::Result;
use tracing::{info, warn};

pub(crate) mod decode;
pub(crate) mod engine;
mod load;
pub(crate) mod models;
pub(crate) mod synth;

pub(crate) use engine::{
    INFERENCE_TIMEOUT, Interrupted, Segment, UNTRANSCRIBED, Unreadable, embed_clip, embed_clips,
    embed_pair, is_listening_failed, is_listening_loaded, is_listening_loading, is_silence_label,
    is_speech_label, is_timeout, is_transcriber_loaded, listening_state, retry_listening,
    spawn_listening_init, spawn_transcriber_init, transcribe_file_async, transcribe_pieces,
    transcribe_samples,
};

/// Whether the recognition model set is present and usable on this machine.
pub(crate) fn recognition_models_present() -> bool {
    models::root().is_ok_and(|dir| models::usable(&dir, models::Purpose::Recognition))
}

pub use models::check_once as verify_models_once;

/// Log a failed transcription: a timeout names itself as one, any other error carries its cause
/// chain.
pub(crate) fn warn_transcription_failure(context: &str, error: &anyhow::Error) {
    if is_timeout(error) {
        warn!(
            "{context} timed out after {} minutes",
            INFERENCE_TIMEOUT.as_secs() / 60
        );
    } else {
        warn!(error = %format!("{error:#}"), "{context} failed");
    }
}

/// The speech switches the inference crate reads and the value the product ships each with: the
/// three A/B arms that choose the shipped transcription path and the processor vector level, which
/// reaches every speech graph compile. The names are the crate's own, so a rename is a review item;
/// the engine's other switches stay at their defaults, and its `RLX_*` arms stay as inherited.
const SHIPPED_SWITCHES: [(&str, &str); 4] = [
    ("MAHBOT_LANES", "1"),
    ("MAHBOT_HOST_F16", "1"),
    ("MAHBOT_LANGUAGE", "1"),
    ("MAHBOT_VECTOR_LEVEL", "full"),
];

/// Pin [`SHIPPED_SWITCHES`] into the process environment, so those choices are the product's rather
/// than what the service inherited — the crate refuses a value it cannot read. Switches the product
/// does not pin keep the engine's default unless the environment sets them.
///
/// Called from `main` before any thread exists; a child sees the values.
pub fn pin_environment() {
    for (key, value) in SHIPPED_SWITCHES {
        // SAFETY: `main` calls this before any other thread exists, so nothing reads the
        // environment concurrently.
        unsafe { std::env::set_var(key, value) };
    }
}

/// Fetch the recognition set in the background when it is not on disk, so a fresh install can
/// transcribe its first voice note without waiting. Only ever fetches; one attempt — a failure is
/// left to the next start or use.
pub async fn prefetch_recognition() {
    if let Err(e) = fetch_recognition().await {
        warn!("The speech recognition set was not fetched: {e:#}");
    } else {
        crate::runtime_events::publish_voice();
    }
}

async fn fetch_recognition() -> Result<()> {
    let dir = models::root()?;
    let client = models::download_client()?;
    models::ensure_in(
        &dir,
        models::Purpose::Recognition,
        &client,
        &mut |dir| info!(dir = %dir.display(), "Fetching the speech recognition set"),
    )
    .await
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ListeningTier {
    Idle,
    /// Needed: kept, and requested again after the clear.
    Needed,
    Busy,
}

/// Drop an engine unused for [`load::IDLE_RELEASE`] — the full engine and the synthesiser always,
/// the listening tier only while `demand` says nothing needs it. Once nothing is resident the
/// process-wide clear runs and hands the weights back.
pub async fn run_idle_release(demand: fn() -> ListeningTier) {
    let mut dirty = false;
    loop {
        if !crate::shutdown::sleep_or_shutdown_or_drain(RELEASE_POLL).await {
            return;
        }
        if release_idle(demand).await {
            dirty = true;
        }
        if dirty && clear_process_memory(demand).await {
            dirty = false;
        }
    }
}

const RELEASE_POLL: std::time::Duration = std::time::Duration::from_secs(30);

/// One idle-release pass, off the async threads; `true` when any engine was released.
async fn release_idle(demand: fn() -> ListeningTier) -> bool {
    tokio::task::spawn_blocking(move || {
        let synthesis = synth::ENGINE.release_if_idle();
        let transcriber = engine::TRANSCRIBER.release_if_idle();
        let listening = demand() == ListeningTier::Idle && engine::ENCODER.release_if_idle();
        synthesis || transcriber || listening
    })
    .await
    .unwrap_or_else(|e| {
        warn!("the idle release task panicked: {e}");
        false
    })
}

fn both_full_engines_cold() -> bool {
    engine::TRANSCRIBER.is_cold() && synth::ENGINE.is_cold()
}

/// Whether nothing is resident or loading — the only state the clear is safe in.
fn speech_is_cold() -> bool {
    both_full_engines_cold() && engine::ENCODER.is_cold()
}

/// Hand the released engines' memory back, off the async threads. The clear is process-wide, so
/// every engine has to be cold for it — clearing under a resident one would make its next load
/// upload the same weights again. A needed listening tier is dropped for the clear and requested
/// right after; a busy one is never taken, the clear waits. `true` when it ran.
async fn clear_process_memory(demand: fn() -> ListeningTier) -> bool {
    let (cleared, demand) = tokio::task::spawn_blocking(move || {
        let demand = demand();
        let cleared = if demand == ListeningTier::Busy {
            false
        } else if !both_full_engines_cold() {
            // A full engine is warm, so the clear cannot run: taking the tier for it would only
            // drop and reload it. Checked before the tier is touched.
            false
        } else if demand == ListeningTier::Needed && !engine::ENCODER.release() {
            false
        } else if !speech_is_cold() {
            // Another engine is still warm, so nothing was released.
            false
        } else {
            mahbot_inference::release_process_memory();
            true
        };
        (cleared, demand)
    })
    .await
    .unwrap_or_else(|e| {
        warn!("the process-wide memory clear task panicked: {e}");
        (false, ListeningTier::Idle)
    });
    if demand != ListeningTier::Idle && engine::ENCODER.is_cold() {
        engine::spawn_listening_init();
    }
    cleared
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every switch is pinned over a hostile inherited value; the crate's resolvers are
    /// crate-private, so the names in [`SHIPPED_SWITCHES`] are the crate's own, kept in review.
    #[test]
    fn the_shipped_switches_replace_whatever_the_environment_held() {
        for (key, shipped) in SHIPPED_SWITCHES {
            let _hostile = crate::util::test::set_env_var(key, Some("0"));
            pin_environment();
            assert_eq!(
                std::env::var(key).as_deref(),
                Ok(shipped),
                "{key} was not pinned"
            );
        }
    }

    #[test]
    fn a_recognition_timeout_is_told_apart_from_any_other_failure() {
        assert!(is_timeout(&anyhow::Error::new(engine::InferenceTimedOut)));
        assert!(is_timeout(
            &anyhow::Error::new(engine::InferenceTimedOut).context("wrapped")
        ));
        assert!(!is_timeout(
            &anyhow::anyhow!("the sound could not be decoded").context("transcription failed")
        ));
    }
}
