//! Wake-word recording cues: two embedded samples played through the machine's normal audio output,
//! never an OS sound API, bypassing [`crate::speech::synth`] so they never raise the speaking flag
//! that drops microphone audio. A host without an output device plays nothing, and a cue after one
//! comes back plays again — the output's own recovery owns the device, not this module.

use crate::audio::output;
use std::io::Cursor;

/// The start cue, short because the still-open microphone captures it (see
/// [`crate::audio::voice::POST_FIRE_DISCARD_SAMPLES`]).
const START_WAV: &[u8] = include_bytes!("start.wav");

/// The end cue, a short lower blip; the microphone is still open.
const END_WAV: &[u8] = include_bytes!("end.wav");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cue {
    /// A recording just started.
    Start,
    /// A recording stopped, whatever the reason.
    End,
}

/// Play `cue` through the machine's normal audio output. Best-effort and non-blocking: the cue is
/// mixed in, never waited for.
pub fn play(cue: Cue) {
    let Some(mixer) = output::mixer() else {
        return;
    };
    let asset = match cue {
        Cue::Start => START_WAV,
        Cue::End => END_WAV,
    };
    let Ok(decoder) = rodio::Decoder::new(Cursor::new(asset)) else {
        return;
    };
    // `Mixer::add` takes ownership of the source, so nothing waits for the cue.
    mixer.add(decoder);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both assets decode and are audible: [`play`] swallows a decode error, so a bad file would
    /// silence the feature.
    #[test]
    fn embedded_cue_assets_decode_and_are_audible() {
        for (name, asset) in [("start", START_WAV), ("end", END_WAV)] {
            let decoder = rodio::Decoder::new(Cursor::new(asset))
                .unwrap_or_else(|e| panic!("{name} cue must decode: {e}"));
            let samples: Vec<f32> = decoder.collect();
            let peak = samples.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
            assert!(!samples.is_empty(), "{name} cue is empty");
            assert!(peak > 0.01, "{name} cue is silent");
        }
    }
}
