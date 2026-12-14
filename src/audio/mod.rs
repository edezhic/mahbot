//! Audio: the microphone, the voice command pipeline, wake-word detection and the machine's audio
//! output.
//!
//! Capture goes through the platform's host API (`cpal`: CoreAudio, WASAPI, ALSA), so the
//! microphone and the pipeline that turns a recording into a composer message are on every
//! platform; recognition and spoken replies live in [`crate::speech`].
//!
//! The wake word ([`wake_word`]) feeds VAD-gated windows to the inference crate's listener; its
//! cues ([`cue`]) play through the shared output device ([`output`]), one sink for everything the
//! product plays. A device that goes away is reported by the stream and re-opened by
//! [`run_output_recovery`], so neither replies nor cues stay dead until a restart.

pub(crate) mod cue;
pub(crate) mod output;
pub(crate) mod reopen;
pub(crate) mod util;
pub mod voice;
pub(crate) mod wake_word;

pub use output::run_output_recovery;

use std::time::Duration;

pub(crate) const TICK: Duration = Duration::from_secs(1);

const NO_AUDIO_ON_HOST: &str = "No audio on this host";

/// The sentence for a host with no audio library, `None` when it has one: the one rule every
/// surface asks, so wording and precondition cannot drift.
pub(crate) fn no_audio_on_host() -> Option<&'static str> {
    (!library_available()).then_some(NO_AUDIO_ON_HOST)
}

/// The device went away, the host behind it did, or the stream was invalidated and must be rebuilt.
/// An overrun and a busy device recover, and `DeviceChanged` is a reroute in place.
#[must_use]
pub(crate) fn is_device_loss(kind: cpal::ErrorKind) -> bool {
    matches!(
        kind,
        cpal::ErrorKind::DeviceNotAvailable
            | cpal::ErrorKind::HostUnavailable
            | cpal::ErrorKind::StreamInvalidated
    )
}

/// The shim (`vendor/alsa-sys-dlopen`) resolves every `snd_*` call through it; the literal exists
/// once per side because the shim is a separate crate the published package replaces.
#[cfg(target_os = "linux")]
const ALSA_SONAME: &[u8] = b"libasound.so.2\0";

/// On Linux it is looked up on first use, never at start — the product must run on a server with no
/// audio stack. The shim's wrappers resolve the same soname, so a host that passes cannot have
/// every call fall back.
#[must_use]
pub fn library_available() -> bool {
    #[cfg(target_os = "linux")]
    {
        use std::sync::OnceLock;
        static AVAILABLE: OnceLock<bool> = OnceLock::new();
        *AVAILABLE.get_or_init(|| {
            let handle = unsafe {
                libc::dlopen(
                    ALSA_SONAME.as_ptr().cast(),
                    libc::RTLD_LAZY | libc::RTLD_LOCAL,
                )
            };
            !handle.is_null()
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        true
    }
}

/// The one sentence every voice surface says on a host without the audio library.
pub(crate) const LIBRARY_UNAVAILABLE: &str = concat!(
    "Voice is unavailable: the audio library (libasound2 on Linux) is not installed on this ",
    "machine."
);

/// For an owner who only speaks, this is the one thing that opens it. No model is touched (both
/// engines load on first use); a failed open is the recovery loop's to retry.
pub fn open_speech_output_if_enabled() {
    if !library_available() {
        tracing::info!("{LIBRARY_UNAVAILABLE}");
        return;
    }
    if crate::speech::synth::is_config_enabled() {
        output::ensure_audio_output();
    }
}

/// Nothing reads it now — recognition and synthesis use [`crate::speech::models`] — and its weights
/// are gigabytes. A failure is said plainly: dead weight, not a reason to refuse anything.
pub(crate) fn remove_retired_models() {
    let Some(root) = crate::config::CONFIG.try_storage_root() else {
        return;
    };
    let dir = root.join("models");
    if !dir.exists() {
        return;
    }
    match std::fs::remove_dir_all(&dir) {
        Ok(()) => tracing::info!(dir = %dir.display(), "Removed the retired speech model tree"),
        Err(e) => {
            tracing::warn!(dir = %dir.display(), error = %e, "Could not remove the retired speech model tree");
        }
    }
}

#[cfg(test)]
mod tests {
    use sha2::Digest as _;
    use std::collections::BTreeSet;

    /// Only a stream that can no longer deliver audio is a loss: `DeviceChanged` is a reroute in
    /// place, and an overrun or a busy device recovers by itself.
    #[test]
    fn only_a_dead_stream_is_a_loss() {
        for kind in [
            cpal::ErrorKind::DeviceNotAvailable,
            cpal::ErrorKind::HostUnavailable,
            cpal::ErrorKind::StreamInvalidated,
        ] {
            assert!(
                super::is_device_loss(kind),
                "{kind:?} means no audio can be delivered"
            );
        }
        for kind in [
            cpal::ErrorKind::DeviceChanged,
            cpal::ErrorKind::DeviceBusy,
            cpal::ErrorKind::Xrun,
            cpal::ErrorKind::PermissionDenied,
        ] {
            assert!(!super::is_device_loss(kind), "{kind:?} keeps the stream");
        }
    }

    fn shim() -> Option<(String, String)> {
        let root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("vendor/alsa-sys-dlopen/src");
        Some((
            std::fs::read_to_string(root.join("generated.rs")).ok()?,
            std::fs::read_to_string(root.join("lib.rs")).ok()?,
        ))
    }

    /// A surface wrapped from an older header compiles the shim and fails in the crate that
    /// consumes it. The names come from the crate's source in the cargo registry, so the check
    /// skips elsewhere; `scripts/linux-cross-check.sh` proves it without the layout.
    #[test]
    fn the_frozen_surface_carries_every_name_the_audio_crate_uses() {
        let Some((generated, lib)) = shim() else {
            return;
        };
        let Some(used) = spelled() else {
            return;
        };
        assert!(
            !used.is_empty(),
            "the `alsa` sources on this machine name no surface symbol: the walk read them wrong"
        );
        // Five names from different modules (pcm, ctl, seq, io, the header macros), so finding them
        // shows the walk reaches real code.
        for anchor in [
            "snd_pcm_open",
            "snd_ctl_open",
            "snd_seq_event_data",
            "SND_PCM_NONBLOCK",
            "__va_list_tag",
        ] {
            assert!(used.contains(anchor), "the walk did not reach `{anchor}`");
        }
        let surface = format!("{generated}\n{lib}");
        let missing: Vec<&str> = used
            .iter()
            .map(String::as_str)
            .filter(|name| !defines(&surface, name))
            .collect();
        assert!(
            missing.is_empty(),
            "the frozen surface is missing {} name(s) `alsa` uses: {missing:?}",
            missing.len()
        );
    }

    /// A formatter run inside the vendored crate, or a hand edit, would take its byte-for-byte
    /// property away. The pin is this constant, and `.gitattributes` keeps those bytes stable on a
    /// checkout.
    #[test]
    fn the_frozen_surface_is_the_one_the_recipe_writes() {
        let Some((generated, _)) = shim() else {
            return;
        };
        assert_eq!(
            crate::util::hex_string(&sha2::Sha256::digest(generated.as_bytes())),
            "8457f90893d987230642c68409c7d152d085a35f5d39e4020e9734d28a285e8a",
            "the frozen surface changed: rebuild it with vendor/alsa-sys-dlopen/regenerate.sh, \
             then move this pin with it"
        );
    }

    /// A function is reachable only by being named, so one the layer never spells is a binding
    /// nothing can invoke — the other half of the completeness check above. Types and constants are
    /// reached through the signature of something kept.
    #[test]
    fn the_surface_carries_no_function_the_audio_crate_cannot_reach() {
        let Some((generated, _)) = shim() else {
            return;
        };
        let Some(spelled) = spelled() else {
            return;
        };
        let declared: Vec<&str> = generated
            .lines()
            .filter_map(|line| line.strip_prefix("pub unsafe fn "))
            .filter_map(|rest| rest.split('(').next())
            .collect();
        assert!(
            !declared.is_empty(),
            "the surface declares no function: the walk read it wrong"
        );
        let unreachable: Vec<&str> = declared
            .iter()
            .copied()
            .filter(|name| !spelled.contains(*name))
            .collect();
        assert!(
            unreachable.is_empty(),
            "the surface binds {} function(s) `alsa` never spells: {unreachable:?}",
            unreachable.len()
        );
    }

    /// The recipe is the authority for the committed bytes, so it has to reproduce them. Skipped
    /// where `rustc` or the two pinned inputs are absent: cargo never fetches the published
    /// `alsa-sys` — this repository patches it out. The two lines below mirror `regenerate.sh`.
    #[test]
    fn the_recipe_reproduces_the_frozen_surface() {
        let Some((generated, _)) = shim() else {
            return;
        };
        let (Some(bindings), Some(layer)) = (published_bindings(), audio_crate_source_dir()) else {
            return;
        };
        let work = crate::util::test::test_root().join("alsa-recipe");
        let _ = std::fs::remove_dir_all(&work);
        std::fs::create_dir_all(&work).expect("create the recipe's scratch directory");
        let transform = work.join("transform");
        let recipe = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("vendor/alsa-sys-dlopen/regenerate.rs");
        let compiled = std::process::Command::new("rustc")
            // The level cannot change the bytes a text transform writes, and without it the recipe
            // compiles in a third of the time.
            .args(["--edition", "2021", "-o"])
            .arg(&transform)
            .arg(&recipe)
            .output();
        let Ok(compiled) = compiled else {
            return;
        };
        assert!(
            compiled.status.success(),
            "the recipe does not compile: {}",
            String::from_utf8_lossy(&compiled.stderr)
        );
        let produced = std::process::Command::new(&transform)
            .arg(&bindings)
            .arg(&layer)
            .output()
            .expect("run the recipe");
        assert!(
            produced.status.success(),
            "the recipe failed: {}",
            String::from_utf8_lossy(&produced.stderr)
        );
        assert_eq!(
            crate::util::hex_string(&sha2::Sha256::digest(&produced.stdout)),
            crate::util::hex_string(&sha2::Sha256::digest(generated.as_bytes())),
            "the recipe no longer writes the committed surface: \
             run vendor/alsa-sys-dlopen/regenerate.sh"
        );
    }

    /// The crate's source as found in the cargo registry. Only files directly under `src`: `direct`
    /// holds the crate's own ioctl structures, not the surface.
    fn audio_crate_sources() -> Vec<String> {
        let Some(directory) = audio_crate_source_dir() else {
            return Vec::new();
        };
        let Ok(files) = std::fs::read_dir(directory) else {
            return Vec::new();
        };
        files
            .flatten()
            .map(|file| file.path())
            .filter(|path| path.extension().is_some_and(|extension| extension == "rs"))
            .filter_map(|path| std::fs::read_to_string(path).ok())
            .collect()
    }

    /// The `alsa` crate's `src` directory in the cargo registry — the keep-set the recipe reads.
    fn audio_crate_source_dir() -> Option<std::path::PathBuf> {
        let directory = registry_crate("alsa")?.join("src");
        directory.is_dir().then_some(directory)
    }

    /// The published `alsa-sys` bindings the recipe reads — a crate cargo never builds or fetches.
    fn published_bindings() -> Option<std::path::PathBuf> {
        let bindings = registry_crate("alsa-sys")?.join("src/generated.rs");
        bindings.is_file().then_some(bindings)
    }

    fn registry_crate(package: &str) -> Option<std::path::PathBuf> {
        let name = format!("{package}-{}", locked_version(package)?);
        let cargo_home = match std::env::var_os("CARGO_HOME") {
            Some(cargo_home) => std::path::PathBuf::from(cargo_home),
            None => std::path::PathBuf::from(std::env::var_os("HOME")?).join(".cargo"),
        };
        let registries = std::fs::read_dir(cargo_home.join("registry/src")).ok()?;
        for registry in registries.flatten() {
            let Ok(crates) = std::fs::read_dir(registry.path()) else {
                continue;
            };
            for entry in crates.flatten() {
                if entry.file_name().to_string_lossy() == name {
                    return Some(entry.path());
                }
            }
        }
        None
    }

    /// `None` where the source is elsewhere, so a miss says nothing about the surface.
    fn spelled() -> Option<BTreeSet<String>> {
        let sources = audio_crate_sources();
        if sources.is_empty() {
            return None;
        }
        let mut names = BTreeSet::new();
        for source in &sources {
            names.extend(names_in(source));
        }
        Some(names)
    }

    /// The version `Cargo.lock` resolves, so the check reads the crate the build compiles rather
    /// than a cached copy.
    fn locked_version(package: &str) -> Option<String> {
        let lock = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.lock"),
        )
        .ok()?;
        let mut lines = lock.lines();
        while let Some(line) = lines.next() {
            if line == format!("name = \"{package}\"") {
                let version = lines.next()?.strip_circumfix("version = \"", '"')?;
                return Some(version.to_owned());
            }
        }
        None
    }

    /// The surface's own names in the shape the bindings emit, so `snd_pcm` is not read as present
    /// because `snd_pcm_t` is.
    fn defines(surface: &str, name: &str) -> bool {
        [
            format!("fn {name}("),
            format!("type {name} ="),
            format!("struct {name} {{"),
            format!("union {name} {{"),
            format!("const {name}:"),
        ]
        .iter()
        .any(|shape| surface.contains(shape.as_str()))
    }

    /// The `snd_*` and `SND_*` identifiers it spells, plus those named through its `alsa` alias for
    /// `alsa_sys`. The surface declares no modules, so every `alsa::`-qualified name is a surface
    /// item; the crate's own module paths live in doc comments, stripped below.
    fn names_in(source: &str) -> BTreeSet<String> {
        let code = without_comments(source);
        let mut names = BTreeSet::new();
        let mut current = String::new();
        for ch in code.chars() {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                current.push(ch);
                continue;
            }
            if current.starts_with("snd_") || current.starts_with("SND_") {
                names.insert(std::mem::take(&mut current));
            } else {
                current.clear();
            }
        }
        if current.starts_with("snd_") || current.starts_with("SND_") {
            names.insert(current);
        }
        for (index, _) in code.match_indices("alsa::") {
            let rest = &code[index + "alsa::".len()..];
            let end = rest
                .find(|ch: char| !(ch.is_ascii_alphanumeric() || ch == '_'))
                .unwrap_or(rest.len());
            if end > 0 {
                names.insert(rest[..end].to_owned());
            }
        }
        names
    }

    /// `//` to end of line, `/* */` and `"…"` whole: a `snd_*` name in either is prose — `alsa`
    /// labels its own errors `from_const("snd_…", …)` beside the call it makes.
    ///
    /// This reads the shapes `alsa`'s sources are written in, not Rust: no raw string with a quote
    /// inside, no char literal holding one, no nested block comment — a source with one would be
    /// mis-read silently. `vendor/alsa-sys-dlopen/regenerate.rs` carries the same scan and the two
    /// cannot share code, so a change here is a change there.
    fn without_comments(source: &str) -> String {
        let chars: Vec<char> = source.chars().collect();
        let mut code = String::with_capacity(source.len());
        let mut index = 0;
        while index < chars.len() {
            match chars[index] {
                '/' if chars.get(index + 1) == Some(&'/') => {
                    while index < chars.len() && chars[index] != '\n' {
                        index += 1;
                    }
                }
                '/' if chars.get(index + 1) == Some(&'*') => {
                    index += 2;
                    while index < chars.len()
                        && !(chars[index] == '*' && chars.get(index + 1) == Some(&'/'))
                    {
                        index += 1;
                    }
                    index += 2;
                }
                '"' => {
                    index += 1;
                    while index < chars.len() {
                        if chars[index] == '\\' {
                            index += 2;
                            continue;
                        }
                        let done = chars[index] == '"';
                        index += 1;
                        if done {
                            break;
                        }
                    }
                }
                ch => {
                    code.push(ch);
                    index += 1;
                }
            }
        }
        code
    }
}
