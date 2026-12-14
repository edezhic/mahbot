//! The machine-wide model root, and the fixed table of files the speech engines read.
//!
//! The root is the inference crate's own ([`mahbot_inference::paths::root`]): one location per
//! operating system, no environment variable and no fallback. The installer provisions it and the
//! product creates it when missing, so an install whose installer never ran can still fetch its
//! set.
//!
//! A purpose fetches its own set and nothing else, so spoken replies never make recognition
//! download their weights; the folder is never enumerated for model files, so anything else in it —
//! another consumer's corpus folders above all — is never touched; the one other name touched is a
//! part file of the product's own (`<name>.part-<pid>-<seq>`) that a killed fetch left behind.
//! Identity is the digest, never the name: the recognition body sits under this exact name in other
//! repositories with other bytes.
//!
//! The digest is checked once per process start ([`check_once`]), so a load only stats the files; a
//! missing set is fetched in the background at start ([`super::prefetch_recognition`]) — a fetch
//! only, never a load.

use crate::util::UnwrapPoison;
use anyhow::{Context as _, Result, bail};
use mahbot_inference::ced::CED_MODEL;
use mahbot_inference::loader::{self, Role};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;
use tracing::{debug, info, warn};

/// The root, created when it is missing: a path that cannot be created is an error naming it, never
/// a substitute location.
#[cfg(not(test))]
pub(crate) fn root() -> Result<PathBuf> {
    let dir = mahbot_inference::paths::root();
    ensure_root(&dir)?;
    Ok(dir)
}

/// No test resolves the live root: the set there is the owner's, and hashing it would map
/// gigabytes.
#[cfg(test)]
pub(crate) fn root() -> Result<PathBuf> {
    bail!("speech does not run under test")
}

fn ensure_root(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir)
        .with_context(|| format!("creating the model directory {}", dir.display()))
}

/// A purpose is a set: its own files and fetch, so one engine never waits on the other's gigabytes.
#[derive(Clone, Copy)]
pub(crate) enum Purpose {
    Listening,
    Recognition,
    Synthesis,
}

impl Purpose {
    pub(crate) const fn title(self) -> &'static str {
        match self {
            Self::Listening => "Speech recognition (listening)",
            Self::Recognition => "Speech recognition",
            Self::Synthesis => "Speech synthesis",
        }
    }

    pub(crate) const fn what(self) -> &'static str {
        match self {
            Self::Listening | Self::Recognition => "speech",
            Self::Synthesis => "speech synthesis",
        }
    }
}

/// The source is per entry because it cannot be derived: the recognition body's upstream file is
/// named differently, so a URL built from our name would 404.
struct ModelFile {
    name: &'static str,
    bytes: u64,
    sha256: &'static str,
    url: &'static str,
    timeout: Duration,
}

fn model_files(purpose: Purpose) -> Result<Vec<ModelFile>> {
    match purpose {
        Purpose::Listening => recognition_pair(),
        Purpose::Recognition => {
            let mut files = recognition_pair()?;
            files.push(tagger());
            Ok(files)
        }
        Purpose::Synthesis => synthesis_pair(),
    }
}

fn recognition_pair() -> Result<Vec<ModelFile>> {
    let Some((body, projector)) = loader::pair_files(Role::Recognition) else {
        bail!("the inference crate publishes no recognition pair");
    };
    Ok(vec![
        ModelFile {
            name: body,
            bytes: 1_282_435_552,
            sha256: "3893b8926065bbff3da7586d21d8711a9b4fa4fa8f12cd0cefad58e31b2660b6",
            url: "https://huggingface.co/mradermacher/Qwen3-ASR-1.7B-GGUF/resolve/664b960e358348943aefcdc26b3cf09eff1fb0ac/Qwen3-ASR-1.7B.Q4_K_M.gguf",
            timeout: LARGE_FILE_TIMEOUT,
        },
        ModelFile {
            name: projector,
            bytes: 355_709_344,
            sha256: "46c1d533af3f354ceb37ce855dbceff7da7fa7cf1e6a523df3b13440bd164c0d",
            url: "https://huggingface.co/ggml-org/Qwen3-ASR-1.7B-GGUF/resolve/36a678687ba7d07a74ca70ccb0e36902e005fb80/mmproj-Qwen3-ASR-1.7B-Q8_0.gguf",
            timeout: LARGE_FILE_TIMEOUT,
        },
    ])
}

/// The wake word never reads it.
fn tagger() -> ModelFile {
    ModelFile {
        name: CED_MODEL,
        bytes: 43_707_680,
        sha256: "c391ed8697a1b08d7c1a463e4940a5c3a2f670e0544ab0d8ee23b544583602a8",
        url: "https://huggingface.co/mudler/ced-gguf/resolve/b5e9a4aad6438763c8da16079d77563fbed35c65/ced-small-f16.gguf",
        timeout: SMALL_FILE_TIMEOUT,
    }
}

/// The repository carries no model card, so the digest is the whole provenance; the projector's
/// role is in its metadata, so the recognition projector cannot stand in for it.
fn synthesis_pair() -> Result<Vec<ModelFile>> {
    let Some((body, projector)) = loader::pair_files(Role::Synthesis) else {
        bail!("the inference crate publishes no synthesis pair");
    };
    Ok(vec![
        ModelFile {
            name: body,
            bytes: 1_035_965_280,
            sha256: "8d18c94acb2addd042f97da63c98be144eafa76d0d9495177eab65130cf85129",
            url: "https://huggingface.co/ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF/resolve/ca27d74bc954b73dadab5b71ca265d87fc861a7c/Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M.gguf",
            timeout: LARGE_FILE_TIMEOUT,
        },
        ModelFile {
            name: projector,
            bytes: 446_422_912,
            sha256: "6fd65188839bcd6ecc91b277ad471e22a0edfada4699a0fe82f1165c18cfcce2",
            url: "https://huggingface.co/ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF/resolve/ca27d74bc954b73dadab5b71ca265d87fc861a7c/mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf",
            timeout: LARGE_FILE_TIMEOUT,
        },
    ])
}

/// Names dropped from [`model_files`] move here, so the leftover file is removed once; the folder
/// is never scanned for candidates.
const RETIRED: &[&str] = &[];

/// The large files need a long request; the 44 MB tagger finishes far inside a shorter one.
const LARGE_FILE_TIMEOUT: Duration = Duration::from_mins(30);
const SMALL_FILE_TIMEOUT: Duration = Duration::from_mins(5);

/// Files the once-per-start check found wrong; the fetch path downloads them again.
static BAD: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

fn is_bad(name: &'static str) -> bool {
    BAD.lock().unwrap_poison().contains(&name)
}

fn mark_bad(name: &'static str) {
    let mut bad = BAD.lock().unwrap_poison();
    if !bad.contains(&name) {
        bad.push(name);
    }
}

fn clear_bad(name: &'static str) {
    BAD.lock().unwrap_poison().retain(|bad| *bad != name);
}

/// Every file at its pinned size and none known wrong: the size is a stat, so a load never hashes.
pub(crate) fn usable(dir: &Path, purpose: Purpose) -> bool {
    model_files(purpose).is_ok_and(|files| {
        files
            .iter()
            .all(|file| size_of(&file_at(dir, file)) == Some(file.bytes) && !is_bad(file.name))
    })
}

/// Hash every present model file once per process start, off the request path. Nothing is fetched:
/// a wrong file is recorded so the next load fetches it again.
pub async fn check_once() {
    let Ok(dir) = root() else { return };
    let started = std::time::Instant::now();
    // `Recognition` is the superset of `Listening`: the pair is hashed once, with the tagger.
    for purpose in [Purpose::Recognition, Purpose::Synthesis] {
        let Ok(files) = model_files(purpose) else {
            continue;
        };
        for file in files {
            let path = file_at(&dir, &file);
            match verify(&path, &file).await {
                // Absent: the first use fetches it, and the fetch verifies as it streams.
                Ok(()) | Err(Why::Missing) => {}
                Err(Why::Mismatch(why)) => {
                    warn!(
                        file = %path.display(),
                        "The model file does not match its pin ({why}); the next load fetches it again"
                    );
                    mark_bad(file.name);
                }
            }
        }
    }
    info!(
        "Speech model integrity checked in {:.1}s",
        started.elapsed().as_secs_f64()
    );
}

/// A file at its pinned size and not known wrong is kept; the missing, mis-sized or known-wrong
/// ones are fetched, and `dir` is created when it is missing. `fetch_starting` fires before the
/// first byte of a real fetch, so a caller binds its notice to a download.
///
/// Nothing here hashes: a download verifies as it streams.
///
/// One fetch per set family at a time — the two recognition tiers share the pair, and a tier that
/// arrives during a fetch waits and then finds the files in place.
pub(crate) async fn ensure_in(
    dir: &Path,
    purpose: Purpose,
    client: &reqwest::Client,
    fetch_starting: &mut impl FnMut(&Path),
) -> Result<()> {
    static RECOGNITION_FETCH: std::sync::LazyLock<tokio::sync::Mutex<()>> =
        std::sync::LazyLock::new(|| tokio::sync::Mutex::new(()));
    static SYNTHESIS_FETCH: std::sync::LazyLock<tokio::sync::Mutex<()>> =
        std::sync::LazyLock::new(|| tokio::sync::Mutex::new(()));
    let _one_fetch = match purpose {
        Purpose::Listening | Purpose::Recognition => RECOGNITION_FETCH.lock().await,
        Purpose::Synthesis => SYNTHESIS_FETCH.lock().await,
    };
    ensure_root(dir)?;
    remove_retired(dir);

    let files = model_files(purpose)?;
    for file in &files {
        let path = file_at(dir, file);
        let size_matches = size_of(&path) == Some(file.bytes);
        if size_matches && !is_bad(file.name) {
            continue;
        }
        if size_matches {
            warn!(
                file = %path.display(),
                "The model file does not match its pin, fetching it again"
            );
        }
        fetch_starting(dir);
        download(client, file, &path).await?;
        clear_bad(file.name);
    }
    Ok(())
}

enum Why {
    Missing,
    Mismatch(String),
}

/// The size first (instant), then the digest; only the once-per-start check calls this.
async fn verify(path: &Path, file: &ModelFile) -> Result<(), Why> {
    match size_of(path) {
        None => return Err(Why::Missing),
        Some(len) if len != file.bytes => {
            return Err(Why::Mismatch(format!(
                "{len} bytes, the pin says {}",
                file.bytes
            )));
        }
        Some(_) => {}
    }
    let owned = path.to_path_buf();
    let expected = file.sha256;
    match tokio::task::spawn_blocking(move || crate::util::verify_sha256(&owned, expected)).await {
        Ok(Ok(())) => Ok(()),
        Ok(Err(e)) => Err(Why::Mismatch(format!("{e:#}"))),
        Err(_) => Err(Why::Mismatch("it could not be read".to_string())),
    }
}

fn size_of(path: &Path) -> Option<u64> {
    std::fs::metadata(path)
        .ok()
        .filter(std::fs::Metadata::is_file)
        .map(|meta| meta.len())
}

fn file_at(dir: &Path, file: &ModelFile) -> PathBuf {
    dir.join(file.name)
}

/// Streamed to a sibling temp file and renamed into place only once it matches its pin, so a reader
/// never sees a half-written file.
async fn download(client: &reqwest::Client, file: &ModelFile, path: &Path) -> Result<()> {
    info!(file = %path.display(), "Fetching a speech model file");
    crate::util::http::download_verified(
        client,
        file.url,
        path,
        file.sha256,
        Some(file.timeout),
        crate::util::http::DownloadSizeCheck::None,
        |downloaded, total| {
            if let Some(percent) = downloaded.saturating_mul(100).checked_div(total) {
                debug!(file = %path.display(), "{percent}% of {total} bytes");
            }
        },
    )
    .await
    .with_context(|| format!("fetching {}", path.display()))
}

/// A name outside the list is somebody else's, and a missing file is not an error.
fn remove_retired(dir: &Path) {
    for name in RETIRED {
        let path = dir.join(name);
        match std::fs::remove_file(&path) {
            Ok(()) => info!(file = %path.display(), "Removed a retired model file"),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                warn!(file = %path.display(), error = %e, "Could not remove a retired model file");
            }
        }
    }
}

/// No client-wide timeout — each request carries its own bound — and the aws-lc-rs TLS provider the
/// rest of the product installs.
pub(crate) fn download_client() -> Result<reqwest::Client> {
    crate::util::http::install_crypto_provider();
    reqwest::Client::builder()
        .user_agent(format!(
            "{} (speech model downloader)",
            crate::util::http::USER_AGENT
        ))
        .build()
        .context("Failed to create HTTP client for model download")
}

/// A failed load and one in progress are different news for someone who just spoke; both name the
/// directory, so the failure carries the path.
pub(crate) fn unloaded_message(dir: &Path, purpose: Purpose, failed: bool) -> String {
    let what = purpose.what();
    if failed {
        format!(
            "the local {what} model under {} failed to load (the loader logged why)",
            dir.display()
        )
    } else {
        format!(
            "the local {what} model under {} is still loading",
            dir.display()
        )
    }
}

/// The files are sparse, so a test needs no gigabytes.
#[cfg(test)]
pub(crate) fn write_sparse_set(dir: &Path, purpose: Purpose) {
    for file in model_files(purpose).expect("a published set") {
        std::fs::File::create(dir.join(file.name))
            .expect("a file")
            .set_len(file.bytes)
            .expect("a file of the pinned size");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch() -> tempfile::TempDir {
        tempfile::tempdir().expect("a temp dir")
    }

    #[tokio::test]
    async fn a_present_set_is_not_fetched_again() {
        let dir = scratch();
        write_sparse_set(dir.path(), Purpose::Recognition);
        // The client is only built here; nothing is fetched.
        crate::util::http::install_crypto_provider();
        let client = reqwest::Client::new();
        let mut started = false;
        ensure_in(dir.path(), Purpose::Recognition, &client, &mut |_| {
            started = true;
        })
        .await
        .expect("a present set needs no fetch");
        assert!(!started, "nothing was downloaded");
    }

    #[tokio::test]
    async fn a_file_that_is_not_the_pinned_bytes_is_a_mismatch() {
        let dir = scratch();
        let file = &model_files(Purpose::Recognition).expect("the pair")[0];
        let path = dir.path().join(file.name);
        assert!(matches!(verify(&path, file).await, Err(Why::Missing)));
        std::fs::write(&path, b"not the model").expect("a file");
        match verify(&path, file).await {
            Err(Why::Mismatch(why)) => assert!(why.contains("bytes"), "{why}"),
            _ => panic!("a file of the wrong size is a mismatch"),
        }
        assert!(
            !usable(dir.path(), Purpose::Recognition),
            "an unusable set is not present"
        );
    }
}
