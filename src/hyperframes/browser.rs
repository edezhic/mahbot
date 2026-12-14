//! The Chrome for Testing headless shell HyperFrames renders in: the `chrome-headless-shell` build
//! Google publishes for this platform, downloaded once into the configuration directory.
//!
//! Google publishes no checksum, so nothing is verified by digest: the binary is extracted into a
//! scratch directory and run with `--version` before it is placed, then moved with one `rename`, so
//! a half-extracted tree never appears under a version another run would pick up. A cached copy is
//! proved the same way when picked up, and a build that does not run here is remembered by version;
//! a build whose check the product itself stopped is not the build's verdict.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::tools::shell::ProgramOutcome;
use crate::util::http::{DownloadSizeCheck, build_download_client, download_verified};

/// The channel Google calls "last known good", and the file listing each channel's version.
const LAST_KNOWN_GOOD: &str = "https://googlechromelabs.github.io/chrome-for-testing/last-known-good-versions-with-downloads.json";

const VERSION_TIMEOUT: Duration = Duration::from_secs(60);

static INSTALLING: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Held shared for every render and exclusively while the cache changes, so the build a render
/// launches from is never removed under it.
static IN_USE: tokio::sync::RwLock<()> = tokio::sync::RwLock::const_new(());

/// The file recording a build this machine could not run, keyed by its version.
const UNPROVEN: &str = ".unproven";

/// What a build that does not run here is answered with.
const DOES_NOT_RUN: &str = "the browser build does not run on this machine";

/// The shell one render uses, and the guard that keeps the cache from removing it.
pub(super) struct Shell {
    pub(super) binary: PathBuf,
    _held: tokio::sync::RwLockReadGuard<'static, ()>,
}

/// Why the renderer has no browser to launch.
#[derive(Debug)]
pub(super) enum Unavailable {
    /// Nothing can be launched: no cached build runs here and no download produced one.
    Missing(String),
    /// The build is there, but the product's own check of it was stopped: nothing is recorded
    /// against it, and the same copy is tried again.
    Unchecked(String),
}

enum Unproven {
    /// The product itself ended the check: worth another attempt, nothing remembered.
    Stopped(String),
    /// The build does not run here: remembered by version and reported instead of downloaded.
    DoesNotRun,
}

/// A Chrome for Testing version: four numeric components, ordered here since `semver` cannot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ChromeVersion([u64; 4]);

impl ChromeVersion {
    /// The version a cache directory's name or the listing names.
    fn parse(text: &str) -> Option<Self> {
        let mut parts = text.trim().split('.');
        let mut numbers = [0_u64; 4];
        for number in &mut numbers {
            *number = parts.next()?.parse().ok()?;
        }
        if parts.next().is_some() {
            return None;
        }
        Some(Self(numbers))
    }

    fn spelling(self) -> String {
        format!("{}.{}.{}.{}", self.0[0], self.0[1], self.0[2], self.0[3])
    }
}

/// The archive platform tag for a host, `None` where Google publishes nothing. Windows on ARM takes
/// the x64 build: there is no `win-arm64`, and Windows 11 emulates it.
#[must_use]
fn platform_for(os: &str, arch: &str) -> Option<&'static str> {
    Some(match (os, arch) {
        ("macos", "x86_64") => "mac-x64",
        ("macos", "aarch64") => "mac-arm64",
        ("linux", "x86_64") => "linux64",
        ("linux", "aarch64") => "linux-arm64",
        ("windows", "x86_64" | "aarch64") => "win64",
        _ => return None,
    })
}

/// The archive platform tag for THIS build, or `None`.
#[must_use]
fn platform() -> Option<&'static str> {
    let (os, arch) = crate::util::managed_bin::host_os_arch().ok()?;
    platform_for(os, arch)
}

const fn binary_name() -> &'static str {
    if cfg!(target_os = "windows") {
        "chrome-headless-shell.exe"
    } else {
        "chrome-headless-shell"
    }
}

fn root() -> Result<PathBuf, String> {
    let root = crate::config::default_config_dir()
        .map(|dir| dir.join("chrome-headless-shell"))
        .map_err(|_| "the product's configuration directory is unavailable".to_string())?;
    fs::create_dir_all(&root).map_err(|e| {
        format!(
            "the product's browser directory could not be created ({})",
            e.kind()
        )
    })?;
    Ok(root)
}

/// Every cached copy of this platform's shell, newest first.
fn cached(root: &Path, platform: &str) -> Vec<(ChromeVersion, PathBuf)> {
    let folder = format!("chrome-headless-shell-{platform}");
    let mut copies = Vec::new();
    for entry in fs::read_dir(root).into_iter().flatten().flatten() {
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        let Some(version) = ChromeVersion::parse(&name) else {
            continue;
        };
        let binary = entry.path().join(&folder).join(binary_name());
        if crate::util::is_executable(&binary) {
            copies.push((version, binary));
        }
    }
    copies.sort_by_key(|(version, _)| std::cmp::Reverse(*version));
    copies
}

/// The newest cached copy that proves by running, `None` when none does. A copy recorded as one
/// that does not run here is skipped ([`UNPROVEN`]); a proof the product itself stopped is no
/// verdict — that copy stays, the older ones are still tried, and the first such reason answers
/// when none proves.
async fn usable(root: &Path, platform: &str) -> Result<Option<PathBuf>, Unavailable> {
    let mut stopped = None;
    for (version, binary) in cached(root, platform) {
        if recorded_unproven(root, version).is_some() {
            continue;
        }
        match prove_it_runs(&binary, root).await {
            Ok(()) => return Ok(Some(binary)),
            Err(Unproven::DoesNotRun) => record_unproven(root, version, DOES_NOT_RUN),
            Err(Unproven::Stopped(reason)) => {
                stopped.get_or_insert(reason);
            }
        }
    }
    match stopped {
        Some(reason) => Err(Unavailable::Unchecked(reason)),
        None => Ok(None),
    }
}

/// [`usable`] with the guard that keeps the build in place, taken before the proof.
async fn shell_in_use(root: &Path, platform: &str) -> Result<Option<Shell>, Unavailable> {
    let held = IN_USE.read().await;
    Ok(usable(root, platform).await?.map(|binary| Shell {
        binary,
        _held: held,
    }))
}

/// Remove every cached build but the one just placed, and every tree a swap left behind; a scratch
/// tree is left to [`super::reclaim_scratch`], which knows a live download from an abandoned one.
fn prune(root: &Path, keep: ChromeVersion) {
    let kept = keep.spelling();
    for entry in fs::read_dir(root).into_iter().flatten().flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name != kept && name != UNPROVEN && !name.starts_with(".install-") {
            crate::util::managed_bin::remove_any(&entry.path());
        }
    }
}

/// The build recorded as one that does not run here, and the sentence recorded with it.
fn unproven_record(root: &Path) -> Option<(ChromeVersion, String)> {
    let body = fs::read_to_string(root.join(UNPROVEN)).ok()?;
    let (failed, reason) = body.split_once('\n')?;
    Some((
        ChromeVersion::parse(failed.trim())?,
        reason.trim().to_string(),
    ))
}

/// The sentence recorded for a build that did not run here, when it is the one on offer.
fn recorded_unproven(root: &Path, version: ChromeVersion) -> Option<String> {
    unproven_record(root)
        .filter(|(recorded, _)| *recorded == version)
        .map(|(_, reason)| reason)
}

fn record_unproven(root: &Path, version: ChromeVersion, reason: &str) {
    let _ = fs::write(
        root.join(UNPROVEN),
        format!("{}\n{reason}", version.spelling()),
    );
}

/// Remove the cached tree of a build this machine does not run.
fn drop_unproven(root: &Path) {
    if let Some((version, _)) = unproven_record(root) {
        let _ = fs::remove_dir_all(root.join(version.spelling()));
    }
}

/// The shell a render is handed, downloading a build when none runs here; the download is behind
/// [`INSTALLING`], so two first renders never fetch beside each other — the loser re-checks the
/// cache before it downloads anything.
pub(super) async fn ensure_shell() -> Result<Shell, Unavailable> {
    let platform = platform()
        .ok_or_else(|| Unavailable::Missing("this platform is not supported".to_string()))?;
    let root = root().map_err(Unavailable::Missing)?;
    // A download killed before it placed anything is ours to clear.
    super::reclaim_scratch(&root);
    // A tree a swap set aside and a build recorded as one that does not run are removed under the
    // guard; a render holding the cache leaves it to the next call.
    if let Ok(_swap) = IN_USE.try_write() {
        super::reclaim_aside(&root);
        drop_unproven(&root);
    }
    if let Some(shell) = shell_in_use(&root, platform).await? {
        return Ok(shell);
    }
    let _queue = INSTALLING.lock().await;
    if let Some(shell) = shell_in_use(&root, platform).await? {
        return Ok(shell);
    }
    let client = build_download_client(super::DOWNLOAD_TIMEOUT)
        .map_err(|_| Unavailable::Missing("the download client could not be built".to_string()))?;
    let (version, url) = stable_build(&client, platform)
        .await
        .map_err(Unavailable::Missing)?;
    // A build this machine already could not run is not downloaded again.
    if let Some(reason) = recorded_unproven(&root, version) {
        return Err(Unavailable::Missing(reason));
    }
    let binary = install_build(&client, &root, platform, version, &url).await?;
    // The build was proved before it was placed, so it is handed straight to the render with its
    // guard.
    Ok(Shell {
        binary,
        _held: IN_USE.read().await,
    })
}

/// The Stable channel's version and this platform's archive URL.
async fn stable_build(
    client: &reqwest::Client,
    platform: &str,
) -> Result<(ChromeVersion, String), String> {
    use crate::util::managed_bin::request_reason;

    let response = client.get(LAST_KNOWN_GOOD).send().await.map_err(|e| {
        format!(
            "the browser build list request failed: {}",
            request_reason(&e)
        )
    })?;
    if !response.status().is_success() {
        return Err(format!(
            "the browser build list got HTTP {}",
            response.status()
        ));
    }
    let body = response.text().await.map_err(|e| {
        format!(
            "the browser build list could not be read: {}",
            request_reason(&e)
        )
    })?;
    let listing = serde_json::from_str::<serde_json::Value>(&body)
        .map_err(|_| "the browser build list was not the expected document".to_string())?;
    let stable = listing
        .pointer("/channels/Stable")
        .ok_or_else(|| "the browser build list carries no stable channel".to_string())?;
    let version = stable
        .get("version")
        .and_then(|v| v.as_str())
        .and_then(ChromeVersion::parse)
        .ok_or_else(|| "the stable channel's answer carries no version".to_string())?;
    let url = stable
        .get("downloads")
        .and_then(|downloads| downloads.get("chrome-headless-shell"))
        .and_then(|builds| builds.as_array())
        .and_then(|builds| {
            builds
                .iter()
                .find(|build| build.get("platform").and_then(|p| p.as_str()) == Some(platform))
        })
        .and_then(|build| build.get("url"))
        .and_then(|url| url.as_str())
        .ok_or_else(|| "the browser build list carries no build for this platform".to_string())?;
    Ok((version, url.to_string()))
}

/// Download and place one build: the archive into scratch space, the tree proved by running it,
/// then one rename into `root/<version>/`.
async fn install_build(
    client: &reqwest::Client,
    root: &Path,
    platform: &str,
    version: ChromeVersion,
    url: &str,
) -> Result<PathBuf, Unavailable> {
    // The scratch space lives inside the cache so the final rename stays on one filesystem.
    let work = super::scratch(root).map_err(Unavailable::Missing)?;
    let archive = work.path().join("chrome-headless-shell.zip");
    // Google publishes no digest, so the proof is the binary answering below.
    download_verified(
        client,
        url,
        &archive,
        "",
        None,
        DownloadSizeCheck::None,
        |_, _| {},
    )
    .await
    .map_err(|e| {
        Unavailable::Missing(format!(
            "the browser build could not be downloaded: {}",
            crate::util::managed_bin::download_reason(&e)
        ))
    })?;
    let extracted = work.path().join("extracted");
    fs::create_dir_all(&extracted).map_err(|e| {
        Unavailable::Missing(format!(
            "the browser build could not be unpacked ({})",
            e.kind()
        ))
    })?;
    crate::util::managed_bin::extract_tree_zip(&archive, &extracted).map_err(|reason| {
        Unavailable::Missing(format!("the browser build could not be unpacked: {reason}"))
    })?;
    let folder = format!("chrome-headless-shell-{platform}");
    let binary = extracted.join(&folder).join(binary_name());
    if !binary.is_file() {
        return Err(Unavailable::Missing(
            "the browser archive carries no binary".to_string(),
        ));
    }
    // An archive does not always carry the mode bits; the copy is meant to be runnable.
    crate::util::managed_bin::set_executable(&binary).map_err(Unavailable::Missing)?;
    if let Err(unproven) = prove_it_runs(&binary, work.path()).await {
        return Err(refused(root, version, &folder, &extracted, unproven).await);
    }

    // The whole extracted tree is the copy: `<version>/<folder>/<binary>`.
    let placed = place(root, version, &folder, &extracted).await?;
    let _ = fs::remove_file(root.join(UNPROVEN));
    Ok(placed)
}

/// What a refused proof does: a build that does not run is remembered and its tree dropped.
async fn refused(
    root: &Path,
    version: ChromeVersion,
    folder: &str,
    tree: &Path,
    unproven: Unproven,
) -> Unavailable {
    match unproven {
        Unproven::DoesNotRun => {
            record_unproven(root, version, DOES_NOT_RUN);
            Unavailable::Missing(DOES_NOT_RUN.to_string())
        }
        Unproven::Stopped(reason) => {
            let _ = place(root, version, folder, tree).await;
            Unavailable::Unchecked(reason)
        }
    }
}

/// Move the unpacked tree to `root/<version>` and drop every other build, under the guard.
async fn place(
    root: &Path,
    version: ChromeVersion,
    folder: &str,
    tree: &Path,
) -> Result<PathBuf, Unavailable> {
    let placed = root.join(version.spelling());
    let _swap = IN_USE.write().await;
    crate::util::managed_bin::place_staged_tree(tree, &placed).map_err(Unavailable::Missing)?;
    prune(root, version);
    Ok(placed.join(folder).join(binary_name()))
}

/// The extracted build's own answer: it must exit clean and name itself — the only proof a download
/// without a digest can give.
async fn prove_it_runs(binary: &Path, cwd: &Path) -> Result<(), Unproven> {
    let args = vec!["--version".to_string()];
    let outcome = crate::tools::shell::run_internal_program_outcome(
        cwd,
        binary,
        &args,
        &[],
        Some(VERSION_TIMEOUT),
    )
    .await;
    proof_verdict(&outcome)
}

/// What one probe's outcome says about the build: an answer with its own name runs here; a bad exit
/// or another answer does not, and the same archive would answer alike next time. A stop is the
/// product's verdict, kept for this attempt only.
fn proof_verdict(outcome: &ProgramOutcome) -> Result<(), Unproven> {
    if outcome.stopped() {
        return Err(Unproven::Stopped(outcome.detail.clone()));
    }
    if !outcome.success
        || !outcome
            .output
            .trim_start()
            .starts_with("Google Chrome for Testing")
    {
        return Err(Unproven::DoesNotRun);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[tokio::test]
    async fn a_cached_copy_is_proved_at_use() {
        use std::os::unix::fs::PermissionsExt as _;

        let root = tempfile::tempdir().unwrap();
        let platform = "linux64";
        let write = |version: &str, body: &str| {
            let dir = root
                .path()
                .join(version)
                .join(format!("chrome-headless-shell-{platform}"));
            fs::create_dir_all(&dir).unwrap();
            let binary = dir.join(binary_name());
            fs::write(&binary, body).unwrap();
            fs::set_permissions(&binary, fs::Permissions::from_mode(0o755)).unwrap();
        };

        write("150.0.1.0", "#!/bin/sh\nexit 1\n");
        assert!(
            usable(root.path(), platform).await.ok().flatten().is_none(),
            "a copy that does not answer is not used"
        );
        let dead = ChromeVersion::parse("150.0.1.0").expect("a version");
        assert!(
            recorded_unproven(root.path(), dead).is_some(),
            "a copy that does not run is remembered, so it is never spawned again"
        );
        assert!(
            root.path().join("150.0.1.0").exists(),
            "the proof itself deletes nothing: no relocation happens where a render may be launching"
        );
        drop_unproven(root.path());
        assert!(
            !root.path().join("150.0.1.0").exists(),
            "a copy that does not run is not kept either"
        );

        write(
            "151.0.1.0",
            "#!/bin/sh\necho 'Google Chrome for Testing 151.0.1.0'\n",
        );
        let binary = usable(root.path(), platform)
            .await
            .expect("the proof completes")
            .expect("the copy that answers is used");
        assert!(
            binary.ends_with("chrome-headless-shell"),
            "got: {}",
            binary.display()
        );

        // A newer copy that does not answer is passed over for one that does.
        write("152.0.1.0", "#!/bin/sh\nexit 1\n");
        let binary = usable(root.path(), platform)
            .await
            .expect("the proof completes")
            .expect("the older copy that answers is still used");
        assert!(
            binary.starts_with(root.path().join("151.0.1.0")),
            "got: {}",
            binary.display()
        );
    }

    #[cfg(unix)]
    /// A build whose proof ends in a product stop is placed with no verdict against it, so the next
    /// call proves that copy; one that answered wrongly is remembered and its tree not kept.
    #[tokio::test]
    async fn a_stopped_proof_keeps_the_build_and_a_wrong_one_is_remembered() {
        let root = tempfile::tempdir().unwrap();
        let platform = "linux64";
        let folder = format!("chrome-headless-shell-{platform}");
        let version = ChromeVersion::parse("151.0.1.0").expect("a version");
        let unpack = |name: &str| {
            let tree = root.path().join(name);
            let dir = tree.join(&folder);
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join(binary_name()), "a build").unwrap();
            tree
        };

        let answer = refused(
            root.path(),
            version,
            &folder,
            &unpack("first"),
            Unproven::Stopped("terminated: exceeded memory limit (used ~2 GiB)".to_string()),
        )
        .await;
        assert!(matches!(answer, Unavailable::Unchecked(_)));
        assert!(
            root.path()
                .join(version.spelling())
                .join(&folder)
                .join(binary_name())
                .is_file(),
            "the build stays in the cache"
        );
        assert!(
            recorded_unproven(root.path(), version).is_none(),
            "a stop is the product's verdict, never the build's"
        );

        let answer = refused(
            root.path(),
            version,
            &folder,
            &unpack("second"),
            Unproven::DoesNotRun,
        )
        .await;
        assert!(matches!(answer, Unavailable::Missing(_)));
        assert_eq!(
            recorded_unproven(root.path(), version).as_deref(),
            Some(DOES_NOT_RUN)
        );
        // The record is for that build only: a newer version is tried normally.
        let newer = ChromeVersion::parse("152.0.1.0").expect("a version");
        assert_eq!(
            recorded_unproven(root.path(), newer),
            None,
            "a build that did not run is remembered for that build only"
        );
    }
}
