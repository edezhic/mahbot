//! Obtaining and updating the product's managed copy of the vendor's `photocraft-cli`.
//!
//! The archive is this platform's own and its digest comes from the release's `SHA256SUMS.txt` —
//! the ffmpeg installer's trust model, which misses a checksum file rewritten with its archive.
//!
//! The order makes a failure harmless: the checksum line is read before anything is downloaded, the
//! archive is verified as it streams into a staging directory inside the install root, and only a
//! copy that runs and reports the release version is swapped into place, exclusively against the
//! runs reading it. The root is `<configuration directory>/photocraft`.

use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use semver::Version;

use crate::util::managed_bin::{self, Release, WhenMissing};

/// The vendor's repository (brand: ArtCraft).
const REPO: &str = "storytold/photocraft";

/// The release's asset host, and the checksum file beside it.
const DOWNLOADS: &str = "https://github.com/storytold/photocraft/releases/download";
const CHECKSUMS: &str = "SHA256SUMS.txt";

/// A local file needing longer than this to print its banner cannot run.
const VERSION_TIMEOUT: Duration = Duration::from_secs(10);

/// The one file taken out of the archive; Windows needs the suffix to see it as executable.
const fn program_file() -> &'static str {
    if cfg!(windows) {
        "photocraft-cli.exe"
    } else {
        "photocraft-cli"
    }
}

/// The one install in flight: a start-time install and a first use never overlap.
static INSTALLING: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Shared by every run, exclusive while an install replaces the copy.
static IN_USE: tokio::sync::RwLock<()> = tokio::sync::RwLock::const_new(());

/// One subdirectory of the product's configuration directory — never the daemon's swept temp root,
/// never a package-manager directory. A test run's root is the test root, so `cargo test` never
/// installs into a live product.
#[cfg_attr(
    test,
    expect(clippy::unnecessary_wraps, reason = "the test root always resolves")
)]
fn root() -> Result<PathBuf, String> {
    #[cfg(test)]
    let dir = crate::util::test::test_root().join("photocraft");
    #[cfg(not(test))]
    let dir = crate::config::default_config_dir()
        .map_err(|_| "the product's configuration directory is unavailable".to_string())?
        .join("photocraft");
    Ok(dir)
}

/// Whether a copy is in place and executable.
fn installed() -> bool {
    root().is_ok_and(|root| crate::util::is_executable(&root.join(program_file())))
}

/// Hold the managed copy for one run: the read guard stops a refresh replacing it underneath.
pub(super) async fn hold_for_run()
-> Result<(tokio::sync::RwLockReadGuard<'static, ()>, PathBuf, PathBuf), String> {
    ensure_installed().await.map_err(recorded)?;
    let held = IN_USE.read().await;
    let root = root()?;
    let program = root.join(program_file());
    Ok((held, root, program))
}

/// Install the newest release when no copy is in place; an existing one stands.
async fn ensure_installed() -> Result<(), String> {
    if installed() {
        return Ok(());
    }
    let _installing = INSTALLING.lock().await;
    // A caller that waited for the lock may find the copy another one just placed.
    if installed() {
        return Ok(());
    }
    let release = managed_bin::latest_release(REPO, managed_bin::METADATA_TIMEOUT).await?;
    let program = install_locked(&release).await?;
    tracing::info!(
        "photocraft {} installed at {}",
        release.version,
        program.display()
    );
    Ok(())
}

/// Bring an installed copy to the newest release at start-up. A machine that never used the tool
/// is left alone — it is installed on first use instead — and the check happens only after the
/// shared refresh delay. A failure is retried on the next start, never removing a working copy.
pub async fn install_on_start() {
    managed_bin::install_on_start(
        "photocraft",
        installed,
        installed_version,
        async || managed_bin::latest_release(REPO, managed_bin::METADATA_TIMEOUT).await,
        async |release| {
            let release = managed_bin::release_or_reason(release)?;
            install(&release).await
        },
        WhenMissing::Skip,
    )
    .await;
}

/// The installed copy's version from its banner; `None` when there is none or it does not run.
async fn installed_version() -> Option<Version> {
    installed_version_at(&root().ok()?).await
}

/// [`installed_version`] for an already resolved root.
async fn installed_version_at(root: &Path) -> Option<Version> {
    let program = root.join(program_file());
    if !crate::util::is_executable(&program) {
        return None;
    }
    reports(root, &program).await
}

/// The version `program` reports from `cwd`; `None` when it does not run.
async fn reports(cwd: &Path, program: &Path) -> Option<Version> {
    let outcome = crate::tools::shell::run_internal_program_outcome(
        cwd,
        program,
        &["--version".to_string()],
        &[],
        Some(VERSION_TIMEOUT),
    )
    .await;
    if !outcome.success {
        return None;
    }
    banner_version(&outcome.output)
}

/// The version a banner reports: `photocraft-cli 0.20.1 (…)` is 0.20.1.
fn banner_version(text: &str) -> Option<Version> {
    text.lines()
        .next()?
        .split_whitespace()
        .find_map(managed_bin::parse_version_token)
}

/// This platform's archive, named the way the vendor names it: macOS ships one universal build for
/// both architectures, and Windows spells its architectures `x64`/`arm64`. `None` for a pair the
/// product does not build for or the vendor publishes nothing for — never another pair's archive.
fn asset_name(version: &str, os: &str, arch: &str) -> Option<String> {
    let name = match (os, arch) {
        ("macos", "x86_64" | "aarch64") => format!("photocraft-cli-{version}-macos-universal.zip"),
        ("linux", "x86_64") => format!("photocraft-{version}-linux-x86_64.tar.gz"),
        ("linux", "aarch64") => format!("photocraft-{version}-linux-aarch64.tar.gz"),
        ("windows", "x86_64") => format!("photocraft-{version}-windows-x64-portable.zip"),
        ("windows", "aarch64") => format!("photocraft-{version}-windows-arm64-portable.zip"),
        _ => return None,
    };
    Some(name)
}

/// Download, verify, prove and place the one file; the old copy stands until it proves itself.
async fn install(release: &Release) -> Result<PathBuf, String> {
    let _installing = INSTALLING.lock().await;
    install_locked(release).await
}

/// [`install`] under the lock its caller already holds.
async fn install_locked(release: &Release) -> Result<PathBuf, String> {
    use crate::util::http::{DownloadSizeCheck, download_verified};

    let root = root()?;
    let program = root.join(program_file());
    // A caller that waited for the lock may see the copy the holder just placed.
    if installed_version_at(&root).await.as_ref() == Some(&release.version) {
        return Ok(program);
    }
    let asset = prepare(&root, &release.version)?;
    let tag = &release.tag;

    let sums = managed_bin::fetch_sha256_sums(
        &format!("{DOWNLOADS}/{tag}/{CHECKSUMS}"),
        "the release's checksum file",
    )
    .await?;
    // Read before anything is downloaded, so a release without a line refuses with no traffic.
    let digest = managed_bin::sha256_for(&sums, &asset)
        .ok_or_else(|| "the release carries no checksum for this platform's archive".to_string())?;

    // On the same filesystem as its destination, so the placement is a rename.
    let staging = tempfile::Builder::new()
        .prefix(".staging-")
        .tempdir_in(&root)
        .map_err(|e| format!("the staging directory could not be created ({})", e.kind()))?;
    let archive = staging.path().join(&asset);
    download_verified(
        managed_bin::download_client()?,
        &format!("{DOWNLOADS}/{tag}/{asset}"),
        &archive,
        &digest,
        None,
        DownloadSizeCheck::Exact,
        |_, _| {},
    )
    .await
    .map_err(|e| {
        format!(
            "the photocraft release could not be downloaded: {}",
            managed_bin::download_reason(&e)
        )
    })?;
    let staged = extract(&archive, staging.path())?;

    // The proof no checksum gives: it runs here and reports the release's version.
    if reports(&root, &staged).await.as_ref() != Some(&release.version) {
        return Err(format!(
            "the downloaded photocraft-cli could not run, or does not report version {}",
            release.version
        ));
    }
    let _swap = managed_bin::swap_when_idle(&IN_USE).await;
    managed_bin::place_extracted(&staged, &program)?;
    Ok(program)
}

/// The install root, created first, and this platform's archive name.
fn prepare(root: &Path, version: &Version) -> Result<String, String> {
    fs::create_dir_all(root).map_err(|e| {
        format!(
            "the product's photocraft directory could not be created ({})",
            e.kind()
        )
    })?;
    let (os, arch) = managed_bin::host_os_arch()?;
    asset_name(&version.to_string(), os, arch)
        .ok_or_else(|| format!("the vendor publishes no photocraft build for {os}-{arch}"))
}

/// The one file out of this platform's container: the zips carry the program under its bare name,
/// the Linux tar at `bin/photocraft-cli` beside a same-named script, so match by path, not name.
fn extract(archive: &Path, dir: &Path) -> Result<PathBuf, String> {
    if archive.extension().and_then(OsStr::to_str) == Some("zip") {
        managed_bin::extract_single_file_zip(archive, dir, program_file())
    } else {
        let member = format!("bin/{}", program_file());
        managed_bin::extract_member_tar_gz(archive, dir, &member)
    }
}

/// Record a failed install at WARN, which survives the INFO retention, and pass the reason on.
fn recorded(reason: String) -> String {
    tracing::warn!(
        "photocraft could not be installed (retried on the next use): {}",
        crate::util::truncate(&reason, 1024)
    );
    reason
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_install_creates_its_root_before_it_fetches_anything() {
        // Without this the first install fails on its staging directory.
        let parent = tempfile::tempdir().expect("a temporary parent");
        let root = parent.path().join("photocraft");
        assert!(!root.exists());
        // Whatever the platform check answers, the root is created first.
        let _ = prepare(&root, &Version::new(0, 20, 1));
        assert!(root.is_dir(), "{} was not created", root.display());
    }

    #[test]
    fn the_tar_extraction_takes_the_program_and_not_the_completion_script_named_like_it() {
        // Matching by name alone would install the completion script; the bare `bin/<name>` would
        // find nothing in the wrapped tree.
        let dir = tempfile::tempdir().expect("a temporary directory");
        let top = "photocraft-0.20.1-linux-x86_64";
        let decoy = format!("{top}/share/bash-completion/completions/{}", program_file());
        let program = format!("{top}/bin/{}", program_file());
        let entries: Vec<(&str, &[u8])> = vec![
            (&decoy, b"complete -W 'convert run info' photocraft-cli"),
            (&program, b"the program"),
        ];
        let archive = dir.path().join("photocraft-0.20.1-linux-x86_64.tar.gz");
        crate::util::test::write_tar_gz(&archive, &entries);
        let out = extract(&archive, dir.path()).expect("the program is extracted");
        assert_eq!(out, dir.path().join(program_file()));
        assert_eq!(
            fs::read(&out).expect("the extracted file is readable"),
            b"the program"
        );
    }
}
