//! Managed-binary release mechanics shared by every installer that fetches a prebuilt artifact:
//! chrome-use, the managed bun runtime, the Bot API server, the product's own ffmpeg pair,
//! photocraft, the HyperFrames browser build and npm package, and self-update.
//!
//! Each tool lands where its own installer puts it — bun in `~/.bun/bin`, the browser helper in
//! `/usr/local/bin` when it already holds a copy or can be written, else `~/.local/bin` (Windows:
//! `%LOCALAPPDATA%\Programs\chrome-use`), the vendor defaults quoted at
//! [`chrome_use_user_bin_dir`]; nothing here edits the owner's search path
//! (`crate::util::owner_path` does). Every install is swapped in atomically and verified against
//! the publisher's SHA-256 digest where one is published; the browser build, the HyperFrames npm
//! package and self-update publish none and rely on their own checks. The primitives are
//! release-format agnostic — chrome-use reads a `<asset>.sha256` sidecar and a tar.gz, bun a
//! `SHASUMS256.txt` and a zip — and the prerelease streams are read through their own listing, not
//! `releases/latest`. [`mahbot_install_dir`] is the one place inside the product naming its own
//! install location.

use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

// Follow the `releases/latest` redirect and take its last path segment (the tag), avoiding the
// api.github.com rate limit. Messages carry a classified reason and no URL, so they are safe to
// record verbatim.
pub(crate) async fn fetch_latest_tag(repo: &str, timeout: Duration) -> Result<String, String> {
    use crate::util::http::build_download_client;

    let url = format!("https://github.com/{repo}/releases/latest");
    let client = build_download_client(timeout)
        .map_err(|_| "the release check's own client could not be built".to_string())?;
    let response = client
        .get(&url)
        .send()
        .await
        .map_err(|e| format!("release check request failed: {}", request_reason(&e)))?;
    if !response.status().is_success() {
        return Err(format!("release check got HTTP {}", response.status()));
    }
    let tag = response
        .url()
        .path_segments()
        .and_then(|mut segments| segments.next_back().map(str::to_string))
        .unwrap_or_default();
    if tag.is_empty() {
        return Err("release redirect resolved to an empty tag".to_string());
    }
    Ok(tag)
}

/// The `owner/repo` a release stream lives in, named once by [`crate::self_update::RELEASE_REPO`]
/// so no installer can drift onto another host.
pub(crate) fn release_repo() -> &'static str {
    crate::self_update::RELEASE_REPO
        .trim_start_matches("https://github.com/")
        .trim_end_matches('/')
}

/// Releases per listing page; a caller counts a page's entries against this to know it is last,
/// since the streams share one listing.
pub(crate) const LISTING_PAGE_SIZE: usize = 100;

/// Pages read before a stream is reported missing: on a shared listing, newer releases can push its
/// newest build off the first page.
pub(crate) const LISTING_PAGES: u32 = 10;

/// How long a release's own small files may take — a page of the listing, a checksum list — as
/// opposed to the artifact itself, which runs on the download client's bound.
pub(crate) const METADATA_TIMEOUT: Duration = Duration::from_secs(20);

/// The total bound of one artifact download: a managed binary is tens of megabytes.
const DOWNLOAD_TIMEOUT: Duration = Duration::from_mins(20);

/// The client every managed-binary request runs on: the shared download client, whose total bound
/// and connect timeout are the policy an artifact of this size needs. One per process — it owns the
/// pool.
pub(crate) fn download_client() -> Result<&'static reqwest::Client, String> {
    static CLIENT: std::sync::OnceLock<Result<reqwest::Client, String>> =
        std::sync::OnceLock::new();
    CLIENT
        .get_or_init(|| {
            crate::util::http::build_download_client(DOWNLOAD_TIMEOUT)
                .map_err(|e| format!("the release client could not be built: {e}"))
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// One page of a GitHub release listing — the only place a prerelease is named, which is why such a
/// stream is read here. `subject` names what is looked up, since the failure is recorded verbatim.
/// `None` is JSON that is not a release array (an API error, a proxy's answer).
pub(crate) async fn release_page(
    url: &str,
    page: u32,
    subject: &str,
) -> Result<Option<Vec<serde_json::Value>>, String> {
    let separator = if url.contains('?') { '&' } else { '?' };
    let url = format!("{url}{separator}per_page={LISTING_PAGE_SIZE}&page={page}");
    let response = download_client()?
        .get(&url)
        .header(reqwest::header::USER_AGENT, crate::util::http::USER_AGENT)
        .timeout(METADATA_TIMEOUT)
        .send()
        .await
        .map_err(|e| format!("{subject} could not be fetched: {}", request_reason(&e)))?;
    if !response.status().is_success() {
        return Err(format!(
            "{subject} could not be fetched: HTTP {}",
            response.status()
        ));
    }
    let listing: serde_json::Value = response
        .json()
        .await
        .map_err(|e| format!("{subject} could not be read: {}", request_reason(&e)))?;
    Ok(match listing {
        serde_json::Value::Array(releases) => Some(releases),
        _ => None,
    })
}

pub(crate) async fn fetch_sha256_sums(url: &str, subject: &str) -> Result<String, String> {
    let response = download_client()?
        .get(url)
        .timeout(METADATA_TIMEOUT)
        .send()
        .await
        .map_err(|e| format!("{subject} could not be fetched: {}", request_reason(&e)))?;
    if !response.status().is_success() {
        return Err(format!(
            "{subject} could not be fetched: HTTP {}",
            response.status()
        ));
    }
    response
        .text()
        .await
        .map_err(|e| format!("{subject} could not be read: {}", request_reason(&e)))
}

/// The digest `asset` must have, from the line naming that file; `None` when the body names no such
/// file — no other artifact is ever substituted.
pub(crate) fn sha256_for(body: &str, asset: &str) -> Option<String> {
    body.lines()
        .filter_map(parse_sha256_sidecar)
        .find(|(_, name)| name == asset)
        .map(|(digest, _)| digest)
}

/// The newest release: the tag its URLs are built from, and the version a copy is compared with.
pub(crate) struct Release {
    pub(crate) tag: String,
    pub(crate) version: semver::Version,
}

pub(crate) async fn latest_release(repo: &str, timeout: Duration) -> Result<Release, String> {
    let tag = fetch_latest_tag(repo, timeout).await?;
    let version = version_from_tag(&tag)
        .ok_or_else(|| "the newest release's tag carries no version".to_string())?;
    Ok(Release { tag, version })
}

// A short, path-free reason for a failed request: the HTTP status, else the transport kind. The
// error's display text names the URL and is unused.

pub(crate) fn request_reason(error: &reqwest::Error) -> String {
    if let Some(status) = error.status() {
        return format!("HTTP {status}");
    }
    let kind = if error.is_timeout() {
        "timeout"
    } else if error.is_connect() {
        "connect"
    } else if error.is_request() {
        "request"
    } else if error.is_body() || error.is_decode() {
        "body"
    } else {
        "transport"
    };
    format!("{kind} failure")
}

pub(crate) fn download_reason(error: &anyhow::Error) -> String {
    for cause in error.chain() {
        if let Some(rejected) = cause.downcast_ref::<crate::util::http::ChecksumMismatch>() {
            return rejected.to_string();
        }
        if let Some(reqwest) = cause.downcast_ref::<reqwest::Error>() {
            return request_reason(reqwest);
        }
        if let Some(io) = cause.downcast_ref::<std::io::Error>() {
            return format!("download failed ({})", io.kind());
        }
    }
    "the release download could not be completed".to_string()
}

/// Download `url` to `dest`, verifying the stream against `expected_sha256` (skipped when empty)
/// and the size against `size_check`; failures carry `subject` and a classified reason. Uses no
/// timeout override and no progress callback — callers needing either must not use this.
pub(crate) async fn download_checked(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    expected_sha256: &str,
    size_check: crate::util::http::DownloadSizeCheck,
    subject: &str,
) -> Result<(), String> {
    crate::util::http::download_verified(
        client,
        url,
        dest,
        expected_sha256,
        None,
        size_check,
        |_, _| {},
    )
    .await
    .map_err(|e| format!("{subject} could not be downloaded: {}", download_reason(&e)))
}

// `(hash, filename)` from a `.sha256` sidecar. The hash must be 64 hex chars (lowercased) and a
// filename must be present — a bare-hash sidecar is rejected so a cross-paired sidecar cannot
// verify another asset.

#[must_use]
pub(crate) fn parse_sha256_sidecar(body: &str) -> Option<(String, String)> {
    let mut tokens = body.split_whitespace();
    let hash = tokens.next()?;
    let filename = tokens.next()?.to_string();
    let valid_hash = hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit());
    valid_hash.then(|| (hash.to_ascii_lowercase(), filename))
}

/// Parse a version token into a [`semver::Version`], stripping a leading `v` so both spellings the
/// helper's `--version` banner can print parse.
#[must_use]
pub(crate) fn parse_version_token(s: &str) -> Option<semver::Version> {
    semver::Version::parse(s.strip_prefix('v').unwrap_or(s)).ok()
}

/// A publisher's short version (`10.3`, as the Bot API reports and tags itself), padded to semver.
#[must_use]
pub(crate) fn parse_short_version(text: &str) -> Option<semver::Version> {
    let text = text.trim();
    let mut parts = text.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next().unwrap_or("0").parse().ok()?;
    let patch = parts.next().unwrap_or("0").parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some(semver::Version::new(major, minor, patch))
}

/// The version a tag carries (`v1.5.140`, `bun-v1.2.21`): the whole tag is tried first so a bare
/// version keeps its prerelease suffix.
#[must_use]
pub(crate) fn version_from_tag(tag: &str) -> Option<semver::Version> {
    parse_version_token(tag).or_else(|| tag.split(['-', '_', '/']).find_map(parse_version_token))
}

// Replace the binary at `dest` with `fresh`, never leaving a broken install. Unix: copy to a
// `<dest>.mahbot_tmp` sibling, keep the old file's permissions (0o755 when `dest` is new), rename
// (atomic, safe over a running binary). Windows: a running exe cannot be overwritten or deleted but
// CAN be renamed — `dest` aside to `dest.old`, the copy in, the aside restored on failure and
// removed best-effort (it fails while the old binary runs; the next swap clears it). Messages name
// the step and the io kind, never a path.
fn swap_binary_in_place(fresh: &Path, dest: &Path) -> Result<(), String> {
    let tmp = dest.with_extension("mahbot_tmp");
    let _ = fs::remove_file(&tmp);
    fs::copy(fresh, &tmp).map_err(|e| {
        format!(
            "the staged copy for the swap could not be prepared ({})",
            e.kind()
        )
    })?;
    // Unix: keep the old binary's mode (0o755 on first install) so the swap never drops the
    // executable bit.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(dest).map_or(0o755, |m| m.permissions().mode() & 0o777);
        fs::set_permissions(&tmp, fs::Permissions::from_mode(mode)).map_err(|e| {
            format!(
                "the staged copy's permissions could not be set ({})",
                e.kind()
            )
        })?;
    }

    if cfg!(target_os = "windows") && dest.exists() {
        rename_aside_swap(&tmp, dest)
    } else {
        fs::rename(&tmp, dest)
            .map_err(|e| format!("the new copy could not be moved into place ({})", e.kind()))
    }
}

/// Place a tree built elsewhere at `dest`, swapping an existing one aside ([`rename_aside_swap`]).
pub(crate) fn place_staged_tree(staged: &Path, dest: &Path) -> Result<(), String> {
    if dest.exists() {
        return rename_aside_swap(staged, dest);
    }
    fs::rename(staged, dest).map_err(|e| {
        format!(
            "the staged copy could not be moved into place ({})",
            e.kind()
        )
    })
}

/// The name a swap sets the replaced tree aside under: the whole name plus `.old`, not its
/// extension replaced, which a name carrying a dot would lose.
fn aside_of(dest: &Path) -> PathBuf {
    let mut aside = dest.as_os_str().to_os_string();
    aside.push(".old");
    PathBuf::from(aside)
}

/// The rename-aside swap: move `dest` aside, rename `tmp` in, restore the aside if the final rename
/// fails. On Windows it is what makes replacing a running exe possible at all, and the ffmpeg
/// installer swaps a whole directory through it: a half-placed copy must never stand where a whole
/// one did. `dest` must exist. Aside removal is best-effort — it fails while the old copy is in
/// use, and the next swap clears it. Plain `fs` calls, so it is unit-testable on every OS; failure
/// messages carry no path, only the failing step and its io kind.
fn rename_aside_swap(tmp: &Path, dest: &Path) -> Result<(), String> {
    let aside = aside_of(dest);
    remove_any(&aside);
    fs::rename(dest, &aside)
        .map_err(|e| format!("the installed copy could not be moved aside ({})", e.kind()))?;
    if let Err(e) = fs::rename(tmp, dest) {
        if let Err(restore) = fs::rename(&aside, dest) {
            return Err(format!(
                "the new copy could not be moved into place ({}); the restore also failed ({}) — \
                 the file that was there is gone and must be put back by hand",
                e.kind(),
                restore.kind()
            ));
        }
        return Err(format!(
            "the new copy could not be moved into place ({})",
            e.kind()
        ));
    }
    remove_any(&aside);
    Ok(())
}

pub(crate) fn remove_any(path: &Path) {
    if path.is_dir() {
        let _ = fs::remove_dir_all(path);
    } else {
        let _ = fs::remove_file(path);
    }
}

/// Put the freshly extracted `fresh` binary at `dest`, creating its directory first. The swap is
/// atomic, so whatever sat there is replaced in one step or not at all, and the executable bit is
/// forced back on because the swap carries the old file's mode over — an install that lost its bit
/// would otherwise survive a reinstall unchanged. Its failure carries no path, only the operation
/// and its io kind.
pub(crate) fn place_extracted(fresh: &Path, dest: &Path) -> Result<(), String> {
    let Some(dir) = dest.parent() else {
        return Err("the directory it lives in could not be resolved".to_string());
    };
    fs::create_dir_all(dir).map_err(|e| {
        format!(
            "the directory it lives in could not be created ({})",
            e.kind()
        )
    })?;
    swap_binary_in_place(fresh, dest)?;
    set_executable(dest)
}

// How long an existing copy waits before its version is checked, so the check never competes with
// the boot.

const REFRESH_DELAY: Duration = Duration::from_mins(5);

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum WhenMissing {
    /// Install it: for the product's own components, the copy is what must exist.
    Install,
    /// Leave the machine alone: a tool that was never used costs nothing until it is.
    Skip,
}

/// First retry delay for a swap waiting on an idle copy, and the ceiling it doubles up to: a run
/// may last minutes, so the wait must not become a poll loop.
const SWAP_RETRY: Duration = Duration::from_millis(100);
const SWAP_RETRY_CEILING: Duration = Duration::from_secs(2);

/// Take a managed copy exclusively for the rename that replaces it, waiting for the runs that hold
/// it without blocking runs that start meanwhile: tokio's `RwLock` serves a queued writer before
/// later readers, so awaiting the write guard would queue every new run behind the one already
/// going. A swap only replaces a copy nobody is reading, so it is taken by retrying.
pub(crate) async fn swap_when_idle(
    in_use: &'static tokio::sync::RwLock<()>,
) -> tokio::sync::RwLockWriteGuard<'static, ()> {
    let mut wait = SWAP_RETRY;
    loop {
        if let Ok(guard) = in_use.try_write() {
            return guard;
        }
        tokio::time::sleep(wait).await;
        wait = (wait * 2).min(SWAP_RETRY_CEILING);
    }
}

const NO_RELEASE: &str =
    "the installed copy's version could not be read and the newest release could not be looked up";

/// The release a start-time install was handed, or the reason there is none — nothing was compared.
pub(crate) fn release_or_reason(release: Option<Release>) -> Result<Release, String> {
    release.ok_or_else(|| NO_RELEASE.to_string())
}

/// Bring one of the product's own tools to the newest release. `present` reports whether the tool
/// holds an executable copy, which decides whether anything is compared and what the host is left
/// with after a failure. An absent (or non-executable) copy is installed at once, or left alone
/// when `when_missing` says its absence is normal; a copy in place waits [`REFRESH_DELAY`] and is
/// only then checked. The steps are closures called here, so none can run before that delay;
/// `install` runs only when the versions differ and receives the release already resolved, so the
/// tag is never fetched twice. A working copy whose release cannot be looked up is left alone and
/// retried next start; an unusable one is repaired. Failures are recorded at WARN — the level that
/// survives the 8-hour INFO retention and shows in the issues view — and never remove the installed
/// copy; no reason names a local path or a value from the owner's environment.
pub(crate) async fn install_on_start(
    tool: &str,
    present: impl Fn() -> bool,
    installed_version: impl AsyncFnOnce() -> Option<semver::Version>,
    latest: impl AsyncFnOnce() -> Result<Release, String>,
    install: impl AsyncFnOnce(Option<Release>) -> Result<PathBuf, String>,
    when_missing: WhenMissing,
) {
    let missing = !present();
    if missing && when_missing == WhenMissing::Skip {
        tracing::debug!("{tool} was never used — nothing to refresh");
        return;
    }
    let mut release = None;
    if !missing {
        // Both facts a comparison needs stay off the boot path: the probe spawns the tool and the
        // update it may lead to downloads a release.
        tokio::time::sleep(REFRESH_DELAY).await;
        let installed = installed_version().await;
        match (installed, latest().await) {
            // The copy is the release on offer: nothing to download. SemVer precedence, so build
            // metadata never forces a re-download.
            (Some(installed), Ok(latest)) if installed.cmp_precedence(&latest.version).is_eq() => {
                tracing::debug!("{tool} is already at {} — not downloading", latest.version);
                return;
            }
            (Some(_), Err(reason)) => {
                report_failure(tool, &present, missing, &reason);
                return;
            }
            (_, Ok(latest)) => release = Some(latest),
            (None, Err(_)) => {}
        }
    }
    match install(release).await {
        Ok(path) if missing => tracing::info!("{tool} installed at {}", path.display()),
        Ok(path) => tracing::debug!("{tool} brought up to date at {}", path.display()),
        Err(reason) => report_failure(tool, &present, missing, &reason),
    }
}

/// Record a failed attempt at WARN; `present` is re-probed so the message can say what the host is
/// left with.
fn report_failure(tool: &str, present: &impl Fn() -> bool, missing: bool, reason: &str) {
    let reason = crate::util::truncate(reason, 1024);
    let state = match (present(), missing) {
        (true, true) => "was installed but not completely",
        (true, false) => "could not be brought fully up to date",
        (false, true) => "could not be installed",
        (false, false) => "left the host without a working copy",
    };
    tracing::warn!("{tool} {state} (retried on the next start): {reason}");
}

pub(crate) fn extract_single_file_tar_gz(
    archive: &Path,
    dir: &Path,
    file_name: &str,
) -> Result<PathBuf, String> {
    let path = sole(extract_named_files_tar_gz(archive, dir, &[file_name], &[])?);
    set_executable(&path)?;
    Ok(path)
}

pub(crate) fn extract_member_tar_gz(
    archive: &Path,
    dir: &Path,
    member: &str,
) -> Result<PathBuf, String> {
    let path = sole(extract_tar_gz(
        archive,
        dir,
        &[member],
        &[],
        index_of_member,
    )?);
    set_executable(&path)?;
    Ok(path)
}

pub(crate) fn extract_single_file_zip(
    archive: &Path,
    dir: &Path,
    file_name: &str,
) -> Result<PathBuf, String> {
    let path = sole(extract_named_files_zip(archive, dir, &[file_name], &[])?);
    set_executable(&path)?;
    Ok(path)
}

fn sole(mut paths: Vec<PathBuf>) -> PathBuf {
    paths.pop().expect("one name, one path")
}

/// Extract the named files of a tar.gz into `dir`, matched by name at any depth, in required order.
pub(crate) fn extract_named_files_tar_gz(
    archive: &Path,
    dir: &Path,
    required: &[&str],
    optional: &[&str],
) -> Result<Vec<PathBuf>, String> {
    extract_tar_gz(archive, dir, required, optional, index_of)
}

/// [`extract_named_files_tar_gz`]'s body: `matched` decides which entry a name picks, and every
/// name lands at `<dir>/<its file name>` whatever the entry's internal path — a member named by its
/// archive path is flattened, not nested. `Err` names the first required name that is not a regular
/// file; a missing optional name is not written. Files land as the archive carried them.
fn extract_tar_gz(
    archive: &Path,
    dir: &Path,
    required: &[&str],
    optional: &[&str],
    matched: fn(&Path, &[&str]) -> Option<usize>,
) -> Result<Vec<PathBuf>, String> {
    let file = fs::File::open(archive)
        .map_err(|e| format!("the release archive could not be opened ({})", e.kind()))?;
    let mut tar_archive = tar::Archive::new(flate2::read::GzDecoder::new(file));
    let names = names_with_optional(required, optional);
    let mut extracted: Vec<Option<PathBuf>> = vec![None; names.len()];
    let entries = tar_archive
        .entries()
        .map_err(|e| format!("the release archive could not be read ({})", e.kind()))?;
    for entry in entries {
        let mut entry = entry
            .map_err(|e| format!("a release archive entry could not be read ({})", e.kind()))?;
        // An undecodable entry name names nothing anyone asked for (wanted names match exactly), so
        // it is skipped like an unrelated path. Unlike the zip reader's, this arm is reachable: tar
        // has no single-byte fallback, and one such name must not fail the whole download.
        let Ok(path) = entry.path() else {
            continue;
        };
        let path = path.into_owned();
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let Some(index) = matched(&path, &names) else {
            continue;
        };
        let name = names[index];
        // The entry lands at `<dir>/<its own file name>`, never in a tree under it.
        let out_path = dir.join(Path::new(name).file_name().unwrap_or(OsStr::new(name)));
        entry.unpack(&out_path).map_err(|e| {
            format!(
                "{name} could not be extracted from the release archive ({})",
                e.kind()
            )
        })?;
        extracted[index] = Some(out_path);
        if extracted.iter().all(Option::is_some) {
            break;
        }
    }
    collected(required, extracted)
}

/// Extract every entry of a zip under `dir`, keeping each entry's place in the tree. Only entries
/// that stay inside `dir` are written: an absolute, rooted or `..`-carrying entry is refused rather
/// than followed.
pub(crate) fn extract_tree_zip(archive: &Path, dir: &Path) -> Result<(), String> {
    let file = fs::File::open(archive)
        .map_err(|e| format!("the release archive could not be opened ({})", e.kind()))?;
    let mut zip = zip::ZipArchive::new(file)
        .map_err(|e| format!("the release archive could not be read ({})", zip_reason(&e)))?;
    for index in 0..zip.len() {
        let mut entry = zip.by_index(index).map_err(|e| {
            format!(
                "a release archive entry could not be read ({})",
                zip_reason(&e)
            )
        })?;
        let name = entry.name().map_err(|e| {
            format!(
                "a release archive entry name could not be read ({})",
                zip_reason(&e)
            )
        })?;
        let Some(relative) = safe_entry_path(&name) else {
            return Err("the release archive holds a path outside its own tree".to_string());
        };
        let out = dir.join(relative);
        if entry.is_dir() {
            create_dir(&out)?;
            continue;
        }
        if let Some(parent) = out.parent() {
            create_dir(parent)?;
        }
        let mut out_file = fs::File::create(&out).map_err(|e| {
            format!(
                "a release archive entry could not be written ({})",
                e.kind()
            )
        })?;
        std::io::copy(&mut entry, &mut out_file).map_err(|e| {
            format!(
                "a release archive entry could not be extracted ({})",
                e.kind()
            )
        })?;
    }
    Ok(())
}

fn create_dir(path: &Path) -> Result<(), String> {
    fs::create_dir_all(path).map_err(|e| {
        format!(
            "a release archive directory could not be created ({})",
            e.kind()
        )
    })
}

/// The path an entry is written to under the extraction root, `None` when it names anything outside
/// it: absolute, rooted, or a `..` component anywhere.
fn safe_entry_path(name: &str) -> Option<PathBuf> {
    use std::path::Component;

    let mut path = PathBuf::new();
    for component in Path::new(name).components() {
        match component {
            Component::Normal(part) => path.push(part),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    (!path.as_os_str().is_empty()).then_some(path)
}

/// Extract every `required` name, and every `optional` one the archive carries, from a zip into
/// `dir`, returning the required paths in that order. Entries match by file name at any depth but
/// are always written to `<dir>/<name>`, so a nested `bun-<target>/` layout still lands correctly;
/// `Err` names the first required name that is not a regular file.
pub(crate) fn extract_named_files_zip(
    archive: &Path,
    dir: &Path,
    required: &[&str],
    optional: &[&str],
) -> Result<Vec<PathBuf>, String> {
    let file = fs::File::open(archive)
        .map_err(|e| format!("the release archive could not be opened ({})", e.kind()))?;
    let mut zip = zip::ZipArchive::new(file)
        .map_err(|e| format!("the release archive could not be read ({})", zip_reason(&e)))?;
    let names = names_with_optional(required, optional);
    let mut extracted: Vec<Option<PathBuf>> = vec![None; names.len()];
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i).map_err(|e| {
            format!(
                "a release archive entry could not be read ({})",
                zip_reason(&e)
            )
        })?;
        if !entry.is_file() {
            continue;
        }
        // This archive library falls back to a single-byte encoding, so a refused name is not a
        // case a real archive reaches; it names nothing asked for, so it is skipped.
        let Some(name) = entry.name().ok() else {
            continue;
        };
        let Some(index) = index_of(Path::new(name.as_ref()), &names) else {
            continue;
        };
        let name = names[index];
        let out_path = dir.join(name);
        let mut out_file = fs::File::create(&out_path)
            .map_err(|e| format!("{name} could not be written ({})", e.kind()))?;
        std::io::copy(&mut entry, &mut out_file).map_err(|e| {
            format!(
                "{name} could not be extracted from the release archive ({})",
                e.kind()
            )
        })?;
        extracted[index] = Some(out_path);
        if extracted.iter().all(Option::is_some) {
            break;
        }
    }
    collected(required, extracted)
}

/// The names one extraction looks for: required, then optional, so `collected` reads the front.
fn names_with_optional<'a>(required: &[&'a str], optional: &[&'a str]) -> Vec<&'a str> {
    required.iter().chain(optional).copied().collect()
}

fn index_of(path: &Path, names: &[&str]) -> Option<usize> {
    let file_name = path.file_name()?;
    names.iter().position(|name| file_name == OsStr::new(name))
}

/// The position in `members` an entry's own archive path ends at: `bin/tool` matches
/// `pkg/bin/tool`, never a same-named completion script elsewhere in the tree.
fn index_of_member(path: &Path, members: &[&str]) -> Option<usize> {
    members.iter().position(|member| path.ends_with(member))
}

fn collected(required: &[&str], extracted: Vec<Option<PathBuf>>) -> Result<Vec<PathBuf>, String> {
    extracted
        .into_iter()
        .zip(required)
        .map(|(path, name)| path.ok_or_else(|| format!("the release archive carries no {name}")))
        .collect()
}

/// A path-free reason for a failed zip operation: the io kind when the error wraps one, else the
/// library's own short sentence.
#[must_use]
fn zip_reason(error: &zip::result::ZipError) -> String {
    match error {
        zip::result::ZipError::Io(error) => error.kind().to_string(),
        other => other.to_string(),
    }
}

/// Make a binary executable by resetting its full mode to 0o755: an archive may carry no mode at
/// all, and neither the probe nor the install step may rely on one. Its failure names the io kind
/// only, never the path.
#[cfg(unix)]
pub(crate) fn set_executable(path: &Path) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).map_err(|e| {
        format!(
            "the executable bit could not be set on the installed copy ({})",
            e.kind()
        )
    })
}

// Callers use `?` uniformly, so the signature mirrors the Unix implementation.
#[cfg(not(unix))]
#[expect(clippy::unnecessary_wraps)]
pub(crate) fn set_executable(_path: &Path) -> Result<(), String> {
    Ok(())
}

// The compile-time `(os, arch)` pair selecting a release asset, from `cfg!`, so it is right
// whatever the runtime host is.

pub(crate) fn host_os_arch() -> Result<(&'static str, &'static str), String> {
    let os = if cfg!(target_os = "macos") {
        "macos"
    } else if cfg!(target_os = "linux") {
        "linux"
    } else if cfg!(target_os = "windows") {
        "windows"
    } else {
        return Err(format!("unsupported platform: {}", std::env::consts::OS));
    };
    let arch = if cfg!(target_arch = "x86_64") {
        "x86_64"
    } else if cfg!(target_arch = "aarch64") {
        "aarch64"
    } else {
        return Err(format!("unsupported arch: {}", std::env::consts::ARCH));
    };
    Ok((os, arch))
}

#[must_use]
pub(crate) fn linux_host_is_musl() -> bool {
    Path::new("/lib/ld-musl-x86_64.so.1").exists()
        || Path::new("/lib/ld-musl-aarch64.so.1").exists()
}

// bun's standard user install dir, resolved through [`directories::UserDirs`] like the rest of the
// codebase, not a `$HOME` splice.
#[must_use]
pub(crate) fn bun_bin_dir() -> Option<PathBuf> {
    directories::UserDirs::new().map(|d| d.home_dir().join(".bun").join("bin"))
}

/// The standard per-user programs directory: `~/.local/bin` on unix, `%LOCALAPPDATA%\Programs` on
/// Windows, resolved through `directories`. It holds the product's own command on unix, and on
/// Windows it is the base the product's folder and the tools' per-user folders sit under.
#[must_use]
fn user_programs_dir() -> Option<PathBuf> {
    #[cfg(unix)]
    {
        directories::UserDirs::new().map(|d| d.home_dir().join(".local").join("bin"))
    }
    #[cfg(not(unix))]
    {
        directories::BaseDirs::new().map(|d| d.data_local_dir().join("Programs"))
    }
}

/// Where the product lives when installed from a published file: the per-user programs directory on
/// unix, the product's own folder inside it on Windows. The install scripts put it exactly here.
#[must_use]
pub(crate) fn mahbot_install_dir() -> Option<PathBuf> {
    #[cfg(unix)]
    {
        user_programs_dir()
    }
    #[cfg(not(unix))]
    {
        user_programs_dir().map(|dir| dir.join("MahBot"))
    }
}

/// The name the product's own file carries: `mahbot.exe` on Windows, `mahbot` elsewhere — in a
/// release archive, in a cargo install's `bin` directory, and at the path inside
/// [`mahbot_install_dir`].
#[must_use]
pub(crate) fn product_file_name() -> &'static str {
    if cfg!(windows) {
        "mahbot.exe"
    } else {
        "mahbot"
    }
}

/// The per-user directory the browser helper's installer falls back to when the system-wide one
/// cannot be written: `~/.local/bin` on unix, `%LOCALAPPDATA%\Programs\chrome-use` on Windows — the
/// vendor's defaults at `v1.5.140` (`install.sh:100`, `install.ps1:233`).
#[must_use]
pub(crate) fn chrome_use_user_bin_dir() -> Option<PathBuf> {
    #[cfg(unix)]
    {
        user_programs_dir()
    }
    #[cfg(not(unix))]
    {
        user_programs_dir().map(|dir| dir.join("chrome-use"))
    }
}

/// The full path of the product's own copy of the browser helper: the directory its own installer
/// uses on this host, and `file_name` inside it. On unix that is `/usr/local/bin` when it already
/// holds a copy or can be written, else [`chrome_use_user_bin_dir`]; on Windows that per-user
/// directory. Resolved from the moment's state with nothing persisted, so a copy in an unwritable
/// system directory stays the copy the agents run, and a directory that becomes writable later
/// becomes the location, leaving an unmaintained per-user copy the product neither uses nor
/// removes. Which one the owner's own terminal resolves first is his search path's order, which the
/// product neither knows nor changes.
#[cfg(unix)]
#[must_use]
pub(crate) fn chrome_use_bin_path(file_name: &str) -> Option<PathBuf> {
    let system = Path::new(SYSTEM_BIN_DIR);
    let dir = chrome_use_dir(
        crate::util::is_executable(&system.join(file_name)),
        crate::util::dir_is_writable(system),
        chrome_use_user_bin_dir(),
    )?;
    Some(dir.join(file_name))
}

#[cfg(not(unix))]
#[must_use]
pub(crate) fn chrome_use_bin_path(file_name: &str) -> Option<PathBuf> {
    Some(chrome_use_user_bin_dir()?.join(file_name))
}

/// The helper's directory on unix, from the copy probe, the system directory's writability and the
/// per-user one — pure, so a test pins the rule. The system directory is decided first, so a host
/// with no resolvable home still installs there.
#[cfg(unix)]
#[must_use]
fn chrome_use_dir(
    system_copy: bool,
    system_writable: bool,
    user: Option<PathBuf>,
) -> Option<PathBuf> {
    (system_copy || system_writable)
        .then(|| PathBuf::from(SYSTEM_BIN_DIR))
        .or(user)
}

#[cfg(unix)]
const SYSTEM_BIN_DIR: &str = "/usr/local/bin";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::test::{write_tar_gz, zip_bytes};
    #[test]
    fn safe_entry_path_rejects_anything_outside_the_extraction_root() {
        assert_eq!(
            safe_entry_path("chrome-headless-shell-linux64/chrome-headless-shell"),
            Some(PathBuf::from("chrome-headless-shell-linux64").join("chrome-headless-shell"))
        );
        assert_eq!(
            safe_entry_path("./a//b"),
            Some(PathBuf::from("a").join("b"))
        );
        assert_eq!(safe_entry_path("../escape"), None);
        assert_eq!(safe_entry_path("a/../../escape"), None);
        assert_eq!(safe_entry_path("/etc/passwd"), None);
        assert_eq!(safe_entry_path("."), None);
        #[cfg(windows)]
        assert_eq!(safe_entry_path("C:\\Windows\\system32\\x.dll"), None);
    }

    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    #[cfg(unix)]
    #[test]
    fn the_helpers_directory_is_the_system_one_whenever_it_holds_a_copy() {
        assert_eq!(
            chrome_use_dir(true, false, None),
            Some(PathBuf::from(SYSTEM_BIN_DIR))
        );
        assert_eq!(
            chrome_use_dir(false, true, None),
            Some(PathBuf::from(SYSTEM_BIN_DIR))
        );
        assert_eq!(chrome_use_dir(false, false, None), None);
        let user = PathBuf::from("/home/o/.local/bin");
        assert_eq!(
            chrome_use_dir(false, false, Some(user.clone())),
            Some(user),
            "the per-user directory is the fallback, never the preference"
        );
    }

    #[test]
    fn version_banners_and_release_tags_yield_the_same_version() {
        assert_eq!(
            parse_version_token("v1.5.100"),
            Some(semver::Version::new(1, 5, 100))
        );
        assert_eq!(
            parse_version_token("1.5.100"),
            Some(semver::Version::new(1, 5, 100))
        );
        assert_eq!(parse_version_token("latest"), None);
        assert_eq!(parse_version_token(""), None);

        assert_eq!(
            version_from_tag("v1.5.140"),
            Some(semver::Version::new(1, 5, 140))
        );
        assert_eq!(
            version_from_tag("bun-v1.2.21"),
            Some(semver::Version::new(1, 2, 21))
        );
        assert_eq!(
            version_from_tag("v1.5.140-rc1"),
            Some(semver::Version::parse("1.5.140-rc1").unwrap())
        );
        assert_eq!(version_from_tag("latest"), None);
    }

    #[test]
    fn sha256_sidecar_parses_hash_and_filename() {
        let hash = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        assert_eq!(
            parse_sha256_sidecar(&format!("{hash}  bun-linux-x64.zip")),
            Some((hash.to_string(), "bun-linux-x64.zip".to_string()))
        );
        assert_eq!(
            parse_sha256_sidecar(&format!("  {hash}  bun-darwin-arm64.zip\n")),
            Some((hash.to_string(), "bun-darwin-arm64.zip".to_string()))
        );
        assert_eq!(
            parse_sha256_sidecar(&format!("{}  x.tar.gz", hash.to_uppercase())),
            Some((hash.to_string(), "x.tar.gz".to_string()))
        );
        assert_eq!(parse_sha256_sidecar(hash), None);
        assert_eq!(parse_sha256_sidecar("abcd  x.tar.gz"), None);
        assert_eq!(
            parse_sha256_sidecar(&format!("{}  x.tar.gz", "g".repeat(64))),
            None
        );
        assert_eq!(parse_sha256_sidecar(""), None);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn swap_binary_in_place_preserves_permissions_and_leaves_no_temp() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let dest = dir.path().join("bun");
        let fresh = dir.path().join("fresh");

        fs::write(&dest, "old").expect("write old dest");
        fs::set_permissions(&dest, fs::Permissions::from_mode(0o755)).expect("chmod dest");
        fs::write(&fresh, "new").expect("write fresh");
        fs::set_permissions(&fresh, fs::Permissions::from_mode(0o755)).expect("chmod fresh");

        swap_binary_in_place(&fresh, &dest).expect("swap");
        assert_eq!(fs::read(&dest).expect("read dest"), b"new".as_slice());
        assert_eq!(
            fs::metadata(&dest).expect("stat dest").permissions().mode() & 0o777,
            0o755
        );
        assert!(
            !dest.with_extension("mahbot_tmp").exists(),
            "no temp sibling left"
        );

        // A second swap over an existing install keeps the running binary's mode.
        fs::set_permissions(&dest, fs::Permissions::from_mode(0o700)).expect("chmod dest");
        fs::write(&fresh, "newer").expect("write fresh 2");
        swap_binary_in_place(&fresh, &dest).expect("swap 2");
        assert_eq!(fs::read(&dest).expect("read dest"), b"newer".as_slice());
        assert_eq!(
            fs::metadata(&dest).expect("stat dest").permissions().mode() & 0o777,
            0o700
        );
        assert!(
            !dest.with_extension("mahbot_tmp").exists(),
            "no temp sibling left"
        );
    }

    #[test]
    fn rename_aside_swap_replaces_and_restores() {
        let dir = tempfile::tempdir().expect("tempdir");
        let dest = dir.path().join("bun");
        let tmp = dir.path().join("prepared");
        fs::write(&dest, "old").expect("write dest");
        fs::write(&tmp, "new").expect("write tmp");

        rename_aside_swap(&tmp, &dest).expect("swap");
        assert_eq!(fs::read(&dest).expect("read dest"), b"new");
        assert!(!aside_of(&dest).exists());
        assert!(!tmp.exists());

        // A prepared copy that does not exist makes the rename fail; the old binary must come back.
        fs::write(&dest, "old").expect("write dest again");
        let missing = dir.path().join("missing");
        assert!(rename_aside_swap(&missing, &dest).is_err());
        assert_eq!(fs::read(&dest).expect("read dest"), b"old");
        assert!(!aside_of(&dest).exists(), "aside was moved back");
    }

    #[test]
    fn extract_single_file_tar_gz_handles_a_nested_layout() {
        let dir = tempfile::tempdir().expect("tempdir");
        let entry = "pkg/bin/bun";
        let archive = dir.path().join("pkg.tar.gz");
        write_tar_gz(&archive, &[(entry, b"NESTED" as &[u8])]);

        let out = extract_single_file_tar_gz(&archive, dir.path(), "bun").expect("extract");
        assert_eq!(out, dir.path().join("bun"));
        assert_eq!(fs::read(&out).expect("read extracted"), b"NESTED");
    }

    #[test]
    fn extract_single_file_zip_lands_at_the_dir_root() {
        let dir = tempfile::tempdir().expect("tempdir");
        let archive = dir.path().join("pkg.zip");
        fs::write(&archive, zip_bytes(&[("bun", b"BIN")])).expect("write archive");

        let out = extract_single_file_zip(&archive, dir.path(), "bun").expect("extract");
        assert_eq!(out, dir.path().join("bun"));
        assert_eq!(fs::read(&out).expect("read extracted"), b"BIN");
        #[cfg(unix)]
        {
            assert_ne!(
                fs::metadata(&out)
                    .expect("stat extracted")
                    .permissions()
                    .mode()
                    & 0o111,
                0
            );
        }
    }
}
