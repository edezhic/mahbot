//! Install and update the Bot API server binary: the product's own build of
//! `tdlib/telegram-bot-api`, published as prereleases tagged `tgapi-v<version>`, which keeps the
//! product's updater untouched (it reads `releases/latest` and `version.txt`, never pointing at
//! one). After the download it is the shared managed-binary machinery: `SHA256SUMS`, a verified
//! download, one extracted file, an atomic swap. Removing the install is the whole server root,
//! binary included.

use std::path::PathBuf;

use semver::Version;

const TAG_PREFIX: &str = "tgapi-v";

/// Test hook: a releases listing in GitHub's shape; the product's update channel is untouched.
const RELEASES_URL_ENV: &str = "MAHBOT_TGAPI_RELEASES_URL";

fn releases_url() -> String {
    format!(
        "https://api.github.com/repos/{}/releases",
        crate::util::managed_bin::release_repo()
    )
}

const fn file_name() -> &'static str {
    if cfg!(windows) {
        "telegram-bot-api.exe"
    } else {
        "telegram-bot-api"
    }
}

/// Beside the server's state, never in the daemon's swept temp root.
pub(super) fn binary_path() -> Option<PathBuf> {
    Some(
        crate::config::default_config_dir()
            .ok()?
            .join("telegram-bot-api")
            .join("bin")
            .join(file_name()),
    )
}

pub(super) fn present() -> bool {
    binary_path().is_some_and(|path| crate::util::is_executable(&path))
}

pub(super) struct Release {
    tag: String,
    pub(super) version: Version,
    archive_url: String,
    sums_url: Option<String>,
}

/// This host's asset tag, or the platform it is not published for. Windows has one x64 artifact:
/// Windows 11 on ARM emulates x64 user-mode processes, so it serves both.
fn asset_platform() -> Result<(&'static str, &'static str), String> {
    let (os, arch) = crate::util::managed_bin::host_os_arch()?;
    let arch = if os == "windows" && arch == "aarch64" {
        "x86_64"
    } else {
        arch
    };
    Ok((os, arch))
}

/// The newest release for this host: pages are read until one carries a build.
pub(super) async fn latest() -> Result<Release, String> {
    let (os, arch) = asset_platform()?;
    let base = std::env::var(RELEASES_URL_ENV).unwrap_or_else(|_| releases_url());
    for page in 1..=crate::util::managed_bin::LISTING_PAGES {
        let listing =
            crate::util::managed_bin::release_page(&base, page, "the newest server release")
                .await?
                .unwrap_or_default();
        if let Some(release) = newest_for(&listing, os, arch) {
            return Ok(release);
        }
        if listing.len() < crate::util::managed_bin::LISTING_PAGE_SIZE {
            break;
        }
    }
    Err(format!("no server release is published for {os}-{arch}"))
}

fn parse_version(text: &str) -> Option<Version> {
    crate::util::managed_bin::parse_short_version(text.strip_prefix(TAG_PREFIX)?)
}

fn newest_for(listing: &[serde_json::Value], os: &str, arch: &str) -> Option<Release> {
    let extension = if os == "windows" { "zip" } else { "tar.gz" };
    listing
        .iter()
        .filter_map(|release| {
            let tag = release["tag_name"].as_str()?;
            let version = parse_version(tag)?;
            let assets = release["assets"].as_array()?;
            let asset = |suffix: &str| {
                assets.iter().find_map(|asset| {
                    let name = asset["name"].as_str()?;
                    name.ends_with(suffix)
                        .then(|| asset["browser_download_url"].as_str().map(String::from))
                        .flatten()
                })
            };
            let archive_url = asset(&format!("-{os}-{arch}.{extension}"))?;
            Some(Release {
                tag: tag.to_string(),
                version,
                archive_url,
                sums_url: asset("SHA256SUMS"),
            })
        })
        .max_by(|a, b| a.version.cmp(&b.version))
}

/// Download, verify, extract and place `release`'s archive. Every failure names the operation and a
/// reason with no local path and no URL.
pub(super) async fn install(release: Release) -> Result<Version, String> {
    use crate::util::http::{DownloadSizeCheck, download_verified};

    let dest = binary_path().ok_or_else(|| "the install directory is unavailable".to_string())?;
    let file = file_name();
    let client = crate::util::managed_bin::download_client()?;
    let hash = match &release.sums_url {
        Some(url) => {
            let body =
                crate::util::managed_bin::fetch_sha256_sums(url, "the checksum list").await?;
            let asset = release.archive_url.rsplit('/').next().unwrap_or_default();
            crate::util::managed_bin::sha256_for(&body, asset)
                .ok_or_else(|| "the release publishes no checksum for this artifact".to_string())?
        }
        None => return Err("the release publishes no checksum list".to_string()),
    };

    let work = tempfile::tempdir().map_err(|e| {
        format!(
            "the download's temporary directory could not be created ({})",
            e.kind()
        )
    })?;
    let archive = work
        .path()
        .join(release.archive_url.rsplit('/').next().unwrap_or("server"));
    download_verified(
        client,
        &release.archive_url,
        &archive,
        &hash,
        None,
        DownloadSizeCheck::None,
        |_, _| {},
    )
    .await
    .map_err(|e| {
        format!(
            "the server release could not be downloaded: {}",
            crate::util::managed_bin::download_reason(&e)
        )
    })?;

    let fresh = if archive.extension().and_then(|e| e.to_str()) == Some("zip") {
        crate::util::managed_bin::extract_single_file_zip(&archive, work.path(), file)?
    } else {
        crate::util::managed_bin::extract_single_file_tar_gz(&archive, work.path(), file)?
    };
    // Proven before it replaces a working copy: a checksum-valid artifact can still fail to run,
    // and with no version to compare the update check could never repair it.
    if super::server::reported_version_at(&fresh).await.is_none() {
        return Err("the downloaded server binary could not run".to_string());
    }
    crate::util::managed_bin::place_extracted(&fresh, &dest)?;
    tracing::info!(
        version = %release.version,
        tag = %release.tag,
        "telegram-bot-api: installed"
    );
    Ok(release.version)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn listing() -> Vec<serde_json::Value> {
        serde_json::json!([
            {
                "tag_name": "tgapi-v10.1",
                "assets": [
                    {"name": "telegram-bot-api-10.1-linux-x86_64.tar.gz",
                     "browser_download_url": "https://example.test/10.1/linux"},
                    {"name": "SHA256SUMS", "browser_download_url": "https://example.test/10.1/sums"}
                ]
            },
            {
                "tag_name": "tgapi-v10.3",
                "assets": [
                    {"name": "telegram-bot-api-10.3-linux-x86_64.tar.gz",
                     "browser_download_url": "https://example.test/10.3/linux"},
                    {"name": "SHA256SUMS", "browser_download_url": "https://example.test/10.3/sums"}
                ]
            },
            {
                "tag_name": "tgapi-v10.4",
                "assets": [
                    {"name": "telegram-bot-api-10.4-windows-x86_64.zip",
                     "browser_download_url": "https://example.test/10.4/windows"},
                    {"name": "SHA256SUMS", "browser_download_url": "https://example.test/10.4/sums"}
                ]
            },
            {
                "tag_name": "v0.8.0",
                "assets": [
                    {"name": "mahbot-0.8.0-linux-x86_64.tar.gz",
                     "browser_download_url": "https://example.test/mahbot/linux"}
                ]
            }
        ])
        .as_array()
        .expect("the listing is an array")
        .clone()
    }

    #[test]
    fn the_newest_release_for_the_host_wins_and_the_product_channel_is_ignored() {
        let release = newest_for(&listing(), "linux", "x86_64").expect("a release");
        assert_eq!(release.version, Version::new(10, 3, 0));
        assert_eq!(release.archive_url, "https://example.test/10.3/linux");
        assert_eq!(
            release.sums_url.as_deref(),
            Some("https://example.test/10.3/sums")
        );
    }
}
