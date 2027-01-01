//! Where peer message attachments live on disk: the incoming directory the library publishes
//! received files into, and the per-message outgoing copies a queued send owns until it settles.
//! Both are swept by age: an incoming file older than a day, and an outgoing directory whose row
//! is terminal or whose row vanished long ago.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, SystemTime};

use anyhow::{Context, anyhow};
use futures_util::StreamExt as _;
use tokio::io::AsyncWriteExt as _;

use crate::channels::contract::{MediaMarkerKind, truncate_bytes, url_last_segment};
use crate::channels::markers::UploadTooLarge;
use serde::{Deserialize, Serialize};

/// How long an incoming file with no owning message, or an outgoing directory with no row, is kept.
const LEFT_OVER_AGE: Duration = Duration::from_hours(24);
/// How long one remote attachment fetch may take in total.
const FETCH_TOTAL_TIMEOUT: Duration = Duration::from_mins(2);
/// How long a remote attachment fetch may wait for the next body chunk.
const FETCH_IDLE_TIMEOUT: Duration = Duration::from_secs(30);

/// The directory under the storage root that holds the peer layer's files.
const PEERS_DIR: &str = "peers";
/// The directory the library publishes received message attachments into.
const INCOMING_DIR: &str = "attachments";
/// The directory holding one durable copy per queued outgoing message.
const OUTGOING_DIR: &str = "outgoing";
/// The name the library gives its own temporary attachment files; a stored attachment name must
/// never collide with one.
const SENTINEL_PREFIX: &str = ".mahbot-attachment-";
/// The longest stored attachment name, in bytes; kept below the library's own component ceiling.
const MAX_STORED_NAME_BYTES: usize = 200;

/// The incoming attachments directory path, without creating it.
#[must_use]
fn incoming_dir(root: &Path) -> PathBuf {
    root.join(PEERS_DIR).join(INCOMING_DIR)
}

/// Create the private incoming attachments directory (0700 on unix, the `peers` parent too) and
/// verify it is a directory.
pub(crate) fn ensure_incoming_dir(root: &Path) -> anyhow::Result<PathBuf> {
    ensure_peers_dir(root)?;
    let dir = incoming_dir(root);
    ensure_private_dir(&dir)?;
    Ok(dir)
}

/// The directory holding one queued message's durable attachment copies, without creating it.
#[must_use]
fn outgoing_path(root: &Path, reference: &str) -> PathBuf {
    outgoing_root(root).join(reference)
}

/// [`outgoing_path`] for tests that inspect a queued message's directory.
#[cfg(test)]
#[must_use]
pub(crate) fn outgoing_dir(root: &Path, reference: &str) -> PathBuf {
    outgoing_path(root, reference)
}

fn outgoing_root(root: &Path) -> PathBuf {
    root.join(PEERS_DIR).join(OUTGOING_DIR)
}

/// Create the private directory for one queued message's durable attachment copies (0700 on unix,
/// the `peers` and `outgoing` parents too).
pub(crate) fn create_outgoing_dir(root: &Path, reference: &str) -> anyhow::Result<PathBuf> {
    ensure_peers_dir(root)?;
    let parent = outgoing_root(root);
    ensure_private_dir(&parent)?;
    let dir = outgoing_path(root, reference);
    ensure_private_dir(&dir)?;
    Ok(dir)
}

/// Make the `peers` directory private (0700 on unix) even when an earlier writer created it with
/// the ambient umask.
fn ensure_peers_dir(root: &Path) -> anyhow::Result<()> {
    ensure_private_dir(&root.join(PEERS_DIR))
}

/// Remove one queued message's durable attachment directory, best-effort.
pub(crate) fn remove_outgoing_dir(root: &Path, reference: &str) {
    if !is_plain_component(reference) {
        return;
    }
    let dir = outgoing_path(root, reference);
    if let Err(error) = std::fs::remove_dir_all(&dir)
        && error.kind() != std::io::ErrorKind::NotFound
    {
        tracing::debug!(
            reference,
            error = %error,
            "removing an outgoing peer attachment directory failed"
        );
    }
}

fn is_plain_component(reference: &str) -> bool {
    !reference.is_empty() && !matches!(reference, "." | "..") && !reference.contains(['/', '\\'])
}

fn ensure_private_dir(dir: &Path) -> anyhow::Result<()> {
    let mut missing = Vec::new();
    let mut current = dir;
    while !current.exists() {
        missing.push(current.to_path_buf());
        let Some(parent) = current.parent() else {
            break;
        };
        current = parent;
    }
    missing.reverse();
    for path in missing {
        dir_builder()
            .create(&path)
            .or_else(|error| {
                (error.kind() == std::io::ErrorKind::AlreadyExists)
                    .then_some(())
                    .ok_or(error)
            })
            .with_context(|| format!("creating {}", path.display()))?;
        make_private(&path);
    }
    make_private(dir);
    let metadata = std::fs::metadata(dir).with_context(|| format!("checking {}", dir.display()))?;
    if !metadata.is_dir() {
        anyhow::bail!("{} is not a directory", dir.display());
    }
    Ok(())
}

fn dir_builder() -> std::fs::DirBuilder {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt as _;
        let mut builder = std::fs::DirBuilder::new();
        builder.mode(0o700);
        builder
    }
    #[cfg(not(unix))]
    {
        std::fs::DirBuilder::new()
    }
}

fn make_private(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700));
    }
    #[cfg(not(unix))]
    let _ = path;
}

/// Delete every entry directly under the incoming directory whose mtime is older than a day,
/// including the library's hidden `.mahbot-attachment-*` leftovers.
pub(crate) fn sweep_incoming_dir(root: &Path) {
    let dir = incoming_dir(root);
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return;
    };
    let now = SystemTime::now();
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(metadata) = entry.metadata() else {
            continue;
        };
        let Ok(modified) = metadata.modified() else {
            continue;
        };
        let old = now
            .duration_since(modified)
            .is_ok_and(|age| age > LEFT_OVER_AGE);
        if !old {
            continue;
        }
        let removed = if metadata.is_dir() {
            std::fs::remove_dir_all(&path)
        } else {
            std::fs::remove_file(&path)
        };
        if let Err(error) = removed
            && error.kind() != std::io::ErrorKind::NotFound
        {
            tracing::debug!(
                path = %path.display(),
                error = %error,
                "removing a stale incoming peer attachment failed"
            );
        }
    }
}

/// Remove an outgoing message's directory when its row is terminal (`known` but not `live`), and
/// an orphan directory with no row once it is older than a day.
pub(crate) fn sweep_outgoing_dirs(root: &Path, live: &HashSet<String>, known: &HashSet<String>) {
    let dir = outgoing_root(root);
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return;
    };
    let now = SystemTime::now();
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if !file_type.is_dir() {
            continue;
        }
        let Some(name) = entry.file_name().to_str().map(str::to_string) else {
            continue;
        };
        let remove = if known.contains(&name) {
            !live.contains(&name)
        } else {
            entry
                .metadata()
                .ok()
                .and_then(|metadata| metadata.modified().ok())
                .and_then(|modified| now.duration_since(modified).ok())
                .is_some_and(|age| age > LEFT_OVER_AGE)
        };
        if remove
            && let Err(error) = std::fs::remove_dir_all(&path)
            && error.kind() != std::io::ErrorKind::NotFound
        {
            tracing::debug!(
                dir = %path.display(),
                error = %error,
                "removing a stale outgoing peer attachment directory failed"
            );
        }
    }
}

/// A file name the peer library accepts as a bare path component and that cannot break a
/// `[KIND:path]` marker: marker, frame and path characters and line-breaking/reordering characters
/// become `_`, trailing dots and spaces are dropped, a reserved library prefix is avoided, and the
/// result is bounded.
#[must_use]
pub(crate) fn safe_attachment_name(name: &str) -> String {
    let neutralized = crate::util::neutralized_name(name);
    let mapped: String = neutralized
        .chars()
        .map(|character| {
            if matches!(character, ':' | '*' | '?' | '"' | '|') || reorders_a_line(character) {
                '_'
            } else {
                character
            }
        })
        .collect();
    let mut safe = mapped.trim_end_matches(['.', ' ']).to_string();
    if safe.is_empty() {
        safe = "file".to_string();
    }
    if safe.to_ascii_lowercase().starts_with(SENTINEL_PREFIX) {
        safe = format!("file-{safe}");
    }
    if safe.len() > MAX_STORED_NAME_BYTES {
        safe = truncate_bytes(&safe, MAX_STORED_NAME_BYTES)
            .trim_end_matches(['.', ' '])
            .to_string();
        if safe.is_empty() {
            safe = "file".to_string();
        }
    }
    safe
}

/// Characters that break or reorder a line beyond what [`crate::util::neutralized_name`] maps, as
/// the library's own folder rules refuse them.
fn reorders_a_line(character: char) -> bool {
    matches!(
        character,
        '\u{061c}' | '\u{200e}' | '\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}'
    )
}

/// The name an attachment fetched from `url` is stored under: the URL path's last segment,
/// sanitized, or `download` when the address names none.
#[must_use]
pub(crate) fn remote_file_name(url: &str) -> String {
    match url_last_segment(url) {
        Some(segment) => safe_attachment_name(&segment),
        None => "download".to_string(),
    }
}

/// A destination in `dir` for `name` that does not already exist: `name` itself, or `name-2`,
/// `name-3`, … with the suffix before the extension.
async fn unique_dest(dir: &Path, name: &str) -> PathBuf {
    let first = dir.join(name);
    if !path_exists(&first).await {
        return first;
    }
    let (stem, extension) = match name.rsplit_once('.') {
        Some((stem, extension)) if !stem.is_empty() => (stem, Some(extension)),
        _ => (name, None),
    };
    let mut counter = 2_u32;
    loop {
        let candidate = match extension {
            Some(extension) => format!("{stem}-{counter}.{extension}"),
            None => format!("{stem}-{counter}"),
        };
        let path = dir.join(candidate);
        if !path_exists(&path).await {
            return path;
        }
        counter += 1;
    }
}

async fn path_exists(path: &Path) -> bool {
    tokio::fs::try_exists(path).await.unwrap_or(false)
}

/// Copy `src` into `dest_dir` under a sanitized, unique name and return the destination path; a
/// failed copy removes its partial destination.
pub(crate) async fn copy_into(src: &Path, dest_dir: &Path, name: &str) -> anyhow::Result<PathBuf> {
    let dest = unique_dest(dest_dir, name).await;
    if let Err(error) = tokio::fs::copy(src, &dest).await {
        let _ = tokio::fs::remove_file(&dest).await;
        return Err(error).with_context(|| format!("copying an attachment to {}", dest.display()));
    }
    Ok(dest)
}

/// One shared streaming client for attachment fetches: no total request timeout, so
/// [`fetch_into`] bounds the transfer itself while [`crate::util::http::get_guarded`] screens every
/// hop.
static FETCH_CLIENT: OnceLock<reqwest::Client> = OnceLock::new();

/// Stream `url` into `dest_dir` under a sanitized, unique name and return the destination path.
/// The body is capped at the peer library's file limit, the whole transfer and each wait for the
/// next chunk are bounded, and the URL is never returned in error text.
pub(crate) async fn fetch_into(url: &str, dest_dir: &Path, name: &str) -> anyhow::Result<PathBuf> {
    fetch_into_with(url, dest_dir, name, FETCH_TOTAL_TIMEOUT, FETCH_IDLE_TIMEOUT).await
}

async fn fetch_into_with(
    url: &str,
    dest_dir: &Path,
    name: &str,
    total: Duration,
    idle: Duration,
) -> anyhow::Result<PathBuf> {
    let client = FETCH_CLIENT.get_or_init(crate::util::http::build_streaming_http_client);
    let target = crate::channels::contract::media_target::recordable_target(url)
        .map(std::borrow::Cow::into_owned)
        .unwrap_or_default();
    let dest = unique_dest(dest_dir, name).await;
    match tokio::time::timeout(total, fetch_body(client, url, &target, &dest, idle)).await {
        Ok(Ok(())) => Ok(dest),
        Ok(Err(error)) => {
            let _ = tokio::fs::remove_file(&dest).await;
            Err(error)
        }
        Err(_) => {
            let _ = tokio::fs::remove_file(&dest).await;
            tracing::warn!(
                target = %target,
                "fetching a peer attachment failed: the download timed out"
            );
            Err(anyhow!(
                "the address did not finish sending the file in time"
            ))
        }
    }
}

async fn fetch_body(
    client: &reqwest::Client,
    url: &str,
    target: &str,
    dest: &Path,
    idle: Duration,
) -> anyhow::Result<()> {
    let Ok(response) = crate::util::http::get_guarded(client, url).await else {
        tracing::warn!(
            %target,
            "fetching a peer attachment failed: the address was refused or unreachable"
        );
        return Err(anyhow!("the address could not be reached"));
    };
    let status = response.status();
    if !status.is_success() {
        tracing::warn!(
            %target,
            %status,
            "fetching a peer attachment failed: the address answered with an error"
        );
        return Err(anyhow!("the address answered {status}"));
    }
    let max = mahbot_peers::peer::MAX_FILE_BYTES;
    if let Some(length) = response.content_length()
        && length > max
    {
        tracing::warn!(
            %target,
            size = length,
            "fetching a peer attachment failed: the file is larger than the limit"
        );
        return Err(anyhow::Error::new(UploadTooLarge { size: length, max }));
    }
    let mut file = tokio::fs::File::create(dest)
        .await
        .with_context(|| format!("creating {}", dest.display()))?;
    let mut stream = response.bytes_stream();
    let mut total = 0_u64;
    loop {
        let chunk = match tokio::time::timeout(idle, stream.next()).await {
            Err(_) => {
                tracing::warn!(
                    %target,
                    "fetching a peer attachment failed: the address stopped sending"
                );
                return Err(anyhow!("the address stopped sending the file"));
            }
            Ok(None) => break,
            Ok(Some(Ok(chunk))) => chunk,
            Ok(Some(Err(error))) => {
                let error = error.without_url();
                tracing::warn!(
                    %target,
                    error = %error,
                    "fetching a peer attachment failed mid-transfer"
                );
                return Err(anyhow!("the address could not be read"));
            }
        };
        total = total.saturating_add(chunk.len() as u64);
        if total > max {
            tracing::warn!(
                %target,
                size = total,
                "fetching a peer attachment failed: the file is larger than the limit"
            );
            return Err(anyhow::Error::new(UploadTooLarge { size: total, max }));
        }
        if let Err(error) = file.write_all(&chunk).await {
            tracing::warn!(
                %target,
                error = %error,
                "writing a fetched peer attachment failed"
            );
            return Err(anyhow!("the attachment could not be saved"));
        }
    }
    file.flush()
        .await
        .with_context(|| format!("finishing {}", dest.display()))?;
    Ok(())
}

/// One stored attachment kind read leniently: an unknown or non-string spelling falls back to
/// [`MediaMarkerKind::File`] so one bad entry never drops the row's other attachments.
#[derive(Debug, Clone, Copy, Serialize)]
#[serde(transparent)]
pub(crate) struct WireKind(pub(crate) MediaMarkerKind);

impl Default for WireKind {
    fn default() -> Self {
        Self(MediaMarkerKind::File)
    }
}

impl<'de> Deserialize<'de> for WireKind {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = serde_json::Value::deserialize(deserializer)?;
        Ok(Self(
            value
                .as_str()
                .and_then(MediaMarkerKind::from_noun)
                .unwrap_or(MediaMarkerKind::File),
        ))
    }
}

/// One stored attachment's wire form in the product's JSON side channels: where its file lives
/// (`path` for a queued outgoing copy, `name` for a staged incoming file) and its media kind.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct WireFile {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) name: Option<String>,
    #[serde(default)]
    pub(crate) kind: WireKind,
}

impl WireFile {
    pub(crate) fn path(path: impl Into<String>, kind: MediaMarkerKind) -> Self {
        Self {
            path: Some(path.into()),
            name: None,
            kind: WireKind(kind),
        }
    }

    pub(crate) fn name(name: impl Into<String>, kind: MediaMarkerKind) -> Self {
        Self {
            path: None,
            name: Some(name.into()),
            kind: WireKind(kind),
        }
    }
}

/// The metadata object a peer message carries for its attachment kinds, in marker order.
#[derive(Serialize, Deserialize)]
struct KindsMetadata {
    #[serde(default)]
    kinds: Vec<WireKind>,
}

/// The message metadata for `kinds`, in marker order: `{"kinds":[…]}`, or `None` when there are
/// no attachments (legacy text-only rows carry no metadata).
#[must_use]
pub(crate) fn kinds_metadata(kinds: &[MediaMarkerKind]) -> Option<String> {
    if kinds.is_empty() {
        return None;
    }
    serde_json::to_string(&KindsMetadata {
        kinds: kinds.iter().copied().map(WireKind).collect(),
    })
    .ok()
}

/// Exactly `count` attachment kinds, index-aligned from `metadata["kinds"]`; unknown, missing or
/// malformed entries default to [`MediaMarkerKind::File`] without discarding their neighbours.
#[must_use]
pub(crate) fn parse_kinds(metadata: Option<&str>, count: usize) -> Vec<MediaMarkerKind> {
    let kinds: Vec<MediaMarkerKind> = metadata
        .and_then(|text| serde_json::from_str::<KindsMetadata>(text).ok())
        .map(|metadata| metadata.kinds.into_iter().map(|kind| kind.0).collect())
        .unwrap_or_default();
    (0..count)
        .map(|index| kinds.get(index).copied().unwrap_or(MediaMarkerKind::File))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_metadata_round_trips_all_kinds_and_defaults_malformed_entries() {
        let kinds = [
            MediaMarkerKind::Image,
            MediaMarkerKind::Audio,
            MediaMarkerKind::Video,
            MediaMarkerKind::Voice,
            MediaMarkerKind::File,
        ];
        let metadata = kinds_metadata(&kinds).expect("metadata");
        assert_eq!(
            parse_kinds(Some(&metadata), kinds.len()),
            kinds.to_vec(),
            "the roundtrip preserves order and every kind"
        );
        assert_eq!(
            kinds_metadata(&[]),
            None,
            "no attachments carry no metadata"
        );
        assert_eq!(
            parse_kinds(Some("{\"kinds\":[\"image\",\"bogus\",7]}"), 4),
            vec![
                MediaMarkerKind::Image,
                MediaMarkerKind::File,
                MediaMarkerKind::File,
                MediaMarkerKind::File,
            ],
            "a malformed entry defaults to file without discarding its neighbours"
        );
        assert_eq!(
            parse_kinds(Some("not json"), 2),
            vec![MediaMarkerKind::File, MediaMarkerKind::File]
        );
        assert_eq!(
            parse_kinds(None, 1),
            vec![MediaMarkerKind::File],
            "legacy rows read as files"
        );
    }

    #[test]
    fn safe_attachment_name_satisfies_the_library_component_rules() {
        let long_name = format!("{}.png", "x".repeat(400));
        let cases = [
            "photo.png",
            "a/b\\c:d<e>f\"g|h?i*j.png",
            "[IMAGE:notes].txt",
            "trailing dots and spaces.  ",
            ".mahbot-attachment-1234",
            ".MAHBOT-ATTACHMENT-abc",
            "..",
            ".",
            "   ",
            "line\nbreak\u{202e}reorder.txt",
            long_name.as_str(),
        ];
        for case in cases {
            let safe = safe_attachment_name(case);
            assert!(!safe.is_empty(), "{case:?} produced an empty name");
            assert!(safe.len() <= MAX_STORED_NAME_BYTES, "{case:?}: {safe:?}");
            assert!(
                !safe.chars().any(|character| matches!(
                    character,
                    '/' | '\\' | ':' | '<' | '>' | '"' | '|' | '?' | '*' | '[' | ']' | '\n' | '\r'
                ) || character.is_control()
                    || reorders_a_line(character)),
                "{case:?}: {safe:?}"
            );
            assert!(
                !safe.ends_with('.') && !safe.ends_with(' '),
                "{case:?}: {safe:?}"
            );
            assert!(!matches!(safe.as_str(), "." | ".."), "{case:?}: {safe:?}");
            assert!(
                !safe.to_ascii_lowercase().starts_with(SENTINEL_PREFIX),
                "{case:?}: {safe:?}"
            );
            assert!(
                mahbot_peers::peer::FolderPath::new(&safe).is_ok(),
                "{case:?} is not a valid folder component: {safe:?}"
            );
        }
        assert_eq!(safe_attachment_name(".."), "file");
    }

    #[tokio::test]
    async fn copy_into_leaves_no_partial_destination_on_failure() {
        let source = tempfile::TempDir::new().unwrap();
        let dest = tempfile::TempDir::new().unwrap();
        assert!(
            copy_into(
                &source.path().join("missing.png"),
                dest.path(),
                "missing.png"
            )
            .await
            .is_err()
        );
        assert!(!dest.path().join("missing.png").exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn attachment_dirs_are_private_even_over_an_ambient_parent() {
        use std::os::unix::fs::PermissionsExt;
        let root = tempfile::TempDir::new().unwrap();
        let peers = root.path().join("peers");
        std::fs::create_dir(&peers).expect("create the ambient parent");
        std::fs::set_permissions(&peers, std::fs::Permissions::from_mode(0o755))
            .expect("widen the parent");
        let nested = root.path().join("peers").join("nested");
        ensure_private_dir(&nested).expect("create every new component private");
        let incoming = ensure_incoming_dir(root.path()).expect("incoming dir");
        let outgoing = create_outgoing_dir(root.path(), "msg-1").expect("outgoing dir");
        for path in [peers, nested, incoming, outgoing] {
            let mode = std::fs::metadata(&path)
                .expect("metadata")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o700, "{} mode {mode:o}", path.display());
        }
    }

    async fn raw_server(
        head: &'static str,
        body: &'static [u8],
        drip: Option<Duration>,
    ) -> (String, tokio::task::JoinHandle<()>) {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind the raw server");
        let address = listener.local_addr().expect("raw server address");
        let handle = tokio::spawn(async move {
            let Ok((mut stream, _)) = listener.accept().await else {
                return;
            };
            let mut request = [0u8; 4096];
            let _ = stream.read(&mut request).await;
            if stream.write_all(head.as_bytes()).await.is_err() {
                return;
            }
            match drip {
                Some(delay) => {
                    for byte in body {
                        if stream.write_all(&[*byte]).await.is_err() {
                            return;
                        }
                        tokio::time::sleep(delay).await;
                    }
                }
                None => {
                    let _ = stream.write_all(body).await;
                }
            }
            tokio::time::sleep(Duration::from_secs(2)).await;
        });
        (format!("http://{address}/stall.bin"), handle)
    }

    const STALL_HEAD: &str = "HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n";

    #[tokio::test]
    async fn fetch_into_bounds_idle_and_whole_transfers_and_removes_partial_files() {
        let dir = tempfile::TempDir::new().unwrap();
        let (url, server) = raw_server(STALL_HEAD, b"partial", None).await;
        let error = format!(
            "{:#}",
            fetch_into_with(
                &url,
                dir.path(),
                "stall.bin",
                Duration::from_secs(5),
                Duration::from_millis(150),
            )
            .await
            .expect_err("an idle download is refused")
        );
        server.abort();
        assert!(error.contains("stopped sending the file"), "{error}");
        assert!(!dir.path().join("stall.bin").exists());

        let (url, server) = raw_server(STALL_HEAD, b"slow", Some(Duration::from_millis(40))).await;
        let error = format!(
            "{:#}",
            fetch_into_with(
                &url,
                dir.path(),
                "stall.bin",
                Duration::from_millis(120),
                Duration::from_secs(5),
            )
            .await
            .expect_err("a slow download is refused")
        );
        server.abort();
        assert!(
            error.contains("did not finish sending the file in time"),
            "{error}"
        );
        assert!(!dir.path().join("stall.bin").exists());
    }
}
