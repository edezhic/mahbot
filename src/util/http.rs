//! Shared `reqwest::Client` construction, the SSRF screen for daemon-side fetches
//! ([`validate_url`], [`DENIED_IP_NETS`]) and a redirect-screened GET ([`get_guarded`]).
//!
//! Public so an integration routes its own HTTP through here and inherits the identity headers, the
//! SSRF screen and the one client pool.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;

/// The product's outbound identity: the GitHub API answers `403` without a `User-Agent`.
pub const USER_AGENT: &str = concat!("mahbot/", env!("CARGO_PKG_VERSION"));

/// The default headers a model or media client presents on every request: [`USER_AGENT`] above.
/// They sit on the client rather than on each request, so no call site can forget them.
pub fn identity_headers() -> reqwest::header::HeaderMap {
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(
        reqwest::header::USER_AGENT,
        reqwest::header::HeaderValue::from_static(USER_AGENT),
    );
    headers
}

/// Install the aws-lc-rs crypto provider for rustls.
///
/// reqwest's `rustls-no-provider` feature leaves the process without a default `CryptoProvider`,
/// and building any client without one fails, so this must run before any client factory — tests
/// and the benchmark included. Idempotent via a `OnceLock`. Roots come from the OS trust store via
/// rustls-platform-verifier, never bundled ones.
pub fn install_crypto_provider() {
    static INSTALLED: OnceLock<()> = OnceLock::new();
    INSTALLED.get_or_init(|| {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    });
}

/// Shared client for media and provider requests: 2-minute request timeout, 10-second connect.
static MEDIA_HTTP_CLIENT: OnceLock<reqwest::Client> = OnceLock::new();

/// Image-generation client: a 10-minute request timeout, since generations routinely take 92–99 s.
static IMAGE_GEN_HTTP_CLIENT: OnceLock<reqwest::Client> = OnceLock::new();

/// A Bearer header from the configured provider key, or `None` when it is missing or empty —
/// callers must error rather than send a blank `"Bearer "` and get an opaque 401.
#[must_use]
pub fn bearer_auth_header() -> Option<String> {
    let key = crate::config::CONFIG.provider_key()?;
    if key.is_empty() {
        return None;
    }
    Some(format!("Bearer {key}"))
}

pub(crate) async fn read_error_body(response: reqwest::Response, context: &str) -> String {
    response.text().await.unwrap_or_else(|e| {
        // The error names the request URL, which may carry a credential (a Bot API path, for one).
        tracing::warn!(
            error = ?e.without_url(),
            "Failed to read {context} response body"
        );
        "failed to read response body".to_string()
    })
}

/// Wrap a non-2xx response in a [`HttpError`](super::error::HttpError), body truncated to 500
/// chars.
async fn check_response(
    response: reqwest::Response,
    error_context: &str,
) -> anyhow::Result<reqwest::Response> {
    if !response.status().is_success() {
        let mut err = super::error::HttpError::from_response(response, error_context).await;
        err.body = crate::util::truncate(&err.body, 500);
        return Err(anyhow::Error::from(err));
    }
    Ok(response)
}

/// Parse a JSON body, naming its length and a 500-character preview on failure.
pub(crate) fn parse_json_response(
    body_text: &str,
    error_context: &str,
) -> anyhow::Result<serde_json::Value> {
    serde_json::from_str(body_text).map_err(|e| {
        // The preview re-enters the caller's context: mask control tokens, as in any refusal body.
        let preview = crate::util::control_token::neutralize(body_text);
        anyhow::anyhow!(
            "{error_context} response parse error: {e}\nraw response body ({}): {:.500}",
            body_text.len(),
            preview
        )
    })
}

/// Authorization is injected, so the closure sets only method, URL and body.
async fn provider_request(
    error_context: &str,
    build_request: impl FnOnce(&reqwest::Client) -> reqwest::RequestBuilder,
) -> anyhow::Result<reqwest::Response> {
    let auth = bearer_auth_header()
        .ok_or_else(|| anyhow::anyhow!("{error_context}: provider API key is not configured"))?;
    let client = media_http_client();
    let response = build_request(client)
        .header("Authorization", &auth)
        .send()
        .await
        .map_err(|e| anyhow::anyhow!("{error_context} request failed: {e}"))?;
    check_response(response, error_context).await
}

async fn provider_json(
    response: reqwest::Response,
    error_context: &str,
) -> anyhow::Result<serde_json::Value> {
    let body_text = response
        .text()
        .await
        .map_err(|e| anyhow::anyhow!("{error_context} failed to read response body: {e}"))?;
    parse_json_response(&body_text, error_context)
}

/// POST JSON to a provider endpoint and parse the answer.
pub async fn post_json_to_provider(
    url: &str,
    body: &serde_json::Value,
    error_context: &str,
) -> anyhow::Result<serde_json::Value> {
    let response = provider_request(error_context, |client| client.post(url).json(body)).await?;
    provider_json(response, error_context).await
}

/// GET JSON from a provider endpoint and parse the answer.
pub async fn get_json_from_provider(
    url: &str,
    error_context: &str,
) -> anyhow::Result<serde_json::Value> {
    let response = provider_request(error_context, |client| client.get(url)).await?;
    provider_json(response, error_context).await
}

/// Build the public OpenRouter endpoints URL for `model_id` under `base`, percent-encoding its path
/// segments; an id without a slash routes with an empty slug, which OpenRouter 404s.
pub(crate) fn openrouter_endpoints_url(base: &str, model_id: &str) -> anyhow::Result<String> {
    let (author, slug) = model_id.split_once('/').unwrap_or((model_id, ""));
    let mut url = reqwest::Url::parse(&format!("{base}/models"))
        .map_err(|e| anyhow::anyhow!("invalid OpenRouter base URL '{base}': {e}"))?;
    url.path_segments_mut()
        .map_err(|()| anyhow::anyhow!("cannot URL-encode model id '{model_id}'"))?
        .push(author)
        .push(slug)
        .push("endpoints");
    Ok(url.to_string())
}

/// GET JSON from a public (no-auth) endpoint through the shared media client. Never attaches the
/// provider key — use for public OpenRouter catalogues only.
pub(crate) async fn get_json_public(
    url: &str,
    error_context: &str,
) -> anyhow::Result<serde_json::Value> {
    let client = media_http_client();
    let response = client
        .get(url)
        .send()
        .await
        .map_err(|e| anyhow::anyhow!("{error_context} request failed: {e}"))?;
    let response = check_response(response, error_context).await?;
    provider_json(response, error_context).await
}

/// GET raw bytes; `request_timeout` overrides the client's 2-minute cap per request.
pub async fn get_bytes_from_provider(
    url: &str,
    error_context: &str,
    request_timeout: Duration,
) -> anyhow::Result<Vec<u8>> {
    let response = provider_request(error_context, |client| {
        client.get(url).timeout(request_timeout)
    })
    .await?;

    response
        .bytes()
        .await
        .map(|b| b.to_vec())
        .map_err(|e| anyhow::anyhow!("{error_context} failed to read response body: {e}"))
}

/// The shared media client: 2-minute request timeout, 10-second connect, built on first call.
///
/// The cap is a default, not a guarantee: the video download passes the remaining job window, the
/// poll is raced against it, and the catalog cache bounds its own fetch at 10 seconds.
#[must_use]
pub fn media_http_client() -> &'static reqwest::Client {
    MEDIA_HTTP_CLIENT.get_or_init(|| build_http_client(Duration::from_mins(2)))
}

/// The client for the peer beacon document: one shared 10-second client that follows no redirect
/// itself, so [`get_guarded`] screens every hop of the redirect chain.
#[must_use]
pub(crate) fn beacon_http_client() -> &'static reqwest::Client {
    static BEACON_HTTP_CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    BEACON_HTTP_CLIENT.get_or_init(|| build_no_redirect_http_client(Duration::from_secs(10)))
}

/// The image-generation client: 10-minute request timeout, so slow generations are not cut short.
#[must_use]
pub fn image_gen_http_client() -> &'static reqwest::Client {
    IMAGE_GEN_HTTP_CLIENT.get_or_init(|| build_http_client(Duration::from_mins(10)))
}

/// Panics if `reqwest::Client::builder()` fails, typically TLS setup: a broken TLS stack breaks
/// everything, so the process should stop rather than misbehave later.
#[must_use]
pub fn build_http_client(timeout: Duration) -> reqwest::Client {
    build_http_client_with(Some(timeout), reqwest::redirect::Policy::default())
}

/// A client that treats a redirect as the response: the caller screened the one address it
/// supplied, and a server-chosen hop would escape that screen.
///
/// # Panics
///
/// Same as [`build_http_client`].
#[must_use]
pub fn build_no_redirect_http_client(timeout: Duration) -> reqwest::Client {
    build_http_client_with(Some(timeout), reqwest::redirect::Policy::none())
}

/// A client for a long-lived stream: no total request timeout, because the caller bounds each
/// logical operation and the stream stays open between them. Redirects are not followed — a hop
/// would escape the caller's screen.
///
/// # Panics
///
/// Same as [`build_http_client`].
#[must_use]
pub fn build_streaming_http_client() -> reqwest::Client {
    build_http_client_with(None, reqwest::redirect::Policy::none())
}

fn build_http_client_with(
    timeout: Option<Duration>,
    redirect: reqwest::redirect::Policy,
) -> reqwest::Client {
    install_crypto_provider();
    let mut builder = reqwest::Client::builder().connect_timeout(Duration::from_secs(10));
    if let Some(timeout) = timeout {
        builder = builder.timeout(timeout);
    }
    builder
        .redirect(redirect)
        .default_headers(identity_headers())
        .build()
        .expect("Failed to build HTTP client (rustls TLS initialization failure)")
}

/// IP networks [`validate_url`] refuses: link-local (including the 169.254.169.254 cloud-metadata
/// endpoint), the 0.0.0.0/8 source-address space, the IPv6 loopback and all IPv4-mapped IPv6.
/// IPv4 loopback and RFC1918 are deliberately NOT blocked: this is a local-first product whose
/// agents drive the owner's own browser and render pages from the same machine and LAN.
static DENIED_IP_NETS: std::sync::LazyLock<[ipnet::IpNet; 4]> = std::sync::LazyLock::new(|| {
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
    [
        ipnet::IpNet::new(IpAddr::V4(Ipv4Addr::new(169, 254, 0, 0)), 16)
            .expect("169.254.0.0/16 is a valid IPv4 net"),
        ipnet::IpNet::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 8)
            .expect("0.0.0.0/8 is a valid IPv4 net"),
        ipnet::IpNet::new(IpAddr::V6(Ipv6Addr::LOCALHOST), 128)
            .expect("::1/128 is a valid IPv6 net"),
        ipnet::IpNet::new(IpAddr::V6(Ipv6Addr::new(0, 0, 0, 0, 0, 0xffff, 0, 0)), 96)
            .expect("::ffff:0:0/96 is a valid IPv6 net"),
    ]
});

/// The hostname naming a cloud metadata service: no caller-supplied address may reach it.
const METADATA_HOST: &str = "metadata.google.internal";

fn is_denied_ip(ip: std::net::IpAddr) -> bool {
    DENIED_IP_NETS.iter().any(|net| net.contains(&ip))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Address<'a> {
    Http(&'a str),
    /// An address this product does not read — `file://`, http(s) with no host, any other scheme —
    /// refused by name, never opened as a file path.
    Unreadable(&'a str),
}

/// Recognise an address in a reader's `path`, ahead of any path handling — the test the reader and
/// its command line share. Unlike [`crate::channels::contract::is_http_url`], which only checks
/// the scheme prefix, this also requires a host.
///
/// Only http(s) with a host is readable, the scheme read case-insensitively like
/// [`crate::channels::contract::is_http_url`]. `file://` is caught by its own spelling because
/// `url` gives a file URL no host; a one-letter scheme is a Windows drive prefix, so it stays a
/// path.
pub(crate) fn address_of(target: &str) -> Option<Address<'_>> {
    let trimmed = target.trim();
    // The scheme is read off the spelling: `url` gives a `file://` URL no host, and a one-letter
    // scheme is a Windows drive prefix.
    let (scheme, _) = trimmed.split_once(':')?;
    let holds_scheme = scheme.len() > 1
        && scheme.starts_with(|c: char| c.is_ascii_alphabetic())
        && scheme
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'));
    if !holds_scheme {
        return None;
    }
    let readable = scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https");
    Some(
        if readable && url::Url::parse(trimmed).is_ok_and(|url| url.host().is_some()) {
            Address::Http(trimmed)
        } else {
            Address::Unreadable(trimmed)
        },
    )
}

/// Screen an address for a daemon-side fetch — the check shared by navigation and file delivery.
///
/// Deliberately narrow: only the metadata/link-local targets are refused (see [`DENIED_IP_NETS`]),
/// leaving IPv4 loopback and RFC1918 reachable by policy. It screens the address as written; a
/// redirect hop is a second address and must be screened again.
pub fn validate_url(url: &str) -> anyhow::Result<()> {
    validate_url_with(url, false)
}

/// The same screen with loopback allowed, for a target on this machine.
pub(crate) fn validate_loopback_url(url: &str) -> anyhow::Result<()> {
    validate_url_with(url, true)
}

fn validate_url_with(url: &str, allow_loopback: bool) -> anyhow::Result<()> {
    use url::Host;

    let url = url.trim();
    if url.is_empty() {
        anyhow::bail!("URL cannot be empty");
    }
    // `file://` bypasses the SSRF screen.
    if url.to_ascii_lowercase().starts_with("file://") {
        anyhow::bail!("file:// URLs are not allowed");
    }
    // `url` gives a `file://` URL no host; a one-letter scheme is a Windows drive prefix.
    let parsed = url::Url::parse(url)
        .map_err(|_| anyhow::anyhow!("Only http:// and https:// URLs are allowed"))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        anyhow::bail!("Only http:// and https:// URLs are allowed");
    }

    let Some(host) = parsed.host() else {
        return Ok(());
    };
    let denied = |host: url::Host<&str>| {
        anyhow::anyhow!("host {host} is a denied link-local/metadata address (SSRF guard)")
    };
    let ip = match host {
        Host::Domain(domain) => {
            if domain.eq_ignore_ascii_case(METADATA_HOST) {
                return Err(denied(host));
            }
            None
        }
        Host::Ipv4(addr) => Some(std::net::IpAddr::V4(addr)),
        Host::Ipv6(addr) => Some(std::net::IpAddr::V6(addr)),
    };
    if ip.is_some_and(|ip| is_denied_ip(ip) && !(allow_loopback && ip.is_loopback())) {
        return Err(denied(host));
    }
    Ok(())
}

/// The most hops a [`get_guarded`] fetch follows, so a redirect loop cannot hold the caller.
const MAX_GUARDED_REDIRECTS: usize = 5;

/// GET `url`, screening every hop of the redirect chain with [`validate_url`]: a hop the server
/// picks is an address the caller never saw, so it is screened on arrival. `client` must not follow
/// redirects itself or this never sees them. No timeout here — the caller bounds the whole
/// transfer, body included.
pub async fn get_guarded(client: &reqwest::Client, url: &str) -> anyhow::Result<reqwest::Response> {
    use anyhow::Context as _;

    let mut next = url.trim().to_string();
    for _ in 0..=MAX_GUARDED_REDIRECTS {
        validate_url(&next).with_context(|| format!("refusing to fetch {next}"))?;
        let response = client
            .get(&next)
            .send()
            .await
            .map_err(reqwest::Error::without_url)?;
        if !response.status().is_redirection() {
            return Ok(response);
        }
        let location = response
            .headers()
            .get(reqwest::header::LOCATION)
            .and_then(|value| value.to_str().ok())
            .context("a redirect answered with no location")?;
        next = url::Url::parse(&next)
            .ok()
            .and_then(|base| base.join(location).ok())
            .map(|target| target.to_string())
            .context("a redirect named an address that cannot be resolved")?;
    }
    anyhow::bail!("{url} redirected more than {MAX_GUARDED_REDIRECTS} times")
}

/// Build a client for large model downloads: `total_timeout` per request plus a deliberate 30 s
/// connect timeout. The 30 s diverges from [`build_http_client`]'s 10 s on purpose — model CDNs can
/// be slow to accept, and a fail-fast 10 s would abort large downloads; do not simplify it back.
/// `total_timeout` is a per-site argument: the call sites' values are load-bearing (their retry
/// loops wrap downloads in matching outer timeouts) and must not be unified.
pub fn build_download_client(total_timeout: Duration) -> anyhow::Result<reqwest::Client> {
    install_crypto_provider();
    reqwest::Client::builder()
        .timeout(total_timeout)
        .connect_timeout(Duration::from_secs(30))
        .default_headers(identity_headers())
        .build()
        .map_err(anyhow::Error::from)
}

/// Size-check policy applied to a streaming download once it completes.
pub(crate) enum DownloadSizeCheck {
    Exact,
    None,
}

/// A download whose bytes did not match the published checksum, so it was removed rather than
/// installed — typed so a caller that records the failure can say the file was rejected.
#[derive(Debug)]
pub(crate) struct ChecksumMismatch;

impl std::fmt::Display for ChecksumMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the downloaded file does not match the checksum published with the release")
    }
}

impl std::error::Error for ChecksumMismatch {}

/// A temp path beside `dest` that no other writer can be using.
///
/// Two fetchers of the same file — the daemon and a `mahbot` command-line process, say — must
/// never share one: each verifies only the bytes it streamed, so interleaved writes would install
/// a file nobody verified. The pid and a per-process sequence make the name unique, and the rename
/// publishes a whole file. A leftover from a killed process is inert until the next fetch clears it.
fn temp_sibling(dest: &Path) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let mut tmp = dest.as_os_str().to_owned();
    tmp.push(format!(
        ".part-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    PathBuf::from(tmp)
}

/// Remove the part files a killed fetcher left beside `dest`.
///
/// The model directories are the one place nothing else sweeps. Only a part file whose own process
/// is gone is taken: a fetch running in another process holds its own, and the names carry the pid.
/// The walk is bounded to `dest`'s own name — the model root is shared with other consumers.
///
/// [`download_verified`] runs this on a blocking thread: it walks a directory and probes pids.
fn sweep_abandoned_parts(dest: &Path) {
    let (Some(dir), Some(prefix)) = (
        dest.parent(),
        dest.file_name().and_then(|name| name.to_str()),
    ) else {
        return;
    };
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let pid = name
            .to_str()
            .and_then(|name| name.strip_prefix(prefix))
            .and_then(|rest| rest.strip_prefix(".part-"))
            .and_then(|rest| rest.split_once('-'))
            .and_then(|(pid, _seq)| pid.parse::<u32>().ok());
        if let Some(pid) = pid
            && pid != std::process::id()
            && !crate::util::process_alive(pid)
        {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// A temp file a download owns until it is renamed into place: dropped without
/// [`disarm`](Self::disarm), it removes whatever is at its path, so every failure path leaves
/// nothing behind.
struct TempDownload {
    path: PathBuf,
    disarmed: bool,
}

impl TempDownload {
    fn new(path: PathBuf) -> Self {
        Self {
            path,
            disarmed: false,
        }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn disarm(&mut self) {
        self.disarmed = true;
    }
}

impl Drop for TempDownload {
    fn drop(&mut self) {
        if !self.disarmed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Create this fetch's part file, or take over one a dead process left at its name.
///
/// The sequence never repeats within a process, so a file already there was left by a process whose
/// pid was later reused; truncating it keeps one download from failing on another's corpse.
/// Anything but a regular file is refused — the directory is shared, so a planted link must never
/// be followed.
async fn open_part(path: &Path) -> std::io::Result<tokio::fs::File> {
    match tokio::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .await
    {
        Ok(file) => Ok(file),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            let meta = tokio::fs::symlink_metadata(path).await?;
            if !meta.file_type().is_file() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    format!("{} is not a regular file", path.display()),
                ));
            }
            tokio::fs::OpenOptions::new()
                .write(true)
                .truncate(true)
                .open(path)
                .await
        }
        Err(e) => Err(e),
    }
}

/// Every failure path removes the temp file; success renames it atomically into place.
pub(crate) async fn download_verified(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    expected_sha256: &str,
    timeout: Option<Duration>,
    size_check: DownloadSizeCheck,
    mut progress: impl FnMut(u64, u64),
) -> anyhow::Result<()> {
    use anyhow::Context as _;
    use futures_util::StreamExt;
    use sha2::{Digest, Sha256};
    use tokio::io::AsyncWriteExt;

    let mut request = client.get(url);
    if let Some(t) = timeout {
        request = request.timeout(t);
    }
    let response = request
        .send()
        .await
        .context("Failed to send download request")?;
    if !response.status().is_success() {
        anyhow::bail!("HTTP {} from {url}", response.status());
    }

    let content_length = response.content_length();
    let total_size = content_length.unwrap_or(0);

    // "Started" signal before the first byte is streamed.
    progress(0, total_size);

    // Take what killed fetchers left before this fetch adds its own, off the runtime thread.
    let sweep_dest = dest.to_path_buf();
    let _ = tokio::task::spawn_blocking(move || sweep_abandoned_parts(&sweep_dest)).await;

    let mut temp = TempDownload::new(temp_sibling(dest));
    let mut file = open_part(temp.path())
        .await
        .context("Failed to create temp file")?;

    let mut hasher = (!expected_sha256.is_empty()).then_some(Sha256::new());
    let mut downloaded: u64 = 0;
    let mut stream = response.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.context("Download stream error")?;
        let len = chunk.len() as u64;
        downloaded += len;
        if let Some(h) = &mut hasher {
            h.update(&chunk);
        }
        file.write_all(&chunk)
            .await
            .context("Failed to write download chunk")?;
        progress(downloaded, total_size);
    }

    file.flush().await?;
    file.sync_all().await?;
    drop(file);

    match size_check {
        DownloadSizeCheck::Exact => {
            if let Some(expected) = content_length
                && downloaded != expected
            {
                anyhow::bail!(
                    "Download size mismatch: expected {expected} bytes, got {downloaded} bytes"
                );
            }
        }
        DownloadSizeCheck::None => {}
    }

    if let Some(h) = hasher {
        let actual_hash = crate::util::hex_string(&h.finalize());
        if actual_hash != expected_sha256 {
            return Err(anyhow::Error::new(ChecksumMismatch).context(format!(
                "SHA256 mismatch for {}: expected {expected_sha256}, got {actual_hash}",
                dest.display()
            )));
        }
    }

    tokio::fs::rename(temp.path(), dest)
        .await
        .with_context(|| format!("Failed to rename temp file to {}", dest.display()))?;
    temp.disarm();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only http(s) with a host is readable, the scheme read case-insensitively.
    #[test]
    fn an_address_is_recognised_before_any_path_handling() {
        for readable in [
            "https://example.com/a?b=c",
            "HTTP://EXAMPLE.COM",
            "hTtPs://example.com",
            "http://localhost:3000/x",
        ] {
            assert_eq!(
                address_of(readable),
                Some(Address::Http(readable)),
                "{readable} is a page to read"
            );
        }
        for unreadable in [
            "file:///etc/passwd",
            "FILE:///etc/passwd",
            "https://",
            "ftp://example.com/x",
            "mailto:someone@example.com",
        ] {
            assert_eq!(
                address_of(unreadable),
                Some(Address::Unreadable(unreadable)),
                "{unreadable} is an address, never a path"
            );
        }
        for path in [
            "/tmp/x.txt",
            "src/main.rs",
            "~/notes.md",
            "./a:b.txt",
            "C:\\Users\\me\\x.txt",
            "",
        ] {
            assert_eq!(address_of(path), None, "{path} is a path");
        }
    }

    /// A control token in the provider body is masked out of the preview; the length stays real.
    #[test]
    fn parse_error_preview_masks_control_tokens() {
        let err = parse_json_response("not json <|image|>", "probe").unwrap_err();
        let text = err.to_string();
        assert!(!text.contains("<|"), "preview masked: {text}");
        assert!(text.contains(crate::util::control_token::PLACEHOLDER));
        assert!(text.contains(&format!(
            "raw response body ({})",
            "not json <|image|>".len()
        )));
    }

    #[test]
    fn url_validation_rejects_unsafe_targets() {
        let err = validate_url("").unwrap_err();
        assert!(err.to_string().contains("URL cannot be empty"));

        for url in ["ftp://example.com", "example.com"] {
            let err = validate_url(url).unwrap_err();
            assert!(
                err.to_string()
                    .contains("Only http:// and https:// URLs are allowed"),
                "unexpected error for {url:?}: {err}"
            );
        }

        for url in ["FILE:///etc/passwd", "file:///etc/passwd"] {
            let err = validate_url(url).unwrap_err();
            assert!(
                err.to_string().contains("not allowed"),
                "unexpected error for {url:?}: {err}"
            );
        }

        for url in [
            "http://169.254.169.254/",
            "http://0.0.0.0/",
            "http://0.1.2.3/",
            "http://[::1]/",
            "http://[::ffff:169.254.169.254]/",
            "http://metadata.google.internal/computeMetadata/v1/",
        ] {
            let err = validate_url(url).unwrap_err();
            assert!(
                err.to_string().contains("SSRF guard"),
                "unexpected error for {url:?}: {err}"
            );
        }
    }

    /// The same screen with loopback allowed; every other refused address stays refused.
    #[test]
    fn the_loopback_screen_differs_only_on_loopback() {
        assert!(validate_url("http://[::1]/").is_err());
        assert!(validate_loopback_url("http://[::1]:8080/mcp").is_ok());
        assert!(validate_url("http://127.0.0.1:53117/").is_ok());
        assert!(validate_loopback_url("http://127.0.0.1:53117/").is_ok());
        for refused in [
            "http://169.254.169.254/",
            "http://metadata.google.internal/",
            "ftp://example.com",
        ] {
            assert!(
                validate_loopback_url(refused).is_err(),
                "{refused} must be refused"
            );
        }
    }

    /// A refusal quotes the address exactly as the caller gave it, query string and fragment
    /// included.
    #[tokio::test]
    async fn a_guarded_refusal_quotes_the_address_as_given() {
        let client = build_no_redirect_http_client(Duration::from_secs(1));
        let url = "http://169.254.169.254/latest/meta-data?sig=abc123&exp=99#part";
        let err = get_guarded(&client, url).await.unwrap_err();
        assert!(err.to_string().contains(url), "{err:#}");
    }

    /// A non-2xx answer becomes the typed [`crate::util::error::HttpError`].
    #[tokio::test]
    async fn check_response_maps_the_status_to_an_error_or_success() {
        let http_resp = http::Response::builder()
            .status(402)
            .body("Insufficient credits: please top up your account".to_string())
            .unwrap();
        let result = check_response(
            reqwest::Response::from(http_resp),
            "Video generation submission",
        )
        .await;
        assert!(result.is_err(), "expected error for 402 status");
        assert_eq!(
            result
                .unwrap_err()
                .downcast_ref::<crate::util::error::HttpError>()
                .map(|e| e.status),
            Some(402),
        );

        let http_resp = http::Response::builder()
            .status(200)
            .body(r#"{"ok": true}"#.to_string())
            .unwrap();
        assert!(
            check_response(reqwest::Response::from(http_resp), "test")
                .await
                .is_ok(),
            "expected success for 200 status"
        );
    }

    /// A leftover part file of this very pid — the pid-reuse case — is truncated rather than
    /// failing the fetch.
    #[tokio::test]
    async fn a_part_file_left_by_a_reused_pid_is_taken_over() {
        use tokio::io::AsyncWriteExt as _;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf.part-1-0");
        std::fs::write(&path, b"stale bytes").unwrap();
        let mut file = open_part(&path)
            .await
            .expect("a leftover regular file is taken");
        file.write_all(b"new").await.unwrap();
        // A tokio file buffers its writes: without the flush the bytes may never reach the disk.
        file.flush().await.unwrap();
        drop(file);
        assert_eq!(std::fs::read(&path).unwrap(), b"new");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_part_file_that_is_a_link_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("somebody-elses");
        std::fs::write(&target, b"keep").unwrap();
        let path = dir.path().join("model.gguf.part-1-0");
        std::os::unix::fs::symlink(&target, &path).unwrap();
        assert!(open_part(&path).await.is_err(), "a link is not a part file");
        assert_eq!(std::fs::read(&target).unwrap(), b"keep");
    }
}
