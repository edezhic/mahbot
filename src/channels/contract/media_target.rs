//! Shared vocabulary for `[KIND:…]` media-marker targets: what a target names
//! (`resolve_marker_target` — an http(s) address, an inline payload, a bare word of prose, or a
//! local path whose relative targets resolve against the message's workspace), the directory
//! repair of a typo ([`repaired_local_target`]), the remote kind rules ([`remote_marker`]), the
//! refusal wording and the image decoding helpers. Which file a local target may name — the admin
//! vs guest rule, the live-database carve-out, code-region exclusion and the file-kind check —
//! belongs to the product's shared marker rule, the one place every surface resolves markers
//! through; nothing here names it.
//!
//! A "real image" for inbound enrichment is decided by [`classify_media_image_target`] — an
//! address by well-formedness, a local file by a real raster decode, memoized per canonical path
//! and mtime, since a magic sniff would accept a corrupt file. The desktop render path and the
//! provider's request scanner deliberately do not use it: a decode must not run on the render
//! thread or during serialization. A `data:...` URI is not classified here: it is an inline
//! payload behind [`is_native_data_uri`].

use super::{INBOUND_IMAGE_MAX_INPUT_BYTES, MediaMarkerKind, UnwrapPoison};
use base64::{
    Engine as _,
    engine::general_purpose::{STANDARD, URL_SAFE, URL_SAFE_NO_PAD},
};
use std::borrow::Cow;
use std::collections::HashMap;
use std::ffi::OsString;
use std::io::Cursor;
use std::path::{Component, Path, PathBuf};
use std::sync::{LazyLock, Mutex};

/// A classified `[IMAGE:…]` marker target: what consumers match on. The value itself (canonical
/// path / URL / URI) is re-read from the marker text by the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MediaTarget {
    /// An absolute path to an existing regular file that decodes as a genuine PNG/JPEG/WebP
    /// raster — a corrupt-but-magic-valid file is not accepted.
    LocalImage,
    /// A well-formed http(s) URL for an image reference.
    RemoteUrl,
    /// Anything else — not deliverable as an image reference. A `data:…` URI is not classified
    /// here: it is an inline payload validated by [`is_native_data_uri`].
    Invalid,
}

/// Encoded-payload ceiling for any `data:...;base64,...` URI; over-cap payloads are refused from
/// length alone, never decoded.
pub const MAX_DATA_URI_ENCODED_BYTES: usize = 20 * 1024 * 1024;

/// Shared raster-decode allocation budget: a header bomb is refused, a legitimate tall screenshot
/// still decodes.
pub const RASTER_DECODE_MAX_ALLOC_BYTES: u64 = 256 * 1024 * 1024;

/// Longest side (px) the shared decode accepts, refusing a dimension bomb from the header.
pub const RASTER_DECODE_MAX_DIMENSION_PX: u32 = 16384;

/// The shared [`image::Limits`], used by the provider's data-URI gate, the classifier's local
/// decode and the GUI render decode.
#[must_use]
pub fn raster_decode_limits() -> image::Limits {
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(RASTER_DECODE_MAX_ALLOC_BYTES);
    limits.max_image_width = Some(RASTER_DECODE_MAX_DIMENSION_PX);
    limits.max_image_height = Some(RASTER_DECODE_MAX_DIMENSION_PX);
    limits
}

#[must_use]
pub fn classify_media_image_target(target: &str) -> MediaTarget {
    let trimmed = target.trim();
    if is_valid_remote_url(trimmed) {
        MediaTarget::RemoteUrl
    } else if is_decodable_local_raster(trimmed) {
        MediaTarget::LocalImage
    } else {
        MediaTarget::Invalid
    }
}

/// Where a `[KIND:…]` marker target points after workspace-relative resolution.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum MarkerTarget {
    /// A bare word naming no file — `[IMAGE:path]`, the form prose uses to explain the syntax. Kept
    /// as written.
    NotAReference,
    /// An inline `data:` payload, or the placeholder left where one was stripped.
    Inline,
    Remote,
    /// A local path: an absolute target as written, a relative one joined to the workspace root
    /// that has it (the first root when none does).
    Local(PathBuf),
}

#[must_use]
pub fn resolve_marker_target(target: &str, roots: &[PathBuf]) -> MarkerTarget {
    let target = target.trim();
    if is_inline_payload(target) {
        return MarkerTarget::Inline;
    }
    if super::is_http_url(target) {
        return MarkerTarget::Remote;
    }
    let raw = Path::new(target);
    if raw.is_absolute() {
        return MarkerTarget::Local(raw.to_path_buf());
    }
    if let Some(joined) = roots
        .iter()
        .map(|root| root.join(raw))
        .find(|candidate| candidate.exists())
    {
        return MarkerTarget::Local(joined);
    }
    if !names_a_reference(target) {
        return MarkerTarget::NotAReference;
    }
    MarkerTarget::Local(
        roots
            .first()
            .map_or_else(|| raw.to_path_buf(), |root| root.join(raw)),
    )
}

/// How far ahead of the next candidate the nearest directory must be: a second one an edit behind
/// is a crowded field, not a clear intent.
const REPAIR_MARGIN: usize = 2;

/// The existing file a local target names when exactly one directory component is a misspelled
/// name: the first component that does not exist is compared with the directories beside it, and
/// the single clearly-nearest one is substituted when the rest of the path exists under it. `None`
/// when the path exists as written, when the missing component is the file's own name — a wrong
/// name is a wrong file, never a repair — or when the field is not clear.
#[must_use]
pub fn repaired_local_target(path: &Path) -> Option<PathBuf> {
    // A trailing separator names a directory; repairing it would change the marker's meaning.
    if !path.is_absolute() || path.to_string_lossy().ends_with(['/', '\\']) || !is_missing(path) {
        return None;
    }
    let components: Vec<Component<'_>> = path.components().collect();
    let mut prefix = PathBuf::new();
    let missing = components.iter().position(|component| {
        prefix.push(component);
        is_missing(&prefix)
    })?;
    // A drive, a root, `.` or `..` is not a name a sender mistyped; and a `..` in what follows
    // names a directory the substitution did not produce.
    if !matches!(components[missing], Component::Normal(_))
        || missing + 1 == components.len()
        || components[missing + 1..].contains(&Component::ParentDir)
    {
        return None;
    }
    let name = components[missing].as_os_str().to_str()?;
    let directory: PathBuf = components[..missing].iter().collect();
    let candidate = unique_near_directory(&directory, name)?;
    let repaired = directory
        .join(candidate)
        .join(components[missing + 1..].iter().collect::<PathBuf>());
    std::fs::metadata(&repaired).is_ok().then_some(repaired)
}

/// True when nothing at `path` exists at all. The entry itself is asked (`lstat`), so a symlink
/// whose target is gone exists, and a failed `stat` of any other kind is not a missing file either.
fn is_missing(path: &Path) -> bool {
    matches!(
        std::fs::symlink_metadata(path),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound
    )
}

/// The one directory in `directory` that `name` is a clear misspelling of, judged caselessly by
/// [`edit_distance_within`]: the nearest within half the name's length, the next at least
/// [`REPAIR_MARGIN`] edits behind.
fn unique_near_directory(directory: &Path, name: &str) -> Option<OsString> {
    let written: Vec<char> = super::caseless_name_key(name).chars().collect();
    let limit = (written.len() / 2).max(1);
    let mut best: Option<(usize, OsString)> = None;
    let mut runner_up = usize::MAX;
    for entry in std::fs::read_dir(directory).ok()?.flatten() {
        // Only a directory can stand where the mistyped component stood, and the entry is followed
        // (`stat`) the way the repaired path will be.
        if !std::fs::metadata(entry.path()).is_ok_and(|meta| meta.is_dir()) {
            continue;
        }
        let candidate = entry.file_name();
        let Some(text) = candidate.to_str() else {
            continue;
        };
        let lowered: Vec<char> = super::caseless_name_key(text).chars().collect();
        let Some(distance) = edit_distance_within(&written, &lowered, limit) else {
            continue;
        };
        match &best {
            Some((best_distance, _)) if *best_distance <= distance => {
                runner_up = runner_up.min(distance);
            }
            _ => {
                if let Some((best_distance, _)) = best.replace((distance, candidate)) {
                    runner_up = runner_up.min(best_distance);
                }
            }
        }
    }
    let (distance, candidate) = best?;
    (runner_up >= distance + REPAIR_MARGIN).then_some(candidate)
}

/// The Levenshtein distance between `a` and `b` when it is at most `limit`. A row past the limit
/// cannot come back under it, so a long name costs a band rather than a full matrix.
fn edit_distance_within(a: &[char], b: &[char], limit: usize) -> Option<usize> {
    if a.len().abs_diff(b.len()) > limit {
        return None;
    }
    let mut previous: Vec<usize> = (0..=b.len()).collect();
    let mut current = vec![0_usize; b.len() + 1];
    for (row, from) in a.iter().enumerate() {
        current[0] = row + 1;
        let mut row_best = current[0];
        for (column, to) in b.iter().enumerate() {
            current[column + 1] = (previous[column + 1] + 1)
                .min(current[column] + 1)
                .min(previous[column] + usize::from(from != to));
            row_best = row_best.min(current[column + 1]);
        }
        if row_best > limit {
            return None;
        }
        std::mem::swap(&mut previous, &mut current);
    }
    (previous[b.len()] <= limit).then_some(previous[b.len()])
}

/// True for an inline payload: the lowercase `data:` scheme, or the placeholder left where one was
/// stripped.
#[must_use]
pub fn is_inline_payload(target: &str) -> bool {
    target.starts_with("data:") || target.starts_with(super::DATA_URI_OMITTED_PREFIX)
}

/// True when a target names something: it has a path separator, or its last segment carries an
/// extension (`photo.png`). Only `[IMAGE:path]`-shaped prose does not.
fn names_a_reference(target: &str) -> bool {
    target.contains('/')
        || target.contains('\\')
        || target
            .rsplit_once('.')
            .is_some_and(|(stem, extension)| !stem.is_empty() && !extension.is_empty())
}

pub enum RemoteMarker {
    Deliverable,
    Refused(&'static str),
}

/// Judge an http(s) address for `kind`: a `[FILE:…]` address is never a local file, and a media
/// address must be well-formed for every media kind alike.
#[must_use]
pub fn remote_marker(kind: MediaMarkerKind, target: &str) -> RemoteMarker {
    match kind {
        MediaMarkerKind::File => RemoteMarker::Refused(FILE_URL_REASON),
        MediaMarkerKind::Image
        | MediaMarkerKind::Audio
        | MediaMarkerKind::Video
        | MediaMarkerKind::Voice => {
            if is_valid_remote_url(target) {
                RemoteMarker::Deliverable
            } else {
                RemoteMarker::Refused(INVALID_ADDRESS_REASON)
            }
        }
    }
}

pub const INLINE_PAYLOAD_REASON: &str = "it carries an inline payload, not a file.";
pub const INVALID_ADDRESS_REASON: &str = "it is not a valid address.";
pub const FILE_URL_REASON: &str = "an address is not a local file.";

/// The name a refusal quotes: the target's last path component, bounded so a malformed marker
/// cannot dump an arbitrary blob into the chat.
#[must_use]
pub fn marker_name(target: &str) -> String {
    super::truncate(
        super::file_name_or_path(without_credentials(target).as_ref()),
        60,
    )
}

/// The target as a durable record may keep it: a local path as written, without an address's query,
/// fragment and userinfo. `None` for an inline payload, which names no path.
#[must_use]
pub fn recordable_target(target: &str) -> Option<Cow<'_, str>> {
    let target = target.trim();
    // An inline payload names no path, and `data:` is read only in lowercase, so a
    // `DATA:`-cased payload is guarded here too.
    if target.to_ascii_lowercase().starts_with("data:") || is_inline_payload(target) {
        return None;
    }
    Some(without_credentials(target))
}

/// `target` without what can carry credentials but names nothing: an address's query, fragment and
/// userinfo. Only an address has them — a local path keeps its own `#` and `?`.
fn without_credentials(target: &str) -> Cow<'_, str> {
    let (prefix, rest) = if let Some((scheme, rest)) = target.split_once("://") {
        (&target[..scheme.len() + 3], rest)
    } else if let Some(rest) = target.strip_prefix("//") {
        ("//", rest)
    } else {
        return Cow::Borrowed(target);
    };
    let without_value = rest.split(['?', '#']).next().unwrap_or(rest);
    let (authority, path) = without_value.split_once('/').unwrap_or((without_value, ""));
    let host = authority
        .rsplit_once('@')
        .map_or(authority, |(_, host)| host);
    Cow::Owned(format!("{prefix}{host}/{path}"))
}

#[must_use]
pub fn marker_refusal(name: &str, reason: &str) -> String {
    format!("Could not send \"{name}\": {reason}")
}

#[must_use]
pub fn marker_refusal_for(target: &str, reason: &str) -> String {
    marker_refusal(&marker_name(target), reason)
}

/// True when `target` is a well-formed http(s) URL for an image reference: an http(s) scheme in
/// any ASCII casing, no whitespace, a non-empty authority, no userinfo, a valid port. Deliberately
/// STRICTER than the config endpoint check.
#[must_use]
pub fn is_valid_remote_url(target: &str) -> bool {
    let Some(rest) = super::strip_http_scheme(target) else {
        return false;
    };
    if rest.chars().any(char::is_whitespace) {
        return false;
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.starts_with(':') || authority.contains('@') {
        return false;
    }
    let Some((host, port)) = split_authority_host_port(authority) else {
        return false;
    };
    if !port.is_empty()
        && (!port.bytes().all(|b| b.is_ascii_digit()) || !port.parse::<u16>().is_ok_and(|x| x > 0))
    {
        return false;
    }
    // A bracketed host is `[...]` with a non-empty inner and one bracket pair; a bare one holds no
    // `:` and no `[`.
    if host.starts_with('[') {
        host.ends_with(']')
            && host.len() > 2
            && host.matches('[').count() == 1
            && host.matches(']').count() == 1
    } else {
        !host.is_empty() && !host.contains(':') && !host.contains('[')
    }
}

/// Split an authority into `(host, port)`; an absent port is `""`. A bracketed IPv6 host may
/// contain `:`, so its port is the `:` right after `]`.
fn split_authority_host_port(authority: &str) -> Option<(&str, &str)> {
    if let Some(close) = authority.find(']') {
        if !authority.starts_with('[') {
            return None;
        }
        let after = &authority[close + 1..];
        if after.is_empty() {
            return Some((&authority[..=close], ""));
        }
        let port = after.strip_prefix(':')?;
        if port.is_empty() {
            return None; // trailing `]:`
        }
        Some((&authority[..=close], port))
    } else {
        match authority.rsplit_once(':') {
            Some((host, port)) if !port.is_empty() => Some((host, port)),
            Some(_) => None, // trailing `:` with no port
            None => Some((authority, "")),
        }
    }
}

/// The base64 payload of a `data:...;base64,...` URI — everything after the LAST `;base64,` token
/// (RFC 2397 allows mediatype parameters before it). `None` when it is not such a URI, or when the
/// payload exceeds [`MAX_DATA_URI_ENCODED_BYTES`] (refused from length alone).
#[must_use]
pub fn data_uri_base64_payload(uri: &str) -> Option<&str> {
    let rest = uri.strip_prefix("data:")?;
    let payload_start = rest.rfind(";base64,")? + ";base64,".len();
    let payload = &rest[payload_start..];
    (payload.len() <= MAX_DATA_URI_ENCODED_BYTES).then_some(payload)
}

/// The declared raster subtype of a `data:image/<subtype>;base64,...` URI, or `None` for a
/// non-native or malformed one.
fn declared_data_uri_format(target: &str) -> Option<image::ImageFormat> {
    let rest = target.strip_prefix("data:image/")?;
    let subtype = rest.split(';').next().unwrap_or("").trim();
    let declared = image::ImageFormat::from_extension(subtype)?;
    super::image_format_native_label(declared)
        .is_some()
        .then_some(declared)
}

/// Parse a `data:image/<native-subtype>;base64,...` URI into its format and decoded bytes,
/// verifying the declared subtype matches the actual raster. `None` for a non-native subtype, an
/// over-cap payload, invalid base64, or a mismatch.
fn parse_native_data_uri(uri: &str) -> Option<(image::ImageFormat, Vec<u8>)> {
    let declared = declared_data_uri_format(uri)?;
    let payload = data_uri_base64_payload(uri)?;
    let bytes = decode_base64_payload(payload)?;
    if image::guess_format(&bytes).ok()? != declared {
        return None;
    }
    Some((declared, bytes))
}

/// Decode such a URI into a renderable raster, verifying the declared subtype matches the bytes.
/// `None` also on a decode failure under `limits`.
#[must_use]
pub fn decode_native_data_uri(uri: &str, limits: image::Limits) -> Option<(u32, u32, Vec<u8>)> {
    let (_, bytes) = parse_native_data_uri(uri)?;
    decode_raster_bytes(&bytes, limits)
}

#[must_use]
pub fn is_native_data_uri(target: &str) -> bool {
    parse_native_data_uri(target)
        .is_some_and(|(_, bytes)| decode_raster(&bytes, raster_decode_limits()).is_some())
}

/// Decode standard or URL-safe base64, stripping ASCII whitespace. Rejects an undecodable truncated
/// pad.
#[must_use]
fn decode_base64_payload(s: &str) -> Option<Vec<u8>> {
    let compact: Cow<'_, [u8]> = if s.as_bytes().iter().any(u8::is_ascii_whitespace) {
        Cow::Owned(
            s.bytes()
                .filter(|b| !b.is_ascii_whitespace())
                .collect::<Vec<u8>>(),
        )
    } else {
        Cow::Borrowed(s.as_bytes())
    };
    if compact.is_empty() {
        return None;
    }
    STANDARD
        .decode(compact.as_ref())
        .ok()
        .or_else(|| URL_SAFE.decode(compact.as_ref()).ok())
        .or_else(|| URL_SAFE_NO_PAD.decode(compact.as_ref()).ok())
}

/// Decode `bytes` as a native raster (PNG/JPEG/WebP) under `limits`: the single shared decode path.
/// The failure is kept for a caller that reports it.
pub fn decode_raster_image(
    bytes: &[u8],
    limits: image::Limits,
) -> anyhow::Result<image::DynamicImage> {
    let format = image::guess_format(bytes)
        .map_err(|e| anyhow::anyhow!("not a recognisable image format ({e})"))?;
    if super::image_format_native_label(format).is_none() {
        anyhow::bail!(
            "{} is not one of the formats this tool decodes (PNG, JPEG, WEBP)",
            format
                .extensions_str()
                .first()
                .copied()
                .unwrap_or("unknown")
        );
    }
    let mut reader = image::ImageReader::with_format(Cursor::new(bytes), format);
    reader.limits(limits);
    Ok(reader.decode()?)
}

fn decode_raster(bytes: &[u8], limits: image::Limits) -> Option<image::DynamicImage> {
    decode_raster_image(bytes, limits).ok()
}

#[must_use]
pub fn decode_raster_bytes(bytes: &[u8], limits: image::Limits) -> Option<(u32, u32, Vec<u8>)> {
    let img = decode_raster(bytes, limits)?;
    let rgba = img.to_rgba8();
    Some((rgba.width(), rgba.height(), rgba.into_raw()))
}

/// Process-lifetime memo of local-raster decode results, keyed by (canonical path, mtime). Bounded
/// — once past [`LOCAL_RASTER_CACHE_MAX_ENTRIES`] it is cleared outright.
static LOCAL_RASTER_DECODE_CACHE: LazyLock<Mutex<HashMap<(PathBuf, std::time::SystemTime), bool>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

const LOCAL_RASTER_CACHE_MAX_ENTRIES: usize = 4096;

/// True when `target` is an absolute path to an existing regular file that decodes as a genuine
/// PNG/JPEG/WebP raster. A real decode, not a magic sniff, which would accept a corrupt file.
#[must_use]
fn is_decodable_local_raster(target: &str) -> bool {
    let path = Path::new(target);
    if !path.is_absolute() {
        return false;
    }
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() || meta.len() > INBOUND_IMAGE_MAX_INPUT_BYTES {
        return false;
    }
    let Ok(mtime) = meta.modified() else {
        return false;
    };
    // Canonicalize so one file reached through different spellings (the /tmp → /private/tmp
    // symlink) shares a cache slot.
    let canonical = super::canonical_or_self(path);
    let key = (canonical.clone(), mtime);
    {
        let cache = LOCAL_RASTER_DECODE_CACHE.lock().unwrap_poison();
        if let Some(&result) = cache.get(&key) {
            return result;
        }
    }
    let result = is_decodable_raster_file(&canonical);
    let mut cache = LOCAL_RASTER_DECODE_CACHE.lock().unwrap_poison();
    if cache.len() >= LOCAL_RASTER_CACHE_MAX_ENTRIES {
        cache.clear();
    }
    cache.insert(key, result);
    result
}

/// True when `path` reads as a native PNG/JPEG/WebP raster that decodes under the shared budget.
/// Reusing [`decode_raster`] keeps the restriction and budget identical to the data-URI gate.
#[must_use]
fn is_decodable_raster_file(path: &Path) -> bool {
    std::fs::read(path).is_ok_and(|bytes| decode_raster(&bytes, raster_decode_limits()).is_some())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refusal_names_hide_credentials() {
        // A refusal quotes a bounded name, never the target's payload: a query, fragment or
        // userinfo can all carry a secret.
        assert_eq!(
            marker_name("https://cdn.example.com/a/poster.png?token=s3cret"),
            "poster.png"
        );
        assert_eq!(
            marker_name("https://user:pass@cdn.example.com/poster.png"),
            "poster.png"
        );
        assert_eq!(
            marker_name("https://user:pass@cdn.example.com#s3cret"),
            "cdn.example.com"
        );
        assert_eq!(marker_name("generated/some-poster.png"), "some-poster.png");
        assert_eq!(marker_name("generated/poster#2.png"), "poster#2.png");

        assert_eq!(
            recordable_target("/tmp/a.png").as_deref(),
            Some("/tmp/a.png")
        );
        assert_eq!(
            recordable_target("HTTPS://user:pass@cdn.example.com/a.png?token=s3cret").as_deref(),
            Some("HTTPS://cdn.example.com/a.png")
        );
        assert_eq!(
            recordable_target("//user:pass@cdn.example.com/a.png?token=s3cret").as_deref(),
            Some("//cdn.example.com/a.png")
        );
        assert_eq!(recordable_target("data:image/png;base64,AAAA"), None);
        assert_eq!(recordable_target("DATA:image/png;base64,AAAA"), None);
    }

    #[test]
    fn http_scheme_is_case_insensitive_while_data_payloads_are_not() {
        assert_eq!(
            resolve_marker_target("HTTPS://example.com/a.png", &[]),
            MarkerTarget::Remote
        );
        assert_eq!(
            resolve_marker_target("Http://example.com/a.png", &[]),
            MarkerTarget::Remote
        );
        assert_eq!(
            classify_media_image_target("HTTPS://example.com/a.png"),
            MediaTarget::RemoteUrl
        );
        assert_eq!(
            classify_media_image_target("HTTPS://example.com:bad/a.png"),
            MediaTarget::Invalid
        );
        assert!(matches!(
            remote_marker(MediaMarkerKind::Image, "HTTPS://example.com/a.png"),
            RemoteMarker::Deliverable
        ));
        assert!(matches!(
            remote_marker(MediaMarkerKind::Image, "HTTPS://example.com:bad/a.png"),
            RemoteMarker::Refused(reason) if reason == INVALID_ADDRESS_REASON
        ));
        assert!(matches!(
            remote_marker(MediaMarkerKind::File, "HTTPS://example.com/a.png"),
            RemoteMarker::Refused(reason) if reason == FILE_URL_REASON
        ));

        // `data:` inline payloads stay lowercase-only, as written.
        assert_eq!(
            resolve_marker_target("data:image/png;base64,AAAA", &[]),
            MarkerTarget::Inline
        );
        assert!(!is_inline_payload("DATA:image/png;base64,AAAA"));
        assert_eq!(
            resolve_marker_target("DATA:image/png;base64,AAAA", &[]),
            MarkerTarget::Local(PathBuf::from("DATA:image/png;base64,AAAA"))
        );
    }

    #[test]
    fn workspace_files_decide_bare_word_references() {
        // Existence decides whether a bare word is a reference: `[FILE:Makefile]` names the
        // workspace's file, so it must not fall back to prose because its name has no extension.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("Makefile"), b"all:").unwrap();
        std::fs::write(dir.path().join("poster.thumbnail"), b"x").unwrap();
        let roots = [dir.path().to_path_buf()];
        for name in ["Makefile", "poster.thumbnail"] {
            assert_eq!(
                resolve_marker_target(name, &roots),
                MarkerTarget::Local(dir.path().join(name)),
                "{name} is a file the workspace has"
            );
        }
        // Nothing by that name anywhere: a bare word stays prose, a path-shaped target still names
        // a (missing) file.
        assert_eq!(
            resolve_marker_target("path", &roots),
            MarkerTarget::NotAReference
        );
        assert_eq!(
            resolve_marker_target("plot.png", &roots),
            MarkerTarget::Local(dir.path().join("plot.png"))
        );
    }
}
