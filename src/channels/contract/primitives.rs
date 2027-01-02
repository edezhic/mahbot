//! The pure text, name, path and lock primitives a transport and the product both need.

use super::{MEDIA_MARKER_RE, MediaMarkerKind, parse_media_marker};
use std::path::{Path, PathBuf};

/// Extension trait to unwrap poisoned lock results, replacing the long form with
/// `.unwrap_poison()` — a poisoned lock is not a crash.
pub trait UnwrapPoison {
    type Inner;
    /// Recover the inner value even if the lock is poisoned.
    #[must_use]
    fn unwrap_poison(self) -> Self::Inner;
}

impl<T> UnwrapPoison for Result<T, std::sync::PoisonError<T>> {
    type Inner = T;
    fn unwrap_poison(self) -> T {
        self.unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// The desktop display layer matches this prefix alone; the count after it is display-only.
pub const DATA_URI_OMITTED_PREFIX: &str = "<data-uri omitted";

/// Truncate to at most `max_bytes` bytes, never splitting a character.
#[must_use]
pub fn truncate_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        s
    } else {
        &s[..s.floor_char_boundary(max_bytes)]
    }
}

#[must_use]
pub fn none_if_empty(s: &str) -> Option<String> {
    (!s.is_empty()).then(|| s.to_string())
}

/// The mandatory breaks of UAX #14; escaping untrusted rendered text must cover every one.
#[must_use]
pub fn is_line_break(character: char) -> bool {
    matches!(
        character,
        '\n' | '\r' | '\u{0B}' | '\u{0C}' | '\u{85}' | '\u{2028}' | '\u{2029}'
    )
}

/// Every control char, line break, path separator, marker `[`/`]` and frame `<`/`>` become `_`.
#[must_use]
pub fn neutralized_name(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_control() || is_line_break(c) || matches!(c, '/' | '\\' | '[' | ']' | '<' | '>')
            {
                '_'
            } else {
                c
            }
        })
        .collect()
}

/// `"report.pdf"` → `"report"`; a leading dot is not an extension, so `".env"` stays whole.
#[must_use]
pub fn name_stem(name: &str) -> &str {
    match name.rsplit_once('.') {
        Some((stem, _)) if !stem.is_empty() => stem,
        _ => name,
    }
}

/// Characters that break or reorder a line beyond what [`neutralized_name`] maps, as the peer
/// library's own folder rules refuse them.
fn reorders_a_line(character: char) -> bool {
    matches!(
        character,
        '\u{061c}' | '\u{200e}' | '\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}'
    )
}

/// Make `name` safe as one attachment path component within `max_bytes` bytes: marker, frame,
/// path, line-breaking, reordering and filesystem-reserved characters become `_`, trailing dots
/// and spaces are dropped, a leading dot gets a `_` prefix, and an over-long name keeps as much of
/// its extension as fits.
#[must_use]
pub fn safe_file_name(name: &str, max_bytes: usize) -> String {
    let neutralized = neutralized_name(name);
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
    if safe.starts_with('.') {
        safe.insert(0, '_');
    }
    if safe.len() > max_bytes {
        let stem = name_stem(&safe);
        let extension = &safe[stem.len()..];
        let truncated = truncate_bytes(stem, max_bytes.saturating_sub(extension.len()));
        safe = if truncated.is_empty() {
            truncate_bytes(&safe, max_bytes).to_string()
        } else {
            format!("{truncated}{extension}")
        };
        safe = safe.trim_end_matches(['.', ' ']).to_string();
        if safe.is_empty() {
            safe = "file".to_string();
        }
    }
    safe
}

/// `.ts` and `.mts` are deliberately absent: they are source files here, and a read must not pay a
/// probe. Each extension's MIME type lives beside it so a declared type and a container agree.
const VIDEO_TYPES: &[(&str, &str)] = &[
    ("mp4", "video/mp4"),
    ("m4v", "video/x-m4v"),
    ("mov", "video/quicktime"),
    ("mkv", "video/x-matroska"),
    ("avi", "video/x-msvideo"),
    ("webm", "video/webm"),
    ("flv", "video/x-flv"),
    ("wmv", "video/x-ms-wmv"),
    ("mpg", "video/mpeg"),
    ("mpeg", "video/mpeg"),
    ("ogv", "video/ogg"),
    ("3gp", "video/3gpp"),
    ("3g2", "video/3gpp2"),
    ("vob", "video/dvd"),
    ("rm", "application/vnd.rn-realmedia"),
    ("rmvb", "application/vnd.rn-realmedia-vbr"),
    ("asf", "video/x-ms-asf"),
    ("f4v", "video/x-f4v"),
    ("divx", "video/divx"),
    ("m2ts", "video/mp2t"),
];

/// The MIME type for a video extension, or `None` when the extension names no known video.
#[must_use]
pub fn video_mime_type(extension: &str) -> Option<&'static str> {
    VIDEO_TYPES
        .iter()
        .find(|(ext, _)| *ext == extension)
        .map(|(_, mime)| *mime)
}

/// The extension for a video MIME type (parameters ignored), or `None` when it names no known video.
#[must_use]
pub fn video_extension(mime_type: &str) -> Option<&'static str> {
    let mime = mime_type.split(';').next().unwrap_or_default().trim();
    VIDEO_TYPES
        .iter()
        .find(|(_, known)| *known == mime)
        .map(|(ext, _)| *ext)
}

/// PNG/JPEG/WebP are the only codecs decoded locally, so gif and bmp are not delivery pictures.
pub const DELIVERABLE_IMAGE_EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "webp"];

/// The extension, lowercased; `None` when there is none — a trailing dot included, unlike
/// [`Path::extension`].
#[must_use]
pub fn extension_of(path: &Path) -> Option<String> {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(str::to_ascii_lowercase)
        .filter(|ext| !ext.is_empty())
}

#[must_use]
pub fn has_extension(path: &Path, table: &[&str]) -> bool {
    extension_of(path).is_some_and(|ext| table.contains(&ext.as_str()))
}

#[must_use]
pub fn is_video_extension(path: &Path) -> bool {
    extension_of(path).is_some_and(|ext| video_mime_type(&ext).is_some())
}

/// The remainder after an http(s) scheme written in any ASCII casing, or `None` when `target`
/// opens with another scheme or none.
#[must_use]
pub fn strip_http_scheme(target: &str) -> Option<&str> {
    let bytes = target.as_bytes();
    if bytes
        .get(..8)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"https://"))
    {
        Some(&target[8..])
    } else if bytes
        .get(..7)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"http://"))
    {
        Some(&target[7..])
    } else {
        None
    }
}

/// True when `target` opens with an http(s) scheme in any ASCII casing.
#[must_use]
pub fn is_http_url(target: &str) -> bool {
    strip_http_scheme(target).is_some()
}

/// `block_in_place` on a multi-thread runtime, inline on any other.
#[must_use]
pub fn with_block_in_place<T>(f: impl FnOnce() -> T) -> T {
    if let Ok(handle) = tokio::runtime::Handle::try_current()
        && handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread
    {
        return tokio::task::block_in_place(f);
    }
    f()
}

#[must_use]
pub fn file_name_or_path(path: &str) -> &str {
    Path::new(path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(path)
}

/// The last path segment of `url` when it parses and its path names one, so a saved download
/// falls back to a constant when the address names no file.
#[must_use]
pub fn url_last_segment(url: &str) -> Option<String> {
    let parsed = url::Url::parse(url).ok()?;
    parsed
        .path_segments()?
        .next_back()
        .filter(|segment| !segment.is_empty())
        .map(str::to_string)
}

/// `NFD(toCasefold(NFD(name)))`: the full fold (`ß` = `ss`) and canonical decomposition, so
/// composed and decomposed accents are one key.
#[must_use]
pub fn caseless_name_key(name: &str) -> String {
    use unicode_normalization::UnicodeNormalization as _;
    let decomposed: String = name.nfd().collect();
    unicase::UniCase::new(decomposed)
        .to_folded_case()
        .nfd()
        .collect()
}

/// A decode budget, never a transfer limit: over-cap files are refused from metadata before the
/// read.
pub const INBOUND_IMAGE_MAX_INPUT_BYTES: u64 = 50 * 1024 * 1024;

/// `None` for a format not attached natively (GIF/BMP/…); the content sniff and the raster mime
/// table derive their decision here.
#[must_use]
pub fn image_format_native_label(fmt: image::ImageFormat) -> Option<&'static str> {
    use image::ImageFormat;
    match fmt {
        ImageFormat::Png => Some("PNG"),
        ImageFormat::Jpeg => Some("JPEG"),
        ImageFormat::WebP => Some("WEBP"),
        _ => None,
    }
}

/// Truncation appends "…", which counts against the cap; `max_chars == 0` yields empty.
#[must_use]
pub fn truncate(input: &str, max_chars: usize) -> String {
    let Some(last_kept) = max_chars.checked_sub(1) else {
        return String::new();
    };
    let mut chars = input.char_indices();
    let Some((cut, _)) = chars.nth(last_kept) else {
        return input.to_string();
    };
    if chars.next().is_none() {
        return input.to_string();
    }
    format!("{}…", input[..cut].trim_end())
}

/// Strip the Windows verbatim (`\\?\`) prefix `std::fs::canonicalize` produces, so the path can be
/// handed to a shell child or a prompt. Only a drive path (`\\?\C:\…`) and the UNC form
/// (`\\?\UNC\srv\share`) are rewritten, the drive form only when a separator follows the colon; a
/// device path, an unprefixed path and one that cannot be spelled exactly come back unchanged — a
/// child then cannot reach past the classic path-length limit, which is accepted.
#[must_use]
pub fn strip_verbatim_prefix(path: &Path) -> PathBuf {
    let Some(raw) = path.to_str() else {
        return path.to_path_buf();
    };
    if let Some(rest) = raw.strip_prefix(r"\\?\UNC\") {
        return PathBuf::from(format!(r"\\{rest}"));
    }
    if let Some(rest) = raw.strip_prefix(r"\\?\")
        && rest.as_bytes().get(1) == Some(&b':')
        && matches!(rest.as_bytes().get(2), Some(b'\\' | b'/'))
    {
        return PathBuf::from(rest);
    }
    path.to_path_buf()
}

/// The path's canonical form, or the path itself when it cannot be resolved. Every file identity (a
/// decode-cache key, two markers naming one target) compares through this, so two spellings of one
/// path never read as two files.
#[must_use]
pub fn canonical_or_self(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// **Ordering invariant:** `&amp;` before `&#39;` before the named entities, else double-encoded
/// input (`&amp;#39;`) decodes wrong. Append new entities after the existing entries.
const HTML_ENTITIES: &[(char, &str)] = &[
    ('&', "&amp;"),
    ('\'', "&#39;"),
    ('<', "&lt;"),
    ('>', "&gt;"),
    ('"', "&quot;"),
];

#[must_use]
pub fn escape_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        push_escaped(ch, &mut out);
    }
    out
}

/// Pushes one character, escaped per [`HTML_ENTITIES`]; the form for hot loops such as Markdown
/// converters.
#[inline]
pub fn push_escaped(ch: char, out: &mut String) {
    for &(c, entity) in HTML_ENTITIES {
        if ch == c {
            out.push_str(entity);
            return;
        }
    }
    out.push(ch);
}

/// Decodes in [`HTML_ENTITIES`] order, so double-encoded input (`&amp;#39;`) comes out right; a
/// string with no `&` skips the work.
#[must_use]
pub fn decode_html_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut result = s.to_string();
    for &(ch, entity) in HTML_ENTITIES {
        let mut buf = [0u8; 4];
        let replacement = ch.encode_utf8(&mut buf);
        result = result.replace(entity, replacement);
    }
    result
}

const REPLY_SNIPPET_MAX_CHARS: usize = 100;

/// The deterministic shared form of a reply snippet, for the GUI quote header and the transport.
/// Order matters: decode entities; strip a `<blockquote>…</blockquote>` wrapper; remove `<`/`>`;
/// collapse `\r\n` and `\n` to spaces; map media markers; cap at [`REPLY_SNIPPET_MAX_CHARS`].
/// Callers run it on raw content, before markdown preprocessing, so a live data-URI marker still
/// maps.
#[must_use]
pub fn normalize_reply_text(raw: &str) -> String {
    let mut text = decode_html_entities(raw);

    let trimmed = text.trim();
    let unwrapped: String =
        if trimmed.starts_with("<blockquote>") && trimmed.ends_with("</blockquote>") {
            let start = "<blockquote>".len();
            let end = trimmed.len() - "</blockquote>".len();
            &trimmed[start..end]
        } else {
            trimmed
        }
        .trim()
        .to_string();
    text = unwrapped;

    text.retain(|c| c != '<' && c != '>');

    text = text.replace("\r\n", " ").replace('\n', " ");

    text = MEDIA_MARKER_RE
        .replace_all(&text, |caps: &regex::Captures| {
            match parse_media_marker(caps).0 {
                MediaMarkerKind::Image => "[Photo]",
                MediaMarkerKind::Audio | MediaMarkerKind::Voice => "[Voice message]",
                MediaMarkerKind::Video => "[Video]",
                MediaMarkerKind::File => "[File]",
            }
        })
        .into_owned();

    truncate(&text, REPLY_SNIPPET_MAX_CHARS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutralized_name_maps_marker_and_frame_characters() {
        assert_eq!(
            neutralized_name("notes]v2[1] <a&b>.pdf"),
            "notes_v2_1_ _a&b_.pdf"
        );
    }

    #[test]
    fn strips_only_the_verbatim_prefix() {
        assert_eq!(
            strip_verbatim_prefix(Path::new("/tmp/mahbot")),
            PathBuf::from("/tmp/mahbot")
        );
        assert_eq!(
            strip_verbatim_prefix(Path::new(r"\\?\C:\a\b")),
            PathBuf::from(r"C:\a\b")
        );
        assert_eq!(
            strip_verbatim_prefix(Path::new(r"\\?\C:\")),
            PathBuf::from(r"C:\")
        );
        assert_eq!(
            strip_verbatim_prefix(Path::new(r"\\?\UNC\srv\share")),
            PathBuf::from(r"\\srv\share")
        );
        assert_eq!(
            strip_verbatim_prefix(Path::new(r"\\?\C:")),
            PathBuf::from(r"\\?\C:")
        );
        for device in [
            r"\\?\Volume{0000}\dir",
            r"\\?\GLOBALROOT\Device\HarddiskVolume1",
        ] {
            assert_eq!(
                strip_verbatim_prefix(Path::new(device)),
                PathBuf::from(device)
            );
        }
        assert_eq!(
            strip_verbatim_prefix(Path::new(r"\\?\")),
            PathBuf::from(r"\\?\")
        );
    }

    #[test]
    fn http_scheme_is_case_insensitive_and_stripped_whole() {
        for url in [
            "http://example.com",
            "HTTPS://example.com",
            "Http://example.com",
        ] {
            assert!(is_http_url(url), "{url}");
            assert_eq!(strip_http_scheme(url), Some("example.com"), "{url}");
        }
        assert!(!is_http_url("data:image/png;base64,AAAA"));
        assert!(!is_http_url("https:/example.com"));
        assert_eq!(strip_http_scheme("ftp://example.com"), None);
    }

    #[test]
    fn url_last_segment_names_a_file_or_none() {
        assert_eq!(
            url_last_segment("https://example.com/files/photo.png").as_deref(),
            Some("photo.png")
        );
        assert_eq!(
            url_last_segment("https://example.com/files/photo.png?size=large").as_deref(),
            Some("photo.png")
        );
        assert_eq!(
            url_last_segment("https://example.com/files/"),
            None,
            "a trailing slash names no file"
        );
        assert_eq!(url_last_segment("not a url"), None);
    }

    /// A lossy rewrite would name a *different* path: a verbatim drive form with one invalid byte.
    #[cfg(unix)]
    #[test]
    fn leaves_a_path_it_cannot_spell_exactly() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt as _;

        let mut bytes = br"\\?\C:\a\b".to_vec();
        bytes.push(0xff);
        let raw = OsStr::from_bytes(&bytes);
        assert_eq!(
            strip_verbatim_prefix(Path::new(raw)),
            PathBuf::from(raw),
            "an unspellable path must not be rewritten lossily"
        );
    }
}
