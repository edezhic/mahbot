//! The pure text, name, path and lock primitives a transport and the product both need.
//!
//! Nothing here reads a ticket, a store, a configuration value or a workspace: each is a
//! self-contained spelling of one rule, so both sides apply the same rule instead of each keeping
//! a copy that can drift. The product reaches them through aliases of its own.

use super::{MEDIA_MARKER_RE, MediaMarkerKind, parse_media_marker};
use std::path::{Path, PathBuf};

/// Extension trait to unwrap poisoned lock results, replacing the long form with
/// `.unwrap_poison()`.
pub trait UnwrapPoison {
    type Inner;
    /// Unwrap the lock result, recovering the inner value even if the lock is poisoned.
    #[must_use]
    fn unwrap_poison(self) -> Self::Inner;
}

impl<T> UnwrapPoison for Result<T, std::sync::PoisonError<T>> {
    type Inner = T;
    fn unwrap_poison(self) -> T {
        self.unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Placeholder that replaces an inline image data URI wherever bounded, displayable text is
/// persisted. The desktop display layer recognises it by this prefix alone; the byte count that
/// follows is display-only.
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

/// `Some(s.to_string())` for a non-empty value, `None` for an empty one — the shape a field that
/// absent and empty both mean nothing takes.
#[must_use]
pub fn none_if_empty(s: &str) -> Option<String> {
    (!s.is_empty()).then(|| s.to_string())
}

/// Whether `character` is a break a text stack may start a line at: the mandatory breaks of UAX
/// #14. A rendered answer's lines come from untrusted text, so escaping must account for every one.
#[must_use]
pub fn is_line_break(character: char) -> bool {
    matches!(
        character,
        '\n' | '\r' | '\u{0B}' | '\u{0C}' | '\u{85}' | '\u{2028}' | '\u{2029}'
    )
}

/// Neutralize a name taken from an untrusted source before reuse: every control character, every
/// break a text stack may take ([`is_line_break`]), both path separators, and the `[`/`]` a media
/// marker is built from become `_` — safe both as a path component and inside a `[KIND:...]`
/// marker.
#[must_use]
pub fn neutralized_name(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_control() || is_line_break(c) || matches!(c, '/' | '\\' | '[' | ']') {
                '_'
            } else {
                c
            }
        })
        .collect()
}

/// The name without its final extension, or the whole name when it has none (or only a leading
/// dot): `"report.pdf"` → `"report"`, `".env"` → `".env"`.
#[must_use]
pub fn name_stem(name: &str) -> &str {
    match name.rsplit_once('.') {
        Some((stem, _)) if !stem.is_empty() => stem,
        _ => name,
    }
}

/// The containers a picture stream rides in, by name — what an arrival calls a video before the
/// probe settles what the file holds. `.ts` and `.mts` are deliberately absent: they are source
/// files here, and one must not pay a probe — or a refusal — on every read.
const VIDEO_EXTENSIONS: &[&str] = &[
    "mp4", "m4v", "mov", "mkv", "avi", "webm", "flv", "wmv", "mpg", "mpeg", "ogv", "3gp", "3g2",
    "vob", "rm", "rmvb", "asf", "f4v", "divx", "m2ts",
];

/// Extensions of the pictures the product DELIVERS as pictures: a produced file of one of these
/// formats travels to the user as one, and an embedded picture of one is written through to the
/// document reader's output verbatim. PNG/JPEG/WebP are the only codecs the product decodes
/// locally; gif and bmp are not, so neither is a delivery picture.
pub const DELIVERABLE_IMAGE_EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "webp"];

/// A path's extension in the one form every format decision compares: lowercased, and `None` when
/// the name carries none — a trailing dot included, which [`Path::extension`] reports as an empty
/// one.
#[must_use]
pub fn extension_of(path: &Path) -> Option<String> {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(str::to_ascii_lowercase)
        .filter(|ext| !ext.is_empty())
}

/// Whether `path`'s extension is one of `table`'s, compared through [`extension_of`].
#[must_use]
pub fn has_extension(path: &Path, table: &[&str]) -> bool {
    extension_of(path).is_some_and(|ext| table.contains(&ext.as_str()))
}

/// Whether `path` names a video container ([`VIDEO_EXTENSIONS`]).
#[must_use]
pub fn is_video_extension(path: &Path) -> bool {
    has_extension(path, VIDEO_EXTENSIONS)
}

/// Whether `target` is an `http`/`https` address, read exactly as written.
#[must_use]
pub fn is_http_url(target: &str) -> bool {
    target.starts_with("http://") || target.starts_with("https://")
}

/// Run a blocking closure on a multi-thread runtime, inline on any other: the one place a caller
/// that must decode or read synchronously offloads without knowing which runtime it runs on.
#[must_use]
pub fn with_block_in_place<T>(f: impl FnOnce() -> T) -> T {
    if let Ok(handle) = tokio::runtime::Handle::try_current()
        && handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread
    {
        return tokio::task::block_in_place(f);
    }
    f()
}

/// The last component of `path`, or `path` itself when it has none.
#[must_use]
pub fn file_name_or_path(path: &str) -> &str {
    Path::new(path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(path)
}

/// `NFD(toCasefold(NFD(name)))`, the Unicode canonical caseless matching: the full fold, so `ß`
/// and `ss` (and `ﬃ` and `ffi`) are one key, and canonical decomposition, so composed and
/// decomposed accents are one key. Two names are the same name exactly when their keys are.
#[must_use]
pub fn caseless_name_key(name: &str) -> String {
    use unicode_normalization::UnicodeNormalization as _;
    let decomposed: String = name.nfd().collect();
    unicase::UniCase::new(decomposed)
        .to_folded_case()
        .nfd()
        .collect()
}

/// Input-size ceiling for the inbound-photo decode: a decode budget, never a transfer limit — no
/// outgoing attachment is refused on it. Over-cap files are refused from metadata before the read.
pub const INBOUND_IMAGE_MAX_INPUT_BYTES: u64 = 50 * 1024 * 1024;

/// Map a decodable raster format to its uppercase annotation label (`"PNG" | "JPEG" | "WEBP"`);
/// `None` for a format the product does not attach natively (GIF/BMP/...). The content sniff, the
/// inbound-compression path and the raster mime table all derive their decision here.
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

// --- The vocabulary both sides share -------------------------------------------------------------

/// Take the urgent mark off the text a user typed: a leading `!`, after any spaces, tabs and blank
/// lines, marks the message urgent and is consumed with that whitespace; every other message is
/// returned exactly as written.
///
/// Read on the typed text and nothing else — a caption rather than the attachment markers the
/// surface composes around it, never a transcript or a forward prefix — so no product-added text
/// can make a message urgent or an urgent one ordinary. There is no escape: an ordinary message
/// opening with the mark is urgent, and loses its `!`.
#[must_use]
pub fn take_urgent(typed: &str) -> (std::borrow::Cow<'_, str>, bool) {
    let rest = typed.trim_start();
    match rest.strip_prefix('!') {
        Some(marked) => (
            std::borrow::Cow::Owned(marked.trim_start().to_string()),
            true,
        ),
        None => (std::borrow::Cow::Borrowed(typed), false),
    }
}

/// Truncate to at most `max_chars` Unicode characters, appending "…" if truncated — the ellipsis
/// counts against the cap, trailing whitespace at the cut is stripped, `max_chars == 0` yields
/// empty, and an input that already fits comes back unchanged.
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

/// Strip the Windows verbatim (`\\?\`) prefix that `std::fs::canonicalize` produces, so the path
/// can be handed to a shell child or rendered into a prompt. Only the two forms a canonicalized
/// *local* path takes are rewritten — a drive path (`\\?\C:\…`) and the UNC form
/// (`\\?\UNC\srv\share`) — and the drive form only when a separator follows the colon: `\\?\C:`
/// alone is drive-relative. Anything else (a volume-GUID or `GLOBALROOT` device path), a path
/// without the prefix, and one that cannot be spelled exactly comes back unchanged. The trade-off
/// is deliberate: a child process cannot reach past the platform's classic path-length limit once
/// the verbatim form is gone, which is accepted.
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

/// The path's canonical form, or the path itself when it cannot be resolved. Every file identity —
/// a decode-cache key, two markers naming one target — is compared through this, so two spellings
/// of one path never read as two files.
#[must_use]
pub fn canonical_or_self(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// HTML entity pairs: (character, encoded_entity).
///
/// **Ordering invariant:** `&amp;` must come before `&#39;` before the named entities, else
/// double-encoded input (`&amp;#39;`, `&amp;lt;`) decodes wrong. Append new entities **after** the
/// existing entries.
const HTML_ENTITIES: &[(char, &str)] = &[
    ('&', "&amp;"),
    ('\'', "&#39;"),
    ('<', "&lt;"),
    ('>', "&gt;"),
    ('"', "&quot;"),
];

/// Escape every character [`HTML_ENTITIES`] names, leaving the rest as written.
#[must_use]
pub fn escape_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        push_escaped(ch, &mut out);
    }
    out
}

/// Push one character, escaped per [`HTML_ENTITIES`]; others pass through. The character-at-a-time
/// form for hot loops such as Markdown converters.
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

/// Decode the five entities back to characters, in [`HTML_ENTITIES`] order so double-encoded input
/// (`&amp;#39;`) comes out right. A string with no `&` is returned as-is, skipping the work.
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

/// Maximum length (in Unicode chars) of a normalized reply snippet.
const REPLY_SNIPPET_MAX_CHARS: usize = 100;

/// Normalize a raw reply snippet into the deterministic shared form both the GUI quote header and
/// the transport use. Order matters (pinned by tests): decode HTML entities; strip a
/// `<blockquote>…</blockquote>` wrapper (GUI-mirrored messages); remove all `<`/`>`; collapse
/// `\r\n` and `\n` to single spaces (other whitespace untouched); map media markers inline
/// (IMAGE→`[Photo]`, AUDIO→`[Voice message]`, VIDEO→`[Video]`, FILE→`[File]`); cap at
/// [`REPLY_SNIPPET_MAX_CHARS`], the ellipsis inside the cap and whitespace at the cut trimmed. It
/// operates on the raw content — callers invoke it before any markdown preprocessing so a live
/// data-URI marker still maps.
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
                MediaMarkerKind::Audio => "[Voice message]",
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
    fn truncate_bytes_never_splits_a_character() {
        assert_eq!(truncate_bytes("hello", 10), "hello");
        assert_eq!(truncate_bytes("hello", 5), "hello");
        assert_eq!(truncate_bytes("hello", 3), "hel");
        // A cut inside a multi-byte character backs off to its start.
        assert_eq!(truncate_bytes("😀😀", 5), "😀");
        assert_eq!(truncate_bytes("", 0), "");
    }

    #[test]
    fn name_stem_keeps_a_leading_dot() {
        assert_eq!(name_stem("report.pdf"), "report");
        assert_eq!(name_stem("report"), "report");
        assert_eq!(name_stem(".env"), ".env");
        assert_eq!(name_stem("archive.tar.gz"), "archive.tar");
    }

    #[test]
    fn neutralized_name_replaces_unsafe_characters() {
        assert_eq!(neutralized_name("a/b\\c[d]e\nf"), "a_b_c_d_e_f");
        assert_eq!(neutralized_name("safe-name_1.txt"), "safe-name_1.txt");
    }

    #[test]
    fn extension_tables_agree_on_the_shared_formats() {
        assert!(has_extension(
            Path::new("x.PNG"),
            DELIVERABLE_IMAGE_EXTENSIONS
        ));
        assert!(!has_extension(
            Path::new("x.gif"),
            DELIVERABLE_IMAGE_EXTENSIONS
        ));
        assert!(is_video_extension(Path::new("x.mp4")));
        // `.ts` is a source file here, never a video container.
        assert!(!is_video_extension(Path::new("x.ts")));
        assert_eq!(extension_of(Path::new("x.")), None);
    }

    #[test]
    fn is_http_url_reads_the_scheme_as_written() {
        assert!(is_http_url("https://example.com/a"));
        assert!(is_http_url("http://example.com"));
        assert!(!is_http_url("HTTPS://example.com"));
        assert!(!is_http_url("/tmp/x.png"));
    }

    #[test]
    fn take_urgent_reads_only_the_leading_mark() {
        let bare_spaces = "   \t\n  !foo";
        let multi_line = "\n\t  !foo";
        for (typed, expected, urgent) in [
            ("!foo", "foo", true),
            (bare_spaces, "foo", true),
            ("foo", "foo", false),
            ("foo!bar", "foo!bar", false),
            ("!foo !bar", "foo !bar", true),
            ("!", "", true),
            (multi_line, "foo", true),
        ] {
            let (text, got) = take_urgent(typed);
            let text: &str = text.as_ref();
            assert_eq!(text, expected, "typed {typed:?}");
            assert_eq!(got, urgent, "typed {typed:?}");
        }
    }

    #[test]
    fn decode_html_entities_walks_the_table_in_order() {
        let cases: [(&str, &str); 2] = [
            (
                "say &quot;hi&quot; &amp; &lt;tag&gt; &#39;ok&#39;",
                "say \"hi\" & <tag> 'ok'",
            ),
            ("&amp;#39;", "'"),
        ];
        for (input, expected) in cases {
            assert_eq!(decode_html_entities(input), expected, "input: {input:?}");
        }
    }

    #[test]
    fn round_trip_all_entities() {
        for &(ch, _entity) in HTML_ENTITIES {
            let mut encoded = String::new();
            push_escaped(ch, &mut encoded);
            assert_eq!(encoded, escape_html(&ch.to_string()));
            assert_eq!(decode_html_entities(&encoded), ch.to_string());
        }
    }

    /// The normalization runs its rules in one order: entities decode first (so their angle
    /// brackets are then stripped), a `<blockquote>` wrapper comes off, angle brackets go, and
    /// newlines collapse to spaces.
    #[test]
    fn normalize_applies_its_rules_in_order() {
        let cases: &[(&str, &str)] = &[
            // `&lt;b&gt;` decodes to `<b>` only after HTML decoding; the trailing angle brackets
            // are then stripped, leaving the inner text.
            ("&lt;b&gt;hi", "bhi"),
            (
                "<blockquote>\n↩ alice: hello\n</blockquote>",
                "↩ alice: hello",
            ),
            ("hello <world>", "hello world"),
            ("a\nb\r\nc", "a b c"),
        ];
        for (raw, expected) in cases {
            assert_eq!(normalize_reply_text(raw), *expected, "raw: {raw:?}");
        }
    }

    #[test]
    fn normalize_maps_every_media_marker() {
        let cases: &[(&str, &str)] = &[
            ("look at [IMAGE:/p/x.png] now", "look at [Photo] now"),
            ("pic [IMAGE:data:image/png;base64,AAA] ok", "pic [Photo] ok"),
            ("[AUDIO:/tmp/a.ogg]", "[Voice message]"),
            // Case-insensitive marker recognition.
            ("[video:/tmp/v.mp4]", "[Video]"),
            ("[FILE:/tmp/report.pdf]", "[File]"),
        ];
        for (raw, expected) in cases {
            assert_eq!(normalize_reply_text(raw), *expected, "raw: {raw:?}");
        }
    }

    #[test]
    fn normalize_caps_at_exactly_snippet_max() {
        let long = "a".repeat(REPLY_SNIPPET_MAX_CHARS + 50);
        let capped = normalize_reply_text(&long);
        assert_eq!(capped.chars().count(), REPLY_SNIPPET_MAX_CHARS);
        assert!(capped.ends_with('…'));

        // A snippet of exactly the cap is not touched at all.
        let exact: String = "a".repeat(REPLY_SNIPPET_MAX_CHARS);
        assert_eq!(normalize_reply_text(&exact), exact);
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

    /// A path that cannot be spelled exactly comes back untouched: a lossy rewrite would name a
    /// *different* path. The path here is a verbatim drive form with one invalid byte appended.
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

    #[test]
    fn truncate_keeps_the_cap_including_the_ellipsis() {
        // Cap 0 has no room for anything, not even the marker.
        assert_eq!(truncate("hello", 0), "");
        // Cap 1 is the marker alone.
        assert_eq!(truncate("hello", 1), "…");
        // A cut inside a multi-byte char never splits it.
        assert_eq!(truncate("😀😀😀", 2), "😀…");
        assert_eq!(truncate("ааааа", 4), "ааа…");
        assert_eq!(truncate("hello", 5), "hello");
        assert_eq!(truncate("", 5), "");
        assert_eq!(truncate("ab   cd", 4), "ab…");
        assert_eq!(truncate("hello world", 5), "hell…");
    }
}
