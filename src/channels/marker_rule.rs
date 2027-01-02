//! The one rule deciding whether a `[KIND:…]` marker target becomes an attachment or a displayed
//! reference, shared by every surface and every agent. An admin-owned marker may name any existing
//! readable regular file on the machine — never the product's live database files; a guest-owned
//! marker is confined to the guest's workspace roots. Markers inside code blocks or inline code are
//! ignored everywhere.
//!
//! [`MarkerRule`] carries whose text a marker comes from (admin or guest, keyed on the owning
//! account) and where its relative targets anchor; [`resolve_marker`] is the single decision every
//! consumer applies. Only each destination's own transport limits stay destination-specific.

use crate::channels::contract::media_target::{self, MarkerTarget};
use crate::channels::contract::{MEDIA_MARKER_RE, MediaMarkerKind, parse_media_marker};
use std::ops::Range;
use std::path::{Path, PathBuf};

/// Refusal reasons worded beside the rule that produces them.
const FILE_NOT_FOUND_REASON: &str = "file not found.";
const DIRECTORY_REASON: &str = "it is a directory.";
const NO_WORKSPACE_REASON: &str = "the message's workspace is unknown.";
const UNREADABLE_REASON: &str = "it could not be read.";
const NOT_AN_IMAGE_REASON: &str = "it is not an image.";
const NOT_A_FILE_REASON: &str = "it is not a regular file.";
const OUTSIDE_WORKSPACE_REASON: &str = "it is outside your workspace.";
const LIVE_DATABASE_REASON: &str = "it is a live database file.";

/// Whose text a marker comes from and where its targets resolve.
#[derive(Clone, Copy)]
pub(crate) struct MarkerRule<'a> {
    /// The owning account is the admin: any existing readable regular file except live databases.
    pub(crate) admin: bool,
    /// Workspace folders relative targets anchor on; a guest is confined to them.
    pub(crate) roots: &'a [PathBuf],
    /// A mistyped directory component repairs to its clear neighbour.
    pub(crate) repair: bool,
}

impl<'a> MarkerRule<'a> {
    /// A message's markers and annotations resolve under the shared rule, with directory repair.
    pub(crate) fn new(admin: bool, roots: &'a [PathBuf]) -> Self {
        Self {
            admin,
            roots,
            repair: true,
        }
    }

    /// A path the caller wrote explicitly (an upload or a reveal): a misspelled directory is not
    /// repaired.
    pub(crate) fn strict(admin: bool, roots: &'a [PathBuf]) -> Self {
        Self {
            repair: false,
            ..Self::new(admin, roots)
        }
    }
}

/// The owned roots and admin side backing one [`MarkerRule`].
pub(crate) struct MarkerContext {
    admin: bool,
    roots: Vec<PathBuf>,
}

impl MarkerContext {
    /// The rule for `user`'s text with `workspaces` anchoring relative targets.
    pub(crate) async fn for_user(user: &str, workspaces: &[String]) -> Self {
        Self {
            admin: crate::users::marker_admin(user),
            roots: crate::users::delivery_file_roots(user, workspaces).await,
        }
    }

    pub(crate) fn rule(&self) -> MarkerRule<'_> {
        MarkerRule::new(self.admin, &self.roots)
    }
}

/// What one marker target resolves to under the rule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ResolvedMarker {
    /// A bare word naming no file (`[IMAGE:path]` prose): keep the marker as written.
    Literal,
    /// An existing readable regular file: `path` is the canonical path, `repaired` the canonical
    /// path when a mistyped directory component was corrected.
    Local {
        path: PathBuf,
        repaired: Option<PathBuf>,
    },
    Remote {
        url: String,
    },
    Inline {
        data_uri: String,
    },
    /// Cannot be attached or displayed as the named kind: strip the marker and report `reason`;
    /// `path` is the resolved local path when one was reached, for the Issues record.
    Refused {
        reason: &'static str,
        path: Option<PathBuf>,
    },
}

impl ResolvedMarker {
    fn refused(reason: &'static str) -> Self {
        Self::Refused { reason, path: None }
    }

    fn refused_at(reason: &'static str, path: &Path) -> Self {
        Self::Refused {
            reason,
            path: Some(path.to_path_buf()),
        }
    }
}

/// Resolve one marker target under the rule.
pub(crate) fn resolve_marker(
    kind: MediaMarkerKind,
    target: &str,
    rule: &MarkerRule<'_>,
) -> ResolvedMarker {
    let target = target.trim();
    match media_target::resolve_marker_target(target, rule.roots) {
        MarkerTarget::NotAReference => ResolvedMarker::Literal,
        MarkerTarget::Inline => {
            if kind == MediaMarkerKind::Image {
                ResolvedMarker::Inline {
                    data_uri: target.to_string(),
                }
            } else {
                ResolvedMarker::refused(media_target::INLINE_PAYLOAD_REASON)
            }
        }
        MarkerTarget::Remote => match media_target::remote_marker(kind, target) {
            media_target::RemoteMarker::Deliverable => ResolvedMarker::Remote {
                url: target.to_string(),
            },
            media_target::RemoteMarker::Refused(reason) => ResolvedMarker::refused(reason),
        },
        MarkerTarget::Local(path) => resolve_local(kind, &path, rule),
    }
}

fn resolve_local(kind: MediaMarkerKind, path: &Path, rule: &MarkerRule<'_>) -> ResolvedMarker {
    let repaired = rule
        .repair
        .then(|| media_target::repaired_local_target(path))
        .flatten();
    let delivered = repaired.as_deref().unwrap_or(path);
    if delivered.is_relative() {
        return ResolvedMarker::refused_at(NO_WORKSPACE_REASON, delivered);
    }
    // The spelling is checked without touching the file, so a store path is refused before it
    // exists or is opened; canonicalization can then reveal a symlink or hard link to one.
    if crate::tools::path::is_live_store_spelling(delivered) {
        return ResolvedMarker::refused_at(LIVE_DATABASE_REASON, delivered);
    }
    let canonical = match std::fs::canonicalize(delivered) {
        Ok(canonical) => crate::util::strip_verbatim_prefix(&canonical),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return ResolvedMarker::refused_at(FILE_NOT_FOUND_REASON, delivered);
        }
        Err(_) => return ResolvedMarker::refused_at(UNREADABLE_REASON, delivered),
    };
    let metadata = match std::fs::metadata(&canonical) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return ResolvedMarker::refused_at(FILE_NOT_FOUND_REASON, delivered);
        }
        Err(_) => return ResolvedMarker::refused_at(UNREADABLE_REASON, delivered),
        Ok(metadata) => metadata,
    };
    if crate::tools::path::is_live_store_at(&canonical, &metadata) {
        return ResolvedMarker::refused_at(LIVE_DATABASE_REASON, delivered);
    }
    if !rule.admin && !within_roots(&canonical, rule.roots) {
        return ResolvedMarker::refused_at(OUTSIDE_WORKSPACE_REASON, delivered);
    }
    if let Some(reason) = local_kind_refusal(kind, &canonical, &metadata) {
        return ResolvedMarker::refused_at(reason, delivered);
    }
    ResolvedMarker::Local {
        repaired,
        path: canonical,
    }
}

fn within_roots(path: &Path, roots: &[PathBuf]) -> bool {
    roots.iter().any(|root| {
        let root = crate::util::canonical_or_self(root);
        crate::util::is_within(path, &root)
    })
}

/// Why a local regular file cannot be used as `kind`, or `None` when it can: it must be readable,
/// and an image must carry a native raster signature. `metadata` is the file's, already read.
fn local_kind_refusal(
    kind: MediaMarkerKind,
    path: &Path,
    metadata: &std::fs::Metadata,
) -> Option<&'static str> {
    if metadata.is_dir() {
        return Some(DIRECTORY_REASON);
    }
    if !metadata.is_file() {
        return Some(NOT_A_FILE_REASON);
    }
    let Ok(mut file) = std::fs::File::open(path) else {
        return Some(UNREADABLE_REASON);
    };
    if kind == MediaMarkerKind::Image {
        use std::io::Read as _;
        let mut head = [0_u8; 16];
        let Ok(read) = file.read(&mut head) else {
            return Some(UNREADABLE_REASON);
        };
        if !matches!(
            image::guess_format(&head[..read]),
            Ok(image::ImageFormat::Png | image::ImageFormat::Jpeg | image::ImageFormat::WebP)
        ) {
            return Some(NOT_AN_IMAGE_REASON);
        }
    }
    None
}

/// One `[KIND:…]` marker in text, outside markdown code and not backslash-escaped.
pub(crate) struct FoundMarker<'a> {
    pub(crate) range: Range<usize>,
    pub(crate) kind: MediaMarkerKind,
    pub(crate) target: &'a str,
}

/// Every `[KIND:…]` marker in `text` that is neither inside code (blocks and inline code, the
/// one [`crate::util::markdown`] definition) nor backslash-escaped.
pub(crate) fn markers_in_text(text: &str) -> Vec<FoundMarker<'_>> {
    markers_in_code(text, &crate::util::markdown::scan(text).code)
}

/// [`markers_in_text`] with the code ranges the caller already computed.
pub(crate) fn markers_in_code<'a>(text: &'a str, code: &[Range<usize>]) -> Vec<FoundMarker<'a>> {
    MEDIA_MARKER_RE
        .captures_iter(text)
        .filter_map(|caps| {
            let whole = caps.get_match();
            if code.iter().any(|range| range.contains(&whole.start()))
                || is_escaped(text, whole.start())
            {
                return None;
            }
            let (kind, target) = parse_media_marker(&caps);
            Some(FoundMarker {
                range: whole.range(),
                kind,
                target,
            })
        })
        .collect()
}

/// A backslash immediately before the marker's opening bracket escapes it.
pub(crate) fn is_escaped(text: &str, start: usize) -> bool {
    let backslashes = text[..start]
        .bytes()
        .rev()
        .take_while(|byte| *byte == b'\\')
        .count();
    backslashes % 2 == 1
}

/// Rewrite every live `[KIND:…]` marker (outside code and not escaped) to the text `rewrite`
/// returns when it returns `Some`; a marker it returns `None` for stays as written.
pub(crate) fn map_markers(
    text: &str,
    mut rewrite: impl FnMut(&FoundMarker<'_>) -> Option<String>,
) -> String {
    let markers = markers_in_text(text);
    if markers.is_empty() {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0;
    for marker in &markers {
        let Some(replacement) = rewrite(marker) else {
            continue;
        };
        out.push_str(&text[cursor..marker.range.start]);
        out.push_str(&replacement);
        cursor = marker.range.end;
    }
    out.push_str(&text[cursor..]);
    out
}

/// One `[Saved <kind>: <path>]` upload annotation the channel enrichment layer writes — **not** a
/// `[KIND:path]` marker. `[Saved image: …]` is stripped (the image renders from its `[IMAGE:…]`
/// marker); the video and audio annotations resolve as their media kind under the rule.
pub(crate) struct SavedAnnotation<'a> {
    /// The annotation's range in the text; an image annotation takes its leading newlines too.
    pub(crate) range: Range<usize>,
    /// The byte position of the `[` opening it: code and escape checks anchor here.
    pub(crate) bracket: usize,
    /// `None` for an image annotation (stripped), the media kind for a video or audio one.
    pub(crate) kind: Option<MediaMarkerKind>,
    pub(crate) path: &'a str,
}

/// Every `[Saved <kind>: <path>]` annotation in `text`, in order — the one definition of the
/// annotation vocabulary for both defusing and the display scan.
pub(crate) fn saved_annotations(text: &str) -> Vec<SavedAnnotation<'_>> {
    static SAVED_RE: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"\n*\[Saved (image|video|audio): ([^\]]*)\]")
            .expect("saved annotation regex must compile")
    });
    SAVED_RE
        .captures_iter(text)
        .filter_map(|caps| {
            let whole = caps.get_match();
            let bracket = whole.start() + text[whole.range()].find('[')?;
            let kind = match caps.get(1)?.as_str() {
                "image" => None,
                "video" => Some(MediaMarkerKind::Video),
                _ => Some(MediaMarkerKind::Audio),
            };
            let range = if kind.is_none() {
                whole.range()
            } else {
                bracket..whole.end()
            };
            Some(SavedAnnotation {
                range,
                bracket,
                kind,
                path: caps.get(2)?.as_str(),
            })
        })
        .collect()
}

/// A defused text is a delimited region: its content is escaped so no authored sequence can be
/// mistaken for a break, and [`unescape_markers`] decodes only inside one of these regions.
const DEFUSED_OPEN: &str = "\u{200C}\u{200D}\u{200C}\u{200D}";
const DEFUSED_CLOSE: &str = "\u{200D}\u{200C}\u{200D}\u{200C}";

/// The escape char prefixes every encoded char inside a defused region; followed by
/// [`DEFUSE_BREAK`] it marks an inserted break that [`unescape_markers`] turns into
/// [`DEFUSED_MARK`].
const DEFUSE_ESCAPE: char = '\u{200B}';
const DEFUSE_BREAK: char = '\u{2060}';
/// The zero-width separator a decoded break leaves between a marker's opening bracket (or a
/// picture's `!`) and the rest, so untrusted text never decodes back into a live marker, picture
/// or annotation. Invisible; authored occurrences are escaped and restored.
const DEFUSED_MARK: char = '\u{2061}';

/// One live construct [`defuse_markers`] breaks: a `[KIND:…]` marker, a markdown picture or a
/// product `[Saved …]` annotation, outside code and not backslash-escaped. `range` is its whole
/// span in the text and `break_at` where a break splits its opening prefix.
pub(crate) struct LiveConstruct {
    pub(crate) range: Range<usize>,
    pub(crate) break_at: usize,
}

/// Every live construct in `text`: the one definition both [`defuse_markers`] and the legacy peer
/// migration use, so a trusted span can be prevented from splitting one.
pub(crate) fn live_constructs(text: &str) -> Vec<LiveConstruct> {
    let markdown = crate::util::markdown::scan(text);
    let mut constructs: Vec<LiveConstruct> = markers_in_code(text, &markdown.code)
        .into_iter()
        .map(|marker| LiveConstruct {
            break_at: marker.range.start + 1,
            range: marker.range,
        })
        .collect();
    constructs.extend(markdown.pictures.iter().filter_map(|(range, _)| {
        picture_bang(text, range).map(|bang| LiveConstruct {
            break_at: bang + 1,
            range: bang..range.end,
        })
    }));
    for annotation in saved_annotations(text) {
        if !markdown
            .code
            .iter()
            .any(|range| range.contains(&annotation.bracket))
            && !is_escaped(text, annotation.bracket)
        {
            constructs.push(LiveConstruct {
                break_at: annotation.bracket + 1,
                range: annotation.bracket..annotation.range.end,
            });
        }
    }
    constructs
}

/// Break every marker, markdown picture and product annotation in untrusted text so no surface
/// reads it as an attachment; the display scan turns the broken forms back into the written text.
/// A text with nothing to break and no delimiter chars is returned unchanged; a canonical defused
/// region is already defused; any other delimiter-looking sequence the text authored is encoded as
/// ordinary content.
pub(crate) fn defuse_markers(text: &str) -> String {
    let mut breaks: Vec<usize> = live_constructs(text)
        .into_iter()
        .map(|construct| construct.break_at)
        .collect();
    breaks.sort_unstable();
    breaks.dedup();
    let has_delimiters = text
        .chars()
        .any(|ch| matches!(ch, DEFUSE_ESCAPE | '\u{200C}' | '\u{200D}'));
    if breaks.is_empty() && (!has_delimiters || is_defused_region(text)) {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len() + breaks.len() * 2 + DEFUSED_OPEN.len() * 2);
    out.push_str(DEFUSED_OPEN);
    let mut next = 0usize;
    for (index, ch) in text.char_indices() {
        while next < breaks.len() && breaks[next] <= index {
            out.push(DEFUSE_ESCAPE);
            out.push(DEFUSE_BREAK);
            next += 1;
        }
        encode_char(&mut out, ch);
    }
    while next < breaks.len() {
        out.push(DEFUSE_ESCAPE);
        out.push(DEFUSE_BREAK);
        next += 1;
    }
    out.push_str(DEFUSED_CLOSE);
    out
}

/// Byte ranges of canonical defused regions in `text` that carry no live construct of their own —
/// the spans [`defuse_markers`] wrote verbatim and [`unescape_markers`] decodes.
pub(crate) fn defused_regions(text: &str) -> Vec<Range<usize>> {
    let mut regions = Vec::new();
    let mut offset = 0usize;
    while let Some(start) = text[offset..].find(DEFUSED_OPEN) {
        let start = offset + start;
        let after = start + DEFUSED_OPEN.len();
        let Some(end) = text[after..].find(DEFUSED_CLOSE) else {
            break;
        };
        let end = after + end + DEFUSED_CLOSE.len();
        let region = &text[start..end];
        if is_defused_region(region) && live_constructs(region).is_empty() {
            regions.push(start..end);
            offset = end;
        } else {
            offset = after;
        }
    }
    regions
}

/// Whether `text` is exactly one canonical defused region: delimiters at both ends and every
/// delimiter or escape char inside escaped, so re-defusing it changes nothing. An empty region is
/// never written by [`defuse_markers`], so one authored by the text is itself content.
fn is_defused_region(text: &str) -> bool {
    let Some(inner) = text
        .strip_prefix(DEFUSED_OPEN)
        .and_then(|rest| rest.strip_suffix(DEFUSED_CLOSE))
        .filter(|inner| !inner.is_empty())
    else {
        return false;
    };
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch == DEFUSE_ESCAPE {
            if chars.next().is_none() {
                return false;
            }
        } else if matches!(ch, '\u{200C}' | '\u{200D}') {
            return false;
        }
    }
    true
}

/// Escape one char of a defused region: the escape char, the region's delim chars and its
/// retained-break char carry a leading [`DEFUSE_ESCAPE`], so no encoded content can spell a
/// delimiter or a break.
fn encode_char(out: &mut String, ch: char) {
    if matches!(ch, DEFUSE_ESCAPE | DEFUSED_MARK | '\u{200C}' | '\u{200D}') {
        out.push(DEFUSE_ESCAPE);
    }
    out.push(ch);
}

/// The `!` opening a markdown picture whose parsed range begins at it (or one byte after it).
fn picture_bang(text: &str, range: &Range<usize>) -> Option<usize> {
    match text.as_bytes().get(range.start) {
        Some(b'!') => Some(range.start),
        Some(b'[') if range.start > 0 && text.as_bytes()[range.start - 1] == b'!' => {
            Some(range.start - 1)
        }
        _ => None,
    }
}

/// Remove the defused regions [`defuse_markers`] wrote, decoding their content so the display
/// reads as written while the scan never treated the defused text as attachments. Each decoded
/// break stays as an invisible [`DEFUSED_MARK`], so the result never re-forms a live marker,
/// picture or annotation. Text outside a region — and everything authored inside one — is
/// restored exactly.
pub(crate) fn unescape_markers(text: &str) -> String {
    if !text.contains(DEFUSED_OPEN) {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find(DEFUSED_OPEN) {
        let after = &rest[start + DEFUSED_OPEN.len()..];
        let Some(end) = after.find(DEFUSED_CLOSE) else {
            out.push_str(rest);
            return out;
        };
        if end == 0 {
            // A region [`defuse_markers`] never writes empty: this one is authored, keep it.
            let verbatim = start + DEFUSED_OPEN.len() + DEFUSED_CLOSE.len();
            out.push_str(&rest[..verbatim]);
            rest = &rest[verbatim..];
            continue;
        }
        out.push_str(&rest[..start]);
        decode_region(&after[..end], &mut out);
        rest = &after[end + DEFUSED_CLOSE.len()..];
    }
    out.push_str(rest);
    out
}

fn decode_region(encoded: &str, out: &mut String) {
    let mut chars = encoded.chars();
    while let Some(ch) = chars.next() {
        if ch != DEFUSE_ESCAPE {
            out.push(ch);
            continue;
        }
        match chars.next() {
            Some(DEFUSE_BREAK) => out.push(DEFUSED_MARK),
            Some(escaped @ (DEFUSE_ESCAPE | DEFUSED_MARK | '\u{200C}' | '\u{200D}')) => {
                out.push(escaped);
            }
            Some(other) => {
                out.push(DEFUSE_ESCAPE);
                out.push(other);
            }
            None => out.push(DEFUSE_ESCAPE),
        }
    }
}

/// The marker text a refusal quotes: `[KIND:written]` (or `[KIND]` for an inline payload), the
/// written target bounded and credential-free.
pub(crate) fn marker_label(kind: MediaMarkerKind, target: &str) -> String {
    match recorded_target(target) {
        Some(written) => format!("[{}:{written}]", kind.token()),
        None => format!("[{}]", kind.token()),
    }
}

/// The target as a durable record keeps it: bounded, without an address's credentials.
pub(crate) fn recorded_target(target: &str) -> Option<String> {
    media_target::recordable_target(target)
        .map(|written| crate::util::truncate(&written, crate::util::RECORDED_PATH_MAX_CHARS))
}

/// The refusal text a display carries for a marker it cannot attach: the same wording the delivery
/// path reports.
pub(crate) fn refusal_text(kind: MediaMarkerKind, target: &str, reason: &str) -> String {
    if media_target::is_inline_payload(target.trim()) {
        return media_target::marker_refusal(&kind.noun(), reason);
    }
    media_target::marker_refusal_for(target, reason)
}

/// The refusal text for a local target that resolved but could not be read afterwards.
pub(crate) fn unreadable_refusal_text(kind: MediaMarkerKind, target: &str) -> String {
    refusal_text(kind, target, UNREADABLE_REASON)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::channels::MediaMarkerKind::*;

    fn png_bytes() -> Vec<u8> {
        let img = image::RgbaImage::from_pixel(1, 1, image::Rgba([255, 0, 0, 255]));
        let mut buf = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
            .expect("test PNG must encode");
        buf
    }

    #[test]
    fn admin_markers_take_any_readable_regular_file() {
        let dir = tempfile::tempdir().unwrap();
        let png = dir.path().join("a.png");
        std::fs::write(&png, png_bytes()).unwrap();
        let rule = MarkerRule::new(true, &[]);
        assert_eq!(
            resolve_marker(File, &png.to_string_lossy(), &rule),
            ResolvedMarker::Local {
                path: crate::util::canonical_or_self(&png),
                repaired: None
            }
        );
        assert_eq!(
            resolve_marker(Image, &png.to_string_lossy(), &rule),
            ResolvedMarker::Local {
                path: crate::util::canonical_or_self(&png),
                repaired: None
            }
        );
    }

    #[test]
    fn guest_markers_stay_inside_the_guest_roots() {
        let inside = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let ok = inside.path().join("ok.txt");
        let escape = outside.path().join("secret.txt");
        std::fs::write(&ok, b"ok").unwrap();
        std::fs::write(&escape, b"secret").unwrap();
        let roots = vec![inside.path().to_path_buf()];
        let rule = MarkerRule::new(false, &roots);
        assert!(matches!(
            resolve_marker(File, &ok.to_string_lossy(), &rule),
            ResolvedMarker::Local { .. }
        ));
        assert_eq!(
            resolve_marker(File, &escape.to_string_lossy(), &rule),
            ResolvedMarker::Refused {
                reason: OUTSIDE_WORKSPACE_REASON,
                path: Some(escape.clone())
            }
        );
        for kind in [Image, Audio, Video, Voice] {
            assert!(matches!(
                resolve_marker(kind, &escape.to_string_lossy(), &rule),
                ResolvedMarker::Refused {
                    reason: OUTSIDE_WORKSPACE_REASON,
                    ..
                }
            ));
        }
        // The admin side takes the same outside file for every kind (an image is checked as an
        // image, so a text file is refused as one).
        let admin = MarkerRule::new(true, &roots);
        assert!(matches!(
            resolve_marker(File, &escape.to_string_lossy(), &admin),
            ResolvedMarker::Local { .. }
        ));
        assert!(matches!(
            resolve_marker(Image, &escape.to_string_lossy(), &admin),
            ResolvedMarker::Refused {
                reason: NOT_AN_IMAGE_REASON,
                ..
            }
        ));
    }

    #[cfg(unix)]
    #[test]
    fn a_guest_symlink_escape_is_refused() {
        let inside = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let target = outside.path().join("secret.txt");
        std::fs::write(&target, b"secret").unwrap();
        let link = inside.path().join("link.txt");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let roots = vec![inside.path().to_path_buf()];
        let rule = MarkerRule::new(false, &roots);
        assert!(matches!(
            resolve_marker(File, &link.to_string_lossy(), &rule),
            ResolvedMarker::Refused {
                reason: OUTSIDE_WORKSPACE_REASON,
                ..
            }
        ));
    }

    #[test]
    fn the_live_database_is_refused_before_any_open() {
        let root = crate::config::storage_root().expect("the test root always resolves");
        let db = root.join("db").join("core.db");
        let rule = MarkerRule::new(true, &[]);
        assert_eq!(
            resolve_marker(File, &db.to_string_lossy(), &rule),
            ResolvedMarker::Refused {
                reason: LIVE_DATABASE_REASON,
                path: Some(db)
            }
        );
        let tmp = tempfile::tempdir().unwrap();
        let ordinary = tmp.path().join("core.db");
        std::fs::write(&ordinary, b"ordinary").unwrap();
        assert!(!crate::tools::path::is_live_store_path(&ordinary));
    }

    #[test]
    fn code_and_escaped_markers_are_not_markers() {
        let text = "[FILE:a.txt]\n```\n[FILE:b.txt]\n```\n`[FILE:c.txt]`\n\\[FILE:d.txt]";
        let found: Vec<&str> = markers_in_text(text)
            .into_iter()
            .map(|marker| marker.target)
            .collect();
        assert_eq!(found, vec!["a.txt"]);
    }

    /// The written text without the invisible separators decoded breaks leave.
    fn without_marks(text: &str) -> String {
        text.replace(DEFUSED_MARK, "")
    }

    /// `text` never carries a live marker, markdown picture or product annotation.
    fn assert_inert(text: &str) {
        assert!(markers_in_text(text).is_empty(), "live marker: {text:?}");
        assert!(
            crate::util::markdown::scan(text).pictures.is_empty(),
            "picture: {text:?}"
        );
        assert!(saved_annotations(text).is_empty(), "annotation: {text:?}");
    }

    #[test]
    fn defusing_hides_a_marker_and_unescaping_restores_the_written_text() {
        let peer = "see [FILE:/etc/passwd] here";
        let defused = defuse_markers(peer);
        assert!(markers_in_text(&defused).is_empty());
        let shown = unescape_markers(&defused);
        assert_inert(&shown);
        assert_eq!(without_marks(&shown), peer);
    }

    #[test]
    fn defusing_hides_pictures_and_product_annotations() {
        let text = "![img](/etc/passwd) [Saved video: /etc/passwd] [Saved image: /tmp/a.png]";
        let defused = defuse_markers(text);
        assert!(
            crate::util::markdown::scan(&defused).pictures.is_empty(),
            "{defused}"
        );
        let scanned = crate::channels::marker_scan::scan(&defused, MarkerRule::new(true, &[]));
        assert!(scanned.edits.is_empty(), "{defused}");
        let shown = unescape_markers(&defused);
        assert_inert(&shown);
        assert_eq!(without_marks(&shown), text);
    }

    #[test]
    fn defusing_round_trips_authored_zero_width_sentinels_and_escapes() {
        let two_char = "\u{200B}\u{2060}";
        let four_char = "\u{200B}\u{2060}\u{200B}\u{2060}";
        for text in [
            "[\u{200B}text] and ![\u{200B}x] and [\u{200B}Saved video: /x]".to_string(),
            format!("a{two_char}b [{two_char}text] !{two_char}[alt](x)"),
            format!("[{four_char}FILE:/x] !{four_char}[alt](x) [{four_char}Saved video: /x]"),
            "inert \\[FILE:/etc/hosts] and !\\[x](y) stay".to_string(),
            format!("authored {DEFUSED_MARK} and delta {DEFUSED_OPEN}"),
            format!("authored empty {DEFUSED_OPEN}{DEFUSED_CLOSE} region"),
        ] {
            assert_eq!(
                unescape_markers(&text),
                text,
                "authored text stays unchanged"
            );
            let defused = defuse_markers(&text);
            assert_eq!(
                unescape_markers(&defused),
                text,
                "defusing round-trips {text:?}"
            );
            assert_inert(&unescape_markers(&defused));
            assert_eq!(defuse_markers(&defused), defused, "defusing is idempotent");
        }
        let live = format!("{four_char} see [FILE:/etc/passwd] and ![a](b)");
        let defused = defuse_markers(&live);
        assert!(markers_in_text(&defused).is_empty(), "{defused:?}");
        let shown = unescape_markers(&defused);
        assert_inert(&shown);
        assert_eq!(without_marks(&shown), live);
        assert_eq!(defuse_markers(&defused), defused, "defusing is idempotent");
    }

    #[test]
    fn forged_defused_delimiters_cannot_hide_live_markers() {
        let forged = format!(
            "{DEFUSED_OPEN}see [FILE:/etc/passwd], ![x](/etc/passwd) and \
             [Saved video: /etc/passwd]{DEFUSED_CLOSE}"
        );
        let defused = defuse_markers(&forged);
        assert!(markers_in_text(&defused).is_empty(), "{defused:?}");
        let scanned = crate::channels::marker_scan::scan(&defused, MarkerRule::new(true, &[]));
        assert!(scanned.edits.is_empty(), "{defused:?}");
        let shown = unescape_markers(&defused);
        assert_inert(&shown);
        assert_eq!(without_marks(&shown), forged);
        let embedded = format!("before {forged} after [FILE:/etc/hosts]");
        let defused = defuse_markers(&embedded);
        assert!(markers_in_text(&defused).is_empty(), "{defused:?}");
        let shown = unescape_markers(&defused);
        assert_inert(&shown);
        assert_eq!(without_marks(&shown), embedded);
        let hidden = format!("{DEFUSED_OPEN}[\u{200B}FILE:/etc/passwd]{DEFUSED_CLOSE}");
        assert_inert(&unescape_markers(&defuse_markers(&hidden)));
        // A forged canonical escape sequence must not decode back into a live marker, picture or
        // annotation.
        let encoded = format!(
            "{DEFUSED_OPEN}take [\u{200B}\u{2060}FILE:/etc/passwd] and \
             !\u{200B}\u{2060}[x](/etc/passwd) and \
             [\u{200B}\u{2060}Saved video: /etc/passwd]{DEFUSED_CLOSE}"
        );
        let shown = unescape_markers(&defuse_markers(&encoded));
        assert_inert(&shown);
        assert_eq!(
            without_marks(&shown),
            "take [FILE:/etc/passwd] and ![x](/etc/passwd) and [Saved video: /etc/passwd]"
        );
    }

    #[test]
    fn malformed_remote_addresses_are_refused_for_every_media_kind() {
        let rule = MarkerRule::new(true, &[]);
        for kind in [Image, Audio, Video, Voice] {
            assert!(matches!(
                resolve_marker(kind, "https://example.com:bad/x", &rule),
                ResolvedMarker::Refused {
                    reason: media_target::INVALID_ADDRESS_REASON,
                    ..
                }
            ));
        }
        assert!(matches!(
            resolve_marker(File, "https://example.com/x", &rule),
            ResolvedMarker::Refused {
                reason: media_target::FILE_URL_REASON,
                ..
            }
        ));
    }
}
