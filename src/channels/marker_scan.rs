//! The shared scan that turns stored body text into marker-free text and ordered media. Both the
//! head's message parts and the desktop renderer classify markers through this one pass under the
//! one rule of [`media_target`]; each caller maps a [`ClassifiedMedia`] to its own media type.

use std::borrow::Cow;
use std::ops::Range;
use std::path::PathBuf;

use crate::channels::contract::media_target::{self, MarkerTarget};
use crate::channels::{MEDIA_MARKER_RE, MediaMarkerKind, parse_media_marker};
use crate::util::file_name_or_path;

/// One classified marker target, before a caller resolves it into its own media type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ClassifiedMedia {
    Local {
        path: PathBuf,
        kind: MediaMarkerKind,
        name: String,
    },
    Remote {
        url: String,
        kind: MediaMarkerKind,
        name: String,
    },
    Inline {
        data_uri: String,
        kind: MediaMarkerKind,
        name: String,
    },
}

impl ClassifiedMedia {
    #[must_use]
    pub(crate) fn kind(&self) -> MediaMarkerKind {
        match self {
            Self::Local { kind, .. } | Self::Remote { kind, .. } | Self::Inline { kind, .. } => {
                *kind
            }
        }
    }

    #[must_use]
    pub(crate) fn name(&self) -> &str {
        match self {
            Self::Local { name, .. } | Self::Remote { name, .. } | Self::Inline { name, .. } => {
                name
            }
        }
    }
}

/// What one edit writes: literal text, or a classified media object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum MarkerReplacement {
    Text(String),
    Media(ClassifiedMedia),
}

pub(crate) struct MarkerEdit {
    pub range: Range<usize>,
    pub replacement: MarkerReplacement,
}

/// A body after transcription replacement, with its edits (saved annotations, markdown pictures and
/// `[KIND:…]` markers) in body order.
pub(crate) struct ScannedText {
    pub text: String,
    pub edits: Vec<MarkerEdit>,
}

/// Scan one stored body: transcription annotations become their emoji, then saved annotations,
/// markdown pictures and `[KIND:…]` markers become text or media edits. Relative targets resolve
/// against the roots in order.
pub(crate) fn scan(content: &str, roots: &[PathBuf]) -> ScannedText {
    let text = replace_transcription(content);
    if !MEDIA_MARKER_RE.is_match(&text) && !text.contains("![") && !text.contains("[Saved ") {
        return ScannedText {
            text,
            edits: Vec::new(),
        };
    }
    let markdown = crate::util::markdown::scan(&text);
    let mut edits = Vec::new();
    for (range, dest) in markdown.pictures {
        let dest = dest.trim();
        let replacement = if dest.is_empty() {
            MarkerReplacement::Text(String::new())
        } else {
            classify_marker(MediaMarkerKind::Image, dest, roots, true)
                .unwrap_or_else(|| MarkerReplacement::Text(String::new()))
        };
        edits.push(MarkerEdit { range, replacement });
    }
    edits.extend(saved_annotation_edits(&text));
    edits.extend(markers_in(&text, &markdown.code, roots, true));
    edits.sort_by_key(|edit| edit.range.start);
    let mut deduped: Vec<MarkerEdit> = Vec::with_capacity(edits.len());
    let mut end = 0usize;
    for edit in edits {
        if edit.range.start < end {
            continue;
        }
        end = edit.range.end;
        deduped.push(edit);
    }
    ScannedText {
        text,
        edits: deduped,
    }
}

/// Classify the `[KIND:…]` markers in `text` outside markdown code under the module's one rule,
/// in body order. Unlike the display scan, a missing local target is not repaired to a similarly
/// named sibling: an explicit upload path must name the file it means.
pub(crate) fn scan_markers(text: &str, roots: &[PathBuf]) -> Vec<MarkerEdit> {
    let code = crate::util::markdown::scan(text).code;
    markers_in(text, &code, roots, false)
}

fn markers_in(
    text: &str,
    code: &[Range<usize>],
    roots: &[PathBuf],
    repair: bool,
) -> Vec<MarkerEdit> {
    let mut edits = Vec::new();
    for caps in MEDIA_MARKER_RE.captures_iter(text) {
        let whole = caps.get_match();
        if code.iter().any(|range| range.contains(&whole.start())) {
            continue;
        }
        let (kind, target) = parse_media_marker(&caps);
        if let Some(replacement) = classify_marker(kind, target, roots, repair) {
            edits.push(MarkerEdit {
                range: whole.range(),
                replacement,
            });
        }
    }
    edits
}

/// `[Audio transcription of …]` → 🔊, `[Video transcription of …]` → 🎬. Only rows persisted before
/// media understanding reached the timeline carry them, so they stay rendered rather than raw.
fn replace_transcription(s: &str) -> String {
    static RE: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"\[(Audio|Video) transcription of [^\]]+\]:\s*")
            .expect("transcription regex must compile")
    });
    RE.replace_all(s, |caps: &regex::Captures| {
        match caps.get(1).map(|m| m.as_str()) {
            Some("Audio") => "🔊 ",
            _ => "🎬 ",
        }
    })
    .to_string()
}

/// The `[Saved <kind>: path]` upload annotations from the channel enrichment layer — **not**
/// `[KIND:path]` markers. `[Saved image: path]` is stripped (the image renders from its
/// `[IMAGE:…]` marker) while video and audio become media objects of their kind.
fn saved_annotation_edits(text: &str) -> Vec<MarkerEdit> {
    static SAVED_IMAGE_RE: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"\n*\[Saved image: [^\]]*\]")
            .expect("saved image annotation regex must compile")
    });
    static SAVED_MEDIA_RE: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"\[Saved (video|audio): ([^\]]*)\]")
            .expect("saved media annotation regex must compile")
    });
    let mut edits = Vec::new();
    for found in SAVED_IMAGE_RE.find_iter(text) {
        edits.push(MarkerEdit {
            range: found.range(),
            replacement: MarkerReplacement::Text(String::new()),
        });
    }
    for caps in SAVED_MEDIA_RE.captures_iter(text) {
        let whole = caps.get_match();
        let kind = match caps.get(1).map(|m| m.as_str()) {
            Some("video") => MediaMarkerKind::Video,
            _ => MediaMarkerKind::Audio,
        };
        let path = caps.get(2).map_or("", |m| m.as_str()).trim();
        if path.is_empty() {
            continue;
        }
        edits.push(MarkerEdit {
            range: whole.range(),
            replacement: MarkerReplacement::Media(ClassifiedMedia::Local {
                path: PathBuf::from(path),
                kind,
                name: file_name_or_path(path).to_string(),
            }),
        });
    }
    edits
}

/// The replacement one marker becomes under the module's one rule.
fn classify_marker(
    kind: MediaMarkerKind,
    target: &str,
    roots: &[PathBuf],
    repair: bool,
) -> Option<MarkerReplacement> {
    let target = referenced_target(target)?;
    match media_target::resolve_marker_target(&target, roots) {
        MarkerTarget::NotAReference => None,
        MarkerTarget::Inline => Some(match kind {
            MediaMarkerKind::Image => MarkerReplacement::Media(ClassifiedMedia::Inline {
                data_uri: target.to_string(),
                kind,
                name: "image".to_string(),
            }),
            MediaMarkerKind::Audio
            | MediaMarkerKind::Video
            | MediaMarkerKind::Voice
            | MediaMarkerKind::File => {
                MarkerReplacement::Text(media_target::inline_marker_refusal(kind))
            }
        }),
        MarkerTarget::Remote => Some(match media_target::remote_marker(kind, &target) {
            media_target::RemoteMarker::Refused(reason) => {
                MarkerReplacement::Text(media_target::marker_refusal_for(&target, reason))
            }
            media_target::RemoteMarker::Deliverable => {
                MarkerReplacement::Media(ClassifiedMedia::Remote {
                    url: target.to_string(),
                    kind,
                    name: file_name_or_path(&target).to_string(),
                })
            }
        }),
        MarkerTarget::Local(path) => {
            // The one repair delivery applies too, so a repaired marker shows the file it meant.
            let path = if repair {
                media_target::repaired_local_target(&path).unwrap_or(path)
            } else {
                path
            };
            Some(MarkerReplacement::Media(ClassifiedMedia::Local {
                path,
                kind,
                name: file_name_or_path(&target).to_string(),
            }))
        }
    }
}

/// The target as this layer classifies it, or `None` when it names no reference: a scheme-written
/// target is the address it spells, never a path, and a malformed address names nothing.
fn referenced_target(target: &str) -> Option<Cow<'_, str>> {
    let target = target.trim();
    if target.is_empty() {
        return None;
    }
    let Some(scheme) = scheme_of(target) else {
        return Some(Cow::Borrowed(target));
    };
    let canonical = if scheme.chars().any(|c| c.is_ascii_uppercase()) {
        let rest = &target[scheme.len() + 3..];
        Cow::Owned(format!("{}://{rest}", scheme.to_ascii_lowercase()))
    } else {
        Cow::Borrowed(target)
    };
    media_target::is_valid_remote_url(&canonical).then_some(canonical)
}

/// The scheme `target` is written with, if it is RFC-valid, so a `data:` payload holding `://` is
/// not one.
fn scheme_of(target: &str) -> Option<&str> {
    let (scheme, _) = target.split_once("://")?;
    let mut chars = scheme.chars();
    (chars.next()?.is_ascii_alphabetic()
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.')))
    .then_some(scheme)
}

/// What one resolved edit writes: literal text, or a caller's media object.
pub(crate) enum Resolved<T> {
    Text(String),
    Media(T),
}

/// Apply the edits, sorted by where they begin, and collect the media in walk order.
pub(crate) fn apply_edits<T>(
    text: &str,
    edits: Vec<(Range<usize>, Resolved<T>)>,
) -> (String, Vec<T>) {
    let mut out = String::with_capacity(text.len());
    let mut media = Vec::new();
    let mut cursor = 0usize;
    let mut edits = edits.into_iter().peekable();
    while let Some((range, replacement)) = edits.next() {
        if range.start < cursor {
            continue;
        }
        match replacement {
            Resolved::Text(replacement) => {
                out.push_str(&text[cursor..range.start]);
                out.push_str(&replacement);
                cursor = range.end;
            }
            Resolved::Media(reference) => {
                let next_start = edits.peek().map(|next| next.0.start);
                let removal = removal_range(text, &range, cursor, next_start);
                out.push_str(&text[cursor..removal.start]);
                cursor = join_after_removal(&mut out, text, removal.end);
                media.push(reference);
            }
        }
    }
    out.push_str(&text[cursor..]);
    (out, media)
}

/// The range an attachment's removal takes out: the picture, or — when the picture is all its line
/// holds, a bullet aside — the whole line including its newline. A line another edit already
/// rewrote (`cursor`) or is about to (`next_start`) keeps its own text.
fn removal_range(
    text: &str,
    range: &Range<usize>,
    cursor: usize,
    next_start: Option<usize>,
) -> Range<usize> {
    let line_start = text[..range.start]
        .rfind('\n')
        .map_or(0, |newline| newline + 1);
    let line_end = text[range.end..]
        .find('\n')
        .map_or(text.len(), |offset| range.end + offset);
    let line_shared = line_start < cursor || next_start.is_some_and(|start| start < line_end);
    let beside = format!(
        "{}{}",
        &text[line_start..range.start],
        &text[range.end..line_end]
    );
    let alone = !line_shared && (beside.trim().is_empty() || only_list_marker(&beside));
    if alone {
        line_start..(line_end + 1).min(text.len())
    } else {
        range.clone()
    }
}

/// Join the text around a removal: a blank line for a paragraph gap, one newline for a line break,
/// a space inside a sentence.
fn join_after_removal(out: &mut String, text: &str, cursor: usize) -> usize {
    let mut newlines = 0;
    let mut opened = false;
    while let Some(&byte) = out.as_bytes().last() {
        if !matches!(byte, b' ' | b'\t' | b'\r' | b'\n') {
            break;
        }
        newlines += usize::from(byte == b'\n');
        opened = true;
        out.pop();
    }
    let after = &text[cursor..];
    let run = after.len() - after.trim_start_matches([' ', '\t', '\r', '\n']).len();
    newlines += after[..run].matches('\n').count();
    let rest = &after[run..];
    match newlines {
        0 => {
            if (opened || run > 0) && !out.is_empty() && !rest.is_empty() {
                out.push(' ');
            }
        }
        1 => out.push('\n'),
        _ => out.push_str("\n\n"),
    }
    cursor + run
}

/// Whether a line is only a list marker (`-`, `*`, `+`, `1.`, `1)`) and whitespace.
fn only_list_marker(line: &str) -> bool {
    let trimmed = line.trim();
    if matches!(trimmed, "-" | "*" | "+") {
        return true;
    }
    trimmed.strip_suffix(['.', ')']).is_some_and(|digits| {
        !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit())
    })
}
