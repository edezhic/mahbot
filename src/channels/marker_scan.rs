//! The shared display scan that turns stored body text into marker-free text and ordered media.
//! Both the head's message parts and the desktop renderer classify markers through this one pass
//! under the one rule of [`crate::channels::marker_rule`]; each caller maps a [`ClassifiedMedia`]
//! to its own media type.

use std::ops::Range;
use std::path::PathBuf;

use crate::channels::contract::{MEDIA_MARKER_RE, MediaMarkerKind};
use crate::channels::marker_rule::{self, MarkerRule, ResolvedMarker};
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
/// markdown pictures and `[KIND:…]` markers become text or media edits under `rule`. A marker that
/// cannot be attached becomes its refusal text; a bare word naming no file stays as written.
pub(crate) fn scan(content: &str, rule: MarkerRule<'_>) -> ScannedText {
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
            marker_replacement(MediaMarkerKind::Image, dest, &rule)
                .unwrap_or_else(|| MarkerReplacement::Text(String::new()))
        };
        edits.push(MarkerEdit { range, replacement });
    }
    edits.extend(saved_annotation_edits(&text, &markdown.code, &rule));
    edits.extend(markers_in(&text, &markdown.code, &rule));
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

fn markers_in(text: &str, code: &[Range<usize>], rule: &MarkerRule<'_>) -> Vec<MarkerEdit> {
    marker_rule::markers_in_code(text, code)
        .into_iter()
        .filter_map(|marker| {
            let replacement = marker_replacement(marker.kind, marker.target.trim(), rule)?;
            Some(MarkerEdit {
                range: marker.range,
                replacement,
            })
        })
        .collect()
}

/// The replacement one marker becomes, or `None` when it is prose naming no file (kept as written).
fn marker_replacement(
    kind: MediaMarkerKind,
    target: &str,
    rule: &MarkerRule<'_>,
) -> Option<MarkerReplacement> {
    match marker_rule::resolve_marker(kind, target, rule) {
        ResolvedMarker::Literal => None,
        ResolvedMarker::Local { path, .. } => {
            let name = file_name_or_path(&path.to_string_lossy()).to_string();
            Some(MarkerReplacement::Media(ClassifiedMedia::Local {
                path,
                kind,
                name,
            }))
        }
        ResolvedMarker::Remote { url } => Some(MarkerReplacement::Media(ClassifiedMedia::Remote {
            url,
            kind,
            name: file_name_or_path(target).to_string(),
        })),
        ResolvedMarker::Inline { data_uri } => {
            Some(MarkerReplacement::Media(ClassifiedMedia::Inline {
                data_uri,
                kind,
                name: "image".to_string(),
            }))
        }
        ResolvedMarker::Refused { reason, .. } => Some(MarkerReplacement::Text(
            marker_rule::refusal_text(kind, target, reason),
        )),
    }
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
/// `[IMAGE:…]` marker); video and audio resolve as `[VIDEO:…]`/`[AUDIO:…]` markers under `rule`.
/// An annotation inside code or escaped stays as written.
fn saved_annotation_edits(
    text: &str,
    code: &[Range<usize>],
    rule: &MarkerRule<'_>,
) -> Vec<MarkerEdit> {
    let mut edits = Vec::new();
    for annotation in marker_rule::saved_annotations(text) {
        if code.iter().any(|range| range.contains(&annotation.bracket))
            || marker_rule::is_escaped(text, annotation.bracket)
        {
            continue;
        }
        match annotation.kind {
            None => edits.push(MarkerEdit {
                range: annotation.range,
                replacement: MarkerReplacement::Text(String::new()),
            }),
            Some(kind) => {
                let path = annotation.path.trim();
                if path.is_empty() {
                    continue;
                }
                if let Some(replacement) = marker_replacement(kind, path, rule) {
                    edits.push(MarkerEdit {
                        range: annotation.range,
                        replacement,
                    });
                }
            }
        }
    }
    edits
}

/// What one resolved edit writes: literal text, or a caller's media object.
pub(crate) enum Resolved<T> {
    Text(String),
    Media(T),
}

/// Apply the edits in body order, sorting them by where they begin, and collect the media in walk
/// order.
pub(crate) fn apply_edits<T>(
    text: &str,
    mut edits: Vec<(Range<usize>, Resolved<T>)>,
) -> (String, Vec<T>) {
    edits.sort_by_key(|(range, _)| range.start);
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
