//! Head-side classification of a message body into structured parts: markdown text plus media
//! references. The scan itself is shared with the desktop renderer ([`crate::channels::marker_scan`]),
//! so the head owns the marker-to-part rule and no path ever leaves it.
//!
//! Every marker is judged by the one rule in [`crate::channels::marker_rule`]; a local file is
//! registered as a head media object, a remote address or inline payload keeps its own source, and
//! a marker that cannot be attached becomes its refusal text in the part.

use anyhow::Result;

use super::media;
use super::types::{MediaKind, MediaRef, MediaSource, MessagePart};
use crate::channels::marker_rule::{self, MarkerRule};
use crate::channels::marker_scan::{self, ClassifiedMedia, MarkerReplacement, Resolved};

/// Split a stored display text into its burst parts and classify each one under `rule`.
pub(crate) async fn parts_of(display: &str, rule: MarkerRule<'_>) -> Vec<MessagePart> {
    let mut parts = Vec::new();
    for part in crate::chat::burst_parts(display) {
        let (text, media) = classify_part(part, rule).await;
        parts.push(MessagePart { text, media });
    }
    parts
}

/// Classify one burst part: the markdown text with markers removed, and the media in body order.
async fn classify_part(content: &str, rule: MarkerRule<'_>) -> (String, Vec<MediaRef>) {
    let scanned = marker_scan::scan(content, rule);
    let mut resolved = Vec::with_capacity(scanned.edits.len());
    for edit in scanned.edits {
        let replacement = match edit.replacement {
            MarkerReplacement::Text(text) => Resolved::Text(text),
            MarkerReplacement::Media(media) => {
                let kind = MediaKind::from_marker(media.kind());
                let name = media.name().to_string();
                match resolve_media(media).await {
                    Ok(media) => Resolved::Media(media),
                    Err(error) => {
                        // One bad marker must not fail the whole history or snapshot read.
                        tracing::warn!(%error, "surface: could not register a media marker");
                        Resolved::Text(kind.label_for(&name))
                    }
                }
            }
        };
        resolved.push((edit.range, replacement));
    }
    let (text, media) = marker_scan::apply_edits(&scanned.text, resolved);
    (marker_rule::unescape_markers(&text), media)
}

async fn resolve_media(raw: ClassifiedMedia) -> Result<MediaRef> {
    match raw {
        ClassifiedMedia::Local { path, kind, name } => {
            let kind = MediaKind::from_marker(kind);
            media::register_file(&path, kind, Some(&name), None).await
        }
        ClassifiedMedia::Remote { url, kind, name } => Ok(MediaRef {
            id: String::new(),
            kind: MediaKind::from_marker(kind),
            name,
            mime: media::mime_for_name(&url),
            size: 0,
            modified: 0,
            source: MediaSource::Remote { url },
        }),
        ClassifiedMedia::Inline {
            data_uri,
            kind,
            name,
        } => Ok(MediaRef {
            id: String::new(),
            kind: MediaKind::from_marker(kind),
            name,
            mime: media::mime_for_data_uri(&data_uri),
            size: 0,
            modified: 0,
            source: MediaSource::Inline { data_uri },
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::channels::MediaMarkerKind;

    fn display_rule(roots: &[std::path::PathBuf]) -> MarkerRule<'_> {
        MarkerRule::new(true, roots)
    }

    #[tokio::test]
    async fn saved_annotations_become_media_and_transcriptions_emoji() {
        let tmp = tempfile::tempdir().unwrap();
        let image = tmp.path().join("a.png");
        let clip = tmp.path().join("clip.mp4");
        let note = tmp.path().join("note.mp3");
        std::fs::write(&image, b"png").unwrap();
        std::fs::write(&clip, b"mp4").unwrap();
        std::fs::write(&note, b"mp3").unwrap();
        let text = format!(
            "hello\n\n[Saved image: {}]\n[Saved video: {}] [Saved audio: {}]",
            image.display(),
            clip.display(),
            note.display()
        );
        let scanned = marker_scan::scan(&text, display_rule(&[]));
        let media: Vec<&ClassifiedMedia> = scanned
            .edits
            .iter()
            .filter_map(|edit| match &edit.replacement {
                MarkerReplacement::Media(media) => Some(media),
                MarkerReplacement::Text(_) => None,
            })
            .collect();
        assert_eq!(media.len(), 2);
        assert_eq!(media[0].kind(), MediaMarkerKind::Video);
        assert_eq!(media[0].name(), "clip.mp4");
        assert_eq!(media[1].kind(), MediaMarkerKind::Audio);

        let fenced = format!("```\n[Saved video: {}]\n```", clip.display());
        let scanned = marker_scan::scan(&fenced, display_rule(&[]));
        assert!(scanned.edits.is_empty(), "{fenced}");
        let escaped = format!("inert \\[Saved audio: {}] stays", note.display());
        let scanned = marker_scan::scan(&escaped, display_rule(&[]));
        assert!(scanned.edits.is_empty(), "{escaped}");
        let transcription = marker_scan::scan("[Audio transcription of x]: hi", display_rule(&[]));
        assert_eq!(transcription.text, "🔊 hi");
    }

    #[tokio::test]
    async fn marker_inside_code_stays_text() {
        let scanned = marker_scan::scan("```\n[IMAGE:/tmp/a.png]\n```", display_rule(&[]));
        assert!(scanned.edits.is_empty());
        assert!(scanned.text.contains("[IMAGE:/tmp/a.png]"));
    }

    #[tokio::test]
    async fn a_missing_file_marker_becomes_its_refusal_text() {
        let text = "look [FILE:/nonexistent/gone.pdf]";
        let scanned = marker_scan::scan(text, display_rule(&[]));
        let replaced = scanned
            .edits
            .into_iter()
            .find_map(|edit| match edit.replacement {
                MarkerReplacement::Text(text) => Some(text),
                MarkerReplacement::Media(_) => None,
            })
            .expect("refusal text");
        assert!(
            replaced.contains("Could not send") && replaced.contains("file not found"),
            "{replaced}"
        );
    }
}
