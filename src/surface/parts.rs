//! Head-side classification of a message body into structured parts: markdown text plus media
//! references. The scan itself is shared with the desktop renderer ([`crate::channels::marker_scan`]),
//! so the head owns the marker-to-part rule and no path ever leaves it.
//!
//! A marker becomes media if and only if its target is a reference — a path, an address or an
//! inline payload, as [`crate::channels::contract::media_target::resolve_marker_target`] classifies
//! it. Prose that merely mentions the syntax stays text. A local file is registered as a head
//! media object; a remote address or inline payload keeps its own source.

use std::path::PathBuf;

use anyhow::Result;

use super::media;
use super::types::{MediaKind, MediaRef, MediaSource, MessagePart};
use crate::channels::marker_scan::{self, ClassifiedMedia, MarkerReplacement, Resolved};

/// Split a stored display text into its burst parts and classify each one. Relative targets resolve
/// against the roots in order; a local file is registered only when contained in one of them.
pub(crate) async fn parts_of(display: &str, roots: &[PathBuf]) -> Vec<MessagePart> {
    let mut parts = Vec::new();
    for part in crate::chat::burst_parts(display) {
        let (text, media) = classify_part(part, roots).await;
        parts.push(MessagePart { text, media });
    }
    parts
}

/// Classify one burst part: the markdown text with markers removed, and the media in body order.
async fn classify_part(content: &str, roots: &[PathBuf]) -> (String, Vec<MediaRef>) {
    let scanned = marker_scan::scan(content, roots);
    let mut resolved = Vec::with_capacity(scanned.edits.len());
    for edit in scanned.edits {
        let replacement = match edit.replacement {
            MarkerReplacement::Text(text) => Resolved::Text(text),
            MarkerReplacement::Media(media) => {
                let kind = MediaKind::from_marker(media.kind());
                let name = media.name().to_string();
                match resolve_media(media, roots).await {
                    Ok(Some(media)) => Resolved::Media(media),
                    Ok(None) => Resolved::Text(kind.label_for(&name)),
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
    marker_scan::apply_edits(&scanned.text, resolved)
}

async fn resolve_media(raw: ClassifiedMedia, roots: &[PathBuf]) -> Result<Option<MediaRef>> {
    match raw {
        ClassifiedMedia::Local { path, kind, name } => {
            let kind = MediaKind::from_marker(kind);
            media::register_local(&path, roots, kind, &name).await
        }
        ClassifiedMedia::Remote { url, kind, name } => Ok(Some(MediaRef {
            id: String::new(),
            kind: MediaKind::from_marker(kind),
            name,
            mime: media::mime_for_name(&url),
            size: 0,
            modified: 0,
            source: MediaSource::Remote { url },
        })),
        ClassifiedMedia::Inline {
            data_uri,
            kind,
            name,
        } => Ok(Some(MediaRef {
            id: String::new(),
            kind: MediaKind::from_marker(kind),
            name,
            mime: media::mime_for_data_uri(&data_uri),
            size: 0,
            modified: 0,
            source: MediaSource::Inline { data_uri },
        })),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::channels::MediaMarkerKind;

    #[test]
    fn saved_annotations_become_media_and_transcriptions_emoji() {
        let text = "hello\n\n[Saved image: /tmp/a.png]\n[Saved video: /tmp/clip.mp4] [Saved audio: /tmp/note.mp3]";
        let scanned = marker_scan::scan(text, &[]);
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
        assert_eq!(media[1].name(), "note.mp3");
        let transcription = marker_scan::scan("[Audio transcription of x]: hi", &[]);
        assert_eq!(transcription.text, "🔊 hi");
    }

    #[test]
    fn marker_inside_code_stays_text() {
        let scanned = marker_scan::scan("```\n[IMAGE:/tmp/a.png]\n```", &[]);
        assert!(scanned.edits.is_empty());
    }
}
