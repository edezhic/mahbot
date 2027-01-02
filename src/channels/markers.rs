//! Outbound media-marker resolution shared by every transport that delivers `[KIND:path]` markers
//! as real attachments: the marker grammar is the contract's, the target rule
//! [`crate::channels::marker_rule`]'s, and the refusals and repairs are recorded in the Issues
//! view through [`Operations`]. A marker that cannot be delivered costs neither the others nor the
//! text, and an accepted marker is stripped from the delivered text.

use crate::channels::contract::media_target::INLINE_PAYLOAD_REASON;
use crate::channels::contract::{MediaMarkerKind, Operations, RefusedMarker};
use crate::channels::marker_rule::{self, MarkerRule, ResolvedMarker};
use crate::util::canonical_or_self;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// One accepted marker: the kind the sender named, the target as it is delivered (a local path
/// or an http(s) address), and the bounded marker text as written, for refusals found after
/// resolution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MarkerAttachment {
    pub(crate) kind: MediaMarkerKind,
    pub(crate) target: String,
    pub(crate) marker: String,
}

/// What one pass over a message's text found: the text left after the accepted and refused markers
/// were stripped, the attachments in marker order, deduplicated by canonical target, the refusals,
/// and whether any marker was resolved or refused (only literal prose markers leave `changed`
/// false).
#[derive(Debug, Default)]
pub(crate) struct ParsedMarkers {
    pub(crate) text: String,
    pub(crate) attachments: Vec<MarkerAttachment>,
    pub(crate) refusals: Vec<RefusedMarker>,
    pub(crate) changed: bool,
}

/// An outbound file over the upload limit. Its text names the limit and nothing else, so it is safe
/// to render.
#[derive(Debug)]
pub(crate) struct UploadTooLarge {
    pub(crate) size: u64,
    pub(crate) max: u64,
}

impl std::fmt::Display for UploadTooLarge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "it is {} MB, larger than the {} MB limit.",
            self.size.div_ceil(1024 * 1024),
            mb(self.max)
        )
    }
}

impl std::error::Error for UploadTooLarge {}

/// The marker text naming a file of `kind`: `[IMAGE:/path]` and so on.
#[must_use]
pub(crate) fn marker_text(kind: MediaMarkerKind, path: &Path) -> String {
    format!("[{}:{}]", kind.token(), path.display())
}

/// The raw text of a message carrying `markers` and `text`: the marker lines, then the text joined
/// as an owner upload's raw text is.
#[must_use]
pub(crate) fn compose_raw_text(markers: &str, text: &str) -> String {
    match (markers.is_empty(), text.is_empty()) {
        (true, _) => text.to_string(),
        (_, true) => markers.to_string(),
        _ => format!("{markers}\n\n{text}"),
    }
}

/// Whole megabytes of `bytes`, the rounded-down figure a refusal quotes.
#[must_use]
pub(crate) fn mb(bytes: u64) -> u64 {
    bytes / (1024 * 1024)
}

/// Record one repair in the Issues view: a delivery from a path the marker did not name is
/// otherwise invisible.
fn record_marker_repair(
    operations: &dyn Operations,
    target: &str,
    repaired: &Path,
    roots: &[PathBuf],
) {
    if let Some(written) = marker_rule::recorded_target(target) {
        operations.record_repaired_marker(&written, repaired, roots);
    }
}

enum MarkerOutcome {
    /// A bare word naming no file — prose explaining the syntax. Kept as written.
    Literal,
    Attach {
        target: String,
        marker: String,
        repair: Option<MarkerRepair>,
    },
    Refuse(RefusedMarker),
}

struct MarkerRepair {
    written: String,
    repaired: PathBuf,
}

/// Resolve one marker for delivery under the shared rule; the destination's own file-size cap is
/// the only extra check.
fn marker_outcome(
    operations: &dyn Operations,
    kind: MediaMarkerKind,
    target: &str,
    rule: &MarkerRule<'_>,
    upload_max: u64,
) -> MarkerOutcome {
    let label = marker_rule::marker_label(kind, target);
    match marker_rule::resolve_marker(kind, target, rule) {
        ResolvedMarker::Literal => MarkerOutcome::Literal,
        ResolvedMarker::Remote { url } => MarkerOutcome::Attach {
            target: url,
            marker: label,
            repair: None,
        },
        ResolvedMarker::Inline { .. } => {
            MarkerOutcome::Refuse(RefusedMarker::new(label, INLINE_PAYLOAD_REASON))
        }
        ResolvedMarker::Local { path, repaired } => {
            if let Some(reason) = size_refusal(&path, upload_max) {
                if let Some(written) = marker_rule::recorded_target(target) {
                    operations.record_refused_marker(&written, &reason, &path, rule.roots);
                }
                return MarkerOutcome::Refuse(RefusedMarker::new(label, reason));
            }
            let repair = repaired.map(|repaired| MarkerRepair {
                written: target.to_string(),
                repaired,
            });
            MarkerOutcome::Attach {
                target: path.to_string_lossy().into_owned(),
                marker: label,
                repair,
            }
        }
        ResolvedMarker::Refused { reason, path } => {
            if let Some(path) = &path
                && let Some(written) = marker_rule::recorded_target(target)
            {
                operations.record_refused_marker(&written, reason, path, rule.roots);
            }
            MarkerOutcome::Refuse(RefusedMarker::new(label, reason))
        }
    }
}

/// The destination's upload refusal for a file over its cap.
fn size_refusal(path: &Path, upload_max: u64) -> Option<String> {
    let size = std::fs::metadata(path).ok()?.len();
    (size > upload_max).then(|| {
        UploadTooLarge {
            size,
            max: upload_max,
        }
        .to_string()
    })
}

/// Parse `[KIND:path]` markers under the shared rule: the text with them removed, the attachments,
/// the refusals. Markers are independent, so one refusal costs neither the others nor the text.
/// Markers inside code are left as written; a local file over `upload_max` is refused.
pub(crate) fn parse_attachment_markers(
    operations: &dyn Operations,
    message: &str,
    rule: &MarkerRule<'_>,
    upload_max: u64,
) -> ParsedMarkers {
    let mut attachments: Vec<MarkerAttachment> = Vec::new();
    let mut refusals: Vec<RefusedMarker> = Vec::new();
    let mut repairs: Vec<MarkerRepair> = Vec::new();
    let mut changed = false;
    let mut cleaned = String::with_capacity(message.len());
    let mut cursor = 0;

    for marker in marker_rule::markers_in_text(message) {
        cleaned.push_str(&message[cursor..marker.range.start]);
        cursor = marker.range.end;
        match marker_outcome(
            operations,
            marker.kind,
            marker.target.trim(),
            rule,
            upload_max,
        ) {
            MarkerOutcome::Literal => cleaned.push_str(&message[marker.range.clone()]),
            MarkerOutcome::Attach {
                target,
                marker: label,
                repair,
            } => {
                changed = true;
                repairs.extend(repair);
                if !already_attached(&attachments, Path::new(&target)) {
                    attachments.push(MarkerAttachment {
                        kind: marker.kind,
                        target,
                        marker: label,
                    });
                }
            }
            MarkerOutcome::Refuse(notice) => {
                changed = true;
                refusals.push(notice);
            }
        }
    }
    cleaned.push_str(&message[cursor..]);

    let mut recorded: HashSet<PathBuf> = HashSet::new();
    for repair in repairs {
        let key = canonical_or_self(&repair.repaired);
        if already_attached(&attachments, &repair.repaired) && recorded.insert(key) {
            record_marker_repair(operations, &repair.written, &repair.repaired, rule.roots);
        }
    }

    ParsedMarkers {
        text: cleaned.trim().to_string(),
        attachments,
        refusals,
        changed,
    }
}

/// Whether this message already delivers `target`, compared on the file.
fn already_attached(attachments: &[MarkerAttachment], target: &Path) -> bool {
    let key = canonical_or_self(target);
    attachments
        .iter()
        .any(|attachment| canonical_or_self(Path::new(&attachment.target)) == key)
}
