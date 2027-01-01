//! Outbound media-marker resolution shared by every transport that delivers `[KIND:path]` markers
//! as real attachments: the marker grammar is the contract's, the target rules
//! [`crate::channels::contract::media_target`]'s, and the refusals and repairs are recorded in the
//! Issues view through [`Operations`]. A marker that cannot be delivered costs neither the others
//! nor the text, and an accepted marker is stripped from the delivered text.

use crate::channels::contract::media_target::{self, MarkerTarget};
use crate::channels::contract::{
    MEDIA_MARKER_RE, MediaMarkerKind, Operations, RefusedMarker, Staging, parse_media_marker,
};
use crate::util::{RECORDED_PATH_MAX_CHARS, canonical_or_self, strip_verbatim_prefix, truncate};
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

/// The refusal only a `[FILE:...]` marker produces: the other kinds accept any location on disk.
const OUTSIDE_WORKSPACE_REASON: &str = "it is outside your workspace.";

/// The path a refusal quotes and records, bounded: the target as written, minus what only an
/// address carries; `None` for an inline payload. Computed once, so the note and the Issues row
/// agree.
fn recorded_path(target: &str) -> Option<String> {
    media_target::recordable_target(target).map(|path| truncate(&path, RECORDED_PATH_MAX_CHARS))
}

/// The marker as a refusal quotes it, for a failure found after resolution (a copy, a download).
fn marker_label(kind: MediaMarkerKind, target: &str) -> String {
    match recorded_path(target) {
        Some(written) => format!("[{}:{written}]", kind.token()),
        None => format!("[{}]", kind.token()),
    }
}

/// Record one local marker's refusal in the Issues view — the durable trace of a failed delivery —
/// with the path as written and the reason.
fn record_marker_refusal(
    operations: &dyn Operations,
    written: Option<&str>,
    reason: &str,
    path: &Path,
    file_roots: &[PathBuf],
) {
    let Some(written) = written else {
        return;
    };
    operations.record_refused_marker(written, reason, path, file_roots);
}

/// Record one repair in the Issues view: a delivery from a path the marker did not name is
/// otherwise invisible.
fn record_marker_repair(
    operations: &dyn Operations,
    target: &str,
    repaired: &Path,
    file_roots: &[PathBuf],
) {
    let Some(written) = recorded_path(target) else {
        return;
    };
    operations.record_repaired_marker(&written, repaired, file_roots);
}

/// Resolve an outbound `[FILE:...]` target within its authorizing roots: canonicalized first (so
/// existence is checked before containment), then contained in a root before the directory and
/// size checks, so a path outside a root has neither disclosed. `Err` is why.
fn resolve_file_target(
    staging: &dyn Staging,
    path: &Path,
    file_roots: &[PathBuf],
    upload_max: u64,
) -> Result<PathBuf, String> {
    let refuse = |reason: &str| Err(reason.to_string());

    // Nothing authorizes a local file without a workspace: a relative target never found a root.
    if file_roots.is_empty() {
        return refuse(media_target::NO_WORKSPACE_REASON);
    }

    let roots: Vec<PathBuf> = file_roots
        .iter()
        .map(|root| canonical_or_self(root))
        .collect();

    // Containment precedes the directory and size checks: a path outside the workspace must not
    // have those disclosed.
    let Ok(canonical) = std::fs::canonicalize(path) else {
        return refuse(media_target::FILE_NOT_FOUND_REASON);
    };
    if !staging.contains(&canonical, &roots) {
        return refuse(OUTSIDE_WORKSPACE_REASON);
    }

    let Ok(meta) = std::fs::metadata(&canonical) else {
        return refuse(media_target::FILE_NOT_FOUND_REASON);
    };
    if meta.is_dir() {
        return refuse(media_target::DIRECTORY_REASON);
    }
    if meta.len() > upload_max {
        return Err(UploadTooLarge {
            size: meta.len(),
            max: upload_max,
        }
        .to_string());
    }

    // The plain spelling, not the platform's verbatim form: this becomes `target`.
    Ok(strip_verbatim_prefix(&canonical))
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

fn refused_marker(kind: MediaMarkerKind, written: Option<&str>, reason: &str) -> RefusedMarker {
    let marker = match written {
        Some(written) => format!("[{}:{written}]", kind.token()),
        None => format!("[{}]", kind.token()),
    };
    RefusedMarker::new(marker, reason)
}

/// Only a local target reaches here — an address or a payload is refused without a record.
fn refused(
    operations: &dyn Operations,
    target: &str,
    kind: MediaMarkerKind,
    reason: &str,
    path: &Path,
    file_roots: &[PathBuf],
) -> MarkerOutcome {
    // One bounded, credential-free path is shared by the record and the note, so they name the same
    // path.
    let written = recorded_path(target);
    record_marker_refusal(operations, written.as_deref(), reason, path, file_roots);
    MarkerOutcome::Refuse(refused_marker(kind, written.as_deref(), reason))
}

fn marker_outcome(
    operations: &dyn Operations,
    staging: &dyn Staging,
    marker_kind: MediaMarkerKind,
    target: &str,
    file_roots: &[PathBuf],
    upload_max: u64,
) -> MarkerOutcome {
    let path = match media_target::resolve_marker_target(target, file_roots) {
        MarkerTarget::NotAReference => return MarkerOutcome::Literal,
        MarkerTarget::Inline => {
            return MarkerOutcome::Refuse(refused_marker(
                marker_kind,
                None,
                media_target::INLINE_PAYLOAD_REASON,
            ));
        }
        MarkerTarget::Remote => {
            let written = recorded_path(target);
            return match media_target::remote_marker(marker_kind, target) {
                media_target::RemoteMarker::Refused(reason) => {
                    MarkerOutcome::Refuse(refused_marker(marker_kind, written.as_deref(), reason))
                }
                media_target::RemoteMarker::Deliverable => MarkerOutcome::Attach {
                    target: target.to_string(),
                    marker: marker_label(marker_kind, target),
                    repair: None,
                },
            };
        }
        MarkerTarget::Local(path) => path,
    };

    // A marker whose only defect is a mistyped directory names a file that exists: the repair is
    // the desktop display layer's, applied before the kind's gate so the gate judges the file
    // actually meant.
    let repaired = media_target::repaired_local_target(&path);
    let delivered = repaired.as_deref().unwrap_or(&path);
    let marker = marker_label(marker_kind, target);
    let attach = |delivered_target: String| MarkerOutcome::Attach {
        target: delivered_target,
        marker: marker.clone(),
        repair: repaired.as_ref().map(|repaired| MarkerRepair {
            written: target.to_string(),
            repaired: repaired.clone(),
        }),
    };

    if marker_kind == MediaMarkerKind::File {
        return match resolve_file_target(staging, delivered, file_roots, upload_max) {
            Ok(canonical) => attach(canonical.to_string_lossy().into_owned()),
            Err(reason) => refused(
                operations,
                target,
                marker_kind,
                &reason,
                delivered,
                file_roots,
            ),
        };
    }

    // Only `[FILE:...]` is workspace-confined; the kind's gate still applies. Nothing is decoded
    // here — a local image goes out as a document, so a large valid raster is delivered.
    if let Some(reason) = media_target::local_refusal(marker_kind, delivered) {
        return refused(
            operations,
            target,
            marker_kind,
            reason,
            delivered,
            file_roots,
        );
    }
    attach(delivered.to_string_lossy().into_owned())
}

/// Parse `[KIND:path]` markers: the text with them removed, the attachments, the refusals. Markers
/// are independent, so one refusal costs neither the others nor the text. A local `[FILE:...]`
/// target larger than `upload_max` is refused; the media kinds accept any location on disk.
pub(crate) fn parse_attachment_markers(
    operations: &dyn Operations,
    staging: &dyn Staging,
    message: &str,
    file_roots: &[PathBuf],
    upload_max: u64,
) -> ParsedMarkers {
    let mut attachments: Vec<MarkerAttachment> = Vec::new();
    let mut refusals: Vec<RefusedMarker> = Vec::new();
    let mut repairs: Vec<MarkerRepair> = Vec::new();
    let mut changed = false;

    let cleaned = MEDIA_MARKER_RE
        .replace_all(message, |caps: &regex::Captures| {
            let (marker_kind, path) = parse_media_marker(caps);
            match marker_outcome(
                operations,
                staging,
                marker_kind,
                path.trim(),
                file_roots,
                upload_max,
            ) {
                MarkerOutcome::Literal => caps.get_match().as_str().to_string(),
                MarkerOutcome::Attach {
                    target,
                    marker,
                    repair,
                } => {
                    changed = true;
                    repairs.extend(repair);
                    if !already_attached(&attachments, Path::new(&target)) {
                        attachments.push(MarkerAttachment {
                            kind: marker_kind,
                            target,
                            marker,
                        });
                    }
                    String::new()
                }
                MarkerOutcome::Refuse(notice) => {
                    changed = true;
                    refusals.push(notice);
                    String::new()
                }
            }
        })
        .to_string();

    let mut recorded: HashSet<PathBuf> = HashSet::new();
    for repair in repairs {
        let key = canonical_or_self(&repair.repaired);
        if already_attached(&attachments, &repair.repaired) && recorded.insert(key) {
            record_marker_repair(operations, &repair.written, &repair.repaired, file_roots);
        }
    }

    ParsedMarkers {
        text: cleaned.trim().to_string(),
        attachments,
        refusals,
        changed,
    }
}

/// Whether this message already delivers `target`, compared on the file: `[FILE:…]` carries a
/// canonical path while the media kinds carry the resolved one, so their texts would look like two
/// files.
fn already_attached(attachments: &[MarkerAttachment], target: &Path) -> bool {
    let key = canonical_or_self(target);
    attachments
        .iter()
        .any(|attachment| canonical_or_self(Path::new(&attachment.target)) == key)
}
