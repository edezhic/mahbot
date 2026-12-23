//! Provider input-image rejection: detection and durable strip.
//!
//! A provider rejecting an input image at its content-inspection stage (OpenRouter HTTP 400
//! `data_inspection_failed`) does so pre-inference, and the rejection is **sticky**: the image
//! stays in the session history and is re-sent every later turn. This module detects it from the
//! retry trail and durably rewrites the most recent User-role message, replacing its image markers
//! with one explanatory phrase (`src/prompt/context/image_rejected.md`); the run then continues its
//! normal loop, with no dedicated retry step.
//!
//! Scope: only the most recent User-role message, and only when the trail holds the provider code
//! AND an image-specific fragment; sticky sessions are not healed retroactively, a later injected
//! message with no image markers means the normal failure path applies, and one that carries an
//! `[IMAGE:` marker is stripped instead.

use crate::channels::{MEDIA_MARKER_RE, MediaMarkerKind, image_marker_targets, parse_media_marker};
use crate::prompt::{load_prompt, substitute};
use crate::retry::RetryExhausted;
use crate::util::INJECTED_IMAGE_TAG;
use crate::{ChatMessage, ChatRole};

const INPUT_INSPECTION_CODE: &str = "data_inspection_failed";

/// Stable core of the image-specific fragment, matched case-insensitively with "image" in the same
/// record — a text rejection lacks it. A provider rephrasing that drops either part silently
/// disables detection.
const INAPPROPRIATE_CONTENT_FRAGMENT: &str = "inappropriate content";

const REASON_FALLBACK: &str = "no specific reason was provided";

const REASON_CAP: usize = 500;

const PHRASE_ASSET: &str = "context/image_rejected.md";

/// The index of the most recent User-role message when the strip should fire (`None` = no strip).
///
/// The **full** trail must hold the code AND the image fragment — usually one record, but scanning
/// all keeps the rule right if a retryable attempt precedes the rejection — and that message must
/// carry an IMAGE marker [`strip_image_markers`] would strip, since the two share one predicate.
#[must_use]
pub(crate) fn detect_input_image_rejection(
    exhausted: &RetryExhausted,
    history: &[ChatMessage],
) -> Option<usize> {
    let trail: Vec<String> = exhausted
        .failures
        .iter()
        .map(|f| f.error_chain.to_lowercase())
        .collect();
    let has_code = trail.iter().any(|t| t.contains(INPUT_INSPECTION_CODE));
    let has_image_fragment = trail
        .iter()
        .any(|t| t.contains(INAPPROPRIATE_CONTENT_FRAGMENT) && t.contains("image"));
    if !has_code || !has_image_fragment {
        return None;
    }
    let idx = history.iter().rposition(|m| m.role == ChatRole::User)?;
    has_image_marker(&history[idx].content).then_some(idx)
}

/// True when the content carries an IMAGE marker [`strip_image_markers`] would strip — the SAME
/// predicate, so a detected rejection always changes the content: a no-change rewrite would report
/// success while the caller's `continue` skips the iteration counter, an unbounded retry loop.
/// This and [`strip_image_markers`] apply the same regex+kind filter — the latter keeps its own
/// capture loop because it needs match positions — so the two cannot drift. Empty `[IMAGE:]` or
/// unclosed `[IMAGE:...` fragments never match, as the provider-layer parser ignores them too.
fn has_image_marker(content: &str) -> bool {
    image_marker_targets(content).next().is_some()
}

/// The provider's reason from the trail: the HttpError display (`{context} API error ({status}):
/// {body}`) whose body is the provider's JSON envelope; extraction prefers `error.message`, then
/// the nested fields. `None` means [`REASON_FALLBACK`].
#[must_use]
pub(crate) fn extract_provider_reason(exhausted: &RetryExhausted) -> Option<String> {
    exhausted
        .failures
        .iter()
        .find_map(|f| reason_from_chain(&f.error_chain))
}

fn reason_from_chain(chain: &str) -> Option<String> {
    // HttpError displays as "{context} API error ({status}): {body}", so the body starts after the
    // first "): " (provider names never contain it).
    let sep = chain.find("): ")?;
    let body = &chain[sep + 3..];
    let body_json = serde_json::from_str::<serde_json::Value>(body).ok()?;
    crate::util::extract_provider_error_detail(&body_json)
}

/// Build the corrected content: every `[IMAGE:...]` marker goes, replaced by one explanatory phrase
/// at the position of the first, with the user's text preserved around it; non-image markers are
/// untouched, and empty `[IMAGE:]` markers do not match. Later markers are deleted, the error not
/// saying which image was rejected, so `see [IMAGE:a] and [IMAGE:b] here` becomes `see <phrase> and
/// here` — the user's text verbatim, with no separator trimming.
#[must_use]
pub(crate) fn strip_image_markers(content: &str, reason: Option<&str>) -> String {
    let reason = reason.unwrap_or(REASON_FALLBACK);
    // Trim trailing punctuation, so a reason ending in "." does not double up against the phrase's.
    let sanitized = crate::util::truncate(reason, REASON_CAP);
    let sanitized = sanitized
        .trim_end_matches(|c: char| c == '.' || c.is_whitespace())
        .to_string();
    let phrase = substitute(
        &load_prompt(PHRASE_ASSET),
        &[("{{reason}}", sanitized.as_str())],
    );

    let mut out = String::with_capacity(content.len() + phrase.len());
    let mut first = true;
    let mut last_end = 0usize;
    for caps in MEDIA_MARKER_RE.captures_iter(content) {
        let (kind, _) = parse_media_marker(&caps);
        if kind != MediaMarkerKind::Image {
            continue;
        }
        let whole = caps.get_match();
        if first {
            let seg = &content[last_end..whole.start()];
            if seg.contains(INJECTED_IMAGE_TAG) {
                let cleaned = seg.replace(INJECTED_IMAGE_TAG, "").trim().to_string();
                out.push_str(&cleaned);
            } else {
                out.push_str(seg);
            }
            out.push_str(&phrase);
            first = false;
        } else {
            out.push_str(&content[last_end..whole.start()]);
        }
        last_end = whole.end();
    }
    out.push_str(&content[last_end..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::retry::{FailureClass, RetryFailureRecord};

    fn trail(error_chain: &str) -> RetryExhausted {
        RetryExhausted::with_last_raw(
            vec![RetryFailureRecord::new_simple(
                FailureClass::InvalidRequest,
                &anyhow::anyhow!("{error_chain}"),
                None,
            )],
            FailureClass::InvalidRequest,
            None,
        )
    }

    const REJECTION_CHAIN: &str = r#"OpenRouter API error (400): {"error":{"message":"Input image data may contain inappropriate content.","code":"data_inspection_failed","type":"invalid_request_error"}}"#;

    #[test]
    fn strip_targets_only_the_most_recent_user_message() {
        let history = vec![
            ChatMessage::system("role description"),
            ChatMessage::user("[IMAGE:/tmp/old.png] old image"),
            ChatMessage::user("a later text-only message"),
        ];
        assert_eq!(
            detect_input_image_rejection(&trail(REJECTION_CHAIN), &history),
            None
        );
        let history = vec![
            ChatMessage::user("[IMAGE:/tmp/old.png] old"),
            ChatMessage::user("[IMAGE:/tmp/new.png] new"),
        ];
        let idx = detect_input_image_rejection(&trail(REJECTION_CHAIN), &history);
        assert_eq!(idx, Some(1));
    }

    #[test]
    fn malformed_or_empty_marker_does_not_trigger_strip() {
        // Pins the gate: both share ONE predicate, so fragments the regex leaves verbatim and
        // non-IMAGE markers must NOT trigger — a no-op rewrite plus the caller's `continue` would
        // form an unbounded retry loop.
        for content in [
            "hello [IMAGE:] world",
            "unclosed [IMAGE:foo",
            "trailing [IMAGE:",
            "[AUDIO:/tmp/sound.mp3] audio-only",
        ] {
            let history = vec![ChatMessage::system("role"), ChatMessage::user(content)];
            assert_eq!(
                detect_input_image_rejection(&trail(REJECTION_CHAIN), &history),
                None,
                "content with no strippable IMAGE marker must not trigger: {content:?}"
            );
        }
    }

    /// Every `[IMAGE:…]` becomes the phrase; the user's text and non-image markers keep their
    /// place.
    #[test]
    fn strip_rewrites_image_markers_and_keeps_the_rest() {
        type Case<'a> = (&'a str, Option<&'a str>, &'a [&'a str], &'a [&'a str]);
        let phrase = "rejected by the provider's content-inspection check";
        let cases: &[Case] = &[
            (
                "see [IMAGE:/tmp/a.png] and [IMAGE:/tmp/b.png] here",
                Some("the image is blocked"),
                &["see ", "and ", "here", phrase, "the image is blocked"],
                &["[IMAGE:"],
            ),
            (
                "[AUDIO:/tmp/sound.mp3] listen and [IMAGE:/tmp/img.png] look",
                None,
                &["[AUDIO:/tmp/sound.mp3]", "listen and", "look", phrase],
                &["[IMAGE:"],
            ),
            (
                "<injected-tool-result-image>\n[IMAGE:data:image/jpeg;base64,abc]",
                Some("blocked"),
                &[phrase],
                &["[IMAGE:", "<injected-tool-result-image>", "\n"],
            ),
        ];
        for (content, reason, present, absent) in cases {
            let out = strip_image_markers(content, *reason);
            for needle in *present {
                assert!(out.contains(needle), "missing {needle:?}: {out}");
            }
            for needle in *absent {
                assert!(!out.contains(needle), "unexpected {needle:?}: {out}");
            }
            assert!(
                !out.starts_with([' ', '\n']),
                "no dangling whitespace before the phrase: {out:?}"
            );
        }
    }
}
