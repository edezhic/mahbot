//! The picture cap: no request may carry more pictures than the product's one picture number,
//! [`SUMMARIZATION_IMAGE_COUNT`](super::SUMMARIZATION_IMAGE_COUNT), which the 20-distinct-image
//! compaction trigger counts.
//!
//! Every request re-sends the conversation, so pictures accumulate until a provider refuses it. The
//! two request builders that carry history — [`crate::Agent::build_chat_request`] and
//! [`crate::agent::extraction::retry_extract_structured_scoped`] — call [`apply`], which replaces
//! the OLDEST pictures in place with the omission note [`crate::util::strip_data_uris`] uses, a
//! batch at a time: only what is sent is bounded, never the conversation.
//!
//! A picture is an `[IMAGE:data:image/…]` marker in a User-role message — what the provider
//! receives as an image part; a path or link stays text. The prefix gate is the same superset the
//! summarisation trigger counts, so counting costs no decode and can only over-count.

use crate::channels::{MEDIA_MARKER_RE, MediaMarkerKind, has_media_marker, parse_media_marker};
use crate::{ChatMessage, ChatRole};
use std::collections::HashSet;

/// Pictures retired per crossing — half the cap. Whole batches, so the retirement point jumps
/// instead of following every new picture and the provider's cached prefix survives.
pub(crate) const RETIRE_BATCH: usize = super::SUMMARIZATION_IMAGE_COUNT / 2;

/// Values of the `[IMAGE:…]` markers in User-role messages — the only role whose markers become
/// provider vision parts, so the only place a picture can be. Paths and links are included; see
/// [`is_picture`].
pub(crate) fn user_image_values(messages: &[ChatMessage]) -> impl Iterator<Item = &str> {
    messages
        .iter()
        .filter(|msg| {
            msg.role == ChatRole::User && has_media_marker(&msg.content, MediaMarkerKind::Image)
        })
        .flat_map(|msg| {
            MEDIA_MARKER_RE
                .captures_iter(&msg.content)
                .filter_map(|caps| {
                    let (kind, path) = parse_media_marker(&caps);
                    (kind == MediaMarkerKind::Image).then_some(path)
                })
        })
}

#[must_use]
pub(crate) fn count(messages: &[ChatMessage]) -> usize {
    user_image_values(messages)
        .filter(|value| is_picture(value))
        .count()
}

/// The pictures a request built from these messages would still send, after [`apply`]'s retirement.
pub(crate) fn sent_picture_values(messages: &[ChatMessage]) -> HashSet<String> {
    let pictures: Vec<&str> = user_image_values(messages)
        .filter(|value| is_picture(value))
        .collect();
    let retire = if pictures.len() > super::SUMMARIZATION_IMAGE_COUNT {
        retire_count(pictures.len())
    } else {
        0
    };
    pictures
        .into_iter()
        .skip(retire)
        .map(str::to_string)
        .collect()
}

/// Retire the oldest pictures when the request would carry more than the cap, in whole batches of
/// [`RETIRE_BATCH`], leaving at least one batch and at most `SUMMARIZATION_IMAGE_COUNT - 1` of the
/// newest. `known` is the recorded picture count: `Some(n)` at or below the cap skips the walk (the
/// per-round path), `None` counts the messages. That count is a gate, never the authority, so a
/// stale value cannot size a retirement.
pub(crate) fn apply(messages: &mut [ChatMessage], known: Option<usize>) {
    if known.is_some_and(|known| known <= super::SUMMARIZATION_IMAGE_COUNT) {
        return;
    }
    let total = count(messages);
    if total <= super::SUMMARIZATION_IMAGE_COUNT {
        return;
    }
    let mut retire = retire_count(total);
    for message in messages {
        if retire == 0 {
            break;
        }
        if message.role != ChatRole::User
            || !has_media_marker(&message.content, MediaMarkerKind::Image)
        {
            continue;
        }
        let (content, retired) = retire_oldest(&message.content, retire);
        if retired > 0 {
            message.content = content;
            retire -= retired;
        }
    }
}

fn retire_count(total: usize) -> usize {
    let mut retire = RETIRE_BATCH;
    while total - retire >= super::SUMMARIZATION_IMAGE_COUNT {
        retire += RETIRE_BATCH;
    }
    retire
}

/// Replace the oldest `limit` pictures of one message with the omission note.
fn retire_oldest(content: &str, limit: usize) -> (String, usize) {
    let mut retired = 0;
    let rewritten = MEDIA_MARKER_RE.replace_all(content, |caps: &regex::Captures| {
        let (kind, path) = parse_media_marker(caps);
        if retired < limit && kind == MediaMarkerKind::Image && is_picture(path) {
            retired += 1;
            crate::util::data_uri_omitted_note(caps.get_match().as_str())
        } else {
            caps.get_match().as_str().to_string()
        }
    });
    (rewritten.into_owned(), retired)
}

fn is_picture(value: &str) -> bool {
    value.trim().starts_with("data:image/")
}

#[cfg(test)]
mod tests {
    use super::{RETIRE_BATCH, apply, count};
    use crate::session::SUMMARIZATION_IMAGE_COUNT;
    use crate::{ChatMessage, ChatRole};

    /// The marker VALUE (the data URI) of one picture.
    fn value(serial: usize) -> String {
        format!("data:image/png;base64,{serial:0>8}")
    }

    fn picture(serial: usize) -> String {
        format!("[IMAGE:{}]", value(serial))
    }

    fn spread(pictures: usize) -> Vec<ChatMessage> {
        (0..pictures)
            .map(|serial| ChatMessage::user(format!("shot {serial} {}", picture(serial))))
            .collect()
    }

    #[test]
    fn over_the_cap_keeps_the_newest_and_notes_the_rest() {
        let total = SUMMARIZATION_IMAGE_COUNT + 1;
        let mut messages = spread(total);
        apply(&mut messages, Some(total));
        assert_eq!(count(&messages), total - RETIRE_BATCH);
        assert!(messages[total - 1].content.contains(&picture(total - 1)));
        assert!(!messages[0].content.contains("data:image/"));
        assert!(messages[0].content.contains("data-uri omitted"));
    }

    #[test]
    fn paths_links_and_non_user_roles_are_never_retired() {
        let total = SUMMARIZATION_IMAGE_COUNT + 1;
        let mut messages = spread(total);
        messages.push(ChatMessage::user(
            "[IMAGE:/tmp/shot.png] [IMAGE:https://x/y.png]",
        ));
        messages.push(ChatMessage {
            role: ChatRole::Assistant,
            content: picture(0),
            turn_id: None,
            pending_job_id: None,
        });
        apply(&mut messages, None);
        assert_eq!(count(&messages), total - RETIRE_BATCH);
        let last = messages[messages.len() - 2].content.clone();
        assert_eq!(last, "[IMAGE:/tmp/shot.png] [IMAGE:https://x/y.png]");
        assert_eq!(messages[messages.len() - 1].content, picture(0));
    }

    /// The retirement point is a batch, not a sliding window, which keeps the provider's cached
    /// prefix.
    #[test]
    fn the_retirement_point_moves_once_per_batch() {
        let mut messages = spread(SUMMARIZATION_IMAGE_COUNT + 1);
        apply(&mut messages, Some(SUMMARIZATION_IMAGE_COUNT + 1));
        assert_eq!(
            count(&messages),
            SUMMARIZATION_IMAGE_COUNT + 1 - RETIRE_BATCH
        );
        let first_retired = messages[0].content.clone();

        let mut total = SUMMARIZATION_IMAGE_COUNT + 1;
        while total < SUMMARIZATION_IMAGE_COUNT + RETIRE_BATCH {
            messages.push(ChatMessage::user(picture(total)));
            total += 1;
            apply(&mut messages, Some(total));
        }
        assert_eq!(
            count(&messages),
            SUMMARIZATION_IMAGE_COUNT,
            "the request may sit at the cap between retirements"
        );
        assert_eq!(messages[0].content, first_retired, "nothing older moved");

        messages.push(ChatMessage::user(picture(total)));
        apply(&mut messages, Some(total + 1));
        assert_eq!(
            count(&messages),
            SUMMARIZATION_IMAGE_COUNT + 1 - RETIRE_BATCH,
            "crossing the cap retires the next whole batch"
        );
    }
}
