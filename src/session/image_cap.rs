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
//! receives as an image part; a path or link stays text. The count is the same superset the
//! summarisation trigger counts, so counting costs no decode and can only over-count.

use crate::channels::{
    MEDIA_MARKER_RE, MediaMarkerKind, has_media_marker, image_marker_targets, parse_media_marker,
};
use crate::{ChatMessage, ChatRole};
use std::collections::HashSet;

/// Pictures retired per crossing — half the cap. Whole batches, so the retirement point jumps
/// instead of following every new picture and the provider's cached prefix survives.
pub(crate) const RETIRE_BATCH: usize = super::SUMMARIZATION_IMAGE_COUNT / 2;

/// Values of the `[IMAGE:…]` markers in User-role messages — the only role whose markers become
/// provider vision parts, so the only place a picture can be. Paths and links are included; see
/// [`is_data_image_uri`](crate::util::is_data_image_uri). Values are trimmed, so a padded marker
/// and its unpadded form are one picture.
pub(crate) fn user_image_values(messages: &[ChatMessage]) -> impl Iterator<Item = &str> {
    messages
        .iter()
        .filter(|msg| {
            msg.role == ChatRole::User && has_media_marker(&msg.content, MediaMarkerKind::Image)
        })
        .flat_map(|msg| image_marker_targets(&msg.content))
        .map(str::trim)
}

#[must_use]
pub(crate) fn count(messages: &[ChatMessage]) -> usize {
    user_image_values(messages)
        .filter(|value| crate::util::is_data_image_uri(value))
        .count()
}

/// The pictures a request built from these messages would still send, after [`apply`]'s retirement.
pub(crate) fn sent_picture_values(messages: &[ChatMessage]) -> HashSet<String> {
    let pictures: Vec<&str> = user_image_values(messages)
        .filter(|value| crate::util::is_data_image_uri(value))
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
/// newest. The count is derived from `messages` — the exact messages about to be sent.
pub(crate) fn apply(messages: &mut [ChatMessage]) {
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
        if retired < limit && kind == MediaMarkerKind::Image && crate::util::is_data_image_uri(path)
        {
            retired += 1;
            crate::util::data_uri_omitted_note(caps.get_match().as_str())
        } else {
            caps.get_match().as_str().to_string()
        }
    });
    (rewritten.into_owned(), retired)
}

#[cfg(test)]
mod tests {
    use super::{RETIRE_BATCH, apply, count, user_image_values};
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
        apply(&mut messages);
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
            message_id: None,
        });
        apply(&mut messages);
        assert_eq!(count(&messages), total - RETIRE_BATCH);
        let last = messages[messages.len() - 2].content.clone();
        assert_eq!(last, "[IMAGE:/tmp/shot.png] [IMAGE:https://x/y.png]");
        assert_eq!(messages[messages.len() - 1].content, picture(0));
    }

    #[test]
    fn padded_data_uri_markers_are_pictures() {
        let messages = vec![
            ChatMessage::user("[IMAGE: data:image/png;base64,AAAA]"),
            ChatMessage::user("[IMAGE: /tmp/shot.png]"),
        ];
        assert_eq!(count(&messages), 1);
        assert_eq!(
            user_image_values(&messages).collect::<Vec<_>>(),
            ["data:image/png;base64,AAAA", "/tmp/shot.png"]
        );
    }

    #[test]
    fn padded_markers_retire_like_unpadded_ones() {
        let total = SUMMARIZATION_IMAGE_COUNT + 1;
        let mut messages = spread(total);
        messages[0].content = "[IMAGE: data:image/png;base64,00000000]".to_string();
        apply(&mut messages);
        assert_eq!(count(&messages), total - RETIRE_BATCH);
        assert!(messages[0].content.contains("data-uri omitted"));
    }

    /// The retirement point is a batch, not a sliding window, which keeps the provider's cached
    /// prefix.
    #[test]
    fn the_retirement_point_moves_once_per_batch() {
        let mut messages = spread(SUMMARIZATION_IMAGE_COUNT + 1);
        apply(&mut messages);
        assert_eq!(
            count(&messages),
            SUMMARIZATION_IMAGE_COUNT + 1 - RETIRE_BATCH
        );
        let first_retired = messages[0].content.clone();

        let mut total = SUMMARIZATION_IMAGE_COUNT + 1;
        while total < SUMMARIZATION_IMAGE_COUNT + RETIRE_BATCH {
            messages.push(ChatMessage::user(picture(total)));
            total += 1;
            apply(&mut messages);
        }
        assert_eq!(
            count(&messages),
            SUMMARIZATION_IMAGE_COUNT,
            "the request may sit at the cap between retirements"
        );
        assert_eq!(messages[0].content, first_retired, "nothing older moved");

        messages.push(ChatMessage::user(picture(total)));
        apply(&mut messages);
        assert_eq!(
            count(&messages),
            SUMMARIZATION_IMAGE_COUNT + 1 - RETIRE_BATCH,
            "crossing the cap retires the next whole batch"
        );
    }
}
