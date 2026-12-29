//! The typed surface between the desktop main page (chat column and ticket sidebar) and the core
//! service, plus the CLI chat/workspace frontends.
//!
//! One description, one set of serializable types: snapshot queries, commands, and a subscription
//! stream. The head owns the single dispatcher over the existing stores and registries; the client
//! reaches it through one [`SurfaceLink`] — today an in-process link dispatching directly to the
//! head and bridging the existing change notifications into the event stream. A network link over
//! the same types can replace it without touching the main page.
//!
//! Media is an object on the head addressed by an id (kind, name, mime, size), never a path: the
//! client uploads and fetches bytes by that id, and messages in both directions carry structured
//! parts with media references only.

pub(crate) mod event;
pub(crate) mod head;
pub(crate) mod link;
pub(crate) mod media;
pub(crate) mod parts;
pub(crate) mod request;
pub(crate) mod types;
pub(crate) use event::{
    BoardSnapshot, ChatSnapshot, SubscriptionRequest, SubscriptionTopic, SurfaceEvent,
    SurfaceEventStream, SurfaceSnapshot, SurfaceSubscription,
};
pub(crate) use link::link;
pub(crate) use request::{Identity, SurfaceOp, SurfaceRequest, SurfaceResponse};
pub(crate) use types::{
    ActiveAgent, BoardFilter, BoardListingEntry, ChatHistoryQuery, ChatMessage, ChatSendOutcome,
    ChatSendPart, ChatSendRequest, ChatSendScope, ChatState, CommitDiffFile, CommitStats,
    MediaKind, MediaRef, MediaSource, MediaUpload, MessagePart, Ticket, TicketPhase, UpdateOrigin,
    UpdateOutcome, VoiceAvailability,
};
/// `Vec<u8>` as a base64 string on the wire: a media payload is a string, not a JSON number array.
pub(crate) mod base64_bytes {
    use serde::{Deserialize, Deserializer, Serializer};
    pub(crate) fn serialize<S: Serializer>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&crate::util::base64_encode(bytes))
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<u8>, D::Error> {
        let text = String::deserialize(deserializer)?;
        crate::util::base64_decode(&text)
            .ok_or_else(|| serde::de::Error::custom("invalid base64 payload"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round_trip<T: serde::Serialize + serde::de::DeserializeOwned>(value: &T) -> T {
        let json = serde_json::to_string(value).expect("serialize");
        serde_json::from_str(&json).expect("deserialize")
    }

    #[test]
    fn surface_types_round_trip_through_json() {
        let media = MediaRef {
            id: "m1".to_string(),
            kind: MediaKind::File,
            name: "note.txt".to_string(),
            mime: Some("text/plain".to_string()),
            size: 3,
            modified: 0,
            source: MediaSource::Head,
        };
        let message = ChatMessage {
            id: 7,
            direction: crate::ChatDirection::User,
            role: None,
            created_at: "2026-01-01T00:00:00Z".to_string(),
            finished_at: None,
            channel: "gui".to_string(),
            status: "queued".to_string(),
            reply_to: Some(3),
            thread: 3,
            parts: vec![MessagePart {
                text: "hi".to_string(),
                media: vec![media.clone()],
            }],
        };
        let request = SurfaceRequest {
            identity: Identity::admin(),
            op: SurfaceOp::ChatSend(ChatSendRequest {
                parts: vec![ChatSendPart {
                    text: "hi".to_string(),
                    media: vec![media.clone()],
                    ..ChatSendPart::default()
                }],
                reply_to: None,
                idempotency_key: Some("k".to_string()),
                channel: Some("gui".to_string()),
                correlation: Some("c".to_string()),
                ..ChatSendRequest::default()
            }),
        };
        assert_eq!(round_trip(&request).identity, request.identity);
        let outcome = SurfaceResponse::ChatSend(ChatSendOutcome::Accepted {
            message: message.clone(),
            correlation: Some("c".to_string()),
            duplicate: false,
            resync: false,
            notices: Vec::new(),
        });
        let json = serde_json::to_value(&outcome).expect("response json");
        assert_eq!(json["response"], "chat_send");
        assert_eq!(json["outcome"], "accepted");
        let back: SurfaceResponse = serde_json::from_value(json).expect("response back");
        assert!(matches!(back, SurfaceResponse::ChatSend(_)));

        let upload = SurfaceOp::MediaUpload(MediaUpload {
            kind: MediaKind::Image,
            name: "a.png".to_string(),
            mime: None,
            bytes: vec![1, 2, 3],
        });
        let json = serde_json::to_value(&upload).expect("upload json");
        let back: SurfaceOp = serde_json::from_value(json).expect("upload back");
        assert!(matches!(back, SurfaceOp::MediaUpload(_)));

        let event = SurfaceEvent::ChatMessage {
            message,
            correlation: Some("c".to_string()),
        };
        let back: SurfaceEvent = round_trip(&event);
        assert!(matches!(back, SurfaceEvent::ChatMessage { .. }));

        let status = SurfaceEvent::ChatMessageStatus {
            message_id: 7,
            status: "failed".to_string(),
        };
        let back: SurfaceEvent = round_trip(&status);
        assert!(matches!(back, SurfaceEvent::ChatMessageStatus { .. }));

        let board = SurfaceEvent::TicketUpserted {
            ticket: crate::util::test::TicketFixture::new("ws-1", TicketPhase::Queued).build(),
        };
        let back: SurfaceEvent = round_trip(&board);
        assert!(matches!(back, SurfaceEvent::TicketUpserted { .. }));
    }
}
