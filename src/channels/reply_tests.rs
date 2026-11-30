//! Reply-reference tests: normalization, marker injection and author labels
//! for `channels::reply`.

use super::*;
use crate::channels::{LinkBudget, enrich_links};

#[test]
fn apply_reply_marker_precedes_forwarded_prefix() {
    let reply = ReplyReference::new("alice", "hi");
    let content = "[Forwarded from @bob] hello";
    assert_eq!(
        apply_reply_marker(content, &reply),
        "<reply-to>alice: hi</reply-to>:\n[Forwarded from @bob] hello"
    );
}

/// The real `enrich_links` call below drives the owner's own Chrome session
/// (it opens a `link-enricher-*` tab and leaves the visit in his history),
/// while the assertions only check marker ordering and hold with or without a
/// browser. Run it explicitly with:
///
/// ```sh cargo test marker_injection_follows_link_enrichment -- --ignored --nocapture ```
#[ignore = "drives the owner's real Chrome session to fetch the link; runs only when explicitly invoked"]
#[tokio::test]
async fn marker_injection_follows_link_enrichment() {
    // Mirrors the bin's process_channel_message ordering: enrich first, then
    // apply the marker. The marker never passes through link enrichment
    // (applied only to the enriched pre-marker content), so it stays at the
    // very front of the routed content — before any URL summary prepended by
    // enrichment and before an embedded forward-attribution prefix.
    let reply = ReplyReference::new("alice", "look");
    let original = "[Forwarded from @bob] check https://example.com";
    let enriched = enrich_links(original, &mut LinkBudget::per_message())
        .await
        .to_string();
    let routed = apply_reply_marker(&enriched, &reply);
    assert!(routed.starts_with("<reply-to>alice: look</reply-to>:\n"));
    assert!(
        routed.find("<reply-to>").unwrap() < routed.find("[Forwarded from @bob]").unwrap(),
        "marker must precede the forward-attribution prefix"
    );
}

#[test]
fn agent_author_label_resolves_and_falls_back() {
    assert_eq!(agent_author_label(Some("analyst_3")), "Analyst");
    assert_eq!(agent_author_label(Some("engineer")), "Engineer");
    assert_eq!(agent_author_label(None), "Agent");
    assert_eq!(agent_author_label(Some("stage_comment")), "Agent");
}
