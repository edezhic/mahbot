//! Marker and author-label tests for `channels::reply`.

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

/// Drives the owner's real Chrome session (opens a `link-enricher-*` tab, leaves the visit in his
/// history); the assertions hold either way. Run with `--ignored`.
#[ignore = "drives the owner's real Chrome session to fetch the link; runs only when explicitly invoked"]
#[tokio::test]
async fn marker_injection_follows_link_enrichment() {
    // As in the bin: enrich, then the marker, which must stay ahead of URL summaries and the
    // forward-attribution prefix.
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
