//! Marker and author-label tests for `channels::reply`.

use super::*;

#[test]
fn apply_reply_marker_precedes_forwarded_prefix() {
    let reply = ReplyReference::new("alice", "hi");
    let content = "[Forwarded from @bob] hello";
    assert_eq!(
        apply_reply_marker(content, &reply),
        "<reply-to>alice: hi</reply-to>:\n[Forwarded from @bob] hello"
    );
}
