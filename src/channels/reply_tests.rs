//! Marker and author-label tests for `channels::reply`.

use super::*;

#[test]
fn reply_marker_precedes_forwarded_prefix() {
    let reply = ReplyReference::new("alice", "hi");
    let content = "[Forwarded from @bob] hello";
    let mut body = reply_marker(&reply);
    body.push_untrusted(content);
    assert_eq!(
        body.plain(),
        "<reply-to>alice: hi</reply-to>:\n[Forwarded from @bob] hello"
    );
    assert_eq!(
        body.segments().last().expect("content").trust,
        crate::util::model_text::Trust::Untrusted
    );
}
