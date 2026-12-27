//! Reply-marker formatting and author labels for the GUI and transports.

use crate::channels::ReplyReference;
use crate::util::ModelText;

/// The reply marker prepended at the very front, ahead of any `[Forwarded from …]` prefix. The
/// wrapper is product grammar (trusted); the author and snippet are untrusted.
#[must_use]
pub fn reply_marker(reply: &ReplyReference) -> ModelText {
    // The trailing colon is intentional.
    let mut marker = ModelText::trusted("<reply-to>");
    marker.push_untrusted(&reply.author);
    marker.push_trusted(": ");
    marker.push_untrusted(&reply.snippet);
    marker.push_trusted("</reply-to>:\n");
    marker
}

/// Strip a trailing `_<digits>` suffix (`"analyst_3"` → `"analyst"`), the rule the GUI shares.
#[must_use]
pub fn strip_agent_role_suffix(agent_role: &str) -> &str {
    agent_role
        .rsplit_once('_')
        .and_then(|(base, suffix)| {
            if suffix.chars().all(|c| c.is_ascii_digit()) {
                Some(base)
            } else {
                None
            }
        })
        .unwrap_or(agent_role)
}

#[cfg(test)]
#[path = "reply_tests.rs"]
mod tests;
