//! Reply-reference plumbing: the marker formatting and author labelling the GUI and a transport
//! share. The snippet normalization itself is the shared vocabulary of
//! [`crate::channels::contract`].

use crate::Role;
use crate::channels::ReplyReference;

/// Render the reply marker prefix prepended to a routed message; the trailing colon is intentional.
#[must_use]
fn format_reply_marker(reply: &ReplyReference) -> String {
    format!(
        "<reply-to>{}: {}</reply-to>:\n",
        reply.author, reply.snippet
    )
}

/// Prepend the reply marker to routed content — at the very front, before any
/// `[Forwarded from …]` prefix a transport embeds in `content`.
#[must_use]
pub fn apply_reply_marker(content: &str, reply: &ReplyReference) -> String {
    format!("{}{content}", format_reply_marker(reply))
}

/// Strip a trailing `_<digits>` role suffix (`"analyst_3"` → `"analyst"`): `rsplit_once('_')` where
/// the suffix is all ASCII digits, else unchanged. The one rule the GUI and [`agent_author_label`]
/// share.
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

/// The display label for an agent-role string, `"Agent"` when the role is absent or unparseable.
#[must_use]
pub fn agent_author_label(agent_role: Option<&str>) -> String {
    agent_role
        .map(strip_agent_role_suffix)
        .and_then(|stripped| stripped.parse::<Role>().ok())
        .map_or_else(
            || "Agent".to_string(),
            |role| role.display_label().to_string(),
        )
}

#[cfg(test)]
#[path = "reply_tests.rs"]
mod tests;
