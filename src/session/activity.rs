//! The user-activity line at the head of the admin Assistant's messages, shown only when the
//! location differs from the last one shown.
//!
//! The reference is a `session_metadata` column, so it survives a restart and the first message
//! sets it silently; nothing about activity is logged.

use crate::Role;
use crate::prompt::{load_prompt, substitute};
use crate::user_activity::{self, Location, State};

/// Prepend the state when it differs from the last shown; returns what to record once the message
/// is persisted. Only the admin Assistant is told.
pub(crate) async fn prepend(
    msg: &str,
    agent_id: &str,
    role: &Role,
    is_admin: bool,
) -> (String, Option<Location>) {
    if !is_admin || !matches!(role, Role::Assistant) {
        return (msg.to_string(), None);
    }
    let Some(current) = user_activity::read() else {
        return (msg.to_string(), None);
    };
    let shown = crate::session::store().user_activity(agent_id).await;
    line(shown.as_deref(), current, msg)
}

/// Records the state even without a line.
fn line(shown: Option<&str>, current: State, msg: &str) -> (String, Option<Location>) {
    if shown == Some(current.location.as_str()) {
        return (msg.to_string(), None);
    }
    let content = match shown {
        Some(_) => format!("{}\n\n{msg}", render(current)),
        None => msg.to_string(),
    };
    (content, Some(current.location))
}

fn render(state: State) -> String {
    substitute(
        &load_prompt("context/user_activity.md"),
        &[("{{state}}", state.label())],
    )
}
