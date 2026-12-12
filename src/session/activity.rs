//! The user-activity line at the head of the admin Assistant's messages: where
//! the user is now, shown only when that differs from what that assistant was
//! last shown ([`prepend`]).
//!
//! The reference is a `session_metadata` column of the session, so it survives a
//! restart and goes with the session when that is cleared; a session's first
//! message sets it silently. The line never travels on its own and nothing about
//! activity is logged — it rides the head of a message that is being sent anyway.

use crate::Role;
use crate::prompt::{load_prompt, substitute};
use crate::user_activity::{self, Location, State};

/// Prepend the current activity state when it differs from the one the admin
/// Assistant was last shown, returning the state to record once the message
/// carrying it is persisted.
///
/// Only the admin Assistant is told: a guest assistant, any other role and a
/// machine that cannot tell never get a line.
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

/// The rule: the line rides the message only when the location moved since the
/// assistant was last shown one, and the state is recorded whenever it is known
/// — silently, without a line, when nothing was shown yet.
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
