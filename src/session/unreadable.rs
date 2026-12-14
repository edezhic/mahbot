//! The record of a message that arrived and could not be read: the fixed line ([`NOTICE`]) lands in
//! the transcript, and the fact — when, who, of what kind, never any content — reaches the next
//! turn.
//!
//! Both wait for that turn, the conversation's only writer: a row appended from the listener would
//! break a live session's `history[..persisted_len]` mirror in `id` order, and a trailing `system`
//! row would make an interrupted turn look finished to the dead-session recovery. The turn writes
//! the line as a `system` row ahead of its message, in the same transaction.
//!
//! The queue is in memory, bounded per conversation and forgotten when it ends; a restart loses a
//! fact no turn was ever told about.

use std::collections::{HashMap, VecDeque};
use std::sync::{LazyLock, Mutex};

use crate::prompt::{load_prompt, substitute};
use crate::util::UnwrapPoison;

/// The one line the sender and the transcript get: fixed, naming no kind, never the content.
pub(crate) const NOTICE: &str = "MahBot could not read that message.";

/// Facts kept per conversation; past this the oldest is dropped.
const PENDING_PER_CONVERSATION: usize = 64;

/// One unreadable message, as the next turn is told.
struct Fact {
    at: String,
    person: String,
    kind: &'static str,
}

/// Queued facts per conversation, in arrival order.
static PENDING: LazyLock<Mutex<HashMap<String, VecDeque<Fact>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// What a conversation's next turn carries.
pub(crate) struct Pending {
    /// Written ahead of the turn's message.
    pub(crate) lines: Vec<crate::ChatMessage>,
    /// Attached to that message; empty when nothing is queued.
    pub(crate) note: String,
}

/// Whether this row is the fixed line an unreadable message left.
pub(crate) fn is_notice(message: &crate::ChatMessage) -> bool {
    message.role == crate::ChatRole::System && message.content == NOTICE
}

/// Queue an unreadable message for `agent_id`'s next turn; nothing is written here.
pub(crate) fn record(agent_id: &str, person: &str, kind: &'static str) {
    let mut pending = PENDING.lock().unwrap_poison();
    let facts = pending.entry(agent_id.to_string()).or_default();
    facts.push_back(Fact {
        at: crate::session::render_timestamp(),
        person: person.to_string(),
        kind,
    });
    if facts.len() > PENDING_PER_CONVERSATION {
        facts.pop_front();
    }
}

/// Called when a conversation's session ends, so a fact never rides a new conversation's turn.
pub(crate) fn forget(agent_id: &str) {
    PENDING.lock().unwrap_poison().remove(agent_id);
}

/// What the conversation is owed and no turn has written yet, oldest first; the Sessions page shows
/// them.
pub(crate) fn pending_lines(agent_id: &str) -> Vec<crate::ChatMessage> {
    PENDING
        .lock()
        .unwrap_poison()
        .get(agent_id)
        .map(|facts| notice_lines(facts.len()))
        .unwrap_or_default()
}

/// One row per unreadable message.
fn notice_lines(count: usize) -> Vec<crate::ChatMessage> {
    vec![crate::ChatMessage::system(NOTICE); count]
}

/// Take what the conversation has not been told: one row per fact, plus the note.
pub(crate) fn drain(agent_id: &str) -> Pending {
    let Some(facts) = PENDING.lock().unwrap_poison().remove(agent_id) else {
        return Pending {
            lines: Vec::new(),
            note: String::new(),
        };
    };
    let asset = load_prompt("context/unreadable_message.md");
    let note = facts
        .iter()
        .map(|fact| {
            substitute(
                &asset,
                &[
                    ("{{at}}", fact.at.as_str()),
                    ("{{person}}", fact.person.as_str()),
                    ("{{kind}}", fact.kind),
                ],
            )
        })
        .collect::<Vec<_>>()
        .join("\n\n");
    Pending {
        lines: notice_lines(facts.len()),
        note,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_ID: AtomicU64 = AtomicU64::new(0);

    fn unique_key() -> String {
        format!("unreadable{}", TEST_ID.fetch_add(1, Ordering::Relaxed))
    }

    /// A fact is told once: it rides the next turn and the one after carries nothing.
    #[test]
    fn a_recorded_fact_rides_the_next_turn_exactly_once() {
        let agent_id = unique_key();
        record(&agent_id, "Ada", "a picture");

        let pending = drain(&agent_id);
        assert!(
            pending.note.starts_with("<unreadable-message>"),
            "got {:?}",
            pending.note
        );
        assert!(
            pending.note.contains("Ada sent a picture"),
            "got {:?}",
            pending.note
        );
        assert_eq!(pending.lines.len(), 1, "one transcript row per message");
        assert_eq!(pending.lines[0].content, NOTICE);
        assert_eq!(pending.lines[0].role, crate::ChatRole::System);

        let pending = drain(&agent_id);
        assert!(pending.note.is_empty(), "a fact is told once");
        assert!(pending.lines.is_empty());
    }
}
