//! Nightly memory inventory: ask each account's Assistant to tidy a memory file or notes folder
//! that has grown past its tidy trigger — memory well below the ceiling where the render starts
//! cutting it, notes past the file-count threshold.
//!
//! At most one ask per account per local day, recorded in the same transaction as the pending
//! notice so a crash neither asks twice nor loses an ask.

use std::time::Duration;

use chrono::Timelike;
use tracing::{debug, info, warn};

const INVENTORY_HOUR: u32 = 3;

/// The product's half-hour nightly tick; the window is an hour wide.
const TICK: Duration = Duration::from_mins(30);

/// Grace for a turn to appear before an idle assistant counts as finished.
const TURN_START_WAIT: Duration = Duration::from_secs(30);

/// Hard bound on one queued turn; past it the pass moves on.
const TURN_WAIT: Duration = Duration::from_mins(10);

const TURN_POLL: Duration = Duration::from_secs(5);

/// Why the nightly inventory reminder fired.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reason {
    Memory,
    Notes,
    Both,
}

impl Reason {
    /// Memory is due past [`crate::prompt::MEMORY_TIDY_TRIGGER_CHARS`] characters, notes past
    /// [`crate::personal_notes::NOTES_TIDY_TRIGGER_FILES`] files.
    fn due(memory: &str, note_files: usize) -> Option<Self> {
        match (
            crate::prompt::memory_tidy_due(memory),
            crate::personal_notes::tidy_due(note_files),
        ) {
            (true, true) => Some(Self::Both),
            (true, false) => Some(Self::Memory),
            (false, true) => Some(Self::Notes),
            (false, false) => None,
        }
    }
}

pub async fn run_memory_inventory_loop() {
    loop {
        if !crate::shutdown::sleep_or_shutdown_or_drain(TICK).await {
            break;
        }
        if chrono::Local::now().hour() != INVENTORY_HOUR || !crate::config::assistant_can_run() {
            continue;
        }
        inventory_pass().await;
    }
}

async fn inventory_pass() {
    let Some(store) = crate::users::USER_STORE.get() else {
        warn!("Memory inventory: USER_STORE not initialized — skipping this night");
        return;
    };
    let accounts = match store.list_users().await {
        Ok(accounts) => accounts,
        Err(e) => {
            warn!(error = %e, "Memory inventory: failed to list accounts");
            return;
        }
    };

    let today = chrono::Local::now().format("%Y-%m-%d").to_string();
    for entry in accounts {
        let user = entry.record.name;
        let asked_today = match store.memory_inventory_day(&user).await {
            Ok(day) => day.as_deref() == Some(today.as_str()),
            Err(e) => {
                // Without the record the at-most-once promise cannot be kept.
                warn!(user = %user, error = %e, "Memory inventory: failed to read the last asked day");
                continue;
            }
        };
        if asked_today {
            continue;
        }

        let memory = read_memory(&user).await;
        let memory = memory.trim();
        let root = crate::users::personal_workspace_path(&user);
        let note_files = tokio::task::spawn_blocking(move || crate::personal_notes::count(&root))
            .await
            .unwrap_or(0);
        let Some(reason) = Reason::due(memory, note_files) else {
            continue;
        };

        let agent_id = crate::address::AgentAddress::assistant(&user).id();
        let job = match crate::agent::message_router::commit_assistant_notice(
            &store.conn,
            &agent_id,
            &user,
            notice(memory, note_files, reason),
            async |tx| crate::users::set_memory_inventory_day_in_tx(tx, &user, &today).await,
        )
        .await
        {
            Ok(job) => job,
            Err(e) => {
                warn!(user = %user, error = %e, "Memory inventory: failed to record the day — not asking");
                continue;
            }
        };
        info!(
            user = %user,
            chars = memory.chars().count(),
            note_files,
            "Memory inventory: asking the assistant to tidy its memory and notes"
        );
        crate::agent::message_router::route_persisted_notice(&agent_id, job);
        if !wait_for_turn(&agent_id).await {
            return;
        }
    }
}

/// Missing or unreadable `MEMORY.md` is empty, so a notes-driven reminder still fires.
async fn read_memory(user: &str) -> String {
    let path = crate::users::personal_workspace_path(user).join(crate::prompt::MEMORY_FILE);
    tokio::fs::read_to_string(path).await.unwrap_or_default()
}

/// The notice for `reason`, trimmed `memory` and `note_files`: the asset's sections are the
/// memory-whole opening, memory-cut opening, notes-only opening, both-whole opening, both-cut
/// opening and the shared body.
fn notice(memory: &str, note_files: usize, reason: Reason) -> String {
    let memory = memory.trim();
    let sections = crate::prompt::load_prompt_sections("memory_inventory_notice.md");
    let opening_index = match (reason, crate::prompt::memory_renders_whole(memory)) {
        (Reason::Memory, true) => 0,
        (Reason::Memory, false) => 1,
        (Reason::Notes, _) => 2,
        (Reason::Both, true) => 3,
        (Reason::Both, false) => 4,
    };
    let opening = sections.get(opening_index);
    let body = sections.get(5);
    crate::prompt::substitute(
        &format!(
            "{}\n\n{}",
            opening.map_or("", String::as_str),
            body.map_or("", String::as_str)
        ),
        &[
            ("{{memory_chars}}", &memory.chars().count().to_string()),
            (
                "{{ceiling_chars}}",
                &crate::prompt::MAX_MEMORY_FILE_CHARS.to_string(),
            ),
            ("{{note_count}}", &note_files.to_string()),
        ],
    )
}

/// Wait for the assistant's queued turn, so accounts are asked one at a time; `false` means
/// shutdown or drain.
async fn wait_for_turn(agent_id: &str) -> bool {
    let started = tokio::time::Instant::now();
    let mut running = false;
    let mut idle_polls = 0;
    loop {
        if !crate::shutdown::sleep_or_shutdown_or_drain(TURN_POLL).await {
            return false;
        }
        if crate::agent::registry::AGENT_REGISTRY.contains(agent_id) {
            running = true;
            idle_polls = 0;
        } else {
            idle_polls += 1;
            if idle_polls >= 2 && (running || started.elapsed() >= TURN_START_WAIT) {
                return true;
            }
        }
        if started.elapsed() >= TURN_WAIT {
            debug!(
                agent_id,
                "Memory inventory: turn is still running — moving on"
            );
            return true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_trigger_fires_on_either_condition() {
        let at = "a".repeat(crate::prompt::MEMORY_TIDY_TRIGGER_CHARS);
        let over = "a".repeat(crate::prompt::MEMORY_TIDY_TRIGGER_CHARS + 1);
        assert_eq!(Reason::due(&at, 10), None);
        assert_eq!(Reason::due(&over, 10), Some(Reason::Memory));
        assert_eq!(Reason::due(&at, 11), Some(Reason::Notes));
        assert_eq!(Reason::due(&over, 11), Some(Reason::Both));
        assert_eq!(Reason::due("", 10), None);
    }

    #[test]
    fn the_notice_tells_the_truth_for_each_regime() {
        let whole = notice(&"a".repeat(15_000), 0, Reason::Memory);
        assert!(whole.contains("15000 characters"), "{whole}");
        assert!(whole.contains("still reaches you whole"), "{whole}");
        assert!(whole.contains("20000"), "{whole}");
        assert!(whole.contains("memory has grown"), "{whole}");
        assert!(!whole.contains("only its first"), "{whole}");

        // The render's own boundary: 20,000 still whole, 20,001 cut.
        assert!(notice(&"a".repeat(20_000), 0, Reason::Memory).contains("still reaches you whole"));
        assert!(notice(&"a".repeat(20_001), 0, Reason::Memory).contains("only its first 20000"));

        let cut = notice(&"a".repeat(25_000), 0, Reason::Memory);
        assert!(cut.contains("25000 characters"), "{cut}");
        assert!(cut.contains("only its first 20000"), "{cut}");
        assert!(cut.contains("`read`"), "{cut}");
        assert!(!cut.contains("still reaches you whole"), "{cut}");
    }

    #[test]
    fn a_notes_only_notice_does_not_assume_memory_exists() {
        let notes = notice("", 11, Reason::Notes);
        assert!(notes.contains("11"), "{notes}");
        assert!(notes.contains("notes/"), "{notes}");
        assert!(notes.contains("too many notes"), "{notes}");
        assert!(notes.contains("review what is still relevant"), "{notes}");
        assert!(notes.contains("no target length"), "{notes}");
        assert!(notes.contains("call `sleep`"), "{notes}");
        assert!(!notes.contains("memory file holds"), "{notes}");
        assert!(!notes.contains("MEMORY.md"), "{notes}");
    }

    #[test]
    fn a_both_notice_names_both_triggers() {
        let both = notice(&"a".repeat(15_000), 12, Reason::Both);
        assert!(both.contains("15000 characters"), "{both}");
        assert!(both.contains("still reaches you whole"), "{both}");
        assert!(both.contains("12"), "{both}");
        assert!(both.contains("memory has grown"), "{both}");
        assert!(both.contains("too many notes"), "{both}");

        let cut = notice(&"a".repeat(20_001), 12, Reason::Both);
        assert!(cut.contains("only its first 20000"), "{cut}");
        assert!(cut.contains("memory has grown"), "{cut}");
        assert!(cut.contains("too many notes"), "{cut}");
    }

    #[test]
    fn the_body_is_shared_and_ends_with_sleep() {
        let body = notice(&"a".repeat(15_000), 0, Reason::Memory);
        assert!(body.contains("no target length"), "{body}");
        assert!(body.contains("call `sleep`"), "{body}");
        assert!(body.ends_with("</memory-inventory-notice>"), "{body}");
    }
}
