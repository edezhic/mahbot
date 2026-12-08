//! Nightly memory inventory: once a night, per account, ask that account's Assistant to tidy a
//! personal memory file that has grown past the tidy trigger — well below the ceiling at which
//! the render starts cutting it, so the nudge arrives while the memory still reaches the
//! assistant whole.
//!
//! At most one asking per account per local day (the day is recorded BEFORE the ask, so a crash
//! cannot ask twice), and accounts are asked one at a time — each queued turn is awaited before the
//! next account, so the passes never run side by side.

use std::time::Duration;

use chrono::Timelike;
use tracing::{debug, info, warn};

const INVENTORY_HOUR: u32 = 3;

/// Wake interval — the same half-hour tick the product's other nightly work
/// uses. The window is an hour wide, so a running daemon gets one or two ticks
/// inside it and a tick outside it does nothing.
const TICK: Duration = Duration::from_mins(30);

/// How long a turn may take to appear before an idle assistant counts as finished.
const TURN_START_WAIT: Duration = Duration::from_secs(30);

/// Hard bound on one queued turn: past it the pass moves to the next account rather than wait.
const TURN_WAIT: Duration = Duration::from_mins(10);

const TURN_POLL: Duration = Duration::from_secs(5);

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

        let Some(memory) = read_memory(&user).await else {
            continue;
        };
        // The render trims a file section before measuring it, so measure the
        // same text.
        let memory = memory.trim();
        if !crate::prompt::memory_tidy_due(memory) {
            continue;
        }

        if let Err(e) = store.set_memory_inventory_day(&user, &today).await {
            warn!(user = %user, error = %e, "Memory inventory: failed to record the day — not asking");
            continue;
        }

        let agent_id = crate::address::AgentAddress::assistant(&user).id();
        info!(
            user = %user,
            chars = memory.chars().count(),
            "Memory inventory: asking the assistant to tidy its memory"
        );
        crate::agent::message_router::post_assistant_notice(&agent_id, &user, notice(memory));
        if !wait_for_turn(&agent_id).await {
            return;
        }
    }
}

/// The account's memory file text, or `None` when it has none or the file is
/// not readable text — nothing to measure and nothing to ask about.
async fn read_memory(user: &str) -> Option<String> {
    let path = crate::users::personal_workspace_path(user).join(crate::prompt::MEMORY_FILE);
    tokio::fs::read_to_string(path).await.ok()
}

/// The notice for a memory that renders as `memory`. The asset holds three sections in order —
/// the opening for a memory that still renders whole, the opening for one past the ceiling, and
/// the body both share (a test holds it to that). A missing section costs the notice a
/// paragraph, never its delivery.
fn notice(memory: &str) -> String {
    // The render trims a file section before measuring it; measure and count the same text.
    let memory = memory.trim();
    let sections = crate::prompt::load_prompt_sections("memory_inventory_notice.md");
    let opening = if crate::prompt::memory_renders_whole(memory) {
        sections.first()
    } else {
        sections.get(1)
    };
    let body = sections.get(2);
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
        ],
    )
}

/// Wait until the assistant's queued turn is over, so the next account is asked
/// after it rather than beside it. `false` means the product is shutting down or
/// draining and the pass must stop.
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

    /// The asset keeps the shape `notice` reads: two openings and one shared body.
    #[test]
    fn the_notice_asset_has_two_openings_and_one_body() {
        assert_eq!(
            crate::prompt::load_prompt_sections("memory_inventory_notice.md").len(),
            3
        );
    }

    /// The notice states the memory's real size and the regime it is in — whole up to the
    /// ceiling, cut past it — so it never contradicts the truncation marker in the same turn.
    #[test]
    fn the_notice_tells_the_truth_for_each_regime() {
        let whole = notice(&"a".repeat(15_000));
        assert!(whole.contains("15000 characters"), "{whole}");
        assert!(whole.contains("still reaches you whole"), "{whole}");
        assert!(whole.contains("20000"), "{whole}");
        assert!(!whole.contains("only its first"), "{whole}");

        // The boundary is the render's own: 20,000 still whole, 20,001 cut.
        assert!(notice(&"a".repeat(20_000)).contains("still reaches you whole"));
        assert!(notice(&"a".repeat(20_001)).contains("only its first 20000"));

        let cut = notice(&"a".repeat(25_000));
        assert!(cut.contains("25000 characters"), "{cut}");
        assert!(cut.contains("only its first 20000"), "{cut}");
        assert!(cut.contains("`read`"), "{cut}");
        assert!(!cut.contains("still reaches you whole"), "{cut}");
    }
}
