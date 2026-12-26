//! Nightly personal-workspace maintenance reminder: ask each account's Assistant to tidy its
//! personal workspace. The admin is asked every night; a guest only once its memory file or notes
//! folder has grown past its tidy trigger.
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

/// The admin is reminded every night; a guest only past the tidy trigger — memory over
/// [`crate::prompt::MEMORY_TIDY_TRIGGER_CHARS`] characters, notes over
/// [`crate::personal_notes::NOTES_TIDY_TRIGGER_FILES`] files.
fn due(is_admin: bool, memory: &str, note_files: usize) -> bool {
    is_admin
        || crate::prompt::memory_tidy_due(memory)
        || crate::personal_notes::tidy_due(note_files)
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

    let today = crate::usage::local_day();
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

        let is_admin = crate::users::is_admin_name(&user);
        let memory = read_memory(&user).await;
        let memory = memory.trim();
        let root = crate::users::personal_workspace_path(&user);
        let note_files = tokio::task::spawn_blocking(move || crate::personal_notes::count(&root))
            .await
            .unwrap_or(0);
        if !due(is_admin, memory, note_files) {
            continue;
        }

        let conv_id = match crate::db::write_tx(&store.conn, {
            let user = user.clone();
            let today = today.clone();
            let reminder = notice(is_admin);
            move |tx| {
                let user = user.clone();
                let today = today.clone();
                let reminder = reminder.clone();
                Box::pin(async move {
                    let (conv_id, _) =
                        crate::agent_messages::insert_notice_tx(tx, &user, reminder).await?;
                    crate::users::set_memory_inventory_day_in_tx(tx, &user, &today).await?;
                    Ok(conv_id)
                })
            }
        })
        .await
        {
            Ok(conv_id) => conv_id,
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
        crate::agent_messages::wake(&conv_id);
        if !wait_for_turn(&conv_id).await {
            return;
        }
    }
}

/// Missing or unreadable `MEMORY.md` is empty, so a notes-driven reminder still fires.
async fn read_memory(user: &str) -> String {
    let path = crate::users::personal_workspace_path(user).join(crate::prompt::MEMORY_FILE);
    tokio::fs::read_to_string(path).await.unwrap_or_default()
}

/// The reminder text: the asset's first section for the admin, its second for guests.
fn notice(is_admin: bool) -> String {
    let sections =
        crate::prompt::load_prompt_sections("personal_workspace_maintenance_reminder.md");
    sections
        .get(usize::from(!is_admin))
        .cloned()
        .unwrap_or_default()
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
    fn the_admin_is_due_every_night_and_a_guest_only_past_the_trigger() {
        let at = "a".repeat(crate::prompt::MEMORY_TIDY_TRIGGER_CHARS);
        let over = "a".repeat(crate::prompt::MEMORY_TIDY_TRIGGER_CHARS + 1);
        assert!(due(true, "", 0));
        assert!(!due(false, &at, 10));
        assert!(due(false, &over, 10));
        assert!(due(false, &at, 11));
        assert!(due(false, &over, 11));
    }

    #[test]
    fn each_notice_has_its_own_text_and_tag() {
        let admin = notice(true);
        assert!(
            admin.starts_with("<personal-workspace-maintenance-reminder>"),
            "{admin}"
        );
        assert!(
            admin.ends_with("</personal-workspace-maintenance-reminder>"),
            "{admin}"
        );
        assert!(admin.contains("the nightly reminder"), "{admin}");
        assert!(admin.contains("Custom tools:"), "{admin}");
        assert!(admin.contains("Managed workspaces' plans:"), "{admin}");
        assert!(admin.contains("delete or archive"), "{admin}");
        assert!(admin.contains("call `sleep`"), "{admin}");
        assert!(!admin.contains("{{"), "{admin}");

        let guest = notice(false);
        assert!(
            guest.starts_with("<personal-workspace-maintenance-reminder>"),
            "{guest}"
        );
        assert!(
            guest.ends_with("</personal-workspace-maintenance-reminder>"),
            "{guest}"
        );
        assert!(
            guest.contains("a reminder to maintain your personal workspace"),
            "{guest}"
        );
        assert!(
            guest.contains("Your user has not seen this message"),
            "{guest}"
        );
        assert!(guest.contains("into `archive/`"), "{guest}");
        assert!(guest.contains("call `sleep`"), "{guest}");
        assert!(!guest.contains("Custom tools:"), "{guest}");
        assert!(!guest.contains("Managed workspaces' plans:"), "{guest}");
        assert!(!guest.contains("{{"), "{guest}");
    }
}
