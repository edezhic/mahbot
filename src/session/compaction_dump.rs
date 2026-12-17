//! Compaction spill-dump: the recovery artifact of the messages a summarization compaction deletes.
//! [`crate::session::Session::apply_summary`] keeps only a fresh system prompt, the summary and the
//! retention window; this module writes the rest to a readable `.md` and returns its path.
//!
//! The dump is NOT registered for run-end cleanup (unlike `spill_*` shell files) and no startup
//! purge exists: outside the Assistant the temp cleaner sweeps it a day later. A persist that fails
//! orphans its dump — accepted.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use crate::{ChatMessage, ChatRole, Role};

/// Dump the messages this compaction deletes — their only copy once the persist removes them.
/// Fail-open: any failure logs and returns `None`, so a dump failure never blocks compaction.
pub(crate) async fn dump_deleted_messages(
    agent_id: &str,
    old_history: &[ChatMessage],
    retained_window: &[ChatMessage],
    role: &Role,
    user_name: &str,
) -> Option<PathBuf> {
    let deleted = deleted_conversation_messages(old_history, retained_window);
    if deleted.is_empty() {
        return None;
    }
    let body = render_dump(&deleted);
    let dir = dump_dir(role, user_name).await?;
    let path = next_dump_path(&dir, agent_id).await?;
    if let Err(e) = tokio::fs::write(&path, &body).await {
        tracing::warn!(
            agent_id = %agent_id,
            path = %path.display(),
            error = %e,
            "Failed to write compaction dump — continuing without it"
        );
        return None;
    }
    Some(path)
}

/// Everything `old_history` contributes except the retained window and System messages. Multiset
/// matching: each message consumes the first not-yet-consumed equal one in `retained_window`.
fn deleted_conversation_messages<'a>(
    old_history: &'a [ChatMessage],
    retained_window: &[ChatMessage],
) -> Vec<&'a ChatMessage> {
    let mut consumed = vec![false; retained_window.len()];
    let mut deleted = Vec::new();
    for msg in old_history {
        if msg.role == ChatRole::System {
            continue;
        }
        if let Some(slot) = retained_window
            .iter()
            .zip(&consumed)
            .position(|(retained, &used)| !used && retained == msg)
        {
            consumed[slot] = true;
        } else {
            deleted.push(msg);
        }
    }
    deleted
}

fn render_dump(messages: &[&ChatMessage]) -> String {
    let mut out = String::new();
    for msg in messages {
        let _ = writeln!(out, "=== {} ===", msg.role);
        match super::decode_native_history_message(msg) {
            Some(super::DecodedNativeHistoryMessage::Assistant {
                content,
                tool_calls,
                ..
            }) => {
                // Reasoning is scratch space, not conversation content.
                if let Some(content) = content.filter(|c| !c.is_empty()) {
                    let _ = writeln!(out, "{}", crate::util::strip_data_uris(&content));
                }
                if let Some(calls) = tool_calls {
                    for call in calls {
                        let _ = writeln!(
                            out,
                            "[tool_call {}] {}: {}",
                            call.id,
                            call.name,
                            crate::util::strip_data_uris(&call.arguments.to_string())
                        );
                    }
                }
            }
            Some(super::DecodedNativeHistoryMessage::ToolResult {
                tool_call_id,
                content,
            }) => {
                let _ = writeln!(out, "[result for tool_call {tool_call_id}]");
                let _ = writeln!(out, "{}", crate::util::strip_data_uris(&content));
            }
            None => {
                let _ = writeln!(out, "{}", crate::util::strip_data_uris(&msg.content));
            }
        }
        out.push('\n');
    }
    out.trim_end().to_string()
}

/// The Assistant gets `<personal_workspace>/compactions`, the one location both audiences' read
/// tools can open; every other role gets `<agent_temp_dir>/compaction`. Deliberately not the
/// `spill_*` shape, since a dump outlives its run. `user_name` is validated
/// ([`crate::users::is_valid_personal_user_name`]) and `None` when it fails or the directory cannot
/// be created.
async fn dump_dir(role: &Role, user_name: &str) -> Option<PathBuf> {
    let dir = if matches!(role, Role::Assistant) {
        if !crate::users::is_valid_personal_user_name(user_name) {
            return None;
        }
        crate::users::personal_workspace_path(user_name).join(crate::users::COMPACTIONS_DIR)
    } else {
        crate::tools::shell::agent_temp_dir()?.join("compaction")
    };
    tokio::fs::create_dir_all(&dir).await.ok()?;
    Some(dir)
}

/// `compaction-{sanitized_agent_id}-{seq:03}-{unix_millis}.md`: `seq` counts existing files with
/// the prefix, and the millis keep names unique after a reclaim. `None` on `read_dir` failure.
async fn next_dump_path(dir: &Path, agent_id: &str) -> Option<PathBuf> {
    let sanitized: String = agent_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let prefix = format!("compaction-{sanitized}-");
    let mut existing = tokio::fs::read_dir(dir).await.ok()?;
    let mut count = 0usize;
    while let Ok(Some(entry)) = existing.next_entry().await {
        if entry.file_name().to_string_lossy().starts_with(&prefix) {
            count += 1;
        }
    }
    let millis = chrono::Utc::now().timestamp_millis();
    Some(dir.join(format!("{prefix}{count:03}-{millis}.md")))
}
#[cfg(test)]
mod tests {
    use super::*;

    /// The dump is the window's complement as a MULTISET: older turns only, never the system
    /// prompt.
    #[test]
    fn deleted_set_is_the_window_complement_counted_as_a_multiset() {
        let history = vec![
            ChatMessage::system("fresh system prompt"),
            ChatMessage::user("u1"),
            ChatMessage::assistant("a1"),
            ChatMessage::user("u2"),
            ChatMessage::assistant("a2"),
            ChatMessage::user("u3"),
            ChatMessage::assistant("a3"),
            ChatMessage::user("u4"),
            ChatMessage::assistant("a4"),
        ];
        let retained: Vec<ChatMessage> = history[3..].to_vec();
        let deleted = deleted_conversation_messages(&history, &retained);
        let contents: Vec<&str> = deleted.iter().map(|m| m.content.as_str()).collect();
        // Exactly the older user/assistant turns; system never dumped.
        assert_eq!(contents, vec!["u1", "a1"]);

        let duplicated = vec![
            ChatMessage::system("sys"),
            ChatMessage::user("same text"),
            ChatMessage::user("same text"),
            ChatMessage::assistant("answer"),
        ];
        let cases: [(Vec<ChatMessage>, &[&str]); 2] = [
            (
                vec![ChatMessage::user("same text")],
                &["same text", "answer"],
            ),
            (
                vec![
                    ChatMessage::user("same text"),
                    ChatMessage::user("same text"),
                ],
                &["answer"],
            ),
        ];
        for (retained, expected) in &cases {
            let deleted = deleted_conversation_messages(&duplicated, retained);
            let contents: Vec<&str> = deleted.iter().map(|m| m.content.as_str()).collect();
            assert_eq!(contents, *expected, "one message per retained occurrence");
        }
    }

    /// The Assistant's dump lands in the non-hidden top-level `compactions/` folder of its personal
    /// workspace, created only when a dump is actually written.
    #[tokio::test]
    async fn assistant_dumps_go_to_the_compactions_folder() {
        let user = format!("compaction-dump-test-{}", std::process::id());
        let workspace = crate::users::personal_workspace_path(&user);
        let _ = std::fs::remove_dir_all(&workspace);
        let history = vec![
            ChatMessage::system("sys"),
            ChatMessage::user("old user"),
            ChatMessage::assistant("old answer"),
        ];

        let dump = dump_deleted_messages("agent-a", &history, &[], &Role::Assistant, &user)
            .await
            .expect("a dump is written");

        assert_eq!(
            dump.parent(),
            Some(workspace.join(crate::users::COMPACTIONS_DIR).as_path())
        );
        assert!(dump.exists());
        assert!(!workspace.join(".compaction").exists());
        let _ = std::fs::remove_dir_all(&workspace);
    }
}
